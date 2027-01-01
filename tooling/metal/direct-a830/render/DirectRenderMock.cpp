/* SPDX-License-Identifier: MIT */
#include "../GpuTiming.hpp"
#include "../MappedCopy.hpp"
#include "DirectRenderMock.hpp"

#include "../mock.hpp"
#include "../pm4.hpp"
#include "../RegisterPack.hpp"
#include "../StreamWalk.hpp"
#include "../blit/DirectBlitPm4.hpp"
#include "../tex/DirectTextureIO.hpp"
#include "../tiler/DirectGmemTiler.hpp"
#include "AdrenoPM4.h"
#include "fd6_hw.h"
#include "adreno_pm4.xml.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>

#ifdef PIANO_BUNDLE_STENCIL_AUDIT
#include <cxxabi.h>
#include <os/log.h>

namespace {
thread_local unsigned stencil_audit_throws, stencil_audit_logs;

[[noreturn]] void stencil_audit_throw(void* value, std::type_info* type, void (*destroy)(void*))
{
    ++stencil_audit_throws;
    __cxxabiv1::__cxa_throw(value, type, destroy);
}

void stencil_audit_log(void* dso, os_log_t log, os_log_type_t type, const char* format,
                       uint8_t* buffer, uint32_t size)
{
    if (std::string_view(format).starts_with("unsupported pixel format "))
        ++stencil_audit_logs;
    _os_log_error_impl(dso, log, type, format, buffer, size);
}

__attribute__((used, section("__DATA,__interpose")))
const void* const stencil_audit_interpose[][2] = {
    {reinterpret_cast<const void*>(&stencil_audit_throw), reinterpret_cast<const void*>(&__cxxabiv1::__cxa_throw)},
    {reinterpret_cast<const void*>(&stencil_audit_log), reinterpret_cast<const void*>(&_os_log_error_impl)},
};
} // namespace

extern "C" void piano_phase3_host_format_audit(unsigned* throws, unsigned* logs)
{
    *throws = stencil_audit_throws;
    *logs = stencil_audit_logs;
}
#endif

namespace piano::a830::render::test {
namespace {

constexpr uint64_t page = 4096;
constexpr uint32_t read = NativeAdrenoAccessFlagRead;
constexpr uint32_t write = NativeAdrenoAccessFlagWrite;

template<class Record>
bool read_record(const void* input, size_t bytes, Record& record)
{
    if (!input || bytes < sizeof(record))
        return false;
    std::memcpy(&record, input, sizeof(record));
    return true;
}

template<class Record>
IOReturn reply(void* output, size_t* bytes, const Record& record)
{
    if (!output || !bytes || *bytes < sizeof(record))
        return kIOReturnBadArgument;
    std::memcpy(output, &record, sizeof(record));
    *bytes = sizeof(record);
    return kIOReturnSuccess;
}

uint64_t address(std::span<const uint32_t> words)
{
    return uint64_t(words[1]) << 32 | words[0];
}

struct MultiDrawRecord {
    uint64_t arguments;
    uint64_t indices;
    uint32_t record_bytes;
    uint32_t index_count;
};

std::optional<MultiDrawRecord> multi_draw_record(std::span<const uint32_t> words)
{
    if (words.size() == 9 && words[1] == INDIRECT_OP_INDEXED && words[2] == 1 && words[8] == 20)
        return MultiDrawRecord{address(words.subspan(6)), address(words.subspan(3)), 20, words[5]};
    if (words.size() == 6 && words[1] == INDIRECT_OP_NORMAL && words[2] == 1 && words[5] == 16)
        return MultiDrawRecord{address(words.subspan(3)), 0, 16, 0};
    return std::nullopt;
}

unsigned draw_index_stride(uint32_t initiator)
{
    return (initiator & (3u << 10)) == (1u << 10) ? 2 : 4;
}

uint32_t fragment_input_dwords(std::span<const uint32_t> data)
{
    constexpr uint32_t control = CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
        CP_LOAD_STATE6_0_STATE_SRC(SS6_INDIRECT) | CP_LOAD_STATE6_0_STATE_BLOCK(SB6_FS_TEX);
    return data.size() == 3 && (data[0] & ~CP_LOAD_STATE6_0_NUM_UNIT__MASK) == control ?
        (data[0] >> CP_LOAD_STATE6_0_NUM_UNIT__SHIFT) * 16 : 0;
}

struct Object {
    uint64_t bytes = 0, address = 0, generation = 0;
    const std::byte* cpu = nullptr;
    uint64_t cpu_bytes = 0, handle = 0, alloc_id = 0;
    uint32_t token = 0;
    bool imported = false, read_only = false;
};

struct View {
    uint64_t address, bytes;
    uint32_t flags;
    Object* object;
    // An object the manifest left out (add_undeclared). It enters a submission's
    // snapshot only once a packet resolves through it.
    bool implicit = false;
    bool touched = false;
};

const View* find(std::span<const View> views, uint64_t address, uint64_t bytes, uint32_t flags,
                 unsigned alignment = 4)
{
    for (const auto& view : views)
        if ((view.flags & flags) == flags &&
            a830::detail::GpuRange{view.address, view.bytes}.contains(address, bytes, alignment)) {
            if (view.implicit)
                const_cast<View&>(view).touched = true;
            return &view;
        }
    return nullptr;
}

// The kext (NativeAdrenoUserClient::submitManifest) reads an access list for the
// write set of its per-surface fence only: a read entry is validated and dropped,
// and without the Complete flag a write may be missing as well. A full record may
// therefore leave reads out, as the render engine does for a draw with more
// accesses than the record holds; an incomplete one may leave anything out. Such
// objects stay reachable, as reads (writes too when the record is incomplete).
// Everything the manifest names keeps its declared access, and a write to an
// object a complete manifest left out still fails.
void add_undeclared(std::vector<View>& views, std::map<uint64_t, Object>& objects,
                    const NativeAdrenoSubmitCommands& wire, size_t limit)
{
    const bool incomplete = !(wire.manifest_flags & NativeAdrenoManifestFlagComplete);
    if (wire.access_count != limit && !incomplete)
        return;
    const uint32_t access = read | (incomplete ? write : 0u);
    std::set<uint64_t> seen;
    for (size_t i = 0; i < std::min<size_t>(wire.access_count, limit); ++i)
        seen.insert(wire.accesses[i].handle);
    for (auto& [handle, object] : objects)
        if (object.address && !seen.count(handle))
            views.push_back({object.address, object.bytes, object.read_only ? read : access, &object,
                             true, false});
}

// The compute engine's own BOs (commands, shaders, parameters, time stamps) are pinned, not named in the manifest: the kext wants the
// manifest for the write set of its surfaces alone. Only a compute IB may use them, and none may be an import.
std::vector<View> with_pinned(std::vector<View> views, std::map<uint64_t, Object>& objects, const void* record, size_t record_bytes)
{
    NativeAdrenoAbiSubmitJob head{};
    uint64_t pins_offset = 0;
    if (!NativeAdrenoSubmitJobLayout(record, record_bytes, head, pins_offset))
        return views;
    std::set<const Object*> named;
    for (const auto& view : views)
        named.insert(view.object);
    const auto add = [&](uint64_t handle) {
        const auto found = objects.find(handle);
        if (found == objects.end() || !found->second.address || found->second.imported || !named.insert(&found->second).second)
            return;
        auto& object = found->second;
        views.push_back({object.address, object.bytes, read | (object.read_only ? 0u : write), &object, true});
    };
    for (uint32_t i = 0; i < head.pin_count; ++i) {
        uint64_t pin = 0;
        std::memcpy(&pin, static_cast<const std::byte*>(record) + pins_offset + i * sizeof(pin), sizeof(pin));
        add(pin);
    }
    NativeAdrenoSubmitCommands commands;
    NativeAdrenoDecodeSubmitJob(record, head, commands);
    for (uint32_t i = 0; i < commands.buffer_count; ++i) {
        const auto& ib = commands.buffers[i];
        add(ib.handle);
        // The manifest names a BO for a store of the job, and the commands may be in the same one: the kext does not look for
        // an IB in the manifest.
        const auto found = objects.find(ib.handle);
        if (found != objects.end() && found->second.address && !find(views, ib.iova, ib.bytes, read))
            views.push_back({found->second.address, found->second.bytes, read, &found->second, true});
    }
    return views;
}

constexpr size_t kExactSnapshotLimit = 1024 * 1024;

bool intervals_overlap(uint64_t a, uint64_t a_bytes, uint64_t b, uint64_t b_bytes)
{
    return a_bytes && b_bytes && a < b + b_bytes && b < a + a_bytes;
}

struct ByteDigest {
    uint64_t hash_a = 0, hash_b = 0;
    std::array<std::byte, 64> head{}, tail{};
    size_t head_len = 0, tail_len = 0;
};

ByteDigest digest_bytes(const std::byte* data, size_t bytes)
{
    ByteDigest out{};
    uint64_t h1 = UINT64_C(0xcbf29ce484222325);
    uint64_t h2 = UINT64_C(0x9e3779b97f4a7c15) ^ bytes;
    size_t at = 0;
    while (at + 8 <= bytes) {
        uint64_t word = 0;
        std::memcpy(&word, data + at, 8);
        h1 = (h1 ^ word) * UINT64_C(0x100000001b3);
        h2 ^= word + UINT64_C(0x9e3779b97f4a7c15) + (h2 << 6) + (h2 >> 2);
        h2 = (h2 ^ (h2 >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        at += 8;
    }
    if (at < bytes) {
        uint64_t word = 0;
        std::memcpy(&word, data + at, bytes - at);
        h1 = (h1 ^ word) * UINT64_C(0x100000001b3);
        h2 ^= word + UINT64_C(0x9e3779b97f4a7c15);
    }
    out.hash_a = h1;
    out.hash_b = h2;
    out.head_len = std::min<size_t>(bytes, out.head.size());
    if (out.head_len)
        std::memcpy(out.head.data(), data, out.head_len);
    out.tail_len = std::min<size_t>(bytes, out.tail.size());
    if (out.tail_len)
        std::memcpy(out.tail.data(), data + (bytes - out.tail_len), out.tail_len);
    return out;
}

struct HeapRefSnapshot {
    uint64_t id = 0;
    std::string owner;
    bool released = false;
    std::string release_site;
    bool reused = false;
    uint64_t reuse_id = 0;
    std::string reuse_owner;
};

struct RangeSnapshot {
    std::string kind;
    uint64_t handle = 0, alloc_id = 0, iova = 0, bytes = 0;
    bool check_bytes = false;
    std::vector<std::byte> exact_bytes;
    ByteDigest digest{};
    std::vector<HeapRefSnapshot> heap_refs;
};

struct DescriptorHeapSnapshot {
    a830::detail::MockLayout layout;
    uint32_t bind = 0;
    uint64_t handle = 0, alloc_id = 0, heap_iova = 0, bytes = 0;
    std::vector<uint32_t> submit_words;
};

struct BoSnapshot {
    uint64_t handle = 0, alloc_id = 0, iova = 0, bytes = 0;
    uint32_t flags = 0;
    bool imported = false, read_only = false;
    bool freed_in_flight = false;
    bool cpu_unmapped_in_flight = false;
    bool iova_overlapped_in_flight = false;
    uint64_t overlap_handle = 0, overlap_alloc_id = 0, overlap_iova = 0;
};

struct HeapReservation {
    uint64_t id = 0, iova = 0, bytes = 0;
    std::string owner;
    bool active = true;
    std::string release_site;
};

void snapshot_range_bytes(RangeSnapshot& entry, const Object& object)
{
    if (!entry.check_bytes || !entry.bytes || !object.cpu)
        return;
    const uint64_t offset = entry.iova - object.address;
    const uint64_t avail = object.imported ? object.bytes : object.cpu_bytes;
    if (offset > avail || entry.bytes > avail - offset)
        return;
    const auto* ptr = object.cpu + offset;
    if (entry.bytes <= kExactSnapshotLimit) {
        entry.exact_bytes.assign(ptr, ptr + entry.bytes);
    } else {
        entry.digest = digest_bytes(ptr, size_t(entry.bytes));
    }
}

std::string hex64(uint64_t value)
{
    char buf[32];
    std::snprintf(buf, sizeof(buf), "0x%llx", (unsigned long long)value);
    return buf;
}

std::string hex32(uint32_t value)
{
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%08x", value);
    return buf;
}

std::span<const uint32_t> mapped_words(const View& view, uint64_t address, uint32_t count)
{
    return {reinterpret_cast<const uint32_t*>(view.object->cpu + address - view.object->address), count};
}

bool zero_words(std::span<const uint32_t> words) { return std::ranges::all_of(words, [](uint32_t word) { return word == 0; }); }

using namespace a830::detail;

// Walk only PM4 and explicitly sized upload operands. CPU imports have no
// mock-owned CPU map and are described by their ranges without dereferencing
// the imported pointer. A shared child keeps each link but is decoded once.
class TraceWalker {
public:
    TraceWalker(std::span<const View> views, SubmissionTrace& trace, bool copy)
        : views_(views), trace_(trace), copy_(copy) {}

    void ib(uint64_t handle, uint64_t iova, uint64_t bytes, size_t parent = 0,
            uint64_t parent_offset = 0, unsigned depth = 0)
    {
        TraceSlice slice{.kind = TraceKind::ib, .handle = handle, .length = bytes,
                         .address = iova, .parent = parent, .parent_offset = parent_offset};
        const auto* view = resolve(slice, read);
        const auto key = std::tuple{slice.handle, slice.offset, bytes};
        if (!bytes || ((iova | bytes) & 3) || bytes > 0xfffffull * 4)
            slice.flags |= trace_malformed;
        if (active_.contains(key))
            slice.flags |= trace_cycle;
        if (depth >= 8 || bytes > budget_)
            slice.flags |= trace_limit;
        if (!can_record())
            return;
        if (!slice.flags && view)
            copy_range(slice, *view);
        const auto flags = slice.flags;
        const auto link = add(std::move(slice));
        if (flags || !view || !visited_.insert(key).second)
            return;
        active_.insert(key);
        auto stream = mapped_words(*view, iova, uint32_t(bytes / 4));
        const auto* start = stream.data();
        Packet packet{};
        while (!stream.empty()) {
            const uint64_t offset = (stream.data() - start) * sizeof(uint32_t);
            if (!read_packet(stream, packet)) {
                trace_.flags |= trace_malformed;
                break;
            }
            inspect(packet, link, offset, depth);
        }
        active_.erase(key);
    }

    void manifest(const NativeAdrenoSubmitCommands& wire)
    {
        constexpr size_t limit = NativeAdrenoAbiMaxAccesses;
        if (wire.access_count > limit)
            trace_.flags |= trace_malformed;
        for (size_t i = 0; i < std::min<size_t>(wire.access_count, limit); ++i) {
            const auto& entry = wire.accesses[i];
            TraceSlice slice{.kind = TraceKind::manifest, .pages_and_flags = entry.pages_and_flags,
                .handle = entry.handle, .offset = uint64_t(entry.offset_pages) * page,
                .length = uint64_t(entry.pages_and_flags & NativeAdrenoAccessPageCountMask) * page,
                .cpu_tag = entry.cpu_tag};
            if (!can_record())
                break;
            for (const auto& view : views_)
                if (view.object->handle == slice.handle && slice.offset <= view.object->bytes) {
                    slice.address = view.object->address + slice.offset;
                    break;
                }
            add(std::move(slice));
        }
    }

    TraceEngine engine() const
    {
        if (compute_)
            return TraceEngine::compute;
        if (render_)
            return TraceEngine::render;
        return blit_ ? TraceEngine::blit : TraceEngine::unknown;
    }

private:
    const View* resolve(TraceSlice& slice, uint32_t flags)
    {
        for (const auto& view : views_) {
            const auto& object = *view.object;
            if ((slice.handle && object.handle != slice.handle) ||
                (view.flags & flags) != flags ||
                !GpuRange{view.address, view.bytes}.contains(slice.address, slice.length, 1))
                continue;
            slice.handle = object.handle;
            slice.offset = slice.address - object.address;
            if (!object.imported && object.cpu && slice.offset <= object.cpu_bytes &&
                slice.length <= object.cpu_bytes - slice.offset)
                return &view;
            break;
        }
        slice.flags |= trace_unmapped;
        return nullptr;
    }

    bool can_record()
    {
        if (trace_.slices.size() < 2048)
            return true;
        trace_.flags |= trace_limit;
        return false;
    }

    size_t add(TraceSlice slice)
    {
        trace_.flags |= slice.flags;
        trace_.slices.push_back(std::move(slice));
        return trace_.slices.size();
    }

    void copy_range(TraceSlice& slice, const View& view)
    {
        budget_ -= size_t(slice.length);
        if (copy_) {
            const auto* begin = view.object->cpu + slice.offset;
            slice.bytes.assign(begin, begin + slice.length);
        }
    }

    void upload(uint64_t iova, uint64_t bytes, size_t parent, uint64_t offset)
    {
        if (!copy_ || !bytes || !can_record())
            return;
        TraceSlice slice{.kind = TraceKind::upload, .length = bytes, .address = iova,
                         .parent = parent, .parent_offset = offset};
        if (const auto* view = resolve(slice, read)) {
            if (bytes > budget_)
                slice.flags |= trace_limit;
            else
                copy_range(slice, *view);
        }
        add(std::move(slice));
    }

    void inspect(const Packet& packet, size_t parent, uint64_t offset, unsigned depth)
    {
        const auto d = packet.payload;
        if (packet.register_write) {
            if (copy_)
                for (size_t i = 0; i < d.size(); ++i)
                    registers_[packet.id + uint32_t(i)] = d[i];
            return;
        }
        switch (packet.id) {
        case CP_INDIRECT_BUFFER:
        case CP_INDIRECT_BUFFER_PFD:
            if (d.size() == 3)
                ib(0, address(d), uint64_t(d[2]) * 4, parent, offset, depth + 1);
            else
                trace_.flags |= trace_malformed;
            break;
        case CP_SET_MARKER:
            render_ = true;
            break;
        case CP_SET_DRAW_STATE:
            if (d.size() % 3)
                trace_.flags |= trace_malformed;
            for (size_t i = 0; i + 2 < d.size(); i += 3) {
                const auto count = d[i] & CP_SET_DRAW_STATE__0_COUNT__MASK;
                if (count && !(d[i] & (CP_SET_DRAW_STATE__0_DISABLE | CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS)))
                    ib(0, address(d.subspan(i + 1)), uint64_t(count) * 4, parent, offset, depth + 1);
            }
            break;
        case CP_LOAD_STATE6_GEOM:
        case CP_LOAD_STATE6_FRAG:
            if (d.size() == 5 &&
                (d[0] & CP_LOAD_STATE6_0_STATE_SRC__MASK) == CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) &&
                (d[0] & CP_LOAD_STATE6_0_STATE_TYPE__MASK) == CP_LOAD_STATE6_0_STATE_TYPE(ST6_UBO))
                upload(d[3] | (uint64_t(d[4] & A6XX_UBO_1_BASE_HI__MASK) << 32),
                       uint64_t(d[4] >> A6XX_UBO_1_SIZE__SHIFT) * 16, parent, offset);
            if (packet.id == CP_LOAD_STATE6_FRAG)
                if (const auto count = fragment_input_dwords(d))
                    upload(address(d.subspan(1)), count * sizeof(uint32_t), parent, offset);
            break;
        case CP_EXEC_CS_INDIRECT:
            if (d.size() == 4)
                upload(address(d.subspan(1)), 12, parent, offset);
            [[fallthrough]];
        case CP_EXEC_CS:
            shader(REG_A6XX_SP_CS_BASE, REG_A6XX_SP_CS_INSTR_SIZE, parent, offset);
            compute_ = true;
            break;
        case CP_DRAW_INDIRECT:
            if (d.size() == 3)
                upload(address(d.subspan(1)), 16, parent, offset);
            shader(REG_A6XX_SP_VS_BASE, REG_A6XX_SP_VS_INSTR_SIZE, parent, offset);
            shader(REG_A6XX_SP_PS_BASE, REG_A6XX_SP_PS_INSTR_SIZE, parent, offset);
            render_ = true;
            break;
        case CP_DRAW_INDX_INDIRECT:
            if (d.size() == 6) {
                upload(address(d.subspan(4)), 20, parent, offset);
                upload(address(d.subspan(1)), uint64_t(d[3]) * ((d[0] & (3u << 10)) == (1u << 10) ? 2 : 4),
                       parent, offset);
            }
            shader(REG_A6XX_SP_VS_BASE, REG_A6XX_SP_VS_INSTR_SIZE, parent, offset);
            shader(REG_A6XX_SP_PS_BASE, REG_A6XX_SP_PS_INSTR_SIZE, parent, offset);
            render_ = true;
            break;
        case CP_DRAW_INDIRECT_MULTI:
            if (const auto draw = multi_draw_record(d)) {
                upload(draw->arguments, draw->record_bytes, parent, offset);
                if (draw->index_count)
                    upload(draw->indices, uint64_t(draw->index_count) * draw_index_stride(d[0]), parent, offset);
            }
            shader(REG_A6XX_SP_VS_BASE, REG_A6XX_SP_VS_INSTR_SIZE, parent, offset);
            shader(REG_A6XX_SP_PS_BASE, REG_A6XX_SP_PS_INSTR_SIZE, parent, offset);
            render_ = true;
            break;
        case CP_DRAW_INDX_OFFSET:
            if (d.size() == 7)
                upload(address(d.subspan(4)), uint64_t(d[6]) * ((d[0] & (3u << 10)) == (1u << 10) ? 2 : 4),
                       parent, offset);
            shader(REG_A6XX_SP_VS_BASE, REG_A6XX_SP_VS_INSTR_SIZE, parent, offset);
            shader(REG_A6XX_SP_PS_BASE, REG_A6XX_SP_PS_INSTR_SIZE, parent, offset);
            render_ = true;
            break;
        case CP_MEM_TO_MEM:
            if (d.size() == 5 || d.size() == 7)
                upload(address(d.subspan(3)), 4, parent, offset);
            blit_ = true;
            break;
        case CP_MEMCPY:
            if (d.size() == 5)
                upload(address(d.subspan(1)), uint64_t(d[0]) * 4, parent, offset);
            blit_ = true;
            break;
        case CP_MEM_WRITE:
            blit_ = true;
            break;
        case CP_EVENT_WRITE7:
            if (!d.empty()) {
                const auto event = d[0] & CP_EVENT_WRITE7_0_EVENT__MASK;
                if (event == CCU_RESOLVE || event == CCU_CLEAN_COLOR || event == CCU_CLEAN_DEPTH ||
                    event == CCU_INVALIDATE_COLOR || event == CCU_INVALIDATE_DEPTH ||
                    event == ZPASS_DONE)
                    render_ = true;
            }
            if (d.size() == 4 && d[0] == (CACHE_CLEAN | CP_EVENT_WRITE7_0_WRITE_ENABLED))
                trace_.tag = d[3];
            break;
        default:
            break;
        }
    }

    void shader(uint32_t base, uint32_t size, size_t parent, uint64_t offset)
    {
        if (copy_)
            upload(registers_[base] | (uint64_t(registers_[base + 1]) << 32),
                   uint64_t(registers_[size]) * 128, parent, offset);
    }

    std::span<const View> views_;
    SubmissionTrace& trace_;
    bool copy_, compute_ = false, render_ = false, blit_ = false;
    size_t budget_ = 1024 * 1024;
    std::map<uint32_t, uint32_t> registers_;
    std::set<std::tuple<uint64_t, uint64_t, uint64_t>> visited_, active_;
};

// The two timing writes must target the primary BO outside its executed
// words. Decode the original render/blit stream with its ordinary validator.
bool unwrap_timing(std::span<const uint32_t> primary, const View& view, uint64_t iova,
                   std::vector<uint32_t>& plain, std::array<std::byte*, 3>& samples)
{
    using namespace a830::detail;
    Packet thread{}, start{}, idle{}, barrier{}, end{}, wait{};
    auto body = primary;
    if (!read_packet(body, thread) || thread.register_write || thread.id != CP_THREAD_CONTROL)
        return true;
    auto rest = body;
    if (!read_packet(rest, start) || start.register_write || start.id != CP_REG_TO_MEM ||
        start.payload.size() != 3 || start.payload[0] != 0x400808e7u)
        return true;
    if (rest.size() < 8)
        return false;
    auto tail = rest.last(8);
    if (!read_packet(tail, idle) || idle.register_write || idle.id != CP_WAIT_FOR_IDLE ||
        !idle.payload.empty() || !read_packet(tail, barrier) || barrier.register_write ||
        barrier.id != CP_BARRIER || barrier.payload.size() != 1 || barrier.payload[0] != 1 ||
        !read_packet(tail, end) || end.register_write || end.id != CP_REG_TO_MEM ||
        end.payload.size() != 3 || end.payload[0] != 0x400808e7u ||
        !read_packet(tail, wait) || wait.register_write || wait.id != CP_WAIT_MEM_WRITES ||
        !wait.payload.empty() || !tail.empty())
        return false;
    const uint64_t first = address(start.payload.subspan(1)), last = address(end.payload.subspan(1));
    // A stage-split stamp (WFI, CP_BARRIER 1, REG_TO_MEM of the counter into first + 16) sits
    // between two packets of the body (GpuTiming append_stage_split).
    const auto executed = rest.first(rest.size() - 8);
    size_t split = executed.size();
    for (auto scan = executed; !scan.empty();) {
        Packet packet{}, barrier_packet{}, counter{};
        auto probe = scan;
        if (!read_packet(probe, packet))
            break;
        auto after = probe;
        if (!packet.register_write && packet.id == CP_WAIT_FOR_IDLE && packet.payload.empty() &&
            read_packet(after, barrier_packet) && !barrier_packet.register_write && barrier_packet.id == CP_BARRIER &&
            barrier_packet.payload.size() == 1 && barrier_packet.payload[0] == 1 &&
            read_packet(after, counter) && !counter.register_write && counter.id == CP_REG_TO_MEM &&
            counter.payload.size() == 3 && counter.payload[0] == 0x400808e7u &&
            address(counter.payload.subspan(1)) == first + 16) {
            split = executed.size() - scan.size();
            break;
        }
        scan = probe;
    }
    const bool staged = split < executed.size();
    // Endpoint writes are bounded by the private executable BO's actual
    // mapping. A complete batched surface manifest may omit these writes.
    if (view.object->read_only || first < iova + primary.size_bytes() ||
        !GpuRange{view.address, view.bytes}.contains(first, staged ? 24 : 16, 8) || last != first + 8)
        return false;
    auto* cpu = const_cast<std::byte*>(view.object->cpu) + first - view.object->address;
    samples = {cpu, cpu + 8, staged ? cpu + 16 : nullptr};
    plain.insert(plain.end(), primary.begin(), body.begin());
    plain.insert(plain.end(), executed.begin(), executed.begin() + split);
    if (staged)
        plain.insert(plain.end(), executed.begin() + split + a830::detail::timing::stage_split_words, executed.end());
    return true;
}

class Interpreter {
public:
    explicit Interpreter(std::span<const View> views, std::span<const MockLayout> layouts,
                         bool capture_snapshots = false, uint32_t overflow = 0, bool record_draws = false, bool logical_tiles = false)
        : views_(views), layouts_(layouts), capture_(capture_snapshots), record_(record_draws), logical_(logical_tiles),
          forced_vsc_overflow_(overflow) {}

    bool decode(std::span<const uint32_t> words, unsigned level = 0)
    {
        // DirectGmemPm4 emits one primary IB per pass, calling the same draw IB
        // for each tile. The host content model compares the pass to Metal calls.
        const size_t pass_begin = records.size();
        size_t tile_begin = pass_begin;
        bool in_tile = false, replay = false;
        std::vector<AdrenoPM4Packet> packets(words.size());
        size_t count = 0;
        if (AdrenoPM4Plan(words.data(), words.size(), packets.data(), packets.size(), &count) != AdrenoPM4Success)
            return false;
        while (!words.empty()) {
            a830::detail::Packet packet{};
            if (!a830::detail::read_packet(words, packet))
                return false;
            const auto data = packet.payload;
            if (packet.register_write) {
                for (size_t i = 0; i < data.size(); ++i) {
                    const uint32_t reg = packet.id + uint32_t(i);
                    registers_[reg] = data[i];
                    if (level &&
                        (reg == REG_A7XX_SP_GFX_BINDLESS_BASE(0) ||
                         reg == REG_A7XX_SP_GFX_BINDLESS_BASE(1)) &&
                        (data[i] & A7XX_SP_GFX_BINDLESS_BASE_DESCRIPTOR_DESC_SIZE__MASK) ==
                            BINDLESS_DESCRIPTOR_64B)
                        bindless_dirty_ = true;
                    if (level && reg == REG_A6XX_SP_GFX_BINDLESS_INVALIDATE && data[i] == 1u)
                        bindless_dirty_ = false;
                }
                continue;
            }
            switch (packet.id) {
            case CP_INDIRECT_BUFFER:
                // A draw IB calls the packets of indirect commands, one level further down.
                if (level > 1 || data.size() != 3 || !call(data, level + 1))
                    return false;
                break;
            case CP_SET_VISIBILITY_OVERRIDE:
                if (level || data.size() != 1 || data.front() > 1)
                    return false;
                override_ = data.front() != 0;
                break;
            case CP_SET_BIN_DATA5_OFFSET:
                if (data.size() != 5 || vsc_overflow_)
                    return false;
                ++stats.bin_selects;
                break;
            case CP_SET_MARKER:
                if (level || data.size() != 1)
                    return false;
                tiled_ = data.front() & A8XX_CP_SET_MARKER_0_USES_GMEM;
                if (data.front() == A8XX_CP_SET_MARKER_0_MODE(RM6_BIN_VISIBILITY))
                    binning_ = true;
                if (data.front() == A8XX_CP_SET_MARKER_0_MODE(RM7_BIN_VISIBILITY_END))
                    binning_ = false;
                if (data.front() == (A8XX_CP_SET_MARKER_0_MODE(RM6_BIN_RENDER_START) | A8XX_CP_SET_MARKER_0_USES_GMEM)) {
                    ++stats.tiles;
                    if (logical_ && record_) {
                        if (in_tile) return false;
                        in_tile = true;
                        tile_begin = records.size();
                    }
                }
                if (in_tile && data.front() == A8XX_CP_SET_MARKER_0_MODE(RM6_BIN_RENDER_END)) {
                    // A different destination, scissor, blend, texture set or draw
                    // sequence on any tile is a mismatch, even on the last tile.
                    if (replay) {
                        const auto split = records.begin() + tile_begin;
                        if (!std::equal(records.begin() + pass_begin, split, split, records.end()))
                            return false;
                        records.resize(tile_begin);
                    }
                    replay = true;
                    in_tile = false;
                }
                if (vsc_overflow_ &&
                    data.front() == (A8XX_CP_SET_MARKER_0_MODE(RM6_BIN_END_OF_DRAWS) | A8XX_CP_SET_MARKER_0_USES_GMEM))
                    return false;
                break;
            case CP_LOAD_STATE6_GEOM:
            case CP_LOAD_STATE6_FRAG:
                if (!level || bindless_dirty_)
                    return false;
                if (packet.id == CP_LOAD_STATE6_FRAG && data.size() == 3) {
                    if (!load_fragment_inputs(data))
                        return false;
                } else if (data.size() != 5 || !ubo(data)) {
                    return false;
                }
                break;
            case CP_SET_SUBDRAW_SIZE:
                if (!level || data.size() != 1)
                    return false;
                subdraw_size_ = data.front();
                break;
            case CP_DRAW_INDX_OFFSET:
            case CP_DRAW_INDIRECT:
            case CP_DRAW_INDX_INDIRECT:
            case CP_DRAW_INDIRECT_MULTI:
                if (!level || bindless_dirty_ || !draw(packet.id, data))
                    return false;
                break;
            case CP_BLIT:
                if (!color_copy())
                    return false;
                break;
            case CP_EVENT_WRITE7:
                if (in_tile && !data.empty() && (data[0] & CP_EVENT_WRITE7_0_EVENT__MASK) == CCU_RESOLVE) {
                    const uint32_t op = registers_[REG_A6XX_RB_RESOLVE_OPERATION];
                    if ((op & (A6XX_RB_RESOLVE_OPERATION_TYPE__MASK | A6XX_RB_RESOLVE_OPERATION_BUFFER_ID__MASK |
                               A6XX_RB_RESOLVE_OPERATION_DEPTH)) == A6XX_RB_RESOLVE_OPERATION_TYPE(BLIT_EVENT_STORE)) {
                        for (size_t i = tile_begin; i < records.size(); ++i) {
                            records[i].target = reg_address(REG_A6XX_RB_RESOLVE_SYSTEM_BUFFER_BASE);
                            records[i].target_pitch = registers_[REG_A6XX_RB_RESOLVE_SYSTEM_BUFFER_PITCH] * 64;
                        }
                    }
                }
                if (trace_stencil_ && !data.empty() && (data[0] & CP_EVENT_WRITE7_0_EVENT__MASK) == CCU_RESOLVE &&
                    (registers_[REG_A6XX_RB_RESOLVE_OPERATION] & A6XX_RB_RESOLVE_OPERATION_BUFFER_ID__MASK) ==
                        A6XX_RB_RESOLVE_OPERATION_BUFFER_ID(9)) {
                    const auto operation = registers_[REG_A6XX_RB_RESOLVE_OPERATION];
                    const auto info = registers_[REG_A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO];
                    fprintf(stderr, "mock-stencil-transfer op=%u format=%u clear=%u\n",
                            (operation & A6XX_RB_RESOLVE_OPERATION_TYPE__MASK) >> A6XX_RB_RESOLVE_OPERATION_TYPE__SHIFT,
                            (info & A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO_COLOR_FORMAT__MASK) >>
                                A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO_COLOR_FORMAT__SHIFT,
                            registers_[REG_A6XX_RB_RESOLVE_CLEAR_COLOR_DW0]);
                }
                if (!data.empty() && (data[0] & CP_EVENT_WRITE7_0_EVENT__MASK) == CCU_RESOLVE &&
                    (registers_[REG_A6XX_RB_RESOLVE_OPERATION] & A6XX_RB_RESOLVE_OPERATION_TYPE__MASK) ==
                        A6XX_RB_RESOLVE_OPERATION_TYPE(BLIT_EVENT_STORE) &&
                    (registers_[REG_A6XX_RB_RESOLVE_GMEM_BUFFER_INFO] & A6XX_RB_RESOLVE_GMEM_BUFFER_INFO_SAMPLES__MASK) &&
                    !(registers_[REG_A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO] & A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO_SAMPLES__MASK))
                    ++stats.resolves;
                // On-chip events have no DMA address. Memory-destination
                // writebacks in a render stream must have manifest coverage.
                if (data.size() == 4 && (data[0] & CP_EVENT_WRITE7_0_WRITE_ENABLED) &&
                    (data[0] & CP_EVENT_WRITE7_0_WRITE_DST__MASK) == CP_EVENT_WRITE7_0_WRITE_DST(EV_DST_RAM) &&
                    !find(views_, address(data.subspan(1)), 4, write))
                    return false;
                if (!data.empty() && (data[0] & CP_EVENT_WRITE7_0_EVENT__MASK) == ZPASS_DONE &&
                    (data[0] & CP_EVENT_WRITE7_0_WRITE_SAMPLE_COUNT)) {
                    if (!level || binning_ || data.size() != 3 ||
                        !(registers_[REG_A6XX_RB_SAMPLE_COUNTER_CNTL] & A6XX_RB_SAMPLE_COUNTER_CNTL_COPY))
                        return false;
                    const uint64_t slot_iova = address(data.subspan(1));
                    const auto* v = find(views_, slot_iova, 24, write, 8);
                    if (!v || !v->object->cpu)
                        return false;
                    auto& acc = visibility_accum[slot_iova];
                    acc.view = v;
                    if (!(data[0] & CP_EVENT_WRITE7_0_SAMPLE_COUNT_END_OFFSET)) {
                        acc.begin = sample_counter_;
                        acc.has_begin = true;
                    } else {
                        acc.end = sample_counter_;
                        acc.has_end = true;
                        if (data[0] & CP_EVENT_WRITE7_0_WRITE_ACCUM_SAMPLE_COUNT_DIFF)
                            acc.delta += acc.end - acc.begin;
                        ++stats.visibility_queries;
                    }
                }
                break;
            case CP_BARRIER:
                if (data.size() != 1)
                    return false;
                break;
            case CP_MEM_TO_MEM:
                // The GPU profile's 64-bit sum += end - begin (DirectPerfProfile.cpp), modelled.
                if (data.size() == 9 && data[0] == (CP_MEM_TO_MEM_0_WAIT_FOR_MEM_WRITES | CP_MEM_TO_MEM_0_DOUBLE |
                                                    CP_MEM_TO_MEM_0_NEG_C)) {
                    std::array<uint64_t, 3> v{};
                    for (size_t i = 0; i < 3; ++i) {
                        const auto at = address(data.subspan(3 + 2 * i));
                        const auto* view = find(views_, at, 8, read, 8);
                        if (!view || !view->object->cpu)
                            return false;
                        std::memcpy(&v[i], view->object->cpu + at - view->object->address, 8);
                    }
                    const auto dst = address(data.subspan(1));
                    const auto* view = find(views_, dst, 8, write, 8);
                    if (!view || !view->object->cpu)
                        return false;
                    const uint64_t result = v[0] + v[1] - v[2];
                    std::memcpy(const_cast<std::byte*>(view->object->cpu) + dst - view->object->address, &result, 8);
                    break;
                }
                // One word, or the sum of two. It is done here, so what follows is decoded as the CP would run it.
                if (!level || (data.size() != 5 && data.size() != 7) || data[0] || !copy_words(data))
                    return false;
                break;
            case CP_REG_TO_MEM:
                if (data.size() != 3 || !find(views_, address(data.subspan(1)), 4, write))
                    return false;
                if (data[0] & CP_REG_TO_MEM_0_64B) {
                    // A counter or the always-on clock: each read is 100 past the register's last one, so a
                    // bracket's end - begin is 100 per counter.
                    const uint32_t reg = data[0] & CP_REG_TO_MEM_0_REG__MASK;
                    const bool counter = reg >= 0x1b0 && reg < 0x37a;
                    if (counter || reg == __CP_ALWAYS_ON_COUNTER<A8XX>({}).reg) {
                        const auto dst = address(data.subspan(1));
                        const auto* view = find(views_, dst, 8, write, 8);
                        if (view && view->object->cpu) {
                            auto& value = counter_values_[reg];
                            if (!value)
                                value = uint64_t(reg) << 20;
                            value += 100;
                            std::memcpy(const_cast<std::byte*>(view->object->cpu) + dst - view->object->address,
                                        &value, 8);
                        }
                    }
                }
                if (data[0] == (CP_REG_TO_MEM_0_REG(REG_A6XX_VSC_CHANNEL_VISIBILITY(0)) |
                                CP_REG_TO_MEM_0_CNT(tiler::num_vsc_pipes))) {
                    const auto dst = address(data.subspan(1));
                    const auto* view = find(views_, dst, tiler::num_vsc_pipes * sizeof(uint32_t), write);
                    if (!view || !view->object->cpu)
                        return false;
                    std::memset(const_cast<std::byte*>(view->object->cpu) + dst - view->object->address,
                                0xff, tiler::num_vsc_pipes * sizeof(uint32_t));
                }
                break;
            case CP_MEM_TO_SCRATCH_MEM: {
                if (data.size() != 4 || data[1] != 0 || data[0] > scratch_.size())
                    return false;
                const auto src = address(data.subspan(2));
                const auto bytes = data[0] * sizeof(uint32_t);
                const auto* view = find(views_, src, bytes, read);
                if (!view || !view->object->cpu)
                    return false;
                std::memcpy(scratch_.data(), view->object->cpu + src - view->object->address, bytes);
                break;
            }
            case CP_REG_TEST:
                if (data.size() == 3 && (data[0] & A6XX_CP_REG_TEST_0_PRED_UPDATE)) {
                    predicates_ = (predicates_ & ~data[1]) | (data[2] & data[1]);
                } else if (data.size() == 1 &&
                           (data[0] & A6XX_CP_REG_TEST_0_SOURCE(SOURCE_SCRATCH_MEM))) {
                    const auto offset = data[0] & A6XX_CP_REG_TEST_0_SCRATCH_MEM_OFFSET__MASK;
                    if (offset >= scratch_.size())
                        return false;
                    predicates_ = (predicates_ & ~1u) | ((scratch_[offset] >> ((data[0] >> 20) & 31u)) & 1u);
                }
                break;
            case CP_COND_REG_EXEC:
                if (data.size() == 2 && (data[0] >> 28) == PRED_TEST) {
                    if (data[1] > words.size())
                        return false;
                    if (!(predicates_ & (1u << ((data[0] >> 18) & 31u))))
                        words = words.subspan(data[1]);
                }
                break;
            case CP_COND_WRITE5: {
                if (data.size() != 8)
                    return false;
                const auto dst = address(data.subspan(5));
                const auto* view = find(views_, dst, sizeof(uint32_t), write);
                if (!view || !view->object->cpu)
                    return false;
                if (data[1] == REG_A6XX_VSC_PIPE_DATA_DRAW_SIZE(0) ||
                    data[1] == REG_A6XX_VSC_PIPE_DATA_PRIM_SIZE(0)) {
                    saw_vsc_test = true;
                    const auto stream = data[1] == REG_A6XX_VSC_PIPE_DATA_DRAW_SIZE(0) ? 1u : 2u;
                    if (forced_vsc_overflow_ & stream) {
                        std::memcpy(const_cast<std::byte*>(view->object->cpu) + dst - view->object->address,
                                    &data[7], sizeof(uint32_t));
                        vsc_overflow_ = true;
                    }
                }
                break;
            }
            default:
                break;
            }
        }
        return !in_tile;
    }

    struct VisibilityAccum {
        const View* view = nullptr;
        uint64_t begin = 0, end = 0, delta = 0;
        bool has_begin = false, has_end = false;
    };
    SubmissionStats stats;
    std::map<uint32_t, uint64_t> counter_values_;
    bool saw_vsc_test = false;
    // The draws of an accepted submission, for a host content model (empty unless recording was asked for).
    std::vector<RenderDrawRecord> take_records() { return std::exchange(records, {}); }
    uint64_t samples_per_draw = 1;
    std::map<uint64_t, VisibilityAccum> visibility_accum;
    std::vector<MockLayoutResult> indexed_layouts;
    std::vector<std::function<void()>> image_copies;
    std::vector<RangeSnapshot> ranges;
    std::vector<DescriptorHeapSnapshot> descriptor_heaps;

    void record_range(std::string_view kind, const View& view, uint64_t iova, uint64_t bytes, bool check_bytes)
    {
        if (!capture_ || !bytes || !view.object)
            return;
        for (auto& existing : ranges) {
            if (existing.kind == kind && existing.handle == view.object->handle &&
                existing.iova == iova && existing.bytes == bytes) {
                if (check_bytes && !existing.check_bytes) {
                    existing.check_bytes = true;
                    snapshot_range_bytes(existing, *view.object);
                }
                return;
            }
        }
        RangeSnapshot entry{
            .kind = std::string(kind),
            .handle = view.object->handle,
            .alloc_id = view.object->alloc_id,
            .iova = iova,
            .bytes = bytes,
            .check_bytes = check_bytes,
        };
        snapshot_range_bytes(entry, *view.object);
        ranges.push_back(std::move(entry));
    }

private:
    bool copy_words(std::span<const uint32_t> data)
    {
        const auto to = address(data.subspan(1));
        const auto* view = find(views_, to, 4, write);
        if (!view)
            return false;
        uint32_t sum = 0;
        bool known = view->object->cpu != nullptr;
        for (size_t i = 3; i < data.size(); i += 2) {
            const auto from = address(data.subspan(i));
            const auto* source = find(views_, from, 4, read);
            if (!source)
                return false;
            known = known && source->object->cpu;
            if (known)
                sum += mapped_words(*source, from, 1).front();
        }
        if (known)
            std::memcpy(const_cast<std::byte*>(view->object->cpu) + to - view->object->address, &sum, sizeof(sum));
        return true;
    }

    bool call(std::span<const uint32_t> data, unsigned level)
    {
        const auto base = address(data);
        const auto count = data[2];
        const auto* view = find(views_, base, uint64_t(count) * 4, read);
        if (!view || !count || count > 0xfffff || !view->object->cpu || view->object->imported)
            return false;
        record_range("ib-child", *view, base, uint64_t(count) * 4, true);
        ++stats.ib_calls;
        return decode(mapped_words(*view, base, count), level);
    }

    bool ubo(std::span<const uint32_t> data)
    {
        const auto base = uint64_t(data[4] & A6XX_UBO_1_BASE_HI__MASK) << 32 | data[3];
        const auto bytes = uint64_t(data[4] >> A6XX_UBO_1_SIZE__SHIFT) * 16;
        const auto* view = find(views_, base, bytes, read);
        if (!view)
            return false;
        ubos_[{(data[0] & CP_LOAD_STATE6_0_STATE_BLOCK__MASK) >> CP_LOAD_STATE6_0_STATE_BLOCK__SHIFT,
               (data[0] & CP_LOAD_STATE6_0_DST_OFF__MASK) >> CP_LOAD_STATE6_0_DST_OFF__SHIFT}] = {base, bytes};
        if (capture_) {
            record_range("ubo", *view, base, bytes, true);
            if (view->object->cpu && bytes >= 16) {
                const auto dwords = mapped_words(*view, base, uint32_t(bytes / 4));
                // DirectGraphicsPipeline packs buffer slots 0..30, constant blob 31,
                // and directory slots 32..33 as {iova_lo, iova_hi, bytes, 0}.
                const size_t slots = std::min<size_t>(34, dwords.size() / 4);
                for (size_t slot = 0; slot < slots; ++slot) {
                    const uint32_t* d = dwords.data() + slot * 4;
                    const uint64_t buf_iova = uint64_t(d[1]) << 32 | d[0];
                    const uint64_t buf_bytes = d[2];
                    if (!buf_iova || !buf_bytes || d[3])
                        continue;
                    if (const auto* bv = find(views_, buf_iova, buf_bytes, read, 1))
                        record_range("ubo-buffer", *bv, buf_iova, buf_bytes, !(bv->flags & write));
                }
            }
        }
        return true;
    }

    bool load_fragment_inputs(std::span<const uint32_t> data)
    {
        const auto count = fragment_input_dwords(data);
        const auto base = address(data.subspan(1));
        const auto* view = find(views_, base, count * sizeof(uint32_t), read);
        if (!count || count > stats.fragment_inputs.size() || base % 64 || !view || !view->object->cpu)
            return false;
        record_range("input-attachment-heap", *view, base, count * sizeof(uint32_t), true);
        std::ranges::copy(mapped_words(*view, base, count), stats.fragment_inputs.begin());
        return true;
    }

    uint64_t reg_address(uint32_t first) { return uint64_t(registers_[first + 1]) << 32 | registers_[first]; }

    // Model the 2D engine's same-format copies (sysmem::copy_colors) between linear, tiled and
    // flagged surfaces, a flagged one as its uncompressed tiled blocks. The ABI mock can check
    // addresses, byte order and tiling without an A830 codec.
    bool color_copy()
    {
        const auto src = registers_[REG_A7XX_TPL1_A2D_SRC_TEXTURE_INFO];
        const auto dst = registers_[REG_A6XX_RB_A2D_DEST_BUFFER_INFO];
        const auto src_tile = (src >> 8) & 3;
        const auto dst_tile = (dst >> 8) & 3;
        const bool src_flags = src & A6XX_TPL1_A2D_SRC_TEXTURE_INFO_FLAGS;
        const bool dst_flags = dst & A6XX_RB_A2D_DEST_BUFFER_INFO_FLAGS;
        if (src_tile == TILE6_2)
            return true; // GMEM resolve.
        if (!src_flags && !dst_flags && src_tile == TILE6_LINEAR && dst_tile == TILE6_LINEAR)
            return linear_copy(src, dst);
        if ((src & 255) != (dst & 255) || (src_tile != TILE6_3 && src_tile != TILE6_LINEAR) ||
            (dst_tile != TILE6_3 && dst_tile != TILE6_LINEAR) || (src_flags && src_tile != TILE6_3) ||
            (dst_flags && dst_tile != TILE6_3))
            return false;
        const bool flagged = src_flags || dst_flags;
        const auto format = std::ranges::find_if(tex::format_table, [&](const auto& format) {
            return format.hw_format == (src & 255) && (flagged ? tex::ubwc_transfer_format(format) :
                                                                  format.block_width == 1 && format.block_height == 1);
        });
        if (format == std::end(tex::format_table))
            return false;
        const auto tl = registers_[REG_A8XX_GRAS_A2D_DEST_TL];
        const auto br = registers_[REG_A8XX_GRAS_A2D_DEST_BR];
        const uint32_t dx = tl & 0x3fff, dy = tl >> 16;
        const uint32_t sx = registers_[REG_A8XX_GRAS_A2D_SRC_XMIN] >> 8;
        const uint32_t sy = registers_[REG_A8XX_GRAS_A2D_SRC_YMIN] >> 8;
        if ((br & 0x3fff) < dx || (br >> 16) < dy)
            return false;
        const uint32_t cols = (br & 0x3fff) - dx + 1, rows = (br >> 16) - dy + 1;
        if (registers_[REG_A8XX_GRAS_A2D_SRC_XMAX] >> 8 != sx + cols - 1 ||
            registers_[REG_A8XX_GRAS_A2D_SRC_YMAX] >> 8 != sy + rows - 1)
            return false;
        const auto find_plane = [&](uint32_t reg, uint32_t flag_reg, uint32_t pitch,
                                    uint32_t x, uint32_t y, bool tiled, bool flagged, uint32_t access)
            -> std::pair<std::byte*, tex::Transfer> {
            const auto iova = reg_address(reg);
            const uint64_t line = uint64_t(x + cols) * format->bytes;
            const uint64_t height = y + rows;
            // A tiled plane spans whole tile rows; an unpadded small one ends at its allocation.
            const uint64_t need = (height - 1) * pitch + line;
            const auto* view = find(views_, iova, need, access);
            // A 2D resolve inside a SYSMEM render pass reads a backing the pass wrote: the
            // manifest's view of it is the pass's write access.
            if (!view && access == read)
                view = find(views_, iova, need, write);
            if (pitch < line || !view || !view->object->cpu ||
                (flagged && !find(views_, reg_address(flag_reg), 4096, access)))
                return {};
            const auto bytes = tiled ? std::min<uint64_t>(((height + 15) & ~15ull) * pitch,
                                                          view->address + view->bytes - iova) :
                                       (height - 1) * pitch + line;
            const auto offset = tiled ? 0 : uint64_t(y) * pitch + uint64_t(x) * format->bytes;
            const auto row = cols * format->bytes;
            return {const_cast<std::byte*>(view->object->cpu) + iova - view->object->address,
                    {{format->format, offset, bytes, bytes, pitch, tiled}, {}, tex::Aspect::all,
                     x, y, cols, rows, 1, row, row, uint64_t(row) * rows, uint64_t(row) * rows}};
        };
        const uint32_t source_pitch = (registers_[REG_A7XX_TPL1_A2D_SRC_TEXTURE_PITCH] &
            A7XX_TPL1_A2D_SRC_TEXTURE_PITCH_PITCH__MASK) >> A7XX_TPL1_A2D_SRC_TEXTURE_PITCH_PITCH__SHIFT;
        const auto [source, a] = find_plane(REG_A8XX_TPL1_A2D_SRC_TEXTURE_BASE,
            REG_A7XX_TPL1_A2D_SRC_TEXTURE_FLAG_BASE, source_pitch, sx, sy, src_tile == TILE6_3, src_flags, read);
        const auto [destination, b] = find_plane(REG_A6XX_RB_A2D_DEST_BUFFER_BASE,
            REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE, registers_[REG_A6XX_RB_A2D_DEST_BUFFER_PITCH] * 64,
            dx, dy, dst_tile == TILE6_3, dst_flags, write);
        if (!source || !destination)
            return false;
        const bool swap = ((src ^ dst) >> 10) & 3;
        const auto pixel_bytes = format->bytes;
        image_copies.emplace_back([=] {
            std::vector<std::byte> pixels(a.size);
            a.copy(source, pixels.data(), false);
            if (swap && pixel_bytes == 4)
                for (size_t i = 0; i < pixels.size(); i += 4)
                    std::swap(pixels[i], pixels[i + 2]);
            b.copy(destination, pixels.data(), true);
        });
        return true;
    }

    // Model raw 2D copies between linear allocations (sysmem::copy_linear): one integer element
    // format on both sides, every byte read and written through manifest-covered views.
    bool linear_copy(uint32_t src, uint32_t dst)
    {
        if ((src & 255) != (dst & 255))
            return false;
        const auto format = std::ranges::find_if(tex::format_table, [&](const auto& format) {
            return format.hw_format == (src & 255) && format.numeric == tex::Numeric::Uint && format.color();
        });
        if (format == std::end(tex::format_table))
            return false;
        const auto tl = registers_[REG_A8XX_GRAS_A2D_DEST_TL];
        const auto br = registers_[REG_A8XX_GRAS_A2D_DEST_BR];
        const uint32_t dx = tl & 0x3fff, dy = tl >> 16;
        const uint32_t sx = registers_[REG_A8XX_GRAS_A2D_SRC_XMIN] >> 8;
        const uint32_t sy = registers_[REG_A8XX_GRAS_A2D_SRC_YMIN] >> 8;
        if ((br & 0x3fff) < dx || (br >> 16) < dy)
            return false;
        const uint32_t cols = (br & 0x3fff) - dx + 1, rows = (br >> 16) - dy + 1;
        if (registers_[REG_A8XX_GRAS_A2D_SRC_XMAX] >> 8 != sx + cols - 1 ||
            registers_[REG_A8XX_GRAS_A2D_SRC_YMAX] >> 8 != sy + rows - 1)
            return false;
        const uint64_t element = format->bytes, row = cols * element;
        const uint64_t source_pitch = (registers_[REG_A7XX_TPL1_A2D_SRC_TEXTURE_PITCH] &
            A7XX_TPL1_A2D_SRC_TEXTURE_PITCH_PITCH__MASK) >> A7XX_TPL1_A2D_SRC_TEXTURE_PITCH_PITCH__SHIFT;
        const uint64_t destination_pitch = uint64_t(registers_[REG_A6XX_RB_A2D_DEST_BUFFER_PITCH]) * 64;
        const auto source_base = reg_address(REG_A8XX_TPL1_A2D_SRC_TEXTURE_BASE);
        const auto destination_base = reg_address(REG_A6XX_RB_A2D_DEST_BUFFER_BASE);
        // The engine takes 64-byte aligned bases and pitches that hold each row.
        if (source_base % 64 || destination_base % 64 || source_pitch % 64 || destination_pitch % 64 ||
            source_pitch < (sx + cols) * element || destination_pitch < (dx + cols) * element)
            return false;
        const auto first_source = source_base + sy * source_pitch + sx * element;
        const auto first_destination = destination_base + dy * destination_pitch + dx * element;
        const auto* from = find(views_, first_source, (rows - 1) * source_pitch + row, read, 1);
        const auto* to = find(views_, first_destination, (rows - 1) * destination_pitch + row, write, 1);
        if (!from || !to || !from->object->cpu || !to->object->cpu)
            return false;
        const auto* a = from->object->cpu + (first_source - from->object->address);
        auto* b = const_cast<std::byte*>(to->object->cpu) + (first_destination - to->object->address);
        ++stats.linear_copies;
        image_copies.emplace_back([=] {
            for (uint64_t y = 0; y < rows; ++y)
                copy_mapped(b + y * destination_pitch, a + y * source_pitch, row);
        });
        return true;
    }

    bool shader(uint32_t base, uint32_t instructions, bool required)
    {
        const auto iova = reg_address(base);
        const auto bytes = 128ull * registers_[instructions];
        if (!required)
            return iova == 0 && bytes == 0;
        const auto* view = bytes && iova % 128 == 0 ? find(views_, iova, bytes, read) : nullptr;
        if (!view)
            return false;
        record_range(base == REG_A6XX_SP_VS_BASE ? "shader-vs" : base == REG_A6XX_SP_HS_BASE ? "shader-hs" :
                     base == REG_A6XX_SP_DS_BASE ? "shader-ds" : "shader-fs", *view, iova, bytes, true);
        return true;
    }

    bool check_layouts()
    {
        const uint32_t bind = binning_ ? bin_bind_++ : render_bind_++;
        for (const auto stage : {MockStage::vertex, MockStage::fragment}) {
            if (stage == MockStage::fragment && binning_)
                continue;
            for (uint32_t set = 0; set < 5; ++set) {
                const auto* layout = find_mock_layout(layouts_, stage, set, bind);
                if (!layout)
                    continue;
                const auto raw = reg_address(REG_A7XX_SP_GFX_BINDLESS_BASE(set));
                const auto heap = raw & A7XX_SP_GFX_BINDLESS_BASE_DESCRIPTOR_ADDR__MASK;
                const auto bytes = (layout->kinds.size() + layout->sentinel) * sizeof(tex::TextureDescriptor);
                const auto* view = find(views_, heap, bytes, read);
                if ((raw & A7XX_SP_GFX_BINDLESS_BASE_DESCRIPTOR_DESC_SIZE__MASK) != BINDLESS_DESCRIPTOR_64B ||
                    !view || !view->object->cpu || view->object->imported ||
                    !GpuRange{view->object->address, view->object->cpu_bytes}.contains(heap, bytes, 64))
                    return false;
                MockLayoutResult result;
                const auto locate = [&](uint64_t address, uint64_t length, unsigned alignment,
                                        bool writable) -> std::optional<MockAddress> {
                    for (const auto& range : views_)
                        if ((range.flags & (writable ? write : read)) &&
                            GpuRange{range.address, range.bytes}.contains(address, length, alignment))
                            return MockAddress{range.object->handle, address - range.object->address};
                    return std::nullopt;
                };
                const auto heap_words = mapped_words(*view, heap, uint32_t(bytes / 4));
                if (!check_mock_layout(*layout, heap, bind, heap_words, locate, result))
                    return false;
                if (capture_) {
                    record_range("descriptor-heap", *view, heap, bytes, true);
                    DescriptorHeapSnapshot snap{
                        .layout = *layout,
                        .bind = bind,
                        .handle = view->object->handle,
                        .alloc_id = view->object->alloc_id,
                        .heap_iova = heap,
                        .bytes = bytes,
                        .submit_words = {heap_words.begin(), heap_words.end()},
                    };
                    descriptor_heaps.push_back(std::move(snap));
                    for (const auto& slot : result.slots) {
                        if (slot.data_bytes) {
                            const uint32_t req_flags = slot.kind == 2 ? write : read;
                            if (const auto* dv = find(views_, slot.data_address, slot.data_bytes, req_flags, 1))
                                record_range("descriptor-texture-data", *dv, slot.data_address, slot.data_bytes,
                                             !(dv->flags & write));
                        }
                        if (slot.flag_bytes) {
                            const uint32_t req_flags = slot.kind == 2 ? write : read;
                            if (const auto* fv = find(views_, slot.flag_address, slot.flag_bytes, req_flags, 1))
                                record_range("descriptor-texture-flags", *fv, slot.flag_address, slot.flag_bytes,
                                             !(fv->flags & write));
                        }
                    }
                }
                indexed_layouts.push_back(std::move(result));
            }
        }
        return true;
    }

    void capture_draw_resources(uint32_t opcode, std::span<const uint32_t> data, uint32_t index_stride)
    {
        if (!capture_)
            return;
        // VFD vertex buffers (VFD_VERTEX_BUFFER[i] = 0xa010 + 4*i: base lo/hi, size, stride).
        for (uint32_t i = 0; i < 31; ++i) {
            const uint32_t reg = 0xa010u + 4u * i;
            const auto base = reg_address(reg);
            const auto size = registers_[reg + 2];
            if (!base || !size)
                continue;
            if (const auto* vv = find(views_, base, size, read, 1))
                record_range("vfd-buffer", *vv, base, size, !(vv->flags & write));
        }
        if (opcode == CP_DRAW_INDIRECT_MULTI) {
            if (const auto draw = multi_draw_record(data)) {
                if (const auto* v = find(views_, draw->arguments, draw->record_bytes, read))
                    record_range("indirect-args", *v, draw->arguments, draw->record_bytes, !(v->flags & write));
                const auto bytes = uint64_t(draw->index_count) * index_stride;
                if (bytes) {
                    if (const auto* v = find(views_, draw->indices, bytes, read, index_stride))
                        record_range("index-buffer", *v, draw->indices, bytes, !(v->flags & write));
                }
            }
        } else if (opcode == CP_DRAW_INDIRECT && data.size() == 3) {
            const auto base = address(data.subspan(1));
            if (const auto* v = find(views_, base, 16, read))
                record_range("indirect-args", *v, base, 16, !(v->flags & write));
        } else if (opcode == CP_DRAW_INDX_INDIRECT && data.size() == 6) {
            const auto args = address(data.subspan(4));
            if (const auto* v = find(views_, args, 20, read))
                record_range("indirect-args", *v, args, 20, !(v->flags & write));
            const auto idx = address(data.subspan(1)) & ~UINT64_C(3);
            const auto idx_bytes = uint64_t(data[3]) * index_stride;
            if (const auto* v = find(views_, idx, idx_bytes, read))
                record_range("index-buffer", *v, idx, idx_bytes, !(v->flags & write));
        } else if (opcode == CP_DRAW_INDX_OFFSET && data.size() == 7) {
            const auto idx = address(data.subspan(4));
            const auto idx_bytes = uint64_t(data[6]) * index_stride;
            if (const auto* v = find(views_, idx, idx_bytes, read, index_stride))
                record_range("index-buffer", *v, idx, idx_bytes, false);
        }
        if (binning_)
            return;
        // Record render target attachments (color, depth, stencil and UBWC flags)
        // for BO residency and heap-range lifetime verification at retire time.
        const uint32_t br = registers_[REG_A8XX_GRAS_SC_WINDOW_SCISSOR_BR];
        const uint32_t height = br ? ((br >> 16) & 0x3fff) + 1 : 1;
        auto record_surface = [&](std::string_view kind, uint32_t pitch_reg, uint32_t flag_reg) {
            const uint64_t base = reg_address(pitch_reg + 2);
            const uint64_t pitch = uint64_t(registers_[pitch_reg]) * 64;
            if (base) {
                const uint64_t est = std::max<uint64_t>(64, pitch ? pitch * height : 64);
                for (const auto& v : views_) {
                    if (base >= v.address && base < v.address + v.bytes) {
                        const uint64_t bytes = std::min(est, v.address + v.bytes - base);
                        record_range(kind, v, base, bytes, false);
                        break;
                    }
                }
            }
            if (flag_reg) {
                const uint64_t fbase = reg_address(flag_reg);
                if (fbase) {
                    for (const auto& v : views_) {
                        if (fbase >= v.address && fbase < v.address + v.bytes) {
                            const uint64_t bytes = std::min<uint64_t>(4096, v.address + v.bytes - fbase);
                            record_range(std::string(kind) + "-flags", v, fbase, bytes, false);
                            break;
                        }
                    }
                }
            }
        };
        for (uint32_t i = 0; i < 8; ++i)
            record_surface("attachment-color", REG_A6XX_RB_MRT_PITCH(i), REG_A6XX_RB_COLOR_FLAG_BUFFER_ADDR(i));
        record_surface("attachment-depth", REG_A6XX_RB_DEPTH_BUFFER_PITCH, REG_A6XX_RB_DEPTH_FLAG_BUFFER_BASE);
        record_surface("attachment-stencil", REG_A6XX_RB_STENCIL_BUFFER_PITCH, 0);

        // When no explicit MockLayout covered a set 0/1 bindless descriptor heap,
        // still snapshot the raw descriptor bytes at the emitted bindless base.
        if (layouts_.empty()) {
            for (uint32_t set = 0; set < 2; ++set) {
                const auto raw = reg_address(REG_A7XX_SP_GFX_BINDLESS_BASE(set));
                if ((raw & A7XX_SP_GFX_BINDLESS_BASE_DESCRIPTOR_DESC_SIZE__MASK) != BINDLESS_DESCRIPTOR_64B)
                    continue;
                const auto base = raw & A7XX_SP_GFX_BINDLESS_BASE_DESCRIPTOR_ADDR__MASK;
                if (!base)
                    continue;
                if (const auto* hv = find(views_, base, 64, read, 64))
                    record_range("descriptor-heap-raw", *hv, base,
                                 std::min<uint64_t>(512, hv->address + hv->bytes - base), true);
            }
        }
    }

    // The hazards of a patch draw: the tessellator and the shaders write through PC_TESS_BASE without
    // a bound of the API's, two subdraws at a time, and the hull and domain programs run from memory of
    // their own. No reference programs a tiled pass with patches on this generation, and a draw without
    // patches must not leave the stages of one enabled.
    bool patches(uint32_t initiator)
    {
        const uint32_t primitive = initiator & CP_DRAW_INDX_OFFSET_0_PRIM_TYPE__MASK;
        const bool patch = primitive >= DI_PT_PATCHES0;
        const auto enabled = [&](uint32_t config) { return bool(registers_[config] & A6XX_SP_VS_CONFIG_ENABLED); };
        if (patch != bool(initiator & CP_DRAW_INDX_OFFSET_0_TESS_ENABLE) || patch != enabled(REG_A6XX_SP_HS_CONFIG) ||
            patch != enabled(REG_A6XX_SP_DS_CONFIG))
            return false;
        if (!patch)
            return true;
        if (tiled_ || binning_ || !shader(REG_A6XX_SP_HS_BASE, REG_A6XX_SP_HS_INSTR_SIZE, true) ||
            !shader(REG_A6XX_SP_DS_BASE, REG_A6XX_SP_DS_INSTR_SIZE, true))
            return false;
        const uint32_t type = (initiator & CP_DRAW_INDX_OFFSET_0_PATCH_TYPE__MASK) >> CP_DRAW_INDX_OFFSET_0_PATCH_TYPE__SHIFT;
        const uint64_t factor_bytes = type == TESS_QUADS ? 28 : type == TESS_TRIANGLES ? 20 : 0;
        const uint64_t factors = registers_[PC_TF_BUFFER_SIZE(A8XX).reg], params = registers_[PC_HS_BUFFER_SIZE(A8XX).reg];
        const uint64_t base = reg_address(__PC_TESS_BASE<A8XX>({}).reg);
        const auto* view = find(views_, base, factors + params, read | write, 32);
        if (!factor_bytes || !subdraw_size_ || 2 * factor_bytes * subdraw_size_ > factors || !base || !view ||
            !patch_parameters(SB6_HS_SHADER, base, base + factors, params) ||
            !patch_parameters(SB6_DS_SHADER, base, base + factors, params))
            return false;
        record_range("tessellation", *view, base, factors + params, false);
        ++stats.patch_draws;
        return true;
    }

    // The hull (word 2 of its primitive parameters) and the domain stage place patch n at n times the
    // hull's output dwords in the parameter half, wherever those parameters say that half is: two
    // subdraws of them must fit it.
    bool patch_parameters(uint32_t stage, uint64_t factors, uint64_t params, uint64_t param_bytes)
    {
        for (const auto& [slot, range] : ubos_) {
            const auto* view = slot.first == stage && range.second >= 32 ? find(views_, range.first, 32, read) : nullptr;
            if (!view || !view->object->cpu)
                continue;
            const auto words = mapped_words(*view, range.first, 8);
            if ((words[6] | uint64_t(words[7]) << 32) == factors)
                return (words[4] | uint64_t(words[5]) << 32) == params && words[2] &&
                       2 * uint64_t(subdraw_size_) * words[2] * 4 <= param_bytes;
        }
        return false;
    }

    bool draw(uint32_t opcode, std::span<const uint32_t> data)
    {
        if (!shader(REG_A6XX_SP_VS_BASE, REG_A6XX_SP_VS_INSTR_SIZE, true) ||
            !shader(REG_A6XX_SP_PS_BASE, REG_A6XX_SP_PS_INSTR_SIZE, !binning_) ||
            (!override_ && (binning_ || vsc_overflow_)))
            return false;
        if (opcode == CP_DRAW_INDX_OFFSET && data.size() != 3 && data.size() != 7)
            return false;
        if (opcode == CP_DRAW_INDIRECT && (data.size() != 3 || !find(views_, address(data.subspan(1)), 16, read)))
            return false;
        if (opcode == CP_DRAW_INDX_INDIRECT &&
            (data.size() != 6 || !find(views_, address(data.subspan(4)), 20, read)))
            return false;
        if (data.empty() || !patches(data[0]))
            return false;
        // The kind of draw an indirect command is not, or a command that draws nothing.
        if (opcode == CP_DRAW_INDX_OFFSET && (!data[1] || !data[2]))
            return true;
        const auto index_stride = draw_index_stride(data[0]);
        // MAX_INDICES bounds the index DMA whatever the draw's count is; none is the null index buffer.
        const auto index_buffer = [&](uint64_t base, uint64_t max_indices, unsigned alignment) {
            return max_indices ? find(views_, base, max_indices * index_stride, read, alignment) != nullptr : !base;
        };
        if (opcode == CP_DRAW_INDIRECT_MULTI) {
            const auto draw = multi_draw_record(data);
            if (!draw || !find(views_, draw->arguments, draw->record_bytes, read))
                return false;
            if (draw->record_bytes == 20 && !index_buffer(draw->indices, draw->index_count, index_stride))
                return false;
        }
        if (opcode == CP_DRAW_INDX_OFFSET && data.size() == 7 && !index_buffer(address(data.subspan(4)), data[6], index_stride))
            return false;
        if (opcode == CP_DRAW_INDX_INDIRECT && !index_buffer(address(data.subspan(1)) & ~UINT64_C(3), data[3], 1))
            return false;
        if (binning_) {
            ++stats.bin_draws;
        } else {
            ++stats.draws;
            const uint32_t depth_cntl = registers_[REG_A6XX_RB_DEPTH_CNTL];
            const bool depth_never = (depth_cntl & A6XX_RB_DEPTH_CNTL_Z_TEST_ENABLE) &&
                (((depth_cntl & A6XX_RB_DEPTH_CNTL_ZFUNC__MASK) >> A6XX_RB_DEPTH_CNTL_ZFUNC__SHIFT) == FUNC_NEVER);
            if (!depth_never)
                sample_counter_ += samples_per_draw;
            if (record_)
                record(opcode, data);
            if (trace_stencil_)
                trace_stencil_draw();
            const auto heap = reg_address(REG_A7XX_SP_GFX_BINDLESS_BASE(1));
            const auto descriptor = heap & ~UINT64_C(3);
            const auto count = uint32_t(stats.fragment_descriptor.size());
            if (const auto* view = find(views_, descriptor, count * sizeof(uint32_t), read))
                std::ranges::copy(mapped_words(*view, descriptor, count), stats.fragment_descriptor.begin());
            stats.fragment_heap = {};
            if ((heap & A7XX_SP_GFX_BINDLESS_BASE_DESCRIPTOR_DESC_SIZE__MASK) == BINDLESS_DESCRIPTOR_64B) {
                const auto base = heap & A7XX_SP_GFX_BINDLESS_BASE_DESCRIPTOR_ADDR__MASK;
                const auto* view = find(views_, base, sizeof(stats.fragment_heap), read);
                if (view && view->object->cpu)
                    std::ranges::copy(mapped_words(*view, base, stats.fragment_heap.size()), stats.fragment_heap.begin());
            }
        }
        capture_draw_resources(opcode, data, index_stride);
        return layouts_.empty() || check_layouts();
    }

    // The draw for a host content model: attachment 0, the window scissor, the viewport's corners, whether the
    // blend reads the destination, and the fragment textures of bindless set 1 (the first sixteen descriptors).
    void record(uint32_t opcode, std::span<const uint32_t> data) {
        RenderDrawRecord out;
        out.opcode = opcode;
        out.target = reg_address(REG_A6XX_RB_MRT_PITCH(0) + 2);
        out.target_pitch = registers_[REG_A6XX_RB_MRT_PITCH(0)] * 64;
        out.depth = registers_[REG_A6XX_RB_DEPTH_BUFFER_PITCH + 2] | uint64_t(registers_[REG_A6XX_RB_DEPTH_BUFFER_PITCH + 3]) << 32;
        out.depth_format = uint8_t(registers_[REG_A6XX_RB_DEPTH_BUFFER_PITCH - 1] & 7);
        out.separate_stencil = uint8_t(registers_[REG_A6XX_RB_STENCIL_BUFFER_PITCH - 1] & 1);
        out.samples = uint8_t(1u << (registers_[REG_A6XX_RB_RAS_MSAA_CNTL] & 3));
        // The screen scissor: Metal's scissor cut to the viewport (inclusive bottom right).
        const auto tl = registers_[REG_A8XX_GRAS_SC_SCREEN_SCISSOR(0)];
        const auto br = registers_[REG_A8XX_GRAS_SC_SCREEN_SCISSOR(0) + 1];
        const int32_t x0 = int32_t(tl & 0xffff), y0 = int32_t(tl >> 16);
        const int32_t x1 = int32_t(br & 0xffff), y1 = int32_t(br >> 16);
        out.scissor[0] = x0;
        out.scissor[1] = y0;
        out.scissor[2] = x1 >= x0 ? x1 - x0 + 1 : 0;
        out.scissor[3] = y1 >= y0 ? y1 - y0 + 1 : 0;
        // XOFFSET, XSCALE, YOFFSET, YSCALE: the corners before the scale's sign says which way y runs. (A std::map's
        // elements are not adjacent: each register is looked up by its own address.)
        const auto word = [&](uint32_t i) { return registers_[REG_A8XX_GRAS_CL_VIEWPORT(0) + i]; };
        const auto corner = [&](uint32_t offset, uint32_t scale, int sign) {
            float o = 0, s = 0;
            std::memcpy(&o, &offset, sizeof o);
            std::memcpy(&s, &scale, sizeof s);
            return o + sign * s;
        };
        out.viewport[0] = corner(word(0), word(1), -1);
        out.viewport[1] = corner(word(2), word(3), -1);
        out.viewport[2] = corner(word(0), word(1), +1);
        out.viewport[3] = corner(word(2), word(3), +1);
        out.blend_reads_dest = uint8_t(registers_[REG_A6XX_RB_BLEND_CNTL] & A6XX_RB_BLEND_CNTL_BLEND_READS_DEST__MASK);
        out.write_mask = uint8_t((registers_[REG_A6XX_RB_MRT_CONTROL(0)] & A6XX_RB_MRT_CONTROL_COMPONENT_ENABLE__MASK) >>
                                 A6XX_RB_MRT_CONTROL_COMPONENT_ENABLE__SHIFT);
        out.vertices = opcode == CP_DRAW_INDX_OFFSET ? data[2]
                     : opcode == CP_DRAW_INDX_INDIRECT ? data[3] : 0;
        const auto multi = opcode == CP_DRAW_INDIRECT_MULTI ? multi_draw_record(data) : std::nullopt;
        if (opcode == CP_DRAW_INDIRECT || (multi && multi->record_bytes == 16)) {
            const auto arguments = multi ? multi->arguments : address(data.subspan(1));
            if (const auto* v = find(views_, arguments, 16, read); v && v->object->cpu)
                out.arguments = v->object->cpu + arguments - v->object->address;
        }
        if (opcode == CP_DRAW_INDX_OFFSET) {
            out.initiator = data[0];
            out.instances = data[1];
            if (data.size() == 7) {
                out.indices = address(data.subspan(4));
                out.index_limit = data[6];
            }
        }
        out.base_vertex = registers_[REG_A6XX_VFD_INDEX_OFFSET];
        out.base_instance = registers_[REG_A6XX_VFD_INSTANCE_START_OFFSET];
        out.restarts = registers_[REG_A8XX_PC_CNTL] & 1;
        out.restart_index = registers_[REG_A8XX_PC_RESTART_INDEX];
        out.fragment_program = reg_address(REG_A6XX_SP_PS_BASE);
        for (uint32_t i = 0; i < std::size(out.vertex_buffers); ++i)
            out.vertex_buffers[i] = {reg_address(REG_A6XX_VFD_VERTEX_BUFFER_BASE(i)),
                                     registers_[REG_A6XX_VFD_VERTEX_BUFFER_SIZE(i)],
                                     registers_[REG_A6XX_VFD_VERTEX_BUFFER_STRIDE(i)]};
        // The descriptor heaps of the three bindless sets (the pipeline decides which set a stage's textures use).
        for (uint32_t set = 0; set < 3; set++) {
        const auto heap = reg_address(REG_A7XX_SP_GFX_BINDLESS_BASE(set));
        if ((heap & A7XX_SP_GFX_BINDLESS_BASE_DESCRIPTOR_DESC_SIZE__MASK) == BINDLESS_DESCRIPTOR_64B) {
            const auto base = heap & A7XX_SP_GFX_BINDLESS_BASE_DESCRIPTOR_ADDR__MASK;
            for (uint32_t slot = 0; slot < 64; slot++) {
                const auto at = base + slot * 64;
                const auto* view = find(views_, at, 64, read, 64);
                if (!view || !view->object->cpu)
                    break;
                const auto d = mapped_words(*view, at, 16);
                if (set == 1)
                    out.fragment_heap.insert(out.fragment_heap.end(), d.begin(), d.end());
                if (slot >= 16)
                    continue; // only the raw heap: Metal's whole texture table
                const auto pitch = d[6] & A8XX_TEX_MEMOBJ_6_TEX_LINE_OFFSET__MASK;
                const bool buffer = ((d[1] >> 17) & 7) == 4 && d[3];
                if (zero_words(d))
                    continue;   // an empty slot: the heap is indexed by Metal texture index
                if (!pitch && !buffer) {
                    // A sampler: its four TEX_SAMP words, once each (bundle host case dm-142).
                    const std::array<uint32_t, 4> sampler{d[0], d[1], d[2], d[3]};
                    if (std::ranges::find(out.samplers, sampler) == out.samplers.end() && out.samplers.size() < 16)
                        out.samplers.push_back(sampler);
                    continue;
                }
                // A texture descriptor as the compute mock validates one (check_mock_layout); anything else ends the heap.
                const auto type = (d[1] & A8XX_TEX_MEMOBJ_1_TYPE__MASK) >> A8XX_TEX_MEMOBJ_1_TYPE__SHIFT;
                bool texture = ((d[1] >> A8XX_TEX_MEMOBJ_1_DEPTH__SHIFT) && !(d[3] >> 22) && zero_words(d.subspan(10)) &&
                                (type == A6XX_TEX_BUFFER) == buffer && type <= A6XX_TEX_3D) || type == A6XX_TEX_BUFFER;
                for (unsigned shift : {10, 13, 16, 19})
                    texture &= ((d[3] >> shift) & 7) <= A8XX_SWIZ_W;
                if (!texture || !(d[0] | (d[1] & A8XX_TEX_MEMOBJ_1_BASE_HI__MASK)))
                    break;
                const auto width = buffer ? d[2] : d[2] & A8XX_TEX_MEMOBJ_2_WIDTH__MASK;
                const auto height = buffer ? 1 : (d[2] & A8XX_TEX_MEMOBJ_2_HEIGHT__MASK) >> A8XX_TEX_MEMOBJ_2_HEIGHT__SHIFT;
                const std::pair<uint64_t, uint32_t> entry{d[0] | (uint64_t(d[1] & A8XX_TEX_MEMOBJ_1_BASE_HI__MASK) << 32),
                                                          width << 16 | height};
                if (std::find(out.sampled.begin(), out.sampled.end(), entry) == out.sampled.end() && out.sampled.size() < 16)
                    out.sampled.push_back(entry);
            }
        }
        }
        records.push_back(std::move(out));
    }

    std::vector<RenderDrawRecord> records;

    void trace_stencil_draw()
    {
        const auto control = registers_[REG_A6XX_RB_STENCIL_CNTL];
        fprintf(stderr, "mock-stencil-draw info=%u pitch=%u ztest=%u enabled=%u front=%u/%u back=%u/%u "
                        "read=%04x write=%04x refs=%04x\n",
                registers_[REG_A6XX_RB_STENCIL_BUFFER_PITCH - 1], registers_[REG_A6XX_RB_STENCIL_BUFFER_PITCH],
                !!(registers_[REG_A6XX_RB_DEPTH_CNTL] & A6XX_RB_DEPTH_CNTL_Z_TEST_ENABLE),
                control & 3,
                (control & A6XX_RB_STENCIL_CNTL_FUNC__MASK) >> A6XX_RB_STENCIL_CNTL_FUNC__SHIFT,
                (control & A6XX_RB_STENCIL_CNTL_ZPASS__MASK) >> A6XX_RB_STENCIL_CNTL_ZPASS__SHIFT,
                (control & A6XX_RB_STENCIL_CNTL_FUNC_BF__MASK) >> A6XX_RB_STENCIL_CNTL_FUNC_BF__SHIFT,
                (control & A6XX_RB_STENCIL_CNTL_ZPASS_BF__MASK) >> A6XX_RB_STENCIL_CNTL_ZPASS_BF__SHIFT,
                registers_[REG_A6XX_RB_STENCIL_MASK], registers_[REG_A6XX_RB_STENCIL_WRITE_MASK],
                registers_[REG_A6XX_RB_STENCIL_REF_CNTL]);
    }

    std::span<const View> views_;
    std::span<const MockLayout> layouts_;
    std::map<uint32_t, uint32_t> registers_;
    uint32_t bin_bind_ = 0, render_bind_ = 0;
    uint64_t sample_counter_ = 0;
    bool trace_stencil_ = std::getenv("PIANO_PHASE3_TRACE_STENCIL") != nullptr;
    bool binning_ = false, override_ = false, capture_ = false, record_ = false, logical_ = false;
    uint32_t forced_vsc_overflow_ = 0, predicates_ = 0;
    bool vsc_overflow_ = false;
    bool tiled_ = false;
    uint32_t subdraw_size_ = 0;
    std::map<std::pair<uint32_t, uint32_t>, std::pair<uint64_t, uint64_t>> ubos_; // {state block, slot} -> {address, bytes}
    std::array<uint32_t, tiler::num_vsc_pipes> scratch_{};
    bool bindless_dirty_ = false;
};

} // namespace

struct GraphicsMock::State {
    std::atomic<uint64_t> samples_per_draw{1};
    explicit State(MockOptions settings) : options(std::move(settings))
    {
        auto compute = options;
        compute.reject_on = 0; // This wrapper counts both wire submit methods.
        compute.layouts.clear();
        compute.nested = &nested;
        compute.context = this;
        compute.layout_for_attempt = [](void* state, uint64_t) {
            return static_cast<State*>(state)->layouts();
        };
        if (options.complete)
            compute.complete = [](void* state, const MockDispatch& dispatch) {
                const auto& config = static_cast<State*>(state)->options;
                config.complete(config.context, dispatch);
            };
        if (options.observe_layout)
            compute.observe_layout = [](void* state, const MockLayoutResult& result) {
                const auto& config = static_cast<State*>(state)->options;
                config.observe_layout(config.context, result);
            };
        base = make_mock(std::move(compute));
    }
    MockOptions options;
    a830::detail::MockNested nested; // of base
    std::shared_ptr<a830::detail::Transport> base;
    std::mutex mutex;
    std::condition_variable fence_cv, waiter_cv;
    std::map<uint64_t, Object> objects;
    struct Copy {
        uint64_t dst_handle = 0, dst_alloc_id = 0, dst_offset = 0;
        uint64_t src_handle = 0, src_alloc_id = 0, src_offset = 0;
        bool has_src = false;
        uint32_t value = 0;
        size_t bytes = 4;
    };
    struct Transfers {
        uint32_t compute = 0; // the inner job of a compute IB
        std::vector<Copy> linear;
        std::vector<std::function<void()>> images;
    };
    struct InFlightSubmission {
        uint32_t fence = 0;
        uint64_t logical_id = 0;
        std::map<uint64_t, uint64_t> written; // handle -> alloc_id
        std::vector<Transfers> transfers;
        struct Endpoint {
            uint64_t handle = 0, alloc_id = 0, offset = 0;
            bool stage = false; // a third sample: the binning-end stamp of a stage-split pass
        };
        // One per timed primary IB: a batched job runs several passes' IBs.
        std::vector<Endpoint> endpoints;
        bool has_endpoints = false;
        bool snapshotted = false;
        std::vector<BoSnapshot> bos;
        std::vector<RangeSnapshot> ranges;
        std::vector<DescriptorHeapSnapshot> descriptor_heaps;
    };
    std::deque<InFlightSubmission> in_flight;
    std::set<uint64_t> discarded_fences;
    std::set<uint64_t> retired_fences;
    std::vector<RetireViolation> violations;
    std::map<uint64_t, HeapReservation> heap_reservations;
    SubmissionStats stats;
    uint32_t fence = UINT32_MAX - 2;
    uint32_t max_in_flight = 0;
    uint64_t sequence = 0;
    uint64_t attempts = 0;
    uint64_t next_alloc_id = 0;
    uint64_t next_heap_res_id = 0;
    uint64_t discard_epoch = 0;
    size_t held_waiters = 0;
    size_t release_credits = 0;
    bool tagged = true;
    uint32_t force_overflow = 0;
    bool hold_fences = false;
    bool capture_snapshots = false;
    bool record_ibs = false;
    struct PerfSlot { uint16_t lo = 0; uint32_t refs = 0; };
    std::map<uint32_t, PerfSlot> perf_slots;
    bool perf_supported = true;
    unsigned perf_calls = 0;
    std::vector<std::vector<uint32_t>> executed_ibs;
    bool record_draws = false, logical_tiles = false;
    std::vector<RenderDrawRecord> draw_records;

    bool should_snapshot() const { return max_in_flight > 0 || hold_fences || capture_snapshots; }

    void attach_heap_refs(RangeSnapshot& range) const
    {
        for (const auto& [id, res] : heap_reservations) {
            if (res.active && intervals_overlap(range.iova, range.bytes, res.iova, res.bytes))
                range.heap_refs.push_back({.id = id, .owner = res.owner});
        }
    }

    // One IB of a job as a job of its own for the compute mock, which checks every packet and descriptor. The BOs are those the
    // whole job names.
    bool submit_nested(const void* record, size_t record_bytes, const NativeAdrenoAbiSubmitBuffer& ib, std::span<const View> views,
                       std::span<const uint32_t> words, uint32_t& fence, InFlightSubmission::Endpoint& stamps)
    {
        using namespace a830::detail;
        // The compute engine's time stamps lie in a BO of its own: the first one after the thread selection. A raw IB may have none.
        Packet packet{};
        auto rest = words;
        if (read_packet(rest, packet) && !packet.register_write && packet.id == CP_THREAD_CONTROL &&
            read_packet(rest, packet) && !packet.register_write && packet.id == CP_REG_TO_MEM && packet.payload.size() == 3) {
            const auto iova = address(packet.payload.subspan(1));
            const auto* view = find(views, iova, 16, write);
            if (!view || !view->object->cpu || view->object->imported)
                return false;
            stamps = {view->object->handle, view->object->alloc_id, iova - view->object->address};
        }

        NativeAdrenoAbiSubmitJob outer{};
        uint64_t pins_offset = 0;
        if (!NativeAdrenoSubmitJobLayout(record, record_bytes, outer, pins_offset))
            return false;
        std::vector<uint64_t> pins(outer.pin_count);
        std::memcpy(pins.data(), static_cast<const std::byte*>(record) + pins_offset, pins.size() * sizeof(uint64_t));
        NativeAdrenoSubmitCommands whole;
        NativeAdrenoDecodeSubmitJob(record, outer, whole);
        for (uint32_t i = 0; i < whole.buffer_count; ++i)
            pins.push_back(whole.buffers[i].handle);
        NativeAdrenoSubmitCommands inner{};
        inner.buffer_count = 1;
        inner.buffers[0] = ib;
        std::vector<uint64_t> packed(NativeAdrenoAbiSubmitJobBytes(1, 0, uint32_t(pins.size())) / sizeof(uint64_t));
        if (!NativeAdrenoEncodeSubmitJob(inner, pins.data(), uint32_t(pins.size()), 0, packed.data(), packed.size() * sizeof(uint64_t)))
            return false;
        NativeAdrenoAbiSubmitReply answer{};
        size_t answer_bytes = sizeof(answer);
        nested.active = true;
        const auto status = base->call(NativeAdrenoMethodSubmitJob, packed.data(), packed.size() * sizeof(uint64_t),
                                       &answer, &answer_bytes);
        nested.active = false;
        fence = uint32_t(answer.fence);
        return status == kIOReturnSuccess;
    }

    void finish_nested(uint32_t fence, bool drop)
    {
        if (!fence)
            return;
        NativeAdrenoAbiWaitFence wait{fence, 1};
        nested = {true, drop};
        base->call(NativeAdrenoMethodWaitFence, &wait, sizeof(wait), nullptr, nullptr);
        nested = {};
    }

    void write_endpoints(InFlightSubmission& sub)
    {
        if (!sub.has_endpoints)
            return;
        sub.has_endpoints = false;
        for (const auto& endpoint : sub.endpoints) {
            const auto found = objects.find(endpoint.handle);
            if (found == objects.end() || found->second.alloc_id != endpoint.alloc_id ||
                !found->second.cpu || endpoint.offset + (endpoint.stage ? 24 : 16) > found->second.bytes)
                continue;
            auto* dst = const_cast<std::byte*>(found->second.cpu) + endpoint.offset;
            const auto end = a830::detail::timing::mock_counter_now();
            const auto begin = end - (endpoint.stage ? 2 : 1);
            const uint64_t samples[3] = {begin, end, end - 1};
            if (reinterpret_cast<uintptr_t>(dst) % alignof(uint64_t)) {
                std::memcpy(dst, samples, endpoint.stage ? 24 : 16);
            } else {
                auto* at = reinterpret_cast<uint64_t*>(dst);
                __atomic_store_n(at, samples[0], __ATOMIC_RELAXED);
                __atomic_store_n(at + 1, samples[1], __ATOMIC_RELAXED);
                if (endpoint.stage)
                    __atomic_store_n(at + 2, samples[2], __ATOMIC_RELAXED);
            }
        }
    }

    bool verify_submission(const InFlightSubmission& sub, std::vector<RetireViolation>* out)
    {
        if (!sub.snapshotted)
            return true;
        bool all_bos_live = true;
        auto emit = [&](uint64_t handle, uint64_t iova, uint64_t bytes,
                        std::string kind, std::string reason, std::string detail) {
            RetireViolation v{sub.fence, sub.logical_id, handle, iova, bytes,
                              std::move(kind), std::move(reason), std::move(detail)};
            violations.push_back(v);
            if (out)
                out->push_back(std::move(v));
        };

        for (const auto& bo : sub.bos) {
            if (bo.freed_in_flight) {
                all_bos_live = false;
                emit(bo.handle, bo.iova, bo.bytes, "bo", "unmapped-or-freed",
                     "BO handle=" + std::to_string(bo.handle) + " alloc_id=" + std::to_string(bo.alloc_id) +
                     " freed while submission was in flight");
            }
            if (bo.iova_overlapped_in_flight) {
                all_bos_live = false;
                emit(bo.handle, bo.iova, bo.bytes, "bo", "iova-reused",
                     "IOVA overlapped by handle=" + std::to_string(bo.overlap_handle) +
                     " alloc_id=" + std::to_string(bo.overlap_alloc_id) +
                     " at " + hex64(bo.overlap_iova));
            }
            if (bo.cpu_unmapped_in_flight) {
                all_bos_live = false;
                emit(bo.handle, bo.iova, bo.bytes, "bo", "cpu-unmapped",
                     "BO CPU mapping unmapped while submission was in flight");
            }
            const auto found = objects.find(bo.handle);
            if (found == objects.end()) {
                all_bos_live = false;
                if (!bo.freed_in_flight)
                    emit(bo.handle, bo.iova, bo.bytes, "bo", "unmapped-or-freed",
                         "BO missing at retire time");
                continue;
            }
            const auto& obj = found->second;
            if (obj.alloc_id != bo.alloc_id) {
                all_bos_live = false;
                emit(bo.handle, bo.iova, bo.bytes, "bo", "handle-reused",
                     "expected alloc_id=" + std::to_string(bo.alloc_id) +
                     " live alloc_id=" + std::to_string(obj.alloc_id));
                continue;
            }
            if (obj.address != bo.iova || obj.bytes != bo.bytes) {
                all_bos_live = false;
                emit(bo.handle, bo.iova, bo.bytes, "bo", "mapping-changed",
                     "expected " + hex64(bo.iova) + "+" + std::to_string(bo.bytes) +
                     " live " + hex64(obj.address) + "+" + std::to_string(obj.bytes));
            }
            if (!bo.imported && !obj.cpu && !bo.cpu_unmapped_in_flight) {
                all_bos_live = false;
                emit(bo.handle, bo.iova, bo.bytes, "bo", "cpu-unmapped",
                     "BO CPU mapping absent at retire time");
            }
        }

        for (const auto& r : sub.ranges) {
            for (const auto& hr : r.heap_refs) {
                if (hr.released) {
                    emit(r.handle, r.iova, r.bytes, r.kind, "heap-range-released",
                         "reservation=" + std::to_string(hr.id) + " owner=" + hr.owner +
                         " site=" + hr.release_site);
                }
                if (hr.reused) {
                    emit(r.handle, r.iova, r.bytes, r.kind, "heap-range-reused",
                         "reservation=" + std::to_string(hr.id) + " owner=" + hr.owner +
                         " aliased_by=" + std::to_string(hr.reuse_id) + " (" + hr.reuse_owner + ")");
                }
            }
            const auto found = objects.find(r.handle);
            if (found == objects.end() || found->second.alloc_id != r.alloc_id ||
                !found->second.address || r.iova < found->second.address ||
                r.iova - found->second.address > found->second.bytes ||
                r.bytes > found->second.bytes - (r.iova - found->second.address)) {
                emit(r.handle, r.iova, r.bytes, r.kind, "unmapped-or-reused",
                     "referenced range is no longer backed by its submit-time BO");
                continue;
            }
            const auto& obj = found->second;
            if (!r.check_bytes)
                continue;
            const uint64_t avail = obj.imported ? obj.bytes : obj.cpu_bytes;
            const uint64_t offset = r.iova - obj.address;
            if (!obj.cpu || offset > avail || r.bytes > avail - offset) {
                emit(r.handle, r.iova, r.bytes, r.kind, "cpu-unmapped",
                     "CPU mapping unavailable for byte comparison at retire time");
                continue;
            }
            const auto* live = obj.cpu + offset;
            if (!r.exact_bytes.empty()) {
                if (std::memcmp(live, r.exact_bytes.data(), r.exact_bytes.size()) != 0) {
                    size_t diff = 0;
                    while (diff < r.exact_bytes.size() && live[diff] == r.exact_bytes[diff])
                        ++diff;
                    const size_t word_off = diff & ~size_t(3);
                    uint32_t before = 0, after = 0;
                    const size_t n = std::min<size_t>(4, r.exact_bytes.size() - word_off);
                    std::memcpy(&before, r.exact_bytes.data() + word_off, n);
                    std::memcpy(&after, live + word_off, n);
                    emit(r.handle, r.iova, r.bytes, r.kind, "bytes-modified",
                         "first_diff=+0x" + hex64(diff).substr(2) +
                         " submit=" + hex32(before) + " retire=" + hex32(after));
                }
            } else if (r.bytes > kExactSnapshotLimit) {
                const auto cur = digest_bytes(live, size_t(r.bytes));
                if (cur.hash_a != r.digest.hash_a || cur.hash_b != r.digest.hash_b ||
                    std::memcmp(cur.head.data(), r.digest.head.data(), r.digest.head_len) != 0 ||
                    std::memcmp(cur.tail.data(), r.digest.tail.data(), r.digest.tail_len) != 0) {
                    emit(r.handle, r.iova, r.bytes, r.kind, "bytes-modified",
                         "digest mismatch submit=" + hex64(r.digest.hash_a) + "/" + hex64(r.digest.hash_b) +
                         " retire=" + hex64(cur.hash_a) + "/" + hex64(cur.hash_b));
                }
            }
        }

        for (const auto& dh : sub.descriptor_heaps) {
            const auto found = objects.find(dh.handle);
            if (found == objects.end() || found->second.alloc_id != dh.alloc_id ||
                !found->second.cpu || found->second.imported ||
                !GpuRange{found->second.address, found->second.cpu_bytes}.contains(dh.heap_iova, dh.bytes, 64)) {
                emit(dh.handle, dh.heap_iova, dh.bytes, "descriptor-slot", "unmapped-or-reused",
                     "bindless descriptor heap unmapped or reused before retire");
                continue;
            }
            const auto& obj = found->second;
            const auto live_words = std::span<const uint32_t>(
                reinterpret_cast<const uint32_t*>(obj.cpu + (dh.heap_iova - obj.address)),
                dh.bytes / sizeof(uint32_t));
            if (live_words.size() == dh.submit_words.size()) {
                for (size_t i = 0; i < live_words.size(); ++i) {
                    if (live_words[i] != dh.submit_words[i]) {
                        emit(dh.handle, dh.heap_iova, dh.bytes, "descriptor-slot", "descriptor-words-modified",
                             "slot=" + std::to_string(i / 16) + " dw=" + std::to_string(i % 16) +
                             " submit=" + hex32(dh.submit_words[i]) + " retire=" + hex32(live_words[i]));
                        break;
                    }
                }
            }
            const auto live_locate = [&](uint64_t addr, uint64_t length, unsigned alignment,
                                         bool writable) -> std::optional<MockAddress> {
                for (const auto& [h, bo] : objects) {
                    if (bo.address && (!writable || !bo.read_only) &&
                        GpuRange{bo.address, bo.bytes}.contains(addr, length, alignment))
                        return MockAddress{h, addr - bo.address};
                }
                return std::nullopt;
            };
            MockLayoutResult live_result;
            if (!check_mock_layout(dh.layout, dh.heap_iova, dh.bind, live_words, live_locate, live_result)) {
                emit(dh.handle, dh.heap_iova, dh.bytes, "descriptor-slot", "invalid-at-retire",
                     "check_mock_layout rejected descriptor heap at retire time (bind=" +
                     std::to_string(dh.bind) + ")");
            }
        }
        return all_bos_live;
    }

    void retire_submission(std::deque<InFlightSubmission>::iterator it, std::vector<RetireViolation>* out)
    {
        auto sub = std::move(*it);
        in_flight.erase(it);
        const bool all_bos_live = verify_submission(sub, out);
        if (all_bos_live) {
            for (const auto& step : sub.transfers) {
                finish_nested(step.compute, false);
                for (const auto& copy : step.linear) {
                    const auto dst_it = objects.find(copy.dst_handle);
                    if (dst_it == objects.end() || dst_it->second.alloc_id != copy.dst_alloc_id ||
                        !dst_it->second.cpu || copy.dst_offset + copy.bytes > dst_it->second.bytes)
                        continue;
                    auto* dst = const_cast<std::byte*>(dst_it->second.cpu) + copy.dst_offset;
                    if (copy.has_src) {
                        const auto src_it = objects.find(copy.src_handle);
                        if (src_it == objects.end() || src_it->second.alloc_id != copy.src_alloc_id ||
                            !src_it->second.cpu || copy.src_offset + copy.bytes > src_it->second.bytes)
                            continue;
                        std::memmove(dst, src_it->second.cpu + copy.src_offset, copy.bytes);
                    } else {
                        std::memmove(dst, &copy.value, copy.bytes);
                    }
                }
                for (const auto& copy : step.images)
                    copy();
            }
        }
        for (const auto& step : sub.transfers)
            finish_nested(step.compute, true); // Those that did not run above.
        write_endpoints(sub);
        for (const auto& [handle, alloc_id] : sub.written) {
            const auto found = objects.find(handle);
            if (found != objects.end() && found->second.alloc_id == alloc_id) {
                found->second.generation += UINT64_C(1) << 32;
                stats.imported_writes += found->second.imported;
            }
        }
        retired_fences.insert(sub.fence);
        ++stats.retired;
    }

    std::vector<MockLayout> layouts() const
    {
        if (options.layout_for_attempt)
            return options.layout_for_attempt(options.context, attempts);
        auto current = options.layouts;
        std::erase_if(current, [this](auto& layout) {
            if (layout.key.submission && layout.key.submission != attempts)
                return true;
            layout.key.submission = attempts;
            return false;
        });
        return current;
    }

    SubmissionTrace inspect(const NativeAdrenoSubmitCommands& req, const NativeAdrenoSubmitCommands* manifest,
                            bool copy, const void* record, size_t record_bytes)
    {
        SubmissionTrace trace;
        std::vector<View> views;
        if (manifest) {
            trace.logical_id = manifest->manifest_seq;
            trace.manifest_flags = manifest->manifest_flags;
            constexpr size_t limit = NativeAdrenoAbiMaxAccesses;
            for (size_t i = 0; i < std::min<size_t>(manifest->access_count, limit); ++i) {
                const auto& entry = manifest->accesses[i];
                const auto object = objects.find(entry.handle);
                const uint64_t offset = uint64_t(entry.offset_pages) * page;
                const uint64_t bytes = uint64_t(entry.pages_and_flags & NativeAdrenoAccessPageCountMask) * page;
                if (object != objects.end() && object->second.address &&
                    offset <= object->second.bytes && bytes <= object->second.bytes - offset)
                    views.push_back({object->second.address + offset, bytes, entry.pages_and_flags, &object->second});
            }
            add_undeclared(views, objects, *manifest, limit);
            views = with_pinned(std::move(views), objects, record, record_bytes);
        } else {
            for (auto& [handle, object] : objects)
                if (object.address)
                    views.push_back({object.address, object.bytes, read | (object.read_only ? 0u : write), &object});
        }
        TraceWalker walker(views, trace, copy);
        if (req.buffer_count > NativeAdrenoAbiMaxBuffers)
            trace.flags |= trace_malformed;
        for (size_t i = 0; i < std::min<size_t>(req.buffer_count, NativeAdrenoAbiMaxBuffers); ++i) {
            const auto& ib = req.buffers[i];
            walker.ib(ib.handle, ib.iova, ib.bytes);
        }
        if (manifest && copy)
            walker.manifest(*manifest);
        trace.engine = walker.engine();
        if (!trace.logical_id)
            trace.logical_id = trace.tag;
        return trace;
    }

    // record/record_bytes: the SubmitJob record as received, forwarded unchanged on the compute path.
    IOReturn submit(const NativeAdrenoSubmitCommands& req, const void* record, size_t record_bytes, void* out, size_t* out_bytes,
                    TraceEngine engine)
    {
        const size_t limit = max_in_flight ? size_t(max_in_flight) : std::max<size_t>(1u, options.max_jobs);
        if (in_flight.size() >= limit)
            return kIOReturnBusy;
        constexpr size_t capacity = NativeAdrenoAbiMaxAccesses;
        if (!req.buffer_count || req.buffer_count > NativeAdrenoAbiMaxBuffers ||
            req.access_count > capacity ||
            (req.manifest_seq && req.manifest_seq <= sequence))
            return kIOReturnBadArgument;

        std::vector<View> views;
        std::set<uint64_t> seen;
        std::map<uint64_t, uint64_t> writes;
        for (unsigned i = 0; i < req.access_count; ++i) {
            const auto& entry = req.accesses[i];
            const auto found = objects.find(entry.handle);
            const auto bytes = uint64_t(entry.pages_and_flags & NativeAdrenoAccessPageCountMask) * page;
            const auto offset = uint64_t(entry.offset_pages) * page;
            const auto flags = entry.pages_and_flags & (read | write);
            if (found == objects.end() || !found->second.address ||
                !bytes || !flags || offset > found->second.bytes || bytes > found->second.bytes - offset ||
                !seen.insert(entry.handle).second || ((flags & write) && found->second.read_only))
                return kIOReturnBadArgument;
            auto& object = found->second;
            views.push_back({object.address + offset, bytes, flags, &object});
            if (flags & write)
                writes.emplace(entry.handle, object.alloc_id);
        }
        add_undeclared(views, objects, req, capacity);
        const auto compute_views = engine == TraceEngine::compute ? with_pinned(views, objects, record, record_bytes) : views;
        // Each executable entry is a primary IB.
        for (unsigned i = 0; i < req.buffer_count; ++i) {
            const auto& entry = req.buffers[i];
            const auto* ib = find(compute_views, entry.iova, entry.bytes, read);
            const auto object = objects.find(entry.handle);
            if (!ib || object == objects.end() || ib->object != &object->second ||
                !ib->object->cpu || ib->object->imported || entry.bytes > 0xfffff * 4 ||
                !entry.bytes || entry.bytes % 4)
                return kIOReturnBadArgument;
        }
        // The compute engine's own jobs carry no manifest. A render job can hold compute IBs between its passes.
        if (engine == TraceEngine::compute && !req.manifest_flags) {
            const auto status = base->call(NativeAdrenoMethodSubmitJob, record, record_bytes, out, out_bytes);
            if (status == kIOReturnSuccess && req.manifest_seq)
                sequence = std::max(sequence, req.manifest_seq);
            return status;
        }
        const auto expected = layouts();
        const bool snap = should_snapshot();
        Interpreter interpreter(views, expected, snap, force_overflow, record_draws, logical_tiles);
        interpreter.samples_per_draw = samples_per_draw;
        std::vector<Transfers> transfers;
        std::vector<InFlightSubmission::Endpoint> endpoints;
        std::array<bool, NativeAdrenoAbiMaxBuffers> blit_ibs{}, compute_ibs{};
        size_t pass = 0;
        // Compute IBs already handed to the compute mock when a later IB turns out invalid.
        struct Undo {
            State& state;
            std::vector<Transfers>& transfers;
            bool keep = false;
            ~Undo()
            {
                if (!keep)
                    for (const auto& step : transfers)
                        state.finish_nested(step.compute, true);
            }
        } undo{*this, transfers};
        for (unsigned i = 0; i < req.buffer_count; ++i) {
            const auto& entry = req.buffers[i];
            const auto* ib = find(compute_views, entry.iova, entry.bytes, read);
            auto words = mapped_words(*ib, entry.iova, uint32_t(entry.bytes / 4));
            if (snap)
                interpreter.record_range("ib-primary", *ib, entry.iova, entry.bytes, true);
            Transfers step;
            if (engine == TraceEngine::compute) {
                SubmissionTrace alone;
                TraceWalker walker(compute_views, alone, false);
                walker.ib(entry.handle, entry.iova, entry.bytes);
                if (walker.engine() == TraceEngine::compute) {
                    InFlightSubmission::Endpoint stamps;
                    if (!submit_nested(record, record_bytes, entry, compute_views, words, step.compute, stamps))
                        return kIOReturnBadArgument;
                    if (stamps.handle)
                        endpoints.push_back(stamps);
                    transfers.push_back(std::move(step));
                    compute_ibs[pass++] = true;
                    if (record_ibs)
                        executed_ibs.emplace_back(words.begin(), words.end());
                    continue;
                }
            }
            if (!find(views, entry.iova, entry.bytes, read))
                return kIOReturnBadArgument;
            std::array<std::byte*, 3> stamps{};
            std::vector<uint32_t> plain;
            if (!unwrap_timing(words, *ib, entry.iova, plain, stamps))
                return kIOReturnBadArgument;
            if (stamps[0]) {
                words = plain;
                endpoints.push_back({ib->object->handle, ib->object->alloc_id,
                                     uint64_t(stamps[0] - ib->object->cpu), stamps[2] != nullptr});
            }
            std::vector<blit::BlitPacket> packets;
            if (blit::decode_blit_stream(words, {}, packets, nullptr)) {
                auto locate_copy = [&](uint64_t iova, size_t bytes, uint32_t flags)
                    -> std::optional<std::tuple<uint64_t, uint64_t, uint64_t>> {
                    const auto* view = find(views, iova, bytes, flags);
                    if (!view || !view->object->cpu)
                        return std::nullopt;
                    if (snap)
                        interpreter.record_range(flags & write ? "blit-dst" : "blit-src", *view, iova, bytes,
                                                 !(view->flags & write));
                    return std::tuple{view->object->handle, view->object->alloc_id, iova - view->object->address};
                };
                for (const auto& packet : packets) {
                    if (packet.kind == blit::BlitPacketKind::MemToMem || packet.kind == blit::BlitPacketKind::Memcpy) {
                        const auto dst = locate_copy(packet.address, packet.copy_bytes, write);
                        const auto src = locate_copy(packet.src, packet.copy_bytes, read);
                        if (!dst || !src)
                            return kIOReturnBadArgument;
                        const auto [dh, da, doff] = *dst;
                        const auto [sh, sa, soff] = *src;
                        step.linear.push_back({dh, da, doff, sh, sa, soff, true, 0, packet.copy_bytes});
                    } else if (packet.kind == blit::BlitPacketKind::MemWrite) {
                        const auto dst = locate_copy(packet.address, packet.data.size_bytes(), write);
                        if (!dst)
                            return kIOReturnBadArgument;
                        const auto [dh, da, doff] = *dst;
                        for (size_t i = 0; i < packet.data.size(); ++i)
                            step.linear.push_back({dh, da, doff + i * sizeof(uint32_t), 0, 0, 0, false, packet.data[i], 4});
                    }
                }
                if (step.linear.empty())
                    return kIOReturnBadArgument;
            } else if (!interpreter.decode(words)) {
                return kIOReturnBadArgument;
            }
            step.images.swap(interpreter.image_copies);
            const bool has_copy = !step.linear.empty() || !step.images.empty();
            blit_ibs[pass++] = has_copy;
            if (has_copy)
                transfers.push_back(std::move(step));
            if (record_ibs)
                executed_ibs.emplace_back(words.begin(), words.end());
        }
        const bool joined = std::ranges::find(compute_ibs, true) != compute_ibs.end();
        for (const auto& layout : expected)   // The compute mock has checked those of its own IBs.
            if (!(joined && layout.key.stage == MockStage::compute) &&
                !observed_mock_layout(layout, interpreter.indexed_layouts))
                return kIOReturnBadArgument;

        std::array<streamwalk::Buffer, NativeAdrenoAbiMaxBuffers> walked{};
        for (unsigned i = 0; i < req.buffer_count; ++i)
            walked[i] = {req.buffers[i].iova, uint32_t(req.buffers[i].bytes / 4)};
        // Not find(): a lookup there marks an undeclared object for the submission's snapshot.
        streamwalk::require_finishable("render", std::span(walked).first(req.buffer_count),
            [&](uint64_t iova, uint32_t dwords) -> std::span<const uint32_t> {
                for (const auto& view : compute_views)
                    if ((view.flags & read) && view.object->cpu && !view.object->imported &&
                        a830::detail::GpuRange{view.address, view.bytes}.contains(iova, uint64_t(dwords) * 4, 4))
                        return mapped_words(view, iova, dwords);
                return {};
            });
        ++stats.walked;

        uint32_t next = fence == UINT32_MAX ? 1 : fence + 1;
        discarded_fences.erase(next);
        retired_fences.erase(next);
        const auto status = reply(out, out_bytes, NativeAdrenoAbiSubmitReply{next});
        if (status != kIOReturnSuccess)
            return status;
        undo.keep = true;
        const auto computes = std::ranges::count(compute_ibs, true);
        stats.computes += computes;
        stats.last_compute_ibs = compute_ibs;
        stats.passes += req.buffer_count - computes;
        stats.batched_jobs += req.buffer_count > 1;
        stats.last_ib_count = uint32_t(req.buffer_count);
        stats.last_blit_ibs = blit_ibs;
        if (options.observe_layout)
            for (const auto& layout : interpreter.indexed_layouts)
                options.observe_layout(options.context, layout);

        InFlightSubmission sub;
        sub.fence = fence = next;
        sub.logical_id = req.manifest_seq;
        sub.written = std::move(writes);
        sub.transfers = std::move(transfers);
        sub.has_endpoints = !endpoints.empty();
        sub.endpoints = std::move(endpoints);
        if (snap) {
            sub.snapshotted = true;
            sub.bos.reserve(views.size());
            for (const auto& v : views) {
                if (v.implicit && !v.touched)
                    continue;
                sub.bos.push_back({
                    .handle = v.object->handle,
                    .alloc_id = v.object->alloc_id,
                    .iova = v.object->address,
                    .bytes = v.object->bytes,
                    .flags = v.flags,
                    .imported = v.object->imported,
                    .read_only = v.object->read_only,
                });
            }
            sub.ranges = std::move(interpreter.ranges);
            for (auto& r : sub.ranges)
                attach_heap_refs(r);
            sub.descriptor_heaps = std::move(interpreter.descriptor_heaps);
        }
        in_flight.push_back(std::move(sub));
        stats.peak_in_flight = std::max<uint32_t>(stats.peak_in_flight, uint32_t(in_flight.size()));
        sequence = std::max(sequence, req.manifest_seq);
        stats.blits += std::ranges::any_of(blit_ibs, [](bool blit) { return blit; });
        if (interpreter.saw_vsc_test)
            force_overflow = 0;
        for (const auto& [slot_iova, acc] : interpreter.visibility_accum) {
            if (!acc.view || !acc.view->object->cpu)
                continue;
            auto* base = const_cast<std::byte*>(acc.view->object->cpu) + (slot_iova - acc.view->object->address);
            uint64_t qwords[3]{};
            std::memcpy(qwords, base, sizeof(qwords));
            if (acc.has_begin)
                qwords[0] = acc.begin;
            if (acc.has_end) {
                qwords[1] += acc.delta;
                qwords[2] = acc.end;
            }
            std::memcpy(base, qwords, sizeof(qwords));
        }
        ++stats.submitted;
        stats.draws += interpreter.stats.draws;
        if (interpreter.stats.draws)
            stats.fragment_descriptor = interpreter.stats.fragment_descriptor;
        stats.bin_draws += interpreter.stats.bin_draws;
        stats.patch_draws += interpreter.stats.patch_draws;
        stats.ib_calls += interpreter.stats.ib_calls;
        stats.tiles += interpreter.stats.tiles;
        stats.bin_selects += interpreter.stats.bin_selects;
        stats.resolves += interpreter.stats.resolves;
        stats.linear_copies += interpreter.stats.linear_copies;
        stats.visibility_queries += interpreter.stats.visibility_queries;
        if (interpreter.stats.draws) {
            stats.fragment_heap = interpreter.stats.fragment_heap;
            stats.fragment_inputs = interpreter.stats.fragment_inputs;
        }
        stats.max_manifest = std::max(stats.max_manifest, req.access_count);
        stats.max_buffers = std::max(stats.max_buffers, req.buffer_count);
        // Only an accepted submission's draws are output.
        for (auto& record : interpreter.take_records())
            draw_records.push_back(std::move(record));
        return kIOReturnSuccess;
    }
};

std::vector<GraphicsMock::Binding> GraphicsMock::bindings(uint64_t iova) const
{
    auto& s = *state_;
    std::lock_guard guard(s.mutex);
    std::vector<Binding> result;
    for (const auto& [handle, object] : s.objects)
        if (object.address == iova)
            for (const auto& page : a830::detail::mock_bindings(*s.base, handle)) {
                const auto memory = s.objects.find(page.memory);
                result.push_back({memory == s.objects.end() ? page.memory : memory->second.address, page.page});
            }
    return result;
}

GraphicsMock::GraphicsMock(bool tagged, a830::detail::MockOptions options)
    : state_(std::make_unique<State>(options)) { state_->tagged = tagged; }
GraphicsMock::~GraphicsMock() = default;

IOReturn GraphicsMock::call(unsigned method, const void* in, size_t in_bytes,
                            void* out, size_t* out_bytes)
{
    return call_impl(method, in, in_bytes, out, out_bytes, nullptr);
}

IOReturn GraphicsMock::submit_traced(unsigned method, const void* in, size_t in_bytes,
                                    void* out, size_t* out_bytes, SubmissionTrace& trace)
{
    return call_impl(method, in, in_bytes, out, out_bytes, &trace);
}

void GraphicsMock::discard_pending()
{
    auto& s = *state_;
    std::lock_guard guard(s.mutex);
    for (const auto& sub : s.in_flight) {
        s.discarded_fences.insert(sub.fence);
        for (const auto& step : sub.transfers)
            s.finish_nested(step.compute, true);
    }
    s.in_flight.clear();
    ++s.discard_epoch;
    s.fence_cv.notify_all();
}

void GraphicsMock::set_deferred_retire(uint32_t max_in_flight)
{
    std::lock_guard guard(state_->mutex);
    state_->max_in_flight = max_in_flight;
}

void GraphicsMock::set_hold_fences(bool hold)
{
    std::lock_guard guard(state_->mutex);
    state_->hold_fences = hold;
    if (!hold)
        state_->fence_cv.notify_all();
}

bool GraphicsMock::wait_for_held_fence(uint64_t timeout_ms)
{
    auto& s = *state_;
    std::unique_lock guard(s.mutex);
    return s.waiter_cv.wait_for(guard, std::chrono::milliseconds(timeout_ms), [&] {
        return s.held_waiters > 0;
    });
}

void GraphicsMock::release_next_fence()
{
    auto& s = *state_;
    std::lock_guard guard(s.mutex);
    ++s.release_credits;
    s.fence_cv.notify_one();
}

void GraphicsMock::set_capture_snapshots(bool enabled)
{
    std::lock_guard guard(state_->mutex);
    state_->capture_snapshots = enabled;
}

void GraphicsMock::set_samples_per_draw(uint64_t samples) { state_->samples_per_draw = samples; }

void GraphicsMock::set_perf_counters(bool supported)
{
    std::lock_guard guard(state_->mutex);
    state_->perf_supported = supported;
}

unsigned GraphicsMock::perf_counters_held() const
{
    std::lock_guard guard(state_->mutex);
    unsigned held = 0;
    for (const auto& [key, slot] : state_->perf_slots)
        held += slot.refs;
    return held;
}

unsigned GraphicsMock::perf_calls() const
{
    std::lock_guard guard(state_->mutex);
    return state_->perf_calls;
}

void GraphicsMock::set_record_ibs(bool enabled)
{
    std::lock_guard guard(state_->mutex);
    state_->record_ibs = enabled;
}

std::vector<std::vector<uint32_t>> GraphicsMock::executed_ibs() const
{
    std::lock_guard guard(state_->mutex);
    return state_->executed_ibs;
}

void GraphicsMock::set_record_draws(bool enabled, bool logical_tiles)
{
    std::lock_guard guard(state_->mutex);
    state_->record_draws = enabled;
    state_->logical_tiles = logical_tiles;
}

std::vector<RenderDrawRecord> GraphicsMock::take_draw_records()
{
    std::lock_guard guard(state_->mutex);
    return std::exchange(state_->draw_records, {});
}

bool GraphicsMock::retire_oldest(std::vector<RetireViolation>* out)
{
    auto& s = *state_;
    std::lock_guard guard(s.mutex);
    if (s.in_flight.empty())
        return false;
    s.retire_submission(s.in_flight.begin(), out);
    return true;
}

bool GraphicsMock::retire_fence(uint32_t target_fence, std::vector<RetireViolation>* out)
{
    auto& s = *state_;
    std::lock_guard guard(s.mutex);
    const auto it = std::ranges::find_if(s.in_flight, [&](const auto& sub) {
        return sub.fence == target_fence;
    });
    if (it == s.in_flight.end())
        return false;
    s.retire_submission(it, out);
    return true;
}

size_t GraphicsMock::retire_all(std::vector<RetireViolation>* out)
{
    auto& s = *state_;
    std::lock_guard guard(s.mutex);
    size_t count = 0;
    while (!s.in_flight.empty()) {
        s.retire_submission(s.in_flight.begin(), out);
        ++count;
    }
    return count;
}

size_t GraphicsMock::in_flight_count() const
{
    std::lock_guard guard(state_->mutex);
    return state_->in_flight.size();
}

std::vector<RetireViolation> GraphicsMock::violations() const
{
    std::lock_guard guard(state_->mutex);
    return state_->violations;
}

void GraphicsMock::clear_violations()
{
    std::lock_guard guard(state_->mutex);
    state_->violations.clear();
}

uint64_t GraphicsMock::track_heap_reservation(uint64_t iova, uint64_t bytes, std::string owner)
{
    auto& s = *state_;
    std::lock_guard guard(s.mutex);
    const uint64_t id = ++s.next_heap_res_id;
    s.heap_reservations.emplace(id, HeapReservation{id, iova, bytes, owner, true, {}});
    for (auto& sub : s.in_flight) {
        for (auto& r : sub.ranges) {
            if (!intervals_overlap(r.iova, r.bytes, iova, bytes))
                continue;
            bool marked = false;
            for (auto& hr : r.heap_refs) {
                if (hr.id != id && !hr.reused) {
                    hr.reused = true;
                    hr.reuse_id = id;
                    hr.reuse_owner = owner;
                    marked = true;
                }
            }
            if (!marked && r.heap_refs.empty()) {
                r.heap_refs.push_back({
                    .id = 0,
                    .owner = "untracked-in-flight",
                    .reused = true,
                    .reuse_id = id,
                    .reuse_owner = owner,
                });
            }
        }
    }
    return id;
}

void GraphicsMock::release_heap_reservation(uint64_t reservation_id, std::string site)
{
    auto& s = *state_;
    std::lock_guard guard(s.mutex);
    const auto found = s.heap_reservations.find(reservation_id);
    if (found != s.heap_reservations.end()) {
        found->second.active = false;
        found->second.release_site = site;
    }
    for (auto& sub : s.in_flight) {
        for (auto& r : sub.ranges) {
            for (auto& hr : r.heap_refs) {
                if (hr.id == reservation_id && !hr.released) {
                    hr.released = true;
                    hr.release_site = site;
                }
            }
        }
    }
}

void GraphicsMock::untrack_heap_reservations()
{
    std::lock_guard guard(state_->mutex);
    state_->heap_reservations.clear();
}

std::optional<uint64_t> GraphicsMock::in_flight_range_iova(uint32_t target_fence, std::string_view kind) const
{
    std::lock_guard guard(state_->mutex);
    for (const auto& sub : state_->in_flight) {
        if (target_fence && sub.fence != target_fence)
            continue;
        for (const auto& r : sub.ranges)
            if (r.kind == kind)
                return r.iova;
    }
    return std::nullopt;
}

bool GraphicsMock::write_live_iova_for_test(uint64_t iova, std::span<const std::byte> bytes)
{
    std::lock_guard guard(state_->mutex);
    if (bytes.empty())
        return false;
    for (auto& [handle, obj] : state_->objects) {
        if (!obj.address || !obj.cpu || iova < obj.address || iova - obj.address > obj.bytes ||
            bytes.size() > obj.bytes - (iova - obj.address))
            continue;
        const uint64_t offset = iova - obj.address;
        const uint64_t avail = obj.imported ? obj.bytes : obj.cpu_bytes;
        if (offset > avail || bytes.size() > avail - offset)
            return false;
        std::memcpy(const_cast<std::byte*>(obj.cpu) + offset, bytes.data(), bytes.size());
        return true;
    }
    return false;
}

std::vector<uint32_t> GraphicsMock::read_words(uint64_t iova, size_t count) const
{
    std::lock_guard guard(state_->mutex);
    for (const auto& [handle, obj] : state_->objects) {
        const uint64_t held = obj.imported ? obj.bytes : obj.cpu_bytes;
        if (!obj.address || !obj.cpu || iova < obj.address || iova - obj.address > held ||
            count * sizeof(uint32_t) > held - (iova - obj.address))
            continue;
        std::vector<uint32_t> words(count);
        std::memcpy(words.data(), obj.cpu + (iova - obj.address), count * sizeof(uint32_t));
        return words;
    }
    return {};
}

IOReturn GraphicsMock::call_impl(unsigned method, const void* in, size_t in_bytes,
                                void* out, size_t* out_bytes, SubmissionTrace* trace)
{
    auto& s = *state_;
    std::unique_lock guard(s.mutex);
    if (method == NativeAdrenoMethodGetTransientInfo)
        return reply(out, out_bytes, NativeAdrenoAbiTransientInfo{s.options.window_bytes, 0, 13, NativeAdrenoPressureNormal});
    if (method == NativeAdrenoMethodSubmitJob) {
        // The kernel's checks of the one record (NativeAdrenoPinTable::prepare, NativeAdrenoUserClient::submit): exact size for its
        // counts, the pin limit, every pin a mapped BO, and a transient charge within the distinct bytes of what the job holds.
        ++s.attempts;
        NativeAdrenoAbiSubmitJob head{};
        uint64_t pins_offset = 0;
        if (!NativeAdrenoSubmitJobLayout(in, in_bytes, head, pins_offset))
            return kIOReturnBadArgument;
        NativeAdrenoSubmitCommands request;
        NativeAdrenoDecodeSubmitJob(in, head, request);
        const auto pins = head.pin_count;
        if (pins > s.options.submit_pin_limit)
            return kIOReturnBadArgument;
        std::set<uint64_t> held;
        for (uint32_t i = 0; i < pins; ++i) {
            uint64_t handle = 0;
            std::memcpy(&handle, static_cast<const std::byte*>(in) + pins_offset + i * sizeof(handle), sizeof(handle));
            const auto object = s.objects.find(handle);
            if (object == s.objects.end() || !object->second.address)
                return kIOReturnBadArgument;
            held.insert(handle);
        }
        for (uint32_t i = 0; i < request.buffer_count; ++i)
            held.insert(request.buffers[i].handle);
        uint64_t held_bytes = 0;
        for (const auto handle : held)
            if (const auto object = s.objects.find(handle); object != s.objects.end())
                held_bytes += object->second.bytes;
        if (head.transient_bytes > held_bytes) {
            ++s.stats.transient_refusals;
            return kIOReturnBadArgument;
        }
        auto inspected = s.inspect(request, request.manifest_flags ? &request : nullptr, trace != nullptr, in, in_bytes);
        const auto engine = inspected.engine;
        if (trace)
            *trace = std::move(inspected);
        if (s.options.reject_on == s.attempts)
            return kIOReturnBadArgument;
        const auto status = s.submit(request, in, in_bytes, out, out_bytes, engine);
        if (status == kIOReturnSuccess) {
            s.stats.last_submit_buffers = request.buffer_count;
            s.stats.last_pins = pins;
            s.stats.last_transient_bytes = head.transient_bytes;
            s.stats.last_record_bytes = in_bytes;
        }
        return status;
    }
    if (method == NativeAdrenoMethodPerfCounters) {
        // The kernel's counter-select method: Unsupported as an older kernel answers, else one register pair per
        // (group, countable), shared and reference-counted like A830Perfctr.
        NativeAdrenoAbiPerfCounters request{};
        if (!s.perf_supported)
            return kIOReturnUnsupported;
        if (!read_record(in, in_bytes, request) || !request.count || request.count > NativeAdrenoAbiPerfMaxEntries ||
            (request.op != NativeAdrenoPerfGet && request.op != NativeAdrenoPerfPut))
            return kIOReturnBadArgument;
        NativeAdrenoAbiPerfCountersReply answer{};
        answer.count = request.count;
        for (uint32_t i = 0; i < request.count; ++i) {
            const auto key = (uint32_t(request.entries[i].group) << 16) | request.entries[i].countable;
            auto& slot = s.perf_slots[key];
            if (!slot.lo)
                slot.lo = uint16_t(0x1b0 + 2 * (s.perf_slots.size() - 1));
            if (request.op == NativeAdrenoPerfGet)
                ++slot.refs;
            else if (slot.refs)
                --slot.refs;
            else
                return kIOReturnNotFound;
            answer.slots[i] = {slot.lo, uint16_t(slot.lo + 1), 0, uint8_t(i), 0};
        }
        ++s.perf_calls;
        return reply(out, out_bytes, answer);
    }
    if (method == NativeAdrenoMethodGetSurfaceGen) {
        NativeAdrenoAbiSurfaceGenQuery request{};
        if (!read_record(in, in_bytes, request) || !s.objects.contains(request.handle))
            return kIOReturnBadArgument;
        return reply(out, out_bytes, NativeAdrenoAbiSurfaceGenReply{s.objects[request.handle].generation});
    }
    if (method == NativeAdrenoMethodWaitFence) {
        NativeAdrenoAbiWaitFence request{};
        if (!read_record(in, in_bytes, request))
            return kIOReturnBadArgument;
        auto it = std::ranges::find_if(s.in_flight, [&](const auto& sub) {
            return sub.fence == request.fence;
        });
        if (it == s.in_flight.end()) {
            const auto base_status = s.base->call(method, in, in_bytes, out, out_bytes);
            if (base_status != kIOReturnBadArgument)
                return base_status;
            if (s.discarded_fences.contains(request.fence))
                return NativeAdrenoAbiFenceDiscarded;
            if (s.retired_fences.contains(request.fence))
                return kIOReturnSuccess;
            return kIOReturnBadArgument;
        }
        if (!request.timeout_ns)
            return kIOReturnTimeout;
        if (s.max_in_flight > 0) {
            // Deferred retirement: write timing endpoints for the caller, keep the
            // GPU submission in flight until retire_oldest/retire_fence/retire_all.
            s.write_endpoints(*it);
            return kIOReturnSuccess;
        }
        if (s.hold_fences) {
            const uint64_t epoch = s.discard_epoch;
            ++s.held_waiters;
            s.waiter_cv.notify_all();
            s.fence_cv.wait(guard, [&] {
                return s.release_credits > 0 || !s.hold_fences || s.discard_epoch != epoch;
            });
            --s.held_waiters;
            if (s.discard_epoch != epoch)
                return NativeAdrenoAbiFenceDiscarded;
            if (s.release_credits > 0)
                --s.release_credits;
            it = std::ranges::find_if(s.in_flight, [&](const auto& sub) {
                return sub.fence == request.fence;
            });
            if (it == s.in_flight.end())
                return NativeAdrenoAbiFenceDiscarded;
        }
        const size_t count = size_t(std::distance(s.in_flight.begin(), it)) + 1;
        for (size_t i = 0; i < count; ++i)
            s.retire_submission(s.in_flight.begin(), nullptr);
        return kIOReturnSuccess;
    }

    const auto status = s.base->call(method, in, in_bytes, out, out_bytes);
    if (status != kIOReturnSuccess)
        return status;
    if (method == NativeAdrenoMethodQuery) {
        NativeAdrenoAbiParams params{};
        if (!out_bytes || !read_record(out, *out_bytes, params))
            return kIOReturnBadArgument;
        if (s.tagged)
            params.flags |= NativeAdrenoParamsSubmitManifestSeed;
        return reply(out, out_bytes, params);
    }
    if (method == NativeAdrenoMethodBoAlloc || method == NativeAdrenoMethodBoImport) {
        NativeAdrenoAbiBoAllocReply response{};
        if (!out_bytes || !read_record(out, *out_bytes, response))
            return kIOReturnBadArgument;
        NativeAdrenoAbiBoAlloc alloc{};
        NativeAdrenoAbiBoImport import{};
        const uint64_t alloc_id = ++s.next_alloc_id;
        if (method == NativeAdrenoMethodBoAlloc && read_record(in, in_bytes, alloc)) {
            // The GPU's view of a sparse object, which the CPU never maps.
            const auto sparse = a830::detail::mock_bytes(*s.base, response.handle);
            s.objects.emplace(response.handle, Object{.bytes = alloc.bytes, .cpu = sparse.data(), .cpu_bytes = sparse.size(),
                                                      .handle = response.handle, .alloc_id = alloc_id});
        }
        if (method == NativeAdrenoMethodBoImport && read_record(in, in_bytes, import))
            s.objects.emplace(response.handle, Object{.bytes = import.bytes,
                .cpu = reinterpret_cast<const std::byte*>(import.address), .handle = response.handle,
                .alloc_id = alloc_id, .imported = true});
    }
    if (method == NativeAdrenoMethodBoMap) {
        NativeAdrenoAbiBoMap request{};
        if (read_record(in, in_bytes, request)) {
            auto& object = s.objects.at(request.handle);
            object.address = request.iova;
            object.read_only = (request.permissions & 2) == 0;
            for (auto& sub : s.in_flight) {
                for (auto& bo : sub.bos) {
                    if (bo.alloc_id != object.alloc_id &&
                        intervals_overlap(bo.iova, bo.bytes, object.address, object.bytes) &&
                        !bo.iova_overlapped_in_flight) {
                        bo.iova_overlapped_in_flight = true;
                        bo.overlap_handle = object.handle;
                        bo.overlap_alloc_id = object.alloc_id;
                        bo.overlap_iova = object.address;
                    }
                }
            }
        }
    }
    if (method == NativeAdrenoMethodBoCpuMap) {
        NativeAdrenoAbiBoCpuMap request{};
        NativeAdrenoAbiBoCpuMapReply response{};
        if (out_bytes && read_record(in, in_bytes, request) && read_record(out, *out_bytes, response))
            s.objects.at(request.handle).token = response.token;
    }
    if (method == NativeAdrenoMethodBoFree) {
        NativeAdrenoAbiBoFree request{};
        if (read_record(in, in_bytes, request)) {
            if (const auto found = s.objects.find(request.handle); found != s.objects.end()) {
                const uint64_t alloc_id = found->second.alloc_id;
                for (auto& sub : s.in_flight)
                    for (auto& bo : sub.bos)
                        if (bo.handle == request.handle && bo.alloc_id == alloc_id)
                            bo.freed_in_flight = true;
                s.objects.erase(found);
            }
        }
    }
    return status;
}

IOReturn GraphicsMock::map_cpu(unsigned token, bool coherent, uintptr_t& address, size_t& bytes)
{
    auto& s = *state_;
    std::lock_guard guard(s.mutex);
    const auto status = s.base->map_cpu(token, coherent, address, bytes);
    if (status == kIOReturnSuccess)
        for (auto& [handle, object] : s.objects)
            if (object.token == token) {
                if (s.options.poison_on_reuse && !object.imported)
                    std::memset(reinterpret_cast<void*>(address), 0xa5, bytes);
                object.cpu = reinterpret_cast<const std::byte*>(address);
                object.cpu_bytes = bytes;
            }
    return status;
}

IOReturn GraphicsMock::unmap_cpu(unsigned token, uintptr_t address)
{
    auto& s = *state_;
    std::lock_guard guard(s.mutex);
    const auto status = s.base->unmap_cpu(token, address);
    if (status == kIOReturnSuccess)
        for (auto& [handle, object] : s.objects)
            if (object.token == token) {
                for (auto& sub : s.in_flight)
                    for (auto& bo : sub.bos)
                        if (bo.handle == object.handle && bo.alloc_id == object.alloc_id)
                            bo.cpu_unmapped_in_flight = true;
                object.cpu = nullptr;
                object.cpu_bytes = 0;
            }
    return status;
}

void GraphicsMock::overflow_next_binning_pass(bool draw, bool prim)
{
    std::lock_guard guard(state_->mutex);
    state_->force_overflow = (draw ? 1u : 0u) | (prim ? 2u : 0u);
}

SubmissionStats GraphicsMock::stats() const
{
    std::lock_guard guard(state_->mutex);
    auto stats = state_->stats;
    stats.live_bos = state_->objects.size();
    for (const auto& [handle, object] : state_->objects) {
        if (object.imported) {
            ++stats.live_imports;
            stats.live_import_bytes += object.bytes;
        }
    }
    return stats;
}

} // namespace piano::a830::render::test
