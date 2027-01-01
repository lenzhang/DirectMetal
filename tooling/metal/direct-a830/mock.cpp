/* SPDX-License-Identifier: MIT */
// The compute fake kernel and the entry points that select it. Built only into the test-only library
// piano_a830_direct_mock: check_no_test_backend.py keeps it out of the product library.
#include "mock.hpp"
#include "NBDirectComputeEngine.hpp"
#include "StreamWalk.hpp"
#include "GpuTiming.hpp"
#include "tex/DirectTextureDescriptors.hpp"

#include "PianoGpuInputs.h"
#include "blit/DirectBlitPm4.hpp"
#include "pm4.hpp"
#include "rt/bvh_layout.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <set>

#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#include <sanitizer/asan_interface.h>
#define PIANO_MOCK_POISON(p, n) ASAN_POISON_MEMORY_REGION(p, n)
#define PIANO_MOCK_UNPOISON(p, n) ASAN_UNPOISON_MEMORY_REGION(p, n)
#endif
#endif
#ifndef PIANO_MOCK_POISON
#define PIANO_MOCK_POISON(p, n) ((void)(p), (void)(n))
#define PIANO_MOCK_UNPOISON(p, n) ((void)(p), (void)(n))
#endif

#include "RegisterPack.hpp"
#include "adreno_pm4.xml.h"
#include "a8xx_descriptors.xml.h"

namespace piano::a830::detail {
namespace {

struct Object {
    std::vector<std::byte> owned;
    std::span<std::byte> imported;
    uint64_t address = 0;
    uint32_t token = 0;
    bool cpu_mapped = false;
    bool read_only = false;
    std::vector<MockPage> pages = {}; // Of a sparse object.

    std::span<const std::byte> data() const { return imported.empty() ? std::span(owned) : imported; }
    std::span<std::byte> data() { return imported.empty() ? std::span(owned) : imported; }
};

// How far private memory accesses reach on A830, from the programmed registers and the layouts Mesa documents for
// SP_*_PVT_MEM_SIZE. It does not use the engine's private_memory_layout(), whose result it checks. An SP holds 4096
// fibers. The per-fiber layout needs one item for each. The per-wave layout spaces waves for 128 fibers, also on
// this chip's 64-fiber waves (Mesa QCTDD10982019), so its 64 waves need twice that.
constexpr uint64_t a830_sp_cores = 6, a830_sp_fibers = 4096, a830_wave_fibers = 64, a830_wave_stride_fibers = 128;

struct PrivateMemoryReach {
    uint64_t per_item, per_sp, programmed;
    bool per_wave;
};

PrivateMemoryReach private_memory_reach(uint32_t param, uint32_t size)
{
    const uint64_t item = uint64_t(param & A6XX_SP_CS_PVT_MEM_PARAM_MEMSIZEPERITEM__MASK) * 512;
    const bool per_wave = size & A6XX_SP_CS_PVT_MEM_SIZE_PERWAVEMEMLAYOUT;
    const uint64_t fibers = per_wave ? a830_sp_fibers / a830_wave_fibers * a830_wave_stride_fibers : a830_sp_fibers;
    return {item, item * fibers, uint64_t(size & A6XX_SP_CS_PVT_MEM_SIZE_TOTALPVTMEMSIZE__MASK) * 4096, per_wave};
}

struct DispatchJob {
    struct Copy {
        std::byte* destination;
        const std::byte* source;
        uint32_t value = 0;
        size_t bytes = 4;
    };
    std::vector<Copy> copies;
    const std::byte* indirect = nullptr;
    std::unique_ptr<MockDispatch> observed;
};

struct Job {
    uint32_t fence;
    Object* writeback;
    std::vector<std::byte*> samples, endpoints;
    size_t offset;
    uint32_t tag;
    std::set<uint64_t> handles;
    std::vector<DispatchJob> dispatches;
    DispatchJob current;
    bool nested = false; // MockNested
};

class MockTransport final : public Transport {
public:
    explicit MockTransport(MockOptions options, MockPm4Stats* stats = nullptr)
        : options_(options), stats_(stats)
    {
        if (options_.execute_endpoints)
            counter_ = timing::mock_counter_now();
    }
    ~MockTransport() override
    {
        // An owned BO's bytes are reachable by the client only while its CPU view is mapped (ASan poisons them otherwise).
        for (auto& [handle, bo] : objects_)
            if (bo.imported.empty())
                PIANO_MOCK_UNPOISON(bo.owned.data(), bo.owned.size());
    }

    bool synthetic_clock() const noexcept override { return !options_.execute_endpoints; }

    void abandon() noexcept override
    {
        std::lock_guard guard(mutex_);
        if (options_.ledger)
            ++options_.ledger->abandons;
    }

    IOReturn call(unsigned selector, const void* input, size_t input_bytes,
                  void* output, size_t* output_bytes) override
    {
        std::lock_guard guard(mutex_);
        auto read = [=]<class Record>(Record& record) {
            if (!input || input_bytes != sizeof(record))
                return false;
            std::memcpy(&record, input, sizeof(record));
            return true;
        };
        auto reply = [=]<class Record>(const Record& record) -> IOReturn {
            if (!output || !output_bytes || *output_bytes < sizeof(record))
                return kIOReturnBadArgument;
            std::memcpy(output, &record, sizeof(record));
            *output_bytes = sizeof(record);
            return kIOReturnSuccess;
        };

        const auto object_limit = options_.max_bo_bytes ? options_.max_bo_bytes :
            options_.window_bytes >= (UINT64_C(4) << 30) ? UINT64_C(1) << 30 :
            UINT64_C(1) << NativeAdrenoAbiMaxBoBytesShift;
        switch (selector) {
        case NativeAdrenoMethodQuery: {
            // Exercise callers' handling of optional flags.
            const NativeAdrenoAbiParams params{NativeAdrenoAbiVersion, 39, 48,
                                                NativeAdrenoParamsHostImport | 0x80000000u |
                                                (options_.sparse ? NativeAdrenoParamsSparse : 0u) |
                                                (options_.submit_pin_limit << NativeAdrenoParamsPinLimitShift), object_limit};
            return reply(params);
        }
        case NativeAdrenoMethodGetDeviceInfo: {
            const NativeAdrenoAbiDeviceInfo device{
                .chip_id = PIANO_GPU_CHIP_ID,
                .uche_trap_base = UINT64_C(0x1fffffffff000),
                .va_start = options_.window_start,
                .va_size = options_.window_bytes,
                .flags = NativeAdrenoDeviceClientIova | 0x80000000u |
                    (options_.cached_coherent ? NativeAdrenoDeviceCachedCoherent : 0u) |
                    (options_.raytracing ? NativeAdrenoDeviceRaytracing : 0u),
            };
            return reply(device);
        }
        case NativeAdrenoMethodGetTimestamp:
            if (!options_.execute_endpoints)
                return kIOReturnUnsupported;
            if (stats_)
                ++stats_->timestamp_queries;
            if (options_.timestamp_failures) {
                --options_.timestamp_failures;
                return options_.timestamp_error;
            }
            return reply(NativeAdrenoAbiTimestamp{timing::mock_counter_now()});
        case NativeAdrenoMethodGetStatus:
            return reply(NativeAdrenoAbiStatus{});
        case NativeAdrenoMethodBoAlloc: {
            NativeAdrenoAbiBoAlloc req{};
            if (!read(req) || !req.bytes || req.bytes > object_limit || req.bytes % 4096 ||
                req.align_log2 < 12 || req.align_log2 > 24)
                return kIOReturnBadArgument;
            const bool sparse = req.contiguous == NativeAdrenoBoAllocSparse;
            if (sparse && !options_.sparse)
                return kIOReturnUnsupported;
            const uint64_t handle = next_handle_++;
            auto& bo = objects_.emplace(handle, Object{std::vector<std::byte>(req.bytes)}).first->second;
            if (sparse)
                bo.pages.resize(req.bytes / 4096);
            auto status = reply(NativeAdrenoAbiBoAllocReply{handle});
            if (status != kIOReturnSuccess)
                objects_.erase(handle);
            else {
                poison(bo, true);
                count(&MockLedger::objects, 1);
            }
            return status;
        }
        case NativeAdrenoMethodBoImport: {
            NativeAdrenoAbiBoImport req{};
            if (!read(req) || !req.address || !req.bytes || req.bytes > object_limit ||
                req.bytes > UINTPTR_MAX - req.address || (req.address | req.bytes) % 4096)
                return kIOReturnBadArgument;
            const uint64_t handle = next_handle_++;
            const auto status = reply(NativeAdrenoAbiBoAllocReply{handle});
            if (status == kIOReturnSuccess) {
                objects_.emplace(handle, Object{.imported = {
                    reinterpret_cast<std::byte*>(req.address), size_t(req.bytes)}});
                count(&MockLedger::objects, 1);
            }
            return status;
        }
        case NativeAdrenoMethodBoMap: {
            NativeAdrenoAbiBoMap req{};
            if (!read(req))
                return kIOReturnBadArgument;
            auto* bo = find(req.handle);
            if (!bo || bo->address || req.iova < options_.window_start || req.iova % 4096 ||
                req.iova - options_.window_start >= options_.window_bytes ||
                bo->data().size() > options_.window_bytes - (req.iova - options_.window_start) ||
                (req.permissions != 3 && req.permissions != 1) ||
                req.writeback != unsigned(options_.cached_coherent) || req.shareability != (options_.cached_coherent ? 3u : 2u))
                return kIOReturnBadArgument;
            if (fault(MockFault::bo_map))
                return kIOReturnNoMemory;
            for (const auto& [handle, other] : objects_)
                if (other.address && req.iova < other.address + other.data().size() &&
                    other.address < req.iova + bo->data().size())
                    return kIOReturnBadArgument;
            auto status = reply(NativeAdrenoAbiBoMapReply{req.iova});
            if (status == kIOReturnSuccess) {
                bo->address = req.iova;
                bo->read_only = req.permissions == 1;
            }
            return status;
        }
        case NativeAdrenoMethodBoCpuMap: {
            NativeAdrenoAbiBoCpuMap req{};
            if (!read(req))
                return kIOReturnBadArgument;
            auto* bo = find(req.handle);
            if (!bo || bo->token || !bo->imported.empty())
                return kIOReturnBadArgument;
            if (!bo->pages.empty())
                return kIOReturnUnsupported;
            const uint32_t token = next_token_++;
            auto status = reply(NativeAdrenoAbiBoCpuMapReply{token, 0, bo->data().size()});
            if (status == kIOReturnSuccess) {
                bo->token = token;
                count(&MockLedger::leases, 1);
            }
            return status;
        }
        case NativeAdrenoMethodBoCpuUnmap: {
            NativeAdrenoAbiBoCpuUnmap req{};
            if (!read(req))
                return kIOReturnBadArgument;
            count(&MockLedger::lease_unmap_calls, 1);
            auto* bo = find(req.handle);
            if (!bo || !bo->token || bo->token != req.token || bo->cpu_mapped)
                return misuse();
            if (fault(MockFault::lease_unmap))
                return injected();
            bo->token = 0;
            count(&MockLedger::leases, -1);
            return kIOReturnSuccess;
        }
        case NativeAdrenoMethodBoFree: {
            NativeAdrenoAbiBoFree req{};
            if (!read(req))
                return kIOReturnBadArgument;
            count(&MockLedger::free_calls, 1);
            auto* bo = find(req.handle);
            if (!bo || bo->token || bo->cpu_mapped)
                return misuse();
            for (const auto& job : jobs_)
                if (job.handles.contains(req.handle))
                    return kIOReturnBusy;
            if (fault(MockFault::free_bo))
                return kIOReturnIOError;
            poison(*bo, false);
            objects_.erase(req.handle);
            count(&MockLedger::objects, -1);
            return kIOReturnSuccess;
        }
        case NativeAdrenoMethodBoBind: {
            NativeAdrenoAbiBoBind req{};
            if (!options_.sparse)
                return kIOReturnUnsupported;
            if (!read(req) || req.reserved || !req.count || req.count > NativeAdrenoAbiMaxBindRanges)
                return kIOReturnBadArgument;
            auto* bo = find(req.handle);
            auto* memory = req.memory ? find(req.memory) : nullptr;
            if (!bo || bo->pages.empty() || !bo->address ||
                (req.memory && (!memory || !memory->pages.empty() || !memory->imported.empty())))
                return kIOReturnBadArgument;
            uint64_t end = 0;
            for (const auto& r : std::span(req.ranges, req.count)) {
                if (r.reserved || !r.pages || r.page < end || uint64_t(r.page) + r.pages > bo->pages.size() ||
                    (memory ? (uint64_t(r.memory_page) + r.pages) * 4096 > memory->owned.size() : r.memory_page != 0))
                    return kIOReturnBadArgument;
                end = uint64_t(r.page) + r.pages;
            }
            if (options_.busy_binds) {
                --options_.busy_binds;
                return kIOReturnBusy;
            }
            const auto bytes = [](Object& object, uint32_t page) { return object.owned.data() + size_t(page) * 4096; };
            for (const auto& r : std::span(req.ranges, req.count))
                for (uint32_t i = 0; i < r.pages; ++i) {
                    auto& bound = bo->pages[r.page + i];
                    if (auto* old = bound.memory ? find(bound.memory) : nullptr)
                        std::memcpy(bytes(*old, bound.page), bytes(*bo, r.page + i), 4096);
                    bound = {};
                    std::memset(bytes(*bo, r.page + i), 0, 4096);
                }
            for (const auto& r : std::span(req.ranges, req.count))
                for (uint32_t i = 0; memory && i < r.pages; ++i) {
                    bo->pages[r.page + i] = {req.memory, r.memory_page + i};
                    std::memcpy(bytes(*bo, r.page + i), bytes(*memory, r.memory_page + i), 4096);
                }
            return kIOReturnSuccess;
        }
        case NativeAdrenoMethodSubmitJob:
            return submit(input, input_bytes, reply, output_bytes);
        case NativeAdrenoMethodWaitFence: {
            NativeAdrenoAbiWaitFence req{};
            if (!read(req))
                return kIOReturnBadArgument;
            if (fault(MockFault::wait_error))
                return options_.fault_status ? options_.fault_status : kIOReturnIOError;
            return wait(req);
        }
        default:
            return kIOReturnUnsupported;
        }
    }

    IOReturn map_cpu(unsigned token, bool coherent, uintptr_t& address, size_t& bytes) override
    {
        std::lock_guard guard(mutex_);
        count(&MockLedger::map_calls, 1);
        auto* bo = from_token(token);
        if (!bo || bo->cpu_mapped || coherent != options_.cached_coherent)
            return kIOReturnBadArgument;
        if (fault(MockFault::cpu_map))
            return kIOReturnNoMemory;
        bo->cpu_mapped = true;
        poison(*bo, false);
        count(&MockLedger::cpu_maps, 1);
        address = reinterpret_cast<uintptr_t>(bo->data().data());
        bytes = bo->data().size();
        return kIOReturnSuccess;
    }

    IOReturn unmap_cpu(unsigned token, uintptr_t address) override
    {
        std::lock_guard guard(mutex_);
        count(&MockLedger::unmap_calls, 1);
        auto* bo = from_token(token);
        if (!bo || !bo->cpu_mapped || address != reinterpret_cast<uintptr_t>(bo->data().data()))
            return misuse();
        if (fault(MockFault::cpu_unmap))
            return injected();
        bo->cpu_mapped = false;
        // The client's view is gone: any later access through it is a use after unmap.
        poison(*bo, true);
        count(&MockLedger::cpu_maps, -1);
        return kIOReturnSuccess;
    }

    std::vector<MockPage> bindings(uint64_t handle)
    {
        std::lock_guard guard(mutex_);
        const auto* bo = find(handle);
        return bo ? bo->pages : std::vector<MockPage>{};
    }

    std::span<std::byte> bytes(uint64_t handle)
    {
        std::lock_guard guard(mutex_);
        auto* bo = find(handle);
        return bo && !bo->pages.empty() ? bo->data() : std::span<std::byte>{};
    }

private:
    bool fault(MockFault point)
    {
        if (options_.fault2 == point && ++fault2_attempts_ == options_.fail_on2)
            return true;
        if (options_.fault != point)
            return false;
        ++fault_attempts_;
        return fault_attempts_ >= options_.fail_on && fault_attempts_ - options_.fail_on < options_.fault_count;
    }

    void count(unsigned MockLedger::*field, int delta)
    {
        if (options_.ledger)
            options_.ledger->*field += unsigned(delta);
    }

    // With a ledger (the lease fixture, which runs no GPU work) an owned BO's bytes are poisoned for ASan whenever the client has
    // no CPU view of them: from BoAlloc to IOConnectMapMemory64 and again from IOConnectUnmapMemory64 until BoFree.
    void poison(Object& bo, bool on)
    {
        if (!options_.ledger || !bo.imported.empty())
            return;
        if (on)
            PIANO_MOCK_POISON(bo.owned.data(), bo.owned.size());
        else
            PIANO_MOCK_UNPOISON(bo.owned.data(), bo.owned.size());
    }

    IOReturn misuse()
    {
        count(&MockLedger::misuse, 1);
        return kIOReturnBadArgument;
    }

    IOReturn injected()
    {
        count(&MockLedger::injected, 1);
        return options_.fault_status ? options_.fault_status : kIOReturnIOError;
    }

    Object* find(uint64_t handle)
    {
        const auto iter = objects_.find(handle);
        return iter == objects_.end() ? nullptr : &iter->second;
    }

    Object* from_token(unsigned token)
    {
        for (auto& [handle, bo] : objects_)
            if (token && bo.token == token)
                return &bo;
        return nullptr;
    }

    Object* referenced(Job& job, uint64_t address, uint64_t bytes, uint64_t alignment,
                       bool allow_data = false)
    {
        for (const auto handle : job.handles) {
            auto* bo = find(handle);
            if ((allow_data || bo->imported.empty()) &&
                GpuRange{bo->address, bo->data().size()}.contains(address, bytes, alignment))
                return bo;
        }
        // The engine keeps its client VA mappings alive through the fence
        // even when all wire slots for retention IBs have been used.
        for (auto& [handle, bo] : objects_)
            if (bo.address && (allow_data || bo.imported.empty()) &&
                GpuRange{bo.address, bo.data().size()}.contains(address, bytes, alignment)) {
                if (stats_ && bo.imported.empty())
                    ++stats_->unretained_slabs;
                job.handles.insert(handle);
                return &bo;
            }
        return nullptr;
    }

    bool decode_blit(Job& job, std::span<const uint32_t> stream)
    {
        std::vector<blit::BlitPacket> packets;
        if (!blit::decode_blit_stream(stream, {}, packets, nullptr) ||
            !blit::check_blit_grammar(packets, blit::BlitIbRole::Intermediate, {}))
            return false;
        for (const auto& packet : packets) {
            if (packet.kind == blit::BlitPacketKind::MemToMem || packet.kind == blit::BlitPacketKind::Memcpy) {
                auto* dst = referenced(job, packet.address, packet.copy_bytes, 4, true);
                const auto* src = referenced(job, packet.src, packet.copy_bytes, 4, true);
                if (!src || !dst || dst->read_only)
                    return false;
                job.current.copies.push_back({dst->data().data() + (packet.address - dst->address),
                                              src->data().data() + (packet.src - src->address), 0, packet.copy_bytes});
            } else if (packet.kind == blit::BlitPacketKind::MemWrite) {
                auto* dst = referenced(job, packet.address, packet.data.size_bytes(), 4, true);
                if (!dst || dst->read_only)
                    return false;
                auto* target = dst->data().data() + (packet.address - dst->address);
                for (const auto value : packet.data) {
                    job.current.copies.push_back({target, nullptr, value});
                    target += sizeof(uint32_t);
                }
            }
        }
        if (job.current.observed)
            job.current.observed->blit = true;
        return true;
    }

    std::span<const uint32_t> words(const Object& bo, uint64_t address, uint64_t bytes)
    {
        const auto* data = bo.data().data() + (address - bo.address);
        return {reinterpret_cast<const uint32_t*>(data), size_t(bytes / 4)};
    }

    bool decode_sample(Job& job, const Packet& packet, std::vector<std::byte*>& samples)
    {
        if (packet.register_write || packet.id != CP_REG_TO_MEM ||
            packet.payload.size() != 3 || packet.payload[0] != 0x400808e7u)
            return false;
        const uint64_t dst = packet.payload[1] | (uint64_t(packet.payload[2]) << 32);
        auto* bo = referenced(job, dst, 8, 8);
        if (!bo || bo->read_only)
            return false;
        samples.push_back(bo->data().data() + (dst - bo->address));
        return true;
    }

    // Peel the Metal endpoints before running the independent profiler and
    // execution decoders on the remaining stream.
    bool decode_endpoints(Job& job, std::span<const uint32_t> stream, std::vector<uint32_t>& inner)
    {
        Packet packet{};
        if (stream.size() < 14 || !read_packet(stream, packet) ||
            !decode_sample(job, packet, job.endpoints))
            return false;
        auto address = [](const Packet& p) { return p.payload[1] | (uint64_t(p.payload[2]) << 32); };
        uint64_t next = address(packet) + 8;
        auto barrier = [](std::span<const uint32_t>& words) {
            Packet p{};
            return read_packet(words, p) && !p.register_write && p.id == CP_WAIT_FOR_IDLE &&
                   p.payload.empty() && read_packet(words, p) && !p.register_write &&
                   p.id == CP_BARRIER && p.payload.size() == 1 && p.payload[0] == 1;
        };
        auto sample_at = [&](std::span<const uint32_t>& words, uint64_t dst) {
            Packet p{};
            return read_packet(words, p) && !p.register_write && p.id == CP_REG_TO_MEM &&
                   p.payload.size() == 3 && p.payload[0] == 0x400808e7u && address(p) == dst;
        };
        constexpr size_t tail_words = 8;
        auto tail = stream.last(tail_words);
        stream = stream.first(stream.size() - tail_words);
        while (!stream.empty()) {
            auto rest = stream;
            if (barrier(rest) && sample_at(rest, next) && sample_at(rest, next + 8)) {
                if (!read_packet(stream, packet) || !read_packet(stream, packet) ||
                    !read_packet(stream, packet) || !decode_sample(job, packet, job.endpoints) ||
                    !read_packet(stream, packet) || !decode_sample(job, packet, job.endpoints) ||
                    !read_packet(stream, packet) || packet.register_write || packet.id != CP_WAIT_FOR_ME)
                    return false;
                next += 16;
                continue;
            }
            const auto* begin = stream.data();
            if (!read_packet(stream, packet))
                return false;
            inner.insert(inner.end(), begin, stream.data());
        }
        return barrier(tail) && read_packet(tail, packet) &&
               decode_sample(job, packet, job.endpoints) && address(packet) == next &&
               read_packet(tail, packet) && !packet.register_write && packet.id == CP_WAIT_MEM_WRITES &&
               packet.payload.empty() && tail.empty() && !inner.empty();
    }

    // Strip only the profiler's counter packets and added waits, then run
    // the ordinary decoder, including its independent state/hazard checks.
    bool decode_timing(Job& job, std::span<const uint32_t> stream, std::vector<uint32_t>& plain)
    {
        bool after_exec = false, writeback = false;
        uint64_t next = 0;
        while (!stream.empty()) {
            const auto* begin = stream.data();
            Packet p{};
            if (!read_packet(stream, p))
                return false;
            const auto op = p.register_write ? UINT32_MAX : p.id;
            if (op == CP_REG_TO_MEM) {
                if (!decode_sample(job, p, job.samples))
                    return false;
                const auto dst = p.payload[1] | (uint64_t(p.payload[2]) << 32);
                if (next && dst != next)
                    return false;
                next = dst + 8;
                continue;
            }
            if (op == CP_WAIT_FOR_IDLE) {
                Packet barrier{};
                auto rest = stream;
                if (!p.payload.empty() || !read_packet(rest, barrier) || barrier.register_write ||
                    barrier.id != CP_BARRIER || barrier.payload.size() != 1 || barrier.payload[0] != 1)
                    return false;
                stream = rest;
                if (!read_packet(rest, barrier) || barrier.register_write || barrier.id != CP_REG_TO_MEM)
                    return false;
                if (writeback || (after_exec && timing::mode() == 2)) {
                    after_exec = false;
                    continue;
                }
            }
            if (op == CP_BARRIER)
                return false;
            if (op == CP_WAIT_MEM_WRITES && writeback)
                return stream.empty() && !job.samples.empty();
            after_exec = op == CP_EXEC_CS || op == CP_EXEC_CS_INDIRECT;
            writeback = op == CP_EVENT_WRITE7 && p.payload.size() == 4;
            const bool flush = op == CP_EVENT_WRITE7 && p.payload.size() == 1 && p.payload[0] == CACHE_FLUSH7;
            if (flush && !plain.empty() && plain.back() == pm4_pkt7_hdr(CP_WAIT_FOR_IDLE, 0))
                plain.pop_back(); // Mode 1 tail drain.
            plain.insert(plain.end(), begin, begin + 1 + p.payload.size());
        }
        return false;
    }

    // SubmitJob: the one packed record, checked as the kernel reads it (exact size for its counts, then the pins).
    template<class Reply>
    IOReturn submit(const void* input, size_t input_bytes, Reply reply, size_t* reply_bytes)
    {
        const auto attempt = ++attempts_;
        if (options_.reject_on && options_.reject_on == attempt)
            return kIOReturnBadArgument;
        NativeAdrenoAbiSubmitJob head{};
        uint64_t pins_offset = 0;
        if (!NativeAdrenoSubmitJobLayout(input, input_bytes, head, pins_offset))
            return kIOReturnBadArgument;
        NativeAdrenoSubmitCommands req;
        NativeAdrenoDecodeSubmitJob(input, head, req);
        if (req.queue != 0 || head.pin_count > options_.submit_pin_limit || req.wait_fence > UINT32_MAX)
            return kIOReturnBadArgument;
        const bool nested = options_.nested && options_.nested->active;
        if (!nested && size_t(std::ranges::count(jobs_, false, &Job::nested)) >= options_.max_jobs)
            return kIOReturnBusy;

        Job job{};
        job.nested = nested;
        for (uint32_t i = 0; i < head.pin_count; ++i) {
            uint64_t pin = 0;
            std::memcpy(&pin, static_cast<const std::byte*>(input) + pins_offset + i * sizeof(pin), sizeof(pin));
            const auto* bo = find(pin);
            if (!bo || !bo->address)
                return kIOReturnBadArgument;
            job.handles.insert(pin);
        }
        auto layouts = options_.layout_for_attempt ? options_.layout_for_attempt(options_.context, attempt) : options_.layouts;
        if (!options_.layout_for_attempt)
            std::erase_if(layouts, [attempt](auto& layout) {
                if (layout.key.submission && layout.key.submission != attempt)
                    return true;
                layout.key.submission = attempt;
                return false;
            });
        uint32_t bind = 0;
        const bool observe = options_.complete || options_.observe_layout || !layouts.empty();
        if (observe)
            job.current.observed = std::make_unique<MockDispatch>();
        for (unsigned i = 0; i < req.buffer_count; ++i) {
            const auto& ib = req.buffers[i];
            const auto* bo = find(ib.handle);
            if (!bo || !bo->address || !bo->imported.empty() || ib.bytes % 4 || ib.bytes > 0xfffff * 4 ||
                !GpuRange{bo->address, bo->data().size()}.contains(ib.iova, ib.bytes, 4))
                return kIOReturnBadArgument;
            job.handles.insert(ib.handle);
        }

        const auto& primary = req.buffers[0];
        auto stream = words(*find(primary.handle), primary.iova, primary.bytes);
        auto address = [](std::span<const uint32_t> pair) {
            return pair[0] | (uint64_t(pair[1]) << 32);
        };
        Packet packet{};
        std::vector<uint32_t> inner, plain;
        auto tail = stream;
        const bool selects_thread = read_packet(tail, packet) && !packet.register_write && packet.id == CP_THREAD_CONTROL;
        // SharedTransport callbacks can send native-style IBs to a mock built
        // with the default clock. The profiler alone starts its inlined
        // preamble with a cache event immediately after its first sample.
        auto body = tail;
        const bool has_endpoints = selects_thread && read_packet(body, packet) && !packet.register_write &&
            packet.id == CP_REG_TO_MEM && !body.empty() &&
            (body.front() == pm4_pkt7_hdr(CP_INDIRECT_BUFFER, 3) || body.front() == pm4_pkt7_hdr(CP_REG_TO_MEM, 3));
        if (has_endpoints || options_.execute_endpoints) {
            if (!selects_thread || !decode_endpoints(job, tail, inner))
                return kIOReturnBadArgument;
            if (inner.front() == pm4_pkt7_hdr(CP_INDIRECT_BUFFER, 3)) {
                stream = inner;
            } else {
                inner.insert(inner.begin(), stream.begin(), tail.begin());
                stream = inner;
            }
        }
        if (!stream.empty() && stream.front() == pm4_pkt7_hdr(CP_THREAD_CONTROL, 1)) {
            if (!decode_timing(job, stream, plain))
                return kIOReturnBadArgument;
            const auto count = build_preamble().size();
            stream = plain;
            if (stream.size() < count || !validate_preamble(stream.first(count)))
                return kIOReturnBadArgument;
            stream = stream.subspan(count);
        } else {
            if (!read_packet(stream, packet) || packet.register_write ||
                packet.id != CP_INDIRECT_BUFFER || packet.payload.size() != 3)
                return kIOReturnBadArgument;
            const uint64_t preamble = address(packet.payload);
            const uint64_t preamble_bytes = uint64_t(packet.payload[2]) * 4;
            const auto* preamble_bo = referenced(job, preamble, preamble_bytes, 4);
            if (!preamble_bo || !validate_preamble(words(*preamble_bo, preamble, preamble_bytes)))
                return kIOReturnBadArgument;
        }
        bool executed = false;
        // CP_EXEC_CS_INDIRECT reads its counts on the CP: the packet right
        // before it must be CP_WAIT_FOR_ME, after the preamble too. Framing
        // that publishes without its own ME wait is for an indirect launch.
        bool me_waited = false;
        bool indirect_only = false;
        bool published = true;
        bool after_blit = false;
        uint64_t code = 0;
        uint64_t instruction_bytes = 0;
        std::array<uint32_t, 8> ndrange{};
        unsigned ndrange_written = 0;
        uint32_t shader_config = 0, shared_field = 0;
        uint32_t scratch_item = 0, scratch_size = 0, scratch_stack = 0;
        uint64_t scratch_base = 0;
        uint64_t descriptor_heap = 0;
        uint64_t ibo_heap = 0;
        bool descriptors_dirty = false;
        std::array<GpuRange, PIANO_DIRECT_BINDINGS> ibo_ranges;
        std::span<const GpuRange> ibos;
        GpuRange driver_params{};
        std::vector<std::pair<uint64_t, uint64_t>> copy_addresses;
        while (!stream.empty()) {
            if (!read_packet(stream, packet))
                return kIOReturnBadArgument;
            if (executed) {
                const auto event = [&](uint32_t kind) {
                    return !packet.register_write && packet.id == CP_EVENT_WRITE7 &&
                           packet.payload.size() == 1 && packet.payload.front() == kind;
                };
                auto consume = [&](uint32_t opcode, std::initializer_list<uint32_t> payload) {
                    return read_packet(stream, packet) && !packet.register_write && packet.id == opcode &&
                           std::ranges::equal(packet.payload, payload);
                };
                if (event(DEBUG_LABEL))
                    continue;
                if (event(CACHE_FLUSH7)) {
                    if (!read_packet(stream, packet) || !stream.empty() || packet.register_write ||
                        packet.id != CP_EVENT_WRITE7 || packet.payload.size() != 4 ||
                        packet.payload[0] != (CACHE_CLEAN | CP_EVENT_WRITE7_0_WRITE_ENABLED))
                        return kIOReturnBadArgument;
                    const uint64_t writeback = address(packet.payload.subspan(1));
                    job.writeback = referenced(job, writeback, sizeof(uint32_t), 4);
                    if (!job.writeback)
                        return kIOReturnBadArgument;
                    job.offset = writeback - job.writeback->address;
                    job.tag = packet.payload[3];
                    break;
                }
                const bool clean = event(CACHE_CLEAN);
                if (clean && !read_packet(stream, packet))
                    return kIOReturnBadArgument;
                const bool invalidate = clean && event(CACHE_INVALIDATE7);
                if (invalidate && !read_packet(stream, packet))
                    return kIOReturnBadArgument;
                // An independent CS rebind begins at SP_UPDATE_CNTL.cs_state.
                const bool pipelined = !clean && packet.register_write &&
                    packet.id == SP_UPDATE_CNTL(A8XX).reg && packet.payload.size() == 1 &&
                    packet.payload[0] == A8XX_SP_UPDATE_CNTL_CS_STATE;
                published = me_waited = indirect_only = false;
                bool cche = false;
                if (!pipelined) {
                    if (packet.register_write || packet.id != CP_WAIT_FOR_IDLE || !packet.payload.empty())
                        return kIOReturnBadArgument;
                    // Peek past WFI. Without the ME wait the CP would take the
                    // dispatches behind the WFI for started (pm4.cpp).
                    auto rest = stream;
                    if (!read_packet(rest, packet))
                        return kIOReturnBadArgument;
                    if (!packet.register_write && packet.id == CP_CCHE_INVALIDATE) {
                        if (invalidate || !consume(CP_CCHE_INVALIDATE, {}) || !consume(CP_WAIT_FOR_IDLE, {}) ||
                            !consume(CP_WAIT_FOR_ME, {}))
                            return kIOReturnBadArgument;
                        cche = true;
                    } else if (!packet.register_write && packet.id == CP_WAIT_FOR_ME) {
                        if ((clean && !invalidate) || !consume(CP_WAIT_FOR_ME, {}))
                            return kIOReturnBadArgument;
                        published = invalidate;
                    } else if (invalidate && packet.register_write && packet.id == REG_A6XX_SP_MODE_CNTL) {
                        // Indirect: its ME wait sits right before CP_EXEC_CS_INDIRECT.
                        published = indirect_only = true;
                    } else {
                        return kIOReturnBadArgument;
                    }
                }
                if (after_blit && !published)
                    return kIOReturnBadArgument;
                after_blit = false;
                const bool dependency = invalidate || cche;

                if (job.current.observed || !job.current.copies.empty())
                    job.dispatches.push_back(std::move(job.current));
                job.current = {};
                if (observe) {
                    job.current.observed = std::make_unique<MockDispatch>();
                    job.current.observed->dependency_barrier = dependency;
                    job.current.observed->pipelined = pipelined;
                }
                executed = false;
                // Only adjacent independent launches inherit context registers.
                // Bindless roots and dispatch dimensions must be reprogrammed.
                if (!pipelined) {
                    code = instruction_bytes = scratch_base = 0;
                    scratch_item = scratch_size = scratch_stack = 0;
                    shader_config = shared_field = 0;
                }
                descriptor_heap = ibo_heap = 0;
                ibos = {};
                ndrange_written = 0;
                driver_params = {};
                copy_addresses.clear();
                continue;
            }
            if (packet.register_write) {
                if (packet.id == REG_A6XX_SP_CS_BASE && packet.payload.size() == 2)
                    code = address(packet.payload);
                if (packet.id == REG_A6XX_SP_CS_INSTR_SIZE && packet.payload.size() == 1)
                    instruction_bytes = uint64_t(packet.payload.front()) * 128;
                if (packet.payload.size() == 1) {
                    if (packet.id >= SP_CS_NDRANGE_0(A8XX).reg && packet.id <= SP_CS_NDRANGE_6(A8XX).reg) {
                        const auto word = packet.id - SP_CS_NDRANGE_0(A8XX).reg;
                        ndrange[word] = packet.payload.front();
                        ndrange_written |= 1u << word;
                    } else if (packet.id == SP_CS_NDRANGE_7(A8XX).reg) {
                        ndrange[7] = packet.payload.front();
                        ndrange_written |= 1u << 7;
                    }
                }
                if (packet.id == REG_A6XX_SP_CS_CONFIG && packet.payload.size() == 1)
                    shader_config = packet.payload.front();
                if (packet.id == REG_A6XX_SP_CS_PVT_MEM_PARAM && packet.payload.size() == 1)
                    scratch_item = packet.payload.front();
                if (packet.id == REG_A6XX_SP_CS_PVT_MEM_BASE && packet.payload.size() == 2)
                    scratch_base = address(packet.payload);
                if (packet.id == REG_A6XX_SP_CS_PVT_MEM_SIZE && packet.payload.size() == 1)
                    scratch_size = packet.payload.front();
                if (packet.id == REG_A6XX_SP_CS_PVT_MEM_STACK_OFFSET && packet.payload.size() == 1)
                    scratch_stack = packet.payload.front();
                if (packet.id == REG_A6XX_SP_CS_CNTL_1 && packet.payload.size() == 1)
                    shared_field = (packet.payload.front() & A6XX_SP_CS_CNTL_1_SHARED_SIZE__MASK) >>
                                   A6XX_SP_CS_CNTL_1_SHARED_SIZE__SHIFT;
                if ((packet.id == REG_A7XX_SP_CS_BINDLESS_BASE(0) ||
                     packet.id == REG_A7XX_SP_CS_BINDLESS_BASE(PIANO_DIRECT_STORAGE_SET)) &&
                    packet.payload.size() == 2) {
                    const uint64_t base = address(packet.payload);
                    if ((base & 3u) != BINDLESS_DESCRIPTOR_64B)
                        return kIOReturnBadArgument;
                    auto& heap = packet.id == REG_A7XX_SP_CS_BINDLESS_BASE(0) ? descriptor_heap : ibo_heap;
                    heap = base & ~UINT64_C(3);
                    descriptors_dirty = true;
                }
                if (packet.id == REG_A6XX_SP_CS_BINDLESS_INVALIDATE &&
                    packet.payload.size() == 1 && packet.payload[0] == 1)
                    descriptors_dirty = false;
                continue;
            }
            // Validate the actual Gen8 register write independently of the
            // emitter, for both UAV prefetch and on-demand texture reads.
            if (descriptors_dirty && (packet.id == CP_LOAD_STATE6_FRAG ||
                                      packet.id == CP_EXEC_CS || packet.id == CP_EXEC_CS_INDIRECT))
                return kIOReturnBadArgument;
            if (packet.id == CP_LOAD_STATE6_FRAG) {
                if (packet.payload.size() == 3) {
                    const auto p = packet.payload;
                    constexpr uint32_t ctrl = CP_LOAD_STATE6_0_STATE_TYPE(ST6_UAV) |
                                              CP_LOAD_STATE6_0_STATE_SRC(SS6_BINDLESS) |
                                              CP_LOAD_STATE6_0_STATE_BLOCK(SB6_CS_SHADER);
                    const unsigned ibo_count = p[0] >> CP_LOAD_STATE6_0_NUM_UNIT__SHIFT;
                    const auto* layout = find_mock_layout(layouts, MockStage::compute, PIANO_DIRECT_STORAGE_SET, bind);
                    if (p[0] != (ctrl | CP_LOAD_STATE6_0_NUM_UNIT(ibo_count)) ||
                        p[1] != (uint32_t(PIANO_DIRECT_STORAGE_SET) << 28) || p[2] ||
                        !ibo_count || ibo_count > ibo_ranges.size() || !ibo_heap || !ibos.empty())
                        return kIOReturnBadArgument;
                    auto ranges = std::span(ibo_ranges).first(ibo_count);
                    if (layout) {
                        MockLayoutResult result;
                        if (!check_indexed_descriptors(job, ibo_heap, bind, *layout, result))
                            return kIOReturnBadArgument;
                        size_t live = 0;
                        for (const auto& slot : result.slots) {
                            if (!slot.kind)
                                continue;
                            if (!slot.data_bytes || live == ranges.size())
                                return kIOReturnBadArgument;
                            ranges[live++] = {slot.data_address, slot.data_bytes};
                        }
                        if (live != ranges.size())
                            return kIOReturnBadArgument;
                        if (job.current.observed) {
                            job.current.observed->ibo_heap = ibo_heap;
                            for (const auto& range : ranges)
                                job.current.observed->ibos.push_back({range.address, range.bytes});
                            job.current.observed->layouts.push_back(std::move(result));
                        }
                    } else if (!check_ibos(job, ibo_heap, ranges)) {
                        return kIOReturnBadArgument;
                    }
                    ibos = ranges;
                    continue;
                }
                if (!check_cs_load(job, packet.payload, ibos))
                    return kIOReturnBadArgument;
                const auto& p = packet.payload;
                const uint64_t iova = p[3] | (uint64_t(p[4] & A6XX_UBO_1_BASE_HI__MASK) << 32);
                const uint64_t bytes = uint64_t(p[4] >> A6XX_UBO_1_SIZE__SHIFT) * 16;
                if (!copy_addresses.empty() && iova == copy_addresses.front().first)
                    driver_params = {iova, bytes};
            }
            if (packet.id == CP_INDIRECT_BUFFER) {
                if (!published || packet.payload.size() != 3 || !packet.payload[2] ||
                    packet.payload[2] > blit::kMaxIbDwords)
                    return kIOReturnBadArgument;
                const uint64_t start = address(packet.payload);
                const uint64_t length = uint64_t(packet.payload[2]) * 4;
                const auto* bo = referenced(job, start, length, 4);
                if (!bo || !decode_blit(job, words(*bo, start, length)))
                    return kIOReturnBadArgument;
                after_blit = true;
                executed = true;
                continue;
            }
            if (!packet.register_write && packet.id == CP_WAIT_FOR_ME) {
                auto rest = stream;
                Packet next{};
                if (executed || !packet.payload.empty() || !read_packet(rest, next) ||
                    next.register_write || next.id != CP_EXEC_CS_INDIRECT)
                    return kIOReturnBadArgument;
                me_waited = true;
                continue;
            }
            if (packet.id == CP_CCHE_INVALIDATE ||
                packet.id == CP_WAIT_MEM_WRITES || packet.id == CP_WAIT_FOR_IDLE)
                return kIOReturnBadArgument;
            if (packet.id == CP_MEM_TO_MEM) {
                if (!published || executed || packet.payload.size() != 5 || packet.payload[0] || job.current.copies.size() >= 3)
                    return kIOReturnBadArgument;
                const uint64_t dst = address(packet.payload.subspan(1));
                const uint64_t src = address(packet.payload.subspan(3));
                auto* dst_bo = referenced(job, dst, 4, 4);
                const auto* src_bo = referenced(job, src, 4, 4, true);
                if (!dst_bo || !src_bo)
                    return kIOReturnBadArgument;
                copy_addresses.emplace_back(dst, src);
                job.current.copies.push_back({dst_bo->data().data() + (dst - dst_bo->address),
                                      src_bo->data().data() + (src - src_bo->address)});
                if (copy_addresses.size() == 3) {
                    // CP writes to the driver UBO must land before its shader load.
                    if (!read_packet(stream, packet) || packet.register_write ||
                        packet.id != CP_WAIT_MEM_WRITES || !packet.payload.empty() ||
                        !read_packet(stream, packet) || packet.register_write ||
                        packet.id != CP_EVENT_WRITE7 || packet.payload.size() != 1 ||
                        packet.payload.front() != CACHE_INVALIDATE7 ||
                        !read_packet(stream, packet) || packet.register_write ||
                        packet.id != CP_WAIT_FOR_IDLE || !packet.payload.empty())
                        return kIOReturnBadArgument;
                }
                continue;
            }
            if (packet.id == CP_EXEC_CS || packet.id == CP_EXEC_CS_INDIRECT) {
                if (executed || packet.payload.size() != 4 || ndrange_written != 0xff ||
                    !referenced(job, code, instruction_bytes, 128))
                    return kIOReturnBadArgument;
                const auto reach = private_memory_reach(scratch_item, scratch_size);
                if (reach.per_item ? (reach.programmed < reach.per_sp || scratch_stack * UINT64_C(2048) < reach.programmed ||
                                      !referenced(job, scratch_base, reach.programmed * a830_sp_cores, 32)) :
                                     (scratch_base || scratch_size || scratch_stack))
                    return kIOReturnBadArgument;
                if (job.current.observed) {
                    job.current.observed->shared_field = shared_field;
                    job.current.observed->private_memory_bytes = reach.per_item ? reach.programmed * a830_sp_cores : 0;
                    job.current.observed->private_per_wave = reach.per_wave;
                    job.current.observed->private_memory_address = scratch_base;
                }
                const uint32_t x = (ndrange[0] & A7XX_SP_CS_NDRANGE_0_LOCALSIZEX__MASK) >>
                                         A7XX_SP_CS_NDRANGE_0_LOCALSIZEX__SHIFT;
                const uint32_t y = (ndrange[0] & A7XX_SP_CS_NDRANGE_0_LOCALSIZEY__MASK) >>
                                         A7XX_SP_CS_NDRANGE_0_LOCALSIZEY__SHIFT;
                const uint32_t z = (ndrange[0] & A7XX_SP_CS_NDRANGE_0_LOCALSIZEZ__MASK) >>
                                         A7XX_SP_CS_NDRANGE_0_LOCALSIZEZ__SHIFT;
                const Size local{x + 1, y + 1, z + 1};
                if (packet.payload[0] ||
                    (ndrange[0] & A7XX_SP_CS_NDRANGE_0_KERNELDIM__MASK) !=
                        A7XX_SP_CS_NDRANGE_0_KERNELDIM(3) ||
                    ndrange[2] || ndrange[4] || ndrange[6] ||
                    ndrange[7] != (A7XX_SP_CS_NDRANGE_7_LOCALSIZEX(x) |
                                   A7XX_SP_CS_NDRANGE_7_LOCALSIZEY(y) |
                                   A7XX_SP_CS_NDRANGE_7_LOCALSIZEZ(z)))
                    return kIOReturnBadArgument;
                if (job.current.observed)
                    job.current.observed->local = local;
                if (packet.id == CP_EXEC_CS_INDIRECT) {
                    if (!me_waited)
                        return kIOReturnBadArgument;
                    const uint64_t indirect = address(packet.payload.subspan(1));
                    const auto* bo = referenced(job, indirect, sizeof(Size), 4, true);
                    if (packet.payload[3] !=
                        (A5XX_CP_EXEC_CS_INDIRECT_3_LOCALSIZEX(x) |
                         A5XX_CP_EXEC_CS_INDIRECT_3_LOCALSIZEY(y) |
                         A5XX_CP_EXEC_CS_INDIRECT_3_LOCALSIZEZ(z)) || !bo)
                        return kIOReturnBadArgument;
                    job.current.indirect = bo->data().data() + (indirect - bo->address);
                    if (!copy_addresses.empty()) {
                        if (copy_addresses.size() != 3 ||
                            !driver_params.contains(driver_params.address, sizeof(Size), 16))
                            return kIOReturnBadArgument;
                        for (size_t i = 0; i < 3; ++i)
                            if (copy_addresses[i] != std::pair{driver_params.address + 4 * i,
                                                               indirect + 4 * i})
                                return kIOReturnBadArgument;
                    }
                } else {
                    if (indirect_only || !job.current.copies.empty())
                        return kIOReturnBadArgument;
                    const auto groups = packet.payload.subspan(1);
                    for (unsigned axis = 0; axis < 3; ++axis)
                        if (!groups[axis] || uint64_t(local[axis]) * groups[axis] != ndrange[2 * axis + 1])
                            return kIOReturnBadArgument;
                    if (job.current.observed)
                        std::ranges::copy(groups, job.current.observed->groups.begin());
                }
                const bool bindless = shader_config & (A6XX_SP_CS_CONFIG_BINDLESS_TEX |
                                                      A6XX_SP_CS_CONFIG_BINDLESS_SAMP |
                                                      A6XX_SP_CS_CONFIG_BINDLESS_UAV);
                const auto* layout = find_mock_layout(layouts, MockStage::compute, 0, bind);
                if ((bindless && !descriptor_heap && ibos.empty()) ||
                    (!layout && descriptor_heap && !check_descriptors(job, descriptor_heap)) ||
                    (ibo_heap && ibos.empty()))
                    return kIOReturnBadArgument;
                if (layout) {
                    MockLayoutResult result;
                    if (!descriptor_heap || !check_indexed_descriptors(job, descriptor_heap, bind, *layout, result))
                        return kIOReturnBadArgument;
                    if (job.current.observed)
                        job.current.observed->layouts.push_back(std::move(result));
                }
                ++bind;
                executed = true;
            } else if (packet.id == CP_EVENT_WRITE7 && packet.payload.size() == 4) {
                return kIOReturnBadArgument;
            }
        }
        if (!executed || !job.writeback || !job.tag)
            return kIOReturnBadArgument;
        if (job.current.observed || !job.current.copies.empty())
            job.dispatches.push_back(std::move(job.current));
        for (const auto& layout : layouts)
            if (std::ranges::none_of(job.dispatches, [&](const auto& dispatch) {
                    return dispatch.observed && observed_mock_layout(layout, dispatch.observed->layouts);
                }))
                return kIOReturnBadArgument;

        std::array<streamwalk::Buffer, NativeAdrenoAbiMaxBuffers> walked{};
        for (unsigned i = 0; i < req.buffer_count; ++i)
            walked[i] = {req.buffers[i].iova, uint32_t(req.buffers[i].bytes / 4)};
        streamwalk::require_finishable("compute", std::span(walked).first(req.buffer_count),
            [&](uint64_t iova, uint32_t dwords) -> std::span<const uint32_t> {
                for (const auto handle : job.handles)
                    if (const auto* bo = find(handle); bo && bo->imported.empty() &&
                        GpuRange{bo->address, bo->data().size()}.contains(iova, uint64_t(dwords) * 4, 4))
                        return words(*bo, iova, uint64_t(dwords) * 4);
                return {};
            });
        if (stats_)
            ++stats_->walked;

        // Start near rollover to verify that the userspace FIFO never compares
        // native 32-bit fence values as monotonically increasing integers.
        job.fence = last_fence_ == UINT32_MAX ? 1 : last_fence_ + 1;
        auto status = reply(NativeAdrenoAbiSubmitReply{job.fence});
        if (status != kIOReturnSuccess)
            return status;
        static const bool trace = [] {
            const char* value = std::getenv("PIANO_DIRECT_TRACE_COMPUTE");
            return value && std::strcmp(value, "1") == 0;
        }();
        if (stats_ || trace) {
            MockPm4Stats local;
            auto& counts = stats_ ? *stats_ : local;
            auto ib = words(*find(primary.handle), primary.iova, primary.bytes);
            ++counts.ibs;
            counts.dwords += ib.size();
            if (counts.capture)
                counts.capture->assign(ib.begin(), ib.end());
            counts.counter_reads += job.samples.size() + job.endpoints.size();
            if (!job.endpoints.empty())
                ib = inner; // The endpoint decoder already verified the timing-only waits.
            while (read_packet(ib, packet)) {
                if (packet.register_write)
                    continue;
                counts.idle += packet.id == CP_WAIT_FOR_IDLE;
                counts.me += packet.id == CP_WAIT_FOR_ME;
                counts.cche += packet.id == CP_CCHE_INVALIDATE;
                if (packet.id == CP_EVENT_WRITE7 && !packet.payload.empty()) {
                    counts.clean += packet.payload[0] == CACHE_CLEAN;
                    counts.invalidate += packet.payload[0] == CACHE_INVALIDATE7;
                    counts.flush += packet.payload[0] == CACHE_FLUSH7;
                    counts.timestamps += packet.payload[0] == (CACHE_CLEAN | CP_EVENT_WRITE7_0_WRITE_ENABLED);
                }
            }
            if (trace && !stats_)
                std::fprintf(stderr, "mock-pm4 tag=%u clean=%llu invalidate=%llu cche=%llu idle=%llu "
                             "me=%llu flush=%llu timestamps=%llu dwords=%llu\n", job.tag, counts.clean,
                             counts.invalidate, counts.cche, counts.idle, counts.me, counts.flush,
                             counts.timestamps, counts.dwords);
        }
        last_fence_ = job.fence;
        if (++issued_count_ == options_.discard_on_submit)
            discarded_fence_ = job.fence;
        if (options_.observe_layout)
            for (const auto& dispatch : job.dispatches)
                if (dispatch.observed)
                    for (const auto& layout : dispatch.observed->layouts)
                        options_.observe_layout(options_.context, layout);
        jobs_.push_back(std::move(job));
        if (fault(MockFault::submit_reply))
            *reply_bytes = 0;
        return kIOReturnSuccess;
    }

    bool check_indexed_descriptors(Job& job, uint64_t heap, uint32_t bind,
                                   const MockLayout& layout, MockLayoutResult& result)
    {
        constexpr uint64_t stride = sizeof(tex::TextureDescriptor);
        const uint64_t bytes = (layout.kinds.size() + layout.sentinel) * stride;
        const auto* table = referenced(job, heap, bytes, stride);
        if (!table)
            return false;
        return check_mock_layout(layout, heap, bind, words(*table, heap, bytes),
            [&](uint64_t address, uint64_t length, unsigned alignment, bool write) -> std::optional<MockAddress> {
                const auto* bo = referenced(job, address, length, alignment, true);
                if (!bo || (write && bo->read_only))
                    return std::nullopt;
                for (const auto handle : job.handles)
                    if (find(handle) == bo)
                        return MockAddress{handle, address - bo->address};
                return std::nullopt;
            }, result);
    }

    bool check_descriptors(Job& job, uint64_t heap)
    {
        constexpr uint64_t descriptor_bytes = 64;
        const auto* bo = referenced(job, heap, descriptor_bytes, descriptor_bytes);
        if (!bo)
            return false;
        const GpuRange range{bo->address, bo->data().size()};
        for (auto address = heap; range.contains(address, descriptor_bytes, descriptor_bytes);
             address += descriptor_bytes) {
            const auto descriptor = words(*bo, address, descriptor_bytes);
            if (std::ranges::all_of(descriptor, [](uint32_t word) { return word == 0; }))
                return address != heap;
            const uint32_t pitch_bits = descriptor[6] & A8XX_TEX_MEMOBJ_6_TEX_LINE_OFFSET__MASK;
            const bool buffer = ((descriptor[1] >> 17) & 7) == 4 && descriptor[3];
            if (!pitch_bits && !buffer) {
                const uint32_t mip_bits = A8XX_TEX_SAMP_0_MIPMAPING_DIS | A8XX_TEX_SAMP_0_MIPFILTER_LINEAR_NEAR;
                const uint32_t min_lod = (descriptor[1] & A8XX_TEX_SAMP_1_MIN_LOD__MASK) >> A8XX_TEX_SAMP_1_MIN_LOD__SHIFT;
                if ((descriptor[0] & mip_bits) == mip_bits ||
                    min_lod > (descriptor[1] & A8XX_TEX_SAMP_1_MAX_LOD__MASK) ||
                    !std::ranges::all_of(descriptor.subspan(3), [](uint32_t word) { return word == 0; }))
                    return false;
                if (job.current.observed) {
                    job.current.observed->samplers.push_back(descriptor[0]);
                    job.current.observed->sampler_lods.push_back(descriptor[1]);
                    job.current.observed->sampler_slots.push_back(uint32_t((address - heap) / descriptor_bytes));
                }
                continue;
            }
            const uint32_t width = buffer ? descriptor[2] : descriptor[2] & A8XX_TEX_MEMOBJ_2_WIDTH__MASK;
            const uint32_t height = buffer ? 1 : (descriptor[2] & A8XX_TEX_MEMOBJ_2_HEIGHT__MASK) >>
                                    A8XX_TEX_MEMOBJ_2_HEIGHT__SHIFT;
            const auto pixels = descriptor[0] |
                                (uint64_t(descriptor[1] & A8XX_TEX_MEMOBJ_1_BASE_HI__MASK) << 32);
            const uint32_t format = descriptor[3] & A8XX_TEX_MEMOBJ_3_FMT__MASK;
            const auto* info = std::ranges::find(tex::format_table, format, &tex::FormatInfo::hw_format);
            if (info == std::end(tex::format_table))
                return false;
            const auto minimum = (uint64_t(width) + info->block_width - 1) / info->block_width * info->bytes;
            const uint32_t row_bytes = buffer ? minimum : pitch_bits / 8;
            const uint64_t rows = (height + info->block_height - 1) / info->block_height;
            const uint32_t layers = (descriptor[1] & A8XX_TEX_MEMOBJ_1_DEPTH__MASK) >> A8XX_TEX_MEMOBJ_1_DEPTH__SHIFT;
            const uint64_t stride = uint64_t(descriptor[7] & A8XX_TEX_MEMOBJ_7_ARRAY_SLICE_OFFSET__MASK) << 12;
            const uint32_t tile = descriptor[4] & A8XX_TEX_MEMOBJ_4_TILE_MODE__MASK;
            const bool ubwc = !buffer && (descriptor[4] & A8XX_TEX_MEMOBJ_4_FLAG);
            // Glyphs are staged through their full pitch. Other linear imports
            // can end immediately after the final logical block.
            const uint64_t layer_bytes = !rows ? 0 : format == FMT6_A8_UNORM ?
                rows * row_bytes : ubwc ? ((rows + 15) & ~15ull) * row_bytes : (rows - 1) * row_bytes + minimum;
            const uint64_t bytes = layer_bytes + stride * (std::max(1u, layers) - 1);
            if (!width || !height || pitch_bits % 8 || row_bytes < minimum ||
                (layers > 1 && stride < layer_bytes) ||
                (tile != TILE6_LINEAR && tile != TILE6_2 && tile != TILE6_3))
                return false;
            const auto* image = referenced(job, pixels, bytes, buffer ? 1 : 64, true);
            if (!image)
                return false;
            uint64_t flags = 0;
            if (ubwc) {
                flags = (descriptor[4] & A8XX_TEX_MEMOBJ_4_FLAG_LO__MASK) |
                    (uint64_t(descriptor[5] & A8XX_TEX_MEMOBJ_5_FLAG_HI__MASK) << 32);
                const auto flag_pitch = (descriptor[5] & A8XX_TEX_MEMOBJ_5_FLAG_BUFFER_PITCH__MASK) >>
                    A8XX_TEX_MEMOBJ_5_FLAG_BUFFER_PITCH__SHIFT;
                const auto block_height = info->bytes == 32 ? 2u : 4u;
                const uint64_t flag_rows = ((uint64_t(height) + block_height - 1) / block_height + 15) & ~15ull;
                const uint64_t flag_bytes = flag_pitch * 64 * flag_rows;
                const uint64_t flag_stride = uint64_t(descriptor[8] & A8XX_TEX_MEMOBJ_8_FLAG_ARRAY_PITCH__MASK) << 12;
                if (tile != TILE6_3 || !flag_bytes || (layers > 1 && flag_stride < flag_bytes) ||
                    referenced(job, flags, flag_bytes + flag_stride * (std::max(1u, layers) - 1), 4096, true) != image)
                    return false;
            }
            if (job.current.observed)
                job.current.observed->images.push_back({
                    image->data().subspan(pixels - image->address, bytes), width, height, row_bytes,
                    format, pixels, descriptor[3], layers, stride,
                    (descriptor[1] >> 17) & 7, layers, (descriptor[6] >> 28) + 1, flags,
                    uint32_t((address - heap) / descriptor_bytes),
                    bool(descriptor[4] & A8XX_TEX_MEMOBJ_4_SRGB)});
        }
        return false;
    }

    bool check_ibos(Job& job, uint64_t heap, std::span<GpuRange> ranges)
    {
        constexpr uint64_t stride = sizeof(tex::TextureDescriptor);
        const auto* table = referenced(job, heap, ranges.size() * stride, stride);
        if (!table)
            return false;
        for (unsigned i = 0; i < ranges.size(); ++i) {
            const auto desc = words(*table, heap + i * stride, stride);
            const uint64_t base = desc[0] |
                                  (uint64_t(desc[1] & A8XX_TEX_MEMOBJ_1_BASE_HI__MASK) << 32);
            const uint64_t elements = desc[2] & (A8XX_TEX_MEMOBJ_2_WIDTH__MASK |
                                                A8XX_TEX_MEMOBJ_2_HEIGHT__MASK);
            if ((desc[1] & A8XX_TEX_MEMOBJ_1_TYPE__MASK) != A8XX_TEX_MEMOBJ_1_TYPE(A6XX_TEX_BUFFER) ||
                (desc[1] & A8XX_TEX_MEMOBJ_1_STRUCTSIZETEXELS__MASK) != A8XX_TEX_MEMOBJ_1_STRUCTSIZETEXELS(1) ||
                (desc[3] & A8XX_TEX_MEMOBJ_3_FMT__MASK) != A8XX_TEX_MEMOBJ_3_FMT(FMT6_16_UINT) ||
                !referenced(job, base, elements * 2, 4, true))
                return false;
            ranges[i] = {base, elements * 2};
            if (job.current.observed)
                job.current.observed->ibos.push_back({base, elements * 2});
        }
        if (job.current.observed)
            job.current.observed->ibo_heap = heap;
        return true;
    }

    bool check_cs_load(Job& job, std::span<const uint32_t> payload, std::span<const GpuRange> ibos)
    {
        if (payload.size() < 3 || payload[1] || payload[2])
            return false;
        const auto ctrl = payload.front();
        if ((ctrl & CP_LOAD_STATE6_0_STATE_SRC__MASK) != CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) ||
            (ctrl & CP_LOAD_STATE6_0_STATE_BLOCK__MASK) != CP_LOAD_STATE6_0_STATE_BLOCK(SB6_CS_SHADER))
            return false;
        if ((ctrl & CP_LOAD_STATE6_0_STATE_TYPE__MASK) != CP_LOAD_STATE6_0_STATE_TYPE(ST6_UBO) ||
            (ctrl >> CP_LOAD_STATE6_0_NUM_UNIT__SHIFT) != 1 || payload.size() != 5)
            return false;

        const uint64_t iova = payload[3] | (uint64_t(payload[4] & A6XX_UBO_1_BASE_HI__MASK) << 32);
        const uint64_t bytes = uint64_t(payload[4] >> A6XX_UBO_1_SIZE__SHIFT) * 16;
        const auto* bo = referenced(job, iova, bytes, 16);
        if (!bo)
            return false;
        const auto slot = ctrl & CP_LOAD_STATE6_0_DST_OFF__MASK;
        if (slot == PIANO_DIRECT_AIR_UBO && job.current.observed && bytes <= sizeof(AirData))
            std::ranges::copy(words(*bo, iova, bytes), job.current.observed->air_data.begin());
        if (slot == PIANO_DIRECT_AIR_UBO && bytes > PIANO_DIRECT_AIR_PUSH_BYTES) {
            const auto data = words(*bo, iova, bytes);
            const auto blob = data[PIANO_DIRECT_AIR_BLOB_DWORD] |
                              (uint64_t(data[PIANO_DIRECT_AIR_BLOB_DWORD + 1]) << 32);
            if (data.size() > PIANO_DIRECT_LOOKUP_DWORD) {
                if (data.size() > PIANO_DIRECT_AIR_DATA_DWORDS)
                    return false;
                bool found = false;
                if (data.size() > PIANO_DIRECT_LINEAR_VIEWS_DWORD) {
                    // The view-class row: two whole-word sets inside a resident range.
                    const auto address = data[PIANO_DIRECT_LINEAR_VIEWS_DWORD] |
                                         uint64_t(data[PIANO_DIRECT_LINEAR_VIEWS_DWORD+1]) << 32;
                    const auto length = data[PIANO_DIRECT_LINEAR_VIEWS_DWORD+2];
                    const auto* set = referenced(job, address, length, 16);
                    if (!set || !length || length % 8 || data[PIANO_DIRECT_LINEAR_VIEWS_DWORD+3])
                        return false;
                    if (job.current.observed) {
                        const auto rows = words(*set, address, length);
                        job.current.observed->linear_views = rows.first(rows.size() / 2);
                        job.current.observed->clamp_views = rows.subspan(rows.size() / 2);
                    }
                    found = true;
                }
                for (size_t offset = PIANO_DIRECT_LOOKUP_DWORD; offset < std::min<size_t>(data.size(),
                         PIANO_DIRECT_LINEAR_VIEWS_DWORD); offset += 4) {
                    const auto address = data[offset] | uint64_t(data[offset+1]) << 32;
                    const auto length = data[offset+2];
                    if (!address && !length)
                        continue;
                    const auto* table = referenced(job, address, length, 16);
                    const auto kind = (offset - PIANO_DIRECT_LOOKUP_DWORD) / 4;
                    if (!table || !length || length % (kind == 3 ? 4 : 16) || data[offset+3])
                        return false;
                    auto rows = words(*table, address, length);
                    if (kind == 3) {
                        if (rows[0])
                            return false;
                        for (size_t i = 1; i < rows.size(); i += 1 + rows[i])
                            if (rows[i] < 2 || rows[i] > rows.size()-i-1 || rows[i+1] != 1 || rows[i+2] != rows[i]-2)
                                return false;
                        if (job.current.observed)
                            job.current.observed->lookups[kind] = rows;
                        found = true;
                        continue;
                    }
                    // HandleTable.hpp: a power of two of rows, an ID at its low word modulo that
                    // count, every row no ID takes (row zero always) all zero.
                    const size_t count = rows.size() / 4;
                    if (!std::has_single_bit(count))
                        return false;
                    for (size_t i = 0; i < count; ++i) {
                        const auto row = rows.subspan(4 * i, 4);
                        const bool empty = !row[0] && !row[1];
                        if (empty ? row[2] || row[3]
                                  : !i || (row[0] & (count - 1)) != i || !row[2] || (kind != 2 && row[2] >= count))
                            return false;
                    }
                    if (job.current.observed)
                        job.current.observed->lookups[(offset-PIANO_DIRECT_LOOKUP_DWORD)/4] = rows;
                    found = true;
                }
                if (!blob)
                    return found;
            }
            const auto* blob_bo = referenced(job, blob, 16, 16);
            if (blob_bo && job.current.observed)
                job.current.observed->blob_prefix = words(*blob_bo, blob, 16);
            return blob_bo;
        }
        if (slot == PIANO_DIRECT_AIR_ROOT_UBO)
            return check_root_table(job, iova);
        if (slot != PIANO_DIRECT_ARGUMENT_UBO && slot != PIANO_DIRECT_AIR_STORAGE_UBO)
            return true;
        if (bytes > sizeof(ArgumentTable))
            return false;

        auto entries = words(*bo, iova, bytes);
        const uint64_t first = entries[0] | (uint64_t(entries[1]) << 32);
        if (slot == PIANO_DIRECT_ARGUMENT_UBO && entries.size() == 4 && first && !entries[2] && !entries[3])
            return check_root_table(job, first);
        for (unsigned i = 0; !entries.empty(); ++i) {
            const uint64_t arg = entries[0] | (uint64_t(entries[1]) << 32);
            // An ISAM binding's record repeats its descriptor's base address and size (air_streams.h
            // reads the address here). Match the descriptors in binding order; every descriptor
            // must be matched by a record that names its address.
            if (!ibos.empty() && entries[2] && arg == ibos.front().address &&
                (entries[2] & ~1u) == ibos.front().bytes)
                ibos = ibos.subspan(1);
            if (entries[3] || ((arg || entries[2]) && !check_argument(job, i, arg, entries[2])))
                return false;
            entries = entries.subspan(4);
        }
        return ibos.empty();
    }

    bool check_argument(Job& job, unsigned index, uint64_t address, uint64_t length)
    {
        auto* bo = referenced(job, address, length, 1, true);
        if (!bo)
            return false;
        if (job.current.observed && index < job.current.observed->arguments.size())
            job.current.observed->arguments[index] = {bo->data().subspan(address - bo->address, length),
                                              bo->read_only};
        return true;
    }

    bool check_root_table(Job& job, uint64_t iova)
    {
        const auto* bo = referenced(job, iova, sizeof(RootTable), 32);
        if (!bo)
            return false;
        RootTable table;
        std::memcpy(&table, bo->data().data() + (iova - bo->address), sizeof(table));
        auto& sink = table.entries[1];
        if (sink[1] == sizeof(RootTable) / sizeof(RootTable::Entry)) {
            // The extended directory follows the fixed table. Independently
            // verify every range and the submit references before observing it.
            const auto address = iova + sizeof(RootTable);
            if (!sink[2] || sink[2] > bo->data().size() / sizeof(RootTable::Entry) ||
                referenced(job, address, sink[2] * sizeof(RootTable::Entry), 32) != bo)
                return false;
            uint64_t end = 0;
            for (size_t i = 0; i < sink[2]; ++i) {
                RootTable::Entry row;
                std::memcpy(&row, bo->data().data() + (address - bo->address) + i * sizeof(row), sizeof(row));
                // Only an indirect command buffer's records have a shader address of their own.
                const bool records = row[1] >> 63 && !(row[1] & 0x7fffffff);
                if ((row[0] != row[1] && !records) || row[1] < end || row[3] || !row[2] ||
                    !check_argument(job, buffer_slots, row[0], row[2]))
                    return false;
                if (job.current.observed) {
                    const auto* data = referenced(job, row[0], row[2], 1, true);
                    job.current.observed->residents.push_back({row[0],
                        data->data().subspan(row[0] - data->address, row[2]), row[1]});
                }
                end = records ? row[1] + 1 : row[0] + row[2];
            }
            sink[1] = RootTable::first_resident;
            sink[2] = 0;
        }
        if (table.entries[0] != RootTable::Entry{} ||
            sink[0] != iova + offsetof(RootTable, sink) ||
            sink[1] != RootTable::first_resident || sink[2] > PIANO_DIRECT_BINDINGS || sink[3])
            return false;

        const rt::Resolve resolve = [&](uint64_t address, size_t bytes) -> std::span<const std::byte> {
            const auto* retained = referenced(job, address, bytes, 4);
            if (!retained)
                return {};
            return {retained->data().data() + (address - retained->address), bytes};
        };
        uint64_t end = 0;
        for (unsigned i = 2; i < table.entries.size(); ++i) {
            const auto& entry = table.entries[i];
            const bool resident = i >= RootTable::first_resident;
            if ((resident && i >= sink[1] + sink[2]) ||
                (!resident && !entry[0])) {
                if (entry != RootTable::Entry{})
                    return false;
                continue;
            }
            if (entry[0] != entry[1] || (resident && (entry[3] || entry[0] < end)))
                return false;
            const uint64_t kind = entry[3] >> PIANO_ROOT_KIND_SHIFT;
            const auto past_word = uint32_t(entry[3]);
            if (past_word && (kind || past_word > 3 || entry[0] % 4 || entry[2] <= past_word))
                return false;
            if (kind) {
                if (!options_.raytracing || kind > PIANO_RT_TLAS ||
                    !rt::validate_bvh(resolve(entry[0], entry[2]), entry[0], unsigned(kind), resolve))
                    return false;
                if (job.current.observed)
                    job.current.observed->acceleration_structures[i - PIANO_ROOT_FIRST_SLOT] = entry[0];
            } else if (!check_argument(job, resident ? buffer_slots : i - 2, entry[0], entry[2]))
                return false;
            if (resident)
                end = entry[0] + entry[2];
        }
        return true;
    }

    IOReturn wait(const NativeAdrenoAbiWaitFence& req)
    {
        if (req.fence > UINT32_MAX || !req.fence)
            return kIOReturnBadArgument;
        const bool nested = options_.nested && options_.nested->active;
        const auto iter = std::ranges::find_if(jobs_, [&](const Job& job) {
            return job.fence == req.fence && (nested || !job.nested);
        });
        if (iter == jobs_.end()) {
            if (req.fence == discarded_fence_)
                return NativeAdrenoAbiFenceDiscarded;
            // A wait on this connection can retire work from another client
            // of the same transport. Fence zero is skipped at rollover.
            const uint64_t distance = last_fence_ >= req.fence ? last_fence_ - req.fence
                : uint64_t(last_fence_) + UINT32_MAX - req.fence;
            if (distance < issued_count_ && issued_count_ - distance <= completed_count_)
                return kIOReturnSuccess;
            return kIOReturnBadArgument;
        }
        if (!req.timeout_ns)
            return kIOReturnTimeout;

        auto count = std::distance(jobs_.begin(), iter) + 1;
        while (count-- > 0) {
            const auto& job = jobs_.front();
            if (job.fence == discarded_fence_ || (nested && job.nested && options_.nested->drop)) {
                jobs_.pop_front();
                ++completed_count_;
                continue;
            }
            for (const auto& dispatch : job.dispatches) {
                for (const auto& copy : dispatch.copies)
                    std::memmove(copy.destination, copy.source ? copy.source :
                        reinterpret_cast<const std::byte*>(&copy.value), copy.bytes);
                if (dispatch.observed) {
                    if (dispatch.indirect)
                        std::memcpy(dispatch.observed->groups.data(), dispatch.indirect, sizeof(Size));
                    if (!dispatch.observed->blit && !dispatch.copies.empty())
                        std::memcpy(dispatch.observed->indirect_driver_groups.data(),
                                    dispatch.copies.front().destination, sizeof(Size));
                    if (options_.complete)
                        options_.complete(options_.context, *dispatch.observed);
                }
            }
            // Deterministic 10 us per read and an extra 100 us per IB.
            if (options_.execute_endpoints)
                counter_ = std::max(counter_, timing::mock_counter_now());
            else
                counter_ += 1920;
            for (auto* dst : job.samples) {
                counter_ += options_.execute_endpoints ? 1 : 192;
                std::memcpy(dst, &counter_, sizeof(counter_));
            }
            for (auto* dst : job.endpoints) {
                const auto ticks = endpoint_sample_ < options_.endpoint_ticks.size() ?
                    options_.endpoint_ticks[endpoint_sample_++] : ++counter_;
                std::memcpy(dst, &ticks, sizeof(ticks));
            }
            std::memcpy(job.writeback->data().data() + job.offset, &job.tag, sizeof(job.tag));
            jobs_.pop_front();
            ++completed_count_;
        }
        return req.fence == discarded_fence_ ? NativeAdrenoAbiFenceDiscarded : kIOReturnSuccess;
    }

    std::mutex mutex_;
    MockOptions options_;
    MockPm4Stats* stats_;
    unsigned fault_attempts_ = 0;
    unsigned fault2_attempts_ = 0;
    uint64_t attempts_ = 0;
    std::map<uint64_t, Object> objects_;
    std::deque<Job> jobs_;
    uint64_t next_handle_ = 1;
    uint32_t next_token_ = 1;
    uint32_t last_fence_ = UINT32_MAX - 2;
    uint32_t discarded_fence_ = 0;
    uint64_t counter_ = UINT32_MAX - 256u;
    size_t endpoint_sample_ = 0;
    uint64_t issued_count_ = 0;
    uint64_t completed_count_ = 0;
};
} // namespace

std::shared_ptr<Transport> make_mock(MockOptions options)
{
    return std::make_shared<MockTransport>(options);
}

std::vector<MockPage> mock_bindings(Transport& mock, uint64_t handle) { return static_cast<MockTransport&>(mock).bindings(handle); }
std::span<std::byte> mock_bytes(Transport& mock, uint64_t handle) { return static_cast<MockTransport&>(mock).bytes(handle); }

std::shared_ptr<Transport> make_counting_mock(MockOptions options, MockPm4Stats& stats)
{
    return std::make_shared<MockTransport>(options, &stats);
}

std::unique_ptr<Engine> make_mock_engine(MockOptions options)
{
    return std::make_unique<Engine>(OwnTransport{make_mock(options), Backend::mock});
}

static OwnTransport open_backend(Backend backend)
{
    if (backend != Backend::mock) {
        if (auto io = make_iokit(backend == Backend::iokit))
            return {std::move(io), Backend::iokit};
    }
    return {make_mock(), Backend::mock};
}

} // namespace piano::a830::detail

namespace piano::a830 {
Engine::Engine(Backend backend) : Engine(detail::open_backend(backend)) {}

std::unique_ptr<NBDirectComputeEngine> NBDirectComputeEngine::create_if_enabled(Backend backend)
{
    if (!compute_requested())
        return {};
    return std::unique_ptr<NBDirectComputeEngine>(new NBDirectComputeEngine(std::make_shared<Engine>(backend)));
}
} // namespace piano::a830
