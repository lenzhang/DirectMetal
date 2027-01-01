/* SPDX-License-Identifier: MIT */
#include "piano_a830_direct.hpp"

#include "PianoGpuInputs.h"
#include "NativeAdrenoDirectShared.h"
#include "direct_defaults.h"
#include "blit/DirectBlitPm4.hpp"
#include "service/DirectTarget.h"
#include "AirInput.hpp"
#include "compiler.h"
#include "DirectRdDump.h"
#include "HandleTable.hpp"
#include "HostImport.hpp"
#include "MappedCopy.hpp"
#include "StorageIntervals.hpp"
#include "DirectBuildTag.h"
#include "cache/ComputeArtifact.hpp"
#include "rt/bvh.hpp"
#include "pm4.hpp"
#include "GpuTiming.hpp"
#include "cache/DirectShaderCacheFormat.hpp"
#include "texture.hpp"
#include "tex/DirectTextureIO.hpp"
#include "iokit.hpp"
#include "transport.hpp"

#include <libkern/OSCacheControl.h>
#include <mach/mach_time.h>

#include <algorithm>
#include <bit>
#include <cassert>
#include <charconv>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <list>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>

extern "C" {
bool piano_direct_dump_isa_enabled(void);
const char* piano_direct_set_compile_label(const char* label);
uint64_t piano_direct_variant_hash(uint32_t chip_id,
                                   const uint32_t* words, size_t count,
                                   const char* entry, const char* metal_entry,
                                   const piano_direct_air_abi* abi,
                                   uint32_t allowed_isam,
                                   piano_grid_part part,
                                   const uint16_t local[3]);
}

unsigned piano::a830::compute_window_depth()
{
    static_assert(piano::a830::direct_defaults::max_compute_depth == max_compute_depth);
    static const unsigned depth = [] {
        return direct_defaults::resolve_compute_depth(std::getenv("PIANO_DIRECT_COMPUTE_DEPTH"));
    }();
    return depth;
}

namespace piano::a830::detail {
namespace timing {
// Engine::submit and the wrapper below are synchronous on the caller's thread.
// The shared record itself belongs to the returned TimedSubmission and slot.
thread_local std::shared_ptr<SubmitTiming> latest_submission;
}
namespace {

using namespace std::chrono_literals;
constexpr size_t gpu_page = 4096;
constexpr size_t slab_bytes = 64 * 1024;
constexpr size_t slot_alignment = 256;
constexpr size_t small_slot_max = 16 * 1024;
// BoMap preserves the exact client address. Match the SMMU block and leaf group sizes.
constexpr size_t block_align = 2 * 1024 * 1024;
constexpr size_t hint_align = 64 * 1024;
constexpr size_t idle_budget = 16 * 1024 * 1024;
constexpr size_t command_bytes = 2048;
constexpr size_t root_offset = (sizeof(ArgumentTable) + sizeof(piano_direct_driver_params) + 31) &
                               ~size_t(31);
constexpr size_t air_offset = root_offset + sizeof(RootTable);
constexpr size_t storage_offset = air_offset + sizeof(AirData);
constexpr size_t ibo_offset = (storage_offset + sizeof(ArgumentTable) + 63) & ~size_t(63);
constexpr size_t status_offset = ibo_offset + sizeof(IboTable);
constexpr size_t parameter_bytes = status_offset + 32;
constexpr auto queue_timeout = 5s;
constexpr auto resync_timeout = 10s;

// Opt-in metadata only. Keep the trace off the measured path by default.
bool trace_compute()
{
    static const bool enabled = [] {
        const char* value = std::getenv("PIANO_DIRECT_TRACE_COMPUTE");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

bool dump_isa_enabled()
{
    static const bool enabled = piano_direct_dump_isa_enabled();
    return enabled;
}

bool rd_dump_enabled()
{
    static const bool enabled = piano_direct_rd_enabled();
    return enabled;
}

// Reuse the existing once-per-IB trace branch. No timing checks in
// dispatch encoding, submission retries or fence retirement.
bool ib_diagnostics()
{
    static const bool enabled = trace_compute() || timing::mode();
    return enabled;
}

bool turnip_barriers()
{
    static const bool enabled = [] {
        return direct_defaults::resolve_uche_turnip(std::getenv("PIANO_DIRECT_UCHE_BARRIER"));
    }();
    return enabled;
}

bool grid_partition_enabled()
{
    static const bool enabled = [] {
        const char* value = std::getenv("PIANO_DIRECT_GRID_PARTITION");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

bool pipeline_dispatches()
{
    static const bool enabled = [] {
        return direct_defaults::resolve_pipeline_dispatches(std::getenv("PIANO_DIRECT_PIPELINE_DISPATCHES"),
                                                            std::getenv("PIANO_DIRECT_ISOLATE_KERNELS"));
    }();
    return enabled;
}

bool compute_diagnostics()
{
    static const bool enabled = [] {
        const char* value = std::getenv("PIANO_METAL_DIRECT_STATS");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

uint64_t diagnostic_clock()
{
    if (!compute_diagnostics())
        return 0;
    const auto elapsed = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
}

std::chrono::milliseconds fence_timeout()
{
    static const auto timeout = [] {
        const char* value = std::getenv("PIANO_DIRECT_FENCE_TIMEOUT_MS");
        if (value) {
            uint64_t parsed = 0;
            const char* end = value + std::strlen(value);
            const auto result = std::from_chars(value, end, parsed);
            constexpr auto max_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::nanoseconds::max()).count();
            if (result.ec == std::errc{} && result.ptr == end && parsed && parsed <= uint64_t(max_ms))
                return std::chrono::milliseconds(parsed);
        }
        return std::chrono::milliseconds(30000);
    }();
    return timeout;
}

// The CPU and GPU can sit in different shareability domains. Use
// outer-shareable barriers around submission and fence observation.
void publish_to_gpu() { __asm__ volatile("dmb oshst" ::: "memory"); }
void acquire_from_gpu() { __asm__ volatile("dmb oshld" ::: "memory"); }

void check(IOReturn status, const char* operation)
{
    if (status == kIOReturnSuccess)
        return;
    char code[16];
    std::snprintf(code, sizeof(code), "0x%08x", uint32_t(status));
    throw std::runtime_error(std::string(operation) + " (" + code + ")");
}

struct Slab {
    enum class Slot : uint8_t { unused, live, reusable };

    size_t slot_bytes;
    GpuRange range;
    std::vector<Slot> slots;
    size_t used = 0;
    uint64_t handle = 0;
    uintptr_t cpu = 0;
    uint32_t token = 0;
    bool retiring = false;
    bool imported = false;
    bool borrowed = false;
    bool read_only = false;
    bool heap = false;
    std::shared_ptr<HostImport> host;
};

class Arena;
} // namespace

struct Slice {
    Slice(std::shared_ptr<Arena> owner, Slab* slab, size_t slot, size_t length)
        : arena(std::move(owner)), backing(slab), index(slot), bytes(length) {}
    Slice(std::shared_ptr<Slice> heap, size_t offset, size_t length)
        : arena(heap->arena), backing(heap->backing), index(heap->index), bytes(length),
          heap_offset(offset), parent(std::move(heap)) {}
    Slice(std::shared_ptr<Arena> arena, GpuRange range, std::shared_ptr<const void> owner,
          bool read_only)
        : arena(std::move(arena)), borrowed(std::make_unique<Slab>()), backing(borrowed.get()),
          index(0), bytes(range.bytes), owner(std::move(owner))
    {
        backing->borrowed = true;
        backing->range = range;
        backing->read_only = read_only;
    }
    ~Slice();

    size_t offset() const
    {
        if (backing->imported || backing->heap || backing->borrowed)
            return heap_offset;
        return index * backing->slot_bytes;
    }
    GpuRange range() const { return {backing->range.address + offset(), bytes}; }
    std::byte* data() const
    {
        // A rounded page base can precede the caller's C++ allocation.
        return backing->host ? backing->host->logical : reinterpret_cast<std::byte*>(backing->cpu) + offset();
    }

    std::shared_ptr<Arena> arena;
    std::unique_ptr<Slab> borrowed;
    Slab* backing;
    size_t index;
    size_t bytes;
    size_t heap_offset = 0;
    // Protected by EngineState::mutex. Never reconsider a possibly
    // GPU-written inline allocation, even after fence retirement.
    bool inline_written = false;
    // The last submission that listed this slice, and its place in that list (Submission::hold). Same lock.
    uint64_t held_by = 0;
    size_t held_at = 0;
    std::shared_ptr<Slice> parent;
    std::shared_ptr<const void> owner;
};

namespace {

class Arena : public std::enable_shared_from_this<Arena> {
public:
    explicit Arena(std::shared_ptr<Transport> io, std::optional<IovaWindow> window)
        : io_(std::move(io)), shared_(window.has_value())
    {
        check(io_->query(NativeAdrenoMethodQuery, params), "PianoA830 Query");
        if (params.abi_version != NativeAdrenoAbiVersion || !pin_limit())
            throw std::runtime_error("PianoA830 requires submit ABI v6");
        check(io_->query(NativeAdrenoMethodGetDeviceInfo, device), "PianoA830 GetDeviceInfo");
        if (device.chip_id != PIANO_GPU_CHIP_ID || !(device.flags & NativeAdrenoDeviceClientIova))
            throw std::runtime_error("PianoA830 did not advertise a client-managed A830 VA window");

        if (params.input_bits < 32 || params.input_bits > 48 || !device.va_start ||
            ((device.va_start | device.va_size) % gpu_page) != 0)
            throw std::runtime_error("PianoA830 returned an invalid VA aperture");
        const uint64_t limit = UINT64_C(1) << params.input_bits;
        if (device.va_start >= limit || device.va_size < gpu_page ||
            device.va_size > limit - device.va_start)
            throw std::runtime_error("PianoA830 VA aperture exceeds its reported address width");

        if (window) {
            const GpuRange aperture{device.va_start, device.va_size};
            if (window->bytes % gpu_page || !aperture.contains(window->base, window->bytes, gpu_page))
                throw std::invalid_argument("PianoA830 partition is outside the client VA aperture");
            if (window->base + window->bytes == device.va_start + device.va_size)
                legacy_ = {device.va_start, window->base - device.va_start};
            device.va_start = window->base;
            device.va_size = window->bytes;
        }

        max_bo_ = std::min(params.max_bo_bytes, device.va_size) & ~(gpu_page - 1);
        if (max_bo_ < gpu_page)
            throw std::runtime_error("PianoA830 BO limit cannot hold one GPU page");
    }

    bool contains_legacy(GpuRange range, bool imported) const
    {
        return shared_ && legacy_.contains(range.address, range.bytes, imported ? 1 : 4);
    }

    size_t max_bo_bytes() const { return max_bo_; }
    uint32_t pin_limit() const {
        return (params.flags & NativeAdrenoParamsPinLimitMask) >> NativeAdrenoParamsPinLimitShift;
    }
    // A compute stream has dispatches, copies by the CP and waits, but no tiles and no draws: the CP keeps all of its state when it
    // leaves it for another program's job (preamble, begin_batch_work). A render pass never carries the mark.
    uint64_t leave_mark() const { return params.flags & NativeAdrenoParamsBufferLeave ? NativeAdrenoSubmitBufferLeave : 0; }

    ~Arena()
    {
        // Close owns cleanup after an ambiguous job or mapping failure. Every
        // backing object named by a job is in that job's kernel IB list.
        bool abandoned = abandoned_;
        if (!abandoned) {
            const auto deadline = std::chrono::steady_clock::now() + queue_timeout;
            for (auto& slab : slabs_) {
                for (;;) {
                    const auto result = dispose(slab);
                    if (result == kIOReturnSuccess)
                        break;
                    if (!shared_ || (result != kIOReturnBusy && result != kIOReturnNotReady) ||
                        std::chrono::steady_clock::now() >= deadline) {
                        io_->abandon();
                        abandoned = true;
                        break;
                    }
                    std::this_thread::sleep_for(1ms);
                }
            }
        }
        if (abandoned) {
            // Release CPU mappings, including those of a slab whose disposal just failed (a refused unmap is tried once more;
            // the arena's pointers into it die here). Leave BO and lease recovery to close.
            for (auto& slab : slabs_)
                if (slab.cpu && !slab.imported)
                    (void)io_->unmap_cpu(slab.token, slab.cpu);
        }
    }

    std::shared_ptr<Slice> allocate(size_t bytes, bool heap = false, bool single_ib = false)
    {
        std::lock_guard lock(mutex_);
        if (abandoned_)
            throw std::runtime_error("PianoA830 allocator is unavailable after a transport error");
        if (!bytes || bytes > max_bo_)
            throw std::invalid_argument("buffer exceeds the PianoA830 BO size limit");

        size_t slot_bytes = heap ? (bytes + slot_alignment - 1) & ~(slot_alignment - 1)
                                 : std::bit_ceil(std::max(bytes, slot_alignment));
        if (slot_bytes > max_bo_)
            slot_bytes = max_bo_;
        auto slab = std::ranges::find_if(slabs_, [&](const Slab& candidate) {
            return !candidate.retiring && candidate.heap == heap && candidate.slot_bytes == slot_bytes &&
                   candidate.used < candidate.slots.size() && (!single_ib ||
                   (candidate.range.address >> 32) == ((candidate.range.address + candidate.range.bytes - 1) >> 32));
        });
        if (slab == slabs_.end())
            slab = new_slab(slot_bytes, heap, single_ib);

        const auto reusable = std::ranges::find(slab->slots, Slab::Slot::reusable);
        const bool reused = reusable != slab->slots.end();
        const auto slot = reused ? reusable : std::ranges::find(slab->slots, Slab::Slot::unused);
        const size_t index = size_t(slot - slab->slots.begin());

        auto slice = std::make_shared<Slice>(shared_from_this(), &*slab, index, bytes);
        *slot = Slab::Slot::live;
        if (slab->used++ == 0)
            idle_bytes_ -= slab->range.bytes;
        ++stats_.allocations;
        stats_.reuses += reused;
        std::memset(slice->data(), 0, bytes);
        return slice;
    }

    std::shared_ptr<Slice> import(void* pointer, size_t bytes, bool read_only, bool linear_image = false)
    {
        std::lock_guard lock(mutex_);
        if (abandoned_)
            throw std::runtime_error("PianoA830 allocator is unavailable after a transport error");
        if (!(params.flags & NativeAdrenoParamsHostImport))
            throw std::runtime_error("PianoA830 connection does not support host imports");
        auto host = std::make_shared<HostImport>(pointer, bytes, max_bo_,
                                                  device.flags & NativeAdrenoDeviceCachedCoherent, linear_image);
        auto slab = reserve(host->mapped, host->mapped, true);
        slab->host = host;
        slab->read_only = read_only;
        try {
            NativeAdrenoAbiBoAllocReply imported{};
            const auto status = io_->request(NativeAdrenoMethodBoImport,
                                             NativeAdrenoAbiBoImport{host->base, host->mapped, 0}, imported);
            check_allocation(*slab, status, imported, "PianoA830 BoImport");
            map_gpu(*slab, read_only ? 1 : 3);
            slab->cpu = reinterpret_cast<uintptr_t>(pointer) - host->head;
            auto slice = std::make_shared<Slice>(shared_from_this(), &*slab, 0, bytes);
            slice->heap_offset = host->head;
            if (host->staging)
                slice->owner = host; // preserve private pages on ambiguous retirement
            slab->slots[0] = Slab::Slot::live;
            slab->used = 1;
            ++stats_.allocations;
            ++stats_.backing_objects;
            return slice;
        } catch (...) {
            if (dispose(*slab) == kIOReturnSuccess)
                slabs_.erase(slab);
            throw;
        }
    }

    void release(Slab& slab, size_t slot)
    {
        std::lock_guard lock(mutex_);
        slab.slots[slot] = Slab::Slot::reusable;
        if (--slab.used == 0) {
            if (slab.imported)
                slab.retiring = true;
            else
                idle_bytes_ += slab.range.bytes;
            trim();
        }
    }

    void begin_job()
    {
        std::lock_guard lock(mutex_);
        if (abandoned_)
            throw std::runtime_error("PianoA830 connection is unavailable");
        ++jobs_;
    }

    void end_job()
    {
        std::lock_guard lock(mutex_);
        --jobs_;
        trim();
    }

    void abandon()
    {
        std::lock_guard lock(mutex_);
        abandon_locked();
    }

    CacheStats stats() const
    {
        std::lock_guard lock(mutex_);
        return stats_;
    }

    Transport& io() const { return *io_; }

    NativeAdrenoAbiParams params{};
    NativeAdrenoAbiDeviceInfo device{};

private:
    using Slabs = std::list<Slab>;

    Slabs::iterator reserve(size_t bytes, size_t slot_bytes, bool imported, bool single_ib = false)
    {
        auto find_gap = [&](uint64_t alignment) {
            uint64_t next = device.va_start;
            auto position = slabs_.begin();
            for (;; ++position) {
                // Align before the IB check. A bump to a 4 GiB boundary preserves either alignment.
                next = (next + alignment - 1) & ~(alignment - 1);
                if (single_ib && (next >> 32) != ((next + bytes - 1) >> 32))
                    next = ((next >> 32) + 1) << 32;
                if (position == slabs_.end() ||
                    (next <= position->range.address && bytes <= position->range.address - next))
                    return std::pair{next, position};
                next = std::max(next, position->range.address + position->range.bytes);
            }
        };
        const GpuRange aperture{device.va_start, device.va_size};
        // An alignment preference must not strand the last usable hole in a tight window.
        auto placement = [&] {
            if (!imported) {
                for (auto alignment : {block_align, hint_align}) {
                    if (bytes < alignment)
                        continue;
                    auto gap = find_gap(alignment);
                    if (aperture.contains(gap.first, bytes, gpu_page))
                        return gap;
                }
            }
            return find_gap(gpu_page);
        };
        auto [next, position] = placement();
        if (!aperture.contains(next, bytes, gpu_page) && !jobs_ && idle_bytes_) {
            trim(0);
            std::tie(next, position) = placement();
        }
        if (abandoned_)
            throw std::runtime_error("PianoA830 connection was lost during VA reclamation");
        if (!aperture.contains(next, bytes, gpu_page))
            throw std::runtime_error("PianoA830 client VA window is full (request " + std::to_string(bytes) +
                                     " bytes; aperture " + std::to_string(device.va_size) + " bytes)");

        // Reserve the extent and metadata before touching the kernel. A
        // failed rollback leaves it reserved until the connection closes.
        return slabs_.emplace(position, Slab{
            .slot_bytes = slot_bytes,
            .range = {next, bytes},
            .slots = std::vector<Slab::Slot>(imported ? 1 : bytes / slot_bytes),
            .imported = imported,
        });
    }

    void check_allocation(Slab& slab, IOReturn status, NativeAdrenoAbiBoAllocReply reply,
                          const char* operation)
    {
        slab.handle = reply.handle;
        if (status == kIOReturnUnderrun || (status == kIOReturnSuccess && !slab.handle))
            abandon_locked();
        check(status, operation);
        if (!slab.handle)
            throw std::runtime_error(std::string(operation) + " returned an empty handle");
    }

    void map_gpu(const Slab& slab, unsigned permissions)
    {
        const bool coherent = device.flags & NativeAdrenoDeviceCachedCoherent;
        NativeAdrenoAbiBoMap request{slab.handle, slab.range.address, permissions,
                                    coherent ? 1u : 0u, coherent ? 3u : 2u, 0};
        NativeAdrenoAbiBoMapReply mapping{};
        // The VM can temporarily be restoring process mappings.
        IOReturn status;
        for (unsigned attempt = 0;; ++attempt) {
            status = io_->request(NativeAdrenoMethodBoMap, request, mapping);
            if (status != kIOReturnNotReady || attempt == 3)
                break;
            std::this_thread::sleep_for(1ms);
        }
        check(status, "PianoA830 BoMap");
        if (mapping.iova != request.iova)
            throw std::runtime_error("PianoA830 BoMap did not preserve the requested IOVA");
    }

    Slabs::iterator new_slab(size_t slot_bytes, bool heap, bool single_ib)
    {
        const size_t rounded = (slot_bytes + gpu_page - 1) & ~(gpu_page - 1);
        const size_t bytes = !heap && slot_bytes <= small_slot_max
            ? std::max(rounded, std::min(slab_bytes, max_bo_))
            : rounded;
        auto slab = reserve(bytes, slot_bytes, false, single_ib);
        slab->heap = heap;
        if (heap)
            slab->slots.resize(1);
        try {
            NativeAdrenoAbiBoAllocReply allocation{};
            const unsigned alignment = bytes >= block_align && !(slab->range.address % block_align) ? 21u :
                                       bytes >= hint_align && !(slab->range.address % hint_align) ? 16u : 12u;
            auto status = io_->request(NativeAdrenoMethodBoAlloc,
                                       NativeAdrenoAbiBoAlloc{bytes, alignment, 0}, allocation);
            check_allocation(*slab, status, allocation, "PianoA830 BoAlloc");

            const bool coherent = device.flags & NativeAdrenoDeviceCachedCoherent;
            map_gpu(*slab, 3);

            NativeAdrenoAbiBoCpuMapReply lease{};
            status = io_->request(NativeAdrenoMethodBoCpuMap,
                                  NativeAdrenoAbiBoCpuMap{slab->handle}, lease);
            slab->token = lease.token;
            check(status, "PianoA830 BoCpuMap");
            if (!slab->token || lease.bytes < bytes)
                throw std::runtime_error("PianoA830 BoCpuMap returned an invalid CPU lease");

            size_t length = lease.bytes;
            check(io_->map_cpu(lease.token, coherent, slab->cpu, length), "PianoA830 IOConnectMapMemory64");
            if (!slab->cpu || length < bytes)
                throw std::runtime_error("PianoA830 CPU mapping is shorter than its BO");

        } catch (...) {
            slab->retiring = true;
            if (dispose(*slab) == kIOReturnSuccess)
                slabs_.erase(slab);
            throw;
        }

        ++stats_.backing_objects;
        idle_bytes_ += bytes;
        return slab;
    }

    IOReturn dispose(Slab& slab)
    {
        slab.retiring = true;
        IOReturn status = kIOReturnSuccess;
        if (slab.cpu && !slab.imported) {
            status = io_->unmap_cpu(slab.token, slab.cpu);
            if (status != kIOReturnSuccess)
                return status;
            slab.cpu = 0;
        }
        if (slab.token) {
            status = io_->send(NativeAdrenoMethodBoCpuUnmap,
                               NativeAdrenoAbiBoCpuUnmap{slab.handle, slab.token, 0});
            if (status != kIOReturnSuccess)
                return status;
            slab.token = 0;
        }
        return slab.handle ? io_->send(NativeAdrenoMethodBoFree, NativeAdrenoAbiBoFree{slab.handle})
                           : kIOReturnSuccess;
    }

    void trim(size_t budget = idle_budget)
    {
        if (jobs_ || abandoned_)
            return;

        for (auto slab = slabs_.begin(); slab != slabs_.end();) {
            if (slab->used || (!slab->retiring && idle_bytes_ <= budget)) {
                ++slab;
                continue;
            }
            if (!slab->retiring)
                idle_bytes_ -= slab->range.bytes;
            const auto status = dispose(*slab);
            if (status == kIOReturnSuccess) {
                slab = slabs_.erase(slab);
            } else if (status == kIOReturnBusy || status == kIOReturnNotReady) {
                ++slab;
            } else {
                abandon_locked();
                return;
            }
        }
    }

    void abandon_locked()
    {
        abandoned_ = true;
        io_->abandon();
    }

    std::shared_ptr<Transport> io_;
    Slabs slabs_;
    size_t idle_bytes_ = 0;
    size_t max_bo_ = 0;
    unsigned jobs_ = 0;
    bool abandoned_ = false;
    bool shared_;
    GpuRange legacy_{};
    CacheStats stats_{};
    mutable std::mutex mutex_;
};
} // namespace

Slice::~Slice()
{
    if (!parent && !borrowed)
        arena->release(*backing, index);
}

struct AirSource;

struct TextureInterface {
    std::vector<piano_direct_descriptor> descriptors;
    std::vector<piano_direct_push_word> push_words;
    size_t heap_entries = 0;
    size_t heap_stride = 0;
    uint32_t lookups = 0;
    bool linear_twins = false; // A descriptor has PIANO_DIRECT_TEX_LINEAR_TWIN: the dispatch reads a linear-view set.
};

struct Program {
    std::string trace_name;
    uint64_t variant_key = 0;
    piano_direct_shader shader;
    std::optional<Size> metal_local;
    std::shared_ptr<Slice> code;
    std::shared_ptr<Slice> blob;
    std::shared_ptr<AirSource> air;
    std::shared_ptr<const TextureInterface> textures;
    std::shared_ptr<Program> global_storage;
    std::shared_ptr<Program> prefix, last;
    // Specialized programs are owned by AirSource::variants. Never form a
    // cycle back to the source, and preserve their exact specialization.
    std::weak_ptr<AirSource> specialized_source;
    std::vector<piano_direct_spec> specialized_specs;
    std::mutex storage_mutex;
    std::map<uint32_t, std::shared_ptr<Program>> storage_variants;
    std::map<uint32_t, std::shared_ptr<Program>> offset_variants; // by piano_direct_air_abi::bind_offsets
};

struct VariantKey {
    Size local;
    bool regional = false;
    std::array<uint32_t, buffer_slots> threadgroup{};
    std::vector<uint32_t> resource_values;
    std::vector<std::pair<uint32_t, uint32_t>> xr_descriptors;
    std::array<uint32_t, 2> imageblock{}, render_area{};
    auto operator<=>(const VariantKey&) const = default;
};

struct AirSource {
    std::vector<uint32_t> spirv;
    std::string entry;
    std::string metal_entry; // the Metal function the translated entry came from
    piano_direct_air_abi abi{};
    std::vector<piano_direct_spec> specs;
    std::vector<piano_direct_rt_slot> rt_slots;
    uint32_t local_size_multiple = 1;
    std::mutex mutex;
    std::map<VariantKey, std::shared_ptr<Program>> variants;
};

struct DispatchRegion {
    Size base;
    Size grid;
    Size nominal;
};

// The textures and samplers of one dispatch by slot. It points into the caller's lists for the length of one submit call.
struct ResourceBindings {
    DispatchResources bound;

    explicit ResourceBindings(DispatchResources resources = {}) : bound(resources)
    {
        for (size_t i = 0; i < bound.textures.size(); ++i) {
            const auto& bind = bound.textures[i];
            if (bind.index >= texture_at_.size() || texture_at_[bind.index] || !bind.texture)
                throw std::invalid_argument("invalid or duplicate compute texture binding");
            texture_at_[bind.index] = uint8_t(i + 1);
        }
        for (size_t i = 0; i < bound.samplers.size(); ++i) {
            const auto& bind = bound.samplers[i];
            if (bind.index >= sampler_at_.size() || sampler_at_[bind.index])
                throw std::invalid_argument("invalid or duplicate compute sampler binding");
            sampler_at_[bind.index] = uint8_t(i + 1);
        }
    }

    const Texture2D* texture(unsigned slot) const
    {
        const auto at = texture_at_.at(slot);
        return at ? &bound.textures[at - 1].texture : nullptr;
    }

    const Sampler* sampler(unsigned slot) const
    {
        const auto at = sampler_at_.at(slot);
        return at ? &bound.samplers[at - 1].sampler : nullptr;
    }

    bool linearizes_xr() const
    {
        return std::ranges::any_of(bound.textures, [](const TextureBinding& t) { return t.texture.linearize_xr(); });
    }

    uint32_t alpha(unsigned slot) const
    {
        const auto* value = texture(slot);
        return value && !texture_has_alpha(value->format());
    }

    uint32_t sampler_state(unsigned slot) const
    {
        const auto* value = sampler(slot);
        return value ? sampler_word(*value) : 0;
    }

private:
    // One more than the place in the list, so zero is an unbound slot. No slot is bound twice, so every place fits.
    static_assert(texture_slots < UINT8_MAX && sampler_slots < UINT8_MAX);
    std::array<uint8_t, texture_slots> texture_at_{};
    std::array<uint8_t, sampler_slots> sampler_at_{};
};

// One launch, or one inline copy, in the order they run.
struct DispatchWork {
    Pipeline pipeline;
    std::span<const Binding> bindings;
    Size groups;
    const ResourceBindings* resources = nullptr;
    const Buffer* indirect = nullptr;
    size_t indirect_offset = 0;
    std::optional<DispatchRegion> region;
    bool barrier_before = false;
    const Engine::Batch::Blit* blit = nullptr; // Set for a copy, which has nothing else.
};

// A dispatch as its encoder left it, from a batch or from a call for one dispatch.
struct DispatchView {
    const Pipeline& pipeline;
    std::span<const Binding> bindings;
    Size groups;
    DispatchResources resources;
    const Buffer* indirect = nullptr;
    size_t indirect_offset = 0;
    bool threads = false;
    bool barrier_before = false;
};

inline DispatchView view(const Engine::Batch::Dispatch& d)
{
    return {d.pipeline, d.bindings, d.groups, {d.threadgroup, d.textures, d.samplers, d.imageblock, d.arguments.get(),
                                         d.render_area},
            d.indirect ? &*d.indirect : nullptr, d.indirect_offset, d.threads, d.barrier_before};
}

// Everything one submission runs, before it is packets.
struct PreparedBatch {
    std::vector<ResourceBindings> resources; // One per dispatch. The work points at them, so they never move.
    std::vector<DispatchWork> work;

    void start(size_t dispatches, size_t copies)
    {
        work.clear();
        resources.clear();
        resources.reserve(dispatches);
        work.reserve(dispatches + copies);
    }
};

// A borrowed GPU view may omit the host mapping. Always compare IOVAs,
// and also compare logical host ranges across distinct no-copy imports.
struct AccessView {
    GpuRange gpu;
    GpuRange host;
    bool write;
    // True once StorageIntervals proved this dispatch touches only the
    // [begin, end) subrange of the bound view. False means the hazard
    // comparison fell back to the whole-view bound range.
    bool narrowed = false;

    bool aliases(const AccessView& other) const
    {
        const auto overlaps = [](GpuRange a, GpuRange b) {
            return a.address < b.address + b.bytes && b.address < a.address + a.bytes;
        };
        return overlaps(gpu, other.gpu) ||
               (host.bytes && other.host.bytes && overlaps(host, other.host));
    }
};

struct MemoryAccess {
    // Descriptor overlap governs ISAM and UCHE remaps even when only a
    // subrange participates in this dispatch's ordering hazards.
    AccessView uche_mapping;
    GpuRange hazard_gpu = uche_mapping.gpu;
    unsigned slot = PIANO_DIRECT_BINDINGS;
    // Set by the interval-narrowing pass when hazard_gpu became a proven
    // subrange of uche_mapping.gpu rather than the whole bound view.
    bool narrowed = false;

    AccessView hazard() const
    {
        auto host = uche_mapping.host;
        if (host.bytes)
            host = {host.address + (hazard_gpu.address - uche_mapping.gpu.address), hazard_gpu.bytes};
        return {hazard_gpu, host, uche_mapping.write, narrowed};
    }
};

// Merged ranges in address order. The vector keeps its memory from one epoch and batch to the next.
class AddressRanges {
public:
    bool overlaps(GpuRange range) const
    {
        const auto after = std::ranges::lower_bound(ranges_, range.address + range.bytes, {}, &Range::start);
        return after != ranges_.begin() && std::prev(after)->end > range.address;
    }

    void insert(GpuRange range)
    {
        Range merged{range.address, range.address + range.bytes};
        auto first = std::ranges::lower_bound(ranges_, merged.start, {}, &Range::start);
        if (first != ranges_.begin() && std::prev(first)->end >= merged.start)
            --first;
        auto last = first;
        for (; last != ranges_.end() && last->start <= merged.end; ++last) {
            merged.start = std::min(merged.start, last->start);
            merged.end = std::max(merged.end, last->end);
        }
        if (first == last) {
            ranges_.insert(first, merged);
        } else {
            *first = merged;
            ranges_.erase(first + 1, last);
        }
    }

    void clear() { ranges_.clear(); }

private:
    struct Range {
        uint64_t start, end;
    };
    std::vector<Range> ranges_;
};

class BatchHazards {
    struct Domain {
        AddressRanges read, written;

        bool conflicts(GpuRange range, bool write) const
        {
            return written.overlaps(range) || (write && read.overlaps(range));
        }

        void insert(GpuRange range, bool write)
        {
            (write ? written : read).insert(range);
        }

        void clear()
        {
            read.clear();
            written.clear();
        }
    };

    // Most epochs end at the very next dispatch. Compare a bounded
    // prefix directly, then index the overflow for long independent runs.
    std::array<AccessView, 16> local_;
    size_t used_ = 0;
    Domain gpu_, host_;
    // AND-fold of every overflow-domain insert's narrowed flag since the
    // last epoch reset. A domain conflict may only claim a narrow verdict
    // when no inserted range fell back to the bound view.
    bool domain_narrow_ = true;
    bool image_write_ = false;
    // A CCHE invalidate ends the ordering epoch but leaves UCHE lines
    // resident. Keep no-copy mappings until a full invalidate, so a later
    // reference through a different IOVA cannot miss an older alias.
    std::vector<AccessView> imports_;

    bool changes_mapping(std::span<const MemoryAccess> accesses) const
    {
        for (const auto& binding : accesses) {
            const auto& access = binding.uche_mapping;
            if (!access.host.bytes)
                continue;
            for (const auto& prior : imports_)
                if ((prior.write || access.write) && prior.aliases(access) &&
                    prior.gpu.address - prior.host.address != access.gpu.address - access.host.address)
                    return true;
        }
        return false;
    }

public:
    // Nothing before this point can conflict: a new batch, or the full barrier after a copy.
    void reset()
    {
        used_ = 0;
        gpu_.clear();
        host_.clear();
        domain_narrow_ = true;
        image_write_ = false;
        imports_.clear();
    }

    void record(std::span<const MemoryAccess> accesses, bool forced, bool image_write,
                DispatchFraming& framing, unsigned& hz, unsigned& narrow)
    {
        if (framing.turnip && changes_mapping(accesses)) {
            framing.turnip = false;
            forced = true;
        }
        // Test the complete prior epoch before inserting any bindings of
        // this launch. Only a cache dependency ends the epoch. A state-only
        // idle wait does not publish the earlier writers. The first firing
        // pair also tags the verdict: hz 1 RAW, 2 WAR, 3 WAW; narrow 1 when
        // both sides were interval-proven, 0 on the bound-range fallback.
        bool fired = false;
        unsigned hz_fired = 0;
        bool pair_narrow = true;
        bool all_narrowed = true;
        for (const auto& binding : accesses) {
            const auto access = binding.hazard();
            all_narrowed &= access.narrowed;
            if (fired)
                continue;
            for (const auto& prior : std::span(local_).first(used_))
                if ((prior.write || access.write) && prior.aliases(access)) {
                    fired = true;
                    hz_fired = prior.write ? (access.write ? 3u : 1u) : 2u;
                    pair_narrow = access.narrowed && prior.narrowed;
                    break;
                }
            if (!fired && used_ == local_.size() &&
                (gpu_.conflicts(access.gpu, access.write) ||
                 (access.host.bytes && host_.conflicts(access.host, access.write)))) {
                fired = true;
                const bool written_hit = gpu_.written.overlaps(access.gpu) ||
                    (access.host.bytes && host_.written.overlaps(access.host));
                hz_fired = written_hit ? (access.write ? 3u : 1u) : 2u;
                pair_narrow = access.narrowed && domain_narrow_;
            }
        }
        const bool dependency = forced || fired;
        hz = fired ? hz_fired : 0u;
        narrow = fired ? (pair_narrow ? 1u : 0u) : (all_narrowed ? 1u : 0u);
        framing.dependency = dependency;
        if (dependency) {
            framing.image_write = std::exchange(image_write_, false);
            if (!framing.turnip)
                imports_.clear();
            if (used_ == local_.size()) {
                gpu_.clear();
                host_.clear();
            }
            used_ = 0;
            domain_narrow_ = true;
        }
        image_write_ |= image_write;
        for (const auto& binding : accesses) {
            const auto& mapping = binding.uche_mapping;
            if (turnip_barriers() && mapping.host.bytes) {
                const bool tracked = std::ranges::any_of(imports_, [&](const AccessView& prior) {
                    return (prior.write || !mapping.write) &&
                           prior.gpu.address - prior.host.address == mapping.gpu.address - mapping.host.address &&
                           prior.gpu.contains(mapping.gpu.address, mapping.gpu.bytes);
                });
                if (!tracked)
                    imports_.push_back(mapping);
            }
            const auto access = binding.hazard();
            if (used_ < local_.size()) {
                local_[used_++] = access;
                continue;
            }
            gpu_.insert(access.gpu, access.write);
            if (access.host.bytes)
                host_.insert(access.host, access.write);
            domain_narrow_ &= access.narrowed;
        }
    }
};

struct Completion {
    std::weak_ptr<Arena> owner;
    uint64_t kernel_fence = 0;
    uint32_t tag = 0;
    FenceStatus status = FenceStatus::pending;
};

// The ring slot's own memory for one item of its batch, and what the item ran.
struct DispatchStorage {
    bool partitioned = false;
    bool indirect = false;
    Size groups{};
    std::shared_ptr<Slice> parameters;
    std::shared_ptr<Slice> descriptors; // The heap, then its view-class row.
    std::shared_ptr<Slice> blit_ib;
    std::shared_ptr<Program> pipeline; // None for an inline copy, whose packets are in blit_ib.

    // The part of these two that the last item used. The rest of a longer slice is left over from an earlier batch.
    static GpuRange reserve(Arena& arena, std::shared_ptr<Slice>& slice, size_t bytes, bool single_ib = false)
    {
        if (!slice || slice->bytes < bytes)
            slice = arena.allocate(bytes, false, single_ib);
        return {slice->range().address, bytes};
    }

    // Keep no more than the parameter block that every dispatch of the ring keeps anyway.
    void trim(bool first)
    {
        pipeline.reset();
        if (!first && descriptors && descriptors->bytes > parameter_bytes)
            descriptors.reset();
        if (blit_ib && blit_ib->bytes > parameter_bytes)
            blit_ib.reset();
    }
};

using ScratchBuffers = std::array<std::shared_ptr<Slice>, 2>;

struct Submission {
    std::shared_ptr<Slice> command;
    std::shared_ptr<Slice> batch_command;
    std::shared_ptr<Slice> writeback;
    std::shared_ptr<Slice> timestamps;
    std::shared_ptr<timing::SubmitTiming> timing;
    // Only the active prefix is part of the submission. Keep the ordinary
    // parameter blocks in this ring slot, never shared with another fence.
    // Oversize batches still run, but do not pin their peak GPU storage.
    static constexpr size_t cached_dispatches = encoder_dispatch_limit;
    static constexpr size_t cached_command_bytes = 256 * 1024;
    std::vector<DispatchStorage> dispatches{1};
    size_t active = 0;
    // Everything the batch reads or writes, each slice once however many dispatches bind it.
    struct Held {
        std::shared_ptr<Slice> slice;
        bool written; // May be: a texture counts as written whatever its shader does with it.
        bool stored;  // The shader has a store for it.
    };
    std::vector<Held> held;
    uint64_t serial = 0;
    struct Import {
        const HostImport* host; // Several borrowed slices can share one mapping.
        bool written;
    };
    std::vector<Import> imports;
    std::vector<std::shared_ptr<const void>> borrowed_owners;
    std::shared_ptr<Completion> fence;
    SubmitQueues::Lease queue; // The Metal queue the job was issued for.

    void hold(const std::shared_ptr<Slice>& slice, bool written) { hold(slice, written, written); }
    void hold(const std::shared_ptr<Slice>& slice, bool written, bool stored)
    {
        if (slice->held_by == serial) {
            held[slice->held_at].written |= written;
            held[slice->held_at].stored |= stored;
            return;
        }
        held.push_back({slice, written, stored});
        slice->held_by = serial;
        slice->held_at = held.size() - 1;
    }

    template <typename Visit>
    void visit_dispatches(Visit visit) const
    {
        for (const auto& dispatch : std::span(dispatches).first(active))
            visit(dispatch);
    }

    void clear(size_t keep = cached_dispatches)
    {
        held.clear();
        imports.clear();
        borrowed_owners.clear();
        queue.reset();
        // Only reached after verified retirement or unsubmitted work.
        // Drop every client reference, even when validation stopped early.
        // As for the first launch, prepare_dispatch rewrites every table
        // consumed by the shader and PM4 invalidates recycled IBO roots.
        if (dispatches.size() > keep)
            dispatches.resize(keep);
        for (size_t i = 0; i < std::min(active, dispatches.size()); ++i)
            dispatches[i].trim(!i);
        active = 0;
        timing.reset();
        if (batch_command && batch_command->bytes > cached_command_bytes)
            batch_command.reset();
        fence.reset();
    }
};

// A coherent, unstaged import needs only a full outer-shareable barrier.
// One such barrier orders every direct mapping at the same publication or
// verified retirement point. Per-mapping copies and flushes must still run.
struct ImportSync {
    size_t bytes = 0;
    unsigned requests = 0, operations = 0;
    bool ordered = false;

    void apply(const HostImport& host, bool acquire, uint64_t& elapsed)
    {
        bytes += host.bytes;
        ++requests;
        if (host.coherent && !host.staging && std::exchange(ordered, true))
            return;
        const auto start = diagnostic_clock();
        host.sync(acquire);
        elapsed += diagnostic_clock() - start;
        ++operations;
    }
};

struct AbandonedOwners {
    std::array<std::vector<std::shared_ptr<const void>>, max_compute_depth> submissions;
    AbandonedOwners* next = nullptr;
};

// Slots of batches that another queue submits (Engine::encode). Each comes back when that queue's job has retired, on any
// thread and after the engine itself if need be: it needs the arena, never the EngineState.
struct LentSlots : std::enable_shared_from_this<LentSlots> {
    static constexpr size_t kept_slots = 96, kept_dispatches = 4, kept_command_bytes = 16 * 1024;
    explicit LentSlots(std::shared_ptr<Arena> arena) : arena(std::move(arena)) {}

    std::unique_ptr<Submission> take()
    {
        {
            std::lock_guard lock(mutex);
            if (!idle.empty()) {
                auto slot = std::move(idle.back());
                idle.pop_back();
                return slot;
            }
        }
        auto slot = std::make_unique<Submission>();
        slot->writeback = arena->allocate(sizeof(uint32_t));
        slot->timestamps = arena->allocate(sizeof(timing::SubmitTiming::Ticks));
        return slot;
    }
    void give(std::unique_ptr<Submission> slot)
    {
        slot->clear(kept_dispatches);
        if (slot->command && slot->command->bytes > kept_command_bytes)
            slot->command.reset();
        std::lock_guard lock(mutex);
        if (idle.size() < kept_slots)
            idle.push_back(std::move(slot));
    }

    const std::shared_ptr<Arena> arena;
    std::mutex mutex;
    std::vector<std::unique_ptr<Submission>> idle;
};

// Publish without allocating or running a Metal owner's destructor on the
// failure path. No fence observation can free these owners after teardown.
static std::atomic<AbandonedOwners*> abandoned_owners;

static void upload_program(Arena& arena, const std::shared_ptr<Program>& program, const void* binary)
{
    program->shader.binary = nullptr;
    const auto& shader = program->shader;
    size_t bytes = shader.binary_bytes;
    if (shader.constant_ubo >= 0) {
        if (shader.constant_data_offset > bytes ||
            shader.constant_data_bytes > bytes - shader.constant_data_offset)
            throw std::runtime_error("ir3 constant data exceeds the shader binary");
        bytes = (bytes + 15) & ~size_t(15);
    }
    program->code = arena.allocate(bytes);
    std::memcpy(program->code->data(), binary, shader.binary_bytes);
}

// Only the opt-in submission path visits the validated packet stream or
// hashes shader binaries. The engine mutex serializes preparation and dump.
struct GpuProfile {
    static constexpr size_t capacity = 24u << 20;
    explicit GpuProfile(Arena& arena)
        : samples(arena.allocate(std::min({capacity, arena.max_bo_bytes(),
                                           size_t(arena.device.va_size / 4)}), true)) {}

    std::shared_ptr<Slice> samples;
    struct ProfileBatch {
        timing::Batch timing;
        bool discarded = false;
    };
    std::vector<ProfileBatch> batches;
    std::vector<uint32_t> encoded;
    std::map<std::weak_ptr<Slice>, timing::Shader, std::owner_less<>> shaders;
    size_t used = 0;
    bool capped = false;

    timing::Shader describe(const std::shared_ptr<Program>& program)
    {
        if (auto it = shaders.find(program->code); it != shaders.end())
            return it->second;
        const auto& s = program->shader;
        const timing::Shader key{program->variant_key, s.instruction_units, s.full_regs, s.shared_bytes};
        shaders.emplace(program->code, key);
        return key;
    }

    bool encode(const Submission& slot, uint64_t submitted, const Slice& preamble,
                std::span<const uint32_t> words, size_t reserved_words, std::span<size_t> boundaries)
    {
        if (capped)
            return false;
        // Busy retries reuse the same request. A terminal Busy never
        // reached the GPU. Reclaim that last provisional record only.
        if (batches.size() > submitted) {
            used -= batches.back().timing.points.size() * sizeof(uint64_t);
            batches.pop_back();
        }
        timing::Batch batch;
        slot.visit_dispatches([&](const DispatchStorage& dispatch) {
            const auto& p = dispatch.pipeline;
            if (!p)
                return;
            if (dispatch.partitioned) {
                if (dispatch.groups[p->shader.partition_axis - 1] > 1)
                    batch.shaders.push_back(describe(p->prefix));
                batch.shaders.push_back(describe(p->last));
            } else {
                batch.shaders.push_back(describe(p));
            }
        });
        auto& arena = *samples->arena;
        const auto max_words = std::min<size_t>(0xfffff, (arena.max_bo_bytes()) / 4);
        if (!timing::instrument(timing::mode(), {samples->range().address + used, samples->bytes - used},
                                words, {reinterpret_cast<const uint32_t*>(preamble.data()), preamble.bytes / 4},
                                max_words - reserved_words, encoded, batch, boundaries)) {
            // Keep a contiguous prefix. Never report skipped work as idle.
            capped = true;
            return false;
        }
        batches.push_back({std::move(batch)});
        used += batches.back().timing.points.size() * sizeof(uint64_t);
        return true;
    }

    void report(uint64_t completed) const noexcept
    {
        try {
            timing::Summary summary;
            size_t offset = 0;
            for (size_t i = 0; i < std::min<uint64_t>(completed, batches.size()); ++i) {
                const auto& batch = batches[i];
                const auto count = batch.timing.points.size();
                if (!batch.discarded)
                    summary.add(batch.timing, {reinterpret_cast<const uint64_t*>(samples->data()) + offset, count});
                offset += count;
            }
            summary.print(stderr, timing::mode(), completed, 30);
            if (const char* path = std::getenv("PIANO_DIRECT_GPU_TIMING_OUT"); path && *path) {
                if (FILE* file = std::fopen(path, "w")) {
                    summary.print(file, timing::mode(), completed, SIZE_MAX);
                    if (std::fclose(file))
                        std::perror("direct-gpu-timing write");
                } else {
                    std::perror("direct-gpu-timing open");
                }
            }
        } catch (const std::exception& error) {
            std::fprintf(stderr, "direct-gpu-timing report failed: %s\n", error.what());
        }
    }
};

struct EngineState {
    EngineState(std::shared_ptr<Transport> io, Backend backend, std::optional<IovaWindow> window = {})
        : submit_queues(SubmitQueues::of(io)), arena(std::make_shared<Arena>(std::move(io), window)), backend(backend),
          slots(window ? std::max(queue_depth, compute_window_depth()) : queue_depth)
    {
        piano_target_device(arena->device.chip_id, arena->device.uche_trap_base);
        const auto words = build_preamble();
        synthetic_timing = arena->io().synthetic_clock();
        if (!validate_preamble(words))
            throw std::logic_error("invalid A830 compute preamble");
        preamble = arena->allocate(words.size() * sizeof(uint32_t), false, true);
        std::memcpy(preamble->data(), words.data(), preamble->bytes);
        command_words.reserve(command_bytes / 4);
        if (timing::mode())
            profile = std::make_unique<GpuProfile>(*arena);

        for (auto& slot : slots) {
            slot.command = arena->allocate(command_bytes, false, true);
            slot.dispatches.front().parameters = arena->allocate(parameter_bytes);
            slot.writeback = arena->allocate(sizeof(uint32_t));
            slot.timestamps = arena->allocate(max_compute_depth * sizeof(timing::SubmitTiming::Ticks));
        }
    }

    ~EngineState()
    {
        // A normal teardown drains all issued work. An ambiguous submit can
        // also leave a populated slot without incrementing pending.
        try {
            if (pending && !failed)
                retire(pending, queue_timeout);
        } catch (...) {
            failed = true;
        }
        report_gpu_timing();
        delete spare_batch.load();
        if (pending || failed) {
            arena->abandon();
            if (abandonment) {
                for (size_t i = 0; i < slots.size(); ++i)
                    abandonment->submissions[i].swap(slots[i].borrowed_owners);
                if (std::ranges::any_of(abandonment->submissions,
                                        [](const auto& owners) { return !owners.empty(); })) {
                    auto* node = abandonment.release();
                    node->next = abandoned_owners.load();
                    while (!abandoned_owners.compare_exchange_weak(node->next, node)) {}
                }
            }
        }
    }

    void report_gpu_timing() const
    {
        // Pending and discarded batches have no verified GPU samples.
        if (profile)
            profile->report(compute.queue.submitted - pending);
    }

    DirectShaderCache shaders{DirectShaderCache::user_options()};
    // Serialize lookup through publication for equal keys. No compile holds
    // the cache's LRU mutex or nests another stripe (including fallback).
    std::array<std::mutex, 64> flights;
    std::atomic<uint64_t> hits{0}, misses{0};

    std::shared_ptr<const DirectCachedShader> lookup(const DirectShaderKey& key)
    {
        auto hit = shaders.load(key);
        (hit ? hits : misses).fetch_add(1, std::memory_order_relaxed);
        return hit;
    }

    bool compile_native(const std::shared_ptr<Program>& program, std::span<const uint32_t> words,
                        const char* entry, const char* metal_entry, const piano_direct_air_abi* abi,
                        uint32_t mask, const char** error, piano_grid_part part = PIANO_GRID_WHOLE)
    {
        // A replaced MPS GEMM is a different program under the same translated
        // SPIR-V, so the Metal entry name joins only that key (and keeps its
        // grid partition).
        const std::string tagged = std::string(part == PIANO_GRID_PREFIX ? "ir3:prefix:" :
                                               part == PIANO_GRID_LAST ? "ir3:last:" : "ir3:") +
                                   PIANO_DIRECT_BUILD_TAG +
                                   (metal_entry && piano_direct_mps_gemm_enabled() &&
                                            piano_direct_mps_gemm_entry(metal_entry)
                                        ? std::string("/gemm/") + metal_entry
                                        : std::string());
        DirectShaderKeyInput input{
            .kind = abi ? DirectSourceKind::physical_air : DirectSourceKind::logical_spirv,
            .chip_id = arena->device.chip_id, .uche_trap = arena->device.uche_trap_base,
            .build_tag = tagged,
            .source = std::as_bytes(words), .entry = entry,
            .local_size = program->metal_local.value_or(Size{}), .allowed_isam = mask,
            .pack_tile_payload = abi && piano_direct_pack_tile_payload_enabled(),
            .fold_tile_exports = abi && piano_direct_fold_tile_exports_enabled()};
        if (abi)
            set_air_abi(input, *abi);
        const auto key = make_direct_shader_key(input);
        if (!key)
            throw std::invalid_argument("duplicate shader specialization ID");
        std::unique_lock lock(flights[key->bytes[0] % flights.size()]);
        const bool dump_isa = dump_isa_enabled();
        const auto record_key = [&] {
            if (profile || rd_dump_enabled())
                program->variant_key = piano_direct_variant_hash(
                    input.chip_id, words.data(), words.size(), entry, metal_entry, abi, mask, part,
                    program->shader.local);
        };
        if (!dump_isa) {
            if (auto hit = lookup(*key)) {
                lock.unlock();
                program->shader = hit->meta();
                upload_program(*arena, program, hit->binary().data());
                record_key();
                return true;
            }
        }
        struct ScopedCompileLabel {
            const char* previous;
            explicit ScopedCompileLabel(const char* label)
                : previous(piano_direct_set_compile_label(label)) {}
            ~ScopedCompileLabel() { piano_direct_set_compile_label(previous); }
        };
        std::optional<ScopedCompileLabel> label_guard;
        if (dump_isa && !program->trace_name.empty())
            label_guard.emplace(program->trace_name.c_str());
        if (piano_direct_compile_grid_partition_entry(input.chip_id, input.uche_trap, words.data(),
                words.size(), entry, metal_entry, abi, mask, part, &program->shader, error))
            return false;
        label_guard.reset();
        std::unique_ptr<void, decltype(&std::free)> binary(program->shader.binary, std::free);
        shaders.store(*key, program->shader);
        lock.unlock();
        upload_program(*arena, program, binary.get());
        record_key();
        return true;
    }

    // Retain the whole-grid program for indirect launches and whenever
    // either specialization fails to fit. Both slabs use the same logical
    // argument tables, driver parameters and conservative hazard footprint.
    void compile_partitions(Program& program, std::span<const uint32_t> words,
                            const char* entry, const char* metal_entry,
                            const piano_direct_air_abi* abi, uint32_t mask)
    {
        const auto& full = program.shader;
        // Fitting each slab in L1I need not pay for a second dispatch.
        // Gate before either cache lookup, including on the global fallback.
        if (!grid_partition_enabled() || !full.partition_axis ||
            full.instruction_units <= full.instruction_cache_units ||
            full.private_item_units || full.uses_ray_intersection || full.blas_slots || full.tlas_slots)
            return;
        auto build = [&](piano_grid_part part) -> std::shared_ptr<Program> {
            auto variant = std::make_shared<Program>();
            if (dump_isa_enabled())
                variant->trace_name = program.trace_name;
            variant->metal_local = program.metal_local;
            const char* error = nullptr;
            if (!compile_native(variant, words, entry, metal_entry, abi, mask, &error, part))
                return {};
            const auto& v = variant->shader;
            if (!can_pipeline(v, false) || v.partition_axis != full.partition_axis ||
                v.bindings != full.bindings || v.writes != full.writes ||
                v.isam_bindings != full.isam_bindings || v.subgroup_size != full.subgroup_size ||
                v.uses_root_table != full.uses_root_table || v.storage_dwords != full.storage_dwords ||
                v.air_data_dwords != full.air_data_dwords || v.uses_air_blob != full.uses_air_blob ||
                !std::ranges::equal(v.local, full.local))
                return {};
            return variant;
        };
        auto prefix = build(PIANO_GRID_PREFIX);
        if (prefix) {
            if (auto last = build(PIANO_GRID_LAST)) {
                program.prefix = std::move(prefix);
                program.last = std::move(last);
            }
        }
    }

    std::shared_ptr<Program> partial_storage(Program& program, uint32_t mask)
    {
        // The global variant is always available. Bound both compilation
        // and residency even if an application rotates alias combinations.
        const auto source = program.air ? program.air : program.specialized_source.lock();
        if (!mask || !source)
            return program.global_storage;
        std::lock_guard lock(program.storage_mutex);
        auto& variants = program.storage_variants;
        if (const auto it = variants.find(mask); it != variants.end())
            return it->second;
        if (variants.size() >= 4)
            return program.global_storage;
        const char* error = nullptr;
        auto variant = compile_variant(program, *source, mask, 0, &error);
        if (!variant)
            variant = program.global_storage;
        return variants.emplace(mask, std::move(variant)).first->second;
    }

    // `program` with the views of `isam` alone, for buffers bound at the slots of `offsets` past a word's first byte.
    std::shared_ptr<Program> compile_variant(const Program& program, const AirSource& source, uint32_t isam,
                                             uint32_t offsets, const char** error)
    {
        auto abi = source.abi;
        abi.bind_offsets = offsets;
        if (!program.air) {
            abi.specs = program.specialized_specs.data();
            if (program.textures)
                abi.descriptors = program.textures->descriptors.data();
        }
        auto variant = std::make_shared<Program>();
        variant->trace_name = program.trace_name;
        variant->blob = program.blob;
        variant->textures = program.textures;
        variant->metal_local = program.metal_local;
        if (!compile_native(variant, source.spirv, source.entry.c_str(), source.metal_entry.c_str(), &abi, isam, error))
            return {};
        return variant;
    }

    // Few kernels ever see such a buffer, and those the same slots each time: past four sets, one variant serves them all.
    std::shared_ptr<Program> offset_program(Program& program, uint32_t offsets)
    {
        const auto source = program.air ? program.air : program.specialized_source.lock();
        if (!source)
            throw std::invalid_argument("a shader without its AIR source cannot take a buffer at an unaligned address");
        std::lock_guard lock(program.storage_mutex);
        auto& variants = program.offset_variants;
        if (variants.size() >= 4 && !variants.contains(offsets))
            offsets = program.shader.bindings;
        if (const auto it = variants.find(offsets); it != variants.end())
            return it->second;
        const char* error = nullptr;
        auto variant = compile_variant(program, *source, 0, offsets, &error);
        if (!variant)
            throw std::runtime_error(error);
        return variants.emplace(offsets, std::move(variant)).first->second;
    }

    void prepare_dispatch(const DispatchWork& work, Submission& slot, DispatchStorage& storage, uint32_t tag,
                          DispatchFraming framing, BatchHazards* hazards, ComputeState& state,
                          HandleTables<std::shared_ptr<Slice>>& handle_tables, std::vector<uint32_t>& words,
                          bool validating = false)
    {
        const auto& [pipeline, bindings, groups, resource_view, indirect, indirect_offset, region, barrier_before, blit] = work;
        const auto& resources = *resource_view;
        if (!pipeline || pipeline.program_->code->arena != arena)
            throw std::invalid_argument("pipeline belongs to a different PianoA830 connection");
        auto& program = *pipeline.program_;
        GpuRange indirect_range{};
        if (indirect) {
            if (!*indirect || indirect->slice_->arena != arena || indirect_offset % 4 ||
                indirect_offset > indirect->slice_->bytes ||
                sizeof(Size) > indirect->slice_->bytes - indirect_offset)
                throw std::invalid_argument("invalid GPU indirect-dispatch buffer");
            indirect_range = {indirect->gpu_address() + indirect_offset, sizeof(Size)};
        }

        accesses.clear();
        auto memory_access = [](const Slice& slice, GpuRange range, bool write) {
            const auto* slab = slice.backing;
            GpuRange host{};
            if (slab->imported)
                host = {slab->cpu + (range.address - slab->range.address), range.bytes};
            return AccessView{range, host, write};
        };
        auto record_access = [&](const Slice& slice, GpuRange range, bool write) {
            if (hazards || (program.shader.isam_bindings && write))
                accesses.push_back({memory_access(slice, range, write)});
        };
        if (indirect) {
            record_access(*indirect->slice_, indirect_range, false);
            slot.hold(indirect->slice_, false);
        }

        std::array<GpuRange, PIANO_DIRECT_BINDINGS> args{};
        std::array<Slice*, PIANO_DIRECT_BINDINGS> buffers{}; // The submission holds them.
        // What a binding's address is past the word its range starts at: Metal takes any offset, and MPS binds 16-bit
        // elements at odd indices. The shader adds it (offset_program).
        std::array<uint8_t, PIANO_DIRECT_BINDINGS> bind_offsets{};
        uint32_t offset_mask = 0;
        uint32_t inline_mask = 0;
        uint32_t bound = 0;
        for (const auto& bind : bindings) {
            if (bind.index >= args.size() || (bound & (1u << bind.index)))
                throw std::invalid_argument("duplicate or out-of-range buffer binding");
            const uint32_t bit = 1u << bind.index;
            bound |= bit;
            const bool blas = program.shader.blas_slots & bit;
            const bool tlas = program.shader.tlas_slots & bit;
            if (const auto& as = bind.acceleration_structure) {
                if (!((blas && !as->top_level_) || (tlas && as->top_level_))) {
                    if (!(program.shader.bindings & bit))
                        continue;
                    throw std::invalid_argument("acceleration structure level does not match the shader slot");
                }
                if (as->storage_.slice_->arena != arena)
                    throw std::invalid_argument("acceleration structure belongs to a different PianoA830 connection");
                args[bind.index] = {as->gpu_resource_id(), as->length_};
                buffers[bind.index] = as->storage_.slice_.get();
                slot.hold(as->storage_.slice_, program.shader.writes & bit);
                // A GPU-built TLAS may point outside its own allocation. Retain
                // the child heap in the submitted IB just like a bound texture.
                if (const auto& children = as->blas_heap_.slice_) {
                    if (children->arena != arena)
                        throw std::invalid_argument("foreign Direct BLAS heap");
                    slot.hold(children, true);
                    record_access(*children, children->range(), false);
                }
            } else {
                if (blas || tlas)
                    throw std::invalid_argument("a shader acceleration structure binding is missing");
                const auto& slice = bind.buffer ? bind.buffer.slice_ : bind.inline_bytes.slice_;
                if (!slice || slice->arena != arena)
                    throw std::invalid_argument("a GPU buffer binding belongs to a different PianoA830 connection");
                uint64_t address = slice->range().address + bind.offset;
                uint64_t length = bind.length;
                auto past_word = uint8_t(address % 4);
                const bool translated = program.air || !program.specialized_source.expired();
                if (!bind.length || bind.offset > slice->bytes || bind.length > slice->bytes - bind.offset ||
                    (past_word && !translated && !slice->backing->imported))
                    throw std::invalid_argument("invalid GPU buffer binding: index " + std::to_string(bind.index) +
                        " kind " + (bind.buffer ? "buffer" : "bytes") + " offset " + std::to_string(bind.offset) +
                        " length " + std::to_string(bind.length) + " size " + std::to_string(slice->bytes));
                if (program.shader.bindings & bit) {
                    if (slice->backing->read_only && (program.shader.writes & bit))
                        throw std::invalid_argument("shader writes to a read-only import");
                    if (!bind.buffer) {
                        inline_mask |= bit;
                        if (program.shader.writes & bit)
                            slice->inline_written = true;
                    }
                    if (past_word && translated) {
                        address -= past_word;
                        length += past_word;
                        bind_offsets[bind.index] = past_word;
                        offset_mask |= bit;
                    }
                    args[bind.index] = {address, length};
                    buffers[bind.index] = slice.get();
                    slot.hold(slice, program.shader.writes & bit);
                }
            }
            if (buffers[bind.index]) {
                record_access(*buffers[bind.index], args[bind.index], program.shader.writes & bit);
                if (hazards)
                    accesses.back().slot = bind.index;
            }
        }
        // An Apple GPU reads zeros from an unbound slot and drops what is written there, and the command
        // buffer completes (measured on an M5 Pro). The slot gets the smallest valid view (one vec4, or the
        // isam prefix, since a dispatch binding cannot be empty) of zeros, one of its own where the shader
        // writes, so that no other slot reads that. An access past it is out of bounds like any other.
        if ((program.shader.blas_slots | program.shader.tlas_slots) & ~bound)
            throw std::invalid_argument("a shader acceleration structure binding is missing");
        if (const uint32_t missing = program.shader.bindings & ~bound) {
            if ((missing & ~program.shader.unused_bindings) && !validating)
                driver_stats::note_zero_read(driver_stats::ZeroRead::kernel_buffer);
            constexpr size_t shared = 4096;
            const auto view = [&](unsigned i) { return std::max<uint64_t>(16, 4 * program.shader.isam_prefix_words[i]); };
            const auto room = [&](unsigned i) { return (view(i) + 63) & ~uint64_t(63); };
            size_t bytes = shared;
            for (unsigned i = 0; i < args.size(); ++i)
                if (missing & program.shader.writes & (1u << i))
                    bytes += room(i);
            auto zero = arena->allocate(bytes);
            std::memset(zero->data(), 0, bytes);
            slot.hold(zero, program.shader.writes & missing);
            size_t own = shared;
            for (unsigned i = 0; i < args.size(); ++i) {
                if (missing & (1u << i)) {
                    const bool written = program.shader.writes & (1u << i);
                    args[i] = {zero->range().address + (written ? own : 0), view(i)};
                    if (written)
                        own += room(i);
                    buffers[i] = zero.get();
                }
            }
        }

        bool image_write = false;
        // Metal reads zeros from an unbound texture. Element zero of a heap, an unbound direct slot
        // and an incompatible heap entry all get a zero 1x1 image of the slot's sample class; a
        // storage write lands in that per-dispatch scratch image.
        auto neutral_image = [&](uint32_t sample_type, bool storage) {
            const auto format = sample_type == PIANO_DIRECT_TEX_UINT ? PixelFormat::r32_uint :
                sample_type == PIANO_DIRECT_TEX_SINT ? PixelFormat::r32_sint : PixelFormat::rgba8_unorm;
            const auto layout = image_layout(arena->device.chip_id, format, 1, 1, 0, arena->max_bo_bytes());
            auto zero = arena->allocate(layout->layout.size);
            std::memset(zero->data(), 0, layout->layout.size);
            const auto descriptor = image_descriptor(*layout, zero->range().address, storage);
            slot.hold(zero, true);
            return descriptor;
        };
        AirData air_data{};
        const ArgumentResources empty{};
        const auto& indirectArgs = resources.bound.arguments ? *resources.bound.arguments : empty;
        resident.clear();
        records.clear();
        if (program.shader.uses_root_table) {
            for (const auto& [guest, buffer] : indirectArgs.records) {
                if (!buffer || buffer.slice_->arena != arena)
                    throw std::invalid_argument("foreign indirect command records");
                slot.hold(buffer.slice_, true);
                records.push_back({guest, buffer.slice_->range()});
                record_access(*buffer.slice_, records.back().range, true);
            }
            for (const auto& buffer : indirectArgs.buffers) {
                if (!buffer || buffer.slice_->arena != arena)
                    throw std::invalid_argument("foreign indirect argument buffer");
                slot.hold(buffer.slice_, true, !buffer.slice_->backing->read_only);
                resident.push_back(buffer.slice_->range());
                record_access(*buffer.slice_, resident.back(), !buffer.slice_->backing->read_only);
            }
        }
        if (program.textures && program.textures->lookups) {
            // Element zero in every class is neutral. The AIR lookup reads the row of the ID's
            // slot (HandleTable.hpp) and obtains the row count from the SSBO size.
            const auto max_bytes = std::min<uint64_t>(UINT32_MAX, arena->max_bo_bytes());
            auto bind = [&](unsigned kind, const std::shared_ptr<Slice>& table, size_t size) {
                const auto address = table->range().address;
                const auto offset = PIANO_DIRECT_LOOKUP_DWORD + 4 * kind;
                air_data[offset] = uint32_t(address);
                air_data[offset + 1] = uint32_t(address >> 32);
                air_data[offset + 2] = uint32_t(size);
                slot.hold(table, true);
            };
            // One table for all dispatches of the submission with this resident set.
            auto bind_rows = [&](unsigned kind, std::span<const HandleRow> rows) {
                const auto table = handle_tables.get(rows, [&] {
                    const auto count = handle_table_rows(rows, max_bytes);
                    auto slice = arena->allocate(count * sizeof(HandleRow));
                    write_handle_table({reinterpret_cast<HandleRow*>(slice->data()), count}, rows);
                    return slice;
                });
                bind(kind, table, table->bytes);
            };
            auto upload = [&](unsigned kind, const auto& entries, auto flags) {
                if (!(program.textures->lookups & (1u << kind)))
                    return;
                if (entries.size() >= 65536)
                    throw std::length_error("AIR resource ID table exceeds the 16-bit element domain");
                std::vector<HandleRow> rows;
                rows.reserve(entries.size());
                for (const auto& r : entries)
                    rows.push_back({r.id, uint32_t(rows.size() + 1), flags(r)});
                bind_rows(kind, rows);
            };
            upload(0, indirectArgs.images, [](const auto& image) { return image.flags; });
            upload(1, indirectArgs.samplers, [](const auto& state) { return sampler_word(state.sampler); });
            if (program.textures->lookups & (1u << 2)) {
                // Table IDs resolve to word offsets in a per-dispatch snapshot.
                // Record zero is null. Every other record starts with its word count.
                std::vector<HandleRow> rows;
                std::vector<uint32_t> snapshot(1);
                for (const auto& table : indirectArgs.tables) {
                    if (!table.storage)
                        throw std::invalid_argument("missing AIR function table");
                    const auto bytes = std::span(table.storage.get(), table.length);
                    if (bytes.size() < 8 || bytes.size() % 4 || bytes.size() > UINT32_MAX ||
                        snapshot.size() + 1 + bytes.size()/4 > UINT32_MAX/4)
                        throw std::length_error("invalid AIR function table size");
                    rows.push_back({table.id, uint32_t(snapshot.size()), 0});
                    snapshot.push_back(uint32_t(bytes.size()/4));
                    const auto at = snapshot.size();
                    snapshot.resize(at + bytes.size()/4);
                    std::memcpy(snapshot.data() + at, bytes.data(), bytes.size());
                }
                bind_rows(2, rows);
                if (program.textures->lookups & (1u << 3)) {
                    const auto size = snapshot.size() * sizeof(uint32_t);
                    if (size > max_bytes)
                        throw std::length_error("AIR function table snapshot exceeds SSBO range");
                    auto slice = arena->allocate(size);
                    std::memcpy(slice->data(), snapshot.data(), size);
                    bind(3, slice, size);
                }
            }
        }
        heap.clear();
        linear_views.clear();
        if (program.textures && program.textures->heap_entries) {
            // A zero descriptor terminates the CPU-side view of the heap.
            const auto stride = program.textures->heap_stride;
            const auto count = std::max(indirectArgs.images.size(), indirectArgs.samplers.size());
            heap.assign(program.textures->heap_entries + count * stride + 1, {});
            tex::DescriptorTable table{std::span(heap).first(heap.size() - 1)};
            // Cubic filtering is decided per sampled pair. The view-class row also marks ASTC
            // LDR/sRGB views whose floating decoded result needs a [0,1] clamp.
            // The view-class row carries linear-view bits followed by ASTC LDR/sRGB clamp bits.
            const size_t view_words = (heap.size() + 31) / 32;
            linear_views.assign(2 * view_words, 0);
            auto mark_view = [&](unsigned slot, const Texture2D& texture) {
                const auto& format = tex::format_table[size_t(texture.format())];
                if (program.textures->linear_twins &&
                    !tex::cubic_view(format, tex::descriptor_type(heap[slot])))
                    linear_views[slot / 32] |= 1u << (slot % 32);
                if (tex::software_unorm_clamp(format))
                    linear_views[view_words + slot / 32] |= 1u << (slot % 32);
            };
            for (const auto& descriptor : program.textures->descriptors) {
                unsigned index = descriptor.heap_index;
                if (descriptor.flags == PIANO_DIRECT_LOOKUP)
                    continue;
                if (descriptor.flags & PIANO_DIRECT_TEX_HEAP) {
                    if (descriptor.flags & PIANO_DIRECT_TEX_SAMPLER) {
                        const bool integer = descriptor.flags & PIANO_DIRECT_TEX_INTEGER_SAMPLER;
                        for (size_t i = 0; i <= count; ++i) {
                            const auto* sampler = i && i <= indirectArgs.samplers.size()
                                ? &indirectArgs.samplers[i-1].sampler : nullptr;
                            const auto state = sampler ? sampler_word(*sampler) : 0;
                            table.set(index, tex::pack_sampler(state, integer, sampler, true));
                            table.set(index + 1, tex::pack_sampler(state, integer, sampler, false));
                            index += stride;
                        }
                        continue;
                    }
                    const bool storageView = descriptor.flags & PIANO_DIRECT_TEX_STORAGE;
                    // Do not point null or incompatible classes into an unrelated resource.
                    const auto neutral = neutral_image(descriptor.sample_type, storageView);
                    for (size_t i = 0; i <= count; ++i, index += stride) {
                        if (!i || i > indirectArgs.images.size()) {
                            table.set(index, neutral);
                            continue;
                        }
                        const auto& texture = indirectArgs.images[i-1].texture;
                        if (!texture || texture.buffer_.slice_->arena != arena)
                            throw std::invalid_argument("foreign indirect texture");
                        const auto& slice = texture.buffer_.slice_;
                        if (texture_sample_type(texture.format()) != descriptor.sample_type ||
                            (storageView && slice->backing->read_only)) {
                            table.set(index, neutral);
                            continue;
                        }
                        table.set(index, image_descriptor(*texture.layout_, texture.buffer_.gpu_address(), storageView));
                        if (!storageView)
                            mark_view(index, texture);
                        image_write |= storageView;
                        slot.hold(slice, true, storageView);
                        record_access(*slice, slice->range(), storageView);
                    }
                    continue;
                }
                const auto* texture = (descriptor.flags & (PIANO_DIRECT_TEX_SAMPLED | PIANO_DIRECT_TEX_STORAGE)) ?
                    resources.texture(descriptor.texture_slot) : nullptr;
                if ((descriptor.flags & (PIANO_DIRECT_TEX_SAMPLED | PIANO_DIRECT_TEX_STORAGE)) && !texture) {
                    // Unbound slot, e.g. a kernel replayed from an ICB with no encoder texture (GB7
                    // Path Tracer's miss kernel): Metal reads zeros.
                    if (!validating)
                        driver_stats::note_zero_read(driver_stats::ZeroRead::kernel_texture);
                    const auto neutral = neutral_image(descriptor.sample_type, descriptor.flags & PIANO_DIRECT_TEX_STORAGE);
                    for (unsigned i = 0; i < std::max(1u, unsigned(descriptor.storage_levels)); ++i)
                        table.set(index++, neutral);
                    image_write |= bool(descriptor.flags & PIANO_DIRECT_TEX_WRITE);
                } else if (texture) {
                    const char* incompatible = texture->buffer_.slice_->arena != arena ? "foreign" :
                        texture_sample_type(texture->format()) != descriptor.sample_type ? "sample type" :
                        !(descriptor.flags & PIANO_DIRECT_TEX_WRITE) ? nullptr :
                        texture->buffer_.slice_->backing->read_only ? "read-only binding" :
                        !tex::format_table[size_t(texture->format())].storage() ? "format without storage" : nullptr;
                    if (incompatible)
                        throw std::invalid_argument("incompatible compute texture: " + std::string(incompatible) +
                            " (slot " + std::to_string(descriptor.texture_slot) + ", format " +
                            std::to_string(unsigned(texture->format())) + ", flags " + std::to_string(descriptor.flags) + ")");
                    const auto& image = *texture->layout_;
                    const auto address = texture->buffer_.gpu_address();
                    if ((descriptor.flags & PIANO_DIRECT_TEX_SAMPLED) && texture->linearize_xr()) {
                        const auto root = image.root ? *image.root : tex::TextureLayout::create({
                            .format = tex::format_table[size_t(image.format)].format,
                            .width = texture->width(), .height = texture->height(),
                            .linear_import = tex::LinearImport{texture->row_bytes()}});
                        const auto linear = tex::xr_linear_layout(root);
                        auto pixels = arena->allocate(linear.size_bytes());
                        if (!validating) {
                            const auto* data = image.xr_source ? image.xr_source : texture->contents().data();
                            tex::linearize_xr(root, data, linear, pixels->data());
                        }
                        table.set(index++, tex::pack_texture(linear, {}, {pixels->range().address, pixels->bytes}).sampled);
                        slot.hold(pixels, true);
                    } else if (descriptor.storage_levels) {
                        // AIR guards missing levels with TextureLevels. Fill the entire array
                        // with valid descriptors so speculative reads stay in the texture.
                        auto view = image_descriptor(image, address, true);
                        view[6] &= 0x0fffffff;
                        for (unsigned i = 0; i < descriptor.storage_levels; ++i) {
                            if (i && i < image.layout.mip_levels) {
                                if (!image.root)
                                    throw std::invalid_argument("storage mip requires root geometry");
                                view = tex::pack_texture(*image.root, {.base_mip = i, .mip_count = 1},
                                                         {address, image.layout.size}).storage;
                            }
                            table.set(index++, view);
                        }
                    } else {
                        table.set(index++, image_descriptor(image, address, descriptor.flags & PIANO_DIRECT_TEX_STORAGE));
                    }
                    if ((descriptor.flags & PIANO_DIRECT_TEX_SAMPLED) && !(descriptor.flags & PIANO_DIRECT_TEX_STORAGE))
                        mark_view(descriptor.heap_index, *texture);
                    // Borrowed descriptors can carry compression metadata.
                    image_write |= bool(descriptor.flags & PIANO_DIRECT_TEX_WRITE);
                    const auto& slice = texture->buffer_.slice_;
                    slot.hold(slice, true, descriptor.flags & PIANO_DIRECT_TEX_WRITE);
                    record_access(*slice, slice->range(), descriptor.flags & PIANO_DIRECT_TEX_WRITE);
                }
                if (descriptor.flags & PIANO_DIRECT_TEX_SAMPLER) {
                    uint32_t state = descriptor.sampler_state;
                    const Sampler immutable{.min_lod = std::bit_cast<float>(descriptor.min_lod_bits),
                                            .max_lod = std::bit_cast<float>(descriptor.max_lod_bits)};
                    const bool integer = descriptor.flags & PIANO_DIRECT_TEX_INTEGER_SAMPLER;
                    const Sampler* sampler = &immutable;
                    if (descriptor.sampler_slot != UINT32_MAX) {
                        // An unbound slot gets the default sampler, as a heap's element zero does.
                        sampler = resources.sampler(descriptor.sampler_slot);
                        state = sampler ? sampler_word(*sampler) : 0;
                    }
                    // A combined sampler's pair is its own texture; a twinned one's twin follows it.
                    const bool combined = descriptor.flags & PIANO_DIRECT_TEX_SAMPLED;
                    const bool cubic = !combined || !texture || tex::cubic_view(
                        tex::format_table[size_t(texture->format())], tex::descriptor_type(heap[descriptor.heap_index]));
                    table.set(index, tex::pack_sampler(state, integer, sampler, cubic));
                    if (descriptor.flags & PIANO_DIRECT_TEX_LINEAR_TWIN)
                        table.set(index + 1, tex::pack_sampler(state, integer, sampler, false));
                }
            }
        }

        GpuRange descriptors{};
        if (!heap.empty()) {
            const size_t bytes = heap.size() * sizeof(heap.front());
            const size_t view_bytes = linear_views.size() * sizeof(linear_views.front());
            descriptors = {DispatchStorage::reserve(*arena, storage.descriptors, bytes + view_bytes).address, bytes};
            std::memcpy(storage.descriptors->data(), heap.data(), bytes);
            std::memcpy(storage.descriptors->data() + bytes, linear_views.data(), view_bytes);
            const uint64_t views = descriptors.address + bytes;
            air_data[PIANO_DIRECT_LINEAR_VIEWS_DWORD] = uint32_t(views);
            air_data[PIANO_DIRECT_LINEAR_VIEWS_DWORD + 1] = uint32_t(views >> 32);
            air_data[PIANO_DIRECT_LINEAR_VIEWS_DWORD + 2] = uint32_t(view_bytes);
        }

        // Metal permits aliasing across buffer slots and between a buffer and
        // an image view. Use streaming reads if the shader can write that range.
        uint32_t safe_isam = program.shader.isam_bindings;
        uint32_t invalid_range = 0;
        for (unsigned i = 0; i < args.size(); ++i) {
            if (!(program.shader.isam_bindings & (1u << i)))
                continue;
            const auto read = memory_access(*buffers[i], args[i], false);
            if (!isam_range(args[i], program.shader, i)) {
                invalid_range |= 1u << i;
                safe_isam &= ~(1u << i);
            } else if (std::ranges::any_of(accesses, [&](const MemoryAccess& write) {
                return write.uche_mapping.write && read.aliases(write.uche_mapping);
            })) {
                safe_isam &= ~(1u << i);
            }
        }
        auto selected = offset_mask ? offset_program(program, offset_mask) :
                        safe_isam == program.shader.isam_bindings ? pipeline.program_ :
                        partial_storage(program, safe_isam);
        if (offset_mask && !validating)
            driver_stats::note_bind_offset();
        assert(selected);
        const auto& shader = selected->shader;
        GpuRange scratch{};
        if (const auto layout = private_memory_layout(shader); layout.bytes) {
            auto& reservation = queue_scratch.at(shader.private_per_wave);
            if (!reservation || reservation->bytes < layout.bytes) {
                reservation = arena->allocate(layout.bytes);
            }
            slot.hold(reservation, true);
            scratch = {reservation->range().address, layout.bytes};
            record_access(*reservation, scratch, true);
        }
        const uint64_t base = storage.parameters->range().address;
        const GpuRange ibo_table = shader.isam_bindings ? GpuRange{base + ibo_offset,
            std::popcount(shader.isam_bindings) * sizeof(tex::TextureDescriptor)} : GpuRange{};
        GpuRange rootRange{base + root_offset, sizeof(RootTable)};
        std::shared_ptr<Slice> expanded;
        if (!resident.empty() || !records.empty()) {
            expanded = arena->allocate(sizeof(RootTable) +
                                       (resident.size() + records.size() + args.size()) * sizeof(RootTable::Entry));
            rootRange = expanded->range();
            slot.hold(expanded, true);
        }
        auto packet = [&](const Program& executable, Size grid) {
            return Dispatch{executable.shader, grid, preamble->range(), executable.code->range(),
                            {base, sizeof(ArgumentTable)},
                            {base + sizeof(ArgumentTable), sizeof(piano_direct_driver_params)},
                            slot.writeback->range(), args, tag,
                            rootRange, indirect_range,
                            {base + air_offset, sizeof(AirData)}, descriptors,
                            {base + storage_offset, sizeof(ArgumentTable)}, ibo_table, scratch, bind_offsets};
        };
        const auto dispatch = packet(*selected, groups);
        if (shader.air_data_dwords) {
            if (region && program.shader.region_offset != UINT32_MAX) {
                const auto& local = region->nominal;
                const uint32_t packed = (local[0] - 1) | ((local[1] - 1) << 10) |
                                        ((local[2] - 1) << 20);
                const auto index = program.shader.region_offset / 4;
                std::ranges::copy(region->base, air_data.begin() + index);
                air_data[index + 3] = packed;
                std::ranges::copy(region->grid, air_data.begin() + index + 4);
            }
            if (program.shader.uses_air_blob) {
                const uint64_t address = program.blob->range().address;
                air_data[PIANO_DIRECT_AIR_BLOB_DWORD] = uint32_t(address);
                air_data[PIANO_DIRECT_AIR_BLOB_DWORD + 1] = uint32_t(address >> 32);
            }
            if (program.textures)
                for (const auto& field : program.textures->push_words) {
                    uint32_t value = 0;
                    switch (field.kind) {
                    case PIANO_DIRECT_PUSH_EXECUTION_STATUS:
                    case PIANO_DIRECT_PUSH_GUEST_BASE: {
                        const bool status = field.kind == PIANO_DIRECT_PUSH_EXECUTION_STATUS;
                        const uint64_t address = status ? base + status_offset :
                            args.at(field.index).address + bind_offsets.at(field.index);
                        if (status)
                            std::memset(storage.parameters->data() + status_offset, 0, 32);
                        std::memcpy(air_data.data() + field.offset / 4, &address, sizeof(address));
                        continue;
                    }
                    case PIANO_DIRECT_PUSH_BIND_OFFSET:
                        value = bind_offsets.at(field.index);
                        break;
                    case PIANO_DIRECT_PUSH_RENDER_AREA:
                        value = uint32_t(resources.bound.render_area.at(field.index));
                        break;
                    case PIANO_DIRECT_PUSH_TEXTURE_LEVELS:
                        if (const auto* texture = resources.texture(field.index))
                            value = texture->layout_->layout.mip_levels;
                        break;
                    case PIANO_DIRECT_PUSH_TEXTURE_ALPHA:
                        value = resources.alpha(field.index);
                        break;
                    case PIANO_DIRECT_PUSH_SAMPLER_STATE:
                        value = resources.sampler_state(field.index);
                        break;
                    case PIANO_DIRECT_PUSH_TEXTURE_INTEGER_CHANNELS:
                        if (const auto* texture = resources.texture(field.index))
                            value = texture_integer_channels(texture->format());
                        break;
                    }
                    air_data[field.offset / 4] = value & field.mask;
                }
            std::memcpy(storage.parameters->data() + air_offset, air_data.data(), sizeof(air_data));
        }
        const auto table = pack_arguments(dispatch);
        // Reason tags for the trace line: hz 0 none / 1 RAW / 2 WAR / 3 WAW,
        // narrow 1 interval-ranged / 0 bound-range fallback. Left at 0/0 when
        // this dispatch carries no hazard tracking (a lone binding).
        unsigned hz = 0, narrow = 0;
        if (hazards) {
            // An indirect driver-parameter copy invalidates UCHE before the
            // UBO read. Clean earlier GPU writes before that invalidate.
            const bool publish = !framing.first && indirect && (shader.driver_ubo >= 0 || framing.turnip);
            if (indirect)
                framing.turnip = false;
            if (shader.unused_bindings)
                std::erase_if(accesses, [&](const MemoryAccess& access) {
                    return access.slot < PIANO_DIRECT_BINDINGS && (shader.unused_bindings & (1u << access.slot));
                });
            if (!indirect && shader.intervals.count) {
                InlineViews immutable{};
                // Check after processing every binding. A second slot can
                // write the very same inline copy in this launch.
                for (unsigned i = 0; inline_mask; ++i, inline_mask >>= 1) {
                    if (!(inline_mask & 1) || buffers[i]->inline_written)
                        continue;
                    const auto offset = args[i].address - buffers[i]->range().address;
                    immutable[i] = {buffers[i]->data() + offset, size_t(args[i].bytes)};
                }
                StorageIntervals intervals(shader.intervals, groups.data(),
                    std::span(air_data).first(std::min<size_t>(air_data.size(), shader.air_data_dwords)), immutable, args);
                for (auto& access : accesses) {
                    if (access.slot >= PIANO_DIRECT_BINDINGS)
                        continue;
                    const auto [begin, end] = intervals[access.slot];
                    const auto view = access.uche_mapping.gpu;
                    if (begin < end && end <= view.bytes) {
                        access.hazard_gpu = {view.address + begin, end - begin};
                        access.narrowed = true;
                    }
                }
            }
            hazards->record(accesses, barrier_before || publish, image_write, framing, hz, narrow);
        }
        auto emit = [&](const Dispatch& d, DispatchFraming frame, bool continuation = false) {
            const auto start = words.size();
            state = append_dispatch(words, d, frame, state);
            if (trace_compute()) {
                std::fprintf(stderr, "direct-dispatch tag=%u groups=%u,%u,%u local=%u,%u,%u indirect=%u "
                             "registers=%u shared=%u private=%u units=%u readonly=%x isam=%x fallback=%u dependency=%u pipelined=%u first=%u barrier=%u requested=%x range_loss=%x alias_loss=%x continuation=%u dwords=%zu hz=%u narrow=%u entry=%s\n",
                             tag, d.groups[0], d.groups[1], d.groups[2], d.shader.local[0], d.shader.local[1], d.shader.local[2],
                             unsigned(indirect != nullptr), d.shader.full_regs, d.shader.shared_bytes,
                             d.shader.private_item_units * 512u, d.shader.instruction_units,
                             d.shader.bindings & ~d.shader.writes, d.shader.isam_bindings,
                             unsigned(selected != pipeline.program_), unsigned(frame.dependency),
                             unsigned(frame.pipelined(d)), unsigned(frame.first),
                             unsigned(barrier_before && !continuation), program.shader.isam_bindings, invalid_range,
                             program.shader.isam_bindings & ~safe_isam & ~invalid_range,
                             unsigned(continuation), words.size() - start, hz, narrow, program.trace_name.c_str());
            }
        };
        framing.pipeline = framing.pipeline && hazards;
        storage.partitioned = selected->prefix && !indirect;
        if (storage.partitioned) {
            const unsigned axis = shader.partition_axis - 1;
            if (!groups[axis] || groups[axis] > UINT32_MAX / shader.local[axis])
                throw std::invalid_argument("invalid logical grid size");
            Size slab = groups;
            if (--slab[axis]) {
                auto first = framing;
                first.last = false;
                emit(packet(*selected->prefix, slab), first);
                // Workgroups in the same dispatch have no ordering edge.
                // Only the final packet may signal the logical completion.
                framing = {.first = false, .last = framing.last, .pipeline = pipeline_dispatches()};
            }
            slab[axis] = 1;
            emit(packet(*selected->last, slab), framing, groups[axis] > 1);
        } else {
            emit(dispatch, framing);
        }

        if (shader.isam_bindings) {
            const auto ibos = pack_ibo_table(dispatch);
            std::memcpy(storage.parameters->data() + ibo_offset, ibos.data(), ibo_table.bytes);
        }
        if (shader.storage_dwords) {
            const auto records = pack_storage_arguments(dispatch);
            std::memcpy(storage.parameters->data() + storage_offset, records.data(), sizeof(records));
        }
        const auto params = piano_direct_compute_params(groups.data(), shader.subgroup_size);
        std::memcpy(storage.parameters->data(), table.data(), sizeof(table));
        std::memcpy(storage.parameters->data() + sizeof(table), &params, sizeof(params));
        if (shader.uses_root_table) {
            auto roots = pack_roots(dispatch);
            auto* destination = storage.parameters->data() + root_offset;
            if (expanded) {
                destination = expanded->data();
                append_resident_ranges(roots, resident, records, destination + sizeof(roots));
            }
            std::memcpy(destination, &roots, sizeof(roots));
        }
        storage.groups = groups;
        storage.pipeline = std::move(selected);
        storage.indirect = indirect != nullptr;
    }

    void prepare_blit(const Engine::Batch::Blit& op, Submission& slot, DispatchStorage& storage, uint32_t tag,
                      DispatchFraming framing, std::vector<uint32_t>& words)
    {
        if (!op.row_bytes || !op.rows || (!op.source.buffer && op.rows != 1))
            throw std::invalid_argument("Direct inline blit exceeds the packet budget");
        auto checked = [&](const Binding& view, uint32_t pitch, bool write) {
            if (!view.buffer || view.buffer.slice_->arena != arena || pitch < op.row_bytes ||
                view.buffer.slice_->backing->imported || (write && view.buffer.slice_->backing->read_only) ||
                view.offset > view.buffer.size() || view.length > view.buffer.size() - view.offset)
                throw std::invalid_argument("invalid Direct inline blit view");
            const uint64_t used = uint64_t(op.rows - 1) * pitch + op.row_bytes;
            const uint64_t address = view.buffer.gpu_address() + view.offset;
            if (used > view.length || !blit::valid_iova_range(address, used))
                throw std::invalid_argument("Direct inline blit exceeds its resource");
            return blit::BlitBuffer{address, used};
        };
        const auto src_pitch = op.source_pitch ? op.source_pitch : op.row_bytes;
        const auto dst_pitch = op.destination_pitch ? op.destination_pitch : op.row_bytes;
        const auto dst = checked(op.destination, dst_pitch, true);
        const auto src = op.source.buffer ? checked(op.source, src_pitch, false) : blit::BlitBuffer{};
        const bool overlap = src.bytes && src.address < dst.address + dst.bytes && dst.address < src.address + src.bytes;
        const bool contiguous = src_pitch == op.row_bytes && dst_pitch == op.row_bytes;
        // Bulk CP_MEMCPY uses six dwords per MiB. Preserve the original
        // packet budget for directional copies, per-row encoding and fills.
        if (uint64_t(op.row_bytes) * op.rows > max_inline_blit_bytes && (!src.bytes || !contiguous || overlap))
            throw std::invalid_argument("Direct inline blit exceeds the packet budget");
        const auto writeback = slot.writeback->range();
        std::vector<blit::BlitBuffer> bounds{{writeback.address, sizeof(uint32_t)}};
        if (overlap) {
            const auto start = std::min(src.address, dst.address);
            bounds.push_back({start, std::max(src.address + src.bytes, dst.address + dst.bytes) - start});
        } else {
            bounds.push_back(dst);
            if (src.bytes)
                bounds.push_back(src);
        }
        blit::BlitEncoder encoder(std::move(bounds), {writeback.address, tag}, 65536);
        if (!src.bytes)
            encoder.fill_buffer_bytes(dst.address, op.row_bytes, op.fill);
        else if (contiguous)
            encoder.copy_buffer(src.address, dst.address, dst.bytes);
        else
            encoder.copy_linear_2d(src.address, dst.address, op.row_bytes, op.rows, src_pitch, dst_pitch, 1);

        auto ibs = encoder.finish();
        if (ibs.size() != 1)
            throw std::length_error("Direct inline blit cannot fit one indirect buffer");
        auto& ib = ibs.front();
        // Keep the seal (CP_WAIT_MEM_WRITES, CP_WAIT_FOR_IDLE): the copy's CP
        // stores land before the compute work after it. Only the fence goes:
        // the command buffer emits the one tag after all of its work.
        ib.resize(ib.size() - blit::kFenceDwords);
        const auto packets = DispatchStorage::reserve(*arena, storage.blit_ib, ib.size() * sizeof(uint32_t), true);
        std::memcpy(storage.blit_ib->data(), ib.data(), packets.bytes);
        // A copy never touches an import (checked above), so no direction has to be kept for the CPU's caches.
        if (op.source.buffer)
            slot.hold(op.source.buffer.slice_, false);
        slot.hold(op.destination.buffer.slice_, true);
        framing.dependency = true;
        append_blit_call(words, packets, preamble->range(), writeback, tag, framing);
    }

    // Preparation runs outside the lock, because a variant can compile. The last batch's memory serves the next one, and a
    // thread that prepares at the same time gets memory of its own.
    struct KeepBatch {
        std::atomic<PreparedBatch*>* spare;
        void operator()(PreparedBatch* batch) const
        {
            batch->work.clear();
            delete spare->exchange(batch);
        }
    };
    std::unique_ptr<PreparedBatch, KeepBatch> prepare(size_t dispatches, size_t copies)
    {
        std::unique_ptr<PreparedBatch, KeepBatch> batch(spare_batch.exchange(nullptr), {&spare_batch});
        if (!batch)
            batch.reset(new PreparedBatch);
        batch->start(dispatches, copies);
        return batch;
    }

    // The one way from a dispatch to the ordered span: a launch, the regions of a grid that cuts its groups, or nothing.
    static void append(Engine& engine, PreparedBatch& batch, const DispatchView& d)
    {
        auto& work = batch.work;
        const auto& resources = batch.resources.emplace_back(d.resources);
        const auto first = work.size();
        if (d.threads && !d.indirect)
            engine.prepare_regions(work, d.pipeline, d.bindings, d.groups, resources);
        else if (d.indirect || std::ranges::find(d.groups, 0u) == d.groups.end())
            work.push_back({engine.variant(d.pipeline, d.pipeline.threads_per_threadgroup(), false, resources),
                            d.bindings, d.groups, &resources, d.indirect, d.indirect_offset});
        // The CP's copies are outside the compute cache domain, so the launch after one takes a full barrier.
        if (work.size() != first)
            work[first].barrier_before = d.barrier_before || (first && work[first - 1].blit);
    }

    // The dispatches with the copies between them, in the order they run. PHYSICAL gets the place of each logical start.
    static void order(Engine& engine, PreparedBatch& batch, std::span<const Engine::Batch::Dispatch> dispatches,
                      std::span<const Engine::Batch::Blit> operations, size_t first_dispatch,
                      std::span<const size_t> logical_starts, std::span<size_t> physical, size_t& boundary)
    {
        auto& work = batch.work;
        auto next_blit = operations.begin();
        auto append_blits = [&](size_t index) {
            while (next_blit != operations.end() && next_blit->before_dispatch >= first_dispatch &&
                   next_blit->before_dispatch - first_dispatch == index)
                work.push_back({.blit = &*next_blit++});
        };
        bool pending_barrier = false;
        for (size_t i = 0; i < dispatches.size(); ++i) {
            if (boundary < logical_starts.size() && logical_starts[boundary] == first_dispatch + i)
                physical[boundary++] = work.size();
            append_blits(i);
            // A zero-size grid emits no packets. Carry its barrier forward.
            auto d = view(dispatches[i]);
            d.barrier_before |= pending_barrier;
            const auto first = work.size();
            append(engine, batch, d);
            pending_barrier = d.barrier_before && work.size() == first;
        }
        append_blits(dispatches.size());
        if (next_blit != operations.end())
            throw std::invalid_argument("Direct blit is outside the ordered batch");
    }

    Fence submit(Engine& engine, const DispatchView& dispatch)
    {
        const auto batch = prepare(1, 0);
        append(engine, *batch, dispatch);
        return submit(batch->work);
    }

    static constexpr size_t max_ib_dwords = 0xfffff; // CP_INDIRECT_BUFFER_2.IB_SIZE

    // Where the logical buffers of a batch begin in command_words, and which of them have work.
    struct Recorded {
        std::array<size_t, max_compute_depth - 1> offsets{};
        size_t boundaries = 0;
        unsigned intervals = 0;
    };

    // Writes the packets of WORK to command_words. The slot holds everything they reach.
    Recorded record(std::span<const DispatchWork> work, std::span<const size_t> logical_starts, Submission& slot,
                    uint32_t tag)
    {
        Recorded out;
        auto& [offsets, boundaries, active_intervals] = out;
        auto& words = command_words;
        words.clear();
        unsigned logical = 0;
        ComputeState state; // Never carried across primary IBs or retries.
        hazards.reset();
        HandleTables<std::shared_ptr<Slice>> handle_tables;
        bool previous_blit = false, previous_eligible = false;
        for (size_t i = 0; i < work.size(); ++i) {
            while (!logical_starts.empty() && logical_starts.front() == i) {
                ++logical;
                logical_starts = logical_starts.subspan(1);
            }
            if (!(active_intervals & (1u << logical))) {
                if (active_intervals)
                    offsets[boundaries++] = words.size();
                active_intervals |= 1u << logical;
            }
            if (i == slot.dispatches.size())
                slot.dispatches.emplace_back();
            auto& dispatch = slot.dispatches[i];
            ++slot.active;
            DispatchFraming framing{.first = i == 0, .last = i + 1 == work.size()};
            const bool is_blit = work[i].blit;
            if (is_blit) {
                state = {};
                prepare_blit(*work[i].blit, slot, dispatch, tag, framing, words);
                hazards.reset();
            } else {
                if (!dispatch.parameters)
                    dispatch.parameters = arena->allocate(parameter_bytes);
                framing.pipeline = previous_eligible;
                framing.turnip = turnip_barriers() && !previous_blit;
                prepare_dispatch(work[i], slot, dispatch, tag, framing, work.size() > 1 ? &hazards : nullptr, state,
                                 handle_tables, words);
            }
            previous_blit = is_blit;
            previous_eligible = !is_blit && pipeline_dispatches() &&
                (dispatch.partitioned || can_pipeline(dispatch.pipeline->shader, dispatch.indirect));
            if (words.size() > max_ib_dwords ||
                words.size() > (arena->max_bo_bytes()) / sizeof(uint32_t))
                throw ComputeIBTooLarge("compute batch exceeds the indirect buffer capacity");
        }
        return out;
    }

    void retain(const Slice& slice)
    {
        // Neighbours are often slots of one slab.
        if (const auto handle = slice.backing->handle; handle && (pins.empty() || pins.back() != handle))
            pins.push_back(handle);
    }

    // Adds the BOs a recorded slot reaches to pins, in order and each once. Its IB may be among them.
    void pin_slot(const Submission& slot)
    {
        retain(*preamble);
        retain(*slot.writeback);
        retain(*slot.timestamps);
        slot.visit_dispatches([&](const DispatchStorage& dispatch) {
            if (!dispatch.pipeline)
                retain(*dispatch.blit_ib);
        });
        slot.visit_dispatches([&](const DispatchStorage& dispatch) {
            if (!dispatch.pipeline)
                return;
            if (dispatch.partitioned) {
                retain(*dispatch.pipeline->prefix->code);
                retain(*dispatch.pipeline->last->code);
            } else {
                retain(*dispatch.pipeline->code);
            }
            if (dispatch.pipeline->shader.uses_air_blob)
                retain(*dispatch.pipeline->blob);
            retain(*dispatch.parameters);
            if (dispatch.pipeline->textures && dispatch.pipeline->textures->heap_entries)
                retain(*dispatch.descriptors);
        });
        for (const auto& held : slot.held)
            retain(*held.slice);
        std::ranges::sort(pins);
        const auto duplicates = std::ranges::unique(pins);
        pins.erase(duplicates.begin(), duplicates.end());
    }

    // WORK as one IB for a job of another queue (Engine::encode).
    std::optional<Engine::Encoded> encode(std::span<const DispatchWork> work)
    {
        std::lock_guard lock(mutex);
        resync_pending();
        // The profiler and the capture follow this engine's own submissions. An XR source is read on the CPU, after its writer.
        if (work.empty() || profile || rd_dump_enabled() || std::ranges::any_of(work, [](const DispatchWork& item) {
                return item.resources && item.resources->linearizes_xr();
            }))
            return {};
        auto slot = lent->take();
        slot->serial = ++serial;
        const uint32_t tag = next_tag;
        if (++next_tag == 0)
            ++next_tag;
        arena->begin_job();
        std::shared_ptr<Submission> loan(slot.release(), [pool = lent](Submission* done) {
            pool->give(std::unique_ptr<Submission>(done));
            pool->arena->end_job();
        });
        Engine::Encoded out;
        try {
            record(work, {}, *loan, tag);
            if (!timing::instrument_endpoints(loan->timestamps->range(), command_words,
                    {reinterpret_cast<const uint32_t*>(preamble->data()), preamble->bytes / 4},
                    std::min<size_t>(max_ib_dwords, arena->max_bo_bytes() / sizeof(uint32_t)), timestamp_words, {}))
                return {};
        } catch (const ComputeIBTooLarge&) {
            return {};
        }
        for (const auto& held : loan->held) {
            const auto& backing = *held.slice->backing;
            if (!backing.borrowed) {
                if (backing.imported)
                    return {}; // This engine's own import: only its own retirement synchronizes the pages.
                continue;
            }
            if (!backing.handle)
                return {}; // Memory of a caller that the other queue does not know.
            const auto* root = held.slice.get();
            while (root->parent)
                root = root->parent.get();
            out.uses.push_back({root->owner, held.stored && !backing.read_only});
        }
        pins.clear();
        pin_slot(*loan);
        const size_t bytes = timestamp_words.size() * sizeof(uint32_t);
        if (!loan->command || loan->command->bytes < bytes)
            loan->command = arena->allocate(std::max(bytes, command_bytes), false, true);
        std::memcpy(loan->command->data(), timestamp_words.data(), bytes);
        std::memset(loan->writeback->data(), 0, sizeof(uint32_t));
        out.handle = loan->command->backing->handle;
        out.address = loan->command->range().address;
        out.bytes = bytes;
        std::erase(pins, out.handle);
        out.pins = pins;
        out.timestamps = loan->timestamps->data();
        out.memory = std::move(loan);
        return out;
    }

    // WORK in the order it runs. LOGICAL_STARTS are places in it where another Metal command buffer begins.
    Fence submit(std::span<const DispatchWork> work, std::span<const size_t> logical_starts = {})
    {
        std::lock_guard lock(mutex);
        resync_pending();
        if (work.empty()) {
            if (pending)
                return Fence(slots[(first + pending - 1) % slots.size()].fence);
            return Fence(std::make_shared<Completion>(Completion{arena, 0, 0, FenceStatus::completed}));
        }
        if (pending && std::ranges::any_of(work, [](const DispatchWork& item) {
                return item.resources && item.resources->linearizes_xr();
            }) && retire(pending, fence_timeout()) == kIOReturnTimeout)
            throw std::system_error(kIOReturnTimeout, std::system_category(), "timed out waiting for XR source writes");
        if (pending == slots.size() && retire(1, std::min(fence_timeout(), 5000ms)) == kIOReturnTimeout)
            throw std::system_error(kIOReturnTimeout, std::system_category(),
                                    "PianoA830 submission queue is full after waiting for its oldest fence");
        if (recovery_pending)
            resync_pending();

        auto& slot = slots[(first + pending) % slots.size()];
        slot.serial = ++serial;
        const uint32_t tag = next_tag;
        if (++next_tag == 0)
            ++next_tag;

        auto& words = command_words;
        std::shared_ptr<Completion> completion;
        Recorded recorded;
        try {
            recorded = record(work, logical_starts, slot, tag);
            completion = std::make_shared<Completion>(Completion{arena, 0, tag});
            for (const auto& [slice, written, stored] : slot.held) {
                const auto& buffer = *slice;
                if (buffer.backing->imported) {
                    const bool stores = written && !buffer.backing->read_only;
                    auto it = std::ranges::find(slot.imports, buffer.backing->host.get(), &Submission::Import::host);
                    if (it == slot.imports.end())
                        slot.imports.push_back({buffer.backing->host.get(), stores});
                    else
                        it->written |= stores;
                }
                if (buffer.owner) {
                    slot.borrowed_owners.push_back(buffer.owner);
                    // On loss both the reservation and the parent BO must outlive this slot.
                    if (buffer.parent)
                        slot.borrowed_owners.push_back(buffer.parent->owner);
                }
            }
            if (!slot.borrowed_owners.empty() && !abandonment)
                abandonment = std::make_unique<AbandonedOwners>();
            slot.timing = std::make_shared<timing::SubmitTiming>();
            slot.timing->active = recorded.intervals;
            arena->begin_job();
        } catch (...) {
            slot.clear();
            throw;
        }
        std::memset(slot.writeback->data(), 0, sizeof(uint32_t));
        if (!synthetic_timing)
            std::memset(slot.timestamps->data(), 0xff, slot.timestamps->bytes);
        slot.queue = SubmitQueueScope::lease(*submit_queues);
        NativeAdrenoSubmitCommands request{};
        request.queue = slot.queue ? *slot.queue : 0;
        pins.clear();
        slot.fence = completion;

        // No complete manifest: a store through an argument buffer or a sampled image's metadata is not proven either way, and
        // the kernel keeps a CPU lock of every pinned surface waiting. The stores the shaders do have are named: they move the
        // surface's seed (IOSurfaceGetSeed), as Apple's driver does for a command buffer that writes. A read must not.
        for (const auto& held : slot.held) {
            const auto& backing = *held.slice->backing;
            const auto named = std::span(request.accesses).first(request.access_count);
            if (!held.stored || !backing.handle || backing.read_only || named.size() == std::size(request.accesses) ||
                std::ranges::find(named, backing.handle, &NativeAdrenoAbiSubmitAccess::handle) != named.end())
                continue;
            request.accesses[request.access_count++] = {backing.handle, 0,
                uint32_t((backing.range.bytes + 4095) >> 12) | NativeAdrenoAccessFlagWrite, 0};
        }

        ImportSync published;
        for (const auto& access : slot.imports) {
            bool already_in_flight = false;
            for (unsigned i = 0; i < pending; ++i) {
                const auto& earlier = slots[(first + i) % slots.size()].imports;
                already_in_flight = std::ranges::find(earlier, access.host, &Submission::Import::host) != earlier.end();
                if (already_in_flight)
                    break;
            }
            if (!already_in_flight)
                published.apply(*access.host, false, compute.publish_ns);
        }
        compute.published_bytes += published.bytes;
        try {
            auto primary = std::span<const uint32_t>(words);
            const auto max_words = std::min<size_t>(max_ib_dwords,
                (arena->max_bo_bytes()) / sizeof(uint32_t));
            auto& [offsets, boundaries, intervals] = recorded;
            auto profile_offsets = offsets;
            const size_t endpoint_words = timing::endpoint_words + boundaries * timing::boundary_words;
            const bool profiled = profile && profile->encode(slot, compute.queue.submitted, *preamble, words,
                synthetic_timing ? 0 : endpoint_words, std::span(profile_offsets).first(boundaries));
            if (profiled)
                primary = profile->encoded;
            if (!synthetic_timing) {
                if (!timing::instrument_endpoints(slot.timestamps->range(), primary,
                        {reinterpret_cast<const uint32_t*>(preamble->data()), preamble->bytes / 4},
                        max_words, timestamp_words, std::span(profiled ? profile_offsets : offsets).first(boundaries)))
                    throw ComputeIBTooLarge("compute timestamps exceed the indirect buffer capacity");
                primary = timestamp_words;
            }
            // Choose the backing only after both encoders select the final stream.
            const size_t bytes = primary.size_bytes();
            if (bytes > slot.command->bytes && (!slot.batch_command || bytes > slot.batch_command->bytes))
                slot.batch_command = arena->allocate(bytes, false, true);
            const auto& command = bytes > slot.command->bytes ? *slot.batch_command : *slot.command;
            std::memcpy(command.data(), primary.data(), bytes);
            request.buffers[request.buffer_count++] = {command.backing->handle, command.range().address,
                                                       bytes | arena->leave_mark()};
            if (profiled)
                retain(*profile->samples);
        } catch (...) {
            release_slot(slot);
            throw;
        }
        if (ib_diagnostics()) {
            if (trace_compute()) {
                unsigned reads = 0, cached = 0, with_cached = 0;
                slot.visit_dispatches([&](const DispatchStorage& dispatch) {
                    if (dispatch.pipeline) {
                        const auto& shader = dispatch.pipeline->shader;
                        reads += std::popcount(shader.bindings & ~shader.writes);
                        cached += std::popcount(shader.isam_bindings);
                        with_cached += shader.isam_bindings != 0;
                    }
                });
                std::fprintf(stderr, "direct-ib tag=%u dispatches=%zu readonly=%u isam=%u cached=%u publish=%zu requests=%u syncs=%u\n",
                             tag, work.size(), reads, cached, with_cached, published.bytes, published.requests, published.operations);
            }
        }
        try {
            pin_slot(slot);
            std::erase(pins, request.buffers[0].handle);
            if (pins.size() > arena->pin_limit())
                throw std::length_error("too many BOs in the PianoA830 compute pin table");
        } catch (...) {
            release_slot(slot);
            throw;
        }

        if (rd_dump_enabled() && piano_direct_rd_enabled()) {
            // An earlier submission can still be writing these same mappings.
            // Acquire it before reading, as Turnip does for full BO captures.
            bool ready;
            try {
                ready = !pending || retire(pending, fence_timeout()) == kIOReturnSuccess;
            } catch (...) {
                release_slot(slot);
                throw;
            }
            try {
                if (ready)
                    dump_rd_submit(slot, tag, request);
                else
                    std::fprintf(stderr, "direct-rd-dump: skipped busy buffers after fence timeout\n");
            } catch (const std::exception& error) {
                // Dump allocation failure must not strand the active slot/job.
                std::fprintf(stderr, "direct-rd-dump: %s\n", error.what());
            }
        }

        publish_to_gpu();
        auto deadline = std::chrono::steady_clock::now() + queue_timeout;
        NativeAdrenoAbiSubmitReply reply{};
        IOReturn status;
        for (;;) {
            try {
                const auto start = diagnostic_clock();
                status = arena->io().submit_job(request, pins, 0, reply);
                compute.submit_ns += diagnostic_clock() - start;
            } catch (...) {
                poison();
                throw;
            }
            if (status != kIOReturnBusy)
                break;

            ++compute.queue.backpressure;
            const auto remaining = deadline - std::chrono::steady_clock::now();
            if (remaining <= 0ns)
                break;
            if (pending) {
                try {
                    if (retire(1, remaining) == kIOReturnTimeout)
                        throw std::system_error(kIOReturnTimeout, std::system_category(),
                                                "PianoA830 queue waited for its oldest fence after Busy");
                    resync_pending();
                } catch (...) {
                    // Busy establishes that this prepared slot was never submitted.
                    release_slot(slot);
                    throw;
                }
            } else {
                std::this_thread::sleep_for(1ms);
            }
        }

        if (!reply.fence && (status == kIOReturnBusy || status == kIOReturnNotResponding ||
                             status == kIOReturnNoMemory || status == kIOReturnUnsupported)) {
            release_slot(slot);
            check(status, "PianoA830 Submit");
        }
        if (status != kIOReturnSuccess || !reply.fence || reply.fence > UINT32_MAX) {
            // A short/error reply can race the doorbell. Hold all references
            // and prevent reuse until the kernel has closed the connection.
            poison();
            check(status, "PianoA830 Submit");
            throw std::runtime_error("PianoA830 Submit returned an invalid fence");
        }

        completion->kernel_fence = reply.fence;
        ++pending;
        ++compute.queue.submitted;
        compute.queue.in_flight = pending;
        compute.queue.peak_in_flight = std::max(compute.queue.peak_in_flight, pending);
        if (synthetic_timing)
            slot.timing->ticks.front().begin = timing::mock_counter_now();
        timing::latest_submission = slot.timing;
        Fence fence(std::move(completion));
        timing::record({fence, slot.timing});
        return fence;
    }

    bool wait(const Fence& fence, std::chrono::nanoseconds timeout)
    {
        std::lock_guard lock(mutex);
        if (!fence || fence.completion_->owner.lock() != arena || timeout < 0ns)
            throw std::invalid_argument("invalid PianoA830 fence or timeout");
        if (fence.completion_->status == FenceStatus::discarded)
            throw std::system_error(NativeAdrenoAbiFenceDiscarded, std::system_category(),
                                    "PianoA830 compute fence discarded by GPU recovery");
        if (fence.completion_->status == FenceStatus::completed)
            return true;
        if (failed)
            throw std::runtime_error("PianoA830 queue is unavailable after a transport error");

        for (unsigned i = 0; i < pending; ++i) {
            if (slots[(first + i) % slots.size()].fence != fence.completion_)
                continue;
            const auto status = retire(i + 1, timeout);
            if (status == NativeAdrenoAbiFenceDiscarded || status == kIOReturnNotResponding)
                throw std::system_error(status, std::system_category(),
                                        status == NativeAdrenoAbiFenceDiscarded ?
                                            "PianoA830 compute fence discarded by GPU recovery" :
                                            "PianoA830 compute fence is not responding during GPU recovery");
            return status == kIOReturnSuccess;
        }
        throw std::logic_error("PianoA830 fence is missing from the submission queue");
    }

    void resync_pending()
    {
        if (failed)
            throw std::runtime_error("PianoA830 queue is unavailable after a transport error");
        if (!recovery_pending)
            return;
        const auto deadline = std::chrono::steady_clock::now() + resync_timeout;
        while (pending) {
            const auto remaining = std::chrono::duration_cast<std::chrono::nanoseconds>(
                deadline - std::chrono::steady_clock::now());
            if (remaining <= 0ns)
                throw std::system_error(kIOReturnTimeout, std::system_category(), "PianoA830 compute fence resync timed out");
            const auto status = retire(1, remaining);
            if (status == kIOReturnNotResponding)
                throw std::system_error(status, std::system_category(), "PianoA830 compute fence is still not responding");
            if (status == kIOReturnTimeout)
                throw std::system_error(kIOReturnTimeout, std::system_category(), "PianoA830 compute fence resync timed out");
        }
    }

    IOReturn wait_fence(const Completion& fence, std::chrono::nanoseconds timeout)
    {
        ++compute.fence_waits;
        const auto start = diagnostic_clock();
        IOReturn status;
        try {
            status = arena->io().send(NativeAdrenoMethodWaitFence,
                                      NativeAdrenoAbiWaitFence{fence.kernel_fence, uint64_t(timeout.count())});
        } catch (...) {
            poison();
            throw;
        }
        const auto duration = diagnostic_clock() - start;
        compute.wait_ns += duration;
        if (duration > compute.longest_wait_ns) {
            compute.longest_wait_ns = duration;
            compute.longest_wait_tag = fence.tag;
        }
        if ((status == kIOReturnTimeout && timeout > 0ns) || status == kIOReturnNotResponding)
            recovery_pending = true;
        if (status != kIOReturnSuccess && status != kIOReturnTimeout && status != kIOReturnNotResponding &&
            status != NativeAdrenoAbiFenceDiscarded) {
            poison();
            check(status, "PianoA830 WaitFence");
        }
        return status;
    }

    IOReturn retire(unsigned count, std::chrono::nanoseconds timeout)
    {
        const auto& last = slots[(first + count - 1) % slots.size()];
        const auto began = std::chrono::steady_clock::now();
        const auto start = diagnostic_clock();
        const auto status = wait_fence(*last.fence, timeout);
        // Capture candidates on a failed blocking wait without the cost
        // of streaming every successful dispatch during a benchmark.
        if (status != kIOReturnSuccess && timeout > 0ns && compute_diagnostics()) {
            for (unsigned i = 0; i < count; ++i) {
                const auto& slot = slots[(first + i) % slots.size()];
                slot.visit_dispatches([&](const DispatchStorage& dispatch) {
                    if (!dispatch.pipeline)
                        return;
                    const auto& shader = dispatch.pipeline->shader;
                    const auto& g = dispatch.groups;
                    std::fprintf(stderr, "direct-pending status=%x fence=%llu tag=%u groups=%u,%u,%u "
                                 "indirect=%u local=%u,%u,%u shared=%u private=%u units=%u entry=%s\n",
                                 unsigned(status), (unsigned long long)slot.fence->kernel_fence, slot.fence->tag,
                                 g[0], g[1], g[2], unsigned(dispatch.indirect),
                                 shader.local[0], shader.local[1], shader.local[2], shader.shared_bytes,
                                 shader.private_item_units * 512u, shader.instruction_units,
                                 dispatch.pipeline->trace_name.c_str());
                });
            }
        }
        if (status == kIOReturnTimeout || status == kIOReturnNotResponding)
            return status;

        acquire_from_gpu();
        unsigned discarded = 0;
        bool own_discarded = false; // Of the queue that waits. Another queue's fence tells its own owner.
        const bool check_prefix = recovery_pending || status == NativeAdrenoAbiFenceDiscarded;
        if (check_prefix)
            recovery_pending = true;
        for (unsigned i = 0; i < count; ++i) {
            const auto& slot = slots[(first + i) % slots.size()];
            uint32_t observed = 0;
            std::memcpy(&observed, slot.writeback->data(), sizeof(observed));
            auto result = status;
            // A tail wait covers a normal FIFO prefix. Recovery can leave
            // individual holes, even when the tail was replayed successfully.
            if (i + 1 < count && (check_prefix || observed != slot.fence->tag)) {
                const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - began);
                const auto remaining = std::max(0ns, timeout - elapsed);
                result = wait_fence(*slot.fence, remaining);
                if (result == kIOReturnTimeout || result == kIOReturnNotResponding) {
                    recovery_pending = true;
                    return result;
                }
                acquire_from_gpu();
                std::memcpy(&observed, slot.writeback->data(), sizeof(observed));
            }
            if (result == NativeAdrenoAbiFenceDiscarded) {
                discarded |= 1u << i;
                own_discarded |= slot.queue == last.queue;
                continue;
            }
            if (observed != slot.fence->tag) {
                poison();
                throw std::runtime_error("PianoA830 fence retired without its compute cache writeback");
            }
        }

        // A wait may cover several IBs. Save both ends before releasing them.
        const auto first_tag = slots[first].fence->tag;
        const auto last_tag = last.fence->tag;
        ImportSync acquired;
        for (unsigned i = 0; i < count; ++i) {
            auto& slot = slots[first];
            const bool dropped = discarded & (1u << i);
            // All completed tags in this prefix are verified. Acquire a
            // shared import once, after its last writer in this prefix. Never
            // defer to a fence outside the prefix (the CPU can resume now).
            for (const auto& access : slot.imports) {
                if (dropped)
                    break;
                if (!access.written)
                    continue;
                bool later_write = false;
                for (unsigned j = 1; j < count - i && !later_write; ++j) {
                    if (discarded & (1u << (i + j)))
                        continue;
                    const auto& later = slots[(first + j) % slots.size()].imports;
                    later_write = std::ranges::any_of(later, [&](const auto& other) {
                        return other.written && other.host == access.host;
                    });
                }
                if (!later_write)
                    acquired.apply(*access.host, true, compute.acquire_ns);
            }
            if (!dropped && slot.timing) {
                auto& record = *slot.timing;
                size_t sample = 0;
                if (synthetic_timing) {
                    const auto begin = std::max(record.ticks.front().begin, synthetic_end);
                    const auto end = std::max(timing::mock_counter_now(), begin);
                    const auto count = std::popcount(record.active);
                    for (size_t logical = 0; logical < record.ticks.size(); ++logical) {
                        if (!(record.active & (1u << logical)))
                            continue;
                        record.ticks[logical] = {begin + (end - begin) * sample / count,
                                                begin + (end - begin) * (sample + 1) / count};
                        ++sample;
                    }
                    synthetic_end = end;
                } else {
                    const auto* endpoints = reinterpret_cast<const timing::SubmitTiming::Ticks*>(slot.timestamps->data());
                    for (size_t logical = 0; logical < record.ticks.size(); ++logical)
                        if (record.active & (1u << logical))
                            record.ticks[logical] = endpoints[sample++];
                }
                record.host_end = mach_absolute_time();
                slot.timing->completed.store(true, std::memory_order_release);
            }
            if (dropped && profile) {
                const auto batch = compute.queue.submitted - pending + i;
                if (batch < profile->batches.size())
                    profile->batches[batch].discarded = true;
            }
            slot.fence->status = dropped ? FenceStatus::discarded : FenceStatus::completed;
            release_slot(slot);
            first = (first + 1) % slots.size();
        }
        compute.acquired_bytes += acquired.bytes;
        if (trace_compute()) {
            if (compute_diagnostics())
                std::fprintf(stderr, "direct-retire count=%u acquire=%zu requests=%u syncs=%u first_tag=%u last_tag=%u wait_ns=%llu\n",
                             count, acquired.bytes, acquired.requests, acquired.operations, first_tag, last_tag,
                             (unsigned long long)(diagnostic_clock() - start));
            else
                std::fprintf(stderr, "direct-retire count=%u acquire=%zu requests=%u syncs=%u\n",
                             count, acquired.bytes, acquired.requests, acquired.operations);
        }
        pending -= count;
        recovery_pending = pending && (recovery_pending || discarded);
        compute.queue.in_flight = pending;
        return own_discarded ? NativeAdrenoAbiFenceDiscarded : kIOReturnSuccess;
    }

    void dump_rd_submit(const Submission& slot, uint32_t tag, const NativeAdrenoSubmitCommands& request) const
    {
        std::array<piano_rd_cmdstream, NativeAdrenoAbiMaxBuffers> streams;
        std::vector<piano_rd_buffer> raw;
        for (unsigned i = 0; i < request.buffer_count; ++i) {
            const auto& ib = request.buffers[i];
            streams[i] = {ib.iova, uint32_t(ib.bytes / sizeof(uint32_t))};
        }
        auto add_range = [&](uint64_t iova, uint64_t bytes, const void* cpu) {
            if (bytes)
                raw.push_back({iova, bytes, cpu});
        };
        auto add_slice = [&](const Slice& slice, uint64_t override_bytes = 0) {
            const uint64_t bytes = override_bytes ? override_bytes : slice.bytes;
            const auto& host = slice.backing->host;
            const void* cpu = host ? reinterpret_cast<const void*>(host->base + host->head)
                                   : slice.backing->cpu ? slice.data() : nullptr;
            add_range(slice.range().address, bytes, cpu);
        };

        const Slice& primary_cmd =
            (slot.batch_command && request.buffers[0].iova == slot.batch_command->range().address)
                ? *slot.batch_command : *slot.command;
        add_slice(primary_cmd, request.buffers[0].bytes & ~uint64_t(NativeAdrenoSubmitBufferLeave));
        add_slice(*preamble);
        add_slice(*slot.writeback);
        if (profile && !profile->capped && !profile->batches.empty() &&
            profile->batches.size() > compute.queue.submitted) {
            const uint64_t sample_bytes = profile->batches.back().timing.points.size() * sizeof(uint64_t);
            const uint64_t sample_offset = profile->used - sample_bytes;
            add_range(profile->samples->range().address + sample_offset, sample_bytes,
                      profile->samples->data() + sample_offset);
        }

        std::string keys;
        auto append_key = [&](const char* item) {
            if (!keys.empty())
                keys.push_back(',');
            keys += item;
        };
        auto append_variant_key = [&](const std::shared_ptr<Program>& p) {
            char hex[17];
            std::snprintf(hex, sizeof(hex), "%016" PRIx64, p->variant_key);
            append_key(hex);
        };

        slot.visit_dispatches([&](const DispatchStorage& dispatch) {
            if (dispatch.pipeline) {
                if (dispatch.partitioned) {
                    if (dispatch.groups[dispatch.pipeline->shader.partition_axis - 1] > 1) {
                        add_slice(*dispatch.pipeline->prefix->code);
                        append_variant_key(dispatch.pipeline->prefix);
                    }
                    add_slice(*dispatch.pipeline->last->code);
                    append_variant_key(dispatch.pipeline->last);
                } else {
                    add_slice(*dispatch.pipeline->code);
                    append_variant_key(dispatch.pipeline);
                }
                if (dispatch.pipeline->shader.uses_air_blob && dispatch.pipeline->blob)
                    add_slice(*dispatch.pipeline->blob);
                if (dispatch.parameters)
                    add_slice(*dispatch.parameters);
                if (dispatch.descriptors && dispatch.pipeline->textures && dispatch.pipeline->textures->heap_entries)
                    add_slice(*dispatch.descriptors);
            } else {
                add_slice(*dispatch.blit_ib);
                append_key("blit");
            }
        });
        for (const auto& held : slot.held)
            add_slice(*held.slice);

        // Mesa cffdump/rddecompiler store buffers in an RB-tree that requires
        // non-overlapping GPU address ranges. Sort and coalesce overlaps.
        std::sort(raw.begin(), raw.end(), [](const piano_rd_buffer& a, const piano_rd_buffer& b) {
            if (a.iova != b.iova)
                return a.iova < b.iova;
            if ((a.data != nullptr) != (b.data != nullptr))
                return a.data != nullptr;
            return a.bytes > b.bytes;
        });
        std::vector<piano_rd_buffer> merged;
        merged.reserve(raw.size());
        for (piano_rd_buffer cur : raw) {
            if (merged.empty()) {
                merged.push_back(cur);
                continue;
            }
            auto& prev = merged.back();
            const uint64_t prev_end = prev.iova + prev.bytes;
            const uint64_t cur_end = cur.iova + cur.bytes;
            if (cur.iova >= prev_end) {
                merged.push_back(cur);
                continue;
            }
            if (cur_end <= prev_end) {
                if (!prev.data && cur.data && cur.iova == prev.iova && cur.bytes == prev.bytes)
                    prev.data = cur.data;
                continue;
            }
            if (prev.data && cur.data &&
                reinterpret_cast<uintptr_t>(cur.data) >= reinterpret_cast<uintptr_t>(prev.data) &&
                reinterpret_cast<uintptr_t>(cur.data) - reinterpret_cast<uintptr_t>(prev.data) ==
                    cur.iova - prev.iova) {
                prev.bytes = cur_end - prev.iova;
            } else {
                const uint64_t trim = prev_end - cur.iova;
                cur.iova = prev_end;
                cur.bytes = cur_end - prev_end;
                if (cur.data)
                    cur.data = static_cast<const std::byte*>(cur.data) + trim;
                merged.push_back(cur);
            }
        }

        char prefix[128];
        std::snprintf(prefix, sizeof(prefix), "direct submit=%" PRIu64 " tag=%u dispatches=%zu keys=",
                      compute.queue.submitted, tag, slot.active);
        const std::string marker = prefix + keys;
        piano_direct_rd_dump_submit(arena->device.chip_id, "piano-direct", marker.c_str(),
                                    merged.data(), merged.size(), streams.data(), request.buffer_count);
    }

    void release_slot(Submission& slot)
    {
        slot.clear();
        arena->end_job();
    }

    void poison()
    {
        failed = true;
        arena->abandon();
    }

    std::shared_ptr<SubmitQueues> submit_queues;
    std::shared_ptr<Arena> arena;
    Backend backend;
    bool synthetic_timing = false;
    uint64_t synthetic_end = 0;
    std::shared_ptr<Slice> preamble;
    // Submission and standalone validation both hold mutex. This scratch
    // stores numbers only, never references to retired resources.
    std::vector<MemoryAccess> accesses;
    BatchHazards hazards;
    std::vector<GpuRange> resident;
    std::vector<RecordsRange> records;
    std::vector<ImageDescriptor> heap;
    std::vector<uint32_t> linear_views;
    std::vector<uint64_t> pins;
    uint64_t serial = 0; // Counts batches, refused ones too: Slice::held_by.
    std::vector<uint32_t> command_words;
    std::vector<uint32_t> timestamp_words;
    // Fixed for the lifetime of this ring. Only an explicitly deeper Metal
    // window needs the extra command, parameter and writeback allocations.
    std::vector<Submission> slots;
    // Scratch is GPU-only after allocation. This engine issues to one
    // ordered BR stream. Each IB ends in a cache clean timestamp and the
    // next preamble waits for idle before programming CS private memory.
    // Keep one high-water allocation per layout across outstanding IBs.
    // Submission::held pins the previous allocation if a later shader grows
    // it. Never clear or recycle a live allocation from the CPU.
    ScratchBuffers queue_scratch;
    std::shared_ptr<LentSlots> lent = std::make_shared<LentSlots>(arena);
    std::unique_ptr<AbandonedOwners> abandonment;
    std::unique_ptr<GpuProfile> profile;
    std::atomic<PreparedBatch*> spare_batch{nullptr}; // Not under mutex: see prepare().
    mutable std::mutex mutex;
    ComputeStats compute{};
    unsigned first = 0;
    unsigned pending = 0;
    uint32_t next_tag = 1;
    bool failed = false;
    bool recovery_pending = false;
};

} // namespace piano::a830::detail

namespace piano::a830 {

Buffer::Buffer(std::shared_ptr<detail::Slice> slice) : slice_(std::move(slice)) {}

std::span<std::byte> Buffer::contents() const
{
    return slice_ && slice_->backing->cpu ? std::span(slice_->data(), slice_->bytes) : std::span<std::byte>{};
}

size_t Buffer::size() const { return slice_ ? slice_->bytes : 0; }

uint64_t Buffer::gpu_address() const { return slice_ ? slice_->range().address : 0; }

Buffer Buffer::borrowed_view(size_t offset, size_t length, std::shared_ptr<const void> lease) const
{
    if (!slice_ || !slice_->borrowed || slice_->backing->imported || !lease ||
        !length || offset % 4 || offset > size() || length > size() - offset)
        throw std::invalid_argument("invalid borrowed heap buffer range");
    auto view = std::make_shared<detail::Slice>(slice_, offset, length);
    view->owner = std::move(lease);
    return Buffer(std::move(view));
}

Buffer Heap::new_buffer(size_t offset, size_t length) const
{
    if (!length || offset % 4 || offset > size() || length > size() - offset)
        throw std::invalid_argument("invalid compute heap buffer range");
    return Buffer(std::make_shared<detail::Slice>(backing_.slice_, offset, length));
}

Texture2D::Texture2D(Buffer buffer, std::shared_ptr<const detail::ImageLayout> layout)
    : buffer_(std::move(buffer)), layout_(std::move(layout)) {}

std::span<std::byte> Texture2D::contents() const
{
    const auto bytes = buffer_.contents();
    return layout_ && !bytes.empty() ? bytes.first(layout_->layout.size) : std::span<std::byte>{};
}

bool Texture2D::linearize_xr() const
{
    if (!layout_ || (format() != PixelFormat::bgr10_xr_srgb && format() != PixelFormat::bgra10_xr_srgb))
        return false;
    if (layout_->root && layout_->root->spec().type == tex::TextureType::buffer)
        return false; // Typed loads have no filter.
    return layout_->xr_source || !contents().empty();
}

uint32_t Texture2D::width() const { return layout_ ? layout_->layout.width0 : 0; }
uint32_t Texture2D::height() const { return layout_ ? layout_->layout.height0 : 0; }
uint32_t Texture2D::row_bytes() const { return layout_ ? layout_->layout.pitch0 : 0; }
PixelFormat Texture2D::format() const { return layout_ ? layout_->format : PixelFormat::rgba8_unorm; }

Pipeline::Pipeline(std::shared_ptr<detail::Program> program) : program_(std::move(program)) {}

Size Pipeline::threads_per_threadgroup() const
{
    if (!program_)
        return {};
    if (program_->metal_local)
        return *program_->metal_local;
    const auto& local = program_->shader.local;
    return {local[0], local[1], local[2]};
}

unsigned Pipeline::thread_execution_width() const
{
    return program_ ? program_->shader.subgroup_size : 0;
}

size_t Pipeline::binary_bytes() const { return program_ ? program_->shader.binary_bytes : 0; }

size_t Pipeline::shared_memory_bytes() const { return program_ ? program_->shader.shared_bytes : 0; }

uint32_t Pipeline::buffer_mask() const
{
    return program_ ? program_->shader.bindings | program_->shader.blas_slots | program_->shader.tlas_slots : 0;
}

bool Pipeline::uses_texture(unsigned index) const
{
    return program_ && program_->textures &&
           std::ranges::any_of(program_->textures->descriptors, [index](const auto& d) {
               return d.texture_slot == index && (d.flags & (PIANO_DIRECT_TEX_STORAGE | PIANO_DIRECT_TEX_SAMPLED));
           });
}

bool Pipeline::uses_sampler(unsigned index) const
{
    return program_ && program_->textures &&
           std::ranges::any_of(program_->textures->descriptors, [index](const auto& d) {
               return d.sampler_slot == index && (d.flags & PIANO_DIRECT_TEX_SAMPLER);
           });
}

bool Pipeline::uses_argument_table(unsigned table) const
{
    return table < PIANO_DIRECT_LOOKUP_COUNT && program_ && program_->textures &&
           (program_->textures->lookups & (1u << table));
}

bool Pipeline::writes_argument_images() const
{
    constexpr auto wanted = PIANO_DIRECT_TEX_HEAP | PIANO_DIRECT_TEX_WRITE;
    return program_ && program_->textures && std::ranges::any_of(program_->textures->descriptors, [](const auto& d) {
        return (d.flags & wanted) == wanted;
    });
}

bool Pipeline::uses_physical_addresses() const { return program_ && program_->shader.physical_spirv; }

bool Pipeline::uses_ray_intersection() const { return program_ && program_->shader.uses_ray_intersection; }

Fence::Fence(std::shared_ptr<detail::Completion> completion) : completion_(std::move(completion)) {}

Engine::Engine(detail::OwnTransport own)
    : Engine(std::make_unique<detail::EngineState>(std::move(own.io), own.backend)) {}

Engine::Engine(mach_port_t connection, IovaWindow aperture)
    : Engine(std::make_unique<detail::EngineState>(detail::borrow_iokit(connection),
                                                   Backend::iokit, aperture)) {}

Engine::Engine(SharedTransport transport, IovaWindow aperture)
    : Engine(std::make_unique<detail::EngineState>(detail::make_callbacks(std::move(transport)),
                                                   Backend::iokit, aperture)) {}

Engine::Engine(std::shared_ptr<detail::Transport> transport, IovaWindow aperture)
    : Engine(std::make_unique<detail::EngineState>(std::move(transport), Backend::iokit, aperture)) {}

Engine::Engine(std::unique_ptr<detail::EngineState> state) : state_(std::move(state)) {}
Engine::~Engine() = default;

InlineBytes Engine::copy_inline(std::span<const std::byte> bytes)
{
    InlineBytes copy;
    copy.slice_ = state_->arena->allocate(bytes.size());
    // The caller's bytes can be Device memory; the slice is driver memory.
    copy_from_mapped(copy.slice_->data(), bytes.data(), bytes.size());
    return copy;
}

InlineBytes Engine::copy_inline_ordinary(std::span<const std::byte> bytes)
{
    InlineBytes copy;
    copy.slice_ = state_->arena->allocate(bytes.size());
    copy_ordinary(copy.slice_->data(), bytes.data(), bytes.size());
    return copy;
}

Buffer Engine::allocate(size_t bytes) { return Buffer(state_->arena->allocate(bytes)); }
Heap Engine::allocate_heap(size_t bytes) { return Heap(Buffer(state_->arena->allocate(bytes, true))); }
Buffer Engine::import_host_buffer(void* bytes, size_t length, bool read_only)
{
    return Buffer(state_->arena->import(bytes, length, read_only));
}

Buffer Engine::borrow_buffer(uint64_t address, size_t bytes, std::shared_ptr<const void> owner,
                             bool read_only)
{
    return borrow_mapped_buffer(address, bytes, std::move(owner), nullptr, read_only);
}

Buffer Engine::borrow_mapped_buffer(uint64_t address, size_t bytes, std::shared_ptr<const void> owner,
                                   void* imported_pages, bool read_only)
{
    std::shared_ptr<detail::HostImport> host;
    if (imported_pages) {
        host = std::make_shared<detail::HostImport>(imported_pages, bytes, state_->arena->max_bo_bytes(),
            state_->arena->device.flags & NativeAdrenoDeviceCachedCoherent);
        if (host->staging)
            throw std::invalid_argument("borrowed noncoherent sub-line import needs its mapping owner");
    }
    return borrow_host_buffer(address, bytes, std::move(owner), std::move(host), read_only);
}

Buffer Engine::borrow_host_buffer(uint64_t address, size_t bytes, std::shared_ptr<const void> owner,
                                 std::shared_ptr<detail::HostImport> host, bool read_only, uint64_t handle)
{
    const detail::GpuRange range{address, bytes};
    if (!bytes || !owner || (host && host->bytes != bytes) || !state_->arena->contains_legacy(range, bool(host)))
        throw std::invalid_argument("borrowed binding is outside the shared IOVA window");
    auto slice = std::make_shared<detail::Slice>(state_->arena, range, std::move(owner), read_only);
    slice->backing->handle = handle;
    if (host) {
        slice->backing->imported = true;
        slice->backing->cpu = reinterpret_cast<uintptr_t>(host->logical);
        slice->backing->host = std::move(host);
    }
    return Buffer(std::move(slice));
}

Texture2D Engine::borrow_texture_2d(PixelFormat format, const NativeAdrenoDirectImage& image,
                                    std::shared_ptr<const void> owner)
{
    return borrow_texture_2d(format, image,
                             borrow_buffer(image.address, image.bytes, std::move(owner), !image.writable));
}

Texture2D Engine::borrow_texture_2d(PixelFormat format, const NativeAdrenoDirectImage& image,
                                    Buffer buffer, const tex::TextureLayout* root, const std::byte* mapped)
{
    static_assert(NativeAdrenoDirectDescriptorWords == FDL6_TEX_CONST_DWORDS);
    auto layout = std::make_shared<detail::ImageLayout>();
    layout->format = format;
    layout->layout.width0 = image.width;
    layout->layout.height0 = image.height;
    layout->layout.pitch0 = image.row_bytes;
    // Gen8 NUM_MIP_LEVELS is relative to the view. Typed buffers have one level.
    layout->layout.mip_levels = ((image.sampled[1] >> 17) & 7) == 4 ? 1 : 1 + (image.sampled[6] >> 28);
    layout->layout.size = image.bytes;
    layout->xr_source = mapped;
    if (root && (layout->layout.mip_levels > 1 || tex::xr_srgb(root->spec().format)))
        layout->root = std::make_shared<const tex::TextureLayout>(root->bounded(image.bytes));
    auto& descriptors = layout->borrowed_descriptors.emplace();
    std::ranges::copy(image.sampled, descriptors[0].begin());
    std::ranges::copy(image.storage, descriptors[1].begin());
    if (buffer.gpu_address() != image.address || buffer.size() < image.bytes)
        throw std::invalid_argument("texture descriptor exceeds its borrowed buffer");
    return Texture2D(std::move(buffer), std::move(layout));
}

Texture2D Engine::allocate_texture_2d(PixelFormat format, uint32_t width, uint32_t height)
{
    auto layout = detail::image_layout(chip_id(), format, width, height, 0, state_->arena->max_bo_bytes());
    auto buffer = allocate(layout->layout.size);
    return Texture2D(std::move(buffer), std::move(layout));
}

Texture2D Engine::import_texture_2d(PixelFormat format, uint32_t width, uint32_t height,
                                    void* bytes, size_t length, uint32_t row_bytes, bool read_only)
{
    auto layout = detail::image_layout(chip_id(), format, width, height, row_bytes, state_->arena->max_bo_bytes());
    if (length < layout->layout.size)
        throw std::invalid_argument("host pages are shorter than the compute texture layout");
    Buffer buffer(state_->arena->import(bytes, length, read_only, true));
    return Texture2D(std::move(buffer), std::move(layout));
}

Pipeline Engine::compile(std::span<const uint32_t> spirv, std::string_view entry)
{
    if (entry.empty() || entry.find('\0') != std::string_view::npos)
        throw std::invalid_argument("invalid compute entry point");
    const std::string name(entry);
    return compile_program(std::make_shared<detail::Program>(), spirv, name.c_str());
}

Pipeline Engine::compile_program(std::shared_ptr<detail::Program> program,
                                 std::span<const uint32_t> spirv, const char* entry,
                                 const piano_direct_air_abi* abi)
{
    const char* error = nullptr;
    // The Metal function name rides along for the MPS GEMM recognition; a
    // threadgroup-length variant has no air of its own but shares its source's.
    const auto air = program->air ? program->air : program->specialized_source.lock();
    const char* metal_entry = air ? air->metal_entry.c_str() : nullptr;
    if (!state_->compile_native(program, spirv, entry, metal_entry, abi, UINT32_MAX, &error))
        throw std::runtime_error(error);
    state_->compile_partitions(*program, spirv, entry, metal_entry, abi, UINT32_MAX);
    if (program->shader.isam_bindings) {
        auto fallback = std::make_shared<detail::Program>();
        fallback->trace_name = program->trace_name;
        fallback->blob = program->blob;
        fallback->textures = program->textures;
        fallback->metal_local = program->metal_local;
        if (!state_->compile_native(fallback, spirv, entry, metal_entry, abi, 0, &error))
            throw std::runtime_error(error);
        state_->compile_partitions(*fallback, spirv, entry, metal_entry, abi, 0);
        program->global_storage = std::move(fallback);
    }
    return Pipeline(std::move(program));
}

Pipeline Engine::compile_air(std::span<const std::byte> air, std::string_view entry, Size threads,
                             std::vector<uint32_t>* translated_spirv)
{
    return compile_air(air, entry, threads, std::span<const FunctionConstant>{}, translated_spirv);
}

Pipeline Engine::compile_air(std::span<const std::byte> air, std::string_view entry, Size threads,
                             std::span<const FunctionConstant> constants,
                             std::vector<uint32_t>* translated_spirv)
{
    return compile_linked_air(air, entry, threads, constants, {}, translated_spirv);
}

uint32_t function_word(std::span<const LinkedAirFunction> linked, const LinkedAirFunction& candidate)
{
    const AirInput input(candidate.air, candidate.entry, {}, linked);
    const AirInput target(candidate.air, candidate.entry, {}, {&candidate, 1});
    return piano_direct_function_word(input.links.data(), input.links.size(), target.links.data());
}

// A kernel's record is its three limits, an object or mesh function's the whole structure.
static constexpr size_t kernel_info_bytes = 3 * sizeof(uint32_t);
static std::optional<ComputePipelineInfo> compute_info_of(std::span<const std::byte> record)
{
    ComputePipelineInfo info{};
    static_assert(sizeof(info) == 9 * sizeof(uint32_t));
    if (record.size() != kernel_info_bytes && record.size() != sizeof(info))
        return std::nullopt;
    std::memcpy(&info, record.data(), record.size());
    return info;
}

ComputePipelineInfo Engine::linked_air_info(std::span<const std::byte> air, std::string_view entry,
                                            std::span<const FunctionConstant> constants,
                                            std::span<const LinkedAirFunction> linked, uint32_t max_threads) const
{
    return linked_air_info(air, entry, constants, linked, max_threads, {});
}

ComputePipelineInfo Engine::linked_air_info(std::span<const std::byte> air, std::string_view entry,
                                            std::span<const FunctionConstant> constants,
                                            std::span<const LinkedAirFunction> linked, uint32_t max_threads,
                                            const DirectShaderArchiveAccess& archive,
                                            const DirectShaderKeySeedSlot* seed_slot) const
{
    const AirInput input(air, entry, constants, linked);
    const auto caps = piano_direct_compute_capabilities(chip_id());
    // The Metal pipeline limits query compiles an unspecialized AIR pipeline
    // even when the app hasn't dispatched it yet. Cache that step separately.
    const bool raytracing = supports_raytracing();
    const std::string_view build_tag = "info:" PIANO_DIRECT_BUILD_TAG;
    // The AIR-bytes owner may store this site's prefix+source SHA-256 state.
    // make_direct_shader_key verifies its identity and falls back to the full
    // hash when it does not match, so the key never depends on the slot.
    std::optional<DirectShaderKeySeed> seed;
    if (seed_slot && seed_slot->fetch && seed_slot->owner) {
        size_t length = 0;
        const unsigned char* stored = seed_slot->fetch(seed_slot->owner, air, build_tag, chip_id(),
                                                       state_->arena->device.uche_trap_base, &length);
        if (stored && length)
            seed = parse_direct_shader_key_seed(std::span(stored, length));
    }
    const auto key = *make_direct_shader_key({
        .chip_id = chip_id(), .uche_trap = state_->arena->device.uche_trap_base,
        .build_tag = build_tag, .source = air, .entry = entry,
        .caps = caps, .max_threads = max_threads, .constants = input.values, .links = input.links,
        .raytracing = raytracing}, seed ? &*seed : nullptr);
    if (archive.find) {
        const auto archived = archive.find(key);
        if (!archived)
            throw std::runtime_error("Direct compute binary archive miss");
        const auto limits = compute_info_of(archived->binary());
        if (!limits)
            throw std::runtime_error("Direct compute binary archive artifact is unavailable");
        return *limits;
    }
    std::lock_guard lock(state_->flights[key.bytes[0] % state_->flights.size()]);
    if (auto hit = state_->lookup(key)) {
        if (const auto known = compute_info_of(hit->binary())) {
            if (archive.recorded)
                *archive.recorded = {key, hit};
            return *known;
        }
    }
    piano_direct_compute_info info{};
    char error[2048]{};
    if (piano_direct_linked_air_info(reinterpret_cast<const uint8_t*>(air.data()), air.size(),
                                     input.name.c_str(), raytracing,
                                     input.values.data(), input.values.size(), input.links.data(), input.links.size(),
                                     max_threads, caps, &info, error, sizeof(error)))
        throw std::runtime_error(error);
    ComputePipelineInfo result{info.static_threadgroup_bytes, info.max_total_threads, info.thread_execution_width,
                               info.payload_bytes, info.payload_words,
                               info.group_words, info.vertices, info.primitives, info.corners};
    const bool mesh = info.payload_bytes || info.payload_words || info.group_words;
    artifact::store_payload(state_->shaders, key, std::as_writable_bytes(std::span(&result, 1))
                                                      .first(mesh ? sizeof(result) : kernel_info_bytes));
    if (archive.recorded) {
        *archive.recorded = {key, state_->shaders.load(key)};
        if (!archive.recorded->shader)
            throw std::runtime_error("Direct compute binary archive artifact could not be cached");
    }
    return result;
}

uint32_t Engine::max_threadgroup_memory_length() const
{
    return piano_direct_compute_capabilities(chip_id()).shared_bytes;
}

static uint32_t total_threads(Size local)
{
    return local[0] * local[1] * local[2];
}

static void check_air_workgroup(const detail::Program& program, const detail::AirSource& source, Size local)
{
    const Size physical = source.local_size_multiple > 1 ? Size{total_threads(local), 1, 1} : local;
    const auto& compiled = program.shader.local;
    if (physical != Size{compiled[0], compiled[1], compiled[2]})
        throw std::runtime_error("translated AIR workgroup shape differs from the requested shape");
}

Pipeline Engine::compile_linked_air(std::span<const std::byte> air, std::string_view entry, Size threads,
                                    std::span<const FunctionConstant> constants,
                                    std::span<const LinkedAirFunction> linked,
                                    std::vector<uint32_t>* translated_spirv, bool allow_native_subgroups)
{
    const AirInput input(air, entry, constants, linked);
    auto program = std::make_shared<detail::Program>();
    if (detail::trace_compute() || detail::compute_diagnostics() || detail::dump_isa_enabled())
        program->trace_name = input.name;
    program->metal_local = threads;
    program->air = std::make_shared<detail::AirSource>();
    struct Translation {
        Engine& engine;
        detail::Program& program;
        std::exception_ptr exception;
    } translation{*this, *program};
    auto consume = +[](void* context, const uint32_t* words, size_t count, const char* name,
                       const piano_direct_air_abi* abi) -> int {
        auto& result = *static_cast<Translation*>(context);
        auto& source = *result.program.air;
        try {
            source.spirv.assign(words, words + count);
            source.entry = name;
            if (abi->spec_count)
                source.specs.assign(abi->specs, abi->specs + abi->spec_count);
            if (abi->rt_count)
                source.rt_slots.assign(abi->rt_slots, abi->rt_slots + abi->rt_count);
            source.abi = *abi;
            source.abi.rt_slots = source.rt_slots.data();
            source.abi.blob = nullptr;
            source.abi.specs = source.specs.data();
            if (abi->descriptor_count || abi->push_word_count) {
                auto textures = std::make_shared<detail::TextureInterface>();
                if (abi->descriptor_count) {
                    textures->descriptors.assign(abi->descriptors, abi->descriptors + abi->descriptor_count);
                    for (const auto& d : textures->descriptors) {
                        if (d.flags == PIANO_DIRECT_LOOKUP) {
                            if (d.heap_index >= PIANO_DIRECT_LOOKUP_COUNT)
                                throw std::invalid_argument("invalid AIR resource lookup");
                            textures->lookups |= 1u << d.heap_index;
                            continue;
                        }
                        // A twinned sampler's linear twin takes the slot after it (PIANO_DIRECT_TEX_LINEAR_TWIN).
                        const bool twin = d.flags & PIANO_DIRECT_TEX_LINEAR_TWIN;
                        textures->linear_twins |= twin;
                        if (d.flags & PIANO_DIRECT_TEX_HEAP)
                            textures->heap_stride += 1 + twin;
                        const bool combined = (d.flags & PIANO_DIRECT_TEX_SAMPLED) &&
                                              (d.flags & PIANO_DIRECT_TEX_SAMPLER);
                        textures->heap_entries = std::max(textures->heap_entries,
                            size_t(d.heap_index) + std::max(d.storage_levels, 1u) + combined + twin);
                    }
                }
                if (abi->push_word_count)
                    textures->push_words.assign(abi->push_words, abi->push_words + abi->push_word_count);
                source.abi.descriptors = textures->descriptors.data();
                source.abi.push_words = textures->push_words.data();
                result.program.textures = std::move(textures);
            }
            if (abi->blob_bytes) {
                if (abi->blob_bytes > UINT32_MAX - 15)
                    throw std::invalid_argument("Metal constant blob exceeds the BO size limit");
                auto blob = result.engine.allocate((abi->blob_bytes + 15) & ~size_t(15));
                std::memcpy(blob.contents().data(), abi->blob, abi->blob_bytes);
                result.program.blob = std::move(blob.slice_);
                source.abi.blob = reinterpret_cast<const uint8_t*>(result.program.blob->data());
            }
        } catch (...) {
            result.exception = std::current_exception();
            return -1;
        }
        return 0;
    };
    char error[2048]{};
    auto caps = piano_direct_compute_capabilities(chip_id());
    if (!allow_native_subgroups)
        caps.native_subgroup_size = 0;
    const bool raytracing = supports_raytracing();
    const auto key = *make_direct_shader_key({
        .chip_id = chip_id(), .uche_trap = state_->arena->device.uche_trap_base,
        .build_tag = "air:" PIANO_DIRECT_BUILD_TAG, .source = air, .entry = entry,
        .local_size = threads, .caps = caps, .constants = input.values, .links = input.links,
        .raytracing = raytracing});
    {
        std::lock_guard lock(state_->flights[key.bytes[0] % state_->flights.size()]);
        bool restored = false;
        if (auto hit = state_->lookup(key)) {
            try {
                restored = artifact::restore_translation(*hit, consume, &translation);
            } catch (const std::runtime_error&) {
                // A malformed artifact is a miss. Recover from the original AIR.
            }
            if (translation.exception)
                std::rethrow_exception(translation.exception);
        }
        if (!restored) {
            if (piano_direct_translate_linked_air(reinterpret_cast<const uint8_t*>(air.data()), air.size(),
                    input.name.c_str(), threads.data(), raytracing,
                    input.values.data(), input.values.size(), input.links.data(), input.links.size(),
                    caps, consume, &translation, error, sizeof(error))) {
                if (translation.exception)
                    std::rethrow_exception(translation.exception);
                throw std::runtime_error(error);
            }
            const auto& source = *program->air;
            try {
                artifact::store_translation(state_->shaders, key, source.spirv, source.entry.c_str(), source.abi);
            } catch (const std::length_error&) {
                // Oversized translations can still use the native cache.
            }
        }
    }
    auto& source = *program->air;
    source.metal_entry = input.name;
    if (std::ranges::any_of(source.specs, [](const auto& spec) { return spec.kind == PIANO_DIRECT_SPEC_FLAT_LOCAL; }))
        source.local_size_multiple = caps.native_subgroup_size;
    if (translated_spirv)
        *translated_spirv = source.spirv;
    Pipeline pipeline = compile_program(std::move(program), source.spirv, source.entry.c_str(), &source.abi);
    check_air_workgroup(*pipeline.program_, source, threads);
    if (detail::trace_compute()) {
        const auto& shader = pipeline.program_->shader;
        uint32_t storage = 0;
        for (unsigned i = 0; i < buffer_slots; ++i)
            if (source.abi.storage_bindings[i])
                storage |= 1u << i;
        std::fprintf(stderr, "direct-pipeline bindings=%x writes=%x storage=%x isam=%x local=%u,%u,%u entry=%s\n",
                     shader.bindings, shader.writes, storage, shader.isam_bindings,
                     threads[0], threads[1], threads[2], input.name.c_str());
    }
    return pipeline;
}

Pipeline Engine::variant(const Pipeline& pipeline, Size local, bool regional,
                         const detail::ResourceBindings& resources)
{
    if (!pipeline || pipeline.program_->code->arena != state_->arena)
        throw std::invalid_argument("pipeline belongs to a different PianoA830 connection");
    auto source = pipeline.program_->air;
    if (!source) {
        if (local != pipeline.threads_per_threadgroup() || regional)
            throw std::invalid_argument("remainder groups require Metal AIR specialization");
        return pipeline;
    }
    if (total_threads(local) % source->local_size_multiple)
        throw std::invalid_argument("native subgroup pipeline requires complete waves");

    detail::VariantKey key{local, regional};
    uint32_t seen = 0;
    for (const auto& arg : resources.bound.threadgroup) {
        if (arg.index >= buffer_slots || (seen & (1u << arg.index)))
            throw std::invalid_argument("duplicate or out-of-range threadgroup memory slot");
        seen |= 1u << arg.index;
        if (!(source->abi.threadgroup_mask & (1u << arg.index)))
            continue;
        if (arg.length > UINT32_MAX - 15)
            throw std::invalid_argument("threadgroup memory exceeds the AIR specialization field");
        const size_t aligned = (arg.length + 15) & ~size_t(15);
        key.threadgroup[arg.index] = uint32_t(aligned);
    }
    // The NIR compiler checks the specialized shared-memory layout, including
    // static objects and alignment. Requested slots can disappear after folding.
    for (const auto& spec : source->specs) {
        if (spec.kind == PIANO_DIRECT_SPEC_TEXTURE_ALPHA)
            key.resource_values.push_back(resources.alpha(spec.index));
        if (spec.kind == PIANO_DIRECT_SPEC_SAMPLER_STATE)
            key.resource_values.push_back(piano_direct_sampler_state(resources.sampler_state(spec.index), spec.mask));
    }
    const auto imageblock = std::ranges::find_if(source->specs, [](const auto& spec) {
        return spec.kind == PIANO_DIRECT_SPEC_IMAGEBLOCK_WIDTH || spec.kind == PIANO_DIRECT_SPEC_IMAGEBLOCK_HEIGHT;
    });
    if (imageblock != source->specs.end()) {
        const auto [width, height] = resources.bound.imageblock;
        const auto cellBytes = imageblock->index;
        if (!width || !height || width > UINT16_MAX || height > UINT16_MAX || !cellBytes ||
            uint64_t(width) * height > max_threadgroup_memory_length() / cellBytes)
            throw std::invalid_argument("Direct imageblock shape exceeds available shared storage or has no cells");
        key.imageblock = {uint32_t(width), uint32_t(height)};
    }
    if (std::ranges::any_of(source->specs, [](const auto& spec) {
            return spec.kind == PIANO_DIRECT_SPEC_RENDER_AREA_WIDTH || spec.kind == PIANO_DIRECT_SPEC_RENDER_AREA_HEIGHT;
        })) {
        const auto [width, height] = resources.bound.render_area;
        if (!width || !height || width > UINT16_MAX || height > UINT16_MAX)
            throw std::invalid_argument("Direct tile dispatch has no render area");
        key.render_area = {uint32_t(width), uint32_t(height)};
    }
    // Only the descriptors used by this entry affect specialization. The
    // original translator ABI remains immutable for subsequent dispatches.
    for (uint32_t i = 0; i < source->abi.descriptor_count; ++i) {
        const auto& desc = source->abi.descriptors[i];
        if ((desc.flags & PIANO_DIRECT_TEX_HEAP) || !(desc.flags & (PIANO_DIRECT_TEX_SAMPLED | PIANO_DIRECT_TEX_STORAGE)))
            continue;
        const auto* texture = resources.texture(desc.texture_slot);
        if (!texture)
            continue;
        const auto format = texture->format();
        const bool srgb = format == PixelFormat::bgr10_xr_srgb || format == PixelFormat::bgra10_xr_srgb;
        if (!srgb && format != PixelFormat::bgr10_xr && format != PixelFormat::bgra10_xr)
            continue;
        if (desc.flags & PIANO_DIRECT_TEX_WRITE)
            throw std::invalid_argument("XR10 storage writes require encoding");
        if ((desc.flags & PIANO_DIRECT_TEX_SAMPLED) && texture->linearize_xr())
            continue; // The sampler sees RGBA16Float, including for trilinear filtering.
        const bool narrow = format == PixelFormat::bgr10_xr || format == PixelFormat::bgr10_xr_srgb;
        key.xr_descriptors.emplace_back(i, (narrow ? PIANO_DIRECT_TEX_BGR_XR : PIANO_DIRECT_TEX_BGRA_XR) |
                                          (srgb ? PIANO_DIRECT_TEX_XR_SRGB : 0));
    }
    if (!regional && key.xr_descriptors.empty() && !key.imageblock[0] && !key.render_area[0] && local == pipeline.threads_per_threadgroup() &&
        std::ranges::all_of(key.threadgroup, [](uint32_t bytes) { return !bytes; }) &&
        std::ranges::all_of(key.resource_values, [](uint32_t value) { return !value; }))
        return pipeline;

    std::lock_guard lock(source->mutex);
    if (const auto existing = source->variants.find(key); existing != source->variants.end())
        return Pipeline(existing->second);

    auto specs = source->specs;
    size_t resource = 0;
    for (auto& spec : specs) {
        switch (spec.kind) {
        case PIANO_DIRECT_SPEC_LOCAL_X:
        case PIANO_DIRECT_SPEC_LOCAL_Y:
        case PIANO_DIRECT_SPEC_LOCAL_Z:
            spec.value = local[spec.kind - PIANO_DIRECT_SPEC_LOCAL_X];
            break;
        case PIANO_DIRECT_SPEC_FLAT_LOCAL:
            spec.value = local[0] * local[1] * local[2];
            break;
        case PIANO_DIRECT_SPEC_REGION:
            spec.value = regional;
            break;
        case PIANO_DIRECT_SPEC_THREADGROUP_LENGTH:
            spec.value = key.threadgroup.at(spec.index);
            break;
        case PIANO_DIRECT_SPEC_TEXTURE_ALPHA:
        case PIANO_DIRECT_SPEC_SAMPLER_STATE:
            spec.value = key.resource_values.at(resource++);
            break;
        case PIANO_DIRECT_SPEC_IMAGEBLOCK_WIDTH:
        case PIANO_DIRECT_SPEC_IMAGEBLOCK_HEIGHT:
            spec.value = key.imageblock[spec.kind - PIANO_DIRECT_SPEC_IMAGEBLOCK_WIDTH];
            break;
        case PIANO_DIRECT_SPEC_RENDER_AREA_WIDTH:
        case PIANO_DIRECT_SPEC_RENDER_AREA_HEIGHT:
            spec.value = key.render_area[spec.kind - PIANO_DIRECT_SPEC_RENDER_AREA_WIDTH];
            break;
        }
    }

    auto abi = source->abi;
    abi.specs = specs.data();
    auto program = std::make_shared<detail::Program>();
    program->trace_name = pipeline.program_->trace_name;
    program->specialized_source = source;
    program->specialized_specs = specs;
    program->metal_local = local;
    program->blob = pipeline.program_->blob;
    program->textures = pipeline.program_->textures;
    if (!key.xr_descriptors.empty()) {
        auto textures = std::make_shared<detail::TextureInterface>(*program->textures);
        for (const auto& [index, flag] : key.xr_descriptors)
            textures->descriptors.at(index).flags |= flag;
        abi.descriptors = textures->descriptors.data();
        program->textures = std::move(textures);
    }
    auto compiled = compile_program(std::move(program), source->spirv, source->entry.c_str(), &abi);
    check_air_workgroup(*compiled.program_, *source, local);
    if (source->variants.size() >= 32)
        source->variants.erase(source->variants.begin());
    source->variants.emplace(key, compiled.program_);
    return compiled;
}

Fence Engine::dispatch(const Pipeline& pipeline, std::span<const Binding> bindings, Size groups,
                       DispatchResources resources)
{
    return state_->submit(*this, {pipeline, bindings, groups, resources});
}

Fence Engine::dispatch_indirect(const Pipeline& pipeline, std::span<const Binding> bindings,
                                const Buffer& indirect_buffer, size_t indirect_offset,
                                DispatchResources resources)
{
    return state_->submit(*this, {pipeline, bindings, {}, resources, &indirect_buffer, indirect_offset});
}

void Engine::prepare_regions(std::vector<detail::DispatchWork>& work, const Pipeline& pipeline,
                             std::span<const Binding> bindings, Size grid,
                             const detail::ResourceBindings& bound)
{
    if (!pipeline || pipeline.program_->code->arena != state_->arena)
        throw std::invalid_argument("pipeline belongs to a different PianoA830 connection");
    if (std::ranges::find(grid, 0u) != grid.end())
        return;
    const auto nominal = pipeline.threads_per_threadgroup();
    Size full{}, tail{};
    for (unsigned axis = 0; axis < 3; ++axis) {
        full[axis] = grid[axis] / nominal[axis];
        tail[axis] = grid[axis] % nominal[axis];
    }
    if (tail == Size{}) {
        work.push_back({variant(pipeline, nominal, false, bound), bindings, full, &bound});
        return;
    }

    // AIR specializes LocalSize and simdgroup scratch for each rectangular
    // region. NDRANGE describes that physical box, and the AIR region record
    // restores the logical grid and base. A masked nominal workgroup would
    // leave the shader's barrier and simdgroup lowering using the wrong size.
    for (unsigned mask = 0; mask < 8; ++mask) {
        Size groups = full, local = nominal, base{};
        for (unsigned axis = 0; axis < 3; ++axis) {
            if (mask & (1u << axis)) {
                groups[axis] = tail[axis] ? 1 : 0;
                local[axis] = tail[axis];
                base[axis] = full[axis];
            }
        }
        if (std::ranges::find(groups, 0u) == groups.end())
            work.push_back({variant(pipeline, local, true, bound), bindings, groups, &bound,
                            nullptr, 0, detail::DispatchRegion{base, grid, nominal}});
    }
}

Fence Engine::dispatch_threads(const Pipeline& pipeline, std::span<const Binding> bindings, Size grid,
                               DispatchResources resources, Fence* accepted)
{
    auto fence = state_->submit(*this, {pipeline, bindings, grid, resources, nullptr, 0, true});
    if (accepted)
        *accepted = fence;
    return fence;
}

void Engine::validate(const Batch::Dispatch& dispatch)
{
    const auto batch = state_->prepare(1, 0);
    state_->append(*this, *batch, detail::view(dispatch));
    std::lock_guard lock(state_->mutex);
    detail::Submission slot;
    slot.dispatches.front().parameters = state_->arena->allocate(detail::parameter_bytes);
    slot.writeback = state_->arena->allocate(sizeof(uint32_t));
    std::vector<uint32_t> words;
    HandleTables<std::shared_ptr<detail::Slice>> handle_tables;
    for (const auto& item : batch->work) {
        words.clear();
        slot.serial = ++state_->serial;
        slot.held.clear();
        detail::ComputeState state;
        state_->prepare_dispatch(item, slot, slot.dispatches.front(), 1, {.first = true, .last = true},
                                 nullptr, state, handle_tables, words, true);
    }
}

Fence Engine::submit(const Batch& batch)
{
    return submit(batch.dispatches, batch.blits, 0);
}

Fence Engine::submit(std::span<const Batch::Dispatch> dispatches, std::span<const Batch::Blit> operations,
                     size_t first_dispatch)
{
    return submit(dispatches, operations, first_dispatch, {});
}

Fence Engine::submit(std::span<const Batch::Dispatch> dispatches, std::span<const Batch::Blit> operations,
                     size_t first_dispatch, std::span<const size_t> logical_starts)
{
    if (logical_starts.size() >= max_compute_depth)
        throw std::logic_error("too many logical buffers in a Direct submission");
    if (dispatches.empty() && operations.empty())
        return {};
    // A linear-light XR upload reads the original bytes on the CPU. Finish
    // the producer prefix, including inline copies, before taking that snapshot.
    for (size_t i = 0; i < dispatches.size(); ++i) {
        if (!std::ranges::any_of(dispatches[i].textures, [](const TextureBinding& t) {
                return t.texture.linearize_xr();
            })) continue;
        const auto split = std::ranges::upper_bound(operations, first_dispatch + i, {},
                                                     &Batch::Blit::before_dispatch);
        const auto count = size_t(split - operations.begin());
        if (!i && !count) continue;
        // The caller falls back to one submission per logical buffer. Tell it before the prefix runs, or it runs twice.
        if (!logical_starts.empty())
            throw std::logic_error("an XR upload splits joined Direct buffers");
        const auto prior = submit(dispatches.first(i), operations.first(count), first_dispatch);
        if (!wait(prior))
            throw std::system_error(kIOReturnTimeout, std::system_category(), "XR producer prefix timed out");
        dispatches = dispatches.subspan(i);
        operations = operations.subspan(count);
        first_dispatch += i;
        i = 0;
    }

    const auto batch = state_->prepare(dispatches.size(), operations.size());
    auto& work = batch->work;
    std::array<size_t, max_compute_depth - 1> physical{};
    size_t boundary = 0;
    state_->order(*this, *batch, dispatches, operations, first_dispatch, logical_starts, physical, boundary);
    if (boundary != logical_starts.size())
        throw std::logic_error("Direct timing boundary is outside the batch");
    return state_->submit(work, std::span(physical).first(boundary));
}

std::optional<Engine::Encoded> Engine::encode(std::span<const Batch::Dispatch> dispatches,
                                              std::span<const Batch::Blit> operations, size_t first_dispatch)
{
    const auto batch = state_->prepare(dispatches.size(), operations.size());
    size_t boundary = 0;
    state_->order(*this, *batch, dispatches, operations, first_dispatch, {}, {}, boundary);
    return state_->encode(batch->work);
}

namespace detail::timing {
TimedSubmission submit(Engine& engine, std::span<const Engine::Batch::Dispatch> dispatches,
                       std::span<const Engine::Batch::Blit> blits, size_t first_dispatch,
                       std::span<const size_t> logical_starts)
{
    latest_submission.reset();
    auto fence = engine.submit(dispatches, blits, first_dispatch, logical_starts);
    return {std::move(fence), std::move(latest_submission)};
}

std::optional<SubmissionTimes> timestamps(const TimedSubmission& submission)
{
    if (submission.retired) {
        const auto& sample = *submission.retired;
        return sample.begin == UINT64_MAX || sample.end == UINT64_MAX ? std::nullopt : submission.retired;
    }
    if (!submission.timing || !submission.timing->completed.load(std::memory_order_acquire) ||
        !(submission.timing->active & (1u << submission.logical)))
        return std::nullopt;
    const auto [begin, end] = submission.timing->ticks[submission.logical];
    if (begin == UINT64_MAX || end == UINT64_MAX)
        return std::nullopt;
    return SubmissionTimes{begin, end, submission.timing->host_end};
}
} // namespace detail::timing

bool Engine::wait(const Fence& fence)
{
    return wait(fence, detail::fence_timeout());
}

bool Engine::wait(const Fence& fence, std::chrono::nanoseconds timeout)
{
    return state_->wait(fence, timeout);
}

FenceStatus Engine::fence_status(const Fence& fence) const
{
    std::lock_guard lock(state_->mutex);
    if (!fence || fence.completion_->owner.lock() != state_->arena)
        throw std::invalid_argument("invalid PianoA830 fence");
    return fence.completion_->status;
}

void Engine::resync()
{
    std::lock_guard lock(state_->mutex);
    state_->resync_pending();
}

bool Engine::lost() const
{
    std::lock_guard lock(state_->mutex);
    return state_->failed;
}

bool Engine::has_unretired_work() const
{
    std::lock_guard lock(state_->mutex);
    return state_->failed || state_->pending;
}

uint32_t Engine::chip_id() const { return state_->arena->device.chip_id; }
bool Engine::supports_raytracing() const
{
    return (state_->arena->device.flags & NativeAdrenoDeviceRaytracing) != 0;
}
bool Engine::desktop_tiles() const
{
    return (state_->arena->device.flags & NativeAdrenoDeviceDesktopTiles) != 0;
}
bool Engine::scaled_tiles() const
{
    return (state_->arena->device.flags & NativeAdrenoDeviceScaledTiles) != 0;
}

Backend Engine::backend() const { return state_->backend; }
ShaderCacheStats Engine::shader_cache_stats() const
{
    return {state_->hits.load(std::memory_order_relaxed), state_->misses.load(std::memory_order_relaxed)};
}

CacheStats Engine::cache_stats() const { return state_->arena->stats(); }

DeviceStatus Engine::device_status() const
{
    std::lock_guard lock(state_->mutex);
    NativeAdrenoAbiStatus status{};
    detail::check(state_->arena->io().query(NativeAdrenoMethodGetStatus, status),
                  "PianoA830 GetStatus");
    const uint64_t recoveries = backend() == Backend::iokit ? detail::native_recovery_count() : 0;
    return {status.faults, status.suspends, recoveries};
}

std::optional<ComputeStats> Engine::try_compute_stats() const
{
    std::unique_lock lock(state_->mutex, std::try_to_lock);
    if (!lock.owns_lock())
        return std::nullopt;
    return state_->compute;
}

void Engine::report_gpu_timing() const
{
    std::unique_lock lock(state_->mutex, std::try_to_lock);
    if (lock.owns_lock())
        state_->report_gpu_timing();
    else
        std::fprintf(stderr, "direct-gpu-timing queue busy at exit\n");
}

QueueStats Engine::queue_stats() const
{
    std::lock_guard lock(state_->mutex);
    return state_->compute.queue;
}

} // namespace piano::a830
