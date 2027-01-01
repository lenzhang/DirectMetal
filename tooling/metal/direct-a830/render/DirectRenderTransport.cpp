/* SPDX-License-Identifier: MIT */
#include "DirectRenderTransport.hpp"

#include "AdrenoPM4.h"
#include "../pm4.hpp"
#include "../mock.hpp"
#include "../DriverStats.hpp"
#include "../GpuTiming.hpp"
#include "../RegisterPack.hpp"

#include <libkern/OSCacheControl.h>
#include <mach/mach_time.h>
#include <os/lock.h>
#include <os/log.h>
#include <algorithm>
#include <iterator>
#include <optional>
#include <array>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <set>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>

namespace {
struct ImportResidency {
    os_unfair_lock lock = OS_UNFAIR_LOCK_INIT;
    uint64_t count = 0, bytes = 0, window = 0, aperture = 0;
    unsigned high_water = 0;
    bool refusal_reported = false;
};
ImportResidency imports;

struct ResidencySnapshot {
    uint64_t private_bytes = 0, pending_count = 0, pending_bytes = 0;
    uint64_t deferred_count = 0, deferred_bytes = 0, largest_free = 0;
    bool pending_read = false;
};
using MetalResidencyStats = void (*)(uint64_t* abandoned, uint64_t* cache);
std::atomic<MetalResidencyStats> metal_residency_stats;

void emit_residency(unsigned threshold, bool refusal, const ResidencySnapshot& snapshot,
                    uint64_t count, uint64_t total, uint64_t window)
{
    uint64_t abandoned = 0, cache = 0;
    if (const auto provider = metal_residency_stats.load(std::memory_order_acquire))
        provider(&abandoned, &cache);
    char line[768];
    std::snprintf(line, sizeof(line), "native-metal direct: import_threshold=%u aperture_refusal=%u "
        "import_count=%llu import_bytes=%llu va_window_bytes=%llu private_bytes=%llu "
        "pending_submissions=%llu pending_bytes=%llu deferred_frees=%llu deferred_bytes=%llu "
        "abandoned_objects=%llu surface_cache_entries=%llu largest_free_iova_bytes=%llu pending_read=%u",
        threshold, unsigned(refusal), (unsigned long long)count, (unsigned long long)total,
        (unsigned long long)window, (unsigned long long)snapshot.private_bytes,
        (unsigned long long)snapshot.pending_count, (unsigned long long)snapshot.pending_bytes,
        (unsigned long long)snapshot.deferred_count, (unsigned long long)snapshot.deferred_bytes,
        (unsigned long long)abandoned, (unsigned long long)cache, (unsigned long long)snapshot.largest_free,
        unsigned(snapshot.pending_read));
    static os_log_t log = os_log_create("com.unixnu.piano.direct", "residency");
    os_log(log, "%{public}s", line);
    std::fprintf(stderr, "%s\n", line);
}

template<class MakeSnapshot>
void count_import(uint64_t bytes, uint64_t window, MakeSnapshot&& make_snapshot)
{
    os_unfair_lock_lock(&imports.lock);
    ++imports.count;
    imports.bytes += bytes;
    imports.window = window;
    const uint64_t total = imports.bytes, count = imports.count;
    const unsigned previous = imports.high_water;
    if (window && total >= window / 2)
        imports.high_water = std::max(imports.high_water, 50u);
    if (window && total >= window - window / 5)
        imports.high_water = 80;
    const unsigned reached = imports.high_water;
    os_unfair_lock_unlock(&imports.lock);
    if ((previous >= 50 || reached < 50) && (previous >= 80 || reached < 80))
        return;
    const auto snapshot = make_snapshot();
    for (const auto threshold : {50u, 80u}) {
        if (previous < threshold && reached >= threshold)
            emit_residency(threshold, false, snapshot, count, total, window);
    }
}

template<class MakeSnapshot>
void report_aperture_refusal(MakeSnapshot&& make_snapshot)
{
    os_unfair_lock_lock(&imports.lock);
    if (imports.refusal_reported) {
        os_unfair_lock_unlock(&imports.lock);
        return;
    }
    imports.refusal_reported = true;
    const auto count = imports.count, total = imports.bytes, window = imports.window;
    os_unfair_lock_unlock(&imports.lock);
    emit_residency(0, true, make_snapshot(), count, total, window);
}

void release_import(uint64_t bytes)
{
    os_unfair_lock_lock(&imports.lock);
    --imports.count;
    imports.bytes -= bytes;
    os_unfair_lock_unlock(&imports.lock);
}
} // namespace

extern "C" void piano_render_set_metal_residency_stats(MetalResidencyStats provider)
{
    metal_residency_stats.store(provider, std::memory_order_release);
}

extern "C" void piano_render_import_stats(uint64_t* count, uint64_t* bytes, uint64_t* window)
{
    os_unfair_lock_lock(&imports.lock);
    *count = imports.count;
    *bytes = imports.bytes;
    *window = imports.window;
    os_unfair_lock_unlock(&imports.lock);
}

namespace piano::a830::render {

namespace {
std::array<std::atomic<uint64_t>, size_t(LrzReason::Count)> lrz_passes{}, lrz_invalidations{};
}

LrzStats lrz_stats() noexcept
{
    LrzStats result;
    for (size_t i = 0; i < result.passes.size(); ++i) {
        result.passes[i] = lrz_passes[i].load(std::memory_order_relaxed);
        result.invalidations[i] = lrz_invalidations[i].load(std::memory_order_relaxed);
    }
    return result;
}

thread_local std::shared_ptr<const void> RenderResidencyScope::current_;
thread_local std::shared_ptr<RenderCompletion> RenderResidencyScope::completion_;
thread_local RenderResidencyScope* RenderResidencyScope::active_;

RenderResidencyScope::RenderResidencyScope(std::shared_ptr<const void> residency,
                                           std::shared_ptr<RenderCompletion> completion, RenderWorkerStats* stats)
    : previous_(std::exchange(current_, std::move(residency))),
      previous_completion_(std::exchange(completion_, std::move(completion))),
      previous_scope_(std::exchange(active_, this)), stats_(stats)
{
    if (previous_scope_)
        previous_scope_->pause();
    resume();
}

RenderResidencyScope::~RenderResidencyScope()
{
    pause();
    active_ = nullptr; // Dropping current_ may release its diagnostic owner.
    current_ = std::move(previous_);
    completion_ = std::move(previous_completion_);
    active_ = previous_scope_;
    if (previous_scope_)
        previous_scope_->resume();
}

void RenderResidencyScope::pause()
{
    if (stats_) {
        stats_->cpu_ns += clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - cpu_start_;
        stats_->wall_ns += clock_gettime_nsec_np(CLOCK_MONOTONIC) - wall_start_;
    }
}

void RenderResidencyScope::resume()
{
    if (stats_) {
        wall_start_ = clock_gettime_nsec_np(CLOCK_MONOTONIC);
        cpu_start_ = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
    }
}

} // namespace piano::a830::render

namespace piano::a830::render::detail {
namespace {

constexpr uint64_t page = 4096;
constexpr uint64_t va_limit = UINT64_C(1) << 48;
constexpr uint64_t wait_ns = 5'000'000'000;
// The first wait can expire before a 10 s watchdog even starts the reset.
constexpr uint64_t resync_wait_ns = 10'000'000'000;
// Bound cached handles by the executable space of a full submit window.
// The byte limit below also applies, including to small IBs and arenas.
constexpr size_t max_transient_pool_bos = Device::max_inflight_jobs * NativeAdrenoAbiMaxBuffers;
// Retain the working set as it grows, including split-pass staging. A
// 2048x1540 padded 4xMSAA D32 plane alone is about 48 MiB. The live job
// budget is independent of the amount of idle mapped storage we cache.
constexpr uint64_t max_transient_pool_bytes = 128u << 20;
constexpr uint64_t max_transient_pool_bo_bytes = 64u << 20;
static_assert((uint64_t(tiler::max_draw_pitch) + tiler::max_prim_pitch + 2 * sizeof(uint32_t)) * tiler::num_vsc_pipes <=
                  max_transient_pool_bo_bytes, "the largest visibility streams are used again");
std::atomic<uint64_t> g_submit_retire_calls{0}, g_submit_retire_ns{0}, g_submit_retire_max_ns{0};
class ApertureExhausted : public std::runtime_error {
public:
    ApertureExhausted() : std::runtime_error("PianoA830 render aperture exhausted") {}
};

void check(IOReturn status, const char* action)
{
    if (status != kIOReturnSuccess)
        throw std::system_error(status, std::system_category(), action);
}

bool valid_window(IovaWindow window)
{
    return window.base && window.bytes && !(window.base % page) && !(window.bytes % page) &&
           window.base < va_limit && window.bytes <= va_limit - window.base;
}

const Access* live_mapping(const Chunk& chunk, uint64_t address, uint64_t bytes, uint64_t alignment,
                           uint32_t flags = NativeAdrenoAccessFlagRead)
{
    if (!address || !bytes || !alignment || address % alignment)
        return nullptr;
    for (const auto& access : chunk.accesses) {
        const auto& bo = *access.allocation;
        if ((access.flags & flags) == flags && address >= bo.address && address - bo.address < bo.length &&
            bytes <= bo.length - (address - bo.address))
            return &access;
    }
    return nullptr;
}

[[noreturn]] void descriptor_error(const DescriptorTrace& draw, std::string_view reason)
{
    throw std::runtime_error("descriptor-submit rejected draw=" + std::to_string(draw.draw) +
                             " stage=" + draw.stage + ": " + std::string(reason));
}

} // namespace

uint64_t TransientCredit::current(Clock::time_point now, uint64_t limit) const
{
    const auto periods = (now - last_demand) / sample_period;
    return std::min(limit, std::max(batch_bytes, recent_bytes >> std::clamp<int64_t>(periods, 0, 63)));
}

void TransientCredit::observe(uint64_t demand, Clock::time_point now, uint64_t limit)
{
    const auto decayed = current(now, limit);
    recent_bytes = std::min(limit, std::max(decayed, demand));
    if (demand > decayed / 2) {
        last_demand = now;
    } else {
        // Keep the partial interval so small, closely spaced jobs cannot postpone decay.
        const auto periods = (now - last_demand) / sample_period;
        if (periods > 0)
            last_demand += periods * sample_period;
    }
}

Device::Device(std::shared_ptr<a830::detail::Transport> transport, IovaWindow aperture)
    : memory(std::make_shared<Memory>(std::move(transport), aperture)),
      submit_queues(a830::detail::SubmitQueues::of(memory->transport))
{
    refresh_transient_info_locked(TransientCredit::Clock::now());
}

void Device::refresh_transient_info_locked(TransientCredit::Clock::time_point now)
{
    if (now < next_transient_sample)
        return;
    NativeAdrenoAbiTransientInfo info{};
    if (memory->transport->query(NativeAdrenoMethodGetTransientInfo, info) == kIOReturnSuccess) {
        info.job_slots = std::clamp(info.job_slots, 1u, unsigned(max_inflight_jobs));
        info.pressure = std::min(info.pressure, unsigned(NativeAdrenoPressureCritical));
    } else {
        info = {0, 0, 1, NativeAdrenoPressureCritical};
    }
    transient_info = info;
    if (pool_pressure.exchange(info.pressure) < NativeAdrenoPressureWarning &&
        info.pressure >= NativeAdrenoPressureWarning)
        purge_transient_pool();
    next_transient_sample = now + TransientCredit::sample_period;
}

void Device::start_transient_monitor(const std::shared_ptr<Device>& owner)
{
    const std::weak_ptr<Device> weak = owner;
    const auto utility = dispatch_get_global_queue(QOS_CLASS_UTILITY, 0);
    pressure_source = dispatch_source_create(DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
        DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL, utility);
    if (pressure_source) {
        dispatch_source_set_event_handler(pressure_source, ^{
            if (const auto device = weak.lock()) {
                const auto flags = dispatch_source_get_data(device->pressure_source);
                const unsigned level = flags & DISPATCH_MEMORYPRESSURE_CRITICAL ? NativeAdrenoPressureCritical :
                    flags & DISPATCH_MEMORYPRESSURE_WARN ? NativeAdrenoPressureWarning : NativeAdrenoPressureNormal;
                device->memory_pressure = level;
                if (level >= NativeAdrenoPressureWarning)
                    device->purge_transient_pool();
            }
        });
        dispatch_activate(pressure_source);
    }
    idle_pool_timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, utility);
    if (idle_pool_timer) {
        dispatch_source_set_event_handler(idle_pool_timer, ^{
            if (const auto device = weak.lock())
                device->expire_transient_pool();
        });
        dispatch_activate(idle_pool_timer);
    }
    pass_scratch_timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, utility);
    if (pass_scratch_timer) {
        dispatch_source_set_event_handler(pass_scratch_timer, ^{
            if (const auto device = weak.lock())
                device->expire_pass_scratches();
        });
        dispatch_activate(pass_scratch_timer);
    }
}

void validate_descriptors(const Chunk& chunk)
{
    const auto locate = [&](uint64_t address, uint64_t length, unsigned alignment,
                            bool writable) -> std::optional<a830::detail::MockAddress> {
        const auto flags = writable ? NativeAdrenoAccessFlagWrite : NativeAdrenoAccessFlagRead;
        const auto* access = live_mapping(chunk, address, length, alignment, flags);
        if (!access)
            return std::nullopt;
        return a830::detail::MockAddress{access->allocation->handle, address - access->allocation->address};
    };
    for (const auto& draw : chunk.descriptor_trace) {
        if (draw.emitted_heap != draw.heap.iova) {
            char values[96];
            std::snprintf(values, sizeof(values), "emitted=0x%llx encoded=0x%llx",
                          (unsigned long long)draw.emitted_heap, (unsigned long long)draw.heap.iova);
            descriptor_error(draw, std::string("PM4 bindless base differs from the encoded heap: ") + values);
        }
        if (!draw.heap.bytes) {
            if (!draw.kinds.empty() || draw.emitted_heap)
                descriptor_error(draw, "bindless resources have no descriptor heap");
        } else {
            if (draw.kinds.size() * sizeof(tex::TextureDescriptor) != draw.heap.bytes)
                descriptor_error(draw, "reflected heap layout has the wrong byte size");
            const auto* owner = live_mapping(chunk, draw.heap.iova, draw.heap.bytes, 64);
            if (!owner || !owner->allocation->cpu)
                descriptor_error(draw, "bindless heap is outside the live mappings");
            a830::detail::MockLayout layout;
            layout.key.stage = std::string_view(draw.stage) == "fs" ? a830::detail::MockStage::fragment :
                                                                      a830::detail::MockStage::vertex;
            layout.key.set = layout.key.stage == a830::detail::MockStage::fragment ? 1 : 0;
            layout.sentinel = false;
            layout.kinds = draw.kinds;
            const auto offset = draw.heap.iova - owner->allocation->address;
            const auto words = std::span(reinterpret_cast<const uint32_t*>(owner->allocation->cpu + offset),
                                         draw.heap.bytes / sizeof(uint32_t));
            a830::detail::MockLayoutResult result;
            if (!a830::detail::check_mock_layout(layout, draw.heap.iova, 0, words, locate, result))
                descriptor_error(draw, "descriptor word or texture base is outside the live mappings");
        }
        if (draw.data.bytes && !live_mapping(chunk, draw.data.iova, draw.data.bytes, 16))
            descriptor_error(draw, "root-data upload is outside the live mappings");
        if (draw.emitted_input_attachments != draw.input_attachments.iova)
            descriptor_error(draw, "PM4 input-attachment base differs from the encoded heap");
        if (draw.input_attachments.bytes) {
            const auto count = draw.input_attachments.bytes / sizeof(tex::TextureDescriptor);
            if (!count || count * sizeof(tex::TextureDescriptor) != draw.input_attachments.bytes ||
                !live_mapping(chunk, draw.input_attachments.iova, draw.input_attachments.bytes, 64))
                descriptor_error(draw, "input-attachment heap is outside the live mappings");
            if (!draw.input_attachments_gmem) {
                std::vector<uint8_t> kinds(count, 1);
                DescriptorTrace input = draw;
                input.heap = draw.input_attachments;
                input.kinds = std::move(kinds);
                // Validate the input descriptors with the same sampled-image layout.
                const auto* owner = live_mapping(chunk, input.heap.iova, input.heap.bytes, 64);
                a830::detail::MockLayout layout;
                layout.key.stage = a830::detail::MockStage::fragment;
                layout.key.set = 1;
                layout.sentinel = false;
                layout.kinds = input.kinds;
                const auto offset = input.heap.iova - owner->allocation->address;
                const auto words = std::span(reinterpret_cast<const uint32_t*>(owner->allocation->cpu + offset),
                                             input.heap.bytes / sizeof(uint32_t));
                a830::detail::MockLayoutResult result;
                if (!a830::detail::check_mock_layout(layout, input.heap.iova, 0, words, locate, result))
                    descriptor_error(draw, "input-attachment texture base is outside the live mappings");
            }
        }
        if (!draw.root.bytes)
            continue;
        const auto* owner = live_mapping(chunk, draw.root.iova, draw.root.bytes, 32,
                                         NativeAdrenoAccessFlagRead | NativeAdrenoAccessFlagWrite);
        if (!owner || draw.root.bytes < sizeof(a830::detail::RootTable))
            descriptor_error(draw, "root table is outside the live mappings");
        const auto* table = reinterpret_cast<const a830::detail::RootTable*>(
            owner->allocation->cpu + draw.root.iova - owner->allocation->address);
        for (unsigned slot = 0; slot < buffer_slots; ++slot) {
            if (!(draw.buffer_mask & (1u << slot)))
                continue;
            const auto& entry = table->entries[a830::detail::RootTable::first_resident - buffer_slots + slot];
            const auto flags = draw.written_buffers & (1u << slot) ? NativeAdrenoAccessFlagWrite :
                                                                     NativeAdrenoAccessFlagRead;
            if (!entry[0] || !entry[2] || !live_mapping(chunk, entry[0], entry[2], 1, flags))
                descriptor_error(draw, "root-table buffer " + std::to_string(slot) +
                                       " is outside the live mappings");
        }
    }
}

namespace {

void trace_descriptors(RuntimeTrace& trace, const Chunk& chunk, size_t index, uint64_t sequence)
{
    const std::string pass = " pass=" + std::to_string(chunk.trace_pass) + " chunk=" + std::to_string(index);
    char line[288];
    std::snprintf(line, sizeof(line), "descriptor-submit%s seq=%llu primary=0x%llx draw_ib=0x%llx",
                  pass.c_str(), (unsigned long long)sequence,
                  (unsigned long long)chunk.wire.buffers[0].iova,
                  (unsigned long long)chunk.trace_draw_ib);
    trace.emit(line);
    for (const auto& access : chunk.accesses) {
        const auto& bo = *access.allocation;
        const auto base = bo.address - (bo.host ? bo.host->head : 0);
        std::snprintf(line, sizeof(line),
                      "descriptor-map%s handle=%llu iova=0x%llx mapped=%llu usable=0x%llx bytes=%llu "
                      "imported=%u tag=%llu access=0x%x", pass.c_str(), (unsigned long long)bo.handle,
                      (unsigned long long)base, (unsigned long long)bo.mapped, (unsigned long long)bo.address,
                      (unsigned long long)bo.length, unsigned(bo.imported), (unsigned long long)bo.tag, access.flags);
        trace.emit(line);
    }
    for (const auto& draw : chunk.descriptor_trace) {
        const std::string prefix = "descriptor-read" + pass + " draw=" + std::to_string(draw.draw) +
                                   " stage=" + draw.stage;
        const auto dump = [&](const char* kind, gfx::GpuRange view, bool words) {
            if (!view.bytes)
                return;
            const auto owner = std::ranges::find_if(chunk.accesses, [&](const Access& access) {
                const auto& bo = *access.allocation;
                return view.iova >= bo.address && view.bytes <= bo.length &&
                       view.iova - bo.address <= bo.length - view.bytes;
            });
            const auto* bo = owner == chunk.accesses.end() ? nullptr : owner->allocation.get();
            const auto mapping = bo ? std::to_string(bo->handle) : "none";
            std::snprintf(line, sizeof(line), "%s %s iova=0x%llx bytes=%llu owner=%s", prefix.c_str(), kind,
                          (unsigned long long)view.iova, (unsigned long long)view.bytes, mapping.c_str());
            trace.emit(line);
            if (!bo || !words)
                return;
            const auto bytes = std::span<const std::byte>(bo->cpu + (view.iova - bo->address), view.bytes);
            for (size_t at = 0; at < bytes.size(); at += 64) {
                std::string row = prefix + " " + kind + " slot=" + std::to_string(at / 64);
                RuntimeTrace::append_hex(row, bytes.subspan(at, std::min<size_t>(64, bytes.size() - at)), 64);
                trace.emit(row);
            }
        };
        dump("heap", draw.heap, true);
        dump("input", draw.input_attachments, true);
        dump("data", draw.data, false);
        dump("root", draw.root, false);
    }
}

void flush_imports(const Chunk& chunk, bool after)
{
    for (const auto& access : chunk.accesses) {
        const auto& bo = *access.allocation;
        if (bo.imported && (!after || (access.flags & NativeAdrenoAccessFlagWrite)))
            bo.host->sync(after);
    }
}

bool staged_logical_overlap(const Allocation& older, const Allocation& newer)
{
    if (!older.host || !newer.host || (!older.host->staging && !newer.host->staging))
        return false;
    const auto a = reinterpret_cast<uintptr_t>(older.host->logical);
    const auto b = reinterpret_cast<uintptr_t>(newer.host->logical);
    return a <= b ? b - a < older.host->bytes : a - b < newer.host->bytes;
}

bool staging_conflict(const Chunk& older, const Chunk& newer, bool shared_job)
{
    if (!older.staging_imports && !newer.staging_imports)
        return false;
    for (const auto& a : older.accesses) {
        if (!a.allocation->host)
            continue;
        for (const auto& b : newer.accesses) {
            // Different mappings of overlapping logical pages need the
            // older GPU writes copied back before the next upload or read.
            // Even a GPU read of the same staging mapping must finish before
            // another CPU upload overwrites it. One job uploads before all
            // its passes, so that last hazard only spans separate jobs.
            if (!staged_logical_overlap(*a.allocation, *b.allocation))
                continue;
            if (a.allocation == b.allocation ? !shared_job : bool(a.flags & NativeAdrenoAccessFlagWrite))
                return true;
        }
    }
    return false;
}

std::atomic<uint64_t> gmem_transfer_events_skipped{0};
std::atomic<uint64_t> vsc_fallbacks{0}, vsc_pitch_growths{0};
std::atomic<uint64_t> empty_sysmem_passes_elided{0};
std::atomic<uint64_t> sysmem_batch_sync_pairs_folded{0};
std::atomic<uint64_t> blit_transient_bo_reuses{0};

// These statuses are returned before the ring commit. A written fence or an
// ambiguous error still requires keeping the submission's resources alive.
bool submit_may_have_committed(bool issued, IOReturn status, uint64_t fence)
{
    return fence || (issued && status != kIOReturnNotResponding &&
                     status != kIOReturnNoMemory && status != kIOReturnUnsupported);
}

// Access declarations track surface fences. The kernel's execution list and
// Commands still retain the real BO references. Fit all distinct writes
// first, add read hints with the remaining space, and use the same incomplete
// manifest fallback as a single chunk when a write cannot be represented.
// wire.manifest_seq is this job's own: it marks the BOs that are already named.
bool pack_batch_manifest(NativeAdrenoSubmitCommands& wire, std::span<const PendingSubmission> entries)
{
    const auto name = [&](Allocation& bo, uint32_t flags) {
        if (bo.named_by == wire.manifest_seq)
            return true;
        if (wire.access_count == NativeAdrenoAbiMaxAccesses)
            return false;
        bo.named_by = wire.manifest_seq;
        wire.accesses[wire.access_count++] = {bo.handle, 0, uint32_t(bo.mapped / page) | flags, bo.tag};
        return true;
    };
    // A writer may be read in another pass sharing this fence.
    for (const auto& entry : entries)
        for (auto* bo : entry.commands->chunks[entry.chunk].surface_writes)
            if (!name(*bo, NativeAdrenoAccessFlagRead | NativeAdrenoAccessFlagWrite))
                return false;
    wire.manifest_flags |= NativeAdrenoManifestFlagComplete;
    for (const auto& entry : entries)
        for (const auto& access : entry.commands->chunks[entry.chunk].accesses)
            if (!name(*access.allocation, NativeAdrenoAccessFlagRead))
                return true;
    return true;
}

std::span<const uint32_t> attachment_registers(const Commands& commands, const Chunk& chunk)
{
    const auto& sync = *chunk.batch_sync;
    return commands.attachment_words.words().subspan(sync.attachments_begin,
                                                     sync.attachments_end - sync.attachments_begin);
}

// Before a submission, under queue: no job can be reading the primary, because a repeated submission of the same
// commands has retired the use before it (Device::execute).
void fold_batch_sync(Chunk& chunk, Boundary before, Boundary after)
{
    if (!chunk.batch_sync)
        return;
    // CCU_CLEAN_COLOR and CCU_CLEAN_DEPTH, the first packets of begin_pass's synchronization (DirectSysmemPass.cpp).
    constexpr uint32_t ccu_clean_words = 4;
    const auto& [head, tail, begin, end] = *chunk.batch_sync;
    *head.header = before == Boundary::SameTargets ? head.skip :
        before == Boundary::Independent ? pm4_pkt7_hdr(CP_NOP, ccu_clean_words - 1) : head.run;
    *tail.header = shares_sync(after) ? tail.skip : tail.run;
}

// Kernel jobs in flight: consecutive pending entries of one batched job share
// its fence.
size_t inflight_jobs(const std::deque<PendingSubmission>& pending)
{
    size_t jobs = 0;
    for (size_t i = 0; i < pending.size(); ++i)
        jobs += !i || pending[i].fence != pending[i - 1].fence;
    return jobs;
}

size_t oldest_job_entries(const std::deque<PendingSubmission>& pending)
{
    size_t count = pending.empty() ? 0 : 1;
    while (count < pending.size() && pending[count].fence == pending.front().fence)
        ++count;
    return count;
}

} // namespace

bool allocations_alias(const Allocation* left, const Allocation* right)
{
    if (left == right)
        return true;
    if (!left || !right || !left->host || !right->host)
        return false;
    const auto left_end = left->host->base + left->host->mapped;
    return left->host->base < right->host->base + right->host->mapped && right->host->base < left_end;
}

Boundary boundary(const PendingSubmission& older, const PendingSubmission& newer)
{
    const auto& a = older.commands->chunks[older.chunk];
    const auto& b = newer.commands->chunks[newer.chunk];
    if (!a.batch_sync || !b.batch_sync)
        return Boundary::Isolated;
    bool written_twice = false;
    for (const auto* bo : a.surface_writes)
        for (const auto& access : b.accesses) {
            if (!allocations_alias(bo, access.allocation.get()))
                continue;
            if (!(access.flags & NativeAdrenoAccessFlagWrite))
                return Boundary::ReadAfterWrite;
            written_twice = true;
        }
    for (const auto* bo : b.surface_writes)
        for (const auto& access : a.accesses)
            if (!(access.flags & NativeAdrenoAccessFlagWrite) && allocations_alias(bo, access.allocation.get()))
                return Boundary::WriteAfterRead;
    if (!written_twice)
        return Boundary::Independent;
    return std::ranges::equal(attachment_registers(*older.commands, a), attachment_registers(*newer.commands, b)) ?
        Boundary::SameTargets : Boundary::WriteAfterWrite;
}

uint64_t skipped_gmem_transfer_events() noexcept
{
    return gmem_transfer_events_skipped.load(std::memory_order_relaxed);
}

uint64_t vsc_fallback_count() noexcept
{
    return vsc_fallbacks.load(std::memory_order_relaxed);
}

uint64_t vsc_pitch_growth_count() noexcept
{
    return vsc_pitch_growths.load(std::memory_order_relaxed);
}

uint64_t elided_sysmem_passes() noexcept
{
    return empty_sysmem_passes_elided.load(std::memory_order_relaxed);
}

uint64_t folded_sysmem_sync_pairs() noexcept
{
    return sysmem_batch_sync_pairs_folded.load(std::memory_order_relaxed);
}

uint64_t reused_blit_transient_bos() noexcept
{
    return blit_transient_bo_reuses.load(std::memory_order_relaxed);
}

Memory::Memory(std::shared_ptr<a830::detail::Transport> io, IovaWindow aperture)
    : transport(std::move(io))
{
    if (!transport)
        throw std::invalid_argument("missing PianoA830 render transport");
    check(transport->query(NativeAdrenoMethodQuery, params), "PianoA830 Query");
    check(transport->query(NativeAdrenoMethodGetDeviceInfo, gpu), "PianoA830 GetDeviceInfo");
    const IovaWindow advertised{gpu.va_start, gpu.va_size};
    const auto limit = UINT64_C(1) << std::min(params.input_bits, 48u);
    if (!aperture.bytes)
        aperture = advertised;
    pin_limit = (params.flags & NativeAdrenoParamsPinLimitMask) >> NativeAdrenoParamsPinLimitShift;
    if (params.abi_version != NativeAdrenoAbiVersion || !pin_limit || !(gpu.flags & NativeAdrenoDeviceClientIova) ||
        !valid_window(advertised) || advertised.base >= limit || advertised.bytes > limit - advertised.base ||
        !valid_window(aperture) || aperture.base < advertised.base ||
        aperture.base - advertised.base >= advertised.bytes ||
        aperture.bytes > advertised.bytes - (aperture.base - advertised.base))
        throw std::invalid_argument("invalid PianoA830 render ABI or IOVA aperture");
    max_bo_bytes = std::min(params.max_bo_bytes, aperture.bytes) & ~(page - 1);
    free_ranges.emplace(aperture.base, aperture.bytes);
    os_unfair_lock_lock(&imports.lock);
    imports.window = advertised.bytes;
    imports.aperture = aperture.bytes;
    os_unfair_lock_unlock(&imports.lock);
    // Without the page every fence is asked of the kernel, and addresses the kernel still owns are not used again.
    uintptr_t address = 0;
    size_t bytes = sizeof(NativeAdrenoAbiProgress);
    if (transport->map_cpu(NativeAdrenoProgressType, true, address, bytes) == kIOReturnSuccess)
        progress = reinterpret_cast<const NativeAdrenoAbiProgress*>(address);
}

Memory::~Memory()
{
    if (!progress)
        return;
    try {
        transport->unmap_cpu(NativeAdrenoProgressType, reinterpret_cast<uintptr_t>(progress));
    } catch (...) {
        // The connection's close takes the mapping with it.
    }
}

uint64_t Memory::reserve(uint64_t length, IovaPlacement placement)
{
    std::lock_guard lock(mutex);
    collect_reclaimed_locked();
    if (placement == IovaPlacement::High) {
        // Keep long-lived code above short-lived rendering and imported
        // images, so recycling a surface can coalesce its lower IOVA range.
        for (auto reverse = free_ranges.rbegin(); reverse != free_ranges.rend(); ++reverse) {
            if (reverse->second < length)
                continue;
            auto entry = std::prev(reverse.base());
            entry->second -= length;
            const auto address = entry->first + entry->second;
            if (!entry->second)
                free_ranges.erase(entry);
            return address;
        }
    } else {
        for (auto i = free_ranges.begin(); i != free_ranges.end(); ++i) {
            const auto start = i->first, end = start + i->second;
            auto address = start;
            // The IB length/base registers only cover one 4 GiB address segment.
            if (placement == IovaPlacement::SingleIb && (address >> 32) != ((address + length - 1) >> 32))
                address = ((address >> 32) + 1) << 32;
            if (address > end || length > end - address)
                continue;
            if (address + length < end)
                free_ranges.emplace(address + length, end - address - length);
            if (address != start)
                i->second = address - start;
            else
                free_ranges.erase(i);
            return address;
        }
    }
    throw ApertureExhausted();
}

void Memory::release(uint64_t address, uint64_t length)
{
    std::lock_guard lock(mutex);
    release_locked(address, length);
}

void Memory::release_locked(uint64_t address, uint64_t length)
{
    auto next = free_ranges.lower_bound(address);
    if (next != free_ranges.begin()) {
        auto previous = std::prev(next);
        if (previous->first + previous->second == address) {
            previous->second += length;
            if (next != free_ranges.end() && address + length == next->first) {
                previous->second += next->second;
                free_ranges.erase(next);
            }
            return;
        }
    }
    const bool merge = next != free_ranges.end() && address + length == next->first;
    free_ranges.emplace_hint(next, address, length + (merge ? next->second : 0));
    if (merge)
        free_ranges.erase(next);
}

void Memory::free_bo(std::list<BoRelease>& release_list, std::atomic<uint64_t>* sparse_sequence) noexcept
{
    auto& bo = release_list.front();
    try {
        NativeAdrenoAbiBoFreeReply reply{};
        if (transport->request(NativeAdrenoMethodBoFree, NativeAdrenoAbiBoFree{bo.handle}, reply) != kIOReturnSuccess)
            return; // Still the kernel's, mapped where it was: its addresses must not be used again.
        bo.sequence = reply.sequence;
        if (sparse_sequence)
            sparse_sequence->store(reply.sequence, std::memory_order_release);
    } catch (...) {
        return;
    }
    if (auto* stats = RenderResidencyScope::worker_stats())
        ++stats->bo_frees;
    if (bo.imported)
        release_import(bo.bytes);
    if (!bo.address)
        return;
    std::lock_guard lock(mutex);
    if (bo.sequence) {
        deferred_frees.splice(deferred_frees.end(), release_list);
        return;
    }
    try {
        release_locked(bo.address, bo.bytes);
    } catch (...) {
        // The handle is gone even if we cannot return its range to the allocator.
    }
}

void Memory::collect_reclaimed_locked() noexcept
{
    if (deferred_frees.empty() || !progress)
        return;
    const auto reclaimed = __atomic_load_n(&progress->reclaimed, __ATOMIC_ACQUIRE);
    // Two threads' frees can arrive here in the other order than the kernel took them.
    for (auto bo = deferred_frees.begin(); bo != deferred_frees.end();) {
        if (bo->sequence > reclaimed) {
            ++bo;
            continue;
        }
        try {
            release_locked(bo->address, bo->bytes);
        } catch (...) {
            return; // No memory for the range's node: next time.
        }
        bo = deferred_frees.erase(bo);
    }
}

Allocation::~Allocation()
{
    try {
        auto& io = *memory->transport;
        if (token) {
            if (cpu) {
                if (transient)
                    ++memory->transient_unmaps;
                io.unmap_cpu(token, reinterpret_cast<uintptr_t>(cpu));
            }
            io.send(NativeAdrenoMethodBoCpuUnmap, NativeAdrenoAbiBoCpuUnmap{handle, token, 0});
        }
        if (!handle && address)
            memory->release(address - (host ? host->head : 0), mapped);
    } catch (...) {
        // A failed cleanup must not make a possibly live mapping reusable.
    }
    if (handle) {
        deferred_free.front() = {handle, address ? address - (host ? host->head : 0) : 0, mapped, imported};
        memory->free_bo(deferred_free, sparse_sequence.get());
    }
}

ResidencySnapshot residency_snapshot(Device& device, bool imported)
{
    ResidencySnapshot snapshot;
    // A diagnostic never blocks on the submit queue and never nests it with the
    // memory lock: try queue (a private allocation can fail inside execute(),
    // which holds it), read the pending owners, release, then take memory.
    // pending_read=0 in the line means the queue was busy at that instant.
    (void)imported;
    std::unique_lock pending_lock(device.queue, std::try_to_lock);
    snapshot.pending_read = pending_lock.owns_lock();
    if (snapshot.pending_read && device.outstanding_locked()) {
        snapshot.pending_count = device.outstanding_locked();
        std::set<const Allocation*> allocations;
        std::vector<const PendingSubmission*> entries;
        for (const auto& entry : device.pending)
            entries.push_back(&entry);
        for (const auto& entry : device.batch)
            entries.push_back(&entry);
        for (const auto* entry_ptr : entries) {
            const auto& entry = *entry_ptr;
            if (!entry.commands)
                continue;
            const auto& commands = *entry.commands;
            for (const auto& access : commands.transfer_accesses)
                allocations.insert(access.allocation.get());
            for (const auto& chunk : commands.chunks) {
                if (chunk.overflow)
                    allocations.insert(chunk.overflow.get());
                for (const auto& access : chunk.accesses)
                    allocations.insert(access.allocation.get());
            }
        }
        for (const auto* allocation : allocations)
            snapshot.pending_bytes += allocation->mapped;
    }
    if (pending_lock.owns_lock())
        pending_lock.unlock();
    std::lock_guard memory_lock(device.memory->mutex);
    uint64_t free_bytes = 0;
    for (const auto& [address, bytes] : device.memory->free_ranges) {
        free_bytes += bytes;
        snapshot.largest_free = std::max(snapshot.largest_free, bytes);
    }
    snapshot.deferred_count = device.memory->deferred_frees.size();
    for (const auto& bo : device.memory->deferred_frees)
        snapshot.deferred_bytes += bo.bytes;
    os_unfair_lock_lock(&imports.lock);
    const uint64_t aperture = imports.aperture;
    const uint64_t imported_bytes = imports.bytes;
    os_unfair_lock_unlock(&imports.lock);
    snapshot.private_bytes = aperture >= free_bytes + imported_bytes ? aperture - free_bytes - imported_bytes : 0;
    return snapshot;
}

std::shared_ptr<Allocation> Device::allocate(uint64_t count, std::span<std::byte> pages,
                                             std::shared_ptr<const void> owner,
                                             bool read_only, uint64_t tag, IovaPlacement placement, bool linear_image)
{
    const bool imported = !pages.empty();
    const uint64_t maximum = memory->max_bo_bytes;
    if (!count || count > maximum)
        throw std::invalid_argument("invalid render buffer size");
    const bool coherent = memory->gpu.flags & NativeAdrenoDeviceCachedCoherent;
    std::shared_ptr<a830::detail::HostImport> host;
    if (imported) {
        if (!(memory->params.flags & NativeAdrenoParamsHostImport) || !owner || count != pages.size())
            throw std::invalid_argument("invalid render import or missing owner");
        host = std::make_shared<a830::detail::HostImport>(pages.data(), count, maximum, coherent, linear_image);
    }
    const uint64_t rounded = host ? host->mapped : (count + page - 1) & ~(page - 1);
    if (rounded > maximum)
        throw std::invalid_argument("render allocation exceeds the page-aligned BO limit");
    const uint64_t mapped = rounded;

    auto bo = std::make_shared<Allocation>();
    bo->memory = memory;
    bo->deferred_free.emplace_back();
    bo->owner = std::move(owner);
    bo->mapped = mapped;
    bo->length = count;
    bo->imported = imported;
    bo->read_only = read_only;
    bo->tag = tag;
    bo->host = host;
    auto& io = *memory->transport;
    NativeAdrenoAbiBoAllocReply result{};
    // The IOSurface these pages belong to: the kernel holds its CPU lockers until the last job
    // that writes this BO retired. A staging import has private pages, so it names no surface.
    const uint64_t surface = imported && !host->staging ? tag : 0;
    const auto request = [&] {
        return imported ? io.request(NativeAdrenoMethodBoImport,
                                     NativeAdrenoAbiBoImport{host->base, mapped, surface}, result) :
                          io.request(NativeAdrenoMethodBoAlloc, NativeAdrenoAbiBoAlloc{mapped, 12, 0}, result);
    };
    auto status = request();
    if (!result.handle && (status == kIOReturnNoResources || status == kIOReturnNoMemory) && purge_transient_pool()) {
        result = {};
        status = request();
    }
    check(status, imported ? "PianoA830 render BoImport" : "PianoA830 render BoAlloc");
    if (!result.handle)
        throw std::runtime_error("PianoA830 returned an empty render BO handle");
    bo->handle = result.handle;
    if (auto* stats = RenderResidencyScope::worker_stats())
        ++(imported ? stats->bo_imports : stats->bo_allocations);
    if (imported)
        count_import(mapped, memory->gpu.va_size, [&] { return residency_snapshot(*this, true); });
    // The addresses come after the object: the kernel finished the accepted frees that were due before it made this one, so
    // reserve() sees their addresses.
    uint64_t base = 0;
    try {
        base = memory->reserve(mapped, placement);
    } catch (const ApertureExhausted&) {
        purge_transient_pool();
        try {
            base = memory->reserve(mapped, placement);
        } catch (const ApertureExhausted&) {
            report_aperture_refusal([&] { return residency_snapshot(*this, imported); });
            throw;
        }
    }
    bo->address = base + (host ? host->head : 0);
    NativeAdrenoAbiBoMapReply map{};
    check(io.request(NativeAdrenoMethodBoMap,
                     NativeAdrenoAbiBoMap{bo->handle, base, read_only ? 1u : 3u,
                                          coherent ? 1u : 0u, coherent ? 3u : 2u, 0},
                     map), "PianoA830 render BoMap");
    if (map.iova != base)
        throw std::runtime_error("PianoA830 changed a render BO IOVA");
    if (imported) {
        bo->cpu = pages.data();
    } else {
        NativeAdrenoAbiBoCpuMapReply cpu{};
        check(io.request(NativeAdrenoMethodBoCpuMap, NativeAdrenoAbiBoCpuMap{bo->handle}, cpu),
              "PianoA830 render BoCpuMap");
        bo->token = cpu.token;
        if (!cpu.token || cpu.bytes < mapped)
            throw std::runtime_error("invalid PianoA830 render CPU map");
        uintptr_t address = 0;
        size_t bytes = size_t(cpu.bytes);
        check(io.map_cpu(cpu.token, coherent, address, bytes), "map PianoA830 render BO");
        bo->cpu = reinterpret_cast<std::byte*>(address);
        if (!bo->cpu || bytes < mapped)
            throw std::runtime_error("short PianoA830 render CPU mapping");
    }
    return bo;
}

std::shared_ptr<Allocation> Device::allocate_sparse(uint64_t count)
{
    if (!sparse_supported())
        throw std::invalid_argument("this kernel has no sparse objects");
    if (!count || count > memory->max_bo_bytes)
        throw std::invalid_argument("invalid sparse allocation size");
    const uint64_t mapped = (count + page - 1) & ~(page - 1);
    const bool coherent = memory->gpu.flags & NativeAdrenoDeviceCachedCoherent;
    auto bo = std::make_shared<Allocation>();
    bo->memory = memory;
    bo->deferred_free.emplace_back();
    bo->mapped = bo->length = mapped;
    bo->sparse = true;
    bo->sparse_sequence = std::make_shared<std::atomic<uint64_t>>(UINT64_MAX);
    auto& io = *memory->transport;
    NativeAdrenoAbiBoAllocReply result{};
    check(io.request(NativeAdrenoMethodBoAlloc, NativeAdrenoAbiBoAlloc{mapped, 12, NativeAdrenoBoAllocSparse}, result),
          "PianoA830 sparse BoAlloc");
    if (!result.handle)
        throw std::runtime_error("PianoA830 returned an empty sparse BO handle");
    bo->handle = result.handle;
    bo->address = memory->reserve(mapped, IovaPlacement::Low);
    NativeAdrenoAbiBoMapReply map{};
    check(io.request(NativeAdrenoMethodBoMap,
                     NativeAdrenoAbiBoMap{bo->handle, bo->address, 3u, coherent ? 1u : 0u, coherent ? 3u : 2u, 0}, map),
          "PianoA830 sparse BoMap");
    if (map.iova != bo->address)
        throw std::runtime_error("PianoA830 changed a sparse BO IOVA");
    return bo;
}

void Device::bind_pages(const Allocation& sparse, const Allocation* source, uint32_t first, std::span<const tex::PagePair> pages)
{
    if (!sparse.sparse || (source && (source->sparse || source->imported)))
        throw std::invalid_argument("invalid memory for a sparse resource");
    NativeAdrenoAbiBoBind request{.handle = sparse.handle, .memory = source ? source->handle : 0};
    const auto send = [&] {
        // Any ring using the shared address space can keep a change busy.
        auto status = memory->transport->send(NativeAdrenoMethodBoBind, request);
        for (unsigned attempt = 0; status == kIOReturnBusy && attempt < 1000; ++attempt) {
            usleep(1000);
            status = memory->transport->send(NativeAdrenoMethodBoBind, request);
        }
        check(status, "PianoA830 BoBind");
        std::ranges::fill(std::span(request.ranges, request.count), NativeAdrenoAbiBindRange{});
        request.count = 0;
    };
    for (const auto& pair : pages) {
        const uint32_t from = source ? first + pair.memory_page : 0;
        if (request.count) {
            auto& last = request.ranges[request.count - 1];
            if (last.page + last.pages == pair.page && (!source || last.memory_page + last.pages == from)) {
                ++last.pages;
                continue;
            }
            if (request.count == NativeAdrenoAbiMaxBindRanges)
                send();
        }
        request.ranges[request.count++] = {pair.page, from, 1, 0};
    }
    if (request.count)
        send();
}

std::shared_ptr<Allocation> Device::take_transient(uint64_t count, bool single_ib, bool blit, TransientReuse reuse)
{
    const uint64_t maximum = memory->max_bo_bytes;
    if (!count || count > maximum)
        throw std::invalid_argument("invalid render buffer size");
    const uint64_t rounded = (count + page - 1) & ~(page - 1);
    if (rounded > maximum)
        throw std::invalid_argument("render allocation exceeds the page-aligned BO limit");
    const uint64_t needed_mapped = rounded;
    const uint64_t max_mapped = std::max<uint64_t>(needed_mapped * 2, needed_mapped + (64u << 10));

    const auto take_cached = [&]() -> std::shared_ptr<Allocation> {
        if (reuse == TransientReuse::Fresh)
            return {};
        std::lock_guard lock(transient_pool_mutex);
        // The newest that fits: the BOs the current load does not need keep their old stamps and expire.
        auto best = transient_pool.end();
        for (auto entry = transient_pool.end(); entry != transient_pool.begin();) {
            const auto& candidate = (--entry)->bo;
            if (candidate->mapped < needed_mapped || candidate->mapped > max_mapped)
                continue;
            if (single_ib && (candidate->address >> 32) != ((candidate->address + candidate->mapped - 1) >> 32))
                continue;
            if (best == transient_pool.end() || candidate->mapped < best->bo->mapped)
                best = entry;
            if (candidate->mapped == needed_mapped)
                break;
        }
        if (best == transient_pool.end())
            return {};
        auto bo = std::move(best->bo);
        transient_pool_bytes -= bo->mapped;
        transient_pool.erase(best);
        return bo;
    };
    auto bo = take_cached();
    if (!bo && reuse == TransientReuse::Cached) {
        std::vector<PendingSubmission> retired;
        {
            std::lock_guard guard(queue);
            refresh_transient_info_locked(TransientCredit::Clock::now());
            if (!recovery_pending)
                poll_completed_locked(retired, true);
        }
        retired.clear(); // Return newly retired mappings before testing the pool again.
        bo = take_cached();
    }
    if (!bo) {
        ++transient_pool_misses;
        const auto grow = [&] {
            auto new_bo = allocate(count, {}, {}, false, 0,
                                   single_ib ? IovaPlacement::SingleIb : IovaPlacement::Low);
            new_bo->transient = true;
            ++memory->transient_allocs;
            return new_bo;
        };
        while (!bo) {
            try {
                return grow();
            } catch (const ApertureExhausted&) {
                if (!retire_for_transient_allocation())
                    throw;
            } catch (const std::system_error& error) {
                if ((error.code().value() != kIOReturnNoMemory && error.code().value() != kIOReturnNoResources) ||
                    !retire_for_transient_allocation())
                    throw;
            }
            bo = take_cached();
        }
    }
    ++transient_pool_hits;
    if (blit)
        blit_transient_bo_reuses.fetch_add(1, std::memory_order_relaxed);
    bo->length = count;
    bo->arena = false;
    return bo;
}

std::shared_ptr<EncodeScratch> Device::take_scratch()
{
    std::lock_guard lock(encode_scratch_mutex);
    if (encode_scratches.empty())
        return {};
    auto scratch = std::move(encode_scratches.back());
    encode_scratches.pop_back();
    return scratch;
}

void Device::give_scratch(std::shared_ptr<EncodeScratch> scratch) noexcept
{
    std::lock_guard lock(encode_scratch_mutex);
    try {
        encode_scratches.push_back(std::move(scratch));
    } catch (const std::bad_alloc&) {
        // Kept to be used again only.
    }
}

RenderBuffer Device::pass_scratch(size_t rank, uint64_t bytes)
{
    std::shared_ptr<Allocation> outgrown; // freed outside the lock
    {
        std::lock_guard lock(transient_pool_mutex);
        auto& scratch = pass_scratches.at(rank);
        scratch.needed = std::max(scratch.needed, bytes);
        if (scratch.bo && scratch.bo->length >= bytes)
            return RenderBuffer(scratch.bo);
        outgrown = std::move(scratch.bo);
    }
    outgrown.reset();
    auto bo = take_transient(bytes, false, false, TransientReuse::Fresh);
    bo->transient = false; // not the storage of one job, and its end is not counted as one's
    --memory->transient_allocs;
    std::lock_guard lock(transient_pool_mutex);
    auto& scratch = pass_scratches[rank];
    if (transient_pool_closed)
        return RenderBuffer(std::move(bo));
    if (scratch.bo && scratch.bo->length >= bytes)
        return RenderBuffer(scratch.bo); // another encoder was first
    scratch.bo.swap(bo);
    arm_pass_scratch_timer_locked();
    return RenderBuffer(scratch.bo);
}

void Device::arm_pass_scratch_timer_locked()
{
    constexpr auto period_ns = std::chrono::nanoseconds(pass_scratch_period).count();
    if (pass_scratch_timer && !std::exchange(pass_scratch_timer_armed, true))
        dispatch_source_set_timer(pass_scratch_timer, dispatch_time(DISPATCH_TIME_NOW, period_ns),
                                  DISPATCH_TIME_FOREVER, period_ns / 4);
}

void Device::expire_pass_scratches()
{
    std::vector<std::shared_ptr<Allocation>> victims; // freed outside the lock
    std::lock_guard lock(transient_pool_mutex);
    pass_scratch_timer_armed = false;
    for (auto& scratch : pass_scratches) {
        if (scratch.bo && std::exchange(scratch.needed, 0) < scratch.bo->length / 2)
            victims.push_back(std::move(scratch.bo));
        if (scratch.bo)
            arm_pass_scratch_timer_locked();
    }
}

bool Device::retire_for_transient_allocation()
{
    std::vector<PendingSubmission> retired;
    std::lock_guard guard(queue);
    if (lost)
        return false;
    // A queued chunk can hold the oldest command's BOs even after its submitted chunks retire.
    if (!batch.empty() && (pending.empty() || std::ranges::any_of(batch, [&](const PendingSubmission& entry) {
            return entry.commands == pending.front().commands;
        })))
        flush_batch_locked(retired);
    if (pending.empty())
        return !retired.empty();
    // The earliest command may hold several chunks. Reap through its last
    // submitted job so its BOs can actually return to the pool.
    size_t count = pending.size();
    while (pending[count - 1].commands != pending.front().commands)
        --count;
    ++batch_stats.transient_allocation_waits;
    WaitSiteScope site(*this, BatchStats::site_transient);
    retire_through_job_locked(count, retired);
    return true;
}

std::shared_ptr<Allocation> Device::allocate_transient(Chunk& chunk, uint64_t count, bool single_ib)
{
    const bool blit = chunk.submit_meta && chunk.submit_meta->blit_kind;
    auto bo = take_transient(count, single_ib, blit);
    if (bo->mapped <= max_transient_pool_bo_bytes)
        chunk.pooled_bos.push_back(bo);
    return bo;
}

std::shared_ptr<Allocation> Device::try_allocate_transient(Chunk& chunk, uint64_t count, bool single_ib)
{
    if (((count + page - 1) & ~(page - 1)) > memory->max_bo_bytes)
        return {};
    try {
        return allocate_transient(chunk, count, single_ib);
    } catch (const ApertureExhausted&) {
        return {};
    } catch (const std::system_error& error) {
        if (error.code().value() == kIOReturnNoMemory || error.code().value() == kIOReturnNoResources)
            return {};
        throw;
    }
}

void Device::prepare_lrz(Chunk& chunk)
{
    const auto& state = chunk.lrz;
    if (!state || state->invalidated)
        return;
    if (recovery_pending || state->generation != lrz_generation.load(std::memory_order_relaxed)) {
        // The caller owns queue and no job can be reading these IBs. A
        // resubmission has already retired its preceding use of this storage.
        for (const auto& [word, disabled] : state->patches)
            *word = disabled;
        state->invalidated = true;
        lrz_invalidations[size_t(LrzReason::Recovery)].fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const auto& layout = state->layout;
    auto* const base = state->storage->cpu;
    // Reset FC flags and per-slice metadata, including the BR/BV buffer
    // selectors, even when the transient comes from a previous pass.
    std::memset(base + 2ull * layout.buffer_bytes, 0, lrz::fc_storage_bytes);
    // Turnip fills the slices outside flag RAM with a linear Z16 clear.
    // For this private mapped BO we can do the same before either pipe runs.
    if (layout.fc_bytes != layout.fc_full_bytes) {
        for (uint32_t layer = 0; layer < state->layers; ++layer) {
            const auto first = layout.first_uncovered(layer);
            if (first == layout.layer_pitch)
                continue;
            auto* dst = base + layer * layout.layer_pitch + first;
            const auto entries = (layout.layer_pitch - first) / sizeof(uint16_t);
            std::fill_n(reinterpret_cast<uint16_t*>(dst), entries, state->uncovered_clear);
            std::fill_n(reinterpret_cast<uint16_t*>(dst + layout.buffer_bytes), entries, state->uncovered_clear);
        }
    }
}

void Device::recycle_transient(std::shared_ptr<Allocation> bo) noexcept
{
    if (!bo || bo->imported || bo->read_only || bo->tag || !bo->handle || !bo->cpu ||
        bo->mapped > max_transient_pool_bo_bytes)
        return;
    {
        std::lock_guard lock(transient_pool_mutex);
        if (!transient_pool_closed && pool_pressure < NativeAdrenoPressureWarning &&
            memory_pressure < NativeAdrenoPressureWarning && transient_pool.size() < max_transient_pool_bos &&
            transient_pool_bytes + bo->mapped <= max_transient_pool_bytes) {
            try {
                const bool arm_timer = transient_pool.empty() && idle_pool_timer;
                transient_pool.push_back({bo, pool_now()});
                transient_pool_bytes += bo->mapped;
                if (arm_timer) {
                    constexpr auto idle_ns = std::chrono::nanoseconds(TransientCredit::sample_period).count();
                    dispatch_source_set_timer(idle_pool_timer, dispatch_time(DISPATCH_TIME_NOW, idle_ns),
                                              DISPATCH_TIME_FOREVER, idle_ns);
                }
            } catch (const std::bad_alloc&) {
                // The pool is optional under host memory pressure.
            }
            return;
        }
    }
}

void Device::expire_transient_pool()
{
    std::list<PooledTransient> victims;
    {
        std::lock_guard lock(transient_pool_mutex);
        const auto now = TransientCredit::Clock::now();
        const auto cutoff = now - TransientCredit::sample_period;
        auto live = transient_pool.begin();
        while (live != transient_pool.end() && live->recycled_at <= cutoff) {
            transient_pool_bytes -= live->bo->mapped;
            ++live;
        }
        victims.splice(victims.end(), transient_pool, transient_pool.begin(), live);
        if (idle_pool_timer && !transient_pool.empty()) {
            const auto remaining = transient_pool.front().recycled_at - cutoff;
            const auto delay = std::chrono::duration_cast<std::chrono::nanoseconds>(remaining).count();
            dispatch_source_set_timer(idle_pool_timer, dispatch_time(DISPATCH_TIME_NOW, delay),
                                      DISPATCH_TIME_FOREVER, delay);
        }
    }
}

size_t Device::purge_transient_pool(bool close)
{
    std::list<PooledTransient> victims;
    std::array<PassScratch, max_pass_scratches> scratches; // the next pass takes a new one
    {
        std::lock_guard lock(transient_pool_mutex);
        if (close)
            transient_pool_closed = true;
        victims.swap(transient_pool);
        transient_pool_bytes = 0;
        scratches.swap(pass_scratches);
    }
    return victims.size() + size_t(std::ranges::count_if(scratches, [](const auto& scratch) { return scratch.bo != nullptr; }));
}

void Device::recycle_chunk(Chunk& chunk) noexcept
{
    auto pooled = std::move(chunk.pooled_bos);
    chunk.overflow.reset();
    chunk.accesses.clear();
    for (auto& bo : pooled)
        if (bo.use_count() == 1)
            recycle_transient(std::move(bo));
}

std::shared_ptr<UploadArena> Device::upload_arena(const std::weak_ptr<Device>& self)
{
    auto* completion = RenderResidencyScope::completion_.get();
    if (completion)
        if (auto arena = completion->uploads.lock())
            return arena;
    auto arena = std::make_shared<UploadArena>(self, upload_arena_step.load(std::memory_order_relaxed));
    if (completion)
        completion->uploads = arena;
    return arena;
}

void Device::count_command_buffer_bytes(uint64_t bytes)
{
    auto* completion = RenderResidencyScope::completion_.get();
    if (!completion || !std::exchange(completion->counted, true))
        upload_command_buffers.fetch_add(1, std::memory_order_relaxed);
    command_buffer_transient_bytes.fetch_add(bytes, std::memory_order_relaxed);
    const uint64_t total = completion ? (completion->transient_bytes += bytes) : bytes;
    uint64_t peak = peak_command_buffer_transient_bytes.load(std::memory_order_relaxed);
    while (peak < total && !peak_command_buffer_transient_bytes.compare_exchange_weak(peak, total,
                                                                                       std::memory_order_relaxed)) {
    }
}

namespace {
constexpr uint64_t round_up(uint64_t value, uint64_t to)
{
    return (value + to - 1) & ~(to - 1);
}
} // namespace

std::shared_ptr<Allocation> UploadArena::take(Device& owner, uint64_t bytes, bool single_ib)
{
    auto bo = owner.take_transient(bytes, single_ib, false);
    // A pooled BO can be up to twice the request and the arena bumps to its mapped end: the whole BO is the
    // logical allocation, so the submit-time checks (live_mapping) cover every range the arena hands out.
    bo->length = bo->mapped;
    bo->arena = true;
    bos.reserve(bos.size() + 1);
    if (bos.empty())
        owner.upload_arenas.fetch_add(1, std::memory_order_relaxed);
    owner.upload_arena_bos.fetch_add(1, std::memory_order_relaxed);
    owner.upload_arena_bytes.fetch_add(bo->mapped, std::memory_order_relaxed);
    uncharged += bo->mapped;
    bos.push_back(bo);
    return bo;
}

unsigned WordSteps::kind(uint64_t first_bytes) noexcept
{
    return std::min(unsigned(std::bit_width(first_bytes / page)), kinds - 1);
}

uint64_t WordSteps::first(unsigned kind) const noexcept
{
    const auto& [last, before] = extents_[kind];
    return std::min(last.load(std::memory_order_relaxed), before.load(std::memory_order_relaxed));
}

void WordSteps::learn(unsigned kind, uint64_t extent) noexcept
{
    auto& [last, before] = extents_[kind];
    before.store(last.exchange(extent, std::memory_order_relaxed), std::memory_order_relaxed);
}

void UploadArena::next_words(Device& owner, uint64_t bytes)
{
    if (!words.current) {
        word_class = WordSteps::kind(bytes);
        words.step = owner.word_steps.first(word_class);
    }
    const uint64_t size = round_up(std::max(words.step, bytes), page);
    auto bo = take(owner, size, true);
    words.before += std::exchange(words.used, 0);
    words.current = std::move(bo);
    words.step = std::min(size * 4, max_step);
}

UploadArena::Range UploadArena::allocate(Device& owner, uint64_t bytes, uint32_t alignment, bool gpu_writes)
{
    const uint64_t align = std::max<uint64_t>(alignment ? alignment : 1, gpu_writes ? write_isolation : 1);
    owner.upload_arena_used_bytes.fetch_add(bytes, std::memory_order_relaxed);
    const auto& current = uploads.current;
    uint64_t at = round_up(uploads.used, align);
    if (!current || at > current->mapped || bytes > current->mapped - at) {
        const uint64_t exact = round_up(bytes, page);
        if (exact > uploads.step)
            return {take(owner, exact, false), 0}; // A dedicated BO; small allocations stay in the stream.
        auto bo = take(owner, uploads.step, false);
        uploads.before += std::exchange(uploads.used, 0); // the full stream BO's bytes, for the next arena's size
        uploads.current = std::move(bo);
        uploads.step = std::min(uploads.step * 2, max_step);
        at = 0;
    }
    uploads.used = gpu_writes ? round_up(at + bytes, write_isolation) : at + bytes;
    return {current, at};
}

UploadArena::~UploadArena()
{
    const auto dev = device.lock();
    if (!dev)
        return;
    // The next command buffer starts with what this one used, page-rounded.
    if (uploads.current)
        dev->upload_arena_step.store(std::clamp(round_up(uploads.before + uploads.used, page), uint64_t(page), max_step),
                                     std::memory_order_relaxed);
    if (words.current)
        dev->word_steps.learn(word_class, std::min(words.extent, max_step));
    uploads.current.reset();
    words.current.reset();
    if (unretired.load(std::memory_order_acquire))
        return; // A reader never retired OK: the kernel decides when the pages are free.
    for (auto& bo : bos)
        if (bo.use_count() == 1)
            dev->recycle_transient(std::move(bo));
}

ArenaWords::ArenaWords(Device& device, UploadArena& arena, size_t count) : device_(device), arena_(arena)
{
    auto& stream = arena_.words;
    const uint64_t at = round_up(stream.used, alignment), bytes = count * sizeof(uint32_t);
    if (!stream.current || at > stream.current->mapped || bytes > stream.current->mapped - at)
        arena_.next_words(device_, bytes);
    stream.extent = std::max(stream.extent, stream.before + round_up(stream.used, alignment) + bytes);
    bo_ = stream.current;
    begin_ = round_up(stream.used, alignment);
    data_ = reinterpret_cast<uint32_t*>(bo_->cpu + begin_);
    capacity_ = (bo_->mapped - begin_) / sizeof(uint32_t);
}

void ArenaWords::grow(size_t count)
{
    const auto full = std::move(bo_);
    arena_.next_words(device_, 2 * count * sizeof(uint32_t));
    bo_ = arena_.words.current;
    std::memcpy(bo_->cpu, data_, size_ * sizeof(uint32_t));
    data_ = reinterpret_cast<uint32_t*>(bo_->cpu);
    capacity_ = bo_->mapped / sizeof(uint32_t);
    // Nothing else is in the BO this stream has left: no job will hold it, so none is charged for it.
    if (!std::exchange(begin_, 0) && full.use_count() == 2) {
        std::erase(arena_.bos, full);
        arena_.uncharged -= std::min(arena_.uncharged, full->mapped);
        device_.recycle_transient(full);
    }
}

void ArenaWords::close(size_t bytes) noexcept
{
    auto& stream = arena_.words;
    bytes = std::max(size_ * sizeof(uint32_t), bytes);
    device_.upload_arena_used_bytes.fetch_add(bytes, std::memory_order_relaxed);
    stream.used = begin_ + bytes;
    stream.extent = std::max(stream.extent, stream.before + stream.used);
}

Commands::~Commands()
{
    if (uploads && std::ranges::any_of(chunks, [](const Chunk& chunk) {
            return chunk.submitted && !chunk.retired_ok;
        }))
        uploads->unretired.store(true, std::memory_order_release);
    // Nobody can tell when the GPU stops reading these: the arena behind them must not hand them out again.
    for (auto& chunk : chunks)
        if (chunk.compute && chunk.submitted && !chunk.settled)
            new std::shared_ptr<void>(std::move(chunk.compute));
    const auto dev = device.lock();
    if (!dev)
        return;
    const bool safe_staging = !staging_bos.empty() && std::ranges::all_of(chunks, [](const Chunk& chunk) {
        return !chunk.submitted || chunk.retired_ok;
    });
    if (safe_staging) {
        before.clear();
        after.clear();
    }
    for (auto& chunk : chunks) {
        if ((blit_writeback || chunk.submitted) && !chunk.retired_ok)
            continue;
        if (safe_staging || blit_writeback || !chunk.pooled_bos.empty())
            dev->recycle_chunk(chunk);
    }
    // A pass-wide staging BO can be shared by every chunk, or by CPU copy
    // hooks. Return it only after those owners and all GPU users are done.
    if (safe_staging)
        for (auto& bo : staging_bos)
            if (bo.use_count() == 1)
                dev->recycle_transient(std::move(bo));
    if (blit_writeback && blit_writeback.use_count() == 1)
        dev->recycle_transient(std::move(blit_writeback));
}

RenderBuffer Commands::allocate_staging(Device& device, uint64_t bytes)
{
    auto bo = device.take_transient(bytes, false, false);
    staging_bos.push_back(bo);
    return RenderBuffer(std::move(bo));
}

uint32_t Device::manifest_capacity() const
{
    return NativeAdrenoAbiMaxAccesses;
}

gfx::GpuRange range(const BufferView& view)
{
    const auto bytes = view.buffer.size();
    if (view.offset > bytes || view.length > bytes - view.offset ||
        (!view.buffer && (view.offset || view.length)))
        throw std::invalid_argument("render buffer view runs past its BO");
    return {view.buffer.gpu_address() + view.offset,
            view.length ? view.length : bytes - view.offset};
}

Access Commands::access(const BufferView& view, uint32_t flags) const
{
    const auto checked = range(view);
    if (!checked.bytes)
        throw std::invalid_argument("missing render BO range");
    auto bo = view.buffer.allocation_;
    const auto owner = device.lock();
    if (!owner || bo->memory != owner->memory)
        throw std::invalid_argument("render resource belongs to a different IOVA aperture");
    if (bo->read_only && (flags & NativeAdrenoAccessFlagWrite))
        throw std::invalid_argument("render writes a read-only BO");
    if (const auto& lease = view.buffer.lease_; lease && std::ranges::find(suballocations, lease) == suballocations.end())
        suballocations.push_back(lease);
    return {std::move(bo), flags};
}

void append_packet(a830::detail::WordStream& words, uint32_t opcode,
                   std::initializer_list<uint32_t> data)
{
    uint32_t header;
    if (AdrenoPM4Type7(opcode, uint32_t(data.size()), &header) != AdrenoPM4Success)
        throw std::logic_error("invalid direct render opcode");
    words.packet(header, data.begin(), data.size());
}

void append_registers(a830::detail::WordStream& words, uint32_t reg, std::span<const uint32_t> data)
{
    uint32_t header;
    if (AdrenoPM4Type4(reg, uint32_t(data.size()), &header) != AdrenoPM4Success)
        throw std::logic_error("invalid direct render register range");
    words.packet(header, data.data(), data.size());
}

namespace {

void add_access(Chunk& chunk, const std::shared_ptr<Allocation>& bo, uint32_t flags)
{
    const auto found = std::ranges::find(chunk.accesses, bo, &Access::allocation);
    if (found == chunk.accesses.end())
        chunk.accesses.push_back({bo, flags});
    else
        found->flags |= flags;
}

// The words that select BR, before which no time stamp may be written.
size_t thread_selection(std::span<const uint32_t> words)
{
    auto rest = words;
    a830::detail::Packet packet{};
    if (!a830::detail::read_packet(rest, packet) || packet.register_write || packet.id != CP_THREAD_CONTROL)
        throw std::logic_error("a render primary starts without its thread selection");
    return words.size() - rest.size();
}

} // namespace

void Device::finish_chunk(Chunk& chunk, PrimaryWords& primary, size_t reserve_bytes, const Allocation* private_write)
{
    namespace timing = a830::detail::timing;
    auto& words = primary.words;
    timing::append_end_sample(words);
    if (words.size() > 0xfffff)
        throw std::logic_error("render GPU endpoint stream exceeds the indirect buffer capacity");
    // The stamps lie outside the executed IB, on cache lines no word of this or a later chunk shares.
    constexpr uint64_t isolation = UploadArena::write_isolation;
    reserve_bytes = std::max(reserve_bytes, words.size() * sizeof(uint32_t));
    words.room(reserve_bytes / sizeof(uint32_t) - words.size() + 2 * isolation / sizeof(uint32_t));
    const auto& bo = words.bo();
    const uint64_t begin = words.address() - bo->address, stamps = round_up(begin + reserve_bytes, isolation);
    timing::bind_samples(words, primary.start, primary.stage_split, bo->address + stamps);
    words.close(stamps + isolation - begin);
    chunk.timestamps = bo->cpu + stamps;
    chunk.timestamp_count = primary.stage_split ? 3 : 2;
    add_access(chunk, bo, NativeAdrenoAccessFlagRead | NativeAdrenoAccessFlagWrite);
    chunk.wire.add({bo->handle, words.address(), words.size() * sizeof(uint32_t)});
    seal_chunk(chunk, private_write);
}

void Device::finish_copy_chunk(Commands& commands, Chunk& chunk, std::span<const uint32_t> words, size_t reserve_bytes)
{
    if (!commands.uploads)
        commands.uploads = upload_arena(commands.device);
    PrimaryWords primary(*this, *commands.uploads,
                         std::max(words.size(), reserve_bytes / sizeof(uint32_t)) +
                             a830::detail::timing::endpoint_words + 2 * UploadArena::write_isolation / sizeof(uint32_t));
    const auto selection = thread_selection(words);
    primary.words.append(words.first(selection));
    primary.started();
    primary.words.append(words.subspan(selection));
    finish_chunk(chunk, primary, reserve_bytes, commands.blit_writeback.get());
    chunk.transient_bytes += commands.uploads->claim();
}

bool Device::rewrite_queued_locked(const Commands::OpenUpload& open, std::span<const uint32_t> words)
{
    namespace timing = a830::detail::timing;
    auto& entry = batch.back();
    auto& chunk = entry.commands->chunks[entry.chunk];
    if (words.size_bytes() + timing::endpoint_words * sizeof(uint32_t) > Commands::OpenUpload::stream_bytes)
        return false;
    const uint64_t stamps = open.primary->address + uint64_t(chunk.timestamps - open.primary->cpu);
    const auto selection = thread_selection(words);
    a830::detail::HeapWords stream;
    stream.append(words.first(selection));
    timing::append_start_sample(stream);
    stream.append(words.subspan(selection));
    timing::append_end_sample(stream);
    timing::bind_samples(stream, selection, {}, stamps);
    std::memcpy(open.primary->cpu + open.stream, stream.data(), stream.words().size_bytes());
    chunk.wire.buffers[0].bytes = batch_wire.buffers[entry.primary_buffer].bytes = stream.words().size_bytes();
    return true;
}

Commands::OpenUpload* Device::open_upload_locked(const Allocation* target) const
{
    if (lost || recovery_pending || batch.empty())
        return nullptr;
    const auto& entry = batch.back();
    auto* open = entry.commands->open_upload.get();
    // One owner: the job's completion, residency and counters belong to the command buffer that queued it.
    if (!open || open->target != target || entry.residency != RenderResidencyScope::current_ ||
        entry.completion != RenderResidencyScope::completion_ || entry.stats != RenderResidencyScope::worker_stats())
        return nullptr;
    return open;
}

void Device::append_chunk_ibs(Commands& commands, Chunk& chunk, std::span<const std::vector<uint32_t>> ibs)
{
    auto& wire = chunk.wire;
    if (!wire.buffer_count)
        throw std::logic_error("render IBs appended to an unfinished chunk");
    if (ibs.size() > NativeAdrenoAbiMaxBuffers - wire.buffer_count)
        throw std::length_error("render chunk exceeds the PianoA830 IBs of one submission");
    for (const auto& words : ibs) {
        if (words.empty() || words.size() > 0xfffff) // CP_INDIRECT_BUFFER's dword count field
            throw std::logic_error("render IB outside the CP indirect buffer bounds");
        ArenaWords ib(*this, *commands.uploads, words.size());
        ib.append(words);
        ib.close();
        add_access(chunk, ib.bo(), NativeAdrenoAccessFlagRead);
        wire.add({ib.bo()->handle, ib.address(), words.size() * sizeof(uint32_t)});
    }
    if (ibs.empty())
        return;
    seal_chunk(chunk);
    chunk.transient_bytes += commands.uploads->claim();
}

void Device::seal_chunk(Chunk& chunk, const Allocation* private_write)
{
    chunk.access_indices.reset();
    auto& wire = chunk.wire;
    const auto executable = [&](uint64_t handle) {
        for (uint32_t i = 0; i < wire.buffer_count; ++i)
            if (wire.buffers[i].handle == handle)
                return true;
        return false;
    };
    // Everything a job asks of its chunks' accesses is worked out here, in one walk.
    size_t writes = 0;
    chunk.staging_imports = false;
    chunk.surface_writes.clear();
    chunk.pins.clear();
    chunk.pins.reserve(chunk.accesses.size());
    for (const auto& access : chunk.accesses) {
        auto* bo = access.allocation.get();
        if (bo->transient && std::ranges::find(chunk.transient_bos, bo) == chunk.transient_bos.end()) {
            chunk.transient_bos.push_back(bo);
            if (!bo->arena)
                chunk.transient_bytes += bo->mapped;
        }
        chunk.staging_imports |= bo->host && bo->host->staging;
        if (!executable(bo->handle))
            chunk.pins.push_back(bo->handle);
        if (access.flags & NativeAdrenoAccessFlagWrite) {
            ++writes;
            // The primary's timestamp tail and the private blit tag
            // belong to the command. Neither BO can back a surface.
            if (bo->handle != wire.buffers[0].handle && bo != private_write)
                chunk.surface_writes.push_back(bo);
        }
    }
    std::ranges::sort(chunk.pins);
    const auto duplicates = std::ranges::unique(chunk.pins);
    chunk.pins.erase(duplicates.begin(), duplicates.end());
    if (chunk.pins.size() > memory->pin_limit)
        throw std::length_error("too many BOs in the PianoA830 pin table");
    // The kext reads the access list for one thing: the write set of the per-surface fence
    // (NativeAdrenoUserClient::submitJob validates a read entry and drops it). Complete is
    // this driver's verdict that the list names every write (NativeAdrenoSurfaceFence.h). The
    // record carries at most NativeAdrenoAbiMaxAccesses (60) entries, so a chunk with more accesses than
    // that is submitted, not refused: every write is named first and reads take the entries
    // that remain. The flag clears only when a write itself did not fit; the kext then applies
    // its ring-wide rule to that fence. A chunk whose accesses all fit keeps its natural order.
    // submit_record() writes the entries.
    const size_t capacity = NativeAdrenoAbiMaxAccesses;
    wire.access_count = uint32_t(std::min(chunk.accesses.size(), capacity));
    wire.manifest_flags = NativeAdrenoManifestFlagHasManifest | (writes <= capacity ? NativeAdrenoManifestFlagComplete : 0u);
}

NativeAdrenoSubmitCommands submit_record(const Chunk& chunk)
{
    const auto& from = chunk.wire;
    NativeAdrenoSubmitCommands wire{};
    wire.buffer_count = from.buffer_count;
    wire.manifest_flags = from.manifest_flags;
    wire.queue = from.queue;
    wire.wait_fence = from.wait_fence;
    std::ranges::copy(from.buffers, wire.buffers);
    if (!from.manifest_flags)
        return wire;
    const bool trim = chunk.accesses.size() > NativeAdrenoAbiMaxAccesses;
    const auto name = [&](bool writers_only) {
        for (const auto& access : chunk.accesses) {
            const bool writer = (access.flags & NativeAdrenoAccessFlagWrite) != 0;
            if (wire.access_count == NativeAdrenoAbiMaxAccesses || (trim && writers_only != writer))
                continue;
            const auto& bo = *access.allocation;
            wire.accesses[wire.access_count++] = {bo.handle, 0, uint32_t(bo.mapped / page) | access.flags, bo.tag};
        }
    };
    if (trim)
        name(true);
    name(false);
    return wire;
}

RenderBuffer Device::coverage_buffer()
{
    std::lock_guard lock(tess_lock);
    if (!coverage_results)
        coverage_results = RenderBuffer(allocate(PassCoverage::shapes * sizeof(PassCoverage::Slot)));
    return coverage_results;
}

std::shared_ptr<Allocation> Device::tess_buffer()
{
    std::lock_guard lock(tess_lock);
    if (!tess_bo)
        tess_bo = allocate(gfx::tess_buffer_bytes);
    return tess_bo;
}

tiler::VscLayout Device::vsc_layout() const
{
    if (const auto layout = tiler::vsc_layout(vsc_draw_pitch.load(), vsc_prim_pitch.load()))
        return *layout;
    return *tiler::vsc_layout();
}

bool Device::grow_vsc(uint32_t used_draw_pitch, uint32_t used_prim_pitch, uint32_t draw_overflow,
                      uint32_t prim_overflow)
{
    const auto used = tiler::vsc_layout(used_draw_pitch ? used_draw_pitch : tiler::initial_draw_pitch,
                                        used_prim_pitch ? used_prim_pitch : tiler::initial_prim_pitch);
    const auto grown = used ? tiler::grow_vsc(*used, draw_overflow, prim_overflow) : std::nullopt;
    if (!grown)
        return false;
    const auto raise = [](std::atomic<uint32_t>& pitch, uint32_t want, uint32_t initial) {
        want = std::min(want, max_vsc_growth * (initial - tiler::vsc_pad) + tiler::vsc_pad);
        uint32_t current = pitch.load();
        while (current < want) {
            if (pitch.compare_exchange_weak(current, want))
                return true;
        }
        return false;
    };
    const bool draw_grew = raise(vsc_draw_pitch, grown->draw_pitch, tiler::initial_draw_pitch);
    const bool prim_grew = raise(vsc_prim_pitch, grown->prim_pitch, tiler::initial_prim_pitch);
    return draw_grew || prim_grew;
}

uint64_t Device::execute(const std::shared_ptr<Commands>& commands, std::vector<PendingSubmission>& retired,
                         bool pipelined, bool trace_submit)
{
    std::lock_guard guard(queue);
    if (lost)
        throw std::runtime_error("PianoA830 render queue is lost");
    if (!commands || commands->device.lock().get() != this)
        throw std::invalid_argument("render commands belong to a different engine");
    struct Executing {
        bool& flag;
        bool previous;
        ~Executing() { flag = previous; }
    } executing_scope{executing, std::exchange(executing, true)};
    if (commands->empty_sysmem_pass) {
        empty_sysmem_passes_elided.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    if (pipelined && !recovery_pending)
        poll_completed_locked(retired, true);
    if (std::exchange(commands->issued_once, true)) {
        // A replay of this exact object reuses its timestamp and scratch
        // storage. Retire its prior use before any CPU reset or GPU write.
        const auto same = [&](const PendingSubmission& entry) { return entry.commands == commands; };
        if (std::ranges::any_of(batch, same))
            flush_batch_locked(retired);
        size_t count = 0;
        for (size_t i = 0; i < pending.size(); ++i)
            if (same(pending[i]))
                count = i + 1;
        WaitSiteScope site(*this, BatchStats::site_replay);
        retire_through_job_locked(count, retired);
    }
    const bool can_pipeline = pipelined && !trace_submit && !recovery_pending;
    const bool cpu_upload = !commands->before.empty();
    const bool cpu_writeback = !commands->after.empty() ||
        std::ranges::any_of(commands->transfer_accesses, [](const Access& access) {
            return access.allocation->imported && (access.flags & NativeAdrenoAccessFlagWrite);
        });
    const bool cpu_transfers = cpu_upload || cpu_writeback || !commands->transfer_accesses.empty();
    if (can_pipeline && commands->chunks.empty())
        return 0;
    const auto lease = a830::detail::SubmitQueueScope::lease(*submit_queues);
    for (auto& chunk : commands->chunks)
        chunk.wire.queue = lease ? *lease : 0;
    // A pipelined run of self-contained sysmem passes shares kernel jobs: one
    // job per pass cost a kernel prologue (cache flush, invalidate, wait for
    // idle), a fence interrupt and a WaitFence each, ~60 per WindowServer
    // frame over a glass panel. The passes keep their own IBs, in order.
    const bool batch_ok = can_pipeline && !cpu_transfers &&
        std::ranges::all_of(commands->chunks, [](const Chunk& chunk) { return chunk.batchable; });
    if (batch_ok) {
        // The newest job this call submitted, 0 while its passes are queued.
        uint64_t last = 0;
        for (size_t index = 0; index < commands->chunks.size(); ++index) {
            auto& chunk = commands->chunks[index];
            // Reserve before changing the wire so each published IB has an owner.
            if (!batch.empty()) {
                if (batch.capacity() == batch.size())
                    batch.reserve(batch.size() * 2);
                const auto primary = batch_wire.buffer_count;
                const auto kind = chunk.wire.manifest_flags & ~NativeAdrenoManifestFlagComplete;
                const auto append = [&] {
                    if (primary == NativeAdrenoAbiMaxBuffers)
                        return false;
                    batch_pin_union.clear();
                    std::ranges::set_union(batch_pins, chunk.pins, std::back_inserter(batch_pin_union));
                    // A batch stops before its record leaves the band (a single larger job goes out of line, a batch is a
                    // choice); its manifest is packed later (pack_batch_manifest), at most a full one.
                    if (batch_pin_union.size() > memory->pin_limit ||
                        !a830::detail::submit_job_in_band(primary + 1, NativeAdrenoAbiMaxAccesses, batch_pin_union.size()))
                        return false;
                    batch_wire.buffers[batch_wire.buffer_count++] = chunk.wire.buffers[0];
                    batch_pins.swap(batch_pin_union);
                    return true;
                };
                if (batch_wire.manifest_flags != kind || batch.back().queue != lease) {
                    ++batch_stats.split_other;
                } else if (batch_wire.wait_fence || chunk.wire.wait_fence) {
                    ++batch_stats.split_fence;
                } else if (chunk.dispatches && batch_dispatches && batch_dispatches + chunk.dispatches > chunk.job_dispatches) {
                    ++batch_stats.split_dispatches;
                } else if (chunk.transient_bytes > transient_credit.batch_bytes -
                           std::min(batch_transient_bytes, transient_credit.batch_bytes)) {
                    ++batch_stats.split_memory;
                } else if ((batch_has_staging || chunk.staging_imports) &&
                           std::ranges::any_of(batch, [&](const PendingSubmission& entry) {
                               return staging_conflict(entry.commands->chunks[entry.chunk], chunk, true);
                           })) {
                    ++batch_stats.split_staging;
                } else if (append()) {
                    chunk.submitted = false;
                    chunk.retired_ok = chunk.settled = false;
                    batch.push_back({commands, RenderResidencyScope::current_, index, 0, primary,
                                     RenderResidencyScope::completion_, RenderResidencyScope::worker_stats(), lease});
                    batch_transient_bytes += chunk.transient_bytes;
                    batch_dispatches += chunk.dispatches;
                    batch_has_staging |= chunk.staging_imports;
                    continue;
                } else {
                    ++batch_stats.split_buffers;
                }
                last = flush_batch_locked(retired);
            }
            if (batch.capacity() == 0)
                batch.reserve(16);
            batch_pins.assign(chunk.pins.begin(), chunk.pins.end());
            batch_wire.buffer_count = chunk.wire.buffer_count;
            batch_wire.queue = chunk.wire.queue;
            batch_wire.wait_fence = chunk.wire.wait_fence;
            std::ranges::copy(chunk.wire.buffers, batch_wire.buffers);
            batch_wire.manifest_flags = chunk.wire.manifest_flags & ~NativeAdrenoManifestFlagComplete;
            chunk.submitted = false;
            chunk.retired_ok = chunk.settled = false;
            batch.push_back({commands, RenderResidencyScope::current_, index, 0, 0,
                             RenderResidencyScope::completion_, RenderResidencyScope::worker_stats(), lease});
            batch_transient_bytes = chunk.transient_bytes;
            batch_dispatches = chunk.dispatches;
            batch_has_staging = chunk.staging_imports;
        }
        return last;
    }
    if (!batch.empty() && !commands->chunks.empty())
        ++batch_stats.split_isolated;
    flush_batch_locked(retired);
    if ((!can_pipeline || cpu_upload) && !pending.empty()) {
        WaitSiteScope site(*this, cpu_upload ? BatchStats::site_upload : BatchStats::site_unpipelined);
        bool own_discarded = false;
        const auto waited = retire_prefix(pending.size(), retired, wait_ns, own_discarded);
        check(waited, "PianoA830 render WaitFence");
        if (own_discarded)
            check(NativeAdrenoAbiFenceDiscarded, "PianoA830 render fence discarded by GPU recovery");
    }
    uint64_t fence = 0;
    for (const auto& copy : commands->before) copy();
    for (size_t index = 0; index < commands->chunks.size(); ++index) {
        auto& chunk = commands->chunks[index];
        ++(chunk.compute ? batch_stats.batched_computes : batch_stats.unbatched_passes);
        const PendingSubmission entry{commands, RenderResidencyScope::current_, index, 0, 0,
                                      RenderResidencyScope::completion_, RenderResidencyScope::worker_stats(), lease};
        if (can_pipeline)
            retire_staging_locked(std::span(&entry, 1), retired);
        const auto job_bytes = admit_job_locked(std::span(&entry, 1), retired);
        auto wire = submit_record(chunk);
        const bool manifest = wire.manifest_flags != 0;
        if (manifest) {
            if (++sequence == 0)
                ++sequence;
            wire.manifest_seq = sequence;
        }
        if (chunk.overflow) {
            chunk.vsc_overflow_flags = 0;
            std::memset(chunk.overflow->cpu, 0, tiler::vsc_overflow_status_bytes);
            std::memset(chunk.overflow->cpu + tiler::vsc_overflow_status_bytes, 0xff,
                        tiler::vsc_overflow_bytes - tiler::vsc_overflow_status_bytes);
        }
        fold_batch_sync(chunk, Boundary::Isolated, Boundary::Isolated);
        std::memset(chunk.timestamps, 0xff, chunk.timestamp_count * sizeof(uint64_t));
        if (chunk.perf) {
            std::memset(chunk.perf->cpu, 0, perf::sample_bytes);
            if (chunk.perf->draw_cpu)
                std::memset(chunk.perf->draw_cpu, 0, chunk.perf->draw_bytes);
        }
        flush_imports(chunk, false);
        if (!chunk.descriptor_trace.empty() && trace && trace->descriptors()) {
            validate_descriptors(chunk);
            trace_descriptors(*trace, chunk, index, wire.manifest_seq);
        }
        const bool emit_submit = trace_submit && trace && trace->submits();
        struct SubmitLineGuard {
            RuntimeTrace* trace = nullptr;
            const Chunk* chunk = nullptr;
            size_t chunk_index = 0;
            uint64_t submit_id = 0;
            uint64_t seq = 0;
            uint64_t fence = 0;
            int64_t start_us = 0;
            uint64_t at_start_us = 0;
            bool ok = false;

            ~SubmitLineGuard()
            {
                if (!trace || !chunk)
                    return;
                const int64_t end_us = trace->wall_us();
                const uint64_t at_end_us = trace->uptime_us();
                const int64_t dur_us = end_us >= start_us ? end_us - start_us : 0;
                const char* mode = chunk->submit_meta ? chunk->submit_meta->mode : "blit";
                const uint32_t w = chunk->submit_meta ? chunk->submit_meta->width : 0;
                const uint32_t h = chunk->submit_meta ? chunk->submit_meta->height : 0;
                const uint32_t draws = chunk->submit_meta ? chunk->submit_meta->draw_count : 0;
                const uint32_t ablate = chunk->submit_meta ? chunk->submit_meta->ablate_mask : 0;
                const std::string_view pipes =
                    (chunk->submit_meta && !chunk->submit_meta->pipelines.empty())
                        ? std::string_view(chunk->submit_meta->pipelines)
                        : std::string_view("none");
                std::string line = "submit id=" + std::to_string(submit_id) +
                                   " seq=" + std::to_string(seq) +
                                   " fence=" + std::to_string(fence) +
                                   " start=" + RuntimeTrace::format_wall_time_us(start_us) +
                                   " end=" + RuntimeTrace::format_wall_time_us(end_us) +
                                   " dur_us=" + std::to_string(dur_us) +
                                   " pass=" + std::to_string(chunk->trace_pass) +
                                   " chunk=" + std::to_string(chunk_index) +
                                   " mode=" + mode +
                                   " size=" + std::to_string(w) + "x" + std::to_string(h) +
                                   " draws=" + std::to_string(draws) +
                                   " pipelines=" + std::string(pipes);
                if (ablate)
                    line += " ablate=" + RuntimeTrace::format_ablate_mask(ablate);
                if (chunk->submit_meta && chunk->submit_meta->blit_kind) {
                    const auto& bm = *chunk->submit_meta;
                    char hexbuf[64];
                    line += " path=";
                    line += bm.blit_origin ? bm.blit_origin : "blit";
                    line += ':';
                    line += bm.blit_kind;
                    line += " ops=" + std::to_string(bm.blit_ops);
                    line += " bytes=" + std::to_string(bm.blit_bytes);
                    std::snprintf(hexbuf, sizeof(hexbuf), " src=0x%llx dst=0x%llx",
                                  (unsigned long long)bm.blit_src,
                                  (unsigned long long)bm.blit_dst);
                    line += hexbuf;
                    if (bm.blit_src_pitch || bm.blit_dst_pitch) {
                        line += " pitch=" + std::to_string(bm.blit_src_pitch) + "/" +
                                std::to_string(bm.blit_dst_pitch);
                    }
                    line += " chunks=" + std::to_string(bm.blit_chunks);
                    line += " ib_dwords=" + std::to_string(bm.blit_ib_dwords);
                }
                // The access record as the kext receives it: entries named, then the
                // accesses the chunk has. Equal while every access fits; a lone draw
                // past the record names its writes and the reads that fit.
                if (chunk->wire.manifest_flags) {
                    line += " manifest=" + std::to_string(chunk->wire.access_count) + "/" +
                            std::to_string(chunk->accesses.size());
                    if (!(chunk->wire.manifest_flags & NativeAdrenoManifestFlagComplete))
                        line += " manifest_complete=0";
                }
                line += " submit_buffers=" + std::to_string(chunk->wire.buffer_count) +
                        " primary_dwords=" + std::to_string(chunk->wire.buffers[0].bytes / sizeof(uint32_t));
                // The IBs in wire order when the pass carries its staged stores' copies.
                if (chunk->edge_store_ibs) {
                    line += " ib_tags=pass";
                    for (uint32_t i = 0; i < chunk->edge_store_ibs; ++i)
                        line += ",edge-store";
                }
                line += " at_start_us=" + std::to_string(at_start_us) +
                        " at_end_us=" + std::to_string(at_end_us);
                // The IB's own begin/end samples (always-on counter): GPU time of the pass's
                // commands, without the kernel job prologue, fence interrupt and wakeup in dur_us.
                if (ok && chunk->timestamps) {
                    const auto begin = chunk->timestamp(0);
                    const auto end = chunk->timestamp(1);
                    if (begin != UINT64_MAX && end != UINT64_MAX) {
                        namespace timing = a830::detail::timing;
                        line += " gpu_us=" + std::to_string(timing::counter_delta(begin, end) * 1000000 /
                                                            timing::counter_frequency);
                    }
                }
                if (!ok)
                    line += " status=err";
                trace->emit(line);
            }
        } submit_guard;
        if (emit_submit) {
            submit_guard.trace = trace;
            submit_guard.chunk = &chunk;
            submit_guard.chunk_index = index;
            submit_guard.submit_id = trace->next_submit_id();
            submit_guard.seq = wire.manifest_seq;
            submit_guard.start_us = trace->wall_us();
            submit_guard.at_start_us = trace->uptime_us();
        }
        stranded.reserve(stranded.size() + 1);
        __asm__ volatile("dmb oshst" ::: "memory");
        chunk.retired_ok = chunk.settled = false;
        NativeAdrenoAbiSubmitReply result{};
        IOReturn status = kIOReturnSuccess;
        bool accepted = false, issued = false;
        const auto accept = [&](uint64_t accepted_fence) {
            accepted = true;
            auto held = entry;
            held.fence = accepted_fence;
            note_issue(held);
            try {
                pending.push_back(std::move(held));
                pending_staging_chunks += chunk.staging_imports;
            } catch (...) {
                // The enqueue happened even if userland ran out of memory
                // recording it. The preallocated hold needs no allocation.
                stranded.push_back(std::move(held));
                lose();
                throw;
            }
        };
        try {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::nanoseconds(wait_ns);
            do {
                if (chunk.lrz) {
                    prepare_lrz(chunk);
                    __asm__ volatile("dmb oshst" ::: "memory");
                }
                chunk.submitted = true;
                status = submit_job_locked(wire, chunk.pins, job_bytes, result);
                if (status != kIOReturnBusy) {
                    issued = true;
                    break;
                }
                note_kernel_busy_locked(job_bytes);
                const auto busy_started = std::chrono::steady_clock::now();
                chunk.submitted = false;
                result = {};
                if (!pending.empty()) {
                    const auto now = std::chrono::steady_clock::now();
                    if (now >= deadline)
                        break;
                    const uint64_t remaining = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        deadline - now).count());
                    bool own_discarded = false;
                    WaitSiteScope site(*this, BatchStats::site_busy);
                    const auto waited = retire_prefix(oldest_job_entries(pending), retired, remaining, own_discarded);
                    batch_stats.kernel_busy_wait_us += uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - busy_started).count());
                    check(waited, "PianoA830 render WaitFence");
                    if (own_discarded)
                        check(NativeAdrenoAbiFenceDiscarded, "PianoA830 render fence discarded by GPU recovery");
                    continue;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                batch_stats.kernel_busy_wait_us += uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - busy_started).count());
            } while (std::chrono::steady_clock::now() < deadline);
            // The recovery gate can close before this queue has any fence
            // to poll, for example after a fault on another connection.
            if (status == kIOReturnNotResponding && !result.fence)
                lrz_generation.fetch_add(1, std::memory_order_relaxed);
            check(status, "PianoA830 render Submit");
            if (!result.fence || result.fence > UINT32_MAX)
                throw std::runtime_error("PianoA830 returned an invalid render fence");
            accept(result.fence);
            fence = result.fence;
            record_inflight_locked();
            submit_guard.fence = fence;
        } catch (...) {
            if (!accepted) {
                if (submit_may_have_committed(issued, status, result.fence)) {
                    accept(result.fence);
                    lose();
                } else {
                    chunk.submitted = false;
                }
            }
            throw;
        }
        if (!can_pipeline) {
            bool own_discarded = false;
            WaitSiteScope site(*this, BatchStats::site_unpipelined);
            const auto waited = retire_prefix(pending.size(), retired, wait_ns, own_discarded);
            check(waited, "PianoA830 render WaitFence");
            if (own_discarded)
                check(NativeAdrenoAbiFenceDiscarded, "PianoA830 render fence discarded by GPU recovery");
            submit_guard.ok = true;
            if (emit_submit && chunk.vsc_overflow_flags)
                trace->emit("gmem-vsc-fallback pass=" + std::to_string(chunk.trace_pass) +
                            " chunk=" + std::to_string(index) +
                            " draw=" + std::to_string(bool(chunk.vsc_overflow_flags & 1)) +
                            " prim=" + std::to_string(bool(chunk.vsc_overflow_flags & 2)));
        }
    }
    // CPU copy-back observes the entire pass. Its GPU-only chunks can queue
    // in order without a CPU round trip at each split.
    if (can_pipeline && cpu_writeback && !pending.empty()) {
        WaitSiteScope site(*this, BatchStats::site_writeback);
        retire_through_job_locked(pending.size(), retired);
    }
    // One of these jobs may have been retired while a later one was on its way to the kernel.
    if (std::ranges::any_of(commands->chunks, [](const Chunk& chunk) { return chunk.settled && !chunk.retired_ok; }))
        check(NativeAdrenoAbiFenceDiscarded, "PianoA830 render fence discarded by GPU recovery");
    // Publish temporary attachments only after all fences succeed.
    for (const auto& copy : commands->after) copy();
    for (const auto& access : commands->transfer_accesses)
        if (access.allocation->imported && (access.flags & NativeAdrenoAccessFlagWrite))
            access.allocation->host->sync(false);
    return fence;
}

// Retire only whole jobs and only with a confirmed kernel outcome. The IB's
// GPU timestamps precede the ring fence and can survive a discarded job.
void Device::poll_completed_locked(std::vector<PendingSubmission>& retired, bool ready_hint)
{
    if (lost)
        return;
    while (!pending.empty()) {
        const size_t count = oldest_job_entries(pending);
        if (ready_hint) {
            const auto& last = pending[count - 1];
            const auto& chunk = last.commands->chunks[last.chunk];
            __asm__ volatile("dmb osh" ::: "memory");
            if (chunk.timestamp(1) == UINT64_MAX)
                return;
        }
        bool discarded = false;
        const auto status = retire_prefix(count, retired, 0, discarded);
        if (status == kIOReturnTimeout || status == kIOReturnNotResponding)
            return;
        check(status, "PianoA830 render fence poll");
        if (discarded && std::ranges::any_of(std::span(retired).last(count), [](const auto& entry) {
                return !entry.completion;
            }))
            check(NativeAdrenoAbiFenceDiscarded, "PianoA830 render fence discarded by GPU recovery");
    }
}

uint64_t Device::admit_job_locked(std::span<const PendingSubmission> entries, std::vector<PendingSubmission>& retired)
{
    const auto now = TransientCredit::Clock::now();
    refresh_transient_info_locked(now);
    const auto pressure = std::max(transient_info.pressure, memory_pressure.load());
    const auto limit = pressure >= NativeAdrenoPressureCritical ? 0 :
        transient_info.overlap_bytes >> (pressure - transient_info.pressure);
    const auto credit = transient_credit.current(now, limit);
    batch_stats.credit_bytes = credit;
    batch_stats.credit_peak_bytes = std::max(batch_stats.credit_peak_bytes, credit);
    const auto measure = [&] {
        uint64_t job_bytes = 0, additional_bytes = 0;
        // Measure the union without allocating on the submit path. Count a
        // shared temporary once, even across chunks with different fences.
        for (const auto& entry : entries) {
            for (auto* bo : entry.commands->chunks[entry.chunk].transient_bos) {
                if (std::exchange(bo->measuring_transient, true))
                    continue;
                job_bytes += bo->mapped;
                if (!bo->transient_refs)
                    additional_bytes += bo->mapped;
            }
        }
        for (const auto& entry : entries)
            for (auto* bo : entry.commands->chunks[entry.chunk].transient_bos)
                bo->measuring_transient = false;
        return std::pair{job_bytes, pending_transient_bytes + additional_bytes};
    };
    auto [job_bytes, demand] = measure();
    // Use the prior credit for the entire admission. This demand shapes the
    // next job even when we have to retire older work to admit it now.
    transient_credit.observe(demand, now, limit);
    while (!pending.empty()) {
        const bool over_credit = demand > credit;
        if (!over_credit && inflight_jobs(pending) < transient_info.job_slots)
            break;
        const auto started = std::chrono::steady_clock::now();
        WaitSiteScope site(*this, BatchStats::site_slot);
        retire_through_job_locked(oldest_job_entries(pending), retired);
        const auto elapsed = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - started).count());
        if (over_credit) {
            ++batch_stats.memory_waits;
            batch_stats.memory_wait_us += elapsed;
        } else {
            ++batch_stats.slot_waits;
            batch_stats.slot_wait_us += elapsed;
        }
        demand = measure().second;
    }
    return job_bytes;
}

IOReturn Device::submit_job_locked(const NativeAdrenoSubmitCommands& wire, std::span<const uint64_t> pins,
                                   uint64_t bytes, NativeAdrenoAbiSubmitReply& reply)
{
    const auto started = std::chrono::steady_clock::now();
    IOReturn status;
    {
        QueueLock::KernelCall call(queue);
        status = memory->transport->submit_job(wire, pins, bytes, reply);
    }
    const auto ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - started).count());
    ++batch_stats.submit_calls;
    submit_call_ns += ns;
    submit_call_max_ns = std::max(submit_call_max_ns, ns);
    return status;
}

void Device::note_kernel_busy_locked(uint64_t job_bytes)
{
    ++batch_stats.kernel_busy;
    // NativeAdrenoSubmit::transientOverLocked refuses bytes when charge + bytes exceeds the budget and
    // something is charged. The kernel charges every unretired job's declared bytes; the union of our
    // pending mappings is a lower bound of our part.
    if (job_bytes && pending_transient_bytes &&
        job_bytes > transient_info.overlap_bytes - std::min(transient_info.overlap_bytes, pending_transient_bytes))
        ++batch_stats.kernel_busy_own_over;
}

BatchStats Device::snapshot_batch_stats()
{
    std::lock_guard lock(queue);
    auto stats = batch_stats;
    stats.transient_allocs = memory->transient_allocs.load(std::memory_order_relaxed);
    stats.transient_unmaps = memory->transient_unmaps.load(std::memory_order_relaxed);
    stats.transient_pool_hits = transient_pool_hits.load(std::memory_order_relaxed);
    stats.transient_pool_misses = transient_pool_misses.load(std::memory_order_relaxed);
    stats.overlap_bytes = transient_info.overlap_bytes;
    stats.kernel_inflight_bytes = transient_info.inflight_bytes;
    stats.pressure = std::max(transient_info.pressure, memory_pressure.load(std::memory_order_relaxed));
    stats.submit_call_us = submit_call_ns / 1000;
    stats.submit_call_max_us = submit_call_max_ns / 1000;
    stats.upload_command_buffers = upload_command_buffers.load(std::memory_order_relaxed);
    stats.upload_arenas = upload_arenas.load(std::memory_order_relaxed);
    stats.upload_arena_bos = upload_arena_bos.load(std::memory_order_relaxed);
    stats.upload_arena_bytes = upload_arena_bytes.load(std::memory_order_relaxed);
    stats.upload_arena_used_bytes = upload_arena_used_bytes.load(std::memory_order_relaxed);
    stats.command_buffer_transient_bytes = command_buffer_transient_bytes.load(std::memory_order_relaxed);
    stats.peak_command_buffer_transient_bytes = peak_command_buffer_transient_bytes.load(std::memory_order_relaxed);
    return stats;
}

void Device::record_inflight_locked()
{
    batch_stats.peak_inflight_jobs = std::max(batch_stats.peak_inflight_jobs, uint64_t(inflight_jobs(pending)));
    batch_stats.peak_inflight_transient_bytes = std::max(batch_stats.peak_inflight_transient_bytes,
                                                        pending_transient_bytes);
}

void Device::retire_through_job_locked(size_t count, std::vector<PendingSubmission>& retired)
{
    if (!count)
        return;
    while (count < pending.size() && pending[count].fence == pending[count - 1].fence)
        ++count;
    bool own_discarded = false;
    const auto status = retire_prefix(count, retired, wait_ns, own_discarded);
    check(status, "PianoA830 render WaitFence");
    if (own_discarded)
        check(NativeAdrenoAbiFenceDiscarded, "PianoA830 render fence discarded by GPU recovery");
}

void Device::retire_staging_locked(std::span<const PendingSubmission> entries,
                                   std::vector<PendingSubmission>& retired)
{
    if (pending.empty() || (!pending_staging_chunks &&
        std::ranges::none_of(entries, [](const PendingSubmission& entry) {
            return entry.commands->chunks[entry.chunk].staging_imports;
        })))
        return;
    size_t count = 0;
    for (size_t i = 0; i < pending.size(); ++i) {
        const auto& older = pending[i].commands->chunks[pending[i].chunk];
        if (std::ranges::any_of(entries, [&](const PendingSubmission& entry) {
                return staging_conflict(older, entry.commands->chunks[entry.chunk], false);
            }))
            count = i + 1;
    }
    if (count) {
        ++batch_stats.staging_waits;
        WaitSiteScope site(*this, BatchStats::site_staging);
        retire_through_job_locked(count, retired);
    }
}

uint64_t Device::flush_batch_locked(std::vector<PendingSubmission>& retired)
{
    if (batch.empty())
        return 0;
    // The pressure wait may retire every pending entry, then fail before
    // submission. Reserve space to drop the unsent batch outside the lock.
    retired.reserve(retired.size() + pending.size() + batch.size());
    if (lost) {
        // Never submitted: nothing on the GPU references these chunks.
        for (auto& entry : batch)
            retired.push_back(std::move(entry));
        batch.clear();
        batch_wire = {};
        batch_pins.clear();
        batch_transient_bytes = 0;
        batch_dispatches = 0;
        batch_has_staging = false;
        throw std::runtime_error("PianoA830 render queue is lost");
    }
    auto entries = std::move(batch);
    batch.clear();
    auto wire = batch_wire;
    batch_wire = {};
    auto pins = std::move(batch_pins);
    // On any failure before the kernel accepted the job, the chunks were never
    // submitted: hand them to the caller for destruction outside the lock.
    struct Unsubmitted {
        std::vector<PendingSubmission>* entries;
        std::vector<PendingSubmission>& retired;
        ~Unsubmitted()
        {
            if (!entries)
                return;
            for (auto& entry : *entries) {
                entry.commands->chunks[entry.chunk].submitted = false;
                retired.push_back(std::move(entry));
            }
        }
    } unsubmitted{&entries, retired};
    const size_t blits = std::ranges::count_if(entries, [](const PendingSubmission& entry) {
        return bool(entry.commands->blit_writeback);
    });
    const size_t computes = std::ranges::count_if(entries, [](const PendingSubmission& entry) {
        return bool(entry.commands->chunks[entry.chunk].compute);
    });
    const size_t pass_count = entries.size() - blits - computes;
    batch_transient_bytes = 0;
    batch_dispatches = 0;
    const size_t staged = batch_has_staging ? std::ranges::count_if(entries, [](const PendingSubmission& entry) {
        return entry.commands->chunks[entry.chunk].staging_imports;
    }) : 0;
    batch_has_staging = false;
    retire_staging_locked(entries, retired);
    const auto job_bytes = admit_job_locked(entries, retired);
    if (wire.manifest_flags) {
        if (++sequence == 0)
            ++sequence;
        wire.manifest_seq = sequence;
    }
    const bool incomplete = wire.manifest_flags && !pack_batch_manifest(wire, entries);
    unsigned folded_pairs = 0;
    auto before = Boundary::Isolated;
    for (size_t index = 0; index < entries.size(); ++index) {
        auto& chunk = entries[index].commands->chunks[entries[index].chunk];
        const auto after = index + 1 < entries.size() ? boundary(entries[index], entries[index + 1]) : Boundary::Isolated;
        folded_pairs += shares_sync(after);
        fold_batch_sync(chunk, std::exchange(before, after), after);
        std::memset(chunk.timestamps, 0xff, chunk.timestamp_count * sizeof(uint64_t));
        if (chunk.perf) {
            std::memset(chunk.perf->cpu, 0, perf::sample_bytes);
            if (chunk.perf->draw_cpu)
                std::memset(chunk.perf->draw_cpu, 0, chunk.perf->draw_bytes);
        }
        flush_imports(chunk, false);
        if (!chunk.descriptor_trace.empty() && trace && trace->descriptors()) {
            validate_descriptors(chunk);
            trace_descriptors(*trace, chunk, index, wire.manifest_seq);
        }
    }
    // A job the kernel accepted but pending could not take is kept here; the
    // room is made before the submit so keeping it cannot fail.
    stranded.reserve(stranded.size() + entries.size());
    __asm__ volatile("dmb oshst" ::: "memory");
    for (auto& entry : entries)
        entry.commands->chunks[entry.chunk].submitted = true;
    NativeAdrenoAbiSubmitReply result{};
    IOReturn status = kIOReturnSuccess;
    bool accepted = false, issued = false;
    // The kernel holds the job from here: ownership moves to pending in one
    // step. A deque insert at its end has no effect when it throws, so a failed
    // growth moves nothing; the entries are then kept (stranded, quarantined at
    // teardown) and the queue is lost. The old per-entry push_back left moved-
    // from entries behind that the catch accepted again as null Commands
    // (Step 79 review P1).
    const auto accept = [&](uint64_t fence) {
        accepted = true;
        unsubmitted.entries = nullptr;
        for (auto& entry : entries) {
            entry.fence = fence;
            note_issue(entry);
        }
        try {
            pending.insert(pending.end(), std::make_move_iterator(entries.begin()),
                           std::make_move_iterator(entries.end()));
            pending_staging_chunks += staged;
            entries.clear();
        } catch (...) {
            for (auto& entry : entries)
                stranded.push_back(std::move(entry));   // reserved below, before the submit
            entries.clear();
            lose();
            throw;
        }
    };
    // An upload of a client's thread is no job of the command buffer this thread runs.
    std::atomic<uint32_t> other{0};
    std::optional<a830::driver_stats::JobAttribution> attribution;
    if (!entries.front().queue)
        attribution.emplace(other);
    try {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::nanoseconds(wait_ns);
        do {
            bool has_lrz = false;
            for (const auto& entry : entries) {
                auto& chunk = entry.commands->chunks[entry.chunk];
                if (chunk.lrz) {
                    prepare_lrz(chunk);
                    has_lrz = true;
                }
            }
            if (has_lrz)
                __asm__ volatile("dmb oshst" ::: "memory");
            status = submit_job_locked(wire, pins, job_bytes, result);
            if (status != kIOReturnBusy) {
                issued = true;
                break;
            }
            note_kernel_busy_locked(job_bytes);
            const auto busy_started = std::chrono::steady_clock::now();
            result = {};
            if (!pending.empty()) {
                const auto now = std::chrono::steady_clock::now();
                if (now >= deadline)
                    break;
                const uint64_t remaining = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                    deadline - now).count());
                bool own_discarded = false;
                WaitSiteScope site(*this, BatchStats::site_busy);
                const auto waited = retire_prefix(oldest_job_entries(pending), retired, remaining, own_discarded);
                batch_stats.kernel_busy_wait_us += uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - busy_started).count());
                check(waited, "PianoA830 render WaitFence");
                if (own_discarded)
                    check(NativeAdrenoAbiFenceDiscarded, "PianoA830 render fence discarded by GPU recovery");
                continue;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            batch_stats.kernel_busy_wait_us += uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - busy_started).count());
        } while (std::chrono::steady_clock::now() < deadline);
        if (status == kIOReturnNotResponding && !result.fence)
            lrz_generation.fetch_add(1, std::memory_order_relaxed);
        check(status, "PianoA830 render Submit");
        if (!result.fence || result.fence > UINT32_MAX)
            throw std::runtime_error("PianoA830 returned an invalid render fence");
        accept(result.fence);
        ++batch_stats.batched_jobs;
        batch_stats.batched_passes += pass_count;
        batch_stats.batched_blits += blits;
        batch_stats.batched_computes += computes;
        batch_stats.incomplete_manifests += incomplete;
        record_inflight_locked();
        if (folded_pairs)
            sysmem_batch_sync_pairs_folded.fetch_add(folded_pairs, std::memory_order_relaxed);
    } catch (...) {
        if (!accepted && submit_may_have_committed(issued, status, result.fence)) {
            accept(result.fence);
            lose();
        }
        throw;
    }
    return result.fence;
}

void Device::lose()
{
    if (!lost) {
        lost = true;
        lrz_generation.fetch_add(1, std::memory_order_relaxed);
        purge_transient_pool(true);
        memory->transport->abandon();
    }
}

void Device::begin_recovery()
{
    if (!std::exchange(recovery_pending, true))
        lrz_generation.fetch_add(1, std::memory_order_relaxed);
}

void Device::retire_chunk(PendingSubmission& entry)
{
    auto& chunk = entry.commands->chunks[entry.chunk];
    if (!lost)
        chunk.retired_ok = chunk.settled = true;
    flush_imports(chunk, true);
    const std::array<uint64_t, 2> ticks{chunk.timestamp(0), chunk.timestamp(1)};
    if (auto* stats = entry.stats; stats && entry.chunk < entry.commands->info.size() &&
        ticks[0] != UINT64_MAX && ticks[1] != UINT64_MAX) {
        stats->gpu_ticks += a830::detail::timing::counter_delta(ticks[0], ticks[1]);
        ++stats->gpu_timed_chunks;
        if (stats->last_gpu_fence != entry.fence) {
            stats->last_gpu_fence = entry.fence;
            ++stats->gpu_submissions;
        }
    }
    if (chunk.perf) {
        const bool timed = ticks[0] != UINT64_MAX && ticks[1] != UINT64_MAX;
        perf::Profiler::shared().retired(*chunk.perf, chunk.retired_ok,
                                         timed ? a830::detail::timing::counter_delta(ticks[0], ticks[1]) : 0,
                                         entry.fence);
    }
    a830::detail::timing::SubmissionTimes times{ticks[0], ticks[1], 0};
    switch (chunk.stage_stamps) {
    case Chunk::StageStamps::none:
        break;
    case Chunk::StageStamps::split: {
        uint64_t split = UINT64_MAX;
        if (chunk.timestamp_count > 2)
            std::memcpy(&split, chunk.timestamps + 2 * sizeof(uint64_t), sizeof(split));
        if (split != UINT64_MAX)
            times.vertex_end = times.fragment_begin = split;
        break;
    }
    case Chunk::StageStamps::draws:
        times.vertex_end = ticks[1];
        times.fragment_begin = ticks[0];
        break;
    case Chunk::StageStamps::drawless:
        times.fragment_begin = ticks[0];
        break;
    }
    const a830::detail::timing::TimedSubmission timing{.retired = times};
    if (entry.completion)
        entry.completion->timing->append(timing);
    else
        a830::detail::timing::record(timing);
    if (!chunk.overflow)
        return;
    std::array<uint32_t, 2> overflow;
    std::memcpy(overflow.data(), chunk.overflow->cpu, sizeof(overflow));
    if (overflow[0] || overflow[1]) {
        chunk.vsc_overflow_flags = unsigned(bool(overflow[0])) | (unsigned(bool(overflow[1])) << 1);
        const bool grew = grow_vsc(chunk.vsc_draw_pitch, chunk.vsc_prim_pitch,
            overflow[0] & ~tiler::vsc_overflow_flag, overflow[1] & ~tiler::vsc_overflow_flag);
        vsc_fallbacks.fetch_add(1, std::memory_order_relaxed);
        if (grew)
            vsc_pitch_growths.fetch_add(1, std::memory_order_relaxed);
    } else if (const auto& visibility = chunk.transfer_visibility) {
        std::array<uint32_t, tiler::num_vsc_pipes> bits;
        std::memcpy(bits.data(), visibility->table, sizeof(bits));
        uint32_t empty_tiles = 0;
        for (size_t pipe = 0; pipe < bits.size(); ++pipe)
            empty_tiles += std::popcount(visibility->masks[pipe] & ~bits[pipe]);
        gmem_transfer_events_skipped.fetch_add(
            empty_tiles * visibility->transfers_per_tile, std::memory_order_relaxed);
    }
}

} // namespace piano::a830::render::detail

namespace piano::a830::render {
SubmitRetireStats submit_retire_stats() noexcept
{
    return {detail::g_submit_retire_calls.load(std::memory_order_relaxed),
            detail::g_submit_retire_ns.load(std::memory_order_relaxed),
            detail::g_submit_retire_max_ns.load(std::memory_order_relaxed)};
}
} // namespace piano::a830::render

namespace piano::a830::render::detail {

// `entry` is the oldest pending job and has retired. A job outside a command buffer (a texture upload) has
// no completion: that of the next pending job, which cannot be ready yet, answers for it. A caller that
// submits one RenderCommands several times keeps its memory itself.
void Device::hand_over_owners(PendingSubmission& entry) noexcept
{
    auto& memory = entry.commands->suballocations;
    auto* completion = entry.completion.get();
    if (!completion && memory.empty())
        return;
    for (auto next = pending.begin(); !completion && next != pending.end(); ++next)
        completion = next->completion.get();
    if (!completion)
        return;
    auto& owners = completion->owners;
    if (entry.completion) // The same object for every job of a completion: its last reference never goes here.
        owners.residency = std::move(entry.residency);
    try {
        owners.memory.insert(owners.memory.end(), memory.begin(), memory.end());
        memory.clear();
    } catch (const std::bad_alloc&) {
        // They go with the job.
    }
}

size_t Device::entries_through(uint64_t fence) const
{
    size_t count = pending.size();
    while (count && pending[count - 1].fence != fence)
        --count;
    return count;
}

IOReturn Device::retire_prefix(size_t count, std::vector<PendingSubmission>& retired,
                               uint64_t timeout_ns, bool& own_discarded,
                               std::optional<IOReturn> observed_tail)
{
    count = std::min(count, pending.size());
    if (!count)
        return kIOReturnSuccess;
    retired.reserve(retired.size() + count);
    size_t done = 0; // Entries of the prefix that are no longer pending.
    // What the prefix was when the first blocking call began, and `done` then.
    std::vector<PendingSubmission> watched;
    size_t watched_from = 0;
    const auto blocking_wait = [&](uint64_t fence, uint64_t limit_ns) {
        if (watched.empty()) {
            watched.reserve(count - done);
            watched_from = done;
            for (size_t i = 0; i < count - done; ++i)
                watched.push_back({.commands = pending[i].commands, .chunk = pending[i].chunk, .fence = pending[i].fence,
                                   .completion = pending[i].completion});
        }
        const bool was_lost = lost;
        const auto before = pending.size();
        IOReturn status;
        {
            QueueLock::KernelCall call(queue);
            status = memory->transport->send(NativeAdrenoMethodWaitFence, NativeAdrenoAbiWaitFence{fence, limit_ns});
        }
        for (auto taken = std::min(before - pending.size(), count - done); taken; --taken, ++done) {
            auto& entry = watched[done - watched_from];
            const auto& chunk = entry.commands->chunks[entry.chunk];
            entry.discarded = chunk.settled && !chunk.retired_ok;
            own_discarded |= entry.discarded &&
                (!entry.completion || entry.completion == RenderResidencyScope::completion_);
            retired.push_back(std::move(entry));
        }
        if (lost && !was_lost)
            return IOReturn(kIOReturnOffline);
        return done == count ? IOReturn(kIOReturnSuccess) : status;
    };
    const auto wait_one = [&](uint64_t queue, uint64_t fence, uint64_t limit_ns,
                              std::optional<IOReturn> observed = {}) -> IOReturn {
        if (!observed && memory->completed(queue, fence))
            observed = kIOReturnSuccess; // The kernel has already said so: no call, and no wait to count.
        IOReturn status;
        const bool timed = !observed && limit_ns && executing;
        const auto start = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (observed) {
            status = *observed;
        } else {
            if (limit_ns) {
                ++batch_stats.fence_wait_calls;
                ++batch_stats.fence_wait_sites[std::min<unsigned>(wait_site, BatchStats::site_count - 1)];
            } else {
                ++batch_stats.fence_poll_calls;
            }
            try {
                status = limit_ns ? blocking_wait(fence, limit_ns) :
                    memory->transport->send(NativeAdrenoMethodWaitFence, NativeAdrenoAbiWaitFence{fence, 0});
            } catch (...) {
                lose();
                throw;
            }
        }
        if (timed) {
            const auto ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start).count());
            g_submit_retire_calls.fetch_add(1, std::memory_order_relaxed);
            g_submit_retire_ns.fetch_add(ns, std::memory_order_relaxed);
            for (auto max = g_submit_retire_max_ns.load(std::memory_order_relaxed);
                 ns > max && !g_submit_retire_max_ns.compare_exchange_weak(max, ns, std::memory_order_relaxed);) {}
        }
        if ((status == kIOReturnTimeout && limit_ns) || status == kIOReturnNotResponding)
            begin_recovery();
        else if (status != kIOReturnSuccess && status != NativeAdrenoAbiFenceDiscarded && status != kIOReturnTimeout)
            lose();
        return status;
    };

    const auto began = std::chrono::steady_clock::now();
    const uint64_t tail_fence = pending[count - 1].fence;
    const auto wire_queue = [](const PendingSubmission& entry) { return entry.commands->chunks[entry.chunk].wire.queue; };
    const auto tail_status = wait_one(wire_queue(pending[count - 1]), tail_fence, timeout_ns, observed_tail);
    if (tail_status == kIOReturnTimeout || tail_status == kIOReturnNotResponding)
        return tail_status;
    if (tail_status != kIOReturnSuccess && tail_status != NativeAdrenoAbiFenceDiscarded)
        return tail_status;

    __asm__ volatile("dmb osh" ::: "memory");
    const bool check_prefix = recovery_pending || tail_status == NativeAdrenoAbiFenceDiscarded;
    if (check_prefix)
        begin_recovery();

    uint64_t polled_fence = 0;
    IOReturn polled_status = kIOReturnSuccess;
    while (done < count) {
        auto& entry = pending.front();
        auto& chunk = entry.commands->chunks[entry.chunk];
        IOReturn status = tail_status;
        // A tail wait covers normal FIFO completion, not exact recovery
        // outcomes: an earlier job can be discarded after writing both
        // endpoint timestamps while the tail replays successfully. Poll every
        // prefix fence even when its timestamps look complete. The passes of
        // one batched job share its fence and its outcome: poll it once.
        if (entry.fence == polled_fence) {
            status = polled_status;
        } else if (done + 1 < count && entry.fence != tail_fence) {
            const auto elapsed = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - began).count());
            const uint64_t remaining = elapsed < timeout_ns ? timeout_ns - elapsed : 0;
            const bool blocking = check_prefix || chunk.timestamp(0) == UINT64_MAX || chunk.timestamp(1) == UINT64_MAX;
            const uint64_t fence = entry.fence;
            const size_t before = done;
            status = wait_one(chunk.wire.queue, fence, blocking ? remaining : 0);
            if (status == kIOReturnTimeout || status == kIOReturnNotResponding)
                return status;
            if (status != kIOReturnSuccess && status != NativeAdrenoAbiFenceDiscarded)
                return status;
            if (status == kIOReturnSuccess)
                __asm__ volatile("dmb osh" ::: "memory");
            polled_fence = fence;
            polled_status = status;
            if (done != before)
                continue; // Another thread took this job.
        }
        if (status == NativeAdrenoAbiFenceDiscarded) {
            begin_recovery();
            if (chunk.lrz && !chunk.lrz->invalidated)
                lrz_invalidations[size_t(LrzReason::Discarded)].fetch_add(1, std::memory_order_relaxed);
            entry.discarded = true;
            chunk.settled = true;
            own_discarded |= !entry.completion || entry.completion == RenderResidencyScope::completion_;
        } else {
            retire_chunk(entry);
        }
        hand_over_owners(entry);
        if (entry.completion) {
            if (status == NativeAdrenoAbiFenceDiscarded)
                entry.completion->discarded.store(true, std::memory_order_release);
            entry.completion->pending.fetch_sub(1, std::memory_order_release);
        }
        retired.push_back(std::move(entry));
        for (auto* bo : chunk.transient_bos)
            if (!--bo->transient_refs)
                pending_transient_bytes -= bo->mapped;
        pending_staging_chunks -= chunk.staging_imports;
        pending.pop_front();
        ++done;
    }
    if (pending.empty())
        recovery_pending = false;
    return kIOReturnSuccess;
}

void Device::resync_pending(std::vector<PendingSubmission>& retired)
{
    std::lock_guard guard(queue);
    WaitSiteScope site(*this, BatchStats::site_resync);
    if (lost)
        throw std::runtime_error("PianoA830 render queue is lost");
    flush_batch_locked(retired);
    if (!pending.empty()) {
        bool own_discarded = false;
        const auto status = retire_prefix(pending.size(), retired, resync_wait_ns, own_discarded);
        check(status, "PianoA830 render WaitFence");
    }
}

void Device::drain_pending(std::vector<PendingSubmission>& retired)
{
    std::lock_guard guard(queue);
    WaitSiteScope site(*this, BatchStats::site_drain);
    if (lost)
        throw std::runtime_error("PianoA830 render queue is lost");
    flush_batch_locked(retired);
    if (!pending.empty()) {
        bool own_discarded = false;
        const auto status = retire_prefix(pending.size(), retired, wait_ns, own_discarded);
        check(status, "PianoA830 render WaitFence");
        if (own_discarded)
            check(NativeAdrenoAbiFenceDiscarded, "PianoA830 render fence discarded by GPU recovery");
    }
}

void Device::note_issue(const PendingSubmission& entry)
{
    const auto& chunk = entry.commands->chunks[entry.chunk];
    // Keep the charge if an accepted job has to be stranded during queue loss.
    for (auto* bo : chunk.transient_bos)
        if (!bo->transient_refs++)
            pending_transient_bytes += bo->mapped;
    if (!entry.chunk && entry.commands->lrz_reason) {
        const auto& lrz = entry.commands->chunks.front().lrz;
        const auto reason = lrz && lrz->invalidated ? LrzReason::Recovery : *entry.commands->lrz_reason;
        lrz_passes[size_t(reason)].fetch_add(1, std::memory_order_relaxed);
        if (reason == LrzReason::Continuation)
            lrz_invalidations[size_t(reason)].fetch_add(1, std::memory_order_relaxed);
    }
    if (entry.completion) {
        ++entry.completion->pending;
        entry.completion->lastFence.store(entry.fence, std::memory_order_release);
        entry.completion->last_issue.store(mach_absolute_time(), std::memory_order_relaxed);
    }
    perf::note_issued(entry.fence);
}

bool Device::submit_queued(std::vector<PendingSubmission>& retired)
{
    std::lock_guard guard(queue);
    if (lost)
        throw std::runtime_error("PianoA830 render queue is lost");
    flush_batch_locked(retired);
    for (const auto& entry : pending)
        for (const auto& access : entry.commands->chunks[entry.chunk].accesses) {
            const auto* bo = access.allocation.get();
            if ((access.flags & NativeAdrenoAccessFlagWrite) && bo && bo->host && bo->host->needs_acquire())
                return false;
        }
    return true;
}

namespace {
bool entry_uses(const PendingSubmission& entry, const Allocation* target, bool writes_only)
{
    return std::ranges::any_of(entry.commands->chunks[entry.chunk].accesses, [&](const Access& access) {
        return (!writes_only || (access.flags & NativeAdrenoAccessFlagWrite)) &&
            (allocations_alias(access.allocation.get(), target) || staged_logical_overlap(*access.allocation, *target));
    });
}
} // namespace

bool Device::uses_locked(const Allocation* target, bool writes_only) const
{
    if (!target)
        return false;
    const auto uses = [&](const PendingSubmission& entry) { return entry_uses(entry, target, writes_only); };
    return std::ranges::any_of(batch, uses) || std::ranges::any_of(pending, uses);
}

void Device::drain_if_accessed(const Allocation* target, bool writes_only, unsigned site,
                               std::vector<PendingSubmission>& retired)
{
    if (!target)
        return;
    std::lock_guard guard(queue);
    const auto uses = [&](const PendingSubmission& entry) { return entry_uses(entry, target, writes_only); };
    if (std::ranges::any_of(batch, uses))
        flush_batch_locked(retired);
    if (pending.empty())
        return;
    if (lost)
        throw std::runtime_error("PianoA830 render queue is lost");
    size_t need = 0;
    for (size_t i = 0; i < pending.size(); ++i)
        if (uses(pending[i]))
            need = i + 1;
    WaitSiteScope scope(*this, site);
    const auto before = retired.size();
    retire_through_job_locked(need, retired);
    // The caller goes on to use the memory itself, whichever queue was to write it.
    if (std::ranges::any_of(std::span(retired).subspan(before), [&](const PendingSubmission& entry) {
            return entry.discarded && uses(entry);
        }))
        check(NativeAdrenoAbiFenceDiscarded, "PianoA830 render fence discarded by GPU recovery");
}

void Device::wait_if_accessed(const Allocation* target, bool writes_only, unsigned site,
                              std::unique_lock<std::mutex>& order, std::vector<PendingSubmission>& retired)
{
    std::vector<std::pair<std::shared_ptr<Commands>, size_t>> jobs;
    uint64_t fence = 0, wire_queue = 0;
    if (target) {
        std::lock_guard guard(queue);
        const auto uses = [&](const PendingSubmission& entry) { return entry_uses(entry, target, writes_only); };
        if (std::ranges::any_of(batch, uses))
            flush_batch_locked(retired);
        if (lost && !pending.empty())
            throw std::runtime_error("PianoA830 render queue is lost");
        for (const auto& entry : pending)
            if (uses(entry)) {
                jobs.emplace_back(entry.commands, entry.chunk);
                fence = entry.fence;
                wire_queue = entry.commands->chunks[entry.chunk].wire.queue;
            }
    }
    order.unlock();
    retired.clear();
    if (jobs.empty())
        return;

    IOReturn observed = kIOReturnSuccess;
    const bool published = memory->completed(wire_queue, fence);
    if (!published) {
        try {
            observed = memory->transport->send(NativeAdrenoMethodWaitFence, NativeAdrenoAbiWaitFence{fence, wait_ns});
        } catch (...) {
            QueueLock::Retire guard(queue);
            lose();
            throw;
        }
    }
    bool own_discarded = false, abandoned = false;
    const auto reap = [&](uint64_t timeout_ns) {
        const auto status = retire_prefix(entries_through(fence), retired, timeout_ns, own_discarded, observed);
        // Whichever thread retired them: the caller goes on to use the memory itself.
        for (const auto& [commands, index] : jobs) {
            const auto& chunk = commands->chunks[index];
            own_discarded |= chunk.settled && !chunk.retired_ok;
            abandoned |= lost && !chunk.settled;
        }
        return status;
    };
    IOReturn status;
    {
        QueueLock::Retire guard(queue);
        if (!published) {
            ++batch_stats.fence_wait_calls;
            ++batch_stats.fence_wait_sites[std::min<unsigned>(site, BatchStats::site_count - 1)];
        }
        status = reap(0);
    }
    if (status == kIOReturnTimeout) { // The fence did not end in time, or a recovery still replays a job before it.
        std::lock_guard guard(queue);
        WaitSiteScope scope(*this, site);
        status = reap(wait_ns);
    }
    retired.clear();
    check(status, "PianoA830 render WaitFence");
    if (abandoned)
        throw std::runtime_error("PianoA830 render queue is lost");
    if (own_discarded)
        check(NativeAdrenoAbiFenceDiscarded, "PianoA830 render fence discarded by GPU recovery");
}

uint64_t Device::surface_generation(const Allocation& allocation)
{
    if (!(memory->params.flags & NativeAdrenoParamsSubmitManifestSeed))
        return 0;
    NativeAdrenoAbiSurfaceGenReply generation{};
    if (memory->transport->request(NativeAdrenoMethodGetSurfaceGen,
                                   NativeAdrenoAbiSurfaceGenQuery{allocation.handle},
                                   generation) != kIOReturnSuccess)
        return 0;
    return generation.gen;
}

Device::~Device()
{
    if (pressure_source) {
        dispatch_source_cancel(pressure_source);
        dispatch_release(pressure_source);
    }
    if (idle_pool_timer) {
        dispatch_source_cancel(idle_pool_timer);
        dispatch_release(idle_pool_timer);
    }
    if (pass_scratch_timer) {
        dispatch_source_cancel(pass_scratch_timer);
        dispatch_release(pass_scratch_timer);
    }
    purge_transient_pool(true);
    std::vector<PendingSubmission> retired;
    std::lock_guard guard(queue);
    try {
        flush_batch_locked(retired);
    } catch (...) {
    }
    if (pending.empty() && stranded.empty())
        return;
    try {
        while (!pending.empty() && pending.front().fence) {
            bool own_discarded = false;
            const auto status = retire_prefix(oldest_job_entries(pending), retired, wait_ns, own_discarded);
            if (status != kIOReturnSuccess)
                break;
        }
    } catch (...) {
    }
    if (pending.empty() && stranded.empty())
        return;
    // The owner must close/reset the failed client before reclamation. Keep
    // imported owners and mapped storage alive when DMA retirement is unknown.
    static auto* quarantine_mutex = new std::mutex;
    static auto* quarantine = new std::vector<PendingSubmission>;
    std::lock_guard lock(*quarantine_mutex);
    for (auto& entry : pending)
        quarantine->push_back(std::move(entry));
    pending.clear();
    for (auto& entry : stranded)
        quarantine->push_back(std::move(entry));
    stranded.clear();
}

} // namespace piano::a830::render::detail
