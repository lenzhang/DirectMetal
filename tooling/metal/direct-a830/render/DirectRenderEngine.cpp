/* SPDX-License-Identifier: MIT */
#include "DirectBuildTag.h"
#include "DirectBrspAblation.h"
#include "DirectRenderC.h"
#include "NativeAdrenoDirectShared.h"
#include "DirectRenderTransport.hpp"
#include "DirectAttachment.hpp"
#include "DirectDepthResolve.hpp"
#include "DirectRecordedDraw.hpp"
#include "DirectByteTrace.hpp"
#include "../GpuTiming.hpp"
#include "../MappedCopy.hpp"
#include "../gfx/DirectGraphicsXR.h"
#include "../gfx/DirectGraphicsCompiler.h"
#include "../gfx/air.h"
#include "DirectScanoutPresenter.hpp"
#include "DirectStreamState.hpp"
#include "../blit/DirectBlitPm4.hpp"
#include "../PacketWriter.hpp"
#include "../pm4.hpp"
#include "../rt/ray_query.h"
#include "../sysmem/DirectSysmemPass.hpp"
#include "../tiler/GmemPass.hpp"
#include "../tex/DirectTextureIO.hpp"

#include "../AirInput.hpp"
#include "../RegisterPack.hpp"
#include "../StateBlock.hpp"
#include "../DirectLrzPm4.hpp"
#include "DirectLrzPlan.hpp"
#include "../DriverStats.hpp"
#include "fdl/freedreno_layout.h"
#include "freedreno_dev_info.h"
#include "adreno_pm4.xml.h"
#include "util/half_float.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mach/mach_time.h>
#include <os/log.h>
#include <optional>
#include <ranges>
#include <set>
#include <stdexcept>
#include <unistd.h>

extern "C" bool piano_render_gfx_specialize(
    const piano_direct_function_constant*, size_t, const piano_direct_function_constant*, size_t,
    const piano_direct_linked_function*, size_t, const piano_direct_linked_function*, size_t);
extern "C" void piano_render_gfx_clear_specialization();

namespace piano::a830::render {
namespace detail {

// The fixed registers of a pipeline (DirectGraphicsPipeline::fixed_state) for one kind of pass.
struct FinishedPipeline {
    gfx::Pass pass;
    bool sysmem;
    a830::detail::StateBlock block;
};

// The ROP state without what changes from draw to draw (rop::kRopFixedGroups), one segment per group.
struct FinishedRop {
    rop::RopState state; // read by rop::same_fixed_state
    bool binning;
    a830::detail::StateBlock block;
};

// The vertex fetch without the buffers and the draw.
struct FinishedFetch {
    struct Input {
        uint8_t index; // Metal [[attribute(n)]]
        VertexAttribute attribute;
        VertexLayout layout;
    };
    gfx::Program program;
    std::vector<Input> inputs;
    vfd::FetchLayout layout;
    a830::detail::StateBlock block; // one segment
};

// What every pipeline with the same compiled programs shares: the uploaded code and the finished states of
// its draws. A pipeline and each of its texture variants hold it, a variant is made anew for each draw.
struct PipelinePrograms {
    explicit PipelinePrograms(const std::shared_ptr<Memory>& owner) : owner(owner) {}
    a830::detail::FinishedStates<FinishedPipeline, 4> pipeline_states; // two passes, sysmem or not
    a830::detail::FinishedStates<FinishedRop, 32> rop_states;
    a830::detail::FinishedStates<FinishedFetch, 32> fetch_states;
    std::weak_ptr<Memory> owner;
    std::once_flag initial_upload;
    std::shared_ptr<Allocation> allocation;
    std::atomic<bool> uploaded{false};
    std::array<gfx::GpuRange, 5> binary{}; // by gfx::Program
    std::array<gfx::GpuRange, 2> blobs{};
};

std::unique_lock<std::mutex> PipelineCache::lock_index()
{
    const auto start = std::chrono::steady_clock::now();
    std::unique_lock lock(mutex_);
    stats_.lock_wait_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - start).count();
    return lock;
}

void PipelineCache::prune(Lru& retired)
{
    for (auto it = lru_.end(); stats_.resident_bytes > budget_ && it != lru_.begin();) {
        auto candidate = std::prev(it);
        const auto& flight = *candidate;
        const auto& entry = flight->result;
        // Index and LRU share ownership. Followers pin the slot, pipeline
        // objects pin the result, and encoded/in-flight chunks pin the BO.
        const bool bo_pinned = entry.programs && entry.programs->uploaded.load(std::memory_order_acquire) &&
                               entry.programs->allocation.use_count() > 1;
        if (!entry.pipeline || flight.use_count() > 2 || entry.pipeline.use_count() > 1 ||
            entry.programs.use_count() > 1 || bo_pinned) {
            it = candidate;
            continue;
        }
        stats_.resident_bytes -= entry.bytes;
        ++stats_.evictions;
        index_.erase(flight->key.bytes);
        retired.splice(retired.end(), lru_, candidate);
    }
}

PipelineCache::Entry PipelineCache::get(DirectShaderKey key, bool require_hit,
                                        const std::function<Entry()>& compile)
{
    Lru retired; // Shader destruction and BO releases run after unlocking.
    std::shared_ptr<Flight> flight;
    {
        auto lock = lock_index();
        while (true) {
            const auto found = index_.find(key.bytes);
            if (found == index_.end())
                break;
            flight = found->second;
            const bool joined = !flight->result.pipeline;
            const bool restricted_leader = flight->require_hit && !require_hit;
            if (joined) {
                if (!restricted_leader)
                    ++stats_.duplicate_compiles_avoided;
                flight->ready.wait(lock, [&] { return flight->result.pipeline || flight->failure; });
                // An archive-only miss must not fail a request allowed to compile.
                if (flight->failure && restricted_leader)
                    continue;
                if (flight->failure)
                    std::rethrow_exception(flight->failure);
                if (restricted_leader)
                    ++stats_.duplicate_compiles_avoided;
            }
            ++stats_.hits;
            lru_.splice(lru_.begin(), lru_, flight->position);
            prune(retired);
            return flight->result;
        }
        flight = std::make_shared<Flight>();
        flight->key = key;
        flight->require_hit = require_hit;
        flight->position = lru_.insert(lru_.begin(), flight);
        try {
            index_.emplace(key.bytes, flight);
        } catch (...) {
            lru_.erase(flight->position);
            throw;
        }
        ++stats_.compile_attempts;
    }

    const auto start = std::chrono::steady_clock::now();
    Entry result;
    std::exception_ptr failure;
    try {
        result = compile();
    } catch (...) {
        failure = std::current_exception();
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - start).count();
    {
        auto lock = lock_index();
        stats_.compile_wall_ns += elapsed;
        if (failure) {
            flight->failure = failure;
            index_.erase(key.bytes);
            lru_.erase(flight->position);
        } else {
            flight->result = result;
            stats_.resident_bytes += result.bytes;
            stats_.translations += result.translated;
            stats_.compilations += result.compiled;
            stats_.hits += !result.compiled;
            lru_.splice(lru_.begin(), lru_, flight->position);
            prune(retired);
        }
    }
    flight->ready.notify_all();
    if (failure)
        std::rethrow_exception(failure);
    return result;
}

PipelineCacheStats PipelineCache::stats(bool try_only) const
{
    std::unique_lock lock(mutex_, std::defer_lock);
    if (try_only && !lock.try_lock())
        return {};
    if (!lock)
        lock.lock();
    return stats_;
}

struct Pipeline {
    std::shared_ptr<const gfx::DirectGraphicsPipeline> shaders;
    std::shared_ptr<PipelinePrograms> programs;
    DirectShaderKey key;
    gfx::Options formats;
    std::array<VertexAttribute, vfd::kMaxAttributes> attributes;
    std::array<VertexLayout, vfd::kMaxBindings> layouts;
    rop::BlendState blend;
    std::optional<rop::PixelFormat> stencil_format;
    // Shader entry names as the frontend supplied them; the runtime trace's
    // per-draw match compares against these.
    std::string vertex_name, fragment_name;
};

const Pipeline& Commands::pipeline(const RenderPipeline& handle) const
{
    if (!handle.pipeline_)
        throw std::invalid_argument("render draw has no pipeline");
    return *handle.pipeline_;
}

} // namespace detail
namespace {

using namespace detail;
constexpr uint32_t read = NativeAdrenoAccessFlagRead;
constexpr uint32_t write = NativeAdrenoAccessFlagWrite;
constexpr uint32_t unused_shader_regid = 0xfc;
constexpr uint32_t ib_limit = sysmem::max_pm4_ib_words;

// Always-on, lock-free process counters for framebuffer-fetch sync decisions.
// Trivially destructible (no exit-time destructors). Readable via
// piano_render_fbf_sync_stats(), PIANO_METAL_DIRECT_STATS=1 ("native-metal
// render:" exit summary), rate-limited os_log (com.unixnu.piano.direct / fbf),
// and armed RuntimeTrace captures.
struct FbfSyncCounters {
    std::atomic<uint64_t> render_chunks{0};
    std::atomic<uint64_t> fbf_chunks{0};
    std::atomic<uint64_t> fbf_draws{0};
    std::atomic<uint64_t> full_wait_sets{0};
    std::atomic<uint64_t> sysmem_flushes{0};
    std::atomic<uint64_t> clear_invalidates{0};
    std::atomic<uint64_t> gmem_invalidates{0};
    std::atomic<uint64_t> general_discharges{0};
    std::atomic<uint64_t> elided{0};
};
FbfSyncCounters g_fbf_sync_counters;
std::atomic<bool> g_fbf_stats_atexit_registered{false};
std::atomic<uint64_t> g_fbf_last_oslog_ns{0};

std::atomic<uint64_t> typed_draws{0}, direct_state_components{0};
std::atomic<uint64_t> stage_preparations{0}, reused_stages{0};
std::atomic<uint64_t> program_upload_bytes{0}, blob_upload_bytes{0};
std::atomic<uint64_t> trace_idle_passes{0}, trace_pass_locks{0};
std::atomic<uint64_t> private_scratch_waits_elided{0};
std::atomic<uint64_t> optional_gmem_cost_bypasses{0};
std::atomic<uint64_t> automatic_blend_gmem_passes{0};
std::atomic<uint64_t> render_ib_limit_hits{0};
std::atomic<uint64_t> passes_merged{0}, merge_refused_open{0}, merge_refused_targets{0}, merge_refused_actions{0}, merge_refused_draws{0};
std::atomic<uint64_t> store_union_bytes{0};
std::atomic<uint64_t> pipeline_static_emits{0}, rop_state_emits{0}, state_blocks_built{0};
std::atomic<uint64_t> binding_snapshots{0};
std::atomic<uint64_t> encode_log_sequence{0};
std::atomic<uint64_t> encode_last_log_ns{0};

uint64_t monotonic_ns() noexcept
{
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
}

void maybe_log_encode_stats() noexcept
{
    if (encode_log_sequence.fetch_add(1, std::memory_order_relaxed) % 256)
        return;
    constexpr uint64_t interval = 10'000'000'000ull;
    const auto now = monotonic_ns();
    auto previous = encode_last_log_ns.load(std::memory_order_relaxed);
    if (now - previous < interval ||
        !encode_last_log_ns.compare_exchange_strong(previous, now, std::memory_order_relaxed))
        return;
    const auto stats = encode_stats();
    static os_log_t log = os_log_create("com.unixnu.piano.direct", "encode");
    os_log(log, "native-metal render encode: typed_draws=%{public}llu direct_state_components=%{public}llu "
                "stage_preparations=%{public}llu reused_stages=%{public}llu "
                 "program_upload_bytes=%{public}llu blob_upload_bytes=%{public}llu "
                "trace_idle_passes=%{public}llu trace_pass_locks=%{public}llu "
                "gmem_transfer_events_skipped=%{public}llu empty_sysmem_passes_elided=%{public}llu "
                "gmem_vsc_fallbacks=%{public}llu gmem_vsc_pitch_growths=%{public}llu "
                "sysmem_batch_sync_pairs_folded=%{public}llu private_scratch_waits_elided=%{public}llu "
                "optional_gmem_cost_bypasses=%{public}llu automatic_blend_gmem_passes=%{public}llu "
                "render_ib_limit_hits=%{public}llu "
                "blit_transient_bo_reuses=%{public}llu passes_merged=%{public}llu "
                "merge_refused_open=%{public}llu merge_refused_targets=%{public}llu "
                "merge_refused_actions=%{public}llu merge_refused_draws=%{public}llu",
           (unsigned long long)stats.typed_draws, (unsigned long long)stats.direct_state_components,
           (unsigned long long)stats.stage_preparations, (unsigned long long)stats.reused_stages,
           (unsigned long long)stats.program_upload_bytes, (unsigned long long)stats.blob_upload_bytes,
           (unsigned long long)stats.trace_idle_passes, (unsigned long long)stats.trace_pass_locks,
           (unsigned long long)stats.gmem_transfer_events_skipped,
           (unsigned long long)stats.empty_sysmem_passes_elided,
           (unsigned long long)stats.gmem_vsc_fallbacks,
           (unsigned long long)stats.gmem_vsc_pitch_growths,
           (unsigned long long)stats.sysmem_batch_sync_pairs_folded,
           (unsigned long long)stats.private_scratch_waits_elided,
           (unsigned long long)stats.optional_gmem_cost_bypasses,
           (unsigned long long)stats.automatic_blend_gmem_passes,
           (unsigned long long)stats.render_ib_limit_hits,
           (unsigned long long)stats.blit_transient_bo_reuses,
           (unsigned long long)stats.passes_merged, (unsigned long long)stats.merge_refused_open,
           (unsigned long long)stats.merge_refused_targets, (unsigned long long)stats.merge_refused_actions,
           (unsigned long long)stats.merge_refused_draws);
}

void maybe_log_fbf_sync_oslog() noexcept
{
    constexpr uint64_t kIntervalNs = 10'000'000'000ull;
    const uint64_t now = monotonic_ns();
    uint64_t previous = g_fbf_last_oslog_ns.load(std::memory_order_relaxed);
    if (previous != 0 && now - previous < kIntervalNs)
        return;
    if (!g_fbf_last_oslog_ns.compare_exchange_strong(previous, now, std::memory_order_acq_rel))
        return;
    const auto s = fbf_sync_stats();
    static os_log_t log = os_log_create("com.unixnu.piano.direct", "fbf");
    os_log(log,
           "native-metal render fbf-sync: render_chunks=%llu fbf_chunks=%llu fbf_draws=%llu "
           "fbf_full_wait_sets=%llu fbf_sysmem_flushes=%llu fbf_clear_invalidates=%llu "
           "fbf_gmem_invalidates=%llu fbf_general_discharges=%llu fbf_elided=%llu",
           (unsigned long long)s.render_chunks, (unsigned long long)s.fbf_chunks,
           (unsigned long long)s.fbf_draws, (unsigned long long)s.full_wait_sets,
           (unsigned long long)s.sysmem_flushes, (unsigned long long)s.clear_invalidates,
           (unsigned long long)s.gmem_invalidates, (unsigned long long)s.general_discharges,
           (unsigned long long)s.elided);
}

void register_fbf_stats_atexit() noexcept
{
    const char* stats = std::getenv("PIANO_METAL_DIRECT_STATS");
    if (!stats || std::strcmp(stats, "1") != 0)
        return;
    if (g_fbf_stats_atexit_registered.exchange(true, std::memory_order_acq_rel))
        return;
    std::atexit([] {
        const auto s = fbf_sync_stats();
        std::fprintf(stderr,
                     "native-metal render: render_chunks=%llu fbf_chunks=%llu fbf_draws=%llu "
                     "fbf_full_wait_sets=%llu fbf_sysmem_flushes=%llu fbf_clear_invalidates=%llu "
                     "fbf_gmem_invalidates=%llu fbf_general_discharges=%llu fbf_elided=%llu\n",
                     (unsigned long long)s.render_chunks, (unsigned long long)s.fbf_chunks,
                     (unsigned long long)s.fbf_draws, (unsigned long long)s.full_wait_sets,
                     (unsigned long long)s.sysmem_flushes, (unsigned long long)s.clear_invalidates,
                     (unsigned long long)s.gmem_invalidates, (unsigned long long)s.general_discharges,
                     (unsigned long long)s.elided);
    });
}

enum class SyncKind {
    None,
    WaitOnly,           // CP_WAIT_FOR_IDLE (scratch reuse or FBF tail reset)
    UcheInvalidate,     // CACHE_INVALIDATE7 + CP_WAIT_FOR_IDLE (GMEM tile/non-FBF->FBF; SYSMEM post-clear->FBF)
    SysmemColorFetch,   // CCU_CLEAN_COLOR + CACHE_INVALIDATE7 + CP_WAIT_FOR_IDLE (SYSMEM overlapping write->FBF)
    GeneralCleanNoWait, // CCU_CLEAN_COLOR + CCU_CLEAN_DEPTH + CACHE_CLEAN + CACHE_INVALIDATE7 (tail unconsumed writes)
    GeneralClean,       // CCU_CLEAN_COLOR + CCU_CLEAN_DEPTH + CACHE_CLEAN + CACHE_INVALIDATE7 + CP_WAIT_FOR_IDLE
    MemoryBarrier,      // CCU_CLEAN_{COLOR,DEPTH} + CCU_INVALIDATE_{COLOR,DEPTH} + CACHE_CLEAN + CACHE_INVALIDATE7 + WFI
};

// Half-open framebuffer region aligned outward to 64x16 px so adjacent draws
// never share a 64-byte CCU/UCHE cache line (64 px at 1 Bpp, 16 px at 4 Bpp)
// or a UBWC/tiled macrotile block (16x4 / 32x16).
struct AlignedRect {
    uint32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;

    bool empty() const { return x0 >= x1 || y0 >= y1; }
    bool overlaps(const AlignedRect& other) const
    {
        return !empty() && !other.empty() &&
               x0 < other.x1 && other.x0 < x1 &&
               y0 < other.y1 && other.y0 < y1;
    }
};

uint32_t viewport_count(const DynamicState& state)
{
    return state.other_viewports ? uint32_t(state.other_viewports->size()) + 1 : 1;
}

// The whole pixels of the pass that a draw can reach: each of its viewports inside its scissor rectangle.
tiler::Rect draw_rect(const RenderPass& pass, const Draw& draw)
{
    int64_t x0 = pass.width, y0 = pass.height, x1 = 0, y1 = 0;
    const auto reach = [&](const rop::Viewport& vp, const rop::ScissorRect& sc) {
        const auto clip = [](double from, double size, int64_t start, int64_t length, int64_t limit) {
            const int64_t low = std::max(int64_t(std::floor(std::min(from, from + size))), start);
            const int64_t high = std::min(int64_t(std::ceil(std::max(from, from + size))), start + length);
            return std::pair{std::clamp(low, int64_t(0), limit), std::clamp(high, int64_t(0), limit)};
        };
        const auto [left, right] = clip(vp.origin_x, vp.width, sc.x, sc.width, pass.width);
        const auto [top, bottom] = clip(vp.origin_y, vp.height, sc.y, sc.height, pass.height);
        if (right <= left || bottom <= top)
            return;
        x0 = std::min(x0, left), y0 = std::min(y0, top), x1 = std::max(x1, right), y1 = std::max(y1, bottom);
    };
    reach(draw.state.viewport.value_or(rop::Viewport{0, 0, double(pass.width), double(pass.height), 0, 1}),
          draw.state.scissor.value_or(rop::ScissorRect{0, 0, int32_t(pass.width), int32_t(pass.height)}));
    if (draw.state.other_viewports)
        for (const auto& other : *draw.state.other_viewports)
            reach(other.viewport, other.scissor);
    if (x1 <= x0)
        return {};
    return {uint32_t(x0), uint32_t(y0), uint32_t(x1 - x0), uint32_t(y1 - y0)};
}

AlignedRect draw_color_rect(const RenderPass& pass, const Draw& draw)
{
    const auto rect = draw_rect(pass, draw);
    if (!rect.width)
        return {};
    constexpr uint32_t kAlignX = 64, kAlignY = 16;
    return {rect.x & ~(kAlignX - 1), rect.y & ~(kAlignY - 1),
            std::min(pass.width, (rect.x + rect.width + kAlignX - 1) & ~(kAlignX - 1)),
            std::min(pass.height, (rect.y + rect.height + kAlignY - 1) & ~(kAlignY - 1))};
}

class ColorWriteTracker {
public:
    bool overlaps(uint32_t attachment_mask, const AlignedRect& rect) const
    {
        if (rect.empty() || !attachment_mask)
            return false;
        for (unsigned c = 0; c < GFX_COLOR_SLOTS; ++c) {
            if (!(attachment_mask & (1u << c)))
                continue;
            for (const auto& written : slots_[c])
                if (written.overlaps(rect))
                    return true;
        }
        return false;
    }

    void record(uint32_t attachment_mask, const AlignedRect& rect)
    {
        if (rect.empty() || !attachment_mask)
            return;
        for (unsigned c = 0; c < GFX_COLOR_SLOTS; ++c) {
            if (!(attachment_mask & (1u << c)))
                continue;
            auto& list = slots_[c];
            bool covered = false;
            for (const auto& existing : list) {
                if (existing.x0 <= rect.x0 && existing.y0 <= rect.y0 &&
                    existing.x1 >= rect.x1 && existing.y1 >= rect.y1) {
                    covered = true;
                    break;
                }
            }
            if (covered)
                continue;
            constexpr size_t kMaxRects = 16;
            if (list.size() < kMaxRects) {
                list.push_back(rect);
            } else {
                AlignedRect bounds = rect;
                for (const auto& existing : list) {
                    bounds.x0 = std::min(bounds.x0, existing.x0);
                    bounds.y0 = std::min(bounds.y0, existing.y0);
                    bounds.x1 = std::max(bounds.x1, existing.x1);
                    bounds.y1 = std::max(bounds.y1, existing.y1);
                }
                list.assign(1, bounds);
            }
        }
    }

    void clear()
    {
        for (auto& list : slots_)
            list.clear();
    }

private:
    std::array<std::vector<AlignedRect>, GFX_COLOR_SLOTS> slots_;
};

// The direct trace switches (compiler.c's PIANO_DIRECT_TRACE / PIANO_METAL_DIRECT_TRACE,
// presence semantics): the FBF descriptor log stays off the measured path by default.
bool fbf_trace_enabled()
{
    static const bool enabled = [] {
        return std::getenv("PIANO_DIRECT_TRACE") != nullptr ||
               std::getenv("PIANO_METAL_DIRECT_TRACE") != nullptr;
    }();
    return enabled;
}

const char* mode_name(Mode mode)
{
    return mode == Mode::Gmem ? "gmem" : mode == Mode::Sysmem ? "sysmem" : "automatic";
}

std::string to_hex(uint64_t value)
{
    char digits[32];
    std::snprintf(digits, sizeof(digits), "%llx", (unsigned long long)value);
    return digits;
}

const char* load_name(tiler::LoadAction load)
{
    switch (load) {
    case tiler::LoadAction::Load: return "load";
    case tiler::LoadAction::Clear: return "clear";
    default: return "dontcare";
    }
}

const char* store_name(tiler::StoreAction store)
{
    switch (store) {
    case tiler::StoreAction::Store: return "store";
    case tiler::StoreAction::MultisampleResolve: return "resolve";
    case tiler::StoreAction::StoreAndMultisampleResolve: return "store+resolve";
    default: return "dontcare";
    }
}

const char* metal_format_name(uint32_t metal_format)
{
    switch (metal_format) {
#define DIRECT_FORMAT(name, metal, id, ...) case id: return #metal;
#include "../tex/DirectFormats.inc"
#undef DIRECT_FORMAT
    default: return "Unknown";
    }
}

const char* layout_mode_name(tex::LayoutMode mode)
{
    switch (mode) {
    case tex::LayoutMode::ubwc: return "ubwc";
    case tex::LayoutMode::tiled: return "tiled";
    default: return "linear";
    }
}

const char* surface_layout_name(const Surface& surface)
{
    if (surface.flags)
        return "ubwc";
    return surface.tiled ? "tiled" : "linear";
}

std::string blend_line(size_t draw, unsigned slot, const rop::BlendAttachment& blend)
{
    char line[192];
    std::snprintf(line, sizeof(line),
                  "draw=%zu blend att=%u en=%d op=%d,%d f=%d,%d,%d,%d mask=0x%02x",
                  draw, slot, int(blend.blending_enabled), int(blend.rgb_blend_operation),
                  int(blend.alpha_blend_operation), int(blend.source_rgb_blend_factor),
                  int(blend.destination_rgb_blend_factor), int(blend.source_alpha_blend_factor),
                  int(blend.destination_alpha_blend_factor), unsigned(blend.write_mask));
    return line;
}

struct ChunkTooLarge {
    size_t fitting_draws = 0;
};

struct ChunkAttempt {
    bool accepted = false;
    size_t ib_draws = SIZE_MAX;
};
struct OptionalGmemUnavailable {};

// A draw that no packets can be built for, by its scan. The pass is encoded again without it (encode_pass).
struct DrawScan;
struct DrawRefused {
    const DrawScan* scan;
    std::string reason;
};

tiler::GpuRange tile_range(gfx::GpuRange view) { return {view.iova, view.bytes}; }

bool overlap(gfx::GpuRange a, gfx::GpuRange b)
{
    return a.bytes && b.bytes && a.iova < b.iova + b.bytes && b.iova < a.iova + a.bytes;
}

bool srgb(rop::PixelFormat format)
{
    return format == rop::PixelFormat::R8Unorm_sRGB || format == rop::PixelFormat::RG8Unorm_sRGB ||
           format == rop::PixelFormat::RGBA8Unorm_sRGB ||
           format == rop::PixelFormat::BGRA8Unorm_sRGB;
}

tiler::Format native_format(rop::PixelFormat format)
{
    using P = rop::PixelFormat;
    using F = tiler::Format;
    switch (format) {
    case P::BGRA8Unorm: return F::BGRA8;
    case P::RGBA8Unorm: return F::RGBA8;
    // Keep each sRGB target's Metal format ID: the tiler sends a resolve of it to the
    // 2D unit, whose sRGB conversion averages linear light. Folding these into F::RGBA8
    // or F::BGRA8 selects the CCU event, which averages the stored sRGB codes (W-261).
    case P::R8Unorm_sRGB: case P::RG8Unorm_sRGB:
    case P::RGBA8Unorm_sRGB: case P::BGRA8Unorm_sRGB:
        return tiler::color_format(rop::to_metal(format));
    case P::BGR10A2Unorm: return F::BGR10A2;
    case P::RGBA16Float: return F::RGBA16Float;
    case P::RGBA32Float: return F::RGBA32Float;
    case P::Depth16Unorm: return F::Depth16;
    case P::Depth24Unorm_Stencil8: return F::Depth24Stencil8;
    case P::Depth32Float: case P::Depth32Float_Stencil8: return F::Depth32Float;
    case P::Stencil8: return F::Stencil8;
    default:
        if (tex::metal_format_info(rop::to_metal(format)).color())
            return tiler::color_format(rop::to_metal(format));
        throw std::invalid_argument("attachment format is outside the direct pass builders");
    }
}

auto surfaces(const RenderPass& pass)
{
    std::array<const Attachment*, 10> result{};
    for (unsigned i = 0; i < pass.colors.size(); ++i)
        if (pass.colors[i])
            result[i] = &*pass.colors[i];
    if (pass.depth)
        result[8] = &*pass.depth;
    if (pass.stencil)
        result[9] = &*pass.stencil;
    return result;
}

tiler::Surface native_surface(const Surface& surface)
{
    tiler::Surface result{tile_range(range(surface.storage)), surface.row_pitch, surface.layer_stride, surface.tiled};
    if (const auto& flags = surface.flags)
        result.flags = tiler::FlagSurface{tile_range(range(flags->storage)), flags->row_pitch, flags->layer_stride};
    return result;
}

tiler::Attachment native_attachment(const Attachment& attachment, unsigned index)
{
    using namespace tiler::pass_detail;
    if ((attachment.load == tiler::LoadAction::Load || stores(attachment.store)) &&
        !attachment.backing.storage.buffer)
        throw std::invalid_argument("render attachment load/store requires backing storage");
    if (index == 9 && (attachment.backing.flags || (resolves(attachment.store) && attachment.resolve.flags)))
        throw std::invalid_argument("direct stencil attachments require uncompressed surfaces");
    const auto format = index == 9 && attachment.format == rop::PixelFormat::Depth32Float_Stencil8 ?
        tiler::Format::Stencil8 : native_format(attachment.format);
    return {format, attachment.load, attachment.store,
            native_surface(attachment.backing), native_surface(attachment.resolve), attachment.clear, false, attachment.clear_mask};
}

tiler::Pass native_pass(const RenderPass& pass, bool reads_own_attachments = false)
{
    tiler::Pass result{.width = pass.width, .height = pass.height, .layers = pass.layers,
                       .samples = pass.samples, .render_area = pass.render_area,
                       .reads_own_attachments = reads_own_attachments};
    for (unsigned i = 0; i < pass.colors.size(); ++i)
        if (pass.colors[i])
            result.colors[i] = native_attachment(*pass.colors[i], i);
    if (pass.depth)
        result.depth = native_attachment(*pass.depth, 8);
    if (pass.stencil)
        result.stencil = native_attachment(*pass.stencil, 9);
    return result;
}

template<class A = Access>
bool merge_access(std::vector<Access>& list, A&& access)
{
    auto found = std::ranges::find(list, access.allocation, &Access::allocation);
    if (found == list.end()) {
        list.push_back(std::forward<A>(access));
        return true;
    }
    found->flags |= access.flags;
    return false;
}

// The same for a long list: `indices` holds the place of every allocation in it, once the list is long.
using AccessIndices = std::unordered_map<const Allocation*, size_t>;
template<class A = Access>
bool merge_access(std::vector<Access>& list, std::unique_ptr<AccessIndices>& indices, A&& access)
{
    if (!indices) {
        if (list.size() < NativeAdrenoAbiMaxBuffers)
            return merge_access(list, std::forward<A>(access));
        indices = std::make_unique<AccessIndices>();
        indices->reserve(list.size());
        for (size_t i = 0; i < list.size(); ++i)
            indices->emplace(list[i].allocation.get(), i);
    }
    const auto [found, added] = indices->try_emplace(access.allocation.get(), list.size());
    if (added)
        list.push_back(std::forward<A>(access));
    else
        list[found->second].flags |= access.flags;
    return added;
}

template<class A = Access>
bool merge_chunk_access(Chunk& chunk, A&& access)
{
    return merge_access(chunk.accesses, chunk.access_indices, std::forward<A>(access));
}

// The slots the stage uses that have no texture or no buffer.
void note_zero_reads(const Pipeline& pipeline, gfx::Program program, const gfx::StageUpload& upload, const StageResources& resources,
                     bool own_buffers)
{
    if (!upload.null_images.empty())
        for (const auto& resource : pipeline.shaders->resources(program))
            if ((resource.kind == GFX_TEXTURE || resource.kind == GFX_COMBINED || resource.kind == GFX_STORAGE_IMAGE) &&
                resource.texture < GFX_TEXTURE_SLOTS && !resources.textures[resource.texture])
                driver_stats::note_zero_read(driver_stats::ZeroRead::draw_texture);
    for (auto slots = own_buffers ? 0 : upload.buffer_mask; slots; slots &= slots - 1)
        if (!resources.buffers[std::countr_zero(slots)].buffer)
            driver_stats::note_zero_read(driver_stats::ZeroRead::draw_buffer);
}

std::vector<Access> attachment_accesses(const Commands& commands, const RenderPass& pass,
                                        bool gmem, bool has_draws)
{
    std::vector<Access> result;
    for (const auto* attachment : surfaces(pass)) {
        if (!attachment)
            continue;
        using L = tiler::LoadAction;
        using namespace tiler::pass_detail;
        if (attachment->backing.storage.buffer) {
            const bool partial = attachment->format == rop::PixelFormat::Depth24Unorm_Stencil8 &&
                                 attachment->load == L::Clear && (attachment->clear_mask & 3) != 3;
            const bool reads = partial || attachment->load == L::Load ||
                (!gmem && (has_draws || resolves(attachment->store)));
            const bool writes = stores(attachment->store) ||
                (!gmem && (has_draws || attachment->load == L::Clear));
            if (reads || writes) {
                const auto access = (reads ? read : 0) | (writes ? write : 0);
                merge_access(result, commands.access(attachment->backing.storage, access));
                if (attachment->backing.flags)
                    merge_access(result, commands.access(attachment->backing.flags->storage, access));
            }
        }
        if (resolves(attachment->store)) {
            merge_access(result, commands.access(attachment->resolve.storage, write));
            if (attachment->resolve.flags)
                merge_access(result, commands.access(attachment->resolve.flags->storage, write));
        }
    }
    return result;
}

bool overlaps_layers(uint64_t base, uint64_t bytes, uint64_t stride, uint32_t layers,
                     gfx::GpuRange target)
{
    if (!bytes || !layers || !target.bytes)
        return false;
    const uint64_t first = target.iova > base && stride ?
        std::min(uint64_t(layers - 1), (target.iova - base) / stride) : 0;
    const uint64_t slice = base + first * stride;
    return overlap({slice, bytes}, target) ||
           (first + 1 < layers && overlap({slice + stride, bytes}, target));
}

// pack_texture has already validated the selected mip/layer geometry and
// allocation. Test each selected slice, including metadata, for feedback.
// Earlier or later levels of the same allocation may be independent.
bool overlaps_texture(const SampledTexture& texture, gfx::GpuRange target)
{
    if (!target.bytes)
        return false;
    const auto& layout = texture.layout;
    const auto& view = texture.view;
    const auto& spec = layout.spec();
    const auto allocation = range(texture.storage);
    const auto mips = layout.mips().subspan(view.base_mip);
    const auto levels = view.mip_count == tex::remaining ? mips.size() : view.mip_count;
    const auto type = view.type.value_or(spec.type);
    for (size_t i = 0; i < levels; ++i) {
        const auto& mip = mips[i];
        const auto available = (spec.type == tex::TextureType::d3 ? mip.depth : spec.layers) - view.base_layer;
        const auto layers = view.layer_count == tex::remaining || type == tex::TextureType::d3 ?
            available : view.layer_count;
        const auto stride = layout.layer_stride(view.base_mip + uint32_t(i));
        const auto base = allocation.iova + mip.offset + uint64_t(view.base_layer) * stride;
        if (overlaps_layers(base, mip.slice_bytes, stride, layers, target))
            return true;
        const auto flag_stride = layout.flag_layer_stride();
        const auto flags = allocation.iova + mip.flag_offset + uint64_t(view.base_layer) * flag_stride;
        if (overlaps_layers(flags, mip.flag_slice_bytes, flag_stride, layers, target))
            return true;
    }
    return false;
}

bool overlaps_texture(const SampledTexelBuffer& texture, gfx::GpuRange target)
{
    auto allocation = range(texture.storage);
    allocation.iova += texture.view.offset;
    allocation.bytes -= texture.view.offset;
    return overlap(allocation, target);
}

bool extended_range(tex::Format format)
{
    using F = tex::Format;
    return format == F::bgr10_xr || format == F::bgr10_xr_srgb || format == F::bgra10_xr || format == F::bgra10_xr_srgb;
}

// Compute's texture_integer_channels (texture.cpp) for a tex::Format: 32 minus each channel's bits
// of an integer colour format, byte c for channel c; 0 for every other format.
uint32_t integer_channels(tex::Format format)
{
    const auto& info = tex::format_info(format);
    if (info.numeric != tex::Numeric::Uint && info.numeric != tex::Numeric::Sint)
        return 0;
    const uint32_t bits = info.bytes * 8 / info.channels;
    const std::array<uint32_t, 4> widths = format == tex::Format::rgb10a2_uint ?
        std::array<uint32_t, 4>{10, 10, 10, 2} : std::array<uint32_t, 4>{bits, bits, bits, bits};
    uint32_t word = 0;
    for (unsigned c = 0; c < 4; ++c)
        word |= (32 - widths[c]) << (8 * c);
    return word;
}

uint32_t bind_sampled(tex::TextureDescriptor& descriptor, const SampledTexture& texture)
{
    const auto view = range(texture.storage);
    descriptor = tex::pack_texture(texture.layout, texture.view, {view.iova, view.bytes}).sampled;
    return texture.view.mip_count == tex::remaining ?
        texture.layout.spec().mip_levels - texture.view.base_mip : texture.view.mip_count;
}

uint32_t bind_sampled(tex::TextureDescriptor& descriptor, const SampledTexelBuffer& texture)
{
    const auto view = range(texture.storage);
    descriptor = tex::pack_typed_buffer(texture.view, {view.iova, view.bytes});
    return 1;
}

bool cubic_view(const SampledTexture& texture)
{
    const auto& spec = texture.layout.spec();
    return tex::cubic_view(tex::format_info(spec.format), texture.view.type.value_or(spec.type));
}

bool cubic_view(const SampledTexelBuffer&)
{
    return false;
}

bool unorm_clamp_view(const SampledTexture& texture)
{
    return tex::software_unorm_clamp(tex::format_info(texture.layout.spec().format));
}

bool unorm_clamp_view(const SampledTexelBuffer&)
{
    return false;
}

// Where a chunk has the uploads of a prepared stage, for every draw with that stage in both child IBs.
struct StageRanges {
    uint64_t chunk = 0; // EncodeScratch::chunk
    gfx::GpuRange data, descriptors, roots, linear_views;
    std::vector<gfx::GpuRange> directories;
    uint32_t base_vertex = 0, base_instance = 0; // in `data`
    bool feedback = false, depth_feedback = false; // with the chunk's attachments
};

// What a stage's bindings come to: the same for every draw of the pass that gives the stage the same.
struct PreparedStage {
    gfx::StageUpload upload; // its operands: the base vertex and base instance, which draws share the rest without
    std::vector<Access> accesses;
    // {UBO dword, byte of the draw's arguments or record}.
    std::vector<std::pair<uint32_t, uint32_t>> indirect_parameters;
    uint32_t buffers = 0, textures = 0; // the slots with memory that the stage reaches
    bool feedback = false, depth_feedback = false; // with the pass's attachments
    mutable StageRanges uploaded;

    // A stage that stores through its root table may write any buffer in that table, and a storage texture store
    // writes its texture. Read-only stages need no write ordering.
    bool stores() const
    {
        return (upload.root_dword != UINT32_MAX && upload.writes_memory) || upload.written_buffers || upload.written_textures;
    }
};

// The tables of one prepare_stage(). They keep the last stage's entries: a stage writes and reads the slots of its
// program only (gfx::StageSlots).
struct StageTables {
    // The memory of a pass's attachments, which a stage that reads it feeds back.
    struct Target {
        gfx::GpuRange range;
        bool depth;
    };
    std::vector<Target> targets;
    gfx::StageBindings binds;
    std::array<tex::TextureDescriptor, GFX_TEXTURE_SLOTS> textures, storages;
    std::array<tex::SamplerDescriptor, GFX_SAMPLER_SLOTS> samplers, linear_samplers;

    void set_targets(const RenderPass& pass)
    {
        targets.clear();
        const auto attachments = surfaces(pass);
        for (unsigned i = 0; i < attachments.size(); ++i) {
            if (!attachments[i])
                continue;
            const auto& backing = attachments[i]->backing;
            targets.push_back({range(backing.storage), i >= 8});
            if (backing.flags)
                targets.push_back({range(backing.flags->storage), i >= 8});
        }
    }
};

// Calls `use` with each slot of a mask.
void each_slot(uint32_t mask, auto&& use)
{
    for (; mask; mask &= mask - 1)
        use(size_t(std::countr_zero(mask)));
}

std::optional<uint32_t> vertex_stride(const Pipeline& pipeline, const StageResources& vertex, size_t slot)
{
    const auto stride = pipeline.layouts.at(slot).stride;
    if (stride == PIANO_RENDER_VERTEX_STRIDE_DYNAMIC)
        return vertex.attribute_strides.at(slot);
    return stride;
}

// Whether a stage reads an attachment of the pass, and whether a depth one: `targets` is their memory.
std::pair<bool, bool> stage_feedback(std::span<const StageTables::Target> targets, const PreparedStage& stage,
                                     const StageResources& resources)
{
    bool feedback = false, depth_feedback = false;
    const auto test = [&](const char* written, auto&& overlaps) {
        for (const auto& target : targets)
            if (overlaps(target.range)) {
                if (written)
                    throw std::invalid_argument(written);
                feedback = true;
                depth_feedback |= target.depth;
            }
    };
    if (resources.indirect && !stage.upload.directories.empty())
        for (const auto& image : resources.indirect->images)
            test(nullptr, [&](gfx::GpuRange target) { return overlaps_texture(image.texture, target); });
    each_slot(stage.textures, [&](size_t i) {
        // As for a written buffer: a store into an attachment of the pass races the ROP.
        const auto* written = stage.upload.written_textures & (1u << i) ?
            "shader texture writes alias an active render attachment" : nullptr;
        std::visit([&](const auto& texture) {
            test(written, [&](gfx::GpuRange target) { return overlaps_texture(texture, target); });
        }, *resources.textures[i]);
    });
    each_slot(stage.buffers, [&](size_t i) {
        const auto buffer = range(resources.buffers[i]);
        test(stage.upload.written_buffers & (1u << i) ? "shader buffer writes alias an active render attachment" : nullptr,
             [&](gfx::GpuRange target) { return overlap(buffer, target); });
    });
    return {feedback, depth_feedback};
}

// Whether a word is the draw's own: every other word is the bindings'.
bool of_draw(const gfx::DrawOperand& operand)
{
    return operand.value == gfx::DrawOperand::Value::base_vertex || operand.value == gfx::DrawOperand::Value::base_instance;
}

// Replaces what `result` holds and keeps its memory.
void prepare_stage(StageTables& tables, PreparedStage& result, Commands& commands, const RenderPass& pass,
                   const Pipeline& pipeline, gfx::Program program,
                   const StageResources& resources, const vfd::Draw& draw,
                   const DynamicState& state,
                   const gfx::PatchBindings& patch = {}, const RecordedDraw* recorded = nullptr)
{
    // The record of the draw's command has its buffers, and the encoder's are not used.
    const bool own_buffers = recorded && recorded->own_buffers;
    auto& binds = tables.binds;
    const auto& slots = pipeline.shaders->slots(program);
    auto& accesses = result.accesses;
    accesses.clear();
    result.indirect_parameters.clear();
    result.buffers = result.textures = 0;
    result.uploaded.chunk = 0;
    ++commands.stage_preparations;
    // prepare() records the immutable blob's length. Its address is assigned
    // only when the chunk's uploads exist.
    binds.constant_blob = {0x1000, pipeline.shaders->constant_blob(program).size()};
    binds.base_vertex = draw.base_vertex;
    binds.base_instance = draw.base_instance;
    binds.amplification_index = state.amplification.index;
    binds.amplification_layer = state.amplification.layer;
    binds.layer_count = pass.layers;
    binds.viewport_count = viewport_count(state);
    binds.blend_color = state.blend_color;
    const bool vertex = program == gfx::Program::RenderingVertex || program == gfx::Program::BinningVertex;
    each_slot(slots.vertex_strides, [&](size_t i) {
        binds.vertex_strides[i] = vertex ? vertex_stride(pipeline, resources, i) : std::nullopt;
    });
    each_slot(slots.buffers, [&](size_t i) {
        binds.buffers[i] = own_buffers ? gfx::GpuRange{} : range(resources.buffers[i]);
    });
    binds.list_operands = true;
    binds.patch = patch;

    auto& [targets, unused, textures, storages, samplers, linear_samplers] = tables;
    each_slot(slots.textures, [&](size_t i) {
        binds.textures[i] = {};
        if (const auto* slot = resources.textures[i]) {
            std::visit([&](const auto& texture) {
                binds.textures[i] = {.descriptor = &textures[i], .levels = bind_sampled(textures[i], texture),
                                     .format_word = texture.format_word, .cubic = cubic_view(texture),
                                     .unorm_clamp = unorm_clamp_view(texture)};
            }, *slot);
            if (slots.storage_textures & (1u << i)) {
                // A storage texture slot reads the same view's storage descriptor. An extended-range
                // format's texels need the decode only sampled slots get (texture_classes), and a
                // texel buffer has no storage view here.
                const auto* image = std::get_if<SampledTexture>(slot);
                if (!image || image->layout.spec().type == tex::TextureType::buffer)
                    throw std::invalid_argument("graphics storage texture slot holds a texel buffer");
                if (extended_range(image->layout.spec().format))
                    throw std::invalid_argument("graphics storage texture of an extended-range format");
                const auto view = range(image->storage);
                storages[i] = tex::pack_texture(image->layout, image->view, {view.iova, view.bytes}).storage;
                binds.textures[i].storage = &storages[i];
                binds.textures[i].writable = image->writable;
                binds.textures[i].integer_channels = integer_channels(image->layout.spec().format);
            }
        }
    });
    each_slot(slots.samplers, [&](size_t i) {
        binds.samplers[i] = {};
        if (resources.samplers[i]) {
            samplers[i] = tex::pack_sampler(*resources.samplers[i]);
            binds.samplers[i] = {&samplers[i], resources.sampler_words[i]};
            if (tex::has_cubic(*resources.samplers[i])) {
                linear_samplers[i] = tex::pack_sampler(tex::without_cubic(*resources.samplers[i]));
                binds.samplers[i].linear = &linear_samplers[i];
            }
        }
    });

    for (auto& records : binds.indirect)
        records.clear();
    if (resources.indirect) {
        for (const auto& image : resources.indirect->images) {
            tex::TextureDescriptor descriptor;
            bind_sampled(descriptor, image.texture);
            binds.indirect[0].push_back({image.id, descriptor, image.flags, cubic_view(image.texture),
                                         unorm_clamp_view(image.texture)});
        }
        binds.indirect[1] = resources.indirect->samplers;
    }
    pipeline.shaders->prepare(program, binds, result.upload);
    if (resources.indirect && result.upload.root_dword != UINT32_MAX) {
        for (const auto& buffer : resources.indirect->buffers)
            merge_access(accesses, commands.access(buffer, read | write));
        for (const auto& item : resources.indirect->records)
            merge_access(accesses, commands.access(item.storage, read | write));
    }
    note_zero_reads(pipeline, program, result.upload, resources, own_buffers);
    if (resources.indirect && !result.upload.directories.empty()) {
        std::unique_ptr<AccessIndices> indices;
        for (const auto& image : resources.indirect->images)
            merge_access(accesses, indices, commands.access(image.texture.storage, read));
    }
    each_slot(slots.textures, [&](size_t i) {
        const auto* texture = resources.textures[i];
        const bool storage = result.upload.storage_textures & (1u << i);
        const bool written = result.upload.written_textures & (1u << i);
        if (!texture || (!storage &&
                         std::ranges::find(result.upload.descriptors, textures[i]) == result.upload.descriptors.end()))
            return;
        result.textures |= 1u << i;
        std::visit([&](const auto& sampled) {
            merge_access(accesses, commands.access(sampled.storage, read | (written ? write : 0u)));
        }, *texture);
    });
    if (draw.indirect) {
        // Metal's indirect arguments have the first or base vertex and the base instance after the counts.
        const uint32_t base = recorded ? uint32_t(record_operands + offsetof(RecordOperands, base_vertex)) :
            draw.index_type == vfd::IndexType::None ? 8 : 12;
        for (const auto& operand : result.upload.operands) {
            using Value = gfx::DrawOperand::Value;
            if (!of_draw(operand) && !own_buffers)
                continue;
            const auto source = [&] {
                const bool fragment = program == gfx::Program::Fragment;
                switch (operand.value) {
                case Value::base_vertex: return size_t(base);
                case Value::base_instance: return size_t(base) + 4;
                case Value::address_low: return record_buffer(fragment, operand.slot);
                case Value::address_high: return record_buffer(fragment, operand.slot) + 4;
                case Value::bytes: return record_extent(fragment, operand.slot);
                }
            }();
            result.indirect_parameters.emplace_back(operand.dword, uint32_t(source));
        }
    }
    std::erase_if(result.upload.operands, [](const gfx::DrawOperand& operand) { return !of_draw(operand); });
    each_slot(own_buffers ? 0u : result.upload.buffer_mask, [&](size_t i) {
        if (!resources.buffers[i].buffer)
            return;
        result.buffers |= 1u << i;
        const bool writable = result.upload.written_buffers & (1u << i);
        merge_access(accesses, commands.access(resources.buffers[i], read | (writable ? write : 0u)));
    });
    std::tie(result.feedback, result.depth_feedback) = stage_feedback(targets, result, resources);
}

// Whether a program with these slots reads the same from both. The records of textures are immutable, so one record is
// one texture; every other slot is compared by value.
bool same_inputs(const gfx::StageSlots& slots, const StageResources& a, const StageResources& b)
{
    if (&a == &b)
        return true;
    bool same = a.indirect == b.indirect;
    each_slot(same ? slots.buffers : 0u, [&](size_t i) { same = same && a.buffers[i] == b.buffers[i]; });
    each_slot(same ? slots.textures : 0u, [&](size_t i) { same = same && a.textures[i] == b.textures[i]; });
    each_slot(same ? slots.samplers : 0u, [&](size_t i) {
        same = same && a.samplers[i] == b.samplers[i] && a.sampler_words[i] == b.sampler_words[i];
    });
    each_slot(same ? slots.vertex_strides : 0u, [&](size_t i) { same = same && a.attribute_strides[i] == b.attribute_strides[i]; });
    return same;
}

// The hull stage's inputs as the translator's bind rules have them (bind/graphics.rs patch_binding):
// each buffer from the word its first element is in to its own last byte, with the offset inside that
// word, and the scale as the half Metal takes. The instance stride steps by whole words: Metal's
// validation asks for a multiple of 4, and without it an M5 steps by the multiple below (2 as 0, 6 as
// 4, 10 as 8).
struct HullInputs {
    StageResources resources;
    gfx::PatchBindings patch;
};

HullInputs hull_inputs(const PatchDraw& draw)
{
    HullInputs result;
    const auto bind = [&](gfx_hull_buffer slot, BufferView view, uint32_t element) {
        // An offset at or past the end leaves nothing to read: the same as no buffer.
        if (!view.buffer || view.offset >= view.buffer.size())
            return 0u;
        view.offset -= view.offset % element;
        const uint32_t residual = view.offset % 4;
        view.offset -= residual;
        if (view.length)
            view.length = std::min(view.length + residual, view.buffer.size() - view.offset);
        result.resources.buffers[slot] = std::move(view);
        return residual;
    };
    auto& patch = result.patch;
    patch.factor_offset = bind(GFX_HULL_FACTORS, draw.factors, 2);
    patch.instance_stride = uint32_t(draw.instance_stride & ~uint64_t(3));
    // The control stage reads an infinite scale as 2^32, which clamps every factor above 0. A scale
    // that is 0, negative or not a number leaves no positive factor, and such a patch is culled.
    const float scale = _mesa_half_to_float(_mesa_float_to_half(draw.factor_scale));
    patch.factor_scale = scale > 0 ? std::min(scale, 4294967296.0f) : 0.0f;
    patch.patch_index_offset = bind(GFX_HULL_PATCH_INDICES, draw.patch_indices, 4);
    patch.patch_indices = bool(draw.patch_indices.buffer);
    patch.control_index_offset = bind(GFX_HULL_CONTROL_INDICES, draw.control_point_indices, 2);
    return result;
}

using PatchStageUploads = std::array<PreparedStage, 2>; // PatchVertex, Hull

PatchStageUploads prepare_patch_stages(StageTables& tables, Commands& commands, const RenderPass& pass,
                                       const Pipeline& pipeline, const Draw& draw)
{
    const auto hull = hull_inputs(*draw.patch);
    PatchStageUploads result;
    prepare_stage(tables, result[0], commands, pass, pipeline, gfx::Program::PatchVertex, {}, draw.command,
                  draw.state);
    prepare_stage(tables, result[1], commands, pass, pipeline, gfx::Program::Hull, hull.resources, draw.command,
                  draw.state, hull.patch);
    return result;
}

rop::RopState rop_state(const Draw& draw, const RenderPass& pass, const Pipeline& pipeline,
                        bool depth_feedback)
{
    rop::RopState state{};
    state.framebuffer_width = pass.width;
    state.framebuffer_height = pass.height;
    state.viewport = draw.state.viewport.value_or(rop::Viewport{0, 0, double(pass.width), double(pass.height)});
    state.scissor = draw.state.scissor.value_or(rop::ScissorRect{0, 0, int32_t(pass.width), int32_t(pass.height)});
    state.rasterizer = draw.state.rasterizer;
    state.rasterizer.sample_count = rop::SampleCount(pass.samples);
    // The vertex function's clip space for z: OpenGL's [-w, w] for Apple GL's functions.
    state.rasterizer.negative_one_to_one = pipeline.shaders->negative_one_to_one();
    state.rasterizer.rasterizer_discard = pipeline.formats.rasterizer_discard;
    state.depth_stencil = draw.state.depth_stencil;
    state.stencil_reference = draw.state.stencil_reference;
    state.back_stencil_reference = draw.state.back_stencil_reference;
    const bool has_fragment = pipeline.shaders->has_fragment();
    state.blend = pipeline.blend;
    if (!has_fragment) {
        // Metal specifies that a render pipeline without a fragment function
        // never writes color attachments and produces no fragment alpha.
        for (auto& attachment : state.blend.attachments) {
            attachment.blending_enabled = false;
            attachment.write_mask = 0;
        }
        state.blend.alpha_to_coverage = false;
        state.blend.alpha_to_one = false;
        state.blend.logic_operation = rop::LogicOperation::Disabled;
    }
    state.blend.blend_color = draw.state.blend_color;
    const auto& fragment = pipeline.shaders->program(gfx::Program::Fragment);
    const bool disable_fs = !has_fragment && !state.blend.alpha_to_coverage;
    state.shader = {fragment.discard, fragment.depth_export, fragment.per_sample, depth_feedback, disable_fs};
    const auto depth = pass.depth ? pass.depth->format : rop::PixelFormat::Invalid;
    if (pass.depth && pass.stencil)
        state.depth_stencil_format = rop::PixelFormat::Depth32Float_Stencil8;
    else if (pass.stencil)
        state.depth_stencil_format = rop::PixelFormat::Stencil8;
    else if (pass.depth)
        state.depth_stencil_format = depth;
    const uint32_t shader_depth_format = uint32_t(pass.depth && pass.stencil ?
        rop::PixelFormat::Depth32Float_Stencil8 : depth);
    const bool split_depth = pass.depth && pass.stencil &&
        pipeline.formats.depth_format == uint32_t(depth);
    if (pipeline.formats.samples != pass.samples ||
        (!split_depth && pipeline.formats.depth_format != shader_depth_format))
        throw std::invalid_argument("render pipeline sample count or depth format differs from the pass");
    if (pipeline.stencil_format) {
        const auto stencil = pass.stencil ? pass.stencil->format :
            depth == rop::PixelFormat::Depth24Unorm_Stencil8 && *pipeline.stencil_format == depth ?
                depth : rop::PixelFormat::Invalid;
        if (*pipeline.stencil_format != stencil)
            throw std::invalid_argument("render pipeline stencil format differs from the pass");
    }
    for (unsigned i = 0; i < pass.colors.size(); ++i) {
        const auto format = pass.colors[i] ? pass.colors[i]->format : rop::PixelFormat::Invalid;
        if ((pass.imageblock_colors & (1u << i)) && !pipeline.formats.color_formats[i])
            state.blend.attachments[i] = {.write_mask = 0};
        else if (!(pass.unused_colors & (1u << i)) && rop::to_metal(format) != pipeline.formats.color_formats[i])
            throw std::invalid_argument("render pipeline color format differs from the pass");
        if (pass.colors[i]) {
            state.color_formats[i] = format;
            state.color_attachment_count = i + 1;
        }
    }
    // The standalone ROP builder models contiguous slots. A disabled hole
    // still has a hardware slot but no blend or color writes.
    for (unsigned i = 0; i < state.color_attachment_count; ++i) {
        if (!pass.colors[i]) {
            state.color_formats[i] = rop::PixelFormat::RGBA8Unorm;
            state.blend.attachments[i] = {.write_mask = 0};
        }
    }
    return state;
}

enum class RegisterSource { Pipeline, Raster, Fetch };

// Every register of a draw comes from one of the three producers. Some are in the output of two; `source`
// gives the ones it alone answers for. The window, attachment bases, and visibility override live in the
// parent IB, and in sysmem the sample count too: those registers belong to the target, not to the pipeline.
// VFD_CNTL_6 is the sole graphics-owned VFD register (fragment primitive ID).
template<RegisterSource source>
bool owned_by(uint32_t address, bool sysmem)
{
    const bool msaa = address == REG_A6XX_TPL1_RAS_MSAA_CNTL ||
        address == REG_A6XX_TPL1_DEST_MSAA_CNTL ||
        address == GRAS_SC_RAS_MSAA_CNTL(A8XX).reg || address == GRAS_SC_DEST_MSAA_CNTL(A8XX).reg ||
        address == REG_A6XX_RB_RAS_MSAA_CNTL || address == REG_A6XX_RB_DEST_MSAA_CNTL;
    if (msaa)
        return !sysmem && source == RegisterSource::Pipeline;
    if (address == GRAS_SU_DEPTH_PLANE_CNTL(A8XX).reg || address == REG_A6XX_RB_DEPTH_PLANE_CNTL)
        return source == RegisterSource::Raster;
    if (address == vfd::kRegVfdCntl + 6)
        return source == RegisterSource::Pipeline;
    if (address == vfd::kRegPcCntl || address == vfd::kRegVpcPcCntl ||
        address == vfd::kRegPcVsInputCntl || address == vfd::kRegVfdModeCntl ||
        (address >= vfd::kRegVfdCntl && address < vfd::kRegVfdCntl + 6) ||
        (address >= vfd::kRegVfdDestCntl && address < vfd::kRegVfdDestCntl + vfd::kFetchSlots))
        return source == RegisterSource::Fetch;
    return true;
}

// The flags of gfx::DrawState are not part of the state: primitive restart and the provoking vertex are in
// registers of the vertex fetch, late depth in the raster state's, and without a fragment function
// rop_state() has no alpha-to-coverage that would turn the fragment stage on.
FinishedPipeline finish_pipeline(const gfx::DirectGraphicsPipeline& shaders, gfx::Pass pass, bool sysmem)
{
    state_blocks_built.fetch_add(1, std::memory_order_relaxed);
    return {pass, sysmem, shaders.fixed_state(pass, {}, owned_by<RegisterSource::Pipeline>, sysmem)};
}

// BV reads no colour and no stencil state.
constexpr uint32_t rop_groups(bool binning)
{
    return binning ? rop::kRopRasterizer | rop::kRopViewport | rop::kRopScissor | rop::kRopDepthStencil :
                     rop::kRopAllGroups;
}

FinishedRop finish_rop(const rop::RopState& state, bool binning)
{
    state_blocks_built.fetch_add(1, std::memory_order_relaxed);
    a830::detail::StateBlockWriter block(owned_by<RegisterSource::Raster>);
    for (const uint32_t group : {rop::kRopRasterizer, rop::kRopDepthStencil, rop::kRopBlend}) {
        rop::emit_rop_state(block.packets(), state, group & rop_groups(binning));
        block.end_segment();
    }
    return {state, binning, block.finish()};
}

// The vertex fetch of one draw: the layout its pipeline finished once, and the draw's own packets.
struct Fetched {
    const FinishedFetch* fixed = nullptr;
    std::unique_ptr<const FinishedFetch> spare; // holds `fixed` when the pipeline keeps no more
    std::vector<uint32_t> packets;              // PM4: the vertex buffers and the draw
    size_t buffer_words = 0;                    // of the vertex buffers
    std::array<uint32_t, vfd::kMaxBindings> strides; // of the layout's buffers

    void reset()
    {
        fixed = nullptr;
        spare.reset();
        packets.clear();
        buffer_words = 0;
    }
};

FinishedFetch finish_fetch(const Pipeline& pipeline, gfx::Program program)
{
    state_blocks_built.fetch_add(1, std::memory_order_relaxed);
    const auto& shader = pipeline.shaders->program(program);
    FinishedFetch result{.program = program};
    vfd::VertexState state;
    state.system_values.vertex_id = shader.vertex_id_reg != unused_shader_regid;
    state.system_values.instance_id = shader.instance_id_reg != unused_shader_regid;
    // Reserve two distinct registers for the standalone source validation.
    // Hardware sidebands use the shader's actual values after composition.
    // Fetch slot 30 takes 240..243 under that convention: the two sit above it.
    state.system_values.vertex_id_regid = 0xf4;
    state.system_values.instance_id_regid = 0xf5;
    vfd::ShaderRegisters registers{
        .system_values = shader.vertex_id_reg | uint32_t(shader.instance_id_reg) << 8 |
                         uint32_t(shader.primitive_id_reg) << 16 | unused_shader_regid << 24,
    };
    if (const auto* patch = pipeline.shaders->patch())
        registers.patch_values = patch->system_values;
    registers.destinations.fill(unused_shader_regid);
    for (const auto& attribute : shader.attributes) {
        const auto& source = pipeline.attributes.at(attribute.index);
        if (source.format == vfd::VertexFormat::kInvalid)
            throw std::invalid_argument("shader attribute is missing from the vertex descriptor");
        const auto& step = pipeline.layouts.at(source.buffer_index);
        state.buffers.at(source.buffer_index) = {.bound = true, .step_function = step.step, .step_rate = step.step_rate};
        state.attributes.at(attribute.fetch_slot) = {
            true, source.format, source.offset, source.buffer_index,
            // Validate the source layout with the standalone VFD builder's
            // full-register convention. Install the ir3 component regid
            // below, including nonzero components and packed inputs.
            uint32_t(attribute.fetch_slot) * 8u, attribute.components, attribute.is_float
        };
        registers.destinations.at(attribute.fetch_slot) = attribute.regid;
        result.inputs.push_back({attribute.index, source, step});
    }
    a830::detail::StateBlockWriter block(owned_by<RegisterSource::Fetch>);
    result.layout = vfd::encode_fetch_layout(block.packets(), state, &registers);
    block.end_segment();
    result.block = block.finish();
    return result;
}

const FinishedFetch& fetch_state(const Pipeline& pipeline, gfx::Program program, std::unique_ptr<const FinishedFetch>& spare)
{
    return pipeline.programs->fetch_states.get(
        [&](const FinishedFetch& state) {
            return state.program == program && std::ranges::all_of(state.inputs, [&](const auto& input) {
                const auto& attribute = pipeline.attributes[input.index];
                return attribute == input.attribute && pipeline.layouts[attribute.buffer_index] == input.layout;
            });
        },
        [&] { return finish_fetch(pipeline, program); }, spare);
}

// Replaces what `result` holds and keeps its memory. `last`: an earlier draw with the pipeline, and its bindings.
void vertex_fetch(Fetched& result, const Commands& commands, const Draw& draw, const Pipeline& pipeline,
                  gfx::Program program, std::vector<Access>& accesses,
                  const Fetched* last, const StageResources* last_vertex)
{
    result.reset();
    result.fixed = last && !last->spare ? last->fixed : &fetch_state(pipeline, program, result.spare);
    const auto& layout = result.fixed->layout;
    bool same_buffers = last && last->buffer_words;
    if (same_buffers && last_vertex != draw.vertex)
        each_slot(layout.buffers, [&](size_t i) {
            same_buffers = same_buffers && draw.vertex->buffers[i] == last_vertex->buffers[i] &&
                draw.vertex->attribute_strides[i] == last_vertex->attribute_strides[i];
        });
    const auto reach = [&](const BufferView& view) { merge_access(accesses, commands.access(view, read)); };
    const auto encode_buffers = [&](std::span<const vfd::BufferRange, vfd::kMaxBindings> buffers) {
        if (same_buffers)
            result.packets.assign(last->packets.begin(), last->packets.begin() + ptrdiff_t(last->buffer_words));
        else
            vfd::encode_fetch_buffers(a830::detail::PacketWriter(result.packets), layout, buffers);
        result.buffer_words = result.packets.size();
    };
    // Read at the layout's buffers only.
    std::array<vfd::BufferRange, vfd::kMaxBindings> buffers;
    uint32_t bound = 0;
    for (const auto& input : result.fixed->inputs) {
        const uint32_t index = input.attribute.buffer_index;
        if (bound >> index & 1)
            continue;
        bound |= 1u << index;
        const auto& binding = draw.vertex->buffers.at(index);
        const auto stride = vertex_stride(pipeline, *draw.vertex, index);
        const auto view = range(binding);
        if (!stride && input.layout.step != vfd::StepFunction::Constant && view.bytes)
            throw std::invalid_argument("missing dynamic vertex buffer stride");
        result.strides[index] = stride.value_or(0);
        if (draw.recorded && draw.recorded->own_buffers)
            continue;
        if (!view.bytes) {
            // Nothing is bound: the attribute reads 0, as from Turnip's null vertex buffer (tu_CmdBindVertexBuffers2).
            buffers[index] = {0, 0, stride.value_or(0)};
            continue;
        }
        reach(binding);
        if (same_buffers)
            continue;
        buffers[index] = {view.iova, view.bytes, stride.value_or(0)};
    }
    if (draw.recorded) {
        reach(draw.indirect_args);
        if (!draw.recorded->own_buffers)
            encode_buffers(buffers);
        return; // The rest is RecordedPackets.
    }
    vfd::DrawInputs inputs{.primitive_restart = draw.primitive_restart,
                           .provoking_vertex_last = draw.provoking_vertex_last};
    if (draw.command.index_type != vfd::IndexType::None) {
        // A null buffer has no index to read: every index is 0 (Turnip's null index buffer, VA 0 and MAX_INDICES 0).
        const uint32_t size = draw.command.index_type == vfd::IndexType::UInt16 ? 2 : 4;
        if (const auto indices = range(draw.index_buffer); indices.bytes >= size) {
            inputs.index_buffer = {indices.iova, indices.bytes};
            reach(draw.index_buffer);
        }
    }
    if (draw.command.indirect) {
        const auto args = range(draw.indirect_args);
        const auto metal_bytes = draw.command.index_type == vfd::IndexType::None ? 16u : 20u;
        if (draw.command.args_offset > args.bytes || metal_bytes > args.bytes - draw.command.args_offset)
            throw std::invalid_argument("Metal indirect draw arguments exceed their buffer");
        inputs.indirect_args = {args.iova, args.bytes};
        reach(draw.indirect_args);
    }
    auto command = draw.command;
    // The full-record opcode applies baseInstance as well as the vertex base.
    // Shader-visible base parameters are copied by the draw IB when used.
    command.indirect_multi = command.indirect;
    if (const auto* patch = pipeline.shaders->patch()) {
        command.primitive = patch->quad ? vfd::PrimitiveType::QuadPatch : vfd::PrimitiveType::TrianglePatch;
        command.subdraw_size = patch->subdraw_size;
    }
    // Two words and four per buffer, and at most 24 for the draw.
    result.packets.reserve(24 + 6 * size_t(std::popcount(bound)));
    encode_buffers(buffers);
    vfd::encode_draw(a830::detail::PacketWriter(result.packets), inputs, {}, command);
}

std::shared_ptr<const Pipeline> pipeline_variant(Device& device, const Pipeline& base, const Draw& draw,
                                                 uint32_t ablate);

// What inspect_draw() finds out about a draw beside its uploads.
struct DrawFacts {
    uint32_t input_attachments = 0;
    uint32_t barrier_before_scope = 0;
    uint32_t color_bits_per_sample = 0;
    bool blends_color = false;
    bool feedback = false;
    bool vertex_writes = false;
    bool shader_writes = false;
};

struct DrawScan : DrawFacts {
    std::shared_ptr<const Pipeline> variant;
    // Whose `prepared` has the draw's vertex and fragment stage: its own, or an earlier draw's of the pass.
    std::array<const DrawScan*, 2> sources{};
    std::array<PreparedStage, 2> prepared;
    std::unique_ptr<PatchStageUploads> patch; // Set for a patch draw.
    Fetched fetch;
    std::vector<Access> fetch_accesses;

    const PreparedStage& stage(size_t i) const { return sources[i]->prepared[i]; }

    // Whether `test` holds for any of the memory the draw reaches. A chunk whose draws start at `first` has the
    // stages of its earlier draws: they are left out.
    template<class Test>
    bool any_access(Test&& test, const DrawScan* first = nullptr) const
    {
        for (size_t i = 0; i < sources.size(); ++i)
            if ((sources[i] == this || !first || sources[i] < first) && std::ranges::any_of(stage(i).accesses, test))
                return true;
        if (patch)
            for (const auto& stage : *patch)
                if (std::ranges::any_of(stage.accesses, test))
                    return true;
        return std::ranges::any_of(fetch_accesses, test);
    }

    // Lets go of the draw and keeps the lists' memory; what is left of the stages and the packets is replaced whole.
    void reset()
    {
        static_cast<DrawFacts&>(*this) = {};
        variant.reset();
        sources = {};
        for (auto& stage : prepared)
            stage.accesses.clear();
        patch.reset();
        fetch.reset();
        fetch_accesses.clear();
    }
};

// The last draw of a pass with each of its pipelines, by address: a table no more than half full.
class LastDraws {
public:
    void begin(size_t draws)
    {
        if (const auto size = std::bit_ceil(2 * draws); slots_.size() < size)
            slots_.assign(size, {});
        if (!++pass_) {
            std::ranges::fill(slots_, Slot{});
            pass_ = 1;
        }
    }
    // The draw before `draw` with this pipeline.
    std::optional<size_t> replace(const Pipeline* pipeline, size_t draw)
    {
        const size_t mask = slots_.size() - 1;
        for (size_t i = (reinterpret_cast<uintptr_t>(pipeline) * 0x9e3779b97f4a7c15ull >> 32) & mask;; i = (i + 1) & mask) {
            auto& slot = slots_[i];
            if (slot.pass != pass_) {
                slot = {pipeline, pass_, uint32_t(draw)};
                return std::nullopt;
            }
            if (slot.pipeline == pipeline)
                return std::exchange(slot.draw, uint32_t(draw));
        }
    }
    void trim(size_t draws)
    {
        if (slots_.size() > std::bit_ceil(2 * draws))
            slots_ = {};
    }

private:
    struct Slot {
        const Pipeline* pipeline = nullptr;
        uint32_t pass = 0, draw = 0;
    };
    std::vector<Slot> slots_;
    uint32_t pass_ = 0;
};

} // namespace

// What encoding a pass needs until it is done. Its lists are emptied, not freed: a frame has tens of passes, and the
// next one needs the same.
struct detail::EncodeScratch {
    // A pass with more draws gives the memory of the rest back.
    static constexpr size_t kept_draws = 128;

    // The records of the next `count` draws. They stay where they are until the next call.
    std::span<DrawScan> draw_scans(size_t count)
    {
        if (scans.size() < count)
            scans.resize(count);
        last_draws.begin(count);
        used = count;
        return std::span(scans).first(count);
    }
    void reset()
    {
        for (auto& scan : std::span(scans).first(used))
            scan.reset();
        used = 0;
        if (scans.size() > kept_draws)
            scans.erase(scans.begin() + kept_draws, scans.end());
        last_draws.trim(kept_draws);
        binning_fetch.reset();
    }

    StageTables tables;
    std::vector<DrawScan> scans;
    size_t used = 0;
    LastDraws last_draws;
    uint64_t chunk = 0; // The attempt to build a chunk that the uploads are for: an arena rewound has them no more.
    std::unique_ptr<const FinishedFetch> binning_fetch; // of a pipeline that keeps no more
};

namespace {

class ScratchLease {
public:
    explicit ScratchLease(Device& device) : device_(device), scratch_(device.take_scratch())
    {
        if (!scratch_)
            scratch_ = std::make_shared<EncodeScratch>();
    }
    ~ScratchLease()
    {
        scratch_->reset();
        device_.give_scratch(std::move(scratch_));
    }
    ScratchLease(const ScratchLease&) = delete;
    ScratchLease& operator=(const ScratchLease&) = delete;
    EncodeScratch& operator*() const { return *scratch_; }

private:
    Device& device_;
    std::shared_ptr<EncodeScratch> scratch_;
};

std::string with_pipeline_names(const Pipeline& pipeline, const char* what)
{
    std::string out = (what && *what) ? what : "render draw failed";
    if (out.find("(vs=") != std::string::npos)
        return out;
    out += " (vs=";
    out += pipeline.vertex_name.empty() ? "none" : pipeline.vertex_name;
    out += " fs=";
    out += pipeline.fragment_name.empty() ? "none" : pipeline.fragment_name;
    out += ")";
    return out;
}

// `result` is as new. `last`: the draw before with the same pipeline, and its record.
void inspect_draw(DrawScan& result, StageTables& tables, Device& device, Commands& commands, const RenderPass& pass,
                  const Draw& draw, uint32_t ablate, bool estimate_color_traffic, const Draw* last, const DrawScan* last_scan)
{
    const auto& base = commands.pipeline(draw.pipeline);
    try {
        result.barrier_before_scope = draw.barrier_before_scope;
        result.variant = last && last->vertex == draw.vertex && last->fragment == draw.fragment ?
            last_scan->variant : pipeline_variant(device, base, draw, ablate);
        const auto& pipeline = result.variant ? *result.variant : base;
        if (bool(draw.patch) != bool(pipeline.shaders->patch()))
            throw std::invalid_argument(draw.patch ? "a patch draw needs a post-tessellation vertex function" :
                                        "a post-tessellation vertex function draws patches only");
        // Another texture class is another program.
        if (last && (last_scan->variant ? *last_scan->variant : base).shaders != pipeline.shaders)
            last = nullptr;
        if (last) {
            result.input_attachments = last_scan->input_attachments;
            result.color_bits_per_sample = last_scan->color_bits_per_sample;
            result.blends_color = last_scan->blends_color;
        } else {
            result.input_attachments = pipeline.shaders->input_attachment_mask();
            for (size_t i = 0; estimate_color_traffic && pipeline.shaders->has_fragment() && i < pass.colors.size(); ++i) {
                const auto& blend = pipeline.blend.attachments[i];
                if (!pass.colors[i] || !blend.write_mask)
                    continue;
                const auto& format = tex::metal_format_info(rop::to_metal(pass.colors[i]->format));
                const unsigned channels = std::min(format.channels, unsigned(std::popcount(unsigned(blend.write_mask))));
                const auto bits = format.bytes * 8 * channels / format.channels;
                const bool reads = blend.blending_enabled ||
                                   rop::reads_destination(pipeline.blend.logic_operation) ||
                                   (result.input_attachments & (1u << i));
                result.color_bits_per_sample += bits * (reads ? 2 : 1);
                result.blends_color |= reads;
            }
        }
        // The command processor writes an indirect draw's words, and a patch draw has its own stages.
        const bool same_draw = last && !draw.patch && !draw.command.indirect && !last->command.indirect &&
            last->state.amplification.index == draw.state.amplification.index &&
            last->state.amplification.layer == draw.state.amplification.layer &&
            viewport_count(last->state) == viewport_count(draw.state) &&
            !std::memcmp(&last->state.blend_color, &draw.state.blend_color, sizeof(draw.state.blend_color));
        for (const auto stage : {RenderStage::Vertex, RenderStage::Fragment}) {
            const auto i = size_t(stage);
            const auto program = i ? gfx::Program::Fragment : gfx::Program::RenderingVertex;
            const auto& resources = draw.bindings(stage);
            if (same_draw && same_inputs(pipeline.shaders->slots(program), last->bindings(stage), resources)) {
                result.sources[i] = last_scan->sources[i];
            } else {
                prepare_stage(tables, result.prepared[i], commands, pass, pipeline, program, resources, draw.command,
                              draw.state, {}, draw.recorded);
                result.sources[i] = &result;
            }
            const auto& prepared = result.stage(i);
            result.feedback |= prepared.feedback;
            result.shader_writes |= prepared.stores();
            result.vertex_writes |= !i && prepared.stores();
        }
        if (draw.patch)
            result.patch = std::make_unique<PatchStageUploads>(prepare_patch_stages(tables, commands, pass, pipeline, draw));
        vertex_fetch(result.fetch, commands, draw, pipeline,
                     draw.patch ? gfx::Program::PatchVertex : gfx::Program::RenderingVertex, result.fetch_accesses,
                     last ? &last_scan->fetch : nullptr, last ? last->vertex : nullptr);
    } catch (const std::invalid_argument& e) {
        throw std::invalid_argument(with_pipeline_names(base, e.what()));
    } catch (const std::out_of_range& e) {
        throw std::out_of_range(with_pipeline_names(base, e.what()));
    } catch (const std::runtime_error& e) {
        throw std::runtime_error(with_pipeline_names(base, e.what()));
    }
}

// Refuses what emit_rop() and emit_viewports() would.
void check_rop(const Draw& draw, const RenderPass& pass, const Pipeline& pipeline)
{
    try {
        const auto state = rop_state(draw, pass, pipeline, false);
        a830::detail::StateBlockWriter block(owned_by<RegisterSource::Raster>);
        rop::emit_rop_state(block.packets(), state, rop::kRopAllGroups);
        if (draw.state.other_viewports && pipeline.shaders->writes_viewport())
            rop::emit_viewport_array(block.packets(), state, *draw.state.other_viewports);
    } catch (const std::invalid_argument& e) {
        throw std::invalid_argument(with_pipeline_names(pipeline, e.what()));
    }
}

// Leaves in write_draws how many of the draws, from the first, may feed LRZ.
LrzReason inspect_lrz(const Commands& commands, const RenderPass& pass, const tiler::Pass& native,
                      std::span<const Draw> draws, std::span<const DrawScan> scans, size_t& write_draws)
{
    write_draws = 0;
    if (!native.depth)
        return LrzReason::NoDepth;
    // Pixels without memory keep no depth, and read back as zero. LRZ would remember what was drawn there.
    if (pass.depth->backing.storage.buffer && pass.depth->backing.storage.buffer.contents().empty())
        return LrzReason::Layout;
    if (draws.empty())
        return LrzReason::NoDraws;
    if (native.depth->load != tiler::LoadAction::Clear || !(native.depth->clear_mask & 1))
        return LrzReason::DepthClear;
    if (!lrz::can_clear(*native.depth))
        return LrzReason::ClearValue;

    const bool has_stencil = pass.stencil || rop::format_info(pass.depth->format).has_stencil;
    unsigned colors = 0;
    for (const auto& color : pass.colors)
        colors += color.has_value();
    LrzDraws plan;
    for (size_t i = 0; i < draws.size(); ++i) {
        using C = rop::CompareFunction;
        using S = rop::StencilOperation;
        const auto& draw = draws[i];
        const auto& scan = scans[i];
        const auto& pipeline = scan.variant ? *scan.variant : commands.pipeline(draw.pipeline);
        const auto& depth = draw.state.depth_stencil;
        const auto& blend = pipeline.blend;
        const bool fragment = pipeline.shaders->has_fragment();
        const auto& fs = pipeline.shaders->program(gfx::Program::Fragment);
        const bool a2c = fragment && blend.alpha_to_coverage;
        const auto effects = pipeline.shaders->fragment_effects(
            {draw.primitive_restart, draw.provoking_vertex_last, a2c, false});
        const auto& upload = scan.stage(1).upload;
        LrzDraw facts{
            .compare = depth.depth_compare_function,
            .depth_write = depth.depth_write_enabled,
            .stencil_write = false,
            .stencil_may_kill = false,
            .depth_export = fragment && fs.depth_export,
            .coverage = (fragment && (fs.discard || effects.exports_sample_mask || a2c)) ||
                        (blend.sample_mask & ((1u << pass.samples) - 1)) != (1u << pass.samples) - 1,
            .side_effects = fragment && (effects.no_earlyz || upload.written_buffers ||
                                         (upload.root_dword != UINT32_MAX && upload.writes_memory)),
            .attachment_feedback = scan.feedback || scan.input_attachments,
            .color_write = false,
            .partial_color_write = false,
        };
        const auto face = [&](bool enabled, const rop::StencilDescriptor& stencil) {
            if (!has_stencil || !enabled)
                return;
            facts.stencil_may_kill |= stencil.stencil_compare != C::Always;
            facts.stencil_write |= stencil.write_mask &&
                ((stencil.stencil_compare != C::Always && stencil.stencil_failure_operation != S::Keep) ||
                 (stencil.stencil_compare != C::Never && (stencil.depth_failure_operation != S::Keep ||
                                                          stencil.depth_stencil_pass_operation != S::Keep)));
        };
        face(depth.has_front_face_stencil, depth.front_face_stencil);
        face(depth.has_back_face_stencil, depth.back_face_stencil);

        if (fragment) {
            unsigned written = 0;
            for (size_t c = 0; c < pass.colors.size(); ++c) {
                if (!pass.colors[c] || !(fs.mrt_mask & (1u << c)))
                    continue;
                const auto format = tex::metal_format_info(rop::to_metal(pass.colors[c]->format));
                // RB masks use logical RGBA order before the surface swap.
                const auto channels = format.format == tex::Format::a8_unorm ? 8u : (1u << format.channels) - 1;
                const auto& target = blend.attachments[c];
                const auto mask = target.write_mask & channels;
                if (!mask)
                    continue;
                ++written;
                facts.partial_color_write |= mask != channels || (target.blending_enabled && !format.integer()) ||
                                             rop::reads_destination(blend.logic_operation);
            }
            facts.color_write = written != 0;
            facts.partial_color_write |= written && written < colors;
        }
        const auto reason = plan.add(facts);
        if (reason != LrzReason::On)
            return reason;
        if (plan.writes)
            write_draws = i + 1;
    }
    return LrzReason::On;
}

// The ColorWrites analogue of the retired perf7 raster-order patch. One state
// tracks what the draws before the current one left behind:
//   Clean          nothing pending; a draw needs no cache operation at all.
//   Unordered      a writer drew inside this IB and no consumer has run since.
//   AfterExecution the writer is the IB's last draw, so no draw inside this IB
//                  can consume it; the discharge belongs to the trailing sync,
//                  which is also the ICB host-replay boundary.
enum class PendingWrites { Clean, Unordered, AfterExecution };

// Two imports of one host span are two Allocation objects with two IOVAs, yet
// a page-aligned page-sized import never stages, so both map the same backing
// bytes. Match on that interval rather than on the device address: the writer
// and the reader then meet even when nothing else about them does. Views and
// heap suballocations keep the parent allocation, so pointer equality already
// covers them; an allocation without an import owns private pages and cannot
// alias another one.
bool shares_backing(const Allocation* writer, const Allocation* reader)
{
    if (writer == reader)
        return true;
    const auto* left = writer->host.get();
    const auto* right = reader->host.get();
    if (!left || !right)
        return false;
    const auto left_end = left->base + left->mapped;
    return left->base < right->base + right->mapped && right->base < left_end;
}

// The groups of a draw's registers that a stream leaves out when their input did not change (Turnip's draw
// states, tu_cmd_buffer.h:24-52, emitted per TU_CMD_DIRTY_* bit, tu_cmd_buffer.cc:8631-8960). Writes of the
// per-draw values carry no group.
using StateGroups = a830::detail::RegisterTable::Groups;
constexpr StateGroups kPipelineState = 1u << 0;
constexpr StateGroups kRopState = 1u << 1;
constexpr StateGroups kFetchState = 1u << 2;
constexpr StateGroups kRecordedState = 1u << 3; // written by a buffer this stream calls: no value here is known

// One child IB. It starts with no known register because every parent tile and every
// BV/BR invocation may leave different state.
class DrawStream {
public:
    DrawStream(Device& device, a830::detail::WordStream& words, bool sysmem, bool binning,
               uint32_t ablate = PIANO_BRSP_ABLATE_NONE)
        : words(words), sysmem_(sysmem), binning_(binning), ablate_(ablate),
          registers_(device.register_tables) {}

    // The three producers of a draw's registers. Each has finished blocks, made once per pipeline or state
    // combination and copied here, and per-draw values, encoded here. Only a packet that changes a register
    // reaches the stream (RegisterTable), so its words do not depend on which block a register came from.
    //
    // A group (Turnip's draw states) is left out as a whole when its input equals the one this stream wrote
    // last. The stream starts with every group dirty, which is Turnip's TU_CMD_DIRTY_DRAW_STATE at a render
    // pass start (tu_disable_draw_states, tu_cmd_buffer.cc:2104-2113): a child IB is one pass section that each
    // tile or the BV replays from parent-IB state, so it never relies on a register an earlier IB left.
    void emit_pipeline(const Pipeline& pipeline, gfx::Pass pass, const gfx::ResidentStage& vertex,
                       const gfx::ResidentStage& fragment, const gfx::PatchStages* patch = nullptr)
    {
        a830::detail::FinishedStates<FinishedPipeline, 4>::Spare spare;
        const auto& state = pipeline.programs->pipeline_states.get(
            [&](const FinishedPipeline& s) { return s.pass == pass && s.sysmem == sysmem_; },
            [&] { return finish_pipeline(*pipeline.shaders, pass, sysmem_); }, spare);
        const auto addresses = gfx::state_addresses(vertex, fragment, patch);
        const bool changed = group_dirty(kPipelineState) || &state != pipeline_state_ ||
            addresses != pipeline_addresses_;
        if (changed) {
            resolved_ = state.block.words;
            for (const auto& [word, source] : state.block.addresses) {
                resolved_[word] = uint32_t(addresses[source]);
                resolved_[word + 1] = uint32_t(addresses[source] >> 32);
            }
        }
        struct Fixed {
            DrawStream& stream;
            const a830::detail::StateBlock& block;
            bool changed;
        } fixed{*this, state.block, changed};
        pipeline.shaders->emit(per_draw<RegisterSource::Pipeline>(), {&fixed, [](const void* context, unsigned i) {
            const auto& [stream, block, changed] = *static_cast<const Fixed*>(context);
            if (changed)
                stream.copy(block.segment(i, stream.resolved_), kPipelineState);
        }}, pass, vertex, fragment, patch);
        if (changed) {
            pipeline_state_ = spare ? nullptr : &state;
            pipeline_addresses_ = addresses;
            emitted(kPipelineState);
            ++static_emits;
        }
    }

    void emit_rop(const Pipeline& pipeline, const rop::RopState& state)
    {
        const bool dirty = group_dirty(kRopState);
        const bool fixed = dirty || !rop::same_fixed_state(state, rop_state_);
        const bool draw = dirty || !rop::same_draw_state(state, rop_state_);
        if (!fixed && !draw)
            return;
        a830::detail::FinishedStates<FinishedRop, 32>::Spare spare;
        const FinishedRop* finished = !fixed ? nullptr : &pipeline.programs->rop_states.get(
            [&](const FinishedRop& s) { return s.binning == binning_ && rop::same_fixed_state(s.state, state); },
            [&] { return finish_rop(state, binning_); }, spare);
        const auto segment = [&](unsigned i) {
            if (fixed)
                copy(finished->block.segment(i), kRopState);
        };
        const auto values = [&](uint32_t groups) {
            if (draw)
                rop::emit_rop_state(per_draw<RegisterSource::Raster>(), state, groups & rop_groups(binning_));
        };
        segment(0);
        values(rop::kRopViewport | rop::kRopScissor);
        segment(1);
        values(rop::kRopStencilReference);
        segment(2);
        values(rop::kRopBlendColor);
        rop_state_ = state;
        emitted(kRopState);
        ++rop_emits;
    }

    // Behind emit_rop: a draw that names no viewport reads none of these, except the guardband, which only gets narrower.
    void emit_viewports(const rop::RopState& state, std::span<const rop::ViewportScissor> others)
    {
        rop::emit_viewport_array(per_draw<RegisterSource::Raster>(), state, others);
    }

    void emit_fetch(const FinishedFetch& state, bool kept, std::span<const uint32_t> packets)
    {
        if (group_dirty(kFetchState) || &state != fetch_state_) {
            copy(state.block.segment(0), kFetchState);
            // A layout its pipeline does not keep goes with this draw.
            fetch_state_ = kept ? &state : nullptr;
            emitted(kFetchState);
        }
        copy(packets, 0);
    }

    // Calls the packets of an indirect command (RecordedPackets). A later draw writes their registers again,
    // whatever it wants in them.
    void call_recorded(uint64_t address, uint32_t packets, uint32_t vertex_buffers)
    {
        append_packet(words, CP_INDIRECT_BUFFER, {uint32_t(address), uint32_t(address >> 32), packets});
        constexpr std::array<uint32_t, 4> unknown{};
        for (uint32_t i = 0; i < uint32_t(std::bit_width(vertex_buffers)); ++i)
            registers_->write(vfd::kRegVfdVertexBuffer + 4 * i, unknown, kRecordedState);
        for (const uint32_t reg : {vfd::kRegPcCntl, vfd::kRegVpcPcCntl, vfd::kRegPcRestartIndex, vfd::kRegVfdIndexOffset})
            registers_->write(reg, std::span(unknown).first(reg == vfd::kRegVfdIndexOffset ? 2 : 1), kRecordedState);
    }

    size_t direct_components = 0;
    size_t static_emits = 0, rop_emits = 0;   // encode_stats(): the groups this stream built

    void trace_pm4(RuntimeTrace* trace, std::string_view scope)
    {
        pm4_trace_ = trace;
        pm4_scope_ = scope;
    }

    void emit_packet(a830::detail::Packet packet, StateGroups group = 0)
    {
        if (!packet.register_write) {
            emit_command(packet);
            return;
        }
        const bool changed = registers_->write(packet.id, packet.payload, group);
        if (changed || always_written(packet)) {
            if ((ablate_ & PIANO_BRSP_ABLATE_D) && writes_const_config(packet))
                append_packet(words, CP_WAIT_FOR_IDLE, {});
            if (pm4_trace_)
                trace_registers(packet.id, packet.payload, words.size(), true);
            append_registers(words, packet.id, packet.payload);
        } else if (pm4_trace_) {
            trace_registers(packet.id, packet.payload, words.size(), false);
        }
    }

    // Discharge a draw-edge synchronization transition. Binning never cleans
    // caches — BV builds visibility before attachments exist.
    //
    // Narrowed FBF sync rule (matching upstream Turnip tu_cmd_buffer.cc:5759-6086,
    // 6246-6275, tu_pass.cc:410-478):
    //   - GMEM FBF: no CCU clean (tile SRAM is local); emit UcheInvalidate
    //     (CACHE_INVALIDATE7 + WFI) once per tile IB (covering multi-tile
    //     CCU_RESOLVE load/clear) or after an overlapping non-FBF (NO_FLUSH)
    //     color write; 0 packets between consecutive FBF draws (FLUSH_PER_OVERLAP).
    //   - SYSMEM FBF: no CCU_CLEAN_DEPTH, CACHE_CLEAN, CCU_RESOLVE_CLEAN,
    //     CP_WAIT_MEM_WRITES, or CP_WAIT_FOR_ME. Emit SysmemColorFetch
    //     (CCU_CLEAN_COLOR + CACHE_INVALIDATE7 + WFI) only when an earlier draw
    //     in this chunk wrote an overlapping aligned region of a fetched color
    //     attachment; emit UcheInvalidate once after LoadAction::Clear when no
    //     earlier draw overlapped (DirectSysmemPass::clear_attachments already
    //     emitted CCU_RESOLVE_CLEAN + WFI); emit 0 packets otherwise.
    //   - Descriptor visibility is handled once per chunk (dmb oshst + ring
    //     prologue + begin_pass CACHE_INVALIDATE7 + WFI; descriptor BO immutable).
    void sync(SyncKind kind)
    {
        if (kind == SyncKind::None)
            return;
        if (binning_) {
            if (kind == SyncKind::MemoryBarrier) {
                append_packet(words, CP_EVENT_WRITE7, {CACHE_CLEAN});
                append_packet(words, CP_EVENT_WRITE7, {CACHE_INVALIDATE7});
                append_packet(words, CP_WAIT_FOR_IDLE, {});
            } else if (kind != SyncKind::GeneralCleanNoWait) {
                append_packet(words, CP_WAIT_FOR_IDLE, {});
            }
            return;
        }
        switch (kind) {
        case SyncKind::None:
            break;
        case SyncKind::WaitOnly:
            append_packet(words, CP_WAIT_FOR_IDLE, {});
            break;
        case SyncKind::UcheInvalidate:
            append_packet(words, CP_EVENT_WRITE7, {CACHE_INVALIDATE7});
            append_packet(words, CP_WAIT_FOR_IDLE, {});
            break;
        case SyncKind::SysmemColorFetch:
            append_packet(words, CP_EVENT_WRITE7, {CCU_CLEAN_COLOR});
            append_packet(words, CP_EVENT_WRITE7, {CACHE_INVALIDATE7});
            append_packet(words, CP_WAIT_FOR_IDLE, {});
            break;
        case SyncKind::GeneralCleanNoWait:
            append_packet(words, CP_EVENT_WRITE7, {CCU_CLEAN_COLOR});
            append_packet(words, CP_EVENT_WRITE7, {CCU_CLEAN_DEPTH});
            append_packet(words, CP_EVENT_WRITE7, {CACHE_CLEAN});
            append_packet(words, CP_EVENT_WRITE7, {CACHE_INVALIDATE7});
            break;
        case SyncKind::GeneralClean:
            append_packet(words, CP_EVENT_WRITE7, {CCU_CLEAN_COLOR});
            append_packet(words, CP_EVENT_WRITE7, {CCU_CLEAN_DEPTH});
            append_packet(words, CP_EVENT_WRITE7, {CACHE_CLEAN});
            append_packet(words, CP_EVENT_WRITE7, {CACHE_INVALIDATE7});
            append_packet(words, CP_WAIT_FOR_IDLE, {});
            break;
        case SyncKind::MemoryBarrier:
            append_packet(words, CP_EVENT_WRITE7, {CCU_CLEAN_COLOR});
            append_packet(words, CP_EVENT_WRITE7, {CCU_CLEAN_DEPTH});
            append_packet(words, CP_EVENT_WRITE7, {CCU_INVALIDATE_COLOR});
            append_packet(words, CP_EVENT_WRITE7, {CCU_INVALIDATE_DEPTH});
            append_packet(words, CP_EVENT_WRITE7, {CACHE_CLEAN});
            append_packet(words, CP_EVENT_WRITE7, {CACHE_INVALIDATE7});
            append_packet(words, CP_WAIT_FOR_IDLE, {});
            break;
        }
    }

    // GRAS_SC_CNTL, as Turnip writes it with every pipeline (tu6_emit_prim_mode_sysmem and the
    // rasterization-order state, tu_pipeline.cc:3842, 4498). A child IB starts with no known
    // value, so its first draw always writes the register: the value the previous IB, tile or
    // process left in it is never assumed (W-136 K17).
    void order_attachments(bool ordered)
    {
        if (!(ablate_ & PIANO_BRSP_ABLATE_C) && orders_attachments_ == ordered)
            return;
        orders_attachments_ = ordered;
        auto mode = NO_FLUSH;
        if (ordered)
            mode = sysmem_ ? FLUSH_PER_OVERLAP_AND_OVERWRITE : FLUSH_PER_OVERLAP;
        const auto control = GRAS_SC_CNTL(A8XX, .single_prim_mode = mode, .ccusinglecachelinesize = 2);
        append_registers(words, control.reg, std::array{uint32_t(control.value)});
    }

    void trace_descriptor_registers(RuntimeTrace& trace, Chunk& chunk, size_t draw) const
    {
        const auto pass = chunk.trace_pass;
        const auto address = [&](uint32_t reg) {
            const auto lo = registers_->find(reg);
            const auto hi = registers_->find(reg + 1);
            return !lo || !hi ? 0 : (uint64_t(*hi) << 32 | *lo);
        };
        for (auto& entry : chunk.descriptor_trace) {
            if (entry.draw != draw)
                continue;
            const bool fragment = std::string_view(entry.stage) == "fs";
            const auto reg = fragment ? REG_A7XX_SP_GFX_BINDLESS_BASE(1) : REG_A7XX_SP_GFX_BINDLESS_BASE(0);
            const auto raw = address(reg);
            entry.emitted_heap = raw & A7XX_SP_GFX_BINDLESS_BASE_DESCRIPTOR_ADDR__MASK;
            if (fragment && entry.input_attachments.bytes)
                entry.emitted_input_attachments = address(REG_A6XX_SP_PS_TEXMEMOBJ_BASE);
        }
        for (const auto reg : {REG_A7XX_SP_GFX_BINDLESS_BASE(0), REG_A7XX_SP_GFX_BINDLESS_BASE(1),
                               REG_A6XX_SP_PS_TEXMEMOBJ_BASE}) {
            const auto lo = registers_->find(reg);
            const auto hi = registers_->find(reg + 1);
            char line[176];
            if (!lo || !hi)
                std::snprintf(line, sizeof(line), "descriptor-pm4 pass=%llu draw=%zu reg=0x%x unset",
                              (unsigned long long)pass, draw, reg);
            else
                std::snprintf(line, sizeof(line), "descriptor-pm4 pass=%llu draw=%zu reg=0x%x lo=%08x hi=%08x",
                              (unsigned long long)pass, draw, reg, *lo, *hi);
            trace.emit(line);
        }
    }

    a830::detail::WordStream& words;

private:
    std::optional<bool> orders_attachments_;
    RuntimeTrace* pm4_trace_ = nullptr;
    std::string_view pm4_scope_;
    StateGroups emitted_groups_ = 0;
    const FinishedPipeline* pipeline_state_ = nullptr;
    gfx::StateAddresses pipeline_addresses_{};
    std::vector<uint32_t> resolved_; // the pipeline block with this stream's addresses
    const FinishedFetch* fetch_state_ = nullptr;
    rop::RopState rop_state_{};

    // The per-draw packets of one producer. All their registers are its own.
    template<RegisterSource Source>
    a830::detail::PacketWriter per_draw()
    {
        return {this, [](void* context, a830::detail::Packet packet) {
            auto& stream = *static_cast<DrawStream*>(context);
            stream.emit_packet(packet);
            if constexpr (Source == RegisterSource::Pipeline)
                stream.invalidate_bindless(packet);
        }};
    }

    // Copies finished packets: register writes that change something, and every other packet.
    void copy(std::span<const uint32_t> packets, StateGroups group)
    {
        if (pm4_trace_ || (ablate_ & (PIANO_BRSP_ABLATE_C | PIANO_BRSP_ABLATE_D))) {
            a830::detail::Packet packet;
            while (!packets.empty()) {
                if (!a830::detail::read_packet(packets, packet))
                    throw std::logic_error("unreadable finished packet");
                emit_packet(packet, group);
            }
            return;
        }
        uint32_t* const out = words.room(packets.size());
        words.advance(size_t(registers_->copy(packets, group, out) - out));
    }

    void emit_command(a830::detail::Packet packet)
    {
        const bool load_state = packet.id == CP_LOAD_STATE6_GEOM || packet.id == CP_LOAD_STATE6_FRAG;
        if (load_state && (ablate_ & PIANO_BRSP_ABLATE_D))
            append_packet(words, CP_WAIT_FOR_IDLE, {});
        if (load_state && pm4_trace_)
            trace_load(packet, words.size());
        a830::detail::append_pm4(words, packet);
    }

    // Gen8 SP_UPDATE_CNTL has no bindless bits. A recycled
    // descriptor table can reuse the same IOVA with different
    // contents; invalidate after both bases and before any
    // CP_LOAD_STATE6_* or texture prefetch (same rule as
    // compute's SP_CS_BINDLESS_INVALIDATE in pm4.cpp).
    void invalidate_bindless(a830::detail::Packet packet)
    {
        if (!packet.register_write || packet.id != REG_A7XX_SP_GFX_BINDLESS_BASE(1) ||
            !(bindless_active(0) || bindless_active(1)))
            return;
        const auto invalidate = A6XX_SP_GFX_BINDLESS_INVALIDATE(1);
        append_registers(words, invalidate.reg, std::array{uint32_t(invalidate.value)});
    }

    // The group's registers now hold what this emission wrote or found.
    void emitted(StateGroups group)
    {
        emitted_groups_ |= group;
        registers_->clear_clobbered(group);
    }

    // A group must emit when this stream has not emitted it yet, when another write
    // changed one of its registers since, and whenever the stream bypasses or
    // traces the table: BRSP ablation C writes every register, D makes the
    // constant configuration volatile, and a pm4 trace reports every write.
    bool group_dirty(StateGroups group) const
    {
        return !(emitted_groups_ & group) || registers_->clobbered(group) || pm4_trace_ ||
            (ablate_ & (PIANO_BRSP_ABLATE_C | PIANO_BRSP_ABLATE_D));
    }

    void trace_load(a830::detail::Packet packet, size_t ib_word) const
    {
        const auto payload = packet.payload;
        if (payload.size() < 3)
            return;
        const auto ctrl = payload[0];
        const auto type = pkt_field_get(CP_LOAD_STATE6_0_STATE_TYPE, ctrl);
        const auto src = pkt_field_get(CP_LOAD_STATE6_0_STATE_SRC, ctrl);
        const auto block = pkt_field_get(CP_LOAD_STATE6_0_STATE_BLOCK, ctrl);
        const bool geom = packet.id == CP_LOAD_STATE6_GEOM;
        constexpr std::array types{"shader", "constants", "ubo", "uav"};
        constexpr std::array sources{"direct", "bindless", "indirect", "ubo"};
        const char* block_name = block == SB6_VS_SHADER ? "vs_shader" : block == SB6_FS_SHADER ? "fs_shader" :
                                 block == SB6_VS_TEX ? "vs_tex" : block == SB6_FS_TEX ? "fs_tex" : "other";
        std::string line = "pm4-load";
        line += pm4_scope_;
        line += geom ? " stage=vs op=CP_LOAD_STATE6_GEOM" : " stage=fs op=CP_LOAD_STATE6_FRAG";
        line += " ib_word=" + std::to_string(ib_word) + " ctrl=0x" + to_hex(ctrl) +
                " dst_off=" + std::to_string(pkt_field_get(CP_LOAD_STATE6_0_DST_OFF, ctrl)) +
                " state_type=" + types[type] + " state_src=" + sources[src] + " block=" + block_name +
                " block_id=" + std::to_string(block) +
                " num_unit=" + std::to_string(pkt_field_get(CP_LOAD_STATE6_0_NUM_UNIT, ctrl)) +
                " ext_src=0x" + to_hex(uint64_t(payload[2]) << 32 | payload[1]);
        if (type == ST6_UBO && src == SS6_DIRECT && payload.size() >= 5) {
            const uint64_t address = uint64_t(payload[4] & A6XX_UBO_1_BASE_HI__MASK) << 32 | payload[3];
            line += " addr=0x" + to_hex(address) +
                    " size_vec4=" + std::to_string(pkt_field_get(A6XX_UBO_1_SIZE, payload[4]));
        }
        pm4_trace_->emit(line);
    }

    void trace_registers(uint32_t first, std::span<const uint32_t> block,
                         size_t ib_word, bool emitted) const
    {
        const std::pair<uint32_t, const char*> registers[] = {
            {SP_UPDATE_CNTL(A8XX).reg, "SP_UPDATE_CNTL"},
            {REG_A6XX_SP_VS_BASE, "SP_VS_BASE"},
            {REG_A6XX_SP_VS_BASE + 1, "SP_VS_BASE_HI"},
            {vfd::kRegVfdIndexOffset, "VFD_INDEX_OFFSET"},
            {vfd::kRegVfdIndexOffset + 1, "VFD_INSTANCE_START_OFFSET"},
        };
        for (const auto& [reg, name] : registers) {
            if (reg < first || reg - first >= block.size())
                continue;
            std::string line = "pm4-register";
            line += pm4_scope_;
            line += " name=" + std::string(name) + " reg=0x" + to_hex(reg) +
                    " value=0x" + to_hex(block[reg - first]) +
                    " ib_word=" + (emitted ? std::to_string(ib_word) : "none") +
                    (emitted ? " emitted=yes" : " emitted=no");
            pm4_trace_->emit(line);
        }
    }

    static bool writes_const_config(a830::detail::Packet packet)
    {
        return std::ranges::any_of(std::array{SP_VS_CONST_CONFIG(A8XX).reg, SP_HS_CONST_CONFIG(A8XX).reg,
                                              SP_DS_CONST_CONFIG(A8XX).reg, SP_GS_CONST_CONFIG(A8XX).reg,
                                              SP_PS_CONST_CONFIG(A8XX).reg}, [&](uint32_t reg) {
            return reg >= packet.id && reg - packet.id < packet.payload.size();
        });
    }

    bool always_written(a830::detail::Packet packet) const
    {
        // Write-triggered Gen8 SP state-invalidation registers must not be
        // suppressed on draw 1+ of a multi-draw child IB.
        return packet.id == SP_UPDATE_CNTL(A8XX).reg || (ablate_ & PIANO_BRSP_ABLATE_C) ||
               ((ablate_ & PIANO_BRSP_ABLATE_D) && writes_const_config(packet));
    }

    bool bindless_active(unsigned set) const
    {
        const auto lo = registers_->find(REG_A7XX_SP_GFX_BINDLESS_BASE(set));
        return lo && (*lo & A7XX_SP_GFX_BINDLESS_BASE_DESCRIPTOR_DESC_SIZE__MASK) == BINDLESS_DESCRIPTOR_64B;
    }

    bool sysmem_, binning_;
    uint32_t ablate_ = PIANO_BRSP_ABLATE_NONE;
    a830::detail::RegisterTables::Lease registers_;
};

// One chunk's view of its command buffer's UploadArena: every range it hands out is named in the
// chunk's accesses (manifest and pins), whichever arena BO holds it.
class Uploads {
public:
    Uploads(Device& device, Chunk& chunk, UploadArena& arena) : device_(device), chunk_(chunk), arena_(arena) {}

    gfx::GpuRange copy(std::span<const std::byte> bytes, uint32_t alignment, uint32_t flags = read)
    {
        return copy_mapped(bytes, alignment, flags).first;
    }

    // The arena owns each BO, so the mapped address remains valid when a
    // later upload advances to another BO.
    std::pair<gfx::GpuRange, std::byte*> copy_mapped(std::span<const std::byte> bytes,
                                                      uint32_t alignment, uint32_t flags = read)
    {
        if (bytes.empty())
            return {};
        std::byte* cpu = nullptr;
        auto view = allocate(bytes.size(), alignment, flags, &cpu);
        std::memcpy(cpu, bytes.data(), bytes.size());
        return {view, cpu};
    }

    // One table for all draws of the chunk (and both its child IBs) with this resident set.
    gfx::GpuRange handle_table(std::span<const HandleRow> rows)
    {
        return handle_tables_.get(rows, [&] {
            const auto count = handle_table_rows(rows, std::min<uint64_t>(UINT32_MAX, device_.memory->max_bo_bytes));
            std::byte* cpu = nullptr;
            const auto view = allocate(count * sizeof(HandleRow), alignof(uint64_t) * 2, read, &cpu);
            write_handle_table({reinterpret_cast<HandleRow*>(cpu), count}, rows);
            return view;
        });
    }

    // What an unbound texture reads: one zero image for the chunk.
    const tex::TextureDescriptor& neutral_image()
    {
        if (!neutral_image_) {
            const auto layout = tex::TextureLayout::create({});
            const auto zeros = copy(std::vector<std::byte>(layout.size_bytes()), 4096);
            neutral_image_ = tex::pack_texture(layout, {}, {zeros.iova, zeros.bytes}).sampled;
        }
        return *neutral_image_;
    }

    gfx::GpuRange roots(const StageResources& resources, uint32_t bindings)
    {
        namespace compute = piano::a830::detail;
        using Table = compute::RootTable;
        piano_direct_shader shader{};
        shader.bindings = bindings;
        compute::Dispatch dispatch{.shader = shader};
        std::vector<compute::GpuRange> ranges;
        std::vector<compute::RecordsRange> records;
        if (resources.indirect) {
            for (const auto& item : resources.indirect->records) {
                const auto buffer = range(item.storage);
                records.push_back({item.guest, {buffer.iova, buffer.bytes}});
            }
            for (const auto& view : resources.indirect->buffers) {
                const auto buffer = range(view);
                ranges.push_back({buffer.iova, buffer.bytes});
            }
        }
        const size_t extra = ranges.empty() && records.empty() ? 0
            : (ranges.size() + records.size() + buffer_slots) * sizeof(Table::Entry);
        std::byte* memory = nullptr;
        auto view = allocate(sizeof(Table) + extra, 32, read | write, &memory);
        dispatch.root_table = {view.iova, view.bytes};
        for (size_t slot = 0; slot < resources.buffers.size(); ++slot) {
            const auto buffer = range(resources.buffers[slot]);
            dispatch.arguments[slot] = {buffer.iova, buffer.bytes};
        }
        auto table = compute::pack_roots(dispatch);
        if (extra)
            compute::append_resident_ranges(table, ranges, std::move(records), memory + sizeof(Table));
        std::memcpy(memory, &table, sizeof(table));
        return view;
    }

    gfx::GpuRange allocate(uint64_t bytes, uint32_t alignment, uint32_t flags, std::byte** cpu = nullptr)
    {
        if (!bytes)
            return {};
        auto [bo, at] = arena_.allocate(device_, bytes, alignment, flags & write);
        if (cpu)
            *cpu = bo->cpu + at;
        const uint64_t address = bo->address + at;
        // The chunk names the BO since the last range it got here, as a rule.
        if (bo.get() != named_ || flags & ~named_flags_) {
            named_ = bo.get();
            named_flags_ = flags;
            merge_chunk_access(chunk_, {std::move(bo), flags});
        }
        return {address, bytes};
    }

private:
    Device& device_;
    Chunk& chunk_;
    UploadArena& arena_;
    HandleTables<gfx::GpuRange> handle_tables_;
    std::optional<tex::TextureDescriptor> neutral_image_;
    const Allocation* named_ = nullptr;
    uint32_t named_flags_ = 0;
};

// Code and the translator blobs are immutable. Pack the related ranges
// in one read-only GPU BO, publish it once, and let each chunk pin its BO.
bool bind_pipeline_programs(Device& device, Chunk& chunk, Commands& commands, const Pipeline& pipeline)
{
    auto& programs = *pipeline.programs;
    if (programs.owner.lock() != device.memory)
        return false;
    try {
        std::call_once(programs.initial_upload, [&] {
            const auto& shaders = *pipeline.shaders;
            // Each piece's bytes and the range its place goes to: the programs, then the two blobs.
            struct Piece { std::span<const std::byte> bytes; gfx::GpuRange* range; };
            std::vector<Piece> pieces;
            for (const auto program : shaders.programs())
                pieces.push_back({std::as_bytes(shaders.program(program).binary), &programs.binary[size_t(program)]});
            const size_t program_count = pieces.size();
            pieces.push_back({std::as_bytes(shaders.constant_blob(gfx::Program::RenderingVertex)), &programs.blobs[0]});
            pieces.push_back({std::as_bytes(shaders.constant_blob(gfx::Program::Fragment)), &programs.blobs[1]});
            std::vector<uint64_t> offsets(pieces.size());
            uint64_t total = 0;
            for (size_t i = 0; i < pieces.size(); ++i) {
                const uint64_t alignment = i < program_count ? 128 : 16;
                offsets[i] = (total + alignment - 1) & ~(alignment - 1);
                total = offsets[i] + pieces[i].bytes.size();
            }
            auto allocation = device.allocate(total, {}, {}, true, 0, IovaPlacement::High);
            for (size_t i = 0; i < pieces.size(); ++i) {
                const auto& [bytes, range] = pieces[i];
                if (bytes.empty())
                    continue;
                std::memcpy(allocation->cpu + offsets[i], bytes.data(), bytes.size());
                *range = {allocation->address + offsets[i], bytes.size()};
                (i < program_count ? commands.program_upload_bytes : commands.blob_upload_bytes) += bytes.size();
            }
            programs.allocation = std::move(allocation);
            programs.uploaded.store(true, std::memory_order_release);
        });
    } catch (const std::exception&) {
        // Preserve transient encoding if this device cannot accommodate the
        // combined upload. call_once leaves a failed initialization retryable.
        return false;
    }
    merge_chunk_access(chunk, {programs.allocation, read});
    return true;
}

struct PipelineUpload {
    std::array<gfx::ResidentStage, 5> stages{}; // by gfx::Program
    gfx::GpuRange patch_constants;
    std::array<gfx::GpuRange, 2> transient_blobs{};
    struct Scratch {
        gfx::GpuRange alternate;
        bool tried_alternate = false;
        bool use_alternate = true;
    };
    std::array<Scratch, 5> scratch{};
    bool resident_programs = false;
};

tex::TextureDescriptor input_attachment(const RenderPass& pass, const tiler::Plan* gmem, unsigned index)
{
    const auto& attachment = *pass.colors[index];
    const auto format = tex::metal_format_info(rop::to_metal(attachment.format)).format;
    tex::AttachmentPlane color;
    std::optional<tex::AttachmentPlane> flags;
    if (gmem) {
        const auto& plane = gmem->planes[index];
        color = {plane.offset, plane.layer_stride, gmem->tile_width * plane.bytes_per_pixel};
    } else {
        const auto& surface = attachment.backing;
        color = {range(surface.storage).iova, surface.layer_stride, surface.row_pitch};
        if (const auto& meta = surface.flags)
            flags = tex::AttachmentPlane{range(meta->storage).iova, meta->layer_stride, meta->row_pitch};
    }
    return tex::pack_input_attachment(format, pass.width, pass.height, pass.layers, pass.samples,
                                      color, gmem != nullptr, attachment.backing.tiled, flags);
}

std::vector<uint8_t> descriptor_kinds(const gfx::DirectGraphicsPipeline& pipeline, gfx::Program stage,
                                      const StageResources& resources, const PreparedStage& prepared)
{
    std::vector<uint8_t> kinds(prepared.upload.descriptors.size());
    const auto image_kind = [&](uint32_t slot) {
        if (slot >= resources.textures.size() || !resources.textures[slot])
            return uint8_t(1); // The neutral descriptor for an unbound image.
        return uint8_t(std::holds_alternative<SampledTexelBuffer>(*resources.textures[slot]) ? 4 : 1);
    };
    size_t count = 0;
    const auto all = pipeline.resources(stage);
    const size_t stride = gfx_heap_stride(all.data(), all.size());
    for (const auto& resource : all) {
        if (resource.kind == GFX_IMAGE_IDS)
            count = std::max(count, resources.indirect ? resources.indirect->images.size() : 0);
        if (resource.kind == GFX_SAMPLER_IDS && resources.indirect)
            count = std::max(count, resources.indirect->samplers.size());
    }
    for (const auto& resource : pipeline.resources(stage)) {
        size_t slot = resource.heap_index;
        if (resource.kind == GFX_IMAGE_HEAP || resource.kind == GFX_SAMPLER_HEAP) {
            const uint8_t kind = resource.kind == GFX_IMAGE_HEAP ? 1 : 3;
            for (size_t i = 0; i <= count; ++i, slot += stride)
                for (size_t j = 0; j < gfx_resource_slots(&resource); ++j)
                    if (slot + j < kinds.size())
                        kinds[slot + j] = kind;
            continue;
        }
        if (resource.kind == GFX_STORAGE_IMAGE || resource.kind == GFX_STORAGE_IMAGE_WRITE) {
            // A written storage texture needs a writable view; one only read is read like a sampled one.
            if (slot < kinds.size())
                kinds[slot] = resource.kind == GFX_STORAGE_IMAGE_WRITE ? 2 : image_kind(resource.texture);
            continue;
        }
        if (resource.kind == GFX_TEXTURE || resource.kind == GFX_COMBINED) {
            if (slot < kinds.size())
                kinds[slot] = image_kind(resource.texture);
            ++slot;
        }
        // A sampler, and a twinned sampler's linear twin (gfx_linear_twin).
        if (resource.kind == GFX_SAMPLER || resource.kind == GFX_COMBINED)
            for (size_t j = 0; j < 1 + gfx_linear_twin(&resource); ++j)
                if (slot + j < kinds.size())
                    kinds[slot + j] = 3;
    }
    return kinds;
}

std::string trace_draw_scope(const Chunk& chunk, const Commands& commands, size_t draw, bool binning)
{
    return " pass=" + std::to_string(chunk.trace_pass) +
           " chunk=" + std::to_string(commands.chunks.size()) +
           " child=" + (binning ? "binning" : "render") + " draw=" + std::to_string(draw);
}

class DrawUploads {
public:
    DrawUploads(Device& device, Chunk& chunk, Uploads& uploads, EncodeScratch& scratch)
        : uploads_(uploads), device_(device), chunk_(chunk), scratch_(scratch) {}

    // A draw can use either stage's alternate slot, but one overlapping
    // range in either stage still requires a wait.
    bool scratch_repeat = false;
    bool scratch_reuse = false;

    gfx::GpuRange bind_input_attachments(const RenderPass& pass, const tiler::Plan* gmem, uint32_t mask)
    {
        if (!mask)
            return {};
        std::array<tex::TextureDescriptor, GFX_COLOR_SLOTS> descriptors{};
        for (unsigned i = 0; i < descriptors.size(); ++i)
            if ((mask & (1u << i)) && pass.colors[i])
                descriptors[i] = input_attachment(pass, gmem, i);
        input_descriptors_ = descriptors;
        input_mask_ = mask;
        input_gmem_ = gmem != nullptr;
        const auto heap = uploads_.copy(std::as_bytes(std::span(descriptors).first(std::bit_width(mask))), 64);
        input_heap_ = heap;
        return heap;
    }

    // Decider (a): the packed FBF descriptor pair (d[0], d[1]) per bound slot.
    // The same formatted line feeds the env-only switch log and the runtime
    // trace dump. The pad operator compares this against the kext's
    // fbf-readback fault line (Adreno830Start.cpp noteFaultDetail).
    std::string fbf_desc_line(size_t draw) const
    {
        char line[512];
        size_t at = std::snprintf(line, sizeof(line), "fbf-desc draw=%zu heap=0x%llx", draw,
                                  (unsigned long long)input_heap_.iova);
        for (unsigned slot = 0; slot < GFX_COLOR_SLOTS && at + 1 < sizeof(line); ++slot) {
            if (!(input_mask_ & (1u << slot)))
                continue;
            const auto& d = input_descriptors_[slot];
            at += std::snprintf(line + at, sizeof(line) - at, " slot=%u d0=0x%08x d1=0x%08x",
                                slot, d[0], d[1]);
        }
        return std::string(line);
    }

    void log_input_attachments(size_t draw) const
    {
        const std::string line = fbf_desc_line(draw);
        static os_log_t log = os_log_create("com.unixnu.piano.direct", "fbf");
        os_log(log, "%{public}s", line.c_str());
        std::fprintf(stderr, "%s\n", line.c_str());
    }

    // A patch pipeline's vertex and hull stages, their constants and the device's shared buffer.
    gfx::PatchStages bind_patch(const Pipeline& pipeline, Commands& commands, const Draw& draw,
                                const PatchStageUploads& prepared, a830::detail::WordStream& parameters)
    {
        const auto tess = device_.tess_buffer();
        merge_chunk_access(chunk_, {tess, read | write});
        bool feedback = false, depth_feedback = false; // Neither stage samples.
        gfx::PatchStages result;
        result.vertex = bind(pipeline, gfx::Program::PatchVertex, commands, draw, prepared[0],
                             feedback, depth_feedback, parameters);
        result.hull = bind(pipeline, gfx::Program::Hull, commands, draw, prepared[1],
                           feedback, depth_feedback, parameters);
        result.buffer = tess->address;
        auto& constants = programs_.at(pipeline.shaders.get()).patch_constants;
        if (!constants.bytes) {
            const auto words = pipeline.shaders->patch_constants(tess->address);
            constants = uploads_.copy(std::as_bytes(std::span(words)), 16);
        }
        result.constants = constants;
        return result;
    }

    gfx::ResidentStage bind(const Pipeline& pipeline, gfx::Program stage, Commands& commands, const Draw& draw,
                            const PreparedStage& prepared, bool& feedback, bool& depth_feedback,
                            a830::detail::WordStream& parameters, size_t draw_index = 0, RuntimeTrace* trace = nullptr)
    {
        const auto index = unsigned(stage);
        const bool fragment = stage == gfx::Program::Fragment;
        const bool binning = stage == gfx::Program::BinningVertex;
        auto [item, inserted] = programs_.try_emplace(pipeline.shaders.get());
        auto& entry = item->second;
        if (inserted)
            entry.resident_programs = bind_pipeline_programs(device_, chunk_, commands, pipeline);
        auto& resident = entry.stages[index];
        auto private_memory = resident.private_memory;
        if (private_memory.bytes) {
            scratch_repeat = true;
            auto& scratch = entry.scratch[index];
            // A830 private memory reserves a full wave pool per SP. Bound
            // the extra space across all stages and both child IBs.
            constexpr uint64_t extra_budget = 24u << 20;
            if (!scratch.tried_alternate) {
                scratch.tried_alternate = true;
                if (private_memory.bytes <= extra_budget - chunk_.extra_private_bytes) {
                    try {
                        scratch.alternate = uploads_.allocate(private_memory.bytes, 4096, read | write);
                        chunk_.extra_private_bytes += private_memory.bytes;
                    } catch (const std::exception&) {
                        // A spare is optional. Keep the original fenced range if allocation fails.
                    }
                }
            }
            if (scratch.alternate.bytes && scratch.use_alternate) {
                private_memory = scratch.alternate;
                scratch.use_alternate = false;
            } else {
                scratch_reuse = true;
                scratch.use_alternate = true;
            }
        }
        if (!resident.binary.bytes) {
            const auto& info = pipeline.shaders->program(stage);
            if (entry.resident_programs) {
                resident.binary = pipeline.programs->binary[index];
            } else {
                resident.binary = uploads_.copy(std::as_bytes(info.binary), 128);
                commands.program_upload_bytes += resident.binary.bytes;
            }
            resident.private_memory = uploads_.allocate(info.private_bytes, 4096, read | write);
            private_memory = resident.private_memory;
        }
        if (trace && commands.trace_options.programs && trace->matches(pipeline.vertex_name, pipeline.fragment_name)) {
            chunk_.trace_matched = true;
            const auto& info = pipeline.shaders->program(stage);
            const std::string key = "program pass=" + std::to_string(chunk_.trace_pass) +
                " draw=" + std::to_string(draw_index) + " stage=" + (fragment ? "fs" : "vs") +
                " bin=0x" + to_hex(resident.binary.iova) +
                " chunk=" + std::to_string(commands.chunks.size()) +
                " child=" + (binning ? "binning" : "render");
            if (trace->emit(key + " bytes=" + std::to_string(info.binary.size_bytes()) +
                " name=" + (fragment ? pipeline.fragment_name : pipeline.vertex_name) +
                " instr_units=" + std::to_string(info.instruction_units) +
                " const_vec4s=" + std::to_string(info.const_vec4s) +
                " full_regs=" + std::to_string(info.full_registers) +
                " half_regs=" + std::to_string(info.half_registers) +
                " mergedregs=" + std::to_string(info.merged_registers) +
                " private=0x" + to_hex(private_memory.iova) +
                " private_bytes=" + std::to_string(info.private_bytes))) {
                trace_bytes(key, std::as_bytes(info.binary),
                            [&](const auto& line) { return trace->emit(line); });
            }
        }
        // The stages the translator makes for a patch pipeline have no constants of their own.
        const bool patch = stage == gfx::Program::PatchVertex || stage == gfx::Program::Hull;
        gfx::GpuRange none;
        auto& blob = patch ? none : entry.resident_programs ? pipeline.programs->blobs[fragment] :
                                                              entry.transient_blobs[fragment];
        if (!entry.resident_programs && !blob.bytes) {
            blob = uploads_.copy(std::as_bytes(pipeline.shaders->constant_blob(stage)), 16);
            commands.blob_upload_bytes += blob.bytes;
        }
        const auto& resources = fragment ? *draw.fragment : *draw.vertex;
        const auto& upload = prepared.upload;
        ++commands.reused_stages;
        const bool copy_parameters = !prepared.indirect_parameters.empty();
        // The command processor writes an indirect draw's uploads, and the trace reads its draw's back.
        StageRanges own;
        auto& ranges = copy_parameters || trace ? own : prepared.uploaded;
        const bool fresh = ranges.chunk != scratch_.chunk;
        if (patch || !commands.attachment_backings_changed) {
            ranges.feedback = prepared.feedback;
            ranges.depth_feedback = prepared.depth_feedback;
        } else if (fresh) {
            std::tie(ranges.feedback, ranges.depth_feedback) = stage_feedback(scratch_.tables.targets, prepared, resources);
        }
        feedback |= ranges.feedback;
        depth_feedback |= ranges.depth_feedback;
        const auto own_word = [](const gfx::DrawOperand& operand, const auto& words) {
            return operand.value == gfx::DrawOperand::Value::base_vertex ? words.base_vertex : words.base_instance;
        };
        const bool same_base = std::ranges::none_of(upload.operands, [&](const gfx::DrawOperand& operand) {
            return own_word(operand, draw.command) != own_word(operand, ranges);
        });
        const bool new_data = fresh || !same_base || upload.status_dword != UINT32_MAX; // A status word is one draw's.
        auto& roots = ranges.roots;
        std::byte* data_cpu = nullptr;
        if (new_data) {
            std::tie(ranges.data, data_cpu) = uploads_.copy_mapped(std::as_bytes(std::span(upload.data)),
                16, read | (copy_parameters ? write : 0));
            ranges.base_vertex = draw.command.base_vertex;
            ranges.base_instance = draw.command.base_instance;
            auto* data = reinterpret_cast<uint32_t*>(data_cpu);
            for (const auto& operand : upload.operands)
                data[operand.dword] = own_word(operand, draw.command);
            if (blob.bytes && upload.data.size() >= (GFX_BLOB_SLOT + 1) * 4)
                std::memcpy(data + GFX_BLOB_SLOT * 4, &blob.iova, sizeof(blob.iova));
            if (upload.root_dword != UINT32_MAX) {
                if (fresh)
                    roots = uploads_.roots(resources, draw.recorded && draw.recorded->own_buffers ? 0u : upload.buffer_mask);
                std::memcpy(data + upload.root_dword, &roots.iova, sizeof(roots.iova));
            }
            if (upload.status_dword != UINT32_MAX) {
                const uint64_t status = uploads_.copy(std::array<std::byte, 32>{}, 32, read | write).iova;
                std::memcpy(data + upload.status_dword, &status, sizeof(status));
            }
            const auto record_buffer = [&](size_t dword, gfx::GpuRange buffer) {
                auto* record = data + dword;
                record[0] = uint32_t(buffer.iova);
                record[1] = uint32_t(buffer.iova >> 32);
                record[2] = uint32_t(buffer.bytes);
            };
            if (fresh) {
                ranges.directories.clear();
                for (const auto& directory : upload.directories)
                    ranges.directories.push_back(uploads_.handle_table(directory.rows));
                if (!upload.linear_views.empty())
                    ranges.linear_views = uploads_.copy(std::as_bytes(std::span(upload.linear_views)), 16);
            }
            for (size_t i = 0; i < upload.directories.size(); ++i)
                record_buffer(upload.directories[i].dword, ranges.directories[i]);
            if (!upload.linear_views.empty())
                record_buffer(GFX_LINEAR_SLOT * 4, ranges.linear_views);
        }
        auto bound = resident;
        bound.private_memory = private_memory;
        bound.data = ranges.data;
        const auto* data = reinterpret_cast<const uint32_t*>(data_cpu);
        if (copy_parameters) {
            const auto args = range(draw.indirect_args).iova + draw.command.args_offset;
            for (const auto& [dst, src] : prepared.indirect_parameters) {
                RecordedPackets::copy_word(parameters, bound.data.iova + 4 * dst, args + src);
            }
            // The root table's entries of the record's buffers: the address a shader uses, the one it is given, the size.
            // Its sorted ranges are only the memory the encoder declared, which a record's buffers are in.
            for (auto slots = roots.bytes && draw.recorded && draw.recorded->own_buffers ? prepared.upload.buffer_mask : 0u;
                 slots; slots &= slots - 1) {
                const unsigned slot = std::countr_zero(slots);
                const uint64_t entry = roots.iova + (PIANO_ROOT_FIRST_SLOT + slot) * sizeof(a830::detail::RootTable::Entry);
                const uint64_t buffer = args + render::record_buffer(fragment, slot);
                for (const uint64_t word : {0, 4, 8, 12})
                    RecordedPackets::copy_word(parameters, entry + word, buffer + word % 8);
                RecordedPackets::copy_word(parameters, entry + 16, args + record_extent(fragment, slot));
            }
        }
        tex::TextureDescriptor* descriptors = nullptr;
        if (fresh) {
            const auto [descriptor_range, descriptor_cpu] =
                uploads_.copy_mapped(std::as_bytes(std::span(upload.descriptors)), 64);
            ranges.descriptors = descriptor_range;
            descriptors = reinterpret_cast<tex::TextureDescriptor*>(descriptor_cpu);
            for (const auto slot : upload.null_images) {
                if (slot >= upload.descriptors.size())
                    throw std::logic_error("neutral image slot exceeds the uploaded descriptor table");
                descriptors[slot] = uploads_.neutral_image();
            }
            ranges.chunk = scratch_.chunk;
        }
        bound.descriptors = ranges.descriptors;
        if (trace && trace->matches(pipeline.vertex_name, pipeline.fragment_name)) {
            const char* stage_name = fragment ? "fs" : "vs";
            if (commands.trace_options.programs) {
                const std::string scope = trace_draw_scope(chunk_, commands, draw_index, binning) +
                                          " stage=" + stage_name;
                trace->emit("upload-scope" + scope + " data=0x" + to_hex(bound.data.iova) +
                            " data_bytes=" + std::to_string(bound.data.bytes) +
                            " buffer_mask=0x" + to_hex(prepared.upload.buffer_mask));
                for (unsigned slot = 0; slot < resources.buffers.size(); ++slot) {
                    if (!(prepared.upload.buffer_mask & (1u << slot)))
                        continue;
                    const auto& view = resources.buffers[slot];
                    const auto binding = range(view);
                    std::string line = "shader-buffer" + scope + " slot=" + std::to_string(slot) +
                        " iova=0x" + to_hex(binding.iova) + " offset=" + std::to_string(view.offset) +
                        " bytes=" + std::to_string(binding.bytes);
                    const unsigned dword = slot * 4;
                    if (dword + 4 <= prepared.upload.data.size()) {
                        const uint64_t address = uint64_t(data[dword + 1]) << 32 | data[dword];
                        line += " blob_dword=" + std::to_string(dword) + " buffer_iova=0x" + to_hex(address) +
                                " buffer_bytes=" + std::to_string(data[dword + 2]);
                    }
                    trace->emit(line);
                }
            }
            // The binning program and its per-draw records are enough to
            // compare its inputs. The rendering path dumps full resources.
            if (binning)
                return bound;
            if (commands.trace_options.descriptors) {
                const gfx::GpuRange inputs = (fragment && pipeline.shaders->input_attachment_mask()) ? input_heap_ : gfx::GpuRange{};
                chunk_.descriptor_trace.push_back({draw_index, stage_name, bound.descriptors, bound.data, roots, inputs,
                    descriptor_kinds(*pipeline.shaders, stage, resources, prepared),
                    prepared.upload.buffer_mask, prepared.upload.written_buffers, 0, 0, input_gmem_});
                const std::string prefix = "descriptor-encode pass=" + std::to_string(chunk_.trace_pass) +
                                           " draw=" + std::to_string(draw_index) + " stage=" + stage_name;
                trace->emit(prefix + " heap=0x" + to_hex(bound.descriptors.iova) +
                            " bytes=" + std::to_string(bound.descriptors.bytes) +
                            " data=0x" + to_hex(bound.data.iova) + " root=0x" + to_hex(roots.iova) +
                            " root_dword=" + std::to_string(prepared.upload.root_dword));
                for (const auto& resource : pipeline.shaders->resources(stage)) {
                    trace->emit(prefix + " set=" + std::to_string(resource.set) +
                                " binding=" + std::to_string(resource.binding) +
                                " kind=" + std::to_string(resource.kind) +
                                " heap_slot=" + std::to_string(resource.heap_index) +
                                " buffer=" + std::to_string(resource.buffer) +
                                " texture=" + std::to_string(resource.texture) +
                                " sampler=" + std::to_string(resource.sampler));
                }
                for (size_t slot = 0; slot < prepared.upload.descriptors.size(); ++slot) {
                    std::string line = prefix + " slot=" + std::to_string(slot);
                    RuntimeTrace::append_hex(line, std::as_bytes(std::span(descriptors + slot, 1)), 64);
                    trace->emit(line);
                }
            }
            const std::string head = "upload draw=" + std::to_string(draw_index) +
                                     " stage=" + stage_name;
            // The first 1 KiB per buffer, in 128-byte lines with their offset so each
            // line stays under os_log's public-string limit on the fallback path. The
            // CA fixed_frag_* shape-config bytes sit at +0x240..0x280 of the argument
            // block (REA-rounded round 3), past the old 256-byte cut.
            const auto dump = [&](const std::string& kind, std::span<const std::byte> bytes) {
                constexpr size_t limit = 1024, chunk = 128;
                const size_t shown = std::min(bytes.size(), limit);
                for (size_t at = 0; at < shown || at == 0; at += chunk) {
                    std::string line = kind + " +0x" + to_hex(at);
                    RuntimeTrace::append_hex(line, bytes.subspan(at, std::min(chunk, shown - at)), chunk);
                    if (at + chunk >= shown && bytes.size() > limit)
                        line += " ...";
                    trace->emit(line);
                    if (shown == 0)
                        break;
                }
            };
            dump(head + " data", {data_cpu, size_t(bound.data.bytes)});
            dump(head + " blob", std::as_bytes(std::span(pipeline.shaders->constant_blob(stage))));
            const auto& buffers = resources.buffers;
            for (unsigned slot = 0; slot < buffer_slots; ++slot) {
                const auto& view = buffers[slot];
                if (!view.buffer)
                    continue;
                auto bytes = view.buffer.contents();
                if (bytes.empty())
                    continue; // Sparse.
                const size_t length = view.length
                                          ? std::min(view.length, bytes.size() - view.offset)
                                          : bytes.size() - view.offset;
                dump(head + " buffer" + std::to_string(slot) +
                         " gpu=0x" + to_hex(view.buffer.gpu_address() + view.offset) +
                         " len=" + std::to_string(length),
                     bytes.subspan(view.offset, length));
            }
        }
        return bound;
    }

private:
    Uploads& uploads_;
    Device& device_;
    Chunk& chunk_;
    EncodeScratch& scratch_;
    std::map<const gfx::DirectGraphicsPipeline*, PipelineUpload> programs_;
    std::array<tex::TextureDescriptor, GFX_COLOR_SLOTS> input_descriptors_{};
    uint32_t input_mask_ = 0;
    gfx::GpuRange input_heap_{};
    bool input_gmem_ = false;
};

// The A830's standard sample positions (Turnip: standardSampleLocations, the Vulkan table), the
// positions of a pass without custom ones and of a sample the client gave none.
constexpr std::array<SamplePosition, 2> standard_positions_2x{{{0.75f, 0.75f}, {0.25f, 0.25f}}};
constexpr std::array<SamplePosition, 4> standard_positions_4x{
    {{0.375f, 0.125f}, {0.875f, 0.375f}, {0.125f, 0.625f}, {0.625f, 0.875f}}};

// tu6_emit_sample_locations<A8XX> (tu_pipeline.cc): GRAS_SC and RB MSAA_SAMPLE_POS_CNTL, then
// the positions in GRAS_SC / RB PROGRAMMABLE_MSAA_POS_0..1, 4.4 fixed nibbles per sample
// clamped to [0, 15/16] (sampleLocationCoordinateRange). A8XX has no TPL1 copy. Every draw
// IB writes the control register, so a pass never inherits another pass's (or another
// process's) positions; the IB is replayed for every bin and the binning pass, so they all
// rasterize at the same positions.
void emit_sample_positions(a830::detail::WordStream& words, const RenderPass& pass)
{
    // Eight samples keep the standard positions whatever the pass asks for: that the registers take eight is not measured
    // (tests/sample-positions). Apple's OpenGL renderer names positions on every MSAA pass, at eight samples Metal's
    // standard ones (measured, dm-257), which are the hardware's too as far as its 2 and 4 samples tell. Another client's
    // edges move by less than a pixel.
    const bool enable = pass.samples > 1 && pass.samples <= max_custom_sample_positions && pass.sample_position_count != 0;
    const auto gras = GRAS_SC_MSAA_SAMPLE_POS_CNTL(A8XX, .location_enable = enable);
    const auto rb = A6XX_RB_MSAA_SAMPLE_POS_CNTL(.location_enable = enable);
    append_registers(words, gras.reg, std::array{uint32_t(gras.value)});
    append_registers(words, rb.reg, std::array{uint32_t(rb.value)});
    if (!enable)
        return;
    const auto* standard = pass.samples == 2 ? standard_positions_2x.data() : standard_positions_4x.data();
    uint64_t packed = 0;
    for (uint32_t i = 0; i < pass.samples; ++i) {
        const auto& p = i < pass.sample_position_count ? pass.sample_positions[i] : standard[i];
        // NaN takes the pixel centre; std::clamp keeps the rest in the register's range.
        const float x = std::isnan(p.x) ? 0.5f : std::clamp(p.x, 0.f, 0.9375f);
        const float y = std::isnan(p.y) ? 0.5f : std::clamp(p.y, 0.f, 0.9375f);
        packed |= uint64_t(A6XX_RB_PROGRAMMABLE_MSAA_POS_0_SAMPLE_0_X(x) |
                           A6XX_RB_PROGRAMMABLE_MSAA_POS_0_SAMPLE_0_Y(y)) << (i * 8);
    }
    const auto words_of = std::array{uint32_t(packed), uint32_t(packed >> 32)};
    append_registers(words, GRAS_SC_PROGRAMMABLE_MSAA_POS_0(A8XX).reg, words_of);
    append_registers(words, REG_A6XX_RB_PROGRAMMABLE_MSAA_POS_0, words_of);
}

// tu6_emit_fragment_shading_rate<A8XX> (tu_pipeline.cc): fragments as large as the pass's rates say (the attachment
// combiner replaces the pipeline's own 1 by 1), or without `on` the registers of a pipeline without shading rates.
void emit_shading_rate(a830::detail::WordStream& words, bool on)
{
    const auto write = [&](fd_reg_pair reg) { append_registers(words, reg.reg, std::array{uint32_t(reg.value)}); };
    if (!on) {
        write(A6XX_RB_VRS_CONFIG());
        write(SP_VRS_CONFIG(A8XX));
        write(GRAS_VRS_CONFIG(A8XX));
        return;
    }
    write(A6XX_RB_VRS_CONFIG(.unk2 = true, .attachment_fsr_enable = true));
    write(SP_VRS_CONFIG(A8XX, .attachment_fsr_enable = true));
    write(GRAS_VRS_CONFIG(A8XX, .combiner_op_1 = FSR_COMBINER_OP_KEEP, .combiner_op_2 = FSR_COMBINER_OP_REPLACE,
                          .combiner_clamp_mode = FSR_COMBINER_CLAMP_16_SAMP, .attachment_fsr_enable = true));
}

// tu7_emit_subpass_shading_rate<A8XX> (tu_cmd_buffer.cc). A draw IB with rates leaves none behind.
void emit_rate_image(a830::detail::WordStream& words, const ShadingRates& rates)
{
    const uint64_t address = rates.texels.buffer ? range(rates.texels).iova : 0;
    const auto info = GRAS_QUALITY_BUFFER_INFO(A8XX, .layered = address != 0, .tile_mode = TILE6_LINEAR);
    const auto size = GRAS_QUALITY_BUFFER_DIMENSION(A8XX, .width = rates.width, .height = rates.height);
    const auto pitch = GRAS_QUALITY_BUFFER_PITCH(A8XX, .pitch = rates.row_pitch,
                                                 .array_pitch = rates.row_pitch * rates.height);
    const fd_reg_pair base[] = {GRAS_QUALITY_BUFFER_BASE(A8XX, .qword = address)};   // the builder of a 64-bit register makes two
    append_registers(words, info.reg, std::array{uint32_t(info.value), uint32_t(size.value)});
    append_registers(words, pitch.reg, std::array{uint32_t(pitch.value)});
    append_registers(words, base[0].reg, std::array{uint32_t(address), uint32_t(address >> 32)});
    append_packet(words, CP_EVENT_WRITE7, {LRZ_Q_CACHE_INVALIDATE});
}

using OcclusionSlot = PassCoverage::Slot;
static_assert(sizeof(OcclusionSlot) == 32);

struct VisibilityPlan {
    RenderBuffer scratch;
    std::vector<VisibilityQuery> queries;
    std::optional<unsigned> whole_pass; // one count of every draw (PassCoverage), not the application's queries

    bool counts(const Draw& draw) const noexcept
    {
        return whole_pass || draw.visibility_mode != VisibilityMode::Disabled;
    }

    int32_t slot_for(const Draw& draw) const noexcept
    {
        if (whole_pass)
            return int32_t(*whole_pass);
        if (draw.visibility_mode == VisibilityMode::Disabled)
            return -1;
        for (size_t i = 0; i < queries.size(); ++i)
            if (queries[i].offset == draw.visibility_offset)
                return int32_t(i);
        return -1;
    }

    uint64_t slot_iova(int32_t slot) const noexcept
    {
        return scratch.gpu_address() + uint64_t(slot) * sizeof(OcclusionSlot);
    }
};

// What the draws of WindowServer's passes take is about 60 words each, a state change more.
size_t expected_draw_words(size_t draws)
{
    return std::min<size_t>(ib_limit, draws * 96 + 384);
}

void lower_draws(Device& device, EncodeScratch& scratch, a830::detail::WordStream& out, Commands& commands, Chunk& chunk,
                 Uploads& upload_arena, const RenderPass& pass, std::span<const Draw> draws,
                 std::span<const DrawScan> scans, const tiler::Plan* gmem,
                 bool binning, uint32_t input_attachments, uint32_t ablate,
                 const VisibilityPlan* visibility = nullptr,
                 uint32_t trailing_barrier_scope = 0,
                 std::vector<lrz::Patch>* lrz_patches = nullptr,
                 std::vector<perf::DrawWords>* draw_words = nullptr)
{
    const auto stage = binning ? gfx::Program::BinningVertex : gfx::Program::RenderingVertex;
    DrawStream stream(device, out, !gmem, binning, ablate);
    emit_sample_positions(stream.words, pass);
    const bool rated = !binning && pass.rates.texels.buffer;
    bool coarse = rated;
    if (rated) {
        emit_rate_image(stream.words, pass.rates);
        emit_shading_rate(stream.words, true);
    }
    DrawUploads uploads(device, chunk, upload_arena, scratch);
    const auto inputs = uploads.bind_input_attachments(pass, gmem, input_attachments);
    RuntimeTrace* trace = !binning && commands.trace_options.text ? device.trace : nullptr;
    RuntimeTrace* programs = commands.trace_options.programs ? device.trace : nullptr;
    // perf7's ColorWrites state, per child IB rather than per draw. `written`
    // collects the allocations the undischarged writers touched; a later draw
    // discharges only when it reads one of them.
    PendingWrites pending = PendingWrites::Clean;
    std::vector<const Allocation*> written;
    uint32_t clear_dirty = 0;
    if (!binning && !gmem) {
        for (unsigned c = 0; c < pass.colors.size(); ++c)
            if (pass.colors[c] && pass.colors[c]->load == tiler::LoadAction::Clear)
                clear_dirty |= 1u << c;
    }
    // Multi-tile GMEM replays this draw IB after each tile's transfer_tile
    // (CCU_RESOLVE + CCU_RESOLVE_CLEAN + WFI) without invalidating UCHE between
    // tiles. One UcheInvalidate before the first FBF draw closes that hazard.
    bool gmem_tile_dirty = !binning && gmem != nullptr && input_attachments != 0;
    ColorWriteTracker color_writes;
    uint32_t chunk_fbf_draws = 0, chunk_sysmem_flushes = 0, chunk_clear_invalidates = 0;
    uint32_t chunk_gmem_invalidates = 0, chunk_general_discharges = 0, chunk_elided = 0;
    bool ordered = false; // whether the draw at hand reads the pass's own attachments
    std::optional<uint32_t> previous_lrz;
    int32_t open_visibility_slot = -1;
    size_t fitting_draws = 0;
    // Keep room in a recovered prefix for ending an occlusion query and
    // discharging shader writes or framebuffer feedback at the child tail.
    const size_t tail_words = rated ? 64 : 32;
    auto begin_visibility = [&](int32_t slot) {
        const uint64_t iova = visibility->slot_iova(slot);
        append_registers(stream.words, REG_A6XX_RB_SAMPLE_COUNTER_CNTL,
                         std::array{uint32_t(A6XX_RB_SAMPLE_COUNTER_CNTL_COPY)});
        append_packet(stream.words, CP_EVENT_WRITE7, {
            uint32_t(CP_EVENT_WRITE7_0_EVENT(ZPASS_DONE) | CP_EVENT_WRITE7_0_WRITE_SAMPLE_COUNT),
            uint32_t(iova), uint32_t(iova >> 32),
        });
    };
    auto end_visibility = [&](int32_t slot) {
        const uint64_t iova = visibility->slot_iova(slot);
        append_registers(stream.words, REG_A6XX_RB_SAMPLE_COUNTER_CNTL,
                         std::array{uint32_t(A6XX_RB_SAMPLE_COUNTER_CNTL_COPY)});
        append_packet(stream.words, CP_EVENT_WRITE7, {
            uint32_t(CP_EVENT_WRITE7_0_EVENT(ZPASS_DONE) |
                     CP_EVENT_WRITE7_0_WRITE_SAMPLE_COUNT |
                     CP_EVENT_WRITE7_0_SAMPLE_COUNT_END_OFFSET |
                     CP_EVENT_WRITE7_0_WRITE_ACCUM_SAMPLE_COUNT_DIFF),
            uint32_t(iova), uint32_t(iova >> 32),
        });
        append_packet(stream.words, CP_WAIT_FOR_IDLE, {});
        append_packet(stream.words, CP_BARRIER, {1u});
    };
    // Consecutive draws of indirect command buffers take their operands from the records at once, before the first: the
    // copies are a buffer of their own, whose call is written when the last of them is known.
    std::optional<size_t> recorded_call;
    a830::detail::HeapWords recorded_copies;
    const auto end_recorded = [&] {
        if (!recorded_call)
            return;
        const auto copies = upload_arena.copy(std::as_bytes(recorded_copies.words()), 16);
        stream.words.set(*recorded_call, uint32_t(copies.iova));
        stream.words.set(*recorded_call + 1, uint32_t(copies.iova >> 32));
        stream.words.set(*recorded_call + 2, uint32_t(copies.bytes / sizeof(uint32_t)));
        recorded_call.reset();
        recorded_copies.truncate(0);
    };
    for (size_t i = 0; i < draws.size(); ++i) try {
        const auto trace_begin_word = stream.words.size();
        const auto& draw = draws[i];
        if (!draw.recorded || draw.barrier_before_scope ||
            recorded_copies.size() > ib_limit - RecordedPackets::max_copy_words)
            end_recorded();
        const bool reads_records = draw.recorded && !recorded_call;
        const auto& pipeline = scans[i].variant ? *scans[i].variant : commands.pipeline(draw.pipeline);
        const bool trace_pm4 = programs && programs->matches(pipeline.vertex_name, pipeline.fragment_name);
        if (trace && commands.trace_options.has_match) {
            std::array<gfx::GpuRange, buffer_slots> buffers;
            std::ranges::transform(draw.vertex->buffers, buffers.begin(), [](const auto& buffer) {
                return range(buffer);
            });
            pipeline.shaders->trace_vertex_bindings(buffers);
        }
        bool feedback = false, depth_feedback = false;
        a830::detail::HeapWords own_parameters;
        auto& parameters = draw.recorded ? recorded_copies : own_parameters;
        uploads.scratch_reuse = false;
        uploads.scratch_repeat = false;
        // Both vertex programs are of one function and read its bindings alike.
        auto vertex = uploads.bind(pipeline, stage, commands, draw, scans[i].stage(0), feedback, depth_feedback, parameters,
                                   i, binning ? programs : trace);
        gfx::ResidentStage fragment{};
        if (!binning) {
            fragment = uploads.bind(pipeline, gfx::Program::Fragment, commands, draw, scans[i].stage(1),
                                    feedback, depth_feedback, parameters, i, trace);
            fragment.input_attachments = inputs;
        }
        std::optional<gfx::PatchStages> patch;
        if (draw.patch)
            patch = uploads.bind_patch(pipeline, commands, draw, *scans[i].patch, parameters);
        auto state = [&] {
            try {
                return rop_state(draw, pass, pipeline, depth_feedback);
            } catch (const std::invalid_argument& e) {
                throw std::invalid_argument(with_pipeline_names(pipeline, e.what()));
            }
        }();
        if (binning) {
            // BV builds visibility before attachments are set up. Bypass
            // depth/stencil with FS so BV doesn't consult stale tile state.
            state.depth_stencil = {.depth_write_enabled = false};
            state.shader = {false, false, false, false, true};
            state.rasterizer.depth_plane = rop::DepthPlaneMode::Auto;
        }
        const gfx::DrawState shader_state{draw.primitive_restart, draw.provoking_vertex_last,
                                          state.blend.alpha_to_coverage, depth_feedback};
        if (!binning) {
            const auto effects = pipeline.shaders->fragment_effects(shader_state);
            state.shader.kills_fragments |= effects.exports_stencil || effects.exports_sample_mask;
            // Turnip tu_cmd_buffer.cc:8340-8347: a memory write, a stencil or depth
            // export takes the late plane; [[early_fragment_tests]] takes the early
            // plane above all else. A sampled depth attachment stays late as well.
            if (effects.early_fragment_tests)
                state.rasterizer.depth_plane = rop::DepthPlaneMode::ForceEarlyZ;
            else if (effects.force_late_z || (effects.late_depth && depth_feedback))
                state.rasterizer.depth_plane = rop::DepthPlaneMode::ForceLateZ;
            // Turnip tu_cmd_buffer.cc:8132-8148: occlusion queries with fragment
            // discard, sample-mask kill or alpha-to-coverage must count post-FS
            // samples in late-Z.
            if (draw.visibility_mode != VisibilityMode::Disabled &&
                (state.shader.kills_fragments || state.blend.alpha_to_coverage) &&
                state.rasterizer.depth_plane == rop::DepthPlaneMode::Auto)
                state.rasterizer.depth_plane = rop::DepthPlaneMode::ForceLateZ;
        }
        // The binning program is the rendering one without some outputs: it reads the same buffers or fewer.
        const auto& fetch = scans[i].fetch;
        scratch.binning_fetch.reset();
        const auto& fetch_layout = binning ? fetch_state(pipeline, stage, scratch.binning_fetch) : *fetch.fixed;
        const bool fetch_kept = !(binning ? scratch.binning_fetch : fetch.spare);
        const uint32_t read_mask = binning ? 0u : scans[i].input_attachments;
        const bool reads_own_attachments = read_mask != 0;
        const AlignedRect color_rect = binning ? AlignedRect{} : draw_color_rect(pass, draw);
        // Discharge only where a consumer needs it:
        //  1) general_discharge: sampled feedback or a pending shader-write
        //     allocation that this draw reads -> full GeneralClean (4 cleans + WFI).
        //  2) reads_own_attachments (FBF):
        //     - GMEM: UcheInvalidate once per tile or after an overlapping
        //       non-FBF (NO_FLUSH) color write; 0 packets otherwise.
        //     - SYSMEM: SysmemColorFetch (CCU_CLEAN_COLOR + CACHE_INVALIDATE7 + WFI)
        //       only when an earlier draw wrote an overlapping aligned region of
        //       a fetched color attachment; UcheInvalidate once after a pass
        //       clear when no prior draw overlapped; 0 packets otherwise.
        //  3) uploads.scratch_reuse: bare WFI if no stronger sync ran.
        // A record may name any of the memory its command buffer reaches: all of it counts as read.
        bool reads_pending = reads_records;
        if (!reads_pending && !written.empty())
            reads_pending = scans[i].any_access([&](const Access& access) {
                return (access.flags & read) && std::ranges::any_of(written, [&](const Allocation* item) {
                    return shares_backing(item, access.allocation.get());
                });
            });
        const bool explicit_barrier = draws[i].barrier_before_scope != 0 &&
            (i > 0 || (gmem && gmem->tiles_x * gmem->tiles_y > 1));
        const bool general_discharge = feedback || (pending != PendingWrites::Clean && reads_pending);
        SyncKind sync_kind = SyncKind::None;
        if (explicit_barrier) {
            sync_kind = SyncKind::MemoryBarrier;
        } else if (general_discharge) {
            sync_kind = SyncKind::GeneralClean;
        } else if (reads_own_attachments) {
            if (gmem) {
                if (gmem_tile_dirty || color_writes.overlaps(read_mask, color_rect))
                    sync_kind = SyncKind::UcheInvalidate;
            } else {
                if (color_writes.overlaps(read_mask, color_rect))
                    sync_kind = SyncKind::SysmemColorFetch;
                else if (clear_dirty & read_mask)
                    sync_kind = SyncKind::UcheInvalidate;
            }
        }
        if (sync_kind == SyncKind::None && uploads.scratch_reuse)
            sync_kind = SyncKind::WaitOnly;
        if (sync_kind == SyncKind::None && uploads.scratch_repeat)
            ++chunk.private_scratch_waits_elided;
        stream.sync(sync_kind);
        if (reads_own_attachments) {
            ++chunk_fbf_draws;
            if (sync_kind == SyncKind::GeneralClean || sync_kind == SyncKind::MemoryBarrier)
                ++chunk_general_discharges;
            else if (sync_kind == SyncKind::SysmemColorFetch)
                ++chunk_sysmem_flushes;
            else if (sync_kind == SyncKind::UcheInvalidate)
                ++(gmem ? chunk_gmem_invalidates : chunk_clear_invalidates);
            else
                ++chunk_elided;
        }
        if (!binning) {
            if (sync_kind == SyncKind::GeneralClean || sync_kind == SyncKind::MemoryBarrier) {
                // GeneralClean flushes both CCU and UCHE, ordering every pending
                // shader writer and every prior color write.
                if (pending != PendingWrites::Clean) {
                    pending = PendingWrites::Clean;
                    written.clear();
                }
                color_writes.clear();
                clear_dirty = 0;
                gmem_tile_dirty = false;
            } else if (sync_kind == SyncKind::SysmemColorFetch) {
                // CCU_CLEAN_COLOR + CACHE_INVALIDATE7 cleans the whole color CCU
                // and invalidates UCHE, without cleaning pending shader-buffer writes.
                color_writes.clear();
                clear_dirty = 0;
            } else if (sync_kind == SyncKind::UcheInvalidate) {
                // CACHE_INVALIDATE7 invalidates the whole UCHE without flushing CCU.
                clear_dirty = 0;
                gmem_tile_dirty = false;
                if (gmem)
                    color_writes.clear();
            }
            // Track color writes for subsequent FBF reads. In SYSMEM every color
            // write dirties its aligned region in CCU; in GMEM only non-FBF
            // (NO_FLUSH) draws dirty UCHE coherence while consecutive FBF draws
            // remain ordered by GRAS_SC_CNTL.single_prim_mode = FLUSH_PER_OVERLAP.
            if (!gmem || !reads_own_attachments) {
                uint32_t write_mask = 0;
                for (unsigned c = 0; c < state.color_attachment_count; ++c)
                    if (pass.colors[c] && state.blend.attachments[c].write_mask != 0)
                        write_mask |= 1u << c;
                color_writes.record(write_mask, color_rect);
            }
        }
        if (scans[i].shader_writes) {
            // The writer's own accesses are recorded read|write, so collect the
            // write side only; a writer that is the IB's last draw leaves the
            // state for the trailing sync to discharge across the replay.
            pending = i + 1 == draws.size() ? PendingWrites::AfterExecution : PendingWrites::Unordered;
            scans[i].any_access([&](const Access& access) {
                if (access.flags & write)
                    written.push_back(access.allocation.get());
                return false;
            });
            if (draw.recorded && draw.recorded->reachable)
                for (const auto& view : *draw.recorded->reachable)
                    written.push_back(commands.access(view, write).allocation.get());
        }
        // A draw that samples an attachment of its own pass reads what earlier primitives wrote, as framebuffer fetch does.
        // In SYSMEM a compressed attachment is two buffers, texels and flags: unless the draw's primitives are ordered, one of
        // them can reach memory without the other, and the draw then reads, or writes back, blocks that lost their content.
        // Turnip sets the same mode for its feedback loops (tu6_emit_prim_mode_sysmem).
        ordered = reads_own_attachments || feedback;
        stream.order_attachments(ordered);
        if (reads_own_attachments && fbf_trace_enabled())
            uploads.log_input_attachments(i);
        if (trace && trace->matches(pipeline.vertex_name, pipeline.fragment_name)) {
            char head[320];
            std::snprintf(head, sizeof(head), "draw=%zu vs=%s fs=%s fbf=%d a2c=%d a2o=%d blend-color=%.2f,%.2f,%.2f,%.2f",
                          i, pipeline.vertex_name.c_str(),
                          pipeline.fragment_name.empty() ? "none" : pipeline.fragment_name.c_str(),
                          int(reads_own_attachments), int(state.blend.alpha_to_coverage),
                          int(state.blend.alpha_to_one),
                          draw.state.blend_color[0], draw.state.blend_color[1],
                          draw.state.blend_color[2], draw.state.blend_color[3]);
            trace->emit(head);
            for (unsigned j = 0; j < state.color_attachment_count; ++j)
                trace->emit(blend_line(i, j, state.blend.attachments[j]));
            if (reads_own_attachments)
                trace->emit(uploads.fbf_desc_line(i));
        }
        if (reads_records) {
            append_packet(stream.words, CP_WAIT_FOR_ME, {});
            append_packet(stream.words, CP_INDIRECT_BUFFER, {0, 0, 0});
            recorded_call = stream.words.size() - 3;
            append_packet(stream.words, CP_WAIT_MEM_WRITES, {});
            append_packet(stream.words, CP_EVENT_WRITE7, {CACHE_INVALIDATE7});
            append_packet(stream.words, CP_WAIT_FOR_IDLE, {});
            // The commands' packets are fetched ahead of the ME, which writes them.
            append_packet(stream.words, CP_WAIT_FOR_ME, {});
        } else if (!own_parameters.empty()) {
            append_packet(stream.words, CP_WAIT_FOR_ME, {});
            stream.words.append(own_parameters.words());
            append_packet(stream.words, CP_WAIT_MEM_WRITES, {});
            append_packet(stream.words, CP_EVENT_WRITE7, {CACHE_INVALIDATE7});
            append_packet(stream.words, CP_WAIT_FOR_IDLE, {});
        }
        const int32_t draw_visibility_slot =
            (!binning && visibility && visibility->scratch) ? visibility->slot_for(draw) : -1;
        if (draw_visibility_slot != open_visibility_slot) {
            if (open_visibility_slot >= 0)
                end_visibility(open_visibility_slot);
            if (draw_visibility_slot >= 0)
                begin_visibility(draw_visibility_slot);
            open_visibility_slot = draw_visibility_slot;
        }
        std::string pm4_scope;
        if (trace_pm4) {
            pm4_scope = trace_draw_scope(chunk, commands, i, binning);
            stream.trace_pm4(programs, pm4_scope);
        }
        // What is read or shaded for one pixel or sample is not another pixel's.
        if (rated && coarse != !(scans[i].input_attachments || state.shader.per_sample_shading)) {
            coarse = !coarse;
            emit_shading_rate(stream.words, coarse);
        }
        stream.emit_pipeline(pipeline, binning ? gfx::Pass::Binning : gfx::Pass::Rendering,
                             vertex, fragment, patch ? &*patch : nullptr);
        stream.direct_components += 2;
        try {
            stream.emit_rop(pipeline, state);
            if (draw.state.other_viewports && pipeline.shaders->writes_viewport())
                stream.emit_viewports(state, *draw.state.other_viewports);
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument(with_pipeline_names(pipeline, e.what()));
        }
        if (lrz_patches) {
            // BV's ROP state bypasses the real attachments. LRZ still needs
            // the draw's original depth direction and write bit.
            const auto& depth = draw.state.depth_stencil;
            const auto control = lrz::draw_control(uint8_t(depth.depth_compare_function),
                                                    depth.depth_write_enabled, i < commands.lrz_write_draws);
            if (previous_lrz != control) {
                const auto start = stream.words.size();
                append_registers(stream.words, GRAS_LRZ_CNTL(A8XX).reg, std::array{control});
                append_registers(stream.words, GRAS_LRZ_CNTL2(A8XX).reg, std::array{3u});
                append_registers(stream.words, REG_A6XX_RB_LRZ_CNTL, std::array{1u});
                lrz::skip_when_disabled(*lrz_patches, start, stream.words.size());
                previous_lrz = control;
            }
        }
        stream.emit_fetch(fetch_layout, fetch_kept, fetch.packets);
        if (draw.recorded) {
            const auto& layout = fetch.fixed->layout;
            const RecordedPackets packets(*draw.recorded, layout, fetch.strides, draw.provoking_vertex_last);
            const auto memory = upload_arena.copy(std::as_bytes(packets.words()), 16, read | write);
            packets.copy_operands(recorded_copies, memory.iova, range(draw.indirect_args).iova);
            stream.call_recorded(memory.iova, packets.packets(), draw.recorded->own_buffers ? layout.buffers : 0u);
        }
        if (ablate & PIANO_BRSP_ABLATE_E)
            append_packet(stream.words, CP_WAIT_FOR_IDLE, {});
        if (trace_pm4) {
            stream.trace_pm4(nullptr, {});
            chunk.trace_matched = true;
            programs->emit("draw-range pass=" + std::to_string(chunk.trace_pass) +
                           " draw=" + std::to_string(i) +
                           " begin_word=" + std::to_string(trace_begin_word) +
                           " end_word=" + std::to_string(stream.words.size()) +
                           " chunk=" + std::to_string(commands.chunks.size()) +
                           " child=" + (binning ? "binning" : "render"));
        }
        if (draw_words)
            draw_words->push_back({uint32_t(trace_begin_word), uint32_t(stream.words.size()), reads_own_attachments,
                                   !parameters.empty()});
        if (trace && !chunk.descriptor_trace.empty() && chunk.descriptor_trace.back().draw == i)
            stream.trace_descriptor_registers(*trace, chunk, i);
        const size_t words = stream.words.size();
        if (words <= ib_limit - tail_words)
            fitting_draws = i + 1;
        else if (words > ib_limit)
            throw ChunkTooLarge{fitting_draws};
    } catch (const std::invalid_argument& e) {
        throw DrawRefused{&scans[i], e.what()};
    } catch (const std::out_of_range& e) {
        throw DrawRefused{&scans[i], e.what()};
    }
    end_recorded();
    if (open_visibility_slot >= 0) {
        end_visibility(open_visibility_slot);
        open_visibility_slot = -1;
    }
    if (!binning) {
        // Two reasons to discharge here, and they take different shapes. A draw that
        // reads its own attachments leaves GRAS_SC_CNTL in a flush mode that the reset
        // below restores and leaves the read path unflushed; that tail stays the bare wait it
        // always was. A writer that nothing inside this IB consumed leaves its
        // state pending across the ICB host-replay boundary: the next replay of
        // this IB (or the next chunk) starts from whatever this one left, so the
        // clean belongs at the tail rather than at a draw that never reads it.
        const bool tail_fetch = ordered;
        const bool tail_writes = pending != PendingWrites::Clean;
        const bool tail_barrier = trailing_barrier_scope != 0;
        if (tail_barrier || tail_fetch || tail_writes) {
            const auto tail_kind = tail_barrier
                ? SyncKind::MemoryBarrier
                : (tail_writes
                    ? (tail_fetch ? SyncKind::GeneralClean : SyncKind::GeneralCleanNoWait)
                    : SyncKind::WaitOnly);
            stream.sync(tail_kind);
            stream.order_attachments(false);
        }
        g_fbf_sync_counters.render_chunks.fetch_add(1, std::memory_order_relaxed);
        if (chunk_fbf_draws) {
            g_fbf_sync_counters.fbf_chunks.fetch_add(1, std::memory_order_relaxed);
            g_fbf_sync_counters.fbf_draws.fetch_add(chunk_fbf_draws, std::memory_order_relaxed);
            g_fbf_sync_counters.sysmem_flushes.fetch_add(chunk_sysmem_flushes, std::memory_order_relaxed);
            g_fbf_sync_counters.clear_invalidates.fetch_add(chunk_clear_invalidates, std::memory_order_relaxed);
            g_fbf_sync_counters.gmem_invalidates.fetch_add(chunk_gmem_invalidates, std::memory_order_relaxed);
            g_fbf_sync_counters.general_discharges.fetch_add(chunk_general_discharges, std::memory_order_relaxed);
            g_fbf_sync_counters.elided.fetch_add(chunk_elided, std::memory_order_relaxed);
            maybe_log_fbf_sync_oslog();
            if (trace) {
                char line[256];
                std::snprintf(line, sizeof(line),
                              "fbf-sync pass=%llu mode=%s fbf_draws=%u full_wait_sets=0 "
                              "sysmem_flushes=%u clear_invalidates=%u gmem_invalidates=%u "
                              "general_discharges=%u elided=%u",
                              (unsigned long long)chunk.trace_pass, gmem ? "gmem" : "sysmem",
                              chunk_fbf_draws, chunk_sysmem_flushes, chunk_clear_invalidates,
                              chunk_gmem_invalidates, chunk_general_discharges, chunk_elided);
                trace->emit(line);
            }
        }
    }
    if (rated) {
        emit_shading_rate(stream.words, false);
        emit_rate_image(stream.words, {});
    }
    if (stream.words.size() > ib_limit)
        throw ChunkTooLarge{fitting_draws};
    typed_draws.fetch_add(draws.size(), std::memory_order_relaxed);
    direct_state_components.fetch_add(stream.direct_components, std::memory_order_relaxed);
    pipeline_static_emits.fetch_add(stream.static_emits, std::memory_order_relaxed);
    rop_state_emits.fetch_add(stream.rop_emits, std::memory_order_relaxed);
}

void bind_lrz_patches(Chunk& chunk, uint32_t* words, std::span<const lrz::Patch> patches)
{
    for (const auto& [word, disabled] : patches)
        chunk.lrz->patches.emplace_back(words + word, disabled);
}

tiler::GpuRange allocation_range(const std::shared_ptr<Allocation>& bo)
{
    return bo ? tiler::GpuRange{bo->address, bo->length} : tiler::GpuRange{};
}

// A multisample pass and a memoryless depth are tile work. A memoryless colour alone does not choose the
// mode: Core Animation's composite pass keeps its backdrop copies in one, and replaying that pass per tile
// costs more GPU time than rendering it in memory (Step 82), where the colour gets scratch backing.
bool needs_gmem(const RenderPass& pass)
{
    if (pass.samples > 1)
        return true;
    for (const auto* attachment : {&pass.depth, &pass.stencil})
        if (*attachment && !(*attachment)->backing.storage.buffer)
            return true;
    return false;
}

// Gives `pass` the memoryless colours that hold the words of an imageblock cell of `bytes` bytes (gfx_imageblock_format),
// for a draw whose fragment function has [[imageblock_data]]. They are zero as the pass begins, as Apple's GPU has them
// (Metal leaves them undefined), and end with it. A split pass keeps the ones it has.
void attach_imageblock(RenderPass& pass, uint32_t bytes)
{
    for (unsigned i = 0; i < pass.colors.size(); ++i) {
        const auto format = gfx_imageblock_format(bytes, i);
        const auto slot = unsigned(pass.colors.size()) - 1 - i;
        if (!format)
            return;
        if (pass.colors[slot])
            continue; // rop_state() refuses the draw if this is not its format
        pass.colors[slot] = Attachment{.format = rop::from_metal(format), .load = tiler::LoadAction::Clear};
        pass.imageblock_colors |= uint8_t(1u << slot);
    }
}

// A memoryless colour holds nothing before or after its pass. Where no draw writes or reads it, the pass is
// the same pass without it: no tile memory, no scratch backing, no say in the mode. (Core Animation attaches
// two of them to every pass, for the few draws that need them.) Behavior reference:
// sqlsec/Snapdragon-Hackintosh PR #135 (MIT), adapted to Direct's unbacked GMEM/scratch plan.
bool drop_unused_memoryless(const Commands& commands, RenderPass& pass, std::span<const Draw> draws)
{
    uint32_t unused = 0;
    for (unsigned i = 0; i < pass.colors.size(); ++i)
        if (pass.colors[i] && !pass.colors[i]->backing.storage.buffer &&
            !tiler::pass_detail::resolves(pass.colors[i]->store))
            unused |= 1u << i;
    if (!unused)
        return false;
    for (const auto& draw : draws) {
        const auto& pipeline = commands.pipeline(draw.pipeline);
        unused &= ~(pipeline.shaders->input_attachment_mask() |
                    (pipeline.shaders->has_fragment() ? pipeline.shaders->program(gfx::Program::Fragment).mrt_mask : 0u));
        for (unsigned i = 0; i < pass.colors.size(); ++i)
            if ((unused & (1u << i)) && rop::to_metal(pass.colors[i]->format) != pipeline.formats.color_formats[i])
                unused &= ~(1u << i); // rop_state refuses the draw
    }
    const auto attachments = surfaces(pass);
    if (!unused || size_t(std::popcount(unused)) == size_t(std::ranges::count_if(attachments, [](auto* a) { return a != nullptr; })))
        return false; // a pass keeps an attachment
    for (unsigned i = 0; i < pass.colors.size(); ++i)
        if (unused & (1u << i))
            pass.colors[i].reset();
    pass.unused_colors = uint8_t(unused);
    return true;
}

bool optional_gmem_pays(const RenderPass& pass, const tiler::Pass& native, const tiler::Plan& plan,
                        std::span<const Draw> draws, std::span<const DrawScan> scans, bool blend_workload,
                        std::optional<uint64_t> samples_per_draw = {})
{
    const auto area = tiler::pass_detail::area(native);
    const uint64_t area_pixels = uint64_t(area.width) * area.height;
    const uint32_t right = area.x + area.width, bottom = area.y + area.height;
    AlignedRect bounds{right, bottom, area.x, area.y};
    uint64_t draw_pixels = 0, color_bits = 0;
    for (size_t i = 0; i < draws.size(); ++i) {
        const auto rect = draw_color_rect(pass, draws[i]);
        const AlignedRect clipped{std::max(rect.x0, area.x), std::max(rect.y0, area.y),
                                  std::min(rect.x1, right), std::min(rect.y1, bottom)};
        if (clipped.empty())
            continue;
        const uint64_t pixels = uint64_t(clipped.x1 - clipped.x0) * (clipped.y1 - clipped.y0);
        draw_pixels += pixels;
        color_bits += pixels * scans[i].color_bits_per_sample;
        bounds = {std::min(bounds.x0, clipped.x0), std::min(bounds.y0, clipped.y0),
                  std::max(bounds.x1, clipped.x1), std::max(bounds.y1, clipped.y1)};
    }
    if (bounds.empty())
        return false;
    const auto tile_coverage = [&](AlignedRect rect) {
        const auto width = plan.tile_width;
        const auto height = plan.tile_height;
        return AlignedRect{std::max(area.x, rect.x0 / width * width),
                           std::max(area.y, rect.y0 / height * height),
                           std::min(right, (rect.x1 + width - 1) / width * width),
                           std::min(bottom, (rect.y1 + height - 1) / height * height)};
    };
    const auto touched = tile_coverage(bounds);
    const uint64_t touched_pixels = uint64_t(touched.x1 - touched.x0) * (touched.y1 - touched.y0);
    const uint64_t tiles = uint64_t((right - 1) / plan.tile_width - area.x / plan.tile_width + 1) *
                           ((bottom - 1) / plan.tile_height - area.y / plan.tile_height + 1);
    // Price setup and tile replay in equivalent traffic bytes. Binning also
    // has a second shader stream and a fence/overflow check. Draw coverage is
    // a viewport/scissor estimate and the terms deliberately favor SYSMEM on ties.
    uint64_t gmem = (64u << 10) + tiles * 4096 + (plan.hw_binning ? 128u << 10 : 0);
    uint64_t sysmem = 0;
    for (const auto* att : surfaces(pass)) {
        if (!att)
            continue;
        const uint64_t cpp = tiler::pass_detail::format_info(native_format(att->format)).cpp * uint64_t(pass.layers);
        const bool load = att->load == tiler::LoadAction::Load;
        const bool store = tiler::pass_detail::stores(att->store);
        const bool clear = att->load == tiler::LoadAction::Clear;
        const bool predicates = plan.hw_binning && load && store &&
            att->format != rop::PixelFormat::Depth24Unorm_Stencil8 &&
            att->format != rop::PixelFormat::Depth32Float_Stencil8;
        gmem += cpp * (unsigned(load) + unsigned(store)) * (predicates ? touched_pixels : area_pixels);
        sysmem += cpp * ((blend_workload ? 0 : draw_pixels) + (clear ? area_pixels : 0));
    }
    if (blend_workload) {
        // tu_autotune's bandwidth comparison charges SYSMEM for the estimated
        // color writes and blend reads and GMEM for one tenth of that traffic.
        // Reuse the coverage estimate above in place of the GPU sample history.
        const auto draw_bytes = color_bits * pass.layers / 8;
        if (!samples_per_draw)
            return 11 * gmem < 10 * sysmem + 9 * draw_bytes;
        // What the draws covered, counted. Blending is this pass's only reason for tiles, and the comparison
        // leaves out that every tile replays the draws' state, so tiles have to win by half.
        uint64_t bits_per_sample = 0;
        for (const auto& scan : scans)
            bits_per_sample += scan.color_bits_per_sample;
        const auto counted_bytes = std::min(draw_bytes, *samples_per_draw * bits_per_sample / 8);
        return 22 * gmem < 10 * sysmem + 9 * counted_bytes;
    }
    return gmem < sysmem;
}

// What makes two passes the same to PassCoverage: not the memory they render to, which a swap chain rotates.
uint64_t coverage_shape(const RenderPass& pass, const tiler::Pass& native, size_t draws)
{
    uint64_t hash = 0xcbf29ce484222325;
    const auto add = [&](uint64_t value) { hash = (hash ^ value) * 0x100000001b3; };
    const auto area = tiler::pass_detail::area(native);
    for (const uint64_t value : {uint64_t(pass.width), uint64_t(pass.height), uint64_t(pass.layers), uint64_t(area.x),
                                 uint64_t(area.y), uint64_t(area.width), uint64_t(area.height),
                                 uint64_t(std::bit_width(draws))})
        add(value);
    for (const auto& color : pass.colors) {
        add(color ? 1 + uint64_t(color->format) : 0);
        if (color)
            add(uint64_t(color->load) << 8 | uint64_t(color->store));
    }
    return hash;
}

// A pass of blended or attachment-reading layers alone may be better off in tiles, as Turnip's autotuner finds.
// Core Animation's composites keep their backdrops in memoryless ones, which stay out of this candidate set.
bool counts_coverage(const RenderPass& pass, const tiler::Pass& native)
{
    return !native.non_framebuffer_barrier && !native.texture_feedback &&
        !native.tessellation && std::ranges::all_of(pass.colors, [](const auto& color) {
            return !color || color->backing.storage.buffer;
        });
}

// How many vertices a draw runs and how many primitives that can be, each times its instances. An indirect draw has them in
// memory the GPU may still write: what is there now sizes buffers and chooses the mode, no more.
struct Geometry {
    uint64_t primitives = 0, instances = 0, vertices = 0;
};
Geometry geometry(const Draw& draw)
{
    uint32_t count = draw.command.vertex_count, instances = draw.command.instance_count;
    auto primitive = draw.command.primitive;
    if (draw.command.indirect) {
        const auto bytes = draw.indirect_args.buffer.contents();
        const auto read = [&](uint64_t at, auto& value) {
            at += draw.indirect_args.offset;
            if (at > bytes.size() || sizeof(value) > bytes.size() - at)
                return false;
            std::memcpy(&value, bytes.data() + at, sizeof(value));
            return true;
        };
        std::array<uint32_t, 2> counts{}; // Metal's arguments, indexed or not, start with the count and the instances.
        if (draw.recorded) {
            // One of the two kinds is empty. The topology may be a strip's.
            std::array<RecordOperands::Counts, 2> kinds{};
            if (read(record_operands + offsetof(RecordOperands, plain), kinds)) {
                const auto& kind = kinds[kinds[1].count && kinds[1].instances];
                counts = {kind.count, kind.instances};
            }
            primitive = vfd::PrimitiveType::TriangleStrip;
        } else {
            read(draw.command.args_offset, counts);
        }
        count = counts[0];
        instances = counts[1];
    }
    const uint64_t primitives = primitive == vfd::PrimitiveType::Triangle ? count / 3 :
                                primitive == vfd::PrimitiveType::Line ? count / 2 : count;
    return {primitives, instances, uint64_t(count) * instances};
}

tiler::VscDemand vsc_demand(const tiler::Plan& plan, std::span<const Draw> draws)
{
    tiler::VscDemand demand(plan.pipe_w * plan.pipe_h);
    for (const auto& draw : draws) {
        const auto size = geometry(draw);
        demand.draw(size.primitives, size.instances);
    }
    return demand;
}

// Whether tiles would run a large scene's vertices once each: without binning they do, and with it they do when the
// streams cannot hold what the draws write. The A830 took 2.4 ns a vertex in such a pass of Maps, so the limit is 10 ms.
bool replays_geometry(const tiler::Plan& plan, std::span<const Draw> draws)
{
    constexpr uint64_t most_vertices = 4u << 20;
    const uint64_t again = uint64_t(plan.tiles_x) * plan.tiles_y - 1;
    if (!again)
        return false;
    if (plan.hw_binning)
        return !vsc_demand(plan, draws).fits();
    uint64_t vertices = 0;
    for (const auto& draw : draws)
        if (__builtin_add_overflow(vertices, geometry(draw).vertices, &vertices))
            return true;
    return vertices > most_vertices / again;
}

Mode select_mode(Device& device, Commands& commands, const RenderPass& pass, tiler::Pass& native,
                 std::span<const Draw> draws, std::span<const DrawScan> scans, uint32_t ablate, bool may_count)
{
    auto requested = pass.mode;
    if (const auto override_mode = environment_mode(); override_mode != Mode::Automatic)
        requested = override_mode;
    native.draw_count = uint32_t(scans.size());
    const bool mandatory_gmem = needs_gmem(pass);
    if ((ablate & PIANO_BRSP_ABLATE_G) && !mandatory_gmem)
        requested = Mode::Sysmem;
    const bool feedback = std::ranges::any_of(scans, &DrawScan::feedback);
    const bool vertex_writes = std::ranges::any_of(scans, &DrawScan::vertex_writes);
    const bool shader_writes = std::ranges::any_of(scans, &DrawScan::shader_writes);
    bool explicit_barrier = false;
    bool buffer_barrier = false;
    for (size_t i = 0; i < scans.size(); ++i) {
        if (scans[i].barrier_before_scope != 0) {
            if (i > 0)
                explicit_barrier = true;
            if ((scans[i].barrier_before_scope & PIANO_RENDER_BARRIER_BUFFERS) != 0)
                buffer_barrier = true;
        }
    }
    const bool explicit_gmem = mandatory_gmem || requested == Mode::Gmem;
    native.texture_feedback = feedback;
    native.tessellation = std::ranges::any_of(draws, [](const Draw& draw) { return bool(draw.patch); });
    native.reads_own_attachments = std::ranges::any_of(scans, &DrawScan::input_attachments);
    native.non_framebuffer_barrier = (shader_writes && scans.size() > 1) || (explicit_barrier && !explicit_gmem);
    if (vertex_writes || buffer_barrier || scans.empty())
        native.binning = tiler::Binning::Disabled;

    const bool depth_workload = pass.depth &&
        (native.draw_count > 1 || (uint64_t(pass.width) * pass.height >= 512 * 512 && native.draw_count));
    const bool compressed_depth = pass.depth && pass.depth->backing.flags;
    const bool blend_workload = std::ranges::any_of(scans, &DrawScan::blends_color);
    // Blending alone does not make a pass a GMEM candidate. Step 82 did that;
    // WindowServer's full-target blend passes then ran per-tile draw replay that
    // the bandwidth model does not price. On the tablet (same boot, same 734 MHz)
    // forcing those passes back to SYSMEM cut GPU busy time per composited
    // frame by about 42 % (the compositor went from 120 to 60 fps with Step 82).
    // Blending still selects the cost model for passes that qualify otherwise.
    // Blending alone qualifies only by what the GPU counted the same pass's draws to cover (PassCoverage).
    // A requested SYSMEM pass stays in memory, multisampled or memoryless too:
    // memoryless attachments get scratch backing, resolves run on the 2D engine.
    const bool layers_only = may_count && requested == Mode::Automatic && !mandatory_gmem && blend_workload &&
        counts_coverage(pass, native);
    // Such a pass takes tiles only where its layers cover it, so every tile draws nearly all of them and there is little for
    // binning to skip. Binning would cost it the kernel job it shares with the passes around it (Chunk::batchable): the frame
    // is cut in three jobs, and the GPU idles between them.
    if (layers_only)
        native.binning = tiler::Binning::Disabled;
    const bool try_gmem = requested == Mode::Gmem || (mandatory_gmem && requested != Mode::Sysmem) ||
        (requested == Mode::Automatic && !compressed_depth && !pass.latency_sensitive &&
         (pass.prefer_gmem || depth_workload || layers_only));
    native.force_sysmem = !try_gmem;
    const auto plan = tiler::plan(native);
    if (!plan)
        throw std::invalid_argument("invalid direct render pass");
    static constexpr const char* fallback_names[] = {"none", "empty", "requested", "feedback", "barrier",
        "tessellation", "capacity", "visibility", "transfer", "bandwidth"};
    if (!plan->use_sysmem)
        commands.mode_reason = "gmem";
    else if (try_gmem)
        commands.mode_reason = unsigned(plan->fallback) < std::size(fallback_names) ?
            fallback_names[unsigned(plan->fallback)] : "fallback";
    else
        commands.mode_reason = requested == Mode::Sysmem ? "requested" : compressed_depth ? "compressed-depth" :
            pass.latency_sensitive ? "latency" : "no-workload";
    // A multisample pass or one with a memoryless depth prefers GMEM. When the tiler cannot
    // represent it (no aligned tile of its planes fits, binning it requires
    // beyond the VSC bins, feedback), SYSMEM renders it as Turnip does:
    // memoryless attachments get scratch backing (spill_surfaces) and the
    // 2D engine resolves after the draws (sysmem::build).
    // Patches always render there, whatever the pass asked for (Turnip's use_sysmem_rendering).
    if (plan->use_sysmem && plan->fallback != tiler::Fallback::Empty &&
        plan->fallback != tiler::Fallback::Tessellation && requested == Mode::Gmem)
        throw std::invalid_argument("GMEM cannot represent this pass (tiler reason " +
                                    std::to_string(unsigned(plan->fallback)) + ")");
    if (!plan->use_sysmem && !explicit_gmem && !pass.prefer_gmem &&
        (blend_workload || !native.reads_own_attachments) &&
        !optional_gmem_pays(pass, native, *plan, draws, scans, blend_workload)) {
        native.force_sysmem = true;
        commands.mode_reason = "cost";
        optional_gmem_cost_bypasses.fetch_add(1, std::memory_order_relaxed);
        return Mode::Sysmem;
    }
    if (!plan->use_sysmem && vertex_writes && plan->tiles_x * plan->tiles_y > 1) {
        if (mandatory_gmem || requested == Mode::Gmem)
            throw std::invalid_argument("GMEM would replay vertex shader writes on multiple tiles");
        native.force_sysmem = true;
        commands.mode_reason = "vertex-writes";
        return Mode::Sysmem;
    }
    if (!plan->use_sysmem && requested != Mode::Gmem && replays_geometry(*plan, draws)) {
        native.force_sysmem = true;
        commands.mode_reason = "vertices";
        return Mode::Sysmem;
    }
    if (!plan->use_sysmem && layers_only) {
        const auto coverage = device.coverage.ask(coverage_shape(pass, native, draws.size()), uint32_t(draws.size()),
                                                  device.coverage_buffer());
        commands.count_coverage = coverage.count;
        if (!coverage.samples_per_draw ||
            !optional_gmem_pays(pass, native, *plan, draws, scans, true, coverage.samples_per_draw)) {
            native.force_sysmem = true;
            commands.mode_reason = coverage.count ? "counting" : coverage.samples_per_draw ? "coverage" : "uncounted";
            return Mode::Sysmem;
        }
    }
    commands.automatic_blend_gmem = !plan->use_sysmem && !explicit_gmem && !pass.prefer_gmem && blend_workload;
    return plan->use_sysmem ? Mode::Sysmem : Mode::Gmem;
}

void emit_pass_state(a830::detail::WordStream& words, const RenderPass& pass, Mode mode,
                     bool has_visibility = false)
{
    // These registers survive the window/scissor and attachment programming
    // in both pass builders. A subsequent pass always starts a new image.
    append_packet(words, CP_SET_DRAW_STATE, {CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS, 0, 0});
    uint32_t srgb_mask = 0;
    for (unsigned i = 0; i < pass.colors.size(); ++i)
        if (pass.colors[i] && srgb(pass.colors[i]->format))
            srgb_mask |= 1u << i;
    append_registers(words, REG_A6XX_RB_SRGB_CNTL, std::array{srgb_mask});
    append_registers(words, REG_A6XX_SP_SRGB_CNTL, std::array{srgb_mask});
    if (mode == Mode::Gmem)
        append_registers(words, GRAS_CL_ARRAY_SIZE(A8XX).reg, std::array{pass.layers - 1});
    if (has_visibility)
        append_registers(words, REG_A6XX_RB_SAMPLE_COUNTER_CNTL, std::array{0u});
    append_registers(words, REG_A6XX_RB_DITHER_CNTL, std::array{0u});
    append_registers(words, SP_DITHER_CNTL(A8XX).reg, std::array{0u});
}

std::string format_draw_pipelines(const Commands& commands, std::span<const Draw> draws,
                                  size_t max_bytes = 256)
{
    if (draws.empty())
        return "none";
    std::string out;
    auto sanitize = [](std::string_view s) {
        std::string clean(s);
        for (char& c : clean)
            if (static_cast<unsigned char>(c) <= ' ' || c == ',')
                c = '_';
        return clean;
    };
    std::string current;
    size_t run = 0;
    size_t emitted_draws = 0;
    bool truncated = false;
    auto flush_run = [&]() {
        if (run == 0 || truncated)
            return;
        std::string token = current;
        if (run > 1)
            token += "(x" + std::to_string(run) + ")";
        const size_t sep = out.empty() ? 0 : 1;
        if (!out.empty() && out.size() + sep + token.size() > max_bytes) {
            truncated = true;
            return;
        }
        if (sep)
            out += ',';
        out += token;
        emitted_draws += run;
    };
    for (const auto& draw : draws) {
        const auto& pipe = commands.pipeline(draw.pipeline);
        std::string name = sanitize(pipe.vertex_name) + "/" +
                           (pipe.fragment_name.empty() ? std::string("none") : sanitize(pipe.fragment_name));
        if (run > 0 && name == current) {
            ++run;
        } else {
            flush_run();
            if (truncated)
                break;
            current = std::move(name);
            run = 1;
        }
    }
    flush_run();
    if (truncated) {
        const size_t remaining = draws.size() - emitted_draws;
        out += ",+" + std::to_string(remaining) + "more";
    }
    return out.empty() ? std::string("none") : out;
}

// The pipeline a draw runs (the texture-class variant lower_draws binds, else the draw's own).
const Pipeline& drawn_pipeline(const Commands& commands, const Draw& draw, const DrawScan& scan)
{
    return scan.variant ? *scan.variant : commands.pipeline(draw.pipeline);
}

// The profile's fragment list of a pass: distinct names in draw order, sanitized for the line; firsts gets the
// first draw of each name.
std::string profile_fragments(const Commands& commands, std::span<const Draw> draws, std::span<const DrawScan> scans,
                              std::vector<size_t>* firsts = nullptr)
{
    std::string out;
    std::set<std::string> seen;
    for (size_t i = 0; i < draws.size(); ++i) {
        std::string name = drawn_pipeline(commands, draws[i], scans[i]).fragment_name;
        if (name.empty())
            name = "none";
        for (char& c : name)
            if (static_cast<unsigned char>(c) <= ' ' || c == ',' || c == '=')
                c = '_';
        if (!seen.insert(name).second)
            continue;
        if (out.size() + name.size() + 1 > 240) {
            out += out.empty() ? "+more" : ",+more";
            break;
        }
        out += (out.empty() ? "" : ",") + name;
        if (firsts)
            firsts->push_back(i);
    }
    return out;
}

// A fragment variant's fsv id; its fsv line once per capture.
uint64_t profile_variant(perf::Profiler& profiler, const Pipeline& pipe)
{
    if (!pipe.shaders->has_fragment())
        return 0;
    const auto stats = pipe.shaders->variant_stats(gfx::Program::Fragment);
    if (!profiler.variant_known(stats.id)) {
        const auto& program = pipe.shaders->program(gfx::Program::Fragment);
        perf::VariantStats v{.name = pipe.fragment_name, .instrs = stats.instrs, .nops = stats.nops,
                             .preamble = stats.preamble, .mov = stats.mov, .cov = stats.cov, .loops = stats.loops,
                             .ss = stats.ss, .sy = stats.sy, .sstall = stats.sstall, .systall = stats.systall};
        std::copy(std::begin(stats.cat), std::end(stats.cat), v.cat);
        v.full_regs = program.full_registers;
        v.half_regs = program.half_registers;
        v.max_waves = stats.max_waves;
        v.wave = program.wave_size;
        v.constlen = stats.constlen;
        v.branchstack = program.branchstack;
        v.private_bytes = program.private_bytes;
        v.discard = program.discard;
        for (char& c : v.name)
            if (static_cast<unsigned char>(c) <= ' ')
                c = '_';
        profiler.variant(stats.id, v);
    }
    return stats.id;
}

// A detailed pass (trigger draws=NAME): the facts of each draw from the words lower_draws emitted for it.
std::vector<perf::DrawFacts> profile_draw_facts(perf::Profiler& profiler, const Commands& commands,
                                                const RenderPass& pass, std::span<const Draw> draws,
                                                std::span<const DrawScan> scans,
                                                std::span<const perf::DrawWords> words,
                                                std::span<const uint32_t> rendering)
{
    std::vector<perf::DrawFacts> out;
    out.reserve(words.size());
    for (size_t i = 0; i < words.size() && i < draws.size(); ++i) {
        const auto& draw = draws[i];
        const auto& pipe = drawn_pipeline(commands, draw, scans[i]);
        perf::DrawFacts d;
        d.fsv = profile_variant(profiler, pipe);
        d.vertices = draw.command.vertex_count;
        d.instances = draw.command.instance_count;
        d.primitive = uint8_t(draw.command.primitive);
        d.index_type = uint8_t(draw.command.index_type);
        d.indirect = draw.command.indirect;
        d.blend = std::ranges::any_of(pipe.blend.attachments, [](const auto& a) { return a.blending_enabled; });
        d.fbf = words[i].fbf;
        d.params = words[i].params;
        d.depth_test = draw.state.depth_stencil.depth_compare_function != rop::CompareFunction::Always;
        d.depth_write = draw.state.depth_stencil.depth_write_enabled;
        d.samples = pass.samples;
        d.words = words[i].end - words[i].begin;
        d.syncs = perf::count_syncs(rendering.subspan(words[i].begin, d.words));
        out.push_back(d);
    }
    return out;
}

// The words behind finish_chunk's end stamp of a primary.
constexpr size_t end_sample_words = a830::detail::timing::endpoint_words - a830::detail::timing::start_sample_words;

// The synchronization a batched SYSMEM chunk can skip (Chunk::BatchSync), by word offset in its primary.
struct SyncSections {
    size_t head_begin = 0, head_end = 0, tail_begin = 0, tail_end = 0;
};

// While a GPU profile capture runs (DirectPerfProfile.hpp), brackets the pass's draw IB calls with counter
// samples. A refusal leaves the chunk exactly as built and is counted in the capture's summary.
void profile_chunk(Device& device, const Commands& commands, Chunk& chunk, CommandInfo& info, const RenderPass& pass,
                   std::span<const Draw> draws, std::span<const DrawScan> scans, uint64_t render_ib,
                   uint64_t binning_ib, uint32_t first_tile, std::vector<perf::DrawFacts> draw_facts,
                   std::shared_ptr<Allocation> draw_samples, PrimaryWords& primary, SyncSections* sync,
                   std::vector<lrz::Patch>& pass_patches)
{
    auto& profiler = perf::Profiler::shared();
    if (!render_ib || !profiler.active(device.memory->transport))
        return;
    if (chunk.accesses.size() + 1 > device.memory->pin_limit) {
        profiler.skipped(perf::Refusal::too_large);
        return;
    }
    auto bo = device.allocate_transient(chunk, perf::sample_bytes);
    std::vector<uint32_t> words;
    perf::Wraps wraps;
    perf::Insertions insertions;
    const auto refusal = perf::instrument(primary.words.words(), render_ib, binning_ib, bo->address, profiler.registers(),
                                          ib_limit - end_sample_words, words, wraps, &insertions);
    if (refusal != perf::Refusal::none) {
        profiler.skipped(refusal);
        return;
    }
    merge_chunk_access(chunk, {bo, read | write});
    // Every offset recorded while the builders emitted this primary names the original stream. Move each one over
    // all successful insertions before the pointers are bound.
    primary.start += insertions.shift(primary.start);
    if (primary.stage_split)
        *primary.stage_split += insertions.shift(*primary.stage_split);
    for (auto& patch : pass_patches)
        patch.word += insertions.shift(patch.word);
    if (sync) {
        // A section a batched SYSMEM chunk skips must never cut a bracket.
        sync->head_begin += insertions.shift(sync->head_begin);
        sync->head_end += insertions.shift(sync->head_end, true);
        sync->tail_begin += insertions.shift(sync->tail_begin);
        sync->tail_end += insertions.shift(sync->tail_end, true);
    }
    auto sample = std::make_unique<perf::Sample>();
    sample->cpu = bo->cpu;
    sample->keep = std::move(bo);
    if (draw_samples) {
        sample->draw_cpu = draw_samples->cpu;
        sample->draw_bytes = perf::draw_sample_bytes(draw_facts.size());
        sample->draw_keep = std::move(draw_samples);
    }
    sample->wraps = wraps;
    auto& meta = sample->info;
    meta.width = pass.width;
    meta.height = pass.height;
    meta.draws = uint32_t(draws.size());
    meta.mode = info.mode == Mode::Gmem ? "gmem" : "sysmem";
    meta.tiles = info.mode == Mode::Gmem ? info.tiles.tiles_x * info.tiles.tiles_y : 0;
    meta.first_tile = first_tile;
    meta.draw_facts = std::move(draw_facts);
    auto rest = std::span<const uint32_t>(words);
    a830::detail::Packet packet{};
    while (!rest.empty() && a830::detail::read_packet(rest, packet))
        meta.ibs += !packet.register_write && packet.id == CP_INDIRECT_BUFFER;
    std::vector<size_t> firsts;
    meta.fragments = profile_fragments(commands, draws, scans, &firsts);
    for (const size_t i : firsts) {
        char id[16];
        std::snprintf(id, sizeof(id), "%012llx",
                      (unsigned long long)profile_variant(profiler, drawn_pipeline(commands, draws[i], scans[i])));
        meta.variants += (meta.variants.empty() ? "" : ",") + std::string(id);
    }
    profiler.claim(*sample);
    chunk.perf = std::move(sample);
    primary.words.truncate(0);
    primary.words.append(words);
}

// The pins append_edge_stores adds to a pass's last chunk: each stored surface and the copies' IB BO
// (the staging BO is already the pass's attachment). Every chunk of the pass leaves room for them.
uint32_t edge_store_pins(const Commands& commands)
{
    return commands.edge_stores.empty() ? 0u : uint32_t(commands.edge_stores.size() + 1);
}

// With next_tile, an unbinned GMEM chunk covers tiles from first_tile until its
// IB is full and reports where the next chunk starts (zero after the last tile).
bool build_chunk(Device& device, EncodeScratch& scratch, Commands& commands, const RenderPass& pass, tiler::Pass native,
                 Mode mode, std::span<const Draw> draws, std::span<const DrawScan> scans,
                 uint32_t ablate, const VisibilityPlan* visibility = nullptr,
                 uint32_t trailing_barrier_scope = 0, const lrz::Layout* lrz_layout = nullptr,
                 uint32_t first_tile = 0, uint32_t* next_tile = nullptr)
{
    Chunk chunk;
    ++scratch.chunk;
    if (commands.attachment_backings_changed)
        scratch.tables.set_targets(pass);
    if (!commands.uploads)
        commands.uploads = device.upload_arena(commands.device);
    auto& arena = *commands.uploads;
    // An oversized attempt may already own mapped IB / VSC BOs and arena
    // bytes. They were never submitted and serve the smaller chunks on the
    // retry; the arena space after the mark is reused (and any arena BO it
    // took stays uncharged until a chunk that is kept claims it).
    struct RecycleUnsubmitted {
        Device& device;
        Chunk& chunk;
        UploadArena& arena;
        UploadArena::Mark mark;
        bool kept = false;
        ~RecycleUnsubmitted()
        {
            if (!kept)
                arena.rewind(mark);
            device.recycle_chunk(chunk);
        }
    } recycle_unsubmitted{device, chunk, arena, arena.mark()};
    chunk.trace_pass = commands.trace_pass;
    if (device.trace && commands.trace_options.submits) {
        chunk.submit_meta = SubmitTraceMeta{
            .width = pass.width,
            .height = pass.height,
            .draw_count = uint32_t(draws.size()),
            .ablate_mask = ablate,
            .mode = mode_name(mode),
            .pipelines = format_draw_pipelines(commands, draws),
        };
    }
    chunk.accesses = attachment_accesses(commands, pass, mode == Mode::Gmem, !draws.empty());
    for (auto access : commands.transfer_accesses)
        merge_chunk_access(chunk, access);
    const bool chunk_visibility = visibility && visibility->scratch &&
        std::ranges::any_of(draws, [&](const Draw& draw) { return visibility->counts(draw); });
    if (chunk_visibility)
        merge_chunk_access(chunk, commands.access({visibility->scratch}, read | write));
    // Every BO the chunk touches goes into its job's pin table (ABI 6): the only resource bound is the kernel's pin limit.
    const auto pin_limit = device.memory->pin_limit - std::min(device.memory->pin_limit, edge_store_pins(commands));
    const auto exceeds_resources = [&] { return chunk.accesses.size() > pin_limit; };
    if (exceeds_resources())
        return false;
    uint32_t input_attachments = 0;
    const std::vector<BufferView>* reached = nullptr;
    bool reached_written = false;
    for (size_t i = 0; i < scans.size(); ++i) {
        const auto& scan = scans[i];
        input_attachments |= scan.input_attachments;
        if (scan.any_access([&](const Access& access) { return merge_chunk_access(chunk, access) && exceeds_resources(); },
                            scans.data()))
            return false;
        const auto* recorded = draws[i].recorded;
        if (!recorded || !recorded->reachable || (reached == recorded->reachable.get() && reached_written >= scan.shader_writes))
            continue;
        reached = recorded->reachable.get();
        reached_written = scan.shader_writes;
        for (const auto& view : *reached)
            if (merge_chunk_access(chunk, commands.access(view, read | (reached_written ? write : 0u))) && exceeds_resources())
                return false;
    }
    CommandInfo info;
    info.mode = mode;
    const auto layout = tiler::plan(native);
    if (!layout)
        throw std::logic_error("render chunk has an invalid tiler plan");
    info.tiles = *layout;
    const bool binning = mode == Mode::Gmem && layout->hw_binning && !draws.empty();

    tiler::GpuRange lrz_range{};
    if (lrz_layout) {
        const auto generation = device.lrz_generation.load(std::memory_order_relaxed);
        auto storage = device.try_allocate_transient(chunk, lrz_layout->total_bytes);
        if (!storage)
            return false;
        lrz_range = allocation_range(storage);
        chunk.lrz = std::make_unique<Chunk::Lrz>(Chunk::Lrz{
            .generation = generation, .storage = storage.get(), .layout = *lrz_layout, .layers = pass.layers,
            .uncovered_clear = lrz::uncovered_clear_code(lrz::clear_depth(*native.depth)),
        });
        merge_chunk_access(chunk, {std::move(storage), read | write});
        if (exceeds_resources())
            return false;
    }
    ++commands.chunk_encode_stats.lowered;
    const auto* gmem = mode == Mode::Gmem ? &*layout : nullptr;
    Uploads upload_arena(device, chunk, arena);
    std::vector<lrz::Patch> render_patches, binning_patches;
    // A detailed pass of a GPU profile capture (draws=NAME): its draws' words, facts and optional brackets.
    std::vector<perf::DrawWords> draw_words;
    const bool profile_draws = perf::Profiler::gate() && perf::Profiler::shared().active(device.memory->transport) &&
                               perf::Profiler::shared().wants_draws(profile_fragments(commands, draws, scans));
    // The child IBs, one after the other in the command stream.
    const auto draw_ib = [&](std::vector<lrz::Patch>& patches, std::span<const uint32_t>& words, auto&& lower) {
        if (draws.empty())
            return tiler::GpuRange{};
        ArenaWords ib(device, arena, expected_draw_words(draws.size()));
        lower(ib);
        ib.close();
        merge_chunk_access(chunk, {ib.bo(), read});
        words = ib.words();
        if (chunk.lrz)
            bind_lrz_patches(chunk, ib.data(), patches);
        return tiler::GpuRange{ib.address(), words.size_bytes()};
    };
    std::vector<perf::DrawFacts> draw_facts;
    std::shared_ptr<Allocation> draw_samples;
    const auto render_ib = draw_ib(render_patches, info.rendering, [&](ArenaWords& ib) {
        lower_draws(device, scratch, ib, commands, chunk, upload_arena, pass, draws, scans, gmem, false, input_attachments, ablate,
                    chunk_visibility ? visibility : nullptr, trailing_barrier_scope,
                    chunk.lrz ? &render_patches : nullptr, profile_draws ? &draw_words : nullptr);
        if (draw_words.empty())
            return;
        auto& profiler = perf::Profiler::shared();
        draw_facts = profile_draw_facts(profiler, commands, pass, draws, scans, draw_words, ib.words());
        if (!profiler.draw_brackets() || chunk.accesses.size() + 2 > device.memory->pin_limit)
            return;
        auto bo = device.allocate_transient(chunk, perf::draw_sample_bytes(draw_words.size()));
        const auto plain = ib.words();
        std::vector<uint32_t> bracketed(plain.begin(), plain.end());
        perf::Insertions insertions;
        const auto refusal = perf::instrument_draws(bracketed, draw_words, bo->address, profiler.registers(),
                                                    ib_limit, &insertions);
        if (refusal != perf::Refusal::none) {
            profiler.skipped(refusal);
            return;
        }
        ib.truncate(0);
        ib.append(bracketed);
        // The child has not been bound yet: rebase its original LRZ section offsets with it.
        for (auto& patch : render_patches)
            patch.word += insertions.shift(patch.word);
        merge_chunk_access(chunk, {bo, read | write});
        draw_samples = std::move(bo);
    });
    tiler::GpuRange binning_ib{};
    if (binning)
        binning_ib = draw_ib(binning_patches, info.binning, [&](ArenaWords& ib) {
            lower_draws(device, scratch, ib, commands, chunk, upload_arena, pass, draws, scans, gmem, true, 0, ablate,
                        nullptr, 0, chunk.lrz ? &binning_patches : nullptr);
        });
    const auto trace_ib = [&](tiler::GpuRange range,
                              std::span<const uint32_t> words, const char* child) {
        if (!range.bytes || !device.trace || !commands.trace_options.programs ||
            (!chunk.trace_matched && commands.trace_options.has_match))
            return;
        const std::string key = "draw-ib pass=" + std::to_string(chunk.trace_pass) +
            " iova=0x" + to_hex(range.iova) + " bytes=" + std::to_string(range.bytes) +
            " chunk=" + std::to_string(commands.chunks.size()) + " child=" + child;
        trace_bytes(key, std::as_bytes(words),
                    [&](const auto& line) { return device.trace->emit(line); });
    };
    trace_ib(render_ib, info.rendering, "render");
    trace_ib(binning_ib, info.binning, "binning");
    if (!chunk.descriptor_trace.empty())
        chunk.trace_draw_ib = render_ib.iova;
    // Every pass starts from the stream-start block (DirectStreamState.hpp): the kernel restores no
    // register between clients, so nothing before this primary may be relied on. The builder's own
    // thread selection is repeated after the block.
    constexpr size_t expected_pass_words = 512 + 2 * UploadArena::write_isolation / sizeof(uint32_t);
    PrimaryWords primary(device, arena, expected_pass_words);
    struct Head {
        PrimaryWords& primary;
        const RenderPass& pass;
        Mode mode;
        bool visibility;
        void emit(a830::detail::WordStream& out) const
        {
            emit_stream_state(out, std::array{pm4_pkt7_hdr(CP_THREAD_CONTROL, 1),
                                              uint32_t(CP_SET_THREAD_BR | CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE)});
            emit_pass_state(out, pass, mode, visibility);
        }
    } head{primary, pass, mode, chunk_visibility};
    a830::detail::StreamHooks hooks{&head, [](void* context, a830::detail::WordStream& out) {
        const auto& head = *static_cast<const Head*>(context);
        head.primary.started();
        head.emit(out);
    }};
    // The binning-end stamp of a pass sampled at its stages.
    if (pass.stage_samples)
        hooks.fragment = [](void* context, a830::detail::WordStream&) {
            static_cast<const Head*>(context)->primary.split();
        };
    std::optional<SyncSections> sync;
    size_t attachments_begin = 0, attachments_end = 0;
    std::vector<lrz::Patch> pass_patches;
    if (mode == Mode::Sysmem) {
        const auto gmem_bytes = device.memory->gpu.gmem_bytes;
        sysmem::Resources resources{
            .draw_ib = render_ib,
            .gmem_capacity = gmem_bytes ? gmem_bytes : sysmem::native_gmem_capacity,
            .lrz = lrz_range,
        };
        const auto flags = [](const std::optional<Attachment>& attachment) -> std::optional<sysmem::FlagSurface> {
            if (!attachment || !attachment->backing.flags)
                return std::nullopt;
            const auto& flags = *attachment->backing.flags;
            return sysmem::FlagSurface{tile_range(range(flags.storage)), flags.row_pitch, flags.layer_stride};
        };
        for (unsigned i = 0; i < pass.colors.size(); ++i)
            resources.color_flags[i] = flags(pass.colors[i]);
        resources.depth_flags = flags(pass.depth);
        resources.elide_empty_pass = commands.allow_empty_elision && draws.empty() &&
            !trailing_barrier_scope && !commands.trace_pass &&
            commands.before.empty() && commands.after.empty() && commands.edge_stores.empty() &&
            commands.transfer_accesses.empty() && commands.texture_uploads.empty() &&
            std::ranges::none_of(chunk.accesses, [](const Access& access) {
                return (access.flags & write) && access.allocation->imported;
            });
        // A plain SYSMEM chunk can keep the same CCU bindings at the next
        // pass inside one job. Shader accesses to those bindings,
        // arbitrary writes, barriers and clears require the normal sync.
        bool foldable = !draws.empty() && !trailing_barrier_scope && !chunk_visibility && !input_attachments &&
            !commands.attachment_backings_changed && !commands.trace_pass &&
            std::ranges::all_of(surfaces(pass), [](const Attachment* att) {
                return !att || (att->load == tiler::LoadAction::Load && att->store == tiler::StoreAction::Store);
            });
        if (foldable) {
            const auto targets = attachment_accesses(commands, pass, false, true);
            foldable = std::ranges::none_of(scans, [&](const DrawScan& scan) {
                return scan.shader_writes || scan.barrier_before_scope || scan.feedback ||
                    scan.any_access([&](const Access& access) {
                        return std::ranges::any_of(targets, [&](const Access& target) {
                            return allocations_alias(access.allocation.get(), target.allocation.get());
                        });
                    }, scans.data());
            });
        }
        attachments_begin = commands.attachment_words.size();
        auto stream = sysmem::build(native, resources, primary.words, hooks,
                                    foldable ? &commands.attachment_words : nullptr);
        attachments_end = commands.attachment_words.size();
        if (stream.error == sysmem::BuildError::CommandTooLarge)
            throw ChunkTooLarge{};
        if (stream.error != sysmem::BuildError::None)
            throw std::invalid_argument("SYSMEM pass build failed (" +
                                        std::to_string(unsigned(stream.error)) + ")");
        if (resources.elide_empty_pass && primary.words.empty())
            commands.empty_sysmem_pass = std::make_unique<RenderPass>(pass);
        if (foldable)
            sync = SyncSections{stream.head_sync_begin, stream.head_sync_end};
        pass_patches = std::move(stream.lrz_patches);
    } else {
        tiler::Resources resources;
        std::shared_ptr<Allocation> vsc_bo;
        uint32_t visibility_offset = 0;
        resources.draw_ib = render_ib;
        resources.lrz = lrz_range;
        if (binning) {
            resources.binning_ib = binning_ib;
            const auto vsc = tiler::vsc_layout(vsc_demand(*layout, draws), device.vsc_layout());
            vsc_bo = device.allocate_transient(chunk, vsc.bytes);
            visibility_offset = vsc.visibility_offset;
            chunk.overflow = device.allocate_transient(chunk, tiler::vsc_overflow_bytes);
            chunk.vsc_draw_pitch = resources.draw_pitch = vsc.draw_pitch;
            chunk.vsc_prim_pitch = resources.prim_pitch = vsc.prim_pitch;
            resources.vsc = allocation_range(vsc_bo);
            resources.vsc_overflow = allocation_range(chunk.overflow);
            merge_chunk_access(chunk, {vsc_bo, read | write});
            merge_chunk_access(chunk, {chunk.overflow, read | write});
            if (exceeds_resources())
                return false;
        }

        // A drawless pass or a bin with no primitives leaves Load/Store
        // backing unchanged. On A830 D32S8 has independent depth and stencil
        // planes; packed Z24S8 retains its aspect handling.
        if ((binning || !render_ib.bytes) && !commands.attachment_backings_changed &&
            std::ranges::none_of(scans, &DrawScan::shader_writes)) {
            const auto allow_skip = [&](const std::optional<Attachment>& attachment,
                                        std::optional<tiler::Attachment>& target) {
                if (!target || target->load != tiler::LoadAction::Load ||
                    target->store != tiler::StoreAction::Store ||
                    target->format == tiler::Format::Depth24Stencil8)
                    return;
                // The tiler checks overlapping GPU views. Separate host
                // imports can also name the same pages at different IOVAs.
                const auto has_distinct_alias = [&](const BufferView& view) {
                    const auto backing = commands.access(view, read).allocation;
                    return std::ranges::any_of(chunk.accesses, [&](const auto& access) {
                        return access.allocation != backing &&
                               allocations_alias(access.allocation.get(), backing.get());
                    });
                };
                target->allow_empty_tile_skip = !has_distinct_alias(attachment->backing.storage) &&
                    (!attachment->backing.flags || !has_distinct_alias(attachment->backing.flags->storage));
            };
            for (size_t i = 0; i < pass.colors.size(); ++i)
                allow_skip(pass.colors[i], native.colors[i]);
            allow_skip(pass.depth, native.depth);
            allow_skip(pass.stencil, native.stencil);
        }
        // Visibility results accumulate in one scratch per chunk: such a pass stays one stream.
        if (next_tile)
            *next_tile = 0;
        if (next_tile && !chunk_visibility) {
            // Leave room for the close emitted behind the builder's words.
            constexpr uint32_t close_words = 5; // CACHE_CLEAN, CACHE_INVALIDATE7, WFI
            resources.partial_tiles = true;
            resources.first_tile = first_tile;
            resources.max_words = uint32_t(ib_limit - end_sample_words - close_words);
        }
        auto stream = tiler::build(native, resources, primary.words, hooks);
        if (stream.error == tiler::BuildError::CommandTooLarge)
            throw ChunkTooLarge{};
        if (resources.partial_tiles)
            *next_tile = stream.next_tile;
        if (commands.automatic_blend_gmem &&
            (stream.error == tiler::BuildError::InvalidSurface || stream.error == tiler::BuildError::Aliasing))
            throw OptionalGmemUnavailable{};
        if (stream.error != tiler::BuildError::None)
            throw std::invalid_argument("GMEM pass build failed (" +
                                        std::to_string(unsigned(stream.error)) + ")");
        info.tile_transfer_events = stream.transfer_events;
        info.tile_transfer_bytes = stream.transfer_bytes;
        if (stream.conditional_transfers_per_tile) {
            chunk.transfer_visibility = std::make_unique<Chunk::TransferVisibility>(
                Chunk::TransferVisibility{vsc_bo->cpu + visibility_offset,
                    stream.transfer_visibility_masks, stream.conditional_transfers_per_tile});
        }
        info.tiles = stream.layout;
        pass_patches = std::move(stream.lrz_patches);
    }
    auto& words = primary.words;
    if (words.empty())
        return true;

    if (chunk_visibility)
        append_packet(words, CP_EVENT_WRITE7, {CCU_INVALIDATE_DEPTH});
    // GMEM color and resolves leave GMEM through the CCU. As in Turnip's
    // tu6_tile_render_end, only shader writes to UCHE memory (or an explicit
    // barrier) need a UCHE clean here; invalidate+wait closes every GMEM pass.
    const bool shader_writes = std::ranges::any_of(scans, &DrawScan::shader_writes);
    if ((mode == Mode::Gmem && shader_writes) || trailing_barrier_scope != 0)
        append_packet(words, CP_EVENT_WRITE7, {CACHE_CLEAN});
    const auto tail_begin = words.size();
    append_packet(words, CP_EVENT_WRITE7, {CACHE_INVALIDATE7});
    append_packet(words, CP_WAIT_FOR_IDLE, {});
    if (sync) {
        sync->tail_begin = tail_begin;
        sync->tail_end = words.size();
    }
    if (perf::Profiler::gate())
        profile_chunk(device, commands, chunk, info, pass, draws, scans, render_ib.iova, binning_ib.iova, first_tile,
                      std::move(draw_facts), std::move(draw_samples), primary, sync ? &*sync : nullptr, pass_patches);
    if (words.size() > ib_limit - end_sample_words)
        throw ChunkTooLarge{};
    if (exceeds_resources())
        return false;
    // Both pass builders clean/invalidate CCU and UCHE before changing the
    // carve. An unbinned pass runs its draws on BR, then drains transfers and
    // closes with CACHE_INVALIDATE7 + WFI. Binned passes and CPU result
    // publication still use an isolated job. PassCoverage's count publishes
    // nothing: a later pass reads it if it is there.
    chunk.batchable = (!chunk_visibility || visibility->whole_pass) && !chunk.overflow;
    if (pass.stage_samples)
        chunk.stage_stamps = primary.stage_split ? Chunk::StageStamps::split :
            draws.empty() ? Chunk::StageStamps::drawless : Chunk::StageStamps::draws;
    device.finish_chunk(chunk, primary);
    info.primary = words.words();
    if (chunk.lrz)
        bind_lrz_patches(chunk, words.data(), pass_patches);
    if (sync) {
        // Both sections begin with a cache event.
        const uint32_t event = pm4_pkt7_hdr(CP_EVENT_WRITE7, 1);
        const auto section = [&](size_t begin, size_t end) {
            return Chunk::BatchSync::Section{words.data() + begin, event, pm4_pkt7_hdr(CP_NOP, uint32_t(end - begin - 1))};
        };
        chunk.batch_sync = Chunk::BatchSync{section(sync->head_begin, sync->head_end),
                                            section(sync->tail_begin, sync->tail_end), attachments_begin, attachments_end};
    }
    if (chunk.private_scratch_waits_elided)
        private_scratch_waits_elided.fetch_add(chunk.private_scratch_waits_elided, std::memory_order_relaxed);
    info.manifest_entries = chunk.wire.access_count;
    info.submit_buffers = chunk.wire.buffer_count;
    info.pinned_objects = uint32_t(chunk.pins.size());
    commands.chunks.reserve(commands.chunks.size() + 1);
    chunk.transient_bytes += arena.claim(); // charged once: this is the first kept chunk on them
    commands.chunks.push_back(std::move(chunk));
    recycle_unsubmitted.kept = true;
    commands.info.push_back(std::move(info));
    return true;
}

// A GMEM pass whose tiles outgrow one IB (an unbinned 8x target has more bins
// than the VSC pipes) continues in further chunks of whole tiles. On failure
// the chunks already built for this pass are dropped, so the caller can split.
ChunkAttempt try_chunk(Device& device, EncodeScratch& scratch, Commands& commands, const RenderPass& pass, tiler::Pass native,
                       Mode mode, std::span<const Draw> draws, std::span<const DrawScan> scans,
                       uint32_t ablate, const VisibilityPlan* visibility, uint32_t trailing_barrier_scope,
                       const lrz::Layout* lrz_layout = nullptr)
{
    ChunkAttempt attempt;
    const size_t chunks = commands.chunks.size(), infos = commands.info.size();
    const auto drop = [&] {
        while (commands.chunks.size() > chunks) {
            device.recycle_chunk(commands.chunks.back());
            commands.chunks.pop_back();
        }
        commands.info.erase(commands.info.begin() + std::ptrdiff_t(infos), commands.info.end());
    };
    uint32_t first = 0;
    do {
        uint32_t next = 0;
        ++commands.chunk_encode_stats.attempts;
        try {
            if (!build_chunk(device, scratch, commands, pass, native, mode, draws, scans, ablate, visibility,
                             trailing_barrier_scope, lrz_layout, first, mode == Mode::Gmem ? &next : nullptr)) {
                drop();
                return attempt;
            }
        } catch (const ChunkTooLarge& error) {
            ++commands.chunk_encode_stats.ib_retries;
            render_ib_limit_hits.fetch_add(1, std::memory_order_relaxed);
            if (error.fitting_draws)
                attempt.ib_draws = error.fitting_draws;
            drop();
            return attempt;
        }
        first = next;
    } while (first);
    attempt.accepted = true;
    return attempt;
}

void for_each_attachment(RenderPass& pass, auto&& fn)
{
    for (unsigned i = 0; i < pass.colors.size(); ++i)
        if (pass.colors[i])
            fn(*pass.colors[i], i);
    if (pass.depth)
        fn(*pass.depth, 8);
    if (pass.stencil)
        fn(*pass.stencil, 9);
}

pipe_format spill_format(tiler::Format format)
{
    using F = tiler::Format;
    switch (format) {
    case F::RGBA8: return PIPE_FORMAT_R8G8B8A8_UNORM;
    case F::BGRA8: return PIPE_FORMAT_B8G8R8A8_UNORM;
    case F::BGR10A2: return PIPE_FORMAT_B10G10R10A2_UNORM;
    case F::RGBA16Float: return PIPE_FORMAT_R16G16B16A16_FLOAT;
    case F::RGBA32Float: return PIPE_FORMAT_R32G32B32A32_FLOAT;
    case F::Depth16: return PIPE_FORMAT_Z16_UNORM;
    case F::Depth24Stencil8: return PIPE_FORMAT_Z24_UNORM_S8_UINT;
    case F::Depth32Float: return PIPE_FORMAT_Z32_FLOAT;
    case F::Stencil8: return PIPE_FORMAT_S8_UINT;
    }
    switch (tiler::metal_color(format)) {
#define DIRECT_FORMAT(...)
#define DIRECT_COLOR(name, metal, id, pipe, ...) case id: return PIPE_FORMAT_##pipe;
#include "../tex/DirectFormats.inc"
#undef DIRECT_FORMAT
    default: throw std::invalid_argument("unsupported GMEM spill format");
    }
}

// The surface of the attachment of plane slot i, which has no memory of its own, and the bytes it needs; the caller gives
// it the buffer.
std::pair<Surface, uint64_t> scratch_surface(const struct fd_dev_info* gpu, const RenderPass& pass, const Attachment& attachment,
                                             unsigned i)
{
    const auto native = native_attachment(attachment, i);
    const fdl_image_params params{
        .format = spill_format(native.format), .nr_samples = pass.samples,
        .width0 = pass.width, .height0 = pass.height, .depth0 = 1, .mip_levels = 1,
        .array_size = pass.layers, .tile_mode = TILE6_3, .force_disable_linear_fallback = true,
    };
    fdl_layout layout{};
    if (!fdl6_layout_image(&layout, gpu, &params, nullptr))
        throw std::length_error("cannot back a split memoryless GMEM attachment");
    return {Surface{.storage = {{}, fdl_surface_offset(&layout, 0, 0)},
                    .row_pitch = fdl_pitch(&layout, 0),
                    .layer_stride = fdl_layer_stride(&layout, 0),
                    .tiled = fdl_tile_mode(&layout, 0) != TILE6_LINEAR}, layout.size};
}

// Memory for the attachments that have none, for a pass that needs them in memory: Device::pass_scratch.
std::array<std::optional<Surface>, 10> spill_surfaces(Device& device, const RenderPass& pass)
{
    const fd_dev_id id{.chip_id = device.memory->gpu.chip_id};
    const auto gpu = fd_dev_info(&id);
    std::array<std::optional<Surface>, 10> result;
    std::vector<std::pair<uint64_t, unsigned>> sizes;
    const auto attachments = surfaces(pass);
    for (unsigned i = 0; i < attachments.size(); ++i) {
        const auto* att = attachments[i];
        if (!att || att->backing.storage.buffer)
            continue;
        auto [surface, bytes] = scratch_surface(&gpu, pass, *att, i);
        result[i] = std::move(surface);
        sizes.emplace_back(bytes, i);
    }
    std::ranges::sort(sizes, std::greater{});
    for (size_t rank = 0; rank < sizes.size(); ++rank)
        result[sizes[rank].second]->storage.buffer = device.pass_scratch(rank, sizes[rank].first);
    return result;
}

// The staged region starts at the render area, or the whole framebuffer when
// it is absent. Only a destination that uploads its old contents (a Load
// backing) may use the expanded region below: any other destination holds
// uninitialized temporary bytes outside the render area and must not copy
// them back.
tiler::Rect base_region(const RenderPass& pass)
{
    return pass.render_area.value_or(tiler::Rect{0, 0, pass.width, pass.height});
}

// The expanded region covers every draw's rasterized extent: the draw viewport
// rounded outward to whole texels, clipped by its scissor and the framebuffer
// bounds. A draw offset from the pass origin must still reach a Load/Store
// target, so the region cannot stop at the render area. All endpoints stay
// signed until clipped and checked for emptiness.
tiler::Rect stage_region(const RenderPass& pass, std::span<const Draw> draws)
{
    auto region = base_region(pass);
    for (const auto& draw : draws) {
        const auto rect = draw_rect(pass, draw);
        if (!rect.width)
            continue;
        const auto x0 = std::min(region.x, rect.x), y0 = std::min(region.y, rect.y);
        const auto x1 = std::max(region.x + region.width, rect.x + rect.width);
        const auto y1 = std::max(region.y + region.height, rect.y + rect.height);
        region = {x0, y0, x1 - x0, y1 - y0};
    }
    return region;
}

// A Z24S8 store event writes both aspects. When the actions differ, let
// the event write a private packed image and publish only the requested
// bytes of each sample after its fence. A resolve can have two destinations.
void stage_packed(Device& device, Commands& commands, RenderPass& pass,
                  std::span<const Draw> draws)
{
    using namespace tiler::pass_detail;
    if (!pass.depth || pass.depth->format != rop::PixelFormat::Depth24Unorm_Stencil8) return;
    auto& att = *pass.depth;
    const auto expanded = stage_region(pass, draws);
    const auto base = base_region(pass);
    const auto layers = pass.layers;
    auto stage = [&](Surface& target, unsigned samples, unsigned mask, bool backing) {
        if (mask == 3) return;
        const auto layout = tex::TextureLayout::create({.format = tex::Format::depth24_stencil8,
            .type = tex::TextureType::d2_array, .width = pass.width, .height = pass.height,
            .layers = layers, .samples = samples});
        const auto& mip = layout.mips()[0];
        Surface tmp{{commands.allocate_staging(device, layout.size_bytes())}, mip.row_pitch, layout.layer_stride(0), true};
        auto copy = [&](Surface original, unsigned bits, bool load) {
            const auto pitch = original.row_pitch;
            const auto stride = original.layer_stride;
            const auto length = range(original.storage).bytes;
            if (!original.tiled || original.flags || !packed_fits(layout, pitch, stride, original.layer_bytes, length))
                throw std::invalid_argument("packed transfer exceeds tiled backing");
            merge_access(commands.transfer_accesses, commands.access(original.storage, read | write));
            const auto r = load ? expanded : base;
            const auto aspect = bits == 1 ? tex::Aspect::depth : tex::Aspect::stencil;
            auto transfer = [=](bool upload) {
                copy_packed(layout, r, pitch, stride,
                    original.storage.buffer.contents().data() + original.storage.offset,
                    tmp.storage.buffer.contents().data(), aspect, upload);
            };
            if (load) commands.before.emplace_back([transfer] { transfer(true); });
            commands.after.emplace_back([transfer] { transfer(false); });
        };
        copy(target, mask, backing && (att.load == tiler::LoadAction::Load ||
            (att.load == tiler::LoadAction::Clear && (att.clear_mask & 3) != 3)));
        if (!backing && att.stencil_resolve.storage.buffer)
            copy(att.stencil_resolve, 2, false);
        target = tmp;
    };
    if (stores(att.store)) stage(att.backing, pass.samples, att.store_mask, true);
    if (resolves(att.store)) stage(att.resolve, 1, att.resolve_mask, false);
}

// The event window rounds outward to 16x4. Keep its padding out of adjacent
// mips and planes, even in mandatory GMEM passes. Copy at execution, not encode:
// a load on the CPU before the pass, a store on the GPU after it.
void stage_edges(Device& device, Commands& commands, RenderPass& pass, Mode mode,
                 std::span<const Draw> draws)
{
    using namespace tiler::pass_detail;
    const auto expanded = stage_region(pass, draws);
    const auto base = base_region(pass);
    auto stage = [&](Surface& surface, uint32_t cpp, bool load, bool store, bool event) {
        if (!surface.storage.buffer || surface.tiled || (!load && !store)) return;
        const auto r = range(surface.storage);
        const auto size = r.bytes;
        const auto stride = surface.layer_stride;
        const auto pitch = surface.row_pitch;
        const uint64_t row = pass.width * cpp;
        const uint64_t logical = uint64_t(pass.height - 1) * pitch + row;
        const auto fits = [&](uint64_t bytes) {
            return bytes <= size && (!surface.layer_bytes || bytes <= surface.layer_bytes) &&
                   (pass.layers == 1 || (stride >= bytes && stride <= (size - bytes) / (pass.layers - 1)));
        };
        if (pitch < row || !fits(logical))
            throw std::invalid_argument("render surface lacks the final logical texel");
        const auto alignment = event ? std::max(64u, 16 * cpp) : 64u;
        const auto height = event ? (pass.height + 3) & ~3u : pass.height;
        if (!(r.iova % 64u) && !(pitch % alignment) && fits(uint64_t(pitch) * height)) return;
        const auto padded = uint32_t((row + alignment - 1) & ~(uint64_t(alignment) - 1));
        const auto step = uint64_t(padded) * height;
        auto temporary = commands.allocate_staging(device, step * pass.layers);
        const auto original = surface.storage;
        const auto layers = pass.layers;
        const auto region = load ? expanded : base;
        if (load) {
            // The loaded rows go up on the CPU before the pass's first job.
            merge_access(commands.transfer_accesses, commands.access(original, read));
            commands.before.emplace_back([=] {
                for (uint32_t layer = 0; layer < layers; ++layer) {
                    const auto* a = original.buffer.contents().data() + original.offset + stride * layer;
                    auto* b = temporary.contents().data() + step * layer;
                    for (uint32_t y = region.y; y < region.y + region.height; ++y) {
                        // b is the driver staging allocation (temporary); a is the surface storage, which can be imported
                        // Device memory (a real-time drawable).
                        copy_from_mapped(b + uint64_t(y) * padded + region.x * cpp, a + uint64_t(y) * pitch + region.x * cpp,
                                         region.width * cpp);
                    }
                }
            });
        }
        // The stored rows go back on the GPU, after the pass (append_edge_stores).
        if (store && region.width && region.height)
            commands.edge_stores.push_back({original, temporary, pitch, padded, layers, stride, step,
                                            region.x * cpp, region.y, region.width * cpp, region.height});
        surface = Surface{{temporary}, padded, step};
    };
    for_each_attachment(pass, [&](Attachment& att, unsigned) {
        const auto cpp = format_info(native_format(att.format)).cpp;
        stage(att.backing, cpp * pass.samples, att.load == tiler::LoadAction::Load, stores(att.store),
              mode == Mode::Gmem || att.load == tiler::LoadAction::Clear);
        if (resolves(att.store)) stage(att.resolve, cpp, false, true, true);
    });
}

// The store half of stage_edges: the 2D engine copies each stored rectangle from the staging BO into
// the surface, writing no byte outside it, in IBs appended to the pass's last chunk, so the pass and
// its copies are one kernel job. A second job would be admitted only after the pass retired under the
// kernel's ordinary-job admission, and "scheduled" would mean the pass's GPU completion. Order inside
// the job: the pass IB closes with its needed UCHE clean (after shader writes or a barrier), then
// CACHE_INVALIDATE7 and WFI (build_chunk), and each copy stream opens with its own CCU and UCHE clean,
// invalidate and WFI (sysmem::copy_linear), so the copy reads the resolved staging rows. The chunk's manifest names the
// surface as written, so PianoA830's per-surface fence (CPU locks of any process, presentation) is the
// pass's job, and the ring orders every later GPU reader after it. No CPU step follows the GPU: the
// pass is complete when its job is submitted.
void append_edge_stores(Device& device, Commands& commands)
{
    if (commands.edge_stores.empty())
        return;
    if (commands.chunks.empty())
        throw std::logic_error("Direct edge store without its render pass's chunk");
    auto& chunk = commands.chunks.back();
    const auto gmem = device.memory->gpu.gmem_bytes;
    // Each copy stream is self-contained (its own cache flush and wait on entry and exit): consecutive
    // streams share one IB up to the CP's IB size.
    std::vector<std::vector<uint32_t>> ibs;
    for (const auto& store : commands.edge_stores) {
        const auto original = range(store.original);
        const BufferView staging_view{store.staging};
        const auto staging = range(staging_view);
        for (uint32_t layer = 0; layer < store.layers; ++layer) {
            const uint64_t at = store.stride * layer, from = store.staging_stride * layer;
            const auto streams = sysmem::copy_linear({.source = {staging.iova + from, staging.bytes - from},
                                                      .destination = {original.iova + at, original.bytes - at},
                                                      .source_pitch = store.staging_pitch,
                                                      .destination_pitch = store.pitch,
                                                      .x_bytes = store.x_bytes, .y = store.y,
                                                      .width_bytes = store.width_bytes, .height = store.height},
                                                     gmem ? gmem : sysmem::native_gmem_capacity);
            for (const auto& stream : streams) {
                if (stream.error != sysmem::BuildError::None)
                    throw std::invalid_argument("Direct edge store exceeds the 2D copy bounds");
                if (ibs.empty() || ibs.back().size() + stream.words.size() > ib_limit)
                    ibs.emplace_back();
                ibs.back().insert(ibs.back().end(), stream.words.begin(), stream.words.end());
            }
        }
        merge_access(chunk.accesses, commands.access(staging_view, read));
        merge_access(chunk.accesses, commands.access(store.original, write));
    }
    device.append_chunk_ibs(commands, chunk, ibs);
    // The batch path carries one IB per chunk.
    chunk.batchable = false;
    chunk.edge_store_ibs = uint32_t(ibs.size());
    if (!commands.info.empty()) {
        auto& info = commands.info.back();
        info.manifest_entries = chunk.wire.access_count;
        info.submit_buffers = chunk.wire.buffer_count;
        info.pinned_objects = uint32_t(chunk.pins.size());
    }
    // The job's accesses hold both BOs while it is in flight. A reference kept here would stop
    // ~Commands from returning the staging BO to the transient pool, and every frame would map a new one.
    commands.edge_stores.clear();
}

size_t estimate_chunk_draws(const Commands& commands, const RenderPass& pass, Mode mode,
                            std::span<const DrawScan> scans, uint32_t pin_limit)
{
    // Pre-size a chunk by the known resource set. Encoding checks the
    // full count after adding child IBs, upload slabs and VSC state.
    std::set<const Allocation*> objects;
    const auto add = [&](const Access& access) {
        objects.insert(access.allocation.get());
        return false;
    };
    for (const auto& access : attachment_accesses(commands, pass, mode == Mode::Gmem, true))
        add(access);
    for (const auto& access : commands.transfer_accesses)
        add(access);
    for (size_t i = 0; i < scans.size(); ++i) {
        scans[i].any_access(add, scans.data());
        if (objects.size() > pin_limit)
            return std::max(size_t(1), i);
    }
    return scans.size();
}

void split_pass(Device& device, EncodeScratch& scratch, Commands& commands,
                const RenderPass& original, const tiler::Pass& plan, Mode mode,
                std::span<const Draw> draws, std::span<const DrawScan> scans, uint32_t ablate,
                const VisibilityPlan* visibility, uint32_t trailing_barrier_scope, ChunkAttempt first)
{
    const auto spill = mode == Mode::Gmem ? spill_surfaces(device, original) :
                                          std::array<std::optional<Surface>, 10>{};
    commands.attachment_backings_changed |= std::ranges::any_of(spill, [](const auto& surface) {
        return surface.has_value();
    });
    // Finish composing all chunks before submitting any. Intermediate GMEM
    // chunks materialize their samples with STORE and reload them at the
    // next chunk. Resolve and the caller's final store occur only at the end.
    size_t ib_draws = first.ib_draws;
    for (size_t at = 0; at < draws.size();) {
        auto pass = original;
        for_each_attachment(pass, [&](Attachment& attachment, unsigned id) {
            if (spill[id])
                attachment.backing = *spill[id];
            if (at)
                attachment.load = tiler::LoadAction::Load;
        });
        const auto remaining = scans.subspan(at, std::min(scans.size() - at, ib_draws));
        size_t count = estimate_chunk_draws(commands, pass, mode, remaining,
            device.memory->pin_limit - std::min(device.memory->pin_limit, edge_store_pins(commands)));
        if (at == 0 && count == draws.size())
            count /= 2; // The whole pass already hit a hard limit.
        for (;;) {
            auto chunk_pass = pass;
            for_each_attachment(chunk_pass, [&](Attachment& attachment, unsigned) {
                if (at + count < draws.size())
                    attachment.store = tiler::StoreAction::Store;
            });
            auto native = native_pass(chunk_pass, plan.reads_own_attachments);
            native.force_sysmem = plan.force_sysmem;
            native.binning = plan.binning;
            native.texture_feedback = plan.texture_feedback;
            native.non_framebuffer_barrier = plan.non_framebuffer_barrier;
            const uint32_t chunk_trailing = (at + count == draws.size()) ? trailing_barrier_scope : 0u;
            const auto attempt = try_chunk(device, scratch, commands, chunk_pass, native, mode,
                                           draws.subspan(at, count), scans.subspan(at, count), ablate,
                                           visibility, chunk_trailing);
            if (attempt.accepted)
                break;
            if (count == 1)
                throw std::length_error("one draw exceeds the PianoA830 render submission capacity");
            ib_draws = std::min(ib_draws, attempt.ib_draws);
            count = ib_draws < count ? std::max(size_t(1), ib_draws) : count / 2;
        }
        at += count;
    }
}

class Specialization {
public:
    explicit Specialization(const PipelineDescriptor& desc)
    {
        const AirInput vs(std::as_bytes(desc.vertex.bytes), desc.vertex.entry, desc.vertex_constants, desc.vertex_links);
        std::optional<AirInput> fs;
        if (!desc.fragment.bytes.empty() || !desc.fragment.entry.empty())
            fs.emplace(std::as_bytes(desc.fragment.bytes), desc.fragment.entry, desc.fragment_constants, desc.fragment_links);
        if (!piano_render_gfx_specialize(
                vs.values.data(), vs.values.size(),
                fs ? fs->values.data() : nullptr, fs ? fs->values.size() : 0,
                vs.links.data(), vs.links.size(),
                fs ? fs->links.data() : nullptr, fs ? fs->links.size() : 0))
            throw std::invalid_argument("invalid Metal graphics function constants or linked libraries");
    }
    ~Specialization() { piano_render_gfx_clear_specialization(); }
};

class CacheKey {
public:
    CacheKey() = default;
    CacheKey(const CacheKey&) = delete;
    CacheKey& operator=(const CacheKey&) = delete;
    ~CacheKey() { driver_stats::note_key_material(-tracked_); }

    void word(uint32_t value)
    {
        bytes(std::as_bytes(std::span(&value, 1)));
    }

    void bytes(std::span<const std::byte> value)
    {
        const uint64_t size = value.size();
        const auto tag = std::as_bytes(std::span(&size, 1));
        bytes_.insert(bytes_.end(), tag.begin(), tag.end());
        bytes_.insert(bytes_.end(), value.begin(), value.end());
        // The material held until get() hashes it (W-109 key_material_bytes).
        if (const auto held = int64_t(bytes_.capacity()); held != tracked_) {
            driver_stats::note_key_material(held - tracked_);
            tracked_ = held;
        }
    }

    void name(std::string_view value) { bytes(std::as_bytes(std::span(value))); }

    // A library stands in the key as its length and SHA-256, never as its bytes: a pipeline names one
    // per stage and per linked function, and Weather's (9 MB) made every key about 50 MB.
    void library(std::span<const std::byte> value, const uint8_t* content_hash)
    {
        std::array<uint8_t, CC_SHA256_DIGEST_LENGTH> hashed;
        if (!content_hash) {
            hashed = direct_library_hash(value);
            content_hash = hashed.data();
        }
        const uint64_t size = value.size();
        bytes(std::as_bytes(std::span(&size, 1)));
        bytes(std::as_bytes(std::span(content_hash, hashed.size())));
    }

    void values(std::span<const FunctionConstant> constants)
    {
        word(uint32_t(constants.size()));
        for (const auto& constant : constants) {
            word(constant.index);
            word(constant.metal_data_type);
            name(constant.name);
            bytes(constant.bytes);
        }
    }

    void stage(gfx::ShaderSource shader, std::span<const FunctionConstant> constants,
               std::span<const LinkedAirFunction> links)
    {
        name(shader.entry);
        library(std::as_bytes(shader.bytes), shader.content_hash);
        values(constants);
        word(uint32_t(links.size()));
        for (const auto& link : links) {
            word(uint32_t(link.visibility));
            name(link.entry);
            name(link.specialized_name);
            library(link.air, link.content_hash);
            values(link.constants);
        }
    }

    DirectShaderKey get(const NativeAdrenoAbiDeviceInfo& gpu) const
    {
        return *make_direct_shader_key({.chip_id = gpu.chip_id, .uche_trap = gpu.uche_trap_base,
            .build_tag = "render:" PIANO_DIRECT_BUILD_TAG, .source = bytes_});
    }

private:
    std::vector<std::byte> bytes_;
    int64_t tracked_ = 0;
};

template<class Compile>
PipelineCache::Entry cached_pipeline(Device& device, DirectShaderKey digest, bool native_only, Compile compile,
                                     std::shared_ptr<const DirectCachedShader> archived = {})
{
    return device.pipelines.get(digest, archived != nullptr, [&] {
        RenderCacheScope cache(device.shader_cache, digest, native_only);
        cache.require_hit = archived != nullptr;
        if (archived)
            cache.artifact = archived;
        auto shaders = std::make_shared<gfx::DirectGraphicsPipeline>(compile());
        auto programs = std::make_shared<PipelinePrograms>(device.memory);
        const auto bytes = shaders->cache_bytes() + sizeof(PipelinePrograms);
        cache.publish();
        return PipelineCache::Entry{std::move(shaders), std::move(programs), bytes, cache.compiled, cache.translated};
    });
}

gfx_texture_classes texture_classes(const StageResources& stage, uint64_t mask)
{
    gfx_texture_classes result{};
    for (size_t i = 0; mask; ++i, mask >>= 2) {
        if (!(mask & 3) || !stage.textures[i])
            continue;
        const auto& resource = *stage.textures[i];
        const auto* image = std::get_if<SampledTexture>(&resource);
        const auto format = image ? image->layout.spec().format : std::get<SampledTexelBuffer>(resource).view.format;
        using F = tex::Format;
        const auto xr = format == F::bgr10_xr || format == F::bgr10_xr_srgb ? GFX_XR_BGR :
                        format == F::bgra10_xr || format == F::bgra10_xr_srgb ? GFX_XR_BGRA : GFX_XR_NONE;
        const bool srgb = format == F::bgr10_xr_srgb || format == F::bgra10_xr_srgb;
        result.slot[i] = uint8_t(xr | (srgb ? GFX_XR_SRGB : 0));
    }
    return result;
}

std::shared_ptr<const Pipeline> pipeline_variant(Device& device, const Pipeline& base, const Draw& draw,
                                                 uint32_t ablate)
{
    using Classes = gfx::DirectGraphicsPipeline::TextureClasses;
    const uint32_t compile_ablate = ablate & PIANO_BRSP_ABLATE_COMPILE_MASK;
    const auto mask = base.shaders->texture_mask();
    const Classes classes{texture_classes(*draw.vertex, mask[0]), texture_classes(*draw.fragment, mask[1])};
    if (classes == Classes{} && compile_ablate == PIANO_BRSP_ABLATE_NONE)
        return {};

    CacheKey key;
    if (compile_ablate == PIANO_BRSP_ABLATE_NONE) {
        key.name("sampled-classes");
        key.bytes(std::as_bytes(std::span(base.key.bytes)));
        for (const auto& stage : classes)
            key.bytes(std::as_bytes(std::span(stage.slot)));
    } else {
        key.name("brsp-ablate");
        key.word(compile_ablate);
        key.bytes(std::as_bytes(std::span(base.key.bytes)));
        if (classes != Classes{}) {
            for (const auto& stage : classes)
                key.bytes(std::as_bytes(std::span(stage.slot)));
        }
    }
    auto variant = std::make_shared<Pipeline>(base);
    auto compiled = cached_pipeline(device, key.get(device.memory->gpu), true, [&] {
        return base.shaders->specialize_variant(classes, compile_ablate);
    });
    variant->shaders = std::move(compiled.pipeline);
    variant->programs = std::move(compiled.programs);
    return variant;
}

} // namespace

// Row 2 of direct_defaults.h: on by default except in WindowServer; the
// resolver order lives in NativeAdrenoDirectShared.h.
bool enabled() noexcept
{
    return native_adreno_direct_render_requested();
}

Mode environment_mode() noexcept
{
    const auto* setting = std::getenv("PIANO_DIRECT_RENDER_MODE");
    const auto mode = setting ? std::string_view(setting) : std::string_view{};
    if (mode == "sysmem")
        return Mode::Sysmem;
    if (mode == "gmem")
        return Mode::Gmem;
    return Mode::Automatic;
}

RenderEncodeStats encode_stats() noexcept
{
    return {.typed_draws = typed_draws.load(std::memory_order_relaxed),
            .direct_state_components = direct_state_components.load(std::memory_order_relaxed),
            .stage_preparations = stage_preparations.load(std::memory_order_relaxed),
            .reused_stages = reused_stages.load(std::memory_order_relaxed),
            .program_upload_bytes = program_upload_bytes.load(std::memory_order_relaxed),
            .blob_upload_bytes = blob_upload_bytes.load(std::memory_order_relaxed),
            .trace_idle_passes = trace_idle_passes.load(std::memory_order_relaxed),
            .trace_pass_locks = trace_pass_locks.load(std::memory_order_relaxed),
            .gmem_transfer_events_skipped = skipped_gmem_transfer_events(),
            .gmem_vsc_fallbacks = vsc_fallback_count(),
            .gmem_vsc_pitch_growths = vsc_pitch_growth_count(),
            .empty_sysmem_passes_elided = elided_sysmem_passes(),
            .sysmem_batch_sync_pairs_folded = folded_sysmem_sync_pairs(),
            .private_scratch_waits_elided = private_scratch_waits_elided.load(std::memory_order_relaxed),
            .optional_gmem_cost_bypasses = optional_gmem_cost_bypasses.load(std::memory_order_relaxed),
            .automatic_blend_gmem_passes = automatic_blend_gmem_passes.load(std::memory_order_relaxed),
            .render_ib_limit_hits = render_ib_limit_hits.load(std::memory_order_relaxed),
            .blit_transient_bo_reuses = reused_blit_transient_bos(),
            .passes_merged = passes_merged.load(std::memory_order_relaxed),
            .merge_refused_open = merge_refused_open.load(std::memory_order_relaxed),
            .merge_refused_targets = merge_refused_targets.load(std::memory_order_relaxed),
            .merge_refused_actions = merge_refused_actions.load(std::memory_order_relaxed),
            .merge_refused_draws = merge_refused_draws.load(std::memory_order_relaxed),
            .store_union_bytes = store_union_bytes.load(std::memory_order_relaxed),
            .pipeline_static_emits = pipeline_static_emits.load(std::memory_order_relaxed),
            .rop_state_emits = rop_state_emits.load(std::memory_order_relaxed),
            .state_blocks_built = state_blocks_built.load(std::memory_order_relaxed),
            .binding_snapshots = binding_snapshots.load(std::memory_order_relaxed),
            .pass_memory_mallocs = PassArena::kind().totals().mallocs};
}

FbfSyncStats fbf_sync_stats() noexcept
{
    return {
        .render_chunks = g_fbf_sync_counters.render_chunks.load(std::memory_order_relaxed),
        .fbf_chunks = g_fbf_sync_counters.fbf_chunks.load(std::memory_order_relaxed),
        .fbf_draws = g_fbf_sync_counters.fbf_draws.load(std::memory_order_relaxed),
        .full_wait_sets = g_fbf_sync_counters.full_wait_sets.load(std::memory_order_relaxed),
        .sysmem_flushes = g_fbf_sync_counters.sysmem_flushes.load(std::memory_order_relaxed),
        .clear_invalidates = g_fbf_sync_counters.clear_invalidates.load(std::memory_order_relaxed),
        .gmem_invalidates = g_fbf_sync_counters.gmem_invalidates.load(std::memory_order_relaxed),
        .general_discharges = g_fbf_sync_counters.general_discharges.load(std::memory_order_relaxed),
        .elided = g_fbf_sync_counters.elided.load(std::memory_order_relaxed),
    };
}

uint64_t RenderBuffer::size() const noexcept { return length_ ? length_ : allocation_ ? allocation_->length : 0; }
uint64_t RenderBuffer::gpu_address() const noexcept { return allocation_ ? allocation_->address + offset_ : 0; }
bool RenderBuffer::is_imported() const noexcept { return allocation_ && allocation_->imported; }
std::function<bool()> RenderBuffer::sparse_reclaimed() const
{
    if (!allocation_ || !allocation_->sparse)
        throw std::invalid_argument("expected sparse addresses");
    return [memory = allocation_->memory, sequence = allocation_->sparse_sequence] {
        const auto value = sequence->load(std::memory_order_acquire);
        return value != UINT64_MAX && memory->reclaimed(value);
    };
}
RenderBuffer RenderBuffer::suballocate(uint64_t offset, uint64_t length, std::shared_ptr<const void> lease) const
{
    if (!allocation_ || allocation_->imported || lease_ || !lease || !length ||
        offset > size() || length > size() - offset)
        throw std::invalid_argument("invalid Direct heap backing range");
    auto view = *this;
    view.offset_ = offset;
    view.length_ = length;
    view.lease_ = std::move(lease);
    return view;
}
RenderBuffer RenderBuffer::with_import_lifetime(std::shared_ptr<const void> owner) const
{
    // Keep the shared allocation and each caller's callback together in render and compute.
    // The extra lease also survives when a command deduplicates accesses to the same allocation.
    struct ImportLifetime {
        std::shared_ptr<const void> owner;
        std::shared_ptr<detail::Allocation> allocation;
    };
    auto lifetime = std::make_shared<ImportLifetime>(std::move(owner), allocation_);
    RenderBuffer view{std::shared_ptr<detail::Allocation>(lifetime, allocation_.get())};
    view.lease_ = std::move(lifetime);
    return view;
}

Buffer RenderBuffer::compute_binding(Engine& engine, bool read_only, bool cached_import) const
{
    if (!allocation_)
        return {};
    // The owner's pointer is the allocation, whatever it keeps alive (submit_compute).
    if (length_)
        return engine.borrow_host_buffer(gpu_address(), size(),
            std::shared_ptr<const void>(std::make_shared<RenderBuffer>(*this), allocation_.get()),
            nullptr, read_only || allocation_->read_only, allocation_->handle);
    return engine.borrow_host_buffer(gpu_address(), size(), allocation_,
        cached_import ? allocation_->host : nullptr, read_only || allocation_->read_only, allocation_->handle);
}
std::span<std::byte> RenderBuffer::contents() const noexcept
{
    return allocation_ && allocation_->cpu ? std::span(allocation_->cpu + offset_, size_t(size())) : std::span<std::byte>{};
}

gfx::ProgramInfo RenderPipeline::program(gfx::Program program) const
{
    if (!pipeline_)
        throw std::invalid_argument("empty render pipeline");
    return pipeline_->shaders->program(program);
}

bool RenderPipeline::negative_one_to_one() const
{
    if (!pipeline_)
        throw std::invalid_argument("empty render pipeline");
    return pipeline_->shaders->negative_one_to_one();
}

const gfx::PatchInfo* RenderPipeline::patch() const
{
    if (!pipeline_)
        throw std::invalid_argument("empty render pipeline");
    return pipeline_->shaders->patch();
}

gfx::ImageblockCell RenderPipeline::imageblock() const
{
    if (!pipeline_)
        throw std::invalid_argument("empty render pipeline");
    return pipeline_->shaders->imageblock();
}

const gfx::Linkage& RenderPipeline::linkage(gfx::Pass pass) const
{
    if (!pipeline_)
        throw std::invalid_argument("empty render pipeline");
    return pipeline_->shaders->linkage(pass);
}

gfx::StageUpload RenderPipeline::stage_data(gfx::Program program, const gfx::StageBindings& bindings) const
{
    if (!pipeline_)
        throw std::invalid_argument("empty render pipeline");
    return pipeline_->shaders->prepare(program, bindings);
}

std::span<const gfx_air_resource> RenderPipeline::resources(gfx::Program program) const
{
    if (!pipeline_)
        throw std::invalid_argument("empty render pipeline");
    return pipeline_->shaders->resources(program);
}

void RenderEncoder::set_visibility_buffer(BufferView buffer)
{
    if (buffer.buffer) {
        const uint64_t size = buffer.buffer.size();
        if (buffer.offset > size || buffer.length > size - buffer.offset)
            throw std::out_of_range("direct visibilityResultBuffer view exceeds its buffer");
    }
    pass_.visibility_result = std::move(buffer);
}

void RenderEncoder::set_visibility_result_mode(VisibilityMode mode, uint64_t offset)
{
    if (mode == VisibilityMode::Disabled) {
        state_.visibility_mode = VisibilityMode::Disabled;
        state_.visibility_offset = 0;
        return;
    }
    if (mode != VisibilityMode::Boolean && mode != VisibilityMode::Counting)
        throw std::invalid_argument("invalid direct visibility result mode");
    if (!pass_.visibility_result.buffer)
        throw std::invalid_argument("visibility result mode requires a visibilityResultBuffer");
    const uint64_t size = pass_.visibility_result.buffer.size();
    if (pass_.visibility_result.offset > size || pass_.visibility_result.length > size - pass_.visibility_result.offset)
        throw std::out_of_range("direct visibilityResultBuffer view exceeds its buffer");
    const uint64_t available = pass_.visibility_result.length
        ? pass_.visibility_result.length : (size - pass_.visibility_result.offset);
    if ((offset % 8u) != 0 || offset > available || available - offset < 8u)
        throw std::out_of_range("visibility result offset is unaligned or exceeds visibilityResultBuffer");
    bool merged = false;
    for (auto& existing : visibility_queries_) {
        if (existing.offset == offset) {
            if (mode == VisibilityMode::Counting)
                existing.mode = VisibilityMode::Counting;
            merged = true;
            break;
        }
    }
    if (!merged)
        visibility_queries_.push_back({offset, mode});
    state_.visibility_mode = mode;
    state_.visibility_offset = offset;
}

void RenderEncoder::memory_barrier(uint32_t scope, uint32_t after_stages, uint32_t before_stages)
{
    (void)after_stages;
    (void)before_stages;
    pending_barrier_scope_ |= scope;
}

PassArena::Kind& PassArena::kind()
{
    [[clang::no_destroy]] static Kind value;
    return value;
}

void DrawArray::reserve(PassArena& arena, size_t count)
{
    if (count <= capacity_)
        return;
    const size_t capacity = std::max({count, 2 * capacity_, size_t(4)});
    auto* data = static_cast<Draw*>(arena.allocate(capacity * sizeof(Draw), alignof(Draw)));
    static_assert(std::is_nothrow_move_constructible_v<Draw>);
    std::uninitialized_move_n(data_, size_, data);
    std::destroy_n(data_, size_);
    data_ = data;
    capacity_ = capacity;
}

Draw& DrawArray::append(PassArena& arena, const Draw& draw)
{
    reserve(arena, size_ + 1);
    auto* added = std::construct_at(data_ + size_, draw);
    ++size_;
    return *added;
}

void DrawArray::take(PassArena& arena, DrawArray& next)
{
    reserve(arena, size_ + next.size_);
    std::uninitialized_move_n(next.data_, next.size_, data_ + size_);
    size_ += next.size_;
    std::destroy_n(next.data_, std::exchange(next.size_, 0));
}

void RenderEncoder::freeze(RenderStage stage)
{
    auto*& snapshot = state_.bindings(stage);
    const auto& current = bindings(stage);
    if (!snapshot)
        snapshot = arena_.make<StageResources>(current);
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
    else if (*snapshot != current)
        throw std::logic_error("render bindings changed through a reference kept across a draw");
#endif
#endif
}

void RenderEncoder::set_texture(RenderStage stage, size_t slot, SampledResource resource)
{
    if (slot >= bindings(stage).textures.size())
        throw std::out_of_range("render texture slot is out of range");
    const auto* record = arena_.make<SampledResource>(std::move(resource));
    change(stage).textures[slot] = record;
}

void RenderEncoder::clear_texture(RenderStage stage, size_t slot)
{
    if (bindings(stage).textures.at(slot))
        change(stage).textures[slot] = nullptr;
}

void RenderEncoder::draw(vfd::Draw command, BufferView indices, BufferView indirect,
                         bool primitive_restart, bool provoking_vertex_last)
{
    if (!command.indirect && (!command.vertex_count || !command.instance_count))
        return;
    freeze(RenderStage::Vertex);
    freeze(RenderStage::Fragment);
    Draw& draw = draws_.append(arena_, state_);
    if (pass_.depth && pass_.depth->format == rop::PixelFormat::Depth24Unorm_Stencil8)
        mask_packed_tests(draw.state.depth_stencil, pass_.depth->packed_aspects);
    draw.command = command;
    draw.index_buffer = std::move(indices);
    draw.indirect_args = std::move(indirect);
    draw.primitive_restart = primitive_restart;
    draw.provoking_vertex_last = provoking_vertex_last;
    draw.barrier_before_scope = std::exchange(pending_barrier_scope_, 0u);
}

void RenderEncoder::draw_recorded(BufferView record, RecordedDraw recorded, bool provoking_vertex_last)
{
    if (!record.buffer || record.offset > record.buffer.size() || record_bytes > record.buffer.size() - record.offset)
        throw std::out_of_range("an indirect command's record exceeds its buffer");
    record.length = record_bytes;
    draw({.indirect = true}, {}, std::move(record), true, provoking_vertex_last);
    draws_.span().back().recorded = arena_.make<RecordedDraw>(std::move(recorded));
}

void RenderEncoder::draw_patches(vfd::Draw command, PatchDraw patch, BufferView indirect, bool provoking_vertex_last)
{
    command.index_type = vfd::IndexType::None; // The hull stage reads the control-point indices.
    if (!command.indirect && (!command.vertex_count || !command.instance_count))
        return;
    draw(command, {}, std::move(indirect), false, provoking_vertex_last);
    draws_.span().back().patch = std::make_shared<const PatchDraw>(std::move(patch));
}

void RenderEncoder::draw_indexed_batch(std::span<const IndexedDraw> batch)
{
    for (const auto& entry : batch) {
        const auto& command = entry.command;
        if (command.indirect || command.index_type == vfd::IndexType::None)
            throw std::invalid_argument("indexed batch requires direct indexed draws");
        if (!command.vertex_count || !command.instance_count)
            continue;
        draw(command, entry.indices, {}, entry.primitive_restart, entry.provoking_vertex_last);
    }
}

namespace {

bool same_view(const BufferView& a, const BufferView& b)
{
    return a.buffer.gpu_address() == b.buffer.gpu_address() && a.offset == b.offset && a.length == b.length;
}

bool same_surface(const Surface& a, const Surface& b)
{
    if (!same_view(a.storage, b.storage) || a.row_pitch != b.row_pitch || a.layer_stride != b.layer_stride ||
        a.tiled != b.tiled || a.layer_bytes != b.layer_bytes || a.flags.has_value() != b.flags.has_value())
        return false;
    return !a.flags || (same_view(a.flags->storage, b.flags->storage) && a.flags->row_pitch == b.flags->row_pitch &&
                        a.flags->layer_stride == b.flags->layer_stride);
}

// A packed depth-stencil attachment carries both aspects' store and resolve bits in its masks;
// every other attachment is one plane.
bool packed_planes(const Attachment& attachment)
{
    return attachment.format == rop::PixelFormat::Depth24Unorm_Stencil8;
}

unsigned attachment_planes(const Attachment& attachment)
{
    return packed_planes(attachment) ? 2u : 1u;
}

bool stores_plane(const Attachment& attachment, unsigned plane)
{
    if (!tiler::pass_detail::stores(attachment.store))
        return false;
    return !packed_planes(attachment) ? plane == 0 : (attachment.store_mask & (1u << plane)) != 0;
}

bool resolves_plane(const Attachment& attachment, unsigned plane)
{
    if (!packed_planes(attachment)) {
        if (plane != 0)
            return false;
        return tiler::pass_detail::resolves(attachment.store) || bool(attachment.stencil_resolve.storage.buffer);
    }
    return tiler::pass_detail::resolves(attachment.store) &&
        ((attachment.resolve_mask & (1u << plane)) != 0 ||
         (plane == 1 && bool(attachment.stencil_resolve.storage.buffer)));
}

Surface resolve_surface(const Attachment& attachment, unsigned plane)
{
    if (!packed_planes(attachment)) {
        if (plane != 0)
            return {};
        return tiler::pass_detail::resolves(attachment.store) ? attachment.resolve : attachment.stencil_resolve;
    }
    if (plane == 0)
        return attachment.resolve;
    if (attachment.resolve_mask == 2)
        return attachment.resolve;
    return attachment.stencil_resolve.storage.buffer ? attachment.stencil_resolve : attachment.resolve;
}

// Every resolve the earlier pass performs must be repeated by the later pass into the same
// surface (texture, level, slice, pitch, stride, flags): the merged pass resolves once, at the
// merged end, with the later pass's resolve. An earlier resolve the later pass does not repeat
// would have to happen at the boundary, which the merged pass cannot express.
bool actions_match(const Attachment& into, const Attachment& next)
{
    if (attachment_planes(into) != attachment_planes(next))
        return false;
    for (unsigned plane = 0; plane < attachment_planes(into); ++plane) {
        if (!resolves_plane(into, plane))
            continue;
        if (!resolves_plane(next, plane) ||
            !same_surface(resolve_surface(into, plane), resolve_surface(next, plane)))
            return false;
    }
    return true;
}

// Bytes one attachment's multisample backing store transfers for the pass, the same logical
// texel count the GMEM store phase counts (tiler transfer_tile).
uint64_t stored_bytes(const RenderPass& pass, const Attachment& attachment)
{
    const uint64_t cpp = tiler::pass_detail::format_info(native_format(attachment.format)).cpp;
    return uint64_t(pass.width) * pass.height * pass.layers * cpp * pass.samples;
}

// The merged pass performs every end action of both passes: it stores an attachment when either
// pass stores it, and resolves with the later pass's resolve (which repeats the earlier one).
void merge_actions(Attachment& into, const Attachment& next)
{
    using tiler::StoreAction;
    const unsigned count = attachment_planes(into);
    bool store = false, resolve = false;
    unsigned store_mask = 0;
    for (unsigned plane = 0; plane < count; ++plane) {
        const bool stored = stores_plane(into, plane) || stores_plane(next, plane);
        store = store || stored;
        if (stored)
            store_mask |= 1u << plane;
        resolve = resolve || resolves_plane(next, plane);
    }
    into.store = StoreAction((store ? 1u : 0u) | (resolve ? 2u : 0u));
    if (packed_planes(into))
        into.store_mask = uint8_t(store_mask);
    else
        into.store_mask = next.store_mask;
    into.resolve_mask = next.resolve_mask;
    into.resolve = next.resolve;
    into.stencil_resolve = next.stencil_resolve;
}

bool may_store(const std::shared_ptr<const Pipeline>& pipeline)
{
    if (!pipeline)
        throw std::invalid_argument("render draw has no pipeline");
    const auto& shaders = *pipeline->shaders;
    return shaders.may_store(gfx::Program::RenderingVertex) || shaders.may_store(gfx::Program::Fragment);
}

// Bound memory that overlaps an attachment, sampled or not: the merged pass would read it while
// the earlier draws' results are still in tiles. Wider than prepare_stage's feedback test, which
// sees only the slices a shader uses; a refusal costs one pass boundary, never a result. With
// resolve_targets, a surface the earlier pass resolves is included: the merged pass resolves it at
// the merged end, after the later draws, so a later draw that reads it would see the old value.
bool binds_attachment(const RenderPass& pass, const Draw& draw, bool resolve_targets = false)
{
    const auto attachments = surfaces(pass);
    const auto aliases = [&](const BufferView& view) {
        if (!view.buffer)
            return false;
        const auto bound = range(view);
        for (const auto* attachment : attachments) {
            if (!attachment)
                continue;
            if (overlap(bound, range(attachment->backing.storage)) ||
                (attachment->backing.flags && overlap(bound, range(attachment->backing.flags->storage))))
                return true;
            if (!resolve_targets)
                continue;
            for (unsigned plane = 0; plane < attachment_planes(*attachment); ++plane) {
                if (!resolves_plane(*attachment, plane))
                    continue;
                const auto& surface = resolve_surface(*attachment, plane);
                if (overlap(bound, range(surface.storage)) ||
                    (surface.flags && overlap(bound, range(surface.flags->storage))))
                    return true;
            }
        }
        return false;
    };
    const auto stage_aliases = [&](const StageResources& resources) {
        if (std::ranges::any_of(resources.buffers, aliases))
            return true;
        for (const auto* texture : resources.textures)
            if (texture && std::visit([&](const auto& sampled) { return aliases(sampled.storage); }, *texture))
                return true;
        if (const auto& indirect = resources.indirect) {
            if (std::ranges::any_of(indirect->buffers, aliases) ||
                std::ranges::any_of(indirect->records, aliases, &IndirectResources::Records::storage))
                return true;
            for (const auto& image : indirect->images)
                if (aliases(image.texture.storage))
                    return true;
        }
        return false;
    };
    const auto patch_aliases = [&](const PatchDraw& patch) {
        return aliases(patch.factors) || aliases(patch.patch_indices) || aliases(patch.control_point_indices);
    };
    return aliases(draw.index_buffer) || aliases(draw.indirect_args) || stage_aliases(*draw.vertex) ||
           stage_aliases(*draw.fragment) || (draw.patch && patch_aliases(*draw.patch));
}

template <class Pass, class Visit>
void each_attachment(Pass& pass, Visit&& visit)
{
    for (auto& color : pass.colors)
        visit(color);
    visit(pass.depth);
    visit(pass.stencil);
}

} // namespace

bool DirectRenderEngine::can_stay_open(const RenderEncoder& encoder)
{
    bool open = encoder.visibility_queries_.empty() && !encoder.pending_barrier_scope_;
    open = open && std::ranges::none_of(encoder.draws(), [](const Draw& draw) { return may_store(draw.pipeline.pipeline_); });
    if (!open)
        merge_refused_open.fetch_add(1, std::memory_order_relaxed);
    return open;
}

DirectRenderEngine::TargetsMatch DirectRenderEngine::match_targets(const RenderEncoder& into,
                                                                    const RenderEncoder& next)
{
    const auto& a = into.pass_;
    const auto& b = next.pass_;
    bool targets = a.width == b.width && a.height == b.height && a.layers == b.layers && a.samples == b.samples &&
        a.mode == b.mode && a.latency_sensitive == b.latency_sensitive && a.prefer_gmem == b.prefer_gmem &&
        // One draw IB carries one set of sample positions and of shading rates.
        a.rates.texels.buffer.gpu_address() == b.rates.texels.buffer.gpu_address() &&
        a.rates.texels.offset == b.rates.texels.offset &&
        a.sample_position_count == b.sample_position_count && a.sample_positions == b.sample_positions &&
        a.render_area.has_value() == b.render_area.has_value() &&
        (!a.render_area || (a.render_area->x == b.render_area->x && a.render_area->y == b.render_area->y &&
                            a.render_area->width == b.render_area->width &&
                            a.render_area->height == b.render_area->height));
    const auto first = surfaces(a), second = surfaces(b);
    bool actions = true;
    for (size_t i = 0; i < first.size(); ++i) {
        const auto* x = first[i];
        const auto* y = second[i];
        if (!x || !y) {
            targets = targets && !x && !y;
            continue;
        }
        targets = targets && x->format == y->format && x->packed_aspects == y->packed_aspects &&
                  same_surface(x->backing, y->backing);
        actions = actions && y->load != tiler::LoadAction::Clear && actions_match(*x, *y);
    }
    if (!targets) {
        merge_refused_targets.fetch_add(1, std::memory_order_relaxed);
        return TargetsMatch::targets;
    }
    if (!actions) {
        merge_refused_actions.fetch_add(1, std::memory_order_relaxed);
        return TargetsMatch::actions;
    }
    return TargetsMatch::match;
}

bool DirectRenderEngine::targets_match(const RenderEncoder& into, const RenderEncoder& next)
{
    return match_targets(into, next) == TargetsMatch::match;
}

bool DirectRenderEngine::merge(RenderEncoder& into, RenderEncoder& next)
{
    if (!targets_match(into, next))
        return false;
    const auto draws = next.draws();
    if (!next.visibility_queries_.empty() || (!draws.empty() && draws.front().barrier_before_scope) ||
        std::ranges::any_of(draws, [&](const Draw& draw) {
            return may_store(draw.pipeline.pipeline_) || draw.pipeline.pipeline_->shaders->imageblock().bytes ||
                binds_attachment(into.pass_, draw, true);
        })) {
        merge_refused_draws.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    // Room for the pass memory first: from the draws' move on, nothing can fail.
    auto& adopted = into.adopted_;
    if (const auto needed = adopted.size() + 1 + next.adopted_.size(); needed > adopted.capacity())
        adopted.reserve(std::max(needed, 2 * adopted.capacity()));
    into.draws_.take(into.arena_, next.draws_);
    adopted.push_back(std::move(next.arena_));
    std::ranges::move(next.adopted_, std::back_inserter(adopted));
    next.adopted_.clear();
    // The later encoder's texture records are gone with its arena.
    next.change(RenderStage::Vertex) = {};
    next.change(RenderStage::Fragment) = {};
    into.pending_barrier_scope_ = next.pending_barrier_scope_;
    // The merged pass starts like the earlier one and ends with the union of both end actions.
    auto later = surfaces(next.pass_);
    size_t slot = 0;
    uint64_t union_bytes = 0;
    each_attachment(into.pass_, [&](std::optional<Attachment>& attachment) {
        const auto* source = later[slot++];
        if (!attachment || !source)
            return;
        // The union adds the earlier pass's store when the later pass does not store the attachment.
        if (tiler::pass_detail::stores(attachment->store) && !tiler::pass_detail::stores(source->store))
            union_bytes += stored_bytes(into.pass_, *attachment);
        merge_actions(*attachment, *source);
    });
    if (union_bytes)
        store_union_bytes.fetch_add(union_bytes, std::memory_order_relaxed);
    passes_merged.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool DirectRenderEngine::writes(const RenderEncoder& encoder, const RenderBuffer& buffer)
{
    const auto same = [&](const BufferView& view) { return view.buffer && view.buffer.allocation_ == buffer.allocation_; };
    // A storage texture over the buffer. No other texture writes: a function that stores into a texture_buffer or into
    // a texture of an argument buffer has no pipeline (gfx/air.rs).
    const auto stored = [&](const SampledResource* texture) {
        const auto* image = texture ? std::get_if<SampledTexture>(texture) : nullptr;
        return image && image->writable && same(image->storage);
    };
    const auto stage = [&](const StageResources& resources) {
        return std::ranges::any_of(resources.buffers, same) || std::ranges::any_of(resources.textures, stored) ||
               (resources.indirect && (std::ranges::any_of(resources.indirect->buffers, same) ||
                                       std::ranges::any_of(resources.indirect->records, same,
                                                           &IndirectResources::Records::storage)));
    };
    return std::ranges::any_of(encoder.draws(), [&](const Draw& draw) {
        return may_store(draw.pipeline.pipeline_) &&
               (stage(*draw.vertex) || stage(*draw.fragment) ||
                (draw.recorded && draw.recorded->reachable && std::ranges::any_of(*draw.recorded->reachable, same)));
    });
}

RenderEncoder DirectRenderEngine::split(RenderEncoder& encoder)
{
    auto& rest = encoder.pass_;
    for (const auto& draw : encoder.draws())
        attach_imageblock(rest, draw.pipeline.pipeline_->shaders->imageblock().bytes);
    const auto attachments = surfaces(rest);
    if (std::ranges::any_of(attachments, [](const auto* a) { return a && !a->backing.storage.buffer; })) {
        const fd_dev_id id{.chip_id = device_->memory->gpu.chip_id};
        const auto gpu = fd_dev_info(&id);
        unsigned slot = 0;
        each_attachment(rest, [&](std::optional<Attachment>& attachment) {
            const unsigned i = slot++;
            if (!attachment || attachment->backing.storage.buffer)
                return;
            // Not Device::pass_scratch: the contents outlive the first pass, and other passes may run before the second.
            auto [surface, bytes] = scratch_surface(&gpu, rest, *attachment, i);
            surface.storage.buffer = allocate(bytes);
            attachment->backing = std::move(surface);
        });
    }
    RenderEncoder first(rest);
    each_attachment(first.pass_, [](std::optional<Attachment>& attachment) {
        if (!attachment)
            return;
        attachment->store = tiler::StoreAction::Store;
        attachment->store_mask = 3;
        attachment->resolve = attachment->stencil_resolve = {};
    });
    each_attachment(rest, [](std::optional<Attachment>& attachment) {
        if (attachment)
            attachment->load = tiler::LoadAction::Load;
    });
    // The records of these draws live in the memory of `encoder`, which goes on with some of them bound: `first`
    // gets copies, a snapshot or texture that draws share once.
    std::unordered_map<const StageResources*, const StageResources*> snapshots;
    std::unordered_map<const SampledResource*, const SampledResource*> textures;
    for (const auto& recorded : encoder.draws()) {
        auto& draw = first.draws_.append(first.arena_, recorded);
        if (recorded.recorded)
            draw.recorded = first.arena_.make<RecordedDraw>(*recorded.recorded);
        for (const auto stage : {RenderStage::Vertex, RenderStage::Fragment}) {
            auto& snapshot = snapshots[draw.bindings(stage)];
            if (!snapshot) {
                auto* copy = first.arena_.make<StageResources>(recorded.bindings(stage));
                for (auto*& texture : copy->textures) {
                    if (!texture)
                        continue;
                    auto& own = textures[texture];
                    if (!own)
                        own = first.arena_.make<SampledResource>(*texture);
                    texture = own;
                }
                snapshot = copy;
            }
            draw.bindings(stage) = snapshot;
        }
    }
    encoder.draws_.clear();
    first.visibility_queries_ = encoder.visibility_queries_;
    for (auto& query : encoder.visibility_queries_)
        query.accumulate = true;
    encoder.pending_barrier_scope_ = 0; // The next pass starts after this one's memory writes.
    return first;
}

std::span<const CommandInfo> RenderCommands::streams() const
{
    return commands_ ? std::span<const CommandInfo>(commands_->info) : std::span<const CommandInfo>{};
}

ChunkEncodeStats RenderCommands::chunk_encode_stats() const
{
    return commands_ ? commands_->chunk_encode_stats : ChunkEncodeStats{};
}

size_t RenderCommands::draw_count() const
{
    return commands_ ? commands_->draw_count : 0;
}

size_t RenderCommands::refused_draws() const
{
    return commands_ ? commands_->refused_draws : 0;
}

const std::string& RenderCommands::refusal() const
{
    static const std::string none;
    return commands_ ? commands_->refusal : none;
}

void RenderWorkerStats::record(const RenderCommands& commands)
{
    draws += commands.draw_count();
    chunks += commands.streams().size();
    for (const auto& stream : commands.streams()) {
        pinned_objects += stream.pinned_objects;
        tile_transfer_events += stream.tile_transfer_events;
        tile_transfer_bytes += stream.tile_transfer_bytes;
    }
    const auto pass = commands.chunk_encode_stats();
    encoding.attempts += pass.attempts;
    encoding.lowered += pass.lowered;
    encoding.ib_retries += pass.ib_retries;
}

DirectRenderEngine::DirectRenderEngine(std::shared_ptr<a830::detail::Transport> transport, IovaWindow aperture)
    : device_(std::make_shared<Device>(std::move(transport), aperture))
{
    device_->trace = &trace_;
    // Callback transports own their threading policy. Native IOKit can
    // release an idle mapping from the utility queue.
    if (device_->memory->transport->connection())
        device_->start_transient_monitor(device_);
    register_fbf_stats_atexit();
}

DirectRenderEngine::DirectRenderEngine(mach_port_t connection, IovaWindow aperture)
    : DirectRenderEngine(a830::detail::borrow_iokit(connection), aperture)
{
}

DirectRenderEngine::DirectRenderEngine(SharedTransport transport, IovaWindow aperture)
    : DirectRenderEngine(a830::detail::make_callbacks(std::move(transport)), aperture)
{
}

DirectRenderEngine::~DirectRenderEngine()
{
    // A pool notification can briefly hold the device past engine teardown.
    device_->trace = nullptr;
}

RenderBuffer DirectRenderEngine::allocate(size_t bytes) { return RenderBuffer(device_->allocate(bytes)); }
bool DirectRenderEngine::sparse_supported() const { return device_->sparse_supported(); }
RenderBuffer DirectRenderEngine::allocate_sparse(size_t bytes) { return RenderBuffer(device_->allocate_sparse(bytes)); }
void DirectRenderEngine::bind_pages(const RenderBuffer& sparse, const RenderBuffer& memory, std::span<const tex::PagePair> pages)
{
    if (!sparse || sparse.offset_ || memory.offset_ % tex::sparse_page)
        throw std::invalid_argument("invalid memory for a sparse resource");
    device_->bind_pages(*sparse.allocation_, memory.allocation_.get(), uint32_t(memory.offset_ / tex::sparse_page), pages);
}
size_t DirectRenderEngine::max_buffer_length() const { return device_->memory->max_bo_bytes; }

RenderBuffer DirectRenderEngine::import(std::span<std::byte> pages, std::shared_ptr<const void> owner,
                                        bool read_only, uint64_t tag)
{
    return RenderBuffer(device_->allocate(pages.size(), pages, std::move(owner), read_only, tag));
}

RenderBuffer DirectRenderEngine::import_linear_image(std::span<std::byte> bytes, std::shared_ptr<const void> owner)
{
    return RenderBuffer(device_->allocate(bytes.size(), bytes, std::move(owner), false, 0, IovaPlacement::Low, true));
}

std::optional<Blit> DirectRenderEngine::stage_a8(SampledTexture& texture)
{
    const auto& layout = texture.layout;
    const auto logical = layout.minimum_backing_bytes();
    if (logical == layout.size_bytes())
        return {};
    const auto memory = range(texture.storage);
    if (memory.bytes >= layout.size_bytes())
        return {};
    if (memory.bytes < logical)
        throw std::invalid_argument("A8 backing ends before the last texel");

    const auto& mip = layout.mips().front();
    auto spec = layout.spec();
    // The upload copies one physical plane. Keep the sampling properties of
    // its alias, including a one-layer array view, on the padded allocation.
    spec.type = tex::TextureType::d2;
    spec.linear_import->offset = 0;
    auto staging = tex::TextureLayout::create(spec).subview(spec.format, {
        .type = layout.spec().type, .min_lod_clamp = layout.min_lod_clamp(), .swizzle = layout.swizzle()});
    Blit copy{.source = {texture.storage.buffer, texture.storage.offset + mip.offset, logical - mip.offset},
              .destination = {allocate(staging.size_bytes())},
              .row_bytes = mip.width, .rows = mip.height,
              .source_pitch = mip.row_pitch, .destination_pitch = mip.row_pitch, .byte_granular = true};
    texture.storage = copy.destination;
    texture.layout = std::move(staging);
    return copy;
}

RenderPipeline DirectRenderEngine::create_render_pipeline(const PipelineDescriptor& descriptor)
{
    return create_render_pipeline(descriptor, {});
}

// Metal's rules for a blend that reads the second source, and its words. Output 1 carries
// [[color(0), index(1)]] only while attachment 0 is the one colour attachment, and the blender
// must not wait for an output the function never writes. The translator sees no blend state.
static void check_second_source(const PipelineDescriptor& descriptor, const gfx::DirectGraphicsPipeline& shaders,
                                std::span<const gfx_extended_output> blended)
{
    if (!shaders.has_fragment() || descriptor.blend.logic_operation != rop::LogicOperation::Disabled)
        return;
    const auto& formats = descriptor.formats.color_formats;
    for (unsigned i = 0; i < formats.size(); ++i) {
        // (The compiler checks the output of a blend the fragment stage does itself.)
        if (!formats[i] || !rop::reads_second_source(descriptor.blend.attachments[i]))
            continue;
        if (i)
            throw std::invalid_argument("color render target(" + std::to_string(i) +
                ") is using a Source1 blend factor, which can only be used for render target 0");
        if (std::ranges::count_if(formats, [](uint32_t format) { return format != 0; }) > 1)
            throw std::invalid_argument("Dual source blending is used in combination with multiple render targets");
        if (!blended[i].blends && !shaders.program(gfx::Program::Fragment).second_output)
            throw std::invalid_argument("Fragment shader does not write to render target color(0), index(1) "
                                        "that is required for blending");
    }
}

// The blends of extended-range attachments the blender cannot do: it neither clamps its result nor, for MTL 555,
// the destination. The fragment stage does those, and the blender only writes (gfx_air_stage.extended).
static void blend_in_shader(gfx::Options& formats, rop::BlendState& blend)
{
    bool any = false;
    for (unsigned i = 0; i < formats.extended.size(); ++i) {
        auto& out = formats.extended[i];
        auto& b = blend.attachments[i];
        if (!out.range || !b.blending_enabled || !b.write_mask)
            continue;
        if (rop::blend_stays_in_range(b, out.range == GFX_RANGE_SPLIT)) {
            // On 555 only a plain replacement can export the wider highlight.
            // A source-only product still clamps its input before the ROP scales it.
            if (out.range == GFX_RANGE_SPLIT && (b.write_mask & 7) &&
                b.source_rgb_blend_factor != rop::BlendFactor::One &&
                b.source_rgb_blend_factor != rop::BlendFactor::Unspecialized)
                out.range = GFX_RANGE_ENCODED;
            continue;
        }
        out = {.range = out.range, .blends = 1,
               .rgb_operation = uint8_t(b.rgb_blend_operation), .alpha_operation = uint8_t(b.alpha_blend_operation),
               .source_rgb = uint8_t(b.source_rgb_blend_factor), .destination_rgb = uint8_t(b.destination_rgb_blend_factor),
               .source_alpha = uint8_t(b.source_alpha_blend_factor), .destination_alpha = uint8_t(b.destination_alpha_blend_factor)};
        b.blending_enabled = false;
        any = true;
    }
    if (!any)
        return;
    formats.export_flags = formats.samples | (blend.alpha_to_coverage ? GFX_EXPORT_COVERAGE : 0) |
                           (blend.alpha_to_one ? GFX_EXPORT_ALPHA_ONE : 0);
    blend.alpha_to_coverage = blend.alpha_to_one = false;
}

RenderPipeline DirectRenderEngine::create_render_pipeline(const PipelineDescriptor& descriptor,
                                                           const DirectShaderArchiveAccess& archive)
{
    if (descriptor.formats.rasterizer_discard && !descriptor.fragment.bytes.empty()) {
        // Nothing reaches the fragment function of a pipeline that does not rasterize.
        auto vertex_only = descriptor;
        vertex_only.fragment = {};
        vertex_only.fragment_constants = {};
        vertex_only.fragment_links = {};
        return create_render_pipeline(vertex_only, archive);
    }
    auto formats = descriptor.formats;
    auto blend = descriptor.blend;
    // A logic operation replaces blending on every attachment (OpenGL; Turnip's tu6_emit_blend).
    if (blend.logic_operation != rop::LogicOperation::Disabled)
        for (auto& attachment : blend.attachments)
            attachment.blending_enabled = false;
    if (!descriptor.fragment.bytes.empty())
        blend_in_shader(formats, blend);
    CacheKey key;
    key.stage(descriptor.vertex, descriptor.vertex_constants, descriptor.vertex_links);
    key.stage(descriptor.fragment, descriptor.fragment_constants, descriptor.fragment_links);
    for (const auto format : descriptor.formats.color_formats)
        key.word(format);
    key.word(descriptor.formats.depth_format);
    key.word(descriptor.formats.samples);
    // An amplified pipeline's variant per count is its own program.
    key.word(descriptor.formats.amplification_max);
    key.word(descriptor.formats.amplification_count);
    // A post-tessellation function's programs hold its tessellation state and vertex layout.
    if (const auto& tess = descriptor.formats.tessellation; tess != gfx::Tessellation{}) {
        for (const auto word : {tess.max_factor, tess.partition_mode, tess.factor_step_function, tess.output_winding,
                                tess.control_point_index_type, uint32_t(tess.factor_scale)})
            key.word(word);
        for (const auto& attribute : tess.attributes)
            for (const auto word : {attribute.format, attribute.offset, attribute.buffer})
                key.word(word);
        for (const auto& buffer : tess.buffers)
            for (const auto word : {buffer.stride, buffer.step_function, buffer.step_rate})
                key.word(word);
    }
    for (const auto& output : formats.extended) {
        const auto words = std::bit_cast<std::array<uint32_t, 2>>(output);
        key.word(words[0]);
        key.word(words[1]);
    }
    key.word(formats.export_flags);
    key.word(formats.rasterizer_discard);
    if (formats.point_coord_lower_left)
        key.word(1);
    const auto digest = key.get(device_->memory->gpu);
    std::shared_ptr<const DirectCachedShader> archived;
    if (archive.find && !(archived = archive.find(digest)))
        throw std::runtime_error("Direct render binary archive miss");

    const auto compile = [&] {
        const Specialization specialization(descriptor);
        auto vertex = descriptor.vertex, fragment = descriptor.fragment;
        vertex.constants = descriptor.vertex_constants;
        fragment.constants = descriptor.fragment_constants;
        return gfx::DirectGraphicsPipeline::compile(vertex, fragment, formats);
    };
    auto compiled = cached_pipeline(*device_, digest, false, compile, std::move(archived));
    check_second_source(descriptor, *compiled.pipeline, formats.extended);
    // Its imageblock's words are written as they are (gfx_air_stage.imageblock_bytes).
    for (unsigned i = 0; i < formats.color_formats.size(); ++i)
        if (const auto format = gfx_imageblock_format(compiled.pipeline->imageblock().bytes, i)) {
            const auto slot = formats.color_formats.size() - 1 - i;
            formats.color_formats[slot] = format;
            blend.attachments[slot] = {};
        }
    // Apple's GL renderer captures transform feedback with such a pipeline and then a kernel of its own, whose
    // stage input this device does not have. Refused here, it does the whole capture on the CPU (16 of 16
    // vertices on the tablet, none with only this half on the GPU).
    if (formats.rasterizer_discard && compiled.pipeline->negative_one_to_one())
        throw std::invalid_argument("unsupported Direct render pipeline feature: rasterizationEnabled=NO of a GL function");
    if (archive.recorded) {
        // A live pipeline outlasts its artifact in the bounded memory cache, so the artifact is asked for again.
        RenderCacheScope scope(device_->shader_cache, digest);
        compile();
        scope.publish();
        *archive.recorded = {digest, device_->shader_cache.load(digest)};
        if (!archive.recorded->shader)
            throw std::runtime_error("Direct render binary archive artifact could not be cached");
    }
    return RenderPipeline(std::make_shared<Pipeline>(Pipeline{
        std::move(compiled.pipeline), std::move(compiled.programs), digest, formats,
        descriptor.attributes, descriptor.layouts,
        blend, descriptor.stencil_format,
        std::string(descriptor.vertex.entry), std::string(descriptor.fragment.entry),
    }));
}

PipelineCacheStats DirectRenderEngine::cache_stats() const
{
    return device_->pipelines.stats();
}

PipelineCacheStats DirectRenderEngine::try_cache_stats() const
{
    return device_->pipelines.stats(true);
}

RenderCommands DirectRenderEngine::encode(const RenderEncoder& encoder)
{
    return encode_pass(encoder);
}

// One capture-local pass dump: the caller's original pass state, before the
// staging passes rewrite the backing surfaces. Emitted at encode time for
// frames armed after the detecting submit.
uint64_t DirectRenderEngine::trace_pass(const RenderPass& pass, Mode mode, std::span<const Draw> draws,
                                        const RuntimeTrace::PassOptions& options, const char* why)
{
    if (!options.text && !options.images)
        return 0;
    const uint64_t pass_id = trace_.next_pass_id();
    if (!options.details)
        return pass_id;
    const std::string prefix = "pass=" + std::to_string(pass_id);

    char head[192];
    std::snprintf(head, sizeof(head), "%s size=%ux%u mode=%s draws=%zu samples=%u layers=%u why=%s",
                  prefix.c_str(), pass.width, pass.height, mode_name(mode), draws.size(),
                  pass.samples, pass.layers, why && *why ? why : "-");
    trace_.emit(head);

    const auto identity = [this](const Surface& surface) {
        char line[112];
        const auto& buffer = surface.storage.buffer;
        if (!buffer)
            std::snprintf(line, sizeof(line), "absent");
        else if (const auto tag = buffer.allocation_->tag)
            std::snprintf(line, sizeof(line), "iosurface=%llu", (unsigned long long)tag);
        else
            std::snprintf(line, sizeof(line), "iova=0x%llx bytes=%llu",
                          (unsigned long long)(buffer.gpu_address() + surface.storage.offset),
                          (unsigned long long)(surface.storage.length
                                                   ? surface.storage.length
                                                   : buffer.size()));
        return std::string(line);
    };
    const auto attachment = [&](const Attachment& attachment, unsigned slot) {
        char line[256];
        std::snprintf(line, sizeof(line), "%s att=%u format=%d load=%s store=%s backing=%s",
                      prefix.c_str(), slot, int(attachment.format), load_name(attachment.load),
                      store_name(attachment.store), identity(attachment.backing).c_str());
        trace_.emit(line);
    };
    for (unsigned i = 0; i < pass.colors.size(); ++i)
        if (pass.colors[i])
            attachment(*pass.colors[i], i);
    if (pass.depth)
        attachment(*pass.depth, 8);
    if (pass.stencil)
        attachment(*pass.stencil, 9);

    char area[128];
    if (pass.render_area)
        std::snprintf(area, sizeof(area), "%s render_area=%u,%u %ux%u", prefix.c_str(),
                      pass.render_area->x, pass.render_area->y, pass.render_area->width,
                      pass.render_area->height);
    else
        std::snprintf(area, sizeof(area), "%s render_area=unset", prefix.c_str());
    trace_.emit(area);

    // The union is over the draws' viewports (an unset viewport is the full
    // pass, as rop_state treats it); it diverges from render_area exactly
    // when a draw moves inside a smaller area.
    double x0 = 0, y0 = 0, x1 = double(pass.width), y1 = double(pass.height);
    bool seeded = draws.empty();
    for (const auto& draw : draws) {
        const auto viewport = draw.state.viewport.value_or(
            rop::Viewport{0, 0, double(pass.width), double(pass.height)});
        if (!seeded) {
            x0 = viewport.origin_x;
            y0 = viewport.origin_y;
            x1 = viewport.origin_x + viewport.width;
            y1 = viewport.origin_y + viewport.height;
            seeded = true;
        }
        x0 = std::min(x0, viewport.origin_x);
        y0 = std::min(y0, viewport.origin_y);
        x1 = std::max(x1, viewport.origin_x + viewport.width);
        y1 = std::max(y1, viewport.origin_y + viewport.height);
    }
    char union_line[128];
    std::snprintf(union_line, sizeof(union_line), "%s vp-union=%d,%d %dx%d", prefix.c_str(),
                  int(std::floor(x0)), int(std::floor(y0)), int(std::ceil(x1 - x0)),
                  int(std::ceil(y1 - y0)));
    trace_.emit(union_line);

    constexpr size_t kListLimit = 8;
    const size_t shown = std::min(draws.size(), kListLimit);
    for (size_t i = 0; i < shown; ++i) {
        const auto viewport = draws[i].state.viewport.value_or(
            rop::Viewport{0, 0, double(pass.width), double(pass.height)});
        const auto scissor = draws[i].state.scissor.value_or(
            rop::ScissorRect{0, 0, int32_t(pass.width), int32_t(pass.height)});
        char line[224];
        std::snprintf(line, sizeof(line), "%s draw=%zu vp=%.2f,%.2f %.2fx%.2f sc=%d,%d %dx%d",
                      prefix.c_str(), i, viewport.origin_x, viewport.origin_y,
                      viewport.width, viewport.height, scissor.x, scissor.y, scissor.width,
                      scissor.height);
        trace_.emit(line);
    }
    if (draws.size() > shown)
        trace_.emit(prefix + " +" + std::to_string(draws.size() - shown) + " more");
    return pass_id;
}

std::unique_ptr<detail::ImageCapturePlan> DirectRenderEngine::build_image_capture_plan(
    const detail::Commands& commands, const RenderPass& pass,
    std::span<const Draw> original_draws, std::span<const Draw> draws,
    Mode mode, uint64_t pass_id) const
{
    const bool has_filter = trace_.has_match();
    std::vector<bool> matched(draws.size(), !has_filter);
    bool any_match = !has_filter;
    if (has_filter) {
        for (size_t i = 0; i < draws.size(); ++i) {
            const auto& pipe = commands.pipeline(draws[i].pipeline);
            if (trace_.matches_pattern(pipe.vertex_name, pipe.fragment_name)) {
                matched[i] = true;
                any_match = true;
            }
        }
        if (!any_match)
            return nullptr;
    }

    auto plan = std::make_unique<detail::ImageCapturePlan>();
    plan->pass_id = pass_id;
    plan->mode = mode;
    plan->width = pass.width;
    plan->height = pass.height;
    plan->samples = pass.samples;
    plan->layers = pass.layers;
    plan->draw_count = uint32_t(draws.size());
    plan->render_area = pass.render_area;
    plan->pipelines = format_draw_pipelines(commands, draws, 1024);

    // Scissor union and distinct scissor count (Metal's damage rectangle).
    if (draws.empty()) {
        if (pass.render_area)
            plan->scissor_union = {int32_t(pass.render_area->x), int32_t(pass.render_area->y),
                                   int32_t(pass.render_area->width), int32_t(pass.render_area->height)};
        else
            plan->scissor_union = {0, 0, int32_t(pass.width), int32_t(pass.height)};
        plan->distinct_scissors = 1;
        plan->vp_x = plan->scissor_union.x;
        plan->vp_y = plan->scissor_union.y;
        plan->vp_w = plan->scissor_union.width;
        plan->vp_h = plan->scissor_union.height;
    } else {
        int32_t sx0 = int32_t(pass.width), sy0 = int32_t(pass.height), sx1 = 0, sy1 = 0;
        std::set<std::array<int32_t, 4>> uniq_sc;
        double vx0 = 0, vy0 = 0, vx1 = double(pass.width), vy1 = double(pass.height);
        bool vp_seeded = false;
        for (const auto& draw : draws) {
            const auto sc = draw.state.scissor.value_or(
                rop::ScissorRect{0, 0, int32_t(pass.width), int32_t(pass.height)});
            const int32_t x0 = std::clamp(sc.x, int32_t(0), int32_t(pass.width));
            const int32_t y0 = std::clamp(sc.y, int32_t(0), int32_t(pass.height));
            const int64_t r64 = int64_t(sc.x) + int64_t(sc.width);
            const int64_t b64 = int64_t(sc.y) + int64_t(sc.height);
            const int32_t x1 = int32_t(std::clamp(r64, int64_t(x0), int64_t(pass.width)));
            const int32_t y1 = int32_t(std::clamp(b64, int64_t(y0), int64_t(pass.height)));
            uniq_sc.insert({x0, y0, x1 - x0, y1 - y0});
            sx0 = std::min(sx0, x0);
            sy0 = std::min(sy0, y0);
            sx1 = std::max(sx1, x1);
            sy1 = std::max(sy1, y1);

            const auto vp = draw.state.viewport.value_or(
                rop::Viewport{0, 0, double(pass.width), double(pass.height)});
            if (!vp_seeded) {
                vx0 = vp.origin_x;
                vy0 = vp.origin_y;
                vx1 = vp.origin_x + vp.width;
                vy1 = vp.origin_y + vp.height;
                vp_seeded = true;
            } else {
                vx0 = std::min(vx0, vp.origin_x);
                vy0 = std::min(vy0, vp.origin_y);
                vx1 = std::max(vx1, vp.origin_x + vp.width);
                vy1 = std::max(vy1, vp.origin_y + vp.height);
            }
        }
        if (sx1 < sx0) sx0 = sx1 = 0;
        if (sy1 < sy0) sy0 = sy1 = 0;
        plan->scissor_union = {sx0, sy0, sx1 - sx0, sy1 - sy0};
        plan->distinct_scissors = uint32_t(uniq_sc.size());
        plan->vp_x = int32_t(std::floor(vx0));
        plan->vp_y = int32_t(std::floor(vy0));
        plan->vp_w = int32_t(std::ceil(vx1 - vx0));
        plan->vp_h = int32_t(std::ceil(vy1 - vy0));
    }

    // Color0 attachment state (caller's original surface before stage_edges).
    using namespace tiler::pass_detail;
    if (!pass.colors[0]) {
        plan->color0.present = false;
        plan->color0.skip_reason = "no_color0";
    } else {
        const auto& att = *pass.colors[0];
        plan->color0.present = true;
        plan->color0.format = att.format;
        plan->color0.load = att.load;
        plan->color0.store = att.store;
        if (pass.samples > 1 && resolves(att.store) && att.resolve.storage.buffer) {
            plan->color0.surface = att.resolve;
            plan->color0.is_resolve = true;
            plan->color0.readable = true;
        } else if (pass.samples > 1) {
            plan->color0.skip_reason = "msaa_unresolved";
        } else if (!att.backing.storage.buffer) {
            plan->color0.skip_reason = "memoryless";
        } else if (mode == Mode::Gmem && !stores(att.store)) {
            plan->color0.skip_reason = "gmem_dontcare";
        } else {
            plan->color0.surface = att.backing;
            plan->color0.readable = true;
        }
        if (plan->color0.surface.storage.buffer && plan->color0.surface.storage.buffer.allocation_) {
            plan->color0.iosurface_id = plan->color0.surface.storage.buffer.allocation_->tag;
            plan->color0.bo_handle = plan->color0.surface.storage.buffer.allocation_->handle;
        }
    }

    // Collect bound sampled textures, prioritizing directly-matched draws first.
    std::set<ImageTextureKey> seen_in_pass;
    auto add_texture = [&](std::string slot_label, const SampledTexture& tex, uint64_t fallback_iosurface) {
        if (!tex.storage.buffer || !tex.storage.buffer.allocation_)
            return;
        const auto& spec = tex.layout.spec();
        const auto& info = tex::format_info(spec.format);
        const uint32_t level = spec.mip_levels ? std::min(tex.view.base_mip, spec.mip_levels - 1) : 0u;
        const auto& mip = tex.layout.mips()[level];
        const bool is_3d = spec.type == tex::TextureType::d3;
        const uint32_t max_layers = is_3d ? mip.depth : spec.layers;
        const uint32_t layer = max_layers ? std::min(tex.view.base_layer, max_layers - 1) : 0u;
        const auto sub = tex.layout.subresource(level, layer);
        const uint64_t bo_handle = tex.storage.buffer.allocation_->handle;
        const uint64_t iosurface_id = tex.storage.buffer.allocation_->tag
                                          ? tex.storage.buffer.allocation_->tag
                                          : fallback_iosurface;
        const uint64_t total_offset = tex.storage.buffer.offset_ + tex.storage.offset + sub.offset;
        const ImageTextureKey key{bo_handle, iosurface_id, total_offset,
                                  mip.width, mip.height, info.metal, level, layer};
        if (!seen_in_pass.insert(key).second)
            return;
        detail::CapturedTexture item{
            .slot = std::move(slot_label),
            .texture = tex,
            .iosurface_id = iosurface_id,
            .bo_handle = bo_handle,
            .offset = total_offset,
            .width = mip.width,
            .height = mip.height,
            .mip = level,
            .layer = layer,
            .row_pitch = sub.row_pitch,
            .metal_format = info.metal,
            .mode = mip.mode,
            .overlaps_color0 = false,
            .blocked = info.blocked(),
            .msaa = spec.samples > 1,
            .buffer_type = spec.type == tex::TextureType::buffer,
        };
        if (plan->color0.readable && plan->color0.surface.storage.buffer && !item.buffer_type) {
            item.overlaps_color0 = overlaps_texture(tex, range(plan->color0.surface.storage)) ||
                (plan->color0.surface.flags && overlaps_texture(tex, range(plan->color0.surface.flags->storage)));
        }
        plan->textures.push_back(std::move(item));
    };

    for (int priority = 0; priority < 2; ++priority) {
        const bool want_matched = (priority == 0);
        for (size_t i = 0; i < draws.size(); ++i) {
            if (matched[i] != want_matched)
                continue;
            const auto& draw = draws[i];
            const auto& pipe = commands.pipeline(draw.pipeline);
            const auto mask = pipe.shaders->texture_mask();
            for (unsigned stage : {1u, 0u}) { // fragment first, then vertex
                const char* prefix = stage ? "fs" : "vs";
                const auto& res = stage ? *draw.fragment : *draw.vertex;
                const auto* orig_res = (i < original_draws.size())
                                           ? (stage ? original_draws[i].fragment : original_draws[i].vertex)
                                           : nullptr;
                for (size_t slot = 0; slot < res.textures.size(); ++slot) {
                    if (!((mask[stage] >> (2 * slot)) & 3) || !res.textures[slot])
                        continue;
                    const auto* tex = std::get_if<SampledTexture>(res.textures[slot]);
                    if (!tex)
                        continue;
                    uint64_t fallback_tag = 0;
                    if (orig_res && orig_res->textures[slot]) {
                        if (const auto* orig_tex = std::get_if<SampledTexture>(orig_res->textures[slot]);
                            orig_tex && orig_tex->storage.buffer && orig_tex->storage.buffer.allocation_)
                            fallback_tag = orig_tex->storage.buffer.allocation_->tag;
                    }
                    add_texture(std::string(prefix) + std::to_string(slot), *tex, fallback_tag);
                }
                if (res.indirect && !res.indirect->images.empty()) {
                    const auto prog = stage ? gfx::Program::Fragment : gfx::Program::RenderingVertex;
                    bool uses_indirect = false;
                    for (const auto& r : pipe.shaders->resources(prog)) {
                        if (r.kind == GFX_IMAGE_HEAP || r.kind == GFX_IMAGE_IDS) {
                            uses_indirect = true;
                            break;
                        }
                    }
                    if (uses_indirect) {
                        for (size_t k = 0; k < res.indirect->images.size(); ++k)
                            add_texture(std::string(prefix) + "_ind" + std::to_string(k),
                                        res.indirect->images[k].texture, 0);
                    }
                }
            }
        }
    }
    return plan;
}

bool DirectRenderEngine::copy_ubwc_to_linear_locked(Surface image, uint32_t width, uint32_t height,
                                                    tex::Format format, std::vector<std::byte>& out,
                                                    std::vector<PendingSubmission>& retired)
{
    if (device_->lost || !image.storage.buffer || !image.tiled || !image.flags ||
        !image.flags->storage.buffer || !width || !height)
        return false;
    const auto& info = tex::format_info(format);
    if (!tex::ubwc_transfer_format(info) || info.blocked())
        return false;
    const uint64_t row_bytes = uint64_t(width) * info.bytes;
    if (row_bytes > UINT32_MAX - 63)
        return false;
    const uint32_t pitch = uint32_t((row_bytes + 63) & ~63ull);
    const auto staging = allocate(uint64_t(pitch) * height);
    image.layer_stride = 0;
    image.flags->layer_stride = 0;
    const Surface linear_plane{{staging}, pitch};
    const tiler::Rect rect{0, 0, width, height};
    const auto gmem = device_->memory->gpu.gmem_bytes;
    const auto stream = sysmem::copy_color(native_surface(image), rect,
                                           native_surface(linear_plane), rect,
                                           width, height, info,
                                           gmem ? gmem : sysmem::native_gmem_capacity);
    if (stream.error != sysmem::BuildError::None)
        return false;
    auto commands = std::make_shared<Commands>();
    commands->device = device_;
    auto& chunk = commands->chunks.emplace_back();
    merge_access(chunk.accesses, commands->access(image.storage, read));
    merge_access(chunk.accesses, commands->access(image.flags->storage, read));
    merge_access(chunk.accesses, commands->access(linear_plane.storage, write));
    device_->finish_copy_chunk(*commands, chunk, stream.words);
    device_->execute(commands, retired);
    out.resize(size_t(row_bytes * height));
    const auto src = staging.contents();
    for (uint32_t y = 0; y < height; ++y)
        std::memcpy(out.data() + uint64_t(y) * row_bytes, src.data() + uint64_t(y) * pitch, size_t(row_bytes));
    return true;
}

bool DirectRenderEngine::readback_surface_locked(const Surface& surface, uint32_t width, uint32_t height,
                                                 tex::Format format, std::vector<std::byte>& out,
                                                 std::string& reason, std::vector<PendingSubmission>& retired)
{
    if (!surface.storage.buffer || !width || !height) {
        reason = "empty";
        return false;
    }
    const auto& info = tex::format_info(format);
    if (info.blocked()) {
        reason = "blocked";
        return false;
    }
    const uint64_t row_bytes = uint64_t(width) * info.bytes;
    const uint64_t total_bytes = row_bytes * height;
    if (surface.flags) {
        if (device_->lost) {
            reason = "device_lost";
            return false;
        }
        if (!surface.tiled || !tex::ubwc_transfer_format(info)) {
            reason = "unsupported_ubwc";
            return false;
        }
        if (!copy_ubwc_to_linear_locked(surface, width, height, format, out, retired)) {
            reason = "ubwc_copy_failed";
            return false;
        }
        return true;
    }
    const auto span = surface.storage.buffer.contents();
    if (span.empty() || surface.storage.offset > span.size()) {
        reason = "no_cpu_map";
        return false;
    }
    const uint64_t avail = span.size() - surface.storage.offset;
    const uint32_t pitch = surface.row_pitch ? surface.row_pitch : uint32_t(row_bytes);
    if (!surface.tiled) {
        if (pitch < row_bytes ||
            (height > 1 && uint64_t(height - 1) > avail / pitch) ||
            row_bytes > avail - uint64_t(height - 1) * pitch) {
            reason = "short_backing";
            return false;
        }
        out.resize(size_t(total_bytes));
        const std::byte* base = span.data() + surface.storage.offset;
        for (uint32_t y = 0; y < height; ++y)
            // out is a std::vector (ordinary); the surface storage can be an imported Device mapping.
            copy_from_mapped(out.data() + uint64_t(y) * row_bytes, base + uint64_t(y) * pitch, size_t(row_bytes));
        return true;
    }
    const uint32_t tile_h = info.bytes == 1 ? 32u : 16u;
    const uint64_t aligned_h = (uint64_t(height) + tile_h - 1) & ~uint64_t(tile_h - 1);
    if (!pitch || pitch < row_bytes || aligned_h > avail / pitch) {
        reason = "short_tiled_backing";
        return false;
    }
    out.resize(size_t(total_bytes));
    tex::Transfer transfer{};
    transfer.main = {format, 0, 0, avail, pitch, true, 0, 0, 0, 0, width, height};
    transfer.aspect = tex::Aspect::all;
    transfer.x = 0;
    transfer.y = 0;
    transfer.columns = width;
    transfer.rows = height;
    transfer.images = 1;
    transfer.row_bytes = uint32_t(row_bytes);
    transfer.pitch = row_bytes;
    transfer.image_pitch = total_bytes;
    transfer.size = total_bytes;
    transfer.samples = 1;
    transfer.copy(span.data() + surface.storage.offset, out.data(), false);
    return true;
}

bool DirectRenderEngine::readback_sampled_texture_locked(const SampledTexture& tex,
                                                         std::vector<std::byte>& out,
                                                         std::string& reason, std::vector<PendingSubmission>& retired)
{
    if (!tex.storage.buffer) {
        reason = "empty";
        return false;
    }
    const auto& spec = tex.layout.spec();
    if (spec.type == tex::TextureType::buffer) {
        reason = "buffer";
        return false;
    }
    if (spec.samples > 1) {
        reason = "msaa";
        return false;
    }
    const auto& info = tex::format_info(spec.format);
    if (info.blocked()) {
        reason = "blocked";
        return false;
    }
    if (tex.view.base_mip >= spec.mip_levels) {
        reason = "bad_mip";
        return false;
    }
    const uint32_t level = tex.view.base_mip;
    const auto& mip = tex.layout.mips()[level];
    const bool is_3d = spec.type == tex::TextureType::d3;
    const uint32_t max_layers = is_3d ? mip.depth : spec.layers;
    if (tex.view.base_layer >= max_layers) {
        reason = "bad_layer";
        return false;
    }
    const auto sub = tex.layout.subresource(level, tex.view.base_layer);
    const uint64_t bo_bytes = tex.storage.buffer.size();
    if (tex.storage.offset > bo_bytes || sub.offset > bo_bytes - tex.storage.offset) {
        reason = "offset_oob";
        return false;
    }
    const uint64_t data_off = tex.storage.offset + sub.offset;
    const uint64_t data_len = std::min(sub.bytes, bo_bytes - data_off);
    Surface surf;
    surf.storage = {tex.storage.buffer, data_off, data_len};
    surf.row_pitch = sub.row_pitch;
    surf.layer_stride = 0;
    surf.tiled = mip.mode != tex::LayoutMode::linear;
    if (sub.flag_bytes) {
        if (sub.flag_offset > bo_bytes - tex.storage.offset) {
            reason = "flag_oob";
            return false;
        }
        const uint64_t flag_off = tex.storage.offset + sub.flag_offset;
        const uint64_t flag_len = std::min(sub.flag_bytes, bo_bytes - flag_off);
        surf.flags = SurfaceFlags{
            .storage = {tex.storage.buffer, flag_off, flag_len},
            .row_pitch = sub.flag_pitch,
            .layer_stride = 0,
        };
    }
    return readback_surface_locked(surf, mip.width, mip.height, spec.format, out, reason, retired);
}

void DirectRenderEngine::snapshot_feedback_textures_locked(detail::ImageCapturePlan& plan,
                                                            std::vector<PendingSubmission>& retired)
{
    for (auto& tex : plan.textures) {
        tex.pre_pass_pixels.clear();
        tex.pre_pass_ready = false;
        if (!tex.overlaps_color0 || tex.blocked || tex.msaa || tex.buffer_type)
            continue;
        const ImageTextureKey key{tex.bo_handle, tex.iosurface_id, tex.offset,
                                  tex.width, tex.height, tex.metal_format, tex.mip, tex.layer};
        if (trace_.find_dumped_texture(key))
            continue;
        std::string reason;
        if (readback_sampled_texture_locked(tex.texture, tex.pre_pass_pixels, reason, retired))
            tex.pre_pass_ready = true;
    }
}

void DirectRenderEngine::capture_pass_images_locked(detail::ImageCapturePlan& plan,
                                                     std::vector<PendingSubmission>& retired)
{
    uint64_t cap_id = 0;
    if (!trace_.begin_image_pass(cap_id))
        return;

    const pid_t pid = getpid();
    const std::string proc = trace_.image_process_tag();
    const std::string wall_time = RuntimeTrace::format_wall_time_us(trace_.wall_us());

    auto make_id = [](uint64_t iosurface_id, uint64_t bo_handle) {
        if (iosurface_id)
            return "iosurf" + std::to_string(iosurface_id);
        return "bo" + std::to_string(bo_handle);
    };

    // 1. Post-pass color0 dump (linear layout, 64-byte PIMG0001 header).
    uint32_t color0_metal_fmt = 0;
    std::string color0_fmt_str = "none(0)";
    std::string color0_load = "none";
    std::string color0_store = "none";
    std::string color0_id = "none";
    std::string color0_layout = "none";
    uint32_t color0_pitch = 0;
    std::string color0_file = "none";

    if (plan.color0.present) {
        color0_metal_fmt = rop::to_metal(plan.color0.format);
        color0_fmt_str = std::string(metal_format_name(color0_metal_fmt)) +
                         "(" + std::to_string(color0_metal_fmt) + ")";
        color0_load = load_name(plan.color0.load);
        color0_store = store_name(plan.color0.store);
        if (!plan.color0.readable) {
            color0_file = std::string("none(") + (plan.color0.skip_reason ? plan.color0.skip_reason : "unreadable") + ")";
        } else {
            color0_id = make_id(plan.color0.iosurface_id, plan.color0.bo_handle);
            color0_layout = surface_layout_name(plan.color0.surface);
            color0_pitch = plan.color0.surface.row_pitch;
            const auto& info = tex::metal_format_info(color0_metal_fmt);
            std::vector<std::byte> pixels;
            std::string reason;
            if (readback_surface_locked(plan.color0.surface, plan.width, plan.height, info.format, pixels, reason, retired)) {
                ImageFileHeader hdr{};
                std::memcpy(hdr.magic, "PIMG0001", 8);
                hdr.header_bytes = sizeof(hdr);
                hdr.width = plan.width;
                hdr.height = plan.height;
                hdr.row_bytes = plan.width * info.bytes;
                hdr.metal_format = color0_metal_fmt;
                hdr.bytes_per_pixel = info.bytes;
                hdr.src_row_pitch = plan.color0.surface.row_pitch;
                hdr.flags = (plan.color0.surface.tiled ? kImageFlagTiled : 0u) |
                            (plan.color0.surface.flags ? kImageFlagUbwc : 0u) |
                            (plan.color0.is_resolve ? kImageFlagResolve : 0u);
                hdr.iosurface_id = plan.color0.iosurface_id;
                hdr.pass_id = plan.pass_id;
                hdr.bo_handle = plan.color0.bo_handle;
                char fname[96];
                std::snprintf(fname, sizeof(fname), "p%d_c%llu_pass%04llu_color0.pimg",
                              int(pid), (unsigned long long)cap_id, (unsigned long long)plan.pass_id);
                color0_file = trace_.write_image_file(fname, hdr, pixels, nullptr);
            } else {
                color0_file = "skip(" + reason + ")";
            }
        }
    } else {
        color0_file = "none(no_color0)";
    }

    // 2. Bound sampled textures (written once each per capture).
    std::string textures_str;
    for (auto& tex : plan.textures) {
        const ImageTextureKey key{tex.bo_handle, tex.iosurface_id, tex.offset,
                                  tex.width, tex.height, tex.metal_format, tex.mip, tex.layer};
        const std::string tex_id = make_id(tex.iosurface_id, tex.bo_handle);
        std::string tex_file;
        if (auto existing = trace_.find_dumped_texture(key)) {
            tex_file = *existing;
        } else if (tex.buffer_type) {
            tex_file = "skip(buffer)";
        } else if (tex.msaa) {
            tex_file = "skip(msaa)";
        } else if (tex.blocked) {
            tex_file = "skip(blocked)";
        } else {
            std::vector<std::byte> pixels;
            std::string reason;
            bool ok = false;
            if (tex.pre_pass_ready) {
                pixels = std::move(tex.pre_pass_pixels);
                tex.pre_pass_ready = false;
                ok = true;
            } else {
                ok = readback_sampled_texture_locked(tex.texture, pixels, reason, retired);
            }
            if (ok) {
                const auto& info = tex::metal_format_info(tex.metal_format);
                ImageFileHeader hdr{};
                std::memcpy(hdr.magic, "PIMG0001", 8);
                hdr.header_bytes = sizeof(hdr);
                hdr.width = tex.width;
                hdr.height = tex.height;
                hdr.row_bytes = tex.width * info.bytes;
                hdr.metal_format = tex.metal_format;
                hdr.bytes_per_pixel = info.bytes;
                hdr.src_row_pitch = tex.row_pitch;
                hdr.flags = kImageFlagSampledTexture |
                            (tex.mode != tex::LayoutMode::linear ? kImageFlagTiled : 0u) |
                            (tex.mode == tex::LayoutMode::ubwc ? kImageFlagUbwc : 0u) |
                            (tex.overlaps_color0 ? kImageFlagPrePassSnapshot : 0u);
                hdr.iosurface_id = tex.iosurface_id;
                hdr.pass_id = plan.pass_id;
                hdr.bo_handle = tex.bo_handle;
                std::string fname = "p" + std::to_string(int(pid)) +
                                    "_c" + std::to_string(cap_id) +
                                    "_tex_" + tex_id +
                                    "_" + std::to_string(tex.width) + "x" + std::to_string(tex.height) +
                                    "_f" + std::to_string(tex.metal_format);
                if (tex.offset)
                    fname += "_o" + to_hex(tex.offset);
                if (tex.mip)
                    fname += "_m" + std::to_string(tex.mip);
                if (tex.layer)
                    fname += "_l" + std::to_string(tex.layer);
                fname += ".pimg";
                tex_file = trace_.write_image_file(fname, hdr, pixels, &key);
            } else {
                tex_file = "skip(" + reason + ")";
            }
        }
        if (!textures_str.empty())
            textures_str += ',';
        textures_str += tex.slot + ":" + tex_id + ":" +
                        std::to_string(tex.width) + "x" + std::to_string(tex.height) + ":" +
                        std::string(metal_format_name(tex.metal_format)) + "(" +
                        std::to_string(tex.metal_format) + "):" +
                        layout_mode_name(tex.mode) + ":pitch=" + std::to_string(tex.row_pitch) +
                        ":file=" + tex_file;
    }
    if (textures_str.empty())
        textures_str = "none";

    // 3. One compact manifest line per pass.
    const auto fmt_rect = [](int32_t x, int32_t y, int32_t w, int32_t h) {
        return std::to_string(x) + "," + std::to_string(y) + "," +
               std::to_string(w) + "," + std::to_string(h);
    };
    const std::string sc_str = fmt_rect(plan.scissor_union.x, plan.scissor_union.y,
                                        plan.scissor_union.width, plan.scissor_union.height);
    const std::string ra_str = plan.render_area
                                   ? fmt_rect(int32_t(plan.render_area->x), int32_t(plan.render_area->y),
                                              int32_t(plan.render_area->width), int32_t(plan.render_area->height))
                                   : std::string("full");
    const std::string damage_str = plan.render_area ? ra_str : sc_str;
    const std::string vp_str = fmt_rect(plan.vp_x, plan.vp_y, plan.vp_w, plan.vp_h);

    std::string line = "pass=" + std::to_string(plan.pass_id) +
                       " pid=" + std::to_string(int(pid)) +
                       " proc=" + proc +
                       " cap=" + std::to_string(cap_id) +
                       " time=" + wall_time +
                       " mode=" + mode_name(plan.mode) +
                       " size=" + std::to_string(plan.width) + "x" + std::to_string(plan.height) +
                       " format=" + color0_fmt_str +
                       " load=" + color0_load +
                       " store=" + color0_store +
                       " damage=" + damage_str +
                       " render_area=" + ra_str +
                       " scissor=" + sc_str +
                       " scissors_n=" + std::to_string(plan.distinct_scissors) +
                       " vp_union=" + vp_str +
                       " draws=" + std::to_string(plan.draw_count) +
                       " color0_id=" + color0_id +
                       " color0_layout=" + color0_layout +
                       " color0_pitch=" + std::to_string(color0_pitch) +
                       " color0_file=" + color0_file +
                       " pipelines=" + plan.pipelines +
                       " textures=" + textures_str;
    trace_.emit_image_manifest_line(line);
}

namespace {

// A pass's draws with some textures replaced by staged copies. The encoder's snapshots stay as they
// are (I1): each replacement belongs to one draw, whose stage gets a snapshot of its own here, so a
// draw that shared the encoder's snapshot keeps the encoder's textures.
struct StagedDraws {
    PassArena arena;   // before draws: destroyed after them
    std::vector<Draw> draws;

    void set_texture(std::span<const Draw> input, size_t draw, RenderStage stage, size_t slot, SampledTexture texture)
    {
        if (draws.empty())
            draws.assign(input.begin(), input.end());
        if (std::exchange(at_, draw) != draw)
            own_ = {};
        auto*& own = own_[size_t(stage)];
        if (!own) {
            own = arena.make<StageResources>(input[draw].bindings(stage));
            draws[draw].bindings(stage) = own;
        }
        own->textures[slot] = arena.make<SampledResource>(std::move(texture));
    }

private:
    size_t at_ = SIZE_MAX;
    std::array<StageResources*, 2> own_{};
};

} // namespace

// The draws without the refused ones, by index in the pass. A barrier in front of a refused draw goes to the next one.
struct DirectRenderEngine::Refusals {
    std::vector<size_t> draws; // sorted
    std::string first;         // why the first found was refused

    std::vector<Draw> without(std::span<const Draw> all, uint32_t& trailing_barrier) const
    {
        std::vector<Draw> kept;
        kept.reserve(all.size() - draws.size());
        uint32_t barrier = 0;
        for (size_t i = 0, next = 0; i < all.size(); ++i) {
            if (next < draws.size() && draws[next] == i) {
                barrier |= all[i].barrier_before_scope;
                ++next;
                continue;
            }
            kept.push_back(all[i]);
            kept.back().barrier_before_scope |= std::exchange(barrier, 0u);
        }
        trailing_barrier |= barrier;
        return kept;
    }

    // `found`: indices among the draws that were kept.
    Refusals with(std::span<const size_t> found, std::string reason) const
    {
        Refusals result{draws, first.empty() ? std::move(reason) : first};
        for (size_t index : found) {
            for (size_t refused : draws) // back to its index in the pass
                index += refused <= index;
            result.draws.push_back(index);
        }
        std::ranges::sort(result.draws);
        return result;
    }
};

RenderCommands DirectRenderEngine::encode_pass(const RenderEncoder& input, bool allow_empty_elision,
                                              bool allow_color_gmem, const Refusals* refusals)
{
    // Metal has no error for a draw it cannot make sense of, and Turnip none at all: such a draw is lost and the rest
    // of its command buffer is not.
    uint32_t trailing_barrier = input.trailing_barrier_scope();
    std::vector<Draw> kept;
    if (refusals)
        kept = refusals->without(input.draws(), trailing_barrier);
    const auto input_draws = refusals ? std::span<const Draw>(kept) : input.draws();
    trace_.refresh_controls();
    const uint32_t ablate = trace_.ablate_mask();
    RenderCommands result;
    result.commands_ = std::make_shared<Commands>();
    auto& commands = *result.commands_;
    if (refusals) {
        commands.refused_draws = refusals->draws.size();
        commands.refusal = refusals->first;
    }
    commands.device = device_;
    commands.draw_count = input_draws.size();
    commands.allow_empty_elision = allow_empty_elision;
    StagedDraws staged_draws;
    const StageResources* previous[2] = {};
    bool staged_snapshot[2] = {};
    uint64_t snapshots = 0;
    for (size_t i = 0; i < input_draws.size(); ++i) {
        const auto& draw = input_draws[i];
        for (auto stage : {RenderStage::Vertex, RenderStage::Fragment}) {
            const auto& textures = draw.bindings(stage).textures;
            auto& staged = staged_snapshot[size_t(stage)];
            if (std::exchange(previous[size_t(stage)], &draw.bindings(stage)) != &draw.bindings(stage)) {
                ++snapshots;
                staged = false;
            } else if (!staged) {
                continue; // The draw before had these textures, and none of them needs an upload.
            }
            for (size_t slot = 0; slot < textures.size(); ++slot) {
                const auto* texture = textures[slot] ? std::get_if<SampledTexture>(textures[slot]) : nullptr;
                if (!texture || texture->layout.minimum_backing_bytes() == texture->layout.size_bytes())
                    continue;
                auto backing = *texture;
                if (auto upload = stage_a8(backing)) {
                    staged = true;
                    staged_draws.set_texture(input_draws, i, stage, slot, std::move(backing));
                    commands.texture_uploads.push_back(std::move(*upload));
                }
            }
        }
    }
    auto pass = input.pass();
    for (const auto& draw : input_draws)
        attach_imageblock(pass, commands.pipeline(draw.pipeline).shaders->imageblock().bytes);
    commands.width = pass.width;
    commands.height = pass.height;
    auto native = native_pass(pass);
    const auto area = tiler::pass_detail::area(native);
    if (!tiler::plan(native))
        throw std::invalid_argument("invalid direct render pass");
    if (drop_unused_memoryless(commands, pass, input_draws))
        native = native_pass(pass);
    if (const auto& rates = pass.rates; rates.texels.buffer) {
        if (pass.layers != 1 || pass.samples > ShadingRates::max_samples || !rates.width || !rates.height ||
            rates.row_pitch < rates.width || rates.row_pitch % ShadingRates::pitch_alignment ||
            uint64_t(rates.width) * ShadingRates::texel < pass.width || uint64_t(rates.height) * ShadingRates::texel < pass.height ||
            range(rates.texels).iova % ShadingRates::pitch_alignment ||
            range(rates.texels).bytes < uint64_t(rates.row_pitch) * rates.height)
            throw std::invalid_argument("shading rates do not cover the render pass");
        merge_access(commands.transfer_accesses, commands.access(rates.texels, read));
    }
    std::optional<VisibilityPlan> visibility;
    if (!input.visibility_queries().empty()) {
        const auto dst_range = range(pass.visibility_result);
        if (pass.visibility_result.buffer.contents().empty())
            throw std::invalid_argument("a sparse buffer cannot be the visibilityResultBuffer");
        VisibilityPlan plan;
        plan.queries.assign(input.visibility_queries().begin(), input.visibility_queries().end());
        for (const auto& q : plan.queries)
            if ((q.offset % 8u) != 0 || q.offset > dst_range.bytes || dst_range.bytes - q.offset < 8u)
                throw std::out_of_range("visibility result offset exceeds visibilityResultBuffer");
        plan.scratch = allocate(plan.queries.size() * sizeof(OcclusionSlot));
        merge_access(commands.transfer_accesses, commands.access(pass.visibility_result, write));
        commands.before.emplace_back([scratch = plan.scratch] {
            auto bytes = scratch.contents();
            std::memset(bytes.data(), 0, bytes.size());
        });
        commands.after.emplace_back([scratch = plan.scratch, dst = pass.visibility_result, queries = plan.queries,
                                     accumulate = pass.visibility_accumulate] {
            const auto src_bytes = scratch.contents();
            auto dst_bytes = dst.buffer.contents();
            for (size_t i = 0; i < queries.size(); ++i) {
                OcclusionSlot slot{};
                std::memcpy(&slot, src_bytes.data() + i * sizeof(OcclusionSlot), sizeof(OcclusionSlot));
                const bool boolean = queries[i].mode == VisibilityMode::Boolean;
                uint64_t value = boolean ? (slot.result != 0 ? 1ull : 0ull) : slot.result;
                // dst is the visibility result BufferView (can be a no-copy Device buffer); value and old are on our stack.
                auto* out = dst_bytes.data() + dst.offset + queries[i].offset;
                if (accumulate || queries[i].accumulate) {
                    uint64_t old = 0;
                    copy_from_mapped(&old, out, sizeof(old));
                    value = boolean ? (old | value) : old + value;
                }
                copy_to_mapped(out, &value, sizeof(value));
            }
        });
        visibility = std::move(plan);
    }
    if (!area.width || !area.height)
        return result;

    // The draw keeps its original sampler (addressing, derivatives, LOD and
    // anisotropy). Only the image presented to the sampler changes.
    auto draws = staged_draws.draws.empty() ? input_draws : std::span<const Draw>(staged_draws.draws);
    StagedDraws converted;
    for (size_t j = 0; j < draws.size(); ++j) {
        const auto& draw = draws[j];
        const auto mask = commands.pipeline(draw.pipeline).shaders->texture_mask();
        for (auto stage : {RenderStage::Vertex, RenderStage::Fragment}) {
            const auto& inputs = draw.bindings(stage);
            for (size_t i = 0; i < inputs.textures.size() && mask[size_t(stage)] >> (2 * i); ++i) {
                if (!((mask[size_t(stage)] >> (2 * i)) & 3) || !inputs.textures[i]) continue;
                const auto* image = std::get_if<SampledTexture>(inputs.textures[i]);
                if (!image || image->layout.spec().type == tex::TextureType::buffer ||
                    !tex::xr_srgb(image->layout.spec().format)) continue;
                const auto& storage = image->storage;
                const auto source = image->layout.bounded(range(storage).bytes);
                const auto linear = tex::xr_linear_layout(source);
                auto output = allocate(linear.size_bytes());
                merge_access(commands.transfer_accesses, commands.access(storage, read));
                commands.before.emplace_back([source, storage, linear, output] {
                    tex::linearize_xr(source, storage.buffer.contents().data() + storage.offset,
                                      linear, output.contents().data());
                });
                converted.set_texture(draws, j, stage, i,
                                      SampledTexture{{output}, linear, image->view, image->format_word});
            }
        }
    }
    if (!converted.draws.empty()) draws = converted.draws;
    const ScratchLease lease(*device_);
    auto& scratch = *lease;
    scratch.tables.set_targets(pass);
    const auto scans = scratch.draw_scans(draws.size());
    // Turnip's default autotuner keeps small passes in SYSMEM. This extension
    // concerns automatic single-sample color passes; depth retains its cost model.
    const bool estimate_color_traffic = allow_color_gmem && pass.mode == Mode::Automatic &&
        !pass.prefer_gmem && !pass.latency_sensitive && !pass.depth && !pass.stencil && pass.samples == 1 &&
        draws.size() >= 5;
    std::vector<size_t> refused;
    std::string refusal;
    const auto refuse = [&](size_t i, const char* reason) {
        if (refused.empty())
            refusal = reason;
        refused.push_back(i);
    };
    for (size_t i = 0; i < draws.size(); ++i) {
        const auto& draw = draws[i];
        auto last = scratch.last_draws.replace(&commands.pipeline(draw.pipeline), i);
        if (last && std::ranges::binary_search(refused, *last))
            last.reset(); // Its scan was left half done.
        try {
            inspect_draw(scans[i], scratch.tables, *device_, commands, pass, draw, ablate, estimate_color_traffic,
                         last ? &draws[*last] : nullptr, last ? &scans[*last] : nullptr);
            if (refusals) // One was refused behind its scan: find the others like it at once.
                check_rop(draw, pass, scans[i].variant ? *scans[i].variant : commands.pipeline(draw.pipeline));
        } catch (const std::invalid_argument& e) {
            refuse(i, e.what());
        } catch (const std::out_of_range& e) {
            refuse(i, e.what());
        }
    }
    const auto again = [&] {
        const auto more = (refusals ? *refusals : Refusals{}).with(refused, std::move(refusal));
        result.commands_.reset();
        return encode_pass(input, allow_empty_elision, allow_color_gmem, &more);
    };
    if (!refused.empty())
        return again();

    const auto mode = select_mode(*device_, commands, pass, native, draws, scans, ablate,
                                  estimate_color_traffic && !visibility);
    if (commands.count_coverage)
        visibility = VisibilityPlan{.scratch = device_->coverage_buffer(), .whole_pass = commands.count_coverage};
    if (mode == Mode::Sysmem) {
        // SYSMEM has no on-chip planes: a memoryless attachment renders into scratch memory.
        const auto scratch = spill_surfaces(*device_, pass);
        for_each_attachment(pass, [&](Attachment& attachment, unsigned id) {
            if (scratch[id])
                attachment.backing = *scratch[id];
        });
    }
    commands.trace_options = trace_.pass_options();
    commands.trace_pass = trace_pass(pass, mode, draws, commands.trace_options, commands.mode_reason);
    if (commands.trace_options.images_requested && commands.trace_pass)
        commands.image_capture = build_image_capture_plan(commands, input.pass(), input_draws,
                                                          draws, mode, commands.trace_pass);
    // A backing replacement changes the feedback check even if the shader
    // resources are identical. Both staging paths install a copy hook.
    const auto hooks = commands.before.size() + commands.after.size() + commands.edge_stores.size();
    stage_packed(*device_, commands, pass, draws);
    stage_edges(*device_, commands, pass, mode, draws);
    commands.attachment_backings_changed =
        hooks != commands.before.size() + commands.after.size() + commands.edge_stores.size();
    const auto staged = native_pass(pass);
    native.colors = staged.colors;
    native.depth = staged.depth;
    native.stencil = staged.stencil;
    const VisibilityPlan* plan = visibility ? &*visibility : nullptr;
    auto lrz_reason = inspect_lrz(commands, pass, native, draws, scans, commands.lrz_write_draws);
    std::optional<lrz::Layout> lrz_layout;
    if (lrz_reason == LrzReason::On) {
        lrz_layout = lrz::layout(pass.width, pass.height, pass.samples, pass.layers);
        if (!lrz_layout)
            lrz_reason = LrzReason::Layout;
    }
    try {
        ChunkAttempt attempt;
        if (lrz_layout) {
            attempt = try_chunk(*device_, scratch, commands, pass, native, mode, draws, scans, ablate,
                                plan, trailing_barrier, &*lrz_layout);
            if (!attempt.accepted)
                lrz_reason = LrzReason::Capacity;
        }
        // A split drops LRZ, so its prefix comes from the attempt without it.
        if (!attempt.accepted)
            attempt = try_chunk(*device_, scratch, commands, pass, native, mode, draws, scans, ablate, plan, trailing_barrier);
        if (!attempt.accepted) {
            // Splitting a blend-only candidate would introduce extra whole-pass
            // stores and restores that were absent from the cost comparison.
            if (commands.automatic_blend_gmem)
                throw OptionalGmemUnavailable{};
            if (draws.size() > 1) {
                if (lrz_layout)
                    lrz_reason = LrzReason::Continuation;
                split_pass(*device_, scratch, commands, pass, native, mode, draws, scans, ablate, plan,
                           trailing_barrier, attempt);
            } else {
                throw std::length_error(input_draws.empty() ?
                    "render clears exceed the PianoA830 submission capacity" :
                    "one draw exceeds the PianoA830 render submission capacity");
            }
        }
    } catch (const OptionalGmemUnavailable&) {
        result.commands_.reset();
        return encode_pass(input, allow_empty_elision, false, refusals);
    } catch (DrawRefused& e) {
        refuse(size_t(e.scan - scans.data()), e.reason.c_str());
        return again();
    }
    commands.lrz_reason = lrz_reason;
    append_edge_stores(*device_, commands);
    using namespace tiler::pass_detail;
    for (const auto& color : input.pass().colors) {
        if (!color)
            continue;
        const auto output = [&](const Surface& surface) {
            commands.colors.push_back({range(surface.storage), color->format, surface.row_pitch, surface.tiled});
        };
        if (stores(color->store))
            output(color->backing);
        if (resolves(color->store))
            output(color->resolve);
    }
    stage_preparations.fetch_add(commands.stage_preparations, std::memory_order_relaxed);
    binding_snapshots.fetch_add(snapshots, std::memory_order_relaxed);
    if (commands.automatic_blend_gmem)
        automatic_blend_gmem_passes.fetch_add(1, std::memory_order_relaxed);
    reused_stages.fetch_add(commands.reused_stages, std::memory_order_relaxed);
    if (commands.program_upload_bytes)
        program_upload_bytes.fetch_add(commands.program_upload_bytes, std::memory_order_relaxed);
    if (commands.blob_upload_bytes)
        blob_upload_bytes.fetch_add(commands.blob_upload_bytes, std::memory_order_relaxed);
    (commands.trace_options.locked ? trace_pass_locks : trace_idle_passes).fetch_add(1, std::memory_order_relaxed);
    uint64_t transient_bytes = 0;
    for (const auto& chunk : commands.chunks)
        transient_bytes += chunk.transient_bytes;
    device_->count_command_buffer_bytes(transient_bytes);
    maybe_log_encode_stats();
    return result;
}

struct DirectRenderEngine::BlitCommands {
    struct ByteCopy {
        std::shared_ptr<detail::Commands> preceding;
        std::span<const std::byte> source;
        std::span<std::byte> destination;
        uint32_t row_bytes, rows, src_pitch, dst_pitch;

        void execute() const
        {
            const auto src = reinterpret_cast<uintptr_t>(source.data());
            const auto dst = reinterpret_cast<uintptr_t>(destination.data());
            const bool alias = src <= dst ? dst - src < source.size() : src - dst < destination.size();
            // Snapshot overlapping rows before writing, including separate imports of the same host bytes.
            std::vector<std::byte> snapshot;
            if (alias) {
                // snapshot is a std::vector (ordinary); source and destination are BufferView spans, which can be
                // imported Device mappings.
                snapshot.resize(uint64_t(row_bytes) * rows);
                for (uint64_t y = 0; y < rows; ++y)
                    copy_from_mapped(snapshot.data() + y * row_bytes, source.data() + y * src_pitch, row_bytes);
                for (uint64_t y = 0; y < rows; ++y)
                    copy_to_mapped(destination.data() + y * dst_pitch, snapshot.data() + y * row_bytes, row_bytes);
            } else {
                for (uint64_t y = 0; y < rows; ++y)
                    copy_mapped(destination.data() + y * dst_pitch, source.data() + y * src_pitch, row_bytes);
            }
        }
    };
    std::vector<ByteCopy> byte_copies;
    std::shared_ptr<Commands> commands;
};

uint64_t DirectRenderEngine::submit(const RenderCommands& commands, const PresentRequest* display)
{
    if (display && commands.commands_ && commands.commands_->empty_sysmem_pass &&
        commands.commands_->device.lock() == device_) {
        // A presentation needs the original render fence and output record.
        return submit(encode_pass(RenderEncoder(*commands.commands_->empty_sysmem_pass), false), display);
    }
    // One submit is one frame for the runtime trace. The submit that detects
    // the trigger file is never itself traced, so it does not consume quota.
    struct TraceFrame {
        RuntimeTrace& trace;
        bool armed;
        ~TraceFrame() { if (!armed) trace.frame(); }
    } trace_frame{trace_, trace_.check()};
    std::optional<BlitCommands> uploads;
    std::vector<PendingSubmission> retired; // Its owners may call back into the engine.
    std::lock_guard order(device_->presentation_order);
    device_->resync_pending(retired);
    if (display && (!display->swap || !commands.commands_))
        throw std::invalid_argument("incomplete direct presentation request");
    std::optional<present::Plan> plan;
    Access source;
    uint64_t generation_before = 0;
    if (display) {
        source = commands.commands_->access(display->source, read);
        const auto memory = range(display->source);
        const auto& image = display->surface;
        if (image.alloc_size > memory.bytes || image.offset >= image.alloc_size)
            throw std::invalid_argument("presentation surface exceeds the rendered BO");
        const auto gpu_address = memory.iova + image.offset;
        const bool color_output = std::ranges::any_of(commands.commands_->colors, [&](const auto& color) {
            const bool bgra = color.format == rop::PixelFormat::BGRA8Unorm ||
                              color.format == rop::PixelFormat::BGRA8Unorm_sRGB;
            const bool half = color.format == rop::PixelFormat::RGBA16Float;
            return !color.tiled && color.range.iova == gpu_address &&
                color.row_pitch == image.bytes_per_row &&
                ((bgra && (image.pixel_format == present::kFourccBgra8 ||
                           image.pixel_format == present::kFourccBgra8Lossless)) ||
                 (half && image.pixel_format == present::kFourccRgba16f)) &&
                image.width <= commands.commands_->width && image.height <= commands.commands_->height;
        });
        if (!color_output)
            throw std::invalid_argument("presentation view does not match a stored or resolved color output");
        const bool written = std::ranges::any_of(commands.commands_->chunks, [&](const auto& chunk) {
            return std::ranges::any_of(chunk.accesses, [&](const auto& access) {
                return access.allocation == source.allocation && (access.flags & write);
            });
        });
        if (!written)
            throw std::invalid_argument("presentation source was not written by the render pass");
        generation_before = device_->surface_generation(*source.allocation);
        plan = present::plan(display->surface, display->scanout, display->gate);
        if (plan->action == present::Action::kRefused)
            throw std::invalid_argument(std::string(present::refusal_name(plan->refusal)));
    }
    const bool trace_submit = !trace_frame.armed && trace_.submits();
    const bool do_image_capture = !trace_frame.armed && commands.commands_ &&
                                  commands.commands_->image_capture && trace_.images_active();
    if (commands.commands_ && !commands.commands_->texture_uploads.empty()) {
        uploads.emplace(encode_blits(commands.commands_->texture_uploads, "tex-upload"));
        submit_blits_locked(*uploads, retired, trace_submit);
    }
    if (do_image_capture) {
        try {
            snapshot_feedback_textures_locked(*commands.commands_->image_capture, retired);
        } catch (...) {
        }
    }
    const auto fence = device_->execute(commands.commands_, retired, false, trace_submit);
    if (do_image_capture) {
        try {
            capture_pass_images_locked(*commands.commands_->image_capture, retired);
        } catch (const std::exception& e) {
            trace_.emit(std::string("image-capture-error ") + e.what());
        } catch (...) {
            trace_.emit("image-capture-error unknown");
        }
    }
    if (display) {
        auto gate = display->gate;
        const uint64_t generation = device_->surface_generation(*source.allocation);
        if (generation)
            gate.generation_verified = (generation >> 32) != (generation_before >> 32);
        plan = present::plan(display->surface, display->scanout, gate);
        if (display->presenter)
            display->presenter->execute(*plan, display->surface, display->source, display->scanout_buffer);
        display->swap(*plan, fence, display->source);
    }
    return fence;
}

uint64_t DirectRenderEngine::submit_pipelined(const RenderCommands& commands)
{
    struct TraceFrame {
        RuntimeTrace& trace;
        bool armed;
        ~TraceFrame() { if (!armed) trace.frame(); }
    } trace_frame{trace_, trace_.check()};
    const bool trace_submit = !trace_frame.armed && trace_.submits();
    const bool images_active = trace_.images_active();
    const bool do_image_capture = !trace_frame.armed && commands.commands_ &&
                                  commands.commands_->image_capture && images_active;
    const bool serial = trace_.submits() || trace_.split() || trace_.ablate_mask() != 0 || images_active;
    std::optional<BlitCommands> uploads;
    const auto encode_uploads = [&] {
        if (commands.commands_ && !commands.commands_->texture_uploads.empty())
            uploads.emplace(encode_blits(commands.commands_->texture_uploads, "tex-upload"));
    };
    if (!serial)
        encode_uploads();
    std::vector<PendingSubmission> retired;
    std::lock_guard order(device_->presentation_order);
    if (serial) {
        device_->drain_pending(retired);
        encode_uploads(); // The drain left no work for a pool miss to reap.
    }
    if (uploads)
        submit_blits_locked(*uploads, retired, trace_submit, !serial);
    if (do_image_capture) {
        try {
            snapshot_feedback_textures_locked(*commands.commands_->image_capture, retired);
        } catch (...) {
        }
    }
    const auto fence = device_->execute(commands.commands_, retired, !serial, trace_submit);
    if (do_image_capture) {
        try {
            capture_pass_images_locked(*commands.commands_->image_capture, retired);
        } catch (const std::exception& e) {
            trace_.emit(std::string("image-capture-error ") + e.what());
        } catch (...) {
            trace_.emit("image-capture-error unknown");
        }
    }
    return fence;
}

void DirectRenderEngine::drain()
{
    std::vector<PendingSubmission> retired;
    std::lock_guard order(device_->presentation_order);
    device_->drain_pending(retired);
}

void DirectRenderEngine::poll_completed(bool ready_hint)
{
    std::vector<PendingSubmission> retired;
    {
        std::lock_guard order(device_->presentation_order);
        std::lock_guard guard(device_->queue);
        device_->poll_completed_locked(retired, ready_hint);
    }
}

IOReturn DirectRenderEngine::retire_completion(const RenderCompletion& completion, uint64_t timeout_ns,
                                               uint64_t& observed_mach)
{
    observed_mach = 0;
    if (completion.ready())
        return kIOReturnSuccess;
    const auto fence = completion.lastFence.load(std::memory_order_acquire);
    if (!fence)
        return kIOReturnNotResponding; // No valid endpoint after an ambiguous submit.

    // The bounded kernel wait holds neither renderer lock. A worker drain
    // can retire the same prefix while it sleeps.
    IOReturn observed;
    try {
        observed = device_->memory->transport->send(NativeAdrenoMethodWaitFence,
                                                   NativeAdrenoAbiWaitFence{fence, timeout_ns});
    } catch (...) {
        QueueLock::Retire guard(device_->queue);
        device_->lose();
        throw;
    }
    if (observed == kIOReturnSuccess || observed == NativeAdrenoAbiFenceDiscarded)
        observed_mach = mach_absolute_time();

    std::vector<PendingSubmission> retired;
    IOReturn status;
    {
        // Not the queue: its owner can be inside a kernel call that takes seconds, and this fence has ended.
        QueueLock::Retire guard(device_->queue);
        ++device_->batch_stats.fence_wait_calls;
        ++device_->batch_stats.fence_wait_sites[BatchStats::site_completion];
        if (completion.ready())
            return kIOReturnSuccess;
        if (device_->lost)
            return kIOReturnOffline;

        // A batched job can have several entries sharing its fence. Include
        // them all, and leave any later submission for its own retirement.
        const size_t count = device_->entries_through(fence);
        if (!count)
            return kIOReturnNotResponding;
        bool discarded = false;
        // The command deadline is enforced by the caller. Reconcile the
        // actual kernel result without treating an interrupted wait as a stall.
        status = device_->retire_prefix(count, retired, 0, discarded, observed);
    }
    return status;
}

bool DirectRenderEngine::note_unverified_completion(const RenderCompletion& completion)
{
    if (completion.ready())
        return false;
    QueueLock::Retire guard(device_->queue);
    if (completion.ready())
        return false;
    device_->begin_recovery();   // proof C1: LRZ stage 1 bumps lrz_generation on every recovery entry
    return true;
}

bool DirectRenderEngine::submit_queued()
{
    std::vector<PendingSubmission> retired;
    std::lock_guard order(device_->presentation_order);
    return device_->submit_queued(retired);
}

void DirectRenderEngine::drain_if_written(const RenderBuffer& buffer)
{
    std::vector<PendingSubmission> retired;
    std::unique_lock order(device_->presentation_order);
    device_->wait_if_accessed(buffer.allocation_.get(), true, BatchStats::site_written, order, retired);
}

bool DirectRenderEngine::write_pending(const RenderBuffer& buffer) const
{
    std::lock_guard lock(device_->queue);
    return device_->uses_locked(buffer.allocation_.get(), true);
}

void DirectRenderEngine::drain_if_used(const RenderBuffer& buffer)
{
    std::vector<PendingSubmission> retired;
    std::unique_lock order(device_->presentation_order);
    device_->wait_if_accessed(buffer.allocation_.get(), false, BatchStats::site_texture_use, order, retired);
}

BatchStats DirectRenderEngine::batch_stats() const
{
    return device_->snapshot_batch_stats();
}

size_t DirectRenderEngine::pending_count() const
{
    std::lock_guard lock(device_->queue);
    return device_->outstanding_locked();
}

bool DirectRenderEngine::recovery_pending() const
{
    std::lock_guard lock(device_->queue);
    return device_->recovery_pending;
}

uint64_t DirectRenderEngine::blit(const Blit& operation)
{
    return blit(std::span(&operation, 1), "blit");
}

uint64_t DirectRenderEngine::blit(const Blit& operation, const char* origin)
{
    return blit(std::span(&operation, 1), origin);
}

bool Blit::needs_byte_copy() const
{
    if (!byte_granular || !source.buffer || !row_bytes || !rows)
        return false;
    const auto src = source.buffer.gpu_address() + source.offset;
    const auto dst = destination.buffer.gpu_address() + destination.offset;
    return (src | dst | row_bytes | source_pitch | destination_pitch) % 4 ||
           source_pitch > a830::blit::kMaxPitch || destination_pitch > a830::blit::kMaxPitch;
}

uint64_t DirectRenderEngine::blit(std::span<const Blit> operations)
{
    return blit(operations, "blit");
}

uint64_t DirectRenderEngine::blit(std::span<const Blit> operations, const char* origin)
{
    BlitCommands blits;
    std::vector<PendingSubmission> retired;
    std::lock_guard order(device_->presentation_order);
    device_->resync_pending(retired);
    blits = encode_blits(operations, origin);
    return submit_blits_locked(blits, retired, trace_.submits());
}

uint64_t DirectRenderEngine::blit_pipelined(std::span<const Blit> operations, const char* origin)
{
    const bool trace_submit = trace_.submits();
    const bool serial = trace_submit || trace_.split() || trace_.ablate_mask() != 0 || trace_.images_active();
    const auto blits = encode_blits(operations, origin);
    std::vector<PendingSubmission> retired;
    std::lock_guard order(device_->presentation_order);
    return submit_blits_locked(blits, retired, trace_submit, !serial);
}

uint64_t DirectRenderEngine::submit_compute(Engine::Encoded work, size_t dispatches, size_t job_dispatches)
{
    const bool trace_submit = trace_.submits();
    const bool serial = trace_submit || trace_.split() || trace_.ablate_mask() != 0 || trace_.images_active();
    auto commands = std::make_shared<Commands>();
    commands->device = device_;
    auto& chunk = commands->chunks.emplace_back();
    // No batch_sync: both neighbours keep their cache packets. A pass ends with its attachments and caches cleaned and the GPU
    // idle, the IB invalidates before its first launch, cleans after its last, and the next pass invalidates again.
    chunk.batchable = true;
    chunk.dispatches = std::max<size_t>(1, dispatches);
    chunk.job_dispatches = job_dispatches;
    SubmitTraceMeta meta{};
    meta.mode = "compute";
    chunk.submit_meta = std::move(meta);
    chunk.timestamps = work.timestamps;
    chunk.wire.add({work.handle, work.address, work.bytes});
    for (auto& use : work.uses) {
        // RenderBuffer::compute_binding made the owner point to the allocation.
        auto bo = std::const_pointer_cast<Allocation>(std::static_pointer_cast<const Allocation>(std::move(use.owner)));
        if (!bo || bo->memory != device_->memory)
            throw std::invalid_argument("compute work binds memory of a different IOVA aperture");
        const uint32_t flags = NativeAdrenoAccessFlagRead | (use.written ? NativeAdrenoAccessFlagWrite : 0u);
        const auto found = std::ranges::find(chunk.accesses, bo.get(), [](const Access& access) { return access.allocation.get(); });
        if (found == chunk.accesses.end())
            chunk.accesses.push_back({std::move(bo), flags});
        else
            found->flags |= flags;
    }
    device_->seal_chunk(chunk);
    std::vector<uint64_t> pins;
    pins.reserve(chunk.pins.size() + work.pins.size());
    std::ranges::set_union(chunk.pins, work.pins, std::back_inserter(pins));
    if (pins.size() > device_->memory->pin_limit)
        throw std::length_error("too many BOs in the PianoA830 pin table");
    chunk.pins = std::move(pins);
    chunk.compute = std::move(work.memory);
    std::vector<PendingSubmission> retired;
    std::lock_guard order(device_->presentation_order);
    return device_->execute(commands, retired, !serial, trace_submit);
}

namespace {

// Process-wide monotonic counters behind texture_transfer_stats().
struct TextureTransferCounters {
    std::atomic<uint64_t> uploads_direct{0}, uploads_staged_busy{0}, uploads_staged_ubwc{0}, uploads_waited{0};
    std::atomic<uint64_t> uploads_staging_refused{0}, uploads_joined{0};
    std::atomic<uint64_t> upload_bytes_direct{0}, upload_bytes_staged{0};
    std::atomic<uint64_t> readbacks_cpu{0}, readbacks_waited{0}, readbacks_gpu{0}, readback_bytes{0};
    std::atomic<uint64_t> gpu_copies{0}, gpu_copy_blits{0}, gpu_copy_bytes{0};
    std::atomic<uint64_t> cpu_copies_wide_samples{0}, cpu_copies_unaligned{0}, cpu_copy_bytes{0};
    std::atomic<uint64_t> cpu_upload_us{0}, cpu_staging_us{0}, cpu_readback_us{0}, cpu_copy_us{0};
};
TextureTransferCounters texture_counters;

void count(std::atomic<uint64_t>& counter, uint64_t value = 1)
{
    counter.fetch_add(value, std::memory_order_relaxed);
}

// Adds the elapsed CPU-copy time to a counter when the scope ends.
// A copy below timed_bytes takes less than the two clock reads: it is not timed.
struct CopyTimer {
    static constexpr uint64_t timed_bytes = 4096;
    std::atomic<uint64_t>& counter;
    const bool timed;
    std::chrono::steady_clock::time_point start = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    CopyTimer(std::atomic<uint64_t>& counter, uint64_t bytes) : counter(counter), timed(bytes >= timed_bytes) {}
    ~CopyTimer()
    {
        if (!timed)
            return;
        count(counter, uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - start).count()));
    }
};

// The planes a transfer touches: the main plane, and D32S8's separate S8 plane for its stencil or
// both aspects. A packed Z24S8 aspect shares the one plane with the other aspect.
std::vector<const tex::Transfer::Plane*> transfer_planes(const tex::Transfer& transfer)
{
    std::vector<const tex::Transfer::Plane*> planes;
    if (!transfer.stencil.pitch || transfer.aspect != tex::Aspect::stencil)
        planes.push_back(&transfer.main);
    if (transfer.stencil.pitch && transfer.aspect != tex::Aspect::depth)
        planes.push_back(&transfer.stencil);
    return planes;
}

// Bytes of one pixel of a plane, a whole sample block for MSAA.
uint32_t plane_pixel_bytes(const tex::Transfer& transfer, const tex::Transfer::Plane& plane)
{
    return tex::format_info(plane.format).bytes * transfer.samples;
}

// The 2D-engine format that copies a plane: its own for UBWC, otherwise the unsigned format of its
// pixel size. Null when no 2D format is that wide.
const tex::FormatInfo* plane_copy_format(const tex::Transfer& transfer, const tex::Transfer::Plane& plane, bool flagged)
{
    const auto& info = tex::format_info(plane.format);
    if (flagged)
        return transfer.samples == 1 && tex::ubwc_transfer_format(info) ? &info : nullptr;
    const auto format = tex::copy_format(plane_pixel_bytes(transfer, plane), info.rg8() && transfer.samples == 1);
    return format ? &tex::format_info(*format) : nullptr;
}

uint32_t plane_blocks(uint32_t pixels, uint32_t block)
{
    return (pixels + block - 1) / block;
}

// Image `image` of a plane as a 2D-engine surface, with the region's rectangle and the plane's
// extent in blocks.
struct PlaneImage {
    Surface surface;
    tiler::Rect rect;
    uint32_t width, height;
};

PlaneImage plane_image(const tex::Transfer& transfer, const tex::Transfer::Plane& plane, const RenderBuffer& backing,
                       uint32_t image)
{
    const auto& info = tex::format_info(plane.format);
    Surface surface{{backing, plane.base + image * plane.stride, plane.slice_bytes}, plane.pitch, 0, plane.tiled};
    if (plane.flag_bytes)
        surface.flags = SurfaceFlags{{backing, plane.flag_offset + image * plane.flag_stride, plane.flag_bytes},
                                     plane.flag_pitch};
    return {surface, {transfer.x, transfer.y, transfer.columns, transfer.rows},
            plane_blocks(plane.width, info.block_width), plane_blocks(plane.height, info.block_height)};
}

// A linear plane of `columns` x `rows` pixels in a staging allocation.
struct StagingPlane {
    uint64_t offset;
    uint32_t pitch, row_bytes, rows;
};

uint32_t staging_pitch(uint32_t row_bytes)
{
    if (row_bytes > UINT32_MAX - 63)
        throw std::length_error("texture staging row exceeds the 2D pitch");
    return (row_bytes + 63) & ~63u;
}

} // namespace

TextureTransferStats texture_transfer_stats() noexcept
{
    const auto& c = texture_counters;
    const auto get = [](const std::atomic<uint64_t>& counter) { return counter.load(std::memory_order_relaxed); };
    return {get(c.uploads_direct), get(c.uploads_staged_busy), get(c.uploads_staged_ubwc), get(c.uploads_waited),
            get(c.upload_bytes_direct), get(c.upload_bytes_staged),
            get(c.readbacks_cpu), get(c.readbacks_waited), get(c.readbacks_gpu), get(c.readback_bytes),
            get(c.gpu_copies), get(c.gpu_copy_blits), get(c.gpu_copy_bytes),
            get(c.cpu_copies_wide_samples), get(c.cpu_copies_unaligned), get(c.cpu_copy_bytes),
            get(c.cpu_upload_us), get(c.cpu_staging_us), get(c.cpu_readback_us), get(c.cpu_copy_us),
            get(c.uploads_staging_refused), get(c.uploads_joined)};
}

namespace {

// Queues one 2D-engine stream with its accesses, after the work already queued. The stream carries
// its own cache flush and wait on entry and exit (sysmem::copy_colors), so it may share a kernel
// job with the passes around it.
struct QueuedCopy {
    std::shared_ptr<Commands> commands;
    Chunk* chunk;
};

QueuedCopy new_copy_commands(const std::shared_ptr<Device>& device, const char* origin)
{
    auto commands = std::make_shared<Commands>();
    commands->device = device;
    auto& chunk = commands->chunks.emplace_back();
    chunk.batchable = true;
    SubmitTraceMeta meta{};
    meta.mode = "blit";
    meta.blit_origin = origin;
    meta.blit_kind = "copy2d";
    chunk.submit_meta = std::move(meta);
    return {std::move(commands), &chunk};
}

} // namespace

void DirectRenderEngine::transfer_texture(const tex::Transfer& transfer, const RenderBuffer& texture,
                                           void* linear, bool upload)
{
    if (!texture || !linear)
        throw std::invalid_argument("missing texture transfer storage");
    if (transfer.backing_end() > texture.size())
        throw std::out_of_range("texture transfer exceeds its allocation");
    std::vector<PendingSubmission> retired; // Released after presentation_order.
    std::unique_lock order(device_->presentation_order);
    if (upload)
        upload_texture_locked(transfer, texture, linear, retired);
    else
        read_texture(transfer, texture, linear, order, retired);
}

void DirectRenderEngine::upload_texture_locked(const tex::Transfer& transfer, const RenderBuffer& texture,
                                               const void* linear, std::vector<PendingSubmission>& retired)
{
    const auto* target = texture.allocation_.get();
    // The CPU cannot write UBWC, nor a sparse texture, which it has no view of.
    const bool compressed = transfer.main.flag_bytes || transfer.stencil.flag_bytes || texture.contents().empty();
    bool busy;
    {
        std::lock_guard guard(device_->queue);
        if (device_->lost)
            throw std::runtime_error("PianoA830 render queue is lost");
        // A UBWC texture is staged whether or not a job uses it.
        busy = !compressed && device_->uses_locked(target, false);
        // Jobs the GPU already finished do not count: reap them (a timestamp read, then a zero-time
        // fence check) before choosing to stage.
        if (busy && !device_->recovery_pending) {
            device_->poll_completed_locked(retired, true);
            busy = device_->uses_locked(target, false);
        }
    }
    const auto planes = transfer_planes(transfer);
    // A packed Z24S8 aspect keeps the other aspect's bits: a read-modify-write of the texture.
    const bool packed_aspect = !transfer.stencil.pitch && transfer.aspect != tex::Aspect::all;
    const bool stageable = !packed_aspect && std::ranges::all_of(planes, [&](const auto* plane) {
        return plane_copy_format(transfer, *plane, plane->flag_bytes != 0) != nullptr;
    });
    const auto direct = [&](bool wait) {
        if (wait) {
            count(texture_counters.uploads_waited);
            device_->drain_if_accessed(target, false, BatchStats::site_texture_use, retired);
        } else {
            count(texture_counters.uploads_direct);
        }
        count(texture_counters.upload_bytes_direct, transfer.size);
        CopyTimer timer{texture_counters.cpu_upload_us, transfer.size};
        transfer.copy(texture.contents().data(), const_cast<void*>(linear), true);
    };
    if (!compressed && (!busy || transfer.aliased || !stageable))
        return direct(busy);
    if (!stageable)
        throw std::invalid_argument("Direct texture upload has no 2D copy format for its UBWC or sparse plane");

    // The planes of every image in one linear staging range.
    std::vector<StagingPlane> staged;
    uint64_t total = 0;
    for (uint32_t image = 0; image < transfer.images; ++image)
        for (const auto* plane : planes) {
            const auto row_bytes = transfer.columns * plane_pixel_bytes(transfer, *plane);
            const auto pitch = staging_pitch(row_bytes);
            staged.push_back({total, pitch, row_bytes, transfer.rows});
            total += uint64_t(pitch) * transfer.rows;
        }
    // Writes the client's pixels to the staging range at `out`.
    const auto stage = [&](std::byte* out) {
        CopyTimer timer{texture_counters.cpu_staging_us, transfer.size};
        const bool split_pixels = transfer.stencil.pitch && transfer.aspect == tex::Aspect::all;
        const auto lanes = transfer.columns * transfer.samples;
        std::vector<std::byte> line(split_pixels ? transfer.row_bytes : 0);
        size_t index = 0;
        for (uint32_t image = 0; image < transfer.images; ++image) {
            driver_stats::CpuCopyScope scope(driver_stats::CpuCopy::staging, uint64_t(transfer.row_bytes) * transfer.rows);
            for (uint32_t row = 0; row < transfer.rows; ++row) {
                const auto* client = static_cast<const std::byte*>(linear) + image * transfer.image_pitch +
                                     row * transfer.pitch;
                if (!split_pixels) {
                    const auto& s = staged[index];
                    // out is the driver's staging BO (ordinary); client is the app's pointer (can be Device memory).
                    copy_from_mapped(out + s.offset + uint64_t(row) * s.pitch, client, s.row_bytes);
                    continue;
                }
                // D32S8 client pixels are D32 then S8 in 8 bytes: split them into the two planes.
                copy_from_mapped(line.data(), client, transfer.row_bytes);
                auto* depth = out + staged[index].offset + uint64_t(row) * staged[index].pitch;
                auto* stencil = out + staged[index + 1].offset + uint64_t(row) * staged[index + 1].pitch;
                for (uint32_t lane = 0; lane < lanes; ++lane) {
                    std::memcpy(depth + lane * 4, line.data() + lane * 8, 4);
                    stencil[lane] = line[lane * 8 + 4];
                }
            }
            index += planes.size();
        }
    };
    // The copies out of the staging range at `iova`.
    const auto add_copies = [&](std::vector<sysmem::ColorCopy>& copies, uint64_t iova) {
        size_t index = 0;
        for (uint32_t image = 0; image < transfer.images; ++image)
            for (const auto* plane : planes) {
                const auto& s = staged[index++];
                const auto destination = plane_image(transfer, *plane, texture, image);
                const tiler::Surface source{.range = {iova + s.offset, uint64_t(s.pitch) * s.rows}, .row_pitch = s.pitch};
                copies.push_back({source, {0, 0, transfer.columns, transfer.rows},
                                  native_surface(destination.surface), destination.rect,
                                  transfer.columns, transfer.rows,
                                  plane_copy_format(transfer, *plane, plane->flag_bytes != 0)});
            }
    };
    const auto gmem = device_->memory->gpu.gmem_bytes;
    const auto capacity = gmem ? gmem : sysmem::native_gmem_capacity;
    const auto uploaded = [&] {
        count(compressed ? texture_counters.uploads_staged_ubwc : texture_counters.uploads_staged_busy);
        count(texture_counters.upload_bytes_staged, transfer.size);
    };

    // CoreGraphics fills the rows of its gradient texture with hundreds of uploads of a few texels before the pass that samples
    // them. An upload joins the queued one before it when nothing was queued since, so that a run of them is one stream with one
    // cache flush. Regions that overlap stay in separate streams, which run in order.
    using OpenUpload = Commands::OpenUpload;
    const bool small = total <= OpenUpload::max_upload_bytes;
    if (small) {
        std::lock_guard guard(device_->queue);
        if (auto* open = device_->open_upload_locked(target);
            open && open->copies.size() < OpenUpload::max_copies && total <= OpenUpload::staging_bytes - open->used) {
            auto copies = open->copies;
            add_copies(copies, open->staging->address + open->used);
            const auto added = std::span(copies).subspan(open->copies.size());
            const auto overlap = [](const sysmem::ColorCopy& a, const sysmem::ColorCopy& b) {
                const auto &x = a.destination, &y = b.destination;
                if (x.range.iova >= y.range.iova + y.range.bytes || y.range.iova >= x.range.iova + x.range.bytes)
                    return false;
                // Rectangles compare within one image seen one way.
                const auto flags = [](const tiler::Surface& s) { return s.flags ? s.flags->range.iova : 0; };
                return x.range.iova != y.range.iova || x.row_pitch != y.row_pitch || x.tiled != y.tiled || flags(x) != flags(y) ||
                       a.format != b.format ||
                       (a.dst.x < b.dst.x + b.dst.width && b.dst.x < a.dst.x + a.dst.width &&
                        a.dst.y < b.dst.y + b.dst.height && b.dst.y < a.dst.y + a.dst.height);
            };
            const bool disjoint = std::ranges::none_of(added, [&](const auto& next) {
                return std::ranges::any_of(open->copies, [&](const auto& queued) { return overlap(queued, next); });
            });
            if (disjoint) {
                const auto stream = sysmem::copy_colors(copies, capacity);
                if (stream.error == sysmem::BuildError::None) {
                    stage(open->staging->cpu + open->used);
                    // The job holds this texture's heap range or import owner, not only the allocation the textures share.
                    device_->batch.back().commands->access({texture}, read | write);
                    if (device_->rewrite_queued_locked(*open, stream.words)) {
                        open->copies = std::move(copies);
                        open->used += total;
                        uploaded();
                        count(texture_counters.uploads_joined);
                        return;
                    }
                }
            }
        }
    }

    auto [commands, chunk] = new_copy_commands(device_, "tex-upload");
    // A transient allocation: the dynamic transient credit charges it to this job (finish_chunk lists it in transient_bos), the
    // pool recycles it after the job retires.
    const auto staging_total = small ? OpenUpload::staging_bytes : total;
    // No staging memory (aperture or memory exhausted, or past the BO limit): a non-UBWC texture
    // still has the CPU path, after waiting for this texture's jobs (review F2). UBWC has none.
    const auto staging_bo = compressed ? device_->allocate_transient(*chunk, staging_total)
                                       : device_->try_allocate_transient(*chunk, staging_total);
    if (!staging_bo) {
        count(texture_counters.uploads_staging_refused);
        return direct(busy);
    }
    stage(staging_bo->cpu);
    std::vector<sysmem::ColorCopy> copies;
    add_copies(copies, staging_bo->address);
    const auto stream = sysmem::copy_colors(copies, capacity);
    if (stream.error != sysmem::BuildError::None) {
        if (compressed)
            throw std::invalid_argument("Direct texture staging exceeds the 2D surface bounds");
        // The 2D engine cannot address this plane (A2D pitch and base rules): write it directly.
        return direct(busy);
    }
    // Updating a partial compression block preserves its other texels.
    merge_access(chunk->accesses, commands->access({texture}, read | write));
    merge_access(chunk->accesses, {staging_bo, read});
    device_->finish_copy_chunk(*commands, *chunk, stream.words, small ? OpenUpload::stream_bytes : 0);
    if (small) {
        auto* primary = commands->uploads->words.current.get();
        commands->open_upload = std::make_unique<OpenUpload>(OpenUpload{target, staging_bo.get(), primary, total,
            chunk->wire.buffers[0].iova - primary->address, std::move(copies)});
    }
    uploaded();
    const bool trace_submit = trace_.submits();
    const bool serial = trace_submit || trace_.split() || trace_.ablate_mask() != 0 || trace_.images_active();
    device_->execute(commands, retired, !serial, trace_submit);
}

void DirectRenderEngine::read_texture(const tex::Transfer& transfer, const RenderBuffer& texture, void* linear,
                                      std::unique_lock<std::mutex>& order, std::vector<PendingSubmission>& retired)
{
    const auto* target = texture.allocation_.get();
    const bool compressed = transfer.main.flag_bytes || transfer.stencil.flag_bytes || texture.contents().empty();
    count(texture_counters.readback_bytes, transfer.size);
    if (!compressed) {
        bool written;
        {
            std::lock_guard guard(device_->queue);
            if (device_->lost)
                throw std::runtime_error("PianoA830 render queue is lost");
            written = device_->uses_locked(target, true);
            if (written && !device_->recovery_pending) {
                device_->poll_completed_locked(retired, true);
                written = device_->uses_locked(target, true);
            }
        }
        if (written)
            count(texture_counters.readbacks_waited);
        device_->wait_if_accessed(written ? target : nullptr, true, BatchStats::site_texture_read, order, retired);
        count(texture_counters.readbacks_cpu);
        CopyTimer timer{texture_counters.cpu_readback_us, transfer.size};
        transfer.copy(texture.contents().data(), linear, false);
        return;
    }
    // The CPU cannot read UBWC, nor a sparse texture: a 2D copy into staging, queued after the texture's writers. The ring
    // runs in order, so its fence also covers earlier unrelated jobs: that wait is the GPU's order. The staging memory is this
    // call's alone: neither the wait nor the copy out of it keeps another thread from submitting.
    const auto planes = transfer_planes(transfer);
    if (planes.size() != 1 || transfer.aspect != tex::Aspect::all)
        throw std::invalid_argument("Direct UBWC readback requires a single color plane");
    const auto& plane = *planes.front();
    const auto* format = plane_copy_format(transfer, plane, plane.flag_bytes != 0);
    if (!format)
        throw std::invalid_argument("Direct texture staging exceeds the 2D surface bounds");
    auto [commands, chunk] = new_copy_commands(device_, "tex-readback");
    const auto pitch = staging_pitch(transfer.row_bytes);
    const auto image_bytes = uint64_t(pitch) * transfer.rows;
    const auto staging_bo = device_->allocate_transient(*chunk, image_bytes * transfer.images);
    const RenderBuffer staging(staging_bo);
    std::vector<sysmem::ColorCopy> copies;
    for (uint32_t image = 0; image < transfer.images; ++image) {
        const auto source = plane_image(transfer, plane, texture, image);
        const Surface destination{{staging, image * image_bytes, image_bytes}, pitch};
        copies.push_back({native_surface(source.surface), source.rect, native_surface(destination),
                          {0, 0, transfer.columns, transfer.rows}, source.width, source.height, format});
    }
    const auto gmem = device_->memory->gpu.gmem_bytes;
    const auto stream = sysmem::copy_colors(copies, gmem ? gmem : sysmem::native_gmem_capacity);
    if (stream.error != sysmem::BuildError::None)
        throw std::invalid_argument("Direct texture staging exceeds the 2D surface bounds");
    merge_access(chunk->accesses, commands->access({texture}, read));
    merge_access(chunk->accesses, {staging_bo, write});
    device_->finish_copy_chunk(*commands, *chunk, stream.words);
    count(texture_counters.readbacks_gpu);
    const bool trace_submit = trace_.submits();
    const bool serial = trace_submit || trace_.split() || trace_.ablate_mask() != 0 || trace_.images_active();
    device_->execute(commands, retired, !serial, trace_submit);
    device_->wait_if_accessed(staging_bo.get(), false, BatchStats::site_texture_read, order, retired);
    if (!chunk->retired_ok) // another thread retired it before the wait began
        throw std::system_error(NativeAdrenoAbiFenceDiscarded, std::system_category(),
                                "PianoA830 render fence discarded by GPU recovery");
    CopyTimer timer{texture_counters.cpu_readback_us, transfer.size};
    for (uint32_t image = 0; image < transfer.images; ++image) {
        driver_stats::CpuCopyScope scope(driver_stats::CpuCopy::staging, uint64_t(transfer.row_bytes) * transfer.rows);
        for (uint32_t row = 0; row < transfer.rows; ++row)
            // staging is the driver's BO (ordinary); linear is the app's pointer (can be Device memory).
            copy_to_mapped(static_cast<std::byte*>(linear) + image * transfer.image_pitch + row * transfer.pitch,
                           staging.contents().data() + image * image_bytes + uint64_t(row) * pitch, transfer.row_bytes);
    }
}

void DirectRenderEngine::copy_texture(const tex::Transfer& from, const RenderBuffer& source,
                                      const tex::Transfer& to, const RenderBuffer& destination)
{
    if (!source || !destination)
        throw std::invalid_argument("missing texture copy storage");
    if (from.columns != to.columns || from.rows != to.rows || from.images != to.images ||
        from.samples != to.samples || from.aspect != to.aspect || bool(from.stencil.pitch) != bool(to.stencil.pitch) ||
        from.row_bytes != to.row_bytes)
        throw std::invalid_argument("Direct texture copy requires matching regions and formats");
    std::vector<PendingSubmission> retired; // Released after presentation_order.
    std::unique_lock order(device_->presentation_order);
    const auto source_planes = transfer_planes(from), destination_planes = transfer_planes(to);
    // The CPU copy, for a plane the 2D engine cannot copy. Each side waits only for its own jobs:
    // the readback for the source's writers, the upload for the destination's users (or stages).
    const auto cpu_copy = [&](std::atomic<uint64_t>& cause) {
        count(cause);
        count(texture_counters.cpu_copy_bytes, from.size);
        CopyTimer timer{texture_counters.cpu_copy_us, from.size};
        std::vector<std::byte> bytes(from.size);
        read_texture(from, source, bytes.data(), order, retired);
        order.lock();
        upload_texture_locked(to, destination, bytes.data(), retired);
    };
    auto [commands, chunk] = new_copy_commands(device_, "tex-copy");
    std::vector<sysmem::ColorCopy> copies;
    // A UBWC plane against a tiled uncompressed one has no common 2D format (the compressor needs
    // the real format, the tiled side's byte order is the uint copy's): copy through a linear
    // transient in the same stream, as tu_copy_image_to_image's staging blit does.
    struct Staged { size_t copy; uint64_t offset, bytes; uint32_t pitch; };
    std::vector<Staged> staged;
    uint64_t staging_bytes = 0;
    for (uint32_t image = 0; image < from.images; ++image) {
        for (size_t p = 0; p < source_planes.size(); ++p) {
            const auto& sp = *source_planes[p];
            const auto& dp = *destination_planes[p];
            if (plane_pixel_bytes(from, sp) != plane_pixel_bytes(to, dp))
                throw std::invalid_argument("Direct texture copy requires matching texel sizes");
            const auto src = plane_image(from, sp, source, image);
            const auto dst = plane_image(to, dp, destination, image);
            const bool src_flags = sp.flag_bytes != 0, dst_flags = dp.flag_bytes != 0;
            const auto* raw = plane_copy_format(from, sp, false);
            if (!src_flags && !dst_flags) {
                if (!raw)
                    return cpu_copy(texture_counters.cpu_copies_wide_samples);
                copies.push_back({native_surface(src.surface), src.rect, native_surface(dst.surface), dst.rect,
                                  src.width, src.height, raw});
                continue;
            }
            const auto* real = plane_copy_format(from, src_flags ? sp : dp, true);
            if (!real || (src_flags && dst_flags && tex::format_info(sp.format).hw_format !=
                                                    tex::format_info(dp.format).hw_format))
                throw std::invalid_argument("Direct UBWC texture copy requires one 2D color format");
            const bool through_staging = (src_flags ? dp.tiled && !dst_flags : sp.tiled && !src_flags);
            if (!through_staging) {
                copies.push_back({native_surface(src.surface), src.rect, native_surface(dst.surface), dst.rect,
                                  src.width, src.height, real});
                continue;
            }
            const auto row_bytes = from.columns * plane_pixel_bytes(from, sp);
            const auto pitch = staging_pitch(row_bytes);
            staged.push_back({copies.size(), staging_bytes, uint64_t(pitch) * from.rows, pitch});
            staging_bytes += uint64_t(pitch) * from.rows;
            // Placeholders: the staging surfaces are filled once the allocation exists.
            copies.push_back({native_surface(src.surface), src.rect, {}, {0, 0, from.columns, from.rows},
                              src.width, src.height, src_flags ? real : raw});
            copies.push_back({{}, {0, 0, from.columns, from.rows}, native_surface(dst.surface), dst.rect,
                              from.columns, from.rows, dst_flags ? real : raw, true});
        }
    }
    std::shared_ptr<Allocation> staging_bo;
    if (staging_bytes) {
        staging_bo = device_->allocate_transient(*chunk, staging_bytes);
        const RenderBuffer staging(staging_bo);
        for (const auto& s : staged) {
            const auto plane = native_surface(Surface{{staging, s.offset, s.bytes}, s.pitch});
            copies[s.copy].destination = plane;
            copies[s.copy + 1].source = plane;
        }
    }
    const auto gmem = device_->memory->gpu.gmem_bytes;
    const auto stream = sysmem::copy_colors(copies, gmem ? gmem : sysmem::native_gmem_capacity);
    if (stream.error == sysmem::BuildError::InvalidSurface)
        // A linear plane the 2D engine cannot address: its base or pitch is not a multiple of
        // 64 bytes (A2D pitch registers count 64-byte units).
        return cpu_copy(texture_counters.cpu_copies_unaligned);
    if (stream.error != sysmem::BuildError::None)
        throw std::length_error("Direct texture copy exceeds the 2D command stream");
    merge_access(chunk->accesses, commands->access({source}, read));
    merge_access(chunk->accesses, commands->access({destination}, read | write));
    if (staging_bo)
        merge_access(chunk->accesses, {staging_bo, read | write});
    device_->finish_copy_chunk(*commands, *chunk, stream.words);
    count(texture_counters.gpu_copies);
    count(texture_counters.gpu_copy_blits, copies.size());
    count(texture_counters.gpu_copy_bytes, from.size);
    const bool trace_submit = trace_.submits();
    const bool serial = trace_submit || trace_.split() || trace_.ablate_mask() != 0 || trace_.images_active();
    device_->execute(commands, retired, !serial, trace_submit);
}

DirectRenderEngine::BlitCommands DirectRenderEngine::encode_blits(std::span<const Blit> operations,
                                                                  const char* origin)
{
    // Encode unlocked or after draining. A pool miss can reap pending owners.
    BlitCommands result;
    auto commands = std::make_shared<Commands>();
    commands->device = device_;
    std::vector<Access> accesses;
    std::vector<a830::blit::BlitOp> copies;
    const char* const blit_origin = (origin && *origin) ? origin : "blit";
    auto flush = [&] {
        if (copies.empty())
            return;
        using Kind = a830::blit::BlitKind;
        SubmitTraceMeta meta{};
        meta.mode = "blit";
        meta.blit_origin = blit_origin;
        meta.blit_ops = uint32_t(copies.size());
        bool has_copy = false, has_copy2d = false, has_fill = false;
        for (const auto& op : copies) {
            if (op.kind == Kind::CopyLinear2D) {
                has_copy2d = true;
                meta.blit_bytes += uint64_t(op.width_bytes) * op.height;
            } else if (op.kind == Kind::CopyBuffer) {
                has_copy = true;
                meta.blit_bytes += op.bytes;
            } else {
                has_fill = true;
                meta.blit_bytes += op.bytes;
            }
        }
        const unsigned kinds = unsigned(has_copy) + unsigned(has_copy2d) + unsigned(has_fill);
        meta.blit_kind = kinds > 1 ? "mixed" : has_copy2d ? "copy2d" : has_copy ? "copy" : "fill";
        const auto& first = copies.front();
        meta.blit_src = first.kind == Kind::FillBuffer ? 0 : first.src;
        meta.blit_dst = first.dst;
        if (first.kind == Kind::CopyLinear2D) {
            meta.width = first.width_bytes;
            meta.height = first.height;
            meta.blit_src_pitch = first.src_pitch;
            meta.blit_dst_pitch = first.dst_pitch;
        } else {
            meta.width = first.bytes <= UINT32_MAX ? uint32_t(first.bytes) : UINT32_MAX;
            meta.height = 1;
        }

        auto& writeback = commands->blit_writeback;
        if (!writeback) {
            writeback = device_->take_transient(sizeof(uint32_t), false, true);
            std::memset(writeback->cpu, 0, sizeof(uint32_t));
        }
        accesses.push_back({writeback, write});
        a830::blit::BlitBatch batch{{}, std::move(copies), {writeback->address, 1}, 65536};
        for (const auto& access : accesses) {
            const auto& bo = *access.allocation;
            // Only complete dwords wholly within the logical allocation are legal.
            const auto start = (bo.address + 3) & ~UINT64_C(3);
            const auto end = (bo.address + bo.length) & ~UINT64_C(3);
            if (end <= start)
                throw std::invalid_argument("blit requires at least one complete dword");
            batch.buffers.push_back({start, end - start});
        }
        const auto ibs = a830::blit::encode_blit_batch(batch);
        meta.blit_chunks = uint32_t(ibs.size());
        for (const auto& ib : ibs) {
            auto& chunk = commands->chunks.emplace_back();
            chunk.accesses = accesses;
            // The standalone stream selects BR, invalidates and waits on
            // entry, then drains copies and cleans its caches on exit. The
            // endpoint epilogue waits for its tag write before the next IB.
            chunk.batchable = true;
            auto chunk_meta = meta;
            chunk_meta.blit_ib_dwords = uint32_t(ib.size());
            chunk.submit_meta = std::move(chunk_meta);
            device_->finish_copy_chunk(*commands, chunk, ib);
        }
        copies.clear();
        accesses.clear();
    };

    // The primary IB has its own executable entry. Reserve one resource
    // pin for the shared writeback BO.
    const auto capacity = device_->memory->pin_limit - 1;
    const auto encode = [&](const Blit& operation, const auto& self) -> void {
        if (!operation.row_bytes || !operation.rows)
            return;
        const bool copy = bool(operation.source.buffer);
        const auto src = range(operation.source);
        const auto dst = range(operation.destination);
        const auto src_pitch = operation.source_pitch ? operation.source_pitch : operation.row_bytes;
        const auto dst_pitch = operation.destination_pitch ? operation.destination_pitch : operation.row_bytes;
        auto fits = [&](uint64_t bytes, uint32_t pitch) {
            return pitch >= operation.row_bytes && operation.row_bytes <= bytes &&
                   operation.rows - 1 <= (bytes - operation.row_bytes) / pitch;
        };
        if (!fits(dst.bytes, dst_pitch) || (copy && !fits(src.bytes, src_pitch)) ||
            (!copy && operation.rows != 1))
            throw std::invalid_argument("direct blit exceeds its buffer view");

        auto destination = commands->access(operation.destination, write);
        auto source = copy ? commands->access(operation.source, read) : Access{};
        if (operation.needs_byte_copy()) {
            flush();
            const auto src_bytes = uint64_t(operation.rows - 1) * src_pitch + operation.row_bytes;
            const auto dst_bytes = uint64_t(operation.rows - 1) * dst_pitch + operation.row_bytes;
            if (operation.source.buffer.contents().empty() || operation.destination.buffer.contents().empty()) {
                // The CPU has no view of a sparse buffer: the GPU copies the dwords around the bytes out, and back.
                const auto staged = [&](const BufferView& view, uint64_t bytes) {
                    const auto head = (view.buffer.gpu_address() + view.offset) % 4;
                    const auto whole = uint32_t((head + bytes + 3) & ~uint64_t{3});
                    return Blit{.source = {view.buffer, view.offset - head, whole}, .destination = {allocate(whole), 0, whole}, .row_bytes = whole};
                };
                auto bytewise = operation;
                std::optional<Blit> back;
                if (operation.source.buffer.contents().empty()) {
                    const auto out = staged(operation.source, src_bytes);
                    self(out, self);
                    bytewise.source = {out.destination.buffer, operation.source.offset - out.source.offset, src_bytes};
                }
                if (operation.destination.buffer.contents().empty()) {
                    back = staged(operation.destination, dst_bytes);
                    self(*back, self);
                    bytewise.destination = {back->destination.buffer, operation.destination.offset - back->source.offset, dst_bytes};
                }
                self(bytewise, self);
                if (back) {
                    std::swap(back->source, back->destination);
                    self(*back, self);
                }
                return;
            }
            result.byte_copies.push_back({std::move(commands),
                operation.source.buffer.contents().subspan(operation.source.offset, src_bytes),
                operation.destination.buffer.contents().subspan(operation.destination.offset, dst_bytes),
                operation.row_bytes, operation.rows, src_pitch, dst_pitch});
            commands = std::make_shared<detail::Commands>();
            commands->device = device_;
            return;
        }
        const uint64_t src_bytes = copy ? uint64_t(operation.rows - 1) * src_pitch + operation.row_bytes : 0;
        const uint64_t dst_bytes = uint64_t(operation.rows - 1) * dst_pitch + operation.row_bytes;
        const bool same_bo_overlap = copy && source.allocation == destination.allocation &&
            src.iova < dst.iova + dst_bytes && dst.iova < src.iova + src_bytes;
        auto same_pitch_disjoint = [&]() {
            if (src_pitch != dst_pitch)
                return false;
            const uint64_t diff = dst.iova >= src.iova ? dst.iova - src.iova : src.iova - dst.iova;
            const uint64_t rem = diff % src_pitch;
            return rem >= operation.row_bytes && src_pitch - rem >= operation.row_bytes;
        };
        const bool packed_1d = operation.rows == 1 ||
            (src_pitch == operation.row_bytes && dst_pitch == operation.row_bytes);
        const uint64_t total_copy_bytes = uint64_t(operation.row_bytes) * operation.rows;
        // Stage overlapping multi-row 2D copies that have mismatched pitches (which
        // have no safe in-place row order) or overlapping same-pitch regions up to
        // 16 MiB (so they use two fast CP_MEMCPY passes instead of 1 CP_MEM_TO_MEM/dword).
        const bool stage_scratch = copy && !packed_1d && same_bo_overlap &&
            (src_pitch != dst_pitch ||
             (!same_pitch_disjoint() && operation.row_bytes >= 8 &&
              total_copy_bytes >= 256 && total_copy_bytes <= (16u << 20)));
        auto adds = [&](const Access& access) {
            return access.allocation && std::ranges::find(accesses, access.allocation, &Access::allocation) == accesses.end();
        };
        const unsigned additional = unsigned(adds(destination)) +
                                    unsigned(source.allocation != destination.allocation && adds(source)) +
                                    unsigned(stage_scratch);
        if (additional > capacity - accesses.size()) {
            flush();
            const unsigned required = 1 + unsigned(copy && source.allocation != destination.allocation) +
                                      unsigned(stage_scratch);
            if (required > capacity)
                throw std::length_error("PianoA830 pin table cannot fit the blit operation");
        }
        merge_access(accesses, std::move(destination));
        if (copy)
            merge_access(accesses, std::move(source));

        using Kind = a830::blit::BlitKind;
        if (!copy) {
            copies.push_back({.kind = Kind::FillBuffer, .dst = dst.iova, .bytes = operation.row_bytes,
                              .value = uint32_t(operation.fill) * 0x01010101u});
        } else if (packed_1d) {
            copies.push_back({.kind = Kind::CopyBuffer, .src = src.iova, .dst = dst.iova,
                              .bytes = total_copy_bytes});
        } else if (stage_scratch) {
            // Keep this copy's scratch placement and lifetime as a fresh BO.
            auto scratch = device_->take_transient(total_copy_bytes, false, false, TransientReuse::Fresh);
            const uint64_t tmp = scratch->address;
            merge_access(accesses, {std::move(scratch), read | write});
            if (src_pitch == operation.row_bytes)
                copies.push_back({.kind = Kind::CopyBuffer, .src = src.iova, .dst = tmp, .bytes = total_copy_bytes});
            else
                copies.push_back({.kind = Kind::CopyLinear2D, .src = src.iova, .dst = tmp,
                                  .width_bytes = operation.row_bytes, .height = operation.rows,
                                  .src_pitch = src_pitch, .dst_pitch = operation.row_bytes});
            if (dst_pitch == operation.row_bytes)
                copies.push_back({.kind = Kind::CopyBuffer, .src = tmp, .dst = dst.iova, .bytes = total_copy_bytes});
            else
                copies.push_back({.kind = Kind::CopyLinear2D, .src = tmp, .dst = dst.iova,
                                  .width_bytes = operation.row_bytes, .height = operation.rows,
                                  .src_pitch = operation.row_bytes, .dst_pitch = dst_pitch});
        } else {
            copies.push_back({.kind = Kind::CopyLinear2D, .src = src.iova, .dst = dst.iova,
                              .width_bytes = operation.row_bytes, .height = operation.rows,
                              .src_pitch = src_pitch, .dst_pitch = dst_pitch});
        }
    };
    for (const auto& operation : operations)
        encode(operation, encode);
    flush();
    result.commands = std::move(commands);
    return result;
}

uint64_t DirectRenderEngine::submit_blits_locked(const BlitCommands& blits,
                                                std::vector<PendingSubmission>& retired,
                                                bool trace_submit, bool pipelined)
{
    uint64_t fence = 0;
    for (const auto& copy : blits.byte_copies) {
        // GPU retirement publishes imported writes before the CPU reads them.
        if (const auto completed = device_->execute(copy.preceding, retired, false, trace_submit))
            fence = completed;
        copy.execute();
    }
    const auto completed = device_->execute(blits.commands, retired, pipelined, trace_submit);
    if (completed || fence)
        maybe_log_encode_stats();
    return completed ? completed : fence;
}

void DirectRenderEngine::resync()
{
    std::vector<PendingSubmission> retired;
    device_->resync_pending(retired);
}

bool DirectRenderEngine::lost() const
{
    QueueLock::Retire lock(device_->queue);
    return device_->lost;
}

void profile_frame(const char* kind) noexcept
{
    if (perf::Profiler::gate())
        perf::Profiler::shared().frame(kind, perf::issued_fence.load(std::memory_order_relaxed));
}

} // namespace piano::a830::render

extern "C" void piano_render_fbf_sync_stats(struct piano_render_fbf_sync_stats* out)
{
    if (!out)
        return;
    const auto s = piano::a830::render::fbf_sync_stats();
    out->render_chunks = s.render_chunks;
    out->fbf_chunks = s.fbf_chunks;
    out->fbf_draws = s.fbf_draws;
    out->full_wait_sets = s.full_wait_sets;
    out->sysmem_flushes = s.sysmem_flushes;
    out->clear_invalidates = s.clear_invalidates;
    out->gmem_invalidates = s.gmem_invalidates;
    out->general_discharges = s.general_discharges;
    out->elided = s.elided;
}

extern "C" uint64_t piano_render_state_blocks_built(void)
{
    return piano::a830::render::encode_stats().state_blocks_built;
}
