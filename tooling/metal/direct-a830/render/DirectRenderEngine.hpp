/* SPDX-License-Identifier: MIT */
#pragma once

#include "../GpuTiming.hpp"
#include "../gfx/DirectGraphicsPipeline.hpp"
#include "../piano_a830_direct.hpp"
#include "../present/DirectScanoutPlanner.hpp"
#include "../rop/DirectRopStatePm4.hpp"
#include "../tex/SparseTiles.hpp"
#include "../tiler/DirectGmemTiler.hpp"
#include "../vfd/DirectVfdPm4.hpp"
#include "BumpArena.hpp"
#include "DirectRuntimeTrace.hpp"

#include <atomic>
#include <functional>
#include <variant>

// The Metal frontend uses this entry point to supply the stencil format
// separately while preserving the original C pipeline descriptor ABI.
struct piano_render_engine;
struct piano_render_pipeline_desc;
struct piano_render_pipeline;
extern "C" int piano_render_pipeline_create_with_stencil(
    piano_render_engine*, const piano_render_pipeline_desc*, uint32_t stencil_format, piano_render_pipeline**);

namespace piano::a830 {
namespace detail { class Transport; }
namespace present { class DirectScanoutPresenter; }
namespace tex { struct Transfer; }

namespace render {

enum class Mode { Automatic, Sysmem, Gmem };
bool enabled() noexcept;
Mode environment_mode() noexcept;

struct RenderEncodeStats {
    uint64_t typed_draws, direct_state_components, stage_preparations, reused_stages;
    uint64_t program_upload_bytes, blob_upload_bytes;
    uint64_t trace_idle_passes, trace_pass_locks;
    uint64_t gmem_transfer_events_skipped;
    uint64_t gmem_vsc_fallbacks, gmem_vsc_pitch_growths;
    uint64_t empty_sysmem_passes_elided;
    uint64_t sysmem_batch_sync_pairs_folded;
    uint64_t private_scratch_waits_elided;
    uint64_t optional_gmem_cost_bypasses, automatic_blend_gmem_passes;
    uint64_t render_ib_limit_hits;
    uint64_t blit_transient_bo_reuses;
    // Render pass merging: encoders merged into the pass before them, and the refusals of a
    // following encoder by the check that refused it (open: the earlier pass must end; targets: the
    // attachments differ; actions: a load, store or resolve action differs; draws: the later draws
    // need the boundary).
    uint64_t passes_merged, merge_refused_open, merge_refused_targets, merge_refused_actions, merge_refused_draws;
    // Backing-store bytes the earlier pass stored and only the merged pass's store union keeps.
    uint64_t store_union_bytes;
    // The draw-state groups (lower_draws, DrawStream): per stream draw, the pipeline's fixed
    // registers or the ROP state were written (typed_draws counts the stream draws). The rest of the
    // draws only compared their inputs to the last written ones.
    uint64_t pipeline_static_emits, rop_state_emits;
    // Finished states encoded (detail::FinishedStates: pipeline registers, ROP state, vertex fetch
    // layout). Constant while an app draws with pipelines and states it has used before.
    uint64_t state_blocks_built;
    // Render encoders and their pass memory (PassArena): binding snapshots taken (at most two per
    // draw, none for a stage no call rebound), and the pool misses of encoders and their arenas.
    uint64_t binding_snapshots, pass_memory_mallocs;
};

// Why a command buffer's passes became several kernel jobs, and what the jobs cost the encoding thread in slot
// waits (pad2 Step 81 Apps grid: ~11 jobs per WindowServer frame, slot waits 30 % of the Direct worker; the split
// reason was not countable). Read under Device::queue; logged by the frontend every 10 s.
struct BatchStats {
    uint64_t batched_jobs = 0, batched_passes = 0, unbatched_passes = 0;
    uint64_t batched_blits = 0;
    uint64_t batched_computes = 0; // compute IBs that ran inside a job of this queue (submit_compute)
    uint64_t split_dispatches = 0; // the batch's compute IBs held as many dispatches as one job may
    uint64_t split_cap = 0;        // historical counter, the fixed pass cap was removed
    uint64_t split_fence = 0;      // a pass or the batch waits on a fence (wait_fence)
    uint64_t split_buffers = 0;    // executable IBs or pins would exceed the wire limit
    uint64_t split_accesses = 0;   // historical counter, manifests are compacted instead
    uint64_t split_other = 0;      // manifest kind or queue differ
    uint64_t split_memory = 0, split_isolated = 0;
    uint64_t split_staging = 0, staging_waits = 0;
    uint64_t incomplete_manifests = 0;
    uint64_t slot_waits = 0, slot_wait_us = 0;
    uint64_t memory_waits = 0, memory_wait_us = 0;
    uint64_t kernel_busy = 0, kernel_busy_wait_us = 0;
    uint64_t fence_wait_calls = 0, fence_poll_calls = 0;
    // Blocking WaitFence calls by the code path that needed them (their sum is
    // fence_wait_calls): which CPU dependency a frame actually waited for.
    enum WaitSite : unsigned {
        site_other, site_drain, site_resync, site_upload, site_unpipelined, site_busy, site_slot,
        site_staging, site_writeback, site_replay, site_written, site_completion, site_transient,
        site_texture_read, site_texture_use, site_count
    };
    static constexpr const char* wait_site_names[site_count] = {
        "other", "drain", "resync", "upload", "unpipelined", "busy", "slot",
        "staging", "writeback", "replay", "written", "completion", "transient",
        "texture_read", "texture_use"};
    uint64_t fence_wait_sites[site_count] = {};
    uint64_t transient_allocs = 0, transient_unmaps = 0;
    uint64_t transient_pool_hits = 0, transient_pool_misses = 0, transient_allocation_waits = 0;
    uint64_t peak_inflight_jobs = 0, peak_inflight_transient_bytes = 0;
    // W-002 adaptive transient credit (what replaced the fixed 16 MiB per-batch credit). Peaks and
    // maxima are since process start, like peak_inflight_transient_bytes; none resets per log line.
    uint64_t credit_bytes = 0, credit_peak_bytes = 0;   // TransientCredit::current() used by the last admission
    uint64_t overlap_bytes = 0;            // last GetTransientInfo: ring-wide budget at the kernel's pressure
    uint64_t kernel_inflight_bytes = 0;    // last GetTransientInfo: ring-wide charge of unretired jobs
    uint64_t pressure = 0;                 // max(kernel pressure, local memory pressure), NativeAdrenoPressure*
    // SubmitJob ioctls: the kernel's ring-wide transient sleep (an expired Retry becomes Busy) is spent
    // inside this call.
    uint64_t submit_calls = 0, submit_call_us = 0, submit_call_max_us = 0;
    // Busy answers while this process's own unretired transient bytes plus the refused job exceeded
    // the last overlap_bytes. The kernel charges at least these bytes, so the ring-wide budget alone
    // refuses such a job unless the GPU finished some of them before the kernel's sweep. The rest
    // (kernel_busy minus this) is ring, slots or other clients' charge: userland cannot tell those apart.
    uint64_t kernel_busy_own_over = 0;
    // Upload arenas (one per Metal command buffer, Turnip's cmd->sub_cs): the command buffers that
    // encoded a render pass, the arenas that took a BO for them, those BOs and their mapped and used
    // bytes, and the render chunks' transient bytes per command buffer (sum and largest buffer).
    uint64_t upload_command_buffers = 0, upload_arenas = 0, upload_arena_bos = 0;
    uint64_t upload_arena_bytes = 0, upload_arena_used_bytes = 0;
    uint64_t command_buffer_transient_bytes = 0, peak_command_buffer_transient_bytes = 0;
};

RenderEncodeStats encode_stats() noexcept;

enum class LrzReason : uint8_t {
    On, NoDepth, NoDraws, DepthClear, ClearValue, Layout, Compare, Direction, StencilWrite,
    StencilTest, DepthExport, Coverage, DepthBounds, ShaderSideEffects, AttachmentFeedback,
    ColorWrites, Capacity, Continuation, Recovery, Discarded, Count
};

struct LrzStats {
    // Accepted pass submissions, once per pass even when split.
    std::array<uint64_t, size_t(LrzReason::Count)> passes{};
    std::array<uint64_t, size_t(LrzReason::Count)> invalidations{};
};

LrzStats lrz_stats() noexcept;

// Blocking WaitFence calls made inside Device::execute, process-wide: the submitting thread, and so
// Metal's scheduled point (released after execute returns), waited for the GPU there.
struct SubmitRetireStats {
    uint64_t calls = 0, total_ns = 0, max_ns = 0;
};
SubmitRetireStats submit_retire_stats() noexcept;

// CPU texture I/O and texture copies (W-023, W-098), process-wide, monotonic.
struct TextureTransferStats {
    // replaceRegion-class uploads: written by the CPU into an idle texture (direct); staged and
    // copied by the 2D engine in queue order because a queued or in-flight job uses the texture
    // (staged_busy) or the texture is UBWC (staged_ubwc); written by the CPU after waiting for that
    // texture's jobs only (waited: aliased backings and partial Z24S8 aspects).
    uint64_t uploads_direct = 0, uploads_staged_busy = 0, uploads_staged_ubwc = 0, uploads_waited = 0;
    uint64_t upload_bytes_direct = 0, upload_bytes_staged = 0;
    // getBytes-class readbacks: CPU copies, those that first waited for the texture's writers, and
    // UBWC readbacks through a queued 2D copy.
    uint64_t readbacks_cpu = 0, readbacks_waited = 0, readbacks_gpu = 0, readback_bytes = 0;
    // Texture-to-texture copies on the 2D engine (calls, A2D rectangles, bytes) and on the CPU by cause.
    uint64_t gpu_copies = 0, gpu_copy_blits = 0, gpu_copy_bytes = 0;
    uint64_t cpu_copies_wide_samples = 0, cpu_copies_unaligned = 0, cpu_copy_bytes = 0;
    // CPU time of the copies above: direct uploads, staging fills, readbacks, CPU texture copies.
    uint64_t cpu_upload_us = 0, cpu_staging_us = 0, cpu_readback_us = 0, cpu_copy_us = 0;
    // Busy uploads that found no staging memory and waited for the texture instead (counted in waited too).
    uint64_t uploads_staging_refused = 0;
    uint64_t uploads_joined = 0; // Staged uploads that joined the queued upload before them.
};
TextureTransferStats texture_transfer_stats() noexcept;

struct FbfSyncStats {
    uint64_t render_chunks = 0;
    uint64_t fbf_chunks = 0;
    uint64_t fbf_draws = 0;
    uint64_t full_wait_sets = 0;
    uint64_t sysmem_flushes = 0;
    uint64_t clear_invalidates = 0;
    uint64_t gmem_invalidates = 0;
    uint64_t general_discharges = 0;
    uint64_t elided = 0;
};
FbfSyncStats fbf_sync_stats() noexcept;

namespace detail {
struct Allocation;
struct Device;
struct Pipeline;
struct Commands;
struct PendingSubmission;
struct ImageCapturePlan;
struct UploadArena;
}

class RenderBuffer {
public:
    RenderBuffer() = default;
    explicit operator bool() const noexcept { return bool(allocation_); }
    uint64_t size() const noexcept;
    uint64_t gpu_address() const noexcept;
    bool is_imported() const noexcept;
    // A probe that outlives the sparse allocation without retaining its GPU addresses.
    std::function<bool()> sparse_reclaimed() const;
    std::span<std::byte> contents() const noexcept; // Empty for a sparse allocation.
    Buffer compute_binding(Engine& engine, bool read_only = false, bool cached_import = true) const;
    RenderBuffer suballocate(uint64_t offset, uint64_t length, std::shared_ptr<const void> lease) const;
    RenderBuffer with_import_lifetime(std::shared_ptr<const void> owner) const;
    // The same allocation, lease and range: what keeps the memory alive, not only its address.
    bool operator==(const RenderBuffer&) const = default;

private:
    explicit RenderBuffer(std::shared_ptr<detail::Allocation> allocation)
        : allocation_(std::move(allocation)) {}
    std::shared_ptr<detail::Allocation> allocation_;
    std::shared_ptr<const void> lease_;
    uint64_t offset_ = 0, length_ = 0;
    friend class DirectRenderEngine;
    friend struct detail::Commands;
    friend struct detail::Device;
};

struct BufferView {
    RenderBuffer buffer;
    uint64_t offset = 0;
    uint64_t length = 0; // Zero selects the rest of the buffer.
    bool operator==(const BufferView&) const = default;
};

struct Blit {
    BufferView source, destination;
    uint32_t row_bytes, rows = 1, source_pitch = 0, destination_pitch = 0;
    uint8_t fill = 0; // Only used when source is absent.
    bool byte_granular = false;
    bool needs_byte_copy() const;
};

struct SurfaceFlags {
    BufferView storage;
    uint32_t row_pitch = 0;
    uint64_t layer_stride = 0;
    bool operator==(const SurfaceFlags&) const = default;
};

struct Surface {
    BufferView storage;
    uint32_t row_pitch = 0;
    uint64_t layer_stride = 0;
    bool tiled = false;
    std::optional<SurfaceFlags> flags; // UBWC metadata for the backing image in system memory.
    uint64_t layer_bytes = 0; // Zero means the view and stride are the only bounds.
    bool operator==(const Surface&) const = default;
};

struct Attachment {
    rop::PixelFormat format = rop::PixelFormat::Invalid;
    tiler::LoadAction load = tiler::LoadAction::DontCare;
    tiler::StoreAction store = tiler::StoreAction::DontCare;
    Surface backing;
    Surface resolve;
    std::array<uint32_t, 4> clear{}; // Native RB_RESOLVE_CLEAR_COLOR, in RGBA order.
    uint8_t clear_mask = 15;
    uint8_t store_mask = 3, resolve_mask = 3; // Z24S8 depth and stencil bits.
    Surface stencil_resolve;
    // Which Metal slots use the one Z24S8 surface, independent of end actions.
    uint8_t packed_aspects = 3;
};

enum class VisibilityMode : uint8_t { Disabled = 0, Boolean = 1, Counting = 2 };

struct VisibilityQuery {
    uint64_t offset = 0;
    VisibilityMode mode = VisibilityMode::Boolean;
    bool accumulate = false; // The slot holds the result of this pass's earlier part (DirectRenderEngine::split).
};

// One programmable sample position (MTLRenderPassDescriptor -setSamplePositions:count:), in
// pixel units: x and y in [0, 1) from the pixel's top-left corner, as MTLSamplePosition.
struct SamplePosition {
    float x = 0.5f, y = 0.5f;
    bool operator==(const SamplePosition&) const = default;
};
// Metal's largest custom position count (-setSamplePositions:count: takes 2, 4 or 8).
inline constexpr uint32_t max_sample_positions = 8;
// The largest sample count whose positions the A830 takes from GRAS_SC / RB_PROGRAMMABLE_MSAA_POS:
// Turnip's sampleLocationSampleCounts are 2 and 4 (tu_device.cc sample_location_counts), and
// -[MTLDevice maxCustomSamplePositions] answers it. A pass of more samples draws at the standard ones.
// a6xx.xml has room for more (four samples a register, POS_0..3 on A8XX): tests/sample-positions measures it.
inline constexpr uint32_t max_custom_sample_positions = 4;

// The fragment sizes of a pass with a rasterization rate map: a byte for each 8 by 8 pixels, the width's logarithm
// times four plus the height's, as Vulkan's fragment shading rate attachment has it. A width or a height is one, two or four pixels.
struct ShadingRates {
    static constexpr uint32_t texel = 8, pitch_alignment = 64, max_samples = 4;
    BufferView texels;   // no buffer: a fragment for each pixel
    uint32_t width = 0, height = 0, row_pitch = 0;
};

struct RenderPass {
    uint32_t width = 0, height = 0, layers = 1, samples = 1;
    std::array<std::optional<Attachment>, 8> colors;
    std::optional<Attachment> depth, stencil;
    std::optional<tiler::Rect> render_area;
    Mode mode = Mode::Automatic;
    bool latency_sensitive = false;
    bool prefer_gmem = false;
    // Stage-boundary sampling of the vertex/fragment transition (W-157): a binned GMEM chunk of
    // this pass stamps the GPU clock between its binning pass and its first tile.
    bool stage_samples = false;
    BufferView visibility_result;
    // Custom sample positions for every draw of the pass (binning and rendering, GMEM and
    // SYSMEM). Count 0 keeps the hardware's standard positions, the ones -[MTLDevice
    // getDefaultSamplePositions:count:] answers. Positions past the pass's sample count are
    // unused; a sample without a position keeps its standard one (Metal's validation requires
    // the counts to match; without it the pass still renders).
    uint32_t sample_position_count = 0;
    std::array<SamplePosition, max_sample_positions> sample_positions{};
    ShadingRates rates;
    // Metal 26 visibilityResultType Accumulate: the pass adds its Counting results to the slots' values and ORs
    // its Boolean results into them (measured on the Mac's GPU, W-136 Q6); Reset replaces them.
    bool visibility_accumulate = false;
    // Set by encode(): the colours it left out (drop_unused_memoryless); the pipelines still name their formats.
    uint8_t unused_colors = 0;
    // Set by the engine: the colours that hold the imageblock of the pass (attach_imageblock). A pipeline that names
    // no format there leaves them alone.
    uint8_t imageblock_colors = 0;
};

struct VertexAttribute {
    vfd::VertexFormat format = vfd::VertexFormat::kInvalid;
    uint32_t offset = 0;
    uint32_t buffer_index = 0;
    friend bool operator==(const VertexAttribute&, const VertexAttribute&) = default;
};

struct VertexLayout {
    uint32_t stride = 0;
    vfd::StepFunction step = vfd::StepFunction::PerVertex;
    uint32_t step_rate = 1;
    friend bool operator==(const VertexLayout&, const VertexLayout&) = default;
};

struct PipelineDescriptor {
    gfx::ShaderSource vertex, fragment;
    std::span<const FunctionConstant> vertex_constants, fragment_constants;
    gfx::Options formats;
    std::array<VertexAttribute, vfd::kMaxAttributes> attributes;
    std::array<VertexLayout, vfd::kMaxBindings> layouts;
    rop::BlendState blend;
    std::optional<rop::PixelFormat> stencil_format;
    std::span<const LinkedAirFunction> vertex_links, fragment_links;
};

class RenderPipeline {
public:
    RenderPipeline() = default;
    explicit operator bool() const noexcept { return bool(pipeline_); }
    gfx::ProgramInfo program(gfx::Program program) const;
    // The vertex function's z is OpenGL's clip space, [-w, w] (a module of Apple's GL front end).
    bool negative_one_to_one() const;
    std::span<const gfx_air_resource> resources(gfx::Program program) const;
    // The patch a post-tessellation vertex function draws; null for every other pipeline.
    const gfx::PatchInfo* patch() const;
    // The record of tile memory the fragment function reads and writes.
    gfx::ImageblockCell imageblock() const;
    // The vertex outputs of one pass in VPC component order.
    const gfx::Linkage& linkage(gfx::Pass pass) const;
    // The driver data block a draw uploads for a stage under these bindings.
    gfx::StageUpload stage_data(gfx::Program program, const gfx::StageBindings& bindings) const;

private:
    explicit RenderPipeline(std::shared_ptr<const detail::Pipeline> pipeline)
        : pipeline_(std::move(pipeline)) {}
    std::shared_ptr<const detail::Pipeline> pipeline_;
    friend class DirectRenderEngine;
    friend struct detail::Commands;
};

struct SampledTexture {
    BufferView storage;
    tex::TextureLayout layout;
    tex::TextureView view;
    uint32_t format_word = 0;
    // Shaders may write the texture through this binding (a storage texture slot): the caller
    // binds the texture's own memory, not a read-only staging copy.
    bool writable = false;
};

struct SampledTexelBuffer {
    BufferView storage;
    tex::TypedBufferView view;
    uint32_t format_word = 0;
};

using SampledResource = std::variant<SampledTexture, SampledTexelBuffer>;

struct IndirectResources {
    struct Image { uint64_t id; SampledTexture texture; uint32_t flags; };
    std::vector<BufferView> buffers;
    std::vector<Image> images;
    std::vector<gfx::ArgumentDescriptor> samplers;
    // Indirect command buffers a shader may encode: `guest` is the address it looks their records up at.
    struct Records { uint64_t guest; BufferView storage; };
    std::vector<Records> records;
};

enum class RenderStage : uint8_t { Vertex, Fragment };

struct StageResources {
    std::array<BufferView, buffer_slots> buffers;
    std::array<std::optional<uint32_t>, buffer_slots> attribute_strides;
    // Null: unbound. A record is immutable and lives in the pass memory of the encoder that made it
    // (RenderEncoder::set_texture), so a snapshot copies 31 pointers and not 31 texture layouts.
    std::array<const SampledResource*, GFX_TEXTURE_SLOTS> textures{};
    std::array<std::optional<tex::SamplerSpec>, GFX_SAMPLER_SLOTS> samplers;
    std::array<uint32_t, GFX_SAMPLER_SLOTS> sampler_words{};
    std::shared_ptr<const IndirectResources> indirect;
    bool operator==(const StageResources&) const = default;
};
static_assert(sizeof(StageResources) <= 4096, "a binding snapshot is copied per changed stage and draw");

// The vertex amplification a draw belongs to (Metal's setVertexAmplificationCount:viewMappings:).
struct Amplification {
    uint32_t index = 0;
    uint32_t layer = 0;   // render target slice offset of this amplification
};

struct DynamicState {
    std::optional<rop::Viewport> viewport;
    Amplification amplification;
    std::optional<rop::ScissorRect> scissor;
    // The viewports 1 .. of setViewports:count:, for a vertex function that names one; null without them.
    std::shared_ptr<const std::vector<rop::ViewportScissor>> other_viewports;
    rop::RasterizerState rasterizer;
    rop::DepthStencilState depth_stencil{.depth_write_enabled = false};
    uint8_t stencil_reference = 0, back_stencil_reference = 0;
    std::array<float, 4> blend_color{};
};

// What a patch draw (Metal's drawPatches: family) reads beside its pipeline's resources. The factors
// and the indices start at their view's offset; an absent factor buffer culls every patch.
struct PatchDraw {
    BufferView factors;                 // setTessellationFactorBuffer:offset:instanceStride:
    uint64_t instance_stride = 0;
    float factor_scale = 1.0f;          // setTessellationFactorScale:, read by a pipeline that enables it.
    BufferView patch_indices;           // patchIndexBuffer, uint32 per patch
    BufferView control_point_indices;   // drawIndexedPatches: in the pipeline's index type
};

// What a command processor takes from a command's record as it is, at record_operands of the record: a kernel that
// encodes a draw writes these beside Metal's own arguments (air/0085), and so do the CPU's setters.
struct RecordOperands {
    uint32_t extents[2][32];  // bytes from each vertex, then each fragment buffer's address to its end
    uint32_t restarts;        // 1: an index of restart_index starts a strip again
    uint32_t restart_index;
    uint32_t base_vertex, base_instance;
    // The primitive type (pc_di_primtype) less that of points, 0x400 more for 32-bit indices. A command has a draw of
    // one kind; the other's instances and count are 0, as are both of a command that draws nothing.
    struct Counts { uint32_t topology, instances, count; } plain, indexed;
    uint64_t indices;
    uint32_t index_limit;     // indices from there to the buffer's end
    uint32_t unused;
};
static_assert(sizeof(RecordOperands) == 312 && offsetof(RecordOperands, indices) == 296);
inline constexpr size_t record_operands = 2248;
inline constexpr size_t record_bytes = record_operands + sizeof(RecordOperands);
// A buffer's address in a record (its stride follows), and its extent.
constexpr size_t record_buffer(bool fragment, size_t slot) { return 64 + (1 + fragment) * 512 + slot * 16; }
constexpr size_t record_extent(bool fragment, size_t slot)
{
    return record_operands + offsetof(RecordOperands, extents) + (fragment * 32 + slot) * 4;
}

// A draw of an indirect command buffer that the command processor takes from the command's record when it gets there
// (DirectRecordedDraw.hpp).
struct RecordedDraw {
    bool own_buffers = false;           // the record has its buffers; otherwise they are the encoder's
    bool plain = true, indexed = true;  // the kinds of draw the command buffer allows
    std::shared_ptr<const std::vector<BufferView>> reachable; // the memory its addresses may be in
};

struct Draw {
    RenderPipeline pipeline;
    // The bindings at the draw: an immutable snapshot, shared with every later draw no call rebound
    // the stage for. Never null in RenderEncoder::draws(); valid as long as that encoder.
    const StageResources* vertex = nullptr;
    const StageResources* fragment = nullptr;
    DynamicState state;
    vfd::Draw command;
    BufferView index_buffer, indirect_args;
    bool primitive_restart = true;
    bool provoking_vertex_last = true;
    VisibilityMode visibility_mode = VisibilityMode::Disabled;
    uint64_t visibility_offset = 0;
    uint32_t barrier_before_scope = 0;
    std::shared_ptr<const PatchDraw> patch; // Set by draw_patches().
    const RecordedDraw* recorded = nullptr; // Set by draw_recorded(); indirect_args is the record. In the encoder's memory.

    const StageResources*& bindings(RenderStage stage) { return stage == RenderStage::Vertex ? vertex : fragment; }
    const StageResources& bindings(RenderStage stage) const
    {
        return *(stage == RenderStage::Vertex ? vertex : fragment);
    }
};
static_assert(sizeof(Draw) <= 640, "a draw names its bindings, it does not hold them");

struct IndexedDraw {
    vfd::Draw command;
    BufferView indices;
    bool primitive_restart;
    bool provoking_vertex_last;
};

// The memory of one render encoder's recording: its binding snapshots, texture records and draws.
class PassArena : public BumpArena {
public:
    PassArena() noexcept : BumpArena(kind()) {}
    static Kind& kind();
};

// The draws of one encoder: contiguous, in the encoder's arena, growing by move.
class DrawArray {
public:
    DrawArray() = default;
    DrawArray(DrawArray&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)),
          capacity_(std::exchange(other.capacity_, 0)) {}
    DrawArray& operator=(DrawArray&&) = delete;
    ~DrawArray() { std::destroy_n(data_, size_); }
    Draw& append(PassArena& arena, const Draw& draw);
    // Moves next's draws behind these. Either all of them move or, if memory runs out, none.
    void take(PassArena& arena, DrawArray& next);
    void clear() { std::destroy_n(data_, std::exchange(size_, 0)); }
    std::span<Draw> span() { return {data_, size_}; }
    std::span<const Draw> span() const { return {data_, size_}; }

private:
    void reserve(PassArena& arena, size_t count);
    Draw* data_ = nullptr;
    size_t size_ = 0, capacity_ = 0;
};

// Mutable Metal encoder state. A draw points to immutable snapshots of its bindings, taken at the
// first draw after a stage changed and shared until it changes again. Recorded on one thread and
// handed over once; encode() copies everything a submission needs (Commands::access: allocations
// and leases), so the encoder can go right after it. Not copyable: draws point into its arena.
class RenderEncoder {
public:
    explicit RenderEncoder(RenderPass pass) : pass_(std::move(pass)) {}
    // The pass `make` returns, made in place: it is six kilobytes, and begins on the app's thread.
    template<std::invocable Make>
    explicit RenderEncoder(Make&& make) : pass_(make()) {}
    RenderEncoder(RenderEncoder&&) = default;
    RenderEncoder& operator=(RenderEncoder&&) = delete;
    void set_pipeline(RenderPipeline pipeline) { state_.pipeline = std::move(pipeline); }
    // The stage's bindings for the next draw, to change: the next draw takes a new snapshot. A
    // reference must not be written after that draw.
    StageResources& vertex() { return change(RenderStage::Vertex); }
    StageResources& fragment() { return change(RenderStage::Fragment); }
    const StageResources& bindings(RenderStage stage) const { return current_[size_t(stage)]; }
    void set_texture(RenderStage stage, size_t slot, SampledResource resource);
    void clear_texture(RenderStage stage, size_t slot);
    DynamicState& state() { return state_.state; }
    void set_visibility_buffer(BufferView buffer);
    void set_visibility_result_mode(VisibilityMode mode, uint64_t offset);
    void set_visibility_accumulate(bool accumulate) { pass_.visibility_accumulate = accumulate; }
    void memory_barrier(uint32_t scope, uint32_t after_stages = 0, uint32_t before_stages = 0);
    // Indirect draws read the full 16- or 20-byte Metal records at execution.
    void draw(vfd::Draw command, BufferView indices = {}, BufferView indirect = {},
              bool primitive_restart = true, bool provoking_vertex_last = true);
    void draw_indexed_batch(std::span<const IndexedDraw> batch);
    // A command of an indirect command buffer, as its `record` is when the draw runs.
    void draw_recorded(BufferView record, RecordedDraw draw, bool provoking_vertex_last = true);
    // drawPatches: and drawIndexedPatches:. The command has the patch count as vertex_count and the
    // first patch as base_vertex; the indirect record is MTLDrawPatchIndirectArguments.
    void draw_patches(vfd::Draw command, PatchDraw patch, BufferView indirect = {},
                      bool provoking_vertex_last = false);
    const RenderPass& pass() const { return pass_; }
    std::span<const Draw> draws() const { return draws_.span(); }
    std::span<const VisibilityQuery> visibility_queries() const { return visibility_queries_; }
    uint32_t trailing_barrier_scope() const { return pending_barrier_scope_; }
    // This encoder's own memory, for a record that lives as long as its texture records.
    PassArena& arena() { return arena_; }

private:
    StageResources& change(RenderStage stage)
    {
        state_.bindings(stage) = nullptr;
        return current_[size_t(stage)];
    }
    void freeze(RenderStage stage);

    RenderPass pass_;
    // Before draws_: destroyed after them.
    PassArena arena_;
    std::vector<PassArena> adopted_; // of the encoders merged into this one
    std::array<StageResources, 2> current_;
    // The next draw. A stage's snapshot is null from a binding call to the next draw.
    Draw state_;
    DrawArray draws_;
    std::vector<VisibilityQuery> visibility_queries_;
    uint32_t pending_barrier_scope_ = 0;
    friend class DirectRenderEngine;
};
static_assert(sizeof(RenderEncoder) <= 16u << 10, "an encoder is constructed per pass on the app's thread");

struct PipelineCacheStats {
    uint64_t hits = 0, compilations = 0, translations = 0;
    uint64_t lock_wait_ns = 0, compile_attempts = 0, compile_wall_ns = 0;
    uint64_t duplicate_compiles_avoided = 0, evictions = 0, resident_bytes = 0;
};

struct CommandInfo {
    Mode mode = Mode::Sysmem;
    tiler::Plan tiles;
    std::span<const uint32_t> binning, rendering, primary; // In the command stream, which the commands own.
    uint32_t manifest_entries = 0, submit_buffers = 0;
    uint32_t pinned_objects = 0;
    uint64_t tile_transfer_events = 0, tile_transfer_bytes = 0;
};

struct ChunkEncodeStats {
    uint32_t attempts = 0, lowered = 0, ib_retries = 0;
};

class RenderCommands {
public:
    std::span<const CommandInfo> streams() const;
    ChunkEncodeStats chunk_encode_stats() const;
    size_t draw_count() const;
    // The draws of the pass that no packets could be built for. The pass has every other one.
    size_t refused_draws() const;
    const std::string& refusal() const; // why the first of them was refused

private:
    std::shared_ptr<detail::Commands> commands_;
    friend class DirectRenderEngine;
};

// The renderer supplies a fenced source BO and the planner's flip/compute
// decision. The display owner supplies the lease, flip and scanout mapping.
struct PresentRequest {
    BufferView source;
    present::Surface surface;
    present::Scanout scanout;
    present::FlipGate gate;
    std::function<void(const present::Plan&, uint64_t fence, const BufferView&)> swap;
    present::DirectScanoutPresenter* presenter = nullptr;
    Buffer scanout_buffer;
};

// A Metal buffer owns its completion record across worker turns. Device::queue
// serializes updates; the release of the last entry publishes the timing and outcome.
struct RenderCompletion {
    explicit RenderCompletion(std::shared_ptr<a830::detail::timing::EndpointRecords> timing)
        : timing(std::move(timing)) {}
    bool ready() const { return pending.load(std::memory_order_acquire) == 0; }
    std::atomic<bool> discarded{false};
    // mach_absolute_time of this command's newest job the kernel accepted (0 before the first).
    std::atomic<uint64_t> last_issue{0};
    // What this command's retired jobs kept alive and its client can see go: heap ranges, no-copy memory
    // and the residency of their RenderResidencyScope. Whichever thread retires a job drops the job itself
    // later, when it leaves the engine, and may do so after the client was told of the completion. For the
    // command's owner, once nothing more is submitted for it and it is ready().
    struct Owners {
        std::shared_ptr<const void> residency;
        std::vector<std::shared_ptr<const void>> memory;
    };
    Owners take_owners() { return std::exchange(owners, {}); }

private:
    friend struct detail::Device;
    friend class DirectRenderEngine;
    std::atomic<size_t> pending{0};
    std::atomic<uint64_t> lastFence{0};
    std::shared_ptr<a830::detail::timing::EndpointRecords> timing;
    Owners owners; // Written under the device's queue, before `pending` is released.
    // The buffer's upload arena while a pass that wrote into it lives, and the transient bytes of
    // its render chunks. Only the encoding worker touches them: Metal encodes one buffer at a time.
    std::weak_ptr<detail::UploadArena> uploads;
    uint64_t transient_bytes = 0;
    bool counted = false;
};

// A frame boundary for a running GPU profile capture (DirectPerfProfile.hpp): the buffer that ends a frame
// (WindowServer's commitAndWaitUntilSubmitted, a drawable present), once all its jobs are in the ring. The frame line
// carries the highest fence this process has issued (perf::issued_fence), so a buffer without render jobs still closes
// its frame. kind: "swap" or "present". Without a capture: one relaxed load.
void profile_frame(const char* kind) noexcept;

struct RenderWorkerStats {
    uint64_t command_id = 0, draws = 0, chunks = 0;
    uint64_t bo_allocations = 0, bo_imports = 0, bo_frees = 0;
    uint64_t direct_index_draws = 0, indexed_batch_calls = 0;
    uint64_t unaligned_index_snapshots = 0, unmappable_index_snapshots = 0;
    uint64_t kernel_calls = 0, kernel_submits = 0, kernel_waits = 0, kernel_polls = 0;
    uint64_t cpu_ns = 0, wall_ns = 0;
    uint64_t pinned_objects = 0, tile_transfer_events = 0, tile_transfer_bytes = 0;
    uint64_t gpu_ticks = 0, gpu_timed_chunks = 0, gpu_submissions = 0, last_gpu_fence = 0;
    uint64_t merged_passes = 0;
    // Per reason, the render passes that ended without continuing into the next one; the Metal
    // frontend indexes it (DirectPassEnd) and the engine never writes it.
    std::array<uint64_t, 8> pass_ends{};
    ChunkEncodeStats encoding;
    void record(const RenderCommands& commands);
};

// Holds the caller's resource-use bookkeeping alongside a pending render submission.
class RenderResidencyScope {
public:
    explicit RenderResidencyScope(std::shared_ptr<const void> residency,
                                  std::shared_ptr<RenderCompletion> completion = {},
                                  RenderWorkerStats* stats = nullptr);
    ~RenderResidencyScope();
    RenderResidencyScope(const RenderResidencyScope&) = delete;
    RenderResidencyScope& operator=(const RenderResidencyScope&) = delete;
    static RenderWorkerStats* worker_stats() { return active_ ? active_->stats_ : nullptr; }

private:
    friend struct detail::Device;
    static thread_local std::shared_ptr<const void> current_;
    static thread_local std::shared_ptr<RenderCompletion> completion_;
    static thread_local RenderResidencyScope* active_;
    std::shared_ptr<const void> previous_;
    std::shared_ptr<RenderCompletion> previous_completion_;
    RenderResidencyScope* previous_scope_;
    RenderWorkerStats* stats_;
    uint64_t cpu_start_ = 0, wall_start_ = 0;
    void pause();
    void resume();
};

class DirectRenderEngine {
public:
    DirectRenderEngine(std::shared_ptr<a830::detail::Transport> transport, IovaWindow aperture);
    DirectRenderEngine(mach_port_t connection, IovaWindow aperture);
    DirectRenderEngine(SharedTransport transport, IovaWindow aperture);
    ~DirectRenderEngine();
    DirectRenderEngine(const DirectRenderEngine&) = delete;
    DirectRenderEngine& operator=(const DirectRenderEngine&) = delete;

    // The aperture is reserved exclusively for this engine. CPU callers
    // synchronize access to buffers with encode/submit and the display lease.
    RenderBuffer allocate(size_t bytes);
    // Addresses that get memory page by page. Until bind_pages gives a page some, it reads as zeros and keeps nothing. No CPU view.
    // bind_pages: the pages, ascending, get those of `memory`, or lose what they have. The caller has waited for the jobs that use them.
    bool sparse_supported() const;
    RenderBuffer allocate_sparse(size_t bytes);
    void bind_pages(const RenderBuffer& sparse, const RenderBuffer& memory, std::span<const tex::PagePair> pages);
    size_t max_buffer_length() const;
    RenderBuffer import(std::span<std::byte> pages, std::shared_ptr<const void> owner,
                        bool read_only = false, uint64_t cpu_tag = 0);
    RenderBuffer import_linear_image(std::span<std::byte> bytes, std::shared_ptr<const void> owner);
    // Prepare an exact-tail A8 sample. The caller executes the returned copy
    // after producer retirement and before sampling the replacement view.
    std::optional<Blit> stage_a8(SampledTexture& texture);
    RenderPipeline create_render_pipeline(const PipelineDescriptor& descriptor);
    RenderPipeline create_render_pipeline(const PipelineDescriptor& descriptor, const DirectShaderArchiveAccess& archive);
    PipelineCacheStats cache_stats() const;
    PipelineCacheStats try_cache_stats() const;
    RenderCommands encode(const RenderEncoder& encoder);
    // Render pass merging, Freedreno's batch per framebuffer in Metal's form: a render encoder that
    // follows another one in the same command buffer, with nothing recorded between them, continues
    // the earlier GPU pass when the boundary carries no work. The caller keeps the earlier encoder
    // open, replays the later one into its own encoder and merges them; any refusal ends the earlier
    // pass first. Three checks, in the order the caller can make them:
    //  - can_stay_open: the pass has no visibility queries and no trailing barrier, and no draw
    //    can store memory, so nothing a later replay reads can depend on its execution;
    //  - targets_match: the later pass renders to the same attachments (format, backing, size,
    //    samples, layers, area, mode), starts from their contents (Load or DontCare) and repeats
    //    every resolve the earlier pass performs into the same resolve surface; a load/store/resolve
    //    action difference is reported separately (actions) for the pass-end statistics;
    //  - merge: the later draws need no boundary either (no visibility queries, no barrier before the
    //    first draw, no draw that can store memory or that binds attachment memory or an earlier
    //    resolve target). It appends the later draws, takes over the pass memory they point to and
    //    ends with the union of both passes' store and resolve actions: the later encoder has no
    //    draws and no bindings then. On refusal neither changes.
    enum class TargetsMatch : uint8_t { match, targets, actions };
    static TargetsMatch match_targets(const RenderEncoder& into, const RenderEncoder& next);
    static bool can_stay_open(const RenderEncoder& encoder);
    static bool targets_match(const RenderEncoder& into, const RenderEncoder& next);
    static bool merge(RenderEncoder& into, RenderEncoder& next);
    // Whether a draw recorded so far can write `buffer`: work the caller must see done before it reads it.
    static bool writes(const RenderEncoder& encoder, const RenderBuffer& buffer);
    // Ends a pass at the draws recorded so far, so that they can run before the rest is known (an indirect
    // command buffer they encode): returns the pass with them, which keeps every attachment's contents, and
    // leaves `encoder` as the pass that goes on from there with the state bound now, the original store and
    // resolve actions, and visibility counts that add up. A memoryless attachment gets memory for both.
    RenderEncoder split(RenderEncoder& encoder);
    // Synchronously retires all chunks. The queue owner may call this from its
    // command-buffer worker. A swap callback runs in queue order and must
    // not reenter submit on this engine. Returns the final ABI fence or zero
    // for a no-op.
    uint64_t submit(const RenderCommands& commands, const PresentRequest* display = nullptr);
    // Pipelines eligible render chunks up to the ring and transient bounds,
    // retiring older jobs on pressure. Call drain() before CPU reads,
    // compute/event/present boundaries, or command-buffer completion.
    uint64_t submit_pipelined(const RenderCommands& commands);
    void drain();
    // For a sealed Metal buffer. A bounded wait sleeps without renderer
    // locks. Reconciliation retires only the issued prefix through its fence.
    IOReturn retire_completion(const RenderCompletion& completion, uint64_t timeout_ns,
                               uint64_t& observed_mach);
    // Non-blocking retirement poll (host tests and probes): retires what the
    // kernel has completed, without a blocking wait.
    void poll_completed(bool ready_hint = false);
    bool note_unverified_completion(const RenderCompletion& completion);
    // Hands queued work to the kernel for Metal's submitted point. Admission
    // may wait for capacity. False when pending writes need CPU copy-back.
    bool submit_queued();
    void drain_if_written(const RenderBuffer& buffer);
    // Whether queued or running work writes `buffer`: what drain_if_written would wait for.
    bool write_pending(const RenderBuffer& buffer) const;
    // Retires the jobs through the last one that reads or writes `buffer`, before a CPU write.
    void drain_if_used(const RenderBuffer& buffer);
    size_t pending_count() const;
    BatchStats batch_stats() const;
    bool recovery_pending() const;
    // The runtime trace trigger companion to submit()/encode_pass(); host tests
    // inject the trigger and output paths through this.
    RuntimeTrace& trace() noexcept { return trace_; }
    uint64_t blit(const Blit& operation);
    uint64_t blit(std::span<const Blit> operations);
    uint64_t blit(const Blit& operation, const char* origin);
    uint64_t blit(std::span<const Blit> operations, const char* origin);
    uint64_t blit_pipelined(std::span<const Blit> operations, const char* origin);
    // Compute work that Engine::encode made an IB of, run after everything queued before it and before everything queued after
    // it, in the same kernel job where one is open: Metal's order between encoders at the price of a barrier, not of a submission
    // and a wait. Its buffers and textures must come from RenderBuffer::compute_binding. One job takes at most job_dispatches
    // dispatches, unless this work alone has more. Does not wait; completion is that of the job, like a render pass's.
    uint64_t submit_compute(Engine::Encoded work, size_t dispatches, size_t job_dispatches);
    // CPU bytes into (upload) or out of a texture region at this point of the queue. An upload
    // writes an idle, uncompressed texture directly; otherwise it fills a transient staging plane
    // and queues a 2D-engine copy after the work already queued (no wait). An aliased backing
    // (Transfer::aliased) is written before returning, after waiting for that texture's jobs only.
    // A readback waits only for the jobs that write the texture, and copies without presentation_order: later GPU writers are
    // the caller's to keep out. Command buffers run on one worker, which submits nothing during its own copy; for getBytes
    // Metal has the application complete every write to the texture first.
    void transfer_texture(const tex::Transfer& transfer, const RenderBuffer& texture,
                          void* linear, bool upload);
    // A texture-to-texture copy of the same region size and format class, queued after the work
    // already queued: 2D-engine copies image by image and plane by plane. Only a tiled MSAA block
    // wider than 128 bits or a linear plane the 2D engine cannot address (base or pitch not a
    // multiple of 64 bytes) is copied by the CPU, after waiting for the two textures' jobs only.
    void copy_texture(const tex::Transfer& from, const RenderBuffer& source,
                      const tex::Transfer& to, const RenderBuffer& destination);
    void resync();
    bool lost() const;

private:
    struct BlitCommands;
    BlitCommands encode_blits(std::span<const Blit> operations, const char* origin);
    uint64_t submit_blits_locked(const BlitCommands&, std::vector<detail::PendingSubmission>& retired,
                                 bool trace_submit, bool pipelined = false);
    struct Refusals;
    RenderCommands encode_pass(const RenderEncoder& encoder, bool allow_empty_elision = true,
                               bool allow_color_gmem = true, const Refusals* refusals = nullptr);
    uint64_t trace_pass(const RenderPass& pass, Mode mode, std::span<const Draw> draws,
                        const RuntimeTrace::PassOptions& options, const char* why = "");
    std::unique_ptr<detail::ImageCapturePlan> build_image_capture_plan(
        const detail::Commands& commands, const RenderPass& pass,
        std::span<const Draw> original_draws, std::span<const Draw> draws,
        Mode mode, uint64_t pass_id) const;
    void upload_texture_locked(const tex::Transfer& transfer, const RenderBuffer& texture, const void* linear,
                               std::vector<detail::PendingSubmission>& retired);
    // Gives presentation_order back once the copy is queued: it waits and copies without it.
    void read_texture(const tex::Transfer& transfer, const RenderBuffer& texture, void* linear,
                      std::unique_lock<std::mutex>& order, std::vector<detail::PendingSubmission>& retired);
    bool copy_ubwc_to_linear_locked(Surface image, uint32_t width, uint32_t height,
                                    tex::Format format, std::vector<std::byte>& out,
                                    std::vector<detail::PendingSubmission>& retired);
    bool readback_surface_locked(const Surface& surface, uint32_t width, uint32_t height,
                                 tex::Format format, std::vector<std::byte>& out, std::string& reason,
                                 std::vector<detail::PendingSubmission>& retired);
    bool readback_sampled_texture_locked(const SampledTexture& texture, std::vector<std::byte>& out,
                                         std::string& reason, std::vector<detail::PendingSubmission>& retired);
    void snapshot_feedback_textures_locked(detail::ImageCapturePlan& plan,
                                           std::vector<detail::PendingSubmission>& retired);
    void capture_pass_images_locked(detail::ImageCapturePlan& plan,
                                    std::vector<detail::PendingSubmission>& retired);
    std::shared_ptr<detail::Device> device_;
    RuntimeTrace trace_;
};

} // namespace render
} // namespace piano::a830
