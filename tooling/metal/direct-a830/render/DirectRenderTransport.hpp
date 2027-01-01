/* SPDX-License-Identifier: MIT */
#pragma once

#include "DirectRenderEngine.hpp"
#include "DirectPassCoverage.hpp"
#include "DirectRenderCache.hpp"
#include "../iokit.hpp"
#include "../transport.hpp"
#include "DirectPerfProfile.hpp"
#include "../HostImport.hpp"
#include "../tex/SparseTiles.hpp"
#include "../RegisterTable.hpp"
#include "../WordStream.hpp"
#include "../sysmem/DirectSysmemPass.hpp"

#include <dispatch/dispatch.h>
#include <atomic>
#include <chrono>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <stdexcept>

namespace piano::a830::render::detail {

struct BoRelease {
    uint64_t handle, address, bytes;
    bool imported;
    uint64_t sequence = 0; // NativeAdrenoAbiBoFreeReply's, once the kernel took the object over
};

enum class IovaPlacement { Low, SingleIb, High };
enum class TransientReuse { Cached, Fresh };

struct Memory {
    Memory(std::shared_ptr<a830::detail::Transport> transport, IovaWindow aperture);
    ~Memory();
    Memory(const Memory&) = delete;
    Memory& operator=(const Memory&) = delete;
    uint64_t reserve(uint64_t length, IovaPlacement placement);
    void release(uint64_t address, uint64_t length);
    // Gives one BO (the list's only node) to the kernel. One that unfinished jobs can reach is the kernel's to finish; only its
    // addresses stay out of free_ranges until the progress page says it did.
    void free_bo(std::list<BoRelease>& bo, std::atomic<uint64_t>* sparse_sequence) noexcept;
    bool reclaimed(uint64_t sequence) const noexcept
    {
        return !sequence || (progress && __atomic_load_n(&progress->reclaimed, __ATOMIC_ACQUIRE) >= sequence);
    }
    // The kernel already published this fence's success. Otherwise WaitFence has the outcome.
    bool completed(uint64_t queue, uint64_t fence) const noexcept
    {
        return NativeAdrenoAbiFenceSucceeded(progress, queue, fence);
    }

    std::shared_ptr<a830::detail::Transport> transport;
    NativeAdrenoAbiParams params{};
    NativeAdrenoAbiDeviceInfo gpu{};
    uint64_t max_bo_bytes = 0;
    uint32_t pin_limit = 0;  // Query’s resource pin ceiling.
    std::atomic<uint64_t> transient_allocs{0}, transient_unmaps{0};
    std::mutex mutex;
    std::map<uint64_t, uint64_t> free_ranges;
    std::list<BoRelease> deferred_frees; // the kernel owns these objects; the addresses are not free yet

private:
    void release_locked(uint64_t address, uint64_t length);
    void collect_reclaimed_locked() noexcept;

    const NativeAdrenoAbiProgress* progress = nullptr;
};

struct Allocation {
    std::shared_ptr<Memory> memory;
    std::shared_ptr<const void> owner;
    std::shared_ptr<a830::detail::HostImport> host;
    std::byte* cpu = nullptr;
    uint64_t handle = 0, address = 0, mapped = 0, length = 0, tag = 0;
    uint32_t token = 0;
    bool imported = false, read_only = false, transient = false;
    bool sparse = false; // Addresses that get memory page by page (Device::bind_pages), and no CPU view.
    // Taken by an UploadArena stream (its bytes are charged once by UploadArena::claim).
    bool arena = false;
    // Render queue lock. Several chunks and fences can pin the same backing.
    size_t transient_refs = 0;
    bool measuring_transient = false;
    uint64_t named_by = 0; // The last batched job whose manifest names this BO (its manifest_seq).
    // Reserve the release record before acquiring a kernel handle.
    std::list<BoRelease> deferred_free;
    std::shared_ptr<std::atomic<uint64_t>> sparse_sequence; // Until BoFree succeeds the heap cannot reuse any remaining tiles.
    ~Allocation();
};

bool allocations_alias(const Allocation* left, const Allocation* right);
uint64_t skipped_gmem_transfer_events() noexcept;
uint64_t vsc_fallback_count() noexcept;
uint64_t vsc_pitch_growth_count() noexcept;
uint64_t elided_sysmem_passes() noexcept;
uint64_t folded_sysmem_sync_pairs() noexcept;
uint64_t reused_blit_transient_bos() noexcept;

struct Access {
    std::shared_ptr<Allocation> allocation;
    uint32_t flags = 0;
};


struct DescriptorTrace {
    size_t draw;
    const char* stage;
    gfx::GpuRange heap, data, root, input_attachments;
    std::vector<uint8_t> kinds;
    uint32_t buffer_mask = 0, written_buffers = 0;
    uint64_t emitted_heap = 0, emitted_input_attachments = 0;
    bool input_attachments_gmem = false;
};

struct SubmitTraceMeta {
    uint32_t width = 0, height = 0;
    uint32_t draw_count = 0;
    uint32_t ablate_mask = 0;
    const char* mode = "blit";
    std::string pipelines;
    // Optional blit submit metadata (populated when mode == "blit").
    const char* blit_origin = nullptr;
    const char* blit_kind = nullptr;
    uint32_t blit_ops = 0;
    uint32_t blit_chunks = 0;
    uint32_t blit_ib_dwords = 0;
    uint32_t blit_src_pitch = 0;
    uint32_t blit_dst_pitch = 0;
    uint64_t blit_bytes = 0;
    uint64_t blit_src = 0;
    uint64_t blit_dst = 0;
};

// The parts of a chunk's SubmitJob record that are fixed when the chunk is sealed. The record itself has room for the largest job
// (4.5 KB); held by value it made every pass allocate, copy and free a block the allocator returns to the kernel each time. Its
// access entries follow from Chunk::accesses, so submit_record() writes them on the submitting stack.
struct ChunkWire {
    uint32_t buffer_count = 0, access_count = 0, manifest_flags = 0;
    uint64_t queue = 0, wait_fence = 0;
    std::vector<NativeAdrenoAbiSubmitBuffer> buffers; // buffer_count entries
    void add(const NativeAdrenoAbiSubmitBuffer& buffer)
    {
        buffers.push_back(buffer);
        ++buffer_count;
    }
};

struct Chunk {
    ChunkWire wire;
    std::vector<uint64_t> pins;
    std::vector<Access> accesses;
    std::vector<Allocation*> surface_writes; // The BOs of accesses that work after this chunk can find written (seal_chunk).
    std::unique_ptr<std::unordered_map<const Allocation*, size_t>> access_indices;
    std::vector<std::shared_ptr<Allocation>> pooled_bos;
    std::shared_ptr<Allocation> overflow;
    struct TransferVisibility {
        const std::byte* table;
        std::array<uint32_t, tiler::num_vsc_pipes> masks;
        uint32_t transfers_per_tile;
    };
    std::unique_ptr<TransferVisibility> transfer_visibility; // The VSC BO owns the table.
    struct BatchSync {
        // The first packet of the synchronization before the pass's attachments and of the one that closes it.
        // Its header, or a NOP over the packets the boundary does not need, is written before each submission (fold_batch_sync).
        struct Section {
            uint32_t* header;
            uint32_t run, skip;
        } head, tail;
        // The pass's attachment registers, in Commands::attachment_words: the stream may be write-combined.
        size_t attachments_begin, attachments_end;
    };
    std::optional<BatchSync> batch_sync;
    struct Lrz {
        uint64_t generation;
        Allocation* storage; // Owned by accesses.
        lrz::Layout layout;
        uint32_t layers;
        uint16_t uncovered_clear;
        // A stale pass uses its existing IBs with the optional sections skipped.
        std::vector<std::pair<uint32_t*, uint32_t>> patches;
        bool invalidated = false;
    };
    std::unique_ptr<Lrz> lrz;
    // The visibility stream pitches this chunk's binning pass was built with (0: the initial ones).
    uint32_t vsc_draw_pitch = 0, vsc_prim_pitch = 0;
    unsigned vsc_overflow_flags = 0;
    std::byte* timestamps = nullptr; // Owned by the primary IB in accesses.
    uint64_t timestamp(unsigned endpoint) const noexcept
    {
        // finish_chunk places the pair at a 64-byte-aligned offset. A hint
        // can sample it while the GPU (or its host mock) writes the endpoint.
        return __atomic_load_n(reinterpret_cast<const uint64_t*>(timestamps) + endpoint, __ATOMIC_RELAXED);
    }
    // Begin and end; a stage-split chunk adds the binning-end stamp as a third sample.
    uint8_t timestamp_count = 2;
    // A chunk of a render pass sampled at its vertex/fragment boundaries (RenderPass::stage_samples).
    enum class StageStamps : uint8_t { none, split, draws, drawless };
    StageStamps stage_stamps = StageStamps::none;
    std::unique_ptr<perf::Sample> perf; // Per-pass counters while a GPU profile capture runs (DirectPerfProfile.hpp).
    uint64_t trace_pass = 0;
    uint64_t extra_private_bytes = 0;
    // Mapped bytes of this chunk's temporary BOs, plus the upload arena BOs it was the first
    // built chunk to use (each arena BO is charged once, see UploadArena).
    uint64_t transient_bytes = 0;
    std::vector<Allocation*> transient_bos; // Lifetime held by accesses.
    uint32_t private_scratch_waits_elided = 0;
    uint64_t trace_draw_ib = 0;
    std::vector<DescriptorTrace> descriptor_trace;
    std::optional<SubmitTraceMeta> submit_meta;
    bool trace_matched = false;
    bool submitted = false;
    bool retired_ok = false;
    bool staging_imports = false;
    // The IB supplies its own cache and execution boundaries, so it may
    // share one kernel job with the chunks around it.
    bool batchable = false;
    // The compute engine's IB and what it reaches (submit_compute). It may be recycled once the kernel reported the job's end,
    // completed or discarded; ~Commands keeps it for good when it never did.
    std::shared_ptr<void> compute;
    size_t dispatches = 0, job_dispatches = 0;
    bool settled = false;
    // IBs after the primary in wire order: the 2D copies of the pass's staged stores
    // (append_edge_stores). The submit trace tags them "edge-store".
    uint32_t edge_store_ibs = 0;
};

// descriptors=1 is also a pre-submit debug gate: the PM4 bases and every
// descriptor they select must name memory covered by this chunk's live manifest.
void validate_descriptors(const Chunk& chunk);

// The chunk's whole SubmitJob record, manifest entries included.
NativeAdrenoSubmitCommands submit_record(const Chunk& chunk);

struct ColorOutput {
    gfx::GpuRange range;
    rop::PixelFormat format;
    uint32_t row_pitch;
    bool tiled;
};

struct CapturedColor0 {
    rop::PixelFormat format = rop::PixelFormat::Invalid;
    tiler::LoadAction load = tiler::LoadAction::DontCare;
    tiler::StoreAction store = tiler::StoreAction::DontCare;
    Surface surface;
    uint64_t iosurface_id = 0;
    uint64_t bo_handle = 0;
    bool present = false;
    bool is_resolve = false;
    bool readable = false;
    const char* skip_reason = nullptr;
};

struct CapturedTexture {
    std::string slot;
    SampledTexture texture;
    uint64_t iosurface_id = 0;
    uint64_t bo_handle = 0;
    uint64_t offset = 0;
    uint32_t width = 0, height = 0;
    uint32_t mip = 0, layer = 0;
    uint32_t row_pitch = 0;
    uint32_t metal_format = 0;
    tex::LayoutMode mode = tex::LayoutMode::linear;
    bool overlaps_color0 = false;
    bool blocked = false;
    bool msaa = false;
    bool buffer_type = false;
    std::vector<std::byte> pre_pass_pixels;
    bool pre_pass_ready = false;
};

struct ImageCapturePlan {
    uint64_t pass_id = 0;
    Mode mode = Mode::Sysmem;
    uint32_t width = 0, height = 0, samples = 1, layers = 1;
    uint32_t draw_count = 0;
    std::optional<tiler::Rect> render_area;
    rop::ScissorRect scissor_union{};
    uint32_t distinct_scissors = 0;
    int32_t vp_x = 0, vp_y = 0, vp_w = 0, vp_h = 0;
    std::string pipelines;
    CapturedColor0 color0;
    std::vector<CapturedTexture> textures;
};

// The upload arena of one Metal command buffer, Turnip's per-command-buffer sub_cs
// (tu_cmd_buffer.cc:4153, tu_cs_alloc tu_cs.cc:418): every chunk of every render pass encoded
// under the buffer suballocates its descriptors, constants, root tables, program copies and
// shader private memory here, outside a RenderResidencyScope every encode has its own. Lifetime:
// each Commands that wrote into it holds it, and a PendingSubmission holds its Commands until
// retire_prefix pops the job, so every BO stays mapped until the last job that reads any part
// of it has retired. Only then (the last holder's destructor) do the BOs return to the transient
// pool, and never when a reader was submitted without retiring OK. Charge: a BO's mapped bytes
// enter the transient budget once, through the first chunk built on it (claim). Written only by
// the encoding thread of its command buffer; holders may drop it on any thread.
// What the command words of a command buffer took, by the size of its first IB: a frame has command buffers of one
// clear and of a hundred passes, and none of them must take the other's BO. The first BO is the smaller extent of the
// last two that began alike, so where these differ the stream starts small and grows.
class WordSteps {
public:
    static unsigned kind(uint64_t first_bytes) noexcept;
    uint64_t first(unsigned kind) const noexcept;
    void learn(unsigned kind, uint64_t extent) noexcept;

private:
    static constexpr unsigned kinds = 12;
    struct Extents {
        std::atomic<uint64_t> last{0}, before{0};
    };
    std::array<Extents, kinds> extents_;
};

struct UploadArena {
    // Uploads and command words each have a stream BO of their own, because both grow while a pass is encoded
    // (Turnip's cs and sub_cs).
    struct Stream {
        std::shared_ptr<Allocation> current; // the BO small allocations bump into
        uint64_t used = 0, step = 0;
        uint64_t before = 0; // bytes used in earlier stream BOs
        uint64_t extent = 0; // words: the BO size that would have held every IB and the room it asked for
    };
    // Small allocations share stream BOs that double from the size the previous arena used
    // (Turnip's next_bo_size doubling, tu_cs.cc:509-512, starting where the last one ended as
    // tu_cs_reset keeps the largest BO, tu_cs.cc:559-565); larger ones get an exact BO.
    static constexpr uint64_t first_step = 64u << 10, max_step = 1u << 20;
    // A GPU-written range never shares a cache line with bytes the CPU writes for a later
    // chunk while an earlier job still runs (inferred bound above the UCHE / CPU line sizes).
    static constexpr uint64_t write_isolation = 256;
    struct Mark {
        struct At {
            const Allocation* bo = nullptr;
            uint64_t used = 0;
        } uploads, words;
    };
    struct Range {
        std::shared_ptr<Allocation> bo;
        uint64_t offset = 0;
    };
    UploadArena(std::weak_ptr<Device> device, uint64_t step) : device(std::move(device)), uploads{.step = step} {}
    ~UploadArena();
    UploadArena(const UploadArena&) = delete;
    UploadArena& operator=(const UploadArena&) = delete;
    Range allocate(Device& device, uint64_t bytes, uint32_t alignment, bool gpu_writes);
    Mark mark() const noexcept { return {{uploads.current.get(), uploads.used}, {words.current.get(), words.used}}; }
    // Drops what a chunk attempt wrote after the mark; that attempt was never submitted.
    void rewind(Mark mark) noexcept
    {
        uploads.used = uploads.current.get() == mark.uploads.bo ? mark.uploads.used : 0;
        words.used = words.current.get() == mark.words.bo ? mark.words.used : 0;
    }
    uint64_t claim() noexcept { return std::exchange(uncharged, 0); }

    std::weak_ptr<Device> device;
    std::vector<std::shared_ptr<Allocation>> bos; // every BO, in allocation order
    Stream uploads, words;
    uint64_t uncharged = 0;
    std::atomic<bool> unretired{false};

private:
    std::shared_ptr<Allocation> take(Device& device, uint64_t bytes, bool single_ib);
    // The next BO of the command words, for at least `bytes`.
    void next_words(Device& device, uint64_t bytes);
    unsigned word_class = 0; // WordSteps
    friend class ArenaWords;
};

struct EncodeScratch;

// The words of one IB, written where the GPU reads them: the end of the arena's word stream. One is open at a
// time. The words belong to the arena when close() returns; without it the arena takes them back.
class ArenaWords final : public a830::detail::WordStream {
public:
    static constexpr uint64_t alignment = 64;
    // `count` is what the caller expects; a stream that outgrows its BO moves to a larger one.
    ArenaWords(Device& device, UploadArena& arena, size_t count);
    uint64_t address() const noexcept { return bo_->address + begin_; }
    const std::shared_ptr<Allocation>& bo() const noexcept { return bo_; }
    // `bytes` from the first word belong to the IB, the words when it is 0.
    void close(size_t bytes = 0) noexcept;

private:
    void grow(size_t count) override;
    void open(size_t count);
    Device& device_;
    UploadArena& arena_;
    std::shared_ptr<Allocation> bo_;
    uint64_t begin_ = 0;
};

// A chunk's primary IB. Its time stamps follow it in the same BO (Device::finish_chunk), which a job's manifest leaves
// out of the surfaces it names as written.
struct PrimaryWords {
    PrimaryWords(Device& device, UploadArena& arena, size_t count) : words(device, arena, count) {}
    // After the thread selection: the stamps are written by BR.
    void started()
    {
        start = words.size();
        a830::detail::timing::append_start_sample(words);
    }
    void split()
    {
        stage_split = words.size();
        a830::detail::timing::append_stage_split(words);
    }
    ArenaWords words;
    size_t start = 0;
    std::optional<size_t> stage_split; // of a binned pass sampled at its stages
};

struct Commands {
    std::weak_ptr<Device> device;
    // Before chunks: destroyed after them, so the arena sees their BO references gone.
    std::shared_ptr<UploadArena> uploads;
    mutable std::vector<std::shared_ptr<const void>> suballocations;
    std::vector<Chunk> chunks;
    std::vector<std::shared_ptr<Allocation>> staging_bos;
    std::shared_ptr<Allocation> blit_writeback; // Shared by this command's GPU blit chunks.
    std::vector<CommandInfo> info;
    a830::detail::HeapWords attachment_words; // Chunk::BatchSync
    ChunkEncodeStats chunk_encode_stats;
    std::optional<LrzReason> lrz_reason; // Render passes only.
    size_t lrz_write_draws = 0; // The draws, from the pass's first, that may feed LRZ.
    size_t draw_count = 0;
    size_t refused_draws = 0; // left out of the pass, with the reason of the first
    std::string refusal;
    std::vector<ColorOutput> colors;
    std::vector<Access> transfer_accesses;
    std::vector<std::function<void()>> before, after;
    // A linear surface that the tile engine cannot write in place is rendered into a padded staging
    // BO (stage_edges). The GPU copies the stored rectangle back in IBs appended to the pass's last
    // chunk, so the pass and its copy are one kernel job, the surface's last writer (append_edge_stores).
    struct EdgeStore {
        BufferView original;
        RenderBuffer staging;
        uint32_t pitch = 0, staging_pitch = 0, layers = 1;
        uint64_t stride = 0, staging_stride = 0;
        uint32_t x_bytes = 0, y = 0, width_bytes = 0, height = 0;
    };
    std::vector<EdgeStore> edge_stores;
    // A small texture upload whose chunk is still queued takes the uploads to the same texture that follow it: one stream, one
    // staging BO (DirectRenderEngine::upload_texture_locked). Used under queue while the chunk is the batch's last.
    struct OpenUpload {
        static constexpr size_t max_copies = 16, staging_bytes = 4096, max_upload_bytes = 1024;
        static constexpr size_t stream_bytes = 4096 - 64; // The stream's room in the arena.
        const Allocation* target; // Owned by the chunk's accesses, as the two below.
        Allocation* staging;
        Allocation* primary;
        uint64_t used;
        uint64_t stream; // The stream's offset in primary.
        std::vector<sysmem::ColorCopy> copies;
    };
    std::unique_ptr<OpenUpload> open_upload;
    std::vector<Blit> texture_uploads;
    std::unique_ptr<RenderPass> empty_sysmem_pass; // Rebuild if submit attaches a presentation.
    std::unique_ptr<ImageCapturePlan> image_capture;
    uint32_t width = 0, height = 0;
    uint64_t trace_pass = 0;
    RuntimeTrace::PassOptions trace_options{};
    size_t stage_preparations = 0, reused_stages = 0;
    uint64_t program_upload_bytes = 0, blob_upload_bytes = 0;
    bool attachment_backings_changed = false;
    bool automatic_blend_gmem = false;
    std::optional<unsigned> count_coverage; // select_mode: the slot of PassCoverage to count this pass into
    const char* mode_reason = ""; // select_mode's deciding condition, for pass traces
    bool allow_empty_elision = true;
    bool issued_once = false; // Guard repeated use of the same timestamp and scratch addresses under queue.
    ~Commands();
    RenderBuffer allocate_staging(Device& device, uint64_t bytes);
    Access access(const BufferView& view, uint32_t flags) const;
    const Pipeline& pipeline(const RenderPipeline& handle) const;
};

struct PendingSubmission {
    std::shared_ptr<Commands> commands;
    std::shared_ptr<const void> residency;
    size_t chunk = 0;
    uint64_t fence = 0;
    size_t primary_buffer = 0; // Index in the batched wire of its executable IB.
    std::shared_ptr<RenderCompletion> completion;
    RenderWorkerStats* stats = nullptr; // Owned by the retained command-buffer residency.
    a830::detail::SubmitQueues::Lease queue; // Null for work of no Metal queue.
    bool discarded = false; // Set as it retires: a recovery dropped its job.
};

// What lies between two neighbours of one job. Every SYSMEM pass ends with CCU_CLEAN_COLOR, CCU_CLEAN_DEPTH, CACHE_CLEAN and a
// wait (end_pass), then CACHE_INVALIDATE7 and a wait: BatchSync::tail. The next one begins with the same cleans, the CCU and UCHE
// invalidates and a wait: BatchSync::head. Only registers and time stamps of the CP lie between them, so nothing is dirty at the
// head, and what the tail invalidates the head invalidates again before the first draw. Turnip emits a clean or an invalidate
// once and then drops it from what is pending (tu_flush_for_access, tu_cmd_buffer.cc:5832 at cecc0e96d).
enum class Boundary : uint8_t {
    Isolated,        // The job ends here, or one of the two has other work than draws over loaded and stored attachments.
    ReadAfterWrite,  // The three true dependencies keep every packet.
    WriteAfterRead,
    WriteAfterWrite,
    Independent,     // No tail, and a head without its CCU cleans: one clean, one invalidate and a wait after each remain.
    SameTargets,     // The attachments keep their place in the CCU, as between two draws: neither tail nor head.
};
constexpr bool shares_sync(Boundary boundary) { return boundary >= Boundary::Independent; }
Boundary boundary(const PendingSubmission& older, const PendingSubmission& newer);

struct TransientCredit {
    using Clock = std::chrono::steady_clock;
    static constexpr auto sample_period = std::chrono::milliseconds(250);
    static constexpr uint64_t batch_bytes = 16u << 20;

    void observe(uint64_t demand, Clock::time_point now, uint64_t limit);
    uint64_t current(Clock::time_point now, uint64_t limit) const;

    Clock::time_point last_demand{};
    uint64_t recent_bytes = 0;
};

// The transient pool's clock: TransientCredit::Clock's time base, read from the commpage, a few milliseconds behind it. The pool
// keeps a BO for sample_period and stamps several per render pass; a kernel entry per stamp cost more than the recycling.
inline TransientCredit::Clock::time_point pool_now() noexcept
{
    return TransientCredit::Clock::time_point(std::chrono::nanoseconds(clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW_APPROX)));
}

// Device::queue. Its owner is the one thread that queues, submits or waits, and stays that until unlock(). For a kernel call
// that can take long (SubmitJob, a blocking WaitFence) it leaves the lists alone, KernelCall: whoever waited for a fence
// that has ended reaps it meanwhile, Retire. A Retire holder makes no such call and starts no work; it takes jobs from the
// front of `pending` and nothing else, so an owner looks at `pending` again after its call.
class QueueLock {
public:
    void lock()
    {
        owner_.lock();
        lists_.lock();
    }
    bool try_lock()
    {
        if (!owner_.try_lock())
            return false;
        if (lists_.try_lock())
            return true;
        owner_.unlock();
        return false;
    }
    void unlock()
    {
        lists_.unlock();
        owner_.unlock();
    }

    class KernelCall {
    public:
        explicit KernelCall(QueueLock& queue) : lists_(queue.lists_) { lists_.unlock(); }
        ~KernelCall() { lists_.lock(); }
        KernelCall(const KernelCall&) = delete;
        KernelCall& operator=(const KernelCall&) = delete;

    private:
        std::mutex& lists_;
    };
    class Retire {
    public:
        explicit Retire(QueueLock& queue) : lock_(queue.lists_) {}

    private:
        std::lock_guard<std::mutex> lock_;
    };

private:
    std::mutex owner_, lists_; // in this order
};

struct Device {
    // NativeAdrenoSubmit::slotLocked allows the render server's reserved slot
    // and 12 shared slots. Busy is authoritative for ring and slot pressure,
    // including the smaller, runtime-dependent window of external clients.
    static constexpr size_t max_inflight_jobs = 1 + 12;
    BatchStats batch_stats;   // under queue
    unsigned wait_site = BatchStats::site_other;   // under queue: the caller of the next blocking wait
    bool executing = false;                         // under queue: inside execute (submit_retire_stats)
    struct WaitSiteScope {
        Device& device;
        unsigned previous;
        WaitSiteScope(Device& device, unsigned site) : device(device), previous(std::exchange(device.wait_site, site)) {}
        ~WaitSiteScope() { device.wait_site = previous; }
        WaitSiteScope(const WaitSiteScope&) = delete;
        WaitSiteScope& operator=(const WaitSiteScope&) = delete;
    };
    explicit Device(std::shared_ptr<a830::detail::Transport> transport, IovaWindow aperture);
    ~Device();
    void start_transient_monitor(const std::shared_ptr<Device>& owner);
    void refresh_transient_info_locked(TransientCredit::Clock::time_point now);
    void expire_transient_pool();
    std::shared_ptr<Allocation> allocate(uint64_t count, std::span<std::byte> pages = {},
                                         std::shared_ptr<const void> owner = {},
                                         bool read_only = false, uint64_t tag = 0,
                                         IovaPlacement placement = IovaPlacement::Low, bool linear_image = false);
    bool sparse_supported() const { return memory->params.flags & NativeAdrenoParamsSparse; }
    std::shared_ptr<Allocation> allocate_sparse(uint64_t count);
    // Pages of a sparse allocation, ascending, get those of `source` from its page `first` on, or none without a source. The
    // caller has waited for the jobs that use them.
    void bind_pages(const Allocation& sparse, const Allocation* source, uint32_t first, std::span<const tex::PagePair> pages);
    std::shared_ptr<Allocation> allocate_transient(Chunk& chunk, uint64_t count, bool single_ib = false);
    // For an optional mapping: empty when the BO limit, aperture or memory cannot hold it.
    std::shared_ptr<Allocation> try_allocate_transient(Chunk& chunk, uint64_t count, bool single_ib = false);
    std::shared_ptr<Allocation> take_transient(uint64_t count, bool single_ib, bool blit,
                                               TransientReuse reuse = TransientReuse::Cached);
    // The arena of the encoding command buffer (RenderResidencyScope), or a new one.
    std::shared_ptr<UploadArena> upload_arena(const std::weak_ptr<Device>& self);
    // A render pass finished encoding with these chunk transient bytes.
    void count_command_buffer_bytes(uint64_t bytes);
    // The memory behind the attachments of a pass that have none of their own (spill_surfaces), rank 0 the
    // largest. Nothing in it outlives its pass, and the passes run one after another on the one ring, each
    // closing with its cache cleans and a wait and opening with its invalidates (BatchSync never covers an
    // attachment that is not loaded and stored): every pass of every frame in flight uses the same BO, as
    // Turnip's passes share a lazy allocation. No job is charged for it. A job that used an outgrown or
    // returned scratch holds it by its access list until it retires.
    static constexpr size_t max_pass_scratches = 10; // eight colours, depth and stencil
    static constexpr auto pass_scratch_period = std::chrono::seconds(2);
    RenderBuffer pass_scratch(size_t rank, uint64_t bytes);
    // Gives back every scratch the last period's passes used less than half of.
    void expire_pass_scratches();
    void recycle_transient(std::shared_ptr<Allocation> bo) noexcept;
    void recycle_chunk(Chunk& chunk) noexcept;
    bool retire_for_transient_allocation();
    size_t purge_transient_pool(bool close = false);
    uint32_t manifest_capacity() const;
    // Ends the primary with the chunk's end stamp and makes it the chunk's first IB.
    void finish_chunk(Chunk&, PrimaryWords&, size_t reserve_bytes = 0, const Allocation* private_write = nullptr);
    // The primary of a 2D copy or blit. Its builder's words begin with the thread selection.
    void finish_copy_chunk(Commands&, Chunk&, std::span<const uint32_t> words, size_t reserve_bytes = 0);
    // Writes a longer stream over the one of a chunk finished with OpenUpload::stream_bytes; false when it does not fit. The
    // chunk is the batch's last and the caller holds queue.
    bool rewrite_queued_locked(const Commands::OpenUpload& open, std::span<const uint32_t> words);
    // The queued upload to `target` that another upload of the calling scope may join. Caller holds queue.
    Commands::OpenUpload* open_upload_locked(const Allocation* target) const;
    // Appends IBs after a finished chunk's last one and rebuilds its pin table and manifest from the accesses, which
    // the caller has extended first.
    void append_chunk_ibs(Commands&, Chunk&, std::span<const std::vector<uint32_t>> ibs);
    // The pin table, transient charge, written surfaces and manifest of a chunk's accesses, every executable IB outside the
    // pins. private_write: the BO only the command itself writes, no surface.
    void seal_chunk(Chunk&, const Allocation* private_write = nullptr);
    // The caller releases retired owners after dropping presentation_order.
    uint64_t execute(const std::shared_ptr<Commands>& commands, std::vector<PendingSubmission>& retired,
                     bool pipelined = false,
                     bool trace_submit = false);
    void resync_pending(std::vector<PendingSubmission>& retired);
    void drain_pending(std::vector<PendingSubmission>& retired);
    // Submits the queued batch, waiting only on admission pressure. True when
    // the pending fences cover every write. Staging writes need CPU copy-back.
    bool submit_queued(std::vector<PendingSubmission>& retired);
    void note_issue(const PendingSubmission&);
    // Submits the queued batch as one kernel job. Caller holds queue.
    uint64_t flush_batch_locked(std::vector<PendingSubmission>& retired);
    uint64_t admit_job_locked(std::span<const PendingSubmission> entries, std::vector<PendingSubmission>& retired);
    IOReturn submit_job_locked(const NativeAdrenoSubmitCommands& wire, std::span<const uint64_t> pins,
                               uint64_t bytes, NativeAdrenoAbiSubmitReply& reply);
    // Counts one Busy answer to a job declaring job_bytes of transient memory (BatchStats::kernel_busy*).
    void note_kernel_busy_locked(uint64_t job_bytes);
    void record_inflight_locked();
    // DirectRenderEngine::batch_stats(): takes queue.
    BatchStats snapshot_batch_stats();
    void retire_staging_locked(std::span<const PendingSubmission> entries, std::vector<PendingSubmission>& retired);
    void retire_through_job_locked(size_t entries, std::vector<PendingSubmission>& retired);
    void poll_completed_locked(std::vector<PendingSubmission>& retired, bool ready_hint = false);
    void retire_chunk(PendingSubmission& entry);
    void hand_over_owners(PendingSubmission& entry) noexcept;
    // Pending kernel jobs plus queued batch passes.
    size_t outstanding_locked() const { return pending.size() + batch.size(); }
    // Whether a queued (batch) or in-flight (pending) job accesses memory of `target`: any access,
    // or writes only. freedreno decides a busy resource the same way, per resource: its batches
    // (pending()) and its BO fences (resource_busy()). Caller holds queue.
    bool uses_locked(const Allocation* target, bool writes_only) const;
    // Retires only the jobs through the last one that accesses (or writes) `target`.
    void drain_if_accessed(const Allocation* target, bool writes_only, unsigned site,
                           std::vector<PendingSubmission>& retired);
    // The same for a caller that starts no GPU work after it: gives `order` back before it waits, so that other threads
    // submit and retire meanwhile, and does not take it again.
    void wait_if_accessed(const Allocation* target, bool writes_only, unsigned site,
                          std::unique_lock<std::mutex>& order, std::vector<PendingSubmission>& retired);
    // The pending entries through the job of `fence`, 0 when it has been retired.
    size_t entries_through(uint64_t fence) const;
    // The caller owns `queue`, or is a QueueLock::Retire and passes no timeout. Jobs of the prefix that another thread retires
    // during the wait are in `retired` too, and count as this call's.
    // own_discarded: a recovery dropped a job of the calling command buffer, or one with no completion to tell its owner. Any
    // other dropped job is the failure of the command buffer whose completion records it, whoever retires it.
    IOReturn retire_prefix(size_t count, std::vector<PendingSubmission>& retired,
                           uint64_t timeout_ns, bool& own_discarded,
                           std::optional<IOReturn> observed_tail = {});
    void lose();
    void begin_recovery();
    void prepare_lrz(Chunk& chunk);
    std::atomic<uint64_t> lrz_generation{1};
    uint64_t surface_generation(const Allocation& allocation);
    // A pass gets streams that hold what its draws can write (tiler::VscDemand). What follows is for draws whose counts
    // only the GPU knows. Mesa tu6_lazy_init_vsc: an overflowed visibility stream doubles its pitch for every
    // later binning pass. The tile IB already fell back to full visibility. Bounded at
    // max_vsc_growth times the initial stream so one huge scene cannot pin unbounded memory.
    static constexpr uint32_t max_vsc_growth = 16;
    std::atomic<uint32_t> vsc_draw_pitch{tiler::initial_draw_pitch};
    std::atomic<uint32_t> vsc_prim_pitch{tiler::initial_prim_pitch};
    tiler::VscLayout vsc_layout() const;
    // The factor and parameter buffer every patch draw of this device shares (Turnip's tess_bo),
    // allocated by the first one. The hardware keeps the subdraws that use it apart.
    std::shared_ptr<Allocation> tess_buffer();
    PassCoverage coverage;
    RenderBuffer coverage_buffer(); // its slots, made for the first pass that asks
    RenderBuffer coverage_results;  // under tess_lock
    std::mutex tess_lock;
    std::shared_ptr<Allocation> tess_bo; // under tess_lock
    bool grow_vsc(uint32_t used_draw_pitch, uint32_t used_prim_pitch, uint32_t draw_overflow,
                  uint32_t prim_overflow);

    std::shared_ptr<Memory> memory;
    std::shared_ptr<a830::detail::SubmitQueues> submit_queues;
    a830::detail::RegisterTables register_tables; // one per draw stream being encoded
    // The scratch memory of a pass (DirectRenderEngine.cpp), as many as passes were encoded at the same time. Null: make one.
    std::shared_ptr<EncodeScratch> take_scratch();
    void give_scratch(std::shared_ptr<EncodeScratch> scratch) noexcept;
    // Engine-owned runtime trace; null until the engine wires it. The lowering
    // dumps read it through this pointer (never owning it).
    RuntimeTrace* trace = nullptr;
    std::mutex presentation_order;
    QueueLock queue;
    std::deque<PendingSubmission> pending;
    TransientCredit transient_credit;
    TransientCredit::Clock::time_point next_transient_sample{};
    NativeAdrenoAbiTransientInfo transient_info{0, 0, 1, NativeAdrenoPressureCritical};
    uint64_t pending_transient_bytes = 0;
    // SubmitJob ioctl time in ns (batch_stats() reports it in us), under queue.
    uint64_t submit_call_ns = 0, submit_call_max_ns = 0;
    size_t pending_staging_chunks = 0;
    // Pipelined passes accepted but not yet submitted (fence 0), in order.
    std::vector<PendingSubmission> batch;
    NativeAdrenoSubmitCommands batch_wire{};
    std::vector<uint64_t> batch_pins, batch_pin_union;
    uint64_t batch_transient_bytes = 0;
    size_t batch_dispatches = 0; // of its compute IBs
    bool batch_has_staging = false;
    // Accepted by the kernel but not stored in pending (an allocation failure in
    // flush_batch_locked's accept): kept alive, the queue is lost.
    std::vector<PendingSubmission> stranded;
    uint64_t sequence = 0;
    bool recovery_pending = false;
    bool lost = false;

    std::atomic<uint64_t> transient_pool_hits{0}, transient_pool_misses{0};
    struct PooledTransient {
        std::shared_ptr<Allocation> bo;
        TransientCredit::Clock::time_point recycled_at;
    };
    // UploadArena sizing (the stream bytes the last arena used) and its BatchStats counters.
    std::atomic<uint64_t> upload_arena_step{UploadArena::first_step};
    WordSteps word_steps;
    std::atomic<uint64_t> upload_command_buffers{0}, upload_arenas{0}, upload_arena_bos{0};
    std::atomic<uint64_t> upload_arena_bytes{0}, upload_arena_used_bytes{0};
    std::atomic<uint64_t> command_buffer_transient_bytes{0}, peak_command_buffer_transient_bytes{0};
    std::mutex transient_pool_mutex;
    std::list<PooledTransient> transient_pool; // Oldest recycle first.
    uint64_t transient_pool_bytes = 0;
    bool transient_pool_closed = false;
    struct PassScratch {
        std::shared_ptr<Allocation> bo;
        uint64_t needed = 0; // the most a pass asked for since the last expiry
    };
    std::array<PassScratch, max_pass_scratches> pass_scratches; // under transient_pool_mutex, like the next two
    void arm_pass_scratch_timer_locked();
    bool pass_scratch_timer_armed = false;
    std::atomic<unsigned> pool_pressure{NativeAdrenoPressureCritical};
    std::atomic<unsigned> memory_pressure{NativeAdrenoPressureNormal};
    dispatch_source_t pressure_source = nullptr;
    dispatch_source_t idle_pool_timer = nullptr, pass_scratch_timer = nullptr;

    std::mutex encode_scratch_mutex;
    std::vector<std::shared_ptr<EncodeScratch>> encode_scratches;

    PipelineCache pipelines;
    DirectShaderCache shader_cache{DirectShaderCache::user_options()};
};

void append_packet(a830::detail::WordStream& words, uint32_t opcode,
                   std::initializer_list<uint32_t> data);
void append_registers(a830::detail::WordStream& words, uint32_t reg,
                      std::span<const uint32_t> data);
gfx::GpuRange range(const BufferView& view);

} // namespace piano::a830::render::detail
