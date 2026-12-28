/* SPDX-License-Identifier: MIT */
#pragma once

#include "../transport.hpp"

#include <array>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace piano::a830::render::test {

enum class TraceEngine : uint32_t { unknown, compute, blit, render };
enum class TraceKind : uint32_t { ib, upload, manifest };
enum TraceFlag : uint32_t { trace_limit = 1, trace_unmapped = 2, trace_malformed = 4, trace_cycle = 8 };

struct TraceSlice {
    TraceKind kind;
    uint32_t flags = 0, pages_and_flags = 0;
    uint64_t handle = 0, offset = 0, length = 0, address = 0, cpu_tag = 0;
    size_t parent = 0; // One-based slice ID. Zero identifies a top-level record.
    uint64_t parent_offset = 0;
    std::vector<std::byte> bytes;
};

struct SubmissionTrace {
    TraceEngine engine = TraceEngine::unknown;
    uint32_t flags = 0, tag = 0, manifest_flags = 0;
    uint64_t logical_id = 0;
    std::vector<TraceSlice> slices;
};

struct SubmissionStats {
    uint32_t walked = 0; // submissions StreamWalk.hpp followed to their end
    uint32_t submitted = 0, retired = 0, draws = 0, bin_draws = 0, ib_calls = 0;
    uint32_t patch_draws = 0;
    uint32_t imported_writes = 0, max_manifest = 0, max_buffers = 0;
    uint32_t blits = 0, resolves = 0, tiles = 0, peak_in_flight = 0;
    uint32_t linear_copies = 0; // 2D blits between two linear allocations (copy_linear)
    uint32_t visibility_queries = 0, bin_selects = 0;
    uint32_t passes = 0, batched_jobs = 0; // primary IBs run; jobs that ran more than one
    uint32_t last_ib_count = 0;
    uint32_t last_submit_buffers = 0, last_pins = 0;
    uint64_t last_transient_bytes = 0, last_record_bytes = 0; // the last accepted SubmitJob's charge and record size
    uint64_t transient_refusals = 0; // charges above the distinct bytes the job holds
    std::array<bool, NativeAdrenoAbiMaxBuffers> last_blit_ibs{}, last_compute_ibs{};
    uint64_t computes = 0; // compute IBs that ran inside a render job
    uint64_t live_bos = 0, live_imports = 0, live_import_bytes = 0;
    std::array<uint32_t, 7> fragment_descriptor{};
    std::array<uint32_t, 32> fragment_heap{}; // First two 64-byte descriptors at the most recent draw.
    std::array<uint32_t, 8 * 16> fragment_inputs{}; // Most recent non-bindless fragment texture load.
};

struct RetireViolation {
    uint32_t fence = 0;
    uint64_t logical_id = 0;
    uint64_t handle = 0;
    uint64_t iova = 0;
    uint64_t bytes = 0;
    std::string kind;
    std::string reason;
    std::string detail;
};

// One render draw as the kernel receives it: the registers at the draw. The mock runs no shaders, so this is what a
// host content model can know of a draw's output (test-ca-desktop-host.sh): where it may write and which textures its
// fragment stage samples.
struct RenderDrawRecord {
    bool operator==(const RenderDrawRecord&) const = default;
    uint64_t target = 0;          // colour attachment 0's address at the draw
    uint32_t target_pitch = 0;    // its bytes per row
    int32_t scissor[4] = {};      // window scissor: x, y, width, height
    float viewport[4] = {};       // the window's corners: x0, y0, x1, y1 (y runs downward for Metal's upward viewport)
    uint8_t blend_reads_dest = 0; // RB_BLEND_CNTL: the attachments whose blend reads the destination
    uint8_t write_mask = 0;       // attachment 0's COMPONENT_ENABLE
    uint32_t opcode = 0;          // the draw's PM4 opcode
    uint32_t vertices = 0;        // vertices the draw asks for (zero when indirect)
    const std::byte* arguments = nullptr; // an unindexed indirect draw's four words, where compute work of the job may still write
    uint32_t initiator = 0, instances = 0; // CP_DRAW_INDX_OFFSET's first words (zero for other draws)
    uint64_t indices = 0;         // an indexed one's index buffer, and the most indices it may read
    uint32_t index_limit = 0;
    uint32_t base_vertex = 0, base_instance = 0;
    uint32_t restart_index = 0;
    bool restarts = false;
    struct VertexBuffer {
        uint64_t address = 0;
        uint32_t bytes = 0, stride = 0;
        bool operator==(const VertexBuffer&) const = default;
    } vertex_buffers[4];
    uint64_t fragment_program = 0; // the fragment stage's code
    uint64_t depth = 0;           // the depth buffer's address (zero in tile memory without a stencil)
    uint8_t depth_format = 0;     // RB_DEPTH_BUFFER_INFO: a6xx_depth_format
    uint8_t separate_stencil = 0; // RB_STENCIL_BUFFER_INFO: a stencil plane of its own
    uint8_t samples = 0;          // RB_RAS_MSAA_CNTL
    std::vector<std::pair<uint64_t, uint32_t>> sampled;   // fragment texture (address, width << 16 | height)
    std::vector<uint32_t> fragment_heap; // bindless set 1's first sixty-four 64-byte descriptors, as far as mapped
    std::vector<std::array<uint32_t, 4>> samplers;        // the TEX_SAMP_0..3 words of the heaps' sampler slots
};

// Extends the stock compute-only MockTransport at the test boundary. BO,
// IOVA, CPU mapping, and import calls exercise the stock implementation.
class GraphicsMock final : public a830::detail::Transport {
public:
    explicit GraphicsMock(bool tagged = true, a830::detail::MockOptions options = {});
    ~GraphicsMock() override;

    IOReturn call(unsigned method, const void* in, size_t in_bytes,
                  void* out, size_t* out_bytes) override;
    IOReturn submit_traced(unsigned method, const void* in, size_t bytes,
                           void* out, size_t* out_bytes, SubmissionTrace& trace);
    IOReturn map_cpu(unsigned token, bool coherent, uintptr_t& address, size_t& bytes) override;
    IOReturn unmap_cpu(unsigned token, uintptr_t address) override;
    SubmissionStats stats() const;
    void overflow_next_binning_pass(bool draw = true, bool prim = false);
    void discard_pending();

    // Deferred retirement and retire-time memory/descriptor/heap-range checking.
    // max_in_flight == 0 restores the default synchronous single-slot mode.
    void set_deferred_retire(uint32_t max_in_flight);
    void set_hold_fences(bool hold);
    bool wait_for_held_fence(uint64_t timeout_ms = 5000);
    void release_next_fence();
    void set_capture_snapshots(bool enabled);
    // Every primary IB the GPU would run, timing endpoints removed, in ring
    // order (one entry per pass, whether a pass had a job of its own or
    // shared one): batched and unbatched runs of a frame must match exactly.
    void set_record_ibs(bool enabled);
    // NativeAdrenoMethodPerfCounters: answered (default) or kIOReturnUnsupported as an older kernel; references held.
    void set_perf_counters(bool supported);
    unsigned perf_counters_held() const;
    unsigned perf_calls() const;
    // What each draw that passes depth adds to the sample counter of ZPASS_DONE; one by default.
    void set_samples_per_draw(uint64_t samples);
    std::vector<std::vector<uint32_t>> executed_ibs() const;
    bool retire_oldest(std::vector<RetireViolation>* out = nullptr);
    bool retire_fence(uint32_t fence, std::vector<RetireViolation>* out = nullptr);
    size_t retire_all(std::vector<RetireViolation>* out = nullptr);
    size_t in_flight_count() const;
    std::vector<RetireViolation> violations() const;
    void clear_violations();

    // Track heap suballocation reservations so retire-time checks can detect
    // heap-range release or aliasing reuse while a submission is still in flight.
    uint64_t track_heap_reservation(uint64_t iova, uint64_t bytes, std::string owner);
    void release_heap_reservation(uint64_t reservation_id, std::string site);
    void untrack_heap_reservations();

    // Test-only mutation helpers for verifying retire-time detection against
    // post-submit overwrites of engine-owned upload/descriptor BOs.
    std::optional<uint64_t> in_flight_range_iova(uint32_t fence, std::string_view kind) const;
    bool write_live_iova_for_test(uint64_t iova, std::span<const std::byte> bytes);
    // The words the GPU would read at `iova` now; none where no live allocation holds them all.
    std::vector<uint32_t> read_words(uint64_t iova, size_t count) const;
    // The pages of the sparse object at `iova`, and which object and page each has (mock.hpp); memory is that object's address.
    struct Binding {
        uint64_t memory = 0; // Zero: none.
        uint32_t page = 0;
        bool operator==(const Binding&) const = default;
    };
    std::vector<Binding> bindings(uint64_t iova) const;

    // Record every render draw of each submission (RenderDrawRecord) and hand them over in submission order. Off by
    // default; a host content model turns it on before the first render.
    // Logical records compare each GMEM tile replay and use attachment 0's store destination.
    void set_record_draws(bool enabled, bool logical_tiles = false);
    std::vector<RenderDrawRecord> take_draw_records();

private:
    IOReturn call_impl(unsigned method, const void* in, size_t in_bytes,
                       void* out, size_t* out_bytes, SubmissionTrace* trace);
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace piano::a830::render::test
