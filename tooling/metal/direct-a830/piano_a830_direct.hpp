/* SPDX-License-Identifier: MIT */
#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include <mach/mach_types.h>

struct NativeAdrenoDirectImage;
struct piano_direct_air_abi;

namespace piano::a830 {

namespace tex { class TextureLayout; }
struct DirectShaderArchiveAccess;

// A stored SHA-256 mid-state for one key prefix, owned by the object that owns
// the AIR bytes (the parsed library behind withComputeAir). fetch computes the
// seed once when the owner has none yet and returns its serialized bytes; they
// stay valid while owner lives. A null owner or fetch, a null result, or a
// seed whose identity does not match the key input leaves the key path hashing
// the full source as before. See cache/DirectShaderCache.hpp.
struct DirectShaderKeySeedSlot {
    const void* owner = nullptr;
    const unsigned char* (*fetch)(const void* owner, std::span<const std::byte> source,
                                  std::string_view build_tag, uint32_t chip_id, uint64_t uche_trap,
                                  size_t* length) = nullptr;
};

inline constexpr unsigned queue_depth = 4;
inline constexpr unsigned max_compute_depth = 6;
// Shared by the Metal worker and its backing engine. Defaults to two.
unsigned compute_window_depth();
inline constexpr size_t encoder_dispatch_limit = 320;

// Raised only during packet construction, before publication or submit.
struct ComputeIBTooLarge : std::length_error {
    using std::length_error::length_error;
};
inline constexpr unsigned buffer_slots = 31;
inline constexpr unsigned texture_slots = 128;
inline constexpr unsigned tile_texture = texture_slots - 8;
inline constexpr unsigned sampler_slots = 16;
inline constexpr uint32_t max_inline_blit_bytes = 32 * 1024;

enum class Backend { mock, iokit, automatic };
using Size = std::array<uint32_t, 3>;

// Exclusively reserved by the connection owner until the engine and all its
// resources are gone. The legacy allocator must exclude this entire range.
struct IovaWindow {
    uint64_t base;
    uint64_t bytes;
};

// The callbacks use the PianoA830 wire records and must be thread-safe.
// The lifetime token may keep the owning device/transport alive.
struct SharedTransport {
    void* context;
    kern_return_t (*call)(void*, unsigned, const void*, size_t, void*, size_t*);
    kern_return_t (*map_cpu)(void*, unsigned, bool, uintptr_t*, size_t*);
    kern_return_t (*unmap_cpu)(void*, unsigned, uintptr_t);
    std::shared_ptr<void> lifetime{};
};

struct ShaderCacheStats { uint64_t hits, misses; };

struct CacheStats {
    uint64_t allocations;
    uint64_t reuses;
    uint64_t backing_objects;
};

struct QueueStats {
    uint64_t submitted;
    unsigned in_flight;
    unsigned peak_in_flight;
    uint64_t backpressure;
};

// Logical bytes synchronized across CPU/GPU ownership transitions. Timings are cumulative host
// wall time in the corresponding calls, enabled by PIANO_METAL_DIRECT_STATS.
struct ComputeStats {
    QueueStats queue;
    uint64_t published_bytes;
    uint64_t acquired_bytes;
    uint64_t fence_waits;
    uint64_t publish_ns;
    uint64_t acquire_ns;
    uint64_t submit_ns;
    uint64_t wait_ns;
    uint64_t longest_wait_ns;
    uint32_t longest_wait_tag;
};

struct DeviceStatus {
    uint64_t faults;
    uint64_t suspends;
    uint64_t recoveries;
};

namespace rt { class AccelerationStructure; }

namespace detail {
class Transport;
// A transport the engine has for itself (no window) and the backend it reports.
struct OwnTransport {
    std::shared_ptr<Transport> io;
    Backend backend;
};
struct Slice;
struct HostImport;
struct Program;
struct Completion;
struct EngineState;
struct ImageLayout;
struct ResourceBindings;
struct DispatchWork;
} // namespace detail

class Buffer {
public:
    Buffer() = default;
    explicit operator bool() const { return bool(slice_); }
    // Synchronize GPU-written data with Engine::wait before reading it on the CPU.
    std::span<std::byte> contents() const;
    uint64_t gpu_address() const;
    size_t size() const;
    // A bounded view of an already borrowed render heap. Keep its reservation
    // independent of all sibling views, including at identical GPU addresses.
    Buffer borrowed_view(size_t offset, size_t length, std::shared_ptr<const void> lease) const;

private:
    explicit Buffer(std::shared_ptr<detail::Slice> slice);
    std::shared_ptr<detail::Slice> slice_;
    friend struct detail::EngineState;
    friend class Engine;
    friend class Heap;
};

class Heap {
public:
    // Placement offsets are relative to the heap. Overlapping views alias.
    Buffer new_buffer(size_t offset, size_t length) const;
    size_t size() const { return backing_.contents().size(); }
    uint64_t gpu_address() const { return backing_.gpu_address(); }

private:
    explicit Heap(Buffer backing) : backing_(std::move(backing)) {}
    Buffer backing_;
    friend class Engine;
};

struct FunctionConstant {
    uint32_t index;
    uint32_t metal_data_type;
    // Packed component bytes (e.g. six for MTLDataTypeUShort3).
    std::span<const std::byte> bytes;
    // A name, when present, selects the constant instead of the index.
    std::string_view name{};
};

enum class LinkedAirVisibility : uint32_t {
    public_function,
    private_function,
    binary_function,
    dynamic_library,
    // Not a function: makes the entry a tile function. `air` is nine words, the Metal pixel format of each color attachment
    // (0 for none) and threadgroupSizeMatchesTileSize. Attachment i binds, as an integer texture of the same texels, at
    // slot tile_texture + i.
    tile_inputs,
    // Not a function: `air` is one word, the payload bytes of the object function in front of a mesh function.
    mesh_inputs
};

// The buffer slots of an object or mesh function's records and work buffer, and of the vertex stage that draws them.
constexpr size_t mesh_records_slot = 29, mesh_work_slot = 30;

struct LinkedAirFunction {
    std::span<const std::byte> air;
    std::string_view entry;
    std::string_view specialized_name;
    std::span<const FunctionConstant> constants;
    LinkedAirVisibility visibility;
    // SHA-256 of air, borrowed from the parsed library that owns it, or null.
    const uint8_t* content_hash = nullptr;
};

uint32_t function_word(std::span<const LinkedAirFunction> linked, const LinkedAirFunction& candidate);

// Encoder-owned copy. Never expose a writable Buffer, CPU span or GPU
// address to the caller. Copies of this token share mutation history.
class InlineBytes {
public:
    explicit operator bool() const { return bool(slice_); }

private:
    std::shared_ptr<detail::Slice> slice_;
    friend struct detail::EngineState;
    friend class Engine;
};

struct Binding {
    unsigned index;
    Buffer buffer;
    size_t offset;
    size_t length;
    std::shared_ptr<const rt::AccelerationStructure> acceleration_structure{};
    InlineBytes inline_bytes{};
};

struct ThreadgroupMemory {
    unsigned index;
    size_t length;
};

enum class PixelFormat {
#define DIRECT_FORMAT(name, ...) name,
#include "tex/DirectFormats.inc"
#undef DIRECT_FORMAT
};
static_assert(unsigned(PixelFormat::bgr10_xr) == 11 && unsigned(PixelFormat::bgra10_xr) == 12 &&
              unsigned(PixelFormat::a8_unorm) == 13 && unsigned(PixelFormat::r8_unorm) == 14);

class Texture2D {
public:
    Texture2D() = default;
    explicit operator bool() const { return bool(buffer_); }
    std::span<std::byte> contents() const;
    uint32_t width() const;
    uint32_t height() const;
    uint32_t row_bytes() const;
    PixelFormat format() const;
    bool linearize_xr() const;

private:
    Texture2D(Buffer buffer, std::shared_ptr<const detail::ImageLayout> layout);
    Buffer buffer_;
    std::shared_ptr<const detail::ImageLayout> layout_;
    friend class Engine;
    friend struct detail::EngineState;
};

enum class SamplerFilter { nearest, linear, cubic };
enum class SamplerMipFilter { none, nearest, linear };
// Metal enumeration values used by the translator's sampler word.
enum class SamplerAddress { clamp_to_edge, mirror_clamp_to_edge, repeat, mirror_repeat, clamp_to_zero, clamp_to_border };
enum class SamplerBorderColor : uint8_t { transparent_black, opaque_black, opaque_white };
enum class SamplerCompare : uint8_t { never, less, equal, less_equal, greater, not_equal, greater_equal, always };
enum class SamplerReduction : uint8_t { weighted_average, minimum, maximum };

struct Sampler {
    SamplerFilter min_filter = SamplerFilter::nearest;
    SamplerFilter mag_filter = SamplerFilter::nearest;
    SamplerAddress address_s = SamplerAddress::clamp_to_edge;
    SamplerAddress address_t = SamplerAddress::clamp_to_edge;
    bool normalized_coordinates = true;
    SamplerBorderColor border_color = SamplerBorderColor::transparent_black;
    SamplerCompare compare = SamplerCompare::never;
    SamplerReduction reduction = SamplerReduction::weighted_average;
    SamplerMipFilter mip_filter = SamplerMipFilter::none;
    float min_lod = 0, max_lod = 4095.0f / 256;
    SamplerAddress address_r = SamplerAddress::clamp_to_edge;
    unsigned max_anisotropy = 1;
};

uint32_t sampler_word(const Sampler& sampler);

struct TextureBinding {
    unsigned index;
    Texture2D texture;
};

struct SamplerBinding {
    unsigned index;
    Sampler sampler;
};

// The application can write handles from either CPU or GPU. Resolve from
// declared residency, never by scanning the current argument-buffer bytes.
struct ArgumentResources {
    struct Image { uint64_t id; Texture2D texture; uint32_t flags; };
    struct State { uint64_t id; Sampler sampler; };
    std::vector<Buffer> buffers;
    std::vector<Image> images;
    std::vector<State> samplers;
    struct Table { uint64_t id; std::shared_ptr<const std::byte> storage; size_t length; };
    std::vector<Table> tables;
    // Indirect command buffers a kernel may encode: `guest` is the address the shader looks their records up at.
    struct Records { uint64_t guest; Buffer buffer; };
    std::vector<Records> records;
};

struct DispatchResources {
    std::span<const ThreadgroupMemory> threadgroup{};
    std::span<const TextureBinding> textures{};
    std::span<const SamplerBinding> samplers{};
    std::array<size_t, 2> imageblock{};
    const ArgumentResources* arguments = nullptr;
    std::array<size_t, 2> render_area{}; // of a tile function's pass; an object or mesh function's layers and viewports
};

// Declared memory intent captured from the encoder at record time. A host-only
// conservative snapshot for writer tracking and invalidation: it resolves from
// declared residency and committed membership, never by scanning argument
// bytes, and an unproven reachability stays a potential write.
struct DeclaredMemoryUse {
    uint64_t root = 0;  // Stable backing allocation token (GPU address or resource id).
    uint64_t begin = 0; // Half-open byte interval of the declared access inside it.
    uint64_t end = 0;
    uint32_t usage = 0; // Declared MTLResourceUsage bits (read/write).
    uint32_t stages = 0; // Declared stage mask (the compute bit for this sink).
};

struct ComputePipelineInfo {
    uint32_t static_threadgroup_bytes;
    uint32_t max_total_threads;
    uint32_t thread_execution_width;
    // Of an object or mesh function (piano_direct_compute_info), zero for any other.
    uint32_t payload_bytes = 0, payload_words = 0;
    uint32_t group_words = 0, vertices = 0, primitives = 0, corners = 0;
};

class Pipeline {
public:
    Pipeline() = default;
    explicit operator bool() const { return bool(program_); }
    Size threads_per_threadgroup() const;
    unsigned thread_execution_width() const;
    size_t binary_bytes() const;
    size_t shared_memory_bytes() const;
    uint32_t buffer_mask() const;
    bool uses_texture(unsigned index) const;
    bool uses_sampler(unsigned index) const;
    bool uses_argument_table(unsigned table) const;
    // Whether the shader can write a texture it takes from an argument buffer: any of them, no slot says which.
    bool writes_argument_images() const;
    bool uses_physical_addresses() const;
    bool uses_ray_intersection() const;

private:
    explicit Pipeline(std::shared_ptr<detail::Program> program);
    std::shared_ptr<detail::Program> program_;
    friend struct detail::EngineState;
    friend class Engine;
};

enum class FenceStatus { pending, completed, discarded };

class Fence {
public:
    Fence() = default;
    explicit operator bool() const { return bool(completion_); }

private:
    explicit Fence(std::shared_ptr<detail::Completion> completion);
    std::shared_ptr<detail::Completion> completion_;
    friend struct detail::EngineState;
    friend class Engine;
};

class Engine {
public:
    struct Batch {
        struct Dispatch {
            Pipeline pipeline;
            std::vector<Binding> bindings;
            Size groups;
            std::optional<Buffer> indirect;
            size_t indirect_offset = 0;
            bool threads = false;
            std::vector<ThreadgroupMemory> threadgroup;
            std::vector<TextureBinding> textures;
            std::vector<SamplerBinding> samplers;
            bool barrier_before = false;
            std::array<size_t, 2> imageblock{};
            std::array<size_t, 2> render_area{};
            std::shared_ptr<const ArgumentResources> arguments;
            // Declared read/write intent for the reachable roots, committed sets
            // and heap membership of this dispatch. Empty when nothing was declared.
            std::vector<DeclaredMemoryUse> declared_uses;
        };
        struct Blit {
            size_t before_dispatch;
            Binding source, destination;
            uint32_t row_bytes, rows, source_pitch, destination_pitch;
            uint8_t fill;
        };
        std::vector<Dispatch> dispatches;
        std::vector<Blit> blits;
        // Set by the Metal frontend only for one nonempty encoder.
        bool single_encoder = false;
    };

    // Host tests and bench tools only: defined with the fake kernel in the test-only library
    // piano_a830_direct_mock (mock.cpp). The product library cannot select a fake kernel.
    explicit Engine(Backend backend);
    explicit Engine(detail::OwnTransport own);
    // The caller owns the open connection and keeps it open through teardown.
    Engine(mach_port_t connection, IovaWindow aperture);
    Engine(SharedTransport transport, IovaWindow aperture);
    Engine(std::shared_ptr<detail::Transport> transport, IovaWindow aperture);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    Buffer allocate(size_t bytes);
    InlineBytes copy_inline(std::span<const std::byte> bytes); // bytes may be Device memory
    InlineBytes copy_inline_ordinary(std::span<const std::byte> bytes); // bytes is ordinary memory
    // Keep the owning Turnip resource alive through the native fence. These
    // bindings carry only the existing GPU address, never an extra BO mapping.
    Buffer borrow_buffer(uint64_t address, size_t bytes, std::shared_ptr<const void> owner,
                         bool read_only = false);
    Buffer borrow_mapped_buffer(uint64_t address, size_t bytes, std::shared_ptr<const void> owner,
                                void* imported_pages, bool read_only);
    Buffer borrow_host_buffer(uint64_t address, size_t bytes, std::shared_ptr<const void> owner,
                              std::shared_ptr<detail::HostImport> host, bool read_only, uint64_t handle = 0);
    Texture2D borrow_texture_2d(PixelFormat format, const NativeAdrenoDirectImage& image,
                                std::shared_ptr<const void> owner);
    Texture2D borrow_texture_2d(PixelFormat format, const NativeAdrenoDirectImage& image,
                                Buffer buffer, const tex::TextureLayout* root = nullptr,
                                const std::byte* mapped = nullptr);
    Heap allocate_heap(size_t bytes);
    // The caller supplies a logical byte range and keeps its mapping
    // alive until the buffer and all dispatches referencing it are released.
    // CPU access to the pages must be synchronized with GPU use.
    Buffer import_host_buffer(void* bytes, size_t length, bool read_only = false);
    Texture2D allocate_texture_2d(PixelFormat format, uint32_t width, uint32_t height);
    Texture2D import_texture_2d(PixelFormat format, uint32_t width, uint32_t height,
                                void* bytes, size_t length, uint32_t row_bytes,
                                bool read_only = false);
    // Accepts validated logical-addressing compute SPIR-V with set-0 storage
    // buffers. The frontend owns source-language compilation and validation.
    Pipeline compile(std::span<const uint32_t> spirv, std::string_view entry = "main");
    // Translates .metallib or raw .air bytes in process. The threadgroup size
    // specializes the pipeline, while buffer addresses are supplied at dispatch.
    Pipeline compile_air(std::span<const std::byte> air, std::string_view entry, Size threads,
                         std::vector<uint32_t>* translated_spirv = nullptr);
    Pipeline compile_air(std::span<const std::byte> air, std::string_view entry, Size threads,
                         std::span<const FunctionConstant> constants,
                         std::vector<uint32_t>* translated_spirv = nullptr);
    Pipeline compile_linked_air(std::span<const std::byte> air, std::string_view entry, Size threads,
                                std::span<const FunctionConstant> constants,
                                std::span<const LinkedAirFunction> linked,
                                std::vector<uint32_t>* translated_spirv = nullptr,
                                bool allow_native_subgroups = false);
    uint32_t max_threadgroup_memory_length() const;
    ComputePipelineInfo linked_air_info(std::span<const std::byte> air, std::string_view entry,
                                        std::span<const FunctionConstant> constants,
                                        std::span<const LinkedAirFunction> linked, uint32_t max_threads) const;
    ComputePipelineInfo linked_air_info(std::span<const std::byte> air, std::string_view entry,
                                        std::span<const FunctionConstant> constants,
                                        std::span<const LinkedAirFunction> linked, uint32_t max_threads,
                                        const DirectShaderArchiveAccess& archive,
                                        const DirectShaderKeySeedSlot* seed_slot = nullptr) const;
    Fence dispatch(const Pipeline& pipeline, std::span<const Binding> bindings, Size groups,
                   DispatchResources resources = {});
    Fence dispatch_indirect(const Pipeline& pipeline, std::span<const Binding> bindings,
                            const Buffer& indirect_buffer, size_t indirect_offset,
                            DispatchResources resources = {});
    // `accepted`, when supplied, tracks the submitted prefix of a region dispatch.
    Fence dispatch_threads(const Pipeline& pipeline, std::span<const Binding> bindings, Size grid,
                           DispatchResources resources = {}, Fence* accepted = nullptr);
    // Validate a dispatch and compile any regional variants before choosing
    // between Vulkan and the direct path. Does not submit or change a fence.
    void validate(const Batch::Dispatch& dispatch);
    Fence submit(const Batch& batch);
    // Blit positions remain relative to the original batch.
    Fence submit(std::span<const Batch::Dispatch> dispatches, std::span<const Batch::Blit> blits,
                 size_t first_dispatch);
    // Absolute dispatch indices of additional Metal command buffers in this chunk.
    Fence submit(std::span<const Batch::Dispatch> dispatches, std::span<const Batch::Blit> blits,
                 size_t first_dispatch, std::span<const size_t> logical_starts);
    // The same work as one IB that another queue of this connection runs inside a job of its own, so that compute work between
    // render passes needs no submission (render::DirectRenderEngine::submit_compute). The IB brings its own barriers: it
    // invalidates the caches and waits for idle before its first launch, and cleans them and waits after its last.
    struct Encoded {
        // A binding made with borrow_host_buffer and a kernel handle: the owner passed there. For RenderBuffer::compute_binding
        // get() is the render engine's allocation.
        struct Use {
            std::shared_ptr<const void> owner;
            bool written;
        };
        uint64_t handle = 0, address = 0, bytes = 0;
        std::vector<uint64_t> pins; // Every other BO the IB reaches, in order.
        std::vector<Use> uses;
        std::byte* timestamps = nullptr; // Counter values before and after the work, two words of 64 bits.
        // The IB and what it reaches. It must live until the job has retired, and forever if that cannot be known.
        std::shared_ptr<void> memory;
    };
    // Nothing when the work needs submit(): memory the other queue cannot name or synchronize, an XR source, a capture, or too
    // much for one IB. Throws what submit() throws for work that no queue can run.
    std::optional<Encoded> encode(std::span<const Batch::Dispatch> dispatches, std::span<const Batch::Blit> blits,
                                  size_t first_dispatch);
    // A blocking timeout leaves the fence pending. A discarded fence in the
    // retired prefix raises a system_error and leaves the queue usable.
    bool wait(const Fence& fence);
    bool wait(const Fence& fence, std::chrono::nanoseconds timeout);
    FenceStatus fence_status(const Fence& fence) const;
    // Resolve work left pending after a failed wait before using this connection.
    void resync();
    bool lost() const;
    bool has_unretired_work() const;

    uint32_t chip_id() const;
    bool supports_raytracing() const;
    // The kernel's word, for the life of this connection: the desktop's surfaces hold UBWC tiles, and the display reads them so.
    bool desktop_tiles() const;
    bool scaled_tiles() const;
    Backend backend() const;
    DeviceStatus device_status() const;
    CacheStats cache_stats() const;
    ShaderCacheStats shader_cache_stats() const;
    QueueStats queue_stats() const;
    // Nonblocking for process exit, including when a GPU wait is stuck.
    std::optional<ComputeStats> try_compute_stats() const;
    // Process-lifetime Metal singletons have no Engine destructor at exit.
    void report_gpu_timing() const;

private:
    explicit Engine(std::unique_ptr<detail::EngineState> state);
    Pipeline compile_program(std::shared_ptr<detail::Program> program,
                             std::span<const uint32_t> spirv, const char* entry,
                             const piano_direct_air_abi* abi = nullptr);
    Pipeline variant(const Pipeline& pipeline, Size local, bool regional,
                     const detail::ResourceBindings& resources);
    void prepare_regions(std::vector<detail::DispatchWork>& work, const Pipeline& pipeline,
                         std::span<const Binding> bindings, Size grid,
                         const detail::ResourceBindings& resources);
    std::unique_ptr<detail::EngineState> state_;
    friend struct detail::EngineState;
};

} // namespace piano::a830
