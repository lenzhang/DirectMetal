/* SPDX-License-Identifier: MIT */
#pragma once

#include <optional>

#include "DirectGraphicsXR.h"
#include "air.h"
#include "../HandleTable.hpp"
#include "../tex/DirectTextureDescriptors.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace piano::a830 { struct FunctionConstant; }

namespace piano::a830::detail {
class PacketWriter;
struct StateBlock;
}

namespace piano::a830::gfx {

struct ShaderSource {
    std::span<const uint8_t> bytes; // Compiled metallib or raw AIR.
    std::string_view entry;
    // Caller-owned; only read while compile() runs. These are the original
    // Metal values, including constants already folded out of the SPIR-V.
    std::span<const FunctionConstant> constants;
    // SHA-256 of bytes, borrowed from the parsed library that owns them, or null.
    const uint8_t* content_hash = nullptr;
};

// A post-tessellation vertex function's pipeline state, as the MTL enum values of
// MTLRenderPipelineDescriptor and its MTLVertexDescriptor. The function fetches its patch and
// control-point attributes itself, so the layout is part of the shader.
struct Tessellation {
    struct Attribute {
        uint32_t format = 0, offset = 0, buffer = 0; // MTLVertexFormat, 0: unused.
        friend bool operator==(const Attribute&, const Attribute&) = default;
    };
    struct Buffer {
        uint32_t stride = 0, step_function = 1, step_rate = 1; // stride UINT32_MAX: set per bind.
        friend bool operator==(const Buffer&, const Buffer&) = default;
    };
    uint32_t max_factor = 16;
    uint32_t partition_mode = 0;           // MTLTessellationPartitionMode
    uint32_t factor_step_function = 0;     // MTLTessellationFactorStepFunction
    uint32_t output_winding = 0;           // MTLWinding
    uint32_t control_point_index_type = 0; // MTLTessellationControlPointIndexType
    bool factor_scale = false;
    std::array<Attribute, 31> attributes{};
    std::array<Buffer, 31> buffers{};
    friend bool operator==(const Tessellation&, const Tessellation&) = default;
};

struct Options {
    std::array<uint32_t, 8> color_formats{70}; // MTLPixelFormat, zero for an unused MRT.
    uint32_t depth_format = 0;
    uint32_t samples = 1;
    // Vertex amplification: the pipeline's maxVertexAmplificationCount (1: none) and the count
    // this pipeline is compiled for, the value its functions read as amplification_count. Zero: an
    // ordinary pipeline, whose functions read one and take no words of an amplification.
    uint32_t amplification_max = 1;
    uint32_t amplification_count = 0;
    // Read when the vertex function is a post-tessellation one (Metal ignores it otherwise).
    Tessellation tessellation{};
    std::array<gfx_extended_output, GFX_COLOR_SLOTS> extended{}; // gfx_air_stage.extended
    uint32_t export_flags = 0;                                   // gfx_air_stage.export_flags
    // [[point_coord]] counts from the point's lower edge, as gl_PointCoord does under
    // GL_POINT_SPRITE_COORD_ORIGIN = GL_LOWER_LEFT; Metal's counts from the upper one.
    bool point_coord_lower_left = false;
    // MTLRenderPipelineDescriptor.rasterizationEnabled = NO: the vertex function runs for its stores and
    // nothing is rasterized. It may export no position, and a fragment function has no part in it.
    bool rasterizer_discard = false;
};

struct GpuRange {
    uint64_t iova = 0;
    uint64_t bytes = 0;
};

// RenderingVertex is the Metal vertex function. A patch pipeline runs it on the tessellator's points
// (the domain stage), behind a vertex stage that hands on each patch's position and a hull stage that
// reads its factors; it has no binning program.
enum class Program { RenderingVertex, BinningVertex, Fragment, PatchVertex, Hull };
enum class Pass { Binning, Rendering };

struct Attribute {
    uint8_t index; // Metal [[attribute(n)]].
    uint8_t fetch_slot; // Dense hardware VFD input index.
    uint8_t regid;
    uint8_t components; // VFD destination write mask.
    bool is_float;      // The function declares it as float or half: the fetch converts an integer format.
};

struct ProgramInfo {
    // Upload all of binary at a 128-byte-aligned IOVA. This span belongs to the pipeline.
    std::span<const uint32_t> binary;
    uint32_t instruction_units = 0;
    uint32_t const_vec4s = 0;
    uint32_t branchstack = 0;
    uint32_t full_registers = 0;
    uint32_t half_registers = 0;
    uint32_t wave_size = 0;
    uint64_t private_bytes = 0;
    std::vector<Attribute> attributes;
    uint8_t vertex_id_reg = 0xfc;
    uint8_t instance_id_reg = 0xfc;
    uint8_t primitive_id_reg = 0xfc; // PatchVertex: the hardware's patch count, for the hull stage.
    bool merged_registers = false;
    bool bindless = false;
    bool discard = false;
    bool depth_export = false;
    bool per_sample = false;
    // The fragment function exports [[color(0), index(1)]] (as output 1 of mrt_mask) and
    // attachment 0 is the pipeline's only one, so the Source1 blend factors may read it.
    bool second_output = false;
    uint8_t mrt_mask = 0;
};

enum class Interpolation : uint8_t { perspective, no_perspective, flat };

struct Varying {
    uint8_t slot, regid, components, location;
    Interpolation interpolation = Interpolation::perspective;
};

struct Linkage {
    std::vector<Varying> outputs;
    // Fragment inputs after specialization and dead-input elimination. Location
    // is the packed VPC component offset; components is the original mask.
    std::vector<Varying> inputs;
    uint8_t stride = 0;
    uint8_t fragment_components = 0;
    uint8_t position = 0xff;
    uint8_t point_size = 0xff;
    std::array<uint32_t, 8> interpolation{};
    std::array<uint32_t, 8> replacement{};
};

struct TextureBinding {
    const tex::TextureDescriptor* descriptor = nullptr;
    uint32_t levels = 1;
    uint32_t alpha_one = 0;
    uint32_t swizzle = 0xb1a; // Metal RGBA selectors red, green, blue, alpha.
    uint32_t format_word = 0; // Translator TexelFormat value when requested.
    // The same view's storage descriptor (image loads and stores), when the slot holds a texture.
    const tex::TextureDescriptor* storage = nullptr;
    bool writable = false; // Shaders may write the texture through this binding.
    // The translator's TextureIntegerChannels word: byte c holds 32 minus the bits of channel c of
    // an integer format (metal/format integer_channels_word), else 0.
    uint32_t integer_channels = 0;
    bool cubic = true;        // The view takes the hardware cubic filter (tex::cubic_view).
    bool unorm_clamp = false; // ASTC LDR/sRGB: clamp the floating sample result to [0,1].
};

struct SamplerBinding {
    const tex::SamplerDescriptor* descriptor = nullptr;
    uint32_t runtime_word = 0; // Translator SamplerWord value when requested.
    // A cubic sampler's form for views without the hardware cubic filter (tex::without_cubic);
    // null where the sampler has no cubic filter.
    const tex::SamplerDescriptor* linear = nullptr;
};

struct ArgumentDescriptor {
    uint64_t id;
    tex::TextureDescriptor descriptor;
    uint32_t flags;
    bool cubic = true; // An image: its view takes the hardware cubic filter (tex::cubic_view).
    bool unorm_clamp = false; // ASTC LDR/sRGB: clamp the floating sample result to [0,1].
};

static_assert(GFX_TEXTURE_SLOTS <= sizeof(gfx_texture_classes::slot), "every texture index has a class");

// What a patch draw hands the hull stage beside its buffers (StageBindings::buffers 0..2: the factors,
// the patch indices, the control-point indices; gfx_hull_buffer). Each buffer starts at a multiple of
// 4 and the offset is the rest.
struct PatchBindings {
    uint32_t factor_offset = 0, instance_stride = 0;
    float factor_scale = 1.0f;
    uint32_t patch_index_offset = 0;
    bool patch_indices = false;
    uint32_t control_index_offset = 0;
};

struct StageBindings {
    std::array<GpuRange, 31> buffers;
    std::array<TextureBinding, GFX_TEXTURE_SLOTS> textures;
    std::array<SamplerBinding, GFX_SAMPLER_SLOTS> samplers;
    GpuRange constant_blob;
    uint32_t base_vertex = 0;
    uint32_t base_instance = 0;
    // The draw's vertex amplification: its id and its render target slice offset.
    uint32_t amplification_index = 0;
    uint32_t amplification_layer = 0;
    uint32_t layer_count = 1;   // the pass's render target array length
    uint32_t viewport_count = 1; // the draw's
    std::array<float, 4> blend_color{};
    std::array<std::vector<ArgumentDescriptor>, 2> indirect;
    // The resolved byte stride for each shader-pulled vertex buffer.
    std::array<std::optional<uint32_t>, 31> vertex_strides;
    PatchBindings patch; // the hull stage only
    bool list_operands = false; // fill StageUpload::operands
};

// The binding slots a program's upload reads (StageBindings), one bit per slot. The pipeline fixes them, so a draw
// looks at these and at no other.
struct StageSlots {
    uint32_t buffers = 0, textures = 0, samplers = 0, vertex_strides = 0;
    uint32_t storage_textures = 0; // of textures
};

// A dword of a stage's data that a command processor can fill from memory, for a draw whose arguments are there.
struct DrawOperand {
    enum class Value : uint8_t { base_vertex, base_instance, address_low, address_high, bytes };
    uint32_t dword;
    Value value;
    uint8_t slot = 0; // of the buffer the last three describe
};

struct StageUpload {
    std::vector<uint32_t> data;
    std::vector<DrawOperand> operands; // with StageBindings::list_operands
    std::vector<tex::TextureDescriptor> descriptors;
    struct Directory {
        size_t dword;
        std::vector<HandleRow> rows; // The resident set; the engine makes its table (HandleTable.hpp).
    };
    std::vector<Directory> directories;
    std::vector<uint32_t> null_images;
    // The view-class row the stage reads at GFX_LINEAR_SLOT: linear-view bits followed by ASTC
    // LDR/sRGB sampled-result clamp bits. Both sets have one bit per descriptor slot.
    std::vector<uint32_t> linear_views;
    uint32_t root_dword = UINT32_MAX, status_dword = UINT32_MAX;
    uint32_t buffer_mask = 0;
    uint32_t written_buffers = 0;
    // Texture slots bound as storage textures, and those the function writes.
    uint32_t storage_textures = 0;
    uint32_t written_textures = 0;
    // The function may store memory of its own (not the translator's no_memory_writes). A
    // root table (argument buffer) alone does not make a stage a writer.
    bool writes_memory = true;
};

struct ResidentStage {
    GpuRange binary;
    GpuRange data;
    GpuRange descriptors;
    GpuRange private_memory;
    GpuRange input_attachments;
};

// The factor and parameter buffer the tessellator and the shaders of one device share, sized for two
// subdraws as Turnip's TU_TESS<A8XX>. Its contents live for one subdraw: nothing reads them later.
inline constexpr uint32_t tess_factor_bytes = 0x4040, tess_param_bytes = 0x40000;
inline constexpr uint32_t tess_buffer_bytes = tess_factor_bytes + tess_param_bytes;

// The uploads of a patch pipeline beside the vertex function's and the fragment function's.
struct PatchStages {
    ResidentStage vertex, hull;
    GpuRange constants;  // patch_constants()
    uint64_t buffer = 0; // The device's tess_buffer_bytes.
};

// What a patch pipeline's draws need.
struct PatchInfo {
    bool quad = false;
    uint32_t control_points = 0; // The N of [[patch(_, N)]], 0 when the function states none.
    uint32_t subdraw_size = 0;   // Patches the shared buffer holds per subdraw.
    std::array<uint32_t, 3> system_values{}; // VFD_CNTL_2..4
};

struct DrawState {
    bool primitive_restart = false;
    bool provoking_vertex_last = false;
    bool alpha_to_coverage = false; // Reflects the caller's blend state for depth scheduling.
    bool force_late_depth = false;
    friend bool operator==(const DrawState&, const DrawState&) = default;
};

// The GPU addresses in a pipeline's fixed registers. fixed_state() names them (detail::StateBlock::Address::source);
// each stream fills in where its programs and private memory are.
enum class StateAddress : uint8_t {
    VertexBinary, VertexPrivate, FragmentBinary, FragmentPrivate,
    PatchVertexBinary, PatchVertexPrivate, HullBinary, HullPrivate, TessellationBuffer, count
};
using StateAddresses = std::array<uint64_t, size_t(StateAddress::count)>;
StateAddresses state_addresses(const ResidentStage& vertex, const ResidentStage& fragment, const PatchStages* patch);

// The caller's emission of one segment of the fixed registers.
struct FixedSegments {
    const void* context;
    void (*emit)(const void* context, unsigned segment);
    void operator()(unsigned segment) const { emit(context, segment); }
};

// Compiles the linked AIR pair with the A830 Mesa ir3 backend.
// Callers own VFD source/fetch state, fixed-function raster/depth/blend state,
// resource lifetimes, uploads, memory coherency, and command submission.
struct FragmentEffects {
    bool late_depth;
    bool exports_stencil;
    bool exports_sample_mask;
    bool no_earlyz;
    // Turnip's fs.lrz.force_late_z or lrz.force_late_z (tu_shader.cc:3836-3838,
    // tu_lrz.cc:1303): a memory write (ir3 no_earlyz), a stencil export or a depth
    // export without early fragment tests runs the depth and stencil tests late.
    bool force_late_z;
    // [[early_fragment_tests]]: the user's early tests take precedence above all
    // else (tu_cmd_buffer.cc:8345-8347).
    bool early_fragment_tests;
};

// The cell of the pass's imageblock that a fragment function's [[imageblock_data]] views reach (gfx_air_stage); no bytes:
// the function has none.
struct ImageblockCell {
    uint32_t bytes = 0, alignment = 0;
};

class DirectGraphicsPipeline {
public:
    static DirectGraphicsPipeline compile(ShaderSource vertex, ShaderSource fragment,
                                          const Options& options = {});

    // Two bits per Metal texture slot a stage samples, in vertex, fragment order.
    using TextureMask = std::array<uint64_t, 2>;
    TextureMask texture_mask() const;
    // The class of each slot's bound texture (DirectGraphicsXR.h).
    using TextureClasses = std::array<gfx_texture_classes, 2>;
    DirectGraphicsPipeline specialize_textures(TextureClasses classes) const;
    DirectGraphicsPipeline specialize_variant(TextureClasses classes, uint32_t ablate_mask) const;
    uint64_t cache_bytes() const;

    const ProgramInfo& program(Program program) const;
    const StageSlots& slots(Program program) const;
    // The ir3 statistics of a program's variant (the GPU profile's fsv lines; DirectPerfProfile.hpp) and a content
    // id: FNV-1a over its binary, 48 bits.
    struct VariantStats {
        uint64_t id = 0;
        uint32_t instrs = 0, nops = 0, preamble = 0, mov = 0, cov = 0, loops = 0, ss = 0, sy = 0, sstall = 0;
        uint32_t systall = 0, cat[8] = {}, max_waves = 0, constlen = 0;
    };
    VariantStats variant_stats(Program program) const;
    // The ir3 compiles this pipeline took, tried builds included; 0 when it came from the cache.
    unsigned stage_builds() const;
    const Linkage& linkage(Pass pass) const;
    std::span<const uint8_t> constant_blob(Program program) const;
    std::span<const gfx_air_resource> resources(Program program) const;
    // Reads the bindings in slots(program) only. The first form reports the bindings to the runtime trace; the second
    // replaces what `upload` holds and keeps its memory.
    StageUpload prepare(Program program, const StageBindings& bindings) const;
    void prepare(Program program, const StageBindings& bindings, StageUpload& upload) const;
    void trace_vertex_bindings(std::span<const GpuRange> buffers) const;
    bool can_bin() const;
    bool has_fragment() const;
    // The programs the pipeline has, vertex programs first.
    std::span<const Program> programs() const;
    // Set for a patch pipeline.
    const PatchInfo* patch() const;
    // A patch pipeline's primitive parameters and link maps for a shared buffer at `tess_buffer`.
    std::vector<uint32_t> patch_constants(uint64_t tess_buffer) const;
    // The vertex stage writes OpenGL's clip-space z, [-w, w] (a function of Apple's GL front end).
    bool negative_one_to_one() const;
    // The vertex function names a viewport of its own ([[viewport_array_index]]).
    bool writes_viewport() const;
    // The stage can store memory under some binding: a written buffer slot, or a root table its code
    // may store through (inspect_draw's writer test before any binding exists).
    bool may_store(Program program) const;
    uint32_t input_attachment_mask() const;
    ImageblockCell imageblock() const;

    // Returns pipeline state for the caller's binning_ib or draw_ib. Append
    // fetch state and the draw command in the same IB. The selected pass must
    // have its own uploaded shader binary; omit FS residency during binning.
    std::vector<uint32_t> emit(Pass pass, const ResidentStage& vertex,
                               const ResidentStage& fragment = {},
                               const DrawState& draw = {},
                               const PatchStages* patch = nullptr) const;
    FragmentEffects fragment_effects(const DrawState& draw) const;
    // The same state in two parts. fixed_state() is everything that depends on the pipeline, the pass and
    // the draw state alone (shader programs, linkage, render control, MSAA, depth plane), without addresses:
    // a caller builds it once. It has four segments. `keep` selects registers (StateBlockWriter).
    detail::StateBlock fixed_state(Pass pass, const DrawState& draw,
                                   bool (*keep)(uint32_t reg, bool sysmem) = nullptr, bool sysmem = false) const;
    // The per-draw part: SP_UPDATE_CNTL, the bindless bases, the data UBO loads, the input attachment table.
    // It calls `fixed` for each segment where that one belongs: the loads need the shader configuration set.
    // Every address is checked, also those only the fixed part holds.
    void emit(detail::PacketWriter out, FixedSegments fixed, Pass pass, const ResidentStage& vertex,
              const ResidentStage& fragment, const PatchStages* patch = nullptr) const;
    bool validate(Pass pass, const ResidentStage& vertex, const ResidentStage& fragment,
                  const DrawState& draw, std::span<const uint32_t> words,
                  const PatchStages* patch = nullptr) const;

private:
    struct Impl;
    explicit DirectGraphicsPipeline(std::shared_ptr<const Impl> impl);
    std::shared_ptr<const Impl> impl_;
};

} // namespace piano::a830::gfx
