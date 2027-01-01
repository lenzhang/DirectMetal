/* SPDX-License-Identifier: MIT */
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct piano_render_engine piano_render_engine;
typedef struct piano_render_pipeline piano_render_pipeline;
typedef struct piano_render_buffer piano_render_buffer;
typedef struct piano_render_encoder piano_render_encoder;
typedef struct piano_render_commands piano_render_commands;

enum piano_render_status {
    PIANO_RENDER_OK = 0,
    PIANO_RENDER_INVALID = 1,
    PIANO_RENDER_FAILED = 2,
    PIANO_RENDER_OUT_OF_MEMORY = 3,
    PIANO_RENDER_TIMEOUT = 4,
};

enum piano_render_mode {
    PIANO_RENDER_AUTO = 0,
    PIANO_RENDER_SYSMEM = 1,
    PIANO_RENDER_GMEM = 2,
};

enum piano_render_stage {
    PIANO_RENDER_VERTEX = 0,
    PIANO_RENDER_FRAGMENT = 1,
};

#define PIANO_RENDER_VERTEX_STRIDE_DYNAMIC UINT32_MAX

enum piano_render_index_type {
    PIANO_RENDER_NON_INDEXED = 0,
    PIANO_RENDER_INDEX_UINT16 = 1,
    PIANO_RENDER_INDEX_UINT32 = 2,
};

enum piano_render_visibility_mode {
    PIANO_RENDER_VISIBILITY_DISABLED = 0,
    PIANO_RENDER_VISIBILITY_BOOLEAN = 1,
    PIANO_RENDER_VISIBILITY_COUNTING = 2,
};

/* MTLVisibilityResultType: Reset replaces the slots the pass uses; Accumulate adds its Counting results to
 * them and ORs its Boolean results into them. */
enum piano_render_visibility_type {
    PIANO_RENDER_VISIBILITY_RESET = 0,
    PIANO_RENDER_VISIBILITY_ACCUMULATE = 1,
};

enum piano_render_barrier_scope {
    PIANO_RENDER_BARRIER_BUFFERS = 1u << 0,
    PIANO_RENDER_BARRIER_TEXTURES = 1u << 1,
    PIANO_RENDER_BARRIER_RENDER_TARGETS = 1u << 2,
};

struct piano_render_constant {
    uint32_t index, metal_data_type;
    const void* bytes;
    size_t length;
    const char* name; /* NULL selects index. */
};

struct piano_render_shader {
    const void* bytes;
    size_t length;
    const char* entry;
    const struct piano_render_constant* constants;
    size_t constant_count;
    /* SHA-256 (32 bytes) of the library when its owner holds it: pipeline keys then
     * read no library byte. NULL: the engine hashes the bytes for each key. */
    const uint8_t* content_hash;
};

struct piano_render_vertex_attribute {
    uint32_t format, offset, buffer_index; /* MTLVertexFormat, byte offset, Metal buffer slot. */
};

struct piano_render_vertex_layout {
    uint32_t stride, step_function, step_rate; /* MTLVertexStepFunction. */
};

struct piano_render_blend {
    uint8_t enabled, write_mask;
    uint8_t rgb_operation, alpha_operation;
    uint8_t source_rgb, destination_rgb, source_alpha, destination_alpha;
};

/* MTLRenderPipelineDescriptor's tessellation state, as MTL enum values. Read when the vertex function is
 * a post-tessellation one ([[patch(...)]]); max_factor 0 states none and keeps Metal's defaults, without
 * the vertex descriptor such a function needs for its attributes. */
struct piano_render_tessellation {
    uint32_t max_factor, partition_mode, factor_step_function, output_winding;
    uint32_t control_point_index_type, factor_scale_enabled;
};

struct piano_render_pipeline_desc {
    struct piano_render_shader vertex, fragment;
    uint32_t color_formats[8], depth_format, samples; /* MTLPixelFormat, 0 disables an attachment. */
    struct piano_render_vertex_attribute attributes[31];
    struct piano_render_vertex_layout layouts[31];
    struct piano_render_blend blend[8];
    uint16_t sample_mask;
    uint8_t alpha_to_coverage, alpha_to_one;
    /* Vertex amplification: the pipeline's maxVertexAmplificationCount and the count it is
     * compiled for ([[amplification_count]]). 0 is a pipeline without amplification. A
     * draw of count N takes the pipeline compiled for N and is drawn once per amplification; so
     * does a draw of count 1 whose view mapping has an offset. */
    uint32_t amplification_max, amplification_count;
    struct piano_render_tessellation tessellation;
    /* enum gfx_extended_range (gfx/air.h) of each attachment: the colour and its blend are clamped to it. */
    uint8_t extended_range[8];
    uint8_t rasterizer_discard; /* rasterizationEnabled = NO: the vertex function runs, nothing is drawn. */
    /* What OpenGL's renderer states: its logic operation, MTLLogicOperation plus one (0: none), and
     * [[point_coord]] counted from the point's lower edge. */
    uint8_t logic_operation, point_coord_lower_left;
};

struct piano_render_view {
    piano_render_buffer* buffer;
    uint64_t offset, length; /* 0 length selects the remainder of the allocation. */
};

struct piano_render_surface {
    struct piano_render_view memory;
    uint64_t layer_stride;
    uint32_t row_pitch;
    uint8_t tiled;
    struct piano_render_view flags; /* Optional UBWC flag plane for SYSMEM color/depth. */
    uint64_t flag_layer_stride;
    uint32_t flag_row_pitch;
    uint64_t layer_bytes; /* Owned bytes per slice, excluding other mips between array layers. */
};

struct piano_render_attachment {
    uint32_t format, load, store; /* MTLPixelFormat, MTLLoadAction, MTLStoreAction (0..3). */
    struct piano_render_surface backing, resolve;
    uint32_t clear[4]; /* Native RB_RESOLVE_CLEAR_COLOR RGBA words. */
    uint8_t clear_mask; /* Zero means all channels. Packed D24S8 uses aspect bits 1 and 2. */
};

struct piano_render_pass_desc {
    uint32_t width, height, layers, samples, mode;
    uint8_t latency_sensitive, prefer_gmem, has_render_area;
    uint8_t stage_samples; /* Nonzero: stamp a binned pass's vertex/fragment transition (W-157). */
    uint32_t x, y, area_width, area_height;
    struct piano_render_attachment colors[8], depth, stencil;
    /* Custom sample positions (-[MTLRenderPassDescriptor setSamplePositions:count:]): x, y of
     * each sample in [0, 1) pixel units. Count 0 keeps the standard positions; at most 8. */
    uint32_t sample_position_count;
    float sample_positions[8][2];
    /* Fragment sizes: a byte (width log2 << 2 | height log2, each at most 2) for each 8 by 8 pixels. No buffer:
     * a fragment for each pixel. */
    struct piano_render_view shading_rates;
    uint32_t rates_width, rates_height, rates_pitch; /* Texels, and bytes in multiples of 64. */
};

struct piano_render_texture_desc {
    struct piano_render_view memory;
    uint32_t format, width, height, levels, layers, samples; /* Metal pixel format. */
    uint32_t mode; /* 0 linear, 1 tiled, 2 UBWC. */
    uint32_t row_pitch; /* Nonzero only for a linear IOSurface plane; see plane_offset. */
    uint64_t plane_offset;
    uint32_t base_mip, base_layer, mip_count, layer_count; /* Zero count selects all remaining. */
    uint32_t format_word; /* Translator's runtime texel-format word, when applicable. */
    uint32_t volume_depth; /* Root Z extent for 3D textures, including depth 1. Zero selects 2D or 2D array. */
    uint32_t type, depth; /* tex::TextureType + 1. Zero retains the original 2D/array default. */
    uint32_t surface_code, plane; /* Physical producer packing, independent of the Metal view. */
    /* Sampling view channel mapping for output R, G, B, A: tex::Swizzle + 1 (red 1, green 2,
     * blue 3, alpha 4, zero 5, one 6). All zero selects identity, the texture's own view. */
    uint8_t swizzle[4];
    /* Nonzero: shaders may write the texture through a storage texture slot (Metal ShaderWrite usage,
     * and memory is the texture's own, not a read-only staging copy). */
    uint32_t writable;
    /* tex::TextureType + 1 the shader samples when its cube class differs from the root's `type`: a face of a cube
       as a 2D array, six layers of a 2D array as a cube. Zero samples as `type`. */
    uint32_t view_type;
    /* Nonzero: the small levels are tiled too, tex::TextureSpec::every_level_tiled. A whole word leaves no padding:
     * piano_render_set_texture compares descriptors as bytes. */
    uint32_t every_level_tiled;
};

struct piano_render_texel_buffer_desc {
    struct piano_render_view memory;
    uint32_t format, element_count, structure_texels, format_word;
    uint64_t offset;
};

struct piano_render_sampler_desc {
    uint32_t min_filter, mag_filter, mip_filter; /* 0 nearest (mip none), 1 linear (mip nearest), 2 cubic (mip linear). */
    uint32_t s, t, r; /* 0 repeat, 1 clamp-to-edge, 2 mirrored repeat, 3 clamp-to-border. */
    uint32_t max_anisotropy, depth_compare;
    float min_lod, max_lod, lod_bias;
    uint32_t runtime_word;
    uint8_t normalized_coordinates;
    uint8_t border_color; /* With a clamp-to-border axis: 0 transparent black, 1 opaque black, 3 opaque white. */
    uint8_t reduction;    /* 0 weighted average, 1 minimum, 2 maximum (MTLSamplerReductionMode). */
};

struct piano_render_stencil {
    uint8_t compare, stencil_fail, depth_fail, depth_pass, read_mask, write_mask;
};

struct piano_render_depth_stencil {
    uint8_t depth_write, depth_compare, has_front, has_back;
    struct piano_render_stencil front, back;
};

struct piano_render_rasterizer {
    uint8_t cull_mode, winding, triangle_fill_mode, depth_clip_mode;
    float depth_bias, slope_scale, clamp;
    float line_width; /* Pixels. Below one, zero too, is one. */
};
/* One of several viewports with its scissor rectangle. */
struct piano_render_viewport_scissor {
    double x, y, width, height, znear, zfar;
    int32_t scissor_x, scissor_y, scissor_width, scissor_height;
};

struct piano_render_draw_desc {
    uint32_t primitive, index_type; /* MTLPrimitiveType, piano_render_index_type. */
    uint32_t count, instances, base_vertex, base_instance, first_index;
    uint32_t args_offset;
    uint8_t primitive_restart, provoking_vertex_last;
    struct piano_render_view indices, indirect;
};

/* drawPatches: and drawIndexedPatches: of a pipeline whose vertex function draws patches. */
struct piano_render_patch_draw_desc {
    uint32_t patch_count, instances, first_patch, base_instance; /* A draw without `indirect`. */
    struct piano_render_view indirect; /* MTLDrawPatchIndirectArguments. */
    uint32_t args_offset;
    /* setTessellationFactorBuffer:offset:instanceStride: and setTessellationFactorScale:. Without a
     * buffer every patch is culled. */
    struct piano_render_view factors;
    uint64_t factor_instance_stride;
    float factor_scale;
    struct piano_render_view patch_indices, control_point_indices; /* Optional. */
    uint8_t provoking_vertex_last;
};

struct piano_render_present_desc {
    struct piano_render_view source;
    uint32_t pixel_format, width, height, plane_count, layout; /* IOSurface fourcc and present::Layout. */
    uint64_t offset, row_pitch, length;
    uint32_t scanout_width, scanout_height;
    uint64_t scanout_row_pitch, scanout_length;
    uint8_t half_encoded, dpu_reachable, lossless_plane0, fetch_opaque, lease_acquired, generation_verified;
    /* Called after retirement. Action 0 is a DPU flip, 1 opaque BGRA copy,
       and 2 RGBA16F conversion. Nonzero callback result fails the swap. */
    int (*swap)(void*, uint32_t action, uint64_t fence,
                uint64_t source_iova, uint32_t source_stride, uint32_t dest_stride,
                uint32_t groups_x, uint32_t groups_y, uint32_t threads_x, uint32_t threads_y);
    void* context;
};

/* A frontend can share its open PianoA830 transport. When retain/release
   are NULL, the frontend keeps context alive until all render handles die. */
struct piano_render_transport {
    void* context;
    int32_t (*call)(void*, uint32_t method, const void*, size_t, void*, size_t*);
    int32_t (*map_cpu)(void*, uint32_t token, uint8_t coherent, uintptr_t*, size_t*);
    int32_t (*unmap_cpu)(void*, uint32_t token, uintptr_t);
    void (*retain)(void*);
    void (*release)(void*);
};

int piano_render_enabled(void);
const char* piano_render_last_error(void); /* This thread's diagnostic, valid until its next API call. */
void piano_render_pipeline_defaults(struct piano_render_pipeline_desc*);
void piano_render_pass_defaults(struct piano_render_pass_desc*);
int piano_render_engine_create(uint32_t connection, uint64_t iova_base, uint64_t iova_bytes,
                               piano_render_engine** out);
int piano_render_engine_create_with_transport(const struct piano_render_transport*,
                                              uint64_t iova_base, uint64_t iova_bytes,
                                              piano_render_engine** out);
void piano_render_engine_destroy(piano_render_engine*);
int piano_render_buffer_allocate(piano_render_engine*, size_t bytes, piano_render_buffer** out);
int piano_render_buffer_import(piano_render_engine*, void* pages, size_t bytes, uint8_t read_only,
                               uint64_t cpu_tag, void* owner, void (*retain)(void*),
                               void (*release)(void*), piano_render_buffer** out);
void* piano_render_buffer_contents(piano_render_buffer*);
void piano_render_buffer_destroy(piano_render_buffer*);
int piano_render_pipeline_create(piano_render_engine*, const struct piano_render_pipeline_desc*,
                                 piano_render_pipeline** out);
void piano_render_pipeline_destroy(piano_render_pipeline*);
/* The bytes and the alignment of the record of tile memory (explicit imageblock) that the fragment function names; no
   bytes when it names none. */
void piano_render_pipeline_imageblock(const piano_render_pipeline*, uint32_t* bytes, uint32_t* alignment);
int piano_render_begin(const struct piano_render_pass_desc*, piano_render_encoder** out);
void piano_render_encoder_destroy(piano_render_encoder*);
int piano_render_set_pipeline(piano_render_encoder*, const piano_render_pipeline*);
int piano_render_set_buffer(piano_render_encoder*, uint32_t stage, uint32_t slot,
                            struct piano_render_view);
/* Use PIANO_RENDER_VERTEX_STRIDE_DYNAMIC to leave the stride to the pipeline layout. */
int piano_render_set_vertex_buffer(piano_render_encoder*, uint32_t slot,
                                   struct piano_render_view, uint32_t attribute_stride);
int piano_render_set_texture(piano_render_encoder*, uint32_t stage, uint32_t slot,
                             const struct piano_render_texture_desc*); /* NULL unbinds. */
int piano_render_set_texel_buffer(piano_render_encoder*, uint32_t stage, uint32_t slot,
                                  const struct piano_render_texel_buffer_desc*); /* NULL unbinds. */
int piano_render_set_sampler(piano_render_encoder*, uint32_t stage, uint32_t slot,
                             const struct piano_render_sampler_desc*); /* NULL unbinds. */
int piano_render_set_viewport(piano_render_encoder*, double x, double y, double width, double height,
                              double znear, double zfar);
/* The viewports 1 .. count, for a vertex function that names its viewport; piano_render_set_viewport and
 * piano_render_set_scissor state number 0. */
int piano_render_set_other_viewports(piano_render_encoder*, const struct piano_render_viewport_scissor*, uint32_t count);
int piano_render_set_scissor(piano_render_encoder*, int32_t x, int32_t y, int32_t width, int32_t height);
/* The vertex amplification the following draws belong to: its id and its render target slice
 * offset (setVertexAmplificationCount:viewMappings:). (0, 0) is an ordinary draw. */
int piano_render_set_amplification(piano_render_encoder*, uint32_t index, uint32_t layer_offset);
int piano_render_set_stencil_reference(piano_render_encoder*, uint8_t front, uint8_t back);
int piano_render_set_blend_color(piano_render_encoder*, float red, float green, float blue, float alpha);
int piano_render_set_depth_stencil(piano_render_encoder*, const struct piano_render_depth_stencil*);
int piano_render_set_rasterizer(piano_render_encoder*, const struct piano_render_rasterizer*);
int piano_render_set_visibility_buffer(piano_render_encoder*, struct piano_render_view);
int piano_render_set_visibility_result_mode(piano_render_encoder*, uint32_t mode, uint64_t offset);
int piano_render_set_visibility_result_type(piano_render_encoder*, uint32_t type);
int piano_render_memory_barrier(piano_render_encoder*, uint32_t scope, uint32_t after_stages, uint32_t before_stages);
int piano_render_draw(piano_render_encoder*, const struct piano_render_draw_desc*);
int piano_render_draw_patches(piano_render_encoder*, const struct piano_render_patch_draw_desc*);
/* Render pass merging (DirectRenderEngine::can_stay_open, targets_match, merge). Each writes 1 or 0.
   piano_render_merge moves next's draws into `into` when it writes 1 (next then has no draws and no
   bindings) and changes neither otherwise. */
int piano_render_can_stay_open(const piano_render_encoder*, int* open);
int piano_render_targets_match(const piano_render_encoder* into, const piano_render_encoder* next, int* match);
/* As above, and `actions` is 1 when the attachments match but a load, store or resolve action
   differs (the boundary keeps both passes' end actions, DirectPassEnd::actions). */
int piano_render_targets_match_actions(const piano_render_encoder* into, const piano_render_encoder* next,
                                       int* match, int* actions);
int piano_render_merge(piano_render_encoder* into, piano_render_encoder* next, int* merged);
/* Executing indirect commands on the CPU (DirectRenderEngine::writes, split): whether a draw recorded so far can
   write the buffer, and the pass with those draws, which `encoder` continues. */
int piano_render_writes(const piano_render_encoder* encoder, struct piano_render_view buffer, int* writes);
int piano_render_split(piano_render_engine*, piano_render_encoder* encoder, piano_render_encoder** first);
int piano_render_end(piano_render_engine*, const piano_render_encoder*, piano_render_commands** out);
void piano_render_commands_destroy(piano_render_commands*);
int piano_render_submit(piano_render_engine*, const piano_render_commands*,
                        const struct piano_render_present_desc*, uint64_t* fence);

struct piano_render_fbf_sync_stats {
    uint64_t render_chunks;
    uint64_t fbf_chunks;
    uint64_t fbf_draws;
    uint64_t full_wait_sets;
    uint64_t sysmem_flushes;
    uint64_t clear_invalidates;
    uint64_t gmem_invalidates;
    uint64_t general_discharges;
    uint64_t elided;
};
void piano_render_fbf_sync_stats(struct piano_render_fbf_sync_stats* out);
/* Finished register blocks encoded so far (RenderEncodeStats::state_blocks_built). */
uint64_t piano_render_state_blocks_built(void);

#ifdef __cplusplus
}
#endif
