/* SPDX-License-Identifier: MIT */
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* GFX_VERTEX is always the Metal vertex function. For a post-tessellation vertex function it is the
 * hardware's domain stage (DS), and the pipeline has two more stages, which the translator makes:
 * GFX_PATCH_VERTEX (VS, one vertex per patch) and GFX_HULL (HS), which reads the patch's factors. */
enum gfx_stage { GFX_VERTEX, GFX_FRAGMENT, GFX_PATCH_VERTEX, GFX_HULL, GFX_STAGE_COUNT };
enum gfx_resource_kind { GFX_BUFFER, GFX_BLOB, GFX_TEXTURE, GFX_SAMPLER, GFX_COMBINED,
                         GFX_ARGUMENTS, GFX_IMAGE_IDS, GFX_SAMPLER_IDS,
                         GFX_IMAGE_HEAP, GFX_SAMPLER_HEAP, GFX_INPUT_ATTACHMENT,
                         /* A storage texture slot (image load, store, size), read only or written. */
                         GFX_STORAGE_IMAGE, GFX_STORAGE_IMAGE_WRITE };
enum gfx_word_kind { GFX_ZERO, GFX_BASE_VERTEX_INSTANCE, GFX_TEXTURE_LEVELS, GFX_SAMPLER_WORD,
                     GFX_TEXTURE_ALPHA, GFX_TEXTURE_SWIZZLE, GFX_TEXTURE_FORMAT,
                     GFX_ROOT_ADDRESS, GFX_STATUS_ADDRESS, GFX_GUEST_BASE, GFX_LAYER_COUNT,
                     GFX_VERTEX_STRIDE,
                     /* A storage texture's integer channel widths (the translator's TextureIntegerChannels). */
                     GFX_TEXTURE_INTEGER_CHANNELS,
                     /* The hull stage's words (tess::PatchWords), in the translator's order. */
                     GFX_TESS_FACTOR_OFFSET, GFX_TESS_INSTANCE_STRIDE, GFX_TESS_FACTOR_SCALE,
                     GFX_PATCH_INDEX_OFFSET, GFX_PATCH_INDEX_BOUND, GFX_CONTROL_INDEX_OFFSET,
                     /* The draw's viewports: a vertex function's index at or past them is viewport 0. */
                     GFX_VIEWPORT_COUNT };
/* The hull stage's buffer slots. Its data UBO is its own, so they share no slot with the encoder's. */
enum gfx_hull_buffer { GFX_HULL_FACTORS, GFX_HULL_PATCH_INDICES, GFX_HULL_CONTROL_INDICES, GFX_HULL_BUFFERS };
enum { GFX_UNUSED = UINT32_MAX, GFX_PUSH_DWORDS = 32, GFX_BUFFER_SLOTS = 31,
       GFX_TEXTURE_SLOTS = 31, GFX_SAMPLER_SLOTS = 16, GFX_COLOR_SLOTS = 8, GFX_MAX_UBO_DWORDS = 16383 * 4,
       /* Metal's vertex attribute indices 0..30 (MTLVertexDescriptor); the VFD has 32 slots
        * (a6xx.xml VFD_DEST_CNTL length 32, Turnip MAX_VERTEX_ATTRIBS 32, A830 vs_max_inputs_count 32). */
       GFX_VERTEX_ATTRIBUTES = 31 };

/* The MTLVertexDescriptor a post-tessellation vertex function fetches from. The function reads every
 * attribute itself, so the translator needs the real layout (a plain vertex function's is the VFD's). */
struct gfx_air_patch_layout {
    struct { uint32_t format, offset, buffer; } attributes[31]; /* MTLVertexFormat, 0: unused. */
    struct { uint32_t stride, step_function, step_rate; } buffers[31]; /* stride UINT32_MAX: dynamic. */
};
/* MTLRenderPipelineDescriptor's tessellation state, as MTL enum values. */
struct gfx_air_tessellation {
    uint32_t max_factor, partition_mode, factor_step_function, output_winding;
    uint32_t control_point_index_type, factor_scale;
    struct gfx_air_patch_layout layout;
};

struct gfx_air_options {
    uint32_t samples;
    uint32_t color_formats[8]; /* MTLPixelFormat values */
    uint32_t depth_format;
    /* Vertex amplification: the pipeline's maxVertexAmplificationCount (1: none) and the count
     * this pipeline is compiled for, the value of [[amplification_count]] (a specialization).
     * Zero: an ordinary pipeline, whose functions read one. */
    uint32_t amplification_max, amplification_count;
    /* Read when the vertex function is a post-tessellation one; null: Metal's defaults. */
    const struct gfx_air_tessellation *tessellation;
};

struct gfx_air_resource {
    uint32_t set, binding, kind;
    uint32_t buffer, texture, sampler, sampler_word; /* texture is the MRT index for an input attachment. */
    uint32_t heap_index;
    float min_lod, max_lod, lod_bias;
    uint32_t anisotropy;
};

/* The descriptor slots a resource takes: a combined texture and its sampler; a runtime separate
 * sampler (GFX_SAMPLER bound at a slot, GFX_SAMPLER_HEAP) and its linear twin
 * (tex::without_cubic) in the next slot; one for a texture or a heap image. A sample through a
 * twinned sampler adds the bit of its paired texture slot in the stage's linear-view set
 * (GFX_LINEAR_SLOT), so a cubic sampler filters cubically exactly where the texture it samples
 * takes the cubic filter (tex::cubic_view). gfx/air.rs allocates the same counts. */
static inline uint32_t gfx_linear_twin(const struct gfx_air_resource *resource)
{
    return resource->kind == GFX_SAMPLER_HEAP ||
           (resource->kind == GFX_SAMPLER && resource->sampler != GFX_UNUSED);
}
static inline uint32_t gfx_resource_slots(const struct gfx_air_resource *resource)
{
    switch (resource->kind) {
    case GFX_COMBINED: return 2;
    case GFX_SAMPLER: case GFX_SAMPLER_HEAP: return 1 + gfx_linear_twin(resource);
    case GFX_TEXTURE: case GFX_IMAGE_HEAP: case GFX_STORAGE_IMAGE:
    case GFX_STORAGE_IMAGE_WRITE: return 1;
    default: return 0;
    }
}
/* The descriptors one heap element takes: its slots in every heap class. */
static inline uint32_t gfx_heap_stride(const struct gfx_air_resource *resources, size_t count)
{
    uint32_t stride = 0;
    for (size_t i = 0; i < count; ++i)
        if (resources[i].kind == GFX_IMAGE_HEAP || resources[i].kind == GFX_SAMPLER_HEAP)
            stride += gfx_resource_slots(&resources[i]);
    return stride;
}

struct gfx_air_word {
    uint32_t offset, kind, slot, mask;
};

struct gfx_air_spec {
    uint32_t id, size;
    uint64_t value;
};

/* A colour attachment of the pipeline that renders an extended-range format (MTL 550-555) into its RGBA16Float
 * image. Apple's GPUs clamp the source of a blend, the destination it reads and its result (measured on an M5
 * Pro), and a float attachment clamps nothing. The range is that of the codes, [-384/510, 639/510] (552, 554), or
 * its linear light (553). 555 (SPLIT) blends and fetches in the range of the codes, yet stores the linear one. */
enum gfx_extended_range { GFX_RANGE_NONE, GFX_RANGE_ENCODED, GFX_RANGE_LINEAR, GFX_RANGE_SPLIT };
struct gfx_extended_output {
    uint8_t range;  /* gfx_extended_range: the function's colour is clamped to it, alpha to [0, 1]. */
    uint8_t blends; /* 1: the fragment stage reads the attachment and blends; the blender only writes. */
    uint8_t rgb_operation, alpha_operation; /* MTLBlendOperation, MTLBlendFactor */
    uint8_t source_rgb, destination_rgb, source_alpha, destination_alpha;
};
/* The colour attachment that holds words 4 * i on of an imageblock cell of `bytes` bytes is GFX_COLOR_SLOTS - 1 - i:
 * its MTLPixelFormat (RGBA32Uint, or R32Uint and RG32Uint for the last one or two words), 0 past the cell. The
 * translator's imageblock_attachments. */
static inline uint32_t gfx_imageblock_format(uint32_t bytes, uint32_t i)
{
    const uint32_t words = (bytes + 3) / 4;
    return words <= 4 * i ? 0 : words - 4 * i == 1 ? 53 : words - 4 * i == 2 ? 103 : 123;
}
enum { GFX_EXPORT_COVERAGE = 0x100, GFX_EXPORT_ALPHA_ONE = 0x200, GFX_EXPORT_SAMPLES = 0xff };

struct gfx_air_stage {
    const uint32_t *words;
    size_t word_count;
    const char *entry;
    const struct gfx_air_resource *resources;
    size_t resource_count;
    const struct gfx_air_word *push;
    size_t push_count;
    const struct gfx_air_word *arguments;
    size_t argument_count;
    const struct gfx_air_spec *spec;
    size_t spec_count;
    const uint8_t *blob;
    size_t blob_bytes;
    uint32_t bindings, writes, heap_slots, force_sample_shading;
    uint32_t attributes[GFX_VERTEX_ATTRIBUTES]; /* Linked vertex location to Metal attribute index. */
    /* Not zero: the stage belongs to a pipeline amplified for that count. Its vertex stage reads
     * [[amplification_id]] from GFX_AMP_INDEX and adds GFX_AMP_LAYER to its render target
     * slice; a fragment stage reads the same index. Each amplification is a draw of its own. */
    uint32_t amplification;
    /* 1: the translator proved the function stores no memory of its own (no buffer, pointer,
     * texture or atomic write; the ExecutionStatus words its resident checks update are the
     * driver's). 0: it may write, the safe reading of a stage restored without the field. */
    uint32_t no_memory_writes;
    /* 1: colour attachment 0 is the pipeline's only one, so its blend may read the fragment
     * function's [[color(0), index(1)]]. 0: nothing reads that output, and the compiler drops it:
     * the hardware takes it through output 1, which is attachment 1's. */
    uint32_t second_output;
    /* 1: a vertex stage whose z is OpenGL's clip space, [-w, w] (its module's language is Apple's
     * "OpenGL GLSL"); 0: Metal's [0, w], and every fragment stage. */
    uint32_t negative_one_to_one;
    /* GFX_VERTEX of a post-tessellation function: its patch (MTLPatchType: 1 triangle, 2 quad; 0 for
     * every other stage) and the N of [[patch(_, N)]] (0: not stated). */
    uint32_t patch_type, control_points;
    /* The byte the translator put the hull's push words at; `push` counts from it. */
    uint32_t push_base;
    /* Buffer slots (GFX_VERTEX: vertex buffers a post-tessellation function pulls attributes from;
     * GFX_HULL: gfx_hull_buffer) where the translator reads, in whole words, elements that need not
     * end on one, so a buffer may end inside a word it reads. Such a word is the bytes the buffer
     * holds, and 0 for the rest (DirectGraphicsCompiler.c, lower_data). */
    uint32_t tail_buffers;
    /* GFX_VERTEX: a bit for each linked vertex location whose [[attribute(n)]] the function declares as float
     * or half. Metal converts an integer vertex format that such an attribute reads: 5 is read as 5.0. */
    uint32_t float_attributes;
    /* Fragment stage: the bytes of the imageblock cell its function's [[imageblock_data]] views reach and their
     * alignment, 0 without one. The cell's words are the texels of colour attachments 7, 6, .. (gfx_imageblock_format),
     * which the function reads as input attachments and writes as colours; the pipeline names none there. */
    uint32_t imageblock_bytes, imageblock_alignment;
    /* Fragment stage, from the pipeline (the translator leaves both 0). */
    struct gfx_extended_output extended[GFX_COLOR_SLOTS];
    /* Where the stage blends: the pass's sample count (GFX_EXPORT_SAMPLES), and alpha-to-coverage and
     * alpha-to-one, which the blender would take from the blended alpha. */
    uint32_t export_flags;
};

/* `stages` has GFX_STAGE_COUNT entries, null where the pipeline has no such stage. */
typedef int (*gfx_air_consumer)(void *, const struct gfx_air_stage *const *stages);
int gfx_translate_air(const uint8_t *, size_t, const uint8_t *, size_t, const char *, const char *,
                      const struct gfx_air_options *, gfx_air_consumer, void *, char *, size_t);

/* Stage data is borrowed for the callback. Intended for host compile-only use. */
struct piano_direct_function_constant;
typedef int (*gfx_air_stage_consumer)(void *, const struct gfx_air_stage *);
int gfx_translate_stage_air(const uint8_t *, size_t, const char *, uint32_t stage,
                            const struct piano_direct_function_constant *, size_t,
                            gfx_air_stage_consumer, void *, char *, size_t);

#ifdef __cplusplus
}
#endif
