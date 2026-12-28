/* SPDX-License-Identifier: MIT */
#pragma once

#include "DirectGraphicsXR.h"
#include "air.h"

#ifdef __cplusplus
extern "C" {
#endif

struct fd_dev_id;
struct fd_dev_info;
struct ir3_compiler;
struct ir3_compiler_options;
struct ir3_shader_variant;

enum {
    GFX_BLOB_SLOT = GFX_BUFFER_SLOTS,
    GFX_ID_SLOT = GFX_BLOB_SLOT + 1,
    /* The stage's view-class row: linear-view bits, then ASTC LDR/sRGB result-clamp bits. */
    GFX_LINEAR_SLOT = GFX_ID_SLOT + 2,
    GFX_ARGUMENT_SLOT = GFX_LINEAR_SLOT + 1,
    GFX_PUSH_START = GFX_ARGUMENT_SLOT * 4,
    GFX_DRAW_START = GFX_PUSH_START + GFX_PUSH_DWORDS,
    /* The draw's blend colour, read by a fragment stage that blends (gfx_extended_output.blends). */
    GFX_BLEND_COLOR = GFX_DRAW_START + 4,
    GFX_ARGUMENT_START = GFX_BLEND_COLOR + 4,
    /* Vertex amplification of an amplified pipeline (gfx_air_stage.amplification), both per
     * draw: the amplification's id, and its render target slice offset in the low half with the
     * pass's last slice index (layer count - 1) in the high half, so the slice a vertex function
     * writes stays inside the pass. */
    GFX_AMP_INDEX = GFX_DRAW_START + 2,
    GFX_AMP_LAYER = GFX_DRAW_START + 3,
};

struct gfx_native;
/* `air` by gfx_stage; a missing fragment stage compiles the empty one. */
struct gfx_native *gfx_compile_native(const struct gfx_air_stage *const air[GFX_STAGE_COUNT],
                                      const struct gfx_texture_classes classes[2], const char **error);
struct gfx_native *gfx_compile_native_stage(enum gfx_stage, const struct gfx_air_stage *,
                                            const char **error);
void gfx_free_native(struct gfx_native *);
/* Frees the stages' NIR, about half a megabyte or more for a pipeline, once nobody reads it any more: the variants, the
 * code and its tables, stay. Their `shader` is null then, as in a pipeline read from the cache. */
void gfx_drop_ir(struct gfx_native *);
size_t gfx_native_bytes(const struct gfx_native *);
const struct fd_dev_info *gfx_device(const struct gfx_native *);
const struct ir3_shader_variant *gfx_vertex(const struct gfx_native *, int binning);
const struct ir3_shader_variant *gfx_fragment(const struct gfx_native *);
/* The ir3 compiles of the pipeline's stages, tried builds included; 0 for one read from the cache. */
unsigned gfx_stage_builds(const struct gfx_native *);
/* GFX_PATCH_VERTEX or GFX_HULL of a patch pipeline; null for every other pipeline. */
const struct ir3_shader_variant *gfx_patch_stage(const struct gfx_native *, enum gfx_stage);
int gfx_data_slot(const struct gfx_native *, enum gfx_stage);
uint32_t gfx_data_words(const struct gfx_native *, enum gfx_stage);
/* Bit i: extended-range attachment i still blends in the fragment stage and reads the attachment. */
uint32_t gfx_native_extended_blends(const struct gfx_native *);

/* Thread-local runtime BR_SP compile ablation mask (PIANO_BRSP_ABLATE_* bits).
 * Returns the previous mask so callers restore it with RAII. */
uint32_t gfx_set_compile_ablate_mask(uint32_t mask);
uint32_t gfx_get_compile_ablate_mask(void);

/* Shared/exclusive rwlock guarding Mesa's process-wide ir3_shader_debug during
 * runtime ablation B (NOPREAMBLE|NOUBOOPT) compiles. Normal compiles take the
 * shared reader lock with zero mutation of global state. */
void gfx_ir3_compile_rdlock(void);
void gfx_ir3_compile_rdunlock(void);

/* Acquires the reader lock internally. Call without holding the compile lock. */
struct ir3_compiler *gfx_ir3_compiler_create(const struct fd_dev_id *, const struct fd_dev_info *,
                                           const struct ir3_compiler_options *);

#ifdef __cplusplus
}
#endif
