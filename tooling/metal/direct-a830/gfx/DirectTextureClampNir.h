/* SPDX-License-Identifier: MIT */
#pragma once

#include "nir_builder.h"

// A sparse access has one component more, which says whether its texels have memory: the last one, and no part of the texel.
static inline nir_def *
gfx_texel(nir_builder *b, nir_def *access, bool sparse)
{
    return sparse ? nir_trim_vector(b, access, access->num_components - 1) : access;
}

static inline void
gfx_rewrite_texel(nir_builder *b, nir_def *access, bool sparse, nir_def *texel)
{
    if (sparse) {
        nir_def *parts[NIR_MAX_VEC_COMPONENTS];
        for (unsigned i = 0; i < texel->num_components; ++i)
            parts[i] = nir_channel(b, texel, i);
        parts[texel->num_components] = nir_channel(b, access, access->num_components - 1);
        texel = nir_vec(b, parts, access->num_components);
    }
    nir_def_rewrite_uses_after(access, texel);
}

// A8XX's ASTC decoder produces a floating intermediate for both LDR and HDR. LDR/sRGB views are
// marked in the view-class lookup; clamp only those floating sample results, never HDR or queries.
static inline void
gfx_clamp_unorm_texture(nir_builder *b, nir_tex_instr *tex, nir_def *marked)
{
    if (nir_tex_instr_is_query(tex) || nir_alu_type_get_base_type(tex->dest_type) != nir_type_float)
        return;
    b->cursor = nir_after_instr(&tex->instr);
    nir_def *texel = gfx_texel(b, &tex->def, tex->is_sparse);
    gfx_rewrite_texel(b, &tex->def, tex->is_sparse, nir_bcsel(b, marked, nir_fsat(b, texel), texel));
}
