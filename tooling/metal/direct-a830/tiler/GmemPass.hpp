// SPDX-License-Identifier: MIT
#pragma once

#include "DirectGmemTiler.hpp"
#include "../RegisterPack.hpp"
#include "../tex/DirectTextureDescriptors.hpp"

namespace piano::a830::tiler::pass_detail {

inline constexpr uint32_t depth_id = 8, stencil_id = 9;

struct FormatInfo {
    uint32_t cpp, rb, swap;
    tex::Numeric numeric = tex::Numeric::Unorm;
};

constexpr FormatInfo format_info(Format format)
{
    // fd6_format_table.c, a6xx_enums.xml.
    switch (format) {
    case Format::RGBA8:       return {4, 0x30, 0};
    case Format::BGRA8:       return {4, 0x30, 1};
    case Format::BGR10A2:     return {4, 0x37, 1};
    case Format::RGBA16Float: return {8, 0x62, 0};
    case Format::RGBA32Float: return {16, 0x82, 0};
    case Format::Depth16: return {2, 0x15, 0};
    case Format::Depth24Stencil8: return {4, 0xa0, 0};
    case Format::Depth32Float: return {4, 0x4a, 0};
    case Format::Stencil8:    return {1, 0x05, 0};
    }
    for (const auto& info : tex::format_table)
        if (info.metal == metal_color(format) && info.color())
            return {info.bytes, info.rb(), info.rb_swap(), info.numeric};
    return {0, 0xff, 0};
}

// The CCU event resolves byte channels: it averages the stored codes of each byte and drops the fraction, and it takes sample 0
// of an integer format. Every other colour resolve needs the 2D unit's format conversion: sRGB averages linear light (Turnip's
// blit_can_resolve refuses it too), a channel of 4, 5, 6 or 10 bits does not end at a byte, and wide channels, floating point,
// SNORM and the RG8 tile layout never fitted the event.
constexpr const tex::FormatInfo* resolve_2d(Format format)
{
    if (format == Format::RGBA16Float) return &tex::format_info(tex::Format::rgba16_float);
    if (format == Format::RGBA32Float) return &tex::format_info(tex::Format::rgba32_float);
    if (format == Format::BGR10A2) return &tex::format_info(tex::Format::bgr10a2_unorm);
    if (uint32_t(format) < 0x400) return nullptr;
    const auto& info = tex::metal_format_info(metal_color(format));
    return info.numeric == tex::Numeric::Srgb || info.numeric == tex::Numeric::Snorm || info.numeric == tex::Numeric::Float ||
           (info.numeric == tex::Numeric::Unorm && info.channel_bits() != 8) || info.rg8() || info.bytes >= 2 * info.channels
        ? &info : nullptr;
}

// tu_clear_blit.cc format_to_ifmt, keyed on the width of the red channel.
constexpr a6xx_2d_ifmt resolve_ifmt(const tex::FormatInfo& f)
{
    if (f.numeric == tex::Numeric::Depth)
        return R2D_FLOAT32;
    if (f.numeric == tex::Numeric::Stencil)
        return R2D_INT8;
    if (f.numeric == tex::Numeric::Srgb)
        return R2D_UNORM8_SRGB;
    if (f.format == tex::Format::rgb9e5_float)
        return R2D_FLOAT16;
    const uint32_t bits = f.channel_bits();
    if (bits <= 8)
        return f.integer() ? R2D_INT8 : R2D_UNORM8;
    if (bits <= 11)
        return f.integer() ? R2D_INT16 : R2D_FLOAT16;
    if (bits == 16)
        return f.numeric == tex::Numeric::Float ? R2D_FLOAT16 : f.integer() ? R2D_INT16 : R2D_FLOAT32;
    return f.integer() ? R2D_INT32 : R2D_FLOAT32;
}

// The format a resolve reads its samples with. The render backend stores MTL A1BGR5 as 5:5:5:1 (rb()), which the
// texture unit's own 1:5:5:5 code would read one bit off.
constexpr uint32_t resolve_source(const tex::FormatInfo& f)
{
    return f.format == tex::Format::a1bgr5_unorm ? f.rb() : f.hw_format;
}

// r2d_setup_common: the 10:10:10:2 destination format outputs as FP16.
constexpr a6xx_format resolve_output(a6xx_format destination)
{
    return destination == FMT6_10_10_10_2_UNORM_DEST ? FMT6_16_16_16_16_FLOAT : destination;
}

inline const std::optional<Attachment>& attachment(const Pass& pass, uint32_t id)
{
    if (id < depth_id)
        return pass.colors[id];
    return id == depth_id ? pass.depth : pass.stencil;
}

constexpr bool resolves(StoreAction action)
{
    return action == StoreAction::MultisampleResolve || action == StoreAction::StoreAndMultisampleResolve;
}

constexpr bool stores(StoreAction action)
{
    return action == StoreAction::Store || action == StoreAction::StoreAndMultisampleResolve;
}

// tu_clear_blit.cc aspect_write_mask_generic_clear selects the two
// components of Z24S8, even though the payload occupies four bytes.
constexpr bool preserve_aspect(const Attachment& att)
{
    return att.format == Format::Depth24Stencil8 && att.load == LoadAction::Clear &&
           att.backing.range.iova && (att.clear_mask & 3) != 3;
}

constexpr bool uses_backing(const Attachment& att)
{
    return att.load == LoadAction::Load || preserve_aspect(att) || stores(att.store);
}

inline Rect area(const Pass& pass)
{
    return pass.render_area.value_or(Rect{0, 0, pass.width, pass.height});
}

} // namespace piano::a830::tiler::pass_detail
