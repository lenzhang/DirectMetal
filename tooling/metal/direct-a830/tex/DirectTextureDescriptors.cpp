/* SPDX-License-Identifier: MIT
 * The texture layout follows Mesa fd6_layout.c.
 * Copyright © 2018 Rob Clark
 * Copyright © 2018-2019 Google, Inc.
 */
#include "DirectTextureDescriptors.hpp"
#include "FormatCaps.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace piano::a830::tex {
namespace {

constexpr uint32_t page = 4096;
constexpr uint64_t address_limit = uint64_t{1} << 49; // BASE_HI has 17 bits.
constexpr uint32_t max_image_dimension = 16384;
constexpr uint32_t max_volume_dimension = 2048;
constexpr uint32_t linear_mip_threshold = 16;
constexpr float max_lod = 4095.0f / 256;

constexpr uint64_t align_up(uint64_t value, uint32_t alignment)
{
    return (value + alignment - 1) & ~(uint64_t(alignment) - 1);
}

constexpr uint32_t minify(uint32_t value, uint32_t level)
{
    return std::max(1u, value >> level);
}

constexpr uint32_t round_up_blocks(uint32_t extent, uint32_t block)
{
    return (extent + block - 1) / block;
}

constexpr bool is_cube(TextureType type)
{
    return type == TextureType::cube || type == TextureType::cube_array;
}

constexpr bool is_1d(TextureType type)
{
    return type == TextureType::d1 || type == TextureType::d1_array;
}

struct Block {
    uint32_t width, height;
};

constexpr Block flag_block(const TextureSpec& spec, uint32_t cpp)
{
    if (format_info(spec.format).rg8() && spec.samples == 1 && !spec.mutable_format)
        return {16, 8};
    if (spec.samples > 1 && cpp / spec.samples <= 2) {
        // fd6_layout.c fdl6_get_ubwc_blockwidth's 1/2-byte MSAA blocks.
        if (spec.samples == 2) return {8, 4};
        if (spec.samples == 4) return {4, 4};
        if (spec.samples == 8) return {4, 2};
    }
    if (cpp == 32)
        return {4, 2};
    return {cpp > 4 ? 64 / cpp : 16, 4};
}

const char* spec_error(const TextureSpec& spec)
{
    if (static_cast<unsigned>(spec.type) > static_cast<unsigned>(TextureType::d1_array) ||
        static_cast<unsigned>(spec.mode) > static_cast<unsigned>(LayoutMode::ubwc))
        return "unknown texture type or layout mode";

    const bool volume = spec.type == TextureType::d3;
    const auto max_extent = volume ? max_volume_dimension : max_image_dimension;
    if (!spec.width || !spec.height || !spec.depth || !spec.layers ||
        spec.width > max_extent || spec.height > max_extent || spec.depth > max_extent ||
        !spec.mip_levels || spec.mip_levels > uint32_t(std::bit_width(std::max({spec.width, spec.height, spec.depth}))))
        return "texture dimensions or mip count are out of range";

    if (spec.samples != 1 && ((spec.samples != 2 && spec.samples != 4 && spec.samples != 8) ||
        (spec.type != TextureType::d2 && spec.type != TextureType::d2_array) ||
        spec.mip_levels != 1 || spec.linear_import))
        return "texture type or layout does not support this sample count";

    if ((!volume && spec.depth != 1) ||
        ((volume || spec.type == TextureType::d1 || spec.type == TextureType::d2) && spec.layers != 1) ||
        (is_1d(spec.type) && (spec.height != 1 || format_info(spec.format).depth_stencil())) ||
        (is_cube(spec.type) && (spec.width != spec.height || spec.layers % 6)) ||
        (spec.type == TextureType::cube && spec.layers != 6))
        return "texture extents do not match the texture type";
    return nullptr;
}

uint32_t format_word(const FormatInfo& format, bool swap_rb, const ComponentMapping& components)
{
    // Gen8 uses X/Y/Z/W = 3/4/5/6 and ZERO/ONE = 1/2.
    constexpr std::array encodings{3u, 4u, 5u, 6u, 1u, 2u};
    const auto& caps = requireCaps(format.format);
    const auto mapping = formatComponents(format);
    // Linear 1555 has its own sampler code. Tiled reads use canonical 5551.
    uint32_t word = (!swap_rb && format.format == Format::a1bgr5_unorm ? caps.rb : caps.sp) |
                    ((swap_rb ? caps.spSwap : 0u) << 8);
    for (unsigned i = 0; i < components.size(); ++i) {
        auto component = static_cast<unsigned>(components[i]);
        if (component >= encodings.size())
            throw std::invalid_argument("unknown texture swizzle");
        if (component < mapping.size())
            component = static_cast<unsigned>(mapping[component]);
        word |= encodings[component] << (10 + i * 3);
    }
    return word;
}

uint32_t range_count(uint32_t base, uint32_t requested, uint32_t total)
{
    if (base >= total || !requested || (requested != remaining && requested > total - base))
        throw std::invalid_argument("texture view range is out of bounds");
    return requested == remaining ? total - base : requested;
}

void validate_span(GpuAllocation allocation, uint64_t offset, uint64_t bytes, uint32_t alignment)
{
    if (!allocation.iova || allocation.iova >= address_limit ||
        offset > allocation.size_bytes || bytes > allocation.size_bytes - offset ||
        offset >= address_limit - allocation.iova || bytes > address_limit - allocation.iova - offset ||
        (allocation.iova + offset) % alignment)
        throw std::invalid_argument("GPU allocation is too small, outside the descriptor address space or misaligned");
}

uint32_t lod_fixed(float lod)
{
    return static_cast<uint32_t>(std::clamp(lod, 0.0f, max_lod) * 256);
}

uint32_t texture_type(TextureType type)
{
    switch (type) {
    case TextureType::d1:
    case TextureType::d1_array: return 0; // A6XX_TEX_1D
    case TextureType::d2:
    case TextureType::d2_array: return 1;
    case TextureType::cube:
    case TextureType::cube_array: return 2;
    case TextureType::d3: return 3;
    case TextureType::buffer: return 4;
    }
    throw std::invalid_argument("unknown texture view type");
}

} // namespace

// The row pitch an external (explicit) linear import must have for the GPU to use it in place. Turnip's
// fdl6_layout_image linear path (src/freedreno/fdl/fd6_layout.c, pinned Mesa 285c1ae0620, lines 186-216) gives
// pitchalign 0 (64 B) for a power-of-two cpp <= 4 and cpp_shift - 2 (16 texels) for cpp 8 and 16, then
// fdl_set_pitchalign(pitchalign + 6), and refuses an explicit pitch that is not a multiple (line 221). Its comment names
// the reason for the 16 texels: the 16x4-aligned GMEM store, which our render path stages separately (stage_edges).
// Sampled XR10 carriers keep their 64-byte rule (3bb0409d9); this is also the device's minimum linear alignment answer.
// Any other pitch below this is padded (single row) or sampled through a repacked shadow, never handed to the GPU as is.
uint32_t linear_import_alignment(Format format)
{
    const auto& info = format_info(format);
    return info.numeric == Numeric::XR || info.numeric == Numeric::Video ? 64 : std::max(64u, 16 * info.bytes);
}

TextureLayout TextureLayout::create(const TextureSpec& spec)
{
    const char* error;
    auto layout = try_create(spec, error);
    if (!layout)
        throw std::invalid_argument(error);
    return std::move(*layout);
}

std::optional<TextureLayout> TextureLayout::try_create(const TextureSpec& spec, const char*& error) noexcept
{
    error = nullptr;
    const auto fail = [&](const char* cause) {
        error = cause;
        return std::nullopt;
    };
    const auto found = std::ranges::find(format_table, spec.format, &FormatInfo::format);
    if (found == std::end(format_table))
        return fail("unknown texture format");
    const auto& info = *found;
    // Turnip tu_formats.cc:651-656: a7xx+ supports 8x MSAA except for 128-bit formats.
    if (spec.samples == 8 && info.bytes > 8)
        return fail("8x MSAA supports formats up to 64 bits per pixel; 128-bit formats are excluded");
    if (spec.type == TextureType::buffer) {
        const auto base = spec.linear_import.value_or(LinearImport{0});
        const uint64_t bytes = uint64_t(spec.width) * info.bytes;
        const unsigned alignment = std::min(4u, info.bytes & -info.bytes);
        if (!spec.width || spec.width > max_typed_buffer_elements || spec.height != 1 || spec.depth != 1 ||
            spec.mip_levels != 1 || spec.samples != 1 || spec.layers != 1 || info.blocked() ||
            info.depth_stencil() || base.offset % alignment || base.offset > address_limit - bytes)
            return fail("invalid typed buffer geometry");
        TextureLayout layout;
        layout.spec_ = spec;
        layout.base_alignment_ = layout.row_alignment_ = alignment;
        layout.layer_stride_ = bytes;
        layout.size_ = base.offset + bytes;
        layout.mips_[0] = {.width = spec.width, .height = 1, .depth = 1,
            .row_pitch = base.row_pitch ? base.row_pitch : uint32_t(std::min<uint64_t>(bytes, UINT32_MAX)),
            .offset = base.offset, .slice_bytes = bytes, .mode = LayoutMode::linear};
        return layout;
    }
    if ((error = spec_error(spec)))
        return std::nullopt;
    if (info.buffer_only())
        return fail("three-component format requires a typed buffer");
    if (info.blocked() && spec.samples != 1)
        return fail("block formats cannot be multisampled");
    const auto format_bytes = info.bytes;
    const auto threshold = linear_mip_threshold * info.block_width;
    const auto cpp = format_bytes * spec.samples;
    const bool volume = spec.type == TextureType::d3;
    // SYSMEM A2D reads multisample sources as TILE6_3 even below the
    // single-sample linear mip threshold (see validate_surfaces).
    const bool tile_all = info.depth_stencil() || (spec.every_level_tiled && spec.mode != LayoutMode::linear && !is_1d(spec.type)) ||
        (spec.samples > 1 && spec.mode != LayoutMode::linear && spec.width < threshold);
    const bool rg8 = format_info(spec.format).rg8() && spec.samples == 1 && !spec.mutable_format;
    const bool tiled = tile_all || (spec.mode != LayoutMode::linear && !is_1d(spec.type) &&
                                 spec.width >= threshold);
    // A830 lacks 8-bpp UBWC. FDL also disables UBWC for mipmapped volumes with Z > 1.
    const bool ubwc = tiled && spec.mode == LayoutMode::ubwc && format_info(spec.format).ubwc() && cpp <= 32 &&
                      spec.width >= threshold && (spec.depth == 1 || spec.mip_levels == 1);

    TextureLayout layout;
    layout.spec_ = spec;
    layout.base_alignment_ = tiled ? page : 64;
    layout.tile_all_ = tile_all;
    const uint32_t pitch_per_tile = rg8 || cpp == 1 ? 128 : 64 * std::max(cpp, 4u);
    const uint32_t tile_height = rg8 || cpp == 1 ? 32 : 16;
    layout.row_alignment_ = tiled ? pitch_per_tile : 64 * cpp;

    // IOSurface luma/chroma planes can end immediately after their last row
    // even when viewed through a 4-channel width-scaled format (e.g. RGBA8Uint
    // on '420v' plane 1). GMEM validates its own store padding before using it.
    const bool exact_rows = spec.linear_import &&
        (info.numeric == Numeric::XR || info.numeric == Numeric::Video || info.channels <= 2 ||
         plane_encoding(spec.linear_import->surface_code, spec.linear_import->plane).valid_bits != 0);
    uint64_t import_offset = 0;
    const uint32_t row_bytes = round_up_blocks(spec.width, info.block_width) * cpp;
    uint32_t pitch0 = uint32_t(align_up(row_bytes, layout.row_alignment_));
    if (spec.linear_import) {
        const auto& imported = *spec.linear_import;
        layout.row_alignment_ = linear_import_alignment(spec.format);
        const auto rows = round_up_blocks(spec.height, info.block_height);
        if (tiled || spec.mode != LayoutMode::linear || spec.type != TextureType::d2 || spec.mip_levels != 1 ||
            imported.row_pitch < row_bytes ||
            imported.row_pitch >= (1u << 21) ||
            (imported.offset % layout.base_alignment_ && !imported.allow_repack) ||
            imported.offset >= address_limit)
            return fail("invalid linear texture import pitch, offset or geometry");
        import_offset = imported.offset;
        pitch0 = imported.row_pitch;
        const bool unaligned_offset = import_offset % layout.base_alignment_;
        if (unaligned_offset || pitch0 % layout.row_alignment_) {
            if (!unaligned_offset && rows == 1)
                pitch0 = uint32_t(align_up(row_bytes, layout.row_alignment_));
            else if (!imported.allow_repack)
                return fail("linear texture pitch requires repacking");
            else
                layout.row_alignment_ = 64;   // kept as the caller laid it out; needs_linear_repack() stages GPU access
        }
    }

    const auto [block_width, block_height] = flag_block(spec, cpp);
    const bool mipmapped = spec.mip_levels > 1;
    const uint32_t flag_height_alignment = mipmapped ? 64 : 16;
    const auto flag_width = mipmapped ? std::bit_ceil(spec.width) : spec.width;
    const auto flag_height = mipmapped ? std::bit_ceil(spec.height) : spec.height;
    const auto flag_width0 = uint32_t(align_up(round_up_blocks(flag_width, block_width), 64));
    const auto flag_height0 = uint32_t(align_up(round_up_blocks(flag_height, block_height), flag_height_alignment));

    uint64_t color_bytes = 0;
    uint64_t min_volume_stride = 0;
    for (uint32_t level = 0; level < spec.mip_levels; ++level) {
        auto& mip = layout.mips_[level];
        mip.width = minify(spec.width, level);
        mip.height = minify(spec.height, level);
        mip.depth = minify(spec.depth, level);
        mip.row_pitch = spec.linear_import ? pitch0 : uint32_t(align_up(minify(pitch0, level), layout.row_alignment_));
        const bool tiled_level = tiled && (tile_all || mip.width >= threshold);
        mip.mode = tiled_level ? LayoutMode::tiled : LayoutMode::linear;

        // GMEM stores can overfetch the last level in 16x4 tiles.
        const bool sampled_only = spec.linear_import &&
            (spec.linear_import->sampled_only || import_offset % layout.base_alignment_ ||
             pitch0 % linear_import_alignment(spec.format));
        const uint32_t height_alignment = tiled_level ? tile_height :
            (!exact_rows && !sampled_only && level + 1 == spec.mip_levels ? 4 : 1);
        const uint64_t rows_bytes = align_up(round_up_blocks(mip.height, info.block_height), height_alignment) * mip.row_pitch;
        mip.offset = import_offset + color_bytes;
        if (!volume) {
            mip.slice_bytes = rows_bytes;
        } else if (level == 0) {
            mip.slice_bytes = align_up(rows_bytes, page);
        } else if (min_volume_stride) {
            mip.slice_bytes = min_volume_stride;
        } else {
            const uint64_t quartered = std::max(uint64_t{1}, layout.mips_[0].slice_bytes >> (2 * level));
            const auto previous_pitch = layout.mips_[level - 1].row_pitch;
            const auto stride = mip.row_pitch == previous_pitch / 2 ? std::max(quartered, rows_bytes) : rows_bytes;
            mip.slice_bytes = align_up(stride, page);
            if (mip.row_pitch != previous_pitch / 2 || stride != quartered || mip.slice_bytes != stride)
                min_volume_stride = mip.slice_bytes;
        }
        color_bytes += mip.slice_bytes * mip.depth;

        if (ubwc && tiled_level) {
            mip.mode = LayoutMode::ubwc;
            color_bytes = align_up(color_bytes, page);
            mip.flag_pitch = uint32_t(align_up(minify(flag_width0, level), 64));
            const auto flag_rows = align_up(minify(flag_height0, level), flag_height_alignment);
            mip.flag_slice_bytes = align_up(mip.flag_pitch * flag_rows, page);
            mip.flag_offset = layout.flag_layer_stride_;
            layout.flag_layer_stride_ += mip.flag_slice_bytes;
        }
    }

    layout.layer_stride_ = volume ? 0 : align_up(color_bytes, page);
    const auto slice_count = volume ? spec.depth : spec.layers;
    const uint64_t fixed_color = volume || spec.linear_import ? color_bytes : 0;
    const uint64_t color_stride = fixed_color ? 0 : layout.layer_stride_;
    const uint64_t flag_stride = layout.flag_layer_stride_;
    const uint64_t space = address_limit - import_offset;
    if (fixed_color > space || color_stride + flag_stride > (space - fixed_color) / slice_count)
        return fail("texture allocation exceeds the descriptor address space");
    const uint64_t flags_bytes = flag_stride * slice_count;
    for (uint32_t level = 0; level < spec.mip_levels; ++level)
        layout.mips_[level].offset += flags_bytes;

    layout.tiled_storage_ = layout.mips_.front().mode != LayoutMode::linear;
    layout.terminal_slice_bytes_ = layout.mips_[spec.mip_levels - 1].slice_bytes;
    const uint64_t total_color = fixed_color + color_stride * slice_count;
    layout.size_ = import_offset + flags_bytes + total_color;
    if (spec.format == Format::depth32_stencil8) {
        layout.stencil_offset_ = layout.size_;
        auto stencil_spec = spec;
        stencil_spec.format = Format::stencil8;
        stencil_spec.mode = LayoutMode::tiled;
        const auto stencil = try_create(stencil_spec, error);
        if (!stencil)
            return std::nullopt;
        if (stencil->size_bytes() > address_limit - layout.stencil_offset_)
            return fail("stencil plane exceeds the texture address space");
        layout.size_ += stencil->size_bytes();
    }
    return layout;
}

uint64_t TextureLayout::logical_end() const
{
    if (!spec_.linear_import || spec_.type == TextureType::buffer)
        return size_;
    const auto& m = mips_[0];
    const auto& f = format_info(spec_.format);
    const uint64_t rows = round_up_blocks(m.height, f.block_height);
    const uint64_t row = uint64_t(round_up_blocks(m.width, f.block_width)) * f.bytes;
    // create() has already checked offset + padded rows * pitch and row <= pitch.
    return m.offset + (rows - 1) * m.row_pitch + row;
}

bool TextureLayout::needs_linear_repack() const
{
    return spec_.linear_import && spec_.type != TextureType::buffer &&
           (mips_[0].row_pitch % linear_import_alignment(spec_.format) || mips_[0].offset % base_alignment_);
}

TextureLayout TextureLayout::bounded(uint64_t end) const
{
    if (logical_end() > end)
        throw std::invalid_argument("texture exceeds its backing range");
    auto result = *this;
    if (end < size_) {
        result.size_ = end;
        result.mips_[0].slice_bytes = end - mips_[0].offset;
    }
    return result;
}

uint64_t TextureLayout::minimum_backing_bytes() const
{
    return spec_.format == Format::a8_unorm ? logical_end() : size_;
}

TextureLayout TextureLayout::swizzled(const ComponentMapping& swizzle) const
{
    auto result = *this;
    result.swizzle_ = swizzle;
    return result;
}

TextureLayout TextureLayout::subview(Format format, const TextureView& view) const
{
    if (spec_.format == Format::depth32_stencil8 && format == Format::x32_stencil8)
        return stencil_plane().subview(format, view);

    const auto levels = range_count(view.base_mip, view.mip_count, spec_.mip_levels);
    const auto layers = range_count(view.base_layer, view.layer_count, spec_.layers);
    const auto type = view.type.value_or(spec_.type);
    const bool volume = spec_.type == TextureType::d3 && type == TextureType::d3;
    const bool one_d = is_1d(spec_.type) &&
                       (type == TextureType::d1_array || (type == TextureType::d1 && layers == 1));
    const bool planar = (spec_.type == TextureType::d2 || spec_.type == TextureType::d2_array) &&
                        (type == TextureType::d2_array || (type == TextureType::d2 && layers == 1));
    // A cube's faces are slices: a cube view takes six, a cube-array view whole cubes, and the
    // faces read as 2D layers (pack_texture's rules; Desk View's cube view of one level). Six layers of
    // a 2D array read as a cube too (Metal's view table; Turnip's CUBE_COMPATIBLE image), when square.
    const bool cube_view = (type == TextureType::cube && layers == 6) ||
                           (type == TextureType::cube_array && layers % 6 == 0);
    const bool cubemap = (is_cube(spec_.type) &&
                          (cube_view || type == TextureType::d2_array || (type == TextureType::d2 && layers == 1))) ||
                         (spec_.type == TextureType::d2_array && cube_view &&
                          mips_[view.base_mip].width == mips_[view.base_mip].height);   // range_count checked base_mip
    // The same bytes as texels of another format of the same size.
    const bool texels = spec_.type == TextureType::buffer && type == TextureType::buffer;
    if ((!volume && !one_d && !planar && !cubemap && !texels) || layers >= (1u << 12) ||
        !std::isfinite(view.min_lod_clamp))
        throw std::invalid_argument("invalid texture subview");

    const auto& source = format_info(spec_.format);
    const auto& target = format_info(format);
    const auto first = mips_[view.base_mip];
    const bool same_stencil_plane =
        (spec_.format == Format::depth24_stencil8 && format == Format::x24_stencil8) ||
        ((spec_.format == Format::stencil8 || spec_.format == Format::x32_stencil8) &&
         (format == Format::stencil8 || format == Format::x32_stencil8));
    // Depth tiling and the immutable RG8 tile geometry differ from color layouts
    // of the same byte size. UBWC also encodes the channel layout.
    if (source.bytes != target.bytes || source.block_width != target.block_width ||
        source.block_height != target.block_height ||
        ((source.depth_stencil() || target.depth_stencil()) && format != spec_.format && !same_stencil_plane) ||
        (first.mode != LayoutMode::linear && spec_.samples == 1 && !spec_.mutable_format &&
         source.rg8() != target.rg8()) ||
        (first.mode == LayoutMode::ubwc && source.hw_format != target.hw_format))
        throw std::invalid_argument("texture view format is incompatible with the backing layout");
    format_word(target, false, view.swizzle); // Validate the requested hardware channels.

    auto result = *this;
    auto& spec = result.spec_;
    spec.format = format;
    spec.type = type;
    spec.width = first.width;
    spec.height = first.height;
    spec.depth = first.depth;
    spec.mip_levels = levels;
    spec.layers = layers;
    if (format == Format::depth32_stencil8)
        result.stencil_view_ = std::make_shared<TextureLayout>(stencil_plane().subview(Format::stencil8, view));
    result.swizzle_ = view.swizzle;
    result.min_lod_clamp_ = std::max(0.0f, std::max(min_lod_clamp_, view.min_lod_clamp) - float(view.base_mip));
    for (uint32_t level = 0; level < levels; ++level) {
        auto mip = mips_[view.base_mip + level];
        mip.offset += layer_stride_ * view.base_layer;
        if (mip.flag_slice_bytes)
            mip.flag_offset += flag_layer_stride_ * view.base_layer;
        result.mips_[level] = mip;
    }
    // The render C API can pass through the explicit pitch and offset of a
    // single linear subresource via the existing linear-plane fields.
    if (planar && levels == 1 && layers == 1 && spec.samples == 1 && first.mode == LayoutMode::linear) {
        spec.mode = LayoutMode::linear;
        auto imported = spec.linear_import.value_or(LinearImport{first.row_pitch});
        imported.offset = result.mips_.front().offset;
        spec.linear_import = imported;
        // A bounded R8 import may have no padding after its last texel.
        // An A8 alias needs the full sampling span so stage_a8 can detect it.
        if (format == Format::a8_unorm && spec_.linear_import) {
            auto& plane = result.mips_.front();
            plane.slice_bytes = uint64_t(plane.row_pitch) * plane.height;
            result.size_ = std::max(result.size_, plane.offset + plane.slice_bytes);
        }
    }
    return result;
}

TextureLayout TextureLayout::stencil_plane() const
{
    if (spec_.format != Format::depth32_stencil8)
        throw std::invalid_argument("no separate stencil plane");
    if (stencil_view_)
        return *stencil_view_;
    auto plane = spec_;
    plane.format = Format::stencil8;
    plane.mode = LayoutMode::tiled;
    auto result = create(plane);
    if (result.size_ > address_limit - stencil_offset_)
        throw std::invalid_argument("stencil plane exceeds the texture address space");
    for (uint32_t i = 0; i < plane.mip_levels; ++i)
        result.mips_[i].offset += stencil_offset_;
    result.size_ += stencil_offset_;
    return result;
}

uint64_t TextureLayout::layer_stride(uint32_t level) const
{
    if (level >= spec_.mip_levels)
        throw std::invalid_argument("texture mip level is out of bounds");
    return spec_.type == TextureType::d3 ? mips_[level].slice_bytes : layer_stride_;
}

Subresource TextureLayout::subresource(uint32_t level, uint32_t layer) const
{
    const auto stride = layer_stride(level);
    const auto& mip = mips_[level];
    if (layer >= (spec_.type == TextureType::d3 ? mip.depth : spec_.layers))
        throw std::invalid_argument("texture layer out of bounds");
    const auto flags = mip.flag_slice_bytes ? flag_layer_stride_ : 0;
    return {mip.offset + layer * stride, mip.slice_bytes, stride,
            mip.flag_offset + layer * flags, mip.flag_slice_bytes, flags, mip.row_pitch, mip.flag_pitch};
}

TextureDescriptors pack_texture(const TextureLayout& layout, const TextureView& view, GpuAllocation allocation)
{
    if (layout.needs_linear_repack())
        throw std::invalid_argument("linear texture pitch requires repacking before GPU access");
    const auto& spec = layout.spec();
    const auto type = view.type.value_or(spec.type);
    if (!format_info(spec.format).texture_unit())
        throw std::invalid_argument("the texture unit has no encoding for this format");
    const auto layout_swizzle = layout.swizzle();
    auto swizzle = view.swizzle;
    for (auto& channel : swizzle) {
        const auto index = static_cast<unsigned>(channel);
        if (index < layout_swizzle.size())
            channel = layout_swizzle[index];
    }
    if (spec.type == TextureType::buffer || type == TextureType::buffer) {
        if (type != spec.type || view.base_layer || view.base_mip ||
            range_count(0, view.layer_count, 1) != 1 || range_count(0, view.mip_count, 1) != 1)
            throw std::invalid_argument("invalid typed buffer view");
        const auto words = pack_typed_buffer({.format = spec.format, .offset = layout.mips()[0].offset,
            .element_count = spec.width, .swizzle = swizzle}, allocation);
        return {words, words};
    }
    const auto hw_type = texture_type(type);
    const auto levels = range_count(view.base_mip, view.mip_count, spec.mip_levels);
    const auto& mip = layout.mips()[view.base_mip];
    if (format_info(spec.format).numeric == Numeric::Video)
        throw std::invalid_argument("video format is not sampled in place");
    const bool volume = spec.type == TextureType::d3;
    const auto layers = range_count(view.base_layer, view.layer_count, volume ? mip.depth : spec.layers);
    const bool cube = is_cube(type);
    if (is_1d(type) != is_1d(spec.type) ||
        ((type == TextureType::d1 || type == TextureType::d2) && layers != 1)
        || (spec.samples > 1 && type != TextureType::d2 && type != TextureType::d2_array) ||
        (type == TextureType::d3 && (!volume || view.base_layer || layers != mip.depth)) ||
        (volume && type != TextureType::d3 && (levels != 1 || cube)) ||
        (cube && (spec.width != spec.height || layers % 6)) ||
        (type == TextureType::cube && layers != 6) || layers >= (1u << 12) ||
        !std::isfinite(view.min_lod_clamp))
        throw std::invalid_argument("texture view type, layer count or minimum LOD is out of range");

    validate_span(allocation, 0, layout.size_bytes(), layout.base_alignment());
    const auto selected = layout.subresource(view.base_mip, view.base_layer);
    const uint64_t stride = selected.stride;
    if (stride / page >= (1u << 23))
        throw std::invalid_argument("texture layer stride exceeds ARRAY_SLICE_OFFSET");
    const uint64_t base = allocation.iova + selected.offset;
    const auto& format = format_info(spec.format);
    const bool tiled_mip = mip.mode != LayoutMode::linear;

    TextureDescriptors result{};
    auto& d = result.sampled;
    d[0] = uint32_t(base);
    d[1] = uint32_t(base >> 32) | (hw_type << 17) | ((cube ? layers / 6 : layers) << 20);
    d[2] = mip.width | (mip.height << 15) | (uint32_t(std::countr_zero(spec.samples)) << 30);
    d[3] = format_word(format, !layout.tiled_storage() || spec.mutable_format, swizzle);
    d[4] = (tiled_mip ? 3u : 0u) | (uint32_t(layout.tile_all()) << 4) | (uint32_t(format.numeric == Numeric::Srgb) << 5);
    d[5] = uint32_t(spec.mutable_format && tiled_mip) << 31;
    d[6] = (mip.row_pitch * 8) | ((uint32_t(std::countr_zero(layout.row_alignment())) - 6u) << 24) | ((levels - 1) << 28);
    d[7] = uint32_t(stride / page);
    d[9] = lod_fixed(std::max(view.min_lod_clamp, layout.min_lod_clamp()) - float(view.base_mip)) << 19;

    if (type == TextureType::d3) {
        const auto terminal_pages = layout.terminal_slice_bytes() / page;
        // A single-level view uses only ARRAY_SLICE_OFFSET. For multiple levels,
        // a large terminal stride is safe only while the hardware can quarter it.
        if (terminal_pages >= 16) {
            for (uint32_t i = 1; i < levels; ++i) {
                if (layout.mips()[view.base_mip + i].slice_bytes != (stride >> (2 * i)))
                    throw std::invalid_argument("3D minimum layer stride exceeds MIN_ARRAY_SLIZE_OFFSET");
            }
        }
        d[7] |= uint32_t(terminal_pages & 15) << 24;
    }

    if (mip.mode == LayoutMode::ubwc) {
        const uint64_t flag_stride = layout.flag_layer_stride();
        if (mip.flag_pitch / 64 >= (1u << 8) || flag_stride / page >= (1u << 15))
            throw std::invalid_argument("UBWC metadata pitch exceeds its descriptor field");
        const auto [block_width, block_height] = flag_block(spec, format.bytes * spec.samples);
        const uint64_t flag = allocation.iova + selected.flag_offset;
        const auto log_w = uint32_t(std::bit_width(round_up_blocks(mip.width, block_width) - 1));
        const auto log_h = uint32_t(std::bit_width(round_up_blocks(mip.height, block_height) - 1));
        d[4] |= uint32_t(flag) | (1u << 2);
        d[5] |= uint32_t(flag >> 32) | ((mip.flag_pitch / 64) << 17);
        d[8] = uint32_t(flag_stride / page) | (log_w << 24) | (log_h << 28);
    }

    result.storage = d;
    if (spec.format == Format::depth24_stencil8 || spec.format == Format::x24_stencil8)
        result.storage[3] = (d[3] & ~255u) | (mip.mode == LayoutMode::ubwc ? 0x91 : 0x30);
    if (cube)
        result.storage[1] = uint32_t(base >> 32) | (1u << 17) | (layers << 20);
    return result;
}

TextureDescriptor pack_input_attachment(Format format, uint32_t width, uint32_t height,
                                        uint32_t layers, uint32_t samples, AttachmentPlane color,
                                        bool gmem, bool tiled, std::optional<AttachmentPlane> flags)
{
    // The translator reads A8's alpha through the R8 view of the same byte.
    const auto& info = format_info(format == Format::a8_unorm ? Format::r8_unorm : format);
    const uint64_t pitch = uint64_t(color.row_pitch) * (gmem ? 1 : 8);
    const uint64_t stride = layers > 1 ? color.layer_stride : 0;
    if (color.address >= address_limit || color.address % 64 || pitch >= (1u << 24) ||
        stride % page || stride / page >= (1u << 23) || layers >= (1u << 12))
        throw std::invalid_argument("input attachment surface exceeds texture descriptor fields");

    TextureDescriptor d{};
    d[0] = uint32_t(color.address);
    d[1] = uint32_t(color.address >> 32) | (texture_type(TextureType::d2) << 17) | (layers << 20);
    d[2] = width | (height << 15) | (uint32_t(std::countr_zero(samples)) << 30);
    d[3] = format_word(info, !gmem && !tiled, identity_swizzle);
    d[4] = (gmem ? 2u : tiled ? 3u : 0u) | (uint32_t(info.numeric == Numeric::Srgb) << 5);
    // Turnip's TILE6_2 input uses bytes per tile row. Ordinary Gen8
    // texture descriptors encode the system memory row pitch in bits.
    d[6] = uint32_t(pitch);
    d[7] = uint32_t(stride / page);
    if (flags) {
        const uint64_t flag_stride = layers > 1 ? flags->layer_stride : 0;
        if (flags->address >= address_limit || flags->address % 64 || flags->row_pitch % 64 ||
            flags->row_pitch / 64 >= (1u << 8) || flag_stride % page || flag_stride / page >= (1u << 15))
            throw std::invalid_argument("input attachment UBWC metadata exceeds texture descriptor fields");
        const auto [block_width, block_height] = flag_block({.format = format, .samples = samples},
                                                           info.bytes * samples);
        const auto log_w = uint32_t(std::bit_width(round_up_blocks(width, block_width) - 1));
        const auto log_h = uint32_t(std::bit_width(round_up_blocks(height, block_height) - 1));
        d[4] |= uint32_t(flags->address) | (1u << 2);
        d[5] = uint32_t(flags->address >> 32) | ((flags->row_pitch / 64) << 17);
        d[8] = uint32_t(flag_stride / page) | (log_w << 24) | (log_h << 28);
    }
    return d;
}

TextureDescriptor pack_typed_buffer(const TypedBufferView& view, GpuAllocation allocation)
{
    const auto& format = format_info(view.format);
    if (format.blocked() || !view.element_count || view.element_count > max_typed_buffer_elements ||
        !view.structure_texels || view.structure_texels >= (1u << 12))
        throw std::invalid_argument("typed buffer element count or structure size is out of range");
    validate_span(allocation, view.offset, uint64_t(view.element_count) * format.bytes, std::min(format.bytes & -format.bytes, 4u));
    const auto base = allocation.iova + view.offset;
    TextureDescriptor words{};
    words[0] = uint32_t(base); // INSTANCE_DESC_BASE_LO keeps the intra-cache-line bits.
    words[1] = uint32_t(base >> 32) | (4u << 17) | (view.structure_texels << 20);
    words[2] = view.element_count;
    words[3] = format_word(format, true, view.swizzle);
    words[4] = uint32_t(format.numeric == Numeric::Srgb) << 5;
    return words;
}

namespace {
// Turnip's tu6_tex_filter (tu_util.h:345-358): A6XX_TEX_NEAREST 0, LINEAR 1 or ANISO 2 under
// anisotropy, CUBIC 3 whatever the anisotropy.
uint32_t hardware_filter(Filter filter, uint32_t aniso)
{
    switch (filter) {
    case Filter::nearest: return 0;
    case Filter::linear: return aniso ? 2 : 1;
    case Filter::cubic: return 3;
    }
    return 0;
}
} // namespace

SamplerDescriptor pack_sampler(const SamplerSpec& sampler)
{
    const auto min = static_cast<uint32_t>(sampler.min_filter);
    const auto mag = static_cast<uint32_t>(sampler.mag_filter);
    const auto mip = static_cast<uint32_t>(sampler.mip_filter);
    const auto s = static_cast<uint32_t>(sampler.s);
    const auto t = static_cast<uint32_t>(sampler.t);
    const auto r = static_cast<uint32_t>(sampler.r);
    const auto compare = static_cast<uint32_t>(sampler.depth_compare);
    const auto border = static_cast<uint32_t>(sampler.border_color);
    const auto table = sampler.border_table_index.value_or(0);
    const auto reduction = static_cast<uint32_t>(sampler.reduction);
    if (min > 2 || mag > 2 || mip > 2 || s > 4 || t > 4 || r > 4 || compare > 7 || border > 3 || reduction > 2 ||
        table >= (1u << 25) || !sampler.max_anisotropy || sampler.max_anisotropy > 16 ||
        !std::isfinite(sampler.min_lod) || !std::isfinite(sampler.max_lod) || !std::isfinite(sampler.lod_bias) ||
        sampler.min_lod > sampler.max_lod)
        throw std::invalid_argument("sampler state is out of range");

    const auto aniso = uint32_t(std::bit_width(sampler.max_anisotropy >> 1));
    const uint32_t bias = uint32_t(int32_t(std::clamp(sampler.lod_bias, -16.0f, 4095.0f / 256) * 256)) & 0x1fff;
    const bool fast_border = (s == 3 || t == 3 || r == 3) && !sampler.border_table_index;
    return {
        uint32_t(sampler.mip_filter == MipFilter::linear) | (uint32_t(sampler.mip_filter == MipFilter::none) << 1) |
            (hardware_filter(sampler.mag_filter, aniso) << 2) | (hardware_filter(sampler.min_filter, aniso) << 4) |
            (s << 6) | (t << 9) | (r << 12) | (bias << 16) | (aniso << 29),
        // tu_sampler.cc (A8XX): REDUCTION_MODE in TEX_SAMP_1 when the mode is not the weighted average.
        lod_fixed(sampler.max_lod) | (lod_fixed(sampler.min_lod) << 12) | (reduction << 24) | (compare << 26) |
            (uint32_t(!sampler.seamless_cube) << 30) | (uint32_t(!sampler.normalized_coordinates) << 31),
        fast_border ? (1u | (border << 1)) : (table << 7),
        0,
    };
}

TextureDescriptor sampler_slot(const SamplerDescriptor& sampler)
{
    TextureDescriptor slot{};
    std::ranges::copy(sampler, slot.begin());
    return slot;
}

void DescriptorTable::set(uint32_t index, const TextureDescriptor& descriptor)
{
    if (index >= slots_.size())
        throw std::invalid_argument("descriptor index exceeds table capacity");
    slots_[index] = descriptor;
}

void DescriptorTable::set(uint32_t index, const SamplerDescriptor& sampler)
{
    set(index, sampler_slot(sampler));
}

} // namespace piano::a830::tex
