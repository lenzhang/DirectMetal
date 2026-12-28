/* SPDX-License-Identifier: MIT */
#include "texture.hpp"
#include "MappedCopy.hpp"
#include "tex/DirectTextureIO.hpp"
#include "tex/FormatCaps.hpp"

#include "compiler.h"

#include "fd6_hw.h"
#include "a8xx_descriptors.xml.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace {

using piano::a830::SamplerAddress;
namespace tex = piano::a830::tex;

uint32_t nearest_lod(float lod)
{
    // The translator's SamplerWord rounds up strictly past a half on its 1/64 LOD grid.
    const auto units = uint32_t(std::clamp(std::isnan(lod) ? 0.0f : lod, 0.0f, 15.0f) * 64);
    return (units + 31) / 64;
}

tex::AddressMode hardware_address(uint32_t state)
{
    switch (SamplerAddress(state & 7)) {
    case SamplerAddress::clamp_to_edge: return tex::AddressMode::clamp_to_edge;
    case SamplerAddress::mirror_clamp_to_edge: return tex::AddressMode::mirror_clamp_to_edge;
    case SamplerAddress::repeat: return tex::AddressMode::repeat;
    case SamplerAddress::mirror_repeat: return tex::AddressMode::mirror_repeat;
    case SamplerAddress::clamp_to_zero:
    case SamplerAddress::clamp_to_border: return tex::AddressMode::clamp_to_border;
    }
    throw std::invalid_argument("unsupported sampler address mode");
}

} // namespace

uint32_t piano::a830::sampler_word(const Sampler& sampler)
{
    // Match the translator's metal/sampler.rs SamplerWord::of bit layout.
    return uint32_t(!sampler.normalized_coordinates) |
           (uint32_t(sampler.min_filter == SamplerFilter::linear) << 1) |
           (uint32_t(sampler.mag_filter == SamplerFilter::linear) << 2) |
           (uint32_t(sampler.mip_filter) << 3) |
           (uint32_t(sampler.address_s) << 5) |
           (uint32_t(sampler.address_t) << 8) |
           (uint32_t(sampler.address_r) << 11) |
           (uint32_t(sampler.border_color) << 14) |
           (uint32_t(sampler.compare) << 16) |
           (uint32_t(sampler.reduction) << 19) |
           (uint32_t(sampler.max_anisotropy > 1) << 21) |
           (nearest_lod(sampler.min_lod) << 22) |
           ((15 - nearest_lod(sampler.max_lod)) << 26) |
           (uint32_t(sampler.min_filter == SamplerFilter::cubic || sampler.mag_filter == SamplerFilter::cubic) << 30);
}

namespace piano::a830::detail {
namespace {

pipe_format mesa_format(PixelFormat format)
{
    return tex::pipeFormat<pipe_format>(tex::nativeKey(format));
}

} // namespace

std::shared_ptr<const ImageLayout> image_layout(uint32_t chip, PixelFormat format,
                                                uint32_t width, uint32_t height, uint32_t row_bytes,
                                                uint64_t max_bo_bytes)
{
    const auto fmt = mesa_format(format);
    const uint64_t minimum = uint64_t(util_format_get_nblocksx(fmt, width)) * util_format_get_blocksize(fmt);
    if (!width || !height || width > 16384 || height > 16384 ||
        (row_bytes && row_bytes < minimum) ||
        std::max<uint64_t>(minimum, row_bytes) * util_format_get_nblocksy(fmt, height) > max_bo_bytes)
        throw std::invalid_argument("compute texture dimensions or pitch are out of range");

    const fd_dev_id id{.chip_id = chip};
    const auto info = fd_dev_info(&id);
    const fdl_image_params params{.format = fmt, .nr_samples = 1, .width0 = width, .height0 = height,
                                  .depth0 = 1, .mip_levels = 1, .array_size = 1};
    const fdl_explicit_layout pitch{.offset = 0, .pitch = row_bytes};
    auto image = std::make_shared<ImageLayout>();
    image->format = format;
    if (!fdl6_layout_image(&image->layout, &info, &params, row_bytes ? &pitch : nullptr) ||
        !image->layout.size || image->layout.size > max_bo_bytes ||
        uint64_t(image->layout.pitch0) * 8 > A8XX_TEX_MEMOBJ_6_TEX_LINE_OFFSET__MASK)
        throw std::invalid_argument("compute texture layout exceeds the A830 pitch or BO limit");
    return image;
}

ImageDescriptor image_descriptor(const ImageLayout& image, uint64_t address, bool storage)
{
    if (image.borrowed_descriptors)
        return (*image.borrowed_descriptors)[storage];
    const auto* layout = &image.layout;
    fdl_view_args args{.iova = address, .level_count = 1, .layer_count = 1,
                             .swiz = {PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y, PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W},
                             .format = layout->format, .type = FDL_VIEW_TYPE_2D};
    if (image.format == PixelFormat::bgra10_xr || image.format == PixelFormat::bgra10_xr_srgb)
        std::swap(args.swiz[0], args.swiz[2]);
    if (image.format == PixelFormat::a8_unorm)
        args.swiz[0] = args.swiz[1] = args.swiz[2] = PIPE_SWIZZLE_0;
    fdl6_view view{};
    fdl6_view_init<A8XX>(&view, &layout, &args, true);
    ImageDescriptor result;
    std::ranges::copy(storage ? std::span(view.storage_descriptor) : std::span(view.descriptor),
                      result.begin());
    return result;
}

uint32_t texture_sample_type(PixelFormat format)
{
    switch (tex::requireCaps(tex::nativeKey(format)).numeric) {
    case tex::Numeric::Uint:
    case tex::Numeric::Stencil: return PIANO_DIRECT_TEX_UINT;
    case tex::Numeric::Sint: return PIANO_DIRECT_TEX_SINT;
    default: return PIANO_DIRECT_TEX_FLOAT;
    }
}

bool texture_has_alpha(PixelFormat format)
{
    return format == PixelFormat::a8_unorm || util_format_has_alpha(mesa_format(format));
}

uint32_t texture_integer_channels(PixelFormat format)
{
    if (texture_sample_type(format) == PIANO_DIRECT_TEX_FLOAT)
        return 0;
    const auto* desc = util_format_description(mesa_format(format));
    uint32_t result = 0;
    for (unsigned c = 0; c < 4; ++c)
        result |= (32u - desc->channel[c % desc->nr_channels].size) << (8 * c);
    return result;
}

} // namespace piano::a830::detail

namespace piano::a830::tex {

SamplerDescriptor pack_sampler(uint32_t word, bool integer, const Sampler* sampler, bool cubic)
{
    // AIR converts Metal pixel coordinates before sampling.
    const auto mip = MipFilter((word >> 3) & 3);
    const auto border = [](uint32_t address) { return SamplerAddress(address & 7) == SamplerAddress::clamp_to_border; };
    auto color = BorderColor::transparent_black;
    if (border(word >> 5) || border(word >> 8) || border(word >> 11)) {
        switch (SamplerBorderColor((word >> 14) & 3)) {
        case SamplerBorderColor::transparent_black: break;
        case SamplerBorderColor::opaque_black: color = BorderColor::opaque_black; break;
        case SamplerBorderColor::opaque_white: color = BorderColor::opaque_white; break;
        }
    }
    // The word's CUBIC bit (30) states a cubic min or mag filter, not which: a bound Sampler
    // states it; a word alone (an immutable sampler) reads each filter without its linear bit
    // as the cubic one. An integer view reads unfiltered, as with a linear filter.
    const bool stated = sampler && (sampler->min_filter == SamplerFilter::cubic ||
                                    sampler->mag_filter == SamplerFilter::cubic);
    const auto filter = [&](uint32_t linear_bit, SamplerFilter bound) {
        if (integer)
            return Filter::nearest;
        if (word & linear_bit)
            return Filter::linear;
        if (!(word & (1u << 30)) || (stated && bound != SamplerFilter::cubic))
            return Filter::nearest;
        return cubic ? Filter::cubic : Filter::linear;
    };
    return pack_sampler({
        .min_filter = filter(2, sampler ? sampler->min_filter : SamplerFilter::nearest),
        .mag_filter = filter(4, sampler ? sampler->mag_filter : SamplerFilter::nearest),
        .mip_filter = integer && mip == MipFilter::linear ? MipFilter::nearest : mip,
        .s = hardware_address(word >> 5),
        .t = hardware_address(word >> 8),
        .r = hardware_address(word >> 11),
        .max_anisotropy = sampler ? sampler->max_anisotropy : 1,
        .depth_compare = Compare((word >> 16) & 7),
        .min_lod = sampler && mip != MipFilter::none ? sampler->min_lod : 0,
        .max_lod = mip == MipFilter::none ? 0 : sampler ? sampler->max_lod : 4095.0f / 256,
        .border_color = color,
        .reduction = Reduction((word >> 19) & 3),   // sampler_word bits 20:19
    });
}

namespace {
uint64_t span_bytes(uint64_t row, uint64_t pitch, uint32_t count)
{
    if (pitch < row || (count > 1 && pitch > (UINT64_MAX - row) / (count - 1)))
        throw std::out_of_range("invalid texture transfer pitch");
    return row + (count - 1) * pitch;
}
} // namespace

Transfer Transfer::region(const TextureLayout& layout, uint32_t level, uint32_t slice,
                          uint32_t x, uint32_t y, uint32_t z, uint32_t w, uint32_t h, uint32_t d,
                          uint64_t pitch, uint64_t image, Aspect aspect)
{
    const auto& spec = layout.spec();
    const auto& info = format_info(spec.format);
    const bool split = spec.format == Format::depth32_stencil8;
    if (!w || !h || !d || level >= spec.mip_levels || slice >= spec.layers ||
        (aspect != Aspect::all && !split && spec.format != Format::depth24_stencil8))
        throw std::invalid_argument("invalid texture subresource or aspect");
    const auto& mip = layout.mips()[level];
    const auto bw = info.block_width, bh = info.block_height;
    // Metal's blocked-format rule (measured with API validation on a Mac): a
    // region starts on a block, and each extent is whole blocks or ends at the
    // mip's texel edge. Whole blocks may run to the block-rounded (physical)
    // edge: the copy then moves the stored edge block unchanged, which a
    // texture-to-texture copy between mips of different virtual sizes needs.
    const uint32_t physical_width = (mip.width + bw - 1) / bw * bw;
    const uint32_t physical_height = (mip.height + bh - 1) / bh * bh;
    if (x >= mip.width || y >= mip.height || z >= mip.depth || w > physical_width - x ||
        h > physical_height - y || d > mip.depth - z || x % bw || y % bh ||
        (w % bw && w != mip.width - x) || (h % bh && h != mip.height - y))
        throw std::out_of_range("texture transfer outside mip or partial interior block");
    const uint32_t cols = (w + bw - 1) / bw, rows = (h + bh - 1) / bh;
    const uint32_t bytes = aspect == Aspect::stencil ? 1 : split && aspect == Aspect::all ? 8 : info.bytes;
    if (cols > UINT32_MAX / bytes / spec.samples)
        throw std::out_of_range("texture transfer row too wide");
    const auto row = cols * bytes * spec.samples;
    if (!pitch) pitch = row;
    const auto span = span_bytes(row, pitch, rows);
    if (!image) image = d == 1 ? span : span_bytes(pitch, pitch, rows);
    auto plane = [&](const TextureLayout& l) {
        const auto& m = l.mips()[level];
        const auto selected = l.subresource(level, slice + z);
        auto offset = selected.offset;
        if (m.mode == LayoutMode::linear)
            offset += uint64_t(y / bh) * m.row_pitch + uint64_t(x / bw) * format_info(l.spec().format).bytes * spec.samples;
        return Plane{l.spec().format, offset, selected.stride, selected.bytes, m.row_pitch, m.mode != LayoutMode::linear,
                     selected.flag_offset, selected.flag_bytes, selected.flag_stride, selected.flag_pitch,
                     m.width, m.height, selected.offset};
    };
    return {plane(layout), split ? plane(layout.stencil_plane()) : Plane{}, aspect,
            x / bw, y / bh, cols, rows, d, row, pitch, image,
            d == 1 ? span : span_bytes(span, image, d), spec.samples, layout.encoding(),
            spec.linear_import.has_value()};
}

uint64_t Transfer::backing_end() const
{
    auto end = [&](const Plane& p) -> uint64_t {
        const uint64_t first = p.offset + p.stride * (images - 1);
        if (p.tiled)
            return first + p.slice_bytes; // A tile permutation can reach any byte of the slice.
        return first + uint64_t(rows - 1) * p.pitch + uint64_t(columns) * format_info(p.format).bytes * samples;
    };
    return std::max(end(main), stencil.pitch ? end(stencil) : 0);
}

void Transfer::copy(void* backing, void* linear, bool upload) const
{
    if (main.flag_bytes)
        throw std::invalid_argument("CPU transfer requires uncompressed tile metadata");
    if (!backing || !linear)
        throw std::invalid_argument("missing texture transfer storage");
    // Same bank swizzle as PianoA830's RB_NC_MODE_CNTL. FDL consumes a
    // pointer to the selected mip, so use its actual pitch at level zero.
    constexpr fdl_ubwc_config banks{16, 6, FDL_MACROTILE_8_CHANNEL};
    auto transfer = [&](const Plane& p, uint32_t image, uint32_t line, char* data, bool write) {
        auto* gpu = static_cast<char*>(backing) + p.offset + p.stride * image;
        const auto& info = format_info(p.format);
        if (!p.tiled) {
            gpu += uint64_t(line) * p.pitch;
            // Both the texture backing (an imported texture can be Device memory) and data (client bytes) may map.
            if (write) copy_mapped(gpu, data, columns * info.bytes * samples);
            else copy_mapped(data, gpu, columns * info.bytes * samples);
            return;
        }
        fdl_layout l{};
        l.format = detail::mesa_format(PixelFormat(&info - format_table));
        l.cpp = info.bytes * samples;
        l.pitch0 = p.pitch;
        l.nr_samples = samples;
        if (l.cpp > 16) {
            // FDL's vector copy ends at 16 cpp: address each 16-byte part in the equivalent 16 cpp image. A 256-byte tile
            // holds 4x2 pixels of 32 bytes (fd6_layout.c blocksize), two rows of parts for every row of pixels, and 1x4
            // pixels of 64 bytes, their parts side by side. FDL has no 64-byte entry: 1x4 is the only shape that gives the
            // picture an A830 left of a 32-pixel image copied with 2x2 (columns 16 to 31 came from the row padding).
            const unsigned parts = l.cpp / 16;
            l.cpp = 16;
            if (parts == 2)
                l.pitch0 /= 2;
            for (unsigned i = x; i < x + columns; ++i) {
                const auto j = y + line;
                for (unsigned part = 0; part < parts; ++part, data += 16) {
                    const auto n = ((i & 1) | ((j & 1) << 1) | ((i & 2) << 1)) * 2 + part;
                    const auto tx = parts == 4 ? i * 4 + part : (i / 4) * 4 + (n & 1) + ((n >> 1) & 2);
                    const auto ty = parts == 4 ? j : (j / 2) * 4 + ((n >> 1) & 1) + ((n >> 2) & 2);
                    if (write) fdl6_memcpy_linear_to_tiled(tx, ty, 1, 1, gpu, data, &l, 0, 16, &banks);
                    else fdl6_memcpy_tiled_to_linear(tx, ty, 1, 1, data, gpu, &l, 0, 16, &banks);
                }
            }
            return;
        }
        if (write)
            fdl6_memcpy_linear_to_tiled(x, y + line, columns, 1, gpu, data, &l, 0, columns * l.cpp, &banks);
        else
            fdl6_memcpy_tiled_to_linear(x, y + line, columns, 1, data, gpu, &l, 0, columns * l.cpp, &banks);
    };
    const bool split = stencil.pitch != 0;
    const auto lanes = columns * samples;
    const bool whole = split ? aspect != Aspect::all : aspect == Aspect::all;
    const auto& plane = aspect == Aspect::stencil ? stencil : main;
    std::vector<char> scratch(whole ? 0 : lanes * 5), line(whole && !plane.tiled ? 0 : row_bytes);
    for (uint32_t i = 0; i < images; ++i) {
        for (uint32_t j = 0; j < rows; ++j) {
            auto* client = static_cast<char*>(linear) + image_pitch * i + pitch * j;
            if (line.empty()) {
                transfer(plane, i, j, client, upload);
                continue;
            }
            // The tile and depth/stencil conversions make unaligned accesses. Keep them off client memory: line is a
            // std::vector (ordinary) and client is the app's pointer (can be Device memory).
            auto* cpu = line.data();
            if (upload) copy_from_mapped(cpu, client, row_bytes);
            if (whole) {
                transfer(plane, i, j, cpu, upload);
                if (!upload) copy_to_mapped(client, cpu, row_bytes);
                continue;
            }
            char* z = scratch.data();
            char* s = z + 4 * lanes;
            // Preserve the other aspect of packed Z24S8 on partial uploads.
            if (!upload || !split) transfer(main, i, j, z, false);
            if (!upload && split) transfer(stencil, i, j, s, false);
            for (unsigned k = 0; k < lanes; ++k) {
                auto* pixel = cpu + k * (row_bytes / lanes);
                auto* depth = z + k * 4;
                auto* ref = split ? s + k : depth + 3;
                if (aspect != Aspect::stencil) {
                    if (upload) std::memcpy(depth, pixel, split ? 4 : 3);
                    else {
                        std::memset(pixel, 0, split ? 8 : 4);
                        std::memcpy(pixel, depth, split ? 4 : 3);
                    }
                }
                if (aspect != Aspect::depth) {
                    if (upload) *ref = pixel[split ? 4 : 0];
                    else pixel[split ? 4 : 0] = *ref;
                }
            }
            if (upload) {
                transfer(main, i, j, z, true);
                if (split) transfer(stencil, i, j, s, true);
            } else {
                copy_to_mapped(client, cpu, row_bytes);
            }
        }
    }
}
TextureLayout xr_linear_layout(const TextureLayout& source)
{
    auto spec = source.spec();
    spec.format = Format::rgba16_float;
    spec.mode = LayoutMode::linear;
    spec.linear_import.reset();
    auto linear = TextureLayout::create(spec);
    if (source.swizzle() != identity_swizzle || source.min_lod_clamp() != 0)
        linear = linear.subview(spec.format, {.min_lod_clamp = source.min_lod_clamp(), .swizzle = source.swizzle()});
    return linear;
}

void linearize_xr(const TextureLayout& source, const std::byte* raw,
                  const TextureLayout& destination, std::byte* linear)
{
    static const auto curve = [] {
        std::array<_Float16, 1024> table{};
        for (unsigned i = 0; i < table.size(); ++i) {
            const float x = (float(i) - 384) / 510;
            table[i] = std::abs(x) <= .04045f ? x / 12.92f :
                std::copysign(std::pow((std::abs(x) + .055f) / 1.055f, 2.4f), x);
        }
        return table;
    }();
    const auto& spec = source.spec();
    const bool narrow = spec.format == Format::bgr10_xr_srgb;
    for (unsigned i = 0; i < spec.mip_levels; ++i) {
        const auto& m = source.mips()[i];
        const auto& dst = destination.mips()[i];
        for (unsigned layer = 0; layer < spec.layers; ++layer) {
            auto read = Transfer::region(source, i, layer, 0, 0, 0, m.width, m.height, m.depth);
            std::vector<std::byte> data(read.size);
            read.copy(const_cast<std::byte*>(raw), data.data(), false);
            for (unsigned z = 0; z < m.depth; ++z) {
                for (unsigned y = 0; y < m.height; ++y) {
                    auto* row = linear + dst.offset + (layer + z) * destination.layer_stride(i) + y * dst.row_pitch;
                    const auto* in = data.data() + z * read.image_pitch + y * read.pitch;
                    for (unsigned x = 0; x < m.width; ++x) {
                        uint64_t bits = 0;
                        const auto bytes = narrow ? 4 : 8;
                        std::memcpy(&bits, in + x * bytes, bytes);
                        auto code = [&](unsigned c) {
                            return unsigned(bits >> (narrow ? 10 * c : 16 * c + 6)) & 1023;
                        };
                        const float a = narrow ? 1 : std::clamp((float(code(3)) - 384) / 510, 0.f, 1.f);
                        const _Float16 pixel[]{curve[code(2)], curve[code(1)], curve[code(0)], _Float16(a)};
                        std::memcpy(row + x * sizeof(pixel), pixel, sizeof(pixel));
                    }
                }
            }
        }
    }
}
} // namespace piano::a830::tex
