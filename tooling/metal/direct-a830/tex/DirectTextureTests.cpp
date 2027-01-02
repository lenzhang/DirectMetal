// SPDX-License-Identifier: MIT
#include "DirectTextureDescriptors.hpp"
#include "DirectTextureIO.hpp"
#include "SparseTiles.hpp"
#include "../piano_a830_direct.hpp"
#include "../pm4.hpp"

#include "fd6_hw.h"
#include "fdl/freedreno_layout.h"
#include "a8xx_descriptors.xml.h"

#include <algorithm>
#include <array>
#include <bit>
#include <iostream>
#include <tuple>
#include <stdexcept>
#include <string_view>

using namespace piano::a830;
using namespace piano::a830::tex;

namespace {

constexpr uint64_t iova = 0x1234004000;
unsigned checks = 0;

void check(bool condition, std::string_view message)
{
    ++checks;
    if (!condition)
        throw std::runtime_error(std::string(message));
}

template <typename Function>
void rejects(Function&& function)
{
    try {
        function();
    } catch (const std::invalid_argument&) {
        ++checks;
        return;
    }
    throw std::runtime_error("invalid descriptor input was accepted");
}

void check_words(std::span<const uint32_t> actual, std::span<const uint32_t> expected,
                 std::string_view name)
{
    check(actual.size() == expected.size(), name);
    for (size_t i = 0; i < expected.size(); ++i) {
        if (actual[i] != expected[i]) {
            std::cerr << name << " dword " << i << ": actual=0x" << std::hex << actual[i]
                      << " expected=0x" << expected[i] << std::dec << '\n';
        }
        check(actual[i] == expected[i], name);
    }
}

struct FormatPair {
    Format direct;
    pipe_format mesa;
};

constexpr FormatPair formats[] = {
    {Format::r8_unorm, PIPE_FORMAT_R8_UNORM},
    {Format::rg8_unorm, PIPE_FORMAT_R8G8_UNORM},
    {Format::rgba8_unorm, PIPE_FORMAT_R8G8B8A8_UNORM},
    {Format::rgba8_srgb, PIPE_FORMAT_R8G8B8A8_SRGB},
    {Format::bgra8_unorm, PIPE_FORMAT_B8G8R8A8_UNORM},
    {Format::bgra8_srgb, PIPE_FORMAT_B8G8R8A8_SRGB},
    {Format::r16_float, PIPE_FORMAT_R16_FLOAT},
    {Format::rg16_float, PIPE_FORMAT_R16G16_FLOAT},
    {Format::rgba16_float, PIPE_FORMAT_R16G16B16A16_FLOAT},
    {Format::r32_float, PIPE_FORMAT_R32_FLOAT},
    {Format::rg32_float, PIPE_FORMAT_R32G32_FLOAT},
    {Format::rgba32_float, PIPE_FORMAT_R32G32B32A32_FLOAT},
    {Format::r32_uint, PIPE_FORMAT_R32_UINT},
    {Format::r32_sint, PIPE_FORMAT_R32_SINT},
    {Format::depth32_float, PIPE_FORMAT_Z32_FLOAT},
    {Format::bgr10a2_unorm, PIPE_FORMAT_B10G10R10A2_UNORM},
    {Format::r16_uint, PIPE_FORMAT_R16_UINT},
    {Format::rgba8_uint, PIPE_FORMAT_R8G8B8A8_UINT},
};

fdl_view_type mesa_type(TextureType type)
{
    switch (type) {
    case TextureType::d1:
    case TextureType::d1_array: return FDL_VIEW_TYPE_1D;
    case TextureType::d2:
    case TextureType::d2_array: return FDL_VIEW_TYPE_2D;
    case TextureType::d3: return FDL_VIEW_TYPE_3D;
    case TextureType::buffer: return FDL_VIEW_TYPE_BUFFER;
    case TextureType::cube:
    case TextureType::cube_array: return FDL_VIEW_TYPE_CUBE;
    }
    throw std::runtime_error("unhandled texture type in FDL comparison");
}

void against_fdl(TextureSpec spec, pipe_format format, TextureView view = {})
{
    const auto direct = TextureLayout::create(spec);
    const fd_dev_id id{.chip_id = 0x44050001};
    const auto device = fd_dev_info(&id);
    const bool depth = format == PIPE_FORMAT_Z32_FLOAT;
    const bool tiled = depth || (spec.mode != LayoutMode::linear &&
                                 spec.type != TextureType::d1 && spec.type != TextureType::d1_array);
    const bool ubwc = tiled && spec.mode == LayoutMode::ubwc &&
                      (format != PIPE_FORMAT_R8_UNORM || device.props.has_8bpp_ubwc);
    const fdl_image_params params{
        .format = format, .nr_samples = spec.samples, .width0 = spec.width, .height0 = spec.height,
        .depth0 = spec.depth, .mip_levels = spec.mip_levels, .array_size = spec.layers,
        .tile_mode = tiled ? TILE6_3 : TILE6_LINEAR, .ubwc = ubwc,
        .is_3d = spec.type == TextureType::d3, .is_mutable = spec.mutable_format,
        .force_disable_linear_fallback = spec.every_level_tiled,
    };
    fdl_explicit_layout explicit_layout{};
    if (spec.linear_import) {
        explicit_layout.offset = uint32_t(spec.linear_import->offset);
        explicit_layout.pitch = spec.linear_import->row_pitch;
    }
    fdl_layout layout{};
    check(fdl6_layout_image(&layout, &device, &params, spec.linear_import ? &explicit_layout : nullptr),
          "Mesa FDL layout succeeded");
    check(direct.size_bytes() == layout.size, "allocation size");
    check(direct.base_alignment() == layout.base_align, "base alignment");
    check(direct.row_alignment() == (1u << layout.pitchalign), "pitch alignment");
    check(direct.tile_all() == layout.tile_all, "small mip tiling rule");
    check(direct.flag_layer_stride() == layout.ubwc_layer_size, "UBWC layer stride");
    for (uint32_t level = 0; level < spec.mip_levels; ++level) {
        const auto& mip = direct.mips()[level];
        check(mip.offset == fdl_surface_offset(&layout, level, 0), "color offset");
        check(mip.row_pitch == fdl_pitch(&layout, level), "mip pitch");
        check(mip.slice_bytes == layout.slices[level].size0, "color slice size");
        check(direct.layer_stride(level) == fdl_layer_stride(&layout, level), "color layer stride");
        const auto mode = fdl_tile_mode(&layout, level) == TILE6_LINEAR ? LayoutMode::linear :
                          fdl_ubwc_enabled(&layout, level) ? LayoutMode::ubwc : LayoutMode::tiled;
        check(mip.mode == mode, "mip layout mode");
        if (mode == LayoutMode::ubwc) {
            check(mip.flag_offset == fdl_ubwc_offset(&layout, level, 0), "UBWC metadata offset");
            check(mip.flag_pitch == fdl_ubwc_pitch(&layout, level), "UBWC metadata pitch");
            check(mip.flag_slice_bytes == layout.ubwc_slices[level].size0, "UBWC slice size");
            check(mip.flag_offset < direct.mips()[0].offset, "UBWC metadata precedes color");
        }
    }

    const auto mip_layers = spec.type == TextureType::d3 ? direct.mips()[view.base_mip].depth : spec.layers;
    const auto layers = view.layer_count == remaining ? mip_layers - view.base_layer : view.layer_count;
    const auto levels = view.mip_count == remaining ? spec.mip_levels - view.base_mip : view.mip_count;
    fdl_view_args args{
        .iova = iova, .base_miplevel = view.base_mip, .level_count = levels,
        .base_array_layer = view.base_layer, .layer_count = layers,
        .min_lod_clamp = std::clamp(view.min_lod_clamp, float(view.base_mip), float(view.base_mip) + 4095.0f / 256),
        .format = format, .type = mesa_type(view.type.value_or(spec.type)),
    };
    std::ranges::transform(view.swizzle, args.swiz, [](Swizzle swizzle) { return uint8_t(swizzle); });
    if (spec.format == Format::bgra10_xr || spec.format == Format::bgra10_xr_srgb)
        std::swap(args.swiz[0], args.swiz[2]);
    // Ask the FDL oracle for Metal's (0, 0, 0, W) A8 sampling semantics.
    if (spec.format == Format::a8_unorm)
        for (auto& channel : args.swiz)
            if (channel <= PIPE_SWIZZLE_Z) channel = PIPE_SWIZZLE_0;
    fdl6_view view_oracle{};
    const fdl_layout* layout_ptr = &layout;
    fdl6_view_init<A8XX>(&view_oracle, &layout_ptr, &args, true);
    const auto desc = pack_texture(direct, view, {iova, direct.size_bytes()});
    check_words(desc.sampled, view_oracle.descriptor, "sampled texture");
    check_words(desc.storage, view_oracle.storage_descriptor, "storage IBO");
}

void format_vectors()
{
    // fd6_layout.c fdl6_layout_image: 65x17, linear. Round 65 columns
    // to 128, the final 17 rows to 20 and the layer to 4096 bytes.
    struct Vector {
        Format format;
        pipe_format mesa;
        uint32_t code, pitch, bytes;
        bool srgb = false;
        bool blend = true, storage = true;
    };
    constexpr Vector vectors[] = {
        {Format::a8_unorm, PIPE_FORMAT_A8_UNORM, 0x02, 128, 4096},
        {Format::r8_srgb, PIPE_FORMAT_R8_SRGB, 0x03, 128, 4096, true},
        {Format::rg8_srgb, PIPE_FORMAT_R8G8_SRGB, 0x0f, 256, 8192, true},
        {Format::r16_unorm, PIPE_FORMAT_R16_UNORM, 0x15, 256, 8192},
        {Format::rg16_unorm, PIPE_FORMAT_R16G16_UNORM, 0x43, 512, 12288},
        {Format::rgba16_unorm, PIPE_FORMAT_R16G16B16A16_UNORM, 0x60, 1024, 20480},
        {Format::rgb10a2_unorm, PIPE_FORMAT_R10G10B10A2_UNORM, 0x36, 512, 12288},
        {Format::rg11b10_float, PIPE_FORMAT_R11G11B10_FLOAT, 0x42, 512, 12288},
        {Format::rgb9e5_float, PIPE_FORMAT_R9G9B9E5_FLOAT, 0x35, 512, 12288},
    };
    constexpr Vector additional[] = {
        {Format::b5g6r5_unorm, PIPE_FORMAT_B5G6R5_UNORM, 0x10e, 256, 8192, false, true, false},
        {Format::a1bgr5_unorm, PIPE_FORMAT_A1B5G5R5_UNORM, 0x10c, 256, 8192, false, true, false},
        {Format::abgr4_unorm, PIPE_FORMAT_A4B4G4R4_UNORM, 0x308, 256, 8192, false, true, false},
        {Format::bgr5a1_unorm, PIPE_FORMAT_B5G5R5A1_UNORM, 0x10a, 256, 8192, false, true, false},
        {Format::rgb10a2_uint, PIPE_FORMAT_R10G10B10A2_UINT, 0x3a, 512, 12288, false, false, true},
        {Format::r8_snorm, PIPE_FORMAT_R8_SNORM, 0x04, 128, 4096, false, true, true},
        {Format::r8_uint, PIPE_FORMAT_R8_UINT, 0x05, 128, 4096, false, false, true},
        {Format::r8_sint, PIPE_FORMAT_R8_SINT, 0x06, 128, 4096, false, false, true},
        {Format::rg8_snorm, PIPE_FORMAT_R8G8_SNORM, 0x10, 256, 8192, false, true, true},
        {Format::rg8_uint, PIPE_FORMAT_R8G8_UINT, 0x11, 256, 8192, false, false, true},
        {Format::rg8_sint, PIPE_FORMAT_R8G8_SINT, 0x12, 256, 8192, false, false, true},
        {Format::rgba8_snorm, PIPE_FORMAT_R8G8B8A8_SNORM, 0x32, 512, 12288, false, true, true},
        {Format::rgba8_sint, PIPE_FORMAT_R8G8B8A8_SINT, 0x34, 512, 12288, false, false, true},
        {Format::r16_snorm, PIPE_FORMAT_R16_SNORM, 0x16, 256, 8192, false, true, true},
        {Format::r16_sint, PIPE_FORMAT_R16_SINT, 0x19, 256, 8192, false, false, true},
        {Format::rg16_snorm, PIPE_FORMAT_R16G16_SNORM, 0x44, 512, 12288, false, true, true},
        {Format::rg16_uint, PIPE_FORMAT_R16G16_UINT, 0x46, 512, 12288, false, false, true},
        {Format::rg16_sint, PIPE_FORMAT_R16G16_SINT, 0x47, 512, 12288, false, false, true},
        {Format::rgba16_snorm, PIPE_FORMAT_R16G16B16A16_SNORM, 0x61, 1024, 20480, false, true, true},
        {Format::rgba16_uint, PIPE_FORMAT_R16G16B16A16_UINT, 0x63, 1024, 20480, false, false, true},
        {Format::rgba16_sint, PIPE_FORMAT_R16G16B16A16_SINT, 0x64, 1024, 20480, false, false, true},
        {Format::rg32_uint, PIPE_FORMAT_R32G32_UINT, 0x68, 1024, 20480, false, false, true},
        {Format::rg32_sint, PIPE_FORMAT_R32G32_SINT, 0x69, 1024, 20480, false, false, true},
        {Format::rgba32_uint, PIPE_FORMAT_R32G32B32A32_UINT, 0x83, 2048, 40960, false, false, true},
        {Format::rgba32_sint, PIPE_FORMAT_R32G32B32A32_SINT, 0x84, 2048, 40960, false, false, true},
    };
    for (auto v : vectors) {
        const auto& info = format_info(v.format);
        check(info.color() && info.blend() && info.storage(), "normalized and float capabilities");
    }
    const auto test = [](Vector v) {
        const TextureSpec spec{.format = v.format, .width = 65, .height = 17};
        against_fdl(spec, v.mesa);
        const auto layout = TextureLayout::create(spec);
        check(layout.size_bytes() == v.bytes && layout.mips()[0].row_pitch == v.pitch, "linear geometry");
        const auto words = pack_texture(layout, {}, {iova, v.bytes}).sampled;
        check((words[3] & 1023) == v.code && words[4] == uint32_t(v.srgb) * 32 &&
              (words[6] & 0xffffff) == v.pitch * 8, "format, swap, sRGB and pitch");
        const auto& info = format_info(v.format);
        check(info.color() && info.blend() == v.blend && info.storage() == v.storage, "color capabilities");
    };
    for (auto v : vectors) test(v);
    for (auto v : additional) test(v);
}

void block_vectors()
{
    // fd6_layout.c: 47x29 texels. Round up to blocks before aligning
    // the pitch to 64 blocks, last height to four rows and size to 4 KiB.
    struct BlockCase { Format format; pipe_format pipe; uint32_t code, pitch, size, flags; };
    constexpr BlockCase cases[] = {
        {Format::astc_4x4_srgb, PIPE_FORMAT_ASTC_4x4_SRGB, 0xc1, 1024, 8192, 32},
        {Format::astc_4x4_ldr, PIPE_FORMAT_ASTC_4x4, 0xc1, 1024, 8192, 0},
        {Format::astc_4x4_hdr, PIPE_FORMAT_ASTC_4x4_FLOAT, 0xc1, 1024, 8192, 0},
        {Format::astc_5x4_srgb, PIPE_FORMAT_ASTC_5x4_SRGB, 0xc2, 1024, 8192, 32},
        {Format::astc_5x4_ldr, PIPE_FORMAT_ASTC_5x4, 0xc2, 1024, 8192, 0},
        {Format::astc_5x4_hdr, PIPE_FORMAT_ASTC_5x4_FLOAT, 0xc2, 1024, 8192, 0},
        {Format::astc_5x5_srgb, PIPE_FORMAT_ASTC_5x5_SRGB, 0xc3, 1024, 8192, 32},
        {Format::astc_5x5_ldr, PIPE_FORMAT_ASTC_5x5, 0xc3, 1024, 8192, 0},
        {Format::astc_5x5_hdr, PIPE_FORMAT_ASTC_5x5_FLOAT, 0xc3, 1024, 8192, 0},
        {Format::astc_6x5_srgb, PIPE_FORMAT_ASTC_6x5_SRGB, 0xc4, 1024, 8192, 32},
        {Format::astc_6x5_ldr, PIPE_FORMAT_ASTC_6x5, 0xc4, 1024, 8192, 0},
        {Format::astc_6x5_hdr, PIPE_FORMAT_ASTC_6x5_FLOAT, 0xc4, 1024, 8192, 0},
        {Format::astc_6x6_srgb, PIPE_FORMAT_ASTC_6x6_SRGB, 0xc5, 1024, 8192, 32},
        {Format::astc_6x6_ldr, PIPE_FORMAT_ASTC_6x6, 0xc5, 1024, 8192, 0},
        {Format::astc_6x6_hdr, PIPE_FORMAT_ASTC_6x6_FLOAT, 0xc5, 1024, 8192, 0},
        {Format::astc_8x5_srgb, PIPE_FORMAT_ASTC_8x5_SRGB, 0xc6, 1024, 8192, 32},
        {Format::astc_8x5_ldr, PIPE_FORMAT_ASTC_8x5, 0xc6, 1024, 8192, 0},
        {Format::astc_8x5_hdr, PIPE_FORMAT_ASTC_8x5_FLOAT, 0xc6, 1024, 8192, 0},
        {Format::astc_8x6_srgb, PIPE_FORMAT_ASTC_8x6_SRGB, 0xc7, 1024, 8192, 32},
        {Format::astc_8x6_ldr, PIPE_FORMAT_ASTC_8x6, 0xc7, 1024, 8192, 0},
        {Format::astc_8x6_hdr, PIPE_FORMAT_ASTC_8x6_FLOAT, 0xc7, 1024, 8192, 0},
        {Format::astc_8x8_srgb, PIPE_FORMAT_ASTC_8x8_SRGB, 0xc8, 1024, 4096, 32},
        {Format::astc_8x8_ldr, PIPE_FORMAT_ASTC_8x8, 0xc8, 1024, 4096, 0},
        {Format::astc_8x8_hdr, PIPE_FORMAT_ASTC_8x8_FLOAT, 0xc8, 1024, 4096, 0},
        {Format::astc_10x5_srgb, PIPE_FORMAT_ASTC_10x5_SRGB, 0xc9, 1024, 8192, 32},
        {Format::astc_10x5_ldr, PIPE_FORMAT_ASTC_10x5, 0xc9, 1024, 8192, 0},
        {Format::astc_10x5_hdr, PIPE_FORMAT_ASTC_10x5_FLOAT, 0xc9, 1024, 8192, 0},
        {Format::astc_10x6_srgb, PIPE_FORMAT_ASTC_10x6_SRGB, 0xca, 1024, 8192, 32},
        {Format::astc_10x6_ldr, PIPE_FORMAT_ASTC_10x6, 0xca, 1024, 8192, 0},
        {Format::astc_10x6_hdr, PIPE_FORMAT_ASTC_10x6_FLOAT, 0xca, 1024, 8192, 0},
        {Format::astc_10x8_srgb, PIPE_FORMAT_ASTC_10x8_SRGB, 0xcb, 1024, 4096, 32},
        {Format::astc_10x8_ldr, PIPE_FORMAT_ASTC_10x8, 0xcb, 1024, 4096, 0},
        {Format::astc_10x8_hdr, PIPE_FORMAT_ASTC_10x8_FLOAT, 0xcb, 1024, 4096, 0},
        {Format::astc_10x10_srgb, PIPE_FORMAT_ASTC_10x10_SRGB, 0xcc, 1024, 4096, 32},
        {Format::astc_10x10_ldr, PIPE_FORMAT_ASTC_10x10, 0xcc, 1024, 4096, 0},
        {Format::astc_10x10_hdr, PIPE_FORMAT_ASTC_10x10_FLOAT, 0xcc, 1024, 4096, 0},
        {Format::astc_12x10_srgb, PIPE_FORMAT_ASTC_12x10_SRGB, 0xcd, 1024, 4096, 32},
        {Format::astc_12x10_ldr, PIPE_FORMAT_ASTC_12x10, 0xcd, 1024, 4096, 0},
        {Format::astc_12x10_hdr, PIPE_FORMAT_ASTC_12x10_FLOAT, 0xcd, 1024, 4096, 0},
        {Format::astc_12x12_srgb, PIPE_FORMAT_ASTC_12x12_SRGB, 0xce, 1024, 4096, 32},
        {Format::astc_12x12_ldr, PIPE_FORMAT_ASTC_12x12, 0xce, 1024, 4096, 0},
        {Format::astc_12x12_hdr, PIPE_FORMAT_ASTC_12x12_FLOAT, 0xce, 1024, 4096, 0},
        {Format::eac_r11unorm, PIPE_FORMAT_ETC2_R11_UNORM, 0xad, 512, 4096, 0},
        {Format::eac_r11snorm, PIPE_FORMAT_ETC2_R11_SNORM, 0xae, 512, 4096, 0},
        {Format::eac_rg11unorm, PIPE_FORMAT_ETC2_RG11_UNORM, 0xab, 1024, 8192, 0},
        {Format::eac_rg11snorm, PIPE_FORMAT_ETC2_RG11_SNORM, 0xac, 1024, 8192, 0},
        {Format::eac_rgba8, PIPE_FORMAT_ETC2_RGBA8, 0xb1, 1024, 8192, 0},
        {Format::eac_rgba8_srgb, PIPE_FORMAT_ETC2_SRGBA8, 0xb1, 1024, 8192, 32},
        {Format::etc2_rgb8, PIPE_FORMAT_ETC2_RGB8, 0xb0, 512, 4096, 0},
        {Format::etc2_rgb8_srgb, PIPE_FORMAT_ETC2_SRGB8, 0xb0, 512, 4096, 32},
        {Format::etc2_rgb8a1, PIPE_FORMAT_ETC2_RGB8A1, 0xb2, 512, 4096, 0},
        {Format::etc2_rgb8a1_srgb, PIPE_FORMAT_ETC2_SRGB8A1, 0xb2, 512, 4096, 32},
        {Format::bc1_rgba, PIPE_FORMAT_DXT1_RGBA, 0xb3, 512, 4096, 0},
        {Format::bc1_rgba_srgb, PIPE_FORMAT_DXT1_SRGBA, 0xb3, 512, 4096, 32},
        {Format::bc2_rgba, PIPE_FORMAT_DXT3_RGBA, 0xb4, 1024, 8192, 0},
        {Format::bc2_rgba_srgb, PIPE_FORMAT_DXT3_SRGBA, 0xb4, 1024, 8192, 32},
        {Format::bc3_rgba, PIPE_FORMAT_DXT5_RGBA, 0xb5, 1024, 8192, 0},
        {Format::bc3_rgba_srgb, PIPE_FORMAT_DXT5_SRGBA, 0xb5, 1024, 8192, 32},
        {Format::bc7_rgbaunorm, PIPE_FORMAT_BPTC_RGBA_UNORM, 0xc0, 1024, 8192, 0},
        {Format::bc7_rgbaunorm_srgb, PIPE_FORMAT_BPTC_SRGBA, 0xc0, 1024, 8192, 32},
        {Format::bc4_runorm, PIPE_FORMAT_RGTC1_UNORM, 0xb7, 512, 4096, 0},
        {Format::bc4_rsnorm, PIPE_FORMAT_RGTC1_SNORM, 0xb9, 512, 4096, 0},
        {Format::bc5_rgunorm, PIPE_FORMAT_RGTC2_UNORM, 0xbb, 1024, 8192, 0},
        {Format::bc5_rgsnorm, PIPE_FORMAT_RGTC2_SNORM, 0xbd, 1024, 8192, 0},
        {Format::bc6h_rgbfloat, PIPE_FORMAT_BPTC_RGB_FLOAT, 0xbf, 1024, 8192, 0},
        {Format::bc6h_rgbufloat, PIPE_FORMAT_BPTC_RGB_UFLOAT, 0xbe, 1024, 8192, 0},
        {Format::gbgr422, PIPE_FORMAT_G8B8_G8R8_UNORM, 0x8d, 256, 8192, 0},
        {Format::bgrg422, PIPE_FORMAT_B8G8_R8G8_UNORM, 0x8c, 256, 8192, 0},
    };
    for (auto v : cases) {
        const TextureSpec spec{.format = v.format, .width = 47, .height = 29};
        against_fdl(spec, v.pipe);
        const auto layout = TextureLayout::create(spec);
        const auto words = pack_texture(layout, {}, {iova, v.size}).sampled;
        check((words[3] & 0x3ff) == v.code && words[4] == v.flags, "block encoding");
        check(layout.size_bytes() == v.size && layout.mips()[0].row_pitch == v.pitch, "block pitch/size");
        const auto& caps = format_info(v.format);
        check(!caps.storage() && !caps.blend() && !caps.color() && !caps.ubwc(), "sample-only block");
        against_fdl({.format = v.format, .mode = LayoutMode::tiled, .width = 257, .height = 129,
                     .mip_levels = 8}, v.pipe);
    }
}

void a8_glyphs()
{
    for (const auto pitch : {64u, 128u}) {
        const auto layout = TextureLayout::create({.format = Format::a8_unorm, .width = 50, .height = 19,
            .linear_import = LinearImport{pitch, 256}});
        const GpuAllocation memory{iova, 256 + 19 * pitch};
        check(layout.size_bytes() == memory.size_bytes && layout.mips()[0].row_pitch == pitch,
              "A8 preserves the caller's pitch and exact row count");
        check(layout.minimum_backing_bytes() == 256 + 18 * pitch + 50,
              "A8 logical bounds end after the final texel without requiring final-row padding");
        const auto d = pack_texture(layout, {}, memory).sampled;
        check(d[0] == uint32_t(iova + 256) && d[6] == pitch * 8, "A8 linear base and pitch");
        check(d[3] == (A8XX_TEX_MEMOBJ_3_FMT(FMT6_A8_UNORM) |
              A8XX_TEX_MEMOBJ_3_SWIZ_X(A8XX_SWIZ_ZERO) | A8XX_TEX_MEMOBJ_3_SWIZ_Y(A8XX_SWIZ_ZERO) |
              A8XX_TEX_MEMOBJ_3_SWIZ_Z(A8XX_SWIZ_ZERO) | A8XX_TEX_MEMOBJ_3_SWIZ_W(A8XX_SWIZ_W)),
              "A8 samples as (0, 0, 0, alpha)");
        const TextureView view{.swizzle = {Swizzle::alpha, Swizzle::one, Swizzle::red, Swizzle::zero}};
        check(pack_texture(layout, view, memory).sampled[3] == (A8XX_TEX_MEMOBJ_3_FMT(FMT6_A8_UNORM) |
              A8XX_TEX_MEMOBJ_3_SWIZ_X(A8XX_SWIZ_W) | A8XX_TEX_MEMOBJ_3_SWIZ_Y(A8XX_SWIZ_ONE) |
              A8XX_TEX_MEMOBJ_3_SWIZ_Z(A8XX_SWIZ_ZERO) | A8XX_TEX_MEMOBJ_3_SWIZ_W(A8XX_SWIZ_ZERO)),
              "A8 composes the view with the alpha-only mapping");
        rejects([&] { pack_texture(layout, {}, {iova, memory.size_bytes - 1}); });
    }
}

void legacy_descriptors()
{
    // Check every pre-A8 slot against FDL, including all 16 words of each descriptor.
    unsigned index = 0;
    auto compare = [&](Format format, pipe_format mesa) {
        check(unsigned(format) == index++, "existing texture format index");
        against_fdl({.format = format, .width = 50, .height = 20}, mesa);
    };
    for (auto [format, mesa] : std::span(formats).first<18>())
        compare(format, mesa);
    compare(Format::bgr10_xr, PIPE_FORMAT_B10G10R10A2_UNORM);
    compare(Format::bgra10_xr, PIPE_FORMAT_R16G16B16A16_UNORM);
}

void lut_layouts()
{
    // fd6_layout.c, fdl6_layout_image: BGRA8 rows align to 64 texels. Round
    // each Z slice to 4 KiB and freeze its size when pitch stops halving.
    // Each next level starts after depth * slice bytes, with depth minified.
    struct Level { uint32_t edge, offset, row, slice; };
    constexpr Level lut17[] = {
        {17, 0, 256, 8192}, {8, 139264, 256, 4096}, {4, 172032, 256, 4096},
        {2, 188416, 256, 4096}, {1, 196608, 256, 4096},
    };
    constexpr Level lut32[] = {
        {32, 0, 256, 8192}, {16, 262144, 256, 4096}, {8, 327680, 256, 4096},
        {4, 360448, 256, 4096}, {2, 376832, 256, 4096}, {1, 385024, 256, 4096},
    };
    for (auto expected : {std::span<const Level>(lut17), std::span<const Level>(lut32)}) {
        const auto edge = expected.front().edge;
        for (auto mode : {LayoutMode::linear, LayoutMode::tiled}) {
            for (uint32_t levels : {1u, uint32_t(expected.size())}) {
                const TextureSpec spec{.format = Format::bgra8_unorm, .type = TextureType::d3, .mode = mode,
                    .width = edge, .height = edge, .depth = edge, .mip_levels = levels};
                against_fdl(spec, PIPE_FORMAT_B8G8R8A8_UNORM);
                const auto layout = TextureLayout::create(spec);
                for (uint32_t i = 0; i < levels; ++i) {
                    const auto& mip = layout.mips()[i];
                    const auto& e = expected[i];
                    check(mip.width == e.edge && mip.height == e.edge && mip.depth == e.edge, "LUT mip extent");
                    check(mip.offset == e.offset && mip.row_pitch == e.row && mip.slice_bytes == e.slice &&
                          layout.layer_stride(i) == e.slice, "LUT mip offset and pitches");
                    const auto d = pack_texture(layout, {.base_mip = i}, {iova, layout.size_bytes()}).sampled;
                    check(d[1] == (uint32_t(iova >> 32) | A8XX_TEX_MEMOBJ_1_TYPE(A6XX_TEX_3D) |
                                   A8XX_TEX_MEMOBJ_1_DEPTH(e.edge)), "LUT type and depth");
                    check(d[7] == (A8XX_TEX_MEMOBJ_7_ARRAY_SLICE_OFFSET(e.slice) |
                                   A8XX_TEX_MEMOBJ_7_MIN_ARRAY_SLIZE_OFFSET(expected[levels - 1].slice)),
                          "LUT base and minimum slice pitches");
                }
            }
        }
    }
}

void layouts()
{
    a8_glyphs();
    legacy_descriptors();
    lut_layouts();
    // FDL TILE6_3, 65x17: D16 and D24 align to 256-byte multiples
    // and 16 rows. Separate S8 aligns to 128 bytes and 32 rows.
    struct DepthCase { Format format; pipe_format pipe; uint32_t code, pitch, size; };
    for (const auto v : {
            DepthCase{Format::depth16_unorm, PIPE_FORMAT_Z16_UNORM, 0x15, 256, 8192},
            DepthCase{Format::depth24_stencil8, PIPE_FORMAT_Z24_UNORM_S8_UINT, 0xa0, 512, 16384},
            DepthCase{Format::stencil8, PIPE_FORMAT_S8_UINT, 5, 128, 4096},
            DepthCase{Format::x32_stencil8, PIPE_FORMAT_S8_UINT, 5, 128, 4096},
            DepthCase{Format::x24_stencil8, PIPE_FORMAT_X24S8_UINT, 0xea, 512, 16384}}) {
        TextureSpec spec{.format = v.format, .mode = LayoutMode::tiled, .width = 65, .height = 17};
        against_fdl(spec, v.pipe);
        const auto layout = TextureLayout::create(spec);
        const auto desc = pack_texture(layout, {}, {iova, v.size});
        check((desc.sampled[3] & 255) == v.code && layout.mips()[0].row_pitch == v.pitch &&
              layout.size_bytes() == v.size && layout.tile_all(), "depth or stencil pitch and extent");
        check(!format_info(v.format).blend() && !format_info(v.format).storage(), "depth capabilities");
    }
    const auto ds = TextureLayout::create({.format = Format::depth32_stencil8, .type = TextureType::d2_array,
        .width = 65, .height = 17, .layers = 2});
    check(ds.size_bytes() == 40960 && ds.stencil_plane().mips()[0].offset == 32768 &&
          ds.stencil_plane().layer_stride(0) == 4096, "D32 and S8 disjoint complete arrays");
    check((pack_texture(ds, {}, {iova, 40960}).sampled[3] & 255) == 0x4a, "D32S8 depth sample");
    // XR transfer functions are applied in NIR, after UNORM sampling.
    against_fdl({.format = Format::bgr10_xr_srgb, .width = 32, .height = 32}, PIPE_FORMAT_B10G10R10A2_UNORM);
    against_fdl({.format = Format::bgra10_xr_srgb, .width = 32, .height = 32}, PIPE_FORMAT_R16G16B16A16_UNORM);
    for (auto format : {Format::bgr10_xr_srgb, Format::bgra10_xr_srgb}) {
        const auto& f = format_info(format);
        auto l = TextureLayout::create({.format = format, .width = 32, .height = 32});
        check(!f.color() && !f.blend() && !f.storage(), "biased XR sampling only");
        check(l.mips()[0].row_pitch == 64 * f.bytes && l.size_bytes() == 2048 * f.bytes,
              "XR UNORM carrier uses FDL 64 pixel pitch");
    }
    against_fdl({.format = Format::bgr10_xr, .width = 32, .height = 32}, PIPE_FORMAT_B10G10R10A2_UNORM);
    against_fdl({.format = Format::bgra10_xr, .width = 32, .height = 32}, PIPE_FORMAT_R16G16B16A16_UNORM);
    for (const auto format : {Format::bgr10_xr, Format::bgra10_xr}) {
        const auto layout = TextureLayout::create({.format = format, .width = 17, .height = 5,
                                                    .linear_import = LinearImport{192, 64}});
        check(layout.size_bytes() == 64 + 5 * 192, "sampled XR import has no GMEM store padding");
        const auto desc = pack_texture(layout, {}, {iova, layout.size_bytes()}).sampled;
        check(desc[0] == uint32_t(iova + 64) && desc[6] == 192 * 8, "XR plane pitch and offset");
        rejects([&] { pack_texture(layout, {}, {iova, layout.size_bytes() - 1}); });
    }
    for (auto [format, mesa] : formats) {
        for (auto mode : {LayoutMode::linear, LayoutMode::tiled, LayoutMode::ubwc}) {
            try {
                against_fdl({.format = format, .type = TextureType::d2, .mode = mode,
                             .width = 157, .height = 93, .mip_levels = 8}, mesa);
                against_fdl({.format = format, .type = TextureType::d2_array, .mode = mode,
                             .width = 157, .height = 93, .layers = 5, .mip_levels = 8}, mesa);
            } catch (...) {
                std::cerr << "format " << int(format) << ", layout " << int(mode) << '\n';
                throw;
            }
        }
    }
    against_fdl({.format = Format::depth32_float, .width = 9, .height = 7, .mip_levels = 4},
                PIPE_FORMAT_Z32_FLOAT);
    against_fdl({.format = Format::rgba8_unorm, .type = TextureType::d1, .width = 133, .mip_levels = 8},
                PIPE_FORMAT_R8G8B8A8_UNORM);
    against_fdl({.type = TextureType::d1_array, .width = 93, .layers = 4, .mip_levels = 7},
                PIPE_FORMAT_R8G8B8A8_UNORM,
                {.type = TextureType::d1, .base_mip = 1, .base_layer = 3, .layer_count = 1});
    for (const auto [format, mesa] : formats) {
        for (uint32_t samples : {2u, 4u}) {
            against_fdl({.format = format, .type = TextureType::d2_array, .mode = LayoutMode::ubwc,
                         .width = 175, .height = 61, .layers = 3, .samples = samples},
                        mesa, {.base_layer = 1});
        }
        // 8x (W-158): the hardware allows it up to 64 bits per pixel.
        if (format_info(format).bytes <= 8) {
            against_fdl({.format = format, .type = TextureType::d2_array, .mode = LayoutMode::ubwc,
                         .width = 175, .height = 61, .layers = 3, .samples = 8},
                        mesa, {.base_layer = 1});
            against_fdl({.format = format, .type = TextureType::d2, .mode = LayoutMode::tiled,
                         .width = 96, .height = 64, .samples = 8}, mesa);
        }
    }
    for (const auto [format, mesa] : {FormatPair{Format::depth16_unorm, PIPE_FORMAT_Z16_UNORM},
                                      {Format::depth24_stencil8, PIPE_FORMAT_Z24_UNORM_S8_UINT},
                                      {Format::depth32_float, PIPE_FORMAT_Z32_FLOAT}}) {
        against_fdl({.format = format, .type = TextureType::d2, .mode = LayoutMode::tiled,
                     .width = 96, .height = 64, .samples = 8}, mesa);
    }
    const auto msaa8 = TextureLayout::create({.format = Format::rgba8_unorm, .width = 16, .height = 16,
                                              .samples = 8});
    const auto input8 = pack_input_attachment(Format::rgba8_unorm, 16, 16, 1, 8,
                                              {iova + msaa8.mips()[0].offset, 0, msaa8.mips()[0].row_pitch},
                                              true, true, std::nullopt);
    check(((input8[2] >> 30) & 3) == 3 && msaa8.mips()[0].row_pitch == 2048 &&
          msaa8.mips()[0].slice_bytes == 32768,
          "8x texture and input attachment descriptor carry MSAA_EIGHT");
    against_fdl({.format = Format::rg8_unorm, .mode = LayoutMode::ubwc, .width = 200, .height = 97,
                 .mip_levels = 8, .mutable_format = true}, PIPE_FORMAT_R8G8_UNORM);
    against_fdl({.format = Format::bgra8_unorm, .width = 77, .height = 61,
                 .linear_import = LinearImport{384, 4096}}, PIPE_FORMAT_B8G8R8A8_UNORM);
}

// No YCbCr or split-plane format has a texture descriptor: shaders sample the RGB companion (VideoFormats.hpp).
void video_formats()
{
    unsigned count = 0;
    for (const auto& info : format_table) {
        if (info.numeric != Numeric::Video)
            continue;
        ++count;
        const auto layout = TextureLayout::create({.format = info.format, .width = 24, .height = 16,
            .linear_import = LinearImport{.row_pitch = 128, .chroma_offset = 2048, .chroma_pitch = 128}});
        rejects([&] { pack_texture(layout, {}, {iova, 8192}); });
    }
    check(count == 31, "the video formats of the catalogue");
}

void views()
{
    // fd6_layout.c: RGBA8 8x8, linear pitch 256. Array levels
    // share a 4 KiB stride, volumes use independent 4 KiB Z planes.
    struct Shape { TextureType type; unsigned h, depth, layers, hw, sampled, bytes, level1; };
    for (const auto v : {
            Shape{TextureType::d1, 1, 1, 1, 0, 1, 4096, 256},
            Shape{TextureType::d1_array, 1, 1, 3, 0, 3, 12288, 256},
            Shape{TextureType::d2, 8, 1, 1, 1, 1, 4096, 2048},
            Shape{TextureType::d2_array, 8, 1, 2, 1, 2, 8192, 2048},
            Shape{TextureType::cube, 8, 1, 6, 2, 1, 24576, 2048},
            Shape{TextureType::cube_array, 8, 1, 12, 2, 2, 49152, 2048},
            Shape{TextureType::d3, 8, 4, 1, 3, 4, 24576, 16384}}) {
        const TextureSpec spec{.type = v.type, .width = 8, .height = v.h, .depth = v.depth,
                               .layers = v.layers, .mip_levels = 2};
        against_fdl(spec, PIPE_FORMAT_R8G8B8A8_UNORM);
        const auto layout = TextureLayout::create(spec);
        const auto words = pack_texture(layout, {}, {iova, v.bytes});
        check(layout.size_bytes() == v.bytes && layout.mips()[1].offset == v.level1 &&
              layout.layer_stride(1) == 4096, "layer and volume offsets");
        check(((words.sampled[1] >> 17) & 7) == v.hw && (words.sampled[1] >> 20) == v.sampled &&
              (words.storage[1] >> 20) == std::max(v.depth, v.layers), "sample and store extent");
    }
    TextureSpec cube{.format = Format::bgra8_srgb, .type = TextureType::cube_array,
                     .mode = LayoutMode::ubwc, .width = 128, .height = 128,
                     .layers = 18, .mip_levels = 8, .mutable_format = true};
    against_fdl(cube, PIPE_FORMAT_B8G8R8A8_SRGB);
    const ComponentMapping swizzle{Swizzle::blue, Swizzle::red, Swizzle::one, Swizzle::zero};
    against_fdl(cube, PIPE_FORMAT_B8G8R8A8_SRGB,
                {.type = TextureType::cube, .base_mip = 2, .mip_count = 3, .base_layer = 6,
                 .layer_count = 6, .min_lod_clamp = 3.25f, .swizzle = swizzle});
    against_fdl(cube, PIPE_FORMAT_B8G8R8A8_SRGB,
                {.type = TextureType::d2, .base_mip = 5, .mip_count = 1, .base_layer = 17,
                 .layer_count = 1, .swizzle = swizzle});

    // Six layers of a square 2D array viewed as a cube (Metal's view table, W-136): the Mesa view oracle.
    TextureSpec layers{.format = Format::bgra8_srgb, .type = TextureType::d2_array, .mode = LayoutMode::ubwc,
                       .width = 64, .height = 64, .layers = 14, .mip_levels = 4};
    against_fdl(layers, PIPE_FORMAT_B8G8R8A8_SRGB,
                {.type = TextureType::cube, .base_mip = 1, .mip_count = 2, .base_layer = 2, .layer_count = 6});
    against_fdl(layers, PIPE_FORMAT_B8G8R8A8_SRGB,
                {.type = TextureType::cube_array, .base_layer = 1, .layer_count = 12});

    TextureSpec volume{.type = TextureType::d3, .mode = LayoutMode::ubwc, .width = 100,
                       .height = 100, .depth = 8, .mip_levels = 7};
    against_fdl(volume, PIPE_FORMAT_R8G8B8A8_UNORM);
    against_fdl(volume, PIPE_FORMAT_R8G8B8A8_UNORM,
                {.type = TextureType::d2_array, .base_mip = 1, .mip_count = 1,
                 .base_layer = 1, .layer_count = 3});
    volume.mip_levels = 1;
    against_fdl(volume, PIPE_FORMAT_R8G8B8A8_UNORM);

    // Metal's 3D compressed textures (Apple3 ASTC, Mac2 BC): slices of 2D blocks, block rows in every pitch and stride.
    struct Compressed { Format format; pipe_format mesa; };
    for (const auto& [format, mesa] : {Compressed{Format::bc1_rgba, PIPE_FORMAT_DXT1_RGBA}, {Format::bc3_rgba, PIPE_FORMAT_DXT5_RGBA},
                                       {Format::bc7_rgbaunorm_srgb, PIPE_FORMAT_BPTC_SRGBA},
                                       {Format::astc_4x4_ldr, PIPE_FORMAT_ASTC_4x4}, {Format::astc_8x8_ldr, PIPE_FORMAT_ASTC_8x8},
                                       {Format::astc_12x10_srgb, PIPE_FORMAT_ASTC_12x10_SRGB}})
        for (const auto mode : {LayoutMode::linear, LayoutMode::tiled})
            for (const uint32_t edge : {8u, 60u, 256u})
                for (const uint32_t levels : {1u, uint32_t(std::bit_width(edge))}) {
                    const TextureSpec blocks{.format = format, .type = TextureType::d3, .mode = mode, .width = edge,
                                             .height = edge / 2, .depth = 9, .mip_levels = std::min(levels, 9u)};
                    against_fdl(blocks, mesa);
                    against_fdl(blocks, mesa, {.base_mip = blocks.mip_levels - 1});
                }
}

void subviews()
{
    const ComponentMapping swizzle{Swizzle::blue, Swizzle::red, Swizzle::one, Swizzle::zero};
    const TextureView range{.type = TextureType::d2_array, .base_mip = 1, .mip_count = 3,
        .base_layer = 2, .layer_count = 2, .min_lod_clamp = 1.25f, .swizzle = swizzle};
    for (const auto mode : {LayoutMode::linear, LayoutMode::tiled, LayoutMode::ubwc}) {
        const TextureSpec spec{.format = Format::bgra8_unorm, .type = TextureType::d2_array,
            .mode = mode, .width = 128, .height = 64, .layers = 5, .mip_levels = 7};
        const auto parent = TextureLayout::create(spec);
        const GpuAllocation memory{iova, parent.size_bytes()};
        const auto child = parent.subview(Format::bgra8_srgb, range);
        const auto linear = pack_texture(parent, range, memory);
        const auto srgb = pack_texture(child, {}, memory);
        // Turnip's tu_image.cc passes the component mapping to fdl6_view_init.
        against_fdl(spec, PIPE_FORMAT_B8G8R8A8_UNORM, range);
        auto expected = linear.sampled;
        expected[4] |= A8XX_TEX_MEMOBJ_4_SRGB;
        check_words(srgb.sampled, expected, "BGRA sRGB view uses the same address, pitch and swizzle");
        check_words(srgb.storage, expected, "BGRA sRGB view storage descriptor");
        const auto linear_alias = child.subview(Format::bgra8_unorm, {.swizzle = swizzle});
        check_words(pack_texture(linear_alias, {}, memory).sampled, linear.sampled, "BGRA linear alias of sRGB");
        check(child.mips()[1].offset == parent.mips()[2].offset + 2 * parent.layer_stride(2) &&
              child.mips()[1].row_pitch == parent.mips()[2].row_pitch &&
              child.layer_stride(1) == parent.layer_stride(2), "view math preserves parent mip and layer layout");

        check_words(pack_texture(parent.swizzled(swizzle), {}, memory).sampled,
                    pack_texture(parent, {.swizzle = swizzle}, memory).sampled, "a layout of its own channel order");
        check(parent.swizzled(swizzle).swizzled(identity_swizzle).swizzle() == identity_swizzle, "the stored order again");

        const auto nested = child.subview(Format::bgra8_unorm,
            {.type = TextureType::d2, .base_mip = 2, .mip_count = 1, .base_layer = 1, .layer_count = 1});
        const auto flat = pack_texture(parent,
            {.type = TextureType::d2, .base_mip = 3, .mip_count = 1, .base_layer = 3, .layer_count = 1}, memory);
        check_words(pack_texture(nested, {}, memory).sampled, flat.sampled, "nested view uses relative coordinates");
        const ComponentMapping ca_swizzle{Swizzle::blue, Swizzle::zero, Swizzle::red, Swizzle::one};
        const auto nested_array = child.subview(Format::bgra8_unorm,
            {.type = TextureType::d2_array, .base_mip = 1, .mip_count = 2,
             .layer_count = 2, .min_lod_clamp = 1.25f, .swizzle = ca_swizzle});
        const auto absolute_array = pack_texture(parent,
            {.type = TextureType::d2_array, .base_mip = 2, .mip_count = 2, .base_layer = 2,
             .layer_count = 2, .min_lod_clamp = 2.25f, .swizzle = ca_swizzle}, memory);
        check_words(pack_texture(nested_array, {}, memory).sampled, absolute_array.sampled,
                    "nested array preserves color and flag address, pitch, type, LOD and swizzle");
        rejects([&] { parent.subview(Format::r8_unorm, range); });
        rejects([&] { parent.subview(Format::bgra8_srgb, {.type = TextureType::d2}); });
        rejects([&] { child.subview(Format::bgra8_srgb, {.base_mip = 1, .mip_count = 3}); });
    }
    const auto split = TextureLayout::create({.format = Format::depth32_stencil8, .type = TextureType::d2_array,
        .width = 257, .height = 63, .layers = 5, .mip_levels = 7});
    const auto depth_view = split.subview(Format::depth32_stencil8, range);
    const auto stencil = depth_view.stencil_plane().subresource(1, 1);
    const auto parent_stencil = split.stencil_plane().subresource(2, 3);
    check(stencil.offset == parent_stencil.offset && stencil.stride == parent_stencil.stride &&
          stencil.row_pitch == parent_stencil.row_pitch, "split stencil view retains the root mip and layer geometry");

    // A cube view of a square 2D array (Metal's view table, W-136): the view's own descriptor is the parent's
    // descriptor of the same range; a non-square array, five layers or a 2D parent are refused.
    {
        const auto layers = TextureLayout::create({.format = Format::rgba8_unorm, .type = TextureType::d2_array,
                                                   .width = 16, .height = 16, .layers = 14, .mip_levels = 3});
        const GpuAllocation memory{iova, layers.size_bytes()};
        const TextureView range{.type = TextureType::cube, .base_mip = 1, .base_layer = 2, .layer_count = 6};
        const auto cube = layers.subview(Format::rgba8_unorm, range);
        check(cube.spec().type == TextureType::cube && cube.spec().layers == 6 && cube.spec().width == 8,
              "cube view of a 2D array: six faces of the base level");
        check_words(pack_texture(cube, {}, memory).sampled, pack_texture(layers, range, memory).sampled,
                    "cube view of a 2D array addresses the parent's layers");
        const TextureView cubes{.type = TextureType::cube_array, .base_layer = 1, .layer_count = 12};
        check_words(pack_texture(layers.subview(Format::rgba8_unorm, cubes), {}, memory).sampled,
                    pack_texture(layers, cubes, memory).sampled, "cube-array view of a 2D array");
        rejects([&] { layers.subview(Format::rgba8_unorm, {.type = TextureType::cube, .layer_count = 5}); });
        rejects([&] { layers.subview(Format::rgba8_unorm, {.type = TextureType::cube_array, .layer_count = 9}); });
        const auto wide = TextureLayout::create({.format = Format::rgba8_unorm, .type = TextureType::d2_array,
                                                 .width = 16, .height = 8, .layers = 6});
        rejects([&] { wide.subview(Format::rgba8_unorm, {.type = TextureType::cube}); });
        const auto flat = TextureLayout::create({.format = Format::rgba8_unorm, .width = 16, .height = 16});
        rejects([&] { flat.subview(Format::rgba8_unorm, {.type = TextureType::cube, .layer_count = 1}); });
    }

    const auto one = TextureLayout::create({.format = Format::rgba8_unorm, .width = 8, .height = 4});
    const auto array = one.subview(Format::r32_float, {.type = TextureType::d2_array});
    const auto original = pack_texture(one, {}, {iova, one.size_bytes()}).sampled;
    const auto alias = pack_texture(array, {}, {iova, one.size_bytes()}).sampled;
    check(array.spec().layers == 1 && array.spec().type == TextureType::d2_array &&
          alias[0] == original[0] && alias[3] != original[3], "one-layer array can reinterpret equal-size color texels");

    const auto volume = TextureLayout::create({.type = TextureType::d3, .width = 512,
                                                .height = 128, .depth = 8, .mip_levels = 7});
    const auto lut = volume.subview(Format::rgba8_unorm, {.base_mip = 1, .mip_count = 2, .layer_count = 1});
    const GpuAllocation storage{iova, volume.size_bytes()};
    const auto lut_words = pack_texture(lut, {}, storage).sampled;
    const auto flat_lut = pack_texture(volume, {.base_mip = 1, .mip_count = 2}, storage).sampled;
    check(lut.spec().depth == 4 && lut.spec().layers == 1 &&
          ((lut_words[1] >> 17) & 7) == 3 && lut_words[1] >> 20 == 4, "3D view preserves type and depth");
    check_words(lut_words, flat_lut, "3D view preserves root array and minimum slice strides");
    const auto lut_mip = lut.subview(Format::rgba8_unorm, {.base_mip = 1});
    const uint64_t z = 1;
    check(lut_mip.spec().depth == 2 &&
          lut_mip.mips()[0].offset + z * lut_mip.layer_stride(0) ==
          volume.mips()[2].offset + z * volume.layer_stride(2), "nested 3D view addresses a nonzero Z slice");

    // Weather 1DArray -> 1D view (256x1 RGBA16Float) plus multi-slice 1D <-> 1DArray views.
    {
        const auto arr1d = TextureLayout::create({.format = Format::rgba16_float, .type = TextureType::d1_array,
                                                  .width = 256, .height = 1, .layers = 4, .mip_levels = 1});
        const GpuAllocation mem1d{iova, arr1d.size_bytes()};
        const auto single = arr1d.subview(Format::rgba16_float,
            {.type = TextureType::d1, .base_mip = 0, .mip_count = 1, .base_layer = 2, .layer_count = 1});
        check(single.spec().type == TextureType::d1 && single.spec().layers == 1 &&
              !single.spec().linear_import &&
              single.mips()[0].offset == arr1d.mips()[0].offset + 2 * arr1d.layer_stride(0),
              "1D view of 1DArray selects slice offset without attaching linear_import");
        const auto direct_words = pack_texture(arr1d,
            {.type = TextureType::d1, .base_mip = 0, .mip_count = 1, .base_layer = 2, .layer_count = 1}, mem1d);
        check_words(pack_texture(single, {}, mem1d).sampled, direct_words.sampled,
                    "1D subview descriptor matches parent 1D view descriptor");

        const auto sub_arr = arr1d.subview(Format::rgba16_float,
            {.type = TextureType::d1_array, .base_layer = 1, .layer_count = 2});
        const auto nested_1d = sub_arr.subview(Format::rgba16_float,
            {.type = TextureType::d1, .base_layer = 1, .layer_count = 1});
        check_words(pack_texture(nested_1d, {}, mem1d).sampled, direct_words.sampled,
                    "nested 1D view of 1DArray subview addresses absolute slice");

        const auto plain1d = TextureLayout::create({.format = Format::rgba16_float, .type = TextureType::d1,
                                                    .width = 256, .height = 1, .layers = 1, .mip_levels = 1});
        const auto promoted = plain1d.subview(Format::rgba16_float,
            {.type = TextureType::d1_array, .base_layer = 0, .layer_count = 1});
        check(promoted.spec().type == TextureType::d1_array && promoted.spec().layers == 1 &&
              !promoted.spec().linear_import, "1D -> 1DArray view preserves 1D storage");
        check_words(pack_texture(promoted, {}, {iova, plain1d.size_bytes()}).sampled,
                    pack_texture(plain1d, {}, {iova, plain1d.size_bytes()}).sampled,
                    "1D -> 1DArray descriptor parity");

        rejects([&] { arr1d.subview(Format::rgba16_float, {.type = TextureType::d1, .layer_count = 2}); });
        rejects([&] { arr1d.subview(Format::rgba16_float, {.type = TextureType::d2, .layer_count = 1}); });
        rejects([&] { one.subview(Format::rgba8_unorm, {.type = TextureType::d1, .layer_count = 1}); });
    }
    // A cube's faces are its slices. Desk View (Step 74) views one level of a cubemap as a cube;
    // Metal also reads faces as 2D layers and starts a cube view on any face of a cube array.
    for (const auto mode : {LayoutMode::linear, LayoutMode::tiled, LayoutMode::ubwc}) {
        const TextureSpec spec{.format = Format::bgra8_unorm, .type = TextureType::cube_array,
            .mode = mode, .width = 128, .height = 128, .layers = 12, .mip_levels = 5};
        const auto cubes = TextureLayout::create(spec);
        const GpuAllocation memory{iova, cubes.size_bytes()};
        const auto level = cubes.subview(Format::bgra8_unorm,
            {.type = TextureType::cube, .base_mip = 1, .mip_count = 1, .layer_count = 6});
        check(level.spec().type == TextureType::cube && level.spec().layers == 6 &&
              level.spec().width == 64 && level.spec().height == 64 && level.spec().mip_levels == 1 &&
              level.mips()[0].offset == cubes.mips()[1].offset && level.size_bytes() == cubes.size_bytes(),
            "cube view of one level keeps the parent's level 1 faces");
        check_words(pack_texture(level, {}, memory).sampled,
            pack_texture(cubes, {.type = TextureType::cube, .base_mip = 1, .mip_count = 1, .layer_count = 6},
                         memory).sampled,
            "cube subview descriptor matches the parent's cube view descriptor");
        const auto second = cubes.subview(Format::bgra8_unorm,
            {.type = TextureType::cube, .base_mip = 1, .mip_count = 1, .base_layer = 6, .layer_count = 6});
        check(second.mips()[0].offset == cubes.mips()[1].offset + 6 * cubes.layer_stride(1),
              "cube view of the second cube addresses its own faces");
        const auto unaligned = cubes.subview(Format::bgra8_unorm,
            {.type = TextureType::cube, .base_mip = 1, .mip_count = 1, .base_layer = 3, .layer_count = 6});
        check(unaligned.mips()[0].offset == cubes.mips()[1].offset + 3 * cubes.layer_stride(1),
              "a cube view may start on any face of a cube array");
        const auto pair = cubes.subview(Format::bgra8_unorm,
            {.type = TextureType::cube_array, .base_mip = 1, .base_layer = 6, .layer_count = 6});
        check(pair.spec().type == TextureType::cube_array && pair.spec().layers == 6 &&
              pair.mips()[0].offset == cubes.mips()[1].offset + 6 * cubes.layer_stride(1),
              "cube-array view of whole cubes");
        const auto faces = cubes.subview(Format::bgra8_unorm,
            {.type = TextureType::d2_array, .base_mip = 1, .base_layer = 7, .layer_count = 5});
        check(faces.spec().type == TextureType::d2_array && faces.spec().layers == 5 &&
              faces.mips()[0].offset == cubes.mips()[1].offset + 7 * cubes.layer_stride(1),
              "face-array view of a cube array");
        check_words(pack_texture(faces, {}, memory).sampled,
            pack_texture(cubes, {.type = TextureType::d2_array, .base_mip = 1, .base_layer = 7, .layer_count = 5},
                         memory).sampled,
            "face-array subview descriptor matches the parent's 2D array view descriptor");
        const auto face = cubes.subview(Format::bgra8_unorm,
            {.type = TextureType::d2, .base_mip = 1, .base_layer = 11, .layer_count = 1});
        check(face.spec().type == TextureType::d2 && face.spec().layers == 1 &&
              face.mips()[0].offset == cubes.mips()[1].offset + 11 * cubes.layer_stride(1),
              "single-face view of a cube array");
        const auto plain = TextureLayout::create({.format = Format::bgra8_unorm, .type = TextureType::cube,
            .mode = mode, .width = 128, .height = 128, .layers = 6, .mip_levels = 5});
        const auto whole = plain.subview(Format::bgra8_unorm,
            {.type = TextureType::cube_array, .base_mip = 1, .mip_count = 1});
        check(whole.spec().type == TextureType::cube_array && whole.spec().layers == 6,
              "a single cube reads as a one-cube array");
        rejects([&] { plain.subview(Format::bgra8_unorm, {.type = TextureType::cube, .layer_count = 5}); });
        rejects([&] { plain.subview(Format::bgra8_unorm, {.type = TextureType::cube_array, .base_layer = 1, .layer_count = 6}); });
        rejects([&] { cubes.subview(Format::bgra8_unorm, {.type = TextureType::cube, .layer_count = 3}); });
        rejects([&] { cubes.subview(Format::bgra8_unorm, {.type = TextureType::cube_array, .layer_count = 9}); });
        rejects([&] { cubes.subview(Format::bgra8_unorm, {.type = TextureType::d2, .layer_count = 2}); });
        rejects([&] { cubes.subview(Format::bgra8_unorm, {.type = TextureType::d3}); });
        rejects([&] { cubes.subview(Format::bgra8_unorm, {.type = TextureType::d1_array}); });
        rejects([&] { faces.subview(Format::bgra8_unorm, {.type = TextureType::cube}); });
    }
}

void typed_buffer()
{
    // fd6_view.cc fdl6_buffer_view_init: exact base, type 4, one
    // texel per structure, 29-bit element count and no line pitch.
    constexpr uint8_t identity[4]{0, 1, 2, 3};
    struct Triple { Format format; pipe_format pipe; unsigned code, bytes; };
    for (const auto v : {
            Triple{Format::rgb8_unorm, PIPE_FORMAT_R8G8B8_UNORM, 0x21, 3},
            Triple{Format::rgb8_snorm, PIPE_FORMAT_R8G8B8_SNORM, 0x22, 3},
            Triple{Format::rgb8_uint, PIPE_FORMAT_R8G8B8_UINT, 0x23, 3},
            Triple{Format::rgb8_sint, PIPE_FORMAT_R8G8B8_SINT, 0x24, 3},
            Triple{Format::rgb16_unorm, PIPE_FORMAT_R16G16B16_UNORM, 0x58, 6},
            Triple{Format::rgb16_snorm, PIPE_FORMAT_R16G16B16_SNORM, 0x59, 6},
            Triple{Format::rgb16_uint, PIPE_FORMAT_R16G16B16_UINT, 0x5b, 6},
            Triple{Format::rgb16_sint, PIPE_FORMAT_R16G16B16_SINT, 0x5c, 6},
            Triple{Format::rgb16_float, PIPE_FORMAT_R16G16B16_FLOAT, 0x5a, 6},
            Triple{Format::rgb32_uint, PIPE_FORMAT_R32G32B32_UINT, 0x72, 12},
            Triple{Format::rgb32_sint, PIPE_FORMAT_R32G32B32_SINT, 0x73, 12},
            Triple{Format::rgb32_float, PIPE_FORMAT_R32G32B32_FLOAT, 0x74, 12}}) {
        const auto layout = TextureLayout::create({.format = v.format, .type = TextureType::buffer,
            .width = 65537, .linear_import = LinearImport{0, 64}});
        TextureDescriptor oracle;
        fdl6_buffer_view_init<A8XX>(oracle.data(), v.pipe, identity, iova + 64, 65537 * v.bytes, 1,
                                    FDL_SSBO_EMULATION_DISABLED);
        const auto packed = pack_texture(layout, {}, {iova, layout.size_bytes()});
        check_words(packed.sampled, oracle, "RGB buffer view");
        check(layout.size_bytes() == 64 + 65537 * v.bytes && packed.sampled[2] == 65537 &&
              (packed.sampled[3] & 255) == v.code && !packed.sampled[6], "RGB buffer extent");
        check(!format_info(v.format).storage() && !format_info(v.format).color(), "RGB buffer usage");
    }
    constexpr uint8_t swiz[4]{PIPE_SWIZZLE_Z, PIPE_SWIZZLE_0, PIPE_SWIZZLE_X, PIPE_SWIZZLE_1};
    for (const auto [format, mesa] : formats) {
        for (uint32_t count : {1u, (1u << 15) + 9, (1u << 24) + 7}) {
            TextureDescriptor oracle;
            const uint32_t size = util_format_get_blocksize(mesa) * count;
            fdl6_buffer_view_init<A8XX>(oracle.data(), mesa, swiz, iova + 12, size, 8,
                                        FDL_SSBO_EMULATION_DISABLED);
            const auto actual = pack_typed_buffer({
                .format = format, .offset = 12, .element_count = count, .structure_texels = 8,
                .swizzle = {Swizzle::blue, Swizzle::zero, Swizzle::red, Swizzle::one}}, {iova, size + 12});
            check_words(actual, oracle, "typed buffer descriptor");
        }
    }
    // A view of a typed buffer: its bytes as texels of another format of the same size.
    const auto words = TextureLayout::create({.format = Format::r32_uint, .type = TextureType::buffer,
        .width = 100, .linear_import = LinearImport{0, 256}});
    const auto halves = words.subview(Format::rg16_uint, {});
    TextureDescriptor oracle;
    fdl6_buffer_view_init<A8XX>(oracle.data(), PIPE_FORMAT_R16G16_UINT, identity, iova + 256, 400, 1,
                                FDL_SSBO_EMULATION_DISABLED);
    const auto packed = pack_texture(halves, {}, {iova, 656});
    check_words(packed.sampled, oracle, "typed buffer in another format");
    check_words(packed.storage, oracle, "typed buffer in another format, written");
    check(halves.spec().type == TextureType::buffer && halves.spec().width == 100 && halves.size_bytes() == 656,
          "typed buffer view keeps its texels");
    fdl6_buffer_view_init<A8XX>(oracle.data(), PIPE_FORMAT_R32_FLOAT, swiz, iova + 256, 400, 1, FDL_SSBO_EMULATION_DISABLED);
    const auto turned = halves.subview(Format::r32_float,
        {.swizzle = {Swizzle::blue, Swizzle::zero, Swizzle::red, Swizzle::one}});
    check_words(pack_texture(turned, {}, {iova, 656}).sampled, oracle, "swizzled view of a typed buffer view");
    rejects([&] { words.subview(Format::r8_unorm, {}); });
    rejects([&] { words.subview(Format::rgba32_uint, {}); });
    rejects([&] { words.subview(Format::r32_uint, {.type = TextureType::d2}); });
    rejects([&] { words.subview(Format::r32_uint, {.type = TextureType::d1}); });
    rejects([&] { TextureLayout::create({.format = Format::r32_uint, .width = 64, .height = 1,
        .linear_import = LinearImport{256}}).subview(Format::r32_uint, {.type = TextureType::buffer}); });
}

void samplers()
{
    const auto default_sampler = pack_sampler({});
    check(default_sampler == SamplerDescriptor{
              A8XX_TEX_SAMP_0_MIPMAPING_DIS | A8XX_TEX_SAMP_0_WRAP_S(A6XX_TEX_CLAMP_TO_EDGE) |
              A8XX_TEX_SAMP_0_WRAP_T(A6XX_TEX_CLAMP_TO_EDGE) | A8XX_TEX_SAMP_0_WRAP_R(A6XX_TEX_CLAMP_TO_EDGE),
              A8XX_TEX_SAMP_1_MAX_LOD(4095.0f / 256), 0, 0}, "default sampler");

    SamplerSpec state{
        .min_filter = Filter::linear, .mag_filter = Filter::linear, .mip_filter = MipFilter::linear,
        .s = AddressMode::clamp_to_border, .t = AddressMode::mirror_repeat, .r = AddressMode::repeat,
        .max_anisotropy = 16, .depth_compare = Compare::greater_equal,
        .min_lod = 2.5f, .max_lod = 9.125f, .lod_bias = -2.25f,
        .normalized_coordinates = false, .seamless_cube = false, .border_color = BorderColor::opaque_white,
    };
    const auto full = pack_sampler(state);
    check(full == SamplerDescriptor{
        A8XX_TEX_SAMP_0_MIPFILTER_LINEAR_NEAR | A8XX_TEX_SAMP_0_XY_MIN(A6XX_TEX_ANISO) |
        A8XX_TEX_SAMP_0_XY_MAG(A6XX_TEX_ANISO) | A8XX_TEX_SAMP_0_WRAP_S(A6XX_TEX_CLAMP_TO_BORDER) |
        A8XX_TEX_SAMP_0_WRAP_T(A6XX_TEX_MIRROR_REPEAT) | A8XX_TEX_SAMP_0_WRAP_R(A6XX_TEX_REPEAT) |
        A8XX_TEX_SAMP_0_LOD_BIAS(-2.25f) | A8XX_TEX_SAMP_0_ANISO(a6xx_tex_aniso(4)),
        A8XX_TEX_SAMP_1_MIN_LOD(2.5f) | A8XX_TEX_SAMP_1_MAX_LOD(9.125f) |
        A8XX_TEX_SAMP_1_COMPARE_FUNC(FUNC_GEQUAL) | A8XX_TEX_SAMP_1_UNNORM_COORDS |
        A8XX_TEX_SAMP_1_CUBEMAPSEAMLESSFILTOFF,
        A8XX_TEX_SAMP_2_FASTBORDERCOLOREN | A8XX_TEX_SAMP_2_FASTBORDERCOLOR(A6XX_BORDER_COLOR_1_1_1_1),
        0}, "complete Gen8 sampler state");
    state.border_table_index = 0x12345;
    state.mip_filter = MipFilter::nearest;
    state.max_anisotropy = 1;
    const auto indexed = pack_sampler(state);
    check(indexed[2] == A8XX_TEX_SAMP_2_BCOLOR(*state.border_table_index), "border table index");
    check(!(indexed[0] & (A8XX_TEX_SAMP_0_MIPFILTER_LINEAR_NEAR | A8XX_TEX_SAMP_0_MIPMAPING_DIS)),
          "nearest mip filtering");
    // tu_sampler.cc (A8XX): a minimum or maximum reduction sets TEX_SAMP_1 REDUCTION_MODE; the weighted average
    // leaves it 0. Nothing else moves.
    for (const auto [mode, field] : {std::pair{Reduction::minimum, A6XX_REDUCTION_MODE_MIN},
                                     std::pair{Reduction::maximum, A6XX_REDUCTION_MODE_MAX}}) {
        auto reduced = state;
        reduced.reduction = mode;
        const auto words = pack_sampler(reduced);
        check(words[1] == (indexed[1] | A8XX_TEX_SAMP_1_REDUCTION_MODE(field)) && words[0] == indexed[0] &&
                  words[2] == indexed[2] && words[3] == indexed[3],
              "reduction mode in TEX_SAMP_1");
    }
    // Each Metal border colour of a clamp-to-border sampler is the fast border colour Turnip writes.
    for (const auto [color, fast] : {std::pair{BorderColor::transparent_black, A6XX_BORDER_COLOR_0_0_0_0},
                                     std::pair{BorderColor::opaque_black, A6XX_BORDER_COLOR_0_0_0_1},
                                     std::pair{BorderColor::opaque_white, A6XX_BORDER_COLOR_1_1_1_1}}) {
        const auto words = pack_sampler({.s = AddressMode::clamp_to_border, .border_color = color});
        check(words[2] == (A8XX_TEX_SAMP_2_FASTBORDERCOLOREN | A8XX_TEX_SAMP_2_FASTBORDERCOLOR(fast)),
              "fast border colour");
    }

    check(sampler_word({}) == 0, "default translator sampler word");
    const auto word = sampler_word({
        .min_filter = SamplerFilter::linear,
        .mag_filter = SamplerFilter::nearest,
        .address_s = SamplerAddress::repeat,
        .address_t = SamplerAddress::mirror_repeat,
        .border_color = SamplerBorderColor::opaque_white,
        .compare = SamplerCompare::greater_equal,
        .reduction = SamplerReduction::maximum,
        .mip_filter = SamplerMipFilter::nearest,
        .min_lod = 2.5f,
        .max_lod = 9.515625f,
        .address_r = SamplerAddress::clamp_to_border,
        .max_anisotropy = 16,
    });
    check((word & 1) == 0, "normalized coordinates");
    check(((word >> 1) & 1) == 1, "linear min filter");
    check(((word >> 2) & 1) == 0, "nearest mag filter");
    check(((word >> 3) & 3) == 1, "nearest mip filter");
    check(((word >> 5) & 7) == 2, "repeat s");
    check(((word >> 8) & 7) == 3, "mirror repeat t");
    check(((word >> 11) & 7) == 5, "clamp to border r");
    check(((word >> 14) & 3) == 2, "opaque white border");
    check(((word >> 16) & 7) == 6, "greater-equal compare");
    check(((word >> 19) & 3) == 2, "maximum reduction");
    check(((word >> 21) & 1) == 1, "maximum anisotropy");
    check(((word >> 22) & 15) == 2, "min LOD rounds a half down");
    check(15 - ((word >> 26) & 15) == 10, "max LOD rounds past a half up");
    check((word >> 30) == 0, "non-cubic filter and reserved bit");
    // The compute word's reduction and border colour reach the descriptor (W-136 S12/S14).
    const auto from_word = pack_sampler(word, false, nullptr, false);
    check((from_word[1] & A8XX_TEX_SAMP_1_REDUCTION_MODE__MASK) == A8XX_TEX_SAMP_1_REDUCTION_MODE(A6XX_REDUCTION_MODE_MAX),
          "compute word maximum reduction");
    check(from_word[2] == (A8XX_TEX_SAMP_2_FASTBORDERCOLOREN | A8XX_TEX_SAMP_2_FASTBORDERCOLOR(A6XX_BORDER_COLOR_1_1_1_1)),
          "compute word opaque white border");

    const auto cubic_min = sampler_word({
        .min_filter = SamplerFilter::cubic,
        .mag_filter = SamplerFilter::linear,
        .normalized_coordinates = false,
    });
    check((cubic_min & 7) == 5, "pixel coordinates, cubic min and linear mag");
    check((cubic_min >> 30) == 1, "cubic min flag without reserved bit");
    const auto cubic_mag = sampler_word({
        .min_filter = SamplerFilter::linear,
        .mag_filter = SamplerFilter::cubic,
    });
    check((cubic_mag & 7) == 2, "linear min and cubic mag");
    check((cubic_mag >> 30) == 1, "cubic mag flag without reserved bit");
}

// WI-F3: Metal's cubic filter (raw value 2) packs as A6XX_TEX_CUBIC, as Turnip's tu6_tex_filter
// does whatever the anisotropy; a view without the hardware cubic filter samples linearly.
void cubic_samplers()
{
    const auto filters = [](const SamplerDescriptor& state) {
        return std::pair{(state[0] & A8XX_TEX_SAMP_0_XY_MIN__MASK) >> A8XX_TEX_SAMP_0_XY_MIN__SHIFT,
                         (state[0] & A8XX_TEX_SAMP_0_XY_MAG__MASK) >> A8XX_TEX_SAMP_0_XY_MAG__SHIFT};
    };
    const SamplerSpec both{.min_filter = Filter::cubic, .mag_filter = Filter::cubic, .mip_filter = MipFilter::linear};
    check(pack_sampler(both)[0] == (A8XX_TEX_SAMP_0_MIPFILTER_LINEAR_NEAR | A8XX_TEX_SAMP_0_XY_MIN(A6XX_TEX_CUBIC) |
          A8XX_TEX_SAMP_0_XY_MAG(A6XX_TEX_CUBIC) | A8XX_TEX_SAMP_0_WRAP_S(A6XX_TEX_CLAMP_TO_EDGE) |
          A8XX_TEX_SAMP_0_WRAP_T(A6XX_TEX_CLAMP_TO_EDGE) | A8XX_TEX_SAMP_0_WRAP_R(A6XX_TEX_CLAMP_TO_EDGE)),
          "cubic min and mag pack A6XX_TEX_CUBIC");
    auto aniso = both;
    aniso.mag_filter = Filter::linear;
    aniso.max_anisotropy = 8;
    const auto aniso_state = pack_sampler(aniso);
    check(filters(aniso_state) == std::pair{uint32_t(A6XX_TEX_CUBIC), uint32_t(A6XX_TEX_ANISO)} &&
          (aniso_state[0] & A8XX_TEX_SAMP_0_ANISO__MASK) == A8XX_TEX_SAMP_0_ANISO(A6XX_TEX_ANISO_8),
          "cubic stays cubic under anisotropy, linear becomes aniso");
    check(has_cubic(both) && !has_cubic(without_cubic(both)) &&
          filters(pack_sampler(without_cubic(both))) == std::pair{uint32_t(A6XX_TEX_LINEAR), uint32_t(A6XX_TEX_LINEAR)},
          "the fallback of a cubic sampler is linear, never nearest");
    rejects([] { pack_sampler({.min_filter = Filter(3)}); });
    check(without_cubic(pack_sampler(both)[0]) == pack_sampler(without_cubic(both))[0] &&
          without_cubic(aniso_state[0]) == pack_sampler(without_cubic(aniso))[0] &&
          without_cubic(pack_sampler(without_cubic(both))[0]) == pack_sampler(without_cubic(both))[0],
          "the packed fallback equals the packed linear sampler, under anisotropy too");

    // Turnip's FILTER_CUBIC formats (every format that filters linearly, no integer one) on 2D
    // and 2D-array views; 32-bit float channels filter bilinearly, as Metal's bicubic does.
    check(cubic_view(format_info(Format::rgba8_unorm), TextureType::d2) &&
          cubic_view(format_info(Format::rgba8_unorm), TextureType::d2_array) &&
          cubic_view(format_info(Format::rgba16_float), TextureType::d2) &&
          cubic_view(format_info(Format::depth16_unorm), TextureType::d2), "cubic views");
    check(!cubic_view(format_info(Format::rgba8_unorm), TextureType::d3) &&
          !cubic_view(format_info(Format::rgba8_unorm), TextureType::cube) &&
          !cubic_view(format_info(Format::rgba8_unorm), TextureType::d1) &&
          !cubic_view(format_info(Format::r32_float), TextureType::d2) &&
          !cubic_view(format_info(Format::depth32_float), TextureType::d2) &&
          !cubic_view(format_info(Format::r32_uint), TextureType::d2), "views without the cubic filter");
    // A block's bytes are per block, not per texel: ASTC HDR (16 B, 4 channels) filters cubically on
    // the Mac (cap.cubic.astchdr.2d); only unblocked 32-bit float texels filter bilinearly.
    check(cubic_view(format_info(Format::astc_4x4_hdr), TextureType::d2) &&
          cubic_view(format_info(Format::astc_8x6_hdr), TextureType::d2_array) &&
          cubic_view(format_info(Format::astc_4x4_ldr), TextureType::d2) &&
          !cubic_view(format_info(Format::rgba32_float), TextureType::d2) &&
          !cubic_view(format_info(Format::rg32_float), TextureType::d2), "block formats by texel, not by block");

    // Normalized filtering clamps after interpolation. Ordinary normalized formats do this in the
    // A8XX texture unit; ASTC LDR/sRGB needs the software bit because its decoder shares the HDR
    // hardware codes. Exercise the reference formula at an actual Catmull-Rom overshoot.
    const auto catmull_rom = [](float p0, float p1, float p2, float p3, float t) {
        return 0.5f * ((2 * p1) + (-p0 + p2) * t +
                       (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t +
                       (-p0 + 3 * p1 - 3 * p2 + p3) * t * t * t);
    };
    const float overshoot = catmull_rom(0.0f, 1.0f, 1.0f, 0.0f, 0.5f);
    check(overshoot == 1.125f, "Catmull-Rom reference overshoots one");
    const auto filtered = [&](Format format) {
        return software_unorm_clamp(format_info(format)) ? std::clamp(overshoot, 0.0f, 1.0f) : overshoot;
    };
    constexpr Format astc_ldr[] = {
        Format::astc_4x4_ldr, Format::astc_5x4_ldr, Format::astc_5x5_ldr,
        Format::astc_6x5_ldr, Format::astc_6x6_ldr, Format::astc_8x5_ldr,
        Format::astc_8x6_ldr, Format::astc_8x8_ldr, Format::astc_10x5_ldr,
        Format::astc_10x6_ldr, Format::astc_10x8_ldr, Format::astc_10x10_ldr,
        Format::astc_12x10_ldr, Format::astc_12x12_ldr,
        Format::astc_4x4_srgb, Format::astc_5x4_srgb, Format::astc_5x5_srgb,
        Format::astc_6x5_srgb, Format::astc_6x6_srgb, Format::astc_8x5_srgb,
        Format::astc_8x6_srgb, Format::astc_8x8_srgb, Format::astc_10x5_srgb,
        Format::astc_10x6_srgb, Format::astc_10x8_srgb, Format::astc_10x10_srgb,
        Format::astc_12x10_srgb, Format::astc_12x12_srgb,
    };
    for (const auto format : astc_ldr)
        check(filtered(format) == 1.0f, "ASTC LDR/sRGB clamps cubic overshoot");
    constexpr Format astc_hdr[] = {
        Format::astc_4x4_hdr, Format::astc_5x4_hdr, Format::astc_5x5_hdr,
        Format::astc_6x5_hdr, Format::astc_6x6_hdr, Format::astc_8x5_hdr,
        Format::astc_8x6_hdr, Format::astc_8x8_hdr, Format::astc_10x5_hdr,
        Format::astc_10x6_hdr, Format::astc_10x8_hdr, Format::astc_10x10_hdr,
        Format::astc_12x10_hdr, Format::astc_12x12_hdr,
    };
    for (const auto format : astc_hdr)
        check(!software_unorm_clamp(format_info(format)) && filtered(format) == overshoot,
              "ASTC HDR preserves cubic values above one");
    // The texture unit already clamps these normalized classes; a second shader clamp is not needed.
    for (const auto format : {Format::bc1_rgba, Format::bc1_rgba_srgb, Format::bc2_rgba,
                              Format::bc2_rgba_srgb, Format::bc3_rgba, Format::bc3_rgba_srgb,
                              Format::bc4_runorm, Format::bc4_rsnorm, Format::bc5_rgunorm,
                              Format::bc5_rgsnorm, Format::bc7_rgbaunorm, Format::bc7_rgbaunorm_srgb,
                              Format::etc2_rgb8, Format::etc2_rgb8_srgb, Format::etc2_rgb8a1,
                              Format::eac_rgba8, Format::eac_rgba8_srgb, Format::eac_r11unorm,
                              Format::eac_r11snorm, Format::eac_rg11unorm, Format::eac_rg11snorm,
                              Format::r8_snorm, Format::rg8_snorm, Format::r16_snorm,
                              Format::rg16_snorm, Format::rgb10a2_unorm, Format::bgr10a2_unorm,
                              Format::depth16_unorm, Format::depth24_stencil8})
        check(!software_unorm_clamp(format_info(format)), "ordinary normalized classes keep hardware clamping");
    for (const auto format : {Format::bc6h_rgbfloat, Format::bc6h_rgbufloat,
                              Format::rgba16_float, Format::r32_float, Format::depth32_float})
        check(!software_unorm_clamp(format_info(format)), "floating-point classes stay unclamped");

    // The word path (compute and argument-buffer samplers) reads the CUBIC bit.
    const Sampler cubic_min{.min_filter = SamplerFilter::cubic, .mag_filter = SamplerFilter::nearest};
    const auto word = sampler_word(cubic_min);
    check(filters(pack_sampler(word, false, &cubic_min, true)) ==
          std::pair{uint32_t(A6XX_TEX_CUBIC), uint32_t(A6XX_TEX_NEAREST)}, "bound cubic min, nearest mag");
    check(filters(pack_sampler(word, false, &cubic_min, false)) ==
          std::pair{uint32_t(A6XX_TEX_LINEAR), uint32_t(A6XX_TEX_NEAREST)}, "cubic falls back to linear off a cubic view");
    check(filters(pack_sampler(word, true, &cubic_min, true)) ==
          std::pair{uint32_t(A6XX_TEX_NEAREST), uint32_t(A6XX_TEX_NEAREST)}, "an integer view reads unfiltered");
    const Sampler cubic_mag{.min_filter = SamplerFilter::linear, .mag_filter = SamplerFilter::cubic};
    check(filters(pack_sampler(sampler_word(cubic_mag), false, &cubic_mag, true)) ==
          std::pair{uint32_t(A6XX_TEX_LINEAR), uint32_t(A6XX_TEX_CUBIC)}, "linear min, bound cubic mag");
    const Sampler unstated{};
    check(filters(pack_sampler(word, false, &unstated, true)) ==
          std::pair{uint32_t(A6XX_TEX_CUBIC), uint32_t(A6XX_TEX_CUBIC)} &&
          filters(pack_sampler(word, false, nullptr, true)) ==
          std::pair{uint32_t(A6XX_TEX_CUBIC), uint32_t(A6XX_TEX_CUBIC)},
          "a word alone reads each filter without its linear bit as cubic");
    check(filters(pack_sampler(sampler_word({}), false, nullptr, true)) ==
          std::pair{uint32_t(A6XX_TEX_NEAREST), uint32_t(A6XX_TEX_NEAREST)}, "no CUBIC bit, nearest");
}

void bindless(BindPoint point)
{
    std::array<TextureDescriptor, 8> slots{};
    DescriptorTable table(slots);
    const auto layout = TextureLayout::create({.width = 32, .height = 32});
    const auto tex = pack_texture(layout, {}, {iova + 0x10000, layout.size_bytes()});
    const auto samp = pack_sampler({.s = AddressMode::repeat});
    const auto ibo = pack_typed_buffer({.element_count = 4}, {iova + 0x20000, 16});
    table.set(1, tex.sampled);
    table.set(2, samp);
    table.set(5, tex.storage);
    table.set(7, ibo);

    const uint32_t set = point == BindPoint::Compute ? 0 : 7;
    std::vector<uint32_t> words;
    detail::append_bindless_root(words, point, set, {iova, sizeof slots});
    std::span<const uint32_t> stream(words);
    detail::Packet packet;
    check(detail::read_packet(stream, packet) && stream.empty(), "bindless root packet");
    const uint32_t first = point == BindPoint::Compute ? 0xa9e8 : 0xab0a;
    check(packet.register_write && packet.id == first + 2 * set && packet.payload.size() == 2,
          "compute or graphics SP bindless root register");
    const uint64_t root = uint64_t(packet.payload[0]) | (uint64_t(packet.payload[1]) << 32);
    check((root & 3) == 3 && (root & ~uint64_t{3}) == iova, "64-byte descriptor root encoding");
    const auto words_in_heap = std::as_bytes(std::span(slots));
    check_words(slots[1], tex.sampled, "sampled slot");
    check_words(std::span(slots[2]).first<4>(), samp, "sampler slot");
    check(std::ranges::all_of(std::span(slots[2]).subspan<4>(), [](auto word) { return word == 0; }),
          "sampler padding");
    check_words(slots[5], tex.storage, "storage image slot");
    check_words(slots[7], ibo, "typed buffer slot");
    check(words_in_heap.size() == 8 * 64 && slots[0] == TextureDescriptor{} &&
          slots[6] == TextureDescriptor{}, "64-byte slot stride and untouched slots");
}

void small_linear_imports()
{
    constexpr uint64_t offset = 4096;
    for (const auto format : {Format::bgra8_unorm, Format::bgr10a2_unorm, Format::rgba16_float, Format::rgba16_unorm}) {
        const auto cpp = format_info(format).bytes;
        const auto alignment = linear_import_alignment(format);
        for (auto [width, height] : {std::pair{1u, 1u}, {2u, 2u}, {3u, 3u}, {16u, 1u}, {1u, 16u},
                                     {384u, 384u}, {3200u, 72u}}) {
            const uint32_t row = width * cpp;
            for (const auto pitch : {row, (row + 63) & ~63u, (row + alignment - 1) & ~(alignment - 1)}) {
                const char* cause = nullptr;
                const auto layout = TextureLayout::try_create({.format = format, .width = width, .height = height,
                    .linear_import = LinearImport{pitch, offset, 0, 1, false, true}}, cause);
                check(layout && !cause, "small import layout");
                const auto end = offset + uint64_t(height - 1) * pitch + row;
                check(layout->logical_end() == end, "DMA ends exactly after the last texel of the plane");
                const auto bounded = layout->bounded(end);
                rejects([&] { layout->bounded(end - 1); });
                check(bounded.size_bytes() == end, "bounded layout excludes the next plane's bytes");
                const auto repack = height > 1 && pitch % alignment;   // fdl6 explicit pitch alignment
                check(bounded.needs_linear_repack() == repack, "only a tight multi-row image needs pitch staging");
                if (repack) {
                    rejects([&] { pack_texture(bounded, {}, {iova, end}); });
                    check(bounded.mips()[0].row_pitch == pitch, "staging input retains the caller's stride");
                } else {
                    const auto gpuPitch = height == 1 && pitch % alignment ? (row + alignment - 1) & ~(alignment - 1) : pitch;
                    check(bounded.mips()[0].row_pitch == gpuPitch, "single row can use a padded descriptor pitch");
                    check((pack_texture(bounded, {}, {iova, end}).sampled[6] & 0x00ffffff) == gpuPitch * 8,
                          "descriptor encodes the verified pitch");
                }
            }
        }
    }
    // fd6_layout.c: an explicit linear pitch is 64-byte aligned for cpp <= 4 and 16-texel aligned for cpp 8/16
    // (sampled XR10 carriers keep 64 bytes).
    check(linear_import_alignment(Format::bgra8_unorm) == 64 && linear_import_alignment(Format::r8_unorm) == 64 &&
          linear_import_alignment(Format::rg16_unorm) == 64 && linear_import_alignment(Format::rg32_float) == 128 &&
          linear_import_alignment(Format::rgba16_float) == 128 && linear_import_alignment(Format::rgba16_unorm) == 128 &&
          linear_import_alignment(Format::rgba32_float) == 256 && linear_import_alignment(Format::bgra10_xr) == 64,
          "linear import pitch alignment follows fdl6");
    const char* refused = nullptr;
    check(!TextureLayout::try_create({.format = Format::rgba16_float, .width = 5, .height = 7,
              .linear_import = LinearImport{64, offset}}, refused) && refused,
          "an 8-byte format at a 64-byte multi-row pitch is not handed to the GPU without staging");
    const auto staged = TextureLayout::create({.format = Format::rgba16_float, .width = 5, .height = 7,
        .linear_import = LinearImport{64, offset, 0, 0, false, true}});
    check(staged.needs_linear_repack() && staged.mips()[0].row_pitch == 64, "staging keeps the caller's 64-byte rows");
    const char* cause = nullptr;
    check(!TextureLayout::try_create({.width = 3, .height = 3,
              .linear_import = LinearImport{8, offset, 0, 0, false, true}}, cause) && cause,
          "even a repacked row needs its complete texels");
    check(!TextureLayout::try_create({.width = 3, .height = 3, .linear_import = LinearImport{12, offset}}, cause) && cause,
          "callers without a staging path cannot bind a tight multi-row image");

    // Photos '444f' plane 1: 1347x842 RG8Unorm, bpr=2704 (% 64 == 16), offset=1145120 (% 64 == 32), alloc=3421888.
    // Non-64B-aligned offsets require allow_repack=true and must set needs_linear_repack() even when pitch is aligned.
    {
        const char* err = nullptr;
        check(!TextureLayout::try_create({.format = Format::rg8_unorm, .width = 1347, .height = 842,
                  .linear_import = LinearImport{2704, 1145120, '444f', 1, true, false}}, err) && err,
              "unaligned linear import offset without allow_repack must be refused");
        const auto photos = TextureLayout::try_create({.format = Format::rg8_unorm, .width = 1347, .height = 842,
            .linear_import = LinearImport{2704, 1145120, '444f', 1, true, true}}, err);
        check(photos && !err, "Photos 444f plane 1 with allow_repack must succeed");
        check(photos->needs_linear_repack(), "unaligned offset+pitch import must require linear repack");
        check(photos->mips()[0].offset == 1145120 && photos->mips()[0].row_pitch == 2704,
              "Photos 444f plane 1 preserves caller offset and pitch");
        const uint64_t wantEnd = 1145120ull + 841ull * 2704ull + 1347ull * 2ull;
        check(photos->logical_end() == wantEnd && wantEnd <= 3421888ull,
              "Photos 444f plane 1 logical_end matches exact last texel");
        rejects([&] { pack_texture(*photos, {}, {iova, 3421888ull}); });

        // Aligned pitch (2752 % 64 == 0) + unaligned offset (32) + single row must STILL need repack.
        const auto offsetOnly = TextureLayout::try_create({.format = Format::rg8_unorm, .width = 16, .height = 1,
            .linear_import = LinearImport{64, 32, 0, 1, true, true}}, err);
        check(offsetOnly && !err && offsetOnly->needs_linear_repack() && offsetOnly->mips()[0].offset == 32,
              "aligned pitch with unaligned offset must still require linear repack");
        rejects([&] { pack_texture(*offsetOnly, {}, {iova, 4096ull}); });
    }
}

void transfers()
{
    small_linear_imports();
    for (unsigned code : {'x420', 'P010', 'P012'}) {
        const auto chroma = plane_encoding(code, 1);
        check(chroma.width(17) == 9 && chroma.height(9) == 5, "odd 4:2:0 chroma extent");
        const auto root = TextureLayout::create({.format = Format::r16_unorm, .width = 17, .height = 9,
            .linear_import = LinearImport{64, 128, code, 0}});
        auto transfer = Transfer::region(root, 0, 0, 0, 0, 0, 17, 9, 1, 80, 1024);
        check(transfer.encoding.code == code && transfer.encoding.valid_bits == (code == 'P012' ? 12 : 10) &&
              transfer.encoding.lsb == (code == 'P012' ? 4 : 6), "R16 producer precision");
        check(transfer.pitch == 80 && transfer.image_pitch == 1024 && transfer.size == 674 &&
              transfer.main.pitch == 64 && transfer.main.offset == 128, "independent row and image strides");
    }
    {
        // Width-halved 4-channel RGBA8Uint storage view on a 1920x804 '420v' chroma plane (402 rows, % 4 == 2)
        // must respect exact_rows and not claim GMEM row padding past the 402-row plane allocation.
        const char* err = nullptr;
        constexpr uint64_t uvOffset = 1920ull * 804;
        const auto uv = TextureLayout::try_create({.format = Format::rgba8_uint, .width = 480, .height = 402,
            .linear_import = LinearImport{1920, uvOffset, '420v', 1, false, true}}, err);
        check(uv && !err && uv->logical_end() == uvOffset + 402ull * 1920 &&
              uv->size_bytes() == uvOffset + 402ull * 1920,
              "4-channel width-scaled view on '420v' chroma plane preserves exact row count");
    }
    const auto volumeRoot = TextureLayout::create({.type = TextureType::d3, .width = 64, .height = 32,
                                                    .depth = 16, .mip_levels = 5});
    const unsigned parent = 1, child = 1;
    const auto sub = volumeRoot.subresource(parent + child, 2);
    const auto& mip = volumeRoot.mips()[2];
    auto z = Transfer::region(volumeRoot, parent + child, 0, 0, 0, 2, 16, 8, 1);
    check(mip.depth == 4 && sub.offset == mip.offset + 2 * mip.slice_bytes &&
          z.main.offset == sub.offset && z.main.stride == mip.slice_bytes, "absolute volume mip and slice");
    const auto flags = TextureLayout::create({.type = TextureType::d2_array, .mode = LayoutMode::ubwc,
        .width = 512, .height = 256, .layers = 3, .mip_levels = 4});
    const auto selected = flags.subresource(parent + child, 1);
    check(selected.flag_bytes && selected.flag_offset == flags.mips()[2].flag_offset + flags.flag_layer_stride() &&
          selected.offset == flags.mips()[2].offset + flags.layer_stride(2) &&
          selected.flag_offset + selected.flag_bytes <= selected.offset, "independent data and flag runs");
    for (uint32_t samples : {4u, 8u}) {
        for (auto f : {Format::r8_unorm, Format::rgba8_unorm, Format::rgba16_float,
                       Format::rgba32_float, Format::depth32_stencil8}) {
            if (samples == 8 && format_info(f).bytes > 8)
                continue;
            auto layout = TextureLayout::create({.format = f, .type = TextureType::d2_array,
                .mode = LayoutMode::tiled, .width = 64, .height = 32, .layers = 2, .samples = samples});
            const auto src = Transfer::region(layout, 0, 1, 3, 4, 0, 39, 19, 1);
            const auto dst = Transfer::region(layout, 0, 0, 8, 1, 0, 39, 19, 1);
            const auto stride = f == Format::depth32_stencil8 ? 8 : format_info(f).bytes;
            check(src.row_bytes == 39 * samples * stride, "all samples in a copy row");
            std::vector<uint8_t> image(layout.size_bytes()), data(src.size), work(src.size), out(src.size);
            for (size_t i = 0; i < data.size(); ++i)
                if (f != Format::depth32_stencil8 || i % stride < 5) data[i] = uint8_t(i * 79 + 1);
            src.copy(image.data(), data.data(), true);
            src.copy(image.data(), work.data(), false);
            dst.copy(image.data(), work.data(), true);
            dst.copy(image.data(), out.data(), false);
            check(data == out, "MSAA copy retains each lane at the new origin and slice");
        }
    }
    // A 4x RGBA32F pixel is four 16-byte texels side by side in memory, whatever the bank permutation: a 32-pixel image fills
    // the same bytes as columns 0 to 127 of a single-sample one of the same pitch (tablet row cap.family.msaa-blit).
    {
        const auto pixels = TextureLayout::create({.format = Format::rgba32_float, .mode = LayoutMode::tiled, .width = 32,
                                                   .height = 32, .samples = 4});
        const auto parts = TextureLayout::create({.format = Format::rgba32_float, .mode = LayoutMode::tiled, .width = 256, .height = 32});
        check(pixels.mips()[0].row_pitch == 4096 && parts.mips()[0].row_pitch == 4096 && pixels.size_bytes() == parts.size_bytes(),
              "64-byte pixels are padded to 64 columns");
        std::vector<uint32_t> memory(pixels.size_bytes() / 4), a(32 * 32 * 16), b(a.size());
        for (size_t i = 0; i < memory.size(); ++i) memory[i] = uint32_t(i);
        Transfer::region(pixels, 0, 0, 0, 0, 0, 32, 32, 1).copy(memory.data(), a.data(), false);
        Transfer::region(parts, 0, 0, 0, 0, 0, 128, 32, 1).copy(memory.data(), b.data(), false);
        check(a == b, "64-byte pixels lie in tiles of 1x4");
    }
    for (const auto [fmt, width, height, pitch, length] : {
            std::tuple{Format::bgra8_unorm, 17u, 1u, 128u, 68u},
            {Format::bgra8_unorm, 16u, 5u, 64u, 320u}, {Format::r8_unorm, 17u, 5u, 64u, 273u}}) {
        const auto l = TextureLayout::create({.format = fmt, .width = width, .height = height,
                                               .linear_import = LinearImport{pitch, 64}});
        check(l.logical_end() == 64 + length, "last texel, without trailing pitch padding");
        rejects([&] { l.bounded(64 + length - 1); });
        const auto short_view = l.bounded(64 + length);
        check(pack_texture(short_view, {}, {iova, 64 + length}).sampled[6] == 8 * pitch,
              "short import preserves actual pitch");
        auto copy = Transfer::region(short_view, 0, 0, 0, 0, 0, width, height, 1);
        std::vector<uint8_t> pixels(copy.size, 7), image(64 + length + 1, 0xac);
        copy.copy(image.data(), pixels.data(), true);
        check(image[63] == 0xac && image[63 + length] == 7 && image.back() == 0xac, "exact copy guards");
    }
    // Same physical layout as the two-plane IOSurface scenario. Padding
    // and the gap between planes are owned by the producer.
    for (bool p010 : {false, true}) {
        std::vector<uint8_t> storage(16384, 0xa5);
        auto expected = storage;
        for (unsigned i = 0; i < 2; ++i) {
            const uint32_t w = 64 >> i, h = 34 >> i;
            const uint32_t bpp = (p010 ? 2 : 1) << i;
            const auto fmt = p010 ? (i ? Format::rg16_unorm : Format::r16_unorm) :
                                    (i ? Format::rg8_unorm : Format::r8_unorm);
            const auto layout = TextureLayout::create({.format = fmt, .width = w, .height = h,
                                                        .linear_import = LinearImport{128, 8192 * i}});
            const auto plane = Transfer::region(layout, 0, 0, 0, 0, 0, w, h, 1);
            check(plane.main.offset == i * 8192 && plane.main.pitch == 128 &&
                  plane.size == w * h * bpp, "420v / P010 plane footprint");
            std::vector<uint8_t> src(plane.size, 0x30 + i);
            plane.copy(storage.data(), src.data(), true);
            for (unsigned y = 0; y < h; ++y)
                std::fill_n(expected.data() + i * 8192 + y * 128, w * bpp, 0x30 + i);
            check(storage == expected, "video planes do not alias");
        }
    }

    // Exercise final partial blocks at odd-sized mip edges, not just the
    // aligned base level. Tiled depth cases use the board's bank layout.
    for (const auto& f : format_table) {
        if (f.buffer_only()) continue;
        const auto layout = TextureLayout::create({.format = f.format, .type = TextureType::d2_array,
            .width = 79, .height = 41, .layers = 2, .mip_levels = 4});
        std::vector<uint8_t> storage(layout.size_bytes(), 0xa5);
        for (uint32_t level = 0; level < 4; ++level) {
            const auto& m = layout.mips()[level];
            const unsigned x = m.width > f.block_width ? f.block_width : 0;
            const unsigned y = m.height > f.block_height ? f.block_height : 0;
            auto r = Transfer::region(layout, level, 1, x, y, 0, m.width - x, m.height - y, 1);
            std::vector<uint8_t> data(r.size), actual(r.size);
            for (unsigned i = 0; i < r.size; ++i)
                data[i] = f.format == Format::depth32_stencil8 && i % 8 >= 5 ? 0 : uint8_t(i * 7 + level);
            r.copy(storage.data(), data.data(), true);
            r.copy(storage.data(), actual.data(), false);
            check(actual == data, "second-layer mip edge roundtrip");
        }
        check(storage[0] == 0xa5, "first layer unchanged");
    }
    auto volume = TextureLayout::create({.type = TextureType::d3, .width = 8, .height = 4, .depth = 4});
    for (unsigned failure = 0; failure < 4; ++failure) {
        try {
            Transfer::region(volume, 0, 0, 0, 0, failure == 0 ? 2 : 0, 8, 4, 3,
                             failure == 1 ? 31 : 32, failure == 2 ? 127 : UINT64_MAX);
        } catch (const std::out_of_range&) {
            ++checks;
            continue;
        }
        throw std::runtime_error("bad transfer depth or pitch accepted");
    }
}

template <typename Function>
void refuses_region(Function&& function, std::string_view what)
{
    try {
        function();
    } catch (const std::out_of_range&) {
        ++checks;
        return;
    }
    throw std::runtime_error("blocked region accepted: " + std::string(what));
}

// Blocked formats at mips whose texel size is not a block multiple (Metal's
// rule as measured with API validation on a Mac, 12-23): a region starts on a
// block and each extent is whole blocks or ends at the texel edge; whole blocks
// may reach the block-rounded edge (texture-to-buffer and texture-to-texture).
void block_edges()
{
    const Format formats[] = {Format::bc1_rgba, Format::bc7_rgbaunorm, Format::etc2_rgb8, Format::eac_r11unorm,
                              Format::eac_rg11unorm, Format::astc_4x4_ldr, Format::astc_5x4_ldr,
                              Format::astc_12x12_ldr};
    struct Shape { uint32_t width, height, mips; LayoutMode mode; };
    // 12x20 reaches 3x5, 1x2 and 1x1; 200x120 has tiled levels and odd 25x15, 3x1 mips; 2x2 is a lone partial block.
    const Shape shapes[] = {{12, 20, 5, LayoutMode::linear}, {200, 120, 8, LayoutMode::tiled}, {2, 2, 2, LayoutMode::linear},
                            {3, 5, 1, LayoutMode::linear}};
    for (const auto format : formats) {
        const auto& f = format_info(format);
        const auto bw = f.block_width, bh = f.block_height;
        for (const auto& shape : shapes) {
            const auto layout = TextureLayout::create({.format = format, .type = TextureType::d2_array,
                .mode = shape.mode, .width = shape.width, .height = shape.height, .layers = 2,
                .mip_levels = shape.mips});
            std::vector<uint8_t> storage(layout.size_bytes(), 0xa5);
            for (uint32_t level = 0; level < shape.mips; ++level) {
                const auto& m = layout.mips()[level];
                const uint32_t pw = (m.width + bw - 1) / bw * bw, ph = (m.height + bh - 1) / bh * bh;
                const auto virtual_region = Transfer::region(layout, level, 1, 0, 0, 0, m.width, m.height, 1);
                const auto physical_region = Transfer::region(layout, level, 1, 0, 0, 0, pw, ph, 1);
                check(virtual_region.columns == pw / bw && virtual_region.rows == ph / bh &&
                      physical_region.columns == virtual_region.columns && physical_region.rows == virtual_region.rows &&
                      physical_region.size == virtual_region.size, "virtual and physical edge regions move the same blocks");
                check(physical_region.backing_end() <= layout.size_bytes(), "edge blocks stay inside the allocation");
                std::vector<uint8_t> data(physical_region.size), back(physical_region.size, 0);
                for (size_t i = 0; i < data.size(); ++i)
                    data[i] = uint8_t(i * 13 + level * 7 + 1);
                physical_region.copy(storage.data(), data.data(), true);
                virtual_region.copy(storage.data(), back.data(), false);
                check(back == data, "edge blocks round-trip through the virtual region");
                if (m.width > bw) {
                    // A region from the second block column to either edge.
                    const auto tail = Transfer::region(layout, level, 1, bw, 0, 0, m.width - bw, m.height, 1);
                    const auto tail_physical = Transfer::region(layout, level, 1, bw, 0, 0, pw - bw, ph, 1);
                    check(tail.columns == pw / bw - 1 && tail_physical.size == tail.size, "edge region from a block origin");
                    refuses_region([&] { Transfer::region(layout, level, 1, 0, 0, 0, 1, bh, 1); }, "interior partial width");
                    refuses_region([&] { Transfer::region(layout, level, 1, 1, 0, 0, bw, bh, 1); }, "unaligned origin");
                }
                if (m.height > bh)
                    refuses_region([&] { Transfer::region(layout, level, 1, 0, 0, 0, bw, 1, 1); }, "interior partial height");
                if (m.width % bw && pw - m.width >= 2)
                    refuses_region([&] { Transfer::region(layout, level, 1, 0, 0, 0, m.width + 1, ph, 1); },
                                   "an extent between the texel and block edges");
                refuses_region([&] { Transfer::region(layout, level, 1, 0, 0, 0, pw + bw, ph, 1); }, "past the block edge");
                refuses_region([&] { Transfer::region(layout, level, 1, 0, ph, 0, pw, bh, 1); }, "origin past the mip");
                // bytesPerRow / bytesPerImage: a padded client pitch is honoured.
                const auto padded = Transfer::region(layout, level, 1, 0, 0, 0, pw, ph, 1,
                                                     uint64_t(physical_region.row_bytes) + 32);
                check(padded.pitch == physical_region.row_bytes + 32 &&
                      padded.size == (physical_region.rows - 1) * padded.pitch + padded.row_bytes, "client pitch honoured");
            }
            check(storage[0] == 0xa5, "first layer unchanged by second-layer edge copies");
        }
    }
    // A blocked volume: whole-block regions to the physical edge in every slice.
    for (const auto format : {Format::bc1_rgba, Format::astc_4x4_ldr}) {
        const auto volume = TextureLayout::create({.format = format, .type = TextureType::d3, .width = 10, .height = 6,
                                                   .depth = 3, .mip_levels = 3});
        std::vector<uint8_t> storage(volume.size_bytes(), 0x5a);
        for (uint32_t level = 0; level < 3; ++level) {
            const auto& m = volume.mips()[level];
            const auto r = Transfer::region(volume, level, 0, 0, 0, 0, (m.width + 3) / 4 * 4, (m.height + 3) / 4 * 4, m.depth);
            check(r.images == m.depth && r.backing_end() <= volume.size_bytes(), "volume edge blocks in bounds");
            std::vector<uint8_t> data(r.size), back(r.size);
            for (size_t i = 0; i < data.size(); ++i) data[i] = uint8_t(i * 5 + level);
            r.copy(storage.data(), data.data(), true);
            r.copy(storage.data(), back.data(), false);
            check(back == data, "volume edge blocks round-trip");
        }
    }
}

// Which pages a tile is, against the bytes that Mesa's own copy writes for the tile's texels.
void sparse_tiles()
{
    using Tiles = SparseTiles<int>;
    constexpr FormatPair colors[] = {
        {Format::r8_unorm, PIPE_FORMAT_R8_UNORM}, {Format::rg8_unorm, PIPE_FORMAT_R8G8_UNORM},
        {Format::r16_float, PIPE_FORMAT_R16_FLOAT}, {Format::bgra8_unorm, PIPE_FORMAT_B8G8R8A8_UNORM},
        {Format::rgba16_float, PIPE_FORMAT_R16G16B16A16_FLOAT}, {Format::rgba32_float, PIPE_FORMAT_R32G32B32A32_FLOAT},
    };
    for (const auto [direct, mesa] : colors)
        for (const auto [type, depth, layers] : {std::tuple{TextureType::d2, 1u, 1u}, {TextureType::d2_array, 1u, 3u}, {TextureType::d3, 5u, 1u}})
            for (const auto [width, height, levels] : {std::tuple{300u, 200u, 9u}, {64u, 64u, 7u}, {1024u, 512u, 11u}, {2048u, 1024u, 4u}, {16u, 16u, 5u}})
                if (depth == 1 || width == 64) // The planes of a volume's small levels may be larger than its descriptor can say.
                    against_fdl({.format = direct, .type = type, .mode = LayoutMode::tiled, .width = width, .height = height,
                                 .depth = depth, .layers = layers, .mip_levels = levels, .every_level_tiled = true}, mesa);

    constexpr fdl_ubwc_config banks{16, 6, FDL_MACROTILE_8_CHANNEL};
    for (const auto [direct, mesa] : colors) {
        const auto& info = format_info(direct);
        for (const uint32_t tile_bytes : {16384u, 65536u, 262144u}) {
            const auto shape = *sparse_tile_shape(info, TextureType::d2, 1, tile_bytes);
            check(shape.width * shape.height * info.bytes == tile_bytes, "texels of a tile");
            // Pitches with neither, one and both of the bank swizzles, and an edge within a tile.
            for (const auto [width, height] : {std::pair{4096u, 1024u}, {2048u, 700u}, {8192 / info.bytes, 512u}, {1300u, 900u}}) {
                const auto layout = TextureLayout::create({.format = direct, .mode = LayoutMode::tiled, .width = width, .height = height,
                                                           .mip_levels = uint32_t(std::bit_width(std::max(width, height))),
                                                           .every_level_tiled = true});
                Tiles tiles(layout, tile_bytes);
                std::vector<bool> used(layout.size_bytes() / sparse_page);
                for (uint32_t level = 0; level < tiles.tail_level; ++level) {
                    const auto& mip = layout.mips()[level];
                    const uint32_t across = (mip.width + shape.width - 1) / shape.width, down = (mip.height + shape.height - 1) / shape.height;
                    const auto all = tiles.within({0, 0, 0, across, down, 1}, level, 0);
                    check(all && all->size() == across * down && !tiles.within({0, 0, 0, across + 1, down, 1}, level, 0) &&
                          !tiles.within({1, 0, 0, across, down, 1}, level, 0) && !tiles.within({0, 0, 0, 1, 1, 1}, level, 1), "tiles of a level");
                    fdl_layout l{};
                    l.format = mesa;
                    l.cpp = info.bytes;
                    l.pitch0 = mip.row_pitch;
                    l.nr_samples = 1;
                    uint32_t page_width, page_height;
                    fdl6_get_ubwc_macrotile_size(&l, &page_width, &page_height);
                    const auto grid = PageGrid::of(layout, level);
                    check(grid.block_width == page_width && grid.block_height == page_height &&
                          grid.pitch == mip.row_pitch / (page_width * info.bytes) && uint64_t(grid.pitch) * grid.rows * sparse_page == mip.slice_bytes &&
                          grid.bank_mask == fdl6_get_bank_mask(&l, 0, &banks) && fdl6_get_bank_shift(&banks) == 12 + 3, "Mesa's pages");
                    // Every texel holds the number of its tile, but Mesa's copy does not know the sectors of RG8.
                    const auto number = [&](uint32_t x, uint32_t y) { return char(1 + (y * across + x) % 251); };
                    std::vector<char> memory(mip.slice_bytes), row(size_t(mip.width) * info.bytes);
                    for (uint32_t ty = 0; !info.rg8() && ty < down; ++ty) {
                        for (size_t x = 0; x < row.size(); ++x)
                            row[x] = number(uint32_t(x / (shape.width * info.bytes)), ty);
                        for (uint32_t y = ty * shape.height; y < std::min((ty + 1) * shape.height, mip.height); ++y)
                            fdl6_memcpy_linear_to_tiled(0, y, mip.width, 1, memory.data(), row.data(), &l, 0, uint32_t(row.size()), &banks);
                    }
                    const auto start = uint32_t(mip.offset / sparse_page);
                    for (const auto& tile : *all) {
                        std::vector<PagePair> pages;
                        tiles.add_pages(tile, 64, pages);
                        ptrdiff_t own = 0, padding = 0;
                        for (const auto [page, from] : pages) {
                            check(from >= 64 && from < 64 + tile_bytes / sparse_page, "a tile's own memory");
                            check(page >= start && page - start < memory.size() / sparse_page && !used[page], "a page of one tile");
                            used[page] = true;
                            const auto bytes = std::span(memory).subspan(size_t(page - start) * sparse_page, sparse_page);
                            own += std::ranges::count(bytes, number(tile.x, tile.y));
                            padding += std::ranges::count(bytes, char(0));
                        }
                        const auto texels = ptrdiff_t(std::min(shape.width, mip.width - tile.x * shape.width) * info.bytes) *
                                            std::min(shape.height, mip.height - tile.y * shape.height);
                        check(info.rg8() || (own == texels && own + padding == ptrdiff_t(pages.size() * sparse_page)), "a tile's texels lie in its pages");
                    }
                    for (size_t page = 0; page < memory.size() / sparse_page; ++page) // Of the rows' padding, 64 texels wide.
                        check(used[start + page] || std::ranges::count(std::span(memory).subspan(page * sparse_page, sparse_page), char(0)) == sparse_page,
                              "every texel is in a tile");
                }
                if (tiles.tail_tiles) {
                    const auto tail = tiles.within({0, 0, 0, tiles.tail_tiles, 1, 1}, tiles.tail_level, 0);
                    check(tail.has_value() && !tiles.within({0, 0, 0, 1, 1, 1}, tiles.tail_level + 1, 0), "one tail");
                    std::vector<PagePair> pages;
                    for (const auto& tile : *tail)
                        tiles.add_pages(tile, tile.x * (tile_bytes / sparse_page), pages);
                    for (const auto [page, from] : pages) {
                        check(page < used.size() && !used[page], "a page of the tail");
                        used[page] = true;
                    }
                }
            }
            // Metal 4 copyTextureMappings aliases one heap tile at even and odd
            // coordinates. Mesa must encode identical texels into identical bytes
            // through every mapping, without rewriting the source's memory.
            if (info.rg8())
                continue;
            const auto layout = TextureLayout::create({.format = direct, .mode = LayoutMode::tiled, .width = shape.width * 4,
                                                       .height = shape.height * 4, .every_level_tiled = true});
            Tiles tiles(layout, tile_bytes);
            fdl_layout l{};
            l.format = mesa;
            l.cpp = info.bytes;
            l.pitch0 = layout.mips()[0].row_pitch;
            l.nr_samples = 1;
            std::vector<char> texels(tile_bytes);
            for (size_t i = 0; i < texels.size(); ++i)
                texels[i] = char((i * 2654435761u) >> 13);
            const auto heap = std::make_shared<int>(1);
            const std::array origin{SparseTile{0, 0, 0, 0}};
            tiles.put(origin.front(), {heap, 0});
            Tiles destination(layout, tile_bytes);
            const auto content = [&](uint32_t tx, uint32_t ty) {
                const std::array target{SparseTile{0, 0, tx, ty}};
                check(destination.copy_mappings(tiles, origin, target), "copy a texture mapping");
                const auto changes = destination.changes();
                destination.acknowledge();
                check(changes.size() == 1 && changes[0].memory == heap && changes[0].pages.size() == tile_bytes / sparse_page &&
                      tiles.place_of(origin.front()).memory == heap, "both mappings keep the same memory");
                std::vector<char> memory(layout.size_bytes()), result(tile_bytes);
                fdl6_memcpy_linear_to_tiled(tx * shape.width, ty * shape.height, shape.width, shape.height, memory.data(), texels.data(), &l, 0,
                                            shape.width * info.bytes, &banks);
                for (const auto [page, from] : changes[0].pages)
                    std::copy_n(memory.begin() + ptrdiff_t(page) * sparse_page, sparse_page, result.begin() + ptrdiff_t(from) * sparse_page);
                return result;
            };
            const auto first = content(0, 0);
            for (uint32_t y = 0; y < 4; ++y)
                for (uint32_t x = 0; x < 4; ++x)
                    check(content(x, y) == first, "copied mappings preserve texels across tile parity");
        }
    }

    // A tile's memory, and what the kernel is told.
    const auto one = std::make_shared<int>(1), two = std::make_shared<int>(2);
    const auto layout = TextureLayout::create({.format = Format::rgba8_unorm, .type = TextureType::d2_array, .mode = LayoutMode::tiled,
                                               .width = 512, .height = 128, .layers = 2, .mip_levels = 9, .every_level_tiled = true});
    Tiles tiles(layout, 16384);
    check(tiles.tail_level == 3 && tiles.tail_tiles == 2, "a tail behind three levels");
    tiles.put({0, 0, 0, 0}, {one, 3});
    tiles.put({0, 1, 0, 0}, {two, 0});
    tiles.put({3, 1, 1, 0}, {one, 4});
    check(tiles.placed_bytes() == 3 * 16384 && tiles.place_of({0, 0, 0, 0}).tile == 3 && !tiles.place_of({0, 0, 1, 0}).memory, "places");
    auto changes = tiles.changes();
    check(changes.size() == 2 && changes[0].memory == one && changes[1].memory == two && changes[1].pages.size() == 4 &&
          changes[1].pages[0].page == layout.layer_stride(0) / sparse_page && tiles.changes().size() == 2, "pending until acknowledged");
    tiles.acknowledge();
    check(tiles.changes().empty(), "no changes after acknowledgement");
    check(std::ranges::is_sorted(changes[0].pages, std::ranges::less_equal{}, &PagePair::page), "ascending pages");
    tiles.put({0, 0, 0, 0}, {});
    tiles.put({0, 0, 0, 0}, {});
    changes = tiles.changes();
    check(changes.size() == 1 && !changes[0].memory && changes[0].pages.size() == 4 && tiles.placed_bytes() == 2 * 16384, "a tile without memory");
    unsigned taken = 0;
    tiles.take_all([&](const auto& place) { taken += place.tile; });
    check(taken == 4 && !tiles.placed_bytes() && tiles.changes().empty(), "all tiles back");

    Tiles buffer(5 * 65536, 65536);
    check(buffer.within({4, 0, 0, 1, 1, 1}, 0, 0) && !buffer.within({4, 0, 0, 2, 1, 1}, 0, 0) && !buffer.within({UINT64_MAX, 0, 0, 2, 1, 1}, 0, 0) &&
          !buffer.within({0, 0, 0, 1, 1, 1}, 1, 0), "tiles of a buffer");
    std::vector<PagePair> pages;
    buffer.add_pages({0, 0, 2, 0}, 7, pages);
    check(pages.size() == 16 && pages[0].page == 32 && pages[15].page == 47 && pages[15].memory_page == 22, "pages of a buffer's tile");

    // Overlapping copyBufferMappings must snapshot even the hole between mappings.
    const auto row = *buffer.within({0, 0, 0, 4, 1, 1}, 0, 0);
    buffer.put(row[0], {one, 3});
    buffer.put(row[2], {two, 4});
    check(buffer.copy_mappings(buffer, std::span(row).first(3), std::span(row).last(3)) &&
          buffer.place_of(row[0]).memory == one && buffer.place_of(row[1]).tile == 3 &&
          !buffer.place_of(row[2]).memory && buffer.place_of(row[3]).memory == two, "overlapping buffer mapping copy");

    const auto shape = [](Format format, uint32_t samples = 1, TextureType type = TextureType::d2) {
        return sparse_tile_shape(format_info(format), type, samples, 16384);
    };
    check(shape(Format::rgba8_unorm) == TileShape{128, 32} && shape(Format::rgba16_float) == TileShape{64, 32} &&
          shape(Format::rgba8_unorm, 4) == TileShape{32, 32} && shape(Format::rgba32_float, 4) == TileShape{16, 16}, "tile shapes");
    for (const auto format : {Format::depth32_stencil8, Format::depth24_stencil8, Format::gbgr422, Format::bgra10_xr, Format::pvrtc_rgba_2bpp})
        check(!shape(format), "a format that cannot be sparse");
    check(!shape(Format::rgba8_unorm, 1, TextureType::d1) && !sparse_tile_shape(format_info(Format::rgba8_unorm), TextureType::d2, 1, 4096),
          "a type or tile that cannot be sparse");
    rejects([] { Tiles(TextureLayout::create({.mode = LayoutMode::tiled, .width = 256, .height = 256}), 16384); });
    const auto wide = TextureLayout::create({.format = Format::rgba32_float, .mode = LayoutMode::tiled, .width = 64, .height = 64, .samples = 4,
                                             .every_level_tiled = true});
    pages.clear();
    Tiles(wide, 16384).add_pages({0, 0, 1, 1}, 0, pages); // Pages of 4x16 pixels, 16 in a row, with a bank swizzle.
    check(pages.size() == 4 && pages[0].page == 16 + (4 ^ 8) && pages[3].page == 16 + (7 ^ 8), "four samples of 16 bytes");
}

void invalid()
{
    // PVRTC keeps blocks in memory; only its companion image has a descriptor.
    const auto pvrtc = TextureLayout::create({.format = Format::pvrtc_rgba_2bpp, .width = 16, .height = 16, .mip_levels = 5});
    check(Transfer::region(pvrtc, 0, 0, 0, 0, 0, 16, 16, 1).size == 64 && Transfer::region(pvrtc, 4, 0, 0, 0, 0, 1, 1, 1).size == 8,
          "PVRTC level bytes");
    rejects([&] { pack_texture(pvrtc, {}, {iova, pvrtc.size_bytes()}); });
    rejects([] { TextureLayout::create({.width = 0}); });
    rejects([] { TextureLayout::create({.width = 16385}); });
    rejects([] { TextureLayout::create({.width = 1, .mip_levels = 2}); });
    rejects([] { TextureLayout::create({.width = 16, .samples = 3}); });
    rejects([] { TextureLayout::create({.width = 16, .mip_levels = 2, .samples = 4}); });
    rejects([] { TextureLayout::create({.width = 16, .mip_levels = 2, .samples = 8}); });
    for (Format format : {Format::rgba32_float, Format::rgba32_uint, Format::rgba32_sint}) {
        try {
            (void)TextureLayout::create({.format = format, .width = 16, .height = 16, .samples = 8});
            throw std::runtime_error("128-bit 8x MSAA accepted");
        } catch (const std::invalid_argument& e) {
            check(std::string_view(e.what()).find("64 bits per pixel") != std::string_view::npos,
                  "128-bit 8x refusal carries the hardware reason");
        }
    }
    rejects([] { TextureLayout::create({.type = TextureType::cube, .width = 32, .height = 32}); });
    rejects([] { TextureLayout::create({.width = 64, .linear_import = LinearImport{192, 0}}); });
    rejects([] { TextureLayout::create({.linear_import = LinearImport{64, 4}}); });
    const auto layout = TextureLayout::create({.type = TextureType::d2_array,
                                                .width = 32, .height = 16, .layers = 2, .mip_levels = 3});
    const GpuAllocation allocation{iova, layout.size_bytes()};
    rejects([&] { pack_texture(layout, {.base_mip = 3}, allocation); });
    rejects([&] { pack_texture(layout, {.base_layer = 1, .layer_count = 2}, allocation); });
    rejects([&] { pack_texture(layout, {.type = TextureType::d3}, allocation); });
    rejects([&] { pack_texture(layout, {}, {iova + 4, layout.size_bytes()}); });
    rejects([&] { pack_texture(layout, {}, {iova, layout.size_bytes() - 1}); });
    rejects([&] { pack_texture(layout, {}, {(uint64_t{1} << 49) - 64, layout.size_bytes()}); });
    rejects([] { pack_typed_buffer({.offset = 12, .element_count = 4}, {iova, 27}); });
    rejects([] { pack_typed_buffer({.element_count = max_typed_buffer_elements + 1}, {iova, UINT64_MAX}); });
    rejects([] { pack_sampler({.max_anisotropy = 32}); });
    rejects([] { pack_sampler({.min_lod = 8, .max_lod = 2}); });
    rejects([] { pack_sampler({.lod_bias = std::numeric_limits<float>::quiet_NaN()}); });
    rejects([] { pack_sampler({.border_table_index = 1u << 25}); });
    rejects([] { pack_sampler({.reduction = Reduction(3)}); });
    std::array<TextureDescriptor, 1> slots{};
    DescriptorTable table(slots);
    rejects([&] { table.set(1, TextureDescriptor{}); });
    std::vector<uint32_t> words;
    rejects([&] { detail::append_bindless_root(words, BindPoint::Graphics, 8, {iova, 64}); });
    rejects([&] { detail::append_bindless_root(words, BindPoint::Compute, 0, {iova + 16, 64}); });
    check(words.empty() && slots[0] == TextureDescriptor{}, "failures leave tables and streams untouched");
}

} // namespace

int main(int argc, char** argv)
{
    try {
        if (argc != 2)
            throw std::runtime_error("expected a texture test scenario");
        const std::string_view name = argv[1];
        if (name == "layouts") layouts();
        else if (name == "formats") format_vectors();
        else if (name == "blocks") block_vectors();
        else if (name == "views") views();
        else if (name == "video-formats") video_formats();
        else if (name == "subviews") subviews();
        else if (name == "typed-buffer") typed_buffer();
        else if (name == "samplers") samplers();
        else if (name == "cubic-samplers") cubic_samplers();
        else if (name == "compute-bindless") bindless(BindPoint::Compute);
        else if (name == "graphics-bindless") bindless(BindPoint::Graphics);
        else if (name == "transfers") transfers();
        else if (name == "block-edges") block_edges();
        else if (name == "sparse") sparse_tiles();
        else if (name == "invalid") invalid();
        else throw std::runtime_error("unknown texture test scenario");
        std::cout << name << ": " << checks << " checks passed\n";
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
