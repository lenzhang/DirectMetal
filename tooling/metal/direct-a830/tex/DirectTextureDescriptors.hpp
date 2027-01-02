/* SPDX-License-Identifier: MIT */
#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>

namespace piano::a830 { struct Sampler; }

namespace piano::a830::tex {

// Texture layout indices predate the Metal-facing table. Preserve those slots
// and keep new Metal IDs that overlap them in a separate range.
constexpr uint32_t descriptor_id(uint32_t metal, uint32_t legacy = UINT32_MAX)
{
    if (legacy != UINT32_MAX) return legacy;
    return metal <= 20 ? 0x10000u | metal : metal;
}

enum class Format : uint32_t {
#define DIRECT_FORMAT(name, metal, id, pipe, bytes, hw, swap, kind, n, w, h, ...) \
    name = descriptor_id(id __VA_OPT__(,) __VA_ARGS__),
#include "DirectFormats.inc"
#undef DIRECT_FORMAT
};

enum class Numeric { Unorm, Srgb, Snorm, Uint, Sint, Float, XR, Depth, Stencil, Video };

struct FormatInfo {
    Format format;
    uint32_t metal;
    uint32_t bytes, hw_format, swap;
    Numeric numeric;
    uint32_t channels, block_width, block_height;

    constexpr bool integer() const { return numeric == Numeric::Uint || numeric == Numeric::Sint ||
                                           numeric == Numeric::Stencil; }
    constexpr bool blocked() const { return block_width > 1; }
    constexpr bool texture_unit() const { return hw_format != 0xffff; } // not PVRTC
    constexpr bool depth_stencil() const { return numeric == Numeric::Depth || numeric == Numeric::Stencil; }
    constexpr bool buffer_only() const { return bytes % 3 == 0; }
    constexpr bool color() const { return !blocked() && !buffer_only() && !depth_stencil() && numeric != Numeric::XR &&
                                          numeric != Numeric::Video; }
    // The texture unit reads both planes through one descriptor (Turnip's DESC_MULTI_PLANE variant).
    constexpr bool blend() const { return color() && !integer(); }
    constexpr bool storage() const { return color() && !(bytes == 2 && channels > 2); }
    constexpr bool ubwc() const { return !blocked() && numeric != Numeric::Video && !buffer_only() && bytes > 1 && format != Format::rgb9e5_float; }
    constexpr uint32_t rb() const
    {
        if (format == Format::a1bgr5_unorm) return 0x0a;
        return hw_format == 0x36 ? 0x37 : hw_format;
    }
    constexpr uint32_t rb_swap() const { return format == Format::a1bgr5_unorm ? 3 : swap; }
    constexpr bool rg8() const { return bytes == 2 && channels == 2; }
    // Bits of the first channel.
    constexpr uint32_t channel_bits() const
    {
        switch (format) {
        case Format::rgb10a2_unorm: case Format::bgr10a2_unorm: case Format::rgb10a2_uint: return 10;
        case Format::rg11b10_float: return 11;
        default: return bytes * 8 / channels;
        }
    }
};

inline constexpr FormatInfo format_table[] = {
#define DIRECT_FORMAT(name, metal, id, pipe, bytes, hw, swap, kind, n, w, h, ...) \
    {Format::name, id, bytes, hw, swap, Numeric::kind, n, w, h},
#include "DirectFormats.inc"
#undef DIRECT_FORMAT
};

constexpr const FormatInfo& format_info(Format format)
{
    for (const auto& row : format_table)
        if (row.format == format)
            return row;
    throw std::invalid_argument("unknown texture format");
}

constexpr const FormatInfo& metal_format_info(uint32_t metal)
{
    for (const auto& row : format_table)
        if (row.metal == metal)
            return row;
    throw std::invalid_argument("unsupported Metal texture format");
}

enum class TextureType { d1, d2, d2_array, d3, cube, cube_array, d1_array, buffer };
enum class LayoutMode { linear, tiled, ubwc };
enum class Swizzle { red, green, blue, alpha, zero, one };
using ComponentMapping = std::array<Swizzle, 4>;
inline constexpr ComponentMapping identity_swizzle{
    Swizzle::red, Swizzle::green, Swizzle::blue, Swizzle::alpha,
};

enum class Aspect { all, depth, stencil };

struct PlaneEncoding {
    uint32_t code = 0, plane = 0;
    uint8_t valid_bits = 0, lsb = 0; // Zero bits means the ordinary format interpretation.
    uint8_t x_shift = 0, y_shift = 0;
    constexpr uint32_t width(uint32_t w) const { return (w >> x_shift) + (x_shift && (w & 1)); }
    constexpr uint32_t height(uint32_t h) const { return (h >> y_shift) + (y_shift && (h & 1)); }
};

// The surface code identifies the producer's packing. R16 by itself does
// not tell the consumer how many of the high bits are significant.
constexpr PlaneEncoding plane_encoding(uint32_t code, uint32_t plane)
{
    PlaneEncoding result{code, plane};
    if (plane > 1) return result;
    switch (code) {
    case '420v': case '420f': case 'NV12': result.valid_bits = 8; break;
    case 'x420': case 'xf20': case 'P010': result.valid_bits = 10; result.lsb = 6; break;
    case 'P012': result.valid_bits = 12; result.lsb = 4; break;
    default: return result;
    }
    result.x_shift = result.y_shift = uint8_t(plane);
    return result;
}

struct LinearImport {
    uint32_t row_pitch;
    uint64_t offset = 0;
    uint32_t surface_code = 0, plane = 0;
    bool sampled_only = false;
    // Metal keeps tight external rows for byte copies and stages them for GPU image access.
    bool allow_repack = false;
    // The CbCr plane of a two-plane video format, in the same allocation as the luma plane.
    uint64_t chroma_offset = 0;
    uint32_t chroma_pitch = 0;
};

uint32_t linear_import_alignment(Format format);

struct TextureSpec {
    Format format = Format::rgba8_unorm;
    TextureType type = TextureType::d2;
    LayoutMode mode = LayoutMode::linear; // Preferred. Inspect the generated mip layouts.
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t depth = 1;  // Z extent of a 3D texture.
    uint32_t layers = 1; // Face count for cubes, 1 for a 3D texture.
    uint32_t mip_levels = 1;
    bool mutable_format = false;
    std::optional<LinearImport> linear_import; // Single-sample, single-level 2D IOSurface plane.
    uint32_t samples = 1; // A830 supports 2x, 4x and 8x for 2D and 2D-array textures (8x up to 64 bits per pixel).
    bool every_level_tiled = false; // Small levels too, so that each level is whole 4 KiB pages (SparseTiles.hpp).
};

struct MipLayout {
    uint32_t width, height, depth;
    uint32_t row_pitch;
    uint64_t offset;      // Color offset for layer/Z slice zero, in allocation bytes.
    uint64_t slice_bytes; // Color bytes per layer/Z slice at this mip.
    LayoutMode mode;
    uint32_t flag_pitch;
    uint64_t flag_offset;
    uint64_t flag_slice_bytes; // Zero when this mip has no UBWC metadata.
};

struct Subresource {
    uint64_t offset, bytes, stride;
    uint64_t flag_offset, flag_bytes, flag_stride;
    uint32_t row_pitch, flag_pitch;
};
struct TextureView;

class TextureLayout {
public:
    static TextureLayout create(const TextureSpec& spec);
    static std::optional<TextureLayout> try_create(const TextureSpec& spec, const char*& error) noexcept;
    // 2D/2D-array or whole-volume 3D alias with view-local levels and
    // allocation-relative offsets.
    TextureLayout subview(Format format, const TextureView& view) const;
    // The same image, whose channels shaders read in this order.
    TextureLayout swizzled(const ComponentMapping& swizzle) const;

    const TextureSpec& spec() const { return spec_; }
    std::span<const MipLayout> mips() const { return {mips_.data(), spec_.mip_levels}; }
    uint64_t size_bytes() const { return size_; }
    // Bind external storage to its exclusive end, independently of FDL allocation padding.
    TextureLayout bounded(uint64_t end) const;
    uint64_t logical_end() const;
    bool needs_linear_repack() const;
    // An imported A8 plane may end at its last texel. Sampling still needs
    // the padded size_bytes() and uses staging when the backing is shorter.
    uint64_t minimum_backing_bytes() const;
    uint32_t base_alignment() const { return base_alignment_; }
    uint32_t row_alignment() const { return row_alignment_; }
    bool tile_all() const { return tile_all_; }
    bool tiled_storage() const { return tiled_storage_; }
    ComponentMapping swizzle() const { return swizzle_; }
    float min_lod_clamp() const { return min_lod_clamp_; }
    uint64_t layer_stride(uint32_t level) const;
    TextureLayout stencil_plane() const;
    Subresource subresource(uint32_t level, uint32_t layer) const;
    PlaneEncoding encoding() const
    {
        return spec_.linear_import ? plane_encoding(spec_.linear_import->surface_code, spec_.linear_import->plane)
                                   : PlaneEncoding{};
    }
    uint64_t stencil_offset() const { return stencil_offset_; }
    uint64_t flag_layer_stride() const { return flag_layer_stride_; }
    uint64_t terminal_slice_bytes() const { return terminal_slice_bytes_; }

private:
    static constexpr uint32_t max_mips = 15;
    TextureLayout() = default;
    TextureSpec spec_;
    std::array<MipLayout, max_mips> mips_{};
    uint64_t size_ = 0, stencil_offset_ = 0;
    uint64_t layer_stride_ = 0;
    uint64_t flag_layer_stride_ = 0;
    uint64_t terminal_slice_bytes_ = 0;
    uint32_t base_alignment_ = 0;
    uint32_t row_alignment_ = 0;
    bool tile_all_ = false;
    bool tiled_storage_ = false;
    ComponentMapping swizzle_ = identity_swizzle;
    float min_lod_clamp_ = 0;
    // A split depth/stencil alias needs the original stencil strides too.
    std::shared_ptr<const TextureLayout> stencil_view_;
};

struct GpuAllocation {
    uint64_t iova;
    uint64_t size_bytes;
};

inline constexpr uint32_t remaining = std::numeric_limits<uint32_t>::max();

struct TextureView {
    std::optional<TextureType> type; // Defaults to the texture's type.
    uint32_t base_mip = 0;
    uint32_t mip_count = remaining;
    // For cubes use face indices/counts. For 3D, use a one-mip d2/d2_array
    // view to select Z slices. A d3 view uses the mip's whole Z extent.
    uint32_t base_layer = 0;
    uint32_t layer_count = remaining;
    float min_lod_clamp = 0; // In the parent texture's mip coordinates.
    ComponentMapping swizzle = identity_swizzle;
};

using TextureDescriptor = std::array<uint32_t, 16>;

struct TextureDescriptors {
    TextureDescriptor sampled;
    TextureDescriptor storage;
};

struct TypedBufferView {
    Format format = Format::r32_uint;
    uint64_t offset = 0;
    uint32_t element_count = 0; // Texels in the buffer span, including any structure padding.
    uint32_t structure_texels = 1;
    ComponentMapping swizzle = identity_swizzle;
};

inline constexpr uint32_t max_typed_buffer_elements = (1u << 29) - 1;

// cubic is Metal's MTLSamplerMinMagFilter raw value 2 (Core Animation's filter); it packs as
// A6XX_TEX_CUBIC (a6xx_enums.xml a6xx_tex_filter 3), as Turnip's tu6_tex_filter does for
// VK_FILTER_CUBIC_EXT (tu_util.h:345-358).
enum class Filter { nearest, linear, cubic };
enum class MipFilter { none, nearest, linear };
enum class AddressMode { repeat, clamp_to_edge, mirror_repeat, clamp_to_border, mirror_clamp_to_edge };
enum class Compare { never, less, equal, less_equal, greater, not_equal, greater_equal, always };
enum class BorderColor { transparent_black, opaque_black, transparent_white, opaque_white };
enum class Reduction { weighted_average, minimum, maximum }; // a6xx_reduction_mode, A8XX_TEX_SAMP_1 bits 25:24

struct SamplerSpec {
    Filter min_filter = Filter::nearest;
    Filter mag_filter = Filter::nearest;
    MipFilter mip_filter = MipFilter::none;
    AddressMode s = AddressMode::clamp_to_edge;
    AddressMode t = AddressMode::clamp_to_edge;
    AddressMode r = AddressMode::clamp_to_edge;
    uint32_t max_anisotropy = 1;
    Compare depth_compare = Compare::never; // The shader selects comparison sampling.
    float min_lod = 0;
    float max_lod = 4095.0f / 256;
    float lod_bias = 0;
    bool normalized_coordinates = true;
    bool seamless_cube = true;
    BorderColor border_color = BorderColor::transparent_black;
    std::optional<uint32_t> border_table_index; // Index into a caller-managed border table.
    Reduction reduction = Reduction::weighted_average;
    bool operator==(const SamplerSpec&) const = default;
};

using SamplerDescriptor = std::array<uint32_t, 4>;

// Invalid dimensions, views, state, or GPU spans throw std::invalid_argument.
TextureDescriptors pack_texture(const TextureLayout& layout, const TextureView& view,
                                GpuAllocation allocation);

struct AttachmentPlane {
    uint64_t address = 0, layer_stride = 0;
    uint32_t row_pitch = 0;
};

// The render pass validates the resident surface ranges. GMEM uses a byte
// offset into the tile store instead of a GPU address.
TextureDescriptor pack_input_attachment(Format format, uint32_t width, uint32_t height,
                                        uint32_t layers, uint32_t samples, AttachmentPlane color,
                                        bool gmem, bool tiled, std::optional<AttachmentPlane> flags);
TextureDescriptor pack_typed_buffer(const TypedBufferView& view, GpuAllocation allocation);
SamplerDescriptor pack_sampler(const SamplerSpec& sampler);
// cubic: the paired view takes the hardware cubic filter (cubic_view); where it does not, a cubic
// filter packs as linear, never as nearest.
SamplerDescriptor pack_sampler(uint32_t word, bool integer, const Sampler* sampler, bool cubic);
// The views the hardware filters cubically, after Turnip: FILTER_CUBIC_BIT on every format that
// filters linearly (tu_formats.cc:215-219, tu_format_linear_filtering_supported :100-124, so no
// integer format) for 2D and 2D-array views only (tu_formats.cc:871-883, "blob only allows").
// 32-bit float texels are excluded too: Metal filters them bilinearly under a bicubic sampler
// (measured on an M3 Max, the translator's metal/bicubic.rs; on an M5 Pro, capnative cap.cubic.r32f.2d).
// A block format's bytes are per block: ASTC HDR decodes to half floats and Metal filters it
// cubically (cap.cubic.astchdr.2d overshoots where its linear control does not).
constexpr bool cubic_format(const FormatInfo& format)
{
    const bool float32 = !format.blocked() &&
                         (format.numeric == Numeric::Float || format.numeric == Numeric::Depth) &&
                         format.bytes == 4 * format.channels;
    return !format.integer() && !float32 && format.numeric != Numeric::Video;
}
constexpr bool cubic_view(const FormatInfo& format, TextureType type)
{
    return cubic_format(format) && (type == TextureType::d2 || type == TextureType::d2_array);
}
// A8XX clamps ordinary normalized texture formats after filtering. Formats whose hardware decode
// does not do so need a sampled-result clamp in the shader; the view-class lookup carries this bit.
constexpr bool software_unorm_clamp(const FormatInfo& format)
{
    // FMT6_ASTC_4x4 through FMT6_ASTC_12x12. HDR has the same codes but Numeric::Float and stays
    // unclamped. Other compressed normalized formats have distinct UNORM/SNORM hardware encodings.
    return format.hw_format >= 0xc1 && format.hw_format <= 0xce &&
           (format.numeric == Numeric::Unorm || format.numeric == Numeric::Srgb);
}
// The view type a packed texture descriptor states (word 1 bits 17-19, the A8XX TEX_CONST type
// pack_texture writes). 2D and 2D-array views share one code and read as d2.
constexpr TextureType descriptor_type(const TextureDescriptor& descriptor)
{
    constexpr TextureType types[] = {TextureType::d1, TextureType::d2, TextureType::cube, TextureType::d3};
    const uint32_t code = (descriptor[1] >> 17) & 7;
    return code < 4 ? types[code] : TextureType::buffer;
}
// The sampler a view that does not take the cubic filter samples with: cubic becomes linear.
constexpr SamplerSpec without_cubic(SamplerSpec sampler)
{
    for (auto* filter : {&sampler.min_filter, &sampler.mag_filter})
        if (*filter == Filter::cubic)
            *filter = Filter::linear;
    return sampler;
}
// without_cubic on a packed sampler's word 0: a CUBIC filter field becomes LINEAR, or ANISO under anisotropy.
constexpr uint32_t without_cubic(uint32_t word0)
{
    const uint32_t linear = (word0 >> 29) ? 2 : 1;
    for (const uint32_t shift : {2u, 4u})
        if (((word0 >> shift) & 3) == 3)
            word0 = (word0 & ~(3u << shift)) | (linear << shift);
    return word0;
}
constexpr bool has_cubic(const SamplerSpec& sampler)
{
    return sampler.min_filter == Filter::cubic || sampler.mag_filter == Filter::cubic;
}
TextureDescriptor sampler_slot(const SamplerDescriptor& sampler);

enum class BindPoint { Compute, Graphics };

// Index the same 64-byte heap from texture, sampler and image instructions.
// Keep buffer residency and cache synchronization with the caller.
class DescriptorTable {
public:
    explicit DescriptorTable(std::span<TextureDescriptor> slots) : slots_(slots) {}
    void set(uint32_t index, const TextureDescriptor& descriptor);
    void set(uint32_t index, const SamplerDescriptor& sampler);
private:
    std::span<TextureDescriptor> slots_;
};

} // namespace piano::a830::tex
