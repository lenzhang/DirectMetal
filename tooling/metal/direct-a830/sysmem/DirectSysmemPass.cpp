// SPDX-License-Identifier: MIT
#include "DirectSysmemPass.hpp"

#include "../DirectLrzPm4.hpp"
#include "../tex/DirectTextureIO.hpp"
#include "../tiler/GmemPass.hpp"

#include <algorithm>
#include <bit>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <tuple>

namespace piano::a830::sysmem {
namespace {

using tiler::GpuRange;
using tiler::LoadAction;
using tiler::Pass;
using tiler::Rect;
using tiler::Surface;
using tiler::max_extent;
using namespace tiler::pass_detail;

constexpr uint64_t va_limit = uint64_t{1} << 48;
constexpr uint32_t page = 4096;
constexpr uint32_t resource_overflow_register = 5;

uint32_t lo(uint64_t value) { return uint32_t(value); }
uint32_t hi(uint64_t value) { return uint32_t(value >> 32); }

class Writer {
public:
    Writer(a830::detail::WordStream& words, uint32_t limit) : words(words), limit(limit) {}

    void packet(uint32_t opcode, std::initializer_list<uint32_t> payload = {})
    {
        append(pm4_pkt7_hdr(opcode, payload.size()), payload);
    }

    void registers(uint32_t first, std::span<const uint32_t> values)
    {
        append(pm4_pkt4_hdr(first, values.size()), values);
    }

    void registers(uint32_t first, std::initializer_list<uint32_t> values)
    {
        registers(first, std::span(values));
    }

    void reg(fd_reg_pair pair)
    {
        const std::array values{lo(pair.value), hi(pair.value)};
        registers(pair.reg, std::span(values).first(pair.is_address ? 2 : 1));
    }

    void event(vgt_event_type event)
    {
        packet(CP_EVENT_WRITE7, {CP_EVENT_WRITE7_0_EVENT(event)});
    }

    void append(std::span<const uint32_t> packets)
    {
        exceeded |= words.size() + packets.size() > limit;
        if (!exceeded)
            words.append(packets);
    }

    bool full() const { return exceeded; }
    size_t size() const { return words.size(); }

private:
    void append(uint32_t header, std::span<const uint32_t> values)
    {
        if (exceeded || words.size() + 1 + values.size() > limit) {
            exceeded = true;
            return;
        }
        words.packet(header, values.data(), values.size());
    }

    a830::detail::WordStream& words;
    uint32_t limit;
    bool exceeded = false;
};

constexpr uint64_t div_up(uint64_t value, uint32_t divisor)
{
    return (value + divisor - 1) / divisor;
}

constexpr uint64_t align_up(uint64_t value, uint32_t alignment)
{
    return div_up(value, alignment) * alignment;
}

bool valid_range(GpuRange range, uint32_t alignment)
{
    return range.iova && range.iova < va_limit && range.iova % alignment == 0 &&
           range.bytes && range.bytes <= va_limit - range.iova;
}

bool valid_ib(GpuRange ib)
{
    if (!ib.iova && !ib.bytes)
        return true;
    // Match the tiler's IB2 fetch constraints.
    return valid_range(ib, 4) && ib.bytes % 4 == 0 && ib.bytes / 4 <= max_pm4_ib_words &&
           hi(ib.iova) == hi(ib.iova + ib.bytes - 1);
}

// RB_CCU_CACHE_CNTL and the VPC *_GMEM_BASE registers contain offsets into
// on-chip GMEM. Top-anchor the A8XX carve as fd6_calc_gmem_cache_offsets does.
std::optional<tiler::Carve> cache_layout(uint32_t capacity)
{
    auto carve = tiler::carve(true);
    const uint32_t end = capacity - capacity % page;
    if (end < carve.bytes || (end - carve.bytes + carve.color) / page > 0x3fff)
        return {};

    const uint32_t offset = end - carve.bytes;
    carve.depth += offset;
    carve.color += offset;
    carve.pos += offset;
    carve.attr += offset;
    carve.bv_pos += offset;
    return carve;
}

struct Access {
    uint64_t base = 0, layer_bytes = 0, stride = 0;
    uint32_t layers = 0;

    uint64_t end() const { return base + stride * (layers - 1) + layer_bytes; }
};

std::optional<Access> layer_access(GpuRange range, uint64_t layer_bytes, uint64_t stride,
                                   uint32_t layers, uint32_t alignment, uint64_t max_stride)
{
    if (!valid_range(range, alignment) || layer_bytes > range.bytes ||
        stride % alignment || stride > max_stride ||
        (layers > 1 && (stride < layer_bytes ||
                        stride > (range.bytes - layer_bytes) / (layers - 1))))
        return {};
    return Access{range.iova, layer_bytes, stride, layers};
}

bool overlaps(const Access& a, const Access& b)
{
    if (a.base >= b.end() || b.base >= a.end())
        return false;

    // Check the accessed layers. Two views can occupy disjoint slices of a
    // common allocation, including interleaved mips in a layered texture.
    uint32_t i = 0, j = 0;
    while (i < a.layers && j < b.layers) {
        const auto x = a.base + a.stride * i, y = b.base + b.stride * j;
        if (x + a.layer_bytes <= y)
            ++i;
        else if (y + b.layer_bytes <= x)
            ++j;
        else
            return true;
    }
    return false;
}

std::optional<Access> surface_access(const Surface& surface, const Pass& pass,
                                    uint32_t id, uint32_t cpp, bool clear)
{
    const auto pixel_bytes = cpp * pass.samples;
    const uint32_t pitch_bits = id == stencil_id ? 12 : id == depth_id ? 14 : 16;
    const uint32_t stride_bits = id == stencil_id ? 24 : id == depth_id ? 28 : 29;
    // FDL TILE6_3. Reserve the full tiles at the edges. Linear generic blits
    // can touch the 16x4 block around the final pixels.
    const uint32_t pitch_align = surface.tiled ? (pixel_bytes == 1 ? 128 : 64 * std::max(4u, pixel_bytes))
                                             : (clear ? std::max(64u, 16 * pixel_bytes) : 64);
    const uint32_t row_align = surface.tiled ? (pixel_bytes == 1 ? 32 : 16) : (clear ? 4 : 1);
    if ((id >= depth_id && !surface.tiled) || surface.row_pitch % pitch_align ||
        surface.row_pitch / 64 >= (1u << pitch_bits) ||
        surface.row_pitch < pass.width * pixel_bytes)
        return {};

    const uint64_t layer_bytes = surface.row_pitch * align_up(pass.height, row_align);
    return layer_access(surface.range, layer_bytes, surface.layer_stride, pass.layers,
                        surface.tiled ? page : 64, ((uint64_t{1} << stride_bits) - 1) * 64);
}

// FDL UBWC geometry for the supported color/depth formats: the samples of the image one flag covers.
std::pair<uint32_t, uint32_t> flag_block(uint32_t cpp)
{
    return {cpp <= 4 ? 16 : std::max(4u, 64 / cpp), cpp == 32 ? 2 : 4};
}

std::optional<Access> flag_access(const FlagSurface& flags, const Pass& pass, uint32_t cpp, bool depth)
{
    // Metadata pitch is in bytes.
    if (cpp > 32)
        return {};
    const auto [block_w, block_h] = flag_block(cpp);
    const uint32_t pitch_bits = depth ? 7 : 11;
    const uint32_t stride_bits = depth ? 17 : 18;
    if (flags.row_pitch % 64 || flags.row_pitch / 64 >= (1u << pitch_bits) ||
        flags.row_pitch < div_up(pass.width, block_w))
        return {};
    const uint64_t bytes = align_up(flags.row_pitch * align_up(div_up(pass.height, block_h), 16), page);
    const uint64_t stride = pass.layers == 1 && !flags.layer_stride ? bytes : flags.layer_stride;
    // FDL supplies flag layer size / 4 to the RB array pitch (shift 7).
    return layer_access(flags.range, bytes, stride, pass.layers, page,
                        ((uint64_t{1} << stride_bits) - 1) * 512);
}

using Flags = std::array<std::optional<Access>, depth_id + 1>;

// The 2D engine's view of an attachment (tu_resolve_sysmem: D32S8 resolves
// its depth and S8 planes separately). Packed Z24S8 resolves both aspects
// as 8:8:8:8 (blit_format_texture); the engine stages a packed target when
// only one aspect is wanted (stage_packed).
const tex::FormatInfo& resolve_format(tiler::Format format)
{
    using F = tex::Format;
    using T = tiler::Format;
    switch (format) {
    case T::RGBA8: return tex::format_info(F::rgba8_unorm);
    case T::BGRA8: return tex::format_info(F::bgra8_unorm);
    case T::BGR10A2: return tex::format_info(F::bgr10a2_unorm);
    case T::RGBA16Float: return tex::format_info(F::rgba16_float);
    case T::RGBA32Float: return tex::format_info(F::rgba32_float);
    case T::Depth16: return tex::format_info(F::depth16_unorm);
    case T::Depth32Float: return tex::format_info(F::depth32_float);
    case T::Stencil8: return tex::format_info(F::stencil8);
    case T::Depth24Stencil8: return tex::format_info(F::rgba8_unorm);
    }
    // The planner has validated the remaining Metal color IDs (R32, RG32,
    // integer targets, etc.). Keep their exact channel type for A2D.
    return tex::metal_format_info(tiler::metal_color(format));
}

std::optional<FlagSurface> resolve_flags(const Surface& surface)
{
    if (!surface.flags)
        return std::nullopt;
    return FlagSurface{surface.flags->range, surface.flags->row_pitch, surface.flags->layer_stride};
}

BuildError validate_surfaces(const Pass& pass, const Resources& resources, Flags& flags)
{
    std::array<Access, 2 + 4 * (stencil_id + 1)> accesses{};
    size_t count = 0;
    if (resources.draw_ib.bytes)
        accesses[count++] = {resources.draw_ib.iova, resources.draw_ib.bytes, 0, 1};
    if (resources.lrz.bytes)
        accesses[count++] = {resources.lrz.iova, resources.lrz.bytes, 0, 1};

    for (uint32_t id = 0; id <= stencil_id; ++id) {
        const auto& att = attachment(pass, id);
        if (!att)
            continue;
        const uint32_t cpp = format_info(att->format).cpp;
        const bool clears = att->load == LoadAction::Clear;
        const bool accessed = clears || resources.draw_ib.bytes;
        const auto data = surface_access(att->backing, pass, id, cpp, clears);
        if (!data)
            return BuildError::InvalidSurface;
        if (accessed || resolves(att->store))
            accesses[count++] = *data;
        if (resolves(att->store)) {
            // The 2D engine reads multisample sources tiled (TILE6_3) only.
            if (!att->backing.tiled)
                return BuildError::InvalidSurface;
            // The single-sample view the 2D engine writes after the draws.
            const Pass single{.width = pass.width, .height = pass.height, .layers = pass.layers};
            const auto target = surface_access(att->resolve, single, id, cpp, false);
            if (!target)
                return BuildError::InvalidSurface;
            accesses[count++] = *target;
            if (const auto meta = resolve_flags(att->resolve)) {
                const auto target_flags = id <= depth_id && att->resolve.tiled ?
                    flag_access(*meta, single, cpp, id == depth_id) : std::nullopt;
                if (!target_flags)
                    return BuildError::InvalidSurface;
                accesses[count++] = *target_flags;
            }
        }
        if (id == stencil_id)
            continue;

        const auto& meta = id == depth_id ? resources.depth_flags : resources.color_flags[id];
        if (!meta)
            continue;
        if (!att->backing.tiled)
            return BuildError::InvalidSurface;
        flags[id] = flag_access(*meta, pass, cpp * pass.samples, id == depth_id);
        // The 2D engine reads a resolved backing's metadata with an 8-bit pitch field.
        if (!flags[id] || (resolves(att->store) && meta->row_pitch / 64 > 0xff))
            return BuildError::InvalidSurface;
        if (accessed)
            accesses[count++] = *flags[id];
    }

    // Draws can write every bound surface, even with StoreAction::DontCare.
    // With no draw IB, only load-op clears access the bound surfaces.
    for (size_t i = 0; i < count; ++i)
        for (size_t j = 0; j < i; ++j)
            if (overlaps(accesses[i], accesses[j]))
                return BuildError::Aliasing;
    return BuildError::None;
}

a3xx_msaa_samples msaa(uint32_t samples)
{
    return a3xx_msaa_samples(std::countr_zero(samples));
}

void disable_binning(Writer& out)
{
    out.packet(CP_THREAD_CONTROL, {CP_SET_THREAD_BR | CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE});
}

void begin_pass(Writer& out, const tiler::Carve& carve, PassStream* stream = nullptr)
{
    // tu6_sysmem_render_begin and tu_emit_cache_flush_ccu, with concurrent
    // binning disabled and no LRZ allocation.
    out.packet(CP_REG_TEST, {A6XX_CP_REG_TEST_0_PRED_UPDATE | A6XX_CP_REG_TEST_0_SKIP_WAIT_FOR_ME,
                             1u << 2, 0});
    lrz::disable(out);

    out.packet(CP_SET_MARKER, {A8XX_CP_SET_MARKER_0_MODE(RM6_DIRECT_RENDER)});
    out.packet(CP_SKIP_IB2_ENABLE_GLOBAL, {0});
    out.packet(CP_SKIP_IB2_ENABLE_LOCAL, {0});

    if (stream)
        stream->head_sync_begin = out.size();
    out.event(CCU_CLEAN_COLOR);
    out.event(CCU_CLEAN_DEPTH);
    out.event(CCU_INVALIDATE_COLOR);
    out.event(CCU_INVALIDATE_DEPTH);
    out.event(CACHE_CLEAN);
    out.event(CACHE_INVALIDATE7);
    out.packet(CP_WAIT_FOR_IDLE);
    if (stream)
        stream->head_sync_end = out.size();

    out.reg(RB_CCU_CACHE_CNTL(A8XX, .depth_cache_size = CCU_CACHE_SIZE_FULL, .depth_offset = carve.depth,
                              .color_cache_size = CCU_CACHE_SIZE_FULL, .color_offset = carve.color));
    out.packet(CP_THREAD_CONTROL, {CP_SET_THREAD_BOTH});
    out.reg(VPC_ATTR_BUF_GMEM_SIZE(A8XX, carve.bytes_per_ccu[3]));
    out.reg(VPC_ATTR_BUF_GMEM_BASE(A8XX, carve.attr));
    out.reg(PC_ATTR_BUF_GMEM_SIZE(A8XX, carve.bytes_per_ccu[3]));
    out.reg(VPC_POS_BUF_GMEM_SIZE(A8XX, carve.bytes_per_ccu[2]));
    out.reg(VPC_POS_BUF_GMEM_BASE(A8XX, carve.pos));
    out.reg(PC_POS_BUF_GMEM_SIZE(A8XX, carve.bytes_per_ccu[2]));
    out.reg(VPC_BV_POS_BUF_GMEM_BASE(A8XX, carve.bv_pos));
    out.reg(VPC_BV_POS_BUF_GMEM_SIZE(A8XX, carve.bytes_per_ccu[4]));
    out.reg(PC_BV_POS_BUF_GMEM_SIZE(A8XX, carve.bytes_per_ccu[4]));
    disable_binning(out);

    out.packet(CP_SET_VISIBILITY_OVERRIDE, {1});
    out.packet(CP_SET_MODE, {0});
    out.reg(GRAS_BIN_FOVEAT(A8XX, 0));
    out.reg(RB_BIN_FOVEAT(A8XX, 0));
}

void set_render_state(Writer& out, Rect rect, const Pass& pass, bool use_lrz,
                      std::vector<lrz::Patch>& patches)
{
    // Gen8 encodes the individual locations in RB_BUFFER_CNTL.
    constexpr auto mask = LRZ_FEEDBACK_EARLY_Z_OR_EARLY_Z_LATE_Z;
    lrz::mode_register(out, patches, use_lrz,
                      GRAS_SC_BIN_CNTL(A8XX, .render_mode = RENDERING_PASS, .force_lrz_write_dis = true,
                                       .buffers_location = BUFFERS_IN_SYSMEM, .force_lrz_dis = true),
                      GRAS_SC_BIN_CNTL(A8XX, .render_mode = RENDERING_PASS,
                                       .buffers_location = BUFFERS_IN_SYSMEM, .lrz_feedback_zmode_mask = mask));
    lrz::mode_register(out, patches, use_lrz,
                      RB_CNTL(A8XX, .render_mode = RENDERING_PASS, .force_lrz_write_dis = true,
                              .buffers_location = BUFFERS_IN_SYSMEM),
                      RB_CNTL(A8XX, .render_mode = RENDERING_PASS, .buffers_location = BUFFERS_IN_SYSMEM,
                              .lrz_feedback_zmode_mask = mask));
    out.reg(RB_BUFFER_CNTL(A8XX, .z_sysmem = true, .s_sysmem = true, .rt0_sysmem = true,
                            .rt1_sysmem = true, .rt2_sysmem = true, .rt3_sysmem = true,
                            .rt4_sysmem = true, .rt5_sysmem = true, .rt6_sysmem = true,
                            .rt7_sysmem = true));
    out.reg(RB_CLEAR_TARGET(A8XX, .clear_mode = CLEAR_MODE_SYSMEM));
    out.reg(A6XX_VFD_RENDER_MODE(.render_mode = RENDERING_PASS));
    out.reg(TPL1_BIN_SIZE(A8XX, 0));
    out.reg(TPL1_A2D_BIN_SIZE(A8XX, 0));
    out.reg(SP_BIN_SIZE(A8XX, 0));
    out.reg(RB_RESOLVE_CNTL_3(A8XX, 0));
    out.registers(REG_A8XX_RB_MRT_GMEM_DIMENSION(0), {0, 0, 0, 0, 0, 0, 0, 0});
    out.reg(RB_DEPTH_GMEM_DIMENSION(A8XX));
    out.reg(RB_STENCIL_GMEM_DIMENSION(A8XX));
    out.reg(RB_RESOLVE_GMEM_DIMENSION(A8XX));

    out.reg(A6XX_RB_WINDOW_OFFSET(0));
    out.reg(A6XX_RB_RESOLVE_WINDOW_OFFSET(0));
    out.reg(SP_WINDOW_OFFSET(A8XX, 0));
    out.reg(A6XX_TPL1_WINDOW_OFFSET(0));
    out.reg(TPL1_A2D_WINDOW_OFFSET(A8XX, 0));
    const auto x2 = rect.x + rect.width - 1, y2 = rect.y + rect.height - 1;
    out.reg(GRAS_SC_WINDOW_SCISSOR_TL(A8XX, .x = rect.x, .y = rect.y));
    out.reg(GRAS_SC_WINDOW_SCISSOR_BR(A8XX, .x = x2, .y = y2));
    out.reg(GRAS_A2D_SCISSOR_TL(A8XX, .x = rect.x, .y = rect.y));
    out.reg(GRAS_A2D_SCISSOR_BR(A8XX, .x = x2, .y = y2));
    out.reg(GRAS_CL_ARRAY_SIZE(A8XX, pass.layers - 1));

    const auto samples = msaa(pass.samples);
    const bool msaa_disable = samples == MSAA_ONE;
    out.reg(A6XX_TPL1_RAS_MSAA_CNTL(samples));
    out.reg(A6XX_TPL1_DEST_MSAA_CNTL(.samples = samples, .msaa_disable = msaa_disable));
    out.reg(GRAS_SC_RAS_MSAA_CNTL(A8XX, samples));
    out.reg(GRAS_SC_DEST_MSAA_CNTL(A8XX, .samples = samples, .msaa_disable = msaa_disable));
    out.reg(A6XX_RB_RAS_MSAA_CNTL(samples));
    out.reg(A6XX_RB_DEST_MSAA_CNTL(.samples = samples, .msaa_disable = msaa_disable));
}

a3xx_color_swap color_swap(const FormatInfo& format, const Surface& surface)
{
    // fdl6_view uses native channel order for immutable tiled attachments.
    return surface.tiled ? WZYX : a3xx_color_swap(format.swap);
}

void set_flags(Writer& out, uint32_t reg, const std::optional<FlagSurface>& meta,
               const std::optional<Access>& flags, uint32_t layer = 0)
{
    const uint64_t base = flags ? flags->base + flags->stride * layer : 0;
    const uint32_t pitch = flags ? meta->row_pitch / 64 : 0;
    const uint32_t array_pitch = flags ? uint32_t(flags->stride / 512) : 0;
    out.registers(reg, {lo(base), hi(base), pitch | (array_pitch << 11)});
}

void set_surface(Writer& out, uint32_t reg, const Surface& surface)
{
    out.registers(reg, {surface.row_pitch / 64, uint32_t(surface.layer_stride / 64),
                        lo(surface.range.iova), hi(surface.range.iova), 0});
}

void set_attachments(Writer& out, const Pass& pass, const Resources& resources, const Flags& flags)
{
    for (uint32_t i = 0; i < pass.colors.size(); ++i) {
        const auto& att = pass.colors[i];
        const auto info = att ? format_info(att->format) : FormatInfo{0, FMT6_NONE, WZYX};
        const Surface surface = att ? att->backing : Surface{};
        out.reg(RB_MRT_BUF_INFO(A8XX, i, .color_format = a6xx_format(info.rb),
                                .color_tile_mode = surface.tiled ? TILE6_3 : TILE6_LINEAR,
                                .color_swap = color_swap(info, surface),
                                .losslesscompen = flags[i].has_value()));
        set_surface(out, REG_A6XX_RB_MRT_PITCH(i), surface);
        set_flags(out, REG_A6XX_RB_COLOR_FLAG_BUFFER_ADDR(i), resources.color_flags[i], flags[i]);
        out.reg(A6XX_SP_PS_MRT_REG(i, .color_format = a6xx_format(info.rb),
                                    .color_sint = info.numeric == tex::Numeric::Sint,
                                    .color_uint = info.numeric == tex::Numeric::Uint));
        if (i == 0)
            out.reg(GRAS_LRZ_MRT_BUFFER_INFO_0(A8XX, .color_format = a6xx_format(info.rb)));
    }

    // S8 still uses the D32 depth-buffer setup, with the S8 plane bound to
    // both bases. The draw's depth test and depth writes stay disabled.
    const auto& depth_view = pass.depth ? pass.depth : pass.stencil;
    const auto format = !depth_view ? DEPTH6_NONE :
        depth_view->format == tiler::Format::Depth16 ? DEPTH6_16 :
        depth_view->format == tiler::Format::Depth24Stencil8 ? DEPTH6_24_8 : DEPTH6_32;
    out.reg(RB_DEPTH_BUFFER_INFO(A8XX, .depth_format = format,
                                 .tilemode = depth_view ? TILE6_3 : TILE6_LINEAR,
                                 .losslesscompen = flags[depth_id].has_value()));
    out.reg(GRAS_SU_DEPTH_BUFFER_INFO(A8XX, .depth_format = format));
    set_surface(out, REG_A6XX_RB_DEPTH_BUFFER_PITCH, depth_view ? depth_view->backing : Surface{});
    set_flags(out, REG_A6XX_RB_DEPTH_FLAG_BUFFER_BASE, resources.depth_flags, flags[depth_id]);

    out.reg(RB_STENCIL_BUFFER_INFO(A8XX, .separate_stencil = pass.stencil.has_value(),
                                   .tilemode = pass.stencil ? TILE6_3 : TILE6_LINEAR));
    set_surface(out, REG_A6XX_RB_STENCIL_BUFFER_PITCH, pass.stencil ? pass.stencil->backing : Surface{});
}

void clear_attachments(Writer& out, const Pass& pass, Rect rect, const Resources& resources,
                       const Flags& flags)
{
    bool clear = false;
    for (uint32_t id = 0; id <= stencil_id; ++id) {
        const auto& att = attachment(pass, id);
        if (!att || att->load != LoadAction::Clear)
            continue;
        if (!clear) {
            out.reg(A6XX_RB_RESOLVE_CNTL_0(0));
            out.reg(A6XX_RB_RESOLVE_CNTL_1(.x = rect.x, .y = rect.y));
            out.reg(A6XX_RB_RESOLVE_CNTL_2(.x = rect.x + rect.width - 1, .y = rect.y + rect.height - 1));
            out.reg(A6XX_RB_RESOLVE_GMEM_BUFFER_INFO(msaa(pass.samples)));
            out.reg(A6XX_RB_RESOLVE_GMEM_BUFFER_BASE(0));
            clear = true;
        }

        const auto& surface = att->backing;
        const auto format = format_info(att->format);
        const bool depth_stencil = id >= depth_id;
        const bool compressed = id <= depth_id && flags[id].has_value();
        const auto sys_info = A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO(
            .tile_mode = surface.tiled ? TILE6_3 : TILE6_LINEAR, .flags = compressed,
            .samples = msaa(pass.samples), .color_swap = color_swap(format, surface),
            .color_format = a6xx_format(format.rb));

        out.registers(REG_A6XX_RB_RESOLVE_CLEAR_COLOR_DW0, att->clear);
        out.reg(A6XX_RB_RESOLVE_OPERATION(.type = BLIT_EVENT_CLEAR, .sample_0 = depth_stencil,
                                         .depth = depth_stencil, .clear_mask = att->clear_mask, .buffer_id = id));
        for (uint32_t layer = 0; layer < pass.layers && !out.full(); ++layer) {
            const uint64_t base = surface.range.iova + surface.layer_stride * layer;
            out.registers(sys_info.reg, {lo(sys_info.value), lo(base), hi(base), surface.row_pitch / 64});
            if (id <= depth_id) {
                const auto& meta = id == depth_id ? resources.depth_flags : resources.color_flags[id];
                set_flags(out, REG_A6XX_RB_RESOLVE_SYSTEM_FLAG_BUFFER_BASE, meta, flags[id], layer);
            } else {
                out.registers(REG_A6XX_RB_RESOLVE_SYSTEM_FLAG_BUFFER_BASE, {0, 0, 0});
            }
            out.event(CCU_RESOLVE);
            // Close before reusing the same hardware buffer ID at another layer.
            out.event(CCU_END_RESOLVE_GROUP);
        }
    }
    if (clear) {
        // Generic clears bypass CCU. Drain the blit cache before draws, then
        // wait for completion so clear-only passes have the same visibility.
        out.event(CCU_RESOLVE_CLEAN);
        out.packet(CP_WAIT_FOR_IDLE);
    }
}

// tu6_emit_sysmem_resolves: the draws wrote the multisample backing through
// CCU. Clean it, then let the 2D engine average every sample (sample 0 for
// integer, depth and stencil) into the single-sample view.
void resolve_attachments(Writer& out, const Pass& pass, Rect r, const Resources& resources, const Flags& flags)
{
    bool any = false, depth_stencil = false;
    for (uint32_t id = 0; id <= stencil_id; ++id)
        if (const auto& att = attachment(pass, id); att && resolves(att->store)) {
            any = true;
            depth_stencil |= id >= depth_id;
        }
    if (!any)
        return;
    out.event(CCU_CLEAN_COLOR);
    if (depth_stencil)
        out.event(CCU_CLEAN_DEPTH);
    out.event(CACHE_INVALIDATE7);
    out.packet(CP_WAIT_FOR_IDLE);
    for (uint32_t id = 0; id <= stencil_id; ++id) {
        const auto& att = attachment(pass, id);
        if (!att || !resolves(att->store))
            continue;
        const auto& f = resolve_format(att->format);
        const Surface& src = att->backing;
        const Surface& dst = att->resolve;
        const bool packed = att->format == tiler::Format::Depth24Stencil8;
        const std::optional<Access> src_flags = id < stencil_id ? flags[id] : std::nullopt;
        const uint32_t src_flag_pitch = !src_flags ? 0 : (id == depth_id ? resources.depth_flags :
                                                          resources.color_flags[id])->row_pitch / 64;
        const auto dst_meta = resolve_flags(dst);
        const Pass single{.width = pass.width, .height = pass.height, .layers = pass.layers};
        const auto dst_flags = dst_meta ? flag_access(*dst_meta, single, f.bytes, id == depth_id) : std::nullopt;
        const auto ifmt = resolve_ifmt(f);
        // blit_base_format: compressed Z24S8 uses the UBWC-compatible 8:8:8:8 view.
        const auto fmt = packed && dst_flags ? FMT6_Z24_UNORM_S8_UINT_AS_R8G8B8A8 : a6xx_format(f.rb());
        const auto src_fmt = packed && src_flags ? FMT6_Z24_UNORM_S8_UINT_AS_R8G8B8A8 : a6xx_format(resolve_source(f));
        const bool yuv = fmt == FMT6_Z24_UNORM_S8_UINT_AS_R8G8B8A8;
        const bool srgb = f.numeric == tex::Numeric::Srgb;
        // fdl6_view: depth and stencil take sample 0, as does an integer format.
        const bool average = !packed && !f.integer() && !f.depth_stencil();
        const bool half = ifmt == R2D_FLOAT16 && f.numeric == tex::Numeric::Float;
        const auto type = f.numeric == tex::Numeric::Sint ? OUTPUT_IFMT_2D_SINT :
                          f.numeric == tex::Numeric::Uint || f.numeric == tex::Numeric::Stencil ?
                          OUTPUT_IFMT_2D_UINT : OUTPUT_IFMT_2D_FLOAT;
        const auto swap = [&](const Surface& surface) { return surface.tiled ? WZYX : a3xx_color_swap(f.rb_swap()); };
        out.reg(GRAS_A2D_DEST_TL(A8XX, .x = r.x, .y = r.y));
        out.reg(GRAS_A2D_DEST_BR(A8XX, .x = r.x + r.width - 1, .y = r.y + r.height - 1));
        out.reg(GRAS_A2D_SRC_XMIN(A8XX, int32_t(r.x)));
        out.reg(GRAS_A2D_SRC_XMAX(A8XX, int32_t(r.x + r.width - 1)));
        out.reg(GRAS_A2D_SRC_YMIN(A8XX, int32_t(r.y)));
        out.reg(GRAS_A2D_SRC_YMAX(A8XX, int32_t(r.y + r.height - 1)));
        out.reg(A6XX_RB_A2D_PIXEL_CNTL(.pixel_op = PIXEL_OP_DISABLED,
            .color_src_factor = FACTOR_ZERO, .color_dst_factor = FACTOR_ZERO,
            .alpha_src_factor = FACTOR_ZERO, .alpha_dst_factor = FACTOR_ZERO));
        out.reg(A6XX_RB_A2D_BLT_CNTL(.color_format = fmt, .is_src_yuv = yuv, .mask = 15, .ifmt = ifmt));
        out.reg(GRAS_A2D_BLT_CNTL(A8XX, .color_format = fmt, .is_src_yuv = yuv, .mask = 15, .ifmt = ifmt));
        out.reg(TPL1_A2D_BLT_CNTL(A8XX, .type = A6XX_TEX_2D));
        out.reg(SP_A2D_OUTPUT_INFO(A8XX, .half_precision = half, .ifmt_type = type,
            .color_format = resolve_output(fmt),
            .srgb = srgb, .mask = 15));
        out.reg(A6XX_RB_A2D_DEST_BUFFER_INFO(.color_format = fmt, .tile_mode = dst.tiled ? TILE6_3 : TILE6_LINEAR,
                                            .color_swap = swap(dst), .flags = dst_flags.has_value(), .srgb = srgb));
        out.reg(TPL1_A2D_SRC_TEXTURE_SIZE(A8XX, .width = pass.width, .height = pass.height));
        out.reg(TPL1_A2D_SRC_TEXTURE_PITCH(A8XX, .pitch = src.row_pitch));
        for (uint32_t layer = 0; layer < pass.layers && !out.full(); ++layer) {
            out.reg(TPL1_A2D_SRC_TEXTURE_INFO(A8XX, .color_format = src_fmt,
                .tile_mode = src.tiled ? TILE6_3 : TILE6_LINEAR, .color_swap = swap(src),
                .flags = src_flags.has_value(), .srgb = srgb, .samples = msaa(pass.samples),
                .samples_average = average, .unk20 = true, .unk22 = true));
            const uint64_t source = src.range.iova + src.layer_stride * layer;
            out.registers(__TPL1_A2D_SRC_TEXTURE_BASE<A8XX>({}).reg, {lo(source), hi(source)});
            const uint64_t src_flag_base = src_flags ? src_flags->base + src_flags->stride * layer : 0;
            out.registers(__TPL1_A2D_SRC_TEXTURE_FLAG_BASE<A8XX>({}).reg,
                          {lo(src_flag_base), hi(src_flag_base), src_flag_pitch});
            const uint64_t target = dst.range.iova + dst.layer_stride * layer;
            out.registers(REG_A6XX_RB_A2D_DEST_BUFFER_BASE, {lo(target), hi(target)});
            out.reg(A6XX_RB_A2D_DEST_BUFFER_PITCH(dst.row_pitch));
            set_flags(out, REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE, dst_meta, dst_flags, layer);
            out.packet(CP_BLIT, {CP_BLIT_0_OP(BLIT_OP_SCALE)});
        }
    }
    out.event(CCU_RESOLVE_CLEAN);
}

void end_pass(Writer& out)
{
    out.packet(CP_SKIP_IB2_ENABLE_GLOBAL, {0});
    out.event(CCU_CLEAN_COLOR);
    out.event(CCU_CLEAN_DEPTH);
    out.event(CACHE_CLEAN);
    out.packet(CP_WAIT_FOR_IDLE);
    out.packet(CP_EVENT_WRITE7, {CP_EVENT_WRITE7_0_EVENT(DUMMY_EVENT) |
                                 CP_EVENT_WRITE7_0_CLEAR_RENDER_RESOURCE |
                                 CP_EVENT_WRITE7_0_WRITE_DST(EV_DST_ONCHIP) |
                                 CP_EVENT_WRITE7_0_WRITE_SRC(EV_WRITE_USER_32B) |
                                 CP_EVENT_WRITE7_0_WRITE_ENABLED,
                                 resource_overflow_register, 0, 0});
}

} // namespace

PassStream build(const Pass& pass, const Resources& resources, a830::detail::WordStream& words,
                 a830::detail::StreamHooks hooks, a830::detail::WordStream* attachments)
{
    if (!tiler::plan(pass))
        return {BuildError::InvalidPass, {}};
    if (!valid_ib(resources.draw_ib))
        return {BuildError::InvalidIb, {}};

    const Rect rect = area(pass);
    if (!rect.width || !rect.height)
        return {resources.draw_ib.bytes ? BuildError::UnsupportedEmptyDraw : BuildError::None, {}};

    // A multisample backing resolves after the draws (resolve_attachments).
    // Rendering a single-sample attachment multisampled has no SYSMEM image.
    if (pass.multisampled_render_to_single_sampled)
        return {BuildError::UnsupportedResolve, {}};

    const auto carve = cache_layout(resources.gmem_capacity);
    if (!carve)
        return {BuildError::InsufficientGmem, {}};

    std::optional<lrz::Layout> lrz_layout;
    if (resources.lrz.bytes || resources.lrz.iova) {
        lrz_layout = lrz::layout(pass.width, pass.height, pass.samples, pass.layers);
        if (!lrz_layout || !pass.depth || !lrz::can_clear(*pass.depth) ||
            !valid_range(resources.lrz, 256) ||
            resources.lrz.bytes < lrz_layout->total_bytes)
            return {BuildError::InvalidSurface, {}};
    }
    Flags flags;
    const auto error = validate_surfaces(pass, resources, flags);
    if (error != BuildError::None)
        return {error, {}};

    if (resources.elide_empty_pass && !resources.draw_ib.bytes) {
        bool clears = false;
        for (uint32_t id = 0; id <= stencil_id; ++id)
            if (const auto& att = attachment(pass, id); att && (att->load == LoadAction::Clear || resolves(att->store)))
                clears = true;
        if (!clears)
            return {};
    }

    PassStream result;
    const auto limit = std::min(resources.max_ib_words, max_pm4_ib_words);
    Writer out(words, limit);
    disable_binning(out);
    if (hooks.started)
        hooks.started(hooks.context, words);
    begin_pass(out, *carve, &result);
    set_render_state(out, rect, pass, lrz_layout.has_value(), result.lrz_patches);
    clear_attachments(out, pass, rect, resources, flags);
    if (attachments) {
        const auto begin = attachments->size();
        Writer copy(*attachments, UINT32_MAX);
        set_attachments(copy, pass, resources, flags);
        out.append(attachments->words().subspan(begin));
    } else {
        set_attachments(out, pass, resources, flags);
    }
    if (lrz_layout) {
        const auto start = out.size();
        lrz::clear(out, pass, resources.lrz.iova, *lrz_layout);
        lrz::skip_when_disabled(result.lrz_patches, start, out.size());
    }
    const auto ib = resources.draw_ib;
    if (ib.bytes)
        out.packet(CP_INDIRECT_BUFFER, {lo(ib.iova), hi(ib.iova), uint32_t(ib.bytes / 4)});
    if (lrz_layout) {
        const auto start = out.size();
        lrz::flush(out, pass, resources.lrz.iova, *lrz_layout);
        lrz::skip_when_disabled(result.lrz_patches, start, out.size());
    }
    resolve_attachments(out, pass, rect, resources, flags);
    end_pass(out);

    if (out.full())
        return {BuildError::CommandTooLarge, {}};
    return result;
}

namespace {

// Both copies write one compression block of the same image: the later one reads it to keep the texels it does not write.
bool share_flag_block(const ColorCopy& a, const ColorCopy& b)
{
    if (!a.destination.flags || !b.destination.flags || a.destination.range.iova != b.destination.range.iova)
        return false;
    const auto meet = [](uint32_t a, uint32_t a_size, uint32_t b, uint32_t b_size, uint32_t block) {
        return a / block <= (b + b_size - 1) / block && b / block <= (a + a_size - 1) / block;
    };
    const auto [width, height] = flag_block(b.format->bytes);
    return meet(a.dst.x, a.dst.width, b.dst.x, b.dst.width, width) && meet(a.dst.y, a.dst.height, b.dst.y, b.dst.height, height);
}

} // namespace

CommandStream copy_colors(std::span<const ColorCopy> copies, uint32_t gmem_capacity)
{
    const auto carve = cache_layout(gmem_capacity);
    if (!carve)
        return {BuildError::InsufficientGmem, {}};
    if (copies.empty())
        return {BuildError::InvalidSurface, {}};
    for (const auto& copy : copies) {
        const auto& [source, src, destination, dst, source_width, source_height, info, after_previous] = copy;
        (void)after_previous;
        if (!info)
            return {BuildError::InvalidSurface, {}};
        const auto& format = *info;
        const bool flagged = source.flags || destination.flags;
        if (!(flagged ? tex::ubwc_transfer_format(format) : tex::lossless_2d_format(format)) ||
            !src.width || !src.height || src.width != dst.width || src.height != dst.height ||
            source_width > max_extent || source_height > max_extent ||
            src.x > source_width || src.width > source_width - src.x ||
            src.y > source_height || src.height > source_height - src.y ||
            dst.x > max_extent || dst.width > max_extent - dst.x ||
            dst.y > max_extent || dst.height > max_extent - dst.y)
            return {BuildError::InvalidSurface, {}};
        const auto valid = [&](const Surface& surface, uint32_t width, uint32_t height) {
            const Pass plane{.width = width, .height = height};
            // FDL tiles R8G8 like 1-byte pixels: 128-byte pitch, 32-row alignment (fd6_layout.c).
            const bool r8g8 = surface.tiled && format.rg8();
            if (!surface_access(surface, plane, 0, r8g8 ? 1 : format.bytes, false) ||
                surface.row_pitch < uint64_t(width) * format.bytes)
                return false;
            if (!surface.flags)
                return true;
            const auto& flags = *surface.flags;
            return surface.tiled && flags.row_pitch / 64 <= 0xff &&
                   flag_access({flags.range, flags.row_pitch, flags.layer_stride}, plane, format.bytes, false) &&
                   (flags.range.iova + flags.range.bytes <= surface.range.iova ||
                    surface.range.iova + surface.range.bytes <= flags.range.iova);
        };
        if (!valid(source, source_width, source_height) ||
            !valid(destination, dst.x + dst.width, dst.y + dst.height))
            return {BuildError::InvalidSurface, {}};
    }

    a830::detail::HeapWords words;
    Writer out(words, max_pm4_ib_words);
    disable_binning(out);
    begin_pass(out, *carve);
    size_t unordered = 0; // The first copy whose writes a later one may still find in the caches.
    for (size_t index = 0; index < copies.size(); ++index) {
        const auto& [source, src, destination, dst, source_width, source_height, info, after_previous] = copies[index];
        const auto& format = *info;
        if (index && (after_previous || std::ranges::any_of(copies.subspan(unordered, index - unordered), [&](const auto& earlier) {
                return share_flag_block(earlier, copies[index]);
            }))) {
            // tu_copy_image_to_image's staging step: publish the earlier copies' writes and
            // drop stale lines before the 2D engine reads the same memory, as a source or to
            // update part of a compression block.
            unordered = index;
            out.event(CCU_CLEAN_COLOR);
            out.event(CCU_INVALIDATE_COLOR);
            out.event(CACHE_CLEAN);
            out.event(CACHE_INVALIDATE7);
            out.packet(CP_WAIT_FOR_IDLE);
        }
        const auto ifmt = !format.integer() ? R2D_UNORM8 :
            format.bytes == format.channels ? R2D_INT8 :
            format.bytes == 2 * format.channels ? R2D_INT16 : R2D_INT32;
        const auto type = format.numeric == tex::Numeric::Sint ? OUTPUT_IFMT_2D_SINT :
                          format.integer() ? OUTPUT_IFMT_2D_UINT : OUTPUT_IFMT_2D_FLOAT;
        const auto fmt = a6xx_format(format.hw_format);
        const auto swap = [&](const Surface& surface) { return surface.tiled ? WZYX : a3xx_color_swap(format.swap); };
        out.reg(GRAS_A2D_DEST_TL(A8XX, .x = dst.x, .y = dst.y));
        out.reg(GRAS_A2D_DEST_BR(A8XX, .x = dst.x + dst.width - 1, .y = dst.y + dst.height - 1));
        out.reg(GRAS_A2D_SRC_XMIN(A8XX, int32_t(src.x)));
        out.reg(GRAS_A2D_SRC_XMAX(A8XX, int32_t(src.x + src.width - 1)));
        out.reg(GRAS_A2D_SRC_YMIN(A8XX, int32_t(src.y)));
        out.reg(GRAS_A2D_SRC_YMAX(A8XX, int32_t(src.y + src.height - 1)));
        out.reg(A6XX_RB_A2D_PIXEL_CNTL(.pixel_op = PIXEL_OP_DISABLED));
        out.reg(A6XX_RB_A2D_BLT_CNTL(.color_format = fmt, .mask = 15, .ifmt = ifmt));
        out.reg(GRAS_A2D_BLT_CNTL(A8XX, .color_format = fmt, .mask = 15, .ifmt = ifmt));
        out.reg(TPL1_A2D_BLT_CNTL(A8XX, .type = A6XX_TEX_2D));
        out.reg(SP_A2D_OUTPUT_INFO(A8XX, .ifmt_type = type, .color_format = fmt, .mask = 15));
        out.reg(TPL1_A2D_SRC_TEXTURE_INFO(A8XX, .color_format = fmt,
            .tile_mode = source.tiled ? TILE6_3 : TILE6_LINEAR, .color_swap = swap(source),
            .flags = source.flags.has_value(), .unk20 = true, .unk22 = true));
        out.reg(TPL1_A2D_SRC_TEXTURE_SIZE(A8XX, .width = source_width, .height = source_height));
        out.registers(__TPL1_A2D_SRC_TEXTURE_BASE<A8XX>({}).reg, {lo(source.range.iova), hi(source.range.iova)});
        out.reg(TPL1_A2D_SRC_TEXTURE_PITCH(A8XX, .pitch = source.row_pitch));
        out.reg(A6XX_RB_A2D_DEST_BUFFER_INFO(.color_format = fmt,
            .tile_mode = destination.tiled ? TILE6_3 : TILE6_LINEAR, .color_swap = swap(destination),
            .flags = destination.flags.has_value()));
        out.registers(REG_A6XX_RB_A2D_DEST_BUFFER_BASE, {lo(destination.range.iova), hi(destination.range.iova)});
        out.reg(A6XX_RB_A2D_DEST_BUFFER_PITCH(destination.row_pitch));
        const auto flags = [&](uint32_t reg, const Surface& surface) {
            const auto meta = surface.flags.value_or(tiler::FlagSurface{});
            out.registers(reg, {lo(meta.range.iova), hi(meta.range.iova), meta.row_pitch / 64});
        };
        flags(__TPL1_A2D_SRC_TEXTURE_FLAG_BASE<A8XX>({}).reg, source);
        flags(REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE, destination);
        out.packet(CP_BLIT, {CP_BLIT_0_OP(BLIT_OP_SCALE)});
        out.event(CCU_RESOLVE_CLEAN);
    }
    end_pass(out);
    if (out.full())
        return {BuildError::CommandTooLarge, {}};
    return {BuildError::None, words.take()};
}

std::vector<CommandStream> copy_linear(const LinearCopy& copy, uint32_t gmem_capacity)
{
    std::vector<CommandStream> streams;
    const auto refuse = [&](BuildError error) {
        streams.assign(1, CommandStream{error, {}});
        return streams;
    };
    const auto carve = cache_layout(gmem_capacity);
    if (!carve)
        return refuse(BuildError::InsufficientGmem);
    if (!copy.width_bytes || !copy.height)
        return refuse(BuildError::InvalidSurface);
    // Both sides must hold every byte of the rectangle, and nothing more is touched.
    const auto covered = [&](GpuRange range, uint32_t pitch) {
        const uint64_t last = uint64_t(copy.y + copy.height - 1) * pitch + copy.x_bytes + copy.width_bytes;
        return range.iova && range.iova < va_limit && range.bytes <= va_limit - range.iova &&
               (copy.height == 1 || pitch >= copy.x_bytes + copy.width_bytes) && last <= range.bytes;
    };
    if (!covered(copy.source, copy.source_pitch) || !covered(copy.destination, copy.destination_pitch) ||
        (copy.source.iova < copy.destination.iova + copy.destination.bytes &&
         copy.destination.iova < copy.source.iova + copy.source.bytes))
        return refuse(BuildError::InvalidSurface);

    // The widest raw element that divides every address and length (tu copy_format by cpp).
    const bool whole = copy.source.iova % 64 == 0 && copy.destination.iova % 64 == 0 &&
                       copy.source_pitch % 64 == 0 && copy.destination_pitch % 64 == 0;
    uint64_t bits = copy.source.iova | copy.destination.iova | copy.x_bytes | copy.width_bytes | 16;
    if (copy.y + copy.height > 1)
        bits |= copy.source_pitch | copy.destination_pitch;
    const uint32_t element = uint32_t(bits & (~bits + 1));
    const auto& format = tex::format_info(element == 1 ? tex::Format::r8_uint : element == 2 ? tex::Format::r16_uint :
                                          element == 4 ? tex::Format::r32_uint : element == 8 ? tex::Format::rg32_uint :
                                          tex::Format::rgba32_uint);
    const auto ifmt = element == 1 ? R2D_INT8 : element == 2 ? R2D_INT16 : R2D_INT32;
    const auto fmt = a6xx_format(format.hw_format);
    const auto swap = a3xx_color_swap(format.swap);
    // A blit addresses at most max_extent elements per axis, from a 64-byte aligned base.
    const uint32_t strip_bytes = (max_extent - 64 / element) * element;
    const uint32_t rows_per_blit = whole ? max_extent : 1;
    constexpr size_t blits_per_stream = 4096;

    a830::detail::HeapWords words;
    std::optional<Writer> out;
    size_t blits = 0;
    const auto open = [&] {
        out.emplace(words, max_pm4_ib_words);
        disable_binning(*out);
        begin_pass(*out, *carve);
        out->reg(A6XX_RB_A2D_PIXEL_CNTL(.pixel_op = PIXEL_OP_DISABLED));
        out->reg(A6XX_RB_A2D_BLT_CNTL(.color_format = fmt, .mask = 15, .ifmt = ifmt));
        out->reg(GRAS_A2D_BLT_CNTL(A8XX, .color_format = fmt, .mask = 15, .ifmt = ifmt));
        out->reg(TPL1_A2D_BLT_CNTL(A8XX, .type = A6XX_TEX_2D));
        out->reg(SP_A2D_OUTPUT_INFO(A8XX, .ifmt_type = OUTPUT_IFMT_2D_UINT, .color_format = fmt, .mask = 15));
        out->reg(TPL1_A2D_SRC_TEXTURE_INFO(A8XX, .color_format = fmt, .tile_mode = TILE6_LINEAR, .color_swap = swap,
                                           .unk20 = true, .unk22 = true));
        out->reg(A6XX_RB_A2D_DEST_BUFFER_INFO(.color_format = fmt, .tile_mode = TILE6_LINEAR, .color_swap = swap));
        out->registers(__TPL1_A2D_SRC_TEXTURE_FLAG_BASE<A8XX>({}).reg, {0, 0, 0});
        out->registers(REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE, {0, 0, 0});
    };
    const auto close = [&] {
        out->event(CCU_RESOLVE_CLEAN);
        end_pass(*out);
        const bool full = out->full();
        out.reset();
        streams.push_back({BuildError::None, words.take()});
        blits = 0;
        return !full;
    };
    for (uint32_t row = 0; row < copy.height; row += rows_per_blit) {
        const uint32_t rows = std::min(rows_per_blit, copy.height - row);
        for (uint32_t done = 0; done < copy.width_bytes; done += strip_bytes) {
            const uint32_t bytes = std::min(strip_bytes, copy.width_bytes - done);
            const uint64_t offset_bytes = copy.x_bytes + done;
            const uint32_t columns = bytes / element;
            // Each side's rows start at a 64-byte boundary; the column keeps the remainder.
            const auto side = [&](GpuRange range, uint32_t pitch) {
                const uint64_t start = range.iova + uint64_t(copy.y + row) * pitch + offset_bytes;
                const uint32_t x = uint32_t(start % 64) / element;
                const uint32_t line = whole ? pitch : uint32_t((uint64_t(x + columns) * element + 63) & ~uint64_t(63));
                return std::tuple{start - start % 64, x, line};
            };
            const auto [src, sx, src_pitch] = side(copy.source, copy.source_pitch);
            const auto [dst, dx, dst_pitch] = side(copy.destination, copy.destination_pitch);
            if (!out)
                open();
            out->reg(GRAS_A2D_DEST_TL(A8XX, .x = dx, .y = 0));
            out->reg(GRAS_A2D_DEST_BR(A8XX, .x = dx + columns - 1, .y = rows - 1));
            out->reg(GRAS_A2D_SRC_XMIN(A8XX, int32_t(sx)));
            out->reg(GRAS_A2D_SRC_XMAX(A8XX, int32_t(sx + columns - 1)));
            out->reg(GRAS_A2D_SRC_YMIN(A8XX, 0));
            out->reg(GRAS_A2D_SRC_YMAX(A8XX, int32_t(rows - 1)));
            out->reg(TPL1_A2D_SRC_TEXTURE_SIZE(A8XX, .width = sx + columns, .height = rows));
            out->registers(__TPL1_A2D_SRC_TEXTURE_BASE<A8XX>({}).reg, {lo(src), hi(src)});
            out->reg(TPL1_A2D_SRC_TEXTURE_PITCH(A8XX, .pitch = src_pitch));
            out->registers(REG_A6XX_RB_A2D_DEST_BUFFER_BASE, {lo(dst), hi(dst)});
            out->reg(A6XX_RB_A2D_DEST_BUFFER_PITCH(dst_pitch));
            out->packet(CP_BLIT, {CP_BLIT_0_OP(BLIT_OP_SCALE)});
            if (++blits == blits_per_stream && !close())
                return refuse(BuildError::CommandTooLarge);
        }
    }
    if (out && !close())
        return refuse(BuildError::CommandTooLarge);
    return streams;
}

} // namespace piano::a830::sysmem
