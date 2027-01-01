/* SPDX-License-Identifier: MIT */
#include "DirectGraphicsPipeline.hpp"
#include "../PacketWriter.hpp"
#include "../StateBlock.hpp"
#include "DirectGraphicsCompiler.h"
#include "AdrenoPM4.h"
#include "../piano_a830_direct.hpp"
#include "../render/DirectBrspAblation.h"
#include "../render/DirectRuntimeTrace.hpp"

#include <algorithm>
#include <bit>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>

#include "util/macros.h"
#include "fd6_hw.h"
#include "freedreno_dev_info.h"
#include "ir3/ir3_shader.h"

struct fd_reg_pair {
    uint32_t reg;
    uint64_t value;
    bool is_address;
};

#define TU_CS_H
#include "a6xx-pack.xml.h"
#undef TU_CS_H

namespace piano::a830::gfx {
namespace {

constexpr uint64_t address_limit = uint64_t{1} << 48;
constexpr uint32_t unused = 0xfc;
constexpr unsigned heap_stride = sizeof(tex::TextureDescriptor);

struct Stage {
    // Only textured pipelines need to retain the linked SPIR-V pair.
    std::vector<uint32_t> words;
    std::vector<gfx_air_spec> specs;
    std::string entry;
    uint32_t force_sample_shading = 0;
    gfx_air_stage compiler_input() const
    {
        return {.words = words.data(), .word_count = words.size(), .entry = entry.c_str(),
                .resources = resources.data(), .resource_count = resources.size(),
                .spec = specs.data(), .spec_count = specs.size(), .writes = writes,
                .force_sample_shading = force_sample_shading, .amplification = amplification,
                .no_memory_writes = no_memory_writes, .second_output = second_output,
                .negative_one_to_one = negative_one_to_one, .patch_type = patch_type,
                .control_points = control_points, .push_base = push_base,
                .tail_buffers = tail_buffers,
                .imageblock_bytes = imageblock_bytes, .imageblock_alignment = imageblock_alignment,
                .extended = {extended[0], extended[1], extended[2], extended[3],
                             extended[4], extended[5], extended[6], extended[7]},
                .export_flags = export_flags};
    }

    std::vector<gfx_air_resource> resources;
    std::vector<gfx_air_word> push, arguments;
    std::vector<uint8_t> blob;
    std::array<uint32_t, GFX_VERTEX_ATTRIBUTES> attributes{};
    uint32_t bindings = 0, writes = 0, descriptors = 0;
    StageSlots slots;
    // The count of an amplified pipeline, each amplification a draw of its own; zero: an ordinary one.
    uint32_t amplification = 0;
    uint32_t no_memory_writes = 0;
    uint32_t second_output = 0;
    uint32_t negative_one_to_one = 0;
    uint32_t patch_type = 0, control_points = 0, push_base = 0, tail_buffers = 0;
    uint32_t float_attributes = 0;
    uint32_t imageblock_bytes = 0, imageblock_alignment = 0;
    std::array<gfx_extended_output, GFX_COLOR_SLOTS> extended{};
    uint32_t export_flags = 0;
};
using Stages = std::array<Stage, GFX_STAGE_COUNT>;

// What prepare() reads for this stage: the slots its resources and its words name.
StageSlots stage_slots(const Stage& stage)
{
    StageSlots slots{.buffers = stage.bindings};
    const auto add = [](uint32_t& mask, uint32_t slot, uint32_t count) {
        if (slot < count)
            mask |= 1u << slot;
    };
    for (const auto* words : {&stage.push, &stage.arguments})
        for (const auto& word : *words) {
            switch (word.kind) {
            case GFX_GUEST_BASE: add(slots.buffers, word.slot, GFX_BUFFER_SLOTS); break;
            case GFX_SAMPLER_WORD: add(slots.samplers, word.slot, GFX_SAMPLER_SLOTS); break;
            case GFX_VERTEX_STRIDE: add(slots.vertex_strides, word.slot, GFX_BUFFER_SLOTS); break;
            case GFX_TEXTURE_LEVELS: case GFX_TEXTURE_ALPHA: case GFX_TEXTURE_SWIZZLE: case GFX_TEXTURE_FORMAT:
            case GFX_TEXTURE_INTEGER_CHANNELS: add(slots.textures, word.slot, GFX_TEXTURE_SLOTS); break;
            }
        }
    for (const auto& resource : stage.resources) {
        const bool storage = resource.kind == GFX_STORAGE_IMAGE || resource.kind == GFX_STORAGE_IMAGE_WRITE;
        if (storage || resource.kind == GFX_TEXTURE || resource.kind == GFX_COMBINED)
            add(slots.textures, resource.texture, GFX_TEXTURE_SLOTS);
        if (storage)
            add(slots.storage_textures, resource.texture, GFX_TEXTURE_SLOTS);
        if (resource.kind == GFX_SAMPLER || resource.kind == GFX_COMBINED)
            add(slots.samplers, resource.sampler, GFX_SAMPLER_SLOTS);
    }
    return slots;
}

gfx_stage stage_index(Program program)
{
    switch (program) {
    case Program::Fragment: return GFX_FRAGMENT;
    case Program::PatchVertex: return GFX_PATCH_VERTEX;
    case Program::Hull: return GFX_HULL;
    default: return GFX_VERTEX;
    }
}

std::vector<render::TraceConstant> trace_constants(std::span<const FunctionConstant> input)
{
    using render::TraceScalar;
    std::vector<render::TraceConstant> result;
    result.reserve(input.size());
    for (const auto& source : input) {
        render::TraceConstant constant{.index = source.index,
            .width = uint8_t(source.bytes.size()), .value = 0, .name = std::string(source.name)};
        const uint32_t type = source.metal_data_type;
        auto lanes = [&](uint32_t first, TraceScalar scalar, uint8_t width) {
            constant.type = scalar;
            constant.width = width;
            constant.components = uint8_t(type - first + 1);
        };
        if (type >= 3 && type <= 6) lanes(3, TraceScalar::floating, 4);
        else if (type >= 16 && type <= 19) lanes(16, TraceScalar::floating, 2);
        else if (type >= 29 && type <= 32) lanes(29, TraceScalar::signed_int, 4);
        else if (type >= 33 && type <= 36) lanes(33, TraceScalar::unsigned_int, 4);
        else if (type >= 37 && type <= 40) lanes(37, TraceScalar::signed_int, 2);
        else if (type >= 41 && type <= 44) lanes(41, TraceScalar::unsigned_int, 2);
        else if (type >= 45 && type <= 48) lanes(45, TraceScalar::signed_int, 1);
        else if (type >= 49 && type <= 52) lanes(49, TraceScalar::unsigned_int, 1);
        else if (type >= 53 && type <= 56) lanes(53, TraceScalar::boolean, 1);
        else if (type >= 81 && type <= 84) lanes(81, TraceScalar::signed_int, 8);
        else if (type >= 85 && type <= 88) lanes(85, TraceScalar::unsigned_int, 8);
        else if (type >= 121 && type <= 124) lanes(121, TraceScalar::floating, 2);
        if (source.bytes.size() == size_t(constant.width) * constant.components && constant.width <= 8)
            constant.bytes.assign(source.bytes.begin(), source.bytes.end());
        else
            constant.components = 1;
        std::memcpy(&constant.value, source.bytes.data(), std::min<size_t>(source.bytes.size(), sizeof(constant.value)));
        result.push_back(std::move(constant));
    }
    return result;
}

Interpolation varying_interpolation(const ir3_shader_variant& shader, uint8_t slot, bool fragment, bool flat)
{
    Interpolation fallback = flat ? Interpolation::flat : Interpolation::perspective;
    const nir_shader* nir = shader.shader ? shader.shader->nir : nullptr;
    if (!nir)
        return fallback;
    const nir_variable* found = nullptr;
    if (fragment) {
        nir_foreach_shader_in_variable(var, nir)
            if (var->data.location == slot) { found = var; break; }
    } else {
        nir_foreach_shader_out_variable(var, nir)
            if (var->data.location == slot) { found = var; break; }
    }
    if (!found)
        return fallback;
    if (found->data.interpolation == INTERP_MODE_FLAT)
        return Interpolation::flat;
    if (found->data.interpolation == INTERP_MODE_NOPERSPECTIVE)
        return Interpolation::no_perspective;
    return Interpolation::perspective;
}

struct NativeDeleter {
    void operator()(gfx_native* native) const { gfx_free_native(native); }
};

struct Writer : detail::PacketWriter {
    explicit Writer(detail::PacketWriter out) : detail::PacketWriter(out) {}

    void reg(fd_reg_pair pair)
    {
        const std::array data{uint32_t(pair.value), uint32_t(pair.value >> 32)};
        registers(pair.reg, std::span(data).first(pair.is_address ? 2 : 1));
    }
};

// The writer of the fixed state (fixed_state): it leaves the addresses out and names their places.
struct FixedWriter : Writer {
    explicit FixedWriter(detail::StateBlockWriter& block) : Writer(block.packets()), block(block) {}
    void address(fd_reg_pair pair, StateAddress source) { block.address(pair.reg, uint8_t(source)); }

    detail::StateBlockWriter& block;
};

void require_range(GpuRange range, uint64_t used, unsigned alignment, const char* name)
{
    if (!used)
        return;
    if (!range.iova || range.iova % alignment || range.iova >= address_limit ||
        range.bytes < used || range.bytes > address_limit - range.iova)
        throw std::invalid_argument(std::string("invalid resident graphics ") + name);
}

bool overlaps(GpuRange a, GpuRange b)
{
    return a.bytes && b.bytes && a.iova < b.iova + b.bytes && b.iova < a.iova + a.bytes;
}

uint32_t private_per_item(const ir3_shader_variant& shader)
{
    return shader.pvtmem_size ? std::bit_ceil(align(shader.pvtmem_size, 512)) : 0;
}

uint64_t private_per_sp(const ir3_shader_variant& shader, const struct fd_dev_info& info)
{
    return align64(uint64_t(private_per_item(shader)) * info.fibers_per_sp, 4096);
}

uint64_t private_total(const ir3_shader_variant& shader, const struct fd_dev_info& info)
{
    return private_per_sp(shader, info) * info.num_sp_cores;
}

void validate_variant(const ir3_shader_variant& shader, const struct fd_dev_info& info,
                      unsigned input_count = 0)
{
    if (!shader.bin || !shader.info.size || shader.info.size % 128 ||
        !shader.instrlen || uint64_t(shader.instrlen) * 128 > shader.info.size ||
        shader.info.max_reg >= 63 || shader.info.max_half_reg >= 63 ||
        ir3_shader_branchstack_hw(&shader) >= 128 || shader.constlen >= 1024 ||
        shader.constlen % 4 ||
        private_per_item(shader) >= 128 * 1024 || private_per_sp(shader, info) >= (1u << 30))
        throw std::runtime_error("ir3 produced unrepresentable graphics program state");

    const auto& cs = *ir3_const_state(&shader);
    // ir3 counts non-bindless textures in num_samp and marks subpass loads
    // as framebuffer fetches. Direct supplies that state for reflected inputs.
    if (cs.num_driver_params || cs.driver_params_ubo.size ||
        shader.bindless_ubo || ir3_shader_num_uavs(&shader) ||
        unsigned(shader.num_samp) > input_count || shader.stream_output.num_outputs ||
        shader.multi_pos_output || shader.color0_mrt ||
        (shader.type == MESA_SHADER_FRAGMENT && shader.fs.uses_fbfetch_output && !input_count) ||
        (shader.type == MESA_SHADER_VERTEX && shader.attr_in > GFX_VERTEX_ATTRIBUTES))
        throw std::runtime_error("ir3 requires state outside the direct VS/FS interface");
    if (cs.consts_ubo.idx >= 0 &&
        (!shader.constant_data_size || shader.info.constant_data_offset % 16 ||
         uint64_t(shader.info.constant_data_offset) + align(shader.constant_data_size, 16) >
             shader.info.size || align(shader.constant_data_size, 16) / 16 >= 16384))
        throw std::runtime_error("ir3 constant data is outside the shader upload");
}

void add_link(ir3_shader_linkage& link, uint8_t slot, uint32_t reg, uint8_t mask)
{
    if (link.cnt >= 31 || unsigned(link.max_loc) + std::bit_width(unsigned(mask)) > 128)
        throw std::runtime_error("VS outputs exceed the Gen8 VPC map");
    ir3_link_add(&link, slot, reg, mask, link.max_loc);
}

struct LinkedPass {
    Linkage layout;
    std::array<uint32_t, 4> transfer{};
    uint8_t clip0 = 0xff, clip1 = 0xff, primid = 0xff, viewid = 0xff;
    uint8_t layer = 0xff, viewport = 0xff, shading_rate = 0xff;
};

LinkedPass link_pass(const ir3_shader_variant& vs, const ir3_shader_variant* fs, bool rasterizes,
                     bool point_coord_lower_left = false)
{
    LinkedPass result;
    auto& out = result.layout;
    ir3_shader_linkage link{};
    link.clip0_loc = link.clip1_loc = link.primid_loc = link.viewid_loc = 0xff;

    if (fs) {
        if (fs->total_in > 128)
            throw std::runtime_error("fragment inputs exceed the Gen8 VPC map");
        unsigned entries = 0;
        for (int i = ir3_next_varying(fs, -1); i < fs->inputs_count; i = ir3_next_varying(fs, i)) {
            const auto& input = fs->inputs[i];
            if (input.inloc >= fs->total_in)
                continue;
            const unsigned components = std::bit_width(unsigned(input.compmask));
            if (!components || input.inloc + components > 128)
                throw std::runtime_error("fragment varying has an invalid VPC range");
            const int output = ir3_find_output(&vs, gl_varying_slot(input.slot));
            out.inputs.push_back({input.slot, input.regid, input.compmask, input.inloc,
                                  varying_interpolation(*fs, input.slot, true, input.flat)});
            if (output < 0 && input.slot >= VARYING_SLOT_VAR0)
                throw std::runtime_error("fragment varying has no vertex producer");
            entries += output >= 0;
            if (entries >= 31)
                throw std::runtime_error("fragment varyings leave no VPC position slot");

            unsigned packed = input.inloc;
            for (unsigned c = 0; c < components; ++c) {
                const unsigned loc = input.inloc + c;
                result.transfer[loc / 32] |= 1u << (loc % 32);
                if (!(input.compmask & (1u << c)))
                    continue;
                unsigned interp = input.flat ? INTERP_FLAT : INTERP_SMOOTH;
                unsigned repl = PS_REPL_NONE;
                if (input.slot == VARYING_SLOT_PNTC) {
                    interp = c == 2 ? INTERP_ZERO : c == 3 ? INTERP_ONE : INTERP_SMOOTH;
                    repl = c == 0 ? PS_REPL_S : c != 1 ? PS_REPL_NONE
                         : point_coord_lower_left ? PS_REPL_ONE_MINUS_T : PS_REPL_T;
                } else if (input.slot == VARYING_SLOT_LAYER || input.slot == VARYING_SLOT_VIEWPORT) {
                    interp = output < 0 ? INTERP_ZERO : INTERP_FLAT;
                }
                out.interpolation[packed / 16] |= interp << ((packed % 16) * 2);
                out.replacement[packed / 16] |= repl << ((packed % 16) * 2);
                ++packed;
            }
        }

        ir3_link_shaders(&link, &vs, fs, true);
        out.fragment_components = fs->total_in;
    }

    auto append = [&](gl_varying_slot slot, uint8_t& location, unsigned mask) {
        const uint32_t reg = ir3_find_output_regid(&vs, slot);
        if (reg != unused && mask) {
            location = link.max_loc;
            add_link(link, slot, reg, mask);
        }
    };

    append(VARYING_SLOT_LAYER, result.layer, 1);
    append(VARYING_SLOT_VIEWPORT, result.viewport, 1);
    append(VARYING_SLOT_PRIMITIVE_SHADING_RATE, result.shading_rate, 1);
    append(VARYING_SLOT_POS, out.position, 15);
    append(VARYING_SLOT_PSIZ, out.point_size, 1);
    if (out.position == 0xff && rasterizes)
        throw std::runtime_error("vertex program has no position export");
    const uint8_t clip = vs.clip_mask | vs.cull_mask;
    if (link.clip0_loc == 0xff)
        append(VARYING_SLOT_CLIP_DIST0, link.clip0_loc, clip & 15);
    if (link.clip1_loc == 0xff)
        append(VARYING_SLOT_CLIP_DIST1, link.clip1_loc, clip >> 4);

    // A vertex function that exports nothing. "The GPU hangs on some models when there are no outputs":
    // Turnip's tu6_emit_vpc hands on one unread component.
    if (!link.cnt)
        add_link(link, 0, 0, 1);

    result.clip0 = link.clip0_loc;
    result.clip1 = link.clip1_loc;
    result.primid = link.primid_loc;
    result.viewid = link.viewid_loc;
    out.stride = link.max_loc;
    for (unsigned i = 0; i < link.cnt; ++i) {
        const auto& v = link.var[i];
        out.outputs.push_back({v.slot, v.regid, v.compmask, v.loc,
                               varying_interpolation(vs, v.slot, false, false)});
    }
    return result;
}

void vertex_fetch(Writer& w, const ir3_shader_variant& vs)
{
    const uint32_t vertex = ir3_find_sysval_regid(&vs, SYSTEM_VALUE_VERTEX_ID);
    const uint32_t instance = ir3_find_sysval_regid(&vs, SYSTEM_VALUE_INSTANCE_ID);
    const uint32_t view = ir3_find_sysval_regid(&vs, SYSTEM_VALUE_VIEW_INDEX);
    const uint32_t primitive = ir3_find_sysval_regid(&vs, SYSTEM_VALUE_PRIMITIVE_ID);
    w.reg(A6XX_VFD_MODE_CNTL(.vertex = true, .instance = true));
    w.reg(A6XX_VFD_CNTL_0(.fetch_cnt = vs.attr_in, .decode_cnt = vs.attr_in));
    w.reg(PC_VS_INPUT_CNTL(A8XX, .instr_cnt = vs.attr_in,
                           .sideband_cnt = unsigned(vertex != unused) + unsigned(instance != unused) +
                                           unsigned(view != unused)));
    w.reg(A6XX_VFD_CNTL_1(.regid4vtx = vertex, .regid4inst = instance,
                          .regid4primid = primitive, .regid4viewid = view));

    std::array<uint32_t, GFX_VERTEX_ATTRIBUTES> dest;
    dest.fill(A6XX_VFD_DEST_CNTL_INSTR(0, .regid = unused).value);
    for (unsigned i = 0; i < vs.inputs_count; ++i) {
        const auto& input = vs.inputs[i];
        if (!input.sysval && input.compmask && input.regid != unused) {
            const unsigned index = input.slot - VERT_ATTRIB_GENERIC0;
            if (index >= vs.attr_in)
                throw std::runtime_error("ir3 vertex input is outside the VFD map");
            dest[index] = A6XX_VFD_DEST_CNTL_INSTR(0, .writemask = input.compmask,
                                                     .regid = input.regid).value;
        }
    }
    if (vs.attr_in)
        w.registers(REG_A6XX_VFD_DEST_CNTL_INSTR(0), std::span(dest).first(vs.attr_in));
}

// Gen8 VPC linkage from Mesa tu6_emit_vpc. The complete maps clear stale
// interpolation and export state when switching from rendering to binning. `vs` is the
// last geometry stage: the vertex function, as the hardware's vertex or domain stage.
void vertex_link(Writer& w, const ir3_shader_variant& vs, const LinkedPass& linked)
{
    const bool domain = vs.type == MESA_SHADER_TESS_EVAL;
    const auto& link = linked.layout;
    std::array<uint32_t, 16> outputs{};
    std::array<uint32_t, 8> destinations{};
    for (unsigned i = 0; i < link.outputs.size(); ++i) {
        const auto& v = link.outputs[i];
        const uint32_t output = A6XX_SP_VS_OUTPUT_REG_A_REGID(v.regid) |
                                A6XX_SP_VS_OUTPUT_REG_A_COMPMASK(v.components);
        outputs[i / 2] |= output << ((i % 2) * 16);
        destinations[i / 4] |= A6XX_SP_VS_VPC_DEST_REG_OUTLOC0(v.location) << ((i % 4) * 8);
    }
    // The two stages' output words have one layout (a6xx_sp_xs_output_reg, a6xx_sp_xs_vpc_dst_reg).
    w.registers(domain ? REG_A6XX_SP_DS_OUTPUT_REG(0) : REG_A6XX_SP_VS_OUTPUT_REG(0), outputs);
    w.registers(domain ? REG_A6XX_SP_DS_VPC_DEST_REG(0) : REG_A6XX_SP_VS_VPC_DEST_REG(0), destinations);
    w.registers(VPC_VARYING_INTERP_MODE_MODE(A8XX, 0).reg, link.interpolation);
    w.registers(VPC_VARYING_REPLACE_MODE_MODE(A8XX, 0).reg, link.replacement);
    auto disable = linked.transfer;
    for (uint32_t& word : disable)
        word = ~word;
    w.registers(VPC_VARYING_LM_TRANSFER_CNTL_DISABLE(A8XX, 0).reg, disable);

    const uint32_t clip = vs.clip_mask | vs.cull_mask;
    if (domain) {
        w.reg(A6XX_SP_DS_OUTPUT_CNTL(.out = uint32_t(link.outputs.size())));
        w.reg(VPC_DS_CNTL(A8XX, .stride_in_vpc = link.stride, .positionloc = link.position,
                         .psizeloc = link.point_size));
        w.reg(PC_VS_CNTL(A8XX, 0));
        w.reg(PC_DS_CNTL(A8XX, .stride_in_vpc = link.stride, .psize = link.point_size != 0xff,
                        .layer = linked.layer != 0xff, .view = linked.viewport != 0xff,
                        .primitive_id = ir3_find_sysval_regid(&vs, SYSTEM_VALUE_PRIMITIVE_ID) != unused,
                        .clip_mask = clip, .shadingrate = linked.shading_rate != 0xff));
        w.reg(VPC_DS_CLIP_CULL_CNTL(A8XX, .clip_mask = clip, .clip_dist_03_loc = linked.clip0,
                                    .clip_dist_47_loc = linked.clip1));
        w.reg(GRAS_CL_DS_CLIP_CULL_DISTANCE(A8XX, .clip_mask = vs.clip_mask, .cull_mask = vs.cull_mask));
        w.reg(VPC_DS_SIV_CNTL(A8XX, .layerloc = linked.layer, .viewloc = linked.viewport,
                              .shadingrateloc = linked.shading_rate));
        w.reg(GRAS_SU_DS_SIV_CNTL(A8XX, .writes_layer = linked.layer != 0xff,
                                  .writes_view = linked.viewport != 0xff));
    } else {
        w.reg(A6XX_SP_VS_OUTPUT_CNTL(.out = uint32_t(link.outputs.size())));
        w.reg(VPC_VS_CNTL(A8XX, .stride_in_vpc = link.stride, .positionloc = link.position,
                         .psizeloc = link.point_size));
        w.reg(PC_VS_CNTL(A8XX, .stride_in_vpc = link.stride, .psize = link.point_size != 0xff,
                        .layer = linked.layer != 0xff, .view = linked.viewport != 0xff,
                        .clip_mask = clip, .shadingrate = linked.shading_rate != 0xff));
        w.reg(VPC_VS_CLIP_CULL_CNTL(A8XX, .clip_mask = clip, .clip_dist_03_loc = linked.clip0,
                                    .clip_dist_47_loc = linked.clip1));
        w.reg(GRAS_CL_VS_CLIP_CULL_DISTANCE(A8XX, .clip_mask = vs.clip_mask, .cull_mask = vs.cull_mask));
        w.reg(VPC_VS_SIV_CNTL(A8XX, .layerloc = linked.layer, .viewloc = linked.viewport,
                              .shadingrateloc = linked.shading_rate));
        w.reg(GRAS_SU_VS_SIV_CNTL(A8XX, .writes_layer = linked.layer != 0xff,
                                  .writes_view = linked.viewport != 0xff));
    }
    w.reg(VPC_PS_CNTL(A8XX, .numnonposvar = link.fragment_components,
                     .primidloc = linked.primid, .varying = link.fragment_components != 0,
                     .viewidloc = linked.viewid));
}

uint32_t stage_config(const ir3_shader_variant& shader)
{
    return A6XX_SP_VS_CONFIG_ENABLED |
           (shader.bindless_tex ? A6XX_SP_VS_CONFIG_BINDLESS_TEX : 0) |
           (shader.bindless_samp ? A6XX_SP_VS_CONFIG_BINDLESS_SAMP : 0) |
           // Storage textures: ir3's bindless image loads and stores (Turnip sp_xs_config,
           // tu_pipeline.cc:343-356). No non-bindless UAV reaches here (check_shader).
           (shader.bindless_ibo ? A6XX_SP_VS_CONFIG_BINDLESS_UAV : 0) |
           A6XX_SP_VS_CONFIG_NTEX(shader.num_samp) | A6XX_SP_VS_CONFIG_NSAMP(shader.num_samp);
}

// The stage reads its bindless descriptor heap: textures, samplers or storage textures.
bool uses_heap(const ir3_shader_variant& shader)
{
    return shader.bindless_tex || shader.bindless_samp || shader.bindless_ibo;
}

bool writes_textures(const std::vector<gfx_air_resource>& resources)
{
    return std::ranges::any_of(resources, [](const auto& r) { return r.kind == GFX_STORAGE_IMAGE_WRITE; });
}

a6xx_threadsize wave(const ir3_shader_variant& shader)
{
    return shader.info.double_threadsize ? THREAD128 : THREAD64;
}

void shader_state(FixedWriter& w, const ir3_shader_variant& shader,
                  const struct fd_dev_info& info, StateAddress binary, StateAddress private_memory)
{
    const unsigned full = shader.info.max_reg + 1, half = shader.info.max_half_reg + 1;
    const unsigned branch = ir3_shader_branchstack_hw(&shader);
    const auto scratch = [&](fd_reg_pair base) {
        if (shader.pvtmem_size)
            w.address(base, private_memory);
        else
            w.reg(base);
    };
    const unsigned per_item = private_per_item(shader), per_sp = private_per_sp(shader, info);

    // Gen8 fetches instructions from these uploaded objects on demand.
    // BASE, INSTR_SIZE and PROGRAM_COUNTER_OFFSET are Mesa's XML names.
    // Turnip's tu6_emit_xs, whose hull and domain stages differ from each other in the registers' names.
#define TESSELLATION_STAGE(S) \
    w.reg(A6XX_SP_##S##_CONFIG(.dword = stage_config(shader))); \
    w.reg(SP_##S##_CONST_CONFIG(A8XX, .constlen = shader.constlen, .enabled = true)); \
    w.reg(A6XX_SP_##S##_CNTL_0(.halfregfootprint = half, .fullregfootprint = full, .branchstack = branch, \
                               .earlypreamble = shader.early_preamble)); \
    w.address(pack_A6XX_SP_##S##_BASE({}), binary); \
    w.reg(A6XX_SP_##S##_INSTR_SIZE(shader.instrlen)); \
    w.reg(A6XX_SP_##S##_PROGRAM_COUNTER_OFFSET(0)); \
    w.reg(A6XX_SP_##S##_PVT_MEM_PARAM(.memsizeperitem = per_item)); \
    scratch(pack_A6XX_SP_##S##_PVT_MEM_BASE({})); \
    w.reg(A6XX_SP_##S##_PVT_MEM_SIZE(.totalpvtmemsize = per_sp, .perwavememlayout = shader.pvtmem_per_wave)); \
    w.reg(A6XX_SP_##S##_PVT_MEM_STACK_OFFSET(.offset = per_sp)); \
    w.reg(SP_##S##_VGS_CNTL(A7XX, 0))
    if (shader.type == MESA_SHADER_TESS_CTRL) {
        TESSELLATION_STAGE(HS);
    } else if (shader.type == MESA_SHADER_TESS_EVAL) {
        TESSELLATION_STAGE(DS);
    } else if (shader.type == MESA_SHADER_VERTEX) {
        w.reg(A6XX_SP_VS_CONFIG(.dword = stage_config(shader)));
        w.reg(SP_VS_CONST_CONFIG(A8XX, .constlen = shader.constlen, .enabled = true));
        w.reg(A6XX_SP_VS_CNTL_0(.halfregfootprint = half, .fullregfootprint = full, .branchstack = branch,
                               .mergedregs = shader.mergedregs, .earlypreamble = shader.early_preamble));
        w.address(pack_A6XX_SP_VS_BASE({}), binary);
        w.reg(A6XX_SP_VS_INSTR_SIZE(shader.instrlen));
        w.reg(A6XX_SP_VS_PROGRAM_COUNTER_OFFSET(0));
        w.reg(A6XX_SP_VS_PVT_MEM_PARAM(.memsizeperitem = per_item));
        scratch(pack_A6XX_SP_VS_PVT_MEM_BASE({}));
        w.reg(A6XX_SP_VS_PVT_MEM_SIZE(.totalpvtmemsize = per_sp,
                                     .perwavememlayout = shader.pvtmem_per_wave));
        w.reg(A6XX_SP_VS_PVT_MEM_STACK_OFFSET(.offset = per_sp));
        w.reg(SP_VS_VGS_CNTL(A7XX, 0));
    } else {
        w.reg(A6XX_SP_PS_CONFIG(.dword = stage_config(shader)));
        w.reg(SP_PS_CONST_CONFIG(A8XX, .constlen = shader.constlen, .enabled = true));
        w.reg(A6XX_SP_PS_CNTL_0(.halfregfootprint = half, .fullregfootprint = full, .branchstack = branch,
                               .threadsize = wave(shader), .varying = shader.total_in != 0,
                               .lodpixmask = shader.need_full_quad, .inoutregoverlap = true,
                               .pixlodenable = shader.need_pixlod, .earlypreamble = shader.early_preamble,
                               .mergedregs = shader.mergedregs));
        w.reg(RB_PS_CNTL(A8XX, .pixlodenable = shader.need_pixlod, .lodpixmask = shader.need_full_quad));
        w.address(pack_A6XX_SP_PS_BASE({}), binary);
        w.reg(A6XX_SP_PS_INSTR_SIZE(shader.instrlen));
        w.reg(A6XX_SP_PS_PROGRAM_COUNTER_OFFSET(0));
        w.reg(A6XX_SP_PS_PVT_MEM_PARAM(.memsizeperitem = per_item));
        scratch(pack_A6XX_SP_PS_PVT_MEM_BASE({}));
        w.reg(A6XX_SP_PS_PVT_MEM_SIZE(.totalpvtmemsize = per_sp,
                                     .perwavememlayout = shader.pvtmem_per_wave));
        w.reg(A6XX_SP_PS_PVT_MEM_STACK_OFFSET(.offset = per_sp));
        w.reg(SP_PS_VGS_CNTL(A8XX, 0));
    }
#undef TESSELLATION_STAGE
}

a6xx_state_block shader_block(const ir3_shader_variant& shader)
{
    switch (shader.type) {
    case MESA_SHADER_VERTEX: return SB6_VS_SHADER;
    case MESA_SHADER_TESS_CTRL: return SB6_HS_SHADER;
    case MESA_SHADER_TESS_EVAL: return SB6_DS_SHADER;
    default: return SB6_FS_SHADER;
    }
}

void load_ubo(Writer& w, a6xx_state_block block, unsigned slot, uint64_t address, unsigned vec4s)
{
    w.packet(block != SB6_FS_SHADER ? CP_LOAD_STATE6_GEOM : CP_LOAD_STATE6_FRAG, {
        CP_LOAD_STATE6_0_DST_OFF(slot) | CP_LOAD_STATE6_0_STATE_TYPE(ST6_UBO) |
        CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
        CP_LOAD_STATE6_0_STATE_BLOCK(block) |
        CP_LOAD_STATE6_0_NUM_UNIT(1),
        0, 0, uint32_t(address), uint32_t(address >> 32) | A6XX_UBO_1_SIZE(vec4s),
    });
}

void stage_data(Writer& w, const ir3_shader_variant& shader,
                const ResidentStage& resident, unsigned words, int slot)
{
    const auto block = shader_block(shader);
    if (words)
        load_ubo(w, block, slot, resident.data.iova, align(words, 4) / 4);
    const auto& cs = *ir3_const_state(&shader);
    if (cs.consts_ubo.idx >= 0) {
        load_ubo(w, block, cs.consts_ubo.idx, resident.binary.iova + shader.info.constant_data_offset,
                 align(shader.constant_data_size, 16) / 16);
    }
}

// The primitive parameters and link maps ir3's tessellation lowering reads (Turnip's
// tu6_emit_patch_control_points, tu6_emit_geom_tess_consts and tu6_emit_link_map), one array for the
// three stages: load() names each stage's place in it.
struct PatchConstants {
    struct Load { a6xx_state_block block; int slot; uint32_t dword, vec4s; };
    std::vector<uint32_t> words;
    std::vector<Load> loads;
};
PatchConstants patch_program_constants(const ir3_shader_variant& vs, const ir3_shader_variant& hs,
                                       const ir3_shader_variant& ds, uint64_t buffer)
{
    PatchConstants result;
    const uint64_t factors = buffer, params = buffer + tess_factor_bytes;
    // One control point per patch, so a patch's stride is a vertex's.
    const uint32_t vertex = vs.output_size * 4;
    const auto load = [&](const ir3_shader_variant& shader, int slot, std::span<const uint32_t> words) {
        if (slot < 0 || words.empty())
            return;
        result.loads.push_back({shader_block(shader), slot, uint32_t(result.words.size()), uint32_t(words.size() / 4)});
        result.words.insert(result.words.end(), words.begin(), words.end());
    };
    const auto map = [&](const ir3_shader_variant& producer, const ir3_shader_variant& consumer) {
        const size_t size = align(consumer.input_size, 4);
        if (size > std::size(producer.output_loc))
            throw std::runtime_error("the patch stages' link map exceeds ir3's outputs");
        load(consumer, ir3_const_state(&consumer)->primitive_map_ubo.idx, std::span(producer.output_loc).first(size));
    };
    const std::array<uint32_t, 4> vs_params{vertex, vertex, 0, 0};
    const std::array<uint32_t, 8> hs_params{vertex, vertex, hs.output_size, 1,
        uint32_t(params), uint32_t(params >> 32), uint32_t(factors), uint32_t(factors >> 32)};
    const std::array<uint32_t, 8> ds_params{0, ds.output_size * 4, hs.output_size, hs.tess.tcs_vertices_out,
        uint32_t(params), uint32_t(params >> 32), uint32_t(factors), uint32_t(factors >> 32)};
    load(vs, ir3_const_state(&vs)->primitive_param_ubo.idx, vs_params);
    load(hs, ir3_const_state(&hs)->primitive_param_ubo.idx, hs_params);
    load(ds, ir3_const_state(&ds)->primitive_param_ubo.idx, ds_params);
    map(vs, hs);
    map(hs, ds);
    return result;
}

PatchInfo patch_info(const ir3_shader_variant& hs, const ir3_shader_variant& ds, const Stage& function)
{
    PatchInfo result;
    result.quad = ds.key.tessellation == IR3_TESS_QUADS;
    result.control_points = function.control_points;
    if (!hs.output_size || hs.tess.tcs_vertices_out != 1 ||
        (ds.key.tessellation != IR3_TESS_QUADS && ds.key.tessellation != IR3_TESS_TRIANGLES))
        throw std::runtime_error("ir3 produced unrepresentable tessellation state");
    // Half of the shared buffer: it is sized for two subdraws (tu6_draw_common).
    result.subdraw_size = std::min(tess_factor_bytes / ir3_tess_factor_stride(ds.key.tessellation),
                                   tess_param_bytes / (hs.output_size * 4)) / 2;
    if (!result.subdraw_size)
        throw std::runtime_error("one patch exceeds the shared tessellation buffer");
    const uint32_t coord = ir3_find_sysval_regid(&ds, SYSTEM_VALUE_TESS_COORD);
    result.system_values = {
        uint32_t(A6XX_VFD_CNTL_2(.regid_hsrelpatchid = ir3_find_sysval_regid(&hs, SYSTEM_VALUE_REL_PATCH_ID_IR3),
                        .regid_invocationid = ir3_find_sysval_regid(&hs, SYSTEM_VALUE_TCS_HEADER_IR3)).value),
        uint32_t(A6XX_VFD_CNTL_3(.regid_dsprimid = ir3_find_sysval_regid(&ds, SYSTEM_VALUE_PRIMITIVE_ID),
                        .regid_dsrelpatchid = ir3_find_sysval_regid(&ds, SYSTEM_VALUE_REL_PATCH_ID_IR3),
                        .regid_tessx = coord, .regid_tessy = coord == unused ? unused : coord + 1).value),
        uint32_t(A6XX_VFD_CNTL_4(.regid_dsviewid = ir3_find_sysval_regid(&ds, SYSTEM_VALUE_VIEW_INDEX)).value),
    };
    return result;
}

// The fixed tessellation state of a patch pipeline. The hull stage's inputs live in local memory: the
// wave's input size and the patches a wave holds are Turnip's for one control point.
void patch_state(FixedWriter& w, const ir3_shader_variant& vs, const ir3_shader_variant& hs,
                 const ir3_shader_variant& ds, const PatchInfo& info)
{
    w.reg(A6XX_VFD_CNTL_2(.dword = info.system_values[0]));
    w.reg(A6XX_VFD_CNTL_3(.dword = info.system_values[1]));
    w.reg(A6XX_VFD_CNTL_4(.dword = info.system_values[2]));
    w.reg(PC_HS_PARAM_0(A8XX, hs.tess.tcs_vertices_out));
    const uint32_t patch_memory = vs.output_size / 4; // Attribute slots of a patch, 16 bytes each.
    w.reg(PC_HS_PARAM_1(A8XX, patch_memory));
    const uint32_t patches = patch_memory ? std::min(16384u / (patch_memory * 16), 64u / hs.tess.tcs_vertices_out) : 0;
    w.reg(A6XX_SP_HS_CNTL_1(DIV_ROUND_UP(patches * patch_memory * 16, 256)));
    w.reg(PC_HS_CNTL(A8XX, .primitive_id = ir3_find_sysval_regid(&hs, SYSTEM_VALUE_PRIMITIVE_ID) != unused));
    const auto spacing = ds.tess.spacing == TESS_SPACING_FRACTIONAL_ODD ? TESS_FRACTIONAL_ODD :
                         ds.tess.spacing == TESS_SPACING_FRACTIONAL_EVEN ? TESS_FRACTIONAL_EVEN : TESS_EQUAL;
    // The hardware states the orientation for a lower-left domain origin; the translator's modules
    // have SPIR-V's upper-left one.
    w.reg(PC_DS_PARAM(A8XX, .spacing = spacing, .output = ds.tess.ccw ? TESS_CW_TRIS : TESS_CCW_TRIS));
    w.reg(PC_HS_BUFFER_SIZE(A8XX, tess_param_bytes));
    w.reg(PC_TF_BUFFER_SIZE(A8XX, tess_factor_bytes));
    w.address(__PC_TESS_BASE<A8XX>({}), StateAddress::TessellationBuffer);
}

void fragment_inputs(Writer& w, const ir3_shader_variant& fs, const struct fd_dev_info& info)
{
    const uint32_t face = ir3_find_sysval_regid(&fs, SYSTEM_VALUE_FRONT_FACE);
    const uint32_t coord = ir3_find_sysval_regid(&fs, SYSTEM_VALUE_FRAG_COORD);
    const uint32_t coord_zw = coord == unused ? unused : coord + 2;
    const uint32_t sample = ir3_find_sysval_regid(&fs, SYSTEM_VALUE_SAMPLE_ID);
    const uint32_t coverage = ir3_find_sysval_regid(&fs, SYSTEM_VALUE_SAMPLE_MASK_IN);
    const uint32_t rate = ir3_find_sysval_regid(&fs, SYSTEM_VALUE_FRAG_SHADING_RATE);
    std::array<uint32_t, IJ_COUNT> ij;
    for (unsigned i = 0; i < ij.size(); ++i)
        ij[i] = ir3_find_sysval_regid(&fs, gl_system_value(SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL + i));

    w.reg(A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL(.count = fs.num_sampler_prefetch,
              .ij_write_disable = ij[IJ_PERSP_PIXEL] == unused, .endofquad = fs.prefetch_end_of_quad,
              .constslotid = 0x1ff, .constslotid4coord = 0x1ff));
    for (unsigned i = 0; i < fs.num_sampler_prefetch; ++i) {
        const auto& p = fs.sampler_prefetch[i];
        if (p.tex_opc != OPC_SAM)
            throw std::runtime_error("unsupported ir3 texture prefetch opcode");
        w.reg(SP_PS_INITIAL_TEX_LOAD_CMD(A8XX, i, .src = p.src, .samp_id = p.samp_id,
              .tex_id = p.tex_id, .dst = p.dst, .wrmask = p.wrmask, .half = bool(p.half_precision),
              .bindless = p.bindless, .cmd = TEX_PREFETCH_SAM));
        w.reg(A6XX_SP_PS_INITIAL_TEX_INDEX_CMD(i, .samp_id = p.samp_bindless_id,
                                              .tex_id = p.tex_bindless_id));
    }

    w.reg(SP_LB_PARAM_LIMIT(A8XX, .primallocthreshold = info.props.prim_alloc_threshold));
    w.reg(RB_LB_PARAM_LIMIT(A8XX, info.props.prim_alloc_threshold));
    w.reg(SP_REG_PROG_ID_0(A8XX, .faceregid = face, .sampleid = sample, .samplemask = coverage,
                          .centerrhw = ij[IJ_PERSP_CENTER_RHW]));
    w.reg(SP_REG_PROG_ID_1(A8XX, .ij_persp_pixel = ij[IJ_PERSP_PIXEL],
                          .ij_linear_pixel = ij[IJ_LINEAR_PIXEL],
                          .ij_persp_centroid = ij[IJ_PERSP_CENTROID],
                          .ij_linear_centroid = ij[IJ_LINEAR_CENTROID]));
    w.reg(SP_REG_PROG_ID_2(A8XX, .ij_persp_sample = ij[IJ_PERSP_SAMPLE],
                          .ij_linear_sample = ij[IJ_LINEAR_SAMPLE],
                          .xycoordregid = coord, .zwcoordregid = coord_zw));
    w.reg(SP_REG_PROG_ID_3(A8XX, .linelengthregid = unused, .foveationqualityregid = rate));

    unsigned occupied = 2 * unsigned(coord != unused) + 2 * unsigned(coord_zw != unused);
    for (const uint32_t reg : {face, sample, coverage, rate})
        occupied += reg != unused;
    for (unsigned i = 0; i < ij.size(); ++i)
        if (ij[i] != unused)
            occupied += i == IJ_PERSP_CENTER_RHW ? 1 : 2;
    w.reg(SP_PS_CNTL_1(A8XX, .sysval_regs_count = occupied,
                       .defer_wave_alloc_dis = true, .evict_buf_mode = 1));
    w.reg(SP_PS_WAVE_CNTL(A8XX, .threadsize = wave(fs), .varyings = fs.total_in != 0));

    const bool center_rhw = ij[IJ_PERSP_CENTER_RHW] != unused;
    const bool linear_center = ij[IJ_LINEAR_PIXEL] != unused ||
        (!info.props.has_implicit_fragface_fragcoord_ij_linear && (fs.frag_face || fs.fragcoord_compmask)) ||
        (center_rhw && !fs.sample_shading);
    const bool linear_sample = ij[IJ_LINEAR_SAMPLE] != unused || (center_rhw && fs.sample_shading);
    w.reg(GRAS_CL_INTERP_CNTL(A8XX, .ij_persp_pixel = ij[IJ_PERSP_PIXEL] != unused,
          .ij_persp_centroid = ij[IJ_PERSP_CENTROID] != unused,
          .ij_persp_sample = ij[IJ_PERSP_SAMPLE] != unused,
          .ij_linear_pixel = linear_center, .ij_linear_centroid = ij[IJ_LINEAR_CENTROID] != unused,
          .ij_linear_sample = linear_sample, .coord_mask = fs.fragcoord_compmask,
          .faceness = fs.frag_face, .centerrhw = center_rhw));
    w.reg(A6XX_RB_INTERP_CNTL(.ij_persp_pixel = ij[IJ_PERSP_PIXEL] != unused,
          .ij_persp_centroid = ij[IJ_PERSP_CENTROID] != unused,
          .ij_persp_sample = ij[IJ_PERSP_SAMPLE] != unused,
          .ij_linear_pixel = linear_center, .ij_linear_centroid = ij[IJ_LINEAR_CENTROID] != unused,
          .ij_linear_sample = linear_sample, .coord_mask = fs.fragcoord_compmask,
          .interp_en = fs.total_in != 0));
    const auto coord_mode = fs.sample_shading ? FRAGCOORD_SAMPLE : FRAGCOORD_CENTER;
    w.reg(A6XX_RB_PS_INPUT_CNTL(.samplemask = coverage != unused,
          .postdepthcoverage = fs.post_depth_coverage, .faceness = fs.frag_face,
          .sampleid = sample != unused, .fragcoordsamplemode = coord_mode,
          .centerrhw = center_rhw, .foveation = rate != unused));
    w.reg(GRAS_LRZ_PS_INPUT_CNTL(A8XX, .sampleid = sample != unused, .fragcoordsamplemode = coord_mode));
    w.reg(A6XX_RB_PS_SAMPLEFREQ_CNTL(fs.sample_shading));
    w.reg(A6XX_GRAS_LRZ_PS_SAMPLEFREQ_CNTL(fs.sample_shading));
    w.reg(PC_PS_CNTL(A8XX, .primitiveiden = fs.reads_primid));
    w.reg(A6XX_VFD_CNTL_6(.primid4psen = fs.reads_primid));
    w.reg(GRAS_MODE_CNTL(A8XX, 2));
}

uint32_t fragment_outputs(Writer* w, const ir3_shader_variant& fs)
{
    uint32_t enabled = 0, aliased = 0;
    std::array<uint32_t, 8> regs{};
    for (unsigned i = 0; i < regs.size(); ++i) {
        const int index = ir3_find_output(&fs, gl_varying_slot(FRAG_RESULT_DATA0 + i));
        const uint32_t reg = index < 0 ? unused : ir3_get_output_regid(&fs.outputs[index]);
        const unsigned alias = index < 0 ? 0 : fs.outputs[index].aliased_components;
        if (reg != unused || alias)
            enabled |= 0xfu << (i * 4);
        aliased |= alias << (i * 4);
        regs[i] = A6XX_SP_PS_OUTPUT_REG(i, .regid = reg, .half_precision = bool(reg & HALF_REG_ID)).value;
    }
    if (!w)
        return enabled;
    // As Turnip's tu6_emit_fs_outputs: output 1 is the second colour of attachment 0.
    w->reg(A6XX_SP_PS_OUTPUT_CNTL(.dual_color_in_enable = fs.dual_src_blend,
            .depth_regid = ir3_find_output_regid(&fs, FRAG_RESULT_DEPTH),
            .sampmask_regid = ir3_find_output_regid(&fs, FRAG_RESULT_SAMPLE_MASK),
            .stencilref_regid = ir3_find_output_regid(&fs, FRAG_RESULT_STENCIL)));
    w->registers(REG_A6XX_SP_PS_OUTPUT_REG(0), regs);
    w->reg(A6XX_SP_PS_OUTPUT_MASK(.dword = enabled));
    w->reg(SP_PS_OUTPUT_CONST_CNTL(A8XX, .enabled = aliased != 0));
    w->reg(SP_PS_OUTPUT_CONST_MASK(A8XX, .dword = aliased));
    w->reg(A6XX_RB_PS_OUTPUT_CNTL(.dual_color_in_enable = fs.dual_src_blend, .frag_writes_z = fs.writes_pos,
                                  .frag_writes_sampmask = fs.writes_smask,
                                  .frag_writes_stencilref = fs.writes_stencilref));
    w->reg(A6XX_RB_PS_OUTPUT_MASK(.dword = enabled));
    return enabled;
}

tex::SamplerSpec immutable_sampler(const gfx_air_resource& resource)
{
    const uint32_t word = resource.sampler_word;
    return {.min_filter = tex::Filter(word & 1), .mag_filter = tex::Filter((word >> 1) & 1),
            .mip_filter = tex::MipFilter((word >> 2) & 3),
            .s = tex::AddressMode((word >> 4) & 3), .t = tex::AddressMode((word >> 6) & 3),
            .r = tex::AddressMode((word >> 8) & 3), .max_anisotropy = resource.anisotropy,
            .depth_compare = tex::Compare((word >> 12) & 7),
            .min_lod = resource.min_lod, .max_lod = resource.max_lod, .lod_bias = resource.lod_bias,
            .border_color = tex::BorderColor((word >> 10) & 3)};
}

} // namespace

struct DirectGraphicsPipeline::Impl {
    std::unique_ptr<gfx_native, NativeDeleter> native;
    std::shared_ptr<const Stages> stages;
    std::optional<PatchInfo> patch;
    TextureMask mask{};
    LinkedPass render, bin;
    std::array<ProgramInfo, 5> infos; // by Program, of those in programs()
    uint32_t samples = 1;
    bool rasterizer_discard = false;
    uint32_t input_attachments = 0;
    std::array<gfx_extended_output, GFX_COLOR_SLOTS> extended{};
    uint32_t export_flags = 0;
    bool point_coord_lower_left = false;
    bool has_fragment = true;
    std::exception_ptr exception;
    const char* compile_error = nullptr;
    std::array<std::vector<piano::a830::render::TraceConstant>, 2> constants;
    std::shared_ptr<const piano::a830::render::PipelineTrace> trace;

    std::shared_ptr<const piano::a830::render::PipelineTrace> make_trace(std::string_view vertex_name,
                                                                          std::string_view fragment_name) const
    {
        auto result = std::make_shared<piano::a830::render::PipelineTrace>();
        result->vertex_name = vertex_name;
        result->fragment_name = fragment_name;
        for (size_t i = 0; i < result->stages.size(); ++i) {
            result->stages[i].constants = constants[i];
            result->stages[i].shader_buffers = (*stages)[i].bindings;
        }
        result->stages[GFX_VERTEX].outputs = render.layout.outputs;
        result->stages[GFX_FRAGMENT].inputs = render.layout.inputs;
        return result;
    }

    static int consume(void* ctx, const gfx_air_stage* const* source)
    {
        auto& self = *static_cast<Impl*>(ctx);
        try {
            self.has_fragment = source[GFX_FRAGMENT] != nullptr;
            gfx_air_stage fragment;
            std::array<const gfx_air_stage*, GFX_STAGE_COUNT> stated;
            std::copy_n(source, GFX_STAGE_COUNT, stated.begin());
            if (self.has_fragment) {
                fragment = *source[GFX_FRAGMENT];
                std::ranges::copy(self.extended, fragment.extended);
                fragment.export_flags = self.export_flags;
                stated[GFX_FRAGMENT] = &fragment;
                source = stated.data();
            }
            const TextureClasses ordinary{};
            self.native.reset(gfx_compile_native(source, ordinary.data(), &self.compile_error));
            if (!self.native)
                return -1;
            // The attachments the stage itself blends are read like the function's own [[color(n)]] inputs;
            // an opaque blend of an extended-range attachment is written without a fetch.
            self.input_attachments |= gfx_native_extended_blends(self.native.get());
            auto stages = std::make_shared<Stages>();
            for (unsigned i = 0; i < GFX_STAGE_COUNT; ++i) {
                if (!source[i])
                    continue;
                auto& stage = (*stages)[i];
                const auto& air = *source[i];
                if (air.resource_count)
                    stage.resources.assign(air.resources, air.resources + air.resource_count);
                if (air.push_count)
                    stage.push.assign(air.push, air.push + air.push_count);
                if (air.argument_count)
                    stage.arguments.assign(air.arguments, air.arguments + air.argument_count);
                if (air.blob_bytes)
                    stage.blob.assign(air.blob, air.blob + air.blob_bytes);
                std::ranges::copy(air.attributes, stage.attributes.begin());
                stage.bindings = air.bindings;
                stage.writes = air.writes;
                stage.descriptors = air.heap_slots;
                stage.amplification = air.amplification;
                stage.no_memory_writes = air.no_memory_writes;
                stage.second_output = air.second_output;
                stage.negative_one_to_one = air.negative_one_to_one;
                stage.patch_type = air.patch_type;
                stage.control_points = air.control_points;
                stage.push_base = air.push_base;
                stage.tail_buffers = air.tail_buffers;
                stage.float_attributes = air.float_attributes;
                stage.imageblock_bytes = air.imageblock_bytes;
                stage.imageblock_alignment = air.imageblock_alignment;
                std::ranges::copy(air.extended, stage.extended.begin());
                stage.export_flags = air.export_flags;
                stage.slots = stage_slots(stage);
                for (const auto& r : stage.resources) {
                    if ((r.kind == GFX_TEXTURE || r.kind == GFX_COMBINED) && r.texture < GFX_TEXTURE_SLOTS)
                        self.mask[i] |= UINT64_C(3) << (2 * r.texture);
                    if (i == GFX_FRAGMENT && r.kind == GFX_INPUT_ATTACHMENT && r.texture < GFX_COLOR_SLOTS)
                        self.input_attachments |= 1u << r.texture;
                }
            }
            // Retain linked SPIR-V for every pipeline so both XR10 texture
            // specialization and runtime BR_SP compile-variant ablation (A/B/F)
            // can recompile native variants on demand from any existing pipeline.
            for (unsigned i = 0; i < GFX_STAGE_COUNT; ++i) {
                if (!source[i])
                    continue;
                auto& stage = (*stages)[i];
                const auto& air = *source[i];
                stage.words.assign(air.words, air.words + air.word_count);
                stage.entry = air.entry;
                if (air.spec_count)
                    stage.specs.assign(air.spec, air.spec + air.spec_count);
                stage.force_sample_shading = air.force_sample_shading;
            }
            self.stages = std::move(stages);
            return 0;
        } catch (...) {
            self.exception = std::current_exception();
            return -1;
        }
    }

    void link()
    {
        const auto& info = *gfx_device(native.get());
        for (const auto program : programs())
            validate_variant(variant(program), info,
                             program == Program::Fragment ? std::bit_width(input_attachments) : 0);
        render = link_pass(variant(Program::RenderingVertex), &variant(Program::Fragment), !rasterizer_discard,
                           point_coord_lower_left);
        if (tessellated())
            patch = patch_info(variant(Program::Hull), variant(Program::RenderingVertex), (*stages)[GFX_VERTEX]);
        else
            bin = link_pass(variant(Program::BinningVertex), nullptr, !rasterizer_discard);
        gfx_drop_ir(native.get()); // the linkage was its last reader
        for (const auto program : programs())
            infos[size_t(program)] = program_info(program);
    }
    ProgramInfo program_info(Program program) const;

    bool tessellated() const { return gfx_patch_stage(native.get(), GFX_HULL) != nullptr; }

    std::span<const Program> programs() const
    {
        static constexpr std::array plain{Program::RenderingVertex, Program::BinningVertex, Program::Fragment};
        static constexpr std::array patches{Program::RenderingVertex, Program::Fragment, Program::PatchVertex,
                                            Program::Hull};
        return tessellated() ? std::span<const Program>(patches) : std::span<const Program>(plain);
    }

    const ir3_shader_variant& variant(Program p) const
    {
        switch (p) {
        case Program::RenderingVertex: return *gfx_vertex(native.get(), false);
        case Program::BinningVertex:
            if (tessellated())
                throw std::invalid_argument("a patch pipeline has no binning program");
            return *gfx_vertex(native.get(), true);
        case Program::Fragment: return *gfx_fragment(native.get());
        case Program::PatchVertex:
        case Program::Hull:
            if (const auto* shader = gfx_patch_stage(native.get(), stage_index(p)))
                return *shader;
            throw std::invalid_argument("the pipeline draws no patches");
        }
        throw std::invalid_argument("unknown graphics program");
    }
};

DirectGraphicsPipeline::DirectGraphicsPipeline(std::shared_ptr<const Impl> impl)
    : impl_(std::move(impl))
{}

DirectGraphicsPipeline DirectGraphicsPipeline::compile(ShaderSource vs, ShaderSource fs,
                                                        const Options& options)
{
    if (vs.bytes.empty() || vs.entry.empty() || vs.entry.find('\0') != std::string_view::npos)
        throw std::invalid_argument("graphics vertex stage requires AIR bytes and a NUL-free entry name");
    const bool has_fs = !fs.bytes.empty() || !fs.entry.empty();
    if (has_fs && (fs.bytes.empty() || fs.entry.empty() || fs.entry.find('\0') != std::string_view::npos))
        throw std::invalid_argument("graphics fragment stage requires AIR bytes and a NUL-free entry name");
    if (options.samples != 1 && options.samples != 2 && options.samples != 4 && options.samples != 8)
        throw std::invalid_argument("A830 requires a raster sample count of 1, 2, 4 or 8");
    gfx_air_options air_options{.samples = options.samples, .depth_format = options.depth_format};
    std::ranges::copy(options.color_formats, air_options.color_formats);
    air_options.amplification_max = std::max(1u, options.amplification_max);
    air_options.amplification_count = std::min(options.amplification_count, air_options.amplification_max);
    gfx_air_tessellation tessellation{};
    const auto& tess = options.tessellation;
    tessellation.max_factor = tess.max_factor;
    tessellation.partition_mode = tess.partition_mode;
    tessellation.factor_step_function = tess.factor_step_function;
    tessellation.output_winding = tess.output_winding;
    tessellation.control_point_index_type = tess.control_point_index_type;
    tessellation.factor_scale = tess.factor_scale;
    for (size_t i = 0; i < tess.attributes.size(); ++i)
        tessellation.layout.attributes[i] = {tess.attributes[i].format, tess.attributes[i].offset,
                                             tess.attributes[i].buffer};
    for (size_t i = 0; i < tess.buffers.size(); ++i)
        tessellation.layout.buffers[i] = {tess.buffers[i].stride, tess.buffers[i].step_function,
                                          tess.buffers[i].step_rate};
    air_options.tessellation = &tessellation;
    auto impl = std::make_shared<Impl>();
    impl->extended = options.extended;
    impl->export_flags = options.export_flags;
    impl->point_coord_lower_left = options.point_coord_lower_left;
    const std::string vertex(vs.entry), fragment(fs.entry);
    std::array<char, 2048> error{};
    if (gfx_translate_air(vs.bytes.data(), vs.bytes.size(),
                          has_fs ? fs.bytes.data() : nullptr, has_fs ? fs.bytes.size() : 0,
                          vertex.c_str(), has_fs ? fragment.c_str() : nullptr,
                          &air_options, Impl::consume, impl.get(), error.data(), error.size())) {
        if (impl->exception)
            std::rethrow_exception(impl->exception);
        throw std::runtime_error(impl->compile_error ? impl->compile_error : error.data());
    }

    impl->constants = {trace_constants(vs.constants),
                       has_fs ? trace_constants(fs.constants) : std::vector<render::TraceConstant>{}};
    impl->samples = options.samples;
    impl->rasterizer_discard = options.rasterizer_discard;
    impl->link();
    impl->trace = impl->make_trace(vertex, fragment);
    render::RuntimeTrace::pipeline_created(impl->trace);
    return DirectGraphicsPipeline(std::move(impl));
}

DirectGraphicsPipeline::TextureMask DirectGraphicsPipeline::texture_mask() const
{
    return impl_->mask;
}

DirectGraphicsPipeline DirectGraphicsPipeline::specialize_textures(TextureClasses classes) const
{
    if (impl_->mask == TextureMask{})
        return *this;
    return specialize_variant(classes, PIANO_BRSP_ABLATE_NONE);
}

DirectGraphicsPipeline DirectGraphicsPipeline::specialize_variant(TextureClasses classes,
                                                                  uint32_t ablate_mask) const
{
    const uint32_t compile_ablate = ablate_mask & PIANO_BRSP_ABLATE_COMPILE_MASK;
    const TextureClasses effective_classes = impl_->mask != TextureMask{} ? classes : TextureClasses{};
    if (effective_classes == TextureClasses{} && compile_ablate == PIANO_BRSP_ABLATE_NONE)
        return *this;
    auto impl = std::make_shared<Impl>();
    impl->samples = impl_->samples;
    impl->rasterizer_discard = impl_->rasterizer_discard;
    impl->stages = impl_->stages;
    impl->input_attachments = impl_->input_attachments;
    impl->point_coord_lower_left = impl_->point_coord_lower_left;
    impl->has_fragment = impl_->has_fragment;
    impl->constants = impl_->constants;
    impl->mask = impl_->mask;
    std::array<gfx_air_stage, GFX_STAGE_COUNT> inputs;
    std::array<const gfx_air_stage*, GFX_STAGE_COUNT> air{};
    for (unsigned i = 0; i < GFX_STAGE_COUNT; ++i) {
        inputs[i] = (*impl->stages)[i].compiler_input();
        if (inputs[i].word_count)
            air[i] = &inputs[i];
    }
    struct CompileAblateGuard {
        uint32_t previous;
        explicit CompileAblateGuard(uint32_t mask) : previous(gfx_set_compile_ablate_mask(mask)) {}
        ~CompileAblateGuard() { gfx_set_compile_ablate_mask(previous); }
    } guard(compile_ablate);
    impl->native.reset(gfx_compile_native(air.data(), effective_classes.data(), &impl->compile_error));
    if (!impl->native)
        throw std::runtime_error(impl->compile_error);
    // A texture class can make an output alpha constant (an XR BGR sample returns one): the
    // variant's extended blends are its own.
    uint32_t input_attachments = gfx_native_extended_blends(impl->native.get());
    for (const auto& r : (*impl->stages)[GFX_FRAGMENT].resources)
        if (r.kind == GFX_INPUT_ATTACHMENT && r.texture < GFX_COLOR_SLOTS)
            input_attachments |= 1u << r.texture;
    impl->input_attachments = input_attachments;
    impl->link();
    impl->trace = impl->make_trace(impl_->trace->vertex_name, impl_->trace->fragment_name);
    render::RuntimeTrace::pipeline_created(impl->trace);
    return DirectGraphicsPipeline(std::move(impl));
}

uint64_t DirectGraphicsPipeline::cache_bytes() const
{
    const auto vector_bytes = []<typename T>(const std::vector<T>& values) {
        return values.capacity() * sizeof(T);
    };
    const auto constants_bytes = [&](const auto& constants) {
        uint64_t total = vector_bytes(constants);
        for (const auto& constant : constants)
            total += constant.name.capacity() + vector_bytes(constant.bytes);
        return total;
    };
    uint64_t bytes = sizeof(*this) + sizeof(Impl) + gfx_native_bytes(impl_->native.get());
    uint64_t upload = 0;
    for (const auto program : impl_->programs())
        upload = ((upload + 127) & ~uint64_t(127)) + impl_->variant(program).info.size;
    for (const auto& stage : *impl_->stages) {
        upload = ((upload + 15) & ~uint64_t(15)) + stage.blob.size();
        // Variants share linked stages. Charge the full share to each entry.
        bytes += sizeof(stage) + stage.entry.capacity() + vector_bytes(stage.words) + vector_bytes(stage.specs) +
                 vector_bytes(stage.resources) + vector_bytes(stage.push) + vector_bytes(stage.arguments) +
                 vector_bytes(stage.blob);
    }
    for (const auto& constants : impl_->constants)
        bytes += constants_bytes(constants);
    for (const auto& info : impl_->infos)
        bytes += vector_bytes(info.attributes);
    for (const auto* layout : {&impl_->bin.layout, &impl_->render.layout})
        bytes += vector_bytes(layout->inputs) + vector_bytes(layout->outputs);
    const auto& trace = *impl_->trace;
    bytes += sizeof(trace) + trace.vertex_name.capacity() + trace.fragment_name.capacity();
    for (const auto& stage : trace.stages)
        bytes += constants_bytes(stage.constants) + vector_bytes(stage.inputs) + vector_bytes(stage.outputs);
    // Device::allocate adds an 8-byte anchor and rounds the combined BO to 4 KiB.
    return bytes + ((upload + 8 + 4095) & ~uint64_t(4095));
}

DirectGraphicsPipeline::VariantStats DirectGraphicsPipeline::variant_stats(Program program) const
{
    const auto& v = impl_->variant(program);
    VariantStats out;
    uint64_t hash = 0xcbf29ce484222325ull;
    const auto* bytes = reinterpret_cast<const uint8_t*>(v.bin);
    for (uint32_t i = 0; bytes && i < v.info.size; ++i)
        hash = (hash ^ bytes[i]) * 0x100000001b3ull;
    out.id = hash & ((uint64_t{1} << 48) - 1);
    out.instrs = v.info.instrs_count;
    out.nops = v.info.nops_count;
    out.preamble = v.info.preamble_instrs_count;
    out.mov = v.info.mov_count;
    out.cov = v.info.cov_count;
    out.loops = v.info.loops;
    out.ss = v.info.ss;
    out.sy = v.info.sy;
    out.sstall = v.info.sstall;
    out.systall = v.info.systall;
    for (unsigned i = 0; i < 8; ++i)
        out.cat[i] = v.info.instrs_per_cat[i];
    out.max_waves = uint32_t(std::max<int>(v.info.max_waves, 0));
    out.constlen = v.constlen;
    return out;
}

unsigned DirectGraphicsPipeline::stage_builds() const { return gfx_stage_builds(impl_->native.get()); }

const ProgramInfo& DirectGraphicsPipeline::program(Program program) const
{
    (void)impl_->variant(program); // refuses a program the pipeline has not
    return impl_->infos[size_t(program)];
}

const StageSlots& DirectGraphicsPipeline::slots(Program program) const
{
    return (*impl_->stages)[stage_index(program)].slots;
}

ProgramInfo DirectGraphicsPipeline::Impl::program_info(Program program) const
{
    const auto& v = variant(program);
    ProgramInfo result{
        .binary = {static_cast<const uint32_t*>(v.bin), v.info.size / 4},
        .instruction_units = v.instrlen,
        .const_vec4s = v.constlen,
        .branchstack = ir3_shader_branchstack_hw(&v),
        .full_registers = uint32_t(v.info.max_reg + 1),
        .half_registers = uint32_t(v.info.max_half_reg + 1),
        .wave_size = wave(v) == THREAD128 ? 128u : 64u,
        .private_bytes = private_total(v, *gfx_device(native.get())),
        .merged_registers = v.mergedregs,
        .bindless = uses_heap(v),
        .discard = v.has_kill,
        .depth_export = v.writes_pos && program == Program::Fragment,
        .per_sample = v.sample_shading,
        .second_output = program == Program::Fragment && v.dual_src_blend,
    };
    if (program == Program::Fragment) {
        const uint32_t outputs = fragment_outputs(nullptr, v);
        for (unsigned i = 0; i < 8; ++i)
            if ((outputs >> (i * 4)) & 0xf)
                result.mrt_mask |= 1u << i;
    } else if (v.type == MESA_SHADER_VERTEX) {
        result.vertex_id_reg = ir3_find_sysval_regid(&v, SYSTEM_VALUE_VERTEX_ID);
        result.instance_id_reg = ir3_find_sysval_regid(&v, SYSTEM_VALUE_INSTANCE_ID);
        if (program == Program::PatchVertex)
            result.primitive_id_reg = ir3_find_sysval_regid(&v, SYSTEM_VALUE_PRIMITIVE_ID);
        for (unsigned i = 0; i < v.inputs_count; ++i) {
            const auto& input = v.inputs[i];
            if (!input.sysval && input.compmask && input.regid != unused) {
                unsigned slot = input.slot - VERT_ATTRIB_GENERIC0;
                unsigned index = (*stages)[GFX_VERTEX].attributes.at(slot);
                if (index >= GFX_VERTEX_ATTRIBUTES)
                    throw std::runtime_error("ir3 vertex input has no Metal attribute");
                result.attributes.push_back({uint8_t(index), uint8_t(slot), uint8_t(input.regid),
                                             uint8_t(input.compmask),
                                             bool((*stages)[GFX_VERTEX].float_attributes >> slot & 1)});
            }
        }
    }
    return result;
}

const Linkage& DirectGraphicsPipeline::linkage(Pass pass) const
{
    return (pass == Pass::Binning ? impl_->bin : impl_->render).layout;
}

std::span<const uint8_t> DirectGraphicsPipeline::constant_blob(Program program) const
{
    return (*impl_->stages)[stage_index(program)].blob;
}

std::span<const gfx_air_resource> DirectGraphicsPipeline::resources(Program program) const
{
    return (*impl_->stages)[stage_index(program)].resources;
}

// The binning pass runs the vertex function again: a vertex function that stores memory cannot bin.
// Patches are never binned: Turnip draws every pass with tessellation in system memory
// (tu_autotune.cc, tu_cmd_buffer.cc use_sysmem_rendering), and ir3 has no binning variant of its stages.
bool DirectGraphicsPipeline::can_bin() const
{
    const auto& vertex = (*impl_->stages)[GFX_VERTEX];
    return !impl_->patch && !vertex.writes && !writes_textures(vertex.resources);
}

bool DirectGraphicsPipeline::has_fragment() const { return impl_->has_fragment; }
std::span<const Program> DirectGraphicsPipeline::programs() const { return impl_->programs(); }
const PatchInfo* DirectGraphicsPipeline::patch() const { return impl_->patch ? &*impl_->patch : nullptr; }

std::vector<uint32_t> DirectGraphicsPipeline::patch_constants(uint64_t tess_buffer) const
{
    return patch_program_constants(impl_->variant(Program::PatchVertex), impl_->variant(Program::Hull),
                                   impl_->variant(Program::RenderingVertex), tess_buffer).words;
}
bool DirectGraphicsPipeline::writes_viewport() const { return impl_->render.viewport != 0xff; }
bool DirectGraphicsPipeline::negative_one_to_one() const { return (*impl_->stages)[GFX_VERTEX].negative_one_to_one != 0; }

bool DirectGraphicsPipeline::may_store(Program program) const
{
    const Stage& stage = (*impl_->stages)[stage_index(program)];
    // A written buffer slot or a written storage texture slot (whatever the translator's memory
    // summary says): a later pass may read the texture.
    if (stage.writes || writes_textures(stage.resources))
        return true;
    if (stage.no_memory_writes)
        return false;
    const auto root = [](const std::vector<gfx_air_word>& words) {
        return std::ranges::any_of(words, [](const gfx_air_word& word) { return word.kind == GFX_ROOT_ADDRESS; });
    };
    return root(stage.push) || root(stage.arguments);
}

uint32_t DirectGraphicsPipeline::input_attachment_mask() const { return impl_->input_attachments; }

ImageblockCell DirectGraphicsPipeline::imageblock() const
{
    const auto& stage = (*impl_->stages)[GFX_FRAGMENT];
    return {stage.imageblock_bytes, stage.imageblock_alignment};
}

void DirectGraphicsPipeline::trace_vertex_bindings(std::span<const GpuRange> buffers) const
{
    render::RuntimeTrace::pipeline_prepared(impl_->trace, Program::RenderingVertex, buffers);
}

StageUpload DirectGraphicsPipeline::prepare(Program program, const StageBindings& bindings) const
{
    // The trace shows the application's functions, not the two stages the translator makes.
    if (stage_index(program) <= GFX_FRAGMENT)
        render::RuntimeTrace::pipeline_prepared(impl_->trace, program, bindings.buffers);
    StageUpload upload;
    prepare(program, bindings, upload);
    return upload;
}

void DirectGraphicsPipeline::prepare(Program program, const StageBindings& bindings, StageUpload& upload) const
{
    const auto index = stage_index(program);
    const auto& native = impl_->variant(program);
    const Stage& stage = (*impl_->stages)[index];
    upload.buffer_mask = stage.bindings;
    upload.written_buffers = stage.writes;
    upload.storage_textures = upload.written_textures = 0;
    upload.writes_memory = !stage.no_memory_writes;
    upload.root_dword = upload.status_dword = UINT32_MAX;
    upload.descriptors.clear();
    upload.directories.clear();
    upload.null_images.clear();
    upload.linear_views.clear();
    upload.operands.clear();
    upload.data.assign(align(gfx_data_words(impl_->native.get(), index), 4), 0);
    using Value = DrawOperand::Value;
    const auto operand = [&](size_t dword, Value value, unsigned slot = 0) {
        if (bindings.list_operands && dword < upload.data.size())
            upload.operands.push_back({uint32_t(dword), value, uint8_t(slot)});
    };
    auto record = [&](unsigned slot, GpuRange buffer) {
        if (slot * 4 + 4 > upload.data.size() || !buffer.bytes)
            return;
        if (buffer.bytes > UINT32_MAX)
            throw std::invalid_argument("graphics buffer exceeds the direct byte range");
        require_range(buffer, buffer.bytes, 1, "buffer");
        upload.data[slot * 4] = uint32_t(buffer.iova);
        upload.data[slot * 4 + 1] = uint32_t(buffer.iova >> 32);
        upload.data[slot * 4 + 2] = uint32_t(buffer.bytes);
    };
    for (uint32_t rest = stage.bindings; rest; rest &= rest - 1) {
        const unsigned slot = std::countr_zero(rest);
        record(slot, bindings.buffers.at(slot));
        if (slot * 4 + 4 > upload.data.size())
            continue;
        operand(slot * 4, Value::address_low, slot);
        operand(slot * 4 + 1, Value::address_high, slot);
        operand(slot * 4 + 2, Value::bytes, slot);
    }
    if (!stage.blob.empty()) {
        require_range(bindings.constant_blob, stage.blob.size(), 4, "constant blob");
        record(GFX_BLOB_SLOT, {bindings.constant_blob.iova, stage.blob.size()});
    }
    if (upload.data.size() > GFX_DRAW_START) {
        upload.data[GFX_DRAW_START] = bindings.base_vertex;
        upload.data[GFX_DRAW_START + 1] = bindings.base_instance;
        operand(GFX_DRAW_START, Value::base_vertex);
        operand(GFX_DRAW_START + 1, Value::base_instance);
    }
    // An amplified pipeline reads its amplification from the same draw block.
    if (upload.data.size() > GFX_AMP_LAYER) {
        upload.data[GFX_AMP_INDEX] = bindings.amplification_index;
        // The offset in the low half, the pass's last slice index in the high half.
        const uint32_t offset = std::min(bindings.amplification_layer, 0xffffu);
        upload.data[GFX_AMP_LAYER] = offset | ((std::min(bindings.layer_count, 0x10000u) - 1) << 16);
    }
    if (upload.data.size() >= GFX_BLEND_COLOR + 4)
        std::memcpy(upload.data.data() + GFX_BLEND_COLOR, bindings.blend_color.data(), sizeof(bindings.blend_color));

    auto pack_words = [&](const std::vector<gfx_air_word>& words, unsigned start) {
        for (const auto& field : words) {
            const unsigned dword = start + field.offset / 4;
            if (dword >= upload.data.size())
                continue;
            if (field.kind == GFX_ROOT_ADDRESS || field.kind == GFX_STATUS_ADDRESS || field.kind == GFX_GUEST_BASE) {
                if (dword + 1 >= upload.data.size())
                    throw std::invalid_argument("truncated graphics address field");
                if (field.kind == GFX_GUEST_BASE) {
                    const auto address = bindings.buffers.at(field.slot).iova;
                    std::memcpy(upload.data.data() + dword, &address, sizeof(address));
                    operand(dword, Value::address_low, field.slot);
                    operand(dword + 1, Value::address_high, field.slot);
                } else {
                    (field.kind == GFX_ROOT_ADDRESS ? upload.root_dword : upload.status_dword) = dword;
                }
                continue;
            }
            if (field.kind == GFX_BASE_VERTEX_INSTANCE) {
                upload.data[dword] = bindings.base_vertex;
                if (dword + 1 < upload.data.size())
                    upload.data[dword + 1] = bindings.base_instance;
                operand(dword, Value::base_vertex);
                operand(dword + 1, Value::base_instance);
                continue;
            }
            uint32_t value = 0;
            if (field.kind == GFX_SAMPLER_WORD)
                value = bindings.samplers.at(field.slot).runtime_word;
            else if (field.kind == GFX_LAYER_COUNT)
                value = bindings.layer_count;
            else if (field.kind == GFX_VIEWPORT_COUNT)
                value = bindings.viewport_count;
            else if (field.kind == GFX_VERTEX_STRIDE) {
                const auto stride = bindings.vertex_strides.at(field.slot);
                if (!stride)
                    throw std::invalid_argument("missing dynamic vertex buffer stride");
                value = *stride;
            } else if (field.kind >= GFX_TESS_FACTOR_OFFSET && field.kind <= GFX_CONTROL_INDEX_OFFSET) {
                const auto& patch = bindings.patch;
                switch (field.kind) {
                case GFX_TESS_FACTOR_OFFSET: value = patch.factor_offset; break;
                case GFX_TESS_INSTANCE_STRIDE: value = patch.instance_stride; break;
                case GFX_TESS_FACTOR_SCALE: value = std::bit_cast<uint32_t>(patch.factor_scale); break;
                case GFX_PATCH_INDEX_OFFSET: value = patch.patch_index_offset; break;
                case GFX_PATCH_INDEX_BOUND: value = patch.patch_indices; break;
                case GFX_CONTROL_INDEX_OFFSET: value = patch.control_index_offset; break;
                }
            } else if (field.kind != GFX_ZERO) {
                const auto& texture = bindings.textures.at(field.slot);
                switch (field.kind) {
                case GFX_TEXTURE_LEVELS: value = texture.levels; break;
                case GFX_TEXTURE_ALPHA: value = texture.alpha_one; break;
                case GFX_TEXTURE_SWIZZLE: value = texture.swizzle; break;
                case GFX_TEXTURE_FORMAT: value = texture.format_word; break;
                case GFX_TEXTURE_INTEGER_CHANNELS: value = texture.integer_channels; break;
                }
            }
            upload.data[dword] = value & field.mask;
        }
    };
    pack_words(stage.push, GFX_PUSH_START);
    pack_words(stage.arguments, GFX_ARGUMENT_START);

    size_t count = 0;
    const uint32_t stride = gfx_heap_stride(stage.resources.data(), stage.resources.size());
    for (const auto& resource : stage.resources) {
        if (resource.kind != GFX_IMAGE_IDS && resource.kind != GFX_SAMPLER_IDS)
            continue;
        const auto kind = unsigned(resource.kind == GFX_SAMPLER_IDS);
        const size_t dword = (GFX_ID_SLOT + kind) * 4;
        if (dword + 4 > upload.data.size())
            continue; // This shader variant eliminated the lookup.
        const auto& records = bindings.indirect[kind];
        if (records.size() >= 65536)
            throw std::length_error("graphics resource directory exceeds the AIR element range");
        std::vector<HandleRow> rows;
        rows.reserve(records.size());
        for (const auto& record : records)
            rows.push_back({record.id, uint32_t(rows.size() + 1), record.flags});
        upload.directories.push_back({dword, std::move(rows)});
        count = std::max(count, records.size());
    }
    if (!uses_heap(native))
        return;
    upload.descriptors.resize(stage.descriptors + count * stride);
    tex::DescriptorTable table(upload.descriptors);
    // Cubic filtering is decided per sampled pair (tex::cubic_view of the texture). The view-class
    // row also marks ASTC LDR/sRGB views whose floating decoded result needs a [0,1] clamp.
    // The view-class row carries linear-view bits followed by ASTC LDR/sRGB result-clamp bits.
    const bool linear_set = upload.data.size() >= (GFX_LINEAR_SLOT + 1) * 4;
    const size_t view_words = std::max<size_t>(1, (upload.descriptors.size() + 31) / 32);
    if (linear_set)
        upload.linear_views.assign(2 * view_words, 0);
    auto linear_view = [&](unsigned slot) {
        if (linear_set)
            upload.linear_views[slot / 32] |= 1u << (slot % 32);
    };
    auto clamp_view = [&](unsigned slot, bool clamp) {
        if (linear_set && clamp)
            upload.linear_views[view_words + slot / 32] |= 1u << (slot % 32);
    };
    for (const auto& resource : stage.resources) {
        unsigned slot = resource.heap_index;
        if (resource.kind == GFX_IMAGE_HEAP || resource.kind == GFX_SAMPLER_HEAP) {
            const bool sampler = resource.kind == GFX_SAMPLER_HEAP;
            const auto& records = bindings.indirect[sampler];
            for (size_t i = 0; i <= count; ++i, slot += stride) {
                if (!sampler) {
                    if (i && i <= records.size()) {
                        table.set(slot, records[i-1].descriptor);
                        if (!records[i-1].cubic)
                            linear_view(slot);
                        clamp_view(slot, records[i-1].unorm_clamp);
                    } else {
                        upload.null_images.push_back(slot);
                    }
                    continue;
                }
                if (i && i <= records.size()) {
                    auto descriptor = records[i-1].descriptor;
                    table.set(slot, descriptor);
                    descriptor[0] = tex::without_cubic(descriptor[0]);
                    table.set(slot + 1, descriptor);
                } else {
                    table.set(slot, tex::pack_sampler({}));
                    table.set(slot + 1, tex::pack_sampler({}));
                }
            }
            continue;
        }
        // A storage texture's entry is its storage descriptor. An unbound slot that is only read
        // reads the neutral zero image; a written slot must be bound (the neutral image is shared,
        // a store would write it) and to a texture the caller let shaders write (not a read-only
        // staging copy, whose writes nobody would see).
        if (resource.kind == GFX_STORAGE_IMAGE || resource.kind == GFX_STORAGE_IMAGE_WRITE) {
            const auto& texture = bindings.textures.at(resource.texture);
            const bool written = resource.kind == GFX_STORAGE_IMAGE_WRITE;
            if (written && !texture.storage)
                throw std::invalid_argument("graphics storage texture slot " + std::to_string(resource.texture) +
                                            " is written but unbound");
            if (written && !texture.writable)
                throw std::invalid_argument("graphics storage texture slot " + std::to_string(resource.texture) +
                                            " is written through a binding shaders may not write");
            if (texture.storage)
                table.set(slot, *texture.storage);
            else
                upload.null_images.push_back(slot);
            upload.storage_textures |= 1u << resource.texture;
            if (written)
                upload.written_textures |= 1u << resource.texture;
            continue;
        }
        // Metal reads zeros from an unbound texture and samples an unbound slot with the default
        // sampler: the same neutral entries a heap's element zero gets.
        bool cubic = true;
        if (resource.kind == GFX_TEXTURE || resource.kind == GFX_COMBINED) {
            const auto& texture = bindings.textures.at(resource.texture);
            if (texture.descriptor)
                table.set(slot, *texture.descriptor);
            else
                upload.null_images.push_back(slot);
            cubic = texture.cubic;
            if (!cubic)
                linear_view(slot);
            clamp_view(slot, texture.unorm_clamp);
            ++slot;
        }
        if (resource.kind == GFX_SAMPLER || resource.kind == GFX_COMBINED) {
            if (resource.sampler == GFX_UNUSED) {
                table.set(slot, tex::pack_sampler(immutable_sampler(resource)));
            } else {
                const auto& bound = bindings.samplers.at(resource.sampler);
                const auto neutral = tex::pack_sampler({});
                const auto& descriptor = bound.descriptor ? *bound.descriptor : neutral;
                const auto& linear = bound.linear ? *bound.linear : descriptor;
                table.set(slot, cubic ? descriptor : linear);
                if (gfx_linear_twin(&resource))
                    table.set(slot + 1, linear);
            }
        }
    }
}

std::vector<uint32_t> DirectGraphicsPipeline::emit(Pass pass, const ResidentStage& vertex,
                                                   const ResidentStage& fragment,
                                                   const DrawState& draw, const PatchStages* patch) const
{
    std::vector<uint32_t> words;
    const auto fixed = fixed_state(pass, draw);
    auto resolved = fixed.words;
    const auto addresses = state_addresses(vertex, fragment, patch);
    for (const auto& [word, source] : fixed.addresses) {
        resolved[word] = uint32_t(addresses[source]);
        resolved[word + 1] = uint32_t(addresses[source] >> 32);
    }
    const auto segment = [&](unsigned i) {
        const auto part = fixed.segment(i, resolved);
        words.insert(words.end(), part.begin(), part.end());
    };
    emit(detail::PacketWriter(words), {&segment, [](const void* context, unsigned i) {
        (*static_cast<decltype(segment)*>(context))(i);
    }}, pass, vertex, fragment, patch);
    return words;
}

StateAddresses state_addresses(const ResidentStage& vertex, const ResidentStage& fragment, const PatchStages* patch)
{
    StateAddresses result{vertex.binary.iova, vertex.private_memory.iova,
                          fragment.binary.iova, fragment.private_memory.iova};
    if (patch)
        result = {vertex.binary.iova, vertex.private_memory.iova, fragment.binary.iova, fragment.private_memory.iova,
                  patch->vertex.binary.iova, patch->vertex.private_memory.iova,
                  patch->hull.binary.iova, patch->hull.private_memory.iova, patch->buffer};
    return result;
}

FragmentEffects DirectGraphicsPipeline::fragment_effects(const DrawState& draw) const
{
    const auto& fs = impl_->variant(Program::Fragment);
    const bool disable_fs = !impl_->has_fragment && !draw.alpha_to_coverage;
    // Keep depth/stencil writes pending until discard, sample-mask and depth
    // export are known. Turnip uses early Z when the fragment shader is bypassed.
    const bool late_depth = !disable_fs && !fs.fs.early_fragment_tests &&
        (fs.has_kill || fs.writes_pos || fs.writes_smask || fs.writes_stencilref ||
         fs.no_earlyz || draw.alpha_to_coverage || draw.force_late_depth);
    const bool force_late_z = !disable_fs && !fs.fs.early_fragment_tests &&
        (fs.no_earlyz || fs.writes_stencilref || fs.writes_pos);
    return {late_depth, bool(fs.writes_stencilref), bool(fs.writes_smask), !disable_fs && fs.no_earlyz,
            force_late_z, !disable_fs && bool(fs.fs.early_fragment_tests)};
}

detail::StateBlock DirectGraphicsPipeline::fixed_state(Pass pass, const DrawState& draw,
                                                       detail::StateBlockWriter::Keep keep, bool sysmem) const
{
    const bool binning = pass == Pass::Binning;
    if (binning && !can_bin())
        throw std::invalid_argument(impl_->patch ? "patches cannot be binned" :
                                    "binning would replay vertex buffer writes");
    const auto& vs = impl_->variant(binning ? Program::BinningVertex : Program::RenderingVertex);
    const auto* fs = binning ? nullptr : &impl_->variant(Program::Fragment);
    const auto& info = *gfx_device(impl_->native.get());
    detail::StateBlockWriter block(keep, sysmem);
    FixedWriter w(block);

    w.reg(SP_HLSQ_MODE_CNTL(A8XX, 0));
    w.reg(A6XX_SP_MODE_CNTL(.constant_demotion_enable = true, .isammode = ISAMMODE_GL));
    block.end_segment();

    // A patch pipeline's shader_state() writes the hull and domain stages' registers.
    if (!impl_->patch) {
        w.reg(A6XX_SP_HS_CONFIG(0));
        w.reg(A6XX_SP_DS_CONFIG(0));
    }
    w.reg(A6XX_SP_GS_CONFIG(0));
    if (!impl_->patch) {
        w.reg(SP_HS_CONST_CONFIG(A8XX, 0));
        w.reg(SP_DS_CONST_CONFIG(A8XX, 0));
    }
    w.reg(SP_GS_CONST_CONFIG(A8XX, 0));
    w.reg(PC_CNTL(A8XX, .primitive_restart = draw.primitive_restart,
                  .provoking_vtx_last = draw.provoking_vertex_last));
    w.reg(VPC_PC_CNTL(A8XX, .primitive_restart = draw.primitive_restart,
                      .provoking_vtx_last = draw.provoking_vertex_last));
    shader_state(w, vs, info, StateAddress::VertexBinary, StateAddress::VertexPrivate);
    if (impl_->patch) {
        const auto& patch_vs = impl_->variant(Program::PatchVertex);
        const auto& hull = impl_->variant(Program::Hull);
        shader_state(w, patch_vs, info, StateAddress::PatchVertexBinary, StateAddress::PatchVertexPrivate);
        shader_state(w, hull, info, StateAddress::HullBinary, StateAddress::HullPrivate);
        vertex_fetch(w, patch_vs);
        patch_state(w, patch_vs, hull, vs, *impl_->patch);
    } else {
        vertex_fetch(w, vs);
    }
    vertex_link(w, vs, binning ? impl_->bin : impl_->render);
    block.end_segment();

    const ir3_shader_variant disabled{};
    if (fs) {
        shader_state(w, *fs, info, StateAddress::FragmentBinary, StateAddress::FragmentPrivate);
    } else {
        w.reg(A6XX_SP_PS_CONFIG(0));
        w.reg(SP_PS_CONST_CONFIG(A8XX, 0));
        w.reg(pack_A6XX_SP_PS_BASE({.qword = 0}));
        w.reg(A6XX_SP_PS_INSTR_SIZE(0));
        w.reg(A6XX_SP_PS_CNTL_0());
        w.reg(RB_PS_CNTL(A8XX, 0));
    }
    block.end_segment();

    fragment_inputs(w, fs ? *fs : disabled, info);
    fragment_outputs(&w, fs ? *fs : disabled);

    const bool disable_fs = binning || (!impl_->has_fragment && !draw.alpha_to_coverage);
    w.reg(RB_RENDER_CNTL(A8XX, .fs_disable = disable_fs, .raster_mode = TYPE_TILED,
                         .raster_direction = LR_TB));
    w.reg(GRAS_SU_RENDER_CNTL(A8XX, .fs_disable = disable_fs));
    w.reg(SP_RENDER_CNTL(A8XX, .fs_disable = disable_fs));

    const auto samples = a3xx_msaa_samples(std::countr_zero(impl_->samples));
    const bool msaa_disabled = samples == MSAA_ONE;
    w.reg(A6XX_TPL1_RAS_MSAA_CNTL(samples));
    w.reg(A6XX_TPL1_DEST_MSAA_CNTL(.samples = samples, .msaa_disable = msaa_disabled));
    w.reg(GRAS_SC_RAS_MSAA_CNTL(A8XX, samples));
    w.reg(GRAS_SC_DEST_MSAA_CNTL(A8XX, .samples = samples, .msaa_disable = msaa_disabled));
    w.reg(A6XX_RB_RAS_MSAA_CNTL(samples));
    w.reg(A6XX_RB_DEST_MSAA_CNTL(.samples = samples, .msaa_disable = msaa_disabled));

    const auto zmode = fs && fragment_effects(draw).late_depth ? A6XX_LATE_Z : A6XX_EARLY_Z;
    w.reg(GRAS_SU_DEPTH_PLANE_CNTL(A8XX, .z_mode = zmode));
    w.reg(A6XX_RB_DEPTH_PLANE_CNTL(.z_mode = zmode));
    block.end_segment();
    return block.finish();
}

void DirectGraphicsPipeline::emit(detail::PacketWriter out, FixedSegments fixed, Pass pass,
                                  const ResidentStage& vertex, const ResidentStage& fragment,
                                  const PatchStages* patch) const
{
    const bool binning = pass == Pass::Binning;
    if ((patch != nullptr) != impl_->patch.has_value())
        throw std::invalid_argument("the patch stages do not match the pipeline");
    if (binning && !can_bin())
        throw std::invalid_argument(patch ? "patches cannot be binned" : "binning would replay vertex buffer writes");
    const auto& vs = impl_->variant(binning ? Program::BinningVertex : Program::RenderingVertex);
    const auto* fs = binning ? nullptr : &impl_->variant(Program::Fragment);
    const auto& info = *gfx_device(impl_->native.get());
    // Each stage contributes at most a binary, UBO and descriptor table.
    // The rendering stage can also use a pass-wide input attachment table.
    // A patch pipeline has two more stages and their constants.
    std::array<GpuRange, 14> immutable;
    size_t immutable_count = 0;
    auto collect = [&](GpuRange range, uint64_t used, unsigned alignment, const char* name) {
        require_range(range, used, alignment, name);
        if (used)
            immutable[immutable_count++] = {range.iova, used};
    };
    auto verify = [&](enum gfx_stage index, const ir3_shader_variant& shader, const ResidentStage& resident) {
        collect(resident.binary, shader.info.size, 128, "shader binary");
        collect(resident.data, 4 * align(gfx_data_words(impl_->native.get(), index), 4), 16, "data UBO");
        const unsigned descriptors = uses_heap(shader) ?
                                     (*impl_->stages)[index].descriptors : 0;
        collect(resident.descriptors, heap_stride * descriptors, heap_stride, "descriptor heap");
        const auto bytes = private_total(shader, info);
        require_range(resident.private_memory, bytes, 32, "private memory");
        return GpuRange{resident.private_memory.iova, bytes};
    };
    const auto vertex_scratch = verify(GFX_VERTEX, vs, vertex);
    const unsigned input_count = fs ? std::bit_width(impl_->input_attachments) : 0;
    GpuRange fragment_scratch{};
    if (fs) {
        fragment_scratch = verify(GFX_FRAGMENT, *fs, fragment);
        collect(fragment.input_attachments, input_count * heap_stride, heap_stride, "input attachments");
        if (overlaps({vertex.binary.iova, vs.info.size}, {fragment.binary.iova, fs->info.size}))
            throw std::invalid_argument("graphics shader binaries overlap");
    }
    std::array scratch{vertex_scratch, fragment_scratch, GpuRange{}, GpuRange{}, GpuRange{}};
    const ir3_shader_variant* patch_vs = nullptr;
    const ir3_shader_variant* hull = nullptr;
    PatchConstants patch_constants;
    if (patch) {
        patch_vs = &impl_->variant(Program::PatchVertex);
        hull = &impl_->variant(Program::Hull);
        scratch[2] = verify(GFX_PATCH_VERTEX, *patch_vs, patch->vertex);
        scratch[3] = verify(GFX_HULL, *hull, patch->hull);
        patch_constants = patch_program_constants(*patch_vs, *hull, vs, patch->buffer);
        collect(patch->constants, 4 * patch_constants.words.size(), 16, "patch constants");
        // The GPU writes it, as it does private memory: no upload may share its bytes.
        scratch[4] = {patch->buffer, tess_buffer_bytes};
        require_range(scratch[4], tess_buffer_bytes, 32, "tessellation buffer");
    }
    for (size_t i = 0; i < scratch.size(); ++i) {
        if (!scratch[i].bytes)
            continue;
        for (size_t j = 0; j < i; ++j)
            if (overlaps(scratch[i], scratch[j]))
                throw std::invalid_argument("graphics private memory overlaps another stage");
        for (const auto& range : std::span(immutable).first(immutable_count))
            if (overlaps(scratch[i], range))
                throw std::invalid_argument("graphics private memory aliases a shader upload");
    }

    Writer d(out);
    fixed(0);
    d.reg(SP_UPDATE_CNTL(A8XX, .vs_state = true, .hs_state = true, .ds_state = true,
                         .gs_state = true, .fs_state = true));
    fixed(1);
    auto heap = [&](unsigned set, bool use, GpuRange range) {
        d.reg(__SP_GFX_BINDLESS_BASE_DESCRIPTOR<A8XX>(
            set, {.desc_size = use ? BINDLESS_DESCRIPTOR_64B : BINDLESS_DESCRIPTOR_16B,
                  .qword = use ? range.iova : 0}));
    };
    heap(0, uses_heap(vs), vertex.descriptors);
    heap(1, fs && uses_heap(*fs), fragment.descriptors);
    const auto data = [&](gfx_stage index, const ir3_shader_variant& shader, const ResidentStage& resident) {
        stage_data(d, shader, resident, gfx_data_words(impl_->native.get(), index),
                   gfx_data_slot(impl_->native.get(), index));
    };
    data(GFX_VERTEX, vs, vertex);
    if (patch) {
        data(GFX_PATCH_VERTEX, *patch_vs, patch->vertex);
        data(GFX_HULL, *hull, patch->hull);
        for (const auto& load : patch_constants.loads)
            load_ubo(d, load.block, load.slot, patch->constants.iova + 4 * uint64_t(load.dword), load.vec4s);
    }
    fixed(2);
    if (fs) {
        data(GFX_FRAGMENT, *fs, fragment);
        if (input_count) {
            const auto base = fragment.input_attachments.iova;
            d.packet(CP_LOAD_STATE6_FRAG, {CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
                     CP_LOAD_STATE6_0_STATE_SRC(SS6_INDIRECT) | CP_LOAD_STATE6_0_STATE_BLOCK(SB6_FS_TEX) |
                     CP_LOAD_STATE6_0_NUM_UNIT(input_count), uint32_t(base), uint32_t(base >> 32)});
            d.reg(pack_A6XX_SP_PS_TEXMEMOBJ_BASE({.qword = base}));
            d.reg(A6XX_SP_PS_TSIZE(input_count));
        }
    }
    if (!input_count) {
        // The FS input-attachment descriptor base and count are context
        // registers: they outlive the job that set them. A later draw without
        // input attachments must not inherit a base that points into an
        // earlier job's transient upload BO, which may be freed by then; the
        // hardware still reads TSIZE descriptors from it (an SMMU fault at the
        // freed BO's first page, 20261220 gpufault83). Per-draw like the table
        // itself: both write the same two registers.
        d.reg(pack_A6XX_SP_PS_TEXMEMOBJ_BASE({.qword = 0}));
        d.reg(A6XX_SP_PS_TSIZE(0));
    }
    fixed(3);
}

bool DirectGraphicsPipeline::validate(Pass pass, const ResidentStage& vertex, const ResidentStage& fragment,
                                       const DrawState& draw, std::span<const uint32_t> words,
                                       const PatchStages* patch) const
{
    try {
        const auto expected = emit(pass, vertex, fragment, draw, patch);
        if (words.size() != expected.size())
            return false;
        std::vector<AdrenoPM4Packet> packets(words.size());
        size_t count;
        return AdrenoPM4Plan(words.data(), words.size(), packets.data(), packets.size(), &count) ==
                   AdrenoPM4Success && std::ranges::equal(words, expected);
    } catch (const std::invalid_argument&) {
        return false;
    }
}

} // namespace piano::a830::gfx
