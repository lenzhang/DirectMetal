/* SPDX-License-Identifier: MIT */
#include "DirectRenderC.h"
#include "DirectAttachment.hpp"
#include "DirectRenderEngine.hpp"
#include "../cache/DirectShaderCache.hpp"
#include "../tex/FormatCaps.hpp"
#include "DirectMetalBackend.hpp"
#include "../transport.hpp"
#include "NativeAdrenoDirectShared.h"

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <stdexcept>

using namespace piano::a830;
using namespace piano::a830::render;

struct piano_render_engine { DirectRenderEngine value; };
struct piano_render_buffer { RenderBuffer value; };
struct piano_render_pipeline { RenderPipeline value; };
// Lives in a pool block of its own, not in its arena: a merge gives the arena away while the handle
// is still alive.
struct piano_render_encoder {
    RenderEncoder value;
    // The descriptor behind each bound texture, in the encoder's arena; null for a texel buffer, and
    // stale once the slot is unbound (a merge unbinds them all).
    std::array<std::array<const piano_render_texture_desc*, std::tuple_size_v<decltype(StageResources::textures)>>, 2>
        described{};

    static void* operator new(size_t bytes)
    {
        bool fresh = false;
        void* block = PassArena::take_block(bytes, fresh);
        if (fresh)
            PassArena::kind().mallocs.fetch_add(1, std::memory_order_relaxed);
        return block;
    }
    static void operator delete(void* block) { PassArena::return_block(block); }
};
static_assert(alignof(piano_render_encoder) <= PassArena::block_alignment);
struct piano_render_commands { RenderCommands value; };

namespace {
thread_local std::array<char, 1024> error{};

int failure(int status, const char* message) noexcept
{
    std::snprintf(error.data(), error.size(), "%s", message);
    return status;
}

template<class Fn>
int result(Fn&& fn) noexcept
{
    error[0] = '\0';
    try {
        fn();
        return PIANO_RENDER_OK;
    } catch (const std::invalid_argument& e) {
        return failure(PIANO_RENDER_INVALID, e.what());
    } catch (const std::out_of_range& e) {
        return failure(PIANO_RENDER_INVALID, e.what());
    } catch (const std::bad_alloc& e) {
        return failure(PIANO_RENDER_OUT_OF_MEMORY, e.what());
    } catch (const std::system_error& e) {
        const auto code = e.code().value();
        return failure(code == kIOReturnTimeout || code == kIOReturnBusy ? PIANO_RENDER_TIMEOUT : PIANO_RENDER_FAILED,
                       e.what());
    } catch (const std::exception& e) {
        return failure(PIANO_RENDER_FAILED, e.what());
    } catch (...) {
        return failure(PIANO_RENDER_FAILED, "unexpected render error");
    }
}

template<class T>
T& ref(T* pointer)
{
    if (!pointer)
        throw std::invalid_argument("missing direct render argument");
    return *pointer;
}

template<class T, class Fn>
int create(T** output, Fn&& fn) noexcept
{
    return result([&] {
        ref(output) = nullptr;
        *output = fn();
    });
}

BufferView view(piano_render_view input)
{
    return {input.buffer ? input.buffer->value : RenderBuffer{}, input.offset, input.length};
}

Surface surface(const piano_render_surface& input)
{
    Surface result{view(input.memory), input.row_pitch, input.layer_stride, bool(input.tiled)};
    result.layer_bytes = input.layer_bytes;
    if (input.flags.buffer)
        result.flags = SurfaceFlags{view(input.flags), input.flag_row_pitch, input.flag_layer_stride};
    return result;
}

rop::PixelFormat attachment_format(uint32_t metal, tex::Aspect aspect)
{
    using F = tex::Format;
    if (!metal)
        return rop::PixelFormat::Invalid;
    const auto key = tex::metalKey(metal);
    const auto plane = tex::planeProjection(metal, key == F::depth32_stencil8 && aspect == tex::Aspect::stencil,
                                            aspect);
    if (!plane || (aspect == tex::Aspect::all && plane->selection.aspect != uint8_t(tex::AspectMask::color)))
        throw std::invalid_argument("Metal attachment does not have the requested Direct format aspect");

    // X24 reads the stencil byte of a packed word. As an attachment it
    // needs the same RB depth base and aspect masks as the parent.
    if (plane->physical == F::x24_stencil8)
        return rop::PixelFormat::Depth24Unorm_Stencil8;
    // Packed actions and split D32S8 still match the pipeline's combined
    // declaration. X32 binds an independent S8 surface.
    const auto format = key == F::depth24_stencil8 || key == F::depth32_stencil8 ? *key : plane->physical;
    const auto ropFormat = tex::ropFormat<rop::PixelFormat>(format);
    if (!ropFormat)
        throw std::invalid_argument("Metal format has no Direct render attachment encoding");
    return *ropFormat;
}

rop::PixelFormat stencil_format(uint32_t metal)
{
    return attachment_format(metal, tex::Aspect::stencil);
}

void set_attachment(std::optional<Attachment>& out, const piano_render_attachment& input,
                    tex::Aspect aspect = tex::Aspect::all)
{
    if (!input.format)
        return;
    if (input.load > 2 || input.store > 3 || input.format > UINT16_MAX)
        throw std::invalid_argument("unrepresentable Metal attachment state");
    auto& value = out.emplace();
    value.format = attachment_format(input.format, aspect);
    value.load = tiler::LoadAction(input.load);
    value.store = tiler::StoreAction(input.store);
    value.backing = surface(input.backing);
    value.resolve = surface(input.resolve);
    std::ranges::copy(input.clear, value.clear.begin());
    value.clear_mask = uint8_t(input.clear_mask ? input.clear_mask : 15);
}

gfx::ShaderSource source(const piano_render_shader& input, bool required = true)
{
    if (!required && !input.bytes && !input.length && !input.entry)
        return {};
    if (!input.bytes || !input.length || !input.entry)
        throw std::invalid_argument("missing Metal shader or entrypoint");
    return {.bytes = {static_cast<const uint8_t*>(input.bytes), input.length}, .entry = input.entry,
            .content_hash = input.content_hash};
}

std::vector<FunctionConstant> constants(const piano_render_shader& input)
{
    if (input.constant_count && !input.constants)
        throw std::invalid_argument("missing Metal function constants");
    std::vector<FunctionConstant> result;
    for (size_t i = 0; i < input.constant_count; ++i) {
        const auto& item = input.constants[i];
        if (!item.bytes || !item.length)
            throw std::invalid_argument("missing Metal function constant bytes");
        result.push_back({item.index, item.metal_data_type,
                          {static_cast<const std::byte*>(item.bytes), item.length},
                          item.name ? item.name : ""});
    }
    return result;
}

RenderStage stage_id(uint32_t id)
{
    static_assert(PIANO_RENDER_VERTEX == uint32_t(RenderStage::Vertex) &&
                  PIANO_RENDER_FRAGMENT == uint32_t(RenderStage::Fragment));
    if (id > PIANO_RENDER_FRAGMENT)
        throw std::invalid_argument("invalid direct render stage");
    return RenderStage(id);
}

StageResources& stage(piano_render_encoder* encoder, uint32_t id)
{
    auto& value = ref(encoder).value;
    return stage_id(id) == RenderStage::Vertex ? value.vertex() : value.fragment();
}

// The same texture descriptor apart from its memory, which the caller compares resolved: a freed
// buffer handle's address can come back for another buffer.
bool same_description(const piano_render_texture_desc& a, const piano_render_texture_desc& b)
{
    static_assert(std::has_unique_object_representations_v<piano_render_texture_desc> &&
                  offsetof(piano_render_texture_desc, memory) == 0);
    constexpr size_t scalars = offsetof(piano_render_texture_desc, format);
    return !std::memcmp(reinterpret_cast<const char*>(&a) + scalars, reinterpret_cast<const char*>(&b) + scalars,
                        sizeof(a) - scalars);
}

tex::Format texture_format(uint32_t format, uint32_t code = 0, uint32_t plane = 0)
{
    const auto key = tex::metalKey(format);
    if (!key)
        throw std::invalid_argument("unsupported Metal texture format");
    if (tex::plane_encoding(code, 0).valid_bits) {
        const auto projected = tex::planeProjection(code, plane, tex::Aspect::all);
        const auto& viewCaps = tex::requireCaps(*key);
        if (!projected || viewCaps.aspects != uint8_t(tex::AspectMask::color) ||
            viewCaps.bw > 1 || viewCaps.bh > 1)
            throw std::invalid_argument("Metal texture view is incompatible with the surface plane layout");
    }
    // The projection validates the carrier plane; pitch and plane-allocation
    // bounds are enforced by TextureLayout. The Metal key determines the view's
    // sample type and transfer function (including width-scaled color/uint views).
    return *key;
}

struct TransportBridge {
    explicit TransportBridge(const piano_render_transport& table) : callbacks(table)
    {
        if (callbacks.retain)
            callbacks.retain(callbacks.context);
    }
    ~TransportBridge()
    {
        if (callbacks.release)
            callbacks.release(callbacks.context);
    }

    piano_render_transport callbacks;
};

rop::StencilDescriptor stencil(const piano_render_stencil& state)
{
    return {rop::CompareFunction(state.compare), rop::StencilOperation(state.stencil_fail),
            rop::StencilOperation(state.depth_fail), rop::StencilOperation(state.depth_pass),
            state.read_mask, state.write_mask};
}

} // namespace

MetalBackend::MetalBackend(mach_port_t service)
    : transport(a830::detail::open_plugin_iokit(service))
{
    NativeAdrenoAbiDeviceInfo info{};
    IovaWindow upper{};
    if (transport->query(NativeAdrenoMethodGetDeviceInfo, info) != kIOReturnSuccess ||
        !native_adreno_direct_partition(info.va_start, info.va_size, 4096, &upper.base, &upper.bytes))
        throw std::runtime_error("cannot partition the shared PianoA830 IOVA window");
    compute = std::make_unique<Engine>(transport, upper);
    render = new piano_render_engine{DirectRenderEngine(transport, {info.va_start, upper.base - info.va_start})};
}

MetalBackend::~MetalBackend() { piano_render_engine_destroy(render); }

RenderBuffer piano::a830::render::unwrap(const piano_render_buffer* buffer)
{
    return buffer ? buffer->value : RenderBuffer{};
}

piano_render_buffer* piano::a830::render::wrap(RenderBuffer buffer)
{
    return new piano_render_buffer{std::move(buffer)};
}

DirectRenderEngine& piano::a830::render::unwrap(piano_render_engine* engine) { return ref(engine).value; }
const RenderCommands& piano::a830::render::unwrap(const piano_render_commands* commands) { return ref(commands).value; }
const RenderEncoder& piano::a830::render::unwrap(const piano_render_encoder* encoder) { return ref(encoder).value; }

int piano_render_enabled(void) { return enabled(); }
const char* piano_render_last_error(void) { return error.data(); }

void piano_render_pipeline_defaults(piano_render_pipeline_desc* desc)
{
    if (!desc)
        return;
    *desc = {};
    desc->samples = 1;
    desc->sample_mask = 0xffff;
    desc->amplification_max = 1;
    for (auto& layout : desc->layouts) {
        layout.step_function = 1;
        layout.step_rate = 1;
    }
    for (auto& blend : desc->blend)
        blend = {0, 0xf, 0, 0, 4, 5, 1, 0};
}

void piano_render_pass_defaults(piano_render_pass_desc* desc)
{
    if (desc) {
        *desc = {};
        desc->layers = 1;
        desc->samples = 1;
    }
}

int piano_render_engine_create(uint32_t connection, uint64_t iova_base, uint64_t iova_bytes,
                               piano_render_engine** out)
{
    return create(out, [&] {
        if (!connection || !iova_bytes)
            throw std::invalid_argument("render requires an open connection and a reserved IOVA aperture");
        return new piano_render_engine{DirectRenderEngine(connection, {iova_base, iova_bytes})};
    });
}

int piano_render_engine_create_with_transport(const piano_render_transport* raw,
                                              uint64_t iova_base, uint64_t iova_bytes,
                                              piano_render_engine** out)
{
    return create(out, [&] {
        const auto& input = ref(raw);
        if (!input.call || !input.map_cpu || !input.unmap_cpu || !iova_bytes ||
            bool(input.retain) != bool(input.release))
            throw std::invalid_argument("incomplete render transport or IOVA aperture");
        auto bridge = std::make_shared<TransportBridge>(input);
        SharedTransport transport{
            .context = bridge.get(),
            .call = [](void* context, unsigned method, const void* in, size_t bytes, void* out, size_t* used) {
                const auto& c = static_cast<TransportBridge*>(context)->callbacks;
                return c.call(c.context, method, in, bytes, out, used);
            },
            .map_cpu = [](void* context, unsigned token, bool coherent, uintptr_t* address, size_t* bytes) {
                const auto& c = static_cast<TransportBridge*>(context)->callbacks;
                return c.map_cpu(c.context, token, coherent, address, bytes);
            },
            .unmap_cpu = [](void* context, unsigned token, uintptr_t address) {
                const auto& c = static_cast<TransportBridge*>(context)->callbacks;
                return c.unmap_cpu(c.context, token, address);
            },
            .lifetime = bridge,
        };
        return new piano_render_engine{DirectRenderEngine(std::move(transport), {iova_base, iova_bytes})};
    });
}

void piano_render_engine_destroy(piano_render_engine* engine) { delete engine; }

int piano_render_buffer_allocate(piano_render_engine* engine, size_t bytes, piano_render_buffer** out)
{
    return create(out, [&] { return new piano_render_buffer{ref(engine).value.allocate(bytes)}; });
}

static int import_buffer(piano_render_engine* engine, void* pages, size_t bytes, uint8_t read_only,
                         uint64_t cpu_tag, void* owner, void (*retain)(void*),
                         void (*release)(void*), piano_render_buffer** out, bool linear_image)
{
    return create(out, [&] {
        if (!pages || !bytes || !owner || !retain || !release)
            throw std::invalid_argument("render import requires pages and lifetime callbacks");
        auto& device = ref(engine).value;
        retain(owner);
        std::shared_ptr<const void> lifetime(owner, [release](const void* value) {
            release(const_cast<void*>(value));
        });
        const auto storage = std::span(static_cast<std::byte*>(pages), bytes);
        if (linear_image)
            return new piano_render_buffer{device.import_linear_image(storage, std::move(lifetime))};
        return new piano_render_buffer{device.import(storage, std::move(lifetime), read_only != 0, cpu_tag)};
    });
}

int piano_render_buffer_import(piano_render_engine* engine, void* pages, size_t bytes, uint8_t read_only,
                               uint64_t cpu_tag, void* owner, void (*retain)(void*),
                               void (*release)(void*), piano_render_buffer** out)
{
    return import_buffer(engine, pages, bytes, read_only, cpu_tag, owner, retain, release, out, false);
}

extern "C" int piano_render_import_linear_image(piano_render_engine* engine, void* pages, size_t bytes, void* owner,
    void (*retain)(void*), void (*release)(void*), piano_render_buffer** out)
{
    return import_buffer(engine, pages, bytes, false, 0, owner, retain, release, out, true);
}

void* piano_render_buffer_contents(piano_render_buffer* buffer)
{
    return buffer ? buffer->value.contents().data() : nullptr;
}

void piano_render_buffer_destroy(piano_render_buffer* buffer) { delete buffer; }

int piano::a830::render::create_linked_pipeline(piano_render_engine* engine,
    const piano_render_pipeline_desc* raw, piano_render_pipeline** out,
    std::span<const LinkedAirFunction> vertex, std::span<const LinkedAirFunction> fragment,
    std::optional<uint32_t> stencil, const DirectShaderArchiveAccess& archive)
{
    return create(out, [&] {
        const auto& desc = ref(raw);
        PipelineDescriptor descriptor;
        descriptor.vertex_links = vertex;
        descriptor.fragment_links = fragment;
        descriptor.vertex = source(desc.vertex, true);
        descriptor.fragment = source(desc.fragment, false);
        if (descriptor.fragment.bytes.empty() && desc.fragment.constant_count)
            throw std::invalid_argument("fragment function constants require a fragment shader");
        auto vs = constants(desc.vertex), fs = constants(desc.fragment);
        descriptor.vertex_constants = vs;
        descriptor.fragment_constants = fs;
        descriptor.formats.samples = desc.samples;
        descriptor.formats.depth_format = desc.depth_format;
        descriptor.formats.amplification_max = std::max(1u, desc.amplification_max);
        descriptor.formats.amplification_count = desc.amplification_count;
        descriptor.formats.rasterizer_discard = desc.rasterizer_discard;
        for (size_t i = 0; i < std::size(desc.extended_range); ++i)
            descriptor.formats.extended[i].range = desc.extended_range[i];
        if (stencil)
            descriptor.stencil_format = stencil_format(*stencil);
        descriptor.blend.alpha_to_coverage = desc.alpha_to_coverage;
        descriptor.blend.alpha_to_one = desc.alpha_to_one;
        descriptor.blend.sample_mask = desc.sample_mask;
        descriptor.blend.logic_operation = rop::LogicOperation(desc.logic_operation);
        descriptor.formats.point_coord_lower_left = desc.point_coord_lower_left;
        for (size_t i = 0; i < descriptor.formats.color_formats.size(); ++i) {
            descriptor.formats.color_formats[i] = desc.color_formats[i];
            const auto& b = desc.blend[i];
            descriptor.blend.attachments[i] = {
                bool(b.enabled), rop::BlendOperation(b.rgb_operation), rop::BlendOperation(b.alpha_operation),
                rop::BlendFactor(b.source_rgb), rop::BlendFactor(b.destination_rgb),
                rop::BlendFactor(b.source_alpha), rop::BlendFactor(b.destination_alpha), b.write_mask};
        }
        for (size_t i = 0; i < descriptor.attributes.size(); ++i) {
            const auto& a = desc.attributes[i];
            const auto& l = desc.layouts[i];
            if (a.format > UINT8_MAX || l.step_function > UINT8_MAX)
                throw std::invalid_argument("unrepresentable Metal vertex format or step function");
            descriptor.attributes[i] = {vfd::VertexFormat(a.format), a.offset, a.buffer_index};
            descriptor.layouts[i] = {l.stride, vfd::StepFunction(l.step_function), l.step_rate};
        }
        if (const auto& raw_tess = desc.tessellation; raw_tess.max_factor) {
            auto& tess = descriptor.formats.tessellation;
            tess.max_factor = raw_tess.max_factor;
            tess.partition_mode = raw_tess.partition_mode;
            tess.factor_step_function = raw_tess.factor_step_function;
            tess.output_winding = raw_tess.output_winding;
            tess.control_point_index_type = raw_tess.control_point_index_type;
            tess.factor_scale = raw_tess.factor_scale_enabled;
            for (size_t i = 0; i < tess.attributes.size(); ++i) {
                const auto& a = desc.attributes[i];
                if (!a.format)
                    continue;
                tess.attributes[i] = {a.format, a.offset, a.buffer_index};
                const auto& l = desc.layouts[a.buffer_index < 31 ? a.buffer_index : 0];
                tess.buffers.at(a.buffer_index) = {l.stride, l.step_function, l.step_rate};
            }
        }
        return new piano_render_pipeline{ref(engine).value.create_render_pipeline(descriptor, archive)};
    });
}

int piano_render_pipeline_create(piano_render_engine* engine, const piano_render_pipeline_desc* raw,
                                 piano_render_pipeline** out)
{
    return create_linked_pipeline(engine, raw, out, {}, {}, std::nullopt, {});
}

int piano_render_pipeline_create_with_stencil(piano_render_engine* engine, const piano_render_pipeline_desc* raw,
                                              uint32_t stencil_format, piano_render_pipeline** out)
{
    return create_linked_pipeline(engine, raw, out, {}, {}, stencil_format, {});
}

void piano_render_pipeline_destroy(piano_render_pipeline* pipeline) { delete pipeline; }

void piano_render_pipeline_imageblock(const piano_render_pipeline* pipeline, uint32_t* bytes, uint32_t* alignment)
{
    const auto cell = pipeline->value.imageblock();
    *bytes = cell.bytes;
    *alignment = std::max(cell.alignment, 1u);
}

int piano_render_begin(const piano_render_pass_desc* raw, piano_render_encoder** out)
{
    return create(out, [&] {
        const auto& desc = ref(raw);
        if (desc.mode > PIANO_RENDER_GMEM)
            throw std::invalid_argument("invalid direct render mode");
        return new piano_render_encoder{RenderEncoder([&] {
            RenderPass pass{.width = desc.width, .height = desc.height, .layers = desc.layers,
                            .samples = desc.samples, .mode = Mode(desc.mode),
                            .latency_sensitive = bool(desc.latency_sensitive),
                            .prefer_gmem = bool(desc.prefer_gmem), .stage_samples = bool(desc.stage_samples)};
            if (desc.has_render_area)
                pass.render_area = tiler::Rect{desc.x, desc.y, desc.area_width, desc.area_height};
            for (size_t i = 0; i < pass.colors.size(); ++i)
                set_attachment(pass.colors[i], desc.colors[i]);
            set_attachment(pass.depth, desc.depth, tex::Aspect::depth);
            set_attachment(pass.stencil, desc.stencil, tex::Aspect::stencil);
            // Bounds: the descriptor holds eight positions.
            if (desc.sample_position_count > std::size(desc.sample_positions))
                throw std::invalid_argument("more sample positions than the pass descriptor holds");
            pass.sample_position_count = desc.sample_position_count;
            for (uint32_t i = 0; i < desc.sample_position_count; ++i)
                pass.sample_positions[i] = {desc.sample_positions[i][0], desc.sample_positions[i][1]};
            if (desc.shading_rates.buffer)
                pass.rates = {view(desc.shading_rates), desc.rates_width, desc.rates_height, desc.rates_pitch};
            merge_packed_actions(pass);
            return pass;
        })};
    });
}

void piano_render_encoder_destroy(piano_render_encoder* encoder) { delete encoder; }

int piano_render_set_pipeline(piano_render_encoder* encoder, const piano_render_pipeline* pipeline)
{
    return result([&] { ref(encoder).value.set_pipeline(ref(pipeline).value); });
}

int piano_render_set_buffer(piano_render_encoder* encoder, uint32_t id, uint32_t slot,
                            piano_render_view buffer)
{
    if (id == PIANO_RENDER_VERTEX)
        return piano_render_set_vertex_buffer(encoder, slot, buffer, PIANO_RENDER_VERTEX_STRIDE_DYNAMIC);
    return result([&] { stage(encoder, id).buffers.at(slot) = view(buffer); });
}

int piano_render_set_vertex_buffer(piano_render_encoder* encoder, uint32_t slot,
                                   piano_render_view buffer, uint32_t attribute_stride)
{
    return result([&] {
        auto& vertex = ref(encoder).value.vertex();
        vertex.buffers.at(slot) = view(buffer);
        vertex.attribute_strides.at(slot) = attribute_stride == PIANO_RENDER_VERTEX_STRIDE_DYNAMIC
            ? std::nullopt : std::optional{attribute_stride};
    });
}

void piano::a830::render::set_indirect_resources(piano_render_encoder* encoder, unsigned id,
                                                std::shared_ptr<const IndirectResources> arguments)
{
    stage(encoder, id).indirect = std::move(arguments);
}

bool piano::a830::render::looks_up_textures(const piano_render_pipeline* pipeline, unsigned id)
{
    const auto program = stage_id(id) == RenderStage::Vertex ? gfx::Program::RenderingVertex : gfx::Program::Fragment;
    return std::ranges::any_of(pipeline->value.resources(program), [](const auto& r) { return r.kind == GFX_IMAGE_IDS; });
}

int piano_render_set_texture(piano_render_encoder* encoder, uint32_t id, uint32_t slot,
                             const piano_render_texture_desc* desc)
{
    return result([&] {
        auto& target = ref(encoder).value;
        const auto stage = stage_id(id);
        auto& described = encoder->described[size_t(stage)];
        const auto* bound = target.bindings(stage).textures.at(slot);
        if (!desc) {
            target.clear_texture(stage, slot);
            return;
        }
        const auto storage = view(desc->memory);
        // Metal clients bind the same texture again for many draws: its record, and the snapshots
        // that name it, stay.
        if (bound && described[slot] && same_description(*described[slot], *desc) &&
            std::get<SampledTexture>(*bound).storage == storage)
            return;
        if (desc->mode > 2)
            throw std::invalid_argument("invalid direct texture layout mode");
        tex::TextureSpec spec{.format = texture_format(desc->format, desc->surface_code, desc->plane),
            .type = desc->volume_depth ? tex::TextureType::d3 : desc->type ? tex::TextureType(desc->type - 1) :
                    (desc->layers > 1 ? tex::TextureType::d2_array : tex::TextureType::d2),
            .mode = tex::LayoutMode(desc->mode), .width = desc->width, .height = desc->height,
            .depth = desc->volume_depth ? desc->volume_depth : desc->depth ? desc->depth : 1,
            .layers = desc->layers, .mip_levels = desc->levels, .samples = desc->samples,
            .every_level_tiled = desc->every_level_tiled != 0};
        if (desc->row_pitch || spec.type == tex::TextureType::buffer)
            spec.linear_import = tex::LinearImport{desc->row_pitch, desc->plane_offset, desc->surface_code, desc->plane, true};
        tex::ComponentMapping swizzle = tex::identity_swizzle;
        if (desc->swizzle[0] | desc->swizzle[1] | desc->swizzle[2] | desc->swizzle[3]) {
            for (unsigned i = 0; i < swizzle.size(); ++i) {
                if (!desc->swizzle[i] || desc->swizzle[i] > 6)
                    throw std::invalid_argument("invalid direct texture view swizzle");
                swizzle[i] = tex::Swizzle(desc->swizzle[i] - 1);
            }
        }
        if (desc->view_type > uint32_t(tex::TextureType::buffer))
            throw std::invalid_argument("invalid direct texture view type");
        tex::TextureView region{
            .type = desc->view_type ? std::optional{tex::TextureType(desc->view_type - 1)} : std::nullopt,
            .base_mip = desc->base_mip,
            .mip_count = desc->mip_count ? desc->mip_count : tex::remaining,
            .base_layer = desc->base_layer,
            .layer_count = desc->layer_count ? desc->layer_count : tex::remaining,
            .swizzle = swizzle};
        auto layout = tex::TextureLayout::create(spec);
        if (spec.linear_import && spec.format != tex::Format::a8_unorm && storage.offset <= storage.buffer.size())
            layout = layout.bounded(storage.length ? storage.length : storage.buffer.size() - storage.offset);
        const auto* description = target.arena().make<piano_render_texture_desc>(*desc);
        target.set_texture(stage, slot, SampledTexture{storage, layout, region, desc->format_word, desc->writable != 0});
        described[slot] = description;
    });
}

int piano_render_set_texel_buffer(piano_render_encoder* encoder, uint32_t id, uint32_t slot,
                                  const piano_render_texel_buffer_desc* desc)
{
    return result([&] {
        auto& target = ref(encoder).value;
        const auto stage = stage_id(id);
        if (desc)
            target.set_texture(stage, slot, SampledTexelBuffer{view(desc->memory),
                {.format = texture_format(desc->format), .offset = desc->offset,
                 .element_count = desc->element_count,
                 .structure_texels = desc->structure_texels ? desc->structure_texels : 1},
                desc->format_word});
        else
            target.clear_texture(stage, slot);
        encoder->described[size_t(stage)][slot] = nullptr;
    });
}

int piano_render_set_sampler(piano_render_encoder* encoder, uint32_t id, uint32_t slot,
                             const piano_render_sampler_desc* desc)
{
    return result([&] {
        auto& resources = stage(encoder, id);
        auto& sampler = resources.samplers.at(slot);
        if (!desc) {
            sampler.reset();
            resources.sampler_words[slot] = 0;
            return;
        }
        sampler = tex::SamplerSpec{.min_filter = tex::Filter(desc->min_filter),
            .mag_filter = tex::Filter(desc->mag_filter), .mip_filter = tex::MipFilter(desc->mip_filter),
            .s = tex::AddressMode(desc->s), .t = tex::AddressMode(desc->t), .r = tex::AddressMode(desc->r),
            .max_anisotropy = desc->max_anisotropy, .depth_compare = tex::Compare(desc->depth_compare),
            .min_lod = desc->min_lod, .max_lod = desc->max_lod, .lod_bias = desc->lod_bias,
            .normalized_coordinates = bool(desc->normalized_coordinates),
            .border_color = tex::BorderColor(desc->border_color), .reduction = tex::Reduction(desc->reduction)};
        resources.sampler_words[slot] = desc->runtime_word;
    });
}

int piano_render_set_viewport(piano_render_encoder* encoder, double x, double y, double width, double height,
                              double znear, double zfar)
{
    return result([&] { ref(encoder).value.state().viewport = rop::Viewport{x, y, width, height, znear, zfar}; });
}

int piano_render_set_amplification(piano_render_encoder* encoder, uint32_t index, uint32_t layer_offset)
{
    return result([&] {
        ref(encoder).value.state().amplification = {.index = index, .layer = layer_offset};
    });
}

int piano_render_set_other_viewports(piano_render_encoder* encoder, const piano_render_viewport_scissor* others, uint32_t count)
{
    return result([&] {
        auto views = count ? std::make_shared<std::vector<rop::ViewportScissor>>() : nullptr;
        for (uint32_t i = 0; i < count; ++i)
            views->push_back({{others[i].x, others[i].y, others[i].width, others[i].height, others[i].znear, others[i].zfar},
                              {others[i].scissor_x, others[i].scissor_y, others[i].scissor_width, others[i].scissor_height}});
        ref(encoder).value.state().other_viewports = std::move(views);
    });
}

int piano_render_set_scissor(piano_render_encoder* encoder, int32_t x, int32_t y, int32_t width, int32_t height)
{
    return result([&] { ref(encoder).value.state().scissor = rop::ScissorRect{x, y, width, height}; });
}

int piano_render_set_stencil_reference(piano_render_encoder* encoder, uint8_t front, uint8_t back)
{
    return result([&] {
        auto& state = ref(encoder).value.state();
        state.stencil_reference = front;
        state.back_stencil_reference = back;
    });
}

int piano_render_set_blend_color(piano_render_encoder* encoder, float r, float g, float b, float a)
{
    return result([&] { ref(encoder).value.state().blend_color = {r, g, b, a}; });
}

int piano_render_set_depth_stencil(piano_render_encoder* encoder, const piano_render_depth_stencil* raw)
{
    return result([&] {
        const auto& desc = ref(raw);
        ref(encoder).value.state().depth_stencil = {
            bool(desc.depth_write), rop::CompareFunction(desc.depth_compare),
            bool(desc.has_front), bool(desc.has_back), stencil(desc.front), stencil(desc.back)};
    });
}

int piano_render_set_rasterizer(piano_render_encoder* encoder, const piano_render_rasterizer* raw)
{
    return result([&] {
        const auto& desc = ref(raw);
        ref(encoder).value.state().rasterizer = {
            .cull_mode = rop::CullMode(desc.cull_mode), .front_face_winding = rop::Winding(desc.winding),
            .triangle_fill_mode = rop::TriangleFillMode(desc.triangle_fill_mode),
            .depth_clip_mode = rop::DepthClipMode(desc.depth_clip_mode),
            .depth_bias_enabled = desc.depth_bias != 0 || desc.slope_scale != 0,
            .depth_bias = desc.depth_bias, .slope_scale = desc.slope_scale, .clamp = desc.clamp,
            .line_width = desc.line_width};
    });
}

int piano_render_can_stay_open(const piano_render_encoder* encoder, int* open)
{
    return result([&] { ref(open) = DirectRenderEngine::can_stay_open(ref(encoder).value); });
}

int piano_render_targets_match(const piano_render_encoder* into, const piano_render_encoder* next, int* match)
{
    return result([&] { ref(match) = DirectRenderEngine::targets_match(ref(into).value, ref(next).value); });
}

int piano_render_targets_match_actions(const piano_render_encoder* into, const piano_render_encoder* next,
                                       int* match, int* actions)
{
    return result([&] {
        const auto why = DirectRenderEngine::match_targets(ref(into).value, ref(next).value);
        ref(match) = why == DirectRenderEngine::TargetsMatch::match ? 1 : 0;
        ref(actions) = why == DirectRenderEngine::TargetsMatch::actions ? 1 : 0;
    });
}

int piano_render_merge(piano_render_encoder* into, piano_render_encoder* next, int* merged)
{
    return result([&] { ref(merged) = DirectRenderEngine::merge(ref(into).value, ref(next).value); });
}

int piano_render_writes(const piano_render_encoder* encoder, piano_render_view buffer, int* writes)
{
    return result([&] { ref(writes) = DirectRenderEngine::writes(ref(encoder).value, view(buffer).buffer); });
}

int piano_render_split(piano_render_engine* engine, piano_render_encoder* encoder, piano_render_encoder** first)
{
    return create(first, [&] { return new piano_render_encoder{ref(engine).value.split(ref(encoder).value)}; });
}

int piano_render_set_visibility_buffer(piano_render_encoder* encoder, piano_render_view buffer)
{
    return result([&] { ref(encoder).value.set_visibility_buffer(view(buffer)); });
}

int piano_render_set_visibility_result_mode(piano_render_encoder* encoder, uint32_t mode, uint64_t offset)
{
    return result([&] {
        if (mode > PIANO_RENDER_VISIBILITY_COUNTING)
            throw std::invalid_argument("invalid direct visibility result mode");
        ref(encoder).value.set_visibility_result_mode(VisibilityMode(mode), offset);
    });
}

int piano_render_set_visibility_result_type(piano_render_encoder* encoder, uint32_t type)
{
    return result([&] {
        if (type > PIANO_RENDER_VISIBILITY_ACCUMULATE)
            throw std::invalid_argument("invalid direct visibility result type");
        ref(encoder).value.set_visibility_accumulate(type == PIANO_RENDER_VISIBILITY_ACCUMULATE);
    });
}

int piano_render_memory_barrier(piano_render_encoder* encoder, uint32_t scope, uint32_t after_stages,
                                uint32_t before_stages)
{
    return result([&] { ref(encoder).value.memory_barrier(scope, after_stages, before_stages); });
}

int piano_render_draw(piano_render_encoder* encoder, const piano_render_draw_desc* raw)
{
    return render::draw(encoder, raw, nullptr);
}

int render::draw(piano_render_encoder* encoder, const piano_render_draw_desc* raw, const BufferView* indices)
{
    return result([&] {
        const auto& desc = ref(raw);
        if (desc.primitive > 4 || desc.index_type > 2)
            throw std::invalid_argument("invalid direct render primitive or index type");
        ref(encoder).value.draw({.indirect = desc.indirect.buffer != nullptr,
            .primitive = vfd::PrimitiveType(desc.primitive), .index_type = vfd::IndexType(desc.index_type),
            .vertex_count = desc.count, .instance_count = desc.instances, .base_vertex = desc.base_vertex,
            .base_instance = desc.base_instance, .first_index = desc.first_index,
            .args_offset = desc.args_offset},
            indices ? *indices : view(desc.indices), view(desc.indirect),
            desc.primitive_restart, desc.provoking_vertex_last);
    });
}

int piano_render_draw_patches(piano_render_encoder* encoder, const piano_render_patch_draw_desc* raw)
{
    return result([&] {
        const auto& desc = ref(raw);
        ref(encoder).value.draw_patches({.indirect = desc.indirect.buffer != nullptr,
            .vertex_count = desc.patch_count, .instance_count = desc.instances,
            .base_vertex = desc.first_patch, .base_instance = desc.base_instance, .args_offset = desc.args_offset},
            {.factors = view(desc.factors), .instance_stride = desc.factor_instance_stride,
             .factor_scale = desc.factor_scale, .patch_indices = view(desc.patch_indices),
             .control_point_indices = view(desc.control_point_indices)}, view(desc.indirect),
            desc.provoking_vertex_last);
    });
}

int render::draw_indexed_batch(piano_render_encoder* encoder, std::span<const IndexedDraw> batch)
{
    return result([&] { ref(encoder).value.draw_indexed_batch(batch); });
}

int render::draw_recorded(piano_render_encoder* encoder, const BufferView& record, const RecordedDraw& draw,
                          bool provoking_vertex_last)
{
    return result([&] { ref(encoder).value.draw_recorded(record, draw, provoking_vertex_last); });
}

int piano_render_end(piano_render_engine* engine, const piano_render_encoder* encoder,
                     piano_render_commands** out)
{
    return create(out, [&] {
        return new piano_render_commands{ref(engine).value.encode(ref(encoder).value)};
    });
}

void piano_render_commands_destroy(piano_render_commands* commands) { delete commands; }

int piano_render_submit(piano_render_engine* engine, const piano_render_commands* commands,
                        const piano_render_present_desc* desc, uint64_t* fence)
{
    return result([&] {
        auto& renderer = ref(engine).value;
        if (fence)
            *fence = 0;
        std::optional<PresentRequest> request;
        if (desc) {
            if (!desc->swap)
                throw std::invalid_argument("missing direct render swap callback");
            request = PresentRequest{.source = view(desc->source),
                .surface = {desc->pixel_format, desc->width, desc->height, desc->offset,
                            desc->row_pitch, desc->length, desc->plane_count,
                            present::Layout(desc->layout), bool(desc->half_encoded)},
                .scanout = {desc->scanout_width, desc->scanout_height, desc->scanout_row_pitch, desc->scanout_length},
                .gate = {bool(desc->dpu_reachable), bool(desc->lossless_plane0), bool(desc->fetch_opaque),
                         bool(desc->lease_acquired), bool(desc->generation_verified)},
                .swap = [desc](const present::Plan& plan, uint64_t render_fence, const BufferView& source) {
                    const auto& d = plan.dispatch;
                    if (desc->swap(desc->context, uint32_t(plan.action), render_fence,
                                   source.buffer.gpu_address() + source.offset + desc->offset,
                                   d.params.src_stride_bytes, d.params.dst_stride_bytes,
                                   d.groups[0], d.groups[1], d.threads[0], d.threads[1]))
                        throw std::runtime_error("direct render swap failed");
                }};
        }
        const uint64_t completed = renderer.submit(ref(commands).value, request ? &*request : nullptr);
        if (fence)
            *fence = completed;
    });
}
