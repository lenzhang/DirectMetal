// SPDX-License-Identifier: MIT

use std::ffi::{CStr, CString, c_char, c_void};
use std::panic::catch_unwind;
use std::slice;

pub(crate) mod library_cache {
    include!("../air/LibraryCache.rs");
}

use metal2vulkan::{
    Budget,
    device::{
        ApiVersion, Device, DeviceDescription, DevicePolicy, FormatProperties, HandleDomain, PointerDomain,
        ResidencyPolicy, VkExtension, VkFeature,
    },
    library::{Function, FunctionStage, Library},
    metal::{DataType, PatchType, PixelFormat, TessellationControlPointIndexType, TessellationFactorStepFunction,
            TessellationPartitionMode, VertexFormat, VertexStepFunction, Winding, vertex::vk_vertex_format},
    pipeline::{
        BindingSource, BufferForm, BufferKind, ColorAttachmentDescriptor, FunctionDescriptor,
        HandleClass, ImageAccess, ImageblockMechanism, LoweringInputs, MeshPipelineDescriptor, PatchDomain, PipelineInterface, PipelineLayout,
        PushField, PushLoc, RenderPipeline, RenderPipelineDescriptor, SamplerRef, SlotInterface,
        SpecKey, Stage, StageModule, StageSource, SyntheticBinding, TessellationDescriptor, VertexAttributeDescriptor,
        VertexBufferLayoutDescriptor, VertexDescriptor, VertexFetch, VertexFetchProjection, VertexStride,
    },
    vk,
};

// The front end mints the resource IDs, slot in the low word, and the engine writes the tables
// (HandleTable.hpp): a shader reads an ID's one row instead of searching for it.
pub(crate) fn device_policy() -> DevicePolicy {
    let mut policy = DevicePolicy::UNTRUSTED;
    policy.pointer_domain = PointerDomain::CompactResidentTable;
    policy.handle_domain = HandleDomain::SlottedTable;
    policy.residency = ResidencyPolicy::Device;
    policy
}

const UNUSED: u32 = u32::MAX;
// GFX_VERTEX_ATTRIBUTES in air.h: Metal's attribute indices 0..30, inside the 32 VFD slots.
const VERTEX_ATTRIBUTES: usize = 31;
// GFX_TEXTURE_SLOTS and GFX_SAMPLER_SLOTS (air.h): Metal's texture and sampler argument tables per stage.
const TEXTURE_SLOTS: u32 = 31;
const SAMPLER_SLOTS: u32 = 16;
const BUFFER: u32 = 0;
const BLOB: u32 = 1;
const TEXTURE: u32 = 2;
const SAMPLER: u32 = 3;
const COMBINED: u32 = 4;
const ARGUMENTS: u32 = 5;
const IMAGE_IDS: u32 = 6;
const SAMPLER_IDS: u32 = 7;
const IMAGE_HEAP: u32 = 8;
const SAMPLER_HEAP: u32 = 9;
const INPUT_ATTACHMENT: u32 = 10;
const STORAGE_IMAGE: u32 = 11;
const STORAGE_IMAGE_WRITE: u32 = 12;

// gfx_hull_buffer (air.h), by the control stage's binding symbol.
fn hull_buffer(binding: SyntheticBinding) -> Option<u32> {
    match binding {
        SyntheticBinding::TessellationFactors => Some(0),
        SyntheticBinding::PatchIndices => Some(1),
        SyntheticBinding::ControlPointIndices => Some(2),
        _ => None,
    }
}
// GFX_TESS_FACTOR_OFFSET.. (air.h), in the order of the translator's control::PUSH_FIELDS.
const HULL_WORDS: [u32; 6] = [13, 14, 15, 16, 17, 18];
// The control stage's push range (control::PUSH_BYTES). A patch pipeline's device has room for it
// after the vertex and fragment windows (128 bytes): each stage has a data block of its own here,
// so the range costs no push constant of the others.
const HULL_PUSH_BYTES: u32 = 4 * HULL_WORDS.len() as u32;

#[repr(C)]
struct PatchAttribute {
    format: u32,
    offset: u32,
    buffer: u32,
}
#[repr(C)]
struct PatchBuffer {
    stride: u32,
    step_function: u32,
    step_rate: u32,
}
#[repr(C)]
struct Tessellation {
    max_factor: u32,
    partition_mode: u32,
    factor_step_function: u32,
    output_winding: u32,
    control_point_index_type: u32,
    factor_scale: u32,
    attributes: [PatchAttribute; 31],
    buffers: [PatchBuffer; 31],
}

#[repr(C)]
struct Options {
    samples: u32,
    color_formats: [u32; 8],
    depth_format: u32,
    // Vertex amplification: the pipeline's maxVertexAmplificationCount (1: none) and the count
    // this pipeline is compiled for, the value of [[amplification_count]]; zero: an ordinary pipeline.
    amplification_max: u32,
    amplification_count: u32,
    tessellation: *const Tessellation,
}
#[repr(C)]
struct Resource {
    set: u32,
    binding: u32,
    kind: u32,
    buffer: u32,
    texture: u32,
    sampler: u32,
    sampler_word: u32,
    heap_index: u32,
    min_lod: f32,
    max_lod: f32,
    lod_bias: f32,
    anisotropy: u32,
}
#[repr(C)]
struct Word {
    offset: u32,
    kind: u32,
    slot: u32,
    mask: u32,
}
#[repr(C)]
struct Spec {
    id: u32,
    size: u32,
    value: u64,
}
#[repr(C)]
struct AirStage {
    words: *const u32,
    word_count: usize,
    entry: *const c_char,
    resources: *const Resource,
    resource_count: usize,
    push: *const Word,
    push_count: usize,
    arguments: *const Word,
    argument_count: usize,
    spec: *const Spec,
    spec_count: usize,
    blob: *const u8,
    blob_bytes: usize,
    bindings: u32,
    writes: u32,
    heap_slots: u32,
    force_sample_shading: u32,
    attributes: [u32; VERTEX_ATTRIBUTES],
    amplification: u32,
    no_memory_writes: u32,
    second_output: u32,
    negative_one_to_one: u32,
    patch_type: u32,
    control_points: u32,
    push_base: u32,
    tail_buffers: u32,
    float_attributes: u32,
    imageblock_bytes: u32,
    imageblock_alignment: u32,
    extended: [[u8; 8]; 8],
    export_flags: u32,
}
const STAGE_COUNT: usize = 4; // GFX_STAGE_COUNT: vertex, fragment, patch vertex, hull.
type Consumer = unsafe extern "C" fn(*mut c_void, *const *const AirStage) -> i32;

fn device() -> Result<Device, String> {
    pipeline_device(false, false)
}

// The device of one pipeline. A patch pipeline's has push range for the control stage as well, and
// subgroups in the evaluation stage.
fn pipeline_device(patch: bool, mesh: bool) -> Result<Device, String> {
    let mut desc = DeviceDescription::new(ApiVersion::V1_2);
    desc.features.extend([
        VkFeature::IndependentBlend,
        VkFeature::BufferDeviceAddress,
        VkFeature::ShaderBufferInt64Atomics,
        VkFeature::RuntimeDescriptorArray,
        VkFeature::DescriptorBindingPartiallyBound,
        VkFeature::DescriptorBindingSampledImageUpdateAfterBind,
        VkFeature::ShaderSampledImageArrayNonUniformIndexing,
        // Storage textures in texture slots, as the compute profile (air/air.rs) and Turnip
        // (tu_device.cc:479-482 at ede73731) answer them: ir3 loads and stores a formatless image
        // through its descriptor's format, and the graphics compiler binds the slot's storage
        // descriptor bindlessly. Not DescriptorBindingStorageImageUpdateAfterBind nor
        // ShaderStorageImageArrayNonUniformIndexing (Turnip has both): the graphics heap holds
        // sampled descriptors only, so an argument-buffer storage texture is refused at the
        // translator ("ArgumentBufferTextures") instead of reaching a heap that cannot hold it.
        VkFeature::ShaderStorageImageExtendedFormats,
        VkFeature::ShaderStorageImageReadWithoutFormat,
        VkFeature::ShaderStorageImageWriteWithoutFormat,
        VkFeature::ImageCubeArray,
        // min_lod_clamp() of a sample call, as the compute profile: ir3 has the operand (nir_tex_src_min_lod).
        VkFeature::ShaderResourceMinLod,
        VkFeature::ShaderResourceResidency,
        // Vertex buffer state and bounds are supplied by the direct VFD caller.
        VkFeature::RobustBufferAccess,
        VkFeature::SampleRateShading,
        VkFeature::ShaderInt64,
        VkFeature::UniformBufferStandardLayout,
        VkFeature::VertexPipelineStoresAndAtomics,
        VkFeature::FragmentStoresAndAtomics,
        VkFeature::GeometryShader,
        VkFeature::RasterizationOrderColorAttachmentAccess,
        // Shader clip and cull distances: ir3 exports VARYING_SLOT_CLIP_DIST0/1 (four each) and
        // the emitter programs PC_VS_CNTL, VPC_VS_CLIP_CULL_CNTL and GRAS_CL_VS_CLIP_CULL_DISTANCE
        // from them. The same eight distances Turnip answers (maps' DaVinci::elevated* on Step 74).
        VkFeature::ShaderClipDistance,
        VkFeature::ShaderCullDistance,
        // Vertex amplification ([[amplification_id]] is ViewIndex): Turnip's multiview on this
        // generation, whose limit is its MAX_VIEWS (Weather's vfx-default shaders on Step 74).
        // Direct draws each amplification as a draw of its own; six is the count it can draw.
        VkFeature::Multiview,
        // A vertex function's [[render_target_array_index]] (Vulkan Layer): the emitter programs
        // PC_VS_CNTL.layer, VPC_VS_SIV_CNTL and GRAS_SU_VS_SIV_CNTL from it, and an amplified
        // vertex function writes the amplification's slice through the same output.
        VkFeature::ShaderOutputLayer,
        // Its [[viewport_array_index]] (Vulkan ViewportIndex), through the same registers' view fields. Not
        // MultiViewport: with it the translator asks for a geometry stage where the vertices of one primitive
        // may name different viewports, and Direct has none; without it such a function draws into viewport 0.
        VkFeature::ShaderOutputViewportIndex,
        // A fragment function's second colour of attachment 0 ([[color(0), index(1)]]), which the
        // Source1 blend factors read: ir3 exports it as output 1, and the emitter sets
        // DUAL_COLOR_IN_ENABLE (Skia Graphite's coverage blends in Chromium).
        VkFeature::DualSrcBlend,
        // Post-tessellation vertex functions: the translator links a vertex and a control stage of
        // its own before the function, which becomes the evaluation stage, as Turnip compiles them
        // (HS and DS through a shared factor and parameter buffer, tu6_emit_tess_consts). An
        // amplified one is drawn once per amplification like any vertex function here.
        VkFeature::TessellationShader,
        VkFeature::MultiviewTessellationShader,
        // A fragment function's [[barycentric_coord]]: the graphics compiler gives the weights to the vertices
        // in the draw's order, with a number of each vertex from the vertex stage (DirectBarycentricNir.h).
        VkFeature::FragmentShaderBarycentric,
    ]);
    desc.extensions.insert(VkExtension::KhrFragmentShaderBarycentric);
    desc.extensions.insert(VkExtension::ExtRasterizationOrderAttachmentAccess);
    // A fragment function's [[stencil]] output: ir3 exports it, and the emitter programs its register, the
    // stencil reference source and late depth and stencil from it, as Turnip does (tu_device.cc:402 at cecc0e96).
    desc.extensions.insert(VkExtension::ExtShaderStencilExport);
    // Fragment-stage subgroups, as Turnip answers them on Gen7+/Gen8 (has_getfiberid:
    // tu_device.cc:978-992 at ede73731) for the stage the direct pipeline compiles them in. Lines
    // below are at cecc0e96, the Mesa the direct path builds. A830 fragment waves are 64 lanes
    // (threadsize_base 64, freedreno_dev_info.py:140; no double threadsize on A8xx): ir3 folds the
    // subgroup size to 64 (ir3_shader.c:1324-1327) and reads the lane with getfiberid
    // (ir3_compiler_nir.c:3169-3173). The translator runs a Metal simdgroup as a 32-lane cluster
    // of that wave. ir3 implements each class: elect, vote any/all, ballot, read_first and
    // read_invocation_cond (ir3_compiler_nir.c:3270-3355), the clustered reduce/scan of the
    // ARITHMETIC and CLUSTERED classes (ir3_lower_subgroups.c:715-745, ir3_compiler_nir.c:
    // 3432-3443), shuffles and relative shuffles with shfl (has_shfl, ir3_compiler.c:312;
    // ir3_lower_subgroups.c:841-878, ir3_compiler_nir.c:3528-3532) and the quad broadcast and
    // swaps with the quad_shuffle instructions (ir3_compiler_nir.c:3357-3390). Quad votes never
    // reach ir3 here: the translator emits none, and nir_lower_subgroups makes them only with one
    // ballot component (nir_lower_subgroups.c:1400; ir3 asks for 4).
    // Fragment group operations that read other lanes run full quads (RequireFullQuadsKHR):
    // ir3 sets need_full_quad from it and the emitter programs lodpixmask (Turnip
    // tu_shader.cc:1974; quad control and maximal reconvergence at tu_device.cc:292-294,
    // 669-672 at ede73731). A fragment [[thread_index_in_simdgroup]] is the 32-lane cluster's
    // lane, getfiberid & 31 (translator patch air/0067). A plain vertex function keeps no
    // subgroups: the binning pass runs another vertex program, and no test of ours or Turnip
    // measured its subgroups against Metal's. A post-tessellation one has no binning program (its
    // pass is sysmem), and its evaluation stage has the subgroups Turnip lists for every graphics
    // stage (tu_device.cc:971-974 at cecc0e96): waves of threadsize_base, 64 lanes, which ir3
    // knows for each stage but fragment and compute (ir3_shader.c:1332-1338). Its quad functions are
    // shuffles, so subgroupQuadOperationsInAllStages stays false, as Turnip's.
    desc.extensions.insert(VkExtension::KhrShaderMaximalReconvergence);
    desc.extensions.insert(VkExtension::KhrShaderQuadControl);
    desc.features.insert(VkFeature::ShaderMaximalReconvergence);
    desc.features.insert(VkFeature::ShaderQuadControl);
    desc.subgroup.size = 64;
    desc.subgroup.supported_stages = vk::ShaderStageFlags::FRAGMENT;
    if patch {
        desc.subgroup.supported_stages |=
            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::TESSELLATION_EVALUATION;
    }
    desc.subgroup.supported_operations = vk::SubgroupFeatureFlags::BASIC
        | vk::SubgroupFeatureFlags::VOTE
        | vk::SubgroupFeatureFlags::ARITHMETIC
        | vk::SubgroupFeatureFlags::BALLOT
        | vk::SubgroupFeatureFlags::SHUFFLE
        | vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE
        | vk::SubgroupFeatureFlags::CLUSTERED
        | vk::SubgroupFeatureFlags::QUAD;
    let limits = &mut desc.limits;
    limits.max_bound_descriptor_sets = 2;
    let heap = metal2vulkan::bind::HANDLE_TABLE_CAPACITY;
    limits.max_descriptor_set_update_after_bind_samplers = heap;
    limits.max_descriptor_set_update_after_bind_sampled_images = heap;
    limits.max_per_stage_descriptor_update_after_bind_samplers = heap;
    limits.max_per_stage_descriptor_update_after_bind_sampled_images = heap;
    limits.max_descriptor_set_update_after_bind_storage_buffers = 68;
    limits.max_per_stage_descriptor_update_after_bind_storage_buffers = 34;
    limits.max_per_stage_update_after_bind_resources = heap;
    limits.max_per_stage_descriptor_storage_buffers = 32;
    limits.max_descriptor_set_storage_buffers = 64;
    limits.max_per_stage_descriptor_uniform_buffers = 32;
    limits.max_descriptor_set_uniform_buffers = 64;
    // Images and samplers live in the bindless heap, one element per texture and sampler pair a
    // function samples (and one for each it reads without a sampler): Metal's tables of 31 and 16
    // slots can make more of them than either table has slots.
    limits.max_per_stage_descriptor_samplers = heap;
    limits.max_descriptor_set_samplers = heap;
    limits.max_per_stage_descriptor_sampled_images = heap;
    limits.max_descriptor_set_sampled_images = heap;
    // One storage descriptor per Metal texture slot of each stage.
    limits.max_per_stage_descriptor_storage_images = 32;
    limits.max_descriptor_set_storage_images = 64;
    limits.max_per_stage_resources = heap;
    limits.max_push_constants_size = if patch { 128 + HULL_PUSH_BYTES } else { 128 };
    // Turnip's tessellation limits (tu_device.cc, tu_get_physical_device_properties_1_0).
    limits.max_tessellation_generation_level = 64;
    limits.max_tessellation_patch_size = 32;
    limits.max_tessellation_evaluation_output_components = 124;
    limits.max_storage_buffer_range = u32::MAX;
    limits.max_uniform_buffer_range = 65536;
    limits.min_storage_buffer_offset_alignment = 4;
    limits.min_uniform_buffer_offset_alignment = 16;
    limits.max_vertex_input_attributes = VERTEX_ATTRIBUTES as u32;
    limits.max_vertex_input_bindings = 31;
    limits.max_vertex_input_attribute_offset = 2047;
    limits.max_vertex_input_binding_stride = 2048;
    limits.max_vertex_output_components = 124;
    limits.max_fragment_input_components = 124;
    limits.max_clip_distances = 8;
    limits.max_cull_distances = 8;
    limits.max_combined_clip_and_cull_distances = 8;
    limits.max_multiview_view_count = 6;
    limits.max_fragment_output_attachments = 8;
    limits.max_fragment_dual_src_attachments = 1;
    limits.max_fragment_combined_output_resources = 96;
    limits.max_color_attachments = 8;
    limits.max_per_stage_descriptor_input_attachments = limits.max_color_attachments;
    limits.max_descriptor_set_input_attachments = limits.max_color_attachments;
    limits.max_image_dimension_1d = 16384;
    limits.max_image_dimension_2d = 16384;
    limits.max_image_dimension_3d = 2048;
    limits.max_image_dimension_cube = 16384;
    limits.max_image_array_layers = 2048;
    // Gen8's signed five-bit constant texture offsets, as Turnip exposes them (the compute profile in
    // air/air.rs carries the same). Core Animation's fixed-function fragment shaders (fixed_frag_*)
    // sample with constant offsets; without these limits the translator refuses them.
    limits.min_texel_offset = -16;
    limits.max_texel_offset = 15;
    limits.min_texel_gather_offset = -32;
    limits.max_texel_gather_offset = 31;
    let samples = vk::SampleCountFlags::from_raw(1 | 2 | 4 | 8);
    limits.framebuffer_color_sample_counts = samples;
    limits.framebuffer_integer_color_sample_counts = samples;
    limits.framebuffer_depth_sample_counts = samples;
    limits.framebuffer_no_attachments_sample_counts = samples;
    // Packed D24S8 keeps its stencil aspect in the shader target (render/GraphicsSpecialization.rs),
    // and the translator asks FramebufferStencilSampleCount for it at every count above 1.
    limits.framebuffer_stencil_sample_counts = samples;

    use vk::Format as T;
    use vk::FormatFeatureFlags as F;
    let sampled = F::SAMPLED_IMAGE | F::SAMPLED_IMAGE_FILTER_LINEAR;
    let color = sampled | F::COLOR_ATTACHMENT | F::COLOR_ATTACHMENT_BLEND;
    for format in [
        T::A2R10G10B10_UNORM_PACK32,
        T::B10G11R11_UFLOAT_PACK32,
        T::E5B9G9R9_UFLOAT_PACK32,
        T::R8_SNORM,
        T::R8G8_SNORM,
        T::R8G8B8A8_SNORM,
        T::R16_UNORM,
        T::R16_SNORM,
        T::R16G16_UNORM,
        T::R16G16_SNORM,
        T::R16G16B16A16_UNORM,
        T::R16G16B16A16_SNORM,
        T::R8_SRGB,
        T::R8G8_SRGB,
        T::R5G6B5_UNORM_PACK16,
        T::R5G5B5A1_UNORM_PACK16,
        T::A4B4G4R4_UNORM_PACK16,
        T::A4R4G4B4_UNORM_PACK16,
        T::B4G4R4A4_UNORM_PACK16,
        T::B5G6R5_UNORM_PACK16,
        T::A1R5G5B5_UNORM_PACK16,
        T::B5G5R5A1_UNORM_PACK16,
        T::R4G4B4A4_UNORM_PACK16,
        T::R8_UNORM,
        T::R8G8_UNORM,
        T::R8G8B8A8_UNORM,
        T::R8G8B8A8_SRGB,
        T::B8G8R8A8_UNORM,
        T::B8G8R8A8_SRGB,
        T::A2B10G10R10_UNORM_PACK32,
        T::R16_SFLOAT,
        T::R16G16_SFLOAT,
        T::R16G16B16A16_SFLOAT,
        T::R32_SFLOAT,
        T::R32G32_SFLOAT,
        T::R32G32B32A32_SFLOAT,
    ] {
        desc.formats.formats.insert(
            format,
            FormatProperties::from_legacy(color, color, F::VERTEX_BUFFER),
        );
    }
    for format in [
        T::A2B10G10R10_UINT_PACK32,
        T::R8_UINT,
        T::R8_SINT,
        T::R8G8_UINT,
        T::R8G8_SINT,
        T::R16G16_UINT,
        T::R16G16_SINT,
        T::R16G16B16A16_UINT,
        T::R16G16B16A16_SINT,
        T::R8G8B8A8_UINT,
        T::R8G8B8A8_SINT,
        T::R16_UINT,
        T::R16_SINT,
        T::R32_UINT,
        T::R32G32_UINT,
        T::R32G32B32_UINT,
        T::R32G32B32A32_UINT,
        T::R32_SINT,
        T::R32G32_SINT,
        T::R32G32B32_SINT,
        T::R32G32B32A32_SINT,
    ] {
        let flags = F::SAMPLED_IMAGE | F::COLOR_ATTACHMENT;
        desc.formats.formats.insert(
            format,
            FormatProperties::from_legacy(flags, flags, F::VERTEX_BUFFER),
        );
    }
    // 32-bit integer storage-image atomics in vertex and fragment stages (MTLGPUFamilyMetal3 /
    // Apple7 + ReadWriteTextureTier2, Blender EEVEE-Next / Overlay-Next / Workbench-Next).
    // Buffer features stay untouched so writing a texture_buffer in VS/FS stays refused.
    for format in [T::R32_UINT, T::R32_SINT] {
        if let Some(props) = desc.formats.formats.get_mut(&format) {
            let atomic = vk::FormatFeatureFlags2::STORAGE_IMAGE
                | vk::FormatFeatureFlags2::STORAGE_IMAGE_ATOMIC;
            props.linear_tiling |= atomic;
            props.optimal_tiling |= atomic;
        }
    }
    // The translator reads the synthetic attribute types only. Real fetch
    // formats and Metal's normalized conversions are selected by the VFD caller.
    for &format in VertexFormat::ALL {
        if let Ok(format) = vk_vertex_format(format) {
            desc.formats
                .formats
                .entry(format)
                .or_insert_with(|| {
                    FormatProperties::from_legacy(F::empty(), F::empty(), F::empty())
                })
                .buffer |= vk::FormatFeatureFlags2::VERTEX_BUFFER;
        }
    }
    for format in [T::D16_UNORM, T::D24_UNORM_S8_UINT, T::D32_SFLOAT_S8_UINT, T::S8_UINT] {
        desc.formats.formats.insert(format, FormatProperties::from_legacy(
            F::empty(), F::SAMPLED_IMAGE | F::DEPTH_STENCIL_ATTACHMENT, F::empty()));
    }
    desc.formats.formats.insert(
        T::D32_SFLOAT,
        FormatProperties::from_legacy(
            F::empty(),
            F::SAMPLED_IMAGE | F::DEPTH_STENCIL_ATTACHMENT,
            F::empty(),
        ),
    );
    if mesh {
        // The mesh function in the vertex function's place is a compute function. Only the vertex stage that
        // draws its records is kept, so what the compute compiler offers it is added to the graphics stages'.
        let compute = crate::compute::compute_description(false, crate::compute::ComputeCaps::UNSIZED, false);
        desc.features.extend(compute.features);
        desc.extensions.extend(compute.extensions);
        desc.subgroup.supported_stages |= vk::ShaderStageFlags::COMPUTE;
        let (limits, from) = (&mut desc.limits, &compute.limits);
        limits.max_compute_work_group_size = from.max_compute_work_group_size;
        limits.max_compute_work_group_count = from.max_compute_work_group_count;
        limits.max_compute_work_group_invocations = from.max_compute_work_group_invocations;
        limits.max_compute_shared_memory_size = from.max_compute_shared_memory_size;
        limits.max_descriptor_set_update_after_bind_storage_images = heap;
        limits.max_per_stage_descriptor_update_after_bind_storage_images = heap;
        limits.max_per_stage_descriptor_storage_images = from.max_per_stage_descriptor_storage_images;
        limits.max_descriptor_set_storage_images = 2 * from.max_descriptor_set_storage_images;
        limits.max_per_stage_descriptor_storage_buffers = from.max_per_stage_descriptor_storage_buffers;
        limits.max_descriptor_set_storage_buffers = 2 * from.max_descriptor_set_storage_buffers;
        limits.max_descriptor_set_update_after_bind_storage_buffers = 2 * from.max_descriptor_set_storage_buffers;
        limits.max_per_stage_descriptor_update_after_bind_storage_buffers = from.max_per_stage_descriptor_storage_buffers;
        limits.max_texel_buffer_elements = limits.max_texel_buffer_elements.max(from.max_texel_buffer_elements);
        for (format, offered) in compute.formats.formats {
            let known = desc.formats.formats.entry(format)
                .or_insert_with(|| FormatProperties::from_legacy(F::empty(), F::empty(), F::empty()));
            known.linear_tiling |= offered.linear_tiling;
            known.optimal_tiling |= offered.optimal_tiling;
            known.buffer |= offered.buffer;
        }
    }
    Device::new(desc, device_policy()).map_err(|error| error.to_string())
}

// The mesh render pipeline of a descriptor whose vertex function is a mesh function. An object function changes
// nothing here: the records depend on the mesh function's outputs alone (link/mesh.rs).
fn mesh_descriptor(d: &RenderPipelineDescriptor) -> MeshPipelineDescriptor {
    let mut mesh = MeshPipelineDescriptor::new(d.vertex.clone());
    mesh.fragment = d.fragment.clone();
    mesh.color_attachments = d.color_attachments.clone();
    mesh.depth_format = d.depth_format;
    mesh.raster_sample_count = d.raster_sample_count;
    mesh
}

fn compile_drawing(
    device: &Device, d: &RenderPipelineDescriptor, mesh: bool, budget: &Budget,
) -> Result<RenderPipeline, metal2vulkan::error::Error> {
    if mesh { device.compile_mesh_pipeline(&mesh_descriptor(d), budget) } else { device.compile_render_pipeline(d, budget) }
}

fn library(bytes: &[u8]) -> Result<Library, String> {
    library_cache::cached_library(bytes, library_cache::ParseKind::Load)
        .map_err(|error| error.to_string())
}

// The backend's VFD consumes the shader's native values. The frontend
// independently configures buffer addresses, strides and conversion formats;
// whether the function reads an attribute as float goes along (float_attributes).
fn vertex_descriptor(function: &Function, budget: &Budget) -> Result<VertexDescriptor, String> {
    let properties = function
        .properties(budget)
        .map_err(|error| error.to_string())?;
    let mut layout = VertexDescriptor::new();
    for attribute in properties.vertex_attributes().unwrap_or_default() {
        let index = attribute.attribute_index();
        if index as usize >= VERTEX_ATTRIBUTES {
            return Err(format!(
                "vertex attribute {index} exceeds the direct VFD range"
            ));
        }
        use DataType as D;
        use VertexFormat as V;
        let format = match attribute.attribute_type() {
            D::Float => V::Float,
            D::Float2 => V::Float2,
            D::Float3 => V::Float3,
            D::Float4 => V::Float4,
            D::Half => V::Half,
            D::Half2 => V::Half2,
            D::Half3 => V::Half3,
            D::Half4 => V::Half4,
            // The translator declares integer stage inputs as uint and would
            // pull a signed synthetic format using the synthetic offset (0)
            // and attribute-index binding. Use its uint input representation
            // and let Direct's VFD read the real Metal offset and format,
            // including sign extension for signed sub-dword components.
            D::Int | D::UInt => V::UInt,
            D::Int2 | D::UInt2 => V::UInt2,
            D::Int3 | D::UInt3 => V::UInt3,
            D::Int4 | D::UInt4 => V::UInt4,
            D::Char | D::UChar => V::UChar,
            D::Char2 | D::UChar2 => V::UChar2,
            D::Char3 | D::UChar3 => V::UChar3,
            D::Char4 | D::UChar4 => V::UChar4,
            D::Short | D::UShort => V::UShort,
            D::Short2 | D::UShort2 => V::UShort2,
            D::Short3 | D::UShort3 => V::UShort3,
            D::Short4 | D::UShort4 => V::UShort4,
            ty => return Err(format!("unsupported vertex attribute type {ty:?}")),
        };
        layout
            .layouts
            .insert(index, VertexBufferLayoutDescriptor::new(Some(16)));
        layout
            .attributes
            .insert(index, VertexAttributeDescriptor::new(format, 0, index));
    }
    Ok(layout)
}

// Whether a fixed-function attribute of vertex_descriptor() is one the function declares as float or half.
fn is_float(format: vk::Format) -> bool {
    use vk::Format as F;
    matches!(
        format,
        F::R32_SFLOAT | F::R32G32_SFLOAT | F::R32G32B32_SFLOAT | F::R32G32B32A32_SFLOAT
            | F::R16_SFLOAT | F::R16G16_SFLOAT | F::R16G16B16_SFLOAT | F::R16G16B16A16_SFLOAT
    )
}

// A metal enum from the raw value the pipeline descriptor carries.
fn raw_enum<T: TryFrom<u32>>(raw: u32, what: &str) -> Result<T, String> {
    T::try_from(raw).map_err(|_| format!("unknown {what} {raw}"))
}

// The descriptor state of a post-tessellation vertex function: the tessellation state and the real
// vertex layout, which the function's own fetches use. None for a plain vertex function.
fn patch_state(
    function: &Function,
    options: &Options,
    budget: &Budget,
) -> Result<Option<(TessellationDescriptor, VertexDescriptor)>, String> {
    let properties = function.properties(budget).map_err(|error| error.to_string())?;
    if properties.patch_type() == PatchType::None {
        return Ok(None);
    }
    let mut state = TessellationDescriptor::default();
    let mut layout = VertexDescriptor::new();
    if let Some(tess) = unsafe { options.tessellation.as_ref() } {
        state.max_tessellation_factor = tess.max_factor;
        state.partition_mode = raw_enum::<TessellationPartitionMode>(tess.partition_mode, "tessellation partition mode")?;
        state.factor_step_function =
            raw_enum::<TessellationFactorStepFunction>(tess.factor_step_function, "tessellation factor step function")?;
        state.output_winding_order = raw_enum::<Winding>(tess.output_winding, "tessellation winding order")?;
        state.control_point_index_type = raw_enum::<TessellationControlPointIndexType>(
            tess.control_point_index_type, "control point index type")?;
        state.factor_scale_enabled = tess.factor_scale != 0;
        for (index, attribute) in (0u32..).zip(&tess.attributes) {
            if attribute.format == 0 {
                continue;
            }
            let format = raw_enum::<VertexFormat>(attribute.format, "vertex format")?;
            let buffer = tess.buffers.get(attribute.buffer as usize)
                .ok_or_else(|| format!("vertex attribute {index} names buffer {}", attribute.buffer))?;
            layout.attributes.insert(index, VertexAttributeDescriptor::new(format, attribute.offset, attribute.buffer));
            let mut entry = VertexBufferLayoutDescriptor::new((buffer.stride != u32::MAX).then_some(buffer.stride));
            entry.step_function = raw_enum::<VertexStepFunction>(buffer.step_function, "vertex step function")?;
            entry.step_rate = buffer.step_rate;
            layout.layouts.insert(attribute.buffer, entry);
        }
    }
    Ok(Some((state, layout)))
}

// Representation shared with the C++ adapter to the direct sampler packer.
fn immutable_sampler(sampler: vk::SamplerDesc) -> Result<u32, String> {
    use vk::{BorderColor as B, Filter as F, SamplerAddressMode as A};
    let filter = |value| match value {
        F::NEAREST => Ok(0),
        F::LINEAR => Ok(1),
        _ => Err("unsupported constexpr filter"),
    };
    let address = |value| match value {
        A::REPEAT => Ok(0),
        A::CLAMP_TO_EDGE => Ok(1),
        A::MIRRORED_REPEAT => Ok(2),
        A::CLAMP_TO_BORDER => Ok(3),
        _ => Err("unsupported constexpr address mode"),
    };
    let border = match sampler.border_color {
        B::FLOAT_TRANSPARENT_BLACK | B::INT_TRANSPARENT_BLACK => 0,
        B::FLOAT_OPAQUE_BLACK | B::INT_OPAQUE_BLACK => 1,
        B::FLOAT_OPAQUE_WHITE | B::INT_OPAQUE_WHITE => 3,
        _ => return Err("unsupported constexpr border color".into()),
    };
    if sampler.ycbcr.is_some()
        || sampler.border_components.is_some()
        || sampler.reduction != vk::SamplerReductionMode::WEIGHTED_AVERAGE
    {
        return Err("constexpr sampler requires state outside the descriptor ABI".into());
    }
    let mip = if sampler.max_lod == 0.0 {
        0
    } else if sampler.mipmap_mode == vk::SamplerMipmapMode::LINEAR {
        2
    } else {
        1
    };
    let compare = sampler.compare.map_or(0, |value| value.as_raw() as u32);
    Ok(filter(sampler.min_filter)?
        | filter(sampler.mag_filter)? << 1
        | mip << 2
        | address(sampler.address_mode_u)? << 4
        | address(sampler.address_mode_v)? << 6
        | address(sampler.address_mode_w)? << 8
        | border << 10
        | compare << 12)
}

struct Translation<'a> {
    stage: &'a StageModule,
    entry: CString,
    resources: Vec<Resource>,
    push: Vec<Word>,
    arguments: Vec<Word>,
    spec: Vec<Spec>,
    bindings: u32,
    writes: u32,
    heap_slots: u32,
    force_sample_shading: u32,
    attributes: [u32; VERTEX_ATTRIBUTES],
    amplification: u32,
    no_memory_writes: u32,
    second_output: u32,
    negative_one_to_one: u32,
    patch_type: u32,
    control_points: u32,
    push_base: u32,
    tail_buffers: u32,
    float_attributes: u32,
    imageblock_bytes: u32,
    imageblock_alignment: u32,
}

impl<'a> Translation<'a> {
    fn new(
        pipeline: &'a RenderPipeline,
        stage: &'a StageModule,
        metal_stage: Stage,
        samples: u32,
        amplification: u32,
    ) -> Result<Self, String> {
        let mut result = Self::empty(
            stage,
            u32::from(metal_stage == Stage::Fragment && pipeline.graphics.sample_shading),
            amplification,
        )?;
        if metal_stage == Stage::Vertex {
            // The synthetic descriptor puts each Metal attribute in its own
            // buffer slot. The linker numbers fixed-function locations densely.
            for attribute in &pipeline.vertex_input.attributes {
                let binding = pipeline
                    .vertex_input
                    .bindings
                    .iter()
                    .find(|b| b.binding == attribute.binding)
                    .ok_or("graphics attribute has no fixed-function binding")?;
                let location = result
                    .attributes
                    .get_mut(attribute.location as usize)
                    .ok_or("graphics attribute location exceeds the VFD range")?;
                *location = binding.buffer_index;
                if is_float(attribute.format) {
                    result.float_attributes |= 1 << attribute.location;
                }
            }
        }
        result.reflect(&pipeline.layout, &pipeline.interface, metal_stage, samples)?;
        // StageInterface::writes_memory, which leaves out the ExecutionStatus words.
        let writes_memory = match metal_stage {
            Stage::Vertex => pipeline.graphics.vertex_writes_memory,
            _ => pipeline.graphics.fragment_writes_memory,
        };
        result.no_memory_writes = u32::from(!writes_memory);
        if let (Stage::Fragment, Some(cell)) = (metal_stage, pipeline.graphics.fragment_imageblock) {
            if cell.mechanism != ImageblockMechanism::ColorAttachments {
                return Err("an imageblock outside the colour attachments".into());
            }
            (result.imageblock_bytes, result.imageblock_alignment) = (cell.data_size, cell.alignment);
        }
        let mut colors = pipeline.graphics.color_attachments.iter().enumerate()
            .filter(|(_, attachment)| attachment.is_some()).map(|(index, _)| index);
        result.second_output = u32::from(metal_stage == Stage::Fragment
            && colors.next() == Some(0) && colors.next().is_none());
        Ok(result)
    }

    fn empty(stage: &'a StageModule, force_sample_shading: u32, amplification: u32) -> Result<Self, String> {
        Ok(Self {
            stage,
            entry: CString::new(stage.entry_point.as_str()).map_err(|error| error.to_string())?,
            resources: Vec::new(),
            push: Vec::new(),
            arguments: Vec::new(),
            spec: Vec::new(),
            bindings: 0,
            writes: 0,
            heap_slots: 0,
            force_sample_shading,
            attributes: [UNUSED; VERTEX_ATTRIBUTES],
            amplification,
            no_memory_writes: 0,
            second_output: 0,
            negative_one_to_one: 0,
            patch_type: 0,
            control_points: 0,
            push_base: 0,
            tail_buffers: 0,
            float_attributes: 0,
            imageblock_bytes: 0,
            imageblock_alignment: 0,
        })
    }

    // The vertex stage the translator makes to draw a mesh function's records. Its two bindings are the draw's
    // records and work buffer, at the slots the mesh function writes them through (air/air.rs).
    fn records_stage(pipeline: &RenderPipeline, stage: &'a StageModule) -> Result<Self, String> {
        let mut result = Self::empty(stage, 0, 1)?;
        result.no_memory_writes = 1;
        for set in &pipeline.layout.sets {
            for binding in set.bindings.iter().filter(|b| b.stages.contains(stage.stage.into())) {
                let buffer = match binding.source {
                    BindingSource::Synthetic { binding: SyntheticBinding::MeshRecords, .. } =>
                        crate::compute::MESH_RECORDS_SLOT,
                    BindingSource::Synthetic { binding: SyntheticBinding::MeshWork, .. } =>
                        crate::compute::MESH_WORK_SLOT,
                    other => return Err(format!("unsupported records stage resource {other:?}")),
                };
                result.bindings |= 1 << buffer;
                result.resources.push(Resource {
                    set: set.set,
                    binding: binding.binding,
                    kind: BUFFER,
                    buffer,
                    texture: UNUSED,
                    sampler: UNUSED,
                    sampler_word: 0,
                    heap_index: UNUSED,
                    min_lod: 0.0,
                    max_lod: 0.0,
                    lod_bias: 0.0,
                    anisotropy: 1,
                });
            }
        }
        Ok(result)
    }

    // The stages the translator makes for a patch pipeline. Neither has a binding of the encoder's:
    // the vertex stage reads its two indices, the control stage what the patch draw binds.
    fn patch_stage(pipeline: &RenderPipeline, stage: &'a StageModule) -> Result<Self, String> {
        let mut result = Self::empty(stage, 0, 1)?;
        result.no_memory_writes = 1;
        if stage.stage != vk::ShaderStage::TESSELLATION_CONTROL {
            return Ok(result);
        }
        let state = pipeline.graphics.tessellation.as_ref().ok_or("patch pipeline without tessellation state")?;
        for set in &pipeline.layout.sets {
            for binding in &set.bindings {
                if !binding.stages.contains(stage.stage.into()) {
                    continue;
                }
                let buffer = match binding.source {
                    BindingSource::Synthetic { binding, .. } => hull_buffer(binding),
                    _ => None,
                }.ok_or_else(|| format!("unsupported control stage resource {:?}", binding.source))?;
                result.bindings |= 1 << buffer;
                result.resources.push(Resource {
                    set: set.set,
                    binding: binding.binding,
                    kind: BUFFER,
                    buffer,
                    texture: UNUSED,
                    sampler: UNUSED,
                    sampler_word: 0,
                    heap_index: UNUSED,
                    min_lod: 0.0,
                    max_lod: 0.0,
                    lod_bias: 0.0,
                    anisotropy: 1,
                });
            }
        }
        result.push_base = state.push_offset;
        // An odd count of UInt16 control point indices ends inside a word (the control stage reads words).
        if state.control_point_index_type == TessellationControlPointIndexType::UInt16 {
            result.tail_buffers = hull_buffer(SyntheticBinding::ControlPointIndices).map_or(0, |buffer| 1 << buffer);
        }
        for (index, kind) in (0u32..).zip(HULL_WORDS) {
            result.push.push(Word { offset: 4 * index, kind, slot: 0, mask: u32::MAX });
        }
        Ok(result)
    }

    fn reflect(
        &mut self,
        layout: &PipelineLayout,
        interface: &PipelineInterface,
        metal_stage: Stage,
        samples: u32,
    ) -> Result<(), String> {
        for (slot, info) in &interface.slots {
            if slot.stage != metal_stage {
                continue;
            }
            if let SlotInterface::Buffer(buffer) = info {
                if slot.index >= 31
                    || !matches!(buffer.kind, BufferKind::Buffer | BufferKind::VisibleFunctionTable
                        | BufferKind::IntersectionFunctionTable)
                    || !matches!(buffer.form, BufferForm::Descriptor(_) | BufferForm::Psb)
                {
                    return Err(format!(
                        "buffer slot {slot:?} requires an unsupported binding form"
                    ));
                }
                self.bindings |= 1 << slot.index;
                if buffer.access.write {
                    self.writes |= 1 << slot.index;
                }
            }
        }
        for set in &layout.sets {
            for binding in &set.bindings {
                if !binding.stages.contains(self.stage.stage.into()) {
                    continue;
                }
                if binding.count != 1 && !matches!(binding.source, BindingSource::Heap(_)) {
                    return Err(
                        "descriptor arrays require a different graphics binding layout".into(),
                    );
                }
                let mut resource = Resource {
                    set: set.set,
                    binding: binding.binding,
                    kind: UNUSED,
                    buffer: UNUSED,
                    texture: UNUSED,
                    sampler: UNUSED,
                    sampler_word: 0,
                    heap_index: UNUSED,
                    min_lod: 0.0,
                    max_lod: 0.0,
                    lod_bias: 0.0,
                    anisotropy: 1,
                };
                let mut sampler = None;
                match binding.source {
                    BindingSource::Synthetic { binding: SyntheticBinding::HandleTable, .. } =>
                        resource.kind = IMAGE_IDS,
                    BindingSource::Synthetic { binding: SyntheticBinding::SamplerTable, .. } =>
                        resource.kind = SAMPLER_IDS,
                    // Any sampled class (1D, 2D, 3D, cube; arrayed; multisampled): the heap holds the descriptor
                    // tex::pack_texture made from the texture's own layout, and lower_texture rewrites the tex
                    // instruction's handle whatever its dimension (conformance D04). A compared depth image is
                    // one too: the sampler heap's descriptors carry each sampler's comparison. Kept out: storage
                    // images (the heap holds sampled descriptors only, and the graphics compiler lowers no image
                    // load or store through a heap).
                    BindingSource::Heap(HandleClass::Image(image)) if image.access == ImageAccess::Sampled =>
                        resource.kind = IMAGE_HEAP,
                    BindingSource::Heap(HandleClass::Sampler { .. }) =>
                        resource.kind = SAMPLER_HEAP,
                    BindingSource::Buffer(slot) => {
                        resource.kind = BUFFER;
                        resource.buffer = slot.index;
                    }
                    BindingSource::Synthetic {
                        binding: SyntheticBinding::ConstantBlob,
                        ..
                    } => resource.kind = BLOB,
                    BindingSource::Synthetic {
                        binding: SyntheticBinding::ArgumentTable,
                        ..
                    } => resource.kind = ARGUMENTS,
                    BindingSource::Texture(slot)
                    | BindingSource::SeparateTexture { texture: slot, .. }
                        if binding.ty == vk::DescriptorType::SAMPLED_IMAGE =>
                    {
                        resource.kind = TEXTURE;
                        resource.texture = slot.index;
                    }
                    // A storage texture: its heap entry is the slot texture's storage descriptor
                    // (tex::pack_texture's storage words), which ir3's bindless image loads and
                    // stores read (conformance D14). A written slot is kept apart, so the draw
                    // orders the texture as written.
                    BindingSource::Texture(slot) if binding.ty == vk::DescriptorType::STORAGE_IMAGE => {
                        let written = matches!(interface.slots.get(&slot),
                            Some(SlotInterface::Texture(info)) if info.access.write);
                        resource.kind = if written { STORAGE_IMAGE_WRITE } else { STORAGE_IMAGE };
                        resource.texture = slot.index;
                    }
                    BindingSource::CombinedTextureSampler {
                        texture,
                        sampler: sampler_use,
                    } => {
                        resource.kind = COMBINED;
                        resource.texture = texture.index;
                        sampler = Some(sampler_use.sampler);
                    }
                    BindingSource::HeapSampler { sampler: sampler_use, .. }
                    | BindingSource::SeparateSampler {
                        sampler: sampler_use,
                        ..
                    } => {
                        resource.kind = SAMPLER;
                        sampler = Some(sampler_use.sampler);
                    }
                    BindingSource::Sampler(slot) => {
                        resource.kind = SAMPLER;
                        sampler = Some(SamplerRef::Slot(slot.index));
                    }
                    BindingSource::InputAttachment(color) => {
                        resource.kind = INPUT_ATTACHMENT;
                        resource.texture = color;
                    }
                    other => return Err(format!("unsupported graphics resource {other:?}")),
                }
                if let Some(sampler) = sampler {
                    if let Some(state) = binding.immutable_sampler {
                        resource.sampler_word = immutable_sampler(state)?;
                        resource.min_lod = state.min_lod;
                        resource.max_lod = state.max_lod;
                        resource.lod_bias = state.mip_lod_bias;
                        resource.anisotropy = state.max_anisotropy.unwrap_or(1.0) as u32;
                    } else if let SamplerRef::Slot(index) = sampler {
                        if index >= SAMPLER_SLOTS {
                            return Err(format!(
                                "sampler slot {index} exceeds the direct heap range"
                            ));
                        }
                        resource.sampler = index;
                    } else {
                        return Err("missing immutable sampler state".into());
                    }
                }
                if resource.texture != UNUSED && resource.texture >= TEXTURE_SLOTS {
                    return Err(format!(
                        "texture slot {} exceeds the direct heap range",
                        resource.texture
                    ));
                }
                // gfx_resource_slots (air.h): a runtime separate sampler is followed by its linear twin.
                let count = match resource.kind {
                    COMBINED | SAMPLER_HEAP => 2,
                    SAMPLER if resource.sampler != UNUSED => 2,
                    TEXTURE | SAMPLER | IMAGE_HEAP | STORAGE_IMAGE | STORAGE_IMAGE_WRITE => 1,
                    _ => 0,
                };
                if count != 0 {
                    resource.heap_index = self.heap_slots;
                    self.heap_slots += count;
                }
                self.resources.push(resource);
            }
        }
        for placement in interface.push.iter().filter(|p| p.stage == metal_stage) {
            for field in &placement.fields {
                let (kind, slot, mask) = match field.field {
                    PushField::RootTableAddress => (7, 0, u32::MAX),
                    PushField::ExecutionStatusAddress => (8, 0, u32::MAX),
                    PushField::SlotGuestBase(slot) => (9, slot.index, u32::MAX),
                    PushField::SlotBindOffset(_) => (0, 0, u32::MAX),
                    PushField::BaseVertexInstance => (1, 0, u32::MAX),
                    PushField::TextureLevels(slot) => (2, slot.index, u32::MAX),
                    PushField::Specialized(SpecKey::SamplerState { slot, fields }) => {
                        (3, slot.index, fields)
                    }
                    PushField::Specialized(SpecKey::OutOfBoundsAlpha(slot)) => {
                        (4, slot.index, u32::MAX)
                    }
                    PushField::Specialized(SpecKey::TextureSwizzle(slot)) => {
                        (5, slot.index, u32::MAX)
                    }
                    PushField::Specialized(SpecKey::TexelFormat(slot)) => (6, slot.index, u32::MAX),
                    // A vertex function's slice index renders slice 0 at or past it: the pass's layers.
                    PushField::RenderTargetArrayLength => (10, 0, u32::MAX),
                    // And its viewport index viewport 0: the draw's viewports.
                    PushField::ViewportCount => (19, 0, u32::MAX),
                    // An attribute the vertex function fetches itself (a signed-integer format read
                    // into its integer input, as Blender's overlay_extra `int vclass`): the element
                    // index times this stride is its offset in the buffer. The pipeline's layout
                    // states it; the draw uploads it from the Metal vertex descriptor.
                    PushField::VertexBufferStride(buffer) => (11, buffer, u32::MAX),
                    // A storage texture's integer channel widths, which an integer write saturates
                    // to as Metal stores it (compute's PIANO_DIRECT_PUSH_TEXTURE_INTEGER_CHANNELS).
                    PushField::TextureIntegerChannels(slot) => (12, slot.index, u32::MAX),
                    other => return Err(format!("unsupported graphics push field {other:?}")),
                };
                let (target, offset) = match field.loc {
                    PushLoc::Push { offset } => (&mut self.push, offset),
                    PushLoc::ArgumentTable { offset } => (&mut self.arguments, offset),
                    _ => return Err("unknown graphics push placement".into()),
                };
                target.push(Word {
                    offset,
                    kind,
                    slot,
                    mask,
                });
            }
        }
        for spec in &self.stage.specialization.constants {
            let value = match spec.key {
                SpecKey::SampleCount => u64::from(samples),
                SpecKey::AmplificationCount => u64::from(self.amplification.max(1)),
                // The GPU says of any texture, sparse or not, whether a texel has memory.
                SpecKey::RangeAtBindOffset(_) | SpecKey::Presence(_) | SpecKey::SparseTexture(_) => 1,
                _ => spec.default,
            };
            self.spec.push(Spec {
                id: spec.id,
                size: spec.size,
                value,
            });
        }
        Ok(())
    }

    fn view(&self) -> AirStage {
        let blob = self.stage.constant_blob.as_deref().unwrap_or_default();
        AirStage {
            words: self.stage.spirv.as_ptr(),
            word_count: self.stage.spirv.len(),
            entry: self.entry.as_ptr(),
            resources: self.resources.as_ptr(),
            resource_count: self.resources.len(),
            push: self.push.as_ptr(),
            push_count: self.push.len(),
            arguments: self.arguments.as_ptr(),
            argument_count: self.arguments.len(),
            spec: self.spec.as_ptr(),
            spec_count: self.spec.len(),
            blob: blob.as_ptr(),
            blob_bytes: blob.len(),
            bindings: self.bindings,
            writes: self.writes,
            heap_slots: self.heap_slots,
            force_sample_shading: self.force_sample_shading,
            attributes: self.attributes,
            amplification: self.amplification,
            no_memory_writes: self.no_memory_writes,
            second_output: self.second_output,
            negative_one_to_one: self.negative_one_to_one,
            patch_type: self.patch_type,
            control_points: self.control_points,
            push_base: self.push_base,
            tail_buffers: self.tail_buffers,
            float_attributes: self.float_attributes,
            imageblock_bytes: self.imageblock_bytes,
            imageblock_alignment: self.imageblock_alignment,
            extended: [[0; 8]; 8],
            export_flags: 0,
        }
    }
}

// Whether the size of a vertex format is not a multiple of four bytes.
fn ends_inside_a_word(format: VertexFormat) -> bool {
    use VertexFormat as V;
    matches!(
        format,
        V::UChar | V::UChar2 | V::UChar3 | V::Char | V::Char2 | V::Char3
            | V::UCharNormalized | V::UChar2Normalized | V::UChar3Normalized
            | V::CharNormalized | V::Char2Normalized | V::Char3Normalized
            | V::UShort | V::UShort3 | V::Short | V::Short3
            | V::UShortNormalized | V::UShort3Normalized | V::ShortNormalized | V::Short3Normalized
            | V::Half | V::Half3
    )
}

// A pipeline's vertex translation, with the clip space its module states (both pipeline entries: the
// render engine's specialized one in GraphicsSpecialization.rs and gfx_translate_air).
fn vertex_translation<'a>(
    pipeline: &'a RenderPipeline,
    stage: &'a StageModule,
    source: &[u8],
    samples: u32,
    amplification: u32,
) -> Result<Translation<'a>, String> {
    let mut translation = Translation::new(pipeline, stage, Stage::Vertex, samples, amplification)?;
    translation.negative_one_to_one = u32::from(negative_one_to_one(source)?);
    if let Some(state) = &pipeline.graphics.tessellation {
        // MTLPatchType.
        translation.patch_type = match state.domain {
            PatchDomain::Triangle => 1,
            PatchDomain::Quad => 2,
            domain => return Err(format!("unknown patch domain {domain:?}")),
        };
        translation.control_points = state.control_points;
        // The function pulls its attributes in words (the translator's vertex fetch).
        for attribute in &pipeline.vertex_input.pulled {
            let whole = !ends_inside_a_word(attribute.format) && attribute.offset % 4 == 0
                && matches!(attribute.stride, VertexStride::Static(stride) if stride % 4 == 0);
            translation.tail_buffers |= u32::from(!whole) << attribute.buffer_index;
        }
    }
    Ok(translation)
}

// Hands a linked pipeline's stages to the C consumer, by gfx_stage (both pipeline entries).
fn consume_pipeline(
    pipeline: &RenderPipeline,
    vertex_bytes: &[u8],
    has_fragment: bool,
    options: &Options,
    consume: impl FnOnce(&[*const AirStage; STAGE_COUNT]) -> i32,
) -> Result<i32, String> {
    let (patch, rest) = match pipeline.graphics.tessellation {
        Some(_) => pipeline.stages.split_at_checked(2).ok_or("patch pipeline without its two patch stages")?,
        // The mesh function's own module runs in the compute engine: what follows it draws.
        None => (&pipeline.stages[..0], &pipeline.stages[pipeline.stages.iter()
            .rposition(|stage| stage.stage == vk::ShaderStage::COMPUTE).map_or(0, |mesh| mesh + 1)..]),
    };
    let amplification = options.amplification_count;
    let (vertex, fragment) = match (has_fragment, rest) {
        (true, [vertex, fragment]) => (vertex, Some(fragment)),
        (false, [vertex]) => (vertex, None),
        _ => return Err("direct render requires linked vertex and fragment stages".into()),
    };
    let vertex = if pipeline.graphics.mesh_records.is_some() {
        Translation::records_stage(pipeline, vertex)?
    } else {
        vertex_translation(pipeline, vertex, vertex_bytes, options.samples, amplification)?
    };
    let fragment = fragment
        .map(|stage| Translation::new(pipeline, stage, Stage::Fragment, options.samples, amplification))
        .transpose()?;
    let patch = patch.iter().map(|stage| Translation::patch_stage(pipeline, stage)).collect::<Result<Vec<_>, _>>()?;
    let views: Vec<_> = patch.iter().map(Translation::view).collect();
    let (vertex, fragment) = (vertex.view(), fragment.as_ref().map(Translation::view));
    let or_null = |stage: Option<&AirStage>| stage.map_or(std::ptr::null(), std::ptr::from_ref);
    Ok(consume(&[&vertex, or_null(fragment.as_ref()), or_null(views.first()), or_null(views.get(1))]))
}

// Whether a vertex library's z is OpenGL's clip space, [-w, w]. A module of Apple's OpenGL front end
// states its language as "OpenGL GLSL" ("OpenGL Program" for a linked program, whose merged list puts
// the program's node first), and its vertex function writes GL's raw z: Apple's GL renderer hands the
// device a viewport of (n + f) / 2 .. f and an Apple GPU clips such a pipeline at z = -w, whatever the
// descriptor's openGLModeEnabled says (measured on the Mac through Apple's GL, W-093 round 6). A
// metallib and every other module are Metal's [0, w].
fn negative_one_to_one(bytes: &[u8]) -> Result<bool, String> {
    use metal2vulkan_air::{bitcode, budget::Meter, container, ir::Md};
    if !matches!(container::parse(bytes).map_err(|error| error.to_string())?, container::Library::Module(_)) {
        return Ok(false);
    }
    let decoded = bitcode::decode(bytes, &mut Meter::new(&Budget::standard())).map_err(|error| error.to_string())?;
    let module = &decoded.module;
    let symbols = module.symbols();
    let Some(list) = module.named_md().iter().find(|list| symbols.get(list.name) == Some(b"air.language_version"))
    else {
        return Ok(false);
    };
    let Some(Md::Node { ops, .. }) = list.ops.first().and_then(|&id| module.md(id)) else {
        return Ok(false);
    };
    let Some(Md::String(language)) = ops.first().copied().flatten().and_then(|id| module.md(id)) else {
        return Ok(false);
    };
    Ok(matches!(symbols.get(*language), Some(b"OpenGL GLSL" | b"OpenGL Program")))
}

fn translate(
    vs: &[u8],
    fs: Option<(&[u8], &str)>,
    vertex: &str,
    options: &Options,
    consume: impl FnOnce(&[*const AirStage; STAGE_COUNT]) -> i32,
) -> Result<i32, String> {
    let budget = Budget::standard();
    let vs_bytes = vs;
    let vs = library(vs)?
        .function(vertex)
        .map_err(|error| error.to_string())?;
    let mesh = vs.info().stage == FunctionStage::Mesh;
    if !mesh && vs.info().stage != FunctionStage::Vertex {
        return Err("expected a vertex entry".into());
    }
    let patch = if mesh { None } else { patch_state(&vs, options, &budget)? };
    let attributes = match &patch {
        Some((_, layout)) => layout.clone(),
        None if mesh => VertexDescriptor::new(),
        None => vertex_descriptor(&vs, &budget)?,
    };
    let mut descriptor =
        RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(vs)));
    descriptor.tessellation = patch.as_ref().map(|(state, _)| *state);
    if let Some((fs_bytes, fragment)) = fs {
        let fs_fn = library(fs_bytes)?
            .function(fragment)
            .map_err(|error| error.to_string())?;
        if fs_fn.info().stage != FunctionStage::Fragment {
            return Err("expected a vertex entry and a fragment entry".into());
        }
        descriptor.fragment = Some(StageSource::Function(FunctionDescriptor::new(fs_fn)));
    }
    if !attributes.attributes.is_empty() {
        descriptor.vertex_descriptor = Some(attributes);
    }
    for (index, &format) in options.color_formats.iter().enumerate() {
        if format != 0 {
            let format = PixelFormat::try_from(format)
                .map_err(|_| format!("unknown color format {format}"))?;
            descriptor.color_attachments[index] = Some(ColorAttachmentDescriptor::new(format));
        }
    }
    if options.depth_format != 0 {
        descriptor.depth_format = Some(
            PixelFormat::try_from(options.depth_format)
                .map_err(|_| format!("unknown depth format {}", options.depth_format))?,
        );
    }
    descriptor.raster_sample_count = options.samples;
    // Above 1 the pipeline is a multiview pipeline: link checks the feature and the view limit.
    descriptor.max_vertex_amplification_count = options.amplification_max.max(1);
    let pipeline = compile_drawing(&pipeline_device(patch.is_some(), mesh)?, &descriptor, mesh, &budget)
        .map_err(|error| error.to_string())?;
    consume_pipeline(&pipeline, vs_bytes, fs.is_some(), options, consume)
}

// Host inventory entry. The neutral pass has one sample and uses ordinary
// float color output. Its SPIR-V locations are assigned within this stage.
fn translate_stage(
    bytes: &[u8],
    entry: &str,
    stage: u32,
    constants: metal2vulkan::library::FunctionConstantValues,
    consume: impl FnOnce(&AirStage) -> i32,
) -> Result<i32, String> {
    let function = library(bytes)?
        .function(entry)
        .map_err(|error| error.to_string())?;
    let budget = Budget::standard();
    let mut inputs = LoweringInputs::new();
    let metal_stage = match (stage, function.info().stage) {
        (0, FunctionStage::Vertex) => {
            let mut fetch = VertexFetchProjection::new();
            for index in vertex_descriptor(&function, &budget)?.attributes.into_keys() {
                fetch.attributes.insert(index, VertexFetch::FixedFunction);
            }
            inputs.vertex_fetch = Some(fetch);
            Stage::Vertex
        }
        (1, FunctionStage::Fragment) => Stage::Fragment,
        _ => return Err("expected the requested vertex or fragment entry".into()),
    };
    let device = device()?;
    let mut descriptor = FunctionDescriptor::new(function);
    descriptor.constants = constants;
    let compiled = device
        .compile_function(&descriptor, &inputs, &budget)
        .map_err(|error| error.to_string())?;
    let (stage, layout, interface) = device
        .profile()
        .link_standalone_stage(&compiled)
        .map_err(|error| error.to_string())?;
    let mut translated = Translation::empty(&stage, 0, 0)?;
    translated.reflect(&layout, &interface, metal_stage, 1)?;
    translated.second_output = u32::from(metal_stage == Stage::Fragment);
    Ok(consume(&translated.view()))
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gfx_translate_air(
    vs: *const u8,
    vs_len: usize,
    fs: *const u8,
    fs_len: usize,
    vertex: *const c_char,
    fragment: *const c_char,
    options: *const Options,
    consume: Consumer,
    context: *mut c_void,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    let result = catch_unwind(|| {
        if vs.is_null() || vs_len == 0 || vertex.is_null() {
            return Err("graphics vertex stage requires AIR bytes and an entry name".into());
        }
        let vertex = unsafe { CStr::from_ptr(vertex) }
            .to_str()
            .map_err(|error| error.to_string())?;
        let vs = unsafe { slice::from_raw_parts(vs, vs_len) };
        let fragment_name = if fragment.is_null() {
            ""
        } else {
            unsafe { CStr::from_ptr(fragment) }
                .to_str()
                .map_err(|error| error.to_string())?
        };
        let fs_opt = match (fs.is_null() || fs_len == 0, fragment_name.is_empty()) {
            (true, true) => None,
            (false, false) => Some((unsafe { slice::from_raw_parts(fs, fs_len) }, fragment_name)),
            _ => return Err("fragment stage requires both AIR bytes and an entry name".into()),
        };
        translate(vs, fs_opt, vertex, unsafe { &*options }, |stages| unsafe {
            consume(context, stages.as_ptr())
        })
    });
    finish_translation(result, error, capacity)
}

fn finish_translation(
    result: std::thread::Result<Result<i32, String>>,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    let message = match result {
        Ok(Ok(code)) => return code,
        Ok(Err(error)) => error,
        Err(_) => "AIR graphics translator panicked".into(),
    };
    if capacity != 0 {
        let length = message.len().min(capacity - 1);
        unsafe {
            std::ptr::copy_nonoverlapping(message.as_ptr(), error.cast(), length);
            *error.add(length) = 0;
        }
    }
    -1
}
