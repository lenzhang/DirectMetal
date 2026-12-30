// SPDX-License-Identifier: MIT

use crate::gfx::library_cache::{ParseKind, cached_library};
use metal2vulkan::Budget;
use metal2vulkan::device::{
    ApiVersion, Device, DeviceDescription, FormatProperties, Independence, VkExtension, VkFeature,
};
use metal2vulkan::error::{Error, RuntimeInput};
use metal2vulkan::library::{DynamicLibrary, FunctionConstantValue, FunctionConstantValues, FunctionStage, Library};
use metal2vulkan::metal::{DataType, PixelFormat, TextureType};
use metal2vulkan::pipeline::{
    Axis, BindingSource, BufferForm, BufferKind, ComputePipeline, ComputePipelineDescriptor, DescriptorView, FunctionDescriptor,
    HandleClass, ImageAccess, LinkedFunction, LinkedFunctions, LoweringInputs, MeshFunctionFacts, PushField, PushLoc, RuntimeFact,
    SampledType, SamplerRef, SlotClass, SlotInterface, SlotRef,
    SpecKey, Stage, StageSource, SyntheticBinding, TileRenderPipelineDescriptor, Window,
};
use metal2vulkan::vk;
use std::ffi::{CStr, c_char};
use std::slice;
use std::time::{Duration, Instant};

#[path = "../rt/air.rs"]
mod rt;

const METAL_BUFFER_SLOTS: u32 = 31;
const METAL_TEXTURE_SLOTS: u32 = 128;
const METAL_SAMPLER_SLOTS: u32 = 16;
// Each axis can hold the whole workgroup: SP_CS_NDRANGE_0 LOCALSIZEX/Y/Z are 10-bit fields (Mesa a6xx.xml) and Turnip
// reports 1024 on every axis (tu_device.cc maxComputeWorkGroupSize). Vulkan's minimum of 64 for z is not the hardware's.
const MAX_WORKGROUP_SIZE: [u32; 3] = [MAX_WORKGROUP_INVOCATIONS; 3];
const MAX_WORKGROUP_INVOCATIONS: u32 = 1024;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ComputeCaps {
    shared_bytes: u32,
    native_subgroup_size: u32,
    max_subgroups: u32,
}

impl ComputeCaps {
    /// For the compute functions of a graphics pipeline, whose code the compute compiler makes elsewhere.
    pub(crate) const UNSIZED: Self = Self { shared_bytes: 32 * 1024, native_subgroup_size: 0, max_subgroups: 0 };
}

#[repr(u32)]
enum SpecKind {
    Fixed,
    LocalX,
    LocalY,
    LocalZ,
    FlatLocal,
    Region,
    ThreadgroupLength,
    TextureAlpha,
    SamplerState,
    ImageblockWidth,
    ImageblockHeight,
    RenderAreaWidth,
    RenderAreaHeight,
}

#[repr(C)]
pub struct Spec {
    id: u32,
    value: u32,
    kind: SpecKind,
    index: u32,
    mask: u32,
}

const TEX_SAMPLED: u32 = 1;
const TEX_STORAGE: u32 = 2;
const TEX_SAMPLER: u32 = 4;
const TEX_WRITE: u32 = 8;
const TEX_INTEGER_SAMPLER: u32 = 16;
const TEX_HEAP: u32 = 256;
/// PIANO_DIRECT_TEX_LINEAR_TWIN: a runtime sampler without a texture of its own takes a second
/// slot, its linear twin.
const TEX_LINEAR_TWIN: u32 = 1024;
const LOOKUP: u32 = 512;
/// PIANO_DIRECT_TILE_TEXTURE: a tile function's color attachment `i` binds at texture slot `TILE_TEXTURE + i`.
const TILE_TEXTURE: u32 = METAL_TEXTURE_SLOTS - 8;

// The layout of c179/direct/DirectICBRecord.inc, which both the CPU's setters and translated kernels write.
const _: () = {
    use metal2vulkan::bind::indirect_commands as records;
    assert!(records::COMMAND_BUFFER_HEADER_BYTES == 16 && records::COMMAND_BYTES == 2560 && records::BINDING_COUNT == 32);
    assert!(records::records_address(3) == 1 << 63 | 3 << 31);
};

#[repr(C)]
struct Descriptor {
    binding: u32,
    heap_index: u32,
    flags: u32,
    texture_slot: u32,
    sample_type: u32,
    sampler_slot: u32,
    sampler_state: u32,
    min_lod_bits: u32,
    max_lod_bits: u32,
    storage_levels: u32,
}

#[repr(u32)]
enum PushKind {
    TextureLevels,
    TextureIntegerChannels,
    TextureAlpha,
    SamplerState,
    BindOffset,
    ExecutionStatus,
    GuestBase,
    /// The dispatch's render area: word 0 is the layers a mesh draw's pass renders, word 1 its viewports.
    RenderArea,
}

#[repr(C)]
struct PushWord {
    offset: u32,
    kind: PushKind,
    index: u32,
    mask: u32,
}

#[repr(C)]
pub struct AirAbi {
    bindings: u32,
    writes: u32,
    root_offset: u32,
    region_offset: u32,
    threadgroup_mask: u32,
    static_threadgroup_bytes: u32,
    blob_binding: u32,
    blob: *const u8,
    blob_bytes: usize,
    specs: *const Spec,
    spec_count: usize,
    descriptors: *const Descriptor,
    descriptor_count: usize,
    push_words: *const PushWord,
    push_word_count: usize,
    rt_slots: *const rt::Slot,
    rt_count: usize,
    storage_bindings: [u32; METAL_BUFFER_SLOTS as usize],
    bind_offsets: u32,
}

type Consume = unsafe extern "C" fn(
    ctx: *mut std::ffi::c_void,
    words: *const u32,
    count: usize,
    entry: *const c_char,
    abi: *const AirAbi,
) -> i32;

#[repr(C)]
pub struct FunctionConstant {
    index: u32,
    metal_data_type: u32,
    bytes: *const u8,
    length: usize,
    name: *const u8,
    name_length: usize,
}

#[repr(C)]
pub struct AirLink {
    input: *const u8,
    bytes: usize,
    entry: *const c_char,
    specialized_name: *const c_char,
    constants: *const FunctionConstant,
    constant_count: usize,
    visibility: u32,
}

/// The visibility of the link record that makes the kernel a tile function. Its input is eight little-endian words, the
/// raw pixel format of each color attachment (0 for none), and one more, `threadgroupSizeMatchesTileSize`.
const TILE_LINK: u32 = 4;

/// The visibility of the link record of a mesh function drawn behind an object function. Its input is one
/// little-endian word, the bytes of the object function's payload.
const MESH_LINK: u32 = 5;
/// The slots an object or mesh function finds its draw's two buffers in (`SyntheticBinding::MeshRecords` and
/// `MeshWork`). A function that uses one of them itself is refused.
pub(crate) const MESH_RECORDS_SLOT: u32 = 29;
pub(crate) const MESH_WORK_SLOT: u32 = 30;

unsafe fn mesh_link(linked: *const AirLink, linked_count: usize) -> Result<Option<u32>, String> {
    if linked_count == 0 {
        return Ok(None);
    }
    let Some(link) = unsafe { slice::from_raw_parts(linked, linked_count) }.iter().find(|link| link.visibility == MESH_LINK)
    else { return Ok(None) };
    if link.bytes != 4 {
        return Err("invalid mesh function inputs".into());
    }
    Ok(Some(u32::from_le_bytes(std::array::from_fn(|byte| unsafe { *link.input.add(byte) }))))
}

struct TileInputs {
    formats: [Option<PixelFormat>; 8],
    tile_sized: bool,
}

unsafe fn tile_link(linked: *const AirLink, linked_count: usize) -> Result<Option<TileInputs>, String> {
    if linked_count == 0 {
        return Ok(None);
    }
    let mut records = unsafe { slice::from_raw_parts(linked, linked_count) }.iter().filter(|link| link.visibility == TILE_LINK);
    let Some(link) = records.next() else { return Ok(None) };
    if records.next().is_some() || link.bytes != 9 * 4 {
        return Err("invalid tile function inputs".into());
    }
    let bytes = unsafe { slice::from_raw_parts(link.input, link.bytes) };
    let word = |i: usize| u32::from_le_bytes(std::array::from_fn(|byte| bytes[4 * i + byte]));
    let mut formats = [None; 8];
    for (color, format) in formats.iter_mut().enumerate() {
        if word(color) != 0 {
            *format = Some(PixelFormat::try_from(word(color))
                .map_err(|_| format!("unknown pixel format {} of tile color attachment {color}", word(color)))?);
        }
    }
    Ok(Some(TileInputs { formats, tile_sized: word(8) != 0 }))
}

fn load_function(bytes: &[u8], entry: &str) -> Result<metal2vulkan::library::Function, String> {
    let library = cached_library(bytes, ParseKind::Load).map_err(|error| error.to_string())?;
    library.function(entry).map_err(|error| error.to_string())
}

fn immutable_sampler_state(sampler: vk::SamplerDesc) -> Result<u32, String> {
    fn filter(value: vk::Filter) -> Result<u32, String> {
        match value {
            vk::Filter::NEAREST => Ok(0),
            vk::Filter::LINEAR => Ok(1),
            _ => Err("unsupported constexpr compute sampler filter".into()),
        }
    }
    fn address(value: vk::SamplerAddressMode) -> Result<u32, String> {
        match value {
            vk::SamplerAddressMode::CLAMP_TO_EDGE => Ok(0),
            vk::SamplerAddressMode::REPEAT => Ok(2),
            vk::SamplerAddressMode::MIRRORED_REPEAT => Ok(3),
            vk::SamplerAddressMode::CLAMP_TO_BORDER => Ok(5),
            _ => Err("unsupported constexpr compute sampler address mode".into()),
        }
    }
    // The bits of sampler_word() (texture.cpp), which tex::pack_sampler reads.
    let border = match sampler.border_color {
        vk::BorderColor::FLOAT_TRANSPARENT_BLACK | vk::BorderColor::INT_TRANSPARENT_BLACK => 0,
        vk::BorderColor::FLOAT_OPAQUE_BLACK | vk::BorderColor::INT_OPAQUE_BLACK => 1,
        vk::BorderColor::FLOAT_OPAQUE_WHITE | vk::BorderColor::INT_OPAQUE_WHITE => 2,
        _ => return Err("unsupported constexpr compute sampler border color".into()),
    };
    let compare = sampler.compare.map_or(0, |value| value.as_raw() as u32);
    if sampler.max_anisotropy.is_some()
        || sampler.ycbcr.is_some()
        || sampler.reduction != vk::SamplerReductionMode::WEIGHTED_AVERAGE
    {
        return Err("compute sampler requires hardware state outside the direct ABI".into());
    }
    // Without a mip filter the translator asks for the nearest level at a clamp under one half: level 0 alone.
    let linear = sampler.mipmap_mode == vk::SamplerMipmapMode::LINEAR;
    let mip = if sampler.max_lod == 0.0 || (!linear && sampler.max_lod < 0.5) { 0 } else if linear { 2 } else { 1 };
    Ok((filter(sampler.min_filter)? << 1)
        | (mip << 3)
        | (filter(sampler.mag_filter)? << 2)
        | (address(sampler.address_mode_u)? << 5)
        | (address(sampler.address_mode_v)? << 8)
        | (address(sampler.address_mode_w)? << 11)
        | (border << 14)
        | (compare << 16))
}

fn zero_unset_constants(kernel: &mut FunctionDescriptor) -> Result<bool, Error> {
    use DataType::*;

    let declared = match kernel.function.function_constants_dictionary() {
        // Some raw AIR modules lack usable type reflection. Keep the original
        // missing-input error instead of guessing a type.
        Err(Error::Unsupported(_)) => return Ok(false),
        result => result?,
    };
    let previous = kernel.constants.fallbacks_by_index.len();
    for (name, constant) in declared {
        let index = constant.index();
        if kernel.constants.by_name.contains_key(&name)
            || kernel.constants.by_index.contains_key(&index)
        {
            continue;
        }
        // Function constant values are packed, including three-lane vectors.
        let ty = constant.data_type();
        let bytes = match ty {
            Bool | Char | UChar => 1,
            Bool2 | Char2 | UChar2 | Half | BFloat | Short | UShort => 2,
            Bool3 | Char3 | UChar3 => 3,
            Bool4 | Char4 | UChar4 | Half2 | BFloat2 | Short2 | UShort2 | Float | Int | UInt => 4,
            Half3 | BFloat3 | Short3 | UShort3 => 6,
            Half4 | BFloat4 | Short4 | UShort4 | Float2 | Int2 | UInt2 | Long | ULong => 8,
            Float3 | Int3 | UInt3 => 12,
            Float4 | Int4 | UInt4 | Long2 | ULong2 => 16,
            Long3 | ULong3 => 24,
            Long4 | ULong4 => 32,
            _ => continue,
        };
        kernel.constants.fallbacks_by_index.insert(index, FunctionConstantValue::new(ty, vec![0; bytes]));
    }
    Ok(kernel.constants.fallbacks_by_index.len() != previous)
}

// The translator exposes relocated SPIR-V words, but keeps its SPIR-V
// types private. Only walk modules produced by the local emitter.
fn spirv_instructions(pipeline: &ComputePipeline) -> impl Iterator<Item = (u32, &[u32])> {
    let mut words = &pipeline.stage.spirv[5..];
    std::iter::from_fn(move || {
        let header = *words.first()?;
        let count = (header >> 16) as usize;
        let operands = words.get(1..count)?;
        words = &words[count..];
        Some((header & 0xffff, operands))
    })
}

// A slot's word block and its additional { u8[] } / { u16[] } blocks
// share one binding. Follow just those declarations in definition order.
fn narrow_storage_slots(pipeline: &ComputePipeline) -> std::collections::BTreeSet<SlotRef> {
    use std::collections::{BTreeMap, BTreeSet};
    const OP_TYPE_STRUCT: u32 = 30;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_FUNCTION: u32 = 54;
    const OP_VARIABLE: u32 = 59;
    const OP_DECORATE: u32 = 71;
    const ARRAY_STRIDE: u32 = 6;
    const BINDING: u32 = 33;
    const DESCRIPTOR_SET: u32 = 34;
    const STORAGE_BUFFER: u32 = 12;
    let mut set_zero = BTreeSet::new();
    let mut bindings = BTreeMap::new();
    let mut narrow = BTreeSet::new();
    let mut views = BTreeSet::new();
    for instruction in spirv_instructions(pipeline) {
        match instruction {
            (OP_DECORATE, &[id, DESCRIPTOR_SET, 0]) => { set_zero.insert(id); }
            (OP_DECORATE, &[id, BINDING, binding]) => { bindings.insert(id, binding); }
            (OP_DECORATE, &[id, ARRAY_STRIDE, 1 | 2]) => { narrow.insert(id); }
            (OP_TYPE_STRUCT, &[id, array]) if narrow.contains(&array) => { narrow.insert(id); }
            (OP_TYPE_POINTER, &[id, STORAGE_BUFFER, block]) if narrow.contains(&block) => { narrow.insert(id); }
            (OP_VARIABLE, &[ptr, id, STORAGE_BUFFER]) if narrow.contains(&ptr) && set_zero.contains(&id) => {
                if let Some(&binding) = bindings.get(&id) {
                    views.insert(binding);
                }
            }
            (OP_FUNCTION, _) => break,
            _ => {}
        }
    }
    pipeline.layout.sets.iter().filter(|set| set.set == 0)
        .flat_map(|set| &set.bindings)
        .filter_map(|binding| match binding.source {
            BindingSource::Buffer(slot) if views.contains(&binding.binding) => Some(slot),
            _ => None,
        }).collect()
}

/// What this GPU and its compute compiler offer a compute function.
pub(crate) fn compute_description(raytracing: bool, caps: ComputeCaps, full_subgroups: bool) -> DeviceDescription {
    let mut desc = DeviceDescription::new(ApiVersion::V1_2);
    desc.features
        .extend([
            VkFeature::BufferDeviceAddress,
            VkFeature::RuntimeDescriptorArray,
            VkFeature::DescriptorBindingPartiallyBound,
            VkFeature::DescriptorBindingSampledImageUpdateAfterBind,
            VkFeature::DescriptorBindingStorageImageUpdateAfterBind,
            VkFeature::ShaderSampledImageArrayNonUniformIndexing,
            VkFeature::ShaderStorageImageArrayNonUniformIndexing,
            VkFeature::ShaderInt8,
            VkFeature::ShaderInt16,
            VkFeature::ShaderInt64,
            VkFeature::StorageBuffer8BitAccess,
            VkFeature::UniformAndStorageBuffer8BitAccess,
            VkFeature::StorageBuffer16BitAccess,
            VkFeature::UniformAndStorageBuffer16BitAccess,
            VkFeature::ShaderFloat16,
            VkFeature::ShaderBufferInt64Atomics,
            VkFeature::ImageCubeArray,
            VkFeature::ShaderStorageImageExtendedFormats,
            VkFeature::ShaderStorageImageArrayNonUniformIndexing,
            VkFeature::ShaderStorageImageReadWithoutFormat,
            VkFeature::ShaderStorageImageWriteWithoutFormat,
            // Dynamic texel offsets: the `Offset` image operand on a gather
            // (shaderImageGatherExtended) and on a sample (maintenance8). ir3 takes
            // every offset, constant or not, as register sources of the same
            // `.o` sam/saml/gather4 instruction (emit_tex), so a dynamic offset is
            // the constant path with a computed register. Turnip at the pinned Mesa
            // answers both features. Without them the translator emits a switch
            // arm per offset value and refuses a function past 512 arms: MPS's
            // cnnConvWinograd_8x8_3x3_32x32_256 (Vision classification), whose
            // refusal is an MPS assertion abort in the client.
            VkFeature::ShaderImageGatherExtended,
            VkFeature::Maintenance8,
            // min_lod_clamp() of a sample call: ir3 has the operand (nir_tex_src_min_lod), as Turnip answers.
            VkFeature::ShaderResourceMinLod,
            VkFeature::ShaderResourceResidency,
            // dfdx and dfdy in a kernel (VFX's vfx_ssao_trace): the quad is four consecutive threads, which ir3's
            // derivatives take from the lanes in linear order (force_linear_dispatch, as Turnip answers).
            VkFeature::ComputeDerivativeGroupLinear,
        ]);
    desc.extensions.insert(VkExtension::KhrMaintenance8);
    desc.extensions.insert(VkExtension::KhrComputeShaderDerivatives);
    // Match the pinned A8xx float controls (tu_device.cc). Together these
    // select the translator's controlled half conversions and arithmetic.
    // No relaxed precision, FP32 demotion or half FMA deviation is needed.
    desc.float_controls.denorm_independence = Independence::All;
    desc.float_controls.rounding_independence = Independence::All;
    desc.float_controls.f16.rounding_rte = true;
    desc.float_controls.f16.denorm_preserve = true;
    desc.float_controls.f16.signed_zero_inf_nan_preserve = true;
    if raytracing {
        rt::enable(&mut desc, METAL_BUFFER_SLOTS);
    }
    // These limits describe translation and the Gen8 compute hardware.
    desc.limits.max_compute_work_group_size = MAX_WORKGROUP_SIZE;
    desc.limits.max_compute_work_group_count = [65535; 3];
    desc.limits.max_compute_work_group_invocations = MAX_WORKGROUP_INVOCATIONS;
    desc.limits.max_compute_shared_memory_size = caps.shared_bytes;
    // Gen8's signed five-bit constant texture offsets, as exposed by Turnip.
    desc.limits.min_texel_offset = -16;
    desc.limits.max_texel_offset = 15;
    // Gathers use Turnip's wider signed offset range.
    desc.limits.min_texel_gather_offset = -32;
    desc.limits.max_texel_gather_offset = 31;
    desc.limits.max_push_constants_size = 128;
    // The compiler's second logical set is relocated into the tail of
    // Direct's per-dispatch 64-byte descriptor table, after fixed slots.
    desc.limits.max_bound_descriptor_sets = 2;
    let heap = metal2vulkan::bind::HANDLE_TABLE_CAPACITY;
    desc.limits.max_descriptor_set_update_after_bind_samplers = heap;
    desc.limits.max_descriptor_set_update_after_bind_sampled_images = heap;
    desc.limits.max_descriptor_set_update_after_bind_storage_images = heap;
    desc.limits.max_per_stage_descriptor_update_after_bind_samplers = heap;
    desc.limits.max_per_stage_descriptor_update_after_bind_sampled_images = heap;
    desc.limits.max_per_stage_descriptor_update_after_bind_storage_images = heap;
    desc.limits.max_descriptor_set_update_after_bind_storage_buffers = METAL_BUFFER_SLOTS + 5;
    desc.limits.max_per_stage_descriptor_update_after_bind_storage_buffers = METAL_BUFFER_SLOTS + 5;
    desc.limits.max_per_stage_update_after_bind_resources = heap;
    desc.limits.max_per_stage_descriptor_storage_buffers = METAL_BUFFER_SLOTS + 5;
    desc.limits.max_descriptor_set_storage_buffers = METAL_BUFFER_SLOTS + 5;
    desc.limits.max_per_stage_descriptor_samplers = METAL_TEXTURE_SLOTS;
    desc.limits.max_descriptor_set_samplers = METAL_TEXTURE_SLOTS;
    desc.limits.max_per_stage_descriptor_sampled_images = METAL_TEXTURE_SLOTS;
    desc.limits.max_descriptor_set_sampled_images = METAL_TEXTURE_SLOTS;
    // A 16384-wide storage texture can expand to 15 single-level images.
    desc.limits.max_per_stage_descriptor_storage_images = 15 * METAL_TEXTURE_SLOTS;
    desc.limits.max_descriptor_set_storage_images = 15 * METAL_TEXTURE_SLOTS;
    desc.limits.max_per_stage_resources = 16 * METAL_TEXTURE_SLOTS + METAL_BUFFER_SLOTS + 5;
    desc.limits.max_image_dimension_1d = 16384;
    desc.limits.max_image_dimension_2d = 16384;
    desc.limits.max_image_dimension_3d = 2048;
    desc.limits.max_image_dimension_cube = 16384;
    desc.limits.max_image_array_layers = 2048;
    desc.limits.max_texel_buffer_elements = (1 << 29) - 1;
    use vk::FormatFeatureFlags as F;
    for (format, linear) in [
        (vk::Format::A2B10G10R10_UNORM_PACK32, true),
        (vk::Format::A2R10G10B10_UNORM_PACK32, true),
        (vk::Format::B10G11R11_UFLOAT_PACK32, true),
        (vk::Format::E5B9G9R9_UFLOAT_PACK32, true),
        (vk::Format::R8_UNORM, true),
        (vk::Format::R8_SNORM, true),
        (vk::Format::R8G8_UNORM, true),
        (vk::Format::R8G8_SNORM, true),
        (vk::Format::R8G8B8A8_SNORM, true),
        (vk::Format::R16_UNORM, true),
        (vk::Format::R16_SNORM, true),
        (vk::Format::R16G16_UNORM, true),
        (vk::Format::R16G16_SNORM, true),
        (vk::Format::R16G16B16A16_UNORM, true),
        (vk::Format::R16G16B16A16_SNORM, true),
        (vk::Format::R32G32_SFLOAT, true),
        (vk::Format::A2B10G10R10_UINT_PACK32, false),
        (vk::Format::R8_UINT, false),
        (vk::Format::R8_SINT, false),
        (vk::Format::R8G8_UINT, false),
        (vk::Format::R8G8_SINT, false),
        (vk::Format::R8G8B8A8_SINT, false),
        (vk::Format::R16_SINT, false),
        (vk::Format::R16G16_UINT, false),
        (vk::Format::R16G16_SINT, false),
        (vk::Format::R16G16B16A16_UINT, false),
        (vk::Format::R16G16B16A16_SINT, false),
        (vk::Format::R32G32_UINT, false),
        (vk::Format::R32G32_SINT, false),
        (vk::Format::R32G32B32A32_UINT, false),
        (vk::Format::R32G32B32A32_SINT, false),
        (vk::Format::R8G8B8A8_UNORM, true),
        (vk::Format::B8G8R8A8_UNORM, true),
        (vk::Format::R32_SFLOAT, true),
        (vk::Format::R16G16B16A16_SFLOAT, true),
        (vk::Format::R32G32B32A32_SFLOAT, true),
        (vk::Format::R32_UINT, false),
        (vk::Format::R32_SINT, false),
        (vk::Format::R16_SFLOAT, true),
        (vk::Format::R16_UINT, false),
        (vk::Format::R16G16_SFLOAT, true),
        (vk::Format::R8G8B8A8_UINT, false),
    ] {
        let mut features = F::SAMPLED_IMAGE | F::STORAGE_IMAGE;
        if linear {
            features |= F::SAMPLED_IMAGE_FILTER_LINEAR;
        }
        let mut buffer = F::UNIFORM_TEXEL_BUFFER | F::STORAGE_TEXEL_BUFFER;
        // Turnip's list (tu_formats.cc) of the formats ir3's image atomics take.
        if matches!(format, vk::Format::R32_UINT | vk::Format::R32_SINT) {
            features |= F::STORAGE_IMAGE_ATOMIC;
            buffer |= F::STORAGE_TEXEL_BUFFER_ATOMIC;
        }
        desc.formats.formats.insert(format, FormatProperties::from_legacy(features, features, buffer));
    }
    if full_subgroups {
        desc.extensions.insert(VkExtension::ExtSubgroupSizeControl);
        desc.features.insert(VkFeature::ComputeFullSubgroups);
        desc.subgroup.size = caps.native_subgroup_size;
        desc.subgroup.max_compute_workgroup_subgroups = caps.max_subgroups;
        // ir3 reconverges maximally on Gen7+/Gen8 (has_getfiberid): upstream Turnip
        // advertises VK_KHR_shader_maximal_reconvergence from that compiler unchanged
        // (Mesa 64adb6a1, advertisement only; no ir3 change since our pin). With it the
        // translator's lockstep pass orders simdgroup-local threadgroup accesses with
        // subgroup barriers instead of moving the whole kernel to the Emulated tier
        // (MPS simdgroup_matrix GEMMs: two workgroup barriers per 8x8 step).
        desc.extensions.insert(VkExtension::KhrShaderMaximalReconvergence);
        desc.features.insert(VkFeature::ShaderMaximalReconvergence);
    }
    desc.subgroup.supported_stages = metal2vulkan::vk::ShaderStageFlags::COMPUTE;
    // The compute subgroup operations the pinned Turnip reports for A7xx/A8xx
    // (tu_device.cc subgroupSupportedOperations) and ir3 lowers. QUAD stays off:
    // ir3 lowers quad votes only from Mesa d161978a, newer than our pin.
    desc.subgroup.supported_operations = metal2vulkan::vk::SubgroupFeatureFlags::BASIC
        | metal2vulkan::vk::SubgroupFeatureFlags::VOTE
        | metal2vulkan::vk::SubgroupFeatureFlags::ARITHMETIC
        | metal2vulkan::vk::SubgroupFeatureFlags::BALLOT
        | metal2vulkan::vk::SubgroupFeatureFlags::SHUFFLE
        | metal2vulkan::vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE
        | metal2vulkan::vk::SubgroupFeatureFlags::CLUSTERED;
    desc
}

fn compile_pipeline(
    mut function: FunctionDescriptor,
    tile: Option<&TileInputs>,
    object_payload: Option<u32>,
    raytracing: bool,
    max_threads: u32,
    caps: ComputeCaps,
    full_subgroups: bool,
) -> Result<(ComputePipeline, MeshFunctionFacts), String> {
    let metal_stage = match function.function.info().stage {
        FunctionStage::Object => Stage::Object,
        FunctionStage::Mesh => Stage::Mesh,
        _ => Stage::Kernel,
    };
    let facts = std::cell::Cell::new(MeshFunctionFacts::default());
    let mut desc = compute_description(raytracing, caps, full_subgroups);
    if metal_stage != Stage::Kernel {
        // What the vertex stage that draws a mesh function's records can export (gfx/air.rs).
        desc.features.extend([VkFeature::ShaderOutputLayer, VkFeature::ShaderOutputViewportIndex,
                              VkFeature::ShaderClipDistance, VkFeature::ShaderCullDistance]);
        desc.limits.max_clip_distances = 8;
        desc.limits.max_cull_distances = 8;
        desc.limits.max_combined_clip_and_cull_distances = 8;
        desc.limits.max_vertex_output_components = 124;
        desc.limits.max_fragment_input_components = 124;
    }
    let device = Device::new(desc, crate::gfx::device_policy()).map_err(|e| e.to_string())?;
    let budget = Budget::with_deadline(Instant::now().checked_add(Duration::from_secs(20)));
    let mut inputs = LoweringInputs::new();
    inputs.psb_slots.extend((0..METAL_BUFFER_SLOTS).map(|index| SlotRef {
        stage: metal_stage,
        class: SlotClass::Buffer,
        index,
    }));
    inputs.object_payload = object_payload;
    inputs.own_push_window = metal_stage != Stage::Kernel;
    if let Some(tile) = tile {
        inputs.tile_attachments = Some(tile.formats.iter().zip(0u32..)
            .filter_map(|(format, color)| Some((color, (*format)?))).collect());
        inputs.threadgroup_size_matches_tile_size = tile.tile_sized;
    }
    let compiled = device
        .compile_function(&function, &inputs, &budget)
        .or_else(|error| {
            let Error::NeedsInput(RuntimeInput::FunctionConstant { .. }) = error else {
                return Err(error);
            };
            // Provide fallback values without changing which constants are defined.
            // Do this before the slot split so both buffer variants use the same values.
            if !zero_unset_constants(&mut function)? {
                return Err(error);
            }
            device.compile_function(&function, &inputs, &budget)
        })
        .map_err(|e| e.to_string())?;
    // Prefer descriptors for read-only slots and bounded writes into a subrange
    // above the bound address. Keep the physical path for zero-based word writes,
    // including kernels that write indirect dispatch parameters.
    // The translator keeps pointer escapes and typed atomic roots physical.
    // A descriptor starts at the bound Metal pointer, so it cannot represent negative windows.
    let old_len = inputs.psb_slots.len();
    let mut partial = Vec::new();
    inputs.psb_slots.retain(|slot| {
        let Some(SlotInterface::Buffer(buffer)) = compiled.slots().get(slot) else {
            return true;
        };
        let prefer_descriptor = match (buffer.kind, buffer.access.read, buffer.access.write, buffer.window) {
            (BufferKind::Buffer | BufferKind::VisibleFunctionTable | BufferKind::IntersectionFunctionTable,
                true, false, Window::Whole | Window::Bounded { start: 0.., .. }) => true,
            (BufferKind::Buffer, false, true, Window::Bounded { start: 1.., .. }) => true,
            (BufferKind::Buffer, true, true, Window::Whole | Window::Bounded { start: 0.., .. }) => {
                partial.push(*slot);
                false
            }
            _ => false,
        };
        !prefer_descriptor
    });
    let compile_pipeline = |compiled| {
        if metal_stage != Stage::Kernel {
            let (pipeline, found) = device.link_mesh_function(&compiled, (max_threads != 0).then_some(max_threads))?;
            facts.set(found);
            return Ok(pipeline);
        }
        if let Some(tile) = tile {
            let mut descriptor = TileRenderPipelineDescriptor::new(StageSource::Compiled(compiled));
            descriptor.color_attachment_formats = tile.formats;
            descriptor.threadgroup_size_matches_tile_size = tile.tile_sized;
            descriptor.max_total_threads_per_threadgroup = (max_threads != 0).then_some(max_threads);
            return device.compile_tile_pipeline(&descriptor, &budget);
        }
        let mut descriptor = ComputePipelineDescriptor::new(StageSource::Compiled(compiled));
        descriptor.max_total_threads_per_threadgroup = (max_threads != 0).then_some(max_threads);
        device.compile_compute_pipeline(&descriptor, &budget)
    };
    let mixed = |inputs: &LoweringInputs| device.compile_function(&function, inputs, &budget).ok()
        .and_then(|compiled| compile_pipeline(compiled).ok())
        .filter(|candidate| {
            // The Direct ABI carries descriptor residuals in push data.
            candidate.layout.sets.iter().all(|set| set.bindings.iter().all(|binding| {
                !matches!(binding.source,
                    BindingSource::Synthetic { binding: SyntheticBinding::ArgumentTable, .. })
            }))
        });
    let original = match (inputs.psb_slots.len() != old_len).then(|| mixed(&inputs)).flatten() {
        Some(pipeline) => pipeline,
        None => compile_pipeline(compiled).map_err(|e| e.to_string())?,
    };
    if tile.is_some() {
        // The memory a pass keeps from one tile function or draw to the next: Direct passes have none.
        for binding in original.layout.sets.iter().flat_map(|set| &set.bindings) {
            match binding.source {
                BindingSource::Synthetic { binding: SyntheticBinding::TileMemory, .. } =>
                    return Err("a tile function's threadgroup memory is not implemented".into()),
                BindingSource::Synthetic { binding: SyntheticBinding::Imageblock, .. } =>
                    return Err("a tile function's explicit imageblock outside the color attachments is not implemented".into()),
                _ => {}
            }
        }
    }
    // Physical partial stores read as well as write the containing word.
    // Avoid probing ordinary read/write kernels, and retain the working
    // pipeline if the descriptor variant would exceed the ABI or budget.
    const OP_ATOMIC_AND: u32 = 240;
    const OP_ATOMIC_OR: u32 = 241;
    if partial.is_empty() ||
        !spirv_instructions(&original).any(|(op, _)| matches!(op, OP_ATOMIC_AND | OP_ATOMIC_OR)) {
        return Ok((original, facts.get()));
    }
    let mut probe = inputs.clone();
    probe.psb_slots.retain(|slot| !partial.contains(slot));
    let Some(candidate) = mixed(&probe) else { return Ok((original, facts.get())) };
    let narrow = narrow_storage_slots(&candidate);
    if partial.iter().all(|slot| narrow.contains(slot)) {
        Ok((candidate, facts.get()))
    } else if partial.iter().any(|slot| narrow.contains(slot)) {
        // A kernel can update narrow elements and independent whole words.
        inputs.psb_slots.retain(|slot| !narrow.contains(slot));
        Ok((mixed(&inputs).unwrap_or(original), facts.get()))
    } else {
        Ok((original, facts.get()))
    }
}

fn translate(
    pipeline: ComputePipeline,
    metal_stage: Stage,
    local: &[u32; 3],
    raytracing: bool,
    consume: impl FnOnce(&[u32], &CStr, &AirAbi) -> i32,
) -> Result<i32, String> {
    let mut rt_slots = Vec::new();
    let tile_function = pipeline.dependencies.iter().any(|d| d.fact == RuntimeFact::TileFunction);
    let mesh_function = matches!(metal_stage, Stage::Object | Stage::Mesh);
    let mut mesh_slots = 0u32;
    let mut blob_binding = u32::MAX;
    let mut descriptors = Vec::new();
    let mut storage_bindings = [0u32; METAL_BUFFER_SLOTS as usize];
    let mut heap_index = 0;
    for set in &pipeline.layout.sets {
        for descriptor in &set.bindings {
            if let Some(slot) = rt::slot(set.set, descriptor, raytracing, METAL_BUFFER_SLOTS)? {
                rt_slots.push(slot);
                continue;
            }
            if let BindingSource::Heap(class) = descriptor.source {
                let (flags, sample_type) = match class {
                    // Any image class (1D, 2D, 3D, cube; arrayed; multisampled; sampled or storage): the
                    // engine fills the heap from each texture's own packed sampled or storage descriptor
                    // (conformance D05), and the sampler heap from each sampler's own word, comparison included.
                    HandleClass::Image(image) => {
                        let ty = match image.sampled_type {
                            SampledType::Float => 0,
                            SampledType::Sint => 1,
                            SampledType::Uint => 2,
                            _ => return Err("unsupported indirect texture component type".into()),
                        };
                        let flags = if image.access == ImageAccess::Sampled {
                            TEX_SAMPLED
                        } else {
                            TEX_STORAGE | TEX_WRITE
                        };
                        (flags, ty)
                    }
                    HandleClass::Sampler { integer, .. } =>
                        (TEX_SAMPLER | TEX_LINEAR_TWIN | if integer { TEX_INTEGER_SAMPLER } else { 0 }, 0),
                    _ => return Err(format!("unsupported compute argument-buffer view {class:?}")),
                };
                descriptors.push(Descriptor {
                    binding: descriptor.binding, flags: flags | TEX_HEAP, heap_index,
                    texture_slot: u32::MAX, sampler_slot: u32::MAX, sample_type, sampler_state: 0,
                    min_lod_bits: 0, max_lod_bits: 0, storage_levels: 0,
                });
                heap_index += 1 + u32::from(flags & TEX_LINEAR_TWIN != 0);
                continue;
            }
            let levels = matches!(descriptor.source, BindingSource::Texture(slot)
                if descriptor.ty == vk::DescriptorType::STORAGE_IMAGE
                    && pipeline.dependencies.iter().any(|d|
                        d.fact == RuntimeFact::StorageTextureLevelViews { slot }));
            if set.set != 0 || (descriptor.count != 1 && !levels) {
                return Err("compute requires descriptor arrays outside the direct ABI".into());
            }
            let (texture, sampler, mut flags) = match descriptor.source {
                BindingSource::Buffer(slot) if descriptor.ty == vk::DescriptorType::STORAGE_BUFFER
                    && slot.class == SlotClass::Buffer && slot.index < METAL_BUFFER_SLOTS => {
                    storage_bindings[slot.index as usize] = descriptor.binding + 1;
                    continue;
                }
                BindingSource::Synthetic { binding, .. } if matches!(binding,
                    SyntheticBinding::HandleTable | SyntheticBinding::SamplerTable |
                    SyntheticBinding::FunctionTableDirectory | SyntheticBinding::FunctionTableSnapshot) => {
                    let table = match binding {
                        SyntheticBinding::HandleTable => 0,
                        SyntheticBinding::SamplerTable => 1,
                        SyntheticBinding::FunctionTableDirectory => 2,
                        _ => 3,
                    };
                    descriptors.push(Descriptor {
                        binding: descriptor.binding, flags: LOOKUP, heap_index: table,
                        texture_slot: u32::MAX, sampler_slot: u32::MAX, sample_type: 0, sampler_state: 0,
                        min_lod_bits: 0, max_lod_bits: 0, storage_levels: 0,
                    });
                    continue;
                }
                BindingSource::Synthetic { binding: SyntheticBinding::ConstantBlob, .. }
                 => {
                    blob_binding = descriptor.binding;
                    continue;
                }
                BindingSource::Synthetic { binding: binding @ (SyntheticBinding::MeshRecords | SyntheticBinding::MeshWork), .. }
                    if mesh_function && descriptor.ty == vk::DescriptorType::STORAGE_BUFFER => {
                    let slot = if binding == SyntheticBinding::MeshRecords { MESH_RECORDS_SLOT } else { MESH_WORK_SLOT };
                    if storage_bindings[slot as usize] != 0 {
                        return Err(format!("an object or mesh function that uses buffer {slot} is not implemented"));
                    }
                    storage_bindings[slot as usize] = descriptor.binding + 1;
                    mesh_slots |= 1 << slot;
                    continue;
                }
                BindingSource::TileAttachment(color) if color < 8 => {
                    // Its staging texture has an integer format, a signed attachment's its own.
                    let signed = pipeline.dependencies.iter().any(|d| matches!(d.fact,
                        RuntimeFact::TileAttachmentFormat { color: at, format } if at == color && matches!(format,
                            PixelFormat::R16Sint | PixelFormat::RG16Sint | PixelFormat::RGBA16Sint |
                            PixelFormat::R32Sint | PixelFormat::RG32Sint | PixelFormat::RGBA32Sint)));
                    descriptors.push(Descriptor {
                        binding: descriptor.binding, heap_index, flags: TEX_STORAGE | TEX_WRITE,
                        texture_slot: TILE_TEXTURE + color, sample_type: if signed { 1 } else { 2 },
                        sampler_slot: u32::MAX, sampler_state: 0, min_lod_bits: 0, max_lod_bits: 0, storage_levels: 0,
                    });
                    heap_index += 1;
                    continue;
                }
                BindingSource::Texture(slot) if matches!(descriptor.ty,
                    vk::DescriptorType::STORAGE_IMAGE | vk::DescriptorType::STORAGE_TEXEL_BUFFER) => {
                    (Some(slot), None, TEX_STORAGE)
                }
                BindingSource::Texture(slot) if matches!(descriptor.ty,
                    vk::DescriptorType::SAMPLED_IMAGE | vk::DescriptorType::UNIFORM_TEXEL_BUFFER) => {
                    (Some(slot), None, TEX_SAMPLED)
                }
                BindingSource::CombinedTextureSampler { texture, sampler } => {
                    (Some(texture), Some(sampler), TEX_SAMPLED | TEX_SAMPLER)
                }
                BindingSource::SeparateTexture { texture, .. } => (Some(texture), None, TEX_SAMPLED),
                BindingSource::HeapSampler { sampler, .. } |
                BindingSource::SeparateSampler { sampler, .. } => (None, Some(sampler), TEX_SAMPLER),
                BindingSource::Sampler(slot) => {
                    (None, Some(metal2vulkan::pipeline::CombinedSampler::new(
                        SamplerRef::Slot(slot.index), false, false,
                    )), TEX_SAMPLER)
                }
                source => return Err(format!("AIR descriptor {source:?} is outside the direct ABI")),
            };
            let mut sample_type = 0;
            if let Some(slot) = texture {
                let Some(SlotInterface::Texture(info)) = pipeline.interface.slots.get(&slot) else {
                    return Err(format!("AIR texture {slot:?} has no reflected slot"));
                };
                if slot.index >= if tile_function { TILE_TEXTURE } else { METAL_TEXTURE_SLOTS } {
                    return Err(format!("AIR texture {slot:?} exceeds the slot limit"));
                }
                sample_type = match info.sampled_type {
                    SampledType::Float => 0,
                    SampledType::Sint => 1,
                    SampledType::Uint => 2,
                    _ => return Err(format!("unsupported sample type for AIR texture {slot:?}")),
                };
                if flags & TEX_STORAGE != 0 && info.access.write {
                    flags |= TEX_WRITE;
                }
            }
            let (mut sampler_slot, mut sampler_state) = (u32::MAX, 0);
            if let Some(sampler) = sampler {
                if sampler.integer {
                    flags |= TEX_INTEGER_SAMPLER;
                }
                if let Some(state) = descriptor.immutable_sampler {
                    sampler_state = immutable_sampler_state(state)?;
                } else if let SamplerRef::Slot(index) = sampler.sampler {
                    if index >= METAL_SAMPLER_SLOTS {
                        return Err(format!("AIR sampler slot {index} is out of range"));
                    }
                    sampler_slot = index;
                    if texture.is_none() {
                        flags |= TEX_LINEAR_TWIN;
                    }
                } else {
                    return Err("missing constexpr compute sampler state".into());
                }
            }
            descriptors.push(Descriptor {
                binding: descriptor.binding,
                heap_index,
                flags,
                texture_slot: texture.map_or(u32::MAX, |slot| slot.index),
                sample_type,
                sampler_slot,
                sampler_state,
                min_lod_bits: descriptor.immutable_sampler.map_or(0, |s| s.min_lod.to_bits()),
                max_lod_bits: descriptor.immutable_sampler.map_or(0, |s| s.max_lod.to_bits()),
                storage_levels: if levels { descriptor.count } else { 0 },
            });
            heap_index += u32::from(texture.is_some()) * descriptor.count + u32::from(sampler.is_some()) +
                u32::from(flags & TEX_LINEAR_TWIN != 0);
        }
    }
    let blob = pipeline.stage.constant_blob.as_deref().unwrap_or_default();

    let mut bindings = 0u32;
    let mut writes = 0u32;
    for (slot, interface) in &pipeline.interface.slots {
        match interface {
            SlotInterface::Buffer(buffer) if !matches!(buffer.kind,
                BufferKind::Buffer | BufferKind::VisibleFunctionTable | BufferKind::IntersectionFunctionTable) => {
                return Err(format!("AIR resource {slot:?} requires an unsupported buffer kind {:?}", buffer.kind));
            }
            SlotInterface::Buffer(buffer)
                if slot.class == SlotClass::Buffer
                    && slot.index < METAL_BUFFER_SLOTS
                    && (buffer.form == BufferForm::Psb ||
                        (buffer.form == BufferForm::Descriptor(DescriptorView::Storage)
                            && (buffer.kind == BufferKind::Buffer || !buffer.access.write)
                            && storage_bindings[slot.index as usize] != 0)) =>
            {
                bindings |= 1 << slot.index;
                if buffer.access.write {
                    writes |= 1 << slot.index;
                }
            }
            SlotInterface::Texture(_) | SlotInterface::Sampler(_) => {}
            _ => {
                return Err(format!(
                    "AIR resource {slot:?} is outside the direct buffer ABI"
                ));
            }
        }
    }

    if mesh_function {
        let own = bindings & (1 << MESH_RECORDS_SLOT | 1 << MESH_WORK_SLOT);
        if own != 0 {
            return Err(format!("an object or mesh function that uses buffer {} is not implemented", own.trailing_zeros()));
        }
        bindings |= mesh_slots;
        writes |= mesh_slots;
    }

    let mut root_offset = u32::MAX;
    let mut region_offset = u32::MAX;
    let mut push_words = Vec::new();
    for push in &pipeline.interface.push {
        for field in &push.fields {
            match (field.field, field.loc) {
                (PushField::RootTableAddress, PushLoc::Push { offset }) => root_offset = offset,
                (PushField::ExecutionStatusAddress, PushLoc::Push { offset }) =>
                    push_words.push(PushWord { offset, kind: PushKind::ExecutionStatus, index: 0, mask: 0 }),
                (PushField::SlotGuestBase(slot), PushLoc::Push { offset }) if slot.index < METAL_BUFFER_SLOTS =>
                    push_words.push(PushWord { offset, kind: PushKind::GuestBase, index: slot.index, mask: 0 }),
                (PushField::DispatchRegion, PushLoc::Push { offset }) => region_offset = offset,
                (PushField::SlotBindOffset(slot), PushLoc::Push { offset })
                    if slot.index < METAL_BUFFER_SLOTS && storage_bindings[slot.index as usize] != 0 =>
                    push_words.push(PushWord { offset, kind: PushKind::BindOffset, index: slot.index, mask: u32::MAX }),
                (PushField::TextureLevels(slot), PushLoc::Push { offset }) =>
                    push_words.push(PushWord { offset, kind: PushKind::TextureLevels, index: slot.index, mask: u32::MAX }),
                (PushField::TextureIntegerChannels(slot), PushLoc::Push { offset }) =>
                    push_words.push(PushWord { offset, kind: PushKind::TextureIntegerChannels, index: slot.index, mask: u32::MAX }),
                (PushField::Specialized(SpecKey::OutOfBoundsAlpha(slot)), PushLoc::Push { offset }) =>
                    push_words.push(PushWord { offset, kind: PushKind::TextureAlpha, index: slot.index, mask: u32::MAX }),
                (PushField::Specialized(SpecKey::SamplerState { slot, fields }), PushLoc::Push { offset }) =>
                    push_words.push(PushWord { offset, kind: PushKind::SamplerState, index: slot.index, mask: fields }),
                (PushField::RenderTargetArrayLength, PushLoc::Push { offset }) =>
                    push_words.push(PushWord { offset, kind: PushKind::RenderArea, index: 0, mask: u32::MAX }),
                (PushField::ViewportCount, PushLoc::Push { offset }) =>
                    push_words.push(PushWord { offset, kind: PushKind::RenderArea, index: 1, mask: u32::MAX }),
                (other, _) if mesh_function => return Err(format!("unsupported object or mesh push field {other:?}")),
                _ => {}
            }
        }
    }

    let mut threadgroup_mask = 0u32;
    for arg in &pipeline.interface.threadgroup {
        if arg.index >= METAL_BUFFER_SLOTS {
            return Err(format!("AIR threadgroup slot {} is out of range", arg.index));
        }
        threadgroup_mask |= 1 << arg.index;
    }
    for spec in &pipeline.stage.specialization.constants {
        if let SpecKey::TgLength(index) = spec.key {
            if index >= METAL_BUFFER_SLOTS {
                return Err(format!("AIR threadgroup slot {index} is out of range"));
            }
            threadgroup_mask |= 1 << index;
        }
    }

    // Values and their specialization kinds travel together so the native
    // engine can compile edge-group and dynamic shared-memory variants from
    // the same SPIR-V without retranslating the Metal library.
    let imageblock_cell_bytes = pipeline.dependencies.iter().find_map(|dep| match dep.fact {
        RuntimeFact::ImageblockSize { cell_bytes } => Some(cell_bytes),
        _ => None,
    }).unwrap_or(0);
    let specs: Vec<_> = pipeline
        .stage
        .specialization
        .constants
        .iter()
        .filter_map(|spec| {
            let (value, kind, index, mask) = match spec.key {
                SpecKey::LocalSize(Axis::X) | SpecKey::ObjectLocalSize(Axis::X) => (local[0], SpecKind::LocalX, 0, u32::MAX),
                SpecKey::LocalSize(Axis::Y) | SpecKey::ObjectLocalSize(Axis::Y) => (local[1], SpecKind::LocalY, 0, u32::MAX),
                SpecKey::LocalSize(Axis::Z) | SpecKey::ObjectLocalSize(Axis::Z) => (local[2], SpecKind::LocalZ, 0, u32::MAX),
                SpecKey::FlatLocalSize | SpecKey::ObjectFlatLocalSize => (local.iter().product(), SpecKind::FlatLocal, 0, u32::MAX),
                SpecKey::MultiRegion | SpecKey::ObjectMultiRegion => (0, SpecKind::Region, 0, u32::MAX),
                SpecKey::TgLength(index) => (0, SpecKind::ThreadgroupLength, index, u32::MAX),
                SpecKey::OutOfBoundsAlpha(slot) => (0, SpecKind::TextureAlpha, slot.index, u32::MAX),
                SpecKey::SamplerState { slot, fields } => (0, SpecKind::SamplerState, slot.index, fields),
                SpecKey::ImageblockWidth => (0, SpecKind::ImageblockWidth, imageblock_cell_bytes, u32::MAX),
                SpecKey::ImageblockHeight => (0, SpecKind::ImageblockHeight, imageblock_cell_bytes, u32::MAX),
                // The GPU says of any texture, sparse or not, whether a texel has memory.
                SpecKey::SparseTexture(_) => (1, SpecKind::Fixed, 0, u32::MAX),
                SpecKey::RenderAreaWidth => (0, SpecKind::RenderAreaWidth, 0, u32::MAX),
                SpecKey::RenderAreaHeight => (0, SpecKind::RenderAreaHeight, 0, u32::MAX),
                SpecKey::Presence(slot)
                    if slot.class == SlotClass::Buffer && slot.index < METAL_BUFFER_SLOTS =>
                {
                    (u32::from(bindings & (1 << slot.index) != 0), SpecKind::Fixed, 0, u32::MAX)
                }
                SpecKey::Presence(slot) if slot.class == SlotClass::Texture || slot.class == SlotClass::Sampler =>
                    (u32::from(pipeline.interface.slots.contains_key(&slot)), SpecKind::Fixed, 0, u32::MAX),
                _ => return None,
            };
            Some(Spec { id: spec.id, value, kind, index, mask })
        })
        .collect();
    let entry =
        std::ffi::CString::new(pipeline.stage.entry_point.as_str()).map_err(|e| e.to_string())?;
    let abi = AirAbi {
        bindings,
        writes,
        root_offset,
        region_offset,
        threadgroup_mask,
        static_threadgroup_bytes: pipeline.metal_info.static_threadgroup_memory_length,
        blob_binding,
        blob: blob.as_ptr(),
        blob_bytes: blob.len(),
        specs: specs.as_ptr(),
        spec_count: specs.len(),
        descriptors: descriptors.as_ptr(),
        descriptor_count: descriptors.len(),
        push_words: push_words.as_ptr(),
        push_word_count: push_words.len(),
        rt_slots: rt_slots.as_ptr(),
        rt_count: rt_slots.len(),
        storage_bindings,
        bind_offsets: 0,
    };
    Ok(consume(&pipeline.stage.spirv, &entry, &abi))
}

// The C++ caller keeps the input and error buffers alive until this returns.
// Translated words and specialization values are borrowed during the callback only.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn piano_direct_translate_air(
    input: *const u8,
    bytes: usize,
    entry: *const c_char,
    local: *const [u32; 3],
    raytracing: bool,
    constants: *const FunctionConstant,
    constant_count: usize,
    consume: Consume,
    context: *mut std::ffi::c_void,
    error: *mut u8,
    capacity: usize,
) -> i32 {
    unsafe {
        piano_direct_translate_linked_air(
            input, bytes, entry, local, raytracing, constants, constant_count,
            std::ptr::null(), 0,
            ComputeCaps::UNSIZED,
            consume, context, error, capacity,
        )
    }
}

pub(super) unsafe fn constant_values(
    constants: *const FunctionConstant,
    count: usize,
) -> Result<FunctionConstantValues, String> {
    let mut values = FunctionConstantValues::defaults();
    if count != 0 {
        for constant in unsafe { slice::from_raw_parts(constants, count) } {
            let ty = DataType::try_from(constant.metal_data_type)
                .map_err(|_| format!("unknown Metal function constant type {}", constant.metal_data_type))?;
            let bytes = unsafe { slice::from_raw_parts(constant.bytes, constant.length) };
            let value = FunctionConstantValue::new(ty, bytes);
            if constant.name_length == 0 {
                values.by_index.insert(constant.index, value);
            } else {
                let name = unsafe { slice::from_raw_parts(constant.name, constant.name_length) };
                let name = std::str::from_utf8(name).map_err(|error| error.to_string())?;
                values.by_name.insert(name.into(), value);
            }
        }
    }
    Ok(values)
}

#[repr(C)]
#[derive(Default)]
pub struct ReflectedBinding {
    kind: u32,
    access: u32,
    index: u32,
    data_type: u32,
    texture_type: u32,
    array_length: u32,
    alignment: u64,
    data_size: u64,
    used: bool,
    argument: bool,
    depth: bool,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn piano_direct_compute_reflection(
    input: *const u8,
    bytes: usize,
    entry: *const c_char,
    constants: *const FunctionConstant,
    constant_count: usize,
    context: *mut std::ffi::c_void,
    visit: extern "C" fn(*mut std::ffi::c_void, *const u8, usize, *const ReflectedBinding),
) -> bool {
    if input.is_null() || bytes == 0 || bytes > isize::MAX as usize || entry.is_null() {
        return false;
    }
    std::panic::catch_unwind(|| {
        let input = unsafe { slice::from_raw_parts(input, bytes) };
        let Ok(entry) = unsafe { CStr::from_ptr(entry) }.to_str() else { return false };
        let Ok(function) = load_function(input, entry) else { return false };
        let Ok(values) = (unsafe { constant_values(constants, constant_count) }) else { return false };
        let mut function = FunctionDescriptor::new(function);
        function.constants = values;
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(function));
        let Ok(reflection) = descriptor.reflection(&Budget::standard()) else { return false };
        for binding in reflection.bindings() {
            let mut row = ReflectedBinding {
                kind: binding.binding_type().as_raw() as u32,
                access: binding.access().as_raw() as u32,
                index: binding.index(),
                used: binding.is_used(),
                argument: binding.is_argument(),
                ..Default::default()
            };
            if let Some(buffer) = binding.buffer() {
                row.alignment = buffer.buffer_alignment();
                row.data_size = buffer.buffer_data_size();
                row.data_type = buffer.buffer_data_type().as_raw() as u32;
            } else if let Some(threadgroup) = binding.threadgroup() {
                row.alignment = threadgroup.threadgroup_memory_alignment();
                row.data_size = threadgroup.threadgroup_memory_data_size();
            } else if let Some(texture) = binding.texture() {
                row.data_type = texture.texture_data_type().as_raw() as u32;
                row.texture_type = texture.texture_type().as_raw() as u32;
                row.array_length = texture.array_length();
                row.depth = texture.is_depth_texture();
            }
            visit(context, binding.name().as_ptr(), binding.name().len(), &row);
        }
        true
    })
    .unwrap_or(false)
}

// As with the single-function ABI, all source and constant spans are borrowed
// until this returns. Linked Metal functions retain their own library and values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn piano_direct_translate_linked_air(
    input: *const u8,
    bytes: usize,
    entry: *const c_char,
    local: *const [u32; 3],
    raytracing: bool,
    constants: *const FunctionConstant,
    constant_count: usize,
    linked: *const AirLink,
    linked_count: usize,
    caps: ComputeCaps,
    consume: Consume,
    context: *mut std::ffi::c_void,
    error: *mut u8,
    capacity: usize,
) -> i32 {
    let result = std::panic::catch_unwind(|| {
        let local = unsafe { &*local };
        if local.contains(&0)
            || local.iter().zip(MAX_WORKGROUP_SIZE).any(|(&axis, limit)| axis > limit)
            || local.iter().product::<u32>() > MAX_WORKGROUP_INVOCATIONS
        {
            return Err("invalid A830 threadgroup dimensions".into());
        }
        let full_subgroups = caps.native_subgroup_size != 0
            && local.iter().product::<u32>().is_multiple_of(caps.native_subgroup_size);
        let function = unsafe { linked_descriptor(input, bytes, entry, constants, constant_count, linked, linked_count) }?;
        let tile = unsafe { tile_link(linked, linked_count) }?;
        let payload = unsafe { mesh_link(linked, linked_count) }?;
        let metal_stage = match function.function.info().stage {
            FunctionStage::Object => Stage::Object,
            FunctionStage::Mesh => Stage::Mesh,
            _ => Stage::Kernel,
        };
        let (pipeline, _) = compile_pipeline(function, tile.as_ref(), payload, raytracing, 0, caps, full_subgroups)?;
        translate(
            pipeline,
            metal_stage,
            local,
            raytracing,
            |words, entry, abi| unsafe {
                consume(context, words.as_ptr(), words.len(), entry.as_ptr(), abi)
            },
        )
    });
    report_result(result, error, capacity)
}

#[repr(C)]
pub struct ComputeInfo {
    static_threadgroup_bytes: u32,
    max_total_threads: u32,
    thread_execution_width: u32,
    /// Of an object or mesh function (`MeshFunctionFacts`), zero for any other.
    payload_bytes: u32,
    payload_words: u32,
    group_words: u32,
    vertices: u32,
    primitives: u32,
    corners: u32,
}

// Use the same AIR lowering and profile as dispatch, including linked functions
// and specialized constants, without compiling a particular local size to IR3.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn piano_direct_linked_air_info(
    input: *const u8,
    bytes: usize,
    entry: *const c_char,
    raytracing: bool,
    constants: *const FunctionConstant,
    constant_count: usize,
    linked: *const AirLink,
    linked_count: usize,
    max_threads: u32,
    caps: ComputeCaps,
    out: *mut ComputeInfo,
    error: *mut u8,
    capacity: usize,
) -> i32 {
    let result = std::panic::catch_unwind(|| {
        let function = unsafe { linked_descriptor(input, bytes, entry, constants, constant_count, linked, linked_count) }?;
        // A Metal pipeline can also be dispatched with partial subgroups.
        let tile = unsafe { tile_link(linked, linked_count) }?;
        let payload = unsafe { mesh_link(linked, linked_count) }?;
        let (pipeline, mesh) = compile_pipeline(function, tile.as_ref(), payload, raytracing, max_threads, caps, false)?;
        let info = pipeline.metal_info;
        unsafe {
            out.write(ComputeInfo {
                static_threadgroup_bytes: info.static_threadgroup_memory_length,
                max_total_threads: info.max_total_threads_per_threadgroup,
                thread_execution_width: info.thread_execution_width,
                payload_bytes: mesh.payload_bytes,
                payload_words: mesh.payload_words,
                group_words: mesh.group_words,
                vertices: mesh.vertices,
                primitives: mesh.primitives,
                corners: mesh.corners,
            });
        }
        Ok(0)
    });
    report_result(result, error, capacity)
}

unsafe fn linked_descriptor(
    input: *const u8,
    bytes: usize,
    entry: *const c_char,
    constants: *const FunctionConstant,
    constant_count: usize,
    linked: *const AirLink,
    linked_count: usize,
) -> Result<FunctionDescriptor, String> {
    let input = unsafe { slice::from_raw_parts(input, bytes) };
    let entry = unsafe { CStr::from_ptr(entry) }
        .to_str()
        .map_err(|e| e.to_string())?;
    let (links, preloaded) = unsafe { air_links(linked, linked_count) }?;
    let mut function = FunctionDescriptor::new(load_function(input, entry)?).with_linked(links);
    set_libraries(&mut function, preloaded);
    function.constants = unsafe { constant_values(constants, constant_count) }?;
    Ok(function)
}

pub(crate) fn set_libraries(function: &mut FunctionDescriptor, preloaded: Vec<DynamicLibrary>) {
    // An import may refer to the flat namespace or to the install name
    // embedded by the source compiler. Preserve first-match precedence.
    for library in &preloaded {
        function.libraries.loaded.entry(library.install_name().into()).or_insert_with(|| library.clone());
    }
    function.libraries.preloaded = preloaded;
}

unsafe fn air_link(link: &AirLink) -> Result<LinkedFunction, String> {
    let input = unsafe { slice::from_raw_parts(link.input, link.bytes) };
    let entry = unsafe { CStr::from_ptr(link.entry) }.to_str().map_err(|error| error.to_string())?;
    let mut function = LinkedFunction::new(load_function(input, entry)?)
        .with_constants(unsafe { constant_values(link.constants, link.constant_count) }?);
    if !link.specialized_name.is_null() {
        let name = unsafe { CStr::from_ptr(link.specialized_name) }
            .to_str().map_err(|error| error.to_string())?;
        function = function.with_specialized_name(Some(name.into()));
    }
    Ok(function)
}

pub(crate) unsafe fn air_links(
    linked: *const AirLink, linked_count: usize,
) -> Result<(LinkedFunctions, Vec<DynamicLibrary>), String> {
    let mut preloaded = Vec::new();
    let mut links = LinkedFunctions::new();
    if linked_count != 0 {
        for link in unsafe { slice::from_raw_parts(linked, linked_count) } {
            if link.visibility == TILE_LINK || link.visibility == MESH_LINK {
                continue;
            }
            if link.visibility == 3 {
                let bytes = unsafe { slice::from_raw_parts(link.input, link.bytes) };
                let library = cached_library(bytes, ParseKind::Parse).map_err(|e| e.to_string())?;
                preloaded.push(DynamicLibrary::loaded(library).map_err(|e| e.to_string())?);
                continue;
            }
            let function = unsafe { air_link(link) }?;
            match link.visibility {
                0 => links.functions.push(function),
                1 => links.private_functions.push(function),
                2 => links.binary_functions.push(function.with_precompiled(true)),
                _ => return Err("invalid linked Metal function visibility".into()),
            }
        }
    }
    Ok((links, preloaded))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn piano_direct_dynamic_library(
    input: *const u8, bytes: usize, validate: bool, context: *mut std::ffi::c_void,
    visit: extern "C" fn(*mut std::ffi::c_void, *const u8, usize),
) -> bool {
    if input.is_null() || bytes == 0 || bytes > isize::MAX as usize {
        return false;
    }
    std::panic::catch_unwind(|| {
        let library = Library::parse(unsafe { slice::from_raw_parts(input, bytes) }).ok()?;
        let dynamic = if validate {
            DynamicLibrary::new(library, &Budget::standard())
        } else {
            DynamicLibrary::loaded(library)
        }.ok()?;
        let name = dynamic.install_name();
        visit(context, name.as_ptr(), name.len());
        Some(())
    }).ok().flatten().is_some()
}

/// The two passes between a mesh draw's object and mesh dispatches (`bind::mesh_scan`), as SPIR-V with entry `main` and
/// storage buffers at bindings 0 to 3 (work, status, Metal's indirect arguments, records): the scan, or with
/// `object_arguments` the pass that reads an indirect draw's object grid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn piano_direct_mesh_pass(
    object_arguments: bool, context: *mut std::ffi::c_void,
    visit: extern "C" fn(*mut std::ffi::c_void, *const u32, usize),
) -> bool {
    std::panic::catch_unwind(|| {
        let device = Device::new(compute_description(false, ComputeCaps::UNSIZED, false), crate::gfx::device_policy()).ok()?;
        let module = if object_arguments {
            metal2vulkan::bind::mesh_object_arguments_module(&device)
        } else {
            metal2vulkan::bind::mesh_scan_module(&device)
        }.ok()?;
        visit(context, module.spirv.as_ptr(), module.spirv.len());
        Some(())
    }).ok().flatten().is_some()
}

/// The parameter data (`copyParameterDataToBuffer:offset:`) of a rasterization rate map that squeezes nothing, which is what
/// a shader's `rasterization_rate_map_data` decodes. A null `out` asks for its size; 0 says that there is no such map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn piano_direct_rate_map(width: u32, height: u32, layers: u32, out: *mut u8, capacity: usize) -> usize {
    std::panic::catch_unwind(|| {
        use metal2vulkan::bind::{RasterizationRateMap, RateMapDescriptor, RateMapLayerDescriptor};
        let mut descriptor = RateMapDescriptor::new([width, height]);
        descriptor.layers = vec![RateMapLayerDescriptor::new(vec![1.0], vec![1.0]); layers as usize];
        let map = RasterizationRateMap::new(&descriptor).ok()?;
        let bytes = map.to_bytes();
        if out.is_null() {
            return Some(bytes.len());
        }
        if capacity < bytes.len() {
            return None;
        }
        unsafe { slice::from_raw_parts_mut(out, bytes.len()) }.copy_from_slice(&bytes);
        Some(bytes.len())
    }).ok().flatten().unwrap_or(0)
}

// The inliner's case labels depend on the specialized AIR identity. Query
// the same assignment when an application fills a mutable function table.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn piano_direct_function_word(
    linked: *const AirLink, count: usize, candidate: *const AirLink,
) -> u32 {
    std::panic::catch_unwind(|| {
        let (links, _) = unsafe { air_links(linked, count) }.ok()?;
        let function = unsafe { air_link(candidate.as_ref()?) }.ok()?;
        links.function_handle(&function).map(|handle| handle.word())
    }).ok().flatten().unwrap_or(0)
}

fn report_result(result: std::thread::Result<Result<i32, String>>, error: *mut u8, capacity: usize) -> i32 {
    let failure = match result {
        Ok(Ok(status)) => return status,
        Ok(Err(message)) => message,
        Err(_) => "AIR translator panicked".into(),
    };
    if capacity != 0 {
        let output = unsafe { slice::from_raw_parts_mut(error, capacity) };
        let size = failure.len().min(capacity - 1);
        output[..size].copy_from_slice(&failure.as_bytes()[..size]);
        output[size] = 0;
    }
    -1
}

// Keep the compiler's recursive layout intact across the Objective-C boundary.
// A nested encoder owns its own Arc and can outlive the parent encoder.
use metal2vulkan::bind::{ArgumentBufferLayout, ArgumentDescriptor, ArgumentType};
use std::sync::Arc;

#[repr(C)]
pub struct ArgumentSpec {
    data_type: u32,
    index: u32,
    count: u32,
    alignment: u32,
}

#[repr(C)]
pub struct ArgumentLayout {
    layout: *const ArgumentBufferLayout,
    bytes: u64,
    alignment: u64,
}

impl ArgumentLayout {
    fn export(layout: Arc<ArgumentBufferLayout>) -> Self {
        Self {
            bytes: layout.encoded_length,
            alignment: layout.alignment,
            layout: Arc::into_raw(layout),
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn piano_argument_layout(
    specs: *const ArgumentSpec, count: usize,
    input: *const u8, bytes: usize, entry: *const c_char, index: u32,
    constants: *const FunctionConstant, constant_count: usize,
) -> ArgumentLayout {
    std::panic::catch_unwind(|| {
        let layout = if !input.is_null() && !entry.is_null() {
            let name = unsafe { CStr::from_ptr(entry) }.to_str().ok()?;
            let function = load_function(unsafe { slice::from_raw_parts(input, bytes) }, name).ok()?;
            let values = unsafe { constant_values(constants, constant_count) }.ok()?;
            function.argument_buffer_layout(index, &values, &Budget::standard()).ok()?
        } else {
            if specs.is_null() || count == 0 {
                return None;
            }
            let mut descriptors = Vec::with_capacity(count);
            for spec in unsafe { slice::from_raw_parts(specs, count) } {
                let mut arg = ArgumentDescriptor::new(DataType::try_from(spec.data_type).ok()?, spec.index);
                arg.array_length = spec.count;
                arg.constant_block_alignment = spec.alignment;
                descriptors.push(arg);
            }
            ArgumentBufferLayout::from_descriptors(&descriptors).ok()?
        };
        Some(ArgumentLayout::export(Arc::new(layout)))
    }).ok().flatten().unwrap_or(ArgumentLayout {
        layout: std::ptr::null(), bytes: 0, alignment: 1,
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn piano_argument_release(layout: *const ArgumentBufferLayout) {
    if !layout.is_null() {
        drop(unsafe { Arc::from_raw(layout) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn piano_argument_place(
    layout: &ArgumentBufferLayout, index: u32, constant: bool,
    offset: &mut u64, nested: *mut ArgumentLayout,
) -> bool {
    let Some(place) = layout.argument(index) else { return false };
    if !nested.is_null() {
        let Some(child) = place.nested else { return false };
        unsafe { *nested = ArgumentLayout::export(child) };
    } else if (place.ty == ArgumentType::Constant) != constant ||
        (!constant && place.size != 8) {
        return false;
    }
    *offset = place.offset;
    true
}

#[unsafe(no_mangle)]
pub extern "C" fn piano_argument_texture_flags(format: u32) -> u32 {
    use metal2vulkan::{bind, metal::PixelFormat};
    PixelFormat::try_from(format).map(|pf|
        bind::handle_entry_flags(&bind::TextureFacts::new(TextureType::Type2D, pf))
    ).unwrap_or(0)
}
