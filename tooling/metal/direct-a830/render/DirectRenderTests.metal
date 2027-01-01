// SPDX-License-Identifier: MIT
#include <metal_stdlib>
using namespace metal;

struct RebindVertex {
    float3 position [[attribute(0)]];
};

struct RebindPosition {
    float4 position [[position]];
};

struct RebindCamera {
    float4 color;
    float4x4 matrix;
};

struct RebindClassVertex {
    float3 position [[attribute(0)]];
    int vclass [[attribute(1)]];
};

inline RebindPosition rebind_camera_position(float3 position, float4x4 matrix, float distance)
{
    const float2 corner(matrix[0].w, matrix[1].w);
    const float2 center(matrix[2].w, matrix[3].w);
    const float2 xy = (center + corner * position.xy) * abs(distance * position.z);
    return {float4(xy, 0.5f, 1.0f)};
}

vertex RebindPosition vertex_rebind_constant_vs(RebindVertex in [[stage_in]],
                                                constant RebindCamera& camera [[buffer(0)]])
{
    return rebind_camera_position(in.position, camera.matrix, camera.color.a);
}

vertex RebindPosition vertex_rebind_indexed_vs(RebindClassVertex in [[stage_in]],
                                               const device RebindCamera* cameras [[buffer(0)]],
                                               uint instance [[instance_id]])
{
    if (in.vclass != 32)
        return {float4(in.position.xy, 0.5f, 1.0f)};
    return rebind_camera_position(in.position, cameras[instance].matrix, cameras[instance].color.a);
}

fragment float4 vertex_rebind_fs() { return float4(0.0f, 0.0f, 0.0f, 1.0f); }

constant float vertexShift [[function_constant(0)]];
constant float exposure [[function_constant(2)]];

struct Vertex {
    float4 position [[attribute(0)]];
    float2 uv [[attribute(3)]];
};

struct Varying {
    float4 position [[position]];
    float2 uv [[user(uv), center_perspective]];
};

// Metal's whole vertex attribute range, indices 0..30 (W-136 V20: 31 VFD slots of the A830's 32).
struct WideVertex {
    float4 position [[attribute(0)]];
    float a1 [[attribute(1)]];
    float a2 [[attribute(2)]];
    float a3 [[attribute(3)]];
    float a4 [[attribute(4)]];
    float a5 [[attribute(5)]];
    float a6 [[attribute(6)]];
    float a7 [[attribute(7)]];
    float a8 [[attribute(8)]];
    float a9 [[attribute(9)]];
    float a10 [[attribute(10)]];
    float a11 [[attribute(11)]];
    float a12 [[attribute(12)]];
    float a13 [[attribute(13)]];
    float a14 [[attribute(14)]];
    float a15 [[attribute(15)]];
    float a16 [[attribute(16)]];
    float a17 [[attribute(17)]];
    float a18 [[attribute(18)]];
    float a19 [[attribute(19)]];
    float a20 [[attribute(20)]];
    float a21 [[attribute(21)]];
    float a22 [[attribute(22)]];
    float a23 [[attribute(23)]];
    float a24 [[attribute(24)]];
    float a25 [[attribute(25)]];
    float a26 [[attribute(26)]];
    float a27 [[attribute(27)]];
    float a28 [[attribute(28)]];
    float a29 [[attribute(29)]];
    float a30 [[attribute(30)]];
};

// It reads [[vertex_id]] and [[instance_id]] as well: the engine's source validation keeps their registers clear
// of fetch slot 30's.
vertex Varying wide_vs(WideVertex in [[stage_in]], uint vertex_id [[vertex_id]], uint instance_id [[instance_id]]) {
    const float sum = in.a1 + in.a2 + in.a3 + in.a4 + in.a5 + in.a6 + in.a7 + in.a8 + in.a9 + in.a10 + in.a11 + in.a12 + in.a13 + in.a14 + in.a15 + in.a16 + in.a17 + in.a18 + in.a19 + in.a20 + in.a21 + in.a22 + in.a23 + in.a24 + in.a25 + in.a26 + in.a27 + in.a28 + in.a29 + in.a30;
    return {in.position, float2(sum + float(vertex_id) / 64, in.a30 + float(instance_id))};
}

vertex Varying quad_vs(Vertex in [[stage_in]], constant float4 &offset [[buffer(1)]]) {
    return {in.position + offset, in.uv};
}

vertex Varying special_vs(Vertex in [[stage_in]]) {
    return {in.position + float4(vertexShift, 0, 0, 0), in.uv};
}

fragment float4 textured_fs(Varying in [[stage_in]], texture2d<float> texture [[texture(0)]],
                            sampler filtering [[sampler(0)]], constant float4 &tint [[buffer(4)]]) {
    return texture.sample(filtering, in.uv) * tint;
}

fragment float4 lut_fs(Varying in [[stage_in]], texture3d<float> lookup [[texture(0)]],
                       sampler filtering [[sampler(0)]]) {
    return lookup.sample(filtering, float3(in.uv, 1.625f), level(0.0f));
}

constant uint resident_colors[] = {0x10203040, 0xbca9b8a0, 0x34438806, 0xe5b7d8a6};

fragment float4 resident_blob_fs(Varying in [[stage_in]]) {
    // Byte addressing keeps the constant table in the translator's blob.
    auto bytes = reinterpret_cast<constant const uchar*>(resident_colors);
    return float4(float(bytes[uint(in.position.x) & 15]) / 255, 0, 0, 1);
}

fragment float4 hdr_fs(Varying in [[stage_in]]) {
    return float4(2.0f, in.uv, 1);
}

fragment float4 special_fs(Varying in [[stage_in]]) {
    return float4(exposure, in.uv, 1);
}

// Constants a caller may leave unset, as Core Animation does: `gain` is read unguarded (Metal accepts
// it; the translator needs a value), `tintLevel` only behind is_function_constant_defined.
constant float gain [[function_constant(5)]];
constant float tintLevel [[function_constant(7)]];

fragment float4 optional_fs(Varying in [[stage_in]]) {
    return float4(gain, is_function_constant_defined(tintLevel) ? tintLevel : 0.75f, in.uv.x, 1);
}

vertex Varying mesh_vs(Vertex in [[stage_in]], uint instance [[instance_id]],
                       uint index [[vertex_id]]) {
    float4 offset = float4(float(instance) * .02f, float(index & 1) * .03f, 0, 0);
    return {in.position + offset, in.uv};
}

fragment float4 flat_fs(Varying in [[stage_in]]) {
    return float4(in.uv, .25f, 1);
}

// W-093: a point list whose vertex function writes its size, as Apple's GL layer writes
// gl_PointSize (quad_vs writes none: the translator exports 1.0 for it).
struct PointVarying {
    float4 position [[position]];
    float2 uv [[user(uv), center_perspective]];
    float size [[point_size]];
};

vertex PointVarying point_vs(Vertex in [[stage_in]], constant float4 &size [[buffer(1)]]) {
    return {in.position, in.uv, size.x};
}

fragment float4 lrz_discard_fs(Varying in [[stage_in]]) {
    if (in.uv.x < .5f)
        discard_fragment();
    return float4(in.uv, .25f, 1);
}

struct LrzDepthOutput {
    float4 color [[color(0)]];
    float depth [[depth(any)]];
};

fragment LrzDepthOutput lrz_depth_fs(Varying in [[stage_in]]) {
    return {float4(in.uv, .25f, 1), in.uv.x};
}

// Vertex-pulling fixtures for the two polyline pipeline shapes.
struct PolylineUniforms {
    float4 color;
    float2 viewportSize;
    float lineWidth;
};

struct PolylineVarying {
    float4 position [[position]];
    float4 color [[user(polyline_color), center_perspective]];
};

using PolylinePositions = packed_float3[6];
using PolylineColors = float4[6];

vertex PolylineVarying polyline_uniform_vs(uint index [[vertex_id]],
    constant PolylinePositions &positions [[buffer(1)]],
    constant PolylineUniforms &uniforms [[buffer(2)]])
{
    float3 p = float3(positions[index % 6]);
    p.xy += (index & 1) * uniforms.lineWidth / uniforms.viewportSize;
    return {float4(p, 1), uniforms.color};
}

vertex PolylineVarying polyline_smooth_vs(uint index [[vertex_id]],
    constant PolylinePositions &positions [[buffer(1)]],
    constant PolylineUniforms &uniforms [[buffer(2)]],
    constant PolylineColors &colors [[buffer(3)]])
{
    float3 p = float3(positions[index % 6]);
    p.xy += (index & 1) * uniforms.lineWidth / uniforms.viewportSize;
    return {float4(p, 1), colors[index % 6] * uniforms.color};
}

fragment float4 polyline_color_fs(PolylineVarying in [[stage_in]]) {
    return in.color;
}

// dm-115: an attribute the vertex function fetches itself (Blender's overlay_extra `int vclass`).
// A signed-integer format read into an integer input has no fixed-function form the translator
// admits, so vclass is pulled: its element offset is the vertex index times its layout's stride,
// a push field of the vertex stage (GFX_VERTEX_STRIDE).
struct PulledVertex {
    float3 position [[attribute(0)]];
    int vclass [[attribute(1)]];
};

vertex Varying pulled_vs(PulledVertex in [[stage_in]], constant float4 &offset [[buffer(2)]]) {
    return {float4(in.position, 1.0f) + offset * float(in.vclass), float2(float(in.vclass), 0)};
}

fragment float4 private_scratch_fs(Varying in [[stage_in]], constant uint& index [[buffer(4)]]) {
    volatile thread float values[256];
    for (uint i = 0; i < 256; ++i)
        values[i] = sin(in.uv.x + float(i));
    for (uint i = 0; i < (index & 255); ++i) {
        const uint j = (index ^ (i * 17)) & 255;
        values[j] = fma(values[(j + 53) & 255], values[i], values[(i + 1) & 255]);
    }
    return float4(values[index & 255]);
}

// Weather's vfx-default shaders (Step 74: `unsupported: VertexAmplification; needs
// AnyOf([[Feature(Multiview)]]) at metadata of entry custom_mesh_vert, argument 9`, and
// particle_quad_vert, argument 19): the amplification id and count are vertex arguments. The
// draw is split down the middle, one amplification each; the fragment echoes id and count.
struct Amplified {
    float4 position [[position]];
    float2 uv [[user(uv), center_perspective]];
    float2 amplification [[user(amplification)]];
};

vertex Amplified amp_vs(Vertex in [[stage_in]], uint amplificationID [[amplification_id]],
                        uint amplificationCount [[amplification_count]]) {
    Amplified out;
    float2 p = in.position.xy / float2(float(amplificationCount), 1.0f);
    p.x += (amplificationID == 0 ? -1.0f : 1.0f) * (1.0f - 1.0f / float(amplificationCount));
    out.position = float4(p, in.position.zw);
    out.uv = in.uv;
    out.amplification = float2(float(amplificationID), float(amplificationCount));
    return out;
}

fragment float4 amp_fs(Varying in [[stage_in]]) {
    return float4(in.uv, .25f, 1);
}

// The fragment function may read the amplification id as well.
fragment float4 amp_id_fs(Varying in [[stage_in]], uint amplificationID [[amplification_id]]) {
    return float4(in.uv, float(amplificationID), 1);
}

// Post-tessellation functions of a control point's Vertex and a per-patch offset.
struct PatchData {
    patch_control_point<Vertex> points;
    float2 offset [[attribute(1)]];
};

[[patch(triangle, 3)]] vertex Varying patch_triangle_vs(PatchData in [[stage_in]], float3 at [[position_in_patch]],
                                                        uint id [[patch_id]], uint instance [[instance_id]]) {
    float4 p = in.points[0].position * at.x + in.points[1].position * at.y + in.points[2].position * at.z;
    p.xy += in.offset + float2(id, instance) * .125f;
    return {p, in.points[0].uv * at.x + in.points[1].uv * at.y + in.points[2].uv * at.z};
}

[[patch(quad, 4)]] vertex Varying patch_quad_vs(PatchData in [[stage_in]], float2 at [[position_in_patch]]) {
    const float4 p = mix(mix(in.points[0].position, in.points[1].position, at.x),
                         mix(in.points[3].position, in.points[2].position, at.x), at.y);
    return {p + float4(in.offset, 0, 0), at};
}

// Stores into a buffer.
[[patch(quad, 4)]] vertex Varying patch_store_vs(PatchData in [[stage_in]], float2 at [[position_in_patch]],
                                                 device float2* out [[buffer(2)]], uint id [[patch_id]]) {
    out[id] = at;
    return {in.points[0].position, at};
}

// Attributes whose elements end in half a word, and a per-instance one of any step rate.
struct TailPoint {
    float3 position [[attribute(0)]];
};
struct TailPatch {
    patch_control_point<TailPoint> points;
    float weight [[attribute(1)]];
    float step [[attribute(2)]];
};

[[patch(triangle, 3)]] vertex Varying patch_tail_vs(TailPatch in [[stage_in]], float3 at [[position_in_patch]]) {
    const float3 p = in.points[0].position * at.x + in.points[1].position * at.y + in.points[2].position * at.z;
    return {float4(p, 1), float2(in.weight, in.step)};
}

// Simdgroup and quadgroup functions in the evaluation stage.
[[patch(triangle, 3)]] vertex Varying patch_simd_vs(PatchData in [[stage_in]], float3 at [[position_in_patch]],
                                                    uint id [[patch_id]]) {
    const float4 p = in.points[0].position * at.x + in.points[1].position * at.y + in.points[2].position * at.z;
    const uint most = simd_max(id) + simd_shuffle_xor(id, 0) + simd_prefix_exclusive_sum(id) + simd_broadcast_first(id);
    const float even = quad_sum(at.x) + quad_broadcast(at.y, 0) + quad_shuffle_xor(at.z, 0);
    return {p, float2(float(most) + float(simd_all(id < 100)), even)};
}

// size() in a function that is not inlined stays a call.
__attribute__((noinline)) uint point_count(patch_control_point<Vertex> points) { return points.size(); }

[[patch(triangle, 3)]] vertex Varying patch_count_vs(PatchData in [[stage_in]], float3 at [[position_in_patch]]) {
    float sum = 0;
    for (uint i = 0; i < point_count(in.points); ++i)
        sum += at[i] * float(i + 1);
    return {in.points[0].position, float2(float(point_count(in.points)), sum)};
}

[[patch(quad, 4)]] vertex Varying patch_amplified_vs(PatchData in [[stage_in]], float2 at [[position_in_patch]],
                                                     uint amplificationID [[amplification_id]]) {
    const float4 p = mix(mix(in.points[0].position, in.points[1].position, at.x),
                         mix(in.points[3].position, in.points[2].position, at.x), at.y);
    return {p + float4(in.offset + float(amplificationID) * .25f, 0, 0), at};
}

// A function that reads the amplification id and writes no slice of its own, and one that
// writes its slice as the id: both take the amplification's slice offset.
struct Layered {
    float4 position [[position]];
    float2 uv [[user(uv), center_perspective]];
    uint slice [[render_target_array_index]];
};

vertex Layered amp_slice_vs(Vertex in [[stage_in]], uint amplificationID [[amplification_id]]) {
    Layered out;
    out.position = in.position;
    out.uv = in.uv;
    out.slice = amplificationID;
    return out;
}

// ShaderOutputLayer is also available without vertex amplification. An arbitrary shader index must
// stay inside the attachment just as an index plus an amplification offset must.
vertex Layered layered_vs(Vertex in [[stage_in]]) {
    Layered out;
    out.position = in.position;
    out.uv = in.uv;
    out.slice = 7;
    return out;
}

// Maps' DaVinci::elevatedFill / elevatedStroke / Flyover shaders (Step 74, refused as
// `unsupported: ClipDistance; needs AnyOf([[Feature(ShaderClipDistance)])`): a clip distance
// beside the position. The first plane keeps every vertex; the second follows position.x.
struct Clipped {
    float4 position [[position]];
    float2 uv [[user(uv), center_perspective]];
    float clip [[clip_distance]] [2];
};

vertex Clipped clip_vs(Vertex in [[stage_in]]) {
    Clipped out;
    out.position = in.position;
    out.uv = in.uv;
    out.clip[0] = 1.0f;
    out.clip[1] = in.position.x;
    return out;
}

// Eight planes fill both VPC slots (CLIP_DIST0 and CLIP_DIST1): Metal's and the A830's limit.
struct FullyClipped {
    float4 position [[position]];
    float2 uv [[user(uv), center_perspective]];
    float clip [[clip_distance]] [8];
};

vertex FullyClipped clip8_vs(Vertex in [[stage_in]]) {
    FullyClipped out;
    out.position = in.position;
    out.uv = in.uv;
    for (int i = 0; i < 8; ++i)
        out.clip[i] = 1.0f;
    return out;
}

// Read-modify-write programmable blend: out = attachment * 0.5 + addend.
fragment float4 fbf_accum_fs(Varying in [[stage_in]], float4 prior [[color(0)]]) {
    return prior * 0.5f + float4(0.25f, 0.5f, 0.125f, 0.5f);
}

// Real CA-shaped sequence shaders for fbf-pixel-correctness:
// (1) non-FBF solid fill (window/wallpaper content),
// (2) FBF shape-mask (fc_dest_count=1 corner/circle mask, hardware blend OFF),
// (3) FBF generic SourceOver fallback (VfxXg/Xgfc, hardware blend OFF).
fragment float4 ca_solid_fs(Varying in [[stage_in]], constant float4& color [[buffer(4)]]) {
    return color;
}

fragment float4 ca_shape_mask_fbf_fs(Varying in [[stage_in]], float4 dst [[color(0)]],
                                     constant float4& outside [[buffer(4)]]) {
    float2 centered = in.uv * 2.0f - 1.0f;
    float inside = length(centered) <= 0.6f ? 1.0f : 0.0f;
    return mix(outside, dst, inside);
}

fragment float4 ca_generic_blend_fbf_fs(Varying in [[stage_in]], float4 dst [[color(0)]],
                                        constant float4& src [[buffer(4)]]) {
    float3 rgb = src.rgb * src.a + dst.rgb * (1.0f - src.a);
    float a = src.a + dst.a * (1.0f - src.a);
    return float4(rgb, a);
}

// Combined framebuffer fetch + bindless texture sample + float uniform UBO
// (same resource shape as QuartzCore fixed_frag_lph_cpf with FBF=YES).
fragment float4 fbf_textured_fs(Varying in [[stage_in]], float4 prior [[color(0)]],
                                texture2d<float> texture [[texture(0)]],
                                sampler filtering [[sampler(0)]],
                                constant float4 &tint [[buffer(4)]]) {
    return prior * 0.5f + texture.sample(filtering, in.uv) * tint;
}

struct FetchVertex {
    float4 position [[position]];
    float4 source [[flat]];
};

vertex FetchVertex framebuffer_fetch_vs(uint id [[vertex_id]]) {
    const float2 positions[] = {float2(-1, -1), float2(3, -1), float2(-1, 3)};
    const float4 source = id < 3 ? float4(.125, .25, .375, .5) : float4(.25, .125, .25, .5);
    return {float4(positions[id % 3], 0, 1), source};
}

fragment float4 framebuffer_fetch_fs(FetchVertex in [[stage_in]], float4 previous [[color(0)]]) {
    return previous * .5f + in.source;
}

fragment float4 framebuffer_fetch_group_fs(FetchVertex in [[stage_in]],
                                          float4 previous [[color(0), raster_order_group(0)]]) {
    return previous * .5f + in.source;
}

fragment float4 msaa_fs(Varying in [[stage_in]], uint sample [[sample_id]]) {
    return float4(float(sample) / 3, in.uv, 1);
}

fragment float4 msaa8_fs(Varying in [[stage_in]], uint sample [[sample_id]]) {
    return float4(float(sample) / 7, in.uv, 1);
}

fragment float4 a2c8_fs(Varying in [[stage_in]]) {
    return float4(in.uv, 0.5f, 0.5f);
}

// The sample count a shader reads from a multisample texture. NIR range
// analysis bounds texture_samples by the compiler's max_samples, and
// nir_opt_uub folds `n < 5` to true when that bound is 4.
fragment float4 msaa8_count_fs(Varying in [[stage_in]], texture2d_ms<float> t [[texture(0)]]) {
    return float4(t.get_num_samples() < 5u ? 1.0f : 0.0f, 0, 0, 1);
}

struct SampleMaskOut {
    float4 color [[color(0)]];
    uint mask [[sample_mask]];
};

fragment SampleMaskOut mask8_fs(Varying in [[stage_in]]) {
    SampleMaskOut out;
    out.color = float4(in.uv, 0.75f, 1);
    out.mask = 0x5;
    return out;
}

struct Mrt {
    float4 first [[color(0)]];
    float4 second [[color(1)]];
};

fragment Mrt mrt_fs(Varying in [[stage_in]]) {
    return {float4(.2f, .4f, .6f, 1), float4(in.uv, .1f, .5f)};
}

// Core Animation's backdrop pair: colour 0 copied into colour 1, then a draw that reads both.
struct Backdrop {
    float4 first [[color(0)]];
    float4 copy [[color(1)]];
};
struct BackdropCopy {
    float4 copy [[color(1)]];
};
fragment BackdropCopy backdrop_copy_fs(Varying in [[stage_in]], float4 first [[color(0)]]) { return {first}; }
fragment float4 backdrop_use_fs(Varying in [[stage_in]], Backdrop prior) {
    return mix(prior.first, prior.copy, in.uv.x);
}

vertex Varying bases_vs(Vertex in [[stage_in]], uint baseVertex [[base_vertex]],
                        uint baseInstance [[base_instance]]) {
    return {in.position + float4(float(baseVertex) * .01f, float(baseInstance) * .02f, 0, 0), in.uv};
}

fragment float4 texel_buffer_fs(Varying in [[stage_in]], texture_buffer<float> lookup [[texture(2)]]) {
    return lookup.read(uint(in.uv.x * 3.0f));
}

// Texture buffers a render stage stores through.
fragment float4 texel_buffer_write_fs(float4 position [[position]], texture_buffer<float, access::write> out [[texture(0)]]) {
    out.write(float4(1), uint(position.x));
    return float4(1);
}
fragment float4 texel_buffer_swap_fs(float4 position [[position]], texture_buffer<uint, access::read_write> out [[texture(0)]]) {
    out.write(out.read(uint(position.x)) + 1, uint(position.x));
    return float4(1);
}
struct TexelBufferTable { texture_buffer<float, access::write> out [[id(0)]]; };
fragment float4 texel_buffer_table_fs(float4 position [[position]], constant TexelBufferTable& table [[buffer(4)]]) {
    table.out.write(float4(1), uint(position.x));
    return float4(1);
}
vertex Varying texel_buffer_write_vs(uint id [[vertex_id]], texture_buffer<float, access::write> out [[texture(0)]]) {
    out.write(float4(1), id);
    return {float4(0, 0, 0, 1), float2(0)};
}

// Distinct immediate pools keep each stage below the individual limit while
// their untrimmed sum crosses the Gen8 graphics constant budget.
inline float immediate_chain(float x, float y) {
#define STEP(i) x = fma(x, float(i) + .12345f, y);
#define FOUR(i) STEP(i) STEP(i + 1) STEP(i + 2) STEP(i + 3)
#define BLOCK(i) FOUR(i) FOUR(i + 4) FOUR(i + 8) FOUR(i + 12)
#define LINE(i) BLOCK(i) BLOCK(i + 16) BLOCK(i + 32) BLOCK(i + 48)
#define PAGE(i) LINE(i) LINE(i + 64) LINE(i + 128) LINE(i + 192)
    PAGE(0) PAGE(256) PAGE(512) PAGE(768) BLOCK(1024) BLOCK(1040)
    return x;
}

vertex Varying budget_vs(Vertex in [[stage_in]]) {
    return {in.position, float2(immediate_chain(in.uv.x, in.uv.y), in.uv.y)};
}

fragment float4 budget_fs(Varying in [[stage_in]]) {
    return float4(immediate_chain(in.uv.x, in.uv.y), in.uv, 1);
}

// Quarter-texel steps include every center and all 2x2 bilinear neighborhoods.
vertex float4 xr_vs(uint id [[vertex_id]]) {
    return float4(id == 1 ? 3.0f : -1.0f, id == 2 ? 3.0f : -1.0f, 0, 1);
}

fragment float4 xr_fs(float4 position [[position]], texture2d<float> image [[texture(3)]],
                      sampler filtering [[sampler(1)]]) {
    float2 uv = ((position.xy - 0.5f) * 0.25f + 0.5f) / 32.0f;
    return image.sample(filtering, uv);
}

// Metal's whole texture argument table: 31 textures in the fragment stage, index 30 in the vertex stage.
vertex Varying wide_textures_vs(Vertex in [[stage_in]], texture2d<float> shift [[texture(30)]]) {
    return {in.position + shift.read(uint2(0)), in.uv};
}

fragment float4 wide_textures_fs(Varying in [[stage_in]], sampler filtering [[sampler(15)]],
    texture2d<float> t0 [[texture(0)]], texture2d<float> t1 [[texture(1)]], texture2d<float> t2 [[texture(2)]],
    texture2d<float> t3 [[texture(3)]], texture2d<float> t4 [[texture(4)]], texture2d<float> t5 [[texture(5)]],
    texture2d<float> t6 [[texture(6)]], texture2d<float> t7 [[texture(7)]], texture2d<float> t8 [[texture(8)]],
    texture2d<float> t9 [[texture(9)]], texture2d<float> t10 [[texture(10)]], texture2d<float> t11 [[texture(11)]],
    texture2d<float> t12 [[texture(12)]], texture2d<float> t13 [[texture(13)]], texture2d<float> t14 [[texture(14)]],
    texture2d<float> t15 [[texture(15)]], texture2d<float> t16 [[texture(16)]], texture2d<float> t17 [[texture(17)]],
    texture2d<float> t18 [[texture(18)]], texture2d<float> t19 [[texture(19)]], texture2d<float> t20 [[texture(20)]],
    texture2d<float> t21 [[texture(21)]], texture2d<float> t22 [[texture(22)]], texture2d<float> t23 [[texture(23)]],
    texture2d<float> t24 [[texture(24)]], texture2d<float> t25 [[texture(25)]], texture2d<float> t26 [[texture(26)]],
    texture2d<float> t27 [[texture(27)]], texture2d<float> t28 [[texture(28)]], texture2d<float> t29 [[texture(29)]],
    texture2d<float> t30 [[texture(30)]]) {
    return (t0.sample(filtering, in.uv) * 1 + t1.sample(filtering, in.uv) * 2 + t2.sample(filtering, in.uv) * 3 + t3.sample(filtering, in.uv) * 4 +
        t4.sample(filtering, in.uv) * 5 + t5.sample(filtering, in.uv) * 6 + t6.sample(filtering, in.uv) * 7 + t7.sample(filtering, in.uv) * 8 +
        t8.sample(filtering, in.uv) * 9 + t9.sample(filtering, in.uv) * 10 + t10.sample(filtering, in.uv) * 11 + t11.sample(filtering, in.uv) * 12 +
        t12.sample(filtering, in.uv) * 13 + t13.sample(filtering, in.uv) * 14 + t14.sample(filtering, in.uv) * 15 + t15.sample(filtering, in.uv) * 16 +
        t16.sample(filtering, in.uv) * 17 + t17.sample(filtering, in.uv) * 18 + t18.sample(filtering, in.uv) * 19 + t19.sample(filtering, in.uv) * 20 +
        t20.sample(filtering, in.uv) * 21 + t21.sample(filtering, in.uv) * 22 + t22.sample(filtering, in.uv) * 23 + t23.sample(filtering, in.uv) * 24 +
        t24.sample(filtering, in.uv) * 25 + t25.sample(filtering, in.uv) * 26 + t26.sample(filtering, in.uv) * 27 + t27.sample(filtering, in.uv) * 28 +
        t28.sample(filtering, in.uv) * 29 + t29.sample(filtering, in.uv) * 30 + t30.sample(filtering, in.uv) * 31) / 496;
}

// The same table in a post-tessellation function.
[[patch(quad, 4)]] vertex Varying patch_wide_vs(PatchData in [[stage_in]], float2 at [[position_in_patch]],
    sampler filtering [[sampler(15)]], texture2d<float> t0 [[texture(0)]], texture2d<float> t1 [[texture(1)]], texture2d<float> t2 [[texture(2)]],
    texture2d<float> t3 [[texture(3)]], texture2d<float> t4 [[texture(4)]], texture2d<float> t5 [[texture(5)]],
    texture2d<float> t6 [[texture(6)]], texture2d<float> t7 [[texture(7)]], texture2d<float> t8 [[texture(8)]],
    texture2d<float> t9 [[texture(9)]], texture2d<float> t10 [[texture(10)]], texture2d<float> t11 [[texture(11)]],
    texture2d<float> t12 [[texture(12)]], texture2d<float> t13 [[texture(13)]], texture2d<float> t14 [[texture(14)]],
    texture2d<float> t15 [[texture(15)]], texture2d<float> t16 [[texture(16)]], texture2d<float> t17 [[texture(17)]],
    texture2d<float> t18 [[texture(18)]], texture2d<float> t19 [[texture(19)]], texture2d<float> t20 [[texture(20)]],
    texture2d<float> t21 [[texture(21)]], texture2d<float> t22 [[texture(22)]], texture2d<float> t23 [[texture(23)]],
    texture2d<float> t24 [[texture(24)]], texture2d<float> t25 [[texture(25)]], texture2d<float> t26 [[texture(26)]],
    texture2d<float> t27 [[texture(27)]], texture2d<float> t28 [[texture(28)]], texture2d<float> t29 [[texture(29)]],
    texture2d<float> t30 [[texture(30)]]) {
    const float sum = t0.sample(filtering, at, level(0)).x * 1 + t1.sample(filtering, at, level(0)).x * 2 + t2.sample(filtering, at, level(0)).x * 3 + t3.sample(filtering, at, level(0)).x * 4 +
        t4.sample(filtering, at, level(0)).x * 5 + t5.sample(filtering, at, level(0)).x * 6 + t6.sample(filtering, at, level(0)).x * 7 + t7.sample(filtering, at, level(0)).x * 8 +
        t8.sample(filtering, at, level(0)).x * 9 + t9.sample(filtering, at, level(0)).x * 10 + t10.sample(filtering, at, level(0)).x * 11 + t11.sample(filtering, at, level(0)).x * 12 +
        t12.sample(filtering, at, level(0)).x * 13 + t13.sample(filtering, at, level(0)).x * 14 + t14.sample(filtering, at, level(0)).x * 15 + t15.sample(filtering, at, level(0)).x * 16 +
        t16.sample(filtering, at, level(0)).x * 17 + t17.sample(filtering, at, level(0)).x * 18 + t18.sample(filtering, at, level(0)).x * 19 + t19.sample(filtering, at, level(0)).x * 20 +
        t20.sample(filtering, at, level(0)).x * 21 + t21.sample(filtering, at, level(0)).x * 22 + t22.sample(filtering, at, level(0)).x * 23 + t23.sample(filtering, at, level(0)).x * 24 +
        t24.sample(filtering, at, level(0)).x * 25 + t25.sample(filtering, at, level(0)).x * 26 + t26.sample(filtering, at, level(0)).x * 27 + t27.sample(filtering, at, level(0)).x * 28 +
        t28.sample(filtering, at, level(0)).x * 29 + t29.sample(filtering, at, level(0)).x * 30 + t30.sample(filtering, at, level(0)).x * 31;
    return {in.points[0].position, float2(sum, at.x)};
}

vertex Varying xr_displace_vs(Vertex in [[stage_in]], texture2d<float> src [[texture(3)]],
                              sampler filtering [[sampler(1)]]) {
    float4 color = src.sample(filtering, in.uv, level(0.0f));
    return {in.position + float4(0, 0, color.r * 0.01f, 0), color.ga};
}

fragment float4 xr_pair_fs(Varying in [[stage_in]], texture2d<float> a [[texture(3)]],
                           texture2d<float> b [[texture(15)]], sampler filtering [[sampler(1)]]) {
    return a.sample(filtering, in.uv) + b.sample(filtering, in.uv) * 0.25f;
}

kernel void xr_compute(texture2d<float> src [[texture(0)]], device float4* out [[buffer(0)]]) {
    constexpr sampler linear(filter::linear, address::clamp_to_edge);
    out[0] = src.sample(linear, float2(0.5f), level(0.0f));
}

using Tone = float(float);
[[visible]] float toneDouble(float value) { return value * 2.0f; }
[[visible]] float toneSquare(float value) { return value * value; }
fragment float4 table_fs(Varying in [[stage_in]], visible_function_table<Tone> table [[buffer(4)]]) {
    return float4(table[0](in.uv.x), in.uv.y, 0.0f, 1.0f);
}

struct SampleArgs {
    texture2d<float> image [[id(0)]];
    sampler filterState [[id(1)]];
    float gain [[id(2)]];
};
fragment float4 indirect_fs(Varying in [[stage_in]], constant SampleArgs& args [[buffer(4)]]) {
    return args.image.sample(args.filterState, in.uv) * args.gain;
}

// A post-tessellation function that looks its texture and sampler up (patch_handle_tables).
[[patch(quad, 4)]] vertex Varying patch_handles_vs(PatchData in [[stage_in]], float2 at [[position_in_patch]],
                                                   constant SampleArgs& args [[buffer(4)]],
                                                   uint amplificationID [[amplification_id]]) {
    const float4 p = mix(mix(in.points[0].position, in.points[1].position, at.x),
                         mix(in.points[3].position, in.points[2].position, at.x), at.y);
    return {p + float4(in.offset + float(amplificationID) * .25f, 0, 0),
            args.image.sample(args.filterState, at, level(0)).xy * args.gain};
}

// The handle of each pixel of a quad is another one (varying_handles).
struct HandleGrid { array<texture2d<float>, 4> images [[id(0)]]; };
fragment float4 varying_handle_fs(Varying in [[stage_in]], constant HandleGrid& grid [[buffer(4)]]) {
    const uint2 at = uint2(in.position.xy);
    return grid.images[(at.x & 1) | (at.y & 1) << 1].read(at & 3);
}

// Two argument-buffer images through one runtime sampler slot: a texture-less sampler binding whose
// cubic filter is decided per sampled pair (argument_cubic_pairs).
struct ImagePair {
    texture2d<float> color [[id(0)]];
    texture2d<float> values [[id(1)]];
};
fragment float4 indirect_pair_fs(Varying in [[stage_in]], constant ImagePair& images [[buffer(4)]],
                                 sampler filterState [[sampler(0)]]) {
    return images.color.sample(filterState, in.uv) + images.values.sample(filterState, in.uv);
}

// Conformance D04: argument-buffer textures of every sampled class (Dawn's argument-buffer pipelines,
// QueueWriteTextureTests, StencilCopyTests, Texture3DTests, TextureView1DTest).
struct ShapedSampleArgs {
    texture2d_array<float> layers [[id(0)]];
    texture3d<float> volume [[id(1)]];
    texture1d<float> line [[id(2)]];
    texturecube<float> cube [[id(3)]];
    texturecube_array<float> cubes [[id(4)]];
    texture2d_ms<float> samples [[id(5)]];
    sampler filterState [[id(6)]];
};
fragment float4 shaped_indirect_fs(Varying in [[stage_in]], constant ShapedSampleArgs& args [[buffer(4)]]) {
    const float3 direction = float3(in.uv * 2.0f - 1.0f, 1.0f);
    return args.layers.sample(args.filterState, in.uv, 2) +
           args.volume.sample(args.filterState, float3(in.uv, 0.5f)) +
           args.line.sample(args.filterState, in.uv.x) +
           args.cube.sample(args.filterState, direction) +
           args.cubes.sample(args.filterState, direction, 1) +
           args.samples.read(uint2(in.uv * 8.0f), 3);
}

struct PointerArgs { device const float4* colors [[id(0)]]; };
fragment float4 pointer_fs(Varying in [[stage_in]], constant PointerArgs& args [[buffer(4)]]) {
    return args.colors[uint(in.uv.x > 0.5f)];
}

// Weather-shaped multi-pointer particle fragment shader: 4 resident buffer pointers and 11 reads per pixel,
// read-only so Early-Z / LRZ and stage-upload reuse must stay active under CompactResidentTable.
struct WeatherParticleArgs {
    device const float4* tint [[id(0)]];
    device const float4* motion [[id(1)]];
    device const float2* uv_scale [[id(2)]];
    device const float* opacity [[id(3)]];
};
fragment float4 weather_particle_fs(Varying in [[stage_in]], constant WeatherParticleArgs& args [[buffer(4)]]) {
    const uint idx = uint(in.uv.x > 0.5f);
    const float4 c0 = args.tint[idx];
    const float4 c1 = args.tint[idx + 2u];
    const float4 m0 = args.motion[idx];
    const float4 m1 = args.motion[idx + 2u];
    const float2 s0 = args.uv_scale[idx];
    const float2 s1 = args.uv_scale[idx + 1u];
    const float2 s2 = args.uv_scale[0];
    const float a0 = args.opacity[idx];
    const float a1 = args.opacity[idx + 1u];
    const float a2 = args.opacity[2u];
    const float a3 = args.opacity[3u];
    const float3 rgb = mix(c0.rgb, c1.rgb, saturate(in.uv.x * s0.x + s1.y)) + (m0.rgb - m1.rgb) * s2.x;
    return float4(rgb, saturate((a0 + a1) * 0.5f + (a2 - a3) * 0.25f));
}

// A store through an argument-buffer pointer: the root table makes this
// stage a writer of every buffer it reaches; pointer_fs above only reads.
struct StorePointerArgs { device float4* colors [[id(0)]]; };
fragment float4 pointer_store_fs(Varying in [[stage_in]], constant StorePointerArgs& args [[buffer(4)]]) {
    args.colors[3] = float4(in.uv, .5f, 1);
    return args.colors[uint(in.uv.x > 0.5f)];
}

// A real fragment store: the translator marks buffer 4 written, which is the
// signal the render lowering uses to arm a pending write.
fragment float4 store_fs(Varying in [[stage_in]], device float *target [[buffer(4)]]) {
    target[0] = in.uv.x;
    return float4(in.uv, .25f, 1);
}

// W-136 (Mesa fragment audit D10, D11): the depth plane of side effects and early tests.
// store_fs above writes memory without early tests, so its depth and stencil tests run
// after it (Turnip force_late_z); [[early_fragment_tests]] runs them first even with a
// discard, a depth write or a stencil-only attachment (tu_cmd_buffer.cc:8345-8347).
[[early_fragment_tests]]
fragment float4 early_store_fs(Varying in [[stage_in]], device float *target [[buffer(4)]]) {
    target[0] = in.uv.x;
    return float4(in.uv, .25f, 1);
}

[[early_fragment_tests]]
fragment float4 early_discard_fs(Varying in [[stage_in]]) {
    if (in.uv.x > .5f)
        discard_fragment();
    return float4(in.uv, .25f, 1);
}

fragment float4 late_discard_fs(Varying in [[stage_in]]) {
    if (in.uv.x > .5f)
        discard_fragment();
    return float4(in.uv, .25f, 1);
}

// W-136: graphics-stage buffer atomics (Turnip's vertexPipelineStoresAndAtomics and
// fragmentStoresAndAtomics). An atomic is a memory write: without early tests the
// fragment takes the late plane like store_fs.
fragment float4 atomic_fs(Varying in [[stage_in]], device atomic_uint *count [[buffer(4)]]) {
    const uint seen = atomic_fetch_add_explicit(count, 1u, memory_order_relaxed);
    uint expected = seen;
    atomic_compare_exchange_weak_explicit(count + 1, &expected, seen + 1u, memory_order_relaxed,
                                          memory_order_relaxed);
    return float4(in.uv, float((seen ^ expected) & 1u), 1);
}

[[early_fragment_tests]]
fragment float4 early_atomic_fs(Varying in [[stage_in]], device atomic_uint *count [[buffer(4)]]) {
    atomic_fetch_max_explicit(count, uint(in.uv.x * 255), memory_order_relaxed);
    return float4(in.uv, .25f, 1);
}

vertex Varying atomic_vs(Vertex in [[stage_in]], constant float4 &offset [[buffer(1)]],
                         device atomic_uint *count [[buffer(2)]]) {
    atomic_fetch_or_explicit(count, 1u, memory_order_relaxed);
    return {in.position + offset, in.uv};
}

fragment int4 sint_fs(Varying in [[stage_in]]) {
    return int4(int2(in.uv * 15), -1, 1);
}

fragment uint4 uint_fs(Varying in [[stage_in]]) {
    return uint4(uint2(in.uv * 15), 2u, 1u);
}

fragment float4 volume_fs(Varying in [[stage_in]], texture3d<float> volume [[texture(0)]],
                          texturecube<float> sky [[texture(1)]], texturecube_array<float> array [[texture(2)]],
                          texture1d_array<float> curve [[texture(3)]], texture_buffer<float> lut [[texture(4)]],
                          sampler s [[sampler(0)]], constant float4& gain [[buffer(4)]]) {
    float3 dir = float3(in.uv, 1);
    return volume.sample(s, float3(in.uv, .5), level(1.0)) + sky.sample(s, dir) +
           array.sample(s, dir, 1) + curve.sample(s, in.uv.x, 1) + lut.read(3u) * gain;
}

// c_abi's `views` (W-136): a cube sampled through a cube view of a 2D array's layers.
fragment float4 cube_fs(Varying in [[stage_in]], texturecube<float> sky [[texture(0)]], sampler s [[sampler(0)]]) {
    return sky.sample(s, float3(in.uv, 1));
}

kernel void view_sample_mip(texture2d<float> src [[texture(0)]], sampler filtering [[sampler(0)]],
                            device float4* out [[buffer(0)]]) {
    out[0] = src.sample(filtering, float2(0.5f), level(0.0f));
    out[1] = src.sample(filtering, float2(0.5f), level(1.0f));
}

kernel void view_array(texture2d_array<float> src [[texture(0)]],
                       texture2d_array<float, access::read_write> dst [[texture(1)]]) {
    constexpr sampler nearest(filter::nearest, address::clamp_to_edge);
    const float4 value = src.sample(nearest, float2(0.01f), 1, level(0.0f));
    dst.write(value + dst.read(uint2(0), 1), uint2(0), 1);
}

kernel void ubwc_test_write(texture2d<uint, access::write> dst [[texture(0)]],
                            uint2 xy [[thread_position_in_grid]]) {
    dst.write(uint4(9, 23, 47, 111), xy);
}

struct DivergentEqParams {
    float4 tint;
    float2 offset;
    float gate;
    float pad;
};

// Reproduces QuartzCore glass_background_cr_lph's control-flow shape: derivatives +
// texture sample inside nested divergent control flow followed by a post-reconvergence
// global buffer load (ldg.u32 ..., 4).
fragment float4 divergent_eq_fs(Varying in [[stage_in]],
                                texture2d<float> texture [[texture(0)]],
                                sampler filtering [[sampler(0)]],
                                constant DivergentEqParams& params [[buffer(4)]]) {
    float d = texture.sample(filtering, in.uv).r;
    float fw = max(abs(dfdx(d)) + abs(dfdy(d)), 1e-4f);
    float cov = clamp(-d / fw + 0.5f, 0.0f, 1.0f);
    float4 extra = float4(0.0f);
    if (params.gate > 0.0f) {
        if (cov > 0.0f) {
            extra = texture.sample(filtering, in.uv + params.offset);
        }
    }
    return extra + params.tint * cov;
}

// Weather's particle_quad_vert / particle_quad_frag (VFX; Step 77 on pad1 refused the draw with
// `one draw exceeds the PianoA830 render IB or manifest capacity`). The same class: no vertex
// descriptor, the quad comes from vertex_id, and every other input is a buffer the function
// indexes itself (Apple's reflection of VFX 233.40.3: 18 vertex and 16 fragment buffer
// arguments, none a texture). Thirty-one buffer slots per stage is Metal's limit and the
// Direct engine's slot count, so a test can take a draw past any manifest size.
struct Particle {
    float2 center;    // clip space
    float2 halfSize;  // clip space
};

struct ParticleQuad {
    float4 position [[position]];
    float4 tint [[flat]];
    uint particle [[flat]];
};

vertex ParticleQuad particle_quad_vs(uint id [[vertex_id]], uint instance [[instance_id]],
                                     device const Particle *particles [[buffer(0)]],
                                     device const float4 *w1 [[buffer(1)]],
                                     device const float4 *w2 [[buffer(2)]],
                                     device const float4 *w3 [[buffer(3)]],
                                     device const float4 *w4 [[buffer(4)]],
                                     device const float4 *w5 [[buffer(5)]],
                                     device const float4 *w6 [[buffer(6)]],
                                     device const float4 *w7 [[buffer(7)]],
                                     device const float4 *w8 [[buffer(8)]],
                                     device const float4 *w9 [[buffer(9)]],
                                     device const float4 *w10 [[buffer(10)]],
                                     device const float4 *w11 [[buffer(11)]],
                                     device const float4 *w12 [[buffer(12)]],
                                     device const float4 *w13 [[buffer(13)]],
                                     device const float4 *w14 [[buffer(14)]],
                                     device const float4 *w15 [[buffer(15)]],
                                     device const float4 *w16 [[buffer(16)]],
                                     device const float4 *w17 [[buffer(17)]],
                                     device const float4 *w18 [[buffer(18)]],
                                     device const float4 *w19 [[buffer(19)]],
                                     device const float4 *w20 [[buffer(20)]],
                                     device const float4 *w21 [[buffer(21)]],
                                     device const float4 *w22 [[buffer(22)]],
                                     device const float4 *w23 [[buffer(23)]],
                                     device const float4 *w24 [[buffer(24)]],
                                     device const float4 *w25 [[buffer(25)]],
                                     device const float4 *w26 [[buffer(26)]],
                                     device const float4 *w27 [[buffer(27)]],
                                     device const float4 *w28 [[buffer(28)]],
                                     device const float4 *w29 [[buffer(29)]],
                                     device const float4 *w30 [[buffer(30)]]) {
    ParticleQuad out;
    // Triangle strip corners: (-1,-1), (1,-1), (-1,1), (1,1), in units of the half size.
    const float2 corner = float2(float((id << 1) & 2u), float(id & 2u)) - 1.0f;
    const Particle particle = particles[instance];
    out.position = float4(particle.center + corner * particle.halfSize, 0.0f, 1.0f);
    const uint index = instance & 7u;
    float4 sum = 0.0f;
    sum += w1[index]; sum += w2[index]; sum += w3[index]; sum += w4[index]; sum += w5[index]; sum += w6[index];
    sum += w7[index]; sum += w8[index]; sum += w9[index]; sum += w10[index]; sum += w11[index]; sum += w12[index];
    sum += w13[index]; sum += w14[index]; sum += w15[index]; sum += w16[index]; sum += w17[index]; sum += w18[index];
    sum += w19[index]; sum += w20[index]; sum += w21[index]; sum += w22[index]; sum += w23[index]; sum += w24[index];
    sum += w25[index]; sum += w26[index]; sum += w27[index]; sum += w28[index]; sum += w29[index]; sum += w30[index];
    out.tint = sum / 30.0f;
    out.particle = instance;
    return out;
}

fragment float4 particle_quad_fs(ParticleQuad in [[stage_in]],
                                 device const float4 *f0 [[buffer(0)]],
                                 device const float4 *f1 [[buffer(1)]],
                                 device const float4 *f2 [[buffer(2)]],
                                 device const float4 *f3 [[buffer(3)]],
                                 device const float4 *f4 [[buffer(4)]],
                                 device const float4 *f5 [[buffer(5)]],
                                 device const float4 *f6 [[buffer(6)]],
                                 device const float4 *f7 [[buffer(7)]],
                                 device const float4 *f8 [[buffer(8)]],
                                 device const float4 *f9 [[buffer(9)]],
                                 device const float4 *f10 [[buffer(10)]],
                                 device const float4 *f11 [[buffer(11)]],
                                 device const float4 *f12 [[buffer(12)]],
                                 device const float4 *f13 [[buffer(13)]],
                                 device const float4 *f14 [[buffer(14)]],
                                 device const float4 *f15 [[buffer(15)]],
                                 device const float4 *f16 [[buffer(16)]],
                                 device const float4 *f17 [[buffer(17)]],
                                 device const float4 *f18 [[buffer(18)]],
                                 device const float4 *f19 [[buffer(19)]],
                                 device const float4 *f20 [[buffer(20)]],
                                 device const float4 *f21 [[buffer(21)]],
                                 device const float4 *f22 [[buffer(22)]],
                                 device const float4 *f23 [[buffer(23)]],
                                 device const float4 *f24 [[buffer(24)]],
                                 device const float4 *f25 [[buffer(25)]],
                                 device const float4 *f26 [[buffer(26)]],
                                 device const float4 *f27 [[buffer(27)]],
                                 device const float4 *f28 [[buffer(28)]],
                                 device const float4 *f29 [[buffer(29)]],
                                 device const float4 *f30 [[buffer(30)]]) {
    const uint index = (in.particle * 3u) & 7u;
    float4 sum = 0.0f;
    sum += f0[index]; sum += f1[index]; sum += f2[index]; sum += f3[index]; sum += f4[index]; sum += f5[index];
    sum += f6[index]; sum += f7[index]; sum += f8[index]; sum += f9[index]; sum += f10[index]; sum += f11[index];
    sum += f12[index]; sum += f13[index]; sum += f14[index]; sum += f15[index]; sum += f16[index]; sum += f17[index];
    sum += f18[index]; sum += f19[index]; sum += f20[index]; sum += f21[index]; sum += f22[index]; sum += f23[index];
    sum += f24[index]; sum += f25[index]; sum += f26[index]; sum += f27[index]; sum += f28[index]; sum += f29[index];
    sum += f30[index];
    return in.tint * 0.5f + sum * (0.5f / 31.0f);
}

// Dual-source blending: eight-pixel cells whose two colours come from a buffer.
struct DualCell { float4 first, second; };
struct DualCorner {
    float4 position [[position]];
    float4 first [[flat]];
    float4 second [[flat]];
};

vertex DualCorner dual_source_vs(uint vertex_id [[vertex_id]], uint cell [[instance_id]],
                                 device const DualCell* cells [[buffer(0)]])
{
    const float2 corner(vertex_id & 1, vertex_id >> 1);
    const float2 origin(cell & 3, cell >> 2);
    const float2 xy = (origin + corner) * 0.5f - 1.0f;
    return {float4(xy.x, -xy.y, 0.5f, 1.0f), cells[cell].first, cells[cell].second};
}

struct DualColors {
    float4 first [[color(0), index(0)]];
    float4 second [[color(0), index(1)]];
};
fragment DualColors dual_source_fs(DualCorner in [[stage_in]]) { return {in.first, in.second}; }

struct DualHalfColors {
    half4 first [[color(0), index(0)]];
    half4 second [[color(0), index(1)]];
};
fragment DualHalfColors dual_source_half_fs(DualCorner in [[stage_in]]) { return {half4(in.first), half4(in.second)}; }

// The second output is a constant: ir3 exports it through SP_PS_OUTPUT_CONST.
fragment DualColors dual_source_constant_fs(DualCorner in [[stage_in]]) { return {in.first, float4(0.25f, 0.5f, 0.75f, 1.0f)}; }

// Declared, never assigned: Metal makes the pipeline and leaves the picture undefined.
fragment DualColors dual_source_undefined_fs(DualCorner in [[stage_in]])
{
    DualColors out;
    out.first = in.first;
    return out;
}

// The second output also has a texture whose format class picks the draw's own compiled variant.
fragment DualColors dual_source_texture_fs(DualCorner in [[stage_in]], texture2d<float> image [[texture(3)]])
{
    return {in.first * image.read(uint2(0)), in.second};
}

fragment float4 dual_source_first_fs(DualCorner in [[stage_in]]) { return in.first; }

struct DualAndColor1 {
    float4 first [[color(0), index(0)]];
    float4 second [[color(0), index(1)]];
    float4 other [[color(1)]];
};
fragment DualAndColor1 dual_source_mrt_fs(DualCorner in [[stage_in]]) { return {in.first, in.second, in.first.wzyx}; }
struct TwoColors {
    float4 first [[color(0)]];
    float4 other [[color(1)]];
};
fragment TwoColors dual_source_two_colors_fs(DualCorner in [[stage_in]]) { return {in.first, in.first.wzyx}; }

// Conformance D14 (G109 SubgroupsShaderTestsFragment.FragmentSubgroupWithoutPerFragmentInputs,
// G087 MaxInterStageShaderVariablesLimitTests.SubgroupInvocationId): fragment functions with
// simdgroup built-ins, as Tint writes subgroupAny(subgroupElect()) and subgroup_invocation_id.
fragment float4 subgroup_elect_fs() {
    return simd_any(simd_is_first()) ? float4(0, 1, 0, 1) : float4(1, 0, 0, 1);
}
fragment float4 subgroup_lane_fs(Varying in [[stage_in]], uint lane [[thread_index_in_simdgroup]]) {
    return float4(in.uv, float(lane) / 32.0f, 1);
}

// Conformance D14 (G065 ReadWriteStorageTextureTests.ReadWriteStorageTextureInFragmentShader; G071 G088 G105 G113
// write-only storage textures in a fragment function): Dawn's read_write case doubles each texel's x where it shades,
// its write-only cases store a constant. Both draw green.
fragment float4 storage_double_fs(float4 position [[position]],
                                  texture2d<uint, access::read_write> image [[texture(0)]]) {
    const uint2 at = uint2(position.xy);
    image.write(uint4(image.read(at).x * 2, 0, 0, 0), at);
    return float4(0, 1, 0, 1);
}
fragment float4 storage_write_fs(float4 position [[position]], texture2d<float, access::write> image [[texture(0)]]) {
    image.write(float4(0, 0, 1, 1), uint2(position.xy));
    return float4(0, 1, 0, 1);
}
// The same at the last texture index.
fragment float4 storage_last_fs(float4 position [[position]], texture2d<float, access::write> image [[texture(30)]]) {
    image.write(float4(0, 0, 1, 1), uint2(position.xy));
    return float4(0, 1, 0, 1);
}
// 32-bit storage-image atomics in vertex and fragment stages (Blender EEVEE-Next / Overlay-Next / ReadWriteTextureTier2).
fragment float4 storage_atomic_fs(float4 position [[position]],
                                  texture2d<uint, access::read_write> image [[texture(0)]]) {
    const uint2 at = uint2(position.xy);
    const uint prev = image.atomic_fetch_add(at, 1u).x;
    const uint swapped = image.atomic_exchange(at, prev + 2u).x;
    return float4(float(swapped & 1u), 1, 0, 1);
}
[[early_fragment_tests]]
fragment float4 storage_atomic_sint_early_fs(float4 position [[position]],
                                             texture2d<int, access::read_write> image [[texture(2)]]) {
    const int prev = image.atomic_fetch_max(uint2(position.xy), -3).x;
    return float4(0, float(prev <= 0), 0, 1);
}
vertex Varying storage_atomic_vs(uint vid [[vertex_id]],
                                 texture2d<uint, access::read_write> image [[texture(1)]]) {
    const uint prev = image.atomic_fetch_or(uint2(vid & 3u, (vid >> 1u) & 3u), 1u << (vid & 7u)).x;
    const float2 xy = float2((vid & 1u) ? 3.0f : -1.0f, (vid & 2u) ? 3.0f : -1.0f);
    return {float4(xy, float(prev & 1u) * 0.0f, 1.0f), float2(0.5f, 0.5f)};
}
// A read_write texture reached through an argument buffer: the graphics heap holds sampled
// descriptors only, so the device profile answers no argument-buffer storage texture.
struct StorageArguments {
    texture2d<float, access::read_write> image [[id(0)]];
};
fragment float4 storage_argument_fs(float4 position [[position]], constant StorageArguments& args [[buffer(0)]]) {
    const uint2 at = uint2(position.xy);
    args.image.write(args.image.read(at) * 2, at);
    return float4(0, 1, 0, 1);
}

// min_lod_clamp() in the graphics stages.
fragment float4 min_lod_fs(Varying in [[stage_in]], texture2d<float> t [[texture(3)]], sampler s [[sampler(1)]]) {
    return t.sample(s, in.uv, min_lod_clamp(in.uv.x * 4));
}
fragment float4 min_lod_bias_fs(Varying in [[stage_in]], texture2d<float> t [[texture(3)]], sampler s [[sampler(1)]]) {
    return t.sample(s, in.uv, bias(1), min_lod_clamp(2.5f));
}
fragment float4 min_lod_plain_fs(float4 p [[position]], texture2d<float> t [[texture(3)]], sampler s [[sampler(1)]]) {
    return t.sample(s, p.xy);
}
vertex float4 min_lod_vs(uint i [[vertex_id]], texture2d<float> t [[texture(3)]], sampler s [[sampler(1)]]) {
    return t.sample(s, float2(i), gradient2d(float2(0), float2(0)), min_lod_clamp(3));
}

// A record of tile memory of the functions' own, in the shape of Maps' (five floats in one raster order group).
struct TileRecord {
    float depth [[raster_order_group(0)]];
    float a [[raster_order_group(0)]];
    float b [[raster_order_group(0)]];
    float c [[raster_order_group(0)]];
    float weight [[raster_order_group(0)]];
};
struct TileRecordOut {
    TileRecord record [[imageblock_data]];
};
vertex float4 imageblock_vs(uint i [[vertex_id]]) {
    return float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1);
}
fragment TileRecordOut imageblock_write_fs(float4 p [[position]]) {
    return {{p.x, p.y, 2, 3, 1}};
}
fragment TileRecordOut imageblock_add_fs(TileRecord r [[imageblock_data]]) {
    return {{r.depth, r.a + 1, r.b + 2, r.c + 3, r.weight + 1}};
}
fragment float4 imageblock_show_fs(TileRecord r [[imageblock_data]]) {
    return float4(r.a, r.b, r.c, r.depth) / r.weight;
}
fragment float4 imageblock_plain_fs() {
    return float4(0, 1, 0, 1);
}
