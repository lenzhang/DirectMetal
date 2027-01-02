/* SPDX-License-Identifier: MIT */
#include <metal_stdlib>
using namespace metal;

struct QuadIn {
    float2 xy [[attribute(0)]];
    float2 uv [[attribute(15)]];
};
struct Quad {
    float4 position [[position]];
    float2 uv [[user(uv), center_perspective]];
    float alpha [[user(alpha), centroid_perspective]];
};
vertex Quad quad_vs(QuadIn in [[stage_in]]) {
    return {float4(in.xy, 0.5, 1), in.uv, in.uv.x};
}
fragment float4 quad_fs(Quad in [[stage_in]], texture2d<float> y [[texture(0)]],
                        texture2d<float> cbcr [[texture(15)]], sampler plane [[sampler(15)]],
                        constant float4x4 &matrix [[buffer(30)]]) {
    float4 yc = float4(y.sample(plane, in.uv).r, cbcr.sample(plane, in.uv).rg, 1);
    float4 color = matrix * yc;
    return float4(color.rgb * in.alpha, in.alpha);
}

struct MeshIn {
    float3 position [[attribute(0)]];
    half4 color [[attribute(5)]];
};
struct Mesh {
    float4 position [[position]];
    half4 color [[user(color), center_perspective]];
    uint instance [[user(instance), flat]];
    float pointSize [[point_size]];
};
vertex Mesh mesh_vs(MeshIn in [[stage_in]], uint vertexIndex [[vertex_id]],
                    uint instance [[instance_id]], const device float4 *offsets [[buffer(0)]]) {
    return {float4(in.position, 1) + offsets[instance] + float(vertexIndex & 1) * .01f,
            in.color, instance, 1 + float(vertexIndex & 3)};
}
fragment half4 mesh_fs(Mesh in [[stage_in]], bool front [[front_facing]]) {
    half sign = front ? 1 : -1;
    return in.color * (sign * half(1 + (in.instance & 3)));
}

struct GBuffer {
    float4 albedo [[color(0)]];
    float4 normal [[color(1)]];
    float4 motion [[color(3)]];
    float4 material [[color(7)]];
    float depth [[depth(any)]];
};
fragment GBuffer gbuffer_fs(Quad in [[stage_in]]) {
    return {float4(in.uv, .1, 1), float4(in.uv.yx, .9, 1),
            float4(in.uv - .25, in.alpha, 1), float4(in.alpha, .2, .3, 1),
            in.position.z * .75f};
}
fragment float4 cutout_fs(Quad in [[stage_in]], texture2d<float> source [[texture(8)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float4 pixel = source.sample(s, in.uv);
    if (pixel.a < in.alpha)
        discard_fragment();
    return pixel;
}

vertex Quad transform_vs(QuadIn in [[stage_in]], constant float4x4 &matrix [[buffer(4)]],
                         uint baseVertex [[base_vertex]], uint baseInstance [[base_instance]]) {
    float4 position = matrix * float4(in.xy, 0.5, 1);
    position.xy += float2(baseVertex, baseInstance) * 0.001;
    return {position, in.uv, in.uv.x};
}
fragment float4 transform_fs(Quad in [[stage_in]], constant float4 &color [[buffer(4)]]) {
    return color * float4(in.uv, in.alpha, in.position.w);
}

fragment float4 msaa_fs(Quad in [[stage_in]], uint sample [[sample_id]]) {
    return float4(in.uv, float(sample) / 4, in.alpha);
}

fragment float4 coverage_fs(Quad in [[stage_in]], uint coverage [[sample_mask]]) {
    return float4(in.uv, fast::divide(float(coverage), 15), in.alpha);
}

fragment float4 primid_fs(Quad in [[stage_in]], uint pid [[primitive_id]]) {
    return float4(in.uv, float(pid) * 0.25f, in.alpha);
}

vertex Quad sampled_vs(QuadIn in [[stage_in]], texture2d<float> displacement [[texture(2)]],
                       sampler samples [[sampler(1)]]) {
    float z = displacement.sample(samples, in.uv, level(0)).r;
    return {float4(in.xy, z, 1), in.uv, in.uv.x};
}

// Deliberate side effect to check that the pipeline disables binning.
// expected-warning@+2 0-1 {{writable resources in non-void vertex function}}
// expected-note@+2 0-1 {{writable buffer defined here}}
vertex Quad writes_vs(QuadIn in [[stage_in]], uint id [[vertex_id]],
                      device float *feedback [[buffer(6)]]) {
    feedback[id] = in.uv.x;
    return {float4(in.xy, .5, 1), in.uv, in.uv.x};
}

// Reordering (DirectGraphicsCompiler.c) moves arithmetic as well as loads. In the first shader it
// adds instructions, in the second registers (16 waves become 14); in the third it shares the
// samples of the two arms.
struct ReorderArgs {
    float4 k[4];
    uint mode, count;
};
fragment float4 reorder_instrs_fs(Quad in [[stage_in]], constant ReorderArgs &u [[buffer(0)]],
                                  texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {
    float4 b = float4(in.alpha, in.uv, 1), sq = b * b;
    float4 r = t.sample(s, in.uv) + t.sample(s, sq.xy, level(0));
    if (u.mode == 1) {
        r = sq;
        for (uint i = 0; i < u.count; ++i) {
            r = max(b + r - u.k[1], in.uv.xyxy);
            r += t.sample(s, max(fast::sqrt(abs(sq)), sq).xy, level(0));
        }
    } else {
        r = max(in.uv.xyxy, u.k[3] + b) + b.zwxy;
    }
    return r + t.sample(s, u.k[2].xy, level(0));
}
fragment float4 reorder_waves_fs(Quad in [[stage_in]], constant ReorderArgs &u [[buffer(0)]],
                                 texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {
    float4 a = in.uv.xyxy, b = float4(in.alpha, in.uv, 1), r = t.sample(s, in.uv);
    if (r.z > 0.8) {
        r += t.sample(s, (r - a).xy, level(0));
        r = u.k[3] * u.k[1] * (r - b.zwxy) + (b + u.k[3] * u.k[1]);
        r += t.sample(s, (u.k[3] * u.k[1] - (u.k[3] * u.k[1] - b.zwxy)).xy, level(0));
        r = max(max(u.k[0], b) - (a + u.k[0]), r);
        r += t.sample(s, b.xy, level(0));
        r += t.sample(s, (b + b).xy, level(0));
        if (u.mode != 1)
            r = u.k[2];
    }
    if (u.mode == 2)
        r += t.sample(s, max(u.k[0], b).xy, level(0));
    else
        r = b * (u.k[3] * u.k[1] - (u.k[3] * u.k[1] - b.zwxy));
    return r + (u.k[3] - b + a * r);
}
fragment float4 reorder_shares_fs(Quad in [[stage_in]], constant ReorderArgs &u [[buffer(0)]],
                                  texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {
    float4 r = t.sample(s, in.uv);
#define AT(i) t.sample(s, in.uv + u.k[i].xy, level(0))
    if (r.x > 0.5)
        r = r * AT(0) + AT(1);
    else
        r = r * AT(3) + AT(2);
    if (r.y > 0.5)
        r = r * AT(1) + AT(0);
    else
        r = r * AT(2) - AT(3);
#undef AT
    return r;
}

// Post-tessellation vertex functions: a patch of control points with per-patch attributes, both
// domains. The varyings are quad_vs's.
struct PatchPoint {
    float3 position [[attribute(0)]];
    float2 uv [[attribute(1)]];
};
struct PatchIn {
    patch_control_point<PatchPoint> points;
    float4 tint [[attribute(2)]];
};
[[patch(triangle, 3)]] vertex Quad triangle_patch_vs(PatchIn in [[stage_in]], float3 at [[position_in_patch]],
                                                     uint id [[patch_id]], uint instance [[instance_id]]) {
    const float3 position = in.points[0].position * at.x + in.points[1].position * at.y + in.points[2].position * at.z;
    const float2 uv = in.points[0].uv * at.x + in.points[1].uv * at.y + in.points[2].uv * at.z;
    return {float4(position + float3(id, instance, 0), 1), uv, in.tint.a};
}
[[patch(quad, 4)]] vertex Quad quad_patch_vs(PatchIn in [[stage_in]], float2 at [[position_in_patch]],
                                             constant float4x4 &matrix [[buffer(4)]]) {
    const float3 low = mix(in.points[0].position, in.points[1].position, at.x);
    const float3 high = mix(in.points[3].position, in.points[2].position, at.x);
    return {matrix * float4(mix(low, high, at.y), 1), at, in.tint.a};
}

// Barycentric weights (DirectBarycentricNir.h): alone, not perspective, beside other inputs, and with all inputs taken.
struct Weighed {
    float4 position [[position]];
    float2 uv [[user(uv), center_perspective]];
};
vertex Weighed weights_vs(uint id [[vertex_id]], constant float4 *points [[buffer(0)]]) {
    return {float4(points[id].xy, 0, 1), points[id].zw};
}
fragment float4 weights_fs(float3 weights [[barycentric_coord]]) { return float4(weights, 1); }
struct LinearlyWeighed {
    float2 uv [[user(uv), center_perspective]];
    float3 weights [[barycentric_coord, center_no_perspective]];
};
fragment float4 weights_linear_fs(LinearlyWeighed in [[stage_in]]) { return float4(in.weights, in.uv.x); }
struct Crowded {
    float4 position [[position]];
    float v0; float v1; float v2; float v3; float v4; float v5; float v6; float v7; float v8; float v9;
    float v10; float v11; float v12; float v13; float v14; float v15; float v16; float v17; float v18; float v19;
    float v20; float v21; float v22; float v23; float v24; float v25; float v26; float v27; float v28; float v29; float v30;
};
vertex Crowded crowded_vs(uint id [[vertex_id]]) {
    Crowded out = {};
    out.v30 = id;
    return out;
}
fragment float4 crowded_fs(Crowded in [[stage_in]], float3 weights [[barycentric_coord]]) {
    return float4(weights, in.v0 + in.v1 + in.v2 + in.v3 + in.v4 + in.v5 + in.v6 + in.v7 + in.v8 + in.v9 + in.v10 + in.v11 +
        in.v12 + in.v13 + in.v14 + in.v15 + in.v16 + in.v17 + in.v18 + in.v19 + in.v20 + in.v21 + in.v22 + in.v23 + in.v24 +
        in.v25 + in.v26 + in.v27 + in.v28 + in.v29 + in.v30);
}

// A point's own coordinates.
fragment float4 point_fs(float2 at [[point_coord]]) { return float4(at, 0, 1); }

// Where the stage blends, it reads the attachment after the kill.
fragment float4 kill_fs(Quad in [[stage_in]], constant float4 &color [[buffer(4)]]) {
    if (in.uv.x * in.alpha < color.a)
        discard_fragment();
    return color * in.uv.y;
}
