// SPDX-License-Identifier: MIT
// The library test-corpus.py wraps and breaks: one function of each stage, one with a function constant.
#include <metal_stdlib>
using namespace metal;

constant bool use_tint [[function_constant(7)]];

struct Point { float4 position [[position]]; float4 color; };

vertex Point corpus_vertex(uint id [[vertex_id]], constant float4 *positions [[buffer(0)]]) {
    return {positions[id], positions[id].wzyx};
}

fragment float4 constant_fragment(Point in [[stage_in]], constant float4 &tint [[buffer(0)]]) {
    return use_tint ? in.color * tint + tint.wzyx : in.color;
}

kernel void corpus_kernel(device float4 *data [[buffer(0)]], uint id [[thread_position_in_grid]]) {
    data[id] = data[id] * data[id].wzyx + float(id);
}

// A texture atlas packed anew: each quad copies a tile of an old page, upright or turned, through the sampler its mode
// names. What the quads need is in constant tables, the samplers too: an app that does this had no pipeline (UniXNU #38).
constexpr sampler texel(coord::pixel, filter::nearest, address::clamp_to_edge);
constexpr sampler smooth(filter::linear, address::clamp_to_edge);
constexpr sampler tiled(filter::linear, mip_filter::linear, address::repeat);
constant float2 upright[] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}}, turned[] = {{0, 1}, {0, 0}, {1, 1}, {1, 0}};
struct Turn { constant float2 *corners; half2 inset; };
constant Turn turns[] = {{upright, 0}, {turned, 0.5h}, {nullptr, 0}};
struct Copy { sampler with; float gain; packed_half3 tint; };
constant Copy copies[] = {{smooth, 1, half3(1)}, {tiled, 0.5, half3(1, 0.5, 0)}};
constant sampler samplers[] = {smooth, tiled, sampler(filter::nearest)};

struct Tile { float2 from, to, size; uint turn, mode; };
struct Quad { float4 position [[position]]; float2 uv; uint mode [[flat]]; };

vertex Quad atlas_vertex(uint corner [[vertex_id]], uint id [[instance_id]], constant Tile *tiles [[buffer(0)]],
                         constant float2 &scale [[buffer(1)]], texture2d<float> shifts [[texture(0)]]) {
    constant Tile &tile = tiles[id];
    Turn turn = turns[tile.turn];
    float2 at = turn.corners ? turn.corners[corner] : upright[corner];
    float2 shift = shifts.sample(samplers[tile.mode % 3], at, level(0)).xy;
    return {float4((tile.to + upright[corner] * tile.size) * scale - 1 + shift, 0, 1),
            tile.from + at * tile.size + float2(turn.inset), tile.mode};
}

fragment float4 atlas_fragment(Quad in [[stage_in]], texture2d<float> page [[texture(0)]]) {
    return page.sample(samplers[in.mode], in.uv);
}

fragment float4 atlas_tinted_fragment(Quad in [[stage_in]], texture2d<half> page [[texture(0)]]) {
    constant Copy &copy = copies[in.mode & 1];
    return float4(page.sample(copy.with, in.uv) * half4(half3(copy.tint), 1)) * copy.gain;
}

fragment float4 atlas_switch_fragment(Quad in [[stage_in]], texture2d<float> page [[texture(0)]], sampler given [[sampler(0)]]) {
    switch (in.mode) {
    case 0: return page.sample(given, in.uv);
    case 1: return page.sample(smooth, in.uv);
    default: break;
    }
    sampler own[] = {samplers[in.mode % 3], given, tiled};
    return page.sample(own[in.mode & 1], in.uv) + page.sample(in.mode == 2 ? smooth : in.mode == 3 ? tiled : given, in.uv);
}

fragment float4 atlas_layers_fragment(Quad in [[stage_in]], texture2d<float> page [[texture(0)]]) {
    float4 sum = 0;
    for (constant Copy *copy = copies, *end = copies + in.mode; copy != end; ++copy)
        sum += page.sample(copy->with, in.uv) * copy->gain;
    return sum;
}

fragment float4 atlas_depth_fragment(Quad in [[stage_in]], depth2d<float> page [[texture(0)]]) {
    constexpr sampler tests[] = {sampler(compare_func::less), sampler(compare_func::greater, filter::linear)};
    return page.sample_compare(tests[in.mode & 1], in.uv, 0.5);
}

kernel void atlas_kernel(texture2d<float> page [[texture(0)]], texture2d<float, access::write> out [[texture(1)]],
                         constant Tile *tiles [[buffer(0)]], uint2 at [[thread_position_in_grid]]) {
    constant Tile &tile = tiles[at.y / 64];
    out.write(page.sample(copies[tile.mode & 1].with, (float2(at) + 0.5) / tile.size) + page.sample(texel, float2(at)), at);
}

struct Painted { half4 color; };
kernel void atlas_tile(imageblock<Painted, imageblock_layout_explicit> block, texture2d<half> page [[texture(0)]],
                       constant uint &mode [[buffer(0)]], ushort2 at [[thread_position_in_threadgroup]]) {
    threadgroup_imageblock Painted *painted = block.data(at);
    painted->color = page.sample(samplers[mode], float2(at) / 32);
}
