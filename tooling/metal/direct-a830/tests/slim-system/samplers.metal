// SPDX-License-Identifier: MIT
// A shader's own samplers, chosen at run time (UniXNU issue #38: an app's fragment function kept its sampler modes in a
// constant table and had no pipeline). A value sampled at `spot` says through which sampler it was read: 1 to 3 in the order
// below, 4 through `bound`, and 10 more from `other`. samplers.mm makes the textures that do so on a GPU, samplers.rs the
// descriptors that do so in the interpreter, and samplers.expected has what each function gives.
#include <metal_stdlib>
using namespace metal;

constexpr sampler soft(filter::linear, address::clamp_to_edge);
constexpr sampler hard(filter::nearest, address::clamp_to_edge);
constexpr sampler tiled(filter::linear, address::repeat);
constant sampler picks[] = {soft, hard, tiled};
constant float2 spot(0, 0.5);

// A sampler with what belongs to it, on its own and two deep.
struct Mode { sampler with; float gain; };
constant Mode modes[] = {{tiled, 1}, {soft, 2}, {hard, 3}};
struct Pair { Mode of[2]; float2 shift; };
constant Pair pairs[] = {{{{soft, 1}, {hard, 2}}, spot}, {{{tiled, 3}, {soft, 4}}, spot}};

#define KERNEL(name) kernel void name(device float *out [[buffer(0)]], device const uint *in [[buffer(1)]], \
    texture2d<float> page [[texture(0)]], texture2d<float> other [[texture(1)]], sampler bound [[sampler(0)]], \
    uint at [[thread_index_in_threadgroup]])

// The samplers by themselves: which is which.
KERNEL(only_soft) { out[at] = page.sample(soft, spot).x; }
KERNEL(only_hard) { out[at] = page.sample(hard, spot).x; }
KERNEL(only_tiled) { out[at] = page.sample(tiled, spot).x; }

KERNEL(table) { out[at] = page.sample(picks[in[at]], spot).x; }

KERNEL(row) {
    constant Mode &mode = modes[in[at]];
    out[at] = page.sample(mode.with, spot).x * mode.gain;
}

KERNEL(row_copied) {
    Mode mode = modes[in[at]];
    if (at & 1) mode = modes[in[at + 1]];
    out[at] = page.sample(mode.with, spot).x * mode.gain;
}

KERNEL(two_deep) {
    constant Pair &pair = pairs[in[at] & 1];
    constant Mode &mode = pair.of[at & 1];
    out[at] = page.sample(mode.with, pair.shift).x * mode.gain;
}

KERNEL(two_deep_copied) {
    Pair pair = pairs[in[at] & 1];
    out[at] = page.sample(pair.of[at & 1].with, pair.shift).x * pair.of[in[at + 1] & 1].gain;
}

KERNEL(switched) {
    sampler with = bound;
    switch (in[at]) {
    case 0: with = tiled; break;
    case 1: with = soft; break;
    default: if (at & 1) with = hard;
    }
    out[at] = page.sample(with, spot).x;
}

KERNEL(asked) { out[at] = page.sample(in[at] == 0 ? soft : in[at] == 1 ? hard : tiled, spot).x; }

// A table entry, a sampler of the caller's and a stated one meet in a loop.
KERNEL(walked) {
    sampler with = bound;
    float sum = 0;
    for (uint i = 0; i <= in[at]; i++) {
        sum = sum * 10 + page.sample(with, spot).x;
        with = i & 1 ? hard : picks[(at + i) % 3];
    }
    out[at] = sum;
}

// The function's own list, filled from the table and the arguments, one entry moved to another.
KERNEL(own_list) {
    sampler mine[4] = {bound, hard, tiled, picks[in[at]]};
    mine[at & 3] = mine[in[at + 1]];
    out[at] = page.sample(mine[(at >> 2) & 3], spot).x;
}

// The same with pointers to data, which the compiler copies as integers too.
constant float line_points[] = {5, 6, 7}, square_points[] = {11, 12, 13, 14};
struct Points { constant float *at; };
constant Points points[] = {{line_points}, {square_points}, {line_points + 1}};
KERNEL(own_points) {
    Points mine[3];
    for (uint i = 0; i < 3; i++) mine[i] = points[(in[at] + i) % 3];
    mine[at % 3] = mine[in[at + 1]];
    out[at] = mine[(at >> 2) % 3].at[at & 1];
}

__attribute__((noinline)) float read(texture2d<float> from, constant sampler *of, uint which) {
    return from.sample(of[which], spot).x;
}
KERNEL(passed) { out[at] = read(at & 1 ? other : page, in[at] ? picks + 1 : picks, at >> 4); }

// A pointer that walks a table, or is one of its rows by a condition. The rows hold a sampler, a pointer and a number.
struct Brush { sampler with; constant float *at; uint count; };
constant Brush brushes[] = {{soft, line_points, 3}, {hard, square_points, 4}, {tiled, line_points, 2}, {soft, square_points, 1},
                            {hard, line_points, 1}, {tiled, square_points, 3}, {soft, line_points, 2}, {hard, square_points, 2},
                            {tiled, line_points, 1}, {soft, square_points, 4}, {hard, line_points, 2}, {tiled, square_points, 1}};
KERNEL(every_row) {
    float sum = 0;
    for (constant Brush &brush : brushes)
        if (brush.count == in[at] + 1) sum = sum * 2 + page.sample(brush.with, spot).x * brush.at[brush.count - 1];
    out[at] = sum;
}

KERNEL(rows_before) {
    float sum = 0;
    for (constant Mode *mode = modes, *end = modes + in[at]; mode != end; ++mode)
        sum = sum * 10 + page.sample(mode->with, spot).x * mode->gain;
    out[at] = sum;
}

KERNEL(one_row_or_other) {
    constant Brush *brush = in[at] == 2 ? &brushes[3] : at & 1 ? &brushes[in[at + 1]] : brushes;
    out[at] = page.sample(brush->with, spot).x * brush->at[brush->count - 1];
}

// The function's own rows, walked the same way.
KERNEL(own_rows) {
    Mode mine[3];
    for (uint i = 0; i < 3; i++) mine[i] = modes[(in[at] + i) % 3];
    float sum = 0;
    for (uint i = 0; i <= in[at + 1]; i++) sum = sum * 10 + page.sample(mine[i].with, spot).x * mine[i].gain;
    out[at] = sum;
}

// The same choices in a fragment function, whose samples take their level from the pixels around.
struct Screen { float4 position [[position]]; };
vertex Screen screen(uint id [[vertex_id]]) { return {float4(float2(id & 1, id >> 1) * 4 - 1, 0, 1)}; }

#define FRAGMENT(name) fragment float4 name(Screen screen [[stage_in]], device const uint *in [[buffer(1)]], \
    texture2d<float> page [[texture(0)]], texture2d<float> other [[texture(1)]], sampler bound [[sampler(0)]])
FRAGMENT(table_pixel) { return page.sample(picks[in[uint(screen.position.x)]], spot); }
FRAGMENT(row_pixel) {
    constant Brush &brush = brushes[uint(screen.position.x) % 12];
    return page.sample(brush.with, spot) * brush.at[brush.count - 1];
}
FRAGMENT(walk_pixel) {
    float4 sum = 0;
    for (constant Mode *mode = modes, *end = modes + in[uint(screen.position.x)]; mode != end; ++mode)
        sum = sum * 10 + page.sample(mode->with, spot) * mode->gain;
    return sum;
}
FRAGMENT(switch_pixel) {
    sampler with = bound;
    switch (in[uint(screen.position.x)]) {
    case 0: with = tiled; break;
    case 1: with = hard; break;
    }
    return page.sample(with, spot) + other.sample(in[uint(screen.position.x) + 1] ? with : soft, spot);
}
