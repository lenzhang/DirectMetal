/* SPDX-License-Identifier: MIT */
// imageblockrecord: a fragment function's own record of tile memory ([[imageblock_data]], an explicit imageblock), in the
// shape of Maps' satellite passes. README.md says what it shows. No window, no root.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static NSString* const source = @R"(#include <metal_stdlib>
using namespace metal;
struct Record {
    float depth [[raster_order_group(0)]];
    float r [[raster_order_group(0)]];
    float g [[raster_order_group(0)]];
    float b [[raster_order_group(0)]];
    float weight [[raster_order_group(0)]];
};
struct Kept { Record record [[imageblock_data]]; };
struct Shown { float4 color [[color(0)]]; float depth [[depth(any)]]; };
struct Box { float4 position [[position]]; float4 color [[flat]]; };
struct Place { float4 rect; float4 color; };   // pixels; rgb and the share of what was there
vertex Box box_vs(uint v [[vertex_id]], uint i [[instance_id]], constant Place* places [[buffer(0)]],
                  constant float2& size [[buffer(1)]]) {
    const float4 rect = places[i].rect;
    const float2 at = rect.xy + float2(v & 1, v >> 1) * rect.zw;
    return {float4(at / size * float2(2, -2) + float2(-1, 1), 0.5, 1), places[i].color};
}
fragment Kept clear_fs() { return {{1, 0, 0, 0, 0}}; }
fragment Kept add_fs(Box in [[stage_in]], Record old [[imageblock_data]]) {
    const float3 color = float3(old.r, old.g, old.b) * in.color.a + in.color.rgb;
    return {{old.depth * 0.5f, color.r, color.g, color.b, old.weight + 1}};
}
fragment float4 plain_fs(Box in [[stage_in]]) { return in.color; }
fragment Shown show_fs(Record old [[imageblock_data]], float4 under [[color(0)]]) {
    return {old.weight > 0 ? float4(old.r, old.g, old.b, 1) : under, old.depth};
}
)";

struct Place {
    float rect[4], color[4];
};
constexpr unsigned W = 1000, H = 700;

static id<MTLDevice> device;
static id<MTLLibrary> library;

static id<MTLRenderPipelineState> pipeline(NSString* fragment, unsigned samples, bool blended = false)
{
    auto* desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = [library newFunctionWithName:@"box_vs"];
    desc.fragmentFunction = [library newFunctionWithName:fragment];
    desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    desc.colorAttachments[0].blendingEnabled = blended;
    desc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    desc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    desc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    desc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
    desc.stencilAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
    desc.rasterSampleCount = samples;
    NSError* error = nil;
    id<MTLRenderPipelineState> state = [device newRenderPipelineStateWithDescriptor:desc error:&error];
    if (!state) {
        printf("FAIL %s: no pipeline: %s\n", fragment.UTF8String, error.localizedDescription.UTF8String);
        exit(64);
    }
    return state;
}

static id<MTLTexture> texture(MTLPixelFormat format, unsigned samples, MTLStorageMode mode)
{
    auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:W height:H mipmapped:NO];
    desc.textureType = samples > 1 ? MTLTextureType2DMultisample : MTLTextureType2D;
    desc.sampleCount = samples;
    desc.storageMode = mode;
    desc.usage = MTLTextureUsageRenderTarget;
    return [device newTextureWithDescriptor:desc];
}

// One pass: paint a plain background, clear the record, add overlapping boxes to the record, blend a plain box between them,
// add more, and show the record where a box lies. The plain draws after the clear have to blend: an Apple GPU does not run
// fragments that an opaque one covers later, and their records are lost with them. Returns the pixels that are wrong.
static unsigned long frame(id<MTLCommandQueue> queue, unsigned samples, unsigned seed, bool& failed)
{
    std::vector<Place> places;
    const auto add = [&](float x, float y, float w, float h, float r, float g, float b, float share) {
        places.push_back({{x, y, w, h}, {r, g, b, share}});
    };
    add(0, 0, W, H, 0.25f, 0.5f, 0.75f, 1);
    srandom(seed);
    const auto pick = [](unsigned n) { return float(random() % n); };
    constexpr unsigned boxes = 24;
    for (unsigned i = 0; i < boxes; ++i) {
        const float x = pick(W - 100), y = pick(H - 100);
        add(x, y, 50 + pick(W - 50 - unsigned(x)), 50 + pick(H - 50 - unsigned(y)), pick(9) / 16, pick(9) / 16, pick(9) / 16, 0.5f);
    }
    add(100, 100, 300, 300, 1, 0, 0, 0.5f);

    const auto clear = pipeline(@"clear_fs", samples), plain = pipeline(@"plain_fs", samples), more = pipeline(@"add_fs", samples),
               over = pipeline(@"plain_fs", samples, true), show = pipeline(@"show_fs", samples);
    if (clear.imageblockSampleLength != 28 || plain.imageblockSampleLength != 4) {
        printf("FAIL imageblockSampleLength: %lu with the record and %lu without, not 28 and 4\n",
               (unsigned long)clear.imageblockSampleLength, (unsigned long)plain.imageblockSampleLength);
        failed = true;
    }
    auto* ordered = [MTLDepthStencilDescriptor new];
    ordered.depthWriteEnabled = YES;
    auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
    auto picture = texture(MTLPixelFormatBGRA8Unorm, 1, MTLStorageModePrivate);
    auto depth = texture(MTLPixelFormatDepth32Float_Stencil8, samples, MTLStorageModeMemoryless);
    pass.colorAttachments[0].texture = samples > 1 ? texture(MTLPixelFormatBGRA8Unorm, samples, MTLStorageModeMemoryless) : picture;
    pass.colorAttachments[0].resolveTexture = samples > 1 ? picture : nil;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = samples > 1 ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
    pass.depthAttachment.texture = pass.stencilAttachment.texture = depth;
    pass.depthAttachment.loadAction = pass.stencilAttachment.loadAction = MTLLoadActionClear;
    pass.depthAttachment.storeAction = pass.stencilAttachment.storeAction = MTLStoreActionDontCare;
    pass.imageblockSampleLength = 32;
    auto pixels = [device newBufferWithLength:W * H * 4 options:MTLResourceStorageModeShared];
    auto commands = [queue commandBuffer];
    auto encoder = [commands renderCommandEncoderWithDescriptor:pass];
    const float size[2] = {W, H};
    [encoder setVertexBytes:places.data() length:places.size() * sizeof(Place) atIndex:0];
    [encoder setVertexBytes:size length:sizeof(size) atIndex:1];
    const auto draw = [&](id<MTLRenderPipelineState> state, unsigned first, unsigned count) {
        [encoder setRenderPipelineState:state];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:count baseInstance:first];
    };
    draw(plain, 0, 1);
    draw(clear, 0, 1);
    draw(more, 1, boxes / 2);                          // one draw whose boxes overlap each other
    draw(over, boxes + 1, 1);
    for (unsigned i = boxes / 2; i < boxes; ++i)
        draw(more, 1 + i, 1);                          // and draws of one box
    [encoder setDepthStencilState:[device newDepthStencilStateWithDescriptor:ordered]];
    draw(show, 0, 1);
    [encoder endEncoding];
    auto blit = [commands blitCommandEncoder];
    [blit copyFromTexture:picture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(W, H, 1)
                 toBuffer:pixels destinationOffset:0 destinationBytesPerRow:W * 4 destinationBytesPerImage:W * H * 4];
    [blit endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status != MTLCommandBufferStatusCompleted) {
        printf("FAIL command buffer: %s\n", commands.error.localizedDescription.UTF8String);
        failed = true;
        return W * H;
    }

    const auto* got = static_cast<const uint8_t*>(pixels.contents);
    unsigned long wrong = 0;
    for (unsigned y = 0; y < H; ++y)
        for (unsigned x = 0; x < W; ++x) {
            std::array<float, 3> color{0.25f, 0.5f, 0.75f}, kept{};
            const auto inside = [&](const Place& p) {
                return x >= p.rect[0] && y >= p.rect[1] && x < p.rect[0] + p.rect[2] && y < p.rect[1] + p.rect[3];
            };
            if (inside(places.back()))
                color = {0.625f, 0.25f, 0.375f};
            unsigned weight = 0;
            for (unsigned i = 1; i <= boxes; ++i)
                if (inside(places[i])) {
                    ++weight;
                    for (unsigned c = 0; c < 3; ++c)
                        kept[c] = kept[c] * 0.5f + places[i].color[c];
                }
            const auto& want = weight ? kept : color;
            const auto* pixel = got + (y * W + x) * 4;
            bool good = pixel[3] == 255;
            for (unsigned c = 0; c < 3; ++c)
                good = good && std::abs(float(pixel[2 - c]) - std::clamp(want[c], 0.f, 1.f) * 255) <= 1;
            wrong += !good;
        }
    return wrong;
}

int main()
{
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        NSError* error = nil;
        library = [device newLibraryWithSource:source options:nil error:&error];
        if (!library) {
            printf("FAIL no library: %s\n", error.localizedDescription.UTF8String);
            return 64;
        }
        printf("device %s, Apple1 %s\n", device.name.UTF8String, [device supportsFamily:MTLGPUFamilyApple1] ? "YES" : "NO");
        auto queue = [device newCommandQueue];
        int parts = 0;
        for (const unsigned samples : {1u, 4u}) {
            unsigned long wrong = 0;
            unsigned frames = 0;
            bool failed = false;
            for (unsigned i = 0; i < 20; ++i)
                if (const auto n = frame(queue, samples, i + 1, failed)) {
                    wrong += n;
                    ++frames;
                }
            failed = failed || wrong;
            printf("%s %ux: %lu of %u pixels wrong, in %u of 20 frames\n", failed ? "FAIL" : "PASS", samples, wrong, W * H * 20, frames);
            parts += failed;
        }
        return parts;
    }
}
