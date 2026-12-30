// SPDX-License-Identifier: MIT
// Where a device's samples are, measured with public Metal alone: the standard positions of 2, 4 and 8 samples, and custom
// ones (-setSamplePositions:count:). For a tablet, where it says two things that no reference states:
//   - the A830's standard positions of eight samples ("8 standard"), which every such pass draws at;
//   - whether GRAS_SC / RB_PROGRAMMABLE_MSAA_POS_0..1 take eight samples ("8 custom"), in a driver built with eight.patch.
//     Without the patch that row says "standard positions", with it "as asked" or what the hardware did.
//
//   clang++ -std=c++20 -fobjc-arc -framework Foundation -framework Metal positions.mm -o positions && ./positions
//
// Pixel p of row 0 is covered up to (p + 1/2) / 16 from its left edge, pixel p of row 1 as far from its top edge, so the
// first covered pixel of a sample is its position in sixteenths.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <array>
#include <cstdio>
#include <vector>

static NSString* const source = @R"(
#include <metal_stdlib>
using namespace metal;
constant float2 size(16, 2);
vertex float4 cover(uint v [[vertex_id]], uint i [[instance_id]])
{
    const float2 pixel(i % 16, i / 16);
    const float part = (float(i % 16) + .5f) / 16;
    float2 at = pixel + float2(v & 1, v >> 1) * (i < 16 ? float2(part, 1) : float2(1, part));
    return float4(at / size * float2(2, -2) + float2(-1, 1), 0, 1);
}
fragment float4 white() { return 1; }
kernel void samples(texture2d_ms<float, access::read> image [[texture(0)]], device uint* out [[buffer(0)]],
                    uint2 at [[thread_position_in_grid]])
{
    uint mask = 0;
    for (uint s = 0; s < image.get_num_samples(); ++s)
        mask |= uint(image.read(at, s).x > .5f) << s;
    out[at.y * 16 + at.x] = mask;
}
)";

using Positions = std::vector<std::array<int, 2>>; // In sixteenths; 16: no pixel covers the sample.

static Positions measure(id<MTLDevice> device, id<MTLLibrary> library, NSUInteger samples, const Positions& custom)
{
    NSError* error = nil;
    auto* p = [MTLRenderPipelineDescriptor new];
    p.vertexFunction = [library newFunctionWithName:@"cover"];
    p.fragmentFunction = [library newFunctionWithName:@"white"];
    p.rasterSampleCount = samples;
    p.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    id<MTLRenderPipelineState> draw = [device newRenderPipelineStateWithDescriptor:p error:&error];
    id<MTLComputePipelineState> read = draw
        ? [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"samples"] error:&error] : nil;
    auto* t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:2 mipmapped:NO];
    t.textureType = MTLTextureType2DMultisample;
    t.sampleCount = samples;
    t.storageMode = MTLStorageModePrivate;
    t.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> image = [device newTextureWithDescriptor:t];
    id<MTLBuffer> out = [device newBufferWithLength:32 * 4 options:MTLResourceStorageModeShared];
    if (!read || !image || !out) {
        printf("cannot build: %s\n", error.localizedDescription.UTF8String ?: "no texture or buffer");
        return {};
    }
    auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = image;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    if (!custom.empty()) {
        std::vector<MTLSamplePosition> at;
        for (const auto& c : custom)
            at.push_back(MTLSamplePositionMake(c[0] / 16.f, c[1] / 16.f));
        [pass setSamplePositions:at.data() count:at.size()];
    }
    id<MTLCommandBuffer> commands = [[device newCommandQueue] commandBuffer];
    id<MTLRenderCommandEncoder> render = [commands renderCommandEncoderWithDescriptor:pass];
    [render setRenderPipelineState:draw];
    [render drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:32];
    [render endEncoding];
    id<MTLComputeCommandEncoder> compute = [commands computeCommandEncoder];
    [compute setComputePipelineState:read];
    [compute setTexture:image atIndex:0];
    [compute setBuffer:out offset:0 atIndex:0];
    [compute dispatchThreads:MTLSizeMake(16, 2, 1) threadsPerThreadgroup:MTLSizeMake(16, 2, 1)];
    [compute endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.error) {
        printf("command buffer: %s\n", commands.error.localizedDescription.UTF8String);
        return {};
    }
    const auto* masks = static_cast<const uint32_t*>(out.contents);
    Positions found;
    for (NSUInteger s = 0; s < samples; ++s) {
        std::array<int, 2> at{16, 16};
        for (int axis = 0; axis < 2; ++axis)
            for (int i = 15; i >= 0; --i)
                if (masks[axis * 16 + i] >> s & 1)
                    at[axis] = i;
        found.push_back(at);
    }
    return found;
}

int main()
{
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        NSError* error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
        if (!library) {
            printf("no device or no library: %s\n", error.localizedDescription.UTF8String ?: "");
            return 2;
        }
        printf("%s\n", device.name.UTF8String);
        // Metal's standard patterns, in sample order.
        const Positions standard[] = {{{12, 12}, {4, 4}}, {{6, 2}, {14, 6}, {2, 10}, {10, 14}},
                                      {{9, 5}, {7, 11}, {13, 9}, {5, 3}, {3, 13}, {1, 7}, {11, 15}, {15, 1}}};
        // Every coordinate differs from the standard one of its sample, and no two samples share one.
        const Positions custom[] = {{{1, 14}, {9, 3}}, {{1, 14}, {4, 9}, {11, 0}, {15, 5}},
                                    {{0, 12}, {2, 1}, {4, 14}, {6, 7}, {8, 3}, {10, 10}, {12, 5}, {14, 8}}};
        int bad = 0;
        for (int i = 0; i < 3; ++i) {
            const NSUInteger samples = 2u << i;
            if (![device supportsTextureSampleCount:samples])
                continue;
            for (const bool asked : {false, true}) {
                const auto got = measure(device, library, samples, asked ? custom[i] : Positions{});
                printf("%lu %s:", (unsigned long)samples, asked ? "custom" : "standard");
                for (const auto& g : got)
                    printf(" (%d,%d)", g[0], g[1]);
                const auto& want = asked ? custom[i] : standard[i];
                const bool same = got == want, fell_back = asked && got == standard[i];
                printf(" /16  %s\n", same ? "as asked" : fell_back ? "standard positions" : "OTHER");
                bad += !same && !(fell_back && samples == 8);
            }
        }
        return bad ? 1 : 0;
    }
}
