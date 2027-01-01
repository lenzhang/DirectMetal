/* SPDX-License-Identifier: MIT */
// samplers.metal on the default Metal device: samplers METALLIB [EXPECTED]. Prints what every function gives for 32
// threads or pixels, and fails where EXPECTED has something else. samplers.expected has what the language says, which
// samplers.rs checks. A Mac (M5 Pro, 27.2) gives the same but for two things: a pointer held by a constant table reads
// zero there, and a sampler that a table holds twice is another one the second time (six of the functions).
//   xcrun metal -std=metal3.1 samplers.metal -o samplers.metallib
//   xcrun clang++ -std=c++20 -fobjc-arc samplers.mm -framework Foundation -framework Metal -framework CoreGraphics -o samplers
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <string>

static constexpr NSUInteger count = 32;

static id need(id made, NSString* what, NSError* error)
{
    if (made)
        return made;
    fprintf(stderr, "FAIL %s: %s\n", what.UTF8String, error.localizedDescription.UTF8String ?: "nothing was made");
    exit(1);
}

int main(int argc, char** argv)
{
    @autoreleasepool {
        if (argc < 2)
            return fprintf(stderr, "samplers METALLIB [EXPECTED]\n"), 2;
        NSError* error = nil;
        id<MTLDevice> device = need(MTLCreateSystemDefaultDevice(), @"device", nil);
        fprintf(stderr, "device %s\n", device.name.UTF8String);
        id<MTLLibrary> library = need([device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error], @"library", error);

        // Sampled at (0, 0.5): 1 linear and clamped, 2 nearest, 3 linear and repeated, and 4 on the second level.
        auto texture = [&](float more) {
            auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:2 height:2 mipmapped:YES];
            desc.usage = MTLTextureUsageShaderRead;
            desc.storageMode = MTLStorageModeShared;
            id<MTLTexture> made = need([device newTextureWithDescriptor:desc], @"texture", nil);
            const float texels[] = {0, 5, 2, 5, 4};
            float wide[5][4];
            for (int i = 0; i < 5; ++i)
                for (float& channel : wide[i])
                    channel = texels[i] + more;
            [made replaceRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:0 withBytes:wide bytesPerRow:32];
            [made replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:1 withBytes:wide[4] bytesPerRow:16];
            return made;
        };
        id<MTLTexture> page = texture(0), other = texture(10);
        auto state = [MTLSamplerDescriptor new];
        state.mipFilter = MTLSamplerMipFilterNearest;
        state.lodMinClamp = 1;
        id<MTLSamplerState> bound = [device newSamplerStateWithDescriptor:state];
        uint32_t input[count + 1];
        for (uint32_t i = 0; i <= count; ++i)
            input[i] = i * 7 % 3;
        auto in = [device newBufferWithBytes:input length:sizeof(input) options:MTLResourceStorageModeShared];
        auto out = [device newBufferWithLength:count * 16 options:MTLResourceStorageModeShared];
        auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:count height:1 mipmapped:NO];
        desc.usage = MTLTextureUsageRenderTarget;
        desc.storageMode = MTLStorageModePrivate;
        id<MTLTexture> target = [device newTextureWithDescriptor:desc];
        auto queue = [device newCommandQueue];

        std::string text;
        for (NSString* name in [library.functionNames sortedArrayUsingSelector:@selector(compare:)]) {
            id<MTLFunction> function = [library newFunctionWithName:name];
            if (function.functionType == MTLFunctionTypeVertex)
                continue;
            if ([name isEqualToString:@"asked"])
                continue; // Apple's own GPU compiler makes no pipeline of it ("Undefined symbols"): there is nothing to compare with.
            const bool kernel = function.functionType == MTLFunctionTypeKernel;
            auto commands = [queue commandBuffer];
            if (kernel) {
                id<MTLComputePipelineState> pipeline = need([device newComputePipelineStateWithFunction:function error:&error], name, error);
                auto encoder = [commands computeCommandEncoder];
                [encoder setComputePipelineState:pipeline];
                [encoder setBuffer:out offset:0 atIndex:0];
                [encoder setBuffer:in offset:0 atIndex:1];
                [encoder setTexture:page atIndex:0];
                [encoder setTexture:other atIndex:1];
                [encoder setSamplerState:bound atIndex:0];
                [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(count, 1, 1)];
                [encoder endEncoding];
            } else {
                auto draw = [MTLRenderPipelineDescriptor new];
                draw.vertexFunction = [library newFunctionWithName:@"screen"];
                draw.fragmentFunction = function;
                draw.colorAttachments[0].pixelFormat = target.pixelFormat;
                id<MTLRenderPipelineState> pipeline = need([device newRenderPipelineStateWithDescriptor:draw error:&error], name, error);
                auto pass = [MTLRenderPassDescriptor new];
                pass.colorAttachments[0].texture = target;
                pass.colorAttachments[0].loadAction = MTLLoadActionClear;
                pass.colorAttachments[0].storeAction = MTLStoreActionStore;
                auto encoder = [commands renderCommandEncoderWithDescriptor:pass];
                [encoder setRenderPipelineState:pipeline];
                [encoder setFragmentBuffer:in offset:0 atIndex:1];
                [encoder setFragmentTexture:page atIndex:0];
                [encoder setFragmentTexture:other atIndex:1];
                [encoder setFragmentSamplerState:bound atIndex:0];
                [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [encoder endEncoding];
                auto blit = [commands blitCommandEncoder];
                [blit copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                    sourceSize:MTLSizeMake(count, 1, 1) toBuffer:out destinationOffset:0
                    destinationBytesPerRow:count * 16 destinationBytesPerImage:count * 16];
                [blit endEncoding];
            }
            [commands commit];
            [commands waitUntilCompleted];
            need(commands.status == MTLCommandBufferStatusCompleted ? commands : nil, name, commands.error);
            text += name.UTF8String;
            for (NSUInteger i = 0; i < count; ++i) {
                char value[32];
                snprintf(value, sizeof(value), " %g", static_cast<const float*>(out.contents)[kernel ? i : 4 * i]);
                text += value;
            }
            text += "\n";
        }
        fputs(text.c_str(), stdout);
        if (argc < 3)
            return 0;
        auto expected = [NSString stringWithContentsOfFile:@(argv[2]) encoding:NSUTF8StringEncoding error:&error];
        const bool same = [need(expected, @"expected", error) isEqualToString:@(text.c_str())];
        fprintf(stderr, "%s\n", same ? "PASS" : "FAIL the lines above are not EXPECTED's");
        return !same;
    }
}
