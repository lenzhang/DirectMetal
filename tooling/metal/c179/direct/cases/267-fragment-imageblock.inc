/* SPDX-License-Identifier: MIT */
// DM_DEFAULT_MODES: +real
// dm-267: a fragment function's own record of tile memory ([[imageblock_data]], an explicit imageblock). Maps' satellite passes
// use it on a GPU that answers Apple1: each such command buffer failed while the driver refused a pass's
// imageblockSampleLength, so the driver answered NO, and PencilKit drew earlier strokes away (GitHub #44, W-571).
//   1. a pass in Maps' shape (32 bytes a sample, one sRGB color, memoryless depth with stencil) completes, at 1 and 4 samples,
//      with pipelines that write, add to and show the record and one that has none
//   2. a pipeline's imageblockSampleLength and imageblockMemoryLengthForDimensions: are those of an Apple GPU, for every
//      color format it draws to, without and with the record
// The mock runs no shaders: probes/imageblockrecord compares the pixels on a GPU.

namespace dm267Fixture {

NSString* const source = @R"(#include <metal_stdlib>
using namespace metal;
struct Record {
    float depth [[raster_order_group(0)]];
    float r [[raster_order_group(0)]];
    float g [[raster_order_group(0)]];
    float b [[raster_order_group(0)]];
    float weight [[raster_order_group(0)]];
};
struct Wide { float4 v [[raster_order_group(0)]]; };
struct Kept { Record record [[imageblock_data]]; };
struct Shown { float4 color [[color(0)]]; float depth [[depth(any)]]; };
vertex float4 cover(uint i [[vertex_id]]) { return float4(i & 1 ? 1 : -1, i & 2 ? 1 : -1, 0, 1); }
fragment Kept clear_fs() { return {{1, 0, 0, 0, 0}}; }
fragment Kept add_fs(Record old [[imageblock_data]]) { return {{old.depth, old.r + 1, old.g, old.b, old.weight + 1}}; }
fragment Shown show_fs(Record old [[imageblock_data]]) { return {float4(old.r, old.g, old.b, 1) / old.weight, old.depth}; }
fragment float4 plain_fs() { return 1; }
fragment void none_fs() {}
fragment void record_fs(Record old [[imageblock_data]]) { if (old.r > 0) discard_fragment(); }
fragment void wide_fs(Wide old [[imageblock_data]]) { if (old.v.x > 0) discard_fragment(); }
)";

id<MTLRenderPipelineState> pipeline(id<MTLLibrary> shaders, NSString* fragment, std::initializer_list<MTLPixelFormat> colors,
                                    NSUInteger samples, MTLPixelFormat depth, NSError** error)
{
    auto* desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = [shaders newFunctionWithName:@"cover"];
    desc.fragmentFunction = [shaders newFunctionWithName:fragment];
    NSUInteger i = 0;
    for (const auto color : colors)
        desc.colorAttachments[i++].pixelFormat = color;
    desc.depthAttachmentPixelFormat = desc.stencilAttachmentPixelFormat = depth;
    desc.rasterSampleCount = samples;
    return [shaders.device newRenderPipelineStateWithDescriptor:desc error:error];
}

} // namespace dm267Fixture

static void dm267(id<MTLDevice> device, char** argv)
{
    using namespace dm267Fixture;
    (void)argv;
    NSError* error = nil;
    auto shaders = [device newLibraryWithSource:source options:nil error:&error];
    require(shaders, error.localizedDescription.UTF8String ?: "dm267 library");
    auto queue = [device newCommandQueue];
    const auto texture = [&](MTLPixelFormat format, NSUInteger samples, MTLStorageMode mode) {
        auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:512 height:384 mipmapped:NO];
        desc.textureType = samples > 1 ? MTLTextureType2DMultisample : MTLTextureType2D;
        desc.sampleCount = samples;
        desc.usage = MTLTextureUsageRenderTarget;
        desc.storageMode = mode;
        return [device newTextureWithDescriptor:desc];
    };
    constexpr auto color = MTLPixelFormatBGRA8Unorm_sRGB, depth = MTLPixelFormatDepth32Float_Stencil8;
    for (const NSUInteger samples : {1u, 4u}) {
        auto picture = texture(color, 1, MTLStorageModePrivate), planes = texture(depth, samples, MTLStorageModeMemoryless);
        auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = samples > 1 ? texture(color, samples, MTLStorageModeMemoryless) : picture;
        pass.colorAttachments[0].resolveTexture = samples > 1 ? picture : nil;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = samples > 1 ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
        pass.depthAttachment.texture = pass.stencilAttachment.texture = planes;
        pass.depthAttachment.loadAction = pass.stencilAttachment.loadAction = MTLLoadActionClear;
        pass.depthAttachment.storeAction = pass.stencilAttachment.storeAction = MTLStoreActionDontCare;
        pass.imageblockSampleLength = 32;
        auto commands = [queue commandBuffer];
        auto encoder = [commands renderCommandEncoderWithDescriptor:pass];
        for (NSString* fragment : {@"clear_fs", @"add_fs", @"plain_fs", @"add_fs", @"show_fs"}) {
            auto state = pipeline(shaders, fragment, {color}, samples, depth, &error);
            require(state, error.localizedDescription.UTF8String ?: "dm267 pipeline");
            [encoder setRenderPipelineState:state];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        }
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        require(commands.status == MTLCommandBufferStatusCompleted, commands.error.localizedDescription.UTF8String ?: "dm267 not completed");
    }

    auto apple = [MTLCreateSystemDefaultDevice() newLibraryWithSource:source options:nil error:&error];
    require(apple, error.localizedDescription.UTF8String ?: "dm267 library of the Mac's GPU");
    unsigned compared = 0;
    const auto compare = [&](std::initializer_list<MTLPixelFormat> colors, NSUInteger samples, MTLPixelFormat planes) {
        for (NSString* fragment : {@"none_fs", @"record_fs", @"wide_fs"}) {
            auto theirs = pipeline(apple, fragment, colors, samples, planes, nullptr);
            if (!theirs)
                continue;
            auto ours = pipeline(shaders, fragment, colors, samples, planes, &error);
            if (!ours && colors.size() == 1)
                continue;   // no format of ours to draw to
            require(ours, error.localizedDescription.UTF8String ?: "dm267 pipeline to compare");
            const auto size = MTLSizeMake(32, 16, 1);
            const auto got = ours.imageblockSampleLength, want = theirs.imageblockSampleLength;
            const auto text = [NSString stringWithFormat:@"dm267 %@ with color format %lu first of %zu: %lu bytes a sample, an Apple GPU %lu",
                               fragment, colors.size() ? (unsigned long)*colors.begin() : 0ul, colors.size(), (unsigned long)got, (unsigned long)want];
            require(got == want && [ours imageblockMemoryLengthForDimensions:size] == [theirs imageblockMemoryLengthForDimensions:size],
                    text.UTF8String);
            ++compared;
        }
    };
    for (const auto& row : tex::format_table)
        if (row.color() || row.numeric == tex::Numeric::XR)
            compare({MTLPixelFormat(row.metal)}, 1, MTLPixelFormatInvalid);
    compare({}, 1, depth);
    for (const NSUInteger samples : {1u, 4u}) {
        compare({MTLPixelFormatR8Unorm, MTLPixelFormatRGBA16Float}, samples, depth);
        compare({MTLPixelFormatRGBA16Float, MTLPixelFormatR8Unorm}, samples, depth);
        compare({MTLPixelFormatR8Unorm, MTLPixelFormatRGB10A2Unorm}, samples, depth);
        compare({MTLPixelFormatR8Unorm, MTLPixelFormatBGR10_XR}, samples, depth);
        compare({MTLPixelFormatRGBA32Float, MTLPixelFormatR8Unorm}, samples, depth);
        compare({MTLPixelFormatBGRA8Unorm, MTLPixelFormatBGRA8Unorm, MTLPixelFormatR8Unorm, MTLPixelFormatR16Float}, samples, depth);
    }
    require(compared > 100, "dm267 compared too few pipelines");
    std::printf("dm267: a fragment function's record of tile memory; %u pipelines state the bytes an Apple GPU does\n", compared);
}
