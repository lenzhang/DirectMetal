/* SPDX-License-Identifier: MIT */
// dm-270: a fragment function that discards makes a pipeline over every extended-range format with every blend CoreAnimation
// draws with. Such a blend is the fragment stage's own and reads the attachment behind the discard, where the compiler gave
// up ("Gen8 fragment compilation failed"); CoreAnimation aborts on a pipeline it does not get, and opening Stocks ended
// WindowServer (W-622). The host's own QuartzCore functions are made as well: its pipeline
// Pb3a8BsovXmw_TgbgA3Xhf_Isrc_Isrc is glass_background_cr_lph over formats 550, 115 and 55.

namespace dm270Fixture {

NSString* const kSource = @R"msl(
    #include <metal_stdlib>
    using namespace metal;
    struct V { float4 position [[position]]; float2 texcoord0, texcoord1, texcoord0_0, src_uv, sdf_uv; half4 color; };
    vertex V v(uint i [[vertex_id]]) {
        V o = {};
        o.position = float4(float(i & 1) * 4 - 1, float(i >> 1) * 4 - 1, 0, 1);
        o.texcoord0 = o.texcoord1 = o.texcoord0_0 = o.src_uv = o.sdf_uv = o.position.xy;
        return o;
    }
    fragment half4 f(V in [[stage_in]], constant half4 &tint [[buffer(0)]]) {
        if (in.texcoord0.x < in.texcoord1.y)
            discard_fragment();
        return tint * half(in.sdf_uv.x);
    }
)msl";

struct Blend { MTLBlendFactor source, destination; };
constexpr Blend kBlends[] = {{MTLBlendFactorOne, MTLBlendFactorOneMinusSourceAlpha},
                             {MTLBlendFactorSourceAlpha, MTLBlendFactorOneMinusSourceAlpha},
                             {MTLBlendFactorOneMinusDestinationAlpha, MTLBlendFactorOne},
                             {MTLBlendFactorDestinationAlpha, MTLBlendFactorZero},
                             {MTLBlendFactorZero, MTLBlendFactorSourceAlpha},
                             {MTLBlendFactorOne, MTLBlendFactorOne}};

bool makes(id<MTLDevice> device, id<MTLFunction> vertex, id<MTLFunction> fragment, NSUInteger format, Blend blend, NSUInteger samples)
{
    auto* d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = vertex;
    d.fragmentFunction = fragment;
    d.rasterSampleCount = samples;
    const NSUInteger formats[] = {format, MTLPixelFormatRGBA16Float, MTLPixelFormatR32Float};
    for (unsigned i = 0; i < 3; ++i) {
        d.colorAttachments[i].pixelFormat = MTLPixelFormat(formats[i]);
        d.colorAttachments[i].writeMask = i ? MTLColorWriteMaskNone : MTLColorWriteMaskAll;
    }
    auto* color = d.colorAttachments[0];
    color.blendingEnabled = YES;
    color.sourceRGBBlendFactor = color.sourceAlphaBlendFactor = blend.source;
    color.destinationRGBBlendFactor = color.destinationAlphaBlendFactor = blend.destination;
    NSError* error = nil;
    if ([device newRenderPipelineStateWithDescriptor:d error:&error])
        return true;
    printf("dm270 %s format %lu factors %lu %lu samples %lu: %s\n", fragment.name.UTF8String, (unsigned long)format,
           (unsigned long)blend.source, (unsigned long)blend.destination, (unsigned long)samples,
           error.localizedDescription.UTF8String);
    return false;
}

} // namespace dm270Fixture

static void dm270(id<MTLDevice> device, char**)
{
    using namespace dm270Fixture;
    NSError* error = nil;
    const auto library = [device newLibraryWithSource:kSource options:nil error:&error];
    require(library != nil, "dm270 the library");
    const auto vertex = [library newFunctionWithName:@"v"], fragment = [library newFunctionWithName:@"f"];
    unsigned made = 0, refused = 0;
    for (const NSUInteger samples : {1, 4})
        for (NSUInteger format = 550; format <= 555; ++format)
            for (const auto blend : kBlends)
                ++(makes(device, vertex, fragment, format, blend, samples) ? made : refused);
    require(refused == 0, "dm270 a discard before a blend in the fragment stage makes a pipeline");

    unsigned glass = 0;
    const auto path = @"/System/Library/Frameworks/QuartzCore.framework/Resources/default.metallib";
    if (const auto theirs = [device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error]) {
        // One of each kind is enough here; tools/direct-batch-compile.c compiles them all.
        for (NSString* name in @[@"glass_background_cr_lph", @"glass_background_all_lph", @"radial_2ep_frag_lph"])
            if (const auto function = [theirs newFunctionWithName:name])
                ++(makes(device, vertex, function, 550, kBlends[0], 1) ? glass : refused);
    }
    require(refused == 0, "dm270 CoreAnimation's glass over a wide-gamut surface makes a pipeline");
    printf("dm270 discard and blend over extended range passed (%u pipelines, %u of CoreAnimation)\n", made, glass);
}
