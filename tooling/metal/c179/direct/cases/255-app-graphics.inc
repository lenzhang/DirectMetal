/* SPDX-License-Identifier: MIT */
// dm-255: what Photos, Preview, Photo Booth and JianyingPro ask of the device, against this Mac's own GPU where that is the oracle.
//  1. CAMetalLayer takes the same pixel formats on the Direct device as on the system's, whichever of device and format is set
//     first, and each gives a drawable: BGR10_XR (554) and BGR10_XR_sRGB (555), which Photos asks for, are among them and are not
//     replaced by another format. An MTKView keeps them too.
//  2. A source compiled without options is compiled in the language version the system's device takes for it.
//  3. gpuCoreCount is the accelerator's gpu-core-count.
//  4. IOSurfaceGetSeed moves once for each command buffer that writes the surface (render, copy, compute, Core Image), each time,
//     with no CPU lock in between, and never for one that only reads it: Core Animation and an app's camera preview take an
//     unchanged seed for an unchanged picture. The kernel moves the seed for each write a job names (NativeAdrenoSurfaceSync).

namespace dm255Fixture {

CAMetalLayer* layerOf(id<MTLDevice> device, MTLPixelFormat format, bool formatFirst)
{
    CAMetalLayer* layer = [CAMetalLayer layer];
    layer.drawableSize = CGSizeMake(32, 32);
    @try {
        if (!formatFirst)
            layer.device = device;
        layer.pixelFormat = format;
        if (formatFirst)
            layer.device = device;
    } @catch (NSException*) {
        return nil;
    }
    return layer;
}

void layerFormats(id<MTLDevice> device, id<MTLDevice> system)
{
    unsigned accepted = 0;
    for (const bool formatFirst : {false, true})
        for (unsigned format = 0; format <= 700; ++format) @autoreleasepool {
            auto* theirs = layerOf(system, MTLPixelFormat(format), formatFirst);
            auto* ours = layerOf(device, MTLPixelFormat(format), formatFirst);
            if (!theirs != !ours) {
                fprintf(stderr, "dm255 CAMetalLayer pixel format %u: system %s, direct %s\n", format,
                        theirs ? "takes it" : "raises", ours ? "takes it" : "raises");
                require(false, "dm255 CAMetalLayer takes the same formats on both devices");
            }
            if (!theirs)
                continue;
            ++accepted;
            require(ours.pixelFormat == format, "dm255 the layer keeps the app's pixel format");
            id<CAMetalDrawable> a = [theirs nextDrawable], b = [ours nextDrawable];
            const auto facts = [](id<CAMetalDrawable> drawable) {
                id<MTLTexture> t = drawable.texture;
                return std::array{(unsigned long)t.pixelFormat, (unsigned long)t.usage,
                                  t.iosurface ? (unsigned long)IOSurfaceGetPixelFormat(t.iosurface) : 0ul,
                                  t.iosurface ? (unsigned long)IOSurfaceGetBytesPerElement(t.iosurface) : 0ul};
            };
            if (!a != !b || facts(a) != facts(b)) {
                const auto x = facts(a), y = facts(b);
                fprintf(stderr, "dm255 format %u drawable: system %lu 0x%lx %08lx %lu, direct %lu 0x%lx %08lx %lu\n", format,
                        x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3]);
                require(false, "dm255 the drawables of a layer format agree");
            }
            if (format == MTLPixelFormatBGR10_XR || format == MTLPixelFormatBGR10_XR_sRGB)
                require(b && b.texture.pixelFormat == format, "dm255 an extended-range drawable is not clamped to another format");
        }
    require(accepted >= 2 * 8, "dm255 the system's layer takes at least the documented formats");
    printf("dm255 CAMetalLayer: %u formats, each with the device first and the format first, as the system's\n", accepted / 2);
}

void viewFormats(id<MTLDevice> device)
{
    require(dlopen("/System/Library/Frameworks/MetalKit.framework/MetalKit", RTLD_NOW), "dm255 MetalKit");
    Class view = NSClassFromString(@"MTKView");
    // An app has AppKit started before its first view.
    const auto start = reinterpret_cast<BOOL (*)()>(dlsym(RTLD_DEFAULT, "NSApplicationLoad"));
    require(view != Nil && start && start(), "dm255 MTKView and AppKit");
    for (const MTLPixelFormat format : {MTLPixelFormatBGR10_XR, MTLPixelFormatBGR10_XR_sRGB}) {
        id made = ((id (*)(id, SEL, CGRect, id))objc_msgSend)([view alloc], sel_registerName("initWithFrame:device:"),
                                                              CGRectMake(0, 0, 32, 32), device);
        require(made != nil, "dm255 MTKView");
        [made setValue:@(format) forKey:@"colorPixelFormat"];
        CAMetalLayer* layer = [made valueForKey:@"layer"];
        require([[made valueForKey:@"colorPixelFormat"] unsignedIntegerValue] == format && layer.pixelFormat == format,
                "dm255 an MTKView keeps an extended-range format");
    }
    puts("dm255 MTKView keeps 554 and 555");
}

void compileWithoutOptions(id<MTLDevice> device, id<MTLDevice> system)
{
    NSString* source = @"#include <metal_stdlib>\n"
                        "constant int version [[function_constant(0)]];\n"
                        "template <int V> struct Language { static_assert(V == __METAL_VERSION__, \"\"); };\n"
                        "kernel void k(device int* out [[buffer(0)]]) { Language<%d> check; (void)check; out[0] = __METAL_VERSION__; }\n";
    const auto compiles = [&](id<MTLDevice> on, int version) {
        NSError* error = nil;
        return [on newLibraryWithSource:[NSString stringWithFormat:source, version] options:nil error:&error] != nil;
    };
    int found = 0;
    for (const int version : {310, 320, 400, 410, 420, 500})
        if (compiles(system, version))
            found = version;
    require(found, "dm255 the system's language version for no options");
    require(compiles(device, found), "dm255 a source without options is compiled in the system's language version");
    printf("dm255 newLibraryWithSource without options: Metal %d on both devices\n", found);
}

struct Seed {
    IOSurfaceRef surface;
    decltype(&piano_phase3_host_surface_seed_moves) moves = symbol<decltype(moves)>("piano_phase3_host_surface_seed_moves");
    unsigned last = moves(IOSurfaceGetID(surface));

    unsigned added()
    {
        const unsigned now = moves(IOSurfaceGetID(surface));
        return now - std::exchange(last, now);
    }
};

template <class Encode>
void job(id<MTLCommandQueue> queue, Encode encode)
{
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    encode(commands);
    [commands commit];
    [commands waitUntilCompleted];
    require(commands.status == MTLCommandBufferStatusCompleted,
            commands.error.localizedDescription.UTF8String ?: "dm255 the command buffer completes");
}

void seeds(id<MTLDevice> device)
{
    constexpr unsigned size = 64;
    IOSurfaceRef surface = IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (__bridge NSString*)kIOSurfaceWidth: @(size),
        (__bridge NSString*)kIOSurfaceHeight: @(size),
        (__bridge NSString*)kIOSurfaceBytesPerElement: @4,
        (__bridge NSString*)kIOSurfacePixelFormat: @((OSType)'BGRA'),
    });
    require(surface, "dm255 IOSurface");
    auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:size height:size mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
    id<MTLTexture> texture = [device newTextureWithDescriptor:desc iosurface:surface plane:0];
    id<MTLBuffer> buffer = [device newBufferWithLength:size * size * 4 options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> queue = [device newCommandQueue];
    NSError* error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "kernel void store(texture2d<float, access::write> to [[texture(0)]], uint2 at [[thread_position_in_grid]]) { to.write(1, at); }\n"
         "kernel void load(texture2d<float, access::read> from [[texture(0)]], device float4* out [[buffer(0)]],\n"
         "                 uint2 at [[thread_position_in_grid]]) { out[at.x % 16] = from.read(at); }\n"
                                                  options:nil error:&error];
    require(texture && buffer && library, error.localizedDescription.UTF8String ?: "dm255 seed fixture");
    id<MTLComputePipelineState> store = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"store"] error:&error];
    id<MTLComputePipelineState> load = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"load"] error:&error];
    require(store && load, error.localizedDescription.UTF8String ?: "dm255 seed pipelines");

    const auto render = [&](id<MTLCommandBuffer> commands) {
        auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = texture;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        [[commands renderCommandEncoderWithDescriptor:pass] endEncoding];
    };
    const auto upload = [&](id<MTLCommandBuffer> commands) {
        auto blit = [commands blitCommandEncoder];
        [blit copyFromBuffer:buffer sourceOffset:0 sourceBytesPerRow:size * 4 sourceBytesPerImage:size * size * 4
                  sourceSize:MTLSizeMake(size, size, 1) toTexture:texture destinationSlice:0 destinationLevel:0
           destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit endEncoding];
    };
    const auto download = [&](id<MTLCommandBuffer> commands) {
        auto blit = [commands blitCommandEncoder];
        [blit copyFromTexture:texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(size, size, 1) toBuffer:buffer destinationOffset:0
       destinationBytesPerRow:size * 4 destinationBytesPerImage:size * size * 4];
        [blit endEncoding];
    };
    const auto dispatch = [&](id<MTLComputePipelineState> state) {
        return [&, state](id<MTLCommandBuffer> commands) {
            auto compute = [commands computeCommandEncoder];
            [compute setComputePipelineState:state];
            [compute setTexture:texture atIndex:0];
            [compute setBuffer:buffer offset:0 atIndex:0];
            [compute dispatchThreads:MTLSizeMake(size, size, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [compute endEncoding];
        };
    };
    Seed seed{surface};
    const auto expect = [&](const char* what, unsigned moves) {
        const unsigned added = seed.added();
        printf("dm255 seed: %s +%u\n", what, added);
        if (added != moves)
            fprintf(stderr, "dm255 %s moved the seed by %u, not %u\n", what, added, moves);
        require(added == moves, "dm255 the surface's seed moves once for each command buffer that writes it, and never for a read");
    };
    // Twice each, with no CPU lock: the second write must show as well.
    for (unsigned turn = 0; turn < 2; ++turn) {
        job(queue, render), expect("render", 1);
        job(queue, upload), expect("copy into it", 1);
        job(queue, dispatch(store)), expect("compute store", 1);
        job(queue, download), expect("copy out of it", 0);
        job(queue, dispatch(load)), expect("compute load", 0);
    }

    // Core Image into the surface, as a camera preview's effect: at least once for each render.
    CIContext* context = [CIContext contextWithMTLCommandQueue:queue options:@{kCIContextCacheIntermediates: @NO}];
    CIImage* image = [[[CIImage imageWithColor:CIColor.redColor] imageByCroppingToRect:CGRectMake(0, 0, size, size)]
        imageByApplyingFilter:@"CIPhotoEffectNoir"];
    require(context && image, "dm255 Core Image over Direct");
    for (unsigned turn = 0; turn < 2; ++turn) {
        job(queue, [&](id<MTLCommandBuffer> commands) {
            [context render:image toMTLTexture:texture commandBuffer:commands bounds:CGRectMake(0, 0, size, size)
                 colorSpace:(__bridge CGColorSpaceRef)CFBridgingRelease(CGColorSpaceCreateDeviceRGB())];
        });
        const unsigned added = seed.added();
        printf("dm255 seed: Core Image +%u\n", added);
        require(added >= 1, "dm255 Core Image's writes move the surface's seed");
    }
    CFRelease(surface);
}

} // namespace dm255Fixture

static void dm255(id<MTLDevice> device, char**)
{
    using namespace dm255Fixture;
    id<MTLDevice> system = MTLCreateSystemDefaultDevice();
    require(system != nil && ![NSStringFromClass(object_getClass(system)) containsString:@"NAMDirect"],
            "dm255 needs the real system device as the oracle");
    viewFormats(device); // First: AppKit loaded after a CAMetalLayer was made has no view for its layers, on the system device too.
    layerFormats(device, system);
    compileWithoutOptions(device, system);
    require([[(id)device valueForKey:@"gpuCoreCount"] unsignedIntegerValue] == 6, "dm255 the Adreno 830's six shader processors");
    seeds(device);
    puts("dm255-app-graphics: layer formats, compile options, core count and surface seeds");
}
