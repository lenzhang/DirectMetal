/* SPDX-License-Identifier: MIT */
// Do earlier pen strokes stay on the screen while the next one is written (GitHub #44, W-571)? No pen, no window.
//   shaders    24 boxes, each baked into a compressed texture by a draw that samples the texture while writing it,
//              and shown by a draw that samples it while it is bound; every pixel is compared with the CPU's. On an
//              Apple GPU both draws use framebuffer fetch, as PencilKit does there
//   PencilKit  three strokes in one live interaction of PencilKit's own renderer, driven as its live canvas does; each
//              frame lands in a texture of this program. The first stroke must be in every frame of the other two
// The last line of each part starts with PASS or FAIL; the exit status is the number of parts that failed.
#import <AppKit/AppKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <dlfcn.h>
#import <objc/message.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr NSUInteger width = 1600, height = 1200;

id<MTLTexture> make_texture(id<MTLDevice> device, MTLPixelFormat format)
{
    auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:width height:height mipmapped:NO];
    desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    desc.storageMode = MTLStorageModePrivate;
    return [device newTextureWithDescriptor:desc];
}

// The texels of a box, copied on the queue that draws them.
std::vector<uint8_t> read_box(id<MTLCommandQueue> queue, id<MTLTexture> texture, MTLRegion box, size_t texel)
{
    const size_t row = box.size.width * texel, bytes = row * box.size.height;
    auto buffer = [queue.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    auto commands = [queue commandBuffer];
    auto blit = [commands blitCommandEncoder];
    [blit copyFromTexture:texture sourceSlice:0 sourceLevel:0 sourceOrigin:box.origin sourceSize:box.size toBuffer:buffer
        destinationOffset:0 destinationBytesPerRow:row destinationBytesPerImage:bytes];
    [blit endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    const auto* data = static_cast<const uint8_t*>(buffer.contents);
    return {data, data + bytes};
}

NSString* const source = @R"(#include <metal_stdlib>
using namespace metal;
struct Kept { float4 kept [[color(0)]]; };
struct Painted { float paint [[color(1)]]; };
struct Shown { float4 picture [[color(2)]]; };
vertex float4 cover(uint i [[vertex_id]]) { return float4(i & 1 ? 1 : -1, i & 2 ? 1 : -1, 0, 1); }
static float4 over(float4 under, float ink) { return float4(under.rgb * (1 - ink), 1); }
fragment Painted paint_fs(constant float& ink [[buffer(0)]]) { return {ink}; }
#if FETCH // An Apple GPU keeps attachments in its tiles: it cannot sample them, and PencilKit fetches them there.
#define OWN float4 kept [[color(0)]], float paint [[color(1)]]
#define RESULT over(kept, paint)
#else
#define OWN float4 p [[position]], texture2d<float> kept [[texture(1)]], texture2d<float> paint [[texture(6)]]
#define RESULT over(kept.read(uint2(p.xy)), paint.read(uint2(p.xy)).r)
#endif
fragment Kept bake_fs(OWN) { return {RESULT}; }
fragment Shown show_fs(OWN) { return {RESULT}; })";

bool shaders(id<MTLDevice> device)
{
    NSError* error = nil;
    const bool fetch = [device supportsFamily:MTLGPUFamilyApple1];
    auto* options = [MTLCompileOptions new];
    options.preprocessorMacros = @{@"FETCH": fetch ? @1 : @0};
    auto library = [device newLibraryWithSource:source options:options error:&error];
    if (!library) {
        printf("FAIL shaders: %s\n", error.localizedDescription.UTF8String);
        return false;
    }
    const auto pipeline = [&](NSString* fragment) {
        auto* desc = [MTLRenderPipelineDescriptor new];
        desc.vertexFunction = [library newFunctionWithName:@"cover"];
        desc.fragmentFunction = [library newFunctionWithName:fragment];
        desc.colorAttachments[0].pixelFormat = desc.colorAttachments[2].pixelFormat = MTLPixelFormatBGRA8Unorm;
        desc.colorAttachments[1].pixelFormat = MTLPixelFormatR8Unorm;
        NSError* failure = nil;
        id<MTLRenderPipelineState> state = [device newRenderPipelineStateWithDescriptor:desc error:&failure];
        if (!state)
            printf("%s: %s\n", fragment.UTF8String, failure.localizedDescription.UTF8String);
        return state;
    };
    auto paint_state = pipeline(@"paint_fs"), bake_state = pipeline(@"bake_fs"), show_state = pipeline(@"show_fs");
    if (!paint_state || !bake_state || !show_state) {
        printf("FAIL shaders: no pipeline\n");
        return false;
    }
    auto queue = [device newCommandQueue];
    auto kept = make_texture(device, MTLPixelFormatBGRA8Unorm), paint = make_texture(device, MTLPixelFormatR8Unorm),
         picture = make_texture(device, MTLPixelFormatBGRA8Unorm);
    std::vector<uint8_t> page(width * height, 255); // every channel has the same value
    {
        auto commands = [queue commandBuffer];
        auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = kept;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(1, 1, 1, 1);
        [[commands renderCommandEncoderWithDescriptor:pass] endEncoding];
        [commands commit];
    }
    unsigned wrong_kept = 0, wrong_shown = 0, bad_frames = 0;
    for (unsigned stroke = 0; stroke < 24; ++stroke) {
        // Boxes at odd places overlap each other and cut the blocks that are compressed together.
        const MTLScissorRect box{13 + stroke * 57, 21 + stroke % 7 * 131, 173, 97}, all{0, 0, width, height};
        auto commands = [queue commandBuffer];
        auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        const std::array targets{kept, paint, picture};
        for (unsigned i = 0; i < targets.size(); ++i) {
            pass.colorAttachments[i].texture = targets[i];
            pass.colorAttachments[i].loadAction = i == 0 ? MTLLoadActionLoad : MTLLoadActionClear;
            pass.colorAttachments[i].storeAction = MTLStoreActionStore;
        }
        auto encoder = [commands renderCommandEncoderWithDescriptor:pass];
        if (!fetch) {
            [encoder setFragmentTexture:kept atIndex:1];
            [encoder setFragmentTexture:paint atIndex:6];
        }
        const auto draw = [&](id<MTLRenderPipelineState> state, MTLScissorRect scissor, float ink) {
            [encoder setRenderPipelineState:state];
            [encoder setScissorRect:scissor];
            [encoder setFragmentBytes:&ink length:sizeof(ink) atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
            if (!fetch)
                [encoder memoryBarrierWithScope:MTLBarrierScopeRenderTargets afterStages:MTLRenderStageFragment
                                   beforeStages:MTLRenderStageFragment];
        };
        draw(paint_state, box, 1.f / 3);
        draw(show_state, all, 0);
        draw(bake_state, box, 0);
        draw(paint_state, box, 0);
        [encoder endEncoding];
        [commands commit];
        for (NSUInteger y = box.y; y < box.y + box.height; ++y)
            for (NSUInteger x = box.x; x < box.x + box.width; ++x)
                page[y * width + x] = uint8_t(std::lround(page[y * width + x] * (2.0 / 3)));
        const auto compare = [&](id<MTLTexture> texture) {
            const auto texels = read_box(queue, texture, MTLRegionMake2D(0, 0, width, height), 4);
            unsigned wrong = 0;
            for (size_t i = 0; i < page.size(); ++i)
                wrong += std::abs(int(texels[i * 4]) - page[i]) > 2 || std::abs(int(texels[i * 4 + 2]) - page[i]) > 2;
            return wrong;
        };
        const unsigned shown = compare(picture), baked = compare(kept);
        bad_frames += shown || baked;
        wrong_shown = std::max(wrong_shown, shown);
        wrong_kept = std::max(wrong_kept, baked);
    }
    printf("%s shaders (%s): %u of 24 frames wrong; most wrong pixels: shown %u, kept %u\n", bad_frames ? "FAIL" : "PASS",
           fetch ? "framebuffer fetch" : "sampled attachments", bad_frames, wrong_shown, wrong_kept);
    return !bad_frames;
}

// PencilKit's own renderer. None of this is public: a missing name fails the part and says so.

struct PenPoint { // PKInputPoint, macOS 27.3
    CGPoint location;
    double force, azimuth, altitude, reserved0[3], timestamp;
    bool predicted;
    uint64_t update;
    double reserved1[2];
    bool reserved2;
    uint64_t reserved3, active_input, reserved4;
};
static_assert(sizeof(PenPoint) == 136);

struct Missing {
    const char* name;
};

template<class Result, class... Arguments>
Result call(id to, const char* name, Arguments... arguments)
{
    const SEL selector = sel_getUid(name);
    if (!to || ![to respondsToSelector:selector])
        throw Missing{name};
    return reinterpret_cast<Result (*)(id, SEL, Arguments...)>(objc_msgSend)(to, selector, arguments...);
}

} // namespace

@interface KeptStrokesFrames : NSObject
@property (nonatomic) id<MTLTexture> latest;
@property (nonatomic) unsigned count;
@end

@implementation KeptStrokesFrames {
    NSMutableArray<id<MTLTexture>>* _ring;
    unsigned _next;
}
- (id<MTLTexture>)nextTextureTargetForMetalRendererController:(id)controller
{
    if (!_ring) {
        _ring = [NSMutableArray new];
        const auto format = MTLPixelFormat(call<NSUInteger>(controller, "activePixelFormat"));
        for (int i = 0; i < 3; ++i)
            [_ring addObject:make_texture(call<id>(controller, "device"), format)];
    }
    return _ring[_next++ % 3];
}
- (void)metalRendererController:(id)__unused controller didCommitRenderingIntoTexture:(id<MTLTexture>)texture
{
    @synchronized(self) {
        self.latest = texture;
        ++self.count;
    }
}
@end

namespace {

// How many pixels of a box are not the color of its corner, which no stroke reaches.
unsigned inked(id<MTLCommandQueue> queue, id<MTLTexture> texture, MTLRegion box)
{
    const size_t texel = texture.pixelFormat == MTLPixelFormatRGBA16Float ? 8 : 4;
    const auto texels = read_box(queue, texture, box, texel);
    unsigned count = 0;
    for (size_t i = 0; i < texels.size(); i += texel)
        count += std::memcmp(&texels[i], texels.data(), texel) != 0;
    return count;
}

bool pencil_kit()
{
    void* kit = dlopen("/System/Library/Frameworks/PencilKit.framework/PencilKit", RTLD_NOW);
    const auto* zero = kit ? static_cast<const PenPoint*>(dlsym(kit, "PKInputPointZero")) : nullptr;
    if (!zero)
        throw Missing{"PencilKit"};
    const CGSize size = CGSizeMake(width, height);
    id config = call<id, bool>([NSClassFromString(@"PKMetalConfig") alloc], "initWithPrivateResourceHandler:", false);
    id controller = call<id, CGSize, CGSize, bool, NSInteger, bool, id>([NSClassFromString(@"PKController") alloc],
        "initWithPixelSize:actualSize:singleComponent:sixChannelBlendingMode:wantsExtendedDynamicRangeContent:metalConfig:",
        size, size, false, 0, false, config);
    id renderer = call<id>(controller, "rendererController"), input = call<id>(controller, "inputController");
    auto* frames = [KeptStrokesFrames new];
    call<void, id>(renderer, "setDelegate:", frames);
    call<void, CGColorRef>(renderer, "setBackgroundColor:", NSColor.whiteColor.CGColor);
    call<void>(renderer, "clearLiveBackBuffers");
    id drawing = [NSClassFromString(@"PKDrawing") new];
    call<void, id>(controller, "setLiveInteractionDrawing:", drawing);
    call<void>(controller, "didStartLiveInteraction");
    id<MTLCommandQueue> queue = call<id>(renderer, "commandQueue");
    id ink = call<id, NSString*, id, double>(NSClassFromString(@"PKInk"), "inkWithIdentifier:color:weight:",
                                              @"com.apple.ink.pen", NSColor.blackColor, 8.0);
    const auto first = MTLRegionMake2D(200, 200, 1000, 160);
    double now = CACurrentMediaTime();
    const auto render = [&](double wait) {
        now += 1. / 120;
        call<void, CGAffineTransform, double, double>(renderer, "renderWithTransform:inputScale:at:",
                                                      CGAffineTransformIdentity, 1.0, now);
        [NSRunLoop.mainRunLoop runUntilDate:[NSDate dateWithTimeIntervalSinceNow:wait]];
    };
    unsigned whole = 0, least = ~0u, seen = 0, gone = 0;
    for (unsigned stroke = 0; stroke < 3; ++stroke) {
        call<void, id, NSInteger>(input, "setupForInk:maximumSupportedContentVersion:", ink, 4);
        id line = call<id>(drawing, "newStroke");
        call<void, id>(line, "_setInk:", ink);
        call<void, uint32_t>(line, "_setRandomSeed:", 7 + stroke);
        call<void, CGAffineTransform>(renderer, "setStrokeTransform:", CGAffineTransformIdentity);
        call<void, bool>(renderer, "setCombineStrokesAllowed:", false);
        call<void, id, NSInteger, NSUInteger, double, dispatch_block_t>(input,
            "drawingBeganWithStroke:inputType:activeInputProperties:inputScale:start:", line, 1, 15, 1.0,
            ^{ call<void, id, bool>(renderer, "drawingBeganWithStroke:forPreview:", line, false); });
        for (unsigned i = 0; i < 60; ++i) {
            PenPoint point = *zero;
            point.location = CGPointMake(240 + i * 15., 280 + stroke * 300 + 50 * std::sin(i * .3));
            point.force = 1;
            point.azimuth = .5;
            point.altitude = 1;
            point.timestamp = now;
            point.active_input = 15;
            point.update = stroke * 100 + i;
            call<void, PenPoint>(input, "addPoint:", point);
            if (i)
                call<void, PenPoint>(renderer, "addInputPoint:", point);
            const unsigned before = frames.count;
            render(1. / 120);
            if (!stroke || frames.count == before)
                continue;
            const unsigned pixels = inked(queue, frames.latest, first);
            least = std::min(least, pixels);
            gone += pixels < whole * 9 / 10;
            ++seen;
        }
        __block bool finished = false;
        call<void, double, void (^)(id)>(input, "drawingEndedEstimatesTimeout:completion:", 0.1, ^(id) {
            call<void, id, dispatch_block_t>(renderer, "drawingEnded:finishStrokeBlock:", input, ^{ finished = true; });
        });
        for (unsigned i = 0; i < 300 && !finished; ++i)
            render(.01);
        if (!finished)
            throw Missing{"the end of a stroke"};
        if (!stroke)
            whole = frames.latest ? inked(queue, frames.latest, first) : 0;
    }
    const bool valid = whole > 1000 && seen > 60;
    printf("%s PencilKit: the first stroke has %u pixels; in the frames of the next two at least %u; gone in %u of %u frames\n",
           !valid || gone ? "FAIL" : "PASS", whole, least, gone, seen);
    return valid && !gone;
}

} // namespace

int main()
{
    setvbuf(stdout, nullptr, _IOLBF, 0);
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        printf("GPU: %s\n", device.name.UTF8String);
        int failed = !shaders(device);
        try {
            failed += !pencil_kit();
        } catch (const Missing& missing) {
            printf("FAIL PencilKit: this macOS has no %s\n", missing.name);
            ++failed;
        }
        return failed;
    }
}
