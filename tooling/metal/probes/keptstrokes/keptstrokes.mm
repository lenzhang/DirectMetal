/* SPDX-License-Identifier: MIT */
// Do earlier pen strokes stay on the screen while the next one is written (GitHub #44, W-571)? No pen, no window.
//   keptstrokes [--bundle DRIVER.bundle] [--fetch yes|no] [shaders] [0] [2] [3]      (without a part: all four)
//   shaders    24 boxes, each baked into a compressed texture by a draw that samples the texture while writing it,
//              and shown by a draw that samples it while it is bound; every pixel is compared with the CPU's. On an
//              Apple GPU both draws use framebuffer fetch, as PencilKit does there
//   0, 2, 3    three strokes in one live interaction of PencilKit's own renderer, driven as its live canvas does, in
//              that blending mode. 0 is a plain PKCanvasView's; 2 is the drawing in a note: an add and a multiply layer
//              over the page; 3 is the same for transparent layers. Each frame lands in textures of this program. The
//              first stroke must be in every frame of the other two, and the page under the layers must stay white
//   --bundle   this process takes its GPU driver from that bundle, which need not be installed; PencilKit does too.
//              The program stops if another driver's code is loaded instead
//   --fetch    what PencilKit, and nobody else, is told when it asks for framebuffer fetch (supportsFamily:Apple1)
// The last line of each part starts with PASS or FAIL; the exit status is the number of parts that failed.
#import <AppKit/AppKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <dlfcn.h>
#import <mach-o/dyld.h>
#import <objc/message.h>
#import <objc/runtime.h>
#import <ptrauth.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr NSUInteger width = 1600, height = 1200;

// IOGPU opens a driver with +[NSBundle bundleWithPath:] and asks its principal class for the device.
NSString* driver;
id (*bundle_with_path)(id, SEL, NSString*);

id bundle_or_driver(id self, SEL selector, NSString* path)
{
    const bool ours = [path.lastPathComponent isEqual:driver.lastPathComponent];
    return bundle_with_path(self, selector, ours ? driver : path);
}

// Before the first Metal call. Every driver image of the process must then be the chosen bundle's.
bool take_driver(const char* path)
{
    char real[PATH_MAX];
    if (!realpath(path, real)) {
        printf("FAIL driver: no bundle at %s\n", path);
        return false;
    }
    driver = @(real);
    Method method = class_getClassMethod(NSBundle.class, @selector(bundleWithPath:));
    bundle_with_path = reinterpret_cast<decltype(bundle_with_path)>(method_getImplementation(method));
    class_replaceMethod(object_getClass(NSBundle.class), @selector(bundleWithPath:), IMP(bundle_or_driver), method_getTypeEncoding(method));
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    const std::string name = driver.lastPathComponent.UTF8String, inside = std::string(real) + "/";
    unsigned mine = 0, others = 0;
    for (uint32_t i = 0; i < _dyld_image_count(); ++i) {
        const std::string image = _dyld_get_image_name(i);
        if (image.find("/" + name + "/") == std::string::npos)
            continue;
        const bool right = image.compare(0, inside.size(), inside) == 0;
        (right ? mine : others)++;
        printf("driver image: %s\n", image.c_str());
    }
    if (device && mine && !others)
        return true;
    printf("FAIL driver: this process does not run on %s\n", real);
    return false;
}

bool fetch_answer;
BOOL (*supports_family)(id, SEL, NSInteger);

BOOL answer_pencil_kit(id self, SEL selector, NSInteger family)
{
    Dl_info caller{};
    if (family == MTLGPUFamilyApple1 &&
        dladdr(ptrauth_strip(__builtin_return_address(0), ptrauth_key_return_address), &caller) && caller.dli_fname &&
        strstr(caller.dli_fname, "/PencilKit.framework/"))
        return fetch_answer;
    return supports_family(self, selector, family);
}

void tell_pencil_kit(id<MTLDevice> device, bool answer)
{
    fetch_answer = answer;
    Method method = class_getInstanceMethod(object_getClass(device), @selector(supportsFamily:));
    supports_family = reinterpret_cast<decltype(supports_family)>(method_getImplementation(method));
    class_replaceMethod(object_getClass(device), @selector(supportsFamily:), IMP(answer_pencil_kit), method_getTypeEncoding(method));
}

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

// A layer whose drawables are textures of this program: nothing waits for a display.
@interface KeptStrokesLayer : CAMetalLayer
@property (atomic) id<MTLTexture> shown;
@property (atomic) unsigned count;
@end

@interface KeptStrokesDrawable : NSObject <CAMetalDrawable>
- (instancetype)initWithLayer:(KeptStrokesLayer*)layer texture:(id<MTLTexture>)texture;
@end

@implementation KeptStrokesDrawable {
    NSMutableArray<MTLDrawablePresentedHandler>* _handlers;
}
@synthesize layer = _layer, texture = _texture, presentedTime = _presentedTime, drawableID = _drawableID;
- (instancetype)initWithLayer:(KeptStrokesLayer*)layer texture:(id<MTLTexture>)texture
{
    if ((self = [super init])) {
        _layer = layer;
        _texture = texture;
    }
    return self;
}
- (void)present // after its command buffer was committed
{
    auto* layer = (KeptStrokesLayer*)_layer;
    layer.shown = _texture;
    ++layer.count;
    NSArray<MTLDrawablePresentedHandler>* handlers;
    @synchronized(self) {
        _presentedTime = CACurrentMediaTime();
        handlers = _handlers;
        _handlers = nil;
    }
    for (MTLDrawablePresentedHandler handler in handlers)
        handler(self);
}
- (void)presentAtTime:(CFTimeInterval)__unused time { [self present]; }
- (void)presentAfterMinimumDuration:(CFTimeInterval)__unused duration { [self present]; }
- (void)addPresentedHandler:(MTLDrawablePresentedHandler)handler
{
    @synchronized(self) {
        if (!_handlers)
            _handlers = [NSMutableArray new];
        [_handlers addObject:handler];
    }
}
- (void)addPresentScheduledHandler:(MTLDrawablePresentedHandler)handler { [self addPresentedHandler:handler]; } // Metal's own
@end

@implementation KeptStrokesLayer {
    NSMutableArray<id<MTLTexture>>* _ring;
    unsigned _next;
}
- (id<CAMetalDrawable>)nextDrawable
{
    @synchronized(self) {
        if (!_ring) {
            _ring = [NSMutableArray new];
            for (int i = 0; i < 4; ++i)
                [_ring addObject:make_texture(self.device, self.pixelFormat)];
        }
        return [[KeptStrokesDrawable alloc] initWithLayer:self texture:_ring[_next++ % 4]];
    }
}
@end

namespace {

struct Box {
    unsigned ink = 0;              // pixels that are not the color of the corner, which no stroke reaches
    std::array<double, 4> empty{}; // that color: red, green, blue, alpha
};

Box look(id<MTLCommandQueue> queue, id<MTLTexture> texture, MTLRegion region)
{
    Box box;
    const bool half = texture.pixelFormat == MTLPixelFormatRGBA16Float;
    const size_t texel = half ? 8 : 4;
    const auto texels = read_box(queue, texture, region, texel);
    for (size_t i = 0; i < texels.size(); i += texel)
        box.ink += std::memcmp(&texels[i], texels.data(), texel) != 0;
    for (int i = 0; i < 4; ++i) {
        _Float16 value;
        std::memcpy(&value, &texels[half ? i * 2 : 0], sizeof value);
        box.empty[i] = half ? double(value) : texels[i == 3 ? 3 : 2 - i] / 255.0;
    }
    return box;
}

bool pencil_kit(int mode)
{
    void* kit = dlopen("/System/Library/Frameworks/PencilKit.framework/PencilKit", RTLD_NOW);
    const auto* zero = kit ? static_cast<const PenPoint*>(dlsym(kit, "PKInputPointZero")) : nullptr;
    if (!zero)
        throw Missing{"PencilKit"};
    const CGSize size = CGSizeMake(width, height);
    id config = call<id, bool>([NSClassFromString(@"PKMetalConfig") alloc], "initWithPrivateResourceHandler:", false);
    id controller = call<id, CGSize, CGSize, bool, NSInteger, bool, id>([NSClassFromString(@"PKController") alloc],
        "initWithPixelSize:actualSize:singleComponent:sixChannelBlendingMode:wantsExtendedDynamicRangeContent:metalConfig:",
        size, size, false, mode, false, config);
    id renderer = call<id>(controller, "rendererController"), input = call<id>(controller, "inputController");
    const auto format = MTLPixelFormat(call<NSUInteger>(renderer, mode ? "sixChannelMetalLayerPixelFormat" : "activePixelFormat"));
    if (format != MTLPixelFormatBGRA8Unorm && format != MTLPixelFormatBGRA8Unorm_sRGB && format != MTLPixelFormatRGBA16Float)
        throw Missing{"layer of a format this program reads"};
    auto* add = [KeptStrokesLayer layer];
    auto* multiply = mode ? [KeptStrokesLayer layer] : nil;
    for (KeptStrokesLayer* layer : {add, multiply}) {
        layer.device = call<id>(config, "device");
        layer.pixelFormat = format;
        layer.drawableSize = size;
    }
    call<void, id>(renderer, "setPresentationLayer:", add);
    if (mode)
        call<void, id>(renderer, "setMultiplyPresentationLayer:", multiply);
    call<void, CGColorRef>(renderer, "setBackgroundColor:", (mode ? NSColor.clearColor : NSColor.whiteColor).CGColor);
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
    // The first stroke's pixels in the newest frame, and how bright a white page under the layers is where nothing is written.
    const auto ink_now = [&](double& page) {
        if (!add.shown || (mode && !multiply.shown))
            return 0u;
        const Box a = look(queue, add.shown, first), m = mode ? look(queue, multiply.shown, first) : Box{};
        for (int i = 0; i < 3; ++i) {
            const double color = mode == 0 ? a.empty[i] : mode == 2 ? m.empty[i] + a.empty[i] : 1 - m.empty[3] + m.empty[i] + a.empty[i];
            page = std::min(page, color);
        }
        return std::max(a.ink, m.ink);
    };
    unsigned whole = 0, least = ~0u, seen = 0, gone = 0;
    double page = 1;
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
            const unsigned before = add.count;
            render(1. / 120);
            for (int wait = 0; wait < 25 && add.count == before; ++wait)
                [NSRunLoop.mainRunLoop runUntilDate:[NSDate dateWithTimeIntervalSinceNow:.01]];
            if (add.count == before)
                continue;
            const unsigned pixels = ink_now(page);
            if (!stroke) {
                whole = std::max(whole, pixels);
                continue;
            }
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
    }
    const bool valid = whole > 1000 && seen > 60, good = valid && !gone && page > .95;
    printf("%s PencilKit mode %d: the first stroke has %u pixels; in the frames of the next two at least %u; gone in %u of %u "
           "frames; a white page is %.0f%% bright\n", good ? "PASS" : "FAIL", mode, whole, least, gone, seen, page * 100);
    return good;
}

} // namespace

int main(int argc, char** argv)
{
    setvbuf(stdout, nullptr, _IOLBF, 0);
    @autoreleasepool {
        const char *bundle = nullptr, *fetch = nullptr;
        std::vector<std::string> parts;
        for (int i = 1; i < argc; ++i) {
            const std::string word = argv[i];
            const bool option = word == "--bundle" || word == "--fetch";
            if (option && i + 1 < argc)
                (word == "--bundle" ? bundle : fetch) = argv[++i];
            else if (word == "shaders" || word == "0" || word == "2" || word == "3")
                parts.push_back(word);
            else
                parts.assign(1, "?");
        }
        if ((fetch && strcmp(fetch, "yes") && strcmp(fetch, "no")) || (!parts.empty() && parts[0] == "?")) {
            fprintf(stderr, "usage: keptstrokes [--bundle DRIVER.bundle] [--fetch yes|no] [shaders] [0] [2] [3]\n");
            return 64;
        }
        if (bundle && !take_driver(bundle))
            return 65;
        auto device = MTLCreateSystemDefaultDevice();
        if (!device) {
            printf("FAIL driver: no Metal device\n");
            return 65;
        }
        printf("GPU: %s; framebuffer fetch: %s%s\n", device.name.UTF8String, [device supportsFamily:MTLGPUFamilyApple1] ? "yes" : "no",
               !fetch ? "" : *fetch == 'y' ? ", PencilKit is told yes" : ", PencilKit is told no");
        if (fetch)
            tell_pencil_kit(device, *fetch == 'y');
        if (parts.empty())
            parts = {"shaders", "0", "2", "3"};
        int failed = 0;
        for (const auto& part : parts) {
            try {
                failed += !(part == "shaders" ? shaders(device) : pencil_kit(part[0] - '0'));
            } catch (const Missing& missing) {
                printf("FAIL PencilKit: not found in this macOS: %s\n", missing.name);
                ++failed;
            }
        }
        return failed;
    }
}
