// SPDX-License-Identifier: MIT
// Writes pixel formats by a compute shader and by MetalPerformanceShaders and compares the bytes with the CPU's.
// README.md says what each row means. Runs on any Metal device; about ten seconds.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <QuartzCore/CAMetalLayer.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mach-o/dyld.h>
#include <spawn.h>
#include <sys/wait.h>
#include <vector>

extern char** environ;

// Metal's table of pixel formats, which MetalPerformanceShaders asks. Metal writes its own, shorter, structure.
struct FormatInfo {
    const char* name;
    uint64_t flags;
    uint64_t rest[14];
};
extern "C" FormatInfo MTLPixelFormatGetInfoForDevice(id device, MTLPixelFormat format);
constexpr uint64_t writableFlag = 2;

namespace {

using Pixel = std::array<double, 4>;
enum class Kind { unorm8, srgb8, unorm10, half, float11, shared9, xr, xrSrgb };
struct Format {
    const char* name;
    MTLPixelFormat format;
    unsigned bytes, channels;
    Kind kind;
    bool bgr;
};
// The formats whose answer was wrong, then formats that always worked: if those fail, the probe or the device is at fault.
constexpr Format formats[] = {
    {"R8Unorm_sRGB", MTLPixelFormatR8Unorm_sRGB, 1, 1, Kind::srgb8, false},
    {"RG8Unorm_sRGB", MTLPixelFormatRG8Unorm_sRGB, 2, 2, Kind::srgb8, false},
    {"RGBA8Unorm_sRGB", MTLPixelFormatRGBA8Unorm_sRGB, 4, 4, Kind::srgb8, false},
    {"BGRA8Unorm_sRGB", MTLPixelFormatBGRA8Unorm_sRGB, 4, 4, Kind::srgb8, true},
    {"RGB9E5Float", MTLPixelFormatRGB9E5Float, 4, 3, Kind::shared9, false},
    {"BGR10_XR", MTLPixelFormatBGR10_XR, 4, 3, Kind::xr, true},
    {"BGR10_XR_sRGB", MTLPixelFormatBGR10_XR_sRGB, 4, 3, Kind::xrSrgb, true},
    {"BGRA10_XR", MTLPixelFormatBGRA10_XR, 8, 4, Kind::xr, true},
    {"BGRA10_XR_sRGB", MTLPixelFormatBGRA10_XR_sRGB, 8, 4, Kind::xrSrgb, true},
    {"RGBA8Unorm", MTLPixelFormatRGBA8Unorm, 4, 4, Kind::unorm8, false},
    {"BGRA8Unorm", MTLPixelFormatBGRA8Unorm, 4, 4, Kind::unorm8, true},
    {"RGB10A2Unorm", MTLPixelFormatRGB10A2Unorm, 4, 4, Kind::unorm10, false},
    {"BGR10A2Unorm", MTLPixelFormatBGR10A2Unorm, 4, 4, Kind::unorm10, true},
    {"RG11B10Float", MTLPixelFormatRG11B10Float, 4, 3, Kind::float11, false},
    {"RGBA16Float", MTLPixelFormatRGBA16Float, 8, 4, Kind::half, false},
};
constexpr unsigned side = 64;

double encodeSrgb(double x)
{
    const double a = std::abs(x);
    return std::copysign(a <= 0.0031308 ? a * 12.92 : 1.055 * std::pow(a, 1 / 2.4) - 0.055, x);
}
double decodeSrgb(double x)
{
    const double a = std::abs(x);
    return std::copysign(a <= 0.04045 ? a / 12.92 : std::pow((a + 0.055) / 1.055, 2.4), x);
}
bool isXr(Kind kind) { return kind == Kind::xr || kind == Kind::xrSrgb; }
bool isSrgb(Kind kind) { return kind == Kind::srgb8 || kind == Kind::xrSrgb; }

// The stored code of each channel, in RGBA order. Float formats give the value itself.
Pixel codes(const Format& f, const uint8_t* p)
{
    uint64_t w = 0;
    std::memcpy(&w, p, f.bytes);
    Pixel c{};
    const auto small = [](uint32_t bits, unsigned mantissa) {
        const int exponent = int(bits >> mantissa);
        const double m = double(bits & ((1u << mantissa) - 1)) / (1u << mantissa);
        return exponent ? std::ldexp(1 + m, exponent - 15) : std::ldexp(m, -14);
    };
    switch (f.kind) {
    case Kind::unorm8:
    case Kind::srgb8:
        for (unsigned i = 0; i < f.channels; ++i) c[i] = double(w >> (8 * i) & 255);
        break;
    case Kind::unorm10:
        for (unsigned i = 0; i < 3; ++i) c[i] = double(w >> (10 * i) & 1023);
        c[3] = double(w >> 30 & 3);
        break;
    case Kind::xr:
    case Kind::xrSrgb:
        for (unsigned i = 0; i < f.channels; ++i) c[i] = double(w >> (f.bytes == 8 ? 16 * i + 6 : 10 * i) & 1023);
        break;
    case Kind::half:
        for (unsigned i = 0; i < 4; ++i) {
            const auto bits = uint16_t(w >> (16 * i));
            c[i] = bits & 0x8000 ? -small(bits & 0x7fff, 10) : small(bits, 10);
        }
        break;
    case Kind::float11:
        c = {small(w & 2047, 6), small(w >> 11 & 2047, 6), small(w >> 22 & 1023, 5), 0};
        break;
    case Kind::shared9:
        for (unsigned i = 0; i < 3; ++i) c[i] = std::ldexp(double(w >> (9 * i) & 511), int(w >> 27 & 31) - 24);
        break;
    }
    if (f.bgr)
        std::swap(c[0], c[2]);
    return c;
}

// The code a linear value is stored as.
double wanted(const Format& f, unsigned channel, double v)
{
    const double coded = isSrgb(f.kind) && channel < 3 ? encodeSrgb(v) : v;
    switch (f.kind) {
    case Kind::unorm8:
    case Kind::srgb8: return std::round(std::clamp(coded, 0., 1.) * 255);
    case Kind::unorm10: return std::round(std::clamp(coded, 0., 1.) * (channel == 3 ? 3 : 1023));
    case Kind::xr:
    case Kind::xrSrgb: return std::round(std::clamp(coded * 510 + 384, 0., 1023.));
    case Kind::half: return v;
    case Kind::float11:
    case Kind::shared9: return std::max(v, 0.);
    }
    return 0;
}

double light(const Format& f, unsigned channel, double code)
{
    double v = code;
    switch (f.kind) {
    case Kind::unorm8:
    case Kind::srgb8: v = code / 255; break;
    case Kind::unorm10: v = code / (channel == 3 ? 3 : 1023); break;
    case Kind::xr:
    case Kind::xrSrgb: v = (code - 384) / 510; break;
    default: break;
    }
    return isSrgb(f.kind) && channel < 3 ? decodeSrgb(v) : v;
}

// How far a stored code may be from the CPU's. An sRGB encoder and a conversion to a code may each round to the neighbour.
double slack(const Format& f, double brightest)
{
    switch (f.kind) {
    case Kind::half: return std::max(brightest / 1024, 1e-6);
    case Kind::float11: return std::max(brightest / 32, 1e-4);
    case Kind::shared9: return std::max(brightest / 256, 1e-4);
    default: return 1.01;
    }
}

// What the shader writes: every 8-bit sRGB code's light in red, other slopes in green and blue, and alpha of its own.
// The extended-range formats get light below zero and above one.
Pixel pattern(const Format& f, unsigned x, unsigned y)
{
    const double u = double((y * side + x) % 256) / 255, v = double(y) / (side - 1);
    Pixel p{decodeSrgb(u), v, 1 - u * v, 0.25 + 0.5 * u};
    if (isXr(f.kind))
        for (unsigned i = 0; i < 3; ++i) p[i] = p[i] * 1.9 - 0.4;
    return p;
}

NSString* const source = @R"(#include <metal_stdlib>
using namespace metal;
kernel void store(texture2d<float, access::write> t [[texture(0)]], device const float4* p [[buffer(0)]], uint2 at [[thread_position_in_grid]])
{ t.write(p[at.y * t.get_width() + at.x], at); }
kernel void store_half(texture2d<half, access::write> t [[texture(0)]], device const float4* p [[buffer(0)]], uint2 at [[thread_position_in_grid]])
{ t.write(half4(p[at.y * t.get_width() + at.x]), at); })";

struct Bench {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
};

id<MTLTexture> make(const Bench& b, MTLPixelFormat format, MTLStorageMode storage = MTLStorageModePrivate)
{
    auto* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:side height:side mipmapped:NO];
    d.storageMode = storage;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    return [b.device newTextureWithDescriptor:d];
}

bool done(id<MTLCommandBuffer> commands, const char* what)
{
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status == MTLCommandBufferStatusCompleted)
        return true;
    printf("  %s: command buffer error: %s\n", what, commands.error.localizedDescription.UTF8String ?: "unknown");
    return false;
}

bool store(const Bench& b, id<MTLTexture> target, const std::vector<Pixel>& pixels, NSString* name)
{
    std::vector<float> flat;
    for (const auto& p : pixels)
        for (double v : p) flat.push_back(float(v));
    NSError* error = nil;
    auto pipeline = [b.device newComputePipelineStateWithFunction:[b.library newFunctionWithName:name] error:&error];
    if (!pipeline) {
        printf("  no pipeline: %s\n", error.localizedDescription.UTF8String);
        return false;
    }
    auto buffer = [b.device newBufferWithBytes:flat.data() length:flat.size() * 4 options:MTLResourceStorageModeShared];
    auto commands = [b.queue commandBuffer];
    auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setTexture:target atIndex:0];
    [encoder setBuffer:buffer offset:0 atIndex:0];
    [encoder dispatchThreads:MTLSizeMake(side, side, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [encoder endEncoding];
    return done(commands, "shader store");
}

// The stored codes, copied as bytes by a blit.
std::vector<Pixel> load(const Bench& b, const Format& f, id<MTLTexture> texture)
{
    const NSUInteger row = side * 8;
    auto buffer = [b.device newBufferWithLength:row * side options:MTLResourceStorageModeShared];
    auto commands = [b.queue commandBuffer];
    auto encoder = [commands blitCommandEncoder];
    [encoder copyFromTexture:texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                  sourceSize:MTLSizeMake(side, side, 1) toBuffer:buffer destinationOffset:0
      destinationBytesPerRow:row destinationBytesPerImage:row * side];
    [encoder endEncoding];
    if (!done(commands, "copy to a buffer"))
        return {};
    std::vector<Pixel> result;
    for (unsigned y = 0; y < side; ++y)
        for (unsigned x = 0; x < side; ++x)
            result.push_back(codes(f, static_cast<const uint8_t*>(buffer.contents) + y * row + x * f.bytes));
    return result;
}

bool compare(const Format& f, const char* what, const std::vector<Pixel>& got, const std::vector<Pixel>& linear, double extra)
{
    if (got.size() != linear.size())
        return false;
    double worst = 0;
    unsigned bad = 0, first = 0, channel = 0;
    for (unsigned i = 0; i < got.size(); ++i) {
        const double brightest = std::max({std::abs(linear[i][0]), std::abs(linear[i][1]), std::abs(linear[i][2])});
        for (unsigned c = 0; c < f.channels; ++c) {
            const double off = std::abs(got[i][c] - wanted(f, c, linear[i][c]));
            worst = std::max(worst, off);
            // `extra`: light of a filter whose weights are not ours to know; near black one sRGB code is little light.
            if (off > slack(f, brightest) && std::abs(light(f, c, got[i][c]) - light(f, c, wanted(f, c, linear[i][c]))) > extra && !bad++) {
                first = i;
                channel = c;
            }
        }
    }
    if (bad) {
        // The mistake this probe is for: the light itself in the texel, with no encoding.
        unsigned raw = 0;
        Format plain = f;
        plain.kind = f.kind == Kind::srgb8 ? Kind::unorm8 : Kind::xr;
        if (isSrgb(f.kind))
            for (unsigned i = 0; i < got.size(); ++i)
                raw += std::abs(got[i][0] - wanted(plain, 0, linear[i][0])) <= 1.01;
        printf("  %s: %u channels wrong, worst %.4g; first at %u,%u channel %u: %.5g, CPU %.5g%s\n", what, bad, worst, first % side,
               first / side, channel, got[first][channel], wanted(f, channel, linear[first][channel]),
               isSrgb(f.kind) && raw == got.size() ? " (stored without the sRGB encoding)" : "");
        return false;
    }
    printf("  %s: ok, worst %.4g\n", what, worst);
    return true;
}

// A Gaussian blur of a picture whose edge is repeated.
std::vector<Pixel> blurred(const std::vector<Pixel>& in, double sigma)
{
    const int radius = int(std::ceil(4 * sigma));
    std::vector<double> weight(2 * radius + 1);
    double sum = 0;
    for (int i = -radius; i <= radius; ++i) sum += weight[i + radius] = std::exp(-0.5 * i * i / (sigma * sigma));
    std::vector<Pixel> middle(in.size()), out(in.size());
    for (int pass = 0; pass < 2; ++pass)
        for (int y = 0; y < int(side); ++y)
            for (int x = 0; x < int(side); ++x)
                for (int i = -radius; i <= radius; ++i) {
                    const int sx = pass ? x : std::clamp(x + i, 0, int(side) - 1), sy = pass ? std::clamp(y + i, 0, int(side) - 1) : y;
                    for (unsigned c = 0; c < 4; ++c)
                        (pass ? out : middle)[y * side + x][c] += (pass ? middle : in)[sy * side + sx][c] * weight[i + radius] / sum;
                }
    return out;
}

// As Chess: a texture of the format blurred into another one of it. The CPU starts from the source's stored codes.
bool blur(const Bench& b, const Format& f, id<MTLTexture> target, const char* what)
{
    std::vector<Pixel> smooth;
    for (unsigned y = 0; y < side; ++y)
        for (unsigned x = 0; x < side; ++x) {
            const double u = 0.5 + 0.45 * std::sin(x * 0.2), v = 0.5 + 0.45 * std::cos(y * 0.15);
            smooth.push_back({u, v, u * v, 0.5 + 0.5 * v});
        }
    auto input = make(b, f.format);
    if (!input || !target || !store(b, input, smooth, @"store"))
        return false;
    auto before = load(b, f, input);
    if (before.empty())
        return false;
    for (auto& p : before)
        for (unsigned c = 0; c < 4; ++c) p[c] = c < f.channels ? light(f, c, p[c]) : c == 3 ? 1 : 0;
    auto* filter = [[MPSImageGaussianBlur alloc] initWithDevice:b.device sigma:2];
    filter.edgeMode = MPSImageEdgeModeClamp;
    auto commands = [b.queue commandBuffer];
    [filter encodeToCommandBuffer:commands sourceTexture:input destinationTexture:target];
    return done(commands, what) && compare(f, what, load(b, f, target), blurred(before, 2), 0.012);
}

int child(const Format& f)
{
    Bench b{MTLCreateSystemDefaultDevice(), nil, nil};
    b.queue = [b.device newCommandQueue];
    NSError* error = nil;
    b.library = [b.device newLibraryWithSource:source options:nil error:&error];
    if (!b.library) {
        printf("  no library: %s\n", error.localizedDescription.UTF8String ?: "no device");
        return 1;
    }
    bool good = true;
    const bool writable = MTLPixelFormatGetInfoForDevice(b.device, f.format).flags & writableFlag;
    printf("  Metal's table: %s\n", writable ? "writable" : "NOT WRITABLE");
    good &= writable;

    std::vector<Pixel> linear;
    for (unsigned y = 0; y < side; ++y)
        for (unsigned x = 0; x < side; ++x) linear.push_back(pattern(f, x, y));
    const auto stores = [&](id<MTLTexture> target, NSString* kernel, const char* what) {
        if (!target) {
            printf("  %s: no texture\n", what);
            return false;
        }
        return store(b, target, linear, kernel) && compare(f, what, load(b, f, target), linear, 0);
    };
    good &= stores(make(b, f.format), @"store", "shader, private");
    good &= stores(make(b, f.format, MTLStorageModeShared), @"store", "shader, shared");
    // A half holds 11 bits of light, less than an extended-range code takes.
    if (!isXr(f.kind))
        good &= stores(make(b, f.format), @"store_half", "shader, half");
    good &= blur(b, f, make(b, f.format), "MPS blur, private");

    const bool window = f.format == MTLPixelFormatBGRA8Unorm_sRGB || f.format == MTLPixelFormatBGRA8Unorm ||
                        f.format == MTLPixelFormatRGBA16Float || f.format == MTLPixelFormatBGR10A2Unorm || isXr(f.kind);
    if (window) {
        auto* layer = [CAMetalLayer layer];
        layer.device = b.device;
        layer.pixelFormat = f.format;
        layer.framebufferOnly = NO;
        layer.drawableSize = CGSizeMake(side, side);
        if (id<CAMetalDrawable> drawable = [layer nextDrawable]) {
            good &= stores(drawable.texture, @"store", "shader, window picture");
            good &= blur(b, f, drawable.texture, "MPS blur, window picture");
        } else {
            printf("  window picture: SKIP, the layer gives none\n");
        }
    }
    return good ? 0 : 1;
}

} // namespace

int main(int argc, char** argv)
{
    @autoreleasepool {
        setvbuf(stdout, nullptr, _IOLBF, 0);
        if (argc == 3 && !strcmp(argv[1], "--format")) {
            for (const auto& f : formats)
                if (!strcmp(f.name, argv[2]))
                    return child(f);
            return 2;
        }
        auto device = MTLCreateSystemDefaultDevice();
        printf("device: %s (%s)\n", device.name.UTF8String ?: "none", object_getClassName(device));
        char path[4096];
        uint32_t size = sizeof path;
        if (!device || _NSGetExecutablePath(path, &size))
            return 2;
        unsigned failed = 0;
        for (const auto& f : formats) {
            // A child for each format: an assertion of MetalPerformanceShaders stops only its own.
            printf("%s\n", f.name);
            fflush(stdout);
            char* arguments[] = {path, const_cast<char*>("--format"), const_cast<char*>(f.name), nullptr};
            pid_t pid = 0;
            int status = 0;
            const bool ran = !posix_spawn(&pid, path, nullptr, nullptr, arguments, environ) && waitpid(pid, &status, 0) == pid;
            const bool ok = ran && WIFEXITED(status) && !WEXITSTATUS(status);
            if (ran && WIFSIGNALED(status))
                printf("  stopped by signal %d\n", WTERMSIG(status));
            printf("%s %s\n", ok ? "PASS" : "FAIL", f.name);
            failed += !ok;
        }
        printf("formatwrites: %zu formats, %u failed: %s\n", std::size(formats), failed, failed ? "FAIL" : "PASS");
        return failed != 0;
    }
}
