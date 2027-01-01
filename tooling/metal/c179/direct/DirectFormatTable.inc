/* SPDX-License-Identifier: MIT */

// What Metal tells frameworks about a pixel format on this device. MTLPixelFormatGetInfoForDevice answers whether a
// format can be sampled, filtered, written by shaders, drawn into, blended and resolved. MetalPerformanceShaders, Core
// Image, Core Animation, MetalKit and others ask it. It has no method of the device for that: it derives the answer
// from supportsFamily: (and a few supports... answers), and it knows the following only of Apple1:
//   - shader writes to the 8-bit sRGB formats and RGB9E5Float ("Destination ... texture format 81 must be writable",
//     an assertion of MPS, ended Chess: it blurs a BGRA8Unorm_sRGB reflection into another);
//   - that R8Unorm_sRGB, RG8Unorm_sRGB, the 16-bit packed, the extended-range, PVRTC, EAC and ETC2 formats exist.
// The driver does all of it, but the device answers Apple1 and Apple4 NO (supportsFamily: says why: Maps and Core
// Animation would choose tile shaders and a slower blur). So the format table alone is answered as of an Apple1 and
// Apple4 GPU. Apple4 is there because without Mac1's rows only it has the resolve of the 16-bit normalized formats.
//
// The questions are told apart by their place in Metal's code. When the device opens, a reader object of our own walks
// the formats of our catalogue through the same function and notes the return address of each Apple1 and Apple4
// question (495 on macOS 27.2, 50 microseconds). No other caller of supportsFamily: returns to one of them. Video
// formats are left out: no shader of ours stores to them, and Metal's table would say so of the 4:4:4 ones.

// Metal writes its own, shorter, structure; the rest stays untouched.
struct DirectPixelFormatInfo {
    const char* name;
    uint64_t flags;
    uint64_t rest[14];
};
extern "C" DirectPixelFormatInfo MTLPixelFormatGetInfoForDevice(id device, MTLPixelFormat format) __attribute__((weak_import));

static bool directFormatTableFamily(MTLGPUFamily family)
{
    return family == MTLGPUFamilyApple1 || family == MTLGPUFamilyApple4;
}

// Return addresses, sorted. Filled before the device is handed out and never changed afterwards.
static std::vector<uintptr_t>& directFormatTableCallers()
{
    static auto& callers = *new std::vector<uintptr_t>;
    return callers;
}

static uintptr_t directCallerAddress(void* address)
{
    return reinterpret_cast<uintptr_t>(ptrauth_strip(address, ptrauth_key_return_address));
}

static bool directFormatTableAsks(void* caller)
{
    return std::ranges::binary_search(directFormatTableCallers(), directCallerAddress(caller));
}

@interface NAMDirectFormatTableReader : NSObject {
@public
    id<MTLDevice> device;
    std::vector<uintptr_t> callers;
}
@end

@implementation NAMDirectFormatTableReader
- (BOOL)supportsFamily:(MTLGPUFamily)family
{
    if (!directFormatTableFamily(family))
        return [device supportsFamily:family];
    callers.push_back(directCallerAddress(__builtin_return_address(0)));
    return YES;
}
- (BOOL)respondsToSelector:(SEL)selector { return [super respondsToSelector:selector] || [device respondsToSelector:selector]; }
- (id)forwardingTargetForSelector:(SEL)selector { (void)selector; return device; }
@end

static void directLearnFormatTableCallers(id<MTLDevice> device)
{
    if (!&MTLPixelFormatGetInfoForDevice)
        return;
    auto* reader = [NAMDirectFormatTableReader new];
    reader->device = device;
    for (const auto& row : tex::format_table)
        if (row.numeric != tex::Numeric::Video)
            (void)MTLPixelFormatGetInfoForDevice(reader, MTLPixelFormat(row.metal));
    std::ranges::sort(reader->callers);
    const auto repeated = std::ranges::unique(reader->callers);
    reader->callers.erase(repeated.begin(), repeated.end());
    directFormatTableCallers() = std::move(reader->callers);
}
