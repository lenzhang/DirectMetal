/* SPDX-License-Identifier: MIT */

// What Metal tells frameworks about a pixel format on this device. MTLPixelFormatGetInfoForDevice answers whether a
// format can be sampled, filtered, written by shaders, drawn into, blended and resolved. MetalPerformanceShaders, Core
// Image, Core Animation, MetalKit and others ask it. It has no method of the device for that: it derives the answer
// from supportsFamily: (and a few supports... answers). Apple1, which the device answers YES, gives it shader writes to
// the 8-bit sRGB formats and RGB9E5Float (MPS blurs a BGRA8Unorm_sRGB reflection of Chess into another) and the
// R8Unorm_sRGB, RG8Unorm_sRGB, 16-bit packed, extended-range, PVRTC, EAC and ETC2 formats. But with Apple1 it no longer
// reads Mac1's rows, and then only Apple4 has the resolve of the 16-bit normalized formats. The driver does it, and the
// device answers Apple4 NO (supportsFamily: says why). So the format table alone is answered as of an Apple4 GPU. And
// Apple1 alone would give it formats that the driver does not have (video formats with HDR transfer functions or 12 bits)
// and shader writes to video formats, which it does not do: for those the table hears NO.
//
// The questions are told apart by their place in Metal's code. When the device opens, a reader object of our own walks
// the format codes through the same function and notes the return address of each question. No other caller of
// supportsFamily: returns to one of them.

// Metal writes its own, shorter, structure; the rest stays untouched.
struct DirectPixelFormatInfo {
    const char* name;
    uint64_t flags;
    uint64_t rest[14];
};
extern "C" DirectPixelFormatInfo MTLPixelFormatGetInfoForDevice(id device, MTLPixelFormat format) __attribute__((weak_import));

constexpr uint32_t directFormatCodes = 700;   // past macOS 27.3's last

// Return addresses, sorted. Filled before the device is handed out and never changed afterwards.
struct DirectFormatTableCallers {
    std::vector<uintptr_t> ours;     // Apple4, asked for a format of ours
    std::vector<uintptr_t> others;   // Apple1, asked for none of ours
};
static DirectFormatTableCallers& directFormatTableCallers()
{
    static auto& callers = *new DirectFormatTableCallers;
    return callers;
}

static uintptr_t directCallerAddress(void* address)
{
    return reinterpret_cast<uintptr_t>(ptrauth_strip(address, ptrauth_key_return_address));
}

// The answer to the format table, if it is the one that asks and hears another than everybody.
static std::optional<bool> directFormatTableAnswer(MTLGPUFamily family, void* caller)
{
    const auto asks = [&](const std::vector<uintptr_t>& callers) {
        return std::ranges::binary_search(callers, directCallerAddress(caller));
    };
    if (family == MTLGPUFamilyApple4 && asks(directFormatTableCallers().ours))
        return true;
    if (family == MTLGPUFamilyApple1 && asks(directFormatTableCallers().others))
        return false;
    return std::nullopt;
}

@interface NAMDirectFormatTableReader : NSObject {
@public
    id<MTLDevice> device;
    std::vector<uintptr_t> apple1, apple4;
}
@end

@implementation NAMDirectFormatTableReader
- (BOOL)supportsFamily:(MTLGPUFamily)family
{
    if (family != MTLGPUFamilyApple1 && family != MTLGPUFamilyApple4)
        return [device supportsFamily:family];
    (family == MTLGPUFamilyApple1 ? apple1 : apple4).push_back(directCallerAddress(__builtin_return_address(0)));
    return YES;
}
- (BOOL)respondsToSelector:(SEL)selector { return [super respondsToSelector:selector] || [device respondsToSelector:selector]; }
- (id)forwardingTargetForSelector:(SEL)selector { (void)selector; return device; }
@end

static void directLearnFormatTableCallers(id<MTLDevice> device)
{
    if (!&MTLPixelFormatGetInfoForDevice)
        return;
    const auto walk = [&](auto&& wanted) {
        auto* reader = [NAMDirectFormatTableReader new];
        reader->device = device;
        for (uint32_t code = 1; code < directFormatCodes; ++code)
            if (wanted(code))
                (void)MTLPixelFormatGetInfoForDevice(reader, MTLPixelFormat(code));
        for (auto* list : {&reader->apple1, &reader->apple4}) {
            std::ranges::sort(*list);
            const auto repeated = std::ranges::unique(*list);
            list->erase(repeated.begin(), repeated.end());
        }
        return reader;
    };
    std::array<bool, directFormatCodes> ours{};
    for (const auto& row : tex::format_table)
        if (row.numeric != tex::Numeric::Video && row.metal < ours.size())
            ours[row.metal] = true;
    auto* with = walk([&](uint32_t code) { return ours[code]; });
    auto* without = walk([&](uint32_t code) { return !ours[code]; });
    auto& callers = directFormatTableCallers();
    callers.ours = std::move(with->apple4);
    std::ranges::set_difference(without->apple1, with->apple1, std::back_inserter(callers.others));
}
