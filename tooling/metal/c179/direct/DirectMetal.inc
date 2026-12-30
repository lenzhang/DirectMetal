/* SPDX-License-Identifier: MIT */
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#import <objc/runtime.h>
#include <os/lock.h>
#include <os/log.h>

#include "DirectFailureAccounting.hpp"
#include "GpuTiming.hpp"
#include "HandleTable.hpp"
#include "MappedCopy.hpp"
#include "DirectInlinePool.hpp"
#include "render/DirectMetalBackend.hpp"
#include "render/DirectIndexSnapshots.hpp"
#include "render/DirectAttachment.hpp"
#include "rop/DirectClear.hpp"
#include "tex/DirectTextureIO.hpp"
#include "tex/FormatCaps.hpp"
#include "tex/VideoFormats.hpp"
#include "DirectMissingSelectorLog.inc"
#include "DirectLibraryURL.inc"
#include "DirectSelectorTrace.inc"
#include "NativeAdrenoDirectShared.h"
#include "NativeGOPWire.h"
#include "SurfacePixels.h"
#include "transport.hpp"
#include "DirectWait.inc"
#include <algorithm>
#include <atomic>
#include <bit>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unistd.h>
#include <utility>

namespace native = piano::a830;
namespace render = native::render;
namespace tex = native::tex;

template<typename T, void (*Destroy)(T*)>
using RenderHandle = std::unique_ptr<T, decltype(Destroy)>;
using BufferHandle = std::shared_ptr<piano_render_buffer>;
using PassHandle = RenderHandle<piano_render_encoder, piano_render_encoder_destroy>;
using DrawList = RenderHandle<piano_render_commands, piano_render_commands_destroy>;

// Why a render pass reached the GPU on its own instead of continuing into the next render pass of
// its command buffer. Every submitted render pass counts exactly one reason (the per command buffer
// statistics line, and the process totals on the batch statistics cadence).
enum class DirectPassEnd : unsigned {
    last,    // no later render pass in the command buffer
    task,    // a blit, compute, event or signal task was recorded before the next pass
    fence,   // the next pass waits for a fence no earlier encoder of this command buffer updates
    reads,   // the next pass's replay may read attachment memory (DirectRenderLink::readsAttachment)
    targets, // the next pass has other targets or attachments (targets_match)
    refused, // the engine refused the next pass's draws (queries, leading barrier, stores, attachment/resolve binding)
    closed,  // this pass cannot stay open (visibility, trailing barrier, a draw that stores)
    actions, // a load, store or resolve action differs: a later Clear, or an earlier resolve the next pass does not repeat
    count
};
[[clang::no_destroy]] static std::atomic<uint64_t> gDirectPassEnds[unsigned(DirectPassEnd::count)];
[[clang::no_destroy]] static std::atomic<uint64_t> gDirectMergedPasses;
// Render encoders ended and the entries they recorded into their command buffer's arena (the 10 s effect line).
[[clang::no_destroy]] static std::atomic<uint64_t> gDirectRenderEncoders;
[[clang::no_destroy]] static std::atomic<uint64_t> gDirectRenderEntries;

// Render pass merging (DirectRenderEngine::merge). endRenderEncoder links a render task to the
// render task before it when nothing was recorded between the two encoders; after commit the
// worker keeps the earlier pass open for the later one. The encoding thread writes the fields
// above `open` before commit, and the worker reads them only after it.
// Render and blit passes that the commit puts before or after recorded work (DirectResidency.inc), in their order.
struct DirectAddedPasses {
    struct Pass {
        dispatch_block_t run;
        bool pipelined;   // orders itself in the render queue
    };
    std::vector<Pass> passes;
    void run() const;   // worker only
    void append(DirectAddedPasses&& more)
    {
        passes.insert(passes.end(), std::make_move_iterator(more.passes.begin()), std::make_move_iterator(more.passes.end()));
    }
};

struct DirectRenderLink {
    DirectAddedPasses before;                   // run before this pass, which then continues no other
    std::shared_ptr<DirectRenderLink> previous; // the pass this one may continue
    bool continued = false;                     // the next render task may merge into this pass
    bool readsAttachment = false;               // the replay may read attachment memory
    DirectPassEnd unlinked = DirectPassEnd::last; // why the next render task does not continue this pass
    size_t recordedDraws = 0;                   // draws the encoder recorded (_stage.draws)
    // The native encoder, null for a pass whose begin waits for its store actions. Its render task
    // takes it, so that its pass memory goes back to the pool right after the pass is encoded, not
    // when the command buffer drops its tasks.
    std::shared_ptr<piano_render_encoder> recorded;
    std::shared_ptr<piano_render_encoder> open; // worker only: this pass, still open
};

#include "DirectNoCopyImports.inc"

static void checkedRender(int status)
{
    if (status == PIANO_RENDER_INVALID)
        throw std::invalid_argument(piano_render_last_error());
    if (status != PIANO_RENDER_OK)
        throw std::runtime_error(piano_render_last_error());
}

static NSError* directError(NSString* message, NSString* domain = MTLCommandBufferErrorDomain)
{
    return [NSError errorWithDomain:domain code:1 userInfo:@{NSLocalizedDescriptionKey: message}];
}

static uint32_t u32(NSUInteger value)
{
    if (value > UINT32_MAX)
        throw std::out_of_range("Metal value exceeds the native 32-bit field");
    return uint32_t(value);
}

static uint8_t u8(NSUInteger value)
{
    if (value > UINT8_MAX)
        throw std::out_of_range("Metal value exceeds the native 8-bit field");
    return uint8_t(value);
}

template<typename Result, typename Fn>
static Result makeMetal(NSError** error, NSString* domain, Fn&& fn)
{
    try {
        auto result = fn();
        if (error)
            *error = nil;
        return result;
    } catch (const std::exception& e) {
        if (error)
            *error = directError(@(e.what()), domain);
        return nil;
    }
}

template<typename Result, typename Fn>
static Result makeMetal(NSError** error, NSString* domain,
                        piano::direct::FailureReason reason, const char* context, Fn&& fn)
{
    try {
        auto result = fn();
        if (error)
            *error = nil;
        return result;
    } catch (const std::exception& e) {
        char detail[512];
        if (reason == piano::direct::FailureReason::dispatch_variant_failed) {
            char classified[240];
            piano::direct::classify_variant_failure(e.what(), classified, sizeof(classified));
            if (context && *context)
                std::snprintf(detail, sizeof(detail), "%s %s", context, classified);
            else
                std::snprintf(detail, sizeof(detail), "%s", classified);
        } else if (context && *context) {
            std::snprintf(detail, sizeof(detail), "%s detail=%.240s", context, e.what());
        } else {
            std::snprintf(detail, sizeof(detail), "detail=%.320s", e.what());
        }
        piano::direct::record_failure(reason, detail);
        if (error)
            *error = directError(@(e.what()), domain);
        return nil;
    }
}

static void formatDirectTextureDetail(char* buf, size_t cap, const char* op, MTLTextureDescriptor* desc)
{
    if (!desc) {
        std::snprintf(buf, cap, "op=%s desc=null", op);
        return;
    }
    std::snprintf(buf, cap, "op=%s type=%s format=%lu usage=0x%lx storage=%s width=%lu height=%lu depth=%lu layers=%lu mips=%lu samples=%lu",
                  op,
                  piano::direct::texture_type_name(static_cast<uint64_t>(desc.textureType)),
                  (unsigned long)desc.pixelFormat,
                  (unsigned long)desc.usage,
                  piano::direct::storage_mode_name(static_cast<uint64_t>(desc.storageMode)),
                  (unsigned long)desc.width, (unsigned long)desc.height, (unsigned long)desc.depth,
                  (unsigned long)desc.arrayLength, (unsigned long)desc.mipmapLevelCount,
                  (unsigned long)desc.sampleCount);
}

static id refuseDirectTexture(const char* context, const char* cause)
{
    char detail[768];
    std::snprintf(detail, sizeof(detail), "%s detail=%s", context, cause);
    piano::direct::record_failure(piano::direct::FailureReason::creation_texture_refused, detail);
    return nil;
}

struct DirectFormat {
    tex::Format texture;
    uint32_t bytes;
    native::PixelFormat compute;
};

static std::optional<DirectFormat> directFormat(MTLPixelFormat format) noexcept
{
    if (format > UINT32_MAX)
        return std::nullopt;
    const auto code = uint32_t(format);
    const auto key = tex::metalKey(code);
    if (!key)
        return std::nullopt;
    const auto plane = tex::planeProjection(code, 0, tex::Aspect::all);
    if (!plane)
        return std::nullopt;
    return DirectFormat{*key, tex::requireCaps(plane->physical).bytes,
                        tex::nativeFormat<native::PixelFormat>(*key)};
}

static_assert(tex::nativeFormatsMatchCatalog<native::PixelFormat>());
// These SDK names are compile-time constants, including formats whose names
// were added after the deployment target.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability-new"
// Metal's own names for these rows; the SDK header does not declare them.
#define DIRECT_VIDEO_FORMAT(name, id) static constexpr MTLPixelFormat MTLPixelFormat##name = MTLPixelFormat(id)
DIRECT_VIDEO_FORMAT(YCBCR8_420_2P, 500); DIRECT_VIDEO_FORMAT(YCBCR8_422_1P, 501); DIRECT_VIDEO_FORMAT(YCBCR8_422_2P, 502);
DIRECT_VIDEO_FORMAT(YCBCR8_444_2P, 503); DIRECT_VIDEO_FORMAT(YCBCR10_444_1P, 504); DIRECT_VIDEO_FORMAT(YCBCR10_420_2P, 505);
DIRECT_VIDEO_FORMAT(YCBCR10_422_2P, 506); DIRECT_VIDEO_FORMAT(YCBCR10_444_2P, 507);
DIRECT_VIDEO_FORMAT(YCBCR10_420_2P_PACKED, 508); DIRECT_VIDEO_FORMAT(YCBCR10_422_2P_PACKED, 509);
DIRECT_VIDEO_FORMAT(YCBCR10_444_2P_PACKED, 510);
DIRECT_VIDEO_FORMAT(YCBCR8_420_2P_sRGB, 520); DIRECT_VIDEO_FORMAT(YCBCR8_422_1P_sRGB, 521); DIRECT_VIDEO_FORMAT(YCBCR8_422_2P_sRGB, 522);
DIRECT_VIDEO_FORMAT(YCBCR8_444_2P_sRGB, 523); DIRECT_VIDEO_FORMAT(YCBCR10_444_1P_sRGB, 524); DIRECT_VIDEO_FORMAT(YCBCR10_420_2P_sRGB, 525);
DIRECT_VIDEO_FORMAT(YCBCR10_422_2P_sRGB, 526); DIRECT_VIDEO_FORMAT(YCBCR10_444_2P_sRGB, 527);
DIRECT_VIDEO_FORMAT(YCBCR10_420_2P_PACKED_sRGB, 528); DIRECT_VIDEO_FORMAT(YCBCR10_422_2P_PACKED_sRGB, 529);
DIRECT_VIDEO_FORMAT(YCBCR10_444_2P_PACKED_sRGB, 530);
DIRECT_VIDEO_FORMAT(RGB8_420_2P, 540); DIRECT_VIDEO_FORMAT(RGB8_422_2P, 541); DIRECT_VIDEO_FORMAT(RGB8_444_2P, 542);
DIRECT_VIDEO_FORMAT(RGB10_420_2P, 543); DIRECT_VIDEO_FORMAT(RGB10_422_2P, 544); DIRECT_VIDEO_FORMAT(RGB10_444_2P, 545);
DIRECT_VIDEO_FORMAT(RGB10A8_2P_XR10, 550); DIRECT_VIDEO_FORMAT(RGB10A8_2P_XR10_sRGB, 551); DIRECT_VIDEO_FORMAT(YCBCR8_422_1P_REV, 562);
#undef DIRECT_VIDEO_FORMAT
#define DIRECT_FORMAT(name, metal, id, ...) \
    static_assert(MTLPixelFormat##metal == id && tex::metalCaps<id>.key == tex::Format::name);
#include "tex/DirectFormats.inc"
#undef DIRECT_FORMAT
#pragma clang diagnostic pop

extern "C" const char* MTLPixelFormatGetName(MTLPixelFormat) __attribute__((weak_import));

struct FormatRefusal {
    MTLPixelFormat format;
    uint64_t count;
    FormatRefusal* next;
};

static os_unfair_lock formatRefusalLock = OS_UNFAIR_LOCK_INIT;
static FormatRefusal* formatRefusals;

static void reportFormatRefusals()
{
    if (!os_unfair_lock_trylock(&formatRefusalLock))
        return;
    flockfile(stderr);
    fputs("native-metal direct:", stderr);
    for (auto* item = formatRefusals; item; item = item->next)
        fprintf(stderr, " unsupported_format_%lu=%llu", (unsigned long)item->format,
                (unsigned long long)item->count);
    fputc('\n', stderr);
    funlockfile(stderr);
    os_unfair_lock_unlock(&formatRefusalLock);
}

static std::optional<DirectFormat> textureFactoryFormat(MTLPixelFormat format, const char* site) noexcept
{
    if (auto known = directFormat(format))
        return known;
    os_unfair_lock_lock(&formatRefusalLock);
    auto** position = &formatRefusals;
    while (*position && (*position)->format < format)
        position = &(*position)->next;
    if (*position && (*position)->format == format) {
        ++(*position)->count;
        os_unfair_lock_unlock(&formatRefusalLock);
        return std::nullopt;
    }
    // Use a fallible C allocation so even a logging allocation failure
    // cannot unwind through a caller that repeatedly requests this format.
    auto* entry = static_cast<FormatRefusal*>(std::malloc(sizeof(FormatRefusal)));
    if (!entry) {
        os_unfair_lock_unlock(&formatRefusalLock);
        return std::nullopt;
    }
    if (!formatRefusals) {
        const char* stats = std::getenv("PIANO_METAL_DIRECT_STATS");
        if (stats && !strcmp(stats, "1"))
            std::atexit(reportFormatRefusals);
    }
    *entry = {format, 1, *position};
    *position = entry;
    os_unfair_lock_unlock(&formatRefusalLock);

    static os_log_t log = os_log_create("com.unixnu.piano.direct", "failure");
    const char* name = MTLPixelFormatGetName ? MTLPixelFormatGetName(format) : nullptr;
    if (!name || (format != MTLPixelFormatInvalid && !strcmp(name, "MTLPixelFormatInvalid")))
        name = "Unknown";
    os_log_error(log, "unsupported pixel format %{public}lu (%{public}s) site=%{public}s",
                 (unsigned long)format, name, site);
    fprintf(stderr, "unsupported pixel format %lu (%s) site=%s\n", (unsigned long)format, name, site);
    return std::nullopt;
}

[[maybe_unused]] static void directColorClear(piano_render_attachment& attachment, MTLClearColor color,
                                             tex::PlaneEncoding encoding = {})
{
    const auto plane = encoding.valid_bits
        ? tex::planeProjection(encoding.code, encoding.plane, tex::Aspect::all)
        : tex::planeProjection(attachment.format, 0, tex::Aspect::all);
    if (!plane || plane->selection.aspect != uint8_t(tex::AspectMask::color))
        throw std::invalid_argument("invalid Direct color clear plane");
    const auto& row = tex::requireCaps(plane->physical);
    native::rop::ClearWords words{};
    if (encoding.valid_bits) {
        const auto view = tex::metalKey(attachment.format);
        if (!view || tex::requireCaps(*view).copyClass != row.copyClass)
            throw std::invalid_argument("Direct color clear format does not match the plane layout");
        // The video planes have one or two equal-width UNORM lanes. Leave
        // the unused low bits clear inside each physical container.
        const auto laneBits = row.bytes * 8 / plane->channels;
        const auto pack = [&](double value) {
            return native::rop::pack_unorm(value, plane->bits) << plane->lsb;
        };
        words[0] = pack(color.red);
        if (plane->channels == 2)
            words[0] |= pack(color.green) << laneBits;
    } else {
        words = native::rop::pack_clear(plane->physical, {color.red, color.green, color.blue, color.alpha});
    }
    std::copy(words.begin(), words.end(), attachment.clear);
}

// A getter of an Apple descriptor on the recording path, without the retain and release ARC puts around an object answer:
// the descriptor owns its attachments and they own their textures while the caller holds the descriptor.
static void* directPeek(__unsafe_unretained id object, SEL getter)
{
    return ((void* (*)(id, SEL))objc_msgSend)(object, getter);
}
static void* directPeekAt(void* array, NSUInteger index)
{
    return ((void* (*)(id, SEL, NSUInteger))objc_msgSend)((__bridge id)array, @selector(objectAtIndexedSubscript:), index);
}

// A value computed on first use from state that is final by then. Two first users both compute it; one publishes.
template <class T>
class DirectKnown {
public:
    template <class Make>
    T get(Make&& make)
    {
        if (state_.load(std::memory_order_acquire) == ready)
            return value_;
        const T made = make();
        uint8_t none = empty;
        if (state_.compare_exchange_strong(none, writing, std::memory_order_relaxed)) {
            value_ = made;
            state_.store(ready, std::memory_order_release);
        }
        return made;
    }

private:
    enum : uint8_t { empty, writing, ready };
    T value_{};
    std::atomic<uint8_t> state_{empty};
};

// The living objects by the names an app gives a Metal 4 argument table: an object enters when its resource ID or
// GPU address is first asked for, which nothing can name it without, and leaves with its dealloc.
class DirectObjectIDs {
public:
    void add(uint64_t id, NSObject* object)
    {
        std::lock_guard lock(mutex_);
        objects_[id] = object;
    }
    void remove(uint64_t id)
    {
        std::lock_guard lock(mutex_);
        objects_.erase(id);
    }
    NSObject* find(uint64_t id)
    {
        std::lock_guard lock(mutex_);
        const auto found = objects_.find(id);
        return found == objects_.end() ? nil : found->second;
    }
private:
    std::mutex mutex_;
    std::unordered_map<uint64_t, __weak NSObject*> objects_;
};
class DirectObjectAddresses {
public:
    void add(uint64_t base, uint64_t length, id object)
    {
        std::lock_guard lock(mutex_);
        entries_.emplace(base, Entry{length, (__bridge const void*)object, object});
        longest_ = std::max(longest_, length);
    }
    void remove(uint64_t base, const void* object)
    {
        std::lock_guard lock(mutex_);
        for (auto [entry, end] = entries_.equal_range(base); entry != end; ++entry)
            if (entry->second.key == object) {
                entries_.erase(entry);
                return;
            }
    }
    // Of several that contain the address (aliases in a heap) the one that begins last, then the newest.
    id find(uint64_t address)
    {
        std::lock_guard lock(mutex_);
        for (auto entry = entries_.upper_bound(address); entry != entries_.begin();) {
            --entry;
            if (address - entry->first >= longest_)
                break;
            if (address - entry->first < entry->second.length)
                if (id object = entry->second.object)
                    return object;
        }
        return nil;
    }
private:
    struct Entry {
        uint64_t length;
        const void* key;
        __weak id object;
    };
    std::mutex mutex_;
    std::multimap<uint64_t, Entry> entries_;
    uint64_t longest_ = 0;
};
static DirectObjectIDs& directObjectIDs()
{
    [[clang::no_destroy]] static DirectObjectIDs objects;
    return objects;
}
static DirectObjectAddresses& directObjectAddresses()
{
    [[clang::no_destroy]] static DirectObjectAddresses objects;
    return objects;
}

@interface NAMDirectObject : NSObject {
@package
    id<MTLDevice> _device;
}
@property(nonatomic,copy) NSString* label;
@property(nonatomic,strong) id<MTLDevice> device;
- (uint64_t)protectionOptions;
- (void)setProtectionOptions:(uint64_t)options;
- (void)unsupported:(SEL)selector;
// Whether anybody has asked for the resource ID, or for the GPU address of a buffer: no shader can name it before.
- (BOOL)directNamed;
@end

static size_t skipBalancedEncoding(const char* s, size_t pos, char open, char close)
{
    int depth = 0;
    while (s[pos]) {
        if (s[pos] == open)
            ++depth;
        else if (s[pos] == close && --depth == 0)
            return pos + 1;
        ++pos;
    }
    return pos;
}

static bool encodingContainsUnionOrBitfield(const char* s, size_t begin, size_t end)
{
    bool inName = false;
    for (size_t i = begin; i < end; ++i) {
        const char c = s[i];
        if (c == '(')
            return true;
        if (c == '{') {
            inName = true;
            continue;
        }
        if (c == '=') {
            inName = false;
            continue;
        }
        if (c == '}') {
            inName = false;
            continue;
        }
        if (!inName && c == 'b' && i + 1 < end && s[i + 1] >= '0' && s[i + 1] <= '9')
            return true;
    }
    return false;
}

static std::string sanitizeObjCTypes(const char* types)
{
    std::string out;
    const size_t len = strlen(types);
    size_t i = 0;
    while (i < len) {
        const char c = types[i];
        if (c == '^' && i + 1 < len && (types[i + 1] == '{' || types[i + 1] == '(')) {
            const char open = types[i + 1];
            const char close = open == '{' ? '}' : ')';
            i = skipBalancedEncoding(types, i + 1, open, close);
            out += "^v";
            continue;
        }
        if (c == '{') {
            const size_t end = skipBalancedEncoding(types, i, '{', '}');
            if (!encodingContainsUnionOrBitfield(types, i, end)) {
                out.append(types + i, end - i);
            } else {
                // Bitfield-only structs (e.g. {?=b1b1...b53}) have exact scalar size;
                // other C++ aggregates with nested unions map to an opaque 8-byte slot.
                size_t eq = i + 1;
                while (eq < end && types[eq] != '=')
                    ++eq;
                size_t bits = 0;
                bool bitfieldsOnly = (eq < end && types[eq] == '=');
                for (size_t k = eq + 1; bitfieldsOnly && k + 1 < end;) {
                    if (types[k] == 'b' && k + 1 < end && types[k + 1] >= '0' && types[k + 1] <= '9') {
                        ++k;
                        size_t n = 0;
                        while (k < end && types[k] >= '0' && types[k] <= '9') {
                            n = n * 10 + size_t(types[k] - '0');
                            ++k;
                        }
                        bits += n;
                    } else {
                        bitfieldsOnly = false;
                    }
                }
                if (bitfieldsOnly && bits > 0 && bits <= 32)
                    out += 'I';
                else
                    out += 'Q';
            }
            i = end;
            continue;
        }
        if (c == '(') {
            i = skipBalancedEncoding(types, i, '(', ')');
            out += 'Q';
            continue;
        }
        if (c == '[') {
            const size_t end = skipBalancedEncoding(types, i, '[', ']');
            out.append(types + i, end - i);
            i = end;
            continue;
        }
        if (c >= '0' && c <= '9') {
            ++i; // Frame offsets can change after sanitizing aggregate types; NSMethodSignature computes them.
            continue;
        }
        out += c;
        ++i;
    }
    return out;
}

static NSMethodSignature* directMethodSignature(const char* types)
{
    if (!types || !types[0])
        return nil;
    const size_t len = strlen(types);
    if (!encodingContainsUnionOrBitfield(types, 0, len)) {
        @try {
            return [NSMethodSignature signatureWithObjCTypes:types];
        } @catch (NSException*) {
        }
    }
    const std::string sanitized = sanitizeObjCTypes(types);
    if (sanitized.empty())
        return nil;
    @try {
        return [NSMethodSignature signatureWithObjCTypes:sanitized.c_str()];
    } @catch (NSException*) {
        return nil;
    }
}

static NSMethodSignature* protocolSignature(Protocol* protocol, SEL selector, Protocol** optionalProtocol)
{
    for (BOOL required : {YES, NO}) {
        const auto description = protocol_getMethodDescription(protocol, selector, required, YES);
        if (description.types) {
            if (optionalProtocol)
                *optionalProtocol = required ? nil : protocol;
            return directMethodSignature(description.types);
        }
    }
    unsigned count = 0;
    auto protocols = protocol_copyProtocolList(protocol, &count);
    NSMethodSignature* signature = nil;
    for (unsigned i = 0; i < count && !signature; ++i)
        signature = protocolSignature(protocols[i], selector, optionalProtocol);
    free(protocols);
    return signature;
}

struct DirectSelectorFallback {
    const char* selector;
    const char* types;
};

struct DirectClassFallback {
    const char* className;
    const char* const* spiProtocols;
    const char* const* appleClasses;
    const DirectSelectorFallback* extraSelectors;
};

static bool directAllowAppleClassFallback(SEL selector)
{
    const char* name = sel_getName(selector);
    if (!name || !name[0])
        return false;
    const std::string_view sv(name);
    if (sv.starts_with("init") || sv.starts_with("_init") || sv.starts_with("dealloc") || sv.starts_with("."))
        return false;
    return class_getInstanceMethod(NSObject.class, selector) == nullptr;
}

static NSMethodSignature* directFallbackSignature(Class cls, SEL selector, Protocol** optionalProtocol)
{
    static const char* const kDeviceSPI[] = {"MTLDeviceSPI", nullptr};
    static const char* const kDeviceCls[] = {"_MTLDevice", "MTLIOAccelDevice", nullptr};
    static const char* const kQueueSPI[] = {"MTLCommandQueueSPI", nullptr};
    static const char* const kQueueCls[] = {"_MTLCommandQueue", "MTLIOAccelCommandQueue", nullptr};
    static const DirectSelectorFallback kQueueExtra[] = {
        {"availableCountersAndDict", "@16@0:8"},
        {"getRequestedCounters", "@16@0:8"},
        {nullptr, nullptr},
    };
    static const char* const kCmdBufSPI[] = {"MTLCommandBufferSPI", nullptr};
    static const char* const kCmdBufCls[] = {"_MTLCommandBuffer", "MTLIOAccelCommandBuffer", nullptr};
    static const DirectSelectorFallback kCmdBufExtra[] = {
        {"computeCommandEncoderWithDispatchType:substreamCount:", "@28@0:8Q16I24"},
        {"debugCommandEncoder", "@16@0:8"},
        {"dropResourceGroups:count:", "v32@0:8r^@16Q24"},
        {"encodeCacheHintFinalize:resourceGroups:count:", "v40@0:8Q16r^@24Q32"},
        {"encodeCacheHintTag:resourceGroups:count:", "v40@0:8Q16r^@24Q32"},
        {"encodeSignalEventScheduled:value:", "v32@0:8@16Q24"},
        {"setResourceGroups:count:", "v32@0:8r^@16Q24"},
        {"videoCommandEncoder", "@16@0:8"},
        {nullptr, nullptr},
    };
    static const char* const kEncoderSPI[] = {"MTLCommandEncoderSPI", nullptr};
    static const char* const kEncoderCls[] = {"_MTLCommandEncoder", "MTLIOAccelCommandEncoder", nullptr};
    static const char* const kRenderEncSPI[] = {"MTLRenderCommandEncoderSPI", nullptr};
    static const char* const kRenderEncCls[] = {"MTLIOAccelRenderCommandEncoder", nullptr};
    static const DirectSelectorFallback kRenderEncExtra[] = {
        {"addSplitHandler:", "v24@0:8@?16"},
        {"dispatchThreadsPerTile:inRegion:withRenderTargetArrayIndex:", "v92@0:8{?=QQQ}16{?={?=QQQ}{?=QQQ}}40I88"},
        {"dispatchThreadsPerTile:inRegion:withRenderTargetArrayIndex:withCondition:", "v100@0:8{?=QQQ}16{?={?=QQQ}{?=QQQ}}40I88q92"},
        {"dispatchThreadsPerTile:withCondition:", "v48@0:8{?=QQQ}16q40"},
        {"enableNullBufferBinds:", "v20@0:8B16"},
        {"resetTileCondition", "v16@0:8"},
        {"setAlphaTestReferenceValue:", "v20@0:8f16"},
        {"setClipPlane:p2:p3:p4:atIndex:", "v40@0:8f16f20f24f28Q32"},
        {"setColorResolveTexture:slice:depthPlane:level:atIndex:", "v56@0:8@16Q24Q32Q40Q48"},
        {"setColorResolveTexture:slice:depthPlane:level:yInvert:atIndex:", "v60@0:8@16Q24Q32Q40B48Q52"},
        {"setCommandDataCorruptModeSPI:", "v24@0:8Q16"},
        {"setDepthResolveTexture:slice:depthPlane:level:", "v48@0:8@16Q24Q32Q40"},
        {"setDepthResolveTexture:slice:depthPlane:level:yInvert:", "v52@0:8@16Q24Q32Q40B48"},
        {"setFragmentSamplerState:lodMinClamp:lodMaxClamp:lodBias:atIndex:", "v44@0:8@16f24f28f32Q36"},
        {"setPointSize:", "v20@0:8f16"},
        {"setPrimitiveRestartEnabled:", "v20@0:8B16"},
        {"setPrimitiveRestartEnabled:index:", "v28@0:8B16Q20"},
        {"setProvokingVertexMode:", "v24@0:8Q16"},
        {"setStencilResolveTexture:slice:depthPlane:level:", "v48@0:8@16Q24Q32Q40"},
        {"setStencilResolveTexture:slice:depthPlane:level:yInvert:", "v52@0:8@16Q24Q32Q40B48"},
        {"setTransformFeedbackState:", "v24@0:8Q16"},
        {"setVertexAmplificationMode:value:", "v32@0:8Q16Q24"},
        {"setVertexSamplerState:lodMinClamp:lodMaxClamp:lodBias:atIndex:", "v44@0:8@16f24f28f32Q36"},
        {"setViewportTransformEnabled:", "v20@0:8B16"},
        {"useResourceGroup:usage:stages:", "v40@0:8@16Q24Q32"},
        {nullptr, nullptr},
    };
    static const char* const kComputeEncSPI[] = {"MTLComputeCommandEncoderSPI", nullptr};
    static const char* const kComputeEncCls[] = {"MTLIOAccelComputeCommandEncoder", nullptr};
    static const DirectSelectorFallback kComputeEncExtra[] = {
        {"beginVirtualSubstream", "v16@0:8"},
        {"dispatchThreadsWithIndirectBuffer:indirectBufferOffset:", "v32@0:8@16Q24"},
        {"enableNullBufferBinds:", "v20@0:8B16"},
        {"encodeEndDoWhile:offset:comparison:referenceValue:", "B44@0:8@16Q24Q32I40"},
        {"encodeEndIf", "B16@0:8"},
        {"encodeEndWhile", "B16@0:8"},
        {"encodeStartDoWhile", "v16@0:8"},
        {"encodeStartElse", "v16@0:8"},
        {"encodeStartIf:offset:comparison:referenceValue:", "v44@0:8@16Q24Q32I40"},
        {"encodeStartWhile:offset:comparison:referenceValue:", "v44@0:8@16Q24Q32I40"},
        {"endVirtualSubstream", "v16@0:8"},
        {"insertCompressedTextureReinterpretationFlush", "v16@0:8"},
        {"insertUncompressedToCompressedFlush", "v16@0:8"},
        {"newKernelDebugInfo", "@16@0:8"},
        {"nextVirtualSubstream", "Q16@0:8"},
        {"setSubstream:", "v20@0:8I16"},
        {"signalProgress:", "v20@0:8I16"},
        {"useResourceGroup:usage:", "v32@0:8@16Q24"},
        {"waitForProgress:", "v20@0:8I16"},
        {"waitForVirtualSubstream:", "v24@0:8Q16"},
        {nullptr, nullptr},
    };
    static const char* const kBlitEncSPI[] = {"MTLBlitCommandEncoderSPI", nullptr};
    static const char* const kBlitEncCls[] = {"MTLIOAccelBlitCommandEncoder", nullptr};
    static const char* const kAccelEncSPI[] = {"MTLAccelerationStructureCommandEncoderSPI", nullptr};
    static const char* const kAccelEncCls[] = {"_MTLAccelerationStructureCommandEncoder", nullptr};
    static const char* const kStateEncSPI[] = {"MTLResourceStateCommandEncoderSPI", nullptr};
    static const char* const kStateEncCls[] = {"MTLIOAccelResourceStateCommandEncoder", nullptr};
    static const char* const kResourceSPI[] = {"MTLResourceSPI", nullptr};
    static const char* const kResourceCls[] = {"_MTLAllocation", "_MTLResource", "MTLIOAccelResource", nullptr};
    static const char* const kTextureSPI[] = {"MTLTextureSPI", nullptr};
    static const char* const kTextureCls[] = {"MTLIOAccelTexture", nullptr};
    static const char* const kBufferSPI[] = {"MTLBufferSPI", nullptr};
    static const char* const kBufferCls[] = {"MTLIOAccelBuffer", nullptr};
    static const DirectSelectorFallback kBufferExtra[] = {
        {"detachBacking", "B16@0:8"},
        {"newTiledTextureWithDescriptor:offset:bytesPerRow:", "@40@0:8@16Q24Q32"},
        {"replaceBackingWithBytesNoCopy:length:deallocator:", "B40@0:8^v16Q24@?32"},
        {"replaceBackingWithRanges:readOnly:", "B28@0:8@16B24"},
        {"resourceIndex", "Q16@0:8"},
        {"setParentGPUAddress:", "v24@0:8Q16"},
        {"setParentGPUSize:", "v24@0:8Q16"},
        {nullptr, nullptr},
    };
    static const char* const kIcbSPI[] = {"MTLIndirectCommandBufferSPI", nullptr};
    static const char* const kIcbCls[] = {"MTLIOAccelIndirectCommandBuffer", nullptr};
    static const DirectSelectorFallback kIcbExtra[] = {
        {"resourceIndex", "Q16@0:8"},
        {nullptr, nullptr},
    };
    static const char* const kAccelSPI[] = {"MTLAccelerationStructureSPI", nullptr};
    static const char* const kAccelCls[] = {"MTLIOAccelAccelerationStructure", nullptr};
    static const char* const kVisTableSPI[] = {"MTLVisibleFunctionTableSPI", nullptr};
    static const char* const kVisTableCls[] = {"MTLIOAccelVisibleFunctionTable", nullptr};
    static const char* const kIntTableSPI[] = {"MTLIntersectionFunctionTableSPI", nullptr};
    static const char* const kIntTableCls[] = {"MTLIOAccelIntersectionFunctionTable", nullptr};
    static const char* const kHeapSPI[] = {"MTLHeapSPI", nullptr};
    static const char* const kHeapCls[] = {"_MTLAllocation", "_MTLHeap", "MTLIOAccelHeap", nullptr};
    static const char* const kLibrarySPI[] = {"MTLLibrarySPI", nullptr};
    static const char* const kLibraryCls[] = {"_MTLLibrary", nullptr};
    static const char* const kDynLibSPI[] = {"MTLDynamicLibrarySPI", nullptr};
    static const char* const kDynLibCls[] = {"_MTLDynamicLibrary", nullptr};
    static const char* const kFunctionSPI[] = {"MTLFunctionSPI", nullptr};
    static const char* const kFunctionCls[] = {"_MTLFunction", "_MTLFunctionInternal", nullptr};
    static const char* const kFuncHandleSPI[] = {"MTLFunctionHandleSPI", nullptr};
    static const char* const kFuncHandleCls[] = {"_MTLFunctionHandle", nullptr};
    static const char* const kRenderPipeSPI[] = {"MTLRenderPipelineStateSPI", nullptr};
    static const char* const kRenderPipeCls[] = {"_MTLAllocation", "_MTLRenderPipelineState", nullptr};
    static const DirectSelectorFallback kRenderPipeExtra[] = {
        {"newFragmentShaderDebugInfo", "@16@0:8"},
        {"newVertexShaderDebugInfo", "@16@0:8"},
        {nullptr, nullptr},
    };
    static const char* const kComputePipeSPI[] = {"MTLComputePipelineStateSPI", nullptr};
    static const char* const kComputePipeCls[] = {"_MTLAllocation", "_MTLComputePipelineState", nullptr};
    static const char* const kDepthStencilSPI[] = {"MTLDepthStencilStateSPI", nullptr};
    static const char* const kDepthStencilCls[] = {"_MTLDepthStencilState", nullptr};
    static const char* const kSamplerSPI[] = {"MTLSamplerStateSPI", nullptr};
    static const char* const kSamplerCls[] = {"_MTLSamplerState", nullptr};
    static const char* const kEventSPI[] = {"MTLSharedEventSPI", "MTLEventSPI", nullptr};
    static const char* const kEventCls[] = {"_MTLSharedEvent", "_MTLEvent", "MTLIOAccelEvent", nullptr};
    static const char* const kRateMapSPI[] = {"MTLRasterizationRateMapSPI", nullptr};
    static const char* const kRateMapCls[] = {"_MTLRasterizationRateMap", nullptr};
    static const char* const kFenceSPI[] = {"MTLFenceSPI", nullptr};
    static const char* const kFenceCls[] = {"_MTLFence", "MTLIOAccelFence", nullptr};
    static const char* const kArchiveSPI[] = {"MTLBinaryArchiveSPI", nullptr};
    static const char* const kArchiveCls[] = {"_MTLBinaryArchive", nullptr};
    static const char* const kResidencySPI[] = {"MTLResidencySetSPI", nullptr};
    static const char* const kResidencyCls[] = {"MTLIOAccelResidencySet", nullptr};
    static const char* const kArgEncSPI[] = {"MTLArgumentEncoderSPI", nullptr};
    static const char* const kArgEncCls[] = {"_MTLIndirectArgumentEncoder", "MTLIOAccelIndirectArgumentEncoder", nullptr};
    static const char* const kIcbCompCmdSPI[] = {"MTLIndirectComputeCommandSPI", nullptr};
    static const char* const kIcbCompCmdCls[] = {"_MTLIndirectComputeCommand", "MTLIOAccelIndirectComputeCommand", nullptr};
    static const char* const kIcbRendCmdSPI[] = {"MTLIndirectRenderCommandSPI", nullptr};
    static const char* const kIcbRendCmdCls[] = {"_MTLIndirectRenderCommand", "MTLIOAccelIndirectRenderCommand", nullptr};
    static const char* const kCounterHeapSPI[] = {"MTL4CounterHeapGGDSPI", nullptr};
    static const char* const kCounterHeapCls[] = {"_MTL4CounterHeap", nullptr};
    static const char* const kEncoderInfoCls[] = {"_MTLCommandBufferEncoderInfo", nullptr};
    static const char* const k4QueueSPI[] = {"MTL4CommandQueueSPI", nullptr};
    static const char* const k4QueueCls[] = {"_MTL4CommandQueue", nullptr};
    static const char* const k4CmdBufSPI[] = {"MTL4CommandBufferSPI", nullptr};
    static const char* const k4CmdBufCls[] = {"_MTL4CommandBuffer", nullptr};
    static const char* const k4AllocatorSPI[] = {"MTL4CommandAllocatorSPI", nullptr};
    static const char* const k4AllocatorCls[] = {"_MTL4CommandAllocator", nullptr};
    static const char* const k4TableSPI[] = {"MTL4ArgumentTableSPI", nullptr};
    static const char* const k4TableCls[] = {"_MTL4ArgumentTable", nullptr};
    static const char* const k4ComputeEncSPI[] = {"MTL4ComputeCommandEncoderSPI", nullptr};
    static const char* const k4ComputeEncCls[] = {"_MTL4CommandEncoder", "_MTL4ComputeCommandEncoder", nullptr};
    static const char* const k4RenderEncSPI[] = {"MTL4RenderCommandEncoderSPI", nullptr};
    static const char* const k4RenderEncCls[] = {"_MTL4CommandEncoder", "_MTL4RenderCommandEncoder", nullptr};
    static const char* const k4CompilerSPI[] = {"MTL4CompilerSPI", nullptr};
    static const char* const k4CompilerCls[] = {"_MTL4Compiler", nullptr};
    static const char* const k4CompilerTaskSPI[] = {"MTL4CompilerTaskSPI", nullptr};
    static const char* const k4CompilerTaskCls[] = {"_MTL4CompilerTask", nullptr};

    static const DirectClassFallback kFallbacks[] = {
        {"NAMDirectDevice", kDeviceSPI, kDeviceCls, nullptr},
        {"NAMDirectQueue", kQueueSPI, kQueueCls, kQueueExtra},
        {"NAMDirectCommandBuffer", kCmdBufSPI, kCmdBufCls, kCmdBufExtra},
        {"NAMDirectEncoder", kEncoderSPI, kEncoderCls, nullptr},
        {"NAMDirectRenderEncoder", kRenderEncSPI, kRenderEncCls, kRenderEncExtra},
        {"NAMDirectComputeEncoder", kComputeEncSPI, kComputeEncCls, kComputeEncExtra},
        {"NAMDirectBlitEncoder", kBlitEncSPI, kBlitEncCls, nullptr},
        {"NAMDirectAccelerationEncoder", kAccelEncSPI, kAccelEncCls, nullptr},
        {"NAMDirectResourceStateEncoder", kStateEncSPI, kStateEncCls, nullptr},
        {"NAMDirectResource", kResourceSPI, kResourceCls, nullptr},
        {"NAMDirectTexture", kTextureSPI, kTextureCls, nullptr},
        {"NAMDirectBuffer", kBufferSPI, kBufferCls, kBufferExtra},
        {"NAMDirectIndirectCommandBuffer", kIcbSPI, kIcbCls, kIcbExtra},
        {"NAMDirectAccelerationStructure", kAccelSPI, kAccelCls, nullptr},
        {"NAMDirectVisibleTable", kVisTableSPI, kVisTableCls, nullptr},
        {"NAMDirectIntersectionTable", kIntTableSPI, kIntTableCls, nullptr},
        {"NAMDirectHeap", kHeapSPI, kHeapCls, nullptr},
        {"NAMDirectLibrary", kLibrarySPI, kLibraryCls, nullptr},
        {"NAMDirectDynamicLibrary", kDynLibSPI, kDynLibCls, nullptr},
        {"NAMDirectFunction", kFunctionSPI, kFunctionCls, nullptr},
        {"NAMDirectFunctionHandle", kFuncHandleSPI, kFuncHandleCls, nullptr},
        {"NAMDirectRenderPipeline", kRenderPipeSPI, kRenderPipeCls, kRenderPipeExtra},
        {"NAMDirectComputePipeline", kComputePipeSPI, kComputePipeCls, nullptr},
        {"NAMDirectDepthStencil", kDepthStencilSPI, kDepthStencilCls, nullptr},
        {"NAMDirectSampler", kSamplerSPI, kSamplerCls, nullptr},
        {"NAMDirectSharedEvent", kEventSPI, kEventCls, nullptr},
        {"NAMDirectFence", kFenceSPI, kFenceCls, nullptr},
        {"NAMDirectRateMap", kRateMapSPI, kRateMapCls, nullptr},
        {"NAMDirectBinaryArchive", kArchiveSPI, kArchiveCls, nullptr},
        {"NAMDirectResidencySet", kResidencySPI, kResidencyCls, nullptr},
        {"NAMDirectArgumentEncoder", kArgEncSPI, kArgEncCls, nullptr},
        {"NAMDirectIndirectComputeCommand", kIcbCompCmdSPI, kIcbCompCmdCls, nullptr},
        {"NAMDirectIndirectRenderCommand", kIcbRendCmdSPI, kIcbRendCmdCls, nullptr},
        {"NAMDirectCounterHeap", kCounterHeapSPI, kCounterHeapCls, nullptr},
        {"NAMDirectEncoderInfo", nullptr, kEncoderInfoCls, nullptr},
        {"NAMDirect4Queue", k4QueueSPI, k4QueueCls, nullptr},
        {"NAMDirect4CommandBuffer", k4CmdBufSPI, k4CmdBufCls, nullptr},
        {"NAMDirect4Allocator", k4AllocatorSPI, k4AllocatorCls, nullptr},
        {"NAMDirect4ArgumentTable", k4TableSPI, k4TableCls, nullptr},
        {"NAMDirect4ComputeEncoder", k4ComputeEncSPI, k4ComputeEncCls, nullptr},
        {"NAMDirect4RenderEncoder", k4RenderEncSPI, k4RenderEncCls, nullptr},
        {"NAMDirect4Compiler", k4CompilerSPI, k4CompilerCls, nullptr},
        {"NAMDirect4CompilerTask", k4CompilerTaskSPI, k4CompilerTaskCls, nullptr},
    };

    const char* const clsName = class_getName(cls);
    const char* const selName = sel_getName(selector);
    if (!clsName || !selName)
        return nil;
    for (const auto& entry : kFallbacks) {
        if (strcmp(clsName, entry.className) != 0)
            continue;
        if (entry.spiProtocols) {
            for (const char* const* p = entry.spiProtocols; *p; ++p) {
                if (Protocol* proto = objc_getProtocol(*p)) {
                    if (NSMethodSignature* sig = protocolSignature(proto, selector, optionalProtocol))
                        return sig;
                }
            }
        }
        if (entry.appleClasses && directAllowAppleClassFallback(selector)) {
            for (const char* const* c = entry.appleClasses; *c; ++c) {
                if (Class appleCls = objc_getClass(*c)) {
                    if (Method m = class_getInstanceMethod(appleCls, selector)) {
                        if (const char* types = method_getTypeEncoding(m))
                            return directMethodSignature(types);
                    }
                }
            }
        }
        if (entry.extraSelectors) {
            for (const auto* extra = entry.extraSelectors; extra->selector; ++extra) {
                if (strcmp(selName, extra->selector) == 0)
                    return directMethodSignature(extra->types);
            }
        }
        break;
    }
    return nil;
}

static NSMethodSignature* directProtocolSignature(id object, SEL selector, Protocol** optionalProtocol = nullptr)
{
    for (Class cls = object_getClass(object); cls; cls = class_getSuperclass(cls)) {
        unsigned count = 0;
        auto protocols = class_copyProtocolList(cls, &count);
        NSMethodSignature* signature = nil;
        for (unsigned i = 0; i < count && !signature; ++i)
            signature = protocolSignature(protocols[i], selector, optionalProtocol);
        free(protocols);
        if (signature)
            return signature;
    }
    for (Class cls = object_getClass(object); cls; cls = class_getSuperclass(cls)) {
        if (NSMethodSignature* signature = directFallbackSignature(cls, selector, optionalProtocol))
            return signature;
    }
    return nil;
}

static void directUnsupportedOnce(SEL selector)
{
    [[clang::no_destroy]] static std::mutex mutex;
    [[clang::no_destroy]] static std::set<SEL> logged;
    const std::lock_guard lock(mutex);
    if (logged.insert(selector).second)
        fprintf(stderr, "native-metal direct: unsupported %s\n", sel_getName(selector));
}

static NSError* directUnsupportedError(SEL selector, NSError** error, NSString* domain = MTLCommandBufferErrorDomain)
{
    directUnsupportedOnce(selector);
    NSError* result = directError([NSString stringWithFormat:@"native-metal direct: unsupported %s", sel_getName(selector)], domain);
    if (error)
        *error = result;
    return result;
}

#if defined(__arm64__)
static Class directDeviceBase;

extern "C" IMP piano_direct_missing_selector_super_imp(id self, SEL selector)
{
    logMissingDirectSelector(self, selector);
    return class_getMethodImplementation(directDeviceBase, selector);
}

// A method IMP cannot forward an arbitrary Objective-C signature in C++. Save
// every argument register (including indirect-result x8 and q0-q7), log and
// resolve the superclass, then restore the original frame and tail-call it.
__asm__(
    ".text\n"
    ".p2align 4\n"
    ".globl _piano_direct_missing_selector_trampoline\n"
    ".private_extern _piano_direct_missing_selector_trampoline\n"
    "_piano_direct_missing_selector_trampoline:\n"
    "sub sp, sp, #208\n"
    "stp x0, x1, [sp, #0]\n"
    "stp x2, x3, [sp, #16]\n"
    "stp x4, x5, [sp, #32]\n"
    "stp x6, x7, [sp, #48]\n"
    "str x8, [sp, #64]\n"
    "str x30, [sp, #72]\n"
    "stp q0, q1, [sp, #80]\n"
    "stp q2, q3, [sp, #112]\n"
    "stp q4, q5, [sp, #144]\n"
    "stp q6, q7, [sp, #176]\n"
    "bl _piano_direct_missing_selector_super_imp\n"
    "mov x16, x0\n"
    "ldp x0, x1, [sp, #0]\n"
    "ldp x2, x3, [sp, #16]\n"
    "ldp x4, x5, [sp, #32]\n"
    "ldp x6, x7, [sp, #48]\n"
    "ldr x8, [sp, #64]\n"
    "ldr x30, [sp, #72]\n"
    "ldp q0, q1, [sp, #80]\n"
    "ldp q2, q3, [sp, #112]\n"
    "ldp q4, q5, [sp, #144]\n"
    "ldp q6, q7, [sp, #176]\n"
    "add sp, sp, #208\n"
#if defined(__arm64e__)
    "braaz x16\n"
#else
    "br x16\n"
#endif
);
extern "C" void piano_direct_missing_selector_trampoline(void);
#endif

static bool isOptionalDirectGetter(id target, SEL selector)
{
    Protocol* protocol = nil;
    NSMethodSignature* signature = directProtocolSignature(target, selector, &protocol);
    if (!protocol || signature.numberOfArguments != 2 || !signature.methodReturnLength)
        return false;

    unsigned count = 0;
    auto* properties = protocol_copyPropertyList2(protocol, &count, NO, YES);
    bool propertyGetter = false;
    for (unsigned i = 0; i < count && !propertyGetter; ++i) {
        char* getter = property_copyAttributeValue(properties[i], "G");
        propertyGetter = sel_isEqual(selector, sel_registerName(getter ?: property_getName(properties[i])));
        free(getter);
    }
    free(properties);
    if (propertyGetter)
        return true;

    // Some protocols spell scalar queries as methods. Without a property or
    // getter spelling, a no-argument result can still come from a mutation.
    const std::string_view name = sel_getName(selector);
    if (std::strchr("BcCsSiIlLqQfdD", signature.methodReturnType[0]) == nullptr)
        return false;
    const auto query = [name](std::string_view prefix) {
        return name.starts_with(prefix) && name.size() > prefix.size() &&
            name[prefix.size()] >= 'A' && name[prefix.size()] <= 'Z';
    };
    return query("is") || query("has") || query("can") || query("supports") || name.ends_with("Value");
}

static void accountDirectSelectorFallthrough(id target, SEL selector)
{
    logMissingDirectSelector(target, selector);
    piano::direct::count_forwarded_selector();
}

// Commands whose loss leaves wrong or old contents behind, sent to an encoder or a command buffer: fills and copies,
// what an acceleration structure writes to a buffer, dispatches that depend on a value in memory, and a command buffer's
// other encoders, which take everything encoded into them along. The A830 reference driver fails the command buffer by
// name for each it has not got (REFUSED in its Device.h). State, hints and profiling are not here.
static bool directLosesWork(SEL selector)
{
    const std::string_view name = sel_getName(selector);
    static constexpr std::string_view commands[] = {
        "fillTexture:", "copyFromTensor:", "serialize", "deserialize", "write", "dispatchThreadsWithIndirectBuffer:",
        "encodeStart", "encodeEndDoWhile:", "encodeConditionalAbortEvent:",
    };
    return std::ranges::any_of(commands, [&](auto command) { return name.starts_with(command); }) ||
        (name.find("CommandEncoder") != name.npos && name != "debugCommandEncoder");
}

@protocol NAMDirectFailing
- (void)fail:(NSString*)reason;
- (void)fail:(NSString*)reason accounting:(piano::direct::FailureReason)kind detail:(const char*)detail;
@end

static void failLostDirectCommand(id target, SEL selector)
{
    logMissingDirectSelector(target, selector);
    NSString* reason = [NSString stringWithFormat:@"Unsupported Direct command %s", sel_getName(selector)];
    if ([target respondsToSelector:@selector(fail:accounting:detail:)]) {
        char detail[256];
        std::snprintf(detail, sizeof(detail), "class=%.96s selector=%.110s source=direct_forward",
                      object_getClassName(target), sel_getName(selector));
        [target fail:reason accounting:piano::direct::FailureReason::selector_fallthrough detail:detail];
    } else {
        [target fail:reason];
    }
}

static void forwardUnsupportedDirectInvocation(NSInvocation* invocation)
{
    id target = invocation.target;
    const SEL selector = invocation.selector;
    if ([target respondsToSelector:@selector(fail:)] && directLosesWork(selector))
        failLostDirectCommand(target, selector);
    else if (!isOptionalDirectGetter(target, selector) && [target respondsToSelector:@selector(unsupported:)])
        [(NAMDirectObject*)target unsupported:selector];
    else
        accountDirectSelectorFallthrough(target, selector);

    NSMethodSignature* signature = invocation.methodSignature;
    std::vector<std::byte> zero(signature.methodReturnLength);
    if (!zero.empty())
        [invocation setReturnValue:zero.data()];
    // nil or NO with an NSError** asks the caller to read the error.
    if (std::string_view(sel_getName(selector)).ends_with("error:")) {
        NSError* __autoreleasing* error = nullptr;
        [invocation getArgument:&error atIndex:signature.numberOfArguments - 1];
        if (error)
            *error = directError([NSString stringWithFormat:@"native-metal direct: unsupported %s", sel_getName(selector)]);
    }
}

static uint64_t traceObjectID()
{
    static std::atomic<uint64_t> next{1};
    return next.fetch_add(1, std::memory_order_relaxed);
}

static uint64_t nextDirectResourceID()
{
    static std::atomic<uint64_t> next{1};
    return next.fetch_add(1, std::memory_order_relaxed);
}

@implementation NAMDirectObject {
    uint64_t _traceObjectID;
    uint64_t _protectionOptions;
    piano::a830::HandleID _argumentID;
    std::atomic<bool> _identified;   // in directObjectIDs()
}
- (void)dealloc
{
    if (_identified.load(std::memory_order_relaxed))
        directObjectIDs().remove(_argumentID.get([self argumentKind]));
}
- (instancetype)init
{
    if ((self = [super init]))
        _traceObjectID = traceObjectID();
    return self;
}
- (uint64_t)globalTraceObjectID { return _traceObjectID; }
// The ID a shader looks up (HandleTable.hpp), of a texture, a sampler state or a function table.
- (piano::a830::HandleKind)argumentKind { return piano::a830::HandleKind::texture; }
- (BOOL)directNamed { return _identified.load(std::memory_order_acquire); }
- (uint64_t)argumentID
{
    const uint64_t id = _argumentID.get([self argumentKind]);
    if (!_identified.load(std::memory_order_acquire)) {
        directObjectIDs().add(id, self);
        _identified.store(true, std::memory_order_release);
    }
    return id;
}
// Core Animation tags every command buffer with the content-protection class of what it draws
// (MetalContext::start_command_buffer). This GPU has no protected memory; the value is kept and read back.
- (uint64_t)protectionOptions { return _protectionOptions; }
- (void)setProtectionOptions:(uint64_t)options { _protectionOptions = options; }
- (NSString*)formattedDescription:(NSUInteger)indent
{
    (void)indent;
    return [self description];
}
- (NSMethodSignature*)methodSignatureForSelector:(SEL)selector
{
    return [super methodSignatureForSelector:selector] ?: directProtocolSignature(self, selector);
}
- (void)forwardInvocation:(NSInvocation*)invocation
{
    forwardUnsupportedDirectInvocation(invocation);
}
- (void)unsupported:(SEL)selector
{
    accountDirectSelectorFallthrough(self, selector);
}
@end

// GPU ranges cover heap placements. Independent imports can map the same
// host bytes at different GPU addresses, or the same surface at different
// host addresses. Offsets and lengths exclude any import page padding.
struct DirectRange {
    uint64_t gpu = 0, host = 0;
    uint64_t offset = 0, length = 0;
    IOSurfaceID surface = 0;
    bool drawable = false;
    uint64_t stride = 0, layers = 1;

    DirectRange region(uint64_t start, uint64_t bytes, uint64_t count = 1) const
    {
        return {gpu, host, start, bytes, surface, drawable, stride, count};
    }

    bool overlaps(const DirectRange& other) const
    {
        if (!length || !other.length)
            return false;
        auto intersects = [&](uint64_t a, uint64_t b) {
            a += offset;
            b += other.offset;
            // A mip view can skip storage between successive array slices.
            for (uint64_t i = 0, j = 0; i < layers && j < other.layers;) {
                if (a <= b) {
                    if (b - a < length) return true;
                    a += stride;
                    ++i;
                } else {
                    if (a - b < other.length) return true;
                    b += other.stride;
                    ++j;
                }
            }
            return false;
        };
        return (gpu && other.gpu && intersects(gpu, other.gpu)) ||
               (host && other.host && intersects(host, other.host)) ||
               (surface && surface == other.surface && intersects(0, 0));
    }
};

struct DirectAccess {
    DirectRange range;
    bool write;
};

static constexpr unsigned directHandoffBase = 0x7000;

// The IOSurfaces one command buffer references. Like Apple's drivers, a surface is "in use" (IOSurfaceIsInUse, which
// surface pools such as WindowServer's and Core Animation's check before recycling) only while GPU work that references it
// is in flight: from commit to retire. An import alone never marks it in use.
// No IOSurface write transaction is published (12-21, ANALYSIS-submit85-1221): WindowServer's Core Animation queries
// every source and destination surface's transactions (CASurfaceQuerySharedEvent) and encodes a wait and a signal per
// render encoder for each one it finds. Our transaction signalled only at lazy retirement, so WindowServer drained or
// parked its whole queue on every client's (and its own) previous frame: a blocking wait storm, a 60 Hz bench and
// 1.6 s compositor stalls behind a backgrounded app. CPU IOSurface lockers wait in the kernel for the last submitted
// writer (NativeAdrenoSurfaceSync), GPU consumers use ring order, so a buffer is scheduled at its submission.
struct DirectSurfaceUses {
    std::vector<IOSurfaceRef> surfaces;   // each CFRetained once
    bool counted = false;
    DirectSurfaceUses() = default;
    DirectSurfaceUses(const DirectSurfaceUses&) = delete;
    DirectSurfaceUses& operator=(const DirectSurfaceUses&) = delete;
    ~DirectSurfaceUses() { release(); }
    void note(IOSurfaceRef surface)
    {
        if (!surface || std::find(surfaces.begin(), surfaces.end(), surface) != surfaces.end())
            return;
        CFRetain(surface);
        surfaces.push_back(surface);
    }
    void commit()
    {
        if (counted)
            return;
        for (auto* surface : surfaces)
            IOSurfaceIncrementUseCount(surface);
        counted = true;
    }
    void release()
    {
        for (auto* surface : surfaces) {
            if (counted)
                IOSurfaceDecrementUseCount(surface);
            CFRelease(surface);
        }
        surfaces.clear();
        counted = false;
    }
};

static DirectRange directStorage(const BufferHandle& backing, IOSurfaceRef surface = nullptr)
{
    if (!backing)
        return {};
    const auto buffer = render::unwrap(backing.get());
    return {buffer.gpu_address(), uintptr_t(buffer.contents().data()), 0, buffer.size(),
            surface ? IOSurfaceGetID(surface) : 0};
}

// The copies a render encoder makes of inline bytes (setBytes:...) come from standing slabs (DirectInlinePool.hpp): one
// BO each, CPU-mapped like every buffer.
struct DirectInlineStorage : DirectInlineSlab {
    BufferHandle backing;
};

// What keeps a taken range out of the pool: destroyed with the last view of the buffer placed on it. The render engine
// records a view of every buffer a draw's shaders declare on its command list, which lives until the draw's submissions
// retire, and the command buffer drops what it holds after its final drain: a range is not handed out again while the
// GPU may still read it.
struct DirectInlineLease {
    DirectInlineLease(DirectInlinePool& owner, DirectInlineRange taken)
        : pool(owner), range(std::move(taken)) {}
    DirectInlineLease(const DirectInlineLease&) = delete;
    DirectInlineLease& operator=(const DirectInlineLease&) = delete;
    ~DirectInlineLease() { pool.release(range); }
    DirectInlinePool& pool;
    DirectInlineRange range;
};

struct DirectCommandResidency;

// One Direct device and connection per process. The scanout and worker queues
// can outlive callers of the Metal device, so the published state lives until exit.
@class NAMDirectDAGCache;

struct DirectUnsubmittedWrites {
    const void* queue;
    dispatch_group_t submitted;
    bool gated;   // waits for an event or a fence nobody has signalled yet, itself or behind such a buffer
    std::vector<uint32_t> surfaces;
};

struct DirectDeviceState {
    NAMDirectDAGCache* dagCache = nil;
    id<MTLDevice> device;
    std::unique_ptr<render::MetalBackend> backend;
    dispatch_queue_t worker;
    dispatch_queue_t retirement;
    dispatch_queue_t cleanup;
    std::mutex completionClockMutex;
    native::detail::timing::ClockCorrelation completionClock;
    uint64_t completionClockLastLog = 0;
    dispatch_queue_t callbacks;
    dispatch_queue_t presentation;
    DirectNoCopyImports noCopyImports;
    std::mutex surfaceMutex;
    std::map<std::tuple<uint32_t, uintptr_t, size_t>, std::weak_ptr<piano_render_buffer>> surfaceImports;
    std::atomic<size_t> surfaceImportCount{0};
    // IOSurfaces with a live import, by IOSurface ID: a committed command buffer marks the ones it references in use.
    std::mutex surfaceRefMutex;
    std::map<uint32_t, std::vector<IOSurfaceRef>> surfaceRefs;
    // Committed command buffers that write IOSurfaces and whose jobs are not all in the ring, in the order of their commits.
    std::mutex unsubmittedMutex;
    uint64_t unsubmittedSerial = 0;
    std::map<uint64_t, DirectUnsubmittedWrites> unsubmittedWrites;
    std::mutex inflightMutex;
    std::condition_variable inflightDone;
    uint64_t committedSerial = 0;
    std::map<uint64_t, std::vector<DirectAccess>> inflight;

    // Caller holds inflightMutex. The worker can retire commits out of
    // order when another queue is parked at an event or fence.
    bool pending(const DirectRange& range, bool writesOnly, uint64_t through = UINT64_MAX) const
    {
        for (const auto& [serial, accesses] : inflight) {
            if (serial > through)
                break;
            for (const auto& access : accesses)
                if ((!writesOnly || access.write) && range.overlaps(access.range))
                    return true;
        }
        return false;
    }

    __weak id deviceWrapper;
    id acceleratorService;
    NSString* label;
    io_service_t port = IO_OBJECT_NULL;
    uint64_t registryID = 0;
    std::atomic<BOOL> metalAssertionsEnabled{NO};
    std::atomic<MTLCommandBufferErrorOption> commandBufferErrorOptions{MTLCommandBufferErrorOptionNone};
    uint64_t traceID = traceObjectID();
    std::atomic<uint64_t> heapViews{0}, heapBindings{0}, metalAllocations{0}, metalImports{0};
    std::atomic<uint64_t> compiledPipelines{0}, bindingRequests{0}, bindingCreations{0};
    std::atomic<uint64_t> commandBuffers{0}, batchedCommandBuffers{0}, computeSubmits{0}, computeJoins{0}, nativeDispatches{0};
    std::atomic<uint64_t> nativeBlits{0};
    // Render-only command buffers may share one FIFO drain. These counters are
    // diagnostics only and never decide whether work is joined.
    std::atomic<uint64_t> renderDrains{0}, joinedRenderBuffers{0};
    // Barrier/isolate/replay/flush counters on the same stats line (PIANO_METAL_DIRECT_STATS).
    // Relaxed counters only; they never gate dispatch, barrier or drain behaviour.
    std::atomic<uint64_t> directDispatches{0}, barrierBefore{0}, isolateIndirect{0}, isolateListed{0};
    std::atomic<uint64_t> replayDispatches{0}, replayRanges{0}, replayDrains{0}, replayBarrierDrains{0};
    std::atomic<uint64_t> computeFlushes{0}, flushDispatches{0};
    std::atomic<unsigned> reportedErrors{0}, pipelineErrors{0};
    std::mutex abandonedResidencyMutex;
    NSMutableSet* abandonedResidency;
    std::atomic<size_t> abandonedResidencyCount{0};
    // The serial worker owns these references until the compute fences retire.
    std::array<std::shared_ptr<DirectCommandResidency>, native::max_compute_depth + 1> pendingComputeResidency;
    std::shared_ptr<render::IndexSnapshotPool> indexSnapshotPool =
        std::make_shared<render::IndexSnapshotPool>(16 * 1024 * 1024, true);
    // Inline bytes a render encoder copies (setBytes:...): aligned ranges of a few standing slabs in place of a
    // buffer object per copy. Diagnostics only, the two counts (PIANO_METAL_DIRECT_STATS).
    DirectInlinePool inlinePool{DirectInlinePool::Limits{}};
    std::atomic<uint64_t> inlineCopies{0}, inlineFallbacks{0};
    bool statsEnabled = false;
    std::atomic<bool> lost{false};
    // Only the serial worker touches continuations. Late signals and
    // deadlines carry an ID, never a retained command or backing.
    std::map<uint64_t, void (^)(bool)> parked;
    MTLSharedEventListener* foreignEventListener;
    DirectWaitSite resource{"waitUntilComplete"}, sharedEvent{"waitUntilSignaledValue"};
    DirectWaitSite scheduled{"waitUntilScheduled"}, completed{"waitUntilCompleted"}, handlers{"completionHandlers"};
    DirectWaitSite eventPark{"eventPark"}, fencePark{"fencePark"}, enqueueHole{"enqueueHole"};
    DirectWaitSite computeQueue{"computeQueue"};
    DirectWaitSite computeTail{"computeTail"}, computePrefix{"computePrefix"}, bvh{"bvhBuild"};
    DirectWaitSite renderFence{"renderFence"}, blitFence{"blitFence"}, textureUpload{"textureUpload"};
    DirectWaitSite scanoutWorker{"scanoutWorker"}, scanoutFence{"scanoutFence"};
    const DirectWaitSite& compiler = directCompilerWait;
};
static DirectDeviceState* gDirectDeviceState;

@interface NAMDirectDeviceMethods : NSObject <MTLDevice>
- (instancetype)initWithAcceleratorPort:(io_service_t)port;
@end

#include "DirectSparse.inc"

@interface NAMDirectResource : NAMDirectObject
@property(nonatomic) MTLResourceOptions resourceOptions;
@property(nonatomic,strong) id<MTLHeap> heap;
@property(nonatomic) NSUInteger heapOffset;
@property(nonatomic,copy) dispatch_block_t makeHeapAliasable;
@property(nonatomic,copy) dispatch_block_t noteHeapResourceReleased;
- (DirectRange)directRange;
@end
@implementation NAMDirectResource {
    uint64_t _resourceID;
    bool _aliasable;
}
- (instancetype)init
{
    if ((self = [super init]))
        _resourceID = nextDirectResourceID();
    return self;
}
- (void)dealloc
{
    // Do not return an automatic heap range here: in-flight unretained commands,
    // useHeap/residency-set references, and unretired GPU submissions may still
    // own the RenderBuffer/DirectHeapLease and retire the range when GPU work
    // completes. If no command holds the lease, ivar teardown destroys backing
    // synchronously and releases the range immediately.
    if (_noteHeapResourceReleased)
        _noteHeapResourceReleased();
}
- (uint64_t)allocationID { return _resourceID; }
- (uint64_t)uniqueIdentifier { return _resourceID; }
- (MTLCPUCacheMode)cpuCacheMode { return MTLCPUCacheMode(self.resourceOptions & 0xf); }
- (MTLStorageMode)storageMode { return MTLStorageMode((self.resourceOptions >> MTLResourceStorageModeShift) & 0xf); }
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeTracked; }
- (MTLResourceOptions)unfilteredResourceOptions { return self.resourceOptions; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { return MTLPurgeableStateNonVolatile; }
- (BOOL)isPurgeable { return NO; }
- (NSInteger)compressionType { return 0; }
- (NSInteger)sparseTextureTier { return 0; }
- (float)minLOD { return 0.0f; }
- (void*)virtualAddress { return nullptr; }
- (int)responsibleProcess { return getpid(); }
- (int)setOwnerWithIdentity:(uint32_t)identity
{
    // Direct allocations stay charged to the importing task.
    return identity ? KERN_NOT_SUPPORTED : KERN_SUCCESS;
}
- (DirectRange)directRange { return {}; }
- (BOOL)doesAliasResource:(id<MTLResource>)resource
{
    if (![resource isKindOfClass:NAMDirectResource.class] || resource.device != self.device)
        return NO;
    return [self directRange].overlaps([(NAMDirectResource*)resource directRange]);
}
- (BOOL)doesAliasAnyResources:(const id<MTLResource> __unsafe_unretained*)resources count:(NSUInteger)count
{
    if (!resources || !count)
        return NO;
    for (NSUInteger i = 0; i < count; ++i)
        if ([self doesAliasResource:resources[i]])
            return YES;
    return NO;
}
- (BOOL)doesAliasAllResources:(const id<MTLResource> __unsafe_unretained*)resources count:(NSUInteger)count
{
    if (!resources || !count)
        return NO;
    for (NSUInteger i = 0; i < count; ++i)
        if (![self doesAliasResource:resources[i]])
            return NO;
    return YES;
}
- (BOOL)isComplete
{
    const auto range = [self directRange];
    const std::lock_guard lock(gDirectDeviceState->inflightMutex);
    return !gDirectDeviceState->pending(range, false);
}
- (BOOL)isWriteComplete
{
    const auto range = [self directRange];
    const std::lock_guard lock(gDirectDeviceState->inflightMutex);
    return !gDirectDeviceState->pending(range, true);
}
- (void)waitUntilComplete
{
    const auto range = [self directRange];
    std::unique_lock lock(gDirectDeviceState->inflightMutex);
    const uint64_t target = gDirectDeviceState->committedSerial;
    // Leave the caller time to signal a gate before the worker expires
    // its event wait (a conservative render binding can alias this range).
    if (!gDirectDeviceState->inflightDone.wait_for(lock, std::chrono::milliseconds(1700), [&] {
            return !gDirectDeviceState->pending(range, false, target);
        })) {
        lock.unlock();
        // The worker still owns the backing. A timed-out caller cannot
        // retire somebody else's access or make isComplete report success.
        gDirectDeviceState->resource.timeout();
    }
}
- (BOOL)isAliasable { @synchronized(self) { return _aliasable; } }
- (void)makeAliasable
{
    @synchronized(self) {
        if (_makeHeapAliasable) {
            // Explicit aliases may reuse the range immediately without waiting
            // for GPU retirement or poisoning live in-flight bytes. The caller
            // synchronizes data hazards; recorded work retains the backing.
            _makeHeapAliasable();
            _makeHeapAliasable = nil;
            _noteHeapResourceReleased = nil;
            _aliasable = true;
        }
    }
}
- (IOSurfaceRef)_aneIOSurface { return nullptr; }
@end

@class NAMDirectTexture;
@interface NAMDirectBuffer : NAMDirectResource <MTLBuffer> {
@public
    BufferHandle backing;
@package
    NSUInteger _length;
    DirectKnown<DirectRange> _range;   // directRange: storage and length are final once the buffer is returned
    IOSurfaceRef _iosurface;
    std::shared_ptr<DirectSparse> _sparse;   // of a placement sparse buffer
@private
    std::once_flag _computeOnce;
    native::Buffer _computeBacking;
    std::once_flag _addressOnce;
    std::atomic<bool> _addressed;   // in directObjectAddresses()
}
- (native::Buffer)computeBinding;
@property(nonatomic) NSUInteger length;
- (void)setIosurface:(IOSurfaceRef)surface;
- (render::BufferView)viewAt:(NSUInteger)offset length:(NSUInteger)length __attribute__((objc_direct));
@end

static DirectRange directBufferRange(__unsafe_unretained NAMDirectBuffer* buffer);

@class NAMDirectTexture;
// The image a coded (video or extended-range) texture is drawn through; see DirectCompanion.inc.
@interface NAMDirectCompanion : NSObject {
@public
    NAMDirectTexture* image;
    NAMDirectTexture* sampled; // image through the texture's swizzle
}
@end

struct DirectAttachmentFacts {
    uint32_t format = 0, samples = 0;   // pixelFormat and sampleCount
    bool converted = false;             // a pass renders to its companion image (directConvertedPass)
};

@interface NAMDirectTexture : NAMDirectResource <MTLTexture> {
@public
    BufferHandle backing;
    // Root geometry for an owning texture, or a relative cache of the view's
    // geometry with allocation-relative offsets for an alias.
    std::optional<tex::TextureLayout> layout;
@package
    NAMDirectTexture* _rootTexture;
    tex::TextureView _absoluteView;
    NAMDirectCompanion* _companion; // under @synchronized(self)
    NAMDirectTexture* _splitDepth[2]; // directSplitDepthImage, under @synchronized(self): with memory, memoryless
    uint8_t _videoMatrix;           // the resolved colorSpaceConversionMatrix
    tex::ChromaSite _chromaSite;    // of the IOSurface, as it was when the texture was made
    // What every bind and every pass asks for: storage, layout and descriptor are final once the texture is returned.
    DirectKnown<DirectRange> _range;
    DirectKnown<bool> _storageWritable;
    DirectKnown<bool> _convertedInDraw;
    DirectKnown<DirectAttachmentFacts> _attachment;
    DirectKnown<piano_render_surface> _firstSurface;   // renderSurface:0 slice:0, for passes
    std::atomic<bool> _hasArgumentID;                  // in the index of DirectArguments.inc
    std::shared_ptr<DirectSparse> _sparse;             // a sparse texture's, and its views'
}
@property(nonatomic,strong) MTLTextureDescriptor* descriptor;
@property(nonatomic,strong) NAMDirectBuffer* buffer;
@property(nonatomic,getter=isDrawable) BOOL drawable;
@property(nonatomic) NSUInteger iosurfacePlane;
@property(nonatomic) IOSurfaceRef iosurface; // Kept alive by the backing's imported owner.
- (void)setResponsibleProcess:(int)pid;
- (piano_render_texture_desc)sampledDescriptor;
// A shader may write this texture: a storage format the engine writes, and a usage that allows shader writes.
- (bool)shaderStorageWritable;
- (piano_render_surface)renderSurface:(NSUInteger)level slice:(NSUInteger)slice;
- (native::Texture2D)computeTexture:(native::Engine&)engine upload:(std::optional<render::Blit>&)upload
                          writable:(bool&)writable;
- (void)transferRegion:(MTLRegion)region level:(NSUInteger)level slice:(NSUInteger)slice bytes:(void*)bytes
               rowPitch:(NSUInteger)pitch imagePitch:(NSUInteger)image upload:(bool)upload;
@end

#include "DirectViewSpan.inc"

static void directForgetArgumentTexture(NAMDirectTexture* texture);

[[maybe_unused]] static piano_render_texture_desc directTextureDescriptor(NAMDirectTexture* texture)
{
    if (!texture->backing)
        throw std::invalid_argument("Direct sampled texture has no backing");
    const auto& spec = texture->layout->spec();
    piano_render_texture_desc desc{{texture->backing.get(), 0, 0}, u32(texture.pixelFormat),
        spec.width, spec.height, spec.mip_levels, spec.layers, spec.samples, uint32_t(spec.mode)};
    desc.type = uint32_t(spec.type) + 1;
    desc.depth = spec.depth;
    const auto swizzle = texture->layout->swizzle();
    for (unsigned i = 0; i < swizzle.size(); ++i)
        desc.swizzle[i] = uint8_t(swizzle[i]) + 1;
    if (spec.linear_import) {
        desc.memory.length = std::min<uint64_t>(texture->layout->size_bytes(), texture.buffer.length);
        desc.row_pitch = texture->layout->mips().front().row_pitch;
        desc.plane_offset = spec.linear_import->offset;
        desc.surface_code = spec.linear_import->surface_code;
        desc.plane = spec.linear_import->plane;
    }
    desc.every_level_tiled = spec.every_level_tiled;
    return desc;
}

[[maybe_unused]] static NSUInteger directAttachmentSlice(__unsafe_unretained NAMDirectTexture* t, NSUInteger level,
    NSUInteger slice, NSUInteger plane, NSUInteger count)
{
    const auto& layout = *t->layout;
    if (level >= layout.spec().mip_levels)
        throw std::out_of_range("invalid attachment level");
    const bool volume = layout.spec().type == tex::TextureType::d3;
    const auto available = volume ? layout.mips()[level].depth : layout.spec().layers;
    const auto first = volume ? plane : slice;
    if (first >= available || count > available - first)
        throw std::out_of_range("invalid attachment layer or depth plane");
    return first;
}

// The Adreno has no 16-bit depth buffer beside a separate stencil plane. Turnip and Qualcomm's driver offer no such
// format and set RB_STENCIL_BUFFER_INFO.SEPARATE_STENCIL with DEPTH6_32 only; on an A830 a DEPTH6_16 pass with it never
// ends, with 1 sample as with 4 (the kernel's watchdog resets the GPU). Metal has the pair, so such a pass keeps its depth
// in 32 bits.
static bool directDepth16BesideStencil(uint32_t depth, bool stencil)
{
    return stencil && depth == tex::format_info(tex::Format::depth16_unorm).metal;
}

[[maybe_unused]] static uint32_t directPipelineDepthFormat(MTLRenderPipelineDescriptor* desc)
{
    const auto depth = u32(desc.depthAttachmentPixelFormat);
    // D24S8 uses the depth base even for a stencil-only pass. Separate
    // stencil storage has no shader depth attachment in that case.
    const auto stencil = tex::metalKey(u32(desc.stencilAttachmentPixelFormat));
    if (!depth && (stencil == tex::Format::depth24_stencil8 || stencil == tex::Format::x24_stencil8))
        return tex::format_info(tex::Format::depth24_stencil8).metal;
    // Its passes draw into the depth's 32-bit image (directReplacedDepth).
    if (directDepth16BesideStencil(depth, desc.stencilAttachmentPixelFormat != MTLPixelFormatInvalid))
        return tex::format_info(tex::Format::depth32_float).metal;
    return depth;
}

[[maybe_unused]] static piano_render_depth_stencil directDepthStencilState(MTLDepthStencilDescriptor* desc)
{
    auto face = [](MTLStencilDescriptor* stencil) -> piano_render_stencil {
        if (!stencil) return {};
        return {uint8_t(stencil.stencilCompareFunction), uint8_t(stencil.stencilFailureOperation),
                uint8_t(stencil.depthFailureOperation), uint8_t(stencil.depthStencilPassOperation),
                uint8_t(stencil.readMask), uint8_t(stencil.writeMask)};
    };
    return {uint8_t(desc.depthWriteEnabled),
            desc ? uint8_t(desc.depthCompareFunction) : uint8_t(MTLCompareFunctionAlways),
            uint8_t(desc.frontFaceStencil != nil), uint8_t(desc.backFaceStencil != nil),
            face(desc.frontFaceStencil), face(desc.backFaceStencil)};
}

// Called after the render encoder has filled both generic attachment records.
[[maybe_unused]] static void directDepthStencilAttachments(piano_render_pass_desc& pass,
                                                           MTLRenderPassDescriptor* descriptor)
{
    auto& depth = pass.depth;
    auto& stencil = pass.stencil;
    const auto d = descriptor.depthAttachment;
    const auto s = descriptor.stencilAttachment;
    const auto z = d.clearDepth;
    const auto ref = s.clearStencil & 255;
    if (depth.format) {
        const auto plane = tex::planeProjection(depth.format, 0, tex::Aspect::depth);
        if (!plane)
            throw std::invalid_argument("invalid Direct depth clear plane");
        depth.clear[0] = native::rop::depth_clear(plane->physical, z, ref);
    }
    if (!stencil.format) {
        if (depth.format == tex::format_info(tex::Format::depth24_stencil8).metal) depth.clear_mask = 1;
        return;
    }
    auto* t = (NAMDirectTexture*)s.texture;
    const bool split = tex::metalKey(stencil.format) == tex::Format::depth32_stencil8;
    const auto plane = tex::planeProjection(stencil.format, split ? 1 : 0, tex::Aspect::stencil);
    if (!plane)
        throw std::invalid_argument("invalid Direct stencil clear plane");
    if (plane->physical == tex::Format::x24_stencil8) {
        if (depth.format && (d.texture != s.texture || d.level != s.level || d.slice != s.slice || d.depthPlane != s.depthPlane) &&
            !render::aliases_packed_surface(depth.backing, stencil.backing, pass.layers))
            throw std::invalid_argument("packed depth and stencil must address the same subresource");
        // Keep both destinations until piano_render_begin merges the actions.
        auto& packed = depth.format ? depth : stencil;
        packed.clear[0] = native::rop::pack_depth_unorm(z, plane->lsb) | (ref << plane->lsb);
        packed.clear_mask = (d.texture && d.loadAction == MTLLoadActionClear ? 1 : 0) |
                            (s.loadAction == MTLLoadActionClear ? 2 : 0);
        if (packed.clear_mask) packed.load = MTLLoadActionClear;
        else if (s.loadAction == MTLLoadActionLoad) packed.load = MTLLoadActionLoad;
        return;
    }
    if (split) {
        const auto layer = directAttachmentSlice(t, s.level, s.slice, s.depthPlane, pass.layers);
        render::StencilSlice src{&*t->layout, t->backing.get(), u32(s.level), u32(layer)};
        render::StencilSlice dst{};
        if (auto* resolve = (NAMDirectTexture*)s.resolveTexture) {
            const auto slice = directAttachmentSlice(resolve, s.resolveLevel, s.resolveSlice,
                                                     s.resolveDepthPlane, pass.layers);
            dst = {&*resolve->layout, resolve->backing.get(), u32(s.resolveLevel), u32(slice)};
        }
        render::stencil_surfaces(stencil, src, dst);
    }
    stencil.format = tex::format_info(plane->physical).metal;
    stencil.clear[0] = ref << plane->lsb;
}

// The device's currentAllocatedSize: memory made here for buffers, textures and heaps, until its last user (which can be
// a submission) lets go. Imported pages and surfaces belong to who made them.
static std::atomic<uint64_t> directAllocatedBytes{0};
static BufferHandle ownMetal(piano_render_buffer* buffer, uint64_t bytes)
{
    directAllocatedBytes.fetch_add(bytes, std::memory_order_relaxed);
    return {buffer, [bytes](piano_render_buffer* unused) {
        piano_render_buffer_destroy(unused);
        directAllocatedBytes.fetch_sub(bytes, std::memory_order_relaxed);
    }};
}

static BufferHandle allocateMetal(NSUInteger size)
{
    piano_render_buffer* buffer = nullptr;
    checkedRender(piano_render_buffer_allocate(gDirectDeviceState->backend->render, size, &buffer));
    if (gDirectDeviceState->statsEnabled)
        ++gDirectDeviceState->metalAllocations;
    return ownMetal(buffer, size);
}

extern "C" int piano_render_import_linear_image(piano_render_engine*, void*, size_t, void*,
    void (*)(void*), void (*)(void*), piano_render_buffer**);

static BufferHandle tryImportMetal(void* address, size_t length, uint64_t tag,
                                   std::shared_ptr<const void> owner, const char*& error, bool linearImage = false)
{
    struct ImportOwner {
        std::atomic<unsigned> references{1};
        std::shared_ptr<const void> owner;
        void release() { if (--references == 0) delete this; }
    };
    auto* token = new ImportOwner{.owner = std::move(owner)};
    piano_render_buffer* buffer = nullptr;
    const auto retain = [](void* p) { ++static_cast<ImportOwner*>(p)->references; };
    const auto release = [](void* p) { static_cast<ImportOwner*>(p)->release(); };
    auto* renderer = gDirectDeviceState->backend->render;
    const auto status = linearImage ? piano_render_import_linear_image(renderer, address, length, token,
                                                                      retain, release, &buffer) :
        piano_render_buffer_import(renderer, address, length, false, tag, token, retain, release, &buffer);
    token->release();
    if (status != PIANO_RENDER_OK) {
        error = piano_render_last_error();
        return {};
    }
    if (gDirectDeviceState->statsEnabled)
        ++gDirectDeviceState->metalImports;
    return {buffer, piano_render_buffer_destroy};
}

static BufferHandle importMetal(void* address, size_t length, uint64_t tag,
                                std::shared_ptr<const void> owner)
{
    const char* error;
    auto result = tryImportMetal(address, length, tag, std::move(owner), error);
    if (!result)
        throw std::runtime_error(error);
    return result;
}

static std::optional<tex::TextureLayout> tryDirectTextureLayout(MTLTextureDescriptor* desc, tex::Format format,
    const char*& error, bool owned = false, uint64_t offset = 0, NSUInteger pitch = 0,
    uint32_t surfaceCode = 0, NSUInteger plane = 0)
{
    using Type = tex::TextureType;
    Type type;
    uint64_t layers = desc.arrayLength;
    switch (desc.textureType) {
    case MTLTextureType1D: type = Type::d1; break;
    case MTLTextureType1DArray: type = Type::d1_array; break;
    case MTLTextureType2D: case MTLTextureType2DMultisample: type = Type::d2; break;
    case MTLTextureType2DArray: case MTLTextureType2DMultisampleArray: type = Type::d2_array; break;
    case MTLTextureType3D: type = Type::d3; break;
    case MTLTextureTypeCube: type = Type::cube; break;
    case MTLTextureTypeCubeArray: type = Type::cube_array; break;
    case MTLTextureTypeTextureBuffer: type = Type::buffer; break;
    default:
        error = "unknown Metal texture type";
        return std::nullopt;
    }
    if (type == Type::cube || type == Type::cube_array) {
        if (layers > UINT32_MAX / 6) {
            error = "texture layer count exceeds the native field";
            return std::nullopt;
        }
        layers *= 6;
    }
    const NSUInteger width = desc.width, height = desc.height, depth = desc.depth;
    const NSUInteger samples = desc.sampleCount, mips = desc.mipmapLevelCount;
    if (std::max<uint64_t>({width, height, depth, layers, samples, mips, pitch, plane}) > UINT32_MAX) {
        error = "texture geometry exceeds the native fields";
        return std::nullopt;
    }
    if (const auto codec = tex::video_codec(format); codec && codec->kind == PIANO_VIDEO_PVRTC &&
        (pitch || width != height || !std::has_single_bit(width) || (type != Type::d2 && type != Type::d2_array &&
                                                                     type != Type::cube && type != Type::cube_array))) {
        error = "PVRTC textures are square 2D or cube images with a power-of-two edge";
        return std::nullopt;
    }
    const auto mode = !pitch && (samples > 1 || tex::format_info(format).depth_stencil()) ?
                      tex::LayoutMode::tiled : tex::LayoutMode::linear;
    tex::TextureSpec spec{.format = format, .type = type, .mode = mode, .width = uint32_t(width),
        .height = uint32_t(height), .depth = uint32_t(depth), .layers = uint32_t(layers),
        .mip_levels = uint32_t(mips), .samples = uint32_t(samples)};
    if (pitch || type == Type::buffer)
        spec.linear_import = tex::LinearImport{uint32_t(pitch), offset, surfaceCode, uint32_t(plane),
            desc.usage != MTLTextureUsageUnknown && !(desc.usage & MTLTextureUsageRenderTarget), true};
    // PixelFormatView and Unknown allow arbitrary format reinterpretations.
    // Metal supplies no view-format list to prove UBWC compatibility up front.
    const auto& info = tex::format_info(format);
    if (owned && !spec.linear_import && mode == tex::LayoutMode::linear && desc.allowGPUOptimizedContents &&
        desc.storageMode != MTLStorageModeMemoryless && (type == Type::d2 || type == Type::d2_array) &&
        desc.usage != MTLTextureUsageUnknown && !(desc.usage & MTLTextureUsagePixelFormatView) &&
        // Sampling uses the root swizzle even in the linear mip tail. The
        // current linear render and transfer paths use the linear swizzle.
        (mips == 1 || info.swap == 0) && tex::ubwc_transfer_format(info)) {
        spec.mode = tex::LayoutMode::ubwc;
        auto compressed = tex::TextureLayout::try_create(spec, error);
        if (compressed && compressed->mips().front().flag_slice_bytes &&
            compressed->size_bytes() <= render::unwrap(gDirectDeviceState->backend->render).max_buffer_length())
            return compressed;
        spec.mode = mode;
    }
    return tex::TextureLayout::try_create(spec, error);
}

static BOOL descriptorIsDrawable(MTLTextureDescriptor* desc)
{
    SEL sel = @selector(isDrawable);
    return [desc respondsToSelector:sel] && ((BOOL (*)(id, SEL))objc_msgSend)(desc, sel);
}

// MTLTextureUsage's private BlockWritesOnly bit (0x10000). Apple's Metal writes a texture that carries it from a
// shader as it writes one of MTLTextureUsageShaderWrite. Measured on Apple's device of this Mac with Metal API
// validation (an M5 Pro, macOS 27.2): a kernel that reads and writes texture 1 stops at "writes texture (d[1]) whose
// usage (0x05) doesn't specify MTLTextureUsageShaderWrite (0x02)" for `ShaderRead | RenderTarget` and completes for
// `ShaderRead | RenderTarget | BlockWritesOnly` (0x10005); a write-only kernel completes for BlockWritesOnly alone.
// The NAM line's runtime plans the same usage as ShaderWrite's. Core Animation's compute backdrop capture writes the
// blur's temporary, which it creates with exactly 0x10005.
constexpr MTLTextureUsage kDirectTextureUsageBlockWritesOnly = MTLTextureUsage(0x10000);
// sRGB stores encode in the texture unit (the descriptor's SRGB bit, as Turnip packs a storage image), A8 stores take .a.
// An extended-range sRGB texture is written through its companion image. usage 0 (Unknown) allows every use.
static bool directShaderWritable(tex::Format format, MTLTextureUsage usage)
{
    return tex::format_info(format).storage() && !tex::xr_srgb(format) &&
        (usage == MTLTextureUsageUnknown ||
         (usage & (MTLTextureUsageShaderWrite | MTLTextureUsageShaderAtomic | kDirectTextureUsageBlockWritesOnly)));
}

static uint8_t directVideoMatrix(MTLTextureDescriptor* desc, IOSurfaceRef surface);
static tex::ChromaSite directChromaSite(IOSurfaceRef surface);
static void directNoteHeapTexture(NAMDirectTexture* texture);
static SurfacePixels directSurfacePixels(IOSurfaceRef surface);
static tex::TextureLayout directSurfaceTiles(const tex::TextureSpec& imported, const SurfacePixels& pixels);
static NAMDirectTexture* metalTexture(id<MTLDevice> device, MTLTextureDescriptor* desc, tex::TextureLayout image,
                                     NAMDirectBuffer* buffer, IOSurfaceRef surface, NSUInteger plane,
                                     const char* context)
{
    // A null context is the device's plain newTextureWithDescriptor:, which Core Animation calls every frame: its
    // description is written only for a refusal.
    const auto refuse = [&](const char* cause) {
        char plain[256];
        if (!context)
            formatDirectTextureDetail(plain, sizeof(plain), "newTexture", desc);
        return refuseDirectTexture(context ?: plain, cause);
    };
    const bool memoryless = desc.storageMode == MTLStorageModeMemoryless;
    if (const auto pixels = directSurfacePixels(surface); pixels.compressed())
        image = directSurfaceTiles(image.spec(), pixels);
    BufferHandle storage;
    if (buffer) {
        const auto& bo = render::unwrap(buffer->backing.get());
        // The render pass stages edge stores if their padding crosses this plane or buffer view.
        const auto bytes = std::min<uint64_t>(buffer.length, bo.size());
        if (memoryless || image.logical_end() > bytes)
            return refuse("Direct texture exceeds its backing buffer");
        if (!image.needs_linear_repack() &&
            (bo.gpu_address() + image.mips().front().offset) % image.base_alignment())
            return refuse("Direct texture backing address is misaligned");
        // An A8 plane that ends at its last texel keeps its full span: the draws and kernels that sample it use a
        // padded copy (stage_a8), and those of one that shaders may write its companion image (directTightPlane).
        if (image.spec().format != tex::Format::a8_unorm) {
            const auto& imported = image.spec().linear_import;
            const bool paddedPitch = imported && image.spec().type != tex::TextureType::buffer &&
                                    imported->row_pitch != image.mips().front().row_pitch;
            // An invented stride cannot grant the GPU the neighboring bytes
            // of the buffer. A pass needing those edge bytes uses staging.
            image = image.bounded(paddedPitch ? image.logical_end() : bytes);
        }
        storage = buffer->backing;
    } else if (!memoryless) {
        piano_render_buffer* raw = nullptr;
        auto allocate = [&] {
            return piano_render_buffer_allocate(gDirectDeviceState->backend->render, image.size_bytes(), &raw);
        };
        auto status = allocate();
        if (status != PIANO_RENDER_OK && image.mips().front().flag_slice_bytes) {
            auto linear = image.spec();
            linear.mode = tex::LayoutMode::linear;
            image = tex::TextureLayout::create(linear);
            status = allocate();
        }
        if (status != PIANO_RENDER_OK)
            return refuse(piano_render_last_error());
        storage = ownMetal(raw, image.size_bytes());
        // An uninitialized UBWC flag can select a compressed (or fast-clear)
        // block. Zero advertises ordinary tiled pixels until the first write.
        if (image.mips().front().flag_slice_bytes)
            std::memset(piano_render_buffer_contents(raw), 0, image.mips().front().offset);
        if (gDirectDeviceState->statsEnabled)
            ++gDirectDeviceState->metalAllocations;
    }
    auto texture = [NAMDirectTexture new];
    texture.device = device;
    texture.descriptor = [desc copy];
    texture.resourceOptions = desc.resourceOptions;
    texture.buffer = buffer;
    texture.heap = buffer.heap;
    texture.drawable = descriptorIsDrawable(desc);
    texture.iosurface = surface ? (IOSurfaceRef)CFRetain(surface) : nullptr;
    texture.iosurfacePlane = plane;
    if (surface && [desc respondsToSelector:@selector(protectionOptions)])
        [texture setProtectionOptions:((uint64_t (*)(id, SEL))objc_msgSend)(desc, @selector(protectionOptions))];
    if (tex::format_info(image.spec().format).numeric == tex::Numeric::Video) {
        texture->_videoMatrix = directVideoMatrix(desc, surface);
        texture->_chromaSite = directChromaSite(surface);
    }
    texture->layout = std::move(image);
    texture->backing = std::move(storage);
    directNoteHeapTexture(texture);
    return texture;
}

// A texture that gets its memory tile by tile, on addresses of its own.
static NAMDirectTexture* directSparseTexture(id<MTLDevice> device, MTLTextureDescriptor* desc, tex::Format format, uint32_t tileBytes,
                                             const char*& cause)
{
    if (!directSparseSupported()) {
        cause = "this kernel has no sparse resources";
        return nil;
    }
    if (!tileBytes || desc.storageMode != MTLStorageModePrivate) {
        cause = "a sparse texture has a sparse page size and private storage";
        return nil;
    }
    auto layout = directSparseLayout(desc, format, tileBytes, cause);
    if (!layout)
        return nil;
    auto sparse = std::make_shared<DirectSparse>(*layout, tileBytes);
    try {
        sparse->addresses = directSparseAddresses(layout->size_bytes());
    } catch (const std::exception&) {
        cause = "no addresses for a sparse texture of this size";
        return nil;
    }
    auto* texture = [NAMDirectTexture new];
    texture.device = device;
    texture.descriptor = [desc copy];
    texture.resourceOptions = desc.resourceOptions;
    texture->layout = std::move(*layout);
    texture->backing = sparse->addresses;
    texture->_sparse = std::move(sparse);
    return texture;
}

static native::Buffer directHeapView(id<MTLHeap> heap, const BufferHandle& view);

static DirectRange directBufferRange(__unsafe_unretained NAMDirectBuffer* buffer)
{
    return buffer->_range.get([&] {
        auto range = directStorage(buffer->backing, buffer->_iosurface);
        range.length = buffer->_length;
        return range;
    });
}

@implementation NAMDirectBuffer
- (void)dealloc
{
    if (_addressed.load(std::memory_order_relaxed))
        directObjectAddresses().remove(render::unwrap(backing.get()).gpu_address(), (__bridge const void*)self);
    if (!_iosurface)
        return;
    const auto key = std::tuple{IOSurfaceGetID(_iosurface), uintptr_t(IOSurfaceGetBaseAddress(_iosurface)),
                                IOSurfaceGetAllocSize(_iosurface)};
    backing.reset();
    {
        std::lock_guard lock(gDirectDeviceState->surfaceMutex);
        auto& cache = gDirectDeviceState->surfaceImports;
        const auto entry = cache.find(key);
        if (entry != cache.end() && entry->second.expired()) {
            cache.erase(entry);
            gDirectDeviceState->surfaceImportCount.store(cache.size(), std::memory_order_relaxed);
        }
    }
    CFRelease(_iosurface);
}
- (void)setIosurface:(IOSurfaceRef)surface
{
    if (_iosurface == surface)
        return;
    if (_iosurface)
        CFRelease(_iosurface);
    _iosurface = surface ? (IOSurfaceRef)CFRetain(surface) : nullptr;
}
- (IOSurfaceRef)iosurface { return _iosurface; }
- (IOSurfaceRef)_aneIOSurface { return _iosurface; }
- (native::Buffer)computeBinding
{
    // The allocation (including its heap lease or import owner) never changes.
    // Share its borrowed slice, not the per-dispatch range or cache state.
    auto& state = *gDirectDeviceState;
    if (state.statsEnabled)
        state.bindingRequests.fetch_add(1, std::memory_order_relaxed);
    std::call_once(_computeOnce, [&] {
        if (auto heap = self.heap) {
            _computeBacking = directHeapView(heap, backing);
            if (state.statsEnabled)
                state.heapViews.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        _computeBacking = render::unwrap(backing.get()).compute_binding(*state.backend->compute);
        if (state.statsEnabled)
            state.bindingCreations.fetch_add(1, std::memory_order_relaxed);
    });
    return _computeBacking;
}
- (void*)contents
{
    return self.storageMode == MTLStorageModePrivate ? nullptr :
           piano_render_buffer_contents(backing.get());
}
- (NSUInteger)allocatedSize { return _sparse ? directSparsePlaced(*_sparse) : self.length; }
- (uint64_t)gpuAddress
{
    const uint64_t address = render::unwrap(backing.get()).gpu_address();
    std::call_once(_addressOnce, [&] {
        directObjectAddresses().add(address, _length, self);
        _addressed.store(true, std::memory_order_release);
    });
    return address;
}
- (BOOL)directNamed { return _addressed.load(std::memory_order_acquire); }
- (void*)virtualAddress { return (void*)(uintptr_t)self.gpuAddress; }
- (NSUInteger)bufferOffset { return 0; }
- (DirectRange)directRange { return directBufferRange(self); }
- (render::BufferView)viewAt:(NSUInteger)offset length:(NSUInteger)length
{
    if (offset >= _length || length > _length - offset)
        throw std::out_of_range("Direct buffer view exceeds its Metal resource");
    return {render::unwrap(backing.get()), offset, length ? length : _length - offset};
}
- (void)didModifyRange:(NSRange)range { (void)range; }
- (void)addDebugMarker:(NSString*)marker range:(NSRange)range { (void)marker; (void)range; }
- (void)removeAllDebugMarkers {}
- (id<MTLBuffer>)remoteStorageBuffer { return nil; }
- (id<MTLBuffer>)newRemoteBufferViewForDevice:(id<MTLDevice>)device { (void)device; return nil; }
#ifdef __MAC_26_0
- (MTLBufferSparseTier)sparseBufferTier API_AVAILABLE(macos(26.0), ios(26.0))
{
    return _sparse ? MTLBufferSparseTier1 : MTLBufferSparseTierNone;
}
#else
- (NSInteger)sparseBufferTier { return _sparse ? 1 : 0; }
#endif
- (uint64_t)parentGPUAddress { return 0; }
- (uint64_t)parentGPUSize { return 0; }
- (void)setResponsibleProcess:(int)pid { (void)pid; }
- (id<MTLTexture>)newTextureViewWithDescriptor:(id)descriptor
{
    // A buffer has no parent texture geometry. A linear view needs a full
    // texture descriptor, using the same implicit pitch as no-copy textures.
    if (![descriptor isKindOfClass:MTLTextureDescriptor.class])
        return refuseDirectTexture("op=buffer_newTextureView", "missing Direct buffer texture view descriptor");
    MTLTextureDescriptor* desc = [descriptor copy];
    desc.storageMode = self.storageMode;
    char context[256];
    formatDirectTextureDetail(context, sizeof(context), "buffer_newTextureView", desc);
    const auto format = textureFactoryFormat(desc.pixelFormat, "buffer.newTextureViewWithDescriptor:");
    if (!format)
        return refuseDirectTexture(context, "unsupported Direct texture pixel format");
    const char* cause;
    const auto layout = tryDirectTextureLayout(desc, format->texture, cause);
    if (!layout)
        return refuseDirectTexture(context, cause);
    return [self newTextureWithDescriptor:desc offset:0 bytesPerRow:layout->mips().front().row_pitch];
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor*)desc offset:(NSUInteger)offset bytesPerRow:(NSUInteger)pitch
{
    char context[320], base[240];
    formatDirectTextureDetail(base, sizeof(base), "buffer_newTexture", desc);
    std::snprintf(context, sizeof(context), "%s offset=%lu pitch=%lu size=%lu",
                  base, (unsigned long)offset, (unsigned long)pitch, (unsigned long)self.length);
    if (!desc)
        return refuseDirectTexture(context, "missing Direct linear texture descriptor");
    const auto format = textureFactoryFormat(desc.pixelFormat, "buffer.newTextureWithDescriptor:offset:bytesPerRow:");
    if (!format)
        return refuseDirectTexture(context, "unsupported Direct texture pixel format");
    if ((!pitch && desc.textureType != MTLTextureTypeTextureBuffer) || offset >= self.length)
        return refuseDirectTexture(context, "invalid Direct linear texture offset or pitch");
    const char* cause;
    if (const auto codec = tex::video_codec(format->texture); codec && codec->planes > 1)
        return refuseDirectTexture(context, "a two-plane video format needs an IOSurface");
    auto layout = tryDirectTextureLayout(desc, format->texture, cause, false, offset, pitch);
    if (!layout)
        return refuseDirectTexture(context, cause);
    return metalTexture(self.device, desc, std::move(*layout), self, nullptr, 0, context);
}
// Core Animation's buffer-backed images (CA::OGL::MetalContext::copy_image_to_texture). A Direct linear texture is
// one 2D plane, whose image size is its rows; the texture call refuses any other type.
- (id<MTLTexture>)newLinearTextureWithDescriptor:(MTLTextureDescriptor*)desc offset:(NSUInteger)offset
                                     bytesPerRow:(NSUInteger)pitch bytesPerImage:(NSUInteger)imageBytes
{
    (void)imageBytes;
    return [self newTextureWithDescriptor:desc offset:offset bytesPerRow:pitch];
}
@end

// One standing slab for the render encoder's inline copies: 256 KiB in one BO, with its CPU mapping.
static constexpr uint64_t kDirectInlineSlabBytes = 256u << 10;

static std::shared_ptr<DirectInlineSlab> newDirectInlineSlab()
{
    auto slab = std::make_shared<DirectInlineStorage>();
    slab->backing = allocateMetal(kDirectInlineSlabBytes);
    slab->bytes = render::unwrap(slab->backing.get()).contents().data();
    slab->size = kDirectInlineSlabBytes & ~(uint64_t(DirectInlinePool::Limits{}.alignment) - 1);
    slab->offer();
    return slab;
}

// The copy setBytes:length:index:stage: makes, from the device's standing slabs. Nothing when the copy is not the pool's
// (larger than a range, every slab taken, a slab that could not be made): the caller then takes the BO of its own every
// copy took before, with that path's failure accounting.
//
// Until 12-19 each copy was such a BO. pad1, Weather with a static window (sample 12:41): four kernel calls on the render
// thread per copy (BoAlloc, BoMap, BoCpuMap and the CPU map) were 44 % of it, and the three at completion (the CPU unmap,
// BoCpuUnmap, BoFree) 43 % of the Direct worker.
static id<MTLBuffer> directInlineBuffer(id<MTLDevice> device, const void* bytes, NSUInteger length, NSUInteger options)
{
    static const bool enabled = [] {
        const char* setting = std::getenv("PIANO_DIRECT_INLINE_POOL");
        return !setting || std::strcmp(setting, "0") != 0;
    }();
    auto& state = *gDirectDeviceState;
    try {
        std::optional<DirectInlineRange> range;
        if (enabled)
            range = state.inlinePool.take(uint64_t(length), newDirectInlineSlab);
        if (!range) {
            if (state.statsEnabled && enabled)
                ++state.inlineFallbacks;
            return nil;
        }
        auto lease = std::make_shared<DirectInlineLease>(state.inlinePool, *range);
        auto* buffer = [NAMDirectBuffer new];
        buffer.device = device;
        buffer.resourceOptions = options;
        buffer.length = length;
        const auto& slab = *static_cast<DirectInlineStorage*>(range->slab.get());
        buffer->backing = {render::wrap(render::unwrap(slab.backing.get()).suballocate(
                                range->offset, range->bytes, std::move(lease))),
                           piano_render_buffer_destroy};
        // range->at() is in a standing slab (driver memory); the app's bytes can be Device memory.
        piano::a830::copy_from_mapped(range->at(), bytes, length);
        if (state.statsEnabled)
            ++state.inlineCopies;
        return buffer;
    } catch (const std::exception&) {
        // A lease made before the throw returned its range; the ordinary path reports the cause.
        return nil;
    }
}

// Keep the original pitch for CPU I/O and blits. Only bindings that require
// a hardware image pitch get a private, row-copied allocation.
static tex::TextureLayout directLinearSamplingLayout(const tex::TextureLayout& source)
{
    auto spec = source.spec();
    spec.type = tex::TextureType::d2;
    const auto& mip = source.mips().front();
    const auto& format = tex::format_info(spec.format);
    const uint32_t row = (mip.width + format.block_width - 1) / format.block_width * format.bytes;
    const uint32_t alignment = tex::linear_import_alignment(spec.format);
    spec.linear_import = tex::LinearImport{(row + alignment - 1) & ~(alignment - 1), 0, 0, 0, true};
    return tex::TextureLayout::create(spec);
}

static render::Blit directLinearUpload(const tex::TextureLayout& source, render::RenderBuffer buffer,
                                      const tex::TextureLayout& target, render::RenderBuffer destination)
{
    const auto& mip = source.mips().front();
    const auto& dstMip = target.mips().front();
    const auto& format = tex::format_info(source.spec().format);
    return {.source = {buffer, mip.offset, source.logical_end() - mip.offset},
            .destination = {destination, dstMip.offset, target.logical_end() - dstMip.offset},
            .row_bytes = (mip.width + format.block_width - 1) / format.block_width * format.bytes,
            .rows = (mip.height + format.block_height - 1) / format.block_height,
            .source_pitch = mip.row_pitch, .destination_pitch = dstMip.row_pitch,
            .byte_granular = true};
}

// A writable repacked import has one shadow for the whole compute encoder.
// Later dispatches bind the same storage, so a second tile or reader cannot
// restart from the stale IOSurface. The write-back is offered on every binding
// until a writable direct binding (or an argument snapshot) accepts it once.
struct DirectLinearShadow {
    DirectLinearShadow(const tex::TextureLayout& source, const render::RenderBuffer& buffer, render::Blit copy)
        : layout(source), storage(buffer), writeback(std::move(copy)) {}
    tex::TextureLayout layout;
    render::RenderBuffer storage;
    render::Blit writeback;
    bool writebackTaken = false;
};
using DirectLinearShadowCache = std::unordered_map<const void*, std::shared_ptr<DirectLinearShadow>>;
static thread_local DirectLinearShadowCache* directLinearShadowCache;
// Per-thread pending list, deliberately never destroyed: a thread_local
// object with a destructor needs an exit-time destructor (-Wexit-time-
// destructors). Every recording drains it, so only its capacity outlives a thread.
static std::vector<std::shared_ptr<DirectLinearShadow>>& directPendingLinearWritebacksList()
{
    static thread_local auto* pending = new std::vector<std::shared_ptr<DirectLinearShadow>>();
    return *pending;
}

struct DirectLinearShadowScope {
    DirectLinearShadowCache* previous;
    explicit DirectLinearShadowScope(DirectLinearShadowCache& cache)
        : previous(std::exchange(directLinearShadowCache, &cache)) {}
    ~DirectLinearShadowScope() { directLinearShadowCache = previous; }
};

static std::vector<render::Blit> takeDirectLinearWritebacks(bool publish = true)
{
    std::vector<render::Blit> result;
    for (const auto& shadow : std::exchange(directPendingLinearWritebacksList(), {})) {
        if (publish && !shadow->writebackTaken) {
            shadow->writebackTaken = true;
            result.push_back(shadow->writeback);
        }
    }
    return result;
}

static constexpr std::array directTextureSwizzleChannels{
    MTLTextureSwizzleRed, MTLTextureSwizzleGreen, MTLTextureSwizzleBlue, MTLTextureSwizzleAlpha,
    MTLTextureSwizzleZero, MTLTextureSwizzleOne,
};
static std::optional<tex::ComponentMapping> directSwizzle(MTLTextureSwizzleChannels channels)
{
    tex::ComponentMapping mapping;
    const MTLTextureSwizzle values[]{channels.red, channels.green, channels.blue, channels.alpha};
    for (unsigned i = 0; i < mapping.size(); ++i) {
        const auto found = std::ranges::find(directTextureSwizzleChannels, values[i]);
        if (found == directTextureSwizzleChannels.end())
            return std::nullopt;
        mapping[i] = tex::Swizzle(found - directTextureSwizzleChannels.begin());
    }
    return mapping;
}
static constexpr MTLTextureUsage directDefaultTextureUsage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite |
                                                            MTLTextureUsageRenderTarget | MTLTextureUsagePixelFormatView;

// Exported by IOSurface and Metal, in none of their headers: how a surface was made, and what Metal adds to that.
extern "C" const CFStringRef kIOSurfaceCreationProperties;
extern "C" const CFStringRef kMetalTexturePixelFormat, kMetalTextureType, kMetalTextureWidth, kMetalTextureHeight,
    kMetalTextureSwizzleKey;

@interface MTLSharedTextureHandle (NAMDirectSPI)
- (instancetype)initWithIOSurface:(IOSurfaceRef)surface label:(NSString*)label;
@end

@implementation NAMDirectTexture {
    NAMDirectTexture* _parentTexture;
    NSUInteger _parentRelativeLevel;
    NSUInteger _parentRelativeSlice;
    float _minLOD;
    std::atomic<int> _responsibleProcess;
}
- (instancetype)init
{
    if ((self = [super init]))
        _responsibleProcess = getpid();
    return self;
}
- (int)responsibleProcess { return _responsibleProcess.load(std::memory_order_relaxed); }
- (void)setResponsibleProcess:(int)pid { _responsibleProcess.store(pid, std::memory_order_relaxed); }
- (void)setLabel:(NSString*)label { [super setLabel:label]; }
- (uint64_t)protectionOptions { return [super protectionOptions]; }
- (void)setProtectionOptions:(uint64_t)options { [super setProtectionOptions:options]; }
- (IOSurfaceRef)_aneIOSurface { return _iosurface; }
- (BOOL)isAliasable
{
    return _parentTexture ? _parentTexture.isAliasable : _buffer ? _buffer.isAliasable : [super isAliasable];
}
- (void)dealloc
{
    if (_hasArgumentID.load(std::memory_order_relaxed))
        directForgetArgumentTexture(self);
    if (_iosurface) {
        backing.reset(); // The buffer can now remove the weak cache entry.
        CFRelease(_iosurface);
    }
}
- (MTLTextureType)textureType { return _descriptor.textureType; }
- (MTLPixelFormat)pixelFormat { return _descriptor.pixelFormat; }
- (NSUInteger)width { return _descriptor.width; }
- (NSUInteger)height { return _descriptor.height; }
- (NSUInteger)depth { return _descriptor.depth; }
- (NSUInteger)sampleCount { return _descriptor.sampleCount; }
- (NSUInteger)arrayLength { return _descriptor.arrayLength; }
- (NSUInteger)mipmapLevelCount { return _descriptor.mipmapLevelCount; }
// A descriptor left at MTLTextureUsageUnknown is answered by the system's texture with all four
// usages (measured on the system device, 2026-12-19: 0x17 for a plain, an IOSurface and a Core
// Animation drawable texture; an explicit usage is answered as given, a view answers its parent's).
// ShaderAtomic is not among them, though a shader's atomics on such a texture work here.
// Core Animation makes every CAMetalLayer drawable of a layer with framebufferOnly NO that way
// (`newTextureWithDescriptor:iosurface:plane:`, usage Unknown, private isDrawable), and Core Image
// reads the texture's usage before it renders: `-[CIRenderDestination initWithMTLTexture:commandBuffer:]`
// needs ShaderWrite (Photo Booth, Step 75: hundreds of "texture usage must include
// MTLTextureUsageShaderWrite. The destination is nil.").
- (MTLTextureUsage)usage
{
    return _descriptor.usage == MTLTextureUsageUnknown ? directDefaultTextureUsage : _descriptor.usage;
}
- (NSUInteger)allocatedSize { return _sparse ? directSparsePlaced(*_sparse) : backing ? layout->size_bytes() : 0; }
- (BOOL)isFramebufferOnly { return NO; }
// A handle carries the surface and nothing of the texture. What a peer opens is the image Metal recorded in the
// surface when it made it for newSharedTextureWithDescriptor:, always at plane 0, so a texture can be shared when
// it is that image, whether it is the texture first made, a view or another import. Any other texture would open
// as something else, and nothing opens a surface without a record.
- (BOOL)isShareable
{
    if (!_iosurface || _iosurfacePlane || _minLOD)
        return NO;
    NSDictionary* made = CFBridgingRelease(IOSurfaceCopyValue(_iosurface, kIOSurfaceCreationProperties));
    const auto recorded = [&](CFStringRef key, NSUInteger value) {
        return [made[(__bridge NSString*)key] isEqual:@(value)];
    };
    return recorded(kMetalTexturePixelFormat, self.pixelFormat) && recorded(kMetalTextureType, self.textureType) &&
           recorded(kMetalTextureWidth, self.width) && recorded(kMetalTextureHeight, self.height) &&
           recorded(kMetalTextureSwizzleKey, self.swizzleKey);
}
- (BOOL)isCompressed { return NO; }
- (BOOL)isSparse { return _sparse != nullptr; }
#ifdef __MAC_26_0
- (MTLTextureSparseTier)sparseTextureTier API_AVAILABLE(macos(26.0), ios(26.0))
{
    return _sparse ? MTLTextureSparseTier1 : MTLTextureSparseTierNone;
}
#else
- (NSInteger)sparseTextureTier { return _sparse ? 1 : 0; }
#endif
- (BOOL)allowGPUOptimizedContents { return NO; }
- (NSUInteger)rotation { return 0; }
// A view's levels count from its own first one.
- (NSUInteger)firstMipmapInTail
{
    return _sparse ? std::max(_sparse->tiles.tail_level, _absoluteView.base_mip) - _absoluteView.base_mip : 0;
}
- (NSUInteger)tailSizeInBytes { return _sparse ? NSUInteger(_sparse->tiles.tail_tiles) * _sparse->tiles.tile_bytes : 0; }
- (uint64_t)gpuAddress { return backing ? render::unwrap(backing.get()).gpu_address() + self.bufferOffset : 0; }
- (NSUInteger)numFaces
{
    return (self.textureType == MTLTextureTypeCube || self.textureType == MTLTextureTypeCubeArray) ? 6 : 1;
}
// MTLTextureSPI, read by OpenGL's renderer as "generate the levels with the CPU" (its other path is the blit
// encoder's generateMipmapsForTexture:). Measured on Apple's device of this Mac (27.2.1): 0 for every kind
// tried (RGBA8 with 1, 4 and 7 levels, shared, managed and private, NPOT, every usage, BGRA8, sRGB, R8,
// R32Uint, RGBA16F, Depth32F, BC1, array, 3D, cube). The earlier answer (levels, not multisample, not
// compressed) sent glGenerateMipmap down that other path, whose test failed and ended the process
// (std::vector __throw_length_error in gldGenerateTexMipmaps, bundle host case dm-97).
- (BOOL)canGenerateMipmapLevels { return NO; }
- (NSUInteger)colorSpaceConversionMatrix { return _videoMatrix; }
- (NSUInteger)compressionFeedback { return 0; }
- (NSUInteger)compressionFootprint { return 0; }
- (void)didModifyData {}
- (id<MTLTexture>)remoteStorageTexture { return nil; }
- (id<MTLTexture>)newRemoteTextureViewForDevice:(id<MTLDevice>)device
{
    (void)device;
    [self unsupported:_cmd];
    char context[320];
    formatDirectTextureDetail(context, sizeof(context), "newRemoteTextureView", _descriptor);
    return refuseDirectTexture(context, "unsupported Direct remote texture view");
}
- (MTLSharedTextureHandle*)newSharedTextureHandle
{
    if (!self.isShareable) {
        [self unsupported:_cmd];
        return nil;
    }
    return [[MTLSharedTextureHandle alloc] initWithIOSurface:_iosurface label:self.label];
}
- (DirectRange)directRange
{
    return backing ? _range.get([&] { return [self storageRange]; }) : DirectRange{};
}
- (DirectRange)storageRange
{
    auto range = directStorage(backing, _iosurface ?: _buffer.iosurface);
    range.drawable = self.isDrawable;
    // Every plane of a video texture is its memory.
    if (tex::format_info(layout->spec().format).numeric == tex::Numeric::Video)
        return range;
    // Shader accesses can touch both the flag and color runs independently.
    // Use the root span for UBWC, including a view into the linear mip tail.
    if ((_rootTexture ?: self)->layout->flag_layer_stride())
        return range;
    const auto& last = layout->mips().back();
    range.stride = layout->layer_stride(0);
    range.layers = self.arrayLength;
    range.offset = self.bufferOffset;
    // The final A8 row can end at its last texel, before the padded pitch.
    range.length = std::min(range.length, last.offset + last.slice_bytes * last.depth) - range.offset;
    return range;
}
- (void*)virtualAddress
{
    return backing ? (void*)(uintptr_t)(render::unwrap(backing.get()).gpu_address() + self.bufferOffset) : nullptr;
}
- (id<MTLResource>)rootResource
{
    return _buffer ? (id<MTLResource>)_buffer : _rootTexture;
}
- (id<MTLTexture>)parentTexture { return _parentTexture; }
- (NSUInteger)parentRelativeLevel { return _parentRelativeLevel; }
- (NSUInteger)parentRelativeSlice { return _parentRelativeSlice; }
- (float)minLOD { return _minLOD; }
- (MTLTextureSwizzleChannels)swizzle
{
    const auto channels = layout->swizzle();
    return MTLTextureSwizzleChannelsMake(directTextureSwizzleChannels[unsigned(channels[0])],
        directTextureSwizzleChannels[unsigned(channels[1])], directTextureSwizzleChannels[unsigned(channels[2])],
        directTextureSwizzleChannels[unsigned(channels[3])]);
}
// MTLTextureSPI's swizzle key is the four channels as bytes, red first: Metal's own
// MTLTextureSwizzleKeyToChannels is a single return, the key and MTLTextureSwizzleChannels have one layout,
// and __mtlValidateMTLTextureSwizzleKey checks each byte against the six swizzles. OpenGL's renderer asks
// every texture it binds (pad1, Step 3.6.74: `missing ... NAMDirectTexture selector=swizzleKey`).
- (unsigned int)swizzleKey
{
    const auto channels = self.swizzle;
    return unsigned(channels.red) | unsigned(channels.green) << 8 | unsigned(channels.blue) << 16 |
           unsigned(channels.alpha) << 24;
}
- (id<MTLTexture>)textureViewWithFormat:(MTLPixelFormat)format type:(MTLTextureType)type
                                 levels:(NSRange)levels slices:(NSRange)slices
                                swizzle:(MTLTextureSwizzleChannels)swizzle minLOD:(float)minLOD site:(const char*)site
{
    const char* op = (site && std::strstr(site, "Descriptor")) ? "newTextureViewDescriptor" : "newTextureView";
    const bool validShift = levels.location < self.mipmapLevelCount && levels.location < 64;
    const NSUInteger viewWidth = validShift ? std::max<NSUInteger>(1, self.width >> levels.location) : 0;
    const NSUInteger viewHeight = validShift ? std::max<NSUInteger>(1, self.height >> levels.location) : 0;
    const NSUInteger viewDepth = validShift ? std::max<NSUInteger>(1, self.depth >> levels.location) : 0;
    char context[512];
    std::snprintf(context, sizeof(context),
                  "op=%s type=%s format=%lu usage=0x%lx storage=%s width=%lu height=%lu depth=%lu "
                  "layers=%lu mips=%lu samples=%lu parent_type=%s parent_format=%lu "
                  "parent_mips=%lu parent_layers=%lu levels=%lu+%lu slices=%lu+%lu min_lod=%.3g",
                  op,
                  piano::direct::texture_type_name(static_cast<uint64_t>(type)),
                  (unsigned long)format,
                  (unsigned long)self.usage,
                  piano::direct::storage_mode_name(static_cast<uint64_t>(self.storageMode)),
                  (unsigned long)viewWidth, (unsigned long)viewHeight, (unsigned long)viewDepth,
                  (unsigned long)slices.length, (unsigned long)levels.length, (unsigned long)self.sampleCount,
                  piano::direct::texture_type_name(static_cast<uint64_t>(self.textureType)),
                  (unsigned long)self.pixelFormat,
                  (unsigned long)self.mipmapLevelCount, (unsigned long)self.arrayLength,
                  (unsigned long)levels.location, (unsigned long)levels.length,
                  (unsigned long)slices.location, (unsigned long)slices.length,
                  minLOD);
    const auto viewFormat = textureFactoryFormat(format, site);
    if (!viewFormat)
        return refuseDirectTexture(context, "unsupported Direct texture view pixel format");
    // The blocks of a compressed surface are BGRA8's, and the display decodes them as such.
    if (viewFormat->texture != tex::Format::bgra8_unorm && viewFormat->texture != tex::Format::bgra8_srgb &&
        directSurfacePixels(_iosurface).compressed())
        return refuseDirectTexture(context, "Direct texture view format differs from the compressed IOSurface's");
    try {
        const bool multisample = self.textureType == MTLTextureType2DMultisample ||
                                 self.textureType == MTLTextureType2DMultisampleArray;
        const bool parent1D = self.textureType == MTLTextureType1D ||
                              self.textureType == MTLTextureType1DArray;
        const bool parent2D = self.textureType == MTLTextureType2D ||
                              self.textureType == MTLTextureType2DArray || multisample;
        const bool oneD = parent1D && type == MTLTextureType1D;
        const bool oneDArray = parent1D && type == MTLTextureType1DArray;
        const bool twoD = parent2D && type == (multisample ? MTLTextureType2DMultisample : MTLTextureType2D);
        const bool array = parent2D && type == (multisample ? MTLTextureType2DMultisampleArray : MTLTextureType2DArray);
        // A cube's six faces are its slices: Metal's arrayLength counts cubes, a view's slice
        // range counts faces (Desk View on Step 74: cube, 5 levels, levels 1+1, slices 0+6).
        const bool parentCube = self.textureType == MTLTextureTypeCube ||
                                self.textureType == MTLTextureTypeCubeArray;
        const NSUInteger faceCount = self.numFaces * self.arrayLength;
        const bool volume = type == MTLTextureType3D && self.textureType == MTLTextureType3D;
        // Metal's view table also reads six layers of a 2D array as a cube (W-136; the Mac's validation takes a
        // 2DArray -> Cube view; Turnip's CUBE_COMPATIBLE image views the same layers).
        const bool cubeSource = parentCube || self.textureType == MTLTextureType2DArray;
        const bool cube = cubeSource && type == MTLTextureTypeCube;
        const bool cubeArray = cubeSource && type == MTLTextureTypeCubeArray;
        // Metal's view table also reads a cube's faces as 2D layers.
        const bool cubeLayer2D = parentCube && type == MTLTextureType2D;
        const bool cubeLayerArray = parentCube && type == MTLTextureType2DArray;
        // A texture buffer only as another texture buffer, over the same bytes (Unreal Engine reads the buffers of
        // its scene in two formats).
        const bool texels = self.textureType == MTLTextureTypeTextureBuffer && type == MTLTextureTypeTextureBuffer;
        if (!backing || (!oneD && !oneDArray && !twoD && !array && !volume && !cube && !cubeArray && !texels &&
                         !cubeLayer2D && !cubeLayerArray) || !std::isfinite(minLOD) ||
            !levels.length || levels.location >= self.mipmapLevelCount ||
            levels.length > self.mipmapLevelCount - levels.location ||
            !slices.length || slices.location >= faceCount ||
            slices.length > faceCount - slices.location ||
            // A cube or a cube array view takes whole cubes (Metal: "newSliceRange.length must be
            // a multiple of (6)", any start face); a 2D view of a face is one slice.
            ((cube || cubeArray) && slices.length % 6) || (cubeLayer2D && slices.length != 1))
            throw std::invalid_argument("invalid Direct texture view type, range or storage");
        const auto channels = directSwizzle(swizzle);
        if (!channels)
            throw std::invalid_argument("unknown Metal texture swizzle");
        const auto root = _rootTexture ?: self;
        const auto viewType = volume ? tex::TextureType::d3 :
                              texels ? tex::TextureType::buffer :
                              oneD ? tex::TextureType::d1 :
                              oneDArray ? tex::TextureType::d1_array :
                              cube ? tex::TextureType::cube :
                              cubeArray ? tex::TextureType::cube_array :
                              // A face view samples with (u, v, layer), so it keeps the array class.
                              array || cubeLayerArray || cubeLayer2D ? tex::TextureType::d2_array :
                              tex::TextureType::d2;
        const tex::TextureView absoluteView{
            .type = viewType,
            .base_mip = _absoluteView.base_mip + u32(levels.location), .mip_count = u32(levels.length),
            .base_layer = _absoluteView.base_layer + u32(slices.location), .layer_count = u32(slices.length),
            .min_lod_clamp = std::max(minLOD + float(_absoluteView.base_mip), _absoluteView.min_lod_clamp),
            .swizzle = *channels,
        };
        auto sublayout = root->layout->subview(viewFormat->texture, absoluteView);
        if (_buffer && sublayout.spec().format != tex::Format::a8_unorm)
            sublayout = sublayout.bounded(_buffer.length);
        auto* result = [NAMDirectTexture new];
        result.device = self.device;
        result.descriptor = [_descriptor copy];
        result.descriptor.pixelFormat = format;
        result.descriptor.textureType = type;
        result.descriptor.width = sublayout.spec().width;
        result.descriptor.height = sublayout.spec().height;
        result.descriptor.depth = sublayout.spec().depth;
        result.descriptor.mipmapLevelCount = sublayout.spec().mip_levels;
        // The layout counts faces; Metal counts cubes for the cube types.
        result.descriptor.arrayLength = cube || cubeArray ? sublayout.spec().layers / 6 : sublayout.spec().layers;
        result.resourceOptions = self.resourceOptions;
        result.buffer = _buffer;
        result.drawable = self.isDrawable;
        result.heap = self.heap;
        result.heapOffset = self.heapOffset;
        result.iosurface = _iosurface ? (IOSurfaceRef)CFRetain(_iosurface) : nullptr;
        result.iosurfacePlane = _iosurfacePlane;
        result->layout = sublayout;
        result->backing = backing;
        result->_parentTexture = self;
        result->_rootTexture = root;
        result->_sparse = _sparse;
        result->_absoluteView = absoluteView;
        result->_parentRelativeLevel = levels.location;
        result->_parentRelativeSlice = slices.location;
        result->_minLOD = minLOD;
        result->_videoMatrix = _videoMatrix;
        result->_chromaSite = _chromaSite;
        directNoteHeapTexture(result);
        return result;
    } catch (const std::exception& e) {
        return refuseDirectTexture(context, e.what());
    }
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)format
{
    return [self newTextureViewWithPixelFormat:format textureType:self.textureType
        levels:NSMakeRange(0, self.mipmapLevelCount) slices:NSMakeRange(0, self.numFaces * self.arrayLength)];
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)format textureType:(MTLTextureType)type
                                        levels:(NSRange)levels slices:(NSRange)slices
{
    return [self newTextureViewWithPixelFormat:format textureType:type levels:levels slices:slices swizzle:self.swizzle];
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)format textureType:(MTLTextureType)type
                                        levels:(NSRange)levels slices:(NSRange)slices
                                       swizzle:(MTLTextureSwizzleChannels)swizzle
{
    return [self textureViewWithFormat:format type:type levels:levels slices:slices swizzle:swizzle minLOD:0
                                 site:"texture.newTextureViewWithPixelFormat:"];
}
- (id<MTLTexture>)newTextureViewWithDescriptor:(MTLTextureViewDescriptor*)descriptor API_AVAILABLE(macos(26.0))
{
    if (!descriptor) {
        char context[384];
        std::snprintf(context, sizeof(context),
                      "op=newTextureViewDescriptor desc=null parent_type=%s parent_format=%lu "
                      "usage=0x%lx storage=%s width=%lu height=%lu depth=%lu layers=%lu mips=%lu samples=%lu",
                      piano::direct::texture_type_name(static_cast<uint64_t>(self.textureType)),
                      (unsigned long)self.pixelFormat,
                      (unsigned long)self.usage,
                      piano::direct::storage_mode_name(static_cast<uint64_t>(self.storageMode)),
                      (unsigned long)self.width, (unsigned long)self.height, (unsigned long)self.depth,
                      (unsigned long)self.arrayLength, (unsigned long)self.mipmapLevelCount,
                      (unsigned long)self.sampleCount);
        return refuseDirectTexture(context, "missing Direct texture view descriptor");
    }
    float minLOD = 0;
    if (@available(macOS 27.0, *))
        minLOD = descriptor.minLOD;
    return [self textureViewWithFormat:descriptor.pixelFormat type:descriptor.textureType
        levels:descriptor.levelRange slices:descriptor.sliceRange swizzle:descriptor.swizzle minLOD:minLOD
        site:"texture.newTextureViewWithDescriptor:"];
}
- (NSUInteger)bufferOffset
{
    return directSpan(self, 0, 0, 0).sub.offset;
}
- (NSUInteger)bufferBytesPerRow
{
    const auto span = directSpan(self, 0, 0, 0);
    if (!span.rootLayout)
        return 0;
    const auto& imported = span.rootLayout->spec().linear_import;
    return imported && imported->row_pitch ? imported->row_pitch : span.sub.row_pitch;
}
- (piano_render_texture_desc)sampledDescriptor
{
    if (!backing)
        throw std::invalid_argument("Direct sampled texture has no backing");
    // The C encoder rebuilds the allocation layout. Give it root geometry
    // and select the absolute range once, including for nested mip views.
    const auto& spec = (_rootTexture ?: self)->layout->spec();
    // A multisample or memoryless XR texture is stored in its companion's format.
    const auto coded = tex::video_codec(tex::metalKey(u32(self.pixelFormat)).value());
    const bool linearized = coded && !tex::video_codec(layout->spec().format);
    piano_render_texture_desc desc{{backing.get(), 0, 0},
                                   linearized ? tex::format_info(layout->spec().format).metal : u32(self.pixelFormat), spec.width, spec.height,
                                   spec.mip_levels, spec.layers, spec.samples, uint32_t(spec.mode)};
    desc.type = uint32_t(spec.type) + 1;
    // The view's own class when it is not the root's: a face view of a cube samples with (u, v, layer), the array
    // class; six layers of a 2D array sample as a cube (W-136). The root keeps its type for the layout.
    const auto cubeClass = [](tex::TextureType type) {
        return type == tex::TextureType::cube || type == tex::TextureType::cube_array;
    };
    const auto viewType = layout->spec().type;
    if (cubeClass(viewType) != cubeClass(spec.type))
        desc.view_type = uint32_t(cubeClass(viewType) ? viewType : tex::TextureType::d2_array) + 1;
    desc.base_mip = _absoluteView.base_mip;
    desc.mip_count = u32(self.mipmapLevelCount);
    if (spec.type == tex::TextureType::d3) {
        desc.volume_depth = spec.depth;
    } else {
        desc.base_layer = _absoluteView.base_layer;
        desc.layer_count = u32(layout->spec().layers);
    }
    const auto swizzle = layout->swizzle();
    for (unsigned i = 0; i < swizzle.size(); ++i)
        desc.swizzle[i] = uint8_t(swizzle[i]) + 1;
    desc.every_level_tiled = spec.every_level_tiled;
    if (spec.linear_import) {
        const auto& root = *(_rootTexture ?: self)->layout;
        desc.memory.length = std::min<uint64_t>(root.size_bytes(), _buffer.length);
        desc.row_pitch = root.mips().front().row_pitch;
        desc.plane_offset = spec.linear_import->offset;
    }
    return desc;
}
- (piano_render_surface)renderSurface:(NSUInteger)level slice:(NSUInteger)slice
{
    const bool volume = layout && layout->spec().type == tex::TextureType::d3;
    const auto span = directSpan(self, level, volume ? 0 : slice, volume ? slice : 0);
    if (!span.rootLayout)
        return {};
    const auto& sub = span.sub;
    piano_render_surface surface{{}, sub.stride, sub.row_pitch, span.located.mode != tex::LayoutMode::linear,
                                 {}, 0, 0, span.plane.end - span.plane.begin};
    if (!span.backing)
        return surface;

    // A layered pass can use the remaining slices of this view. The per-layer
    // limit keeps edge stores out of the other mips between successive faces.
    // The range still ends at the backing end, a DMA bound, so every layer that
    // the attachment can address stays inside the backing.
    const auto remaining = (volume ? span.located.depth : span.view.layer_count) - slice - 1;
    surface.memory = {span.backing.get(), sub.offset,
                      std::min(remaining * sub.stride + surface.layer_bytes, span.backingEnd - sub.offset)};
    if (sub.flag_bytes) {
        surface.flags = {span.backing.get(), sub.flag_offset,
                         remaining * sub.flag_stride + span.flags.end - span.flags.begin};
        surface.flag_layer_stride = sub.flag_stride;
        surface.flag_row_pitch = sub.flag_pitch;
    }
    // piano_render_begin copies RenderBuffer ownership into the recorded pass.
    return surface;
}
- (bool)shaderStorageWritable
{
    return _storageWritable.get([&] { return [self storageWritableByShaders]; });
}
- (bool)storageWritableByShaders
{
    const auto format = directFormat(self.pixelFormat);
    return format && directShaderWritable(format->texture, self.usage);
}
- (native::Texture2D)computeTexture:(native::Engine&)engine upload:(std::optional<render::Blit>&)upload
                          writable:(bool&)writable
{
    const auto format = directFormat(self.pixelFormat);
    // A multisampled texture binds as any other: its layout carries the sample count and tex::pack_texture packs
    // it (conformance D05; Metal kernels read texture2d_ms, they cannot write it).
    if (!format || !backing)
        throw std::invalid_argument("unsupported Direct compute image");
    // A storage write also takes BlockWritesOnly: without it the capture's `dst` was bound read-only and the engine
    // refused every backdrop command buffer Core Animation committed (Step 3.6.76's Apple4 answer moved the backdrop
    // blur to that compute path). usage never answers Unknown (see -usage), and the default it resolves to carries
    // ShaderWrite.
    const bool storageWritable = [self shaderStorageWritable];
    auto bo = render::unwrap(backing.get());
    const auto* sampling = &*layout;
    std::optional<render::SampledTexture> staged;
    std::optional<tex::TextureLayout> repacked;
    if (layout->needs_linear_repack()) {
        std::shared_ptr<DirectLinearShadow> shared;
        const void* key = (__bridge const void*)self;
        if (storageWritable && directLinearShadowCache) {
            if (auto found = directLinearShadowCache->find(key); found != directLinearShadowCache->end())
                shared = found->second;
        }
        if (shared) {
            // Reuse both the allocation and its already staged contents. In
            // particular, do not copy the import over an earlier tile again.
            bo = shared->storage;
            sampling = &shared->layout;
        } else {
            repacked = directLinearSamplingLayout(*layout).subview(format->texture, {
                .type = layout->spec().type, .min_lod_clamp = layout->min_lod_clamp(), .swizzle = layout->swizzle()});
            auto shadow = render::unwrap(gDirectDeviceState->backend->render).allocate(repacked->size_bytes());
            upload = directLinearUpload(*layout, bo, *repacked, shadow);
            if (storageWritable) {
                // Only logical rows round-trip. Never publish shadow pitch
                // padding into the caller's IOSurface padding.
                auto writeback = directLinearUpload(*repacked, shadow, *layout, bo);
                shared = std::make_shared<DirectLinearShadow>(*repacked, shadow, std::move(writeback));
                if (directLinearShadowCache)
                    directLinearShadowCache->emplace(key, shared);
            }
            bo = std::move(shadow);
            sampling = &*repacked;
        }
        if (shared && !shared->writebackTaken) {
            bo = shared->storage;
            sampling = &shared->layout;
            directPendingLinearWritebacksList().push_back(std::move(shared));
        }
    } else if (format->texture == tex::Format::a8_unorm && bo.size() < layout->size_bytes()) {
        staged.emplace(render::SampledTexture{{bo}, *layout, {}});
        auto& renderer = render::unwrap(gDirectDeviceState->backend->render);
        upload = renderer.stage_a8(*staged);
        bo = staged->storage.buffer;
        sampling = &staged->layout;
    }
    const auto descriptors = tex::pack_texture(*sampling, {}, {bo.gpu_address(), bo.size()});
    NativeAdrenoDirectImage image{bo.gpu_address(), bo.size(), u32(self.width), u32(self.height),
                                  sampling->mips().front().row_pitch, u32(self.pixelFormat), storageWritable};
    writable = image.writable;
    std::copy(descriptors.sampled.begin(), descriptors.sampled.end(), image.sampled);
    std::copy(descriptors.storage.begin(), descriptors.storage.end(), image.storage);
    return engine.borrow_texture_2d(format->compute, image, bo.compute_binding(engine, !image.writable), sampling, bo.contents().data());
}
- (void)transferRegion:(MTLRegion)region level:(NSUInteger)level slice:(NSUInteger)slice bytes:(void*)bytes
               rowPitch:(NSUInteger)pitch imagePitch:(NSUInteger)image upload:(bool)upload
{
    if (!bytes || !backing || self.storageMode == MTLStorageModePrivate)
        throw std::invalid_argument("Direct CPU texture I/O requires CPU-visible storage");
    auto [o, size] = region;
    const auto codec = tex::video_codec(layout->spec().format);
    const bool pvrtc = codec && codec->kind == PIANO_VIDEO_PVRTC;
    if (pvrtc) {
        // Metal: a PVRTC region is the whole level, its blocks in Morton order and both pitches zero.
        if (level >= self.mipmapLevelCount || o.x || o.y || size.width != std::max<NSUInteger>(1, self.width >> level) ||
            size.height != std::max<NSUInteger>(1, self.height >> level))
            throw std::invalid_argument("a PVRTC region covers its whole mipmap level");
        pitch = image = 0;
    }
    auto transfer = tex::Transfer::region(*layout, u32(level), u32(slice), u32(o.x), u32(o.y), u32(o.z),
                                         u32(size.width), u32(size.height), u32(size.depth), pitch, image);
    if (transfer.size > UINTPTR_MAX - uintptr_t(bytes))
        throw std::out_of_range("Direct CPU texture transfer exceeds address space");
    std::vector<uint64_t> rows(pvrtc ? transfer.size / 8 : 0); // the blocks in rows, as the texture and blits have them
    const auto reorder = [&](bool to_rows) {
        const auto width = codec->elements(0, u32(size.width));
        for (size_t i = 0; i < rows.size(); ++i) {
            auto* block = static_cast<char*>(bytes) + 8 * tex::pvrtc_block_order(u32(i % width), u32(i / width));
            std::memcpy(to_rows ? static_cast<void*>(&rows[i]) : block, to_rows ? block : static_cast<const void*>(&rows[i]), 8);
        }
    };
    if (pvrtc && upload)
        reorder(true);
    if (!upload) {
        // A committed writer may still be in the frontend FIFO, so a kernel
        // fence wait alone cannot make its result visible to getBytes.
        auto& state = *gDirectDeviceState;
        const auto range = [self directRange];
        std::unique_lock lock(state.inflightMutex);
        const auto through = state.committedSerial;
        if (!state.inflightDone.wait_for(lock, directLongWaitLimit, [&] {
                return !state.pending(range, true, through);
            })) {
            lock.unlock();
            state.resource.timeout();
            throw std::runtime_error("Direct CPU texture read timed out waiting for committed writes");
        }
    }
    auto& renderer = render::unwrap(gDirectDeviceState->backend->render);
    piano::a830::driver_stats::CpuCopyScope copy(upload ? piano::a830::driver_stats::CpuCopy::replace
                                                        : piano::a830::driver_stats::CpuCopy::get_bytes, transfer.size);
    renderer.transfer_texture(transfer, render::unwrap(backing.get()), pvrtc ? static_cast<void*>(rows.data()) : bytes, upload);
    if (pvrtc && !upload)
        reorder(false);
}
- (void)replaceRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level slice:(NSUInteger)slice withBytes:(const void*)bytes
          bytesPerRow:(NSUInteger)pitch bytesPerImage:(NSUInteger)image
{
    try {
        [self transferRegion:region level:level slice:slice bytes:const_cast<void*>(bytes)
                    rowPitch:pitch imagePitch:image upload:true];
    }
    catch (const std::exception& e) { fprintf(stderr, "native-metal direct: %s\n", e.what()); }
}
- (void)replaceRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level withBytes:(const void*)bytes bytesPerRow:(NSUInteger)pitch
{
    [self replaceRegion:region mipmapLevel:level slice:0 withBytes:bytes bytesPerRow:pitch bytesPerImage:0];
}
- (void)getBytes:(void*)bytes bytesPerRow:(NSUInteger)pitch bytesPerImage:(NSUInteger)image fromRegion:(MTLRegion)region
      mipmapLevel:(NSUInteger)level slice:(NSUInteger)slice
{
    try {
        [self transferRegion:region level:level slice:slice bytes:bytes rowPitch:pitch imagePitch:image upload:false];
    }
    catch (const std::exception& e) { fprintf(stderr, "native-metal direct: %s\n", e.what()); }
}
- (void)getBytes:(void*)bytes bytesPerRow:(NSUInteger)pitch fromRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level
{
    [self getBytes:bytes bytesPerRow:pitch bytesPerImage:0 fromRegion:region mipmapLevel:level slice:0];
}
@end

struct PianoNamAirLibrary;
using DirectAirLibrary = std::shared_ptr<PianoNamAirLibrary>;

extern "C" {
PianoNamAirLibrary* piano_nam_air_library_create(const void*, size_t);
void piano_nam_air_library_destroy(PianoNamAirLibrary*);
const void* piano_nam_air_library_hash(const PianoNamAirLibrary*);
const void* piano_nam_air_library_bytes(const PianoNamAirLibrary*);
void piano_nam_air_library_functions(const PianoNamAirLibrary*, void*,
                                     void (*)(void*, const void*, size_t, uint32_t));
bool piano_nam_air_dynamic_library(const PianoNamAirLibrary*, bool, void*,
                                   void (*)(void*, const void*, size_t));
void piano_nam_air_hash_stats(uint64_t*, uint64_t*);
}

static DirectAirLibrary parseDirectAirLibrary(NSData* bytes)
{
    auto* parsed = piano_nam_air_library_create(bytes.bytes, bytes.length);
    return parsed ? DirectAirLibrary(parsed, piano_nam_air_library_destroy) : DirectAirLibrary{};
}

// The SHA-256 of the library's bytes, valid while the library lives. Pipeline keys name a library by it.
static const uint8_t* directContentHash(const DirectAirLibrary& parsed)
{
    return parsed ? static_cast<const uint8_t*>(piano_nam_air_library_hash(parsed.get())) : nullptr;
}

static NSData* directAirBytes(const DirectAirLibrary& parsed, size_t length)
{
    auto owner = parsed;
    return [[NSData alloc] initWithBytesNoCopy:
        const_cast<void*>(piano_nam_air_library_bytes(parsed.get())) length:length
        deallocator:^(void*, NSUInteger) { (void)owner; }];
}

@interface NAMDirectDynamicLibrary : NAMDirectObject <MTLDynamicLibrary>
@property(nonatomic,strong) NSString* installName;
@property(nonatomic,copy) NSData* bytes;
@property(nonatomic,copy) NSArray<NAMDirectDynamicLibrary*>* dependencies;
@property(nonatomic) DirectAirLibrary parsedAIR;
@end

@interface NAMDirectFunction : NAMDirectObject <MTLFunction>
@property(nonatomic,strong) NSString* name;
@property(nonatomic,copy) NSString* entryName;
@property(nonatomic) MTLFunctionType functionType;
@property(nonatomic,copy) NSArray<NAMDirectDynamicLibrary*>* dependencies;
@property(nonatomic,strong) NSData* libraryBytes;
@property(nonatomic) DirectAirLibrary parsedAIR;
@property(nonatomic,strong) NSArray* constants;
@end
static NSData* directFunctionBitcode(NAMDirectFunction* function);

@implementation NAMDirectFunction {
    std::mutex _bitcodeMutex;
    std::condition_variable _bitcodeReady;
    bool _buildingBitcode;
    dispatch_data_t _bitcode;
}
- (MTLFunctionOptions)options { return MTLFunctionOptionNone; }
- (id<MTLFunctionHandle>)functionHandle
{
    if (@available(macOS 26.0, *))
        return [self.device functionHandleWithFunction:self];
    return nil;
}
- (dispatch_data_t)bitcodeData
{
    std::unique_lock lock(_bitcodeMutex);
    _bitcodeReady.wait(lock, [&] { return !_buildingBitcode; });
    if (_bitcode)
        return _bitcode;
    _buildingBitcode = true;
    lock.unlock();

    dispatch_data_t result = nil;
    @try {
        NSData* bytes = directFunctionBitcode(self);
        if (bytes.length)
            result = dispatch_data_create(bytes.bytes, bytes.length, nullptr, ^{ (void)bytes; });
    } @finally {
        lock.lock();
        _bitcode = result;
        _buildingBitcode = false;
        lock.unlock();
        _bitcodeReady.notify_all();
    }
    return result;
}
@end

@interface MTLFunctionConstantValues (NAMDirectConstantAccess)
- (NSArray*)newIndexedConstantArray;
- (NSArray*)newNamedConstantArray;
@end

@protocol NAMDirectConstantValue
- (NSUInteger)dataType;
- (void*)data;
- (NSUInteger)index;
- (NSString*)name;
@end

static bool returnType(id object, SEL selector, const char* expected)
{
    auto* signature = [(NSObject*)object methodSignatureForSelector:selector];
    return signature && signature.numberOfArguments == 2 && !std::strcmp(signature.methodReturnType, expected);
}

static size_t constantSize(NSUInteger type)
{
    constexpr std::pair<unsigned, unsigned> types[] = {{3,4}, {16,2}, {29,4}, {33,4}, {37,2}, {41,2},
                                                      {45,1}, {49,1}, {53,1}, {81,8}, {85,8}, {121,2}};
    for (const auto [first, bytes] : types)
        if (type >= first && type - first < 4)
            return (type - first + 1) * bytes;
    return 0;
}

static NSArray* copyConstants(MTLFunctionConstantValues* values)
{
    if (!values)
        return @[];
    auto* snapshot = (MTLFunctionConstantValues*)[values copy];
    if (!returnType(snapshot, @selector(newIndexedConstantArray), @encode(id)) ||
        !returnType(snapshot, @selector(newNamedConstantArray), @encode(id)))
        throw std::invalid_argument("unavailable Metal function constant accessors");
    NSArray* indexed = [snapshot newIndexedConstantArray];
    NSArray* named = [snapshot newNamedConstantArray];
    auto* constants = [NSMutableArray arrayWithCapacity:indexed.count + named.count];
    for (NSArray* group in @[indexed ?: @[], named ?: @[]]) {
        for (id<NAMDirectConstantValue> value in group) {
            const bool byName = group == named;
            if (!returnType(value, @selector(dataType), @encode(NSUInteger)) ||
                !returnType(value, @selector(data), @encode(void*)) ||
                !returnType(value, byName ? @selector(name) : @selector(index), byName ? @encode(id) : @encode(NSUInteger)))
                throw std::invalid_argument("unsupported Metal function constant value ABI");
            const auto bytes = constantSize(value.dataType);
            if (!bytes || !value.data)
                throw std::invalid_argument("unsupported Metal function constant data type");
            id key = byName ? (id)value.name : @(value.index);
            if (!key)
                throw std::invalid_argument("missing Metal function constant name");
            [constants addObject:@[key, @(value.dataType), [NSData dataWithBytes:value.data length:bytes]]];
        }
    }
    return [constants copy];
}

static std::vector<piano_render_constant> renderConstants(NAMDirectFunction* function)
{
    std::vector<piano_render_constant> constants;
    for (NSArray* item in function.constants) {
        id key = item[0];
        NSData* bytes = item[2];
        const bool named = [key isKindOfClass:NSString.class];
        constants.push_back({named ? 0 : u32([key unsignedIntegerValue]), [item[1] unsignedIntValue],
                             bytes.bytes, bytes.length, named ? [(NSString*)key UTF8String] : nullptr});
    }
    return constants;
}

static std::vector<native::FunctionConstant> computeConstants(NAMDirectFunction* function)
{
    std::vector<native::FunctionConstant> constants;
    for (const auto& constant : renderConstants(function))
        constants.push_back({constant.index, constant.metal_data_type,
            {static_cast<const std::byte*>(constant.bytes), constant.length}, constant.name ?: ""});
    return constants;
}

@interface NAMDirectLibrary : NAMDirectObject <MTLLibrary>
@property(nonatomic,strong) NSString* installName;
@property(nonatomic,copy) NSArray<NAMDirectDynamicLibrary*>* dependencies;
@property(nonatomic,strong) NSData* bytes;
@property(nonatomic) DirectAirLibrary parsedAIR;
@property(nonatomic,strong) NSDictionary<NSString*,NSNumber*>* entries;
@property(nonatomic,copy) NSString* origin; // how the library was made: a metallib file name, data, dag, source
@end
// Core Image kernel libraries (metallib header file_type 1: ci_stdlib, ci_filters, ci_raw) list their kernels as TYPE 5
// entries over one shared module. The translator (bridge-0010) loads such a library and names none of them, as Metal
// does in functionNames; Metal answers them in externFunctionNames and hands each out of newFunctionWithName with
// functionType 4. Core Image collects the precompiled kernels so (CI::DAGPrecompiledKernels) and stitches them from
// their bitcode (directFunctionBitcode reads it from the library bytes by name); without externFunctionNames CIContext
// creation threw an unrecognized selector, and before bridge-0010 the library was nil and CIGaussianBlur's
// MPSImageGaussianBlur aborted on a nil source (iconservicesagent on pad2, S45 12-16). Same walk as the NAM line's
// forEachLibraryEntry. visit(name, type) returns false to stop; false for a list that is not well formed. `hash` is the
// SHA-256 the compiler stored for the entry being visited, null without one.
template <typename Visit>
static bool forEachMetallibEntry(NSData* bytes, Visit&& visit, const uint8_t** hash = nullptr)
{
    const auto* file = static_cast<const uint8_t*>(bytes.bytes);
    const size_t length = bytes.length;
    if (!file || length < 88 || memcmp(file, "MTLB", 4))
        return false;
    uint64_t listAt;
    memcpy(&listAt, file + 24, 8);
    if (listAt > length - 4)
        return false;
    uint32_t count;
    memcpy(&count, file + listAt, 4);
    size_t at = listAt + 4;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t size;
        if (at > length - 4)
            return false;
        memcpy(&size, file + at, 4);
        if (size < 8 || size > length - at)
            return false;
        const size_t end = at + size;
        std::string entry;
        int type = -1;
        if (hash)
            *hash = nullptr;
        for (size_t t = at + 4; t + 4 <= end && memcmp(file + t, "ENDT", 4);) {
            if (t + 6 > end)
                return false;
            uint16_t n;
            memcpy(&n, file + t + 4, 2);
            const auto* v = file + t + 6;
            if (n > end - (t + 6))
                return false;
            if (!memcmp(file + t, "NAME", 4))
                entry.assign(reinterpret_cast<const char*>(v), strnlen(reinterpret_cast<const char*>(v), n));
            else if (!memcmp(file + t, "TYPE", 4) && n >= 1)
                type = v[0];
            else if (hash && !memcmp(file + t, "HASH", 4) && n == 32)
                *hash = v;
            t += 6 + n;
        }
        if (!visit(entry, type))
            return true;
        at = end;
    }
    return true;
}

// Apple's raw MTLB TYPE 5 entries are Core Image kernels (functionType 4); TYPE 4 entries are visible
// functions (functionType 5), as newLibraryWithURL on Apple's own device reports for ci_filters_stitchable.
static NSNumber* directRawFunctionEntry(NSData* bytes, NSString* name)
{
    const char* wanted = name.UTF8String;
    if (!wanted)
        return nil;
    NSNumber* result = nil;
    forEachMetallibEntry(bytes, [&](const std::string& found, int type) {
        if (found != wanted)
            return true;
        if (type == 5)
            result = @4u;
        else if (type == 4)
            result = @(MTLFunctionTypeVisible);
        return false;
    });
    return result;
}

@interface NAMDirectLibraryReference : NSObject
@property(nonatomic,weak) NAMDirectLibrary* library;
@end
@implementation NAMDirectLibraryReference
@end

// Keep live libraries in load order. A snapshot pins candidates while a lookup
// scans their immutable metadata outside the registry lock.
static NSMutableArray<NAMDirectLibraryReference*>* directLoadedLibraries()
{
    static auto* libraries = [NSMutableArray<NAMDirectLibraryReference*> new];
    return libraries;
}

static void registerDirectLibrary(NAMDirectLibrary* library)
{
    auto* reference = [NAMDirectLibraryReference new];
    reference.library = library;
    auto* libraries = directLoadedLibraries();
    @synchronized(libraries) {
        [libraries removeObjectsAtIndexes:[libraries indexesOfObjectsPassingTest:
            ^BOOL(NAMDirectLibraryReference* candidate, NSUInteger, BOOL*) {
                return candidate.library == nil;
            }]];
        [libraries addObject:reference];
    }
}

static NSArray<NAMDirectLibrary*>* directLibrarySnapshot(NAMDirectLibrary* queried)
{
    auto* libraries = directLoadedLibraries();
    auto* result = [NSMutableArray<NAMDirectLibrary*> new];
    @synchronized(libraries) {
        auto* expired = [NSMutableIndexSet new];
        [libraries enumerateObjectsUsingBlock:^(NAMDirectLibraryReference* reference, NSUInteger index, BOOL*) {
            NAMDirectLibrary* library = reference.library;
            if (!library)
                [expired addIndex:index];
            else if (library != queried && library.device == queried.device)
                [result addObject:library];
        }];
        [libraries removeObjectsAtIndexes:expired];
    }
    return result;
}

@implementation NAMDirectLibrary
- (NSArray<NSString*>*)functionNames { return _entries.allKeys; }
// _MTLLibrary's externFunctionNames: the TYPE 5 (external linkage) entries, an empty array for a library without any.
- (NSArray<NSString*>*)externFunctionNames
{
    auto* names = [NSMutableArray<NSString*> array];
    forEachMetallibEntry(_bytes, [&](const std::string& entry, int type) {
        if (type == 5 && !entry.empty())
            if (NSString* name = @(entry.c_str()))
                [names addObject:name];
        return true;
    });
    return names;
}
- (MTLLibraryType)type { return _installName ? MTLLibraryTypeDynamic : MTLLibraryTypeExecutable; }
- (id<MTLFunction>)newFunctionWithName:(NSString*)name
{
    if (!name)
        return nil;
    NSNumber* entry = _entries[name] ?: directRawFunctionEntry(_bytes, name);
    NSData* libraryBytes = _bytes;
    auto parsedAIR = _parsedAIR;
    auto* dependencies = _dependencies;
    if (!entry) {
        for (NAMDirectDynamicLibrary* dependency in _dependencies) {
            if ((entry = directRawFunctionEntry(dependency.bytes, name))) {
                libraryBytes = dependency.bytes;
                parsedAIR = dependency.parsedAIR;
                dependencies = dependency.dependencies;
                break;
            }
        }
    }
    if (!entry) {
        // The registry fallback is the Core Image fallback: only names the raw walk maps to Core Image
        // function types (TYPE 5 -> 4, TYPE 4 -> visible) answer across libraries. An unrelated executable's
        // ordinary entry must not satisfy a library-local miss: Apple's newFunctionWithName: returns nil when
        // THAT library lacks the function, and a caller probing an optional kernel would otherwise compile a
        // stranger's shader with the stranger's carrying bytes (S47 review P1).
        // Core Image carries the same name as a TYPE 5 precompiled kernel and a TYPE 4 stitchable
        // function. A DAG cannot stitch the precompiled kernel's AIR, so prefer the stitchable copy
        // across the registry; retain the first precompiled candidate when no stitchable copy exists.
        auto candidates = directLibrarySnapshot(self);
        for (uint32_t wanted : {uint32_t(MTLFunctionTypeVisible), 4u}) {
            for (NAMDirectLibrary* candidate in candidates) {
                NSNumber* candidateEntry = directRawFunctionEntry(candidate.bytes, name);
                if (candidateEntry.unsignedIntValue != wanted)
                    continue;
                entry = candidateEntry;
                libraryBytes = candidate.bytes;
                parsedAIR = candidate.parsedAIR;
                dependencies = candidate.dependencies;
                break;
            }
            if (entry)
                break;
        }
    }
    if (!entry)
        return nil;
    auto* fn = [NAMDirectFunction new];
    fn.name = [name copy];
    fn.device = self.device;
    fn.functionType = MTLFunctionType(entry.unsignedIntValue);
    fn.libraryBytes = libraryBytes;
    fn.parsedAIR = std::move(parsedAIR);
    fn.dependencies = dependencies;
    return fn;
}
- (id<MTLFunction>)newFunctionWithName:(NSString*)name constantValues:(MTLFunctionConstantValues*)values error:(NSError**)error
{
    // The library's identity goes into the failure line: a missing entry is only diagnosable with the library it was
    // asked of (12-16: iconservicesagent's _innerGorS, which three Core Image metallibs carry).
    const auto* head = static_cast<const uint8_t*>(_bytes.bytes);
    const int fileType = _bytes.length > 10 && head && !memcmp(head, "MTLB", 4) ? head[10] : -1;
    char context[320];
    std::snprintf(context, sizeof(context), "op=newFunctionWithConstants entry=%.80s lib=%.64s ftype=%d entries=%lu install=%.48s label=%.48s",
                  name ? name.UTF8String : "null", _origin.UTF8String ?: "unknown", fileType,
                  (unsigned long)_entries.count, _installName.UTF8String ?: "-", self.label.UTF8String ?: "-");
    auto* function = (NAMDirectFunction*)[self newFunctionWithName:name];
    if (!function) {
        // An answer, not a failure: Espresso asks for elementwise_add_f16_pack4, which its library has on no system, and
        // takes another kernel. Name, code and text are those of Apple's driver.
        [[clang::no_destroy]] static os_log_t const log = os_log_create("com.unixnu.piano.direct", "function");
        os_log_info(log, "function not found %{public}s", context);
        if (error)
            *error = [NSError errorWithDomain:MTLLibraryErrorDomain code:MTLLibraryErrorFunctionNotFound userInfo:@{
                NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Function %@ was not found in the library", name]}];
        return nil;
    }
    return makeMetal<id<MTLFunction>>(error, MTLLibraryErrorDomain,
                                      piano::direct::FailureReason::dispatch_variant_failed, context, [&] {
        function.constants = copyConstants(values);
        return function;
    });
}
- (id<MTLFunction>)newFunctionWithDescriptor:(MTLFunctionDescriptor*)descriptor error:(NSError**)error
{
    auto* function = (NAMDirectFunction*)[self newFunctionWithName:descriptor.name
                                                  constantValues:descriptor.constantValues error:error];
    if (function && descriptor.specializedName.length) {
        function.entryName = function.name;
        function.name = [descriptor.specializedName copy];
    }
    return function;
}
- (void)newFunctionWithDescriptor:(MTLFunctionDescriptor*)descriptor
                completionHandler:(void (^)(id<MTLFunction>, NSError*))handler
{
    if (!handler)
        return;
    auto* snapshot = (MTLFunctionDescriptor*)[descriptor copy];
    dispatch_async(gDirectDeviceState->callbacks, ^{
        NSError* error = nil;
        id<MTLFunction> function = [self newFunctionWithDescriptor:snapshot error:&error];
        handler(function, error);
    });
}
- (void)newFunctionWithName:(NSString*)name constantValues:(MTLFunctionConstantValues*)values
          completionHandler:(void (^)(id<MTLFunction>, NSError*))handler
{
    if (!handler)
        return;
    NSString* nameCopy = [name copy];
    MTLFunctionConstantValues* valuesCopy = [values copy];
    dispatch_async(gDirectDeviceState->callbacks, ^{
        NSError* error = nil;
        id<MTLFunction> function = [self newFunctionWithName:nameCopy constantValues:valuesCopy error:&error];
        handler(function, error);
    });
}
- (id<MTLFunction>)newIntersectionFunctionWithDescriptor:(MTLIntersectionFunctionDescriptor*)descriptor error:(NSError**)error
{
    return [self newFunctionWithDescriptor:descriptor error:error];
}
- (void)newIntersectionFunctionWithDescriptor:(MTLIntersectionFunctionDescriptor*)descriptor
                            completionHandler:(void (^)(id<MTLFunction>, NSError*))handler
{
    [self newFunctionWithDescriptor:descriptor completionHandler:handler];
}
- (id<MTLFunction>)newFunctionWithName:(NSString*)name constantValues:(MTLFunctionConstantValues*)values
                       pipelineLibrary:(id)pipelineLibrary error:(NSError**)error
{
    (void)pipelineLibrary;
    return [self newFunctionWithName:name constantValues:values error:error];
}
- (void)newFunctionWithName:(NSString*)name constantValues:(MTLFunctionConstantValues*)values
            pipelineLibrary:(id)pipelineLibrary completionHandler:(void (^)(id<MTLFunction>, NSError*))handler
{
    (void)pipelineLibrary;
    [self newFunctionWithName:name constantValues:values completionHandler:handler];
}
- (id<MTLFunction>)newFunctionWithDescriptor:(MTLFunctionDescriptor*)descriptor
                          destinationArchive:(id<MTLBinaryArchive>)archive error:(NSError**)error
{
    (void)archive;
    return [self newFunctionWithDescriptor:descriptor error:error];
}
- (id<MTLFunction>)newExternFunctionWithName:(NSString*)name
{
    return [self newFunctionWithName:name];
}
- (BOOL)shaderValidationEnabled { return NO; }
- (void)setShaderValidationEnabled:(BOOL)enabled { (void)enabled; }
- (NSString*)overrideTriple { return nil; }
- (void)setOverrideTriple:(NSString*)triple { (void)triple; }
@end

// System metallibs (QuartzCore's default.metallib, 188 MB on macOS 27) are universal files: a big-endian fat header
// (0xcafebabe) over one AIR slice (CPU type 0x01000017, an MTLB library) and one precompiled slice per Apple GPU
// (0x01000013, Mach-O). The AIR slice is the library; anything else is not ours to read. Returns the input when it is
// not a fat file, nil when it is one without an AIR slice or with a header that does not fit the data.
static NSData* airSliceOfMetallib(NSData* bytes)
{
    constexpr uint32_t fatMagic = 0xcafebabe, airCpuType = 0x01000017;
    const auto* base = static_cast<const uint8_t*>(bytes.bytes);
    const size_t length = bytes.length;
    auto be32 = [&](size_t at) {
        return uint32_t(base[at]) << 24 | uint32_t(base[at + 1]) << 16 | uint32_t(base[at + 2]) << 8 | uint32_t(base[at + 3]);
    };
    if (length < 8 || be32(0) != fatMagic)
        return bytes;
    const uint32_t slices = be32(4);
    if (slices == 0 || slices > (length - 8) / 20)
        return nil;
    for (uint32_t i = 0; i < slices; ++i) {
        const size_t entry = 8 + size_t(i) * 20;
        const uint32_t offset = be32(entry + 8), size = be32(entry + 12);
        if (be32(entry) != airCpuType)
            continue;
        if (size < 4 || offset > length || size > length - offset || memcmp(base + offset, "MTLB", 4) != 0)
            return nil;
        return [bytes subdataWithRange:NSMakeRange(offset, size)];
    }
    return nil;
}

static id<MTLLibrary> metalLibrary(id<MTLDevice> device, NSData* bytes, NSString* origin,
                                 NSArray<NAMDirectDynamicLibrary*>* dependencies, NSError** error,
                                 bool registerLoaded = true)
{
    if (bytes && !(bytes = airSliceOfMetallib(bytes))) {
        if (error) *error = directError(@"Metal library is a universal file without an AIR slice", MTLLibraryErrorDomain);
        return nil;
    }
    auto parsed = parseDirectAirLibrary(bytes);
    if (!parsed) {
        piano::direct::record_failure(piano::direct::FailureReason::dispatch_no_air_source,
                                      "op=newLibrary cause=invalid_metallib");
        if (error) *error = directError(@"Invalid Metal library", MTLLibraryErrorDomain);
        return nil;
    }
    auto* entries = [NSMutableDictionary<NSString*,NSNumber*> dictionary];
    piano_nam_air_library_functions(parsed.get(), (__bridge void*)entries,
        [](void* context, const void* ptr, size_t length, uint32_t kind) {
            auto* entries = (__bridge NSMutableDictionary*)context;
            auto* name = [[NSString alloc] initWithBytes:ptr length:length encoding:NSUTF8StringEncoding];
            if (name)
                entries[name] = @(kind);
        });
    auto* library = [NAMDirectLibrary new];
    library.device = device;
    library.bytes = directAirBytes(parsed, bytes.length);
    library.parsedAIR = parsed;
    library.entries = entries;
    library.origin = origin;
    library.dependencies = dependencies;
    if (!entries.count)
        piano_nam_air_dynamic_library(parsed.get(), false, (__bridge void*)library,
            [](void* context, const void* name, size_t length) {
                auto* result = (__bridge NAMDirectLibrary*)context;
                result.installName = [[NSString alloc] initWithBytes:name length:length encoding:NSUTF8StringEncoding];
            });
    if (registerLoaded && bytes.length >= 88 && !memcmp(bytes.bytes, "MTLB", 4))
        registerDirectLibrary(library);
    if (error) *error = nil;
    return library;
}
