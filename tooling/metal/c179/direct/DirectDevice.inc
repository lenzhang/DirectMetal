/* SPDX-License-Identifier: MIT */
#include <execinfo.h>

@implementation NAMDirectCommandBuffer (Encoders)
- (id<MTLAccelerationStructureCommandEncoder>)accelerationStructureCommandEncoder
{
    if (!directRayTracing() || ![self beginEncoder])
        return nil;
    auto* encoder = [NAMDirectAccelerationEncoder new];
    encoder.device = self.device;
    encoder.commandBuffer = self;
    return encoder;
}
// A pass encoder with sample attachments. A C++ failure while the encoder opens or its samples are
// read (allocation) fails the command buffer and closes the encoder instead of leaving the factory.
template <typename Open, typename Sampling>
static auto directSampledEncoder(NAMDirectCommandBuffer* commands, Open&& open, Sampling&& sampling) -> decltype(open())
{
    decltype(open()) encoder = nil;
    try {
        encoder = open();
        if (encoder)
            [commands beginPassSampling:sampling()];
        return encoder;
    } catch (const std::exception& error) {
        [commands fail:@(error.what())];
        if (encoder)
            [commands endEncoder:nil];
        return nil;
    }
}
- (id<MTLAccelerationStructureCommandEncoder>)accelerationStructureCommandEncoderWithDescriptor:(MTLAccelerationStructurePassDescriptor*)descriptor
{
    return directSampledEncoder(self, [&] { return [self accelerationStructureCommandEncoder]; },
                                [&] { return directAccelerationPassSampling(descriptor, self.device); });
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoder
{
    return [self computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(MTLDispatchType)type
{
    if (![self beginEncoder])
        return nil;
    auto* encoder = [NAMDirectComputeEncoder new];
    encoder.device = self.device;
    encoder.commandBuffer = self;
    encoder.dispatchType = type;
    if (_recording)
        encoder->_recordId = directRecordEncoder(self, "compute", long(type));
    return encoder;
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDescriptor:(MTLComputePassDescriptor*)descriptor
{
    return directSampledEncoder(self, [&] { return [self computeCommandEncoderWithDispatchType:descriptor.dispatchType]; },
                                [&] { return directComputePassSampling(descriptor, self.device); });
}
- (id<MTLBlitCommandEncoder>)blitCommandEncoder
{
    if (![self beginEncoder])
        return nil;
    auto* encoder = [NAMDirectBlitEncoder new];
    encoder.device = self.device;
    encoder.commandBuffer = self;
    if (_recording)
        encoder->_recordId = directRecordEncoder(self, "blit");
    return encoder;
}
- (id<MTLBlitCommandEncoder>)blitCommandEncoderWithDescriptor:(MTLBlitPassDescriptor*)descriptor
{
    return directSampledEncoder(self, [&] { return [self blitCommandEncoder]; },
                                [&] { return directBlitPassSampling(descriptor, self.device); });
}
- (id<MTLResourceStateCommandEncoder>)resourceStateCommandEncoder
{
    if (!directSparseSupported()) {
        failLostDirectCommand(self, _cmd);
        return nil;
    }
    if (![self beginEncoder])
        return nil;
    auto* encoder = [NAMDirectResourceStateEncoder new];
    encoder.device = self.device;
    encoder.commandBuffer = self;
    return encoder;
}
- (id<MTLResourceStateCommandEncoder>)resourceStateCommandEncoderWithDescriptor:(MTLResourceStatePassDescriptor*)descriptor
{
    return directSampledEncoder(self, [&] { return [self resourceStateCommandEncoder]; },
                                [&] { return directResourceStatePassSampling(descriptor, self.device); });
}
- (id<MTLRenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor*)descriptor
{
    __unsafe_unretained MTLRenderPassDescriptor* const requested = descriptor;
    DirectPassInputs inputs(descriptor);
    std::vector<DirectConversion> conversions;
    if (inputs.converted) {
        try {
            descriptor = directConvertedPass(self, descriptor, conversions);
        } catch (const std::exception& error) {
            [self fail:@(error.what())];
            return nil;
        }
        if (descriptor != requested)
            inputs = DirectPassInputs(descriptor);
    }
    if (![self beginEncoder])
        return nil;
    try {
        auto* encoder = [NAMDirectRenderEncoder new];
        encoder->_conversions = std::move(conversions);
        const bool sampled = directRenderPassHasSamples(descriptor);
        makeRenderPass(self, descriptor, inputs, sampled, encoder);
        encoder->_device = _device;
        encoder.commandBuffer = self;
        if (_recording)
            encoder->_recordId = directRecordRenderPass(self, requested);
        [encoder recordArgumentResources];
        [self beginPassSampling:sampled ? directRenderPassSampling(descriptor, self.device) : nullptr];
        return encoder;
    } catch (const std::exception& error) {
        [self fail:@(error.what())];
        [self endEncoder:nil];
        return nil;
    }
}
@end

static bool directDeviceRenderable(MTLTextureDescriptor* desc, tex::Format format)
{
    if (desc.usage == MTLTextureUsageUnknown || !(desc.usage & MTLTextureUsageRenderTarget))
        return true;
    const auto& row = tex::requireCaps(format);
    if (const auto codec = tex::video_codec(format))
        return codec->kind != PIANO_VIDEO_PVRTC; // through its companion image (DirectCompanion.inc)
    const auto rop = tex::ropFormat<native::rop::PixelFormat>(format);
    if (!rop)
        return false;
    return !(row.aspects & uint8_t(tex::AspectMask::color)) || row.render == tex::Path::native;
}

static std::optional<DirectFormat> directDeviceTextureFormat(MTLTextureDescriptor* desc, const char* site,
                                                             const char*& cause) noexcept
{
    auto format = textureFactoryFormat(desc.pixelFormat, site);
    if (!format) {
        cause = "unsupported Direct texture pixel format";
        return std::nullopt;
    }
    if (!directDeviceRenderable(desc, format->texture)) {
        cause = "Direct pixel format is not renderable";
        return std::nullopt;
    }
    return format;
}

static constexpr NSUInteger heapBufferAlignment = 256;
static constexpr NSUInteger heapTextureAlignment = 4096;
static constexpr NSUInteger kDirectHeapTraceMinBytes = 1024 * 1024; // 1 MiB

static uint64_t directHeapMonotonicNs() noexcept
{
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec) * 1'000'000'000ull + uint64_t(ts.tv_nsec);
}

// A placement's time is read only by a refusal report, so it takes the kernel's coarse clock from the comm page:
// CLOCK_MONOTONIC asks the kernel, on WindowServer's main thread, for every texture of a frame. The report converts it.
static uint64_t directHeapPlacedNs(uint64_t ticks, uint64_t nowNs) noexcept
{
    const uint64_t now = mach_continuous_approximate_time();
    if (!ticks || now < ticks)
        return ticks ? nowNs : 0;
    static const auto base = [] { mach_timebase_info_data_t info{}; mach_timebase_info(&info); return info; }();
    const auto age = uint64_t(static_cast<unsigned __int128>(now - ticks) * base.numer / base.denom);
    return nowNs > age ? nowNs - age : 0;
}

static render::RuntimeTrace* directHeapRuntimeTrace() noexcept
{
    if (!gDirectDeviceState || !gDirectDeviceState->backend || !gDirectDeviceState->backend->render)
        return nullptr;
    return &render::unwrap(gDirectDeviceState->backend->render).trace();
}

__attribute__((noinline))
static std::string directHeapCallerFrames(unsigned skipFrames, unsigned maxFrames = 6)
{
    void* raw[16]{};
    const int count = backtrace(raw, int(std::size(raw)));
    if (count <= int(skipFrames))
        return "none";
    std::string out;
    unsigned emitted = 0;
    for (int i = int(skipFrames); i < count && emitted < maxFrames; ++i) {
        if (emitted)
            out += ',';
        Dl_info info{};
        const uintptr_t pc = uintptr_t(raw[i]);
        if (dladdr(raw[i], &info) && info.dli_fbase) {
            const char* image = info.dli_fname ? std::strrchr(info.dli_fname, '/') : nullptr;
            image = image ? image + 1 : (info.dli_fname ? info.dli_fname : "?");
            const uintptr_t offset = pc >= uintptr_t(info.dli_fbase) ? pc - uintptr_t(info.dli_fbase) : 0;
            char frame[160];
            std::snprintf(frame, sizeof(frame), "%.120s+0x%lx", image, (unsigned long)offset);
            out += frame;
        } else {
            char frame[32];
            std::snprintf(frame, sizeof(frame), "0x%lx", (unsigned long)pc);
            out += frame;
        }
        ++emitted;
    }
    return out.empty() ? "none" : out;
}

struct DirectHeapAllocMeta {
    bool isTexture = false;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t pixelFormat = 0;
    uint64_t logicalSize = 0;
};

static void formatDirectHeapResourceSpec(char* buf, size_t cap, const DirectHeapAllocMeta& meta)
{
    if (meta.isTexture) {
        std::snprintf(buf, cap, "kind=tex dims=%ux%u fmt=%u",
                      meta.width, meta.height, meta.pixelFormat);
    } else {
        std::snprintf(buf, cap, "kind=buf length=%llu",
                      (unsigned long long)meta.logicalSize);
    }
}

struct DirectHeapRefusalLogState {
    std::mutex mutex;
    uint64_t total = 0;
    uint64_t suppressed = 0;
    uint64_t lastLogNs = 0;
};
[[clang::no_destroy]] static DirectHeapRefusalLogState gDirectHeapRefusalLog;

static void directHeapLogAlwaysOnRefusal(uint64_t nowNs, uint64_t heapId, NSUInteger heapSize,
                                         const DirectHeapAllocMeta& meta, MTLSizeAndAlign allocation,
                                         size_t occupiedRanges, NSUInteger occupiedBytes,
                                         NSUInteger releasedRanges, NSUInteger releasedBytes,
                                         NSUInteger largestFree)
{
    bool shouldLog = false;
    uint64_t refusalCount = 0;
    uint64_t suppressedCount = 0;
    {
        std::lock_guard lock(gDirectHeapRefusalLog.mutex);
        refusalCount = ++gDirectHeapRefusalLog.total;
        constexpr uint64_t kBurstLimit = 8;
        constexpr uint64_t kIntervalNs = 60'000'000'000ull; // 60 s
        if (refusalCount <= kBurstLimit ||
            (nowNs >= gDirectHeapRefusalLog.lastLogNs &&
             nowNs - gDirectHeapRefusalLog.lastLogNs >= kIntervalNs)) {
            shouldLog = true;
            suppressedCount = gDirectHeapRefusalLog.suppressed;
            gDirectHeapRefusalLog.suppressed = 0;
            gDirectHeapRefusalLog.lastLogNs = nowNs;
        } else {
            ++gDirectHeapRefusalLog.suppressed;
        }
    }
    if (!shouldLog)
        return;
    char reqDesc[64];
    if (meta.isTexture)
        std::snprintf(reqDesc, sizeof(reqDesc), "tex:%ux%u:f%u", meta.width, meta.height, meta.pixelFormat);
    else
        std::snprintf(reqDesc, sizeof(reqDesc), "buf:%llu", (unsigned long long)meta.logicalSize);
    [[clang::no_destroy]] static os_log_t const log = os_log_create("com.unixnu.piano.direct", "heap");
    os_log(log,
           "direct-heap-refusal count=%{public}llu suppressed=%{public}llu heap_id=%{public}llu "
           "heap_size=%{public}lu req=%{public}s req_size=%{public}lu req_align=%{public}lu "
           "occupied_ranges=%{public}zu occupied_bytes=%{public}lu released_ranges=%{public}lu "
           "released_bytes=%{public}lu largest_free=%{public}lu",
           (unsigned long long)refusalCount, (unsigned long long)suppressedCount,
           (unsigned long long)heapId, (unsigned long)heapSize, reqDesc,
           (unsigned long)allocation.size, (unsigned long)allocation.align,
           occupiedRanges, (unsigned long)occupiedBytes,
           (unsigned long)releasedRanges, (unsigned long)releasedBytes,
           (unsigned long)largestFree);
}

static void directHeapInspectRenderEncoder(NAMDirectRenderEncoder* encoder, const void* resourcePtr,
                                           std::string& out)
{
    auto matchesTarget = [resourcePtr](id obj) -> bool {
        if (!obj || !resourcePtr)
            return false;
        if ((__bridge const void*)obj == resourcePtr)
            return true;
        if ([obj isKindOfClass:NAMDirectTexture.class]) {
            auto* root = ((NAMDirectTexture*)obj)->_rootTexture;
            if (root && (__bridge const void*)root == resourcePtr)
                return true;
        }
        return false;
    };
    auto append = [&out](const char* tag) {
        if (!out.empty())
            out += '+';
        out += tag;
    };
    NSArray<NSMutableSet*>* declared = objc_getAssociatedObject(encoder, &directStageResources);
    if (declared && declared.count >= 2) {
        for (unsigned stage = 0; stage < 2; ++stage) {
            NSSet* set = declared[stage];
            for (id obj in set) {
                if (matchesTarget(obj)) {
                    append(stage ? "render:directStageResources[fs](res)"
                                 : "render:directStageResources[vs](res)");
                    break;
                }
            }
        }
    }
}

static NSUInteger heapAlign(NSUInteger size, NSUInteger alignment)
{
    if (size > NSUIntegerMax - (alignment - 1))
        throw std::out_of_range("Direct heap alignment overflows");
    return (size + alignment - 1) & ~(alignment - 1);
}

// One layout and one size/alignment answer shared by the heap query and every
// heap placement, so the query can never cover less than placement needs.
struct DirectHeapTextureAllocation {
    tex::TextureLayout image;
    MTLSizeAndAlign sizeAndAlign;
};

static std::optional<DirectHeapTextureAllocation> directHeapTextureLayout(MTLTextureDescriptor* desc,
    tex::Format format, const char*& cause)
{
    format = directAttachmentStorage(desc, format).value_or(format);
    if (tex::format_info(format).numeric == tex::Numeric::Video) {
        const auto codec = *tex::video_codec(format);
        if ((cause = directVideoRefusal(desc, codec, false)))
            return std::nullopt;
        const auto planes = directVideoPlanes(desc, codec);
        auto image = directVideoLayout(desc, format, planes, cause);
        if (!image)
            return std::nullopt;
        return DirectHeapTextureAllocation{std::move(*image), {heapAlign(planes.size, heapTextureAlignment), heapTextureAlignment}};
    }
    auto layout = tryDirectTextureLayout(desc, format, cause);
    if (!layout)
        return std::nullopt;
    const MTLSizeAndAlign allocation{heapAlign(layout->size_bytes(), heapTextureAlignment), heapTextureAlignment};
    return DirectHeapTextureAllocation{std::move(*layout), allocation};
}

// Placement ranges can overlap deliberately. Walk their union when measuring
// holes, and use the same ordered ranges to place automatic allocations.
struct DirectHeapLease;

struct DirectHeapRanges {
    struct Entry {
        NSUInteger size = 0;
        std::weak_ptr<DirectHeapLease> lease;
    };
    using Ranges = std::multimap<NSUInteger, Entry>;
    std::mutex mutex;
    Ranges ranges;
    NSUInteger used = 0;
    NSUInteger releasedRanges = 0;
    NSUInteger releasedBytes = 0;

    template<typename Visit>
    void visitFree(NSUInteger size, NSUInteger alignment, Visit visit) const
    {
        NSUInteger end = 0;
        for (const auto& [start, entry] : ranges) {
            const auto padding = (NSUInteger(0) - end) & (alignment - 1);
            if (start > end && padding < start - end && visit(end + padding, start - end - padding))
                return;
            end = std::max(end, start + entry.size);
        }
        const auto padding = (NSUInteger(0) - end) & (alignment - 1);
        if (padding < size - end)
            visit(end + padding, size - end - padding);
    }
};

struct DirectHeapLease {
    std::shared_ptr<DirectHeapRanges> owner;
    std::optional<DirectHeapRanges::Ranges::iterator> entry;
    std::weak_ptr<piano_render_buffer> backingWeak;
    __weak NAMDirectResource* resource = nil;
    std::byte* poison = nullptr;
    NSUInteger poisonBytes = 0;
    uint64_t heapId = 0;
    uintptr_t heapPtr = 0;
    uint64_t heapIova = 0;
    uint64_t resourceId = 0;
    uintptr_t resourcePtr = 0;
    NSUInteger placedOffset = 0;
    NSUInteger placedSize = 0;
    uint64_t placedTicks = 0;   // directHeapPlacedNs
    DirectHeapAllocMeta meta{};
    bool resourceReleased = false;
    bool aliasable = false;
    ~DirectHeapLease() { release(true); }
    void noteResourceReleased()
    {
        if (!owner)
            return;
        bool stillOccupied = false;
        NSUInteger used = 0;
        size_t rangesCount = 0;
        {
            std::lock_guard lock(owner->mutex);
            if (entry && !resourceReleased) {
                resourceReleased = true;
                ++owner->releasedRanges;
                owner->releasedBytes += (*entry)->second.size;
            }
            stillOccupied = entry.has_value();
            used = owner->used;
            rangesCount = owner->ranges.size();
        }
        if (render::RuntimeTrace::any_heap_capturing() && placedSize >= kDirectHeapTraceMinBytes) {
            char spec[96];
            formatDirectHeapResourceSpec(spec, sizeof(spec), meta);
            char line[384];
            std::snprintf(line, sizeof(line),
                          "heap-dealloc t_ns=%llu heap_id=%llu heap=0x%lx res=0x%lx res_id=%llu %s "
                          "offset=0x%lx(%lu) size=%lu still_occupied=%d heap_used=%lu heap_ranges=%zu",
                          (unsigned long long)directHeapMonotonicNs(), (unsigned long long)heapId,
                          (unsigned long)heapPtr, (unsigned long)resourcePtr,
                          (unsigned long long)resourceId, spec,
                          (unsigned long)placedOffset, (unsigned long)placedOffset,
                          (unsigned long)placedSize, int(stillOccupied),
                          (unsigned long)used, rangesCount);
            render::RuntimeTrace::emit_heap(line);
        }
    }
    void makeAliasable()
    {
        if (!owner)
            return;
        bool freed = false;
        NSUInteger freedOffset = placedOffset;
        NSUInteger freedBytes = placedSize;
        NSUInteger newUsed = 0;
        size_t newRanges = 0;
        {
            std::lock_guard lock(owner->mutex);
            aliasable = true;
            releaseLocked(false, freed, freedOffset, freedBytes, newUsed, newRanges);
        }
        if (render::RuntimeTrace::any_heap_capturing() && placedSize >= kDirectHeapTraceMinBytes) {
            const uint64_t nowNs = directHeapMonotonicNs();
            char spec[96];
            formatDirectHeapResourceSpec(spec, sizeof(spec), meta);
            char aliasLine[384];
            std::snprintf(aliasLine, sizeof(aliasLine),
                          "heap-aliasable t_ns=%llu heap_id=%llu heap=0x%lx res=0x%lx res_id=%llu %s "
                          "offset=0x%lx(%lu) size=%lu freed=%d heap_used=%lu heap_ranges=%zu",
                          (unsigned long long)nowNs, (unsigned long long)heapId,
                          (unsigned long)heapPtr, (unsigned long)resourcePtr,
                          (unsigned long long)resourceId, spec,
                          (unsigned long)freedOffset, (unsigned long)freedOffset,
                          (unsigned long)freedBytes, int(freed),
                          (unsigned long)newUsed, newRanges);
            render::RuntimeTrace::emit_heap(aliasLine);
            if (freed) {
                char freeLine[384];
                std::snprintf(freeLine, sizeof(freeLine),
                              "heap-lease-release t_ns=%llu heap_id=%llu heap=0x%lx res=0x%lx res_id=%llu %s "
                              "offset=0x%lx(%lu) size=%lu reason=makeAliasable heap_used=%lu heap_ranges=%zu",
                              (unsigned long long)nowNs, (unsigned long long)heapId,
                              (unsigned long)heapPtr, (unsigned long)resourcePtr,
                              (unsigned long long)resourceId, spec,
                              (unsigned long)freedOffset, (unsigned long)freedOffset,
                              (unsigned long)freedBytes, (unsigned long)newUsed, newRanges);
                render::RuntimeTrace::emit_heap(freeLine);
            }
        }
    }
    void release(bool allowPoison = true)
    {
        if (!owner)
            return;
        bool freed = false;
        NSUInteger freedOffset = placedOffset;
        NSUInteger freedBytes = placedSize;
        NSUInteger newUsed = 0;
        size_t newRanges = 0;
        {
            std::lock_guard lock(owner->mutex);
            releaseLocked(allowPoison, freed, freedOffset, freedBytes, newUsed, newRanges);
        }
        if (freed && render::RuntimeTrace::any_heap_capturing() && freedBytes >= kDirectHeapTraceMinBytes) {
            char spec[96];
            formatDirectHeapResourceSpec(spec, sizeof(spec), meta);
            char line[384];
            std::snprintf(line, sizeof(line),
                          "heap-lease-release t_ns=%llu heap_id=%llu heap=0x%lx res=0x%lx res_id=%llu %s "
                          "offset=0x%lx(%lu) size=%lu reason=dtor heap_used=%lu heap_ranges=%zu",
                          (unsigned long long)directHeapMonotonicNs(), (unsigned long long)heapId,
                          (unsigned long)heapPtr, (unsigned long)resourcePtr,
                          (unsigned long long)resourceId, spec,
                          (unsigned long)freedOffset, (unsigned long)freedOffset,
                          (unsigned long)freedBytes, (unsigned long)newUsed, newRanges);
            render::RuntimeTrace::emit_heap(line);
        }
    }

private:
    void releaseLocked(bool allowPoison, bool& freed, NSUInteger& freedOffset,
                       NSUInteger& freedBytes, NSUInteger& newUsed, size_t& newRanges)
    {
        if (entry) {
            // Host-only use-after-release detector. The production free path is
            // unchanged unless this explicit diagnostic setting is present.
            static const bool poisonOnFree = [] {
                const char* setting = std::getenv("PIANO_DIRECT_HEAP_POISON_ON_FREE");
                return setting && std::strcmp(setting, "1") == 0;
            }();
            if (allowPoison && poisonOnFree && poison) {
                if (auto alive = backingWeak.lock()) {
                    constexpr uint32_t word = 0xd17a11a5;
                    for (NSUInteger offset = 0; offset + sizeof(word) <= poisonBytes; offset += sizeof(word))
                        std::memcpy(poison + offset, &word, sizeof(word));
                }
            }
            freed = true;
            freedOffset = (*entry)->first;
            freedBytes = (*entry)->second.size;
            owner->used -= freedBytes;
            if (resourceReleased) {
                --owner->releasedRanges;
                owner->releasedBytes -= freedBytes;
                resourceReleased = false;
            }
            owner->ranges.erase(*entry);
            entry.reset();
        }
        newUsed = owner->used;
        newRanges = owner->ranges.size();
    }
};

@interface NAMDirectHeap : NAMDirectObject <MTLHeap> {
@public
    BufferHandle backing;
    std::shared_ptr<DirectHeapRanges> ranges;
    std::once_flag computeOnce;
    native::Buffer computeRoot;
    std::shared_ptr<DirectSparseMemory> sparse;   // the same memory in tiles
}
@property(nonatomic,strong) MTLHeapDescriptor* descriptor;
@end

// A protocol question costs thousands of instructions, for each texture an encoder declares.
static bool directIsHeap(id object) { return [object isKindOfClass:NAMDirectHeap.class]; }
static std::shared_ptr<DirectSparseMemory> directSparseMemory(id<MTLHeap> heap)
{
    return directIsHeap(heap) ? ((NAMDirectHeap*)heap)->sparse : nullptr;
}

static native::Buffer directHeapView(id<MTLHeap> heap, const BufferHandle& view)
{
    auto* h = (NAMDirectHeap*)heap;
    auto& state = *gDirectDeviceState;
    std::call_once(h->computeOnce, [&] {
        h->computeRoot = render::unwrap(h->backing.get()).compute_binding(*state.backend->compute);
        if (state.statsEnabled) {
            ++state.bindingCreations;
            ++state.heapBindings;
        }
    });
    const auto& range = render::unwrap(view.get());
    // The addresses of a sparse heap's texture are its own, not the heap's.
    if (h.type == MTLHeapTypeSparse && view != h->backing)
        return range.compute_binding(*state.backend->compute);
    // Automatic heaps do not expose heapOffset. Use the actual placement
    // and keep this render view (including its lease) until retirement.
    return h->computeRoot.borrowed_view(range.gpu_address() - h->computeRoot.gpu_address(), range.size(), view);
}

static render::BufferView directRenderResidentHeap(id<MTLHeap> heap)
{
    if (![heap isKindOfClass:NAMDirectHeap.class])
        throw std::invalid_argument("foreign Direct render argument heap");
    return {render::unwrap(((NAMDirectHeap*)heap)->backing.get())};
}

// The storage every resource placed in the heap shares (DirectRenderLink::readsAttachment).
static DirectRange directHeapRange(id heap)
{
    return directIsHeap(heap) ? directStorage(((NAMDirectHeap*)heap)->backing) : DirectRange{};
}

static native::Buffer directResidentHeap(id<MTLHeap> heap)
{
    if (![heap isKindOfClass:NAMDirectHeap.class])
        throw std::invalid_argument("foreign Direct argument heap");
    return directHeapView(heap, ((NAMDirectHeap*)heap)->backing);
}

@interface NAMDirectHeapBuffer : NAMDirectBuffer
@property(nonatomic,strong) id<MTLHeap> storageHeap;
@end
@implementation NAMDirectHeapBuffer
- (native::Buffer)computeBinding { return directResidentHeap(_storageHeap); }
@end
static NAMDirectBuffer* directHeapBuffer(id<MTLHeap> heap)
{
    if (![heap isKindOfClass:NAMDirectHeap.class])
        return nil;
    auto* buffer = [NAMDirectHeapBuffer new];
    buffer.device = heap.device;
    buffer.resourceOptions = heap.resourceOptions;
    buffer.length = heap.size;
    buffer->backing = ((NAMDirectHeap*)heap)->backing;
    buffer.storageHeap = heap;
    return buffer;
}

@implementation NAMDirectHeap
- (DirectRange)directRange { return directStorage(backing); }
- (NSUInteger)size { return _descriptor.size; }
- (MTLHeapType)type { return _descriptor.type; }
- (MTLStorageMode)storageMode { return _descriptor.storageMode; }
- (MTLCPUCacheMode)cpuCacheMode { return _descriptor.cpuCacheMode; }
- (MTLHazardTrackingMode)hazardTrackingMode { return _descriptor.hazardTrackingMode; }
- (MTLResourceOptions)resourceOptions { return _descriptor.resourceOptions; }
- (MTLResourceOptions)unfilteredResourceOptions { return _descriptor.resourceOptions; }
- (uint64_t)gpuAddress { return backing ? render::unwrap(backing.get()).gpu_address() : 0; }
- (uint64_t)memoryPoolId { return 0; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { return MTLPurgeableStateNonVolatile; }
- (NSUInteger)freeTileBytes
{
    std::lock_guard lock(directSparseLock());
    sparse->collect();
    return sparse->free.size() * sparse->tileBytes;
}
- (NSUInteger)usedSize
{
    if (self.type == MTLHeapTypeSparse)
        return self.size - self.freeTileBytes;
    std::lock_guard lock(ranges->mutex);
    return ranges->used;
}
- (NSUInteger)currentAllocatedSize { return render::unwrap(backing.get()).size(); }
- (NSUInteger)allocatedSize { return self.currentAllocatedSize; }
- (NSUInteger)maxAvailableSizeWithAlignment:(NSUInteger)alignment
{
    if (alignment && !std::has_single_bit(alignment))
        return 0;
    if (self.type == MTLHeapTypeSparse)
        return self.freeTileBytes;
    std::lock_guard lock(ranges->mutex);
    NSUInteger available = 0;
    ranges->visitFree(self.size, std::max(NSUInteger(1), alignment), [&](NSUInteger, NSUInteger bytes) {
        available = std::max(available, bytes);
        return false;
    });
    return available;
}
- (NSUInteger)largestFreeForAlignment:(NSUInteger)alignment
{
    std::lock_guard lock(ranges->mutex);
    NSUInteger largest = 0;
    ranges->visitFree(self.size, std::max(NSUInteger(1), alignment), [&](NSUInteger, NSUInteger bytes) {
        largest = std::max(largest, bytes);
        return false;
    });
    return largest;
}
- (void)appendPlacementDiagnostics:(char*)context capacity:(size_t)capacity alignment:(NSUInteger)alignment
{
    std::lock_guard lock(ranges->mutex);
    NSUInteger largest = 0;
    ranges->visitFree(self.size, std::max(NSUInteger(1), alignment), [&](NSUInteger, NSUInteger bytes) {
        largest = std::max(largest, bytes);
        return false;
    });
    const auto length = std::strlen(context);
    if (length < capacity) {
        std::snprintf(context + length, capacity - length,
            " heap_used=%lu heap_ranges=%zu heap_largest_free=%lu heap_align=%lu"
            " heap_released_ranges=%lu heap_released_bytes=%lu",
            (unsigned long)ranges->used, ranges->ranges.size(), (unsigned long)largest,
            (unsigned long)alignment, (unsigned long)ranges->releasedRanges,
            (unsigned long)ranges->releasedBytes);
    }
}
- (BOOL)matchesOptions:(MTLResourceOptions)options
{
    const auto modes = (0xfu << MTLResourceStorageModeShift) |
        (self.storageMode == MTLStorageModePrivate ? 0 : (0xfu << MTLResourceCPUCacheModeShift));
    return (options & modes) == (self.resourceOptions & modes);
}
- (BufferHandle)suballocate:(MTLSizeAndAlign)allocation placement:(std::optional<NSUInteger>)placement
                resource:(NAMDirectResource*)resource meta:(const DirectHeapAllocMeta&)meta
                doesNotFit:(bool*)doesNotFit heapFull:(bool*)heapFull
{
    if (doesNotFit)
        *doesNotFit = false;
    if (heapFull)
        *heapFull = false;
    // The tiles of a sparse heap are for textures, and only once they are mapped.
    if (!allocation.size || self.type == MTLHeapTypeSparse || bool(placement) != (self.type == MTLHeapTypePlacement))
        return {};
    auto lease = std::make_shared<DirectHeapLease>();
    lease->resource = resource;
    const uint64_t heapId = [self globalTraceObjectID];
    const uintptr_t heapPtr = uintptr_t((__bridge const void*)self);
    const uint64_t heapIova = render::unwrap(backing.get()).gpu_address();
    const uint64_t resourceId = resource.allocationID;
    const uintptr_t resourcePtr = uintptr_t((__bridge const void*)resource);
    lease->heapId = heapId;
    lease->heapPtr = heapPtr;
    lease->heapIova = heapIova;
    lease->resourceId = resourceId;
    lease->resourcePtr = resourcePtr;
    lease->placedSize = allocation.size;
    lease->placedTicks = mach_continuous_approximate_time();
    lease->meta = meta;
    const auto extent = self.size;
    NSUInteger usedAfter = 0;
    size_t rangesAfter = 0;
    {
        std::lock_guard lock(ranges->mutex);
        if (!placement) {
            ranges->visitFree(extent, allocation.align, [&](NSUInteger start, NSUInteger bytes) {
                if (bytes < allocation.size)
                    return false;
                placement = start;
                return true;
            });
        }
        if (!placement || *placement % allocation.align || *placement > extent ||
            allocation.size > extent - *placement || allocation.size > NSUIntegerMax - ranges->used) {
            if (doesNotFit)
                *doesNotFit = true;
            // Only a valid request that does not fit (too big for the heap or
            // no free range large enough) is a normal heap-full answer; a
            // misaligned explicit offset keeps its failure report.
            if (heapFull && (!placement ||
                (*placement % allocation.align == 0 &&
                 (*placement > extent || allocation.size > extent - *placement ||
                  allocation.size > NSUIntegerMax - ranges->used))))
                *heapFull = true;
            return {};
        }
        lease->placedOffset = *placement;
        lease->entry = ranges->ranges.emplace(*placement, DirectHeapRanges::Entry{allocation.size, lease});
        ranges->used += allocation.size;
        usedAfter = ranges->used;
        rangesAfter = ranges->ranges.size();
        lease->owner = ranges;
    }
    const auto heapBytes = render::unwrap(backing.get()).contents();
    if (self.type == MTLHeapTypeAutomatic && *placement <= heapBytes.size() &&
        allocation.size <= heapBytes.size() - *placement) {
        lease->backingWeak = backing;
        lease->poison = heapBytes.data() + *placement;
        lease->poisonBytes = allocation.size;
    }
    if (self.type == MTLHeapTypePlacement) {
        resource.heapOffset = *placement;
    } else {
        resource.makeHeapAliasable = ^{ lease->makeAliasable(); };
        resource.noteHeapResourceReleased = ^{ lease->noteResourceReleased(); };
    }
    auto buffer = render::unwrap(backing.get()).suballocate(*placement, allocation.size, std::move(lease));
    if (render::RuntimeTrace::any_heap_capturing() && allocation.size >= kDirectHeapTraceMinBytes) {
        char spec[96];
        formatDirectHeapResourceSpec(spec, sizeof(spec), meta);
        char line[448];
        std::snprintf(line, sizeof(line),
                      "heap-place t_ns=%llu heap_id=%llu heap=0x%lx iova=0x%llx res=0x%lx res_id=%llu %s "
                      "offset=0x%lx(%lu) size=%lu res_iova=0x%llx heap_used=%lu heap_ranges=%zu",
                      (unsigned long long)directHeapMonotonicNs(), (unsigned long long)heapId,
                      (unsigned long)heapPtr, (unsigned long long)heapIova,
                      (unsigned long)resourcePtr, (unsigned long long)resourceId, spec,
                      (unsigned long)*placement, (unsigned long)*placement,
                      (unsigned long)allocation.size, (unsigned long long)(heapIova + *placement),
                      (unsigned long)usedAfter, rangesAfter);
        render::RuntimeTrace::emit_heap(line);
    }
    return {render::wrap(std::move(buffer)), piano_render_buffer_destroy};
}
- (void)recordPlacementRefusal:(const DirectHeapAllocMeta&)meta allocation:(MTLSizeAndAlign)allocation
                     placement:(std::optional<NSUInteger>)placement
{
    const uint64_t nowNs = directHeapMonotonicNs();
    const uint64_t heapId = [self globalTraceObjectID];
    const uintptr_t heapPtr = uintptr_t((__bridge const void*)self);
    const uint64_t heapIova = render::unwrap(backing.get()).gpu_address();
    const NSUInteger heapSize = self.size;

    if (auto* trace = directHeapRuntimeTrace())
        trace->check_heap();
    const bool armed = render::RuntimeTrace::any_heap_capturing();

    struct OccupiedSnapshot {
        NSUInteger offset = 0;
        NSUInteger size = 0;
        uint64_t placedNs = 0;
        uint64_t resourceId = 0;
        uintptr_t resourcePtr = 0;
        DirectHeapAllocMeta meta{};
        bool resourceReleased = false;
        bool aliasable = false;
        long leaseUseCount = 0;
        const void* leasePtr = nullptr;
        // Held outside ranges->mutex so dropping a last owner can never deadlock.
        std::shared_ptr<DirectHeapLease> leaseRef;
        __strong NAMDirectResource* resourceRef = nil;
    };

    NSUInteger occupiedBytes = 0;
    size_t occupiedRanges = 0;
    NSUInteger releasedRanges = 0;
    NSUInteger releasedBytes = 0;
    NSUInteger largestFree = 0;
    std::vector<OccupiedSnapshot> occupied;
    {
        std::lock_guard lock(ranges->mutex);
        occupiedBytes = ranges->used;
        occupiedRanges = ranges->ranges.size();
        releasedRanges = ranges->releasedRanges;
        releasedBytes = ranges->releasedBytes;
        ranges->visitFree(heapSize, std::max(NSUInteger(1), allocation.align), [&](NSUInteger, NSUInteger bytes) {
            largestFree = std::max(largestFree, bytes);
            return false;
        });
        if (armed) {
            occupied.reserve(occupiedRanges);
            for (const auto& [start, entry] : ranges->ranges) {
                OccupiedSnapshot item;
                item.offset = start;
                item.size = entry.size;
                if (auto lease = entry.lease.lock()) {
                    item.placedNs = directHeapPlacedNs(lease->placedTicks, nowNs);
                    item.resourceId = lease->resourceId;
                    item.resourcePtr = lease->resourcePtr;
                    item.meta = lease->meta;
                    item.resourceReleased = lease->resourceReleased;
                    item.aliasable = lease->aliasable;
                    item.leaseUseCount = std::max<long>(0, lease.use_count() - 1);
                    item.leasePtr = lease.get();
                    item.resourceRef = lease->resource;
                    item.leaseRef = std::move(lease);
                }
                occupied.push_back(std::move(item));
            }
        }
    }

    directHeapLogAlwaysOnRefusal(nowNs, heapId, heapSize, meta, allocation,
                                 occupiedRanges, occupiedBytes, releasedRanges, releasedBytes, largestFree);
    if (!armed)
        return;

    @autoreleasepool {
        const std::string caller = directHeapCallerFrames(2, 6);
        const auto holders = directHeapTraceSnapshot();
        std::vector<std::string> lines;
        lines.reserve(occupied.size() + 2);

        char reqOffset[32];
        if (placement)
            std::snprintf(reqOffset, sizeof(reqOffset), "0x%lx", (unsigned long)*placement);
        else
            std::snprintf(reqOffset, sizeof(reqOffset), "auto");
        char reqSpec[96];
        if (meta.isTexture)
            std::snprintf(reqSpec, sizeof(reqSpec), "req_kind=tex req_dims=%ux%u req_fmt=%u",
                          meta.width, meta.height, meta.pixelFormat);
        else
            std::snprintf(reqSpec, sizeof(reqSpec), "req_kind=buf req_len=%llu",
                          (unsigned long long)meta.logicalSize);

        char header[768];
        std::snprintf(header, sizeof(header),
                      "heap-refusal-begin t_ns=%llu heap_id=%llu heap=0x%lx iova=0x%llx heap_size=%lu "
                      "%s req_size=%lu req_align=%lu req_offset=%s heap_used=%lu heap_ranges=%zu "
                      "heap_largest_free=%lu heap_released_ranges=%lu heap_released_bytes=%lu caller=%.240s",
                      (unsigned long long)nowNs, (unsigned long long)heapId,
                      (unsigned long)heapPtr, (unsigned long long)heapIova, (unsigned long)heapSize,
                      reqSpec, (unsigned long)allocation.size, (unsigned long)allocation.align, reqOffset,
                      (unsigned long)occupiedBytes, occupiedRanges, (unsigned long)largestFree,
                      (unsigned long)releasedRanges, (unsigned long)releasedBytes, caller.c_str());
        lines.emplace_back(header);

        for (size_t i = 0; i < occupied.size(); ++i) {
            const auto& item = occupied[i];
            const void* resKey = reinterpret_cast<const void*>(item.resourcePtr);

            std::string endedDetail;
            for (NAMDirectEncoder* enc : holders.endedEncoders) {
                if ([enc isKindOfClass:NAMDirectComputeEncoder.class])
                    [(NAMDirectComputeEncoder*)enc directHeapInspectResource:resKey result:endedDetail];
                else if ([enc isKindOfClass:NAMDirectRenderEncoder.class])
                    directHeapInspectRenderEncoder((NAMDirectRenderEncoder*)enc, resKey, endedDetail);
            }

            std::string inflightDetail;
            std::string uncommittedDetail;
            std::unordered_set<const void*> seenResidencies;
            for (NAMDirectCommandBuffer* cb : holders.commandBuffers) {
                const auto cbMatch = [cb directHeapInspectResource:resKey lease:item.leasePtr];
                if (cbMatch.residencyPtr)
                    seenResidencies.insert(cbMatch.residencyPtr);
                if (cbMatch.inflight) {
                    if (!inflightDetail.empty())
                        inflightDetail += ',';
                    inflightDetail += cbMatch.detail;
                } else if (cbMatch.uncommitted) {
                    if (!uncommittedDetail.empty())
                        uncommittedDetail += ',';
                    uncommittedDetail += cbMatch.detail;
                }
            }
            for (const auto& res : holders.residencies) {
                if (!res || seenResidencies.find(res.get()) != seenResidencies.end())
                    continue;
                bool matched = false;
                if (item.leasePtr && res->heapLeaseKeys.find(item.leasePtr) != res->heapLeaseKeys.end()) {
                    if (!inflightDetail.empty())
                        inflightDetail += ',';
                    inflightDetail += "residency:heap_lease";
                    matched = true;
                }
                if (!matched && res->resources && resKey) {
                    for (id obj in res->resources) {
                        const void* objPtr = (__bridge const void*)obj;
                        const bool resHit = (objPtr == resKey ||
                            ([obj isKindOfClass:NAMDirectTexture.class] &&
                             (__bridge const void*)((NAMDirectTexture*)obj)->_rootTexture == resKey));
                        if (resHit) {
                            if (!inflightDetail.empty())
                                inflightDetail += ',';
                            inflightDetail += "residency:res";
                            break;
                        }
                    }
                }
            }

            const bool hasEnded = !endedDetail.empty();
            const bool hasInflight = !inflightDetail.empty();
            const bool hasUncommitted = !uncommittedDetail.empty();
            std::string holderSummary;
            auto addHolder = [&](const char* name) {
                if (!holderSummary.empty())
                    holderSummary += '+';
                holderSummary += name;
            };
            if (hasEnded) addHolder("ended_encoder");
            if (hasInflight) addHolder("inflight_cb");
            if (hasUncommitted) addHolder("uncommitted_cb");
            if (holderSummary.empty()) {
                if (item.resourceReleased && item.leaseUseCount > 0)
                    holderSummary = "gpu_lease";
                else if (!item.resourceReleased)
                    holderSummary = "external";
                else
                    holderSummary = "unknown";
            }

            char itemSpec[96];
            formatDirectHeapResourceSpec(itemSpec, sizeof(itemSpec), item.meta);
            const uint64_t ageUs = (item.placedNs && nowNs >= item.placedNs) ? (nowNs - item.placedNs) / 1000 : 0;
            char row[640];
            std::snprintf(row, sizeof(row),
                          "heap-refusal-range idx=%zu/%zu heap_id=%llu res=0x%lx res_id=%llu %s "
                          "offset=0x%lx(%lu) size=%lu placed_ns=%llu age_us=%llu released=%d "
                          "aliasable=%d lease_use_count=%ld ended_encoder=%d(%.96s) "
                          "inflight_cb=%d(%.96s) uncommitted_cb=%d(%.64s) holder=%s",
                          i, occupied.size(), (unsigned long long)heapId,
                          (unsigned long)item.resourcePtr, (unsigned long long)item.resourceId, itemSpec,
                          (unsigned long)item.offset, (unsigned long)item.offset, (unsigned long)item.size,
                          (unsigned long long)item.placedNs, (unsigned long long)ageUs,
                          int(item.resourceReleased), int(item.aliasable), item.leaseUseCount,
                          int(hasEnded), hasEnded ? endedDetail.c_str() : "none",
                          int(hasInflight), hasInflight ? inflightDetail.c_str() : "none",
                          int(hasUncommitted), hasUncommitted ? uncommittedDetail.c_str() : "none",
                          holderSummary.c_str());
            lines.emplace_back(row);
        }

        char footer[96];
        std::snprintf(footer, sizeof(footer), "heap-refusal-end heap_id=%llu ranges=%zu",
                      (unsigned long long)heapId, occupied.size());
        lines.emplace_back(footer);
        render::RuntimeTrace::emit_heap_lines(lines);
        occupied.clear();
    }
}
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options
                           placement:(std::optional<NSUInteger>)placement
{
    const uint64_t storage = (options >> MTLResourceStorageModeShift) & 0xf;
    char context[160];
    std::snprintf(context, sizeof(context), "op=heap_newBuffer storage=%s size=%lu",
                  piano::direct::storage_mode_name(storage), (unsigned long)length);
    try {
        if (![self matchesOptions:options]) {
            char detail[224];
            std::snprintf(detail, sizeof(detail), "%s cause=options_mismatch", context);
            piano::direct::record_failure(piano::direct::FailureReason::creation_buffer_refused, detail);
            return nil;
        }
        const auto allocation = [self.device heapBufferSizeAndAlignWithLength:length options:options];
        const DirectHeapAllocMeta meta{.isTexture = false, .logicalSize = length};
        auto* buffer = [NAMDirectBuffer new];
        bool doesNotFit = false, heapFull = false;
        buffer->backing = [self suballocate:allocation placement:placement resource:buffer
                                       meta:meta doesNotFit:&doesNotFit heapFull:&heapFull];
        if (!buffer->backing) {
            if (doesNotFit)
                [self recordPlacementRefusal:meta allocation:allocation placement:placement];
            if (heapFull) {
                piano::direct::record_heap_full(allocation.size, self.size,
                                                [self largestFreeForAlignment:allocation.align]);
                return nil;
            }
            char detail[768];
            std::snprintf(detail, sizeof(detail), "%s cause=suballocate_failed", context);
            [self appendPlacementDiagnostics:detail capacity:sizeof(detail) alignment:allocation.align];
            piano::direct::record_failure(piano::direct::FailureReason::creation_buffer_refused, detail);
            return nil;
        }
        buffer.device = self.device;
        buffer.resourceOptions = options;
        buffer.heap = self;
        buffer.length = length;
        return buffer;
    } catch (const std::exception& e) {
        char detail[320];
        std::snprintf(detail, sizeof(detail), "%s detail=%.180s", context, e.what());
        piano::direct::record_failure(piano::direct::FailureReason::creation_buffer_refused, detail);
        return nil;
    }
}
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options
{
    return [self newBufferWithLength:length options:options placement:std::nullopt];
}
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options offset:(NSUInteger)offset
{
    return [self newBufferWithLength:length options:options placement:offset];
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor*)desc placement:(std::optional<NSUInteger>)placement
{
    // WindowServer places several textures every frame: the description is written only for a refusal.
    const auto refuse = [&](const char* cause, NSUInteger alignment = 0) {
        char base[256], context[768];
        formatDirectTextureDetail(base, sizeof(base), placement ? "heap_newTexture_atOffset" : "heap_newTexture", desc);
        std::snprintf(context, sizeof(context), "%s heap_size=%lu offset=%lu", base,
                      (unsigned long)self.size, (unsigned long)placement.value_or(0));
        if (alignment)
            [self appendPlacementDiagnostics:context capacity:sizeof(context) alignment:alignment];
        return refuseDirectTexture(context, cause);
    };
    if (!desc)
        return refuse("missing Direct heap texture descriptor");
    const char* cause;
    const auto format = directDeviceTextureFormat(desc, placement ? "heap.newTextureWithDescriptor:offset:" :
                                                                         "heap.newTextureWithDescriptor:", cause);
    if (!format)
        return refuse(cause);
    if (bool(placement) != (self.type == MTLHeapTypePlacement))
        return refuse("Direct heap placement does not match the heap type");
    const bool memoryless = desc.storageMode == MTLStorageModeMemoryless;
    if (memoryless ? bool(placement) : ![self matchesOptions:desc.resourceOptions])
        return refuse("Direct heap texture options do not match the heap");
    if (self.type == MTLHeapTypeSparse) {
        if (memoryless || directAttachmentStorage(desc, format->texture).value_or(format->texture) != format->texture)
            return refuse("a texture of this pixel format or type cannot be sparse");
        auto* texture = directSparseTexture(self.device, desc, format->texture, uint32_t(sparse->tileBytes), cause);
        if (!texture)
            return refuse(cause);
        texture.heap = self;
        texture->_sparse->heap = sparse;
        return texture;
    }
    auto prepared = directHeapTextureLayout(desc, format->texture, cause);
    if (!prepared)
        return refuse(cause);
    auto* texture = [NAMDirectTexture new];
    if (!memoryless) {
        const MTLSizeAndAlign allocation = prepared->sizeAndAlign;
        const DirectHeapAllocMeta meta{
            .isTexture = true,
            .width = uint32_t(desc.width),
            .height = uint32_t(desc.height),
            .pixelFormat = uint32_t(desc.pixelFormat),
            .logicalSize = prepared->image.size_bytes(),
        };
        bool doesNotFit = false, heapFull = false;
        texture->backing = [self suballocate:allocation placement:placement resource:texture
                                        meta:meta doesNotFit:&doesNotFit heapFull:&heapFull];
        if (!texture->backing) {
            if (doesNotFit)
                [self recordPlacementRefusal:meta allocation:allocation placement:placement];
            if (heapFull) {
                piano::direct::record_heap_full(allocation.size, self.size,
                                                [self largestFreeForAlignment:allocation.align]);
                return nil;
            }
            return refuse("Direct heap texture placement does not fit", allocation.align);
        }
    }
    texture.heap = self;
    texture.device = self.device;
    texture.descriptor = [desc copy];
    texture.resourceOptions = desc.resourceOptions;
    texture->layout = std::move(prepared->image);
    if (tex::format_info(format->texture).numeric == tex::Numeric::Video)
        texture->_videoMatrix = directVideoMatrix(desc, nullptr);
    directNoteHeapTexture(texture);
    return texture;
}

- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor*)desc
{
    return [self newTextureWithDescriptor:desc placement:std::nullopt];
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor*)desc offset:(NSUInteger)offset
{
    return [self newTextureWithDescriptor:desc placement:offset];
}
@end

static void directRetainHeapLeases(id object, std::vector<std::shared_ptr<void>>& leases,
                                   std::unordered_set<const void*>& seen)
{
    if (![object isKindOfClass:NAMDirectHeap.class])
        return;
    auto* heap = (NAMDirectHeap*)object;
    if (heap.type != MTLHeapTypeAutomatic)
        return;
    std::vector<std::shared_ptr<DirectHeapLease>> snapshot;
    // Destroy temporary strong refs and skipped leases outside ranges->mutex:
    // dropping the last owner can run -dealloc (noteResourceReleased) or
    // ~DirectHeapLease (release), both of which lock ranges->mutex.
    std::vector<std::shared_ptr<DirectHeapLease>> skipped;
    std::vector<__strong id> probed;
    {
        std::lock_guard lock(heap->ranges->mutex);
        const auto count = heap->ranges->ranges.size();
        if (!count)
            return;
        snapshot.reserve(count);
        skipped.reserve(count);
        probed.reserve(count);
        for (const auto& [_, entry] : heap->ranges->ranges) {
            auto lease = entry.lease.lock();
            if (!lease || seen.find(lease.get()) != seen.end())
                continue;
            if (lease->resourceReleased) {
                skipped.push_back(std::move(lease));
                continue;
            }
            if (id resource = lease->resource) {
                probed.push_back(resource);
                snapshot.push_back(std::move(lease));
            } else {
                skipped.push_back(std::move(lease));
            }
        }
    }
    probed.clear();
    skipped.clear();
    if (snapshot.empty())
        return;
    leases.reserve(leases.size() + snapshot.size());
    for (auto& lease : snapshot) {
        if (seen.insert(lease.get()).second)
            leases.push_back(std::move(lease));
    }
}

static bool wantsPipelineReflection(MTLPipelineOption options, bool reflection)
{
    return reflection && (options & (MTLPipelineOptionArgumentInfo | MTLPipelineOptionBufferTypeInfo));
}

static native::DirectShaderArchiveAccess directPipelineArchive(id<MTLDevice> device, MTLPipelineOption options,
                                                              NSArray<id<MTLBinaryArchive>>* archives)
{
    if (!(options & MTLPipelineOptionFailOnBinaryArchiveMiss))
        return {};
    return {.find = [device, archives](const native::DirectShaderKey& key) {
        std::shared_ptr<const native::DirectCachedShader> shader;
        for (id<MTLBinaryArchive> archive in archives) {
            if ([archive isKindOfClass:NAMDirectBinaryArchive.class] && archive.device == device &&
                (shader = [(NAMDirectBinaryArchive*)archive shaderForKey:key]))
                break;
        }
        return shader;
    }};
}

static NAMDirectComputePipeline* makeDirectComputePipeline(id<MTLDevice> device,
    MTLComputePipelineDescriptor* descriptor, const native::DirectShaderArchiveAccess& archive, NSData* tileInputs,
    MTLFunctionType type, NSData* meshInputs)
{
    auto* function = descriptor.computeFunction;
    verifyObject((NAMDirectObject*)function, NAMDirectFunction.class, device);
    if (!function || function.functionType != type)
        throw std::invalid_argument("unsupported Direct compute pipeline descriptor");
    MTLLinkedFunctions* links = descriptor.linkedFunctions;
    for (NSArray* list in @[links.functions ?: @[], links.privateFunctions ?: @[], links.binaryFunctions ?: @[]])
        for (id linked in list)
            verifyObject((NAMDirectObject*)linked, NAMDirectFunction.class, device);
    for (id library in descriptor.preloadedLibraries)
        verifyObject((NAMDirectObject*)library, NAMDirectDynamicLibrary.class, device);
    auto* pipeline = [NAMDirectComputePipeline new];
    pipeline.device = device;
    pipeline.function = (NAMDirectFunction*)function;
    pipeline.supportIndirectCommandBuffers = descriptor.supportIndirectCommandBuffers;
    pipeline.linkedFunctions = (NSArray<NAMDirectFunction*>*)links.functions;
    pipeline.privateFunctions = (NSArray<NAMDirectFunction*>*)links.privateFunctions;
    pipeline.binaryFunctions = (NSArray<NAMDirectFunction*>*)links.binaryFunctions;
    pipeline.preloadedLibraries = descriptor.preloadedLibraries;
    pipeline.label = descriptor.label;
    pipeline.tileInputs = tileInputs;
    pipeline.meshInputs = meshInputs;
    [pipeline queryInfoWithMaxThreads:uint32_t(std::min<NSUInteger>(
        descriptor.maxTotalThreadsPerThreadgroup, UINT32_MAX)) archive:archive];
    return pipeline;
}

static NAMDirectTilePipeline* makeDirectTilePipeline(id<MTLDevice> device, MTLTileRenderPipelineDescriptor* descriptor,
                                                     const native::DirectShaderArchiveAccess& archive)
{
    if (!descriptor)
        throw std::invalid_argument("missing Direct tile pipeline descriptor");
    if (descriptor.rasterSampleCount > 1)
        throw std::invalid_argument("unsupported Direct multisampled tile pipeline");
    auto* kernel = [MTLComputePipelineDescriptor new];
    kernel.computeFunction = descriptor.tileFunction;
    if (descriptor.label)   // the framework asserts on nil
        kernel.label = descriptor.label;
    kernel.maxTotalThreadsPerThreadgroup = descriptor.maxTotalThreadsPerThreadgroup;
    kernel.linkedFunctions = descriptor.linkedFunctions;
    kernel.preloadedLibraries = descriptor.preloadedLibraries;
    auto* pipeline = [NAMDirectTilePipeline new];
    std::array<uint32_t, 9> inputs{};
    for (NSUInteger i = 0; i < pipeline->colors.size(); ++i) {
        pipeline->colors[i] = descriptor.colorAttachments[i].pixelFormat;
        inputs[i] = u32(pipeline->colors[i]);
    }
    inputs[8] = pipeline->tileSized = descriptor.threadgroupSizeMatchesTileSize;
    pipeline.device = device;
    pipeline.label = descriptor.label;
    pipeline->tileFunction = YES;
    pipeline->vertexName = pipeline->fragmentName = @"none";
    pipeline->kernel = makeDirectComputePipeline(device, kernel, archive, [NSData dataWithBytes:inputs.data() length:sizeof(inputs)]);
    return pipeline;
}

static NSArray* directMeshStagePreloaded(MTLMeshRenderPipelineDescriptor* descriptor, const char* getter, const void* key)
{
    const SEL sel = sel_registerName(getter);
    if ([descriptor respondsToSelector:sel])
        return ((NSArray* (*)(id, SEL))objc_msgSend)(descriptor, sel);
    return objc_getAssociatedObject(descriptor, key);
}

// An object or mesh function as the kernel that runs it.
static NAMDirectComputePipeline* makeDirectMeshKernel(id<MTLDevice> device, id<MTLFunction> function, MTLFunctionType type,
    NSUInteger most, MTLSize required, MTLLinkedFunctions* links, NSArray* preloaded, NSData* inputs,
    const native::DirectShaderArchiveAccess& archive, NSArray<NAMDirectArgument*>* __strong* entries)
{
    auto* kernel = [MTLComputePipelineDescriptor new];
    kernel.computeFunction = function;
    kernel.maxTotalThreadsPerThreadgroup = most ?: required.width * required.height * required.depth;
    kernel.linkedFunctions = links;
    kernel.preloadedLibraries = preloaded;
    auto* pipeline = makeDirectComputePipeline(device, kernel, archive, nil, type, inputs);
    *entries = directComputePipelineReflection(kernel).entries;
    for (NAMDirectArgument* entry in *entries) {
        const auto& binding = entry->binding;
        for (const auto own : {native::mesh_records_slot, native::mesh_work_slot})
            if (binding.used && binding.type == uint32_t(MTLArgumentTypeBuffer) && own >= binding.index &&
                own < binding.index + std::max<size_t>(binding.array_length, 1))
                throw std::invalid_argument("an object or mesh function that uses buffer " + std::to_string(own) +
                                            " is not implemented");
    }
    directReadOnlySlots(*entries, pipeline->readOnlyBuffers, pipeline->readOnlyTextures);
    pipeline.argumentHandles = directArgumentHandles(*entries);
    return pipeline;
}

static NAMDirectMeshPipeline* makeDirectMeshPipeline(id<MTLDevice> device, MTLMeshRenderPipelineDescriptor* descriptor,
                                                     const native::DirectShaderArchiveAccess& archive,
                                                     NAMDirectRenderReflection* __strong* reflection)
{
    if (!descriptor)
        throw std::invalid_argument("missing Direct mesh pipeline descriptor");
    if (descriptor.meshFunction.functionType != MTLFunctionTypeMesh)
        throw std::invalid_argument("Direct mesh pipeline has no mesh function");
    // Every amplification would need the mesh function's dispatches again.
    if (descriptor.maxVertexAmplificationCount > 1)
        throw std::invalid_argument("unsupported vertex amplification of a Direct mesh pipeline");
    auto* entries = [NAMDirectRenderReflection new];
    entries.vertexEntries = @[];
    MTLSize objectThreads = MTLSizeMake(0, 0, 0), meshThreads = objectThreads;
    if (@available(macOS 26.0, iOS 26.0, *)) {
        objectThreads = descriptor.requiredThreadsPerObjectThreadgroup;
        meshThreads = descriptor.requiredThreadsPerMeshThreadgroup;
    }
    NSArray* objectPreloaded = directMeshStagePreloaded(descriptor, "objectPreloadedLibraries", &directObjectPreloadedKey);
    NSArray* meshPreloaded = directMeshStagePreloaded(descriptor, "meshPreloadedLibraries", &directMeshPreloadedKey);
    NSArray* fragmentPreloaded = directMeshStagePreloaded(descriptor, "fragmentPreloadedLibraries", &directFragmentPreloadedKey);
    NAMDirectComputePipeline* object = nil;
    NSData* payload = nil;
    __strong NSArray<NAMDirectArgument*>* found = nil;
    if (descriptor.objectFunction) {
        object = makeDirectMeshKernel(device, descriptor.objectFunction, MTLFunctionTypeObject,
                                      descriptor.maxTotalThreadsPerObjectThreadgroup, objectThreads,
                                      descriptor.objectLinkedFunctions, objectPreloaded, nil, archive, &found);
        entries.objectEntries = found;
        const uint32_t bytes = object.computeInfo.payload_bytes;
        payload = [NSData dataWithBytes:&bytes length:sizeof(bytes)];
    }
    auto* mesh = makeDirectMeshKernel(device, descriptor.meshFunction, MTLFunctionTypeMesh,
                                      descriptor.maxTotalThreadsPerMeshThreadgroup, meshThreads,
                                      descriptor.meshLinkedFunctions, meshPreloaded, payload, archive, &found);
    entries.meshEntries = found;

    auto* drawing = [MTLRenderPipelineDescriptor new];
    if (descriptor.label)   // the framework asserts on nil
        drawing.label = descriptor.label;
    drawing.vertexFunction = descriptor.meshFunction;
    drawing.fragmentFunction = descriptor.fragmentFunction;
    drawing.vertexLinkedFunctions = descriptor.meshLinkedFunctions;
    drawing.fragmentLinkedFunctions = descriptor.fragmentLinkedFunctions;
    if (meshPreloaded)
        drawing.vertexPreloadedLibraries = meshPreloaded;
    if (fragmentPreloaded)
        drawing.fragmentPreloadedLibraries = fragmentPreloaded;
    drawing.rasterSampleCount = descriptor.rasterSampleCount;
    drawing.alphaToCoverageEnabled = descriptor.alphaToCoverageEnabled;
    drawing.alphaToOneEnabled = descriptor.alphaToOneEnabled;
    drawing.rasterizationEnabled = descriptor.rasterizationEnabled;
    for (NSUInteger i = 0; i < 8; ++i)
        drawing.colorAttachments[i] = descriptor.colorAttachments[i];
    drawing.depthAttachmentPixelFormat = descriptor.depthAttachmentPixelFormat;
    drawing.stencilAttachmentPixelFormat = descriptor.stencilAttachmentPixelFormat;
    auto* pipeline = (NAMDirectMeshPipeline*)makeRenderPipelineOfCount(device, drawing, archive, 0);
    pipeline->object = object;
    pipeline->mesh = mesh;
    pipeline->objectThreads = objectThreads;
    pipeline->meshThreads = meshThreads;
    pipeline->gridMost = descriptor.maxTotalThreadgroupsPerMeshGrid ?: DirectMeshWork::gridTotal;
    if (descriptor.fragmentFunction) {
        const auto handles = render::looks_up_textures(pipeline->pipeline.get(), PIANO_RENDER_FRAGMENT);
        if (handles || reflection) {
            auto* fragFn = (NAMDirectFunction*)descriptor.fragmentFunction;
            if (drawing.fragmentLinkedFunctions || drawing.fragmentPreloadedLibraries.count || fragFn.dependencies.count) {
                std::string note;
                if (auto* reflected = directRenderPipelineReflection(drawing, note))
                    entries.fragmentEntries = reflected.fragmentEntries;
            }
            if (!entries.fragmentEntries)
                entries.fragmentEntries = directFunctionStageReflection(fragFn);
        }
        if (handles)
            pipeline->argumentHandles[PIANO_RENDER_FRAGMENT] = directArgumentHandles(entries.fragmentEntries);
    }
    if (reflection)
        *reflection = entries;
    return pipeline;
}

static void reportAllocationFailure(const char* resource, NSUInteger bytes, NSUInteger options, NSError* error)
{
    if (error && gDirectDeviceState->statsEnabled)
        fprintf(stderr, "native-metal direct: %s allocation %lu bytes (options 0x%lx): %s\n",
                resource, (unsigned long)bytes, (unsigned long)options, error.localizedDescription.UTF8String);
}

typedef struct {
    uint32_t a, b, c;
} NAMDirectShaderSampleBuffer;

@protocol NAMDirectBufferDescriptor
@property(nonatomic) NSUInteger length;
@property(nonatomic) MTLResourceOptions resourceOptions;
@optional
@property(nonatomic) void* contents;
@property(nonatomic) BOOL noCopy;
@property(nonatomic,copy) void (^deallocator)(void*, NSUInteger);
@property(nonatomic) NSUInteger alignment;
@property(nonatomic) IOSurfaceRef iosurface;
@property(nonatomic) uint64_t pinnedGPUAddress;
@property(nonatomic) uint64_t parentGPUAddress;
@property(nonatomic,strong) id addressRanges;
@property(nonatomic) NSInteger placementSparsePageSize;
@end

static bool directDesktopTiles() { return gDirectDeviceState->backend->compute->desktop_tiles(); }
static bool directScaledTiles() { return gDirectDeviceState->backend->compute->scaled_tiles(); }
#include "DirectSurface.inc"

extern "C" void piano_render_import_stats(uint64_t*, uint64_t*, uint64_t*);

// The object +[MTLLoader sliceIDForDevice:legacyDriverVersion:airntDriverVersion:] reads: it composes the
// slice id cpuType | subType << 32 from the device's targetDeviceArchitecture and asserts 700
// ("Target device architecture is nil") on nil, aborting every client that loads a device-slice archive
// (iconservicesagent's ~10 s relaunch loop). 27.3's Metal owns the real class, built here by name with no
// layout guessed: cpuType 0x01000013 (ARM64_E, the cputype every device-slice fat_arch carries, so the
// comparison is well-formed), subType 0x130 (this Adreno's own slice id, outside Apple's 0x53..0x252 set),
// the versions 0 (no Apple driver runs here). Where Metal has no such class, the own class below answers
// the same values; the reader never sees nil. Mirrors turnip-a830/frontend 0019 on the Direct device.
struct DirectTargetArchVersion {
    unsigned short major;
    unsigned char minor;
    unsigned char update;
};

@interface NAMDirectTargetArchitecture : NSObject
@end
@implementation NAMDirectTargetArchitecture {
    unsigned int _cpuType;
    unsigned int _subType;
    unsigned long long _driverVersion;
    DirectTargetArchVersion _version;
}
- (instancetype)init
{
    if ((self = [super init])) {
        _cpuType = 0x01000013;
        _subType = 0x130;
        _driverVersion = 0;
        _version = {0, 0, 0};
    }
    return self;
}
- (unsigned int)cpuType { return _cpuType; }
- (unsigned int)subType { return _subType; }
- (unsigned long long)driverVersion { return _driverVersion; }
- (DirectTargetArchVersion)version { return _version; }
- (unsigned int)versionCombined { return (_version.major << 16) | (_version.minor << 8) | _version.update; }
@end

static id directTargetDeviceArchitecture()
{
    static dispatch_once_t once;
    static id architecture;
    dispatch_once(&once, ^{
        Class cls = NSClassFromString(@"MTLTargetDeviceArchitecture");
        if (cls && class_respondsToSelector(cls, sel_registerName("setCpuType:")) &&
            class_respondsToSelector(cls, sel_registerName("setSubType:")) &&
            class_respondsToSelector(cls, sel_registerName("setDriverVersion:")) &&
            class_respondsToSelector(cls, sel_registerName("setVersion:"))) {
            id built = [[cls alloc] init];
            if (built) {
                const DirectTargetArchVersion version = {0, 0, 0};
                ((void (*)(id, SEL, unsigned int))objc_msgSend)(built, sel_registerName("setCpuType:"), 0x01000013u);
                ((void (*)(id, SEL, unsigned int))objc_msgSend)(built, sel_registerName("setSubType:"), 0x130u);
                ((void (*)(id, SEL, unsigned long long))objc_msgSend)(built, sel_registerName("setDriverVersion:"), 0ull);
                ((void (*)(id, SEL, DirectTargetArchVersion))objc_msgSend)(built, sel_registerName("setVersion:"), version);
                architecture = built;
                return;
            }
        }
        architecture = [NAMDirectTargetArchitecture new];
    });
    return architecture;
}

static Class directBaseClass(id self)
{
    // The registered base, not the dynamic superclass: a subclass of the Direct device must not resolve to itself.
#if defined(__arm64__)
    Class base = directDeviceBase;
#else
    Class base = Nil;
#endif
    return base ?: class_getSuperclass(object_getClass(self));
}

@implementation NAMDirectDeviceMethods
- (instancetype)initWithAcceleratorPort:(io_service_t)port
{
    // Initialize inherited _MTLDevice private state (dispatch queues,
    // _libraryBuilder, _pipelineLibraryBuilder, etc.) so Metal methods such as
    // -[_MTLDevice allowLibrariesFromOtherPlatforms] (invoked by MTLAddDevice
    // for Mac Catalyst and iOS-on-Mac processes) and -[_MTLDevice dealloc]
    // observe valid base-class ivars. The donor's lexical superclass is
    // NSObject, so invoke the runtime base class's -init directly.
    typedef id (*SuperInit)(id __attribute__((ns_consumed)), SEL) __attribute__((ns_returns_retained));
    SEL initSelector = @selector(init);
    auto superInit = reinterpret_cast<SuperInit>(class_getMethodImplementation(directBaseClass(self), initSelector));
    self = superInit(self, initSelector);
    if (!self)
        return nil;
    (void)port;
    const char* stats = std::getenv("PIANO_METAL_DIRECT_STATS");
    if (stats && !std::strcmp(stats, "1")) {
        std::atexit([] {
            uint64_t imports, bytes, window;
            piano_render_import_stats(&imports, &bytes, &window);
            std::fprintf(stderr, "native-metal direct: import_count=%llu import_bytes=%llu va_window_bytes=%llu\n",
                         (unsigned long long)imports, (unsigned long long)bytes, (unsigned long long)window);
        });
    }
    return self;
}
- (NSUInteger)directIOSurfaceImportCacheCount
{
    std::lock_guard lock(gDirectDeviceState->surfaceMutex);
    return gDirectDeviceState->surfaceImports.size();
}
- (uint64_t)registryID { return gDirectDeviceState->registryID; }
- (void)sampleTimestamps:(MTLTimestamp*)cpuTimestamp gpuTimestamp:(MTLTimestamp*)gpuTimestamp
{
    if (!cpuTimestamp || !gpuTimestamp)
        return;
    gpu_timing::ClockSample pair;
    const auto status = gpu_timing::sample_clock(*gDirectDeviceState->backend->transport, pair);
    if (status != kIOReturnSuccess)
        std::fprintf(stderr, "native-metal direct: GPU clock sample failed (0x%x)\n", unsigned(status));
    // Metal reports the CPU side in nanoseconds of the uptime clock (measured on a Mac: equal to
    // clock_gettime_nsec_np(CLOCK_UPTIME_RAW)); the GPU side stays in always-on ticks.
    static const mach_timebase_info_data_t timebase = [] {
        mach_timebase_info_data_t info{};
        mach_timebase_info(&info);
        return info;
    }();
    *cpuTimestamp = timebase.denom ? MTLTimestamp((unsigned __int128)pair.mach * timebase.numer / timebase.denom) : pair.mach;
    *gpuTimestamp = pair.gpu;
}
- (MTLTimestamp)queryTimestampFrequency { return native::detail::timing::counter_frequency; }
- (NSArray<id<MTLCounterSet>>*)counterSets { return directCounterSets(); }
- (BOOL)supportsCounterSampling:(MTLCounterSamplingPoint)point
{
    return std::ranges::find(directCounterSamplingPoints, point) != directCounterSamplingPoints.end();
}
- (id<MTLCounterSampleBuffer>)newCounterSampleBufferWithDescriptor:(MTLCounterSampleBufferDescriptor*)descriptor
                                                          error:(NSError**)error
{
    const auto mode = descriptor.storageMode;
    if (!descriptor || descriptor.counterSet != directCounterSets().firstObject ||
        (mode != MTLStorageModeShared && mode != MTLStorageModePrivate)) {
        directCounterError(error, MTLCounterSampleBufferErrorInvalid, @"Invalid Direct timestamp sample buffer descriptor");
        return nil;
    }
    NAMDirectSamples* samples = newDirectCounterStorage(NAMDirectSamples.class, self, descriptor.sampleCount, error);
    samples.label = descriptor.label;
    samples.storageMode = mode;
    return samples;
}
- (id<MTL4CounterHeap>)newCounterHeapWithDescriptor:(MTL4CounterHeapDescriptor*)descriptor
                                             error:(NSError**)error API_AVAILABLE(macos(26.0))
{
    if (!descriptor || descriptor.type != MTL4CounterHeapTypeTimestamp) {
        directCounterError(error, MTLCounterSampleBufferErrorInvalid, @"Invalid Direct timestamp counter heap descriptor");
        return nil;
    }
    return newDirectCounterStorage(NAMDirectCounterHeap.class, self, descriptor.count, error);
}
- (NSUInteger)sizeOfCounterHeapEntry:(MTL4CounterHeapType)type API_AVAILABLE(macos(26.0))
{
    static_assert(sizeof(MTL4TimestampHeapEntry) == 8);
    return type == MTL4CounterHeapTypeTimestamp ? sizeof(MTL4TimestampHeapEntry) : 0;
}
- (uint64_t)globalTraceObjectID { return gDirectDeviceState->traceID; }
- (io_service_t)acceleratorPort { return gDirectDeviceState->port; }
- (BOOL)shouldMaximizeConcurrentCompilation { return directTargetMaximized(); }
- (void)setShouldMaximizeConcurrentCompilation:(BOOL)value { directMaximizeTarget(value); }
- (void)initLimits {}
- (const void*)limits
{
    // _MTLDevice's accelerator initializer is bypassed for this device. Metal's descriptor checks and the base's own
    // getters read this table, so it holds the answers of the methods below, each at the word _MTLDevice's getter of
    // that name reads (tests/slim-caps compares every one). Words left 0 are features this device answers NO for:
    // tile shaders, conditional compute, and the levels and depth of an acceleration structure.
    static const auto words = [self] {
        std::array<uint32_t, 1024> table{};
        const auto put = [&](size_t first, std::initializer_list<uint64_t> values) {
            for (const uint64_t value : values)
                table[first++] = uint32_t(value);
        };
        put(0, {self.maxColorAttachments * 128, self.linearTextureArrayAlignmentBytes, self.linearTextureArrayAlignmentSlice});
        put(8, {self.maxColorAttachments, self.maxVertexAttributes,
                self.maxVertexBuffers, self.maxVertexTextures, self.maxVertexSamplers, self.maxVertexInlineDataSize,
                self.maxInterpolants,
                self.maxFragmentBuffers, self.maxFragmentTextures, self.maxFragmentSamplers, self.maxFragmentInlineDataSize,
                self.maxComputeBuffers, self.maxComputeTextures, self.maxComputeSamplers, self.maxComputeInlineDataSize,
                native::buffer_slots, self.maxTotalComputeThreadsPerThreadgroup, self.maxComputeThreadgroupMemory,
                std::bit_cast<uint32_t>(self.maxLineWidth), std::bit_cast<uint32_t>(self.maxPointSize),
                self.maxVisibilityQueryOffset});
        put(30, {self.minConstantBufferAlignmentBytes, self.minBufferNoCopyAlignmentBytes,
                 self.maxTextureWidth1D, self.maxTextureWidth2D, self.maxTextureHeight2D,
                 self.maxTextureWidth3D, self.maxTextureHeight3D, self.maxTextureDepth3D,
                 self.maxTextureDimensionCube, self.maxTextureLayers, self.linearTextureAlignmentBytes,
                 self.iosurfaceTextureAlignmentBytes, self.iosurfaceReadOnlyTextureAlignmentBytes,
                 self.deviceLinearTextureAlignmentBytes, self.deviceLinearReadOnlyTextureAlignmentBytes,
                 self.maxFunctionConstantIndices, self.maxComputeThreadgroupMemoryAlignmentBytes,
                 self.maxInterpolatedComponents, self.maxTessellationFactor,
                 // Resources of an argument buffer: Apple's tier 2 count. A shader finds one by its ID, in a table as
                 // long as the set needs (HandleTable.hpp).
                 500000, 500000, self.maxArgumentBufferSamplerCount, self.maxArgumentBufferSamplerCount,
                 32768,   // Fences are objects of this process; a Mac's answer.
                 self.maxViewportCount, self.maxCustomSamplePositions,
                 self.maxVertexAmplificationFactor, self.maxVertexAmplificationCount, self.maxTextureBufferWidth,
                 self.maxComputeAttributes, self.maxIOCommandsInFlight});
        table[63] = uint32_t(self.maxConstantBufferArguments);
        const uint64_t length = self.maxBufferLength;
        std::memcpy(&table[64], &length, sizeof(length));
        return table;
    }();
    return words.data();
}
- (NSUInteger)maxTextureWidth2D { return 16384; }
- (NSUInteger)maxTextureHeight2D { return 16384; }
- (NSUInteger)maxTextureWidth3D { return 2048; }
- (NSUInteger)maxTextureHeight3D { return 2048; }
- (NSUInteger)maxTextureDepth3D { return 2048; }
- (NSUInteger)maxTextureLayers { return 2048; }
- (void)initFeatureQueries {}
- (void)initGPUFamilySupport {}
- (void)initWorkarounds {}
- (void)initLogBufferResidencySet {}
- (BOOL)_registerInterestNotification { return YES; }
- (id)_deviceWrapper
{
    return gDirectDeviceState->deviceWrapper ?: self;
}
- (void)_setDeviceWrapper:(id)wrapper { gDirectDeviceState->deviceWrapper = wrapper; }
- (void)_setAcceleratorService:(id)service
{
    @synchronized(self) {
        gDirectDeviceState->acceleratorService = service;
    }
}
- (NSString*)label
{
    @synchronized(self) { return gDirectDeviceState->label; }
}
- (void)setLabel:(NSString*)label
{
    @synchronized(self) { gDirectDeviceState->label = [label copy]; }
}
- (NSMethodSignature*)methodSignatureForSelector:(SEL)selector
{
    // The donor's lexical superclass is NSObject, independent of the runtime base.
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

- (NSString*)name
{
    // Cycles 5.3 admits Apple-named unified-memory devices.
    return @"Piano A830 Direct (Apple Metal)";
}
- (NSString*)familyName { return @""; }
- (NSString*)productName { return @""; }
- (id<MTLDevice>)device { return self; }
- (BOOL)hasUnifiedMemory { return YES; }
- (BOOL)isLowPower { return YES; }
- (BOOL)isHeadless { return NO; }
- (BOOL)isRemovable { return NO; }
// The architecture object MTLLoader's slice-id path reads; nil aborts the reader (assert 700 above).
- (id)targetDeviceArchitecture { return directTargetDeviceArchitecture(); }
// Core Image passes the MTLArchitecture objects from a fat binary archive.
// Unlike successive Apple GPU generations, an Apple device slice is not
// compatible with this Adreno. Select only the Adreno's exact cpu/subtype;
// no candidate means the caller must use the archive's AIR fallback.
- (id)getMostCompatibleArchitecture:(NSArray*)architectures
{
    for (id candidate in architectures) {
        SEL type = sel_registerName("cpuType"), subtype = sel_registerName("cpuSubtype");
        if (![candidate respondsToSelector:type] || ![candidate respondsToSelector:subtype])
            continue;
        const auto cpu = ((uint32_t (*)(id, SEL))objc_msgSend)(candidate, type);
        const auto sub = ((uint32_t (*)(id, SEL))objc_msgSend)(candidate, subtype);
        if (cpu == 0x01000013 && sub == 0x130)
            return candidate;
    }
    return nil;
}
// MTL 552-555: sampled in place, rendered, blended, resolved and written through an RGBA16Float image (DirectCompanion.inc),
// and the drawables of a CAMetalLayer (dm-193). The panel is SDR: the compositor maps the layer into its own target.
// These are texture and drawable capabilities. DirectScanoutPlanner selects the final display surface separately.
- (BOOL)supportsExtendedXR10Formats { return YES; }
- (BOOL)supports32BitFloatFiltering { return YES; }
- (BOOL)supports32BitMSAA { return YES; }
- (BOOL)supportsBCTextureCompression { return YES; }
- (BOOL)isDepth24Stencil8PixelFormatSupported { return YES; }
- (BOOL)supportsRaytracing { return directRayTracing(); }
- (BOOL)supportsRaytracingFromRender { return NO; }
- (MTLAccelerationStructureSizes)accelerationStructureSizesWithDescriptor:(MTLAccelerationStructureDescriptor*)descriptor
{
    if (directRayTracing()) {
        try {
            const auto sizes = directASSizes(describeDirectBuild(descriptor));
            return {sizes.acceleration_structure_bytes, sizes.build_scratch_bytes, sizes.refit_scratch_bytes};
        } catch (const std::exception& error) {
            char detail[256];
            std::snprintf(detail, sizeof(detail), "op=accelStructSizes detail=%.210s", error.what());
            piano::direct::record_failure(piano::direct::FailureReason::creation_accel_struct_refused, detail);
        }
    }
    return {};
}
- (id<MTLAccelerationStructure>)newAccelerationStructureWithSize:(NSUInteger)size
{
    if (!directRayTracing() || !size) {
        char detail[160];
        std::snprintf(detail, sizeof(detail), "op=newAccelStruct size=%lu cause=%s",
                      (unsigned long)size, !directRayTracing() ? "rt_disabled" : "zero_size");
        piano::direct::record_failure(piano::direct::FailureReason::creation_accel_struct_refused, detail);
        return nil;
    }
    char context[128];
    std::snprintf(context, sizeof(context), "op=newAccelStruct size=%lu", (unsigned long)size);
    return makeMetal<id<MTLAccelerationStructure>>(nullptr, MTLCommandBufferErrorDomain,
                                                   piano::direct::FailureReason::creation_accel_struct_refused, context, [&] {
        auto* result = [NAMDirectAccelerationStructure new];
        result.device = self;
        result.size = size;
        result.resourceOptions = MTLResourceStorageModePrivate;
        result.placement = allocateDirectAS(size);
        if (!result.placement)
            throw std::out_of_range("Direct acceleration structure size overflows");
        return result;
    });
}
- (id<MTLAccelerationStructure>)newAccelerationStructureWithDescriptor:(MTLAccelerationStructureDescriptor*)descriptor
{
    if (!directRayTracing()) {
        piano::direct::record_failure(piano::direct::FailureReason::creation_accel_struct_refused,
                                      "op=newAccelStructWithDescriptor cause=rt_disabled");
        return nil;
    }
    NSUInteger size = 0;
    try {
        size = directASSizes(describeDirectBuild(descriptor)).acceleration_structure_bytes;
    } catch (const std::exception& error) {
        char detail[256];
        std::snprintf(detail, sizeof(detail), "op=newAccelStructWithDescriptor detail=%.190s", error.what());
        piano::direct::record_failure(piano::direct::FailureReason::creation_accel_struct_refused, detail);
        return nil;
    }
    return [self newAccelerationStructureWithSize:size];
}
- (BOOL)supportsFunctionPointers { return YES; }
- (BOOL)supportsBinaryArchives { return YES; }
- (id<MTLFunctionHandle>)functionHandleWithFunction:(id<MTLFunction>)function
{
    return directHandle(self, nil, 0, function);
}
- (MTLArgumentBuffersTier)argumentBuffersSupport { return MTLArgumentBuffersTier2; }
- (id<MTLArgumentEncoder>)newArgumentEncoderWithArguments:(NSArray<MTLArgumentDescriptor*>*)arguments
{
    return directDescriptorEncoder(self, arguments);
}
- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferBinding:(id<MTLBufferBinding>)binding
{
    if (![binding isKindOfClass:NAMDirectArgument.class] || binding.type != MTLBindingTypeBuffer)
        return nil;
    return [((NAMDirectArgument*)binding)->sourceFunction newArgumentEncoderWithBufferIndex:binding.index];
}
- (MTLReadWriteTextureTier)readWriteTextureSupport { return MTLReadWriteTextureTier2; }
- (NSUInteger)maximumConcurrentCompilationTaskCount { return directTargetProcesses(); }
- (NSUInteger)maxThreadExecutionWidth { return 32; }
- (NSUInteger)maxTotalThreadExecutionWidth { return 32; }
- (BOOL)supportsTextureSampleCount:(NSUInteger)count { return count == 1 || count == 2 || count == 4 || count == 8; }
- (BOOL)supportsSampleCount:(NSUInteger)count { return [self supportsTextureSampleCount:count]; }
- (BOOL)metalAssertionsEnabled { return gDirectDeviceState->metalAssertionsEnabled.load(); }
- (void)setMetalAssertionsEnabled:(BOOL)enabled { gDirectDeviceState->metalAssertionsEnabled.store(enabled); }
- (NSUInteger)doubleFPConfig { return 0; }
// The bits have no public names. An M5 Pro and the reference A830 driver both answer these.
- (NSUInteger)singleFPConfig { return 0x54; }
- (NSUInteger)halfFPConfig { return 0xe; }
// Limits and features Core Animation's Metal context (and other frameworks) read to pick a render path; the
// CADesktopHost census lists them. Inherited from _MTLDevice, whose feature tables this device never fills, they read
// 0: no colour attachments, no fragment textures, zero alignments. Each answer is what the Direct path executes.
- (NSUInteger)maxColorAttachments { return 8; }
- (NSUInteger)maxFragmentTextures { return 31; }          // GFX_TEXTURE_SLOTS (gfx/air.h), the Apple1 to Apple3 limit
- (NSUInteger)maxFragmentSamplers { return 16; }          // GFX_SAMPLER_SLOTS
- (NSUInteger)maxVertexTextures { return 31; }
- (NSUInteger)maxVertexSamplers { return 16; }
- (NSUInteger)minConstantBufferAlignmentBytes { return 64; }   // Gen8 uniform buffer offsets, as Turnip reports them
// One alignment for a linear texture of any format, from a buffer or an IOSurface: the largest
// minimumLinearTextureAlignmentForPixelFormat: answer (16 texels of RGBA32Float), a multiple of every other.
- (NSUInteger)deviceLinearTextureAlignmentBytes { return 256; }
- (NSUInteger)deviceLinearReadOnlyTextureAlignmentBytes { return 256; }
// Core Image's CIMetalTextureCreateFromPaddedIOSurface rejects a surface
// before calling us when its row pitch is not divisible by these answers.
// Match Apple's 16-byte IOSurface answers. A writable import whose pitch
// needs repacking uses a shadow and copies its logical rows back at completion.
- (NSUInteger)iosurfaceTextureAlignmentBytes { return 16; }
- (NSUInteger)iosurfaceReadOnlyTextureAlignmentBytes { return 16; }
// Direct render implements GMEM and SYSMEM framebuffer fetch (input attachments,
// SP_PS_TEXMEMOBJ_BASE/TSIZE, Turnip 0007 wait set and GRAS_SC_CNTL overlap ordering).
// Answering NO causes Core Animation's fc_dest_count=1 corner/avatar shape-mask passes
// (fixed_frag_lph_cpf) to specialize with fc_framebuffer_fetch=0 and fc_has_attachment_0=0,
// dead-code-eliminating their varyings to (0,0,0,0) corner triangles (45-deg chamfers/diamonds).
- (BOOL)isFramebufferReadSupported { return YES; }
// Apple-GPU tile shaders and raster order groups are not part of the Direct render path.
- (BOOL)supportsTileShaders { return NO; }
- (BOOL)supportsRasterOrderGroups { return NO; }
- (BOOL)areRasterOrderGroupsSupported { return NO; }
// Memoryless render targets: a memoryless texture gets no storage. Its pass clears it or leaves it undefined and never
// loads or stores it (the engine refuses both, as Metal's validation does), so it transfers no tile bytes for it (render
// case memoryless). Blits, sampling, views, CPU access and resolve into one are refused as on Metal. A multisample or
// depth attachment makes a GMEM pass; where the tiler cannot hold the pass, and for a colour alone, the attachment gets
// scratch memory for the pass; a colour no draw uses is left out. Core Animation attaches two memoryless colours to every
// pass for its backdrop copies: on the CA desktop host its draws and their mode stay those of the answer NO, in fewer passes.
// Behavior reference: sqlsec/Snapdragon-Hackintosh PR #135 (MIT), merged as 69a0f6b; see tooling/metal/UPSTREAM.
// No 12-bit YCbCr formats; no client-storage texture without a buffer; no lossy compression.
- (BOOL)supportsMemorylessRenderTargets { return YES; }
- (BOOL)supportsYCBCRFormats12 { return NO; }
- (BOOL)supportsYCBCRPackedFormats12 { return NO; }
- (BOOL)supportsBufferlessClientStorageTexture { return NO; }
- (BOOL)supportsLossyCompression { return NO; }
// SIMD-group YES, native FP16 NO: the CAPS2 arm of the pad A/B (ab-caps-pad1-20261215-111710). Geekbench GPU is
// neutral (every sub-score within 2 %), Metal Performance Shaders probes pass, and app/API callers get the SIMD-group
// functions the A830 implements as subgroup operations. FP16 YES (CAPS1) switches Core Animation to half-precision
// render specializations, so it stays NO. vendorName keeps the _MTLDevice base answer, looked up by literal selector
// (not _cmd) so an alias such as the host census still reaches it.
- (NSString*)vendorName
{
    SEL selector = @selector(vendorName);
    auto implementation = class_getMethodImplementation(directBaseClass(self), selector);
    return ((NSString* (*)(id, SEL))implementation)(self, selector);
}
- (BOOL)supportsSIMDGroup { return YES; }
- (BOOL)supportsSIMDReduction { return YES; }
- (BOOL)supportsSIMDShuffleAndFill { return YES; }
// air/air.rs enables runtime descriptor arrays and non-uniform sampled and
// storage-image indexing. The compute encoder binds their 128 texture slots.
- (NSUInteger)maxComputeTextures { return native::texture_slots; }
- (NSUInteger)maxComputeSamplers { return native::sampler_slots; }
- (BOOL)supportsArrayOfTextures { return YES; }
- (BOOL)supportsWritableArrayOfTextures { return YES; }
- (BOOL)supportsReadWriteTextureArgumentsTier2 { return self.readWriteTextureSupport == MTLReadWriteTextureTier2; }
// Turnip's subgroup operations include SHUFFLE (and its broadcast form) but
// not QUAD on this Mesa pin; see air/air.rs's supported_operations table.
- (BOOL)supportsSIMDShufflesAndBroadcast { return YES; }
- (BOOL)supportsQuadShufflesAndBroadcast { return NO; }
// No Direct/A830 implementation backs the remaining Apple feature paths.
// Answering NO keeps MPS and Core Image on their ordinary compute fallbacks;
// a YES here would select kernels that the translator cannot execute.
// Bicubic: a cubic sampler (raw value 2) packs A6XX_TEX_CUBIC on 2D views of the non-integer, non-32-bit-float
// formats (tex::cubic_view), with the weights the kernel's CP init writes (KGSL's TPL1_BICUBIC_WEIGHTS_TABLE).
- (BOOL)supportsNorm16BCubicFiltering { return YES; }
- (BOOL)supportsFloat16BCubicFiltering { return YES; }
- (BOOL)supportsCommandBufferJump { return NO; }
- (BOOL)supportsAtomicWaitNotify { return NO; }
- (BOOL)supportsSIMDGroupParallelForwardProgress { return NO; }
- (BOOL)supportsPackUnpackSmallInteger { return NO; }
- (BOOL)supportsFP8 { return NO; }
- (BOOL)supportsAtomicFloat { return NO; }
- (BOOL)supportsConditionalLoadStore { return NO; }
- (BOOL)supportsMXU { return NO; }
- (BOOL)supportsComputeCompressedTextureWrite { return NO; }
- (BOOL)supportsTextureMultifetch { return NO; }
// Mode zero is the ordinary round-to-nearest-even texture store used by the
// compute profile. Explicit alternate rounding modes are not implemented.
- (BOOL)supportsTextureWriteRoundingMode:(NSUInteger)mode { return mode == 0; }
- (BOOL)supportsNativeHardwareFP16 { return YES; }
- (BOOL)supportsFamily:(MTLGPUFamily)family
{
    // Metal's table of pixel formats asks for the two families below that are NO (DirectFormatTable.inc).
    if (directFormatTableFamily(family) && directFormatTableAsks(__builtin_return_address(0)))
        return YES;
    // Match the common and early Apple families exposed by the SM8750 driver,
    // except Apple1: W-310 measured VectorKit satellite, hybrid and 3D satellite
    // selecting imageblockSampleLength passes when it answers YES, failing every
    // command buffer. Direct has only the implicit imageblock (DirectTile.inc). Re-enable only
    // after a VectorKit shader capture proves that every pass avoids unsupported
    // explicit imageblock/tile features, or those features are implemented, and a
    // tablet pixel check passes with zero failed command buffers. A descriptor
    // pass-through alone is not proof. Apple4 selects CA's compute blur, 3.4 times
    // as slow as its fragment blur on this GPU (14.1 against 4.1 ms per frame);
    // retain Mac1/2 for Chromium and WebKit's ANGLE ES 3.0 paths.
    return family == MTLGPUFamilyCommon1 || family == MTLGPUFamilyCommon2 ||
           family == MTLGPUFamilyCommon3 || family == MTLGPUFamilyApple2 ||
           family == MTLGPUFamilyApple3 ||
           family == MTLGPUFamilyMac1 || family == MTLGPUFamilyMac2 ||
           family == MTLGPUFamilyApple6 || family == MTLGPUFamilyApple7 ||
           family == MTLGPUFamilyMetal3 || family == MTLGPUFamilyMetal4;
}
// A legacy feature set is a family at an OS release, answered from supportsFamily:'s table so that both
// queries give one answer: iOS_GPUFamilyN_vM is MTLGPUFamilyAppleN (macOS 27.3 has every vM), macOS
// GPUFamily1_v1..v4 is Mac1 and GPUFamily2_v1 is Mac2, as Apple's own iOS/macOS family mapping. tvOS sets
// are not this platform (a Mac answers them NO, measured on an M5 Pro). ReadWriteTextureTier2 is the texture tier.
- (BOOL)deviceSupportsFeatureSet:(MTLFeatureSet)featureSet
{
    // MTLFeatureSet_iOS_GPUFamily1_v1 (0) to iOS_GPUFamily5_v1 (16): the N of each GPUFamilyN.
    static constexpr uint8_t appleFamily[] = {1, 2, 1, 2, 3, 1, 2, 3, 1, 2, 3, 4, 1, 2, 3, 4, 5};
    const auto set = NSUInteger(featureSet);
    if (set < std::size(appleFamily))
        return [self supportsFamily:MTLGPUFamily(MTLGPUFamilyApple1 + appleFamily[set] - 1)];
    switch (set) {
    case 10000: case 10001: case 10003: case 10004: // macOS GPUFamily1_v1..v4
        return [self supportsFamily:MTLGPUFamilyMac1];
    case 10005: // macOS GPUFamily2_v1
        return [self supportsFamily:MTLGPUFamilyMac2];
    case 10002: // macOS ReadWriteTextureTier2
        return self.readWriteTextureSupport == MTLReadWriteTextureTier2;
    default:
        return NO;
    }
}
- (BOOL)deviceOrFeatureProfileSupportsFeatureSet:(MTLFeatureSet)featureSet
{
    return [self deviceSupportsFeatureSet:featureSet];
}
- (BOOL)supportsFeatureSet:(MTLFeatureSet)featureSet
{
    return [self deviceOrFeatureProfileSupportsFeatureSet:featureSet];
}
// Truthful A830 Direct device properties, limits, and capability queries.
// Every value matches the Direct compute, render, texture, and VFD backends.
- (MTLArchitecture*)architecture
{
    Class base = directBaseClass(self);
    SEL selector = @selector(architecture);
    if (base != NSObject.class) {
        if (Method inherited = class_getInstanceMethod(base, selector))
            return ((MTLArchitecture* (*)(id, SEL))method_getImplementation(inherited))(self, selector);
    }
    return nil;
}
- (MTLDeviceLocation)location { return MTLDeviceLocationBuiltIn; }
- (NSUInteger)locationNumber { return 0; }
- (uint64_t)maxTransferRate { return 0; }
- (uint64_t)peerGroupID { return 0; }
- (uint32_t)peerIndex { return 0; }
- (uint32_t)peerCount { return 0; }
- (NSUInteger)currentAllocatedSize { return directAllocatedBytes.load(std::memory_order_relaxed); }
// The samplers of argument buffers are found by ID, not by one of the 16 binding slots: the count of Apple's feature
// table for Apple6 and Apple7.
- (NSUInteger)maxArgumentBufferSamplerCount { return 2048; }
- (NSUInteger)maxViewportCount { return kDirectViewportMax; }
- (NSUInteger)maxComputeBuffers { return native::buffer_slots; }
- (NSUInteger)maxVertexBuffers { return native::buffer_slots; }
- (NSUInteger)maxFragmentBuffers { return native::buffer_slots; }
- (NSUInteger)maxConstantBufferArguments { return native::buffer_slots; }
- (NSUInteger)maxTextureBufferWidth { return tex::max_typed_buffer_elements; }
- (NSUInteger)maxTotalComputeThreadsPerThreadgroup { return 1024; }
- (NSUInteger)maxTextureWidth1D { return 16384; }
- (NSUInteger)maxTextureDimensionCube { return 16384; }
- (NSUInteger)maxVertexAttributes { return 31; }        // GFX_VERTEX_ATTRIBUTES
// Fast resource loading (MTLIO) is Metal's own: _MTLDevice makes the file handles and a queue whose worker threads read
// into the resources' memory. It starts as many as this answer allows: none for the 0 a device without it inherits, and
// then no I/O command buffer ever ends. 8 is the Mac's answer.
- (NSUInteger)maxIOCommandsInFlight { return 8; }
- (NSUInteger)maxComputeAttributes { return 16; }
- (NSUInteger)maxVertexInlineDataSize { return 4096; }
- (NSUInteger)maxFragmentInlineDataSize { return 4096; }
- (NSUInteger)maxComputeInlineDataSize { return 4096; }
- (NSUInteger)maxInterpolants { return 31; }
- (NSUInteger)maxInterpolatedComponents { return 124; }
- (NSUInteger)maxVertexAmplificationCount { return kDirectVertexAmplificationMax; }
- (NSUInteger)maxVertexAmplificationFactor { return 1; }
- (NSUInteger)maxComputeThreadgroupMemoryAlignmentBytes { return 16; }
- (NSUInteger)maxFunctionConstantIndices { return 65536; }
- (float)maxLineWidth { return native::rop::kMaxLineWidth; }     // GRAS_SU_CNTL.LINEHALFWIDTH
- (float)maxPointSize { return native::rop::kMaxPointSize; }    // GRAS_SU_POINT_MINMAX.MAX
- (NSUInteger)maxVisibilityQueryOffset { return 65536; }
- (NSUInteger)maxRasterizationRateLayerCount { return kDirectRateMapLayers; }
- (NSUInteger)maxTessellationFactor { return 64; }
// The largest sample count with programmable positions (the engine's max_custom_sample_positions,
// Turnip's 2x and 4x sampleLocationSampleCounts); an M5 Pro answers 8, its largest sample count.
- (NSUInteger)maxCustomSamplePositions { return native::render::max_custom_sample_positions; }
- (NSUInteger)maxTileBuffers { return 0; }
- (NSUInteger)maxTileTextures { return 0; }
- (NSUInteger)maxTileSamplers { return 0; }
- (NSUInteger)maxTileInlineDataSize { return 0; }
- (NSUInteger)minBufferNoCopyAlignmentBytes { return 4096; }
- (NSUInteger)linearTextureAlignmentBytes { return self.deviceLinearTextureAlignmentBytes; }
- (NSUInteger)linearTextureArrayAlignmentBytes { return self.deviceLinearTextureAlignmentBytes; }
- (NSUInteger)linearTextureArrayAlignmentSlice { return 4096; }
- (NSUInteger)minLinearTextureAlignmentForPixelFormat:(MTLPixelFormat)format
{
    return [self minimumLinearTextureAlignmentForPixelFormat:format];
}
- (NSUInteger)maxConcurrentExecutingCompilationTasks { return self.maximumConcurrentCompilationTaskCount; }
- (NSUInteger)sparseTileSizeInBytes { return directSparseSupported() ? kDirectSparseTileBytes : 0; }
- (NSUInteger)sparseTileSizeInBytesForSparsePageSize:(MTLSparsePageSize)sparsePageSize
{
    return directSparseSupported() ? directSparseTileBytes(sparsePageSize) : 0;
}
- (MTLSizeAndAlign)heapAccelerationStructureSizeAndAlignWithSize:(NSUInteger)size
{
    (void)size;
    return {0, 0};
}
- (MTLSizeAndAlign)heapAccelerationStructureSizeAndAlignWithDescriptor:(MTLAccelerationStructureDescriptor*)descriptor
{
    (void)descriptor;
    return {0, 0};
}
#include "DirectMetal4TensorDevice.inc"
- (void)getDefaultSamplePositions:(MTLSamplePosition*)positions count:(NSUInteger)count
{
    if (!positions)
        return;
    static constexpr MTLSamplePosition kSample1[1] = {{0.5f, 0.5f}};
    static constexpr MTLSamplePosition kSample2[2] = {{0.75f, 0.75f}, {0.25f, 0.25f}};
    static constexpr MTLSamplePosition kSample4[4] = {
        {0.375f, 0.125f}, {0.875f, 0.375f}, {0.125f, 0.625f}, {0.625f, 0.875f}};
    // The standard 8x pattern: the Mac's 8x coverage and the Gen8 2x / 4x defaults both match it.
    static constexpr MTLSamplePosition kSample8[8] = {
        {0.5625f, 0.3125f}, {0.4375f, 0.6875f}, {0.8125f, 0.5625f}, {0.3125f, 0.1875f},
        {0.1875f, 0.8125f}, {0.0625f, 0.4375f}, {0.6875f, 0.9375f}, {0.9375f, 0.0625f}};
    // The app's array can be Device memory; the samples are static constants.
    if (count == 1)
        piano::a830::copy_to_mapped(positions, kSample1, sizeof(kSample1));
    else if (count == 2)
        piano::a830::copy_to_mapped(positions, kSample2, sizeof(kSample2));
    else if (count == 4)
        piano::a830::copy_to_mapped(positions, kSample4, sizeof(kSample4));
    else if (count == 8)
        piano::a830::copy_to_mapped(positions, kSample8, sizeof(kSample8));
}
- (BOOL)supportsPrimitiveType:(MTLPrimitiveType)type { return NSUInteger(type) <= NSUInteger(MTLPrimitiveTypeTriangleStrip); }
- (BOOL)supportsVertexAmplificationCount:(NSUInteger)count
{
    return count >= 1 && count <= kDirectVertexAmplificationMax;
}
- (BOOL)supportsRasterizationRateMapWithLayerCount:(NSUInteger)layerCount
{
    return layerCount >= 1 && layerCount <= kDirectRateMapLayers;
}
// The weights of the vertices in the draw's order (direct-a830/gfx/DirectBarycentricNir.h).
- (BOOL)supportsShaderBarycentricCoordinates { return YES; }
- (BOOL)areBarycentricCoordsSupported { return YES; }
// GRAS_SC / RB_PROGRAMMABLE_MSAA_POS, written per pass by the engine (emit_sample_positions).
- (BOOL)areProgrammableSamplePositionsSupported { return YES; }
- (BOOL)supportsProgrammableSamplePositions { return YES; }
- (BOOL)supportsQueryTextureLOD { return NO; }
- (BOOL)supportsPrimitiveMotionBlur { return NO; }
- (BOOL)supportsPullModelInterpolation { return NO; }
- (BOOL)supportsFunctionPointersFromRender { return YES; }
- (BOOL)supportsRenderDynamicLibraries { return YES; }
- (BOOL)supportsPlacementSparse { return directSparseSupported(); }
- (BOOL)supportsASTCTextureCompression { return YES; }
- (BOOL)supportsASTCHDRTextureCompression { return YES; }
- (BOOL)isASTCPixelFormatsSupported { return YES; }
- (BOOL)isBCTextureCompressionSupported { return self.supportsBCTextureCompression; }
- (BOOL)supportsBaseVertexInstanceDrawing { return YES; }
- (BOOL)supportsDepthClipMode { return YES; }
- (BOOL)supportsDepthClipModeClampExtended { return NO; }
- (BOOL)supportsLayeredRendering { return YES; }
- (BOOL)supportsMSAADepthResolve { return YES; }
- (BOOL)supportsMSAAStencilResolve { return YES; }
- (BOOL)supportsMSAADepthResolveFilter { return YES; }     // directReplacedDepth
- (BOOL)supportsMSAAStencilResolveFilter { return NO; }
// DirectMesh.inc
- (BOOL)supportsMeshShaders { return YES; }
- (BOOL)supportsNonUniformThreadgroupSize { return YES; }
- (BOOL)supportsProgrammableBlending { return self.isFramebufferReadSupported; }
- (BOOL)supportsReadWriteTextureCubeArguments { return YES; }
- (BOOL)supportsTessellation { return YES; }
- (BOOL)supportsTextureCubeArray { return YES; }
- (BOOL)supportsTextureSwizzle { return YES; }
- (BOOL)supports32bpcMSAATextures { return self.supports32BitMSAA; }
- (BOOL)isMsaa32bSupported { return self.supports32BitMSAA; }
- (BOOL)supportsArgumentBuffers { return YES; }
- (BOOL)supportsArgumentBuffersTier2 { return self.argumentBuffersSupport == MTLArgumentBuffersTier2; }
- (BOOL)supportsBlackOrWhiteSamplerBorderColors { return YES; }
- (BOOL)supportsCustomBorderColor { return NO; }
- (BOOL)isCustomBorderColorSupported { return NO; }
- (BOOL)supportsForceSeamsOnCubemaps { return NO; }
- (BOOL)supportsMirrorClampToEdgeSamplerMode { return YES; }
- (BOOL)supportsSamplerAddressModeClampToHalfBorder { return NO; }
- (BOOL)isClampToHalfBorderSupported { return NO; }
- (BOOL)supportsTexture2DMultisampleArray { return YES; }
- (BOOL)supportsUnalignedVertexFetch { return YES; }
- (BOOL)isFloat32FilteringSupported { return self.supports32BitFloatFiltering; }
- (BOOL)isPlacementHeapSupported { return YES; }
- (BOOL)supportsPlacementHeaps { return YES; }
- (BOOL)supportsResourceHeaps { return YES; }
- (BOOL)supportsSharedStorageHeapResources { return YES; }
- (BOOL)supportsSharedStorageTextures { return YES; }
- (BOOL)supportsBufferWithIOSurface { return YES; }
- (BOOL)supportsLinearTextureFromSharedBuffer { return YES; }
- (BOOL)supportsRenderToLinearTextures { return YES; }
- (BOOL)supportsSRGBwrites { return YES; }
- (BOOL)supportsBGR10A2 { return YES; }
- (BOOL)supportsCountingOcclusionQuery { return YES; }
- (BOOL)supportsSeparateDepthStencil { return YES; }
- (BOOL)supportsCombinedMSAAStoreAndResolveAction { return YES; }
- (BOOL)supportsComputeMemoryBarrier { return YES; }
- (BOOL)supportsConcurrentComputeDispatch { return YES; }
- (BOOL)supportsInt64 { return YES; }
- (BOOL)supportsFragmentBufferWrites { return YES; }
- (BOOL)supportsReadWriteBufferArguments { return YES; }
- (BOOL)supportsReadWriteTextureArguments { return YES; }
- (BOOL)supportsSamplerCompareFunction { return YES; }
- (BOOL)supportsShaderMinLODClamp { return YES; }
- (BOOL)supportsTextureViewMinLOD { return YES; }
- (BOOL)supportsArrayOfSamplers { return YES; }
- (BOOL)supportsBinaryLibraries { return NO; }
- (BOOL)supportsCMPIndirectCommandBuffers { return YES; }
- (BOOL)supportsGFXIndirectCommandBuffers { return YES; }
- (BOOL)supportsIndirectDrawAndDispatch { return YES; }
- (BOOL)supportsQuadGroup { return NO; }
- (BOOL)supportsQuadReduction { return NO; }
- (BOOL)isQuadDataSharingSupported { return NO; }
- (BOOL)supportsSIMDGroupMatrix { return YES; }
- (BOOL)supportsImageBlocks { return NO; }
- (BOOL)supportsImageBlockSampleCoverageControl { return NO; }
- (BOOL)supportsVariableRateRasterization { return YES; }
- (BOOL)supportsVertexAmplification { return YES; }
- (BOOL)supportsViewportAndScissorArray { return NO; }
// Of the kernel: one before 12-28 has no pages to give one by one.
- (BOOL)supportsSparseTextures { return directSparseSupported(); }
- (BOOL)supportsSparseHeaps { return directSparseSupported(); }
- (BOOL)supportsSparseDepthAttachments { return directSparseSupported(); }
- (NSUInteger)sparseTexturesSupport { return directSparseSupported() ? 3 : 0; }
- (BOOL)supportsDepthBoundsTesting { return NO; }
- (BOOL)supportsPVRTC { return YES; }
- (BOOL)supports3DASTCTextures { return YES; }
- (BOOL)supports3DBCTextures { return YES; }
- (BOOL)supportsBfloat16Format { return NO; }
- (BOOL)supportsBfloat16Buffers { return NO; }
- (BOOL)requiresBFloat16Emulation { return YES; }
- (BOOL)supportsTensors { return NO; }
- (BOOL)supportsMultiPlaneTensors { return NO; }
- (BOOL)supportsMachineLearningCommandEncoders { return NO; }
- (BOOL)supportsMTL4CommandAllocator { return YES; }
- (BOOL)supportsMTL4CommandQueue { return YES; }
- (BOOL)supportsMTL4Compiler { return YES; }
- (BOOL)supportsMTL4ComputeCommandEncoder { return YES; }
- (BOOL)supportsMTL4RenderCommandEncoder { return YES; }
- (BOOL)supportsMTL4PlacementSparse { return directSparseSupported(); }
- (BOOL)supportsMTL4PSOSpecialization { return YES; }
- (BOOL)supportsMTL4LateBoundRenderTargets { return NO; }
- (BOOL)supportsMTLTextureViewPools { return NO; }
- (BOOL)supportsMTL4Counters { return YES; }
- (BOOL)supportsLateEvalEvent { return NO; }
- (BOOL)supportsSharedTextureHandles { return YES; }
- (BOOL)supportsResourceDetachBacking { return NO; }
- (BOOL)supportsBufferWithAddressRanges { return NO; }
- (BOOL)supportsHeapWithAddressRanges { return NO; }
- (BOOL)supportsMeshShadersInICB { return NO; }
- (BOOL)supportsMeshRenderDynamicLibraries { return YES; }
- (BOOL)supportsFunctionPointersFromMesh { return YES; }
- (BOOL)supportsDynamicAttributeStride { return YES; }    // setVertexBuffer:offset:attributeStride:atIndex:
- (BOOL)supportsPipelineLibraries { return NO; }
- (BOOL)supportsDeadlineProfile { return NO; }
- (BOOL)supportsPerformanceStateAssertion { return NO; }
- (BOOL)supportsVirtualSubstreams { return NO; }
- (BOOL)supportsDevicePartitioning { return NO; }
- (BOOL)supportsForkJoin { return NO; }
- (BOOL)supportsPostDepthCoverage { return NO; }
- (BOOL)supportsStencilFeedback { return NO; }
- (BOOL)supportsRenderPassWithoutRenderTarget { return NO; }
- (BOOL)supportsRenderTargetTextureRotation { return NO; }
- (BOOL)supportsDynamicControlPointCount { return NO; }
- (BOOL)supportsIndirectTessellation { return YES; }
- (BOOL)supportsFP32TessFactors { return NO; }
- (BOOL)supportsExtendedYUVFormats { return NO; }
- (BOOL)supportsLimitedYUVFormats { return NO; }
- (BOOL)supportsYCBCRFormats { return NO; }
- (BOOL)supportsYCBCRFormatsPQ { return NO; }
- (BOOL)supportsYCBCRFormatsXR { return NO; }
- (BOOL)supportsYCBCRPackedFormatsPQ { return NO; }
- (BOOL)supportsYCBCRPackedFormatsXR { return NO; }
- (BOOL)supportsAlphaYUVFormats { return NO; }
- (BOOL)supportsPublicXR10Formats { return YES; }
- (BOOL)isLargeMRTSupported { return YES; }
- (BOOL)supportsLargeFramebufferConfigs { return YES; }
- (BOOL)isRGB10A2GammaSupported { return NO; }
- (BOOL)supportsRGBA10A2Gamma { return NO; }
- (BOOL)isRTZRoundingSupported { return NO; }
- (BOOL)supportsRTZRounding { return NO; }
- (NSUInteger)defaultTextureWriteRoundingMode { return 0; }
- (BOOL)supportsOpenCLTextureWriteSwizzles { return NO; }
- (BOOL)supportsNonZeroTextureWriteLOD { return YES; }
- (BOOL)supportsNonPrivateDepthStencilTextures { return YES; }
- (BOOL)supportsNonPrivateMSAATextures { return YES; }
- (BOOL)supportsRGBTextureBuffers { return YES; }
- (BOOL)supportsPacked32TextureBufferWrites { return NO; }
- (BOOL)supportsBufferBoundsChecking { return YES; }
- (BOOL)supportsTextureOutOfBoundsReads { return YES; }
- (BOOL)supportsRenderMemoryBarrier { return NO; }
- (BOOL)supportsPartialRenderMemoryBarrier { return NO; }
- (BOOL)supportsRenderTextureWrites { return YES; }
- (BOOL)supportsFragmentOnlyEncoders { return NO; }
- (BOOL)supportsInvariantVertexPosition { return YES; }
- (BOOL)supportsMutableTier1ArgumentBuffers { return YES; }
- (BOOL)supportsIndirectTextures { return YES; }
- (BOOL)supportsIndirectWritableTextures { return YES; }
- (BOOL)supportsSamplerReductionMode { return YES; }
- (NSUInteger)samplerReductionModeSupport { return 1; }
- (BOOL)supportsLinearTexture2DArray { return NO; }
- (BOOL)supports2DLinearTexArraySPI { return NO; }
- (BOOL)supportsCompressedTextureViewSPI { return NO; }
- (BOOL)supportsRelaxedTextureViewRequirements { return NO; }
- (BOOL)supportsMipLevelsSmallerThanBlockSize { return YES; }
- (BOOL)supportsFastMathInfNaNPropagation { return YES; }
- (BOOL)supportsFloat16InfNanFiltering { return YES; }
- (BOOL)supportsAtomicUlongVoidMinMax { return YES; }
- (BOOL)supportsMemoryOrderAtomics { return YES; }
- (BOOL)supportsFillTexture { return NO; }
- (BOOL)supportsPerPlaneCompression { return NO; }
- (BOOL)supportsExplicitVisibilityGroups { return NO; }
- (BOOL)supportsHeapAccelerationStructureAllocation { return NO; }
- (BOOL)supportsIntersectionFunctionBuffers { return NO; }
- (BOOL)supportsSharedFunctionTables { return NO; }
- (BOOL)supportsStackOverflowErrorCode { return NO; }
- (BOOL)supportsDeviceCoherency { return YES; }
- (BOOL)supportsCommandQueueBarriers { return NO; }
- (BOOL)supportsGlobalVariableBindings { return NO; }
- (BOOL)supportsGlobalVariableBindingInDylibs { return NO; }
- (BOOL)supportsGlobalVariableRelocation { return NO; }
- (BOOL)supportsGlobalVariableRelocationCompute { return NO; }
- (BOOL)supportsGlobalVariableRelocationRender { return NO; }
- (BOOL)supportsStatefulDynamicLibraries { return NO; }
- (BOOL)supportsGPUStatistics { return NO; }
- (BOOL)supportsBufferPrefetchStatistics { return NO; }
- (BOOL)supportsStreamingCodecSignaling { return NO; }
- (BOOL)supportsTLS { return NO; }
- (BOOL)supportsAnisoSampleFix { return NO; }
- (BOOL)isAnisoSampleFixSupported { return NO; }
- (BOOL)supportsFixedLinePointFillDepthGradient { return NO; }
- (BOOL)isFixedLinePointFillDepthGradientSupported { return NO; }
- (BOOL)isMagicMipmapSupported { return NO; }
- (BOOL)supportsExtendedVertexFormats { return YES; }
- (BOOL)supportsExtendedSamplerLODBiasRange { return NO; }
- (BOOL)supportsColorSpaceConversionMatrixSelection { return NO; }
- (BOOL)supportsConditionalTileDispatch { return NO; }
- (BOOL)supportsNonSquareTileShaders { return NO; }
- (BOOL)supportsMXUNarrowTileSizes { return NO; }
- (BOOL)supportsInterchangeTiled { return NO; }
- (BOOL)supportsIndirectStageInRegion { return NO; }
- (BOOL)supportsSetThreadgroupPackingDisabled { return NO; }
- (BOOL)supportsShaderLODAverage { return NO; }
- (BOOL)supportsTextureAccessPatterns { return NO; }
- (BOOL)supportsSeparateVisibilityAndShadingRate { return NO; }
- (BOOL)supportsPrimitiveRestartOverride { return NO; }
- (BOOL)supportsAIRNTBinaryArchiveFunctionPointers { return NO; }
- (BOOL)supportsAIRNTBinaryArchiveSpecializedFunctions { return NO; }
- (BOOL)supportsAIRNTBinaryArchiveStitchedFunctions { return NO; }
// Overlapping primitives that read the attachment do so in order (GRAS_SC_CNTL.single_prim_mode, order_attachments).
- (BOOL)supportsRasterOrderGroupsColorAttachment { return self.isFramebufferReadSupported; }
- (BOOL)supportsRayTracingCurves { return NO; }
- (BOOL)supportsRayTracingICBs { return NO; }
- (BOOL)supportsRayTracingMultiLevelInstancing { return NO; }
- (BOOL)supportsRayTracingPerPrimitiveData { return NO; }
- (BOOL)supportsRayTracingMatrixLayout { return NO; }
- (BOOL)supportsRayTracingIndirectInstanceAccelerationStructureBuild { return NO; }
- (BOOL)supportsRayTracingAccelerationStructureCPUDeserialization { return NO; }
- (BOOL)supportsRayTracingBuffersFromTables { return NO; }
- (BOOL)supportsRayTracingDirectIntersectionResultAccess { return NO; }
- (BOOL)supportsRayTracingExtendedVertexFormats { return NO; }
- (BOOL)supportsRayTracingGPUTableUpdateBuffers { return NO; }
- (BOOL)supportsRayTracingPerComponentMotionInterpolation { return NO; }
- (BOOL)supportsRayTracingTraversalMetrics { return NO; }
- (BOOL)requiresMeshShaderEmulation { return NO; }
- (BOOL)requiresRaytracingEmulation { return NO; }
- (BOOL)areGPUAssertionsEnabled { return NO; }
- (void)setGPUAssertionsEnabled:(BOOL)enabled { (void)enabled; }
- (BOOL)areWritableHeapsEnabled { return NO; }
- (void)setWritableHeapsEnabled:(BOOL)enabled { (void)enabled; }
- (MTLCommandBufferErrorOption)commandBufferErrorOptions { return gDirectDeviceState->commandBufferErrorOptions.load(); }
- (void)setCommandBufferErrorOptions:(MTLCommandBufferErrorOption)options { gDirectDeviceState->commandBufferErrorOptions.store(options); }
- (BOOL)isSystemDefaultDevice { return YES; }
- (NSUInteger)featureProfile { return 10001; }    // of a Mac's GPU, as the reference A830 driver answers
- (BOOL)supportPriorityBand { return NO; }
// Each axis may hold the whole threadgroup: the engine bounds only the total (the pipeline's max_total_threads) and the
// A830's HLSQ_CS_NDRANGE_0 LOCALSIZEX/Y/Z fields are 10 bits each (Mesa a6xx.xml, maxComputeWorkGroupSize 1024 per axis).
- (MTLSize)maxThreadsPerThreadgroup
{
    const NSUInteger total = self.maxTotalComputeThreadsPerThreadgroup;
    return MTLSizeMake(total, total, total);
}
- (NSUInteger)maxThreadgroupMemoryLength { return gDirectDeviceState->backend->compute->max_threadgroup_memory_length(); }
- (NSUInteger)maxComputeThreadgroupMemory { return self.maxThreadgroupMemoryLength; }
// The shader processors: Mesa's freedreno_devices.py gives the Adreno 830 six CCUs, one SP each. On Apple's devices this is the
// accelerator's "gpu-core-count" (20 and 20 on an M5 Pro); PianoA830 publishes the same 6 (NativeAdrenoGpuCoreCount).
- (NSUInteger)gpuCoreCount { return 6; }
- (NSUInteger)maxBufferLength
{
    return render::unwrap(gDirectDeviceState->backend->render).max_buffer_length();
}
- (uint64_t)recommendedMaxWorkingSetSize
{
    // Metal resources use the lower aperture. Keep a share of unified RAM for other clients.
    static const uint64_t bytes = [self] {
        NativeAdrenoAbiDeviceInfo info{};
        native::IovaWindow upper{};
        uint64_t aperture = self.maxBufferLength;
        if (gDirectDeviceState->backend->transport->query(NativeAdrenoMethodGetDeviceInfo, info) == kIOReturnSuccess &&
            native_adreno_direct_partition(info.va_start, info.va_size, 4096, &upper.base, &upper.bytes))
            aperture = upper.base - info.va_start;
        return std::min<uint64_t>(aperture, NSProcessInfo.processInfo.physicalMemory / 3 * 2);
    }();
    return bytes;
}
// Core Image's CIMetalDeviceGetLimits reads both (Apple's GPU devices answer them; _MTLDevice does not):
// without them every CIContext creation threw and iconservicesagent aborted while rasterizing symbol glyphs.
// The GPU has no memory of its own; it shares the system's (the translator's answers, NativeBridgeMetalFrontend).
- (uint64_t)dedicatedMemorySize { return 0; }
- (uint64_t)sharedMemorySize { return NSProcessInfo.processInfo.physicalMemory; }
// Recommend the direct pitch, including the alignment for a 16x4 store.
// The rows of a linear texture of the descriptor: its texels rounded up to the format's linear alignment; 0 for a
// format Direct cannot create.
- (NSUInteger)requiredLinearTextureBytesPerRowForDescriptor:(MTLTextureDescriptor*)desc
{
    const auto format = directFormat(desc.pixelFormat);
    if (!format)
        return 0;
    const NSUInteger alignment = [self minimumLinearTextureAlignmentForPixelFormat:desc.pixelFormat];
    const NSUInteger bytes = desc.width * format->bytes;
    return (bytes + alignment - 1) / alignment * alignment;
}
- (NSUInteger)minimumLinearTextureAlignmentForPixelFormat:(MTLPixelFormat)format
{
    const auto known = directFormat(format);
    return known ? tex::linear_import_alignment(known->texture) : 64;
}
- (NSUInteger)minimumTextureBufferAlignmentForPixelFormat:(MTLPixelFormat)format
{
    return [self minimumLinearTextureAlignmentForPixelFormat:format];
}
- (id<MTLSharedEvent>)newSharedEvent
{
    auto* event = [NAMDirectSharedEvent new];
    event.device = self;
    return event;
}
- (id<MTLEvent>)newEvent { return [self newSharedEvent]; }
- (id<MTLFence>)newFence
{
    auto* fence = [NAMDirectFence new];
    fence.device = self;
    return fence;
}
- (id<MTLRasterizationRateMap>)newRasterizationRateMapWithDescriptor:(MTLRasterizationRateMapDescriptor*)descriptor
{
    try {
        return directRateMap(self, descriptor);
    } catch (const std::exception& error) {
        const auto detail = std::string("op=newRasterizationRateMap detail=") + error.what();
        piano::direct::record_failure(piano::direct::FailureReason::creation_buffer_refused, detail.c_str());
        return nil;
    }
}
- (id<MTLSharedEvent>)newSharedEventWithOptions:(NSUInteger)options
{
    (void)options;
    return [self newSharedEvent];
}
- (id<MTLSharedEvent>)newSharedEventWithMachPort:(mach_port_t)port
{
    NAMDirectSharedEvent* event;
    {
        std::lock_guard<std::mutex> lock(gSharedEventPortLock);
        event = [gSharedEventPorts objectForKey:@(port)];
    }
    if (event)
        return event;
    SEL selector = @selector(newSharedEventWithMachPort:);
    if (Method inherited = class_getInstanceMethod(directBaseClass(self), selector)) {
        typedef id<MTLSharedEvent> (*Importer)(id, SEL, mach_port_t) __attribute__((ns_returns_retained));
        return ((Importer)method_getImplementation(inherited))(self, selector, port);
    }
    return nil;
}
- (id<MTLCommandQueue>)newCommandQueue
{
    auto* queue = [NAMDirectQueue new];
    queue.device = self;
    [queue configureQueuePolicyWithMax:0 logState:nil];
    return queue;
}
- (id<MTLCommandQueue>)newCommandQueueWithMaxCommandBufferCount:(NSUInteger)count
{
    if (!count)
        return nil;
    auto* queue = [NAMDirectQueue new];
    queue.device = self;
    [queue configureQueuePolicyWithMax:count logState:nil];
    return queue;
}
- (id<MTLCommandQueue>)newCommandQueueWithDescriptor:(MTLCommandQueueDescriptor*)descriptor
                                 API_AVAILABLE(macos(15.0), ios(18.0))
{
    auto* queue = [NAMDirectQueue new];
    queue.device = self;
    [queue configureQueuePolicyWithMax:descriptor.maxCommandBufferCount logState:descriptor.logState];
    return queue;
}
// DirectMetal4.inc and DirectMetal4Compiler.inc implement the Metal 4 command and compiler APIs.
// Placement sparse, tensor shaders and texture view pools have independent queries.
- (id<MTL4CommandQueue>)newMTL4CommandQueue API_AVAILABLE(macos(26.0))
{
    return [[NAMDirect4Queue alloc] initWithDescriptor:nil device:self];
}
- (id<MTL4CommandQueue>)newMTL4CommandQueueWithDescriptor:(MTL4CommandQueueDescriptor*)descriptor
                                                   error:(NSError**)error API_AVAILABLE(macos(26.0))
{
    if (error)
        *error = nil;
    return [[NAMDirect4Queue alloc] initWithDescriptor:descriptor device:self];
}
- (id<MTL4CommandBuffer>)newCommandBuffer API_AVAILABLE(macos(26.0))
{
    auto* buffer = [NAMDirect4CommandBuffer new];
    buffer.device = self;
    return buffer;
}
- (id<MTL4CommandAllocator>)newCommandAllocator API_AVAILABLE(macos(26.0))
{
    return [self newCommandAllocatorWithDescriptor:[MTL4CommandAllocatorDescriptor new] error:nil];
}
- (id<MTL4CommandAllocator>)newCommandAllocatorWithDescriptor:(MTL4CommandAllocatorDescriptor*)descriptor
                                                       error:(NSError**)error API_AVAILABLE(macos(26.0))
{
    if (error)
        *error = nil;
    auto* allocator = [NAMDirect4Allocator new];
    allocator.device = self;
    allocator.label = descriptor.label;
    return allocator;
}
- (id<MTL4ArgumentTable>)newArgumentTableWithDescriptor:(MTL4ArgumentTableDescriptor*)descriptor
                                                 error:(NSError**)error API_AVAILABLE(macos(26.0))
{
    return makeMetal<id<MTL4ArgumentTable>>(error, MTLCommandBufferErrorDomain, [&] {
        if (!descriptor)
            throw std::invalid_argument("missing Direct argument table descriptor");
        if (descriptor.maxBufferBindCount > native::buffer_slots || descriptor.maxTextureBindCount > native::texture_slots ||
            descriptor.maxSamplerStateBindCount > native::sampler_slots)
            throw std::invalid_argument("a Direct argument table has at most 31 buffers, 128 textures and 16 samplers");
        return [[NAMDirect4ArgumentTable alloc] initWithDescriptor:descriptor device:self];
    });
}
- (id<MTL4Compiler>)newCompilerWithDescriptor:(MTL4CompilerDescriptor*)descriptor error:(NSError**)error API_AVAILABLE(macos(26.0))
{
    if (descriptor.pipelineDataSetSerializer)
        return direct4Refuse(error, @"Metal 4 pipeline data sets are not supported", MTLLibraryErrorDomain);
    if (error)
        *error = nil;
    auto* compiler = [NAMDirect4Compiler new];
    compiler.device = self;
    compiler.label = descriptor.label;
    return compiler;
}
- (id<MTL4Archive>)newArchiveWithURL:(NSURL*)url error:(NSError**)error API_AVAILABLE(macos(26.0))
{
    return direct4Refuse(error, @"Metal 4 archives are not supported", MTLBinaryArchiveDomain);
}
- (id<MTL4PipelineDataSetSerializer>)newPipelineDataSetSerializerWithDescriptor:(MTL4PipelineDataSetSerializerDescriptor*)descriptor
    API_AVAILABLE(macos(26.0))
{
    return direct4Refuse(nil, @"Metal 4 pipeline data sets are not supported", MTLLibraryErrorDomain);
}
- (id<MTLResidencySet>)newResidencySetWithDescriptor:(MTLResidencySetDescriptor*)descriptor error:(NSError**)error
{
    return makeMetal<id<MTLResidencySet>>(error, MTLCommandBufferErrorDomain, [&] {
        if (!descriptor)
            throw std::invalid_argument("missing Direct residency set descriptor");
        auto* set = [NAMDirectResidencySet new];
        set.device = self;
        set.label = descriptor.label;
        return set;
    });
}
- (id<MTLBinaryArchive>)newBinaryArchiveWithDescriptor:(MTLBinaryArchiveDescriptor*)descriptor error:(NSError**)error
{
    try {
        if (!descriptor)
            throw std::invalid_argument("missing Direct binary archive descriptor");
        auto* archive = [NAMDirectBinaryArchive new];
        archive.device = self;
        NSURL* url = descriptor.url;
        if (url && ![archive loadURL:url error:error])
            return nil;
        return archive;
    } catch (const std::exception& exception) {
        directArchiveFailure(error, @(exception.what()), MTLBinaryArchiveErrorInvalidFile);
        return nil;
    }
}
- (MTLSizeAndAlign)heapBufferSizeAndAlignWithLength:(NSUInteger)length options:(MTLResourceOptions)options
{
    (void)options;
    return length <= self.maxBufferLength ?
        MTLSizeAndAlign{heapAlign(std::max(NSUInteger(1), length), heapBufferAlignment), heapBufferAlignment} :
        MTLSizeAndAlign{};
}
- (MTLSizeAndAlign)heapTextureSizeAndAlignWithDescriptor:(MTLTextureDescriptor*)descriptor
{
    const auto format = directFormat(descriptor.pixelFormat);
    if (!format || !directDeviceRenderable(descriptor, format->texture))
        return {};
    const char* cause;
    const auto allocation = directHeapTextureLayout(descriptor, format->texture, cause);
    if (!allocation)
        return {};
    return allocation->sizeAndAlign;
}
- (id<MTLHeap>)newHeapWithDescriptor:(MTLHeapDescriptor*)descriptor
{
    char context[192];
    if (descriptor) {
        std::snprintf(context, sizeof(context), "op=newHeap type=%s(%lu) storage=%s size=%lu",
                      piano::direct::heap_type_name(static_cast<uint64_t>(descriptor.type)),
                      (unsigned long)descriptor.type,
                      piano::direct::storage_mode_name(static_cast<uint64_t>(descriptor.storageMode)),
                      (unsigned long)descriptor.size);
    } else {
        std::snprintf(context, sizeof(context), "op=newHeap desc=null");
    }
    NSError* error = nil;
    auto heap = makeMetal<id<MTLHeap>>(&error, MTLCommandBufferErrorDomain,
                                       piano::direct::FailureReason::creation_heap_refused, context, [&] {
        const bool sparse = descriptor.type == MTLHeapTypeSparse && descriptor.storageMode == MTLStorageModePrivate && directSparseSupported();
        if (!descriptor || (descriptor.type != MTLHeapTypeAutomatic && descriptor.type != MTLHeapTypePlacement && !sparse) ||
            (descriptor.storageMode != MTLStorageModeShared && descriptor.storageMode != MTLStorageModePrivate) ||
            !descriptor.size || descriptor.size > self.maxBufferLength)
            throw std::invalid_argument("invalid Direct Metal heap descriptor");
        auto* heap = [NAMDirectHeap new];
        heap.device = self;
        heap.descriptor = [descriptor copy];
        const NSUInteger tileBytes = !sparse ? 0 : directSparseTileBytes(descriptor.sparsePageSize) ?: kDirectSparseTileBytes;
        heap.descriptor.size = heapAlign(descriptor.size, tileBytes ?: heapTextureAlignment);
        heap->ranges = std::make_shared<DirectHeapRanges>();
        heap->backing = allocateMetal(heap.size);
        heap->sparse = std::make_shared<DirectSparseMemory>(DirectSparseMemory{heap->backing, {}, tileBytes});
        for (NSUInteger tile = tileBytes ? heap.size / tileBytes : 0; tile--;)
            heap->sparse->free.push_back(uint32_t(tile));
        heap->sparse->references.resize(heap->sparse->free.size());
        return heap;
    });
    reportAllocationFailure("heap", descriptor.size, descriptor.resourceOptions, error);
    if (heap) {
        if (auto* trace = directHeapRuntimeTrace())
            trace->check_heap();
        if (render::RuntimeTrace::any_heap_capturing()) {
            auto* directHeap = (NAMDirectHeap*)heap;
            const std::string caller = directHeapCallerFrames(2, 6);
            char line[512];
            std::snprintf(line, sizeof(line),
                          "heap-new t_ns=%llu heap_id=%llu heap=0x%lx iova=0x%llx size=%lu "
                          "type=%s storage=%s caller=%.240s",
                          (unsigned long long)directHeapMonotonicNs(),
                          (unsigned long long)[directHeap globalTraceObjectID],
                          (unsigned long)uintptr_t((__bridge const void*)directHeap),
                          (unsigned long long)render::unwrap(directHeap->backing.get()).gpu_address(),
                          (unsigned long)directHeap.size,
                          piano::direct::heap_type_name(static_cast<uint64_t>(directHeap.type)),
                          piano::direct::storage_mode_name(static_cast<uint64_t>(directHeap.storageMode)),
                          caller.c_str());
            render::RuntimeTrace::emit_heap(line);
        }
    }
    return heap;
}
- (id<MTLIndirectCommandBuffer>)newIndirectCommandBufferWithDescriptor:(MTLIndirectCommandBufferDescriptor*)descriptor
                                                     maxCommandCount:(NSUInteger)count options:(MTLResourceOptions)options
{
    return makeMetal<id<MTLIndirectCommandBuffer>>(nullptr, MTLCommandBufferErrorDomain, [&] {
        return [[NAMDirectIndirectCommandBuffer alloc] initWithDevice:self descriptor:descriptor count:count options:options];
    });
}
- (id<MTLIndirectCommandBuffer>)newIndirectCommandBufferWithDescriptor:(MTLIndirectCommandBufferDescriptor*)descriptor
                                                            maxCount:(NSUInteger)count options:(MTLResourceOptions)options
{
    return [self newIndirectCommandBufferWithDescriptor:descriptor maxCommandCount:count options:options];
}
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options
{
    const uint64_t storage = (options >> MTLResourceStorageModeShift) & 0xf;
    char context[160];
    std::snprintf(context, sizeof(context), "op=newBuffer storage=%s size=%lu",
                  piano::direct::storage_mode_name(storage), (unsigned long)length);
    NSError* error = nil;
    auto buffer = makeMetal<id<MTLBuffer>>(&error, MTLCommandBufferErrorDomain,
                                           piano::direct::FailureReason::creation_buffer_refused, context, [&] {
        if (((options >> MTLResourceStorageModeShift) & 0xf) == MTLStorageModeMemoryless)
            throw std::invalid_argument("Metal buffers cannot be memoryless");
        auto* buffer = [NAMDirectBuffer new];
        buffer.device = self;
        buffer.resourceOptions = options;
        buffer.length = length;
        buffer->backing = allocateMetal(std::max(NSUInteger(1), length));
        return buffer;
    });
    reportAllocationFailure("buffer", length, options, error);
    return buffer;
}
// Metal 4 gives it memory with the queue's updateBufferMappings:heap:operations:count:.
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options
             placementSparsePageSize:(MTLSparsePageSize)page
{
    char context[160];
    std::snprintf(context, sizeof(context), "op=newSparseBuffer storage=%s size=%lu",
                  piano::direct::storage_mode_name((options >> MTLResourceStorageModeShift) & 0xf), (unsigned long)length);
    return makeMetal<id<MTLBuffer>>(nullptr, MTLCommandBufferErrorDomain,
                                    piano::direct::FailureReason::creation_buffer_refused, context, [&] {
        const uint32_t tileBytes = directSparseTileBytes(page);
        if (!directSparseSupported())
            throw std::runtime_error("this kernel has no sparse resources");
        if (!tileBytes || !length || ((options >> MTLResourceStorageModeShift) & 0xf) != MTLStorageModePrivate)
            throw std::invalid_argument("a sparse buffer has a length, a sparse page size and private storage");
        const uint64_t bytes = heapAlign(length, tileBytes);
        auto sparse = std::make_shared<DirectSparse>(bytes, tileBytes);
        sparse->addresses = directSparseAddresses(bytes);
        auto* buffer = [NAMDirectBuffer new];
        buffer.device = self;
        buffer.resourceOptions = options;
        buffer.length = length;
        buffer->backing = sparse->addresses;
        buffer->_sparse = std::move(sparse);
        return buffer;
    });
}
- (id<MTLBuffer>)newBufferWithBytes:(const void*)bytes length:(NSUInteger)length options:(MTLResourceOptions)options
{
    if (!bytes && length) {
        const uint64_t storage = (options >> MTLResourceStorageModeShift) & 0xf;
        char detail[160];
        std::snprintf(detail, sizeof(detail), "op=newBufferWithBytes storage=%s size=%lu cause=null_bytes",
                      piano::direct::storage_mode_name(storage), (unsigned long)length);
        piano::direct::record_failure(piano::direct::FailureReason::creation_buffer_refused, detail);
        return nil;
    }
    auto* buffer = (NAMDirectBuffer*)[self newBufferWithLength:length options:options];
    // newBufferWithLength allocates driver memory (ordinary); the app's bytes can be Device memory.
    if (buffer && length)
        piano::a830::copy_from_mapped(piano_render_buffer_contents(buffer->backing.get()), bytes, length);
    return buffer;
}
static void directRunNoCopyDeallocator(void (^cleanup)(void*, NSUInteger), const void* ptr, NSUInteger length)
{
    if (directOnExecutionQueue())
        directEnqueueCleanup(^{ cleanup(const_cast<void*>(ptr), length); });
    else
        cleanup(const_cast<void*>(ptr), length);
}

- (id<MTLBuffer>)newBufferWithBytesNoCopy:(void*)address length:(NSUInteger)length options:(MTLResourceOptions)options
                           deallocator:(void (^)(void*, NSUInteger))deallocator
{
    // Metal's answer to an empty range, the deallocator not run: no failure to record (W-258).
    if (!length)
        return nil;
    const uint64_t storage = (options >> MTLResourceStorageModeShift) & 0xf;
    char context[160];
    std::snprintf(context, sizeof(context), "op=newBufferNoCopy storage=%s size=%lu",
                  piano::direct::storage_mode_name(storage), (unsigned long)length);
    NSError* error = nil;
    auto buffer = makeMetal<id<MTLBuffer>>(&error, MTLCommandBufferErrorDomain,
                                           piano::direct::FailureReason::creation_buffer_refused, context, [&] {
        const auto pointer = reinterpret_cast<uintptr_t>(address);
        if (!pointer || length > UINTPTR_MAX - pointer)
            throw std::invalid_argument("invalid Direct no-copy host range");
        auto* buffer = [NAMDirectBuffer new];
        buffer.device = self;
        buffer.resourceOptions = options;
        buffer.length = length;
        auto& cache = gDirectDeviceState->noCopyImports;
        auto cached = cache.get(address, length, [&](auto memory) {
            return importMetal(address, length, 0, std::move(memory));
        });
        if (cached && !deallocator) {
            buffer->backing = std::move(cached);
            return buffer;
        }
        auto transferred = std::make_shared<bool>(false);
        void (^cleanup)(void*, NSUInteger) = [deallocator copy];
        auto owner = std::shared_ptr<const void>(address, [cleanup, length, transferred, &cache,
                                                          imported = std::weak_ptr(cached)](const void* ptr) {
            if (*transferred && cleanup) {
                if (!imported.expired())
                    cache.invalidate(imported);
                directRunNoCopyDeallocator(cleanup, ptr, length);
            }
        });
        if (cached) {
            auto view = render::unwrap(cached.get()).with_import_lifetime(std::move(owner));
            buffer->backing = BufferHandle(render::wrap(std::move(view)), piano_render_buffer_destroy);
        } else {
            buffer->backing = importMetal(address, length, 0, std::move(owner));
        }
        *transferred = true;
        return buffer;
    });
    reportAllocationFailure("no-copy buffer", length, options, error);
    return buffer;
}
- (id<MTLBuffer>)newBufferWithIOSurface:(IOSurfaceRef)surface
{
    const char* cause;
    auto buffer = importSurface(self, surface, cause);
    if (!buffer)
        reportAllocationFailure("iosurface buffer", surface ? IOSurfaceGetAllocSize(surface) : 0, 0, directError(@(cause)));
    return buffer;
}
- (id<MTLBuffer>)newBufferWithDescriptor:(id)descriptor
{
    if (!descriptor)
        return nil;
    id<NAMDirectBufferDescriptor> desc = descriptor;
    const uint64_t pinned = [descriptor respondsToSelector:@selector(pinnedGPUAddress)] ? desc.pinnedGPUAddress : 0;
    const uint64_t parent = [descriptor respondsToSelector:@selector(parentGPUAddress)] ? desc.parentGPUAddress : 0;
    id ranges = [descriptor respondsToSelector:@selector(addressRanges)] ? desc.addressRanges : nil;
    const NSInteger sparse = [descriptor respondsToSelector:@selector(placementSparsePageSize)] ? desc.placementSparsePageSize : 0;
    const NSUInteger alignment = [descriptor respondsToSelector:@selector(alignment)] ? desc.alignment : 0;
    if (pinned || parent || ranges ||
        (alignment && (!std::has_single_bit(alignment) || alignment > 4096))) {
        directUnsupportedOnce(_cmd);
        return nil;
    }
    IOSurfaceRef surface = [descriptor respondsToSelector:@selector(iosurface)] ? desc.iosurface : nullptr;
    void* contents = [descriptor respondsToSelector:@selector(contents)] ? desc.contents : nullptr;
    const NSUInteger length = desc.length;
    const MTLResourceOptions options = desc.resourceOptions;
    if (sparse) {
        if (surface || contents) {
            directUnsupportedOnce(_cmd);
            return nil;
        }
        return [self newBufferWithLength:length options:options placementSparsePageSize:MTLSparsePageSize(sparse)];
    }
    if (surface) {
        if (contents || (length && length != IOSurfaceGetAllocSize(surface))) {
            directUnsupportedOnce(_cmd);
            return nil;
        }
        return [self newBufferWithIOSurface:surface];
    }
    if (contents) {
        const BOOL noCopy = [descriptor respondsToSelector:@selector(noCopy)] && desc.noCopy;
        if (noCopy) {
            void (^deallocator)(void*, NSUInteger) = nil;
            if ([descriptor respondsToSelector:@selector(deallocator)])
                deallocator = desc.deallocator;
            return [self newBufferWithBytesNoCopy:contents length:length options:options deallocator:deallocator];
        }
        return [self newBufferWithBytes:contents length:length options:options];
    }
    return [self newBufferWithLength:length options:options];
}
- (id<MTLTexture>)newTextureWithBytesNoCopy:(void*)address length:(NSUInteger)length
                                  descriptor:(MTLTextureDescriptor*)descriptor
                                 deallocator:(void (^)(void*, NSUInteger))deallocator
{
    char context[352], base[256];
    formatDirectTextureDetail(base, sizeof(base), "newTextureNoCopy", descriptor);
    std::snprintf(context, sizeof(context), "%s size=%lu", base, (unsigned long)length);
    if (!descriptor)
        return refuseDirectTexture(context, "missing Direct no-copy texture descriptor");
    const char* cause;
    const auto format = directDeviceTextureFormat(descriptor,
        "device.newTextureWithBytesNoCopy:length:descriptor:deallocator:", cause);
    if (!format)
        return refuseDirectTexture(context, cause);
    if (!address || !length || length > UINTPTR_MAX - uintptr_t(address))
        return refuseDirectTexture(context, "invalid Direct no-copy image range");
    // No explicit bytesPerRow in this selector. Use Direct's native pitch.
    MTLTextureDescriptor* desc = [descriptor copy];
    desc.storageMode = MTLStorageModeShared;
    const auto root = tryDirectTextureLayout(desc, format->texture, cause);
    if (!root)
        return refuseDirectTexture(context, cause);
    auto layout = tryDirectTextureLayout(desc, format->texture, cause, false, 0, root->mips().front().row_pitch);
    if (!layout)
        return refuseDirectTexture(context, cause);
    if (layout->logical_end() > length)
        return refuseDirectTexture(context, "Direct no-copy texture exceeds its byte range");

    auto* buffer = [NAMDirectBuffer new];
    buffer.device = self;
    buffer.resourceOptions = desc.resourceOptions;
    buffer.length = length;
    auto transferred = std::make_shared<bool>(false);
    void (^cleanup)(void*, NSUInteger) = [deallocator copy];
    auto owner = std::shared_ptr<const void>(address, [cleanup, length, transferred](const void* ptr) {
        if (*transferred && cleanup)
            directRunNoCopyDeallocator(cleanup, ptr, length);
    });
    buffer->backing = tryImportMetal(address, length, 0, std::move(owner), cause, true);
    if (!buffer->backing)
        return refuseDirectTexture(context, cause);
    auto* texture = metalTexture(self, desc, std::move(*layout), buffer, nullptr, 0, context);
    *transferred = texture != nil;
    return texture;
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor*)descriptor
{
    const auto refuse = [&](const char* cause) {
        char context[256];
        formatDirectTextureDetail(context, sizeof(context), "newTexture", descriptor);
        return refuseDirectTexture(context, cause);
    };
    if (!descriptor)
        return refuse("missing Direct texture descriptor");
    const char* cause;
    const auto format = directDeviceTextureFormat(descriptor, "device.newTextureWithDescriptor:", cause);
    if (!format)
        return refuse(cause);
    const auto stored = directAttachmentStorage(descriptor, format->texture).value_or(format->texture);
    if (@available(macOS 26.0, iOS 26.0, *)) {
        // Metal 4 gives it memory with the queue's updateTextureMappings:heap:operations:count:.
        if (const auto page = descriptor.placementSparsePageSize) {
            cause = "a texture of this pixel format or type cannot be sparse";
            auto* texture = stored != format->texture ? nil :
                directSparseTexture(self, descriptor, stored, directSparseTileBytes(page), cause);
            return texture ?: refuse(cause);
        }
    }
    if (tex::format_info(stored).numeric == tex::Numeric::Video) {
        char context[256];
        formatDirectTextureDetail(context, sizeof(context), "newTexture", descriptor);
        return directVideoTexture(self, descriptor, stored, nullptr, 0, context);
    }
    auto layout = tryDirectTextureLayout(descriptor, stored, cause, true);
    if (!layout)
        return refuse(cause);
    return metalTexture(self, descriptor, std::move(*layout), nil, nullptr, 0, nullptr);
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor*)desc iosurface:(IOSurfaceRef)surface plane:(NSUInteger)plane
{
    const auto planes = surface ? IOSurfaceGetPlaneCount(surface) : 0;
    const auto allocation = surface ? IOSurfaceGetAllocSize(surface) : 0;
    const auto code = surface ? IOSurfaceGetPixelFormat(surface) : 0;
    const bool validPlane = surface && plane < std::max(size_t(1), planes);
    const auto span = planeSpan(surface, plane, desc);
    char fourcc[5]{};
    for (unsigned i = 0; i < 4; ++i) {
        const auto c = (code >> (24 - i * 8)) & 0xff;
        fourcc[i] = c > ' ' && c <= '~' ? char(c) : '_';
    }
    char context[512], base[256];
    formatDirectTextureDetail(base, sizeof(base), "newTextureIOSurface", desc);
    const size_t logPitch = span.pitch ? size_t(span.pitch) : span.rawPitch;
    const size_t logWidth = span.width ? size_t(span.width) : span.rawWidth;
    const size_t logHeight = span.height ? size_t(span.height) : span.rawHeight;
    const uint64_t logOffset = span.length ? span.offset : span.rawOffset;
    std::snprintf(context, sizeof(context), "%s surface=%u fourcc=%s fourcc_hex=0x%08x bpr=%zu alloc=%zu "
                  "plane=%lu planes=%zu plane_width=%zu plane_height=%zu offset=%llu",
                  base, surface ? IOSurfaceGetID(surface) : 0, fourcc, code, logPitch, allocation,
                  (unsigned long)plane, planes, logWidth, logHeight,
                  (unsigned long long)logOffset);
    if (!desc)
        return refuseDirectTexture(context, "missing Direct IOSurface texture descriptor");
    const char* cause;
    const auto format = directDeviceTextureFormat(desc, "device.newTextureWithDescriptor:iosurface:plane:", cause);
    if (!format)
        return refuseDirectTexture(context, cause);
    if (!surface)
        return refuseDirectTexture(context, "missing Direct IOSurface");
    if (!validPlane)
        return refuseDirectTexture(context, "Direct IOSurface plane does not exist");
    if (desc.storageMode == MTLStorageModeMemoryless)
        return refuseDirectTexture(context, "Direct IOSurface texture cannot use memoryless storage");
    if (tex::format_info(format->texture).numeric == tex::Numeric::Video)
        return directVideoTexture(self, desc, format->texture, surface, plane, context);
    if (!span.length)
        return refuseDirectTexture(context, span.error ? span.error : "Direct IOSurface texture exceeds its plane");
    const auto& formatCaps = tex::requireCaps(format->texture);
    const uint64_t bw = std::max<uint64_t>(1, formatCaps.bw);
    const uint64_t maxWidthBlocks = span.pitch / std::max<uint64_t>(1, formatCaps.bytes);
    const uint64_t reqWidthBlocks = desc.width ? (uint64_t(desc.width) - 1) / bw + 1 : 0;
    if (reqWidthBlocks > maxWidthBlocks || desc.height > span.height)
        return refuseDirectTexture(context, "Direct IOSurface texture exceeds its plane");
    auto layout = tryDirectTextureLayout(desc, format->texture, cause, false, span.offset, span.pitch, code, plane);
    if (!layout)
        return refuseDirectTexture(context, cause);
    if (layout->logical_end() > span.length)
        return refuseDirectTexture(context, "Direct texture storage exceeds its IOSurface plane");
    // The swizzle is part of the image that Metal records in a shared texture's surface and gives its peers.
    if (const auto swizzle = directSwizzle(desc.swizzle); !swizzle)
        return refuseDirectTexture(context, "unknown Metal texture swizzle");
    else if (*swizzle != tex::identity_swizzle)
        layout = layout->subview(format->texture, {.swizzle = *swizzle});
    auto* buffer = importSurface(self, surface, cause);
    if (!buffer)
        return refuseDirectTexture(context, cause);
    buffer.length = span.length;
    return metalTexture(self, desc, std::move(*layout), buffer, surface, plane, context);
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor*)desc iosurface:(IOSurfaceRef)surface
                                     plane:(NSUInteger)plane slice:(NSUInteger)slice
{
    if (slice == 0)
        return [self newTextureWithDescriptor:desc iosurface:surface plane:plane];
    char base[256], context[512];
    formatDirectTextureDetail(base, sizeof(base), "newTextureIOSurface", desc);
    std::snprintf(context, sizeof(context), "%s surface=%u plane=%lu slice=%lu",
                  base, surface ? IOSurfaceGetID(surface) : 0,
                  (unsigned long)plane, (unsigned long)slice);
    return refuseDirectTexture(context, "Direct IOSurface texture slice must be 0");
}
- (id<MTLSamplerState>)newSamplerStateWithDescriptor:(MTLSamplerDescriptor*)descriptor
{
    if (!descriptor)
        return nil;
    auto* sampler = [NAMDirectSampler new];
    sampler.device = self;
    sampler.label = descriptor.label;
    sampler.descriptor = [descriptor copy];
    return sampler;
}
- (id<MTLDepthStencilState>)newDepthStencilStateWithDescriptor:(MTLDepthStencilDescriptor*)descriptor
{
    if (!descriptor)
        return nil;
    auto* state = [NAMDirectDepthStencil new];
    state.device = self;
    state.label = descriptor.label;
    state->nativeState = directDepthStencilState(descriptor);
    return state;
}
- (id<MTLLibrary>)newLibraryWithData:(dispatch_data_t)data error:(NSError**)error
{
    const void* bytes = nullptr;
    size_t length = 0;
    dispatch_data_t mapped = data ? dispatch_data_create_map(data, &bytes, &length) : nil;
    NSData* copy = mapped && length ? piano::a830::copy_mapped_data(bytes, length) : nil;
    return metalLibrary(self, copy, @"data", nil, error);
}
- (id<MTLLibrary>)newLibraryWithURL:(NSURL*)url error:(NSError**)error
{
    NSData* bytes = directLibraryURLBytes(url, error);
    return bytes ? metalLibrary(self, bytes, url.lastPathComponent, nil, error) : nil;
}
- (id<MTLLibrary>)newLibraryWithFile:(NSString*)path error:(NSError**)error
{
    return [self newLibraryWithURL:[NSURL fileURLWithPath:path] error:error];
}
- (id<MTLLibrary>)newDefaultLibraryWithBundle:(NSBundle*)bundle error:(NSError**)error
{
    NSURL* url = [bundle URLForResource:@"default" withExtension:@"metallib"];
    if (!url) {
        if (error) *error = directError(@"Default Metal library is missing", MTLLibraryErrorDomain);
        return nil;
    }
    return [self newLibraryWithURL:url error:error];
}
- (id<MTLLibrary>)newDefaultLibrary { return [self newDefaultLibraryWithBundle:NSBundle.mainBundle error:nil]; }
- (id<MTLLibrary>)newLibraryWithDAG:(NSString*)dag functions:(NSArray<id<MTLFunction>>*)functions error:(NSError**)error
{
    return newDirectDAGLibrary(self, gDirectDeviceState->dagCache, dag, functions, error);
}
- (void)newLibraryWithDAG:(NSString*)dag functions:(NSArray<id<MTLFunction>>*)functions
        completionHandler:(MTLNewLibraryCompletionHandler)handler
{
    NSString* text = [dag copy];
    NSArray<id<MTLFunction>>* inputs = [functions copy];
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError* error = nil;
        id<MTLLibrary> library = [self newLibraryWithDAG:text functions:inputs error:&error];
        if (handler)
            handler(library, error);
    });
}
// MTLDevice SPI newLibraryWithDescriptor:error: (macOS 27) takes any library descriptor; Core Image 27 builds its
// stitched kernels through it with an MTLStitchedLibraryDescriptor (ci_clamp_to_alpha, ...). Without it the call fell
// to _MTLDevice's own implementation, which cannot compile for this device ("Metal library creation failed"), Core
// Image's intermediate never rendered and CIGaussianBlur handed MPSImageGaussianBlur a nil source (iconservicesagent
// abort, pad2 S45 wedge, 12-16). A stitched descriptor takes our stitch path; any other kind is refused with an error.
- (id<MTLLibrary>)newLibraryWithDescriptor:(id)descriptor error:(NSError**)error
{
    if ([descriptor isKindOfClass:MTLStitchedLibraryDescriptor.class])
        return [self newLibraryWithStitchedDescriptor:descriptor error:error];
    char context[160];
    std::snprintf(context, sizeof(context), "op=newLibraryWithDescriptor class=unsupported_descriptor kind=%.80s",
                  descriptor ? object_getClassName(descriptor) : "nil");
    piano::direct::record_failure(piano::direct::FailureReason::dispatch_variant_failed, context);
    if (error) *error = directError(@"Unsupported Metal library descriptor", MTLLibraryErrorDomain);
    return nil;
}
- (void)newLibraryWithDescriptor:(id)descriptor completionHandler:(void (^)(id<MTLLibrary>, NSError*))handler
{
    id snapshot = [descriptor copy];
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError* error = nil;
        id<MTLLibrary> library = [self newLibraryWithDescriptor:snapshot error:&error];
        if (handler)
            handler(library, error);
    });
}
- (NSString*)newDagStringWithGraphs:(NSArray<MTLFunctionStitchingGraph*>*)graphs
{
    // 27.3 _MTLDevice owns the graph walker and DAG grammar. Use that exact
    // implementation rather than maintaining a second, lossy serializer.
    Class base = directBaseClass(self);
    SEL selector = @selector(newDagStringWithGraphs:);
    auto implementation = class_getMethodImplementation(base, selector);
    if (!implementation)
        return nil; // NSObject is used only by host cases that do not stitch descriptors.
    return ((NSString* (*)(id, SEL, NSArray<MTLFunctionStitchingGraph*>*))implementation)(self, selector, graphs);
}
- (void)allowLibrariesFromOtherPlatforms
{
    // Mac Catalyst's MTLAddDevice() invokes -[_MTLDevice allowLibrariesFromOtherPlatforms]
    // to clear the library-builder platform check. Defining it on the donor class avoids
    // wrapping it in the missing-selector trampoline while still running _MTLDevice's exact IMP.
    Class base = directBaseClass(self);
    SEL selector = @selector(allowLibrariesFromOtherPlatforms);
    if (Method inherited = class_getInstanceMethod(base, selector))
        ((void (*)(id, SEL))method_getImplementation(inherited))(self, selector);
}
- (id<MTLLibrary>)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor*)descriptor error:(NSError**)error
{
    NSString* dag = [self newDagStringWithGraphs:descriptor.functionGraphs];
    return [self newLibraryWithDAG:dag functions:descriptor.functions error:error];
}
- (void)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor*)descriptor
                       completionHandler:(MTLNewLibraryCompletionHandler)handler
{
    if (!handler)
        return;
    MTLStitchedLibraryDescriptor* snapshot = [descriptor copy];
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError* error = nil;
        id<MTLLibrary> library = [self newLibraryWithStitchedDescriptor:snapshot error:&error];
        handler(library, error);
    });
}
- (id<MTLLibrary>)newLibraryWithSource:(NSString*)source options:(MTLCompileOptions*)options error:(NSError**)error
{
    if (!source) {
        piano::direct::record_failure(piano::direct::FailureReason::dispatch_variant_failed,
                                      "op=newLibraryWithSource class=compiler_error feature=empty_source");
        if (error) *error = directError(@"Metal source is required", MTLLibraryErrorDomain);
        return nil;
    }
    NSData* bytes = directCompileLibrary(self, source, options, error);
    if (!bytes)
        return nil;
    return metalLibrary(self, bytes, @"source", (NSArray<NAMDirectDynamicLibrary*>*)options.libraries, error);
}
- (BOOL)supportsDynamicLibraries { return YES; }
- (id<MTLDynamicLibrary>)newDynamicLibrary:(id<MTLLibrary>)library error:(NSError**)error
{
    if (![library isKindOfClass:NAMDirectLibrary.class] || library.device != self) {
        if (error) *error = directError(@"Expected a Direct Metal library", MTLLibraryErrorDomain);
        return nil;
    }
    auto* source = (NAMDirectLibrary*)library;
    auto* dynamic = directDynamicLibrary(self, source.bytes, source.parsedAIR, error);
    dynamic.dependencies = source.dependencies;
    return dynamic;
}
- (id<MTLDynamicLibrary>)newDynamicLibraryWithURL:(NSURL*)url error:(NSError**)error
{
    if (!url.isFileURL) {
        if (error) *error = directError(@"A dynamic Metal library requires a file URL", MTLLibraryErrorDomain);
        return nil;
    }
    NSData* bytes = [NSData dataWithContentsOfURL:url options:0 error:error];
    return bytes ? directDynamicLibrary(self, bytes, parseDirectAirLibrary(bytes), error) : nil;
}
- (void)newLibraryWithSource:(NSString*)source options:(MTLCompileOptions*)options completionHandler:(MTLNewLibraryCompletionHandler)handler
{
    if (!handler)
        return;
    NSString* sourceCopy = [source copy];
    MTLCompileOptions* optionsCopy = [options copy];
    dispatch_async(gDirectDeviceState->callbacks, ^{
        NSError* error = nil;
        id<MTLLibrary> library = [self newLibraryWithSource:sourceCopy options:optionsCopy error:&error];
        handler(library, error);
    });
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)function error:(NSError**)error
{
    return [self newComputePipelineStateWithFunction:function options:MTLPipelineOptionNone reflection:nil error:error];
}
- (void)newComputePipelineStateWithFunction:(id<MTLFunction>)function
                          completionHandler:(MTLNewComputePipelineStateCompletionHandler)handler
{
    if (!handler)
        return;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError* error = nil;
        auto pipeline = [self newComputePipelineStateWithFunction:function error:&error];
        handler(pipeline, error);
    });
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)function
         options:(MTLPipelineOption)options reflection:(MTLAutoreleasedComputePipelineReflection*)reflection error:(NSError**)error
{
    auto* descriptor = [MTLComputePipelineDescriptor new];
    descriptor.computeFunction = function;
    return [self newComputePipelineStateWithDescriptor:descriptor options:options reflection:reflection error:error];
}
- (void)newComputePipelineStateWithFunction:(id<MTLFunction>)function options:(MTLPipelineOption)options
                          completionHandler:(MTLNewComputePipelineStateWithReflectionCompletionHandler)handler
{
    if (!handler)
        return;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError* error = nil;
        MTLComputePipelineReflection* reflection = nil;
        auto pipeline = [self newComputePipelineStateWithFunction:function options:options reflection:&reflection error:&error];
        handler(pipeline, reflection, error);
    });
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor*)descriptor error:(NSError**)error
{
    return [self newComputePipelineStateWithDescriptor:descriptor options:MTLPipelineOptionNone reflection:nil error:error];
}
- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor*)descriptor
                            completionHandler:(MTLNewComputePipelineStateCompletionHandler)handler
{
    if (!handler)
        return;
    MTLComputePipelineDescriptor* snapshot = [descriptor copy];
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError* error = nil;
        auto pipeline = [self newComputePipelineStateWithDescriptor:snapshot error:&error];
        handler(pipeline, error);
    });
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor*)descriptor
         options:(MTLPipelineOption)options reflection:(MTLAutoreleasedComputePipelineReflection*)reflection error:(NSError**)error
{
    DirectPipelineCreateScope created(1);
    if (reflection) *reflection = nil;
    char entryToken[65], context[128];
    directSanitizeToken(entryToken, sizeof(entryToken), directFunctionDiagnosticName(descriptor.computeFunction), "unknown");
    std::snprintf(context, sizeof(context), "op=newComputePipeline entry=%s", entryToken);
    auto result = makeMetal<id<MTLComputePipelineState>>(error, MTLLibraryErrorDomain,
                                                         piano::direct::FailureReason::dispatch_variant_failed, context, [&] {
        auto* pipeline = makeDirectComputePipeline(self, descriptor,
            directPipelineArchive(self, options, descriptor.binaryArchives));
        // The one reflection of this pipeline. The encoder decides shadow writeback and range access by it.
        auto* bindings = directComputePipelineReflection(descriptor);
        directReadOnlySlots(bindings.entries, pipeline->readOnlyBuffers, pipeline->readOnlyTextures);
        pipeline.argumentHandles = directArgumentHandles(bindings.entries);
        // As for render pipelines, missing optional metadata leaves reflection
        // nil. The compiled kernel still runs, with unknown slots tracked as
        // possible writes. Compilation and archive failures propagate above.
        if (wantsPipelineReflection(options, reflection != nullptr))
            *reflection = bindings;
        // The native compiler specializes the local size on the dispatch.
        return pipeline;
    });
    created.failed(!result);
    if (!result && gDirectDeviceState->statsEnabled)
        ++gDirectDeviceState->pipelineErrors;
    return result;
}
- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor*)descriptor options:(MTLPipelineOption)options
         completionHandler:(MTLNewComputePipelineStateWithReflectionCompletionHandler)handler
{
    if (!handler)
        return;
    MTLComputePipelineDescriptor* snapshot = [descriptor copy];
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError* error = nil;
        MTLComputePipelineReflection* reflection = nil;
        auto pipeline = [self newComputePipelineStateWithDescriptor:snapshot options:options reflection:&reflection error:&error];
        handler(pipeline, reflection, error);
    });
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor*)descriptor error:(NSError**)error
{
    return [self newRenderPipelineStateWithDescriptor:descriptor options:MTLPipelineOptionNone reflection:nil error:error];
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor*)descriptor
         options:(MTLPipelineOption)options reflection:(MTLAutoreleasedRenderPipelineReflection*)reflection error:(NSError**)error
{
    DirectPipelineCreateScope created(0);
    if (reflection) *reflection = nil;
    char vsToken[65], fsToken[65], labelToken[49], context[240];
    directSanitizeToken(vsToken, sizeof(vsToken), directFunctionDiagnosticName(descriptor.vertexFunction), "none");
    directSanitizeToken(fsToken, sizeof(fsToken), directFunctionDiagnosticName(descriptor.fragmentFunction), "none");
    directSanitizeToken(labelToken, sizeof(labelToken), descriptor.label, "none");
    std::snprintf(context, sizeof(context), "op=newRenderPipeline vs=%s fs=%s label=%s",
                  vsToken, fsToken, labelToken);
    auto result = makeMetal<id<MTLRenderPipelineState>>(error, MTLLibraryErrorDomain,
                                                        piano::direct::FailureReason::dispatch_variant_failed,
                                                        context, [&] {
        auto* pipeline = (NAMDirectRenderPipeline*)makeRenderPipeline(self, descriptor,
            directPipelineArchive(self, options, descriptor.binaryArchives));
        const bool wanted = wantsPipelineReflection(options, reflection != nullptr);
        const bool vertexLookups = render::looks_up_textures(pipeline->pipeline.get(), PIANO_RENDER_VERTEX);
        const bool fragmentLookups = render::looks_up_textures(pipeline->pipeline.get(), PIANO_RENDER_FRAGMENT);
        std::string note;
        NAMDirectRenderReflection* bindings = wanted || vertexLookups || fragmentLookups
            ? directRenderPipelineReflection(descriptor, note) : nil;
        if (vertexLookups)
            pipeline->argumentHandles[PIANO_RENDER_VERTEX] = directArgumentHandles(bindings.vertexEntries);
        if (fragmentLookups)
            pipeline->argumentHandles[PIANO_RENDER_FRAGMENT] = directArgumentHandles(bindings.fragmentEntries);
        if (wanted) {
            *reflection = bindings;
            // The pipeline already passed creation. Optional metadata must
            // never make the draw fail to obtain its pipeline state.
            if (!*reflection && note.empty())
                note = "no reflection data";
            if (!note.empty()) {
                char detail[512];
                std::snprintf(detail, sizeof(detail), "op=newRenderPipeline vs=%s fs=%s label=%s result=%s cause=%.270s",
                              vsToken, fsToken, labelToken, *reflection ? "bindings" : "unavailable", note.c_str());
                [[clang::no_destroy]] static std::set<std::string> seen;
                [[clang::no_destroy]] static std::mutex mutex;
                const bool logFallback = [&] {
                    std::lock_guard lock(mutex);
                    return seen.size() < 32 && seen.insert(detail).second;
                }();
                if (logFallback) {
                    static os_log_t log = os_log_create("com.unixnu.piano.direct", "reflection");
                    os_log_with_type(log, OS_LOG_TYPE_DEFAULT, "native-metal direct: reflection fallback %{public}s",
                                     detail);
                    fprintf(stderr, "native-metal direct: reflection fallback %s\n", detail);
                }
            }
        }
        return pipeline;
    });
    created.failed(!result);
    if (!result && gDirectDeviceState->statsEnabled)
        ++gDirectDeviceState->pipelineErrors;
    return result;
}
- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor*)descriptor completionHandler:(MTLNewRenderPipelineStateCompletionHandler)handler
{
    if (!handler)
        return;
    MTLRenderPipelineDescriptor* snapshot = [descriptor copy];
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError* error = nil;
        auto pipeline = [self newRenderPipelineStateWithDescriptor:snapshot error:&error];
        handler(pipeline, error);
    });
}
- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor*)descriptor options:(MTLPipelineOption)options
                           completionHandler:(MTLNewRenderPipelineStateWithReflectionCompletionHandler)handler
{
    if (!handler)
        return;
    MTLRenderPipelineDescriptor* snapshot = [descriptor copy];
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError* error = nil;
        MTLRenderPipelineReflection* reflection = nil;
        auto pipeline = [self newRenderPipelineStateWithDescriptor:snapshot options:options reflection:&reflection error:&error];
        handler(pipeline, reflection, error);
    });
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithTileDescriptor:(MTLTileRenderPipelineDescriptor*)descriptor
                                                                 error:(NSError**)error
{
    return [self newRenderPipelineStateWithTileDescriptor:descriptor options:MTLPipelineOptionNone reflection:nil error:error];
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithTileDescriptor:(MTLTileRenderPipelineDescriptor*)descriptor
                                                               options:(MTLPipelineOption)options
                                                            reflection:(MTLAutoreleasedRenderPipelineReflection*)reflection
                                                                 error:(NSError**)error
{
    DirectPipelineCreateScope created(1);
    if (reflection)
        *reflection = nil;
    char entryToken[65], context[128];
    directSanitizeToken(entryToken, sizeof(entryToken), directFunctionDiagnosticName(descriptor.tileFunction), "unknown");
    std::snprintf(context, sizeof(context), "op=newTilePipeline entry=%s", entryToken);
    auto result = makeMetal<id<MTLRenderPipelineState>>(error, MTLLibraryErrorDomain,
                                                        piano::direct::FailureReason::dispatch_variant_failed, context, [&] {
        return makeDirectTilePipeline(self, descriptor, directPipelineArchive(self, options, descriptor.binaryArchives));
    });
    created.failed(!result);
    if (!result && gDirectDeviceState->statsEnabled)
        ++gDirectDeviceState->pipelineErrors;
    return result;
}
- (void)newRenderPipelineStateWithTileDescriptor:(MTLTileRenderPipelineDescriptor*)descriptor
                               completionHandler:(MTLNewRenderPipelineStateCompletionHandler)handler
{
    [self newRenderPipelineStateWithTileDescriptor:descriptor options:MTLPipelineOptionNone
        completionHandler:handler ? ^(id<MTLRenderPipelineState> state, MTLRenderPipelineReflection*, NSError* error) {
            handler(state, error);
        } : MTLNewRenderPipelineStateWithReflectionCompletionHandler(nil)];
}
- (void)newRenderPipelineStateWithTileDescriptor:(MTLTileRenderPipelineDescriptor*)descriptor
                                         options:(MTLPipelineOption)options
                               completionHandler:(MTLNewRenderPipelineStateWithReflectionCompletionHandler)handler
{
    if (!handler)
        return;
    MTLTileRenderPipelineDescriptor* snapshot = [descriptor copy];
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError* error = nil;
        auto pipeline = [self newRenderPipelineStateWithTileDescriptor:snapshot options:options reflection:nil error:&error];
        handler(pipeline, nil, error);
    });
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithMeshDescriptor:(MTLMeshRenderPipelineDescriptor*)descriptor
                                                                 error:(NSError**)error
{
    return [self newRenderPipelineStateWithMeshDescriptor:descriptor options:MTLPipelineOptionNone reflection:nil error:error];
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithMeshDescriptor:(MTLMeshRenderPipelineDescriptor*)descriptor
                                                               options:(MTLPipelineOption)options
                                                            reflection:(MTLAutoreleasedRenderPipelineReflection*)reflection
                                                                 error:(NSError**)error
{
    DirectPipelineCreateScope created(0);
    if (reflection)
        *reflection = nil;
    char osToken[65], msToken[65], fsToken[65], context[256];
    directSanitizeToken(osToken, sizeof(osToken), directFunctionDiagnosticName(descriptor.objectFunction), "none");
    directSanitizeToken(msToken, sizeof(msToken), directFunctionDiagnosticName(descriptor.meshFunction), "none");
    directSanitizeToken(fsToken, sizeof(fsToken), directFunctionDiagnosticName(descriptor.fragmentFunction), "none");
    std::snprintf(context, sizeof(context), "op=newMeshPipeline os=%s ms=%s fs=%s", osToken, msToken, fsToken);
    __strong NAMDirectRenderReflection* bindings = nil;
    const bool wanted = wantsPipelineReflection(options, reflection != nullptr);
    auto result = makeMetal<id<MTLRenderPipelineState>>(error, MTLLibraryErrorDomain,
                                                        piano::direct::FailureReason::dispatch_variant_failed, context, [&] {
        return makeDirectMeshPipeline(self, descriptor, directPipelineArchive(self, options, descriptor.binaryArchives),
                                      wanted ? &bindings : nullptr);
    });
    if (result && wanted)
        *reflection = bindings;
    created.failed(!result);
    if (!result && gDirectDeviceState->statsEnabled)
        ++gDirectDeviceState->pipelineErrors;
    return result;
}
- (void)newRenderPipelineStateWithMeshDescriptor:(MTLMeshRenderPipelineDescriptor*)descriptor
                               completionHandler:(MTLNewRenderPipelineStateCompletionHandler)handler
{
    [self newRenderPipelineStateWithMeshDescriptor:descriptor options:MTLPipelineOptionNone
        completionHandler:handler ? ^(id<MTLRenderPipelineState> state, MTLRenderPipelineReflection*, NSError* error) {
            handler(state, error);
        } : MTLNewRenderPipelineStateWithReflectionCompletionHandler(nil)];
}
- (void)newRenderPipelineStateWithMeshDescriptor:(MTLMeshRenderPipelineDescriptor*)descriptor
                                         options:(MTLPipelineOption)options
                               completionHandler:(MTLNewRenderPipelineStateWithReflectionCompletionHandler)handler
{
    if (!handler)
        return;
    MTLMeshRenderPipelineDescriptor* snapshot = [descriptor copy];
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError* error = nil;
        MTLRenderPipelineReflection* reflection = nil;
        auto pipeline = [self newRenderPipelineStateWithMeshDescriptor:snapshot options:options reflection:&reflection error:&error];
        handler(pipeline, reflection, error);
    });
}
// The surface behind newSharedTextureWithDescriptor:. Metal's base device adds what the texture is to this
// dictionary, makes the surface and imports it as plane 0. The rows have the pitch the GPU renders to
// directly: a narrower one would send every writer through a repacked copy.
- (NSMutableDictionary*)copyIOSurfaceSharedTextureProperties:(MTLTextureDescriptor*)descriptor
{
    const auto format = descriptor ? directFormat(descriptor.pixelFormat) : std::nullopt;
    const auto* caps = format ? &tex::requireCaps(format->texture) : nullptr;
    const NSUInteger width = descriptor.width, height = descriptor.height;
    if (!caps || descriptor.textureType != MTLTextureType2D || descriptor.mipmapLevelCount != 1 ||
        descriptor.storageMode == MTLStorageModeMemoryless || caps->aspects != uint8_t(tex::AspectMask::color) ||
        tex::format_info(format->texture).numeric == tex::Numeric::Video || caps->bw != 1 || caps->bh != 1 ||
        !width || !height || width > self.maxTextureWidth2D || height > self.maxTextureHeight2D) {
        directUnsupportedOnce(_cmd);
        return nil;
    }
    const NSUInteger pitch = [self requiredLinearTextureBytesPerRowForDescriptor:descriptor];
    return [@{
        (__bridge NSString*)kIOSurfaceWidth: @(width),
        (__bridge NSString*)kIOSurfaceHeight: @(height),
        (__bridge NSString*)kIOSurfaceBytesPerElement: @(caps->bytes),
        (__bridge NSString*)kIOSurfaceBytesPerRow: @(pitch),
        (__bridge NSString*)kIOSurfaceAllocSize: @(pitch * height),
    } mutableCopy];
}
// The renderer asks this for a window's colour depth when a first bind was refused
// (GLRDrawable::updateDrawableDepth); the window's mode and size come from the kernel's surface client.
- (int)getSurfaceMode:(uint64_t*)mode width:(uint32_t*)width height:(uint32_t*)height forId:(uint32_t)surfaceId
{
    DirectGLSurfaceInfo window;
    const IOReturn status = directGLQuery(directGLBrokerConnection(), surfaceId, window);
    if (status != kIOReturnSuccess)
        return status;
    if (!window.found)
        return kIOReturnNotFound;
    if (mode)
        *mode = window.mode;
    if (width)
        *width = window.width;
    if (height)
        *height = window.height;
    return kIOReturnSuccess;
}
// A windowed GL context's surface (DirectGLDrawable.inc).
- (id)newGLDrawable
{
    return [NAMDirectGLDrawable new];
}
- (id)indirectArgumentBufferDecodingData
{
    directUnsupportedOnce(_cmd);
    return nil;
}
- (void)setIndirectArgumentBufferDecodingData:(id)data
{
    (void)data;
    directUnsupportedOnce(_cmd);
}
- (BOOL)mapShaderSampleBufferWithBuffer:(NAMDirectShaderSampleBuffer*)buffer capacity:(NSUInteger)capacity size:(NSUInteger)size
{
    (void)buffer;
    (void)capacity;
    (void)size;
    directUnsupportedOnce(_cmd);
    return NO;
}
- (void)unmapShaderSampleBuffer
{
    directUnsupportedOnce(_cmd);
}
- (id)newIndirectArgumentBufferLayoutWithStructType:(id)structType
{
    (void)structType;
    directUnsupportedOnce(_cmd);
    return nil;
}
- (id)newIndirectArgumentEncoderWithLayout:(id)layout
{
    (void)layout;
    directUnsupportedOnce(_cmd);
    return nil;
}
- (id)newIndirectComputeCommandEncoderWithBuffer:(id<MTLBuffer>)buffer
{
    (void)buffer;
    directUnsupportedOnce(_cmd);
    return nil;
}
- (id)newIndirectRenderCommandEncoderWithBuffer:(id<MTLBuffer>)buffer
{
    (void)buffer;
    directUnsupportedOnce(_cmd);
    return nil;
}
- (id<MTLIntersectionFunctionTable>)newIntersectionFunctionTableWithDescriptor:(MTLIntersectionFunctionTableDescriptor*)descriptor
{
    (void)descriptor;
    directUnsupportedOnce(_cmd);
    return nil;
}
- (id<MTLVisibleFunctionTable>)newVisibleFunctionTableWithDescriptor:(MTLVisibleFunctionTableDescriptor*)descriptor
{
    (void)descriptor;
    directUnsupportedOnce(_cmd);
    return nil;
}
- (id)newResourceGroupFromResources:(const id<MTLResource> __unsafe_unretained*)resources count:(NSUInteger)count
{
    (void)resources;
    (void)count;
    directUnsupportedOnce(_cmd);
    return nil;
}
- (id)newTextureLayoutWithDescriptor:(MTLTextureDescriptor*)descriptor isHeapOrBufferBacked:(BOOL)isHeapOrBufferBacked
{
    (void)descriptor;
    (void)isHeapOrBufferBacked;
    directUnsupportedOnce(_cmd);
    return nil;
}
- (id<MTLTexture>)newTiledTextureWithBytesNoCopy:(void*)pointer length:(NSUInteger)length
                                     deallocator:(void (^)(void*, NSUInteger))deallocator
                                      descriptor:(MTLTextureDescriptor*)descriptor
                                          offset:(NSUInteger)offset bytesPerRow:(NSUInteger)bytesPerRow
{
    (void)pointer;
    (void)deallocator;
    directUnsupportedOnce(_cmd);
    char base[256], context[448];
    formatDirectTextureDetail(base, sizeof(base), "newTiledTextureNoCopy", descriptor);
    std::snprintf(context, sizeof(context), "%s size=%lu offset=%lu pitch=%lu",
                  base, (unsigned long)length, (unsigned long)offset, (unsigned long)bytesPerRow);
    return refuseDirectTexture(context, "unsupported Direct tiled no-copy texture");
}
- (id<MTLTexture>)newTiledTextureWithBytesNoCopy:(void*)pointer length:(NSUInteger)length
                                      descriptor:(MTLTextureDescriptor*)descriptor
                                          offset:(NSUInteger)offset bytesPerRow:(NSUInteger)bytesPerRow
{
    (void)pointer;
    directUnsupportedOnce(_cmd);
    char base[256], context[448];
    formatDirectTextureDetail(base, sizeof(base), "newTiledTextureNoCopy", descriptor);
    std::snprintf(context, sizeof(context), "%s size=%lu offset=%lu pitch=%lu",
                  base, (unsigned long)length, (unsigned long)offset, (unsigned long)bytesPerRow);
    return refuseDirectTexture(context, "unsupported Direct tiled no-copy texture");
}
- (void)reserveResourceIndicesForResourceType:(NSUInteger)resourceType indices:(uint64_t*)indices indexCount:(NSUInteger)indexCount
{
    (void)resourceType;
    (void)indices;
    (void)indexCount;
    directUnsupportedOnce(_cmd);
}
- (NSUInteger)resourcePatchingTypeForResourceType:(NSUInteger)resourceType
{
    (void)resourceType;
    directUnsupportedOnce(_cmd);
    return 0;
}
- (MTLSize)sparseTileSizeWithTextureType:(MTLTextureType)textureType pixelFormat:(MTLPixelFormat)pixelFormat
                             sampleCount:(NSUInteger)sampleCount
{
    return directSparseTileSize(textureType, pixelFormat, sampleCount, MTLSparsePageSize16);
}
- (MTLSize)sparseTileSizeWithTextureType:(MTLTextureType)textureType pixelFormat:(MTLPixelFormat)pixelFormat
                             sampleCount:(NSUInteger)sampleCount sparsePageSize:(MTLSparsePageSize)sparsePageSize
{
    return directSparseTileSize(textureType, pixelFormat, sampleCount, sparsePageSize);
}
- (MTLSize)tileSizeWithSparsePageSize:(MTLSparsePageSize)sparsePageSize textureType:(MTLTextureType)textureType
                          pixelFormat:(MTLPixelFormat)pixelFormat sampleCount:(NSUInteger)sampleCount
{
    return directSparseTileSize(textureType, pixelFormat, sampleCount, sparsePageSize);
}
- (void)convertSparsePixelRegions:(const MTLRegion*)pixels toTileRegions:(MTLRegion*)tiles withTileSize:(MTLSize)tile
                    alignmentMode:(MTLSparseTextureRegionAlignmentMode)mode numRegions:(NSUInteger)count
{
    const bool outward = mode == MTLSparseTextureRegionAlignmentModeOutward;
    const auto convert = [&](NSUInteger from, NSUInteger size, NSUInteger tile, NSUInteger& first, NSUInteger& across) {
        tile = std::max<NSUInteger>(tile, 1);
        const auto down = [&](NSUInteger at) { return at / tile; };
        const auto up = [&](NSUInteger at) { return at / tile + (at % tile != 0); };
        first = outward ? down(from) : up(from);
        across = std::max(outward ? up(from + size) : down(from + size), first) - first;
    };
    for (NSUInteger i = 0; i < count; ++i) {
        const MTLRegion in = pixels[i];
        MTLRegion out;
        convert(in.origin.x, in.size.width, tile.width, out.origin.x, out.size.width);
        convert(in.origin.y, in.size.height, tile.height, out.origin.y, out.size.height);
        convert(in.origin.z, in.size.depth, tile.depth, out.origin.z, out.size.depth);
        tiles[i] = out;
    }
}
- (void)convertSparseTileRegions:(const MTLRegion*)tiles toPixelRegions:(MTLRegion*)pixels withTileSize:(MTLSize)tile
                      numRegions:(NSUInteger)count
{
    for (NSUInteger i = 0; i < count; ++i) {
        const auto [at, size] = tiles[i];
        pixels[i] = MTLRegionMake3D(at.x * tile.width, at.y * tile.height, at.z * tile.depth,
                                    size.width * tile.width, size.height * tile.height, size.depth * tile.depth);
    }
}
@end

// Methods of Metal's protocols that need nothing the objects above do not already do.
// gpuHandle is the older name of gpuResourceID.
#define DIRECT_GPU_HANDLE(type) \
@implementation type (GPUHandle) \
- (uint64_t)gpuHandle { return self.gpuResourceID._impl; } \
@end
DIRECT_GPU_HANDLE(NAMDirectTexture)
DIRECT_GPU_HANDLE(NAMDirectSampler)
DIRECT_GPU_HANDLE(NAMDirectComputePipeline)
DIRECT_GPU_HANDLE(NAMDirectRenderPipeline)
DIRECT_GPU_HANDLE(NAMDirectVisibleTable)
DIRECT_GPU_HANDLE(NAMDirectIntersectionTable)
DIRECT_GPU_HANDLE(NAMDirectIndirectCommandBuffer)
DIRECT_GPU_HANDLE(NAMDirectAccelerationStructure)
#undef DIRECT_GPU_HANDLE

@implementation NAMDirectTexture (Sparse)
- (NSUInteger)sparseSurfaceDefaultValue { return 0; }   // No texture is sparse.
@end

// An archive or a library of pipelines only saves compiling.
@implementation NAMDirectFunction (Variants)
- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferIndex:(NSUInteger)index pipelineLibrary:(id)library
{
    return [self newArgumentEncoderWithBufferIndex:index];
}
- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferIndex:(NSUInteger)index reflection:(MTLAutoreleasedArgument*)reflection
                                             pipelineLibrary:(id)library
{
    return [self newArgumentEncoderWithBufferIndex:index reflection:reflection];
}
- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferIndex:(NSUInteger)index reflection:(MTLAutoreleasedArgument*)reflection
                                              binaryArchives:(NSArray*)archives
{
    return [self newArgumentEncoderWithBufferIndex:index reflection:reflection];
}
- (void)reflectionWithOptions:(NSUInteger)options completionHandler:(void (^)(id, NSError*))handler
{
    (void)options;
    if (handler)
        handler(nil, directUnsupportedError(_cmd, nullptr));
}
@end

@implementation NAMDirectLibrary (FunctionCache)
- (id<MTLFunction>)newFunctionWithName:(NSString*)name constantValues:(MTLFunctionConstantValues*)values
                         functionCache:(id)cache error:(NSError**)error
{
    (void)cache;
    return [self newFunctionWithName:name constantValues:values error:error];
}
@end

// The names from before the stage was an argument.
#define DIRECT_STAGE_TABLES(Name, name) \
- (id<MTLFunctionHandle>)name##FunctionHandleWithFunction:(id<MTLFunction>)function \
{ return [self functionHandleWithFunction:function stage:MTLRenderStage##Name]; } \
- (id<MTLVisibleFunctionTable>)newVisibleFunctionTableFrom##Name##StageWithDescriptor:(MTLVisibleFunctionTableDescriptor*)descriptor \
{ return [self newVisibleFunctionTableWithDescriptor:descriptor stage:MTLRenderStage##Name]; } \
- (id<MTLIntersectionFunctionTable>)new##Name##IntersectionFunctionTableWithDescriptor: \
    (MTLIntersectionFunctionTableDescriptor*)descriptor \
{ return [self newIntersectionFunctionTableWithDescriptor:descriptor stage:MTLRenderStage##Name]; }
@implementation NAMDirectRenderPipeline (StageTables)
DIRECT_STAGE_TABLES(Vertex, vertex)
DIRECT_STAGE_TABLES(Fragment, fragment)
@end
#undef DIRECT_STAGE_TABLES

API_AVAILABLE_BEGIN(macos(26.0))
// The encoder is the ordinary one: this GPU fills no program info.
@implementation NAMDirect4CommandBuffer (Sampled)
- (id<MTL4ComputeCommandEncoder>)sampledComputeCommandEncoder:(void*)info capacity:(NSUInteger)capacity
{
    return [self computeCommandEncoder];
}
- (id<MTL4RenderCommandEncoder>)sampledRenderCommandEncoderWithDescriptor:(MTL4RenderPassDescriptor*)descriptor
                                                       programInfoBuffer:(void*)info capacity:(NSUInteger)capacity
{
    return [self renderCommandEncoderWithDescriptor:descriptor];
}
@end
API_AVAILABLE_END

@implementation NAMDirectCommandBuffer (ScheduledSignal)
// Signaled when this buffer is scheduled, not when it completes. A lost signal leaves whoever waits for it waiting.
- (void)encodeSignalEventScheduled:(id<MTLSharedEvent>)event value:(uint64_t)value
{
    [self addScheduledHandler:^(id<MTLCommandBuffer>) { event.signaledValue = value; }];
}
@end

@implementation NAMDirectEncoder (Split)
// A split lets an Apple GPU preempt the encoder. This one is preempted by the kernel.
- (void)insertSplit {}
// Capture tools end an encoder by this name. There is no such table.
- (id)endEncodingAndRetrieveProgramAddressTable
{
    [(id<MTLCommandEncoder>)self endEncoding];
    return nil;
}
@end

@implementation NAMDirectAccelerationEncoder (Uses)
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage
{
    if (resource.device != self.device)
        [self fail:@"foreign Direct acceleration encoder resource"];
    else
        [self.commandBuffer retainResource:resource usage:usage];
}
- (void)useResources:(const id<MTLResource> __unsafe_unretained[])resources count:(NSUInteger)count usage:(MTLResourceUsage)usage
{
    for (NSUInteger i = 0; i < count; ++i)
        [self useResource:resources[i] usage:usage];
}
- (void)useHeap:(id<MTLHeap>)heap
{
    if (heap.device != self.device)
        [self fail:@"foreign Direct acceleration encoder heap"];
    else
        [self.commandBuffer retainResource:heap usage:MTLResourceUsageWrite];
}
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained[])heaps count:(NSUInteger)count
{
    for (NSUInteger i = 0; i < count; ++i)
        [self useHeap:heaps[i]];
}
- (void)barrierAfterQueueStages:(MTLStages)after beforeStages:(MTLStages)before {}   // As the blit encoder's.
@end

@implementation NAMDirectBlitEncoder (Hints)
- (void)optimizeContentsForTexture:(id<MTLTexture>)texture readAccessPattern:(NSInteger)pattern readAccessor:(NSInteger)accessor {}
- (void)optimizeContentsForTexture:(id<MTLTexture>)texture readAccessPattern:(NSInteger)pattern readAccessor:(NSInteger)accessor
                             slice:(NSUInteger)slice level:(NSUInteger)level {}
- (void)invalidateCompressedTexture:(id<MTLTexture>)texture {}   // Drops contents the caller no longer wants.
- (void)invalidateCompressedTexture:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level {}
@end

@implementation NAMDirectComputeEncoder (Hints)
// The region places stage-in attributes, and no kernel that has them is created.
- (void)setStageInRegion:(MTLRegion)region {}
- (void)setThreadgroupPackingDisabled:(BOOL)disabled {}
@end

@implementation NAMDirectRenderEncoder (Hints)
- (void)addSplitHandler:(void (^)(void))handler {}   // Called at a split, and there is none.
// As the Metal 4 encoder has them: what leaves the picture alone passes, the rest fails by name.
- (void)setDepthTestMinBound:(float)minimum maxBound:(float)maximum
{
    if (minimum > 0 || maximum < 1)
        [self fail:@"Direct depth bounds test is not supported"];
}
- (void)setColorAttachmentMap:(MTLLogicalToPhysicalColorAttachmentMap*)map API_AVAILABLE(macos(26.0))
{
    for (NSUInteger i = 0; map && i < 8; ++i)
        if ([map getPhysicalIndexForLogicalIndex:i] != i)
            return [self fail:@"Direct colour attachment map is not supported"];
}
// The older form, which has no mappings: one view is an ordinary draw, more fail by name.
- (void)setVertexAmplificationMode:(NSUInteger)mode value:(NSUInteger)value
{
    [self setVertexAmplificationCount:MAX(value, 1) viewMappings:nil];
}
@end

@implementation NAMDirectIndirectCommandBuffer (Header)
- (void)getHeader:(void**)header headerSize:(NSUInteger*)size
{
    *header = nullptr;   // Of Apple's layout, for its GPU tools.
    *size = 0;
}
@end
