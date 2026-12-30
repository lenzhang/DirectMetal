/* SPDX-License-Identifier: MIT */
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#import <QuartzCore/CAMetalLayer.h>
#import <CoreImage/CoreImage.h>
#import <objc/message.h>
#import <objc/runtime.h>
#include <mach-o/getsect.h>

#include "DirectBundleHost.hpp"
#include "DirectICBRecord.inc"
#include "transport.hpp"
#include "NativeGOPWire.h"
#include "device_memory_fixture.hpp"
#include "gb71_fixture.hpp"
#include "kernels/mipmap_host.hpp"
#include "present/DirectScanoutPlanner.hpp"
#include "tex/DirectTextureDescriptors.hpp"
#include "render/DirectRenderC.h"
#include "render/DirectVertexRebindFixture.hpp"
#include "render/DirectStreamState.hpp"
#include "RegisterPack.hpp"
#include "fd6_hw.h"
#include "freedreno_pm4.h"
#include "adreno_pm4.xml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <bit>
#include <chrono>
#include <cmath>
#include <exception>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mach/mach_vm.h>
#include <mach/mach_time.h>
#include <mach/vm_purgable.h>
#include <mach-o/dyld.h>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace piano::a830;

// Core Image's private destination initializer (case dm-103). A case lives inside a namespace, where
// Objective-C declarations are not allowed, and a real message send is what lets ARC follow the
// initializer's refusal: it releases the allocated object itself and returns nil.
@protocol DMCoreImageRenderDestination <NSObject>
- (nullable instancetype)initWithMTLTexture:(id)texture commandBuffer:(id)commands;
@end

// The GL renderer's device SPI (case dm-104): a "new" method, so ARC owns the drawable it answers.
@protocol DM104GLDevice
- (id)newGLDrawable;
@end

extern "C" uint64_t IOSurfaceGetProtectionOptions(IOSurfaceRef);


@protocol NAMHostBufferSPI
- (id<MTLTexture>)newTextureViewWithDescriptor:(MTLTextureDescriptor*)descriptor;
@end

@protocol NAMHostFunctionTableStorage
- (id<MTLBuffer>)storage;
@end

@interface NSObject (NAMHostDAG)
- (id<MTLLibrary>)newLibraryWithDAG:(NSString*)dag functions:(NSArray<id<MTLFunction>>*)functions error:(NSError**)error;
- (NSString*)newDagStringWithGraphs:(NSArray<MTLFunctionStitchingGraph*>*)graphs;
- (id)getMostCompatibleArchitecture:(NSArray*)architectures;
@end

// MTLArchitecture candidates supplied by a binary archive use cpuSubtype (the
// device's MTLTargetDeviceArchitecture property is named subType instead).
@interface NAMHostArchitecture : NSObject
@property(nonatomic) uint32_t cpuType;
@property(nonatomic) uint32_t cpuSubtype;
@property(nonatomic,copy) NSString* name;
+ (instancetype)cpuType:(uint32_t)type subtype:(uint32_t)subtype;
@end
@implementation NAMHostArchitecture
+ (instancetype)cpuType:(uint32_t)type subtype:(uint32_t)subtype
{
    auto* result = [self new];
    result.cpuType = type;
    result.cpuSubtype = subtype;
    result.name = [NSString stringWithFormat:@"test-%x-%x", type, subtype];
    return result;
}
@end

@interface NSObject (NAMHostPrincipal)
- (void)recordDraws:(NSRange)range into:(id<MTLRenderCommandEncoder>)encoder declared:(NSSet*)declared commands:(id)commands;
- (id<MTLBuffer>)directCommandStorage;
- (id<MTLIndirectCommandBuffer>)newIndirectCommandBufferWithDescriptor:(MTLIndirectCommandBufferDescriptor*)descriptor
                                                            maxCount:(NSUInteger)count options:(MTLResourceOptions)options;
- (id<MTLTexture>)newTextureWithBytesNoCopy:(void*)bytes length:(NSUInteger)length
                                  descriptor:(MTLTextureDescriptor*)descriptor
                                 deallocator:(void (^)(void*, NSUInteger))deallocator;
- (id)initWithAcceleratorPort:(unsigned)port;
- (void)initLimits;
- (void)initFeatureQueries;
- (void)initGPUFamilySupport;
- (void)initWorkarounds;
- (void)initLogBufferResidencySet;
- (void)allowLibrariesFromOtherPlatforms;
- (void)unloadShaderCaches;
- (BOOL)_registerInterestNotification;
- (BOOL)supportsExtendedXR10Formats;
- (id)_deviceWrapper;
- (void)_setDeviceWrapper:(id)wrapper;
- (unsigned)acceleratorPort;
- (mach_port_t)eventPort;
- (id<MTLSharedEvent>)newSharedEventWithMachPort:(mach_port_t)port;
- (uint64_t)globalTraceObjectID;
- (IOSurfaceRef)_aneIOSurface;
- (BOOL)setGPUPriority:(NSUInteger)priority;
- (NSUInteger)getGPUPriority;
- (NSUInteger)maxTextureWidth2D;
- (NSUInteger)maxTextureHeight2D;
- (piano_render_surface)renderSurface:(NSUInteger)level slice:(NSUInteger)slice;
- (piano_render_texture_desc)sampledDescriptor;
- (uint64_t)protectionOptions;
- (void)setProtectionOptions:(uint64_t)options;
- (int)responsibleProcess;
- (void)setResponsibleProcess:(int)pid;
- (NSString*)familyName;
- (NSString*)productName;
- (NSUInteger)directIOSurfaceImportCacheCount;
- (NSUInteger)directAbandonedResidencyCount;
- (NSUInteger)requiredLinearTextureBytesPerRowForDescriptor:(MTLTextureDescriptor*)descriptor;
- (id<MTLTexture>)newLinearTextureWithDescriptor:(MTLTextureDescriptor*)descriptor offset:(NSUInteger)offset
                                     bytesPerRow:(NSUInteger)pitch bytesPerImage:(NSUInteger)imageBytes;
@end

@protocol NAMHostMissingSelector
- (void)pianoMissingDebugMarker:(NSString*)marker;
- (NSUInteger)pianoMissingOperation:(NSUInteger)value;
@optional
- (NSUInteger)pianoMissingCommandValue;
@end

namespace {
decltype(&piano_phase3_host_stats) hostStats;
decltype(&piano_phase3_host_offer) offer;
std::atomic<unsigned> wholePathRealLibraries{0};
constexpr auto shared = MTLResourceStorageModeShared;

DirectHostStats readStats()
{
    DirectHostStats result;
    hostStats(&result);
    return result;
}

bool icdMapped()
{
    for (uint32_t image = 0; image < _dyld_image_count(); ++image) {
        const auto* path = _dyld_get_image_name(image);
        if (path && std::string_view(path).ends_with("libvulkan_freedreno.dylib"))
            return true;
    }
    return false;
}

void require(bool condition, const char* message)
{
    if (!condition)
        throw std::runtime_error(message);
}

void registrationCase(id<MTLDevice> device)
{
    Class base = objc_getClass("_MTLDevice");
    Class cls = object_getClass(device);
    require(base && [device isKindOfClass:base], "Direct device must inherit the real Metal _MTLDevice");
    require(class_getInstanceSize(cls) == class_getInstanceSize(base), "Direct device adds instance storage");
    unsigned count = 0;
    auto* ivars = class_copyIvarList(cls, &count);
    free(ivars);
    require(count == 0, "Direct device declares Objective-C ivars");
    Protocol* spi = objc_getProtocol("MTLDeviceSPI");
    require([device conformsToProtocol:@protocol(MTLDevice)] && spi && [device conformsToProtocol:spi],
            "Direct device did not declare both Metal device protocols");
    id object = device;
    [object initLimits];
    [object initFeatureQueries];
    [object initGPUFamilySupport];
    [object initWorkarounds];
    [object initLogBufferResidencySet];
    // Exercise Apple's real device registration path (MTLCopyAllDevices +
    // MTLAddDevice) and the other-platform / library-builder methods that
    // _MTLDevice inherits and runs against private ivars initialized by
    // -[_MTLDevice init].
    (void)MTLCopyAllDevices();
    void* metalHandle = dlopen("/System/Library/Frameworks/Metal.framework/Metal", RTLD_NOW | RTLD_NOLOAD);
    auto addDevice = reinterpret_cast<void (*)(id)>(dlsym(metalHandle ?: RTLD_DEFAULT, "MTLAddDevice"));
    require(addDevice != nullptr, "host Metal.framework lacks MTLAddDevice");
    addDevice(device);
    bool listed = false;
    for (id<MTLDevice> listedDevice in MTLCopyAllDevices())
        listed |= (listedDevice == device);
    require(listed, "MTLAddDevice did not publish the Direct device in MTLCopyAllDevices()");
    [object allowLibrariesFromOtherPlatforms];
    [object unloadShaderCaches];
    __weak id weakTransient = nil;
    @autoreleasepool {
        id transient = [[cls alloc] initWithAcceleratorPort:hostService];
        require(transient != nil, "transient NAMDirectDevice initWithAcceleratorPort: returned nil");
        weakTransient = transient;
        [transient allowLibrariesFromOtherPlatforms];
    }
    require(weakTransient == nil, "transient NAMDirectDevice leaked or failed -[_MTLDevice dealloc]");
    require([object _registerInterestNotification], "Direct registration did not acknowledge interest notification");
    require(device.registryID == hostService + 1 && [object acceleratorPort] == hostService,
            "Direct registration changed the accelerator identity");
    require([object _deviceWrapper] == object, "Direct registration did not provide a default wrapper");
    @autoreleasepool {
        NSObject* wrapper = [NSObject new];
        [object _setDeviceWrapper:wrapper];
        require([object _deviceWrapper] == wrapper, "Direct registration did not return the Metal wrapper");
    }
    require([object _deviceWrapper] == object, "Direct registration retained the weak Metal wrapper");
    printf("Real _MTLDevice registration selectors passed, base and Direct instance size both %zu bytes\n",
           class_getInstanceSize(base));
}

__attribute__((ns_returns_retained))
id<MTLSharedEvent> mockNativeSharedEventImport(id device, SEL, mach_port_t port)
{
    return objc_getAssociatedObject(device, reinterpret_cast<const void*>(uintptr_t(port)));
}

void nativeSharedEventPortCase(id<MTLDevice> device)
{
    id<MTLSharedEvent> source = [MTLCreateSystemDefaultDevice() newSharedEvent];
    id<MTLSharedEvent> imported;
    if (source) {
        const auto port = [(id)source eventPort];
        require(MACH_PORT_VALID(port), "native shared event did not export a port");
        imported = [(id)device newSharedEventWithMachPort:port];
    } else {
        // GPU-less hosts still exercise dispatch to the registered base importer.
        source = [device newSharedEvent];
        SEL selector = @selector(newSharedEventWithMachPort:);
        Method inherited = class_getInstanceMethod(objc_getClass("_MTLDevice"), selector);
        require(inherited != nullptr, "host lacks the base shared event importer");
        mach_port_t port = MACH_PORT_NULL;
        require(mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE, &port) == KERN_SUCCESS,
                "allocate foreign Mach port fixture");
        const auto key = reinterpret_cast<const void*>(uintptr_t(port));
        objc_setAssociatedObject(device, key, source, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        IMP original = method_setImplementation(inherited, (IMP)mockNativeSharedEventImport);
        @try {
            imported = [(id)device newSharedEventWithMachPort:port];
        } @finally {
            method_setImplementation(inherited, original);
            objc_setAssociatedObject(device, key, nil, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
            mach_port_destroy(mach_task_self(), port);
        }
        puts("Native GPU unavailable, exercised a host fixture for the base importer");
    }
    require(imported != nil, "Direct dropped a port handled by the inherited shared event importer");
    source.signaledValue = 42;
    require(imported.signaledValue == 42, "inherited importer did not preserve the source timeline");
    puts("Foreign shared event Mach port imported through the registered Metal base");
}

void missingSelectorCase(id<MTLDevice> device)
{
    Class base = objc_getClass("_MTLDevice");
    Class cls = object_getClass(device);
    require(base && class_getSuperclass(cls) == base, "missing-selector test requires the real _MTLDevice base");
    const SEL fallbackSelector = sel_registerName("bufferRobustnessSupport");
    Method inherited = class_getInstanceMethod(base, fallbackSelector);
    require(inherited && method_getImplementation(class_getInstanceMethod(cls, fallbackSelector)) !=
            method_getImplementation(inherited), "MTLDevice fallback did not get a logging trampoline");

    auto* descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
        width:8 height:8 mipmapped:NO];
    descriptor.storageMode = MTLStorageModeShared;
    id<MTLTexture> texture = [device newTextureWithDescriptor:descriptor];
    require(texture != nil, "allocate missing-selector test texture");
    // Texture views are implemented since codex/direct-texture-views landed; these two texture selectors still
    // reach the fallback (remote views do not apply to Apple silicon; a private texture has no shared handle).
    auto remoteView = [&] {
        return ((id (*)(id, SEL, id))objc_msgSend)(texture, sel_registerName("newRemoteTextureViewForDevice:"), device);
    };
    for (unsigned i = 0; i < 3; ++i)
        require(remoteView() == nil, "missing texture selector returned a nonzero object");
    require([texture newSharedTextureHandle] == nil, "second missing texture selector returned a nonzero object");
    require(texture.width == 8 && texture.height == 8 && texture.pixelFormat == MTLPixelFormatRGBA8Unorm &&
            [device supportsFamily:MTLGPUFamilyApple6], "implemented selectors changed their results");

    std::atomic<bool> start{false}, valid{true};
    NSUInteger fallbackResults[8]{};
    std::vector<std::thread> threads;
    for (unsigned i = 0; i < 8; ++i) {
        threads.emplace_back([&, i] {
            while (!start.load(std::memory_order_acquire))
                std::this_thread::yield();
            @autoreleasepool {
                auto view = remoteView();
                auto handle = [texture newSharedTextureHandle];
                fallbackResults[i] = ((NSUInteger (*)(id, SEL))objc_msgSend)(device, fallbackSelector);
                if (view || handle)
                    valid.store(false, std::memory_order_relaxed);
            }
        });
    }
    start.store(true, std::memory_order_release);
    for (auto& thread : threads)
        thread.join();

    objc_super superInfo{};
    superInfo.receiver = device;
    superInfo.super_class = base;
    auto superCall = reinterpret_cast<NSUInteger(*)(objc_super*,SEL)>(objc_msgSendSuper);
    const NSUInteger expected = superCall(&superInfo, fallbackSelector);
    for (NSUInteger actual : fallbackResults)
        require(actual == expected, "device logging trampoline changed the superclass result");
    require(((NSUInteger (*)(id, SEL))objc_msgSend)(device, fallbackSelector) == expected,
            "repeated device fallback changed its result");
    require(valid.load(), "concurrent missing-selector calls returned a nonzero object");
    puts("Missing selector returns preserved for three repeats, two selectors and eight racing threads");
}

void asyncWaitSelectorsCase(id<MTLDevice> device)
{
    id<MTLCommandQueue> queue = [device newCommandQueue];
    require(queue != nil, "create command queue for async wait test");
    const SEL schedSel = sel_registerName("__waitUntilScheduledAsync:");
    const SEL compSel = sel_registerName("__waitUntilCompletedAsync:");
    using AsyncWaitFn = void (*)(id, SEL, MTLCommandBufferHandler);

    // 1. Pre-commit registration with scheduled & completed handlers: async waiters must run AFTER handlers.
    {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        require(cb != nil, "create command buffer for async wait");
        require([cb respondsToSelector:schedSel], "NAMDirectCommandBuffer responds to __waitUntilScheduledAsync:");
        require([cb respondsToSelector:compSel], "NAMDirectCommandBuffer responds to __waitUntilCompletedAsync:");

        // Nil handler must be a safe no-op.
        ((AsyncWaitFn)objc_msgSend)(cb, schedSel, nil);
        ((AsyncWaitFn)objc_msgSend)(cb, compSel, nil);

        auto schedHandlerRan = std::make_shared<std::atomic<bool>>(false);
        auto compHandlerRan = std::make_shared<std::atomic<bool>>(false);
        auto schedWaitSawHandler = std::make_shared<std::atomic<int>>(0);
        auto compWaitSawHandler = std::make_shared<std::atomic<int>>(0);
        auto schedWaitSawSelf = std::make_shared<std::atomic<bool>>(false);
        auto compWaitSawSelf = std::make_shared<std::atomic<bool>>(false);
        auto compWaitStatus = std::make_shared<std::atomic<MTLCommandBufferStatus>>(MTLCommandBufferStatusNotEnqueued);
        dispatch_semaphore_t schedSem = dispatch_semaphore_create(0);
        dispatch_semaphore_t compSem1 = dispatch_semaphore_create(0);
        dispatch_semaphore_t compSem2 = dispatch_semaphore_create(0);

        [cb addScheduledHandler:^(id<MTLCommandBuffer> b) {
            (void)b;
            usleep(10000);
            schedHandlerRan->store(true, std::memory_order_release);
        }];
        [cb addCompletedHandler:^(id<MTLCommandBuffer> b) {
            (void)b;
            usleep(10000);
            compHandlerRan->store(true, std::memory_order_release);
        }];

        ((AsyncWaitFn)objc_msgSend)(cb, schedSel, ^(id<MTLCommandBuffer> b) {
            schedWaitSawSelf->store(b == cb, std::memory_order_release);
            schedWaitSawHandler->store(schedHandlerRan->load(std::memory_order_acquire) ? 1 : -1, std::memory_order_release);
            dispatch_semaphore_signal(schedSem);
        });
        ((AsyncWaitFn)objc_msgSend)(cb, compSel, ^(id<MTLCommandBuffer> b) {
            compWaitSawSelf->store(b == cb, std::memory_order_release);
            compWaitStatus->store(b.status, std::memory_order_release);
            compWaitSawHandler->store(compHandlerRan->load(std::memory_order_acquire) ? 1 : -1, std::memory_order_release);
            dispatch_semaphore_signal(compSem1);
        });
        ((AsyncWaitFn)objc_msgSend)(cb, compSel, ^(id<MTLCommandBuffer> b) {
            (void)b;
            dispatch_semaphore_signal(compSem2);
        });

        [cb commit];
        const dispatch_time_t timeout = dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC);
        require(dispatch_semaphore_wait(schedSem, timeout) == 0, "__waitUntilScheduledAsync: fired");
        require(dispatch_semaphore_wait(compSem1, timeout) == 0, "first __waitUntilCompletedAsync: fired");
        require(dispatch_semaphore_wait(compSem2, timeout) == 0, "second __waitUntilCompletedAsync: fired");
        require(schedWaitSawSelf->load() && schedWaitSawHandler->load() == 1,
                "__waitUntilScheduledAsync: ran after scheduled handlers with self");
        require(compWaitSawSelf->load() && compWaitSawHandler->load() == 1 &&
                compWaitStatus->load() == MTLCommandBufferStatusCompleted,
                "__waitUntilCompletedAsync: ran after completed handlers with self and Completed status");

        // 2. Post-completion registration must fire immediately without hanging.
        auto lateSchedFired = std::make_shared<std::atomic<bool>>(false);
        auto lateCompFired = std::make_shared<std::atomic<bool>>(false);
        ((AsyncWaitFn)objc_msgSend)(cb, schedSel, ^(id<MTLCommandBuffer> b) {
            lateSchedFired->store(b == cb, std::memory_order_release);
        });
        ((AsyncWaitFn)objc_msgSend)(cb, compSel, ^(id<MTLCommandBuffer> b) {
            lateCompFired->store(b == cb && b.status == MTLCommandBufferStatusCompleted, std::memory_order_release);
        });
        require(lateSchedFired->load(), "late __waitUntilScheduledAsync: fired immediately");
        require(lateCompFired->load(), "late __waitUntilCompletedAsync: fired immediately");
    }

    // 3. Errored command buffer still wakes __waitUntilCompletedAsync: with Error status.
    {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> enc = [cb blitCommandEncoder];
        [enc endEncoding];
        [enc endEncoding]; // trigger error on already-ended encoder
        auto errStatus = std::make_shared<std::atomic<MTLCommandBufferStatus>>(MTLCommandBufferStatusNotEnqueued);
        dispatch_semaphore_t errSem = dispatch_semaphore_create(0);
        ((AsyncWaitFn)objc_msgSend)(cb, compSel, ^(id<MTLCommandBuffer> b) {
            errStatus->store(b.status, std::memory_order_release);
            dispatch_semaphore_signal(errSem);
        });
        [cb commit];
        require(dispatch_semaphore_wait(errSem, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0,
                "errored command buffer woke __waitUntilCompletedAsync:");
        require(errStatus->load() == MTLCommandBufferStatusError,
                "errored command buffer reported Error status to __waitUntilCompletedAsync:");
    }
    puts("PASS async-wait-selectors: __waitUntilScheduledAsync: and __waitUntilCompletedAsync: verified");
}

void encoderObjectSelectorsCase(id<MTLDevice> device)
{
    auto responds = [](id obj, const char* name) {
        return bool([obj respondsToSelector:sel_registerName(name)]);
    };
    // Queue selectors.
    id<MTLCommandQueue> queue = [device newCommandQueue];
    require(queue != nil, "create queue for encoder/object selector test");
    ((void (*)(id, SEL))objc_msgSend)(queue, sel_registerName("insertDebugCaptureBoundary"));
    require(responds(queue, "maxCommandBufferCount") &&
            ((NSUInteger (*)(id, SEL))objc_msgSend)(queue, sel_registerName("maxCommandBufferCount")) > 0,
            "queue maxCommandBufferCount");
    require(((BOOL (*)(id, SEL, NSUInteger))objc_msgSend)(queue, sel_registerName("setGPUPriority:"), 2) &&
            ((NSUInteger (*)(id, SEL))objc_msgSend)(queue, sel_registerName("getGPUPriority")) == 2,
            "queue GPU priority get/set");
    ((void (*)(id, SEL, BOOL))objc_msgSend)(queue, sel_registerName("setProfilingEnabled:"), YES);
    require(((BOOL (*)(id, SEL))objc_msgSend)(queue, sel_registerName("isProfilingEnabled")),
            "queue profilingEnabled get/set");
    ((void (*)(id, SEL))objc_msgSend)(queue, sel_registerName("finish"));

    // Buffer, Texture, Heap, DepthStencil, Sampler, ResidencySet, BinaryArchive selectors.
    id<MTLBuffer> buf = [device newBufferWithLength:256 options:shared];
    require(buf != nil, "create buffer");
    [buf addDebugMarker:@"step3" range:NSMakeRange(0, 64)];
    [buf removeAllDebugMarkers];
    require(responds(buf, "remoteStorageBuffer") && responds(buf, "sparseBufferTier") &&
            responds(buf, "parentGPUAddress") && responds(buf, "parentGPUSize"),
            "buffer SPI/public selectors");

    auto* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                width:8 height:8 mipmapped:YES];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    id<MTLTexture> tex = [device newTextureWithDescriptor:td];
    require(tex != nil, "create texture");
    // canGenerateMipmapLevels is Apple's answer for this texture: 0 (measured on Apple's device, any kind).
    require(((uint64_t (*)(id, SEL))objc_msgSend)(tex, sel_registerName("gpuAddress")) != 0 &&
            ((NSUInteger (*)(id, SEL))objc_msgSend)(tex, sel_registerName("numFaces")) == 1 &&
            !((BOOL (*)(id, SEL))objc_msgSend)(tex, sel_registerName("canGenerateMipmapLevels")),
            "texture gpuAddress/numFaces/canGenerateMipmapLevels");

    auto* hd = [MTLHeapDescriptor new];
    hd.size = 65536;
    hd.storageMode = MTLStorageModePrivate;
    id<MTLHeap> heap = [device newHeapWithDescriptor:hd];
    require(heap != nil &&
            ((uint64_t (*)(id, SEL))objc_msgSend)(heap, sel_registerName("gpuAddress")) != 0 &&
            ((MTLResourceOptions (*)(id, SEL))objc_msgSend)(heap, sel_registerName("unfilteredResourceOptions")) == heap.resourceOptions,
            "heap gpuAddress/unfilteredResourceOptions");

    auto* dsd = [MTLDepthStencilDescriptor new];
    dsd.depthCompareFunction = MTLCompareFunctionLess;
    dsd.depthWriteEnabled = YES;
    id<MTLDepthStencilState> ds = [device newDepthStencilStateWithDescriptor:dsd];
    require(ds != nil &&
            ((BOOL (*)(id, SEL))objc_msgSend)(ds, sel_registerName("readsDepth")) &&
            ((BOOL (*)(id, SEL))objc_msgSend)(ds, sel_registerName("writesDepth")) &&
            !((BOOL (*)(id, SEL))objc_msgSend)(ds, sel_registerName("readsStencil")) &&
            !((BOOL (*)(id, SEL))objc_msgSend)(ds, sel_registerName("writesStencil")) &&
            ((uint64_t (*)(id, SEL))objc_msgSend)(ds, sel_registerName("uniqueIdentifier")) != 0,
            "depth-stencil SPI answers");

    auto* sd = [MTLSamplerDescriptor new];
    id<MTLSamplerState> sampler = [device newSamplerStateWithDescriptor:sd];
    require(sampler != nil && responds(sampler, "gpuAddress"), "sampler gpuAddress");

    if (@available(macOS 15.0, *)) {
        auto* rsd = [MTLResidencySetDescriptor new];
        NSError* err = nil;
        id<MTLResidencySet> rs = [device newResidencySetWithDescriptor:rsd error:&err];
        require(rs != nil && !err &&
                responds(rs, "allCommittedAllocations") &&
                responds(rs, "currentGeneration") &&
                responds(rs, "expiredGeneration") &&
                responds(rs, "generationForAllocation:"),
                "residency set SPI answers");
    }

    auto* bad = [MTLBinaryArchiveDescriptor new];
    NSError* archErr = nil;
    id<MTLBinaryArchive> arch = [device newBinaryArchiveWithDescriptor:bad error:&archErr];
    require(arch != nil && !archErr && responds(arch, "options") &&
            responds(arch, "addComputePipelineFunctionsWithDescriptor:options:error:") &&
            responds(arch, "addRenderPipelineFunctionsWithDescriptor:options:error:") &&
            responds(arch, "serializeToURL:options:error:"),
            "binary archive SPI answers");

    // Blit encoder: blitCommandEncoderWithDescriptor:, fillBuffer:range:pattern4:, optimizeContentsForGPUAccess:/CPUAccess:.
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    require(!((BOOL (*)(id, SEL))objc_msgSend)(cb, sel_registerName("isCommitted")),
            "uncommitted cb isCommitted == NO");
    require(((NSMutableDictionary* (*)(id, SEL))objc_msgSend)(cb, sel_registerName("userDictionary")) != nil,
            "cb userDictionary");
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoderWithDescriptor:[MTLBlitPassDescriptor blitPassDescriptor]];
    require(blit != nil, "blitCommandEncoderWithDescriptor:");
    ((void (*)(id, SEL, id, NSRange, uint32_t))objc_msgSend)(
        blit, sel_registerName("fillBuffer:range:pattern4:"), buf, NSMakeRange(0, 64), 0x12345678u);
    [blit optimizeContentsForGPUAccess:tex];
    [blit optimizeContentsForGPUAccess:tex slice:0 level:0];
    [blit optimizeContentsForCPUAccess:tex];
    [blit optimizeContentsForCPUAccess:tex slice:0 level:0];
    [blit endEncoding];

    // Render encoder: observed Weather/Photos selectors (setViewports:count:, setScissorRects:count:,
    // setVertexAmplificationCount:viewMappings:) + sampler LOD clamps + attributeStride overloads.
    auto* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    rpd.colorAttachments[0].texture = tex;
    rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> render = [cb renderCommandEncoderWithDescriptor:rpd];
    require(render != nil, "create render encoder");
    MTLViewport vp{0, 0, 8, 8, 0, 1};
    [render setViewports:&vp count:1];
    MTLScissorRect sc{0, 0, 8, 8};
    [render setScissorRects:&sc count:1];
    [render setVertexAmplificationCount:1 viewMappings:nullptr];
    [render setVertexSamplerState:sampler lodMinClamp:0.0f lodMaxClamp:4.0f atIndex:0];
    [render setFragmentSamplerState:sampler lodMinClamp:0.0f lodMaxClamp:4.0f atIndex:0];
    id<MTLSamplerState> samplers[1] = {sampler};
    float mins[1] = {0.0f};
    float maxs[1] = {4.0f};
    [render setVertexSamplerStates:samplers withRange:NSMakeRange(0, 1)];
    [render setFragmentSamplerStates:samplers withRange:NSMakeRange(0, 1)];
    [render setVertexSamplerStates:samplers lodMinClamps:mins lodMaxClamps:maxs withRange:NSMakeRange(0, 1)];
    [render setFragmentSamplerStates:samplers lodMinClamps:mins lodMaxClamps:maxs withRange:NSMakeRange(0, 1)];
    [render setVertexBuffer:buf offset:0 attributeStride:MTLAttributeStrideStatic atIndex:0];
    [render setVertexBufferOffset:0 attributeStride:MTLAttributeStrideStatic atIndex:0];
    uint32_t inlineWord = 42;
    [render setVertexBytes:&inlineWord length:sizeof(inlineWord) attributeStride:MTLAttributeStrideStatic atIndex:1];
    [render setColorStoreActionOptions:MTLStoreActionOptionNone atIndex:0];
    [render setDepthStoreActionOptions:MTLStoreActionOptionNone];
    [render setStencilStoreActionOptions:MTLStoreActionOptionNone];
    ((void (*)(id, SEL, MTLDepthClipMode))objc_msgSend)(render, sel_registerName("setDepthClipModeSPI:"), MTLDepthClipModeClamp);
    ((void (*)(id, SEL, MTLTriangleFillMode, MTLTriangleFillMode))objc_msgSend)(
        render, sel_registerName("setTriangleFrontFillMode:backFillMode:"), MTLTriangleFillModeFill, MTLTriangleFillModeFill);
    [render endEncoding];

    // Compute encoder: attributeStride overloads.
    id<MTLComputeCommandEncoder> compute = [cb computeCommandEncoder];
    require(compute != nil, "create compute encoder");
    [compute setBuffer:buf offset:0 attributeStride:MTLAttributeStrideStatic atIndex:0];
    [compute setBufferOffset:0 attributeStride:MTLAttributeStrideStatic atIndex:0];
    [compute setBytes:&inlineWord length:sizeof(inlineWord) attributeStride:MTLAttributeStrideStatic atIndex:1];
    [compute endEncoding];

    [cb commit];
    require(((BOOL (*)(id, SEL))objc_msgSend)(cb, sel_registerName("isCommitted")),
            "committed cb isCommitted == YES");
    [cb waitUntilCompleted];
    require(cb.status == MTLCommandBufferStatusCompleted, "encoder-object-selectors cb completed cleanly");
    const auto* words = static_cast<const uint32_t*>(buf.contents);
    for (int i = 0; i < 16; ++i)
        require(words[i] == 0x12345678u, "fillBuffer:range:pattern4: wrote expected 32-bit pattern");
    require(words[16] == 0u, "fillBuffer:range:pattern4: stayed within range");

    puts("PASS encoder-object-selectors: Step 3 encoder and object selectors verified");
}

void protocolSelectorsCase(id<MTLDevice> device)
{
    auto collectProtocol = [](Protocol* root, std::set<std::string>& out) {
        std::set<Protocol*> visited;
        auto walk = [&](auto& self, Protocol* proto) -> void {
            if (!proto || !visited.insert(proto).second)
                return;
            if (strcmp(protocol_getName(proto), "NSObject") == 0)
                return;
            for (BOOL required : {YES, NO}) {
                unsigned count = 0;
                auto* methods = protocol_copyMethodDescriptionList(proto, required, YES, &count);
                for (unsigned i = 0; i < count; ++i) {
                    if (const char* name = sel_getName(methods[i].name))
                        out.insert(name);
                }
                free(methods);
            }
            unsigned pcount = 0;
            auto* parents = protocol_copyProtocolList(proto, &pcount);
            for (unsigned i = 0; i < pcount; ++i)
                self(self, parents[i]);
            free(parents);
        };
        walk(walk, root);
    };
    auto collectAppleClass = [](const char* className, std::set<std::string>& out) {
        Class cls = objc_getClass(className);
        if (!cls)
            return;
        for (Class c = cls; c && c != NSObject.class; c = class_getSuperclass(c)) {
            unsigned count = 0;
            Method* methods = class_copyMethodList(c, &count);
            for (unsigned i = 0; i < count; ++i) {
                SEL sel = method_getName(methods[i]);
                const char* name = sel_getName(sel);
                if (!name || !name[0])
                    continue;
                const std::string_view sv(name);
                if (sv.starts_with("init") || sv.starts_with("_init") ||
                    sv.starts_with("dealloc") || sv.starts_with("."))
                    continue;
                if (class_getInstanceMethod(NSObject.class, sel) != nullptr)
                    continue;
                out.insert(name);
            }
            free(methods);
        }
    };

    // Instantiate every Direct Metal object class.
    NSError* error = nil;
    id<MTLCommandQueue> queue = [device newCommandQueue];
    require(queue != nil, "protocol-selectors: create queue");

    id<MTLBuffer> buf = [device newBufferWithLength:256 options:shared];
    require(buf != nil, "protocol-selectors: create buffer");

    auto* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                width:8 height:8 mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    id<MTLTexture> tex = [device newTextureWithDescriptor:td];
    require(tex != nil, "protocol-selectors: create texture");

    auto* hd = [MTLHeapDescriptor new];
    hd.size = 65536;
    hd.storageMode = MTLStorageModePrivate;
    id<MTLHeap> heap = [device newHeapWithDescriptor:hd];
    require(heap != nil, "protocol-selectors: create heap");

    NSString* msl = @"#include <metal_stdlib>\n"
                     "using namespace metal;\n"
                     "[[visible]] uint proto_vis(uint x) { return x + 1; }\n"
                     "kernel void proto_cs(device uint* out [[buffer(0)]], uint id [[thread_position_in_grid]]) { out[id] = proto_vis(id); }\n"
                     "vertex float4 proto_vs(uint vid [[vertex_id]]) { return float4(0, 0, 0, 1); }\n"
                     "fragment float4 proto_fs() { return float4(1, 0, 0, 1); }\n";
    id<MTLLibrary> lib = [device newLibraryWithSource:msl options:nil error:&error];
    require(lib != nil && !error, error.localizedDescription.UTF8String ?: "protocol-selectors: compile library");

    auto* dynOpts = [MTLCompileOptions new];
    dynOpts.libraryType = MTLLibraryTypeDynamic;
    dynOpts.installName = @"@executable_path/proto_dyn.metallib";
    id<MTLLibrary> dynSrcLib = [device newLibraryWithSource:@"#include <metal_stdlib>\nuint proto_dyn(uint x) { return x + 2; }"
                                                    options:dynOpts error:&error];
    require(dynSrcLib != nil && !error, error.localizedDescription.UTF8String ?: "protocol-selectors: compile dynamic source");
    id<MTLDynamicLibrary> dynLib = [device newDynamicLibrary:dynSrcLib error:&error];
    require(dynLib != nil && !error, error.localizedDescription.UTF8String ?: "protocol-selectors: create dynamic library");

    id<MTLFunction> compFn = [lib newFunctionWithName:@"proto_cs"];
    id<MTLFunction> visFn = [lib newFunctionWithName:@"proto_vis"];
    id<MTLFunction> vsFn = [lib newFunctionWithName:@"proto_vs"];
    id<MTLFunction> fsFn = [lib newFunctionWithName:@"proto_fs"];
    require(compFn && visFn && vsFn && fsFn, "protocol-selectors: resolve functions");

    auto* cpDesc = [MTLComputePipelineDescriptor new];
    cpDesc.computeFunction = compFn;
    auto* linked = [MTLLinkedFunctions new];
    linked.functions = @[visFn];
    cpDesc.linkedFunctions = linked;
    id<MTLComputePipelineState> compPipe = [device newComputePipelineStateWithDescriptor:cpDesc options:0 reflection:nil error:&error];
    require(compPipe != nil && !error, error.localizedDescription.UTF8String ?: "protocol-selectors: create compute pipeline");
    id<MTLFunctionHandle> fnHandle = [compPipe functionHandleWithFunction:visFn];
    require(fnHandle != nil, "protocol-selectors: create function handle");

    auto* rpDesc = [MTLRenderPipelineDescriptor new];
    rpDesc.vertexFunction = vsFn;
    rpDesc.fragmentFunction = fsFn;
    rpDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    id<MTLRenderPipelineState> rendPipe = [device newRenderPipelineStateWithDescriptor:rpDesc error:&error];
    require(rendPipe != nil && !error, error.localizedDescription.UTF8String ?: "protocol-selectors: create render pipeline");

    auto* dsd = [MTLDepthStencilDescriptor new];
    id<MTLDepthStencilState> ds = [device newDepthStencilStateWithDescriptor:dsd];
    auto* sd = [MTLSamplerDescriptor new];
    id<MTLSamplerState> sampler = [device newSamplerStateWithDescriptor:sd];
    id<MTLSharedEvent> sharedEvent = [device newSharedEvent];
    id<MTLFence> fence = [device newFence];
    id<MTLRasterizationRateMap> rateMap = [device newRasterizationRateMapWithDescriptor:
        [MTLRasterizationRateMapDescriptor rasterizationRateMapDescriptorWithScreenSize:MTLSizeMake(64, 64, 1)
                                                                                  layer:[[MTLRasterizationRateLayerDescriptor alloc] initWithSampleCount:MTLSizeMake(1, 1, 1)]]];
    id<MTLBinaryArchive> archive = [device newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&error];
    require(ds && sampler && sharedEvent && fence && rateMap && archive && !error, "protocol-selectors: create state/sync/archive objects");

    id<MTLResidencySet> resSet = nil;
    if (@available(macOS 15.0, *)) {
        resSet = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&error];
        require(resSet != nil && !error, "protocol-selectors: create residency set");
    }

    auto* argDesc = [MTLArgumentDescriptor argumentDescriptor];
    argDesc.dataType = MTLDataTypePointer;
    argDesc.index = 0;
    id<MTLArgumentEncoder> argEnc = [device newArgumentEncoderWithArguments:@[argDesc]];
    require(argEnc != nil, "protocol-selectors: create argument encoder");

    auto* icbCompDesc = [MTLIndirectCommandBufferDescriptor new];
    icbCompDesc.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
    icbCompDesc.inheritBuffers = NO;
    icbCompDesc.maxKernelBufferBindCount = 4;
    id<MTLIndirectCommandBuffer> icbComp = [device newIndirectCommandBufferWithDescriptor:icbCompDesc maxCommandCount:2 options:0];
    id<MTLIndirectComputeCommand> icbCompCmd = [icbComp indirectComputeCommandAtIndex:0];
    auto* icbRendDesc = [MTLIndirectCommandBufferDescriptor new];
    icbRendDesc.commandTypes = MTLIndirectCommandTypeDraw;
    icbRendDesc.inheritBuffers = NO;
    icbRendDesc.maxVertexBufferBindCount = 4;
    icbRendDesc.maxFragmentBufferBindCount = 4;
    id<MTLIndirectCommandBuffer> icbRend = [device newIndirectCommandBufferWithDescriptor:icbRendDesc maxCommandCount:2 options:0];
    id<MTLIndirectRenderCommand> icbRendCmd = [icbRend indirectRenderCommandAtIndex:0];
    require(icbComp && icbCompCmd && icbRend && icbRendCmd, "protocol-selectors: create ICB and commands");

    id<MTLAccelerationStructure> accelStruct = [device newAccelerationStructureWithSize:4096];
    auto* vftd = [MTLVisibleFunctionTableDescriptor new];
    vftd.functionCount = 2;
    id<MTLVisibleFunctionTable> visTable = [compPipe newVisibleFunctionTableWithDescriptor:vftd];
    auto* iftd = [MTLIntersectionFunctionTableDescriptor new];
    iftd.functionCount = 2;
    id<MTLIntersectionFunctionTable> intTable = [compPipe newIntersectionFunctionTableWithDescriptor:iftd];
    require(accelStruct && visTable && intTable, "protocol-selectors: create RT and function tables");

    id<MTLCounterSet> counterSet = device.counterSets.firstObject;
    id<MTLCounter> counter = counterSet.counters.firstObject;
    auto* csbd = [MTLCounterSampleBufferDescriptor new];
    csbd.counterSet = counterSet;
    csbd.storageMode = MTLStorageModeShared;
    csbd.sampleCount = 4;
    id<MTLCounterSampleBuffer> samples = [device newCounterSampleBufferWithDescriptor:csbd error:&error];
    require(counterSet && counter && samples && !error, "protocol-selectors: create counter objects");

    id counterHeap = nil;
    if (@available(macOS 26.0, *)) {
        auto* chd = [MTL4CounterHeapDescriptor new];
        chd.type = MTL4CounterHeapTypeTimestamp;
        chd.count = 4;
        counterHeap = [device newCounterHeapWithDescriptor:chd error:&error];
        require(counterHeap != nil && !error, "protocol-selectors: create MTL4CounterHeap");
    }

    // Create an errored CB with encoder status enabled to obtain NAMDirectEncoderInfo.
    auto* cbDesc = [MTLCommandBufferDescriptor new];
    cbDesc.errorOptions = MTLCommandBufferErrorOptionEncoderExecutionStatus;
    id<MTLCommandBuffer> infoCB = [queue commandBufferWithDescriptor:cbDesc];
    id<MTLBlitCommandEncoder> infoBlit = [infoCB blitCommandEncoder];
    infoBlit.label = @"proto-info";
    [infoBlit endEncoding];
    [infoBlit endEncoding]; // induce encoder error
    [infoCB commit];
    [infoCB waitUntilCompleted];
    NSArray<id<MTLCommandBufferEncoderInfo>>* infos = infoCB.error.userInfo[MTLCommandBufferEncoderInfoErrorKey];
    id<MTLCommandBufferEncoderInfo> encoderInfo = infos.firstObject;
    require(encoderInfo != nil, "protocol-selectors: obtain NAMDirectEncoderInfo");

    // Live command buffer and all 4 encoder types (created sequentially on one CB).
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blitEnc = [cb blitCommandEncoder];
    require(blitEnc != nil, "protocol-selectors: create blit encoder");
    [blitEnc endEncoding];
    id<MTLComputeCommandEncoder> compEnc = [cb computeCommandEncoder];
    require(compEnc != nil, "protocol-selectors: create compute encoder");
    [compEnc endEncoding];
    auto* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    rpd.colorAttachments[0].texture = tex;
    rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> rendEnc = [cb renderCommandEncoderWithDescriptor:rpd];
    require(rendEnc != nil, "protocol-selectors: create render encoder");
    [rendEnc endEncoding];
    id<MTLAccelerationStructureCommandEncoder> accelEnc = [cb accelerationStructureCommandEncoder];
    require(accelEnc != nil, "protocol-selectors: create acceleration encoder");
    [accelEnc endEncoding];

    struct Target {
        const char* label;
        id obj;
        Protocol* pubProto;
        const char* spiName;
        std::vector<const char*> appleClasses;
    };
    std::vector<Target> targets = {
        {"NAMDirectDevice", device, @protocol(MTLDevice), "MTLDeviceSPI", {"_MTLDevice", "MTLIOAccelDevice"}},
        {"NAMDirectQueue", queue, @protocol(MTLCommandQueue), "MTLCommandQueueSPI", {"_MTLCommandQueue", "MTLIOAccelCommandQueue"}},
        {"NAMDirectCommandBuffer", cb, @protocol(MTLCommandBuffer), "MTLCommandBufferSPI", {"_MTLCommandBuffer", "MTLIOAccelCommandBuffer"}},
        {"NAMDirectRenderEncoder", rendEnc, @protocol(MTLRenderCommandEncoder), "MTLRenderCommandEncoderSPI", {"_MTLCommandEncoder", "MTLIOAccelCommandEncoder", "MTLIOAccelRenderCommandEncoder"}},
        {"NAMDirectComputeEncoder", compEnc, @protocol(MTLComputeCommandEncoder), "MTLComputeCommandEncoderSPI", {"_MTLCommandEncoder", "MTLIOAccelCommandEncoder", "MTLIOAccelComputeCommandEncoder"}},
        {"NAMDirectBlitEncoder", blitEnc, @protocol(MTLBlitCommandEncoder), "MTLBlitCommandEncoderSPI", {"_MTLCommandEncoder", "MTLIOAccelCommandEncoder", "MTLIOAccelBlitCommandEncoder"}},
        {"NAMDirectAccelerationEncoder", accelEnc, @protocol(MTLAccelerationStructureCommandEncoder), "MTLAccelerationStructureCommandEncoderSPI", {"_MTLCommandEncoder", "_MTLAccelerationStructureCommandEncoder"}},
        {"NAMDirectTexture", tex, @protocol(MTLTexture), "MTLTextureSPI", {"_MTLAllocation", "_MTLResource", "MTLIOAccelResource", "MTLIOAccelTexture"}},
        {"NAMDirectBuffer", buf, @protocol(MTLBuffer), "MTLBufferSPI", {"_MTLAllocation", "_MTLResource", "MTLIOAccelResource", "MTLIOAccelBuffer"}},
        {"NAMDirectHeap", heap, @protocol(MTLHeap), "MTLHeapSPI", {"_MTLAllocation", "_MTLHeap", "MTLIOAccelHeap"}},
        {"NAMDirectLibrary", lib, @protocol(MTLLibrary), "MTLLibrarySPI", {"_MTLLibrary"}},
        {"NAMDirectDynamicLibrary", dynLib, @protocol(MTLDynamicLibrary), "MTLDynamicLibrarySPI", {"_MTLDynamicLibrary"}},
        {"NAMDirectFunction", compFn, @protocol(MTLFunction), "MTLFunctionSPI", {"_MTLFunction", "_MTLFunctionInternal"}},
        {"NAMDirectFunctionHandle", fnHandle, @protocol(MTLFunctionHandle), "MTLFunctionHandleSPI", {"_MTLFunctionHandle"}},
        {"NAMDirectRenderPipeline", rendPipe, @protocol(MTLRenderPipelineState), "MTLRenderPipelineStateSPI", {"_MTLAllocation", "_MTLRenderPipelineState"}},
        {"NAMDirectComputePipeline", compPipe, @protocol(MTLComputePipelineState), "MTLComputePipelineStateSPI", {"_MTLAllocation", "_MTLComputePipelineState"}},
        {"NAMDirectDepthStencil", ds, @protocol(MTLDepthStencilState), "MTLDepthStencilStateSPI", {"_MTLDepthStencilState"}},
        {"NAMDirectSampler", sampler, @protocol(MTLSamplerState), "MTLSamplerStateSPI", {"_MTLSamplerState"}},
        {"NAMDirectSharedEvent", sharedEvent, @protocol(MTLSharedEvent), "MTLSharedEventSPI", {"_MTLSharedEvent"}},
        {"NAMDirectFence", fence, @protocol(MTLFence), "MTLFenceSPI", {"_MTLFence", "MTLIOAccelFence"}},
        {"NAMDirectRateMap", rateMap, @protocol(MTLRasterizationRateMap), "MTLRasterizationRateMapSPI", {"_MTLRasterizationRateMap"}},
        {"NAMDirectBinaryArchive", archive, @protocol(MTLBinaryArchive), "MTLBinaryArchiveSPI", {"_MTLBinaryArchive"}},
        {"NAMDirectArgumentEncoder", argEnc, @protocol(MTLArgumentEncoder), "MTLArgumentEncoderSPI", {"_MTLIndirectArgumentEncoder", "MTLIOAccelIndirectArgumentEncoder"}},
        {"NAMDirectIndirectCommandBuffer", icbComp, @protocol(MTLIndirectCommandBuffer), "MTLIndirectCommandBufferSPI", {"_MTLAllocation", "_MTLResource", "MTLIOAccelResource", "MTLIOAccelIndirectCommandBuffer"}},
        {"NAMDirectIndirectComputeCommand", icbCompCmd, @protocol(MTLIndirectComputeCommand), "MTLIndirectComputeCommandSPI", {"_MTLIndirectComputeCommand", "MTLIOAccelIndirectComputeCommand"}},
        {"NAMDirectIndirectRenderCommand", icbRendCmd, @protocol(MTLIndirectRenderCommand), "MTLIndirectRenderCommandSPI", {"_MTLIndirectRenderCommand", "MTLIOAccelIndirectRenderCommand"}},
        {"NAMDirectAccelerationStructure", accelStruct, @protocol(MTLAccelerationStructure), "MTLAccelerationStructureSPI", {"_MTLAllocation", "_MTLResource", "MTLIOAccelResource", "MTLIOAccelAccelerationStructure"}},
        {"NAMDirectVisibleTable", visTable, @protocol(MTLVisibleFunctionTable), "MTLVisibleFunctionTableSPI", {"_MTLAllocation", "_MTLResource", "MTLIOAccelResource", "MTLIOAccelVisibleFunctionTable"}},
        {"NAMDirectIntersectionTable", intTable, @protocol(MTLIntersectionFunctionTable), "MTLIntersectionFunctionTableSPI", {"_MTLAllocation", "_MTLResource", "MTLIOAccelResource", "MTLIOAccelIntersectionFunctionTable"}},
        {"NAMDirectCounterSet", counterSet, @protocol(MTLCounterSet), nullptr, {}},
        {"NAMDirectCounter", counter, @protocol(MTLCounter), nullptr, {}},
        {"NAMDirectSamples", samples, @protocol(MTLCounterSampleBuffer), nullptr, {}},
        {"NAMDirectEncoderInfo", encoderInfo, @protocol(MTLCommandBufferEncoderInfo), nullptr, {"_MTLCommandBufferEncoderInfo"}},
    };
    if (resSet)
        targets.push_back({"NAMDirectResidencySet", resSet, objc_getProtocol("MTLResidencySet"), "MTLResidencySetSPI", {}});
    if (counterHeap)
        targets.push_back({"NAMDirectCounterHeap", counterHeap, objc_getProtocol("MTL4CounterHeap"), "MTL4CounterHeapGGDSPI", {"_MTL4CounterHeap"}});
    if (@available(macOS 26.0, *)) {
        // Each live, also the encoders: a selector is answered whether or not the call is allowed now.
        id<MTL4CommandBuffer> cb4 = [device newCommandBuffer];
        id<MTL4CommandAllocator> allocator4 = [device newCommandAllocator];
        [cb4 beginCommandBufferWithAllocator:allocator4];
        id<MTL4ComputeCommandEncoder> comp4 = [cb4 computeCommandEncoder];
        [comp4 endEncoding];
        auto* pass4 = [MTL4RenderPassDescriptor new];
        pass4.colorAttachments[0].texture = tex;
        id<MTL4RenderCommandEncoder> rend4 = [cb4 renderCommandEncoderWithDescriptor:pass4];
        [rend4 endEncoding];
        [cb4 endCommandBuffer];
        id<MTL4ArgumentTable> table4 = [device newArgumentTableWithDescriptor:[MTL4ArgumentTableDescriptor new] error:&error];
        id<MTL4Compiler> compiler4 = [device newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&error];
        id<MTL4CompilerTask> task4 = [compiler4 newLibraryWithDescriptor:[MTL4LibraryDescriptor new]
                                                       completionHandler:^(id<MTLLibrary>, NSError*) {}];
        [task4 waitUntilCompleted];
        id<MTL4CommandQueue> queue4 = [device newMTL4CommandQueue];
        require(comp4 && rend4 && table4 && task4 && queue4, "protocol-selectors: create the Metal 4 objects");
        targets.insert(targets.end(), {
            {"NAMDirect4Queue", queue4, @protocol(MTL4CommandQueue), "MTL4CommandQueueSPI", {"_MTL4CommandQueue"}},
            {"NAMDirect4CommandBuffer", cb4, @protocol(MTL4CommandBuffer), "MTL4CommandBufferSPI", {"_MTL4CommandBuffer"}},
            {"NAMDirect4Allocator", allocator4, @protocol(MTL4CommandAllocator), "MTL4CommandAllocatorSPI", {"_MTL4CommandAllocator"}},
            {"NAMDirect4ArgumentTable", table4, @protocol(MTL4ArgumentTable), "MTL4ArgumentTableSPI", {"_MTL4ArgumentTable"}},
            {"NAMDirect4ComputeEncoder", comp4, @protocol(MTL4ComputeCommandEncoder), "MTL4ComputeCommandEncoderSPI",
             {"_MTL4CommandEncoder", "_MTL4ComputeCommandEncoder"}},
            {"NAMDirect4RenderEncoder", rend4, @protocol(MTL4RenderCommandEncoder), "MTL4RenderCommandEncoderSPI",
             {"_MTL4CommandEncoder", "_MTL4RenderCommandEncoder"}},
            {"NAMDirect4Compiler", compiler4, @protocol(MTL4Compiler), "MTL4CompilerSPI", {"_MTL4Compiler"}},
            {"NAMDirect4CompilerTask", task4, @protocol(MTL4CompilerTask), "MTL4CompilerTaskSPI", {"_MTL4CompilerTask"}},
        });
    }

    size_t totalSelectors = 0;
    size_t directResponds = 0;
    size_t forwarded = 0;
    size_t unanswered = 0;
    for (const auto& t : targets) {
        std::set<std::string> selectors;
        collectProtocol(t.pubProto, selectors);
        if (t.spiName)
            collectProtocol(objc_getProtocol(t.spiName), selectors);
        for (const char* ac : t.appleClasses)
            collectAppleClass(ac, selectors);
        for (const auto& name : selectors) {
            SEL sel = sel_registerName(name.c_str());
            ++totalSelectors;
            if ([t.obj respondsToSelector:sel]) {
                ++directResponds;
            } else if ([t.obj methodSignatureForSelector:sel] != nil) {
                ++forwarded;
            } else {
                ++unanswered;
                fprintf(stderr, "UNANSWERED selector: class=%s (%s) selector=%s\n",
                        t.label, object_getClassName(t.obj), name.c_str());
            }
        }
    }
    require(unanswered == 0, "one or more Metal protocol/SPI/runtime selectors are not answered");

    // Explicitly verify direct implementation (respondsToSelector: == YES) for Weather's crash selectors
    // and all 37 apptour-s72-1612 / owner-check-s7* observed missing selectors.
    const char* directCmdBuf[] = {
        "__waitUntilCompletedAsync:",
        "__waitUntilScheduledAsync:",
    };
    for (const char* s : directCmdBuf)
        require([cb respondsToSelector:sel_registerName(s)], s);

    const char* directDevice[] = {
        "newRenderPipelineStateWithDescriptor:options:completionHandler:",
        "newComputePipelineStateWithFunction:completionHandler:",
        "newComputePipelineStateWithFunction:options:completionHandler:",
        "newComputePipelineStateWithDescriptor:options:completionHandler:",
        "maxViewportCount",
        "maxComputeBuffers",
        "maxConstantBufferArguments",
        "maxTextureBufferWidth",
        "maxTotalComputeThreadsPerThreadgroup",
        "supportsASTCTextureCompression",
        "supportsBaseVertexInstanceDrawing",
        "supportsDepthClipMode",
        "supportsLayeredRendering",
        "supportsMSAADepthResolve",
        "supportsMSAAStencilResolve",
        "supportsMeshShaders",
        "supportsNonUniformThreadgroupSize",
        "supportsProgrammableBlending",
        "supportsReadWriteTextureCubeArguments",
        "supportsTessellation",
        "supportsTextureCubeArray",
        "supportsTextureSwizzle",
        "supports32bpcMSAATextures",
        "supportsArgumentBuffersTier2",
        "supportsBlackOrWhiteSamplerBorderColors",
        "supportsCustomBorderColor",
        "supportsForceSeamsOnCubemaps",
        "supportsMirrorClampToEdgeSamplerMode",
        "supportsPrimitiveType:",
        "supportsQueryTextureLOD",
        "supportsSamplerAddressModeClampToHalfBorder",
        "supportsShaderBarycentricCoordinates",
        "supportsSIMDGroupMatrix",
        "supportsTexture2DMultisampleArray",
        "supportsUnalignedVertexFetch",
        "supportsFeatureSet:",
        "deviceSupportsFeatureSet:",
        "deviceOrFeatureProfileSupportsFeatureSet:",
        "allowLibrariesFromOtherPlatforms",
        "supportsBinaryArchives",
    };
    for (const char* s : directDevice)
        require([device respondsToSelector:sel_registerName(s)], s);

    const char* directRenderEnc[] = {
        "setViewports:count:",
        "setScissorRects:count:",
        "setVertexAmplificationCount:viewMappings:",
    };
    for (const char* s : directRenderEnc)
        require([rendEnc respondsToSelector:sel_registerName(s)], s);

    // Verify safe forwarding executes representative unimplemented SPI selectors twice each without throwing
    // NSInvalidArgumentException and returns zero/nil cleanly.
    @try {
        for (int pass = 0; pass < 2; ++pass) {
            require(((id (*)(id, SEL))objc_msgSend)(queue, sel_registerName("availableCountersAndDict")) == nil,
                    "forwarded queue SPI returns nil");
            require(((id (*)(id, SEL))objc_msgSend)(cb, sel_registerName("debugCommandEncoder")) == nil,
                    "forwarded command buffer SPI returns nil");
            ((void (*)(id, SEL, float))objc_msgSend)(rendEnc, sel_registerName("setPointSize:"), 4.0f);
            require(((NSUInteger (*)(id, SEL))objc_msgSend)(buf, sel_registerName("resourceIndex")) == 0,
                    "forwarded buffer SPI returns 0");
            require(((id (*)(id, SEL))objc_msgSend)(rendPipe, sel_registerName("newVertexShaderDebugInfo")) == nil,
                    "forwarded render pipeline SPI returns nil");
            ((void (*)(id, SEL, NSUInteger, NSUInteger))objc_msgSend)(
                icbRendCmd, sel_registerName("setObjectThreadgroupMemoryLength:atIndex:"), 64, 0);
        }
    } @catch (NSException* ex) {
        fprintf(stderr, "FAIL: safe forwarding raised exception %s: %s\n",
                ex.name.UTF8String, ex.reason.UTF8String);
        require(false, "safe forwarding must never raise unrecognized selector");
    }

    // Negative control: bogus non-Metal selectors must still return nil from methodSignatureForSelector:.
    const SEL bogus = sel_registerName("pianoProtocolTestUnknownSelector");
    for (id obj : {id(device), id(cb), id(rendEnc), id(counter), id(encoderInfo), id(icbRendCmd)})
        require([(NSObject*)obj methodSignatureForSelector:bogus] == nil,
                "bogus non-Metal selector must not receive a fabricated signature");

    printf("PASS protocol-selectors: classes=%zu selectors=%zu direct=%zu forwarded=%zu unanswered=%zu\n",
           targets.size(), totalSelectors, directResponds, forwarded, unanswered);
}

void missingSelectorSubclassCase(id<MTLDevice> device)
{
    Class directClass = object_getClass(device);
    NSObject* observed = (NSObject*)device;
    NSObject* observer = [NSObject new];
    [observed addObserver:observer forKeyPath:@"label" options:0 context:nullptr];
    @try {
        require(class_getSuperclass(object_getClass(device)) == directClass,
                "KVO did not subclass the Direct device");
        const SEL fallbackSelector = sel_registerName("bufferRobustnessSupport");
        objc_super superInfo{device, class_getSuperclass(directClass)};
        auto superCall = reinterpret_cast<NSUInteger(*)(objc_super*,SEL)>(objc_msgSendSuper);
        // Bound a regression to the original trampoline's self-tail-call loop.
        alarm(10);
        const NSUInteger expected = superCall(&superInfo, fallbackSelector);
        const NSUInteger actual = ((NSUInteger (*)(id, SEL))objc_msgSend)(device, fallbackSelector);
        alarm(0);
        require(actual == expected, "inherited trampoline changed the superclass result");
    } @finally {
        [observed removeObserver:observer forKeyPath:@"label"];
    }
}

void missingCommandSelectorCase(id<MTLDevice> device, bool real)
{
    Class base = class_getSuperclass(object_getClass(device));
    require(base == (real ? objc_getClass("_MTLDevice") : NSObject.class),
            "missing-command test opened the wrong device base");
    id<MTLBuffer> buffer = [device newBufferWithLength:4096 options:shared];
    require(buffer && buffer.contents, "allocate missing-command test buffer");
    memset(buffer.contents, 0x5a, buffer.length);
    for (auto format : {MTLPixelFormatRG8Unorm, MTLPixelFormatBGRA8Unorm}) {
        auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
            width:17 height:2 mipmapped:NO];
        desc.storageMode = MTLStorageModeShared;
        const NSUInteger pitch = [(id)device requiredLinearTextureBytesPerRowForDescriptor:desc];
        require(pitch == (format == MTLPixelFormatRG8Unorm ? 64 : 128), "incorrect linear SPI pitch");
        id<MTLTexture> texture = [(id)buffer newLinearTextureWithDescriptor:desc offset:64
            bytesPerRow:pitch bytesPerImage:2 * pitch];
        require(texture && texture.buffer == buffer && texture.bufferOffset == 64 && texture.bufferBytesPerRow == pitch,
                "linear SPI did not retain the requested buffer, offset and pitch");
    }
    const auto before = readStats();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    for (bool onEncoder : {true, false}) {
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [command blitCommandEncoder];
        require(command && encoder, "create missing-command test encoder");
        require([(id)command protectionOptions] == 0, "initial protection tag was nonzero");
        [(id)command setProtectionOptions:3];
        require([(id)command protectionOptions] == 3, "protection SPI did not round-trip its tag");
        [encoder fillBuffer:buffer range:NSMakeRange(0, buffer.length) value:0x23];
        if (!onEncoder)
            [encoder endEncoding];

        id<NAMHostMissingSelector> target = onEncoder ? (id)encoder : (id)command;
        require(class_addProtocol(object_getClass(target), @protocol(NAMHostMissingSelector)),
                "attach the test protocol to the Direct class");
        for (unsigned i = 0; i < 2; ++i)
            require([target pianoMissingCommandValue] == 0 && !command.error,
                    "an informational probe failed the command buffer");
        [target pianoMissingDebugMarker:@"first marker"];
        [target pianoMissingDebugMarker:@"second marker"];
        require(!command.error, "missing debug marker failed recording");
        if (onEncoder)
            [encoder endEncoding];

        __block unsigned completions = 0;
        [command addCompletedHandler:^(id<MTLCommandBuffer>) { ++completions; }];
        [command commit];
        [command waitUntilCompleted];
        require(command.status == MTLCommandBufferStatusCompleted && !command.error && completions == 1,
                "command with a missing marker did not complete once without error");
    }
    const auto after = readStats();
    require(after.compute == before.compute && after.renders == before.renders && after.blits == before.blits + 2 &&
            static_cast<const uint8_t*>(buffer.contents)[0] == 0x23,
            "missing marker changed the recorded blits or their destination");
}

void drawableCase(id<MTLDevice> device)
{
    require([(id)device maxTextureWidth2D] == 16384 && [(id)device maxTextureHeight2D] == 16384,
            "Direct device did not report its 2D texture limits");
    CAMetalLayer* layer = [CAMetalLayer layer];
    layer.device = device;
    layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
    layer.drawableSize = CGSizeMake(2048, 1280);
    id<CAMetalDrawable> drawable = [layer nextDrawable];
    require(drawable != nil && drawable.texture.width == 2048 && drawable.texture.height == 1280,
            "QuartzCore did not allocate a 2048x1280 Direct drawable");
    puts("CAMetalLayer nil_drawable=0, texture=2048x1280, device limit=16384x16384");
}

void largeBufferCase(id<MTLDevice> device)
{
    constexpr size_t length = 573734912;
    require(device.maxBufferLength == (UINT64_C(1) << 30), "Direct did not expose the queried 1 GiB limit");
    void* memory = mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    require(memory != MAP_FAILED, "map Feature Matching's no-copy range");
    __block bool released = false;
    @autoreleasepool {
        id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:memory length:length
            options:shared deallocator:^(void* pointer, NSUInteger bytes) {
                munmap(pointer, bytes);
                released = true;
            }];
        if (!buffer)
            munmap(memory, length);
        require(buffer && buffer.length == length && buffer.contents == memory,
                "Direct rejected Feature Matching's no-copy range");
    }
    require(released, "Direct did not release the imported range");
    printf("Imported and released %zu no-copy bytes from the queried 1 GiB limit\n", length);
}

template<class Fn> Fn symbol(const char* name)
{
    auto address = dlsym(RTLD_DEFAULT, name);
    require(address != nullptr, name);
    return reinterpret_cast<Fn>(address);
}

void finish(id<MTLCommandBuffer> commands)
{
    [commands commit];
    [commands waitUntilCompleted];
    require(commands.status == MTLCommandBufferStatusCompleted,
            commands.error.localizedDescription.UTF8String ?: "command buffer did not complete");
}

id<MTLLibrary> library(id<MTLDevice> device, const char* path)
{
    NSError* error = nil;
    auto result = [device newLibraryWithURL:[NSURL fileURLWithPath:@(path)] error:&error];
    require(result != nil, error.localizedDescription.UTF8String ?: "load metallib");
    return result;
}

// Execute the singleton builder passes on Apple Metal with the decoded Direct
// buffers. The mock validates the resulting A830 tree when the trace is submitted.
static id<MTLCommandQueue> referenceQueue;
static std::array<id<MTLComputePipelineState>, 5> referencePasses;
static unsigned passIndex;
static uint64_t expectedRoot;
static void completeBvh(const detail::MockDispatch& dispatch)
{
    @autoreleasepool {
        if (passIndex == referencePasses.size()) {
            require(dispatch.acceleration_structures[7] == expectedRoot, "missing Direct TLAS root");
            ++passIndex;
            return;
        }
        require(passIndex < referencePasses.size() && dispatch.local[0] == 64 &&
                dispatch.groups[0] == 1, "unexpected singleton builder dispatch");
        auto command = [referenceQueue commandBuffer];
        auto encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:referencePasses[passIndex++]];
        std::array<id<MTLBuffer>, 6> buffers{};
        for (unsigned i = 0; i < buffers.size(); ++i) {
            const auto bytes = dispatch.arguments[i].bytes;
            if (bytes.empty())
                continue;
            buffers[i] = [referenceQueue.device newBufferWithBytes:bytes.data() length:bytes.size() options:shared];
            require(buffers[i], "Apple BVH reference allocation");
            [encoder setBuffer:buffers[i] offset:0 atIndex:i];
        }
        [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [encoder endEncoding];
        finish(command);
        for (unsigned i : {0u, 1u}) {
            const auto bytes = dispatch.arguments[i].bytes;
            if (!bytes.empty())
                std::memcpy(bytes.data(), buffers[i].contents, bytes.size());
        }
    }
}

void rayTracingCase(id<MTLDevice> device, NSString* bundle, NSString* fixtures, bool fuse)
{
    require(device.supportsRaytracing == fuse && !device.supportsRaytracingFromRender, "Direct RT capability");
    auto commands = [[device newCommandQueue] commandBuffer];
    auto encoder = [commands accelerationStructureCommandEncoder];
    if (!fuse) {
        require(!encoder && ![device newAccelerationStructureWithSize:256], "RT exposed without fuse");
        finish(commands);
        return;
    }
    require(encoder, "missing acceleration encoder");
    auto apple = MTLCreateSystemDefaultDevice();
    referenceQueue = [apple newCommandQueue];
    auto kernels = library(apple, [bundle stringByAppendingPathComponent:@"Contents/Resources/gpu_bvh.metallib"].fileSystemRepresentation);
    NSArray* names = @[@"bvh_encode_geometry", @"bvh_header", @"bvh_instance_bounds", @"bvh_encode_instances", @"bvh_header"];
    for (unsigned i = 0; i < referencePasses.size(); ++i) {
        auto fn = [kernels newFunctionWithName:names[i]];
        referencePasses[i] = [apple newComputePipelineStateWithFunction:fn error:nil];
        require(referencePasses[i], "Apple BVH reference pipeline");
    }
    auto callback = symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion");
    callback(completeBvh);
    const float vertices[] = {0,0,0, 1,0,0, 0,1,0};
    auto tri = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    tri.vertexBuffer = [device newBufferWithBytes:vertices length:sizeof(vertices) options:shared];
    tri.vertexStride = 12;
    tri.triangleCount = 1;
    tri.opaque = YES;
    auto mesh = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    mesh.geometryDescriptors = @[tri];
    auto blas = [device newAccelerationStructureWithDescriptor:mesh];
    require(blas && blas.size == 256, "Direct BLAS size");
    // Exercise Direct's implicit scratch extension to the nonnull SDK method.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnonnull"
    [encoder buildAccelerationStructure:blas descriptor:mesh scratchBuffer:nil scratchBufferOffset:0];
#pragma clang diagnostic pop
    MTLAccelerationStructureInstanceDescriptor instance{};
    for (unsigned i = 0; i < 3; ++i)
        instance.transformationMatrix.columns[i].elements[i] = 1;
    instance.mask = 255;
    auto scene = [MTLInstanceAccelerationStructureDescriptor descriptor];
    scene.instancedAccelerationStructures = @[blas];
    scene.instanceDescriptorBuffer = [device newBufferWithBytes:&instance length:sizeof(instance) options:shared];
    scene.instanceCount = 1;
    auto sizes = [device accelerationStructureSizesWithDescriptor:scene];
    // Force separate BLAS and TLAS heaps so the mock needs both residency IBs.
    auto tlas = [device newAccelerationStructureWithSize:16 * 1024 * 1024];
    auto scratch = [device newBufferWithLength:sizes.buildScratchBufferSize + 256 options:shared];
    require(tlas && sizes.accelerationStructureSize == 512 && scratch, "Direct TLAS storage");
    expectedRoot = tlas.gpuResourceID._impl;
    [encoder buildAccelerationStructure:tlas descriptor:scene scratchBuffer:scratch scratchBufferOffset:256];
    [encoder endEncoding];
    auto shaders = library(device, [fixtures stringByAppendingPathComponent:@"intersector.metallib"].fileSystemRepresentation);
    auto fn = [shaders newFunctionWithName:@"trace_instanced"];
    NSError* error = nil;
    auto pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
    require(pipeline, error.localizedDescription.UTF8String ?: "Direct ray query pipeline");
    auto encodeRay = [&](id<MTLCommandBuffer> work) {
        auto trace = [work computeCommandEncoder];
        [trace setComputePipelineState:pipeline];
        [trace setBuffer:[device newBufferWithLength:36 * 64 options:shared] offset:0 atIndex:0];
        [trace setBuffer:[device newBufferWithLength:40 * 64 options:shared] offset:0 atIndex:1];
        [trace setAccelerationStructure:tlas atBufferIndex:7];
        [trace dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [trace endEncoding];
    };
    encodeRay(commands);
    finish(commands);
    callback(nullptr);
    auto stats = readStats();
    require(passIndex == 6 && stats.compute == 3 && stats.retired == 3, "Direct build and trace order");
    // A new encoded build cannot use the old valid header as proof of
    // completion. Leave it uncommitted and try to trace from another queue.
    auto pending = [[device newCommandQueue] commandBuffer];
    auto rebuild = [pending accelerationStructureCommandEncoder];
    [rebuild buildAccelerationStructure:tlas descriptor:scene scratchBuffer:scratch scratchBufferOffset:256];
    [rebuild endEncoding];
    require(!pending.error, "record a pending Direct TLAS rebuild");
    auto early = [[device newCommandQueue] commandBuffer];
    encodeRay(early);
    [early commit];
    [early waitUntilCompleted];
    require(early.status == MTLCommandBufferStatusError && readStats().compute == stats.compute,
            "trace consumed a TLAS before its rebuild fence");
    passIndex = 2;
    callback(completeBvh);
    finish(pending);
    callback(nullptr);
    require(passIndex == referencePasses.size() && pending.GPUStartTime > pending.kernelStartTime &&
            pending.GPUEndTime > pending.GPUStartTime && readStats().retired == stats.retired + 1,
            "build-only command did not publish GPU timestamps");
    // Stage-boundary samples of an acceleration-structure pass (W-157): the start and end indices
    // bracket the build's GPU work, inside the sampleTimestamps window.
    {
        id<MTLCounterSet> timestamps = nil;
        for (id<MTLCounterSet> set in device.counterSets)
            if ([set.name isEqualToString:MTLCommonCounterSetTimestamp])
                timestamps = set;
        auto* sampleDescriptor = [MTLCounterSampleBufferDescriptor new];
        sampleDescriptor.counterSet = timestamps;
        sampleDescriptor.sampleCount = 2;
        sampleDescriptor.storageMode = MTLStorageModeShared;
        auto samples = [device newCounterSampleBufferWithDescriptor:sampleDescriptor error:nil];
        auto again = [device newAccelerationStructureWithDescriptor:mesh];
        require(samples && again,
                "Direct sampled BLAS resources");
        auto* pass = [MTLAccelerationStructurePassDescriptor accelerationStructurePassDescriptor];
        pass.sampleBufferAttachments[0].sampleBuffer = samples;
        pass.sampleBufferAttachments[0].startOfEncoderSampleIndex = 0;
        pass.sampleBufferAttachments[0].endOfEncoderSampleIndex = 1;
        MTLTimestamp cpu0 = 0, gpu0 = 0, cpu1 = 0, gpu1 = 0;
        [device sampleTimestamps:&cpu0 gpuTimestamp:&gpu0];
        passIndex = 0;
        callback(completeBvh);
        auto sampled = [[device newCommandQueue] commandBuffer];
        auto build = [sampled accelerationStructureCommandEncoderWithDescriptor:pass];
        require(build != nil, "Direct sampled acceleration encoder");
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnonnull"
        [build buildAccelerationStructure:again descriptor:mesh scratchBuffer:nil scratchBufferOffset:0];
#pragma clang diagnostic pop
        [build endEncoding];
        finish(sampled);
        callback(nullptr);
        [device sampleTimestamps:&cpu1 gpuTimestamp:&gpu1];
        NSData* data = [samples resolveCounterRange:NSMakeRange(0, 2)];
        std::array<uint64_t, 2> t{};
        require(data.length == sizeof(t), "Direct sampled BLAS resolve");
        std::memcpy(t.data(), data.bytes, sizeof(t));
        require(passIndex == 2 && t[0] && t[0] != MTLCounterErrorValue && t[1] != MTLCounterErrorValue &&
                t[0] < t[1] && t[0] >= gpu0 && t[1] <= gpu1, "Direct acceleration-structure pass samples bracket its build");
    }
    puts("Apple-executed Direct BLAS/TLAS, validated root at slot 7, three retired fences, pending rebuild protected, sampled BLAS pass");
}

struct PixelSurface {
    PixelSurface(unsigned w, unsigned h, bool half)
        : PixelSurface(w, h, half ? present::kFourccRgba16f : present::kFourccBgra8, half ? 8 : 4) {}
    PixelSurface(unsigned w, unsigned h, uint32_t code, unsigned pixel, bool writeCombined = false)
    {
        NSMutableDictionary* properties = [@{
            (__bridge NSString*)kIOSurfaceWidth: @(w),
            (__bridge NSString*)kIOSurfaceHeight: @(h),
            (__bridge NSString*)kIOSurfacePixelFormat: @(code),
            (__bridge NSString*)kIOSurfaceBytesPerElement: @(pixel),
            (__bridge NSString*)kIOSurfaceBytesPerRow: @((w * pixel + 63) & ~63u),
        } mutableCopy];
        if (writeCombined)
            properties[(__bridge NSString*)kIOSurfaceCacheMode] = @(kIOSurfaceMapWriteCombineCache);
        surface = IOSurfaceCreate((__bridge CFDictionaryRef)properties);
        require(surface && IOSurfaceGetBaseAddress(surface), "allocate IOSurface");
    }
    ~PixelSurface() { CFRelease(surface); }
    PixelSurface(const PixelSurface&) = delete;
    IOSurfaceRef surface = nullptr;
};

struct Vertex { float xyzw[4], uv[2]; };
const std::array vertices{
    Vertex{{-.8f,-.8f,.2f,1}, {0,0}},
    Vertex{{ .8f,-.8f,.2f,1}, {1,0}},
    Vertex{{ .8f, .8f,.2f,1}, {1,1}},
};
const std::array<uint16_t, 3> indices{0, 1, 2};

id<MTLRenderPipelineState> renderPipeline(id<MTLDevice> device, id<MTLLibrary> shaders,
                                         MTLPixelFormat format, bool mesh, bool msaa, bool textured,
                                         MTLPixelFormat stencil = MTLPixelFormatInvalid,
                                         MTLColorWriteMask colorMask = MTLColorWriteMaskAll)
{
    auto* descriptor = [MTLRenderPipelineDescriptor new];
    descriptor.vertexFunction = [shaders newFunctionWithName:textured ? @"quad_vs" : @"mesh_vs"];
    descriptor.fragmentFunction = [shaders newFunctionWithName:msaa ? @"msaa_fs" :
        format == MTLPixelFormatRGBA16Float ? @"hdr_fs" : textured ? @"textured_fs" : @"flat_fs"];
    descriptor.rasterSampleCount = msaa ? 4 : 1;
    descriptor.depthAttachmentPixelFormat = !mesh ? MTLPixelFormatInvalid :
        stencil == MTLPixelFormatDepth32Float_Stencil8 ? stencil : MTLPixelFormatDepth32Float;
    descriptor.stencilAttachmentPixelFormat = stencil;
    descriptor.colorAttachments[0].pixelFormat = format;
    descriptor.colorAttachments[0].writeMask = colorMask;
    if (textured) {
        auto* color = descriptor.colorAttachments[0];
        color.blendingEnabled = YES;
        color.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
        color.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    }
    auto* vertex = [MTLVertexDescriptor new];
    vertex.attributes[0].format = MTLVertexFormatFloat4;
    vertex.attributes[3].format = MTLVertexFormatFloat2;
    vertex.attributes[3].offset = 16;
    vertex.layouts[0].stride = sizeof(Vertex);
    descriptor.vertexDescriptor = vertex;
    NSError* error = nil;
    auto result = [device newRenderPipelineStateWithDescriptor:descriptor error:&error];
    require(result != nil, error.localizedDescription.UTF8String ?: "create graphics pipeline");
    return result;
}

// IOSurface use count follows GPU work, as with Apple's drivers: an import alone never marks the surface in use (surface
// pools recycle only idle surfaces), a committed command buffer that references it marks it in use until it retires,
// and 1000 import/use/release cycles leave no retain or use count behind.
void iosurfaceUseCountCase(id<MTLDevice> device)
{
    auto makeSurface = [](int w, int h) {
        NSDictionary* properties = @{(id)kIOSurfaceWidth: @(w), (id)kIOSurfaceHeight: @(h), (id)kIOSurfaceBytesPerElement: @4,
                                     (id)kIOSurfacePixelFormat: @((OSType)'BGRA')};
        return IOSurfaceCreate((__bridge CFDictionaryRef)properties);
    };
    id<MTLCommandQueue> queue = [device newCommandQueue];
    auto readBack = [&](id<MTLCommandBuffer> commands, id<MTLTexture> texture, id<MTLBuffer> out) {
        id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
        [blit copyFromTexture:texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(texture.width, texture.height, 1) toBuffer:out destinationOffset:0
       destinationBytesPerRow:texture.width * 4 destinationBytesPerImage:texture.width * texture.height * 4];
        [blit endEncoding];
    };
    auto descriptor = [](int w, int h) {
        auto* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:w height:h mipmapped:NO];
        d.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        d.storageMode = MTLStorageModeShared;
        return d;
    };
    IOSurfaceRef surface = makeSurface(64, 64);
    require(surface, "ios-usecount IOSurfaceCreate");
    @autoreleasepool {
        id<MTLTexture> texture = [device newTextureWithDescriptor:descriptor(64, 64) iosurface:surface plane:0];
        require(texture != nil, "ios-usecount import");
        require(!IOSurfaceIsInUse(surface) && IOSurfaceGetUseCount(surface) == 0, "an IOSurface import alone marked the surface in use");
        id<MTLSharedEvent> gate = [device newSharedEvent];
        id<MTLBuffer> out = [device newBufferWithLength:64 * 64 * 4 options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        [commands encodeWaitForEvent:gate value:1];
        readBack(commands, texture, out);
        require(!IOSurfaceIsInUse(surface), "encoding marked the IOSurface in use before commit");
        [commands commit];
        require(IOSurfaceIsInUse(surface) && IOSurfaceGetUseCount(surface) == 1,
                "a committed command buffer did not mark its IOSurface in use while in flight");
        gate.signaledValue = 1;
        [commands waitUntilCompleted];
        require(commands.status == MTLCommandBufferStatusCompleted, "ios-usecount command buffer failed");
        require(!IOSurfaceIsInUse(surface) && IOSurfaceGetUseCount(surface) == 0, "a retired command buffer left its IOSurface in use");
        // An uncommitted command buffer never marks the surface and drops its reference with the buffer.
        id<MTLCommandBuffer> abandoned = [queue commandBuffer];
        readBack(abandoned, texture, out);
        require(!IOSurfaceIsInUse(surface), "an uncommitted command buffer marked its IOSurface in use");
    }
    auto settled = [](IOSurfaceRef s) {
        for (int i = 0; i < 200 && CFGetRetainCount(s) != 1; ++i)
            usleep(5000);
        return CFGetRetainCount(s) == 1 && IOSurfaceGetUseCount(s) == 0 && !IOSurfaceIsInUse(s);
    };
    require(settled(surface), "ios-usecount: the import or command buffer leaked an IOSurface retain or use count");
    CFRelease(surface);
    for (int i = 0; i < 1000; ++i) {
        IOSurfaceRef s = makeSurface(32, 32);
        require(s, "ios-usecount churn IOSurfaceCreate");
        @autoreleasepool {
            id<MTLTexture> texture = [device newTextureWithDescriptor:descriptor(32, 32) iosurface:s plane:0];
            require(texture != nil, "ios-usecount churn import");
            id<MTLBuffer> out = [device newBufferWithLength:32 * 32 * 4 options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> commands = [queue commandBuffer];
            readBack(commands, texture, out);
            [commands commit];
            [commands waitUntilCompleted];
            require(commands.status == MTLCommandBufferStatusCompleted, "ios-usecount churn command buffer failed");
        }
        require(settled(s), "ios-usecount churn leaked an IOSurface retain or use count");
        CFRelease(s);
    }
    puts("ios-usecount: in use only from commit to retire; 1000 import cycles left no retain or use count");
}

void rbStencilCase(id<MTLDevice> device, id<MTLLibrary> shaders)
{
    const auto textureDesc = [](MTLPixelFormat format, NSUInteger width, NSUInteger height, bool mips = false) {
        auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:width height:height
                                                                   mipmapped:mips];
        desc.storageMode = MTLStorageModePrivate;
        desc.usage = MTLTextureUsageRenderTarget;
        return desc;
    };
    const auto small = [device newTextureWithDescriptor:textureDesc(MTLPixelFormatStencil8, 96, 64)];
    const auto large = [device newTextureWithDescriptor:textureDesc(MTLPixelFormatStencil8, 224, 224)];
    auto* combinedDesc = textureDesc(MTLPixelFormatDepth32Float_Stencil8, 192, 128, true);
    combinedDesc.textureType = MTLTextureType2DArray;
    combinedDesc.arrayLength = 2;
    combinedDesc.usage |= MTLTextureUsagePixelFormatView;
    const auto combined = [device newTextureWithDescriptor:combinedDesc];
    const auto stencilView = [combined newTextureViewWithPixelFormat:MTLPixelFormatX32_Stencil8
        textureType:MTLTextureType2D levels:NSMakeRange(1, 1) slices:NSMakeRange(1, 1)];
    require(small && large && combined && stencilView && stencilView.width == 96 && stencilView.height == 64,
            "allocate RenderBox-sized stencil textures and a split-plane view");

    const auto makeState = [&](MTLCompareFunction compare, MTLStencilOperation op, uint32_t writeMask) {
        auto* face = [MTLStencilDescriptor new];
        face.stencilCompareFunction = compare;
        face.depthStencilPassOperation = op;
        face.readMask = 0xff;
        face.writeMask = writeMask;
        auto* desc = [MTLDepthStencilDescriptor new];
        desc.frontFaceStencil = face;
        desc.backFaceStencil = face;
        auto state = [device newDepthStencilStateWithDescriptor:desc];
        require(state != nil, "create front and back stencil state");
        return state;
    };
    const auto writeState = makeState(MTLCompareFunctionAlways, MTLStencilOperationReplace, 0xff);
    const auto testState = makeState(MTLCompareFunctionEqual, MTLStencilOperationKeep, 0);
    const auto queue = [device newCommandQueue];
    const auto vertex = [device newBufferWithBytes:vertices.data() length:sizeof(vertices) options:shared];
    require(queue && vertex, "allocate stencil draw resources");
    const auto drawPasses = [&](id<MTLTexture> stencil, NSUInteger level, NSUInteger slice, bool depth) {
        const auto width = stencil.width >> level, height = stencil.height >> level;
        const auto target = [device newTextureWithDescriptor:textureDesc(MTLPixelFormatBGRA8Unorm, width, height)];
        require(target != nil, "allocate stencil pass color target");
        const auto mask = renderPipeline(device, shaders, target.pixelFormat, depth, false, false,
                                         stencil.pixelFormat, MTLColorWriteMaskNone);
        const auto fill = renderPipeline(device, shaders, target.pixelFormat, depth, false, false, stencil.pixelFormat);
        for (auto load : {MTLLoadActionClear, MTLLoadActionLoad}) {
            auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
            pass.colorAttachments[0].texture = target;
            pass.colorAttachments[0].loadAction = load;
            pass.colorAttachments[0].storeAction = MTLStoreActionStore;
            pass.stencilAttachment.texture = stencil;
            pass.stencilAttachment.level = level;
            pass.stencilAttachment.slice = slice;
            pass.stencilAttachment.loadAction = load;
            pass.stencilAttachment.storeAction = MTLStoreActionStore;
            pass.stencilAttachment.clearStencil = 0;
            if (depth) {
                pass.depthAttachment.texture = stencil;
                pass.depthAttachment.level = level;
                pass.depthAttachment.slice = slice;
                pass.depthAttachment.loadAction = load;
                pass.depthAttachment.storeAction = MTLStoreActionStore;
                pass.depthAttachment.clearDepth = 1;
            }
            const auto commands = [queue commandBuffer];
            const auto encoder = [commands renderCommandEncoderWithDescriptor:pass];
            require(encoder != nil, commands.error.localizedDescription.UTF8String ?: "create stencil render encoder");
            [encoder setVertexBuffer:vertex offset:0 atIndex:0];
            if (load == MTLLoadActionClear) {
                [encoder setRenderPipelineState:mask];
                [encoder setDepthStencilState:writeState];
                [encoder setStencilReferenceValue:0x5a];
                [encoder setScissorRect:MTLScissorRect{0, 0, width / 2, height}];
                [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            }
            [encoder setRenderPipelineState:fill];
            [encoder setDepthStencilState:testState];
            [encoder setStencilFrontReferenceValue:0x5a backReferenceValue:0xa5];
            [encoder setScissorRect:MTLScissorRect{0, 0, width, height}];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [encoder endEncoding];
            finish(commands);
            require(commands.error == nil, "stencil command buffer reported an error");
        }
    };
    drawPasses(small, 0, 0, false);
    drawPasses(large, 0, 0, false);
    drawPasses(combined, 1, 1, true);
    drawPasses(stencilView, 0, 0, false);

    const auto audit = symbol<void (*)(unsigned*, unsigned*)>("piano_phase3_host_format_audit");
    unsigned beforeThrows, beforeLogs, afterThrows, afterLogs;
    audit(&beforeThrows, &beforeLogs);
    auto* invalidWidth = textureDesc(MTLPixelFormatBGRA8Unorm, 96, 64);
    invalidWidth.width = 0;
    require([device newTextureWithDescriptor:invalidWidth] == nil, "invalid texture width must fail");
    audit(&afterThrows, &afterLogs);
    require(afterThrows == beforeThrows && afterLogs == beforeLogs, "invalid texture width must fail without a throw");
    require([small newTextureViewWithPixelFormat:small.pixelFormat textureType:MTLTextureType2D
              levels:NSMakeRange(0, 0) slices:NSMakeRange(0, 1)] == nil, "invalid texture view must fail");
    audit(&afterThrows, &afterLogs);
    require(afterThrows > beforeThrows && afterLogs == beforeLogs,
            "exception audit sees a caught C++ throw from the texture view without a format log");

    // Metal's YCBCR10_444_1P_PQ (563) has no Direct format entry.
    auto* unsupported = textureDesc(MTLPixelFormat(563), 96, 64);
    auto* heapDesc = [MTLHeapDescriptor new];
    heapDesc.size = 64 * 1024;
    heapDesc.storageMode = MTLStorageModePrivate;
    const auto heap = [device newHeapWithDescriptor:heapDesc];
    require(heap != nil, "allocate heap for the format refusal probe");
    IOSurfaceRef missingSurface = nullptr;
    audit(&beforeThrows, &beforeLogs);
    require([device newTextureWithDescriptor:unsupported] == nil &&
            [device newTextureWithDescriptor:unsupported] == nil &&
            [device newTextureWithDescriptor:unsupported iosurface:missingSurface plane:0] == nil &&
            [vertex newTextureWithDescriptor:unsupported offset:0 bytesPerRow:0] == nil &&
            [heap newTextureWithDescriptor:unsupported] == nil &&
            [(id)device newTextureWithBytesNoCopy:nullptr length:0 descriptor:unsupported deallocator:nil] == nil &&
            [small newTextureViewWithPixelFormat:unsupported.pixelFormat] == nil,
            "unknown format is refused before allocation, storage validation or view creation");
    audit(&afterThrows, &afterLogs);
    require(afterThrows == beforeThrows && afterLogs == beforeLogs + 1,
            "unknown formats emit one os_log error and no C++ throw");
    require(readStats().draws >= 12, "stencil draws reached the engine");
    puts("rb-stencil: 8 command buffers completed and the refusal audit passed");
}

// `inlineConstants` false binds two small buffers where the textured pipeline's other callers pass inline bytes, whose
// slab stands in the aperture after the draw (dm-81 measures that aperture).
void encodeRender(id<MTLDevice> device, id<MTLCommandBuffer> commands, id<MTLLibrary> shaders,
                  id<MTLTexture> target, bool mesh, bool msaa, bool textured, id<MTLTexture> source = nil,
                  bool inlineConstants = true)
{
    auto pipeline = renderPipeline(device, shaders, target.pixelFormat, mesh, msaa, textured);
    auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
    auto* color = pass.colorAttachments[0];
    color.texture = target;
    color.loadAction = MTLLoadActionClear;
    color.storeAction = MTLStoreActionStore;
    color.clearColor = MTLClearColorMake(.2, .4, .6, 1);
    if (msaa) {
        auto* descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:target.pixelFormat
                                    width:target.width height:target.height mipmapped:NO];
        descriptor.textureType = MTLTextureType2DMultisample;
        descriptor.sampleCount = 4;
        descriptor.storageMode = MTLStorageModeMemoryless;
        descriptor.usage = MTLTextureUsageRenderTarget;
        color.texture = [device newTextureWithDescriptor:descriptor];
        require(color.texture != nil, "allocate 4x color texture");
        color.resolveTexture = target;
        color.storeAction = MTLStoreActionMultisampleResolve;
    }
    if (mesh) {
        auto* depth = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                              width:target.width height:target.height mipmapped:NO];
        depth.storageMode = MTLStorageModePrivate;
        depth.usage = MTLTextureUsageRenderTarget;
        pass.depthAttachment.texture = [device newTextureWithDescriptor:depth];
        require(pass.depthAttachment.texture != nil, "allocate depth attachment");
        pass.depthAttachment.loadAction = MTLLoadActionClear;
        pass.depthAttachment.storeAction = MTLStoreActionStore;
        pass.depthAttachment.clearDepth = 1;
    }
    id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:pass];
    require(encoder != nil, commands.error.localizedDescription.UTF8String ?: "create render encoder");
    [encoder setRenderPipelineState:pipeline];
    [encoder setViewport:MTLViewport{0, 0, double(target.width), double(target.height), 0, 1}];
    [encoder setScissorRect:MTLScissorRect{0, 0, target.width, target.height}];
    [encoder setVertexBuffer:[device newBufferWithBytes:vertices.data() length:sizeof(vertices) options:shared] offset:0 atIndex:0];
    if (textured) {
        const std::array<float, 4> offset{}, tint{.2f, .5f, .8f, .5f};
        if (inlineConstants) {
            [encoder setVertexBytes:offset.data() length:sizeof(offset) atIndex:1];
            [encoder setFragmentBytes:tint.data() length:sizeof(tint) atIndex:4];
        } else {
            [encoder setVertexBuffer:[device newBufferWithBytes:offset.data() length:sizeof(offset) options:shared]
                               offset:0 atIndex:1];
            [encoder setFragmentBuffer:[device newBufferWithBytes:tint.data() length:sizeof(tint) options:shared]
                                 offset:0 atIndex:4];
        }
        auto* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:8 height:8 mipmapped:NO];
        d.storageMode = MTLStorageModeShared;
        d.usage = MTLTextureUsageShaderRead;
        auto texture = source ?: [device newTextureWithDescriptor:d];
        auto* s = [MTLSamplerDescriptor new];
        s.minFilter = MTLSamplerMinMagFilterLinear;
        [encoder setFragmentTexture:texture atIndex:0];
        [encoder setFragmentSamplerState:[device newSamplerStateWithDescriptor:s] atIndex:0];
    }
    if (mesh) {
        auto* descriptor = [MTLDepthStencilDescriptor new];
        descriptor.depthCompareFunction = MTLCompareFunctionLess;
        descriptor.depthWriteEnabled = YES;
        [encoder setDepthStencilState:[device newDepthStencilStateWithDescriptor:descriptor]];
        [encoder setCullMode:MTLCullModeBack];
        id<MTLBuffer> indexBuffer = [device newBufferWithBytes:indices.data() length:sizeof(indices) options:shared];
        [encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3 indexType:MTLIndexTypeUInt16
                            indexBuffer:indexBuffer indexBufferOffset:0 instanceCount:4];
    } else {
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    [encoder endEncoding];
}

id<MTLTexture> makeTarget(id<MTLDevice> device, const PixelSurface& surface)
{
    const bool half = IOSurfaceGetPixelFormat(surface.surface) == present::kFourccRgba16f;
    auto* descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:half ? MTLPixelFormatRGBA16Float : MTLPixelFormatBGRA8Unorm
                             width:IOSurfaceGetWidth(surface.surface) height:IOSurfaceGetHeight(surface.surface) mipmapped:NO];
    descriptor.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    descriptor.storageMode = MTLStorageModeShared;
    auto target = [device newTextureWithDescriptor:descriptor iosurface:surface.surface plane:0];
    require(target && target.iosurface == surface.surface, "import and retain the IOSurface Metal view");
    // A live import must not mark the surface in use, or surface pools never recycle it (WindowServer VA exhaustion).
    require(!IOSurfaceIsInUse(surface.surface), "an IOSurface Metal view marked its surface in use");
    auto alias = [device newTextureWithDescriptor:descriptor iosurface:surface.surface plane:0];
    require(alias && ((BOOL (*)(id, SEL, id))objc_msgSend)(target, sel_registerName("doesAliasResource:"), alias),
            "reimported IOSurface plane did not alias");
    return target;
}

void drawImport(id<MTLCommandQueue> queue, id<MTLRenderPipelineState> pipeline, id<MTLBuffer> vertex,
                id<MTLTexture> target)
{
    auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
    auto* color = pass.colorAttachments[0];
    color.texture = target;
    color.loadAction = MTLLoadActionClear;
    color.storeAction = MTLStoreActionStore;
    color.clearColor = MTLClearColorMake(.25, .5, .75, 1);
    auto commands = [queue commandBuffer];
    auto encoder = [commands renderCommandEncoderWithDescriptor:pass];
    require(encoder != nil, commands.error.localizedDescription.UTF8String ?: "create IOSurface draw encoder");
    [encoder setRenderPipelineState:pipeline];
    [encoder setVertexBuffer:vertex offset:0 atIndex:0];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [encoder endEncoding];
    finish(commands);
}

void iosChurnCase(id<MTLDevice> device, id<MTLLibrary> shaders)
{
    auto queue = [device newCommandQueue];
    auto vertex = [device newBufferWithBytes:vertices.data() length:sizeof(vertices) options:shared];
    auto pipeline = renderPipeline(device, shaders, MTLPixelFormatBGRA8Unorm, false, false, false);
    const auto residency = symbol<void (*)(uint64_t*, uint64_t*, uint64_t*)>("piano_render_import_stats");
    const auto churn = [&] (bool checkReuse) {
        @autoreleasepool {
            const PixelSurface surface(3200, 2136, false);
            const auto before = readStats();
            auto target = makeTarget(device, surface); // Also textures the same surface a second time.
            if (checkReuse) {
                const auto live = readStats();
                require(live.boImports == before.boImports + 1 && live.liveImports == before.liveImports + 1,
                        "multiple textures of one IOSurface must share its import");
                require(live.liveImportBytes > before.liveImportBytes, "import bytes did not increase");
                uint64_t imports, bytes, window;
                residency(&imports, &bytes, &window);
                require(imports == live.liveImports && bytes == live.liveImportBytes && window >= bytes,
                        "process import statistics disagree with the live BOs");
            }
            drawImport(queue, pipeline, vertex, target);
        }
    };
    churn(false);
    const auto before = readStats();
    const auto cache = [(id)device directIOSurfaceImportCacheCount];
    uint64_t imports, bytes, window;
    residency(&imports, &bytes, &window);
    require(cache == 0 && imports == 0 && bytes == 0, "warm-up IOSurface import was retained");
    constexpr unsigned rounds = 3, surfaces = 64;
    for (unsigned round = 0; round < rounds; ++round) {
        for (unsigned i = 0; i < surfaces; ++i)
            churn(true);
        const auto done = readStats();
        residency(&imports, &bytes, &window);
        require([(id)device directIOSurfaceImportCacheCount] == cache && done.liveBOs == before.liveBOs &&
                done.liveImports == before.liveImports && imports == before.liveImports &&
                bytes == before.liveImportBytes && done.liveImportBytes == before.liveImportBytes,
                "IOSurface churn did not return the cache and BO residency to baseline");
    }
    const auto done = readStats();
    require(done.draws >= before.draws + rounds * surfaces, "IOSurface churn draws did not reach the engine");
    printf("ios-churn: %u draws, %u imports, live_bos=%llu import_count=%llu import_bytes=%llu cache=%lu\n",
           done.draws - before.draws, done.boImports - before.boImports, (unsigned long long)done.liveBOs,
           (unsigned long long)imports, (unsigned long long)bytes, (unsigned long)cache);
}

void wsCaptureCase(id<MTLDevice> device, id<MTLLibrary> shaders)
{
    const auto audit = symbol<void (*)(unsigned*, unsigned*)>("piano_phase3_host_format_audit");
    require([[(id)device familyName] isEqualToString:@""] && [[(id)device productName] isEqualToString:@""],
            "Direct device family and product names must be empty strings");
    auto queue = [device newCommandQueue];
    auto vertex = [device newBufferWithBytes:vertices.data() length:sizeof(vertices) options:shared];
    auto bgra = renderPipeline(device, shaders, MTLPixelFormatBGRA8Unorm, false, false, false);
    @autoreleasepool {
        auto buffer = [device newBufferWithLength:4096 options:shared];
        auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                       width:1 height:1 mipmapped:NO];
        desc.usage = MTLTextureUsageRenderTarget;
        auto texture = [buffer newTextureWithDescriptor:desc offset:64 bytesPerRow:4];
        require(texture, "allocate one texel inside a shared buffer");
        const auto plane = [(id)texture renderSurface:0 slice:0];
        require(plane.row_pitch == 64 && plane.memory.offset == 64 && plane.memory.length == 4,
                "descriptor padding must not claim the adjacent buffer bytes");
    }
    unsigned beforeThrows, beforeLogs, afterThrows, afterLogs;
    audit(&beforeThrows, &beforeLogs);
    const auto before = readStats();
    for (bool writeCombined : {false, true}) {
        for (bool purgeable : {false, true}) {
            @autoreleasepool {
                const PixelSurface surface(3200, 2136, 'BGRA', 4, writeCombined);
                if (purgeable)
                    require(IOSurfaceSetPurgeable(surface.surface, kIOSurfacePurgeableVolatile, nullptr) == kIOSurfaceSuccess,
                            "mark capture surface volatile");
                auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                          width:3200 height:2136 mipmapped:NO];
                desc.usage = MTLTextureUsage(5);
                const auto options = IOSurfaceGetProtectionOptions(surface.surface);
                [(id)desc setProtectionOptions:options];
                auto texture = [device newTextureWithDescriptor:desc iosurface:surface.surface plane:0];
                require(texture != nil && texture.iosurface == surface.surface, "SkyLight capture texture refused");
                const int pid = getpid() + 1;
                [(id)texture setResponsibleProcess:pid];
                texture.label = @"SkyLight capture";
                require([(id)texture responsibleProcess] == pid && [texture.label isEqualToString:@"SkyLight capture"] &&
                        [(id)texture protectionOptions] == options, "SkyLight texture SPI lost its metadata");
                [(id)texture setProtectionOptions:options ^ 1];
                require([(id)texture protectionOptions] == (options ^ 1), "capture texture protection SPI did not round-trip");
                [(id)texture setProtectionOptions:options];
                if (purgeable)
                    require(IOSurfaceSetPurgeable(surface.surface, kIOSurfacePurgeableNonVolatile, nullptr) == kIOSurfaceSuccess,
                            "restore a live capture surface before rendering");
                drawImport(queue, bgra, vertex, texture);
            }
        }
    }
    struct Format { MTLPixelFormat format; uint32_t code; unsigned bytes; };
    const Format formats[] = {{MTLPixelFormatBGRA8Unorm, 'BGRA', 4}, {MTLPixelFormatBGR10A2Unorm, 'l10r', 4},
        {MTLPixelFormatRGBA16Float, 'RGhA', 8}, {MTLPixelFormatRGBA16Unorm, 'l64r', 8}};
    const std::pair<unsigned, unsigned> sizes[] = {{1,1}, {2,2}, {3,3}, {16,1}, {1,16}, {384,384}, {3200,72}};
    unsigned textures = 0, refusals = 0, draws = 0;
    for (const auto& entry : formats) {
        auto pipeline = entry.format == MTLPixelFormatBGRA8Unorm ? bgra :
            renderPipeline(device, shaders, entry.format, false, false, false);
        const auto alignment = [device minimumLinearTextureAlignmentForPixelFormat:entry.format];
        require(alignment >= 64 && [device minimumTextureBufferAlignmentForPixelFormat:entry.format] == alignment,
                "linear alignment selectors must agree");
        for (auto [width, height] : sizes) {
            @autoreleasepool {
                const PixelSurface surface(width, height, entry.code, entry.bytes);
                const auto pitch = width * entry.bytes;
                auto buffer = [device newBufferWithLength:pitch * height options:shared];
                require(buffer, "allocate tightly packed linear backing");
                for (unsigned usage : {0u, 1u, 4u, 5u}) {
                    auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:entry.format
                                                              width:width height:height mipmapped:NO];
                    desc.usage = MTLTextureUsage(usage);
                    auto ios = [device newTextureWithDescriptor:desc iosurface:surface.surface plane:0];
                    auto linear = [buffer newTextureWithDescriptor:desc offset:0 bytesPerRow:pitch];
                    if (!ios || !linear)
                        fprintf(stderr, "ws-capture matrix format=%lu size=%ux%u usage=%u iosurface=%d linear=%d\n",
                                (unsigned long)entry.format, width, height, usage, ios != nil, linear != nil);
                    textures += 2;
                    refusals += !ios + !linear;
                    if ((usage & MTLTextureUsageRenderTarget) && ios && linear) {
                        drawImport(queue, pipeline, vertex, ios);
                        drawImport(queue, pipeline, vertex, linear);
                        draws += 2;
                    }
                    if (width == 3 && height == 3 && usage == 1 && linear && ios) {
                        auto* targetDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                         width:3 height:3 mipmapped:NO];
                        targetDesc.usage = MTLTextureUsageRenderTarget;
                        auto target = [device newTextureWithDescriptor:targetDesc];
                        require(target, "allocate a target for sampling tightly packed rows");
                        auto commands = [queue commandBuffer];
                        encodeRender(device, commands, shaders, target, false, false, true, linear);
                        finish(commands);
                        ++draws;
                    }
                }
            }
        }
    }
    audit(&afterThrows, &afterLogs);
    require(refusals == 0 && afterThrows == beforeThrows && afterLogs == beforeLogs,
            "capture or small-import matrix refused a texture, threw, or logged an unsupported format");
    require(readStats().draws >= before.draws + draws + 4, "SkyLight capture draws did not reach the engine");
    printf("ws-capture: 4 capture variants, %u matrix textures, %u draws, %u refusals, %u throws\n",
           textures, draws + 4, refusals, afterThrows - beforeThrows);
}
} // namespace

// Observe the draw helper without depending on the render encoder's ICB entry points.
@interface NAMHostDrawRecorder : NSObject {
@public
    id<MTLRenderPipelineState> pipeline;
    id<MTLBuffer> vertex, fragment, indexBuffer;
    NSUInteger draws, barriers;
    MTLGPUAddress indexAddress;
    std::array<NSInteger, 3> effectiveVertices;
    MTLCullMode cull;
    NSUInteger cullChanges;
}
@end
@implementation NAMHostDrawRecorder
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)state { pipeline = state; }
- (void)setCullMode:(MTLCullMode)mode
{
    require(mode == (draws ? MTLCullModeBack : MTLCullModeNone), "indirect cull mode order");
    cull = mode;
    ++cullChanges;
}
- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
    if (index == 2) {
        require(offset == (draws ? 0 : 12), "indirect vertex offset");
        vertex = buffer;
    }
}
- (void)setFragmentBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
    if (index == 1) {
        require(offset == (draws ? 16 : 0), "indirect fragment offset");
        fragment = buffer;
    }
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope afterStages:(MTLRenderStages)after beforeStages:(MTLRenderStages)before
{
    require(draws == 1 && scope && before && after, "indirect render barrier order");
    ++barriers;
}
- (void)drawPrimitives:(MTLPrimitiveType)primitive vertexStart:(NSUInteger)start vertexCount:(NSUInteger)count
         instanceCount:(NSUInteger)instances baseInstance:(NSUInteger)base
{
    require(!draws && vertex && !fragment && pipeline && primitive == MTLPrimitiveTypeTriangle &&
            start == 4 && count == 3 && instances == 2 && base == 9, "first indirect draw");
    ++draws;
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitive indexCount:(NSUInteger)count indexType:(MTLIndexType)type
                  indexBuffer:(id<MTLBuffer>)buffer indexBufferOffset:(NSUInteger)offset instanceCount:(NSUInteger)instances
                   baseVertex:(NSInteger)baseVertex baseInstance:(NSUInteger)base
{
    require(draws == 1 && !vertex && fragment && pipeline && primitive == MTLPrimitiveTypeLine &&
            count == 6 && type == MTLIndexTypeUInt16 && offset == 4 && instances == 3 &&
            baseVertex == -2 && base == 7, "second indirect draw or stale vertex binding");
    indexBuffer = buffer;
    indexAddress = buffer.gpuAddress + offset;
    std::array<uint16_t, 3> written;
    std::memcpy(written.data(), static_cast<const std::byte*>(buffer.contents) + offset, sizeof(written));
    for (size_t i = 0; i < written.size(); ++i)
        effectiveVertices[i] = written[i] + baseVertex;
    ++draws;
}
@end

@interface NAMTestDrawable : NSObject <MTLDrawable>
@property(nonatomic,strong) id<MTLTexture> texture;
@property(nonatomic) uint32_t format;
@end
@implementation NAMTestDrawable
- (void)present
{
    const auto surface = self.texture.iosurface;
    offer(IOSurfaceGetBaseAddress(surface), IOSurfaceGetAllocSize(surface),
          IOSurfaceGetBytesPerRow(surface), self.format);
}
- (void)presentAtTime:(CFTimeInterval)time { (void)time; [self present]; }
- (void)presentAfterMinimumDuration:(CFTimeInterval)duration { (void)duration; [self present]; }
- (CFTimeInterval)presentedTime { return 0; }
- (NSUInteger)drawableID { return 1; }
- (void)addPresentedHandler:(MTLDrawablePresentedHandler)handler { (void)handler; }
@end

#include "DirectRetireHost.inc"

namespace {
void textureTypesCase(id<MTLDevice> device)
{
    auto shortRow = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                      width:17 height:1 mipmapped:NO];
    shortRow.storageMode = MTLStorageModeShared;
    for (NSUInteger length : {67u, 68u}) {
        auto bytes = [device newBufferWithLength:length options:shared];
        auto image = [bytes newTextureWithDescriptor:shortRow offset:0 bytesPerRow:128];
        require(bool(image) == (length == 68), "short BGRA last texel");
    }
    auto queue = [device newCommandQueue];
    for (auto type : {MTLTextureType1D, MTLTextureType1DArray, MTLTextureType2D, MTLTextureType2DArray,
                      MTLTextureType3D, MTLTextureTypeCube, MTLTextureTypeCubeArray, MTLTextureTypeTextureBuffer}) {
        const bool line = type == MTLTextureType1D || type == MTLTextureType1DArray;
        const bool cube = type == MTLTextureTypeCube || type == MTLTextureTypeCubeArray;
        const bool buffer = type == MTLTextureTypeTextureBuffer;
        auto desc = [MTLTextureDescriptor new];
        desc.textureType = type;
        desc.pixelFormat = MTLPixelFormatR8Unorm;
        desc.width = 17;
        desc.height = line || buffer ? 1 : cube ? 17 : 9;
        desc.depth = type == MTLTextureType3D ? 5 : 1;
        desc.arrayLength = type == MTLTextureType1DArray || type == MTLTextureType2DArray ||
                           type == MTLTextureTypeCubeArray ? 2 : 1;
        desc.mipmapLevelCount = buffer ? 1 : 4;
        desc.storageMode = MTLStorageModeShared;
        auto parent = [device newBufferWithLength:4096 options:shared];
        auto t = buffer ? [parent newTextureWithDescriptor:desc offset:256 bytesPerRow:0] :
                          [device newTextureWithDescriptor:desc];
        require(t && t.textureType == type && t.depth == desc.depth && t.arrayLength == desc.arrayLength,
                "create typed texture");
        const auto faces = t.arrayLength * (cube ? 6 : 1);
        auto visit = [&](id<MTLTexture> texture, bool upload) {
            for (NSUInteger level = 0; level < t.mipmapLevelCount; ++level) {
                auto extent = [level](NSUInteger n) { return std::max(NSUInteger(1), n >> level); };
                auto r = MTLRegionMake3D(0, 0, 0, extent(t.width), extent(t.height), extent(t.depth));
                const auto row = r.size.width + 3, image = row * r.size.height + 7;
                for (NSUInteger slice = 0; slice < faces; ++slice) {
                    std::vector<uint8_t> data(image * r.size.depth, 0xee);
                    auto expected = data;
                    for (NSUInteger z = 0; z < r.size.depth; ++z)
                        for (NSUInteger y = 0; y < r.size.height; ++y)
                            for (NSUInteger x = 0; x < r.size.width; ++x)
                                expected[z * image + y * row + x] = 1 + level * 13 + slice * 7 + z * 29 + y * 3 + x;
                    if (upload)
                        [texture replaceRegion:r mipmapLevel:level slice:slice withBytes:expected.data()
                                   bytesPerRow:row bytesPerImage:image];
                    else {
                        [texture getBytes:data.data() bytesPerRow:row bytesPerImage:image fromRegion:r
                            mipmapLevel:level slice:slice];
                        require(data == expected, "texture mip, slice, z and pitch roundtrip");
                    }
                }
            }
        };
        visit(t, true);
        visit(t, false);
        if (buffer) {
            require(t.buffer == parent && t.bufferOffset == 256 && ((uint8_t*)parent.contents)[272] == 17,
                    "texture buffer aliases parent offset");
            continue;
        }
        auto dst = [device newTextureWithDescriptor:desc];
        auto cmd = [queue commandBuffer];
        auto blit = [cmd blitCommandEncoder];
        [blit copyFromTexture:t toTexture:dst];
        [blit endEncoding];
        finish(cmd);
        visit(dst, false);
        if (type == MTLTextureType3D) {
            std::memset(parent.contents, 0xcd, 4096);
            cmd = [queue commandBuffer];
            blit = [cmd blitCommandEncoder];
            [blit copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(2, 4, 1)
                       sourceSize:MTLSizeMake(7, 4, 3) toBuffer:parent destinationOffset:3
           destinationBytesPerRow:16 destinationBytesPerImage:80];
            [blit copyFromBuffer:parent sourceOffset:3 sourceBytesPerRow:16 sourceBytesPerImage:80
                      sourceSize:MTLSizeMake(7, 4, 3) toTexture:dst destinationSlice:0 destinationLevel:0
               destinationOrigin:MTLOriginMake(0, 0, 2)];
            [blit endEncoding];
            finish(cmd);
            uint8_t result = 0;
            [dst getBytes:&result bytesPerRow:1 fromRegion:MTLRegionMake3D(6, 3, 4, 1, 1, 1) mipmapLevel:0];
            require(result == 1 + 29 * 3 + 7 * 3 + 8 && ((uint8_t*)parent.contents)[10] == 0xcd,
                    "pitched buffer copies preserve depth and padding");
        }
    }
    puts("Direct mip, volume, face and buffer transfers passed");
}

void textureStorageCase(id<MTLDevice> device)
{
    auto depth = [MTLDepthStencilDescriptor new];
    depth.frontFaceStencil = [MTLStencilDescriptor new];
    depth.frontFaceStencil.depthStencilPassOperation = MTLStencilOperationReplace;
    depth.frontFaceStencil.writeMask = 0x55;
    depth.backFaceStencil = [MTLStencilDescriptor new];
    depth.backFaceStencil.stencilCompareFunction = MTLCompareFunctionEqual;
    depth.backFaceStencil.readMask = 0xaa;
    require([device newDepthStencilStateWithDescriptor:depth] != nil, "two-sided stencil state");
    require(device.isDepth24Stencil8PixelFormatSupported && device.supports32BitMSAA, "Direct packed depth/stencil capability");
    for (unsigned code : {250u, 252u, 253u, 255u, 260u, 261u, 262u, 186u, 130u, 180u}) {
        const bool block = code < 250;
        const auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormat(code)
                                                    width:67 height:39 mipmapped:YES];
        desc.storageMode = MTLStorageModeShared;
        auto t = [device newTextureWithDescriptor:desc];
        require(t != nil, "allocate depth or compressed texture");
        const unsigned bytes = code == 250 ? 2 : code == 253 || code == 261 ? 1 :
                               code == 260 || code == 130 || code == 180 ? 8 : block ? 16 : 4;
        const unsigned row = (block ? 17 : 67) * bytes, rows = block ? 10 : 39;
        std::vector<uint8_t> expected(row * rows), actual(row * rows);
        for (unsigned i = 0; i < expected.size(); ++i)
            expected[i] = code == 260 && i % 8 >= 5 ? 0 : i * 23 + i / 17;
        const auto region = MTLRegionMake2D(0, 0, 67, 39);
        [t replaceRegion:region mipmapLevel:0 withBytes:expected.data() bytesPerRow:row];
        [t getBytes:actual.data() bytesPerRow:row fromRegion:region mipmapLevel:0];
        require(actual == expected, "depth/stencil or compressed block roundtrip");
        if (code == 255 || code == 260) {
            auto b = [device newBufferWithLength:256 options:shared];
            std::memset(b.contents, 0x6a, 256);
            auto cmd = [[device newCommandQueue] commandBuffer];
            auto blit = [cmd blitCommandEncoder];
            [blit copyFromBuffer:b sourceOffset:0 sourceBytesPerRow:8 sourceBytesPerImage:0 sourceSize:MTLSizeMake(7, 3, 1)
                       toTexture:t destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(14, 12, 0)
                         options:MTLBlitOptionStencilFromDepthStencil];
            [blit endEncoding];
            finish(cmd);
            [t getBytes:actual.data() bytesPerRow:row fromRegion:region mipmapLevel:0];
            for (int y = 12; y < 15; ++y)
                for (int x = 14; x < 21; ++x)
                    expected[y * row + x * bytes + (code == 255 ? 3 : 4)] = 0x6a;
            require(actual == expected, "stencil blit preserves depth and surrounding tiles");
        }
    }
    puts("Direct tiled depth, stencil aspect and compressed edge transfers passed");
}

void textureSampleCase(id<MTLDevice> device)
{
    NSError* error = nil;
    auto lib = [device newLibraryWithSource:@"#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "kernel void sampleViews(texture3d<float> volume [[texture(0)]], texturecube<float> sky [[texture(1)]],"
        " texture2d_array<float, access::write> dst [[texture(2)]], sampler s [[sampler(0)]]) {"
        " dst.write(volume.sample(s, float3(0.5), level(1.0)) + sky.sample(s, float3(1,0,0)), uint2(0), 1); }"
        options:nil error:&error];
    require(lib != nil, error.localizedDescription.UTF8String ?: "compile volume/cube sample kernel");
    auto pipeline = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"sampleViews"] error:&error];
    require(pipeline != nil, error.localizedDescription.UTF8String ?: "create sampled volume/cube pipeline");
    auto cmd = [[device newCommandQueue] commandBuffer];
    auto encoder = [cmd computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    unsigned slot = 0;
    for (auto type : {MTLTextureType3D, MTLTextureTypeCube, MTLTextureType2DArray}) {
        auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                              width:16 height:16 mipmapped:YES];
        desc.textureType = type;
        desc.depth = type == MTLTextureType3D ? 8 : 1;
        desc.arrayLength = type == MTLTextureType2DArray ? 2 : 1;
        desc.usage = type == MTLTextureType2DArray ? MTLTextureUsageShaderWrite : MTLTextureUsageShaderRead;
        auto t = [device newTextureWithDescriptor:desc];
        require(t != nil, "create compute texture");
        [encoder setTexture:t atIndex:slot++];
    }
    auto sampler = [MTLSamplerDescriptor new];
    sampler.mipFilter = MTLSamplerMipFilterLinear;
    sampler.rAddressMode = MTLSamplerAddressModeRepeat;
    [encoder setSamplerState:[device newSamplerStateWithDescriptor:sampler] atIndex:0];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder endEncoding];
    const auto before = readStats().retired;
    finish(cmd);
    require(readStats().retired > before, "mock retired volume and cube dispatch");
}

void textureArrayCase(id<MTLDevice> device)
{
    require(device.readWriteTextureSupport == MTLReadWriteTextureTier2, "Direct read-write texture support");
    NSError* error = nil;
    auto lib = [device newLibraryWithSource:@"#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "kernel void sampleArray(texture1d<float> curve [[texture(0)]], texture1d_array<float> bands [[texture(1)]],"
        " texturecube_array<float> skies [[texture(2)]], texture_buffer<float> lut [[texture(3)]],"
        " texture2d<uint, access::read_write> dst [[texture(4)]]) {"
        " constexpr sampler s(filter::nearest);"
        " float4 c = curve.sample(s, 0.5) + bands.sample(s, 0.25, 1) + skies.sample(s, float3(0,1,0), 1);"
        " dst.write(dst.read(uint2(0)) + uint4(lut.read(3u) + c), uint2(0)); }"
        options:nil error:&error];
    require(lib != nil, error.localizedDescription.UTF8String ?: "compile array and texel buffer reads");
    auto pipeline = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"sampleArray"] error:&error];
    require(pipeline != nil, error.localizedDescription.UTF8String ?: "create array and texel buffer pipeline");
    auto cmd = [[device newCommandQueue] commandBuffer];
    auto encoder = [cmd computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    auto parent = [device newBufferWithLength:4096 options:shared];
    unsigned slot = 0;
    for (auto type : {MTLTextureType1D, MTLTextureType1DArray, MTLTextureTypeCubeArray,
                      MTLTextureTypeTextureBuffer, MTLTextureType2D}) {
        auto desc = [MTLTextureDescriptor new];
        desc.textureType = type;
        desc.width = 16;
        desc.height = type == MTLTextureTypeCubeArray || type == MTLTextureType2D ? 16 : 1;
        desc.arrayLength = type == MTLTextureType1DArray || type == MTLTextureTypeCubeArray ? 2 : 1;
        desc.pixelFormat = type == MTLTextureType2D ? MTLPixelFormatR32Uint : MTLPixelFormatR16Float;
        desc.usage = type == MTLTextureType2D ? MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite :
                                                MTLTextureUsageShaderRead;
        auto t = type == MTLTextureTypeTextureBuffer ? [parent newTextureWithDescriptor:desc offset:64 bytesPerRow:0] :
                                                       [device newTextureWithDescriptor:desc];
        require(t != nil, "allocate sampled array, texel buffer and read-write images");
        [encoder setTexture:t atIndex:slot++];
    }
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder endEncoding];
    const auto before = readStats().retired;
    finish(cmd);
    require(readStats().retired > before, "mock retired array and texel buffer dispatch");
}

void planeCase(id<MTLDevice> device)
{
    for (const bool wide : {false, true}) {
        const unsigned element = wide ? 2 : 1;
        const auto plane = [](unsigned w, unsigned h, unsigned bytes, unsigned offset) {
            return @{(__bridge NSString*)kIOSurfacePlaneWidth: @(w),
                     (__bridge NSString*)kIOSurfacePlaneHeight: @(h),
                     (__bridge NSString*)kIOSurfacePlaneBytesPerRow: @128,
                     (__bridge NSString*)kIOSurfacePlaneBytesPerElement: @(bytes),
                     (__bridge NSString*)kIOSurfacePlaneOffset: @(offset),
                     (__bridge NSString*)kIOSurfacePlaneSize: @(128 * h)};
        };
        auto properties = @{(__bridge NSString*)kIOSurfaceWidth: @64,
                            (__bridge NSString*)kIOSurfaceHeight: @34,
                            (__bridge NSString*)kIOSurfacePixelFormat: @(wide ? 'x420' : '420v'),
                            (__bridge NSString*)kIOSurfaceAllocSize: @16384,
                            (__bridge NSString*)kIOSurfacePlaneInfo:
                                @[plane(64, 34, element, 0), plane(32, 17, 2 * element, 8192)]};
        auto surface = IOSurfaceCreate((__bridge CFDictionaryRef)properties);
        require(surface && IOSurfaceGetPlaneCount(surface) == 2, "allocate two-plane IOSurface");
        id<MTLTexture> views[2];
        for (unsigned i = 0; i < 2; ++i) {
            const auto format = wide ? (i ? MTLPixelFormatRG16Unorm : MTLPixelFormatR16Unorm)
                                     : (i ? MTLPixelFormatRG8Unorm : MTLPixelFormatR8Unorm);
            auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                 width:64 >> i height:34 >> i mipmapped:NO];
            desc.storageMode = MTLStorageModeShared;
            desc.usage = MTLTextureUsageShaderRead;
            auto t = views[i] = [device newTextureWithDescriptor:desc iosurface:surface plane:i];
            require(t && t.iosurface == surface && t.iosurfacePlane == i &&
                    t.bufferOffset == i * 8192 && t.bufferBytesPerRow == 128, "preserve plane geometry");
            const uint32_t pixel = 0xffc08040;
            const auto bytes = element << i;
            [t replaceRegion:MTLRegionMake2D(t.width - 1, t.height - 1, 1, 1) mipmapLevel:0
                   withBytes:&pixel bytesPerRow:bytes];
            auto* last = static_cast<uint8_t*>(IOSurfaceGetBaseAddressOfPlane(surface, i)) +
                         128 * (t.height - 1) + bytes * (t.width - 1);
            require(!memcmp(last, &pixel, bytes), "plane view aliases the last texel");
        }
        require(views[0].buffer.gpuAddress == views[1].buffer.gpuAddress, "share one IOSurface mapping");
        CFRelease(surface);
    }
    finish([[device newCommandQueue] commandBuffer]);
}

// System metallibs are universal files (QuartzCore's default.metallib: one AIR slice, CPU type 0x01000017, and one Mach-O slice
// per Apple GPU, 0x01000013). The Direct library is the AIR slice; a universal file without one, or with a header that does not
// fit, is refused with an error instead of a library. Core Animation's command buffers also carry a protection class.
// The limits and features the Direct device answers itself instead of _MTLDevice's unfilled tables (0 for every
// count and alignment): the counts the render engine has slots for, the NO answers, and one linear-texture
// alignment that every format Direct creates linearly takes from a buffer.
void selectorTraceCase(id<MTLDevice> device)
{
    require(std::getenv("PIANO_DIRECT_TRACE_SELECTORS") &&
            std::strcmp(std::getenv("PIANO_DIRECT_TRACE_SELECTORS"), "1") == 0,
            "selector trace scenario requires its environment gate");
    require([(id)device respondsToSelector:@selector(readWriteTextureSupport)],
            "selector trace respondsToSelector answer");
    require([(id)device conformsToProtocol:@protocol(MTLDevice)],
            "selector trace conformsToProtocol answer");
    for (const char* name : {"iosurfaceTextureAlignmentBytes", "iosurfaceReadOnlyTextureAlignmentBytes"}) {
        SEL selector = sel_registerName(name);
        require([(id)device respondsToSelector:selector] &&
                ((NSUInteger (*)(id, SEL))objc_msgSend)(device, selector) == 16, name);
    }
    require([device newTextureWithDescriptor:nil] == nil, "selector trace nil input must return nil");
    require([device newCommandQueueWithMaxCommandBufferCount:0] == nil,
            "selector trace zero queue input must return nil");
    auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                     width:64 height:64 mipmapped:NO];
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
    desc.storageMode = MTLStorageModeShared;
    id<MTLTexture> texture = [device newTextureWithDescriptor:desc];
    require(texture != nil, "selector trace texture creation");
    require(texture.pixelFormat == MTLPixelFormatRGBA16Float && texture.width == 64,
            "selector trace texture getters");
    IOSurfaceRef expanded = IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (__bridge NSString*)kIOSurfaceWidth: @72, (__bridge NSString*)kIOSurfaceHeight: @64,
        (__bridge NSString*)kIOSurfacePixelFormat: @(present::kFourccRgba16f),
        (__bridge NSString*)kIOSurfaceBytesPerElement: @8, (__bridge NSString*)kIOSurfaceBytesPerRow: @576,
    });
    require(expanded && IOSurfaceGetBytesPerRow(expanded) == 576 && 576 % 256 != 0 && 576 % 16 == 0,
            "selector trace blur-expanded IOSurface pitch");
    auto* expandedDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                             width:72 height:64 mipmapped:NO];
    expandedDesc.usage = MTLTextureUsageShaderRead;
    expandedDesc.storageMode = MTLStorageModeShared;
    id<MTLTexture> expandedTexture = [device newTextureWithDescriptor:expandedDesc iosurface:expanded plane:0];
    require(expandedTexture != nil, "selector trace tight-pitch RGBA16Float IOSurface wrap");
    CFRelease(expanded);
    id<MTLCommandBuffer> commands = [[device newCommandQueue] commandBuffer];
    require(commands != nil, "selector trace command buffer creation");
    commands.label = @"selector-trace";
    require([commands.label isEqual:@"selector-trace"], "selector trace command buffer getter");
    puts("PASS selector-trace: Direct device, texture and command buffer entry points exercised");
}

void deviceAnswersCase(id<MTLDevice> device)
{
    auto count = [&](const char* name) {
        SEL sel = sel_registerName(name);
        require([(id)device respondsToSelector:sel], name);
        return ((NSUInteger (*)(id, SEL))objc_msgSend)(device, sel);
    };
    auto flag = [&](const char* name) {
        SEL sel = sel_registerName(name);
        require([(id)device respondsToSelector:sel], name);
        return bool(((BOOL (*)(id, SEL))objc_msgSend)(device, sel));
    };
    require(count("maxColorAttachments") == 8, "maxColorAttachments");
    for (const char* name : {"maxFragmentSamplers", "maxVertexSamplers"})
        require(count(name) == 16, name);
    for (const char* name : {"maxFragmentTextures", "maxVertexTextures", "maxVertexAttributes"})
        require(count(name) == 31, name);
    require(count("maxViewportCount") == 16, "maxViewportCount");
    require(count("maxTessellationFactor") == 64, "maxTessellationFactor");
    require(count("maxComputeBuffers") == 31 && count("maxConstantBufferArguments") == 31,
            "maxComputeBuffers / maxConstantBufferArguments");
    require(count("maxTotalComputeThreadsPerThreadgroup") == 1024, "maxTotalComputeThreadsPerThreadgroup");
    require(count("maxTextureBufferWidth") == ((1u << 29) - 1), "maxTextureBufferWidth");
    require(count("minConstantBufferAlignmentBytes") == 64, "minConstantBufferAlignmentBytes");
    require(flag("isFramebufferReadSupported") && flag("supportsProgrammableBlending"),
            "isFramebufferReadSupported / supportsProgrammableBlending");
    for (const char* name : {"supportsASTCTextureCompression", "supportsBaseVertexInstanceDrawing",
                             "supportsDepthClipMode", "supportsLayeredRendering",
                             "supportsMSAADepthResolve", "supportsMSAAStencilResolve",
                             "supports32bpcMSAATextures", "isMsaa32bSupported",
                             "supportsNonUniformThreadgroupSize", "supportsReadWriteTextureCubeArguments",
                             "supportsTextureCubeArray", "supportsTextureSwizzle",
                             "supportsArgumentBuffersTier2", "supportsBlackOrWhiteSamplerBorderColors",
                             "supportsMirrorClampToEdgeSamplerMode", "supportsTexture2DMultisampleArray",
                             "supportsUnalignedVertexFetch", "supportsBinaryArchives",
                             "supportsSIMDGroupMatrix", "supportsProgrammableSamplePositions",
                             "supportsMemorylessRenderTargets", "supportsShaderBarycentricCoordinates",
                             "supportsTessellation", "supportsIndirectTessellation", "supportsMeshShaders"})
        require(flag(name), name);
    for (const char* name : {"supportsTileShaders", "supportsRasterOrderGroups",
                             "areRasterOrderGroupsSupported", "supportsImageBlocks", "supportsYCBCRFormats12",
                             "supportsYCBCRPackedFormats12", "supportsBufferlessClientStorageTexture",
                             "supportsLossyCompression", "supportsMeshShadersInICB", "supportsFP32TessFactors",
                             "supportsCustomBorderColor",
                             "supportsForceSeamsOnCubemaps", "supportsQueryTextureLOD",
                             "supportsSamplerAddressModeClampToHalfBorder"})
        require(!flag(name), name);
    // MTLBinaryLibrary has no Direct factory. Advertising it sends clients down
    // a path whose newBinaryLibraryWithDescriptor:error: can only return nil.
    require(!flag("supportsBinaryLibraries"), "supportsBinaryLibraries requires a Direct binary-library factory");
    require(![device supportsFamily:MTLGPUFamilyApple1],
            "Apple1 requires the unimplemented VectorKit imageblock render path");
    require([device supportsFeatureSet:MTLFeatureSet_macOS_GPUFamily1_v1] &&
            [device supportsFeatureSet:MTLFeatureSet_macOS_ReadWriteTextureTier2], "supportsFeatureSet:");
    require(((BOOL (*)(id, SEL, MTLPrimitiveType))objc_msgSend)(
                device, sel_registerName("supportsPrimitiveType:"), MTLPrimitiveTypeTriangle) &&
            !((BOOL (*)(id, SEL, MTLPrimitiveType))objc_msgSend)(
                device, sel_registerName("supportsPrimitiveType:"), MTLPrimitiveType(5)),
            "supportsPrimitiveType:");
    // Vertex amplification: each amplification a draw of its own, up to the A830's multiview limit.
    require(((NSUInteger (*)(id, SEL))objc_msgSend)(device, sel_registerName("maxVertexAmplificationCount")) == 6 &&
            ((BOOL (*)(id, SEL))objc_msgSend)(device, sel_registerName("supportsVertexAmplification")) &&
            [device supportsVertexAmplificationCount:1] && [device supportsVertexAmplificationCount:6] &&
            ![device supportsVertexAmplificationCount:0] && ![device supportsVertexAmplificationCount:7],
            "supportsVertexAmplificationCount:");
    // Async pipeline completion variants must invoke their completionHandler (never drop on _MTLDevice.compiler == nil).
    {
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        auto fired = std::make_shared<std::atomic<bool>>(false);
        MTLRenderPipelineDescriptor* emptyRP = [MTLRenderPipelineDescriptor new];
        [device newRenderPipelineStateWithDescriptor:emptyRP options:MTLPipelineOptionNone
                                   completionHandler:^(id<MTLRenderPipelineState> p, MTLRenderPipelineReflection* r, NSError* e) {
            (void)p; (void)r;
            fired->store(e != nil, std::memory_order_release);
            dispatch_semaphore_signal(sem);
        }];
        require(dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0 && fired->load(),
                "newRenderPipelineStateWithDescriptor:options:completionHandler: invoked handler");
    }
    const NSUInteger alignment = count("deviceLinearTextureAlignmentBytes");
    require(count("deviceLinearReadOnlyTextureAlignmentBytes") == alignment,
            "deviceLinearReadOnlyTextureAlignmentBytes");
    require(count("iosurfaceTextureAlignmentBytes") == 16 &&
            count("iosurfaceReadOnlyTextureAlignmentBytes") == 16,
            "Core Image IOSurface row-pitch preflight alignment");
    struct Linear { MTLPixelFormat format; NSUInteger bytes; };
    const Linear formats[] = {
        {MTLPixelFormatR8Unorm, 1}, {MTLPixelFormatR16Uint, 2}, {MTLPixelFormatR16Float, 2}, {MTLPixelFormatRG8Unorm, 2},
        {MTLPixelFormatR32Uint, 4}, {MTLPixelFormatR32Sint, 4}, {MTLPixelFormatR32Float, 4}, {MTLPixelFormatRG16Float, 4},
        {MTLPixelFormatRGBA8Unorm, 4}, {MTLPixelFormatRGBA8Unorm_sRGB, 4}, {MTLPixelFormatRGBA8Uint, 4},
        {MTLPixelFormatBGRA8Unorm, 4}, {MTLPixelFormatBGRA8Unorm_sRGB, 4}, {MTLPixelFormatBGR10A2Unorm, 4},
        {MTLPixelFormatBGR10_XR, 4}, {MTLPixelFormatBGRA10_XR, 8}, {MTLPixelFormatRG32Float, 8},
        {MTLPixelFormatRGBA16Float, 8}, {MTLPixelFormatRGBA32Float, 16}};
    auto buffer = [device newBufferWithLength:1u << 16 options:MTLResourceStorageModeShared];
    for (const auto& linear : formats) {
        const bool xr = linear.format == MTLPixelFormatBGR10_XR || linear.format == MTLPixelFormatBGRA10_XR;
        const NSUInteger minimum = [device minimumLinearTextureAlignmentForPixelFormat:linear.format];
        char what[112];
        snprintf(what, sizeof what, "linear alignment of pixel format %lu", (unsigned long)linear.format);
        require(minimum == (xr ? 64 : std::max<NSUInteger>(64, 16 * linear.bytes)) && alignment % minimum == 0, what);
        auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:linear.format width:5 height:3 mipmapped:NO];
        desc.storageMode = MTLStorageModeShared;
        desc.usage = MTLTextureUsageShaderRead;
        // Both the format's own alignment and the device-wide one, for the offset and the rows.
        for (const NSUInteger step : {minimum, alignment}) {
            const NSUInteger row = (5 * linear.bytes + step - 1) / step * step;
            snprintf(what, sizeof what, "buffer-backed texture of pixel format %lu at a %lu-byte alignment",
                     (unsigned long)linear.format, (unsigned long)step);
            require([buffer newTextureWithDescriptor:desc offset:step bytesPerRow:row] != nil, what);
        }
        const NSUInteger required = ((NSUInteger (*)(id, SEL, MTLTextureDescriptor*))objc_msgSend)(
            device, sel_registerName("requiredLinearTextureBytesPerRowForDescriptor:"), desc);
        snprintf(what, sizeof what, "Core Animation's linear texture of pixel format %lu", (unsigned long)linear.format);
        require(required == (5 * linear.bytes + minimum - 1) / minimum * minimum &&
                ((id (*)(id, SEL, MTLTextureDescriptor*, NSUInteger, NSUInteger, NSUInteger))objc_msgSend)(
                    buffer, sel_registerName("newLinearTextureWithDescriptor:offset:bytesPerRow:bytesPerImage:"),
                    desc, alignment, required, required * 3) != nil, what);
    }
    // A sampled-only linear image of rows that are no multiple of four takes exactly its rows from a buffer
    // (Core Animation uploads layer images into buffers of their exact size). A render target in the same buffer is
    // accepted as Metal accepts it: the render pass stages the 16x4 GMEM edge store (stage_edges) instead of
    // writing past the buffer.
    @autoreleasepool {
        auto exact = [device newBufferWithLength:768 options:MTLResourceStorageModeShared];
        auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:64 height:3
                                                                   mipmapped:NO];
        desc.storageMode = MTLStorageModeShared;
        desc.usage = MTLTextureUsageShaderRead;
        require(((id (*)(id, SEL, MTLTextureDescriptor*, NSUInteger, NSUInteger, NSUInteger))objc_msgSend)(
                    exact, sel_registerName("newLinearTextureWithDescriptor:offset:bytesPerRow:bytesPerImage:"),
                    desc, 0, 256, 768) != nil, "sampled 64x3 BGRA8 image in an exact 768-byte buffer");
        desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        auto shortBuffer = [device newBufferWithLength:767 options:MTLResourceStorageModeShared];
        require(shortBuffer && [shortBuffer newTextureWithDescriptor:desc offset:0 bytesPerRow:256] == nil,
                "a render target with an incomplete last row must be refused");
        auto target = [exact newTextureWithDescriptor:desc offset:0 bytesPerRow:256];
        require(target != nil, "a render target in an exact 768-byte buffer");
        auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 1, 1);
        auto commands = [[device newCommandQueue] commandBuffer];
        auto encoder = [commands renderCommandEncoderWithDescriptor:pass];
        require(encoder != nil, "render encoder on the exact-buffer target");
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        require(commands.status == MTLCommandBufferStatusCompleted && !commands.error,
                "a render pass into an exact-buffer target stages its GMEM edge rows");
    }
    printf("Direct device answers: 8 colour attachments, 16 textures and samplers per stage, %lu-byte device linear "
           "alignment, per-format alignment accepted for %zu formats, 9 NO features\n", (unsigned long)alignment,
           std::size(formats));
}

// The architecture object +[MTLLoader sliceIDForDevice:legacyDriverVersion:airntDriverVersion:] reads and
// the memory-size pair Core Image's CIMetalDeviceGetLimits reads (modelled on turnip-a830's targetarch host
// check). A nil answer aborts the reader with assert 700 - iconservicesagent's ~10 s relaunch loop - so the
// values are pinned here and, where the host's Metal has the loader, its real call runs in a forked child:
// the case fails on a nonzero exit instead of taking the suite down with it.
void targetArchCase(id<MTLDevice> device)
{
    SEL architectureSelector = sel_registerName("targetDeviceArchitecture");
    require([(id)device respondsToSelector:architectureSelector], "device answers targetDeviceArchitecture");
    id architecture = ((id (*)(id, SEL))objc_msgSend)(device, architectureSelector);
    require(architecture != nil, "targetDeviceArchitecture is not nil");
    if (!architecture)
        return;
    const uint32_t cpuType = ((uint32_t (*)(id, SEL))objc_msgSend)(architecture, sel_registerName("cpuType"));
    const uint32_t subType = ((uint32_t (*)(id, SEL))objc_msgSend)(architecture, sel_registerName("subType"));
    const uint64_t driverVersion = ((uint64_t (*)(id, SEL))objc_msgSend)(architecture, sel_registerName("driverVersion"));
    const uint32_t versionCombined = ((uint32_t (*)(id, SEL))objc_msgSend)(architecture, sel_registerName("versionCombined"));
    require(cpuType == 0x01000013, "targetDeviceArchitecture cpuType is 0x01000013 (ARM64_E, the device-slice cputype)");
    require(subType == 0x130, "targetDeviceArchitecture subType is 0x130 (the A830's own slice id)");
    require(driverVersion == 0, "targetDeviceArchitecture driverVersion is 0");
    require(versionCombined == 0, "targetDeviceArchitecture versionCombined is 0");
    printf("target-arch: %s cpuType 0x%x subType 0x%x driverVersion %llu versionCombined %u\n",
           NSStringFromClass([architecture class]).UTF8String, cpuType, subType,
           (unsigned long long)driverVersion, versionCombined);

    require(((uint64_t (*)(id, SEL))objc_msgSend)(device, sel_registerName("dedicatedMemorySize")) == 0,
            "dedicatedMemorySize is 0");
    const uint64_t shared = ((uint64_t (*)(id, SEL))objc_msgSend)(device, sel_registerName("sharedMemorySize"));
    require(shared == NSProcessInfo.processInfo.physicalMemory, "sharedMemorySize is the physical memory");
    printf("target-arch: dedicatedMemorySize 0, sharedMemorySize %llu\n", (unsigned long long)shared);

    Class loader = NSClassFromString(@"MTLLoader");
    SEL sliceSelector = sel_registerName("sliceIDForDevice:legacyDriverVersion:airntDriverVersion:");
    if (loader && class_respondsToSelector(loader, sliceSelector)) {
        fflush(stdout);
        const pid_t child = fork();
        require(child >= 0, "fork for the MTLLoader slice-id call");
        if (child == 0) {
            @autoreleasepool {
                ((uint64_t (*)(id, SEL, id, uint64_t, uint64_t))objc_msgSend)(
                    loader, sliceSelector, (id)device, 0ull, 0ull);
            }
            _exit(0);
        }
        int status = 0;
        require(waitpid(child, &status, 0) == child, "waitpid for the MTLLoader slice-id child");
        require(WIFEXITED(status) && WEXITSTATUS(status) == 0,
                "MTLLoader sliceIDForDevice completed without aborting on the Direct device");
        printf("target-arch: +[MTLLoader sliceIDForDevice:legacyDriverVersion:airntDriverVersion:] completed\n");
    } else {
        printf("target-arch: host Metal has no +[MTLLoader sliceIDForDevice:legacyDriverVersion:airntDriverVersion:]\n");
    }
}

// Exercise blocking Metal entry points from another thread so a regression
// fails the case even when the worker or a callback queue is stranded.
void boundedWait(dispatch_block_t operation, const char* failure, dispatch_queue_t queue = nil)
{
    auto done = dispatch_semaphore_create(0);
    dispatch_async(queue ?: dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
        operation();
        dispatch_semaphore_signal(done);
    });
    require(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)), failure);
}

void completionQueueCase(id<MTLDevice> device)
{
    static char queueKey;
    dispatch_queue_t completion = dispatch_queue_create("org.droidvm.test.completion", DISPATCH_QUEUE_SERIAL);
    dispatch_queue_t submission = dispatch_queue_create("org.droidvm.test.submission", DISPATCH_QUEUE_SERIAL);
    dispatch_queue_set_specific(completion, &queueKey, &queueKey, nullptr);

    id<MTLCommandQueue> queue = [device newCommandQueue];
    ((void (*)(id, SEL, dispatch_queue_t))objc_msgSend)(queue, sel_registerName("setCompletionQueue:"), completion);
    ((void (*)(id, SEL, dispatch_queue_t))objc_msgSend)(queue, sel_registerName("setSubmissionQueue:"), submission);
    require(((BOOL (*)(id, SEL, NSUInteger))objc_msgSend)(queue, sel_registerName("setBackgroundGPUPriority:"), 1),
            "setBackgroundGPUPriority: did not return YES");
    ((void (*)(id, SEL, BOOL))objc_msgSend)(queue, sel_registerName("setStatEnabled:"), YES);
    ((void (*)(id, SEL, uint64_t))objc_msgSend)(queue, sel_registerName("setStatLocations:"), 1);
    ((void (*)(id, SEL, uint64_t))objc_msgSend)(queue, sel_registerName("setStatOptions:"), 1);
    ((void (*)(id, SEL, void (^)(id, NSData*, NSUInteger)))objc_msgSend)(
        queue, sel_registerName("addPerfSampleHandler:"), ^(id, NSData*, NSUInteger) {});
    require(((int (*)(id, SEL, NSArray*, NSUInteger))objc_msgSend)(
                queue, sel_registerName("requestCounters:withIndex:"), @[], 0) != 0,
            "requestCounters:withIndex: did not return an error");

    id<MTLBuffer> buf = [device newBufferWithLength:64 options:shared];
    auto state = std::make_shared<std::mutex>();
    auto completedOrder = std::make_shared<std::vector<int>>();
    auto onQueueHandlers = std::make_shared<std::atomic<int>>(0);
    auto nestedWaits = std::make_shared<std::atomic<int>>(0);
    auto scheduledSeen = std::make_shared<std::array<std::atomic<bool>, 4>>();
    auto scheduledDone = dispatch_group_create();
    for (auto& flag : *scheduledSeen)
        flag.store(false);

    NSMutableArray<id<MTLCommandBuffer>>* buffers = [NSMutableArray arrayWithCapacity:4];
    for (int i = 0; i < 4; ++i) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit fillBuffer:buf range:NSMakeRange(0, 64) value:uint8_t(0x10 + i)];
        [blit endEncoding];
        dispatch_group_enter(scheduledDone);
        [cb addScheduledHandler:^(id<MTLCommandBuffer> b) {
            (*scheduledSeen)[i].store(dispatch_get_specific(&queueKey) == nullptr &&
                !strcmp(dispatch_queue_get_label(DISPATCH_CURRENT_QUEUE_LABEL), "org.droidvm.NativeAdrenoMetal.callbacks"));
            if (i == 0) {
                [b waitUntilCompleted];
                nestedWaits->fetch_add(1);
            }
            dispatch_group_leave(scheduledDone);
        }];
        [cb addCompletedHandler:^(id<MTLCommandBuffer> b) {
            if (dispatch_get_specific(&queueKey) == &queueKey)
                onQueueHandlers->fetch_add(1);
            {
                std::lock_guard lock(*state);
                completedOrder->push_back(i);
            }
            [b waitUntilCompleted];
            nestedWaits->fetch_add(1);
        }];
        [buffers addObject:cb];
    }
    for (id<MTLCommandBuffer> cb in buffers)
        [cb commit];
    boundedWait(^{ [buffers.lastObject waitUntilCompleted]; }, "completion handler wait timed out");
    require(!dispatch_group_wait(scheduledDone, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)),
            "scheduled handlers did not finish");

    for (int i = 0; i < 4; ++i) {
        require(buffers[i].status == MTLCommandBufferStatusCompleted, "completion-queue buffer did not complete");
        require((*scheduledSeen)[i].load(), "scheduled handler did not run on Direct's callbacks queue");
    }
    require(onQueueHandlers->load() == 4, "completed handlers did not all run on the configured serial queue");
    require(nestedWaits->load() == 5, "waitUntilCompleted from inside completion queue handler did not return");
    const std::vector<int> expectedOrder{0, 1, 2, 3};
    require(*completedOrder == expectedOrder, "completed handlers did not run FIFO in commit order");
    require(static_cast<const uint8_t*>(buf.contents)[0] == 0x13, "final blit byte mismatch");

    // Verify default global-callbacks behaviour when no completion queue is set.
    id<MTLCommandQueue> defaultQueue = [device newCommandQueue];
    id<MTLCommandBuffer> defaultCb = [defaultQueue commandBuffer];
    auto defaultRan = std::make_shared<std::atomic<bool>>(false);
    auto defaultOffCustomQueue = std::make_shared<std::atomic<bool>>(false);
    [defaultCb addCompletedHandler:^(id<MTLCommandBuffer> b) {
        defaultOffCustomQueue->store(dispatch_get_specific(&queueKey) == nullptr);
        [b waitUntilCompleted];
        defaultRan->store(true);
    }];
    [defaultCb commit];
    boundedWait(^{ [defaultCb waitUntilCompleted]; }, "default completion handler wait timed out");
    require(defaultCb.status == MTLCommandBufferStatusCompleted && defaultRan->load() && defaultOffCustomQueue->load(),
            "default callbacks queue behaviour broken");

    for (bool late : {false, true}) {
        auto gate = [device newSharedEvent];
        auto gated = [queue commandBuffer];
        [gated encodeWaitForEvent:gate value:1];
        MTLCommandBufferHandler signal = ^(id<MTLCommandBuffer>) { gate.signaledValue = 1; };
        boundedWait(^{
            if (!late)
                [gated addScheduledHandler:signal];
            [gated commit];
            if (late) {
                [gated waitUntilScheduled];
                [gated addScheduledHandler:signal];
            }
            [gated waitUntilCompleted];
        }, late ? "late scheduled signal stranded" : "scheduled signal stranded", completion);
        require(gated.status == MTLCommandBufferStatusCompleted && gate.signaledValue == 1,
                "scheduled handler failed to release event-gated work");
    }

    auto ordered = [queue commandBuffer];
    auto scheduledEntered = dispatch_semaphore_create(0);
    auto scheduledRelease = dispatch_semaphore_create(0);
    auto orderedCompleted = dispatch_semaphore_create(0);
    auto leftScheduled = std::make_shared<std::atomic<bool>>(false);
    auto observedScheduled = std::make_shared<std::atomic<bool>>(false);
    [ordered addScheduledHandler:^(id<MTLCommandBuffer> cb) {
        dispatch_semaphore_signal(scheduledEntered);
        [cb waitUntilCompleted];
        dispatch_semaphore_wait(scheduledRelease, dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC));
        leftScheduled->store(true);
    }];
    [ordered addCompletedHandler:^(id<MTLCommandBuffer>) {
        observedScheduled->store(leftScheduled->load() && dispatch_get_specific(&queueKey) == &queueKey);
        dispatch_semaphore_signal(orderedCompleted);
    }];
    [ordered commit];
    require(!dispatch_semaphore_wait(scheduledEntered, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC)),
            "scheduled callback entered before the ordering check");
    boundedWait(^{ [ordered waitUntilCompleted]; }, "GPU outcome did not publish independently", completion);
    const bool tooEarly = !dispatch_semaphore_wait(orderedCompleted, dispatch_time(DISPATCH_TIME_NOW, 50 * NSEC_PER_MSEC));
    dispatch_semaphore_signal(scheduledRelease);
    require(!tooEarly && !dispatch_semaphore_wait(orderedCompleted, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC)) &&
            observedScheduled->load(), "custom completion must run after scheduled handler returns");

    auto target = dispatch_queue_create("org.droidvm.test.target", DISPATCH_QUEUE_SERIAL);
    auto child = dispatch_queue_create_with_target("org.droidvm.test.child", DISPATCH_QUEUE_SERIAL, target);
    ((void (*)(id, SEL, dispatch_queue_t))objc_msgSend)(queue, sel_registerName("setCompletionQueue:"), child);
    auto empty = [queue commandBuffer];
    boundedWait(^{
        [empty commit];
        [empty waitUntilCompleted];
    }, "empty callback stranded behind its serial target", target);
    require(empty.status == MTLCommandBufferStatusCompleted, "handler-free command failed");
    puts("Scheduled signals progressed independently, completed handlers ran FIFO, nested and target waits returned");
}

// Bound the entire dependency cycle, including code before the first
// Metal wait. Propagate host assertions back to main.
void withinTwoSeconds(dispatch_block_t exercise)
{
    auto done = dispatch_semaphore_create(0);
    __block std::exception_ptr failure;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        @autoreleasepool {
            try { exercise(); }
            catch (...) { failure = std::current_exception(); }
        }
        dispatch_semaphore_signal(done);
    });
    require(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC)),
            "Direct dependency cycle exceeded two seconds");
    if (failure)
        std::rethrow_exception(failure);
}

BOOL submitToFIFO(id command)
{
    return ((BOOL (*)(id, SEL))objc_msgSend)(command, sel_registerName("commitAndWaitUntilSubmitted"));
}

bool resourceComplete(id resource)
{
    return ((BOOL (*)(id, SEL))objc_msgSend)(resource, sel_registerName("isComplete"));
}

void waitResource(id resource)
{
    ((void (*)(id, SEL))objc_msgSend)(resource, sel_registerName("waitUntilComplete"));
}

void commitAndWaitUntilSubmittedCase(id<MTLDevice> device)
{
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLBuffer> buf = [device newBufferWithLength:64 options:shared];
    auto gate = [device newSharedEvent];
    id<MTLSharedEvent> event = [device newSharedEvent];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    ((void (*)(id, SEL, NSString*))objc_msgSend)(cb, sel_registerName("pushDebugGroup:"), @"ws-spi");
    ((void (*)(id, SEL))objc_msgSend)(cb, sel_registerName("popDebugGroup"));
    ((void (*)(id, SEL, BOOL))objc_msgSend)(cb, sel_registerName("setStatEnabled:"), YES);
    ((void (*)(id, SEL, uint64_t))objc_msgSend)(cb, sel_registerName("setStatLocations:"), 2);
    ((void (*)(id, SEL, uint64_t))objc_msgSend)(cb, sel_registerName("setStatOptions:"), 3);
    [cb encodeWaitForEvent:gate value:2];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit fillBuffer:buf range:NSMakeRange(0, 64) value:0x42];
    [blit endEncoding];
    auto* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                width:16 height:16 mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = [device newTextureWithDescriptor:td];
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    [[cb renderCommandEncoderWithDescriptor:pass] endEncoding];
    ((void (*)(id, SEL, id, uint64_t, uint64_t))objc_msgSend)(
        cb, sel_registerName("encodeSignalEvent:value:agentMask:"), event, 7, 1);

    const auto before = readStats();
    __block BOOL submitted = NO;
    __block BOOL gated = NO;
    auto returned = dispatch_semaphore_create(0);
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
        submitted = submitToFIFO(cb);
        const auto snapshot = readStats();
        gated = cb.status >= MTLCommandBufferStatusCommitted && cb.status <= MTLCommandBufferStatusScheduled &&
                snapshot.blits == before.blits && snapshot.renders == before.renders && !event.signaledValue;
        // Only this caller can open the gate, and only after FIFO acceptance.
        gate.signaledValue = 2;
        dispatch_semaphore_signal(returned);
    });
    require(!dispatch_semaphore_wait(returned, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC)) &&
            submitted && gated, "submission waited for execution or returned before FIFO acceptance");
    boundedWait(^{ [cb waitUntilCompleted]; }, "submitted command did not retire");
    const auto after = readStats();
    require(cb.status == MTLCommandBufferStatusCompleted && after.blits > before.blits &&
            after.renders == before.renders + 1 && static_cast<const uint8_t*>(buf.contents)[0] == 0x42 &&
            event.signaledValue == 7,
            "submitted buffer did not execute blit, render and masked event signal");

    // A command buffer that fails (open encoder at commit) must return NO.
    id<MTLCommandBuffer> failing = [queue commandBuffer];
    id<MTLBlitCommandEncoder> openBlit = [failing blitCommandEncoder];
    (void)openBlit;
    __block BOOL failedSubmitted = YES;
    boundedWait(^{
        failedSubmitted = submitToFIFO(failing);
        [failing waitUntilCompleted];
    }, "failed command did not retire");
    require(!failedSubmitted && failing.status == MTLCommandBufferStatusError,
            "commitAndWaitUntilSubmitted did not return NO for a failed command buffer");
    // The replay's validation happens on the worker, after markScheduled. (A refused draw loses itself only.)
    auto refused = [queue commandBuffer];
    auto draw = [refused renderCommandEncoderWithDescriptor:pass];
    [draw memoryBarrierWithScope:MTLBarrierScope(1ull << 40) afterStages:MTLRenderStageFragment
                    beforeStages:MTLRenderStageFragment];
    [draw endEncoding];
    require(draw && !refused.error, "an invalid barrier must reach deferred render validation");
    boundedWait(^{
        submitted = submitToFIFO(refused);
        [refused waitUntilCompleted];
    }, "render refusal stranded completion");
    require(submitted && refused.status == MTLCommandBufferStatusError && refused.error &&
            readStats().renders == after.renders, "deferred rejection lost its execution error");
    // Run the submitting caller on both callback destinations. In each
    // case the caller itself must be able to signal after submission.
    for (bool custom : {false, true}) {
        auto q = [device newCommandQueue];
        if (custom) {
            auto completion = dispatch_queue_create("direct.test.submission", DISPATCH_QUEUE_SERIAL);
            ((void (*)(id, SEL, dispatch_queue_t))objc_msgSend)(q, sel_registerName("setCompletionQueue:"), completion);
        }
        auto head = [q commandBuffer];
        auto nested = [q commandBuffer];
        auto release = [device newSharedEvent];
        [nested encodeWaitForEvent:release value:1];
        __block BOOL accepted = NO;
        [head addCompletedHandler:^(id<MTLCommandBuffer>) {
            accepted = submitToFIFO(nested);
            release.signaledValue = 1;
        }];
        finish(head);
        [nested waitUntilCompleted];
        require(accepted && nested.status == MTLCommandBufferStatusCompleted, "callback submission stalled its signal");
    }
    puts("FIFO acceptance preceded the CPU signal, immediate and deferred failures reported separately");
}

void renderSurfaceSubmissionCase(id<MTLDevice> device)
{
    NSDictionary* properties = @{(id)kIOSurfaceWidth: @64, (id)kIOSurfaceHeight: @64,
        (id)kIOSurfaceBytesPerRow: @256, (id)kIOSurfaceBytesPerElement: @4,
        (id)kIOSurfacePixelFormat: @((OSType)'BGRA')};
    auto surface = CFBridgingRelease(IOSurfaceCreate((__bridge CFDictionaryRef)properties));
    auto* descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                         width:64 height:64 mipmapped:NO];
    descriptor.usage = MTLTextureUsageRenderTarget;
    descriptor.storageMode = MTLStorageModeShared;
    auto target = [device newTextureWithDescriptor:descriptor iosurface:(__bridge IOSurfaceRef)surface plane:0];
    auto pixels = ((id<MTLBuffer> (*)(id, SEL, IOSurfaceRef))objc_msgSend)(
        device, sel_registerName("newBufferWithIOSurface:"), (__bridge IOSurfaceRef)surface);
    auto queue = [device newCommandQueue];
    require(target && pixels && queue, "create held IOSurface render queue");
    const auto make = [&](uint8_t value, id<MTLSharedEvent> gate = nil) {
        auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        auto command = [queue commandBuffer];
        if (gate)
            [command encodeWaitForEvent:gate value:1];
        [[command renderCommandEncoderWithDescriptor:pass] endEncoding];
        auto blit = [command blitCommandEncoder];
        [blit fillBuffer:pixels range:NSMakeRange(0, 4) value:value];
        [blit endEncoding];
        return command;
    };
    auto first = make(0x25);
    auto second = make(0x90);
    auto signal = [device newSharedEvent];
    [first encodeSignalEvent:signal value:1];
    auto scheduled = dispatch_semaphore_create(0);
    [first addScheduledHandler:^(id<MTLCommandBuffer>) { dispatch_semaphore_signal(scheduled); }];
    const auto before = readStats();
    auto releaseFence = symbol<decltype(&piano_phase3_host_release_fence)>("piano_phase3_host_release_fence");
    auto waitForFence = symbol<decltype(&piano_phase3_host_wait_for_fence)>("piano_phase3_host_wait_for_fence");
    // Always open the fixture gate on an assertion failure.
    std::shared_ptr<void> releaseOnExit(nullptr, [=](void*) { releaseFence(); });
    require(submitToFIFO(first), "first surface render reaches the kernel");
    auto waitReturned = std::make_shared<std::atomic<bool>>(false);
    std::thread waiter([first, waitReturned] {
        @autoreleasepool {
            [first waitUntilScheduled];
            waitReturned->store(true, std::memory_order_release);
        }
    });
    require(waitForFence() && dispatch_semaphore_wait(scheduled, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC)) == 0,
            "first surface render reached its held fence and scheduled handler");
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    const auto held = readStats();
    // A non-drawable CPU-readable IOSurface writer waits at waitUntilScheduled for completion. Whoever
    // then takes the surface is ordered after the GPU: other GPU work by the ring, a CPU reader by
    // IOSurfaceLock, which the kernel holds until the writer retired. No native IOSurface transaction is
    // published for WindowServer to wait on (ANALYSIS-submit85-1221).
    require(!waitReturned->load(std::memory_order_acquire) && held.renders == before.renders + 1 &&
            held.retired == before.retired && first.status == MTLCommandBufferStatusScheduled &&
            signal.signaledValue == 0 && !resourceComplete(target),
            "a non-drawable surface writer waits at waitUntilScheduled, while its GPU fence is outstanding");
    const auto readQueue = dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0);
    auto locked = dispatch_group_create();
    __block uint32_t lockedPixel = 0;
    const auto readLocked = ^{
        auto ref = (__bridge IOSurfaceRef)surface;
        if (IOSurfaceLock(ref, kIOSurfaceLockReadOnly, nullptr) == kIOReturnSuccess) {
            std::memcpy(&lockedPixel, IOSurfaceGetBaseAddress(ref), sizeof(lockedPixel));
            IOSurfaceUnlock(ref, kIOSurfaceLockReadOnly, nullptr);
        }
    };
    dispatch_group_async(locked, readQueue, readLocked);
    require(dispatch_group_wait(locked, dispatch_time(DISPATCH_TIME_NOW, 25 * NSEC_PER_MSEC)) != 0 &&
            readStats().surfaceLockWaits == before.surfaceLockWaits + 1,
            "a CPU lock of the surface waits for the submitted writer: its import and its write are declared");

    auto submitted = dispatch_group_create();
    __block BOOL secondAccepted = NO;
    dispatch_group_async(submitted, dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
        secondAccepted = submitToFIFO(second);
    });
    require(dispatch_group_wait(submitted, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC)) == 0 &&
            secondAccepted, "following surface submission waited for the first fence");
    const auto both = readStats();
    require(both.renders == before.renders + 2 && both.retired == before.retired && both.peakInFlight >= 2,
            "same queue submits its next render while the first job is still live");

    const auto area = MTLRegionMake2D(0, 0, 1, 1);
    auto reads = dispatch_group_create();
    __block uint32_t texturePixel = 0, surfacePixel = 0;
    dispatch_group_async(reads, readQueue, ^{
        [target getBytes:&texturePixel bytesPerRow:4 fromRegion:area mipmapLevel:0];
    });
    require(dispatch_group_wait(reads, dispatch_time(DISPATCH_TIME_NOW, 25 * NSEC_PER_MSEC)) != 0,
            "getBytes must wait for the committed IOSurface writes");
    releaseOnExit.reset();
    waiter.join();
    require(waitReturned->load(std::memory_order_acquire), "the surface waiter returned after the fence release");
    require(dispatch_group_wait(reads, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC)) == 0 &&
            texturePixel == 0x90909090, "getBytes must see the second commit's final pixels");
    require(dispatch_group_wait(locked, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC)) == 0 &&
            (lockedPixel == 0x25252525 || lockedPixel == 0x90909090),
            "the waiting CPU lock is granted with complete pixels, once the writer it found has retired");
    [second waitUntilScheduled];
    {
        auto ref = (__bridge IOSurfaceRef)surface;
        require(IOSurfaceLock(ref, kIOSurfaceLockReadOnly, nullptr) == kIOReturnSuccess, "lock scheduled IOSurface");
        std::memcpy(&surfacePixel, IOSurfaceGetBaseAddress(ref), sizeof(surfacePixel));
        IOSurfaceUnlock(ref, kIOSurfaceLockReadOnly, nullptr);
    }
    require(surfacePixel == texturePixel, "a CPU reader after waitUntilScheduled sees the final pixels");
    [first waitUntilCompleted];
    [second waitUntilCompleted];
    require(first.status == MTLCommandBufferStatusCompleted && second.status == MTLCommandBufferStatusCompleted &&
            resourceComplete(target) && signal.signaledValue == 1 && readStats().retired == before.retired + 4,
            "both completions release surface access after GPU retirement");

    auto gate = [device newSharedEvent];
    auto third = make(0xd2, gate);
    [third commit];
    const auto beforeRead = readStats();
    dispatch_group_async(reads, readQueue, ^{
        [target getBytes:&texturePixel bytesPerRow:4 fromRegion:area mipmapLevel:0];
    });
    const auto earlyRead = dispatch_group_wait(reads, dispatch_time(DISPATCH_TIME_NOW, 25 * NSEC_PER_MSEC)) == 0;
    const bool awaitingSubmit = readStats().renders == beforeRead.renders;
    gate.signaledValue = 1;
    require(!earlyRead && awaitingSubmit, "getBytes waits for a writer still in the frontend queue");
    require(dispatch_group_wait(reads, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC)) == 0 &&
            texturePixel == 0xd2d2d2d2, "getBytes sees the queued writer's pixels");
    [third waitUntilCompleted];
    puts("render-scheduled: surface waits complete, CPU locks held until the writers retired, pipelined commits from two threads, and final pixels at CPU readback");
}

void stage1ScheduledCase(id<MTLDevice> device, void* plugin)
{
    using ScheduleRead = int (*)(unsigned, char*, size_t);
    const auto readSchedule = reinterpret_cast<ScheduleRead>(dlsym(plugin, "piano_direct_schedule_stats"));
    require(readSchedule != nullptr, "read Stage 1 schedule counters");
    const auto counter = [&](unsigned cohort, std::string_view field) {
        char row[1536];
        const int bytes = readSchedule(cohort, row, sizeof(row));
        require(bytes > 0 && size_t(bytes) < sizeof(row), "complete schedule readout");
        const auto pos = std::string_view(row).find(field);
        require(pos != std::string_view::npos, "schedule counter is present");
        return std::strtoull(row + pos + field.size(), nullptr, 10);
    };
    auto tile = std::make_unique<PixelSurface>(64, 64, false);
    __weak id weakSurface = nil;
    id<MTLTexture> surface, target;
    @autoreleasepool {
        weakSurface = (__bridge id)tile->surface;
        auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                       width:64 height:64 mipmapped:NO];
        desc.usage = MTLTextureUsageRenderTarget;
        desc.storageMode = MTLStorageModeShared;
        // A drawable surface keeps waitUntilScheduled at submission while the fence is held.
        const SEL setDrawable = sel_registerName("setIsDrawable:");
        require([desc respondsToSelector:setDrawable], "Stage 1 descriptor isDrawable setter");
        ((void (*)(id, SEL, BOOL))objc_msgSend)(desc, setDrawable, YES);
        surface = [device newTextureWithDescriptor:desc iosurface:tile->surface plane:0];
        desc.storageMode = MTLStorageModePrivate;
        target = [device newTextureWithDescriptor:desc];
    }
    auto queue = [device newCommandQueue];
    require(surface && target && queue, "make Stage 1 render targets");
    const auto encode = [](id<MTLCommandBuffer> cb, id<MTLTexture> texture, MTLLoadAction load, MTLStoreAction store) {
        auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = texture;
        pass.colorAttachments[0].loadAction = load;
        pass.colorAttachments[0].storeAction = store;
        auto encoder = [cb renderCommandEncoderWithDescriptor:pass];
        require(encoder != nil, "encode Stage 1 pass");
        [encoder endEncoding];
    };
    auto release = symbol<decltype(&piano_phase3_host_release_fence)>("piano_phase3_host_release_fence");
    std::shared_ptr<void> releaseOnExit(nullptr, [=](void*) { release(); });
    auto finalReport = dispatch_semaphore_create(0);
    auto commands = [NSMutableArray<id<MTLCommandBuffer>> array];
    constexpr unsigned count = 8;
    const auto before = readStats();
    auto scheduleBefore = counter(3, " existing_issue=");
    auto callsBefore = counter(3, " wait_until_scheduled_us=");
    for (unsigned i = 0; i < count; ++i) {
        @autoreleasepool {
            auto cb = [queue commandBuffer];
            encode(cb, surface, MTLLoadActionClear, MTLStoreActionStore);
            encode(cb, target, MTLLoadActionClear, MTLStoreActionStore);
            [commands addObject:cb];
            ((void (*)(id, SEL, MTLCommandBufferHandler))objc_msgSend)(cb, sel_registerName("__waitUntilScheduledAsync:"),
                ^(id<MTLCommandBuffer>) { dispatch_semaphore_signal(finalReport); });
            [cb commit];
            withinTwoSeconds(^{ [cb waitUntilScheduled]; });
            const auto issued = readStats();
            require(cb.status == MTLCommandBufferStatusScheduled && issued.renders == before.renders + 2 * (i + 1) &&
                    issued.retired == before.retired, "Stage 1 reports after full issue while the fence is held");
            [cb waitUntilScheduled];
        }
    }
    require(counter(3, " existing_issue=") == scheduleBefore + count &&
            counter(3, " wait_until_scheduled_us=") == callsBefore + 2 * count, "Stage 1 issue reasons and both wait calls");
    for (unsigned i = 0; i < count; ++i)
        require(dispatch_semaphore_wait(finalReport, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC)) == 0,
                "early report releases pre-registered async waiter");
    surface = nil;
    tile.reset();
    @autoreleasepool {
        id retained = weakSurface;
        require(retained && IOSurfaceIsInUse((__bridge IOSurfaceRef)retained), "issue keeps the application's released surface resident");
    }
    releaseOnExit.reset();
    for (id<MTLCommandBuffer> cb in commands)
        finish(cb);
    // A completion wakeup can race the retire worker's autorelease pool.
    // Keep the lifetime assertion after that pool has had time to drain.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    for (;;) {
        @autoreleasepool {
            id retained = weakSurface;
            require(!retained || !IOSurfaceIsInUse((__bridge IOSurfaceRef)retained),
                    "retirement ended the GPU's surface use");
            if (!retained)
                break;
        }
        require(std::chrono::steady_clock::now() < deadline, "retirement releases the application's surface");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    puts("stage1-scheduled: eight serial issue reports, late and pre-registered waiters, and surface release after retirement");
}

void parkedLossCase(id<MTLDevice> device)
{
    auto q = [device newCommandQueue];
    auto gate = [device newSharedEvent];
    auto f = [device newFence];
    const size_t page = getpagesize();
    auto pages = mmap(nullptr, page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    require(pages != MAP_FAILED, "map parked loss alias");
    auto keep = std::shared_ptr<void>(pages, [page](void* p) { munmap(p, page); });
    auto release = ^(void*, NSUInteger) { (void)keep; };
    auto storage = [device newBufferWithBytesNoCopy:pages length:page options:shared deallocator:release];
    auto alias = [device newBufferWithBytesNoCopy:pages length:page options:shared deallocator:release];
    require(storage && alias, "import parked loss alias");
    auto producer = [q commandBuffer];
    [producer encodeWaitForEvent:gate value:1];
    auto write = [producer blitCommandEncoder];
    [write fillBuffer:storage range:NSMakeRange(0, 256) value:0x77];
    [write updateFence:f];
    [write endEncoding];
    [producer encodeWaitForEvent:gate value:2]; // Publish a prefix distinct from _done.
    [producer commit];
    auto follower = [q commandBuffer];
    [follower commit];
    auto consumer = [[device newCommandQueue] commandBuffer];
    auto read = [consumer blitCommandEncoder];
    [read waitForFence:f];
    [read endEncoding];
    [consumer commit];
    auto blockedQueue = [device newCommandQueue];
    auto hole = [blockedQueue commandBuffer];
    [hole enqueue];
    auto blocked = [blockedQueue commandBuffer];
    [blocked commit];
    finish([[device newCommandQueue] commandBuffer]);
    require(producer.status == MTLCommandBufferStatusScheduled && consumer.status == MTLCommandBufferStatusScheduled &&
            follower.status == MTLCommandBufferStatusCommitted && blocked.status == MTLCommandBufferStatusCommitted &&
            !resourceComplete(alias), "loss fixture did not park the producer and consumer");
    auto fault = [[device newCommandQueue] commandBuffer];
    auto blit = [fault blitCommandEncoder];
    [blit fillBuffer:[device newBufferWithLength:64 options:shared] range:NSMakeRange(0, 64) value:1];
    [blit endEncoding];
    const auto start = std::chrono::steady_clock::now();
    [fault commit]; // The interposer reports a disconnected device at WaitFence.
    waitResource(alias);
    for (id<MTLCommandBuffer> command in @[fault, producer, follower, consumer, blocked]) {
        [command waitUntilCompleted];
        require(command.status == MTLCommandBufferStatusError && command.error, "loss left committed work live");
        require(!command.GPUStartTime && !command.GPUEndTime, "device loss published GPU timestamps");
    }
    gate.signaledValue = 2;
    require(std::chrono::steady_clock::now() - start < std::chrono::seconds(1) &&
            hole.status == MTLCommandBufferStatusEnqueued && resourceComplete(storage) && resourceComplete(alias) &&
            readStats().blits == 1,
            "device loss leaked an access or ran work after loss");
    puts("Loss woke event, prefix, queue follower, enqueue hole and resource waiters");
}

void deallocatorWaitCase(id<MTLDevice> device)
{
    const size_t bytes = getpagesize();
    auto pages = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    require(pages != MAP_FAILED, "map deallocator fixture");
    auto alias = [device newBufferWithBytesNoCopy:pages length:bytes options:shared
        deallocator:^(void* address, NSUInteger size) { munmap(address, size); }];
    auto queue = [device newCommandQueue];
    auto command = [queue commandBuffer];
    auto nested = [queue commandBuffer];
    auto gate = [device newSharedEvent];
    [command encodeWaitForEvent:gate value:1];
    auto released = dispatch_semaphore_create(0);
    __block BOOL retired = NO, accepted = NO;
    @autoreleasepool {
        auto owner = [device newBufferWithBytesNoCopy:pages length:bytes options:shared
            deallocator:^(void*, NSUInteger) {
                waitResource(alias);
                retired = resourceComplete(alias);
                [command waitUntilCompleted];
                accepted = submitToFIFO(nested);
                [nested waitUntilScheduled];
                [nested waitUntilCompleted];
                ((void (*)(id, SEL))objc_msgSend)(queue, sel_registerName("finish"));
                accepted = accepted && nested.status == MTLCommandBufferStatusCompleted;
                dispatch_semaphore_signal(released);
            }];
        auto write = [command blitCommandEncoder];
        [write fillBuffer:owner range:NSMakeRange(0, bytes) value:0x63];
        [write endEncoding];
        [command commit];
    }
    require(alias && !resourceComplete(alias), "alias was not held through the gated fill");
    gate.signaledValue = 1;
    require(!dispatch_semaphore_wait(released, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC)) && retired && accepted,
            "retirement deallocator waited on itself or could not submit");
    [command waitUntilCompleted];
    [nested waitUntilCompleted];
    require(command.status == MTLCommandBufferStatusCompleted && nested.status == MTLCommandBufferStatusCompleted &&
            static_cast<const uint8_t*>(alias.contents)[0] == 0x63, "deallocator reentry lost the write or follower");
    puts("No-copy cleanup waited for its own GPU outcome and a same-queue follower");
}

void fencePrefixCase(id<MTLDevice> device)
{
    auto start = [device newSharedEvent];
    auto f = [device newFence], g = [device newFence];
    auto first = [[device newCommandQueue] commandBuffer];
    [first encodeWaitForEvent:start value:1];
    auto a = [first blitCommandEncoder];
    [a updateFence:g];
    [a endEncoding];
    [first commit];

    auto input = [device newBufferWithLength:64 options:shared];
    auto output = [device newBufferWithLength:64 options:shared];
    std::memset(input.contents, 0, 64);
    auto middle = [[device newCommandQueue] commandBuffer];
    auto b = [middle blitCommandEncoder];
    [b fillBuffer:input range:NSMakeRange(0, 64) value:0x42];
    [b updateFence:f];
    [b endEncoding];
    // No signal or other flush between these two encoders.
    auto tail = [middle blitCommandEncoder];
    [tail waitForFence:g];
    [tail endEncoding];
    [middle commit];

    auto last = [[device newCommandQueue] commandBuffer];
    auto c = [last blitCommandEncoder];
    [c waitForFence:f];
    [c copyFromBuffer:input sourceOffset:0 toBuffer:output destinationOffset:0 size:64];
    [c endEncoding];
    [last encodeSignalEvent:start value:1];
    finish(last);
    [first waitUntilCompleted];
    [middle waitUntilCompleted];
    require(first.status == MTLCommandBufferStatusCompleted && middle.status == MTLCommandBufferStatusCompleted &&
            start.signaledValue == 1 && static_cast<const uint8_t*>(output.contents)[0] == 0x42,
            "later fence wait overtook the producer blit");
    puts("Three queues completed the blit prefix before the external fence wait");
}

void renderBindingWaitCase(id<MTLDevice> device)
{
    auto gate = [device newSharedEvent];
    auto command = [[device newCommandQueue] commandBuffer];
    [command encodeWaitForEvent:gate value:1];
    auto* descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                        width:16 height:16 mipmapped:NO];
    descriptor.usage = MTLTextureUsageRenderTarget;
    auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = [device newTextureWithDescriptor:descriptor];
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    auto encoder = [command renderCommandEncoderWithDescriptor:pass];
    auto unused = [device newBufferWithLength:64 options:shared];
    auto replacement = [device newBufferWithLength:64 options:shared];
    require(encoder && unused && replacement, "render binding fixture allocation failed");
    [encoder setVertexBuffer:unused offset:0 atIndex:0];
    [encoder setVertexBuffer:replacement offset:0 atIndex:0];
    [encoder endEncoding];
    [command commit];
    waitResource(unused);
    gate.signaledValue = 1;
    [command waitUntilCompleted];
    require(command.status == MTLCommandBufferStatusCompleted && resourceComplete(unused) &&
            readStats().renders == 1, "unused render binding prevented its caller from opening the gate");
    puts("Replaced render binding released its caller in time to signal");
}

void parkedTimeoutCase(id<MTLDevice> device)
{
    auto q = [device newCommandQueue];
    auto hole = [q commandBuffer];
    [hole enqueue];
    auto fence = [device newFence];
    auto producer = [q commandBuffer];
    auto update = [producer blitCommandEncoder];
    [update updateFence:fence];
    [update endEncoding];
    [producer commit];
    auto consumer = [[device newCommandQueue] commandBuffer];
    auto wait = [consumer blitCommandEncoder];
    [wait waitForFence:fence];
    [wait endEncoding];
    [consumer commit];
    auto gate = [device newSharedEvent];
    auto stuck = [[device newCommandQueue] commandBuffer];
    [stuck encodeWaitForEvent:gate value:1];
    [stuck commit];
    finish([[device newCommandQueue] commandBuffer]);
    require(consumer.status == MTLCommandBufferStatusScheduled && stuck.status == MTLCommandBufferStatusScheduled,
            "parked waits blocked independent work");
    [stuck waitUntilCompleted];
    [producer waitUntilCompleted];
    [consumer waitUntilCompleted];
    require(stuck.status == MTLCommandBufferStatusError && producer.status == MTLCommandBufferStatusError &&
            consumer.status == MTLCommandBufferStatusError, "parked records escaped timeout");
    // Also check a waiter that first sees the failed point after release.
    auto late = [[device newCommandQueue] commandBuffer];
    auto after = [late blitCommandEncoder];
    [after waitForFence:fence];
    [after endEncoding];
    [late commit];
    [late waitUntilCompleted];
    require(late.status == MTLCommandBufferStatusError, "timed-out producer authorized a late consumer");
    gate.signaledValue = 1;
    finish(hole);
    finish([q commandBuffer]);
    puts("Unsignaled event, live enqueue hole and its published fence timed out without wedging the worker");
}

void fenceCase(id<MTLDevice> device)
{
    id<MTLFence> fence = [device newFence];
    require(fence != nil && fence.device == device && [fence conformsToProtocol:@protocol(MTLFence)],
            "newFence did not return a valid MTLFence");
    fence.label = @"ws-spi-fence";
    require([fence.label isEqualToString:@"ws-spi-fence"], "fence label lost");
    for (NSUInteger count : {NSUInteger(1), NSUInteger(2), NSUInteger(4), NSUInteger(8)}) {
        const BOOL got = ((BOOL (*)(id, SEL, NSUInteger))objc_msgSend)(
            device, sel_registerName("supportsSampleCount:"), count);
        require(got == [device supportsTextureSampleCount:count], "supportsSampleCount: diverged from supportsTextureSampleCount:");
    }

    id<MTLBuffer> buf = [device newBufferWithLength:64 options:shared];
    auto* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:16 height:16 mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [device newTextureWithDescriptor:td];

    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLCommandBuffer> cb = [queue commandBuffer];

    id<MTLBlitCommandEncoder> blit1 = [cb blitCommandEncoder];
    [blit1 fillBuffer:buf range:NSMakeRange(0, 32) value:0x3a];
    [blit1 updateFence:fence];
    [blit1 endEncoding];

    id<MTLComputeCommandEncoder> compute = [cb computeCommandEncoder];
    [compute waitForFence:fence];
    [compute updateFence:fence];
    [compute endEncoding];

    auto* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = tex;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> render = [cb renderCommandEncoderWithDescriptor:rp];
    [render waitForFence:fence beforeStages:MTLRenderStageFragment];
    ((void (*)(id, SEL, float))objc_msgSend)(render, sel_registerName("setLineWidth:"), 1.0f);
    [render setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
    ((void (*)(id, SEL, id, MTLResourceUsage))objc_msgSend)(
        render, sel_registerName("useResource:usage:"), buf, MTLResourceUsageRead);
    [render updateFence:fence afterStages:MTLRenderStageFragment];
    [render endEncoding];

    id<MTLBlitCommandEncoder> blit2 = [cb blitCommandEncoder];
    [blit2 waitForFence:fence];
    [blit2 copyFromBuffer:buf sourceOffset:0 toBuffer:buf destinationOffset:32 size:32];
    [blit2 endEncoding];

    [cb commit];
    boundedWait(^{ [cb waitUntilCompleted]; }, "in-buffer fence wait timed out");
    require(cb.status == MTLCommandBufferStatusCompleted, "in-buffer fence command failed");
    const auto* bytes = static_cast<const uint8_t*>(buf.contents);
    for (int i = 0; i < 64; ++i)
        require(bytes[i] == 0x3a, "fence-ordered blit/render/blit did not preserve buffer bytes");

    // A committed producer can yield at its own event or sit behind a busy
    // queue head. Its update must retire before its later wait for the reader.
    for (bool queued : {false, true}) {
        auto start = [device newSharedEvent];
        auto copied = [device newSharedEvent];
        auto head = queued ? [queue commandBuffer] : nil;
        auto producer = [queue commandBuffer];
        auto consumer = [[device newCommandQueue] commandBuffer];
        auto output = [device newBufferWithLength:64 options:shared];
        std::memset(buf.contents, 0, 64);
        [(head ?: producer) encodeWaitForEvent:start value:1];
        [head commit];
        __weak id<MTLFence> held;
        @autoreleasepool {
            auto dependency = [device newFence];
            held = dependency;
            auto reader = [consumer blitCommandEncoder];
            [reader waitForFence:dependency];
            [reader copyFromBuffer:buf sourceOffset:0 toBuffer:output destinationOffset:0 size:64];
            [reader endEncoding];
            [consumer encodeSignalEvent:copied value:1];
            auto writer = [producer blitCommandEncoder];
            [writer fillBuffer:buf range:NSMakeRange(0, 64) value:0x5a];
            [writer updateFence:dependency];
            [writer endEncoding];
            [producer encodeWaitForEvent:copied value:1];
        }
        [producer commit];
        [consumer commit];
        // A third queue can only run once the consumer yields the worker.
        auto probe = [[device newCommandQueue] commandBuffer];
        [probe commit];
        boundedWait(^{ [probe waitUntilCompleted]; }, "fence blocked the device worker");
        require(probe.status == MTLCommandBufferStatusCompleted && !copied.signaledValue && held,
                "consumer overtook a deferred fence producer or lost its fence");
        start.signaledValue = 1;
        require([copied waitUntilSignaledValue:1 timeoutMS:5000], "producer held the update past its next wait");
        boundedWait(^{
            [head waitUntilCompleted];
            [producer waitUntilCompleted];
            [consumer waitUntilCompleted];
        }, "deferred fence pair did not retire");
        require((!head || head.status == MTLCommandBufferStatusCompleted) &&
                producer.status == MTLCommandBufferStatusCompleted && consumer.status == MTLCommandBufferStatusCompleted &&
                !held, "deferred fence pair failed or leaked its fence");
        for (int i = 0; i < 64; ++i)
            require(static_cast<const uint8_t*>(output.contents)[i] == 0x5a, "fence consumer copied stale bytes");
    }
    puts("newFence + updateFence/waitForFence passed across blit, compute and render encoders");
}

void resourceAliasChecks(id<MTLDevice> device)
{
    auto* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:32 height:32 mipmapped:YES];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget | MTLTextureUsagePixelFormatView;
    id<MTLTexture> base = [device newTextureWithDescriptor:td];
    require(base != nil && base.mipmapLevelCount == 6, "base mipmapped texture creation failed");

    auto srgb = [base newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm_sRGB];
    auto mip1View = [srgb newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm textureType:MTLTextureType2D
                                                levels:NSMakeRange(1, 1) slices:NSMakeRange(0, 1)];
    require(srgb && mip1View, "create resource alias fixtures");

    // Resource SPI checks: unique IDs, aliasing, process/owner, swizzle, metadata.
    auto u64 = [](id obj, const char* name) {
        return ((uint64_t (*)(id, SEL))objc_msgSend)(obj, sel_registerName(name));
    };
    auto flag = [](id obj, const char* name) {
        return bool(((BOOL (*)(id, SEL))objc_msgSend)(obj, sel_registerName(name)));
    };
    require(u64(base, "allocationID") != 0 && u64(base, "allocationID") == u64(base, "uniqueIdentifier") &&
            u64(srgb, "allocationID") != u64(base, "allocationID"),
            "texture allocationID/uniqueIdentifier uniqueness");
    id<MTLBuffer> distinctBuf = [device newBufferWithLength:256 options:shared];
    id<MTLResource> aliasList[1] = {base};
    id<MTLResource> mixedList[2] = {base, distinctBuf};
    require(((BOOL (*)(id, SEL, id))objc_msgSend)(srgb, sel_registerName("doesAliasResource:"), base) &&
            !((BOOL (*)(id, SEL, id))objc_msgSend)(srgb, sel_registerName("doesAliasResource:"), distinctBuf) &&
            ((BOOL (*)(id, SEL, const id*, NSUInteger))objc_msgSend)(srgb, sel_registerName("doesAliasAnyResources:count:"), mixedList, 2) &&
            !((BOOL (*)(id, SEL, const id*, NSUInteger))objc_msgSend)(srgb, sel_registerName("doesAliasAllResources:count:"), mixedList, 2) &&
            ((BOOL (*)(id, SEL, const id*, NSUInteger))objc_msgSend)(srgb, sel_registerName("doesAliasAllResources:count:"), aliasList, 1),
            "doesAliasResource* checks failed");
    require(!flag(base, "isPurgeable") && !flag(base, "isDrawable") && !flag(base, "isCompressed") &&
            !flag(base, "isSparse") && !flag(base, "allowGPUOptimizedContents") &&
            ((int (*)(id, SEL))objc_msgSend)(base, sel_registerName("responsibleProcess")) == getpid() &&
            ((int (*)(id, SEL, uint32_t))objc_msgSend)(base, sel_registerName("setOwnerWithIdentity:"), 0) == 0 &&
            u64(distinctBuf, "bufferOffset") == 0 &&
            ((void* (*)(id, SEL))objc_msgSend)(distinctBuf, sel_registerName("virtualAddress")) == (void*)(uintptr_t)distinctBuf.gpuAddress,
            "resource/texture/buffer SPI answers mismatch");
    for (id resource in @[base, distinctBuf]) {
        require(((int (*)(id, SEL, uint32_t))objc_msgSend)(resource, sel_registerName("setOwnerWithIdentity:"), 1)
                    == KERN_NOT_SUPPORTED &&
                ((int (*)(id, SEL))objc_msgSend)(resource, sel_registerName("responsibleProcess")) == getpid(),
                "unavailable owner transfer reported success or changed attribution");
    }
    const auto sw = base.swizzle;
    require(sw.red == MTLTextureSwizzleRed && sw.green == MTLTextureSwizzleGreen &&
            sw.blue == MTLTextureSwizzleBlue && sw.alpha == MTLTextureSwizzleAlpha,
            "default texture swizzle is not identity");
    id<MTLSamplerState> sampler = [device newSamplerStateWithDescriptor:[MTLSamplerDescriptor new]];
    require(u64(sampler, "pixelFormat") == 0 && u64(sampler, "uniqueIdentifier") != 0,
            "sampler SPI answers mismatch");
    id<MTLSharedEvent> sev = [device newSharedEvent];
    require(!flag(sev, "supportsRollback"), "shared event supportsRollback should be NO");
    auto mip0View = [base newTextureViewWithPixelFormat:base.pixelFormat textureType:MTLTextureType2D
                                               levels:NSMakeRange(0, 1) slices:NSMakeRange(0, 1)];
    auto commands = [[device newCommandQueue] commandBuffer];
    [commands encodeWaitForEvent:sev value:1];
    auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = base;
    pass.colorAttachments[0].level = 1;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    auto render = [commands renderCommandEncoderWithDescriptor:pass];
    ((void (*)(id, SEL, id, MTLResourceUsage))objc_msgSend)(
        render, sel_registerName("useResource:usage:"), distinctBuf, MTLResourceUsageRead);
    [render endEncoding];
    [commands commit];
    require(render && mip0View && flag(mip0View, "isComplete") && !flag(mip1View, "isWriteComplete") &&
            !flag(srgb, "isComplete") && !flag(distinctBuf, "isComplete") && flag(distinctBuf, "isWriteComplete"),
            "render access did not distinguish the attachment mip and declared reader");
    sev.signaledValue = 1;
    boundedWait(^{ [commands waitUntilCompleted]; }, "render mip wait timed out");
    require(commands.status == MTLCommandBufferStatusCompleted && flag(mip1View, "isComplete") &&
            flag(distinctBuf, "isComplete"), "render mip access did not retire");
    puts("Resource aliases, mip access retirement and SPI answers passed");
}

void resourceWaitUntilCompleteCase(id<MTLDevice> device)
{
    resourceAliasChecks(device);
    auto flag = [](id obj, const char* name) {
        return bool(((BOOL (*)(id, SEL))objc_msgSend)(obj, sel_registerName(name)));
    };
    auto waitComplete = [](id obj) {
        ((void (*)(id, SEL))objc_msgSend)(obj, sel_registerName("waitUntilComplete"));
    };

    const size_t page = getpagesize();
    auto* pages = static_cast<uint8_t*>(mmap(nullptr, page * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0));
    require(pages != MAP_FAILED, "map no-copy alias fixture");
    auto keep = std::shared_ptr<void>(pages, [page](void* p) { munmap(p, page * 2); });
    auto release = ^(void*, NSUInteger) { (void)keep; };
    auto whole = [device newBufferWithBytesNoCopy:pages length:page * 2 options:shared deallocator:release];
    auto first = [device newBufferWithBytesNoCopy:pages length:page options:shared deallocator:release];
    auto second = [device newBufferWithBytesNoCopy:pages + page length:page options:shared deallocator:release];
    auto aliases = [](id a, id b) {
        return ((BOOL (*)(id, SEL, id))objc_msgSend)(a, sel_registerName("doesAliasResource:"), b);
    };
    id<MTLResource> parts[] = {first, second};
    require(whole && first && second && aliases(whole, second) && aliases(second, whole) && !aliases(first, second) &&
            ((BOOL (*)(id, SEL, const id*, NSUInteger))objc_msgSend)(whole, sel_registerName("doesAliasAllResources:count:"), parts, 2) &&
            ((BOOL (*)(id, SEL, const id*, NSUInteger))objc_msgSend)(whole, sel_registerName("doesAliasAnyResources:count:"), parts, 2),
            "overlapping or adjacent no-copy ranges misclassified");
    auto* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                width:16 height:4 mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    auto left = [whole newTextureWithDescriptor:td offset:0 bytesPerRow:256];
    auto right = [whole newTextureWithDescriptor:td offset:page bytesPerRow:256];
    require(left && right && !aliases(left, right) && aliases(second, right) && !aliases(second, left),
            "linear texture ranges ignored their buffer offsets");
    auto implicit = [(id<NAMHostBufferSPI>)whole newTextureViewWithDescriptor:td];
    require(implicit && implicit.buffer == whole && aliases(implicit, left) && !aliases(implicit, right),
            "buffer view with implicit pitch did not alias the first plane");

    id<MTLBuffer> src = [device newBufferWithLength:4096 options:shared];
    id<MTLBuffer> dst = [device newBufferWithLength:4096 options:shared];
    std::memset(src.contents, 0x5c, 4096);
    std::memset(dst.contents, 0x00, 4096);
    require(flag(dst, "isComplete") && flag(dst, "isWriteComplete"),
            "idle resource did not report isComplete/isWriteComplete YES");

    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLCommandBuffer> cb1 = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit1 = [cb1 blitCommandEncoder];
    [blit1 copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:4096];
    [blit1 endEncoding];
    [cb1 commit];

    // Wait via the resource SPI instead of [cb1 waitUntilCompleted].
    boundedWait(^{ waitComplete(dst); }, "copy destination wait timed out");
    require(std::memcmp(dst.contents, src.contents, 4096) == 0,
            "resource waitUntilComplete returned before committed blit finished");
    require(flag(dst, "isComplete") && flag(dst, "isWriteComplete"),
            "resource still incomplete after waitUntilComplete");

    // Gate a second blit behind a shared event to verify isComplete == NO while pending.
    id<MTLSharedEvent> gate = [device newSharedEvent];
    id<MTLCommandBuffer> cb2 = [queue commandBuffer];
    [cb2 encodeWaitForEvent:gate value:1];
    id<MTLBlitCommandEncoder> blit2 = [cb2 blitCommandEncoder];
    [blit2 fillBuffer:dst range:NSMakeRange(0, 4096) value:0xa7];
    [blit2 endEncoding];
    [cb2 commit];
    require(!flag(dst, "isComplete") && !flag(dst, "isWriteComplete"),
            "resource reported complete while a committed blit was pending");
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_MSEC),
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        gate.signaledValue = 1;
    });
    boundedWait(^{ waitComplete(dst); }, "event-gated fill wait timed out");
    require(static_cast<const uint8_t*>(dst.contents)[0] == 0xa7 &&
            static_cast<const uint8_t*>(dst.contents)[4095] == 0xa7 &&
            flag(dst, "isComplete") && flag(dst, "isWriteComplete"),
            "resource waitUntilComplete did not wait for event-gated committed blit");

    // Waiting for an untouched buffer or a disjoint page must not strand
    // the thread responsible for signaling the copy. The source is read only.
    auto pending = [queue commandBuffer];
    [pending encodeWaitForEvent:gate value:2];
    auto copy = [pending blitCommandEncoder];
    [copy copyFromBuffer:src sourceOffset:0 toBuffer:whole destinationOffset:page size:4096];
    [copy endEncoding];
    [pending commit];
    boundedWait(^{
        waitComplete(dst);
        waitComplete(first);
        waitComplete(left);
    }, "unrelated resource wait stranded the event signal");
    require(flag(dst, "isComplete") && flag(dst, "isWriteComplete") &&
            flag(first, "isComplete") && flag(left, "isWriteComplete") &&
            !flag(src, "isComplete") && flag(src, "isWriteComplete") &&
            !flag(whole, "isWriteComplete") && !flag(second, "isComplete") && !flag(right, "isWriteComplete"),
            "pending copy did not distinguish readers, writers and disjoint ranges");
    auto entered = dispatch_semaphore_create(0);
    auto returned = dispatch_semaphore_create(0);
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
        dispatch_semaphore_signal(entered);
        waitComplete(second);
        dispatch_semaphore_signal(returned);
    });
    require(!dispatch_semaphore_wait(entered, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)),
            "alias waiter did not start");
    const bool early = !dispatch_semaphore_wait(returned, dispatch_time(DISPATCH_TIME_NOW, 100 * NSEC_PER_MSEC));
    gate.signaledValue = 2;
    require(!early && !dispatch_semaphore_wait(returned, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)),
            "overlapping import wait escaped the gate or failed to retire");
    require(pending.status == MTLCommandBufferStatusCompleted && flag(src, "isComplete") &&
            flag(second, "isWriteComplete") && !std::memcmp(second.contents, src.contents, 4096),
            "copy did not retire its storage accesses or publish the aliased bytes");

    auto textureCopy = [queue commandBuffer];
    [textureCopy encodeWaitForEvent:gate value:3];
    auto rows = [textureCopy blitCommandEncoder];
    [rows copyFromTexture:right sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(16, 4, 1) toBuffer:whole destinationOffset:0
   destinationBytesPerRow:256 destinationBytesPerImage:1024];
    [rows endEncoding];
    [textureCopy commit];
    require(!flag(second, "isComplete") && flag(second, "isWriteComplete") &&
            !flag(first, "isWriteComplete"), "texture blit did not track aliased read and write rows");
    gate.signaledValue = 3;
    boundedWait(^{ waitComplete(first); }, "texture blit resource wait timed out");
    require(flag(second, "isComplete") && flag(first, "isWriteComplete") &&
            pages[3 * 256 + 63] == 0x5c && pages[3 * 256 + 64] == 0,
            "texture blit did not retire its rows or changed destination padding");
    puts("Resource waitUntilComplete/isComplete/isWriteComplete synchronized committed blits");
}

void wsSpiCase(id<MTLDevice> device)
{
    completionQueueCase(device);
    commitAndWaitUntilSubmittedCase(device);
    fenceCase(device);
    resourceWaitUntilCompleteCase(device);
}

void coreImageInnerGorSDAGCase(id<MTLDevice> device)
{
    const char* directory = getenv("PIANO_REAL_CI_METALLIB_DIR");
    if (!directory || !*directory) {
        puts("SKIP ci-innergors-dag: PIANO_REAL_CI_METALLIB_DIR is not set (real Apple metallibs unavailable)");
        return;
    }
    auto path = [&](NSString* name) {
        return [[@(directory) stringByStandardizingPath] stringByAppendingPathComponent:name];
    };
    using HashStats = void (*)(uint64_t*, uint64_t*);
    auto hashStats = symbol<HashStats>("piano_nam_air_hash_stats");
    uint64_t initialContainers, initialBytes;
    hashStats(&initialContainers, &initialBytes);
    NSData* stdlibBytes = [NSData dataWithContentsOfFile:path(@"ci_stdlib_stitchable.metallib")];
    NSData* kernelBytes = [NSData dataWithContentsOfFile:path(@"ci_filters.metallib")];
    NSData* wrapperBytes = [NSData dataWithContentsOfFile:path(@"ci_uberwrapper.metallib")];
    NSData* stitchableBytes = [NSData dataWithContentsOfFile:path(@"ci_filters_stitchable.metallib")];
    require(stdlibBytes.length && kernelBytes.length && wrapperBytes.length && stitchableBytes.length,
            "read real CoreImage kernel, wrapper, and stitchable metallibs");
    id<MTLLibrary> stdlib = library(device, path(@"ci_stdlib_stitchable.metallib").fileSystemRepresentation);
    // CoreImage loads the precompiled kernels before the uberwrapper fallback and the stitchable
    // implementation. Preserve that order: the registry lookup must select DAG-stitchable AIR.
    id<MTLLibrary> kernels = library(device, path(@"ci_filters.metallib").fileSystemRepresentation);
    id<MTLLibrary> wrapper = library(device, path(@"ci_uberwrapper.metallib").fileSystemRepresentation);
    id<MTLLibrary> stitchable = library(device, path(@"ci_filters_stitchable.metallib").fileSystemRepresentation);
    uint64_t containers, bytes;
    hashStats(&containers, &bytes);
    require(containers - initialContainers == 4 &&
            bytes - initialBytes == stdlibBytes.length + kernelBytes.length + wrapperBytes.length + stitchableBytes.length,
            "each real input metallib was not hashed exactly once");

    auto compile = [&](NSString* entry, NSString* dag, NSArray<id<MTLFunction>>* functions) {
        NSError* error = nil;
        auto result = [(NSObject*)device newLibraryWithDAG:dag functions:functions error:&error];
        if (!result) {
            std::string message = error.localizedDescription.UTF8String ?: "newLibraryWithDAG returned nil";
            fprintf(stderr, "FAIL ci-innergors-dag entry=%s error=%s\n", entry.UTF8String, message.c_str());
            throw std::runtime_error(message);
        }
        require(!error, "successful real DAG returned an error");
        return result;
    };
    auto functionsFor = [&](NSString* entry) {
        NSArray<NSString*>* names = @[@"_ci_early_out", @"_ci_init_destcoord", @"_ci_read_pixel", entry, @"_ci_write_pixel"];
        auto* functions = [NSMutableArray<id<MTLFunction>> arrayWithCapacity:names.count];
        for (NSString* name in names) {
            const bool helper = [name hasPrefix:@"_ci_"];
            id<MTLLibrary> source = helper ? stdlib : wrapper;
            id<MTLFunction> function = [source newFunctionWithName:name];
            require(function != nil, "real CoreImage function did not resolve through the actual lookup path");
            require(!helper || function.functionType == MTLFunctionTypeVisible,
                    "real CoreImage TYPE 4 stitchable helper did not resolve");
            [functions addObject:function];
        }
        return [functions copy];
    };

    // Exact ci_innerGorS/ci_outerGorS DAGs and constant-buffer offsets from the
    // pad2 iconservicesagent log (S48 gate, 2026-12-17 06:47).
    NSString* inner = @"DAGS {\n"
        "ci_innerGorS {\n"
        "KERNEL;\n"
        "NODE(node_0) : FUNCTION(_ci_early_out), BUILTIN(THREAD_POSITION_IN_GRID), *BUFFER_ADDR(BUFFER(CONSTANT, 0), 16);\n"
        "NODE(node_1) : EARLY_RETURN, NODE(node_0);\n"
        "NODE(node_2) : FUNCTION(_ci_init_destcoord), BUILTIN(THREAD_POSITION_IN_GRID), *BUFFER_ADDR(BUFFER(CONSTANT, 0), 0), *BUFFER_ADDR(BUFFER(CONSTANT, 0), 16), *NODE(node_0);\n"
        "NODE(node_3) : FUNCTION(_ci_read_pixel), TEXTURE(1), SAMPLER(0), NODE(node_2), *BUFFER_ADDR(BUFFER(CONSTANT, 0), 80), *NODE(node_0);\n"
        "NODE(node_4) : FUNCTION(_innerGorS), NODE(node_3), *BUFFER_ADDR(BUFFER(CONSTANT, 0), 128), *BUFFER_ADDR(BUFFER(CONSTANT, 0), 144), NODE(node_2), *NODE(node_0);\n"
        "NODE(node_5) : FUNCTION(_ci_write_pixel), TEXTURE(0), NODE(node_4), BUILTIN(THREAD_POSITION_IN_GRID), *BUFFER_ADDR(BUFFER(CONSTANT, 0), 0), *NODE(node_0);\n"
        "}\n"
        "}";
    auto innerFunctions = functionsFor(@"_innerGorS");
    auto first = compile(@"_innerGorS", inner, innerFunctions);
    printf("ci-innergors-dag: first library functions=%s\n", first.functionNames.description.UTF8String);
    hashStats(&containers, &bytes);
    auto repeated = compile(@"_innerGorS", inner, innerFunctions);
    uint64_t repeatedContainers, repeatedBytes;
    hashStats(&repeatedContainers, &repeatedBytes);
    require(repeated && repeatedContainers == containers && repeatedBytes == bytes,
            "repeated real DAG rehashed an input or output library");

    NSString* outer = [inner stringByReplacingOccurrencesOfString:@"innerGorS" withString:@"outerGorS"];
    auto outerFunctions = functionsFor(@"_outerGorS");
    auto outerLibrary = compile(@"_outerGorS", outer, outerFunctions);
    require(outerLibrary != nil, "outerGorS DAG did not compile");
    require([(id<MTLFunction>)innerFunctions[3] functionType] == MTLFunctionTypeVisible &&
            [(id<MTLFunction>)outerFunctions[3] functionType] == MTLFunctionTypeVisible,
            "CoreImage fallback did not select the TYPE 4 stitchable functions");
    require([kernels newFunctionWithName:@"_innerGorS"].functionType == 4 &&
            [stitchable newFunctionWithName:@"_innerGorS"].functionType == MTLFunctionTypeVisible,
            "own-library precompiled or stitchable lookup changed");
    printf("PASS ci-innergors-dag: real inner/outer DAGs; repeated-DAG hash delta=0; input hashes=4 (%s)\n", directory);
}

struct WholePathLibraryRedirect {
    Method method = nullptr;
    IMP original = nullptr;
};

// MPS asks the device for its framework's default.metallib. Replace only that
// URL, in this test process, with the same relative path below the pulled pad2
// MetalPerformanceShaders.framework root. No Apple bytes enter the repository.
WholePathLibraryRedirect redirectWholePathLibraries(id device, NSString* root)
{
    WholePathLibraryRedirect redirect;
    SEL selector = @selector(newLibraryWithURL:error:);
    redirect.method = class_getInstanceMethod(object_getClass(device), selector);
    require(redirect.method != nullptr, "whole-path newLibraryWithURL method");
    using LibraryURL = id<MTLLibrary> (*)(id, SEL, NSURL*, NSError**);
    redirect.original = method_getImplementation(redirect.method);
    auto original = reinterpret_cast<LibraryURL>(redirect.original);
    IMP replacement = imp_implementationWithBlock(^id<MTLLibrary>(id self, NSURL* url, NSError** error) {
        printf("ci-mps-blur-wholepath: library request=%s\n", url.path.fileSystemRepresentation);
        constexpr NSString* marker = @"/MetalPerformanceShaders.framework/";
        NSRange found = [url.path rangeOfString:marker];
        if (root.length && found.location != NSNotFound) {
            NSString* tail = [url.path substringFromIndex:found.location + marker.length];
            NSArray<NSString*>* parts = tail.pathComponents;
            NSString* framework = nil;
            for (NSString* part in parts)
                if ([part hasSuffix:@".framework"]) { framework = part; break; }
            if (framework) {
                NSString* relative = [NSString stringWithFormat:@"Versions/A/Frameworks/%@/Versions/A/Resources/%@",
                                      framework, url.lastPathComponent];
                NSString* candidate = [root stringByAppendingPathComponent:relative];
                if ([NSFileManager.defaultManager fileExistsAtPath:candidate]) {
                    ++wholePathRealLibraries;
                    printf("ci-mps-blur-wholepath: real library=%s\n", candidate.fileSystemRepresentation);
                    url = [NSURL fileURLWithPath:candidate];
                }
            }
        }
        return original(self, selector, url, error);
    });
    method_setImplementation(redirect.method, replacement);
    return redirect;
}

void restoreWholePathLibraries(WholePathLibraryRedirect redirect)
{
    if (redirect.method)
        method_setImplementation(redirect.method, redirect.original);
}

std::vector<uint8_t> wholePathGaussian(id<MTLDevice> device, const std::vector<uint8_t>& input,
                                       unsigned width, unsigned height, bool direct)
{
    auto* descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                          width:width height:height mipmapped:NO];
    descriptor.storageMode = MTLStorageModeShared;
    descriptor.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    auto source = [device newTextureWithDescriptor:descriptor];
    auto destination = [device newTextureWithDescriptor:descriptor];
    require(source && destination, "whole-path Gaussian texture allocation");
    [source replaceRegion:MTLRegionMake2D(0, 0, width, height) mipmapLevel:0
                withBytes:input.data() bytesPerRow:width * 4];
    auto before = direct ? readStats() : DirectHostStats{};
    auto commands = [[device newCommandQueue] commandBuffer];
    auto blur = [[MPSImageGaussianBlur alloc] initWithDevice:device sigma:2.0f];
    require(commands && blur, "whole-path MPSImageGaussianBlur initWithDevice:sigma:");
    [blur encodeToCommandBuffer:commands sourceTexture:source destinationTexture:destination];
    [commands commit];
    [commands waitUntilCompleted];
    require(commands.status == MTLCommandBufferStatusCompleted && !commands.error,
            direct ? "Direct Gaussian encode/commit/wait" : "Apple Gaussian encode/commit/wait");
    if (direct) {
        auto after = readStats();
        require(after.dispatches > before.dispatches && after.retired > before.retired,
                "Direct Gaussian produced no retired native compute work");
        printf("ci-mps-blur-wholepath: Direct encode retired %u dispatches\n", after.dispatches - before.dispatches);
    }
    std::vector<uint8_t> output(input.size(), 0);
    [destination getBytes:output.data() bytesPerRow:width * 4 fromRegion:MTLRegionMake2D(0, 0, width, height)
              mipmapLevel:0];
    return output;
}

std::vector<uint8_t> cpuWholePathGaussian(const std::vector<uint8_t>& input, unsigned width, unsigned height)
{
    constexpr int radius = 6; // ceil(3 * sigma), sigma = 2
    std::array<float, radius + 1> weights{};
    double sum = 0;
    for (int i = 0; i <= radius; ++i) {
        weights[i] = std::exp(-0.5 * i * i / 4.0);
        sum += (i ? 2 : 1) * weights[i];
    }
    for (float& weight : weights)
        weight /= sum;
    std::vector<float> horizontal(input.size());
    for (unsigned y = 0; y < height; ++y)
        for (unsigned x = 0; x < width; ++x)
            for (unsigned c = 0; c < 4; ++c) {
                float value = 0;
                for (int tap = -radius; tap <= radius; ++tap) {
                    int sx = int(x) + tap;
                    if (sx >= 0 && sx < int(width)) // MPSImageEdgeModeZero, including alpha
                        value += weights[std::abs(tap)] * input[(y * width + sx) * 4 + c];
                }
                horizontal[(y * width + x) * 4 + c] = value;
            }
    std::vector<uint8_t> output(input.size());
    for (unsigned y = 0; y < height; ++y)
        for (unsigned x = 0; x < width; ++x)
            for (unsigned c = 0; c < 4; ++c) {
                float value = 0;
                for (int tap = -radius; tap <= radius; ++tap) {
                    int sy = int(y) + tap;
                    if (sy >= 0 && sy < int(height))
                        value += weights[std::abs(tap)] * horizontal[(sy * width + x) * 4 + c];
                }
                output[(y * width + x) * 4 + c] = uint8_t(std::clamp(int(std::lround(value)), 0, 255));
            }
    return output;
}

void coreImageMPSBlurWholePathCase(id<MTLDevice> device)
{
    const char* ciDirectory = getenv("PIANO_REAL_CI_METALLIB_DIR");
    const char* mpsDirectory = getenv("PIANO_REAL_MPS_METALLIB_DIR");
    if (!ciDirectory || !*ciDirectory || !mpsDirectory || !*mpsDirectory) {
        puts("SKIP ci-mps-blur-wholepath: set PIANO_REAL_CI_METALLIB_DIR and PIANO_REAL_MPS_METALLIB_DIR");
        return;
    }
    auto count = [&](const char* name, NSUInteger expected) {
        SEL selector = sel_registerName(name);
        char gate[160];
        snprintf(gate, sizeof gate, "whole-path gate %s is missing", name);
        require([(id)device respondsToSelector:selector], gate);
        auto actual = ((NSUInteger (*)(id, SEL))objc_msgSend)(device, selector);
        snprintf(gate, sizeof gate, "whole-path gate %s has the wrong limit", name);
        require(actual == expected, gate);
    };
    auto flag = [&](const char* name, bool expected) {
        SEL selector = sel_registerName(name);
        char gate[160];
        snprintf(gate, sizeof gate, "whole-path gate %s is missing", name);
        require([(id)device respondsToSelector:selector], gate);
        bool actual = ((BOOL (*)(id, SEL))objc_msgSend)(device, selector);
        snprintf(gate, sizeof gate, "whole-path gate %s has the wrong answer", name);
        require(actual == expected, gate);
    };
    count("maxComputeTextures", 128);
    count("maxComputeSamplers", 16);
    for (const char* name : {"supportsArrayOfTextures", "supportsSIMDShufflesAndBroadcast",
                             "supportsReadWriteTextureArgumentsTier2", "supportsWritableArrayOfTextures",
                             "supportsNorm16BCubicFiltering", "supportsFloat16BCubicFiltering",
                             "supportsNativeHardwareFP16"})
        flag(name, true);
    for (const char* name : {"supportsQuadShufflesAndBroadcast", "supportsCommandBufferJump",
                             "supportsAtomicWaitNotify", "supportsSIMDGroupParallelForwardProgress",
                             "supportsPackUnpackSmallInteger", "supportsFP8", "supportsAtomicFloat",
                             "supportsConditionalLoadStore", "supportsMXU",
                             "supportsComputeCompressedTextureWrite", "supportsTextureMultifetch"})
        flag(name, false);
    SEL rounding = sel_registerName("supportsTextureWriteRoundingMode:");
    require([(id)device respondsToSelector:rounding], "whole-path gate supportsTextureWriteRoundingMode: is missing");
    for (NSUInteger mode = 0; mode < 4; ++mode)
        require(((BOOL (*)(id, SEL, NSUInteger))objc_msgSend)(device, rounding, mode) == (mode == 0),
                "whole-path texture-write rounding answer");

    // A compatible slice must be exactly this Adreno. Apple slices are not
    // interchangeable with it; CoreImage must take its AIR fallback instead.
    SEL compatible = @selector(getMostCompatibleArchitecture:);
    require([(id)device respondsToSelector:compatible], "whole-path gate getMostCompatibleArchitecture: is missing");
    auto foreign = [NAMHostArchitecture cpuType:0x01000013 subtype:0x53];
    auto own = [NAMHostArchitecture cpuType:0x01000013 subtype:0x130];
    require([(id)device getMostCompatibleArchitecture:@[foreign]] == nil,
            "Direct claimed an Apple binary-archive slice");
    require([(id)device getMostCompatibleArchitecture:@[foreign, own]] == own,
            "Direct did not select its own binary-archive slice");

    // Serialize a graph made from the real CoreImage stitchable library and
    // compare byte-for-byte with Metal's own serializer on the host device.
    NSString* ciRoot = [@(ciDirectory) stringByStandardizingPath];
    auto ciPath = [&](NSString* name) { return [ciRoot stringByAppendingPathComponent:name]; };
    auto stdlib = library(device, ciPath(@"ci_stdlib_stitchable.metallib").fileSystemRepresentation);
    auto helper = [stdlib newFunctionWithName:@"_ci_early_out"];
    require(helper != nil, "whole-path real CoreImage DAG helper");
    auto output = [[MTLFunctionStitchingFunctionNode alloc] initWithName:helper.name arguments:@[]
                                                     controlDependencies:@[]];
    auto graph = [[MTLFunctionStitchingGraph alloc] initWithFunctionName:@"wholepath_dag"
                                                                    nodes:@[] outputNode:output attributes:@[]];
    require([(id)device respondsToSelector:@selector(newDagStringWithGraphs:)],
            "whole-path gate newDagStringWithGraphs: is missing");
    NSString* dag = [(id)device newDagStringWithGraphs:@[graph]];
    require(dag.length != 0, "whole-path DAG serializer returned an empty string");
    if (auto apple = MTLCreateSystemDefaultDevice()) {
        NSString* reference = [(id)apple newDagStringWithGraphs:@[graph]];
        require([dag isEqualToString:reference], "Direct DAG differs from Metal's own serializer");
        printf("ci-mps-blur-wholepath: DAG matches Apple Metal (%lu bytes)\n",
               (unsigned long)[dag lengthOfBytesUsingEncoding:NSUTF8StringEncoding]);
    }

    constexpr unsigned width = 48, height = 48;
    std::vector<uint8_t> input(width * height * 4);
    for (unsigned y = 0; y < height; ++y)
        for (unsigned x = 0; x < width; ++x) {
            uint8_t value = x < width / 2 ? 20 : 220;
            if ((x == 17 || x == 35) && (y == 11 || y == 36))
                value = 255;
            size_t at = (y * width + x) * 4;
            input[at] = input[at + 1] = input[at + 2] = value;
            input[at + 3] = 255;
        }
    auto directRedirect = redirectWholePathLibraries(device, [@(mpsDirectory) stringByStandardizingPath]);
    wholePathRealLibraries = 0;
    auto directOutput = wholePathGaussian(device, input, width, height, true);
    uint64_t directChecksum = 1469598103934665603ull;
    for (uint8_t byte : directOutput)
        directChecksum = (directChecksum ^ byte) * 1099511628211ull;
    printf("ci-mps-blur-wholepath: Direct readback completed (mock checksum=%llx)\n",
           (unsigned long long)directChecksum);

    auto apple = MTLCreateSystemDefaultDevice();
    require(apple != nil, "Apple Metal is required to execute the real pad2 MPS kernel numerically");
    auto appleRedirect = redirectWholePathLibraries(apple, [@(mpsDirectory) stringByStandardizingPath]);
    auto actual = wholePathGaussian(apple, input, width, height, false);
    auto expected = cpuWholePathGaussian(input, width, height);
    unsigned maxError = 0;
    size_t maxIndex = 0;
    uint64_t totalError = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        unsigned error = std::abs(int(actual[i]) - int(expected[i]));
        if (error > maxError) maxIndex = i;
        maxError = std::max(maxError, error);
        totalError += error;
    }
    double meanError = double(totalError) / actual.size();
    printf("ci-mps-blur-wholepath: CPU comparison max=%u LSB mean=%.4f LSB at (%zu,%zu,c%zu) actual=%u expected=%u input=%u\n",
           maxError, meanError, (maxIndex / 4) % width, maxIndex / (4 * width), maxIndex % 4,
           actual[maxIndex], expected[maxIndex], input[maxIndex]);
    require(maxError <= 3 && meanError <= 0.5,
            "real MPS Gaussian differs from the separable CPU Gaussian beyond tolerance");
    require(wholePathRealLibraries.load() != 0, "MPS did not load a pad2 metallib through the real bundle path");
    printf("PASS ci-mps-blur-wholepath: pad2 MPS encode+readback; CPU blur max=%u LSB mean=%.4f LSB; Direct mock does not execute shaders (%s)\n",
           maxError, meanError, mpsDirectory);
    restoreWholePathLibraries(appleRedirect);
    restoreWholePathLibraries(directRedirect);
}

void fatMetallibCase(id<MTLDevice> device, const char* path)
{
    NSData* air = [NSData dataWithContentsOfFile:@(path)];
    require(air.length > 4 && memcmp(air.bytes, "MTLB", 4) == 0, "fat fixture needs a plain metallib");
    auto names = [](id<MTLLibrary> library) { return [library.functionNames sortedArrayUsingSelector:@selector(compare:)]; };
    auto fat = [&](bool withAir, uint32_t claimedSlices) {
        NSMutableData* file = [NSMutableData data];
        auto be32 = [&](uint32_t value) { const uint32_t big = CFSwapInt32HostToBig(value); [file appendBytes:&big length:4]; };
        const uint32_t agxOffset = 64, agxSize = 64, airOffset = 128;
        be32(0xcafebabe); be32(claimedSlices);
        be32(0x01000013); be32(0x53); be32(agxOffset); be32(agxSize); be32(4);
        be32(withAir ? 0x01000017 : 0x01000013); be32(withAir ? 0xd : 0x73); be32(airOffset); be32(uint32_t(air.length)); be32(4);
        file.length = agxOffset;
        const uint32_t macho = 0xfeedfacf;
        [file appendBytes:&macho length:4];
        file.length = airOffset;
        [file appendData:air];
        return file;
    };
    auto load = [&](NSData* data, NSError** error) {
        NSString* file = [NSTemporaryDirectory() stringByAppendingPathComponent:[NSUUID UUID].UUIDString];
        require([data writeToFile:file atomically:NO], "write fat fixture");
        id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:file] error:error];
        [NSFileManager.defaultManager removeItemAtPath:file error:nil];
        return library;
    };
    NSError* error = nil;
    id<MTLLibrary> plain = [device newLibraryWithData:dispatch_data_create(air.bytes, air.length, nil, DISPATCH_DATA_DESTRUCTOR_DEFAULT)
                                                error:&error];
    require(plain && plain.functionNames.count, "plain metallib did not load");
    id<MTLLibrary> universal = load(fat(true, 2), &error);
    require(universal && !error && [names(universal) isEqualToArray:names(plain)], "universal metallib did not load its AIR slice");
    require([universal newFunctionWithName:plain.functionNames.firstObject] != nil, "universal metallib function lookup");
    error = nil;
    require(!load(fat(false, 2), &error) && error, "universal metallib without an AIR slice was accepted");
    error = nil;
    require(!load(fat(true, 1u << 20), &error) && error, "universal metallib with an oversized slice count was accepted");
    auto commands = [[device newCommandQueue] commandBuffer];
    require([commands respondsToSelector:@selector(setProtectionOptions:)], "command buffer lacks setProtectionOptions:");
    ((void (*)(id, SEL, uint64_t))objc_msgSend)(commands, @selector(setProtectionOptions:), 5);
    require(((uint64_t (*)(id, SEL))objc_msgSend)(commands, @selector(protectionOptions)) == 5, "command buffer protection class lost");
    printf("Universal metallib loaded its AIR slice (%lu functions); no-AIR and oversized headers refused; protection class kept\n",
           (unsigned long)universal.functionNames.count);
}

bool glyphSwizzle(uint32_t format)
{
    return (format & 0x003ffcffu) == (0x02u | (1u << 10) | (1u << 13) | (1u << 16) | (6u << 19));
}

id<MTLBuffer> glyphImport(id<MTLDevice> device, const std::shared_ptr<void>& memory, size_t length)
{
    auto owner = memory;
    auto buffer = [device newBufferWithBytesNoCopy:memory.get() length:length options:shared
                                      deallocator:^(void*, NSUInteger) { (void)owner.get(); }];
    require(buffer && buffer.contents == memory.get(), "no-copy A8 buffer aliases client bytes");
    return buffer;
}

std::shared_ptr<void> glyphPages()
{
    void* memory = nullptr;
    require(!posix_memalign(&memory, 16384, 16384), "allocate A8 client pages");
    return {memory, std::free};
}

// The graphics mock checks packets without shading pixels. Evaluate the same
// linear center sample as xr_compute using the Direct object's actual layout.
void sampleGlyph(id<MTLTexture> glyph, MTLTextureDescriptor* desc, const char* path)
{
    auto buffer = glyph.buffer;
    auto ivar = class_getInstanceVariable(object_getClass(glyph), "layout");
    require(ivar, "find Direct texture layout");
    const auto* object = static_cast<const std::byte*>((__bridge const void*)glyph);
    const auto& layout = *reinterpret_cast<const std::optional<tex::TextureLayout>*>(object + ivar_getOffset(ivar));
    require(layout && layout->spec().format == tex::Format::a8_unorm, "Direct A8 layout");
    const auto d = tex::pack_texture(*layout, {}, {buffer.gpuAddress, buffer.length}).sampled;
    const auto base = (uint64_t(d[1] & 0x1ffff) << 32) | d[0];
    const auto pitch = (d[6] & 0xffffff) / 8;
    require((d[3] & 0xff) == 0x02 && base == buffer.gpuAddress + glyph.bufferOffset &&
            pitch == glyph.bufferBytesPerRow, "A8 sampler format and range");
    const auto* plane = static_cast<const uint8_t*>(buffer.contents) + glyph.bufferOffset;
    unsigned sum = 0;
    for (unsigned y : {9u, 10u})
        for (unsigned x : {24u, 25u})
            sum += plane[y * pitch + x];
    const float alpha = sum / (4.f * 255);
    std::array<float, 4> rgba;
    for (unsigned c = 0; c < 4; ++c) {
        const auto selector = d[3] >> (10 + 3 * c) & 7;
        require(selector == 1 || selector == 6, "A8 selector must be ZERO or W");
        rgba[c] = selector == 6 ? alpha : 0.f;
    }
    require(rgba == std::array{0.f, 0.f, 0.f, 96.f / 255}, "A8 linear center sample");

    auto device = glyph.device;
    auto output = [device newBufferWithLength:sizeof(rgba) options:shared];
    auto function = [library(device, path) newFunctionWithName:@"xr_compute"];
    auto pipeline = [device newComputePipelineStateWithFunction:function error:nil];
    require(output && pipeline, "Direct A8 compute sampler fixture");
    const auto completion = symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion");
    completion(+[](const detail::MockDispatch& dispatch) {
        require(dispatch.images.size() == 1, "A8 compute descriptor count");
        const auto& image = dispatch.images.front();
        require(image.width == 50 && image.height == 20 && image.row_bytes == 64 && glyphSwizzle(image.format_word),
                "submitted A8 compute descriptor preserves geometry and alpha swizzle");
        auto result = dispatch.arguments[0].bytes;
        require(result.size() == sizeof(std::array<float, 4>), "A8 compute result binding");
        std::memcpy(result.data(), &image.address, sizeof(image.address));
    });
    auto command = [[device newCommandQueue] commandBuffer];
    auto encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setTexture:glyph atIndex:0];
    [encoder setBuffer:output offset:0 atIndex:0];
    [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
    [encoder endEncoding];
    finish(command);
    completion(nullptr);
    uint64_t sampledBase = 0;
    std::memcpy(&sampledBase, output.contents, sizeof(sampledBase));
    require(sampledBase == base, "submitted A8 compute descriptor preserves buffer offset");

    // Independently run the shader on Apple Metal when available.
    if (auto apple = MTLCreateSystemDefaultDevice()) {
        auto image = [apple newTextureWithDescriptor:desc];
        auto output = [apple newBufferWithLength:sizeof(rgba) options:shared];
        auto function = [library(apple, path) newFunctionWithName:@"xr_compute"];
        auto pipeline = [apple newComputePipelineStateWithFunction:function error:nil];
        require(image && output && pipeline, "Apple A8 sampler fixture");
        [image replaceRegion:MTLRegionMake2D(0, 0, glyph.width, glyph.height) mipmapLevel:0
                   withBytes:plane bytesPerRow:pitch];
        auto command = [[apple newCommandQueue] commandBuffer];
        auto encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setTexture:image atIndex:0];
        [encoder setBuffer:output offset:0 atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        [encoder endEncoding];
        finish(command);
        for (unsigned c = 0; c < 4; ++c)
            require(std::abs(static_cast<const float*>(output.contents)[c] - rgba[c]) < 0.001f,
                    "Apple and Direct A8 sampler results differ");
        puts("Apple Metal A8 sampler matched Direct");
    }
}

id<MTLIndirectCommandBuffer> computeICB(id<MTLDevice> device, NSUInteger count, bool inherit);

void glyphTail(id<MTLDevice> device, id<MTLTexture> target, id<MTLLibrary> shaders)
{
    constexpr unsigned width = 17, height = 5, offset = 64, pitch = 128;
    constexpr auto end = offset + (height - 1) * pitch + width;
    auto memory = glyphPages();
    auto* bytes = static_cast<uint8_t*>(memory.get());
    std::memset(bytes, 0xa5, 16384);
    for (unsigned y = 0; y < height; ++y)
        std::memset(bytes + offset + y * pitch, 0x17, width);

    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatA8Unorm
                             width:width height:height mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    auto exact = glyphImport(device, memory, end);
    auto shortBuffer = glyphImport(device, memory, end - 1);
    require(![shortBuffer newTextureWithDescriptor:desc offset:offset bytesPerRow:pitch],
            "A8 rejects a missing last texel");
    auto glyph = [exact newTextureWithDescriptor:desc offset:offset bytesPerRow:pitch];
    require(glyph && glyph.buffer == exact && glyph.bufferOffset == offset && glyph.bufferBytesPerRow == pitch,
            "A8 accepts an exact final row with the original no-copy view");

    auto queue = [device newCommandQueue];
    auto command = [queue commandBuffer];
    auto blit = [command blitCommandEncoder];
    [blit fillBuffer:exact range:NSMakeRange(end - 5, 4) value:0x6e];
    [blit endEncoding];
    encodeRender(device, command, shaders, target, false, false, true, glyph);
    auto pipeline = [device newComputePipelineStateWithFunction:[shaders newFunctionWithName:@"xr_compute"] error:nil];
    auto result = [device newBufferWithLength:16 options:shared];
    require(pipeline && result, "A8 exact-tail compute pipeline");
    const auto completion = symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion");
    completion(+[](const detail::MockDispatch& dispatch) {
        require(dispatch.images.size() == 1, "staged A8 compute binding");
        const auto& image = dispatch.images.front();
        require(image.row_bytes == pitch && image.bytes.size() == height * pitch &&
                glyphSwizzle(image.format_word) && image.bytes[(height - 1) * pitch + 15] == std::byte{0x6e} &&
                image.bytes[(height - 1) * pitch + 16] == std::byte{0x17},
                "A8 staging observes the GPU producer and preserves the last texel");
        auto result = dispatch.arguments[0].bytes;
        require(result.size() == 16, "staged A8 result binding");
        std::memcpy(result.data(), &image.address, sizeof(image.address));
    });
    auto compute = [command computeCommandEncoder];
    [compute setComputePipelineState:pipeline];
    [compute setTexture:glyph atIndex:0];
    [compute setBuffer:result offset:0 atIndex:0];
    [compute dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
    [compute endEncoding];
    finish(command);
    completion(nullptr);
    uint64_t computeBase = 0;
    std::memcpy(&computeBase, result.contents, sizeof(computeBase));
    const auto stats = readStats();
    const auto& d = stats.fragmentDescriptor;
    const auto fragmentBase = (uint64_t(d[1] & 0x1ffff) << 32) | d[0];
    require(fragmentBase && computeBase && fragmentBase != exact.gpuAddress + offset &&
            computeBase != exact.gpuAddress + offset && (d[6] & 0xffffff) == pitch * 8 && glyphSwizzle(d[3]),
            "both shader stages use padded staging with the real A8 pitch");
    require(bytes[offset - 1] == 0xa5 && bytes[end - 2] == 0x6e && bytes[end - 1] == 0x17 &&
            std::all_of(bytes + end, bytes + 16384, [](uint8_t byte) { return byte == 0xa5; }),
            "exact-tail staging preserves the source and guards");

    // Splitting an encoder for ICB replay must drain the prefix's uploads
    // and stage the inherited texture again for the indirect dispatch.
    const auto channels = MTLTextureSwizzleChannelsMake(MTLTextureSwizzleAlpha, MTLTextureSwizzleRed,
                                                       MTLTextureSwizzleZero, MTLTextureSwizzleOne);
    auto alpha = [glyph newTextureViewWithPixelFormat:glyph.pixelFormat textureType:MTLTextureType2D
        levels:NSMakeRange(0, 1) slices:NSMakeRange(0, 1) swizzle:channels];
    require(alpha != nil, "exact-tail A8 view");
    auto icb = computeICB(device, 1, true);
    const auto one = MTLSizeMake(1, 1, 1);
    [[icb indirectComputeCommandAtIndex:0] concurrentDispatchThreadgroups:one threadsPerThreadgroup:one];
    completion(+[](const detail::MockDispatch& dispatch) {
        require(dispatch.images.size() == 1, "ICB inherited A8 binding");
        const auto& image = dispatch.images.front();
        require(image.row_bytes == pitch && image.bytes.size() == height * pitch &&
                image.bytes[(height - 1) * pitch + 15] == std::byte{0x6e} &&
                image.bytes[(height - 1) * pitch + 16] == std::byte{0x17},
                "direct prefix and ICB replay see staged glyph data");
        require((image.format_word & 0x003ffcffu) == (0x02u | (6u << 10) | (1u << 13) | (1u << 16) | (2u << 19)),
                "staging preserves the A8 view swizzle");
    });
    command = [queue commandBuffer];
    compute = [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    [compute setComputePipelineState:pipeline];
    [compute setTexture:alpha atIndex:0];
    [compute setBuffer:result offset:0 atIndex:0];
    [compute dispatchThreadgroups:one threadsPerThreadgroup:one];
    [compute executeCommandsInBuffer:icb withRange:NSMakeRange(0, 1)];
    [compute endEncoding];
    finish(command);
    completion(nullptr);
    require(readStats().dispatches == stats.dispatches + 2, "both staged A8 dispatches retired");
}

void glyphUploadTimeoutCase(id<MTLDevice> device, id<MTLLibrary> shaders)
{
    // A dword-aligned, short final row forces a GPU staging copy before dispatch.
    auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatA8Unorm
                                   width:16 height:5 mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    auto exact = glyphImport(device, glyphPages(), 4 * 128 + 16);
    auto glyph = [exact newTextureWithDescriptor:desc offset:0 bytesPerRow:128];
    auto pipeline = [device newComputePipelineStateWithFunction:[shaders newFunctionWithName:@"xr_compute"] error:nil];
    auto output = [device newBufferWithLength:16 options:shared];
    require(glyph && pipeline && output, "A8 upload timeout fixtures");
    auto command = [[device newCommandQueue] commandBuffer];
    auto gate = [device newSharedEvent];
    [command encodeWaitForEvent:gate value:1];
    auto encode = [&](id<MTLCommandBuffer> target) {
        auto encoder = [target computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setTexture:glyph atIndex:0];
        [encoder setBuffer:output offset:0 atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        [encoder endEncoding];
    };
    encode(command);
    require(submitToFIFO(command) && !resourceComplete(exact) &&
            ((BOOL (*)(id, SEL))objc_msgSend)(exact, sel_registerName("isWriteComplete")),
            "pending upload must only read the A8 import");
    gate.signaledValue = 1;
    [command waitUntilCompleted];
    const auto stats = readStats();
    require(command.status == MTLCommandBufferStatusError && command.error && !resourceComplete(exact) &&
            stats.waits == 1 && stats.waitTimeoutNs == 5 * NSEC_PER_SEC /* GPU-retire bound (DirectWait.inc) */ && !stats.compute,
            "timed-out upload must retain accesses and prevent the dependent dispatch");
    auto next = [command.commandQueue commandBuffer];
    encode(next);
    finish(next);
    const auto recovered = readStats();
    require(recovered.opens == 1 && recovered.waits == 4 && recovered.retired == 3 && recovered.compute == 1 &&
            command.status == MTLCommandBufferStatusError && resourceComplete(exact),
            "the next upload and compute must proceed after the old upload retires");
}

void glyphCase(id<MTLDevice> device, const char* path)
{
    constexpr unsigned width = 50, height = 20, offset = 256, pitch = 64;
    require([device minimumLinearTextureAlignmentForPixelFormat:MTLPixelFormatA8Unorm] == pitch &&
            [device minimumLinearTextureAlignmentForPixelFormat:MTLPixelFormatR8Unorm] == pitch,
            "A8 and R8 linear alignment");
    auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatA8Unorm
                                  width:width height:height mipmapped:NO];
    desc.usage = MTLTextureUsageShaderRead;
    desc.storageMode = MTLStorageModeShared;
    auto backing = glyphImport(device, glyphPages(), offset + pitch * height);
    auto glyph = [backing newTextureWithDescriptor:desc offset:offset bytesPerRow:pitch];
    require(glyph && glyph.width == width && glyph.height == height &&
            glyph.pixelFormat == MTLPixelFormatA8Unorm && glyph.buffer == backing &&
            glyph.bufferOffset == offset && glyph.bufferBytesPerRow == pitch, "buffer-backed A8 glyph");
    std::array<uint8_t, width * height> pixels, result{};
    for (unsigned i = 0; i < pixels.size(); ++i)
        pixels[i] = uint8_t(i * 37);
    pixels[9 * width + 24] = 0;
    pixels[9 * width + 25] = 64;
    pixels[10 * width + 24] = 128;
    pixels[10 * width + 25] = 192;
    const auto region = MTLRegionMake2D(0, 0, width, height);
    std::memset(backing.contents, 0xa5, backing.length);
    [glyph replaceRegion:region mipmapLevel:0 withBytes:pixels.data() bytesPerRow:width];
    [glyph getBytes:result.data() bytesPerRow:width fromRegion:region mipmapLevel:0];
    require(result == pixels, "A8 replaceRegion/getBytes round trip");
    const auto* data = static_cast<const uint8_t*>(backing.contents);
    require(data[offset - 1] == 0xa5, "A8 prefix guard");
    for (unsigned y = 0; y < height; ++y) {
        const auto* row = data + offset + pitch * y;
        require(!std::memcmp(row, pixels.data() + y * width, width) && row[width] == 0xa5, "A8 row and padding");
    }
    sampleGlyph(glyph, desc, path);

    auto targetDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                 width:64 height:32 mipmapped:NO];
    targetDesc.usage = MTLTextureUsageRenderTarget;
    auto target = [device newTextureWithDescriptor:targetDesc];
    auto draw = [[device newCommandQueue] commandBuffer];
    const auto before = readStats().draws;
    auto shaders = library(device, path);
    encodeRender(device, draw, shaders, target, false, false, true, glyph);
    finish(draw);
    const auto stats = readStats();
    const auto& d = stats.fragmentDescriptor;
    require(stats.draws == before + 1 &&
            ((uint64_t(d[1] & 0x1ffff) << 32) | d[0]) == backing.gpuAddress + offset &&
            (d[6] & 0xffffff) == pitch * 8 &&
            glyphSwizzle(d[3]),
            "submitted A8 fragment descriptor preserves base, pitch and alpha swizzle");

    // CP copies whole dwords. Copy a 48-pixel region and check its right edge.
    constexpr unsigned span = 48;
    auto copy = [device newTextureWithDescriptor:desc];
    auto uploaded = [device newTextureWithDescriptor:desc];
    auto output = [device newBufferWithLength:pitch * height options:shared];
    require(copy && uploaded && output, "A8 blit resources");
    std::memset(output.contents, 0xa5, output.length);
    const auto size = MTLSizeMake(span, height, 1);
    const auto zero = MTLOriginMake(0, 0, 0);
    auto command = [[device newCommandQueue] commandBuffer];
    auto blit = [command blitCommandEncoder];
    [blit copyFromTexture:glyph sourceSlice:0 sourceLevel:0 sourceOrigin:zero sourceSize:size
                toTexture:copy destinationSlice:0 destinationLevel:0 destinationOrigin:zero];
    [blit copyFromTexture:copy sourceSlice:0 sourceLevel:0 sourceOrigin:zero sourceSize:size
                 toBuffer:output destinationOffset:0 destinationBytesPerRow:pitch destinationBytesPerImage:output.length];
    [blit copyFromBuffer:output sourceOffset:0 sourceBytesPerRow:pitch sourceBytesPerImage:output.length
               sourceSize:size toTexture:uploaded destinationSlice:0 destinationLevel:0 destinationOrigin:zero];
    [blit endEncoding];
    finish(command);
    result.fill(0);
    [uploaded getBytes:result.data() bytesPerRow:width fromRegion:region mipmapLevel:0];
    for (unsigned y = 0; y < height; ++y) {
        const auto* row = static_cast<const uint8_t*>(output.contents) + pitch * y;
        require(!std::memcmp(row, pixels.data() + y * width, span) && row[span] == 0xa5, "A8 texture and buffer blits");
        require(!std::memcmp(row, result.data() + y * width, span), "buffer to A8 blit");
    }

    auto odd = [device newBufferWithLength:8 options:shared];
    auto after = [device newBufferWithLength:8 options:shared];
    const auto full = MTLSizeMake(width, height, 1);
    const auto one = MTLSizeMake(1, 1, 1);
    command = [[device newCommandQueue] commandBuffer];
    blit = [command blitCommandEncoder];
    [blit copyFromTexture:glyph sourceSlice:0 sourceLevel:0 sourceOrigin:zero sourceSize:full
                toTexture:copy destinationSlice:0 destinationLevel:0 destinationOrigin:zero];
    [blit copyFromTexture:copy sourceSlice:0 sourceLevel:0 sourceOrigin:zero sourceSize:full
                 toBuffer:output destinationOffset:0 destinationBytesPerRow:pitch destinationBytesPerImage:output.length];
    [blit copyFromBuffer:output sourceOffset:0 sourceBytesPerRow:pitch sourceBytesPerImage:output.length
               sourceSize:full toTexture:uploaded destinationSlice:0 destinationLevel:0 destinationOrigin:zero];
    [blit fillBuffer:odd range:NSMakeRange(0, odd.length) value:0x3c];
    [blit copyFromTexture:glyph sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(3, 1, 0) sourceSize:one
                 toBuffer:odd destinationOffset:1 destinationBytesPerRow:0 destinationBytesPerImage:0];
    [blit copyFromBuffer:odd sourceOffset:1 sourceBytesPerRow:0 sourceBytesPerImage:0 sourceSize:one
                toTexture:uploaded destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(7, 2, 0)];
    [blit copyFromTexture:glyph sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(9, 3, 0) sourceSize:one
                toTexture:uploaded destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(11, 4, 0)];
    [blit copyFromBuffer:odd sourceOffset:0 toBuffer:after destinationOffset:0 size:odd.length];
    [blit endEncoding];
    finish(command);
    for (unsigned y = 0; y < height; ++y) {
        const auto* row = static_cast<const uint8_t*>(output.contents) + pitch * y;
        require(!std::memcmp(row, pixels.data() + y * width, width) &&
                std::all_of(row + width, row + pitch, [](uint8_t byte) { return byte == 0xa5; }),
                "full-width A8 blits preserve every padding byte");
    }
    auto expected = pixels;
    expected[2 * width + 7] = pixels[width + 3];
    expected[4 * width + 11] = pixels[3 * width + 9];
    [uploaded getBytes:result.data() bytesPerRow:width fromRegion:region mipmapLevel:0];
    require(result == expected, "odd-origin texel blits preserve all neighboring texels");
    const std::array<uint8_t, 8> ordered{0x3c, pixels[width + 3], 0x3c, 0x3c, 0x3c, 0x3c, 0x3c, 0x3c};
    require(after && !std::memcmp(after.contents, ordered.data(), ordered.size()),
            "byte copy ran between the aligned GPU fill and copy");
    glyphTail(device, target, shaders);
    puts("A8 50x20 offset 256 pitch 64, linear center (0,0,0,96/255), texture and buffer blits");
}

void lutCase(id<MTLDevice> device, bool sample)
{
    constexpr NSUInteger edge = 17, row = 20, image = row * 19;
    auto* desc = [MTLTextureDescriptor new];
    desc.textureType = MTLTextureType3D;
    desc.pixelFormat = MTLPixelFormatBGRA8Unorm;
    desc.width = desc.height = desc.depth = edge;
    desc.usage = MTLTextureUsageShaderRead;
    desc.storageMode = MTLStorageModeManaged;
    auto lut = [device newTextureWithDescriptor:desc];
    require(lut && lut.textureType == MTLTextureType3D && lut.depth == edge && lut.arrayLength == 1 &&
            lut.storageMode == MTLStorageModeManaged && lut.allocatedSize == edge * 8192,
            "create managed BGRA8 3D LUT");

    // Padded upload, tight readback. Encode each coordinate in a distinct channel.
    std::vector<uint32_t> input(image * edge, 0xdeadbeef), output(edge * edge * edge);
    for (unsigned z = 0; z < edge; ++z)
        for (unsigned y = 0; y < edge; ++y)
            for (unsigned x = 0; x < edge; ++x)
                input[z * image + y * row + x] = 0xff000000u | (z << 16) | (y << 8) | x;
    const auto full = MTLRegionMake3D(0, 0, 0, edge, edge, edge);
    [lut replaceRegion:full mipmapLevel:0 slice:0 withBytes:input.data() bytesPerRow:row * 4 bytesPerImage:image * 4];
    [lut getBytes:output.data() bytesPerRow:edge * 4 bytesPerImage:edge * edge * 4 fromRegion:full mipmapLevel:0 slice:0];
    for (unsigned z = 0; z < edge; ++z)
        for (unsigned y = 0; y < edge; ++y)
            require(!std::memcmp(&output[(z * edge + y) * edge], &input[z * image + y * row], edge * 4),
                    "3D LUT row or image pitch mismatch");

    if (sample) {
        NSError* error = nil;
        auto shaders = [device newLibraryWithSource:@"#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "kernel void sampleLUT(texture3d<float> lut [[texture(0)]], device uchar4* out [[buffer(0)]]) {"
            "    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::nearest);"
            "    out[0] = uchar4(round(lut.sample(s, float3(3.5, 5.5, 13.5) / 17.0) * 255.0));"
            "}" options:nil error:&error];
        require(shaders, error.localizedDescription.UTF8String ?: "compile 3D LUT shader");
        auto pipeline = [device newComputePipelineStateWithFunction:[shaders newFunctionWithName:@"sampleLUT"] error:&error];
        require(pipeline, error.localizedDescription.UTF8String ?: "create 3D LUT pipeline");
        auto result = [device newBufferWithLength:4 options:shared];
        require(result.contents, "allocate LUT sample result");
        std::memset(result.contents, 0, 4);
        auto command = [[device newCommandQueue] commandBuffer];
        auto encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setTexture:lut atIndex:0];
        [encoder setBuffer:result offset:0 atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        [encoder endEncoding];
        finish(command);
        require(*static_cast<uint32_t*>(result.contents) == 0xff03050d, "sample BGRA8 LUT at (3,5,13) as RGBA");
        return;
    }

    desc.mipmapLevelCount = 5;
    auto mipped = [device newTextureWithDescriptor:desc];
    require(mipped && mipped.allocatedSize == 200704, "allocate full 3D LUT mip chain");
    const auto region = MTLRegionMake3D(2, 3, 6, 2, 1, 2);
    const uint32_t patch[] = {1, 2, 3, 4};
    [mipped replaceRegion:region mipmapLevel:1 slice:0 withBytes:patch bytesPerRow:8 bytesPerImage:8];
    // Overlapping CPU images and a region extending past mip 1 must leave both slices intact.
    const uint32_t zeros[4]{};
    [mipped replaceRegion:region mipmapLevel:1 slice:0 withBytes:zeros bytesPerRow:8 bytesPerImage:4];
    [mipped replaceRegion:MTLRegionMake3D(2, 3, 7, 2, 1, 2) mipmapLevel:1 slice:0
                withBytes:zeros bytesPerRow:8 bytesPerImage:8];
    std::array<uint32_t, 6> padded{};
    [mipped getBytes:padded.data() bytesPerRow:8 bytesPerImage:16 fromRegion:region mipmapLevel:1 slice:0];
    require(padded == std::array<uint32_t, 6>{1, 2, 0, 0, 3, 4}, "LUT mip bounds and padded image readback");
    uint32_t last = 0;
    [mipped getBytes:&last bytesPerRow:4 bytesPerImage:0 fromRegion:MTLRegionMake3D(3, 3, 7, 1, 1, 1)
         mipmapLevel:1 slice:0];
    require(last == 4, "read last Z slice of minified LUT");

    auto mippedCopy = [device newTextureWithDescriptor:desc];
    require(mippedCopy, "allocate whole-volume blit destination");
    [mipped replaceRegion:full mipmapLevel:0 slice:0 withBytes:input.data() bytesPerRow:row * 4 bytesPerImage:image * 4];
    std::fill(output.begin(), output.end(), 0);
    [mippedCopy replaceRegion:full mipmapLevel:0 slice:0 withBytes:output.data()
                 bytesPerRow:edge * 4 bytesPerImage:edge * edge * 4];
    [mippedCopy replaceRegion:region mipmapLevel:1 slice:0 withBytes:zeros bytesPerRow:8 bytesPerImage:8];
    auto command = [[device newCommandQueue] commandBuffer];
    auto blit = [command blitCommandEncoder];
    require(blit, "create whole-volume blit encoder");
    [blit copyFromTexture:mipped toTexture:mippedCopy];
    [blit endEncoding];
    finish(command);
    [mippedCopy getBytes:output.data() bytesPerRow:edge * 4 bytesPerImage:edge * edge * 4
              fromRegion:full mipmapLevel:0 slice:0];
    for (unsigned z = 0; z < edge; ++z)
        for (unsigned y = 0; y < edge; ++y)
            require(!std::memcmp(&output[(z * edge + y) * edge], &input[z * image + y * row], edge * 4),
                    "whole LUT blit must copy every row at every Z in mip 0");
    padded.fill(0);
    [mippedCopy getBytes:padded.data() bytesPerRow:8 bytesPerImage:16 fromRegion:region mipmapLevel:1 slice:0];
    require(padded == std::array<uint32_t, 6>{1, 2, 0, 0, 3, 4}, "whole LUT blit must copy the minified mip's Z slices");
    puts("Managed BGRA8 17x17x17 LUT round-trip and mip subregion passed");
}

void requireTextureViewSurface(id<MTLTexture> view, id<MTLTexture> parent, NSUInteger level, NSUInteger slice)
{
    require(view && view.parentTexture == parent && view.parentRelativeLevel == level &&
            view.parentRelativeSlice == slice, "texture view parent and relative subresource");
    const auto original = [(id)parent renderSurface:level slice:slice];
    const auto alias = [(id)view renderSurface:0 slice:0];
    require(alias.memory.buffer == original.memory.buffer && alias.memory.offset == original.memory.offset &&
            alias.layer_stride == original.layer_stride && alias.row_pitch == original.row_pitch &&
            view.bufferOffset == original.memory.offset && view.bufferBytesPerRow == original.row_pitch,
            "texture view uses the parent's allocation, offset and pitch");
}

void sampleTextureView(id<MTLDevice> device, id<MTLLibrary> shaders, id<MTLTexture> view)
{
    auto pipeline = [device newComputePipelineStateWithFunction:[shaders newFunctionWithName:@"xr_compute"] error:nil];
    auto output = [device newBufferWithLength:16 options:shared];
    require(pipeline && output, "create texture view compute fixture");
    auto commands = [[device newCommandQueue] commandBuffer];
    auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setTexture:view atIndex:0];
    [encoder setBuffer:output offset:0 atIndex:0];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder endEncoding];
    finish(commands);
}

void textureViewFormatCase(id<MTLDevice> device, id<MTLLibrary> shaders)
{
    const auto linear = MTLPixelFormatBGRA8Unorm;
    const auto srgb = MTLPixelFormatBGRA8Unorm_sRGB;
    for (const auto format : {linear, srgb}) {
        auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:16 height:8 mipmapped:NO];
        desc.storageMode = MTLStorageModeShared;
        desc.usage = MTLTextureUsageShaderRead;
        auto parent = [device newTextureWithDescriptor:desc];
        require(parent && parent.parentTexture == nil, "allocate a texture view parent");
        auto view = [parent newTextureViewWithPixelFormat:format == linear ? srgb : linear];
        requireTextureViewSurface(view, parent, 0, 0);
        require(view.pixelFormat != format, "BGRA view exposes its own pixel format");
        sampleTextureView(device, shaders, view);
    }
    auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                 width:8 height:8 mipmapped:NO];
    auto parent = [device newTextureWithDescriptor:desc];
    require(parent && [parent newTextureViewWithPixelFormat:MTLPixelFormatR8Unorm] == nil,
            "view creation returns nil for an incompatible texel size");
    require(readStats().dispatches == 2, "both BGRA color spaces bind as compute views");
}

void textureViewR8Case(id<MTLDevice> device, id<MTLLibrary> shaders)
{
    auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                 width:65 height:8 mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead;
    auto parent = [device newTextureWithDescriptor:desc];
    auto view = [parent newTextureViewWithPixelFormat:MTLPixelFormatR8Unorm];
    requireTextureViewSurface(view, parent, 0, 0);
    sampleTextureView(device, shaders, view);
    require(readStats().dispatches == 1, "R8 view binds to a float compute sampler");
    const auto channels = MTLTextureSwizzleChannelsMake(MTLTextureSwizzleZero, MTLTextureSwizzleZero,
                                                       MTLTextureSwizzleZero, MTLTextureSwizzleRed);
    auto swizzled = [parent newTextureViewWithPixelFormat:MTLPixelFormatR8Unorm textureType:MTLTextureType2D
        levels:NSMakeRange(0, 1) slices:NSMakeRange(0, 1) swizzle:channels];
    requireTextureViewSurface(swizzled, parent, 0, 0);
    const auto sampled = [(id)swizzled sampledDescriptor];
    require(sampled.swizzle[0] == 5 && sampled.swizzle[1] == 5 && sampled.swizzle[2] == 5 &&
            sampled.swizzle[3] == 1, "R8 view sampledDescriptor carries the alpha-in-red swizzle");
    auto* targetDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                  width:16 height:8 mipmapped:NO];
    targetDesc.storageMode = MTLStorageModeShared;
    targetDesc.usage = MTLTextureUsageRenderTarget;
    auto target = [device newTextureWithDescriptor:targetDesc];
    require(target != nil, "allocate swizzled view render target");
    auto commands = [[device newCommandQueue] commandBuffer];
    encodeRender(device, commands, shaders, target, false, false, true, swizzled);
    finish(commands);
    const auto& descriptor = readStats().fragmentDescriptor;
    require(((descriptor[3] >> 10) & 0xfff) == (1u | 1u << 3 | 1u << 6 | 3u << 9) &&
            (descriptor[3] & 0xff) == 0x03,
            "R8 view swizzle reaches the fragment sample descriptor");
}

void textureViewSamplerCase(id<MTLDevice> device, id<MTLLibrary> shaders)
{
    auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                 width:8 height:8 mipmapped:YES];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead;
    auto parent = [device newTextureWithDescriptor:desc];
    auto view = [parent newTextureViewWithPixelFormat:desc.pixelFormat textureType:MTLTextureType2D
        levels:NSMakeRange(1, 2) slices:NSMakeRange(0, 1)];
    requireTextureViewSurface(view, parent, 1, 0);
    std::array<uint32_t, 16> first;
    std::array<uint32_t, 4> second;
    first.fill(0xff00003f);
    second.fill(0xff0000bf);
    [view replaceRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 withBytes:first.data() bytesPerRow:16];
    [view replaceRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:1 withBytes:second.data() bytesPerRow:8];

    auto* samplerDesc = [MTLSamplerDescriptor new];
    samplerDesc.mipFilter = MTLSamplerMipFilterLinear;
    samplerDesc.lodMaxClamp = 1.25f;
    auto sampler = [device newSamplerStateWithDescriptor:samplerDesc];
    auto pipeline = [device newComputePipelineStateWithFunction:[shaders newFunctionWithName:@"view_sample_mip"] error:nil];
    auto output = [device newBufferWithLength:32 options:shared];
    require(pipeline && sampler && output, "create view mip sampling fixture");

    auto observe = symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion");
    const auto queue = [device newCommandQueue];
    for (bool override : {false, true}) {
        observe(override ? +[](const detail::MockDispatch& dispatch) {
            require(dispatch.sampler_lods.size() == 1 && dispatch.sampler_lods[0] == ((64u << 12) | 256u),
                    "encoder override supplies min LOD 0.25 and max LOD 1");
        } : +[](const detail::MockDispatch& dispatch) {
            require(dispatch.samplers.size() == 1 && (dispatch.samplers[0] & 3) == 1 &&
                    dispatch.sampler_lods.size() == 1 && dispatch.sampler_lods[0] == 320,
                    "bound sampler enables linear mip filtering and preserves max LOD 1.25");
        });
        auto commands = [queue commandBuffer];
        auto encoder = [commands computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setTexture:view atIndex:0];
        if (override)
            [encoder setSamplerState:sampler lodMinClamp:0.25f lodMaxClamp:1.0f atIndex:0];
        else
            [encoder setSamplerState:sampler atIndex:0];
        [encoder setBuffer:output offset:0 atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [encoder endEncoding];
        finish(commands);
    }
    observe(nullptr);
}

id<MTLTexture> textureViewArray(id<MTLDevice> device, MTLTextureUsage additionalUsage = MTLTextureUsageUnknown)
{
    auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                 width:32 height:16 mipmapped:YES];
    desc.textureType = MTLTextureType2DArray;
    desc.arrayLength = 4;
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget | additionalUsage;
    auto texture = [device newTextureWithDescriptor:desc];
    require(texture, "allocate mipmapped texture view array");
    return texture;
}

void textureViewComputeArrayCase(id<MTLDevice> device, id<MTLLibrary> shaders)
{
    auto parent = textureViewArray(device);
    auto output = textureViewArray(device, MTLTextureUsageShaderWrite);
    auto view = [parent newTextureViewWithPixelFormat:parent.pixelFormat textureType:MTLTextureType2DArray
        levels:NSMakeRange(1, 2) slices:NSMakeRange(1, 2)];
    auto target = [output newTextureViewWithPixelFormat:output.pixelFormat textureType:MTLTextureType2DArray
        levels:NSMakeRange(1, 2) slices:NSMakeRange(0, 2)];
    requireTextureViewSurface(view, parent, 1, 1);
    requireTextureViewSurface(target, output, 1, 0);
    constexpr uint32_t first = 0xff010203;
    constexpr uint32_t second = 0xff102030;
    [parent replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:1 slice:1 withBytes:&first
              bytesPerRow:sizeof(first) bytesPerImage:sizeof(first)];
    [parent replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:1 slice:2 withBytes:&second
              bytesPerRow:sizeof(second) bytesPerImage:sizeof(second)];

    auto pipeline = [device newComputePipelineStateWithFunction:[shaders newFunctionWithName:@"view_array"] error:nil];
    require(pipeline, "compile sampled and storage 2D-array operations");
    auto observe = symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion");
    observe([](const detail::MockDispatch& dispatch) {
        require(dispatch.images.size() == 2, "bind sampled and storage 2D-array descriptors");
        bool sampled = false;
        for (const auto& image : dispatch.images) {
            require(image.layers == 2 && image.bytes.size() >= image.layer_stride + sizeof(second),
                    "descriptor spans two projected array layers");
            uint32_t a, b;
            std::memcpy(&a, image.bytes.data(), sizeof(a));
            std::memcpy(&b, image.bytes.data() + image.layer_stride, sizeof(b));
            sampled |= a == first && b == second;
        }
        require(sampled, "relative array layer 1 addresses parent slice 2");
    });
    auto commands = [[device newCommandQueue] commandBuffer];
    auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setTexture:view atIndex:0];
    [encoder setTexture:target atIndex:1];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder endEncoding];
    finish(commands);
    observe(nullptr);
}

void textureViewSubresourceCase(id<MTLDevice> device, id<MTLLibrary> shaders)
{
    auto parent = textureViewArray(device);
    auto view = [parent newTextureViewWithPixelFormat:parent.pixelFormat textureType:MTLTextureType2DArray
        levels:NSMakeRange(1, 3) slices:NSMakeRange(1, 2)];
    requireTextureViewSurface(view, parent, 1, 1);
    require(view.width == 16 && view.height == 8 && view.mipmapLevelCount == 3 && view.arrayLength == 2,
            "mipmapped view exposes its selected geometry");

    const auto channels = MTLTextureSwizzleChannelsMake(MTLTextureSwizzleBlue, MTLTextureSwizzleRed,
                                                       MTLTextureSwizzleOne, MTLTextureSwizzleZero);
    id<MTLTexture> single;
    if (@available(macOS 26.0, *)) {
        auto* desc = [MTLTextureViewDescriptor new];
        desc.pixelFormat = view.pixelFormat;
        desc.textureType = MTLTextureType2D;
        desc.levelRange = NSMakeRange(1, 1);
        desc.sliceRange = NSMakeRange(1, 1);
        desc.swizzle = channels;
        if (@available(macOS 27.0, *))
            desc.minLOD = 1.25f;
        single = [view newTextureViewWithDescriptor:desc];
        if (@available(macOS 27.0, *))
            require(single && single.minLOD == 1.25f, "view reports the requested Metal minimum LOD");
        desc.sliceRange = NSMakeRange(view.arrayLength, 1);
        require([view newTextureViewWithDescriptor:desc] == nil, "out-of-range descriptor slice returns nil");
    } else {
        single = [view newTextureViewWithPixelFormat:view.pixelFormat textureType:MTLTextureType2D
            levels:NSMakeRange(1, 1) slices:NSMakeRange(1, 1) swizzle:channels];
    }
    requireTextureViewSurface(single, view, 1, 1);
    const auto swizzle = single.swizzle;
    require(swizzle.red == channels.red && swizzle.green == channels.green &&
            swizzle.blue == channels.blue && swizzle.alpha == channels.alpha, "view reports its sampling swizzle");
    auto plain = [single newTextureViewWithPixelFormat:single.pixelFormat];
    require(plain && plain.swizzle.red == channels.red, "format-only view inherits the parent swizzle");
    auto identity = [single newTextureViewWithPixelFormat:single.pixelFormat textureType:MTLTextureType2D
        levels:NSMakeRange(0, 1) slices:NSMakeRange(0, 1) swizzle:MTLTextureSwizzleChannelsDefault];
    require(identity && identity.swizzle.red == MTLTextureSwizzleRed, "explicit swizzle replaces the parent's");

    constexpr uint32_t pixel = 0xff123456;
    [parent replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:2 slice:2 withBytes:&pixel
              bytesPerRow:sizeof(pixel) bytesPerImage:sizeof(pixel)];
    auto buffer = [device newBufferWithLength:sizeof(pixel) options:shared];
    require(buffer, "allocate texture view blit target");
    auto commands = [[device newCommandQueue] commandBuffer];
    auto blit = [commands blitCommandEncoder];
    [blit copyFromTexture:single sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
        sourceSize:MTLSizeMake(1, 1, 1) toBuffer:buffer destinationOffset:0
        destinationBytesPerRow:sizeof(pixel) destinationBytesPerImage:sizeof(pixel)];
    [blit endEncoding];
    finish(commands);
    require(*static_cast<const uint32_t*>(buffer.contents) == pixel, "blit reads unmodified bytes from the parent mip and slice");

    auto observe = symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion");
    observe([](const detail::MockDispatch& dispatch) {
        require(dispatch.images.size() == 1, "sample binds exactly one view image");
        const auto& image = dispatch.images.front();
        require(image.bytes.size() >= sizeof(pixel), "compute view descriptor covers the source texel");
        uint32_t first = 0;
        std::memcpy(&first, image.bytes.data(), sizeof(first));
        require(image.width == 8 && image.height == 4 && image.row_bytes == 256 && first == pixel,
                "compute descriptor samples the selected parent mip and slice at the parent pitch");
    });
    sampleTextureView(device, shaders, single);
    observe(nullptr);
}

void textureViewRenderCase(id<MTLDevice> device, id<MTLLibrary> shaders)
{
    auto parent = textureViewArray(device);
    auto source = [parent newTextureViewWithPixelFormat:parent.pixelFormat textureType:MTLTextureType2D
        levels:NSMakeRange(1, 1) slices:NSMakeRange(0, 1)];
    auto target = [parent newTextureViewWithPixelFormat:parent.pixelFormat textureType:MTLTextureType2D
        levels:NSMakeRange(1, 1) slices:NSMakeRange(2, 1)];
    requireTextureViewSurface(source, parent, 1, 0);
    requireTextureViewSurface(target, parent, 1, 2);
    auto commands = [[device newCommandQueue] commandBuffer];
    encodeRender(device, commands, shaders, target, false, false, true, source);
    finish(commands);
    const auto stats = readStats();
    require(stats.renders == 1 && stats.draws == 1,
            "render mock retires a draw using mip views as sampled texture and color attachment");

    auto array = [parent newTextureViewWithPixelFormat:parent.pixelFormat textureType:MTLTextureType2DArray
        levels:NSMakeRange(1, 3) slices:NSMakeRange(1, 3)];
    auto nested = [array newTextureViewWithPixelFormat:parent.pixelFormat textureType:MTLTextureType2D
        levels:NSMakeRange(1, 2) slices:NSMakeRange(2, 1)];
    requireTextureViewSurface(nested, array, 1, 2);
    commands = [[device newCommandQueue] commandBuffer];
    encodeRender(device, commands, shaders, target, false, false, true, nested);
    finish(commands);
    const auto next = readStats();
    const auto& words = next.fragmentDescriptor;
    const auto address = (uint64_t(words[1] & 0x1ffff) << 32) | words[0];
    const auto root = (uintptr_t)((void* (*)(id, SEL))objc_msgSend)(parent, sel_registerName("virtualAddress"));
    require(address == root + [(id)parent renderSurface:2 slice:3].memory.offset && (words[6] >> 28) == 1,
            "render sampling lost the nested mip range or root slice");
}

void textureViewResolveSpanCase(id<MTLDevice> device)
{
    auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                 width:32 height:6 mipmapped:YES];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageRenderTarget;
    auto parent = [device newTextureWithDescriptor:desc];
    auto view = [parent newTextureViewWithPixelFormat:desc.pixelFormat textureType:MTLTextureType2D
        levels:NSMakeRange(1, 1) slices:NSMakeRange(0, 1)];
    requireTextureViewSurface(view, parent, 1, 0);
    const auto backing = [(id)view renderSurface:0 slice:0];
    const auto direct = [(id)parent renderSurface:1 slice:0];
    const auto next = [(id)parent renderSurface:2 slice:0];
    require(backing.memory.length == 3 * backing.row_pitch &&
            direct.memory.length == backing.memory.length &&
            backing.memory.offset + backing.memory.length == next.memory.offset &&
            backing.memory.offset + 4 * backing.row_pitch > next.memory.offset,
            "odd resolve mip owns three rows and a padded fourth row would overwrite its neighbor");
}

void textureViewIOSurfaceCase(id<MTLDevice> device)
{
    id<MTLTexture> view;
    IOSurfaceID surfaceID;
    {
        const PixelSurface image(16, 8, false);
        surfaceID = IOSurfaceGetID(image.surface);
        auto parent = makeTarget(device, image);
        view = [parent newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm_sRGB];
        requireTextureViewSurface(view, parent, 0, 0);
        require(view.iosurface == image.surface && view.iosurfacePlane == parent.iosurfacePlane &&
                !parent.shareable && !view.shareable,
                "IOSurface texture view preserves the imported plane");
    }
    require(view.iosurface && IOSurfaceGetID(view.iosurface) == surfaceID,
            "texture view keeps the IOSurface alive after the caller releases it");
}

void textureViewLifetimeCase(id<MTLDevice> device)
{
    id<MTLTexture> view;
    __weak id<MTLTexture> weakParent;
    constexpr uint32_t pixel = 0xff26527b;
    @autoreleasepool {
        auto parent = textureViewArray(device);
        weakParent = parent;
        [parent replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:2 slice:3 withBytes:&pixel
                  bytesPerRow:sizeof(pixel) bytesPerImage:sizeof(pixel)];
        view = [parent newTextureViewWithPixelFormat:parent.pixelFormat textureType:MTLTextureType2D
            levels:NSMakeRange(2, 1) slices:NSMakeRange(3, 1)];
        requireTextureViewSurface(view, parent, 2, 3);
    }
    @autoreleasepool {
        require(weakParent && view.parentTexture == weakParent, "view retains the parent across caller release");
        uint32_t result = 0;
        [view getBytes:&result bytesPerRow:sizeof(result) fromRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0];
        require(result == pixel, "texture view backing remains readable after caller release");
        view = nil;
    }
    require(!weakParent, "releasing the last texture view releases its parent");
}

void textureViewNestedRootCase(id<MTLDevice> device)
{
    id<MTLTexture> child;
    __weak id<MTLTexture> weakRoot;
    constexpr uint32_t written = 0xff215274;
    constexpr uint32_t neighbor = 0xffb47e41;
    @autoreleasepool {
        auto root = textureViewArray(device);
        weakRoot = root;
        auto parent = [root newTextureViewWithPixelFormat:root.pixelFormat textureType:MTLTextureType2DArray
            levels:NSMakeRange(1, 3) slices:NSMakeRange(1, 2)];
        const auto channels = MTLTextureSwizzleChannelsMake(MTLTextureSwizzleBlue, MTLTextureSwizzleZero,
                                                           MTLTextureSwizzleRed, MTLTextureSwizzleOne);
        child = [parent newTextureViewWithPixelFormat:parent.pixelFormat textureType:MTLTextureType2D
            levels:NSMakeRange(1, 1) slices:NSMakeRange(1, 1) swizzle:channels];
        requireTextureViewSurface(child, parent, 1, 1);
        [root replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:2 slice:2 withBytes:&written
                 bytesPerRow:sizeof(written) bytesPerImage:sizeof(written)];
        [root replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:3 slice:2 withBytes:&neighbor
                 bytesPerRow:sizeof(neighbor) bytesPerImage:sizeof(neighbor)];
    }
    require(weakRoot && child.rootResource == weakRoot && child.parentTexture.parentTexture == weakRoot,
            "nested child retains its immediate parent and root");
    uint32_t pixel = 0;
    [child getBytes:&pixel bytesPerRow:sizeof(pixel) fromRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0];
    require(pixel == written, "parent mip 1 plus child mip 1 reaches root mip 2 after caller release");
    const auto swizzle = child.swizzle;
    require(swizzle.red == MTLTextureSwizzleBlue && swizzle.green == MTLTextureSwizzleZero &&
            swizzle.blue == MTLTextureSwizzleRed && swizzle.alpha == MTLTextureSwizzleOne,
            "nested root projection retains B, 0, R, 1");
}

void textureViewVolumeCase(id<MTLDevice> device)
{
    auto* desc = [MTLTextureDescriptor new];
    desc.textureType = MTLTextureType3D;
    desc.pixelFormat = MTLPixelFormatRGBA8Unorm;
    desc.width = desc.height = desc.depth = 8;
    desc.mipmapLevelCount = 4;
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead;
    auto parent = [device newTextureWithDescriptor:desc];
    auto view = [parent newTextureViewWithPixelFormat:desc.pixelFormat textureType:MTLTextureType3D
        levels:NSMakeRange(1, 2) slices:NSMakeRange(0, 1)];
    requireTextureViewSurface(view, parent, 1, 0);
    require(view.textureType == MTLTextureType3D && view.width == 4 && view.height == 4 &&
            view.depth == 4 && view.arrayLength == 1 && view.mipmapLevelCount == 2,
            "3D Metal view exposes the minified volume with one layer");
}

void xrCase(id<MTLDevice> device, id<MTLLibrary> shaders)
{
    require([(id)device supportsExtendedXR10Formats] == [device supportsFamily:MTLGPUFamilyApple2],
            "extended-range drawables are answered with Apple2, which WindowServer needs to show them");
    PixelSurface output(64, 32, false);
    auto target = makeTarget(device, output);
    auto queue = [device newCommandQueue];
    auto kernel = [device newComputePipelineStateWithFunction:[shaders newFunctionWithName:@"xr_compute"] error:nil];
    auto outputBuffer = [device newBufferWithLength:16 options:shared];
    require(kernel && outputBuffer, "create XR10 compute pipeline and result buffer");
    for (const auto format : {MTLPixelFormatBGR10_XR, MTLPixelFormatBGRA10_XR}) {
        const bool packed = format == MTLPixelFormatBGR10_XR;
        const unsigned bytes = packed ? 4 : 8;
        const std::array codes{0, packed ? 'w30r' : 'w40a', packed ? '&w3r' : '&w4a'};
        auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:17 height:5 mipmapped:NO];
        desc.usage = MTLTextureUsageShaderRead;
        desc.storageMode = MTLStorageModeShared;
        for (auto code : codes) {
            id<MTLTexture> input;
            if (code) {
                PixelSurface source(17, 5, code, bytes);
                input = [device newTextureWithDescriptor:desc iosurface:source.surface plane:0];
                require(input && input.iosurface == source.surface && !input.iosurfacePlane &&
                        input.bufferBytesPerRow == IOSurfaceGetBytesPerRow(source.surface),
                        "retain sampled XR10 IOSurface and exact plane pitch");
            } else {
                input = [device newTextureWithDescriptor:desc];
            }
            require(input && input.pixelFormat == format, "create sampled XR10 texture");
            const uint64_t pixel = packed ? 0xc81dfe00u : 0x9fc02040df808000ull;
            uint64_t result = 0;
            const auto region = MTLRegionMake2D(16, 4, 1, 1);
            [input replaceRegion:region mipmapLevel:0 withBytes:&pixel bytesPerRow:bytes];
            [input getBytes:&result bytesPerRow:bytes fromRegion:region mipmapLevel:0];
            require(result == pixel, "XR10 raw bytes survive shared texture transfer");
            if (code) {
                auto* base = static_cast<const uint8_t*>(IOSurfaceGetBaseAddress(input.iosurface));
                require(!std::memcmp(base + input.bufferBytesPerRow * 4 + 16 * bytes, &pixel, bytes),
                        "Direct XR10 texture aliases the client IOSurface");
            }
            auto command = [queue commandBuffer];
            encodeRender(device, command, shaders, target, false, false, true, input);
            auto encoder = [command computeCommandEncoder];
            [encoder setComputePipelineState:kernel];
            [encoder setTexture:input atIndex:0];
            [encoder setBuffer:outputBuffer offset:0 atIndex:0];
            [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [encoder endEncoding];
            finish(command);
        }
    }
    const auto stats = readStats();
    require(stats.draws == 6 && stats.dispatches == 6 && !stats.blits, "XR10 draws and dispatches without blits");
    puts("XR10 two owned textures and four IOSurface aliases sampled");
}

void renderCase(id<MTLDevice> device, id<MTLLibrary> shaders, std::string_view scenario)
{
    const bool hdr = scenario == "hdr";
    const bool mesh = scenario == "mesh";
    const bool msaa = scenario == "msaa";
    const bool scanout = !mesh;
    const bool textured = !hdr && !mesh && !msaa;
    PixelSurface image(mesh ? 1600 : scanoutWidth, mesh ? 900 : scanoutHeight, hdr);
    auto target = makeTarget(device, image);
    constexpr std::array<uint16_t,4> half{0x3c00,0x3800,0x3400,0x3c00};
    constexpr uint32_t bgra = 0x00123456;
    std::memcpy(IOSurfaceGetBaseAddress(image.surface), hdr ? (const void*)half.data() : &bgra, hdr ? sizeof(half) : sizeof(bgra));
    auto commands = [[device newCommandQueue] commandBuffer];
    encodeRender(device, commands, shaders, target, mesh, msaa, textured);
    if (scanout) {
        auto* drawable = [NAMTestDrawable new];
        drawable.texture = target;
        drawable.format = hdr ? NGP_RGBA16F_LINEAR : NGP_BGRX8888;
        [commands presentDrawable:drawable];
    }
    finish(commands);
    if (scanout) {
        for (int wait = 0; wait != 400 && !readStats().swaps; ++wait)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const auto stats = readStats();
    require(stats.renders >= 1 && stats.draws >= 1 && stats.importedWrites >= 1, "native graphics did not retire an imported color write");
    if (mesh)
        require(stats.tiles > 1 && stats.binDraws >= 1, "indexed depth pass did not produce multi-tile GMEM and binning");
    if (msaa)
        require(stats.resolves >= 1, "4x pass did not emit hardware resolve to the IOSurface");
    if (scanout) {
        const uint32_t expected = hdr ? 0xffff0000u | (uint32_t(native_half::code(0x3800, false)) << 8) |
                                                native_half::code(0x3400, false) : 0xff123456u;
        require(stats.swaps == 1 && stats.scanoutSuccess == 1 && stats.pixel == expected &&
                (stats.order & 0xffu) == 0x31, "scanout did not retire after the render fence or match its reference");
    }
    printf("%.*s graphics=%u draws=%u bin=%u tiles=%u resolves=%u swaps=%u\n", int(scenario.size()), scenario.data(),
           stats.renders, stats.draws, stats.binDraws, stats.tiles, stats.resolves, stats.swaps);
}

void renderTimeoutRecoveryCase(id<MTLDevice> device, id<MTLLibrary> shaders, void* plugin)
{
    auto* descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
        width:scanoutWidth height:scanoutHeight mipmapped:NO];
    const PixelSurface surface(scanoutWidth, scanoutHeight, false);
    auto firstTarget = makeTarget(device, surface);
    descriptor.storageMode = MTLStorageModePrivate;
    descriptor.usage = MTLTextureUsageRenderTarget;
    auto nextTarget = [device newTextureWithDescriptor:descriptor];
    require(firstTarget && nextTarget, "create the Direct render targets");
    // dm-11 admission: one unfinished buffer per queue, so the next acquisition below only
    // returns if the failed buffer gave its credit back at its error completion.
    auto* queueDescriptor = [[MTLCommandQueueDescriptor alloc] init];
    queueDescriptor.maxCommandBufferCount = 1;
    auto queue = [device newCommandQueueWithDescriptor:queueDescriptor];
    require(queue != nil, "create the single-credit Direct command queue");
    auto first = [queue commandBuffer];
    const auto entered = dispatch_semaphore_create(0);
    const auto released = dispatch_semaphore_create(0);
    __block kern_return_t lockStatus = KERN_FAILURE;
    auto surfaceAlias = CFBridgingRelease(IOSurfaceLookup(IOSurfaceGetID(surface.surface)));
    require(surfaceAlias, "look up the timed-out IOSurface independently");
    @autoreleasepool {
        const size_t length = getpagesize();
        void* pages = mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        require(pages != MAP_FAILED, "map the recovery deallocator's no-copy buffer");
        auto buffer = [device newBufferWithBytesNoCopy:pages length:length options:shared
            deallocator:^(void* address, NSUInteger size) {
                dispatch_semaphore_signal(entered);
                auto alias = (__bridge IOSurfaceRef)surfaceAlias;
                lockStatus = IOSurfaceLock(alias, kIOSurfaceLockReadOnly, nullptr);
                if (lockStatus == KERN_SUCCESS)
                    IOSurfaceUnlock(alias, kIOSurfaceLockReadOnly, nullptr);
                munmap(address, size);
                dispatch_semaphore_signal(released);
            }];
        auto set = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
        require(buffer && set, "allocate the recovery command's local residency set");
        [set addAllocation:buffer];
        [set commit];
        [first useResidencySet:set];
        encodeRender(device, first, shaders, firstTarget, false, false, false);
        // Commit enumerates allAllocations into autoreleased arrays. Drain
        // those too so the fixture leaves residency as the last buffer owner.
        [first commit];
    }
    [first waitUntilCompleted];
    auto stats = readStats();
    require(first.status == MTLCommandBufferStatusError && first.error &&
            stats.opens == 1 && stats.renders == 1 && stats.waits == 1 && stats.retired == 0,
            "one bounded fence wait expires before the pending buffer reports a stall");
    require(retirementMetric(plugin, " retirement_stalls=") == 1, "count the expired retirement wait once");
    require(!resourceComplete(firstTarget), "a pending fence must keep the failed buffer's accesses live");
    require(dispatch_semaphore_wait(entered, DISPATCH_TIME_NOW) != 0,
            "timeout released the no-copy buffer before GPU retirement");

    auto next = [queue commandBuffer];
    encodeRender(device, next, shaders, nextTarget, false, false, false);
    symbol<decltype(&piano_phase3_host_release_fence)>("piano_phase3_host_release_fence")();
    [next commit];
    require(dispatch_semaphore_wait(entered, dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC)) == 0,
            "recovery did not reach the retired residency set's deallocator");
    require(dispatch_semaphore_wait(released, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC)) == 0 &&
            lockStatus == KERN_SUCCESS, "the retired IOSurface transaction blocked the worker deallocator");
    [next waitUntilCompleted];
    stats = readStats();
    require(stats.opens == 1 && stats.closes == 0 && stats.renders == 2 && stats.retired == 2,
            "the next command buffer must retire both fences on the same connection");
    require(first.status == MTLCommandBufferStatusError && resourceComplete(firstTarget) && resourceComplete(nextTarget),
            "late retirement must release residency and preserve the first buffer's error");
    require(!first.GPUStartTime && !first.GPUEndTime && next.GPUEndTime >= next.GPUStartTime && next.GPUStartTime > 0,
            "late endpoints belong to the renderer and cannot publish timing on a failed command");
    require(next.status == MTLCommandBufferStatusCompleted && !next.error,
            "the next command buffer on the same queue must complete without error");
    require(retirementMetric(plugin, " retirement_stalls=") == 1, "a successful recovery adds no stall");
    // A timeout is not device loss: a fresh queue on the same device must still run work.
    auto other = [[device newCommandQueue] commandBuffer];
    encodeRender(device, other, shaders, firstTarget, false, false, false);
    finish(other);
    require(other.status == MTLCommandBufferStatusCompleted && !other.error && readStats().opens == 1,
            "a WaitFence timeout must not latch the device or the connection as lost");
    puts("Render timeout failed one command buffer, kept residency until retirement, and the next buffer completed");
}

void computeBlitTimeoutRecoveryCase(id<MTLDevice> device, id<MTLLibrary> shaders, bool blit)
{
    auto* descriptor = [MTLCommandQueueDescriptor new];
    descriptor.maxCommandBufferCount = 1;
    auto queue = [device newCommandQueueWithMaxCommandBufferCount:descriptor.maxCommandBufferCount];
    auto pipeline = blit ? nil : [device newComputePipelineStateWithFunction:
        [shaders newFunctionWithName:@"generic_private"] error:nil];
    require(queue && (blit || pipeline), "create the Direct recovery queue and pipeline");
    // Exceed the 32 KiB inline limit to exercise the standalone blit path.
    const NSUInteger length = blit ? 64 * 1024 : 256;
    auto firstBuffer = [device newBufferWithLength:length options:shared];
    auto nextBuffer = [device newBufferWithLength:length options:shared];
    auto freshBuffer = [device newBufferWithLength:length options:shared];
    require(firstBuffer && nextBuffer && freshBuffer, "allocate Direct recovery buffers");
    auto record = [&](id<MTLCommandQueue> target, id<MTLBuffer> buffer) {
        auto command = [target commandBuffer];
        require(command != nil, "allocate a command buffer for fence recovery");
        if (blit) {
            auto encoder = [command blitCommandEncoder];
            [encoder fillBuffer:buffer range:NSMakeRange(0, length) value:0x5a];
            [encoder endEncoding];
        } else {
            auto encoder = [command computeCommandEncoder];
            [encoder setComputePipelineState:pipeline];
            [encoder setBuffer:buffer offset:0 atIndex:0];
            [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
            [encoder endEncoding];
        }
        return command;
    };
    auto first = record(queue, firstBuffer);
    [first commit];
    [first waitUntilCompleted];
    auto stats = readStats();
    require(first.status == MTLCommandBufferStatusError && first.error && stats.opens == 1 &&
            (blit ? stats.blits : stats.compute) == 1 && (blit ? stats.waits > 0 : stats.waits == 1) &&
            stats.retired == 0,
            "the first command buffer must fail at WaitFence");
    require(!resourceComplete(firstBuffer), "a pending fence must keep the failed buffer's accesses live");

    const auto failedWaits = stats.waits;
    auto next = record(queue, nextBuffer);
    if (blit) {
        [next commit];
        require(symbol<decltype(&piano_phase3_host_wait_for_fence)>("piano_phase3_host_wait_for_fence")() &&
                readStats().blits == 1, "next blit waits for the failed prefix before submitting");
        symbol<decltype(&piano_phase3_host_release_fence)>("piano_phase3_host_release_fence")();
        [next waitUntilCompleted];
        require(next.status == MTLCommandBufferStatusCompleted, "the next blit completed after recovery");
    } else {
        finish(next);
    }
    stats = readStats();
    require(stats.opens == 1 && stats.closes == 0 && (blit ? stats.blits : stats.compute) == 2 &&
            stats.waits == failedWaits + 2 && stats.retired == 2, "the same queue must resync before submitting again");
    require(first.status == MTLCommandBufferStatusError && resourceComplete(firstBuffer) && resourceComplete(nextBuffer),
            "late retirement must release residency and preserve the first buffer's error");

    finish(record([device newCommandQueueWithMaxCommandBufferCount:descriptor.maxCommandBufferCount], freshBuffer));
    stats = readStats();
    require(stats.opens == 1 && stats.closes == 0 && (blit ? stats.blits : stats.compute) == 3 &&
            stats.waits == failedWaits + 3 && stats.retired == 3 && resourceComplete(freshBuffer),
            "a fresh queue must complete work on the same connection");
}

MTLPixelFormat imageFormat(PixelFormat format)
{
    switch (format) {
    case PixelFormat::r16_float: return MTLPixelFormatR16Float;
    case PixelFormat::r16_uint: return MTLPixelFormatR16Uint;
    case PixelFormat::rg16_float: return MTLPixelFormatRG16Float;
    case PixelFormat::rgba8_uint: return MTLPixelFormatRGBA8Uint;
    case PixelFormat::r32_float: return MTLPixelFormatR32Float;
    case PixelFormat::r32_uint: return MTLPixelFormatR32Uint;
    default: throw std::invalid_argument("unmapped fixture image");
    }
}

void mixedCase(id<MTLDevice> device, id<MTLLibrary> shaders, id<MTLLibrary> computeShaders)
{
    constexpr const char* names[] = {"background-blur", "fluid-simulation", "photo-filter", "face-tracking",
        "horizon-detection", "super-resolution", "video-filter", "raw", "feature-matching", "particle-physics", "path-tracer"};
    auto queue = [device newCommandQueue];
    for (const char* shape : names) {
        const auto fixture = gb71::make_fixture(shape);
        NSMutableArray<id<MTLBuffer>>* buffers = [NSMutableArray array];
        id<MTLHeap> heap = nil;
        if (fixture.heap) {
            auto* heapDescriptor = [MTLHeapDescriptor new];
            heapDescriptor.type = MTLHeapTypePlacement;
            heapDescriptor.storageMode = MTLStorageModeShared;
            heapDescriptor.size = 16384 * fixture.buffers.size();
            heap = [device newHeapWithDescriptor:heapDescriptor];
            require(heap != nil, "create placement heap");
        }
        for (const auto& spec : fixture.buffers) {
            id<MTLBuffer> buffer = spec.alias ? buffers[*spec.alias] : heap ?
                [heap newBufferWithLength:spec.size() options:shared offset:buffers.count * 16384] :
                [device newBufferWithLength:spec.size() options:shared];
            require(buffer != nil, "allocate compute input");
            if (!spec.initial.empty())
                std::memcpy(buffer.contents, spec.initial.data(), spec.initial.size());
            [buffers addObject:buffer];
        }
        NSMutableArray<id<MTLTexture>>* images = [NSMutableArray array];
        for (const auto& spec : fixture.images) {
            auto* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:imageFormat(spec.format)
                                            width:spec.width height:spec.height mipmapped:NO];
            d.storageMode = MTLStorageModeShared;
            d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            auto texture = [device newTextureWithDescriptor:d];
            require(texture != nil, "allocate compute texture");
            if (!spec.initial.empty()) {
                [texture replaceRegion:MTLRegionMake2D(0, 0, spec.width, spec.height) mipmapLevel:0
                             withBytes:spec.initial.data() bytesPerRow:spec.row_bytes()];
                // A UBWC upload is a queued 2D copy (W-023): read it back here, so it retires before
                // the counted submit and its bytes are checked.
                std::vector<uint8_t> back(size_t(spec.row_bytes()) * spec.height);
                [texture getBytes:back.data() bytesPerRow:spec.row_bytes()
                       fromRegion:MTLRegionMake2D(0, 0, spec.width, spec.height) mipmapLevel:0];
                require(!std::memcmp(back.data(), spec.initial.data(), back.size()), "compute texture upload bytes");
            }
            [images addObject:texture];
        }
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLComputeCommandEncoder> compute = [commands computeCommandEncoder];
        for (const auto& step : fixture.steps) {
            NSString* entry = @(step.entry);
            NSError* error = nil;
            id<MTLFunction> function = nil;
            if (step.constants.empty()) {
                function = [computeShaders newFunctionWithName:entry];
            } else {
                auto* constants = [MTLFunctionConstantValues new];
                for (const auto& value : step.constants) {
                    if (value.name.empty()) {
                        [constants setConstantValue:value.bytes.data() type:MTLDataType(value.metal_data_type) atIndex:value.index];
                    } else {
                        NSString* name = [[NSString alloc] initWithBytes:value.name.data() length:value.name.size()
                                                               encoding:NSUTF8StringEncoding];
                        [constants setConstantValue:value.bytes.data() type:MTLDataType(value.metal_data_type) withName:name];
                    }
                }
                function = [computeShaders newFunctionWithName:entry constantValues:constants error:&error];
            }
            require(function != nil, error.localizedDescription.UTF8String ?: step.entry);
            auto pipeline = [device newComputePipelineStateWithFunction:function error:&error];
            require(pipeline && pipeline.threadExecutionWidth == 32, error.localizedDescription.UTF8String ?: "build compute pipeline");
            [compute setComputePipelineState:pipeline];
            for (unsigned i = 0; i < step.buffers.size(); ++i)
                [compute setBuffer:step.buffers[i] >= 0 ? buffers[step.buffers[i]] : nil offset:0 atIndex:i];
            for (unsigned i = 0; i < step.textures.size(); ++i)
                [compute setTexture:images[step.textures[i]] atIndex:i];
            for (auto amount : step.shared)
                [compute setThreadgroupMemoryLength:amount.length atIndex:amount.index];
            [compute dispatchThreadgroups:MTLSizeMake(step.groups[0],step.groups[1],step.groups[2])
                    threadsPerThreadgroup:MTLSizeMake(step.local[0],step.local[1],step.local[2])];
        }
        [compute endEncoding];

        std::array<uint32_t,64> pixels;
        pixels.fill(0xabababab);
        auto a = [device newBufferWithLength:sizeof(pixels) options:shared];
        auto b = [device newBufferWithLength:sizeof(pixels) options:shared];
        auto* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:8 height:8 mipmapped:NO];
        d.storageMode = MTLStorageModeShared;
        auto texture = [device newTextureWithDescriptor:d];
        auto texture2 = [device newTextureWithDescriptor:d];
        id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
        [blit fillBuffer:a range:NSMakeRange(0, sizeof(pixels)) value:0xab];
        [blit copyFromBuffer:a sourceOffset:0 toBuffer:b destinationOffset:0 size:sizeof(pixels)];
        [blit copyFromBuffer:b sourceOffset:0 sourceBytesPerRow:32 sourceBytesPerImage:sizeof(pixels) sourceSize:MTLSizeMake(8,8,1)
                     toTexture:texture destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
        [blit copyFromTexture:texture toTexture:texture2];
        [blit fillBuffer:b range:NSMakeRange(0, sizeof(pixels)) value:0];
        [blit copyFromTexture:texture2 sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(8,8,1)
                      toBuffer:b destinationOffset:0 destinationBytesPerRow:32 destinationBytesPerImage:sizeof(pixels)];
        [blit endEncoding];
        PixelSurface image(64,32,false);
        encodeRender(device, commands, shaders, makeTarget(device, image), false, false, false);

        const auto before = readStats();
        try { finish(commands); }
        catch (const std::exception& e) { throw std::runtime_error(std::string(shape) + ": " + e.what()); }
        const auto after = readStats();
        require(after.compute == before.compute && after.joinedComputes == before.joinedComputes + 1 && after.submits == before.submits + 1 &&
                after.dispatches == before.dispatches + fixture.steps.size() &&
                after.inlineBlits == before.inlineBlits + 6 && after.blits == before.blits &&
                after.renders == before.renders + 1 && (after.order & UINT64_C(0xff)) == UINT64_C(0x13),
                "mixed Metal encoder order did not match one job of a compute/blit IB followed by a render IB");
        require(!std::memcmp(b.contents, pixels.data(), sizeof(pixels)), "GPU blit packet reference did not preserve its bytes");
        printf("GB7.1 %s: %zu Direct dispatches and six blits in one submit, followed by render\n",
               shape, fixture.steps.size());
    }
    printf("GB7.1 11/11 mixed Metal command buffers; zero Vulkan loads and submissions\n");
}

void heapCase(id<MTLDevice> device, id<MTLLibrary> shaders)
{
    auto* desc = [MTLHeapDescriptor new];
    desc.storageMode = MTLStorageModeShared;
    desc.size = 8192;
    auto heap = [device newHeapWithDescriptor:desc];
    require(heap && heap.type == MTLHeapTypeAutomatic && heap.size == 8192 &&
            heap.currentAllocatedSize == heap.size && heap.usedSize == 0, "automatic heap capacity");
    auto bufferSize = [device heapBufferSizeAndAlignWithLength:257 options:shared];
    require(bufferSize.size == 512 && bufferSize.align == 256, "heap buffer alignment");
    auto* image = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:8 height:8 mipmapped:NO];
    image.storageMode = MTLStorageModeShared;
    image.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    auto textureSize = [device heapTextureSizeAndAlignWithDescriptor:image];
    require(textureSize.align == 4096 && textureSize.size == 4096, "heap texture alignment");
    // Sanitizer instrumentation can inhibit ARC's autoreleased-return-value
    // optimization. Leave only our strong reference before testing reclamation.
    id<MTLBuffer> first;
    @autoreleasepool {
        first = [heap newBufferWithLength:257 options:shared];
    }
    auto second = [heap newBufferWithLength:256 options:shared];
    auto texture = [heap newTextureWithDescriptor:image];
    require(first && second && texture && texture.heap == heap && first.heap == heap &&
            second.gpuAddress == first.gpuAddress + 512, "automatic allocations overlap or are misaligned");
    require(heap.usedSize == 4864 && [heap maxAvailableSizeWithAlignment:4096] == 0 &&
            [heap maxAvailableSizeWithAlignment:256] == 3328 && [heap maxAvailableSizeWithAlignment:3] == 0,
            "automatic heap fragmentation");
    require(![heap newBufferWithLength:256 options:shared offset:0], "automatic heap accepted explicit offset");
    const auto recycled = first.gpuAddress;
    first = nil;
    auto reuse = [heap newBufferWithLength:255 options:shared];
    require(reuse && reuse.gpuAddress == recycled && heap.usedSize == 4608, "released hole was not reused");
    [reuse makeAliasable];
    require(reuse.isAliasable && heap.usedSize == 4352, "explicit aliasing did not release the reservation");
    auto alias = [heap newBufferWithLength:256 options:shared];
    require(alias.gpuAddress == recycled, "explicit alias did not reuse the reservation");

    desc.type = MTLHeapTypePlacement;
    auto placed = [device newHeapWithDescriptor:desc];
    auto at = [placed newBufferWithLength:256 options:shared offset:256];
    auto overlay = [placed newBufferWithLength:16 options:shared offset:256];
    auto tex = [placed newTextureWithDescriptor:image offset:4096];
    require(at && overlay && tex && at.heapOffset == 256 && tex.heapOffset == 4096 && at.gpuAddress == overlay.gpuAddress,
            "placement and overlapping offsets were not honored");
    require(![placed newBufferWithLength:256 options:shared offset:128] &&
            ![placed newBufferWithLength:1 options:shared offset:NSUIntegerMax] &&
            ![placed newBufferWithLength:257 options:shared offset:7936] &&
            ![placed newBufferWithLength:16 options:MTLResourceStorageModePrivate offset:0] &&
            ![placed newTextureWithDescriptor:image offset:256] && ![placed newTextureWithDescriptor:image],
            "placement heap accepted an invalid resource range or mode");
    std::array<uint32_t, 64> pixels{}, result{};
    pixels.fill(0x097ef23c);
    [tex replaceRegion:MTLRegionMake2D(0,0,8,8) mipmapLevel:0 withBytes:pixels.data() bytesPerRow:32];
    [tex getBytes:result.data() bytesPerRow:32 fromRegion:MTLRegionMake2D(0,0,8,8) mipmapLevel:0];
    require(result == pixels, "placement texture CPU I/O used the wrong range");

    // A default retained command owns referenced objects even before commit.
    // Its backing and heap reservation both become reusable at retirement.
    desc.type = MTLHeapTypeAutomatic;
    desc.size = 4096;
    auto pendingHeap = [device newHeapWithDescriptor:desc];
    auto commands = [[device newCommandQueue] commandBuffer];
    @autoreleasepool {
        auto pending = [pendingHeap newBufferWithLength:4096 options:shared];
        auto function = [shaders newFunctionWithName:@"generic_private"];
        auto pipeline = [device newComputePipelineStateWithFunction:function error:nil];
        auto enc = [commands computeCommandEncoder];
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:pending offset:0 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        [enc endEncoding];
    }
    auto reusedPending = [pendingHeap newBufferWithLength:4096 options:shared];
    require(!reusedPending && pendingHeap.usedSize == 4096,
            "retained uncommitted command released its recorded heap range");
    reusedPending = nil;
    finish(commands);
    require(pendingHeap.usedSize == 0 && [pendingHeap newBufferWithLength:4096 options:shared],
            "command completion did not release the retained heap range");

    const size_t page = size_t(getpagesize());
    auto* pages = mmap(nullptr, page * 2, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    require(pages != MAP_FAILED, "allocate host pages for no-copy subrange");
    auto* address = static_cast<std::byte*>(pages) + 64;
    const size_t length = page + 8;
    __block bool released = false;
    @autoreleasepool {
        auto imported = [device newBufferWithBytesNoCopy:address length:length options:shared
            deallocator:^(void* data, NSUInteger size) { released = data == address && size == length; }];
        require(imported && imported.contents == address && imported.length == length,
                "no-copy buffer did not preserve the caller's page subrange");
        auto work = [[device newCommandQueue] commandBuffer];
        auto encoder = [work blitCommandEncoder];
        [encoder fillBuffer:imported range:NSMakeRange(4, 4) value:0x71];
        [encoder endEncoding];
        finish(work);
        require(address[3] == std::byte{} && address[4] == std::byte{0x71} && address[8] == std::byte{},
                "imported buffer blit crossed its range");
    }
    require(released, "no-copy deallocator did not receive the original range");
    @autoreleasepool {
        auto odd = [device newBufferWithBytesNoCopy:address + 3 length:257 options:shared deallocator:nil];
        require(odd && odd.contents == address + 3 && odd.length == 257 &&
                (odd.gpuAddress & 4095) == 67, "byte-aligned no-copy buffer");
        auto function = [shaders newFunctionWithName:@"generic_private"];
        auto pipeline = [device newComputePipelineStateWithFunction:function error:nil];
        auto command = [[device newCommandQueue] commandBuffer];
        auto compute = [command computeCommandEncoder];
        [compute setComputePipelineState:pipeline];
        [compute setBuffer:odd offset:0 atIndex:0];
        [compute dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        [compute endEncoding];
        finish(command);
    }
    // Offset 128 plus three pitches and the last 16 RGBA pixels ends at 960.
    // The caller need not own another 192 bytes of unused row padding.
    constexpr size_t logicalEnd = 128 + 3 * 256 + 16 * 4;
    for (size_t bytes : {size_t(1089), logicalEnd}) @autoreleasepool {
        auto backing = [device newBufferWithBytesNoCopy:address length:bytes options:shared deallocator:nil];
        auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
            width:16 height:4 mipmapped:NO];
        desc.storageMode = MTLStorageModeShared;
        auto texture = [backing newTextureWithDescriptor:desc offset:128 bytesPerRow:256];
        require(texture && texture.bufferOffset == 128 && texture.buffer == backing,
                "no-copy texture needlessly required final row padding");
        address[logicalEnd] = std::byte{0x73};
        uint32_t pixel = 0x77331122;
        [texture replaceRegion:MTLRegionMake2D(15,3,1,1) mipmapLevel:0 withBytes:&pixel bytesPerRow:4];
        require(!std::memcmp(address + logicalEnd - sizeof(pixel), &pixel, sizeof(pixel)) &&
                address[logicalEnd] == std::byte{0x73}, "no-copy last pixel crossed its logical end");
    }
    @autoreleasepool {
        auto backing = [device newBufferWithBytesNoCopy:address length:logicalEnd - 1 options:shared deallocator:nil];
        auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
            width:16 height:4 mipmapped:NO];
        desc.storageMode = MTLStorageModeShared;
        auto texture = [backing newTextureWithDescriptor:desc offset:64 bytesPerRow:256];
        require(texture && texture.bufferOffset == 64 && texture.buffer == backing,
                "no-copy linear texture with sub-page head and tail");
        require(![backing newTextureWithDescriptor:desc offset:128 bytesPerRow:256],
                "no-copy texture exposed page padding");
        uint32_t pixel = 0x77331122;
        [texture replaceRegion:MTLRegionMake2D(0,0,1,1) mipmapLevel:0 withBytes:&pixel bytesPerRow:4];
        require(!std::memcmp(address + 64, &pixel, sizeof(pixel)), "texture aliases caller storage");
    }
    released = false;
    @autoreleasepool {
        auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
            width:16 height:4 mipmapped:NO];
        auto* start = address + 3;
        constexpr size_t extent = 1025;
        start[-1] = start[extent] = std::byte{0x73};
        auto texture = [(id)device newTextureWithBytesNoCopy:start length:extent descriptor:desc
            deallocator:^(void* ptr, NSUInteger n) { released = ptr == start && n == extent; }];
        require(texture && texture.buffer.contents == start && texture.bufferBytesPerRow == 256,
                "private no-copy image range and pitch");
        auto work = [[device newCommandQueue] commandBuffer];
        auto blit = [work blitCommandEncoder];
        auto data = [device newBufferWithLength:1024 options:shared];
        std::memset(data.contents, 0x53, 1024);
        [blit copyFromBuffer:data sourceOffset:0 sourceBytesPerRow:256 sourceBytesPerImage:1024
            sourceSize:MTLSizeMake(16,4,1) toTexture:texture destinationSlice:0 destinationLevel:0
            destinationOrigin:MTLOriginMake(0,0,0)];
        [blit endEncoding];
        finish(work);
        require(start[0] == std::byte{0x53} && start[831] == std::byte{0x53} &&
                start[-1] == std::byte{0x73} && start[extent] == std::byte{0x73}, "unaligned image blit guards");
    }
    require(released, "no-copy texture keeps caller and deallocator alive until retirement");
    munmap(pages, page * 2);
    puts("Automatic and placement buffers and textures, aliasing, bounds and GPU lease lifetime passed");
}

// dm-07 identity: a heap-backed texture or view must read the allocationID of the
// heap-placed resource itself, never of the heap (an NAMDirectObject, not an
// NAMDirectResource). The span identity stays stable across two lookups and two
// heaps stay distinct.
void heapViewIdentityCase(id<MTLDevice> device)
{
    auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                    width:8 height:8 mipmapped:YES];
    desc.storageMode = MTLStorageModeShared;
    auto* hd = [MTLHeapDescriptor new];
    hd.type = MTLHeapTypePlacement;
    hd.storageMode = MTLStorageModeShared;
    hd.size = 65536;
    auto* other = [MTLHeapDescriptor new];
    other.type = MTLHeapTypePlacement;
    other.storageMode = MTLStorageModeShared;
    other.size = 65536;
    auto heap = [device newHeapWithDescriptor:hd];
    auto second = [device newHeapWithDescriptor:other];
    require(heap && second, "allocate the heap view identity fixtures");
    const auto allocation = [device heapTextureSizeAndAlignWithDescriptor:desc];
    auto tex = [heap newTextureWithDescriptor:desc offset:allocation.align];
    auto twin = [second newTextureWithDescriptor:desc offset:allocation.align];
    auto view = [tex newTextureViewWithPixelFormat:desc.pixelFormat textureType:MTLTextureType2D
                                            levels:NSMakeRange(1, 1) slices:NSMakeRange(0, 1)];
    auto buffer = [heap newBufferWithLength:512 options:shared offset:allocation.align + allocation.size];
    auto* backing = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                       width:16 height:4 mipmapped:NO];
    backing.storageMode = MTLStorageModeShared;
    auto root = [buffer newTextureWithDescriptor:backing offset:64 bytesPerRow:64];
    auto bview = [root newTextureViewWithPixelFormat:backing.pixelFormat];
    require(tex && twin && view && buffer && root && bview && tex.heap == heap && buffer.heap == heap,
            "allocate heap texture, twin, view, buffer and buffer-backed fixtures");
    auto u64 = [](id obj, const char* name) {
        return ((uint64_t (*)(id, SEL))objc_msgSend)(obj, sel_registerName(name));
    };
    // Identity is the placement resource's own allocationID: stable across two
    // lookups, unique per resource, and never the heap's (an NAMDirectObject).
    const auto textureIdentity = u64(tex, "allocationID");
    require(textureIdentity && textureIdentity == u64(tex, "allocationID") &&
            textureIdentity == u64(tex, "uniqueIdentifier"),
            "heap texture identity is stable across two lookups");
    require(u64(twin, "allocationID") && u64(twin, "allocationID") != textureIdentity,
            "two heaps produced the same placement texture identity");
    require(u64(buffer, "allocationID") && u64(buffer, "allocationID") != textureIdentity &&
            u64(buffer, "allocationID") == u64(buffer, "uniqueIdentifier"),
            "heap buffer identity is stable and distinct from the texture");
    require(u64(root, "allocationID") && u64(root, "allocationID") != textureIdentity,
            "buffer-backed root identity is distinct from the heap texture");
    require(u64(view, "allocationID") && u64(view, "allocationID") == u64(view, "uniqueIdentifier") &&
            u64(bview, "allocationID") && u64(bview, "allocationID") == u64(bview, "uniqueIdentifier"),
            "heap-placed views keep their own stable resource identity");
    // The span getters are the regression surface: they used to send
    // allocationID to the heap and abort. Resolve real spans on every fixture.
    require(tex.bufferOffset == 0 && tex.heapOffset == allocation.align &&
            view.bufferOffset != tex.bufferOffset && view.bufferBytesPerRow > 0,
            "heap texture and mip view spans resolved their own subresource");
    require(root.bufferOffset == 64 && bview.bufferOffset == root.bufferOffset &&
            bview.bufferBytesPerRow == root.bufferBytesPerRow,
            "buffer-backed heap texture view span resolved");
    const auto surface = [(id)view renderSurface:0 slice:0];
    require(surface.memory.buffer && surface.memory.offset == view.bufferOffset,
            "heap view render surface resolved through the span");
    puts("Heap texture and view identity are stable, distinct per heap and owned by the placement resource");
}

void pipelinedCase(id<MTLDevice> device, id<MTLLibrary> shaders, std::string_view scenario)
{
    const bool timeout = scenario == "pipeline-timeout";
    const bool busy = scenario == "pipeline-busy";
    auto queue = [device newCommandQueue];
    auto function = [shaders newFunctionWithName:@"generic_private"];
    auto pipeline = [device newComputePipelineStateWithFunction:function error:nil];
    auto releases = std::make_shared<std::atomic<unsigned>>(0);
    auto first = [queue commandBuffer];
    auto second = [queue commandBuffer];
    __block unsigned order = 0;
    auto append = [&](id<MTLCommandBuffer> cb, id<MTLBuffer> buffer) {
        auto encoder = [cb computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:buffer offset:0 atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        [encoder endEncoding];
    };
    @autoreleasepool {
        for (id<MTLCommandBuffer> cb in @[first, second]) {
            void* pages = mmap(nullptr, 16384, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            require(pages != MAP_FAILED, "pipeline import allocation");
            auto buffer = [device newBufferWithBytesNoCopy:pages length:16384 options:shared
                deallocator:^(void* address, NSUInteger length) {
                    ++*releases;
                    munmap(address, length);
                }];
            require(buffer != nil, "pipeline import");
            append(cb, buffer);
        }
    }
    [first addCompletedHandler:^(id<MTLCommandBuffer>) { order = order * 10 + 1; }];
    [second addCompletedHandler:^(id<MTLCommandBuffer>) { order = order * 10 + 2; }];
    const auto before = readStats();
    [first enqueue];
    [second commit];
    require(readStats().compute == before.compute, "crossed an enqueue hole");
    [first commit];
    if (!timeout && !busy) {
        auto wait = symbol<decltype(&piano_phase3_host_wait_for_fence)>("piano_phase3_host_wait_for_fence");
        auto release = symbol<decltype(&piano_phase3_host_release_fence)>("piano_phase3_host_release_fence");
        const bool held = wait();
        const auto snapshot = readStats();
        const bool live = first.status == MTLCommandBufferStatusScheduled &&
            second.status == MTLCommandBufferStatusScheduled && releases->load() == 0;
        release();
        require(held && live && snapshot.compute == before.compute + 2 && snapshot.retired == before.retired,
                "two queued commands must stay live behind the held tail fence");
    }
    [second waitUntilCompleted];
    [first waitUntilCompleted];
    const auto after = readStats();
    const auto expected = timeout ? MTLCommandBufferStatusError : MTLCommandBufferStatusCompleted;
    require(first.status == expected && second.status == expected && order == 12 &&
            after.compute == before.compute + 2 && after.waits == before.waits + (busy ? 2 : 1) &&
            after.busy == before.busy + busy && after.retired == before.retired + (timeout ? 0 : 2) &&
            releases->load() == (timeout ? 0 : 2), "paired completion, timeout retention or Busy retry");
    if (timeout) {
        auto next = [queue commandBuffer];
        [next commit];
        [next waitUntilCompleted];
        const auto deferred = readStats();
        require(next.status == MTLCommandBufferStatusError && deferred.compute == after.compute &&
                deferred.waits == after.waits + 1 && deferred.retired == after.retired &&
                deferred.opens == 1 && releases->load() == 0,
                "resync against a fence that still times out must keep the imports pending");
        puts("Persistent timeout re-waited the oldest fence and retained both imports");
        return;
    }
    auto chunks = [queue commandBuffer];
    for (unsigned i = 0; i < 33; ++i)
        append(chunks, [device newBufferWithLength:256 options:shared]);
    finish(chunks);
    const auto done = readStats();
    require(done.compute == after.compute + 3 && done.retired == after.retired + 3 &&
            done.waits == after.waits + (busy ? 3 : 2) && done.dispatches == after.dispatches + 33 &&
            done.dependencyBarriers == after.dependencyBarriers + 30,
            "merged independent encoders lost a clean/invalidate or exceeded the chunk limit");
    puts("Paired queue order, import lifetime, 33 encoders, 30 GPU barriers and three bounded submits passed");

    auto buffer = [device newBufferWithLength:256 options:shared];
    for (unsigned count : {16u, 320u, 321u}) {
        auto command = [queue commandBuffer];
        auto encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:buffer offset:0 atIndex:0];
        for (unsigned i = 0; i < count; ++i)
            [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        [encoder endEncoding];
        const auto start = readStats();
        finish(command);
        const auto end = readStats();
        const unsigned chunks = (count + 319) / 320;
        require(end.compute == start.compute + chunks && end.retired == start.retired + chunks &&
                end.dispatches == start.dispatches + count && end.waits == start.waits + (busy ? chunks : 1) &&
                end.dependencyBarriers == start.dependencyBarriers + count - chunks,
                "single encoder lost a dependency, submit or tail wait");
    }
}

void windowCase(id<MTLDevice> device, id<MTLLibrary> shaders, std::string_view scenario)
{
    const bool busy = scenario.ends_with("-busy");
    const bool timeout = scenario.ends_with("-timeout");
    const bool discard = scenario == "window-discard";
    const bool split = scenario == "window-joined-split-timeout";
    const bool joined = scenario.starts_with("window-joined");
    const unsigned submits = split ? 3 : joined ? 1 : 4;
    auto queue = [device newCommandQueue];
    auto pipeline = [device newComputePipelineStateWithFunction:[shaders newFunctionWithName:@"generic_private"]
                                                          error:nil];
    auto encode = [&](id<MTLCommandBuffer> cb, unsigned launches) {
        // Independent buffers still require a barrier between joined commands.
        auto buffer = [device newBufferWithLength:256 options:shared];
        auto encoder = [cb computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:buffer offset:0 atIndex:0];
        for (unsigned i = 0; i < launches; ++i) {
            if (i == launches / 2)
                [encoder insertDebugSignpost:@"timing boundary fixture"];
            [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        }
        [encoder endEncoding];
    };
    const auto before = readStats();
    __block unsigned order = 0;
    __block std::array<double, 4> ends{}, begins{};
    id<MTLCommandBuffer> commands[4];
    for (unsigned i = 0; i < 4; ++i) {
        commands[i] = [queue commandBuffer];
        encode(commands[i], split && i == 0 ? 65 : 1);
        [commands[i] addCompletedHandler:^(id<MTLCommandBuffer> done) {
            begins[i] = done.GPUStartTime;
            ends[i] = done.GPUEndTime;
            order = order * 10 + i + 1;
        }];
        [commands[i] enqueue];
    }
    for (unsigned i = 4; i; --i)
        [commands[i - 1] commit];
    if (!busy && !timeout && !discard) {
        const bool held = symbol<decltype(&piano_phase3_host_wait_for_fence)>("piano_phase3_host_wait_for_fence")();
        const auto snapshot = readStats();
        bool scheduled = true;
        for (auto command : commands)
            scheduled &= command.status == MTLCommandBufferStatusScheduled;
        symbol<decltype(&piano_phase3_host_release_fence)>("piano_phase3_host_release_fence")();
        require(held && scheduled && snapshot.compute == before.compute + submits && snapshot.retired == before.retired,
                "four commands must remain scheduled behind the held fence");
    }
    for (unsigned i = 0; i < std::size(commands); ++i) {
        auto command = commands[i];
        [command waitUntilCompleted];
        require(command.status == (timeout || (discard && i == 0) ?
                MTLCommandBufferStatusError : MTLCommandBufferStatusCompleted),
                "four-slot command status");
    }
    const auto after = readStats();
    require(order == 1234 && after.compute == before.compute + submits &&
            after.waits == before.waits + (busy ? submits : discard ? 2 : 1) &&
            after.retired == before.retired + (timeout ? 0 : submits) &&
            after.dependencyBarriers == before.dependencyBarriers + (joined && !timeout ? 3 : 0),
            "four-slot retirement order or command boundary lost");
    if (timeout) {
        for (unsigned i = 0; i < 4; ++i)
            require(!begins[i] && !ends[i], "unverified command published GPU endpoints");
        return;
    }

    if (discard) {
        require(!begins[0] && !ends[0] && ends[1] > begins[1], "discarded compute published endpoints");
        auto next = [queue commandBuffer];
        encode(next, 1);
        finish(next);
        require(readStats().opens == 1 && readStats().retired == after.retired + 1,
                "the compute window must remain usable after a discarded fence");
        return;
    }

    if (joined) {
        for (unsigned i = 0; i < 4; ++i)
            require(begins[i] > 0 && ends[i] > begins[i] && (!i || ends[i - 1] <= begins[i]),
                    "joined callbacks did not observe distinct ordered GPU intervals");
        // Five chunks retire 3 + 2. Two follower IBs fit the tail, with
        // three commands sharing the first and a fourth in the second.
        id<MTLCommandBuffer> graph[5];
        order = 0;
        for (unsigned i = 0; i < 5; ++i) {
            graph[i] = [queue commandBuffer];
            encode(graph[i], i == 0 ? 257 : i == 4 ? 32 : 12);
            [graph[i] addCompletedHandler:^(id<MTLCommandBuffer>) { order = order * 10 + i + 1; }];
            [graph[i] enqueue];
        }
        for (unsigned i = 5; i; --i)
            [graph[i - 1] commit];
        [graph[4] waitUntilCompleted];
        auto grouped = readStats();
        require(order == 12345 && grouped.compute == after.compute + 7 &&
                grouped.retired == after.retired + 7 && grouped.waits == after.waits + (busy ? 7 : 2) &&
                grouped.dispatches == after.dispatches + 325 &&
                grouped.dependencyBarriers == after.dependencyBarriers + 318,
                "split leader failed to share its last wait with queued followers");

        // Reject the middle grid during PM4 preparation, before the doorbell.
        // Valid neighbors must each run exactly once and complete in order.
        auto first = [queue commandBuffer], invalid = [queue commandBuffer], last = [queue commandBuffer];
        encode(first, 65);
        [first enqueue];
        auto encoder = [invalid computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:[device newBufferWithLength:256 options:shared] offset:0 atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(UINT32_MAX,1,1) threadsPerThreadgroup:MTLSizeMake(2,1,1)];
        [encoder endEncoding];
        require(!invalid.error, "invalid grid must reach submit validation");
        encode(last, 1);
        auto neighbor = [queue commandBuffer];
        encode(neighbor, 1);
        [neighbor commit];
        [invalid commit];
        [last commit];
        [first commit];
        [last waitUntilCompleted];
        auto retried = readStats();
        require(first.status == MTLCommandBufferStatusCompleted && invalid.status == MTLCommandBufferStatusError &&
                neighbor.status == MTLCommandBufferStatusCompleted && last.status == MTLCommandBufferStatusCompleted &&
                retried.dispatches == grouped.dispatches + 67 && retried.compute == grouped.compute + 4 &&
                retried.retired == grouped.retired + 4,
                "pre-submit rejection failed a neighbor or duplicated execution");
        require(first.GPUStartTime > 0 && first.GPUEndTime > first.GPUStartTime &&
                !invalid.GPUStartTime && !invalid.GPUEndTime && last.GPUStartTime > first.GPUEndTime,
                "split and retried GPU timings were lost or fabricated");
        return;
    }

    // Eight IBs. Retire 3 + 3 + 2, or one at a time under backpressure.
    auto chunks = [queue commandBuffer];
    encode(chunks, 449);
    finish(chunks);
    const auto done = readStats();
    require(done.compute == after.compute + 8 && done.retired == after.retired + 8 &&
            done.waits == after.waits + (busy ? 8 : 3) && done.dispatches == after.dispatches + 449 &&
            done.dependencyBarriers == after.dependencyBarriers + 441, "sliding prefix or WAW barrier lost");
}

uint32_t expectedChainAcc(uint32_t seed, uint32_t steps)
{
    uint32_t acc = seed;
    for (uint32_t i = 0; i < steps; ++i)
        acc = acc * 1664525u + (i ^ 0x9e3779b9u) + 1013904223u;
    return acc;
}

uint64_t fnv1aHost(const uint8_t* bytes, size_t count)
{
    uint64_t hash = UINT64_C(0xcbf29ce484222325);
    for (size_t i = 0; i < count; ++i)
        hash = (hash ^ bytes[i]) * UINT64_C(0x100000001b3);
    return hash;
}

std::vector<DirectHostFenceEvent> readFenceEvents()
{
    auto fn = symbol<decltype(&piano_phase3_host_events)>("piano_phase3_host_events");
    const size_t n = fn(nullptr, 0);
    std::vector<DirectHostFenceEvent> out(n);
    if (n)
        fn(out.data(), n);
    return out;
}

// A texture copy between two render passes of one command buffer queues behind the first pass:
// the task loop does not drain the render queue before it (W-098 review F1). The host's fence
// events list every wait, so the one wait is the completion wait.
void copyBetweenPassesCase(id<MTLDevice> device)
{
    auto recordStream = symbol<decltype(&piano_phase3_host_record_stream)>("piano_phase3_host_record_stream");
    auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                    width:64 height:32 mipmapped:NO];
    desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    desc.storageMode = MTLStorageModeShared;
    id<MTLTexture> first = [device newTextureWithDescriptor:desc], second = [device newTextureWithDescriptor:desc];
    id<MTLTexture> source = [device newTextureWithDescriptor:desc], copy = [device newTextureWithDescriptor:desc];
    require(first && second && source && copy, "allocate copy-between-passes textures");
    std::vector<uint32_t> seed(64 * 32);
    for (size_t i = 0; i < seed.size(); ++i)
        seed[i] = uint32_t(i * 2654435761u) | 0xff000000u;
    [source replaceRegion:MTLRegionMake2D(0, 0, 64, 32) mipmapLevel:0 withBytes:seed.data() bytesPerRow:64 * 4];
    // The upload is a job of no command queue: over before the events are listed.
    std::vector<uint32_t> uploaded(seed.size());
    [source getBytes:uploaded.data() bytesPerRow:64 * 4 fromRegion:MTLRegionMake2D(0, 0, 64, 32) mipmapLevel:0];
    require(uploaded == seed, "the upload holds its pixels");
    auto pass = [](id<MTLCommandBuffer> commands, id<MTLTexture> target) {
        auto* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = target;
        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        [[commands renderCommandEncoderWithDescriptor:rpd] endEncoding];
    };
    auto queue = [device newCommandQueue];
    recordStream(true);
    auto commands = [queue commandBuffer];
    pass(commands, first);
    auto blit = [commands blitCommandEncoder];
    [blit copyFromTexture:source sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(64, 32, 1) toTexture:copy destinationSlice:0 destinationLevel:0
        destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit endEncoding];
    pass(commands, second);
    finish(commands);
    const auto events = readFenceEvents();
    recordStream(false);
    require(std::ranges::count_if(events, [](const DirectHostFenceEvent& event) { return event.isWait != 0; }) == 1,
            "a texture copy between two passes drained the render queue");
    std::vector<uint32_t> pixels(64 * 32);
    [copy getBytes:pixels.data() bytesPerRow:64 * 4 fromRegion:MTLRegionMake2D(0, 0, 64, 32) mipmapLevel:0];
    require(pixels == seed, "the copy between two passes holds the source's pixels");
    puts("Direct texture copy between two passes queued without a render-queue drain");
}

void depthPrefixCase(id<MTLDevice> device, id<MTLLibrary> shaders, std::string_view scenario)
{
    const bool depth1 = scenario == "depth1-drain";
    const bool depth2 = scenario == "depth2-prefix";
    const bool depth2Timeout = scenario == "depth2-prefix-timeout";
    const bool depth4Default = scenario == "depth4-default-stream";
    auto queue = [device newCommandQueue];
    auto pipeline = [device newComputePipelineStateWithFunction:[shaders newFunctionWithName:@"gb_fluid"] error:nil];
    require(pipeline != nil, "create gb_fluid pipeline for depth prefix test");
    auto recordStream = symbol<decltype(&piano_phase3_host_record_stream)>("piano_phase3_host_record_stream");
    auto setCompletion = symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion");

    constexpr unsigned chunkSize = 64;
    if (depth2Timeout) {
        auto releases = std::make_shared<std::atomic<unsigned>>(0);
        auto cb = [queue commandBuffer];
        @autoreleasepool {
            void* pages = mmap(nullptr, 16384, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            require(pages != MAP_FAILED, "allocate depth-2 timeout import");
            auto imported = [device newBufferWithBytesNoCopy:pages length:16384 options:shared
                deallocator:^(void* ptr, NSUInteger len) {
                    ++*releases;
                    munmap(ptr, len);
                }];
            auto dst = [device newBufferWithLength:512 options:shared];
            require(imported && dst, "depth-2 timeout buffers");
            auto encoder = [cb computeCommandEncoder];
            [encoder setComputePipelineState:pipeline];
            [encoder setBuffer:imported offset:0 atIndex:0];
            [encoder setBuffer:dst offset:0 atIndex:1];
            for (unsigned i = 0; i < 3 * chunkSize; ++i)
                [encoder dispatchThreadgroups:MTLSizeMake(i + 1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [encoder endEncoding];
        }
        const auto before = readStats();
        recordStream(true);
        [cb commit];
        [cb waitUntilCompleted];
        const auto events = readFenceEvents();
        recordStream(false);
        const auto after = readStats();
        require(cb.status == MTLCommandBufferStatusError, "depth-2 prefix timeout did not fail command buffer");
        require(cb.error && [cb.error.localizedDescription containsString:@"Direct compute prefix timed out"],
                "depth-2 prefix timeout did not report prefix wait timeout");
        require(events.size() == 3 && !events[0].isWait && !events[1].isWait &&
                events[2].isWait && events[2].timedOut &&
                events[2].fence == events[0].fence && events[2].tailFence == events[1].fence &&
                events[2].fence != events[2].tailFence &&
                events[2].inFlightBefore == 2 && events[2].inFlightAfter == 2 && events[2].retired == 0,
                "depth-2 prefix timeout did not wait on previous fence before IB3");
        require(after.compute == before.compute + 2 && after.waits == before.waits + 1 &&
                after.retired == before.retired && after.peakInFlight == 2 && releases->load() == 0,
                "depth-2 prefix timeout submitted IB3 or released unretired import");
        auto follow = [queue commandBuffer];
        auto enc = [follow computeCommandEncoder];
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:[device newBufferWithLength:512 options:shared] offset:0 atIndex:0];
        [enc setBuffer:[device newBufferWithLength:512 options:shared] offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        recordStream(true);
        [follow commit];
        [follow waitUntilCompleted];
        const auto retry = readFenceEvents();
        recordStream(false);
        const auto recovered = readStats();
        require(follow.status == MTLCommandBufferStatusCompleted && cb.status == MTLCommandBufferStatusError &&
                recovered.opens == 1 && recovered.compute == after.compute + 1 && recovered.waits == after.waits + 3 &&
                recovered.retired == after.retired + 3 && releases->load() == 1,
                "resync must retire both pending IBs and release the import before the next batch completes");
        require(retry.size() == 4 && retry[0].isWait && retry[0].fence == events[0].fence &&
                retry[1].isWait && retry[1].fence == events[1].fence && !retry[2].isWait &&
                retry[3].isWait && retry[3].fence == retry[2].fence,
                "resync must re-wait the old fences in order before accepting the third IB");
        puts("Depth-2 prefix timeout retained its import until both fences retired on the same connection");
        return;
    }

    static std::vector<unsigned> gChainExec;
    static bool gChainCheckDep = false;
    auto installChain = [&](unsigned steps, bool checkDep) {
        gChainExec.assign(steps, 0);
        gChainCheckDep = checkDep;
        setCompletion(+[](const detail::MockDispatch& dispatch) {
            require(dispatch.groups[0] >= 1, "missing dependent step id");
            const uint32_t step = dispatch.groups[0] - 1;
            require(step < gChainExec.size(), "dependent step id out of range");
            require(gChainExec[step] == 0, "dependent dispatch executed more than once");
            ++gChainExec[step];
            require(dispatch.arguments[0].bytes.size() >= 8 && dispatch.arguments[1].bytes.size() >= 8,
                    "dependent chain buffer too small");
            uint32_t inWords[2]{};
            std::memcpy(inWords, dispatch.arguments[0].bytes.data(), sizeof(inWords));
            require(inWords[1] == step, "dependent dispatch ran out of FIFO order");
            uint32_t outWords[2]{
                inWords[0] * 1664525u + (step ^ 0x9e3779b9u) + 1013904223u,
                step + 1,
            };
            std::memcpy(dispatch.arguments[1].bytes.data(), outWords, sizeof(outWords));
            if (gChainCheckDep && (step % chunkSize) != 0)
                require(dispatch.dependency_barrier && !dispatch.pipelined,
                        "dependent serial chain lost dependency barrier");
        });
    };

    auto initPair = [&](id<MTLBuffer> bufA, id<MTLBuffer> bufB, uint32_t seed) {
        std::memset(bufA.contents, 0, bufA.length);
        std::memset(bufB.contents, 0, bufB.length);
        auto* words = static_cast<uint32_t*>(bufA.contents);
        words[0] = seed;
        words[1] = 0;
    };

    auto encodeRange = [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> bufA, id<MTLBuffer> bufB,
                           unsigned firstStep, unsigned count) {
        [enc setComputePipelineState:pipeline];
        for (unsigned i = 0; i < count; ++i) {
            const unsigned step = firstStep + i;
            id<MTLBuffer> src = (step % 2 == 0) ? bufA : bufB;
            id<MTLBuffer> dst = (step % 2 == 0) ? bufB : bufA;
            [enc setBuffer:src offset:0 atIndex:0];
            [enc setBuffer:dst offset:0 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(step + 1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    };

    auto checkChainOutput = [&](id<MTLBuffer> finalBuf, uint32_t seed, unsigned steps, const char* msg) {
        for (unsigned i = 0; i < steps; ++i)
            require(gChainExec[i] == 1, "dependent step did not execute exactly once");
        uint32_t words[2]{};
        std::memcpy(words, finalBuf.contents, sizeof(words));
        require(words[0] == expectedChainAcc(seed, steps) && words[1] == steps, msg);
    };

    auto bufA = [device newBufferWithLength:512 options:shared];
    auto bufB = [device newBufferWithLength:512 options:shared];
    auto mirror = [device newBufferWithLength:512 options:shared];
    require(bufA && bufB && mirror, "allocate depth prefix test buffers");

    if (depth4Default) {
        recordStream(true);
        // Part 1: 8 IBs (512 dependent dispatches) at default depth 4 -> waits on f3, f6, f8.
        constexpr uint32_t seed1 = 0x13572468u;
        constexpr unsigned steps1 = 8 * chunkSize;
        initPair(bufA, bufB, seed1);
        installChain(steps1, true);
        auto cb1 = [queue commandBuffer];
        auto enc1 = [cb1 computeCommandEncoder];
        encodeRange(enc1, bufA, bufB, 0, steps1);
        [enc1 endEncoding];
        finish(cb1);
        setCompletion(nullptr);
        checkChainOutput(bufA, seed1, steps1, "depth-4 default 8-IB chain output mismatch");

        const auto ev1 = readFenceEvents();
        require(ev1.size() == 11, "depth-4 default 8-IB expected 8 submits and 3 waits");
        for (size_t i : {0u, 1u, 2u, 3u, 5u, 6u, 7u, 9u})
            require(!ev1[i].isWait && ev1[i].ibBytes > 0, "expected submit with captured PM4 IB");
        require(ev1[4].isWait && ev1[4].fence == ev1[2].fence && ev1[4].tailFence == ev1[3].fence &&
                ev1[4].inFlightBefore == 4 && ev1[4].retired == 3 && ev1[4].inFlightAfter == 1,
                "depth-4 default first prefix wait did not retire f1..f3");
        require(ev1[8].isWait && ev1[8].fence == ev1[6].fence && ev1[8].tailFence == ev1[7].fence &&
                ev1[8].inFlightBefore == 4 && ev1[8].retired == 3 && ev1[8].inFlightAfter == 1,
                "depth-4 default second prefix wait did not retire f4..f6");
        require(ev1[10].isWait && ev1[10].fence == ev1[9].fence && ev1[10].tailFence == ev1[9].fence &&
                ev1[10].inFlightBefore == 2 && ev1[10].retired == 2 && ev1[10].inFlightAfter == 0,
                "depth-4 default final drain did not retire f7..f8");

        // Part 2: 4 IBs (256 dependent dispatches) + 3 ordered inline blits -> 1 final drain wait.
        constexpr uint32_t seed2 = 0x24681357u;
        constexpr unsigned steps2 = 4 * chunkSize;
        initPair(bufA, bufB, seed2);
        std::memset(mirror.contents, 0, mirror.length);
        installChain(steps2, true);
        auto cb2 = [queue commandBuffer];
        for (unsigned c = 0; c < 4; ++c) {
            auto enc = [cb2 computeCommandEncoder];
            encodeRange(enc, bufA, bufB, c * chunkSize, chunkSize);
            [enc endEncoding];
            if (c < 3) {
                auto blit = [cb2 blitCommandEncoder];
                [blit copyFromBuffer:bufA sourceOffset:0 toBuffer:mirror destinationOffset:c * 16 size:16];
                [blit endEncoding];
            }
        }
        finish(cb2);
        setCompletion(nullptr);
        checkChainOutput(bufA, seed2, steps2, "depth-4 default 4-IB compute+blit output mismatch");
        for (unsigned c = 0; c < 3; ++c) {
            uint32_t snap[2]{};
            std::memcpy(snap, static_cast<const uint8_t*>(mirror.contents) + c * 16, sizeof(snap));
            require(snap[0] == expectedChainAcc(seed2, (c + 1) * chunkSize) && snap[1] == (c + 1) * chunkSize,
                    "depth-4 default inline blit snapshot mismatch");
        }

        const auto allEvents = readFenceEvents();
        require(allEvents.size() == 16, "depth-4 default expected 12 submits and 4 waits total");
        require(allEvents[15].isWait && allEvents[15].fence == allEvents[14].fence &&
                allEvents[15].tailFence == allEvents[14].fence && allEvents[15].inFlightBefore == 4 &&
                allEvents[15].retired == 4 && allEvents[15].inFlightAfter == 0,
                "depth-4 default 4-IB compute+blit did not retire in one tail drain");

        auto readStream = symbol<decltype(&piano_phase3_host_command_stream)>("piano_phase3_host_command_stream");
        const size_t streamLen = readStream(nullptr, 0);
        require(streamLen > 0, "depth-4 default captured empty command stream");
        std::vector<uint8_t> stream(streamLen);
        readStream(stream.data(), streamLen);
        recordStream(false);
        if (const char* outPath = std::getenv("PIANO_PHASE3_HOST_STREAM_OUT"); outPath && *outPath) {
            FILE* f = std::fopen(outPath, "wb");
            require(f != nullptr, "open PIANO_PHASE3_HOST_STREAM_OUT");
            const size_t written = std::fwrite(stream.data(), 1, stream.size(), f);
            std::fclose(f);
            require(written == stream.size(), "write PIANO_PHASE3_HOST_STREAM_OUT");
        }
        const auto stats = readStats();
        require(stats.compute == 12 && stats.retired == 12 && stats.waits == 4 &&
                stats.peakInFlight == 4 && stats.busy == 0 && stats.dispatches == 768 && stats.inlineBlits == 3,
                "depth-4 default host stats mismatch");
        printf("depth4-stream bytes=%zu fnv1a=%016llx submits=%u waits=%u peak_in_flight=%u\n",
               stream.size(), (unsigned long long)fnv1aHost(stream.data(), stream.size()),
               stats.compute, stats.waits, stats.peakInFlight);
        return;
    }

    require(depth1 || depth2, "unexpected depth prefix scenario");
    // Part 1: 5-IB dependent serial chain (320 dispatches).
    constexpr uint32_t seed1 = 0x13572468u;
    constexpr unsigned steps1 = 5 * chunkSize;
    initPair(bufA, bufB, seed1);
    installChain(steps1, true);
    recordStream(true);
    {
        auto cb = [queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        encodeRange(enc, bufA, bufB, 0, steps1);
        [enc endEncoding];
        finish(cb);
    }
    setCompletion(nullptr);
    const auto ev1 = readFenceEvents();
    checkChainOutput(bufA, seed1, steps1, "5-IB dependent chain output mismatch");
    if (depth2) {
        // 5 submits + 3 prefix waits (f1, f2, f3) + 1 final drain (f5) = 9 events.
        require(ev1.size() == 9, "depth-2 5-IB expected 5 submits and 4 waits");
        for (size_t i : {0u, 1u, 3u, 5u, 7u})
            require(!ev1[i].isWait && ev1[i].inFlightAfter <= 2, "depth-2 exceeded 2 IBs in flight");
        // Gate wait #1 before IB3: wait(f1), tail is f2, leaves f2 queued.
        require(ev1[2].isWait && ev1[2].fence == ev1[0].fence && ev1[2].tailFence == ev1[1].fence &&
                ev1[2].fence != ev1[2].tailFence && ev1[2].inFlightBefore == 2 &&
                ev1[2].retired == 1 && ev1[2].inFlightAfter == 1,
                "depth-2 gate #1 did not wait on previous fence");
        // Gate wait #2 before IB4: wait(f2), tail is f3, leaves f3 queued.
        require(ev1[4].isWait && ev1[4].fence == ev1[1].fence && ev1[4].tailFence == ev1[3].fence &&
                ev1[4].fence != ev1[4].tailFence && ev1[4].inFlightBefore == 2 &&
                ev1[4].retired == 1 && ev1[4].inFlightAfter == 1,
                "depth-2 gate #2 did not wait on previous fence");
        // Gate wait #3 before IB5: wait(f3), tail is f4, leaves f4 queued.
        require(ev1[6].isWait && ev1[6].fence == ev1[3].fence && ev1[6].tailFence == ev1[5].fence &&
                ev1[6].fence != ev1[6].tailFence && ev1[6].inFlightBefore == 2 &&
                ev1[6].retired == 1 && ev1[6].inFlightAfter == 1,
                "depth-2 gate #3 did not wait on previous fence");
        // Final drain: wait(f5), retires f4 and f5.
        require(ev1[8].isWait && ev1[8].fence == ev1[7].fence && ev1[8].tailFence == ev1[7].fence &&
                ev1[8].inFlightBefore == 2 && ev1[8].retired == 2 && ev1[8].inFlightAfter == 0,
                "depth-2 5-IB final drain did not retire remaining 2 IBs");
    } else {
        // Depth 1: 5 submits + 5 full drains = 10 events, alternating S, W.
        require(ev1.size() == 10, "depth-1 5-IB expected 5 submits and 5 drains");
        for (unsigned k = 0; k < 5; ++k) {
            const auto& sub = ev1[2 * k];
            const auto& wt = ev1[2 * k + 1];
            require(!sub.isWait && sub.inFlightBefore == 0 && sub.inFlightAfter == 1,
                    "depth-1 submit exceeded 1 IB in flight");
            require(wt.isWait && wt.fence == sub.fence && wt.tailFence == sub.fence &&
                    wt.inFlightBefore == 1 && wt.retired == 1 && wt.inFlightAfter == 0,
                    "depth-1 wait did not drain the single queued IB");
        }
    }
    uint32_t res1[2]{};
    std::memcpy(res1, bufA.contents, sizeof(res1));

    // Part 2: 4-IB dependent compute + 3 inline blits (256 dispatches, 3 blits).
    constexpr uint32_t seed2 = 0x24681357u;
    constexpr unsigned steps2 = 4 * chunkSize;
    initPair(bufA, bufB, seed2);
    std::memset(mirror.contents, 0, mirror.length);
    installChain(steps2, true);
    recordStream(true);
    {
        auto cb = [queue commandBuffer];
        for (unsigned c = 0; c < 4; ++c) {
            auto enc = [cb computeCommandEncoder];
            encodeRange(enc, bufA, bufB, c * chunkSize, chunkSize);
            [enc endEncoding];
            if (c < 3) {
                auto blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:bufA sourceOffset:0 toBuffer:mirror destinationOffset:c * 16 size:16];
                [blit endEncoding];
            }
        }
        finish(cb);
    }
    setCompletion(nullptr);
    const auto ev2 = readFenceEvents();
    checkChainOutput(bufA, seed2, steps2, "4-IB compute+blit chain output mismatch");
    uint32_t snaps[6]{};
    for (unsigned c = 0; c < 3; ++c) {
        std::memcpy(&snaps[2 * c], static_cast<const uint8_t*>(mirror.contents) + c * 16, 8);
        require(snaps[2 * c] == expectedChainAcc(seed2, (c + 1) * chunkSize) &&
                snaps[2 * c + 1] == (c + 1) * chunkSize, "inline blit snapshot mismatch");
    }
    if (depth2) {
        require(ev2.size() == 7, "depth-2 4-IB compute+blit expected 4 submits and 3 waits");
        require(ev2[2].isWait && ev2[2].fence == ev2[0].fence && ev2[2].tailFence == ev2[1].fence &&
                ev2[2].inFlightAfter == 1 && ev2[2].retired == 1, "depth-2 blit gate #1 did not prefix-retire");
        require(ev2[4].isWait && ev2[4].fence == ev2[1].fence && ev2[4].tailFence == ev2[3].fence &&
                ev2[4].inFlightAfter == 1 && ev2[4].retired == 1, "depth-2 blit gate #2 did not prefix-retire");
        require(ev2[6].isWait && ev2[6].fence == ev2[5].fence && ev2[6].tailFence == ev2[5].fence &&
                ev2[6].inFlightAfter == 0 && ev2[6].retired == 2, "depth-2 blit final drain mismatch");
    } else {
        require(ev2.size() == 8, "depth-1 4-IB compute+blit expected 4 submits and 4 drains");
    }
    uint32_t res2[2]{};
    std::memcpy(res2, bufA.contents, sizeof(res2));

    // Part 3: Pre-submit validation rejection on IB3 right after prefix wait,
    // followed by a valid 3-IB dependent chain executing every IB exactly once.
    constexpr uint32_t seed3 = 0x55aa33ccu;
    initPair(bufA, bufB, seed3);
    std::memset(mirror.contents, 0, mirror.length);
    installChain(2 * chunkSize, true);
    recordStream(true);
    {
        auto bad = [queue commandBuffer];
        auto enc0 = [bad computeCommandEncoder];
        encodeRange(enc0, bufA, bufB, 0, chunkSize);
        [enc0 endEncoding];
        auto blit = [bad blitCommandEncoder];
        [blit copyFromBuffer:bufA sourceOffset:0 toBuffer:mirror destinationOffset:0 size:16];
        [blit endEncoding];
        auto enc1 = [bad computeCommandEncoder];
        encodeRange(enc1, bufA, bufB, chunkSize, chunkSize);
        [enc1 endEncoding];
        auto encBad = [bad computeCommandEncoder];
        [encBad setComputePipelineState:pipeline];
        [encBad setBuffer:bufA offset:0 atIndex:0];
        [encBad setBuffer:bufB offset:0 atIndex:1];
        [encBad dispatchThreadgroups:MTLSizeMake(UINT32_MAX, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [encBad endEncoding];
        require(!bad.error, "invalid grid on chunk 3 must reach submit validation");
        [bad commit];
        [bad waitUntilCompleted];
        require(bad.status == MTLCommandBufferStatusError, "chunk-3 validation failure did not fail CB");
    }
    setCompletion(nullptr);
    const auto ev3a = readFenceEvents();
    checkChainOutput(bufA, seed3, 2 * chunkSize, "accepted prefix before chunk-3 failure lost work");
    uint32_t badSnap[2]{};
    std::memcpy(badSnap, mirror.contents, sizeof(badSnap));
    require(badSnap[0] == expectedChainAcc(seed3, chunkSize) && badSnap[1] == chunkSize,
            "inline blit before chunk-3 failure mismatch");
    if (depth2) {
        // IB1 submit, IB2 submit, prefix wait(f1), then chunk-3 throw drains f2.
        require(ev3a.size() == 4 && !ev3a[0].isWait && !ev3a[1].isWait &&
                ev3a[2].isWait && ev3a[2].fence == ev3a[0].fence && ev3a[2].tailFence == ev3a[1].fence &&
                ev3a[2].inFlightAfter == 1 &&
                ev3a[3].isWait && ev3a[3].fence == ev3a[1].fence && ev3a[3].tailFence == ev3a[1].fence &&
                ev3a[3].inFlightAfter == 0,
                "depth-2 chunk-3 validation throw did not prefix-retire then drain tail");
    } else {
        require(ev3a.size() == 4 && ev3a[1].isWait && ev3a[1].inFlightAfter == 0 &&
                ev3a[3].isWait && ev3a[3].inFlightAfter == 0, "depth-1 chunk-3 drains mismatch");
    }

    constexpr uint32_t seed4 = 0x77119933u;
    constexpr unsigned steps4 = 3 * chunkSize;
    initPair(bufA, bufB, seed4);
    installChain(steps4, true);
    recordStream(true);
    {
        auto good = [queue commandBuffer];
        auto enc = [good computeCommandEncoder];
        encodeRange(enc, bufA, bufB, 0, steps4);
        [enc endEncoding];
        finish(good);
    }
    setCompletion(nullptr);
    const auto ev3b = readFenceEvents();
    checkChainOutput(bufA, seed4, steps4, "recovery 3-IB chain after chunk-3 rejection mismatch");
    if (depth2) {
        require(ev3b.size() == 5 && ev3b[2].isWait && ev3b[2].fence == ev3b[0].fence &&
                ev3b[2].tailFence == ev3b[1].fence && ev3b[2].inFlightAfter == 1 &&
                ev3b[4].isWait && ev3b[4].fence == ev3b[3].fence && ev3b[4].inFlightAfter == 0,
                "depth-2 recovery 3-IB chain did not prefix-retire and drain");
    } else {
        require(ev3b.size() == 6, "depth-1 recovery 3-IB chain expected 3 submits and 3 drains");
    }
    uint32_t res4[2]{};
    std::memcpy(res4, bufA.contents, sizeof(res4));

    // Part 4: Queued single-IB followers with a rejected middle CB execute valid neighbors once in FIFO order.
    constexpr uint32_t seed5 = 0xdeadbeefu;
    initPair(bufA, bufB, seed5);
    installChain(2, false);
    recordStream(false);
    __block unsigned cbOrder = 0;
    auto cbFirst = [queue commandBuffer];
    auto cbBad = [queue commandBuffer];
    auto cbLast = [queue commandBuffer];
    {
        auto enc = [cbFirst computeCommandEncoder];
        encodeRange(enc, bufA, bufB, 0, 1);
        [enc endEncoding];
    }
    {
        auto enc = [cbBad computeCommandEncoder];
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:bufA offset:0 atIndex:0];
        [enc setBuffer:bufB offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(UINT32_MAX, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        require(!cbBad.error, "invalid follower grid must reach submit validation");
    }
    {
        auto enc = [cbLast computeCommandEncoder];
        encodeRange(enc, bufA, bufB, 1, 1);
        [enc endEncoding];
    }
    [cbFirst addCompletedHandler:^(id<MTLCommandBuffer>) { cbOrder = cbOrder * 10 + 1; }];
    [cbBad addCompletedHandler:^(id<MTLCommandBuffer>) { cbOrder = cbOrder * 10 + 2; }];
    [cbLast addCompletedHandler:^(id<MTLCommandBuffer>) { cbOrder = cbOrder * 10 + 3; }];
    [cbFirst enqueue];
    [cbBad enqueue];
    [cbLast commit];
    [cbBad commit];
    [cbFirst commit];
    [cbLast waitUntilCompleted];
    [cbBad waitUntilCompleted];
    [cbFirst waitUntilCompleted];
    setCompletion(nullptr);
    require(cbFirst.status == MTLCommandBufferStatusCompleted && cbBad.status == MTLCommandBufferStatusError &&
            cbLast.status == MTLCommandBufferStatusCompleted && cbOrder == 123,
            "queued follower validation rejection broke FIFO order or neighbor status");
    checkChainOutput(bufA, seed5, 2, "valid neighbors around rejected follower did not execute once");
    uint32_t res5[2]{};
    std::memcpy(res5, bufA.contents, sizeof(res5));

    const auto stats = readStats();
    require(stats.compute == 16 && stats.retired == 16 && stats.dispatches == 898 &&
            stats.inlineBlits == 4 && stats.busy == 0 &&
            stats.peakInFlight == (depth2 ? 2u : 1u) && stats.waits == (depth2 ? 13u : 16u),
            "depth prefix/drain aggregate host stats mismatch");
    printf("depth-chain-result p1=%08x:%u p2=%08x:%u snaps=%08x,%08x,%08x p3=%08x:%u p4=%08x:%u\n",
           res1[0], res1[1], res2[0], res2[1], snaps[0], snaps[2], snaps[4],
           res4[0], res4[1], res5[0], res5[1]);
}

void fencesNoWaitCase(id<MTLDevice> device, id<MTLLibrary> shaders, bool updateFence)
{
    auto queue = [device newCommandQueue];
    auto pipeline = [device newComputePipelineStateWithFunction:[shaders newFunctionWithName:@"gb_fluid"] error:nil];
    require(pipeline != nil, "create gb_fluid pipeline for fence no-wait test");
    auto recordStream = symbol<decltype(&piano_phase3_host_record_stream)>("piano_phase3_host_record_stream");
    auto setCompletion = symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion");
    auto readStream = symbol<decltype(&piano_phase3_host_command_stream)>("piano_phase3_host_command_stream");

    constexpr unsigned chunkSize = 64;
    constexpr unsigned steps = 4 * chunkSize;
    constexpr uint32_t seed = 0x31415926u;
    auto bufA = [device newBufferWithLength:512 options:shared];
    auto bufB = [device newBufferWithLength:512 options:shared];
    require(bufA && bufB, "allocate fence no-wait buffers");
    id<MTLFence> fence = updateFence ? [device newFence] : nil;
    if (updateFence)
        require(fence != nil && std::string_view(object_getClassName(fence)) == "NAMDirectFence",
                "newFence did not return NAMDirectFence in no-wait control");

    std::memset(bufA.contents, 0, bufA.length);
    std::memset(bufB.contents, 0, bufB.length);
    static_cast<uint32_t*>(bufA.contents)[0] = seed;
    static_cast<uint32_t*>(bufA.contents)[1] = 0;

    static std::vector<unsigned> gNoWaitExec;
    gNoWaitExec.assign(steps, 0);
    setCompletion(+[](const detail::MockDispatch& dispatch) {
        require(dispatch.groups[0] >= 1, "missing fence no-wait step id");
        const uint32_t step = dispatch.groups[0] - 1;
        require(step < gNoWaitExec.size() && gNoWaitExec[step] == 0, "fence no-wait step ran out of range or twice");
        ++gNoWaitExec[step];
        uint32_t inWords[2]{};
        std::memcpy(inWords, dispatch.arguments[0].bytes.data(), sizeof(inWords));
        require(inWords[1] == step, "fence no-wait step ran out of FIFO order");
        uint32_t outWords[2]{
            inWords[0] * 1664525u + (step ^ 0x9e3779b9u) + 1013904223u,
            step + 1,
        };
        std::memcpy(dispatch.arguments[1].bytes.data(), outWords, sizeof(outWords));
    });

    auto encodeRange = [&](id<MTLComputeCommandEncoder> enc, unsigned firstStep, unsigned count) {
        [enc setComputePipelineState:pipeline];
        for (unsigned i = 0; i < count; ++i) {
            const unsigned step = firstStep + i;
            id<MTLBuffer> src = (step % 2 == 0) ? bufA : bufB;
            id<MTLBuffer> dst = (step % 2 == 0) ? bufB : bufA;
            [enc setBuffer:src offset:0 atIndex:0];
            [enc setBuffer:dst offset:0 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(step + 1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    };

    recordStream(true);
    auto cb = [queue commandBuffer];
    auto encA = [cb computeCommandEncoder];
    encodeRange(encA, 0, 2 * chunkSize);
    if (fence)
        [encA updateFence:fence];
    [encA endEncoding];
    auto encB = [cb computeCommandEncoder];
    encodeRange(encB, 2 * chunkSize, 2 * chunkSize);
    [encB endEncoding];
    finish(cb);
    setCompletion(nullptr);

    for (unsigned i = 0; i < steps; ++i)
        require(gNoWaitExec[i] == 1, "fence no-wait step did not run once");
    uint32_t words[2]{};
    std::memcpy(words, bufA.contents, sizeof(words));
    require(words[0] == expectedChainAcc(seed, steps) && words[1] == steps,
            "fence no-wait chain output mismatch");

    const auto ev = readFenceEvents();
    require(ev.size() == 5, "fence no-wait at depth 4 expected 4 submits and 1 tail wait");
    for (unsigned i = 0; i < 4; ++i)
        require(!ev[i].isWait && ev[i].inFlightBefore == i && ev[i].inFlightAfter == i + 1 && ev[i].ibBytes > 0,
                "fence no-wait lost depth-4 overlap across encoders");
    require(ev[4].isWait && ev[4].fence == ev[3].fence && ev[4].tailFence == ev[3].fence &&
            ev[4].inFlightBefore == 4 && ev[4].retired == 4 && ev[4].inFlightAfter == 0,
            "fence no-wait did not retire all 4 IBs in one tail wait");

    const size_t streamLen = readStream(nullptr, 0);
    require(streamLen > 0, "fence no-wait captured empty command stream");
    std::vector<uint8_t> stream(streamLen);
    readStream(stream.data(), streamLen);
    recordStream(false);
    if (const char* outPath = std::getenv("PIANO_PHASE3_HOST_STREAM_OUT"); outPath && *outPath) {
        FILE* f = std::fopen(outPath, "wb");
        require(f != nullptr, "open PIANO_PHASE3_HOST_STREAM_OUT");
        const size_t written = std::fwrite(stream.data(), 1, stream.size(), f);
        std::fclose(f);
        require(written == stream.size(), "write PIANO_PHASE3_HOST_STREAM_OUT");
    }
    const auto stats = readStats();
    require(stats.compute == 4 && stats.retired == 4 && stats.waits == 1 && stats.peakInFlight == 4,
            "fence no-wait aggregate stats mismatch");
    printf("fences-nowait mode=%s bytes=%zu fnv1a=%016llx submits=%u waits=%u peak_in_flight=%u\n",
           updateFence ? "update" : "plain", stream.size(),
           (unsigned long long)fnv1aHost(stream.data(), stream.size()),
           stats.compute, stats.waits, stats.peakInFlight);
}

void fencesCase(id<MTLDevice> device, id<MTLLibrary> renderShaders, id<MTLLibrary> computeShaders,
                id<MTLTexture> privateTarget = nil)
{
    auto queue = [device newCommandQueue];
    auto pipeline = [device newComputePipelineStateWithFunction:[computeShaders newFunctionWithName:@"gb_fluid"] error:nil];
    require(pipeline != nil, "create gb_fluid pipeline for fence tests");
    auto recordStream = symbol<decltype(&piano_phase3_host_record_stream)>("piano_phase3_host_record_stream");
    auto setCompletion = symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion");

    // (1) newFence returns a Direct object, device matches, label round-trips as a copy.
    id<MTLFence> fence = [device newFence];
    require(fence != nil, "newFence returned nil");
    require(std::string_view(object_getClassName(fence)) == "NAMDirectFence",
            "newFence did not return a NAMDirectFence Direct object");
    require([fence conformsToProtocol:@protocol(MTLFence)], "NAMDirectFence does not conform to MTLFence");
    require(fence.device == device, "Direct fence device mismatch");
    require(fence.label == nil, "new Direct fence label must start nil");
    NSMutableString* mutableLabel = [NSMutableString stringWithString:@"direct-fence-alpha"];
    fence.label = mutableLabel;
    [mutableLabel appendString:@"-mutated"];
    require([fence.label isEqualToString:@"direct-fence-alpha"], "Direct fence label did not round-trip as a copy");
    fence.label = @"direct-fence-beta";
    require([fence.label isEqualToString:@"direct-fence-beta"], "Direct fence label update mismatch");
    fence.label = nil;
    require(fence.label == nil, "Direct fence label did not clear to nil");
    id<MTLFence> fence2 = [device newFence];
    require(fence2 != nil && fence2 != fence &&
            [(id)fence2 globalTraceObjectID] != [(id)fence globalTraceObjectID],
            "distinct Direct fences must have distinct trace identities");

    // Reject a nil/foreign fence cleanly without leaving the queue unusable.
    {
        auto bad = [queue commandBuffer];
        auto enc = [bad computeCommandEncoder];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnonnull"
        [enc updateFence:nil];
#pragma clang diagnostic pop
        [enc endEncoding];
        [bad commit];
        [bad waitUntilCompleted];
        require(bad.status == MTLCommandBufferStatusError, "nil fence update must fail command buffer");
    }
    {
        auto bad = [queue commandBuffer];
        auto enc = [bad computeCommandEncoder];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnonnull"
        [enc waitForFence:nil];
#pragma clang diagnostic pop
        [enc endEncoding];
        [bad commit];
        [bad waitUntilCompleted];
        require(bad.status == MTLCommandBufferStatusError, "nil fence wait must fail command buffer");
    }

    static std::vector<unsigned> gFenceExec;
    auto installChain = [&](unsigned steps) {
        gFenceExec.assign(steps, 0);
        setCompletion(+[](const detail::MockDispatch& dispatch) {
            require(dispatch.groups[0] >= 1, "missing fence chain step id");
            const uint32_t step = dispatch.groups[0] - 1;
            require(step < gFenceExec.size() && gFenceExec[step] == 0, "fence chain step out of range or duplicated");
            ++gFenceExec[step];
            uint32_t inWords[2]{};
            std::memcpy(inWords, dispatch.arguments[0].bytes.data(), sizeof(inWords));
            require(inWords[1] == step, "fence chain dispatch ran out of FIFO order");
            uint32_t outWords[2]{
                inWords[0] * 1664525u + (step ^ 0x9e3779b9u) + 1013904223u,
                step + 1,
            };
            std::memcpy(dispatch.arguments[1].bytes.data(), outWords, sizeof(outWords));
        });
    };

    auto bufA = [device newBufferWithLength:512 options:shared];
    auto bufB = [device newBufferWithLength:512 options:shared];
    auto mirror = [device newBufferWithLength:512 options:shared];
    require(bufA && bufB && mirror, "allocate fence test buffers");

    auto initPair = [&](uint32_t seed) {
        std::memset(bufA.contents, 0, bufA.length);
        std::memset(bufB.contents, 0, bufB.length);
        static_cast<uint32_t*>(bufA.contents)[0] = seed;
        static_cast<uint32_t*>(bufA.contents)[1] = 0;
    };

    auto encodeRange = [&](id<MTLComputeCommandEncoder> enc, unsigned firstStep, unsigned count) {
        [enc setComputePipelineState:pipeline];
        for (unsigned i = 0; i < count; ++i) {
            const unsigned step = firstStep + i;
            id<MTLBuffer> src = (step % 2 == 0) ? bufA : bufB;
            id<MTLBuffer> dst = (step % 2 == 0) ? bufB : bufA;
            [enc setBuffer:src offset:0 atIndex:0];
            [enc setBuffer:dst offset:0 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(step + 1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    };

    auto checkChain = [&](id<MTLBuffer> finalBuf, uint32_t seed, unsigned steps, const char* msg) {
        for (unsigned i = 0; i < steps; ++i)
            require(gFenceExec[i] == 1, "fence chain step did not run exactly once");
        uint32_t words[2]{};
        std::memcpy(words, finalBuf.contents, sizeof(words));
        require(words[0] == expectedChainAcc(seed, steps) && words[1] == steps, msg);
    };

    // (2) In-buffer: compute encoder A updates F, compute encoder B waits F at depth 4.
    // B's first IB must be submitted only after A's last IB retired.
    constexpr unsigned chunkSize = 64;
    {
        constexpr uint32_t seed = 0x11223344u;
        constexpr unsigned steps = 4 * chunkSize;
        initPair(seed);
        installChain(steps);
        recordStream(true);
        auto cb = [queue commandBuffer];
        auto encA = [cb computeCommandEncoder];
        encodeRange(encA, 0, 2 * chunkSize);
        [encA updateFence:fence];
        [encA endEncoding];
        auto encB = [cb computeCommandEncoder];
        [encB waitForFence:fence];
        encodeRange(encB, 2 * chunkSize, 2 * chunkSize);
        [encB endEncoding];
        finish(cb);
        setCompletion(nullptr);
        const auto ev = readFenceEvents();
        recordStream(false);
        checkChain(bufA, seed, steps, "in-buffer depth-4 fence chain output mismatch");
        // Expected order log: S(A1), S(A2), W(A2, retired=2, inFlightAfter=0), S(B1, inFlightBefore=0), S(B2), W(B2).
        require(ev.size() == 6, "in-buffer depth-4 fence wait expected 4 submits and 2 drains");
        require(!ev[0].isWait && ev[0].inFlightBefore == 0 && ev[0].inFlightAfter == 1, "A IB1 submit mismatch");
        require(!ev[1].isWait && ev[1].inFlightBefore == 1 && ev[1].inFlightAfter == 2, "A IB2 submit mismatch");
        require(ev[2].isWait && ev[2].fence == ev[1].fence && ev[2].tailFence == ev[1].fence &&
                ev[2].inFlightBefore == 2 && ev[2].retired == 2 && ev[2].inFlightAfter == 0,
                "A's last IB did not retire before B's first IB");
        require(!ev[3].isWait && ev[3].inFlightBefore == 0 && ev[3].inFlightAfter == 1,
                "B's first IB was submitted while A still had in-flight work");
        require(!ev[4].isWait && ev[4].inFlightBefore == 1 && ev[4].inFlightAfter == 2, "B IB2 submit mismatch");
        require(ev[5].isWait && ev[5].fence == ev[4].fence && ev[5].tailFence == ev[4].fence &&
                ev[5].inFlightBefore == 2 && ev[5].retired == 2 && ev[5].inFlightAfter == 0,
                "B final drain mismatch");
    }

    // In-buffer single-dispatch compute A -> compute B fence split (must not merge into one IB).
    {
        constexpr uint32_t seed = 0x55667788u;
        initPair(seed);
        installChain(2);
        recordStream(true);
        auto cb = [queue commandBuffer];
        auto encA = [cb computeCommandEncoder];
        encodeRange(encA, 0, 1);
        [encA updateFence:fence];
        [encA endEncoding];
        auto encB = [cb computeCommandEncoder];
        [encB waitForFence:fence];
        encodeRange(encB, 1, 1);
        [encB endEncoding];
        finish(cb);
        setCompletion(nullptr);
        const auto ev = readFenceEvents();
        recordStream(false);
        checkChain(bufA, seed, 2, "in-buffer single-dispatch fence chain mismatch");
        require(ev.size() == 4 && !ev[0].isWait &&
                ev[1].isWait && ev[1].fence == ev[0].fence && ev[1].retired == 1 && ev[1].inFlightAfter == 0 &&
                !ev[2].isWait && ev[2].inFlightBefore == 0 &&
                ev[3].isWait && ev[3].fence == ev[2].fence && ev[3].retired == 1 && ev[3].inFlightAfter == 0,
                "single-dispatch in-buffer fence did not drain A before B");
    }

    // In-buffer fence reuse across three encoders (A updates F -> B waits & updates F -> C waits F)
    // and unmatched wait (waiting an unrelated fence does not drain an earlier encoder).
    {
        constexpr uint32_t seed = 0x6789abcd;
        initPair(seed);
        installChain(3);
        recordStream(true);
        auto cb = [queue commandBuffer];
        auto encA = [cb computeCommandEncoder];
        encodeRange(encA, 0, 1);
        [encA updateFence:fence];
        [encA endEncoding];
        auto encB = [cb computeCommandEncoder];
        [encB waitForFence:fence];
        encodeRange(encB, 1, 1);
        [encB updateFence:fence];
        [encB endEncoding];
        auto encC = [cb computeCommandEncoder];
        [encC waitForFence:fence];
        encodeRange(encC, 2, 1);
        [encC endEncoding];
        finish(cb);
        setCompletion(nullptr);
        const auto ev = readFenceEvents();
        recordStream(false);
        checkChain(bufB, seed, 3, "in-buffer fence reuse chain mismatch");
        require(ev.size() == 6 &&
                !ev[0].isWait && ev[1].isWait && ev[1].fence == ev[0].fence && ev[1].inFlightAfter == 0 &&
                !ev[2].isWait && ev[2].inFlightBefore == 0 &&
                ev[3].isWait && ev[3].fence == ev[2].fence && ev[3].inFlightAfter == 0 &&
                !ev[4].isWait && ev[4].inFlightBefore == 0 &&
                ev[5].isWait && ev[5].fence == ev[4].fence && ev[5].inFlightAfter == 0,
                "in-buffer fence reuse did not drain between A->B and B->C");
    }
    {
        auto unrelated = [device newFence];
        constexpr uint32_t seed = 0x10203040u;
        constexpr unsigned steps = 4 * chunkSize;
        initPair(seed);
        installChain(steps);
        recordStream(true);
        auto cb = [queue commandBuffer];
        auto encA = [cb computeCommandEncoder];
        encodeRange(encA, 0, 2 * chunkSize);
        [encA updateFence:fence];
        [encA endEncoding];
        auto encB = [cb computeCommandEncoder];
        [encB waitForFence:unrelated];
        encodeRange(encB, 2 * chunkSize, 2 * chunkSize);
        [encB endEncoding];
        finish(cb);
        setCompletion(nullptr);
        const auto ev = readFenceEvents();
        recordStream(false);
        checkChain(bufA, seed, steps, "unmatched fence wait chain output mismatch");
        require(ev.size() == 5 &&
                !ev[0].isWait && !ev[1].isWait && !ev[2].isWait && !ev[3].isWait && ev[3].inFlightAfter == 4 &&
                ev[4].isWait && ev[4].fence == ev[3].fence && ev[4].retired == 4 && ev[4].inFlightAfter == 0,
                "waiting an unrelated fence spuriously drained compute overlap");
    }

    // In-buffer compute -> blit -> compute fence boundaries (blit must not inline across fence waits).
    {
        constexpr uint32_t seed = 0x42424242u;
        initPair(seed);
        std::memset(mirror.contents, 0, mirror.length);
        installChain(2);
        const auto before = readStats();
        recordStream(true);
        auto cb = [queue commandBuffer];
        auto encA = [cb computeCommandEncoder];
        encodeRange(encA, 0, 1);
        [encA updateFence:fence];
        [encA endEncoding];
        auto blit = [cb blitCommandEncoder];
        [blit waitForFence:fence];
        [blit copyFromBuffer:bufB sourceOffset:0 toBuffer:mirror destinationOffset:0 size:16];
        [blit updateFence:fence2];
        [blit endEncoding];
        auto encC = [cb computeCommandEncoder];
        [encC waitForFence:fence2];
        encodeRange(encC, 1, 1);
        [encC endEncoding];
        finish(cb);
        setCompletion(nullptr);
        const auto ev = readFenceEvents();
        recordStream(false);
        const auto after = readStats();
        checkChain(bufA, seed, 2, "compute-blit-compute fence chain output mismatch");
        uint32_t snap[2]{};
        std::memcpy(snap, mirror.contents, sizeof(snap));
        require(snap[0] == expectedChainAcc(seed, 1) && snap[1] == 1, "blit fence snapshot mismatch");
        require(after.inlineBlits == before.inlineBlits && after.blits == before.blits + 1 &&
                (after.order & 0xfffu) == 0x121u,
                "compute-blit-compute fence order did not keep standalone compute -> blit -> compute");
        // Three IBs of one job, each with its own cache packets: the fences ask for no submission of their own.
        require(after.compute == before.compute && after.joinedComputes == before.joinedComputes + 2 && ev.size() == 1 &&
                ev[0].isWait && ev[0].inFlightBefore == 1 && ev[0].retired == 1 && ev[0].inFlightAfter == 0,
                "compute-blit-compute fence order log mismatch");
    }

    // (4a) Cross-buffer on different queues: buffer 1 updates, buffer 2 (other queue, committed later) waits.
    auto queue1 = [device newCommandQueue];
    auto queue2 = [device newCommandQueue];
    auto xFence = [device newFence];
    {
        constexpr uint32_t seed = 0x2468ace0u;
        constexpr unsigned steps = 4 * chunkSize;
        initPair(seed);
        installChain(steps);
        recordStream(true);
        auto cb1 = [queue1 commandBuffer];
        auto enc1 = [cb1 computeCommandEncoder];
        encodeRange(enc1, 0, 2 * chunkSize);
        [enc1 updateFence:xFence];
        [enc1 endEncoding];
        auto cb2 = [queue2 commandBuffer];
        auto enc2 = [cb2 computeCommandEncoder];
        [enc2 waitForFence:xFence];
        encodeRange(enc2, 2 * chunkSize, 2 * chunkSize);
        [enc2 endEncoding];
        [cb1 commit];
        [cb2 commit];
        [cb1 waitUntilCompleted];
        [cb2 waitUntilCompleted];
        setCompletion(nullptr);
        const auto ev = readFenceEvents();
        recordStream(false);
        require(cb1.status == MTLCommandBufferStatusCompleted && cb2.status == MTLCommandBufferStatusCompleted,
                "cross-buffer different-queue fence command buffers did not complete");
        checkChain(bufA, seed, steps, "cross-buffer different-queue fence output mismatch");
        require(ev.size() == 6 &&
                !ev[0].isWait && !ev[1].isWait &&
                ev[2].isWait && ev[2].fence == ev[1].fence && ev[2].retired == 2 && ev[2].inFlightAfter == 0 &&
                !ev[3].isWait && ev[3].inFlightBefore == 0 &&
                !ev[4].isWait &&
                ev[5].isWait && ev[5].fence == ev[4].fence && ev[5].retired == 2 && ev[5].inFlightAfter == 0,
                "cross-buffer different-queue order log did not complete buffer 1 before buffer 2");
    }

    // (4b) Cross-buffer on the same queue at depth 4: follower waiting on a fence must not overlap leader.
    {
        constexpr uint32_t seed = 0x99aabbccu;
        initPair(seed);
        installChain(2);
        recordStream(true);
        auto cb1 = [queue1 commandBuffer];
        auto enc1 = [cb1 computeCommandEncoder];
        encodeRange(enc1, 0, 1);
        [enc1 updateFence:xFence];
        [enc1 endEncoding];
        auto cb2 = [queue1 commandBuffer];
        auto enc2 = [cb2 computeCommandEncoder];
        [enc2 waitForFence:xFence];
        encodeRange(enc2, 1, 1);
        [enc2 endEncoding];
        [cb1 enqueue];
        [cb2 commit];
        [cb1 commit];
        [cb1 waitUntilCompleted];
        [cb2 waitUntilCompleted];
        setCompletion(nullptr);
        const auto ev = readFenceEvents();
        recordStream(false);
        require(cb1.status == MTLCommandBufferStatusCompleted && cb2.status == MTLCommandBufferStatusCompleted,
                "same-queue cross-buffer fence command buffers did not complete");
        checkChain(bufA, seed, 2, "same-queue cross-buffer fence output mismatch");
        require(ev.size() == 4 && !ev[0].isWait &&
                ev[1].isWait && ev[1].fence == ev[0].fence && ev[1].retired == 1 && ev[1].inFlightAfter == 0 &&
                !ev[2].isWait && ev[2].inFlightBefore == 0 &&
                ev[3].isWait && ev[3].fence == ev[2].fence && ev[3].retired == 1 && ev[3].inFlightAfter == 0,
                "same-queue cross-buffer fence follower overlapped leader");
    }

    // (4c-i) Cross-buffer on different queues with buffer 2 committed later and deferred by encodeWaitForEvent.
    {
        constexpr uint32_t seed = 0x13579bdfu;
        constexpr unsigned steps = 2 * chunkSize;
        initPair(seed);
        installChain(steps);
        auto event = [device newSharedEvent];
        recordStream(true);
        auto cb1 = [queue1 commandBuffer];
        auto enc1 = [cb1 computeCommandEncoder];
        encodeRange(enc1, 0, chunkSize);
        [enc1 updateFence:xFence];
        [enc1 endEncoding];
        auto cb2 = [queue2 commandBuffer];
        [cb2 encodeWaitForEvent:event value:1];
        auto enc2 = [cb2 computeCommandEncoder];
        [enc2 waitForFence:xFence];
        encodeRange(enc2, chunkSize, chunkSize);
        [enc2 endEncoding];
        [cb1 commit];
        [cb2 commit];
        [cb1 waitUntilCompleted];
        [cb2 waitUntilScheduled];
        // Scheduling precedes the event check. Let the serial worker run
        // another queue to prove that the consumer really yielded.
        finish([[device newCommandQueue] commandBuffer]);
        const auto midEvents = readFenceEvents();
        require(cb1.status == MTLCommandBufferStatusCompleted && cb2.status == MTLCommandBufferStatusScheduled &&
                midEvents.size() == 2 && !midEvents[0].isWait &&
                midEvents[1].isWait && midEvents[1].fence == midEvents[0].fence && midEvents[1].inFlightAfter == 0,
                "deferred buffer 2 started before encodeWaitForEvent was signaled");
        event.signaledValue = 1;
        [cb2 waitUntilCompleted];
        setCompletion(nullptr);
        const auto ev = readFenceEvents();
        recordStream(false);
        require(cb2.status == MTLCommandBufferStatusCompleted, "deferred buffer 2 did not complete");
        checkChain(bufA, seed, steps, "deferred cross-buffer (later commit) output mismatch");
        require(ev.size() == 4 && !ev[0].isWait &&
                ev[1].isWait && ev[1].fence == ev[0].fence && ev[1].retired == 1 && ev[1].inFlightAfter == 0 &&
                !ev[2].isWait && ev[2].inFlightBefore == 0 &&
                ev[3].isWait && ev[3].fence == ev[2].fence && ev[3].retired == 1 && ev[3].inFlightAfter == 0,
                "deferred cross-buffer (later commit) order log mismatch");
    }

    // (4c-ii) Cross-buffer on different queues with buffer 2 deferred by encodeWaitForEvent until buffer 1 signals it.
    {
        constexpr uint32_t seed = 0x24681359u;
        constexpr unsigned steps = 2 * chunkSize;
        initPair(seed);
        installChain(steps);
        auto event = [device newSharedEvent];
        recordStream(true);
        auto cb2 = [queue2 commandBuffer];
        [cb2 encodeWaitForEvent:event value:1];
        auto enc2 = [cb2 computeCommandEncoder];
        [enc2 waitForFence:xFence];
        encodeRange(enc2, chunkSize, chunkSize);
        [enc2 endEncoding];
        [cb2 commit];
        [cb2 waitUntilScheduled];
        finish([[device newCommandQueue] commandBuffer]);
        require(cb2.status == MTLCommandBufferStatusScheduled && readFenceEvents().empty(),
                "event-deferred buffer 2 ran before buffer 1 signaled its event");
        auto cb1 = [queue1 commandBuffer];
        auto enc1 = [cb1 computeCommandEncoder];
        encodeRange(enc1, 0, chunkSize);
        [enc1 updateFence:xFence];
        [enc1 endEncoding];
        [cb1 encodeSignalEvent:event value:1];
        [cb1 commit];
        [cb1 waitUntilCompleted];
        [cb2 waitUntilCompleted];
        setCompletion(nullptr);
        const auto ev = readFenceEvents();
        recordStream(false);
        require(cb1.status == MTLCommandBufferStatusCompleted && cb2.status == MTLCommandBufferStatusCompleted,
                "event-deferred cross-buffer pair did not complete");
        checkChain(bufA, seed, steps, "event-deferred cross-buffer output mismatch");
        require(ev.size() == 4 && !ev[0].isWait &&
                ev[1].isWait && ev[1].fence == ev[0].fence && ev[1].retired == 1 && ev[1].inFlightAfter == 0 &&
                !ev[2].isWait && ev[2].inFlightBefore == 0 &&
                ev[3].isWait && ev[3].fence == ev[2].fence && ev[3].retired == 1 && ev[3].inFlightAfter == 0,
                "event-deferred cross-buffer order log did not complete buffer 1 before buffer 2");
    }

    // A producer can yield on its own event or still be behind a busy queue
    // head. Neither lets an already committed update be overtaken. A second
    // event after that update must not hold the consumer until buffer end.
    for (bool queued : {false, true}) {
        constexpr uint32_t seed = 0xa53cc387u;
        initPair(seed);
        auto start = [device newSharedEvent];
        auto done = [device newSharedEvent];
        auto producer = [queue1 commandBuffer];
        auto consumer = [queue2 commandBuffer];
        auto head = queued ? [queue1 commandBuffer] : nil;
        if (head) {
            [head encodeWaitForEvent:start value:1];
            [head commit];
        } else {
            [producer encodeWaitForEvent:start value:1];
        }
        __weak id<MTLFence> held;
        @autoreleasepool {
            auto f = [device newFence];
            held = f;
            // Encode the consumer first. Commit order determines which
            // producer it must observe, even after the app drops the fence.
            auto b = [consumer computeCommandEncoder];
            [b waitForFence:f];
            encodeRange(b, 1, 1);
            [b endEncoding];
            [consumer encodeSignalEvent:done value:1];
            auto a = [producer computeCommandEncoder];
            encodeRange(a, 0, 1);
            [a updateFence:f];
            [a endEncoding];
            [producer encodeWaitForEvent:done value:1];
        }
        recordStream(true);
        [producer commit];
        [consumer commit];
        finish([[device newCommandQueue] commandBuffer]);
        require(readFenceEvents().empty() && !done.signaledValue,
                "consumer overtook an earlier committed, deferred fence update");
        require(held != nil, "command buffers did not retain their fence");
        installChain(2);
        start.signaledValue = 1;
        require([done waitUntilSignaledValue:1 timeoutMS:5000],
                "retired fence update was held behind a later event wait");
        [head waitUntilCompleted];
        [producer waitUntilCompleted];
        [consumer waitUntilCompleted];
        setCompletion(nullptr);
        const auto ev = readFenceEvents();
        recordStream(false);
        require((!head || head.status == MTLCommandBufferStatusCompleted) &&
                producer.status == MTLCommandBufferStatusCompleted && consumer.status == MTLCommandBufferStatusCompleted,
                "deferred producer and consumer did not complete");
        checkChain(bufA, seed, 2, "deferred producer fence chain output mismatch");
        require(ev.size() == 4 && !ev[0].isWait && ev[1].isWait && ev[1].fence == ev[0].fence &&
                ev[1].retired == 1 && ev[1].inFlightAfter == 0 && !ev[2].isWait && !ev[2].inFlightBefore &&
                ev[3].isWait && ev[3].fence == ev[2].fence && ev[3].retired == 1,
                "deferred producer did not retire before its consumer submitted");
        require(held == nil, "completed command buffers leaked their fence");
    }

    // The same rule applies if a later fence yields the producer. The
    // consumer releases the event needed by that later fence's producer.
    {
        auto start = [device newSharedEvent];
        auto progress = [device newSharedEvent];
        auto first = [device newFence];
        auto later = [device newFence];
        auto blocked = [queue commandBuffer];
        [blocked encodeWaitForEvent:start value:1];
        auto update = [blocked computeCommandEncoder];
        [update updateFence:later];
        [update endEncoding];
        [blocked commit];

        auto producer = [queue1 commandBuffer];
        auto a = [producer computeCommandEncoder];
        encodeRange(a, 0, 1);
        [a updateFence:first];
        [a endEncoding];
        [producer encodeSignalEvent:progress value:1];
        auto tail = [producer computeCommandEncoder];
        [tail waitForFence:later];
        [tail endEncoding];
        [producer commit];

        auto consumer = [queue2 commandBuffer];
        auto b = [consumer computeCommandEncoder];
        [b waitForFence:first];
        [b endEncoding];
        [consumer encodeSignalEvent:start value:1];
        [consumer commit];
        require([start waitUntilSignaledValue:1 timeoutMS:5000] && progress.signaledValue == 1,
                "a later fence wait held back an already retired fence update");
        [blocked waitUntilCompleted];
        [producer waitUntilCompleted];
        [consumer waitUntilCompleted];
        require(blocked.status == MTLCommandBufferStatusCompleted && producer.status == MTLCommandBufferStatusCompleted &&
                consumer.status == MTLCommandBufferStatusCompleted, "fence chain across three queues did not finish");
    }

    // (5) Exercise render (updateFence:afterStages:, waitForFence:beforeStages:) and
    // acceleration-structure (updateFence:, waitForFence:) fence selectors with zero unsupported stderr lines.
    auto checkRender = [&](id<MTLTexture> target) {
        auto gfxPipeline = renderPipeline(device, renderShaders, target.pixelFormat, false, false, false);
        auto vertexBuffer = [device newBufferWithBytes:vertices.data() length:sizeof(vertices) options:shared];
        auto fRenderIn = [device newFence];
        auto fRenderOut = [device newFence];
        auto cb = [queue commandBuffer];
        auto enc1 = [cb computeCommandEncoder];
        encodeRange(enc1, 0, 1);
        [enc1 updateFence:fRenderIn];
        [enc1 endEncoding];

        auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0.1, 0.2, 0.3, 1.0);
        auto renderEnc = [cb renderCommandEncoderWithDescriptor:pass];
        require(renderEnc != nil, "create render encoder for fence selector test");
        [renderEnc waitForFence:fRenderIn beforeStages:MTLRenderStageVertex];
        [renderEnc waitForFence:fRenderIn beforeStages:MTLRenderStageFragment];
        [renderEnc waitForFence:fRenderIn beforeStages:MTLRenderStageTile];
        [renderEnc setRenderPipelineState:gfxPipeline];
        [renderEnc setViewport:MTLViewport{0, 0, 64, 32, 0, 1}];
        [renderEnc setScissorRect:MTLScissorRect{0, 0, 64, 32}];
        [renderEnc setVertexBuffer:vertexBuffer offset:0 atIndex:0];
        [renderEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [renderEnc updateFence:fRenderOut afterStages:MTLRenderStageVertex | MTLRenderStageFragment];
        [renderEnc endEncoding];

        auto enc2 = [cb computeCommandEncoder];
        [enc2 waitForFence:fRenderOut];
        encodeRange(enc2, 0, 1);
        [enc2 endEncoding];

        finish(cb);
        require((readStats().order & 0xfffu) == 0x131u, "render fence order did not retire compute -> render -> compute");
    };
    if (privateTarget) {
        checkRender(privateTarget);
    } else {
        PixelSurface surface(64, 32, false);
        auto target = makeTarget(device, surface);
        checkRender(target);
    }

    {
        require(device.supportsRaytracing, "fences case expects RT enabled for acceleration-structure encoder selectors");
        auto fAsIn = [device newFence];
        auto fAsOut = [device newFence];
        auto cb = [queue commandBuffer];
        auto enc1 = [cb computeCommandEncoder];
        encodeRange(enc1, 0, 1);
        [enc1 updateFence:fAsIn];
        [enc1 endEncoding];
        auto asEnc = [cb accelerationStructureCommandEncoder];
        require(asEnc != nil, "create acceleration structure encoder for fence selector test");
        [asEnc waitForFence:fAsIn];
        [asEnc updateFence:fAsOut];
        [asEnc endEncoding];
        auto enc2 = [cb computeCommandEncoder];
        [enc2 waitForFence:fAsOut];
        encodeRange(enc2, 0, 1);
        [enc2 endEncoding];
        finish(cb);
    }

    puts("Direct MTLFence identity, in-buffer depth-4 drain, cross-buffer/event-deferred order, and all encoder selectors passed");
}

void heapOffsetCase(id<MTLDevice> device, id<MTLLibrary> shaders)
{
    auto desc = [MTLHeapDescriptor new];
    desc.storageMode = MTLStorageModeShared;
    desc.type = MTLHeapTypePlacement;
    desc.size = 8192;
    auto heap = [device newHeapWithDescriptor:desc];
    auto view = [&](NSUInteger offset, NSUInteger bytes) {
        return [heap newBufferWithLength:bytes options:shared offset:offset];
    };
    auto src = view(0, 640), dst = view(768, 512), overlay = view(768, 1024);
    auto queue = [device newCommandQueue];
    auto commands = [queue commandBuffer];
    auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:[device newComputePipelineStateWithFunction:
        [shaders newFunctionWithName:@"gb_fluid"] error:nil]];
    auto launch = [&](id<MTLBuffer> output) {
        [encoder setBuffer:output offset:0 atIndex:1];
        [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    };
    [encoder setBuffer:src offset:128 atIndex:0];
    launch(dst);
    [encoder setBuffer:overlay offset:512 atIndex:0];
    launch(view(2048, 512)); // exactly adjacent to the first write
    [encoder setBufferOffset:508 atIndex:0];
    launch(view(2560, 512)); // RAW on the last four bytes of that write
    [encoder setBuffer:view(3072, 640) offset:128 atIndex:0];
    launch(view(3584, 512)); // same-launch alias must disable ISAM
    [encoder endEncoding];

    static std::vector<std::array<uint64_t, 3>> decoded;
    decoded.clear();
    auto callback = symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion");
    callback(+[](const detail::MockDispatch& d) {
        decoded.push_back({d.ibos.empty() ? 0 : d.ibos.front()[0],
                           d.ibos.empty() ? 0 : d.ibos.front()[1],
                           d.dependency_barrier ? 2u : unsigned(d.pipelined)});
    });
    finish(commands);
    callback(nullptr);
    const decltype(decoded) expected{{src.gpuAddress + 128, 512, 0}, {overlay.gpuAddress + 512, 512, 1},
                                     {overlay.gpuAddress + 508, 516, 2}, {0, 0, 1}};
    require(decoded == expected, "heap offsets lost an exact ISAM range, fallback or dependency");
}

void hazardCase(id<MTLDevice> device, id<MTLLibrary> shaders, MTLDispatchType type)
{
    auto queue = [device newCommandQueue];
    auto commands = [queue commandBuffer];
    auto fluid = [device newComputePipelineStateWithFunction:[shaders newFunctionWithName:@"gb_fluid"] error:nil];
    auto image = [device newComputePipelineStateWithFunction:[shaders newFunctionWithName:@"gb_horizon_half"] error:nil];
    auto desc = [MTLHeapDescriptor new];
    desc.storageMode = MTLStorageModeShared;
    desc.type = MTLHeapTypePlacement;
    desc.size = 16384;
    auto heap = [device newHeapWithDescriptor:desc];
    auto view = [&](NSUInteger offset) { return [heap newBufferWithLength:512 options:shared offset:offset]; };
    auto a = view(0), b = view(512), c = view(1024), d = view(1536), e = view(2048);
    auto alias = view(768); // overlaps the last 256 B of b
    auto encoder = [commands computeCommandEncoderWithDispatchType:type];
    auto launch = [&](id<MTLBuffer> src, id<MTLBuffer> dst) {
        [encoder setComputePipelineState:fluid];
        [encoder setBuffer:src offset:0 atIndex:0];
        [encoder setBuffer:dst offset:0 atIndex:1];
        [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    };
    launch(a, b);
    launch(a, d);                 // shared reader, independent writes
    [encoder endEncoding];
    encoder = [commands computeCommandEncoderWithDispatchType:type];
    launch(a, e);                 // same proof across a pass
    launch(alias, view(2560));    // nonadjacent RAW against b alone
    launch(a, view(2560));        // WAW through a different object
    launch(c, a);                 // WAR
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    launch(d, b);                 // explicit, otherwise independent
    const id<MTLResource> resources[] = {d};
    [encoder memoryBarrierWithResources:resources count:1];
    launch(d, e);                 // explicit between two readers
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [encoder endEncoding];
    encoder = [commands computeCommandEncoderWithDispatchType:type];
    launch(c, a);                 // trailing barrier of the previous pass

    auto texture = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
        width:8 height:8 mipmapped:NO];
    texture.storageMode = MTLStorageModeShared;
    texture.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    auto source = [heap newTextureWithDescriptor:texture offset:4096];
    auto dest = [heap newTextureWithDescriptor:texture offset:8192];
    [encoder setComputePipelineState:image];
    [encoder setTexture:source atIndex:0];
    [encoder setTexture:dest atIndex:1];
    [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
    launch(view(8192), e);        // texture write -> buffer read through the heap
    launch(d, view(8192));        // WAR
    [encoder useHeap:heap];
    launch(a, c);                 // indirect resources are opaque
    [encoder endEncoding];

    // Distinct mappings can refer to overlapping host pages. The no-copy import cache (DirectNoCopyImports.inc) hands an
    // EXACT repeat (same address, same length) the same import, so two imports of identical extent would share one IOVA
    // and no longer exercise this path; a two-page import and a one-page import of its first page are distinct imports
    // over overlapping pages, which is the aliasing case the hazard tracker must catch.
    const size_t page = size_t(getpagesize());
    void* pages = mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    require(pages != MAP_FAILED, "hazard import allocation");
    auto owner = std::shared_ptr<void>(pages, [page](void* ptr) { munmap(ptr, 2 * page); });
    void (^release)(void*, NSUInteger) = ^(void*, NSUInteger) { (void)owner; };
    auto first = [device newBufferWithBytesNoCopy:pages length:2 * page options:shared deallocator:release];
    auto second = [device newBufferWithBytesNoCopy:pages length:page options:shared deallocator:release];
    require(first && second && first.gpuAddress != second.gpuAddress, "distinct IOVAs for overlapping pages");
    encoder = [commands computeCommandEncoderWithDispatchType:type];
    launch(a, first);
    launch(c, d);
    launch(second, e);            // nonadjacent RAW across two imports
    [encoder endEncoding];

    // Inspect the independently decoded PM4 in execution order.
    static std::string events;
    events.clear();
    auto callback = symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion");
    callback(+[](const detail::MockDispatch& dispatch) {
        events += dispatch.dependency_barrier ? 'D' : dispatch.pipelined ? 'P' : 'S';
    });
    finish(commands);
    callback(nullptr);
    // S starts an IB, P has no waits and D has the full dependency sequence.
    require(events == "SPP" "DDD" "DDD" "PDD" "D" "DPD", ("unexpected Direct hazard sequence: " + events).c_str());
}

void batchedCase(id<MTLDevice> device, id<MTLLibrary> shaders)
{
    require([device supportsFamily:MTLGPUFamilyApple6] && [device supportsFamily:MTLGPUFamilyApple7] &&
            [device supportsFamily:MTLGPUFamilyMetal3] && !device.supportsRaytracing &&
            device.hasUnifiedMemory && device.recommendedMaxWorkingSetSize, "Direct capability answers");
    auto queue = [device newCommandQueue];
    require([(id)queue setGPUPriority:4] && [(id)queue getGPUPriority] == 4, "Direct queue priority SPI");
    auto commands = [queue commandBuffer];
    const uint64_t trace = [(id)commands globalTraceObjectID];
    require(trace && trace == [(id)commands globalTraceObjectID], "Direct trace ID was not stable");
    auto buffer = [device newBufferWithLength:256 options:shared];
    require(![(id)buffer _aneIOSurface], "a normal buffer claimed an ANE surface");
    auto function = [shaders newFunctionWithName:@"generic_private"];
    auto pipeline = [device newComputePipelineStateWithFunction:function error:nil];
    auto* descriptor = [MTLComputePassDescriptor computePassDescriptor];
    descriptor.dispatchType = MTLDispatchTypeConcurrent;
    const auto before = readStats();
    constexpr unsigned passes = 64;
    for (unsigned i = 0; i < passes; ++i) {
        const auto type = i % 2 ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent;
        auto encoder = i == 0 ? [commands computeCommandEncoderWithDescriptor:descriptor] :
                                [commands computeCommandEncoderWithDispatchType:type];
        require(encoder && encoder.dispatchType == type && [(id)encoder globalTraceObjectID] != trace,
                "compute encoder did not preserve its dispatch type or trace identity");
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:buffer offset:0 atIndex:0];
        [encoder dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        if (i == 0) {
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [encoder dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
            const id<MTLResource> resources[] = {buffer};
            [encoder memoryBarrierWithResources:resources count:1];
            [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        }
        [encoder endEncoding];
    }
    const auto encoded = readStats();
    require(encoded.compute == before.compute && encoded.retired == before.retired,
            "encoding submitted or waited for GPU work");
    __block unsigned order = 0;
    [commands addScheduledHandler:^(id<MTLCommandBuffer>) { order = order * 10 + 1; }];
    [commands addScheduledHandler:^(id<MTLCommandBuffer>) { order = order * 10 + 2; }];
    [commands addCompletedHandler:^(id<MTLCommandBuffer>) { order = order * 10 + 3; }];
    [commands addCompletedHandler:^(id<MTLCommandBuffer>) { order = order * 10 + 4; }];
    auto waitForFence = symbol<decltype(&piano_phase3_host_wait_for_fence)>("piano_phase3_host_wait_for_fence");
    auto releaseFence = symbol<decltype(&piano_phase3_host_release_fence)>("piano_phase3_host_release_fence");
    [commands commit];
    [commands waitUntilScheduled];
    const bool waiting = waitForFence();
    const auto held = readStats();
    releaseFence();
    [commands waitUntilCompleted];
    const auto after = readStats();
    require(waiting && held.compute == before.compute + 1 && held.retired == before.retired &&
            commands.status == MTLCommandBufferStatusCompleted && order == 1234 &&
            after.compute == before.compute + passes + 2 && after.retired == before.retired + passes + 2 &&
            after.dispatches == before.dispatches + passes + 2 && after.waitTimeoutNs == 5 * NSEC_PER_SEC /* GPU-retire bound (DirectWait.inc) */,
            "compute pass or explicit barrier did not retire an ordered fence");
    puts("64 compute encoders and two explicit barriers retired 66 fences with one fence initially in flight");

    auto chunked = [queue commandBuffer];
    constexpr unsigned dispatches = 300;
    constexpr unsigned boundary = 256, maxDispatches = 16;
    for (const auto count : {boundary, dispatches - boundary}) {
        if (count != boundary) {
            auto blit = [chunked blitCommandEncoder];
            [blit fillBuffer:buffer range:NSMakeRange(0, 16) value:0x4a];
            [blit endEncoding];
        }
        auto encoder = [chunked computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:buffer offset:0 atIndex:0];
        for (unsigned i = 0; i < count; ++i)
            [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        [encoder endEncoding];
    }
    finish(chunked);
    const auto retired = readStats();
    constexpr unsigned chunks = (dispatches + maxDispatches - 1) / maxDispatches;
    require(retired.compute == after.compute + chunks && retired.retired == after.retired + chunks &&
            retired.dispatches == after.dispatches + dispatches && retired.inlineBlits == after.inlineBlits + 1 &&
            retired.dispatchesAtLastInlineBlit == after.dispatches + boundary &&
            *static_cast<uint8_t*>(buffer.contents) == 0x4a,
            "capacity split did not preserve the blit and retire every chunk");
    puts("300 dispatches and an ordered inline blit retired 19 bounded submits in 19 waits");

    auto retained = [queue commandBuffer];
    auto retiredEvent = [device newSharedEvent];
    auto resumeEvent = [device newSharedEvent];
    auto releases = std::make_shared<std::atomic<unsigned>>(0);
    @autoreleasepool {
        void* pages = mmap(nullptr, 16384, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        require(pages != MAP_FAILED, "allocate a buffer for the compute lifetime check");
        auto imported = [device newBufferWithBytesNoCopy:pages length:16384 options:shared
                                             deallocator:^(void* address, NSUInteger length) {
            ++*releases;
            munmap(address, length);
        }];
        require(imported != nil, "import a buffer for the compute lifetime check");
        auto encoder = [retained computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:imported offset:0 atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        [encoder endEncoding];
    }
    [retained encodeSignalEvent:retiredEvent value:1];
    [retained encodeWaitForEvent:resumeEvent value:1];
    [retained commit];
    const bool retiredBeforeResume = [retiredEvent waitUntilSignaledValue:1 timeoutMS:5000];
    const bool keptBuffer = releases->load() == 0;
    resumeEvent.signaledValue = 1;
    [retained waitUntilCompleted];
    require(retiredBeforeResume && keptBuffer && retained.status == MTLCommandBufferStatusCompleted &&
            releases->load() == 1, "compute retirement released a buffer before its command buffer completed");

    id<MTLEvent> event = [device newEvent];
    auto wait = [queue commandBuffer];
    [wait encodeWaitForEvent:event value:4];
    [wait commit];
    [wait waitUntilScheduled];
    auto follower = [queue commandBuffer];
    [follower commit];
    auto signal = [[device newCommandQueue] commandBuffer];
    [signal encodeSignalEvent:event value:4];
    require(wait.status == MTLCommandBufferStatusScheduled && follower.status == MTLCommandBufferStatusCommitted,
            "a waiting command buffer did not hold its queue in order");
    finish(signal);
    [wait waitUntilCompleted];
    [follower waitUntilCompleted];
    require(wait.status == MTLCommandBufferStatusCompleted && follower.status == MTLCommandBufferStatusCompleted,
            "a second queue could not release the waiting command queue");
    puts("A Direct Metal event released a blocked queue from a second queue");
}

void scratchCase(id<MTLDevice> device, bool isolate)
{
    NSString* source = @R"msl(
        #include <metal_stdlib>
        using namespace metal;
        kernel void spill(device uint* a, uint i [[thread_position_in_grid]]) {
            uint table[512];
            for (uint j = 0; j < 512; ++j)
                table[j] = a[(i + j) & 511] ^ j;
            a[512 + i] = table[a[i] & 511];
        }
    )msl";
    NSError* error = nil;
    auto shaders = [device newLibraryWithSource:source options:nil error:&error];
    require(shaders, error.localizedDescription.UTF8String ?: "compile private memory kernel");
    auto pipeline = [device newComputePipelineStateWithFunction:[shaders newFunctionWithName:@"spill"] error:&error];
    require(pipeline, error.localizedDescription.UTF8String ?: "compile private memory pipeline");
    auto commands = [[device newCommandQueue] commandBuffer];
    auto buffer = [device newBufferWithLength:4096 options:shared];
    auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:buffer offset:0 atIndex:0];
    for (unsigned i = 0; i < 3; ++i)
        [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [encoder endEncoding];
    finish(commands);
    const auto stats = readStats();
    require(stats.compute == 3 && stats.waits == (isolate ? 3u : 2u) && stats.scratchDispatches == 3 &&
            stats.scratchChanges == 1 && stats.scratchAddress, "scratch was not reused across ordered IBs");
}

void vectorTriadCase(id<MTLDevice> device)
{
    NSString* source = @R"msl(
        #include <metal_stdlib>
        using namespace metal;
        kernel void triad(device const float* a, device const float* b, device float* c,
                          constant float& scale, uint i [[thread_position_in_grid]]) {
            c[i] = a[i] + scale * b[i];
        }
    )msl";
    NSError* error = nil;
    auto shaders = [device newLibraryWithSource:source options:nil error:&error];
    require(shaders, error.localizedDescription.UTF8String ?: "compile source triad");
    MTLComputePipelineReflection* reflection = nil;
    auto pipeline = [device newComputePipelineStateWithFunction:[shaders newFunctionWithName:@"triad"]
        options:MTLPipelineOptionBindingInfo reflection:&reflection error:&error];
    require(pipeline, error.localizedDescription.UTF8String ?: "prepare source triad");
    // Both legacy arguments and modern bindings are part of this ABI test.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    require(reflection.bindings.count == 4 && reflection.arguments.count == 4 &&
            reflection.arguments[2].index == 2 && reflection.arguments[2].isActive,
            "source triad did not reflect its four active Metal buffer bindings");
#pragma clang diagnostic pop
    auto* desc = [MTLHeapDescriptor new];
    desc.storageMode = MTLStorageModeShared;
    desc.size = 4096;
    auto heap = [device newHeapWithDescriptor:desc];
    auto a = [heap newBufferWithLength:512 options:shared];
    auto b = [heap newBufferWithLength:512 options:shared];
    auto c = [heap newBufferWithLength:512 options:shared];
    auto commands = [[device newCommandQueue] commandBuffer];
    auto enc = [commands computeCommandEncoder];
    const float scale = 3.0;
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:a offset:0 atIndex:0];
    [enc setBuffer:b offset:0 atIndex:1];
    [enc setBuffer:c offset:0 atIndex:2];
    [enc setBytes:&scale length:sizeof(scale) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(2,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
    [enc setBuffer:a offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    [enc endEncoding];
    auto callback = symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion");
    static std::atomic<unsigned> cachedBeforeAlias = 0, cachedAfterAlias = 0;
    callback(+[](const detail::MockDispatch& work) {
        if (work.local[0] == 64)
            cachedBeforeAlias = unsigned(work.ibos.size());
        else if (work.local[0] == 128)
            cachedAfterAlias = unsigned(work.ibos.size());
    });
    auto before = readStats();
    finish(commands);
    callback(nullptr);
    auto after = readStats();
    require(after.compute == before.compute + 1 && after.dispatches == before.dispatches + 2 &&
            after.cachedReadDispatches == before.cachedReadDispatches + 2 &&
            cachedBeforeAlias == 3 && cachedAfterAlias == 2,
            "triad must keep B and scale cached when only A aliases the output");
    puts("Runtime MSL triad retained three then two ISAM descriptors across an output alias");
}

void mpsConvolutionCase(id<MTLDevice> device)
{
    auto* graph = [MPSGraph new];
    auto* input = [graph placeholderWithShape:@[@1,@16,@16,@4] dataType:MPSDataTypeFloat32 name:@"input"];
    auto* weights = [graph placeholderWithShape:@[@8,@4,@3,@3] dataType:MPSDataTypeFloat32 name:@"weights"];
    auto* convolution = [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:1 strideInY:1 dilationRateInX:1
        dilationRateInY:1 groups:1 paddingStyle:MPSGraphPaddingStyleTF_SAME
        dataLayout:MPSGraphTensorNamedDataLayoutNHWC weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
    auto* output = [graph convolution2DWithSourceTensor:input weightsTensor:weights descriptor:convolution name:@"convolution"];
    auto inputBuffer = [device newBufferWithLength:1 * 16 * 16 * 4 * sizeof(float) options:shared];
    auto weightsBuffer = [device newBufferWithLength:8 * 4 * 3 * 3 * sizeof(float) options:shared];
    auto* inputData = [[MPSGraphTensorData alloc] initWithMTLBuffer:inputBuffer shape:input.shape dataType:MPSDataTypeFloat32];
    auto* weightsData = [[MPSGraphTensorData alloc] initWithMTLBuffer:weightsBuffer shape:weights.shape dataType:MPSDataTypeFloat32];
    const auto before = readStats();
    auto* result = [graph runWithMTLCommandQueue:[device newCommandQueue]
        feeds:@{input:inputData, weights:weightsData} targetTensors:@[output] targetOperations:nil];
    const auto after = readStats();
    require([result[output].shape isEqualToArray:@[@1,@16,@16,@8]] &&
            after.dispatches > before.dispatches && after.retired > before.retired,
            "MPSGraph convolution did not retire native work");
    // This small tile fits in registers. The spill kernel checks scratch reuse separately.
    require(after.scratchDispatches == before.scratchDispatches,
            "MPSGraph convolution spilled its bounded tile");
    printf("MPSGraph convolution: %u native dispatches, %u with scratch, %u compute submits\n",
           after.dispatches - before.dispatches, after.scratchDispatches - before.scratchDispatches,
           after.compute - before.compute);
}

void mpsMatrixCase(id<MTLDevice> device)
{
    // Both products use 36 output tiles on the M5 host. The wider product
    // also exercises the larger private accumulator in the NNA14 family.
    constexpr int rows = 2304, inner = 32;
    for (int columns : {32, 64}) {
        auto* graph = [MPSGraph new];
        auto* a = [graph placeholderWithShape:@[@(rows),@(inner)] dataType:MPSDataTypeFloat32 name:@"a"];
        auto* b = [graph placeholderWithShape:@[@(inner),@(columns)] dataType:MPSDataTypeFloat32 name:@"b"];
        auto* product = [graph matrixMultiplicationWithPrimaryTensor:a secondaryTensor:b name:nil];
        auto left = [device newBufferWithLength:rows * inner * sizeof(float) options:shared];
        auto right = [device newBufferWithLength:inner * columns * sizeof(float) options:shared];
        auto* x = [[MPSGraphTensorData alloc] initWithMTLBuffer:left shape:a.shape dataType:MPSDataTypeFloat32];
        auto* y = [[MPSGraphTensorData alloc] initWithMTLBuffer:right shape:b.shape dataType:MPSDataTypeFloat32];
        const auto before = readStats();
        auto* result = [graph runWithMTLCommandQueue:[device newCommandQueue]
            feeds:@{a:x, b:y} targetTensors:@[product] targetOperations:nil];
        const auto after = readStats();
        require([result[product].shape isEqualToArray:@[@(rows),@(columns)]] &&
                after.dispatches > before.dispatches && after.retired > before.retired,
                "MPSGraph matrix product did not retire native work");
        require(after.scratchDispatches == before.scratchDispatches,
                "MPSGraph matrix product spilled its bounded tile");
    }
    puts("MPSGraph 32- and 64-column matrix products retired without scratch");
}

// Dyadic inputs keep every product and partial sum exactly representable.
// The mock checks native encoding and retirement. Only Apple executes the graph.
void checkGraph(id<MTLDevice> device, MPSGraph* graph, MPSGraphTensor* a, MPSGraphTensor* b,
                MPSGraphTensor* output, MPSShape* shape, const std::vector<float>& left,
                const std::vector<float>& right, const std::vector<float>& expected)
{
    auto feed = [&](MPSGraphTensor* tensor, const std::vector<float>& values) {
        auto buffer = [device newBufferWithBytes:values.data() length:values.size() * sizeof(float) options:shared];
        require(buffer != nil, "MPSGraph input allocation");
        return [[MPSGraphTensorData alloc] initWithMTLBuffer:buffer shape:tensor.shape dataType:MPSDataTypeFloat32];
    };
    auto* x = feed(a, left);
    auto* y = feed(b, right);
    const auto before = hostStats ? readStats() : DirectHostStats{};
    auto* result = [graph runWithMTLCommandQueue:[device newCommandQueue]
        feeds:@{a:x, b:y} targetTensors:@[output] targetOperations:nil];
    require([result[output].shape isEqualToArray:shape], "wrong MPSGraph output shape");
    if (hostStats) {
        const auto after = readStats();
        require(after.dispatches > before.dispatches && after.retired > before.retired,
                "MPSGraph work did not retire");
        require(after.scratchDispatches == before.scratchDispatches, "MPSGraph private tile spilled");
        printf("Direct graph %s: %u dispatches, %u scratch\n", [shape componentsJoinedByString:@"x"].UTF8String,
               after.dispatches - before.dispatches, after.scratchDispatches - before.scratchDispatches);
    } else {
        size_t count = 1;
        for (NSNumber* extent in shape)
            count *= extent.unsignedIntegerValue;
        require(count == expected.size() && result[output].dataType == MPSDataTypeFloat32,
                "MPSGraph reference extent or element type");
        std::vector<float> actual(count);
        [result[output].mpsndarray readBytes:actual.data() strideBytes:nil];
        require(actual == expected, "Apple MPSGraph differs from exact CPU reference");
        printf("%s matched all %zu outputs at 0 ULP\n", device.name.UTF8String, actual.size());
    }
}

std::vector<float> graphInput(size_t count, unsigned seed)
{
    std::vector<float> values(count);
    for (float& value : values) {
        seed = seed * 1664525u + 1013904223u;
        value = (int(seed >> 28) - 8) / 16.0f;
    }
    return values;
}

void mpsEdgeCase(id<MTLDevice> device, int rows, int inner, int columns)
{
    auto* graph = [MPSGraph new];
    auto* a = [graph placeholderWithShape:@[@(rows),@(inner)] dataType:MPSDataTypeFloat32 name:@"a"];
    auto* b = [graph placeholderWithShape:@[@(inner),@(columns)] dataType:MPSDataTypeFloat32 name:@"b"];
    auto* output = [graph matrixMultiplicationWithPrimaryTensor:a secondaryTensor:b name:nil];
    auto left = graphInput(rows * inner, 1);
    auto right = graphInput(inner * columns, 2);
    std::vector<float> expected(rows * columns);
    for (int i = 0; i < rows; ++i)
        for (int k = 0; k < inner; ++k)
            for (int j = 0; j < columns; ++j)
                expected[i * columns + j] += left[i * inner + k] * right[k * columns + j];
    checkGraph(device, graph, a, b, output, @[@(rows),@(columns)], left, right, expected);
}

void mpsDepthwiseCase(id<MTLDevice> device, int height, int width, int channels)
{
    auto* graph = [MPSGraph new];
    auto* image = [graph placeholderWithShape:@[@1,@(height),@(width),@(channels)]
                                     dataType:MPSDataTypeFloat32 name:@"image"];
    auto* weights = [graph placeholderWithShape:@[@1,@(channels),@3,@3] dataType:MPSDataTypeFloat32 name:@"filter"];
    auto* desc = [MPSGraphDepthwiseConvolution2DOpDescriptor
        descriptorWithDataLayout:MPSGraphTensorNamedDataLayoutNHWC weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
    desc.paddingStyle = MPSGraphPaddingStyleTF_SAME;
    auto* output = [graph depthwiseConvolution2DWithSourceTensor:image weightsTensor:weights descriptor:desc name:nil];
    auto input = graphInput(height * width * channels, 3);
    auto filter = graphInput(channels * 9, 4);
    std::vector<float> expected(input.size());
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            for (int ky = 0; ky < 3; ++ky)
                for (int kx = 0; kx < 3; ++kx) {
                    const int row = y + ky - 1, col = x + kx - 1;
                    if (row < 0 || row >= height || col < 0 || col >= width)
                        continue;
                    for (int c = 0; c < channels; ++c)
                        expected[(y * width + x) * channels + c] +=
                            input[(row * width + col) * channels + c] * filter[c * 9 + ky * 3 + kx];
                }
    checkGraph(device, graph, image, weights, output, image.shape, input, filter, expected);
}

void mpsTileCase(id<MTLDevice> device, std::string_view scenario)
{
    if (scenario == "mps-edge") {
        mpsEdgeCase(device, 2305, 33, 65);
        mpsEdgeCase(device, 575, 31, 47);
        mpsEdgeCase(device, 2305, 32, 64);
    } else if (scenario == "mps-depthwise") {
        mpsDepthwiseCase(device, 144, 176, 32);
        mpsDepthwiseCase(device, 33, 35, 16);
    } else {
        throw std::invalid_argument("unknown MPSGraph tile fixture");
    }
}

void mpsSuperResolutionCase(id<MTLDevice> device)
{
    auto* graph = [MPSGraph new];
    auto* input = [graph placeholderWithShape:@[@1,@192,@192,@32] dataType:MPSDataTypeFloat32 name:@"input"];
    auto* weights = [graph placeholderWithShape:@[@32,@32,@3,@3] dataType:MPSDataTypeFloat32 name:@"weights"];
    auto* convolution = [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:1 strideInY:1 dilationRateInX:1
        dilationRateInY:1 groups:1 paddingStyle:MPSGraphPaddingStyleTF_SAME
        dataLayout:MPSGraphTensorNamedDataLayoutNHWC weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
    auto* features = [graph convolution2DWithSourceTensor:input weightsTensor:weights descriptor:convolution name:nil];
    auto* activated = [graph reLUWithTensor:features name:nil];
    auto* output = [graph resizeTensor:activated size:@[@384,@384] mode:MPSGraphResizeBilinear centerResult:YES
                         alignCorners:NO layout:MPSGraphTensorNamedDataLayoutNHWC name:nil];
    auto inputBuffer = [device newBufferWithLength:192 * 192 * 32 * sizeof(float) options:shared];
    auto weightsBuffer = [device newBufferWithLength:32 * 32 * 3 * 3 * sizeof(float) options:shared];
    auto* inputData = [[MPSGraphTensorData alloc] initWithMTLBuffer:inputBuffer shape:input.shape dataType:MPSDataTypeFloat32];
    auto* weightsData = [[MPSGraphTensorData alloc] initWithMTLBuffer:weightsBuffer shape:weights.shape dataType:MPSDataTypeFloat32];
    const auto before = readStats();
    auto* result = [graph runWithMTLCommandQueue:[device newCommandQueue]
        feeds:@{input:inputData, weights:weightsData} targetTensors:@[output] targetOperations:nil];
    const auto after = readStats();
    require([result[output].shape isEqualToArray:@[@1,@384,@384,@32]] &&
            after.dispatches > before.dispatches && after.retired > before.retired,
            "MPSGraph convolution and 2x resize did not retire");
    printf("MPSGraph super resolution retired %u dispatches, %u with scratch, %u dependency barriers\n",
           after.dispatches - before.dispatches, after.scratchDispatches - before.scratchDispatches,
           after.dependencyBarriers - before.dependencyBarriers);
}

void rejectedCase(id<MTLDevice> device, bool timeout)
{
    auto queue = [device newCommandQueue];
    auto commands = [queue commandBuffer];
    if (!timeout) {
        auto* descriptor = [MTLRenderPassDescriptor renderPassDescriptor];
        descriptor.threadgroupMemoryLength = 64;
        require([commands renderCommandEncoderWithDescriptor:descriptor] == nil, "unsupported render feature was accepted");
        [commands commit];
        [commands waitUntilCompleted];
        require(commands.status == MTLCommandBufferStatusError && readStats().retired == 0, "unsupported Direct pass was submitted");
        require(commands.error && std::strstr(commands.error.localizedDescription.UTF8String, "threadgroupMemoryLength") != nullptr,
                "unsupported render pass error must name the refused feature");
        auto fresh = [queue commandBuffer];
        finish(fresh);
        puts("Unsupported pass failed before submit and left the queue usable");
        return;
    }
    __block std::atomic<unsigned>* releases = new std::atomic<unsigned>(0);
    @autoreleasepool {
        void* pages = mmap(nullptr, 16384, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        require(pages != MAP_FAILED, "allocate imported test pages");
        id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:pages length:16384 options:shared
                                                 deallocator:^(void* address, NSUInteger length) {
            ++*releases;
            munmap(address, length);
        }];
        require(buffer != nil, "import lifetime fixture");
        auto blit = [commands blitCommandEncoder];
        [blit fillBuffer:buffer range:NSMakeRange(0, 16) value:0xff];
        [blit endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        require(commands.status == MTLCommandBufferStatusError, "timed-out command did not fail");
        commands = nil;
    }
    const auto afterTimeout = readStats();
    require(releases->load() == 0 && afterTimeout.blits == 1 && afterTimeout.waits && afterTimeout.retired == 0,
            "an unretired blit released its Metal owner");
    auto next = [queue commandBuffer];
    [next commit];
    [next waitUntilCompleted];
    require(next.status == MTLCommandBufferStatusError && releases->load() == 0 &&
            readStats().waits == afterTimeout.waits + 1 && readStats().retired == 0,
            "the next buffer must time out while the blit remains pending");
    puts("Timed-out blit retained its imported Metal owner through a second unresolved wait");
}

void residencySetCase(id<MTLDevice> device)
{
    NSError* error = nil;
    auto* setDescriptor = [MTLResidencySetDescriptor new];
    setDescriptor.label = @"direct-residency";
    setDescriptor.initialCapacity = 8;
    id<MTLResidencySet> set = [device newResidencySetWithDescriptor:setDescriptor error:&error];
    require(set != nil, error.localizedDescription.UTF8String ?: "Direct residency set creation failed");
    require(set.device == device && [set.label isEqualToString:@"direct-residency"],
            "Direct residency set kept the wrong identity");
    require(set.allocationCount == 0 && set.allAllocations.count == 0 && set.allocatedSize == 0,
            "a fresh residency set is not empty");
    auto buffer = [device newBufferWithLength:4096 options:shared];
    auto* textureDescriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                           width:64 height:64 mipmapped:NO];
    auto texture = [device newTextureWithDescriptor:textureDescriptor];
    require(buffer && texture && buffer.allocatedSize && texture.allocatedSize,
            "residency footprint probes need real, nonempty allocations");
    [set addAllocation:buffer];
    require([set containsAllocation:buffer] && set.allocationCount == 1 &&
            [set.allAllocations isEqualToArray:@[buffer]], "an uncommitted add is not visible in the set");
    require(set.allocatedSize == 0, "uncommitted adds changed the committed footprint");
    [set addAllocation:buffer];
    require(set.allocationCount == 1, "the set counts unique allocations");
    [set commit];
    require(set.allocatedSize == buffer.allocatedSize, "commit did not measure the committed footprint");
    id<MTLAllocation> allocations[] = {texture, buffer};
    [set addAllocations:allocations count:2];
    [set commit];
    require(set.allocationCount == 2 && set.allocatedSize == buffer.allocatedSize + texture.allocatedSize,
            "addAllocations and commit disagree");
    [set removeAllocation:buffer];
    require([set containsAllocation:buffer] && set.allocationCount == 2,
            "a removal must stay pending until commit");
    require(set.allocatedSize == buffer.allocatedSize + texture.allocatedSize,
            "uncommitted removals changed the committed footprint");
    [set commit];
    require(![set containsAllocation:buffer] && set.allocationCount == 1 &&
            set.allocatedSize == texture.allocatedSize, "commit did not apply the pending removal");
    id<MTLAllocation> removals[] = {texture};
    [set removeAllocations:removals count:1];
    [set commit];
    require(set.allocationCount == 0 && set.allAllocations.count == 0 && set.allocatedSize == 0,
            "removeAllocations and commit disagree");
    [set addAllocation:buffer];
    [set removeAllAllocations];
    require([set containsAllocation:buffer] && set.allocationCount == 1, "removeAll stays pending until commit");
    [set commit];
    require(set.allocationCount == 0 && set.allAllocations.count == 0, "commit did not apply removeAll");
    [set requestResidency];
    [set endResidency];
    puts("Residency set add/remove/commit matched Metal's published semantics");

    auto batch = [NSMutableArray<id<MTLAllocation>> array];
    for (NSUInteger i = 0; i < 32; ++i) {
        auto item = [device newBufferWithLength:16 options:shared];
        require(item != nil, "bulk residency allocation failed");
        [batch addObject:item];
    }
    std::vector<id<MTLAllocation>> batchAllocations;
    for (id<MTLAllocation> item in batch)
        batchAllocations.push_back(item);
    std::atomic<bool> stop{false}, partial{false};
    std::thread observer([&] {
        @autoreleasepool {
            do {
                [set commit];
                const auto count = set.allocationCount;
                if (count && count != batchAllocations.size())
                    partial = true;
            } while (!stop);
        }
    });
    for (unsigned i = 0; i < 256; ++i) {
        [set addAllocations:batchAllocations.data() count:batchAllocations.size()];
        [set removeAllocations:batchAllocations.data() count:batchAllocations.size()];
    }
    stop = true;
    observer.join();
    require(!partial, "commit or membership observed a partial bulk update");
    [set commit];

    auto deallocated = dispatch_semaphore_create(0);
    auto reentered = std::make_shared<std::atomic<bool>>(false);
    __weak id<MTLResidencySet> weakSet = set;
    @autoreleasepool {
        void* pages = mmap(nullptr, 16384, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        require(pages != MAP_FAILED, "allocate a buffer for residency deallocation");
        auto imported = [device newBufferWithBytesNoCopy:pages length:16384 options:shared
                                             deallocator:^(void* address, NSUInteger length) {
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
                if (weakSet.allocatedSize == 0)
                    *reentered = true;
                dispatch_semaphore_signal(deallocated);
            });
            require(!dispatch_semaphore_wait(deallocated, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC)),
                    "residency commit ran a no-copy deallocator under its lock");
            munmap(address, length);
        }];
        require(imported != nil, "import a buffer for residency deallocation");
        [set addAllocation:imported];
        [set commit];
        [set removeAllocation:imported];
    }
    require(!reentered->load(), "pending removal deallocated a resource before commit");
    [set commit];
    require(reentered->load(), "residency deallocator did not see the committed footprint");

    auto queue = [device newCommandQueue];
    id<MTLResidencySet> sets[] = {set, set};
    [queue addResidencySet:set];
    [queue addResidencySets:sets count:2];
    [queue removeResidencySet:set];
    [queue removeResidencySets:sets count:2];
    auto commands = [queue commandBuffer];
    [commands useResidencySet:set];
    [commands useResidencySets:sets count:2];
    auto scratch = [device newBufferWithLength:16 options:shared];
    auto blit = [commands blitCommandEncoder];
    [blit fillBuffer:scratch range:NSMakeRange(0, 16) value:0x5a];
    [blit endEncoding];
    finish(commands);
    __weak id<MTLResidencySet> queued;
    __weak id<MTLResidencySet> encoded;
    @autoreleasepool {
        auto queuedSet = [device newResidencySetWithDescriptor:setDescriptor error:nil];
        auto encodedSet = [device newResidencySetWithDescriptor:setDescriptor error:nil];
        require(queuedSet && encodedSet, "lifetime probe could not create residency sets");
        queued = queuedSet;
        encoded = encodedSet;
        id<MTLResidencySet> queuedSets[] = {queuedSet};
        id<MTLResidencySet> encodedSets[] = {encodedSet};
        [queue addResidencySets:queuedSets count:1];
        commands = [queue commandBuffer];
        [commands useResidencySets:encodedSets count:1];
    }
    require(queued != nil && encoded != nil, "queue or command buffer did not retain its residency set");
    auto gate = [device newSharedEvent];
    [commands encodeWaitForEvent:gate value:1];
    @autoreleasepool {
        [commands commit];
        [queue removeResidencySet:queued];
    }
    require(queued != nil && encoded != nil, "submitted work lost a residency set before retirement");
    gate.signaledValue = 1;
    finish(commands);
    require(queued == nil && encoded == nil, "retired work still owns its declared residency sets");
    puts("Queue and command-buffer residency declarations retained sets through retirement");
}

void linkedArchiveCase(id<MTLDevice> device, id<MTLBinaryArchive> unlinkedArchive, id<MTLFunction> visible,
                       MTLComputePipelineDescriptor* compute, MTLRenderPipelineDescriptor* render)
{
    NSError* error = nil;
    auto* options = [MTLCompileOptions new];
    options.libraryType = MTLLibraryTypeDynamic;
    options.installName = @"@rpath/ArchiveMath.metallib";
    auto module = [device newLibraryWithSource:@"uint archive_add(uint x) { return x + 1; }"
                                       options:options error:&error];
    require(module, error.localizedDescription.UTF8String ?: "compile archive dynamic library");
    auto library = [device newDynamicLibrary:module error:&error];
    require(library, error.localizedDescription.UTF8String ?: "create archive dynamic library");
    auto* links = [MTLLinkedFunctions new];
    links.functions = @[visible];
    auto variants = [device newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&error];
    require(variants, error.localizedDescription.UTF8String ?: "create linked pipeline archive");

    for (bool preload : {false, true}) {
        MTLComputePipelineDescriptor* computeVariant = [compute copy];
        MTLRenderPipelineDescriptor* renderVariant = [render copy];
        if (preload) {
            computeVariant.preloadedLibraries = @[library];
            renderVariant.fragmentPreloadedLibraries = @[library];
        } else {
            computeVariant.linkedFunctions = links;
            renderVariant.fragmentLinkedFunctions = links;
        }
        computeVariant.binaryArchives = @[unlinkedArchive, variants];
        renderVariant.binaryArchives = @[unlinkedArchive, variants];
        require([device newComputePipelineStateWithDescriptor:computeVariant options:MTLPipelineOptionNone
                    reflection:nil error:&error], error.localizedDescription.UTF8String ?: "compile linked compute");
        require([device newRenderPipelineStateWithDescriptor:renderVariant error:&error],
                error.localizedDescription.UTF8String ?: "compile linked render");
        error = nil;
        require([device newComputePipelineStateWithDescriptor:computeVariant options:MTLPipelineOptionFailOnBinaryArchiveMiss
                    reflection:nil error:&error] == nil && [error.localizedDescription containsString:@"archive miss"],
                "compute pipeline matched an archive with different link inputs");
        error = nil;
        require([device newRenderPipelineStateWithDescriptor:renderVariant options:MTLPipelineOptionFailOnBinaryArchiveMiss
                    reflection:nil error:&error] == nil && [error.localizedDescription containsString:@"archive miss"],
                "render pipeline matched an archive with different link inputs");
        error = nil;
        require([variants addComputePipelineFunctionsWithDescriptor:computeVariant error:&error],
                error.localizedDescription.UTF8String ?: "archive linked compute");
        require([variants addRenderPipelineFunctionsWithDescriptor:renderVariant error:&error],
                error.localizedDescription.UTF8String ?: "archive linked render");
        auto computeHit = [device newComputePipelineStateWithDescriptor:computeVariant
            options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&error];
        require(computeHit, error.localizedDescription.UTF8String ?: "linked compute archive hit");
        auto renderHit = [device newRenderPipelineStateWithDescriptor:renderVariant
            options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&error];
        require(renderHit, error.localizedDescription.UTF8String ?: "linked render archive hit");
        if (!preload) {
            require([computeHit functionHandleWithFunction:visible] &&
                    [renderHit functionHandleWithFunction:visible stage:MTLRenderStageFragment],
                    "archive hits lost pipeline function handles");
        }
    }
    puts("Compute and render archives distinguish linked functions and preloaded libraries");
}

void residencyArchiveCase(id<MTLDevice> device, id<MTLLibrary> graphics, id<MTLLibrary> fixtures,
                          bool create)
{
    if (create)
        residencySetCase(device);
    NSError* error = nil;
    const char* directory = std::getenv("PIANO_DIRECT_ARCHIVE_TEST_DIR");
    require(directory != nullptr, "archive regression needs a fresh temporary directory");
    auto url = [NSURL fileURLWithPath:[@(directory) stringByAppendingPathComponent:@"direct-archive.bin"]];
    auto* archiveDescriptor = [MTLBinaryArchiveDescriptor new];
    auto* computeDescriptor = [MTLComputePipelineDescriptor new];
    computeDescriptor.computeFunction = [fixtures newFunctionWithName:@"generic_private"];
    auto* renderDescriptor = [MTLRenderPipelineDescriptor new];
    renderDescriptor.vertexFunction = [graphics newFunctionWithName:@"quad_vs"];
    renderDescriptor.fragmentFunction = [graphics newFunctionWithName:@"flat_fs"];
    renderDescriptor.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    auto* vertex = [MTLVertexDescriptor new];
    vertex.attributes[0].format = MTLVertexFormatFloat4;
    vertex.attributes[3].format = MTLVertexFormatFloat2;
    vertex.attributes[3].offset = 16;
    vertex.layouts[0].stride = sizeof(Vertex);
    renderDescriptor.vertexDescriptor = vertex;
    require(computeDescriptor.computeFunction && renderDescriptor.vertexFunction && renderDescriptor.fragmentFunction,
            "archive probe functions are missing");
    if (create) {
        id<MTLBinaryArchive> archive = [device newBinaryArchiveWithDescriptor:archiveDescriptor error:&error];
        require(archive != nil, error.localizedDescription.UTF8String ?: "empty Direct binary archive failed to open");
        archive.label = @"archive-0";
        std::thread writer([&] {
            for (unsigned i = 0; i < 4096; ++i) {
                @autoreleasepool { archive.label = [NSString stringWithFormat:@"archive-%u", i]; }
            }
        });
        for (unsigned i = 0; i < 4096; ++i) {
            @autoreleasepool { require([archive.label hasPrefix:@"archive-"], "archive label read raced a write"); }
        }
        writer.join();
        require([archive addComputePipelineFunctionsWithDescriptor:computeDescriptor error:&error],
                error.localizedDescription.UTF8String ?: "archiving a Direct compute pipeline failed");
        require([archive addComputePipelineFunctionsWithDescriptor:computeDescriptor error:&error],
                "a duplicate archive addition was refused");
        require([archive addRenderPipelineFunctionsWithDescriptor:renderDescriptor error:&error],
                error.localizedDescription.UTF8String ?: "archiving a Direct render pipeline failed");
        auto linkedLibrary = [device newLibraryWithSource:@"[[visible]] uint archive_visible(uint x) { return x + 1; }"
                                                  options:nil error:&error];
        auto visible = [linkedLibrary newFunctionWithName:@"archive_visible"];
        require(linkedLibrary && visible,
                "standalone archive probe needs a valid visible function");
        auto* fn = [MTLFunctionDescriptor new];
        fn.name = @"archive_visible";
        error = nil;
        require(![archive addFunctionWithDescriptor:fn library:linkedLibrary error:&error] &&
                [error.domain isEqualToString:MTLBinaryArchiveDomain], "standalone archive add failed without an NSError");
        error = nil;
        auto badURL = [NSURL URLWithString:@"https://example.invalid/archive"];
        require(![archive serializeToURL:badURL error:&error] && [error.domain isEqualToString:MTLBinaryArchiveDomain],
                "archive serialize accepted a URL without a file destination");
        error = nil;
        require([archive serializeToURL:url error:&error],
                error.localizedDescription.UTF8String ?: "Direct binary archive serialization failed");
        linkedArchiveCase(device, archive, visible, computeDescriptor, renderDescriptor);
    }
    auto bytes = [NSData dataWithContentsOfURL:url];
    uint32_t shaders = 0;
    require(bytes.length > 8 + 2 * 32, "Direct archive did not write its shaders");
    std::memcpy(&shaders, static_cast<const char*>(bytes.bytes) + 4, sizeof(shaders));
    require(shaders == 2, "duplicate addition or failed function add changed the shader list");
    // A file cut short or with a changed byte is no archive.
    for (NSUInteger at : {bytes.length - 1, bytes.length / 2}) {
        for (bool cut : {false, true}) {
            NSMutableData* damaged = [bytes mutableCopy];
            if (cut)
                damaged.length = at;
            else
                static_cast<uint8_t*>(damaged.mutableBytes)[at] ^= 1;
            auto damagedURL = [NSURL fileURLWithPath:[@(directory) stringByAppendingPathComponent:@"damaged.bin"]];
            require([damaged writeToURL:damagedURL atomically:YES], "write a damaged archive");
            auto* damagedDescriptor = [MTLBinaryArchiveDescriptor new];
            damagedDescriptor.url = damagedURL;
            error = nil;
            require(![device newBinaryArchiveWithDescriptor:damagedDescriptor error:&error] &&
                    [error.domain isEqualToString:MTLBinaryArchiveDomain], "a damaged archive opened");
        }
    }
    error = nil;
    auto* openDescriptor = [MTLBinaryArchiveDescriptor new];
    openDescriptor.url = url;
    id<MTLBinaryArchive> reloaded = [device newBinaryArchiveWithDescriptor:openDescriptor error:&error];
    require(reloaded != nil, error.localizedDescription.UTF8String ?: "Direct binary archive reload failed");

    computeDescriptor.binaryArchives = @[reloaded];
    renderDescriptor.binaryArchives = @[reloaded];
    auto hit = [device newComputePipelineStateWithDescriptor:computeDescriptor
             options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&error];
    require(hit != nil, error.localizedDescription.UTF8String ?: "the archive hit was reported as a miss");
    renderDescriptor.binaryArchives = @[reloaded];
    auto hitRender = [device newRenderPipelineStateWithDescriptor:renderDescriptor
                  options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&error];
    require(hitRender != nil, error.localizedDescription.UTF8String ?: "the render archive hit was reported as a miss");
    if (!create) {
        puts("Pipeline archives reopened without a compiler or a cache");
        return;
    }
    MTLComputePipelineDescriptor* changedCompute = [computeDescriptor copy];
    changedCompute.maxTotalThreadsPerThreadgroup = 32;
    error = nil;
    require([device newComputePipelineStateWithDescriptor:changedCompute options:MTLPipelineOptionFailOnBinaryArchiveMiss
                reflection:nil error:&error] == nil && [error.localizedDescription containsString:@"archive miss"],
            "a compute pipeline with a different limits cache key matched the archive");
    MTLRenderPipelineDescriptor* changedRender = [renderDescriptor copy];
    changedRender.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    error = nil;
    require([device newRenderPipelineStateWithDescriptor:changedRender options:MTLPipelineOptionFailOnBinaryArchiveMiss
                reflection:nil error:&error] == nil && [error.localizedDescription containsString:@"archive miss"],
            "a render pipeline with a different format cache key matched the archive");

    auto* missLibrary = [device newLibraryWithSource:@"#include <metal_stdlib>\n"
        "kernel void archive_miss(device const uint* a [[buffer(0)]], device uint* b [[buffer(1)]],"
        " uint i [[thread_position_in_grid]]) { b[i] = a[i] + 1; }" options:nil error:&error];
    require(missLibrary != nil, error.localizedDescription.UTF8String ?: "compile the archive-miss kernel");
    auto* missDescriptor = [MTLComputePipelineDescriptor new];
    missDescriptor.computeFunction = [missLibrary newFunctionWithName:@"archive_miss"];
    require(missDescriptor.computeFunction != nil, "archive-miss kernel is missing");
    require([device newComputePipelineStateWithDescriptor:missDescriptor options:MTLPipelineOptionNone
                reflection:nil error:&error] != nil, "archive-miss kernel must compile without the miss option");
    missDescriptor.binaryArchives = @[reloaded];
    error = nil;
    auto miss = [device newComputePipelineStateWithDescriptor:missDescriptor
             options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&error];
    require(miss == nil && error != nil, "an archive miss was accepted");
    missDescriptor.binaryArchives = nil;
    error = nil;
    auto noArchive = [device newComputePipelineStateWithDescriptor:missDescriptor
             options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&error];
    require(noArchive == nil && error != nil, "FailOnBinaryArchiveMiss without archives was accepted");
    renderDescriptor.fragmentFunction = [graphics newFunctionWithName:@"hdr_fs"];
    renderDescriptor.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
    require(renderDescriptor.fragmentFunction != nil, "archive-miss fragment is missing");
    require([device newRenderPipelineStateWithDescriptor:renderDescriptor error:&error] != nil,
            "archive-miss render pipeline must compile without the miss option");
    error = nil;
    auto missRender = [device newRenderPipelineStateWithDescriptor:renderDescriptor
                  options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&error];
    require(missRender == nil && error != nil, "a render archive miss was accepted");
    renderDescriptor.fragmentFunction = [graphics newFunctionWithName:@"flat_fs"];
    renderDescriptor.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;

    // binaryArchives on a descriptor is also accepted with the miss option off.
    computeDescriptor.binaryArchives = @[reloaded];
    auto plain = [device newComputePipelineStateWithDescriptor:computeDescriptor
             options:MTLPipelineOptionNone reflection:nil error:&error];
    require(plain != nil, error.localizedDescription.UTF8String ?: "binaryArchives was refused on the compute descriptor");
    renderDescriptor.binaryArchives = @[reloaded];
    auto plainRender = [device newRenderPipelineStateWithDescriptor:renderDescriptor error:&error];
    require(plainRender != nil, error.localizedDescription.UTF8String ?: "binaryArchives was refused on the render descriptor");
    puts("Pipeline descriptors carry binaryArchives without refusal; FailOnBinaryArchiveMiss reports misses");
}

void enqueueCase(id<MTLDevice> device)
{
    auto buffer = [device newBufferWithLength:16 options:shared];
    auto queue = [device newCommandQueue];
    auto first = [queue commandBuffer];
    auto second = [queue commandBuffer];
    auto fill = [&](id<MTLCommandBuffer> command, uint8_t byte) {
        id<MTLBlitCommandEncoder> encoder = [command blitCommandEncoder];
        [encoder fillBuffer:buffer range:NSMakeRange(0, 16) value:byte];
        [encoder endEncoding];
    };
    fill(first, 0x26);
    fill(second, 0xc8);
    [first enqueue];
    [second commit];
    finish(first);
    [second waitUntilCompleted];
    require(second.status == MTLCommandBufferStatusCompleted &&
            static_cast<uint8_t*>(buffer.contents)[0] == 0xc8 && readStats().retired == 2,
            "command buffers retired out of their explicit enqueue order");
    puts("Explicit queue order survived reverse commits");
}

void gpuTimesCase(id<MTLDevice> device)
{
    MTLTimestamp cpuFirst = 0, gpuFirst = 0, cpuSecond = 0, gpuSecond = 0;
    [device sampleTimestamps:&cpuFirst gpuTimestamp:&gpuFirst];
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    [device sampleTimestamps:&cpuSecond gpuTimestamp:&gpuSecond];
    require(cpuFirst && gpuFirst && cpuSecond > cpuFirst && gpuSecond >= gpuFirst,
            "device timestamp pairs were zero or non-monotonic");
    if (@available(macOS 26.0, *)) {
        require([device queryTimestampFrequency] == 19'200'000,
                "device frequency did not match the A830 always-on counter");
    }

    NSError* error = nil;
    auto shaders = [device newLibraryWithSource:@"#include <metal_stdlib>\n"
        "kernel void tick(device uint* value [[buffer(0)]], uint i [[thread_position_in_grid]])"
        " { if (!i) ++value[0]; }" options:nil error:&error];
    require(shaders, error.localizedDescription.UTF8String ?: "compile timestamp shader");
    auto pipeline = [device newComputePipelineStateWithFunction:[shaders newFunctionWithName:@"tick"] error:&error];
    require(pipeline, error.localizedDescription.UTF8String ?: "create timestamp pipeline");
    auto queue = [device newCommandQueue];
    auto buffer = [device newBufferWithLength:16 options:shared];
    const auto before = readStats();
    auto commands = [queue commandBuffer];
    auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:buffer offset:0 atIndex:0];
    for (unsigned i = 0; i < 3; ++i)
        [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
    [encoder endEncoding];
    __block CFTimeInterval handlerStart = 0, handlerEnd = 0;
    [commands addCompletedHandler:^(id<MTLCommandBuffer> completed) {
        handlerStart = completed.GPUStartTime;
        handlerEnd = completed.GPUEndTime;
    }];
    const auto commit = CACurrentMediaTime();
    [commands commit];
    [commands waitUntilCompleted];
    const auto completed = CACurrentMediaTime();
    require(commands.status == MTLCommandBufferStatusCompleted,
            commands.error.localizedDescription.UTF8String ?: "three-IB timestamp command failed");
    const auto after = readStats();
    require(after.retired == before.retired + 3 && after.dispatches == before.dispatches + 3,
            "timestamp fixture did not execute three IBs");
    require(handlerStart == commands.GPUStartTime && handlerEnd == commands.GPUEndTime,
            "GPU times were not set before the completed handler");
    require(commands.GPUStartTime > 0 && commands.GPUStartTime <= commands.GPUEndTime &&
            commands.GPUStartTime >= commit && commands.GPUEndTime <= completed,
            "three-IB GPU times were outside the commit/completion window");
    require(commands.kernelStartTime > 0 && commands.kernelStartTime <= commands.kernelEndTime &&
            commands.kernelStartTime >= commit && commands.kernelEndTime <= completed,
            "kernel times were outside the commit/completion window");

    auto empty = [queue commandBuffer];
    __block bool handlerSawTimes = false;
    [empty addCompletedHandler:^(id<MTLCommandBuffer> done) {
        handlerSawTimes = done.GPUStartTime == done.kernelStartTime && done.GPUEndTime == done.kernelEndTime;
    }];
    const auto emptyCommit = CACurrentMediaTime();
    [empty commit];
    [empty waitUntilCompleted];
    const auto emptyCompleted = CACurrentMediaTime();
    require(empty.status == MTLCommandBufferStatusCompleted && handlerSawTimes &&
            empty.GPUStartTime > 0 && empty.GPUStartTime <= empty.GPUEndTime &&
            empty.GPUStartTime >= emptyCommit && empty.GPUEndTime <= emptyCompleted,
            "empty command did not use scheduled/completed host times");
    printf("GPU times passed three IBs, empty fallback, handler ordering and device correlation\n");
}

void renderGpuTimesCase(id<MTLDevice> device)
{
    auto queue = [device newCommandQueue];
    auto textureDescriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                width:16 height:16 mipmapped:NO];
    textureDescriptor.usage = MTLTextureUsageRenderTarget;
    textureDescriptor.storageMode = MTLStorageModePrivate;
    auto texture = [device newTextureWithDescriptor:textureDescriptor];
    auto buffer = [device newBufferWithLength:64 options:shared];
    require(texture && buffer, "timing render target and buffer");

    const auto before = readStats();
    auto render = [queue commandBuffer];
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = texture;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    auto graphics = [render renderCommandEncoderWithDescriptor:pass];
    require(graphics, "timing clear encoder");
    [graphics endEncoding];
    finish(render);
    require(render.GPUStartTime > render.kernelStartTime && render.GPUEndTime > render.GPUStartTime,
            "render-only command used host times");

    auto blit = [queue commandBuffer];
    auto copy = [blit blitCommandEncoder];
    [copy fillBuffer:buffer range:NSMakeRange(0, 64) value:0x12];
    [copy endEncoding];
    finish(blit);
    const auto after = readStats();
    require(blit.GPUStartTime > blit.kernelStartTime && blit.GPUEndTime > blit.GPUStartTime &&
            after.blits == before.blits + 1 && static_cast<const uint8_t*>(buffer.contents)[0] == 0x12,
            "standalone blit did not expose retired GPU times");
}

void computeFixture(id<MTLDevice> device, id<MTLLibrary> shaders, NSString* entry, NSUInteger threads)
{
    NSError* error = nil;
    auto pipeline = [device newComputePipelineStateWithFunction:[shaders newFunctionWithName:entry] error:&error];
    require(pipeline != nil, error.localizedDescription.UTF8String ?: "create compute fixture pipeline");
    auto buffer = [device newBufferWithLength:16 options:shared];
    auto command = [[device newCommandQueue] commandBuffer];
    auto encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:buffer offset:0 atIndex:0];
    [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
    [encoder endEncoding];
    finish(command);
    require(readStats().dispatches == 1, "compute fixture did not retire one dispatch");
}

// Model repeated buffer-only traversal dispatches. Check both binding identity
// and changing ranges. Report encoding cost separately from fence retirement.
void bindingReuseCase(id<MTLDevice> device, bool useHeap)
{
    NSError* error = nil;
    auto shaders = [device newLibraryWithSource:@"#include <metal_stdlib>\n"
        "kernel void gather(device const uint* a [[buffer(0)]], device const uint* b [[buffer(1)]],"
        " device const uint* c [[buffer(2)]], device const uint* d [[buffer(3)]],"
        " device uint* dst [[buffer(4)]], uint i [[thread_position_in_grid]])"
        " { dst[i] = a[i] + b[i] + c[i] + d[i]; }" options:nil error:&error];
    require(shaders, error.localizedDescription.UTF8String ?: "compile gather shader");
    auto pipeline = [device newComputePipelineStateWithFunction:[shaders newFunctionWithName:@"gather"] error:&error];
    require(pipeline, error.localizedDescription.UTF8String ?: "create gather pipeline");
    auto queue = [device newCommandQueue];
    const auto before = readStats();
    id<MTLHeap> heap = nil;
    if (useHeap) {
        auto desc = [MTLHeapDescriptor new];
        desc.storageMode = MTLStorageModeShared;
        desc.size = 4096;
        heap = [device newHeapWithDescriptor:desc];
        require(heap, "gather heap");
    }
    std::array<id<MTLBuffer>, 5> buffers;
    for (unsigned i = 0; i < buffers.size(); ++i) {
        buffers[i] = heap ? [heap newBufferWithLength:512 options:shared]
                          : [device newBufferWithLength:512 options:shared];
        require(buffers[i], "gather buffer");
        auto* words = static_cast<unsigned*>(buffers[i].contents);
        words[0] = 2 * i;
        words[64] = 2 * i + 1;
    }
    const auto allocated = readStats();
    require(allocated.boImports == before.boImports &&
            allocated.boMaps - before.boMaps == (useHeap ? 1 : buffers.size()), "gather backing maps");
    static unsigned seen;
    auto callback = symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion");
    callback(+[](const detail::MockDispatch& work) {
        unsigned offset = seen++ % 2;
        for (unsigned i = 0; i < 5; ++i) {
            const auto bytes = work.arguments[i].bytes;
            require(bytes.size() == 512 - 256 * offset, "cached binding extent");
            unsigned word;
            std::memcpy(&word, bytes.data(), sizeof(word));
            require(word == 2 * i + offset, "cached binding address");
        }
    });
    constexpr unsigned count = 1024;
    DirectHostStats warm;
    std::array<uint64_t, 11> elapsed;
    for (unsigned iteration = 0; iteration <= elapsed.size(); ++iteration) {
        @autoreleasepool {
            auto commands = [queue commandBuffer];
            auto encoder = [commands computeCommandEncoder];
            [encoder setComputePipelineState:pipeline];
            for (unsigned slot = 0; slot < buffers.size(); ++slot)
                [encoder setBuffer:buffers[slot] offset:0 atIndex:slot];
            const auto start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            for (unsigned i = 0; i < count; ++i) {
                for (unsigned slot = 0; slot < buffers.size(); ++slot)
                    [encoder setBufferOffset:(i % 2) * 256 atIndex:slot];
                [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            }
            if (iteration)
                elapsed[iteration - 1] = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start;
            [encoder endEncoding];
            finish(commands);
        }
        if (!iteration)
            warm = readStats();
    }
    callback(nullptr);
    const auto done = readStats();
    require(done.boMaps == warm.boMaps && done.boImports == before.boImports, "gather remapped live buffers");
    require(seen == (elapsed.size() + 1) * count, "missing gather dispatch");
    std::sort(elapsed.begin(), elapsed.end());
    printf("Five buffers, %u dispatches, median host encoding %.1f ns/dispatch\n",
           seen, double(elapsed[elapsed.size() / 2]) / count);
}

void sourceCase(id<MTLDevice> device)
{
    NSError* error = nil;
    auto shaders = [device newLibraryWithSource:@"#include <metal_stdlib>\n"
        "kernel void testSource(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = i; }"
        options:nil error:&error];
    require(shaders != nil, error.localizedDescription.UTF8String ?: "compile Metal source");
    computeFixture(device, shaders, @"testSource", 4);
    puts("Metal source compiled to AIR and retired through Direct compute");
}

void subgroupBudgetCase(id<MTLDevice> device)
{
    NSError* error = nil;
    auto library = [device newLibraryWithSource:@"#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "kernel void subgroupBudget(device uint* out [[buffer(0)]], threadgroup uint* scratch [[threadgroup(0)]],"
        "    uint lane [[thread_index_in_threadgroup]], uint2 pos [[thread_position_in_grid]]) {"
        "    scratch[lane] = pos.x + pos.y;"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);"
        "    out[pos.y * 32 + pos.x] = simd_shuffle(scratch[lane], ushort(0));"
        "}" options:nil error:&error];
    require(library != nil, error.localizedDescription.UTF8String ?: "compile subgroup fixture");
    auto descriptor = [MTLComputePipelineDescriptor new];
    descriptor.computeFunction = [library newFunctionWithName:@"subgroupBudget"];
    descriptor.maxTotalThreadsPerThreadgroup = 256;
    auto pipeline = [device newComputePipelineStateWithDescriptor:descriptor options:0 reflection:nil error:&error];
    require(pipeline != nil, error.localizedDescription.UTF8String ?: "create subgroup pipeline");
    const auto staticBytes = pipeline.staticThreadgroupMemoryLength;
    const auto memoryLimit = device.maxThreadgroupMemoryLength;
    require(pipeline.maxTotalThreadsPerThreadgroup == 256 && staticBytes > 0 && staticBytes < memoryLimit,
            "compiler did not report the capped pipeline's subgroup emulation memory");

    auto output = [device newBufferWithLength:256 * sizeof(uint32_t) options:shared];
    auto queue = [device newCommandQueue];
    auto command = [queue commandBuffer];
    auto encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:output offset:0 atIndex:0];
    [encoder setThreadgroupMemoryLength:memoryLimit atIndex:0];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    [encoder setThreadgroupMemoryLength:(memoryLimit - staticBytes) & ~NSUInteger(15) atIndex:0];
    [encoder dispatchThreads:MTLSizeMake(31, 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    [encoder endEncoding];
    const auto before = readStats();
    finish(command);
    require(readStats().dispatches == before.dispatches + 2, "full and partial subgroup dispatches did not retire");
    printf("Subgroup pipeline reports %zu static bytes and a 256-thread cap. Full and partial groups retired.\n",
           size_t(staticBytes));
}

void renderArgumentCase(id<MTLDevice> device, id<MTLLibrary> shaders)
{
    auto* desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = [shaders newFunctionWithName:@"quad_vs"];
    desc.fragmentFunction = [shaders newFunctionWithName:@"indirect_fs"];
    desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    auto* vertex = [MTLVertexDescriptor new];
    vertex.attributes[0].format = MTLVertexFormatFloat4;
    vertex.attributes[3].format = MTLVertexFormatFloat2;
    vertex.attributes[3].offset = 16;
    vertex.layouts[0].stride = sizeof(Vertex);
    desc.vertexDescriptor = vertex;
    NSError* error = nil;
    auto pipeline = [device newRenderPipelineStateWithDescriptor:desc error:&error];
    require(pipeline && pipeline.gpuResourceID._impl, error.localizedDescription.UTF8String ?: "compile indirect_fs");
    auto* spec = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                 width:64 height:32 mipmapped:NO];
    spec.usage = MTLTextureUsageRenderTarget;
    spec.storageMode = MTLStorageModePrivate;
    auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = [device newTextureWithDescriptor:spec];
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    spec.usage = MTLTextureUsageShaderRead;
    spec.storageMode = MTLStorageModeShared;
    auto texture = [device newTextureWithDescriptor:spec];
    auto* state = [MTLSamplerDescriptor new];
    state.supportArgumentBuffers = YES;
    id<MTLSamplerState> __attribute__((objc_precise_lifetime)) sampler = [device newSamplerStateWithDescriptor:state];
    auto args = [desc.fragmentFunction newArgumentEncoderWithBufferIndex:4];
    require(args.encodedLength == 24 && texture && sampler, "fragment argument layout");
    auto data = [device newBufferWithLength:args.encodedLength options:shared];
    [args setArgumentBuffer:data offset:0];
    [args setTexture:texture atIndex:0];
    [args setSamplerState:sampler atIndex:1];
    auto* gain = static_cast<float*>([args constantDataAtIndex:2]);
    require(gain, "inline fragment constant");
    *gain = 1;
    auto command = [[device newCommandQueue] commandBuffer];
    auto encoder = [command renderCommandEncoderWithDescriptor:pass];
    [encoder setRenderPipelineState:pipeline];
    [encoder setVertexBuffer:[device newBufferWithBytes:vertices.data() length:sizeof(vertices) options:shared]
                       offset:0 atIndex:0];
    const std::array<float,4> offset{};
    [encoder setVertexBytes:offset.data() length:sizeof(offset) atIndex:1];
    [encoder setFragmentBuffer:data offset:0 atIndex:4];
    [encoder useResource:texture usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [encoder endEncoding];
    finish(command);
    require(readStats().retired, "fragment argument draw was not submitted");
    desc.fragmentFunction = [shaders newFunctionWithName:@"pointer_fs"];
    auto pointerPipeline = [device newRenderPipelineStateWithDescriptor:desc error:&error];
    require(pointerPipeline, error.localizedDescription.UTF8String ?: "compile pointer_fs");
    auto colors = [device newBufferWithLength:32 options:shared];
    auto pointer = [device newBufferWithLength:8 options:shared];
    *static_cast<uint64_t*>(pointer.contents) = colors.gpuAddress;
    auto draw = [[device newCommandQueue] commandBuffer];
    auto indirect = [draw renderCommandEncoderWithDescriptor:pass];
    [indirect setRenderPipelineState:pointerPipeline];
    [indirect setVertexBuffer:[device newBufferWithBytes:vertices.data() length:sizeof(vertices) options:shared]
                         offset:0 atIndex:0];
    [indirect setVertexBytes:offset.data() length:sizeof(offset) atIndex:1];
    [indirect setFragmentBuffer:pointer offset:0 atIndex:4];
    [indirect useResource:colors usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
    [indirect drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [indirect endEncoding];
    finish(draw);
    require(readStats().retired >= 2, "fragment buffer-pointer draw was not submitted");

    // Unaligned linear IOSurface (17x5 BGRA8, bytesPerRow=80: needs_linear_repack()) bound
    // via a render argument buffer must stage through a 64B-aligned shadow before packing.
    {
        IOSurfaceRef repackedSurf = IOSurfaceCreate((__bridge CFDictionaryRef)@{
            (id)kIOSurfaceWidth: @17, (id)kIOSurfaceHeight: @5,
            (id)kIOSurfaceBytesPerElement: @4, (id)kIOSurfaceBytesPerRow: @80,
            (id)kIOSurfaceAllocSize: @(80 * 5), (id)kIOSurfacePixelFormat: @(uint32_t('BGRA')),
        });
        require(repackedSurf && IOSurfaceGetBytesPerRow(repackedSurf) == 80,
                "create 80-byte-pitch BGRA8 IOSurface for render argument buffer");
        IOSurfaceLock(repackedSurf, 0, nullptr);
        std::memset(IOSurfaceGetBaseAddress(repackedSurf), 0x42, 80 * 5);
        IOSurfaceUnlock(repackedSurf, 0, nullptr);
        auto* iosDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                           width:17 height:5 mipmapped:NO];
        iosDesc.usage = MTLTextureUsageShaderRead;
        auto repackedTex = [device newTextureWithDescriptor:iosDesc iosurface:repackedSurf plane:0];
        require(repackedTex != nil, "wrap 80-byte-pitch BGRA8 IOSurface");
        auto repackedArgs = [device newBufferWithLength:args.encodedLength options:shared];
        [args setArgumentBuffer:repackedArgs offset:0];
        [args setTexture:repackedTex atIndex:0];
        [args setSamplerState:sampler atIndex:1];
        auto* repackedGain = static_cast<float*>([args constantDataAtIndex:2]);
        require(repackedGain, "inline fragment constant for repacked argument texture");
        *repackedGain = 1;
        const auto retiredBefore = readStats().retired;
        auto repackedCmd = [[device newCommandQueue] commandBuffer];
        auto repackedEnc = [repackedCmd renderCommandEncoderWithDescriptor:pass];
        [repackedEnc setRenderPipelineState:pipeline];
        [repackedEnc setVertexBuffer:[device newBufferWithBytes:vertices.data() length:sizeof(vertices) options:shared]
                              offset:0 atIndex:0];
        [repackedEnc setVertexBytes:offset.data() length:sizeof(offset) atIndex:1];
        [repackedEnc setFragmentBuffer:repackedArgs offset:0 atIndex:4];
        [repackedEnc useResource:repackedTex usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
        [repackedEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [repackedEnc endEncoding];
        finish(repackedCmd);
        require(readStats().retired > retiredBefore,
                "fragment argument draw with needs_linear_repack() IOSurface did not retire");
        CFRelease(repackedSurf);
    }

    // Multiple bindings of unaligned linear IOSurfaces (needs_linear_repack()) within one
    // render encoder must deduplicate per texture and batch into a single single-IB blit submit.
    {
        auto makeUnalignedSurf = [&](unsigned w, unsigned h, unsigned bpr, uint8_t fill) -> IOSurfaceRef {
            IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)@{
                (id)kIOSurfaceWidth: @(w), (id)kIOSurfaceHeight: @(h),
                (id)kIOSurfaceBytesPerElement: @4, (id)kIOSurfaceBytesPerRow: @(bpr),
                (id)kIOSurfaceAllocSize: @(size_t(bpr) * h),
                (id)kIOSurfacePixelFormat: @(uint32_t('BGRA')),
            });
            require(surf && IOSurfaceGetBytesPerRow(surf) == bpr, "create unaligned BGRA8 IOSurface");
            IOSurfaceLock(surf, 0, nullptr);
            std::memset(IOSurfaceGetBaseAddress(surf), fill, size_t(bpr) * h);
            IOSurfaceUnlock(surf, 0, nullptr);
            return surf;
        };
        // 500x100 (bpr=2000, 200 KB: 5 IBs under per-dword CP_MEM_TO_MEM) + 250x100 (bpr=1000, 100 KB: 3 IBs).
        IOSurfaceRef surfA = makeUnalignedSurf(500, 100, 2000, 0x31);
        IOSurfaceRef surfB = makeUnalignedSurf(250, 100, 1000, 0x62);
        auto* descA = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                         width:500 height:100 mipmapped:NO];
        descA.usage = MTLTextureUsageShaderRead;
        auto* descB = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                         width:250 height:100 mipmapped:NO];
        descB.usage = MTLTextureUsageShaderRead;
        auto texA = [device newTextureWithDescriptor:descA iosurface:surfA plane:0];
        auto texB = [device newTextureWithDescriptor:descB iosurface:surfB plane:0];
        require(texA && texB, "wrap unaligned BGRA8 IOSurfaces for batching test");

        auto batchArgs = [device newBufferWithLength:args.encodedLength options:shared];
        [args setArgumentBuffer:batchArgs offset:0];
        [args setTexture:texB atIndex:0];
        [args setSamplerState:sampler atIndex:1];
        auto* batchGain = static_cast<float*>([args constantDataAtIndex:2]);
        require(batchGain, "inline fragment constant for batched repack argument texture");
        *batchGain = 1;

        const auto before = readStats();
        auto batchCmd = [[device newCommandQueue] commandBuffer];
        auto batchEnc = [batchCmd renderCommandEncoderWithDescriptor:pass];
        [batchEnc setRenderPipelineState:pipeline];
        [batchEnc setVertexBuffer:[device newBufferWithBytes:vertices.data() length:sizeof(vertices) options:shared]
                           offset:0 atIndex:0];
        [batchEnc setVertexBytes:offset.data() length:sizeof(offset) atIndex:1];
        [batchEnc setFragmentBuffer:batchArgs offset:0 atIndex:4];
        [batchEnc useResource:texB usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
        // Bind texA 3 times directly and texB directly + via argument buffer in the same pass.
        for (int i = 0; i < 3; ++i) {
            [batchEnc setFragmentTexture:texA atIndex:0];
            [batchEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
        [batchEnc setFragmentTexture:texB atIndex:0];
        [batchEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [batchEnc endEncoding];
        finish(batchCmd);
        const auto after = readStats();
        const uint64_t blitSubmits = after.blits - before.blits;
        const uint64_t renderPasses = after.renders - before.renders;
        require(blitSubmits == 1 && renderPasses == 1 && after.renderJobs - before.renderJobs == 1 &&
                after.waits - before.waits == 1 && (after.order & 0xffu) == 0x23u,
                "one deduplicated repack IB precedes its render IB in one kernel job");
        CFRelease(surfB);
        CFRelease(surfA);
    }

    // Tight A8Unorm buffer-backed texture (exact logical_end without tail row padding) bound
    // via a render argument buffer must stage through stage_a8 before descriptor packing.
    {
        constexpr unsigned w = 17, h = 5, off = 64, pitch = 64;
        constexpr size_t exactEnd = off + (h - 1) * pitch + w;
        auto pages = glyphPages();
        std::memset(pages.get(), 0x33, exactEnd);
        auto exactBuf = glyphImport(device, pages, exactEnd);
        auto* a8Desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatA8Unorm
                                                                          width:w height:h mipmapped:NO];
        a8Desc.storageMode = MTLStorageModeShared;
        a8Desc.usage = MTLTextureUsageShaderRead;
        auto tightA8 = [exactBuf newTextureWithDescriptor:a8Desc offset:off bytesPerRow:pitch];
        require(tightA8 != nil, "wrap tight A8 buffer texture for render argument buffer");
        auto a8Args = [device newBufferWithLength:args.encodedLength options:shared];
        [args setArgumentBuffer:a8Args offset:0];
        [args setTexture:tightA8 atIndex:0];
        [args setSamplerState:sampler atIndex:1];
        auto* a8Gain = static_cast<float*>([args constantDataAtIndex:2]);
        require(a8Gain, "inline fragment constant for tight A8 argument texture");
        *a8Gain = 1;
        const auto retiredBefore = readStats().retired;
        auto a8Cmd = [[device newCommandQueue] commandBuffer];
        auto a8Enc = [a8Cmd renderCommandEncoderWithDescriptor:pass];
        [a8Enc setRenderPipelineState:pipeline];
        [a8Enc setVertexBuffer:[device newBufferWithBytes:vertices.data() length:sizeof(vertices) options:shared]
                        offset:0 atIndex:0];
        [a8Enc setVertexBytes:offset.data() length:sizeof(offset) atIndex:1];
        [a8Enc setFragmentBuffer:a8Args offset:0 atIndex:4];
        [a8Enc useResource:tightA8 usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
        [a8Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [a8Enc endEncoding];
        finish(a8Cmd);
        require(readStats().retired > retiredBefore,
                "fragment argument draw with tight A8 buffer texture did not retire");
    }

    puts("Direct submitted fragment argument-buffer draws");
}

void argumentCase(id<MTLDevice> device)
{
    require(device.argumentBuffersSupport == MTLArgumentBuffersTier2, "Direct argument buffer tier");
    auto field = [](MTLDataType type, NSUInteger index, NSUInteger count = 1) {
        auto* arg = [MTLArgumentDescriptor argumentDescriptor];
        arg.dataType = type;
        arg.index = index;
        arg.arrayLength = count;
        return arg;
    };
    auto layout = [device newArgumentEncoderWithArguments:@[
        field(MTLDataTypePointer, 0, 2), field(MTLDataTypeTexture, 4),
        field(MTLDataTypeSampler, 7), field(MTLDataTypeUInt, 8)]];
    require(layout && layout.encodedLength == 40 && layout.alignment == 8, "descriptor array Metal layout");
    auto data = [device newBufferWithLength:128 options:shared];
    auto input = [device newBufferWithLength:16 options:shared];
    auto output = [device newBufferWithLength:16 options:shared];
    auto* image = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
        width:1 height:1 mipmapped:NO];
    image.storageMode = MTLStorageModeShared;
    image.usage = MTLTextureUsageShaderRead;
    auto texture = [device newTextureWithDescriptor:image];
    auto* state = [MTLSamplerDescriptor new];
    state.supportArgumentBuffers = YES;
    auto sampler = [device newSamplerStateWithDescriptor:state];
    const auto tid = texture.gpuResourceID._impl, sid = sampler.gpuResourceID._impl;
    require(tid && sid && tid != sid && input.gpuAddress && tid == texture.gpuResourceID._impl,
            "stable, distinct GPU handles");
    std::memset(data.contents, 0xcc, data.length);
    [layout setArgumentBuffer:data startOffset:8 arrayElement:1];
    const id<MTLBuffer> buffers[] = {input, output};
    const NSUInteger offsets[] = {4, 8};
    const id<MTLTexture> textures[] = {texture};
    const id<MTLSamplerState> samplers[] = {sampler};
    [layout setBuffers:buffers offsets:offsets withRange:NSMakeRange(0,2)];
    [layout setTextures:textures withRange:NSMakeRange(4,1)];
    [layout setSamplerStates:samplers withRange:NSMakeRange(7,1)];
    auto* words = static_cast<uint64_t*>(data.contents) + 6;
    require(words[0] == input.gpuAddress + 4 && words[1] == output.gpuAddress + 8 &&
            words[2] == tid && words[3] == sid && [layout constantDataAtIndex:8] == words + 4 &&
            ![layout constantDataAtIndex:3] && words[-1] == 0xccccccccccccccccULL, "argument IDs and offsets");
    [layout setTexture:nil atIndex:4];
    require(!words[2], "nil must clear the resource ID");
    [layout setArgumentBuffer:data startOffset:16 arrayElement:NSUIntegerMax];
    require(![layout constantDataAtIndex:8], "array offset overflow");

    NSError* error = nil;
    auto library = [device newLibraryWithSource:@R"msl(
        #include <metal_stdlib>
        using namespace metal;
        struct Args {
            device const float* p [[id(0)]];
            texture2d<float> t [[id(1)]];
            sampler s [[id(2)]];
        };
        struct Outer { constant Args* child [[id(4)]]; };
        kernel void nested(constant Outer& a [[buffer(0)]], device float* out [[buffer(1)]]) {
            out[0] = a.child->p[0];
        }
        kernel void indirectArgs(constant Args& a [[buffer(0)]], device float* out [[buffer(1)]]) {
            out[0] = a.p[0] + a.t.sample(a.s, float2(0.5f)).x;
        }
        kernel void directArgs(device const float* p [[buffer(0)]], device float* out [[buffer(1)]],
                               texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {
            out[0] = p[0] + t.sample(s, float2(0.5f)).x;
        }
    )msl" options:nil error:&error];
    require(library, error.localizedDescription.UTF8String ?: "compile argument buffer MSL");
    auto parent = [[library newFunctionWithName:@"nested"] newArgumentEncoderWithBufferIndex:0];
    auto child = [parent newArgumentEncoderForBufferAtIndex:4];
    require(parent.encodedLength == 8 && child.encodedLength == 24 && child.alignment == 8,
            "nested argument-buffer layout");
    auto function = [library newFunctionWithName:@"indirectArgs"];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    MTLArgument* argument = nil;
    auto encoder = [function newArgumentEncoderWithBufferIndex:0 reflection:&argument];
    auto reflected = [device newArgumentEncoderWithBufferBinding:(id<MTLBufferBinding>)argument];
#pragma clang diagnostic pop
    require(encoder.encodedLength == 24 && encoder.alignment == 8 &&
            reflected.encodedLength == encoder.encodedLength, "reflected argument layout");
    MTLSamplerDescriptor* indirectState = [state copy];
    indirectState.mipFilter = MTLSamplerMipFilterNearest;
    indirectState.minFilter = MTLSamplerMinMagFilterLinear;
    indirectState.magFilter = MTLSamplerMinMagFilter(2); // Translator's Metal cubic value.
    indirectState.sAddressMode = MTLSamplerAddressModeRepeat;
    indirectState.tAddressMode = MTLSamplerAddressModeMirrorRepeat;
    indirectState.rAddressMode = MTLSamplerAddressModeClampToBorderColor;
    indirectState.borderColor = MTLSamplerBorderColorOpaqueWhite;
    indirectState.compareFunction = MTLCompareFunctionGreaterEqual;
    indirectState.maxAnisotropy = 16;
    indirectState.lodMinClamp = 2.5f;
    indirectState.lodMaxClamp = 9.515625f;
    if (@available(macOS 26.0, iOS 26.0, *))
        indirectState.reductionMode = MTLSamplerReductionModeMaximum;
    __attribute__((objc_precise_lifetime)) id<MTLSamplerState> indirectSampler =
        [device newSamplerStateWithDescriptor:indirectState];
    const auto indirectSamplerID = indirectSampler.gpuResourceID._impl;
    require(indirectSamplerID && indirectSamplerID != sid, "non-default argument sampler ID");
    [encoder setArgumentBuffer:data offset:0];
    [encoder setBuffer:input offset:4 atIndex:0];
    [encoder setTexture:texture atIndex:1];
    [encoder setSamplerState:indirectSampler atIndex:2];
    const uint64_t cpu[] = {input.gpuAddress + 4, tid, indirectSamplerID};
    require(!std::memcmp(data.contents, cpu, sizeof(cpu)), "CPU and encoder argument ABI");
    std::memcpy(static_cast<std::byte*>(data.contents) + 32, cpu, sizeof(cpu));
    const float pixel = 6.5f;
    [texture replaceRegion:MTLRegionMake2D(0,0,1,1) mipmapLevel:0 withBytes:&pixel bytesPerRow:4];
    static_cast<float*>(input.contents)[1] = 4.25f;
    auto callback = symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion");
    // The mock models the kernel using only decoded PM4 memory and descriptor
    // state. A missing ID, stale descriptor, or absent resident cannot pass.
    callback(+[](const detail::MockDispatch& d) {
        const auto arg = d.arguments[0].bytes;
        auto out = d.arguments[1].bytes;
        require(out.size() >= 4 && !d.images.empty() && !d.samplers.empty(), "missing compute resources");
        float value, texel;
        size_t imageIndex = 0;
        if (d.lookups[0].empty()) {
            require(arg.size() >= 4, "direct source bytes");
            std::memcpy(&value, arg.data(), 4);
        } else {
            require(arg.size() >= 24, "indirect source bytes");
            uint64_t ids[3];
            std::memcpy(ids, arg.data(), sizeof(ids));
            uint32_t word = 0;
            auto lookup = [&](unsigned table, uint64_t id) -> size_t {
                const auto rows = d.lookups[table];
                for (size_t i = 4; i < rows.size(); i += 4)
                    if ((rows[i] | uint64_t(rows[i+1]) << 32) == id) {
                        if (table == 1)
                            word = rows[i+3];
                        return rows[i+2];
                    }
                throw std::runtime_error("missing argument resource ID");
            };
            imageIndex = lookup(0, ids[1]);
            require(imageIndex < d.images.size() && lookup(1, ids[2]) < d.samplers.size(), "heap element");
            require((word & 1) == 0, "sampler row normalized coordinates");
            require(((word >> 1) & 3) == 1, "sampler row linear min and cubic mag filters");
            require(((word >> 3) & 3) == 1, "sampler row nearest mip filter");
            require(((word >> 5) & 7) == 2 && ((word >> 8) & 7) == 3, "sampler row s and t address modes");
            require(((word >> 11) & 7) == 5, "sampler row clamp to border r");
            require(((word >> 14) & 3) == 2, "sampler row opaque white border");
            require(((word >> 16) & 7) == 6, "sampler row greater-equal compare");
            if (@available(macOS 26.0, iOS 26.0, *))
                require(((word >> 19) & 3) == 2, "sampler row maximum reduction");
            require(((word >> 21) & 1) == 1, "sampler row maximum anisotropy");
            require(((word >> 22) & 15) == 2 && ((word >> 26) & 15) == 5, "sampler row min and max LOD");
            require((word >> 30) == 1, "sampler row cubic and reserved bits");
            auto found = std::ranges::find_if(d.residents, [&](const auto& r) {
                return ids[0] >= r.address && r.bytes.size() >= 4 && ids[0]-r.address <= r.bytes.size()-4;
            });
            require(found != d.residents.end(), "indirect address not resident");
            std::memcpy(&value, found->bytes.data() + (ids[0]-found->address), 4);
        }
        std::memcpy(&texel, d.images.at(imageIndex).bytes.data(), 4);
        value += texel;
        std::memcpy(out.data(), &value, 4);
    });
    auto command = [[device newCommandQueue] commandBuffer];
    auto compute = [command computeCommandEncoder];
    for (unsigned i = 0; i < 3; ++i) {
        auto pipeline = [device newComputePipelineStateWithFunction:
            i ? function : [library newFunctionWithName:@"directArgs"] error:&error];
        require(pipeline && pipeline.gpuResourceID._impl, error.localizedDescription.UTF8String ?: "argument pipeline");
        [compute setComputePipelineState:pipeline];
        if (!i) {
            [compute setBuffer:input offset:4 atIndex:0];
            [compute setTexture:texture atIndex:0];
            [compute setSamplerState:sampler atIndex:0];
        } else {
            [compute setTexture:nil atIndex:0];
            [compute setSamplerState:nil atIndex:0];
            [compute setBuffer:data offset:(i-1)*32 atIndex:0];
            [compute useResource:input usage:MTLResourceUsageRead];
            [compute useResource:texture usage:MTLResourceUsageRead];
        }
        [compute setBuffer:output offset:i*4 atIndex:1];
        [compute dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
    }
    auto* heapSpec = [MTLHeapDescriptor new];
    heapSpec.storageMode = MTLStorageModeShared;
    heapSpec.size = 8192;
    auto heap = [device newHeapWithDescriptor:heapSpec];
    auto fromHeap = [heap newBufferWithLength:16 options:shared];
    require(fromHeap && fromHeap.gpuAddress, "heap argument pointee");
    *static_cast<float*>(fromHeap.contents) = 1.5f;
    const uint64_t heapArgs[] = {fromHeap.gpuAddress, tid, indirectSamplerID};
    std::memcpy(static_cast<std::byte*>(data.contents) + 64, heapArgs, sizeof(heapArgs));
    [compute useHeap:heap];
    [compute setBuffer:data offset:64 atIndex:0];
    [compute setBuffer:output offset:12 atIndex:1];
    [compute dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
    [compute endEncoding];
    finish(command);
    callback(nullptr);
    auto* result = static_cast<float*>(output.contents);
    require(result[0] == 10.75f && result[0] == result[1] && result[0] == result[2],
            "direct, encoded and CPU-written arguments differ");
    require(result[3] == 8.f, "useHeap must retain the indirect pointer range");
    puts("Direct descriptor, nested, reflected and tier-2 argument buffers agree");
}

void dynamicLibraryCase(id<MTLDevice> device)
{
    require(device.supportsDynamicLibraries, "Direct dynamic libraries");
    NSError* error = nil;
    auto* options = [MTLCompileOptions new];
    options.libraryType = MTLLibraryTypeDynamic;
    options.installName = @"@rpath/DirectMath.metallib";
    auto module = [device newLibraryWithSource:@"#include <metal_stdlib>\nuint dynadd(uint x) { return x + 11; }"
                                       options:options error:&error];
    require(module && module.type == MTLLibraryTypeDynamic && [module.installName isEqual:options.installName],
            error.localizedDescription.UTF8String ?: "compile dynamic AIR");
    auto library = [device newDynamicLibrary:module error:&error];
    require(library && library.device == device && [library.installName isEqual:options.installName],
            error.localizedDescription.UTF8String ?: "make dynamic library");
    auto url = [NSFileManager.defaultManager.temporaryDirectory URLByAppendingPathComponent:NSUUID.UUID.UUIDString];
    require([library serializeToURL:url error:&error], "serialize dynamic AIR");
    auto loaded = [device newDynamicLibraryWithURL:url error:&error];
    [NSFileManager.defaultManager removeItemAtURL:url error:nil];
    require(loaded && [loaded.installName isEqual:library.installName],
            error.localizedDescription.UTF8String ?: "reload dynamic library");
    NSString* source = @"#include <metal_stdlib>\nextern uint dynadd(uint);\n"
        "kernel void callAdd(device uint* out [[buffer(0)]]) { out[0] = dynadd(31); }";
    for (bool preload : {true, false}) {
        auto* caller = [MTLCompileOptions new];
        caller.allowReferencingUndefinedSymbols = preload;
        if (!preload)
            caller.libraries = @[library];
        auto compiled = [device newLibraryWithSource:source options:caller error:&error];
        require(compiled != nil, error.localizedDescription.UTF8String ?: "compile dynamic library import");
        auto* desc = [MTLComputePipelineDescriptor new];
        desc.computeFunction = [compiled newFunctionWithName:@"callAdd"];
        if (preload) {
            auto missing = [device newComputePipelineStateWithDescriptor:desc options:0 reflection:nil error:&error];
            require(!missing && error.localizedDescription.length, "missing dynamic import should give an NSError");
            desc.preloadedLibraries = @[loaded];
        }
        auto pipeline = [device newComputePipelineStateWithDescriptor:desc options:0 reflection:nil error:&error];
        require(pipeline != nil, error.localizedDescription.UTF8String ?: "resolve external AIR function");
        auto output = [device newBufferWithLength:4 options:shared];
        auto command = [[device newCommandQueue] commandBuffer];
        auto encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:output offset:0 atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        [encoder endEncoding];
        finish(command);
        require(![device newDynamicLibrary:compiled error:&error] && error.localizedDescription.length,
                "an executable library has no dynamic export module");
    }
    require(readStats().dispatches == 2, "both dynamic imports must dispatch");
    puts("Direct linked dynamic AIR from preloaded and source dependencies");
}

void functionTableCase(id<MTLDevice> device)
{
    require(device.supportsFunctionPointers, "Direct compute function pointers");
    NSError* error = nil;
    auto library = [device newLibraryWithSource:@R"msl(
        #include <metal_stdlib>
        using namespace metal;
        using Unary = uint(uint);
        [[visible]] uint plus1(uint v) { return v+1; }
        [[visible]] uint times2(uint v) { return v*2; }
        [[visible]] uint square(uint v) { return v*v; }
        kernel void calls(visible_function_table<Unary> table [[buffer(0)]], device uint* out [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) { out[i] = table[i](5); }
        kernel void callsAtBufferOne(device uint* out [[buffer(0)]], visible_function_table<Unary> table [[buffer(1)]],
                                     uint i [[thread_position_in_grid]]) { out[i] = table[i](5); }
        struct Args { visible_function_table<Unary> t [[id(0)]]; };
        kernel void indirectCalls(constant Args& args [[buffer(0)]], device uint* out [[buffer(1)]],
                                  uint i [[thread_position_in_grid]]) { out[i] = args.t[i](5); }
    )msl" options:nil error:&error];
    require(library, error.localizedDescription.UTF8String ?: "compile function table MSL");
    auto plus = [library newFunctionWithName:@"plus1"];
    auto twice = [library newFunctionWithName:@"times2"];
    auto square = [library newFunctionWithName:@"square"];
    require(plus && twice && square, "visible function enumeration");
    auto* desc = [MTLComputePipelineDescriptor new];
    desc.linkedFunctions = [MTLLinkedFunctions linkedFunctions];
    desc.linkedFunctions.functions = @[plus, twice, square];
    // These selectors are supplied by Direct even with an older host deployment target.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability-new"
    auto deviceHandle = [device functionHandleWithFunction:plus];
    require(deviceHandle && deviceHandle.device == device && [deviceHandle.name isEqual:@"plus1"] &&
            deviceHandle.functionType == MTLFunctionTypeVisible && deviceHandle.gpuResourceID._impl,
            "device function handle");
#pragma clang diagnostic pop
    auto callback = symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion");
    callback(+[](const detail::MockDispatch& d) {
        std::array<uint32_t,5> words;
        if (d.lookups[2].empty()) {
            require(d.arguments[0].bytes.size() >= sizeof(words), "function table storage");
            std::memcpy(words.data(), d.arguments[0].bytes.data(), sizeof(words));
        } else {
            uint64_t id;
            require(d.arguments[0].bytes.size() >= sizeof(id), "function table resource ID");
            std::memcpy(&id, d.arguments[0].bytes.data(), sizeof(id));
            auto rows = d.lookups[2], snapshot = d.lookups[3];
            require(rows.size() == 8 && id == (rows[4] | uint64_t(rows[5]) << 32) &&
                    rows[6] == 1 && snapshot.size() == 7 && snapshot[1] == 5, "function table directory");
            std::memcpy(words.data(), snapshot.data()+2, sizeof(words));
        }
        require(words[0] == 1 && words[1] == 3 && d.arguments[1].bytes.size() >= 12, "function table ABI");
        for (unsigned i = 0; i < 3; ++i) {
            const uint32_t value = 5;
            uint32_t result;
            switch (words[i+2]) {
            case 2: result = value + 1; break;
            case 3: result = value * 2; break;
            case 4: result = value * value; break;
            default: throw std::runtime_error("invalid function switch label");
            }
            std::memcpy(d.arguments[1].bytes.data() + 4*i, &result, 4);
        }
    });
    for (bool indirect : {false, true}) {
        desc.computeFunction = [library newFunctionWithName:indirect ? @"indirectCalls" : @"calls"];
        auto pipeline = [device newComputePipelineStateWithDescriptor:desc options:0 reflection:nil error:&error];
        require(pipeline, error.localizedDescription.UTF8String ?: "link visible functions");
        auto* spec = [MTLVisibleFunctionTableDescriptor new];
        spec.functionCount = 3;
        auto table = [pipeline newVisibleFunctionTableWithDescriptor:spec];
        auto* triangles = [MTLIntersectionFunctionTableDescriptor new];
        triangles.functionCount = 2;
        auto intersection = [pipeline newIntersectionFunctionTableWithDescriptor:triangles];
        [intersection setOpaqueTriangleIntersectionFunctionWithSignature:MTLIntersectionFunctionSignatureNone
                                                               withRange:NSMakeRange(0,2)];
        require(table && intersection && table.gpuResourceID._impl && intersection.gpuResourceID._impl &&
                table.gpuResourceID._impl != intersection.gpuResourceID._impl, "distinct table IDs");
        const id<MTLFunctionHandle> handles[] = {[pipeline functionHandleWithFunction:square], deviceHandle};
        [table setFunctions:handles withRange:NSMakeRange(0,2)];
        auto storage = [(id<NAMHostFunctionTableStorage>)table storage];
        const auto* words = static_cast<const uint32_t*>(storage.contents);
        require(words && words[2] == 4 && words[3] == 2, "function table entries before replacement");
        auto nonDirect = (id<MTLFunctionHandle>)[NSObject new];
        [table setFunction:nonDirect atIndex:0];
        require(words[2] == 0 && words[3] == 2, "a non-Direct handle clears only its function slot");
        auto foreign = (id<MTLFunctionHandle>)[[deviceHandle class] new];
        [table setFunction:foreign atIndex:1];
        require(words[3] == 0, "a foreign Direct handle clears its function slot");
        [table setFunctions:handles withRange:NSMakeRange(0,2)];
        [table setFunction:nil atIndex:2];
        [table setFunction:[pipeline functionHandleWithFunction:twice] atIndex:2];
        auto output = [device newBufferWithLength:12 options:shared];
        auto command = [[device newCommandQueue] commandBuffer];
        auto encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        if (indirect) {
            auto arguments = [desc.computeFunction newArgumentEncoderWithBufferIndex:0];
            require(arguments.encodedLength == 8, "indirect function table layout");
            auto data = [device newBufferWithLength:8 options:shared];
            [arguments setArgumentBuffer:data offset:0];
            [arguments setVisibleFunctionTable:table atIndex:0];
            require(*static_cast<uint64_t*>(data.contents) == table.gpuResourceID._impl, "encoded table ID");
            [encoder setBuffer:data offset:0 atIndex:0];
            [encoder useResource:table usage:MTLResourceUsageRead];
        } else {
            const id<MTLVisibleFunctionTable> tables[] = {table};
            [encoder setVisibleFunctionTables:tables withBufferRange:NSMakeRange(0,1)];
        }
        [encoder setBuffer:output offset:0 atIndex:1];
        [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(3,1,1)];
        [encoder endEncoding];
        finish(command);
        const uint32_t expected[] = {25, 6, 10};
        require(!std::memcmp(output.contents, expected, sizeof(expected)), "reordered function table dispatch");
    }

    desc.computeFunction = [library newFunctionWithName:@"callsAtBufferOne"];
    desc.linkedFunctions.functions = @[plus, twice];
    auto pipeline = [device newComputePipelineStateWithDescriptor:desc options:0 reflection:nil error:&error];
    require(pipeline, error.localizedDescription.UTF8String ?: "link the two-entry compute table");
    auto* spec = [MTLVisibleFunctionTableDescriptor new];
    spec.functionCount = 2;
    auto table = [pipeline newVisibleFunctionTableWithDescriptor:spec];
    auto timesTwo = [pipeline functionHandleWithFunction:twice];
    auto plusOne = [pipeline functionHandleWithFunction:plus];
    require(table && timesTwo && plusOne, "two-entry table and linked handles");
    [table setFunction:timesTwo atIndex:0];
    [table setFunction:plusOne atIndex:1];

    callback(+[](const detail::MockDispatch& d) {
        std::array<uint32_t, 4> words;
        std::array<uint32_t, 2> results;
        auto output = d.arguments[0].bytes;
        auto table = d.arguments[1].bytes;
        require(table.size() == sizeof(words) && output.size() == sizeof(results), "two-entry compute table binding");
        std::memcpy(words.data(), table.data(), sizeof(words));
        require(words[0] == 1 && words[1] == results.size(), "two-entry compute table header");
        for (size_t i = 0; i < results.size(); ++i) {
            switch (words[2+i]) {
            case 2: results[i] = 5 + 1; break;
            case 3: results[i] = 5 * 2; break;
            default: throw std::runtime_error("invalid two-entry compute function word");
            }
        }
        std::memcpy(output.data(), results.data(), sizeof(results));
    });
    const uint32_t expected[] = {10, 6};
    auto output = [device newBufferWithLength:sizeof(expected) options:shared];
    auto command = [[device newCommandQueue] commandBuffer];
    auto encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:output offset:0 atIndex:0];
    [encoder setVisibleFunctionTable:table atBufferIndex:1];
    [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(2,1,1)];
    [encoder endEncoding];
    finish(command);
    require(!std::memcmp(output.contents, expected, sizeof(expected)), "singular visible-function-table compute binding");
    callback(nullptr);
    auto missing = [device newLibraryWithSource:@"#include <metal_stdlib>\n"
        "[[visible]] uint absent(uint); kernel void unresolved(device uint* p) { *p = absent(*p); }"
        options:nil error:&error];
    require(missing, "compile unresolved caller");
    error = nil;
    auto invalid = [device newComputePipelineStateWithFunction:[missing newFunctionWithName:@"unresolved"] error:&error];
    require(!invalid && error.localizedDescription.length, "missing linked function must return an NSError");
    puts("Direct dispatches linked functions through singular, ranged and indirect table bindings");
}

void linkedCase(id<MTLDevice> device)
{
    NSError* error = nil;
    auto entry = [device newLibraryWithSource:@"#include <metal_stdlib>\n"
        "[[visible]] uint transform(uint x);\n"
        "kernel void linked_entry(device uint* out [[buffer(0)]], uint lane [[thread_position_in_grid]]) {"
        " out[lane] = transform(lane); }" options:nil error:&error];
    require(entry != nil, error.localizedDescription.UTF8String ?: "compile the linked entry");
    auto library = [device newLibraryWithSource:@"#include <metal_stdlib>\n"
        "constant uint addend [[function_constant(0)]];\n"
        "[[visible]] uint add(uint x) { return x + addend; }" options:nil error:&error];
    require(library != nil, error.localizedDescription.UTF8String ?: "compile the visible function");
    auto* functionDescriptor = [MTLFunctionDescriptor functionDescriptor];
    functionDescriptor.name = @"add";
    functionDescriptor.specializedName = @"transform";
    functionDescriptor.constantValues = [MTLFunctionConstantValues new];
    uint32_t value = 7;
    [functionDescriptor.constantValues setConstantValue:&value type:MTLDataTypeUInt atIndex:0];
    auto function = [library newFunctionWithDescriptor:functionDescriptor error:&error];
    require(function && function.functionType == MTLFunctionTypeVisible,
            error.localizedDescription.UTF8String ?: "make the specialized visible function");
    for (BOOL privateLink : {NO, YES}) {
        auto* descriptor = [MTLComputePipelineDescriptor new];
        descriptor.computeFunction = [entry newFunctionWithName:@"linked_entry"];
        descriptor.linkedFunctions = [MTLLinkedFunctions linkedFunctions];
        if (privateLink)
            descriptor.linkedFunctions.privateFunctions = @[function];
        else
            descriptor.linkedFunctions.functions = @[function];
        auto pipeline = [device newComputePipelineStateWithDescriptor:descriptor options:0 reflection:nil error:&error];
        require(pipeline != nil, error.localizedDescription.UTF8String ?: "create linked compute pipeline");
        auto output = [device newBufferWithLength:16 options:shared];
        auto command = [[device newCommandQueue] commandBuffer];
        auto encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:output offset:0 atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(4,1,1)];
        [encoder endEncoding];
        finish(command);
    }
    require(readStats().dispatches == 2, "Direct did not submit both linked pipeline variants");
    puts("Direct compiled and dispatched public and private links to specialized AIR in separate libraries");
}

id<MTLIndirectCommandBuffer> computeICB(id<MTLDevice> device, NSUInteger count, bool inherit = false)
{
    auto* desc = [MTLIndirectCommandBufferDescriptor new];
    desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatch | MTLIndirectCommandTypeConcurrentDispatchThreads;
    desc.inheritPipelineState = desc.inheritBuffers = inherit;
    desc.maxKernelBufferBindCount = inherit ? 0 : 2;
    desc.maxKernelThreadgroupMemoryBindCount = 2;
    auto icb = [device newIndirectCommandBufferWithDescriptor:desc maxCommandCount:count options:shared];
    desc.inheritPipelineState = desc.inheritBuffers = !inherit;
    desc.maxKernelBufferBindCount = 0;
    icb.label = @"compute ICB";
    require(icb && icb.size == count && icb.allocatedSize && icb.gpuResourceID._impl &&
            [icb.label isEqual:@"compute ICB"] && icb.device == device && !icb.heap && !icb.heapOffset &&
            !icb.isAliasable && icb.resourceOptions == shared && icb.storageMode == MTLStorageModeShared &&
            icb.cpuCacheMode == MTLCPUCacheModeDefaultCache && icb.hazardTrackingMode == MTLHazardTrackingModeTracked &&
            [icb setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateNonVolatile, "Direct ICB resource");
    return icb;
}

void icbStreamCase(id<MTLDevice> device, id<MTLLibrary> shaders, std::string_view scenario)
{
    // The direct and indirect controls use identical allocation order in fresh
    // processes so even IOVAs and fence values in the captured IBs must match.
    auto icb = computeICB(device, 6);
    auto commands = [[device newCommandQueue] commandBuffer];
    auto encoder = [commands computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    const bool direct = scenario == "icb-direct", barrier = scenario == "icb-barrier";
    NSString* names[] = {@"gb_fluid", @"gb_face_tracking", @"gb_horizon_scores", @"gb_super_resolution"};
    const NSUInteger lanes[] = {32, 128, 64, 128};
    id<MTLComputePipelineState> states[4];
    id<MTLBuffer> input[4], output[4];
    for (unsigned i = 0; i < 4; ++i) {
        auto* desc = [MTLComputePipelineDescriptor new];
        desc.supportIndirectCommandBuffers = YES;
        desc.computeFunction = [shaders newFunctionWithName:names[i]];
        states[i] = [device newComputePipelineStateWithDescriptor:desc options:0 reflection:nil error:nil];
        input[i] = [device newBufferWithLength:4096 options:shared];
        output[i] = [device newBufferWithLength:4096 options:shared];
        require(states[i].supportIndirectCommandBuffers && input[i] && output[i], "ICB dispatch fixtures");
    }
    auto encode = [&](unsigned i, NSUInteger index) {
        auto command = [icb indirectComputeCommandAtIndex:index];
        require(command != nil, "ICB compute command");
        const auto local = MTLSizeMake(lanes[i], 1, 1);
        const auto grid = MTLSizeMake((i & 1) ? lanes[i] : 1, 1, 1);
        if (direct) {
            [encoder setComputePipelineState:states[i]];
            [encoder setBuffer:input[i] offset:16 * i atIndex:0];
            [encoder setBuffer:output[i] offset:32 * i atIndex:1];
            [encoder setThreadgroupMemoryLength:i == 2 ? 1024 : i == 3 ? 2048 : 0 atIndex:0];
            [encoder setThreadgroupMemoryLength:i == 2 ? 2048 : 0 atIndex:1];
            if (i & 1) [encoder dispatchThreads:grid threadsPerThreadgroup:local];
            else [encoder dispatchThreadgroups:grid threadsPerThreadgroup:local];
        } else {
            [command reset];
            [command setComputePipelineState:states[i]];
            [command setStageInRegion:MTLRegionMake1D(0, lanes[i])];
            [command setImageblockWidth:1 height:1];
            [command setKernelBuffer:input[i] offset:16 * i atIndex:0];
            [command setKernelBuffer:output[i] offset:32 * i atIndex:1];
            if (i == 2) {
                [command setThreadgroupMemoryLength:1024 atIndex:0];
                [command setThreadgroupMemoryLength:2048 atIndex:1];
                [command setBarrier];
                if (!barrier)
                    [command clearBarrier];
            }
            if (i == 3)
                [command setThreadgroupMemoryLength:2048 atIndex:0];
            if (i & 1) [command concurrentDispatchThreads:grid threadsPerThreadgroup:local];
            else [command concurrentDispatchThreadgroups:grid threadsPerThreadgroup:local];
        }
    };
    if (!direct) {
        encode(0, 0);
        encode(0, 5);
    }
    for (unsigned i = 0; i < 4; ++i)
        encode(!direct && i == 3 ? 0 : i, i + 1);
    if (!direct)
        [encoder executeCommandsInBuffer:icb withRange:NSMakeRange(1, 4)];
    [encoder endEncoding];
    if (!direct)
        encode(3, 4); // CPU edit after execute and endEncoding must reach the worker.
    auto capture = symbol<decltype(&piano_phase3_host_record_stream)>("piano_phase3_host_record_stream");
    auto read = symbol<decltype(&piano_phase3_host_command_stream)>("piano_phase3_host_command_stream");
    capture(true);
    finish(commands);
    const auto events = readFenceEvents();
    require(readStats().dispatches == 4 && events.size() == (barrier ? 4 : 2), "ICB dispatch or drain count");
    for (size_t i = 0; i < events.size(); i += 2)
        require(!events[i].isWait && events[i].ibBytes && events[i + 1].isWait &&
                events[i].fence == events[i + 1].fence && !events[i + 1].inFlightAfter,
                "ICB barrier did not drain before the next submission");
    std::vector<uint8_t> stream(read(nullptr, 0));
    require(!stream.empty() && read(stream.data(), stream.size()) == stream.size(), "capture ICB stream");
    capture(false);
    if (const char* path = std::getenv("PIANO_PHASE3_HOST_STREAM_OUT")) {
        FILE* file = fopen(path, "wb");
        require(file && fwrite(stream.data(), 1, stream.size(), file) == stream.size() && !fclose(file),
                "save ICB command stream");
    }
    printf("ICB stream bytes=%zu hash=%016llx waits=%u\n", stream.size(),
           (unsigned long long)fnv1aHost(stream.data(), stream.size()), readStats().waits);
}

// Unbound texture and sampler slots read as Metal does: zeros and the default sampler. GB7.1 Path
// Tracer times its `miss` kernel from CPU-encoded ICBs with no encoder texture (texture(0) unbound);
// failing the command buffer there zeroed the workload.
void unboundBindingsCase(id<MTLDevice> device)
{
    NSError* error = nil;
    auto shaders = [device newLibraryWithSource:@"#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "kernel void unboundSky(texture2d<uint, access::sample> sky, device uint4* out [[buffer(0)]]) {"
        "    constexpr sampler s(coord::normalized, address::repeat, filter::linear);"
        "    out[0] = sky.sample(s, float2(0.25, 0.75));"
        "}\n"
        "kernel void unboundSampler(texture2d<float> image [[texture(0)]], sampler s [[sampler(0)]],"
        " device float4* out [[buffer(0)]]) {"
        "    out[0] = image.sample(s, float2(0.5));"
        "}" options:nil error:&error];
    require(shaders, error.localizedDescription.UTF8String ?: "compile the unbound-binding fixtures");
    auto* desc = [MTLComputePipelineDescriptor new];
    desc.supportIndirectCommandBuffers = YES;
    desc.computeFunction = [shaders newFunctionWithName:@"unboundSky"];
    auto sky = [device newComputePipelineStateWithDescriptor:desc options:0 reflection:nil error:&error];
    auto sampled = [device newComputePipelineStateWithFunction:[shaders newFunctionWithName:@"unboundSampler"] error:&error];
    auto result = [device newBufferWithLength:64 options:shared];
    auto* imageDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                  width:4 height:4 mipmapped:NO];
    imageDesc.storageMode = MTLStorageModeShared;
    auto image = [device newTextureWithDescriptor:imageDesc];
    require(sky && sampled && result && image, "unbound-binding pipelines");
    // Metal reports the descriptor's ICB request. GB7.1 dispatches a pipeline that reads NO directly
    // (with its textures bound) and only puts the YES ones into ICBs.
    require(sky.supportIndirectCommandBuffers && !sampled.supportIndirectCommandBuffers,
            "a compute pipeline reports the descriptor's supportIndirectCommandBuffers");

    static unsigned zeroImages, images, dispatches;
    auto callback = symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion");
    callback(+[](const detail::MockDispatch& dispatch) {
        ++dispatches;
        images += unsigned(dispatch.images.size());
        for (const auto& image : dispatch.images)
            zeroImages += image.width == 1 && image.height == 1 && !image.bytes.empty() &&
                std::all_of(image.bytes.begin(), image.bytes.end(), [](std::byte b) { return b == std::byte{0}; });
    });
    const auto one = MTLSizeMake(1, 1, 1);
    auto queue = [device newCommandQueue];

    // A direct dispatch with texture(0) never set.
    zeroImages = images = dispatches = 0;
    auto cb = [queue commandBuffer];
    auto encoder = [cb computeCommandEncoder];
    [encoder setComputePipelineState:sky];
    [encoder setBuffer:result offset:0 atIndex:0];
    [encoder dispatchThreadgroups:one threadsPerThreadgroup:one];
    [encoder endEncoding];
    finish(cb);
    require(dispatches == 1 && images == 1 && zeroImages == 1, "an unbound direct texture reads a zero 1x1 image");

    // The GB shape: the kernel replayed from a CPU-encoded ICB, the encoder binds no texture.
    auto icb = computeICB(device, 5, true);
    for (NSUInteger i = 0; i < icb.size; ++i)
        [[icb indirectComputeCommandAtIndex:i] concurrentDispatchThreadgroups:one threadsPerThreadgroup:one];
    zeroImages = images = dispatches = 0;
    cb = [queue commandBuffer];
    encoder = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    [encoder setComputePipelineState:sky];
    [encoder setBuffer:result offset:0 atIndex:0];
    [encoder useResource:result usage:MTLResourceUsageWrite];
    [encoder executeCommandsInBuffer:icb withRange:NSMakeRange(0, icb.size)];
    [encoder endEncoding];
    finish(cb);
    require(dispatches == 5 && images == 5 && zeroImages == 5, "ICB replay of an unbound texture reads zero images");

    // A runtime sampler slot never set samples with the default sampler.
    zeroImages = images = dispatches = 0;
    cb = [queue commandBuffer];
    encoder = [cb computeCommandEncoder];
    [encoder setComputePipelineState:sampled];
    [encoder setTexture:image atIndex:0];
    [encoder setBuffer:result offset:0 atIndex:0];
    [encoder dispatchThreadgroups:one threadsPerThreadgroup:one];
    [encoder endEncoding];
    finish(cb);
    require(dispatches == 1 && images == 1 && zeroImages == 0, "an unbound sampler keeps the bound texture");
    callback(nullptr);
    std::puts("unbound-bindings: direct, ICB and sampler slots complete");
}

void icbImageblockCase(id<MTLDevice> device)
{
    NSError* error = nil;
    auto shaders = [device newLibraryWithSource:@"#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "struct Cell { uint word; };\n"
        "kernel void icbImageblock(imageblock<Cell, imageblock_layout_explicit> tile,"
        " device uint* out [[buffer(0)]], ushort2 lane [[thread_position_in_threadgroup]]) {"
        "    tile.data(lane)->word = uint(lane.x) + uint(lane.y);"
        "    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);"
        "    out[0] = tile.data(ushort2(0, 1))->word + uint(tile.get_width());"
        "}" options:nil error:&error];
    require(shaders, error.localizedDescription.UTF8String ?: "compile the imageblock fixture");
    auto pipeline = [device newComputePipelineStateWithFunction:[shaders newFunctionWithName:@"icbImageblock"] error:&error];
    require(pipeline, error.localizedDescription.UTF8String ?: "make the imageblock pipeline");
    auto icb = computeICB(device, 3);
    auto result = [device newBufferWithLength:sizeof(uint32_t) options:shared];
    const MTLSize shapes[] = {{8, 8, 1}, {32, 32, 1}, {8, 8, 1}};
    for (NSUInteger i = 0; i < icb.size; ++i) {
        auto command = [icb indirectComputeCommandAtIndex:i];
        [command setComputePipelineState:pipeline];
        [command setKernelBuffer:result offset:0 atIndex:0];
        [command setImageblockWidth:shapes[i].width height:shapes[i].height];
        [command concurrentDispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    }
    auto cb = [[device newCommandQueue] commandBuffer];
    auto encoder = [cb computeCommandEncoder];
    [encoder executeCommandsInBuffer:icb withRange:NSMakeRange(0, icb.size)];
    [encoder endEncoding];
    static std::vector<unsigned> sharedFields;
    sharedFields.clear();
    auto callback = symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion");
    callback(+[](const detail::MockDispatch& dispatch) { sharedFields.push_back(dispatch.shared_field); });
    finish(cb);
    callback(nullptr);
    // SP_CS_CNTL_1 encodes shared storage in KiB, minus one, with a minimum field of one.
    require(sharedFields == decltype(sharedFields){1, 3, 1}, "ICB imageblock shapes did not specialize shared storage");
}

void icbRangeCase(id<MTLDevice> device, id<MTLLibrary> shaders)
{
    auto icb = computeICB(device, 4, true);
    auto pipeline = [device newComputePipelineStateWithFunction:[shaders newFunctionWithName:@"gb_fluid"] error:nil];
    auto source = [device newBufferWithLength:4096 options:shared];
    auto ranges = [device newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
    auto destination = [device newBufferWithLength:4096 options:shared];
    const auto local = MTLSizeMake(32, 1, 1);
    dispatch_apply(icb.size, DISPATCH_APPLY_AUTO, ^(size_t i) {
        [[icb indirectComputeCommandAtIndex:i] concurrentDispatchThreadgroups:MTLSizeMake(i + 1, 1, 1)
                                                      threadsPerThreadgroup:local];
    });
    auto commands = [[device newCommandQueue] commandBuffer];
    auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:source offset:0 atIndex:0];
    [encoder setBuffer:ranges offset:0 atIndex:1];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:local];
    [encoder setBuffer:destination offset:128 atIndex:1];
    [encoder executeCommandsInBuffer:icb indirectBuffer:ranges indirectBufferOffset:12];
    [encoder setBufferOffset:256 atIndex:1];
    [encoder dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:local];
    [encoder endEncoding];

    static std::vector<std::pair<unsigned, size_t>> decoded;
    decoded.clear();
    auto callback = symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion");
    callback(+[](const detail::MockDispatch& dispatch) {
        auto bytes = dispatch.arguments[1].bytes;
        if (decoded.empty()) {
            require(bytes.size() == 4096, "range producer binding");
            auto range = MTLIndirectCommandBufferExecutionRangeMake(1, 2);
            std::memcpy(bytes.data() + 12, &range, sizeof(range));
        }
        decoded.emplace_back(dispatch.groups[0], bytes.size());
    });
    finish(commands);
    callback(nullptr);
    require(decoded == decltype(decoded){{1,4096}, {2,3968}, {3,3968}, {4,3840}},
            "indirect range read before producer retired or inherited state was stale");
}

void icbBlitCase(id<MTLDevice> device, id<MTLLibrary> shaders)
{
    auto src = computeICB(device, 3), dst = computeICB(device, 5);
    auto saved = [dst indirectComputeCommandAtIndex:2];
    auto commands = [[device newCommandQueue] commandBuffer];
    auto blit = [commands blitCommandEncoder];
    [blit copyIndirectCommandBuffer:src sourceRange:NSMakeRange(0, 3) destination:dst destinationIndex:1];
    [blit resetCommandsInBuffer:src withRange:NSMakeRange(0, 3)];
    [blit copyIndirectCommandBuffer:dst sourceRange:NSMakeRange(1, 3) destination:dst destinationIndex:2];
    [blit resetCommandsInBuffer:dst withRange:NSMakeRange(1, 1)];
    [blit optimizeIndirectCommandBuffer:dst withRange:NSMakeRange(0, 5)];
    [blit endEncoding];
    auto compute = [commands computeCommandEncoder];
    [compute executeCommandsInBuffer:src withRange:NSMakeRange(0, 3)];
    [compute executeCommandsInBuffer:dst withRange:NSMakeRange(0, 5)];
    [compute endEncoding];
    @autoreleasepool {
        auto pipeline = [device newComputePipelineStateWithFunction:[shaders newFunctionWithName:@"gb_fluid"] error:nil];
        for (unsigned i = 0; i < 3; ++i) {
            auto cmd = [src indirectComputeCommandAtIndex:i];
            [cmd setComputePipelineState:pipeline];
            [cmd setKernelBuffer:[device newBufferWithLength:4096 options:shared] offset:0 atIndex:0];
            [cmd setKernelBuffer:[device newBufferWithLength:4096 options:shared] offset:0 atIndex:1];
            [cmd concurrentDispatchThreadgroups:MTLSizeMake(i + 1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    }
    static std::vector<unsigned> groups;
    groups.clear();
    auto callback = symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion");
    callback(+[](const detail::MockDispatch& dispatch) { groups.push_back(dispatch.groups[0]); });
    finish(commands);
    require(groups == decltype(groups){1, 2, 3}, "ICB blit order, retained resources or overlapping copy");
    [saved reset];
    [dst resetWithRange:NSMakeRange(4, 1)];
    auto again = [[device newCommandQueue] commandBuffer];
    auto next = [again computeCommandEncoder];
    [next executeCommandsInBuffer:dst withRange:NSMakeRange(0, 5)];
    [next endEncoding];
    finish(again);
    callback(nullptr);
    require(groups == decltype(groups){1, 2, 3, 2}, "ICB handles lost their slot after copy or reset");
}

void icbMaskedCase(id<MTLDevice> device, id<MTLLibrary> shaders)
{
    using piano::a830::Size;
    NSError* error = nil;
    auto writerLibrary = [device newLibraryWithSource:@"#include <metal_stdlib>\n"
        "kernel void writeArgs(device ulong* slots [[buffer(0)]], device uint* args [[buffer(1)]]) {"
        "    slots[2] += 1; args[0] = 0; args[3] = uint(slots[2]);"
        "}" options:nil error:&error];
    require(writerLibrary, error.localizedDescription.UTF8String ?: "compile the masked-argument producer");
    auto writer = [device newComputePipelineStateWithFunction:[writerLibrary newFunctionWithName:@"writeArgs"] error:&error];
    require(writer, error.localizedDescription.UTF8String ?: "make the masked-argument producer pipeline");
    auto consumer = [device newComputePipelineStateWithFunction:[shaders newFunctionWithName:@"gb_fluid"] error:&error];
    require(consumer, error.localizedDescription.UTF8String ?: "make the masked-argument consumer pipeline");

    auto icb = computeICB(device, 2, true);
    auto storage = [(id)icb directCommandStorage];
    auto* header = static_cast<DirectICBHeader*>(storage.contents);
    auto* slots = reinterpret_cast<DirectICBRecord*>(header + 1);
    require(header && storage.length >= sizeof(*header) + 2 * sizeof(*slots) && header->capacity == 2 && !header->fault &&
            header->policy == (directICBCompute | directICBGroups | directICBThreads | directICBInheritPipeline |
                               directICBInheritBuffers) && header->counts == 2u << 24, "Direct ICB header");
    auto reset = [icb indirectComputeCommandAtIndex:0];
    auto survivor = [icb indirectComputeCommandAtIndex:1];
    const auto local = MTLSizeMake(32, 1, 1);
    [reset concurrentDispatchThreadgroups:MTLSizeMake(5, 1, 1) threadsPerThreadgroup:local];
    [reset reset];
    require(slots[0].action == DirectICBAction::none && !slots[0].arguments[0], "CPU ICB reset");
    [reset concurrentDispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:local];
    [survivor concurrentDispatchThreadgroups:MTLSizeMake(3, 1, 1) threadsPerThreadgroup:local];
    const std::array<uint32_t, 8> initial{99, 1, 1, 99, 1, 1, 99, 99};
    auto args = [device newBufferWithBytes:initial.data() length:sizeof(initial) options:shared];
    auto input = [device newBufferWithLength:4096 options:shared];
    auto output = [device newBufferWithLength:4096 options:shared];
    auto queue = [device newCommandQueue];
    auto cb = [queue commandBuffer];
    auto encoder = [cb computeCommandEncoder];
    [encoder setComputePipelineState:writer];
    [encoder setBuffer:storage offset:0 atIndex:0];
    [encoder setBuffer:args offset:0 atIndex:1];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder setComputePipelineState:consumer];
    [encoder setBuffer:input offset:0 atIndex:0];
    [encoder setBuffer:output offset:0 atIndex:1];
    for (NSUInteger i = 0; i < 2; ++i)
        [encoder dispatchThreadgroupsWithIndirectBuffer:args indirectBufferOffset:i * sizeof(Size) threadsPerThreadgroup:local];
    [encoder endEncoding];
    [survivor concurrentDispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:local];

    static std::vector<Size> groups;
    static bool dependency;
    groups.clear();
    dependency = false;
    auto callback = symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion");
    callback(+[](const detail::MockDispatch& dispatch) {
        if (groups.empty()) {
            // Model 61's GPU writer and mask during retirement of the producer.
            auto storage = dispatch.arguments[0].bytes;
            auto args = dispatch.arguments[1].bytes;
            std::array<DirectICBRecord, 2> slots;
            require(storage.size() >= sizeof(DirectICBHeader) + sizeof(slots) && args.size() >= 8 * sizeof(uint32_t),
                    "masked producer views");
            std::memcpy(slots.data(), storage.data() + sizeof(DirectICBHeader), sizeof(slots));
            slots[0] = {}; // a reset
            std::memcpy(storage.data() + sizeof(DirectICBHeader), slots.data(), sizeof(slots));
            const auto range = MTLIndirectCommandBufferExecutionRangeMake(0, 2);
            for (size_t i = 0; i < slots.size(); ++i) {
                const auto& slot = slots[i];
                const bool live = i >= range.location && i - range.location < range.length &&
                    slot.action != DirectICBAction::none;
                const Size masked{live ? slot.arguments[0] : 0u, 1, 1};
                std::memcpy(args.data() + i * sizeof(Size), masked.data(), sizeof(masked));
            }
            std::memcpy(args.data() + 2 * sizeof(Size), &range, sizeof(range));
        } else if (groups.size() == 1) {
            dependency = dispatch.dependency_barrier;
        }
        groups.push_back(dispatch.groups);
    });
    auto capture = symbol<decltype(&piano_phase3_host_record_stream)>("piano_phase3_host_record_stream");
    capture(true);
    finish(cb);
    const auto events = readFenceEvents();
    capture(false);
    require(events.size() == 2 && !events[0].isWait && events[1].isWait && events[0].fence == events[1].fence &&
            dependency, "masked dispatches need a producer dependency in the same submission");
    require(groups == decltype(groups){{1,1,1}, {0,1,1}, {4,1,1}}, "GPU indirect arguments used stale counts or reset work");

    auto replay = [queue commandBuffer];
    auto compute = [replay computeCommandEncoder];
    [compute setComputePipelineState:consumer];
    [compute setBuffer:input offset:0 atIndex:0];
    [compute setBuffer:output offset:0 atIndex:1];
    [compute executeCommandsInBuffer:icb indirectBuffer:args indirectBufferOffset:2 * sizeof(Size)];
    [compute endEncoding];
    finish(replay);
    callback(nullptr);
    require(groups == decltype(groups){{1,1,1}, {0,1,1}, {4,1,1}, {4,1,1}},
            "host ICB replay used the command from before the GPU reset");
}

void icbBlitDeallocatorCase(id<MTLDevice> device)
{
    auto blitQueue = [device newCommandQueue];
    auto signalQueue = [device newCommandQueue];
    bool bothSignaled = true;
    for (const bool copy : {false, true}) {
        auto src = computeICB(device, 1), dst = computeICB(device, 1);
        auto event = [device newSharedEvent];
        auto completed = dispatch_semaphore_create(0);
        auto released = dispatch_semaphore_create(0);
        __block bool signaledInDeallocator = false;
        @autoreleasepool {
            const size_t page = getpagesize();
            void* memory = mmap(nullptr, page, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
            require(memory != MAP_FAILED, "map the ICB-owned no-copy buffer");
            auto buffer = [device newBufferWithBytesNoCopy:memory length:page options:shared
                deallocator:^(void* address, NSUInteger length) {
                    auto signal = [signalQueue commandBuffer];
                    [signal encodeSignalEvent:event value:1];
                    [signal addCompletedHandler:^(id<MTLCommandBuffer>) { dispatch_semaphore_signal(completed); }];
                    [signal commit];
                    signaledInDeallocator = dispatch_semaphore_wait(completed,
                        dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC)) == 0 && event.signaledValue == 1;
                    munmap(address, length);
                    dispatch_semaphore_signal(released);
                }];
            require(buffer != nil, "import the ICB-owned no-copy buffer");
            [[dst indirectComputeCommandAtIndex:0] setKernelBuffer:buffer offset:0 atIndex:0];
        }
        require(dispatch_semaphore_wait(released, DISPATCH_TIME_NOW) != 0, "ICB lost the buffer owner before the blit");
        auto cb = [blitQueue commandBuffer];
        auto blit = [cb blitCommandEncoder];
        if (copy)
            [blit copyIndirectCommandBuffer:src sourceRange:NSMakeRange(0, 1) destination:dst destinationIndex:0];
        else
            [blit resetCommandsInBuffer:dst withRange:NSMakeRange(0, 1)];
        [blit endEncoding];
        finish(cb);
        require(dispatch_semaphore_wait(released, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0,
                "the ICB blit did not release the old owner");
        printf("ICB %s deallocator observed its queue signal: %s\n",
               copy ? "copy" : "reset", signaledInDeallocator ? "yes" : "no");
        bothSignaled &= signaledInDeallocator;
    }
    require(bothSignaled, "ICB blit blocked the deallocator's Direct queue");
}

void icbRenderCase(id<MTLDevice> device, id<MTLLibrary> shaders)
{
    auto* desc = [MTLIndirectCommandBufferDescriptor new];
    desc.commandTypes = MTLIndirectCommandTypeDraw | MTLIndirectCommandTypeDrawIndexed;
    desc.inheritPipelineState = desc.inheritBuffers = NO;
    desc.maxVertexBufferBindCount = 3;
    desc.maxFragmentBufferBindCount = 2;
    if (@available(macOS 26, *))
        desc.inheritCullMode = NO;
    auto icb = [device newIndirectCommandBufferWithDescriptor:desc maxCommandCount:4 options:MTLResourceStorageModePrivate];
    auto pipeline = renderPipeline(device, shaders, MTLPixelFormatBGRA8Unorm, false, false, false);
    auto vertex = [device newBufferWithLength:256 options:shared];
    auto fragment = [device newBufferWithLength:256 options:shared];
    auto indices = [device newBufferWithLength:256 options:shared];
    auto second = [icb indirectRenderCommandAtIndex:3];
    [second setRenderPipelineState:pipeline];
    if (@available(macOS 26, *))
        [second setCullMode:MTLCullModeBack];
    [second setFragmentBuffer:fragment offset:16 atIndex:1];
    [second setBarrier];
    [second drawIndexedPrimitives:MTLPrimitiveTypeLine indexCount:6 indexType:MTLIndexTypeUInt16
         indexBuffer:indices indexBufferOffset:4 instanceCount:3 baseVertex:-2 baseInstance:7];
    auto first = [icb indirectRenderCommandAtIndex:1];
    [first setRenderPipelineState:pipeline];
    [first setVertexBuffer:vertex offset:12 atIndex:2];
    [first setBarrier];
    [first clearBarrier];
    [first drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:4 vertexCount:3 instanceCount:2 baseInstance:9];
    auto empty = [icb indirectRenderCommandAtIndex:2];
    [empty drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:1 instanceCount:1 baseInstance:0];
    [empty reset];
    const std::array<uint16_t, 3> lateIndices{2, 3, 4};
    std::memcpy(static_cast<std::byte*>(indices.contents) + 4, lateIndices.data(), sizeof(lateIndices));
    auto* recorder = [NAMHostDrawRecorder new];
    [(id)icb recordDraws:NSMakeRange(1, 3) into:(id<MTLRenderCommandEncoder>)recorder declared:nil commands:nil];
    require(recorder->draws == 2 && recorder->barriers == 1 && recorder->indexBuffer == indices &&
            recorder->fragment == fragment && recorder->pipeline == pipeline, "indirect draw snapshot or order");
    require(recorder->indexAddress == indices.gpuAddress + 4 &&
            recorder->effectiveVertices == std::array<NSInteger, 3>{0, 1, 2}, "indirect draw lost the late index view");
    if (@available(macOS 26, *))
        require(recorder->cullChanges == 2 && recorder->cull == MTLCullModeBack, "indirect cull state");
}

void icbInvalidCase(id<MTLDevice> device)
{
    auto icb = computeICB(device, 2);
    auto* desc = [MTLIndirectCommandBufferDescriptor new];
    desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
    auto alias = [(id)device newIndirectCommandBufferWithDescriptor:desc maxCount:2 options:shared];
    require(alias.size == 2 && [alias indirectComputeCommandAtIndex:1] && ![alias indirectComputeCommandAtIndex:2] &&
            ![(id)device newIndirectCommandBufferWithDescriptor:desc maxCount:NSUIntegerMax options:shared],
            "maxCount must use the Direct ICB factory and its bounds checks");
    require(![device newIndirectCommandBufferWithDescriptor:desc maxCommandCount:NSUIntegerMax options:shared] &&
            ![icb indirectComputeCommandAtIndex:2] && ![icb indirectRenderCommandAtIndex:0], "ICB slot bounds");
    auto bad = MTLIndirectCommandBufferExecutionRangeMake(UINT32_MAX, 2);
    auto ranges = [device newBufferWithBytes:&bad length:sizeof(bad) options:shared];
    auto queue = [device newCommandQueue];
    for (unsigned test = 0; test < 5; ++test) {
        auto cb = [queue commandBuffer];
        if (test == 4) {
            auto blit = [cb blitCommandEncoder];
            [blit copyIndirectCommandBuffer:icb sourceRange:NSMakeRange(0, 2) destination:icb destinationIndex:NSUIntegerMax];
            [blit endEncoding];
        } else {
            auto encoder = [cb computeCommandEncoder];
            if (!test)
                [encoder executeCommandsInBuffer:icb withRange:NSMakeRange(NSUIntegerMax, 1)];
            else
                [encoder executeCommandsInBuffer:icb indirectBuffer:ranges
                            indirectBufferOffset:test == 1 ? 0 : test == 2 ? 1 : NSUIntegerMax - 3];
            [encoder endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        require(cb.status == MTLCommandBufferStatusError && cb.error && !readStats().compute, "unsafe ICB range accepted");
    }
    auto cb = [queue commandBuffer];
    auto encoder = [cb computeCommandEncoder];
    auto event = [device newSharedEvent];
    [encoder executeCommandsInBuffer:icb withRange:NSMakeRange(0, 2)];
    [encoder endEncoding];
    [cb encodeSignalEvent:event value:1];
    [[icb indirectComputeCommandAtIndex:0] concurrentDispatchThreads:MTLSizeMake(1, 1, 1)
                                             threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [cb commit];
    [cb waitUntilCompleted];
    require(event && !event.signaledValue && cb.status == MTLCommandBufferStatusError && cb.error &&
            !readStats().compute, "failed indirect replay continued into the signal task");
}

void icbShareableCase(id<MTLDevice> device, const char* genericLibrary)
{
    auto shaders = library(device, genericLibrary);
    auto* descriptor = [MTLComputePipelineDescriptor new];
    descriptor.computeFunction = [shaders newFunctionWithName:@"generic_private"];
    descriptor.supportIndirectCommandBuffers = YES;
    NSError* error = nil;
    auto pipeline = [device newComputePipelineStateWithDescriptor:descriptor options:0 reflection:nil error:&error];
    require(pipeline && pipeline.supportIndirectCommandBuffers,
            error.localizedDescription.UTF8String ?: "create the ICB compute pipeline");
    const auto page = size_t(getpagesize());
    void* pages = mmap(nullptr, page, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    require(pages != MAP_FAILED, "allocate the shareable buffer pages");
    const auto options = MTLResourceOptions(0x100000 | (MTLStorageModeShared << MTLResourceStorageModeShift));
    auto buffer = [device newBufferWithBytesNoCopy:pages length:page options:options
        deallocator:^(void* pointer, NSUInteger length) { munmap(pointer, length); }];
    if (!buffer)
        munmap(pages, page);
    require(buffer && buffer.contents == pages && buffer.device == device, "shareable no-copy buffer import");

    auto* commands = [MTLIndirectCommandBufferDescriptor new];
    commands.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
    commands.maxKernelBufferBindCount = 1;
    auto bufferCommands = [device newIndirectCommandBufferWithDescriptor:commands maxCommandCount:1 options:0];
    require(bufferCommands && [bufferCommands isKindOfClass:NSClassFromString(@"NBIndirectCommandBuffer")],
            "create the installed frontend ICB");
    auto indirect = [bufferCommands indirectComputeCommandAtIndex:0];
    require(indirect != nil, "get the ICB compute command");
    [indirect setComputePipelineState:pipeline];
    [indirect setKernelBuffer:buffer offset:0 atIndex:0];
    [indirect concurrentDispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
    auto command = [[device newCommandQueue] commandBuffer];
    auto compute = [command computeCommandEncoder];
    [compute useResource:buffer usage:MTLResourceUsageWrite];
    const auto before = readStats().legacy;
    [compute executeCommandsInBuffer:bufferCommands withRange:NSMakeRange(0,1)];
    [compute endEncoding];
    [command commit];
    [command waitUntilCompleted];
    require(command.status == MTLCommandBufferStatusError &&
            [command.error.domain isEqualToString:MTLCommandBufferErrorDomain] &&
            [command.error.localizedDescription containsString:@"dispatch_no_air_source"] &&
            [command.error.localizedDescription containsString:@"indirect_command_buffers"],
            "missing Direct compute ICB refusal");
    require(readStats().legacy == before, "ICB compute submitted through Turnip");
    puts("Hybrid imported a bit-20 no-copy buffer and refused the compute ICB without a Vulkan submission");
}

// Alternate four different descriptors with equal padded requirements. Two images fit
// in the object recycler. The next one needs a spare block after the first eviction.
void compositorSpareCase(id<MTLDevice> device, std::string_view scenario)
{
    const bool client = scenario == "spare-client";
    const bool limited = scenario == "spare-limited";
    auto setting = [](const char* key) -> std::string_view {
        const char* value = getenv(key);
        return value ? value : "";
    };
    require(setting("TU_DARWIN_BO_CACHE_MB") == (client ? "16" : "8") &&
            setting("TU_DARWIN_BO_CACHE_SMALL_MB") == (client ? "8" : "16"),
            "Turnip BO budgets changed");
    const auto reserve = setting("METAL2VULKAN_IMAGE_SPARE_MIB");
    if (client) {
        require(reserve.empty(), "compositor image reserve leaked to an app");
        return;
    }
    constexpr uint64_t pixels = 3200 * 2136;
    constexpr uint64_t bytes = pixels * 8;
    const auto initial = readStats().boAllocatedBytes;
    uint64_t warm = 0;
    for (NSUInteger i = 0; i < 14; ++i) {
        if (i == 6)
            warm = readStats().boAllocatedBytes;
        @autoreleasepool {
            const NSUInteger width = 3200 - i % 4;
            auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                width:width height:2136 mipmapped:NO];
            desc.storageMode = MTLStorageModeMemoryless;
            desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            id<MTLTexture> image = [device newTextureWithDescriptor:desc];
            require(image && image.width == width && image.height == 2136 &&
                    image.storageMode == MTLStorageModeMemoryless && image.pixelFormat == desc.pixelFormat,
                    "invalid secondary composite target");
        }
    }
    const auto hot = readStats().boAllocatedBytes - warm;
    printf("Compositor BO bytes: warmup %llu, next eight targets %llu\n", warm - initial, hot);
    require(warm - initial >= 2 * bytes, "no cold target allocation observed");
    require(limited ? hot >= 7 * bytes : hot < bytes, "unexpected hot target allocation");
    require(reserve == (limited ? "52" : "53"), "wrong compositor spare bound or ignored override");
}

void cyclesCase(id<MTLDevice> device, bool hybrid, std::string_view process)
{
    NSString* expected = hybrid ? @"Adreno (TM) 830 (Apple Metal)" : @"Piano A830 Direct (Apple Metal)";
    NSString* name = device.name;
    require([name isEqualToString:expected], "unexpected device name for client process");
    const char* utf8 = name.UTF8String;
    const bool admitted = strstr(utf8, "Apple") && !strstr(utf8, "Intel") && !strstr(utf8, "AMD") && device.hasUnifiedMemory;
    require(admitted, "Cycles Metal admission failed");
    printf("%.*s sees %s\n", int(process.size()), process.data(), utf8);
    require(device.registryID == hostService + 1, "Cycles registry ID query failed");
    require([device respondsToSelector:@selector(supportsRaytracing)] && !device.supportsRaytracing,
            "Cycles unexpectedly has MetalRT on the non-RT route");
    require([device respondsToSelector:@selector(setShouldMaximizeConcurrentCompilation:)],
            "Cycles concurrent compilation setter is missing");
    device.shouldMaximizeConcurrentCompilation = YES;
    require(device.shouldMaximizeConcurrentCompilation &&
            [device respondsToSelector:@selector(maximumConcurrentCompilationTaskCount)],
            "Cycles concurrent compilation properties are missing");
    if (!hybrid)
        require(device.maximumConcurrentCompilationTaskCount == NSProcessInfo.processInfo.activeProcessorCount,
                "a program that asks for the most compiles one pipeline for each core");
    require(device.recommendedMaxWorkingSetSize >= 256 * 1024 * 1024 && device.maxBufferLength > 0 &&
            device.maxThreadgroupMemoryLength > 0, "Cycles memory limits are missing");
    require([device respondsToSelector:@selector(argumentBuffersSupport)] &&
            device.argumentBuffersSupport <= MTLArgumentBuffersTier2, "invalid argument-buffer tier");
    require([device respondsToSelector:@selector(readWriteTextureSupport)] &&
            device.readWriteTextureSupport <= MTLReadWriteTextureTier2, "invalid read-write texture tier");
    require([device supportsFamily:MTLGPUFamilyCommon1] && ![device supportsFamily:MTLGPUFamilyApple9],
            "Cycles unexpectedly changed GPU family answers");
    puts("Cycles device selectors answered after admission");
}

void cyclesSubmission(id<MTLDevice> device, const char* genericLibrary, bool hybrid)
{
    auto* descriptor = [MTLComputePipelineDescriptor new];
    descriptor.computeFunction = [library(device, genericLibrary) newFunctionWithName:@"generic_private"];
    auto compiled = dispatch_semaphore_create(0);
    __block id<MTLComputePipelineState> pipeline;
    __block NSError* error;
    [device newComputePipelineStateWithDescriptor:descriptor options:MTLPipelineOptionNone
        completionHandler:^(id<MTLComputePipelineState> result, MTLComputePipelineReflection*, NSError* failure) {
            pipeline = result;
            error = failure;
            dispatch_semaphore_signal(compiled);
        }];
    constexpr auto timeout = 5 * NSEC_PER_SEC;
    require(dispatch_semaphore_wait(compiled, dispatch_time(DISPATCH_TIME_NOW, timeout)) == 0,
            "Cycles pipeline completion was not called");
    require(pipeline != nil, error.localizedDescription.UTF8String ?: "Cycles asynchronous pipeline failed");

    id<MTLSharedEvent> event = [device newSharedEvent];
    require(event != nil && event.signaledValue == 0 && ![event waitUntilSignaledValue:1 timeoutMS:0],
            "Cycles shared event could not be initialized");
    auto notified = dispatch_semaphore_create(0);
    auto queue = dispatch_queue_create("org.droidvm.NativeAdrenoMetal.host-event", DISPATCH_QUEUE_SERIAL);
    auto* listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:queue];
    __block bool completed = false;
    __block unsigned submissions = 0;
    [event notifyListener:listener atValue:1 block:^(id<MTLSharedEvent> reached, uint64_t value) {
        const auto stats = readStats();
        submissions = hybrid ? stats.legacy : stats.retired;
        completed = reached == event && value >= 1;
        dispatch_semaphore_signal(notified);
    }];

    auto buffer = [device newBufferWithLength:16 options:shared];
    auto commands = [[device newCommandQueue] commandBuffer];
    auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:buffer offset:0 atIndex:0];
    [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
    [encoder endEncoding];
    [commands encodeSignalEvent:event value:1];
    [commands commit];
    require(dispatch_semaphore_wait(notified, dispatch_time(DISPATCH_TIME_NOW, timeout)) == 0,
            "Cycles shared event did not notify its listener");
    require(completed && submissions > 0, "Cycles shared event notified before the dispatch");
    [commands waitUntilCompleted];
    require(commands.status == MTLCommandBufferStatusCompleted && [event waitUntilSignaledValue:1 timeoutMS:0],
            "Cycles command did not retire with the shared event signaled");
    puts("Cycles asynchronous pipeline dispatched and notified its shared-event listener");
}

struct MipmapParamsHost {
    uint32_t src_w, src_h, dst_w, dst_h;
    uint32_t src_pitch_words, dst_pitch_words;
    uint32_t format, reserved;
};
static_assert(sizeof(MipmapParamsHost) == 32);

struct ObservedMipDispatch {
    MipmapParamsHost params{};
    piano::a830::Size local{};
    piano::a830::Size groups{};
    const std::byte* srcPtr = nullptr;
    size_t srcBytes = 0;
    const std::byte* dstPtr = nullptr;
    size_t dstBytes = 0;
    bool barrier = false;
};

static id<MTLCommandQueue> mipRefQueue;
static id<MTLComputePipelineState> mipRefPipeline;
[[clang::no_destroy]] static std::vector<ObservedMipDispatch> observedMipDispatches;

template<bool cpu>
static void completeMipmapDispatch(const detail::MockDispatch& dispatch)
{
    @autoreleasepool {
        require(dispatch.local == piano::a830::Size{8, 8, 1}, "mipmap dispatch local size must be 8x8x1");
        require(dispatch.private_memory_bytes == 0, "mipmap kernel must not use private scratch");
        const auto src = dispatch.arguments[0].bytes;
        const auto dst = dispatch.arguments[1].bytes;
        const auto prm = dispatch.arguments[2].bytes;
        require(!src.empty() && !dst.empty() && prm.size() == sizeof(MipmapParamsHost),
                "mipmap dispatch missing src, dst or params argument");
        require(src.data() + src.size() <= dst.data() || dst.data() + dst.size() <= src.data(),
                "mipmap src and dst level spans overlap");
        MipmapParamsHost params{};
        std::memcpy(&params, prm.data(), sizeof(params));
        require(params.src_w && params.src_h && params.dst_w && params.dst_h &&
                params.src_pitch_words && params.dst_pitch_words &&
                params.format >= 1 && params.format <= 37 && params.reserved == 0,
                "invalid mipmap params uniform");
        constexpr unsigned bytes[] = {
            0,
            1, 2, 4, 4, 4, 4, 8, 2, 4, 8, 4, 8, 16,      // 1..13
            1, 2, 1, 2, 4, 2, 4, 8, 2, 4, 8,             // 14..24
            2, 2, 2, 2, 4, 4, 4, 8,                      // 25..32
            1, 2, 4, 8, 16,                              // 33..37
        };
        static_assert(std::size(bytes) == 38);
        auto fits = [&](uint32_t width, uint32_t height, uint32_t pitch, size_t length) {
            return width <= 16384 && height <= 16384 && length % 4 == 0 &&
                   uint64_t(pitch) * 4 >= width * bytes[params.format] &&
                   uint64_t(pitch) * height <= length / 4;
        };
        require(fits(params.src_w, params.src_h, params.src_pitch_words, src.size()) &&
                fits(params.dst_w, params.dst_h, params.dst_pitch_words, dst.size()) &&
                params.dst_w == std::max(1u, params.src_w / 2) &&
                params.dst_h == std::max(1u, params.src_h / 2), "mipmap descriptor bounds or level size");
        const uint32_t pixelsPerThread = bytes[params.format] == 1 ? 4u : bytes[params.format] == 2 ? 2u : 1u;
        const uint32_t dispatchW = (params.dst_w + pixelsPerThread - 1u) / pixelsPerThread;
        const piano::a830::Size expectedGroups{(dispatchW + 7u) / 8u, (params.dst_h + 7u) / 8u, 1u};
        require(dispatch.groups == expectedGroups, "mipmap dispatch workgroup grid mismatch");
        observedMipDispatches.push_back({
            params, dispatch.local, dispatch.groups,
            src.data(), src.size(), dst.data(), dst.size(), dispatch.dependency_barrier,
        });

        if constexpr (cpu) {
            std::vector<uint32_t> input(src.size() / 4), output(dst.size() / 4);
            std::memcpy(input.data(), src.data(), src.size());
            const auto p = std::bit_cast<mipmap_host::MipmapParams>(params);
            for (unsigned y = 0; y < dispatch.groups[1] * dispatch.local[1]; ++y)
                for (unsigned x = 0; x < dispatch.groups[0] * dispatch.local[0]; ++x)
                    mipmap_host::generate_mipmaps(input.data(), output.data(), p, {x, y});
            std::memcpy(dst.data(), output.data(), dst.size());
            return;
        }

        id<MTLDevice> apple = mipRefQueue.device;
        id<MTLBuffer> srcBuf = [apple newBufferWithBytes:src.data() length:src.size() options:shared];
        id<MTLBuffer> dstBuf = [apple newBufferWithLength:dst.size() options:shared];
        id<MTLBuffer> prmBuf = [apple newBufferWithBytes:prm.data() length:prm.size() options:shared];
        require(srcBuf && dstBuf && prmBuf, "Apple Metal mipmap reference buffers");
        std::memset(dstBuf.contents, 0, dst.size());
        id<MTLCommandBuffer> cb = [mipRefQueue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:mipRefPipeline];
        [enc setBuffer:srcBuf offset:0 atIndex:0];
        [enc setBuffer:dstBuf offset:0 atIndex:1];
        [enc setBuffer:prmBuf offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(dispatch.groups[0], dispatch.groups[1], dispatch.groups[2])
            threadsPerThreadgroup:MTLSizeMake(dispatch.local[0], dispatch.local[1], dispatch.local[2])];
        [enc endEncoding];
        finish(cb);
        std::memcpy(dst.data(), dstBuf.contents, dst.size());
    }
}

static void initMipmapReference(NSString* fixturesDir)
{
    id<MTLDevice> apple = MTLCreateSystemDefaultDevice();
    require(apple != nil, "Apple Metal device required for mipmap reference execution");
    mipRefQueue = [apple newCommandQueue];
    const char* envMetallib = std::getenv("PIANO_MIPMAP_METALLIB");
    NSString* metallibPath = (envMetallib && *envMetallib)
        ? @(envMetallib)
        : [fixturesDir stringByAppendingPathComponent:@"generate_mipmaps.metallib"];
    id<MTLLibrary> lib = library(apple, metallibPath.fileSystemRepresentation);
    id<MTLFunction> fn = [lib newFunctionWithName:@"generate_mipmaps"];
    require(fn != nil, "missing generate_mipmaps function in metallib");
    NSError* error = nil;
    mipRefPipeline = [apple newComputePipelineStateWithFunction:fn error:&error];
    require(mipRefPipeline != nil, error.localizedDescription.UTF8String ?: "Apple mipmap pipeline");
    observedMipDispatches.clear();
    symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion")(completeMipmapDispatch<false>);
}

static double cpuSrgbToLinear(double c)
{
    return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
}

static double cpuLinearToSrgb(double c)
{
    const double x = std::clamp(c, 0.0, 1.0);
    return x <= 0.0031308 ? 12.92 * x : 1.055 * std::pow(x, 1.0 / 2.4) - 0.055;
}

// Apple generateMipmapsForTexture: for RGBA8, as measured on an Apple M5 Pro
// (2026-12-15, impulse, pair-sweep and sampler-equivalence probes): a
// bilinear sample of the parent at each child centre. uv = float(i + 0.5) *
// float(1 / child), u = float(uv * parent); x0 = floor(u - 0.5) and the x1 weight
// is frac(u - 0.5) rounded half up to 1/256 (even sizes: the exact 2x2 box). The
// filtered value keeps 12 bits: UNORM on scale 4080, sRGB texels first decoded to
// 12-bit linear on scale 4095. The store rounds half up; Apple's sRGB encoder
// also rounds four 12-bit codes up that sit just below the half.
static void cpuAppleTap(uint32_t i, uint32_t parent, uint32_t child, uint32_t& x0, uint32_t& x1, uint32_t& w)
{
    const float uv = (float(i) + 0.5f) * (1.0f / float(child));
    const float u = uv * float(parent);
    const auto fixed = int64_t(std::floor(double(u) * 256.0 - 127.5));
    x0 = uint32_t(fixed >> 8);
    w = uint32_t(fixed & 255);
    x1 = std::min(x0 + 1, parent - 1);
}

static std::vector<uint8_t> cpuDownsampleRgba8(const std::vector<uint8_t>& src,
                                               uint32_t sw, uint32_t sh, uint32_t dw, uint32_t dh, bool srgb)
{
    std::vector<uint8_t> dst(size_t(dw) * dh * 4);
    for (uint32_t y = 0; y < dh; ++y) {
        uint32_t y0, y1, wy;
        cpuAppleTap(y, sh, dh, y0, y1, wy);
        for (uint32_t x = 0; x < dw; ++x) {
            uint32_t x0, x1, wx;
            cpuAppleTap(x, sw, dw, x0, x1, wx);
            for (int c = 0; c < 4; ++c) {
                const bool linear = srgb && c < 3;
                auto texel = [&](uint32_t tx, uint32_t ty) -> uint64_t {
                    const uint8_t v = src[(size_t(ty) * sw + tx) * 4 + c];
                    return linear ? uint64_t(std::lround(cpuSrgbToLinear(v / 255.0) * 4095.0)) : v;
                };
                const uint64_t sum = (texel(x0, y0) * (256 - wx) + texel(x1, y0) * wx) * (256 - wy) +
                                     (texel(x0, y1) * (256 - wx) + texel(x1, y1) * wx) * wy;
                double out;
                if (linear) {
                    const uint64_t q = (sum + 32768) >> 16;
                    const bool up = q == 804 || q == 1371 || q == 2121 || q == 2569;
                    out = std::floor(cpuLinearToSrgb(q / 4095.0) * 255.0 + 0.5) + (up ? 1 : 0);
                } else {
                    const float filtered = float((sum + 2048) >> 12) / 4080.0f;
                    out = std::floor(double(filtered) * 255.0 + 0.5);
                }
                dst[(size_t(y) * dw + x) * 4 + c] = uint8_t(out);
            }
        }
    }
    return dst;
}

static std::vector<uint16_t> cpuDownsampleRgba16f(const std::vector<uint16_t>& src,
                                                  uint32_t sw, uint32_t sh, uint32_t dw, uint32_t dh)
{
    std::vector<uint16_t> dst(size_t(dw) * dh * 4);
    auto decode = [&](uint32_t x, uint32_t y, int c) -> double {
        const uint16_t bits = src[(size_t(y) * sw + x) * 4 + c];
        return double(std::bit_cast<_Float16>(bits));
    };
    for (uint32_t y = 0; y < dh; ++y) {
        const uint32_t y0 = 2 * y, y1 = std::min(y0 + 1, sh - 1);
        for (uint32_t x = 0; x < dw; ++x) {
            const uint32_t x0 = 2 * x, x1 = std::min(x0 + 1, sw - 1);
            for (int c = 0; c < 4; ++c) {
                const _Float16 out = _Float16(0.25 * (decode(x0, y0, c) + decode(x1, y0, c) +
                                                      decode(x0, y1, c) + decode(x1, y1, c)));
                dst[(size_t(y) * dw + x) * 4 + c] = std::bit_cast<uint16_t>(out);
            }
        }
    }
    return dst;
}

void mipmapRgba8Case(id<MTLDevice> device)
{
    auto queue = [device newCommandQueue];
    // (1) 4-level RGBA8 64x64: verify exact CPU 2x2 box-filter reference within 1 LSB
    //     plus PM4-decoded src/dst level addresses, sizes, params and inter-level barriers.
    auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                    width:64 height:64 mipmapped:YES];
    desc.mipmapLevelCount = 4;
    desc.storageMode = MTLStorageModeShared;
    // The reference callback decodes the linear kernel's buffer ABI.
    desc.allowGPUOptimizedContents = NO;
    auto tex = [device newTextureWithDescriptor:desc];
    require(tex != nil && tex.mipmapLevelCount == 4, "allocate 4-level 64x64 RGBA8 texture");
    std::vector<uint8_t> level0(64 * 64 * 4);
    for (uint32_t y = 0; y < 64; ++y) {
        for (uint32_t x = 0; x < 64; ++x) {
            const size_t o = (y * 64 + x) * 4;
            level0[o + 0] = uint8_t((x * 4 + y) & 255);
            level0[o + 1] = uint8_t(((x * 13) ^ (y * 7)) & 255);
            level0[o + 2] = uint8_t((255 - y * 3) & 255);
            level0[o + 3] = uint8_t(((x + y) * 5 + 17) & 255);
        }
    }
    [tex replaceRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0 withBytes:level0.data() bytesPerRow:64 * 4];
    // Poison lower levels so stale memory fails immediately.
    for (NSUInteger lvl = 1; lvl < 4; ++lvl) {
        const NSUInteger side = 64 >> lvl;
        std::vector<uint8_t> poison(side * side * 4, 0xa5);
        [tex replaceRegion:MTLRegionMake2D(0, 0, side, side) mipmapLevel:lvl withBytes:poison.data() bytesPerRow:side * 4];
    }

    auto cb = [queue commandBuffer];
    auto blit = [cb blitCommandEncoder];
    [blit generateMipmapsForTexture:tex];
    [blit endEncoding];
    finish(cb);

    require(observedMipDispatches.size() == 3, "4-level RGBA8 must emit exactly 3 mip dispatches");
    for (size_t i = 0; i < 3; ++i) {
        const auto& d = observedMipDispatches[i];
        const uint32_t sw = 64u >> i, dw = 32u >> i;
        require(d.params.src_w == sw && d.params.src_h == sw && d.params.dst_w == dw && d.params.dst_h == dw &&
                d.params.format == 3u, "RGBA8 mip dispatch params mismatch");
        if (i > 0) {
            require(d.barrier, "inter-level mip dispatch missing dependency barrier");
            require(d.srcPtr == observedMipDispatches[i - 1].dstPtr &&
                    d.srcBytes == observedMipDispatches[i - 1].dstBytes,
                    "mip level i+1 src address must equal level i dst address");
        }
    }

    // Compare each level within 1 LSB against the 2x2 box with Apple's measured rounding
    // (at a tie of the 12-bit filtered value Apple rounds down from 128.5 up).
    std::vector<uint8_t> prev = level0;
    int maxDiff = 0;
    for (uint32_t lvl = 1; lvl < 4; ++lvl) {
        const uint32_t sw = 64u >> (lvl - 1), dw = 64u >> lvl;
        std::vector<uint8_t> got(dw * dw * 4);
        [tex getBytes:got.data() bytesPerRow:dw * 4 fromRegion:MTLRegionMake2D(0, 0, dw, dw) mipmapLevel:lvl];
        const auto ref = cpuDownsampleRgba8(prev, sw, sw, dw, dw, false);
        for (size_t j = 0; j < got.size(); ++j)
            maxDiff = std::max(maxDiff, std::abs(int(got[j]) - int(ref[j])));
        require(maxDiff <= 1, "4-level RGBA8 mipmap exceeded 1 LSB against CPU Apple box reference");
        prev = std::move(ref);
    }

    // Smoke-check all remaining filterable color directFormat formats (1B, 2B, 4B, 8B, 16B).
    const std::array<std::pair<MTLPixelFormat, uint32_t>, 10> extraFormats{{
        {MTLPixelFormatR8Unorm, 1}, {MTLPixelFormatRG8Unorm, 2}, {MTLPixelFormatBGRA8Unorm, 4},
        {MTLPixelFormatBGR10A2Unorm, 4}, {MTLPixelFormatBGR10_XR, 4}, {MTLPixelFormatBGRA10_XR, 8},
        {MTLPixelFormatR16Float, 2}, {MTLPixelFormatRG16Float, 4},
        {MTLPixelFormatR32Float, 4}, {MTLPixelFormatRG32Float, 8},
    }};
    for (const auto [pf, bpp] : extraFormats) {
        observedMipDispatches.clear();
        auto* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf width:16 height:16 mipmapped:YES];
        d.mipmapLevelCount = 3;
        d.storageMode = MTLStorageModeShared;
        d.allowGPUOptimizedContents = NO;
        auto t = [device newTextureWithDescriptor:d];
        require(t != nil, "allocate filterable format mipmap texture");
        std::vector<uint8_t> init(16 * 16 * bpp, pf == MTLPixelFormatR8Unorm || pf == MTLPixelFormatRG8Unorm || pf == MTLPixelFormatBGRA8Unorm ? 0x80 : 0);
        if (pf == MTLPixelFormatR32Float || pf == MTLPixelFormatRG32Float) {
            const float v = 3.25f;
            for (size_t off = 0; off < init.size(); off += 4)
                std::memcpy(init.data() + off, &v, 4);
        } else if (pf == MTLPixelFormatR16Float || pf == MTLPixelFormatRG16Float) {
            const uint16_t h = std::bit_cast<uint16_t>(_Float16(2.5f));
            for (size_t off = 0; off < init.size(); off += 2)
                std::memcpy(init.data() + off, &h, 2);
        }
        [t replaceRegion:MTLRegionMake2D(0, 0, 16, 16) mipmapLevel:0 withBytes:init.data() bytesPerRow:16 * bpp];
        auto cmd = [queue commandBuffer];
        auto enc = [cmd blitCommandEncoder];
        [enc generateMipmapsForTexture:t];
        [enc endEncoding];
        finish(cmd);
        require(observedMipDispatches.size() == 2, "extra filterable format did not emit 2 mip dispatches");
        std::vector<uint8_t> out(4 * 4 * bpp);
        [t getBytes:out.data() bytesPerRow:4 * bpp fromRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:2];
        if (pf == MTLPixelFormatR8Unorm || pf == MTLPixelFormatRG8Unorm || pf == MTLPixelFormatBGRA8Unorm) {
            for (uint8_t byte : out)
                require(std::abs(int(byte) - 0x80) <= 1, "constant unorm mipmap drifted");
        } else if (pf == MTLPixelFormatR32Float || pf == MTLPixelFormatRG32Float) {
            float got = 0;
            std::memcpy(&got, out.data(), 4);
            require(std::fabs(got - 3.25f) < 1e-5f, "constant float32 mipmap drifted");
        } else if (pf == MTLPixelFormatR16Float || pf == MTLPixelFormatRG16Float) {
            uint16_t bits = 0;
            std::memcpy(&bits, out.data(), 2);
            require(std::fabs(float(std::bit_cast<_Float16>(bits)) - 2.5f) < 1e-3f, "constant float16 mipmap drifted");
        }
    }
    // Also check RGBA32Float with non-constant values.
    {
        observedMipDispatches.clear();
        auto* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:8 height:8 mipmapped:YES];
        d.mipmapLevelCount = 4;
        d.storageMode = MTLStorageModeShared;
        auto t = [device newTextureWithDescriptor:d];
        std::vector<float> src(8 * 8 * 4);
        for (uint32_t i = 0; i < 64; ++i) {
            src[i * 4 + 0] = float(i);
            src[i * 4 + 1] = -2.0f * float(i);
            src[i * 4 + 2] = 0.5f;
            src[i * 4 + 3] = 1.0f;
        }
        [t replaceRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0 withBytes:src.data() bytesPerRow:8 * 16];
        auto cmd = [queue commandBuffer];
        auto enc = [cmd blitCommandEncoder];
        [enc generateMipmapsForTexture:t];
        [enc endEncoding];
        finish(cmd);
        std::array<float, 4> lvl3{};
        [t getBytes:lvl3.data() bytesPerRow:16 fromRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:3];
        require(std::fabs(lvl3[0] - 31.5f) < 1e-4f && std::fabs(lvl3[1] - -63.0f) < 1e-4f &&
                std::fabs(lvl3[2] - 0.5f) < 1e-4f && std::fabs(lvl3[3] - 1.0f) < 1e-4f,
                "RGBA32Float 1x1 top mip mismatch");
    }
    printf("Mipmaps RGBA8 64x64 (4 levels): maxDiff=%d LSB + 11 extra filterable formats passed\n", maxDiff);
}

void mipmapOddCase(id<MTLDevice> device, NSString* fixturesDir)
{
    initMipmapReference(fixturesDir);
    auto queue = [device newCommandQueue];
    // (2) Odd dimensions: 37x19 -> 18x9 -> 9x4 -> 4x2 -> 2x1 -> 1x1 (6 levels).
    auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                    width:37 height:19 mipmapped:YES];
    desc.storageMode = MTLStorageModeShared;
    desc.allowGPUOptimizedContents = NO;
    auto tex = [device newTextureWithDescriptor:desc];
    require(tex != nil && tex.mipmapLevelCount == 6, "37x19 must have 6 mip levels");

    std::vector<uint8_t> level0(37 * 19 * 4);
    for (uint32_t y = 0; y < 19; ++y) {
        for (uint32_t x = 0; x < 37; ++x) {
            const size_t o = (y * 37 + x) * 4;
            level0[o + 0] = uint8_t((x * 7 + y * 13) & 255);
            level0[o + 1] = uint8_t((x * 23 + y * 5 + 17) & 255);
            // Put bright signal on the trailing odd column (x=36) and row (y=18).
            level0[o + 2] = (x == 36 || y == 18) ? 255 : 12;
            level0[o + 3] = uint8_t(255 - ((x + y * 3) & 255));
        }
    }
    [tex replaceRegion:MTLRegionMake2D(0, 0, 37, 19) mipmapLevel:0 withBytes:level0.data() bytesPerRow:37 * 4];

    auto cb = [queue commandBuffer];
    auto blit = [cb blitCommandEncoder];
    [blit generateMipmapsForTexture:tex];
    [blit endEncoding];
    finish(cb);

    constexpr std::array<std::pair<uint32_t, uint32_t>, 6> dims{{{37, 19}, {18, 9}, {9, 4}, {4, 2}, {2, 1}, {1, 1}}};
    require(observedMipDispatches.size() == 5, "37x19 odd mip chain must emit 5 dispatches");
    for (size_t i = 0; i < 5; ++i) {
        const auto& p = observedMipDispatches[i].params;
        require(p.src_w == dims[i].first && p.src_h == dims[i].second &&
                p.dst_w == dims[i + 1].first && p.dst_h == dims[i + 1].second,
                "odd mip chain level dimensions mismatch");
        if (i > 0)
            require(observedMipDispatches[i].barrier, "odd mip chain missing inter-level barrier");
    }

    // Cross-check against both the CPU Apple-filter reference and Apple Metal generateMipmapsForTexture:.
    id<MTLTexture> appleTex = [mipRefQueue.device newTextureWithDescriptor:desc];
    [appleTex replaceRegion:MTLRegionMake2D(0, 0, 37, 19) mipmapLevel:0 withBytes:level0.data() bytesPerRow:37 * 4];
    id<MTLCommandBuffer> appleCb = [mipRefQueue commandBuffer];
    id<MTLBlitCommandEncoder> appleBlit = [appleCb blitCommandEncoder];
    [appleBlit generateMipmapsForTexture:appleTex];
    [appleBlit endEncoding];
    finish(appleCb);

    std::vector<uint8_t> prev = level0;
    int maxCpuDiff = 0, maxAppleDiff = 0;
    for (size_t lvl = 1; lvl < dims.size(); ++lvl) {
        const auto [sw, sh] = dims[lvl - 1];
        const auto [dw, dh] = dims[lvl];
        std::vector<uint8_t> got(dw * dh * 4), appleGot(dw * dh * 4);
        [tex getBytes:got.data() bytesPerRow:dw * 4 fromRegion:MTLRegionMake2D(0, 0, dw, dh) mipmapLevel:lvl];
        [appleTex getBytes:appleGot.data() bytesPerRow:dw * 4 fromRegion:MTLRegionMake2D(0, 0, dw, dh) mipmapLevel:lvl];
        auto ref = cpuDownsampleRgba8(prev, sw, sh, dw, dh, false);
        for (size_t j = 0; j < got.size(); ++j) {
            maxCpuDiff = std::max(maxCpuDiff, std::abs(int(got[j]) - int(ref[j])));
            maxAppleDiff = std::max(maxAppleDiff, std::abs(int(got[j]) - int(appleGot[j])));
        }
        require(maxCpuDiff <= 1, "odd mipmap exceeded 1 LSB vs CPU reference");
        require(maxAppleDiff <= 1, "odd mipmap exceeded 1 LSB vs Apple Metal reference");
        prev = std::move(ref);
    }
    printf("Mipmaps odd 37x19->18x9->9x4->4x2->2x1->1x1: maxCpuDiff=%d maxAppleDiff=%d LSB\n",
           maxCpuDiff, maxAppleDiff);
}

void mipmapSrgbCase(id<MTLDevice> device)
{
    auto queue = [device newCommandQueue];
    // (3) sRGB formats (RGBA8Unorm_sRGB and BGRA8Unorm_sRGB): RGB filtered in linear space, alpha linear.
    int maxDiff = 0;
    for (MTLPixelFormat pf : {MTLPixelFormatRGBA8Unorm_sRGB, MTLPixelFormatBGRA8Unorm_sRGB}) {
        observedMipDispatches.clear();
        auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf width:64 height:64 mipmapped:YES];
        desc.mipmapLevelCount = 4;
        desc.storageMode = MTLStorageModeShared;
        desc.allowGPUOptimizedContents = NO;
        auto tex = [device newTextureWithDescriptor:desc];
        require(tex != nil, "allocate sRGB mipmap texture");
        std::vector<uint8_t> level0(64 * 64 * 4);
        for (uint32_t y = 0; y < 64; ++y) {
            for (uint32_t x = 0; x < 64; ++x) {
                const size_t o = (y * 64 + x) * 4;
                if (x < 32 && y < 32) {
                    // Pure 0/255 checkerboard: linear average is 0.5 -> sRGB ~188, whereas naive gamma average is 128.
                    const uint8_t hi = ((x + y) & 1) ? 255 : 0;
                    level0[o + 0] = hi;
                    level0[o + 1] = hi;
                    level0[o + 2] = hi;
                    level0[o + 3] = hi; // Alpha is NOT sRGB -> averages to 128!
                } else {
                    level0[o + 0] = uint8_t((x * 4) & 255);
                    level0[o + 1] = uint8_t((y * 4) & 255);
                    level0[o + 2] = uint8_t(((x + y) * 3) & 255);
                    level0[o + 3] = uint8_t((x * 7 + y) & 255);
                }
            }
        }
        [tex replaceRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0 withBytes:level0.data() bytesPerRow:64 * 4];
        auto cb = [queue commandBuffer];
        auto blit = [cb blitCommandEncoder];
        [blit generateMipmapsForTexture:tex];
        [blit endEncoding];
        finish(cb);
        require(observedMipDispatches.size() == 3 && observedMipDispatches[0].params.format == 4u,
                "sRGB texture did not select sRGB linear-space kernel format");

        std::vector<uint8_t> prev = level0;
        for (uint32_t lvl = 1; lvl < 4; ++lvl) {
            const uint32_t sw = 64u >> (lvl - 1), dw = 64u >> lvl;
            std::vector<uint8_t> got(dw * dw * 4);
            [tex getBytes:got.data() bytesPerRow:dw * 4 fromRegion:MTLRegionMake2D(0, 0, dw, dw) mipmapLevel:lvl];
            auto ref = cpuDownsampleRgba8(prev, sw, sw, dw, dw, true);
            if (lvl == 1) {
                // Verify checkerboard pixel (0,0): RGB must be ~188 (linear), alpha must be ~128 (linear).
                require(std::abs(int(got[0]) - 188) <= 1 && std::abs(int(got[1]) - 188) <= 1 &&
                        std::abs(int(got[2]) - 188) <= 1 && std::abs(int(got[3]) - 128) <= 1,
                        "sRGB checkerboard did not filter RGB in linear space and alpha linearly");
            }
            for (size_t j = 0; j < got.size(); ++j)
                maxDiff = std::max(maxDiff, std::abs(int(got[j]) - int(ref[j])));
            require(maxDiff <= 1, "sRGB mipmap exceeded 1 LSB against linear-space CPU reference");
            prev = std::move(ref);
        }
    }
    printf("Mipmaps sRGB (RGBA8_sRGB + BGRA8_sRGB): checkerboard RGB=188 A=128, maxDiff=%d LSB\n", maxDiff);
}

void mipmapArrayCase(id<MTLDevice> device)
{
    auto queue = [device newCommandQueue];
    observedMipDispatches.clear();
    // (4) 2D array texture: 4 slices x 4 levels = 12 dispatches; verify every slice independently.
    constexpr uint32_t slices = 4, side0 = 32, levels = 4;
    auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                    width:side0 height:side0 mipmapped:YES];
    desc.textureType = MTLTextureType2DArray;
    desc.arrayLength = slices;
    desc.mipmapLevelCount = levels;
    desc.storageMode = MTLStorageModeShared;
    desc.allowGPUOptimizedContents = NO;
    auto tex = [device newTextureWithDescriptor:desc];
    require(tex != nil && tex.textureType == MTLTextureType2DArray && tex.arrayLength == slices,
            "allocate 2D array mipmap texture");

    std::vector<std::vector<uint8_t>> slicePrev(slices);
    for (uint32_t s = 0; s < slices; ++s) {
        slicePrev[s].resize(side0 * side0 * 4);
        for (uint32_t y = 0; y < side0; ++y) {
            for (uint32_t x = 0; x < side0; ++x) {
                const size_t o = (y * side0 + x) * 4;
                slicePrev[s][o + 0] = uint8_t((s * 60 + x * 3) & 255);
                slicePrev[s][o + 1] = uint8_t((s * 40 + y * 5) & 255);
                slicePrev[s][o + 2] = uint8_t((240 - s * 55 + ((x ^ y) & 15)) & 255);
                slicePrev[s][o + 3] = uint8_t(50 + s * 50);
            }
        }
        [tex replaceRegion:MTLRegionMake2D(0, 0, side0, side0) mipmapLevel:0 slice:s
                 withBytes:slicePrev[s].data() bytesPerRow:side0 * 4 bytesPerImage:side0 * side0 * 4];
        for (uint32_t lvl = 1; lvl < levels; ++lvl) {
            const uint32_t side = side0 >> lvl;
            std::vector<uint8_t> poison(side * side * 4, uint8_t(0xee ^ s));
            [tex replaceRegion:MTLRegionMake2D(0, 0, side, side) mipmapLevel:lvl slice:s
                     withBytes:poison.data() bytesPerRow:side * 4 bytesPerImage:side * side * 4];
        }
    }

    auto cb = [queue commandBuffer];
    auto blit = [cb blitCommandEncoder];
    [blit generateMipmapsForTexture:tex];
    [blit endEncoding];
    finish(cb);

    require(observedMipDispatches.size() == (levels - 1) * slices, "2D array mip dispatch count mismatch");
    for (uint32_t lvl = 1; lvl < levels; ++lvl) {
        const size_t base = size_t(lvl - 1) * slices;
        if (lvl > 1)
            require(observedMipDispatches[base].barrier, "2D array missing inter-level barrier");
        // All slices at a given level must target distinct non-overlapping destinations.
        for (uint32_t a = 0; a < slices; ++a)
            for (uint32_t b = a + 1; b < slices; ++b)
                require(observedMipDispatches[base + a].dstPtr != observedMipDispatches[base + b].dstPtr,
                        "2D array slices aliased destination address");
    }

    int maxDiff = 0;
    for (uint32_t lvl = 1; lvl < levels; ++lvl) {
        const uint32_t sw = side0 >> (lvl - 1), dw = side0 >> lvl;
        for (uint32_t s = 0; s < slices; ++s) {
            std::vector<uint8_t> got(dw * dw * 4);
            [tex getBytes:got.data() bytesPerRow:dw * 4 bytesPerImage:dw * dw * 4
               fromRegion:MTLRegionMake2D(0, 0, dw, dw) mipmapLevel:lvl slice:s];
            auto ref = cpuDownsampleRgba8(slicePrev[s], sw, sw, dw, dw, false);
            for (size_t j = 0; j < got.size(); ++j)
                maxDiff = std::max(maxDiff, std::abs(int(got[j]) - int(ref[j])));
            require(maxDiff <= 1, "2D array slice mipmap exceeded 1 LSB vs CPU reference");
            slicePrev[s] = std::move(ref);
        }
    }
    printf("Mipmaps 2D array (%u slices x %u levels): %zu dispatches, maxDiff=%d LSB\n",
           slices, levels, observedMipDispatches.size(), maxDiff);
}

void mipmapRgba16fCase(id<MTLDevice> device)
{
    auto queue = [device newCommandQueue];
    // (5) RGBA16F 64x64 4 levels, including HDR (>1.0) and negative values.
    auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                    width:64 height:64 mipmapped:YES];
    desc.mipmapLevelCount = 4;
    desc.storageMode = MTLStorageModeShared;
    auto tex = [device newTextureWithDescriptor:desc];
    require(tex != nil, "allocate RGBA16F mipmap texture");

    std::vector<uint16_t> level0(64 * 64 * 4);
    for (uint32_t y = 0; y < 64; ++y) {
        for (uint32_t x = 0; x < 64; ++x) {
            const size_t o = (y * 64 + x) * 4;
            const _Float16 r = _Float16(0.25f * float(x) - 4.0f);       // negative and HDR (> 1)
            const _Float16 g = _Float16(1.5f + 0.125f * float(y));       // HDR range [1.5, 9.375]
            const _Float16 b = _Float16(((x + y) & 1) ? 12.0f : -2.0f);  // high-contrast signed HDR
            const _Float16 a = _Float16(float((x ^ y) & 15) / 15.0f);
            level0[o + 0] = std::bit_cast<uint16_t>(r);
            level0[o + 1] = std::bit_cast<uint16_t>(g);
            level0[o + 2] = std::bit_cast<uint16_t>(b);
            level0[o + 3] = std::bit_cast<uint16_t>(a);
        }
    }
    [tex replaceRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0 withBytes:level0.data() bytesPerRow:64 * 8];

    auto cb = [queue commandBuffer];
    auto blit = [cb blitCommandEncoder];
    [blit generateMipmapsForTexture:tex];
    [blit endEncoding];
    finish(cb);

    require(observedMipDispatches.size() == 3 && observedMipDispatches[0].params.format == 10u,
            "RGBA16F did not emit 3 dispatches with format=10");

    std::vector<uint16_t> prev = level0;
    float maxErr = 0.0f;
    for (uint32_t lvl = 1; lvl < 4; ++lvl) {
        const uint32_t sw = 64u >> (lvl - 1), dw = 64u >> lvl;
        std::vector<uint16_t> got(dw * dw * 4);
        [tex getBytes:got.data() bytesPerRow:dw * 8 fromRegion:MTLRegionMake2D(0, 0, dw, dw) mipmapLevel:lvl];
        auto ref = cpuDownsampleRgba16f(prev, sw, sw, dw, dw);
        for (size_t j = 0; j < got.size(); ++j) {
            const float g = float(std::bit_cast<_Float16>(got[j]));
            const float r = float(std::bit_cast<_Float16>(ref[j]));
            maxErr = std::max(maxErr, std::fabs(g - r));
            require(std::abs(int(got[j]) - int(ref[j])) <= 1 || std::fabs(g - r) <= 1e-3f,
                    "RGBA16F mipmap exceeded 1 half-ULP tolerance");
        }
        // Verify HDR and negative values survived without [0,1] clamping.
        const float topB = float(std::bit_cast<_Float16>(got[2]));
        require(std::fabs(topB - 5.0f) < 0.05f, "RGBA16F HDR value was clamped or corrupted");
        prev = std::move(ref);
    }
    printf("Mipmaps RGBA16F 64x64 (4 levels, HDR+signed): maxErr=%.6f\n", maxErr);
}

// A non-power-of-two chain crossing submission boundaries within a level.
// All slices share the parameter allocation, but never a destination.
void mipmapSplitCase(id<MTLDevice> device)
{
    constexpr unsigned slices = 65;
    auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                    width:37 height:19 mipmapped:YES];
    desc.textureType = MTLTextureType2DArray;
    desc.arrayLength = slices;
    desc.storageMode = MTLStorageModeShared;
    desc.allowGPUOptimizedContents = NO;
    auto tex = [device newTextureWithDescriptor:desc];
    require(tex && tex.mipmapLevelCount == 6, "allocate odd array");
    std::vector<std::vector<uint8_t>> inputs(slices);
    for (unsigned slice = 0; slice < slices; ++slice) {
        auto& pixels = inputs[slice];
        pixels.resize(37 * 19 * 4);
        for (unsigned i = 0; i < pixels.size(); ++i)
            pixels[i] = uint8_t(i * 17 + slice * 23 + (i / 148 == 18 || (i / 4) % 37 == 36 ? 91 : 0));
        [tex replaceRegion:MTLRegionMake2D(0, 0, 37, 19) mipmapLevel:0 slice:slice
                 withBytes:pixels.data() bytesPerRow:148 bytesPerImage:pixels.size()];
    }
    observedMipDispatches.clear();
    auto cb = [[device newCommandQueue] commandBuffer];
    auto enc = [cb blitCommandEncoder];
    [enc generateMipmapsForTexture:tex];
    [enc endEncoding];
    finish(cb);
    require(observedMipDispatches.size() == 5 * slices, "missing split array work");
    unsigned w = 37, h = 19;
    for (unsigned level = 1; level < 6; ++level) {
        const auto dw = std::max(1u, w / 2), dh = std::max(1u, h / 2);
        for (unsigned slice = 0; slice < slices; ++slice) {
            auto& prev = inputs[slice];
            auto ref = cpuDownsampleRgba8(prev, w, h, dw, dh, false);
            std::vector<uint8_t> got(ref.size());
            [tex getBytes:got.data() bytesPerRow:dw * 4 bytesPerImage:got.size()
               fromRegion:MTLRegionMake2D(0, 0, dw, dh) mipmapLevel:level slice:slice];
            for (size_t i = 0; i < ref.size(); ++i)
                require(std::abs(int(got[i]) - int(ref[i])) <= 1, "odd array split mip value");
            prev = std::move(ref);
        }
        w = dw;
        h = dh;
    }
    puts("Mipmaps 37x19 array passed, 325 dispatches across 65 slices");
}

void mipmapNoopCase(id<MTLDevice> device)
{
    auto queue = [device newCommandQueue];
    // (6) mipmapLevelCount == 1: must emit ZERO GPU commands (for both 2D and 2D-array).
    for (MTLTextureType type : {MTLTextureType2D, MTLTextureType2DArray}) {
        auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                        width:32 height:32 mipmapped:NO];
        desc.textureType = type;
        desc.arrayLength = type == MTLTextureType2DArray ? 3 : 1;
        desc.mipmapLevelCount = 1;
        desc.storageMode = MTLStorageModeShared;
        auto tex = [device newTextureWithDescriptor:desc];
        require(tex != nil && tex.mipmapLevelCount == 1, "allocate single-level texture");
        const auto before = readStats();
        auto cb = [queue commandBuffer];
        auto blit = [cb blitCommandEncoder];
        [blit generateMipmapsForTexture:tex];
        [blit endEncoding];
        finish(cb);
        const auto after = readStats();
        require(after.compute == before.compute && after.dispatches == before.dispatches &&
                after.blits == before.blits && after.inlineBlits == before.inlineBlits &&
                after.renders == before.renders && after.retired == before.retired,
                "mipmapLevelCount == 1 emitted GPU commands");
    }
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                  width:1 height:1 mipmapped:NO];
    auto tex = [device newTextureWithDescriptor:desc];
    require(tex != nil, "allocate single-level integer texture");
    const auto before = readStats();
    auto cb = [queue commandBuffer];
    auto blit = [cb blitCommandEncoder];
    [blit generateMipmapsForTexture:tex];
    [blit endEncoding];
    finish(cb);
    require(readStats().retired == before.retired, "single-level integer texture emitted work");
    puts("Mipmaps mipmapLevelCount=1: zero GPU commands emitted for 2D and 2D-array");
}

void mipmapLifetimeCase(id<MTLDevice> device)
{
    // Race the first pipeline use on separate encoders. Drop the caller's
    // heap, texture and upload references before committing any commands.
    symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion")(completeMipmapDispatch<true>);
    constexpr unsigned count = 4;
    std::array<id<MTLCommandBuffer>, count> commands;
    std::array<id<MTLBuffer>, count> results;
    auto queue = [device newCommandQueue];
    for (unsigned i = 0; i < count; ++i) {
        commands[i] = [queue commandBuffer];
        results[i] = [device newBufferWithLength:8 options:shared];
    }
    dispatch_apply(count, DISPATCH_APPLY_AUTO, ^(size_t index) {
        @autoreleasepool {
            auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                          width:8 height:8 mipmapped:YES];
            desc.storageMode = MTLStorageModeShared;
            const auto allocation = [device heapTextureSizeAndAlignWithDescriptor:desc];
            auto hd = [MTLHeapDescriptor new];
            hd.type = MTLHeapTypePlacement;
            hd.storageMode = MTLStorageModeShared;
            hd.size = allocation.align + allocation.size;
            auto heap = [device newHeapWithDescriptor:hd];
            auto tex = [heap newTextureWithDescriptor:desc offset:allocation.align];
            auto blit = [commands[index] blitCommandEncoder];
            for (unsigned pass = 0; pass < 2; ++pass) {
                auto input = [device newBufferWithLength:256 options:shared];
                if (input)
                    std::memset(input.contents, 19 + index + 100 * pass, input.length);
                [blit copyFromBuffer:input sourceOffset:0 sourceBytesPerRow:32 sourceBytesPerImage:256
                          sourceSize:MTLSizeMake(8, 8, 1) toTexture:tex destinationSlice:0 destinationLevel:0
                   destinationOrigin:MTLOriginMake(0, 0, 0)];
                [blit generateMipmapsForTexture:tex];
                [blit copyFromTexture:tex sourceSlice:0 sourceLevel:3 sourceOrigin:MTLOriginMake(0, 0, 0)
                           sourceSize:MTLSizeMake(1, 1, 1) toBuffer:results[index] destinationOffset:pass * 4
               destinationBytesPerRow:4 destinationBytesPerImage:4];
            }
            [blit endEncoding];
        }
    });
    for (auto cb : commands)
        [cb commit];
    for (unsigned i = 0; i < count; ++i) {
        [commands[i] waitUntilCompleted];
        require(commands[i].status == MTLCommandBufferStatusCompleted && results[i],
                "parallel mipmap command failed");
        for (unsigned j = 0; j < 8; ++j)
            require(static_cast<uint8_t*>(results[i].contents)[j] == 19 + i + 100 * (j / 4),
                    "mipmaps lost a heap placement or reordered two chains");
    }
    require(observedMipDispatches.size() == count * 6, "incomplete parallel mip chains");
    puts("Mipmaps concurrent encoding and heap lifetime passed");
}

void mipmapRefuseCase(id<MTLDevice> device)
{
    auto queue = [device newCommandQueue];
    // (7a) Integer color formats are now supported (nearest-neighbor matching Apple Metal).
    const std::array<std::pair<MTLPixelFormat, uint32_t>, 4> intFormats{{
        {MTLPixelFormatRGBA8Uint, 4}, {MTLPixelFormatR16Uint, 2},
        {MTLPixelFormatR32Uint, 4}, {MTLPixelFormatR32Sint, 4},
    }};
    for (auto [pf, bpp] : intFormats) {
        auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf width:16 height:16 mipmapped:YES];
        desc.mipmapLevelCount = 3;
        desc.storageMode = MTLStorageModeShared;
        auto tex = [device newTextureWithDescriptor:desc];
        require(tex != nil, "allocate integer texture for mipmap test");
        std::vector<uint8_t> level0(16 * 16 * bpp, 0x3cu);
        std::vector<uint8_t> poison(8 * 8 * bpp, 0xa5u);
        [tex replaceRegion:MTLRegionMake2D(0, 0, 16, 16) mipmapLevel:0 withBytes:level0.data() bytesPerRow:16 * bpp];
        [tex replaceRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:1 withBytes:poison.data() bytesPerRow:8 * bpp];
        auto cb = [queue commandBuffer];
        auto blit = [cb blitCommandEncoder];
        [blit generateMipmapsForTexture:tex];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        require(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil,
                "integer format generateMipmapsForTexture failed");
        std::vector<uint8_t> got(8 * 8 * bpp, 0);
        [tex getBytes:got.data() bytesPerRow:8 * bpp fromRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:1];
        require(got == std::vector<uint8_t>(8 * 8 * bpp, 0x3cu),
                "integer format generateMipmapsForTexture did not populate level 1");
    }
    // (7b) Depth format: skipped cleanly without failing the command buffer, emitting GPU commands,
    //      or logging 'unsupported' on stderr.
    {
        auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                        width:16 height:16 mipmapped:YES];
        desc.mipmapLevelCount = 3;
        desc.storageMode = MTLStorageModePrivate;
        auto tex = [device newTextureWithDescriptor:desc];
        require(tex != nil, "allocate depth texture for mipmap skip test");
        const auto before = readStats();
        auto cb = [queue commandBuffer];
        auto blit = [cb blitCommandEncoder];
        [blit generateMipmapsForTexture:tex];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        const auto after = readStats();
        require(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil,
                "depth generateMipmapsForTexture must not fail the command buffer");
        require(after.compute == before.compute && after.dispatches == before.dispatches &&
                after.retired == before.retired,
                "skipped depth generateMipmapsForTexture submitted GPU commands");
    }
    // Verify the queue remains usable.
    auto fresh = [queue commandBuffer];
    finish(fresh);
    puts("Mipmaps generated 4 integer formats and skipped depth cleanly without failing CB");
}

void mipmapOrderCase(id<MTLDevice> device, id<MTLLibrary> renderShaders)
{
    auto queue = [device newCommandQueue];

    // Part A: upload -> generateMipmaps -> readback inside ONE blit encoder on a Private texture
    //         and on a Heap-backed texture.
    for (bool useHeap : {false, true}) {
        observedMipDispatches.clear();
        auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                        width:16 height:16 mipmapped:YES];
        desc.mipmapLevelCount = 4;
        desc.storageMode = useHeap ? MTLStorageModeShared : MTLStorageModePrivate;
        desc.allowGPUOptimizedContents = NO;
        id<MTLTexture> tex = nil;
        id<MTLHeap> heap = nil;
        if (useHeap) {
            const auto sz = [device heapTextureSizeAndAlignWithDescriptor:desc];
            auto* hd = [MTLHeapDescriptor new];
            hd.type = MTLHeapTypeAutomatic;
            hd.storageMode = MTLStorageModeShared;
            hd.size = std::max<NSUInteger>(sz.size * 2, 65536);
            heap = [device newHeapWithDescriptor:hd];
            require(heap != nil, "allocate heap for mipmap texture");
            tex = [heap newTextureWithDescriptor:desc];
        } else {
            tex = [device newTextureWithDescriptor:desc];
        }
        require(tex != nil, "allocate ordered mipmap texture");

        std::vector<uint8_t> srcPixels(16 * 16 * 4);
        for (uint32_t y = 0; y < 16; ++y)
            for (uint32_t x = 0; x < 16; ++x) {
                const size_t o = (y * 16 + x) * 4;
                srcPixels[o + 0] = uint8_t((x * 16) & 255);
                srcPixels[o + 1] = uint8_t((y * 16) & 255);
                srcPixels[o + 2] = 200;
                srcPixels[o + 3] = 255;
            }
        auto upload = [device newBufferWithBytes:srcPixels.data() length:srcPixels.size() options:shared];
        auto readback = [device newBufferWithLength:4 * 4 * 4 options:shared];
        std::memset(readback.contents, 0x33, readback.length);

        const auto before = readStats();
        auto cb = [queue commandBuffer];
        auto blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:upload sourceOffset:0 sourceBytesPerRow:16 * 4 sourceBytesPerImage:srcPixels.size()
                  sourceSize:MTLSizeMake(16, 16, 1) toTexture:tex destinationSlice:0 destinationLevel:0
           destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit generateMipmapsForTexture:tex];
        [blit copyFromTexture:tex sourceSlice:0 sourceLevel:2 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(4, 4, 1) toBuffer:readback destinationOffset:0
       destinationBytesPerRow:4 * 4 destinationBytesPerImage:4 * 4 * 4];
        [blit endEncoding];
        finish(cb);
        const auto after = readStats();
        // Exact retirement order: blit (2) -> compute/mipmaps (1) -> blit (2) = 0x212.
        require((after.order & 0xfffu) == 0x212u, "in-encoder blit -> mipmaps -> blit retired out of order");
        auto lvl1 = cpuDownsampleRgba8(srcPixels, 16, 16, 8, 8, false);
        auto lvl2 = cpuDownsampleRgba8(lvl1, 8, 8, 4, 4, false);
        const auto* got = static_cast<const uint8_t*>(readback.contents);
        for (size_t j = 0; j < lvl2.size(); ++j)
            require(std::abs(int(got[j]) - int(lvl2[j])) <= 1, "ordered readback level 2 mismatch");
    }

    // Part B: render pass -> generateMipmaps -> readback blit in ONE command buffer.
    {
        observedMipDispatches.clear();
        auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                        width:32 height:32 mipmapped:YES];
        desc.mipmapLevelCount = 3;
        desc.storageMode = MTLStorageModeShared;
        desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        auto target = [device newTextureWithDescriptor:desc];
        auto readback = [device newBufferWithLength:8 * 8 * 4 options:shared];
        const auto before = readStats();
        auto cb = [queue commandBuffer];
        encodeRender(device, cb, renderShaders, target, false, false, false);
        auto blit = [cb blitCommandEncoder];
        [blit generateMipmapsForTexture:target];
        [blit copyFromTexture:target sourceSlice:0 sourceLevel:2 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(8, 8, 1) toBuffer:readback destinationOffset:0
       destinationBytesPerRow:8 * 4 destinationBytesPerImage:8 * 8 * 4];
        [blit endEncoding];
        finish(cb);
        const auto after = readStats();
        require(after.renders == before.renders + 1 && after.compute == before.compute + 1 &&
                after.blits == before.blits + 1 && (after.order & 0xfffu) == 0x312u,
                "render -> mipmaps -> readback blit did not retire in exact 0x312 order");
    }
    puts("Mipmaps ordering: private+heap blit->mipmaps->blit (0x212) and render->mipmaps->blit (0x312) passed");
}
struct DMCaseMode {
    std::string_view name, base;
    DirectHostMode mode;
    bool stub;
    unsigned rejectOn;
    bool loss;
};

decltype(&dmTrace) dmReadTrace;
decltype(&dmExpectLayoutKeyed) dmSetLayout;
void (*dmSetSingleLayout)(uint32_t, uint32_t, const uint8_t*);
decltype(&dmNotifyLoss) dmLoseConnection;

#include "DirectHostCases.inc"
} // namespace

int main(int argc, char** argv)
{
    @autoreleasepool {
        try {
            if (argc == 3 && std::string_view(argv[1]) == "--apple-graph") {
                auto apple = MTLCreateSystemDefaultDevice();
                require(apple != nil, "need Apple Metal for the MPSGraph reference");
                mpsTileCase(apple, argv[2]);
                return 0;
            }
            require(argc == 6, "usage: direct-bundle-host BUNDLE RENDER-METALLIB COMPUTE-METALLIB GENERIC-METALLIB CASE");
            const std::string_view scenario = argv[5];
            const auto* dm = dmMode(scenario == "fbf-capability-truth" ? "dm-91-fbf-capability-truth" : scenario);
            require(!scenario.starts_with("dm-") || dm, "unknown Direct host case or mode");
            const bool scanout = scenario == "bgra" || scenario == "hdr" || scenario == "msaa";
            constexpr std::string_view cyclesPrefix = "cycles-";
            const bool cycles = scenario.starts_with(cyclesPrefix);
            const bool spare = scenario == "spare-native" || scenario == "spare-limited" || scenario == "spare-client";
            const bool hybrid = [NSFileManager.defaultManager fileExistsAtPath:
                [@(argv[1]) stringByAppendingPathComponent:@"Contents/MacOS/libvulkan_freedreno.dylib"]];
            // hybrid-default: rows 2/3 ship the Direct device for every program but WindowServer.
            const bool legacy = scenario == "hybrid-master" ||
                                scenario == "hybrid-render-disabled" ||
                                scenario == "icb-shareable" || (cycles && hybrid) || spare;
            if (spare) {
                require(hybrid, "the compositor spare test requires the installed hybrid");
                setprogname(scenario == "spare-client" ? "PianoGpuBench" : "WindowServer");
            }
            if (cycles)
                setprogname(argv[5] + cyclesPrefix.size());
            auto setup = symbol<decltype(&piano_phase3_host_setup)>("piano_phase3_host_setup");
            hostStats = symbol<decltype(&piano_phase3_host_stats)>("piano_phase3_host_stats");
            offer = symbol<decltype(&piano_phase3_host_offer)>("piano_phase3_host_offer");
            if (dm) {
                const int status = dm->stub ? setenv("NMB_DEVICE_BASE_NSOBJECT", "1", 1) :
                                              unsetenv("NMB_DEVICE_BASE_NSOBJECT");
                require(status == 0, "select Direct host superclass");
                auto dmSetup = symbol<decltype(&::dmHostSetup)>("dmHostSetup");
                require(dmSetup(dm->mode, dm->rejectOn, dm->loss), "configure unopened Direct host mock");
                dmReadTrace = symbol<decltype(&::dmTrace)>("dmTrace");
                dmSetLayout = symbol<decltype(&::dmExpectLayoutKeyed)>("dmExpectLayoutKeyed");
                dmSetSingleLayout = symbol<void (*)(uint32_t, uint32_t, const uint8_t*)>("dmExpectLayout");
                dmLoseConnection = symbol<decltype(&::dmNotifyLoss)>("dmNotifyLoss");
            } else if (scenario.starts_with("retire-event-")) {
                const auto configure = symbol<decltype(&::dmHostSetup)>("dmHostSetup");
                require(configure(DirectHostMode::retire_event, 0, true), "configure retirement mock");
            } else {
                setup(scenario == "rt-fuse" ? DirectHostMode::no_rt : scanout ? DirectHostMode::scanout : legacy ? DirectHostMode::legacy :
                  scenario == "render-timeout-recovery" || scenario == "blit-timeout-recovery" ? DirectHostMode::retire_event :
                  scenario.ends_with("-timeout-recovery") || scenario == "depth2-prefix-timeout" ||
                  scenario == "a8-upload-timeout" ? DirectHostMode::timeout_once :
                  scenario == "parked-loss" ? DirectHostMode::offline :
                  scenario == "window-discard" ? DirectHostMode::discard_first_compute :
                  scenario == "timeout" || scenario.ends_with("-timeout") ? DirectHostMode::timeout :
                  scenario == "pipeline-busy" || scenario == "window-busy" || scenario == "window-joined-busy" ?
                      DirectHostMode::single_slot :
                  scenario == "depth2-prefix" ? DirectHostMode::two_slot :
                  scenario == "batched" || scenario == "pipeline" || scenario == "window" ||
                  scenario == "window-joined" || scenario == "render-scheduled" ? DirectHostMode::hold_fence :
                  scenario == "stage1-scheduled" ? DirectHostMode::stage1_window : DirectHostMode::native);
            }
            NSString* executable = [@(argv[1]) stringByAppendingPathComponent:@"Contents/MacOS/NativeAdrenoMetal"];
            auto* plugin = dlopen(executable.fileSystemRepresentation, RTLD_LOCAL | RTLD_NOW);
            require(plugin != nullptr, plugin ? "" : dlerror());
            Class principal = NSClassFromString(@"NativeAdrenoMetalDevice");
            require(principal != Nil, "bundle principal class");
            id<MTLDevice> device = [[principal alloc] initWithAcceleratorPort:hostService];
            if (scenario == "master") {
                require(!device && !readStats().openAttempts && !readStats().icdLoads, "pure master switch opened a driver");
                puts("Pure master switch performed zero accelerator opens and zero ICD loads");
                return 0;
            }
            require(device != nil, "open c179 bundle over fake PianoA830");
            if (spare)
                compositorSpareCase(device, scenario);
            if (cycles)
                cyclesCase(device, hybrid, scenario.substr(cyclesPrefix.size()));
            if (scenario == "cycles-Blender")
                cyclesSubmission(device, argv[4], hybrid);
            if (scenario == "icb-shareable")
                icbShareableCase(device, argv[4]);
            if (legacy) {
                const auto stats = readStats();
                require(![device.name isEqualToString:@"Piano A830 Direct (Apple Metal)"] && stats.opens == stats.closes + 1 && icdMapped(),
                        "hybrid master switch did not select the legacy device");
                puts("Hybrid legacy device opened with a single live accelerator connection");
                return 0;
            }
            require((cycles || [device.name isEqualToString:@"Piano A830 Direct (Apple Metal)"]) && device.registryID == hostService + 1,
                    "bundle did not expose the native Metal device");
            auto second = symbol<decltype(&piano_phase3_host_second_open_refused)>("piano_phase3_host_second_open_refused");
            require(second() && readStats().openAttempts == 1, "second native GPU open reached IOKit");
            if (dm) {
                Class base = dm->stub ? NSObject.class : objc_getClass("_MTLDevice");
                require(base && class_getSuperclass(object_getClass(device)) == base,
                        "Direct host case opened the wrong device superclass");
                require(dmRun(dm->base, device, argv), "unknown Direct host case");
                const auto stats = readStats();
                require(stats.opens == 1 && stats.closes == 0 && stats.icdLoads == 0 && stats.legacy == 0 &&
                        !icdMapped(), "Direct host case changed the accelerator connection or loaded Vulkan");
                printf("%s: superclass=%s, one open, zero ICD loads\n", argv[5], class_getName(base));
                return 0;
            }
            if (cycles) {
                finish([[device newCommandQueue] commandBuffer]);
            } else if (scenario == "rt" || scenario == "rt-fuse") {
                rayTracingCase(device, @(argv[1]), [@(argv[3]) stringByDeletingLastPathComponent], scenario == "rt");
            } else if (scenario == "real-mtldevice") {
                registrationCase(device);
                finish([[device newCommandQueue] commandBuffer]);
            } else if (scenario == "native-event-port") {
                nativeSharedEventPortCase(device);
            } else if (scenario == "texture-types") {
                textureTypesCase(device);
                copyBetweenPassesCase(device);
            } else if (scenario == "texture-storage") {
                textureStorageCase(device);
            } else if (scenario == "texture-arrays") {
                textureArrayCase(device);
            } else if (scenario == "texture-sample") {
                textureSampleCase(device);
            } else if (scenario == "video-planes") {
                planeCase(device);
            } else if (scenario == "selector-trace") {
                selectorTraceCase(device);
            } else if (scenario == "device-answers") {
                deviceAnswersCase(device);
                wsSpiCase(device);
            } else if (scenario == "target-arch") {
                targetArchCase(device);
            } else if (scenario == "ws-spi") {
                wsSpiCase(device);
            } else if (scenario == "completion-queue") {
                completionQueueCase(device);
            } else if (scenario == "commit-submitted") {
                withinTwoSeconds(^{ commitAndWaitUntilSubmittedCase(device); });
            } else if (scenario == "render-scheduled") {
                renderSurfaceSubmissionCase(device);
            } else if (scenario == "stage1-scheduled") {
                stage1ScheduledCase(device, plugin);
            } else if (scenario == "retire-event-schedule-order") {
                retireScheduledOrderCase(device);
            } else if (scenario == "retire-worker-pool") {
                retireWorkerPoolCase(device);
            } else if (scenario.starts_with("retire-event-")) {
                renderRetirementCase(device, plugin, scenario);
            } else if (scenario == "parked-loss") {
                withinTwoSeconds(^{ parkedLossCase(device); });
            } else if (scenario == "deallocator-wait") {
                withinTwoSeconds(^{ deallocatorWaitCase(device); });
            } else if (scenario == "fence-prefix") {
                withinTwoSeconds(^{ fencePrefixCase(device); });
            } else if (scenario == "render-binding-wait") {
                withinTwoSeconds(^{ renderBindingWaitCase(device); });
            } else if (scenario == "parked-timeouts") {
                withinTwoSeconds(^{ parkedTimeoutCase(device); });
            } else if (scenario == "fence") {
                fenceCase(device);
            } else if (scenario == "resource-wait") {
                resourceWaitUntilCompleteCase(device);
            } else if (scenario == "ci-innergors-dag") {
                coreImageInnerGorSDAGCase(device);
            } else if (scenario == "ci-mps-blur-wholepath") {
                coreImageMPSBlurWholePathCase(device);
            } else if (scenario == "fat-metallib") {
                fatMetallibCase(device, argv[3]);   // gb71_compute.metallib: built by every build, unlike the render tests
            } else if (scenario == "missing-selector-log") {
                missingSelectorCase(device);
            } else if (scenario == "async-wait-selectors") {
                asyncWaitSelectorsCase(device);
            } else if (scenario == "encoder-object-selectors") {
                encoderObjectSelectorsCase(device);
            } else if (scenario == "protocol-selectors") {
                protocolSelectorsCase(device);
            } else if (scenario == "missing-selector-subclass") {
                missingSelectorSubclassCase(device);
            } else if (scenario == "missing-command-real" || scenario == "missing-command-stub") {
                missingCommandSelectorCase(device, scenario == "missing-command-real");
            } else if (scenario == "xr10") {
                xrCase(device, library(device, argv[2]));
            } else if (scenario == "a8") {
                glyphCase(device, argv[2]);
            } else if (scenario == "a8-upload-timeout") {
                glyphUploadTimeoutCase(device, library(device, argv[2]));
            } else if (scenario == "render-timeout-recovery") {
                renderTimeoutRecoveryCase(device, library(device, argv[2]), plugin);
            } else if (scenario == "compute-timeout-recovery" || scenario == "blit-timeout-recovery") {
                const bool blit = scenario == "blit-timeout-recovery";
                computeBlitTimeoutRecoveryCase(device, blit ? nil : library(device, argv[4]), blit);
            } else if (scenario == "rb-stencil") {
                rbStencilCase(device, library(device, argv[2]));
            } else if (scenario == "ios-usecount") {
                iosurfaceUseCountCase(device);
            } else if (scenario == "ios-churn") {
                iosChurnCase(device, library(device, argv[2]));
            } else if (scenario == "ws-capture") {
                wsCaptureCase(device, library(device, argv[2]));
            } else if (scenario == "ca-lut" || scenario == "ca-lut-sample") {
                lutCase(device, scenario == "ca-lut-sample");
            } else if (scenario == "texture-view-format") {
                textureViewFormatCase(device, library(device, argv[2]));
            } else if (scenario == "texture-view-r8") {
                textureViewR8Case(device, library(device, argv[2]));
            } else if (scenario == "texture-view-sampler") {
                textureViewSamplerCase(device, library(device, argv[2]));
            } else if (scenario == "texture-view-compute-array") {
                textureViewComputeArrayCase(device, library(device, argv[2]));
            } else if (scenario == "texture-view-subresource") {
                textureViewSubresourceCase(device, library(device, argv[2]));
            } else if (scenario == "texture-view-render") {
                textureViewRenderCase(device, library(device, argv[2]));
            } else if (scenario == "texture-view-resolve-span") {
                textureViewResolveSpanCase(device);
            } else if (scenario == "texture-view-iosurface") {
                textureViewIOSurfaceCase(device);
            } else if (scenario == "texture-view-lifetime") {
                textureViewLifetimeCase(device);
            } else if (scenario == "texture-view-nested-root") {
                textureViewNestedRootCase(device);
            } else if (scenario == "texture-view-volume") {
                textureViewVolumeCase(device);
            } else if (scenario == "drawable") {
                drawableCase(device);
            } else if (scenario == "large-buffer") {
                largeBufferCase(device);
            } else if (scenario == "pure-default" || scenario == "hybrid-default") {
                finish([[device newCommandQueue] commandBuffer]);
                puts(scenario == "pure-default" ? "Pure Direct opened without opt-in environment variables"
                                                : "Hybrid opened the Direct device without opt-in environment variables");
            } else if (scenario == "source") {
                sourceCase(device);
            } else if (scenario == "subgroup-budget") {
                subgroupBudgetCase(device);
            } else if (scenario == "heaps") {
                heapCase(device, library(device, argv[4]));
            } else if (scenario == "heaps-view-identity") {
                heapViewIdentityCase(device);
            } else if (scenario == "icb-direct" || scenario == "icb-compute" || scenario == "icb-barrier") {
                icbStreamCase(device, library(device, argv[3]), scenario);
            } else if (scenario == "icb-range") {
                icbRangeCase(device, library(device, argv[3]));
            } else if (scenario == "icb-imageblock") {
                icbImageblockCase(device);
            } else if (scenario == "icb-masked") {
                icbMaskedCase(device, library(device, argv[3]));
            } else if (scenario == "icb-blit") {
                icbBlitCase(device, library(device, argv[3]));
            } else if (scenario == "icb-blit-deallocator") {
                icbBlitDeallocatorCase(device);
            } else if (scenario == "icb-render") {
                icbRenderCase(device, library(device, argv[2]));
            } else if (scenario == "unbound-bindings") {
                unboundBindingsCase(device);
            } else if (scenario == "icb-invalid") {
                icbInvalidCase(device);
            } else if (scenario == "binding-reuse" || scenario == "binding-heap") {
                bindingReuseCase(device, scenario == "binding-heap");
            } else if (scenario == "hazard-offset") {
                heapOffsetCase(device, library(device, argv[3]));
            } else if (scenario == "hazard-serial" || scenario == "hazard-concurrent") {
                hazardCase(device, library(device, argv[3]),
                           scenario == "hazard-serial" ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent);
            } else if (scenario.starts_with("window")) {
                windowCase(device, library(device, argv[4]), scenario);
            } else if (scenario == "depth2-prefix" || scenario == "depth1-drain" ||
                       scenario == "depth2-prefix-timeout" || scenario == "depth4-default-stream") {
                depthPrefixCase(device, library(device, argv[3]), scenario);
            } else if (scenario == "fences") {
                fencesCase(device, library(device, argv[2]), library(device, argv[3]));
            } else if (scenario == "fences-private") {
                auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                width:64 height:32 mipmapped:NO];
                desc.storageMode = MTLStorageModePrivate;
                desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                auto target = [device newTextureWithDescriptor:desc];
                require(target && target.storageMode == MTLStorageModePrivate, "allocate private fence render target");
                fencesCase(device, library(device, argv[2]), library(device, argv[3]), target);
            } else if (scenario == "fences-nowait-plain" || scenario == "fences-nowait-update") {
                fencesNoWaitCase(device, library(device, argv[3]), scenario == "fences-nowait-update");
            } else if (scenario.starts_with("pipeline")) {
                pipelinedCase(device, library(device, argv[4]), scenario);
            } else if (scenario == "batched") {
                batchedCase(device, library(device, argv[4]));
            } else if (scenario == "scratch" || scenario == "isolate") {
                scratchCase(device, scenario == "isolate");
            } else if (scenario == "vector-triad-source") {
                vectorTriadCase(device);
            } else if (scenario == "mps-convolution") {
                mpsConvolutionCase(device);
            } else if (scenario == "mps-edge" || scenario == "mps-depthwise") {
                mpsTileCase(device, scenario);
            } else if (scenario == "mps-matrix") {
                mpsMatrixCase(device);
            } else if (scenario == "mps-super-resolution") {
                mpsSuperResolutionCase(device);
            } else if (scenario == "render-arguments") {
                renderArgumentCase(device, library(device, argv[2]));
            } else if (scenario == "dynamic") {
                dynamicLibraryCase(device);
            } else if (scenario == "functions") {
                functionTableCase(device);
            } else if (scenario == "arguments") {
                argumentCase(device);
            } else if (scenario == "linked") {
                linkedCase(device);
            } else if (scenario == "gpu-times") {
                gpuTimesCase(device);
            } else if (scenario == "gpu-times-render") {
                renderGpuTimesCase(device);
            } else if (scenario == "generic-private") {
                computeFixture(device, library(device, argv[4]), @"generic_private", 1);
                puts("AIR address space 8 private-pointer dispatch retired through Direct compute");
            } else if (scenario == "enqueue") {
                enqueueCase(device);
            } else if (scenario == "mipmaps-lifetime") {
                mipmapLifetimeCase(device);
            } else if (scenario == "mipmaps-cpu") {
                symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion")(completeMipmapDispatch<true>);
                mipmapRgba8Case(device);
                mipmapSplitCase(device);
                mipmapSrgbCase(device);
                mipmapArrayCase(device);
                observedMipDispatches.clear();
                mipmapRgba16fCase(device);
                mipmapOrderCase(device, library(device, argv[2]));
            } else if (scenario == "mipmaps-rgba8") {
                initMipmapReference([@(argv[3]) stringByDeletingLastPathComponent]);
                mipmapRgba8Case(device);
            } else if (scenario == "mipmaps-odd") {
                mipmapOddCase(device, [@(argv[3]) stringByDeletingLastPathComponent]);
            } else if (scenario == "mipmaps-srgb") {
                initMipmapReference([@(argv[3]) stringByDeletingLastPathComponent]);
                mipmapSrgbCase(device);
            } else if (scenario == "mipmaps-array") {
                initMipmapReference([@(argv[3]) stringByDeletingLastPathComponent]);
                mipmapArrayCase(device);
            } else if (scenario == "mipmaps-rgba16f") {
                initMipmapReference([@(argv[3]) stringByDeletingLastPathComponent]);
                mipmapRgba16fCase(device);
            } else if (scenario == "mipmaps-noop") {
                mipmapNoopCase(device);
            } else if (scenario == "mipmaps-refuse") {
                symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion")(completeMipmapDispatch<true>);
                mipmapRefuseCase(device);
            } else if (scenario == "mipmaps-order") {
                initMipmapReference([@(argv[3]) stringByDeletingLastPathComponent]);
                mipmapOrderCase(device, library(device, argv[2]));
            } else if (scenario == "residency-archive" || scenario == "residency-archive-reopen") {
                residencyArchiveCase(device, library(device, argv[2]), library(device, argv[4]),
                                     scenario == "residency-archive");
            } else if (scenario == "unsupported" || scenario == "timeout") {
                rejectedCase(device, scenario == "timeout");
            } else {
                auto shaders = library(device, argv[2]);
                if (scenario == "mixed" || scenario == "hybrid-single-switch")
                    mixedCase(device, shaders, library(device, argv[3]));
                else
                    renderCase(device, shaders, scenario);
            }
            const auto stats = readStats();
            require(stats.opens == 1 && stats.closes == (scenario == "retire-event-close" ? 1u : 0u) &&
                    stats.icdLoads == 0 && stats.legacy == 0,
                    "Direct run opened another connection, loaded the ICD, or submitted Vulkan work");
            require(!icdMapped(), "Vulkan ICD mapped");
            printf("One ABI v6 open; zero Vulkan loads and submissions\n");
            return 0;
        } catch (const std::exception& error) {
            fprintf(stderr, "FAIL %s\n", error.what());
            return 1;
        }
    }
}
