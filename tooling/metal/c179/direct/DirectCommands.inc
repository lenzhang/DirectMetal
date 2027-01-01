/* SPDX-License-Identifier: MIT */
#include "direct_defaults.h"
#include "GpuTiming.hpp"
#include "iokit.hpp"
#include "cache/DirectShaderCache.hpp"
#include "DirectCommandArena.hpp"
#include <array>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <string>
#include <time.h>
#include <type_traits>
#include <unordered_set>
#include <vector>

#include "DirectFrontRecord.inc"

static dispatch_time_t directDeadline()
{
    return dispatch_time(DISPATCH_TIME_NOW, directWaitLimit.count() * NSEC_PER_MSEC);
}
// waitUntilScheduled/waitUntilCompleted wait for the buffer's own work, every step of which is already bounded
// (CPU dependencies 2 s, GPU retire 5 s): a 2 s cap here would return while long GPU work is still running and
// let the caller read unfinished results.
static dispatch_time_t directLongDeadline()
{
    return dispatch_time(DISPATCH_TIME_NOW, directLongWaitLimit.count() * NSEC_PER_MSEC);
}

// A signal, the deadline and device loss race to take the same continuation.
// Leave headroom for error completion before a two-second host wait expires.
static void directWake(uint64_t token, bool expired = false)
{
    auto entry = gDirectDeviceState->parked.extract(token);
    if (!entry.empty())
        entry.mapped()(expired && !gDirectDeviceState->lost);
}

static void directPark(uint64_t token, void (^resume)(bool))
{
    gDirectDeviceState->parked.emplace(token, [resume copy]);
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 1800 * NSEC_PER_MSEC),
                   gDirectDeviceState->worker, ^{ directWake(token, true); });
}

static void directLoseDevice()
{
    auto& state = *gDirectDeviceState;
    if (state.lost.exchange(true))
        return;
    state.backend->transport->abandon();
    state.noCopyImports.close();
    // Finish the failing submit first, preserving its unretired residency.
    // Every resumed command checks loss before it touches the GPU.
    dispatch_async(state.worker, ^{
        auto& parked = gDirectDeviceState->parked;
        while (!parked.empty())
            directWake(parked.begin()->first);
    });
}

// QuartzCore passes an IOSurfaceSharedEventListener to notifyListener:atValue:block:
// (CA::CASharedEvent::force_complete <- IOMFBDisplay::finish_update aborted the
// pad1 S44 WindowServer): that class has no dispatchQueue accessor and keeps its
// queue in the _dispatchQueue ivar. Resolve the listener's queue without sending
// a selector its class may not implement.
static dispatch_queue_t directListenerQueue(id listener)
{
    if ([listener respondsToSelector:@selector(dispatchQueue)]) {
        dispatch_queue_t queue = [listener dispatchQueue];
        if (queue)
            return queue;
    } else if (listener) {
        Ivar ivar = class_getInstanceVariable(object_getClass(listener), "_dispatchQueue");
        if (ivar && ivar_getTypeEncoding(ivar)[0] == '@') {
            // A strong local holds the queue through the read.
            __strong id queue = object_getIvar(listener, ivar);
            if (queue && std::strncmp(object_getClassName(queue), "OS_dispatch_queue",
                                      sizeof("OS_dispatch_queue") - 1) == 0)
                return queue;
        }
    }
    return dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0);
}

@interface NAMDirectSharedEvent : NAMDirectObject <MTLSharedEvent>
@end

// WindowServer round-trips ports for Direct events within the process. The weak
// table preserves the timeline on import without extending the event's lifetime.
[[clang::no_destroy]] static std::mutex gSharedEventPortLock;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wexit-time-destructors"
static NSMapTable<NSNumber *, NAMDirectSharedEvent *> *gSharedEventPorts;
#pragma clang diagnostic pop

@implementation NAMDirectSharedEvent {
    struct Notification {
        dispatch_queue_t queue;
        MTLSharedEventNotificationBlock block;
    };
    std::mutex _mutex;
    std::condition_variable _changed;
    uint64_t _value;
    std::multimap<uint64_t, Notification> _notifications;
    std::map<uint64_t, uint64_t> _workerWaits;
    std::map<uint64_t, uint64_t> _committedSignals;
    mach_port_t _eventPort;
}
- (mach_port_t)eventPort
{
    @synchronized(self) {
        if (!_eventPort) {
            mach_port_t port = MACH_PORT_NULL;
            kern_return_t made = mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE, &port);
            if (made != KERN_SUCCESS) {
                std::fprintf(stderr, "native-metal direct: shared-event receive port refused (%d)\n", made);
                return MACH_PORT_NULL;
            }
            {
                std::lock_guard<std::mutex> lock(gSharedEventPortLock);
                if (!gSharedEventPorts)
                    gSharedEventPorts = [NSMapTable strongToWeakObjectsMapTable];
                [gSharedEventPorts setObject:self forKey:@(port)];
            }
            _eventPort = port;
        }
        mach_port_urefs_t sends = 0;
        kern_return_t made = mach_port_get_refs(mach_task_self(), _eventPort, MACH_PORT_RIGHT_SEND, &sends);
        if (made != KERN_SUCCESS) {
            std::fprintf(stderr, "native-metal direct: shared-event send refs refused (%d)\n", made);
            return MACH_PORT_NULL;
        }
        if (!sends) {
            made = mach_port_insert_right(mach_task_self(), _eventPort, _eventPort, MACH_MSG_TYPE_MAKE_SEND);
            if (made != KERN_SUCCESS) {
                std::fprintf(stderr, "native-metal direct: shared-event send port refused (%d)\n", made);
                return MACH_PORT_NULL;
            }
        }
        return _eventPort;
    }
}
- (void)dealloc
{
    @synchronized(self) {
        if (_eventPort) {
            {
                std::lock_guard<std::mutex> lock(gSharedEventPortLock);
                [gSharedEventPorts removeObjectForKey:@(_eventPort)];
            }
            // Drop the cached send uref before destroying the receive right
            // would turn it into a dead name. A caller may have released it already.
            const auto task = mach_task_self();
            if (mach_port_destruct(task, _eventPort, -1, 0) == KERN_INVALID_RIGHT)
                mach_port_destruct(task, _eventPort, 0, 0);
            _eventPort = MACH_PORT_NULL;
        }
    }
}
- (uint64_t)signaledValue
{
    const std::lock_guard lock(_mutex);
    return _value;
}
- (void)setSignaledValue:(uint64_t)value
{
    if (directrecord::active() && !directrecord::tInternalSignal)
        directrecord::Recorder::shared().with([&](directrecord::Recorder& r) {
            r.lineUnlocked("evset %u %llu", r.refUnlocked(self), (unsigned long long)value);
        });
    {
        const std::lock_guard lock(_mutex);
        if (value <= _value)
            return;
        _value = value;
        auto pending = _notifications.upper_bound(value);
        for (auto it = _notifications.begin(); it != pending; ++it) {
            auto block = it->second.block;
            dispatch_async(it->second.queue, ^{ block(self, value); });
        }
        _notifications.erase(_notifications.begin(), pending);
        for (auto it = _workerWaits.begin(); it != _workerWaits.end();) {
            if (it->second > value) {
                ++it;
                continue;
            }
            const auto token = it->first;
            it = _workerWaits.erase(it);
            dispatch_async(gDirectDeviceState->worker, ^{ directWake(token); });
        }
    }
    _changed.notify_all();
}
- (BOOL)registerWorker:(uint64_t)token atValue:(uint64_t)value
{
    const std::lock_guard lock(_mutex);
    if (_value >= value)
        return NO;
    _workerWaits.emplace(token, value);
    return YES;
}
- (void)removeWorker:(uint64_t)token
{
    const std::lock_guard lock(_mutex);
    _workerWaits.erase(token);
}
- (BOOL)canReachValueFromCommitted:(uint64_t)value
{
    const std::lock_guard lock(_mutex);
    if (_value >= value)
        return YES;
    for (const auto& [token, target] : _committedSignals)
        if (target >= value)
            return YES;
    return NO;
}
- (void)noteCommittedSignal:(uint64_t)value token:(uint64_t)token
{
    const std::lock_guard lock(_mutex);
    auto& current = _committedSignals[token];
    if (value > current)
        current = value;
}
- (void)clearCommittedSignal:(uint64_t)token
{
    const std::lock_guard lock(_mutex);
    _committedSignals.erase(token);
}
- (void)notifyListener:(MTLSharedEventListener*)listener atValue:(uint64_t)value block:(MTLSharedEventNotificationBlock)block
{
    if (!block)
        return;
    const std::lock_guard lock(_mutex);
    auto queue = directListenerQueue(listener);
    if (value <= _value) {
        const uint64_t reached = _value;
        dispatch_async(queue, ^{ block(self, reached); });
    } else {
        _notifications.emplace(value, Notification{queue, [block copy]});
    }
}
- (BOOL)waitUntilSignaledValue:(uint64_t)value timeoutMS:(uint64_t)milliseconds
{
    const auto limit = std::chrono::milliseconds(std::min<uint64_t>(milliseconds, directWaitLimit.count()));
    std::unique_lock lock(_mutex);
    if (_changed.wait_for(lock, limit, [&] { return _value >= value; }))
        return YES;
    lock.unlock();
    if (milliseconds) // A zero timeout is a poll.
        gDirectDeviceState->sharedEvent.timeout();
    return NO;
}
- (MTLSharedEventHandle*)newSharedEventHandle { return nil; }
- (id)IOSurfaceSharedEvent
{
    [self unsupported:_cmd];
    return nil;
}
- (BOOL)supportsRollback { return NO; }
@end

// A producer timeout releases its group, but cannot authorize dependent
// GPU work. One whose job a GPU recovery dropped can: that job is over.
// Finalization writes the outcome before leaving the group.
// The worker reads it only after the group has completed.
struct DirectFencePoint {
    dispatch_group_t group;
    bool failed = false;
    bool externallyGated = false;
};
using DirectFenceRef = std::shared_ptr<DirectFencePoint>;

@interface NAMDirectFence : NAMDirectObject <MTLFence> {
@public
    // Published together under the fence class lock at commit. A group
    // identifies a retirement point without retaining the producing buffer.
    uint64_t producerQueue;
    DirectFenceRef retired;
}
@property(atomic,copy,getter=label,setter=setLabel:) NSString* fenceLabel;
@end

@implementation NAMDirectFence
@synthesize fenceLabel = _fenceLabel;
@end

static char gDirectCompletionQueueKey;
static void directFinishInOrder(dispatch_block_t finish);
static void directEnqueueCleanup(dispatch_block_t cleanup);

static bool directOnExecutionQueue()
{
    const auto& state = *gDirectDeviceState;
    return dispatch_get_specific(&state.worker) || dispatch_get_specific(&state.retirement);
}


static bool directOnInternalSubmitQueue()
{
    return directOnExecutionQueue() ||
           dispatch_get_specific(&gDirectDeviceState->callbacks) != nullptr ||
           dispatch_get_specific(&gDirectCompletionQueueKey) != nullptr ||
           dispatch_get_specific(&gDirectDeviceState->presentation) != nullptr;
}

// Always-on counters for synchronous commitAndWaitUntilSubmitted waits, including
// zero on the periodic BatchStats line when swaps use the display handoff.
struct DirectSubmitWaitStats {
    std::atomic<uint64_t> waits{0};
    std::atomic<uint64_t> total_us{0};
    std::atomic<uint64_t> max_us{0};

    void record(uint64_t start_ns, uint64_t end_ns) noexcept
    {
        const uint64_t wait_us = end_ns > start_ns ? (end_ns - start_ns) / 1000ULL : 0ULL;
        waits.fetch_add(1, std::memory_order_relaxed);
        total_us.fetch_add(wait_us, std::memory_order_relaxed);
        uint64_t prev_max = max_us.load(std::memory_order_relaxed);
        while (wait_us > prev_max &&
               !max_us.compare_exchange_weak(prev_max, wait_us, std::memory_order_relaxed)) {
        }
    }

    void log(os_log_t sink) const noexcept
    {
        os_log(sink, "native-metal direct: submit_waits=%{public}llu submit_wait_us=%{public}llu submit_wait_max_us=%{public}llu",
               (unsigned long long)waits.load(std::memory_order_relaxed),
               (unsigned long long)total_us.load(std::memory_order_relaxed),
               (unsigned long long)max_us.load(std::memory_order_relaxed));
    }
};
static_assert(std::is_trivially_destructible_v<DirectSubmitWaitStats>);
static DirectSubmitWaitStats gDirectSubmitWaitStats;

// The kernel admits display holds by the caller's process name and user: WindowServer alone. NotPrivileged is
// therefore its answer for the life of this process, and no later submit asks again.
static std::atomic<bool> gDirectHoldNotPrivileged{false};
// The kernel does not know shown surfaces (it is from before W-220): no surface counts as a display surface then.
static std::atomic<bool> gDirectShownUnsupported{false};

// Without a kernel that answers SURFACE_SHOWN (0x7007) every WindowServer frame waits for its submission, and the submit ABI version
// does not tell. tooling/k27/check-gpu-abi-match.py reads this string from the plugin and refuses the pair (W-232). It has to leave
// together with the request below.
__attribute__((used)) static const char gDirectNeedsScanoutMarker[] = "piano-a830-needs-scanout=1";

// Hands over what this process draws into the surface; whether that is for the display. Only the kernel sees swaps, and its
// answer is of this moment (NativeAdrenoScanout.h): a surface that was on the display may be a picture's target now.
static bool directSurfaceShown(uint32_t surface)
{
    if (gDirectShownUnsupported.load(std::memory_order_relaxed) || gDirectHoldNotPrivileged.load(std::memory_order_relaxed))
        return false;
    NGPSurface answer{};
    const IOReturn status = gDirectDeviceState->backend->transport->request(
        directHandoffBase + NGP_METHOD_SURFACE_SHOWN, NGPSurface{surface, 0}, answer);
    if (status == kIOReturnUnsupported)
        gDirectShownUnsupported.store(true, std::memory_order_relaxed);
    else if (status == kIOReturnNotPrivileged)
        gDirectHoldNotPrivileged.store(true, std::memory_order_relaxed);
    return status == kIOReturnSuccess && answer.shown;
}

static std::atomic<uint64_t> gRecordingBuffers{0}, gOptionalArrays{0}, gCoveredRangeUpdates{0};
static std::atomic<uint64_t> gRecordingLastLog{0};

extern "C" void piano_direct_recording_stats(uint64_t* buffers, uint64_t* arrays, uint64_t* covered)
{
    *buffers = gRecordingBuffers.load(std::memory_order_relaxed);
    *arrays = gOptionalArrays.load(std::memory_order_relaxed);
    *covered = gCoveredRangeUpdates.load(std::memory_order_relaxed);
}

static void directCountRecordingBuffer() noexcept
{
    if (gRecordingBuffers.fetch_add(1, std::memory_order_relaxed) % 256)
        return;
    const auto now = mach_absolute_time();
    auto previous = gRecordingLastLog.load(std::memory_order_relaxed);
    if (now < previous || native::detail::timing::mach_seconds(now - previous) < 10.0 ||
        !gRecordingLastLog.compare_exchange_strong(previous, now, std::memory_order_relaxed))
        return;
    uint64_t buffers, arrays, covered;
    piano_direct_recording_stats(&buffers, &arrays, &covered);
    static os_log_t log = os_log_create("com.unixnu.piano.direct", "recording");
    os_log(log, "native-metal direct: recording_buffers=%{public}llu optional_arrays=%{public}llu "
                "covered_range_updates=%{public}llu",
           (unsigned long long)buffers, (unsigned long long)arrays, (unsigned long long)covered);
}

@class NAMDirectQueue;
namespace gpu_timing = native::detail::timing;
#include "DirectScheduleStats.inc"
#include "DirectStats.inc"

static gpu_timing::ClockSample directCompletionClockSample()
{
    auto& state = *gDirectDeviceState;
    std::lock_guard lock(state.completionClockMutex);
    const auto now = mach_continuous_time();
    gpu_timing::ClockSample pair;
    const auto status = state.completionClock.get(*state.backend->transport, now, pair);
    const auto stats = state.completionClock.stats();
    if ((stats.hits + stats.refreshes - 1) % 256 == 0 &&
        gpu_timing::mach_seconds(now - state.completionClockLastLog) >= 10.0) {
        state.completionClockLastLog = now;
        static os_log_t log = os_log_create("com.unixnu.piano.direct", "timing");
        os_log(log, "native-metal direct: clock_cache_hits=%{public}llu clock_refreshes=%{public}llu "
                    "get_timestamp_calls=%{public}llu",
               (unsigned long long)stats.hits, (unsigned long long)stats.refreshes,
               (unsigned long long)stats.queries);
    }
    if (status != kIOReturnSuccess)
        std::fprintf(stderr, "native-metal direct: GPU clock sample failed (0x%x)\n", unsigned(status));
    return pair;
}

using DirectGpuTiming = gpu_timing::EndpointRecords;

struct DirectTextureUpload {
    size_t dispatch;
    render::Blit copy;
};

// What a residency set holds at one moment: its allocations, kept alive, and their memory. Residency is an
// allocation's, not one object's: every texture on that memory is reachable through an argument buffer
// (DirectArgumentTextures).
struct DirectResidentMemory {
    NSArray<id<MTLAllocation>>* allocations;
    std::vector<DirectRange> ranges;
};
// A command buffer's sets are its own and its queue's as they stand at its commit. What is added, removed or attached
// later is not its business, on the worker neither.
struct DirectResidentSet {
    std::shared_ptr<const DirectResidentMemory> memory;
    bool queue;   // a set of the queue, not of the command buffer
};
static DirectRange directAllocationRange(id allocation);
static bool directIsHeap(id object);

// The argument buffers of a kernel, for the statistics of its lookups. The application may write them until it commits.
struct DirectBoundArguments { NAMDirectBuffer* buffer; NSData* bytes; uint64_t offset; };
struct DirectKernelLookups {
    struct Bound { uint32_t index; DirectBoundArguments at; };
    std::shared_ptr<const DirectArgumentHandles> handles;
    std::vector<Bound> buffers;
    std::shared_ptr<const native::ArgumentResources> found;
    uint32_t recordId = 0;
};
static void directCountKernelLookups(const DirectKernelLookups& kernel);

// A compute task of a command buffer: the merged work of some encoders, or the replay of an indirect command buffer.
struct DirectComputeTask {
    native::Engine::Batch batch;
    std::vector<render::Blit> copies;           // batch.blits, for the render queue
    std::vector<DirectTextureUpload> uploads;   // in the order of their dispatches
    std::vector<DirectSceneRef> scenes;
    dispatch_block_t replay = nil;              // instead of a batch: one dispatch for the places below
    // Passes the commit puts between two dispatches, by the index of the second: after an encoder that ends there, and
    // before one that starts there. Recorded copies between the two encoders keep their place between these.
    struct Cut { DirectAddedPasses after, before; };
    std::map<size_t, Cut> cuts;
    std::deque<native::Engine::Batch> pieces;   // the batch, cut: kept until the command buffer drops its tasks

    bool changed() const { return !cuts.empty() || !uploads.empty(); }
    void run();
};

@class NAMDirectComputeEncoder;
// What the kernels of one encoder take from argument buffers. The encoder's own declarations name some textures; which
// others are resident through a heap, shared memory or a residency set is settled at the commit (DirectResidency.inc).
struct DirectEncoderLookups {
    struct Place {
        std::shared_ptr<DirectComputeTask> task;
        size_t dispatch;
    };
    struct Kernel {
        std::shared_ptr<native::ArgumentResources> found;
        NSSet* declared;
        Place at;
        bool writes;   // the kernel can store to a texture of an argument buffer
    };
    struct Replay {
        NAMDirectComputeEncoder* encoder;   // runs the commands after the commit
        NSSet* declared;
    };
    std::vector<Kernel> kernels;
    std::vector<Replay> replays;
    Place first, last;   // of the encoder's dispatches, kernels without lookups included; `last` is behind the last one
    DirectLinearShadowCache shadows;

    // `count` recorded dispatches of the encoder went into `task`, from `base` on.
    void place(const std::shared_ptr<DirectComputeTask>& task, size_t base, size_t count)
    {
        if (!first.task)
            first = {task, base};
        last = {task, base + count};
        for (auto kernel = kernels.rbegin(); kernel != kernels.rend() && !kernel->at.task; ++kernel)
            kernel->at = {task, base + kernel->at.dispatch};
    }
};
// The same of a render pass, by stage. The sets are what its replay reads: named resources, and from the commit on also
// every texture they or a residency set make reachable.
struct DirectPassLookups {
    NSArray<NSMutableSet*>* declared;
    std::array<bool, 2> stages;
    std::vector<DirectRange> attachments;
    std::shared_ptr<DirectRenderLink> link;
};
class DirectReach;

@interface NAMDirectResidencySet : NAMDirectObject <MTLResidencySet>
- (BOOL)directHeapContainsResource:(const void*)resourcePtr;
// Made once per change of the set: a queue's set can hold thousands of allocations.
- (std::shared_ptr<const DirectResidentMemory>)residentMemory;
@end

struct DirectHeapCBMatch {
    bool inflight = false;
    bool uncommitted = false;
    std::string detail;
    const void* residencyPtr = nullptr;
};

@interface NAMDirectBinaryArchive : NAMDirectObject <MTLBinaryArchive>
- (std::shared_ptr<const native::DirectCachedShader>)shaderForKey:(const native::DirectShaderKey&)key;
- (BOOL)loadURL:(NSURL*)url error:(NSError**)error;
@end

// What Metal tells the blocks of addSynchronizationNotification:, its own structure.
struct DirectSynchronization {
    enum Kind : uint32_t { Barrier, EncoderEnd, Commit, Abandoned } kind;
    uint64_t scope = 0;                                          // a barrier's: a scope or a list of resources
    const id<MTLResource> __unsafe_unretained* resources = nullptr;
    uint64_t count = 0;
};
static_assert(sizeof(DirectSynchronization) == 32 && offsetof(DirectSynchronization, scope) == 8);
using DirectSynchronizationHandler = BOOL (^)(id<MTLCommandBuffer>, const DirectSynchronization*);

@interface NAMDirectCommandBuffer : NAMDirectObject <MTLCommandBuffer> {
@public
    bool _heapTracked;
    uint64_t _coveredRangeUpdates;
    // The front-end recorder (DirectFrontRecord.inc) records this buffer; set once when the queue makes it.
    bool _recording;
    bool _recordSync;
}
@property(nonatomic,strong) NAMDirectQueue* queue;
- (void)fail:(NSString*)reason;
- (void)failWith:(const std::exception&)error;
- (void)fail:(NSString*)reason accounting:(piano::direct::FailureReason)kind detail:(const char*)detail;
- (void)lookUp:(DirectPassLookups&&)pass;   // from a render encoder that ends, before its task
- (std::shared_ptr<const DirectReach>)settleLookups;   // at the commit (DirectResidency.inc)
- (BOOL)singleCompute;
- (BOOL)joinsRenderBatch;
- (NSArray<NAMDirectCommandBuffer*>*)runRenderFollowers;
- (void)linkScheduleOrder;
- (void)markScheduled;
- (void)markSubmitted;
- (void)finishExecution;
- (BOOL)renderCompletionReady;
- (const render::RenderCompletion*)renderCompletion;
- (unsigned)scheduleBoundaryCohort;
- (std::optional<uint64_t>)retiredGpuEndpoint;
- (void)noteRetirementWithGroupEnd:(std::optional<uint64_t>)end;
- (BOOL)retireSubmittedRenderAtDeadline:(BOOL)expired;
- (void)publishRenderPresents;
- (void)finishExecutionAt:(gpu_timing::ClockSample)clock;
- (void)releaseOwnersAndDispatchCompletion;
- (BOOL)beginEncoder;
- (void)endEncoder:(void (^)(void))task;
- (void)endRenderEncoder:(void (^)(void))task link:(const std::shared_ptr<DirectRenderLink>&)link;
- (std::shared_ptr<render::IndexSnapshots>)indexSnapshots;
// The recorded render calls of this command buffer, released with its other references at retire.
- (std::shared_ptr<piano::direct::DirectCommandArena>)commandArena;
- (void)endComputeEncoder:(native::Engine::Batch&&)batch uploads:(std::vector<DirectTextureUpload>&&)uploads
            writebacks:(std::vector<render::Blit>&&)writebacks trailingBarrier:(BOOL)barrier
               lookups:(const std::shared_ptr<DirectEncoderLookups>&)lookups;
- (void)endBlitEncoder:(std::vector<render::Blit>&&)blits;
- (void)endAccelerationEncoder:(void (^)(void))builds;
// Stage-boundary counter sampling of the encoder just begun (pass descriptor attachments).
- (void)beginPassSampling:(std::shared_ptr<DirectPassSampling>)sampling;
- (void)closePassSampling __attribute__((objc_direct));
- (void)synchronizes:(const DirectSynchronization&)point __attribute__((objc_direct));
- (void)retainResource:(id)resource usage:(MTLResourceUsage)usage;
- (void)holdReference:(id)object;
- (void)trackRange:(const DirectRange&)range write:(bool)write __attribute__((objc_direct));
// The place in the queue of this buffer once it is committed, 0 before and after a failure: what it decodes is there for
// every buffer behind it.
- (std::shared_ptr<std::atomic<uint64_t>>)decodes __attribute__((objc_direct));
- (uint64_t)place __attribute__((objc_direct));
- (void)takePlace:(uint64_t)place __attribute__((objc_direct));
- (void)retainScene:(DirectSceneRef)scene;
- (void)updateFence:(id<MTLFence>)fence;
- (void)waitForFence:(id<MTLFence>)fence;
// Queue diagnostics: policy snapshot, once-only admission credit and per-encoder annotations.
- (void)adoptQueuePolicyRetained:(BOOL)retained errorOptions:(MTLCommandBufferErrorOption)options logState:(id)logState;
- (void)releaseQueueAdmission;
- (NSUInteger)noteEncoderStarted;
- (void)noteEncoderLabel:(NSString*)label ordinal:(NSUInteger)ordinal;
- (void)noteEncoderSignpost:(NSString*)label ordinal:(NSUInteger)ordinal;
- (void)noteEncoderGroupPush:(NSString*)label ordinal:(NSUInteger)ordinal;
- (void)noteEncoderGroupPop:(NSUInteger)ordinal;
- (void)noteEncoderFault:(NSUInteger)ordinal;
- (void)noteEncoderEnded:(NSUInteger)ordinal;
- (DirectHeapCBMatch)directHeapInspectResource:(const void*)resourcePtr
                                         lease:(const void*)leasePtr;
@end

@interface NAMDirectQueue : NAMDirectObject <MTLCommandQueue>
- (BOOL)queueBuffer:(NAMDirectCommandBuffer*)buffer task:(dispatch_block_t)task externallyGated:(BOOL)externallyGated;
- (void)clearRunningExternalGate;
- (void)completedBuffer;
- (dispatch_group_t)linkSchedule:(dispatch_group_t)scheduled;
- (void)configureQueuePolicyWithMax:(NSUInteger)max logState:(id)logState;
- (void)releaseAdmission;
- (NAMDirectCommandBuffer*)takeComputeFollower;
- (NAMDirectCommandBuffer*)takeRenderFollower;
- (dispatch_queue_t)callbackQueue;
- (dispatch_queue_t)scheduledQueue;
- (NSSet<id<MTLResidencySet>>*)residencySets;
- (dstats::StageRing*)stageRing;
- (const std::shared_ptr<native::detail::SubmitQueue>&)submitQueue;
@end

@implementation NAMDirectQueue {
    struct Submission {
        __weak NAMDirectCommandBuffer* buffer;
        dispatch_block_t task;
        bool externallyGated = false;
    };
    std::deque<Submission> _pending;
    uint64_t _places;   // given out: NAMDirectCommandBuffer::_place
    NSMutableSet<id<MTLResidencySet>>* _residencySets;
    bool _running;
    bool _runningExternallyGated;
    uint64_t _hole;
    dispatch_queue_t _completionQueue;
    dispatch_queue_t _submissionQueue;
    dispatch_queue_t _scheduledQueue;
    dispatch_group_t _scheduleTail; // Encode worker only.
    NSUInteger _backgroundGPUPriority;
    NSUInteger _maxCommandBufferCount;
    NSUInteger _admitted;
    NSCondition* _admission;
    BOOL _retainsReferences;
    MTLCommandBufferErrorOption _bufferErrorOptions;
    id _bufferLogState;
    BOOL _statEnabled;
    uint64_t _statLocations;
    uint64_t _statOptions;
    BOOL _profilingEnabled;
    BOOL _executionEnabled;
    BOOL _skipRender;
    int _backgroundTrackingPID;
    NSUInteger _gpuPriority;
    NSMutableArray* _perfSampleHandlers;
    std::shared_ptr<dstats::StageRing> _stageRing; // W-107: this queue's finished buffers
    std::shared_ptr<native::detail::SubmitQueue> _submitQueue; // Whose jobs a GPU recovery drops together.
}
- (dispatch_queue_t)callbackQueue
{
    @synchronized(self) {
        return _completionQueue ?: gDirectDeviceState->callbacks;
    }
}
// Where scheduled handlers run, one after another. Every command queue has its own, once a client has such handlers: like on
// a Mac, one that blocks holds up neither another queue's nor any completed handler of an earlier buffer.
- (dispatch_queue_t)scheduledQueue
{
    @synchronized(self) {
        if (!_scheduledQueue) {
            _scheduledQueue = dispatch_queue_create("org.droidvm.NativeAdrenoMetal.callbacks", DISPATCH_QUEUE_SERIAL);
            dispatch_queue_set_specific(_scheduledQueue, &gDirectDeviceState->callbacks, (__bridge void*)self, nullptr);
        }
        return _scheduledQueue;
    }
}
- (dispatch_queue_t)completionQueue
{
    @synchronized(self) { return _completionQueue; }
}
- (dispatch_queue_t)commitQueue
{
    @synchronized(self) { return _submissionQueue; }
}
- (void)setCompletionQueue:(dispatch_queue_t)queue
{
    @synchronized(self) {
        _completionQueue = queue;
        if (queue)
            dispatch_queue_set_specific(queue, &gDirectCompletionQueueKey, (__bridge void*)queue, nullptr);
    }
}
// Direct serializes all GPU submissions onto gDirectDeviceState->worker so the single
// PianoA830 ring/transport and compute window stay ordered without cross-queue races.
- (void)setSubmissionQueue:(dispatch_queue_t)queue
{
    @synchronized(self) {
        _submissionQueue = queue;
    }
}
- (NSUInteger)getGPUPriority { @synchronized(self) { return _gpuPriority; } }
- (BOOL)setGPUPriority:(NSUInteger)priority
{
    @synchronized(self) { _gpuPriority = priority; }
    return YES;
}
- (BOOL)setGPUPriority:(NSUInteger)priority offset:(unsigned short)offset
{
    (void)offset;
    return [self setGPUPriority:priority];
}
- (NSUInteger)getBackgroundGPUPriority { @synchronized(self) { return _backgroundGPUPriority; } }
- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority
{
    @synchronized(self) {
        _backgroundGPUPriority = priority;
    }
    return YES;
}
- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority offset:(unsigned short)offset
{
    (void)offset;
    return [self setBackgroundGPUPriority:priority];
}
- (NSUInteger)qosLevel { return 2; }
- (NSUInteger)maxCommandBufferCount { return _maxCommandBufferCount ?: 64; }
- (BOOL)isStatEnabled { @synchronized(self) { return _statEnabled; } }
- (uint64_t)getStatLocations { @synchronized(self) { return _statLocations; } }
- (uint64_t)StatLocations { return [self getStatLocations]; }
- (uint64_t)getStatOptions { @synchronized(self) { return _statOptions; } }
- (uint64_t)StatOptions { return [self getStatOptions]; }
- (void)setStatEnabled:(BOOL)enabled { @synchronized(self) { _statEnabled = enabled; } }
- (void)setStatLocations:(uint64_t)locations { @synchronized(self) { _statLocations = locations; } }
- (void)setStatOptions:(uint64_t)options { @synchronized(self) { _statOptions = options; } }
- (BOOL)isProfilingEnabled { @synchronized(self) { return _profilingEnabled; } }
- (void)setProfilingEnabled:(BOOL)enabled { @synchronized(self) { _profilingEnabled = enabled; } }
- (BOOL)executionEnabled { @synchronized(self) { return _executionEnabled; } }
- (void)setExecutionEnabled:(BOOL)enabled { @synchronized(self) { _executionEnabled = enabled; } }
- (BOOL)skipRender { @synchronized(self) { return _skipRender; } }
- (void)setSkipRender:(BOOL)skip { @synchronized(self) { _skipRender = skip; } }
- (int)backgroundTrackingPID { @synchronized(self) { return _backgroundTrackingPID; } }
- (void)setBackgroundTrackingPID:(int)pid { @synchronized(self) { _backgroundTrackingPID = pid; } }
- (BOOL)commitSynchronously { return NO; }
- (BOOL)commitsWithQoS { return NO; }
- (BOOL)disableCrossQueueHazardTracking { return NO; }
- (BOOL)isOpenGLQueue { return NO; }
- (void)insertDebugCaptureBoundary {}
- (void)dispatchAvailableCompletionNotifications {}
- (void)finish
{
    id<MTLCommandBuffer> barrier = [self commandBuffer];
    [barrier commit];
    [barrier waitUntilCompleted];
}
- (void)addInternalResidencySet:(id<MTLResidencySet>)set API_AVAILABLE(macos(15.0), ios(18.0))
{
    [self addResidencySet:set];
}
- (void)addInternalResidencySets:(const id<MTLResidencySet> __unsafe_unretained[])sets count:(NSUInteger)count
    API_AVAILABLE(macos(15.0), ios(18.0))
{
    [self addResidencySets:sets count:count];
}
- (void)removeInternalResidencySet:(id<MTLResidencySet>)set API_AVAILABLE(macos(15.0), ios(18.0))
{
    [self removeResidencySet:set];
}
- (void)removeInternalResidencySets:(const id<MTLResidencySet> __unsafe_unretained[])sets count:(NSUInteger)count
    API_AVAILABLE(macos(15.0), ios(18.0))
{
    [self removeResidencySets:sets count:count];
}
- (void)addPerfSampleHandler:(void (^)(id<MTLCommandBuffer>, NSData*, NSUInteger))handler
{
    if (!handler)
        return;
    @synchronized(self) {
        if (!_perfSampleHandlers)
            _perfSampleHandlers = [NSMutableArray array];
        [_perfSampleHandlers addObject:[handler copy]];
    }
}
- (int)requestCounters:(NSArray*)counters withIndex:(NSUInteger)index
{
    (void)counters;
    (void)index;
    [self unsupported:_cmd];
    return -1;
}
- (instancetype)init
{
    if ((self = [super init])) {
        _retainsReferences = YES;
        _executionEnabled = YES;
        _gpuPriority = 2;
        _submitQueue = std::make_shared<native::detail::SubmitQueue>();
        // Statistics only: a queue the registry cannot take works without a ring.
        try {
            auto ring = std::make_shared<dstats::StageRing>();
            directStatsRegisterQueue(ring);
            _stageRing = std::move(ring);
        } catch (...) {
        }
    }
    return self;
}
- (dstats::StageRing*)stageRing { return _stageRing.get(); }
- (const std::shared_ptr<native::detail::SubmitQueue>&)submitQueue { return _submitQueue; }
- (void)configureQueuePolicyWithMax:(NSUInteger)max logState:(id)logState
{
    _maxCommandBufferCount = max;
    _bufferLogState = logState;
    if (max)
        _admission = [NSCondition new];
}
- (id<MTLLogState>)logState API_AVAILABLE(macos(15.0), ios(18.0))
{
    @synchronized(self) { return _bufferLogState; }
}
// Admission credit: at most maxCommandBufferCount unfinished buffers per queue. Only the thread
// acquiring a buffer ever waits here; the device worker is never blocked by admission, and the
// credit returns exactly once per buffer at its terminal completion or when an uncommitted
// buffer is abandoned (the buffer's once-only release hook).
- (void)admitBuffer
{
    if (!_maxCommandBufferCount)
        return;
    NSCondition* admission = _admission;
    [admission lock];
    while (_admitted >= _maxCommandBufferCount)
        [admission wait];
    ++_admitted;
    [admission unlock];
}
- (void)releaseAdmission
{
    NSCondition* admission = _admission;
    if (!admission)
        return;
    [admission lock];
    if (_admitted)
        --_admitted;
    [admission signal];
    [admission unlock];
}
// A live enqueue reservation may never be committed. Only arm a timer
// when committed work is actually held behind it. Keep the reservation
// for a possible late commit and fail the stranded tasks outside the lock.
- (void)expireHole:(uint64_t)token
{
    std::vector<NAMDirectCommandBuffer*> blocked;
    @synchronized(self) {
        if (_hole != token)
            return;
        _hole = 0;
        if (!_pending.front().buffer) {
            [self advance];
            return;
        }
        for (auto it = _pending.begin(); it != _pending.end();) {
            if (it->task) {
                blocked.push_back(it->buffer);
                it = _pending.erase(it);
            } else {
                ++it;
            }
        }
    }
    if (!gDirectDeviceState->lost)
        gDirectDeviceState->enqueueHole.timeout();
    for (auto* command : blocked)
        [command linkScheduleOrder];
    directFinishInOrder(^{
        for (auto* command : blocked) {
            [command fail:gDirectDeviceState->lost ? @"PianoA830 connection lost" : @"Direct enqueue timed out"];
            [command markScheduled];
            [command finishExecution];
        }
    });
}
- (void)advance
{
    if (_running)
        return;
    while (!_pending.empty()) {
        const auto& next = _pending.front();
        if (!next.task && next.buffer && !gDirectDeviceState->lost) {
            if (!_hole && std::ranges::any_of(_pending, [](const auto& entry) { return entry.task != nil; })) {
                const uint64_t token = _hole = traceObjectID();
                dispatch_async(gDirectDeviceState->worker, ^{
                    if (gDirectDeviceState->lost)
                        [self expireHole:token];
                    else
                        directPark(token, ^(bool) { [self expireHole:token]; });
                });
            }
            return;
        }
        if (_hole) {
            const auto token = _hole;
            _hole = 0;
            dispatch_async(gDirectDeviceState->worker, ^{ gDirectDeviceState->parked.erase(token); });
        }
        if (next.task) {
            _running = true;
            _runningExternallyGated = next.externallyGated;
            dispatch_async(gDirectDeviceState->worker, next.task);
        }
        _pending.pop_front();
        if (_running)
            return;
    }
}
// Called only on the device worker. Claim an already committed, adjacent
// compute buffer without crossing an enqueue hole or another operation.
- (NAMDirectCommandBuffer*)takeComputeFollower
{
    @synchronized(self) {
        if (_pending.empty() || !_pending.front().task)
            return nil;
        auto* next = _pending.front().buffer;
        if (![next singleCompute])
            return nil;
        _pending.pop_front();
        return next;
    }
}
- (NAMDirectCommandBuffer*)takeRenderFollower
{
    @synchronized(self) {
        if (_pending.empty() || !_pending.front().task)
            return nil;
        auto* next = _pending.front().buffer;
        if (![next joinsRenderBatch] || next.error || gDirectDeviceState->lost)
            return nil;
        _pending.pop_front();
        return next;
    }
}
- (void)clearRunningExternalGate
{
    @synchronized(self) {
        _runningExternallyGated = false;
    }
}
- (dispatch_group_t)linkSchedule:(dispatch_group_t)scheduled
{
    return std::exchange(_scheduleTail, scheduled);
}
- (void)completedBuffer
{
    @synchronized(self) {
        _running = false;
        _runningExternallyGated = false;
        [self advance];
    }
}
- (BOOL)queueBuffer:(NAMDirectCommandBuffer*)buffer task:(dispatch_block_t)task externallyGated:(BOOL)externallyGated
{
    @synchronized(self) {
        auto entry = std::ranges::find_if(_pending, [&](const auto& submit) { return submit.buffer == buffer; });
        bool gatedAhead = _running && _runningExternallyGated;
        for (auto it = _pending.begin(); it != entry && !gatedAhead; ++it)
            if ((!it->task && it->buffer) || it->externallyGated)
                gatedAhead = true;
        const bool ownGated = externallyGated;
        const bool gated = ownGated || gatedAhead;
        if (entry == _pending.end()) {
            [buffer takePlace:++_places];
            _pending.push_back({buffer, task, ownGated});
        } else {
            entry->task = task;
            entry->externallyGated = ownGated;
        }
        [self advance];
        return gated;
    }
}
- (id<MTLCommandBuffer>)commandBuffer
{
    [self admitBuffer];
    auto* buffer = [NAMDirectCommandBuffer new];
    buffer.device = self.device;
    buffer.queue = self;
    [buffer adoptQueuePolicyRetained:_retainsReferences errorOptions:_bufferErrorOptions logState:_bufferLogState];
    return buffer;
}
- (id<MTLCommandBuffer>)commandBufferWithUnretainedReferences
{
    [self admitBuffer];
    auto* buffer = [NAMDirectCommandBuffer new];
    buffer.device = self.device;
    buffer.queue = self;
    [buffer adoptQueuePolicyRetained:NO errorOptions:_bufferErrorOptions logState:_bufferLogState];
    return buffer;
}
- (id<MTLCommandBuffer>)commandBufferWithDescriptor:(MTLCommandBufferDescriptor*)descriptor
{
    [self admitBuffer];
    auto* buffer = [NAMDirectCommandBuffer new];
    buffer.device = self.device;
    buffer.queue = self;
    const BOOL retained = descriptor ? descriptor.retainedReferences : YES;
    const auto options = descriptor ? descriptor.errorOptions : MTLCommandBufferErrorOptionNone;
    id logState = _bufferLogState;
    if (@available(macOS 15.0, *)) {
        if (descriptor.logState)
            logState = descriptor.logState;
    }
    [buffer adoptQueuePolicyRetained:retained errorOptions:options logState:logState];
    return buffer;
}
// The allocations already have backing. Retain declarations and snapshot them
// at commit so removing a set from the queue cannot invalidate submitted work.
- (void)addResidencySet:(id<MTLResidencySet>)residencySet
{
    [self addResidencySets:&residencySet count:1];
}
- (void)addResidencySets:(const id<MTLResidencySet>[])residencySets count:(NSUInteger)count
{
    @synchronized(self) {
        if (!_residencySets)
            _residencySets = [NSMutableSet set];
        for (NSUInteger i = 0; i < count; ++i)
            if (residencySets[i])
                [_residencySets addObject:residencySets[i]];
    }
}
- (void)removeResidencySet:(id<MTLResidencySet>)residencySet
{
    [self removeResidencySets:&residencySet count:1];
}
- (void)removeResidencySets:(const id<MTLResidencySet>[])residencySets count:(NSUInteger)count
{
    // A set can own allocations with user deallocators. Release outside the queue lock.
    __attribute__((objc_precise_lifetime)) NSMutableArray* removed = [NSMutableArray new];
    @synchronized(self) {
        for (NSUInteger i = 0; i < count; ++i) {
            id<MTLResidencySet> set = residencySets[i] ? [_residencySets member:residencySets[i]] : nil;
            if (set) {
                [removed addObject:set];
                [_residencySets removeObject:set];
            }
        }
    }
}
- (NSSet<id<MTLResidencySet>>*)residencySets
{
    @synchronized(self) { return _residencySets.count ? [_residencySets copy] : nil; }
}
@end

static void directRetainHeapLeases(id object, std::vector<std::shared_ptr<void>>& leases,
                                   std::unordered_set<const void*>& seen);

// The command buffer and any unretired GPU work share these references.
// Retire CPU access dependencies before the last resource owner can run a
// deallocator that reads the command's output.
struct DirectMeshMemory;   // DirectMesh.inc
static std::shared_ptr<DirectMeshMemory> directNewMeshMemory();
static NSString* directMeshFailure(DirectMeshMemory& memory);
struct DirectCommandResidency {
    DirectSurfaceUses surfaces;
    std::shared_ptr<DirectMeshMemory> mesh;   // from the first mesh draw on
    NSSet* resources;
    std::vector<DirectResidentSet> resident;
    std::vector<std::shared_ptr<void>> heapLeases;
    std::unordered_set<const void*> heapLeaseKeys;
    native::Engine::Batch pendingBatch;
    NSArray* pendingTasks;
    std::shared_ptr<render::IndexSnapshots> indexSnapshots;
    std::unique_ptr<render::RenderWorkerStats> renderWorkerStats;
    uint64_t serial = 0;

    ~DirectCommandResidency()
    {
        if (renderWorkerStats) {
            const auto& s = *renderWorkerStats;
            const auto indices = indexSnapshots ? indexSnapshots->stats() : render::IndexSnapshots::Stats{};
            const auto pool = gDirectDeviceState->indexSnapshotPool->stats();
            const auto passEnd = [&](DirectPassEnd why) { return (unsigned long long)s.pass_ends[unsigned(why)]; };
            char line[1536];
            std::snprintf(line, sizeof(line), "native-metal direct: render_cb=%llu draws=%llu snapshot_bytes=%zu "
                "kernel_bo_allocs=%llu kernel_bo_imports=%llu kernel_bo_frees=%llu snapshot_bo_allocs=%zu "
                "snapshot_spill_bos=%zu chunks=%llu chunk_attempts=%u chunk_lowerings=%u "
                "ib_retries=%u worker_cpu_us=%llu worker_wall_us=%llu "
                "snapshot_pool_high_water_bytes=%zu snapshot_pool_fallbacks=%zu "
                "pinned_objects=%llu tile_transfer_events=%llu tile_transfer_bytes=%llu "
                "gpu_us=%llu gpu_submissions=%llu gpu_timed_chunks=%llu merged_passes=%llu "
                "direct_index_draws=%llu indexed_batch_calls=%llu "
                "unaligned_index_snapshots=%llu unmappable_index_snapshots=%llu "
                "kernel_calls=%llu kernel_submits=%llu kernel_waits=%llu kernel_polls=%llu "
                "pass_end_last=%llu pass_end_task=%llu pass_end_fence=%llu pass_end_reads=%llu "
                "pass_end_targets=%llu pass_end_refused=%llu pass_end_closed=%llu pass_end_actions=%llu",
                (unsigned long long)s.command_id, (unsigned long long)s.draws, indices.bytes,
                (unsigned long long)s.bo_allocations, (unsigned long long)s.bo_imports,
                (unsigned long long)s.bo_frees, indices.allocations, indices.spills,
                (unsigned long long)s.chunks, s.encoding.attempts, s.encoding.lowered,
                s.encoding.ib_retries, (unsigned long long)(s.cpu_ns / 1000),
                (unsigned long long)(s.wall_ns / 1000), pool.high_water_bytes, pool.fallbacks,
                (unsigned long long)s.pinned_objects, (unsigned long long)s.tile_transfer_events,
                (unsigned long long)s.tile_transfer_bytes,
                (unsigned long long)(s.gpu_ticks * 1000000 / gpu_timing::counter_frequency),
                (unsigned long long)s.gpu_submissions, (unsigned long long)s.gpu_timed_chunks,
                (unsigned long long)s.merged_passes, (unsigned long long)s.direct_index_draws,
                (unsigned long long)s.indexed_batch_calls, (unsigned long long)s.unaligned_index_snapshots,
                (unsigned long long)s.unmappable_index_snapshots, (unsigned long long)s.kernel_calls,
                (unsigned long long)s.kernel_submits, (unsigned long long)s.kernel_waits,
                (unsigned long long)s.kernel_polls, passEnd(DirectPassEnd::last), passEnd(DirectPassEnd::task),
                passEnd(DirectPassEnd::fence), passEnd(DirectPassEnd::reads), passEnd(DirectPassEnd::targets),
                passEnd(DirectPassEnd::refused), passEnd(DirectPassEnd::closed), passEnd(DirectPassEnd::actions));
            static os_log_t log = os_log_create("com.unixnu.piano.direct", "submit");
            os_log(log, "%{public}s", line);
            static const bool hostTest = std::getenv("PIANO_PHASE3_HOST_TMP") != nullptr;
            if (hostTest)
                std::fprintf(stderr, "%s\n", line);
        }
    }

    void retireGpuUses()
    {
        retireAccesses();
        surfaces.release();
    }

    static void release(DirectCommandResidency* residency)
    {
        residency->retireGpuUses();
        if (directOnExecutionQueue())
            directEnqueueCleanup(^{ delete residency; });
        else
            delete residency;
    }

    void retireAccesses()
    {
        if (!serial)
            return;
        auto& state = *gDirectDeviceState;
        {
            const std::lock_guard lock(state.inflightMutex);
            state.inflight.erase(std::exchange(serial, 0));
        }
        state.inflightDone.notify_all();
    }
};

@class NAMDirectEncoder;

// Diagnostic-only weak registries populated strictly while heap=1 tracing is
// armed. Unarmed processes pay only an atomic load + branch. Never drop a
// strong ref while holding this mutex: -dealloc / ~DirectHeapLease lock
// ranges->mutex.
struct DirectHeapTraceSnapshot {
    std::vector<__strong NAMDirectEncoder*> endedEncoders;
    std::vector<__strong NAMDirectCommandBuffer*> commandBuffers;
    std::vector<std::shared_ptr<DirectCommandResidency>> residencies;
};

struct DirectHeapTraceRegistry {
    struct WeakEncoder {
        __weak NAMDirectEncoder* ptr = nil;
    };
    struct WeakCB {
        __weak NAMDirectCommandBuffer* ptr = nil;
    };
    std::mutex mutex;
    std::vector<WeakEncoder> endedEncoders;
    std::vector<WeakCB> commandBuffers;
    std::vector<std::weak_ptr<DirectCommandResidency>> residencies;
    size_t nextEncoderCompact = 64;
    size_t nextCBCompact = 64;
    size_t nextResidencyCompact = 64;
};

[[clang::no_destroy]] static DirectHeapTraceRegistry gDirectHeapTraceRegistry;

static void directHeapTraceRegisterEndedEncoder(NAMDirectEncoder* encoder)
{
    if (!encoder)
        return;
    std::vector<__strong id> keepAlive;
    {
        std::lock_guard lock(gDirectHeapTraceRegistry.mutex);
        auto& list = gDirectHeapTraceRegistry.endedEncoders;
        if (list.size() >= gDirectHeapTraceRegistry.nextEncoderCompact) {
            keepAlive.reserve(list.size());
            size_t write = 0;
            for (size_t i = 0; i < list.size(); ++i) {
                __strong id alive = list[i].ptr;
                if (alive) {
                    keepAlive.push_back(alive);
                    if (write != i)
                        list[write].ptr = alive;
                    ++write;
                }
            }
            list.resize(write);
            gDirectHeapTraceRegistry.nextEncoderCompact = std::max<size_t>(64, list.size() * 2);
        }
        list.push_back({encoder});
    }
}

static void directHeapTraceRegisterCommandBuffer(NAMDirectCommandBuffer* cb)
{
    if (!cb)
        return;
    std::vector<__strong id> keepAlive;
    {
        std::lock_guard lock(gDirectHeapTraceRegistry.mutex);
        auto& list = gDirectHeapTraceRegistry.commandBuffers;
        if (list.size() >= gDirectHeapTraceRegistry.nextCBCompact) {
            keepAlive.reserve(list.size());
            size_t write = 0;
            for (size_t i = 0; i < list.size(); ++i) {
                __strong id alive = list[i].ptr;
                if (alive) {
                    keepAlive.push_back(alive);
                    if (write != i)
                        list[write].ptr = alive;
                    ++write;
                }
            }
            list.resize(write);
            gDirectHeapTraceRegistry.nextCBCompact = std::max<size_t>(64, list.size() * 2);
        }
        list.push_back({cb});
    }
}

static void directHeapTraceRegisterResidencyWeak(std::weak_ptr<DirectCommandResidency> residency)
{
    if (residency.expired())
        return;
    std::lock_guard lock(gDirectHeapTraceRegistry.mutex);
    auto& list = gDirectHeapTraceRegistry.residencies;
    if (list.size() >= gDirectHeapTraceRegistry.nextResidencyCompact) {
        std::erase_if(list, [](const auto& item) { return item.expired(); });
        gDirectHeapTraceRegistry.nextResidencyCompact = std::max<size_t>(64, list.size() * 2);
    }
    list.push_back(std::move(residency));
}

static DirectHeapTraceSnapshot directHeapTraceSnapshot()
{
    DirectHeapTraceSnapshot snap;
    std::lock_guard lock(gDirectHeapTraceRegistry.mutex);
    {
        auto& list = gDirectHeapTraceRegistry.endedEncoders;
        snap.endedEncoders.reserve(list.size());
        size_t write = 0;
        for (size_t i = 0; i < list.size(); ++i) {
            __strong NAMDirectEncoder* alive = list[i].ptr;
            if (alive) {
                snap.endedEncoders.push_back(alive);
                if (write != i)
                    list[write].ptr = alive;
                ++write;
            }
        }
        list.resize(write);
        gDirectHeapTraceRegistry.nextEncoderCompact = std::max<size_t>(64, list.size() * 2);
    }
    {
        auto& list = gDirectHeapTraceRegistry.commandBuffers;
        snap.commandBuffers.reserve(list.size());
        size_t write = 0;
        for (size_t i = 0; i < list.size(); ++i) {
            __strong NAMDirectCommandBuffer* alive = list[i].ptr;
            if (alive) {
                snap.commandBuffers.push_back(alive);
                if (write != i)
                    list[write].ptr = alive;
                ++write;
            }
        }
        list.resize(write);
        gDirectHeapTraceRegistry.nextCBCompact = std::max<size_t>(64, list.size() * 2);
    }
    {
        auto& list = gDirectHeapTraceRegistry.residencies;
        snap.residencies.reserve(list.size());
        size_t write = 0;
        for (size_t i = 0; i < list.size(); ++i) {
            if (auto alive = list[i].lock()) {
                snap.residencies.push_back(std::move(alive));
                if (write != i)
                    list[write] = list[i];
                ++write;
            }
        }
        list.resize(write);
        gDirectHeapTraceRegistry.nextResidencyCompact = std::max<size_t>(64, list.size() * 2);
    }
    return snap;
}

static void directResyncWork(bool drainRender = true)
{
    auto& state = *gDirectDeviceState;
    auto& compute = *state.backend->compute;
    try {
        compute.resync();
    } catch (const std::exception& error) {
        state.computeQueue.observe(error);
        if (compute.lost())
            directLoseDevice();
        throw;
    }
    // Remove the whole prefix's accesses before a batch or task owner can
    // run a deallocator that waits on any alias in the prefix.
    for (const auto& residency : state.pendingComputeResidency)
        if (residency)
            residency->retireAccesses();
    state.pendingComputeResidency = {};
    auto& engine = render::unwrap(state.backend->render);
    try {
        if (drainRender || engine.recovery_pending() || engine.lost())
            engine.resync();
    } catch (const std::exception& error) {
        state.renderFence.observe(error);
        if (engine.lost())
            directLoseDevice();
        throw;
    }
}

// Why the frontend drained pending render work (only drains with work pending
// count): logged beside the per-site WaitFence counts on the BatchStats cadence.
enum class DirectDrainWhy : unsigned { end, task, eventPark, foreignEvent, fenceWait, fencePrefix, windowCompute, error, count };
[[clang::no_destroy]] static std::atomic<uint64_t> gDirectDrains[unsigned(DirectDrainWhy::count)];
static std::atomic<uint64_t> gDirectPresents{0};   // drawable presents published (directLogBatchStats)

static void directDrainPendingRender(DirectDrainWhy why = DirectDrainWhy::end)
{
    if (!gDirectDeviceState || !gDirectDeviceState->backend || !gDirectDeviceState->backend->render)
        return;
    auto& engine = render::unwrap(gDirectDeviceState->backend->render);
    if (!engine.pending_count())
        return;
    ++gDirectDeviceState->renderDrains;
    gDirectDrains[unsigned(why)].fetch_add(1, std::memory_order_relaxed);
    try {
        engine.drain();
    } catch (const std::system_error& error) {
        const auto code = error.code().value();
        if (code == kIOReturnTimeout || code == kIOReturnBusy)
            gDirectDeviceState->renderFence.timeout();
        if (engine.lost())
            directLoseDevice();
        throw;
    } catch (...) {
        if (engine.lost())
            directLoseDevice();
        throw;
    }
}

// Every 10 s, always on: the two per-frame CPU changes at work (W-140), as counts in the window.
//   stream_draws      draws lowered, per binning or rendering stream (typed_draws)
//   static_rebuilds   of those, draws that wrote the pipeline's fixed registers (stream start or another
//                     pipeline state); the others only emitted the per-draw writes
//   rop_rebuilds      of those, draws that wrote the ROP state (stream start or a changed RopState)
//   state_blocks      finished register blocks built: 0 once an app has drawn with its pipelines and states
//   render_encoders   render encoders ended; entries: Metal calls they recorded as arena entries
//   arenas            command buffers whose recording arena was released at retire
//   arena_chunks      chunks those arenas took (about one per arena once the first chunk is sized)
//   arena_mallocs     chunks that came from malloc instead of the pool: the recording's heap allocations
//   arena_kib         bytes the arenas used, KiB
//   snapshots         binding snapshots the encoded passes' draws point to (a draw without one shares the
//                     bindings of the draw before it)
//   pass_mallocs      blocks of render encoders and their pass memory that came from malloc instead of the pool
static void directLogDrawStateArena(double seconds)
{
    struct Window {
        uint64_t draws, statics, rops, encoders, entries, arenas, chunks, mallocs, used, snapshots, passMallocs, blocks;
    };
    static Window previous{};
    const auto e = render::encode_stats();
    const auto a = piano::direct::DirectCommandArena::totals();
    const Window now{e.typed_draws, e.pipeline_static_emits, e.rop_state_emits,
                     gDirectRenderEncoders.load(std::memory_order_relaxed),
                     gDirectRenderEntries.load(std::memory_order_relaxed), a.arenas, a.chunks, a.mallocs, a.used_bytes,
                     e.binding_snapshots, e.pass_memory_mallocs, e.state_blocks_built};
    const auto d = [](uint64_t later, uint64_t earlier) { return (unsigned long long)(later - earlier); };
    char line[512];
    std::snprintf(line, sizeof(line),
                  "native-metal direct: ws_frame_effect window_s=%.1f stream_draws=%llu static_rebuilds=%llu "
                  "rop_rebuilds=%llu render_encoders=%llu entries=%llu arenas=%llu arena_chunks=%llu "
                  "arena_mallocs=%llu arena_kib=%llu snapshots=%llu pass_mallocs=%llu state_blocks=%llu",
                  seconds, d(now.draws, previous.draws), d(now.statics, previous.statics), d(now.rops, previous.rops),
                  d(now.encoders, previous.encoders), d(now.entries, previous.entries), d(now.arenas, previous.arenas),
                  d(now.chunks, previous.chunks), d(now.mallocs, previous.mallocs), d(now.used, previous.used) / 1024,
                  d(now.snapshots, previous.snapshots), d(now.passMallocs, previous.passMallocs),
                  d(now.blocks, previous.blocks));
    static os_log_t log = os_log_create("com.unixnu.piano.direct", "submit");
    os_log(log, "%{public}s", line);
    static const bool hostTest = std::getenv("PIANO_PHASE3_HOST_TMP") != nullptr;
    if (hostTest)
        std::fprintf(stderr, "%s\n", line);
    previous = now;
}

// Stage-boundary sampling (DirectPassSampling). The pass's first task drains earlier render work
// so that the command buffer's endpoint records start empty for this pass; its last task drains
// the pass, publishes the GPU stamps and merges the records back for GPUStartTime / GPUEndTime.
// A 16-byte fill gives the GPU a point in the stream to stamp where the pass has no GPU work of
// its own (an empty pass; before and after acceleration-structure builds).
static void directSampleMarker()
{
    auto& engine = render::unwrap(gDirectDeviceState->backend->render);
    try {
        auto scratch = engine.allocate(64);
        const std::array marker{render::Blit{{}, {scratch, 0, 16}, 16}};
        engine.blit_pipelined(marker, "counter-sample");
    } catch (...) {
        if (engine.lost())
            directLoseDevice();
        throw;
    }
}

static void directBeginSampledPass(DirectPassSampling& sampling, gpu_timing::EndpointRecords& timing)
{
    if (sampling.started)
        return;
    directDrainPendingRender(DirectDrainWhy::task);
    sampling.saved = std::exchange(timing, {});
    sampling.start();
    if (sampling.bracket) {
        directSampleMarker();
        directDrainPendingRender(DirectDrainWhy::task);
    }
}

// The pass's records go back under the command buffer's, for GPUStartTime / GPUEndTime.
static void directRestoreSampledRecords(DirectPassSampling& sampling, gpu_timing::EndpointRecords& timing) noexcept
{
    auto pass = std::exchange(timing, sampling.saved);
    if (!timing.first)
        timing.first = pass.first;
    if (pass.last)
        timing.last = pass.last;
}

static void directEndSampledPass(DirectPassSampling& sampling, gpu_timing::EndpointRecords& timing)
{
    if (!sampling.started)
        return;
    // Render chunks append their records when they retire: drain before asking whether the pass
    // had GPU work of its own.
    directDrainPendingRender(DirectDrainWhy::task);
    if (!timing.first || sampling.bracket) {
        directSampleMarker();
        directDrainPendingRender(DirectDrainWhy::task);
    }
    sampling.publish(timing);
    sampling.started = false;
    directRestoreSampledRecords(sampling, timing);
}

// A task of the pass failed at run time: its begun writes resolve to MTLCounterErrorValue.
static void directAbortSampledPass(DirectPassSampling& sampling, gpu_timing::EndpointRecords& timing) noexcept
{
    if (!sampling.started)
        return;
    sampling.abort();
    directRestoreSampledRecords(sampling, timing);
}

// Closes the open encoder's sampling on every exit of an encoder end. Made and destroyed under the lock that
// ends the encoder: once that is released another thread can begin the next encoder and open its sampling.
struct DirectPassSamplingClose {
    __unsafe_unretained NAMDirectCommandBuffer* commands;
    ~DirectPassSamplingClose() { [commands closePassSampling]; }
};

// Every 10 s: why command buffers became several kernel jobs and the encoding thread's slot waits
// (DirectRenderEngine::batch_stats; pad2 Step 81 Apps grid: ~11 jobs per frame, reason not countable).
static void directLogBatchStats(render::DirectRenderEngine& engine)
{
    static std::atomic<uint64_t> last{0};
    const uint64_t now = mach_absolute_time();
    uint64_t prev = last.load(std::memory_order_relaxed);
    if (prev && native::detail::timing::mach_seconds(now - prev) < 10.0)
        return;
    if (!last.compare_exchange_strong(prev, now, std::memory_order_relaxed))
        return;
    if (!prev)
        return;   // the first call only starts the clock
    directLogDrawStateArena(native::detail::timing::mach_seconds(now - prev));
    static os_log_t log = os_log_create("com.unixnu.piano.direct", "submit");
    directLogBatchStatsLines(engine, log);
}

// The cadence's lines, also printed by the on-demand dump (DirectStats.inc) into its own category.
static void directLogBatchStatsLines(render::DirectRenderEngine& engine, os_log_t log)
{
    const auto s = engine.batch_stats();
    os_log(log, "native-metal direct: batched_jobs=%{public}llu batched_passes=%{public}llu unbatched_passes=%{public}llu "
                "split_cap=%{public}llu split_fence=%{public}llu split_buffers=%{public}llu split_accesses=%{public}llu "
                "split_other=%{public}llu slot_waits=%{public}llu slot_wait_us=%{public}llu "
                "memory_waits=%{public}llu memory_wait_us=%{public}llu kernel_busy=%{public}llu "
                "kernel_busy_wait_us=%{public}llu peak_inflight_jobs=%{public}llu peak_inflight_transient_bytes=%{public}llu "
                "split_memory=%{public}llu split_isolated=%{public}llu incomplete_manifests=%{public}llu "
                "split_staging=%{public}llu staging_waits=%{public}llu batched_blits=%{public}llu "
                "credit_bytes=%{public}llu credit_peak_bytes=%{public}llu overlap_bytes=%{public}llu "
                "kernel_inflight_bytes=%{public}llu pressure=%{public}llu submit_calls=%{public}llu "
                "submit_call_us=%{public}llu submit_call_max_us=%{public}llu kernel_busy_own_over=%{public}llu "
                "batched_computes=%{public}llu split_dispatches=%{public}llu",
           (unsigned long long)s.batched_jobs, (unsigned long long)s.batched_passes, (unsigned long long)s.unbatched_passes,
           (unsigned long long)s.split_cap, (unsigned long long)s.split_fence, (unsigned long long)s.split_buffers,
           (unsigned long long)s.split_accesses, (unsigned long long)s.split_other, (unsigned long long)s.slot_waits,
           (unsigned long long)s.slot_wait_us, (unsigned long long)s.memory_waits, (unsigned long long)s.memory_wait_us,
           (unsigned long long)s.kernel_busy, (unsigned long long)s.kernel_busy_wait_us,
           (unsigned long long)s.peak_inflight_jobs, (unsigned long long)s.peak_inflight_transient_bytes,
           (unsigned long long)s.split_memory, (unsigned long long)s.split_isolated,
           (unsigned long long)s.incomplete_manifests,
           (unsigned long long)s.split_staging, (unsigned long long)s.staging_waits,
           (unsigned long long)s.batched_blits,
           (unsigned long long)s.credit_bytes, (unsigned long long)s.credit_peak_bytes,
           (unsigned long long)s.overlap_bytes, (unsigned long long)s.kernel_inflight_bytes,
           (unsigned long long)s.pressure, (unsigned long long)s.submit_calls,
           (unsigned long long)s.submit_call_us, (unsigned long long)s.submit_call_max_us,
           (unsigned long long)s.kernel_busy_own_over,
           (unsigned long long)s.batched_computes, (unsigned long long)s.split_dispatches);
    os_log(log, "native-metal direct: fence_wait_calls=%{public}llu fence_poll_calls=%{public}llu "
                "transient_allocs=%{public}llu transient_unmaps=%{public}llu transient_pool_hits=%{public}llu "
                "transient_pool_misses=%{public}llu transient_allocation_waits=%{public}llu "
                "command_buffers_failed=%{public}llu",
           (unsigned long long)s.fence_wait_calls, (unsigned long long)s.fence_poll_calls,
           (unsigned long long)s.transient_allocs, (unsigned long long)s.transient_unmaps,
           (unsigned long long)s.transient_pool_hits, (unsigned long long)s.transient_pool_misses,
           (unsigned long long)s.transient_allocation_waits,
           (unsigned long long)piano::direct::failure_count(piano::direct::FailureReason::command_buffer_failed));
    {
        // LRZ stage 1 on the tablet (proof C1 read-back row): accepted passes per decision reason (On = LRZ ran) and the
        // invalidations (Recovery / Discarded / Continuation). Nonzero fields only, in LrzReason order.
        static constexpr const char* lrz_names[] = {
            "on", "no_depth", "no_draws", "depth_clear", "clear_value", "layout", "compare", "direction", "stencil_write",
            "stencil_test", "depth_export", "coverage", "depth_bounds", "shader_side_effects", "attachment_feedback",
            "color_writes", "capacity", "continuation", "recovery", "discarded"};
        static_assert(std::size(lrz_names) == size_t(render::LrzReason::Count));
        const auto lrz = render::lrz_stats();
        char line[768];
        int at = std::snprintf(line, sizeof(line), "native-metal direct: lrz");
        for (size_t i = 0; i < lrz.passes.size() && at > 0 && size_t(at) < sizeof(line); ++i)
            if (lrz.passes[i] || lrz.invalidations[i])
                at += std::snprintf(line + at, sizeof(line) - size_t(at), " %s=%llu/%llu", lrz_names[i],
                                    (unsigned long long)lrz.passes[i], (unsigned long long)lrz.invalidations[i]);
        os_log(log, "%{public}s (passes/invalidations)", line);
    }
    // One upload arena per command buffer (totals since launch). arenas/command_buffers near 1; cb_transient_mean
    // and cb_transient_peak are the render chunks' transient bytes per command buffer. The w_ fields are this 10 s
    // window: memory splits and waits per flip = w_split_memory / w_memory_waits over the window's flips (w_presents
    // for drawable presenters; the kernel's flip count for WindowServer, which presents no drawables).
    static uint64_t lastSplits, lastWaits, lastBuffers, lastPresents;   // only the window's winner of `last` runs here
    const uint64_t presents = gDirectPresents.load(std::memory_order_relaxed);
    os_log(log, "native-metal direct: upload_arena command_buffers=%{public}llu arenas=%{public}llu bos=%{public}llu "
                "arena_bytes=%{public}llu used_bytes=%{public}llu cb_transient_bytes=%{public}llu "
                "cb_transient_mean=%{public}llu cb_transient_peak=%{public}llu w_command_buffers=%{public}llu "
                "w_presents=%{public}llu w_split_memory=%{public}llu w_memory_waits=%{public}llu",
           (unsigned long long)s.upload_command_buffers, (unsigned long long)s.upload_arenas,
           (unsigned long long)s.upload_arena_bos, (unsigned long long)s.upload_arena_bytes,
           (unsigned long long)s.upload_arena_used_bytes, (unsigned long long)s.command_buffer_transient_bytes,
           (unsigned long long)(s.upload_command_buffers ? s.command_buffer_transient_bytes / s.upload_command_buffers : 0),
           (unsigned long long)s.peak_command_buffer_transient_bytes,
           (unsigned long long)(s.upload_command_buffers - std::exchange(lastBuffers, s.upload_command_buffers)),
           (unsigned long long)(presents - std::exchange(lastPresents, presents)),
           (unsigned long long)(s.split_memory - std::exchange(lastSplits, s.split_memory)),
           (unsigned long long)(s.memory_waits - std::exchange(lastWaits, s.memory_waits)));
    {
        // W-023 / W-098 tablet rows: CPU texture uploads written directly, staged for the 2D engine (a busy
        // texture, or UBWC) or written after waiting for that texture's jobs; readbacks; texture copies on the
        // 2D engine and on the CPU by cause; CPU copy microseconds.
        const auto t = render::texture_transfer_stats();
        os_log(log, "native-metal direct: texture_transfer uploads_direct=%{public}llu uploads_staged_busy=%{public}llu "
                    "uploads_staged_ubwc=%{public}llu uploads_waited=%{public}llu upload_bytes_direct=%{public}llu "
                    "upload_bytes_staged=%{public}llu readbacks_cpu=%{public}llu readbacks_waited=%{public}llu "
                    "readbacks_gpu=%{public}llu readback_bytes=%{public}llu gpu_copies=%{public}llu "
                    "gpu_copy_blits=%{public}llu gpu_copy_bytes=%{public}llu cpu_copies_wide_samples=%{public}llu "
                    "cpu_copies_unaligned=%{public}llu cpu_copy_bytes=%{public}llu cpu_upload_us=%{public}llu "
                    "cpu_staging_us=%{public}llu cpu_readback_us=%{public}llu cpu_copy_us=%{public}llu "
                    "uploads_staging_refused=%{public}llu uploads_joined=%{public}llu",
               (unsigned long long)t.uploads_direct, (unsigned long long)t.uploads_staged_busy,
               (unsigned long long)t.uploads_staged_ubwc, (unsigned long long)t.uploads_waited,
               (unsigned long long)t.upload_bytes_direct, (unsigned long long)t.upload_bytes_staged,
               (unsigned long long)t.readbacks_cpu, (unsigned long long)t.readbacks_waited,
               (unsigned long long)t.readbacks_gpu, (unsigned long long)t.readback_bytes,
               (unsigned long long)t.gpu_copies, (unsigned long long)t.gpu_copy_blits,
               (unsigned long long)t.gpu_copy_bytes, (unsigned long long)t.cpu_copies_wide_samples,
               (unsigned long long)t.cpu_copies_unaligned, (unsigned long long)t.cpu_copy_bytes,
               (unsigned long long)t.cpu_upload_us, (unsigned long long)t.cpu_staging_us,
               (unsigned long long)t.cpu_readback_us, (unsigned long long)t.cpu_copy_us,
               (unsigned long long)t.uploads_staging_refused, (unsigned long long)t.uploads_joined);
    }
    char sites[512];
    int used = std::snprintf(sites, sizeof(sites), "native-metal direct: fence_wait_sites");
    for (unsigned site = 0; site < render::BatchStats::site_count && used > 0 && size_t(used) < sizeof(sites); ++site)
        used += std::snprintf(sites + used, sizeof(sites) - size_t(used), " %s=%llu",
                              render::BatchStats::wait_site_names[site], (unsigned long long)s.fence_wait_sites[site]);
    const auto drains = [](DirectDrainWhy why) {
        return (unsigned long long)gDirectDrains[unsigned(why)].load(std::memory_order_relaxed);
    };
    os_log(log, "%{public}s drains_end=%{public}llu drains_task=%{public}llu drains_event_park=%{public}llu "
                "drains_foreign_event=%{public}llu drains_fence_wait=%{public}llu drains_fence_prefix=%{public}llu "
                "drains_window_compute=%{public}llu drains_error=%{public}llu",
           sites, drains(DirectDrainWhy::end), drains(DirectDrainWhy::task), drains(DirectDrainWhy::eventPark),
           drains(DirectDrainWhy::foreignEvent), drains(DirectDrainWhy::fenceWait), drains(DirectDrainWhy::fencePrefix),
           drains(DirectDrainWhy::windowCompute), drains(DirectDrainWhy::error));
    const auto passEnds = [](DirectPassEnd why) {
        return (unsigned long long)gDirectPassEnds[unsigned(why)].load(std::memory_order_relaxed);
    };
    static uint64_t previous_union_bytes = 0;
    const uint64_t union_bytes = render::encode_stats().store_union_bytes;
    const uint64_t union_window = union_bytes >= previous_union_bytes ? union_bytes - previous_union_bytes : union_bytes;
    previous_union_bytes = union_bytes;
    os_log(log, "native-metal direct: render_passes merged=%{public}llu end_last=%{public}llu end_task=%{public}llu "
                "end_fence=%{public}llu end_reads=%{public}llu end_targets=%{public}llu end_refused=%{public}llu "
                "end_closed=%{public}llu end_actions=%{public}llu store_union_bytes=%{public}llu",
           (unsigned long long)gDirectMergedPasses.load(std::memory_order_relaxed), passEnds(DirectPassEnd::last),
           passEnds(DirectPassEnd::task), passEnds(DirectPassEnd::fence), passEnds(DirectPassEnd::reads),
           passEnds(DirectPassEnd::targets), passEnds(DirectPassEnd::refused), passEnds(DirectPassEnd::closed),
           passEnds(DirectPassEnd::actions), (unsigned long long)union_window);
    gDirectSubmitWaitStats.log(log);
    directLogScheduleStats(log);
}

// The submitted point of a command buffer: every queued render pass handed to the kernel.
// existingIssue when PianoA830's fences cover all of the buffer's GPU writes: no compute work
// still unretired on the side and no import whose writes become visible only in a CPU step
// after retirement (staging, or a GPU that does not snoop).
static DirectScheduleReason directSubmitPendingRender()
{
    if (!gDirectDeviceState || !gDirectDeviceState->backend || !gDirectDeviceState->backend->render)
        return DirectScheduleReason::unknown;
    if (gDirectDeviceState->backend->compute && gDirectDeviceState->backend->compute->has_unretired_work())
        return DirectScheduleReason::sideCompute;
    auto& engine = render::unwrap(gDirectDeviceState->backend->render);
    directLogBatchStats(engine);
    if (engine.pending_count() && !engine.submit_queued())
        return DirectScheduleReason::staging;
    return DirectScheduleReason::existingIssue;
}

namespace {
using DirectRetireClock = std::chrono::steady_clock;

struct DirectRenderRetirement {
    NSArray<NAMDirectCommandBuffer*>* commands;
    dispatch_block_t finish;
    DirectRetireClock::time_point expires;
    uint64_t enqueued;
};

// The executor owns the FIFO and pump. Only the worker publishes groups,
// in issue order. The count covers hand-offs that have not reached the FIFO.
[[clang::no_destroy]] std::deque<DirectRenderRetirement> directRenderRetirements;
std::atomic<size_t> directRetirementCount{0};
bool directRetirementArmed = false;
[[clang::no_destroy]] std::vector<dispatch_block_t> directRetirementCleanups;

void directRetireFront()
{
    auto& state = *gDirectDeviceState;
    auto& front = directRenderRetirements.front();
    if (front.finish) {
        front.finish();
    } else {
        auto* commands = front.commands;
        NAMDirectCommandBuffer* tail = nil;
        unsigned cohorts = 0;
        for (NAMDirectCommandBuffer* command in commands) {
            if (![command renderCompletionReady])
                tail = command;
            cohorts |= 1u << [command scheduleBoundaryCohort];
        }
        const auto started = mach_absolute_time();
        for (unsigned cohort = 0; cohort < directScheduleClasses; ++cohort) {
            if (!(cohorts & (1u << cohort)))
                continue;
            if (front.enqueued)
                directScheduleStats[cohort].hist[executorAge].record(directElapsedUs(front.enqueued, started));
        }

        uint64_t observed = 0;
        bool expired = false;
        if (tail && !state.lost) {
            auto& engine = render::unwrap(state.backend->render);
            // Wait through the job's remaining budget. The kernel also
            // returns Timeout for an abort-safe interruption, so a short
            // return re-enters the same fence wait immediately.
            constexpr auto rapidReturn = std::chrono::milliseconds(1);
            bool previousRapidReturn = false;
            try {
                while (!state.lost) {
                    const auto began = DirectRetireClock::now();
                    // Even an aged group needs the kernel's exact result
                    // before reporting a stall. WaitFence checks on entry.
                    const auto remaining = std::chrono::ceil<std::chrono::nanoseconds>(front.expires - began);
                    const auto timeout = std::max(remaining, std::chrono::nanoseconds(1));
                    const auto status = engine.retire_completion(*[tail renderCompletion], timeout.count(), observed);
                    if (status != kIOReturnSuccess && engine.lost())
                        directLoseDevice();
                    const auto now = DirectRetireClock::now();
                    expired = status == kIOReturnTimeout && now >= front.expires;
                    if (status != kIOReturnTimeout || state.lost || [tail renderCompletionReady] || expired)
                        break;
                    const bool rapid = now - began < rapidReturn;
                    // A transport returning repeatedly without blocking
                    // must not spin on the executor until the deadline.
                    if (rapid && previousRapidReturn)
                        std::this_thread::sleep_until(std::min(front.expires, began + rapidReturn));
                    previousRapidReturn = rapid;
                }
            } catch (const std::exception& error) {
                state.renderFence.observe(error);
                if (engine.lost())
                    directLoseDevice();
            }
            if (observed && [tail renderCompletionReady])
                directScheduleStats[unsigned([tail scheduleBoundaryCohort])].hist[eventToRetire].record(
                    directElapsedUs(observed, mach_absolute_time()));
        }

        std::optional<uint64_t> groupEnd;
        if (!state.lost && (!tail || [tail renderCompletionReady])) {
            for (NSUInteger i = commands.count; i > 0 && !groupEnd; --i)
                groupEnd = [commands[i - 1] retiredGpuEndpoint];
        }
        bool countedStall = false;
        for (NAMDirectCommandBuffer* command in commands) {
            if ([command retireSubmittedRenderAtDeadline:expired] && expired && !countedStall) {
                const auto cohort = [command scheduleBoundaryCohort];
                directScheduleStats[cohort].retirementStalls.fetch_add(1, std::memory_order_relaxed);
                state.renderFence.timeout();
                countedStall = true;
            }
            [command noteRetirementWithGroupEnd:groupEnd];
            [command markScheduled];
            if (!command.error)
                [command publishRenderPresents];
            [command finishExecution];
        }
    }
}

void directRetireRender()
{
    @autoreleasepool {
        directRetireFront();
        directRenderRetirements.pop_front();
    }
    auto& state = *gDirectDeviceState;
    if (!directRetirementCleanups.empty()) {
        // Transfer the final command owners after this work item's ARC pool
        // and FIFO references have drained. Cleanup may re-enter Metal.
        auto* cleanups = new std::vector<dispatch_block_t>(std::exchange(directRetirementCleanups, {}));
        dispatch_async_f(state.cleanup, cleanups, [](void* context) {
            const std::unique_ptr<std::vector<dispatch_block_t>> actions(
                static_cast<std::vector<dispatch_block_t>*>(context));
            for (const auto& action : *actions)
                action();
        });
    }
    directRetirementCount.fetch_sub(1, std::memory_order_release);
    directRetirementArmed = !directRenderRetirements.empty();
    if (directRetirementArmed)
        dispatch_async(state.retirement, ^{ directRetireRender(); });
}

void directEnqueueRetirement(NSArray<NAMDirectCommandBuffer*>* commands, dispatch_block_t finish = nil)
{
    const auto enqueued = mach_absolute_time();
    const auto expires = DirectRetireClock::now() + directGpuWaitLimit;
    directRetirementCount.fetch_add(1, std::memory_order_relaxed);
    dispatch_async(gDirectDeviceState->retirement, ^{
        directRenderRetirements.push_back({commands, finish, expires, enqueued});
        if (!directRetirementArmed) {
            directRetirementArmed = true;
            dispatch_async(gDirectDeviceState->retirement, ^{ directRetireRender(); });
        }
    });
}

} // namespace

static void directEnqueueCleanup(dispatch_block_t cleanup)
{
    auto& state = *gDirectDeviceState;
    if (dispatch_get_specific(&state.retirement))
        directRetirementCleanups.push_back([cleanup copy]);
    else
        dispatch_async(state.cleanup, cleanup);
}

static void directFinishInOrder(dispatch_block_t finish)
{
    if (directRetirementCount.load(std::memory_order_acquire))
        directEnqueueRetirement(nil, finish);
    else
        finish();
}

@implementation NAMDirectDeviceMethods (DirectResidencyDiagnostics)
- (NSUInteger)directAbandonedResidencyCount
{
    return gDirectDeviceState ? gDirectDeviceState->abandonedResidencyCount.load(std::memory_order_relaxed) : 0;
}
@end

static void directMetalResidencyStats(uint64_t* abandoned, uint64_t* cache)
{
    if (!gDirectDeviceState) {
        *abandoned = *cache = 0;
        return;
    }
    // BoMap can emit this diagnostic from inside importSurface's cache lock.
    *abandoned = gDirectDeviceState->abandonedResidencyCount.load(std::memory_order_relaxed);
    *cache = gDirectDeviceState->surfaceImportCount.load(std::memory_order_relaxed);
}
extern "C" void piano_render_set_metal_residency_stats(void (*)(uint64_t*, uint64_t*));
namespace {
struct DirectMetalResidencyRegistration {
    DirectMetalResidencyRegistration() { piano_render_set_metal_residency_stats(directMetalResidencyStats); }
};
[[maybe_unused]] DirectMetalResidencyRegistration directMetalResidencyRegistration;
}

#include "DirectCommandLog.inc"

// Per-encoder diagnostic record, keyed by the buffer's 1-based encoder ordinal.
struct DirectEncoderRecord {
    NSString* label = nil;
    NSMutableArray<NSString*>* signposts = nil;
    bool ended = false;
    bool faulted = false;
};

// std::hash of a pointer does not take an object pointer under ARC.
struct DirectAddressHash {
    size_t operator()(__unsafe_unretained id object) const
    {
        return std::hash<const void*>{}((__bridge const void*)object);
    }
};

// Whom a command buffer tells of one transition: the handlers in the order they were added, then the waiters (Swift's
// `await`). Under the command buffer's lock. Metal's own base class has all this too, but tells the completed handlers in
// the call that publishes the outcome. Direct publishes that first: a client's deallocator and a scheduled handler that
// still runs may both wait for it.
struct DirectCallbacks {
    NSMutableArray<MTLCommandBufferHandler>* handlers;
    NSMutableArray<MTLCommandBufferHandler>* waiters;
    dispatch_group_t returned;   // left when the handlers have returned, for whoever blocks on them
    bool over;                   // and from then on
};

@implementation NAMDirectCommandBuffer {
    std::shared_ptr<piano::direct::DirectCommandArena> _commandArena;
    native::Engine::Batch _compute;
    std::shared_ptr<DirectComputeTask> _computeTask;   // what _compute will be flushed to, once a lookup names it
    std::vector<DirectSceneRef> _scenes;
    std::vector<render::Blit> _blits;
    struct EventWait {
        id<MTLSharedEvent> event;
        uint64_t value;
    };
    struct DirectEventSignal {
        NSUInteger task;
        id<MTLSharedEvent> event;
        uint64_t value;
    };
    std::map<NSUInteger, EventWait> _waits;
    NSUInteger _tailSignalStart;
    NSUInteger _tailSignalEnd;
    bool _signalAtRetirement;
    std::vector<DirectEventSignal> _directSignals;
    bool _dropped; // A GPU recovery dropped a job of its own.
    uint64_t _signalToken;
    bool _ownExternallyGated;
    bool _externallyGated;
    struct ForeignEventCommand {
        id<MTLEvent> event;
        uint64_t value;
        bool signal;
    };
    std::map<NSUInteger, ForeignEventCommand> _foreignEvents;
    size_t _inlineBlitBytes;
    std::vector<render::Blit> _inlineBlits;   // _compute.blits as they were recorded
    NSMutableArray<void (^)(void)>* _tasks;
    NSMutableSet* _residency;
    // Metal's default retained-reference policy: each object once, by its address and not by isEqual:.
    // Unlike retainResource, these holds add no hazard range or compute boundary.
    std::unordered_set<id, DirectAddressHash> _heldReferences;
    // Direct-mapped, sized for the objects one frame of WindowServer binds in turn: a hit takes no lock.
    // Never cleared: what it names is held until the completion, and nothing is held after the commit.
    std::array<std::atomic<const void*>, 64> _heldReferenceCache;
    NSMutableSet<id<MTLResidencySet>>* _declaredResidencySets;
    std::vector<DirectKernelLookups> _kernelLookups;   // counted at the commit
    std::vector<std::shared_ptr<DirectEncoderLookups>> _encoderLookups;   // settled at the commit, with the passes'
    std::vector<DirectPassLookups> _passLookups;
    NSSet<id<MTLResidencySet>>* _queueResidencySets;
    DirectCallbacks _scheduledCalls;
    DirectCallbacks _completedCalls;
    NSMutableArray<void (^)(void)>* _presents;
    dispatch_group_t _scheduled;
    NSMutableArray<DirectSynchronizationHandler>* _synchronizationHandlers;
    dispatch_group_t _schedulePredecessor;
    bool _scheduleNotificationPending;
    dispatch_group_t _done;
    // Left once every GPU job of the buffer is in PianoA830's ring (Metal's "submitted"); at the latest with _done.
    dispatch_group_t _submitted;
    bool _submittedMarked;
    uint64_t _displayHold;
    uint64_t _displayHoldTakenAt;
    dispatch_queue_t _callbackQueue;
    std::vector<DirectAccess> _accesses;
    std::shared_ptr<DirectCommandResidency> _commandResidency;
    std::vector<std::shared_ptr<const void>> _retiredMemory; // From _renderCompletion, for releaseOwnersAndDispatchCompletion.
    MTLCommandBufferStatus _status;
    NSError* _error;
    std::shared_ptr<DirectGpuTiming> _gpuTiming;
    std::shared_ptr<render::RenderCompletion> _renderCompletion;
    CFTimeInterval _kernelStartTime;
    CFTimeInterval _kernelEndTime;
    CFTimeInterval _gpuStartTime;
    CFTimeInterval _gpuEndTime;
    bool _accepted;
    bool _active;
    bool _didBatch;
    bool _singleCompute;
    bool _windowCompute;
    bool _renderBatchEligible;
    bool _pendingComputeBarrier;
    std::vector<uint32_t> _writtenSurfaces;   // Frozen at commit, still needed after markSubmitted.
    bool _writesCPUReadableSurface;   // A write to a non-drawable CPU-readable shared IOSurface.
    std::shared_ptr<std::atomic<uint64_t>> _decodes; // decodes, for NAMDirectCompanion::decoded
    std::atomic<uint64_t> _place;  // in its queue, from 1 in the order of execution; 0: not enqueued
    uint64_t _unsubmittedWrites;   // its place in DirectDeviceState::unsubmittedWrites, 0: none
    DirectScheduleReason _scheduleReason;
    bool _retirementNoted;
    bool _retirementScheduling;
    unsigned _scheduledCohort;
    uint64_t _scheduleCommitAt;
    std::atomic<uint64_t> _scheduleWaitAt;
    uint64_t _scheduleMarkedAt;   // 0 before it is scheduled
    std::optional<uint64_t> _retirementGroupEnd;
    BOOL _statEnabled;
    uint64_t _statLocations;
    uint64_t _statOptions;
    BOOL _profilingEnabled;
    NSMutableDictionary* _userDictionary;
    bool _hasFenceWait;
    unsigned _tracedEncoders;
    struct FenceUse {
        NAMDirectFence* fence;
        uint64_t updateEncoder = 0;
        NSUInteger waitTask = NSNotFound;
    };
    struct FencePrefix {
        NSUInteger task;
        DirectFenceRef retired;
    };
    std::map<uint64_t, FenceUse> _fenceUses;
    std::map<uint64_t, FencePrefix> _fencePrefixes;
    DirectFenceRef _fenceCompletion;
    std::multimap<NSUInteger, DirectFenceRef> _fenceWaits;
    // Whether another queue publishes a producer is known only at commit.
    std::map<NSUInteger, std::shared_ptr<DirectComputeTask>> _plainCompute;
    std::set<NSUInteger> _tentativeSplits;
    std::unordered_set<NSUInteger> _pipelinedRenderTasks;
    std::unordered_set<NSUInteger> _pipelinedBlitTasks;
    std::unordered_set<NSUInteger> _computeTasks;   // join the queued passes or wait for them themselves
    bool _hostCompute;   // one of them has a step on the CPU
    // Render pass merging: the last render task, its encoder, and the last encoder that waits for a
    // fence no earlier encoder of this command buffer updates (a release point or cross-queue wait).
    std::shared_ptr<DirectRenderLink> _lastRenderLink;
    NSUInteger _lastRenderTask;
    uint64_t _lastRenderEncoder;
    uint64_t _fenceBoundaryEncoder;
    uint64_t _encoderIndex;
    uint64_t _computeLastEncoder;
    uint64_t _blitsLastEncoder;
    uint64_t _drainedEncoder;
    // Queue diagnostics: policy snapshot, once-only admission credit and annotation state.
    BOOL _retainedReferences;
    MTLCommandBufferErrorOption _errorOptions;
    id _logState;
    std::atomic<bool> _admissionHeld;
    std::vector<DirectEncoderRecord> _encoderRecords;
    DirectDebugStack _debugStack;
    DirectLogRing _logRing;
    DirectStageState _stage; // W-107 stamps and counts, recorded into the queue's ring at completion
    // The open encoder's sample attachments and its first task; sampled passes recorded.
    std::shared_ptr<DirectPassSampling> _openSampling;
    NSUInteger _openSamplingFirst;
    // Task index ranges [first, end) of the sampled passes: their wrappers stay where they are.
    std::vector<std::pair<NSUInteger, NSUInteger>> _sampledTasks;
}
- (instancetype)init
{
    if ((self = [super init])) {
        _tasks = [NSMutableArray array];
        directCountRecordingBuffer();
        _scheduled = dispatch_group_create();
        _done = dispatch_group_create();
        _submitted = dispatch_group_create();
        _completedCalls.returned = dispatch_group_create();
        _gpuTiming = std::make_shared<DirectGpuTiming>();
        _commandResidency.reset(new DirectCommandResidency, DirectCommandResidency::release);
        _retainedReferences = YES;
        _admissionHeld.store(false);
        dispatch_group_enter(_scheduled);
        dispatch_group_enter(_done);
        dispatch_group_enter(_submitted);
        dispatch_group_enter(_completedCalls.returned);
        if (render::RuntimeTrace::any_heap_capturing()) {
            _heapTracked = true;
            directHeapTraceRegisterCommandBuffer(self);
        }
    }
    return self;
}
- (void)dealloc
{
    // An abandoned uncommitted buffer still returns its admission credit, exactly once.
    [self releaseQueueAdmission];
    // And tells its handlers, as Metal does: an application's may give a frame's semaphore back.
    if (_status < MTLCommandBufferStatusCommitted) {
        [self tell:_scheduledCalls];
        [self tell:_completedCalls];
        [self synchronizes:{DirectSynchronization::Abandoned}];
    }
}
- (id<MTLCommandQueue>)commandQueue { return _queue; }
- (BOOL)retainedReferences { return _retainedReferences; }
- (MTLCommandBufferErrorOption)errorOptions { return _errorOptions; }
- (void)adoptQueuePolicyRetained:(BOOL)retained errorOptions:(MTLCommandBufferErrorOption)options logState:(id)logState
{
    _retainedReferences = retained;
    _errorOptions = options;
    _logState = logState;
    _admissionHeld.store(true);
    _recording = directrecord::commandBufferRecords(self, _queue);
}
// Terminal hook: the admission credit returns exactly once per logical command — at terminal
// completion, or for an abandoned uncommitted buffer at dealloc. A retry, a failed dependency
// or a late callback can never return the credit a second time.
- (void)releaseQueueAdmission
{
    bool expected = true;
    if (_admissionHeld.compare_exchange_strong(expected, false)) {
        auto* queue = _queue;
        if (queue)
            [queue releaseAdmission];
    }
}
- (NSUInteger)noteEncoderStarted
{
    @synchronized(self) {
        const auto ordinal = _encoderIndex; // beginEncoder already counted this encoder.
        if (ordinal > _encoderRecords.size())
            _encoderRecords.resize(ordinal, DirectEncoderRecord{});
        return ordinal;
    }
}
- (void)noteEncoderLabel:(NSString*)label ordinal:(NSUInteger)ordinal
{
    @synchronized(self) {
        if (ordinal >= 1 && ordinal <= _encoderRecords.size())
            _encoderRecords[ordinal - 1].label = label;
    }
}
- (void)noteEncoderSignpost:(NSString*)label ordinal:(NSUInteger)ordinal
{
    @synchronized(self) {
        if (ordinal >= 1 && ordinal <= _encoderRecords.size()) {
            auto& record = _encoderRecords[ordinal - 1];
            if (!record.signposts)
                record.signposts = [NSMutableArray array];
            [record.signposts addObject:label];
        }
        _logRing.append(DirectDebugLevelSignpost, uint32_t(ordinal), {_debugStack.depth, ordinal});
    }
}
- (void)noteEncoderGroupPush:(NSString*)label ordinal:(NSUInteger)ordinal
{
    @synchronized(self) {
        _debugStack.push(label, ordinal);
        _logRing.append(DirectDebugLevelPush, uint32_t(ordinal), {_debugStack.depth, ordinal});
    }
}
- (void)noteEncoderGroupPop:(NSUInteger)ordinal
{
    @synchronized(self) {
        if (_debugStack.pop())
            _logRing.append(DirectDebugLevelPop, uint32_t(ordinal), {_debugStack.depth, ordinal});
    }
}
// Only the first error marks its encoder faulted; a later failure leaves it affected instead.
- (void)noteEncoderFault:(NSUInteger)ordinal
{
    @synchronized(self) {
        if (!_error && ordinal >= 1 && ordinal <= _encoderRecords.size())
            _encoderRecords[ordinal - 1].faulted = true;
    }
}
- (void)noteEncoderEnded:(NSUInteger)ordinal
{
    @synchronized(self) {
        if (ordinal >= 1 && ordinal <= _encoderRecords.size())
            _encoderRecords[ordinal - 1].ended = true;
    }
}
- (MTLCommandBufferStatus)status { @synchronized(self) { return _status; } }
- (NSError*)error { @synchronized(self) { return _error; } }
- (CFTimeInterval)kernelStartTime { @synchronized(self) { return _kernelStartTime; } }
- (CFTimeInterval)kernelEndTime { @synchronized(self) { return _kernelEndTime; } }
- (CFTimeInterval)GPUStartTime { @synchronized(self) { return _gpuStartTime; } }
- (CFTimeInterval)GPUEndTime { @synchronized(self) { return _gpuEndTime; } }
- (void)fail:(NSString*)reason accounting:(piano::direct::FailureReason)kind detail:(const char*)detail
{
    bool recorded = false;
    @synchronized(self) {
        if (!_error) {
            _error = directError(reason);
            recorded = true;
            if (gDirectDeviceState->statsEnabled && gDirectDeviceState->reportedErrors.fetch_add(1) < 8)
                fprintf(stderr, "native-metal direct: command buffer failed: %s\n", reason.UTF8String);
        }
    }
    if (recorded) {
        if (detail && *detail) {
            piano::direct::record_failure(kind, detail);
        } else {
            char buf[256];
            std::snprintf(buf, sizeof(buf), "op=command_buffer detail=%.220s",
                          reason ? reason.UTF8String : "unknown");
            piano::direct::record_failure(kind, buf);
        }
    }
}
- (void)fail:(NSString*)reason
{
    [self fail:reason accounting:piano::direct::FailureReason::command_buffer_failed detail:nullptr];
}
// Diagnostic annotations: ordered information in the command log. They never charge the
// unsupported counter, never fail the recording and never submit GPU work.
- (void)pushDebugGroup:(NSString*)string
{
    if (!string)
        return;
    @synchronized(self) {
        const auto ordinal = _active ? _encoderIndex : 0;
        _debugStack.push(string, ordinal);
        _logRing.append(DirectDebugLevelPush, uint32_t(ordinal), {_debugStack.depth, ordinal});
    }
}
- (void)popDebugGroup
{
    @synchronized(self) {
        if (_debugStack.pop())
            _logRing.append(DirectDebugLevelPop, 0, {_debugStack.depth, 0});
    }
}
- (void)setStatEnabled:(BOOL)enabled { @synchronized(self) { _statEnabled = enabled; } }
- (void)setStatLocations:(uint64_t)locations { @synchronized(self) { _statLocations = locations; } }
- (void)setStatOptions:(uint64_t)options { @synchronized(self) { _statOptions = options; } }
- (BOOL)beginEncoder
{
    @synchronized(self) {
        if (_active || _status >= MTLCommandBufferStatusCommitted) {
            [self fail:@"Direct command buffer cannot begin another encoder"];
            return NO;
        }
        _active = true;
        ++_encoderIndex;
        if (!_stage.at[dstats::stage_encode].load(std::memory_order_relaxed))
            directStageStamp(_stage, dstats::stage_encode, mach_absolute_time());
        return YES;
    }
}
// Encoders recorded by `body` run before the open encoder, whose own work is appended when it ends. They are
// part of its sampled range and are not part of a front-end recording: a replay makes its own.
- (void)recordConversions:(void (^)(void))body
{
    @synchronized(self) {
        const bool active = std::exchange(_active, false), recording = std::exchange(_recording, false);
        auto sampling = std::exchange(_openSampling, nullptr);
        body();
        _openSampling = std::move(sampling);
        _recording = recording;
        _active = active;
    }
}
- (uint64_t)place { return _place; }
- (void)takePlace:(uint64_t)place { _place = place; }
- (std::shared_ptr<std::atomic<uint64_t>>)decodes
{
    @synchronized(self) {
        if (!_decodes)
            _decodes = std::make_shared<std::atomic<uint64_t>>(0);
        return _decodes;
    }
}
- (void)trackRange:(const DirectRange&)range write:(bool)write
{
    @synchronized(self) {
        if (_active && range.length && _status < MTLCommandBufferStatusCommitted) {
            // Offset-only binds often repeat a suffix of the previous buffer
            // access. Keep its exact address identities and conservative mode.
            // Surface references still follow the normal retention path.
            if (!range.surface && range.layers == 1 && !_accesses.empty()) {
                const auto& last = _accesses.back();
                const auto& prior = last.range;
                if (last.write == write && !prior.surface && prior.layers == 1 &&
                    prior.gpu == range.gpu && prior.host == range.host && range.offset >= prior.offset) {
                    const auto delta = range.offset - prior.offset;
                    if (delta <= prior.length && range.length <= prior.length - delta) {
                        ++_coveredRangeUpdates;
                        return;
                    }
                }
            }
            _accesses.push_back({range, write});
            if (range.surface) {
                if (write && std::ranges::find(_writtenSurfaces, range.surface) == _writtenSurfaces.end())
                    _writtenSurfaces.push_back(range.surface);
                if (write && range.host && !range.drawable)
                    _writesCPUReadableSurface = true;
                std::lock_guard refs(gDirectDeviceState->surfaceRefMutex);
                auto found = gDirectDeviceState->surfaceRefs.find(range.surface);
                if (found != gDirectDeviceState->surfaceRefs.end() && !found->second.empty()) {
                    _commandResidency->surfaces.note(found->second.front());
                    if (write)
                        gDirectDeviceState->surfacesWritten.insert(range.surface);
                }
            }
        }
    }
}
- (void)holdReference:(id)object
{
    if (!object || !_retainedReferences)
        return;
    const void* key = (__bridge const void*)object;
    auto& cached = _heldReferenceCache[(uintptr_t(key) >> 4) & (_heldReferenceCache.size() - 1)];
    if (cached.load(std::memory_order_acquire) == key)
        return;
    @synchronized(self) {
        if (_status >= MTLCommandBufferStatusCommitted)
            return;
        _heldReferences.insert(object);
        // Publish only after the set owns the object. A collision just falls
        // back to the set; it never skips a required hold.
        cached.store(key, std::memory_order_release);
    }
}
- (void)retainResource:(id)resource usage:(MTLResourceUsage)usage
{
    @synchronized(self) {
        if (_status >= MTLCommandBufferStatusCommitted)
            return;
        if ([resource respondsToSelector:@selector(directRange)])
            [self trackRange:[resource directRange] write:usage & MTLResourceUsageWrite];
        if (!_residency)
            _residency = [NSMutableSet set];
        [_residency addObject:resource];
        directRetainHeapLeases(resource, _commandResidency->heapLeases,
                               _commandResidency->heapLeaseKeys);
    }
}
static_assert(native::direct_defaults::encoder_capacity == native::encoder_dispatch_limit);
static size_t directMaxDispatches()
{
    static const size_t limit = native::direct_defaults::resolve_max_dispatches(std::getenv("PIANO_DIRECT_MAX_DISPATCHES"));
    return limit;
}

// Diagnostic mode. Separate named AIR entry points without changing
// their grids, specialization or resource bindings. Keep one outstanding
// fence so the failed-wait diagnostic identifies a single launch.
static std::string_view directIsolationList()
{
    [[clang::no_destroy]] static const std::string names = std::getenv("PIANO_DIRECT_ISOLATE_KERNELS") ?: "";
    return names;
}

static bool directSplitSubmits()
{
    return gDirectDeviceState && gDirectDeviceState->backend && gDirectDeviceState->backend->render &&
           render::unwrap(gDirectDeviceState->backend->render).trace().split();
}

static bool directMergePassesEnv()
{
    static const bool merge = [] {
        const char* value = std::getenv("PIANO_DIRECT_MERGE_PASSES");
        return (!value || std::strcmp(value, "1") == 0) && directIsolationList().empty();
    }();
    return merge;
}

static bool directMergePasses()
{
    return directMergePassesEnv() && !directSplitSubmits();
}

// On by default, separately from within-pass pipelining (PIANO_DIRECT_PIPELINE_PASSES=0
// turns it off). Direct AIR buffer and image bindings have access masks and ranges.
// Opaque residency and scene references still require the conservative pass boundary.
// Needs pipelined dispatches and merged passes.
static bool directPipelinePasses()
{
    static const bool enabled = native::direct_defaults::resolve_pipeline_passes(
        std::getenv("PIANO_DIRECT_PIPELINE_PASSES"), std::getenv("PIANO_DIRECT_PIPELINE_DISPATCHES"),
        directMergePassesEnv());
    return enabled && !directSplitSubmits();
}

static bool directTraceCompute()
{
    static const bool enabled = [] {
        const char* value = std::getenv("PIANO_DIRECT_TRACE_COMPUTE");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

static bool directCoalesceCommands()
{
    static const bool enabled = [] {
        const char* value = std::getenv("PIANO_DIRECT_COALESCE_COMMANDS");
        return value && std::strcmp(value, "1") == 0 && directMergePassesEnv();
    }();
    return enabled && !directSplitSubmits();
}

static unsigned directComputeDepth()
{
    return directIsolationList().empty() ? native::compute_window_depth() : 1u;
}

// An explicit legacy limit still controls every batch unless the caller
// opts into a larger ceiling for a single encoder. Never infer ownership
// from barrier_before, which can be clear across pipelined passes.
static size_t directChunkLimit(const native::Engine::Batch& batch)
{
    const auto ordinary = directMaxDispatches();
    if (!batch.single_encoder || !batch.blits.empty() || !directMergePasses() || directCoalesceCommands())
        return ordinary;
    static const size_t limit = native::direct_defaults::resolve_encoder_dispatches(
        std::getenv("PIANO_DIRECT_MAX_ENCODER_DISPATCHES"), std::getenv("PIANO_DIRECT_MAX_DISPATCHES") != nullptr,
        directMaxDispatches());
    return limit;
}

static size_t directChunkEnd(const native::Engine::Batch& batch, size_t first)
{
    const auto work = std::span(batch.dispatches);
    const auto end = first + std::min(work.size() - first, directChunkLimit(batch));
    // Each partial axis can double the physical region count. Bound the
    // expanded window too, without shrinking an existing ordinary chunk.
    if (end - first > directMaxDispatches()) {
        unsigned regions = 0;
        for (size_t i = first; i < end; ++i) {
            const auto& d = work[i];
            unsigned boxes = 1;
            if (d.threads && !d.indirect && d.pipeline) {
                const auto local = d.pipeline.threads_per_threadgroup();
                for (unsigned a = 0; a < 3; ++a)
                    if (local[a] && d.groups[a] > local[a] && d.groups[a] % local[a])
                        boxes *= 2;
            }
            regions += boxes;
            if (regions > native::encoder_dispatch_limit)
                return std::max(i, first + directMaxDispatches());
        }
    }
    // With merging enabled the engine consumes barrier_before in the IB.
    // It still emits clean/invalidate and waits before replacing CS state.
    if (!directMergePasses())
        for (size_t i = first + 1; i < end; ++i)
            if (work[i].barrier_before)
                return i;
    return end;
}

// Worker-local, bounded by the engine slots on the ordered ring.
// The engine owns DispatchStorage until retirement. The Metal tasks retain
// the source batches until every writeback in the prefix has been checked.
struct DirectComputeWindow {
    native::Engine& engine = *gDirectDeviceState->backend->compute;
    native::detail::timing::TimedSubmission previous, tail;
    std::array<DirectGpuTiming*, native::max_compute_depth> sinks{};
    unsigned pending = 0;
    unsigned submitting = 0;
    size_t dispatches = 0, blits = 0;
    struct Issued {
        native::Fence fence;
        unsigned commands;
    };
    std::vector<Issued> issued;

    DirectComputeWindow() = default;

    void drain()
    {
        if (!pending)
            return;
        if (!gDirectDeviceState->computeTail.wait(engine, tail.fence))
            throw std::runtime_error("Direct compute fence timed out");
        if (commandsWithStatus(native::FenceStatus::discarded))
            throw std::system_error(NativeAdrenoAbiFenceDiscarded, std::system_category(),
                                    "PianoA830 compute fence discarded by GPU recovery");
        gDirectDeviceState->nativeDispatches += dispatches;
        gDirectDeviceState->nativeBlits += blits;
        dispatches = blits = pending = 0;
    }

    void issue(const native::Engine::Batch& batch, std::span<const size_t> starts = {},
               std::span<const DirectTextureUpload> uploads = {}, unsigned commands = 1)
    {
        submitting = 0;
        const auto work = std::span(batch.dispatches);
        const auto copies = std::span(batch.blits);
        if (directTraceCompute())
            std::fprintf(stderr, "direct-batch dispatches=%zu blits=%zu pending=%u cap=%zu depth=%u commands=%u\n",
                         work.size(), copies.size(), pending, directChunkLimit(batch), directComputeDepth(), unsigned(starts.size() + 1));
        size_t first = 0, firstBlit = 0;
        do {
            if (!uploads.empty() && uploads.front().dispatch == first) {
                drain();
                auto& renderer = render::unwrap(gDirectDeviceState->backend->render);
                do {
                    try {
                        renderer.blit(uploads.front().copy, "compute-upload");
                    } catch (const std::system_error& error) {
                        gDirectDeviceState->textureUpload.observe(error);
                        throw;
                    }
                    uploads = uploads.subspan(1);
                } while (!uploads.empty() && uploads.front().dispatch == first);
            }
            if (pending == directComputeDepth()) {
                // At depth 2+ leave one IB queued while the CPU prepares the
                // next prefix. Busy may already have retired previous. Its
                // fence remains waitable and the engine verifies every tag.
                if (pending >= 2) {
                    if (!gDirectDeviceState->computePrefix.wait(engine, previous.fence))
                        throw std::runtime_error("Direct compute prefix timed out");
                    pending = 1;
                } else {
                    drain();
                }
            }
            size_t end = directChunkEnd(batch, first);
            if (!uploads.empty())
                end = std::min(end, uploads.front().dispatch);
            // Blits on a split belong before the following dispatch.
            size_t endBlit = firstBlit;
            while (endBlit < copies.size() &&
                   (copies[endBlit].before_dispatch < end || end == work.size()))
                ++endBlit;
            const auto group = std::upper_bound(starts.begin(), starts.end(), first);
            auto submitChunk = [&] {
                const auto nextGroup = std::lower_bound(group, starts.end(), end);
                return gpu_timing::submit(engine, work.subspan(first, end - first),
                    copies.subspan(firstBlit, endBlit - firstBlit), first, {group, nextGroup});
            };
            auto& submission = issued.emplace_back(Issued{{}, commands});
            submitting = commands;
            try {
                previous = tail;
                try {
                    tail = submitChunk();
                } catch (const native::ComputeIBTooLarge&) {
                    // The extra window has no blits. Fall back to the old
                    // chunk only on a known pre-submit capacity failure.
                    if (!copies.empty() || end - first <= directMaxDispatches())
                        throw;
                    end = first + directMaxDispatches();
                    tail = submitChunk();
                }
            } catch (const std::system_error& error) {
                issued.pop_back();
                gDirectDeviceState->computeQueue.observe(error);
                if (error.code().value() != kIOReturnTimeout && !engine.lost())
                    drain();
                throw;
            } catch (...) {
                issued.pop_back();
                // A later chunk can fail validation before its doorbell.
                // Retire accepted work even on that path.
                if (!engine.lost())
                    drain();
                throw;
            }
            ++pending;
            submission.fence = tail.fence;
            submitting = 0;
            if (tail.timing) {
                const auto base = size_t(group - starts.begin());
                const auto last = std::lower_bound(group, starts.end(), end);
                for (unsigned i = 0; i <= size_t(last - group); ++i)
                    if (auto* sink = sinks[base + i])
                        sink->append({tail.fence, tail.timing, i});
            }
            ++gDirectDeviceState->computeSubmits;
            dispatches += end - first;
            blits += endBlit - firstBlit;
            first = end;
            firstBlit = endBlit;
        } while (first < work.size());
    }

    void checkLoss()
    {
        if (engine.lost())
            directLoseDevice();
    }

    unsigned commandsWithStatus(native::FenceStatus status) const
    {
        unsigned commands = 0;
        for (const auto& submission : issued)
            if (engine.fence_status(submission.fence) == status)
                commands |= submission.commands;
        return commands;
    }
};

- (void)retainScene:(DirectSceneRef)scene
{
    @synchronized(self) {
        [self trackRange:scene->range() write:false];
        for (const auto& child : scene->children)
            [self trackRange:child->range() write:false];
        _scenes.push_back(std::move(scene));
    }
}
static void directIssueCompute(const native::Engine::Batch& batch, std::span<const DirectTextureUpload> uploads)
{
    DirectComputeWindow window;
    try {
        window.issue(batch, {}, uploads);
        window.drain();
    } catch (...) {
        window.checkLoss();
        if (!uploads.empty() && render::unwrap(gDirectDeviceState->backend->render).lost())
            directLoseDevice();
        throw;
    }
}
// Set while a command buffer with render or copy passes runs its tasks: its compute work goes into their kernel jobs.
static thread_local bool directComputeJoins = false;
struct DirectComputeJoinScope {
    const bool before;
    explicit DirectComputeJoinScope(bool joins) : before(std::exchange(directComputeJoins, joins)) {}
    ~DirectComputeJoinScope() { directComputeJoins = before; }
    DirectComputeJoinScope(const DirectComputeJoinScope&) = delete;
    DirectComputeJoinScope& operator=(const DirectComputeJoinScope&) = delete;
};
// Queues BATCH behind the passes before it, in their job. False when it needs submissions of its own.
static bool directJoinCompute(const native::Engine::Batch& batch)
{
    // A diagnostic: 0 gives every compute task its own submission and wait, as before.
    static const bool enabled = !std::getenv("PIANO_DIRECT_JOIN_COMPUTE") ||
                                std::strcmp(std::getenv("PIANO_DIRECT_JOIN_COMPUTE"), "0");
    if (!enabled || !directComputeJoins || directTraceCompute() || directSplitSubmits() || !directIsolationList().empty() ||
        directChunkEnd(batch, 0) != batch.dispatches.size())
        return false;
    auto& state = *gDirectDeviceState;
    auto& compute = *state.backend->compute;
    auto& renderer = render::unwrap(state.backend->render);
    try {
        auto work = compute.encode(batch.dispatches, batch.blits, 0);
        if (!work)
            return false;
        renderer.submit_compute(std::move(*work), batch.dispatches.size(), directMaxDispatches());
    } catch (const std::system_error& error) {
        state.renderFence.observe(error);
        if (compute.lost() || renderer.lost())
            directLoseDevice();
        throw;
    } catch (...) {
        if (compute.lost() || renderer.lost())
            directLoseDevice();
        throw;
    }
    ++state.computeJoins;
    state.nativeDispatches += batch.dispatches.size();
    state.nativeBlits += batch.blits.size();
    return true;
}
static void directRunCompute(const native::Engine::Batch& batch, std::span<const DirectTextureUpload> uploads)
{
    if (uploads.empty() && directJoinCompute(batch))
        return;
    directDrainPendingRender(DirectDrainWhy::task);
    directIssueCompute(batch, uploads);
}
static void directIssueCopies(std::span<const render::Blit> operations)
{
    auto& engine = render::unwrap(gDirectDeviceState->backend->render);
    try {
        engine.blit_pipelined(operations, "blit-encoder");
        gDirectDeviceState->nativeBlits += operations.size();
    } catch (const std::system_error& error) {
        gDirectDeviceState->blitFence.observe(error);
        if (engine.lost())
            directLoseDevice();
        throw;
    } catch (...) {
        if (engine.lost())
            directLoseDevice();
        throw;
    }
}
void DirectAddedPasses::run() const
{
    for (const auto& pass : passes) {
        if (!pass.pipelined)
            directDrainPendingRender(DirectDrainWhy::task);
        pass.run();
    }
}
void DirectComputeTask::run()
{
    // The commands of a replay and the builds of a scene are read on the CPU.
    if (replay || !scenes.empty())
        directDrainPendingRender(DirectDrainWhy::task);
    for (const auto& scene : scenes)
        scene->checkReady();
    if (replay) {
        if (const auto cut = cuts.find(0); cut != cuts.end()) {
            cut->second.before.run();
            directDrainPendingRender(DirectDrainWhy::task);
        }
        replay();
        if (const auto cut = cuts.find(1); cut != cuts.end())
            cut->second.after.run();
        return;
    }
    const DirectComputeJoinScope joins(directComputeJoins && scenes.empty());
    if (cuts.empty()) {
        directRunCompute(batch, uploads);
        return;
    }
    size_t first = 0, copy = 0, upload = 0;
    // Copies without a dispatch beside them are the render queue's, as those of a blit encoder of its own.
    const auto issueCopies = [&](size_t end) {
        const size_t from = copy;
        while (copy < batch.blits.size() && batch.blits[copy].before_dispatch <= end)
            ++copy;
        if (copy != from)
            directIssueCopies(std::span(copies).subspan(from, copy - from));
    };
    // The dispatches up to `end`, with the copies before each; `through`: also those before `end` itself.
    const auto issue = [&](size_t end, bool through) {
        if (first == end) {
            if (through)
                issueCopies(end);
            return;
        }
        auto& piece = pieces.emplace_back();
        piece.single_encoder = batch.single_encoder;
        piece.dispatches.assign(std::make_move_iterator(batch.dispatches.begin() + first),
                                std::make_move_iterator(batch.dispatches.begin() + end));
        for (; copy < batch.blits.size() && batch.blits[copy].before_dispatch < end + through; ++copy) {
            piece.blits.push_back(std::move(batch.blits[copy]));
            piece.blits.back().before_dispatch -= first;
        }
        std::vector<DirectTextureUpload> staged;
        for (; upload < uploads.size() && uploads[upload].dispatch < end; ++upload)
            staged.push_back({uploads[upload].dispatch - first, std::move(uploads[upload].copy)});
        first = end;
        directRunCompute(piece, staged);
    };
    for (const auto& [at, cut] : cuts) {
        issue(at, cut.after.passes.empty());
        cut.after.run();
        if (!cut.before.passes.empty()) {
            issueCopies(at);
            cut.before.run();
        }
    }
    issue(batch.dispatches.size(), true);
}
- (void)flushComputeWithUploads:(std::vector<DirectTextureUpload>*)uploads
{
    if (_compute.dispatches.empty() && _compute.blits.empty())
        return;
    _drainedEncoder = std::max(_drainedEncoder, _computeLastEncoder);
    _computeLastEncoder = 0;
    auto work = std::exchange(_computeTask, nullptr);
    if (!work)
        work = std::make_shared<DirectComputeTask>();
    auto& batch = work->batch;
    std::swap(batch, _compute);
    work->copies = std::exchange(_inlineBlits, {});
    if (uploads)
        work->uploads.swap(*uploads);
    work->scenes = std::move(_scenes);
    if (_hasFenceWait && work->scenes.empty() && batch.blits.empty())
        _plainCompute.emplace(_tasks.count, work);
    _inlineBlitBytes = 0;
    _didBatch |= batch.dispatches.size() + batch.blits.size() > 1;
    if (!batch.dispatches.empty()) {
        gDirectDeviceState->computeFlushes.fetch_add(1, std::memory_order_relaxed);
        gDirectDeviceState->flushDispatches.fetch_add(batch.dispatches.size(), std::memory_order_relaxed);
    }
    _computeTasks.insert(_tasks.count);
    _hostCompute |= work->replay || !work->scenes.empty() || !work->uploads.empty() || !work->cuts.empty();
    [_tasks addObject:[^{ work->run(); } copy]];
}
- (void)flushCompute
{
    [self flushComputeWithUploads:nullptr];
}
- (BOOL)appendInlineBlits:(std::span<const render::Blit>)operations
{
    // The manifest path preserves IOSurface generation and imported cache
    // ownership. Keep small, ordinary BO copies with adjacent compute work.
    size_t bytes = _inlineBlitBytes;
    for (const auto& op : operations) {
        const auto extent = uint64_t(op.row_bytes) * op.rows;
        if (op.needs_byte_copy() || op.source.buffer.is_imported() || op.destination.buffer.is_imported() ||
            extent > native::max_inline_blit_bytes - bytes)
            return NO;
        bytes += extent;
    }
    auto& engine = *gDirectDeviceState->backend->compute;
    auto bind = [&](const render::BufferView& view, bool readOnly) -> native::Binding {
        if (!view.buffer)
            return {};
        if (view.offset > view.buffer.size() || view.length > view.buffer.size() - view.offset)
            throw std::out_of_range("Direct inline blit exceeds its view");
        const auto length = view.length ? view.length : view.buffer.size() - view.offset;
        return {0, view.buffer.compute_binding(engine, readOnly), view.offset, length};
    };
    try {
        std::vector<native::Engine::Batch::Blit> converted;
        std::vector<render::Blit> recorded;
        for (const auto& op : operations) {
            if (!op.row_bytes || !op.rows)
                continue;
            converted.push_back({_compute.dispatches.size(), bind(op.source, true), bind(op.destination, false),
                                 op.row_bytes, op.rows, op.source_pitch, op.destination_pitch, op.fill});
            recorded.push_back(op);
        }
        _inlineBlits.insert(_inlineBlits.end(), std::make_move_iterator(recorded.begin()),
                            std::make_move_iterator(recorded.end()));
        _compute.blits.insert(_compute.blits.end(), std::make_move_iterator(converted.begin()),
                             std::make_move_iterator(converted.end()));
        _inlineBlitBytes = bytes;
    } catch (const std::exception& error) {
        [self fail:@(error.what())];
    }
    return YES;
}
- (void)flushBlits
{
    if (_blits.empty())
        return;
    _drainedEncoder = std::max(_drainedEncoder, _blitsLastEncoder);
    _blitsLastEncoder = 0;
    auto operations = std::make_shared<std::vector<render::Blit>>();
    operations->swap(_blits);
    _didBatch |= operations->size() > 1;
    _pipelinedBlitTasks.insert(_tasks.count);
    [_tasks addObject:[^{ directIssueCopies(*operations); } copy]];
}
- (void)endEncoder:(void (^)(void))task
{
    @synchronized(self) {
        if (!_active || _status >= MTLCommandBufferStatusCommitted) {
            [self fail:@"Direct encoder ended outside an active command buffer"];
            return;
        }
        _active = false;
        if (task && !_error) {
            [self flushCompute];
            [self flushBlits];
            [_tasks addObject:[task copy]];
            _drainedEncoder = std::max(_drainedEncoder, _encoderIndex);
        }
    }
}
- (std::shared_ptr<piano::direct::DirectCommandArena>)commandArena
{
    // Only the thread encoding this command buffer records into it, one encoder at a time.
    if (!_commandArena)
        _commandArena = std::make_shared<piano::direct::DirectCommandArena>();
    return _commandArena;
}
- (DirectMeshMemory&)meshMemory
{
    @synchronized(self) {
        if (_status >= MTLCommandBufferStatusCommitted)
            throw std::logic_error("Direct mesh draw in a committed command buffer");
        auto& memory = _commandResidency->mesh;
        if (!memory)
            memory = directNewMeshMemory();
        return *memory;
    }
}
- (std::shared_ptr<render::IndexSnapshots>)indexSnapshots
{
    @synchronized(self) {
        if (!_active || _status >= MTLCommandBufferStatusCommitted)
            return {};
        auto& arena = _commandResidency->indexSnapshots;
        if (!arena)
            arena = std::make_shared<render::IndexSnapshots>(gDirectDeviceState->indexSnapshotPool);
        return arena;
    }
}
- (void)endRenderEncoder:(void (^)(void))task link:(const std::shared_ptr<DirectRenderLink>&)link
{
    @synchronized(self) {
        const DirectPassSamplingClose closeSampling{self};
        if (!_active || _status >= MTLCommandBufferStatusCommitted) {
            [self fail:@"Direct encoder ended outside an active command buffer"];
            return;
        }
        _active = false;
        ++_stage.passes;
        if (link)
            _stage.draws += uint32_t(std::min<NSUInteger>(link->recordedDraws, UINT32_MAX - _stage.draws));
        if (task && !_error) {
            if (gDirectDeviceState->statsEnabled && !_commandResidency->renderWorkerStats) {
                _commandResidency->renderWorkerStats.reset(new (std::nothrow) render::RenderWorkerStats{
                    .command_id = self.globalTraceObjectID});
            }
            [self flushCompute];
            [self flushBlits];
            if (link && _openSampling) {
                // A sampled pass is its own GPU pass: it neither continues the pass before it nor
                // is continued (its stamps must bracket its own draws only). Reasons: the earlier
                // pass's next pass refused to merge; this pass cannot stay open.
                if (_lastRenderLink)
                    _lastRenderLink->unlinked = _lastRenderTask + 1 != _tasks.count ? DirectPassEnd::task :
                                                                                      DirectPassEnd::refused;
                link->unlinked = DirectPassEnd::closed;
                _lastRenderLink.reset();
            } else if (link) {
                // The previous task is the previous render pass, no event, blit or compute work
                // was recorded since it ended, and this pass does not wait for a fence from outside
                // the command buffer: the worker may continue that pass. Tasks run only after
                // commit, so the link is complete before either runs.
                // Fence updates do not end the pass: an update is released at the first fence
                // prefix after it or at completion (publishFenceUpdatesWithExternallyGated). A
                // prefix sits only at a task that does not continue a pass (an event wait task, or
                // a pass that waits as below), and the worker drains the GPU there, so the open
                // pass is submitted and retired before the update is released. A wait for an
                // update earlier in this command buffer adds no task, prefix or park; the data it
                // orders is what the merge's own rules keep apart (stores, attachment reads).
                auto& previous = _lastRenderLink;
                if (previous && _lastRenderTask + 1 != _tasks.count) {
                    // Work recorded between the passes runs on the worker before the later pass:
                    // merged, a blit or compute would read the earlier pass's attachments before
                    // its draws reach the GPU, and the later draws would run before its writes.
                    previous->unlinked = DirectPassEnd::task;
                } else if (previous && _fenceBoundaryEncoder > _lastRenderEncoder) {
                    // This pass waits for a fence that another command buffer or queue updates: a
                    // prefix at its task releases the updates before it after a GPU drain that
                    // would miss a still open pass, so another queue could read the earlier
                    // pass's targets before they are rendered; and the wait can park the worker
                    // with the pass unsubmitted.
                    previous->unlinked = DirectPassEnd::fence;
                } else if (previous) {
                    previous->continued = true;
                    link->previous = previous;
                }
                _lastRenderLink = link;
                _lastRenderTask = _tasks.count;
                _lastRenderEncoder = _encoderIndex;
            }
            _pipelinedRenderTasks.insert(_tasks.count);
            [_tasks addObject:[task copy]];
            _drainedEncoder = std::max(_drainedEncoder, _encoderIndex);
        }
    }
}
- (void)endComputeEncoder:(native::Engine::Batch&&)batch uploads:(std::vector<DirectTextureUpload>&&)uploads
            writebacks:(std::vector<render::Blit>&&)writebacks trailingBarrier:(BOOL)barrier
               lookups:(const std::shared_ptr<DirectEncoderLookups>&)lookups
{
    @synchronized(self) {
        const DirectPassSamplingClose closeSampling{self};
        [self endEncoder:nil];
        if (_error)
            return;
        if (directTraceCompute()) {
            ++_tracedEncoders;
            std::fprintf(stderr, "direct-encoder dispatches=%zu writebacks=%zu trailing=%u\n",
                         batch.dispatches.size(), writebacks.size(), unsigned(barrier));
        }
        if (lookups)
            _encoderLookups.push_back(lookups);
        if (batch.dispatches.empty()) {
            _pendingComputeBarrier |= barrier;
            return;
        }
        if (!uploads.empty() || !writebacks.empty()) {
            // Staging and publication stay on the serial worker. The copy-out
            // task follows this encoder's compute task and precedes the next
            // encoder, so later compute, blit and render tasks see the rows.
            [self flushCompute];
            [self flushBlits];
            std::swap(_compute, batch);
            if (lookups)
                [self place:*lookups from:0 count:_compute.dispatches.size()];
            _computeLastEncoder = _encoderIndex;
            _pendingComputeBarrier = barrier;
            [self flushComputeWithUploads:&uploads];
            if (!writebacks.empty()) {
                auto published = std::make_shared<std::vector<render::Blit>>(std::move(writebacks));
                [_tasks addObject:[^{
                    auto& renderer = render::unwrap(gDirectDeviceState->backend->render);
                    renderer.blit(*published, "compute-writeback");
                } copy]];
            }
            return;
        }
        if (!_blits.empty()) {
            if ([self appendInlineBlits:_blits]) {
                _blits.clear();
                _blitsLastEncoder = 0;
            } else {
                [self flushBlits];
            }
        }
        // Preserve explicit barriers on either side (even across empty
        // encoders). Otherwise let the engine check the entire outstanding
        // epoch, including writes from nonadjacent encoders in this IB.
        batch.dispatches.front().barrier_before |= !directPipelinePasses() ||
            _pendingComputeBarrier || _residency != nil || !_scenes.empty();
        _pendingComputeBarrier = barrier;
        auto& work = _compute.dispatches;
        _compute.single_encoder = work.empty();
        if (lookups)
            [self place:*lookups from:work.size() count:batch.dispatches.size()];
        work.insert(work.end(), std::make_move_iterator(batch.dispatches.begin()),
                                std::make_move_iterator(batch.dispatches.end()));
        _computeLastEncoder = _encoderIndex;
        if (directSplitSubmits())
            [self flushCompute];
    }
}
// The next `count` dispatches of _compute from `base` on are the encoder's.
- (void)place:(DirectEncoderLookups&)lookups from:(size_t)base count:(size_t)count
{
    if (!_computeTask)
        _computeTask = std::make_shared<DirectComputeTask>();
    lookups.place(_computeTask, base, count);
}
- (void)endBlitEncoder:(std::vector<render::Blit>&&)blits
{
    @synchronized(self) {
        const DirectPassSamplingClose closeSampling{self};
        [self endEncoder:nil];
        if (_error || blits.empty())
            return;
        if (!directSplitSubmits() && !_compute.dispatches.empty() && [self appendInlineBlits:blits]) {
            _computeLastEncoder = _encoderIndex;
            return;
        }
        [self flushCompute];
        _blits.insert(_blits.end(), std::make_move_iterator(blits.begin()), std::make_move_iterator(blits.end()));
        _blitsLastEncoder = _encoderIndex;
        if (directSplitSubmits())
            [self flushBlits];
    }
}
- (void)endAccelerationEncoder:(void (^)(void))builds
{
    @synchronized(self) {
        // The builds are the sampled pass's work: its sampling closes after they are queued.
        const DirectPassSamplingClose closeSampling{self};
        [self endEncoder:builds];
    }
}
- (void)beginPassSampling:(std::shared_ptr<DirectPassSampling>)sampling
{
    if (!sampling)
        return;
    @synchronized(self) {
        if (!_active || _error || _status >= MTLCommandBufferStatusCommitted)
            return;
        // Earlier encoders' merged work becomes its own task, outside this pass.
        [self flushCompute];
        [self flushBlits];
        _openSampling = std::move(sampling);
        _openSamplingFirst = _tasks.count;
    }
}
- (void)closePassSampling
{
    @synchronized(self) {
        if (!_openSampling)
            return;
        auto sampling = std::exchange(_openSampling, nullptr);
        if (_error)
            return;
        // The pass's merged work becomes its own task, so its records hold nothing else.
        [self flushCompute];
        [self flushBlits];
        auto timing = _gpuTiming;
        const NSUInteger first = _openSamplingFirst;
        if (first == _tasks.count) {
            // A pass without GPU work (Dawn's writeTimestamp is an empty blit pass) still samples.
            [_tasks addObject:[^{} copy]];
        }
        const NSUInteger count = _tasks.count;
        _sampledTasks.emplace_back(first, count);
        // Every task of the pass: a run-time failure publishes MTLCounterErrorValue to the begun
        // writes and the first and last tasks open and close the pass.
        for (NSUInteger index = first; index < count; ++index) {
            void (^task)(void) = _tasks[index];
            const bool head = index == first, tail = index + 1 == count;
            _tasks[index] = [^{
                // A sampled pass is drained on both sides, and its times are those of its own jobs.
                const DirectComputeJoinScope joins(false);
                try {
                    if (head)
                        directBeginSampledPass(*sampling, *timing);
                    task();
                    if (tail)
                        directEndSampledPass(*sampling, *timing);
                } catch (...) {
                    directAbortSampledPass(*sampling, *timing);
                    throw;
                }
            } copy];
        }
    }
}
- (void)encodeForeignEvent:(id<MTLEvent>)event value:(uint64_t)value signal:(bool)signal
{
    _foreignEvents.emplace(_tasks.count, ForeignEventCommand{event, value, signal});
    [_tasks addObject:[^{} copy]];
}
- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value
{
    if (_recording)
        directRecordBufferOp(self, "signal", event, {value});
    @synchronized(self) {
        // Signal after the encoded prefix has retired. Shared events can be
        // signaled from the CPU. Ordinary events need a command on their device.
        if (_active || _status >= MTLCommandBufferStatusCommitted) {
            const char* reason = _active ? "encoder_active" : "committed";
            char detail[160];
            std::snprintf(detail, sizeof(detail), "op=command_buffer reason=%s class=%s device=%s",
                          reason, event ? object_getClassName(event) : "nil",
                          event && event.device == self.device ? "same" : "different");
            [self fail:@"Invalid Direct shared event signal" accounting:piano::direct::FailureReason::command_buffer_failed detail:detail];
            return;
        }
        if (directTraceCompute())
            std::fprintf(stderr, "direct-sync kind=signal\n");
        if (!_error) {
            [self flushCompute];
            [self flushBlits];
            _drainedEncoder = std::max(_drainedEncoder, _encoderIndex);
            if ([event respondsToSelector:@selector(setSignaledValue:)]) {
                id<MTLSharedEvent> shared = (id<MTLSharedEvent>)event;
                _directSignals.push_back({_tasks.count, shared, value});
                if ([shared isKindOfClass:NAMDirectSharedEvent.class]) {
                    if (!_tailSignalEnd || _tailSignalEnd != _tasks.count)
                        _tailSignalStart = _tasks.count;
                    _tailSignalEnd = _tasks.count + 1;
                }
                [_tasks addObject:[^{
                    directrecord::InternalSignal internal;
                    shared.signaledValue = value;
                } copy]];
            } else if (event) {
                [self encodeForeignEvent:event value:value signal:true];
            }
        }
    }
}
- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value agentMask:(uint64_t)agentMask
{
    (void)agentMask;
    [self encodeSignalEvent:event value:value];
}
- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value
{
    if (_recording)
        directRecordBufferOp(self, "wait", event, {value});
    @synchronized(self) {
        // Event waits yield the worker after retiring the encoded prefix.
        if (_active || _status >= MTLCommandBufferStatusCommitted) {
            const char* reason = _active ? "encoder_active" : "committed";
            char detail[160];
            std::snprintf(detail, sizeof(detail), "op=command_buffer reason=%s class=%s device=%s",
                          reason, event ? object_getClassName(event) : "nil",
                          event && event.device == self.device ? "same" : "different");
            [self fail:@"Invalid Direct shared event wait" accounting:piano::direct::FailureReason::command_buffer_failed detail:detail];
            return;
        }
        if (!_error) {
            [self flushCompute];
            [self flushBlits];
            _drainedEncoder = std::max(_drainedEncoder, _encoderIndex);
            if (!_fenceUses.empty())
                _fencePrefixes.try_emplace(_drainedEncoder, FencePrefix{_tasks.count});
            if (directTraceCompute())
                std::fprintf(stderr, "direct-sync kind=event_wait\n");
            if ([event respondsToSelector:@selector(signaledValue)] &&
                [event respondsToSelector:@selector(notifyListener:atValue:block:)]) {
                _waits.emplace(_tasks.count, EventWait{(id<MTLSharedEvent>)event, value});
                [_tasks addObject:[^{} copy]];
            } else if (event) {
                [self encodeForeignEvent:event value:value signal:false];
            }
        }
    }
}
- (void)updateFence:(id<MTLFence>)fence
{
    @synchronized(self) {
        if (!_active || _status >= MTLCommandBufferStatusCommitted ||
            ![fence isKindOfClass:NAMDirectFence.class] || fence.device != self.device) {
            [self fail:@"Invalid Direct fence update"];
            return;
        }
        auto* directFence = (NAMDirectFence*)fence;
        auto& use = _fenceUses[directFence.globalTraceObjectID];
        use.fence = directFence;
        use.updateEncoder = _encoderIndex;
    }
}
- (void)waitForFence:(id<MTLFence>)fence
{
    @synchronized(self) {
        if (!_active || _status >= MTLCommandBufferStatusCommitted ||
            ![fence isKindOfClass:NAMDirectFence.class] || fence.device != self.device) {
            [self fail:@"Invalid Direct fence wait"];
            return;
        }
        _hasFenceWait = true;
        if (_error)
            return;
        auto* directFence = (NAMDirectFence*)fence;
        auto& use = _fenceUses[directFence.globalTraceObjectID];
        use.fence = directFence;
        if (!use.updateEncoder) {
            // This wait may acquire an external producer even if none is
            // published yet. Put the boundary AFTER every previous encoder.
            _fenceBoundaryEncoder = _encoderIndex;
            const bool split = !_compute.dispatches.empty();
            [self flushCompute];
            [self flushBlits];
            _drainedEncoder = std::max(_drainedEncoder, _encoderIndex - 1);
            if (split)
                _tentativeSplits.insert(_tasks.count);
            if (_drainedEncoder)
                _fencePrefixes.try_emplace(_drainedEncoder, FencePrefix{_tasks.count});
            use.waitTask = std::min(use.waitTask, _tasks.count);
        } else if (use.updateEncoder < _encoderIndex) {
            if (use.updateEncoder > _drainedEncoder) {
                [self flushCompute];
                [self flushBlits];
                _drainedEncoder = std::max(_drainedEncoder, _encoderIndex - 1);
            }
            _tentativeSplits.erase(_tasks.count);
        }
    }
}
- (BOOL)acquireFenceWaits
{
    // Snapshot cross-queue fence waits before queueing so tentative compute
    // splits and trailing wait tasks are settled before worker observes self.
    // Never wait under the commit lock or take another buffer's lock.
    bool gated = false;
    @synchronized(NAMDirectFence.class) {
        for (const auto& [key, use] : _fenceUses) {
            auto* fence = use.fence;
            if (use.waitTask != NSNotFound && fence->retired && fence->producerQueue != _queue.globalTraceObjectID) {
                _fenceWaits.emplace(use.waitTask, fence->retired);
                if (fence->retired->externallyGated && dispatch_group_wait(fence->retired->group, DISPATCH_TIME_NOW) != 0)
                    gated = true;
            }
        }
    }
    // Rejoin adjacent plain compute batches only across unmatched waits.
    // Keep task indices stable for published prefixes and later waits.
    for (auto it = _tentativeSplits.rbegin(); it != _tentativeSplits.rend(); ++it) {
        const NSUInteger index = *it;
        auto left = _plainCompute.find(index - 1), right = _plainCompute.find(index);
        if (_fenceWaits.contains(index) || left == _plainCompute.end() || right == _plainCompute.end())
            continue;
        // A sampled pass's tasks carry its begin/end wrappers and bracket only its own work.
        const auto sampled = [&](NSUInteger task) {
            return std::ranges::any_of(_sampledTasks, [&](const auto& range) {
                return task >= range.first && task < range.second;
            });
        };
        if (sampled(index - 1) || sampled(index) || left->second->changed() || right->second->changed())
            continue;
        auto& first = left->second->batch;
        auto& next = right->second->batch.dispatches;
        first.single_encoder = false;
        first.dispatches.insert(first.dispatches.end(), std::make_move_iterator(next.begin()),
                                 std::make_move_iterator(next.end()));
        _tasks[index] = [^{} copy];
        _didBatch = true;
    }
    // An empty final encoder can still carry a wait.
    if (_fenceWaits.contains(_tasks.count))
        [_tasks addObject:[^{} copy]];
    return gated;
}
- (void)publishFenceUpdatesWithExternallyGated:(BOOL)externallyGated
{
    // Publish retirement points only after queueBuffer: has determined the
    // final queue-gated state, while still holding @synchronized(self) so
    // worker cannot schedule or finish this buffer beforehand.
    @synchronized(NAMDirectFence.class) {
        for (const auto& [key, use] : _fenceUses) {
            auto* fence = use.fence;
            if (!use.updateEncoder)
                continue;
            // A later event or fence may yield the worker. Release earlier
            // updates at the first such boundary after their batch drains.
            auto next = _fencePrefixes.lower_bound(use.updateEncoder);
            auto& completion = next == _fencePrefixes.end() ? _fenceCompletion : next->second.retired;
            if (!completion) {
                completion = std::make_shared<DirectFencePoint>();
                completion->externallyGated = externallyGated;
                if (next == _fencePrefixes.end()) {
                    completion->group = _done;
                } else {
                    completion->group = dispatch_group_create();
                    dispatch_group_enter(completion->group);
                }
            }
            fence->producerQueue = _queue.globalTraceObjectID;
            fence->retired = completion;
        }
    }
}
- (void)retireFencePrefixesThrough:(NSUInteger)index
{
    while (!_fencePrefixes.empty() && _fencePrefixes.begin()->second.task <= index) {
        if (auto point = _fencePrefixes.begin()->second.retired) {
            point->failed = self.status == MTLCommandBufferStatusError && !_dropped;
            dispatch_group_leave(point->group);
        }
        _fencePrefixes.erase(_fencePrefixes.begin());
    }
}
- (void)enqueue
{
    @synchronized(self) {
        if (_status == MTLCommandBufferStatusNotEnqueued) {
            _status = MTLCommandBufferStatusEnqueued;
            [self.queue queueBuffer:self task:nil externallyGated:NO];
        }
    }
}
// NO once they are over: a late one is the caller's to tell.
- (BOOL)add:(MTLCommandBufferHandler)handler to:(DirectCallbacks&)calls waiter:(BOOL)waiter __attribute__((objc_direct))
{
    @synchronized(self) {
        if (calls.over)
            return NO;
        if (!calls.returned) {
            calls.returned = dispatch_group_create();
            dispatch_group_enter(calls.returned);
        }
        auto& list = waiter ? calls.waiters : calls.handlers;
        if (!list) {
            list = [NSMutableArray array];
            gOptionalArrays.fetch_add(1, std::memory_order_relaxed);
        }
        [list addObject:[handler copy]];
        return YES;
    }
}
// A handler that comes while others run is told after them.
- (void)tell:(DirectCallbacks&)calls __attribute__((objc_direct))
{
    for (bool over = false; !over;) {
        NSArray<MTLCommandBufferHandler>* next = nil;
        @synchronized(self) {
            next = std::exchange(calls.handlers, nil);
            if (!next) {
                next = std::exchange(calls.waiters, nil);
                over = calls.over = true;
                if (calls.returned)
                    dispatch_group_leave(calls.returned);
            }
        }
        for (MTLCommandBufferHandler handler in next)
            handler(self);
    }
}
- (void)waitUntilTold:(DirectCallbacks&)calls deadline:(dispatch_time_t)deadline __attribute__((objc_direct))
{
    dispatch_group_t returned = nil;
    @synchronized(self) { returned = calls.returned; }
    if (returned && dispatch_group_wait(returned, deadline))
        gDirectDeviceState->handlers.timeout();
}
// Completed handlers of all queues run in the order of the completions, a buffer's after its scheduled ones returned. It is
// Direct's own queue that waits for those, never the client's: that may be the main queue.
- (void)tellCompleted:(dispatch_block_t)tell __attribute__((objc_direct))
{
    const auto callbacks = gDirectDeviceState->callbacks;
    dispatch_async(callbacks, ^{
        [self waitUntilTold:self->_scheduledCalls deadline:DISPATCH_TIME_FOREVER];
        if (self->_callbackQueue == callbacks)
            tell();
        else
            dispatch_async(self->_callbackQueue, tell);
    });
}
- (void)addScheduledHandler:(MTLCommandBufferHandler)handler
{
    if (directTraceCompute())
        std::fprintf(stderr, "direct-sync kind=scheduled_handler\n");
    if (handler && ![self add:handler to:_scheduledCalls waiter:NO])
        dispatch_async([_queue scheduledQueue], ^{ handler(self); });
}
- (void)addCompletedHandler:(MTLCommandBufferHandler)handler
{
    if (directTraceCompute())
        std::fprintf(stderr, "direct-sync kind=completed_handler\n");
    if (handler && ![self add:handler to:_completedCalls waiter:NO])
        [self tellCompleted:^{ handler(self); }];
}
// Metal calls these blocks, in the order they were added and on the encoding thread, at each point that ends work of
// this buffer; a block that returns YES is done. At a commit they run before the buffer takes its place in the queue, so
// what a block commits goes first. MetalFX's neural temporal scaler encodes its network's command buffers there, and
// those signal the events this buffer waits for.
- (void)addSynchronizationNotification:(DirectSynchronizationHandler)handler
{
    if (!handler)
        return;
    @synchronized(self) {
        if (!_synchronizationHandlers)
            _synchronizationHandlers = [NSMutableArray array];
        [_synchronizationHandlers addObject:handler];
    }
}
- (void)synchronizes:(const DirectSynchronization&)point
{
    if (!_synchronizationHandlers)
        return;
    for (NSUInteger next = 0;;) {
        DirectSynchronizationHandler handler;
        @synchronized(self) {
            if (next >= _synchronizationHandlers.count) {
                if (point.kind == DirectSynchronization::Commit)
                    _synchronizationHandlers = nil;
                return;
            }
            handler = _synchronizationHandlers[next];
        }
        if (!handler(self, &point)) {
            ++next;
            continue;
        }
        @synchronized(self) {
            [_synchronizationHandlers removeObjectAtIndex:next];
        }
    }
}
// Immutable once the commit has been published under the queue lock.
// In particular, this accessor must not take the command-buffer lock.
- (BOOL)singleCompute { return _singleCompute; }
- (BOOL)joinsRenderBatch { return _renderBatchEligible; }
- (void)markSubmitted
{
    uint64_t hold = 0;
    uint64_t takenAt = 0;
    bool failed = false;
    // A GPU profile capture's frame boundary (render::profile_frame): WindowServer's flush before its swap
    // (commitAndWaitUntilSubmitted) or a buffer that presents a drawable, now that every job is in the ring.
    const char* frameKind = nullptr;
    @synchronized(self) {
        if (_submittedMarked)
            return;
        _submittedMarked = true;
        frameKind = _recordSync ? "swap" : (_presents.count ? "present" : nullptr);
        directStageStamp(_stage, dstats::stage_submitted, mach_absolute_time());
        hold = std::exchange(_displayHold, 0);
        takenAt = _displayHoldTakenAt;
        // Reached with an error only from finishExecution: the buffer failed before
        // all its writes had a covering submission (the success path marks first).
        failed = _error != nil || gDirectDeviceState->lost;
    }
    if (hold) {
        // A failed frame fails its hold (once): the display drops the swaps it
        // covers instead of sampling an earlier fence (SOL review of S85A).
        NGPHold reply{};
        const uint64_t submitted = mach_absolute_time();
        const auto status = gDirectDeviceState->backend->transport->request(
            directHandoffBase + NGP_METHOD_HOLD, NGPHold{failed ? hold | NGP_HOLD_FAILED : hold}, reply);
        const uint64_t end = mach_absolute_time();
        directHoldStats.recordEnd({hold, self.globalTraceObjectID, takenAt, failed ? 0 : submitted,
                                   end, directElapsedUs(takenAt, end), nullptr}, status, failed);
    }
    if (frameKind)
        render::profile_frame(frameKind);
    if (_unsubmittedWrites) {
        std::lock_guard writes(gDirectDeviceState->unsubmittedMutex);
        gDirectDeviceState->unsubmittedWrites.erase(_unsubmittedWrites);
    }
    dispatch_group_leave(_submitted);
}
- (void)linkScheduleOrder
{
    _schedulePredecessor = [_queue linkSchedule:_scheduled];
}

- (void)markScheduled
{
    @synchronized(self) {
        if (_scheduleMarkedAt)
            return;
        if (_schedulePredecessor && dispatch_group_wait(_schedulePredecessor, DISPATCH_TIME_NOW)) {
            // Publish when the previous buffer reaches its scheduled point.
            // Encoding and issuing this buffer can proceed in the meantime.
            if (!_scheduleNotificationPending) {
                _scheduleNotificationPending = true;
                dispatch_group_notify(_schedulePredecessor, gDirectDeviceState->worker, ^{
                    [self markScheduled];
                });
            }
            return;
        }
        _schedulePredecessor = nil;
        const auto waiter = _scheduleWaitAt.exchange(directScheduleWaitClosed, std::memory_order_relaxed);
        const auto now = mach_absolute_time();
        _scheduleMarkedAt = now;
        directStageStamp(_stage, dstats::stage_scheduled, now);
        _scheduledCohort = unsigned(!_writtenSurfaces.empty()) * 2 + bool(waiter);
        auto& stats = directScheduleStats[_scheduledCohort];
        if (_error || gDirectDeviceState->lost)
            stats.failed.fetch_add(1, std::memory_order_relaxed);
        else if (!_retirementScheduling) {
            const bool atIssue = _submittedMarked;
            (atIssue ? stats.atIssue : stats.atEntry).fetch_add(1, std::memory_order_relaxed);
            if (atIssue)
                stats.reasons[unsigned(_scheduleReason)].fetch_add(1, std::memory_order_relaxed);
        }
        const auto begin = waiter ? waiter : _scheduleCommitAt;
        if (begin)
            stats.hist[scheduleWait].record(directElapsedUs(begin, now));
        if (const auto issued = _renderCompletion ? _renderCompletion->last_issue.load(std::memory_order_relaxed) : 0)
            stats.hist[submittedToScheduled].record(directElapsedUs(issued, now));
        if (!_kernelStartTime)
            _kernelStartTime = gpu_timing::mach_seconds(now);
        if (_status < MTLCommandBufferStatusScheduled)
            _status = MTLCommandBufferStatusScheduled;
        if (_scheduledCalls.returned)
            dispatch_async([_queue scheduledQueue], ^{ [self tell:self->_scheduledCalls]; });
        else
            _scheduledCalls.over = true;
        dispatch_group_leave(_scheduled);
    }
}

// Every job of this buffer is in the ring. From its submission on, PianoA830 holds a CPU
// IOSurfaceLock, of any process, on each surface the job writes until the last writer retired
// (NativeAdrenoSurfaceSync), and GPU readers follow in ring order: a surface can be handed on now.
- (void)markScheduledAfterSubmitting:(DirectScheduleReason)boundary
{
    _scheduleReason = boundary;
    if (boundary != DirectScheduleReason::existingIssue)
        return;
    [self markSubmitted];
    [self markScheduled];
}
// Only preclaimed single-IB commands can share a submission. Keep their
// original batches intact through completion, including validation failures.
- (unsigned)issueTogether:(NAMDirectCommandBuffer* const __strong*)commands available:(unsigned)available
                   window:(DirectComputeWindow&)window first:(unsigned)first
{
    size_t total = 0;
    unsigned count = 0;
    for (; count < available; ++count) {
        const auto size = commands[count]->_compute.dispatches.size();
        if (size > directMaxDispatches() - total || commands[count].error)
            break;
        total += size;
    }
    if (count < 2)
        return 0;
    native::Engine::Batch combined;
    combined.dispatches.reserve(total);
    std::array<size_t, native::max_compute_depth - 1> starts{};
    for (unsigned i = 0; i < count; ++i) {
        const auto& work = commands[i]->_compute.dispatches;
        const size_t start = combined.dispatches.size();
        combined.dispatches.insert(combined.dispatches.end(), work.begin(), work.end());
        if (i) {
            starts[i - 1] = start;
            combined.dispatches[start].barrier_before = true;
        }
        window.sinks[i] = commands[i]->_gpuTiming.get();
    }
    const auto accepted = gDirectDeviceState->computeSubmits.load();
    try {
        window.issue(combined, std::span(starts).first(count - 1), {}, ((1u << count) - 1) << first);
    } catch (const std::logic_error&) {
        // The combined batch fits one chunk. On pre-submit validation
        // failure, run separately to attribute the error to its owner.
        // Never retry ambiguous submissions or a failed wait.
        if (window.engine.has_unretired_work() || gDirectDeviceState->computeSubmits.load() != accepted)
            throw;
        return 0;
    }
    return count;
}
- (dispatch_block_t)runComputeWindow
{
    DirectComputeWindow window;
    window.sinks = {_gpuTiming.get()};
    // Only the leader can span multiple IBs. Issue it exactly once, outside
    // the retryable single-IB join. Already committed followers can use the
    // remaining slots after its last chunk, with the usual IB end + preamble.
    NAMDirectCommandBuffer* commands[native::max_compute_depth + 1] = {self};
    unsigned count = 1, issued = 0;
    try {
        if (!_singleCompute) {
            window.issue(_compute);
            ++issued;
        }
        const unsigned limit = window.pending == directComputeDepth() ? issued : issued + directComputeDepth();
        // The client can commit more commands during PM4 preparation.
        // Check again after each submit without waiting for new arrivals.
        bool coalesce = directCoalesceCommands();
        while (issued < limit) {
            while (count < limit && (coalesce || count == issued)) {
                auto* next = [_queue takeComputeFollower];
                if (!next)
                    break;
                commands[count++] = next;
                [next linkScheduleOrder];
                [next markScheduled];
            }
            if (issued == count)
                break;
            if (coalesce && count - issued > 1) {
                const auto joined = [self issueTogether:commands + issued available:count - issued window:window first:issued];
                if (joined) {
                    issued += joined;
                    continue;
                }
                coalesce = false;
            }
            auto* command = commands[issued];
            window.sinks = {command->_gpuTiming.get()};
            try {
                if (!command.error)
                    window.issue(command->_compute, {}, {}, 1u << issued);
            } catch (const std::exception& error) {
                // A rejected submit drains the accepted prefix. A lost
                // connection cannot establish any outstanding completion.
                if (window.engine.has_unretired_work())
                    throw;
                [command failWith:error];
            }
            ++issued;
        }
        window.drain();
    } catch (const std::exception& error) {
        window.checkLoss();
        unsigned pending = window.commandsWithStatus(native::FenceStatus::pending);
        // A failed submit can leave an XR producer prefix or an ambiguous
        // doorbell in flight without returning a fence to the window.
        if (window.engine.has_unretired_work())
            pending |= window.submitting;
        const unsigned discarded = window.commandsWithStatus(native::FenceStatus::discarded);
        for (unsigned i = 0; i < count; ++i)
            if (i >= issued || ((pending | discarded) & (1u << i)))
                [commands[i] failWith:error];
        for (unsigned i = 0; i < count; ++i) {
            if (!(pending & (1u << i)))
                continue;
            auto* command = commands[i];
            command->_dropped = false;
            command->_commandResidency->pendingBatch = std::move(command->_compute);
            gDirectDeviceState->pendingComputeResidency[i] = command->_commandResidency;
        }
    }
    auto* group = [NSMutableArray<NAMDirectCommandBuffer*> arrayWithCapacity:count];
    for (unsigned i = 0; i < count; ++i)
        [group addObject:commands[i]];
    return ^{
        bool hasEndpoints = false;
        if (!gDirectDeviceState->lost)
            for (NAMDirectCommandBuffer* command in group)
                hasEndpoints |= !command.error && bool(command->_gpuTiming->first);
        const auto clock = hasEndpoints ? directCompletionClockSample() : gpu_timing::ClockSample{};
        for (NAMDirectCommandBuffer* command in group)
            [command finishExecutionAt:clock];
    };
}
- (void)parkForForeignEvent:(const ForeignEventCommand&)operation resumeAt:(NSUInteger)next
{
    // An independent queue lets a signal run even if a wait on the same
    // foreign device has already been submitted.
    auto queue = [operation.event.device newCommandQueue];
    auto command = [queue commandBuffer];
    if (!command)
        throw std::runtime_error("Direct could not create a command buffer for a foreign event");
    if (operation.signal)
        [command encodeSignalEvent:operation.event value:operation.value];
    else
        [command encodeWaitForEvent:operation.event value:operation.value];

    const auto token = traceObjectID();
    auto worker = gDirectDeviceState->worker;
    __block bool completed = false; // Read and written on the Direct worker only.
    [command addCompletedHandler:^(id<MTLCommandBuffer> buffer) {
        const bool succeeded = buffer.status == MTLCommandBufferStatusCompleted;
        dispatch_async(worker, ^{
            completed = succeeded;
            directWake(token);
        });
    }];
    [command commit];
    NSString* timeoutReason = operation.signal ? @"Direct foreign event signal timed out" : @"Direct event wait timed out";
    directPark(token, ^(bool expired) {
        if (expired) {
            gDirectDeviceState->eventPark.timeout();
            [self fail:timeoutReason];
        } else if (!completed && !gDirectDeviceState->lost) {
            [self fail:@"Direct foreign event command buffer failed"];
        }
        [self runTasksFrom:next];
    });
}
- (void)clearExternalGateIfSatisfiedFrom:(NSUInteger)nextIndex
{
    if (!_ownExternallyGated)
        return;
    if (!_fenceWaits.empty())
        return;
    if (_foreignEvents.lower_bound(nextIndex) != _foreignEvents.end())
        return;
    if (_waits.lower_bound(nextIndex) != _waits.end())
        return;
    _ownExternallyGated = false;
    [_queue clearRunningExternalGate];
}
- (NSArray<NAMDirectCommandBuffer*>*)runRenderFollowers
{
    NSMutableArray<NAMDirectCommandBuffer*>* joined = nil;
    while (NAMDirectCommandBuffer* next = [_queue takeRenderFollower]) {
        [next linkScheduleOrder];
        if (!joined)
            joined = [NSMutableArray array];
        [joined addObject:next];
        ++gDirectDeviceState->joinedRenderBuffers;
        // Each follower keeps its own residency and timing scope. The shared
        // drain below is the only coalesced operation; all render commands
        // still execute in queue order and no completion is published early.
        @try {
            try {
                next->_renderCompletion = std::make_shared<render::RenderCompletion>(next->_gpuTiming);
                render::RenderResidencyScope residency(next->_commandResidency, next->_renderCompletion,
                                                        next->_commandResidency->renderWorkerStats.get());
                gpu_timing::Scope capture(*next->_gpuTiming);
                const DirectComputeJoinScope joins(true);
                for (NSUInteger index = 0; index < next->_tasks.count; ++index)
                    next->_tasks[index]();
            } catch (const std::exception& error) {
                [next failWith:error];
                break;
            } catch (...) {
                [next fail:@"Direct render follower failed"];
                break;
            }
        } @catch (NSException* exception) {
            [next fail:exception.reason];
            break;
        }
    }
    return joined;
}
struct DirectTaskResult {
    NSArray<NAMDirectCommandBuffer*>* submitted;
    dispatch_block_t finish;
};

- (void)runTasksFrom:(NSUInteger)first
{
    DirectTaskResult result{};
    @autoreleasepool {
        result = [self prepareTasksFrom:first];
    }
    // Publish either result only after the worker's task scopes and pool
    // have drained. A parked command still owns its encode lane.
    if (result.submitted)
        directEnqueueRetirement(result.submitted);
    else if (result.finish)
        directFinishInOrder(result.finish);
    else
        return;
    [_queue completedBuffer];
}

- (DirectTaskResult)prepareTasksFrom:(NSUInteger)first
{
    // W-107 worker_jobs: the jobs this run submits on this thread; a caller's concurrent
    // replaceRegion / getBytes submits on its own thread and is not this buffer's.
    estats::JobAttribution jobAttribution(_stage.workerJobs);
    native::detail::SubmitQueueScope submitQueue([_queue submitQueue]);
    NSArray<NAMDirectCommandBuffer*>* submitted = nil;
    NSArray<NAMDirectCommandBuffer*>* joined = nil;
    bool publishPresents = false;
    if (gDirectDeviceState->lost)
        [self fail:@"PianoA830 connection has unretired work"];
    if (!self.error) {
        bool started = false;
        @try {
            try {
                // Render, blit and compute share the connection and can
                // reference the same storage.
                directResyncWork(false);
                started = true;
                if (_windowCompute) {
                    directDrainPendingRender(DirectDrainWhy::windowCompute);
                    return {nil, [self runComputeWindow]};
                }
                if (!_renderCompletion)
                    _renderCompletion = std::make_shared<render::RenderCompletion>(_gpuTiming);
                render::RenderResidencyScope residency(_commandResidency, _renderCompletion,
                    _commandResidency ? _commandResidency->renderWorkerStats.get() : nullptr);
                gpu_timing::Scope capture(*_gpuTiming);
                auto& renderer = render::unwrap(gDirectDeviceState->backend->render);
                const DirectComputeJoinScope joins(!_pipelinedRenderTasks.empty() || !_pipelinedBlitTasks.empty());
                [self clearExternalGateIfSatisfiedFrom:first];
                for (NSUInteger index = first; index < _tasks.count; ++index) {
                    if (!_fencePrefixes.empty() && _fencePrefixes.begin()->second.task <= index) {
                        directDrainPendingRender(DirectDrainWhy::fencePrefix);
                        [self retireFencePrefixesThrough:index];
                    }
                    // Normally the serial worker already retired the
                    // producer. A busy queue or event can delay it.
                    // Yield as for an event so its queue can progress.
                    while (!_fenceWaits.empty() && _fenceWaits.begin()->first == index) {
                        auto point = _fenceWaits.begin()->second;
                        if (dispatch_group_wait(point->group, DISPATCH_TIME_NOW)) {
                            directDrainPendingRender(DirectDrainWhy::fenceWait);
                            [self markScheduled];
                            const auto token = traceObjectID();
                            directPark(token, ^(bool expired) {
                                if (expired) {
                                    gDirectDeviceState->fencePark.timeout();
                                    [self fail:@"Direct fence wait timed out"];
                                }
                                [self runTasksFrom:index];
                            });
                            dispatch_group_notify(point->group, gDirectDeviceState->worker, ^{ directWake(token); });
                            return {};
                        }
                        _fenceWaits.erase(_fenceWaits.begin());
                        if (point->failed)
                            throw std::runtime_error("Direct fence producer failed");
                    }
                    if (auto foreign = _foreignEvents.find(index); foreign != _foreignEvents.end()) {
                        directDrainPendingRender(DirectDrainWhy::foreignEvent);
                        [self markScheduled];
                        [self parkForForeignEvent:foreign->second resumeAt:index + 1];
                        return {};
                    }
                    // A terminal shared-event signal belongs to the
                    // fence's retirement. The producer can finish
                    // submitting without draining the GPU to signal it.
                    if (_tailSignalEnd == _tasks.count && index == _tailSignalStart &&
                        _fencePrefixes.empty()) {
                        _signalAtRetirement = true;
                        break;
                    }
                    auto wait = _waits.find(index);
                    if (wait != _waits.end()) {
                        auto& state = *gDirectDeviceState;
                        id<MTLSharedEvent> event = wait->second.event;
                        auto* direct = [event isKindOfClass:NAMDirectSharedEvent.class]
                            ? (NAMDirectSharedEvent*)event : nil;
                        const auto value = wait->second.value;
                        const auto token = traceObjectID();
                        const bool pending = direct ? [direct registerWorker:token atValue:value]
                                                    : event.signaledValue < value;
                        if (pending) {
                            // At the head this command owns no GPU prefix.
                            // Let the earlier producer retire while we park.
                            if (index != 0)
                                directDrainPendingRender(DirectDrainWhy::eventPark);
                            [self markScheduled];
                            if (!direct) {
                                if (!state.foreignEventListener)
                                    state.foreignEventListener = [[MTLSharedEventListener alloc] initWithDispatchQueue:state.worker];
                                // Registration also fires if the event advanced after the poll.
                                // The listener runs on the worker and carries no command references.
                                [event notifyListener:state.foreignEventListener atValue:value
                                                 block:^(id<MTLSharedEvent>, uint64_t reached) {
                                    if (reached >= value)
                                        directWake(token);
                                }];
                            }
                            directPark(token, ^(bool expired) {
                                [direct removeWorker:token];
                                if (expired) {
                                    gDirectDeviceState->eventPark.timeout();
                                    [self fail:@"Direct event wait timed out"];
                                }
                                [self runTasksFrom:index + 1];
                            });
                            return {};
                        }
                    }
                    [self clearExternalGateIfSatisfiedFrom:index + 1];
                    // A ready shared-event wait has only an empty marker
                    // task. A pending wait already drained before parking.
                    if (wait == _waits.end() && !_pipelinedRenderTasks.contains(index) &&
                        !_pipelinedBlitTasks.contains(index) && !_computeTasks.contains(index)) {
                        directDrainPendingRender(DirectDrainWhy::task);
                    }
                    _tasks[index]();
                }
                // Only a render-only leader may pull in render-only followers. In particular,
                // a present is dispatched after this loop and must remain ahead of later work.
                joined = _renderBatchEligible ? [self runRenderFollowers] : nil;
                // Let a held display swap program only once the frame
                // has a covering fence in the ring.
                const auto boundary = directSubmitPendingRender();
                [self markScheduledAfterSubmitting:boundary];
                for (NAMDirectCommandBuffer* next in joined)
                    [next markScheduledAfterSubmitting:boundary];
                if (boundary == DirectScheduleReason::existingIssue &&
                    (renderer.pending_count() || directRetirementCount.load(std::memory_order_acquire))) {
                    NSMutableArray<NAMDirectCommandBuffer*>* group = [NSMutableArray arrayWithObject:self];
                    if (joined)
                        [group addObjectsFromArray:joined];
                    submitted = group;
                } else {
                    directDrainPendingRender();
                    publishPresents = true;
                }
            } catch (const std::exception& error) {
                if (started && gDirectDeviceState->backend->compute->has_unretired_work()) {
                    _commandResidency->pendingTasks = _tasks;
                    gDirectDeviceState->pendingComputeResidency[0] = _commandResidency;
                }
                auto& renderer = render::unwrap(gDirectDeviceState->backend->render);
                if (started && renderer.pending_count() && !renderer.lost() && !renderer.recovery_pending()) {
                    try {
                        directDrainPendingRender(DirectDrainWhy::error);
                    } catch (...) {
                    }
                }
                if (renderer.lost())
                    directLoseDevice();
                [self failWith:error];
            }
        } @catch (NSException* exception) {
            auto& renderer = render::unwrap(gDirectDeviceState->backend->render);
            if (started && renderer.pending_count() && !renderer.lost() && !renderer.recovery_pending()) {
                try {
                    directDrainPendingRender(DirectDrainWhy::error);
                } catch (...) {
                }
            }
            if (renderer.lost())
                directLoseDevice();
            [self fail:exception.reason];
        }
    }
    if (submitted)
        return {submitted, nil};
    return {nil, [^{
        [self failDiscardedRender];
        if (publishPresents && !self.error)
            [self publishRenderPresents];
        [self finishExecution];
        for (NAMDirectCommandBuffer* next in joined)
            [next finishExecution];
    } copy]};
}
- (const render::RenderCompletion*)renderCompletion
{
    return _renderCompletion.get();
}
- (BOOL)renderCompletionReady
{
    return !_renderCompletion || _renderCompletion->ready();
}
- (unsigned)scheduleBoundaryCohort
{
    @synchronized(self) {
        return _scheduleMarkedAt ? _scheduledCohort
            : unsigned(!_writtenSurfaces.empty()) * 2 + bool(_scheduleWaitAt.load(std::memory_order_relaxed));
    }
}
- (std::optional<uint64_t>)retiredGpuEndpoint
{
    if (![self renderCompletionReady] || (_renderCompletion && _renderCompletion->discarded))
        return {};
    if (const auto timing = gpu_timing::timestamps(_gpuTiming->last))
        return timing->end;
    return {};
}
- (void)noteRetirementWithGroupEnd:(std::optional<uint64_t>)end
{
    _retirementNoted = true;
    @synchronized(self) {
        _retirementScheduling = !_scheduleMarkedAt;
    }
    _retirementGroupEnd = end;
}
- (BOOL)retireSubmittedRenderAtDeadline:(BOOL)expired
{
    if (gDirectDeviceState->lost) {
        [self fail:@"PianoA830 connection has unretired work"];
        return NO;
    }
    if (_renderCompletion &&
        render::unwrap(gDirectDeviceState->backend->render).note_unverified_completion(*_renderCompletion)) {
        [self fail:expired ? @"PianoA830 render completion timed out" : @"PianoA830 render completion unavailable"];
        return YES;
    }
    // An issued render group has no side-compute residency. Inflight uses
    // end here even if a worker drain still owns a reconciled submission.
    _commandResidency->retireGpuUses();
    [self failDiscardedRender];
    return NO;
}
// Another command buffer's drain may have retired this one's jobs.
- (void)failDiscardedRender
{
    if (_renderCompletion && _renderCompletion->discarded) {
        _dropped = true;
        [self fail:@"PianoA830 render fence discarded by GPU recovery"];
    }
}
- (void)failWith:(const std::exception&)error
{
    if (auto* status = dynamic_cast<const std::system_error*>(&error))
        _dropped |= status->code().value() == NativeAdrenoAbiFenceDiscarded;
    [self fail:@(error.what())];
}

- (void)publishRenderPresents
{
    if (!_presents.count)
        return;
    gDirectPresents.fetch_add(_presents.count, std::memory_order_relaxed);
    const auto cohort = [self scheduleBoundaryCohort];
    const auto queued = mach_absolute_time();
    for (void (^present)(void) in _presents) {
        dispatch_async(gDirectDeviceState->presentation, ^{
            directScheduleStats[cohort].hist[retireToPresent].record(directElapsedUs(queued, mach_absolute_time()));
            @try { present(); }
            @catch (NSException* exception) {
                const char* why = exception.reason ? exception.reason.UTF8String : "present exception";
                char detail[256];
                std::snprintf(detail, sizeof(detail), "op=present detail=%.220s", why);
                piano::direct::record_failure(piano::direct::FailureReason::present_failed, detail);
                fprintf(stderr, "native-metal direct: present: %s\n", why);
            }
        });
    }
}
- (void)finishExecution
{
    const bool hasEndpoints = !gDirectDeviceState->lost && !self.error && bool(_gpuTiming->first);
    [self finishExecutionAt:hasEndpoints ? directCompletionClockSample() : gpu_timing::ClockSample{}];
}
// Requested encoder execution status: when the buffer failed and its factory requested
// MTLCommandBufferErrorOptionEncoderExecutionStatus, report every encoder in recorded order
// through MTLCommandBufferEncoderInfoErrorKey, with the debug groups still open on it.
- (void)attachRequestedEncoderInfo
{
    @synchronized(self) {
        if (!_error || !(_errorOptions & MTLCommandBufferErrorOptionEncoderExecutionStatus))
            return;
        const auto count = _encoderIndex;
        auto* info = [NSMutableArray array];
        for (uint64_t ordinal = 1; ordinal <= count; ++ordinal) {
            auto* label = @"";
            NSMutableArray<NSString*>* signposts = nil;
            auto state = MTLCommandEncoderErrorStatePending;
            if (ordinal <= _encoderRecords.size()) {
                const auto& record = _encoderRecords[ordinal - 1];
                label = record.label ?: @"";
                // Mutable: the open-group loop below appends to the same list.
                signposts = [record.signposts mutableCopy];
                state = record.faulted ? MTLCommandEncoderErrorStateFaulted
                                        : record.ended ? MTLCommandEncoderErrorStateCompleted
                                                       : MTLCommandEncoderErrorStateAffected;
            }
            for (const auto& frame : _debugStack.frames)
                if (frame.index == ordinal) {
                    if (!signposts)
                        signposts = [NSMutableArray array];
                    [signposts addObject:frame.label];
                }
            [info addObject:[[NAMDirectEncoderInfo alloc] initWithLabel:label signposts:signposts errorState:state]];
        }
        NSMutableDictionary* userInfo = [_error.userInfo mutableCopy] ?: [NSMutableDictionary dictionary];
        userInfo[MTLCommandBufferEncoderInfoErrorKey] = info;
        _error = [NSError errorWithDomain:_error.domain code:_error.code userInfo:userInfo];
    }
}
// W-107: this buffer's stamps into its queue's ring, once, as its completed handlers start.
- (void)recordStages
{
    directStageStamp(_stage, dstats::stage_completed, mach_absolute_time());
    NAMDirectQueue* queue = _queue;
    directStageRecord(_stage, [queue stageRing], size_t([queue maxCommandBufferCount]) * 8);
}
- (void)finishExecutionAt:(gpu_timing::ClockSample)clock
{
    [self failDiscardedRender];
    if (_commandResidency->mesh && !self.error && !gDirectDeviceState->lost)
        if (NSString* reason = directMeshFailure(*_commandResidency->mesh))
            [self fail:reason];
    // Not while some of its work may still run.
    _dropped &= !gDirectDeviceState->lost && !_commandResidency->pendingTasks && [self renderCompletionReady];
    if (_signalAtRetirement && !self.error && !gDirectDeviceState->lost) {
        @try {
            for (NSUInteger index = _tailSignalStart; index < _tailSignalEnd; ++index)
                _tasks[index]();
        } @catch (NSException* error) {
            [self fail:error.reason];
        }
    }
    std::vector<DirectEventSignal> signals;
    uint64_t signalToken = 0;
    @synchronized(self) {
        signals.swap(_directSignals);
        signalToken = _signalToken;
    }
    // Another queue waits for a dropped job to be over, not to have worked (donor
    // gpu_abi.h: "A skipped job still signals"). A signal that ran is unchanged,
    // the value only grows.
    if (_dropped) {
        directrecord::InternalSignal internal;
        for (const auto& signal : signals)
            signal.event.signaledValue = signal.value;
    }
    if (signalToken)
        for (const auto& signal : signals)
            if ([signal.event isKindOfClass:NAMDirectSharedEvent.class])
                [(NAMDirectSharedEvent*)signal.event clearCommittedSignal:signalToken];
    [self releaseQueueAdmission];
    [self attachRequestedEncoderInfo];
    if (!_retirementNoted)
        [self noteRetirementWithGroupEnd:[self retiredGpuEndpoint]];
    [self markScheduled];
    [self markSubmitted];
    MTLCommandBufferStatus finalStatus;
    @synchronized(self) {
        const uint64_t retiredAt = mach_absolute_time();
        _kernelEndTime = gpu_timing::mach_seconds(retiredAt);
        uint64_t gpuDoneAt = retiredAt;
        uint32_t stageFlags = _writtenSurfaces.empty() ? 0 : dstats::record_writes_surface;
        if (!_error && !gDirectDeviceState->lost) {
            if (!_gpuTiming->first) {
                // An empty buffer has only its scheduled and completed host times.
                _gpuStartTime = _kernelStartTime;
                _gpuEndTime = _kernelEndTime;
            } else if (clock.mach) {
                const auto first = gpu_timing::timestamps(_gpuTiming->first);
                const auto last = gpu_timing::timestamps(_gpuTiming->last);
                if (first && last && gpu_timing::counter_delta(first->begin, last->end) < gpu_timing::counter_period / 2) {
                    _gpuStartTime = gpu_timing::correlated_seconds(clock, first->begin);
                    _gpuEndTime = gpu_timing::correlated_seconds(clock, last->end);
                    gpuDoneAt = directSecondsToTicks(_gpuEndTime);
                    stageFlags |= dstats::record_gpu_clock;
                }
            }
        }
        finalStatus = _status = _error ? MTLCommandBufferStatusError : MTLCommandBufferStatusCompleted;
        if (finalStatus == MTLCommandBufferStatusError) {
            stageFlags |= dstats::record_error;
            if (_decodes)
                _decodes->store(0);
        }
        directStageStamp(_stage, dstats::stage_retired, retiredAt);
        directStageStamp(_stage, dstats::stage_gpu_done, gpuDoneAt);
        _stage.flags.store(stageFlags, std::memory_order_relaxed);
    }
    if (_retirementNoted) {
        auto& stats = directScheduleStats[_scheduledCohort];
        const bool atRetire = _retirementScheduling && finalStatus == MTLCommandBufferStatusCompleted;
        if (atRetire) {
            stats.atRetire.fetch_add(1, std::memory_order_relaxed);
            stats.reasons[unsigned(_scheduleReason)].fetch_add(1, std::memory_order_relaxed);
        }
        const auto ownEnd = [self retiredGpuEndpoint];
        bool haveScheduleLatency = false;
        if (finalStatus == MTLCommandBufferStatusCompleted && ownEnd && _retirementGroupEnd) {
            const auto groupEnd = *_retirementGroupEnd;
            const auto lag = gpu_timing::counter_delta(*ownEnd, groupEnd);
            // A missing or out-of-order endpoint must not look like a
            // many-hour wait across the counter wrap.
            if (lag < gpu_timing::counter_period / 2) {
                const double tailLag = double(lag) / gpu_timing::counter_frequency;
                stats.hist[groupTailLag].record(uint64_t(tailLag * 1e6));
                if (atRetire && _gpuEndTime) {
                    haveScheduleLatency = true;
                    const double ready = _gpuEndTime + tailLag;
                    const double scheduled = gpu_timing::mach_seconds(_scheduleMarkedAt);
                    stats.hist[readyToScheduled].record(uint64_t(std::max(0.0, scheduled - ready) * 1e6));
                }
            }
        }
        if (atRetire && !haveScheduleLatency)
            stats.missingEndpoint.fetch_add(1, std::memory_order_relaxed);
        _retirementNoted = false;
    }
    // The thread that retired a job can still hold it. What the client can see go goes with this buffer's own
    // references, before anyone hears of the completion.
    if (_renderCompletion && _renderCompletion->ready())
        _retiredMemory = _renderCompletion->take_owners().memory;
    _renderCompletion.reset();
    // A timed-out submission can still publish endpoints during recovery.
    _gpuTiming.reset();
    if (gDirectDeviceState->lost) {
        if (!_residency)
            _residency = [NSMutableSet set];
        if (_declaredResidencySets)
            [_residency unionSet:_declaredResidencySets];
        if (_queueResidencySets)
            [_residency unionSet:_queueResidencySets];
        for (const auto& set : _commandResidency->resident)
            [_residency addObjectsFromArray:set.memory->allocations];
        if (_residency.count) {
            auto& state = *gDirectDeviceState;
            std::lock_guard guard(state.abandonedResidencyMutex);
            if (!state.abandonedResidency) {
                state.abandonedResidency = _residency;
                state.abandonedResidencyCount.store(_residency.count, std::memory_order_relaxed);
            }
        }
    }
    _commandResidency.reset();
    // A failure before a recorded boundary must also release followers.
    if (!_fencePrefixes.empty())
        [self retireFencePrefixesThrough:NSUIntegerMax];
    if (_fenceCompletion)
        _fenceCompletion->failed = finalStatus == MTLCommandBufferStatusError && !_dropped;
    dispatch_group_leave(_done);
    directEnqueueCleanup(^{ [self releaseOwnersAndDispatchCompletion]; });
}

- (void)releaseOwnersAndDispatchCompletion
{
    // _done now publishes the GPU outcome and the verified IOSurface uses.
    // A client deallocator can wait on this command or submit and wait for
    // more GPU work. External waiters see these releases: they wait for _completedCalls.
    @autoreleasepool {
        _compute = {};
        _tasks = nil;
        _pipelinedRenderTasks.clear();
        _pipelinedBlitTasks.clear();
        _computeTasks.clear();
        _lastRenderLink.reset();
        _commandArena.reset();
        _retiredMemory.clear();
        _presents = nil;
        _waits.clear();
        _foreignEvents.clear();
        _fenceWaits.clear();
        _fenceUses.clear();
        _residency = nil;
        _declaredResidencySets = nil;
        _queueResidencySets = nil;
        decltype(_heldReferences)().swap(_heldReferences);   // empty before the first deallocator runs, its table freed
    }
    @synchronized(self) {
        if (!_error) {
            ++gDirectDeviceState->commandBuffers;
            if (_didBatch)
                ++gDirectDeviceState->batchedCommandBuffers;
        }
        if (!_completedCalls.handlers && !_completedCalls.waiters) {
            [self recordStages];
            [self tell:_completedCalls];
            return;
        }
    }
    [self tellCompleted:^{
        [self recordStages];
        [self tell:self->_completedCalls];
    }];
}
// _MTLCommandBuffer's commitAndHold is commit with wakeOnCommit cleared (Metal 0x1942c6b3c: a byte store, then
// commit): the work is committed and the queue is not woken for it alone. OpenGL's renderer ends command
// buffers with it; forwarded, nothing in them was committed. It commits here, so work never waits longer
// than it does on Apple's device.
- (void)commitAndHold { [self commit]; }
- (void)commit
{
    [self synchronizes:{DirectSynchronization::Commit}];
    bool registerCB = false;
    std::weak_ptr<DirectCommandResidency> traceResidencyWeak;
    // Keeps what the commit looks at until the lock is free: the last reference to a texture can run a deallocator of
    // the application.
    std::shared_ptr<const DirectReach> reach;
    @synchronized(self) {
        if (_status >= MTLCommandBufferStatusCommitted)
            return;
        if (_recording)
            directrecord::Recorder::shared().with([&](directrecord::Recorder& r) {
                if (r.currentUnlocked(self))
                    r.lineUnlocked("commit %u %d %llu", r.refUnlocked(self), _recordSync ? 1 : 0,
                                   (unsigned long long)r.microsUnlocked());
            });
        _scheduleCommitAt = mach_absolute_time();
        directStageStamp(_stage, dstats::stage_commit, _scheduleCommitAt);
        if (!_stage.at[dstats::stage_encode].load(std::memory_order_relaxed))
            directStageStamp(_stage, dstats::stage_encode, _scheduleCommitAt);
        if (_active)
            [self fail:@"Direct command buffer committed with an open encoder"];
        _queueResidencySets = [self.queue residencySets];
        auto& resident = _commandResidency->resident;
        resident.reserve(_declaredResidencySets.count + _queueResidencySets.count);
        for (id<MTLResidencySet> set in _declaredResidencySets)
            resident.push_back({[(NAMDirectResidencySet*)set residentMemory], false});
        for (id<MTLResidencySet> set in _queueResidencySets)
            resident.push_back({[(NAMDirectResidencySet*)set residentMemory], true});
        if (!_error)
            reach = [self settleLookups];
        for (const auto& kernel : std::exchange(_kernelLookups, {}))
            directCountKernelLookups(kernel);
        // Only a pure compute command can lead a window. Events, presents,
        // residency declarations and other tasks remain host boundaries.
        const bool computeOnly = directComputeDepth() > 1 && !_error && !_tasks.count &&
            !_presents.count && !_residency && _scenes.empty() && _blits.empty() &&
            _compute.blits.empty() && !_compute.dispatches.empty() && !_hasFenceWait &&
            _writtenSurfaces.empty();
        _singleCompute = computeOnly && directChunkEnd(_compute, 0) == _compute.dispatches.size();
        _windowCompute = _singleCompute || (computeOnly && directCoalesceCommands());
        // QuartzCore flushes radial gradients into many adjacent render-only CBs.
        // Only this exact shape may share a drain: no host work, IPC, presentation,
        // blit, event or fence boundary is folded into another command. Compute work between
        // the passes (the backdrop blurs of an Apple4 device) is one more IB of their job.
        _renderBatchEligible = !_error && _sampledTasks.empty() && !_pipelinedRenderTasks.empty() && !_hostCompute &&
            _tasks.count == _pipelinedRenderTasks.size() + _computeTasks.size() &&
            !_presents.count && !_residency && _compute.dispatches.empty() && _compute.blits.empty() &&
            _blits.empty() && _waits.empty() && _foreignEvents.empty() && _fenceUses.empty() &&
            _fenceWaits.empty() && _fencePrefixes.empty() && !_hasFenceWait;
        if (directTraceCompute())
            std::fprintf(stderr, "direct-command dispatches=%zu blits=%zu tasks=%zu single_ib=%u encoders=%u\n",
                         _compute.dispatches.size(), _compute.blits.size() + _blits.size(),
                         size_t(_tasks.count), unsigned(_singleCompute), _tracedEncoders);
        if (_windowCompute) {
            _didBatch = _compute.dispatches.size() > 1;
        } else {
            if (!_error) {
                [self flushCompute];
                [self flushBlits];
            }
            _compute = {};
            _blits.clear();
        }
        _callbackQueue = [self.queue callbackQueue];
        _commandResidency->resources = _residency;
        if (_residency)
            for (id resource in _residency)
                directRetainHeapLeases(resource, _commandResidency->heapLeases,
                                       _commandResidency->heapLeaseKeys);
        for (const auto& set : resident)
            for (id allocation in set.memory->allocations)
                directRetainHeapLeases(allocation, _commandResidency->heapLeases,
                                       _commandResidency->heapLeaseKeys);
        if (!_accesses.empty()) {
            const std::lock_guard lock(gDirectDeviceState->inflightMutex);
            _commandResidency->serial = ++gDirectDeviceState->committedSerial;
            gDirectDeviceState->inflight.emplace(_commandResidency->serial, std::move(_accesses));
        }
        _commandResidency->surfaces.commit();
        if (_coveredRangeUpdates)
            gCoveredRangeUpdates.fetch_add(_coveredRangeUpdates, std::memory_order_relaxed);
        _status = MTLCommandBufferStatusCommitted;
        if (render::RuntimeTrace::any_heap_capturing()) {
            if (!_heapTracked) {
                _heapTracked = true;
                registerCB = true;
            }
            traceResidencyWeak = _commandResidency;
        }
        // Determine this buffer's own external dependencies before queueing.
        // Publish fence retirement points and committed-signal promises only
        // after queueBuffer: has atomically returned the final queueGated state.
        bool externallyGated = !_foreignEvents.empty();
        if (!externallyGated && !_waits.empty()) {
            for (const auto& [index, wait] : _waits) {
                auto* direct = [wait.event isKindOfClass:NAMDirectSharedEvent.class]
                    ? (NAMDirectSharedEvent*)wait.event : nil;
                bool satisfied = direct ? [direct canReachValueFromCommitted:wait.value]
                                        : (wait.event.signaledValue >= wait.value);
                if (!satisfied && direct) {
                    for (const auto& sig : _directSignals)
                        if (sig.task < index && sig.event == direct && sig.value >= wait.value) {
                            satisfied = true;
                            break;
                        }
                }
                if (!satisfied) {
                    externallyGated = true;
                    break;
                }
            }
        }
        if (!_error && !_fenceUses.empty() && [self acquireFenceWaits])
            externallyGated = true;
        _plainCompute.clear();
        _tentativeSplits.clear();
        _accepted = !_error && !gDirectDeviceState->lost;
        _ownExternallyGated = externallyGated;
        // A surface may be handed on, or a drawable presented, only once every job
        // writing it is submitted: the kernel holds its readers from then on.
        const bool deferScheduled = _accepted && !externallyGated && (!_writtenSurfaces.empty() || _presents.count > 0);
        const BOOL queueGated = [self.queue queueBuffer:self task:^{
            [self linkScheduleOrder];
            if (deferScheduled) {
                @synchronized(self) {
                    _kernelStartTime = native::detail::timing::mach_seconds(mach_absolute_time());
                }
            } else {
                [self markScheduled];
            }
            [self runTasksFrom:0];
        } externallyGated:externallyGated];
        if (!_error && !_fenceUses.empty())
            [self publishFenceUpdatesWithExternallyGated:queueGated];
        if (_accepted && !queueGated && !_directSignals.empty()) {
            _signalToken = traceObjectID();
            for (const auto& sig : _directSignals)
                if ([sig.event isKindOfClass:NAMDirectSharedEvent.class])
                    [(NAMDirectSharedEvent*)sig.event noteCommittedSignal:sig.value token:_signalToken];
        }
        _externallyGated = queueGated;
        if (_decodes)
            _decodes->store(_accepted ? _place.load() : 0);
        if (!_writtenSurfaces.empty() && !_submittedMarked) {   // markSubmitted takes this buffer's lock: not before here
            std::lock_guard writes(gDirectDeviceState->unsubmittedMutex);
            _unsubmittedWrites = ++gDirectDeviceState->unsubmittedSerial;
            gDirectDeviceState->unsubmittedWrites.emplace(
                _unsubmittedWrites, DirectUnsubmittedWrites{(__bridge const void*)_queue, _submitted, bool(queueGated), _writtenSurfaces});
        }
    }
    if (registerCB)
        directHeapTraceRegisterCommandBuffer(self);
    if (!traceResidencyWeak.expired())
        directHeapTraceRegisterResidencyWeak(std::move(traceResidencyWeak));
}
// Command-buffer lock held, before the commit. Hands over what the device still has to write, this buffer last: what committed
// buffers of any queue write whose jobs are not all in the ring, and what no hold covers yet. True: all of it for the display.
// `writers`: the submissions of other queues to wait for otherwise, besides this buffer's own. A buffer that waits for an event
// or a fence nobody has signalled is left out: it may wait for this very caller.
- (BOOL)handOverToDisplay:(std::vector<dispatch_group_t>&)writers
{
    std::vector<uint32_t> surfaces;
    const auto add = [&](const std::vector<uint32_t>& written) {
        for (const auto surface : written)
            if (std::ranges::find(surfaces, surface) == surfaces.end())
                surfaces.push_back(surface);
    };
    {
        std::lock_guard writes(gDirectDeviceState->unsubmittedMutex);
        for (const auto& [serial, writer] : gDirectDeviceState->unsubmittedWrites) {
            add(writer.surfaces);
            if (writer.queue != (__bridge const void*)_queue && !writer.gated)
                writers.push_back(writer.submitted);
        }
    }
    add(_writtenSurfaces);
    BOOL shown = YES;
    for (const auto surface : surfaces)
        shown = directSurfaceShown(surface) && shown;
    return shown;
}
// Command-buffer lock held.
- (void)takeDisplayHold
{
    NGPHold reply{};
    const auto takenAt = mach_absolute_time();
    const IOReturn status = gDirectDeviceState->backend->transport->request(
        directHandoffBase + NGP_METHOD_HOLD, NGPHold{}, reply);
    if (status == kIOReturnSuccess)
        _displayHold = reply.ticket;
    else if (status == kIOReturnNotPrivileged)
        gDirectHoldNotPrivileged.store(true, std::memory_order_relaxed);
    if (_displayHold) {
        _displayHoldTakenAt = takenAt;
        {
            // The hold ends behind everything this queue committed so far: the next frame need not hand it over again.
            std::lock_guard writes(gDirectDeviceState->unsubmittedMutex);
            std::erase_if(gDirectDeviceState->unsubmittedWrites, [&](const auto& writer) {
                return writer.second.queue == (__bridge const void*)_queue;
            });
        }
        directHoldStats.taken.fetch_add(1, std::memory_order_relaxed);
    } else {
        directHoldStats.refused.fetch_add(1, std::memory_order_relaxed);
    }
}
- (BOOL)commitAndWaitUntilSubmitted
{
    // NativeGopDisplay defers swaps submitted after a hold was taken until
    // markSubmitted releases it. The display can then sample a covering
    // fence while the caller starts encoding its next frame.
    // A hold keeps back swaps and nothing else. A surface that the display does not read next may be a picture for another
    // reader (a screenshot, a recording): the reader's lock waits for submitted jobs only, so the call waits for the
    // submission, also of a picture another queue draws.
    BOOL accepted = NO;
    BOOL waitForSubmission = NO;
    std::vector<dispatch_group_t> writers;
    @synchronized(self) {
        _recordSync = true;
        const bool mayHold = _status < MTLCommandBufferStatusCommitted &&
            !gDirectHoldNotPrivileged.load(std::memory_order_relaxed);
        const bool toDisplay = mayHold && [self handOverToDisplay:writers];
        [self commit];
        accepted = _accepted;
        waitForSubmission = accepted && !_externallyGated && !_submittedMarked && !directOnInternalSubmitQueue();
        if (waitForSubmission) {
            if (toDisplay)
                [self takeDisplayHold];
            else if (mayHold)
                directHoldStats.unshown.fetch_add(1, std::memory_order_relaxed);
            // Without a hold the call keeps its contract: it returns once the
            // work is in the ring. That is every client's path, and
            // WindowServer's for a picture or when the kernel has no free hold.
            waitForSubmission = _displayHold == 0;
        }
    }
    if (waitForSubmission) {
        const uint64_t waitStartNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        const auto deadline = directLongDeadline();
        bool timedOut = dispatch_group_wait(_submitted, deadline) != 0;
        for (dispatch_group_t writer : writers)
            timedOut |= dispatch_group_wait(writer, deadline) != 0;
        const uint64_t waitEndNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        gDirectSubmitWaitStats.record(waitStartNs, waitEndNs);
        if (timedOut)
            gDirectDeviceState->completed.timeout();
    }
    return accepted;
}
- (void)__waitUntilScheduledAsync:(MTLCommandBufferHandler)handler
{
    if (!handler)
        return;
    directNoteScheduleWait(_scheduleWaitAt);
    if (![self add:handler to:_scheduledCalls waiter:YES])
        handler(self);
}
- (void)__waitUntilCompletedAsync:(MTLCommandBufferHandler)handler
{
    if (handler && ![self add:handler to:_completedCalls waiter:YES])
        handler(self);
}
// QuartzCore's accelerated CG contexts commit and call waitUntilScheduled; ImageIO then locks the
// IOSurface and reads it. Apple's surface device cache makes that lock wait for completion. Our kernel
// orders locks after submitted writers, but QuartzCore does not register that device cache here either,
// so a command buffer that writes a non-drawable CPU-readable shared IOSurface and has no presentation
// finishes its writes before waitUntilScheduled returns. Drawable writers (presents and WindowServer
// flips) and non-surface work keep Metal's ordinary scheduled-at-submission contract. Adapted from
// sqlsec/Snapdragon-Hackintosh 2c65cff6 (MIT); see tooling/metal/UPSTREAM.
- (void)waitUntilScheduled
{
    if (_recording)
        directRecordBufferOp(self, "waitsched", nil, {});
    if (directTraceCompute())
        std::fprintf(stderr, "direct-sync kind=wait_scheduled\n");
    const auto begin = mach_absolute_time();
    directNoteScheduleWait(_scheduleWaitAt);
    const auto deadline = directLongDeadline();
    if (dispatch_group_wait(_scheduled, deadline)) {
        gDirectDeviceState->scheduled.timeout();
        return;
    }
    // Not in a scheduled handler of the same queue, which would wait for itself.
    if (dispatch_get_specific(&gDirectDeviceState->callbacks) != (__bridge void*)_queue)
        [self waitUntilTold:_scheduledCalls deadline:deadline];
    directScheduleStats[_scheduledCohort].hist[scheduleApiWait].record(directElapsedUs(begin, mach_absolute_time()));

    bool writesCPUReadableSurface = false, presents = false;
    dispatch_queue_t callbackQueue = nil;
    @synchronized(self) {
        writesCPUReadableSurface = _writesCPUReadableSurface;
        presents = _presents.count != 0;
        callbackQueue = _callbackQueue;
    }
    const bool onCallbackQueue =
        dispatch_get_specific(&gDirectDeviceState->cleanup) != nullptr ||
        dispatch_get_specific(&gDirectDeviceState->callbacks) != nullptr ||
        dispatch_get_specific(&gDirectDeviceState->presentation) != nullptr ||
        (callbackQueue && dispatch_get_specific(&gDirectCompletionQueueKey) == (__bridge void*)callbackQueue);
    if (!onCallbackQueue && writesCPUReadableSurface && !presents)
        [self waitUntilCompleted];
}
- (void)waitUntilCompleted
{
    if (_recording)
        directRecordBufferOp(self, "waitdone", nil, {});
    if (directTraceCompute())
        std::fprintf(stderr, "direct-sync kind=wait_completed\n");
    const auto deadline = directLongDeadline();
    if (dispatch_group_wait(_done, deadline)) {
        gDirectDeviceState->completed.timeout();
        return;
    }
    dispatch_queue_t callbackQueue = nil;
    @synchronized(self) {
        callbackQueue = _callbackQueue;
    }
    const bool onCallbackQueue =
        dispatch_get_specific(&gDirectDeviceState->cleanup) != nullptr ||
        dispatch_get_specific(&gDirectDeviceState->callbacks) != nullptr ||
        (callbackQueue && dispatch_get_specific(&gDirectCompletionQueueKey) == (__bridge void*)callbackQueue);
    if (onCallbackQueue)
        return;
    [self waitUntilTold:_scheduledCalls deadline:deadline];
    [self waitUntilTold:_completedCalls deadline:deadline];
}
- (void)addPresent:(void (^)(void))operation
{
    @synchronized(self) {
        if (_status >= MTLCommandBufferStatusCommitted) {
            [self fail:@"Direct presentation must be encoded before commit"];
            return;
        }
        if (!_presents) {
            _presents = [NSMutableArray array];
            gOptionalArrays.fetch_add(1, std::memory_order_relaxed);
        }
        [_presents addObject:[operation copy]];
    }
}
- (void)presentDrawable:(id<MTLDrawable>)drawable
{
    if (_recording)
        directRecordBufferOp(self, "present", nil, {});
    [self addPresent:^{ [drawable present]; }];
}
- (void)presentDrawable:(id<MTLDrawable>)drawable atTime:(CFTimeInterval)time
{
    if (_recording)
        directRecordBufferOp(self, "present", nil, {});
    [self addPresent:^{ [drawable presentAtTime:time]; }];
}
- (void)presentDrawable:(id<MTLDrawable>)drawable afterMinimumDuration:(CFTimeInterval)duration
{
    if (_recording)
        directRecordBufferOp(self, "present", nil, {});
    [self addPresent:^{ [drawable presentAfterMinimumDuration:duration]; }];
}
- (void)presentDrawable:(id<MTLDrawable>)drawable options:(NSDictionary*)options
{
    (void)options;
    [self presentDrawable:drawable];
}
- (id)logs { return @[]; }
- (void)setLogs:(id)logs { (void)logs; }
- (BOOL)isCommitted { @synchronized(self) { return _status >= MTLCommandBufferStatusCommitted; } }
- (BOOL)isStatEnabled { @synchronized(self) { return _statEnabled; } }
- (uint64_t)getStatLocations { @synchronized(self) { return _statLocations; } }
- (uint64_t)getStatOptions { @synchronized(self) { return _statOptions; } }
- (BOOL)isProfilingEnabled { @synchronized(self) { return _profilingEnabled; } }
- (void)setProfilingEnabled:(BOOL)enabled { @synchronized(self) { _profilingEnabled = enabled; } }
- (NSDictionary*)profilingResults { return @{}; }
- (NSMutableDictionary*)userDictionary
{
    @synchronized(self) {
        if (!_userDictionary)
            _userDictionary = [NSMutableDictionary dictionary];
        return _userDictionary;
    }
}
- (void)commitWithDeadline:(uint64_t)deadline
{
    (void)deadline;
    [self commit];
}
- (BOOL)commitAndWaitUntilSubmittedWithDeadline:(uint64_t)deadline
{
    (void)deadline;
    return [self commitAndWaitUntilSubmitted];
}
- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value timeout:(unsigned int)timeout
{
    (void)timeout;
    [self encodeWaitForEvent:event value:value];
}
- (void)useInternalResidencySet:(id<MTLResidencySet>)set API_AVAILABLE(macos(15.0), ios(18.0))
{
    [self useResidencySet:set];
}
- (void)useInternalResidencySets:(const id<MTLResidencySet> __unsafe_unretained[])sets count:(NSUInteger)count
    API_AVAILABLE(macos(15.0), ios(18.0))
{
    [self useResidencySets:sets count:count];
}
- (void)addPurgedResource:(id<MTLResource>)resource { (void)resource; }
- (void)addPurgedHeap:(id<MTLHeap>)heap { (void)heap; }
- (void)setResponsibleTaskIDs:(const uint32_t*)taskIDs count:(unsigned int)count
{
    (void)taskIDs;
    (void)count;
}
- (void)useResidencySet:(id<MTLResidencySet>)residencySet
{
    [self useResidencySets:&residencySet count:1];
}
- (void)useResidencySets:(const id<MTLResidencySet>[])residencySets count:(NSUInteger)count
{
    @synchronized(self) {
        if (_status >= MTLCommandBufferStatusCommitted)
            return;
        if (!_declaredResidencySets)
            _declaredResidencySets = [NSMutableSet set];
        for (NSUInteger i = 0; i < count; ++i)
            if (residencySets[i]) {
                [_declaredResidencySets addObject:residencySets[i]];
                for (id allocation in residencySets[i].allAllocations)
                    directRetainHeapLeases(allocation, _commandResidency->heapLeases,
                                           _commandResidency->heapLeaseKeys);
            }
    }
}
- (void)countLookups:(DirectKernelLookups&&)kernel
{
    @synchronized(self) {
        if (_status < MTLCommandBufferStatusCommitted) {
            _kernelLookups.push_back(std::move(kernel));
            return;
        }
    }
    directCountKernelLookups(kernel);   // a command of an indirect command buffer, read after the commit
}
- (DirectHeapCBMatch)directHeapInspectResource:(const void*)resourcePtr
                                         lease:(const void*)leasePtr
{
    DirectHeapCBMatch match;
    @synchronized(self) {
        // Never touch residency/held fields once finishExecutionAt: can clear them unlocked.
        if (_status >= MTLCommandBufferStatusCompleted)
            return match;
        match.residencyPtr = _commandResidency.get();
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
        const char* stateName =
            _status == MTLCommandBufferStatusScheduled ? "scheduled" :
            _status == MTLCommandBufferStatusCommitted ? "committed" :
            _status == MTLCommandBufferStatusEnqueued  ? "enqueued"  : "open";
        const bool isInflight = _status >= MTLCommandBufferStatusCommitted;
        auto addReason = [&](const char* reason) {
            if (isInflight)
                match.inflight = true;
            else
                match.uncommitted = true;
            if (!match.detail.empty())
                match.detail += '+';
            match.detail += stateName;
            match.detail += ':';
            match.detail += reason;
        };
        // The resource may be gone: its address is compared, never made an object to look up.
        const char* held = nullptr;
        for (__unsafe_unretained id obj : _heldReferences) {
            if ((__bridge const void*)obj == resourcePtr) {
                held = "held_refs";
                break;
            }
            if (matchesTarget(obj))
                held = "held_refs(view)";
        }
        if (held)
            addReason(held);
        if (_residency) {
            for (id obj in _residency) {
                if (matchesTarget(obj)) {
                    addReason("residency(res)");
                    break;
                }
            }
        }
        if (leasePtr && _commandResidency &&
            _commandResidency->heapLeaseKeys.find(leasePtr) != _commandResidency->heapLeaseKeys.end()) {
            addReason("heap_lease");
        }
        auto checkSets = [&](NSSet<id<MTLResidencySet>>* sets, const char* kind) {
            if (!sets || !resourcePtr)
                return;
            for (id<MTLResidencySet> set in sets) {
                if (![set isKindOfClass:NAMDirectResidencySet.class])
                    continue;
                if ([(NAMDirectResidencySet*)set directHeapContainsResource:resourcePtr]) {
                    addReason(kind);
                    break;
                }
            }
        };
        checkSets(_declaredResidencySets, "declared_set");
        checkSets(_queueResidencySets, "queue_set");
    }
    return match;
}
@end

static bool directEncoderWritesResources(SEL selector)
{
    // Exact draw/tile/ICB writers from the Metal encoder protocols and
    // ws-stack-selectors.txt. Unclassified selectors and cosmetic/telemetry
    // operations (mipmaps, counter sampling/resolve) fall through without
    // discarding the command buffer.
    static constexpr std::string_view writers[] = {
        "dispatchThreadsPerTile:",
        "dispatchThreadsPerTile:inRegion:",
        "dispatchThreadsPerTile:inRegion:withRenderTargetArrayIndex:",
        "dispatchThreadsPerTile:inRegion:withRenderTargetArrayIndex:withCondition:",
        "dispatchThreadsPerTile:withCondition:",
        "drawPrimitives:indirectBuffer:indirectBufferOffset:",
        "drawIndexedPrimitives:indexType:indexBuffer:indexBufferOffset:indirectBuffer:indirectBufferOffset:",
        "executeCommandsInBuffer:withRange:",
        "executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:",
    };
    const std::string_view name = sel_getName(selector);
    return std::ranges::find(writers, name) != std::end(writers);
}

// Subresources of a coded texture an encoder uses through the companion image (DirectCompanion.inc).
struct DirectConversion {
    NAMDirectTexture* texture;
    NSUInteger level, levels, slice, slices;
    bool write;
    // Depth drawn into this one (directDepthCopy): reduced to one sample by `filter`, or sample by sample into a
    // texture that has as many. After the encoder, if its store action has the bit `action`.
    NAMDirectTexture* resolve = nil;
    NSUInteger resolveLevel = 0, resolveSlice = 0, width = 0, height = 0;
    MTLMultisampleDepthResolveFilter filter = MTLMultisampleDepthResolveFilterSample0;
    MTLStoreAction action = MTLStoreActionMultisampleResolve;
    int8_t color = -1; // Colour attachment index for stores and resolves, -1 for other conversions.
    bool loaded = false;
};
@interface NAMDirectEncoder : NAMDirectObject {
@public
    std::vector<DirectConversion> _conversions;
    // The recorder's encoder id (0: not recorded) and a mute for calls an encoder already recorded itself.
    uint32_t _recordId;
    bool _recordMute;
    NAMDirectCommandBuffer* _commandBuffer;
    BOOL _ended;
    NSUInteger _ordinal;   // its number in the command buffer, from 1
}
@property(nonatomic,strong) NAMDirectCommandBuffer* commandBuffer;
@property(nonatomic,readonly) BOOL ended;
- (BOOL)finish;
- (void)fail:(NSString*)reason;
- (void)recordUpdateFence:(id<MTLFence>)fence;
- (void)recordWaitForFence:(id<MTLFence>)fence;
- (void)fail:(NSString*)reason accounting:(piano::direct::FailureReason)kind detail:(const char*)detail;
@end
@implementation NAMDirectEncoder
- (BOOL)ended { return _ended; }
- (void)setCommandBuffer:(NAMDirectCommandBuffer*)commandBuffer
{
    _commandBuffer = commandBuffer;
    _ordinal = commandBuffer ? [commandBuffer noteEncoderStarted] : 0;
}
- (void)setLabel:(NSString*)label
{
    [super setLabel:label];
    if (_ordinal)
        [_commandBuffer noteEncoderLabel:label ordinal:_ordinal];
}
- (BOOL)finish
{
    if (_ended) {
        [self fail:@"Direct encoder already ended"];
        return NO;
    }
    [_commandBuffer synchronizes:{DirectSynchronization::EncoderEnd}];
    _ended = YES;
    if (_recordId)
        directRecordOp(_recordId, "end", {});
    if (_ordinal)
        [_commandBuffer noteEncoderEnded:_ordinal];
    if (render::RuntimeTrace::any_heap_capturing())
        directHeapTraceRegisterEndedEncoder(self);
    return YES;
}
- (void)fail:(NSString*)reason
{
    [self.commandBuffer noteEncoderFault:_ordinal];
    [self.commandBuffer fail:reason];
}
- (void)recordUpdateFence:(id<MTLFence>)fence
{
    if (_recordId && !_recordMute)
        directRecordOp(_recordId, "ufence", {directRecObject(fence), directRecValue(0)});
    if (_ended) {
        [self fail:@"Direct encoder already ended"];
        return;
    }
    [self.commandBuffer updateFence:fence];
}
- (void)recordWaitForFence:(id<MTLFence>)fence
{
    if (_recordId && !_recordMute)
        directRecordOp(_recordId, "wfence", {directRecObject(fence), directRecValue(0)});
    if (_ended) {
        [self fail:@"Direct encoder already ended"];
        return;
    }
    [self.commandBuffer waitForFence:fence];
}
- (void)fail:(NSString*)reason accounting:(piano::direct::FailureReason)kind detail:(const char*)detail
{
    [self.commandBuffer noteEncoderFault:_ordinal];
    [self.commandBuffer fail:reason accounting:kind detail:detail];
}
- (void)unsupported:(SEL)selector
{
    if (!self.commandBuffer || !directEncoderWritesResources(selector)) {
        [super unsupported:selector];
        return;
    }
    logMissingDirectSelector(self, selector);
    const char* name = sel_getName(selector);
    char detail[256];
    std::snprintf(detail, sizeof(detail), "class=%.96s selector=%.110s source=direct_encoder",
                  object_getClassName(self), name ?: "?");
    NSString* reason = [NSString stringWithFormat:@"Unsupported Direct encoder operation %s (label: %@)",
        name, self.label ?: @"<unlabeled>"];
    [self fail:reason accounting:piano::direct::FailureReason::selector_fallthrough detail:detail];
}
- (void)sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)samples atSampleIndex:(NSUInteger)index
                   withBarrier:(BOOL)barrier
{
    if ([(id)samples isKindOfClass:NAMDirectSamples.class] &&
        !directCounterWriteIndexValid(index, samples.sampleCount))
        return;
    // Only stage boundaries (pass descriptor attachments) are sampled; supportsCounterSampling:
    // answers NO for draw, dispatch and blit boundaries, so this call is logged and skipped.
    [self unsupported:_cmd];
}
// Diagnostic annotations on the encoder: ordered information in the command log, never a
// charge, never GPU work, never a failure of the recording.
- (void)insertDebugSignpost:(NSString*)label
{
    if (label)
        [self.commandBuffer noteEncoderSignpost:label ordinal:_ordinal];
}
- (void)pushDebugGroup:(NSString*)label
{
    if (label)
        [self.commandBuffer noteEncoderGroupPush:label ordinal:_ordinal];
}
- (void)popDebugGroup
{
    [self.commandBuffer noteEncoderGroupPop:_ordinal];
}
@end

static void verifyObject(__unsafe_unretained NAMDirectObject* object, __unsafe_unretained Class type,
                         __unsafe_unretained id<MTLDevice> device)
{
    if (!object || ([object isKindOfClass:type] && object->_device == device))
        return;
    // Name what arrived. GL on Metal (label com.apple.metal.gl) builds its shaders with
    // the device SPI newFunctionWithGLCoreIR:inputsDescription:functionType:, which the
    // base _MTLDevice answers with an Apple function object, not a Direct one.
    id foreign = (id)object;
    const bool sameDevice = [foreign respondsToSelector:@selector(device)] && [foreign device] == device;
    char message[200];
    std::snprintf(message, sizeof(message), "foreign Direct Metal object class=%.72s expected=%.40s same_device=%d",
                  object_getClassName(foreign), class_getName(type), sameDevice ? 1 : 0);
    throw std::invalid_argument(message);
}

static native::Size nativeSize(MTLSize value) { return {u32(value.width), u32(value.height), u32(value.depth)}; }

extern "C" const unsigned char* piano_nam_air_library_key_seed(const PianoNamAirLibrary*,
                                                               bool (*)(void*, unsigned char*, size_t, size_t*),
                                                               void*);

// BEGIN direct shader key seed slot
namespace {

// What the AIR-bytes owner needs to fill this site's seed: the key identity
// and the library bytes it describes.
struct DirectKeySeedContext {
    std::span<const std::byte> source;
    std::string_view build_tag;
    uint32_t chip_id;
    uint64_t uche_trap;
};

bool directFillKeySeed(void* context, unsigned char* out, size_t capacity, size_t* written)
{
    const auto& ctx = *static_cast<const DirectKeySeedContext*>(context);
    return native::compute_direct_shader_key_seed(ctx.build_tag, native::DirectSourceKind::physical_air,
                                                  ctx.chip_id, ctx.uche_trap, ctx.source, out, capacity, written);
}

const unsigned char* directFetchKeySeed(const void* owner, std::span<const std::byte> source,
                                        std::string_view build_tag, uint32_t chip_id, uint64_t uche_trap,
                                        size_t* length)
{
    DirectKeySeedContext ctx{source, build_tag, chip_id, uche_trap};
    const unsigned char* seed = piano_nam_air_library_key_seed(
        static_cast<const PianoNamAirLibrary*>(owner), directFillKeySeed, &ctx);
    // The owner stores exactly what compute wrote for this tag; a mismatched
    // blob fails the identity check or the strict parse and falls back.
    *length = seed ? native::direct_shader_key_seed_size(build_tag.length()) : 0;
    return seed;
}

} // namespace
// END direct shader key seed slot

@interface NAMDirectComputePipeline : NAMDirectObject <MTLComputePipelineState> {
@public
    std::mutex mutex;
    std::map<std::pair<native::Size, bool>, native::Pipeline> variants;
@public
    std::array<bool, native::buffer_slots> readOnlyBuffers;
    std::array<bool, native::texture_slots> readOnlyTextures;
}
@property(nonatomic,strong) NAMDirectFunction* function;
// The descriptor's request, as Metal reports it. Apps choose between ICB and direct encoding on
// this answer: GB7.1 Path Tracer keeps its textured `miss` kernel out of ICBs only when it reads NO.
@property(nonatomic) BOOL supportIndirectCommandBuffers;
@property(nonatomic,copy) NSArray<NAMDirectFunction*>* linkedFunctions;
@property(nonatomic,copy) NSArray<NAMDirectFunction*>* privateFunctions;
@property(nonatomic,copy) NSArray<NAMDirectFunction*>* binaryFunctions;
@property(nonatomic,copy) NSArray<NAMDirectDynamicLibrary*>* preloadedLibraries;
@property(nonatomic,copy) NSData* tileInputs;   // LinkedAirVisibility::tile_inputs, for a tile function
@property(nonatomic,copy) NSData* meshInputs;   // LinkedAirVisibility::mesh_inputs, for a mesh function behind an object function
@property(nonatomic) native::ComputePipelineInfo computeInfo;
- (void)queryInfoWithMaxThreads:(uint32_t)maxThreads archive:(const native::DirectShaderArchiveAccess&)archive;
- (native::Pipeline)variant:(native::Size)local fullThreadgroups:(bool)fullThreadgroups;
// Where the kernel finds textures in its argument buffers. Set once, before the pipeline is returned.
@property(nonatomic) std::shared_ptr<const DirectArgumentHandles> argumentHandles;
@end
static native::LinkedAirFunction directAirFunction(NAMDirectFunction* function,
    std::span<const native::FunctionConstant> values, native::LinkedAirVisibility visibility)
{
    NSData* library = function.libraryBytes;
    return {{static_cast<const std::byte*>(library.bytes), library.length},
            (function.entryName ?: function.name).UTF8String,
            function.entryName ? function.name.UTF8String : "", values, visibility,
            directContentHash(function.parsedAIR)};
}

static auto withDirectLinks(NSArray* functions, NSArray* privateFunctions, NSArray* binaryFunctions, auto consume)
{
    std::vector<std::vector<native::FunctionConstant>> linkConstants;
    std::vector<native::LinkedAirFunction> links;
    auto append = [&](NSArray* list, native::LinkedAirVisibility visibility) {
        for (NAMDirectFunction* function in list) {
            const auto& values = linkConstants.emplace_back(computeConstants(function));
            links.push_back(directAirFunction(function, values, visibility));
        }
    };
    append(functions, native::LinkedAirVisibility::public_function);
    append(privateFunctions, native::LinkedAirVisibility::private_function);
    append(binaryFunctions, native::LinkedAirVisibility::binary_function);
    return consume(links);
}

static auto withComputeAir(NAMDirectComputePipeline* pipeline, auto consume)
{
    NSData* data = pipeline.function.libraryBytes;
    const auto bytes = std::span(static_cast<const std::byte*>(data.bytes), size_t(data.length));
    const auto constants = computeConstants(pipeline.function);
    const char* entry = (pipeline.function.entryName ?: pipeline.function.name).UTF8String;
    return withDirectLinks(pipeline.linkedFunctions, pipeline.privateFunctions, pipeline.binaryFunctions,
        [&](auto& links) {
            directAppendLibraries(links, pipeline.preloadedLibraries);
            directAppendLibraries(links, pipeline.function.dependencies);
            if (NSData* tile = pipeline.tileInputs)
                links.push_back({{static_cast<const std::byte*>(tile.bytes), tile.length}, "tile", "", {},
                                 native::LinkedAirVisibility::tile_inputs});
            if (NSData* mesh = pipeline.meshInputs)
                links.push_back({{static_cast<const std::byte*>(mesh.bytes), mesh.length}, "mesh", "", {},
                                 native::LinkedAirVisibility::mesh_inputs});
            return consume(bytes, entry, constants, links);
        });
}

static bool directIsolatedKernel(NAMDirectComputePipeline* pipeline)
{
    auto entries = directIsolationList();
    if (entries.empty())
        return false;
    const char* name = (pipeline.function.entryName ?: pipeline.function.name).UTF8String;
    if (!name || !*name)
        return false;
    for (;;) {
        const auto end = entries.find(',');
        if (entries.substr(0, end) == name)
            return true;
        if (end == std::string_view::npos)
            return false;
        entries.remove_prefix(end + 1);
    }
}

@implementation NAMDirectComputePipeline
- (NSUInteger)threadExecutionWidth { return _computeInfo.thread_execution_width; }
- (NSUInteger)staticThreadgroupMemoryLength { return _computeInfo.static_threadgroup_bytes; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return _computeInfo.max_total_threads; }
- (void)queryInfoWithMaxThreads:(uint32_t)maxThreads archive:(const native::DirectShaderArchiveAccess&)archive
{
    auto& engine = *gDirectDeviceState->backend->compute;
    // The parsed library owns the AIR bytes and stores this site's key seed
    // once; the key path reuses it instead of re-hashing the whole library.
    auto* owner = self.function.parsedAIR.get();
    const native::DirectShaderKeySeedSlot seed_slot =
        owner ? native::DirectShaderKeySeedSlot{owner, directFetchKeySeed} : native::DirectShaderKeySeedSlot{};
    _computeInfo = withComputeAir(self, [&](auto bytes, auto entry, const auto& constants, const auto& links) {
        return engine.linked_air_info(bytes, entry, constants, links, maxThreads, archive, &seed_slot);
    });
}
- (native::Pipeline)variant:(native::Size)local fullThreadgroups:(bool)fullThreadgroups
{
    uint64_t count = 1;
    for (auto axis : local) {
        if (!axis || axis > self.maxTotalThreadsPerThreadgroup / count)
            throw std::invalid_argument("Direct threadgroup exceeds the pipeline limit");
        count *= axis;
    }
    std::lock_guard lock(mutex);
    const auto key = std::pair(local, fullThreadgroups);
    auto it = variants.find(key);
    if (it != variants.end())
        return it->second;
    auto& engine = *gDirectDeviceState->backend->compute;
    auto pipeline = withComputeAir(self, [&](auto bytes, auto entry, const auto& constants, const auto& links) {
        return engine.compile_linked_air(bytes, entry, local, constants, links, nullptr, fullThreadgroups);
    });
    ++gDirectDeviceState->compiledPipelines;
    return variants.emplace(key, std::move(pipeline)).first->second;
}
- (NSUInteger)allocatedSize { return 0; }
- (NSUInteger)imageblockMemoryLengthForDimensions:(MTLSize)imageblockDimensions
{
    (void)imageblockDimensions;
    return 0;
}
- (MTLShaderValidation)shaderValidation API_AVAILABLE(macos(15.0), ios(18.0)) { return MTLShaderValidationDisabled; }
- (MTLSize)requiredThreadsPerThreadgroup { return MTLSizeMake(0, 0, 0); }
#ifdef __MAC_27_0
- (MTLForwardProgressUsage)forwardProgressUsage API_AVAILABLE(macos(27.0), ios(27.0)) { return MTLForwardProgressUsageAutomatic; }
#else
- (NSInteger)forwardProgressUsage { return 0; }
#endif
- (id)reflection { return nil; }
- (uint64_t)uniqueIdentifier { return [self globalTraceObjectID]; }
- (uint64_t)gpuAddress { return 0; }
@end

@interface NAMDirectSampler : NAMDirectObject <MTLSamplerState> {
@package
    MTLSamplerDescriptor* _descriptor;
}
@property(nonatomic,strong) MTLSamplerDescriptor* descriptor;
@end
@implementation NAMDirectSampler {
    uint64_t _uniqueIdentifier;
}
- (instancetype)init
{
    if ((self = [super init]))
        _uniqueIdentifier = nextDirectResourceID();
    return self;
}
- (NSUInteger)pixelFormat { return 0; }
- (uint64_t)uniqueIdentifier { return _uniqueIdentifier; }
- (uint64_t)gpuAddress { return 0; }
- (piano::a830::HandleKind)argumentKind { return piano::a830::HandleKind::sampler; }
@end

static constexpr float kDirectMaxSamplerLod = 4095.0f / 256.0f;

static float directClampSamplerLod(float lod, float fallback) noexcept
{
    if (std::isnan(lod))
        return fallback;
    if (lod < 0.0f)
        return 0.0f;
    if (lod > kDirectMaxSamplerLod)
        return kDirectMaxSamplerLod;
    return lod;
}

static void logDirectSamplerFallbackOnce(const char* detail, uint64_t value) noexcept
{
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        [[clang::no_destroy]] static os_log_t const log = os_log_create("com.unixnu.piano.direct", "sampler");
        os_log_error(log, "sampler state clamped/fallback detail=%{public}s value=%{public}llu",
                     detail, (unsigned long long)value);
    }
}

static uint32_t samplerAddress(MTLSamplerAddressMode mode) noexcept
{
    switch (mode) {
    case MTLSamplerAddressModeRepeat: return 0;
    case MTLSamplerAddressModeClampToEdge: return 1;
    case MTLSamplerAddressModeMirrorRepeat: return 2;
    case MTLSamplerAddressModeClampToZero:
    case MTLSamplerAddressModeClampToBorderColor: return 3;
    case MTLSamplerAddressModeMirrorClampToEdge: return 4;
    default:
        logDirectSamplerFallbackOnce("address_mode", uint64_t(mode));
        return 1;
    }
}

// MTLSamplerMinMagFilter raw value 2 is the cubic filter (Core Animation's get_sampler sets it):
// it reaches the engine as the hardware cubic filter. Another non-zero value reads as linear.
static uint32_t samplerFilter(MTLSamplerMinMagFilter filter) noexcept
{
    return filter == MTLSamplerMinMagFilter(2) ? 2u : filter ? 1u : 0u;
}

static piano_render_sampler_desc samplerState(MTLSamplerDescriptor* desc, float min, float max) noexcept
{
    const float minLod = directClampSamplerLod(min, 0.0f);
    const float maxLod = std::max(minLod, directClampSamplerLod(max, kDirectMaxSamplerLod));
    const uint32_t minFilter = samplerFilter(desc.minFilter);
    const uint32_t magFilter = samplerFilter(desc.magFilter);
    const uint32_t mipFilter = desc.mipFilter <= 2 ? u32(desc.mipFilter) : 2u;
    const uint32_t aniso = std::clamp<uint32_t>(u32(desc.maxAnisotropy), 1u, 16u);
    const uint32_t compare = desc.compareFunction <= MTLCompareFunctionAlways
                                 ? u32(desc.compareFunction)
                                 : u32(MTLCompareFunctionNever);
    // The border colour belongs to MTLSamplerAddressModeClampToBorderColor; ClampToZero reads transparent black.
    const bool border = desc.sAddressMode == MTLSamplerAddressModeClampToBorderColor ||
                        desc.tAddressMode == MTLSamplerAddressModeClampToBorderColor ||
                        desc.rAddressMode == MTLSamplerAddressModeClampToBorderColor;
    uint8_t borderColor = 0;
    if (border && desc.borderColor == MTLSamplerBorderColorOpaqueBlack)
        borderColor = 1;
    else if (border && desc.borderColor == MTLSamplerBorderColorOpaqueWhite)
        borderColor = 3;
    uint8_t reduction = 0;
    if (@available(macOS 26.0, iOS 26.0, *))
        reduction = desc.reductionMode <= MTLSamplerReductionModeMaximum ? uint8_t(desc.reductionMode) : 0;
    return {minFilter, magFilter, mipFilter,
        samplerAddress(desc.sAddressMode), samplerAddress(desc.tAddressMode), samplerAddress(desc.rAddressMode),
        aniso, compare, minLod, maxLod, 0, 0, uint8_t(desc.normalizedCoordinates), borderColor, reduction};
}

static native::SamplerAddress directComputeSamplerAddress(MTLSamplerAddressMode mode) noexcept
{
    switch (mode) {
    case MTLSamplerAddressModeClampToEdge: return native::SamplerAddress::clamp_to_edge;
    case MTLSamplerAddressModeMirrorClampToEdge: return native::SamplerAddress::mirror_clamp_to_edge;
    case MTLSamplerAddressModeRepeat: return native::SamplerAddress::repeat;
    case MTLSamplerAddressModeMirrorRepeat: return native::SamplerAddress::mirror_repeat;
    case MTLSamplerAddressModeClampToZero: return native::SamplerAddress::clamp_to_zero;
    case MTLSamplerAddressModeClampToBorderColor: return native::SamplerAddress::clamp_to_border;
    default:
        logDirectSamplerFallbackOnce("compute_address_mode", uint64_t(mode));
        return native::SamplerAddress::clamp_to_edge;
    }
}

static native::SamplerBorderColor directComputeBorderColor(MTLSamplerBorderColor color) noexcept
{
    switch (color) {
    case MTLSamplerBorderColorOpaqueBlack: return native::SamplerBorderColor::opaque_black;
    case MTLSamplerBorderColorOpaqueWhite: return native::SamplerBorderColor::opaque_white;
    case MTLSamplerBorderColorTransparentBlack:
    default: return native::SamplerBorderColor::transparent_black;
    }
}

static native::Sampler computeSampler(MTLSamplerDescriptor* desc, float min, float max) noexcept
{
    const float minLod = directClampSamplerLod(min, 0.0f);
    const float maxLod = std::max(minLod, directClampSamplerLod(max, kDirectMaxSamplerLod));
    const uint32_t mipFilter = desc.mipFilter <= 2 ? u32(desc.mipFilter) : 2u;
    const uint32_t aniso = std::clamp<uint32_t>(u32(desc.maxAnisotropy), 1u, 16u);
    const uint32_t compare = desc.compareFunction <= MTLCompareFunctionAlways
                                 ? u32(desc.compareFunction)
                                 : u32(MTLCompareFunctionNever);
    native::Sampler sampler;
    sampler.min_filter = native::SamplerFilter(samplerFilter(desc.minFilter));
    sampler.mag_filter = native::SamplerFilter(samplerFilter(desc.magFilter));
    sampler.address_s = directComputeSamplerAddress(desc.sAddressMode);
    sampler.address_t = directComputeSamplerAddress(desc.tAddressMode);
    sampler.address_r = directComputeSamplerAddress(desc.rAddressMode);
    sampler.border_color = directComputeBorderColor(desc.borderColor);
    // MTLSamplerReductionMode (macOS 26): TEX_SAMP_1 REDUCTION_MODE through the sampler word (W-136 S14).
    if (@available(macOS 26.0, iOS 26.0, *))
        if (desc.reductionMode <= MTLSamplerReductionModeMaximum)
            sampler.reduction = native::SamplerReduction(desc.reductionMode);
    sampler.compare = native::SamplerCompare(compare);
    sampler.mip_filter = native::SamplerMipFilter(mipFilter);
    sampler.max_anisotropy = aniso;
    sampler.min_lod = mipFilter ? minLod : 0.0f;
    sampler.max_lod = maxLod;
    sampler.normalized_coordinates = bool(desc.normalizedCoordinates);
    return sampler;
}

static NAMDirectTexture* directKernelTexture(NAMDirectEncoder*, NAMDirectTexture*, bool writes);
static void directFinishConversions(NAMDirectEncoder*);
static std::shared_ptr<native::ArgumentResources> directArgumentResources(NAMDirectEncoder*,
    const native::Pipeline&, NSSet*, const std::vector<NAMDirectTexture*>&, native::Engine&,
    std::vector<DirectTextureUpload>&, size_t dispatchIndex);

// Declared-use snapshot for the compute descriptor sink. Included before the
// compute encoder so the encoder can conform and the record path can capture.
#include "DirectDeclaredUses.inc"

@interface NAMDirectComputeEncoder : NAMDirectEncoder <MTLComputeCommandEncoder, NAMDirectDeclaredUses>
@property(nonatomic) MTLDispatchType dispatchType;
// The textures the replay of an indirect command buffer reaches through memory, and the companions of the coded ones.
- (void)reach:(const std::vector<NAMDirectTexture*>&)textures conversions:(const std::vector<DirectConversion>&)conversions;
- (void)setRenderArea:(std::array<NSUInteger, 2>)area;   // of a tile function's pass
- (void)directHeapInspectResource:(const void*)resourcePtr result:(std::string&)out;
@end

@implementation NAMDirectComputeEncoder {
    NAMDirectComputePipeline* _pipeline;
    struct BufferSlot {
        NAMDirectBuffer* buffer;
        NSData* bytes;
        NSUInteger offset = 0;
        native::InlineBytes inlineBuffer;
        DirectSceneRef scene;
    };
    std::array<BufferSlot, native::buffer_slots> _buffers;
    std::array<NAMDirectTexture*, native::texture_slots> _textures;
    std::array<std::optional<native::Sampler>, native::sampler_slots> _samplers;
    std::array<size_t, native::buffer_slots> _threadgroup;
    std::array<size_t, 2> _imageblock, _renderArea;
    native::Engine::Batch _batch;
    std::vector<DirectTextureUpload> _textureUploads;
    std::vector<render::Blit> _textureWritebacks;
    DirectLinearShadowCache _linearShadows;
    bool _barrier;
    NSMutableSet* _indirectResources;
    NSSet* _declared;   // a copy of it for the lookups of the dispatches, made again when it grows
    std::shared_ptr<DirectEncoderLookups> _lookups;   // nil while no kernel takes textures from argument buffers
    std::vector<NAMDirectTexture*> _reached;   // of a replay
    // Which slots are bound, and the last pipeline variant a dispatch took: a repeated dispatch on the same
    // pipeline and local size skips the slot scan and the variant lock. All zeroed at alloc.
    uint32_t _boundBuffers, _threadgroups, _boundSamplers;
    uint64_t _boundTextures[2];
    NAMDirectComputePipeline* _variantPipeline;
    native::Size _variantLocal;
    native::Pipeline _variant;
    bool _variantFull;
    // Stats flag: set while the ICB replay pass records its dispatches. Zeroed at alloc.
    bool _inReplay;
}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)pipeline
{
    if (_recordId && pipeline)
        directRecordOp(_recordId, "cpso", {directRecObject(pipeline)});
    if (![pipeline isKindOfClass:[NAMDirectComputePipeline class]] || pipeline.device != self.device) {
        [self fail:@"foreign Direct compute pipeline"];
    } else {
        _pipeline = (NAMDirectComputePipeline*)pipeline;
        _variantPipeline = nil;
        _variant = {};
    }
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
    if (_recordId && buffer)
        directRecordOp(_recordId, "cbuf", {directRecValue(index), directRecObject(buffer), directRecValue(offset)});
    if (index >= _buffers.size() || (buffer && (![buffer isKindOfClass:[NAMDirectBuffer class]] || buffer.device != self.device)))
        [self fail:@"invalid Direct compute buffer binding"];
    else {
        _buffers[index] = {(NAMDirectBuffer*)buffer, nil, offset};
        _boundBuffers = buffer ? _boundBuffers | (1u << index) : _boundBuffers & ~(1u << index);
        [self.commandBuffer holdReference:buffer];
    }
}
- (void)setAccelerationStructure:(id<MTLAccelerationStructure>)structure atBufferIndex:(NSUInteger)index
{
    try {
        if (index >= _buffers.size() || !directRayTracing())
            throw std::invalid_argument("invalid Direct acceleration structure binding");
        auto scene = structure ? directStructure(structure).scene : DirectSceneRef{};
        if (structure && !scene)
            throw std::invalid_argument("Direct acceleration structure has no build");
        _buffers[index] = {.scene = std::move(scene)};
        _boundBuffers = structure ? _boundBuffers | (1u << index) : _boundBuffers & ~(1u << index);
        [self.commandBuffer holdReference:structure];
    } catch (const std::exception& error) {
        [self fail:@(error.what())];
    }
}
- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index
{
    if (index >= _buffers.size())
        [self fail:@"invalid Direct compute buffer slot"];
    else
        _buffers[index].offset = offset;
}
- (void)setBytes:(const void*)bytes length:(NSUInteger)length atIndex:(NSUInteger)index
{
    if (_recordId)
        directRecordOp(_recordId, "cbytes", {directRecValue(index), directRecValue(length)});
    if (index >= _buffers.size() || (!bytes && length))
        [self fail:@"invalid Direct compute inline bytes"];
    else {
        _buffers[index] = {nil, length ? piano::a830::copy_mapped_data(bytes, length) : nil, 0};
        _boundBuffers = length ? _boundBuffers | (1u << index) : _boundBuffers & ~(1u << index);
    }
}
- (void)setBuffers:(const id<MTLBuffer> __unsafe_unretained[])buffers offsets:(const NSUInteger[])offsets withRange:(NSRange)range
{
    if (range.location > _buffers.size() || range.length > _buffers.size() - range.location) {
        [self fail:@"invalid Direct compute buffer range"];
        return;
    }
    for (NSUInteger i = 0; i < range.length; ++i)
        [self setBuffer:buffers[i] offset:offsets[i] atIndex:range.location + i];
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index
{
    if (stride == MTLAttributeStrideStatic)
        [self setBuffer:buffer offset:offset atIndex:index];
    else
        [self unsupported:_cmd];
}
- (void)setBufferOffset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index
{
    if (stride == MTLAttributeStrideStatic)
        [self setBufferOffset:offset atIndex:index];
    else
        [self unsupported:_cmd];
}
- (void)setBuffers:(const id<MTLBuffer> __unsafe_unretained[])buffers offsets:(const NSUInteger[])offsets
  attributeStrides:(const NSUInteger[])strides withRange:(NSRange)range
{
    if (range.location > _buffers.size() || range.length > _buffers.size() - range.location) {
        [self fail:@"invalid Direct compute buffer range"];
        return;
    }
    for (NSUInteger i = 0; i < range.length; ++i)
        [self setBuffer:buffers[i] offset:offsets[i] attributeStride:strides[i] atIndex:range.location + i];
}
- (void)setBytes:(const void*)bytes length:(NSUInteger)length attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index
{
    if (stride == MTLAttributeStrideStatic)
        [self setBytes:bytes length:length atIndex:index];
    else
        [self unsupported:_cmd];
}
- (void)useResidencySet:(id<MTLResidencySet>)residencySet API_AVAILABLE(macos(15.0), ios(18.0))
{
    [self.commandBuffer useResidencySet:residencySet];
}
- (void)useResidencySets:(const id<MTLResidencySet> __unsafe_unretained[])residencySets count:(NSUInteger)count
    API_AVAILABLE(macos(15.0), ios(18.0))
{
    [self.commandBuffer useResidencySets:residencySets count:count];
}
- (void)barrierAfterQueueStages:(MTLStages)afterStages beforeStages:(MTLStages)beforeStages
{
    (void)afterStages;
    (void)beforeStages;
    _barrier = true;
}
- (void)setTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index
{
    if (_recordId && texture)
        directRecordOp(_recordId, "ctex", {directRecValue(index), directRecObject(texture)});
    if (index >= _textures.size() || (texture && (![texture isKindOfClass:[NAMDirectTexture class]] || texture.device != self.device)))
        [self fail:@"invalid Direct compute texture binding"];
    else {
        _textures[index] = (NAMDirectTexture*)texture;
        const uint64_t bit = UINT64_C(1) << (index & 63);
        if (texture)
            _boundTextures[index >> 6] |= bit;
        else
            _boundTextures[index >> 6] &= ~bit;
        [self.commandBuffer holdReference:texture];
    }
}
- (void)setTextures:(const id<MTLTexture> __unsafe_unretained[])textures withRange:(NSRange)range
{
    if (range.location > _textures.size() || range.length > _textures.size() - range.location) {
        [self fail:@"invalid Direct compute texture range"];
        return;
    }
    for (NSUInteger i = 0; i < range.length; ++i)
        [self setTexture:textures[i] atIndex:range.location + i];
}
- (void)setSamplerState:(id<MTLSamplerState>)sampler lodMinClamp:(float)min lodMaxClamp:(float)max atIndex:(NSUInteger)index
{
    try {
        verifyObject((NAMDirectObject*)sampler, [NAMDirectSampler class], self.device);
        [self.commandBuffer holdReference:sampler];
        auto& slot = _samplers.at(index);
        if (sampler) {
            slot = computeSampler(((NAMDirectSampler*)sampler).descriptor, min, max);
            _boundSamplers |= 1u << index;
        } else {
            slot.reset();
            _boundSamplers &= ~(1u << index);
        }
    } catch (const std::exception& error) {
        [self fail:@(error.what())];
    }
}
- (void)setSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index
{
    auto* descriptor = [sampler isKindOfClass:[NAMDirectSampler class]] ? ((NAMDirectSampler*)sampler).descriptor : nil;
    [self setSamplerState:sampler lodMinClamp:descriptor.lodMinClamp lodMaxClamp:descriptor.lodMaxClamp atIndex:index];
}
- (void)setSamplerStates:(const id<MTLSamplerState> __unsafe_unretained[])samplers withRange:(NSRange)range
{
    if (range.location > _samplers.size() || range.length > _samplers.size() - range.location) {
        [self fail:@"invalid Direct compute sampler range"];
        return;
    }
    for (NSUInteger i = 0; i < range.length; ++i)
        [self setSamplerState:samplers[i] atIndex:range.location + i];
}
- (void)setSamplerStates:(const id<MTLSamplerState> __unsafe_unretained[])samplers
             lodMinClamps:(const float[])mins lodMaxClamps:(const float[])maxs withRange:(NSRange)range
{
    if (range.location > _samplers.size() || range.length > _samplers.size() - range.location) {
        [self fail:@"invalid Direct compute sampler range"];
        return;
    }
    for (NSUInteger i = 0; i < range.length; ++i)
        [self setSamplerState:samplers[i] lodMinClamp:mins[i] lodMaxClamp:maxs[i] atIndex:range.location + i];
}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage
{
    if (_recordId && resource)
        directRecordOp(_recordId, "use", {directRecObject(resource), directRecValue(usage)});
    if (resource.device != self.device)
        [self fail:@"foreign Direct compute resource"];
    else {
        // Allocation/import already pinned the pages. Keep the declared
        // resource alive and include it in the shader's indirect lookup.
        if (!_indirectResources)
            _indirectResources = [NSMutableSet set];
        [_indirectResources addObject:resource];
        [self.commandBuffer retainResource:resource usage:usage];
    }
}
- (void)useResources:(const id<MTLResource> __unsafe_unretained[])resources count:(NSUInteger)count usage:(MTLResourceUsage)usage
{
    for (NSUInteger i = 0; i < count; ++i)
        [self useResource:resources[i] usage:usage];
}
- (void)useHeap:(id<MTLHeap>)heap
{
    if (heap.device != self.device)
        [self fail:@"foreign Direct compute heap"];
    else {
        // Allocation/import already pinned the pages. Keep the declared
        // resource alive and include it in the shader's indirect lookup.
        if (!_indirectResources)
            _indirectResources = [NSMutableSet set];
        [_indirectResources addObject:heap];
        [self.commandBuffer retainResource:heap usage:MTLResourceUsageWrite];
    }
}
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained[])heaps count:(NSUInteger)count
{
    for (NSUInteger i = 0; i < count; ++i)
        [self useHeap:heaps[i]];
}
// The CX1 reachable roots declared for this command. The snapshot retains them;
// an empty declaration yields an empty array, never a nil dereference.
- (NSArray<id>*)directDeclaredResources
{
    return _indirectResources.allObjects ?: @[];
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index
{
    if (index >= _threadgroup.size()) {
        [self fail:@"invalid Direct threadgroup-memory slot"];
    } else {
        _threadgroup[index] = length;
        _threadgroups = length ? _threadgroups | (1u << index) : _threadgroups & ~(1u << index);
    }
}
- (void)setImageblockWidth:(NSUInteger)width height:(NSUInteger)height
{
    _imageblock = {width, height};
}
- (void)setRenderArea:(std::array<NSUInteger, 2>)area
{
    _renderArea = {area[0], area[1]};
}
- (DirectEncoderLookups&)lookups
{
    if (!_lookups)
        _lookups = std::make_shared<DirectEncoderLookups>();
    return *_lookups;
}
- (NSSet*)declared
{
    if (_declared.count != _indirectResources.count)
        _declared = [_indirectResources copy];
    return _declared;
}
- (void)reach:(const std::vector<NAMDirectTexture*>&)textures conversions:(const std::vector<DirectConversion>&)conversions
{
    _reached = textures;
    _conversions.insert(_conversions.end(), conversions.begin(), conversions.end());
}
- (void)record:(MTLSize)size local:(MTLSize)local threads:(BOOL)threads indirect:(id<MTLBuffer>)indirect offset:(NSUInteger)offset
{
    // An exception in an earlier record must not leak a pending shadow into
    // this dispatch. Ordinary computeTexture calls drain this vector below.
    directPendingLinearWritebacksList().clear();
    if (self.ended || self.commandBuffer.error)
        return;
    DirectLinearShadowScope linearShadowScope(_linearShadows);
    bool inVariant = false;
    try {
        if (!_pipeline)
            throw std::invalid_argument("Direct dispatch has no pipeline");
        if (!indirect && (!size.width || !size.height || !size.depth))
            return;
        auto& engine = *gDirectDeviceState->backend->compute;
        native::Engine::Batch::Dispatch dispatch;
        const auto group = nativeSize(local);
        const auto grid = nativeSize(size);
        // A partial edge may shrink a wave even if the nominal group is full.
        const bool fullThreadgroups = !threads || (group[0] && group[1] && group[2] &&
            grid[0] % group[0] == 0 && grid[1] % group[1] == 0 && grid[2] % group[2] == 0);
        inVariant = true;
        if (!_variant || _variantPipeline != _pipeline || _variantFull != fullThreadgroups || _variantLocal != group) {
            _variant = [_pipeline variant:group fullThreadgroups:fullThreadgroups];
            _variantPipeline = _pipeline;
            _variantLocal = group;
            _variantFull = fullThreadgroups;
        }
        dispatch.pipeline = _variant;
        inVariant = false;
        dispatch.groups = grid;
        dispatch.threads = threads;
        dispatch.imageblock = _imageblock;
        dispatch.render_area = _renderArea;
        dispatch.indirect_offset = offset;
        if (indirect) {
            verifyObject((NAMDirectObject*)indirect, [NAMDirectBuffer class], self.device);
            [self.commandBuffer holdReference:indirect];
            const auto view = [(NAMDirectBuffer*)indirect viewAt:offset length:3 * sizeof(uint32_t)];
            dispatch.indirect = view.buffer.compute_binding(engine, true);
            dispatch.indirect_offset = view.offset;
            [self.commandBuffer trackRange:[(NAMDirectBuffer*)indirect directRange].region(offset, view.length) write:false];
        }
        dispatch.bindings.reserve(std::popcount(dispatch.pipeline.buffer_mask()));
        for (uint32_t slots = _threadgroups | (dispatch.pipeline.buffer_mask() & _boundBuffers); slots; slots &= slots - 1) {
            const unsigned i = unsigned(std::countr_zero(slots));
            auto& slot = _buffers[i];
            if (_threadgroups & (1u << i))
                dispatch.threadgroup.push_back({i, _threadgroup[i]});
            if (!(dispatch.pipeline.buffer_mask() & (1u << i)))
                continue;
            if (slot.scene) {
                [self.commandBuffer retainScene:slot.scene];
                dispatch.bindings.push_back(slot.scene->structure->bind(i));
                continue;
            }
            // A slot without a buffer, or whose offset leaves nothing of it, stays unbound: the engine has it read zeros
            // and drops its writes, as an Apple GPU does.
            native::Buffer buffer;
            size_t offset = slot.offset, length = 0;
            if (slot.bytes) {
                // slot.bytes is the NSMutableData copy_mapped_data made in setBytes (ordinary); the engine slice is
                // driver memory. Device memory never reaches this copy.
                if (!slot.inlineBuffer)
                    slot.inlineBuffer = engine.copy_inline_ordinary({static_cast<const std::byte*>(slot.bytes.bytes),
                                                                    slot.bytes.length});
                if (offset >= slot.bytes.length)
                    continue;
                dispatch.bindings.push_back({i, {}, offset, slot.bytes.length - offset, {}, slot.inlineBuffer});
                continue;
            } else if (slot.buffer) {
                if (offset >= slot.buffer.length)
                    continue;
                length = slot.buffer.length - offset;
                buffer = [slot.buffer computeBinding];
                [self.commandBuffer trackRange:[slot.buffer directRange].region(offset, length)
                                         write:!_pipeline->readOnlyBuffers[i]];
            } else {
                continue;
            }
            if (!buffer || !length)
                throw std::invalid_argument("missing or out-of-range Direct compute buffer");
            dispatch.bindings.push_back({i, std::move(buffer), offset, length});
        }
        for (unsigned half = 0; half < 2; ++half) {
            for (uint64_t left = _boundTextures[half]; left; left &= left - 1) {
                const unsigned i = unsigned(half * 64 + std::countr_zero(left));
                if (!dispatch.pipeline.uses_texture(i))
                    continue;
                std::optional<render::Blit> upload;
                bool writable = false;
                auto* bound = directKernelTexture(self, _textures[i], !_pipeline->readOnlyTextures[i]);
                [self.commandBuffer holdReference:bound];
                dispatch.textures.push_back({i, [bound computeTexture:engine upload:upload writable:writable]});
                if (upload)
                    _textureUploads.push_back({_batch.dispatches.size(), std::move(*upload)});
                auto writebacks = takeDirectLinearWritebacks(!_pipeline->readOnlyTextures[i]);
                _textureWritebacks.insert(_textureWritebacks.end(),
                    std::make_move_iterator(writebacks.begin()), std::make_move_iterator(writebacks.end()));
                [self.commandBuffer trackRange:[bound directRange] write:writable && !_pipeline->readOnlyTextures[i]];
            }
        }
        for (uint32_t left = _boundSamplers; left; left &= left - 1) {
            const unsigned i = unsigned(std::countr_zero(left));
            if (dispatch.pipeline.uses_sampler(i))
                dispatch.samplers.push_back({i, *_samplers[i]});
        }
        auto found = directArgumentResources(self, dispatch.pipeline, _indirectResources, _reached, engine, _textureUploads,
                                             _batch.dispatches.size());
        dispatch.arguments = found;
        const bool lookups = dispatch.pipeline.uses_argument_table(0);
        if (lookups) {
            DirectKernelLookups lookups{[_pipeline argumentHandles], {}, dispatch.arguments, _recordId};
            for (uint32_t last = UINT32_MAX; const auto& place : lookups.handles->places)
                if (place.buffer != std::exchange(last, place.buffer)) {
                    const auto& slot = _buffers.at(place.buffer);
                    lookups.buffers.push_back({place.buffer, {slot.buffer, slot.bytes, slot.offset}});
                }
            [self.commandBuffer countLookups:std::move(lookups)];
        }
        auto argumentWritebacks = takeDirectLinearWritebacks(dispatch.pipeline.writes_argument_images());
        _textureWritebacks.insert(_textureWritebacks.end(), std::make_move_iterator(argumentWritebacks.begin()),
                                  std::make_move_iterator(argumentWritebacks.end()));
        // Capture the declared read/write intent of the reachable roots, the
        // committed membership and the heap declarations. Host-only and
        // conservative; never resolved from the current argument-buffer bytes.
        if (_indirectResources)
            for (NSValue* box in directDeclaredSnapshot(self.commandBuffer, self)) {
                DeclaredUseExport use{};
                [box getValue:&use];
                dispatch.declared_uses.push_back(
                    {use.root, use.begin, use.end, uint32_t(use.usage), uint32_t(use.stages)});
            }
        // useResource/useHeap may describe shader pointers outside the
        // direct binding table. Keep these launches ordered on both sides.
        const bool isolate = _indirectResources || directIsolatedKernel(_pipeline);
        dispatch.barrier_before = std::exchange(_barrier, isolate) || isolate;
        // Stats only: the counters below never gate the barrier or isolate
        // decision. direct_dispatches counts every record: call; the dispatches
        // the replay pass records are additionally counted in replay_dispatches.
        gDirectDeviceState->directDispatches.fetch_add(1, std::memory_order_relaxed);
        if (_inReplay)
            gDirectDeviceState->replayDispatches.fetch_add(1, std::memory_order_relaxed);
        if (dispatch.barrier_before)
            gDirectDeviceState->barrierBefore.fetch_add(1, std::memory_order_relaxed);
        if (_indirectResources)
            gDirectDeviceState->isolateIndirect.fetch_add(1, std::memory_order_relaxed);
        else if (isolate)
            gDirectDeviceState->isolateListed.fetch_add(1, std::memory_order_relaxed);
        if (lookups && !_inReplay)
            [self lookups].kernels.push_back({std::move(found), [self declared], {nullptr, _batch.dispatches.size()},
                                              dispatch.pipeline.writes_argument_images()});
        _batch.dispatches.push_back(std::move(dispatch));
    } catch (const std::exception& error) {
        NSString* message = [NSString stringWithFormat:@"%@: %s", _pipeline.function.name ?: @"Direct compute", error.what()];
        if ([message containsString:@"AddressSpace("])
            message = [message stringByAppendingString:
                @". Supported AIR pointer spaces: Thread Device Constant Threadgroup ThreadgroupImageblock ObjectData MeshOutput Generic (private provenance)."];
        if (inVariant) {
            char classified[240];
            piano::direct::classify_variant_failure(error.what(), classified, sizeof(classified));
            char detail[320];
            std::snprintf(detail, sizeof(detail), "op=variant entry=%.64s %.230s",
                          _pipeline.function.name ? _pipeline.function.name.UTF8String : "unknown",
                          classified);
            [self fail:message accounting:piano::direct::FailureReason::dispatch_variant_failed detail:detail];
        } else {
            [self fail:message];
        }
    }
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope
{
    if (self.ended) {
        [self fail:@"Direct encoder already ended"];
        return;
    }
    [self.commandBuffer synchronizes:{DirectSynchronization::Barrier, scope}];
    _barrier |= scope != 0;
}
- (void)memoryBarrierWithResources:(const id<MTLResource> __unsafe_unretained[])resources count:(NSUInteger)count
{
    if (self.ended) {
        [self fail:@"Direct encoder already ended"];
        return;
    }
    [self.commandBuffer synchronizes:{DirectSynchronization::Barrier, 0, resources, count}];
    if (!count)
        return;
    if (!resources) {
        [self fail:@"null Direct memory barrier resource list"];
        return;
    }
    for (NSUInteger i = 0; i < count; ++i) {
        if (!resources[i] || resources[i].device != self.device) {
            [self fail:@"foreign Direct memory barrier resource"];
            return;
        }
        [self.commandBuffer holdReference:resources[i]];
    }
    _barrier = true;
}
- (void)updateFence:(id<MTLFence>)fence { [self recordUpdateFence:fence]; }
- (void)waitForFence:(id<MTLFence>)fence { [self recordWaitForFence:fence]; }
- (void)dispatchThreadgroups:(MTLSize)size threadsPerThreadgroup:(MTLSize)local
{
    if (_recordId)
        directRecordOp(_recordId, "dispatch", {directRecValue(size.width), directRecValue(size.height), directRecValue(size.depth), directRecValue(local.width),
                                               directRecValue(local.height), directRecValue(local.depth)});
    [self record:size local:local threads:NO indirect:nil offset:0];
}
- (void)dispatchThreads:(MTLSize)size threadsPerThreadgroup:(MTLSize)local
{
    if (_recordId) {
        const auto groups = [](NSUInteger n, NSUInteger d) { return d ? (n + d - 1) / d : n; };
        directRecordOp(_recordId, "dispatch", {directRecValue(groups(size.width, local.width)), directRecValue(groups(size.height, local.height)),
                                               directRecValue(groups(size.depth, local.depth)), directRecValue(local.width),
                                               directRecValue(local.height), directRecValue(local.depth)});
    }
    [self record:size local:local threads:YES indirect:nil offset:0];
}
- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)indirect indirectBufferOffset:(NSUInteger)offset
                          threadsPerThreadgroup:(MTLSize)local
{
    [self record:MTLSizeMake(1, 1, 1) local:local threads:NO indirect:indirect offset:offset];
}
- (void)endEncoding
{
    if (![self finish])
        return;
    if (_lookups)
        _lookups->shadows = _linearShadows;
    [self.commandBuffer endComputeEncoder:std::move(_batch) uploads:std::move(_textureUploads)
        writebacks:std::move(_textureWritebacks) trailingBarrier:_barrier lookups:_lookups];
    _lookups.reset();
    directFinishConversions(self);
    _linearShadows.clear();
    _batch.dispatches.clear();
}
- (void)directHeapInspectResource:(const void*)resourcePtr result:(std::string&)out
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
    for (unsigned i = 0; i < _textures.size(); ++i) {
        if (matchesTarget(_textures[i])) {
            char buf[48];
            std::snprintf(buf, sizeof(buf), "compute:_textures[%u]", i);
            append(buf);
            break;
        }
    }
    for (unsigned i = 0; i < _buffers.size(); ++i) {
        if (_buffers[i].buffer && (__bridge const void*)_buffers[i].buffer == resourcePtr) {
            char buf[48];
            std::snprintf(buf, sizeof(buf), "compute:_buffers[%u]", i);
            append(buf);
            break;
        }
    }
    if (_indirectResources) {
        for (id obj in _indirectResources) {
            if (matchesTarget(obj)) {
                append("compute:_indirectResources(res)");
                break;
            }
        }
    }
}
@end

static constexpr std::array<uint8_t, 4> directArchiveMagic{'P', 'D', 'A', '3'};
static constexpr NSUInteger directArchiveMaxShaders = 65536;

static NAMDirectComputePipeline* makeDirectComputePipeline(id<MTLDevice> device, MTLComputePipelineDescriptor*,
                                                           const native::DirectShaderArchiveAccess&, NSData* tileInputs = nil,
                                                           MTLFunctionType type = MTLFunctionTypeKernel, NSData* meshInputs = nil);
static id<MTLRenderPipelineState> makeRenderPipeline(id<MTLDevice> device, MTLRenderPipelineDescriptor*,
                                                     const native::DirectShaderArchiveAccess&);

@implementation NAMDirectResidencySet {
    // Metal shows uncommitted adds immediately and applies removal marks at
    // commit. Direct never un-wires memory, so the set only tracks membership
    // and the footprint measured at the last commit.
    NSMutableSet<id<MTLAllocation>>* _allocations;
    NSMutableSet<id<MTLAllocation>>* _pendingRemovals;
    uint64_t _allocatedSize;
    uint64_t _currentGeneration;
    uint64_t _expiredGeneration;
    std::shared_ptr<const DirectResidentMemory> _memory;
}
- (std::shared_ptr<const DirectResidentMemory>)residentMemory
{
    @synchronized(self) {
        if (!_memory) {
            auto memory = std::make_shared<DirectResidentMemory>();
            memory->allocations = _allocations.allObjects;
            memory->ranges.reserve(_allocations.count);
            for (id allocation in _allocations)
                memory->ranges.push_back(directAllocationRange(allocation));
            _memory = std::move(memory);
        }
        return _memory;
    }
}
- (instancetype)init
{
    if ((self = [super init])) {
        _allocations = [NSMutableSet set];
        _pendingRemovals = [NSMutableSet set];
    }
    return self;
}
- (void)addAllocation:(id<MTLAllocation>)allocation
{
    @synchronized(self) {
        if (!allocation)
            return;
        [_allocations addObject:allocation];
        [_pendingRemovals removeObject:allocation];
        _memory.reset();
    }
}
- (void)addAllocations:(const id<MTLAllocation>[])allocations count:(NSUInteger)count
{
    @synchronized(self) {
        for (NSUInteger i = 0; i < count; ++i)
            [self addAllocation:allocations[i]];
    }
}
- (void)removeAllocation:(id<MTLAllocation>)allocation
{
    @synchronized(self) {
        if (allocation && [_allocations containsObject:allocation])
            [_pendingRemovals addObject:allocation];
    }
}
- (void)removeAllocations:(const id<MTLAllocation>[])allocations count:(NSUInteger)count
{
    @synchronized(self) {
        for (NSUInteger i = 0; i < count; ++i)
            [self removeAllocation:allocations[i]];
    }
}
- (void)removeAllAllocations
{
    @synchronized(self) {
        [_pendingRemovals addObjectsFromArray:_allocations.allObjects];
    }
}
- (BOOL)containsAllocation:(id<MTLAllocation>)anAllocation
{
    @synchronized(self) {
        return anAllocation && [_allocations containsObject:anAllocation];
    }
}
- (BOOL)directHeapContainsResource:(const void*)resourcePtr
{
    if (!resourcePtr)
        return NO;
    @synchronized(self) {
        for (id obj in _allocations) {
            if ((__bridge const void*)obj == resourcePtr)
                return YES;
            if ([obj isKindOfClass:NAMDirectTexture.class]) {
                auto* root = ((NAMDirectTexture*)obj)->_rootTexture;
                if (root && (__bridge const void*)root == resourcePtr)
                    return YES;
            }
        }
    }
    return NO;
}
- (NSArray<id<MTLAllocation>>*)allAllocations
{
    @synchronized(self) {
        return [NSArray arrayWithArray:_allocations.allObjects];
    }
}
- (NSUInteger)allocationCount { @synchronized(self) { return _allocations.count; } }
- (uint64_t)allocatedSize { @synchronized(self) { return _allocatedSize; } }
- (void)commit
{
    __attribute__((objc_precise_lifetime)) NSSet<id<MTLAllocation>>* removed;
    @synchronized(self) {
        // Removing the last reference can run a caller's no-copy deallocator.
        auto* pending = [NSMutableSet set];
        removed = _pendingRemovals;
        [_allocations minusSet:_pendingRemovals];
        _pendingRemovals = pending;
        if (removed.count)
            _memory.reset();
        uint64_t bytes = 0;
        for (id<MTLAllocation> allocation in _allocations)
            bytes += allocation.allocatedSize;
        _allocatedSize = bytes;
    }
}
- (void)requestResidency {} // Every allocation is already wired.
- (void)endResidency {}     // Direct has nothing to make non-resident.
- (NSArray<id<MTLAllocation>>*)allCommittedAllocations { return [self allAllocations]; }
- (uint64_t)currentGeneration { @synchronized(self) { return _currentGeneration; } }
- (void)setCurrentGeneration:(uint64_t)generation { @synchronized(self) { _currentGeneration = generation; } }
- (uint64_t)expiredGeneration { @synchronized(self) { return _expiredGeneration; } }
- (void)setExpiredGeneration:(uint64_t)generation { @synchronized(self) { _expiredGeneration = generation; } }
- (uint64_t)generationForAllocation:(id<MTLAllocation>)allocation
{
    (void)allocation;
    @synchronized(self) { return _currentGeneration; }
}
@end

static BOOL directArchiveFailure(NSError** error, NSString* message, MTLBinaryArchiveError code)
{
    if (error)
        *error = [NSError errorWithDomain:MTLBinaryArchiveDomain code:code
                                userInfo:@{NSLocalizedDescriptionKey: message}];
    return NO;
}

@implementation NAMDirectBinaryArchive {
    std::mutex _mutex;
    std::map<std::array<uint8_t, 32>, std::shared_ptr<const native::DirectCachedShader>> _shaders;
    NSString* _archiveLabel;
}
- (NSString*)label { @synchronized(self) { return _archiveLabel; } }
- (void)setLabel:(NSString*)label { @synchronized(self) { _archiveLabel = [label copy]; } }
- (std::shared_ptr<const native::DirectCachedShader>)shaderForKey:(const native::DirectShaderKey&)key
{
    std::lock_guard lock(_mutex);
    const auto found = _shaders.find(key.bytes);
    return found == _shaders.end() ? nullptr : found->second;
}
- (void)addShader:(const native::DirectShaderArchiveAccess::Record&)record
{
    std::lock_guard lock(_mutex);
    if (_shaders.size() == directArchiveMaxShaders && !_shaders.contains(record.key.bytes))
        throw std::length_error("Direct binary archive contains too many shaders");
    _shaders.emplace(record.key.bytes, record.shader);
}
- (BOOL)addComputePipelineFunctionsWithDescriptor:(MTLComputePipelineDescriptor*)descriptor error:(NSError**)error
{
    try {
        native::DirectShaderArchiveAccess::Record record;
        makeDirectComputePipeline(self.device, descriptor, {.recorded = &record});
        [self addShader:record];
        return YES;
    } catch (const std::exception& exception) {
        return directArchiveFailure(error, @(exception.what()), MTLBinaryArchiveErrorCompilationFailure);
    }
}
- (BOOL)addRenderPipelineFunctionsWithDescriptor:(MTLRenderPipelineDescriptor*)descriptor error:(NSError**)error
{
    try {
        native::DirectShaderArchiveAccess::Record record;
        makeRenderPipeline(self.device, descriptor, {.recorded = &record});
        [self addShader:record];
        return YES;
    } catch (const std::exception& exception) {
        return directArchiveFailure(error, @(exception.what()), MTLBinaryArchiveErrorCompilationFailure);
    }
}
- (BOOL)addFunctionWithDescriptor:(MTLFunctionDescriptor*)descriptor library:(id<MTLLibrary>)library
                            error:(NSError**)error
{
    // The Direct compiler translates visible and intersection functions as
    // part of a linked pipeline. There is no standalone cache artifact.
    return directArchiveFailure(error, @"Direct cannot archive a standalone linked function",
                                MTLBinaryArchiveErrorCompilationFailure);
}
- (BOOL)serializeToURL:(NSURL*)url error:(NSError**)error
{
    if (!url.isFileURL)
        return directArchiveFailure(error, @"Direct binary archive serialization needs a file URL",
                                    MTLBinaryArchiveErrorInvalidFile);
    try {
        auto* data = [NSMutableData data];
        [data appendBytes:directArchiveMagic.data() length:directArchiveMagic.size()];
        {
            std::lock_guard lock(_mutex);
            const uint32_t count = uint32_t(_shaders.size());
            [data appendBytes:&count length:sizeof(count)];
            for (const auto& [key, shader] : _shaders) {
                const auto packed = native::pack_shader({key}, *shader);
                [data appendBytes:packed.data() length:packed.size()];
            }
        }
        return [data writeToURL:url options:NSDataWritingAtomic error:error];
    } catch (const std::exception& exception) {
        return directArchiveFailure(error, @(exception.what()), MTLBinaryArchiveErrorInternalError);
    }
}
- (BOOL)addComputePipelineFunctionsWithDescriptor:(MTLComputePipelineDescriptor*)descriptor
                                          options:(NSUInteger)options error:(NSError**)error
{
    (void)options;
    return [self addComputePipelineFunctionsWithDescriptor:descriptor error:error];
}
- (BOOL)addRenderPipelineFunctionsWithDescriptor:(MTLRenderPipelineDescriptor*)descriptor
                                         options:(NSUInteger)options error:(NSError**)error
{
    (void)options;
    return [self addRenderPipelineFunctionsWithDescriptor:descriptor error:error];
}
- (BOOL)serializeToURL:(NSURL*)url options:(NSUInteger)options error:(NSError**)error
{
    (void)options;
    return [self serializeToURL:url error:error];
}
- (NSUInteger)options { return 0; }
- (BOOL)loadURL:(NSURL*)url error:(NSError**)error
{
    if (!url.isFileURL)
        return directArchiveFailure(error, @"Direct binary archive loading needs a file URL",
                                    MTLBinaryArchiveErrorInvalidFile);
    NSData* data = [NSData dataWithContentsOfURL:url options:0 error:error];
    if (!data)
        return NO;
    const auto* bytes = static_cast<const uint8_t*>(data.bytes);
    uint32_t count = 0;
    constexpr auto headerSize = directArchiveMagic.size() + sizeof(count);
    if (data.length < headerSize || std::memcmp(bytes, directArchiveMagic.data(), directArchiveMagic.size()))
        return directArchiveFailure(error, @"Direct binary archive has an unsupported file header",
                                    MTLBinaryArchiveErrorInvalidFile);
    std::memcpy(&count, bytes + directArchiveMagic.size(), sizeof(count));
    // The archive is still private to the device creator.
    std::span<const std::byte> rest(static_cast<const std::byte*>(data.bytes), data.length);
    rest = rest.subspan(headerSize);
    for (uint32_t i = 0; count <= directArchiveMaxShaders && i < count; ++i) {
        native::DirectShaderKey key;
        auto shader = native::unpack_shader(rest, key);
        if (!shader)
            break;
        _shaders.emplace(key.bytes, std::move(shader));
    }
    if (_shaders.size() != count || !rest.empty())
        return directArchiveFailure(error, @"Direct binary archive has an invalid shader list",
                                    MTLBinaryArchiveErrorInvalidFile);
    return YES;
}
@end
