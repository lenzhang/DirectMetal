/* SPDX-License-Identifier: MIT */
// DM_DEFAULT_MODES: +real

// dm-268: -[MTLCommandBuffer addSynchronizationNotification:]. MetalFX's temporal scaler for Apple GPUs puts its network
// there: at the commit the block encodes command buffers of a queue of its own, which signal the events the buffer waits
// for. Without it every frame of the scaler failed with "Direct event wait timed out". As measured on an Apple GPU:
//   1. a block hears of each barrier of a compute encoder, of each encoder's end, and of the commit, in that order and on
//      the encoding thread; the commit's comes before the buffer is committed
//   2. a block that returns YES is not called again; after the commit none is
//   3. a buffer of the same queue that a block commits is ahead of this one
//   4. an event that a block's command buffer signals ends this buffer's wait
//   5. a buffer that is never committed tells its blocks too

namespace dm268Fixture {
struct Point {
    uint32_t kind; // 0 barrier, 1 end of an encoder, 2 commit, 3 abandoned
    uint64_t scope;
    const void* const* resources;
    uint64_t count;
};
using Handler = BOOL (^)(id<MTLCommandBuffer>, const Point*);
void add(id<MTLCommandBuffer> buffer, Handler block)
{
    const auto selector = sel_registerName("addSynchronizationNotification:");
    require([(id)buffer respondsToSelector:selector], "dm268 no addSynchronizationNotification:");
    ((void (*)(id, SEL, id))objc_msgSend)(buffer, selector, block);
}
} // namespace dm268Fixture

static void dm268(id<MTLDevice> device, char** argv)
{
    using namespace dm268Fixture;
    (void)argv;
    const auto queue = [device newCommandQueue];
    const auto thread = pthread_self();
    __block std::vector<std::array<uint64_t, 3>> points;
    __block unsigned once = 0;

    auto outer = [queue commandBuffer];
    __unsafe_unretained id<MTLCommandBuffer> same = outer;
    __block id<MTLCommandBuffer> inner;
    const id<MTLResource> resources[2] = {[device newBufferWithLength:16 options:0], [device newBufferWithLength:16 options:0]};
    const auto list = (const void* const*)(const void*)resources;
    add(outer, ^BOOL(id<MTLCommandBuffer> buffer, const Point* point) {
        require(buffer == same && pthread_equal(thread, pthread_self()), "dm268 another buffer or thread");
        require(buffer.status < MTLCommandBufferStatusCommitted, "dm268 told after the commit");
        require(!point->count || point->resources == list, "dm268 another list of resources");
        points.push_back({point->kind, point->scope, point->count});
        if (point->kind == 2) {
            inner = [queue commandBuffer];
            [inner commit];
        }
        return NO;
    });
    add(outer, ^BOOL(id<MTLCommandBuffer>, const Point*) {
        ++once;
        return YES;
    });
    auto blit = [outer blitCommandEncoder];
    [blit endEncoding];
    auto compute = [outer computeCommandEncoder];
    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    [compute memoryBarrierWithResources:resources count:2];
    [compute endEncoding];
    __block bool innerFirst = false;
    [outer addCompletedHandler:^(id<MTLCommandBuffer>) { innerFirst = inner.status == MTLCommandBufferStatusCompleted; }];
    [outer commit];
    require((points == std::vector<std::array<uint64_t, 3>>{{1, 0, 0}, {0, 3, 0}, {0, 0, 2}, {1, 0, 0}, {2, 0, 0}}),
            "dm268 not told of each barrier, end and commit");
    require(once == 1, "dm268 a block that was done is called again");
    [outer commit];
    [outer waitUntilCompleted];
    require(outer.status == MTLCommandBufferStatusCompleted && innerFirst && points.size() == 5,
            "dm268 the block's buffer is not ahead of its own");

    const auto other = [device newCommandQueue];
    for (const id<MTLEvent> event : {[device newEvent], (id<MTLEvent>)[device newSharedEvent]}) {
        auto waits = [queue commandBuffer];
        [waits encodeWaitForEvent:event value:1];
        add(waits, ^BOOL(id<MTLCommandBuffer>, const Point* point) {
            require(point->kind == 2, "dm268 told of something else than the commit");
            auto signals = [other commandBuffer];
            [signals encodeSignalEvent:event value:1];
            [signals commit];
            return YES;
        });
        [waits commit];
        [waits waitUntilCompleted];
        require(waits.status == MTLCommandBufferStatusCompleted, "dm268 the wait for the block's signal failed");
    }

    __block std::vector<uint32_t> dropped;
    @autoreleasepool {
        add([queue commandBuffer], ^BOOL(id<MTLCommandBuffer>, const Point* point) {
            dropped.push_back(point->kind);
            return NO;
        });
    }
    require((dropped == std::vector<uint32_t>{3}), "dm268 an abandoned buffer did not tell its block");
    printf("dm268 synchronization notifications: barriers, ends, commit, abandoned; waits end\n");
}
