/* SPDX-License-Identifier: MIT */
#include "DirectMetal.inc"
#include "service/DirectTarget.h"
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <mach-o/getsect.h>
#include <objc/message.h>
#include <pthread.h>
#include <thread>
#include <unistd.h>

namespace {
#include "DirectSourceCompiler.inc"
#include "DirectGLCompiler.inc"
} // namespace
#include "DirectDynamicLibrary.inc"
#include "DirectGLCoreIR.inc"
#include "DirectStitch.inc"
#include "DirectReflection.inc"
#include "DirectVisibleReflection.inc"
#include "DirectOpenCL.inc"
#include "DirectRayTracing.inc"
#include "DirectCounters.inc"
#include "DirectCommands.inc"
#include "DirectCompanion.inc"
#include "DirectIndirect.inc"
#include "DirectRayEncoder.inc"
static int directCreateLinkedRenderPipeline(piano_render_engine*, const piano_render_pipeline_desc*,
    piano_render_pipeline**, MTLRenderPipelineDescriptor*, const native::DirectShaderArchiveAccess&);
static void directRenderLinks(id<MTLRenderPipelineState>, MTLRenderPipelineDescriptor*);
#include "DirectRateMap.inc"
#include "DirectRender.inc"
#include "DirectBlit.inc"
#include "DirectFunctionTables.inc"
#include "DirectArguments.inc"
#include "DirectSparseEncoder.inc"
#include "DirectParallelRender.inc"
#include "DirectResidency.inc"
#include "DirectTile.inc"
#include "DirectMesh.inc"
#include "DirectGLDrawable.inc"
#include "DirectMetal4.inc"
#include "DirectMetal4Compiler.inc"
#include "DirectFormatTable.inc"
#include "DirectDevice.inc"
#include "DirectScanout.inc"

#if defined(__arm64__)
static void addMissingDirectDeviceTrampolines(Class cls, Class base, Protocol* protocol)
{
    // Metal's own implementation of these is right here: it clears the library builder that its -init made,
    // and makes and opens shared textures from this device's surface geometry and surface import.
    const SEL inheritedAsTheyAre[] = {sel_registerName("unloadShaderCaches"), @selector(newSharedTextureWithDescriptor:),
        @selector(newSharedTextureWithHandle:), sel_registerName("newSharedTextureWithHandle:withResourceIndex:")};
    for (BOOL required : {YES, NO}) {
        unsigned count = 0;
        auto* methods = protocol_copyMethodDescriptionList(protocol, required, YES, &count);
        for (unsigned i = 0; i < count; ++i) {
            const SEL selector = methods[i].name;
            if (std::ranges::find(inheritedAsTheyAre, selector) != std::end(inheritedAsTheyAre))
                continue;
            Method inherited = class_getInstanceMethod(base, selector);
            if (!class_getInstanceMethod(NAMDirectDeviceMethods.class, selector) && inherited) {
                class_addMethod(cls, selector, (IMP)piano_direct_missing_selector_trampoline,
                                methods[i].types ?: method_getTypeEncoding(inherited));
            }
        }
        free(methods);
    }
    unsigned count = 0;
    auto* protocols = protocol_copyProtocolList(protocol, &count);
    for (unsigned i = 0; i < count; ++i)
        addMissingDirectDeviceTrampolines(cls, base, protocols[i]);
    free(protocols);
}
#endif

static Class directDeviceClass()
{
    Class base = objc_getClass("_MTLDevice");
    const char* forceNSObject = getenv("NMB_DEVICE_BASE_NSOBJECT");
    if (!base || (forceNSObject && strcmp(forceNSObject, "1") == 0))
        base = NSObject.class;

    // The donor methods use only our C++ singleton. Metal owns all inherited ivars.
    Class cls = objc_allocateClassPair(base, "NAMDirectDevice", 0);
    if (!cls)
        return Nil;
    unsigned count = 0;
    Method* methods = class_copyMethodList(NAMDirectDeviceMethods.class, &count);
    for (unsigned i = 0; i < count; ++i)
        class_addMethod(cls, method_getName(methods[i]), method_getImplementation(methods[i]),
                        method_getTypeEncoding(methods[i]));
    free(methods);
#if defined(__arm64__)
    addMissingDirectDeviceTrampolines(cls, base, @protocol(MTLDevice));
#endif
    class_addProtocol(cls, @protocol(MTLDevice));
    if (Protocol* spi = objc_getProtocol("MTLDeviceSPI")) {
#if defined(__arm64__)
        addMissingDirectDeviceTrampolines(cls, base, spi);
#endif
        class_addProtocol(cls, spi);
    }
#if defined(__arm64__)
    // Inherited trampolines must bypass NAMDirectDevice even on subclasses.
    directDeviceBase = base;
#endif
    objc_registerClassPair(cls);
    installDirectSelectorTrace(cls);
    installDirectSelectorTrace(NAMDirectTexture.class);
    installDirectSelectorTrace(NAMDirectCommandBuffer.class);
    installDirectSelectorTrace(NAMDirectGLDrawable.class);
    return cls;
}

extern "C" id native_bridge_metal_open_direct(io_service_t service, uint64_t registryID)
{
    @synchronized(NAMDirectDeviceMethods.class) {
        if (gDirectDeviceState)
            return gDirectDeviceState->device;
        if (!service)
            return nil;
        if (!native_adreno_direct_master_enabled()) {
            piano::direct::record_failure(piano::direct::FailureReason::device_open_failed,
                                          "op=open_direct cause=master_disabled");
            return nil;
        }
        static const Class cls = directDeviceClass();
        if (!cls) {
            piano::direct::record_failure(piano::direct::FailureReason::device_open_failed,
                                          "op=open_direct cause=class_alloc_failed");
            return nil;
        }
        try {
            auto state = std::make_unique<DirectDeviceState>();
            state->dagCache = [NAMDirectDAGCache new];
            state->backend = std::make_unique<render::MetalBackend>(service);
            state->worker = dispatch_queue_create("org.droidvm.NativeAdrenoMetal.direct", DISPATCH_QUEUE_SERIAL);
            dispatch_queue_set_specific(state->worker, &state->worker, state.get(), nullptr);
            auto retirementAttr = dispatch_queue_attr_make_with_autorelease_frequency(
                DISPATCH_QUEUE_SERIAL, DISPATCH_AUTORELEASE_FREQUENCY_WORK_ITEM);
            state->retirement = dispatch_queue_create("org.droidvm.NativeAdrenoMetal.retirement",
                dispatch_queue_attr_make_with_qos_class(retirementAttr, QOS_CLASS_USER_INTERACTIVE, 0));
            dispatch_queue_set_specific(state->retirement, &state->retirement, state.get(), nullptr);
            state->cleanup = dispatch_queue_create("org.droidvm.NativeAdrenoMetal.cleanup", retirementAttr);
            dispatch_queue_set_specific(state->cleanup, &state->cleanup, state.get(), nullptr);
            state->callbacks = dispatch_queue_create("org.droidvm.NativeAdrenoMetal.callbacks", DISPATCH_QUEUE_SERIAL);
            dispatch_queue_set_specific(state->callbacks, &state->callbacks, state.get(), nullptr);
            state->presentation = dispatch_queue_create("org.droidvm.NativeAdrenoMetal.presentation", DISPATCH_QUEUE_SERIAL);
            dispatch_queue_set_specific(state->presentation, &state->presentation, state.get(), nullptr);
            state->port = service;
            state->registryID = registryID;
            state->device = [[cls alloc] initWithAcceleratorPort:service];
            if (!state->device) {
                piano::direct::record_failure(piano::direct::FailureReason::device_open_failed,
                                              "op=open_direct cause=device_init_failed");
                return nil;
            }
            const char* stats = std::getenv("PIANO_METAL_DIRECT_STATS");
            state->statsEnabled = stats && strcmp(stats, "1") == 0;
            gDirectDeviceState = state.release();
            directLearnFormatTableCallers(gDirectDeviceState->device);
            directConnectTarget(gDirectDeviceState->device);
            directStatsStart();
            const char* timing = std::getenv("PIANO_DIRECT_GPU_TIMING");
            if (timing && (!strcmp(timing, "1") || !strcmp(timing, "2")))
                std::atexit([] { gDirectDeviceState->backend->compute->report_gpu_timing(); });
            if (gDirectDeviceState->statsEnabled) {
                std::atexit([] {
                    const auto& state = *gDirectDeviceState;
                    for (const auto* site : {&state.resource, &state.sharedEvent, &state.scheduled, &state.completed,
                            &state.handlers, &state.eventPark, &state.fencePark, &state.enqueueHole,
                            &state.computeQueue, &state.computeTail, &state.computePrefix, &state.bvh, &state.renderFence, &state.blitFence,
                            &state.textureUpload,
                            &state.scanoutWorker, &state.scanoutFence, &state.compiler})
                        site->report();
                    if (const auto profile = state.backend->compute->try_compute_stats()) {
                        const auto& p = *profile;
                        fprintf(stderr, "native-metal compute: fence_waits=%llu busy_retries=%llu peak_in_flight=%u "
                            "import_publish_bytes=%llu import_acquire_bytes=%llu publish_us=%llu acquire_us=%llu "
                            "submit_us=%llu wait_us=%llu longest_wait_us=%llu longest_wait_tag=%u\n",
                            (unsigned long long)p.fence_waits, (unsigned long long)p.queue.backpressure,
                            p.queue.peak_in_flight, (unsigned long long)p.published_bytes, (unsigned long long)p.acquired_bytes,
                            (unsigned long long)(p.publish_ns / 1000), (unsigned long long)(p.acquire_ns / 1000),
                            (unsigned long long)(p.submit_ns / 1000), (unsigned long long)(p.wait_ns / 1000),
                            (unsigned long long)(p.longest_wait_ns / 1000), p.longest_wait_tag);
                    }
                    const auto inlineBytes = state.inlinePool.count();
                    fprintf(stderr, "native-metal backing: metal_allocations=%llu metal_imports=%llu heap_bindings=%llu heap_views=%llu "
                            "inline_copies=%llu inline_fallbacks=%llu inline_slabs=%zu\n",
                        (unsigned long long)state.metalAllocations.load(), (unsigned long long)state.metalImports.load(),
                        (unsigned long long)state.heapBindings.load(), (unsigned long long)state.heapViews.load(),
                        (unsigned long long)state.inlineCopies.load(), (unsigned long long)state.inlineFallbacks.load(),
                        inlineBytes.slabs);
                    const auto cache = state.backend->compute->shader_cache_stats();
                    const auto graphics = render::unwrap(state.backend->render).try_cache_stats();
                    uint64_t containersHashed, containerBytesHashed;
                    piano_nam_air_hash_stats(&containersHashed, &containerBytesHashed);
                    const auto shaderKeys = piano::a830::direct_shader_key_stats();
                    char failures[1024];
                    piano::direct::format_failure_stats(failures, sizeof(failures));
                    fprintf(stderr, "native-metal direct: device=\"Piano A830 Direct\" class=NAMDirectDevice "
                        "compiled_pipelines=%llu command_buffers=%llu batched_command_buffers=%llu "
                        "compute_submits=%llu compute_joins=%llu native_dispatches=%llu native_blits=%llu "
                        "binding_requests=%llu binding_creations=%llu command_buffer_errors=%u pipeline_errors=%u "
                        "direct_dispatches=%llu barrier_before=%llu isolate_indirect=%llu isolate_listed=%llu "
                        "replay_dispatches=%llu replay_ranges=%llu replay_drains=%llu replay_barrier_drains=%llu "
                        "compute_flushes=%llu flush_dispatches=%llu "
                        "cache_hits=%llu cache_misses=%llu nam_containers_hashed=%llu nam_container_bytes_hashed=%llu "
                        "shader_key_calls=%llu shader_key_bytes_hashed=%llu "
                        "missing_selectors=%llu submit_waits=%llu submit_wait_us=%llu submit_wait_max_us=%llu %s\n",
                        (unsigned long long)state.compiledPipelines.load(), (unsigned long long)state.commandBuffers.load(),
                        (unsigned long long)state.batchedCommandBuffers.load(), (unsigned long long)state.computeSubmits.load(),
                        (unsigned long long)state.computeJoins.load(),
                        (unsigned long long)state.nativeDispatches.load(), (unsigned long long)state.nativeBlits.load(),
                        (unsigned long long)state.bindingRequests.load(), (unsigned long long)state.bindingCreations.load(),
                        state.reportedErrors.load(), state.pipelineErrors.load(),
                        (unsigned long long)state.directDispatches.load(), (unsigned long long)state.barrierBefore.load(),
                        (unsigned long long)state.isolateIndirect.load(), (unsigned long long)state.isolateListed.load(),
                        (unsigned long long)state.replayDispatches.load(), (unsigned long long)state.replayRanges.load(),
                        (unsigned long long)state.replayDrains.load(), (unsigned long long)state.replayBarrierDrains.load(),
                        (unsigned long long)state.computeFlushes.load(), (unsigned long long)state.flushDispatches.load(),
                        (unsigned long long)(cache.hits + graphics.hits),
                        (unsigned long long)(cache.misses + graphics.compilations),
                        (unsigned long long)containersHashed, (unsigned long long)containerBytesHashed,
                        (unsigned long long)shaderKeys.calls, (unsigned long long)shaderKeys.bytes_hashed,
                        (unsigned long long)directMissingSelectorCount.load(),
                        (unsigned long long)gDirectSubmitWaitStats.waits.load(std::memory_order_relaxed),
                        (unsigned long long)gDirectSubmitWaitStats.total_us.load(std::memory_order_relaxed),
                        (unsigned long long)gDirectSubmitWaitStats.max_us.load(std::memory_order_relaxed),
                        failures);
                    fprintf(stderr, "native-metal render cache: cache_lock_wait_ns=%llu compile_attempts=%llu "
                        "compile_wall_ns=%llu compilations=%llu duplicate_compiles_avoided=%llu "
                        "evictions=%llu resident_bytes=%llu\n",
                        (unsigned long long)graphics.lock_wait_ns, (unsigned long long)graphics.compile_attempts,
                        (unsigned long long)graphics.compile_wall_ns, (unsigned long long)graphics.compilations,
                        (unsigned long long)graphics.duplicate_compiles_avoided, (unsigned long long)graphics.evictions,
                        (unsigned long long)graphics.resident_bytes);
                    directLogScheduleStats(nullptr);
                });
            }
            startScanout();
            return gDirectDeviceState->device;
        } catch (const std::exception& error) {
            char detail[256];
            std::snprintf(detail, sizeof(detail), "op=open_direct detail=%.210s", error.what());
            piano::direct::record_failure(piano::direct::FailureReason::device_open_failed, detail);
            fprintf(stderr, "native-metal direct: cannot open the accelerator: %s\n", error.what());
            return nil;
        }
    }
}
