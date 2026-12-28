/* SPDX-License-Identifier: MIT */
// DM_DEFAULT_MODES: +hold
// dm-117: commitAndWaitUntilSubmitted (WindowServer's MetalContext::Flush, right before its IOMFB
// swap_submit) returns once the buffer's render passes are in PianoA830's ring, not when the GPU
// retired them: with the GPU's fence held, the call returns, the passes are submitted and none is
// retired; releasing the fence completes the buffer. Without the hold the buffer completes as before.

static void dm117(id<MTLDevice> device, char** argv)
{
    const bool hold = argv[5] && std::string_view(argv[5]).ends_with("+hold");
    auto shaders = library(device, argv[2]);
    auto pipeline = renderPipeline(device, shaders, MTLPixelFormatBGRA8Unorm, false, false, false);
    auto queue = [device newCommandQueue];
    auto* texDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                       width:64 height:64 mipmapped:NO];
    texDesc.storageMode = MTLStorageModePrivate;
    texDesc.usage = MTLTextureUsageRenderTarget;
    auto target = [device newTextureWithDescriptor:texDesc];
    auto vertex = [device newBufferWithBytes:vertices.data() length:sizeof(vertices) options:shared];
    require(pipeline && queue && target && vertex, "dm117 setup");
    // Four load->store encoders on one target with nothing between them continue one GPU pass (dm-126).
    constexpr unsigned kPasses = 4, kOffsets = 8, kGpuPasses = 1;
    using RecordingStats = void (*)(uint64_t*, uint64_t*, uint64_t*);
    NSString* executable = [@(argv[1]) stringByAppendingPathComponent:@"Contents/MacOS/NativeAdrenoMetal"];
    std::unique_ptr<void, decltype(&dlclose)> plugin(
        dlopen(executable.fileSystemRepresentation, RTLD_NOLOAD | RTLD_NOW | RTLD_LOCAL), dlclose);
    require(plugin != nullptr, "dm117 loaded Metal plugin");
    const auto recordingStats = reinterpret_cast<RecordingStats>(dlsym(plugin.get(), "piano_direct_recording_stats"));
    require(recordingStats != nullptr, "dm117 recording counters");
    uint64_t buffersBefore, arraysBefore, coveredBefore;
    recordingStats(&buffersBefore, &arraysBefore, &coveredBefore);
    auto cb = [queue commandBuffer];
    for (unsigned i = 0; i < kPasses; ++i) {
        auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].loadAction = i ? MTLLoadActionLoad : MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        auto enc = [cb renderCommandEncoderWithDescriptor:pass];
        require(enc != nil, "dm117 render encoder");
        [enc setRenderPipelineState:pipeline];
        [enc setVertexBuffer:vertex offset:0 atIndex:0];
        for (unsigned offset = 0; offset < kOffsets; ++offset)
            [enc setVertexBufferOffset:offset % 2 ? 0 : 4 atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
    }
    uint64_t buffersAfter, arraysAfter, coveredAfter;
    recordingStats(&buffersAfter, &arraysAfter, &coveredAfter);
    require(buffersAfter == buffersBefore + 1 && arraysAfter == arraysBefore,
            "dm117 a buffer without callbacks or presentation must allocate no optional arrays");
    const auto before = readStats();
    auto returned = std::make_shared<std::atomic<bool>>(false);
    auto accepted = std::make_shared<std::atomic<bool>>(false);
    std::thread flusher([cb, returned, accepted] {
        @autoreleasepool {
            accepted->store(submitToFIFO(cb));
            returned->store(true);
        }
    });
    if (hold) {
        auto waitForFence = symbol<decltype(&piano_phase3_host_wait_for_fence)>("piano_phase3_host_wait_for_fence");
        auto releaseFence = symbol<decltype(&piano_phase3_host_release_fence)>("piano_phase3_host_release_fence");
        const bool held = waitForFence();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!returned->load() && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const bool early = returned->load();
        const auto during = readStats();
        const auto status = cb.status;
        releaseFence();
        flusher.join();
        [cb waitUntilCompleted];
        const auto after = readStats();
        printf("dm-117: held=%d returned_while_held=%d jobs=%u retired_while_held=%u status_while_held=%d\n", held, early,
               during.renderJobs - before.renderJobs, during.retired - before.retired, int(status));
        require(held && early && accepted->load(), "dm117 commitAndWaitUntilSubmitted waited for the GPU fence");
        require(during.renders - before.renders == kGpuPasses && during.renderJobs > before.renderJobs &&
                    during.retired == before.retired && status != MTLCommandBufferStatusCompleted,
                "dm117 the passes are submitted and not retired when the call returns");
        require(cb.status == MTLCommandBufferStatusCompleted && !cb.error && after.retired - before.retired == kGpuPasses,
                "dm117 releasing the fence completes the buffer");
    } else {
        flusher.join();
        [cb waitUntilCompleted];
        require(accepted->load() && cb.status == MTLCommandBufferStatusCompleted && !cb.error,
                "dm117 native buffer completes");
    }
    recordingStats(&buffersAfter, &arraysAfter, &coveredAfter);
    require(coveredAfter >= coveredBefore + kPasses * kOffsets,
            "dm117 offset-only graphics binds must reuse their covered write range");
    puts("dm-117: commitAndWaitUntilSubmitted returns at submission");
}
