/* SPDX-License-Identifier: MIT */
// dm-179: memoryless render targets (C11). The device answers YES; a memoryless 4x
// colour and depth have no storage (allocatedSize 0, no BO allocated); a pass that clears them, draws, and resolves the colour into a backed target
// completes, and a second pass that clears them again too. The uses Metal refuses are refused (Metal's words measured on
// an M5 Pro with API validation): Load and Store of a memoryless attachment, resolving into one, a blit, sampling one,
// a view of one. The tile-byte proof is the engine's render case memoryless; the picture is cap.memoryless.*, on a tablet.

static void dm179(id<MTLDevice> device, char** argv)
{
    require([[(id)device valueForKey:@"supportsMemorylessRenderTargets"] boolValue], "dm179 memoryless render targets answer YES");
    auto shaders = library(device, argv[2]);
    auto queue = [device newCommandQueue];
    const auto before = readStats();
    auto make = [&](MTLPixelFormat format, unsigned samples, MTLStorageMode storage) {
        auto* spec = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:64 height:64 mipmapped:NO];
        spec.usage = MTLTextureUsageRenderTarget;
        spec.storageMode = storage;
        if (samples > 1) {
            spec.textureType = MTLTextureType2DMultisample;
            spec.sampleCount = samples;
        }
        auto texture = [device newTextureWithDescriptor:spec];
        require(texture, "dm179 texture");
        return texture;
    };
    auto colour = make(MTLPixelFormatBGRA8Unorm, 4, MTLStorageModeMemoryless);
    auto depth = make(MTLPixelFormatDepth32Float, 4, MTLStorageModeMemoryless);
    require(colour.allocatedSize == 0 && depth.allocatedSize == 0 && readStats().boAllocatedBytes == before.boAllocatedBytes,
            "dm179 memoryless textures have no storage");
    auto resolved = make(MTLPixelFormatBGRA8Unorm, 1, MTLStorageModePrivate);

    auto* d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [shaders newFunctionWithName:@"dual_source_vs"];
    d.fragmentFunction = [shaders newFunctionWithName:@"dual_source_first_fs"];
    require(d.vertexFunction && d.fragmentFunction, "dm179 functions");
    d.rasterSampleCount = 4;
    d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    NSError* error = nil;
    auto state = [device newRenderPipelineStateWithDescriptor:d error:&error];
    require(state, error.localizedDescription.UTF8String ?: "dm179 pipeline");
    auto pass = [&](MTLLoadAction load, MTLStoreAction store, id<MTLTexture> resolve) {
        auto* p = [MTLRenderPassDescriptor renderPassDescriptor];
        p.colorAttachments[0].texture = colour;
        p.colorAttachments[0].resolveTexture = resolve;
        p.colorAttachments[0].loadAction = load;
        p.colorAttachments[0].storeAction = store;
        p.depthAttachment.texture = depth;
        p.depthAttachment.loadAction = MTLLoadActionClear;
        p.depthAttachment.storeAction = MTLStoreActionDontCare;
        return p;
    };
    const std::array<float, 16 * 8> cells{};
    auto encode = [&](MTLRenderPassDescriptor* p) {
        auto commands = [queue commandBuffer];
        auto encoder = [commands renderCommandEncoderWithDescriptor:p];
        if (encoder) {
            [encoder setRenderPipelineState:state];
            [encoder setVertexBytes:cells.data() length:sizeof(cells) atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:16];
            [encoder endEncoding];
        }
        [commands commit];
        [commands waitUntilCompleted];
        return commands;
    };
    // the working pass, twice: clear, draw, resolve; the memoryless contents never leave the pass
    for (int i = 0; i < 2; ++i) {
        const auto bytes = readStats().boAllocatedBytes;
        auto commands = encode(pass(MTLLoadActionClear, MTLStoreActionMultisampleResolve, resolved));
        require(commands.status == MTLCommandBufferStatusCompleted && !commands.error,
                commands.error.localizedDescription.UTF8String ?: "dm179 memoryless pass did not complete");
        if (i)   // the first pass makes the pipeline's and the queue's lasting objects
            require(readStats().boAllocatedBytes == bytes, "dm179 a memoryless pass allocates no backing");
    }
    puts("dm-179: a memoryless 4x colour + depth pass completes twice and allocates nothing for them");

    // CoreAnimation's Apple-Silicon path attaches transient RGBA16Float/R32Float colors to every pass,
    // although an ordinary layer's fragment shader writes only color 0. Two equal passes must complete
    // without backing the transient pair; direct-a830's memoryless case also compares the emitted packets.
    auto transientColour = make(MTLPixelFormatRGBA16Float, 1, MTLStorageModeMemoryless);
    auto transientBackdrop = make(MTLPixelFormatR32Float, 1, MTLStorageModeMemoryless);
    auto* ca = [MTLRenderPipelineDescriptor new];
    ca.vertexFunction = [shaders newFunctionWithName:@"mesh_vs"];
    ca.fragmentFunction = [shaders newFunctionWithName:@"flat_fs"];
    auto* caVertex = [MTLVertexDescriptor new];
    caVertex.attributes[0].format = MTLVertexFormatFloat4;
    caVertex.attributes[3].format = MTLVertexFormatFloat2;
    caVertex.attributes[3].offset = 16;
    caVertex.layouts[0].stride = sizeof(Vertex);
    ca.vertexDescriptor = caVertex;
    ca.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    ca.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA16Float;
    ca.colorAttachments[2].pixelFormat = MTLPixelFormatR32Float;
    auto caState = [device newRenderPipelineStateWithDescriptor:ca error:&error];
    require(caState, error.localizedDescription.UTF8String ?: "dm179 CoreAnimation-shaped pipeline");
    const auto encodeTransient = [&] {
        auto* p = [MTLRenderPassDescriptor renderPassDescriptor];
        p.colorAttachments[0].texture = resolved;
        p.colorAttachments[0].loadAction = MTLLoadActionClear;
        p.colorAttachments[0].storeAction = MTLStoreActionStore;
        for (unsigned i = 1; i <= 2; ++i) {
            p.colorAttachments[i].texture = i == 1 ? transientColour : transientBackdrop;
            p.colorAttachments[i].loadAction = MTLLoadActionDontCare;
            p.colorAttachments[i].storeAction = MTLStoreActionDontCare;
        }
        auto commands = [queue commandBuffer];
        auto encoder = [commands renderCommandEncoderWithDescriptor:p];
        [encoder setRenderPipelineState:caState];
        [encoder setVertexBytes:cells.data() length:sizeof(cells) atIndex:0];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:16];
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        return commands;
    };
    require(encodeTransient().status == MTLCommandBufferStatusCompleted, "dm179 warm transient attachment pass");
    const auto transientBytes = readStats().boAllocatedBytes;
    auto transientCommands = encodeTransient();
    require(transientCommands.status == MTLCommandBufferStatusCompleted && !transientCommands.error &&
                readStats().boAllocatedBytes == transientBytes,
            "dm179 unused CoreAnimation memoryless attachments allocate no backing");
    puts("dm-179: CoreAnimation's unused transient colour pair renders without backing");

    const auto refusedPass = [&](MTLRenderPassDescriptor* p, const char* what) {
        auto commands = encode(p);
        require(commands.status == MTLCommandBufferStatusError, what);
    };
    refusedPass(pass(MTLLoadActionLoad, MTLStoreActionMultisampleResolve, resolved), "dm179 Load of a memoryless colour");
    refusedPass(pass(MTLLoadActionClear, MTLStoreActionStoreAndMultisampleResolve, resolved), "dm179 Store of a memoryless colour");
    auto plain = make(MTLPixelFormatBGRA8Unorm, 4, MTLStorageModePrivate);
    auto memorylessResolve = make(MTLPixelFormatBGRA8Unorm, 1, MTLStorageModeMemoryless);
    auto* intoMemoryless = pass(MTLLoadActionClear, MTLStoreActionMultisampleResolve, memorylessResolve);
    intoMemoryless.colorAttachments[0].texture = plain;
    refusedPass(intoMemoryless, "dm179 resolve into a memoryless texture");
    {
        auto buffer = [device newBufferWithLength:64 * 64 * 4 options:shared];
        auto commands = [queue commandBuffer];
        auto blit = [commands blitCommandEncoder];
        [blit copyFromTexture:memorylessResolve sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(4, 4, 1) toBuffer:buffer destinationOffset:0 destinationBytesPerRow:256
      destinationBytesPerImage:1024];
        [blit endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        require(commands.status == MTLCommandBufferStatusError, "dm179 blit from a memoryless texture");
    }
    require([memorylessResolve newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm_sRGB] == nil,
            "dm179 view of a memoryless texture");
    puts("dm-179: Load, Store, resolve into, blit from and a view of a memoryless texture are refused");
}
