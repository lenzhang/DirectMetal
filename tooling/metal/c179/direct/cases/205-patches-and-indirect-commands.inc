/* SPDX-License-Identifier: MIT */
// dm-205: patch draws in a render pass that runs an indirect command buffer (dm-195 and dm-203 have each alone). The
// second part of a split pass draws its patches with the factors, the indices, the pipeline and the vertex buffers the
// encoder bound before the split, and finds its textures by ID in a table of its own part; a filtered depth resolve
// (dm-192) follows the whole pass once. A pass with patch draws runs in system memory. An indirect command buffer has no
// patch commands: the device makes none that names them (so a shader's draw_patches sets the fault that dm-203
// reports), and commands that inherit a patch pipeline fail their command buffer.

static void dm205(id<MTLDevice> device, char** argv)
{
    using namespace dm195Fixture;
    auto shaders = library(device, argv[2]);
    auto queue = [device newCommandQueue];
    NSError* error = nil;
    auto encoders = [device newLibraryWithSource:@(dm203Fixture::source) options:nil error:&error];
    require(encoders, error.localizedDescription.UTF8String ?: "dm205 shaders");

    const auto commandsOf = [&](NSUInteger types, bool inherit) {
        auto* desc = [MTLIndirectCommandBufferDescriptor new];
        desc.commandTypes = MTLIndirectCommandType(types);
        desc.inheritPipelineState = inherit;
        desc.inheritBuffers = NO;
        desc.maxVertexBufferBindCount = desc.maxFragmentBufferBindCount = 1;
        return [device newIndirectCommandBufferWithDescriptor:desc maxCommandCount:2 options:shared];
    };
    for (const auto types : {NSUInteger(MTLIndirectCommandTypeDrawPatches), NSUInteger(MTLIndirectCommandTypeDrawIndexedPatches),
                             NSUInteger(MTLIndirectCommandTypeDraw | MTLIndirectCommandTypeDrawPatches)})
        require(!commandsOf(types, false), "dm205 no indirect command buffer with patch commands");
    const auto pipeline = [&](id<MTLFunction> vertex, id<MTLFunction> fragment, bool patch) {
        auto* desc = [MTLRenderPipelineDescriptor new];
        desc.vertexFunction = vertex;
        desc.fragmentFunction = fragment;
        desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        desc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        desc.rasterSampleCount = 4;
        desc.supportIndirectCommandBuffers = YES;
        if (patch) {
            auto* layout = [MTLVertexDescriptor new];
            layout.attributes[0].format = MTLVertexFormatFloat4;
            layout.attributes[3].format = MTLVertexFormatFloat2;
            layout.attributes[3].offset = 16;
            layout.layouts[0].stride = sizeof(Vertex);
            layout.layouts[0].stepFunction = MTLVertexStepFunctionPerPatchControlPoint;
            layout.attributes[1].format = MTLVertexFormatFloat2;
            layout.attributes[1].bufferIndex = 1;
            layout.layouts[1].stride = 8;
            layout.layouts[1].stepFunction = MTLVertexStepFunctionPerPatch;
            desc.vertexDescriptor = layout;
            desc.tessellationFactorStepFunction = MTLTessellationFactorStepFunctionPerPatchAndPerInstance;
            desc.tessellationControlPointIndexType = MTLTessellationControlPointIndexTypeUInt16;
            desc.tessellationFactorScaleEnabled = YES;
        }
        auto state = [device newRenderPipelineStateWithDescriptor:desc error:&error];
        require(state, error.localizedDescription.UTF8String ?: "dm205 pipeline");
        return state;
    };
    auto patchState = pipeline([shaders newFunctionWithName:@"patch_handles_vs"], [shaders newFunctionWithName:@"indirect_fs"], true);
    auto drawState = pipeline([encoders newFunctionWithName:@"drawVertex"], [encoders newFunctionWithName:@"drawColor"], false);
    auto encodeState = pipeline([encoders newFunctionWithName:@"encodeInVertex"], [encoders newFunctionWithName:@"nothing"], false);

    const auto texture = [&](MTLPixelFormat format, NSUInteger samples, MTLStorageMode mode) {
        auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:64 height:64 mipmapped:NO];
        desc.textureType = samples > 1 ? MTLTextureType2DMultisample : MTLTextureType2D;
        desc.sampleCount = samples;
        desc.storageMode = mode;
        desc.usage = MTLTextureUsageRenderTarget;
        return [device newTextureWithDescriptor:desc];
    };
    auto color = texture(MTLPixelFormatBGRA8Unorm, 4, MTLStorageModePrivate);
    auto depth = texture(MTLPixelFormatDepth32Float, 4, MTLStorageModeMemoryless);
    auto resolved = texture(MTLPixelFormatDepth32Float, 1, MTLStorageModePrivate);
    const auto makePass = [&](MTLMultisampleDepthResolveFilter filter) {
        auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = color;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.depthAttachment.texture = depth;
        pass.depthAttachment.resolveTexture = resolved;
        pass.depthAttachment.loadAction = MTLLoadActionClear;
        pass.depthAttachment.storeAction = MTLStoreActionMultisampleResolve;
        pass.depthAttachment.depthResolveFilter = filter;
        return pass;
    };
    std::array<uint16_t, 48> factorWords;
    factorWords.fill(0x4400); // 4.0
    auto points = [device newBufferWithLength:64 * sizeof(Vertex) options:shared];
    auto offsets = [device newBufferWithLength:64 * 8 options:shared];
    auto factors = [device newBufferWithBytes:factorWords.data() length:sizeof(factorWords) options:shared];
    const std::array<uint32_t, 4> patchWords{3, 2, 1, 0};
    auto patchIndices = [device newBufferWithBytes:patchWords.data() length:sizeof(patchWords) options:shared];
    auto controlIndices = [device newBufferWithLength:64 options:shared];
    auto other = [device newBufferWithLength:4096 options:shared];
    // The patches read a texture and a sampler by their IDs in both functions.
    auto* imageSpec = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:16 mipmapped:NO];
    auto image = [device newTextureWithDescriptor:imageSpec];
    auto* samplerSpec = [MTLSamplerDescriptor new];
    samplerSpec.supportArgumentBuffers = YES;
    auto sampler = [device newSamplerStateWithDescriptor:samplerSpec];
    const std::array<uint64_t, 3> named{image.gpuResourceID._impl, sampler.gpuResourceID._impl, 0x3f800000};
    auto handles = [device newBufferWithBytes:named.data() length:sizeof(named) options:shared];

    auto icb = commandsOf(MTLIndirectCommandTypeDraw, false);
    require(icb, "dm205 indirect command buffer");
    for (NSUInteger i = 0; i < 2; ++i) {
        auto command = [icb indirectRenderCommandAtIndex:i];
        [command setRenderPipelineState:drawState];
        [command setVertexBuffer:other offset:0 atIndex:0];
        [command setFragmentBuffer:other offset:0 atIndex:0];
        [command drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 * (i + 1) instanceCount:1 baseInstance:0];
    }
    auto encoder = [[encoders newFunctionWithName:@"encodeInVertex"] newArgumentEncoderWithBufferIndex:0];
    auto arguments = [device newBufferWithLength:encoder.encodedLength options:shared];
    [encoder setArgumentBuffer:arguments offset:0];
    [encoder setIndirectCommandBuffer:icb atIndex:0];
    [encoder setRenderPipelineState:drawState atIndex:1];

    // The passes of the submissions since START: the mock counts one that ends in a resolve through memory as a copy.
    const auto streams = [](size_t start) {
        const auto records = dm05Fixture::readTrace();
        size_t found = 0;
        for (size_t r = start; r < records.size(); ++r) {
            const auto parent = records[r].payload.parent;
            found += records[r].meta.kind == uint32_t(DMTraceKind::ib) && parent &&
                     records[parent - 1].meta.kind == uint32_t(DMTraceKind::attempt);
        }
        return found;
    };
    const auto Sample0 = MTLMultisampleDepthResolveFilterSample0, Min = MTLMultisampleDepthResolveFilterMin;
    for (const auto filter : {Sample0, Min}) {
        for (const bool splits : {false, true}) {
            const size_t start = dm05Fixture::readTrace().size();
            @autoreleasepool {
                auto commands = [queue commandBuffer];
                auto pass = [commands renderCommandEncoderWithDescriptor:makePass(filter)];
                if (splits) {
                    [pass useResource:icb usage:MTLResourceUsageWrite stages:MTLRenderStageVertex];
                    [pass setRenderPipelineState:encodeState];
                    [pass setVertexBuffer:arguments offset:0 atIndex:0];
                    [pass setVertexBuffer:other offset:0 atIndex:1];
                    [pass drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:2];
                }
                [pass setRenderPipelineState:patchState];
                [pass setVertexBuffer:points offset:0 atIndex:0];
                [pass setVertexBuffer:offsets offset:0 atIndex:1];
                [pass setVertexBuffer:handles offset:0 atIndex:4];
                [pass setFragmentBuffer:handles offset:0 atIndex:4];
                [pass useResource:image usage:MTLResourceUsageRead stages:MTLRenderStageVertex | MTLRenderStageFragment];
                [pass setTessellationFactorBuffer:factors offset:8 instanceStride:32];
                [pass setTessellationFactorScale:0.5f];
                const auto draw = ^{
                    [pass drawIndexedPatches:4 patchStart:1 patchCount:2 patchIndexBuffer:patchIndices patchIndexBufferOffset:4
                     controlPointIndexBuffer:controlIndices controlPointIndexBufferOffset:2 instanceCount:3 baseInstance:5];
                };
                draw();
                [pass executeCommandsInBuffer:icb withRange:NSMakeRange(0, 2)];
                draw();
                [pass endEncoding];
                finish(commands);
            }
            auto seen = draws(start);
            const size_t passes = streams(start);
            const size_t resolves = filter == Min;
            std::printf("dm205 filter=%lu splits=%d passes=%zu draws=", (unsigned long)filter, splits, passes);
            for (const auto& packet : seen)
                std::printf(" %s%u", patches(packet) ? "p" : "", packet.count);
            std::puts("");
            require(passes == 1 + splits + resolves, "dm205 the parts of the pass and one depth resolve");
            if (splits) {
                require(seen.size() > 1 && !patches(seen.front()) && seen.front().count == 2, "dm205 the encoding draw");
                seen.erase(seen.begin());
            }
            require(seen.size() == 4 + resolves, "dm205 every draw runs once");
            require(!patches(seen[1]) && seen[1].count == 3 && !patches(seen[2]) &&
                    seen[2].count == 6, "dm205 the indirect draws between the patches");
            if (resolves)
                require(!patches(seen[4]) && seen[4].count == 3, "dm205 the depth resolve comes last");
            for (const size_t i : {0u, 3u}) {
                const auto& packet = seen[i];
                require(patches(packet) && packet.count == 2 && packet.instances == 3 && packet.first == 1 &&
                        packet.baseInstance == 5, "dm205 the patch draws around them");
                require(hullReads(packet, {factors.gpuAddress + 8, patchIndices.gpuAddress + 4, controlIndices.gpuAddress},
                                  {0, 32, std::bit_cast<uint32_t>(0.5f), 0, 1, 2}), "dm205 factors, indices and scale on both sides");
                require(packet.domain.size() > 4 && (packet.domain[0] | uint64_t(packet.domain[1]) << 32) == points.gpuAddress,
                        "dm205 the encoder's vertex buffer on both sides");
                for (const uint32_t table : {4u * GFX_ID_SLOT, 4u * GFX_ID_SLOT + 4})
                    require(packet.domain.size() > table + 2 && (packet.domain[table] | packet.domain[table + 1]) &&
                            packet.domain[table + 2] >= 32 /* two rows */, "dm205 the tables of IDs on both sides");
                require(packet.regs.at(__PC_TESS_BASE<A8XX>({}).reg) == seen[0].regs.at(__PC_TESS_BASE<A8XX>({}).reg) &&
                        packet.regs.at(REG_A6XX_SP_DS_BASE) == seen[0].regs.at(REG_A6XX_SP_DS_BASE), "dm205 the patch pipeline is back");
            }
        }
    }

    // A pipeline of the wrong kind for the commands.
    auto inheriting = commandsOf(MTLIndirectCommandTypeDraw, true);
    [[inheriting indirectRenderCommandAtIndex:0] drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3
                                                  instanceCount:1 baseInstance:0];
    for (const bool wrong : {true, false}) {
        auto commands = [queue commandBuffer];
        auto pass = [commands renderCommandEncoderWithDescriptor:makePass(Sample0)];
        [pass setRenderPipelineState:wrong ? patchState : drawState];
        [pass executeCommandsInBuffer:inheriting withRange:NSMakeRange(0, 1)];
        [pass endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        require(wrong ? commands.status == MTLCommandBufferStatusError &&
                            [commands.error.localizedDescription containsString:@"draws patches only"]
                      : commands.status == MTLCommandBufferStatusCompleted,
                "dm205 an inherited patch pipeline fails its command buffer alone");
    }
    std::puts("dm-205: patch draws around indirect commands, over a split and a depth resolve; no patch commands");
}
