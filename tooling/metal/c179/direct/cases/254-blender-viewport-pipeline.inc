/* SPDX-License-Identifier: MIT */
// dm-254: Blender 4.2-5.3 Metal viewport multi-pass regression test.
// Exercises Blender's offscreen Workbench / EEVEE-Next / Overlay-Next viewport pipeline pattern:
//  - MTLDevice Metal 3 / Apple7 / ReadWriteTextureTier2 / ArgumentBuffersTier2 capability gates
//  - Offscreen RGBA16Float color + Depth32Float_Stencil8 depth/stencil prepass & shading pass
//  - Signed pulled vertex attribute (MTLVertexFormatInt vclass at byte 12) + stray unused vertex
//    buffer layout stride + pipeline reflection (MTLPipelineOptionBufferTypeInfo)
//  - Fragment & Vertex 32-bit R32Uint storage-image atomics on textures allocated with
//    MTLTextureUsageShaderRead | MTLTextureUsageShaderAtomic (without ShaderWrite)
//  - Same-pass vertex buffer & offset rebind, indirect indexed draw with non-zero baseInstance
//    reading [[base_instance]], and LineStrip overlay polyline draw
//  - Composite pass sampling RGBA16Float color + Depth32Float_Stencil8 depth + R32Uint atomic ID
//    into the final BGRA8Unorm viewport texture, followed by a blit readback copy.

namespace dm254Fixture {

struct BlenderVertex {
    float pos[3];
    int32_t vclass;
};
static_assert(sizeof(BlenderVertex) == 16);

NSString* const kBlenderViewportSource = @R"msl(
    #include <metal_stdlib>
    using namespace metal;

    struct BlenderVertIn {
        float3 pos [[attribute(0)]];
        int vclass [[attribute(1)]];
    };

    struct ViewportUniforms {
        float4x4 viewProj;
        uint objectBias;
        uint pad[3];
    };

    struct BlenderVarying {
        float4 position [[position]];
        float3 worldPos;
        uint objectId [[flat]];
    };

    vertex BlenderVarying blender_prepass_vs(
        BlenderVertIn in [[stage_in]],
        constant ViewportUniforms& u [[buffer(1)]],
        texture2d<uint, access::read_write> vertExtent [[texture(0)]],
        uint vid [[vertex_id]],
        uint baseInst [[base_instance]],
        uint iid [[instance_id]])
    {
        BlenderVarying out;
        out.position = u.viewProj * float4(in.pos, 1.0f);
        out.worldPos = in.pos;
        const uint oid = uint(max(in.vclass, 0)) + u.objectBias + baseInst + iid;
        out.objectId = oid;
        vertExtent.atomic_fetch_max(uint2(vid & 3u, 0u), oid);
        return out;
    }

    fragment float4 blender_eevee_fs(
        BlenderVarying in [[stage_in]],
        texture2d<uint, access::read_write> cryptomatteId [[texture(0)]],
        texture2d<int, access::read_write> depthMin [[texture(1)]])
    {
        const uint2 px = uint2(in.position.xy);
        cryptomatteId.atomic_fetch_add(px, 1u);
        cryptomatteId.atomic_exchange(uint2(px.x & 15u, px.y & 15u), in.objectId);
        const int quantizedZ = int(clamp(in.position.z, 0.0f, 1.0f) * 65535.0f);
        depthMin.atomic_fetch_min(uint2(px.x & 15u, px.y & 15u), quantizedZ);
        return float4(abs(in.worldPos) * 0.5f + 0.25f, 1.0f);
    }

    struct OverlayOut {
        float4 position [[position]];
        float4 color;
    };

    vertex OverlayOut blender_overlay_polyline_vs(
        BlenderVertIn in [[stage_in]],
        constant float4& lineColor [[buffer(1)]])
    {
        OverlayOut out;
        out.position = float4(in.pos.xy, 0.1f, 1.0f);
        out.color = (in.vclass < 0) ? lineColor : float4(lineColor.bgr, 1.0f);
        return out;
    }

    fragment float4 blender_overlay_polyline_fs(OverlayOut in [[stage_in]])
    {
        return in.color;
    }

    struct CompositeOut {
        float4 position [[position]];
        float2 uv;
    };

    vertex CompositeOut blender_fullscreen_vs(uint vid [[vertex_id]])
    {
        const float2 xy = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
        CompositeOut out;
        out.position = float4(xy, 0.0f, 1.0f);
        out.uv = xy * 0.5f + 0.5f;
        return out;
    }

    fragment float4 blender_composite_fs(
        CompositeOut in [[stage_in]],
        texture2d<float> hdrColor [[texture(0)]],
        depth2d<float> sceneDepth [[texture(1)]],
        texture2d<uint> objectIds [[texture(2)]],
        sampler linearSampler [[sampler(0)]])
    {
        const uint2 px = uint2(in.position.xy);
        const float4 hdr = hdrColor.sample(linearSampler, in.uv);
        const float d = sceneDepth.read(px);
        const uint oid = objectIds.read(uint2(px.x & 15u, px.y & 15u)).r;
        const float highlight = (oid > 0u && d < 1.0f) ? 0.1f : 0.0f;
        return float4(saturate(hdr.rgb + highlight), 1.0f);
    }
)msl";

} // namespace dm254Fixture

static void dm254(id<MTLDevice> device, char**)
{
    using namespace dm254Fixture;

    // 1. Capability gates Blender's MTLBackend::capabilities_init checks.
    require([device supportsFamily:MTLGPUFamilyApple7] &&
            [device supportsFamily:MTLGPUFamilyMetal3] &&
            device.readWriteTextureSupport == MTLReadWriteTextureTier2 &&
            device.argumentBuffersSupport == MTLArgumentBuffersTier2 &&
            device.supports32BitMSAA &&
            device.supportsFunctionPointersFromRender,
            "dm254 Blender Metal capability baseline");

    NSError* error = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:kBlenderViewportSource options:nil error:&error];
    require(lib != nil, error.localizedDescription.UTF8String ?: "dm254 compile Blender viewport library");

    // 2. Vertex descriptor with signed Int attribute + stray unused buffer layout slot [2] (stride 32).
    auto* vdesc = [MTLVertexDescriptor vertexDescriptor];
    vdesc.attributes[0].format = MTLVertexFormatFloat3;
    vdesc.attributes[0].offset = 0;
    vdesc.attributes[0].bufferIndex = 0;
    vdesc.attributes[1].format = MTLVertexFormatInt;
    vdesc.attributes[1].offset = 12;
    vdesc.attributes[1].bufferIndex = 0;
    vdesc.layouts[0].stride = sizeof(BlenderVertex);
    vdesc.layouts[0].stepFunction = MTLVertexStepFunctionPerVertex;
    vdesc.layouts[2].stride = 32; // stray unused layout slot Blender leaves populated
    vdesc.layouts[2].stepFunction = MTLVertexStepFunctionPerVertex;

    auto* meshDesc = [MTLRenderPipelineDescriptor new];
    meshDesc.label = @"BlenderEEVEEViewportMesh";
    meshDesc.vertexFunction = [lib newFunctionWithName:@"blender_prepass_vs"];
    meshDesc.fragmentFunction = [lib newFunctionWithName:@"blender_eevee_fs"];
    meshDesc.vertexDescriptor = vdesc;
    meshDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
    meshDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
    meshDesc.stencilAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;

    MTLAutoreleasedRenderPipelineReflection reflection = nil;
    const MTLPipelineOption reflectOpts = MTLPipelineOptionArgumentInfo | MTLPipelineOptionBufferTypeInfo;
    id<MTLRenderPipelineState> meshPSO = [device newRenderPipelineStateWithDescriptor:meshDesc
                                                                              options:reflectOpts
                                                                           reflection:&reflection
                                                                                error:&error];
    require(meshPSO != nil, error.localizedDescription.UTF8String ?: "dm254 create Blender EEVEE mesh PSO");
    require(reflection != nil && reflection.vertexBindings.count >= 2 && reflection.fragmentBindings.count >= 2,
            "dm254 Blender EEVEE mesh PSO reflection");

    auto* lineDesc = [MTLRenderPipelineDescriptor new];
    lineDesc.label = @"BlenderOverlayPolyline";
    lineDesc.vertexFunction = [lib newFunctionWithName:@"blender_overlay_polyline_vs"];
    lineDesc.fragmentFunction = [lib newFunctionWithName:@"blender_overlay_polyline_fs"];
    lineDesc.vertexDescriptor = vdesc;
    lineDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
    lineDesc.colorAttachments[0].blendingEnabled = YES;
    lineDesc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    lineDesc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    lineDesc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
    lineDesc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    lineDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
    lineDesc.stencilAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
    MTLAutoreleasedRenderPipelineReflection lineRefl = nil;
    id<MTLRenderPipelineState> linePSO = [device newRenderPipelineStateWithDescriptor:lineDesc
                                                                              options:reflectOpts
                                                                           reflection:&lineRefl
                                                                                error:&error];
    require(linePSO != nil && lineRefl != nil,
            error.localizedDescription.UTF8String ?: "dm254 create Blender polyline PSO");

    auto* compDesc = [MTLRenderPipelineDescriptor new];
    compDesc.label = @"BlenderViewportComposite";
    compDesc.vertexFunction = [lib newFunctionWithName:@"blender_fullscreen_vs"];
    compDesc.fragmentFunction = [lib newFunctionWithName:@"blender_composite_fs"];
    compDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    id<MTLRenderPipelineState> compPSO = [device newRenderPipelineStateWithDescriptor:compDesc error:&error];
    require(compPSO != nil, error.localizedDescription.UTF8String ?: "dm254 create Blender composite PSO");

    auto* dsDesc = [MTLDepthStencilDescriptor new];
    dsDesc.depthCompareFunction = MTLCompareFunctionLessEqual;
    dsDesc.depthWriteEnabled = YES;
    dsDesc.frontFaceStencil.stencilCompareFunction = MTLCompareFunctionAlways;
    dsDesc.frontFaceStencil.depthStencilPassOperation = MTLStencilOperationReplace;
    dsDesc.backFaceStencil = dsDesc.frontFaceStencil;
    id<MTLDepthStencilState> depthWriteState = [device newDepthStencilStateWithDescriptor:dsDesc];
    require(depthWriteState != nil, "dm254 create depth-stencil state");

    // 3. Allocate offscreen viewport targets + atomic storage textures (ShaderRead | ShaderAtomic only!).
    constexpr NSUInteger W = 64, H = 64;
    auto* hdrTexDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                          width:W height:H mipmapped:NO];
    hdrTexDesc.storageMode = MTLStorageModePrivate;
    hdrTexDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> hdrColor = [device newTextureWithDescriptor:hdrTexDesc];

    auto* dsTexDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float_Stencil8
                                                                         width:W height:H mipmapped:NO];
    dsTexDesc.storageMode = MTLStorageModePrivate;
    dsTexDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> depthStencil = [device newTextureWithDescriptor:dsTexDesc];

    auto* atomicUintDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                              width:W height:H mipmapped:NO];
    atomicUintDesc.storageMode = MTLStorageModePrivate;
    atomicUintDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderAtomic;
    id<MTLTexture> cryptomatteId = [device newTextureWithDescriptor:atomicUintDesc];
    id<MTLTexture> vertExtent = [device newTextureWithDescriptor:atomicUintDesc];

    auto* atomicSintDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Sint
                                                                              width:16 height:16 mipmapped:NO];
    atomicSintDesc.storageMode = MTLStorageModePrivate;
    atomicSintDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderAtomic;
    id<MTLTexture> depthMin = [device newTextureWithDescriptor:atomicSintDesc];

    auto* finalDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                         width:W height:H mipmapped:NO];
    finalDesc.storageMode = MTLStorageModePrivate;
    finalDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> finalViewport = [device newTextureWithDescriptor:finalDesc];
    require(hdrColor && depthStencil && cryptomatteId && vertExtent && depthMin && finalViewport,
            "dm254 allocate Blender viewport textures");

    // 4. Geometry buffers: two mesh slices in one VBO (rebound via setVertexBufferOffset:) + polyline VBO + indirect args.
    const std::array<BlenderVertex, 8> meshVerts{{
        // Slice 0 (offset 0)
        {{-0.8f, -0.8f, 0.5f}, 1}, {{ 0.8f, -0.8f, 0.5f}, 1},
        {{-0.8f,  0.8f, 0.5f}, 2}, {{ 0.8f,  0.8f, 0.5f}, 2},
        // Slice 1 (offset 64)
        {{-0.4f, -0.4f, 0.3f}, -7}, {{ 0.4f, -0.4f, 0.3f}, 3},
        {{-0.4f,  0.4f, 0.3f},  4}, {{ 0.4f,  0.4f, 0.3f}, 4},
    }};
    const std::array<uint16_t, 6> quadIndices{0, 1, 2, 2, 1, 3};
    const std::array<BlenderVertex, 4> lineVerts{{
        {{-0.9f, -0.9f, 0.1f}, -1}, {{0.9f, -0.9f, 0.1f}, -1},
        {{ 0.9f,  0.9f, 0.1f},  2}, {{-0.9f, 0.9f, 0.1f},  2},
    }};
    id<MTLBuffer> vbo = [device newBufferWithBytes:meshVerts.data()
                                            length:sizeof(meshVerts)
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> ibo = [device newBufferWithBytes:quadIndices.data()
                                            length:sizeof(quadIndices)
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> lineVbo = [device newBufferWithBytes:lineVerts.data()
                                                length:sizeof(lineVerts)
                                               options:MTLResourceStorageModeShared];

    MTLDrawIndexedPrimitivesIndirectArguments indirectArgs{
        .indexCount = 6,
        .instanceCount = 2,
        .indexStart = 0,
        .baseVertex = 0,
        .baseInstance = 5, // non-zero baseInstance read via [[base_instance]]
    };
    id<MTLBuffer> indirectBuf = [device newBufferWithBytes:&indirectArgs
                                                    length:sizeof(indirectArgs)
                                                   options:MTLResourceStorageModeShared];
    id<MTLBuffer> readbackBuf = [device newBufferWithLength:W * H * 4
                                                    options:MTLResourceStorageModeShared];

    struct {
        float m[16];
        uint32_t objectBias;
        uint32_t pad[3];
    } uniforms = {
        .m = {1, 0, 0, 0,  0, 1, 0, 0,  0, 0, 1, 0,  0, 0, 0, 1},
        .objectBias = 10,
    };

    auto* sampDesc = [MTLSamplerDescriptor new];
    sampDesc.minFilter = MTLSamplerMinMagFilterLinear;
    sampDesc.magFilter = MTLSamplerMinMagFilterLinear;
    id<MTLSamplerState> linearSampler = [device newSamplerStateWithDescriptor:sampDesc];

    const auto statsBefore = readStats();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLCommandBuffer> cmd = [queue commandBuffer];

    // Pass 1: Offscreen RGBA16Float + Depth32Float_Stencil8 + VS/FS storage-image atomics + VBO rebinds + indirect + polyline.
    {
        auto* pass1 = [MTLRenderPassDescriptor renderPassDescriptor];
        pass1.colorAttachments[0].texture = hdrColor;
        pass1.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass1.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass1.colorAttachments[0].clearColor = MTLClearColorMake(0.12, 0.12, 0.14, 1.0);
        pass1.depthAttachment.texture = depthStencil;
        pass1.depthAttachment.loadAction = MTLLoadActionClear;
        pass1.depthAttachment.storeAction = MTLStoreActionStore;
        pass1.depthAttachment.clearDepth = 1.0;
        pass1.stencilAttachment.texture = depthStencil;
        pass1.stencilAttachment.loadAction = MTLLoadActionClear;
        pass1.stencilAttachment.storeAction = MTLStoreActionStore;
        pass1.stencilAttachment.clearStencil = 0;

        id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:pass1];
        [enc setViewport:(MTLViewport){0.0, 0.0, double(W), double(H), 0.0, 1.0}];
        [enc setDepthStencilState:depthWriteState];
        [enc setStencilReferenceValue:1];
        [enc setRenderPipelineState:meshPSO];
        [enc setVertexBuffer:vbo offset:0 atIndex:0];
        [enc setVertexBytes:&uniforms length:sizeof(uniforms) atIndex:1];
        [enc setVertexTexture:vertExtent atIndex:0];
        [enc setFragmentTexture:cryptomatteId atIndex:0];
        [enc setFragmentTexture:depthMin atIndex:1];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                        indexCount:6
                         indexType:MTLIndexTypeUInt16
                       indexBuffer:ibo
                 indexBufferOffset:0];

        // Same-pass offset rebind + indirect indexed draw with baseInstance = 5.
        [enc setVertexBufferOffset:4 * sizeof(BlenderVertex) atIndex:0];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                         indexType:MTLIndexTypeUInt16
                       indexBuffer:ibo
                 indexBufferOffset:0
                    indirectBuffer:indirectBuf
              indirectBufferOffset:0];

        // Same-pass VBO rebind to overlay polyline VBO + LineStrip draw.
        const float lineColor[4] = {1.0f, 0.6f, 0.1f, 0.85f};
        [enc setRenderPipelineState:linePSO];
        [enc setVertexBuffer:lineVbo offset:0 atIndex:0];
        [enc setVertexBytes:lineColor length:sizeof(lineColor) atIndex:1];
        [enc drawPrimitives:MTLPrimitiveTypeLineStrip vertexStart:0 vertexCount:4];
        [enc endEncoding];
    }

    // Pass 2: Composite HDR color + sampled D32S8 depth + atomic ID texture into final BGRA8Unorm viewport.
    {
        auto* pass2 = [MTLRenderPassDescriptor renderPassDescriptor];
        pass2.colorAttachments[0].texture = finalViewport;
        pass2.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        pass2.colorAttachments[0].storeAction = MTLStoreActionStore;

        id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:pass2];
        [enc setRenderPipelineState:compPSO];
        [enc setFragmentTexture:hdrColor atIndex:0];
        [enc setFragmentTexture:depthStencil atIndex:1];
        [enc setFragmentTexture:cryptomatteId atIndex:2];
        [enc setFragmentSamplerState:linearSampler atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
    }

    // Readback blit of final viewport texture.
    {
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        [blit copyFromTexture:finalViewport
                  sourceSlice:0
                  sourceLevel:0
                 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(W, H, 1)
                     toBuffer:readbackBuf
            destinationOffset:0
       destinationBytesPerRow:W * 4
     destinationBytesPerImage:W * H * 4];
        [blit endEncoding];
    }

    [cmd commit];
    [cmd waitUntilCompleted];
    require(cmd.status == MTLCommandBufferStatusCompleted && cmd.error == nil,
            cmd.error.localizedDescription.UTF8String ?: "dm254 Blender viewport command buffer completed");
    const auto statsAfter = readStats();
    require(statsAfter.renders >= statsBefore.renders + 2 && statsAfter.draws >= statsBefore.draws + 4,
            "dm254 Blender viewport executed both render passes and all four draws");
    puts("dm-254-blender-viewport-pipeline: RGBA16F+D32S8, VS/FS R32Uint/R32Sint atomics, VBO rebind, indirect baseInstance, polyline, composite");
}
