/* SPDX-License-Identifier: MIT */
// dm-264: a library built with debug information gives its pipelines (W-574). An application's library that ships with its
// symbols had none: every function was refused at "llvm.dbg.cu", the application went on with no pipeline, and each command
// buffer that set it failed (the log of a DaVinci Resolve whose timeline was black). The libraries are
// tools/testdata/corpus.metal as Xcode's "Yes" (variables) and "Yes, include source code" (lines) build it. That the
// shaders are those of the library without debug information is test-corpus.py's to say.

static void dm264(id<MTLDevice> device, char** argv)
{
    auto* folder = [@(argv[0]) stringByDeletingLastPathComponent];   // test-bundle-host.sh builds them beside the host
    auto queue = [device newCommandQueue];
    for (NSString* name : {@"corpus", @"corpus-variables", @"corpus-lines"}) {
        const auto check = [&](bool good, NSError* error, const char* what) {
            require(good, [NSString stringWithFormat:@"dm264 %@: %s: %@", name, what, error.localizedDescription].UTF8String);
        };
        NSError* error = nil;
        auto* url = [NSURL fileURLWithPath:[folder stringByAppendingPathComponent:[name stringByAppendingPathExtension:@"metallib"]]];
        auto library = [device newLibraryWithURL:url error:&error];
        check(library, error, "library");

        MTLComputePipelineReflection* arguments = nil;
        id<MTLComputePipelineState> kernel = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"corpus_kernel"]
            options:MTLPipelineOptionArgumentInfo | MTLPipelineOptionBufferTypeInfo reflection:&arguments error:&error];
        check(kernel, error, "compute pipeline");
        check([arguments.bindings.firstObject.name isEqualToString:@"data"], nil, "compute reflection");

        auto* drawn = [MTLRenderPipelineDescriptor new];
        drawn.vertexFunction = [library newFunctionWithName:@"corpus_vertex"];
        drawn.fragmentFunction = [library newFunctionWithName:@"constant_fragment" constantValues:[MTLFunctionConstantValues new] error:&error];
        check(drawn.vertexFunction && drawn.fragmentFunction, error, "render functions");
        drawn.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        id<MTLRenderPipelineState> render = [device newRenderPipelineStateWithDescriptor:drawn error:&error];
        check(render, error, "render pipeline");

        auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:16 height:16 mipmapped:NO];
        desc.usage = MTLTextureUsageRenderTarget;
        desc.storageMode = MTLStorageModePrivate;
        auto data = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
        auto commands = [queue commandBuffer];
        auto compute = [commands computeCommandEncoder];
        [compute setComputePipelineState:kernel];
        [compute setBuffer:data offset:0 atIndex:0];
        [compute dispatchThreads:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
        [compute endEncoding];
        auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = [device newTextureWithDescriptor:desc];
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        auto draw = [commands renderCommandEncoderWithDescriptor:pass];
        [draw setRenderPipelineState:render];
        [draw setVertexBuffer:data offset:0 atIndex:0];
        [draw setFragmentBuffer:data offset:0 atIndex:0];
        [draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [draw endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        check(commands.status == MTLCommandBufferStatusCompleted, commands.error, "command buffer");
    }
    puts("PASS dm264: a library built with debug information gives its pipelines and draws");
}
