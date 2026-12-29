/* SPDX-License-Identifier: MIT */
// dm-251: mesh draws (DirectMesh.inc). The host runs no shader, so the completion callback does on the CPU what the object
// function, the two passes between the stages and the mesh function do to the work buffer of a draw. The vertices that the
// render job then draws, the job count and the order of the kernels show the rest: exact and scanned draws, direct and
// indirect, an own viewport count, a barrier that splits the pass, a records pool that runs out, and what is refused.

namespace dm251Fixture {

using Words = std::span<uint32_t>;

// What the mesh function of kSource writes for one threadgroup: two triangles.
constexpr uint32_t kGroupVertices = 6;

struct Model {
    std::string order;             // o: objects, a: object arguments, s: scan, m: meshes
    std::vector<uint32_t> meshes;  // the threadgroups of each mesh dispatch
    std::array<uint32_t, 3> grid{2, 1, 1};   // what every object threadgroup asks for
    std::vector<uint32_t> numbers;           // of the draws, in the order of their scans
    std::map<uint32_t, uint32_t> objectCursors; // written object slots per draw across multi-region splits
} model;

Words words(const detail::MockDispatch& dispatch, unsigned slot)
{
    const auto bytes = dispatch.arguments[slot].bytes;
    return {reinterpret_cast<uint32_t*>(bytes.data()), bytes.size() / 4};
}

void complete(const detail::MockDispatch& dispatch)
{
    if (dispatch.blit)
        return;
    const auto groups = [](const auto& size) { return size[0] * size[1] * size[2]; };
    if (!dispatch.arguments[30].bytes.empty()) {
        auto work = words(dispatch, 30), records = words(dispatch, 29);
        if (!work[1]) {   // object stage (work[1] == meshGroups is 0 until the scan runs)
            model.order += 'o';
            auto slots = work[17] ? records.subspan(work[17] - 1) : work.subspan(22);
            auto& cursor = model.objectCursors[work[14]];
            for (uint32_t i = 0; i < groups(dispatch.groups); ++i)
                std::ranges::copy(model.grid, slots.begin() + (cursor++) * work[10]);
        } else {
            model.order += 'm';
            model.meshes.push_back(groups(dispatch.groups));
            require(model.meshes.back() == work[1], "dm251 the mesh dispatch covers the draw's threadgroups");
            require(size_t(work[2]) + size_t(work[1]) * work[11] <= records.size(), "dm251 the records hold the draw's threadgroups");
        }
        return;
    }
    if (dispatch.arguments[1].bytes.empty() || dispatch.arguments[2].bytes.empty())
        return;
    auto work = words(dispatch, 0), status = words(dispatch, 1), arguments = words(dispatch, 2), pool = words(dispatch, 3);
    const auto reserve = [&](uint32_t count) -> std::optional<uint32_t> {
        const uint32_t first = status[3];
        status[3] += count;
        if (status[3] <= work[13])
            return first;
        status[0] |= 1u << 5;
        status[4] = work[14];
        return std::nullopt;
    };
    if (dispatch.local[0] == 1) {
        require(work[21], "dm251 a pass for an object grid in a buffer");
        model.order += 'a';
        const uint32_t* grid = &arguments[work[21] - 1];
        work[0] = groups(grid);
        const auto first = reserve(work[0] * (work[10] + 1) + 1);
        require(first.has_value(), "dm251 the pool holds the slots");
        work[17] = *first + 1;
        std::copy_n(grid, 3, work.begin() + 18);
        return;
    }
    model.order += 's';
    model.numbers.push_back(work[14]);
    auto slots = work[17] ? pool.subspan(work[17] - 1) : work.subspan(22);
    if (work[16])
        std::copy_n(&arguments[work[16] - 1], 3, slots.begin());
    uint32_t total = 0;
    for (uint32_t i = 0; i < work[0]; ++i)
        total += groups(&slots[i * work[10]]);
    const auto first = reserve(total * work[11]);
    if (!first) {
        status[6] = total;
        total = 0;
    }
    work[1] = total;
    work[2] = first.value_or(0);
    const uint32_t launch[] = {std::min(total, work[15]), (total + work[15] - 1) / work[15], 1, total * work[12], 1, 0, 0};
    std::ranges::copy(launch, work.begin() + 3);
}

NSString* const kSource = @R"msl(
    #include <metal_stdlib>
    using namespace metal;
    struct Payload { float4 origin[4]; };
    struct V { float4 position [[position]]; float2 uv; };
    struct P { float4 color [[flat]]; uint port [[viewport_array_index]]; };
    using Quad = mesh<V, P, 4, 2, topology::triangle>;
    [[object, max_total_threads_per_threadgroup(4)]]
    void quads_object(object_data Payload& out [[payload]], mesh_grid_properties grid, constant float4* origins [[buffer(0)]],
                      uint lane [[thread_index_in_threadgroup]]) {
        out.origin[lane & 3] = origins[lane & 3];
        if (lane == 0)
            grid.set_threadgroups_per_grid(uint3(2, 1, 1));
    }
    static void fill(Quad out, float4 origin) {
        for (uint i = 0; i < 4; ++i)
            out.set_vertex(i, V{origin + float4(i & 1, i >> 1, 0, 0), float2(i & 1, i >> 1)});
        for (uint i = 0; i < 6; ++i)
            out.set_index(i, uchar(i < 3 ? i : 6 - i));
        out.set_primitive(0, P{float4(1, 0, 0, 1), 0});
        out.set_primitive(1, P{float4(0, 1, 0, 1), 1});
        out.set_primitive_count(2);
    }
    [[mesh, max_total_threads_per_threadgroup(2)]]
    void quads_mesh(Quad out, const object_data Payload& in [[payload]], constant uint& first [[buffer(2)]],
                    uint3 group [[threadgroup_position_in_grid]]) {
        fill(out, in.origin[(group.x + first) & 3]);
    }
    [[mesh, max_total_threads_per_threadgroup(2)]]
    void alone_mesh(Quad out, constant float4* origins [[buffer(0)]], uint3 group [[threadgroup_position_in_grid]]) {
        fill(out, origins[group.x & 3]);
    }
    [[mesh]] void taken_mesh(Quad out, constant float4* origins [[buffer(30)]]) { fill(out, origins[0]); }
    struct In { V v; P p; };
    fragment float4 color(In in [[stage_in]]) { return in.p.color + in.v.uv.xyxy; }
    vertex float4 plain(uint id [[vertex_id]], constant float4* origins [[buffer(30)]]) { return origins[id]; }
    fragment float4 white() { return 1; }
)msl";

} // namespace dm251Fixture

static void dm251(id<MTLDevice> device, char**)
{
    using namespace dm251Fixture;
    using Vertices = std::vector<uint32_t>;
    require(((BOOL (*)(id, SEL))objc_msgSend)(device, sel_registerName("supportsMeshShaders")), "dm251 the device has mesh functions");
    NSError* error = nil;
    auto shaders = [device newLibraryWithSource:kSource options:nil error:&error];
    require(shaders != nil, error.localizedDescription.UTF8String ?: "dm251 shaders");
    const auto described = [&](NSString* object, NSString* mesh) {
        auto* desc = [MTLMeshRenderPipelineDescriptor new];
        desc.objectFunction = object ? [shaders newFunctionWithName:object] : nil;
        desc.meshFunction = [shaders newFunctionWithName:mesh];
        desc.fragmentFunction = [shaders newFunctionWithName:@"color"];
        desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        return desc;
    };
    MTLRenderPipelineReflection* reflection = nil;
    const auto pipeline = [&](MTLMeshRenderPipelineDescriptor* desc) {
        error = nil;
        return [device newRenderPipelineStateWithMeshDescriptor:desc options:MTLPipelineOptionArgumentInfo reflection:&reflection
                                                          error:&error];
    };
    auto quads = pipeline(described(@"quads_object", @"quads_mesh"));
    require(quads != nil, error.localizedDescription.UTF8String ?: "dm251 object and mesh pipeline");
    require(quads.maxTotalThreadsPerObjectThreadgroup == 4 && quads.maxTotalThreadsPerMeshThreadgroup == 2 &&
            quads.objectThreadExecutionWidth && quads.meshThreadExecutionWidth &&
            quads.maxTotalThreadgroupsPerMeshGrid == (1u << 20) - 1 && !quads.supportIndirectCommandBuffers,
            "dm251 the state's answers");
    const auto binding = [&](NSArray<id<MTLBinding>>* list, MTLBindingType type, NSUInteger index) {
        for (id<MTLBinding> one in list)
            if (one.type == type && one.index == index)
                return one.used;
        return NO;
    };
    require(binding(reflection.objectBindings, MTLBindingTypeBuffer, 0) && binding(reflection.meshBindings, MTLBindingTypeBuffer, 2),
            "dm251 the reflected buffers of both functions");
    id<MTLObjectPayloadBinding> payload = nil;
    for (id<MTLBinding> one in reflection.objectBindings)
        if (one.type == MTLBindingTypeObjectPayload)
            payload = (id<MTLObjectPayloadBinding>)one;
    require(payload && payload.objectPayloadDataSize == 64 && payload.objectPayloadAlignment == 16, "dm251 the reflected payload");
    auto alone = pipeline(described(nil, @"alone_mesh"));
    require(alone != nil, error.localizedDescription.UTF8String ?: "dm251 mesh pipeline");
    require(!alone.maxTotalThreadsPerObjectThreadgroup && !reflection.objectBindings.count, "dm251 no object function");
    auto* plainDescriptor = [MTLRenderPipelineDescriptor new];
    plainDescriptor.vertexFunction = [shaders newFunctionWithName:@"plain"];
    plainDescriptor.fragmentFunction = [shaders newFunctionWithName:@"white"];
    plainDescriptor.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    auto plain = [device newRenderPipelineStateWithDescriptor:plainDescriptor error:&error];
    require(plain != nil, "dm251 vertex pipeline");

    auto* spec = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:64 height:64 mipmapped:NO];
    spec.usage = MTLTextureUsageRenderTarget;
    spec.storageMode = MTLStorageModePrivate;
    auto target = [device newTextureWithDescriptor:spec];
    auto origins = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    auto queue = [device newCommandQueue];
    const auto passOf = [&] {
        auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        return pass;
    };
    const auto record = symbol<decltype(&piano_phase3_host_record_kernel)>("piano_phase3_host_record_kernel");
    const auto observe = symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion");
    uint64_t renders = 0;
    NSString* failure = nil;
    const auto watch = [&] {
        model.order.clear();
        model.meshes.clear();
        model.numbers.clear();
        model.objectCursors.clear();
        const auto before = readStats();
        record(true);
        observe(complete);
        return before;
    };
    // The vertices of the draws since `before`.
    const auto seen = [&](const auto& before) {
        observe(nullptr);
        std::vector<DirectHostKernelDraw> found(512);
        const auto read = symbol<decltype(&piano_phase3_host_kernel_draws)>("piano_phase3_host_kernel_draws");
        found.resize(std::min(read(found.data(), found.size()), found.size()));
        record(false);
        renders = readStats().renders - before.renders;
        Vertices vertices;
        for (const auto& draw : found)   // what the scan wrote for an indirect one
            vertices.push_back(draw.arguments ? *static_cast<const uint32_t*>(draw.arguments) : draw.vertices);
        return vertices;
    };
    // The vertices of the draws of one pass.
    const auto draws = [&](void (^encode)(id<MTLRenderCommandEncoder>)) {
        const auto before = watch();
        auto commands = [queue commandBuffer];
        auto encoder = [commands renderCommandEncoderWithDescriptor:passOf()];
        [encoder setObjectBuffer:origins offset:0 atIndex:0];
        [encoder setMeshBuffer:origins offset:0 atIndex:0];
        const uint32_t first = 1;
        [encoder setMeshBytes:&first length:sizeof(first) atIndex:2];
        encode(encoder);
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        failure = commands.error.localizedDescription;
        return seen(before);
    };
    const auto done = [&](const char* what) { require(!failure, failure.UTF8String ?: what); };
    const auto expect = [&](const Vertices& drawn, const Vertices& want, std::string_view order, uint64_t passes, const char* what) {
        if (drawn != want || model.order != order || renders != passes) {
            std::printf("dm-251: %s: %s in %u render submissions, vertices", what, model.order.c_str(), unsigned(renders));
            for (const auto count : drawn)
                std::printf(" %u", count);
            std::puts("");
        }
        require(drawn == want && model.order == order && renders == passes, what);
    };
    const auto none = MTLSizeMake(0, 0, 0), two = MTLSizeMake(2, 1, 1), four = MTLSizeMake(4, 1, 1);

    auto found = draws(^(id<MTLRenderCommandEncoder> encoder) {
        [encoder setRenderPipelineState:alone];
        [encoder drawMeshThreadgroups:MTLSizeMake(5, 2, 1) threadsPerObjectThreadgroup:none threadsPerMeshThreadgroup:two];
        [encoder drawMeshThreads:MTLSizeMake(5, 1, 1) threadsPerObjectThreadgroup:none threadsPerMeshThreadgroup:two];
        [encoder drawMeshThreadgroups:MTLSizeMake(0, 2, 1) threadsPerObjectThreadgroup:none threadsPerMeshThreadgroup:two];
        [encoder drawMeshThreadgroups:MTLSizeMake(65536, 1, 1) threadsPerObjectThreadgroup:none threadsPerMeshThreadgroup:two];
    });
    done("dm251 draws of a mesh function alone");
    expect(found, {10 * kGroupVertices, 3 * kGroupVertices}, "mm", 1, "a mesh function alone draws its grid, without a scan");
    require(model.meshes == Vertices({10, 3}), "dm251 the threadgroups of a mesh function alone");

    found = draws(^(id<MTLRenderCommandEncoder> encoder) {
        [encoder setRenderPipelineState:quads];
        [encoder drawMeshThreadgroups:MTLSizeMake(3, 1, 1) threadsPerObjectThreadgroup:four threadsPerMeshThreadgroup:two];
        [encoder drawMeshThreads:MTLSizeMake(20, 1, 1) threadsPerObjectThreadgroup:four threadsPerMeshThreadgroup:two];
    });
    done("dm251 draws with an object function");
    expect(found, {6 * kGroupVertices, 10 * kGroupVertices}, "oossmm", 1, "the scans count what the object function asks for");
    require(model.numbers == Vertices({0, 1}), "dm251 the draws are numbered");

    auto arguments = [device newBufferWithLength:1024 options:MTLResourceStorageModeShared];
    const uint32_t grid[] = {7, 2, 1};
    std::memcpy(static_cast<std::byte*>(arguments.contents) + 260, grid, sizeof(grid));
    found = draws(^(id<MTLRenderCommandEncoder> encoder) {
        [encoder setRenderPipelineState:alone];
        [encoder drawMeshThreadgroupsWithIndirectBuffer:arguments indirectBufferOffset:260 threadsPerObjectThreadgroup:none
                              threadsPerMeshThreadgroup:two];
        [encoder setRenderPipelineState:quads];
        [encoder drawMeshThreadgroupsWithIndirectBuffer:arguments indirectBufferOffset:260 threadsPerObjectThreadgroup:four
                              threadsPerMeshThreadgroup:two];
    });
    done("dm251 indirect draws");
    expect(found, {14 * kGroupVertices, 28 * kGroupVertices}, "aossmm", 1, "indirect grids of either function");

    // An ordinary draw keeps its own buffers 29 and 30, and a draw's bindings do not follow later calls.
    found = draws(^(id<MTLRenderCommandEncoder> encoder) {
        [encoder setVertexBuffer:origins offset:0 atIndex:30];
        [encoder setRenderPipelineState:alone];
        [encoder drawMeshThreadgroups:MTLSizeMake(1, 1, 1) threadsPerObjectThreadgroup:none threadsPerMeshThreadgroup:two];
        [encoder setMeshBuffer:nil offset:0 atIndex:0];
        [encoder setRenderPipelineState:plain];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    });
    done("dm251 a mesh draw beside an ordinary one");
    expect(found, {kGroupVertices, 3}, "m", 1, "both draws");

    // Mesh functions that wait for the pass's own draws split it, once per barrier with draws behind it.
    found = draws(^(id<MTLRenderCommandEncoder> encoder) {
        [encoder setRenderPipelineState:quads];
        [encoder drawMeshThreadgroups:MTLSizeMake(1, 1, 1) threadsPerObjectThreadgroup:four threadsPerMeshThreadgroup:two];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers afterStages:MTLRenderStageMesh beforeStages:MTLRenderStageObject];
        [encoder drawMeshThreadgroups:MTLSizeMake(2, 1, 1) threadsPerObjectThreadgroup:four threadsPerMeshThreadgroup:two];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers afterStages:MTLRenderStageFragment beforeStages:MTLRenderStageMesh];
        [encoder drawMeshThreadgroups:MTLSizeMake(3, 1, 1) threadsPerObjectThreadgroup:four threadsPerMeshThreadgroup:two];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers afterStages:MTLRenderStageFragment beforeStages:MTLRenderStageObject];
    });
    done("dm251 barriers");
    expect(found, {2 * kGroupVertices, 4 * kGroupVertices, 6 * kGroupVertices}, "osmosmosm", 2,
           "the pass ends where a mesh draw waits for it");

    // The parts of a parallel encoder draw in the order they were made.
    {
        model.order.clear();
        record(true);
        observe(complete);
        auto commands = [queue commandBuffer];
        auto parallel = [commands parallelRenderCommandEncoderWithDescriptor:passOf()];
        auto one = [parallel renderCommandEncoder], other = [parallel renderCommandEncoder];
        NSUInteger groups = 5;
        for (id<MTLRenderCommandEncoder> part in @[other, one]) {
            [part setRenderPipelineState:alone];
            [part setMeshBuffer:origins offset:0 atIndex:0];
            [part drawMeshThreadgroups:MTLSizeMake(groups--, 1, 1) threadsPerObjectThreadgroup:none threadsPerMeshThreadgroup:two];
            [part endEncoding];
        }
        [parallel endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        observe(nullptr);
        std::array<DirectHostKernelDraw, 4> drawn;
        const auto count = symbol<decltype(&piano_phase3_host_kernel_draws)>("piano_phase3_host_kernel_draws")(drawn.data(), drawn.size());
        record(false);
        require(!commands.error, commands.error.localizedDescription.UTF8String ?: "dm251 parallel parts");
        require(count == 2 && drawn[0].vertices == 4 * kGroupVertices && drawn[1].vertices == 5 * kGroupVertices && model.order == "mm",
                "dm251 the order of the parts");
    }

    // The same through Metal 4: one table for every stage, an indirect grid by address, a barrier, a pass with depth.
    if (@available(macOS 26.0, *)) {
        auto compiler = [device newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&error];
        const auto named = [&](NSString* name) {
            auto* function = [MTL4LibraryFunctionDescriptor new];
            function.library = shaders;
            function.name = name;
            return function;
        };
        auto* described4 = [MTL4MeshRenderPipelineDescriptor new];
        described4.objectFunctionDescriptor = named(@"quads_object");
        described4.meshFunctionDescriptor = named(@"quads_mesh");
        described4.fragmentFunctionDescriptor = named(@"color");
        described4.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        auto quads4 = [compiler newRenderPipelineStateWithDescriptor:described4 compilerTaskOptions:nil error:&error];
        require(quads4 != nil, error.localizedDescription.UTF8String ?: "dm251 Metal 4 mesh pipeline");
        require(quads4.maxTotalThreadsPerObjectThreadgroup == 4 && quads4.maxTotalThreadsPerMeshThreadgroup == 2,
                "dm251 the Metal 4 state's answers");
        auto table = dm221Fixture::table(device, 3, 0, 0);
        [table setAddress:origins.gpuAddress atIndex:0];
        [table setAddress:origins.gpuAddress + 256 atIndex:2];
        auto queue4 = [device newMTL4CommandQueue];
        auto buffer = [device newCommandBuffer];
        auto* depth = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:64 height:64 mipmapped:NO];
        depth.usage = MTLTextureUsageRenderTarget;
        depth.storageMode = MTLStorageModePrivate;
        for (const bool deep : {false, true}) {
            auto* pass = [MTL4RenderPassDescriptor new];
            pass.colorAttachments[0].texture = target;
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            pass.colorAttachments[0].storeAction = MTLStoreActionStore;
            if (deep) {
                pass.depthAttachment.texture = [device newTextureWithDescriptor:depth];
                pass.depthAttachment.loadAction = MTLLoadActionClear;
            }
            const auto before = watch();
            [buffer beginCommandBufferWithAllocator:[device newCommandAllocator]];
            auto encoder = [buffer renderCommandEncoderWithDescriptor:pass];
            [encoder setArgumentTable:table atStages:MTLRenderStageVertex | MTLRenderStageFragment | MTLRenderStageObject | MTLRenderStageMesh];
            [encoder setRenderPipelineState:quads4];
            [encoder drawMeshThreadgroups:MTLSizeMake(3, 1, 1) threadsPerObjectThreadgroup:four threadsPerMeshThreadgroup:two];
            [encoder barrierAfterEncoderStages:MTLStageFragment beforeEncoderStages:MTLStageObject | MTLStageMesh
                             visibilityOptions:MTL4VisibilityOptionDevice];
            [encoder drawMeshThreadgroupsWithIndirectBuffer:arguments.gpuAddress + 260 threadsPerObjectThreadgroup:four
                                  threadsPerMeshThreadgroup:two];
            [encoder endEncoding];
            [buffer endCommandBuffer];
            dm221Fixture::ok(dm221Fixture::commit(queue4, {buffer}), "mesh draws");
            expect(seen(before), {6 * kGroupVertices, 28 * kGroupVertices}, "osmaosm", 2, "Metal 4 draws the same");
        }
    }

    // A pool that runs out fails the command buffer and is larger for the next one.
    const auto large = ^(id<MTLRenderCommandEncoder> encoder) {
        [encoder setRenderPipelineState:quads];
        [encoder drawMeshThreadgroups:MTLSizeMake(1, 1, 1) threadsPerObjectThreadgroup:four threadsPerMeshThreadgroup:two];
    };
    model.grid = {65535, 14, 1};
    draws(large);
    require(failure && [failure containsString:@"records"], failure.UTF8String ?: "dm251 a shortage of records is an error");
    found = draws(large);
    done("dm251 the larger pool");
    expect(found, {65535 * 14 * kGroupVertices}, "osm", 1, "a draw of many rows of threadgroups");
    model.grid = {2, 1, 1};

    // Partial object threadgroups in drawMeshThreads: (1D 2-region split and 2D 4-region split = 6 object dispatches, 2 scans, 2 mesh dispatches).
    found = draws(^(id<MTLRenderCommandEncoder> encoder) {
        [encoder setRenderPipelineState:quads];
        [encoder drawMeshThreads:MTLSizeMake(5, 1, 1) threadsPerObjectThreadgroup:four threadsPerMeshThreadgroup:two];
        [encoder drawMeshThreads:MTLSizeMake(3, 3, 1) threadsPerObjectThreadgroup:MTLSizeMake(2, 2, 1) threadsPerMeshThreadgroup:two];
    });
    done("dm251 partial object threadgroups in drawMeshThreads:");
    expect(found, {4 * kGroupVertices, 8 * kGroupVertices}, std::string(6, 'o') + "ssmm", 1,
           "partial object threadgroups split into exact edge regions");

    // Dynamic libraries + Object/Mesh/Fragment visible function tables in Metal 3 and Metal 4.
    require(((BOOL (*)(id, SEL))objc_msgSend)(device, sel_registerName("supportsMeshRenderDynamicLibraries")) &&
            ((BOOL (*)(id, SEL))objc_msgSend)(device, sel_registerName("supportsFunctionPointersFromMesh")),
            "dm251 supportsMeshRenderDynamicLibraries and supportsFunctionPointersFromMesh");
    {
        auto* dynOpts = [MTLCompileOptions new];
        dynOpts.libraryType = MTLLibraryTypeDynamic;
        dynOpts.installName = @"@rpath/libdm251_mesh_helper.metallib";
        NSString* const kDynSrc = @R"msl(
            #include <metal_stdlib>
            using namespace metal;
            float4 dm251_shift(float4 base, float bias) { return base + float4(bias, -bias, 0.0f, 0.0f); }
        )msl";
        auto dynLibSrc = [device newLibraryWithSource:kDynSrc options:dynOpts error:&error];
        require(dynLibSrc != nil, error.localizedDescription.UTF8String ?: "dm251 compile dynamic library source");
        auto dynLib = [device newDynamicLibrary:dynLibSrc error:&error];
        require(dynLib != nil, error.localizedDescription.UTF8String ?: "dm251 create MTLDynamicLibrary");

        auto* callOpts = [MTLCompileOptions new];
        callOpts.libraries = @[dynLib];
        NSString* const kLinkedSrc = @R"msl(
            #include <metal_stdlib>
            using namespace metal;
            extern float4 dm251_shift(float4 base, float bias);
            [[visible]] float dm251_obj_bias(uint lane) { return float(lane) * 0.25f; }
            [[visible]] float4 dm251_mesh_offset(float4 p) { return dm251_shift(p, 0.5f); }
            [[visible]] float4 dm251_frag_tint(float4 c) { return c * 0.5f; }

            struct Payload { float4 origin[4]; };
            struct V { float4 position [[position]]; float2 uv; };
            struct P { float4 color [[flat]]; uint port [[viewport_array_index]]; };
            using Quad = mesh<V, P, 4, 2, topology::triangle>;

            [[object, max_total_threads_per_threadgroup(4)]]
            void linked_object(object_data Payload& out [[payload]], mesh_grid_properties grid,
                               constant float4* origins [[buffer(0)]],
                               visible_function_table<float(uint)> objFns [[buffer(1)]],
                               uint lane [[thread_index_in_threadgroup]]) {
                out.origin[lane & 3] = dm251_shift(origins[lane & 3], objFns[0](lane));
                if (lane == 0)
                    grid.set_threadgroups_per_grid(uint3(2, 1, 1));
            }
            [[mesh, max_total_threads_per_threadgroup(2)]]
            void linked_mesh(Quad out, const object_data Payload& in [[payload]],
                             visible_function_table<float4(float4)> meshFns [[buffer(1)]],
                             uint3 group [[threadgroup_position_in_grid]]) {
                const float4 origin = meshFns[0](in.origin[group.x & 3]);
                for (uint i = 0; i < 4; ++i)
                    out.set_vertex(i, V{origin + float4(i & 1, i >> 1, 0, 0), float2(i & 1, i >> 1)});
                for (uint i = 0; i < 6; ++i)
                    out.set_index(i, uchar(i < 3 ? i : 6 - i));
                out.set_primitive(0, P{float4(1, 0, 0, 1), 0});
                out.set_primitive(1, P{float4(0, 1, 0, 1), 1});
                out.set_primitive_count(2);
            }
            struct In { V v; P p; };
            fragment float4 linked_frag(In in [[stage_in]],
                                        visible_function_table<float4(float4)> fragFns [[buffer(1)]]) {
                return dm251_shift(fragFns[0](in.p.color), in.v.uv.x);
            }
        )msl";
        auto linkedLib = [device newLibraryWithSource:kLinkedSrc options:callOpts error:&error];
        require(linkedLib != nil, error.localizedDescription.UTF8String ?: "dm251 compile linked mesh library");

        auto fnObjBias = [linkedLib newFunctionWithName:@"dm251_obj_bias"];
        auto fnMeshOff = [linkedLib newFunctionWithName:@"dm251_mesh_offset"];
        auto fnFragTint = [linkedLib newFunctionWithName:@"dm251_frag_tint"];

        auto* mDesc = [MTLMeshRenderPipelineDescriptor new];
        mDesc.objectFunction = [linkedLib newFunctionWithName:@"linked_object"];
        mDesc.meshFunction = [linkedLib newFunctionWithName:@"linked_mesh"];
        mDesc.fragmentFunction = [linkedLib newFunctionWithName:@"linked_frag"];
        mDesc.objectLinkedFunctions.functions = @[fnObjBias];
        mDesc.meshLinkedFunctions.functions = @[fnMeshOff];
        mDesc.fragmentLinkedFunctions.functions = @[fnFragTint];
        mDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        auto linkedPSO = pipeline(mDesc);
        require(linkedPSO != nil, error.localizedDescription.UTF8String ?: "dm251 linked mesh PSO");

        auto* vtDesc = [MTLVisibleFunctionTableDescriptor visibleFunctionTableDescriptor];
        vtDesc.functionCount = 2;
        auto objVT = [linkedPSO newVisibleFunctionTableWithDescriptor:vtDesc stage:MTLRenderStageObject];
        auto meshVT = [linkedPSO newVisibleFunctionTableWithDescriptor:vtDesc stage:MTLRenderStageMesh];
        auto fragVT = [linkedPSO newVisibleFunctionTableWithDescriptor:vtDesc stage:MTLRenderStageFragment];
        auto objHandle = [linkedPSO functionHandleWithFunction:fnObjBias stage:MTLRenderStageObject];
        auto meshHandle = [linkedPSO functionHandleWithFunction:fnMeshOff stage:MTLRenderStageMesh];
        auto fragHandle = [linkedPSO functionHandleWithFunction:fnFragTint stage:MTLRenderStageFragment];
        require(objVT && meshVT && fragVT && objHandle && meshHandle && fragHandle,
                "dm251 object, mesh and fragment visible function tables and handles");
        [objVT setFunction:objHandle atIndex:0];
        [meshVT setFunction:meshHandle atIndex:0];
        [fragVT setFunction:fragHandle atIndex:0];

        found = draws(^(id<MTLRenderCommandEncoder> encoder) {
            [encoder setRenderPipelineState:linkedPSO];
            ((void (*)(id, SEL, id, NSUInteger))objc_msgSend)(encoder, sel_registerName("setObjectVisibleFunctionTable:atBufferIndex:"), objVT, 1);
            ((void (*)(id, SEL, id, NSUInteger))objc_msgSend)(encoder, sel_registerName("setMeshVisibleFunctionTable:atBufferIndex:"), meshVT, 1);
            [encoder setFragmentVisibleFunctionTable:fragVT atBufferIndex:1];
            [encoder drawMeshThreads:MTLSizeMake(5, 1, 1) threadsPerObjectThreadgroup:four threadsPerMeshThreadgroup:two];
        });
        done("dm251 visible function tables and dynamic libraries in mesh stages");
        expect(found, {4 * kGroupVertices}, "oos" "m", 1, "mesh draw with dynamic library and visible function tables");

        if (@available(macOS 26.0, *)) {
            auto compiler4 = [device newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&error];
            const auto fn4 = [&](NSString* name) {
                auto* f = [MTL4LibraryFunctionDescriptor new];
                f.library = linkedLib;
                f.name = name;
                return f;
            };
            auto* d4 = [MTL4MeshRenderPipelineDescriptor new];
            d4.objectFunctionDescriptor = fn4(@"linked_object");
            d4.meshFunctionDescriptor = fn4(@"linked_mesh");
            d4.fragmentFunctionDescriptor = fn4(@"linked_frag");
            d4.objectStaticLinkingDescriptor.functionDescriptors = @[fn4(@"dm251_obj_bias")];
            d4.meshStaticLinkingDescriptor.functionDescriptors = @[fn4(@"dm251_mesh_offset")];
            d4.fragmentStaticLinkingDescriptor.functionDescriptors = @[fn4(@"dm251_frag_tint")];
            d4.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
            auto* dyn4 = [MTL4RenderPipelineDynamicLinkingDescriptor new];
            dyn4.objectLinkingDescriptor.preloadedLibraries = @[dynLib];
            dyn4.meshLinkingDescriptor.preloadedLibraries = @[dynLib];
            dyn4.fragmentLinkingDescriptor.preloadedLibraries = @[dynLib];
            auto pso4 = [compiler4 newRenderPipelineStateWithDescriptor:d4
                                               dynamicLinkingDescriptor:dyn4
                                                    compilerTaskOptions:nil
                                                                  error:&error];
            require(pso4 != nil, error.localizedDescription.UTF8String ?: "dm251 Metal 4 dynamic-linked mesh PSO");
            auto vtObj4 = [pso4 newVisibleFunctionTableWithDescriptor:vtDesc stage:MTLRenderStageObject];
            auto vtMesh4 = [pso4 newVisibleFunctionTableWithDescriptor:vtDesc stage:MTLRenderStageMesh];
            auto vtFrag4 = [pso4 newVisibleFunctionTableWithDescriptor:vtDesc stage:MTLRenderStageFragment];
            [vtObj4 setFunction:[pso4 functionHandleWithFunction:fnObjBias stage:MTLRenderStageObject] atIndex:0];
            [vtMesh4 setFunction:[pso4 functionHandleWithFunction:fnMeshOff stage:MTLRenderStageMesh] atIndex:0];
            [vtFrag4 setFunction:[pso4 functionHandleWithFunction:fnFragTint stage:MTLRenderStageFragment] atIndex:0];

            auto tblObj = dm221Fixture::table(device, 3, 0, 0);
            auto tblMesh = dm221Fixture::table(device, 3, 0, 0);
            auto tblFrag = dm221Fixture::table(device, 3, 0, 0);
            [tblObj setAddress:origins.gpuAddress atIndex:0];
            [tblObj setResource:vtObj4.gpuResourceID atBufferIndex:1];
            [tblMesh setResource:vtMesh4.gpuResourceID atBufferIndex:1];
            [tblFrag setResource:vtFrag4.gpuResourceID atBufferIndex:1];

            auto q4 = [device newMTL4CommandQueue];
            auto cb4 = [device newCommandBuffer];
            auto* pass4 = [MTL4RenderPassDescriptor new];
            pass4.colorAttachments[0].texture = target;
            pass4.colorAttachments[0].loadAction = MTLLoadActionClear;
            pass4.colorAttachments[0].storeAction = MTLStoreActionStore;
            const auto before4 = watch();
            [cb4 beginCommandBufferWithAllocator:[device newCommandAllocator]];
            auto enc4 = [cb4 renderCommandEncoderWithDescriptor:pass4];
            [enc4 setRenderPipelineState:pso4];
            [enc4 setArgumentTable:tblObj atStages:MTLRenderStageObject];
            [enc4 setArgumentTable:tblMesh atStages:MTLRenderStageMesh];
            [enc4 setArgumentTable:tblFrag atStages:MTLRenderStageFragment];
            [enc4 drawMeshThreads:MTLSizeMake(5, 1, 1) threadsPerObjectThreadgroup:four threadsPerMeshThreadgroup:two];
            [enc4 endEncoding];
            [cb4 endCommandBuffer];
            dm221Fixture::ok(dm221Fixture::commit(q4, {cb4}), "Metal 4 mesh visible function tables + dynamic libraries");
            expect(seen(before4), {4 * kGroupVertices}, "oosm", 1,
                   "Metal 4 mesh draw with dynamic library, visible function tables and partial object threadgroups");
        }
    }

    // Refused by name.
    const auto refuses = [&](NSString* word, void (^encode)(id<MTLRenderCommandEncoder>)) {
        draws(encode);
        require(failure && [failure containsString:word], failure.UTF8String ?: word.UTF8String);
    };
    refuses(@"no mesh pipeline", ^(id<MTLRenderCommandEncoder> encoder) {
        [encoder setRenderPipelineState:plain];
        [encoder drawMeshThreadgroups:MTLSizeMake(1, 1, 1) threadsPerObjectThreadgroup:none threadsPerMeshThreadgroup:two];
    });
    refuses(@"exceed", ^(id<MTLRenderCommandEncoder> encoder) {
        [encoder setRenderPipelineState:alone];
        [encoder drawMeshThreadgroupsWithIndirectBuffer:arguments indirectBufferOffset:1016 threadsPerObjectThreadgroup:none
                              threadsPerMeshThreadgroup:two];
    });
    const auto unavailable = [&](MTLMeshRenderPipelineDescriptor* desc, NSString* word) {
        require(!pipeline(desc) && [error.localizedDescription containsString:word], error.localizedDescription.UTF8String ?: word.UTF8String);
    };
    unavailable(described(nil, @"taken_mesh"), @"buffer 30");
    auto* amplified = described(nil, @"alone_mesh");
    amplified.maxVertexAmplificationCount = 2;
    unavailable(amplified, @"amplification");
    plainDescriptor.vertexFunction = [shaders newFunctionWithName:@"alone_mesh"];
    require(![device newRenderPipelineStateWithDescriptor:plainDescriptor error:&error], "dm251 a mesh function is no vertex function");
    puts("dm-251-mesh-functions: exact, scanned and indirect draws, barriers, parts, a larger pool, refusals by name");
}
