/* SPDX-License-Identifier: MIT */
// dm-262: a shader writes an extended-range texture (MTL 552-555) whose usage is 0 (Unknown), which allows every use. The
// pictures of a CAMetalLayer with framebufferOnly NO have that usage; a store into one failed with "XR10 storage writes
// require encoding". Every store goes to the companion image, and the encoder's end encodes that into the texture's memory.
//   1. a kernel, a kernel through an argument buffer and a fragment function, into a private, a shared and a window texture
//   2. MetalPerformanceShaders blurs into each of them
// The mock runs no shaders: probes/formatwrites compares the texels with the CPU's on a GPU.

namespace dm262Fixture {

using Draws = std::vector<DirectHostKernelDraw>;
std::vector<uint64_t> images; // what the dispatches of a command buffer bind
void complete(const detail::MockDispatch& dispatch)
{
    if (!dispatch.blit)
        for (const auto& image : dispatch.images)
            images.push_back(image.address);
}

NSString* const source = @R"(#include <metal_stdlib>
using namespace metal;
struct Named { texture2d<float, access::write> t [[id(0)]]; };
kernel void store(texture2d<float, access::write> t [[texture(0)]], uint2 at [[thread_position_in_grid]]) { t.write(float4(1.2, 0.5, -0.1, 1), at); }
kernel void store_named(constant Named& a [[buffer(0)]], uint2 at [[thread_position_in_grid]]) { a.t.write(float4(1.2, 0.5, -0.1, 1), at); }
vertex float4 cover(uint i [[vertex_id]]) { return float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1); }
fragment float4 store_fs(float4 p [[position]], texture2d<float, access::write> t [[texture(0)]]) { t.write(float4(1.2, 0.5, -0.1, 1), uint2(p.xy)); return 0; })";

} // namespace dm262Fixture

static void dm262(id<MTLDevice> device, char** argv)
{
    using namespace dm262Fixture;
    (void)argv;
    NSError* error = nil;
    auto shaders = [device newLibraryWithSource:source options:nil error:&error];
    require(shaders, error.localizedDescription.UTF8String ?: "dm262 library");
    auto queue = [device newCommandQueue];
    const auto recordKernel = symbol<decltype(&piano_phase3_host_record_kernel)>("piano_phase3_host_record_kernel");
    const auto kernelDraws = symbol<decltype(&piano_phase3_host_kernel_draws)>("piano_phase3_host_kernel_draws");
    const auto callback = symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion");
    const auto run = [&](const std::string& what, void (^record)(id<MTLCommandBuffer>)) {
        images.clear();
        recordKernel(true);
        callback(complete);
        auto commands = [queue commandBuffer];
        record(commands);
        [commands commit];
        [commands waitUntilCompleted];
        callback(nullptr);
        Draws draws(64);
        draws.resize(std::min(draws.size(), kernelDraws(draws.data(), draws.size())));
        recordKernel(false);
        require(commands.status == MTLCommandBufferStatusCompleted,
                (what + ": " + (commands.error.localizedDescription.UTF8String ?: "not completed")).c_str());
        return draws;
    };
    const auto kernel = [&](NSString* name) {
        NSError* failure = nil;
        id<MTLComputePipelineState> state = [device newComputePipelineStateWithFunction:[shaders newFunctionWithName:name] error:&failure];
        require(state, failure.localizedDescription.UTF8String ?: "dm262 kernel");
        return state;
    };
    auto store = kernel(@"store"), named = kernel(@"store_named");
    auto* drawn = [MTLRenderPipelineDescriptor new];
    drawn.vertexFunction = [shaders newFunctionWithName:@"cover"];
    drawn.fragmentFunction = [shaders newFunctionWithName:@"store_fs"];
    drawn.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    id<MTLRenderPipelineState> fragment = [device newRenderPipelineStateWithDescriptor:drawn error:&error];
    require(fragment, error.localizedDescription.UTF8String ?: "dm262 render pipeline");
    auto* plain = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:64 height:64 mipmapped:NO];
    plain.usage = MTLTextureUsageRenderTarget;
    plain.storageMode = MTLStorageModePrivate;
    auto screen = [device newTextureWithDescriptor:plain];
    auto arguments = [[shaders newFunctionWithName:@"store_named"] newArgumentEncoderWithBufferIndex:0];
    auto blur = [[MPSImageGaussianBlur alloc] initWithDevice:device sigma:2];
    unsigned stores = 0;

    for (NSUInteger format : {552, 553, 554, 555}) {
        auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormat(format) width:64 height:64 mipmapped:NO];
        desc.usage = MTLTextureUsageUnknown;
        desc.storageMode = MTLStorageModePrivate;
        auto hidden = [device newTextureWithDescriptor:desc];
        auto picture = [device newTextureWithDescriptor:desc];
        desc.storageMode = MTLStorageModeShared;
        auto shared = [device newTextureWithDescriptor:desc];
        auto* layer = [CAMetalLayer layer];
        layer.device = device;
        layer.pixelFormat = MTLPixelFormat(format);
        layer.framebufferOnly = NO;
        layer.drawableSize = CGSizeMake(64, 64);
        id<CAMetalDrawable> __attribute__((objc_precise_lifetime)) drawable = [layer nextDrawable];
        require(hidden && picture && shared && drawable, "dm262 textures");
        for (const auto& row : {std::pair<id<MTLTexture>, const char*>{hidden, "private"}, {shared, "shared"}, {drawable.texture, "window"}}) {
            id<MTLTexture> texture = row.first;
            const auto name = "dm262 format " + std::to_string(format) + " " + row.second;
            // A cleared pass is encoded too: its last draw names the texture's own memory.
            const auto cleared = run(name + " clear", ^(id<MTLCommandBuffer> commands) {
                auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
                pass.colorAttachments[0].texture = texture;
                pass.colorAttachments[0].loadAction = MTLLoadActionClear;
                pass.colorAttachments[0].storeAction = MTLStoreActionStore;
                [[commands renderCommandEncoderWithDescriptor:pass] endEncoding];
            });
            require(!cleared.empty(), (name + ": a clear encodes nothing").c_str());
            const uint64_t memory = cleared.back().target;
            const auto encoded = [&](const std::string& what, const Draws& draws, bool dispatched) {
                // Decoded, written, encoded: the store itself never reaches the coded texels.
                const bool good = draws.size() >= 2 && draws.front().sampled[0] == memory && draws.back().target == memory &&
                                  draws.back().sampled[0] == draws.front().target && draws.front().target != memory &&
                                  std::ranges::find(images, memory) == images.end() &&
                                  (!dispatched || std::ranges::find(images, draws.front().target) != images.end());
                if (!good)
                    for (const auto& draw : draws)
                        fprintf(stderr, "  memory=%llx target=%llx sampled=%llx\n", memory, draw.target, draw.sampled[0]);
                require(good, (what + ": the store is not encoded into the texture").c_str());
                ++stores;
            };
            encoded(name + " kernel", run(name + " kernel", ^(id<MTLCommandBuffer> commands) {
                auto encoder = [commands computeCommandEncoder];
                [encoder setComputePipelineState:store];
                [encoder setTexture:texture atIndex:0];
                [encoder dispatchThreads:MTLSizeMake(64, 64, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [encoder endEncoding];
            }), true);
            auto table = [device newBufferWithLength:arguments.encodedLength options:MTLResourceStorageModeShared];
            [arguments setArgumentBuffer:table offset:0];
            [arguments setTexture:texture atIndex:0];
            encoded(name + " argument buffer", run(name + " argument buffer", ^(id<MTLCommandBuffer> commands) {
                auto encoder = [commands computeCommandEncoder];
                [encoder setComputePipelineState:named];
                [encoder setBuffer:table offset:0 atIndex:0];
                [encoder useResource:texture usage:MTLResourceUsageWrite];
                [encoder dispatchThreads:MTLSizeMake(64, 64, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [encoder endEncoding];
            }), false);
            encoded(name + " fragment", run(name + " fragment", ^(id<MTLCommandBuffer> commands) {
                auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
                pass.colorAttachments[0].texture = screen;
                pass.colorAttachments[0].loadAction = MTLLoadActionClear;
                pass.colorAttachments[0].storeAction = MTLStoreActionStore;
                auto encoder = [commands renderCommandEncoderWithDescriptor:pass];
                [encoder setRenderPipelineState:fragment];
                [encoder setFragmentTexture:texture atIndex:0];
                [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [encoder endEncoding];
            }), false);
            const auto blurred = run(name + " MPS blur", ^(id<MTLCommandBuffer> commands) {
                [blur encodeToCommandBuffer:commands sourceTexture:picture destinationTexture:texture];
            });
            require(!blurred.empty() && blurred.back().target == memory && std::ranges::find(images, memory) == images.end(),
                    (name + ": the blur is not encoded into the texture").c_str());
        }
    }
    printf("dm-262: %u stores into extended-range textures of unknown usage are encoded\n", stores);
}
