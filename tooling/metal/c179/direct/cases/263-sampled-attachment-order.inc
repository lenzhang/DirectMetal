/* SPDX-License-Identifier: MIT */
// dm-263: a pass whose draws sample textures that are its attachments too, in the shape of PencilKit's live frame
// (GitHub #44, W-571). "kept" holds the finished strokes, "paint" the stroke under the pen:
//   draw 0  paints into "paint" and samples nothing
//   draw 1  shows both: samples kept and paint, writes the window's picture only
//   draw 2  bakes: samples kept and paint, writes kept
//   draw 3  clears "paint" and samples nothing
// with a render-target barrier after each. Draws 1 and 2 must be ordered (GRAS_SC_CNTL.single_prim_mode) as
// framebuffer fetch is; draws 0 and 3 must not be, and the pass must leave no order behind. The mock runs no shaders:
// probes/keptstrokes compares the pixels on a GPU.

namespace dm263Fixture {

NSString* const source = @R"(#include <metal_stdlib>
using namespace metal;
struct Shown { float4 picture [[color(2)]]; };
struct Baked { float4 kept [[color(0)]]; };
struct Painted { float paint [[color(1)]]; };
vertex float4 cover(uint i [[vertex_id]]) { return float4(i & 1 ? 1 : -1, i & 2 ? 1 : -1, 0, 1); }
static float4 over(float4 under, float ink) { return float4(under.rgb * (1 - ink), ink + under.a * (1 - ink)); }
fragment Painted paint_fs() { return {1}; }
fragment Painted clear_fs() { return {0}; }
fragment Shown show_fs(float4 p [[position]], texture2d<float> kept [[texture(1)]], texture2d<float> paint [[texture(6)]])
{ return {over(kept.read(uint2(p.xy)), paint.read(uint2(p.xy)).r)}; }
fragment Baked bake_fs(float4 p [[position]], texture2d<float> kept [[texture(1)]], texture2d<float> paint [[texture(6)]])
{ return {over(kept.read(uint2(p.xy)), paint.read(uint2(p.xy)).r)}; })";

// The order of every draw the trace holds from a record on, and the last order written.
std::pair<std::vector<uint32_t>, uint32_t> orders(size_t start)
{
    std::vector<uint32_t> draws;
    uint32_t order = ~0u;
    const auto records = dm05Fixture::readTrace();
    for (size_t i = start; i < records.size(); ++i) {
        if (records[i].meta.kind != uint32_t(DMTraceKind::ib))
            continue;
        require(!records[i].payload.flags, "dm263: a whole command stream");
        std::vector<uint32_t> words(records[i].data.size() / sizeof(uint32_t));
        std::memcpy(words.data(), records[i].data.data(), words.size() * sizeof(uint32_t));
        const uint32_t reg = GRAS_SC_CNTL(A8XX).reg;
        for (size_t at = 0; at < words.size();) {
            const uint32_t header = words[at++];
            const bool write = pkt_is_type4(header);
            require(write || pkt_is_type7(header), "dm263: a PM4 packet");
            const uint32_t count = write ? type4_pkt_size(header) : type7_pkt_size(header);
            const uint32_t id = write ? type4_pkt_offset(header) : cp_type7_opcode(header);
            require(count <= words.size() - at, "dm263: a whole PM4 packet");
            if (write && id <= reg && reg < id + count)
                order = (words[at + reg - id] & A8XX_GRAS_SC_CNTL_SINGLE_PRIM_MODE__MASK) >> A8XX_GRAS_SC_CNTL_SINGLE_PRIM_MODE__SHIFT;
            if (!write && id == CP_DRAW_INDX_OFFSET)
                draws.push_back(order);
            at += count;
        }
    }
    return {draws, order};
}

} // namespace dm263Fixture

static void dm263(id<MTLDevice> device, char** argv)
{
    using namespace dm263Fixture;
    (void)argv;
    NSError* error = nil;
    auto shaders = [device newLibraryWithSource:source options:nil error:&error];
    require(shaders, error.localizedDescription.UTF8String ?: "dm263 library");
    const auto pipeline = [&](NSString* fragment) {
        auto* desc = [MTLRenderPipelineDescriptor new];
        desc.vertexFunction = [shaders newFunctionWithName:@"cover"];
        desc.fragmentFunction = [shaders newFunctionWithName:fragment];
        desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        desc.colorAttachments[1].pixelFormat = MTLPixelFormatR8Unorm;
        desc.colorAttachments[2].pixelFormat = MTLPixelFormatBGRA8Unorm;
        NSError* failure = nil;
        id<MTLRenderPipelineState> state = [device newRenderPipelineStateWithDescriptor:desc error:&failure];
        require(state, failure.localizedDescription.UTF8String ?: "dm263 pipeline");
        return state;
    };
    const std::array pipelines{pipeline(@"paint_fs"), pipeline(@"show_fs"), pipeline(@"bake_fs"), pipeline(@"clear_fs")};
    const auto texture = [&](MTLPixelFormat format) {
        auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:1024 height:768 mipmapped:NO];
        desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        desc.storageMode = MTLStorageModePrivate;
        return [device newTextureWithDescriptor:desc];
    };
    auto kept = texture(MTLPixelFormatBGRA8Unorm), paint = texture(MTLPixelFormatR8Unorm), picture = texture(MTLPixelFormatBGRA8Unorm);
    auto queue = [device newCommandQueue];
    for (const bool barriers : {true, false}) {
        const size_t start = dm05Fixture::readTrace().size();
        auto commands = [queue commandBuffer];
        auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        for (const auto& [i, target] : {std::pair{0, kept}, {1, paint}, {2, picture}}) {
            pass.colorAttachments[i].texture = target;
            pass.colorAttachments[i].loadAction = i == 2 ? MTLLoadActionClear : MTLLoadActionLoad;
            pass.colorAttachments[i].storeAction = MTLStoreActionStore;
        }
        auto encoder = [commands renderCommandEncoderWithDescriptor:pass];
        [encoder setFragmentTexture:kept atIndex:1];
        [encoder setFragmentTexture:paint atIndex:6];
        for (const auto& state : pipelines) {
            [encoder setRenderPipelineState:state];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
            if (barriers)
                [encoder memoryBarrierWithScope:MTLBarrierScopeRenderTargets afterStages:MTLRenderStageFragment
                                   beforeStages:MTLRenderStageFragment];
        }
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        require(commands.status == MTLCommandBufferStatusCompleted,
                commands.error.localizedDescription.UTF8String ?: "dm263 not completed");
        const auto [draws, last] = orders(start);
        std::string seen;
        for (const auto order : draws)
            seen += " " + std::to_string(order);
        const std::vector<uint32_t> wanted{NO_FLUSH, FLUSH_PER_OVERLAP_AND_OVERWRITE, FLUSH_PER_OVERLAP_AND_OVERWRITE, NO_FLUSH};
        require(draws == wanted, ("dm263: a draw that samples its own attachment is ordered, another is not; orders" + seen).c_str());
        require(last == NO_FLUSH, "dm263: the pass leaves no order behind");
    }
    puts("dm-263: draws that sample their own attachments are ordered");
}
