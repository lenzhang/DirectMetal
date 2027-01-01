/* SPDX-License-Identifier: MIT */

// Vertex amplification (setVertexAmplificationCount:viewMappings:, macOS 10.15.4): Metal draws
// every amplification of a draw, each with its own amplification id, into its own render target
// slice and viewport. This GPU draws each amplification as a draw of its own, as the translator's
// binder does where Vulkan's multiview cannot: a pipeline compiled for the draw's count (its
// functions' amplification_count), the id and the slice offset as words of the draw. The count is
// the multiview limit Turnip answers for the A830 (MAX_VIEWS). An amplification's draw takes the viewport and
// the scissor rectangle its mapping names; an index past the encoder's count is number 0 (M5 Pro, measured).
constexpr NSUInteger kDirectVertexAmplificationMax = 6;
constexpr NSUInteger kDirectViewportMax = 16; // Metal's own limit

struct DirectAmplification {
    NSUInteger count = 1;
    std::array<MTLVertexAmplificationViewMapping, kDirectVertexAmplificationMax> mappings{};
    // An ordinary draw: one view without offsets. One view with an offset is routed as several are.
    bool ordinary() const
    {
        return count <= 1 && !mappings[0].viewportArrayIndexOffset && !mappings[0].renderTargetArrayIndexOffset;
    }
};

@interface NAMDirectRenderPipeline : NAMDirectObject <MTLRenderPipelineState> {
@public
    std::shared_ptr<piano_render_pipeline> pipeline;
    NSString* vertexName;
    NSString* fragmentName;
    // The descriptor's maximum amplification count, and one backend pipeline per count the
    // encoder draws with (lazy, under amplificationMutex): each holds its own amplification_count.
    NSUInteger amplificationMax;
    MTLRenderPipelineDescriptor* amplificationDescriptor;
    std::mutex amplificationMutex;
    std::array<std::shared_ptr<piano_render_pipeline>, kDirectVertexAmplificationMax + 1> amplified;
    // The attachment shape, for the front-end recorder's `rpso` line (DirectFrontRecord.inc).
    std::array<uint16_t, 8> recordColors;
    uint16_t recordDepth, recordStencil, recordSamples;
    BOOL indirectCommands;
    BOOL tileFunction;   // a NAMDirectTilePipeline, which draws nothing
    // By stage, for one that takes textures from argument buffers: where it finds their handles.
    std::array<std::shared_ptr<const DirectArgumentHandles>, 2> argumentHandles;
}
// The pipeline a routed draw of `count` amplifications takes, compiled for the count. An ordinary
// draw takes this one.
- (piano_render_pipeline*)pipelineForAmplificationCount:(NSUInteger)count;
@end
@interface NAMDirectTilePipeline : NAMDirectRenderPipeline {
@public
    NAMDirectComputePipeline* kernel;
    std::array<MTLPixelFormat, 8> colors;
    BOOL tileSized;
}
@end
// Its native pipeline is the vertex stage that draws what the mesh kernel wrote (DirectMesh.inc).
@interface NAMDirectMeshPipeline : NAMDirectRenderPipeline {
@public
    NAMDirectComputePipeline* object;   // nil without an object function
    NAMDirectComputePipeline* mesh;
    NSUInteger gridMost;                // maxTotalThreadgroupsPerMeshGrid
    MTLSize objectThreads, meshThreads; // the descriptor's required threadgroups
}
@end

// The bytes of a pixel's tile memory as Apple's GPU answers them (measured on an M5 Pro): each color at the alignment of its
// component, a format of narrower components as halves, and behind them, from a multiple of 8, the fragment function's
// own record. The sample count is not in it.
static NSUInteger directImageblockSampleLength(std::span<const uint16_t> colors, uint32_t record = 0, uint32_t alignment = 1)
{
    const auto align = [](NSUInteger n, NSUInteger to) { return (n + to - 1) / to * to; };
    NSUInteger bytes = 0;
    for (const auto color : colors) {
        const auto format = directFormat(MTLPixelFormat(color));
        if (!format)
            continue;
        const auto& info = tex::format_info(format->texture);
        NSUInteger size = info.bytes, component = std::max(info.bytes / std::max(info.channels, 1u), 1u);
        if ((size == 2 && info.channels > 2) || (size == 4 && info.numeric == tex::Numeric::XR) ||
            info.metal == MTLPixelFormatRGB10A2Uint)
            size = 2 * info.channels, component = 2;
        else if (info.metal >= MTLPixelFormatRGB10A2Unorm && info.metal <= MTLPixelFormatBGR10A2Unorm)
            component = 4;
        bytes = align(bytes, component) + size;
    }
    return record ? align(align(bytes, 8), alignment) + record : bytes;
}

@implementation NAMDirectRenderPipeline
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 0; }
- (BOOL)supportIndirectCommandBuffers { return indirectCommands; }
- (NSUInteger)allocatedSize { return 0; }
- (NSUInteger)imageblockSampleLength
{
    uint32_t bytes = 0, alignment = 1;
    if (pipeline)
        piano_render_pipeline_imageblock(pipeline.get(), &bytes, &alignment);
    return directImageblockSampleLength(recordColors, bytes, alignment);
}
- (NSUInteger)imageblockMemoryLengthForDimensions:(MTLSize)size
{
    return self.imageblockSampleLength * size.width * size.height * std::max<NSUInteger>(recordSamples, 1);
}
- (BOOL)threadgroupSizeMatchesTileSize { return NO; }
- (NSUInteger)maxTotalThreadgroupsPerMeshGrid { return 0; }
- (NSUInteger)maxTotalThreadsPerMeshThreadgroup { return 0; }
- (NSUInteger)maxTotalThreadsPerObjectThreadgroup { return 0; }
- (NSUInteger)meshThreadExecutionWidth { return 0; }
- (NSUInteger)objectThreadExecutionWidth { return 0; }
- (MTLSize)requiredThreadsPerMeshThreadgroup { return MTLSizeMake(0, 0, 0); }
- (MTLSize)requiredThreadsPerObjectThreadgroup { return MTLSizeMake(0, 0, 0); }
- (MTLSize)requiredThreadsPerTileThreadgroup { return MTLSizeMake(0, 0, 0); }
- (MTLShaderValidation)shaderValidation API_AVAILABLE(macos(15.0), ios(18.0)) { return MTLShaderValidationDisabled; }
- (id)reflection { return nil; }
- (uint64_t)uniqueIdentifier { return [self globalTraceObjectID]; }
- (uint64_t)gpuAddress { return 0; }
@end

static void directSanitizeToken(char* dst, size_t cap, const char* src, const char* fallback)
{
    if (!dst || cap == 0)
        return;
    if (!src || !*src) {
        std::snprintf(dst, cap, "%s", fallback ? fallback : "none");
        return;
    }
    size_t out = 0;
    for (; src[out] && out + 1 < cap; ++out) {
        const unsigned char c = static_cast<unsigned char>(src[out]);
        dst[out] = (c <= 0x20 || c >= 0x7f) ? '_' : static_cast<char>(c);
    }
    dst[out] = '\0';
}

static void directSanitizeToken(char* dst, size_t cap, NSString* value, const char* fallback)
{
    directSanitizeToken(dst, cap, value ? value.UTF8String : nullptr, fallback);
}

static NSString* directFunctionDiagnosticName(id<MTLFunction> function)
{
    if (!function)
        return nil;
    if ([function isKindOfClass:[NAMDirectFunction class]]) {
        auto* fn = (NAMDirectFunction*)function;
        return fn.entryName ?: fn.name;
    }
    return function.name;
}

static void directExtractDrawShaders(const char* what, NSString* fallbackVs, NSString* fallbackFs,
                                     char* vsOut, size_t vsCap, char* fsOut, size_t fsCap)
{
    if (what) {
        if (const char* tag = std::strstr(what, "(vs=")) {
            const char* vsStart = tag + 4;
            if (const char* fsSep = std::strstr(vsStart, " fs=")) {
                const char* fsStart = fsSep + 4;
                if (const char* close = std::strchr(fsStart, ')')) {
                    const std::string vs(vsStart, size_t(fsSep - vsStart));
                    const std::string fs(fsStart, size_t(close - fsStart));
                    directSanitizeToken(vsOut, vsCap, vs.c_str(), "none");
                    directSanitizeToken(fsOut, fsCap, fs.c_str(), "none");
                    return;
                }
            }
        }
    }
    directSanitizeToken(vsOut, vsCap, fallbackVs, "none");
    directSanitizeToken(fsOut, fsCap, fallbackFs, "none");
}

@interface NAMDirectDepthStencil : NAMDirectObject <MTLDepthStencilState> {
@public
    piano_render_depth_stencil nativeState;
}
@end
@implementation NAMDirectDepthStencil
- (MTLResourceID)gpuResourceID { return {[self globalTraceObjectID]}; }
- (uint64_t)uniqueIdentifier { return [self globalTraceObjectID]; }
- (BOOL)readsDepth
{
    return nativeState.depth_compare != MTLCompareFunctionAlways &&
           nativeState.depth_compare != MTLCompareFunctionNever;
}
- (BOOL)writesDepth { return nativeState.depth_write != 0; }
- (BOOL)readsStencil
{
    auto opReads = [](uint8_t op) {
        return op == MTLStencilOperationIncrementClamp || op == MTLStencilOperationDecrementClamp ||
               op == MTLStencilOperationInvert || op == MTLStencilOperationIncrementWrap ||
               op == MTLStencilOperationDecrementWrap;
    };
    auto faceReads = [&](uint8_t has, const piano_render_stencil& s) {
        if (!has) return false;
        if (s.compare != MTLCompareFunctionAlways && s.compare != MTLCompareFunctionNever && s.read_mask != 0)
            return true;
        return s.write_mask != 0 && (opReads(s.stencil_fail) || opReads(s.depth_fail) || opReads(s.depth_pass));
    };
    return faceReads(nativeState.has_front, nativeState.front) || faceReads(nativeState.has_back, nativeState.back);
}
- (BOOL)writesStencil
{
    auto faceWrites = [](uint8_t has, const piano_render_stencil& s) {
        return has != 0 && s.write_mask != 0 &&
               (s.stencil_fail != MTLStencilOperationKeep || s.depth_fail != MTLStencilOperationKeep ||
                s.depth_pass != MTLStencilOperationKeep);
    };
    return faceWrites(nativeState.has_front, nativeState.front) || faceWrites(nativeState.has_back, nativeState.back);
}
@end

static piano_render_shader shader(id<MTLFunction> function, MTLFunctionType type, id<MTLDevice> device,
                                  bool required = true)
{
    if (!function) {
        if (!required)
            return {};
        throw std::invalid_argument(type == MTLFunctionTypeVertex
            ? "missing Direct vertex render shader"
            : "missing Direct fragment render shader");
    }
    verifyObject((NAMDirectObject*)function, [NAMDirectFunction class], device);
    // The mesh function of a mesh pipeline takes the vertex function's place (makeRenderPipelineOfCount).
    if (function.functionType != type && !(type == MTLFunctionTypeVertex && function.functionType == MTLFunctionTypeMesh))
        throw std::invalid_argument(type == MTLFunctionTypeVertex
            ? "Direct vertex render shader has non-vertex function type"
            : "Direct fragment render shader has non-fragment function type");
    auto* fn = (NAMDirectFunction*)function;
    // A specialized function (newFunctionWithDescriptor: with a specializedName, as Core Animation makes all of its
    // shaders) keeps its library entry in entryName; name is the caller's label for the specialization.
    return {fn.libraryBytes.bytes, fn.libraryBytes.length, (fn.entryName ?: fn.name).UTF8String, nullptr, 0,
            directContentHash(fn.parsedAIR)};
}

// The tessellation state of a post-tessellation vertex function ([[patch(...)]]). Every other pipeline
// leaves it unstated: the function is asked only when the descriptor states something a patch pipeline
// can read, which no ordinary one does but through a constant or per-instance attribute.
static piano_render_tessellation directTessellation(MTLRenderPipelineDescriptor* desc)
{
    bool stated = desc.maxTessellationFactor != 16 || desc.tessellationFactorScaleEnabled ||
                  desc.tessellationFactorFormat != MTLTessellationFactorFormatHalf ||
                  desc.tessellationControlPointIndexType != MTLTessellationControlPointIndexTypeNone ||
                  desc.tessellationFactorStepFunction != MTLTessellationFactorStepFunctionConstant ||
                  desc.tessellationOutputWindingOrder != MTLWindingClockwise ||
                  desc.tessellationPartitionMode != MTLTessellationPartitionModePow2;
    for (NSUInteger i = 0; !stated && desc.vertexDescriptor && i < native::vfd::kMaxAttributes; ++i) {
        auto* attribute = desc.vertexDescriptor.attributes[i];
        stated = attribute.format != MTLVertexFormatInvalid && attribute.bufferIndex < native::buffer_slots &&
                 desc.vertexDescriptor.layouts[attribute.bufferIndex].stepFunction != MTLVertexStepFunctionPerVertex;
    }
    if (!stated || desc.vertexFunction.patchType == MTLPatchTypeNone)
        return {};
    if (desc.tessellationFactorFormat != MTLTessellationFactorFormatHalf)
        throw std::invalid_argument("tessellationFactorFormat must be MTLTessellationFactorFormatHalf");
    return {.max_factor = u32(desc.maxTessellationFactor),
            .partition_mode = u32(desc.tessellationPartitionMode),
            .factor_step_function = u32(desc.tessellationFactorStepFunction),
            .output_winding = u32(desc.tessellationOutputWindingOrder),
            .control_point_index_type = u32(desc.tessellationControlPointIndexType),
            .factor_scale_enabled = desc.tessellationFactorScaleEnabled};
}

// `amplificationCount` above one builds the pipeline a draw of that many amplifications takes.
static id<MTLRenderPipelineState> makeRenderPipelineOfCount(id<MTLDevice> device, MTLRenderPipelineDescriptor* desc,
                                                            const native::DirectShaderArchiveAccess& archive,
                                                            NSUInteger amplificationCount)
{
    if (!desc)
        throw std::invalid_argument("missing Direct render pipeline descriptor");
    // Metal's own two rules (system device, API validation): "maxVertexAmplificationCount (0)
    // cannot be set to zero." and "maxVertexAmplificationCount (9) is not supported on this
    // device. See supportsVertexAmplificationCount:(NSUInteger)."
    if (!desc.maxVertexAmplificationCount) {
        throw std::invalid_argument("maxVertexAmplificationCount (0) cannot be set to zero.");
    }
    if (desc.maxVertexAmplificationCount > kDirectVertexAmplificationMax) {
        char detail[160];
        std::snprintf(detail, sizeof(detail),
                      "maxVertexAmplificationCount (%lu) is not supported on this device. See supportsVertexAmplificationCount:.",
                      (unsigned long)desc.maxVertexAmplificationCount);
        throw std::invalid_argument(detail);
    }

    piano_render_pipeline_desc p;
    piano_render_pipeline_defaults(&p);
    p.vertex = shader(desc.vertexFunction, MTLFunctionTypeVertex, device, true);
    p.fragment = shader(desc.fragmentFunction, MTLFunctionTypeFragment, device, false);
    const auto vertexConstants = renderConstants((NAMDirectFunction*)desc.vertexFunction);
    const auto fragmentConstants = desc.fragmentFunction
        ? renderConstants((NAMDirectFunction*)desc.fragmentFunction)
        : std::vector<piano_render_constant>{};
    p.vertex.constants = vertexConstants.data();
    p.vertex.constant_count = vertexConstants.size();
    p.fragment.constants = fragmentConstants.data();
    p.fragment.constant_count = fragmentConstants.size();
    p.samples = u32(desc.rasterSampleCount);
    p.depth_format = directPipelineDepthFormat(desc);
    p.amplification_max = u32(desc.maxVertexAmplificationCount);
    p.amplification_count = u32(amplificationCount);
    p.alpha_to_coverage = desc.alphaToCoverageEnabled;
    p.alpha_to_one = desc.alphaToOneEnabled;
    p.rasterizer_discard = !desc.rasterizationEnabled;
    for (NSUInteger i = 0; i < std::size(p.blend); ++i) {
        auto* color = desc.colorAttachments[i];
        // Metal 26's Unspecialized mask (0x10) behaves as All until a pipeline is specialized (DirectMetal4Compiler.inc,
        // whose descriptors come here without it); the Mac's GPU writes every channel for it, alone or with other bits (W-136 B22).
        const auto mask = (color.writeMask & 0x10) ? MTLColorWriteMaskAll : color.writeMask;
        // Gen8 components are RGBA in ascending bit order. Metal is descending.
        const uint8_t nativeMask = ((mask & 8) >> 3) | ((mask & 4) >> 1) | ((mask & 2) << 1) | ((mask & 1) << 3);
        p.color_formats[i] = u32(color.pixelFormat);
        // A coded attachment renders to its companion image, whose alpha stays one where the format has none.
        const auto coded = directFormat(color.pixelFormat);
        const auto codec = coded ? tex::video_codec(coded->texture) : std::nullopt;
        if (codec)
            p.color_formats[i] = tex::format_info(codec->image).metal;
        if (codec && codec->extended())
            p.extended_range[i] = directExtendedRange(*codec);
        p.blend[i] = {uint8_t(color.blendingEnabled), uint8_t(codec && !codec->alpha ? nativeMask & 7 : nativeMask),
                      u8(color.rgbBlendOperation), u8(color.alphaBlendOperation),
                      u8(color.sourceRGBBlendFactor), u8(color.destinationRGBBlendFactor),
                      u8(color.sourceAlphaBlendFactor), u8(color.destinationAlphaBlendFactor)};
    }
    for (NSUInteger i = 0; desc.vertexDescriptor && i < std::size(p.layouts); ++i) {
        auto* attribute = desc.vertexDescriptor.attributes[i];
        auto* layout = desc.vertexDescriptor.layouts[i];
        p.attributes[i] = {u32(attribute.format), u32(attribute.offset), u32(attribute.bufferIndex)};
        const uint32_t stride = layout.stride == MTLBufferLayoutStrideDynamic
            ? PIANO_RENDER_VERTEX_STRIDE_DYNAMIC : u32(layout.stride);
        p.layouts[i] = {stride, u32(layout.stepFunction), u32(layout.stepRate)};
    }
    const bool mesh = desc.vertexFunction.functionType == MTLFunctionTypeMesh;
    if (!mesh)
        p.tessellation = directTessellation(desc);
    NAMDirectRenderPipeline* state = [mesh ? NAMDirectMeshPipeline.class : NAMDirectRenderPipeline.class new];
    state.device = device;
    state.label = desc.label;
    state->indirectCommands = desc.supportIndirectCommandBuffers;
    for (NSUInteger i = 0; i < state->recordColors.size(); ++i)
        state->recordColors[i] = uint16_t(desc.colorAttachments[i].pixelFormat);
    state->recordDepth = uint16_t(desc.depthAttachmentPixelFormat);
    state->recordStencil = uint16_t(desc.stencilAttachmentPixelFormat);
    state->recordSamples = uint16_t(desc.rasterSampleCount);
    state->vertexName = directFunctionDiagnosticName(desc.vertexFunction) ?: @"none";
    state->fragmentName = directFunctionDiagnosticName(desc.fragmentFunction) ?: @"none";
    piano_render_pipeline* pipeline = nullptr;
    checkedRender(directCreateLinkedRenderPipeline(gDirectDeviceState->backend->render, &p, &pipeline, desc, archive));
    state->pipeline.reset(pipeline, piano_render_pipeline_destroy);
    directRenderLinks(state, desc);
    state->amplificationMax = desc.maxVertexAmplificationCount;
    if (desc.maxVertexAmplificationCount > 1 && amplificationCount <= 1) {
        // The draws of two or more amplifications take their own pipelines, made on first use.
        state->amplificationDescriptor = [desc copy];
    }
    return state;
}
// `rpso` fields: SAMPLES DEPTH STENCIL C0 .. the last color attachment with a format.
static void directRecordDescribeRenderPipeline(id pipeline, char* out, size_t size)
{
    if (![pipeline isKindOfClass:NAMDirectRenderPipeline.class])
        return;
    auto* state = (NAMDirectRenderPipeline*)pipeline;
    size_t last = 0;
    for (size_t i = 0; i < state->recordColors.size(); ++i)
        if (state->recordColors[i])
            last = i;
    int n = std::snprintf(out, size, "%u %u %u", unsigned(std::max<uint16_t>(state->recordSamples, 1)),
                          unsigned(state->recordDepth), unsigned(state->recordStencil));
    for (size_t i = 0; i <= last && n > 0 && size_t(n) < size; ++i)
        n += std::snprintf(out + n, size - size_t(n), " %u", unsigned(state->recordColors[i]));
}
static id<MTLRenderPipelineState> makeRenderPipeline(id<MTLDevice> device, MTLRenderPipelineDescriptor* desc,
                                                     const native::DirectShaderArchiveAccess& archive)
{
    if (desc.vertexFunction.functionType == MTLFunctionTypeMesh)   // makeDirectMeshPipeline makes those
        throw std::invalid_argument("Direct vertex render shader has non-vertex function type");
    return makeRenderPipelineOfCount(device, desc, archive, 0);
}
@implementation NAMDirectRenderPipeline (Amplification)
- (piano_render_pipeline*)pipelineForAmplificationCount:(NSUInteger)count
{
    if (!count || count > kDirectVertexAmplificationMax)
        return pipeline.get();
    std::lock_guard lock(amplificationMutex);
    if (!amplified[count]) {
        // No binary archive asks for this count: the variant is compiled from the functions.
        const native::DirectShaderArchiveAccess none{};
        auto* variant = (NAMDirectRenderPipeline*)makeRenderPipelineOfCount(self.device, amplificationDescriptor, none, count);
        amplified[count] = variant->pipeline;
    }
    return amplified[count].get();
}
@end

static void colorClear(piano_render_attachment& attachment, MTLClearColor color,
                       NAMDirectTexture* texture, NSUInteger index)
{
    const auto format = MTLPixelFormat(attachment.format);
    switch (format) {
    // Every color row whose FormatCaps projection is render-native. Keep this
    // list explicit: the catalog-driven host test fails if a new renderable
    // row does not also gain a clear encoding here. The canonical ROP packer
    // owns UNORM/SNORM, integer, float, packed and sRGB quantization; video and XR
    // attachments are their companion image here (directConvertedPass).
    case MTLPixelFormatA8Unorm:
    case MTLPixelFormatR8Unorm:
    case MTLPixelFormatR8Unorm_sRGB:
    case MTLPixelFormatR8Snorm:
    case MTLPixelFormatR8Uint:
    case MTLPixelFormatR8Sint:
    case MTLPixelFormatR16Unorm:
    case MTLPixelFormatR16Snorm:
    case MTLPixelFormatR16Uint:
    case MTLPixelFormatR16Sint:
    case MTLPixelFormatR16Float:
    case MTLPixelFormatRG8Unorm:
    case MTLPixelFormatRG8Unorm_sRGB:
    case MTLPixelFormatRG8Snorm:
    case MTLPixelFormatRG8Uint:
    case MTLPixelFormatRG8Sint:
    case MTLPixelFormatB5G6R5Unorm:
    case MTLPixelFormatA1BGR5Unorm:
    case MTLPixelFormatABGR4Unorm:
    case MTLPixelFormatBGR5A1Unorm:
    case MTLPixelFormatR32Uint:
    case MTLPixelFormatR32Sint:
    case MTLPixelFormatR32Float:
    case MTLPixelFormatRG16Unorm:
    case MTLPixelFormatRG16Snorm:
    case MTLPixelFormatRG16Uint:
    case MTLPixelFormatRG16Sint:
    case MTLPixelFormatRG16Float:
    case MTLPixelFormatRGBA8Unorm:
    case MTLPixelFormatRGBA8Unorm_sRGB:
    case MTLPixelFormatRGBA8Snorm:
    case MTLPixelFormatRGBA8Uint:
    case MTLPixelFormatRGBA8Sint:
    case MTLPixelFormatBGRA8Unorm:
    case MTLPixelFormatBGRA8Unorm_sRGB:
    case MTLPixelFormatRGB10A2Unorm:
    case MTLPixelFormatRGB10A2Uint:
    case MTLPixelFormatRG11B10Float:
    case MTLPixelFormatRGB9E5Float:
    case MTLPixelFormatBGR10A2Unorm:
    case MTLPixelFormatRG32Uint:
    case MTLPixelFormatRG32Sint:
    case MTLPixelFormatRG32Float:
    case MTLPixelFormatRGBA16Unorm:
    case MTLPixelFormatRGBA16Snorm:
    case MTLPixelFormatRGBA16Uint:
    case MTLPixelFormatRGBA16Sint:
    case MTLPixelFormatRGBA16Float:
    case MTLPixelFormatRGBA32Uint:
    case MTLPixelFormatRGBA32Sint:
    case MTLPixelFormatRGBA32Float:
        directColorClear(attachment, color);
        return;
    default:
        break;
    }
    const char* name = MTLPixelFormatGetName ? MTLPixelFormatGetName(format) : nullptr;
    if (!name || (format != MTLPixelFormatInvalid && !strcmp(name, "MTLPixelFormatInvalid")))
        name = "Unknown";
    char detail[384];
    std::snprintf(detail, sizeof(detail),
        "unsupported Direct color clear format=%llu name=%s attachment_index=%lu "
        "width=%lu height=%lu usage=0x%lx storage=%s",
        (unsigned long long)format, name, (unsigned long)index,
        (unsigned long)texture.width, (unsigned long)texture.height, (unsigned long)texture.usage,
        piano::direct::storage_mode_name(static_cast<uint64_t>(texture.storageMode)));
    throw std::invalid_argument(detail);
}

// MTLStoreActionUnknown is the deferred form AppleMetalOpenGLRenderer (GL on
// Metal) puts in the descriptor: the real action arrives later through
// -setColorStoreAction:atIndex: / -setDepthStoreAction: / -setStencilStoreAction:
// before endEncoding. Keep a conservative action until then, and defer only
// those passes' native begin so the final action also controls MSAA resolve.
struct DirectPassInputs {
    // One attachment, read once: WindowServer begins about 60 passes a frame on its main thread, and every property is a
    // message. The descriptor owns what this names and does not change during the call.
    struct Slot {
        __unsafe_unretained MTLRenderPassAttachmentDescriptor* input = nil;   // nil: no texture, no attachment
        __unsafe_unretained NAMDirectTexture* texture = nil;                  // verified by makeRenderPass
        __unsafe_unretained NAMDirectTexture* resolve = nil;
        MTLLoadAction load = MTLLoadActionDontCare;
        MTLStoreAction store = MTLStoreActionDontCare;

        uint32_t storeAction() const
        {
            if (store == MTLStoreActionUnknown)
                return u32(resolve ? MTLStoreActionStoreAndMultisampleResolve : MTLStoreActionStore);
            return u32(store);
        }
    };
    std::array<Slot, 8> colors;
    Slot depth, stencil;
    bool deferredStore = false;   // any Unknown, also of a slot without a texture (a GL pass)
    bool converted = false;       // an attachment directConvertedPass may replace

    explicit DirectPassInputs(__unsafe_unretained MTLRenderPassDescriptor* descriptor)
    {
        const auto read = [this](Slot& slot, void* attachment) {
            __unsafe_unretained auto input = (__bridge MTLRenderPassAttachmentDescriptor*)attachment;
            const auto store = ((MTLStoreAction (*)(id, SEL))objc_msgSend)(input, @selector(storeAction));
            deferredStore |= store == MTLStoreActionUnknown;
            void* texture = directPeek(input, @selector(texture));
            if (!texture)
                return;
            slot.input = input;
            slot.load = input.loadAction;
            slot.store = store;
            slot.texture = (__bridge NAMDirectTexture*)texture;
            slot.resolve = (__bridge NAMDirectTexture*)directPeek(input, @selector(resolveTexture));
        };
        void* array = directPeek(descriptor, @selector(colorAttachments));
        for (NSUInteger i = 0; i < colors.size(); ++i) {
            read(colors[i], directPeekAt(array, i));
            converted |= directConvertedAttachment(colors[i].texture) || directConvertedAttachment(colors[i].resolve);
        }
        read(depth, directPeek(descriptor, @selector(depthAttachment)));
        read(stencil, directPeek(descriptor, @selector(stencilAttachment)));
        // Its resolve filter, or the stencil beside it, may need directReplacedDepth.
        converted |= depth.resolve != nil || directSplitDepth16(depth.texture, stencil.texture);
    }
};

static PassHandle beginRenderPass(const piano_render_pass_desc& pass, __unsafe_unretained NAMDirectBuffer* visibilityBuffer,
                                  bool visibilityAccumulate)
{
    piano_render_encoder* encoder = nullptr;
    checkedRender(piano_render_begin(&pass, &encoder));
    PassHandle handle(encoder, piano_render_encoder_destroy);
    if (visibilityBuffer) {
        const auto view = [visibilityBuffer viewAt:0 length:visibilityBuffer.length];
        checkedRender(piano_render_set_visibility_buffer(encoder,
            {visibilityBuffer->backing.get(), view.offset, view.length}));
        checkedRender(piano_render_set_visibility_result_type(encoder,
            visibilityAccumulate ? PIANO_RENDER_VISIBILITY_ACCUMULATE : PIANO_RENDER_VISIBILITY_RESET));
    }
    return handle;
}

static piano_render_surface directAttachmentSurface(__unsafe_unretained NAMDirectTexture* texture, NSUInteger level,
                                                    NSUInteger slice)
{
    return level || slice ? [texture renderSurface:level slice:slice]
                          : texture->_firstSurface.get([&] { return [texture renderSurface:0 slice:0]; });
}

// Metal 26 visibilityResultType (W-136 Q6): Accumulate adds a pass's results to the visibility buffer's values.
static bool directVisibilityAccumulate(MTLRenderPassDescriptor* descriptor)
{
    if (@available(macOS 26.0, *)) {
        switch (descriptor.visibilityResultType) {
        case MTLVisibilityResultTypeReset: return false;
        case MTLVisibilityResultTypeAccumulate: return true;
        }
        throw std::invalid_argument("unsupported Direct visibility result type");
    }
    return false;
}

struct DirectTileState;   // DirectTile.inc
struct DirectMeshState;   // DirectMesh.inc
@interface NAMDirectRenderEncoder : NAMDirectEncoder <MTLRenderCommandEncoder> {
@public
    // What a tile dispatch needs of the pass. The arena holds the textures.
    struct Target {
        __unsafe_unretained NAMDirectTexture* texture;
        NSUInteger level, slice, plane;
    };
    std::array<Target, 8> targets;
    std::array<NSUInteger, 2> renderArea, tileSize;
    NSUInteger renderLayers, renderSamples;
    std::shared_ptr<DirectTileState> tile;   // from the first tile call on
    std::shared_ptr<DirectMeshState> mesh;   // from the first mesh call on
    std::shared_ptr<piano_render_encoder> pass;
    std::shared_ptr<piano_render_pass_desc> deferredPass; // Two kilobytes, only for a pass whose store actions are open.
    NAMDirectBuffer* visibilityBuffer;
    // The attachments' storage (resolve targets not included), and whether a bound or argument-declared resource the
    // replay reads overlaps it (DirectRenderLink::readsAttachment).
    std::vector<DirectRange> attachmentRanges;
    bool readsAttachment;
    bool visibilityAccumulate;
    std::shared_ptr<piano::direct::DirectCommandArena> _arena;   // the command buffer's, until endEncoding
}
@end

// The tile of a pass that names none, as Apple's GPUs choose for small pixels.
static constexpr NSUInteger kDirectTileSize = 32;

// Fills `encoder` from the pass descriptor: its native encoder (or, deferred, the descriptor), visibility and ranges.
static void makeRenderPass(__unsafe_unretained NAMDirectCommandBuffer* commands,
                           __unsafe_unretained MTLRenderPassDescriptor* descriptor, const DirectPassInputs& inputs,
                           bool sampled, __unsafe_unretained NAMDirectRenderEncoder* encoder)
{
    __unsafe_unretained id<MTLDevice> device = commands->_device;
    if (!descriptor)
        throw std::invalid_argument("unsupported Direct render pass feature: null descriptor");
    __unsafe_unretained NAMDirectRateMap* rateMap = (__bridge NAMDirectRateMap*)directPeek(descriptor, @selector(rasterizationRateMap));
    verifyObject(rateMap, [NAMDirectRateMap class], device);
    // imageblockSampleLength needs nothing: the engine gives the pass what its draws' fragment functions use
    // (attach_imageblock).
    if (descriptor.threadgroupMemoryLength)
        throw std::invalid_argument("unsupported Direct render pass feature: threadgroupMemoryLength");

    __unsafe_unretained NAMDirectBuffer* visibilityBuffer =
        (__bridge NAMDirectBuffer*)directPeek(descriptor, @selector(visibilityResultBuffer));
    verifyObject(visibilityBuffer, [NAMDirectBuffer class], device);

    encoder->_arena = [commands commandArena];
    const auto hold = [commands, arena = encoder->_arena.get()](__unsafe_unretained id object) {
        arena->hold((__bridge CFTypeRef)object);
        if (commands->_heapTracked)
            [commands holdReference:object];
    };

    piano_render_pass_desc pass;
    piano_render_pass_defaults(&pass);
    // Validate and encode every clear before retaining resources, resolving
    // backing IOVAs, tracking ranges or creating a native render encoder.
    // A refusal therefore costs one command-buffer error, not a partial pass.
    auto& attachmentRanges = encoder->attachmentRanges;
    for (NSUInteger i = 0; i < std::size(pass.colors); ++i) {
        const auto& slot = inputs.colors[i];
        if (!slot.input || slot.load != MTLLoadActionClear)
            continue;
        verifyObject(slot.texture, [NAMDirectTexture class], device);
        pass.colors[i].format = directAttachmentFacts(slot.texture).format;
        colorClear(pass.colors[i], ((MTLRenderPassColorAttachmentDescriptor*)slot.input).clearColor, slot.texture, i);
    }
    pass.layers = u32(std::max(NSUInteger(1), descriptor.renderTargetArrayLength));
    const NSUInteger areaWidth = descriptor.renderTargetWidth, areaHeight = descriptor.renderTargetHeight;
    pass.width = u32(areaWidth);
    pass.height = u32(areaHeight);
    bool haveAttachment = false;
    auto setAttachment = [&](piano_render_attachment& output, const DirectPassInputs::Slot& slot) {
        __unsafe_unretained MTLRenderPassAttachmentDescriptor* input = slot.input;
        if (!input)
            return;
        __unsafe_unretained NAMDirectTexture* texture = slot.texture;
        verifyObject(texture, [NAMDirectTexture class], device);
        const auto facts = directAttachmentFacts(texture);
        hold(texture);
        const NSUInteger level = input.level;
        // The attachment's first layer and its layer count are checked against the texture's own layout
        // (directAttachmentSlice, as the split stencil plane does): a cube's faces (Metal's arrayLength counts
        // cubes), a 3D texture's depth planes at that level, an array view's slices. A layered pass must fit
        // in what follows, or its stores would reach other mips or other faces of the backing.
        const NSUInteger first = directAttachmentSlice(texture, level, input.slice, input.depthPlane, pass.layers);
        const auto& mip = texture->layout->mips()[level];
        if (areaWidth > mip.width || areaHeight > mip.height)
            throw std::invalid_argument("Direct render area exceeds the attachment");
        const NSUInteger samples = facts.samples;
        if (haveAttachment && pass.samples != samples)
            throw std::invalid_argument("Direct render attachments have differing sample counts");
        haveAttachment = true;
        pass.width = pass.width ? std::min(pass.width, mip.width) : mip.width;
        pass.height = pass.height ? std::min(pass.height, mip.height) : mip.height;
        pass.samples = u32(samples);
        output.format = facts.format;
        output.load = u32(slot.load);
        output.store = slot.storeAction();
        output.backing = directAttachmentSurface(texture, level, first);
        const auto storage = [texture directRange];
        attachmentRanges.push_back(storage);
        if (texture->backing) {
            auto color = storage.region(output.backing.memory.offset, mip.slice_bytes, pass.layers);
            color.stride = output.backing.layer_stride;
            [commands trackRange:color write:true];
        }
        if (output.backing.flags.buffer) {
            auto flags = storage.region(output.backing.flags.offset, mip.flag_slice_bytes, pass.layers);
            flags.stride = output.backing.flag_layer_stride;
            [commands trackRange:flags write:true];
        }
        if (__unsafe_unretained NAMDirectTexture* resolve = slot.resolve) {
            verifyObject(resolve, [NAMDirectTexture class], device);
            hold(resolve);
            // Memory hazard: a memoryless texture has no memory to resolve into (Metal: "resolveTexture must
            // not be Memoryless"; without validation the command buffer fails, measured on an M5 Pro).
            if (resolve.storageMode == MTLStorageModeMemoryless)
                throw std::invalid_argument("Direct resolve attachment must not be memoryless");
            if (resolve.pixelFormat != texture.pixelFormat || resolve.sampleCount != 1)
                throw std::invalid_argument("invalid Direct resolve attachment");
            const NSUInteger resolveFirst = directAttachmentSlice(resolve, input.resolveLevel, input.resolveSlice,
                                                                  input.resolveDepthPlane, pass.layers);
            const auto& resolvedMip = resolve->layout->mips()[input.resolveLevel];
            if (resolvedMip.width < pass.width || resolvedMip.height < pass.height)
                throw std::invalid_argument("Direct resolve attachment is smaller than the render area");
            output.resolve = directAttachmentSurface(resolve, input.resolveLevel, resolveFirst);
            auto color = [resolve directRange].region(output.resolve.memory.offset, resolvedMip.slice_bytes, pass.layers);
            color.stride = output.resolve.layer_stride;
            [commands trackRange:color write:true];
            if (output.resolve.flags.buffer) {
                auto flags = [resolve directRange].region(output.resolve.flags.offset, resolvedMip.flag_slice_bytes, pass.layers);
                flags.stride = output.resolve.flag_layer_stride;
                [commands trackRange:flags write:true];
            }
        }
    };
    for (NSUInteger i = 0; i < std::size(pass.colors); ++i)
        setAttachment(pass.colors[i], inputs.colors[i]);
    setAttachment(pass.depth, inputs.depth);
    setAttachment(pass.stencil, inputs.stencil);
    if (!haveAttachment)
        pass.samples = u32(std::max(NSUInteger(1), descriptor.defaultRasterSampleCount));
    const auto stencilFormat = pass.stencil.format;
    switch (stencilFormat) {
    case MTLPixelFormatInvalid:
    case MTLPixelFormatStencil8:
    case MTLPixelFormatDepth32Float_Stencil8:
    case MTLPixelFormatX32_Stencil8:
    case tex::format_info(tex::Format::depth24_stencil8).metal:
    case tex::format_info(tex::Format::x24_stencil8).metal:
        break;
    default:
        throw std::invalid_argument("Direct stencil attachment requires a stencil plane");
    }
    if (inputs.depth.input || inputs.stencil.input)
        directDepthStencilAttachments(pass, descriptor);
    // Preserve the Metal attachment format after selecting its storage plane.
    pass.stencil.format = stencilFormat;
    // Custom sample positions: Apple's descriptor keeps 2, 4 or 8 of them, each in [0, 1)
    // (it asserts on anything else, measured on an M5 Pro); count 0 is the standard pattern.
    if (const NSUInteger positions = [descriptor getSamplePositions:nullptr count:0]) {
        // Bounds: the engine descriptor holds eight positions.
        if (positions > std::size(pass.sample_positions))
            throw std::invalid_argument("Direct render pass has more sample positions than Metal allows");
        MTLSamplePosition read[std::size(pass.sample_positions)];
        [descriptor getSamplePositions:read count:positions];
        pass.sample_position_count = u32(positions);
        for (NSUInteger i = 0; i < positions; ++i) {
            pass.sample_positions[i][0] = read[i].x;
            pass.sample_positions[i][1] = read[i].y;
        }
    }
    // The rates that a map asks for, where a pass can have them (DirectRateMap.inc).
    if (rateMap && rateMap->_rates && pass.layers == 1 && pass.samples <= native::render::ShadingRates::max_samples &&
        pass.width <= rateMap->_screen.width && pass.height <= rateMap->_screen.height) {
        const auto view = [rateMap->_rates viewAt:0 length:rateMap->_rates.length];
        pass.shading_rates = {rateMap->_rates->backing.get(), view.offset, view.length};
        pass.rates_width = rateMap->_across;
        pass.rates_height = rateMap->_down;
        pass.rates_pitch = rateMap->_pitch;
        hold(rateMap->_rates);
    }
    if (visibilityBuffer)
        hold(visibilityBuffer);
    for (NSUInteger i = 0; i < encoder->targets.size(); ++i)
        if (__unsafe_unretained MTLRenderPassAttachmentDescriptor* input = inputs.colors[i].input)
            encoder->targets[i] = {inputs.colors[i].texture, input.level, input.slice, input.depthPlane};
    encoder->renderArea = {pass.width, pass.height};
    encoder->renderLayers = pass.layers;
    encoder->renderSamples = pass.samples;
    encoder->tileSize = {descriptor.tileWidth ?: kDirectTileSize, descriptor.tileHeight ?: kDirectTileSize};
    pass.stage_samples = sampled && directRenderPassSamplesStages(descriptor);
    encoder->visibilityBuffer = visibilityBuffer;
    encoder->visibilityAccumulate = directVisibilityAccumulate(descriptor);
    // A deferred pass begins in endEncoding after its final store actions have been applied.
    if (inputs.deferredStore)
        encoder->deferredPass = std::make_shared<piano_render_pass_desc>(pass);
    else
        encoder->pass = beginRenderPass(pass, visibilityBuffer, encoder->visibilityAccumulate);
}

struct DirectRenderRepack {
    BufferHandle shadow;
    uint32_t row_pitch = 0;
    uint64_t size = 0;
};
struct DirectRenderRepackBatch {
    std::unordered_map<const void*, DirectRenderRepack> staged;
    std::vector<render::Blit> uploads;
    render::IndexSnapshots* snapshots;
    size_t indexBytes;
};
static thread_local DirectRenderRepackBatch* directRenderRepackBatch;
struct DirectRenderRepackScope {
    DirectRenderRepackBatch* previous;
    explicit DirectRenderRepackScope(DirectRenderRepackBatch& batch)
        : previous(std::exchange(directRenderRepackBatch, &batch)) {}
    ~DirectRenderRepackScope() { directRenderRepackBatch = previous; }
};

static bool directOverlapsAny(const std::vector<DirectRange>& ranges, const DirectRange& range)
{
    return std::ranges::any_of(ranges, [&](const DirectRange& other) { return other.overlaps(range); });
}

// Queues render work on the worker; a timeout or a lost queue marks the device.
template <class Submit>
static void directQueueRender(Submit&& submit)
{
    auto& renderer = render::unwrap(gDirectDeviceState->backend->render);
    try {
        submit(renderer);
    } catch (const std::system_error& error) {
        const auto code = error.code().value();
        if (code == kIOReturnTimeout || code == kIOReturnBusy)
            gDirectDeviceState->renderFence.timeout();
        if (renderer.lost())
            directLoseDevice();
        throw;
    } catch (...) {
        if (renderer.lost())
            directLoseDevice();
        throw;
    }
}

// Ends a render pass on the worker: encode, account (with the reason it does not continue into the
// next render pass), and queue it behind earlier work.
static void directSubmitRenderPass(piano_render_encoder* pass, DirectPassEnd why)
{
    piano_render_commands* raw = nullptr;
    checkedRender(piano_render_end(gDirectDeviceState->backend->render, pass, &raw));
    DrawList commands(raw, piano_render_commands_destroy);
    const auto& encoded = render::unwrap(commands.get());
    if (encoded.refused_draws())
        piano::direct::record_draw_refusal("encode", encoded.refusal().c_str(), encoded.refused_draws());
    gDirectPassEnds[unsigned(why)].fetch_add(1, std::memory_order_relaxed);
    if (auto* stats = render::RenderResidencyScope::worker_stats()) {
        stats->record(encoded);
        ++stats->pass_ends[unsigned(why)];
    }
    directQueueRender([&](render::DirectRenderEngine& renderer) { renderer.submit_pipelined(encoded); });
}

// What a draw takes from the calls before it. A call changes only the encoder's copy (DirectDrawState); the stream gets
// what is new since its last word on it, once, before the next operation that uses it (recordState).
struct DirectBufferEntry {
    __unsafe_unretained NAMDirectBuffer* buffer;
    uint64_t offset;
    uint32_t strideAndOne;   // of a vertex buffer's attributes; 0: the pipeline's
    uint8_t stage, index;
    bool operator==(const DirectBufferEntry& other) const
    {
        return buffer == other.buffer && offset == other.offset && strideAndOne == other.strideAndOne;
    }
};
struct DirectTextureEntry {
    __unsafe_unretained NAMDirectTexture* texture;
    uint32_t index;
    uint8_t stage;
    bool writable;  // [texture shaderStorageWritable] at setTexture time (storage textures)
    bool operator==(const DirectTextureEntry& other) const { return texture == other.texture; }
};
struct DirectSamplerEntry {
    __unsafe_unretained MTLSamplerDescriptor* descriptor;
    std::array<uint32_t, 2> clamps;   // the level of detail's least and most: two floats by their bits
    uint32_t index;
    uint8_t stage;
    bool operator==(const DirectSamplerEntry& other) const { return descriptor == other.descriptor && clamps == other.clamps; }
};
struct DirectPipelineEntry {
    __unsafe_unretained NAMDirectRenderPipeline* pipeline;
    bool operator==(const DirectPipelineEntry&) const = default;
};
// Values compare by their bits: a NaN or a negative zero is a value like another.
struct DirectRasterizerEntry {
    piano_render_rasterizer value;
    bool operator==(const DirectRasterizerEntry& other) const
    {
        using Bits = std::array<uint32_t, 5>;
        return std::bit_cast<Bits>(value) == std::bit_cast<Bits>(other.value);
    }
};
struct DirectDepthStencilEntry {
    piano_render_depth_stencil value;
    bool operator==(const DirectDepthStencilEntry& other) const
    {
        using Bits = std::array<uint64_t, 2>;
        return std::bit_cast<Bits>(value) == std::bit_cast<Bits>(other.value);
    }
};
struct DirectBlendColorEntry {
    std::array<uint32_t, 4> color;   // four floats
    bool operator==(const DirectBlendColorEntry&) const = default;
};
struct DirectStencilReferenceEntry {
    uint8_t front, back;
    bool operator==(const DirectStencilReferenceEntry&) const = default;
};
struct DirectScissorEntry {
    int32_t x, y, width, height;
};
// What an encoder begins with: nothing bound and zeros, but a depth comparison that always passes.
template <class Item>
static constexpr Item directDefaultState{};
template <>
constexpr DirectDepthStencilEntry directDefaultState<DirectDepthStencilEntry>{{.depth_compare = MTLCompareFunctionAlways}};

struct DirectRenderDiagState {
    const char* opName = "renderDraw";
    __unsafe_unretained NAMDirectRenderPipeline* pipeline = nil;   // the bound one: its amplification variants, its names
    // The encoder's viewports and scissor rectangles, for amplified draws; the backend holds number 0.
    std::span<const MTLViewport> viewports;
    std::span<const DirectScissorEntry> scissors;
    // The state an indirect command buffer's draws replace (directReplayExecute).
    const DirectRasterizerEntry* rasterizer = nullptr;
    const DirectDepthStencilEntry* depthStencil = nullptr;
    std::array<std::array<const DirectBufferEntry*, native::buffer_slots>, 2> buffers{};
    // What the lookups of each stage find, and whether its pipeline or buffers were set since they were counted.
    std::array<std::shared_ptr<const render::IndirectResources>, 2> lookups;
    std::array<bool, 2> uncounted{};
    uint32_t recordId = 0;
};

// A render encoder's recorded calls: typed entries in its command buffer's arena
// (DirectCommandArena.hpp), in call order, replayed by the encoder's render task. An entry names
// its objects unretained; the arena holds each one until the buffer retires.
enum class DirectRenderOp : uint8_t {
    State, Visibility, MemoryBarrier, Draw, DrawIndexed, DrawIndirect, DrawPatches, Indexed, Resources,
    Execute, DrawRecorded, Tile,
};
struct DirectRenderEntry {
    DirectRenderEntry* next = nullptr;
    DirectRenderOp op;
    uint8_t uncounted = 0;   // of a draw: the stages (a bit each) whose pipeline or buffers a call set since the draw before
    explicit DirectRenderEntry(DirectRenderOp kind) : op(kind) {}
};
// The state that is new since the entry before it. Its items follow the entry, eight-byte aligned, in the order of
// DirectStateKind.
enum DirectStateKind : uint8_t {
    DirectPipelineState = 1, DirectRasterizerState = 2, DirectDepthStencilState = 4, DirectBlendColorState = 8,
    DirectStencilReferenceState = 16, DirectBindingState = 32, DirectViewportState = 64, DirectScissorState = 128,
};
struct DirectStateEntry : DirectRenderEntry {
    DirectStateEntry() : DirectRenderEntry(DirectRenderOp::State) {}
    uint8_t kinds = 0;   // of the first five
    uint8_t buffers = 0, textures = 0, samplers = 0, viewports = 0, scissors = 0;
};
static_assert(sizeof(DirectStateEntry) == 16);
static_assert(!(sizeof(DirectBufferEntry) % 8 | sizeof(DirectTextureEntry) % 8 | sizeof(DirectSamplerEntry) % 8 |
                sizeof(DirectScissorEntry) % 8));
struct DirectStateItems {
    std::byte* at;
    explicit DirectStateItems(const DirectStateEntry* entry)
        : at(reinterpret_cast<std::byte*>(const_cast<DirectStateEntry*>(entry + 1))) {}
    template <class Item>
    static constexpr size_t bytes(size_t count) { return (count * sizeof(Item) + 7) & ~size_t(7); }
    template <class Item>
    Item* take(size_t count = 1)
    {
        static_assert(alignof(Item) <= 8 && std::is_trivially_copyable_v<Item> && std::is_trivially_destructible_v<Item>);
        return reinterpret_cast<Item*>(std::exchange(at, at + bytes<Item>(count)));
    }
};
// A state of one value: what the calls left, and the stream's last word on it. Without one (null) it has the default,
// unless the stream continues another one's state (`continues`), which it does not know.
template <class Item>
struct DirectValue {
    Item now;
    const Item* recorded;

    bool settled(bool continues) const { return recorded ? *recorded == now : !continues && now == directDefaultState<Item>; }
    void record(DirectStateItems& items) { recorded = new (items.take<Item>()) Item(now); }
};
// The same for the slots of one kind of binding.
template <class Item, size_t Places>
struct DirectPlaces {
    static_assert(Places <= 64);
    std::array<Item, Places> now;
    std::array<const Item*, Places> recorded;
    uint64_t changed;

    void set(size_t place, const Item& item)
    {
        now[place] = item;
        changed |= UINT64_C(1) << place;
    }
    // Forgets the changes that lead back to what the stream has; the number of the others.
    unsigned settle(bool continues)
    {
        if (!changed)
            return 0;
        for (uint64_t left = changed; left; left &= left - 1) {
            const auto place = unsigned(std::countr_zero(left));
            const Item* last = recorded[place];
            if (last ? *last == now[place] : !continues && now[place] == directDefaultState<Item>)
                changed &= ~(left & -left);
        }
        return unsigned(std::popcount(changed));
    }
    void record(DirectStateItems& items, unsigned count)
    {
        auto* item = items.take<Item>(count);
        for (; changed; changed &= changed - 1, ++item) {
            const auto place = unsigned(std::countr_zero(changed));
            recorded[place] = new (item) Item(now[place]);
        }
    }
};
// Several viewports or scissor rectangles are one value: the calls' (one in `one`, more in the arena) and the stream's.
template <class Item>
struct DirectPorts {
    Item one;
    const Item *now, *recorded;
    uint8_t count, recordedCount;

    void set(const Item& item)
    {
        one = item;
        now = &one;
        count = 1;
    }
    bool settled() const { return count == recordedCount && !std::memcmp(now, recorded, count * sizeof(Item)); }
    void record(DirectStateItems& items)
    {
        recorded = static_cast<Item*>(std::memcpy(items.take<Item>(count), now, count * sizeof(Item)));
        recordedCount = count;
    }
};
struct DirectDrawState {
    static constexpr size_t textureSlots = std::tuple_size_v<decltype(render::StageResources::textures)>;
    static constexpr size_t samplerSlots = std::tuple_size_v<decltype(render::StageResources::samplers)>;
    // The vertex function's slots, then the fragment function's; the buffers come first for host case dm-122, which reads them.
    DirectPlaces<DirectBufferEntry, 2 * native::buffer_slots> buffers;
    DirectPlaces<DirectTextureEntry, 2 * textureSlots> textures;
    DirectPlaces<DirectSamplerEntry, 2 * samplerSlots> samplers;
    uint8_t touched;     // the kinds (DirectStateKind) that calls set since recordState
    uint8_t uncounted;   // DirectRenderEntry::uncounted of the next draw
    bool continues;      // the draws of an execute call: what the encoder had set is not known
    DirectValue<DirectPipelineEntry> pipeline;
    DirectValue<DirectRasterizerEntry> rasterizer;
    DirectValue<DirectDepthStencilEntry> depthStencil;
    DirectValue<DirectBlendColorEntry> blendColor;
    DirectValue<DirectStencilReferenceEntry> stencilReference;
    DirectPorts<MTLViewport> viewports;
    DirectPorts<DirectScissorEntry> scissors;
};
static_assert(std::is_trivially_default_constructible_v<DirectDrawState>, "an encoder's zeroed memory is one");
struct DirectVisibilityEntry : DirectRenderEntry {
    DirectVisibilityEntry() : DirectRenderEntry(DirectRenderOp::Visibility) {}
    uint32_t mode = 0;
    uint64_t offset = 0;
};
struct DirectBarrierEntry : DirectRenderEntry {
    DirectBarrierEntry() : DirectRenderEntry(DirectRenderOp::MemoryBarrier) {}
    MTLBarrierScope scope = 0;
    MTLRenderStages after = 0, before = 0;
};
// The draw calls keep Metal's arguments; they are checked and narrowed at replay, where a
// refusal fails the command buffer with the draw's name. `amplification` is the encoder's
// count above one (an arena copy shared by the draws it covers), or null.
struct DirectDrawEntry : DirectRenderEntry {
    DirectDrawEntry() : DirectRenderEntry(DirectRenderOp::Draw) {}
    MTLPrimitiveType primitive{};
    NSUInteger start = 0, count = 0, instances = 0, baseInstance = 0;
    bool provokingVertexLast = false;
    const DirectAmplification* amplification = nullptr;
};
struct DirectDrawIndexedEntry : DirectRenderEntry {
    DirectDrawIndexedEntry() : DirectRenderEntry(DirectRenderOp::DrawIndexed) {}
    __unsafe_unretained id<MTLBuffer> indices = nil;
    __unsafe_unretained id<MTLDevice> device = nil;
    MTLPrimitiveType primitive{};
    MTLIndexType type{};
    NSUInteger count = 0, offset = 0, instances = 0, baseInstance = 0;
    NSInteger baseVertex = 0;
    bool primitiveRestart = false, provokingVertexLast = false;
    const DirectAmplification* amplification = nullptr;
};
struct DirectDrawIndirectEntry : DirectRenderEntry {
    DirectDrawIndirectEntry() : DirectRenderEntry(DirectRenderOp::DrawIndirect) {}
    __unsafe_unretained id<MTLBuffer> indices = nil;
    __unsafe_unretained id<MTLBuffer> indirect = nil;
    __unsafe_unretained id<MTLDevice> device = nil;
    MTLPrimitiveType primitive{};
    MTLIndexType type{};
    NSUInteger offset = 0, argsOffset = 0;
    bool indexed = false, primitiveRestart = false, provokingVertexLast = false;
    const DirectAmplification* amplification = nullptr;
};
// drawPatches: and drawIndexedPatches:, direct or indirect, with the encoder's factor buffer, its
// stride and its scale at the call.
struct DirectTessellationFactors {
    __unsafe_unretained id<MTLBuffer> buffer = nil;
    NSUInteger offset = 0, instanceStride = 0;
    float scale = 1.0f;
};
struct DirectDrawPatchesEntry : DirectRenderEntry {
    DirectDrawPatchesEntry() : DirectRenderEntry(DirectRenderOp::DrawPatches) {}
    __unsafe_unretained id<MTLBuffer> patchIndices = nil;
    __unsafe_unretained id<MTLBuffer> controlPointIndices = nil;
    __unsafe_unretained id<MTLBuffer> indirect = nil;
    __unsafe_unretained id<MTLDevice> device = nil;
    NSUInteger start = 0, count = 0, instances = 0, baseInstance = 0;
    NSUInteger patchIndexOffset = 0, controlPointIndexOffset = 0, argsOffset = 0;
    DirectTessellationFactors factors;
    bool isIndirect = false, provokingVertexLast = false;
    const DirectAmplification* amplification = nullptr;
};
// A direct indexed draw whose arguments fit the backend's when it was recorded. The replay hands consecutive ones over
// together: the engine prepares their bindings once.
struct DirectIndexedEntry : DirectRenderEntry {
    DirectIndexedEntry() : DirectRenderEntry(DirectRenderOp::Indexed) {}
    uint8_t primitive = 0;
    bool wide = false, primitiveRestart = false, provokingVertexLast = false;   // wide: 32-bit indices
    uint32_t count = 0, instances = 0, baseVertex = 0, baseInstance = 0;
    __unsafe_unretained NAMDirectBuffer* indices = nil;
    uint64_t offset = 0;
};
static_assert(sizeof(DirectIndexedEntry) == 48);
struct DirectResourcesEntry : DirectRenderEntry {
    DirectResourcesEntry() : DirectRenderEntry(DirectRenderOp::Resources) {}
    __unsafe_unretained NSArray<NSMutableSet*>* declared = nil;
};
struct DirectExecuteEntry : DirectRenderEntry {
    DirectExecuteEntry() : DirectRenderEntry(DirectRenderOp::Execute) {}
    __unsafe_unretained NAMDirectIndirectCommandBuffer* commands = nil;
    __unsafe_unretained id<MTLBuffer> indirect = nil;   // holds the range, or nil
    __unsafe_unretained NSSet* declared = nil;
    __unsafe_unretained NAMDirectCommandBuffer* owner = nil;
    NSUInteger offset = 0;
    NSRange range{};
    // The encoder's state no entry holds, for the draws the commands add.
    piano_render_rasterizer rasterizer{};
    std::array<uint8_t, 2> primitiveRestart{};
    uint8_t provokingVertexLast = 0;
    DirectAmplification amplification;
};
// A command of an indirect command buffer, taken from its record by the GPU. Only an execute call's replay has these.
struct DirectDrawRecordedEntry : DirectRenderEntry {
    DirectDrawRecordedEntry() : DirectRenderEntry(DirectRenderOp::DrawRecorded) {}
    __unsafe_unretained NAMDirectIndirectCommandBuffer* commands = nil;
    NSUInteger index = 0;
    const render::RecordedDraw* draw = nullptr;   // the replay's
    bool provokingVertexLast = false;
    const DirectAmplification* amplification = nullptr;
};
// Dispatches between two parts of the pass: a tile function's, or those of mesh draws that wait for the first part.
struct DirectTileEntry : DirectRenderEntry {
    DirectTileEntry() : DirectRenderEntry(DirectRenderOp::Tile) {}
    const DirectAddedPasses* work = nullptr;   // the encoder's DirectTileState or DirectMeshState has it
};
static_assert(std::is_trivially_destructible_v<DirectDrawIndexedEntry> &&
              std::is_trivially_destructible_v<DirectIndexedEntry>,
              "render entries own nothing: the arena holds their objects");

static void directReplayRender(const DirectRenderEntry* entry, piano_render_encoder* encoder, DirectRenderDiagState& diag);
static void directReplayExecute(const DirectExecuteEntry& entry, piano_render_encoder* encoder, DirectRenderDiagState& diag);
static void directReplayTile(const DirectTileEntry& entry, piano_render_encoder* encoder);
static void directSplitPass(piano_render_encoder* encoder);
static void directTileResource(NAMDirectRenderEncoder* encoder, id resource, MTLResourceUsage usage, bool heap);
static void directSetTilePipeline(NAMDirectRenderEncoder* encoder, NAMDirectRenderPipeline* pipeline);
static void directMeshResource(NAMDirectRenderEncoder* encoder, id resource, MTLResourceUsage usage, bool heap, MTLRenderStages stages);
static void directTakeMesh(NAMDirectRenderEncoder* encoder, NAMDirectRenderEncoder* part);
static void directReplayArgumentResources(piano_render_encoder* pass, NSArray<NSMutableSet*>* declared,
                                          DirectRenderDiagState& diag);
static void directCountDrawLookups(DirectRenderDiagState& diag);
static NSArray<NSMutableSet*>* directDeclaredResources(NAMDirectRenderEncoder* encoder);
// Key of the resources an encoder declared for each stage (DirectArguments.inc).
static char directStageResources;
// Which indexed draws restart: Metal's rule restarts the strip topologies only (MTLRenderCommandEncoder; measured on
// the Mac, a list draws 0xffff as vertex 65535), the GL renderer's SPI setter turns restart on for every topology
// or off for all.
enum DirectRestartRule : uint8_t { DirectRestartStrips, DirectRestartEvery, DirectRestartNone };
static bool directRestarts(uint8_t rule, MTLPrimitiveType primitive)
{
    const bool strip = primitive == MTLPrimitiveTypeLineStrip || primitive == MTLPrimitiveTypeTriangleStrip;
    return rule == DirectRestartEvery || (rule == DirectRestartStrips && strip);
}

// The calls between a recorded Metal call and its entry: C functions, no messages. Nothing outside this file names them.
@interface NAMDirectRenderEncoder ()
- (piano::direct::DirectCommandArena*)recordArena __attribute__((objc_direct));
- (void)append:(DirectRenderEntry*)entry __attribute__((objc_direct));
- (void)appendDraw:(DirectRenderEntry*)entry __attribute__((objc_direct));
- (void)recordState __attribute__((objc_direct));
- (NAMDirectBuffer*)boundBuffer:(NSUInteger)place __attribute__((objc_direct));
- (void)hold:(id)object __attribute__((objc_direct));
- (void)hold:(NAMDirectResource*)resource range:(const DirectRange&)range from:(NSUInteger)offset rest:(bool)rest
       write:(bool)write __attribute__((objc_direct));
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset index:(NSUInteger)index
            stage:(unsigned)stage attributeStride:(NSUInteger)stride __attribute__((objc_direct));
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset index:(NSUInteger)index stage:(unsigned)stage
    __attribute__((objc_direct));
- (void)setTexture:(id<MTLTexture>)texture index:(NSUInteger)index stage:(unsigned)stage __attribute__((objc_direct));
- (void)setSampler:(id<MTLSamplerState>)sampler lodMinClamp:(float)min lodMaxClamp:(float)max
             index:(NSUInteger)index stage:(unsigned)stage __attribute__((objc_direct));
- (const DirectAmplification*)recordedAmplification __attribute__((objc_direct));
@end

@interface NAMDirectRenderEncoder (Mesh)
- (void)meshBarrierAfter:(MTLRenderStages)after;
- (void)recordMeshWork;
@end

@implementation NAMDirectRenderEncoder {
    DirectRenderEntry* _first;
    DirectRenderEntry* _last;
    DirectResourcesEntry* _resources;            // the first entry: what the pass declares (useResource, useHeap)
    bool _diagnosed;                             // a pipeline or draw is recorded: failures name its shaders
    uint32_t _entries;                           // entries recorded (gDirectRenderEntries at endEncoding)
    const DirectAmplification* _amplificationCopy;   // the arena copy draws share while they are not ordinary
    size_t _recordedIndexBytes;
    bool _executes;              // an indirect command buffer runs in this pass
    std::array<bool, 2> _looksUpTextures;   // by stage: a pipeline of this pass takes textures from argument buffers
    NSUInteger _recordedDraws;   // draws recorded so far (DirectRenderLink::recordedDraws)
    DirectDrawState _state;      // the arena holds its objects
    uint32_t _visibilityMode;    // the stream's last word
    uint64_t _visibilityOffset;
    piano_render_rasterizer _rasterizer;
    std::array<uint8_t, 2> _primitiveRestart;   // per index type: a DirectRestartRule (case dm-40)
    uint8_t _provokingVertexLast;               // Metal's default: the first vertex carries the flat values
    DirectAmplification _amplification;
    DirectTessellationFactors _factors;
    id<MTLBuffer> _factorBuffer;                 // Keeps _factors.buffer.
}
// The arena of a call about to be recorded; null (and the encoder failed) once the encoder has ended.
- (piano::direct::DirectCommandArena*)recordArena
{
    if (_ended) {
        [self fail:@"Direct render encoder already ended"];
        return nullptr;
    }
    return _arena.get();
}
- (void)append:(DirectRenderEntry*)entry
{
    if (_last)
        _last->next = entry;
    else
        _first = entry;
    _last = entry;
    ++_entries;
}
// A draw or an execute call, behind the state it uses.
- (void)appendDraw:(DirectRenderEntry*)entry
{
    [self recordState];
    entry->uncounted = _state.uncounted;
    if (entry->op <= DirectRenderOp::Indexed)   // the replay counts for it
        _state.uncounted = 0;
    [self append:entry];
    _diagnosed = true;
}
// Puts what the calls changed since the stream's last word into the stream, as one entry.
- (void)recordState
{
    auto& state = _state;
    if (!state.touched)
        return;
    const uint8_t touched = std::exchange(state.touched, 0);
    uint8_t kinds = 0;
    size_t bytes = 0;
    const auto settle = [&]<class Item>(DirectStateKind kind, const DirectValue<Item>& value) {
        if (touched & kind && !value.settled(state.continues)) {
            kinds |= kind;
            bytes += DirectStateItems::bytes<Item>(1);
        }
    };
    settle(DirectPipelineState, state.pipeline);
    settle(DirectRasterizerState, state.rasterizer);
    settle(DirectDepthStencilState, state.depthStencil);
    settle(DirectBlendColorState, state.blendColor);
    settle(DirectStencilReferenceState, state.stencilReference);
    unsigned buffers = 0, textures = 0, samplers = 0;
    if (touched & DirectBindingState) {
        buffers = state.buffers.settle(state.continues);
        textures = state.textures.settle(state.continues);
        samplers = state.samplers.settle(state.continues);
        bytes += buffers * sizeof(DirectBufferEntry) + textures * sizeof(DirectTextureEntry) + samplers * sizeof(DirectSamplerEntry);
    }
    const unsigned viewports = touched & DirectViewportState && !state.viewports.settled() ? state.viewports.count : 0;
    const unsigned scissors = touched & DirectScissorState && !state.scissors.settled() ? state.scissors.count : 0;
    bytes += viewports * sizeof(MTLViewport) + scissors * sizeof(DirectScissorEntry);
    if (!bytes)
        return;
    auto* entry = new (_arena->allocate(sizeof(DirectStateEntry) + bytes, 8)) DirectStateEntry;
    entry->kinds = kinds;
    entry->buffers = uint8_t(buffers);
    entry->textures = uint8_t(textures);
    entry->samplers = uint8_t(samplers);
    entry->viewports = uint8_t(viewports);
    entry->scissors = uint8_t(scissors);
    DirectStateItems items(entry);
    const auto record = [&](DirectStateKind kind, auto& value) {
        if (kinds & kind)
            value.record(items);
    };
    record(DirectPipelineState, state.pipeline);
    record(DirectRasterizerState, state.rasterizer);
    record(DirectDepthStencilState, state.depthStencil);
    record(DirectBlendColorState, state.blendColor);
    record(DirectStencilReferenceState, state.stencilReference);
    if (buffers)
        state.buffers.record(items, buffers);
    if (textures)
        state.textures.record(items, textures);
    if (samplers)
        state.samplers.record(items, samplers);
    if (viewports)
        state.viewports.record(items);
    if (scissors)
        state.scissors.record(items);
    [self append:entry];
}
// A binding for a slot the backend does not have, on its own: it fails the command buffer at its place in the replay.
template <class Item>
static DirectStateEntry* directRefusedBinding(piano::direct::DirectCommandArena& arena, uint8_t DirectStateEntry::*list,
                                              const Item& item)
{
    auto* entry = new (arena.allocate(sizeof(DirectStateEntry) + sizeof(Item), 8)) DirectStateEntry;
    entry->*list = 1;
    new (DirectStateItems(entry).take<Item>()) Item(item);
    return entry;
}
// Retained until the command buffer retires: the entry names it unretained.
- (void)hold:(__unsafe_unretained id)object
{
    if (!object)
        return;
    _arena->hold((__bridge CFTypeRef)object);
    // A heap trace reads what a command buffer holds from other threads.
    if (_commandBuffer->_heapTracked)
        [_commandBuffer holdReference:object];
}
// The same for storage the replay uses. `range` starts at `offset` of the resource and goes to its end (`rest`) or is a
// part of it. It joins the command buffer's accesses unless they have it, and a pass that reads or writes what it
// renders does not continue the one before it (DirectRenderLink::readsAttachment): the engine refuses to merge a bound
// range at an attachment's GPU address, but another import of its host pages or IOSurface has another address.
- (void)hold:(__unsafe_unretained NAMDirectResource*)resource range:(const DirectRange&)range from:(NSUInteger)offset
        rest:(bool)rest write:(bool)write
{
    __unsafe_unretained NAMDirectCommandBuffer* commands = _commandBuffer;
    if (commands->_heapTracked)
        [commands holdReference:resource];
    auto& held = _arena->hold((__bridge CFTypeRef)resource);
    if (held.covers(offset, write)) {
        ++commands->_coveredRangeUpdates;
    } else {
        [commands trackRange:range write:write];
        if (rest)
            held.track(offset, write);
    }
    if (!readsAttachment && held.untested(_ordinal, offset, rest))
        readsAttachment = directOverlapsAny(attachmentRanges, range);
}
- (const DirectAmplification*)recordedAmplification
{
    if (_amplification.ordinary())
        return nullptr;
    if (!_amplificationCopy)
        _amplificationCopy = _arena->make<DirectAmplification>(_amplification);
    return _amplificationCopy;
}
// The first entry of every pass; the pass's first declaration fills it in.
- (void)recordArgumentResources
{
    auto* arena = [self recordArena];
    if (!arena)
        return;
    _resources = arena->make<DirectResourcesEntry>();
    [self append:_resources];
}
- (void)declareArgumentResources:(NSArray<NSMutableSet*>*)declared
{
    // After endEncoding the entry belongs to the worker.
    if (!_resources || self.ended)
        return;
    [self hold:declared];
    _resources->declared = declared;
}
- (void)setRenderPipelineState:(__unsafe_unretained id<MTLRenderPipelineState>)pipeline
{
    if (!pipeline) {
        [self fail:@"nil Direct render pipeline"
        accounting:piano::direct::FailureReason::command_buffer_failed
            detail:"op=setRenderPipelineState vs=none fs=none detail=nil Direct render pipeline"];
        return;
    }
    __unsafe_unretained NAMDirectRenderPipeline* state = (NAMDirectRenderPipeline*)pipeline;
    if (![pipeline isKindOfClass:[NAMDirectRenderPipeline class]] || state->_device != _device) {
        [self fail:@"foreign Direct render pipeline"
        accounting:piano::direct::FailureReason::command_buffer_failed
            detail:"op=setRenderPipelineState vs=none fs=none detail=foreign Direct render pipeline"];
        return;
    }
    if (_recordId)
        directRecordOp(_recordId, "pso", {directRecObject(pipeline)});
    if (![self recordArena])
        return;
    if (state->tileFunction) {   // no draw takes it: the draws' pipeline stays
        directSetTilePipeline(self, state);
        return;
    }
    _diagnosed = true;
    _state.uncounted = 3;
    if (_state.pipeline.now.pipeline == state)
        return;
    for (unsigned stage = 0; stage < 2; ++stage)
        _looksUpTextures[stage] = _looksUpTextures[stage] || state->argumentHandles[stage];
    [self hold:state];
    _state.pipeline.now = {state};
    _state.touched |= DirectPipelineState;
}
// The viewports and scissor rectangles behind number 0, for a vertex function that names its viewport. One without a
// rectangle shows whole.
static void directSetOtherViewports(piano_render_encoder* encoder, const DirectRenderDiagState& diag)
{
    std::array<piano_render_viewport_scissor, kDirectViewportMax> others;
    const size_t count = std::max<size_t>(diag.viewports.size(), 1);
    for (size_t i = 1; i < count; ++i) {
        const auto& view = diag.viewports[i];
        const auto rect = i < diag.scissors.size() ? diag.scissors[i] : DirectScissorEntry{0, 0, INT32_MAX, INT32_MAX};
        others[i - 1] = {view.originX, view.originY, view.width, view.height, view.znear, view.zfar,
                         rect.x, rect.y, rect.width, rect.height};
    }
    checkedRender(piano_render_set_other_viewports(encoder, others.data(), uint32_t(count - 1)));
}
// One draw, or one per vertex amplification: each with the pipeline compiled for the count, its
// amplification id and its render target slice offset. The encoder's own pipeline follows, so
// the next ordinary draw binds it again.
template <class Draw>
static void directAmplified(piano_render_encoder* encoder, const DirectRenderDiagState& diag,
                            const DirectAmplification& amplification, Draw&& draw)
{
    auto* pipeline = diag.pipeline;
    // A pipeline whose maximum is one ignores the mapping (M5 Pro, measured).
    if (amplification.ordinary() || !pipeline || pipeline->amplificationMax <= 1) {
        checkedRender(draw());
        return;
    }
    const auto place = [&](NSUInteger port) {
        if (diag.viewports.size() > 1) {
            const auto& view = diag.viewports[port < diag.viewports.size() ? port : 0];
            checkedRender(piano_render_set_viewport(encoder, view.originX, view.originY, view.width, view.height,
                                                    view.znear, view.zfar));
        }
        if (diag.scissors.size() > 1) {
            const auto& rect = diag.scissors[port < diag.scissors.size() ? port : 0];
            checkedRender(piano_render_set_scissor(encoder, rect.x, rect.y, rect.width, rect.height));
        }
    };
    const auto restore = [&] {
        place(0);
        checkedRender(piano_render_set_pipeline(encoder, pipeline->pipeline.get()));
        checkedRender(piano_render_set_amplification(encoder, 0, 0));
    };
    try {
        for (NSUInteger a = 0; a < amplification.count; ++a) {
            place(amplification.mappings[a].viewportArrayIndexOffset);
            checkedRender(piano_render_set_pipeline(encoder, [pipeline pipelineForAmplificationCount:amplification.count]));
            checkedRender(piano_render_set_amplification(encoder, u32(a), u32(amplification.mappings[a].renderTargetArrayIndexOffset)));
            checkedRender(draw());
        }
    } catch (...) {
        restore();   // The next draw is an ordinary one, also behind a refused one.
        throw;
    }
    restore();
}
static void directDraw(piano_render_encoder* encoder, const piano_render_draw_desc* draw,
                       const DirectRenderDiagState& diag, const DirectAmplification& amplification,
                       const render::BufferView* indices = nullptr)
{
    directAmplified(encoder, diag, amplification, [&] { return render::draw(encoder, draw, indices); });
}
// Metal's own message (system device, API validation): "Vertex Amplification Count (2) must be
// between (inclusive) 1 and the maximum vertex amplification count specified in the pipeline
// state (1)".
static void directCheckAmplification(NAMDirectRenderPipeline* pipeline, const DirectAmplification& amplification)
{
    if (amplification.count <= 1 || (pipeline && amplification.count <= pipeline->amplificationMax))
        return;
    char detail[200];
    std::snprintf(detail, sizeof(detail),
                  "Vertex Amplification Count (%lu) must be between (inclusive) 1 and the maximum vertex "
                  "amplification count specified in the pipeline state (%lu)",
                  (unsigned long)amplification.count, (unsigned long)(pipeline ? pipeline->amplificationMax : 0));
    throw std::invalid_argument(detail);
}
- (void)setBuffer:(__unsafe_unretained id<MTLBuffer>)buffer offset:(NSUInteger)offset index:(NSUInteger)index
            stage:(unsigned)stage attributeStride:(NSUInteger)strideArgument
{
    __unsafe_unretained NAMDirectBuffer* owned = (NAMDirectBuffer*)buffer;
    if (index >= native::buffer_slots ||
        (buffer && (![buffer isKindOfClass:[NAMDirectBuffer class]] || owned->_device != _device))) {
        [self fail:@"invalid Direct graphics buffer binding"];
        return;
    }
    if (_recordId && !_recordMute && owned)
        directRecordOp(_recordId, stage == PIANO_RENDER_VERTEX ? "vb" : "fb", {directRecValue(index), directRecObject(owned), directRecValue(offset)});
    if (![self recordArena])
        return;
    DirectBufferEntry entry{owned, offset, 0, uint8_t(stage), uint8_t(index)};
    const bool stride = stage == PIANO_RENDER_VERTEX && strideArgument != MTLAttributeStrideStatic;
    // A stride no register holds loses the draws that use it (the backend refuses it), not their command buffer.
    if (stride)
        entry.strideAndOne = uint32_t(std::min<NSUInteger>(strideArgument, PIANO_RENDER_VERTEX_STRIDE_DYNAMIC - 1)) + 1;
    const size_t place = stage * native::buffer_slots + index;
    const auto& bound = _state.buffers.now[place];
    // Nothing is left of a buffer behind its end: a shader or a vertex fetch reads 0 there (directReplayBuffer).
    const bool inside = !owned || offset < owned->_length;
    _state.uncounted |= uint8_t(1u << stage);
    if (owned && owned == bound.buffer && offset == bound.offset && inside && !_commandBuffer->_heapTracked) {
        ++_commandBuffer->_coveredRangeUpdates;   // by the call that bound it
        if (entry == bound)
            return;
    } else if (owned && inside) {
        // Graphics shader write masks are only resolved on the worker: a bound buffer counts as written.
        [self hold:owned range:directBufferRange(owned).region(offset, owned->_length - offset) from:offset rest:true write:true];
    } else {
        [self hold:owned];
    }
    _state.buffers.set(place, entry);
    _state.touched |= DirectBindingState;
}
- (void)setBuffer:(__unsafe_unretained id<MTLBuffer>)buffer offset:(NSUInteger)offset index:(NSUInteger)index
            stage:(unsigned)stage
{
    [self setBuffer:buffer offset:offset index:index stage:stage attributeStride:MTLAttributeStrideStatic];
}
- (void)setVertexBuffer:(__unsafe_unretained id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i { [self setBuffer:b offset:o index:i stage:0]; }
- (void)setFragmentBuffer:(__unsafe_unretained id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i { [self setBuffer:b offset:o index:i stage:1]; }
- (void)setBuffers:(const id<MTLBuffer> __unsafe_unretained[])buffers offsets:(const NSUInteger[])offsets
             range:(NSRange)range stage:(unsigned)stage
{
    if (range.location > native::buffer_slots || range.length > native::buffer_slots - range.location) {
        [self fail:@"invalid Direct graphics buffer range"];
        return;
    }
    for (NSUInteger i = 0; i < range.length; ++i)
        [self setBuffer:buffers[i] offset:offsets[i] index:range.location + i stage:stage];
}
- (void)setVertexBuffers:(const id<MTLBuffer> __unsafe_unretained[])buffers offsets:(const NSUInteger[])offsets withRange:(NSRange)range
{
    [self setBuffers:buffers offsets:offsets range:range stage:0];
}
- (void)setFragmentBuffers:(const id<MTLBuffer> __unsafe_unretained[])buffers offsets:(const NSUInteger[])offsets withRange:(NSRange)range
{
    [self setBuffers:buffers offsets:offsets range:range stage:1];
}
// The arena holds it, which endEncoding gives away.
- (NAMDirectBuffer*)boundBuffer:(NSUInteger)place { return _ended ? nil : _state.buffers.now[place].buffer; }
- (void)setVertexBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i
{
    if (i >= native::buffer_slots) {
        [self fail:@"invalid Direct graphics buffer slot"];
        return;
    }
    const uint32_t strideAndOne = _state.buffers.now[i].strideAndOne;
    [self setVertexBufferOffset:o attributeStride:strideAndOne ? strideAndOne - 1 : MTLAttributeStrideStatic atIndex:i];
}
- (void)setFragmentBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i
{
    if (i < native::buffer_slots) [self setBuffer:[self boundBuffer:native::buffer_slots + i] offset:o index:i stage:1];
    else [self fail:@"invalid Direct graphics buffer slot"];
}
- (void)setBytes:(const void*)bytes length:(NSUInteger)length index:(NSUInteger)index stage:(unsigned)stage
 attributeStride:(NSUInteger)stride
{
    if (!length) {
        [self setBuffer:nil offset:0 index:index stage:stage attributeStride:stride];
        return;
    }
    // The copy comes from the device's standing slabs when it fits one (directInlineBuffer); any other copy takes the
    // buffer object every copy took before.
    id<MTLBuffer> buffer = nil;
    if (bytes) {
        buffer = directInlineBuffer(self.device, bytes, length, MTLResourceStorageModeShared);
        if (!buffer)
            buffer = [self.device newBufferWithBytes:bytes length:length options:MTLResourceStorageModeShared];
    }
    if (_recordId)
        directRecordOp(_recordId, stage == PIANO_RENDER_VERTEX ? "vbytes" : "fbytes", {directRecValue(index), directRecValue(length)});
    _recordMute = _recordId != 0;
    if (buffer) [self setBuffer:buffer offset:0 index:index stage:stage attributeStride:stride];
    else [self fail:@"cannot allocate Direct graphics inline bytes"];
    _recordMute = false;
}
- (void)setVertexBytes:(const void*)b length:(NSUInteger)n atIndex:(NSUInteger)i
{ [self setVertexBytes:b length:n attributeStride:MTLAttributeStrideStatic atIndex:i]; }
- (void)setFragmentBytes:(const void*)b length:(NSUInteger)n atIndex:(NSUInteger)i
{ [self setBytes:b length:n index:i stage:1 attributeStride:MTLAttributeStrideStatic]; }
- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index
{
    [self setBuffer:buffer offset:offset index:index stage:0 attributeStride:stride];
}
- (void)setVertexBufferOffset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index
{
    if (index >= native::buffer_slots) {
        [self fail:@"invalid Direct graphics buffer slot"];
        return;
    }
    [self setBuffer:[self boundBuffer:index] offset:offset index:index stage:0 attributeStride:stride];
}
- (void)setVertexBuffers:(const id<MTLBuffer> __unsafe_unretained[])buffers offsets:(const NSUInteger[])offsets
        attributeStrides:(const NSUInteger[])strides withRange:(NSRange)range
{
    if (range.location > native::buffer_slots || range.length > native::buffer_slots - range.location) {
        [self fail:@"invalid Direct graphics buffer range"];
        return;
    }
    for (NSUInteger i = 0; i < range.length; ++i)
        [self setVertexBuffer:buffers[i] offset:offsets[i] attributeStride:strides[i] atIndex:range.location + i];
}
- (void)setVertexBytes:(const void*)bytes length:(NSUInteger)length attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index
{
    [self setBytes:bytes length:length index:index stage:0 attributeStride:stride];
}
- (void)setTexture:(__unsafe_unretained id<MTLTexture>)texture index:(NSUInteger)index stage:(unsigned)stage
{
    __unsafe_unretained NAMDirectTexture* owned = (NAMDirectTexture*)texture;
    if (texture && (![texture isKindOfClass:[NAMDirectTexture class]] || owned->_device != _device)) {
        [self fail:@"foreign Direct graphics texture"];
        return;
    }
    if (_recordId && owned)
        directRecordOp(_recordId, stage == PIANO_RENDER_VERTEX ? "vt" : "ft", {directRecValue(index), directRecObject(owned)});
    if (![self recordArena])
        return;
    __attribute__((objc_precise_lifetime)) NAMDirectTexture* converted = nil;   // until the arena holds it
    if (owned && directConvertedInDraw(owned)) {
        try {
            owned = converted = directDrawTexture(self, owned);
        } catch (const std::exception& error) {
            [self fail:@(error.what())];
            return;
        }
    }
    DirectTextureEntry entry{owned, uint32_t(std::min<NSUInteger>(index, UINT32_MAX)), uint8_t(stage)};
    // A slot the backend lacks or a texture without storage fails the command buffer at its place in the replay.
    const bool slot = index < DirectDrawState::textureSlots;
    auto* bound = slot ? &_state.textures.now[stage * DirectDrawState::textureSlots + index] : nullptr;
    if (owned && bound && entry == *bound && owned->backing && !_commandBuffer->_heapTracked) {
        ++_commandBuffer->_coveredRangeUpdates;   // by the call that bound it
        return;
    }
    // A texture a shader may write is tracked as written, as graphics buffers are: which slots a graphics pipeline
    // writes is only resolved on the worker (conformance D14 groups G065 G071 G088 G105 G113).
    entry.writable = owned && [owned shaderStorageWritable];
    if (owned)
        [self hold:owned range:[owned directRange] from:0 rest:true write:entry.writable];
    if (!slot) {
        [self recordState];
        [self append:directRefusedBinding(*_arena, &DirectStateEntry::textures, entry)];
        return;
    }
    _state.textures.set(size_t(bound - _state.textures.now.data()), entry);
    _state.touched |= DirectBindingState;
    if (owned && !owned->backing)
        [self recordState];
}
- (void)setVertexTexture:(__unsafe_unretained id<MTLTexture>)t atIndex:(NSUInteger)i { [self setTexture:t index:i stage:0]; }
- (void)setFragmentTexture:(__unsafe_unretained id<MTLTexture>)t atIndex:(NSUInteger)i { [self setTexture:t index:i stage:1]; }
- (void)setTextures:(const id<MTLTexture> __unsafe_unretained[])textures range:(NSRange)range stage:(unsigned)stage
{
    if (range.location > native::texture_slots || range.length > native::texture_slots - range.location) {
        [self fail:@"invalid Direct graphics texture range"];
        return;
    }
    for (NSUInteger i = 0; i < range.length; ++i)
        [self setTexture:textures[i] index:range.location + i stage:stage];
}
- (void)setVertexTextures:(const id<MTLTexture> __unsafe_unretained[])textures withRange:(NSRange)range
{
    [self setTextures:textures range:range stage:0];
}
- (void)setFragmentTextures:(const id<MTLTexture> __unsafe_unretained[])textures withRange:(NSRange)range
{
    [self setTextures:textures range:range stage:1];
}
- (void)setSampler:(__unsafe_unretained id<MTLSamplerState>)sampler lodMinClamp:(float)min lodMaxClamp:(float)max
             index:(NSUInteger)index stage:(unsigned)stage
{
    __unsafe_unretained NAMDirectSampler* owned = (NAMDirectSampler*)sampler;
    if (sampler && (![sampler isKindOfClass:[NAMDirectSampler class]] || owned->_device != _device)) {
        [self fail:@"foreign Direct graphics sampler"];
        return;
    }
    if (![self recordArena])
        return;
    DirectSamplerEntry entry{nil, {}, uint32_t(std::min<NSUInteger>(index, UINT32_MAX)), uint8_t(stage)};
    if (owned) {
        entry.descriptor = owned->_descriptor;   // the sampler's own, for good
        entry.clamps = {std::bit_cast<uint32_t>(min), std::bit_cast<uint32_t>(max)};
    }
    [self hold:owned];
    if (index >= DirectDrawState::samplerSlots) {
        [self recordState];
        [self append:directRefusedBinding(*_arena, &DirectStateEntry::samplers, entry)];
        return;
    }
    _state.samplers.set(stage * DirectDrawState::samplerSlots + index, entry);
    _state.touched |= DirectBindingState;
}
- (void)setSampler:(__unsafe_unretained id<MTLSamplerState>)sampler index:(NSUInteger)index stage:(unsigned)stage
{
    __unsafe_unretained MTLSamplerDescriptor* descriptor =
        [sampler isKindOfClass:[NAMDirectSampler class]] ? ((NAMDirectSampler*)sampler)->_descriptor : nil;
    [self setSampler:sampler lodMinClamp:(descriptor ? descriptor.lodMinClamp : 0.0f)
         lodMaxClamp:(descriptor ? descriptor.lodMaxClamp : kDirectMaxSamplerLod) index:index stage:stage];
}
- (void)setVertexSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i { [self setSampler:s index:i stage:0]; }
- (void)setFragmentSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i { [self setSampler:s index:i stage:1]; }
- (void)setVertexSamplerState:(id<MTLSamplerState>)s lodMinClamp:(float)min lodMaxClamp:(float)max atIndex:(NSUInteger)i
{
    [self setSampler:s lodMinClamp:min lodMaxClamp:max index:i stage:0];
}
- (void)setFragmentSamplerState:(id<MTLSamplerState>)s lodMinClamp:(float)min lodMaxClamp:(float)max atIndex:(NSUInteger)i
{
    [self setSampler:s lodMinClamp:min lodMaxClamp:max index:i stage:1];
}
- (void)setVertexSamplerStates:(const id<MTLSamplerState> __unsafe_unretained[])samplers withRange:(NSRange)range
{
    if (range.location > native::sampler_slots || range.length > native::sampler_slots - range.location) {
        [self fail:@"invalid Direct graphics sampler range"];
        return;
    }
    for (NSUInteger i = 0; i < range.length; ++i)
        [self setVertexSamplerState:samplers[i] atIndex:range.location + i];
}
- (void)setFragmentSamplerStates:(const id<MTLSamplerState> __unsafe_unretained[])samplers withRange:(NSRange)range
{
    if (range.location > native::sampler_slots || range.length > native::sampler_slots - range.location) {
        [self fail:@"invalid Direct graphics sampler range"];
        return;
    }
    for (NSUInteger i = 0; i < range.length; ++i)
        [self setFragmentSamplerState:samplers[i] atIndex:range.location + i];
}
- (void)setVertexSamplerStates:(const id<MTLSamplerState> __unsafe_unretained[])samplers
                  lodMinClamps:(const float[])mins lodMaxClamps:(const float[])maxs withRange:(NSRange)range
{
    if (range.location > native::sampler_slots || range.length > native::sampler_slots - range.location) {
        [self fail:@"invalid Direct graphics sampler range"];
        return;
    }
    for (NSUInteger i = 0; i < range.length; ++i)
        [self setVertexSamplerState:samplers[i] lodMinClamp:mins[i] lodMaxClamp:maxs[i] atIndex:range.location + i];
}
- (void)setFragmentSamplerStates:(const id<MTLSamplerState> __unsafe_unretained[])samplers
                    lodMinClamps:(const float[])mins lodMaxClamps:(const float[])maxs withRange:(NSRange)range
{
    if (range.location > native::sampler_slots || range.length > native::sampler_slots - range.location) {
        [self fail:@"invalid Direct graphics sampler range"];
        return;
    }
    for (NSUInteger i = 0; i < range.length; ++i)
        [self setFragmentSamplerState:samplers[i] lodMinClamp:mins[i] lodMaxClamp:maxs[i] atIndex:range.location + i];
}
- (void)setFragmentTexture:(id<MTLTexture>)texture atTextureIndex:(NSUInteger)textureIndex
              samplerState:(id<MTLSamplerState>)sampler atSamplerIndex:(NSUInteger)samplerIndex
{
    [self setFragmentTexture:texture atIndex:textureIndex];
    [self setFragmentSamplerState:sampler atIndex:samplerIndex];
}
// OpenGL's renderer passes glLineWidth here.
- (void)setLineWidth:(float)width { _rasterizer.line_width = width; [self rasterizerChanged]; }
// Not DirectDrawState: a mode and offset that no draw uses still has a result, zero.
- (void)recordVisibility:(uint32_t)mode offset:(uint64_t)offset
{
    auto* arena = [self recordArena];
    if (!arena || (mode == _visibilityMode && offset == _visibilityOffset))
        return;
    auto* entry = arena->make<DirectVisibilityEntry>();
    entry->mode = _visibilityMode = mode;
    entry->offset = _visibilityOffset = offset;
    [self append:entry];
}
- (void)setVisibilityResultMode:(MTLVisibilityResultMode)mode offset:(NSUInteger)offset
{
    if (mode == MTLVisibilityResultModeDisabled) {
        [self recordVisibility:PIANO_RENDER_VISIBILITY_DISABLED offset:0];
        return;
    }
    if (mode != MTLVisibilityResultModeBoolean && mode != MTLVisibilityResultModeCounting) {
        [self fail:@"unsupported Direct visibility result mode"];
        return;
    }
    if (!visibilityBuffer) {
        [self fail:@"Direct visibility result mode requires a visibilityResultBuffer"];
        return;
    }
    if ((offset % 8) != 0 || offset > visibilityBuffer.length || visibilityBuffer.length - offset < 8) {
        [self fail:@"Direct visibility result offset is unaligned or exceeds visibilityResultBuffer"];
        return;
    }
    [self.commandBuffer trackRange:[visibilityBuffer directRange].region(offset, 8) write:true];
    const uint32_t nativeMode = mode == MTLVisibilityResultModeCounting
        ? PIANO_RENDER_VISIBILITY_COUNTING : PIANO_RENDER_VISIBILITY_BOOLEAN;
    [self recordVisibility:nativeMode offset:offset];
}
- (void)updateFence:(id<MTLFence>)fence afterStages:(MTLRenderStages)stages
{
    if (_recordId)
        directRecordOp(_recordId, "ufence", {directRecObject(fence), directRecValue(stages)});
    _recordMute = _recordId != 0;
    [self recordUpdateFence:fence];
    _recordMute = false;
}
- (void)waitForFence:(id<MTLFence>)fence beforeStages:(MTLRenderStages)stages
{
    if (_recordId)
        directRecordOp(_recordId, "wfence", {directRecObject(fence), directRecValue(stages)});
    _recordMute = _recordId != 0;
    [self recordWaitForFence:fence];
    _recordMute = false;
}
- (void)setViewport:(MTLViewport)view
{
    if (![self recordArena])
        return;
    _state.viewports.set(view);
    _state.touched |= DirectViewportState;
}
- (void)setViewports:(const MTLViewport*)viewports count:(NSUInteger)count
{
    if (!viewports || !count)
        return;
    if (count > kDirectViewportMax) {
        [self fail:@"setViewports:count: of more than 16 viewports"];
        return;
    }
    if (count == 1)
        return [self setViewport:piano::a830::load_mapped(viewports)];
    auto* arena = [self recordArena];
    if (!arena)
        return;
    auto* views = arena->make_array<MTLViewport>(count);
    piano::a830::copy_from_mapped(views, viewports, count * sizeof(*views));
    _state.viewports.now = views;
    _state.viewports.count = uint8_t(count);
    _state.touched |= DirectViewportState;
}
static DirectScissorEntry directScissor(const MTLScissorRect& rect)
{
    if (rect.x > INT32_MAX || rect.y > INT32_MAX || rect.width > INT32_MAX || rect.height > INT32_MAX) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true, std::memory_order_relaxed)) {
            [[clang::no_destroy]] static os_log_t const log = os_log_create("com.unixnu.piano.direct", "render");
            os_log_error(log, "setScissorRect clamped coordinates (%lu,%lu %lux%lu) to INT32_MAX",
                         (unsigned long)rect.x, (unsigned long)rect.y,
                         (unsigned long)rect.width, (unsigned long)rect.height);
        }
    }
    const auto clamped = [](NSUInteger value) { return int32_t(std::min<NSUInteger>(value, INT32_MAX)); };
    return {clamped(rect.x), clamped(rect.y), clamped(rect.width), clamped(rect.height)};
}
- (void)setScissorRect:(MTLScissorRect)rect
{
    const auto scissor = directScissor(rect);
    if (![self recordArena])
        return;
    _state.scissors.set(scissor);
    _state.touched |= DirectScissorState;
}
- (void)setScissorRects:(const MTLScissorRect*)scissorRects count:(NSUInteger)count
{
    if (!scissorRects || !count)
        return;
    if (count > kDirectViewportMax) {
        [self fail:@"setScissorRects:count: of more than 16 rectangles"];
        return;
    }
    if (count == 1)
        return [self setScissorRect:piano::a830::load_mapped(scissorRects)];
    auto* arena = [self recordArena];
    if (!arena)
        return;
    auto* rects = arena->make_array<DirectScissorEntry>(count);
    for (NSUInteger i = 0; i < count; ++i)
        rects[i] = directScissor(piano::a830::load_mapped(scissorRects + i));
    _state.scissors.now = rects;
    _state.scissors.count = uint8_t(count);
    _state.touched |= DirectScissorState;
}
- (void)setVertexAmplificationCount:(NSUInteger)count viewMappings:(const MTLVertexAmplificationViewMapping*)viewMappings
{
    if (!count || count > kDirectVertexAmplificationMax || (count > 1 && !viewMappings)) {
        char detail[160];
        std::snprintf(detail, sizeof(detail),
                      "unsupported Direct vertex amplification count %lu with %s view mappings",
                      (unsigned long)count, viewMappings ? "its" : "no");
        [self fail:@(detail)];
        return;
    }
    DirectAmplification amplification;
    amplification.count = count;
    // A nil array is Metal's default: every offset zero.
    if (viewMappings)
        piano::a830::copy_from_mapped(amplification.mappings.data(), viewMappings, count * sizeof(*viewMappings));
    _amplification = amplification;
    _amplificationCopy = nullptr;
}
- (void)setDepthClipModeSPI:(MTLDepthClipMode)mode
{
    if (mode <= MTLDepthClipModeClamp)
        [self setDepthClipMode:mode];
    else
        [self unsupported:_cmd];
}
- (void)setTriangleFrontFillMode:(MTLTriangleFillMode)front backFillMode:(MTLTriangleFillMode)back
{
    if (front == back)
        [self setTriangleFillMode:front];
    else
        [self unsupported:_cmd];
}
- (void)useResidencySet:(id<MTLResidencySet>)residencySet API_AVAILABLE(macos(15.0), ios(18.0))
{
    [self.commandBuffer useResidencySet:residencySet];
}
- (void)useResidencySets:(const id<MTLResidencySet> __unsafe_unretained[])residencySets count:(NSUInteger)count
    API_AVAILABLE(macos(15.0), ios(18.0))
{
    [self.commandBuffer useResidencySets:residencySets count:count];
}
- (BOOL)isMemorylessRender { return NO; }
- (void)setDepthCleared {}
- (void)setStencilCleared {}
// Apply a real final action to a deferred pass before its native begin. A pass
// without Unknown retains its original action, matching the existing path.
// Anything else (Unknown stays Unknown, out-of-range values) is refused by name.
- (void)directFinalStoreAction:(MTLStoreAction)action valid:(BOOL)valid selector:(SEL)selector
                     attachment:(piano_render_attachment*)attachment
{
    if (valid && action != MTLStoreActionUnknown && action <= MTLStoreActionStoreAndMultisampleResolve) {
        if (attachment)
            attachment->store = u32(action);
        return;
    }
    const char* name = sel_getName(selector);
    char detail[256];
    std::snprintf(detail, sizeof(detail), "class=%.96s selector=%.110s source=direct_encoder store_action=%lu",
                  object_getClassName(self), name ?: "?", (unsigned long)action);
    NSString* reason = [NSString stringWithFormat:@"Direct render encoder %s needs a real store action, got %lu (label: %@)",
        name, (unsigned long)action, self.label ?: @"<unlabeled>"];
    [self fail:reason accounting:piano::direct::FailureReason::command_buffer_failed detail:detail];
}
- (void)setColorStoreAction:(MTLStoreAction)action atIndex:(NSUInteger)index
{
    const BOOL valid = index < 8;
    [self directFinalStoreAction:action valid:valid selector:_cmd
                      attachment:valid && deferredPass ? &deferredPass->colors[index] : nullptr];
}
- (void)setDepthStoreAction:(MTLStoreAction)action
{
    // Depth that is copied or resolved after the pass needs its samples stored (directReplacedDepth).
    bool replaced = false;
    for (auto& item : _conversions)
        if (item.resolve && deferredPass && action <= MTLStoreActionStoreAndMultisampleResolve) {
            item.write = action & item.action;
            replaced = true;
        }
    if (replaced && action != MTLStoreActionDontCare)
        action = MTLStoreActionStore;
    [self directFinalStoreAction:action valid:YES selector:_cmd
                      attachment:deferredPass ? &deferredPass->depth : nullptr];
}
- (void)setStencilStoreAction:(MTLStoreAction)action
{
    [self directFinalStoreAction:action valid:YES selector:_cmd
                      attachment:deferredPass ? &deferredPass->stencil : nullptr];
}
- (void)setColorStoreActionOptions:(MTLStoreActionOptions)options atIndex:(NSUInteger)index
{
    (void)index;
    if (options != MTLStoreActionOptionNone)
        [self unsupported:_cmd];
}
- (void)setDepthStoreActionOptions:(MTLStoreActionOptions)options
{
    if (options != MTLStoreActionOptionNone)
        [self unsupported:_cmd];
}
- (void)setStencilStoreActionOptions:(MTLStoreActionOptions)options
{
    if (options != MTLStoreActionOptionNone)
        [self unsupported:_cmd];
}
- (void)barrierAfterQueueStages:(MTLStages)afterStages beforeStages:(MTLStages)beforeStages
{
    (void)afterStages;
    (void)beforeStages;
}
- (void)setBlendColorRed:(float)r green:(float)g blue:(float)b alpha:(float)a
{
    if (![self recordArena])
        return;
    _state.blendColor.now = {std::bit_cast<std::array<uint32_t, 4>>(std::array{r, g, b, a})};
    _state.touched |= DirectBlendColorState;
}
- (void)setStencilFrontReferenceValue:(uint32_t)front backReferenceValue:(uint32_t)back
{
    if (![self recordArena])
        return;
    _state.stencilReference.now = {uint8_t(front), uint8_t(back)};
    _state.touched |= DirectStencilReferenceState;
}
- (void)setStencilReferenceValue:(uint32_t)value { [self setStencilFrontReferenceValue:value backReferenceValue:value]; }
- (void)setDepthStencilState:(id<MTLDepthStencilState>)state
{
    if (state && (![state isKindOfClass:[NAMDirectDepthStencil class]] || state.device != self.device)) {
        [self fail:@"foreign Direct depth state"];
        return;
    }
    const auto depth = state ? ((NAMDirectDepthStencil*)state)->nativeState : directDefaultState<DirectDepthStencilEntry>.value;
    if (![self recordArena])
        return;
    _state.depthStencil.now = {depth};
    _state.touched |= DirectDepthStencilState;
}
- (void)rasterizerChanged
{
    if (![self recordArena])
        return;
    _state.rasterizer.now = {_rasterizer};
    _state.touched |= DirectRasterizerState;
}
- (void)setCullMode:(MTLCullMode)mode { _rasterizer.cull_mode = uint8_t(mode); [self rasterizerChanged]; }
- (void)setFrontFacingWinding:(MTLWinding)winding { _rasterizer.winding = uint8_t(winding); [self rasterizerChanged]; }
- (void)setTriangleFillMode:(MTLTriangleFillMode)mode { _rasterizer.triangle_fill_mode = uint8_t(mode); [self rasterizerChanged]; }
// An indexed strip restarts on 0xffff / 0xffffffff and a list does not (0xffff is vertex 65535 on the Mac,
// W-136 V29; case dm-40), and the first vertex of a primitive carries the flat-shaded values: Metal's answers.
// OpenGL's renderer sets both for GL's own rules (restart per index type, for every topology when on; the last
// vertex carries them: pad1, Step 3.6.74 logged its setProvokingVertexMode: missing, and it skips a restart
// setter that is not really there).
- (void)setPrimitiveRestartEnabled:(BOOL)enabled
{
    _primitiveRestart.fill(enabled ? DirectRestartEvery : DirectRestartNone);
}
// MTLRenderCommandEncoderSPI's spelling is index: (the index type).
- (void)setPrimitiveRestartEnabled:(BOOL)enabled index:(NSUInteger)indexType
{
    if (indexType <= MTLIndexTypeUInt32)
        _primitiveRestart[indexType] = enabled ? DirectRestartEvery : DirectRestartNone;
}
// MTLRenderCommandEncoderSPI: NSUInteger, 0 first (Metal's) or 1 last.
- (void)setProvokingVertexMode:(NSUInteger)mode
{
    _provokingVertexLast = mode != 0;
}
- (void)setDepthClipMode:(MTLDepthClipMode)mode { _rasterizer.depth_clip_mode = uint8_t(mode); [self rasterizerChanged]; }
- (void)setDepthBias:(float)bias slopeScale:(float)scale clamp:(float)clamp
{
    _rasterizer.depth_bias = bias;
    _rasterizer.slope_scale = scale;
    _rasterizer.clamp = clamp;
    [self rasterizerChanged];
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope afterStages:(MTLRenderStages)after beforeStages:(MTLRenderStages)before
{
    if (self.ended) {
        [self fail:@"Direct render encoder already ended"];
        return;
    }
    if (!scope)
        return;
    constexpr MTLRenderStages meshStages = MTLRenderStageObject | MTLRenderStageMesh;
    if (before & meshStages)
        [self meshBarrierAfter:after];
    // The dispatches of the object and mesh functions are never in the same part of the pass as a draw they order with.
    after &= ~meshStages;
    before &= ~meshStages;
    if (!after || !before)
        return;
    if (auto* arena = [self recordArena]) {
        auto* entry = arena->make<DirectBarrierEntry>();
        entry->scope = scope;
        entry->after = after;
        entry->before = before;
        [self append:entry];
    }
}
- (void)memoryBarrierWithResources:(const id<MTLResource> __unsafe_unretained[])resources count:(NSUInteger)count
                       afterStages:(MTLRenderStages)after beforeStages:(MTLRenderStages)before
{
    if (self.ended) {
        [self fail:@"Direct render encoder already ended"];
        return;
    }
    if (!count)
        return;
    if (!resources) {
        [self fail:@"null Direct render memory barrier resource list"];
        return;
    }
    MTLBarrierScope scope = 0;
    for (NSUInteger i = 0; i < count; ++i) {
        id<MTLResource> resource = resources[i];
        if (!resource || resource.device != self.device) {
            [self fail:@"foreign Direct render memory barrier resource"];
            return;
        }
        [self.commandBuffer holdReference:resource];
        if ([resource conformsToProtocol:@protocol(MTLBuffer)]) {
            scope |= MTLBarrierScopeBuffers;
        } else if ([resource conformsToProtocol:@protocol(MTLTexture)]) {
            scope |= MTLBarrierScopeTextures;
            if ((((id<MTLTexture>)resource).usage & MTLTextureUsageRenderTarget) != 0)
                scope |= MTLBarrierScopeRenderTargets;
        } else {
            scope |= MTLBarrierScopeBuffers | MTLBarrierScopeTextures;
        }
    }
    [self memoryBarrierWithScope:scope afterStages:after beforeStages:before];
}
- (void)textureBarrier
{
    [self memoryBarrierWithScope:MTLBarrierScopeRenderTargets | MTLBarrierScopeTextures
                     afterStages:MTLRenderStageFragment
                    beforeStages:MTLRenderStageFragment];
}
- (void)drawPrimitives:(MTLPrimitiveType)primitive vertexStart:(NSUInteger)start vertexCount:(NSUInteger)count
        instanceCount:(NSUInteger)instances baseInstance:(NSUInteger)base
{
    if (_recordId)
        directRecordOp(_recordId, "draw", {directRecValue(primitive), directRecValue(start), directRecValue(count), directRecValue(instances)});
    ++_recordedDraws;
    auto* arena = [self recordArena];
    if (!arena)
        return;
    auto* entry = arena->make<DirectDrawEntry>();
    entry->primitive = primitive;
    entry->start = start;
    entry->count = count;
    entry->instances = instances;
    entry->baseInstance = base;
    entry->provokingVertexLast = _provokingVertexLast;
    entry->amplification = [self recordedAmplification];
    [self appendDraw:entry];
}
- (void)drawPrimitives:(MTLPrimitiveType)p vertexStart:(NSUInteger)s vertexCount:(NSUInteger)n instanceCount:(NSUInteger)i
{
    [self drawPrimitives:p vertexStart:s vertexCount:n instanceCount:i baseInstance:0];
}
- (void)drawPrimitives:(MTLPrimitiveType)p vertexStart:(NSUInteger)s vertexCount:(NSUInteger)n
{
    [self drawPrimitives:p vertexStart:s vertexCount:n instanceCount:1 baseInstance:0];
}

// What a draw of `count` indices can read of them. Metal has no error for a draw that names more than its index buffer
// holds: MAX_INDICES bounds the DMA, and an index past it reads 0 (Turnip's tu_CmdBindIndexBuffer2KHR; Apple's device too).
static size_t directIndexBytes(__unsafe_unretained NAMDirectBuffer* source, size_t offset, size_t count, size_t element)
{
    return offset < source->_length ? std::min(count, (source->_length - offset) / element) * element : 0;
}

// The offset of the first index Metal reads: one that is no multiple of the index size is rounded down to it (measured on
// Apple's device, where it is no error either).
static size_t directIndexOffset(size_t offset, MTLIndexType type)
{
    return offset & ~size_t(type == MTLIndexTypeUInt16 ? 1 : 3);
}

// Buffers may be views of an imported allocation. The Metal offset can be
// aligned while the resulting IOVA is unsuitable for the index DMA.
static bool directIndexRange(uint64_t base, size_t offset, size_t length, uint32_t element)
{
    return base && native::vfd::valid_gpu_range(base + offset, length, element);
}

static bool directIndexBaseVertexFits(NSInteger base)
{
    // Preserve the native unsigned field's existing positive range and admit
    // negative Metal bases that have a 32-bit two's-complement representation.
    return base >= INT32_MIN && base <= NSInteger(UINT32_MAX);
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitive indexCount:(NSUInteger)count indexType:(MTLIndexType)type
                  indexBuffer:(__unsafe_unretained id<MTLBuffer>)indices indexBufferOffset:(NSUInteger)offset instanceCount:(NSUInteger)instances
                    baseVertex:(NSInteger)baseVertex baseInstance:(NSUInteger)baseInstance
{
    if (_recordId)
        directRecordOp(_recordId, "drawi", {directRecValue(primitive), directRecValue(count), directRecValue(type), directRecObject(indices), directRecValue(offset), directRecValue(instances)});
    offset = directIndexOffset(offset, type);
    const bool provokingVertexLast = _provokingVertexLast;
    const bool primitiveRestart = directRestarts(type <= MTLIndexTypeUInt32 ? _primitiveRestart[type] : 0, primitive);
    ++_recordedDraws;
    if (count && instances && !_ended && [indices isKindOfClass:NAMDirectBuffer.class]) {
        __unsafe_unretained NAMDirectBuffer* source = (NAMDirectBuffer*)indices;
        const size_t element = type == MTLIndexTypeUInt16 ? 2 : 4;
        if (const size_t bytes = directIndexBytes(source, offset, count, element)) {
            const auto range = directBufferRange(source).region(offset, bytes);
            [self hold:source range:range from:offset rest:false write:false];
            const bool direct = directIndexRange(range.gpu, offset, bytes, uint32_t(element));
            if (!direct)
                _recordedIndexBytes = render::IndexSnapshots::add_hint(_recordedIndexBytes, bytes);
            if (direct && bytes / element == count && _amplification.ordinary() && source->_device == _device &&
                type <= MTLIndexTypeUInt32 && primitive <= MTLPrimitiveTypeTriangleStrip &&
                directIndexBaseVertexFits(baseVertex) && count <= UINT32_MAX &&
                instances <= UINT32_MAX && baseInstance <= UINT32_MAX) {
                auto* entry = _arena->make<DirectIndexedEntry>();
                entry->primitive = uint8_t(primitive);
                entry->wide = type == MTLIndexTypeUInt32;
                entry->primitiveRestart = primitiveRestart;
                entry->provokingVertexLast = provokingVertexLast;
                entry->count = uint32_t(count);
                entry->instances = uint32_t(instances);
                entry->baseVertex = uint32_t(baseVertex);
                entry->baseInstance = uint32_t(baseInstance);
                entry->indices = source;
                entry->offset = offset;
                [self appendDraw:entry];
                return;
            }
        }
    }
    auto* arena = [self recordArena];
    if (!arena)
        return;
    auto* entry = arena->make<DirectDrawIndexedEntry>();
    entry->indices = indices;
    entry->device = self.device;
    entry->primitive = primitive;
    entry->type = type;
    entry->count = count;
    entry->offset = offset;
    entry->instances = instances;
    entry->baseVertex = baseVertex;
    entry->baseInstance = baseInstance;
    entry->primitiveRestart = primitiveRestart;
    entry->provokingVertexLast = provokingVertexLast;
    entry->amplification = [self recordedAmplification];
    [self hold:indices];
    [self hold:entry->device];
    [self appendDraw:entry];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)p indexCount:(NSUInteger)n indexType:(MTLIndexType)t
                  indexBuffer:(__unsafe_unretained id<MTLBuffer>)b indexBufferOffset:(NSUInteger)o instanceCount:(NSUInteger)i
{
    [self drawIndexedPrimitives:p indexCount:n indexType:t indexBuffer:b indexBufferOffset:o instanceCount:i baseVertex:0 baseInstance:0];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)p indexCount:(NSUInteger)n indexType:(MTLIndexType)t
                  indexBuffer:(__unsafe_unretained id<MTLBuffer>)b indexBufferOffset:(NSUInteger)o
{
    [self drawIndexedPrimitives:p indexCount:n indexType:t indexBuffer:b indexBufferOffset:o instanceCount:1 baseVertex:0 baseInstance:0];
}
// The command processor reads the caller's record in GPU execution order.
- (void)directIndirectDraw:(BOOL)indexed primitive:(MTLPrimitiveType)primitive indexType:(MTLIndexType)type
               indexBuffer:(id<MTLBuffer>)indices indexBufferOffset:(NSUInteger)offset
             indirectBuffer:(id<MTLBuffer>)indirect indirectBufferOffset:(NSUInteger)argsOffset
{
    offset = directIndexOffset(offset, type);
    const bool provokingVertexLast = _provokingVertexLast;
    const bool primitiveRestart = directRestarts(type <= MTLIndexTypeUInt32 ? _primitiveRestart[type] : 0, primitive);
    const size_t recordBytes = indexed ? sizeof(MTLDrawIndexedPrimitivesIndirectArguments)
                                       : sizeof(MTLDrawPrimitivesIndirectArguments);
    ++_recordedDraws;
    [self.commandBuffer holdReference:indices];
    [self.commandBuffer holdReference:indirect];
    if ([indices isKindOfClass:NAMDirectBuffer.class] && offset < indices.length) {
        const auto range = [(NAMDirectBuffer*)indices directRange].region(offset, indices.length - offset);
        [self.commandBuffer trackRange:range write:false];
        readsAttachment = readsAttachment || directOverlapsAny(attachmentRanges, range);
        const size_t element = type == MTLIndexTypeUInt16 ? 2 : 4;
        if (const size_t bytes = directIndexBytes((NAMDirectBuffer*)indices, offset, SIZE_MAX, element);
            bytes && !directIndexRange(range.gpu, offset, bytes, uint32_t(element)))
            _recordedIndexBytes = render::IndexSnapshots::add_hint(_recordedIndexBytes, bytes);
    }
    if ([indirect isKindOfClass:NAMDirectBuffer.class] && argsOffset <= indirect.length &&
        recordBytes <= indirect.length - argsOffset) {
        const auto range = [(NAMDirectBuffer*)indirect directRange].region(argsOffset, recordBytes);
        [self.commandBuffer trackRange:range write:false];
        readsAttachment = readsAttachment || directOverlapsAny(attachmentRanges, range);
    }
    auto* arena = [self recordArena];
    if (!arena)
        return;
    auto* entry = arena->make<DirectDrawIndirectEntry>();
    entry->indices = indices;
    entry->indirect = indirect;
    entry->device = self.device;
    entry->primitive = primitive;
    entry->type = type;
    entry->offset = offset;
    entry->argsOffset = argsOffset;
    entry->indexed = indexed;
    entry->primitiveRestart = primitiveRestart;
    entry->provokingVertexLast = provokingVertexLast;
    entry->amplification = [self recordedAmplification];
    [self hold:indices];
    [self hold:indirect];
    [self hold:entry->device];
    [self appendDraw:entry];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitive indexType:(MTLIndexType)type indexBuffer:(id<MTLBuffer>)indices
             indexBufferOffset:(NSUInteger)offset indirectBuffer:(id<MTLBuffer>)indirect indirectBufferOffset:(NSUInteger)argsOffset
{
    [self directIndirectDraw:YES primitive:primitive indexType:type indexBuffer:indices indexBufferOffset:offset
               indirectBuffer:indirect indirectBufferOffset:argsOffset];
}
- (void)drawPrimitives:(MTLPrimitiveType)primitive indirectBuffer:(id<MTLBuffer>)indirect indirectBufferOffset:(NSUInteger)argsOffset
{
    [self directIndirectDraw:NO primitive:primitive indexType:MTLIndexTypeUInt16 indexBuffer:nil indexBufferOffset:0
               indirectBuffer:indirect indirectBufferOffset:argsOffset];
}
- (void)setTessellationFactorBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset instanceStride:(NSUInteger)instanceStride
{
    if (buffer && (![buffer isKindOfClass:[NAMDirectBuffer class]] || buffer.device != self.device)) {
        [self fail:@"foreign Direct tessellation factor buffer"];
        return;
    }
    [self.commandBuffer holdReference:buffer];
    _factors.buffer = _factorBuffer = buffer;
    _factors.offset = offset;
    _factors.instanceStride = instanceStride;
}
- (void)setTessellationFactorScale:(float)scale { _factors.scale = scale; }
// A range the replayed draw reads: what the pass writes must not be merged across it.
- (void)trackDrawBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset length:(NSUInteger)length
{
    [self.commandBuffer holdReference:buffer];
    if (![buffer isKindOfClass:NAMDirectBuffer.class] || offset >= buffer.length)
        return;
    const auto range = [(NAMDirectBuffer*)buffer directRange].region(offset, std::min(length, buffer.length - offset));
    [self.commandBuffer trackRange:range write:false];
    readsAttachment = readsAttachment || directOverlapsAny(attachmentRanges, range);
}
// The four draws differ in what they name; the pipeline's function states the control points of a patch.
- (void)recordPatches:(const DirectDrawPatchesEntry&)draw
{
    if (_recordId)
        directRecordOp(_recordId, "drawp", {directRecValue(draw.start), directRecValue(draw.count), directRecValue(draw.instances)});
    ++_recordedDraws;
    [self trackDrawBuffer:draw.patchIndices offset:draw.patchIndexOffset length:NSUIntegerMax];
    [self trackDrawBuffer:draw.controlPointIndices offset:draw.controlPointIndexOffset length:NSUIntegerMax];
    [self trackDrawBuffer:draw.indirect offset:draw.argsOffset length:sizeof(MTLDrawPatchIndirectArguments)];
    [self trackDrawBuffer:_factors.buffer offset:_factors.offset length:NSUIntegerMax];
    auto* arena = [self recordArena];
    if (!arena)
        return;
    auto* entry = arena->make<DirectDrawPatchesEntry>(draw);
    entry->device = self.device;
    entry->factors = _factors;
    entry->provokingVertexLast = _provokingVertexLast;
    entry->amplification = [self recordedAmplification];
    [self hold:entry->patchIndices];
    [self hold:entry->controlPointIndices];
    [self hold:entry->indirect];
    [self hold:entry->factors.buffer];
    [self hold:entry->device];
    [self appendDraw:entry];
}
- (void)drawPatches:(NSUInteger)controlPoints patchStart:(NSUInteger)start patchCount:(NSUInteger)count
    patchIndexBuffer:(id<MTLBuffer>)patchIndices patchIndexBufferOffset:(NSUInteger)patchIndexOffset
       instanceCount:(NSUInteger)instances baseInstance:(NSUInteger)baseInstance
{
    [self drawIndexedPatches:controlPoints patchStart:start patchCount:count patchIndexBuffer:patchIndices
      patchIndexBufferOffset:patchIndexOffset controlPointIndexBuffer:nil controlPointIndexBufferOffset:0
               instanceCount:instances baseInstance:baseInstance];
}
- (void)drawPatches:(NSUInteger)controlPoints patchIndexBuffer:(id<MTLBuffer>)patchIndices
    patchIndexBufferOffset:(NSUInteger)patchIndexOffset indirectBuffer:(id<MTLBuffer>)indirect
      indirectBufferOffset:(NSUInteger)argsOffset
{
    [self drawIndexedPatches:controlPoints patchIndexBuffer:patchIndices patchIndexBufferOffset:patchIndexOffset
     controlPointIndexBuffer:nil controlPointIndexBufferOffset:0 indirectBuffer:indirect indirectBufferOffset:argsOffset];
}
- (void)drawIndexedPatches:(NSUInteger)controlPoints patchStart:(NSUInteger)start patchCount:(NSUInteger)count
          patchIndexBuffer:(id<MTLBuffer>)patchIndices patchIndexBufferOffset:(NSUInteger)patchIndexOffset
   controlPointIndexBuffer:(id<MTLBuffer>)indices controlPointIndexBufferOffset:(NSUInteger)indexOffset
             instanceCount:(NSUInteger)instances baseInstance:(NSUInteger)baseInstance
{
    (void)controlPoints;
    DirectDrawPatchesEntry draw;
    draw.start = start;
    draw.count = count;
    draw.instances = instances;
    draw.baseInstance = baseInstance;
    draw.patchIndices = patchIndices;
    draw.patchIndexOffset = patchIndexOffset;
    draw.controlPointIndices = indices;
    draw.controlPointIndexOffset = indexOffset;
    [self recordPatches:draw];
}
- (void)drawIndexedPatches:(NSUInteger)controlPoints patchIndexBuffer:(id<MTLBuffer>)patchIndices
    patchIndexBufferOffset:(NSUInteger)patchIndexOffset controlPointIndexBuffer:(id<MTLBuffer>)indices
    controlPointIndexBufferOffset:(NSUInteger)indexOffset indirectBuffer:(id<MTLBuffer>)indirect
             indirectBufferOffset:(NSUInteger)argsOffset
{
    (void)controlPoints;
    DirectDrawPatchesEntry draw;
    draw.isIndirect = true;
    draw.indirect = indirect;
    draw.argsOffset = argsOffset;
    draw.patchIndices = patchIndices;
    draw.patchIndexOffset = patchIndexOffset;
    draw.controlPointIndices = indices;
    draw.controlPointIndexOffset = indexOffset;
    [self recordPatches:draw];
}
- (void)executeIndirect:(id<MTLIndirectCommandBuffer>)buffer range:(NSRange)range
               indirect:(id<MTLBuffer>)indirect offset:(NSUInteger)offset
{
    try {
        auto* icb = directICB(self.device, buffer);
        if (icb.compute || (!indirect && !directICBRange(range, icb.size)))
            throw std::invalid_argument("invalid Direct indirect render execution");
        auto* arena = [self recordArena];
        if (!arena)
            return;
        [self.commandBuffer holdReference:icb];
        [self.commandBuffer holdReference:indirect];
        [self.commandBuffer trackRange:[icb directRange] write:false];
        if (indirect)
            [self.commandBuffer trackRange:[(NAMDirectBuffer*)indirect directRange] write:false];
        // The replay reads the commands on the CPU: every earlier pass runs first.
        readsAttachment = _executes = true;
        _looksUpTextures = {true, true};   // its commands may bring pipelines of their own
        ++_recordedDraws;
        auto* entry = arena->make<DirectExecuteEntry>();
        entry->commands = icb;
        entry->indirect = indirect;
        entry->offset = offset;
        entry->range = range;
        entry->owner = self.commandBuffer;
        entry->rasterizer = _rasterizer;
        entry->primitiveRestart = _primitiveRestart;
        entry->provokingVertexLast = _provokingVertexLast;
        entry->amplification = _amplification;
        NSArray<NSMutableSet*>* stages = objc_getAssociatedObject(self, &directStageResources);
        NSSet* declared = [stages[0] setByAddingObjectsFromSet:stages[1]];
        entry->declared = declared;
        [self hold:icb];
        [self hold:indirect];
        [self hold:declared];
        [self appendDraw:entry];
    } catch (const std::exception& error) {
        [self fail:@(error.what())];
    }
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range
{
    [self executeIndirect:buffer range:range indirect:nil offset:0];
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer indirectBuffer:(id<MTLBuffer>)indirect
           indirectBufferOffset:(NSUInteger)offset
{
    if (!indirect)
        [self fail:@"missing Direct indirect execution range buffer"];
    else
        [self executeIndirect:buffer range:NSMakeRange(0, 0) indirect:indirect offset:offset];
}
// An encoder that only records the draws of an execute call, for its replay: it starts with the state the call was
// made with, and its entries are valid while it lives.
- (void)continueState:(const DirectExecuteEntry&)entry
{
    _arena = std::make_shared<piano::direct::DirectCommandArena>();
    _state.continues = true;
    _rasterizer = entry.rasterizer;
    _primitiveRestart = entry.primitiveRestart;
    _provokingVertexLast = entry.provokingVertexLast;
    _amplification = entry.amplification;
}
- (const DirectRenderEntry*)recordedEntries { return _first; }
- (void)drawRecorded:(NAMDirectIndirectCommandBuffer*)commands index:(NSUInteger)index draw:(const render::RecordedDraw&)draw
{
    auto* entry = [self recordArena]->make<DirectDrawRecordedEntry>();
    entry->commands = commands;
    entry->index = index;
    entry->draw = &draw;
    entry->provokingVertexLast = _provokingVertexLast;
    entry->amplification = [self recordedAmplification];
    [self appendDraw:entry];
}
- (void)endEncoding
{
    // The commit adds what the handles reach through memory to these sets (DirectResidency.inc).
    const bool lookups = _looksUpTextures[0] || _looksUpTextures[1];
    NSArray<NSMutableSet*>* declared = lookups && !self.ended ? directDeclaredResources(self) : nil;
    if (![self finish])
        return;
    [self recordMeshWork];
    auto deferred = std::move(deferredPass);
    auto visibility = visibilityBuffer;
    const bool accumulate = visibilityAccumulate;
    const DirectRenderEntry* operations = std::exchange(_first, nullptr);
    _last = nullptr;
    auto arena = std::move(_arena);   // the replay's entries live as long as this task
    __unsafe_unretained NAMDirectRenderPipeline* lastPipeline = _state.pipeline.now.pipeline;
    auto tiles = std::move(tile);     // and the work of its tile dispatches
    auto meshes = std::move(mesh);    // and of its mesh draws
    const bool diagnosed = std::exchange(_diagnosed, false);
    gDirectRenderEncoders.fetch_add(1, std::memory_order_relaxed);
    gDirectRenderEntries.fetch_add(std::exchange(_entries, 0u), std::memory_order_relaxed);
    const NSUInteger recordedDraws = std::exchange(_recordedDraws, 0);
    const size_t indexBytes = std::exchange(_recordedIndexBytes, 0);
    __unsafe_unretained NAMDirectCommandBuffer* commands = _commandBuffer;
    auto snapshots = indexBytes || _executes ? [commands indexSnapshots] : nullptr;
    __weak NAMDirectCommandBuffer* weakCmd = commands;
    auto link = std::make_shared<DirectRenderLink>();
    link->readsAttachment = readsAttachment;
    link->recordedDraws = recordedDraws;
    link->recorded = std::move(pass);
    if (declared)
        [commands lookUp:{declared, _looksUpTextures, std::move(attachmentRanges), link}];
    const uint32_t recordId = _recordId;
    [commands endRenderEncoder:^{
        (void)arena;
        (void)tiles;
        (void)meshes;
        DirectRenderDiagState diagState;
        diagState.recordId = recordId;
        DirectRenderDiagState* diag = diagnosed ? &diagState : nullptr;
        try {
            std::exchange(link->before, {}).run();
            auto active = std::move(link->recorded);
            if (deferred)
                active = beginRenderPass(*deferred, visibility, accumulate);
            if (!active)
                throw std::logic_error("Direct render pass has no native encoder");
            // The open pass before this one continues here only if this replay cannot read what it
            // renders: the same attachments and no replayed read of them. Otherwise it ends first.
            std::shared_ptr<piano_render_encoder> into;
            if (link->previous)
                into = std::move(link->previous->open);
            link->previous.reset();
            if (into) {
                int match = 0, actions = 0;
                checkedRender(piano_render_targets_match_actions(into.get(), active.get(), &match, &actions));
                if (!match || link->readsAttachment) {
                    directSubmitRenderPass(into.get(), !match ? (actions ? DirectPassEnd::actions : DirectPassEnd::targets)
                                                              : DirectPassEnd::reads);
                    into.reset();
                }
            }
            DirectRenderRepackBatch replay{.snapshots = snapshots.get(), .indexBytes = indexBytes};
            {
                DirectRenderRepackScope scope(replay);
                directReplayRender(operations, active.get(), diagState);
                diagState.pipeline = lastPipeline;   // no draw may have used it; a failure from here on names it
            }
            if (into) {
                int merged = 0;
                checkedRender(piano_render_merge(into.get(), active.get(), &merged));
                if (merged) {
                    active = std::move(into);
                    gDirectMergedPasses.fetch_add(1, std::memory_order_relaxed);
                    if (auto* stats = render::RenderResidencyScope::worker_stats())
                        ++stats->merged_passes;
                } else {
                    directSubmitRenderPass(into.get(), DirectPassEnd::refused);
                }
            }
            // This replay's staged copies precede the pass that samples them. A refused merge has
            // just submitted the earlier pass, so they also follow it, as without merging.
            if (!replay.uploads.empty()) {
                directQueueRender([&](render::DirectRenderEngine& renderer) {
                    renderer.blit_pipelined(replay.uploads, "linear-repack");
                });
            }
            if (link->continued) {
                int open = 0;
                checkedRender(piano_render_can_stay_open(active.get(), &open));
                if (open) {
                    link->open = std::move(active);
                    return;
                }
            }
            directSubmitRenderPass(active.get(), link->continued ? DirectPassEnd::closed : link->unlinked);
        } catch (const std::exception& error) {
            if (NAMDirectCommandBuffer* cmd = weakCmd) {
                const char* what = error.what();
                const char* op = (diag && diag->opName) ? diag->opName : "renderDraw";
                char vsToken[65], fsToken[65], detail[512];
                auto* named = diag ? diag->pipeline : nil;
                directExtractDrawShaders(what, named ? named->vertexName : nil, named ? named->fragmentName : nil,
                                         vsToken, sizeof(vsToken), fsToken, sizeof(fsToken));
                std::snprintf(detail, sizeof(detail), "op=%s vs=%s fs=%s detail=%.320s",
                              op, vsToken, fsToken, (what && *what) ? what : "unknown");
                [cmd fail:@((what && *what) ? what : "Direct render draw failed")
               accounting:piano::direct::FailureReason::command_buffer_failed
                   detail:detail];
            }
            throw;
        }
    } link:link];
    directFinishRenderConversions(self, recordedDraws, deferred.get());
}
@end

static const DirectAmplification kDirectNoAmplification{};

static void directReplayTexture(piano_render_encoder* encoder, NAMDirectTexture* owned, unsigned stage, NSUInteger index,
                                bool writable)
{
    auto desc = owned ? [owned sampledDescriptor] : piano_render_texture_desc{};
    desc.writable = writable;
    BufferHandle shadow;
    if (owned && owned->layout->needs_linear_repack()) {
        const void* key = (__bridge const void*)owned;
        if (directRenderRepackBatch) {
            auto it = directRenderRepackBatch->staged.find(key);
            if (it == directRenderRepackBatch->staged.end()) {
                const auto padded = directLinearSamplingLayout(*owned->layout);
                auto stagedShadow = allocateMetal(padded.size_bytes());
                directRenderRepackBatch->uploads.push_back(
                    directLinearUpload(*owned->layout, render::unwrap(owned->backing.get()),
                                       padded, render::unwrap(stagedShadow.get())));
                it = directRenderRepackBatch->staged.emplace(key, DirectRenderRepack{
                    std::move(stagedShadow), padded.mips().front().row_pitch, padded.size_bytes()}).first;
            }
            shadow = it->second.shadow;
            // A shader write to the repacked copy would not reach the texture.
            desc.writable = 0;
            desc.memory = {shadow.get(), 0, it->second.size};
            desc.row_pitch = it->second.row_pitch;
            desc.plane_offset = 0;
        } else {
            const auto padded = directLinearSamplingLayout(*owned->layout);
            shadow = allocateMetal(padded.size_bytes());
            desc.writable = 0;
            auto& renderer = render::unwrap(gDirectDeviceState->backend->render);
            renderer.blit(directLinearUpload(*owned->layout, render::unwrap(owned->backing.get()),
                                             padded, render::unwrap(shadow.get())), "linear-repack");
            desc.memory = {shadow.get(), 0, padded.size_bytes()};
            desc.row_pitch = padded.mips().front().row_pitch;
            desc.plane_offset = 0;
        }
    }
    checkedRender(piano_render_set_texture(encoder, stage, u32(index), owned ? &desc : nullptr));
}

// Indices whose address the command processor cannot fetch (a view of an imported allocation), in a copy it can.
static render::BufferView directIndexSnapshot(NAMDirectBuffer* source, const render::BufferView& view, native::vfd::IndexType type)
{
    // It can be staged only from a valid CPU view. Order this rare CPU reader after any earlier GPU writer.
    auto* arena = directRenderRepackBatch->snapshots;
    const auto cpu = view.buffer.contents();
    if (!arena || view.offset > cpu.size() || view.length > cpu.size() - view.offset)
        throw std::invalid_argument("Direct indexed draw has neither a DMA nor a CPU-readable range");
    auto& renderEngine = render::unwrap(gDirectDeviceState->backend->render);
    directQueueRender([&](render::DirectRenderEngine& renderer) {
        renderer.drain_if_written(render::unwrap(source->backing.get()));
    });
    const auto snapshot = arena->copy(
        cpu.subspan(view.offset, view.length), type, directRenderRepackBatch->indexBytes, [&](size_t size) {
            auto buffer = renderEngine.allocate(size);
            if (gDirectDeviceState->statsEnabled)
                ++gDirectDeviceState->metalAllocations;
            return buffer;
        });
    if (auto* stats = render::RenderResidencyScope::worker_stats()) {
        if (const auto base = view.buffer.gpu_address(); base && native::vfd::valid_gpu_range(base + view.offset, view.length, 1))
            ++stats->unaligned_index_snapshots;
        else
            ++stats->unmappable_index_snapshots;
    }
    return snapshot.view;
}

static void directReplayDrawIndexed(piano_render_encoder* e, const DirectDrawIndexedEntry& entry, DirectRenderDiagState& diag)
{
    if (!entry.count || !entry.instances)
        return;
    if (!diag.pipeline) {
        diag.opName = "drawIndexedPrimitives";
        throw std::invalid_argument("render draw issued without a bound pipeline");
    }
    diag.opName = "renderDraw";
    const DirectAmplification& amplification = entry.amplification ? *entry.amplification : kDirectNoAmplification;
    directCheckAmplification(diag.pipeline, amplification);
    verifyObject((NAMDirectObject*)entry.indices, [NAMDirectBuffer class], entry.device);
    auto* source = (NAMDirectBuffer*)entry.indices;
    if (!source || !directIndexBaseVertexFits(entry.baseVertex) ||
        (entry.type != MTLIndexTypeUInt16 && entry.type != MTLIndexTypeUInt32))
        throw std::invalid_argument("unsupported Direct indexed draw");
    const size_t element = entry.type == MTLIndexTypeUInt16 ? 2 : 4;
    const auto indexType = element == 2 ? native::vfd::IndexType::UInt16 : native::vfd::IndexType::UInt32;
    const piano_render_draw_desc draw{.primitive = u32(entry.primitive),
        .index_type = uint32_t(indexType), .count = u32(entry.count), .instances = u32(entry.instances),
        .base_vertex = uint32_t(entry.baseVertex), .base_instance = u32(entry.baseInstance),
        .primitive_restart = entry.primitiveRestart, .provoking_vertex_last = entry.provokingVertexLast};
    // The CP reads the application's index buffer directly; VFD_VERTEX_BUFFER_SIZE bounds the vertex
    // fetches its indices name (DirectVfdPm4.cpp check_draw, W-136 V24), so no index scan is needed.
    render::BufferView view;
    if (const size_t bytes = directIndexBytes(source, entry.offset, entry.count, element)) {
        view = [source viewAt:entry.offset length:bytes];
        // The read access joins the render manifest. Earlier GPU writes
        // are ordered by the existing ring dependency path.
        if (!directIndexRange(view.buffer.gpu_address(), view.offset, view.length, uint32_t(element)))
            view = directIndexSnapshot(source, view, indexType);
        else if (auto* stats = render::RenderResidencyScope::worker_stats())
            ++stats->direct_index_draws;
    }
    directDraw(e, &draw, diag, amplification, &view);
}

static void directReplayDrawIndirect(piano_render_encoder* e, const DirectDrawIndirectEntry& entry, DirectRenderDiagState& diag)
{
    const bool indexed = entry.indexed;
    const MTLPrimitiveType primitive = entry.primitive;
    const MTLIndexType type = entry.type;
    const NSUInteger offset = entry.offset, argsOffset = entry.argsOffset;
    const bool primitiveRestart = entry.primitiveRestart, provokingVertexLast = entry.provokingVertexLast;
    const DirectAmplification& amplification = entry.amplification ? *entry.amplification : kDirectNoAmplification;
    const size_t element = type == MTLIndexTypeUInt16 ? 2 : 4;
    const size_t recordBytes = indexed ? sizeof(MTLDrawIndexedPrimitivesIndirectArguments)
                                       : sizeof(MTLDrawPrimitivesIndirectArguments);
    id<MTLBuffer> indices = entry.indices;
    id<MTLBuffer> indirect = entry.indirect;
    id<MTLDevice> device = entry.device;
    if (!diag.pipeline) {
        diag.opName = indexed ? "drawIndexedPrimitives" : "drawPrimitives";
        throw std::invalid_argument("render draw issued without a bound pipeline");
    }
    diag.opName = "renderDraw";
    directCheckAmplification(diag.pipeline, amplification);
    verifyObject((NAMDirectObject*)indices, [NAMDirectBuffer class], device);
    verifyObject((NAMDirectObject*)indirect, [NAMDirectBuffer class], device);
    auto* source = (NAMDirectBuffer*)indices;
    auto* arguments = (NAMDirectBuffer*)indirect;
    if (!arguments || (indexed && (!source || (type != MTLIndexTypeUInt16 && type != MTLIndexTypeUInt32))))
        throw std::invalid_argument(indexed ? "unsupported Direct indexed indirect draw"
                                            : "unsupported Direct indirect draw");
    if (argsOffset % 4 || argsOffset > arguments.length || recordBytes > arguments.length - argsOffset)
        throw std::out_of_range("Direct indirect draw arguments exceed their buffer or are misaligned");
    const auto argumentsView = [arguments viewAt:argsOffset length:recordBytes];
    render::BufferView indexView;
    if (indexed) {
        if (const size_t bytes = directIndexBytes(source, offset, SIZE_MAX, element)) {
            indexView = [source viewAt:offset length:bytes];
            if (!directIndexRange(indexView.buffer.gpu_address(), indexView.offset, indexView.length, uint32_t(element)))
                indexView = directIndexSnapshot(source, indexView,
                    element == 2 ? native::vfd::IndexType::UInt16 : native::vfd::IndexType::UInt32);
        }
    }
    const piano_render_draw_desc draw{
        .primitive = u32(primitive),
        .index_type = u32(indexed ? (type == MTLIndexTypeUInt16 ? PIANO_RENDER_INDEX_UINT16 : PIANO_RENDER_INDEX_UINT32) : 0),
        .primitive_restart = primitiveRestart, .provoking_vertex_last = provokingVertexLast,
        .indirect = {arguments->backing.get(), argumentsView.offset, argumentsView.length}};
    directDraw(e, &draw, diag, amplification, &indexView);
}

static void directReplayDrawPatches(piano_render_encoder* e, const DirectDrawPatchesEntry& entry, DirectRenderDiagState& diag)
{
    if (!entry.isIndirect && (!entry.count || !entry.instances))
        return;
    if (!diag.pipeline) {
        diag.opName = "drawPatches";
        throw std::invalid_argument("render draw issued without a bound pipeline");
    }
    diag.opName = "renderDraw";
    const DirectAmplification& amplification = entry.amplification ? *entry.amplification : kDirectNoAmplification;
    directCheckAmplification(diag.pipeline, amplification);
    // The hull stage reads the factors and indices with a bounds check, so a buffer that is too short
    // culls patches. An offset past the Metal length binds nothing of the backing's padding.
    const auto view = [&](id<MTLBuffer> buffer, NSUInteger offset) -> piano_render_view {
        verifyObject((NAMDirectObject*)buffer, [NAMDirectBuffer class], entry.device);
        auto* owned = (NAMDirectBuffer*)buffer;
        if (!owned)
            return {};
        if (offset >= owned.length)
            return {owned->backing.get(), UINT64_MAX, 0};
        const auto range = [owned viewAt:offset length:0];
        return {owned->backing.get(), range.offset, range.length};
    };
    piano_render_patch_draw_desc draw{
        .factors = view(entry.factors.buffer, entry.factors.offset),
        .factor_instance_stride = entry.factors.instanceStride, .factor_scale = entry.factors.scale,
        .patch_indices = view(entry.patchIndices, entry.patchIndexOffset),
        .control_point_indices = view(entry.controlPointIndices, entry.controlPointIndexOffset),
        .provoking_vertex_last = entry.provokingVertexLast};
    if (entry.isIndirect) {
        verifyObject((NAMDirectObject*)entry.indirect, [NAMDirectBuffer class], entry.device);
        auto* arguments = (NAMDirectBuffer*)entry.indirect;
        constexpr size_t recordBytes = sizeof(MTLDrawPatchIndirectArguments);
        if (!arguments)
            throw std::invalid_argument("unsupported Direct indirect draw");
        if (entry.argsOffset % 4 || entry.argsOffset > arguments.length || recordBytes > arguments.length - entry.argsOffset)
            throw std::out_of_range("Direct indirect draw arguments exceed their buffer or are misaligned");
        const auto range = [arguments viewAt:entry.argsOffset length:recordBytes];
        draw.indirect = {arguments->backing.get(), range.offset, range.length};
    } else {
        draw.patch_count = u32(entry.count);
        draw.instances = u32(entry.instances);
        draw.first_patch = u32(entry.start);
        draw.base_instance = u32(entry.baseInstance);
    }
    directAmplified(e, diag, amplification, [&] { return piano_render_draw_patches(e, &draw); });
}

static void directReplayBuffer(piano_render_encoder* encoder, const DirectBufferEntry& bound)
{
    piano_render_view view{};
    // Behind the buffer's end there is nothing, as without a buffer: Turnip clamps the range the same way.
    if (__unsafe_unretained NAMDirectBuffer* owned = bound.buffer; owned && bound.offset < owned->_length)
        view = {owned->backing.get(), bound.offset, owned->_length - bound.offset};
    static_assert(uint32_t(0) - 1 == PIANO_RENDER_VERTEX_STRIDE_DYNAMIC);
    checkedRender(bound.stage == PIANO_RENDER_VERTEX
        ? piano_render_set_vertex_buffer(encoder, bound.index, view, bound.strideAndOne - 1)
        : piano_render_set_buffer(encoder, bound.stage, bound.index, view));
}

// Runs the replay of one call. A call Direct can make nothing of loses itself, as Metal and Turnip have no error for it: a
// draw is not drawn (as DirectRenderEngine::encode_pass does with one it cannot encode), and the command buffer goes on.
// Whatever fails for another reason (memory, the queue) still fails the command buffer. True if the call was replayed.
template <class Call>
static bool directContained(const DirectRenderDiagState& diag, Call&& call)
{
    try {
        call();
        return true;
    } catch (const std::invalid_argument& error) {
        piano::direct::record_draw_refusal(diag.opName, error.what(), 1);
    } catch (const std::out_of_range& error) {
        piano::direct::record_draw_refusal(diag.opName, error.what(), 1);
    }
    return false;
}

static void directReplayState(const DirectStateEntry& state, piano_render_encoder* encoder, DirectRenderDiagState& diag)
{
    DirectStateItems items(&state);
    if (state.kinds & DirectPipelineState) {
        diag.pipeline = items.take<DirectPipelineEntry>()->pipeline;
        diag.opName = "renderDraw";
        checkedRender(piano_render_set_pipeline(encoder, diag.pipeline->pipeline.get()));
    }
    if (state.kinds & DirectRasterizerState) {
        diag.rasterizer = items.take<DirectRasterizerEntry>();
        directContained(diag, [&] { checkedRender(piano_render_set_rasterizer(encoder, &diag.rasterizer->value)); });
    }
    if (state.kinds & DirectDepthStencilState) {
        diag.depthStencil = items.take<DirectDepthStencilEntry>();
        directContained(diag, [&] { checkedRender(piano_render_set_depth_stencil(encoder, &diag.depthStencil->value)); });
    }
    if (state.kinds & DirectBlendColorState) {
        const auto color = std::bit_cast<std::array<float, 4>>(items.take<DirectBlendColorEntry>()->color);
        checkedRender(piano_render_set_blend_color(encoder, color[0], color[1], color[2], color[3]));
    }
    if (state.kinds & DirectStencilReferenceState) {
        const auto& reference = *items.take<DirectStencilReferenceEntry>();
        checkedRender(piano_render_set_stencil_reference(encoder, reference.front, reference.back));
    }
    for (const auto& bound : std::span(items.take<DirectBufferEntry>(state.buffers), state.buffers)) {
        diag.buffers[bound.stage][bound.index] = &bound;
        directReplayBuffer(encoder, bound);
    }
    for (const auto& bound : std::span(items.take<DirectTextureEntry>(state.textures), state.textures))
        if (!directContained(diag, [&] {
                directReplayTexture(encoder, bound.texture, bound.stage, bound.index, bound.writable);
            }))
            directReplayTexture(encoder, nil, bound.stage, bound.index, false);
    for (const auto& bound : std::span(items.take<DirectSamplerEntry>(state.samplers), state.samplers)) {
        if (!bound.descriptor || !directContained(diag, [&] {
                const auto sampler = samplerState(bound.descriptor, std::bit_cast<float>(bound.clamps[0]),
                                                  std::bit_cast<float>(bound.clamps[1]));
                checkedRender(piano_render_set_sampler(encoder, bound.stage, bound.index, &sampler));
            }))
            checkedRender(piano_render_set_sampler(encoder, bound.stage, bound.index, nullptr));
    }
    const bool others = diag.viewports.size() > 1;
    if (state.viewports) {
        diag.viewports = {items.take<MTLViewport>(state.viewports), state.viewports};
        const auto& view = diag.viewports[0];
        directContained(diag, [&] {
            checkedRender(piano_render_set_viewport(encoder, view.originX, view.originY, view.width, view.height,
                                                    view.znear, view.zfar));
        });
    }
    if (state.scissors) {
        diag.scissors = {items.take<DirectScissorEntry>(state.scissors), state.scissors};
        const auto& rect = diag.scissors[0];
        directContained(diag, [&] { checkedRender(piano_render_set_scissor(encoder, rect.x, rect.y, rect.width, rect.height)); });
    }
    if ((state.viewports && others) || ((state.viewports || state.scissors) && diag.viewports.size() > 1))
        directContained(diag, [&] { directSetOtherViewports(encoder, diag); });
}

// The indexed draws from `entry` on with nothing between them, at most 64 at once. Returns the last one.
static const DirectRenderEntry* directReplayIndexed(const DirectRenderEntry* entry, piano_render_encoder* encoder,
                                                    DirectRenderDiagState& diag, std::vector<render::IndexedDraw>& run)
{
    diag.opName = "drawIndexedPrimitives";
    if (!diag.pipeline)
        throw std::invalid_argument("render draw issued without a bound pipeline");
    diag.opName = "renderDraw";
    const bool counts = diag.pipeline->argumentHandles[0] || diag.pipeline->argumentHandles[1];   // directCountDrawLookups
    run.clear();
    for (;;) {
        const auto& draw = *static_cast<const DirectIndexedEntry*>(entry);
        run.push_back({{.primitive = native::vfd::PrimitiveType(draw.primitive),
                        .index_type = draw.wide ? native::vfd::IndexType::UInt32 : native::vfd::IndexType::UInt16,
                        .vertex_count = draw.count, .instance_count = draw.instances,
                        .base_vertex = draw.baseVertex, .base_instance = draw.baseInstance},
                       {render::unwrap(draw.indices->backing.get()), draw.offset, uint64_t(draw.count) * (draw.wide ? 4 : 2)},
                       draw.primitiveRestart, draw.provokingVertexLast});
        const auto* next = entry->next;
        if (!next || next->op != DirectRenderOp::Indexed || run.size() == 64 || (next->uncounted && counts))
            break;
        entry = next;
    }
    checkedRender(render::draw_indexed_batch(encoder, std::span<const render::IndexedDraw>(run)));
    if (auto* stats = render::RenderResidencyScope::worker_stats()) {
        stats->direct_index_draws += run.size();
        ++stats->indexed_batch_calls;
    }
    return entry;
}

// The recorded entries in order.
static void directReplayRender(const DirectRenderEntry* entry, piano_render_encoder* encoder, DirectRenderDiagState& diag)
{
    std::vector<render::IndexedDraw> run;
    for (; entry; entry = entry->next) {
        diag.uncounted[0] |= entry->uncounted & 1;
        diag.uncounted[1] |= entry->uncounted >> 1;
        if (entry->op >= DirectRenderOp::Draw && entry->op <= DirectRenderOp::Indexed && diag.pipeline)
            directCountDrawLookups(diag);
        switch (entry->op) {
        case DirectRenderOp::State:
            directReplayState(*static_cast<const DirectStateEntry*>(entry), encoder, diag);
            break;
        case DirectRenderOp::Visibility: {
            const auto& e = *static_cast<const DirectVisibilityEntry*>(entry);
            checkedRender(piano_render_set_visibility_result_mode(encoder, e.mode, e.offset));
            break;
        }
        case DirectRenderOp::MemoryBarrier: {
            const auto& e = *static_cast<const DirectBarrierEntry*>(entry);
            checkedRender(piano_render_memory_barrier(encoder, u32(e.scope), u32(e.after), u32(e.before)));
            break;
        }
        case DirectRenderOp::Draw: directContained(diag, [&] {
            const auto& e = *static_cast<const DirectDrawEntry*>(entry);
            if (!e.count || !e.instances)
                return;
            if (!diag.pipeline) {
                diag.opName = "drawPrimitives";
                throw std::invalid_argument("render draw issued without a bound pipeline");
            }
            diag.opName = "renderDraw";
            const auto& amplification = e.amplification ? *e.amplification : kDirectNoAmplification;
            directCheckAmplification(diag.pipeline, amplification);
            const piano_render_draw_desc draw{.primitive = u32(e.primitive), .count = u32(e.count),
                                               .instances = u32(e.instances), .base_vertex = u32(e.start),
                                               .base_instance = u32(e.baseInstance),
                                               .provoking_vertex_last = e.provokingVertexLast};
            directDraw(encoder, &draw, diag, amplification);
        });
            break;
        case DirectRenderOp::DrawIndexed:
            directContained(diag, [&] {
                directReplayDrawIndexed(encoder, *static_cast<const DirectDrawIndexedEntry*>(entry), diag);
            });
            break;
        case DirectRenderOp::DrawIndirect:
            directContained(diag, [&] {
                directReplayDrawIndirect(encoder, *static_cast<const DirectDrawIndirectEntry*>(entry), diag);
            });
            break;
        case DirectRenderOp::DrawPatches:
            directContained(diag, [&] {
                directReplayDrawPatches(encoder, *static_cast<const DirectDrawPatchesEntry*>(entry), diag);
            });
            break;
        case DirectRenderOp::Indexed:
            directContained(diag, [&] { entry = directReplayIndexed(entry, encoder, diag, run); });
            break;
        case DirectRenderOp::Resources:
            directReplayArgumentResources(encoder, static_cast<const DirectResourcesEntry*>(entry)->declared, diag);
            diag.uncounted = {true, true};
            break;
        case DirectRenderOp::Execute:
            directReplayExecute(*static_cast<const DirectExecuteEntry*>(entry), encoder, diag);
            break;
        case DirectRenderOp::DrawRecorded: {
            const auto& recorded = *static_cast<const DirectDrawRecordedEntry*>(entry);
            diag.opName = "executeCommandsInBuffer";
            if (!diag.pipeline)
                throw std::invalid_argument("render draw issued without a bound pipeline");
            const auto& amplification = recorded.amplification ? *recorded.amplification : kDirectNoAmplification;
            directCheckAmplification(diag.pipeline, amplification);
            const auto record = [recorded.commands recordAt:recorded.index];
            directAmplified(encoder, diag, amplification, [&] {
                return render::draw_recorded(encoder, record, *recorded.draw, recorded.provokingVertexLast);
            });
            break;
        }
        case DirectRenderOp::Tile:
            diag.opName = "dispatchThreadsPerTile";
            directReplayTile(*static_cast<const DirectTileEntry*>(entry), encoder);
            break;
        }
    }
}

// Runs a range of an indirect command buffer in the pass being replayed. Commands that no shader is still writing are
// read here, on the CPU. The others the GPU takes from their records when it gets to them, in this pass and in order.
// What only the CPU can turn into draws (a range or a pipeline a shader wrote) is waited for, and a draw of this very
// pass that writes it ends the pass so far.
static void directReplayExecute(const DirectExecuteEntry& entry, piano_render_encoder* encoder, DirectRenderDiagState& diag)
{
    auto* engine = gDirectDeviceState->backend->render;
    auto& renderer = render::unwrap(engine);
    NAMDirectBuffer* const read[] = {entry.commands.directCommandStorage, (NAMDirectBuffer*)entry.indirect};
    std::array<int, 2> written{};    // by a draw of this pass
    std::array<bool, 2> pending{};   // by that or by work before it
    for (size_t i = 0; i < 2; ++i) {
        if (!read[i])
            continue;
        checkedRender(piano_render_writes(encoder, {read[i]->backing.get(), 0, 0}, &written[i]));
        pending[i] = written[i] || renderer.write_pending(render::unwrap(read[i]->backing.get()));
    }
    const bool restarts = std::ranges::all_of(entry.primitiveRestart, [](uint8_t rule) { return rule == DirectRestartStrips; });
    const bool fromRecords = pending[0] && !pending[1] && restarts && [entry.commands drawsFromRecords];
    if (!fromRecords && (written[0] || written[1]))
        directSplitPass(encoder);
    if (!fromRecords)
        directQueueRender([&](render::DirectRenderEngine&) {
            for (auto* buffer : read)
                if (buffer)
                    renderer.drain_if_written(render::unwrap(buffer->backing.get()));
        });

    const auto range = entry.indirect ? directICBExecutionRange(entry.commands.device, entry.indirect, entry.offset) : entry.range;
    auto* recorder = [NAMDirectRenderEncoder new];
    recorder.device = entry.commands.device;
    recorder.commandBuffer = entry.owner;
    [recorder continueState:entry];
    render::RecordedDraw draw;
    if (fromRecords)
        [entry.commands recordRecords:range into:(id<NAMDirectRecordedDraws>)recorder declared:entry.declared
                             commands:entry.owner draw:draw];
    else
        [entry.commands recordDraws:range into:recorder declared:entry.declared commands:entry.owner];
    if (NSError* error = entry.owner.error)
        throw std::invalid_argument(error.localizedDescription.UTF8String);
    auto state = diag; // with the pipeline an inheriting draw uses
    state.rasterizer = nullptr;
    state.depthStencil = nullptr;
    state.buffers = {};
    directReplayRender([recorder recordedEntries], encoder, state);

    // Put back the state the commands replaced: the encoder's own, or Metal's default.
    if (diag.pipeline && state.pipeline != diag.pipeline)
        checkedRender(piano_render_set_pipeline(encoder, diag.pipeline->pipeline.get()));
    if (state.rasterizer)
        checkedRender(piano_render_set_rasterizer(encoder, &(diag.rasterizer ?: &directDefaultState<DirectRasterizerEntry>)->value));
    if (state.depthStencil)
        checkedRender(piano_render_set_depth_stencil(encoder,
            &(diag.depthStencil ?: &directDefaultState<DirectDepthStencilEntry>)->value));
    for (unsigned stage = 0; stage < 2; ++stage) {
        for (NSUInteger i = 0; i < native::buffer_slots; ++i) {
            if (state.buffers[stage][i]) {
                const DirectBufferEntry unbound{nil, 0, 0, uint8_t(stage), uint8_t(i)};
                const auto* own = diag.buffers[stage][i];
                directReplayBuffer(encoder, own ? *own : unbound);
            }
        }
    }
}
