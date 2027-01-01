/* SPDX-License-Identifier: MIT */
// DM_DEFAULT_MODES: +real

// dm-260: what Metal tells frameworks about our pixel formats (DirectFormatTable.inc). Chess ended at its start with
// "Destination ... texture format 81 must be writable", an assertion of MetalPerformanceShaders.
//   1. every format of the catalogue has the uses Apple's GPU has in Metal's table, and no format is called writable
//      that our shaders do not write; video formats and those we do not have stay unknown
//   2. Apple4 stays NO for everybody else
//   3. MetalPerformanceShaders blurs a texture of each such format into another one of it, and the texture unit is told to
//      encode sRGB for exactly the sRGB ones
// The mock runs no shaders: probes/formatwrites compares the texels with the CPU's on a GPU.

namespace dm260Fixture {

struct Info {
    const char* name;
    uint64_t flags;
    uint64_t rest[14];
};
extern "C" Info MTLPixelFormatGetInfoForDevice(id device, MTLPixelFormat format);

// Found by comparing Metal's answers with its feature set tables: shader writes, filter, blend, color, resolve, multisample.
constexpr uint64_t readable = 1, writable = 2, filtered = 4, blended = 8, colored = 16, resolved = 0x80, multisample = 0x100;
constexpr uint64_t uses = readable | writable | filtered | blended | colored | resolved | multisample;

unsigned dispatches = 0, encoding = 0, plain = 0;
void complete(const detail::MockDispatch& dispatch)
{
    if (dispatch.blit)
        return;
    ++dispatches;
    for (const auto& image : dispatch.images)
        ++(image.srgb ? encoding : plain);
}

} // namespace dm260Fixture

static void dm260(id<MTLDevice> device, char** argv)
{
    using namespace dm260Fixture;
    (void)argv;
    const auto apple = MTLCreateSystemDefaultDevice();
    unsigned formats = 0, writes = 0;
    std::vector<const tex::FormatInfo*> blurs;
    for (const auto& row : tex::format_table) {
        const auto format = MTLPixelFormat(row.metal);
        const auto ours = MTLPixelFormatGetInfoForDevice(device, format).flags;
        const auto theirs = MTLPixelFormatGetInfoForDevice(apple, format).flags;
        const auto name = "dm260 format " + std::to_string(row.metal);
        const bool xr = row.numeric == tex::Numeric::XR;
        require(!(ours & writable) || row.storage() || xr, (name + " is called writable, and no shader of ours writes it").c_str());
        if (row.numeric == tex::Numeric::Video) {
            require(!ours, (name + ": Metal's table knows a video format").c_str());
            continue;
        }
        if (!theirs || row.depth_stencil())
            continue; // 24-bit depth is of Macs without an Apple GPU; no family of ours changes depth.
        if ((ours ^ theirs) & uses)
            fprintf(stderr, "%s: uses %llx, Apple's GPU %llx\n", name.c_str(), ours & uses, theirs & uses);
        require(!((ours ^ theirs) & uses), (name + " has other uses than on Apple's GPU").c_str());
        ++formats;
        writes += !!(ours & writable);
        if ((ours & (writable | filtered)) == (writable | filtered))
            blurs.push_back(&row);
    }
    require(writes >= 40, "dm260 too few writable formats");
    // Our device as a GPU that is none of Apple's.
    const Class kind = objc_allocateClassPair(NSObject.class, "DM260WithoutApple1", 0);
    const auto method = [&](SEL selector, const char* types, id block) {
        class_addMethod(kind, selector, imp_implementationWithBlock(block), types);
    };
    method(@selector(supportsFamily:), "B@:q", ^BOOL(id, MTLGPUFamily family) {
        return family != MTLGPUFamilyApple1 && [device supportsFamily:family];
    });
    method(@selector(respondsToSelector:), "B@::", ^BOOL(id, SEL selector) { return [device respondsToSelector:selector]; });
    method(@selector(forwardingTargetForSelector:), "@@::", ^id(id, SEL) { return device; });
    const id without = [kind new];
    std::string gained;
    for (uint32_t format = 1; format < 700; ++format)
        if (!tex::metalKey(format) && MTLPixelFormatGetInfoForDevice(device, MTLPixelFormat(format)).flags !=
                                          MTLPixelFormatGetInfoForDevice(without, MTLPixelFormat(format)).flags)
            gained += " " + std::to_string(format);
    // 44 is BGRA4Unorm, of no header: Metal asks for it where it asks for the packed formats of ours.
    require(gained == " 44", ("dm260 Apple1 gives uses to formats that are none of ours:" + gained).c_str());

    require(![device supportsFamily:MTLGPUFamilyApple4] && ![device supportsFeatureSet:MTLFeatureSet(11)] &&
            [apple supportsFamily:MTLGPUFamilyApple4], "dm260 Apple4 stays NO outside Metal's format table");

    auto queue = [device newCommandQueue];
    const auto callback = symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion");
    auto blur = [[MPSImageGaussianBlur alloc] initWithDevice:device sigma:2];
    unsigned encoded = 0;
    for (const auto* row : blurs) {
        const auto name = "dm260 MPS blur of format " + std::to_string(row->metal);
        fprintf(stderr, "%s\n", name.c_str()); // An assertion of MetalPerformanceShaders ends the process: this is its format.
        auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormat(row->metal) width:64 height:64 mipmapped:NO];
        desc.storageMode = MTLStorageModePrivate;
        desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        auto from = [device newTextureWithDescriptor:desc], to = [device newTextureWithDescriptor:desc];
        require(from && to, (name + ": no texture").c_str());
        dispatches = encoding = plain = 0;
        callback(complete);
        auto commands = [queue commandBuffer];
        [blur encodeToCommandBuffer:commands sourceTexture:from destinationTexture:to];
        [commands commit];
        [commands waitUntilCompleted];
        callback(nullptr);
        require(commands.status == MTLCommandBufferStatusCompleted,
                commands.error ? commands.error.localizedDescription.UTF8String : name.c_str());
        require(dispatches, (name + ": nothing was dispatched").c_str());
        // An extended-range texture is written through its companion image of linear half floats.
        if (row->numeric == tex::Numeric::Srgb) {
            require(encoding >= 2, (name + ": the texture unit does not convert sRGB").c_str());
            ++encoded;
        } else {
            require(!encoding, (name + ": the texture unit converts a linear format").c_str());
        }
    }
    require(encoded == 4, "dm260 R8, RG8, RGBA8 and BGRA8 sRGB are blurred");
    printf("dm-260: %u formats as on Apple's GPU, %u writable, %zu blurred by MetalPerformanceShaders, %u of them sRGB\n",
           formats, writes, blurs.size(), encoded);
}
