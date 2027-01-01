/* SPDX-License-Identifier: MIT */
// dm-266: a 10-bit video layer that Core Animation composes, as WindowServer does with a moving wallpaper that stands still
// (W-573). Core Animation keeps the texture as long as the layer shows the surface, and enqueues each command buffer as it
// makes it, before it samples anything: what is decoded once must serve buffers that are enqueued already.
// (Of an 8-bit surface it samples the two planes and converts them in its own shader.)

static void dm266(id<MTLDevice> device, char** argv)
{
    using namespace dm188Fixture;
    constexpr unsigned W = 256, H = 128;
    auto queue = [device newCommandQueue];
    Surface surface('x420', W, H, {{W, H, 2}, {W / 2, H / 2, 4}}, @"ITU_R_709_2");
    IOSurfaceRef shown = surface.ref;
    auto target = [device newTextureWithDescriptor:describe(MTLPixelFormatBGRA8Unorm, 512, 512)];
    CALayer *root = [CALayer layer], *video = [CALayer layer], *other = [CALayer layer];
    root.frame = CGRectMake(0, 0, 512, 512);
    video.frame = CGRectMake(0, 0, W, H);
    video.contents = (__bridge id)shown;
    other.frame = CGRectMake(300, 300, 64, 64);
    other.backgroundColor = (__bridge CGColorRef)CFBridgingRelease(CGColorCreateSRGB(1, 0, 0, 1));
    [root addSublayer:video];
    [root addSublayer:other];
    CARenderer* renderer = [CARenderer rendererWithMTLTexture:target options:@{kCARendererMetalCommandQueue: queue}];
    renderer.layer = root;
    renderer.bounds = root.bounds;
    const auto recordKernel = symbol<decltype(&piano_phase3_host_record_kernel)>("piano_phase3_host_record_kernel");
    const auto kernelDraws = symbol<decltype(&piano_phase3_host_kernel_draws)>("piano_phase3_host_kernel_draws");
    // How often `frames` compositions decode the picture. Each must sample the same decoded image.
    uint64_t image = 0;
    const auto decodes = [&](unsigned frames, void (^change)(unsigned)) {
        unsigned count = 0;
        for (unsigned i = 0; i < frames; ++i) {
            [CATransaction begin];
            [CATransaction setDisableActions:YES];
            if (change)
                change(i);
            [CATransaction commit];
            [CATransaction flush];
            recordKernel(true);
            [renderer beginFrameAtTime:CACurrentMediaTime() timeStamp:nullptr];
            [renderer addUpdateRect:root.bounds];
            [renderer render];
            [renderer endFrame];
            finish([queue commandBuffer]);
            Draws draws(64);
            draws.resize(std::min(draws.size(), kernelDraws(draws.data(), draws.size())));
            recordKernel(false);
            bool composed = false;
            for (const auto& draw : draws) {
                if (draw.sampledCount >= 2 && draw.sampled[1] == draw.sampled[0] + surface.plane(1)) {
                    ++count;
                    image = draw.target;
                } else {
                    composed |= image && std::find(draw.sampled, draw.sampled + draw.sampledCount, image) != draw.sampled + draw.sampledCount;
                }
            }
            expect(composed, "dm266 Core Animation samples the decoded picture", draws);
        }
        return count;
    };
    const auto write = [&] {
        IOSurfaceLock(shown, 0, nullptr);
        IOSurfaceUnlock(shown, 0, nullptr);
    };
    require(decodes(1, nil) == 1, "dm266 the first composition decodes");
    settle();
    require(decodes(1, nil) == 1, "dm266 and once more after the picture has stood");
    const auto before = readStats();
    require(decodes(5, nil) == 0, "dm266 a still picture is not decoded again");
    require(decodes(5, ^(unsigned i) { other.position = CGPointMake(300 + 10 * i, 320); }) == 0, "dm266 nor when another layer moves");
    require(decodes(5, ^(unsigned i) { video.position = CGPointMake(130 + 10 * i, 70); }) == 0, "dm266 nor when its own layer moves");
    require(decodes(5, ^(unsigned) { write(); }) == 5, "dm266 every new picture is decoded");
    settle();
    require(decodes(5, nil) == 1, "dm266 the last of them is kept");
    const auto after = readStats();
    require(after.liveBytes <= before.liveBytes, "dm266 a kept picture takes no more memory");
    // Core Animation keeps the texture until its renderer goes. The surface's import and the picture, 8 bytes a pixel, go with it.
    renderer.layer = nil;
    renderer = nil;
    auto left = after;
    for (unsigned i = 0; i < 100 && left.liveImports; ++i, usleep(20'000))
        left = readStats();
    require(!left.liveImports && left.liveBytes + W * H * 8 <= after.liveBytes, "dm266 the decoded picture is freed with the texture");
    std::puts("dm-266: Core Animation composes a still video layer from one decoded picture");
}
