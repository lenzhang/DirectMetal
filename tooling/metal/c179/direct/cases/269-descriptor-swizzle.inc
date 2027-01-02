/* SPDX-License-Identifier: MIT */
// DM_DEFAULT_MODES: +real

// dm-269: a texture made with MTLTextureDescriptor.swizzle is read in that order, whatever its memory is. Only a texture of
// an IOSurface was: one of the device, of a buffer or of a heap answered and read (red, green, blue, alpha). RenderBox puts
// the grey and alpha masks of an icon in RG8 textures of buffers and reads them through (red, red, red, green); in the
// stored order their alpha was 1, and the App Store's icon had its front layers all over the plate. As the system device does:
//   1. the texture answers its descriptor's swizzle, and the fragment that samples it reads those channels
//   2. a view that names no swizzle has its parent's, one that names a swizzle has just that one
//   3. so has a texture of each origin: the device, a buffer, both kinds of heap, an IOSurface

static void dm269(id<MTLDevice> device, char** argv)
{
    const auto shaders = library(device, argv[2]);
    const auto grey = MTLTextureSwizzleChannelsMake(MTLTextureSwizzleRed, MTLTextureSwizzleRed, MTLTextureSwizzleRed,
                                                    MTLTextureSwizzleGreen);
    const auto other = MTLTextureSwizzleChannelsMake(MTLTextureSwizzleAlpha, MTLTextureSwizzleOne, MTLTextureSwizzleZero,
                                                     MTLTextureSwizzleRed);
    const auto key = [](MTLTextureSwizzleChannels c) {
        return std::to_string(c.red) + std::to_string(c.green) + std::to_string(c.blue) + std::to_string(c.alpha);
    };
    auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG8Unorm width:64 height:32 mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    desc.swizzle = grey;
    MTLTextureDescriptor* tiled = [desc copy];
    tiled.storageMode = MTLStorageModePrivate;
    tiled.usage = MTLTextureUsageShaderRead;

    const auto all = [&](id<MTLDevice> each) {
        std::vector<std::pair<std::string, id<MTLTexture>>> made;
        made.emplace_back("device", [each newTextureWithDescriptor:desc]);
        made.emplace_back("device, private", [each newTextureWithDescriptor:tiled]);
        made.emplace_back("buffer", [[each newBufferWithLength:256 * 32 options:MTLResourceStorageModeShared]
            newTextureWithDescriptor:desc offset:0 bytesPerRow:256]);
        auto* room = [MTLHeapDescriptor new];
        room.size = 1 << 20;
        room.storageMode = MTLStorageModeShared;
        made.emplace_back("heap", [[each newHeapWithDescriptor:room] newTextureWithDescriptor:desc]);
        room.type = MTLHeapTypePlacement;
        made.emplace_back("placement heap", [[each newHeapWithDescriptor:room] newTextureWithDescriptor:desc offset:0]);
        IOSurfaceRef surface = IOSurfaceCreate((__bridge CFDictionaryRef)@{
            (id)kIOSurfaceWidth: @64, (id)kIOSurfaceHeight: @32, (id)kIOSurfaceBytesPerElement: @2,
            (id)kIOSurfaceBytesPerRow: @256, (id)kIOSurfacePixelFormat: @(uint32_t('2C08'))});
        made.emplace_back("IOSurface", [each newTextureWithDescriptor:desc iosurface:surface plane:0]);
        CFRelease(surface);
        return made;
    };
    const auto shape = [&](id<MTLTexture> texture) {
        auto same = [texture newTextureViewWithPixelFormat:MTLPixelFormatRG8Unorm];
        auto turned = [texture newTextureViewWithPixelFormat:MTLPixelFormatRG8Unorm textureType:MTLTextureType2D
            levels:NSMakeRange(0, 1) slices:NSMakeRange(0, 1) swizzle:other];
        return key(texture.swizzle) + " view " + key(same.swizzle) + " named " + key(turned.swizzle);
    };

    const auto made = all(device);
    if (id<MTLDevice> apple = MTLCreateSystemDefaultDevice()) {
        const auto theirs = all(apple);
        for (size_t i = 0; i < made.size(); ++i)
            require(!theirs[i].second || shape(theirs[i].second) == key(grey) + " view " + key(grey) + " named " + key(other),
                    ("dm269 the system device, " + made[i].first + ": " + shape(theirs[i].second)).c_str());
    }

    auto* targetDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:16 height:8 mipmapped:NO];
    targetDesc.storageMode = MTLStorageModeShared;
    targetDesc.usage = MTLTextureUsageRenderTarget;
    auto target = [device newTextureWithDescriptor:targetDesc];
    // SWIZ_X, Y, Z, W of A8XX_TEX_MEMOBJ_3, as the fragment's texture descriptor has them.
    const auto channels = [&](id<MTLTexture> texture) {
        auto commands = [[device newCommandQueue] commandBuffer];
        encodeRender(device, commands, shaders, target, false, false, true, texture);
        finish(commands);
        return (readStats().fragmentDescriptor[3] >> 10) & 0xfff;
    };
    desc.swizzle = MTLTextureSwizzleChannelsMake(MTLTextureSwizzleRed, MTLTextureSwizzleGreen, MTLTextureSwizzleBlue, MTLTextureSwizzleAlpha);
    auto stored = [device newTextureWithDescriptor:desc];
    desc.swizzle = grey;
    const auto expected = channels([stored newTextureViewWithPixelFormat:MTLPixelFormatRG8Unorm textureType:MTLTextureType2D
        levels:NSMakeRange(0, 1) slices:NSMakeRange(0, 1) swizzle:grey]);
    require(expected != channels(stored), "dm269 the two orders differ in the descriptor");
    for (const auto& [origin, texture] : made) {
        require(texture != nil, ("dm269 no texture: " + origin).c_str());
        const auto got = shape(texture);
        require(got == key(grey) + " view " + key(grey) + " named " + key(other), ("dm269 " + origin + ": " + got).c_str());
        require(channels(texture) == expected, ("dm269 the fragment reads other channels: " + origin).c_str());
    }

    MTLTextureDescriptor* wrong = [desc copy];
    wrong.swizzle = MTLTextureSwizzleChannelsMake(MTLTextureSwizzle(9), MTLTextureSwizzleRed, MTLTextureSwizzleRed, MTLTextureSwizzleRed);
    require([device newTextureWithDescriptor:wrong] == nil, "dm269 a channel Metal does not have is refused");
    printf("dm269 descriptor swizzle passed (%zu origins)\n", made.size());
}
