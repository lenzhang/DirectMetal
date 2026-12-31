/* SPDX-License-Identifier: MIT */
// Reading the file behind a Metal library URL the way Apple's device does.
//
// -[_MTLDevice newLibraryWithURL:error:] (Metal, macOS 27.3) takes the URL's fileSystemRepresentation
// as a path: a URL without a scheme is a file path to it, and only a URL with no file-system
// representation is refused ("Invalid file url", MTLLibraryErrorDomain, MTLLibraryErrorFileNotFound).
// Espresso's GPU engine (-[EspressoMetalKernelsCache lazySetup]) hands exactly such URLs,
// [NSURL URLWithString:@"/System/Library/PrivateFrameworks/Espresso.framework/.../default.metallib"].
// +[NSData dataWithContentsOfURL:] sends a scheme-less URL to the URL loading system instead, which
// fails with NSURLErrorUnsupportedURL (-1002); every candidate then failed and Core ML / Vision threw
// "Failed creating a default shader library! GPU mode won't work" on the GPU path (2026-12-22).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

// System metallibs (QuartzCore's default.metallib, 188 MB on macOS 27) are universal files: a big-endian fat header
// (0xcafebabe) over one AIR slice (CPU type 0x01000017, an MTLB library) and one precompiled slice per Apple GPU
// (0x01000013, Mach-O). The AIR slice is the library; anything else is not ours to read. Returns the input when it is
// not a fat file, nil when it is one without an AIR slice or with a header that does not fit the data.
static NSData* airSliceOfMetallib(NSData* bytes)
{
    constexpr uint32_t fatMagic = 0xcafebabe, airCpuType = 0x01000017;
    const auto* base = static_cast<const uint8_t*>(bytes.bytes);
    const size_t length = bytes.length;
    auto be32 = [&](size_t at) {
        return uint32_t(base[at]) << 24 | uint32_t(base[at + 1]) << 16 | uint32_t(base[at + 2]) << 8 | uint32_t(base[at + 3]);
    };
    if (length < 8 || be32(0) != fatMagic)
        return bytes;
    const uint32_t slices = be32(4);
    if (slices == 0 || slices > (length - 8) / 20)
        return nil;
    for (uint32_t i = 0; i < slices; ++i) {
        const size_t entry = 8 + size_t(i) * 20;
        const uint32_t offset = be32(entry + 8), size = be32(entry + 12);
        if (be32(entry) != airCpuType)
            continue;
        if (size < 4 || offset > length || size > length - offset || memcmp(base + offset, "MTLB", 4) != 0)
            return nil;
        return [bytes subdataWithRange:NSMakeRange(offset, size)];
    }
    return nil;
}

static NSData* directLibraryURLBytes(NSURL* url, NSError** error)
{
    const char* path = url ? url.fileSystemRepresentation : nullptr;
    if (!path || !*path) {
        if (error)
            *error = [NSError errorWithDomain:MTLLibraryErrorDomain code:MTLLibraryErrorFileNotFound
                                     userInfo:@{NSLocalizedDescriptionKey: @"Invalid file url"}];
        return nil;
    }
    NSString* file = [NSString stringWithUTF8String:path];
    // Of a universal file only the AIR slice is read: QuartzCore's is 2.8 MB of 188.6 MB, and reading all of it held an
    // app's first accelerated drawing for 60 to 100 ms and kept 180 MiB in the app. The slice is a copy, so no library
    // stays on a mapping of a file that may change. A universal file without one is the caller's error to report.
    @autoreleasepool {
        NSData* mapped = [NSData dataWithContentsOfFile:file options:NSDataReadingMappedIfSafe error:nil];
        NSData* slice = mapped ? airSliceOfMetallib(mapped) : nil;
        if (slice && slice != mapped)
            return [NSData dataWithBytes:slice.bytes length:slice.length];
    }
    return [NSData dataWithContentsOfFile:file options:0 error:error];
}
