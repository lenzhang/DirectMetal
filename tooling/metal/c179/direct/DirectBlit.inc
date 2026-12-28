/* SPDX-License-Identifier: MIT */
#include "kernels/generate_mipmaps_spv.h"
#include "kernels/mipmap_host.hpp"
#include "kernels/tiled_mipmaps.hpp"

struct DirectMipmapParams {
    uint32_t src_w;
    uint32_t src_h;
    uint32_t dst_w;
    uint32_t dst_h;
    uint32_t src_pitch_words;
    uint32_t dst_pitch_words;
    uint32_t format;
    uint32_t reserved;
};
static_assert(sizeof(DirectMipmapParams) == 32);

struct DirectMipmapFormat {
    uint32_t code;
    uint32_t bytes;
    uint32_t pixelsPerThread;
    bool tiledGpuSupported;
    bool integer;
};

static std::optional<DirectMipmapFormat> directMipmapFormat(tex::Format format) noexcept
{
    using F = tex::Format;
    switch (format) {
    case F::r8_unorm:       return DirectMipmapFormat{1u, 1u, 4u, true, false};
    case F::a8_unorm:       return DirectMipmapFormat{1u, 1u, 4u, false, false};
    case F::rg8_unorm:      return DirectMipmapFormat{2u, 2u, 2u, true, false};
    case F::rgba8_unorm:
    case F::bgra8_unorm:    return DirectMipmapFormat{3u, 4u, 1u, true, false};
    case F::rgba8_srgb:
    case F::bgra8_srgb:     return DirectMipmapFormat{4u, 4u, 1u, true, false};
    case F::bgr10a2_unorm:
    case F::rgb10a2_unorm:  return DirectMipmapFormat{5u, 4u, 1u, true, false};
    case F::bgr10_xr:       return DirectMipmapFormat{6u, 4u, 1u, true, false};
    case F::bgra10_xr:      return DirectMipmapFormat{7u, 8u, 1u, true, false};
    case F::r16_float:      return DirectMipmapFormat{8u, 2u, 2u, true, false};
    case F::rg16_float:     return DirectMipmapFormat{9u, 4u, 1u, true, false};
    case F::rgba16_float:   return DirectMipmapFormat{10u, 8u, 1u, true, false};
    case F::r32_float:      return DirectMipmapFormat{11u, 4u, 1u, true, false};
    case F::rg32_float:     return DirectMipmapFormat{12u, 8u, 1u, true, false};
    case F::rgba32_float:   return DirectMipmapFormat{13u, 16u, 1u, true, false};
    case F::r8_srgb:        return DirectMipmapFormat{14u, 1u, 4u, false, false};
    case F::rg8_srgb:       return DirectMipmapFormat{15u, 2u, 2u, false, false};
    case F::r8_snorm:       return DirectMipmapFormat{16u, 1u, 4u, true, false};
    case F::rg8_snorm:      return DirectMipmapFormat{17u, 2u, 2u, true, false};
    case F::rgba8_snorm:    return DirectMipmapFormat{18u, 4u, 1u, true, false};
    case F::r16_unorm:      return DirectMipmapFormat{19u, 2u, 2u, true, false};
    case F::rg16_unorm:     return DirectMipmapFormat{20u, 4u, 1u, true, false};
    case F::rgba16_unorm:   return DirectMipmapFormat{21u, 8u, 1u, true, false};
    case F::r16_snorm:      return DirectMipmapFormat{22u, 2u, 2u, true, false};
    case F::rg16_snorm:     return DirectMipmapFormat{23u, 4u, 1u, true, false};
    case F::rgba16_snorm:   return DirectMipmapFormat{24u, 8u, 1u, true, false};
    case F::b5g6r5_unorm:   return DirectMipmapFormat{25u, 2u, 2u, false, false};
    case F::a1bgr5_unorm:   return DirectMipmapFormat{26u, 2u, 2u, false, false};
    case F::abgr4_unorm:    return DirectMipmapFormat{27u, 2u, 2u, false, false};
    case F::bgr5a1_unorm:   return DirectMipmapFormat{28u, 2u, 2u, false, false};
    case F::rg11b10_float:  return DirectMipmapFormat{29u, 4u, 1u, true, false};
    case F::rgb9e5_float:   return DirectMipmapFormat{30u, 4u, 1u, false, false};
    case F::bgr10_xr_srgb:  return DirectMipmapFormat{31u, 4u, 1u, false, false};
    case F::bgra10_xr_srgb: return DirectMipmapFormat{32u, 8u, 1u, false, false};
    case F::r8_uint:
    case F::r8_sint:        return DirectMipmapFormat{33u, 1u, 4u, false, true};
    case F::rg8_uint:
    case F::rg8_sint:
    case F::r16_uint:
    case F::r16_sint:       return DirectMipmapFormat{34u, 2u, 2u, false, true};
    case F::rgba8_uint:
    case F::rgba8_sint:
    case F::rg16_uint:
    case F::rg16_sint:
    case F::r32_uint:
    case F::r32_sint:
    case F::rgb10a2_uint:   return DirectMipmapFormat{35u, 4u, 1u, false, true};
    case F::rgba16_uint:
    case F::rgba16_sint:
    case F::rg32_uint:
    case F::rg32_sint:      return DirectMipmapFormat{36u, 8u, 1u, false, true};
    case F::rgba32_uint:
    case F::rgba32_sint:    return DirectMipmapFormat{37u, 16u, 1u, false, true};
    default:                return std::nullopt;
    }
}

struct DirectMipmapSkipEntry {
    MTLPixelFormat format;
    const char* reason;
    DirectMipmapSkipEntry* next;
};

static os_unfair_lock gDirectMipmapSkipLock = OS_UNFAIR_LOCK_INIT;
static DirectMipmapSkipEntry* gDirectMipmapSkipList;

static void logDirectMipmapSkippedOnce(MTLPixelFormat format, const char* reason) noexcept
{
    directCount(gDirectReach.mipmapsSkipped);
    os_unfair_lock_lock(&gDirectMipmapSkipLock);
    for (auto* item = gDirectMipmapSkipList; item; item = item->next) {
        if (item->format == format && std::strcmp(item->reason, reason) == 0) {
            os_unfair_lock_unlock(&gDirectMipmapSkipLock);
            return;
        }
    }
    auto* entry = static_cast<DirectMipmapSkipEntry*>(std::malloc(sizeof(DirectMipmapSkipEntry)));
    if (entry) {
        *entry = {format, reason, gDirectMipmapSkipList};
        gDirectMipmapSkipList = entry;
    }
    os_unfair_lock_unlock(&gDirectMipmapSkipLock);

    [[clang::no_destroy]] static os_log_t const log = os_log_create("com.unixnu.piano.direct", "blit");
    const char* name = MTLPixelFormatGetName ? MTLPixelFormatGetName(format) : nullptr;
    if (!name || (format != MTLPixelFormatInvalid && !std::strcmp(name, "MTLPixelFormatInvalid")))
        name = "Unknown";
    os_log_error(log, "generateMipmaps skipped format=%{public}lu (%{public}s) reason=%{public}s",
                 (unsigned long)format, name, reason);
    fprintf(stderr, "native-metal direct: generateMipmaps skipped format=%lu (%s) reason=%s\n",
            (unsigned long)format, name, reason);
}

static void directMipmapDownsample2D(const uint32_t* src, uint32_t* dst,
                                     uint32_t srcW, uint32_t srcH, uint32_t srcPitchWords,
                                     uint32_t dstW, uint32_t dstH, uint32_t dstPitchWords,
                                     const DirectMipmapFormat& fmt)
{
    const mipmap_host::MipmapParams params{
        srcW, srcH, dstW, dstH, srcPitchWords, dstPitchWords, fmt.code, 0u,
    };
    const uint32_t dispatchW = (dstW + fmt.pixelsPerThread - 1u) / fmt.pixelsPerThread;
    for (uint32_t y = 0; y < dstH; ++y)
        for (uint32_t x = 0; x < dispatchW; ++x)
            mipmap_host::generate_mipmaps(src, dst, params, {x, y});
}

static void directMipmapBlendSlice(const uint32_t* a, const uint32_t* b, uint32_t* out,
                                   uint32_t dstW, uint32_t dstH, uint32_t pitchWords,
                                   uint32_t code, uint32_t wz)
{
    using namespace mipmap_host;
    const uint32_t iz = 256u - wz;
    const float fz = float(wz) / 256.0f;

    if (code == FMT_R8_UNORM || code == FMT_R8_SRGB || code == FMT_R8_SNORM) {
        const uint32_t groupsX = (dstW + 3u) / 4u;
        for (uint32_t y = 0; y < dstH; ++y) {
            const uint32_t row = y * pitchWords;
            for (uint32_t gx = 0; gx < groupsX; ++gx) {
                const uint32_t wa = a[row + gx], wb = b[row + gx];
                uint32_t packed = 0u;
                for (uint32_t k = 0; k < 4u && gx * 4u + k < dstW; ++k) {
                    const uint32_t shift = k * 8u;
                    const uint32_t va = (wa >> shift) & 0xffu, vb = (wb >> shift) & 0xffu;
                    uint32_t v = 0u;
                    if (code == FMT_R8_UNORM)
                        v = (va * iz + vb * wz + 128u) >> 8u;
                    else if (code == FMT_R8_SRGB)
                        v = srgb_encode8((srgb_decode12(va) * iz + srgb_decode12(vb) * wz + 128u) >> 8u);
                    else
                        v = pack_snorm8(mix(unpack_snorm8(va), unpack_snorm8(vb), fz));
                    packed |= v << shift;
                }
                out[row + gx] = packed;
            }
        }
        return;
    }

    if (code == FMT_RG8_UNORM || code == FMT_RG8_SRGB || code == FMT_RG8_SNORM ||
        code == FMT_R16_FLOAT || code == FMT_R16_UNORM || code == FMT_R16_SNORM ||
        code == FMT_B5G6R5_UNORM || code == FMT_A1BGR5_UNORM ||
        code == FMT_ABGR4_UNORM || code == FMT_BGR5A1_UNORM) {
        const uint32_t groupsX = (dstW + 1u) / 2u;
        for (uint32_t y = 0; y < dstH; ++y) {
            const uint32_t row = y * pitchWords;
            for (uint32_t gx = 0; gx < groupsX; ++gx) {
                const uint32_t wa = a[row + gx], wb = b[row + gx];
                if (code == FMT_R16_FLOAT) {
                    out[row + gx] = pack_half2(mix(unpack_half2(wa), unpack_half2(wb), fz));
                    continue;
                }
                uint32_t packed = 0u;
                for (uint32_t k = 0; k < 2u && gx * 2u + k < dstW; ++k) {
                    const uint32_t shift = k * 16u;
                    const uint32_t ua = (wa >> shift) & 0xffffu, ub = (wb >> shift) & 0xffffu;
                    uint32_t v = 0u;
                    if (code == FMT_RG8_UNORM) {
                        const uint32_t c0 = ((ua & 0xffu) * iz + (ub & 0xffu) * wz + 128u) >> 8u;
                        const uint32_t c1 = (((ua >> 8u) & 0xffu) * iz + ((ub >> 8u) & 0xffu) * wz + 128u) >> 8u;
                        v = c0 | (c1 << 8u);
                    } else if (code == FMT_RG8_SRGB) {
                        const uint32_t c0 = srgb_encode8((srgb_decode12(ua & 0xffu) * iz + srgb_decode12(ub & 0xffu) * wz + 128u) >> 8u);
                        const uint32_t c1 = srgb_encode8((srgb_decode12((ua >> 8u) & 0xffu) * iz + srgb_decode12((ub >> 8u) & 0xffu) * wz + 128u) >> 8u);
                        v = c0 | (c1 << 8u);
                    } else if (code == FMT_RG8_SNORM) {
                        const uint32_t c0 = pack_snorm8(mix(unpack_snorm8(ua), unpack_snorm8(ub), fz));
                        const uint32_t c1 = pack_snorm8(mix(unpack_snorm8(ua >> 8u), unpack_snorm8(ub >> 8u), fz));
                        v = c0 | (c1 << 8u);
                    } else if (code == FMT_R16_UNORM) {
                        v = uint32_t(std::clamp(std::floor(mix(float(ua), float(ub), fz) + 0.5f), 0.0f, 65535.0f));
                    } else if (code == FMT_R16_SNORM) {
                        v = pack_snorm16(mix(unpack_snorm16(ua), unpack_snorm16(ub), fz));
                    } else {
                        v = pack_packed16(mix(unpack_packed16(ua, code), unpack_packed16(ub, code), fz), code);
                    }
                    packed |= v << shift;
                }
                out[row + gx] = packed;
            }
        }
        return;
    }

    for (uint32_t y = 0; y < dstH; ++y) {
        const uint32_t row = y * pitchWords;
        for (uint32_t x = 0; x < dstW; ++x) {
            if (code == FMT_RGBA8_UNORM || code == FMT_RGBA8_SRGB) {
                const uint32_t wa = a[row + x], wb = b[row + x];
                uint32_t packed = ((((wa >> 24u) & 0xffu) * iz + ((wb >> 24u) & 0xffu) * wz + 128u) >> 8u) << 24u;
                for (uint32_t ch = 0; ch < 3u; ++ch) {
                    const uint32_t shift = ch * 8u;
                    const uint32_t va = (wa >> shift) & 0xffu, vb = (wb >> shift) & 0xffu;
                    const uint32_t v = code == FMT_RGBA8_UNORM
                        ? ((va * iz + vb * wz + 128u) >> 8u)
                        : srgb_encode8((srgb_decode12(va) * iz + srgb_decode12(vb) * wz + 128u) >> 8u);
                    packed |= v << shift;
                }
                out[row + x] = packed;
            } else if (code == FMT_RGBA8_SNORM) {
                const float4 c = mix(unpack_rgba8_snorm(a[row + x]), unpack_rgba8_snorm(b[row + x]), fz);
                out[row + x] = pack_snorm8(c.r) | (pack_snorm8(c.g) << 8u) |
                               (pack_snorm8(c.b) << 16u) | (pack_snorm8(c.a) << 24u);
            } else if (code == FMT_BGR10A2_UNORM || code == FMT_BGR10_XR) {
                const float4 c = mix(unpack_bgr10a2(a[row + x]), unpack_bgr10a2(b[row + x]), fz);
                const uint32_t alpha = code == FMT_BGR10A2_UNORM ? (pack_unorm(c.a, 3.0f) << 30u) : 0u;
                out[row + x] = pack_unorm(c.r, 1023.0f) | (pack_unorm(c.g, 1023.0f) << 10u) |
                               (pack_unorm(c.b, 1023.0f) << 20u) | alpha;
            } else if (code == FMT_BGR10_XR_SRGB) {
                const float4 c = mix(unpack_bgr10_xr_srgb(a[row + x]), unpack_bgr10_xr_srgb(b[row + x]), fz);
                out[row + x] = pack_xr10(linear_to_xr_srgb(c.r)) |
                               (pack_xr10(linear_to_xr_srgb(c.g)) << 10u) |
                               (pack_xr10(linear_to_xr_srgb(c.b)) << 20u) | (3u << 30u);
            } else if (code == FMT_BGRA10_XR) {
                const uint32_t base = row + x * 2u;
                const float4 c = mix(load_bgra10_xr(a, base), load_bgra10_xr(b, base), fz);
                out[base] = (pack_unorm(c.r, 1023.0f) << 6u) | (pack_unorm(c.g, 1023.0f) << 22u);
                out[base + 1u] = (pack_unorm(c.b, 1023.0f) << 6u) | (pack_unorm(c.a, 1023.0f) << 22u);
            } else if (code == FMT_BGRA10_XR_SRGB) {
                const uint32_t base = row + x * 2u;
                const float4 c = mix(load_bgra10_xr_srgb(a, base), load_bgra10_xr_srgb(b, base), fz);
                out[base] = (pack_xr10(linear_to_xr_srgb(c.r)) << 6u) | (pack_xr10(linear_to_xr_srgb(c.g)) << 22u);
                out[base + 1u] = (pack_xr10(linear_to_xr_srgb(c.b)) << 6u) | (pack_xr10(c.a) << 22u);
            } else if (code == FMT_RG16_UNORM) {
                const float2 c = mix(unpack_rg16_unorm(a[row + x]), unpack_rg16_unorm(b[row + x]), fz);
                out[row + x] = pack_unorm(c.x, 65535.0f) | (pack_unorm(c.y, 65535.0f) << 16u);
            } else if (code == FMT_RGBA16_UNORM) {
                const uint32_t base = row + x * 2u;
                const float4 c = mix(load_rgba16_unorm(a, base), load_rgba16_unorm(b, base), fz);
                out[base] = pack_unorm(c.r, 65535.0f) | (pack_unorm(c.g, 65535.0f) << 16u);
                out[base + 1u] = pack_unorm(c.b, 65535.0f) | (pack_unorm(c.a, 65535.0f) << 16u);
            } else if (code == FMT_RG16_SNORM) {
                const float2 c = mix(unpack_rg16_snorm(a[row + x]), unpack_rg16_snorm(b[row + x]), fz);
                out[row + x] = pack_snorm16(c.x) | (pack_snorm16(c.y) << 16u);
            } else if (code == FMT_RGBA16_SNORM) {
                const uint32_t base = row + x * 2u;
                const float4 c = mix(load_rgba16_snorm(a, base), load_rgba16_snorm(b, base), fz);
                out[base] = pack_snorm16(c.r) | (pack_snorm16(c.g) << 16u);
                out[base + 1u] = pack_snorm16(c.b) | (pack_snorm16(c.a) << 16u);
            } else if (code == FMT_RG11B10_FLOAT) {
                const float4 c = mix(unpack_rg11b10(a[row + x]), unpack_rg11b10(b[row + x]), fz);
                out[row + x] = encode_fp11(c.r) | (encode_fp11(c.g) << 11u) | (encode_fp10(c.b) << 22u);
            } else if (code == FMT_RGB9E5_FLOAT) {
                out[row + x] = pack_rgb9e5(mix(unpack_rgb9e5(a[row + x]), unpack_rgb9e5(b[row + x]), fz));
            } else if (code == FMT_RG16_FLOAT) {
                out[row + x] = pack_half2(mix(unpack_half2(a[row + x]), unpack_half2(b[row + x]), fz));
            } else if (code == FMT_RGBA16_FLOAT) {
                const uint32_t base = row + x * 2u;
                const float4 c = mix(load_rgba16f(a, base), load_rgba16f(b, base), fz);
                out[base] = pack_half2(c.xy);
                out[base + 1u] = pack_half2(c.zw);
            } else if (code == FMT_R32_FLOAT) {
                out[row + x] = std::bit_cast<uint32_t>(
                    mix(std::bit_cast<float>(a[row + x]), std::bit_cast<float>(b[row + x]), fz));
            } else if (code == FMT_RG32_FLOAT) {
                const uint32_t base = row + x * 2u;
                const float2 c = mix(load_rg32f(a, base), load_rg32f(b, base), fz);
                out[base] = std::bit_cast<uint32_t>(c.x);
                out[base + 1u] = std::bit_cast<uint32_t>(c.y);
            } else if (code == FMT_RGBA32_FLOAT) {
                const uint32_t base = row + x * 4u;
                const float4 c = mix(load_rgba32f(a, base), load_rgba32f(b, base), fz);
                out[base] = std::bit_cast<uint32_t>(c.r);
                out[base + 1u] = std::bit_cast<uint32_t>(c.g);
                out[base + 2u] = std::bit_cast<uint32_t>(c.b);
                out[base + 3u] = std::bit_cast<uint32_t>(c.a);
            }
        }
    }
}

static void directMipmapDownsample3D(const uint32_t* src, uint32_t* dst,
                                     uint32_t srcW, uint32_t srcH, uint32_t srcD, uint32_t srcPitchWords,
                                     uint32_t dstW, uint32_t dstH, uint32_t dstD, uint32_t dstPitchWords,
                                     const DirectMipmapFormat& fmt)
{
    const size_t srcSliceWords = size_t(srcPitchWords) * srcH;
    const size_t dstSliceWords = size_t(dstPitchWords) * dstH;
    std::vector<uint32_t> sliceA, sliceB;
    for (uint32_t dz = 0; dz < dstD; ++dz) {
        uint32_t z0 = 0, z1 = 0, wz = 0;
        mipmap_host::axis_tap(dz, srcD, dstD, z0, z1, wz);
        uint32_t* dstSlice = dst + size_t(dz) * dstSliceWords;
        if (fmt.integer || z0 == z1 || wz == 0u) {
            const uint32_t zPick = fmt.integer ? (wz >= 128u ? z1 : z0) : z0;
            directMipmapDownsample2D(src + size_t(zPick) * srcSliceWords, dstSlice,
                                     srcW, srcH, srcPitchWords, dstW, dstH, dstPitchWords, fmt);
        } else {
            sliceA.resize(dstSliceWords);
            sliceB.resize(dstSliceWords);
            directMipmapDownsample2D(src + size_t(z0) * srcSliceWords, sliceA.data(),
                                     srcW, srcH, srcPitchWords, dstW, dstH, dstPitchWords, fmt);
            directMipmapDownsample2D(src + size_t(z1) * srcSliceWords, sliceB.data(),
                                     srcW, srcH, srcPitchWords, dstW, dstH, dstPitchWords, fmt);
            directMipmapBlendSlice(sliceA.data(), sliceB.data(), dstSlice,
                                   dstW, dstH, dstPitchWords, fmt.code, wz);
        }
    }
}

// Direct has a single process-lifetime engine. Function-local initialization
// serializes first use and retries on a compiler error. Never run driver
// destructors from process teardown while a worker may still be active.
static const native::Pipeline& directMipmapPipeline(native::Engine& engine, bool tiled)
{
    if (tiled) {
        [[clang::no_destroy]] static const auto pipeline = native::compile_tiled_mipmaps(engine);
        return pipeline;
    }
    [[clang::no_destroy]] static const auto pipeline = engine.compile(kGenerateMipmapsSpirv);
    return pipeline;
}

static tex::Transfer directRegion(NAMDirectTexture* texture, NSUInteger level, NSUInteger slice,
                                  MTLOrigin o, MTLSize s, NSUInteger pitch = 0, NSUInteger image = 0,
                                  MTLBlitOption options = MTLBlitOptionNone)
{
    if (!texture || !texture->backing)
        throw std::invalid_argument("Direct texture copy needs backed storage");
    tex::Aspect aspect;
    // PVRTC blocks are in rows in the texture and in the buffer of every copy: the option names what is done anyway.
    switch (options & ~MTLBlitOptionRowLinearPVRTC) {
    case MTLBlitOptionNone: aspect = tex::Aspect::all; break;
    case MTLBlitOptionDepthFromDepthStencil: aspect = tex::Aspect::depth; break;
    case MTLBlitOptionStencilFromDepthStencil: aspect = tex::Aspect::stencil; break;
    default: throw std::invalid_argument("unsupported Direct texture blit option");
    }
    // Only a combined texel has a part to name; Apple's device copies any other format whole. WebKit passes the option of
    // a WebGPU aspect whatever the format is, e.g. "depth-only" of depth16unorm.
    switch (texture->layout->spec().format) {
    case tex::Format::depth24_stencil8:
    case tex::Format::depth32_stencil8:
    case tex::Format::x24_stencil8: break;
    default: aspect = tex::Aspect::all;
    }
    return tex::Transfer::region(*texture->layout, u32(level), u32(slice), u32(o.x), u32(o.y), u32(o.z),
                                 u32(s.width), u32(s.height), u32(s.depth), pitch, image, aspect);
}

// The buffer side of a texture copy as a linear plane of the transfer, for the 2D engine to read or write in place. Absent when
// the engine cannot address it (a surface starts and steps on 64 bytes and holds whole rows, copy_colors) and when the buffer's
// texels are not the plane's: depth and stencil together, or one aspect of a packed texel, which keeps the other.
static std::optional<tex::Transfer> directBufferPlane(const tex::Transfer& region, const render::BufferView& view)
{
    const bool split = region.stencil.pitch != 0;
    if (split == (region.aspect == tex::Aspect::all))
        return std::nullopt;
    auto linear = region;
    auto& plane = split && region.aspect == tex::Aspect::stencil ? linear.stencil : linear.main;
    // The bytes before the region in its first 64 become the surface's first columns.
    const uint32_t texel = region.row_bytes / region.columns;
    const uint32_t skew = (view.buffer.gpu_address() + view.offset) % 64;
    const uint64_t row = uint64_t(skew) + region.row_bytes;
    const uint64_t pitch = region.rows > 1 ? region.pitch : (row + 63) & ~uint64_t(63);
    const uint64_t bytes = pitch * region.rows, stride = region.images > 1 ? region.image_pitch : 0;
    if (!plane.tiled || skew > view.offset || skew % texel || skew / texel + region.columns > piano::a830::tiler::max_extent ||
        pitch % 64 || pitch < row || pitch >> 21 /* TPL1_A2D_SRC_TEXTURE_PITCH */ || stride % 64 ||
        stride * (region.images - 1) + bytes > view.buffer.size() - (view.offset - skew))
        return std::nullopt;
    const auto& info = tex::format_info(plane.format);
    linear.x = skew / texel;
    linear.y = 0;
    plane = {.format = plane.format, .offset = view.offset, .stride = stride, .slice_bytes = bytes, .pitch = u32(pitch),
             .tiled = false, .width = (linear.x + region.columns) * info.block_width, .height = region.rows * info.block_height,
             .base = view.offset - skew};
    return linear;
}

static NSUInteger directFaceCount(id<MTLTexture> texture)
{
    return texture.arrayLength * ((texture.textureType == MTLTextureTypeCube ||
                                   texture.textureType == MTLTextureTypeCubeArray) ? 6 : 1);
}

static bool directBlitMatch(tex::Format a, tex::Format b)
{
    if (a == b) return true;
    const auto& x = tex::format_info(a);
    const auto& y = tex::format_info(b);
    return x.hw_format == y.hw_format && x.swap == y.swap && x.channels == y.channels &&
           x.block_width == y.block_width && x.block_height == y.block_height &&
           ((x.numeric == tex::Numeric::XR && y.numeric == tex::Numeric::XR) ||
            (x.numeric == tex::Numeric::Srgb && y.numeric == tex::Numeric::Unorm) ||
            (y.numeric == tex::Numeric::Srgb && x.numeric == tex::Numeric::Unorm));
}

@interface NAMDirectBlitEncoder : NAMDirectEncoder <MTLBlitCommandEncoder>
@end

@implementation NAMDirectBlitEncoder {
    std::vector<render::Blit> _operations;
}
- (void)trackBlitRows:(NAMDirectResource*)resource offset:(uint64_t)offset bytes:(uint64_t)bytes
                rows:(uint32_t)rows pitch:(uint64_t)pitch write:(bool)write
{
    if (!resource || !rows || !bytes)
        return;
    auto range = [resource directRange].region(offset, bytes, rows);
    range.stride = pitch ?: bytes;
    [self.commandBuffer trackRange:range write:write];
}
- (void)recordBlit:(const render::Blit&)op source:(id)source destination:(id)destination
{
    [self.commandBuffer holdReference:source];
    [self.commandBuffer holdReference:destination];
    // Record the actual copy spans before batching can fold them into compute.
    [self trackBlitRows:source offset:op.source.offset bytes:op.row_bytes
                   rows:op.rows pitch:op.source_pitch write:false];
    [self trackBlitRows:destination offset:op.destination.offset bytes:op.row_bytes
                   rows:op.rows pitch:op.destination_pitch write:true];
    _operations.push_back(op);
}
- (void)trackTransfer:(const tex::Transfer&)r texture:(NAMDirectTexture*)texture write:(bool)write
{
    auto track = [&](const tex::Transfer::Plane& plane) {
        if (plane.tiled) {
            // A tile permutation can touch bytes outside the logical rows.
            [self trackBlitRows:texture offset:plane.offset bytes:plane.slice_bytes
                           rows:r.images pitch:plane.stride write:write];
            if (plane.flag_bytes)
                [self trackBlitRows:texture offset:plane.flag_offset bytes:plane.flag_bytes
                               rows:r.images pitch:plane.flag_stride write:write];
            return;
        }
        const auto rowBytes = uint64_t(r.columns) * tex::format_info(plane.format).bytes * r.samples;
        for (uint32_t i = 0; i < r.images; ++i)
            [self trackBlitRows:texture offset:plane.offset + i * plane.stride bytes:rowBytes
                           rows:r.rows pitch:plane.pitch write:write];
    };
    if (!r.stencil.pitch || r.aspect != tex::Aspect::stencil)
        track(r.main);
    if (r.stencil.pitch && r.aspect != tex::Aspect::depth)
        track(r.stencil);
}
- (BOOL)encodeRows:(const tex::Transfer&)r from:(render::BufferView)src to:(render::BufferView)dst
       sourcePitch:(uint64_t)sp destinationPitch:(uint64_t)dp
      sourceStride:(uint64_t)si destinationStride:(uint64_t)di
           source:(id)source destination:(id)destination
{
    if (sp > UINT32_MAX || dp > UINT32_MAX)
        return NO;
    src.length = sp * (r.rows - 1) + r.row_bytes;
    dst.length = dp * (r.rows - 1) + r.row_bytes;
    for (uint32_t i = 0; i < r.images; ++i) {
        // The render worker orders byte-granular rows between aligned CP copies.
        [self recordBlit:render::Blit{src, dst, r.row_bytes, r.rows, u32(sp), u32(dp), 0, true}
                  source:source destination:destination];
        src.offset += si;
        dst.offset += di;
    }
    return YES;
}
- (void)transfer:(NAMDirectTexture*)texture region:(const tex::Transfer&)r
          buffer:(NAMDirectBuffer*)buffer offset:(NSUInteger)offset upload:(bool)upload
{
    verifyObject(buffer, NAMDirectBuffer.class, self.device);
    [self.commandBuffer holdReference:texture];
    [self.commandBuffer holdReference:buffer];
    if (!buffer || offset > buffer.length || r.size > buffer.length - offset)
        throw std::out_of_range("Direct buffer copy exceeds its storage");
    const auto view = [buffer viewAt:offset length:r.size];
    if (buffer->_sparse && !r.raw()) {
        // The CPU has no view of a sparse buffer, and the rows of this copy may need one: through memory that has.
        auto* between = (NAMDirectBuffer*)[self.device newBufferWithLength:r.size options:MTLResourceStorageModeShared];
        if (!between)
            throw std::bad_alloc();
        const auto rows = [&](NAMDirectBuffer* from, NSUInteger first, NAMDirectBuffer* to, NSUInteger second) {
            for (uint32_t i = 0; i < r.images; ++i) {
                const uint64_t at = i * r.image_pitch, bytes = (r.rows - 1) * r.pitch + r.row_bytes;
                [self recordBlit:render::Blit{[from viewAt:first + at length:bytes], [to viewAt:second + at length:bytes],
                                             r.row_bytes, r.rows, u32(r.pitch), u32(r.pitch), 0, true}
                          source:from destination:to];
            }
        };
        if (upload)
            rows(buffer, offset, between, 0);
        [self transfer:texture region:r buffer:between offset:0 upload:upload];
        if (!upload)
            rows(between, 0, buffer, offset);
        return;
    }
    const render::BufferView plane{render::unwrap(texture->backing.get()), r.main.offset};
    if (r.raw() && [self encodeRows:r from:(upload ? view : plane) to:(upload ? plane : view)
                        sourcePitch:(upload ? r.pitch : r.main.pitch) destinationPitch:(upload ? r.main.pitch : r.pitch)
                       sourceStride:(upload ? r.image_pitch : r.main.stride)
                  destinationStride:(upload ? r.main.stride : r.image_pitch)
                             source:(upload ? (id)buffer : texture) destination:(upload ? (id)texture : buffer)])
        return;
    [self trackTransfer:r texture:texture write:upload];
    for (uint32_t i = 0; i < r.images; ++i)
        [self trackBlitRows:buffer offset:offset + i * r.image_pitch bytes:r.row_bytes
                       rows:r.rows pitch:r.pitch write:!upload];
    // Record a value copy before subsequent encoder tasks can drain _operations.
    const auto transfer = r;
    const auto linear = directBufferPlane(r, view);
    const bool compressed = r.main.flag_bytes || r.stencil.flag_bytes;
    // The engine joins a run of uploads whose staging is this small into one stream (OpenUpload::max_upload_bytes).
    const bool joins = upload && ((uint64_t(r.row_bytes) + 63) & ~uint64_t(63)) * r.rows * r.images <= 1024;
    [self.commandBuffer recordEncoderTask:^{
        auto& engine = render::unwrap(gDirectDeviceState->backend->render);
        // Texels the CPU cannot move yet (coded, or queued work still writes either side) go in the queue, once, straight
        // between the two memories: no wait for that work and no staging copy.
        if (linear && (engine.write_pending(view.buffer) ||
                       (!joins && (compressed || engine.write_pending(plane.buffer))))) {
            if (upload)
                engine.copy_texture(*linear, view.buffer, transfer, plane.buffer);
            else
                engine.copy_texture(transfer, plane.buffer, *linear, view.buffer);
            return;
        }
        estats::CpuCopyScope copy(upload ? estats::CpuCopy::blit_upload : estats::CpuCopy::blit_readback, transfer.size);
        // The CPU reads (upload) or writes (readback) the buffer: only the jobs that write it,
        // or that use it at all, have to retire first. The texture side orders itself.
        if (upload)
            engine.drain_if_written(view.buffer);
        else
            engine.drain_if_used(view.buffer);
        engine.transfer_texture(transfer, plane.buffer, view.buffer.contents().data() + view.offset, upload);
    } afterCompute:nullptr uploads:nullptr blits:&_operations pipelined:YES];
}
- (void)resetCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range
{
    try {
        auto* icb = directICB(self.device, buffer);
        [self.commandBuffer holdReference:icb];
        if (self.ended || !directICBRange(range, icb.size))
            throw std::out_of_range("invalid Direct indirect reset range");
        [self.commandBuffer recordEncoderTask:^{
            auto retired = std::make_unique<std::vector<DirectICBResources>>();
            [icb resetRange:range retired:*retired];
            directICBReleaseAsync(std::move(retired));
        } afterCompute:nullptr uploads:nullptr blits:&_operations];
    } catch (const std::exception& error) {
        [self fail:@(error.what())];
    }
}
- (void)copyIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)source sourceRange:(NSRange)range
                      destination:(id<MTLIndirectCommandBuffer>)destination destinationIndex:(NSUInteger)index
{
    try {
        auto* src = directICB(self.device, source);
        auto* dst = directICB(self.device, destination);
        [self.commandBuffer holdReference:src];
        [self.commandBuffer holdReference:dst];
        if (self.ended || src.compute != dst.compute || !directICBRange(range, src.size) ||
            !directICBRange(NSMakeRange(index, range.length), dst.size))
            throw std::invalid_argument("invalid Direct indirect command copy");
        [self.commandBuffer recordEncoderTask:^{
            // Snapshot owners as well as values, including overlapping self-copies.
            auto entries = std::make_unique<std::vector<DirectICBEntry>>([src snapshot:range]);
            [dst replaceAt:index entries:*entries];
            directICBReleaseAsync(std::move(entries));
        } afterCompute:nullptr uploads:nullptr blits:&_operations];
    } catch (const std::exception& error) {
        [self fail:@(error.what())];
    }
}
- (void)optimizeIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range
{
    // A performance hint. CPU records already have constant-time indexing.
    try {
        auto* icb = directICB(self.device, buffer);
        [self.commandBuffer holdReference:icb];
        if (self.ended || !directICBRange(range, icb.size))
            throw std::out_of_range("invalid Direct indirect optimization range");
    } catch (const std::exception& error) {
        [self fail:@(error.what())];
    }
}
- (void)copyFromBuffer:(id<MTLBuffer>)source sourceOffset:(NSUInteger)srcOffset
              toBuffer:(id<MTLBuffer>)destination destinationOffset:(NSUInteger)dstOffset size:(NSUInteger)size
{
    if (_recordId)
        directRecordOp(_recordId, "cbb", {directRecObject(source), directRecValue(srcOffset), directRecObject(destination), directRecValue(dstOffset), directRecValue(size)});
    try {
        verifyObject((NAMDirectObject*)source, [NAMDirectBuffer class], self.device);
        verifyObject((NAMDirectObject*)destination, [NAMDirectBuffer class], self.device);
        if (!source || !destination || srcOffset > source.length || size > source.length - srcOffset ||
            dstOffset > destination.length || size > destination.length - dstOffset)
            throw std::invalid_argument("invalid Direct buffer copy range");
        if (size)   // to the byte, as Apple's device copies: whole aligned words stay on the CP
            [self recordBlit:render::Blit{[(NAMDirectBuffer*)source viewAt:srcOffset length:size],
                                         [(NAMDirectBuffer*)destination viewAt:dstOffset length:size], u32(size), 1, 0, 0, 0, true}
                      source:source destination:destination];
    } catch (const std::exception& error) {
        [self fail:@(error.what())];
    }
}
- (void)fillOnCPU:(NAMDirectBuffer*)dst range:(NSRange)range pattern:(uint32_t)pattern
{
    if (dst->_sparse) {
        // No CPU view: the GPU copies the pattern there.
        auto* filled = (NAMDirectBuffer*)[self.device newBufferWithLength:range.length options:MTLResourceStorageModeShared];
        if (!filled)
            throw std::bad_alloc();
        if (range.length) {
            piano::a830::fill_mapped(filled.contents, pattern, range.length);
            [self recordBlit:render::Blit{[filled viewAt:0 length:range.length], [dst viewAt:range.location length:range.length],
                                         u32(range.length), 1, 0, 0, 0, true} source:filled destination:dst];
        }
        return;
    }
    [self.commandBuffer holdReference:dst];
    [self.commandBuffer trackRange:[dst directRange].region(range.location, range.length) write:true];
    const auto view = [dst viewAt:range.location length:range.length];
    // This task writes on the CPU while earlier draws can still read the range from the GPU's
    // index or vertex path. Like every CPU task it runs only after the worker drained the
    // pending render work (runTasksFrom, DirectDrainWhy::task; dm-125).
    [self.commandBuffer recordEncoderTask:^{
        piano::a830::fill_mapped(view.buffer.contents().data() + view.offset, pattern, view.length);
    } afterCompute:nullptr uploads:nullptr blits:&_operations];
}
- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range value:(uint8_t)value
{
    if (_recordId)
        directRecordOp(_recordId, "fill", {directRecObject(buffer), directRecValue(range.location), directRecValue(range.length)});
    try {
        if (self.ended)
            throw std::runtime_error("Direct blit encoder already ended");
        verifyObject((NAMDirectObject*)buffer, [NAMDirectBuffer class], self.device);
        if (!buffer || range.location > buffer.length || range.length > buffer.length - range.location)
            throw std::invalid_argument("invalid Direct buffer fill range");
        // The CP writes whole words. Dawn fills one byte of a one-byte buffer in the encoder that takes a timestamp.
        if ((range.location | range.length) % 4)
            [self fillOnCPU:(NAMDirectBuffer*)buffer range:range pattern:value * 0x01010101u];
        else if (range.length)
            [self recordBlit:render::Blit{{}, [(NAMDirectBuffer*)buffer viewAt:range.location length:range.length],
                                         u32(range.length), 1, 0, 0, value} source:nil destination:buffer];
    } catch (const std::exception& error) {
        [self fail:@(error.what())];
    }
}
- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range pattern4:(uint32_t)pattern
{
    const uint8_t b0 = uint8_t(pattern & 0xffu);
    if (pattern == (uint32_t(b0) * 0x01010101u)) {
        [self fillBuffer:buffer range:range value:b0];
        return;
    }
    try {
        if (self.ended)
            throw std::runtime_error("Direct blit encoder already ended");
        verifyObject((NAMDirectObject*)buffer, [NAMDirectBuffer class], self.device);
        if (!buffer || (range.location | range.length) % 4 || range.location > buffer.length ||
            range.length > buffer.length - range.location)
            throw std::invalid_argument("invalid Direct buffer pattern4 fill range");
        if (range.length)
            [self fillOnCPU:(NAMDirectBuffer*)buffer range:range pattern:pattern];
    } catch (const std::exception& error) {
        [self fail:@(error.what())];
    }
}
- (void)copyFromTexture:(id<MTLTexture>)source sourceSlice:(NSUInteger)srcSlice sourceLevel:(NSUInteger)srcLevel
           sourceOrigin:(MTLOrigin)origin sourceSize:(MTLSize)size toTexture:(id<MTLTexture>)destination
       destinationSlice:(NSUInteger)dstSlice destinationLevel:(NSUInteger)dstLevel destinationOrigin:(MTLOrigin)dstOrigin
                options:(MTLBlitOption)options
{
    if (options == MTLBlitOptionNone) {
        [self copyFromTexture:source sourceSlice:srcSlice sourceLevel:srcLevel sourceOrigin:origin sourceSize:size
                    toTexture:destination destinationSlice:dstSlice destinationLevel:dstLevel destinationOrigin:dstOrigin];
        return;
    }
    [self unsupported:_cmd];
}
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture
{
    if (texture && (![texture isKindOfClass:NAMDirectTexture.class] || texture.device != self.device)) {
        [self fail:@"foreign Direct blit texture"];
        return;
    }
    [self.commandBuffer holdReference:texture];
}
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level
{
    (void)slice;
    (void)level;
    [self optimizeContentsForGPUAccess:texture];
}
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture
{
    [self optimizeContentsForGPUAccess:texture];
}
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level
{
    (void)slice;
    (void)level;
    [self optimizeContentsForGPUAccess:texture];
}
- (void)barrierAfterQueueStages:(MTLStages)afterStages beforeStages:(MTLStages)beforeStages
{
    (void)afterStages;
    (void)beforeStages;
}
- (void)copyFromTexture:(id<MTLTexture>)source sourceSlice:(NSUInteger)srcSlice sourceLevel:(NSUInteger)srcLevel
           sourceOrigin:(MTLOrigin)origin sourceSize:(MTLSize)size toTexture:(id<MTLTexture>)destination
       destinationSlice:(NSUInteger)dstSlice destinationLevel:(NSUInteger)dstLevel destinationOrigin:(MTLOrigin)dstOrigin
{
    if (_recordId)
        directRecordOp(_recordId, "ctt", {directRecObject(source), directRecObject(destination), directRecValue(size.width), directRecValue(size.height)});
    try {
        verifyObject((NAMDirectObject*)source, [NAMDirectTexture class], self.device);
        verifyObject((NAMDirectObject*)destination, [NAMDirectTexture class], self.device);
        [self.commandBuffer holdReference:source];
        [self.commandBuffer holdReference:destination];
        if (source.pixelFormat == MTLPixelFormatA8Unorm && (!size.width || !size.height))
            return;
        // A two-plane format copies both planes; the buffer copies below address plane 0 only, as on Apple's device.
        const auto codec = directCodec((NAMDirectTexture*)source);
        if (codec && codec->planes == 2 && source.pixelFormat == destination.pixelFormat) {
            auto* a = (NAMDirectTexture*)source;
            auto* b = (NAMDirectTexture*)destination;
            // Bounds: a chroma sample, or a packed word, that the region only partly covers belongs to it.
            const auto column = [&](unsigned plane, NSUInteger x, NSUInteger up) {
                if (plane)
                    x = (x + (up << codec->shift_x) - up) >> codec->shift_x << (codec->kind == PIANO_VIDEO_PACKED);
                return codec->kind == PIANO_VIDEO_PACKED ? (x + 2 * up) / 3 : x;
            };
            const auto row = [&](unsigned plane, NSUInteger y, NSUInteger up) {
                return plane ? (y + (up << codec->shift_y) - up) >> codec->shift_y : y;
            };
            for (unsigned plane = 0; plane < 2; ++plane) {
                const NSUInteger x = column(plane, origin.x, 0), y = row(plane, origin.y, 0);
                [self copyFromTexture:directRawPlane(a, *codec, plane, srcLevel, srcSlice) sourceSlice:0 sourceLevel:0
                         sourceOrigin:MTLOriginMake(x, y, origin.z)
                           sourceSize:MTLSizeMake(column(plane, origin.x + size.width, 1) - x,
                                                  row(plane, origin.y + size.height, 1) - y, size.depth)
                            toTexture:directRawPlane(b, *codec, plane, dstLevel, dstSlice) destinationSlice:0 destinationLevel:0
                    destinationOrigin:MTLOriginMake(column(plane, dstOrigin.x, 0), row(plane, dstOrigin.y, 0), dstOrigin.z)];
            }
            return;
        }
        const auto from = directRegion((NAMDirectTexture*)source, srcLevel, srcSlice, origin, size);
        const auto to = directRegion((NAMDirectTexture*)destination, dstLevel, dstSlice, dstOrigin, size);
        if (from.samples != to.samples || !directBlitMatch(from.main.format, to.main.format))
            throw std::invalid_argument("Direct blit requires matching texture pixel formats");
        const render::BufferView src{render::unwrap(((NAMDirectTexture*)source)->backing.get()), from.main.offset};
        const render::BufferView dst{render::unwrap(((NAMDirectTexture*)destination)->backing.get()), to.main.offset};
        if (from.raw() && to.raw() && [self encodeRows:from from:src to:dst
                                    sourcePitch:from.main.pitch destinationPitch:to.main.pitch
                                   sourceStride:from.main.stride destinationStride:to.main.stride
                                          source:source destination:destination])
            return;
        [self trackTransfer:from texture:(NAMDirectTexture*)source write:false];
        [self trackTransfer:to texture:(NAMDirectTexture*)destination write:true];
        // The 2D engine copies the planes in the queue, after this buffer's earlier work: no queue drain.
        [self.commandBuffer recordEncoderTask:^{
            estats::CpuCopyScope copy(estats::CpuCopy::texture_copy, from.size);
            render::unwrap(gDirectDeviceState->backend->render).copy_texture(from, src.buffer, to, dst.buffer);
        } afterCompute:nullptr uploads:nullptr blits:&_operations pipelined:YES];
    } catch (const std::exception& error) {
        [self fail:@(error.what())];
    }
}
- (void)copyFromTexture:(id<MTLTexture>)source toTexture:(id<MTLTexture>)destination
{
    if (!source || !destination || ![source isKindOfClass:NAMDirectTexture.class] ||
        ![destination isKindOfClass:NAMDirectTexture.class] || source.device != self.device ||
        destination.device != self.device || source.width != destination.width ||
        source.height != destination.height ||
        source.depth != destination.depth || directFaceCount(source) != directFaceCount(destination) ||
        source.mipmapLevelCount != destination.mipmapLevelCount) {
        [self fail:@"Direct whole-texture blit requires matching dimensions"];
        return;
    }
    [self copyFromTexture:source sourceSlice:0 sourceLevel:0 toTexture:destination destinationSlice:0
         destinationLevel:0 sliceCount:directFaceCount(source) levelCount:source.mipmapLevelCount];
}
- (void)copyFromTexture:(id<MTLTexture>)source sourceSlice:(NSUInteger)srcSlice sourceLevel:(NSUInteger)srcLevel
              toTexture:(id<MTLTexture>)destination destinationSlice:(NSUInteger)dstSlice
       destinationLevel:(NSUInteger)dstLevel sliceCount:(NSUInteger)slices levelCount:(NSUInteger)levels
{
    if (srcSlice > directFaceCount(source) ||
        slices > directFaceCount(source) - srcSlice || dstSlice > directFaceCount(destination) ||
        slices > directFaceCount(destination) - dstSlice || srcLevel > source.mipmapLevelCount ||
        levels > source.mipmapLevelCount - srcLevel || dstLevel > destination.mipmapLevelCount ||
        levels > destination.mipmapLevelCount - dstLevel) {
        [self fail:@"Direct texture copy exceeds mip or slice range"];
        return;
    }
    const auto zero = MTLOriginMake(0, 0, 0);
    for (NSUInteger slice = 0; slice < slices; ++slice)
        for (NSUInteger level = 0; level < levels; ++level) {
            const auto mip = srcLevel + level;
            auto extent = [mip](NSUInteger n) { return std::max(NSUInteger(1), n >> mip); };
            [self copyFromTexture:source sourceSlice:srcSlice + slice sourceLevel:mip sourceOrigin:zero
                        sourceSize:MTLSizeMake(extent(source.width), extent(source.height), extent(source.depth))
                         toTexture:destination destinationSlice:dstSlice + slice destinationLevel:dstLevel + level
                 destinationOrigin:zero];
        }
}
- (void)copyFromTexture:(id<MTLTexture>)source sourceSlice:(NSUInteger)slice sourceLevel:(NSUInteger)level
           sourceOrigin:(MTLOrigin)origin sourceSize:(MTLSize)size toBuffer:(id<MTLBuffer>)destination
      destinationOffset:(NSUInteger)offset destinationBytesPerRow:(NSUInteger)pitch destinationBytesPerImage:(NSUInteger)image
{
    [self copyFromTexture:source sourceSlice:slice sourceLevel:level sourceOrigin:origin sourceSize:size
                 toBuffer:destination destinationOffset:offset destinationBytesPerRow:pitch
   destinationBytesPerImage:image options:MTLBlitOptionNone];
}
- (void)copyFromBuffer:(id<MTLBuffer>)source sourceOffset:(NSUInteger)offset sourceBytesPerRow:(NSUInteger)pitch
   sourceBytesPerImage:(NSUInteger)image sourceSize:(MTLSize)size toTexture:(id<MTLTexture>)destination
     destinationSlice:(NSUInteger)slice destinationLevel:(NSUInteger)level destinationOrigin:(MTLOrigin)origin
{
    [self copyFromBuffer:source sourceOffset:offset sourceBytesPerRow:pitch sourceBytesPerImage:image sourceSize:size
               toTexture:destination destinationSlice:slice destinationLevel:level destinationOrigin:origin
                 options:MTLBlitOptionNone];
}
- (void)copyFromTexture:(id<MTLTexture>)source sourceSlice:(NSUInteger)slice sourceLevel:(NSUInteger)level
           sourceOrigin:(MTLOrigin)origin sourceSize:(MTLSize)size toBuffer:(id<MTLBuffer>)destination
      destinationOffset:(NSUInteger)offset destinationBytesPerRow:(NSUInteger)pitch destinationBytesPerImage:(NSUInteger)image
                options:(MTLBlitOption)options
{
    if (_recordId)
        directRecordOp(_recordId, "ctb", {directRecObject(source), directRecObject(destination), directRecValue(offset), directRecValue(pitch), directRecValue(size.width),
                                          directRecValue(size.height)});
    try {
        auto t = (NAMDirectTexture*)source;
        verifyObject(t, NAMDirectTexture.class, self.device);
        if (t.pixelFormat == MTLPixelFormatA8Unorm && (!size.width || !size.height))
            return;
        auto r = directRegion(t, level, slice, origin, size, pitch, image, options);
        [self transfer:t region:r buffer:(NAMDirectBuffer*)destination offset:offset upload:false];
    } catch (const std::exception& error) {
        [self fail:@(error.what())];
    }
}
- (void)copyFromBuffer:(id<MTLBuffer>)source sourceOffset:(NSUInteger)offset sourceBytesPerRow:(NSUInteger)pitch
   sourceBytesPerImage:(NSUInteger)image sourceSize:(MTLSize)size toTexture:(id<MTLTexture>)destination
     destinationSlice:(NSUInteger)slice destinationLevel:(NSUInteger)level destinationOrigin:(MTLOrigin)origin
               options:(MTLBlitOption)options
{
    if (_recordId)
        directRecordOp(_recordId, "cbt", {directRecObject(source), directRecObject(destination), directRecValue(offset), directRecValue(pitch), directRecValue(size.width),
                                          directRecValue(size.height)});
    try {
        auto t = (NAMDirectTexture*)destination;
        verifyObject(t, NAMDirectTexture.class, self.device);
        if (t.pixelFormat == MTLPixelFormatA8Unorm && (!size.width || !size.height))
            return;
        auto r = directRegion(t, level, slice, origin, size, pitch, image, options);
        [self transfer:t region:r buffer:(NAMDirectBuffer*)source offset:offset upload:true];
    } catch (const std::exception& error) {
        [self fail:@(error.what())];
    }
}
- (void)generateMipmapsForTexture:(id<MTLTexture>)texture
{
    if (_recordId)
        directRecordOp(_recordId, "mips", {directRecObject(texture)});
    if (self.ended) {
        [self fail:@"Direct blit encoder already ended"];
        return;
    }
    try {
        verifyObject((NAMDirectObject*)texture, [NAMDirectTexture class], self.device);
        auto* tex = (NAMDirectTexture*)texture;
        if (!tex)
            return;
        if (!tex->layout) {
            logDirectMipmapSkippedOnce(tex.pixelFormat, "no-layout");
            return;
        }
        const auto& layout = *tex->layout;
        const auto levels = layout.mips().size();
        if (levels <= 1)
            return;
        if (!tex->backing) {
            logDirectMipmapSkippedOnce(tex.pixelFormat, "unbacked");
            return;
        }
        if (layout.spec().samples != 1) {
            logDirectMipmapSkippedOnce(tex.pixelFormat, "multisampled");
            return;
        }
        const auto type = layout.spec().type;
        const bool is3D = type == tex::TextureType::d3;
        const bool isSliceType = type == tex::TextureType::d1 || type == tex::TextureType::d1_array ||
                                 type == tex::TextureType::d2 || type == tex::TextureType::d2_array ||
                                 type == tex::TextureType::cube || type == tex::TextureType::cube_array;
        if (!is3D && !isSliceType) {
            logDirectMipmapSkippedOnce(tex.pixelFormat, "texture-type");
            return;
        }
        const auto fmt = directMipmapFormat(layout.spec().format);
        if (!fmt) {
            // Never fail the command buffer on depth/stencil, compressed, or
            // non-color formats: leave lower mip levels untouched and log once.
            logDirectMipmapSkippedOnce(tex.pixelFormat, "non-color-or-compressed");
            return;
        }
        const auto slices = layout.spec().layers;
        const bool tiled = layout.mips().front().mode != tex::LayoutMode::linear;
        bool gpuAligned = true;
        for (NSUInteger level = 0; level < levels; ++level) {
            const auto& mip = layout.mips()[level];
            if (!mip.width || !mip.height || !mip.depth || !mip.slice_bytes) {
                logDirectMipmapSkippedOnce(tex.pixelFormat, "empty-mip");
                return;
            }
            const auto surface = [tex renderSurface:level slice:0];
            if ((surface.memory.offset | surface.row_pitch | surface.layer_stride | mip.slice_bytes) % 4)
                gpuAligned = false;
        }

        const bool useGpuTiled = tiled && !is3D && fmt->tiledGpuSupported && gpuAligned &&
                                 (type == tex::TextureType::d2 || type == tex::TextureType::d2_array);
        const bool useGpuLinear = !tiled && !is3D && gpuAligned;

        if (!useGpuTiled && !useGpuLinear) {
            // CPU fallback for 3D volumes, tiled/UBWC integer or non-writable
            // formats, and unaligned linear mip pitches.
            auto pitchFor = [&](uint32_t w) -> uint64_t {
                return (uint64_t(w) * fmt->bytes + 3u) & ~uint64_t(3u);
            };
            std::vector<std::vector<tex::Transfer>> transfers(slices);
            for (uint32_t slice = 0; slice < slices; ++slice) {
                transfers[slice].reserve(levels);
                for (uint32_t level = 0; level < levels; ++level) {
                    const auto& mip = layout.mips()[level];
                    const uint64_t pitch = pitchFor(mip.width);
                    const uint64_t image = pitch * mip.height;
                    auto r = tex::Transfer::region(layout, level, slice, 0, 0, 0,
                                                   mip.width, mip.height, mip.depth, pitch, image);
                    [self trackTransfer:r texture:tex write:(level > 0)];
                    transfers[slice].push_back(r);
                }
            }
            [self.commandBuffer holdReference:tex];
            [self.commandBuffer retainResource:tex usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            const auto formatInfo = *fmt;
            auto backingHandle = tex->backing;
            auto layoutCopy = layout;
            auto transferList = std::make_shared<std::vector<std::vector<tex::Transfer>>>(std::move(transfers));
            [self.commandBuffer recordEncoderTask:^{
                auto& renderer = render::unwrap(gDirectDeviceState->backend->render);
                const auto& bo = render::unwrap(backingHandle.get());
                for (uint32_t slice = 0; slice < slices; ++slice) {
                    const auto& sliceTransfers = (*transferList)[slice];
                    const auto& m0 = layoutCopy.mips()[0];
                    const uint32_t p0 = uint32_t(sliceTransfers[0].pitch / 4u);
                    std::vector<uint32_t> src(size_t(p0) * m0.height * m0.depth, 0u);
                    {
                        estats::CpuCopyScope copy(estats::CpuCopy::mipmap, sliceTransfers[0].size);
                        renderer.transfer_texture(sliceTransfers[0], bo, src.data(), false);
                    }
                    uint32_t prevW = m0.width, prevH = m0.height, prevD = m0.depth, prevPitch = p0;
                    for (uint32_t level = 1; level < levels; ++level) {
                        const auto& m = layoutCopy.mips()[level];
                        const uint32_t p = uint32_t(sliceTransfers[level].pitch / 4u);
                        std::vector<uint32_t> dst(size_t(p) * m.height * m.depth, 0u);
                        if (is3D)
                            directMipmapDownsample3D(src.data(), dst.data(), prevW, prevH, prevD, prevPitch,
                                                     m.width, m.height, m.depth, p, formatInfo);
                        else
                            directMipmapDownsample2D(src.data(), dst.data(), prevW, prevH, prevPitch,
                                                     m.width, m.height, p, formatInfo);
                        {
                            estats::CpuCopyScope copy(estats::CpuCopy::mipmap, sliceTransfers[level].size);
                            renderer.transfer_texture(sliceTransfers[level], bo, dst.data(), true);
                        }
                        src = std::move(dst);
                        prevW = m.width;
                        prevH = m.height;
                        prevD = m.depth;
                        prevPitch = p;
                    }
                }
            } afterCompute:nullptr uploads:nullptr blits:&_operations];
            return;
        }

        auto& engine = *gDirectDeviceState->backend->compute;
        const auto& pipeline = directMipmapPipeline(engine, useGpuTiled);
        const auto backing = tex.heap ? directHeapView(tex.heap, tex->backing)
                                      : render::unwrap(tex->backing.get()).compute_binding(engine);
        native::Engine::Batch batch;
        if (useGpuTiled) {
            batch = native::tiled_mipmaps(engine, pipeline, layout, backing);
        } else {
            // Linear color layouts have pitches aligned to at least 64 bytes.
            // Each invocation owns a complete word even at a narrow row end.
            batch.dispatches.reserve((levels - 1) * slices);
            for (NSUInteger level = 1; level < levels; ++level) {
                const auto& srcMip = layout.mips()[level - 1];
                const auto& dstMip = layout.mips()[level];
                const DirectMipmapParams params{
                    srcMip.width, srcMip.height, dstMip.width, dstMip.height,
                    srcMip.row_pitch / 4, dstMip.row_pitch / 4, fmt->code, 0u,
                };
                // params is on our stack and the engine slice is driver memory: both ordinary.
                const auto inlineParams = engine.copy_inline_ordinary(std::as_bytes(std::span(&params, 1)));
                const uint32_t dispatchW = (dstMip.width + fmt->pixelsPerThread - 1u) / fmt->pixelsPerThread;
                const native::Size groups{(dispatchW + 7u) / 8u, (dstMip.height + 7u) / 8u, 1u};
                for (NSUInteger slice = 0; slice < slices; ++slice) {
                    const auto srcSurface = [tex renderSurface:level - 1 slice:slice];
                    const auto dstSurface = [tex renderSurface:level slice:slice];
                    native::Engine::Batch::Dispatch dispatch;
                    dispatch.pipeline = pipeline;
                    dispatch.groups = groups;
                    dispatch.barrier_before = (level > 1 && slice == 0);
                    dispatch.bindings = {
                        {0, backing, size_t(srcSurface.memory.offset), size_t(srcMip.slice_bytes)},
                        {1, backing, size_t(dstSurface.memory.offset), size_t(dstMip.slice_bytes)},
                        {2, {}, 0, sizeof(params), {}, inlineParams},
                    };
                    batch.dispatches.push_back(std::move(dispatch));
                }
            }
        }
        [self.commandBuffer retainResource:tex usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        auto work = std::make_shared<native::Engine::Batch>(std::move(batch));
        [self.commandBuffer recordEncoderTask:^{
            DirectComputeWindow window;
            try {
                window.issue(*work);
                window.drain();
            } catch (...) {
                window.checkLoss();
                throw;
            }
        } afterCompute:nullptr uploads:nullptr blits:&_operations];
    } catch (const std::exception& error) {
        [self fail:@(error.what())];
    }
}
- (void)synchronizeResource:(id<MTLResource>)resource
{
    // Command-buffer retirement invalidates writes to imported CPU pages.
    if (!resource || resource.device != self.device)
        [self fail:@"foreign Direct resource synchronization"];
    else
        [self.commandBuffer holdReference:resource];
}
- (void)synchronizeTexture:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level
{
    if (slice >= directFaceCount(texture) || level >= texture.mipmapLevelCount)
        [self fail:@"invalid Direct texture synchronization"];
    else
        [self synchronizeResource:texture];
}
// Resolves in command order: the task runs after every earlier pass of the queue published its
// samples (a sampled pass publishes after its work retired), then writes the packed 64-bit
// values on the CPU into a Shared or Private destination. A range or destination outside its
// bounds is skipped and counted, as the Apple driver skips an invalid sample index.
- (void)resolveCounters:(id<MTLCounterSampleBuffer>)sampleBuffer inRange:(NSRange)range
      destinationBuffer:(id<MTLBuffer>)destination destinationOffset:(NSUInteger)offset
{
    try {
        if (self.ended)
            throw std::runtime_error("Direct blit encoder already ended");
        verifyObject((NAMDirectObject*)destination, [NAMDirectBuffer class], self.device);
        // No sample buffer: nothing is read or written, so the call is a counted skip (dm-41).
        if (!sampleBuffer) {
            piano::direct::record_failure(piano::direct::FailureReason::counter_range_invalid,
                                          "op=resolveCounters cause=nil_sample_buffer");
            return;
        }
        if (![(id)sampleBuffer isKindOfClass:NAMDirectSamples.class] || sampleBuffer.device != self.device)
            throw std::invalid_argument("foreign Direct counter sample buffer");
        auto* samples = (NAMDirectSamples*)sampleBuffer;
        auto* dst = (NAMDirectBuffer*)destination;
        const NSUInteger length = dst.length;
        if (!dst || !directCounterRange(range, samples.sampleCount) || offset > length ||
            range.length > (length - offset) / sizeof(MTLCounterResultTimestamp)) {
            piano::direct::record_failure(piano::direct::FailureReason::counter_range_invalid,
                                          "op=resolveCounters cause=range_out_of_bounds");
            return;
        }
        if (!range.length)
            return;
        const auto bytes = range.length * sizeof(MTLCounterResultTimestamp);
        [self.commandBuffer holdReference:samples];
        [self.commandBuffer holdReference:dst];
        [self.commandBuffer trackRange:[dst directRange].region(offset, bytes) write:true];
        const auto view = [dst viewAt:offset length:bytes];
        [self.commandBuffer recordEncoderTask:^{
            // This operation writes on the CPU. Earlier GPU work can still use the destination.
            render::unwrap(gDirectDeviceState->backend->render).drain();
            NSData* values = resolveSamples(samples, range);
            if (!values || values.length != bytes)
                throw std::runtime_error("Direct counter resolve failed");
            directStoreWords(view, values.bytes, bytes);
        } afterCompute:nullptr uploads:nullptr blits:&_operations];
    } catch (const std::exception& error) {
        [self fail:@(error.what())];
    }
}
- (void)updateFence:(id<MTLFence>)fence { [self recordUpdateFence:fence]; }
- (void)waitForFence:(id<MTLFence>)fence { [self recordWaitForFence:fence]; }
- (void)endEncoding
{
    if (![self finish])
        return;
    [self.commandBuffer endBlitEncoder:std::move(_operations)];
    _operations.clear();
}
@end
