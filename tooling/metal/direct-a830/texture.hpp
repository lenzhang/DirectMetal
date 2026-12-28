/* SPDX-License-Identifier: MIT */
#pragma once

#include "piano_a830_direct.hpp"
#include "tex/DirectTextureDescriptors.hpp"

#include "freedreno_dev_info.h"
#include "fdl/freedreno_layout.h"

namespace piano::a830::detail {

using ImageDescriptor = tex::TextureDescriptor;
static_assert(sizeof(ImageDescriptor) == FDL6_TEX_CONST_DWORDS * sizeof(uint32_t));

struct ImageLayout {
    fdl_layout layout{};
    PixelFormat format;
    std::optional<std::array<ImageDescriptor, 2>> borrowed_descriptors;
    std::shared_ptr<const tex::TextureLayout> root;
    const std::byte* xr_source = nullptr; // Lifetime pinned by the borrowed buffer.
};

std::shared_ptr<const ImageLayout> image_layout(uint32_t chip, PixelFormat format,
                                                uint32_t width, uint32_t height, uint32_t row_bytes,
                                                uint64_t max_bo_bytes);
ImageDescriptor image_descriptor(const ImageLayout& layout, uint64_t address, bool storage);
uint32_t texture_sample_type(PixelFormat format);
bool texture_has_alpha(PixelFormat format);
uint32_t texture_integer_channels(PixelFormat format);

} // namespace piano::a830::detail
