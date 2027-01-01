#!/bin/sh
# SPDX-License-Identifier: MIT
# Usage: build.sh [OUTPUT]
set -eu
src=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
out=${1:-${TMPDIR:-/tmp}/formatwrites}
sdk=$(xcrun --sdk macosx --show-sdk-path)
xcrun --sdk macosx clang++ -arch arm64 -mmacosx-version-min=26.0 -isysroot "$sdk" -std=c++20 -fobjc-arc -O2 -Wall -Wextra -Werror \
    "$src/formatwrites.mm" -o "$out" -framework Foundation -framework IOSurface -framework Metal \
    -framework MetalPerformanceShaders -framework QuartzCore
codesign --force -s - "$out"
printf '%s\n' "$out"
