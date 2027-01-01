#!/bin/sh
# SPDX-License-Identifier: MIT
# Usage: build.sh [OUTPUT]
set -eu
src=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
out=${1:-${TMPDIR:-/tmp}/keptstrokes}
sdk=$(xcrun --sdk macosx --show-sdk-path)
xcrun --sdk macosx clang++ -arch arm64 -mmacosx-version-min=26.0 -isysroot "$sdk" -std=c++20 -fobjc-arc -O2 -Wall -Wextra -Werror \
    "$src/keptstrokes.mm" -o "$out" -framework AppKit -framework Foundation -framework Metal \
    -framework QuartzCore
codesign --force -s - "$out"
printf '%s\n' "$out"
