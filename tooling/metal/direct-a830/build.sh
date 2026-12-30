#!/bin/bash
# SPDX-License-Identifier: MIT
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
. "$root/tooling/pipeline/ccache.sh"
out="$root/out/direct-a830"
arch=${DIRECT_A830_ARCH:-arm64e}
sanitize=${DIRECT_A830_SANITIZE:-none}
case "$sanitize" in
  none) build_suffix= ;;
  thread) build_suffix=-tsan ;;
  address) build_suffix=-asan ;;
  undefined) build_suffix=-ubsan ;;
  address,undefined) build_suffix=-asan-ubsan ;;
  *) echo "DIRECT_A830_SANITIZE must be none, thread, address, undefined, or address,undefined" >&2; exit 2 ;;
esac
case "$arch" in
  arm64|arm64e) ;;
  *) echo "DIRECT_A830_ARCH must be arm64 or arm64e" >&2; exit 2 ;;
esac
case "${1:-}" in
  ""|--test|--render-test) ;;
  *) echo "usage: $0 [--test|--render-test]" >&2; exit 2 ;;
esac

# The compiler and XML come from the Mesa revision in tooling/metal/UPSTREAM.
revision=cecc0e96d7193c72356a31abb0cc589e4fc0415e
repo=${DIRECT_A830_MESA_GIT:-"$out/mesa.git"}
mkdir -p "$out"
ensure_mesa_commit() {
  if [ -z "${DIRECT_A830_MESA_GIT:-}" ]; then
    if [ ! -d "$repo" ]; then git init --bare "$repo"; fi
    if ! git --git-dir="$repo" cat-file -e "$revision^{commit}"; then
      git --git-dir="$repo" fetch --depth=1 https://github.com/Droid-VM/mesa.git "$revision"
    fi
  fi
}

mesa="$out/mesa"
if [ ! -f "$mesa/meson.build" ] ||
   [ "$(cat "$out/source-revision" 2>/dev/null || true)" != "$revision" ]; then
  ensure_mesa_commit
  stage=$(mktemp -d "$out/mesa.XXXXXXXX")
  git --git-dir="$repo" archive "$revision" | tar -x -C "$stage"
  if [ -d "$mesa" ]; then rm -rf "$mesa"; fi
  mv "$stage" "$mesa"
  rm -f "$out/patch-id"
  echo "$revision" > "$out/source-revision"
fi

# mesa-build.patch first, then the compiler patches in file-name order.
# Each patch in mesa-ir3/ is one MIT Mesa commit, or a fix of our own that its header says is not upstream.
shopt -s nullglob
patches=("$here/mesa-build.patch" "$here"/mesa-ir3/*.patch)
shopt -u nullglob
patch_id=$(for file in "${patches[@]}"; do
  printf '%s %s\n' "${file#"$here/"}" "$(shasum -a 256 "$file" | cut -d ' ' -f1)"
done | shasum -a 256 | cut -d ' ' -f1)
if [ "$(cat "$out/patch-id" 2>/dev/null || true)" != "$patch_id" ]; then
  # Restore the exact inputs of every patch, including files that only an
  # earlier series edited, before retrying a partial or changed series. The
  # list comes from the patches themselves so that no edited file is missed.
  # -m gives restored files a new mtime: ninja must rebuild an object whose
  # source went back to the pinned text, which is older than the object.
  ensure_mesa_commit
  rm -f "$out/patch-id" # a series that fails half way must not pass for the one before it
  patched=$(sed -n 's|^+++ b/||p' "${patches[@]}" | sort -u)
  restore=$(printf '%s\n%s\n' "$patched" "$(cat "$out/patched-files" 2>/dev/null || true)" |
    sed '/^$/d' | sort -u)
  # shellcheck disable=SC2086 # Mesa paths contain no whitespace.
  git --git-dir="$repo" archive "$revision" $restore | tar -x -m -C "$mesa"
  printf '%s\n' "$patched" > "$out/patched-files"
  for file in "${patches[@]}"; do
    patch -s -f -F 0 -d "$mesa" -p1 < "$file"
  done
  echo "$patch_id" > "$out/patch-id"
fi

stage="$mesa/src/piano-direct-a830"
mkdir -p "$stage/piano"
rsync -r --checksum --delete --exclude=/piano/ --exclude=/gfx/out/ "$here/" "$stage/"
# Compile the pinned NIR traversal pass without Turnip's driver headers.
traversal="$stage/piano/tu_nir_lower_ray_query.cc"
# The pinned upstream traversal deliberately uses Clang's C99 initializer
# extension in C++. Scope the diagnostic to this generated translation unit.
sed -e 's|^#include "tu_shader.h"$|#include "rt/ray_query.h"\
#pragma clang diagnostic ignored "-Wc99-designator"|' \
    -e 's/align_mul = 256, .align_offset = 0/align_mul = AS_RECORD_SIZE, .align_offset = offset/' \
    "$mesa/src/freedreno/vulkan/tu_nir_lower_ray_query.cc" > "$traversal.new"
if cmp -s "$traversal.new" "$traversal"; then rm "$traversal.new"; else mv "$traversal.new" "$traversal"; fi
# Use the in-tree wire ABI, board identity and independent PM4 test decoder.
sources=(
  tooling/metal/c179/direct/DirectCompute.inc
  tooling/metal/c179/direct/DirectWait.inc
  tooling/metal/turnip-a830/frontend/NativeAdrenoDirectShared.h
  package/PianoA830/adreno830/NativeAdrenoABI.h
  package/PianoA830/adreno830/A830Regs.h # blit/DirectBlitTests.cpp
  package/PianoA830/board/PianoGpuInputs.h
  package/PianoA830/kits/AdrenoPM4/AdrenoPM4.h
  package/PianoA830/kits/AdrenoPM4/AdrenoPM4.c
  tooling/metal/translator-rebase/sweep/corpus.py # tools/run-corpus.py reads containers with it
)
for source in "${sources[@]}"; do
  cmp -s "$root/$source" "$stage/piano/${source##*/}" ||
    cp "$root/$source" "$stage/piano/"
done

if [ ! -x "$out/venv/bin/meson" ]; then
  python3 -m venv "$out/venv"
  PIP_CACHE_DIR="$out/pip-cache" "$out/venv/bin/pip" install \
    meson==1.12.1 mako==1.4.3 PyYAML==6.0.3 packaging==26.3
fi
export PATH="$out/venv/bin:${BISON_BIN:-$(brew --prefix bison)/bin}:$PATH"
export PYTHONHASHSEED=0
unset IR3_SHADER_DEBUG IR3_SHADER_OVERRIDE_PATH NIR_DEBUG
unset MESA_SPIRV_DUMP_PATH MESA_SPIRV_READ_PATH MESA_SPIRV_FAIL_DUMP_PATH
if [ "${1:-}" = --test ]; then
  command -v glslangValidator >/dev/null ||
    { echo 'glslangValidator is required for the shader fixtures' >&2; exit 1; }
  command -v spirv-val >/dev/null ||
    { echo 'spirv-val is required for the AIR shader checks' >&2; exit 1; }
fi

# A machine file makes Mesa use the requested subtype even on the arm64 host.
# Build-time generators and shader fixture tools still run on the host.
sdk=$(xcrun --sdk macosx --show-sdk-path)
# Meson's system zlib (and any bare xcrun) resolve the SDK without --sdk, which can name the
# Command Line Tools SDK while clang uses the selected Xcode's: mixed C and libc++ headers fail
# after an Xcode update. Pin every lookup to the one SDK the machine file names.
export SDKROOT="$sdk"
machine="$out/$arch.ini"
clang_c=$(xcrun --find clang)
clang_cpp=$(xcrun --find clang++)
if [ -n "$piano_ccache" ]; then
  c_binary="['$piano_ccache', '$clang_c']"
  cpp_binary="['$piano_ccache', '$clang_cpp']"
else
  c_binary="'$clang_c'"
  cpp_binary="'$clang_cpp'"
fi
# __FILE__ is the source's name relative to the build directory. A kept layer's build directory lies outside the checkout, so name
# the Mesa tree as a build beside it does (../mesa): every checkout must make the same bytes (check-bundle-paths.py).
source_map=
if [ -n "${PIANO_LAYER_MESA_BUILD:-}" ]; then
  climb=$(python3 -c 'import os, sys; print(os.path.relpath(*map(os.path.realpath, sys.argv[1:])))' "$mesa" "$PIANO_LAYER_MESA_BUILD")
  source_map=", '-fmacro-prefix-map=$climb/=../mesa/'"
fi
cat > "$machine" <<MESON
[binaries]
c = $c_binary
cpp = $cpp_binary
ar = '$(xcrun --find ar)'
strip = '$(xcrun --find strip)'

[built-in options]
c_args = ['-target', '$arch-apple-macos14.0', '-isysroot', '$sdk'$source_map]
cpp_args = ['-target', '$arch-apple-macos14.0', '-isysroot', '$sdk'$source_map]
c_link_args = ['-target', '$arch-apple-macos14.0', '-isysroot', '$sdk']
cpp_link_args = ['-target', '$arch-apple-macos14.0', '-isysroot', '$sdk']
MESON

build=${PIANO_LAYER_MESA_BUILD:-$out/$arch$build_suffix}
rust_out=${PIANO_LAYER_RUST_DIR:-$out/air-input}
shader_cache=${PIANO_LAYER_SHADER_CACHE:-}
meson_setup() {
  # Clang resolves sanitizer symbols in the host executable.
  instrumentation=()
  if [ "$sanitize" != none ]; then instrumentation=(-Db_lundef=false -Db_sanitize="$sanitize"); fi
  meson setup "$@" "$build" "$mesa" --native-file "$machine" --wrap-mode=nodownload \
    -Dpiano-direct-a830=true -Dgallium-drivers= -Dvulkan-drivers= -Dvulkan-layers= \
    -Dplatforms= -Dglx=disabled -Degl=disabled -Dgbm=disabled -Dopengl=false \
    -Dgles1=disabled -Dgles2=disabled -Dllvm=disabled \
    -Dxmlconfig=disabled -Dshader-cache=disabled -Dvideo-codecs= -Dbuild-tests=false \
    -Dlibunwind=disabled -Dlmsensors=disabled -Dvalgrind=disabled -Dexpat=disabled \
    -Dzstd=disabled -Dspirv-tools=disabled -Dbuildtype=release ${instrumentation[@]+"${instrumentation[@]}"}
  printf '%s\n' "$sdk" > "$build/.piano-sdk"
  cp "$machine" "$build/.piano-machine"
}
# A build directory configured against another SDK keeps its old include paths: set it up again
# (before the AIR archive is staged into it, which a wipe would remove).
if [ -f "$build/build.ninja" ] && [ "$(cat "$build/.piano-sdk" 2>/dev/null)" != "$sdk" ]; then
  meson_setup --wipe
fi
# A changed compiler wrapper (ccache on or off) reconfigures the build directory.
machine_id=$(shasum -a 256 "$machine" | cut -d' ' -f1)
if [ -f "$build/build.ninja" ] && [ "$(cat "$build/.piano-machine" 2>/dev/null)" != "$machine_id" ]; then
  meson_setup --reconfigure
fi
# The Rust archive uses the pinned translator toolchain in both modes.
# C and C++ ASan use the matching runtime from the selected Xcode.
mkdir -p "$rust_out"
"$here/build-air.sh" "$rust_out" "$arch" \
  "$build/cache-identity/src/piano-direct-a830/libpiano_a830_air.a"
# The library links the archive with the NAM metadata entry points, which take no part in translation.
"$here/build-air.sh" "$rust_out" "$arch" \
  "$build/src/piano-direct-a830/libpiano_a830_air.a" "$root/tooling/metal/c179/direct/NAMLibraryAir.rs"
tag="$stage/piano/DirectBuildTag.h"
if [ ! -f "$tag" ]; then : > "$tag"; fi # Meson wants the file; its text follows from the objects below.
if [ ! -f "$build/build.ninja" ]; then
  meson_setup
fi
ninja -C "$build" build.ninja
# A cached shader is valid for the compiler that made it: build that first and name it by its code. A patch,
# header, generated table, option or toolchain counts by what it changes there; a test, a comment or the engine
# does not. compiler-identity.txt lists the parts, so two builds' files tell why their shaders are not shared.
python3 - "$build" "$stage" "$tag" "${JOBS:-$(sysctl -n hw.ncpu)}" <<'PYTAG'
import hashlib, pathlib, subprocess, sys
build, stage, tag = map(pathlib.Path, sys.argv[1:4])
compiler_library = "src/piano-direct-a830/libpiano_a830_compiler.dylib"
library = "src/piano-direct-a830/libpiano_a830_direct.dylib"

def inputs(target):
    return subprocess.run(["ninja", "-C", build, "-t", "inputs", target],
                          check=True, stdout=subprocess.PIPE, text=True).stdout.split()

compiler_linked = inputs(compiler_library)
linked = inputs(library)
# Every object of the compiler library, and every linked object of the driver but its C++ engine, whose edits reach a
# shader only through the key it computes ...
engine = library + ".p/"
compiler_engine = compiler_library + ".p/"
# ... and of the engine, what stands between a key and the compiler or the stored bytes.
between = {engine + name for name in ("gfx_DirectGraphicsPipeline.cpp.o", "render_DirectRenderCache.cpp.o",
                                      "cache_DirectShaderCache.cpp.o")}
# The plugin's messages carry the build tag itself, so its object cannot be one of the parts the tag hashes.
holds_tag = {compiler_engine + "service_DirectTargetPlugin.cpp.o"}
if missing := holds_tag.difference(compiler_linked):
    sys.exit(f"not linked any more: {', '.join(sorted(missing))}")
compiler_objects = {name for name in compiler_linked if name.endswith(".o") and name not in holds_tag}
objects = sorted(compiler_objects |
                 {name for name in linked if name.endswith(".o") and
                  (name in between or not (name.startswith(engine) and name.endswith(".cpp.o")))})
if missing := between.difference(objects):
    sys.exit(f"not linked any more: {', '.join(sorted(missing))}")
subprocess.run(["ninja", "-C", build, "-j", sys.argv[4], *objects], check=True)
parts = {name: build / name for name in objects}
parts["libpiano_a830_air.a"] = build / "cache-identity/src/piano-direct-a830/libpiano_a830_air.a"
# Inline code of the same kind, in objects that hold the tag themselves.
for name in ("AirInput.hpp", "cache/Artifact.hpp", "cache/ComputeArtifact.hpp"):
    parts[name] = stage / name
identity = "".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}\n" for name, path in parts.items())
(build / "compiler-identity.txt").write_text(identity)
header = f'#define PIANO_DIRECT_BUILD_TAG "{hashlib.sha256(identity.encode()).hexdigest()}"\n'
if tag.read_text() != header:
    tag.write_text(header)
PYTAG
if [ "$build/src/piano-direct-a830/libpiano_a830_air.a" -nt "$tag" ]; then
  touch "$tag" # relinks the library
fi
# The .metallib files are keyed on the .metal shaders alone: restore a completed set into a fresh build directory and save
# what this build made; a Direct or Mesa change keeps the same shader layer.
if [ -n "$shader_cache" ] && [ -d "$shader_cache" ]; then
  mkdir -p "$build/src/piano-direct-a830"
  for cached in "$shader_cache"/*.metallib; do
    [ -e "$cached" ] || continue
    [ -e "$build/src/piano-direct-a830/${cached##*/}" ] || cp -p "$cached" "$build/src/piano-direct-a830/"
  done
fi
target=piano-direct-a830
if [ "${1:-}" = --render-test ]; then
  target=piano-direct-render
fi
ninja -C "$build" -j"${JOBS:-$(sysctl -n hw.ncpu)}" "$target"
if [ -n "$shader_cache" ]; then
  mkdir -p "$shader_cache"
  for built in "$build/src/piano-direct-a830"/*.metallib; do
    [ -e "$built" ] || continue
    cp -p "$built" "$shader_cache/"
  done
fi
if [ "${1:-}" = --test ] || [ "${1:-}" = --render-test ]; then
  case "$sanitize" in
    *address*) export ASAN_OPTIONS=${ASAN_OPTIONS:-detect_leaks=0:halt_on_error=1} ;;
  esac
  case "$sanitize" in
    *undefined*) export UBSAN_OPTIONS=${UBSAN_OPTIONS:-halt_on_error=1:print_stacktrace=1} ;;
  esac
  if [ "${1:-}" = --render-test ]; then
    for artifact in "$build/src/piano-direct-a830/"{libpiano_a830_direct.dylib,render/direct-render-tests}; do
      codesign --force --sign - --timestamp=none "$artifact"
      codesign --verify --strict "$artifact"
      [ "$(xcrun lipo -archs "$artifact")" = "$arch" ]
    done
    meson test -C "$build" --suite piano-direct-render --print-errorlogs --no-rebuild
    exit 0
  fi
  meson test -C "$build" --suite piano-direct-a830 --print-errorlogs
fi
baseline_flags=()
if [ "$sanitize" != none ]; then
  baseline_flags=(-fsanitize="$sanitize" -fno-omit-frame-pointer)
fi
baseline=(xcrun --sdk macosx clang++)
if [ -n "$piano_ccache" ]; then baseline=("$piano_ccache" "${baseline[@]}"); fi
"${baseline[@]}" -target "$arch-apple-macos14.0" -std=c++20 -O3 -fobjc-arc \
  ${baseline_flags[@]+"${baseline_flags[@]}"} \
  "$here/metal-baseline.mm" "$here/workloads.cpp" -framework Foundation -framework Metal \
  -o "$build/src/piano-direct-a830/piano-metal-baseline"
binaries=(libpiano_a830_direct.dylib libpiano_a830_compiler.dylib libpiano_a830_direct_loopback.dylib
  piano-direct-metal-compute piano-direct-metal-rt piano-metal-baseline)
for binary in "${binaries[@]}"; do
  artifact="$build/src/piano-direct-a830/$binary"
  codesign --force --sign - --timestamp=none "$artifact"
  codesign --verify --strict "$artifact"
done

if [ "$sanitize" = none ]; then
  release_stage=${PIANO_LAYER_DIRECT_STAGE:-$out/stage-arm64e}
  if [ "$arch" = arm64 ]; then release_stage="$release_stage/arm64"; fi
  mkdir -p "$release_stage"
  for binary in "${binaries[@]}"; do
    cp "$build/src/piano-direct-a830/$binary" "$release_stage/"
    codesign --verify --strict "$release_stage/$binary"
  done
  cp "$build/src/piano-direct-a830/"*.metallib "$release_stage/"
fi
