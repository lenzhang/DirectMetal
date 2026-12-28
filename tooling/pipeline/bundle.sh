#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Run from the checkout root. Both upstream Git inputs can be supplied locally.
set -euo pipefail
OUT=${1:?usage: bundle.sh OUTDIR}
D=$PWD; O=$D/out
export ROOT=$D O DIRECT_A830_ARCH=arm64e PIANO_BUNDLE_ARCH=arm64e
if [ -n "${PIANO_BUNDLE_LAYERS:-}" ]; then
  export PIANO_LAYER_RUST_DIR="$PIANO_BUNDLE_LAYERS/rust/$PIANO_LAYER_KEY_RUST/air-input"
  export PIANO_LAYER_MESA_BUILD="$PIANO_BUNDLE_LAYERS/mesa/$PIANO_LAYER_KEY_MESA/build"
  export PIANO_LAYER_SHADER_CACHE="$PIANO_BUNDLE_LAYERS/shaders/$PIANO_LAYER_KEY_SHADER"
  DIRECT_LAYER="$PIANO_BUNDLE_LAYERS/direct/$PIANO_LAYER_KEY_DIRECT"
  export PIANO_LAYER_DIRECT_STAGE="$DIRECT_LAYER/stage-arm64e"
  mkdir -p "$PIANO_LAYER_RUST_DIR" "$PIANO_LAYER_MESA_BUILD" "$PIANO_LAYER_SHADER_CACHE" "$PIANO_LAYER_DIRECT_STAGE"
  # The Direct layer's persistent Ninja build directory is the shared Mesa-keyed build tree (keyed on Mesa pin/options);
  # its path under the Direct key names the layer whose C++ sources and headers the build has compiled.
  ln -sfn "../../mesa/$PIANO_LAYER_KEY_MESA/build" "$DIRECT_LAYER/build"
fi
mkdir -p "$O/tmp"; export TMPDIR=$O/tmp/

bash tooling/metal/direct-a830/build.sh
DIRECT=${PIANO_LAYER_DIRECT_STAGE:-$O/direct-a830/stage-arm64e}
# Use the same archived frontend as test-ca-desktop-host.sh. Pure Direct
# needs no hybrid bridge or historical objects from the parent Git repository.
inputs=$D/tooling/metal/nam-ssbo-range/source/build/c179-frontend-inputs
PURE=$O/metal-unified/pure-direct
rm -rf "$PURE"
mkdir -p "$PURE/work"
ln -s "$inputs/AdrenoMetal" "$PURE/work/frontend"
ln -s "$inputs/piano" "$PURE/work/piano"
echo installed-direct > "$PURE/release"
bash tooling/metal/c179/relink-plugin.sh --no-vulkan-icd "$PURE" "$DIRECT/libpiano_a830_direct.dylib"

NAME=$(python3 tooling/k27/plugin-name.py --header package/PianoA830/adreno830/NativeAdrenoABI.h --bundle)
B=$PURE/$NAME
codesign --verify --deep --strict "$B"
python3 tooling/metal/check-bundle-paths.py "$B" --checkout "$D"
[ -z "$(find "$B" -name libvulkan_freedreno.dylib)" ] || { echo "Error: a Vulkan driver is inside the bundle" >&2; exit 1; }

# The host desktop run of the built bundle: every variant without an error, and no missing selector but the GPU time ones.
CA=$O/ca-desktop; rm -rf "$CA"
if [ -n "${PIANO_LAYER_MESA_BUILD:-}" ]; then
  # The layers' build directory is the one just built; the test takes the Mesa source beside this path and the mock driver in it.
  rm -rf "$O/direct-a830/arm64e"; ln -s "$PIANO_LAYER_MESA_BUILD" "$O/direct-a830/arm64e"
fi
bash tooling/metal/c179/direct/test-ca-desktop-host.sh "$B" "$O/direct-a830/arm64e" "$CA" base surf noblur selectors > "$CA.log" 2>&1 || true
TIME='(GPUStartTime|GPUEndTime|kernelStartTime|kernelEndTime)'
for v in base surf noblur; do
  grep -qE "^$v: rc=0 .*command_buffer_errors=0 pipeline_errors=0 ca_errors=0 engine_draws=[1-9]" "$CA.log" \
    || { echo "Error: host desktop run $v: $(grep -m1 "^$v: rc=" "$CA.log" || echo 'no result')" >&2; exit 1; }
done
grep -q '^selectors: rc=' "$CA.log" || { echo "Error: host desktop run selectors: no result" >&2; exit 1; }
MISSING=$(grep '^selector-missing' "$CA/selectors.log" | grep -Ev "^selector-missing cmdbuf $TIME" | head -3 | tr '\n' ';' || true)
[ -z "$MISSING" ] || { echo "Error: host desktop run: $MISSING" >&2; exit 1; }

mkdir -p "$OUT/pure-direct" "$OUT/piano-direct-metal"
cp -Rp "$B" "$OUT/pure-direct/"
cp -p "$B/Contents/MacOS/libpiano_a830_direct.dylib" "$OUT/"
cp -p "$DIRECT"/* "$OUT/piano-direct-metal/"; rm -f "$OUT/piano-direct-metal/SHA256SUMS"
(cd "$OUT/piano-direct-metal" && shasum -a 256 -- * > SHA256SUMS)
(cd "$OUT" && find . -type f ! -name SHA256SUMS | sed 's|^\./||' | LC_ALL=C sort | tr '\n' '\0' | xargs -0 shasum -a 256 > SHA256SUMS)
git rev-parse HEAD > "$OUT/SOURCE_COMMIT.txt"
