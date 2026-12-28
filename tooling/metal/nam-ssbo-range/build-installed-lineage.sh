#!/bin/bash
# Build NativeAdrenoMetal for the INSTALLED lineage with the A830 bound replay by default.
#
# usage: build-installed-lineage.sh LINEAGE_TREE WORK_DIR
#
# LINEAGE_TREE is the translator tree the installed NativeAdrenoMetal (sha256 5b611f03...) was built from (tree digest
# 3918bba5...); it is read, never written. A copy of it in WORK_DIR/translator takes
# source/bridge-inputs/patches/render-icb-a830-bound-replay-installed.patch and then
# source/bridge-inputs/patches/kept-token-mutex-drop-installed.patch, the reflection-rate-map test patch, its exact
# type-table fix, the size-less derive fix and the four gl-frontend-abi-*-installed.patch files (the AIR shapes
# Apple's OpenGL front end writes, including a linked program's merged module metadata lists). A scratch adapter takes command-buffer-debug-marker-installed.patch and
# compute-imageblock-size-installed.patch, truthful-capability-answers-installed.patch and tile-functions-installed.patch, then withhold-ray-query-installed.patch
# (the Metal runtime's device withholds ray query and acceleration structures until a structure runtime exists).
# The bridge is built by the recipe of build-final7.sh (the one build-final8d.sh ends in) over a scratch copy of
# bridge-manifest.json whose translator and adapter entries name the copies and whose runtime-ID series appends the
# adapter patches and the buffer-table vector lowering fix; source/relink-plugin.sh links the frontend series beside
# it. NAM_FRONTEND_EXCLUDE may name one frontend
# patch to omit for an A/B control (0150 for the imageblock control). Nothing is written into this tree. The
# result is WORK_DIR/build/{NativeAdrenoMetal,nam-gl-compiler,libnative_metal_bridge.a,SHA256SUMS}.
#
# The bridge builder verifies the manifest's digests, and the manifest names the pristine checkout: the scratch copy
# answers it with the patched copy's digest. relink-plugin.sh refuses the public frontend base (its digest is not the
# pinned one: the public snapshot lacks AGENTS.md): the link runs through a scratch copy of the script that reports the
# refusal instead of stopping. Cargo names each path dependency's symbols after the dependency's absolute path, so a
# build of the same tree from another directory gives the same code under other symbol names: compare tree digests and
# code, or build from the directory the reference was built in.
set -euo pipefail

scope=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$scope/../../.." && pwd)
table_vector=$scope/source/bridge-inputs/patches/air-buffer-table-vector-offsets-installed.patch
patches=("$scope/source/bridge-inputs/patches/render-icb-a830-bound-replay-installed.patch"
         "$scope/source/bridge-inputs/patches/kept-token-mutex-drop-installed.patch"
         "$scope/source/bridge-inputs/patches/reflection-rate-map-tests-installed.patch"
         "$scope/source/bridge-inputs/patches/reflection-rate-map-installed.patch"
         "$scope/source/bridge-inputs/patches/reflection-sizeless-rate-map-installed.patch"
         "$scope/source/bridge-inputs/patches/gl-frontend-abi-module-installed.patch"
         "$scope/source/bridge-inputs/patches/gl-frontend-abi-flat-installed.patch"
         "$scope/source/bridge-inputs/patches/gl-frontend-abi-tests-installed.patch"
         "$scope/source/bridge-inputs/patches/gl-frontend-abi-module-merged-lists-installed.patch"
         "$scope/source/bridge-inputs/patches/stitching-link-installed.patch"
         "$scope/source/bridge-inputs/patches/stitching-link-tests-installed.patch"
         "$scope/source/bridge-inputs/patches/stitching-link-diagnostics-installed.patch"
         "$scope/source/bridge-inputs/patches/stitching-signature-relax-installed.patch"
         "$scope/source/bridge-inputs/patches/stitching-signature-relax-tests-installed.patch"
         "$scope/source/bridge-inputs/patches/stitching-signature-relax-realpair-tests-installed.patch"
         "$scope/source/bridge-inputs/patches/air-generic-private-pointers-installed.patch"
         "$scope/source/bridge-inputs/patches/air-mps-linked-pipeline-installed.patch"
         "$scope/source/bridge-inputs/patches/piano-reclaim-keep-room-installed.patch"
         "$scope/source/bridge-inputs/patches/piano-native-bo-purgeability-installed.patch"
         "$table_vector"
         "$scope/source/bridge-inputs/patches/shader-cache-sweep-deferred-installed.patch")
marker=$scope/source/bridge-inputs/patches/command-buffer-debug-marker-installed.patch
imageblock=$scope/source/bridge-inputs/patches/compute-imageblock-size-installed.patch
truthful=$scope/source/bridge-inputs/patches/truthful-capability-answers-installed.patch
tile=$scope/source/bridge-inputs/patches/tile-functions-installed.patch
withhold=$scope/source/bridge-inputs/patches/withhold-ray-query-installed.patch
adapter_patches=("$marker" "$imageblock" "$truthful" "$tile" "$withhold")

# Prepare the Pure plugin root alone, WORK_DIR/pure-direct. The patches above are the bridge's: Pure links none.
if [ "${1:-}" = --prepare-direct ]; then
    [ "$#" -eq 3 ] || { echo "usage: $0 --prepare-direct C179_PREPARED NEW_WORK_DIR" >&2; exit 2; }
    mkdir "$3"
    exec python3 -B "$scope/prepare-unified-lineage.py" "$2" "$3"
fi

# Build the current signed Hybrid and Pure bundles from the same installed frontend.
# DIRECT_DYLIB is built by direct-a830/build.sh. TURNIP_ICD is the signed A830 ICD.
if [ "${1:-}" = --piano-direct ]; then
    shift
    [ "$#" -eq 4 ] || { echo "usage: $0 --piano-direct C179_PREPARED NEW_WORK_DIR DIRECT_DYLIB TURNIP_ICD" >&2; exit 2; }
    mkdir "$2"
    work=$(cd "$2" && pwd)
    python3 -B "$scope/prepare-unified-lineage.py" "$1" "$work" "${patches[@]}" "${adapter_patches[@]}"
    arch=${PIANO_BUNDLE_ARCH:-arm64e}
    python3 -B "$repo/tooling/metal/build-metal-bridge.py" "$work/bridge-manifest.json" "$work/bridge.a" \
        --arch "$arch" --piano-direct --installed-lineage
    "$repo/tooling/metal/c179/relink-plugin.sh" "$work/hybrid" "$work/bridge.a" "$3" "$4"
    "$repo/tooling/metal/c179/relink-plugin.sh" --no-vulkan-icd "$work/pure-direct" "$3"
    exit 0
fi

tree=$(cd "${1:?usage: build-installed-lineage.sh LINEAGE_TREE WORK_DIR}" && pwd)
mkdir -p "${2:?usage: build-installed-lineage.sh LINEAGE_TREE WORK_DIR}"
work=$(cd "$2" && pwd)
helper=$repo/tooling/kernel/build-kernel.py
file=crates/metal2vulkan-runtime/src/render/executions.rs
[ -f "$tree/$file" ] || { echo "not a translator tree: $tree" >&2; exit 1; }
hash_tree() { python3 -B "$helper" --hash-tree "$1"; }

rm -rf "$work/translator"
cp -Rc "$tree" "$work/translator"
rm -rf "$work/adapter"
cp -Rc "$scope/source/work/adapter" "$work/adapter"
# /usr/bin/patch backs each file up as .orig even with -V never, over the lineage's own stale backup of the same name
# (the tree digest covers it): every patched file's backup is held aside and put back, so the copy is the lineage tree
# plus the patches alone. New files have a /dev/null source header and need no backup handling.
hunks=0
for patch in "${patches[@]}"; do
    targets=()
    while IFS= read -r target; do targets+=("$target"); done < <(sed -n 's|^--- a/||p' "$patch")
    [ "${#targets[@]}" -gt 0 ] || { echo "$patch: no source targets" >&2; exit 1; }
    for i in "${!targets[@]}"; do
        target=${targets[$i]}
        stale=$work/stale-orig-$i
        [ -f "$work/translator/$target" ] || { echo "$patch: no $target in the copy" >&2; exit 1; }
        rm -f "$stale"
        [ -f "$work/translator/$target.orig" ] && mv "$work/translator/$target.orig" "$stale"
    done
    LC_ALL=C /usr/bin/patch -f -s -F 0 -V never -r /dev/null -p1 -d "$work/translator" < "$patch"
    for i in "${!targets[@]}"; do
        target=${targets[$i]}
        stale=$work/stale-orig-$i
        if [ -f "$stale" ]; then mv -f "$stale" "$work/translator/$target.orig"; else rm -f "$work/translator/$target.orig"; fi
    done
    hunks=$(( hunks + $(grep -c '^@@' "$patch") ))
done
# The adapter is already the 116-patch source snapshot. Preserve its own .orig backup while adding the two new
# adapter patches, exactly as the translator loop above preserves lineage backups.
stale=$work/stale-adapter-orig
for patch in "${adapter_patches[@]}"; do
    target=$(sed -n '1s|^--- a/||p' "$patch")
    [ -f "$work/adapter/$target" ] || { echo "$patch: no $target in the adapter copy" >&2; exit 1; }
    rm -f "$stale"
    [ -f "$work/adapter/$target.orig" ] && mv "$work/adapter/$target.orig" "$stale"
    LC_ALL=C /usr/bin/patch -f -s -F 0 -V never -r /dev/null -p1 -d "$work/adapter" < "$patch"
    if [ -f "$stale" ]; then mv -f "$stale" "$work/adapter/$target.orig"; else rm -f "$work/adapter/$target.orig"; fi
    hunks=$(( hunks + $(grep -c '^@@' "$patch") ))
done
echo "lineage tree $(hash_tree "$tree")"
echo "patched tree $(hash_tree "$work/translator")"
echo "patched adapter $(hash_tree "$work/adapter")"

python3 -B - "$scope/source/bridge-inputs/bridge-manifest.json" "$work/translator" "$work/adapter" "$work/bridge-manifest.json" "$helper" "${adapter_patches[@]}" "$table_vector" <<'PY'
import hashlib, json, pathlib, subprocess, sys
repo_manifest, translator, adapter, output, helper = map(pathlib.Path, sys.argv[1:6])
runtime_patches = map(pathlib.Path, sys.argv[6:])
base = repo_manifest.parent
data = json.loads(repo_manifest.read_text())
data['translator'] = {'path': str(translator),
                      'sha256': subprocess.check_output(['python3', '-B', str(helper), '--hash-tree', str(translator)], text=True).strip()}
data['native_metal'] = {**data['native_metal'], 'path': str(adapter),
                        'sha256': subprocess.check_output(['python3', '-B', str(helper), '--hash-tree', str(adapter)], text=True).strip()}
for patch in runtime_patches:
    data['patches'].append({'path': str(patch), 'sha256': hashlib.sha256(patch.read_bytes()).hexdigest()})
for name in ('native_metal', 'target_spec', 'cargo_lock'):
    data[name]['path'] = str((base / data[name]['path']).resolve())
for entry in data['patches']:
    path = (base / entry['path']).resolve()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256'], path
    entry['path'] = str(path)
output.write_text(json.dumps(data, indent=1) + '\n')
PY

. "$(dirname "$0")/build-env.sh"
export TMPDIR="$work/temp"
mkdir -p "$TMPDIR" "$work/build"
PYTHONPATH="$repo/tooling/kernel" python3 -B "$scope/source/tooling/metal/build-metal-bridge.py" \
    "$work/bridge-manifest.json" "$work/build/libnative_metal_bridge.a"

link=$work/relink-tree
mkdir -p "$link/source"
ln -sfn "$scope/source/build" "$link/source/build"
ln -sfn "$scope/host" "$link/host"
python3 -B - "$scope/source/relink-plugin.sh" "$link/source/relink-plugin.sh" <<'PY'
import pathlib, sys
src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
text = src.read_text()
for old, new in (
    ('O=$S/build\n', 'O=${SCRATCH_OUT:?}\n'),
    ('BRIDGE=${BRIDGE:-$S/out/libnative_metal_bridge-c180.a}\n', 'BRIDGE=${BRIDGE:?}\n'),
    ('EXE=${EXE:-$S/NativeAdrenoMetal}\n', 'EXE=${EXE:-$O/NativeAdrenoMetal}\n'),
    ('FRONTEND_ID=$(python3 -B "$S/tooling/kernel/build-kernel.py" --hash-tree "$U")\n',
     'FRONTEND_ID=$(python3 -B "${HASH_TREE_HELPER:?}" --hash-tree "$U")\n'),
    ('[ "$FRONTEND_ID" = "$FRONTEND_PIN" ] || { echo "FRONTEND_DIR digest mismatch" >&2; exit 1; }\n',
     '[ "$FRONTEND_ID" = "$FRONTEND_PIN" ] || echo "scratch: FRONTEND_DIR digest $FRONTEND_ID is not the pinned $FRONTEND_PIN; building on" >&2\n'),
    ('for p in "$P"/frontend/*.patch; do [ -f "$p" ] && FRONTEND_PATCHES+=("$p"); done\n',
     'for p in "$P"/frontend/*.patch; do [ -f "$p" ] && [ "${NAM_FRONTEND_EXCLUDE:-}" != "$(basename "$p")" ] && FRONTEND_PATCHES+=("$p"); done\n'),
):
    assert text.count(old) == 1, old
    text = text.replace(old, new)
dst.write_text(text)
PY
mkdir -p "$work/plugin"
env -u NMB_FRAME_ROWS SCRATCH_OUT="$work/plugin" BRIDGE="$work/build/libnative_metal_bridge.a" EXE="$work/build/NativeAdrenoMetal" \
    HASH_TREE_HELPER="$helper" bash "$link/source/relink-plugin.sh"
rm -rf "$work/plugin" "$link"

cd "$work/build"
codesign --verify --strict NativeAdrenoMetal
shasum -a 256 NativeAdrenoMetal nam-gl-compiler libnative_metal_bridge.a > SHA256SUMS
cat SHA256SUMS
codesign -dvvv NativeAdrenoMetal 2>&1 | grep -E '^(CDHash|Signature)='
echo "installed lineage + ${#patches[@]} translator patches and ${#adapter_patches[@]} bridge patches, $hunks hunks: $PWD/NativeAdrenoMetal"
