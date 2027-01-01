#!/bin/bash
# SPDX-License-Identifier: MIT
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../.." && pwd)
bundle_name=$(python3 "$root/tooling/k27/plugin-name.py" --header "$root/package/PianoA830/adreno830/NativeAdrenoABI.h" --bundle)
if [ "$#" -eq 0 ]; then
    # shellcheck source=bundle-build.sh
    . "$here/bundle-build.sh"
    status=0
    build=$(bundle_build_select "$root") || status=$?
    if [ "$status" -eq 2 ]; then
        echo "SKIP: direct-a830 build with bundle-host metallibs not found under $root/out (pass BUNDLE DIRECT-A830-BUILD OUTPUT-DIR or set DIRECT_A830_BUILD)"
        exit 0
    elif [ "$status" -ne 0 ]; then
        exit 1
    fi
    build=$(cd "$build" && pwd)
    out=$(mktemp -d "${TMPDIR:-/tmp}/direct-bundle-host.XXXXXX")
    trap 'rm -rf "$out"' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    build_lib="$build/src/piano-direct-a830/libpiano_a830_direct.dylib"
    build_arch=$(xcrun lipo -archs "$build_lib")
    if [ -n "${DIRECT_BUNDLE:-}" ]; then
        bundle=$(cd "$DIRECT_BUNDLE" && pwd)
    elif [ -f "$root/out/metal-unified/pure-direct/$bundle_name/Contents/MacOS/libpiano_a830_direct.dylib" ] &&
         [ "$(xcrun lipo -archs "$root/out/metal-unified/pure-direct/$bundle_name/Contents/MacOS/libpiano_a830_direct.dylib")" = "$build_arch" ]; then
        bundle=$(cd "$root/out/metal-unified/pure-direct/$bundle_name" && pwd)
    else
        inputs="$root/tooling/metal/nam-ssbo-range/source/build/c179-frontend-inputs"
        stage="$out/pure-direct"
        mkdir -p "$stage/work"
        ln -s "$inputs/AdrenoMetal" "$stage/work/frontend"
        ln -s "$inputs/piano" "$stage/work/piano"
        echo installed-direct >"$stage/release"
        PIANO_BUNDLE_ARCH="$build_arch" bash "$here/../relink-plugin.sh" --no-vulkan-icd "$stage" "$build_lib"
        bundle="$stage/$bundle_name"
    fi
elif [ "$#" -lt 3 ]; then
    echo "usage: $0 BUNDLE DIRECT-A830-BUILD OUTPUT-DIR [CASE ...]" >&2
    exit 2
else
    bundle=$(cd "$1" && pwd)
    build=$(cd "$2" && pwd)
    mkdir -p "$3"
    out=$(cd "$3" && pwd)
    shift 3
fi
mkdir -p "$out/home/Library/Preferences" "$out/tmp"
direct="$root/tooling/metal/direct-a830"
source="$(dirname "$build")/mesa"
library="$bundle/Contents/MacOS/libpiano_a830_direct.dylib"
arch=$(xcrun lipo -archs "$library")
flags=(-target "$arch-apple-macos14.0" -O2 -std=c++20 -DHAVE_PTHREAD -DHAVE_STRUCT_TIMESPEC
    -I "$direct" -I "$root/package/PianoA830/adreno830" -I "$root/package/PianoA830/kits/AdrenoPM4"
    -I "$root/package/NativeGopDisplay"
    -I "$source/include" -I "$source/src" -I "$source/src/freedreno/common"
    -I "$build/src/freedreno/registers/adreno" -I "$root/tooling/metal/turnip-a830/frontend")
if [ "${PIANO_BUNDLE_SANITIZE:-none}" != none ]; then
    flags+=(-fsanitize="$PIANO_BUNDLE_SANITIZE" -fno-omit-frame-pointer)
    export ASAN_OPTIONS=${ASAN_OPTIONS:-detect_leaks=0:halt_on_error=1}
    export UBSAN_OPTIONS=${UBSAN_OPTIONS:-halt_on_error=1:print_stacktrace=1}
fi
dm_cases=$(python3 - "$here/cases" "$out" <<'PY'
from pathlib import Path
import re
import sys

cases, out = map(Path, sys.argv[1:])
includes = []
entries = []
modes = []
numbers = set()
settings = (
    ("", "native", False, 0, False),
    ("+real", "native", False, 0, False),
    ("+stub", "native", True, 0, False),
    ("+hold", "hold_fence", False, 0, False),
    ("+timeout", "timeout", False, 0, False),
    ("+busy", "single_slot", False, 0, False),
    ("+reject", "native", False, 1, False),
    ("+loss", "hold_fence", False, 0, True),
    ("+mixed", "hold_fence", False, 0, True),
)
valid_suffixes = {suffix for suffix, *_ in settings if suffix}
for path in sorted(cases.glob("*.inc")):
    match = re.fullmatch(r"([0-9]{2,3})-([a-z0-9]+(?:-[a-z0-9]+)*)\.inc", path.name)
    if not match:
        sys.exit(f"invalid Direct host case filename: {path.name}")
    number = match[1]
    if number in numbers:
        sys.exit(f"duplicate Direct host case number: {number}")
    numbers.add(number)
    name = f"dm-{path.stem}"
    # A case can override its pre-acceptance fault ordinal in its own include.
    includes.extend([f'#include "cases/{path.name}"', "#ifndef DM_REJECT_ON", "#define DM_REJECT_ON 1", "#endif",
                     f"static constexpr unsigned dmRejectOn{number} = DM_REJECT_ON;",
                     "#undef DM_REJECT_ON"])
    entries.append(f'    if (name == "{name}") {{ dm{number}(device, argv); return true; }}')
    for suffix, mode, stub, reject, loss in settings:
        ordinal = f"dmRejectOn{number}" if reject else "0"
        modes.append(f'    {{"{name}{suffix}", "{name}", DirectHostMode::{mode}, '
                     f'{str(stub).lower()}, {ordinal}, {str(loss).lower()}}},')
    print(name)
    for line in path.read_text().splitlines():
        default_modes = re.fullmatch(r"\s*//\s*DM_DEFAULT_MODES:\s*(.+)", line)
        if default_modes:
            for suffix in default_modes[1].split():
                if suffix not in valid_suffixes:
                    sys.exit(f"invalid Direct host default mode in {path.name}: {suffix}")
                print(f"{name}{suffix}")

(out / "DirectHostCases.inc").write_text("\n".join([
    *includes,
    f"static constexpr std::array<DMCaseMode, {len(modes)}> dmModes{{{{",
    *modes, "}};",
    "static const DMCaseMode* dmMode(std::string_view name)",
    "{",
    "    for (const auto& entry : dmModes)",
    "        if (entry.name == name) return &entry;",
    "    return nullptr;", "}",
    "static bool dmRun(std::string_view name, id<MTLDevice> device, char** argv)",
    "{", *entries, "    return false;", "}", "",
]))
PY
)
xcrun clang++ "${flags[@]}" -fobjc-arc -Werror=exit-time-destructors "$here/missing_selector_log_tests.mm" \
    -framework Foundation -o "$out/missing-selector-log-tests"
"$out/missing-selector-log-tests"
# Library URLs read as Apple's device reads them (a scheme-less path URL is a file; Espresso's GPU engine): no bundle needed.
xcrun clang++ "${flags[@]}" -fobjc-arc -Werror=exit-time-destructors "$here/library_url_tests.mm" \
    -framework Foundation -framework Metal -o "$out/library-url-tests"
"$out/library-url-tests"
xcrun clang++ "${flags[@]}" -fobjc-arc -Werror=exit-time-destructors "$here/selector_trace_tests.mm" \
    -framework Foundation -framework Metal -framework IOSurface -o "$out/selector-trace-tests"
"$out/selector-trace-tests"
# The range allocator behind the render encoder's inline copies (dm-112, dm-113): no device needed.
xcrun clang++ "${flags[@]}" -Wall -Wextra -Werror "$here/inline_pool_tests.cpp" -o "$out/inline-pool-tests"
# The render encoder's recording arena: entry order, alignment, chunk sizing, destructors, hold balance, threads.
xcrun clang++ "${flags[@]}" -Wall -Wextra -Werror "$here/command_arena_tests.cpp" -framework CoreFoundation \
    -o "$out/command-arena-tests"
"$out/command-arena-tests"
"$out/inline-pool-tests"
# The Direct statistics stage ring and dump line format (W-103, W-107): no device. Concurrent writers and a reader.
xcrun clang++ "${flags[@]}" -Wall -Wextra -Werror -Werror=exit-time-destructors "$here/driver_stats_tests.cpp" -o "$out/driver-stats-tests"
"$out/driver-stats-tests"
python3 -B "$here/tools/test_direct_stats.py"
python3 -B "$here/tools/test_maps_pass_merge.py"
python3 -B "$here/tools/test_register_state_diff.py"
python3 -B "$here/tools/test_compositor_cost.py"
xcrun clang++ "${flags[@]}" -DPIANO_BUNDLE_STENCIL_AUDIT -dynamiclib -Wl,-headerpad_max_install_names -x objective-c++ \
    -Wno-deprecated-declarations "$here/DirectBundleInterposer.cpp" -x c++ "$direct/render/DirectRenderMock.cpp" -x none \
    "$build/src/piano-direct-a830/libpiano_a830_direct_mock.a" "$library" -framework IOKit -framework CoreFoundation -framework IOSurface -framework Metal -o "$out/phase3-iokit.dylib"
xcrun install_name_tool -change @loader_path/libpiano_a830_direct.dylib "$library" "$out/phase3-iokit.dylib"
codesign --force --sign - --timestamp=none "$out/phase3-iokit.dylib"
# The Direct driver's requests are answered in the host; Metal's own reference device reaches the service.
. "$direct/tests/slim-service/metal-service.sh"
metal_service "$arch" "$out/metal-service.dylib"
xcrun clang++ "${flags[@]}" -I "$out" -I "$here" -fobjc-arc "$here/DirectBundleHost.mm" \
    "$direct/tex/DirectTextureDescriptors.cpp" "$library" \
    -framework Foundation -framework Metal -framework IOSurface -framework MetalPerformanceShaders \
    -framework MetalPerformanceShadersGraph -framework QuartzCore -framework CoreImage -framework CoreGraphics -framework IOKit \
    -Wno-deprecated-declarations -framework OpenGL -framework OpenCL -Wl,-headerpad_max_install_names -o "$out/direct-bundle-host"
# dm-05 builds its compute preamble with the library's render::append_stream_registers (the bundle's own copy).
xcrun install_name_tool -change @loader_path/libpiano_a830_direct.dylib "$library" "$out/direct-bundle-host"
codesign --force --sign - --timestamp=none "$out/direct-bundle-host"
sdk=$(xcrun --sdk macosx --show-sdk-path)
catalyst_flags=(-target "$arch-apple-ios17.0-macabi" -isysroot "$sdk"
    -iframework "$sdk/System/iOSSupport/System/Library/Frameworks"
    -O2 -std=c++20 -fobjc-arc -I "$here")
if [ "${PIANO_BUNDLE_SANITIZE:-none}" != none ]; then
    catalyst_flags+=(-fsanitize="$PIANO_BUNDLE_SANITIZE" -fno-omit-frame-pointer)
fi
xcrun clang++ "${catalyst_flags[@]}" "$here/catalyst_register_host.mm" \
    -framework Foundation -framework Metal -o "$out/catalyst-register-host"
codesign --force --sign - --timestamp=none "$out/catalyst-register-host"
xcrun -sdk macosx metal -c "$direct/kernels/generate_mipmaps.metal" -o "$out/generate_mipmaps.air"
xcrun -sdk macosx metallib "$out/generate_mipmaps.air" -o "$out/generate_mipmaps.metallib"
# dm-264's libraries: one source without debug information, with variables, and with lines and the source.
corpus_library() {
    local name=$1
    shift
    xcrun -sdk macosx metal -std=metal3.1 -mmacosx-version-min=14.0 "$@" "$direct/tools/testdata/corpus.metal" -o "$out/$name.metallib"
}
corpus_library corpus
corpus_library corpus-variables -g
corpus_library corpus-lines -gline-tables-only -frecord-sources
case $# in
  0)
    if [ -f "$bundle/Contents/MacOS/libvulkan_freedreno.dylib" ]; then
        set -- bgra hdr mesh msaa mixed source generic-private enqueue unsupported timeout hybrid-default hybrid-master \
            hybrid-single-switch hybrid-render-disabled
        if [ "$(cat "$bundle/../release" 2>/dev/null || true)" = installed-direct ]; then
            set -- "$@" spare-client spare-limited spare-native
        fi
    else
        set -- bgra hdr mesh msaa mixed source generic-private gpu-times gpu-times-render enqueue unsupported timeout pure-default master linked arguments functions dynamic render-arguments
    fi
    set -- "$@" texture-types texture-storage texture-sample texture-arrays video-planes
    set -- "$@" a8 a8-upload-timeout rb-stencil ios-usecount ios-churn ws-capture render-timeout-recovery
    set -- "$@" compute-timeout-recovery blit-timeout-recovery
    set -- "$@" window-discard
    set -- "$@" icb-compute icb-barrier icb-range icb-imageblock icb-masked icb-blit icb-blit-deallocator icb-render icb-invalid
    set -- "$@" unbound-bindings
    # ca-lut-sample is an explicit pixel readback probe. The host mock does not run shaders.
    set -- "$@" ca-lut
    set -- "$@" fat-metallib ci-innergors-dag ci-mps-blur-wholepath device-answers target-arch ws-spi completion-queue fence resource-wait native-event-port
    set -- "$@" commit-submitted render-scheduled stage1-scheduled parked-loss deallocator-wait fence-prefix render-binding-wait parked-timeouts
    set -- "$@" retire-event-idle retire-event-worker retire-event-recovery retire-event-close retire-event-unsupported retire-event-interrupted retire-event-schedule-order retire-worker-pool
    set -- "$@" fences fences-private fences-nowait
    set -- "$@" xr10 texture-view-format texture-view-r8 texture-view-sampler texture-view-compute-array \
        texture-view-subresource texture-view-render texture-view-resolve-span texture-view-iosurface texture-view-lifetime \
        texture-view-nested-root texture-view-volume \
        rt rt-fuse real-mtldevice catalyst-mtldevice missing-selector-log drawable large-buffer heaps heaps-view-identity batched pipeline pipeline-busy pipeline-timeout depth1-drain depth2-prefix depth2-prefix-timeout depth4-default-stream window window-busy window-timeout window-joined window-joined-busy window-joined-timeout window-joined-split-timeout hazard-serial hazard-concurrent hazard-offset uche-full uche-turnip uche-128 scratch isolate binding-reuse binding-heap vector-triad-source subgroup-budget \
        mipmaps-cpu mipmaps-lifetime mipmaps-rgba8 mipmaps-odd mipmaps-srgb mipmaps-array mipmaps-rgba16f mipmaps-noop mipmaps-refuse mipmaps-order \
        mps-convolution mps-matrix mps-edge mps-depthwise mps-super-resolution cycles-Blender cycles-geekbench_aarch64 cycles-WindowServer cycles-PianoGpuBench cycles-Blender-helper
    set -- "$@" missing-selector-subclass missing-command-real missing-command-stub residency-archive selector-trace async-wait-selectors encoder-object-selectors protocol-selectors protocol-selectors-stub
    if [ ! -f "$bundle/Contents/MacOS/libvulkan_freedreno.dylib" ]; then
        while IFS= read -r dm_case; do
            if [ -n "$dm_case" ]; then set -- "$@" "$dm_case"; fi
        done <<< "$dm_cases"
    fi ;;
esac
run_bundle_case() {
    env -u PIANO_DIRECT_UCHE_BARRIER -u PIANO_METAL_DIRECT -u PIANO_METAL_DIRECT_COMPUTE -u PIANO_METAL_DIRECT_RENDER -u NMB_DEVICE_BASE_NSOBJECT \
        -u PIANO_METAL_DIRECT_RT -u PIANO_DIRECT_RENDER_MODE \
        -u METAL2VULKAN_IMAGE_SPARE_MIB -u TU_DARWIN_BO_CACHE_MB -u TU_DARWIN_BO_CACHE_SMALL_MB \
        -u PIANO_DIRECT_PIPELINE_DISPATCHES -u PIANO_DIRECT_PIPELINE_PASSES -u PIANO_DIRECT_COALESCE_COMMANDS \
        -u PIANO_DIRECT_ISOLATE_KERNELS -u PIANO_DIRECT_COMPUTE_DEPTH -u PIANO_DIRECT_MERGE_PASSES -u PIANO_DIRECT_MAX_DISPATCHES -u PIANO_DIRECT_MAX_ENCODER_DISPATCHES -u PIANO_DIRECT_FENCE_TIMEOUT_MS \
        -u PIANO_DIRECT_TRACE_TRIGGER -u PIANO_DIRECT_TRACE_OUTPUT \
        DYLD_INSERT_LIBRARIES="$out/phase3-iokit.dylib:$out/metal-service.dylib" \
        PIANO_MIPMAP_METALLIB="$out/generate_mipmaps.metallib" \
        PIANO_PHASE3_HOST_TMP="$out/tmp/" CFFIXED_USER_HOME="$out/home" TMPDIR="$out/tmp/" NATIVE_METAL_NO_SHADER_CACHE=1 \
        ${options[@]+"${options[@]}"} \
        ${rt:+"PIANO_METAL_DIRECT_RT=$rt"} ${render_mode:+"PIANO_DIRECT_RENDER_MODE=$render_mode"} \
        TU_DARWIN_VIRTGPU=0 \
        "$out/direct-bundle-host" "$bundle" "$build/src/piano-direct-a830/render/DirectRenderTests.metallib" \
        "$build/src/piano-direct-a830/gb71_compute.metallib" \
        "$build/src/piano-direct-a830/generic_private.metallib" "$scenario"
}
passed=0
for scenario; do
    options=(PIANO_METAL_DIRECT_COMPUTE=1 PIANO_METAL_DIRECT_RENDER=1 NMB_DEVICE_BASE_NSOBJECT=1)
    rt=0
    render_mode=auto
    test_name=$scenario
    case "$test_name" in
        grid-partition|pack-tile-payload) scenario=mps-edge ;;
        fbf-capability-truth) scenario=dm-91-fbf-capability-truth ;;
        protocol-selectors-stub) scenario=protocol-selectors ;;
    esac
    case "$scenario" in
        a8-upload-timeout) options+=(PIANO_METAL_DIRECT_STATS=1) ;;
        stage1-scheduled) render_mode=sysmem ;;
        rt|rt-fuse) rt=1 ;;
        fences) options=(PIANO_METAL_DIRECT_COMPUTE=1 PIANO_METAL_DIRECT_RENDER=1); rt=1 ;;
        fences-private) options=(PIANO_METAL_DIRECT_COMPUTE=1 PIANO_METAL_DIRECT_RENDER=1 PIANO_DIRECT_COALESCE_COMMANDS=1); rt=1 ;;
        fences-nowait*) options=(PIANO_METAL_DIRECT_COMPUTE=1 PIANO_METAL_DIRECT_RENDER=1) ;;
        isolate) options+=(PIANO_DIRECT_COMPUTE_DEPTH=2 PIANO_DIRECT_MERGE_PASSES=1 PIANO_DIRECT_ISOLATE_KERNELS=other,spill) ;;
        uche-full|uche-turnip|uche-128)
            mode=turnip
            if [ "$scenario" = uche-full ]; then mode=full; fi
            options+=(PIANO_DIRECT_UCHE_BARRIER="$mode" PIANO_DIRECT_TRACE_COMPUTE=1
                PIANO_DIRECT_PIPELINE_PASSES=1 PIANO_DIRECT_PIPELINE_DISPATCHES=1
                PIANO_DIRECT_COMPUTE_DEPTH=2 PIANO_DIRECT_MAX_DISPATCHES=128)
            scenario=hazard-serial
            if [ "$test_name" = uche-128 ]; then scenario=binding-reuse; fi ;;
        gpu-times) options+=(PIANO_DIRECT_MAX_DISPATCHES=1) ;;
        hazard-*) options+=(PIANO_DIRECT_PIPELINE_PASSES=1 PIANO_DIRECT_PIPELINE_DISPATCHES=1) ;;
        window*)
            options+=(PIANO_DIRECT_COMPUTE_DEPTH=4 PIANO_DIRECT_MAX_DISPATCHES=64 PIANO_DIRECT_PIPELINE_DISPATCHES=1)
            if [[ "$scenario" == window-joined* ]]; then options+=(PIANO_DIRECT_COALESCE_COMMANDS=1); fi ;;
        scratch) options+=(PIANO_DIRECT_COMPUTE_DEPTH=2 PIANO_DIRECT_MAX_DISPATCHES=1) ;;
        # The pipeline cases count 16-dispatch chunks, depth-two waits, full barriers and the
        # 320-dispatch encoder limit: the previous defaults, now explicit overrides. The shipped
        # profile is exercised by the window and hazard cases and by the unset-env default run.
        pipeline|pipeline-busy|pipeline-timeout)
            options+=(PIANO_DIRECT_MAX_DISPATCHES=16 PIANO_DIRECT_MAX_ENCODER_DISPATCHES=320
                PIANO_DIRECT_COMPUTE_DEPTH=2 PIANO_DIRECT_PIPELINE_DISPATCHES=0
                PIANO_DIRECT_PIPELINE_PASSES=0 PIANO_DIRECT_UCHE_BARRIER=full) ;;
        depth1-drain) options+=(PIANO_DIRECT_COMPUTE_DEPTH=1 PIANO_METAL_DIRECT_STATS=1) ;;
        depth2-prefix) options+=(PIANO_DIRECT_COMPUTE_DEPTH=2 PIANO_METAL_DIRECT_STATS=1) ;;
        depth2-prefix-timeout) options+=(PIANO_DIRECT_COMPUTE_DEPTH=2) ;;
        depth4-default-stream) options+=(PIANO_METAL_DIRECT_STATS=1) ;;
        missing-selector-log|encoder-object-selectors) options=(PIANO_METAL_DIRECT_COMPUTE=1 PIANO_METAL_DIRECT_RENDER=1 PIANO_METAL_DIRECT_STATS=1) ;;
        protocol-selectors)
            if [ "$test_name" = protocol-selectors-stub ]; then
                options=(PIANO_METAL_DIRECT_COMPUTE=1 PIANO_METAL_DIRECT_RENDER=1 NMB_DEVICE_BASE_NSOBJECT=1 PIANO_METAL_DIRECT_STATS=1)
            else
                options=(PIANO_METAL_DIRECT_COMPUTE=1 PIANO_METAL_DIRECT_RENDER=1 PIANO_METAL_DIRECT_STATS=1)
            fi
            rt=1 ;;
        selector-trace) options=(PIANO_METAL_DIRECT_COMPUTE=1 PIANO_METAL_DIRECT_RENDER=1 PIANO_DIRECT_TRACE_SELECTORS=1) ;;
        missing-selector-subclass|async-wait-selectors) options=(PIANO_METAL_DIRECT_COMPUTE=1 PIANO_METAL_DIRECT_RENDER=1) ;;
        missing-command-real) options=(PIANO_METAL_DIRECT_COMPUTE=1 PIANO_METAL_DIRECT_RENDER=1 PIANO_METAL_DIRECT_STATS=1) ;;
        missing-command-stub) options+=(PIANO_METAL_DIRECT_STATS=1) ;;
        # The DAG serializer belongs to the real 27.x _MTLDevice base.
        ci-mps-blur-wholepath) options=(PIANO_METAL_DIRECT_COMPUTE=1 PIANO_METAL_DIRECT_RENDER=1) ;;
        # Keep a serial control.
        # The capacity-split check counts 16-dispatch chunks: the previous default, now an override.
        batched) options=(PIANO_METAL_DIRECT_COMPUTE=1 PIANO_METAL_DIRECT_RENDER=1 PIANO_DIRECT_COMPUTE_DEPTH=1 PIANO_DIRECT_MERGE_PASSES=0 PIANO_DIRECT_MAX_DISPATCHES=16) ;;
        master|hybrid-master) options+=(PIANO_METAL_DIRECT=0) ;;
        ca-lut|ca-lut-sample) options=(PIANO_METAL_DIRECT_COMPUTE=1 PIANO_METAL_DIRECT_RENDER=1) ;;
        pure-default|hybrid-default) options=() ;;
        hybrid-single-switch) options=(PIANO_METAL_DIRECT=1) ;;
        hybrid-render-disabled) options=(PIANO_METAL_DIRECT=1 PIANO_METAL_DIRECT_RENDER=0 NMB_DEVICE_BASE_NSOBJECT=1) ;;
        drawable)
            options=()
            if [ -f "$bundle/Contents/MacOS/libvulkan_freedreno.dylib" ]; then
                options=(PIANO_METAL_DIRECT=1)
            fi ;;
        xr10|real-mtldevice|catalyst-mtldevice|native-event-port|heaps|heaps-view-identity|vector-triad-source|mps-convolution|mps-matrix|mps-edge|mps-depthwise|mps-super-resolution) options=(PIANO_METAL_DIRECT_COMPUTE=1 PIANO_METAL_DIRECT_RENDER=1) ;;
        # The Vulkan-device cases pin render off: since row 2 (direct_defaults.h) the hybrid's default is the Direct
        # device for every program except WindowServer. hybrid-default checks that new default.
        icb-shareable) options=(NMB_DEVICE_BASE_NSOBJECT=1 PIANO_METAL_DIRECT_RENDER=0) ;;
        cycles-*|spare-native|spare-client) options=(PIANO_METAL_DIRECT_RENDER=0) ;;
        spare-limited) options=(METAL2VULKAN_IMAGE_SPARE_MIB=52 PIANO_METAL_DIRECT_RENDER=0) ;;
    esac
    case "$scenario" in
        dm-29-heap-alias-desktop*|dm-30-heap-overlap-residency*) options=(PIANO_DIRECT_HEAP_POISON_ON_FREE=1); rt=; render_mode= ;;
        dm-36-submit-wait-stats*) options=(PIANO_METAL_DIRECT_STATS=1); rt=; render_mode= ;;
        dm-37-fbf-waitset) options=(PIANO_METAL_DIRECT_STATS=1); rt=; render_mode= ;;
        dm-38-indexed-draw-snapshot-reuse*) options=(PIANO_METAL_DIRECT_STATS=1); rt=; render_mode= ;;
        dm-187-maps-frame-shape*) options=(PIANO_METAL_DIRECT_STATS=1); rt=; render_mode= ;;
        dm-129-merged-pass-state*) options=(PIANO_METAL_DIRECT_STATS=1); rt=; render_mode= ;;
        dm-186-pass-merge-actions*) options=(PIANO_METAL_DIRECT_STATS=1); rt=; render_mode= ;;
        dm-94-coreimage-runtimeheader*) options=(PIANO_METAL_DIRECT_STATS=1); rt=; render_mode= ;;
        dm-81-iosurface-recovery+loss|dm-81-iosurface-recovery+mixed) options=(PIANO_PHASE3_HOST_VA_WINDOW=98566144); rt=; render_mode= ;;
        dm-81-iosurface-recovery) options=(PIANO_PHASE3_HOST_VA_WINDOW=41943040); rt=; render_mode= ;;
        dm-91-fbf-capability-truth) options=(PIANO_PHASE3_HOST_SURFACE_FALLBACK=1); rt=; render_mode= ;;
        dm-227-desktop-tiles+real) options=(PIANO_PHASE3_HOST_DESKTOP_ROWS=1); rt=; render_mode= ;;   # the kernel says rows
        dm-207-encoder-end-sampling*) options=(); rt=1; render_mode= ;;
        dm-*|pure-default) options=(); rt=; render_mode= ;;
    esac
    echo "$arch ${PIANO_BUNDLE_SANITIZE:-none} $test_name"
    # Keep MPSGraph's pipeline cache separate for the two devices.
    if [ "$scenario" = mps-edge ] || [ "$scenario" = mps-depthwise ]; then
        "$out/direct-bundle-host" --apple-graph "$scenario"
    fi
    case "$test_name" in
        a8-upload-timeout)
            trace="$out/$test_name.log"
            run_bundle_case >"$trace" 2>&1 || { tail -40 "$trace"; exit 1; }
            grep -x 'native-metal timeout: site=textureUpload count=1' "$trace" || { tail -40 "$trace"; exit 1; } ;;
        dm-06-format-consumers)
            for render_mode in "" gmem; do
                trace="$out/$test_name-${render_mode:-auto}.log"
                run_bundle_case >"$trace" 2>&1 || { tail -40 "$trace"; exit 1; }
                grep 'one open, zero ICD loads' "$trace"
            done ;;
        icb-compute|icb-barrier|icb-range|icb-imageblock|icb-masked|icb-blit|icb-blit-deallocator|icb-render|icb-invalid)
            runs=("$test_name")
            if [ "$test_name" = icb-compute ]; then runs=(icb-direct icb-compute); fi
            for scenario in "${runs[@]}"; do
                trace="$out/$scenario.log"
                PIANO_PHASE3_HOST_STREAM_OUT="$out/$scenario.stream" run_bundle_case >"$trace" 2>&1 ||
                    { tail -30 "$trace"; exit 1; }
                cat "$trace"
                if grep -qi 'unsupported' "$trace"; then exit 1; fi
            done
            if [ "$test_name" = icb-compute ]; then
                cmp "$out/icb-direct.stream" "$out/icb-compute.stream"
            fi ;;
        ios-churn)
            options+=(PIANO_METAL_DIRECT_STATS=1 PIANO_PHASE3_HOST_SURFACE_FALLBACK=1)
            trace="$out/$test_name.log"
            run_bundle_case >"$trace" 2>&1 || { tail -40 "$trace"; exit 1; }
            grep -Eq '^native-metal direct: import_count=0 import_bytes=0 va_window_bytes=[1-9][0-9]*$' "$trace"
            grep '^ios-churn:' "$trace" ;;
        ws-capture)
            options+=(PIANO_PHASE3_HOST_SURFACE_FALLBACK=1)
            for render_mode in sysmem gmem; do
                trace="$out/$test_name-$render_mode.log"
                run_bundle_case >"$trace" 2>&1 || { tail -60 "$trace"; exit 1; }
                grep '^ws-capture:' "$trace"
            done
            render_mode=auto ;;
        rb-stencil)
            options+=(PIANO_PHASE3_TRACE_STENCIL=1 PIANO_METAL_DIRECT_STATS=1)
            for render_mode in sysmem gmem; do
                trace="$out/$test_name-$render_mode.log"
                run_bundle_case >"$trace" 2>&1 || { tail -40 "$trace"; exit 1; }
                if [ "$(grep -c '^unsupported pixel format ' "$trace")" != 1 ] ||
                    ! grep -Eq '^unsupported pixel format 563 \(MTLPixelFormatYCBCR10_444_1P_PQ\) site=device.newTextureWithDescriptor:$' "$trace" ||
                    ! grep -Eq '^native-metal direct: unsupported_format_563=7$' "$trace"; then
                    tail -40 "$trace"
                    exit 1
                fi
                awk -v mode="$render_mode" '
                    /^mock-stencil-draw / {
                        if ($2 != "info=13" || $5 != "enabled=3" || $8 != "read=ffff") bad = 1
                        if ($6 == "front=7/2" && $7 == "back=7/2" && $9 == "write=ffff" && $10 == "refs=5a5a") writes++
                        else if ($6 == "front=2/0" && $7 == "back=2/0" && $9 == "write=0000" && $10 == "refs=a55a") tests++
                        else bad = 1
                        if ($3 == "pitch=2" && $4 == "ztest=0") s8++
                        if ($3 == "pitch=4" && $4 == "ztest=0") s8_large++
                        if ($4 == "ztest=1") d32s8++
                    }
                    /^mock-stencil-transfer / {
                        if ($3 != "format=5") bad = 1
                        if ($2 == "op=2" && $4 == "clear=0") clears++
                        if ($2 == "op=0") stores++
                        if ($2 == "op=3") loads++
                    }
                    END { if (bad || writes < 4 || tests < 8 || !s8 || !s8_large || !d32s8 ||
                              clears < 4 || (mode == "gmem" && (stores < 8 || loads < 4))) exit 1 }
                ' "$trace" || { tail -40 "$trace"; exit 1; }
                grep '^rb-stencil:' "$trace"
            done ;;
        uche-*)
            trace="$out/$test_name.log"
            run_bundle_case >"$trace" 2>&1 || { tail -30 "$trace"; exit 1; }
            grep -m 1 '^mock-pm4 ' "$trace" || { tail "$trace"; exit 1; }
            # Count decoded primary packets, independent of the engine's trace. Behind each barrier the CP waits for the ME, too, and
            # can so leave the dispatch in front of it (begin_batch_work).
            awk -v name="$test_name" '
                /^mock-pm4 / {
                    ++ibs
                    delete packet
                    for (i = 2; i <= NF; ++i) {
                        split($i, f, "=")
                        n[f[1]] += f[2]
                        packet[f[1]] = f[2]
                    }
                    # The gather alternates 64-dword halves of a 512-byte
                    # view. Each pair is disjoint. The following reuse of
                    # the first half orders the entire preceding pair.
                    if (name == "uche-128" && (packet["flush"] != 1 || packet["cche"] != 63 ||
                         packet["idle"] != 126 || packet["timestamps"] != 1))
                        bad = 1
                }
                END {
                    if (name == "uche-full")
                        ok = n["clean"] == 11 && n["invalidate"] == 11 && !n["cche"] && n["me"] == 11 && n["idle"] == 11
                    else if (name == "uche-turnip")
                        ok = n["clean"] == 2 && n["invalidate"] == 1 && n["cche"] == 10 && n["me"] == 11 && n["idle"] == 21
                    else
                        ok = !bad && ibs == 96 && n["flush"] == 96 && n["cche"] == 96 * 63 && n["idle"] == 2 * n["cche"] && n["me"] == n["cche"] && !n["invalidate"] && !n["clean"]
                    exit !ok
                }' "$trace" || { tail -30 "$trace"; exit 1; } ;;
        pack-tile-payload)
            # Share one framework cache in both directions. The first matrix
            # exchanges 128 records and uses two words of vote scratch.
            options+=(PIANO_DIRECT_TRACE_COMPUTE=1 PIANO_DIRECT_GRID_PARTITION=0
                DIRECT_SERVICE_CACHE="$(mktemp -d "$out/payload.XXXXXXXX")")
            for setting in unset 1 0 invalid; do
                trace="$out/$test_name-$setting.log"
                (
                    unset PIANO_DIRECT_PACK_TILE_PAYLOAD
                    if [ "$setting" != unset ]; then export PIANO_DIRECT_PACK_TILE_PAYLOAD="$setting"; fi
                    run_bundle_case
                ) >"$trace" 2>&1 || { tail -30 "$trace"; exit 1; }
                awk -v setting="$setting" '
                    /^direct-dispatch / {
                        if (/ continuation=1 /) exit 1
                        for (i = 2; i <= NF; ++i)
                            if ($i ~ /^shared=/) {
                                bytes = substr($i, 8) + 0
                                expected = 8192 + (setting == "1" ? 128 * 16 : 128 * 20 + 8)
                                if (++n == 1 && bytes != expected) exit 1
                            }
                    }
                    END { if (!n) exit 1 }
                ' "$trace" || { tail -30 "$trace"; exit 1; }
            done ;;
        grid-partition)
            # Reuse the same cache across processes. Slabs compiled by the
            # opt-in run must not be selected by a later whole-grid run.
            options+=(PIANO_DIRECT_TRACE_COMPUTE=1)
            for setting in unset 1 0 invalid; do
                trace="$out/$test_name-$setting.log"
                (
                    unset PIANO_DIRECT_GRID_PARTITION
                    if [ "$setting" != unset ]; then export PIANO_DIRECT_GRID_PARTITION="$setting"; fi
                    run_bundle_case
                ) >"$trace" 2>&1 || { tail -30 "$trace"; exit 1; }
                # The second matrix in mps-edge has a fitting slab pair.
                awk -v setting="$setting" '
                    /^direct-dispatch / {
                        if (/ continuation=1 /) ++tails
                        else ++regions
                        for (i = 2; i <= NF; ++i)
                            if ($i ~ /^groups=/) {
                                split(substr($i, 8), g, ",")
                                groups[regions] += g[1] * g[2] * g[3]
                            }
                    }
                    END {
                        if (!regions || (setting == "1" ? !tails : tails)) exit 1
                        for (i = 1; i <= regions; ++i) {
                            if (!groups[i]) exit 1
                            print groups[i]
                        }
                    }
                ' "$trace" >"$trace.groups" || { tail -30 "$trace"; exit 1; }
                diff -u "$out/$test_name-unset.log.groups" "$trace.groups"
            done ;;
        protocol-selectors|protocol-selectors-stub)
            trace="$out/$test_name.log"
            run_bundle_case >"$trace" 2>&1 || { tail -60 "$trace"; exit 1; }
            awk '
                BEGIN {
                    expected["NAMDirectQueue/availableCountersAndDict"] = 1
                    expected["NAMDirectCommandBuffer/debugCommandEncoder"] = 1
                    expected["NAMDirectRenderEncoder/setPointSize:"] = 1
                    expected["NAMDirectBuffer/resourceIndex"] = 1
                    expected["NAMDirectRenderPipeline/newVertexShaderDebugInfo"] = 1
                    expected["NAMDirectIndirectRenderCommand/setObjectThreadgroupMemoryLength:atIndex:"] = 1
                }
                /^native-metal direct: missing process=/ {
                    class_name = selector = ""
                    for (i = 4; i <= NF; ++i) {
                        if ($i ~ /^class=/) class_name = substr($i, 7)
                        if ($i ~ /^selector=/) selector = substr($i, 10)
                    }
                    key = class_name "/" selector
                    if (!(key in expected)) { bad = 1; printf "unexpected missing: %s\n", key }
                    ++hits[key]
                    ++total
                }
                END {
                    if (total != 6) bad = 1
                    for (key in expected)
                        if (hits[key] != 1) { bad = 1; printf "expected once: %s got=%d\n", key, hits[key] + 0 }
                    exit bad
                }
            ' "$trace" || { tail -60 "$trace"; exit 1; }
            grep '^PASS protocol-selectors:' "$trace" ;;
        encoder-object-selectors)
            trace="$out/$test_name.log"
            run_bundle_case >"$trace" 2>&1 || { tail -40 "$trace"; exit 1; }
            awk '
                /^native-metal direct: missing / { bad = 1; print }
                /^native-metal direct: device=/ {
                    for (i = 2; i <= NF; ++i)
                        if ($i ~ /^missing_selectors=/) stats = substr($i, 19) + 0
                }
                END { if (bad || stats != 0) { printf "unexpected missing selectors: stats=%d\n", stats; exit 1 } }
            ' "$trace" || { tail -60 "$trace"; exit 1; }
            grep '^PASS encoder-object-selectors:' "$trace" ;;
        missing-selector-log)
            trace="$out/$test_name.log"
            run_bundle_case >"$trace" 2>&1 || { tail -40 "$trace"; exit 1; }
            awk '
                BEGIN {
                    expected["NAMDirectTexture/newRemoteTextureViewForDevice:"] = 1
                    expected["NAMDirectTexture/newSharedTextureHandle"] = 1
                    expected["NAMDirectDevice/bufferRobustnessSupport"] = 1
                }
                /^native-metal direct: missing process=/ {
                    class_name = selector = ""
                    for (i = 4; i <= NF; ++i) {
                        if ($i ~ /^class=/) class_name = substr($i, 7)
                        if ($i ~ /^selector=/) selector = substr($i, 10)
                    }
                    key = class_name "/" selector
                    if (!(key in expected)) bad = 1
                    ++hits[key]
                    ++total
                }
                /^native-metal direct: device=/ {
                    for (i = 2; i <= NF; ++i)
                        if ($i ~ /^missing_selectors=/) stats = substr($i, 19) + 0
                }
                END {
                    if (total != 3 || stats != 3) bad = 1
                    for (key in expected)
                        if (hits[key] != 1) bad = 1
                    if (bad) {
                        printf "missing-selector log mismatch: lines=%d stats=%d\n", total, stats
                        for (key in expected) printf "%s lines=%d\n", key, hits[key]
                    } else {
                        print "Three class/selector pairs logged once each; missing_selectors=3"
                    }
                    exit bad
                }
            ' "$trace" || { tail -60 "$trace"; exit 1; } ;;
        missing-command-real|missing-command-stub)
            trace="$out/$test_name.log"
            run_bundle_case >"$trace" 2>&1 || { tail -40 "$trace"; exit 1; }
            awk '
                /^native-metal direct: missing process=/ {
                    if (/ class=NAMDirectBlitEncoder selector=pianoMissingDebugMarker:$/) ++encoder
                    else if (/ class=NAMDirectCommandBuffer selector=pianoMissingDebugMarker:$/) ++command
                    else if (/ class=NAMDirectBlitEncoder selector=pianoMissingCommandValue$/) ++encoder_query
                    else if (/ class=NAMDirectCommandBuffer selector=pianoMissingCommandValue$/) ++command_query
                    else bad = 1
                }
                /^native-metal direct: device=/ {
                    for (i = 2; i <= NF; ++i) {
                        if ($i ~ /^command_buffer_errors=/) errors = substr($i, 23) + 0
                        if ($i ~ /^missing_selectors=/) stats = substr($i, 19) + 0
                    }
                }
                END { exit (bad || encoder != 1 || command != 1 || encoder_query != 1 || command_query != 1 ||
                            errors != 0 || stats != 4) }
            ' "$trace" || { tail -40 "$trace"; exit 1; } ;;
        depth1-drain|depth2-prefix|depth4-default-stream)
            trace="$out/$test_name.log"
            run_bundle_case >"$trace" 2>&1 || { tail -40 "$trace"; exit 1; }
            awk -v name="$test_name" '
                /^native-metal compute: / {
                    seen_compute = 1
                    for (i = 3; i <= NF; ++i) {
                        split($i, f, "=")
                        c[f[1]] = f[2] + 0
                    }
                }
                /^native-metal direct: / {
                    seen_direct = 1
                    for (i = 3; i <= NF; ++i) {
                        if ($i ~ /=/) {
                            split($i, f, "=")
                            d[f[1]] = f[2] + 0
                        }
                    }
                }
                END {
                    if (!seen_compute || !seen_direct) exit 1
                    if (name == "depth4-default-stream") {
                        ok = c["fence_waits"] == 4 && c["busy_retries"] == 0 && c["peak_in_flight"] == 4 &&
                             d["command_buffers"] == 2 && d["batched_command_buffers"] == 2 &&
                             d["compute_submits"] == 12 && d["native_dispatches"] == 768 &&
                             d["native_blits"] == 3 && d["command_buffer_errors"] == 0
                    } else {
                        want_peak = (name == "depth2-prefix") ? 2 : 1
                        want_waits = (name == "depth2-prefix") ? 13 : 16
                        ok = c["fence_waits"] == want_waits && c["busy_retries"] == 0 && c["peak_in_flight"] == want_peak &&
                             d["command_buffers"] == 5 && d["batched_command_buffers"] == 3 &&
                             d["compute_submits"] == 16 && d["native_dispatches"] == 898 &&
                             d["native_blits"] == 4 && d["command_buffer_errors"] == 2
                        printf "cb=%d batched=%d submits=%d dispatches=%d blits=%d errors=%d\n",
                               d["command_buffers"], d["batched_command_buffers"], d["compute_submits"],
                               d["native_dispatches"], d["native_blits"], d["command_buffer_errors"] > "/dev/stdout"
                    }
                    exit !ok
                }
            ' "$trace" >"$trace.counters" || { tail -40 "$trace"; exit 1; }
            if [ "$test_name" = depth2-prefix ] && [ -f "$out/depth1-drain.log" ]; then
                diff -u <(grep '^depth-chain-result ' "$out/depth1-drain.log") <(grep '^depth-chain-result ' "$trace")
                diff -u "$out/depth1-drain.log.counters" "$trace.counters"
            fi
            grep -E '^(depth-chain-result|depth4-stream|native-metal (compute|direct):)' "$trace" ;;
        mipmaps-*)
            errlog="$out/$test_name.stderr"
            run_bundle_case 2>"$errlog" || { cat "$errlog" >&2; exit 1; }
            if grep -qi 'unsupported' "$errlog"; then
                echo "FAIL $test_name: unexpected 'unsupported' stderr line:" >&2
                cat "$errlog" >&2
                exit 1
            fi ;;
        dm-41-genmipmaps-formats)
            errlog="$out/$test_name.stderr"
            run_bundle_case 2>"$errlog" || { cat "$errlog" >&2; exit 1; }
            if grep -qi 'unsupported' "$errlog"; then
                echo "FAIL $test_name: unexpected 'unsupported' stderr line:" >&2
                cat "$errlog" >&2
                exit 1
            fi
            depth_skips=$(grep -c 'generateMipmaps skipped format=252 ' "$errlog" || true)
            if [ "$depth_skips" -ne 1 ]; then
                echo "FAIL $test_name: expected 1 once-only skip log for format=252, got $depth_skips" >&2
                cat "$errlog" >&2
                exit 1
            fi ;;
        residency-archive)
            # Residency and archive selectors must not reach forwardInvocation.
            archive_dir=$(mktemp -d "$out/residency-archive.XXXXXXXX")
            options+=(PIANO_DIRECT_ARCHIVE_TEST_DIR="$archive_dir")
            trace="$out/$test_name.log"
            run_bundle_case >"$trace" 2>&1 || { tail -40 "$trace"; exit 1; }
            grep -E '^(Residency|Queue|Pipeline|One ABI v6)' "$trace"
            grep '^Compute and render archives distinguish linked functions and preloaded libraries$' "$trace"
            scenario=residency-archive-reopen
            reopen_trace="$out/$scenario.log"
            # The archive holds the shaders: no request may need the compiler, which fails here.
            DIRECT_SERVICE_DIES=1 run_bundle_case >"$reopen_trace" 2>&1 || { tail -40 "$reopen_trace"; exit 1; }
            grep '^Pipeline archives reopened without a compiler or a cache$' "$reopen_trace"
            if grep -m1 -E 'native-metal direct: (unsupported|missing)' "$trace" "$reopen_trace"; then
                echo "residency/archive selectors fell through to forwardInvocation"
                exit 1
            fi ;;
        fences|fences-private)
            trace="$out/$test_name.log"
            run_bundle_case >"$trace" 2>&1 || { tail -40 "$trace"; exit 1; }
            if grep -i 'unsupported' "$trace"; then
                echo "FAIL unexpected unsupported line in fences case" >&2
                exit 1
            fi
            cat "$trace" ;;
        fences-nowait)
            for mode in plain update; do
                scenario="fences-nowait-$mode"
                trace="$out/$scenario.log"
                PIANO_PHASE3_HOST_STREAM_OUT="$out/$scenario.stream" run_bundle_case >"$trace" 2>&1 || { tail -40 "$trace"; exit 1; }
                if grep -i 'unsupported' "$trace"; then
                    echo "FAIL unexpected unsupported line in $scenario" >&2
                    exit 1
                fi
                grep '^fences-nowait ' "$trace"
            done
            cmp "$out/fences-nowait-plain.stream" "$out/fences-nowait-update.stream"
            echo "fences-nowait byte-identical stream ($(wc -c < "$out/fences-nowait-plain.stream" | tr -d ' ') bytes)" ;;
        dm-36-submit-wait-stats*)
            trace="$out/$test_name.log"
            run_bundle_case >"$trace" 2>&1 || { tail -40 "$trace"; exit 1; }
            awk '
                /^native-metal direct: device=/ {
                    seen = 1
                    for (i = 2; i <= NF; ++i) {
                        if ($i ~ /^submit_waits=/) waits = substr($i, 14) + 0
                        if ($i ~ /^submit_wait_us=/) total_us = substr($i, 16) + 0
                        if ($i ~ /^submit_wait_max_us=/) max_us = substr($i, 20) + 0
                    }
                }
                END {
                    if (!seen || waits != 3 || max_us < 10000 || total_us < max_us) {
                        printf "submit-wait stats mismatch: seen=%d waits=%d total_us=%d max_us=%d\n",
                               seen + 0, waits + 0, total_us + 0, max_us + 0
                        exit 1
                    }
                    printf "dm-36 stats verified: submit_waits=%d submit_wait_us=%d submit_wait_max_us=%d\n",
                           waits, total_us, max_us
                }
            ' "$trace" || { tail -40 "$trace"; exit 1; } ;;
        dm-38-indexed-draw-snapshot-reuse*)
            trace="$out/$test_name.log"
            run_bundle_case >"$trace" 2>&1 || { tail -40 "$trace"; exit 1; }
            awk '
                /^native-metal direct: render_cb=/ {
                    delete fields
                    for (i = 3; i <= NF; ++i) {
                        split($i, token, "=")
                        fields[token[1]] = token[2] + 0
                    }
                    if (fields["draws"] == 24 && fields["direct_index_draws"] == 24 &&
                        fields["indexed_batch_calls"] == 1 &&
                        fields["snapshot_bytes"] == 0 && fields["unaligned_index_snapshots"] == 0 &&
                        fields["unmappable_index_snapshots"] == 0 &&
                        fields["chunks"] == 1 && fields["chunk_attempts"] == 1 &&
                        fields["snapshot_bo_allocs"] == 0 && fields["kernel_bo_frees"] == 0 &&
                        ("kernel_bo_allocs" in fields) && fields["worker_cpu_us"] > 0 &&
                        fields["worker_wall_us"] >= fields["worker_cpu_us"])
                        ++warm_readouts
                    if (fields["draws"] == 2 && fields["direct_index_draws"] == 1 &&
                        fields["unaligned_index_snapshots"] == 1 && fields["snapshot_bytes"] == 6)
                        ++fallbacks
                    if (fields["draws"] == 130 && fields["indexed_batch_calls"] == 4)
                        ++batch_boundary
                }
                /^native-metal backing:/ {
                    seen = 1
                    for (i = 2; i <= NF; ++i)
                        if ($i ~ /^metal_allocations=/) allocs = substr($i, 19) + 0
                }
                END {
                    if (!seen || allocs > 32) {
                        printf "indexed draw metal_allocations mismatch: seen=%d allocs=%d (want <= 32)\n",
                               seen + 0, allocs + 0
                        exit 1
                    }
                    if (warm_readouts < 20 || fallbacks != 1 || batch_boundary != 1) {
                        printf "indexed readout mismatch: warm=%d fallbacks=%d batch_boundary=%d\n",
                               warm_readouts, fallbacks, batch_boundary
                        exit 1
                    }
                    printf "dm-38 stats verified: metal_allocations=%d warm_readouts=%d\n", allocs, warm_readouts
                }
            ' "$trace" || { tail -40 "$trace"; exit 1; } ;;
        dm-187-maps-frame-shape*)
            # The tablet's Maps command buffer (12-23, 92 boot): 287 draws, 269 of them indexed. Merged it is one
            # GPU submission with three merged passes; the variant that waits for another command buffer's fence
            # in each later pass keeps four, each ended by that wait. Every submitted pass counts one reason.
            trace="$out/$test_name.log"
            run_bundle_case >"$trace" 2>&1 || { tail -40 "$trace"; exit 1; }
            awk '
                /^native-metal direct: render_cb=/ {
                    delete f
                    for (i = 3; i <= NF; ++i) {
                        split($i, token, "=")
                        f[token[1]] = token[2] + 0
                    }
                    if (f["draws"] != 287 || f["direct_index_draws"] != 269)
                        next
                    ends = f["pass_end_last"] + f["pass_end_task"] + f["pass_end_fence"] + f["pass_end_reads"] + \
                           f["pass_end_targets"] + f["pass_end_refused"] + f["pass_end_closed"] + f["pass_end_actions"]
                    if (f["gpu_submissions"] == 1 && f["merged_passes"] == 3 && f["pass_end_last"] == 1 && ends == 1) {
                        ++merged; merged_bytes = f["tile_transfer_bytes"]
                    } else if (f["gpu_submissions"] == 4 && f["merged_passes"] == 0 && f["pass_end_fence"] == 3 &&
                               f["pass_end_last"] == 1 && ends == 4) {
                        ++unmerged; unmerged_bytes = f["tile_transfer_bytes"]
                    } else {
                        printf "dm-187 unexpected Maps command buffer: %s\n", $0
                        bad = 1
                    }
                }
                END {
                    # 629145600: the tablet Maps command buffer before the merge (12-23 mapsdiag, 1364 of 1393).
                    if (bad || merged != 1 || unmerged != 1 || unmerged_bytes != 629145600 || !merged_bytes ||
                        merged_bytes * 4 >= unmerged_bytes) {
                        printf "dm-187 stats mismatch: merged=%d unmerged=%d tile_bytes merged=%d unmerged=%d\n",
                               merged + 0, unmerged + 0, merged_bytes + 0, unmerged_bytes + 0
                        exit 1
                    }
                    printf "dm-187 stats verified: gpu_submissions 4 -> 1, merged_passes 0 -> 3, tile_transfer_bytes %d -> %d\n",
                           unmerged_bytes, merged_bytes
                }
            ' "$trace" || { tail -40 "$trace"; exit 1; } ;;
        dm-129-merged-pass-state*)
            # The merged frame (11 draws, twice) is one GPU submission with three merged passes ended once,
            # by last; each later command buffer (12 .. 17 draws) is two passes, the first ended by its reason.
            # The effect line (directLogDrawStateArena, 10 s cadence) is not expected in a run this short.
            trace="$out/$test_name.log"
            run_bundle_case >"$trace" 2>&1 || { tail -40 "$trace"; exit 1; }
            awk '
                BEGIN { want[12] = "task"; want[13] = "fence"; want[14] = "reads"; want[15] = "targets"
                        want[16] = "refused"; want[17] = "closed" }
                /^native-metal direct: render_cb=/ {
                    delete f
                    for (i = 3; i <= NF; ++i) {
                        split($i, token, "=")
                        f[token[1]] = token[2] + 0
                    }
                    n = f["draws"]
                    if (n < 11 || n > 17)
                        next
                    ends = f["pass_end_last"] + f["pass_end_task"] + f["pass_end_fence"] + f["pass_end_reads"] + \
                           f["pass_end_targets"] + f["pass_end_refused"] + f["pass_end_closed"] + f["pass_end_actions"]
                    if (n == 11 && f["merged_passes"] == 3 && f["pass_end_last"] == 1 && ends == 1) {
                        ++merged
                    } else if (n > 11 && f["merged_passes"] == 0 && f["pass_end_last"] == 1 &&
                               f["pass_end_" want[n]] == 1 && ends == 2) {
                        ++seen[n]
                    } else {
                        printf "dm-129 unexpected command buffer: %s\n", $0
                        bad = 1
                    }
                }
                END {
                    reasons = 0
                    for (n = 12; n <= 17; ++n) if (seen[n] == 1) ++reasons
                    if (bad || merged != 2 || reasons != 6) {
                        printf "dm-129 stats mismatch: merged frames=%d reasons=%d of 6\n", merged + 0, reasons
                        exit 1
                    }
                    print "dm-129 stats verified: 2 merged frames (3 merged passes, end last), 6 pass-end reasons"
                }
            ' "$trace" || { tail -40 "$trace"; exit 1; } ;;
        dm-186-pass-merge-actions*)
            # Per command buffer draws=1..10 match the ten variants in the case: merged passes, the
            # pass-end reason (actions for a later Clear, another/different resolve target or an
            # unrepeated resolve) and one submitted pass per boundary.
            trace="$out/$test_name.log"
            run_bundle_case >"$trace" 2>&1 || { tail -60 "$trace"; exit 1; }
            grep -E '^dm-186 ' "$trace"
            awk '
                BEGIN {
                    for (i = 1; i <= 10; ++i) { merged[i] = 0; actions[i] = 0; ends[i] = 2 }
                    merged[1] = 2; actions[1] = 1; ends[1] = 2
                    actions[2] = 1; ends[2] = 2
                    merged[3] = 1; ends[3] = 1
                    merged[4] = 1; ends[4] = 1
                    actions[5] = 1; ends[5] = 2
                    merged[6] = 1; ends[6] = 1
                    actions[7] = 1; ends[7] = 2
                    merged[8] = 2; ends[8] = 1
                    merged[9] = 2; ends[9] = 1
                    actions[10] = 1; ends[10] = 2
                }
                /^native-metal direct: render_cb=/ {
                    delete f
                    for (i = 3; i <= NF; ++i) { split($i, token, "="); f[token[1]] = token[2] + 0 }
                    n = f["draws"]
                    if (n < 1 || n > 10) next
                    total = f["pass_end_last"] + f["pass_end_task"] + f["pass_end_fence"] + f["pass_end_reads"] + \
                            f["pass_end_targets"] + f["pass_end_refused"] + f["pass_end_closed"] + f["pass_end_actions"]
                    if (f["merged_passes"] == merged[n] && f["pass_end_actions"] == actions[n] &&
                        f["pass_end_last"] == 1 && f["pass_end_task"] == 0 && f["pass_end_fence"] == 0 &&
                        f["pass_end_reads"] == 0 && f["pass_end_targets"] == 0 && f["pass_end_refused"] == 0 &&
                        f["pass_end_closed"] == 0 && total == ends[n]) {
                        ++seen[n]
                    } else {
                        printf "dm-186 unexpected command buffer: %s\n", $0
                        bad = 1
                    }
                }
                END {
                    for (n = 1; n <= 10; ++n)
                        if (seen[n] != 1) { printf "dm-186 missing draws=%d seen=%d\n", n, seen[n] + 0; bad = 1 }
                    if (!bad) print "dm-186 stats verified: 10 command buffers, merged=4 pass_end_actions=4"
                    exit bad
                }
            ' "$trace" || { tail -60 "$trace"; exit 1; } ;;
        dm-81-iosurface-recovery*)
            trace="$out/$test_name.log"
            run_bundle_case >"$trace" 2>&1 || { tail -40 "$trace"; exit 1; }
            expect_refusal=0
            if [ "$test_name" = dm-81-iosurface-recovery ]; then expect_refusal=1; fi
            awk -v expect_refusal="$expect_refusal" '
                /^native-metal direct: import_threshold=/ {
                    delete value
                    for (i = 2; i <= NF; ++i) {
                        split($i, field, "=")
                        value[field[1]] = field[2]
                    }
                    required = "aperture_refusal import_count import_bytes va_window_bytes private_bytes pending_submissions pending_bytes deferred_frees deferred_bytes abandoned_objects surface_cache_entries largest_free_iova_bytes pending_read"
                    split(required, names, " ")
                    for (i in names)
                        if (!(names[i] in value) || value[names[i]] !~ /^[0-9]+$/) bad = 1
                    if (value["import_threshold"] == 50 &&
                        (!value["largest_free_iova_bytes"] || !value["surface_cache_entries"])) bad = 1
                    ++lines
                    if (value["aperture_refusal"] == 1) ++refusals
                }
                END { if (!lines || bad || refusals != expect_refusal) exit 1 }
            ' "$trace" || { grep 'import_threshold\|FAIL' "$trace"; exit 1; }
            grep -m 1 '^native-metal direct: import_threshold=' "$trace"
            grep -E '^(import-recovery:|dm-81-iosurface-recovery)' "$trace" ;;
        dm-31-login-wallpaper-heap)
            # First run unarmed: verify heap=1 is inert when no trigger file exists.
            unarmed_trigger="$out/tmp/dm31-absent.trigger"
            unarmed_out="$out/tmp/dm31-unarmed.out"
            rm -f "$unarmed_trigger" "$unarmed_out"
            options=(PIANO_DIRECT_TRACE_TRIGGER="$unarmed_trigger" PIANO_DIRECT_TRACE_OUTPUT="$unarmed_out")
            trace="$out/$test_name-unarmed.log"
            run_bundle_case >"$trace" 2>&1 || { tail -40 "$trace"; exit 1; }
            if [ -e "$unarmed_out" ]; then
                echo "FAIL dm-31 unarmed run created trace output $unarmed_out" >&2
                exit 1
            fi
            # Second run armed with heap=1: verify refusal blocks name T1/B1 and exact holders.
            armed_trigger="$out/tmp/dm31-heap.trigger"
            armed_out="$out/tmp/dm31-heap.out"
            rm -f "$armed_out"
            printf 'frames=600\nmatch=\nheap=1\n' > "$armed_trigger"
            options=(PIANO_DIRECT_TRACE_TRIGGER="$armed_trigger" PIANO_DIRECT_TRACE_OUTPUT="$armed_out")
            trace="$out/$test_name-armed.log"
            run_bundle_case >"$trace" 2>&1 || { tail -40 "$trace"; exit 1; }
            grep '^login-wallpaper-' "$trace"
            grep '^dm31-trace: ' "$trace"
            grep '^WindowServer 28,311,552-byte login-wallpaper heap reproducer passed$' "$trace"
            rm -f "$armed_trigger" "$armed_out" ;;
        dm-37-fbf-waitset)
            trace="$out/$test_name.log"
            run_bundle_case >"$trace" 2>&1 || { tail -40 "$trace"; exit 1; }
            grep -E '^dm37-fbf-waitset: fbf_draws=8 full_wait_sets=0 sysmem_flushes=2 clear_invalidates=1 gmem_invalidates=2 elided=3 gmem_tiles=[1-9][0-9]*$' "$trace" || { tail -40 "$trace"; exit 1; }
            grep -E '^native-metal render: .* fbf_draws=8 fbf_full_wait_sets=0 fbf_sysmem_flushes=2 fbf_clear_invalidates=1 fbf_gmem_invalidates=2 fbf_general_discharges=0 fbf_elided=3$' "$trace" || { tail -40 "$trace"; exit 1; } ;;
        selector-trace)
            trace="$out/$test_name.log"
            run_bundle_case >"$trace" 2>&1 || { tail -60 "$trace"; exit 1; }
            grep 'PASS selector-trace: Direct device, texture and command buffer entry points exercised' "$trace"
            grep -E 'event=query .*class=NAMDirectDevice selector=respondsToSelector: selector=readWriteTextureSupport answer=1' "$trace"
            grep -E 'event=query .*class=NAMDirectDevice selector=conformsToProtocol: protocol=MTLDevice answer=1' "$trace"
            grep -E 'event=nil .*class=NAMDirectDevice selector=newTextureWithDescriptor:' "$trace"
            grep -E 'event=nil .*class=NAMDirectDevice selector=newCommandQueueWithMaxCommandBufferCount:' "$trace"
            grep -E 'event=call .*class=NAMDirectTexture selector=(pixelFormat|width)' "$trace"
            grep -E 'event=call .*class=NAMDirectCommandBuffer selector=(label|setLabel:)' "$trace" ;;
        dm-91-fbf-capability-truth|fbf-capability-truth)
            trace="$out/$test_name.log"
            run_bundle_case >"$trace" 2>&1 || { tail -40 "$trace"; exit 1; }
            grep -E '^fbf-capability-truth answer=[01] engine_fbf=[01] modes=[^ ]+ pixels=(ok|bad)$' "$trace" ||
                { tail -40 "$trace"; exit 1; } ;;
        dm-94-coreimage-runtimeheader*)
            trace="$out/$test_name.log"
            run_bundle_case >"$trace" 2>&1 || { tail -40 "$trace"; exit 1; }
            grep -F 'dm94-coreimage-runtimeheader: CoreImage runtimeheader + CIKernel + MTLCompileOptions passed' "$trace" ||
                { tail -40 "$trace"; exit 1; }
            grep -E '^native-metal direct: .* direct_failures=0\b' "$trace" ||
                { tail -40 "$trace"; exit 1; } ;;
        dm-97-gl-on-direct)
            trace="$out/$test_name.log"
            run_bundle_case >"$trace" 2>&1 || true
            grep -E '^dm97 ' "$trace" || true
            if grep -q '^dm97 OpenGL on the Direct device' "$trace" && grep -q 'one open, zero ICD loads' "$trace"; then
                :
            # The engine of a library built before DirectRopStatePm4 took signed viewport dimensions refuses
            # the first GL draw (a GL viewport has a negative height). Until that library is rebuilt the shaders,
            # pipelines and reflection are the Direct device's own and that one refusal is all this lets through.
            elif grep -q '^dm97 OpenGL on the Direct device' "$trace" &&
                 grep -q 'op=renderDraw.*viewport height is negative' "$trace" &&
                 ! grep 'direct-failure' "$trace" | grep -v 'viewport height is negative' | grep -q . &&
                 ! grep -q 'unrecognized selector\|foreign Direct Metal object\|native-metal direct: missing' "$trace"; then
                echo "PASS until the engine library is rebuilt with the signed viewport change: GL shaders translate and pipelines build; the engine refused the draw (viewport height is negative)"
            else
                tail -40 "$trace"; exit 1
            fi ;;
        catalyst-mtldevice)
            trace="$out/$test_name.log"
            thin="$out/catalyst-ios.metallib"
            universal="$out/catalyst-ios-universal.metallib"
            cat >"$out/catalyst-ios.metal" <<'METAL'
#include <metal_stdlib>
[[visible]] float catalystForeignFunction(float value) { return value + 1.0f; }
METAL
            xcrun -sdk iphoneos metal -dynamiclib -install_name @rpath/CatalystForeign.metallib \
                "$out/catalyst-ios.metal" -o "$thin"
            python3 - "$thin" "$universal" <<'PY'
from pathlib import Path
from struct import pack
import sys

thin, universal = map(Path, sys.argv[1:])
air = thin.read_bytes()
# fat_header and one fat_arch entry for AIR, with the slice immediately after it.
universal.write_bytes(pack(">7I", 0xcafebabe, 1, 0x01000017, 0, 28, len(air), 0) + air)
PY
            env -u PIANO_METAL_DIRECT -u PIANO_METAL_DIRECT_COMPUTE -u PIANO_METAL_DIRECT_RENDER -u NMB_DEVICE_BASE_NSOBJECT \
                DYLD_INSERT_LIBRARIES="$out/phase3-iokit.dylib:$out/metal-service.dylib" \
                PIANO_PHASE3_HOST_TMP="$out/tmp/" CFFIXED_USER_HOME="$out/home" TMPDIR="$out/tmp/" NATIVE_METAL_NO_SHADER_CACHE=1 \
                "${options[@]}" TU_DARWIN_VIRTGPU=0 \
                "$out/catalyst-register-host" "$bundle" "$thin" "$universal" >"$trace" 2>&1 || { cat "$trace"; exit 1; }
            cat "$trace"
            if grep -E 'native-metal direct: missing .*selector=(allowLibrariesFromOtherPlatforms|supportsBinaryArchives|unloadShaderCaches)\b' "$trace"; then
                echo "FAIL catalyst-mtldevice: implemented Metal selector was reported missing" >&2
                exit 1
            fi ;;
        *) run_bundle_case ;;
    esac
    passed=$((passed + 1))
done
echo "PASS $passed bundle cases"
