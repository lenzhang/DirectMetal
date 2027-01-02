# c17.8 and c17.9 NativeAdrenoMetal

The installed c17.8 bridge uses metal2vulkan at `624bab3918de5b978e1101517abca2b4fa426565` from [steelbrain/metal2vulkan](https://github.com/steelbrain/metal2vulkan). The c17.9 candidate adds the bounded texture-handle fix for GravityMark. Both use the checked-in adapter snapshot and the frontend recipe at UniXNU-piano `5673e143`. See [UPSTREAM](../UPSTREAM) for component licenses and the dependency chain.

The release manifests preserve the original ordered patch hashes and therefore the original runtime IDs. The bridge and fork patches apply directly to the pinned upstream. `recover-c178.patch` captures the effective app series and the additional changes recovered from the exact c17.8 tree, including the copied-buffer lifetime and unknown module flags fixes. The preparer then applies the original YCbCr plane patch. For c17.9 it applies the GravityMark patch next. Each final tree is verified against its release digest. The frontend uses the adapter snapshot with the bridge-only render memory barrier change reversed. The c179 relink also applies the G13 execution-width correction.

Run from the UniXNU-piano root. Use Xcode 27.2 (27B52), macOS SDK 27.2 (26B118), LLVM 23.1.6 and Rust nightly 2026-11-15 with `rust-src`. Set `LLVM_AS` to the pinned assembler if needed. The separate Turnip dylib uses the in-tree Mesa 0001–0019 build.

```sh
release=c178
translator_repo=/path/to/metal2vulkan
build_dir="$PWD/out/metal-$release"
mkdir -p out
tooling/metal/c179/prepare-bridge.sh "$release" "$translator_repo" "$build_dir"
python3 tooling/metal/build-metal-bridge.py "$build_dir/bridge-inputs/$release.json" "$build_dir/bridge.a"
tooling/metal/c179/relink-plugin.sh "$build_dir" "$build_dir/bridge.a"
codesign --verify --strict "$build_dir/NativeAdrenoMetal"
```

| Release | Translator tree SHA-256 | Runtime ID | Recorded bridge archive SHA-256 | Recorded executable SHA-256 | CDHash |
| --- | --- | --- | --- | --- | --- |
| c17.8 | `2339edba98a6c1c52e48008ead98504de14d2a30651acfa53df26a3e9765ac35` | `ff08220c6eddefe6333725c0db9ca475` | `a6163652c2e298a8693aab64b7944c91d38e2176627d6c72c98b2c957df45c5c` | `f2ef16448c1cf1d11798323f9dd598971403d62fadc08e5c93e3003584c0db09` | `4e9ba50b2e08bd6b33cc92e3c32fbd9314e76eca` |
| c17.9 | `a965bb1ef6e2cb9ee86d33438c3c76dffc703130bd55d5f206bce88661232375` | `41f8fa2fd273a93991cf37fb6c05fe90` | `2e5f39e6c216006a0297f67da6ee6271b204c54b259ff0bfbb1c0fe4cfe51211` | `7d115c8cfd1df4e5dc9fdd7354319838989ede5b8f15c252dcc171f15c746983` | `d672cf1f4b33924b377a49ff32a7f366880b4a2c` |

Cargo includes absolute path-dependency identities in crate metadata. A clean build in a relocated workspace can produce different archive and executable hashes with the same verified source. For an exact c17.8 relink, prepare c178 and pass the archive matching the recorded SHA-256 to `relink-plugin.sh`. The archival c17.8 source rebuild used the original Cargo manifest paths under a read-only sandbox, with Rust compiler and build-script paths redirected to the digest-checked translator and adapter. For a new signature, derive the CDHash from the final linked bytes before packaging.

The c17.9 release pairs this executable with Turnip 0019 SHA-256 `121f738113a056ac2c75b2fba8c4cc964fbb922e98b06eec7ea32e9c8e754637`. Install both inside the bundle’s `Contents/MacOS`. The GravityMark fixture checksums are in `bridge-inputs/fixtures/gmark-deferred/SHA256SUMS`.

## Direct Adreno 830 bundle

For Step 3.6.20, prepare c179 and build the arm64e Direct library as described
below. Use the installed ICB and MPS lineage to build both signed bundles in
one invocation.

```sh
tooling/metal/nam-ssbo-range/build-installed-lineage.sh --piano-direct \
  "$build_dir" "$PWD/out/metal-unified" \
  "$PWD/out/direct-a830/stage-arm64e/libpiano_a830_direct.dylib" \
  "${TURNIP_BUILD_DIR:-$PWD/out/turnip-a830}/libvulkan_freedreno.dylib"
```

The output directory contains `hybrid/NativeAdrenoMetal6.bundle`,
`pure-direct/NativeAdrenoMetal6.bundle` and the Hybrid bridge archive.
The Hybrid bundle includes the installed frontend's `nam-gl-compiler` helper.
`direct/test-bundle-host.sh` runs `real-mtldevice` in both bundles and exercises
linked AIR in Pure. Run its `icb-shareable` case against the installed Hybrid
bundle to exercise the bit-20 no-copy import and ICB dispatch.

### Archival c179 Direct rebuild

Prepare c179 as above, build the arm64e direct library with
`tooling/metal/direct-a830/build.sh`, and build the Turnip ICD with
`tooling/metal/build-turnip-a830.sh --icd-only`. The ICD includes patch 0032.
Use both bridge overlays when linking the complete bundle:

```sh
python3 tooling/metal/build-metal-bridge.py "$build_dir/bridge-inputs/c179.json" \
  "$build_dir/bridge-direct.a" --piano-purgeable --piano-direct
tooling/metal/c179/relink-plugin.sh "$build_dir" "$build_dir/bridge-direct.a" \
  "$PWD/out/direct-a830/stage-arm64e/libpiano_a830_direct.dylib" \
  "${TURNIP_BUILD_DIR:-$PWD/out/turnip-a830}/libvulkan_freedreno.dylib"
```

The signed hybrid output is `$build_dir/NativeAdrenoMetal6.bundle`. With
`PIANO_METAL_DIRECT=1` it opens one PianoA830 ABI v5 connection for
native render, compute, blit, and scanout. Both serial and concurrent compute
passes record into the command buffer. Its worker submits and retires
bounded compute chunks in order. Pass merging keeps explicit barriers inside
the IB and preserves the order of small ordinary BO blits. Set
`PIANO_DIRECT_MERGE_PASSES=0` to split at barriers instead. The default
mixed-pass limit is 64 dispatches per chunk (`PIANO_DIRECT_MAX_DISPATCHES=1..256`).
With merging enabled and command joins disabled, a batch from one compute
encoder without blits uses the same 64 when neither variable is set, and up to
320 with `PIANO_DIRECT_MAX_ENCODER_DISPATCHES=1..320`. An explicit mixed-pass
limit applies here too unless that variable overrides it. The extended window
counts rectangular remainder regions.
The engine validates each dispatch and the primary IB before submission.
The default depth is four (`PIANO_DIRECT_COMPUTE_DEPTH=1..6`). The default
client wait per fence is 30,000 ms (`PIANO_DIRECT_FENCE_TIMEOUT_MS`).

At every compute depth of two or more, the window's depth gate retires only
the preceding prefix (`engine.wait(previous)`) and keeps the most recently
submitted IB queued while the CPU encodes the next chunk, bounding in-flight
work to the configured depth. Depth one keeps the full per-chunk drain
(`engine.wait(tail)`), since there is nothing to overlap. The final window
drain, FIFO completion order, per-IB writeback tag verification, timeout
abandonment and once-per-IB `nativeDispatches`/`nativeBlits` accounting
remain unchanged across all depths; `depth1-drain`, `depth2-prefix`,
`depth2-prefix-timeout` and `depth4-default-stream` cover these paths in
`direct/test-bundle-host.sh`.

With merging and a depth above one, `PIANO_DIRECT_COALESCE_COMMANDS=1`
can join adjacent committed single-IB compute commands behind full GPU
dependencies. A split compute command can also share its final fence wait
with queued single-IB followers. Its chunks stay separate and are issued
only once. The worker never waits for new followers. A queue hole, event,
presentation, explicit residency or other task ends the group. Render
staging and blits that require a separate manifest retain their boundaries.
Pipelined dispatches allow eligible independent launches to omit state waits.
Pipelined passes apply the GPU and host range checks across compute encoders.
Both are on by default and need merged passes; `PIANO_DIRECT_PIPELINE_DISPATCHES=0`
or `PIANO_DIRECT_PIPELINE_PASSES=0` turns them off. Explicit barriers and
overlapping writes retain their dependencies.

The defaults above, the UCHE barrier (`turnip` by default,
`PIANO_DIRECT_UCHE_BARRIER=full` restores the original framing) and Direct
compute below form the shipped Direct profile: a plain app launch gets it
without any environment. See "Direct Metal scheduling and diagnostics" in
`tooling/metal/direct-a830/README.md` for the table and the overrides.

The frontend publishes drawables after GPU retirement.
The display owns DPU flip and lease decisions and can offer an IOSurface to
the same connection for an opaque BGRA GPU copy or RGBA16F conversion.
Unsupported Direct encoder operations produce a Metal command-buffer error.

The hybrid default selects the c179 Turnip frontend. Setting
`PIANO_METAL_DIRECT_RENDER=0` also selects that frontend when the master switch is on.
In that frontend,
supported compute dispatches go through Direct by default in every process except
`WindowServer` (the compositor moves only after its own drag A/B).
Device open keeps only Turnip's VA-only aperture partition and session snapshot;
`NBDirectComputeEngine` (its IOKit tunnel probe, shader-cache scan, and physically
backed preamble/ring BOs) is created lazily on the first compute or RT need through
`directEngine()` with failure remembered so processes that only render or blit pay
zero Direct engine cost.
`PIANO_METAL_DIRECT_COMPUTE=0`, or the boot arg `PIANO_METAL_DIRECT_COMPUTE=0`,
turns that off; `=1` turns it on, also for `WindowServer`. The Direct render
frontend (`PIANO_METAL_DIRECT_RENDER=1`) and compute ray queries
(`PIANO_METAL_DIRECT_RT=1`, on a device with the raytracing fuse) stay off by
default. The Metal pipeline and device execution widths report 32 for the G13
framework ABI.

For a pure Direct bundle, prepare a fresh c179 build directory and relink with
the Direct library alone.

```sh
tooling/metal/c179/relink-plugin.sh --no-vulkan-icd "$pure_build_dir" \
  "$PWD/out/direct-a830/stage-arm64e/libpiano_a830_direct.dylib"
```

The pure build links the Direct frontend and compiler without the Vulkan
bridge archive or ICD. It selects Direct at startup. `PIANO_METAL_DIRECT=0`
disables the Direct session in either bundle. The hybrid then selects Turnip,
and the pure bundle declines device creation.

On `NAMDirectDevice`, set `PIANO_METAL_DIRECT_RT=1` to opt into compute ray
queries. This also requires the accelerator's raytracing fuse. The default
remains off because the supported Metal subset covers static geometry builds
and compute intersectors. Render-stage queries and custom intersection
function tables are unavailable. The device can build a single static triangle
or bounding-box geometry per BLAS and indexed instances with a common BLAS
heap per TLAS. The TLAS itself can occupy another heap. Finish the acceleration
encoder before recording the dependent compute encoder. The worker orders
GPU builds and checks the matching build generations before submitting a
trace. The `rt` host case uses Apple Metal to execute the decoded build passes
and the Direct mock to check the resulting resident tree and trace submit.
The `rt-fuse` case exercises a device without the feature.

A shader that implements traversal with ordinary Metal buffers retains its own
algorithm. The Direct buffer wrapper shares a borrowed mapping across dispatches.
Heap buffers share one lazy compute binding per heap. Each child retains its
own placement, extent and reservation through retirement. Each dispatch still
supplies its own offset and length. `binding-reuse` and `binding-heap` check
the ranges, count BO maps and imports, and time encoding with five buffers.

Metal source compiled at run time (`newLibraryWithSource:options:error:` on
`NAMDirectDevice`) takes the caller's `MTLCompileOptions.additionalCompilerArguments`
after the device's own arguments, so a caller's choice wins. Core Image
depends on it: `+[CIKernel kernelsWithString:]` compiles its run-time header,
which includes `CIKernelMetalLib.h` unless `__BUILDING_RUNTIME_COMPILE_HEADER__`
is defined, and Core Image passes that define only through the additional
arguments. The Direct compiler fragment is cut from the unpatched adapter
(frontend 0009 never reaches it), so the forwarding lives in
`DirectDynamicLibrary.inc`. The pure Direct case of
`direct/test-lazy-engine.sh` covers it: Core Image's header tail compiles with
the define, is refused at the include without it, and a kernel that needs a
caller's `-D` exists only with it. With `PIANO_CI_RUNTIME_SOURCE` and
`PIANO_CI_RUNTIME_KERNEL` (a run-time source captured from a Core Image
process, kept outside the repository) it also compiles that source; with
`PIANO_CI_DAG`, `PIANO_CI_DAG_KERNEL`, `PIANO_CI_DAG_FUNCTIONS` and
`PIANO_CI_STDLIB` it links, translates and encodes the captured render DAG.

OpenGL (Apple's renderer over Metal, label `com.apple.metal.gl`) builds its shaders with the device SPI
`newFunctionWithGLCoreIR:inputsDescription:functionType:` and each state-dependent variant with
`newFunctionWithPluginData:bitcodeType:`. On `NAMDirectDevice` the record is translated in the client with the
system's own GL compiler, as Apple's MTLCompiler does in its service: `libGLVMPlugin32023`'s
`oglCodeGenServiceGenerateIR` makes the LLVM module, the renderer's `GLDBuiltins.bc` supplies the `gld_air.*`
bodies, and the AIR bitcode takes the library path above. A variant keeps the generator's return data, which
the pipeline reflection answers as `vertexPluginReturnData` / `fragmentPluginReturnData` (the property list
the renderer binds its textures and samplers by). Every LLVM context installs a diagnostic handler first:
LLVM's own handling of a bad record ends the process. The translation is serialized on a 16 MiB stack like
the source compiler and kept by content. `DirectGLCompiler.inc`, `DirectGLTranslate.inc`,
`DirectGLConvert.inc` and `DirectGLCoreIR.inc` hold it; GLSL ES records (`newFunctionWithGLESIR:`) are
refused by name. The pure case of `direct/test-lazy-engine.sh` writes its records as LLVM IR text; with
`PIANO_GL_CAPTURE_DIR` (records Apple's renderer handed its own device on this Mac, kept outside the
repository) it builds those pipelines and compares reflection and plugin return data with Apple's.
`direct/test-bundle-host.sh`'s `dm-97-gl-on-direct` runs the system's OpenGL renderer on the Direct device
itself (the host transport hands it the device through `MTLCopyAllDevices` and answers the IOAccelerator
enumeration). A GL frame is drawn with a viewport of negative height, which the raster operand module takes
since its signed-dimension change: a `libpiano_a830_direct` built before that refuses the first draw
(`viewport height is negative`), and the case reports that by name until the library is rebuilt. Three answers
of that case are Apple's, measured on this Mac: `canGenerateMipmapLevels` is no for every texture (a yes sends
Apple's renderer down a path that ends the process on `glGenerateMipmap`), `commitAndHold` commits (Metal's
commit with `wakeOnCommit` cleared), and `setLineWidth:` draws lines of that width (Apple's up to 16 pixels, Direct's up to 127.5).

OpenCL is the same renderer. It hands the device OpenCL C through `newLibraryWithSource:options:error:` with the SPI option
`sourceLanguage` 1 and the program's flags in `additionalCompilerArguments`; compiled as Metal it ends in `module
'monolithic_metal' requires feature 'metal'`. `directCompileLibrary` gives the compiler Apple's arguments for it
(`--driver-mode=openclc -x cl`, no `-std` and no fast-math flag). The renderer then asks each kernel for its arguments
(`reflectionWithOptions:`, read from the AIR's own `air.kernel` list: an argument by value is `air.constant`, type 22) and for
a variant (`newFunctionWithPluginData:bitcodeType:` 2). The variant is the system's `libGLDPlugin32023` again, which takes the
kernel's AIR, puts three buffers of the renderer before the program's own and returns where each argument went; the compute
pipeline's reflection answers that as `pluginReturnData`. An OpenCL kernel calls a function for every built-in, so all of them
are inlined before the AIR reader sees it. `DirectOpenCL.inc` and the files of the OpenGL path hold this.
`dm-261-opencl` runs the system's OpenCL on the Direct device and compares the description of 36 arguments with Apple's driver.

A `.metallib` an application ships may hold debug information (Xcode's "Produce Debugging Information", `metal -g` or
`-gline-tables-only -frecord-sources`). The AIR reader skips all of it (`direct-a830/air/0096-*.patch`), and the corpus test
compares the shaders with those of the same source built without. `dm-264-debug-library` makes pipelines of such libraries.

`direct/test-bundle-host.sh BUNDLE DIRECT-A830-BUILD OUTPUT-DIR` exercises the
loaded bundle through Metal with simulated GPU and display transports. For
both bundle types it checks automatic and placement heaps, concurrent and
serial compute batching, runtime MSL buffer reads through Gen8 ISAM, and an
MPSGraph convolution that uses native private memory. Set
`PIANO_METAL_DIRECT_STATS=1` to include the selected Direct device and counts
of pipeline variants, command buffers, native dispatches, blits, buffer binding
requests and binding creations at exit. `binding_creations` counts borrowed
roots. The separate backing line counts successful Metal allocations and
imports, heap roots (included in creations), and child views. Making a view
does not import or map memory.

The installed hybrid sets the WindowServer image reserve to 53 MiB. A native
3200×2136 RGBA16Float target takes 53,848 KiB on A830. Keeping one block
lets the runtime reuse its memory when the image recycler evicts a target.
The existing address-space cap, pressure release and ten-second expiry
still apply. Turnip keeps its separate 8 MiB large and 16 MiB small BO caches.
The host suite runs `spare-client spare-limited spare-native` for a hybrid
next to its `installed-direct` release file. Pass these three case names
explicitly for a relocated installed hybrid. The tests count successful BO
allocation bytes as four widths rotate through the image recycler, check
the 52 MiB control and verify ordinary client defaults.

For attribution, enable `PIANO_DIRECT_TRACE_COMPUTE=1`. The encoder, command
and sync lines report encoding and host calls. Compare the hexadecimal
`requested` and `isam` masks on each dispatch. `range_loss` and `alias_loss`
identify slots removed by the range and overlap checks, respectively.
`dwords` includes inline framing and the preamble call when present.
IB and retirement lines count logical import bytes, mapping requests and
actual sync calls. Direct coherent mappings share one barrier per submission
or verified retirement prefix. Staged copies and cache flushes remain
per mapping. Disable tracing for timing runs.

For arm64 test bundles set `PIANO_BUNDLE_ARCH=arm64`, build the bridge with
`--arch arm64`, and build the ICD with `TURNIP_ICD_ARCH=arm64` and `--icd-only`.
For instrumented bundles use `PIANO_BUNDLE_SANITIZE=address,undefined` for
both the relink and the host harness and pass the matching Direct library.

The host suite exercises the bundle and ICD using a simulated kernel
connection. Pass the ICD, direct dylib, prepared Mesa source directory, a
scratch output directory, and the optional bundle to
`tooling/metal/turnip-a830/test-direct-session-host.sh`. Set `PIANO_HOST_ASAN=1` and pass the arm64e ASan direct dylib to instrument the
harness and direct library. `tooling/metal/c179/direct/test-lazy-engine.sh`
exercises `DirectSession.inc` and `DirectCompute.inc` against a mock ICD and
mock kernel ledger under plain, ASan, and TSan builds with
`PIANO_TEST_NO_REAL_DEVICE=1`. Its pure Direct step builds the production
`DirectMetal.mm` over the same compiler fragment the bundle links. It needs an
arm64 Direct build; name one with `DIRECT_A830_BUILD` or it skips.

## Clip distances, vertex amplification and cubemap views on the Direct device

Three things the app tour found refused on Step 74 are drawn now. Each is a
general path with no application named.

- **Clip distances.** A vertex function's `[[clip_distance]]` array reaches
  ir3's `VARYING_SLOT_CLIP_DIST0/1` pair and from there `PC_VS_CNTL`,
  `VPC_VS_CLIP_CULL_CNTL` and `GRAS_CL_VS_CLIP_CULL_DISTANCE`, in the
  binning and the rendering pass. The limit is the hardware's: eight planes
  (Turnip's `maxClipDistances`, `maxCullDistances` and their sum), four per
  VPC slot. A ninth is refused by the translator as a limit.
- **Vertex amplification.** `maxVertexAmplificationCount` is 6 (Turnip's
  `MAX_VIEWS` on this generation) and `supportsVertexAmplificationCount:`
  answers 1 to 6. Each amplification of a draw is a draw of its own: the
  pipeline compiled for the draw's count, with the amplification's id and
  render target slice offset as words of the draw (`GFX_AMP_INDEX`,
  `GFX_AMP_LAYER`) in place of a hardware view. This is the route the
  translator's own binder takes where Vulkan's multiview cannot express
  Metal's view mappings; it costs one vertex pass per amplification and no
  multi-position hardware. A pipeline whose maximum is above one keeps its
  descriptor and compiles the pipeline for a count on the first draw of
  that count. Not applied: a view mapping's viewport offset, and
  `[[viewport_array_index]]` above zero; the encoder has one viewport.
  Draws recorded in an indirect command buffer take no amplification.
- **A count that is not whole primitives** is a draw: the complete
  primitives are drawn and the incomplete one dropped, as Metal does.
- **Cubemap views.** A cube's six faces are its slices: a cube view, a
  cube-array view, a face-array view and a single-face view are accepted
  from a cube or cube-array parent, with Metal's rules (a length in whole
  cubes for the cube types, any start face).

The graphics shader cache artifact is version 4 (a stage records whether it
belongs to an amplified pipeline), so graphics records written before this
change are not read.

Host checks: render scenarios `clip-distance` and `vertex-amplification`
(`out/direct-a830/arm64/src/piano-direct-a830/render/direct-render-tests`
with the `DirectRenderTests.metallib`, `.air` and `DirectScanoutKernels.air`
beside it), bundle cases `dm-99-cube-texture-view` and
`dm-98-vertex-amplification` (`tooling/metal/c179/direct/test-bundle-host.sh`
in its pure-Direct form), and the vfd `incomplete-primitives` test.

## GPU families and Core Animation's compute backdrop on the Direct device

`supportsFamily:` answers Common1, Common2, Common3, Mac1, Mac2, Apple1, Apple2,
Apple3, Apple6, Apple7, Metal3 and Metal4, and no other family (in the 27 SDK
`MTLGPUFamilyApple1` is 1001, `Apple7` 1007, `Mac1` 2001, `Mac2` 2002,
`Common1` 3001 and `Metal3` 5001). Apple1 was NO until W-571. PencilKit,
StickerKit and VisionKit take it for framebuffer fetch, which the driver has; told
NO, PencilKit draws the live stroke with a shader that ignores what was there, and
earlier strokes vanish until the pen stops (issue #44, `probes/keptstrokes`).
W-310 had hidden it because VectorKit's satellite, hybrid and 3D passes then name
an `imageblockSampleLength`, which Direct refused (1,001 of 1,001 command buffers
failed, 0 of 193 with NO). Those passes work now: 13 fragment functions of
VectorKit keep a 20-byte record of their own in tile memory. The translator puts
the record into the channels of the highest colour attachments, which the engine
adds to the pass without memory and cleared to zero (dm-267, engine test
`fragment-imageblock`, `probes/imageblockrecord`). A pipeline answers
`imageblockSampleLength` and `imageblockMemoryLengthForDimensions:` with Metal's
length rule, measured on an Apple GPU. Tile functions still work over the implicit
imageblock only (`direct/DirectTile.inc`), so `supportsTileShaders` and
`supportsImageBlocks` stay NO. Known gap: VectorKit's library names one tile kernel
with an imageblock of its own, `DaVinci::resetLM`; no fragment function reads its
word and no capture has shown it.

Who hears another answer with Apple1 (macOS 27, all places of the shared cache that
ask): PencilKit, StickerKit and VisionKitCore get framebuffer fetch; VectorKit the
imageblock passes; RenderBox (SwiftUI's drawing, and with it IconServices' app
icons) attachments without memory for its coverage, second colour, depth and
stencil, and the grey and alpha masks it is given as RG8 textures of buffers with
the swizzle (red, red, red, green), which it does not make when told NO (dm-269,
W-609); ImageIO the `_loop` variants of its HDR kernels; Core Animation
only limits of image formats (its blur asks Apple4); MetalFX's temporal scaler
becomes the neural one of Apple GPUs (`_MFXTemporalScalingEffectV4` in place of
`NRS`). That one commits its network's command buffers in a block of
`addSynchronizationNotification:` (dm-268) and uses the GPU where there is no
Neural Engine. Frameworks that ask the whole ladder start at the top and already
heard Apple7. Apple4 and Apple5 also answer NO.
WebKit asks Mac2 before it creates an ANGLE Metal context, and WebKit's ANGLE
asks Apple1 and Apple4, or Mac2, for OpenGL ES 3; Chromium's ANGLE (Electron,
Chrome, Edge) gates ES 3.0 on Apple4 or Mac1 (its Mac-family helper reads Mac1,
level 1, not Mac2). Mac1 answers YES because a real Mac that answers Mac2
answers Mac1 too (Metal 27.3 `getSupportedFamilies` puts Mac1 in every Mac2
profile, and Apple's feature table has Mac2 as a superset of Mac1), so Mac2
carries WebKit's gates and Mac1 carries Chromium/Electron's ES 3.0 gate.

One caller gets another answer: Metal's own table of pixel formats
(`MTLPixelFormatGetInfoForDevice`), which MetalPerformanceShaders, Core Image,
Core Animation and MetalKit ask. It derives every format's uses from
`supportsFamily:`, and without Apple1 it says that the 8-bit sRGB formats and
RGB9E5 cannot be written by shaders (an MPS assertion ended Chess) and that the
16-bit packed, extended-range, PVRTC, EAC and ETC2 formats do not exist. With
Apple1 it still takes the resolve of 16-bit normalized formats from Apple4, and
would know video formats that the driver does not have. So for its questions alone
Apple4 is YES, and Apple1 is NO where it asks only for formats that are not ours
(`direct/DirectFormatTable.inc`); case
dm-260 holds the table against Apple's GPU, and `probes/formatwrites` compares
the written texels with the CPU's.

The set is a device gate, not a feature table. Core Animation reads these
answers as hardware features (`CA::OGL::new_metal_context` in QuartzCore 27.3
stores Apple1, 2, 3, 4, 5, 7 and 9 as separate bits and never asks Mac1 or
Mac2), and its gate for the backdrop blur is Apple4. Step 3.6.76 answered
Apple1 through Apple7 to make the ladder monotonic. With Apple4 Core
Animation stopped
drawing the blur with fragment shaders (`downsample_blur_vert_lph`,
`downsample_4_frag_lph`, `narrow_blur_27_frag_lph`) and ran compute kernels
instead: `backdrop_capture_compute_tile_lph` (asked for as `Kbds_TimgXh_Isrc`),
then `downsample_4_compute`, `narrow_blur_27_compute`, `compute_clear` and
`narrow_blur_27_compute_final`, each under an imageblock shape. Every vertex
and fragment function it asked for changed with it (`VfxU10Xh`, `Xhfc`: other
specializations of the same uber shaders). On the tablet that desktop was
corrupt two minutes after login (rainbow Dock glass, a black block over the
wallpaper, stale copies of windows, flat widget tiles) while every host check
was green: the host mock runs no shaders, so it proves that a path is
accepted and encoded, never that its output is right.

Step 3.6.77 took Apple1 through Apple5 back to NO. Core Animation draws the
blur with fragment shaders again, as in Step 3.6.75, and WebGL 2 stays possible
through Mac2, with Mac1 for Chromium/Electron's ANGLE gate. Widening the set
changes Core Animation's blur path and needs tablet proof first: the compute
blur's output correct on the tablet. `testProvenFamilyAnswers` in
`failure_accounting_tests.mm` asks every family value and fails on any other
answer set; `testMac2ImpliesMac1` fails when Mac2 answers YES and Mac1 NO.

- **BlockWritesOnly.** The kernels write Core Animation's blur temporary, a
  private texture of usage `ShaderRead | RenderTarget` plus Metal's private
  bit 0x10000 (0x10005). Apple's Metal writes such a texture as one of
  `ShaderWrite`: under its API validation a kernel that writes it stops at
  0x5 and completes at 0x10005. `computeTexture:` takes the bit as a write
  usage. The engine's read-only binding check does not change: a texture
  with neither `ShaderWrite` nor the bit is refused as a compute write
  target.

The BlockWritesOnly handling stays, and its host checks stay with it, although
Core Animation no longer sends that kernel: bundle case
`dm-101-ca-backdrop-capture` (`tooling/metal/c179/direct/test-bundle-host.sh`
in its pure-Direct form) and the `BlockWritesOnly backdrop capture` step of
`failure-accounting-tests` under `test-lazy-engine.sh`. The `base` and `surf`
scenarios of `test-ca-desktop-host.sh` pass on both paths, which is why they
cannot stand in for the tablet (`WSDRAG_CENSUS_ARGS=1` prints each device
query with its answer: `answer device supportsFamily: 1004 = 0` for Apple4 and
`2001 = 1` for Mac1).

## The CA desktop host test reads the output stream

`test-ca-desktop-host.sh` no longer passes a scenario because it ran. The mock
still runs no shaders, so the pixels of the final surface do not exist on the
Mac; what does exist is what the Direct device handed the kernel. Two streams
are kept per frame and held equal (`CADesktopOutputModel.hpp`):

- **Core Animation's stream**: every call on a Direct encoder, read by the
  census — pass attachments, load actions, pipelines, viewports, scissors,
  fragment textures, draws, compute dispatches.
- **The kernel's stream**: what the mock decoded from the PM4
  (`RenderDrawRecord` in `DirectRenderMock.cpp`: attachment 0, screen scissor,
  viewport corners, `RB_BLEND_CNTL`, the bindless heaps) and from each compute
  submission (`DirectHostKernelDispatch`: grid, local size, images), exported by
  `piano_phase3_host_record_kernel`, `piano_phase3_host_kernel_draws` and
  `piano_phase3_host_kernel_dispatches`.

Every Core Animation draw must have a kernel twin with the same attachment,
footprint (scissor cut to the viewport) and blend; every dispatch the same grid
and images. On that stream the last frames must show:

- the wallpaper painted by a repaint draw (no blend, or premultiplied over) of
  the wallpaper texture at every probed texel the scene leaves visible — the
  texture is found by reading its bytes back and matching the gradient the scene
  drew (`wallpaper_score`, 25 of 25);
- the dock's glass covered by blended draws over a texture the same frame made,
  through at most four stages, from the wallpaper, the desktop or an upload;
- the region the moved window left behind painted the same way;
- the updated region covered by repaint draws, and no draw or dispatch reading a
  private texture nothing ever wrote;
- the backdrop path the scenario has tablet proof for. The fragment blur is the
  path of Steps 3.6.75 and 3.6.77. With Apple4 answered, Core Animation dispatches
  compute kernels instead (`compute_clear`, `downsample_4_compute`,
  `narrow_blur_27_compute`, `narrow_blur_27_compute_final`); that is the Step
  3.6.76 desktop, and no scenario may pass on it until a tablet run proves it.

Three scenarios run after every variant list, so no chain script changes:
`compute-blur` (the Step 3.6.76 device answer through `WSDRAG_FAMILIES`,
`WSDRAG_EXPECT_PATH=compute`), `glass` (one glass panel over the wallpaper with a
tile sliding under it) and `ghost` (one moving window over the wallpaper).

Measured on 2026-12-19 with the Step 3.6.78 tree's Direct build: 15 of 15
scenarios pass (`base surf static noblur shapes shadow blur partial selectors
shape-mask swap-sync fbf-waitset compute-blur glass ghost`), 0 stream mismatches.
With the Step 3.6.76 family answer and the product's expectation the `base`
scenario fails: `FAIL: output path: Core Animation drew the backdrop blur by
compute (6 compute dispatches in the last frame); this scenario's tablet proof
is for the fragment path`. Its content checks stay green: the compute path's
stream at the kernel boundary is well formed, so the corruption it caused on the
tablet is in what the A830 executed, which no host check can see.

Limits, on purpose: a draw's footprint is its scissor cut to its viewport, not
its geometry; a source's alpha is not read, so a premultiplied-over draw is a
repaint, not proof of opacity; a descriptor heap is reused without being
cleared, so a stale texture behind a draw's own descriptors is counted
(`stale_heap_textures`), not failed; `WSDRAG_CENSUS_ARGS=1` now also prints the
scalar lanes of struct arguments (`lanes`) and each specialization constant
(`constant`).

## Texture usage on the Direct device

A Direct texture answers the usage of the descriptor it was made from, except
that `MTLTextureUsageUnknown` is answered with all four usages (ShaderRead |
ShaderWrite | RenderTarget | PixelFormatView), which is what the system
device's texture answers for the same descriptor (measured on an Apple M5 Pro
on 2026-12-19: a plain, an IOSurface and a Core Animation drawable texture
alike; an explicit usage is answered as given, a view answers its parent's).
Core Animation asks for every `CAMetalLayer` drawable of a layer whose
`framebufferOnly` is NO with `newTextureWithDescriptor:iosurface:plane:` and a
private descriptor whose usage is Unknown (with `framebufferOnly` YES it writes
RenderTarget into the descriptor instead). Answering Unknown made Core Image
refuse each such texture as a render destination: `-[CIRenderDestination
initWithMTLTexture:commandBuffer:]` reads the texture's depth, type and usage
and needs ShaderWrite, so Photo Booth logged "texture usage must include
MTLTextureUsageShaderWrite. The destination is nil." on every preview frame
(Step 75). `isFramebufferOnly` still answers NO for every Direct texture.

Host check: bundle case `dm-103-drawable-usage`, which compares Direct's usage
answers and Core Image's destination verdicts with the system device's for the
same creation calls and renders through the real Core Image into a Direct
drawable.

Core Image also logs, once each at error level, "Unable to find a compatible
slice for binary archive at …/ubershader_archive_bin.metallib" and
"…/ci_uberwrapper_bin.metallib". That is the designed fallback, not a fault:
its loader asks `+[_MTLBinaryArchive archiveTypeAtURL:device:error:]`, Metal
composes the device's slice id from `targetDeviceArchitecture` (Direct's own:
cpuType 0x01000013, subType 0x130) and finds no slice of that id in Apple's
archives, so Core Image goes on to compile its kernels from source. Bundle
case `dm-102-archive-fallback` pins it: the system device loads both archives,
Core Image's loader and `newBinaryArchiveWithDescriptor:` claim neither on
Direct, and the latter refuses with `MTLBinaryArchiveErrorInvalidFile`.

## Inline bytes on the Direct device

`setBytes:length:index:stage:` (so `setVertexBytes:` and `setFragmentBytes:`) copies
the caller's bytes, which may go at once; the copy lives until the command buffer
that encoded it completes. On the Direct device each copy was a buffer object of its
own until 2026-12-19: `newBufferWithBytes:`, so one kernel buffer object per copy,
made with four kernel calls on the encoding thread (BoAlloc, BoMap, BoCpuMap and the
CPU map) and released with three at completion (the CPU unmap, BoCpuUnmap, BoFree).
pad1 with Weather's window standing still (2026-12-19, `sample Weather`): 44 % of the
app's render thread and 43 % of its Direct worker.

The copies now come from standing slabs (`direct/DirectInlinePool.hpp`, used by
`directInlineBuffer` in `DirectMetal.inc`). A slab is one BO of 256 KiB with its CPU
mapping; a copy takes an aligned range (64 bytes) of one, at most 64 KiB. There are
at most 16 slabs; when they are all taken, or a copy is larger, or a slab could not
be made, the copy takes the buffer object it always took, with that path's failure
accounting. A range returns to its slab with the last view of the copy on it: the
render engine keeps a view of every buffer a draw's pipeline declares until the draw's
submissions retire (`Commands::access`), so no range is handed out again while the
GPU may still read it. Beyond two empty slabs, an empty one is forgotten.

- **Kernel calls.** On the fake kernel of `direct/test-bundle-host.sh`, 792 copies in
  24 passes map 795 BOs without the pool and 3 with it (the passes' own); the whole
  `dm-112-inline-bytes-pool` case makes 4 buffer objects instead of more than 827.
- **Host checks.** `inline_pool_tests.cpp` (the allocator alone: a 40,000-step random
  walk, first fit, reuse after return, merging, refusals, the slab cap, trimming,
  holes, eight threads), run by `direct/test-bundle-host.sh` plain and with
  `PIANO_BUNDLE_SANITIZE`; bundle cases `dm-112-inline-bytes-pool` (the counts above,
  eight command buffers committed while the worker runs the ones before, a copy of the
  largest size and one twice it, a failed encoder)
  and `dm-113-inline-bytes-pool-inflight` (two live command buffers with the first
  fence held). Both read the mock's retirement verdicts
  (`piano_phase3_host_capture_ranges`, `piano_phase3_host_violations` in
  `DirectBundleInterposer.cpp`): a submission's copies changed or gone before it
  retired would be one.
- **Override.** `PIANO_DIRECT_INLINE_POOL=0` is the old behaviour (the red of both
  cases). `PIANO_METAL_DIRECT_STATS=1` adds `inline_copies`, `inline_fallbacks` and
  `inline_slabs` to the `native-metal backing:` line.
- **Not verified on the tablet:** pixels (the host mock runs no shaders) and the CPU
  share the calls took there.

## Visibility streams sized before the GPU runs (W-568)

With binning, the GPU first writes which primitives each tile sees into two
streams per pipe. A stream that is too small overflows, and then every tile draws
the whole scene. The driver learned the size only from an overflow, for passes
encoded later, and forgot it with the process. Maps' globe at the smallest zoom
(684,157 triangles, 154 tiles) overflowed on the first frames after each start:
one pass of 766 ms where the next frame's took 14 ms (tablet, 2027-01-01), and up
to three jobs of 1.1 s in a row, because frames already queued paid too.

- **Size.** `tiler::VscDemand` adds up the most the draws of a pass can write, and
  the pass gets streams that hold it. Mesa's `fd6_vsc.cc` sizes its streams from
  the draws too, but assumes that every other primitive starts a packet; here
  every primitive may. An indirect draw counts with what its arguments hold when
  the pass is encoded.
- **Limit.** Both streams of the 32 pipes stay within 64 MiB, the largest buffer
  the engine uses again: about 1.4 million triangles at 6 tiles per pipe. A pass
  beyond it is drawn once, in system memory (`mode_reason` `vertices`). So is a
  pass without binning whose tiles would run more than 4 million vertices again.
- **What can still overflow.** A draw whose counts the GPU writes after the pass is
  encoded, and a pass over the limit that was asked for in tile memory. For those
  the old growth stays.
- **Cost.** About 40 MB of GPU memory for a globe pass in flight, from the pool.
- **Host checks.** `vsc_demand` in `DirectGmemTests.cpp`, `vsc_large_scenes` in
  `DirectRenderTests.cpp` (scenario `vsc-overflow`).
- **Not verified on the tablet.** The packet sizes are Mesa's for the a6xx; on the
  A830 the check is `gmem_vsc_fallbacks=0` in the driver's `encode` log line.

## Front-end record and replay

`direct/compositor-cost.sh INSTALLED.bundle NEW.bundle TREE` is a gate of every userland step: what a full-size frame of a
desktop, of a window with twelve blurred cards and of a screenshot costs WindowServer with the new bundle against the installed
one, with frames in flight on a GPU that takes time. CPU work is counted in instructions, for the main thread and the other
threads apart, after Core Animation has compiled the scene's shaders. It refuses u5-m, which passed every other host gate and
tripled WindowServer's CPU time on the tablet. The last row wants no register block built once a scene has been drawn.

`direct/register-state.sh BEFORE.bundle AFTER.bundle TREE` is for a change to how the engine encodes state: over the same scenes
every draw, event and other command must find the registers it found before (`direct/tools/register_state_diff.py`).

The Direct front end carries an idle recorder (`direct/DirectFrontRecord.inc`, format `direct/FrontendRecord.hpp`):
a root-owned trigger file `piano-frontend-record.<program>` with a capture token, in the process's own temporary
directory, makes that process write its Metal call stream (object shapes, encoder lifecycle, pass attachments, bindings, draws, blits, dispatches,
fences, events, presents, commits; no payload bytes, no app strings, objects renumbered) for N seconds. The gate row
`direct/frontend-replay.sh RECORDING TREE [--expect 'NAME OP VALUE' ...]` feeds a recording through TREE's front end
and engine on the bundle-host fake kernel and prints CBs total / failed, display holds, swaps dropped, merged passes,
GPU submissions, transient peak, credit waits and tile bytes; it exits non-zero on a failed CB, an unmet expectation
or a replay it could not run. Synthetic recordings (`direct/recordings/synth_recordings.py`):
`synthetic:vectorkit-fence-every-encoder` (a fence update in every encoder of a four-pass frame;
`--expect 'merged_passes>0'` holds the pass-merge fix) and `synthetic:ws-loginwindow` (3200x2136 composite, several
CBs per frame, a display hold and swap per frame, 8 slots). Capture procedure: `direct/recordings/README.md`. The recorder's own host cases (trigger and
output paths, budgets, stale objects, expiry and exit, exceptions): `direct/tools/test-front-record.sh`.
