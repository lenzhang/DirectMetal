<!-- SPDX-License-Identifier: GPL-2.0-or-later -->
<div align="center">

<a href="README.md">简体中文</a> · <strong>English</strong>

<h1>DirectMetal</h1>
<p><strong>Native Metal 3 / Metal 4 Userland Graphics &amp; Compute Driver for Qualcomm Adreno 830 on macOS arm64e</strong></p>
<p>
  <a href="VERSION"><img alt="v1.3.7" src="https://img.shields.io/badge/version-v1.3.7-1769aa"></a>
  <img alt="macOS 27.3 arm64e" src="https://img.shields.io/badge/macOS-27.3%20arm64e-252a34">
  <img alt="Adreno 830 / SM8750" src="https://img.shields.io/badge/Adreno%20830-SM8750-a62137">
  <img alt="Metal 3 / Metal 4" src="https://img.shields.io/badge/Metal%203-Metal%204-5551a6">
  <a href="NOTICE"><img alt="GPL-2.0-or-later &amp; MIT" src="https://img.shields.io/badge/licence-GPL--2.0--or--later%20%26%20MIT-087865"></a>
</p>
<p>
  <a href="#start">Quick start</a> · <a href="#design">Architecture</a> · <a href="#features">Capabilities</a> · <a href="#results">Benchmarks</a> ·
  <a href="#build">Build</a> · <a href="#gallery">Gallery</a> · <a href="#faq">FAQ</a> · <a href="#credits">Credits &amp; licences</a>
</p>

<a href="docs/media/y12m-metal.jpg"><img src="docs/media/y12m-metal.jpg" width="49%" alt="Metal 3D benchmark scene"></a>
<a href="docs/media/r5u6-07-stk-race.jpg"><img src="docs/media/r5u6-07-stk-race.jpg" width="49%" alt="SuperTuxKart race"></a>
<br>
<sub>Metal 3D demo · SuperTuxKart (GPL-3.0) · <a href="docs/media/SOURCES.md">Device captures from earlier builds and sources</a></sub>

</div>

## Why DirectMetal?

DirectMetal takes Metal render and compute commands to the Adreno 830 without a Vulkan runtime.
The same driver composites windows, renders browser content and runs MLX kernels. For a shader issue,
start at the compiler service. For a bad frame, follow the command buffer through PM4 submission and scanout.

**v1.3.7** targets an existing UniXNU-piano installation with A830 user-client **ABI 6**.
Device measurements and host checks for individual paths are listed in the table below.

- The **Direct runtime** emits Gen8 PM4 packets. The kernel switches among four hardware rings at submission boundaries. GMEM rendering replays state for each tile.
- **Out-of-process compilation** runs in `MTLCompilerService`, which loads `libpiano_a830_compiler.dylib`. Independent pipelines can compile on multiple CPU cores. Sparse bitsets reduce peak memory for large shaders.
- The DPU can scan out eligible surfaces with **UBWC5 lossless compression**. The driver distinguishes compressed and linear frames during upgrades. PianoA830 can map suitably aligned memory in 2 MiB SMMU blocks and mark contiguous 64 KiB runs.
- For **MLX prefill**, the compiler lowers [8×8 `simdgroup_matrix` operations](tooling/metal/direct-a830/README.md#metal-simd-group-matrix-products). For decode it can combine adjacent checked 16-bit halfword loads into one [two-component `ISAM` read](tooling/metal/direct-a830/README.md#storage-and-tile-optimizations) while preserving bounds checks.

<a name="start"></a>

## Quick start · Update the installed driver

**A new driver comes with a full UniXNU-piano update; there is normally no need to change it alone.** The desktop loads only a driver that is in the trust cache read at boot, and a full update writes that.
UniXNU-piano `v1.3.1` and older do not check this: a driver of another version put in alone takes the desktop away at the next restart, so do not run the commands below there. From `v1.3.2` on the updater checks first and refuses a pack that is not trusted, with no file changed.

On the target system, use a pack-aware `piano-update` (as of `v1.0.0`, its POSIX `sh` installer handles `.tar.gz` natively with stock macOS tools — no Python 3.11+ or `zstd` required).
Download `directmetal-1.3.7-arm64e.tar.gz`, `directmetal.manifest.json`, and `SHA256SUMS` from [DirectMetal Releases](https://github.com/lenzhang/DirectMetal/releases/tag/v1.3.7) into `./packs/` (legacy `.tar.zst` manifests remain supported when `zstd` is installed).
The manifest is unsigned; verify the **manifest** digest against `SHA256SUMS`. Installation runs only if the dry run succeeds.

```sh
METAL_SHA256="$(awk '$2 ~ /(^|\/)directmetal\.manifest\.json$/ {print $1}' ./packs/SHA256SUMS)" && test -n "$METAL_SHA256" &&
sudo piano-update install --pack directmetal --from ./packs --manifest-sha256 "$METAL_SHA256" --dry-run &&
sudo piano-update install --pack directmetal --from ./packs --manifest-sha256 "$METAL_SHA256"
```

The updater reads `MetalPluginName` from the running driver, checks ABI compatibility and verifies archive and file digests.
A mismatch stops the update. If a rename fails, the updater restores earlier files.
The update leaves the EFI system partition (ESP), kernel and trust cache untouched. Restart the tablet afterwards; open programs keep the old driver until then.
If the desktop is gone already, see [how UniXNU-piano repairs it](https://github.com/lenzhang/UniXNU-xiaomipad8pro/blob/main/docs/directmetal-directinfer.md).
See [pack compatibility](docs/directmetal-directinfer.md).

<a name="design"></a>

## Architecture

```mermaid
flowchart TB
    A["WindowServer · CoreAnimation · RenderBox '_RB4'"] --> B
    W["WebKit · Chromium · MLX"] --> B
    B["NativeAdrenoMetal6.bundle"] -->|AIR| C["MTLCompilerService<br/>libpiano_a830_compiler.dylib<br/>AIR → NIR → Freedreno IR3"]
    B --> D["libpiano_a830_direct.dylib"]
    C -->|Adreno ISA| D
    D --> P["4-Ring PM4 · Sync Fence ABI<br/>NativeAdrenoABI.h"]
    D --> S["IOSurface · UBWC5"]
    P --> K["PianoA830.kext"]
    S --> G["NativeGopDisplay.kext"]
    K --> GPU["Adreno 830"]
    G --> DP["DPU · Display"]
```

| Layer | Responsibility |
| --- | --- |
| Clients | WindowServer and Core Animation compose the desktop. RenderBox supplies two-plane `'_RB4'` surfaces. WebKit and Chromium use Metal through browser backends. MLX submits compute kernels. |
| [Metal frontend](tooling/metal/c179/) | `NativeAdrenoMetal6.bundle` implements device queries, resources, command encoders and pipelines. It preserves the RGB channels of `'_RB4'`. |
| [Compiler service](tooling/metal/direct-a830/service/) | Translates AIR to Mesa NIR. Freedreno IR3 emits Adreno instructions and returns the compiled pipeline to the client. |
| [Direct runtime](tooling/metal/direct-a830/) | Encodes draws, dispatches and copies into PM4 and tracks dependencies through the [sync fence ABI](package/PianoA830/adreno830/NativeAdrenoABI.h). |
| Kernel and display | `PianoA830.kext` handles mappings, scheduling and completion. `NativeGopDisplay.kext` presents eligible surfaces through the DPU. The installed system supplies both kexts. |

<a name="features"></a>

## Metal capability matrix

✅ Working path · 🟡 Conditional or partial support · ❌ Unavailable

| Status | Feature | Behaviour in this implementation |
| :---: | --- | --- |
| ✅ | Render, compute, blit | Direct PM4 submission, tile rendering, buffer and texture copies. |
| ✅ | Desktop scanout | Linear and eligible UBWC5 frames. A compressed frame can go directly to the display engine. |
| ✅ | Browser graphics | WebKit uses Mac2 and Chromium’s ANGLE uses Mac1 for ES 3 / WebGL 2. The gallery also shows a Chrome WebGPU run. |
| ✅ | Metal 3 / Metal 4 core paths | `MTLGPUFamilyMetal3`, `MTLGPUFamilyMetal4`, `Apple1/2/3/6/7` and `Mac2` return true. Argument Buffers Tier 2, Read-Write Textures Tier 2 (including 32-bit `R32Uint`/`R32Sint` storage-image atomics across vertex, fragment and compute stages, plus `ShaderAtomic`-only storage textures), Indirect Command Buffers, Rasterization Rate Maps and `MTL4CommandQueue`/`MTL4Compiler` ship enabled by default. Dynamic buffer pointers lower via `CompactResidentTable`, preserving hardware `EARLY_Z`/LRZ and cross-draw driver-UBO reuse on read-only pointer fragment shaders. |
| ✅ | Mesh and object shaders | `supportsMeshShaders`, `supportsMeshRenderDynamicLibraries` and `supportsFunctionPointersFromMesh` ship enabled by default, covering direct, partial-threadgroup (`drawMeshThreads:` edge regions) and indirect draws, plus dynamic libraries and visible function tables across Object, Mesh and Fragment stages in Metal 3 and Metal 4 (mesh draws inside ICBs and mesh vertex amplification remain false). |
| ✅ | Sparse heaps, sparse textures &amp; placement sparse | `supportsSparseHeaps`, `supportsSparseTextures` and `supportsPlacementSparse` ship enabled by default (64 KiB tiles, native hardware `sparse_color::resident()` residency answers, Metal 3 resource-state encoders and Metal 4 queue tile-mapping updates). |
| 🟡 | Compute ray tracing | `supportsRaytracing` is enabled for compute BVH build, refit, copy, compaction, intersection function tables and ray queries; `supportsRaytracingFromRender` and `MTLHeap` acceleration-structure suballocation remain false. |
| 🟡 | Apple1 · handwriting and Maps | Returns true. Measured on a tablet: earlier strokes stayed in all of 360 frames while the next ones were written, and all 2,196 command buffers of Maps (satellite, hybrid, the whole globe) went through. PencilKit and others take Apple1 for framebuffer fetch; when it was false, earlier strokes vanished while writing. The explicit imageblock fragment shaders and `imageblockSampleLength` passes that VectorKit then selects are implemented (the record lives in hidden memoryless colour attachments). Tile functions with an imageblock of their own remain unavailable. |
| 🟡 | Apple4 / Apple5 · backdrop blur | Both return false. Apple4 selected Core Animation’s compute blur, measured at **14.1 ms/frame** versus **4.1 ms/frame** for fragment blur, with desktop corruption observed on device. |
| 🟡 | Tile functions | Tile functions are limited to the implicit imageblock. Fragment functions can use an explicit imageblock; each 16 bytes take one free colour attachment; general tile shaders remain unavailable. |
| ✅ | MLX | Lowering for 8×8 `simdgroup_matrix` multiply-accumulate, arbitrary-width integer reductions and paired halfword two-component `ISAM` loads. Throughput depends on model and workload. |
| ❌ | Continuous VRR | The system can switch fixed refresh modes. The driver exposes no adaptive-sync range. |

See the [family selection experiments](tooling/metal/c179/README.md) and [device answers](tooling/metal/c179/direct/DirectDevice.inc).
A successful host encoding test cannot establish pixel correctness.

<a name="results"></a>

## Measurements and benchmarks

**Platform** · Qualcomm SM8750 / Adreno 830, macOS 27.3 arm64e. Desktop reference mode is **3200×2136 at 120 Hz**.
The display mode describes desktop tests. MLX reports tokens per second for separate prefill and decode phases.

| Evidence | Workload and conditions | Result |
| --- | --- | --- |
| Measured · device | UBWC desktop scanout, 27 Dec 2026, upstream `83f410ef7` | 305 compressed frames, 0 decode errors |
| Measured · device | Four rings, three drawing apps, boundary switching, 28 Dec 2026, `6f8e8539f` | 42/42 correct offscreen images, 0 SMMU faults. Mid-submission switching had corrupted 7 images. |
| Host-verified | MLX `affine_qmm_t`, bfloat16 gs64 b4, ISAM variant, 32×32×32 block, `df4bef3b8` | ISA analysis showed 160 → 0 lane exchanges and 24 → 19 registers |
| Compiler measurement | One large QuartzCore blur shader, sparse bitsets, `5c309fd77` | Peak **713 MB → 275 MB**. Generated code matched across 546 functions compiled both ways. |
| Host-verified | Pack updater on a simulated data volume | ABI and digest checks, dry run and recovery from failed rename |
| Host-verified | Weather-shaped read-only multi-pointer particle fragment shader (`CompactResidentTable`) | IR3 disassembly emits **0 global atomics**, hardware depth-plane stays `EARLY_Z`, and 16 consecutive draws reuse **1** fragment driver-UBO upload |
| Host-verified | Blender 4.2–5.3 multi-pass viewport pipeline (`dm-254`: offscreen `RGBA16Float` + `Depth32Float_Stencil8` + VS/FS 32-bit storage-image atomics + indirect `[[base_instance]]` + polyline overlay) | Pipeline compilation, reflection, two-pass rendering and readback copy complete with **0 errors** |
| Reported · retest | Window drag at 120 Hz, median frame interval | **p50 8.33 ms**. Input-to-display latency was not measured. |
| Reported · retest | Desktop blur, 10 layers | **4.62 ms** |
| Reported · retest | Maps Satellite (with Apple1 false, explicit imageblock path avoided) | **50.7–65.2 fps**, 0 command buffer (CB) errors |
| Pending · Batch G | MLX `Qwen3-0.6B-4bit` · prefill / decode | **378 tok/s** (2.7× prefill target) / **82–84 tok/s** |
| Pending · Batch G | MLX `Qwen2.5-3B-4bit` · prefill / decode | **84 / 22.4+ tok/s** |
| Pending · signed build | Compiler library size before / after the service split | **34.8 MB → 6.6 MB** estimate |
| Reported · retest | Peak compiler RAM for large shaders with sparse bitsets | **2.4 GB → 490 MB** |

Commit IDs refer to earlier runs in UniXNU-piano. Reported figures lack matching run logs in this export.
Batch G still needs to record prompt length, generated tokens, batch size and thermal state for the MLX comparison.
The instruction count alone cannot establish the 2.7× gain. The compiler size refers to the dylib only.

<a name="build"></a>

## Build and package from source

### 1. Build on Apple silicon

Use Xcode with the macOS SDK and Metal toolchain, Python 3.11+, Git, Homebrew and Rustup.
Run from a clean checkout at the repository root. The initial build fetches pinned sources, Python packages and Cargo dependencies.

```sh
brew install bison flex llvm ninja pkgconf zstd
rustup toolchain install nightly-2026-11-15 --component rust-src
export PATH="$(brew --prefix llvm)/bin:$(brew --prefix flex)/bin:$HOME/.cargo/bin:$PATH"
bash tooling/pipeline/bundle.sh "$PWD/out/metal"
```

For local sources, point `DIRECT_A830_MESA_GIT` at a bare Mesa repository containing
`cecc0e96d7193c72356a31abb0cc589e4fc0415e` and `DIRECT_A830_TRANSLATOR_GIT` at a metal2vulkan repository containing
`624bab3918de5b978e1101517abca2b4fa426565`. Either cache is optional.

[The build script](tooling/pipeline/bundle.sh) relinks the archived frontend, verifies the ad hoc signature and bundle paths,
checks that the Vulkan ICD is absent and exercises Core Animation against a mock device.

### 2. Package the signed bundle

```sh
python3 tooling/release/pack-enhancement-packs.py \
  --metal out/metal/pure-direct/NativeAdrenoMetal6.bundle --dist ./packs
shasum -a 256 ./packs/directmetal.manifest.json
```

The [packer](tooling/release/pack-enhancement-packs.py) reads [VERSION](VERSION) and includes
[15 checked shader libraries](prebuilt/mac/README.md). Use `--shaders DIR` for rebuilt shaders by filename.
Keep the signed bundle intact. The manifest records the architecture, ABI, archive digest and each member’s path, size and SHA-256.
For a local build, save the last command’s output as `SHA256SUMS` and transfer it over a trusted channel.

### 3. Run host checks

```sh
python3 scripts/ci/check-tree.py
python3 tooling/release/test-directmetal-directinfer-packs.py
python3 tooling/metal/test-turnip-icd-key.py
python3 tooling/metal/test-ws-ledger.py
python3 tooling/metal/test-metal-host.py
```

The tree check covers licences, includes and binary inputs. Pack tests use synthetic executables and real shaders.
The next two suites cover Turnip cache keys and WindowServer ledger accounting. The ledger suite needs a C++20 compiler
with AddressSanitizer and UndefinedBehaviorSanitizer. The last command requires Xcode for the frontend and trace harnesses.

Before a release, and after a change in `tooling/metal/direct-a830/`, run the engine tests too, with no failure. Neither the
bundle command nor CI runs them:

```sh
DIRECT_A830_ARCH=arm64 tooling/metal/direct-a830/build.sh --test
DIRECT_A830_ARCH=arm64 tooling/metal/direct-a830/build.sh --render-test
```

## Repository map

| Path | Start here for |
| --- | --- |
| [tooling/metal/c179/](tooling/metal/c179/) | Metal objects, encoders, capability answers and Core Animation tests |
| [tooling/metal/direct-a830/](tooling/metal/direct-a830/) | AIR translation, IR3 integration, PM4 emission, compiler plugin and kernel fixtures |
| [tooling/metal/nam-ssbo-range/](tooling/metal/nam-ssbo-range/) | Archived frontend and historical bridge patches. Some older recipes need the parent repository’s Git history. |
| [package/PianoA830/](package/PianoA830/) · [PianoDpu/](package/PianoDpu/) · [NativeGopDisplay/](package/NativeGopDisplay/) | Shared ABI, packet decoder and display headers |
| [tooling/pipeline/](tooling/pipeline/) · [tooling/release/](tooling/release/) · [prebuilt/mac/](prebuilt/mac/) | Bundle assembly, pack tools and shader inputs |
| [docs/](docs/) · [scripts/ci/](scripts/ci/) | Pack notes, capture provenance and export checks |

<a name="gallery"></a>

## Gallery

| Mission Control · 10.4 fps capture | SuperTuxKart · 10.8 fps capture |
| :---: | :---: |
| [![Mission Control opens and closes](docs/media/r5u6-g2-mission-control.gif)](docs/media/r5u6-g2-mission-control.gif) | [![SuperTuxKart race in motion](docs/media/r5u6-g4-stk-race.gif)](docs/media/r5u6-g4-stk-race.gif) |
| **Chrome · WebGL 2 · 20,000 triangles** | **Chrome · WebGPU · default flags** |
| [![WebGL 2 test scene](docs/media/r5u6-05-chrome-webgl.jpg)](docs/media/r5u6-05-chrome-webgl.jpg) | [![Chrome WebGPU test](docs/media/y12q-chrome-webgpu.jpg)](docs/media/y12q-chrome-webgpu.jpg) |

<p align="center">
  <a href="docs/media/r5u6-t1-testufo-chrome.jpg"><img src="docs/media/r5u6-t1-testufo-chrome.jpg" width="60%" alt="Chrome · TestUFO · 120 Hz"></a>
</p>

TestUFO in Chrome reported 120 fps at 120 Hz after settling for 30 seconds.
These November and December captures predate this RC. GIF rates reflect recording speed.
[Capture details and SuperTuxKart credit](docs/media/SOURCES.md).

<a name="faq"></a>

## FAQ

<details>
<summary>Can I install this on a stock Mac or another Adreno device?</summary>

The bundle depends on the A830 user client, display integration and system trust policy supplied by UniXNU-piano.
The pack updates an existing installation. It cannot install a kernel driver or bootstrap macOS.

</details>

<details>
<summary>Why are there Turnip sources if the bundle has no Vulkan ICD?</summary>

The Direct path reuses Mesa compiler and layout code and emits PM4 itself. The checkout retains bridge patches and tests.
The older racing capture shows a game using Vulkan over Metal. That describes the game’s API path.

</details>

<details>
<summary>What should I check if the update fails or an app still uses the old driver?</summary>

Check the manifest digest, the running ABI and system trust first. A process can keep its original code mapped until restart.
The pack persists across reboots of the same userland. Reapply a compatible pack after a full system update replaces that stage.

</details>

<details>
<summary>Does DirectMetal include MLX models or DirectInfer?</summary>

MLX uses the Metal compute path. Model weights and the separate DirectInfer pack for CPU and Hexagon workloads are outside this distribution.

</details>

<a name="credits"></a>

## Clean-room implementation and redistribution

The driver implements the required interfaces independently. The export includes open-source components,
interface declarations, a text link stub and project-built shaders. It distributes **no Apple implementation code
and no vendor firmware**. Supply the SDK and Metal tools locally. Keep the applicable licences, notices and
corresponding source with any redistribution as their terms require.

## Acknowledgements and licences

- **UniXNU** and **UniXNU-piano** provide the platform, kernel integration and device testing behind this export.
- **yzddmr6 / onepluspad-2pro-macos** contributed the compiler service interface and capability work documented in [service provenance](tooling/metal/direct-a830/service/UPSTREAM).
- **sqlsec / Snapdragon-Hackintosh** and **xiaomipad-8pro-mainline** advanced the Snapdragon platform and Linux bring-up work.
- **Mesa Freedreno / Turnip** supply IR3, register definitions and layout code. **Apple `mlx`** supplies the ML workloads used to exercise the compute path.
- Thanks to the **NativeMetal**, **AdrenoMetal** and **metal2vulkan** projects, all upstream maintainers, and community contributors who developed, tested and documented these paths.

[GPL-2.0-or-later](LICENSE) applies to the project. [MIT](LICENSES/MIT.txt), BSD and other component terms remain in force.
See [NOTICE](NOTICE), [component licences](LICENSES/) and [upstream revisions](tooling/metal/UPSTREAM).
