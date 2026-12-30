<!-- SPDX-License-Identifier: GPL-2.0-or-later -->
# DirectMetal and DirectInfer

Each pack ships as `<name>-<version>-arm64e.tar.zst` beside `<name>.manifest.json`. The manifest records the target architecture,
required kernel interface, archive SHA-256 and each file's relative path, size and SHA-256. This standalone checkout builds DirectMetal. DirectInfer is a separate product of the full UniXNU-piano project.

* **DirectMetal** carries the signed NativeAdrenoMetal bundle for Metal 3/4, its Direct library, the out-of-process compiler
  `libpiano_a830_compiler.dylib` and the 15 shaders from `prebuilt/mac/metallib`. Pass `--shaders DIR` to override shaders by name.
* **DirectInfer** carries `piano-aned-helper`, its CPU and Hexagon HMX/HVX workers for Core ML/ANE, the open DSP skeleton,
  and FastRPC libraries and tools. Optional `qwen4-infer`, `mlx` and `llama.cpp` files or directories under the input root are
  for deployable tools and configs only. Keep model weights, framework source trees and the tablet's own DSP runtime out of them.

## Build on the host

See the [standalone build and packaging commands](../README.md). The packer reads
`VERSION` unless passed `--version`. Leave the signed bundle intact. Use
`--shaders DIR` for rebuilt libraries stored outside the bundle.

## Install in macOS on the tablet

Use a userland with the pack-aware `piano-update`, Python 3.11+ and either Python's Zstandard support (3.14+) or `zstd`.
Copy the selected archive and manifest into one local directory. These manifests are unsigned. Take the manifest digest from
a trusted release's `SHA256SUMS`, especially when the files reside on Shared. Set the variables below to the respective digests.

```sh
sudo piano-update install --pack directmetal --from ./packs --manifest-sha256 "$METAL_SHA256"
sudo piano-update install --pack directinfer --from ./packs --manifest-sha256 "$INFER_SHA256"
```

Add `--dry-run` to verify only. The updater checks the running A830 user-client ABI via `MetalPluginName` or the PianoAne
control ABI via `machdep.piano_ane_state`. A mismatch stops the install. A matching pack updates only its userland files,
without a maintenance boot, ESP, kernel or trust-cache write. The desktop loads only a driver whose CDHashes are in the trust
cache read at boot, which a full OS update writes. UniXNU-piano `v1.3.1` and older do not check that: do not put in a driver of
another version there, the desktop is gone after the next restart. `v1.3.2` and newer refuse such a pack with nothing changed.
Restart the tablet after an install. The pack stays with this userland stage across boots; a full OS update brings its own.
