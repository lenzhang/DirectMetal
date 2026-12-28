<!-- SPDX-License-Identifier: GPL-2.0-or-later -->
# DirectMetal

DirectMetal is a Metal 3/4 userland driver for the Adreno 830 on native
macOS arm64e. Version **1.0.0-rc** targets the Piano A830 user-client ABI 6.
It requires a matching kernel driver and system integration.

`NativeAdrenoMetal6.bundle` contains the Metal plugin, the Direct runtime
(`libpiano_a830_direct.dylib`) and an out-of-process compiler
(`libpiano_a830_compiler.dylib`) loaded by the Metal compiler service.
The Direct path uses Mesa's Freedreno compiler components and ships without
a Vulkan ICD. The source tree also includes bridge recipes, probes and host
tests. Historical bridge and system deployment recipes may require the
original project and its Git history.

## Build on an Apple silicon Mac

Use Xcode with its Metal toolchain and macOS SDK, Python 3.11 or later,
Homebrew, Rustup and Git. Run from the repository root in a clean checkout.
The initial build needs network access for pinned sources, Python build
packages and Cargo dependencies.

```sh
brew install bison llvm ninja pkgconf zstd
rustup toolchain install nightly-2026-11-15 --component rust-src
export PATH="$(brew --prefix llvm)/bin:$HOME/.cargo/bin:$PATH"
bash tooling/pipeline/bundle.sh "$PWD/out/metal"
```

To reuse local sources, set `DIRECT_A830_MESA_GIT` to a bare Mesa repository
containing `cecc0e96d7193c72356a31abb0cc589e4fc0415e` and
`DIRECT_A830_TRANSLATOR_GIT` to a metal2vulkan repository containing
`624bab3918de5b978e1101517abca2b4fa426565`. Each variable is optional.
The build uses the archived frontend in this checkout, verifies the ad hoc
signature and runs Core Animation against a mock device. Use the resulting
`out/metal/pure-direct/NativeAdrenoMetal6.bundle` for packaging.

## Make the release pack

```sh
python3 tooling/release/pack-enhancement-packs.py \
  --metal out/metal/pure-direct/NativeAdrenoMetal6.bundle --dist ./packs
shasum -a 256 ./packs/directmetal.manifest.json
```

The packer reads `VERSION` and writes `directmetal-1.0.0-rc-arm64e.tar.zst`
and `directmetal.manifest.json`. It includes the signed bundle and
[15 checked shader libraries](prebuilt/mac/README.md). The manifest records
the ABI, architecture, archive digest and each member's size and SHA-256.

## Hot-install on a compatible system

Place both files together in `./packs`. Obtain the **manifest** SHA-256 from
a trusted build or release channel. The manifest is unsigned. Replace
`<sha256>` with that digest before running the command.

```sh
sudo piano-update install --pack directmetal --from ./packs --manifest-sha256 <sha256>
```

Use a pack-aware `piano-update` and a build the system trusts. Append
`--dry-run` to verify first. Reopen affected applications or restart their
services to load the new code. See [pack compatibility](docs/directmetal-directinfer.md).

## Host checks

```sh
python3 tooling/release/test-directmetal-directinfer-packs.py
python3 tooling/metal/test-turnip-icd-key.py
python3 tooling/metal/test-ws-ledger.py
python3 tooling/metal/test-metal-host.py
```

The pack tests use synthetic programs and the real shaders. The ledger
tests use a C++20 compiler with sanitizers. The last command requires Xcode
and exercises the frontend and trace harnesses.

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for project and component terms.
