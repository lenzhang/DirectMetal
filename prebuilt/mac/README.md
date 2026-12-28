<!-- SPDX-License-Identifier: BSD-2-Clause-Patent -->
# DirectMetal shader libraries

The 15 MIT-licensed libraries in `metallib/` come from 14 Metal sources and
`kernels/generic_private.ll` under `tooling/metal/direct-a830/`. The original
build used the Metal compiler or `llvm-as`, followed by `metallib`.

The packer checks the original SHA-256 values in
`tooling/release/metallib.sha256`. From the repository root, verify them with

```sh
(cd prebuilt/mac/metallib && shasum -a 256 -c ../../../tooling/release/metallib.sha256)
```

Pass `--shaders DIR` to the packer to supply rebuilt libraries by filename.
The signed plugin bundle is packaged separately from this directory.
