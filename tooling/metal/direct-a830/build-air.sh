#!/bin/bash
# SPDX-License-Identifier: MIT
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
out=$1
arch=$2
archive=$3
# BEGIN NAM metadata
nam_source=${4:-}
# END NAM metadata
revision=624bab3918de5b978e1101517abca2b4fa426565
toolchain=nightly-2026-11-15
repo=${DIRECT_A830_TRANSLATOR_GIT:-"$out/translator.git"}
lineage="$here/../nam-ssbo-range/source/bridge-inputs/patches"
patches=(
  "$here/../translator-rebase/fork/0010-translator-Ignore-undeclared-function-constant-values.patch"
  "$lineage/air-generic-private-pointers-installed.patch"
  "$lineage/fork-0016-specialized-name-links.patch"
  "$lineage/fork-0018-specialized-linked-functions-closed-before-linking.patch"
  "$lineage/stitching-link-installed.patch"
  "$lineage/stitching-link-tests-installed.patch"
  "$lineage/stitching-signature-relax-installed.patch"
  "$lineage/stitching-signature-relax-tests-installed.patch"
  "$lineage/stitching-signature-relax-realpair-tests-installed.patch"
  "$lineage/air-mps-linked-pipeline-installed.patch"
  "$lineage/bridge-0010-core-image-kernel-libraries.patch"
  "$lineage/bridge-0012-srgb-extended-range-blend-rounded-model.patch"
  "$lineage/fork-0015-unattached-color-reads.patch"
  "$lineage/bridge-0004-fold-constant-global-field-loads.patch"
  "$lineage/macos-0002-lowering-access.patch"
  "$lineage/translator-device-buffer-descriptor-range.patch"
  "$lineage/translator-device-buffer-use-range.patch"
  "$lineage/bridge-0008-llvm-bitreverse.patch"
  "$here/air/0012-translator-Keep-fallback-function-constants-undefined.patch"
  "$here/air/0013-translator-loop-unroll-request-to-OpLoopMerge.patch"
  "$lineage/air-buffer-table-vector-offsets-installed.patch"
  # S47 02-fix-port-dropped-rebase2-1216
  "$here/air/0030-translator-array-buffer-element-layout.patch"
  "$here/air/0031-translator-array-buffer-surface.patch"
  "$here/air/0032-translator-air-inline-asm.patch"
  "$here/air/0033-wave3-independent-function-handles.patch"
  "$here/air/0034-macos-0003-gmark-deferred.patch"
  # S47 01-fix-translator-cargo-red-1216: three test/data companions for applied behaviour patches.
  # 0035 is the bless the line never ran: the raster-order patch compiled fetch_ordered on
  # swiftshader where the table held a refusal, and 0013's DontUnroll LoopControl moved every
  # atomics cell -- output changed under an unchanged key, the bump covered by the SEMANTICS_VERSION
  # 1938 sed below; the patch is the ignored bless test's own output on this lane. 0036 carries
  # bridge-0008's BASES count 31->32 (bitreverse); the fork line keeps that hunk in
  # recover-c178.patch, which this line does not stage. 0037 adds fork-0015's unattached_reads to
  # the encoding test's strip list. Test code and test data only: the library bytes are unchanged.
  "$here/air/0035-translator-bless-golden-hashes-after-raster-order-and-loop-unroll.patch"
  "$here/air/0036-translator-Test-bases-count-includes-bitreverse.patch"
  "$here/air/0037-translator-Test-inputs-encoding-strips-unattached-reads.patch"
  # S47 01-fix-m2v-air-e0609-next-1216: port of the lineage's
  # stitching-link-diagnostics-c179.patch (the RETIRED pending row): stitching-link-tests-installed's
  # assert_call_refusal reads the `reason` field, so the field must exist before the air test target
  # builds (else stitching_tests.rs:174 fails with E0609). Contextual hunks, identical +/- content;
  # verified applying on the 0030-0034 stack. The unlanded port-later branch carries the same rebase
  # as its air/0040 -- a land run keeps exactly one.
  "$here/air/0041-stitching-link-diagnostics-c179.patch"
  # S47 01-fix-land-port-later-ab-1216 batch A (formerly air/0065-0068 on
  # claude/02-fix-port-dropped-later-a-1216). 0062 is re-anchored after 0033's
  # table.rs test: the old hunk's anchor (the set/words test's closing brace)
  # is occupied by 0033's added test on this line; the test body is unchanged.
  # S47 01-fix-laterab-ca-varying-1216: bridge-0001-optional-constant-output-members is retired
  # (RETIRED.txt) and its test companion 0038 leaves with it. The patch suppresses the
  # NeedsInput FunctionConstant refusal this line answers by zeroing the constant
  # (render/GraphicsSpecialization.rs:198-221), so a vertex output member fed by an unset
  # constant compiles as undef, its varying dies, ir3 emits no output for the slot the
  # fragment reads, and link_pass refuses with fragment varying has no vertex producer.
  "$lineage/bridge-0009-patch-with-no-control-points.patch"
  "$here/air/0060-tests-patch-with-no-control-points.patch"
  "$lineage/air-maps-function-groups.patch"
  # translator-opencl-image-reflection stays applied: an OpenCL barrier backport
  # job may touch nearby lines, so it is never retired (01-fix-land-port-later-ab).
  "$lineage/translator-opencl-image-reflection.patch"
  "$here/air/0061-tests-opencl-image-reflection.patch"
  "$lineage/wave2-specialized-function-handles.patch"
  "$here/air/0062-tests-specialized-function-handles.patch"
  # S47 01-fix-land-port-later-ab-1216 batch B (formerly air/0074-0075 on
  # claude/02-fix-port-dropped-later-b-r2-1216, renumbered after this line's
  # highest). stitching-link-diagnostics-c179 itself is air/0041 (landed earlier by 01-fix-m2v-air-e0609-next-1216)
  # (contextual hunks, identical +/- content); its reason field must be staged
  # before the air test target builds (stitching-link-tests-installed's
  # assert_call_refusal reads it). The loop's validation-fixtures include keeps
  # rate-map-tests' two fixtures applied wherever the array order ends up.
  "$lineage/reflection-rate-map-installed.patch"
  "$lineage/reflection-sizeless-rate-map-installed.patch"
  "$lineage/fork-0021-turnip-dont-care-stores.patch"
  "$here/air/0063-tests-fork-0021.patch"
  "$lineage/reflection-rate-map-tests-installed.patch"
  # S47 02-fix-port-dropped-rebase3-1216
  # S47 02-fix-port-dropped-rebase3-1216: the metallib trio and the threadgroup zero-fill pair,
  # rebased for the Direct stage. Nothing here has to apply earlier than next's entries: the trio
  # touches only metal2vulkan-air/src/{bitcode,container} and the pair only metal2vulkan/src/{lower,
  # memory,spirv/interp,tests}, files no entry above them reaches (0013's tests/mod.rs hunk sits at
  # line 75, the pair's at 155). The numbers follow next's highest (0041).
  "$here/air/0042-air-legacy-metallib.patch"
  "$here/air/0043-app-0001-mtlb-22.patch"
  "$here/air/0044-app-0002-fat-slice-unwrap.patch"
  "$lineage/translator-threadgroup-zero-fill.patch"
  "$lineage/translator-threadgroup-explicit-zero-operands.patch"
  # The pair moves 114 golden-hash cells (six rows across the committed profiles), so the table is
  # re-blessed here instead of left stale under the bumped version -- the treatment 0035 gives the
  # raster-order and loop-unroll output. The bless test's own output on this lane.
  "$here/air/0048-translator-bless-golden-hashes-after-threadgroup-zero-fill.patch"
  # The GL front-end group (air-gld-prefix, gl-coreir-prefix-policy as air/0045, the abi set,
  # final15) keeps its own order: air-gld-prefix renames the air.* call prefix that 0045's enum
  # layout and final15's gl_prefix_enabled read, and 0045's hunks anchor on the FunctionGroups the
  # Direct stage replaced with VisibleFunctionReferences.
  "$lineage/air-gld-prefix.patch"
  "$here/air/0045-gl-coreir-prefix-policy.patch"
  "$lineage/gl-frontend-abi-flat-installed.patch"
  "$lineage/gl-frontend-abi-module-installed.patch"
  "$here/air/0046-gl-frontend-abi-tests-installed.patch"
  "$here/air/0047-gl-frontend-abi-module-merged-lists-installed.patch"
  "$lineage/final15-system-options-translator.patch"
  "$here/air/0064-translator-reflection-sizeless-pointee.patch"
  "$here/air/0065-translator-packed-vector-array-pointee.patch"
  "$here/air/0066-translator-reflection-specialized-adce-reads.patch"
  # Conformance D14 (G087): a fragment simdgroup lane on the 32-lane clusters of a 64-lane stage.
  "$here/air/0067-translator-fragment-lane-on-cluster32.patch"
  # W-159 (cap-simdgroup-matrix-1223): bfloat-result 8x8 products and matrix blocks through
  # pointers loaded from memory (Tint's argument buffers) lower instead of refusing; its
  # interpreter test compares tests/simdgroup-matrix/forms.metal with an Apple GPU byte for byte.
  # Only crates/metal2vulkan{,-air}/** paths, so the include filter below applies all of it.
  # Renumbered 0067 -> 0068 when both branches met on the 92 line (0067 is the D14 lane patch).
  "$here/air/0068-translator-simdgroup-matrix-bf16-results-and-loaded-pointer-blocks.patch"
  # S47 01-fix-lineage-test-hunks-1216: 0010's test companion. The fork recipe git-am's 0010 and
  # 0011 together; the Direct line carried only the behaviour patch, leaving the two canon tests
  # expecting the typed FunctionConstantIndex error the `continue` replaced.
  "$here/../translator-rebase/fork/0011-translator-Test-ignoring-undeclared-function-constant-values.patch"
  # Read-only BDA places: per-slot NonWritable member types, with wide loads conservative.
  "$here/air/0069-translator-read-only-device-places.patch"
  # Loaded-pointer writes/ordered accesses invalidate the PSB proof, including with no slot.
  "$here/air/0070-translator-read-only-dynamic-legality.patch"
  # Bless the 1,225 output cells changed by the final read-only decorations (83 rows, 19 profiles).
  "$here/air/0071-translator-read-only-golden-hashes.patch"
  # Tessellation (feat-tessellation-1224): a fragment [[primitive_id]] behind the evaluation stage
  # links instead of refusing; gfx/DirectGraphicsCompiler.c stores Metal's value in the hull stage.
  # Written as 0069 to 0072 on the 93u3 line, renumbered behind the read-only places here.
  "$here/air/0072-translator-fragment-primitive-id-behind-tessellation.patch"
  # 0073: the hull stage reads a patch's factors only where the bound buffer holds them all.
  "$here/air/0073-translator-control-stage-reads-whole-factor-records.patch"
  # 0074: a per-instance patch input steps at any rate, from the draw's base instance.
  "$here/air/0074-translator-patch-input-instance-step-rate.patch"
  # 0075: simdgroup and quadgroup functions in a post-tessellation vertex function.
  "$here/air/0075-translator-evaluation-stage-simdgroups.patch"
  # W-223: a load LLVM merged out of a float4 and a narrower alternative states the float4's width
  # and alignment; with the narrow side bound it is reduced to what is read (MPS convolution biases).
  "$here/air/0076-translator-loads-merged-from-two-widths.patch"
  # W-223: a nearest pixel-coordinate sampler that does not clamp to the edge samples the texel's
  # centre; a whole-number coordinate over the size could round into the texel before it. Blesses the
  # 114 output cells this moves (six rows, 19 profiles).
  "$here/air/0077-translator-nearest-pixel-sampler-texel-centre.patch"
  "$here/air/0079-translator-runtime-matrix-transpose.patch"
  # slim-matrix-1227: an 8x8 product reads its cells from lanes at constant distances. Blesses the
  # output cells this moves.
  "$here/air/0080-translator-matrix-products-at-constant-distances.patch"
  # Precise float functions and divisions at the last place Metal states (1227), fast ones unchanged:
  # the bounds, routines and attribution are in air/slim-precise/UPSTREAM.md.
  "$here/air/0081-translator-precise-scalar-math.patch"
  "$here/air/0081-translator-precise-golden-hashes.patch"
  # MLX's 6-bit products (1227): llvm.smin.i5 and the like, at whatever width LLVM narrowed a value to.
  "$here/air/0082-translator-llvm-integer-operations-of-any-width.patch"
  # slim-bundles-1227: a shader's render command keeps its draw as the command processor takes it.
  # Blesses the output cells this moves.
  "$here/air/0085-translator-render-commands-in-hardware-terms.patch"
  # maps-gpu-perf-1227: a store whose address tells its loop's turn (out[id * 16 + i]) takes no barrier
  # each turn. The golden cells it moves are blessed behind 0085.
  "$here/air/0082-translator-lockstep-loop-turn.patch"
  # maps-gpu-perf-1227: simdgroup_barrier(mem_none) (MLX's matrix products, every step) emits nothing on
  # emulated simdgroups. Blesses the 14 output cells this moves (one kernel).
  "$here/air/0084-translator-simdgroup-barrier-of-no-memory.patch"
  # maps-gpu-perf-1227: 0082 by remainders, so also for two stores a turn and for a loop inside others (MLX's
  # dequantizing block loader). Moves no golden cell.
  "$here/air/0085-translator-lockstep-turns-by-remainder.patch"
  "$here/air/0085-translator-lockstep-golden-hashes.patch"
  # Operations of the system's shaders (1227): addresses in constant tables, resource lists a pointer mixes, constants
  # worked out from function constants, macOS 27's tensor calls, atomic waits. air/slim-system/UPSTREAM.md.
  "$here/air/0083-translator-system-shader-pointers.patch"
  # fix-mlx-qmm-prefill-1227: a copy known to a multiple of two bytes (MLX's block loaders: a vector of
  # bfloats, align 2) goes by halves, not by bytes.
  "$here/air/0086-translator-copies-by-halves.patch"
  # Object and mesh functions (1228): each is a compute pipeline of its own here, with a kernel's push window.
  # Only functions compiled so change, and no released build has any: the semantics version stays.
  "$here/air/0087-translator-mesh-function-own-push-window.patch"
  # Shader residency queries (1228): the A830 answers sparse_color::resident() itself, page by page.
  "$here/air/0088-translator-residency-of-the-device.patch"
  # patch_control_point<T>::size() in debug libraries and functions not inlined (1228): the patch attribute's number.
  # Such functions were refused, so no key changes meaning: the semantics version stays.
  "$here/air/0089-translator-number-of-control-points.patch"
  # Weather's particle pass (1225): an argument buffer's texture, sampler or function table is one row's
  # read, not a 16-step search (HandleDomain::SlottedTable; HandleTable.hpp makes the IDs and the rows).
  "$here/air/0078-translator-slotted-handle-tables.patch"
  # Weather's particle pass & dynamic pointers (1230): CompactResidentTable searches the resident set in a
  # wave-uniform loop (0 unrolled steps, ceil(log2 N) iterations) and drops unread ExecutionStatus miss atomics,
  # keeping read-only pointer fragment shaders on Early-Z / LRZ and reusing one stage upload across draws.
  "$here/air/0090-translator-compact-resident-pointer-domain.patch"
  # Emulated object functions dispatched via multi-region drawMeshThreads: (partial object threadgroups) index
  # their output slot at base + WorkgroupId over ceil(threads_per_grid / L) instead of raw WorkgroupId.
  "$here/air/0091-translator-emulated-object-multi-region-slots.patch"
  # What Apple's OpenGL renderer generates: a discard in a module without a Metal language version, and byte buffers with
  # the element size of what they are read by.
  "$here/air/0092-translator-opengl-discard-and-byte-buffers.patch"
  # A shader's own samplers in constant tables, copies and choices, and pointers that walk a table whose rows hold
  # pointers (UniXNU issue #38). All of it was refused: no golden cell moves.
  "$here/air/0093-translator-constexpr-samplers-in-tables.patch"
  # 0090's own unit test did not compile, and with it no unit test of the crate. Test code only.
  "$here/air/0094-translator-Test-compact-resident-table-runs-the-module.patch"
  # OpenCL kernels (W-549): mul24, mad24, mad and prefetch. All of it was refused: no golden cell moves.
  "$here/air/0095-translator-opencl-integer-and-hint-operations.patch"
  # Libraries built with debug information (W-574). All of it was refused: no golden cell moves.
  "$here/air/0096-translator-debug-information.patch"
)
standalone_patch="$here/render/standalone-stage.patch"
ordered_attachment_patch="$lineage/translator-framebuffer-raster-order-groups.patch"
# Explicit imageblocks of fragment functions, in ordered color attachments (W-571), on top of the patch above.
# All of it was refused: no golden cell moves.
imageblock_patch="$here/air/0097-translator-fragment-imageblocks-in-color-attachments.patch"
patch_ids=$(shasum -a 256 "${patches[@]}" "$standalone_patch" "$ordered_attachment_patch" "$imageblock_patch" | cut -d ' ' -f1 | paste -sd ' ' -)
source_id="$revision $(shasum -a 256 "$0" | cut -d ' ' -f1) $patch_ids"
# BEGIN NAM metadata
source_id="$revision $(sed '/^# BEGIN NAM metadata$/,/^# END NAM metadata$/d' "$0" | shasum -a 256 | cut -d ' ' -f1) $patch_ids"
# END NAM metadata
mkdir -p "$out"
if [ ! -f "$out/translator/Cargo.toml" ] ||
   [ "$(cat "$out/translator-revision" 2>/dev/null || true)" != "$source_id" ]; then
  if [ -z "${DIRECT_A830_TRANSLATOR_GIT:-}" ]; then
    if [ ! -d "$repo" ]; then git init --bare "$repo"; fi
    if ! git -C "$repo" cat-file -e "$revision^{commit}"; then
      git -C "$repo" fetch --depth=1 https://github.com/steelbrain/metal2vulkan.git "$revision"
    fi
  fi
  stage=$(mktemp -d "$out/translator.XXXXXXXX")
  trap 'rm -rf "$stage"' EXIT
  git -C "$repo" archive "$revision" | tar -x -C "$stage"
  /usr/bin/patch -s -f -F 0 -V never -r /dev/null -d "$stage" -p1 -i "${patches[0]}"
  # The installed patch anchors this insertion after c179's bounded-slot
  # constant. In the pinned upstream tree the preceding constant is POINTER_BYTES.
  sed -e "s|^ /// Above this many possible slots, use the existing whole-cell analysis\\.$| /// The store size of a pointer (the AIR datalayout's \`p:64\`).|" \
      -e 's/^ const MAX_BOUNDED_SLOTS: u64 = 32;$/ const POINTER_BYTES: i64 = 8;/' "${patches[1]}" |
    /usr/bin/patch -s -f -F 0 -V never -r /dev/null -d "$stage" -p1
  # Direct links the AIR compiler without the Vulkan runtime. A lineage patch's
  # cache hunk is anchored to the installed compiler's semantics version (git
  # takes the first pattern that matches, so the exclude precedes the includes)
  # and the closing sed below sets the Direct line's version. The docs include
  # lets a ported patch's own test read the ledger row it adds (docs are not
  # compiled; only shader-perf4-api and shader-perf4 carry a docs hunk). The refusal-surface reach table goes with the
  # docs ledger (0032 adds InlineAsm to both; refusal_surface.py --check reads them together). The
  # reflection-fixtures include keeps reflection-rate-map-tests-installed's two rate_map fixtures
  # applied wherever the array order ends up (01-fix-land-port-later-ab batch B).
  git -C "$stage" init -q
  for ((i = 2; i < ${#patches[@]} - 1; ++i)); do
    git -C "$stage" apply --exclude='crates/metal2vulkan/src/cache/mod.rs' \
      --include='crates/metal2vulkan/**' --include='crates/metal2vulkan-air/**' \
      --include='docs/**' --include='scripts/refusal-surface/reach.tsv' \
      --include='crates/metal2vulkan-validation/fixtures/public/reflection/**' "${patches[i]}"
  done
  git -C "$stage" apply --exclude='crates/metal2vulkan/src/cache/mod.rs' "${patches[i]}"
  git -C "$stage" apply "$standalone_patch"
  # The raster-order patch's own test hunk sits outside lower/fragment/: name the other paths the
  # patch really touches (its unit test, the fixture-expectation ledger, the API docs) so they
  # apply too. The cache hunk stays out by design (the sed below sets this line's version).
  git -C "$stage" apply \
    --include='crates/metal2vulkan/src/lower/fragment/**' \
    --include='crates/metal2vulkan/src/tests/engine_fragment.rs' \
    --include='crates/metal2vulkan/tests/public_fixture_expectations_engine.tsv' \
    --include='docs/API.md' \
    "$ordered_attachment_patch"
  git -C "$stage" apply "$imageblock_patch"
  # The threadgroup zero-fill pair changes translated output (a zeroinitializer threadgroup global
  # gains its zero-fill barrier), so the staged semantics version moves with the port: one above
  # whatever this line already closes at (1938 here, the cargo-red lane's bump), i.e. 1939. The
  # pair's own cache hunks (1926->1928->1929 on the NAM line) are excluded at apply like every
  # other cache hunk, so this sed is the only place the Direct line's version is set. 0068 turns
  # two refusals into translations (a bfloat-result product, a block through a loaded pointer),
  # an output change under an unchanged key: 1940. 0069 marks read-only device places and 0070
  # removes that mark where a loaded pointer can write or order the access: 1942 on the ABI 5
  # line, 1943 here, above every line that ships either. 0076 changes the loads LLVM merged from
  # two widths and 0077 the coordinates of nearest pixel samplers: 1946 on their own line. 1947
  # on the composed line, above every line that used 1944 to 1946 (convolution, tessellation,
  # handle tables). Every step of that line has a number of its own: 1948 with memoryless targets, 1949 with joined uploads,
  # 1950 with 0078 (slotted handle tables: a shader reads a handle table in another order), 1951 on the tessellation branch
  # (0072: a refusal becomes a translation; 0073: what the control stage reads; 0074 and 0075: two more refusals), 1953 with both.
  # 1952 is the Apple1 / Apple2 rows alone (min_lod_clamp, ICB records), 1954 those rows with all of the above.
  # 1955 adds AIR 2.7 matrix blocks with runtime transpose flags.
  # 1956 adds 0080 (matrix products exchange at constant distances, and reorder sums that may be).
  # 1957 answers precise float functions and divisions by corrected routines (0081).
  # 1958 adds 0082 (integer operations of any width: a refusal becomes a translation).
  # 1959 adds 0085 (a render command record is 2560 bytes, with its draw in hardware terms).
  # 1960 leaves out the lockstep barrier of an access whose address tells its loop's turn (0082).
  # 1961 leaves out a simdgroup barrier that names no memory (0084).
  # 1962 leaves out the lockstep barriers of addresses that tell a loop's turns by remainder (0085).
  # 1963 adds 0083 (system shader operations: refusals become translations).
  # 1964 copies by halves where both places are known to a multiple of two (0086).
  # 1965 asks the device for the residency a function reads (0088).
  # 1966 searches resident pointer tables by a compact loop without unread ExecutionStatus atomics (0090).
  # 1967 places multi-region emulated object slots at base + WorkgroupId over ceil(threads / L) (0091).
  # 1968 translates the OpenGL renderer's discards and byte buffers (0092: two refusals become translations).
  # 1969 translates samplers in constant tables and pointers that walk tables of pointers (0093: refusals become translations).
  # 1970 translates what OpenCL kernels add: mul24, mad24, mad and prefetch (0095: refusals become translations).
  # 1971 translates libraries built with debug information (0096: refusals become translations).
  # 1972 translates explicit imageblocks of fragment functions without an interlock (0097: refusals become translations).
  sed 's/^pub const SEMANTICS_VERSION: u32 = 1922;$/pub const SEMANTICS_VERSION: u32 = 1972;/' \
    "$stage/crates/metal2vulkan/src/cache/mod.rs" > "$stage/cache-version"
  mv "$stage/cache-version" "$stage/crates/metal2vulkan/src/cache/mod.rs"
  rm -rf "$stage/.git"
  if [ -d "$out/translator" ]; then rm -rf "$out/translator"; fi
  mv "$stage" "$out/translator"
  printf '%s\n' "$source_id" > "$out/translator-revision"
  trap - EXIT
fi

mkdir -p "$out/air" "$out/rt" "$out/gfx" "$(dirname "$archive")"
rsync --checksum "$here/rt/air.rs" "$out/rt/air.rs"
gfx_source=$(mktemp "$out/gfx/air.XXXXXXXX")
cp "$here/gfx/air.rs" "$gfx_source"
TMPDIR="$out/gfx" /usr/bin/patch -s -f -F 0 -V never -r /dev/null "$gfx_source" < "$here/render/graphics-texel-buffer.patch"
if cmp -s "$gfx_source" "$out/gfx/air.rs"; then
  rm "$gfx_source"
else
  mv "$gfx_source" "$out/gfx/air.rs"
fi
rsync --checksum "$here/air/"Cargo.{toml,lock} "$out/air/"
rsync --checksum "$here/air/air.rs" "$out/air/compute.rs"
rsync --checksum "$here/air/LibraryCache.rs" "$out/air/"
rsync --checksum "$here/render/"{air.rs,GraphicsSpecialization.rs} "$out/air/"
# BEGIN NAM metadata
if [ -n "$nam_source" ]; then
  # Build the NAM entry points from a separate crate root so the original
  # AIR archive remains available for the existing shader cache identity.
  mkdir -p "$out/nam-air"
  rsync --checksum "$out/air/"{air.rs,compute.rs,GraphicsSpecialization.rs,Cargo.toml,Cargo.lock} "$out/nam-air/"
  rsync --checksum "$nam_source" "$out/nam-air/NAMLibraryAir.rs"
  printf '\ninclude!("NAMLibraryAir.rs");\n' >> "$out/nam-air/air.rs"
fi
# END NAM metadata
export PATH="$PATH:${CARGO_HOME:-$HOME/.cargo}/bin"
SDKROOT=$(xcrun --sdk macosx --show-sdk-path)
export SDKROOT
export MACOSX_DEPLOYMENT_TARGET=14.0
export CARGO_TARGET_DIR="$out/target-$arch"

cargo_home=${CARGO_HOME:-"$HOME/.cargo"}
rust_sysroot=$(rustc "+$toolchain" --print sysroot)
rustflags=("--remap-path-prefix=$out=/piano-direct-air"
           "--remap-path-prefix=$cargo_home=/cargo"
           "--remap-path-prefix=$rust_sysroot=/rust")
target=aarch64-apple-darwin
args=()
if [ "$arch" = arm64e ]; then
  target=arm64e-apple-darwin
  spec="$here/../c179/bridge-inputs/$target.json"
  args=('-Zbuild-std=std,panic_unwind' -Zjson-target-spec)
  rustflags+=(-Zpointer-authentication=-init-fini)
else
  spec=$target
fi
CARGO_ENCODED_RUSTFLAGS=$(printf '%s\x1f' "${rustflags[@]}")
export CARGO_ENCODED_RUSTFLAGS=${CARGO_ENCODED_RUSTFLAGS%$'\x1f'}
# BEGIN NAM metadata
if [ -n "$nam_source" ]; then
  # Single codegen unit for the NAM wrapper crate so every #[no_mangle] C entry
  # point shares one archive object with the compiler callbacks and is retained
  # by libpiano_a830_direct.dylib without perturbing cache-identity.
  cargo "+$toolchain" rustc --locked --release --manifest-path "$out/nam-air/Cargo.toml" \
    ${args[@]+"${args[@]}"} --target "$spec" -- -C codegen-units=1
else
# END NAM metadata
cargo "+$toolchain" build --locked --release --manifest-path "$out/air/Cargo.toml" \
  ${args[@]+"${args[@]}"} --target "$spec"
# BEGIN NAM metadata
fi
# END NAM metadata
built="$CARGO_TARGET_DIR/$target/release/libpiano_a830_air.a"
# Cargo's -C extra-filename (unit_id) hash keeps the absolute package URL of
# path dependencies outside the workspace even under trim-paths. The archive
# stores those member names and the Direct build tag hashes the archive bytes,
# so the linked dylib would differ between build paths. Zero the unit-hash
# token in the inline member-name table: the archive then hashes identically.
normalized=$(mktemp "$archive.XXXXXXXX")
trap 'rm -f "$normalized"' EXIT
python3 - "$built" "$normalized" <<'PY'
import os, re, stat, sys
path, normalized = sys.argv[1:]
with open(path, 'rb') as source:
    data = bytearray(source.read())
    mode = stat.S_IMODE(os.fstat(source.fileno()).st_mode)
assert data[:8] == b'!<arch>\n', path
off = 8
while off < len(data) - 60:
    hdr = data[off:off + 60]
    if hdr[58:60] != b'`\n':
        break
    size = int(hdr[48:58])
    name_field = hdr[:16].decode().strip()
    if name_field.startswith('#'):
        num, m = (int(x) for x in name_field[1:].split('/'))
        region = data[off + 60:off + 60 + m]
        fixed = re.sub(rb'(?<=-)[0-9a-f]{16}(?=\.)', b'0' * 16, bytes(region))
        data[off + 60:off + 60 + m] = fixed
    off += 60 + size + (size & 1)
with open(normalized, 'wb') as output:
    output.write(data)
    os.fchmod(output.fileno(), mode)
PY
if ! cmp -s "$normalized" "$archive"; then
  mv -f "$normalized" "$archive"
fi
