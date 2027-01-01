# SPDX-License-Identifier: MIT
render_air = custom_target('DirectRenderTests.air',
  input : 'DirectRenderTests.metal', output : 'DirectRenderTests.air',
  command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0',
             '-fno-fast-math', '-c', '@INPUT@', '-o', '@OUTPUT@'])
render_metal = custom_target('DirectRenderTests.metallib',
  input : render_air, output : 'DirectRenderTests.metallib',
  command : [xcrun, '-sdk', 'macosx', 'metallib', '@INPUT@', '-o', '@OUTPUT@'])
gl_clip_air = custom_target('DirectRenderGLClip.air',
  input : 'DirectRenderGLClip.metal', output : 'DirectRenderGLClip.air',
  command : [files('gl-language-air.sh'), '@INPUT@', '@OUTPUT@'])
scanout_air = custom_target('DirectScanoutKernels.air',
  input : '../present/DirectScanoutKernels.metal', output : 'DirectScanoutKernels.air',
  command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0',
             '-fno-fast-math', '-c', '@INPUT@', '-o', '@OUTPUT@'])
render_tests = executable('direct-render-tests',
  ['DirectRenderTests.cpp', 'DirectRenderMock.cpp', 'DirectPatchModel.cpp', 'DirectXRReference.c', 'DirectXRTests.cpp', 'DirectRuntimeTraceTests.cpp', 'DirectGlassReplayTests.cpp', freedreno_xml_header_files],
  cpp_args : ['-x', 'objective-c++', '-fobjc-arc'],
  include_directories : piano_inc,
  dependencies : [idep_nir, idep_mesautil, idep_libfreedreno_common, idep_libir3decode,
                  dependency('appleframeworks', modules : ['Foundation', 'IOSurface', 'Metal'])],
  link_with : piano_direct_test,
  override_options : piano_cpp)
progress_tests = executable('direct-progress-tests', ['DirectProgressTests.cpp', freedreno_xml_header_files],
  include_directories : piano_inc,
  dependencies : [idep_nir, idep_mesautil, idep_libfreedreno_common],
  link_with : piano_direct_library,
  override_options : piano_cpp)
test('direct-progress', progress_tests, suite : ['piano-direct-a830', 'piano-direct-render'])
render_env = environment()
render_env.set('PIANO_METAL_DIRECT_RENDER', '1')
render_env.set('PIANO_DIRECT_RENDER_MODE', 'auto')
foreach scenario : ['textured', 'format-targets', 'xr10-srgb', 'extended-blend', 'min-lod-clamp', 'xr10', 'video-textures', 'hdr', 'mesh', 'vsc-overflow', 'msaa', 'msaa8', 'sample-positions', 'shading-rates', 'memoryless', 'memoryless-scratch', 'accepted-free', 'clip-distance', 'points', 'lines', 'reversed-depth', 'stream-state', 'wide-attributes', 'wide-textures', 'vertex-amplification', 'tessellation', 'patch-shaders', 'mrt', 'constant-budget', 'warm', 'pipeline-key-library', 'chunking', 'chunk-retirement', 'lost-job-recovery', 'gmem-chunking', 'chunk-bo-pool', 'transient-fence-retirement', 'transient-charge-ib', 'encode-hotpath', 'render-pipeline', 'render-batch', 'upload-arena', 'upload-arena-measure', 'c-abi', 'texture-swizzle', 'sparse', 'ca-lut', 'policy', 'texel-buffer', 'optional-constants', 'function-tables', 'argument-textures', 'varying-handles', 'argument-texture-shapes', 'argument-cubic-pairs', 'fragment-subgroups', 'fragment-storage-textures', 'argument-pointers', 'fbf-selfcheck', 'fbf-upper-word', 'fbf-wait-set', 'fbf-pixel-correctness', 'pending-write-sync', 'import-alias-sync', 'sampled-attachment-order', 'visibility-query', 'pass-split', 'recorded-draws', 'recorded-packets', 'recorded-tiles', 'recorded-after-pass', 'fragmentless', 'memory-barrier', 'refused-draws', 'draw-state-groups', 'state-blocks', 'command-stream']
  test('direct-render-' + scenario, render_tests, args : [scenario, render_metal, render_air, scanout_air],
    env : render_env, suite : 'piano-direct-render')
endforeach
test('direct-render-compiler-restore-race', render_tests,
  args : ['compiler-restore-race', render_metal, render_air, scanout_air],
  env : render_env, suite : 'piano-direct-render')
test('direct-render-pipeline-flight', render_tests,
  args : ['pipeline-flight', render_metal, render_air, scanout_air],
  env : render_env, suite : 'piano-direct-render')
foreach scenario : ['lrz-layout-policy', 'lrz-passes', 'lrz-combined-depth-only', 'lrz-drawless-clear', 'lrz-color-copy', 'lrz-lifetime',
                    'lrz-packed-ibs']
  test('direct-render-' + scenario, render_tests, args : [scenario, render_metal, render_air, scanout_air],
    env : render_env, suite : 'piano-direct-render')
endforeach
test('direct-render-index-snapshot-lifetime', render_tests,
  args : ['index-snapshot-lifetime', render_metal, render_air, scanout_air],
  env : render_env, suite : 'piano-direct-render')
test('direct-render-index-snapshot-recycle', render_tests,
  args : ['index-snapshot-recycle', '-', '-', '-'],
  env : render_env, suite : 'piano-direct-render')
test('direct-render-live-index-lifetime', render_tests,
  args : ['live-index-lifetime', render_metal, render_air, scanout_air],
  env : render_env, suite : 'piano-direct-render')
# Six binding shapes, ten rounds each: about 40 s under TSan.
test('direct-render-maps-worker', render_tests,
  args : ['maps-worker', render_metal, render_air, scanout_air],
  env : render_env, suite : 'piano-direct-render', timeout : 120)
test('direct-render-pass-merging', render_tests,
  args : ['pass-merging', render_metal, render_air, scanout_air],
  env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
foreach scenario : ['binding-snapshots', 'canvas-passes', 'upload-join', 'pass-memory-threads']
  test('direct-render-' + scenario, render_tests, args : [scenario, render_metal, render_air, scanout_air],
    env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'], timeout : 120)
endforeach
test('direct-render-maps-pass-trace', render_tests,
  args : ['maps-pass-trace', render_metal, render_air, scanout_air],
  env : render_env, suite : 'piano-direct-render', timeout : 300)
test('direct-render-indexed-degenerate-triangles', render_tests,
  args : ['indexed-degenerate-triangles', render_metal, render_air, scanout_air],
  env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
test('direct-render-gl-clip-space', render_tests, args : ['gl-clip-space', render_metal, render_air, gl_clip_air],
  env : render_env, suite : 'piano-direct-render')
test('direct-render-child-ib-budget', render_tests,
  args : ['child-ib-budget', render_metal, render_air, scanout_air],
  env : render_env, suite : 'piano-direct-render')
test('direct-render-gpu-times', render_tests, args : ['gpu-times', '-', '-', '-'],
  env : render_env, suite : 'piano-direct-render')
foreach scenario : ['transient-credit', 'transient-stats', 'transient-readout', 'transient-blit-scratch',
                    'transient-staging-split', 'transient-progressive-retire', 'transient-queued-retire',
                    'transient-steady-decay', 'transient-burst-decay', 'retire-during-kernel-call',
                    'readback-outside-order', 'index-snapshot-idle']
  test('direct-render-' + scenario, render_tests, args : [scenario, '-', '-', '-'],
    env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
endforeach
test('direct-render-gmem-empty-tile-transfers', render_tests,
  args : ['gmem-empty-tile-transfers', render_metal, render_air, scanout_air],
  env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
test('direct-render-empty-sysmem-pass', render_tests,
  args : ['empty-sysmem-pass', render_metal, render_air, scanout_air],
  env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
test('direct-render-stream-digest', render_tests,
  args : ['stream-digest', render_metal, render_air, scanout_air],
  env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
test('direct-render-perf-profile', render_tests,
  args : ['perf-profile', render_metal, render_air, scanout_air],
  env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
test('direct-render-sysmem-batch-sync', render_tests,
  args : ['sysmem-batch-sync', render_metal, render_air, scanout_air],
  env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
test('direct-render-depth-plane', render_tests,
  args : ['depth-plane', render_metal, render_air, scanout_air],
  env : render_env, suite : 'piano-direct-render')
test('direct-render-private-scratch-ring', render_tests,
  args : ['private-scratch-ring', render_metal, render_air, scanout_air],
  env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
test('direct-render-optional-depth-tiling', render_tests,
  args : ['optional-depth-tiling', render_metal, render_air, scanout_air],
  env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
test('direct-render-optional-blend-tiling', render_tests,
  args : ['optional-blend-tiling', render_metal, render_air, scanout_air],
  env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
test('direct-render-coverage-tiling', render_tests,
  args : ['coverage-tiling', render_metal, render_air, scanout_air],
  env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
test('direct-render-argument-read-tiling', render_tests,
  args : ['argument-read-tiling', render_metal, render_air, scanout_air],
  env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
test('direct-render-pin-tables', render_tests,
  args : ['render-pin-tables', render_metal, render_air, scanout_air],
  env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'], timeout : 180)
test('direct-render-blit-transient-pool', render_tests,
  args : ['blit-transient-pool', render_metal, render_air, scanout_air],
  env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
foreach scenario : ['eager-submit-retirement', 'eager-pool-retirement', 'retired-owners']
  test('direct-render-' + scenario, render_tests, args : [scenario, render_metal, render_air, scanout_air],
    env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
endforeach
test('direct-render-framebuffer-fetch', render_tests, args : ['framebuffer-fetch', render_metal, render_air, scanout_air],
  env : render_env, suite : 'piano-direct-render')
test('direct-render-fragment-imageblock', render_tests, args : ['fragment-imageblock', render_metal, render_air, scanout_air],
  env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
test('direct-render-mapped-surface', render_tests, args : ['mapped-surface', render_metal, render_air, scanout_air],
  env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
test('direct-render-texture-transfer', render_tests, args : ['texture-transfer', render_metal, render_air, scanout_air],
  env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
test('direct-render-vertex-buffer-rebind', render_tests, args : ['vertex-buffer-rebind', render_metal, render_air, scanout_air],
  env : render_env, suite : 'piano-direct-render')
# Skia Graphite's pipeline as Chromium builds it (dual-source blending, W-089).
graphite_air = custom_target('GraphiteDualSource.air',
  input : 'GraphiteDualSource.metal', output : 'GraphiteDualSource.air',
  command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0',
             '-fno-fast-math', '-c', '@INPUT@', '-o', '@OUTPUT@'])
graphite_metal = custom_target('GraphiteDualSource.metallib',
  input : graphite_air, output : 'GraphiteDualSource.metallib',
  command : [xcrun, '-sdk', 'macosx', 'metallib', '@INPUT@', '-o', '@OUTPUT@'])
test('direct-render-dual-source', render_tests, args : ['dual-source', render_metal, graphite_metal, scanout_air],
  env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
# Registered in both suites: the engine suite run must exercise the runtime
# trace trigger tests.
test('direct-render-runtime-trace', render_tests, args : ['runtime-trace', render_metal, render_air, scanout_air],
  env : render_env, suite : 'piano-direct-render')
test('direct-runtime-trace', render_tests, args : ['runtime-trace', render_metal, render_air, scanout_air],
  env : render_env, suite : 'piano-direct-a830')
test('direct-descriptor-trace', render_tests, args : ['descriptor-trace', render_metal, render_air, scanout_air],
  env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
# Registered in both suites: the engine suite run must cover a draw past the access record.
test('direct-oversize-draw', render_tests, args : ['oversize-draw', render_metal, render_air, scanout_air],
  env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
test('direct-async-retire-verifier', render_tests, args : ['async-retire-verifier', render_metal, render_air, scanout_air],
  env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
test('direct-brsp-fbf-sp-invalidation', render_tests, args : ['brsp-fbf-sp-invalidation', render_metal, render_air, scanout_air],
  env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
test('direct-brsp-live-ablation', render_tests, args : ['brsp-live-ablation', render_metal, render_air, scanout_air],
  env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
test('direct-brsp-divergent-eq', render_tests, args : ['brsp-divergent-eq', render_metal, render_air, scanout_air],
  env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
test('direct-live-image-capture', render_tests, args : ['live-image-capture', render_metal, render_air, scanout_air],
  env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
test('direct-glass-replay', render_tests, args : ['glass-replay', render_metal, render_air, scanout_air],
  env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
test('direct-glass-async-replay', render_tests, args : ['glass-async-replay', render_metal, render_air, scanout_air],
  env : render_env, suite : ['piano-direct-a830', 'piano-direct-render'])
test('direct-render-no-vulkan', prog_python,
  args : [files('check_render_linkage.py'), piano_direct_client], suite : 'piano-direct-render')
# The Direct object layer's render pipeline reflection through its C entry point: a pipeline that
# was created is reflected (Blender's polyline pipelines were refused on pad1, Step 78).
reflection_tests = executable('direct-reflection-tests', 'DirectReflectionTests.c',
  link_with : piano_direct_library)
test('direct-pipeline-reflection', reflection_tests, args : [render_metal], suite : 'piano-direct-a830')
alias_target('piano-direct-render', piano_direct_mock, render_tests, stream_walk_tests, mapped_copy_tests, mapped_copy_exhaustive_tests, render_metal, graphite_metal, scanout_air, gl_clip_air)
