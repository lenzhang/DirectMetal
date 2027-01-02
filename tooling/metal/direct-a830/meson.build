# SPDX-License-Identifier: MIT
# Included from the pinned Mesa source tree by mesa-build.patch.
piano_headers = include_directories('piano')
piano_inc = [piano_headers, inc_src, inc_include, inc_freedreno, inc_spirv]
piano_rt_inc = include_directories('../freedreno/vulkan', '../vulkan/runtime/bvh')
piano_iokit = dependency('appleframeworks', modules : ['IOKit', 'CoreFoundation'])
piano_cpp = ['cpp_std=c++20']

xcrun = find_program('xcrun')
# Keep the tiled kernel in the Direct library. The plugin and its clients
# need neither a source compiler nor a path to the build-time fixtures.
tiled_mipmap_air = custom_target('tiled_mipmaps.air',
  input : 'kernels/tiled_mipmaps.metal', output : 'tiled_mipmaps.air',
  command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0',
             '-fno-fast-math', '-c', '@INPUT@', '-o', '@OUTPUT@'])
# The linker drops the raw AIR module's absolute source path.
tiled_mipmap_library = custom_target('tiled_mipmaps.metallib',
  input : tiled_mipmap_air, output : 'tiled_mipmaps.metallib',
  command : [xcrun, '-sdk', 'macosx', 'metallib', '@INPUT@', '-o', '@OUTPUT@'])
tiled_mipmap_header = custom_target('tiled_mipmaps_metallib.h',
  input : tiled_mipmap_library, output : 'tiled_mipmaps_metallib.h',
  command : [prog_python, '-c',
             'import pathlib, sys; print(",".join(map(str, pathlib.Path(sys.argv[1]).read_bytes())))',
             '@INPUT@'], capture : true)

video_codec_air = custom_target('video_codec.air',
  input : 'kernels/video_codec.metal', output : 'video_codec.air', depend_files : files('kernels/video_codec.h'),
  command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0',
             '-fno-fast-math', '-c', '@INPUT@', '-o', '@OUTPUT@'])
video_codec_library = custom_target('video_codec.metallib',
  input : video_codec_air, output : 'video_codec.metallib',
  command : [xcrun, '-sdk', 'macosx', 'metallib', '@INPUT@', '-o', '@OUTPUT@'])
video_codec_header = custom_target('video_codec_metallib.h',
  input : video_codec_library, output : 'video_codec_metallib.h',
  command : [prog_python, '-c',
             'import pathlib, sys; print(",".join(map(str, pathlib.Path(sys.argv[1]).read_bytes())))',
             '@INPUT@'], capture : true)

carrier_air = custom_target('piano_direct_carrier.air',
  input : 'service/DirectTargetCarrier.metal', output : 'piano_direct_carrier.air',
  command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0', '-c', '@INPUT@', '-o', '@OUTPUT@'])
carrier_library = custom_target('piano_direct_carrier.metallib',
  input : carrier_air, output : 'piano_direct_carrier.metallib',
  command : [xcrun, '-sdk', 'macosx', 'metallib', '@INPUT@', '-o', '@OUTPUT@'])
carrier_header = custom_target('piano_direct_carrier_metallib.h',
  input : carrier_library, output : 'piano_direct_carrier_metallib.h',
  command : [prog_python, '-c',
             'import pathlib, sys; print(",".join(map(str, pathlib.Path(sys.argv[1]).read_bytes())))',
             '@INPUT@'], capture : true)

# The compiler: AIR and SPIR-V in, binding ABI and A830 machine code out (service/DirectTarget.h). Metal's compiler
# service loads it by the path the driver gives; no client process does. The host tools and tests that look at
# compiler internals link it. It translates without the frontend's metadata entry points, so it takes the archive that
# build.sh makes without them.
piano_target_library = shared_library('piano_a830_compiler',
  ['compiler.c', 'DirectRdDump.c', 'service/DirectTargetShared.c', 'service/DirectTargetPlugin.cpp',
   'render/DirectRenderCompiler.c', 'rt/ray_query.c', 'piano/tu_nir_lower_ray_query.cc', freedreno_xml_header_files],
  include_directories : piano_inc + [piano_rt_inc],
  dependencies : [idep_vtn, idep_nir, idep_mesautil, idep_libfreedreno_common, idep_libir3decode, dep_zlib],
  link_with : [libfreedreno_ir3, libfreedreno_layout],
  c_args : ['-DPIANO_TARGET_SERVICE'],
  # The mask of a compile comes with its request; a test that sets one means the driver's.
  link_args : ['-L' + meson.project_build_root() / 'cache-identity/src/piano-direct-a830', '-lpiano_a830_air',
               '-Wl,-dead_strip', '-Wl,-unexported_symbol,_gfx_set_compile_ablate_mask'],
  link_depends : files('piano/DirectBuildTag.h'),
  override_options : piano_cpp)

# The driver's names for the compiler's entry points that the translator's archive has too.
piano_target_names = ['-Dpiano_direct_linked_air_info=piano_target_linked_air_info',
                      '-Dpiano_direct_translate_linked_air=piano_target_translate_linked_air',
                      '-Dpiano_render_translate_air=piano_target_translate_render',
                      '-Dpiano_render_gfx_specialize=piano_target_specialize',
                      '-Dpiano_render_gfx_clear_specialization=piano_target_clear_specialization']
# The archive and the graphics compiler's source reach the driver for reflection and for the restored programs. What
# they compile with is not exported, so the linker drops it with all of NIR's lowering (check_no_compiler.py).
piano_target_private = []
foreach name : ['gfx_translate_*', 'gfx_compile_native*', 'piano_direct_translate_*', 'piano_direct_linked_air_info',
                'piano_render_translate_air', 'piano_render_gfx_*', 'spirv_*', 'vtn_*', 'nir_*', 'ir3_*', '_R*']
  piano_target_private += '-Wl,-unexported_symbol,_' + name
endforeach

piano_direct_client = shared_library('piano_a830_direct',
  ['service/DirectTargetShared.c', 'service/DirectTargetClient.cpp', 'service/DirectTargetSource.cpp', carrier_header,
   'DirectRdDump.c', 'pm4.cpp', 'GpuTiming.cpp', 'DriverStats.cpp', 'engine.cpp', 'texture.cpp', 'iokit.cpp', 'NBDirectComputeEngine.cpp',
   'kernels/tiled_mipmaps.cpp', tiled_mipmap_header, 'kernels/video_codec.cpp', video_codec_header,
   'tex/DirectTextureDescriptors.cpp', 'tiler/DirectGmemTiler.cpp', 'tiler/DirectGmemPm4.cpp',
   'render/DirectRenderCompiler.c', 'gfx/DirectGraphicsPipeline.cpp', 'vfd/DirectVfdPm4.cpp',
   'rop/DirectRopStatePm4.cpp', 'sysmem/DirectSysmemPass.cpp', 'present/DirectScanoutPlanner.cpp',
   'cache/DirectShaderCache.cpp', 'piano/AdrenoPM4.c',
   'render/DirectRenderEngine.cpp', 'render/DirectRenderTransport.cpp', 'render/DirectRenderC.cpp',
   'render/DirectPerfProfile.cpp',
   'render/DirectRenderCache.cpp', 'render/DirectRuntimeTrace.cpp', 'render/DirectScanoutPresenter.cpp', 'blit/DirectBlitPm4.cpp',
   'render/DirectStreamState.cpp',
   'rt/bvh.cpp', 'rt/validate.cpp', 'rt/gpu_bvh.cpp', freedreno_xml_header_files],
  include_directories : piano_inc + [piano_rt_inc],
  dependencies : [idep_vtn, idep_nir, idep_mesautil, idep_libfreedreno_common, idep_libir3decode, dep_zlib, piano_iokit],
  link_with : [libfreedreno_ir3, libfreedreno_layout],
  cpp_args : ['-Dgfx_translate_air=piano_render_cached_translate_air',
              '-Dgfx_compile_native=piano_render_compile_native'] + piano_target_names,
  # build-air.sh supplies this archive before configuration. DirectBuildTag
  # tracks its digest so changing the archive always triggers a relink.
  link_args : ['-L' + meson.current_build_dir(), '-lpiano_a830_air', '-Wl,-dead_strip'] + piano_target_private,
  link_depends : files('piano/DirectBuildTag.h'),
  override_options : piano_cpp)

# What the host tests run: the driver's own objects beside a transport that calls the compiler's four plugin functions
# in this process, as Metal's service calls them in its own. The product has no such transport.
piano_loopback_library = shared_library('piano_a830_direct_loopback', ['tests/slim-service/loopback.cpp'],
  objects : piano_direct_client.extract_all_objects(recursive : true),
  include_directories : piano_inc,
  dependencies : [idep_vtn, idep_nir, idep_mesautil, idep_libfreedreno_common, idep_libir3decode, dep_zlib, piano_iokit],
  link_with : [piano_target_library, libfreedreno_ir3, libfreedreno_layout],
  link_args : ['-L' + meson.current_build_dir(), '-lpiano_a830_air', '-Wl,-dead_strip'] + piano_target_private,
  link_depends : files('piano/DirectBuildTag.h'),
  override_options : piano_cpp)
# The compiler comes first: a test that compiles by itself frees and reads what it gets with the same library. The
# product comes last, for the frontend's metadata entry points, which only it has.
piano_direct_library = [piano_target_library, piano_loopback_library, piano_direct_client]

# The compute fake kernel, the stream walker it runs and the entry points that select a backend.
# Host tests and bench tools link it; the product library must not contain it.
piano_direct_mock = static_library('piano_a830_direct_mock', ['mock.cpp', freedreno_xml_header_files],
  include_directories : piano_inc + [piano_rt_inc],
  dependencies : [idep_nir, idep_mesautil, idep_libfreedreno_common],
  override_options : piano_cpp)
piano_direct_test = [piano_direct_mock] + piano_direct_library
test('no-test-backend-in-product', prog_python,
  args : [files('check_no_test_backend.py'), piano_direct_client, piano_direct_mock],
  suite : ['piano-direct-a830', 'piano-direct-render'])
# Cached shaders are kept under the name of the compiler that made them: nothing of it may be missing from that name.
test('compiler-identity', prog_python, args : [files('tests/slim-cache/closed.py'), piano_target_library],
  suite : ['piano-direct-a830', 'piano-direct-render'], timeout : 120)

tiled_mipmap_tests = executable('piano-tiled-mipmap-tests', 'kernels/tiled_mipmaps_tests.cpp',
  include_directories : piano_inc, link_with : piano_direct_test, override_options : piano_cpp)
test('tiled-mipmaps', tiled_mipmap_tests, suite : 'piano-direct-a830')

# The gate both fake kernels run on every submission: could the CP finish this command stream?
stream_walk_tests = executable('piano-stream-walk-tests', ['stream_walk_tests.cpp', freedreno_xml_header_files],
  include_directories : piano_inc, link_with : piano_direct_library, override_options : piano_cpp)
test('stream-walk', stream_walk_tests, suite : ['piano-direct-a830', 'piano-direct-render'])
register_table_tests = executable('piano-register-table-tests', ['register_table_tests.cpp', 'piano/AdrenoPM4.c'],
  include_directories : piano_inc, override_options : piano_cpp)
test('register-table', register_table_tests, suite : ['piano-direct-a830', 'piano-direct-render'])
# The packet builders alone, each against its own decoder. Their test_*.sh scripts add arm64e, the sanitizers, the register
# XML and the source mutants.
foreach name, module : {'vfd' : 'DirectVfdPm4', 'rop' : 'DirectRopStatePm4', 'blit' : 'DirectBlitPm4'}
  test(name + '-packets', executable('piano-' + name + '-packet-tests',
    [name / module + '.cpp', name / module.replace('StatePm4', '').replace('Pm4', '') + 'Tests.cpp', 'piano/AdrenoPM4.c'],
    include_directories : piano_inc, cpp_args : '-ffp-contract=off', override_options : piano_cpp),
    suite : 'piano-direct-a830')
endforeach
video_codec_tests = custom_target('video-codec-tests',
  input : 'kernels/video_codec_tests.mm', output : 'piano-video-codec-tests',
  depend_files : files('kernels/video_codec.h', 'tex/VideoFormats.hpp', 'tex/DirectFormats.inc',
                       'tex/DirectTextureDescriptors.hpp', 'gfx/DirectVideoConversion.h'),
  command : [xcrun, '--sdk', 'macosx', 'clang++', '-std=c++20', '-O1', '-Wall', '-Wextra', '-Werror',
             '-Wno-deprecated-declarations', '-Wno-four-char-constants', '-mmacosx-version-min=26.0', '-fobjc-arc',
             '@INPUT@', '-o', '@OUTPUT@', '-framework', 'Foundation', '-framework', 'Metal',
             '-framework', 'CoreVideo', '-framework', 'IOSurface'])
test('video-codec', video_codec_tests, args : [video_codec_library], suite : 'piano-direct-a830')

mapped_copy_tests = executable('piano-mapped-copy-tests', 'mapped_copy_tests.cpp',
  dependencies : dependency('appleframeworks', modules : ['CoreFoundation', 'IOSurface']), override_options : piano_cpp)
test('mapped-copy', mapped_copy_tests, suite : ['piano-direct-a830', 'piano-direct-render'])
mapped_copy_exhaustive_tests = executable('piano-mapped-copy-exhaustive-tests', 'mapped_copy_exhaustive_tests.cpp',
  dependencies : dependency('appleframeworks', modules : ['CoreFoundation', 'IOSurface']), override_options : piano_cpp)
test('mapped-copy-exhaustive', mapped_copy_exhaustive_tests, suite : ['piano-direct-a830', 'piano-direct-render'],
  timeout : 300)

piano_tile_tests = executable('piano-tile-shuffle-tests', 'tile_shuffle_tests.c',
  include_directories : piano_inc, dependencies : [idep_nir, idep_mesautil])
test('tile-shuffle-lanes', piano_tile_tests, suite : 'piano-direct-a830')
piano_turns_tests = executable('piano-tile-turns-tests', 'tile_turns_tests.c',
  include_directories : piano_inc, dependencies : [idep_nir, idep_mesautil])
test('tile-turns', piano_turns_tests, suite : 'piano-direct-a830')
piano_distance_tests = executable('piano-tile-distance-tests', 'tests/slim-matrix/distances.c',
  include_directories : piano_inc, dependencies : [idep_nir, idep_mesautil])
test('tile-shuffle-distances', piano_distance_tests, suite : 'piano-direct-a830')

piano_gemm_tests = executable('piano-gemm-tests', 'gemm_a830_tests.c',
  include_directories : piano_inc, dependencies : [idep_nir, idep_mesautil])
test('gemm-a830-index-math', piano_gemm_tests, suite : 'piano-direct-a830', timeout : 300)

piano_loop_tests = executable('piano-tile-loop-tests', 'tile_loop_tests.c',
  include_directories : piano_inc, dependencies : [idep_nir, idep_mesautil])
test('tile-loop-bounds', piano_loop_tests, suite : 'piano-direct-a830')

piano_idiv_sweep_tests = executable('piano-idiv-const-sweep', 'idiv_const_sweep_tests.c',
  include_directories : piano_inc + [include_directories('.')],
  dependencies : [idep_nir, idep_mesautil, idep_libfreedreno_common, idep_libir3decode],
  link_with : [libfreedreno_ir3])
test('idiv-const-sweep', piano_idiv_sweep_tests, suite : 'piano-direct-a830', timeout : 120)

# Regression shapes for the NIR, SPIR-V and later ir3 backports in mesa-ir3/.
piano_mesa_backport_tests = executable('piano-mesa-backport-tests', 'mesa_backport_tests.c',
  include_directories : piano_inc + [include_directories('.')],
  dependencies : [idep_vtn, idep_nir, idep_mesautil, idep_libfreedreno_common, idep_libir3decode],
  link_with : [libfreedreno_ir3])
foreach name : ['continue-ssa', 'uub-imax', 'uub-components', 'large-constants', 'const-offset',
                'integer-saturate', 'relative-output', 'kill-inputs', 'bool-shuffle', 'texel-centre']
  test('mesa-' + name, piano_mesa_backport_tests, args : [name], suite : 'piano-direct-a830')
endforeach

piano_replay_tests = executable('piano-tile-replay-tests', 'tile_replay_tests.cpp',
  include_directories : piano_inc, link_with : piano_direct_library, override_options : piano_cpp)
foreach fold : ['0', '1']
  test('tile-export-replay-' + fold, piano_replay_tests,
    env : ['PIANO_DIRECT_FOLD_TILE_EXPORTS=' + fold], suite : 'piano-direct-a830')
endforeach

# Header-only: the shipped Direct defaults and every override, no device.
piano_defaults_tests = executable('piano-direct-defaults-tests', 'direct_defaults_tests.cpp',
  include_directories : piano_inc, override_options : piano_cpp)
test('direct-defaults', piano_defaults_tests, env : ['PIANO_TEST_NO_REAL_DEVICE=1'],
  suite : 'piano-direct-a830')

piano_runner = executable('piano-direct-metal-compute',
  ['runner.cpp', 'input.cpp', 'suite.cpp', 'workloads.cpp'],
  link_with : piano_direct_test,
  override_options : piano_cpp)

# The compiler called directly and through the driver's messages: the same bytes for every fixture function.
piano_boundary_tests = executable('piano-direct-boundary-tests', 'tests/slim-service/boundary.cpp',
  include_directories : piano_inc + [include_directories('.')],
  link_with : piano_direct_library, override_options : piano_cpp)

# GAP-g2 batch inventory driver: every function of a system metallib through
# the same entries the Metal object layer uses (see the tools/ README note).
# The ir3 variant metrics need Mesa's generated compiler/ISA headers.
piano_batch_compile = executable('piano-direct-batch-compile', 'tools/direct-batch-compile.c',
  include_directories : piano_inc + [include_directories('.')],
  dependencies : [idep_nir, idep_mesautil, idep_libfreedreno_common, idep_libir3decode],
  link_with : piano_direct_library)
# The shader corpus (tools/run-corpus.py): a library that is unreadable, empty or partly listed fails the run.
piano_corpus_library = custom_target('corpus.metallib', input : 'tools/testdata/corpus.metal',
  output : 'corpus.metallib',
  command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0', '@INPUT@', '-o', '@OUTPUT@'])
# The same source with debug information, as Xcode's "Yes" and "Yes, include source code" build it (W-574): the same shaders.
piano_corpus_debug = []
foreach name, flags : {'variables' : ['-g'], 'lines' : ['-gline-tables-only', '-frecord-sources']}
  piano_corpus_debug += custom_target('corpus-' + name + '.metallib', input : 'tools/testdata/corpus.metal',
    output : 'corpus-' + name + '.metallib',
    command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0'] + flags + ['@INPUT@', '-o', '@OUTPUT@'])
endforeach
test('shader-corpus', prog_python, args : [files('tools/test-corpus.py'), piano_batch_compile, piano_corpus_library,
  tiled_mipmap_library, piano_corpus_debug], suite : 'piano-direct-a830', timeout : 120)

# Graphics ISA dump: one stage through the engine's real gfx path
# (gfx_translate_stage_air -> gfx_compile_native_stage), the disasm string of
# a keep_ir variant plus the variant stats. The TU includes the graphics
# compiler's .c (as render/DirectRenderCompiler.c does), so it needs the same
# link closure: VTN for the SPIR-V import, ir3 for the variant compile.
piano_gfx_isa_dump = executable('piano-direct-gfx-isa-dump', 'gfx-isa-dump.c',
  include_directories : piano_inc + [include_directories('.')],
  dependencies : [idep_vtn, idep_nir, idep_mesautil, idep_libfreedreno_common, idep_libir3decode],
  link_with : [piano_direct_library, libfreedreno_ir3, libfreedreno_layout])

# The per-pass GPU profile: brackets vs the reference shape, refusals, parser, trigger, kernel call, output file.
piano_perf_profile_tests = executable('piano-direct-perf-profile-tests', ['render/DirectPerfProfileTests.cpp',
  freedreno_xml_header_files], include_directories : piano_inc + [include_directories('.')],
  link_with : piano_direct_library, override_options : piano_cpp)
test('perf-profile', piano_perf_profile_tests, suite : 'piano-direct-a830')
test('gpu-profile-analysis', prog_python, args : [files('tools/test-analyze-gpu-profile.py')],
  suite : 'piano-direct-a830')

piano_graphics_corner_tests = executable('piano-direct-graphics-corner-tests', 'render/GraphicsCornerTests.cpp',
  cpp_args : piano_target_names,
  include_directories : piano_inc + [include_directories('.')],
  dependencies : [idep_libir3decode], link_with : piano_direct_library, override_options : piano_cpp)
test('graphics-corner-ir3', piano_graphics_corner_tests, suite : 'piano-direct-a830')

# The graphics pipeline's programs, linkage and packets, stage by stage (gfx/test_gfx.sh runs the same
# source against a library of its own).
piano_graphics_air = custom_target('GraphicsFixtures.air', input : 'gfx/GraphicsFixtures.metal',
  output : 'GraphicsFixtures.air',
  command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0',
             '-fno-fast-math', '-c', '@INPUT@', '-o', '@OUTPUT@'])
piano_graphics_metallib = custom_target('GraphicsFixtures.metallib', input : piano_graphics_air,
  output : 'GraphicsFixtures.metallib', command : [xcrun, '-sdk', 'macosx', 'metallib', '@INPUT@', '-o', '@OUTPUT@'])
piano_graphics_global = custom_target('GraphicsGlobalLoop.air', input : 'gfx/GraphicsGlobalLoop.ll',
  output : 'GraphicsGlobalLoop.air', command : [xcrun, '-sdk', 'macosx', 'metal-as', '@INPUT@', '-o', '@OUTPUT@'])
piano_graphics_tests = executable('piano-direct-graphics-tests',
  ['gfx/DirectGraphicsTests.cpp', freedreno_xml_header_files],
  include_directories : piano_inc + [include_directories('.', 'gfx')],
  dependencies : [idep_mesautil, idep_libfreedreno_common, idep_libir3decode],
  link_with : piano_direct_library, override_options : piano_cpp)
test('graphics-pipeline', piano_graphics_tests, args : [piano_graphics_metallib, piano_graphics_air, piano_graphics_global],
  suite : 'piano-direct-a830')
# Barycentric weights: the stages ir3 receives, evaluated for every place the rasterizer may start from.
piano_barycentric_tests = executable('piano-direct-barycentric-tests', 'gfx/DirectBarycentricTests.c',
  include_directories : piano_inc + [include_directories('.')],
  dependencies : [idep_vtn, idep_nir, idep_mesautil, idep_libfreedreno_common, idep_libir3decode],
  link_with : [piano_direct_library, libfreedreno_ir3, libfreedreno_layout])
test('barycentric-weights', piano_barycentric_tests, args : [piano_graphics_metallib], suite : 'piano-direct-a830')

# Core Image kernel libraries (metallib file_type 1) must load through newLibrary's
# piano_air_functions: the S45 pad2 wedge started with them refused (bridge-0010 dropped).
piano_air_library_tests = executable('piano-direct-air-library-tests', 'air_library_tests.c',
  link_with : piano_direct_library)
test('air-ci-kernel-library', piano_air_library_tests, suite : 'piano-direct-a830')

piano_fixtures = []
piano_air_fixtures = []
piano_metal_fixtures = []
foreach kernel : ['vector_add', 'matmul_tiled', 'gaussian_blur', 'parallel_reduce',
                  'phase2_compute', 'phase2_textures', 'gb71_compute', 'generate_mipmaps']
  air = custom_target(kernel + '.air',
    input : 'kernels/' + kernel + '.metal',
    output : kernel + '.air',
    command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0',
               '-fno-fast-math', '-c', '@INPUT@', '-o', '@OUTPUT@'])
  metallib = custom_target(kernel + '.metallib',
    input : air,
    output : kernel + '.metallib',
    command : [xcrun, '-sdk', 'macosx', 'metallib', '@INPUT@', '-o', '@OUTPUT@'])
  piano_air_fixtures += air
  piano_metal_fixtures += metallib
endforeach

llvm_as = find_program('llvm-as', required : false)
if llvm_as.found()
  piano_generic_air = custom_target('generic_private.air',
    input : 'kernels/generic_private.ll',
    output : 'generic_private.air',
    command : [llvm_as, '@INPUT@', '-o', '@OUTPUT@'])
  piano_generic_metallib = custom_target('generic_private.metallib',
    input : piano_generic_air,
    output : 'generic_private.metallib',
    command : [xcrun, '-sdk', 'macosx', 'metallib', '@INPUT@', '-o', '@OUTPUT@'])
  piano_metal_fixtures += piano_generic_metallib
endif

# Compute kernels on the software model (compute_model.h): what a dispatch writes, not only that
# it compiles. W-223: two shapes of a convolution kernel that wrote wrong results.
piano_compute_model_tests = executable('piano-compute-model-tests', 'compute_model_tests.c',
  include_directories : piano_inc + [include_directories('.')],
  dependencies : [idep_vtn, idep_nir, idep_mesautil, idep_libfreedreno_common, idep_libir3decode],
  link_with : [piano_direct_library, libfreedreno_ir3])
piano_pixel_reads_air = custom_target('pixel_reads.air',
  input : 'tests/pixel_reads.metal', output : 'pixel_reads.air',
  command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0',
             '-fno-fast-math', '-c', '@INPUT@', '-o', '@OUTPUT@'])
piano_tile_fields_air = custom_target('tile_fields.air',
  input : 'tests/tile_fields.metal', output : 'tile_fields.air',
  command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0',
             '-fno-fast-math', '-c', '@INPUT@', '-o', '@OUTPUT@'])
turns_air = custom_target('buffer_turns.air',
  input : 'tests/buffer_turns.metal', output : 'buffer_turns.air',
  command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0',
             '-fno-fast-math', '-c', '@INPUT@', '-o', '@OUTPUT@'])
halves_air = custom_target('adjacent_halves.air',
  input : 'tests/adjacent_halves.metal', output : 'adjacent_halves.air',
  command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0',
             '-fno-fast-math', '-c', '@INPUT@', '-o', '@OUTPUT@'])
offsets_air = custom_target('bind_offsets.air',
  input : 'tests/bind_offsets.metal', output : 'bind_offsets.air',
  command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0',
             '-fno-fast-math', '-c', '@INPUT@', '-o', '@OUTPUT@'])
piano_model_shapes = [['pixel-reads', piano_pixel_reads_air], ['tile-fields', piano_tile_fields_air],
  ['buffer-turns', turns_air], ['adjacent-halves', halves_air],
  ['bind-offsets', offsets_air]]
if llvm_as.found()
  piano_model_shapes += [['merged-bias', custom_target('merged_bias.air',
    input : 'tests/merged_bias.ll', output : 'merged_bias.air',
    command : [llvm_as, '@INPUT@', '-o', '@OUTPUT@'])]]
endif
foreach shape : piano_model_shapes
  test('compute-model-' + shape[0], piano_compute_model_tests, suite : 'piano-direct-a830',
    args : [shape[0], custom_target(shape[0] + '.library',
      input : shape[1], output : shape[0] + '.library', # not .metallib: build.sh ships those
      command : [xcrun, '-sdk', 'macosx', 'metallib', '@INPUT@', '-o', '@OUTPUT@'])])
endforeach

# The shapes of MLX, PyTorch and MPS kernels on the same model, every word against an answer worked out
# in Python: whether loops that ask are unrolled is the compiler's choice, and both forms run.
piano_ml_cases = custom_target('ml-cases.txt', input : 'tests/slim-mlfix/cases.py', output : 'ml-cases.txt',
  command : [prog_python, '@INPUT@', '@OUTPUT@'])
piano_ml_shapes = custom_target('ml-shapes.ll', input : 'tests/slim-mlfix/shapes.py', output : 'ml-shapes.ll',
  command : [prog_python, '@INPUT@', '@OUTPUT@'])
piano_ml_backend_tests = executable('piano-ml-backend-tests', 'tests/slim-mlfix/backend.c',
  include_directories : piano_inc + [include_directories('.', '../freedreno/ir3')],
  dependencies : [idep_vtn, idep_nir, idep_mesautil, idep_libfreedreno_common, idep_libir3decode],
  link_with : [piano_direct_library, libfreedreno_ir3])
foreach math : [['strict', ['-fno-fast-math', '-ffp-contract=off']], ['fast', ['-ffast-math']]]
  piano_ml_libraries = []
  foreach source : [['ml', files('tests/slim-mlfix/ml.metal')], ['shapes', piano_ml_shapes]]
    piano_ml_air = custom_target('ml-' + source[0] + '-' + math[0] + '.air',
      input : source[1], output : 'ml-' + source[0] + '-' + math[0] + '.air',
      command : [xcrun, '-sdk', 'macosx', 'metal', '-mmacosx-version-min=26.0', math[1], '-c', '@INPUT@', '-o', '@OUTPUT@'])
    piano_ml_libraries += custom_target('ml-' + source[0] + '-' + math[0] + '.library',
      input : piano_ml_air, output : 'ml-' + source[0] + '-' + math[0] + '.library',
      command : [xcrun, '-sdk', 'macosx', 'metallib', '@INPUT@', '-o', '@OUTPUT@'])
  endforeach
  foreach group : [['integers', ['i5_', 'i6_', 'i24_', 'i40_']], ['convolutions', ['convolve']], ['tiles', ['tiles']],
                   ['products', ['quantized_', 'product_', 'complex_product']], ['pointers', ['before_', 'ints_', 'lanes_', 'nested']],
                   ['groups', ['arg_', 'past_', 'scatter_', 'quads', 'barriers', 'aligned', 'linear_']], ['large', ['grids', 'private']]]
    test('ml-' + group[0] + '-' + math[0], piano_ml_backend_tests, suite : 'piano-direct-a830', timeout : 900,
      args : [piano_ml_cases, piano_ml_libraries, group[1]])
  endforeach
endforeach

# The AIR parse cache: one parse per container content, exact byte key (smooth-1220, Weather).
piano_air_parse_cache_tests = executable('piano-direct-air-parse-cache-tests', 'air_parse_cache_tests.c',
  link_with : piano_direct_library)
test('air-parse-cache', piano_air_parse_cache_tests, args : [piano_metal_fixtures[1]], suite : 'piano-direct-a830')

piano_rt_air = custom_target('intersector.air',
  input : 'rt/intersector.metal',
  output : 'intersector.air',
  command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0',
             '-fno-fast-math', '-c', '@INPUT@', '-o', '@OUTPUT@'])
piano_rt_metal = custom_target('intersector.metallib',
  input : piano_rt_air,
  output : 'intersector.metallib',
  command : [xcrun, '-sdk', 'macosx', 'metallib', '@INPUT@', '-o', '@OUTPUT@'])
piano_rt_runner = executable('piano-direct-metal-rt', ['rt/runner.cpp', 'input.cpp'],
  link_with : piano_direct_test,
  override_options : piano_cpp)
piano_rt_tests = executable('piano-direct-rt-tests', 'rt/host_tests.cpp',
  include_directories : piano_inc + [piano_rt_inc],
  dependencies : idep_libir3decode,
  link_with : piano_direct_test,
  override_options : piano_cpp)
test('rt-bvh-layout', piano_rt_tests, args : ['layout'], suite : 'piano-direct-a830')
test('rt-fuse', piano_rt_tests, args : ['fuse', piano_rt_metal], suite : 'piano-direct-a830')
test('rt-compiler-cat6', piano_rt_tests, args : ['compiler', piano_rt_metal], suite : 'piano-direct-a830')
test('rt-compiler-air', piano_rt_tests, args : ['compiler', piano_rt_air], suite : 'piano-direct-a830')
test('rt-to-texture', piano_rt_tests, args : ['texture', piano_rt_metal], suite : 'piano-direct-a830')
test('rt-mock', piano_rt_runner, args : ['--mock', '--silicon-verify', '--bench', '--iterations', '8'],
  depends : piano_rt_metal, suite : 'piano-direct-a830')

piano_bvh_air = custom_target('gpu_bvh.air',
  input : 'rt/gpu_bvh_kernels.metal',
  output : 'gpu_bvh.air',
  depend_files : files('rt/gpu_bvh.hpp'),
  command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0',
             '-fno-fast-math', '-c', '@INPUT@', '-o', '@OUTPUT@'])
piano_bvh_metal = custom_target('gpu_bvh.metallib',
  input : piano_bvh_air,
  output : 'gpu_bvh.metallib',
  command : [xcrun, '-sdk', 'macosx', 'metallib', '@INPUT@', '-o', '@OUTPUT@'])
piano_bvh_tests = executable('piano-direct-gpu-bvh-tests', 'rt/gpu_bvh_tests.cpp',
  cpp_args : ['-x', 'objective-c++', '-fobjc-arc'],
  include_directories : piano_inc + [piano_rt_inc],
  dependencies : dependency('appleframeworks', modules : ['Foundation', 'Metal']),
  link_with : piano_direct_test,
  override_options : piano_cpp)
test('gpu-bvh-sizes', piano_bvh_tests, args : ['sizes'], suite : 'piano-direct-a830')
test('gpu-bvh-air-pm4', piano_bvh_tests, args : ['mock', piano_bvh_air], suite : 'piano-direct-a830')
test('gpu-bvh-apple-metal', piano_bvh_tests, args : ['metal', piano_bvh_metal],
  timeout : 120, suite : 'piano-direct-a830')

piano_gb71_tests = executable('piano-direct-gb71-tests',
  ['gb71_tests.cpp', freedreno_xml_header_files],
  cpp_args : ['-x', 'objective-c++', '-fobjc-arc'],
  include_directories : piano_inc,
  dependencies : dependency('appleframeworks', modules : ['Foundation', 'Metal']),
  link_with : piano_direct_test,
  override_options : piano_cpp)
# build.sh stages DirectCompute.inc in out/direct-a830/mesa/src/piano-direct-a830.
# Link the same accounting implementation as the two plugin configurations.
piano_accounting = '../../../../../tooling/metal/c179/direct'
piano_bundle_tests = executable('piano-direct-bundle-tests',
  ['bundle_tests.cpp', piano_accounting / 'DirectFailureAccounting.cpp', freedreno_xml_header_files],
  cpp_args : ['-x', 'objective-c++', '-fobjc-arc'],
  include_directories : piano_inc + [include_directories(piano_accounting)],
  dependencies : [piano_iokit, dependency('appleframeworks', modules : ['Foundation', 'Metal'])],
  link_with : piano_direct_test,
  override_options : piano_cpp)
piano_bundle_env = environment()
piano_bundle_env.set('PIANO_METAL_DIRECT_COMPUTE', '1')
# The previous UCHE default stays covered through its override.
piano_bundle_env_full = environment()
piano_bundle_env_full.set('PIANO_METAL_DIRECT_COMPUTE', '1')
piano_bundle_env_full.set('PIANO_DIRECT_UCHE_BARRIER', 'full')
foreach case : ['partition', 'mixed', 'lazy']
  test('bundle-' + case, piano_bundle_tests, env : piano_bundle_env,
    args : [case, piano_metal_fixtures[6]], suite : 'piano-direct-a830')
endforeach
test('bundle-gb71-background-blur-uche-full', piano_bundle_tests, env : piano_bundle_env_full,
  args : ['background-blur', piano_metal_fixtures[6]], suite : 'piano-direct-a830')
foreach subtest : ['background-blur', 'fluid-simulation', 'photo-filter', 'face-tracking',
                   'horizon-detection', 'super-resolution', 'video-filter', 'raw',
                   'feature-matching', 'particle-physics', 'path-tracer']
  test('bundle-gb71-' + subtest, piano_bundle_tests, env : piano_bundle_env,
    args : [subtest, piano_metal_fixtures[6]], suite : 'piano-direct-a830')
  foreach backend : ['mock', 'apple']
    test('gb71-' + backend + '-' + subtest, piano_gb71_tests,
      args : [backend, subtest, piano_metal_fixtures[6]], suite : 'piano-direct-a830')
  endforeach
endforeach

spirv_val = find_program('spirv-val', required : false)
if spirv_val.found()
  test('rt-spirv-validation', prog_python,
    args : [files('rt/test_spirv.py'), piano_runner, spirv_val.full_path(), piano_rt_metal],
    suite : 'piano-direct-a830')
  foreach shader : [
    ['vector_add', '64', '1', '1', '0'],
    ['matmul_tiled', '8', '8', '1', '32768'],
    ['gaussian_blur', '8', '8', '1', '0'],
    ['parallel_reduce', '64', '1', '1', '256'],
  ]
    test('air-' + shader[0], prog_python,
      args : [files('test_air.py'), 'compile', piano_runner, spirv_val.full_path(),
              meson.current_build_dir() / (shader[0] + '.metallib')] + shader,
      depends : [piano_runner] + piano_metal_fixtures, suite : 'piano-direct-a830')
  endforeach
  test('air-controlled-half', prog_python,
    args : [files('test_air.py'), 'compile', piano_runner, spirv_val.full_path(),
            piano_metal_fixtures[6], 'gb_horizon_half', '16', '2', '1', '0', 'logical'],
    suite : 'piano-direct-a830')
  test('msl-source', prog_python,
    args : [files('test_air.py'), 'compile', piano_runner, spirv_val.full_path(),
            files('kernels/vector_add.metal'), 'vector_add', '128', '1', '1', '0'],
    depends : piano_runner, suite : 'piano-direct-a830')
  # W-159: every simdgroup-matrix form compiles to the A830 (the translator's interpreter test
  # checks each against the Apple GPU); shared bytes are the lowering's 8x8 staging.
  foreach form : [['bf16_mma_acc', '512'], ['bf16_mma_zero', '512'], ['bf16_scalar', '512'],
                  ['bf16_round', '512'], ['ab_f32_store', '0'], ['ab_f32_load_dyn', '0'],
                  ['ab_f16_mma', '512'], ['ab_f16_f32_mma', '512'], ['ab_bf16_mma', '512'],
                  ['ab_tg_roundtrip', '256']]
    test('simdgroup-matrix-' + form[0], prog_python,
      args : [files('test_air.py'), 'compile', piano_runner, spirv_val.full_path(),
              files('tests/simdgroup-matrix/forms.metal'), form[0], '32', '1', '1', form[1]],
      depends : piano_runner, suite : 'piano-direct-a830')
  endforeach
  test('raw-air', prog_python,
    args : [files('test_air.py'), 'compile', piano_runner, spirv_val.full_path(),
            piano_air_fixtures[0], 'vector_triad', '64', '1', '1', '0'],
    depends : piano_runner, suite : 'piano-direct-a830')
  if llvm_as.found()
    test('air-generic-private', prog_python,
      args : [files('test_air.py'), 'compile', piano_runner, spirv_val.full_path(),
              piano_generic_metallib, 'generic_private', '1', '1', '1', '0'],
      depends : piano_runner, suite : 'piano-direct-a830')
  endif
  foreach entry : ['phase2_sobel', 'phase2_gaussian_sample', 'phase2_feature_match',
                   'phase2_texture_uint', 'phase2_texture_int']
    test('air-' + entry, prog_python,
      args : [files('test_air.py'), 'compile', piano_runner, spirv_val.full_path(),
              piano_metal_fixtures[5], entry, '8', '4', '1', '0', 'logical'],
      suite : 'piano-direct-a830')
  endforeach
endif
test('air-refusals', prog_python,
  args : [files('test_air.py'), 'refused', piano_runner, piano_metal_fixtures[0]],
  suite : 'piano-direct-a830')
test('mock-silicon-bench', prog_python,
  args : [files('test_air.py'), 'bench', piano_runner, meson.current_build_dir()],
  depends : [piano_runner] + piano_metal_fixtures, suite : 'piano-direct-a830')

glslang = find_program('glslangValidator', required : false)
if glslang.found()
  piano_compiler_probe = executable('piano-direct-compiler-test', 'compile-probe.c',
    include_directories : piano_headers,
    link_with : piano_direct_library)

  foreach kernel : ['vector-add', 'matrix-multiply', 'blur', 'reduction', 'phase2-atomics', 'generate_mipmaps']
    spv = custom_target(kernel + '.spv',
      input : 'kernels/' + kernel + '.comp',
      output : kernel + '.spv',
      command : [glslang, '-V', '--target-env', 'vulkan1.1', '@INPUT@', '-o', '@OUTPUT@'])
    piano_fixtures += spv
    test('compile-' + kernel, piano_compiler_probe, args : [spv], suite : 'piano-direct-a830')
    if kernel == 'generate_mipmaps'
      if spirv_val.found()
        test('spirv-val-generate-mipmaps', spirv_val, args : [spv], suite : 'piano-direct-a830')
      endif
      test('mipmap-spirv-header-sync', prog_python,
        args : ['-c',
                'import pathlib, re, struct, sys; ' +
                'spv = pathlib.Path(sys.argv[1]).read_bytes(); ' +
                'hdr = [int(x, 16) for x in re.findall(r"0x([0-9a-fA-F]{8})u", pathlib.Path(sys.argv[2]).read_text())]; ' +
                'got = list(struct.unpack(f"<{len(spv)//4}I", spv)); ' +
                'assert got == hdr, f"mismatch: spv={len(got)} hdr={len(hdr)}"',
                spv, files('kernels/generate_mipmaps_spv.h')],
        suite : 'piano-direct-a830')
    endif
  endforeach

  test('mock-runner', piano_runner, args : ['--mock', meson.current_build_dir()],
    depends : piano_fixtures,
    suite : 'piano-direct-a830')
endif

# Object and mesh functions (macOS 13): two kernels, the scan between them, and a vertex stage.
piano_mesh_air = custom_target('mesh_functions.air', input : 'tests/mesh-functions/mesh.metal', output : 'mesh_functions.air',
  command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0', '-c', '@INPUT@', '-o', '@OUTPUT@'])
piano_mesh_library = custom_target('mesh_functions.library', input : piano_mesh_air, output : 'mesh_functions.library',
  command : [xcrun, '-sdk', 'macosx', 'metallib', '@INPUT@', '-o', '@OUTPUT@'])
piano_mesh_tests = executable('piano-direct-mesh-tests',
  ['tests/mesh-functions/mesh_tests.cpp', 'render/DirectRenderMock.cpp', 'render/DirectPatchModel.cpp', freedreno_xml_header_files],
  include_directories : piano_inc,
  dependencies : [idep_nir, idep_mesautil, idep_libfreedreno_common, idep_libir3decode],
  link_with : piano_direct_test,
  override_options : piano_cpp)
test('mesh-functions', piano_mesh_tests, args : [piano_mesh_library], suite : 'piano-direct-a830')

alias_target('piano-direct-a830', [piano_direct_client, piano_target_library, piano_runner, piano_rt_runner, piano_rt_metal, piano_bvh_metal,
                                   piano_gfx_isa_dump] + piano_fixtures + piano_metal_fixtures)

if glslang.found()
  piano_tests = executable('piano-direct-host-tests',
    ['host_tests.cpp', 'piano/AdrenoPM4.c', freedreno_xml_header_files],
    include_directories : piano_inc,
    dependencies : dependency('appleframeworks', modules : ['CoreFoundation', 'IOSurface']),
    link_with : piano_direct_test,
    override_options : piano_cpp)

  piano_dispatch_tests = executable('piano-direct-dispatch-tests',
    ['tests/slim-dispatch/dispatch.cpp', freedreno_xml_header_files],
    include_directories : piano_inc,
    link_with : piano_direct_test,
    override_options : piano_cpp)
  test('dispatch-span', piano_dispatch_tests,
    args : ['check', piano_fixtures[0], piano_metal_fixtures[4], piano_metal_fixtures[5]],
    suite : 'piano-direct-a830')

  piano_queue_tests = executable('piano-iokit-queue-tests',
    ['iokit_queue_tests.cpp', 'render/DirectRenderMock.cpp', 'render/DirectPatchModel.cpp', freedreno_xml_header_files],
    cpp_args : ['-x', 'objective-c++', '-fobjc-arc'],
    include_directories : piano_inc,
    dependencies : [idep_nir, idep_mesautil, idep_libfreedreno_common, idep_libir3decode,
                    dependency('appleframeworks', modules : ['Foundation', 'IOSurface', 'Metal'])],
    link_with : piano_direct_test,
    override_options : piano_cpp)
  test('iokit-queues', piano_queue_tests, args : [piano_fixtures[0]],
    env : ['PIANO_METAL_DIRECT_RENDER=1', 'PIANO_DIRECT_RENDER_MODE=auto'],
    timeout : 120, suite : 'piano-direct-a830')

  piano_timing_tests = executable('piano-gpu-timing-tests',
    ['gpu_timing_tests.cpp', freedreno_xml_header_files],
    include_directories : piano_inc, link_with : piano_direct_test,
    override_options : piano_cpp)
  test('gpu-timing', prog_python,
    args : [files('test_gpu_timing.py'), piano_timing_tests, piano_fixtures[0]],
    suite : 'piano-direct-a830')

  piano_capture_hooks_tests = executable('piano-capture-hooks-tests',
    ['capture_hooks_tests.cpp', freedreno_xml_header_files],
    include_directories : piano_inc,
    dependencies : [dep_zlib],
    link_with : piano_direct_test,
    override_options : piano_cpp)
  test('capture-hooks', piano_capture_hooks_tests,
    args : ['orchestrate', piano_metal_fixtures[0], piano_fixtures[0]],
    suite : 'piano-direct-a830')

  foreach kernel : ['storage-extent', 'storage-inline', 'storage-guarded']
    extent_fixture = custom_target(kernel + '.spv',
      input : 'kernels/' + kernel + '.comp', output : kernel + '.spv',
      command : [glslang, '-V', '--target-env', 'vulkan1.1', '@INPUT@', '-o', '@OUTPUT@'])
    # These expectations count full-mode barrier events: the previous UCHE default, now an override.
    test(kernel, piano_tests, args : [kernel, extent_fixture],
      env : ['PIANO_DIRECT_PIPELINE_DISPATCHES=1', 'PIANO_DIRECT_UCHE_BARRIER=full'],
      suite : 'piano-direct-a830')
    if kernel == 'storage-inline'
      test('import-intervals', piano_tests, args : ['import-intervals', extent_fixture],
        env : ['PIANO_DIRECT_PIPELINE_DISPATCHES=1', 'PIANO_DIRECT_UCHE_BARRIER=turnip'],
        suite : 'piano-direct-a830')
      piano_hazard_drain_tests = executable('piano-direct-hazard-drain-tests',
        ['hazard_drain_verify_tests.cpp', freedreno_xml_header_files],
        include_directories : piano_inc,
        link_with : piano_direct_test,
        override_options : piano_cpp)
      test('hazard-drain-verify', piano_hazard_drain_tests, args : ['drain', extent_fixture],
        env : ['PIANO_DIRECT_TRACE_COMPUTE=1', 'PIANO_DIRECT_PIPELINE_DISPATCHES=1',
               'PIANO_DIRECT_UCHE_BARRIER=turnip'],
        suite : 'piano-direct-a830')
    endif
  endforeach

  foreach kib : ['24', '32']
    fixture = custom_target('local-buffer-' + kib + '.spv',
      input : 'kernels/local-buffer.comp',
      output : 'local-buffer-' + kib + '.spv',
      command : [glslang, '-V', '--target-env', 'vulkan1.1', '-DSHARED_KIB=' + kib,
                 '@INPUT@', '-o', '@OUTPUT@'])
    test('local-buffer-' + kib, piano_tests, args : ['local-buffer-' + kib, fixture],
      suite : 'piano-direct-a830')
  endforeach

  # 768 bytes per item in both programs, in the layout ir3 selects for each access width.
  foreach layout, options : {'wave' : ['-DWORDS=192'], 'fiber' : ['-DWORDS=48', '-DVECTOR']}
    fixture = custom_target('private-memory-' + layout + '.spv',
      input : 'kernels/private-memory.comp',
      output : 'private-memory-' + layout + '.spv',
      command : [glslang, '-V', '--target-env', 'vulkan1.1'] + options + ['@INPUT@', '-o', '@OUTPUT@'])
    test('private-memory-' + layout, piano_tests, args : ['private-memory-' + layout, fixture],
      suite : 'piano-direct-a830')
  endforeach

  foreach scenario : ['depth-four', 'backpressure', 'batch-lifetime', 'descriptor-reuse', 'cache', 'concurrent-cache',
                      'allocator-rollback', 'lease-rollback', 'loss', 'fence-recovery', 'ranges', 'pm4', 'frontend-bridge', 'client-bytes',
                      'shared-host-import', 'indirect', 'bulk-blit', 'ib-boundary']
    test(scenario, piano_tests, args : [scenario, piano_fixtures[0]], suite : 'piano-direct-a830')
  endforeach
  foreach mode : ['on', 'off', 'isolate']
    test('pipeline-' + mode, piano_tests, args : ['pipeline-' + mode, piano_fixtures[0]],
      env : ['PIANO_DIRECT_PIPELINE_DISPATCHES=' + (mode == 'off' ? '0' : '1'),
             'PIANO_DIRECT_ISOLATE_KERNELS=' + (mode == 'isolate' ? 'other' : '')],
      suite : 'piano-direct-a830')
  endforeach
  test('shader-cache', piano_tests, args : ['shader-cache', piano_metal_fixtures[1]],
    suite : 'piano-direct-a830')
  test('air-physical-pm4', piano_tests, args : ['air-pm4', piano_metal_fixtures[1]],
    suite : 'piano-direct-a830')
  test('air-sparse-bindings', piano_tests, args : ['air-sparse-bindings', piano_metal_fixtures[0]],
    suite : 'piano-direct-a830')
  test('air-writable-storage', piano_tests, args : ['air-writable-storage', piano_metal_fixtures[4]],
    env : ['PIANO_DIRECT_PIPELINE_DISPATCHES=1'], suite : 'piano-direct-a830')
  foreach scenario : ['air-dynamic', 'air-remainder']
    test(scenario, piano_tests, args : [scenario, piano_metal_fixtures[4]],
      suite : 'piano-direct-a830')
  endforeach
  test('air-texture-bindings', piano_tests, args : ['air-texture-bindings', piano_metal_fixtures[5]],
    suite : 'piano-direct-a830')
  piano_isam_tests = executable('piano-direct-isam-tests',
    ['isam_tests.cpp', 'piano/AdrenoPM4.c', freedreno_xml_header_files],
    include_directories : piano_inc,
    dependencies : [idep_libir3decode, idep_libfreedreno_common],
    link_with : piano_direct_test + [libfreedreno_layout],
    override_options : piano_cpp)
  tile_air = custom_target('tile_shuffle.air',
    input : 'kernels/tile_shuffle.metal', output : 'tile_shuffle.air',
    command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0',
               '-fno-fast-math', '-c', '@INPUT@', '-o', '@OUTPUT@'])
  test('tile-shuffle-air', piano_isam_tests, args : [tile_air], suite : 'piano-direct-a830')
  test('tile-shuffle-guarded-air', piano_isam_tests, args : ['guarded', tile_air],
    suite : 'piano-direct-a830')
  byte_load_air = custom_target('byte_load_path.air',
    input : 'tests/byte_load_path.metal', output : 'byte_load_path.air',
    command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0',
               '-fno-fast-math', '-c', '@INPUT@', '-o', '@OUTPUT@'])
  foreach entry : ['fast_corners_like', 'hysteresis_like']
    test(entry + '-byte-load-isa', piano_isam_tests, args : [entry, byte_load_air],
      suite : 'piano-direct-a830')
  endforeach
  test('buffer-turns-isa', piano_isam_tests, args : ['turns', turns_air], suite : 'piano-direct-a830')
  # slim-matrix-1227: what ir3 emits for the general 8x8 products.
  product_libraries = []
  foreach math : [['strict', ['-fno-fast-math', '-ffp-contract=off']], ['fast', ['-ffast-math']]]
    product_libraries += custom_target('products-' + math[0] + '.metallib',
      input : 'tests/slim-matrix/products.metal', output : 'products-' + math[0] + '.metallib',
      command : [xcrun, '-sdk', 'macosx', 'metal', '-mmacosx-version-min=26.0', math[1],
                 '@INPUT@', '-o', '@OUTPUT@'])
  endforeach
  product_isa = executable('piano-matrix-product-isa', 'tests/slim-matrix/isa.c',
    include_directories : piano_inc, link_with : piano_direct_library)
  test('matrix-product-isa', prog_python,
    args : [files('tests/slim-matrix/isa.py'), product_isa, product_libraries, '--check'],
    suite : 'piano-direct-a830')
  tiers_air = custom_target('simd_tiers.air',
    input : 'kernels/simd_tiers.metal', output : 'simd_tiers.air',
    command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0',
               '-fno-fast-math', '-c', '@INPUT@', '-o', '@OUTPUT@'])
  test('simd-tier-air', piano_isam_tests, args : ['tiers', tiers_air], suite : 'piano-direct-a830')
  gemm_air = custom_target('mps_gemm_abi.air',
    input : 'kernels/mps_gemm_abi.metal', output : 'mps_gemm_abi.air',
    command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0',
               '-fno-fast-math', '-c', '@INPUT@', '-o', '@OUTPUT@'])
  test('gemm-a830-isa', piano_isam_tests, args : ['gemm', gemm_air], suite : 'piano-direct-a830')
  test('gemm-a830-off', piano_isam_tests, args : ['gemm-off', gemm_air], suite : 'piano-direct-a830',
    env : {'PIANO_DIRECT_MPS_GEMM' : '0'})
  isam_fixtures = [piano_fixtures[0], piano_metal_fixtures[0], piano_metal_fixtures[1], piano_metal_fixtures[6]]
  spirv_as = find_program('spirv-as', required : false)
  if spirv_as.found()
    isam_fixtures += custom_target('isam-dynamic.spv',
      input : 'kernels/isam-dynamic.spvasm',
      output : 'isam-dynamic.spv',
      command : [spirv_as, '--target-env', 'vulkan1.1', '@INPUT@', '-o', '@OUTPUT@'])
  endif
  test('isam_codegen_and_pm4', piano_isam_tests,
    args : isam_fixtures,
    suite : 'piano-direct-a830')

  # Workgroup order and tile height against Turnip's tu_cs_wge_cntl.
  piano_order_tests = executable('piano-direct-compute-order-tests',
    ['compute_order_tests.cpp', freedreno_xml_header_files],
    include_directories : piano_inc,
    dependencies : [idep_libfreedreno_common],
    link_with : piano_direct_library,
    override_options : piano_cpp)
  order_air = custom_target('compute_order.air',
    input : 'kernels/compute_order.metal', output : 'compute_order.air',
    command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0',
               '-fno-fast-math', '-c', '@INPUT@', '-o', '@OUTPUT@'])
  test('direct-compute-order', piano_order_tests, args : [order_air], suite : 'piano-direct-a830')

  # Regression shapes for the upstream ir3 backports in mesa-ir3/.
  piano_ir3_tests = executable('piano-direct-ir3-tests',
    ['ir3_backport_tests.cpp'],
    include_directories : piano_inc,
    dependencies : [idep_libir3decode, idep_libfreedreno_common],
    link_with : piano_direct_test,
    override_options : piano_cpp)
  foreach check : [['barrier-sync', 'ir3-jump-sync'], ['barrier-sync', 'ir3-loop-barrier'],
                   ['mixed-width', 'ir3-mixed-width'], ['signed-fold', 'ir3-signed-fold'],
                   ['narrow-select', 'ir3-icsel-eqz'], ['native-half', 'ir3-native-half']]
    spv = custom_target(check[1] + '.spv',
      input : 'kernels/' + check[1] + '.comp',
      output : check[1] + '.spv',
      command : [glslang, '-V', '--target-env', 'vulkan1.1', '@INPUT@', '-o', '@OUTPUT@'])
    test(check[1], piano_ir3_tests, args : [check[0], spv], suite : 'piano-direct-a830')
  endforeach
  nested_continue_spv = custom_target('ir3-nested-continue.spv',
    input : 'kernels/ir3-nested-continue.comp', output : 'ir3-nested-continue.spv',
    command : [glslang, '-V', '--target-env', 'vulkan1.1', '@INPUT@', '-o', '@OUTPUT@'])
  test('mesa-nested-continue', piano_mesa_backport_tests, args : ['nested-continue', nested_continue_spv],
    suite : 'piano-direct-a830')
  if spirv_as.found()
    foreach name : ['early-merge', 'image-coherence']
      spv = custom_target('ir3-' + name + '.spv',
        input : 'kernels/ir3-' + name + '.spvasm',
        output : 'ir3-' + name + '.spv',
        command : [spirv_as, '--target-env', 'vulkan1.1', '@INPUT@', '-o', '@OUTPUT@'])
      test('mesa-' + name, piano_mesa_backport_tests, args : [name, spv], suite : 'piano-direct-a830')
    endforeach
  endif
  unroll_hint_spv = custom_target('ir3-unroll-hint.spv',
    input : 'kernels/ir3-unroll-hint.comp', output : 'ir3-unroll-hint.spv',
    command : [glslang, '-V', '--target-env', 'vulkan1.1', '@INPUT@', '-o', '@OUTPUT@'])
  unroll_plain_spv = custom_target('ir3-unroll-nohint.spv',
    input : 'kernels/ir3-unroll-nohint.comp', output : 'ir3-unroll-nohint.spv',
    command : [glslang, '-V', '--target-env', 'vulkan1.1', '@INPUT@', '-o', '@OUTPUT@'])
  test('ir3-unroll', piano_ir3_tests, args : ['unroll', unroll_hint_spv, unroll_plain_spv],
    suite : 'piano-direct-a830')
  unroll_count_air = custom_target('ir3-unroll-count.air',
    input : 'kernels/ir3-unroll-count.metal', output : 'ir3-unroll-count.air',
    command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0',
               '-fno-fast-math', '-c', '@INPUT@', '-o', '@OUTPUT@'])
  test('ir3-unroll-count', piano_ir3_tests, args : ['unroll-count', unroll_count_air],
    suite : 'piano-direct-a830')
  gather_air = custom_target('ir3-gather-offset.air',
    input : 'kernels/ir3-gather-offset.metal', output : 'ir3-gather-offset.air',
    command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0',
               '-fno-fast-math', '-c', '@INPUT@', '-o', '@OUTPUT@'])
  test('ir3-gather-offset', piano_ir3_tests, args : ['gather-offset', gather_air],
    suite : 'piano-direct-a830')
  dynamic_offset_air = custom_target('ir3-dynamic-offset.air',
    input : 'kernels/ir3-dynamic-offset.metal', output : 'ir3-dynamic-offset.air',
    command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0',
               '-fno-fast-math', '-c', '@INPUT@', '-o', '@OUTPUT@'])
  test('ir3-dynamic-offset', piano_ir3_tests, args : ['dynamic-offset', dynamic_offset_air],
    suite : 'piano-direct-a830')
  udiv_spv = custom_target('ir3-udiv-correction.spv',
    input : 'kernels/ir3-udiv-correction.comp', output : 'ir3-udiv-correction.spv',
    command : [glslang, '-V', '--target-env', 'vulkan1.1', '@INPUT@', '-o', '@OUTPUT@'])
  test('ir3-udiv-correction', piano_ir3_tests, args : ['udiv-correction', udiv_spv],
    suite : 'piano-direct-a830')
  uub_imul_urem_air = custom_target('ir3-uub-imul-urem.air',
    input : 'kernels/ir3-uub-imul-urem.metal', output : 'ir3-uub-imul-urem.air',
    command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0',
               '-fno-fast-math', '-c', '@INPUT@', '-o', '@OUTPUT@'])
  test('ir3-uub-imul-urem', piano_ir3_tests, args : ['uub-imul-urem', uub_imul_urem_air],
    suite : 'piano-direct-a830')
  residency_air = custom_target('ir3-residency.air',
    input : 'kernels/ir3-residency.metal', output : 'ir3-residency.air',
    command : [xcrun, '-sdk', 'macosx', 'metal', '-std=metal3.1', '-mmacosx-version-min=14.0',
               '-fno-fast-math', '-c', '@INPUT@', '-o', '@OUTPUT@'])
  test('ir3-residency', piano_ir3_tests, args : ['residency', residency_air],
    suite : 'piano-direct-a830')
endif

piano_clang = meson.get_compiler('cpp')
piano_host_arch = piano_clang.get_define('__arm64e__') == '' ? 'arm64' : 'arm64e'
piano_reference_sanitize = []
if get_option('b_sanitize') != 'none'
  piano_reference_sanitize = ['-fsanitize=' + get_option('b_sanitize'), '-fno-omit-frame-pointer']
endif
piano_apple_tests = custom_target('piano-direct-apple-reference',
  input : 'phase2_apple.mm', output : 'piano-direct-apple-reference',
  depend_files : 'rt/texture_fixture.hpp',
  command : [xcrun, '-sdk', 'macosx', 'clang++', '-target', piano_host_arch + '-apple-macos14.0',
             '-fobjc-arc', '-std=c++20'] + piano_reference_sanitize +
            ['@INPUT@', '-framework', 'Foundation', '-framework', 'Metal', '-o', '@OUTPUT@'],
  build_by_default : false)
piano_env = find_program('env')
foreach scenario : [['compute', 4], ['grid', 4], ['textures', 5], ['half', 6]]
  test('apple-reference-' + scenario[0], piano_env,
    args : [piano_apple_tests, scenario[0], piano_metal_fixtures[scenario[1]]],
    suite : 'piano-direct-a830')
endforeach
test('apple-reference-votes', piano_env,
  args : [piano_apple_tests, 'votes'], suite : 'piano-direct-a830')
test('apple-reference-counts', piano_env,
  args : [piano_apple_tests, 'counts'], suite : 'piano-direct-a830')
test('apple-reference-tile', piano_env,
  args : [piano_apple_tests, 'tile', files('kernels/tile_shuffle.metal')],
  suite : 'piano-direct-a830')
test('apple-reference-rt-to-texture', piano_env,
  args : [piano_apple_tests, 'rt-to-texture', piano_rt_metal],
  suite : 'piano-direct-a830')

test('compiler-boundary', piano_boundary_tests,
  args : piano_metal_fixtures + [piano_corpus_library, piano_graphics_metallib, piano_rt_metal, piano_bvh_metal],
  suite : ['piano-direct-a830', 'piano-direct-render'], timeout : 120)
test('no-compiler-in-client', prog_python,
  args : [files('service/check_no_compiler.py'), piano_direct_client, piano_target_library],
  suite : ['piano-direct-a830', 'piano-direct-render'])
test('no-vulkan-linkage', prog_python,
  args : [files('check_linkage.py'), piano_direct_client, piano_target_library, piano_runner, piano_rt_runner],
  suite : 'piano-direct-a830')

subdir('tex')
subdir('tiler')

subdir('render')
subdir('tests/slim-draw')
subdir('tests/slim-edges')
subdir('tests/slim-packets')
