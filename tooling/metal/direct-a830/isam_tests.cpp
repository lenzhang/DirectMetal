/* SPDX-License-Identifier: MIT */
#include "PianoGpuInputs.h"
#include "gb71_fixture.hpp"
#include "mock.hpp"
#include "pm4.hpp"
#include "spirv_file.hpp"
#include "transport.hpp"

#include "AdrenoPM4.h"
#include "adreno_pm4.xml.h"
#include "fd6_hw.h"
#include "freedreno/isa/ir3-isa.h"
#include "freedreno/fdl/freedreno_layout.h"
#include "spirv.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unordered_map>

using namespace piano::a830;
using namespace piano::a830::detail;

#define REQUIRE(test) do { if (!(test)) throw std::runtime_error(#test); } while (false)

namespace {

struct Shader {
    piano_direct_shader code{};
    ~Shader() { std::free(code.binary); }
};

struct Opcodes {
    unsigned isam = 0, isam_v1 = 0, isam_v2 = 0, isam_v3 = 0, isam_v4 = 0;
    unsigned ldib = 0, ldg = 0, stg = 0;
    unsigned fences = 0, barriers = 0, shared_loads = 0, shared_stores = 0, mads = 0;
    unsigned global_fences = 0, guarded_stores = 0, getone = 0;
    // Global fences between the first and the last workgroup barrier: a loop's own.
    unsigned fences_between_barriers = 0;
    unsigned shared_scalar = 0, shared_quad = 0;
    unsigned half_adds = 0, half_products = 0;
    unsigned outstanding = 0, peak_reads = 0, load_branches = 0;
    unsigned global_atom = 0, xor_reads = 0, back_edges = 0, shuffles = 0;
    unsigned rdown = 0, ballots = 0;
    unsigned waits = 0; // (sy)
    unsigned store_run = 0; // the most stores with no other instruction between them
    unsigned byte_loads = 0, byte_extracts = 0, byte_zero_arms = 0, branches_before_byte_load = 0;
};

Opcodes inspect(const piano_direct_shader& shader)
{
    char* text = nullptr;
    size_t bytes = 0;
    FILE* stream = open_memstream(&text, &bytes);
    REQUIRE(stream);
    isa_decode_options options{};
    options.gpu_id = 800;
    options.show_errors = true;
    const auto code_bytes = shader.constant_data_offset ? shader.constant_data_offset : shader.binary_bytes;
    ir3_isa_disasm(shader.binary, code_bytes, stream, &options);
    REQUIRE(fclose(stream) == 0);
    std::unique_ptr<char, decltype(&std::free)> assembly(text, std::free);
    std::string_view program(text, bytes);
    if (std::getenv("PIANO_TEST_ASM"))
        std::cerr << program;
    Opcodes op;
    // A store between predt and prede carries the shared-memory bounds guard.
    bool predicated = false;
    unsigned stores = 0, lines = 0, first_barrier = 0, last_barrier = 0, branches = 0;
    std::vector<unsigned> global_fence_lines;
    while (!program.empty()) {
        ++lines;
        const auto newline = program.find('\n');
        const auto line = program.substr(0, newline);
        // These are Mesa's Gen8 mnemonics for OPC_ISAM, OPC_LDIB(_B),
        // OPC_LDG(_A) and OPC_STG(_A), including their encoding suffixes.
        const auto has = [&](std::string_view value) { return line.find(value) != line.npos; };
        const bool isam_base1 = has("isam.v.") && has(".base1 ");
        op.isam += isam_base1;
        if (isam_base1) {
            op.isam_v4 += has("(xyzw)");
            op.isam_v3 += has("(xyz)");
            op.isam_v2 += has("(xy)");
            op.isam_v1 += has("(x)");
        }
        if (has("(sy)")) {
            op.outstanding = 0;
            ++op.waits;
        }
        if (has("isam.v.") || has("ldg.")) {
            ++op.outstanding;
            op.peak_reads = std::max(op.peak_reads, op.outstanding);
        }
        op.load_branches += has("brao ");
        branches += has("br ") || has("brao ") || has("jump #");
        if (has("ldg.u8 ") || has("ldg.a.u8 ")) {
            ++op.byte_loads;
            op.branches_before_byte_load = branches;
        }
        op.byte_extracts += has("shrm ") && has(", 255");
        op.byte_zero_arms += has("(jp)") && has("mov.u16u16 ") && has(", 0");
        op.fences += has("fence.");
        // fence.g (any global fence form) for the GEMM bound; the line list keeps the
        // coop-fill check's fence.g. placement between barriers.
        op.global_fences += has("fence.g");
        if (has("fence.g."))
            global_fence_lines.push_back(lines);
        if (has("bar.g")) {
            first_barrier = first_barrier ? first_barrier : lines;
            last_barrier = lines;
        }
        op.barriers += has("bar.g");
        op.shared_loads += has("ldl.");
        op.shared_stores += has("stl.");
        op.guarded_stores += has("stl.") && predicated;
        predicated = has("predt") || (predicated && !has("prede"));
        op.getone += has("getone");
        op.shared_scalar += has("ldl.u32 ") && line.ends_with(", 1");
        op.shared_quad += has("ldl.u32 ") && line.ends_with(", 4");
        op.mads += has("mad.f32");
        // Cat2 can convert the result. Check for an actual half source.
        const auto comma = line.find(',');
        const bool half_source = comma != line.npos && line.find("hr", comma) != line.npos;
        op.half_adds += has("add.f ") && half_source;
        op.half_products += (has("mul.f ") && half_source) || has("mad.f16");
        op.ldib += has("ldib.");
        op.ldg += has("ldg.");
        op.stg += has("stg.");
        stores = has("stg.") && !has("(ss)") ? stores + 1 : 0;
        op.store_run = std::max(op.store_run, stores);
        op.xor_reads += has("shfl.xor.");
        op.shuffles += has("shfl.");
        op.rdown += has("shfl.rdown");
        op.ballots += has("movmsk"); // ballot(true), the live-lane guard's source
        op.back_edges += has("jump #-");
        op.global_atom += has("atomic.g.");
        if (newline == std::string_view::npos)
            break;
        program.remove_prefix(newline + 1);
    }
    for (const unsigned at : global_fence_lines)
        op.fences_between_barriers += at > first_barrier && at < last_barrier;
    return op;
}

struct Fixture {
    const char* entry;
    Size local;
    uint32_t read_slots;
};

std::vector<uint8_t> load(const char* path)
{
    std::ifstream file(path, std::ios::binary);
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(file)), {});
    REQUIRE(!data.empty());
    return data;
}

struct Tile {
    const char* entry;
    bool guarded;
};

// tile_product: one 8x8 product per Metal SIMD group in a block every lane
// executes. tile_product_guarded: the product sits in a branch the translator
// cannot prove whole-subgroup, so every tile shuffle carries its live-lane
// guard, bcsel(on, idx, lane). The guard must not send the shuffle into ir3's
// per-index waterfall loops (shfl.rdown and a jump back per distinct index).
void check_tile(std::span<const uint8_t> air, const Tile& tile)
{
    struct Result {
        Shader shader;
        const char* error = nullptr;
    } result;
    const auto consume = +[](void* opaque, const uint32_t* words, size_t count, const char* entry,
                             const piano_direct_air_abi* abi) {
        auto& r = *static_cast<Result*>(opaque);
        return piano_direct_compile_air_spirv(PIANO_GPU_CHIP_ID, 0, words, count, entry, abi,
                                               &r.shader.code, &r.error);
    };
    const Size threads{64, 1, 1};
    char error[1024]{};
    const auto caps = piano_direct_compute_capabilities(PIANO_GPU_CHIP_ID);
    if (piano_direct_translate_linked_air(air.data(), air.size(), tile.entry, threads.data(), false,
                                          nullptr, 0, nullptr, 0, caps, consume, &result, error, sizeof(error)))
        throw std::runtime_error(result.error ? result.error : error);
    const auto& shader = result.shader.code;
    REQUIRE(shader.physical_spirv && shader.uses_root_table && shader.root_dwords && !shader.argument_dwords);
    // The guarded kernel's limits buffer is a fourth read slot.
    REQUIRE(shader.isam_bindings == (tile.guarded ? 0xBu : 3u) && shader.writes == 4 && !shader.private_item_units);
    if (!std::getenv("PIANO_TEST_NO_DISASSEMBLY")) {
        const auto op = inspect(shader);
        std::cout << tile.entry << ": " << op.xor_reads << " constant XOR reads, " << op.rdown
                  << " shfl.rdown, " << op.back_edges << " back edges, " << op.ballots << " ballots, "
                  << shader.instruction_units << " units\n";
        REQUIRE(op.xor_reads && op.xor_reads <= 20 && !op.back_edges);
        // The guard (a ballot bit extract per read) is in the shader, and no
        // guarded shuffle fell into a waterfall loop.
        if (tile.guarded)
            REQUIRE(op.ballots && !op.rdown);
    }
}

// The translator marks read-only device places for the graphics compiler, which tries the reordering
// and keeps it only where it pays. Compute has no such trial, so the mark must not change its code.
void check_read_only_mark(std::span<const uint8_t> air, const char* entry, Size threads)
{
    struct Result {
        Shader marked, plain;
        size_t marks = 0;
        const char* error = nullptr;
    } result;
    const auto consume = +[](void* opaque, const uint32_t* words, size_t count, const char* name,
                             const piano_direct_air_abi* abi) {
        auto& r = *static_cast<Result*>(opaque);
        std::vector<uint32_t> plain(words, words + 5);
        for (size_t i = 5; i < count; i += words[i] >> 16) {
            const size_t length = words[i] >> 16;
            if (!length || length > count - i)
                return -1;
            // OpMemberDecorate block member NonWritable
            if ((words[i] & 0xffff) == 72 && length == 4 && words[i + 3] == 24)
                ++r.marks;
            else
                plain.insert(plain.end(), words + i, words + i + length);
        }
        const int marked = piano_direct_compile_air_spirv(PIANO_GPU_CHIP_ID, 0, words, count, name, abi,
                                                          &r.marked.code, &r.error);
        return marked ? marked : piano_direct_compile_air_spirv(PIANO_GPU_CHIP_ID, 0, plain.data(), plain.size(),
                                                                name, abi, &r.plain.code, &r.error);
    };
    const auto caps = piano_direct_compute_capabilities(PIANO_GPU_CHIP_ID);
    char error[1024]{};
    if (piano_direct_translate_linked_air(air.data(), air.size(), entry, threads.data(), false, nullptr, 0,
                                          nullptr, 0, caps, consume, &result, error, sizeof(error)))
        throw std::runtime_error(result.error ? result.error : error);
    const auto &marked = result.marked.code, &plain = result.plain.code;
    const bool same = marked.binary_bytes == plain.binary_bytes &&
                      !std::memcmp(marked.binary, plain.binary, plain.binary_bytes);
    std::cout << entry << ": " << result.marks << " read-only marks, " << marked.instruction_units
              << " units marked, " << plain.instruction_units << " unmarked, "
              << (same ? "same code" : "code differs") << '\n';
    REQUIRE(result.marks);
    REQUIRE(same);
}

// Simdgroup kernels must keep the native subgroup (32-lane clusters) on Gen8:
// the Emulated tier exchanges through threadgroup memory behind workgroup
// barriers (bar.g), which made MPS simdgroup-matrix GEMMs barrier-bound.
void check_tiers(std::span<const uint8_t> air)
{
    struct Result {
        Shader shader;
        const char* error = nullptr;
    };
    const auto consume = +[](void* opaque, const uint32_t* words, size_t count, const char* entry,
                             const piano_direct_air_abi* abi) {
        auto& r = *static_cast<Result*>(opaque);
        return piano_direct_compile_air_spirv(PIANO_GPU_CHIP_ID, 0, words, count, entry, abi,
                                               &r.shader.code, &r.error);
    };
    const auto caps = piano_direct_compute_capabilities(PIANO_GPU_CHIP_ID);
    REQUIRE(caps.native_subgroup_size == 64);
    const Size threads{128, 1, 1};
    std::vector<Opcodes> results;
    for (const char* entry : {"tier_accumulate", "tier_lockstep"}) {
        Result result;
        char error[1024]{};
        if (piano_direct_translate_linked_air(air.data(), air.size(), entry, threads.data(), false,
                                              nullptr, 0, nullptr, 0, caps, consume, &result, error,
                                              sizeof(error)))
            throw std::runtime_error(result.error ? result.error : error);
        const auto op = inspect(result.shader.code);
        std::cout << entry << ": " << op.barriers << " workgroup barriers, " << op.shuffles << " shuffles, "
                  << op.shared_loads << " shared loads, " << result.shader.code.instruction_units << " units\n";
        results.push_back(op);
    }
    // Emulated (before 12-14): accumulate 13 bar.g + 17 ldl and no shfl, lockstep 3 bar.g.
    // Cluster32: the exchange is shfl; the one workgroup barrier left in accumulate orders its
    // device-memory stores at a threadgroup-uniform place and is outside the K loop.
    const auto& accumulate = results[0];
    REQUIRE(accumulate.shuffles && !accumulate.shared_loads && accumulate.barriers <= 1 && accumulate.mads);
    const auto& lockstep = results[1];
    REQUIRE(lockstep.shuffles && !lockstep.barriers);

    // A tiled product whose one SIMD group copies both operand tiles into
    // threadgroup memory with an opaque rank and stride. The numbers cover
    // the whole shader: the fill is the only shared-memory writer.
    struct CoopFill {
        const char* entry;
        unsigned expected_stl, max_units, max_regs;
    };
    // One store per 128 threads' share of the A and B tiles: R / (128 / 16) each: 4, 8 and 12 stores.
    for (const auto& [entry, expected_stl, max_units, max_regs] :
         {CoopFill{"tier_coop_fill_16x16", 4, 60, 19}, CoopFill{"tier_coop_fill_32x32", 8, 240, 48},
          CoopFill{"tier_coop_fill_64x32", 12, 65, 32}}) {
        Result result;
        char error[1024]{};
        if (piano_direct_translate_linked_air(air.data(), air.size(), entry, threads.data(), false,
                                              nullptr, 0, nullptr, 0, caps, consume, &result, error,
                                              sizeof(error)))
            throw std::runtime_error(result.error ? result.error : error);
        const auto& shader = result.shader.code;
        const auto op = inspect(shader);
        std::cout << entry << ": " << shader.instruction_units << " units, " << shader.full_regs
                  << " regs, " << shader.shared_bytes << " B shared, linear "
                  << unsigned(shader.linear_dispatch) << ", getone " << op.getone << ", fence.g "
                  << op.global_fences << " of " << op.fences << " fences, bar.g " << op.barriers
                  << ", stl " << op.shared_stores << " (" << op.guarded_stores << " guarded), isam "
                  << op.isam << ", peak reads " << op.peak_reads << ", shfl " << op.shuffles
                  << ", back edges " << op.back_edges << '\n';
        // The widened fill: every thread's loads in flight before one wait,
        // the shared stores unguarded, no ballot loops, and no global fence
        // between the fill's barrier and the loop-closing one.
        REQUIRE(shader.linear_dispatch);
        REQUIRE(op.getone <= 1);
        REQUIRE(op.fences_between_barriers == 0);
        REQUIRE(op.shared_stores == expected_stl && !op.guarded_stores);
        REQUIRE(op.peak_reads >= 4);
        REQUIRE(shader.instruction_units <= max_units && shader.full_regs <= max_regs);
    }
}

// The MPS FP32 matrix-multiply replacement (gemm_a830.h). A clean-room fixture
// with the public buffer interface carries the two recognised entry names and
// negative controls. Compiling each through the real translate + compile path
// with the Metal entry name must replace exactly the recognised products with
// the register-blocked A830 kernel (its own shared tile size, no shuffles, no
// fences, isam reads of A and B) and leave every other shape on the translated
// shader. enabled false is PIANO_DIRECT_MPS_GEMM=0: nothing is replaced.
struct GemmCase {
    const char* function;    // the fixture function that is translated
    const char* claimed;     // the Metal entry name the compiler is given
    uint32_t tile_n, tile_m; // 0: expected to stay on the translated shader
    uint32_t tg0, tg1;       // MPS threadgroup(0), threadgroup(1) lengths, bytes
};

struct GemmResult {
    Shader shader;
    const char* error = nullptr;
    const char* claimed = nullptr;
    uint32_t tg[2]{};
    uint32_t allowed_isam = UINT32_MAX;
};

void check_gemm(std::span<const uint8_t> air, bool enabled)
{
    const GemmCase cases[] = {
        {"NDArrayMatrixMultiplyNNA14", "NDArrayMatrixMultiplyNNA14", 64, 64, 4160, 4160},
        {"NDArrayMatrixMultiplyNNA14_EdgeCase", "NDArrayMatrixMultiplyNNA14_EdgeCase", 64, 32, 2112, 4160},
        // Right interface, other function names: never replaced.
        {"NDArrayMatrixMultiplyNNA14", "NDArrayMatrixMultiplyNNA14Other", 0, 0, 4160, 4160},
        {"NDArrayMatrixMultiplyNNA14", "vector_add", 0, 0, 4160, 4160},
        // The MPS name on a product the verifier cannot prove: B stored [K, N],
        // a result read first (beta), an alpha from the parameters, half operands.
        {"gemm_nn_layout", "NDArrayMatrixMultiplyNNA14", 0, 0, 2112, 4352},
        {"gemm_beta_read", "NDArrayMatrixMultiplyNNA14", 0, 0, 0, 0},
        {"gemm_alpha_scale", "NDArrayMatrixMultiplyNNA14", 0, 0, 0, 0},
        {"gemm_half_operands", "NDArrayMatrixMultiplyNNA14_EdgeCase", 0, 0, 0, 0},
    };
    const auto caps = piano_direct_compute_capabilities(PIANO_GPU_CHIP_ID);
    const Size threads{128, 1, 1};
    // Replacement tiles use 16 FP32 values per column, widths divisible by
    // 16, and four padding columns per operand. The translated fixtures use
    // their requested threadgroup lengths and do not have this remainder.
    constexpr uint32_t bytes_per_tile_column = 16 * sizeof(float);
    constexpr uint32_t tile_alignment = 16 * bytes_per_tile_column;
    constexpr uint32_t tile_padding = 2 * 4 * bytes_per_tile_column;
    unsigned replaced = 0;
    for (const auto& c : cases) {
        for (const uint32_t isam : {UINT32_MAX, 0u}) {
            GemmResult result;
            result.claimed = c.claimed;
            result.tg[0] = c.tg0, result.tg[1] = c.tg1;
            result.allowed_isam = isam;
            const auto consume = +[](void* opaque, const uint32_t* words, size_t count, const char* entry,
                                     const piano_direct_air_abi* abi) {
                auto& r = *static_cast<GemmResult*>(opaque);
                // The dispatch fills the threadgroup lengths MPS sets.
                std::vector<piano_direct_spec> specs(abi->specs, abi->specs + abi->spec_count);
                for (auto& spec : specs)
                    if (spec.kind == PIANO_DIRECT_SPEC_THREADGROUP_LENGTH)
                        spec.value = r.tg[spec.index & 1];
                piano_direct_air_abi copy = *abi;
                copy.specs = specs.data();
                return piano_direct_compile_grid_partition_entry(PIANO_GPU_CHIP_ID, 0, words, count, entry,
                                                                 r.claimed, &copy, r.allowed_isam,
                                                                 PIANO_GRID_WHOLE, &r.shader.code, &r.error);
            };
            char error[1024]{};
            if (piano_direct_translate_linked_air(air.data(), air.size(), c.function, threads.data(), false,
                                                  nullptr, 0, nullptr, 0, caps, consume, &result, error,
                                                  sizeof(error)))
                throw std::runtime_error(result.error ? result.error : error);
            const auto& shader = result.shader.code;
            const bool replaced_here = shader.shared_bytes % tile_alignment == tile_padding;
            const bool want_replacement = enabled && c.tile_n != 0;
            if (replaced_here != want_replacement)
                std::cerr << c.function << " as " << c.claimed << (isam ? "" : " (global storage)")
                          << ": " << (replaced_here ? "replaced" : "translated")
                          << ", " << shader.shared_bytes << " B shared, expected "
                          << (want_replacement ? "replacement" : "translation") << '\n';
            REQUIRE(replaced_here == want_replacement);
            if (replaced_here) {
                REQUIRE(shader.shared_bytes == bytes_per_tile_column * (c.tile_m + c.tile_n) + tile_padding);
                ++replaced;
            } else {
                REQUIRE(shader.shared_bytes == c.tg0 + c.tg1);
            }
            if (std::getenv("PIANO_TEST_NO_DISASSEMBLY"))
                continue;
            const auto op = inspect(shader);
            std::cout << c.function << " as " << c.claimed << (isam ? "" : " (global storage)") << ": "
                      << (replaced_here ? "replaced" : "translated") << ", " << shader.instruction_units
                      << " units, " << shader.full_regs << " regs, " << shader.shared_bytes << " B shared, "
                      << op.mads << " mad.f32, " << op.shuffles << " shuffles, " << op.global_fences << " global fences, "
                      << op.barriers << " bar.g, " << op.isam << " isam, " << op.ldg << " ldg, " << op.stg
                      << " stg, writes " << std::hex << shader.writes << std::dec << ", local " << shader.local[0] << "x" << shader.local[1] << "x" << shader.local[2] << ", subgroup "
                      << shader.subgroup_size << ", args " << shader.argument_dwords << ", private " << unsigned(shader.private_item_units) << "\n";
            if (!replaced_here)
                continue;
            // k7's bounds for the register-blocked kernel: no subgroup shuffles,
            // no global memory fences (the shared barriers keep only their
            // own local fence), two shared barriers per K tile, wide shared
            // reads, a dense mad.f32 body that fits the instruction cache.
            REQUIRE(op.shuffles == 0 && op.global_fences == 0 && op.fences <= op.barriers &&
                    op.barriers <= 2 && op.back_edges >= 1);
            // (rpt) forms fold four mads into one line, so count lines.
            REQUIRE(op.mads >= c.tile_n * c.tile_m / 128 * 4 && op.shared_quad >= 2);
            REQUIRE(shader.instruction_units <= 100 && shader.full_regs <= 32);
            REQUIRE(shader.writes == 0x08000000u && !shader.private_item_units);
            // The dispatch geometry is MPS's own, unchanged.
            REQUIRE(shader.local[0] == 128 && shader.local[1] == 1 && shader.local[2] == 1 &&
                    shader.subgroup_size == 64);
            if (isam == UINT32_MAX) {
                // A and B (and the parameter block) are sampler-free isam reads.
                REQUIRE(shader.isam_bindings == 0x34000000u && op.isam >= 1 && !op.ldg && !shader.argument_dwords);
            } else {
                REQUIRE(!shader.isam_bindings && !op.isam && op.ldg >= 1);
            }
        }
    }
    REQUIRE(replaced == (enabled ? 4u : 0u));

    // MPS dispatches a pipeline specialised by its threadgroup lengths (the
    // engine's variant path, which has no AIR of its own). The replacement must
    // reach it too: the dispatch then needs the 8.5 KiB tiles of the
    // replacement, where the translated shader asks for its 16 KiB of MPS tiles.
    const auto dispatch_shared = [&](const char* function) {
        unsigned shared = 0;
        auto mock = detail::make_mock_engine({.context = &shared, .complete = +[](void* context, const MockDispatch& d) {
            *static_cast<unsigned*>(context) = d.shared_field;
        }});
        auto& engine = *mock;
        const auto pipeline = engine.compile_air(std::as_bytes(std::span(air)), function, threads);
        const std::array args{
            Binding{26, engine.allocate(72), 0, 72},
            Binding{27, engine.allocate(4096), 0, 4096},
            Binding{28, engine.allocate(4096), 0, 4096},
            Binding{29, engine.allocate(4096), 0, 4096},
        };
        const std::array memory{ThreadgroupMemory{0, 12288}, ThreadgroupMemory{1, 4160}};
        REQUIRE(engine.wait(engine.dispatch(pipeline, args, Size{1, 1, 1}, {.threadgroup = memory})));
        return shared;
    };
    if (enabled) {
        const unsigned replaced_kib = dispatch_shared("NDArrayMatrixMultiplyNNA14");
        const unsigned control_kib = dispatch_shared("gemm_nn_layout");
        std::cout << "specialised dispatch shared field: replaced " << replaced_kib << ", translated "
                  << control_kib << "\n";
        REQUIRE(replaced_kib && replaced_kib < control_kib);
    }
}

void check_air(std::span<const uint8_t> air, const Fixture& fixture,
               std::span<const ThreadgroupMemory> shared = {},
               std::span<const FunctionConstant> constants = {})
{
    struct Compilation {
        Shader cached;
        Shader global;
        const char* error = nullptr;
        std::span<const ThreadgroupMemory> shared;
    } result{.shared = shared};
    const auto consume = +[](void* opaque, const uint32_t* words, size_t count, const char* entry,
                             const piano_direct_air_abi* abi) -> int {
        auto& r = *static_cast<Compilation*>(opaque);
        auto specialized = *abi;
        std::vector<piano_direct_spec> specs(abi->specs, abi->specs + abi->spec_count);
        for (auto& spec : specs) {
            if (spec.kind == PIANO_DIRECT_SPEC_THREADGROUP_LENGTH)
                for (const auto& memory : r.shared)
                    if (memory.index == spec.index)
                        spec.value = uint32_t(memory.length);
        }
        specialized.specs = specs.data();
        if (piano_direct_compile_air_spirv(PIANO_GPU_CHIP_ID, 0, words, count, entry,
                                          &specialized, &r.cached.code, &r.error))
            return -1;
        return piano_direct_compile_global_storage(PIANO_GPU_CHIP_ID, 0, words, count, entry,
                                                   &specialized, &r.global.code, &r.error);
    };
    std::vector<piano_direct_function_constant> values;
    for (const auto& constant : constants)
        values.push_back({constant.index, constant.metal_data_type,
                          reinterpret_cast<const uint8_t*>(constant.bytes.data()), constant.bytes.size(),
                          constant.name.data(), constant.name.size()});
    char error[2048]{};
    if (piano_direct_translate_air(air.data(), air.size(), fixture.entry, fixture.local.data(),
                                   false, values.data(), values.size(), consume, &result, error, sizeof(error)))
        throw std::runtime_error(result.error ? result.error : error);

    const auto& shader = result.cached.code;
    REQUIRE(shader.isam_bindings == fixture.read_slots);
    REQUIRE(shader.subgroup_size == 64);
    REQUIRE(!(shader.isam_bindings & shader.writes));
    REQUIRE(!result.global.code.isam_bindings);
    const auto entry = std::string_view(fixture.entry);
    const bool byte_fixture = entry == "fast_corners_like" || entry == "hysteresis_like";
    if (byte_fixture)
        REQUIRE(shader.isam_byte_bindings == 1 && !result.global.code.isam_byte_bindings);
    if (std::getenv("PIANO_TEST_NO_DISASSEMBLY"))
        return;
    const auto cached = inspect(shader);
    const auto global = inspect(result.global.code);
    std::cout << fixture.entry << " read_slots=0x" << std::hex << shader.isam_bindings << std::dec
              << " isam.v=" << cached.isam << " ldib=" << cached.ldib
              << " ldg=" << cached.ldg << " stg=" << cached.stg << " atomic.g=" << cached.global_atom
              << " global_variant_ldg=" << global.ldg << '\n';
    if (byte_fixture) {
        REQUIRE(cached.isam && cached.byte_extracts && !cached.byte_loads && !cached.byte_zero_arms);
        REQUIRE(global.byte_loads == (entry == "fast_corners_like" ? 21 : 17));
        // The output store can still carry a bounds branch after the reads.
        REQUIRE(!global.byte_zero_arms && !global.branches_before_byte_load && global.peak_reads >= 2);
        REQUIRE(cached.stg == 1 && global.stg == 1 && !cached.global_atom && !global.global_atom);
    }
    if (entry == "read_turns") {
        // One check for the run, whose loads then share a register; where it fails, one per load that picks the
        // result. With an address per load, three were in flight.
        REQUIRE(cached.isam == 16 && cached.isam_v4 == 16 && cached.ldg == 16);
        REQUIRE(cached.waits <= 15 && cached.peak_reads >= 6);
        return;
    }
    if (entry == "write_turns") {
        // The root table is read once, and no store orders the simdgroup's lanes.
        // The run that is inside the buffer has nothing between its stores.
        for (const auto& op : {cached, global})
            REQUIRE(op.stg == 32 && op.store_run >= 16 && !op.ldg && !op.fences && !op.barriers);
        return;
    }
    if (std::string_view(fixture.entry) == "gb_horizon_half") {
        REQUIRE(shader.merged_regs && shader.full_regs && !shader.half_regs);
        REQUIRE(cached.half_adds && cached.half_products);
        return;
    }
    REQUIRE((cached.stg || cached.global_atom) && (global.stg || global.global_atom));
    REQUIRE(!global.isam && !global.ldib);
    if (std::string_view(fixture.entry) == "matmul_tiled") {
        REQUIRE(!shader.private_item_units && !result.global.code.private_item_units);
        for (const auto& op : {cached, global}) {
            REQUIRE(op.fences == 1 && op.barriers == 1);
            REQUIRE(op.peak_reads >= 2 && !op.load_branches);
            REQUIRE(op.mads == 8);
            REQUIRE(op.shared_quad == 2);
            REQUIRE(op.shared_scalar == 8);
            REQUIRE(op.shared_loads == op.shared_scalar + op.shared_quad);
            REQUIRE(op.shared_scalar + 4 * op.shared_quad == 2 * op.mads);
        }
    }
    if (fixture.read_slots) {
        REQUIRE(cached.isam && !cached.ldib);
        REQUIRE(global.ldg > cached.ldg);
    } else {
        REQUIRE(!cached.isam && !cached.ldib && cached.ldg);
    }
    if (std::string_view(fixture.entry) == "vector_add" ||
        std::string_view(fixture.entry) == "vector_triad" ||
        std::string_view(fixture.entry) == "matmul_tiled") {
        REQUIRE(!cached.ldg);
        REQUIRE(cached.isam >= 2);
    }
}

void check_pm4(const piano_direct_shader& shader)
{
    constexpr uint64_t heap = UINT64_C(0x123456780000);
    const auto preamble = build_preamble();
    Dispatch d{
        .shader = shader,
        .groups = {1, 1, 1},
        .preamble = {heap - 0x4000, preamble.size() * 4},
        .code = {heap - 0x3000, 8192},
        .argument_table = {heap - 0x1000, sizeof(ArgumentTable)},
        .parameters = {heap - 0x800, sizeof(piano_direct_driver_params)},
        .writeback = {heap - 0x400, 4},
        .arguments = {{{heap + 0x100c, 0x20006}, {heap + 0x26010, 4099}, {heap + 0x30000, 4096}}},
        .tag = 42,
        .ibo_table = {heap, 2 * sizeof(tex::TextureDescriptor)},
    };
    const auto table = pack_ibo_table(d);
    constexpr uint8_t swiz[]{PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y, PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W};
    for (unsigned i = 0; i < 2; ++i) {
        tex::TextureDescriptor turnip;
        fdl6_buffer_view_init<A8XX>(turnip.data(), PIPE_FORMAT_R16_UINT, swiz,
                                   d.arguments[i].address, d.arguments[i].bytes, 1,
                                   FDL_SSBO_EMULATION_DISABLED);
        REQUIRE(table[i] == turnip);
    }
    REQUIRE(table[2] == tex::TextureDescriptor{});
    for (unsigned n : {2u, 3u, 4u, 255u}) {
        REQUIRE(!isam_range({heap, n * 4 - 1}, n));
        REQUIRE(!isam_range({heap + 2, n * 4}, n));
        REQUIRE(isam_range({heap + 4, n * 4}, n));
    }
    REQUIRE(!isam_range({heap, 3}) && isam_range({heap, 4}));
    REQUIRE(isam_range({heap, uint64_t(tex::max_typed_buffer_elements) * 2}));
    REQUIRE(!isam_range({heap, UINT64_C(1) << 30}));
    REQUIRE(!isam_range({heap, UINT64_C(1) << 32}));
    auto byte_shader = shader;
    byte_shader.isam_byte_bindings = 1;
    byte_shader.isam_prefix_words[0] = 4;
    REQUIRE(!isam_range({heap, 12}, byte_shader, 0));
    REQUIRE(!isam_range({heap, 17}, byte_shader, 0));
    REQUIRE(!isam_range({heap + 1, 16}, byte_shader, 0));
    REQUIRE(isam_range({heap, 16}, byte_shader, 0));

    // Every bound record names its buffer's address, ISAM bindings included: a run of vectors checked
    // once loads its base from here (air_streams.h).
    const auto records = pack_arguments(d);
    for (unsigned i = 0; i < d.arguments.size(); ++i) {
        if (!(d.shader.bindings & (1u << i)))
            continue;
        REQUIRE(records[4 * i] == uint32_t(d.arguments[i].address) &&
                records[4 * i + 1] == uint32_t(d.arguments[i].address >> 32) &&
                records[4 * i + 2] == uint32_t(d.arguments[i].bytes));
    }
    const auto words = build_dispatch(d);
    REQUIRE(validate_dispatch(words, d, records));
    std::vector<AdrenoPM4Packet> packets(words.size());
    size_t count = 0;
    REQUIRE(AdrenoPM4Plan(words.data(), words.size(), packets.data(), packets.size(), &count) ==
            AdrenoPM4Success);
    unsigned state = 0;
    for (const auto& packet : std::span(packets).first(count)) {
        const auto payload = std::span(words).subspan(packet.header_word + 1, packet.payload_words);
        if (packet.type == 4 && packet.identifier == REG_A7XX_SP_CS_BINDLESS_BASE(1)) {
            REQUIRE(state == 0 && payload.size() == 2);
            REQUIRE(payload[0] == (uint32_t(heap) | BINDLESS_DESCRIPTOR_64B) &&
                    payload[1] == uint32_t(heap >> 32));
            state = 1;
        }
        if (packet.type == 4 && packet.identifier == REG_A6XX_SP_CS_BINDLESS_INVALIDATE) {
            REQUIRE(state == 1 && payload.size() == 1 && payload[0] == 1);
            // Reproduce the old Gen8 encoding. The generated SP_UPDATE_CNTL
            // packer discards the Gen7 bindless bits, leaving a zero write.
            auto stale = words;
            REQUIRE(AdrenoPM4Type4(0xab1f, 1, &stale[packet.header_word]) == AdrenoPM4Success);
            stale[packet.header_word + 1] = 0;
            REQUIRE(!validate_dispatch(stale, d, pack_arguments(d)));
            state = 2;
        }
        if (packet.type == 7 && packet.identifier == CP_LOAD_STATE6_FRAG && payload.size() == 3) {
            REQUIRE(state == 2);
            REQUIRE(payload[0] == (CP_LOAD_STATE6_0_STATE_BLOCK(SB6_CS_SHADER) |
                                   CP_LOAD_STATE6_0_STATE_TYPE(ST6_UAV) |
                                   CP_LOAD_STATE6_0_STATE_SRC(SS6_BINDLESS) |
                                   CP_LOAD_STATE6_0_NUM_UNIT(2)));
            REQUIRE(payload[1] == (1u << 28) && payload[2] == 0);
            state = 3;
        }
    }
    REQUIRE(state == 3);

    std::vector<uint32_t> warm;
    append_dispatch(warm, d, {.first = false, .last = false});
    std::span<const uint32_t> stream(warm);
    Packet packet{};
    REQUIRE(read_packet(stream, packet) && !packet.register_write && packet.id == CP_WAIT_FOR_IDLE);
    REQUIRE(read_packet(stream, packet) && !packet.register_write && packet.id == CP_WAIT_FOR_ME);
    while (!stream.empty()) {
        REQUIRE(read_packet(stream, packet));
        REQUIRE(packet.register_write || packet.id != CP_EVENT_WRITE7);
    }
}

void check_batch(std::span<const uint32_t> spirv, std::span<const uint8_t> air)
{
    struct Launch {
        uint64_t heap;
        bool dependency;
        std::vector<std::array<uint64_t, 2>> ibos;
    };
    std::vector<Launch> trace;
    auto mock = make_mock_engine({.context = &trace, .complete = +[](void* opaque, const MockDispatch& d) {
        static_cast<std::vector<Launch>*>(opaque)->push_back({d.ibo_heap, d.dependency_barrier, d.ibos});
    }});
    const auto p = mock->compile(spirv);
    auto a = mock->allocate(4096), b = mock->allocate(4096), out = mock->allocate(4096);
    Engine::Batch batch{};
    for (unsigned i = 0; i < 8; ++i) {
        batch.dispatches.push_back({.pipeline = p,
            .bindings = {{0, a, i * 4, 256}, {1, b, i * 4, 256}, {2, out, i * 256, 256}},
            .groups = {1, 1, 1}});
    }
    REQUIRE(mock->wait(mock->submit(batch)));
    REQUIRE(trace.size() == 8 && mock->queue_stats().submitted == 1);
    std::vector<uint64_t> heaps;
    for (unsigned i = 0; i < trace.size(); ++i) {
        const auto& launch = trace[i];
        REQUIRE(!launch.dependency && launch.heap && launch.ibos.size() == 2);
        REQUIRE((launch.ibos[0] == std::array<uint64_t, 2>{a.gpu_address() + i * 4, 256}));
        REQUIRE((launch.ibos[1] == std::array<uint64_t, 2>{b.gpu_address() + i * 4, 256}));
        REQUIRE(std::ranges::find(heaps, launch.heap) == heaps.end());
        heaps.push_back(launch.heap);
    }

    // The same Metal range may be a read-only input and a writable output.
    std::array aliased{Binding{0, a, 4, 256}, Binding{1, b, 4, 256}, Binding{2, a, 0, 256}};
    REQUIRE(mock->wait(mock->dispatch(p, aliased, {1, 1, 1})));
    REQUIRE(trace.size() == 9 && trace.back().ibos.empty() && !trace.back().heap);
    const auto metal = mock->compile_air(std::as_bytes(air), "vector_add", {64, 1, 1});
    // Only slot zero overlaps the output. Check the compacted descriptor
    // index, a regional specialization, both aliases, and re-use after it.
    for (unsigned i = 0; i < 2; ++i) {
        REQUIRE(mock->wait(mock->dispatch_threads(metal, aliased, {86, 1, 1})));
        REQUIRE(trace.size() == 11 + i * 3);
        for (const auto& region : std::span(trace).last(2)) {
            REQUIRE(region.ibos.size() == 1 && region.heap);
            REQUIRE((region.ibos[0] == std::array<uint64_t, 2>{b.gpu_address() + 4, 256}));
        }
        auto both = aliased;
        both[1].buffer = a;
        REQUIRE(mock->wait(mock->dispatch(metal, both, {1, 1, 1})));
        REQUIRE(trace.back().ibos.empty() && !trace.back().heap);
    }
    for (unsigned bytes : {1u, 2u, 3u, 4u}) {
        std::array small{Binding{0, a, 0, bytes}, Binding{1, b, 0, 256}, Binding{2, out, 0, 256}};
        REQUIRE(mock->wait(mock->dispatch(metal, small, {1, 1, 1})));
        REQUIRE(trace.back().ibos.size() == (bytes < 4 ? 1 : 2));
    }
    // Metal's setBuffer(offset:) gives the entire suffix to each slot.
    // The only common data here are the two read-only views, and the
    // output suffixes whose proven first 256 bytes may or may not overlap.
    for (unsigned offset : {0u, 252u, 256u, 512u}) {
        Engine::Batch pair;
        for (unsigned start : {0u, offset})
            pair.dispatches.push_back({.pipeline = metal,
                .bindings = {{0, a, 0, 4096}, {1, b, 0, 4096}, {2, out, start, 4096 - start}},
                .groups = {1, 1, 1}});
        trace.clear();
        REQUIRE(mock->wait(mock->submit(pair)));
        REQUIRE(trace.size() == 2 && trace[1].dependency == (offset < 256));
        REQUIRE(trace[1].ibos[0][1] == 4096);
    }
    std::cout << "Mixed AIR alias and full fallback, including remainder groups, passed\n";
}

void check_large_fallback(std::span<const uint32_t> spirv)
{
    auto io = make_mock();
    const SharedTransport transport{
        io.get(),
        +[](void* opaque, unsigned selector, const void* in, size_t bytes, void* out, size_t* size) {
            return static_cast<Transport*>(opaque)->call(selector, in, bytes, out, size);
        },
        +[](void* opaque, unsigned token, bool cached, uintptr_t* address, size_t* bytes) {
            return static_cast<Transport*>(opaque)->map_cpu(token, cached, *address, *bytes);
        },
        +[](void* opaque, unsigned token, uintptr_t address) {
            return static_cast<Transport*>(opaque)->unmap_cpu(token, address);
        },
    };
    Engine engine(transport, {UINT64_C(0x1ff000000), 16u << 20});
    const size_t bytes = (1u << 30) + 4u;
    // Validate a synthetic borrowed address without allocating or submitting a large BO.
    auto large = engine.borrow_buffer(UINT64_C(0x100004000), bytes, io, true);
    engine.validate({.pipeline = engine.compile(spirv),
                     .bindings = {{0, large, 0, bytes}, {1, engine.allocate(256), 0, 256},
                                  {2, engine.allocate(256), 0, 256}},
                     .groups = {1, 1, 1}});
    REQUIRE(engine.queue_stats().submitted == 0);
    std::cout << "1 GiB + 4 byte binding validated through global storage\n";
}

enum class BvhWindowCase {
    OkIf,
    OkMasked,
    Gap,
    Short,
    Branch,
    Monotone,
    Predicate,
    LimitStraddle,
    Base,
};

struct SpvBuilder {
    uint32_t next_id = 1;
    std::vector<uint32_t> decos, types, body;
    std::unordered_map<uint32_t, uint32_t> u32_consts;
    uint32_t void_t = 0, fn_t = 0, bool_t = 0, u32_t = 0, v3u32_t = 0;
    uint32_t ptr_in_v3 = 0, ptr_in_u32 = 0, arr_t = 0, buf_t = 0;
    uint32_t ptr_sb_buf = 0, ptr_sb_u32 = 0;
    uint32_t gl_gid = 0, nodes = 0, indices = 0, out = 0, main_fn = 0;

    static void emit(std::vector<uint32_t>& dst, uint16_t op, std::initializer_list<uint32_t> words)
    {
        dst.push_back((uint32_t(words.size() + 1) << 16) | op);
        dst.insert(dst.end(), words.begin(), words.end());
    }

    uint32_t id() { return next_id++; }

    uint32_t c32(uint32_t v)
    {
        auto [it, inserted] = u32_consts.emplace(v, 0);
        if (inserted) {
            it->second = id();
            emit(types, SpvOpConstant, {u32_t, it->second, v});
        }
        return it->second;
    }

    uint32_t alu(uint16_t op, uint32_t ty, uint32_t a, uint32_t b)
    {
        uint32_t r = id();
        emit(body, op, {ty, r, a, b});
        return r;
    }

    uint32_t select(uint32_t ty, uint32_t cond, uint32_t t, uint32_t f)
    {
        uint32_t r = id();
        emit(body, SpvOpSelect, {ty, r, cond, t, f});
        return r;
    }

    uint32_t load_word(uint32_t buf, uint32_t word_idx)
    {
        uint32_t ptr = id();
        emit(body, SpvOpAccessChain, {ptr_sb_u32, ptr, buf, c32(0), word_idx});
        uint32_t val = id();
        emit(body, SpvOpLoad, {u32_t, val, ptr});
        return val;
    }

    void store_word(uint32_t buf, uint32_t word_idx, uint32_t val)
    {
        uint32_t ptr = id();
        emit(body, SpvOpAccessChain, {ptr_sb_u32, ptr, buf, c32(0), word_idx});
        emit(body, SpvOpStore, {ptr, val});
    }

    uint32_t checked_load(uint32_t buf, uint32_t bytes, uint32_t byte_off)
    {
        uint32_t enough = alu(SpvOpUGreaterThanEqual, bool_t, bytes, c32(4));
        uint32_t last = alu(SpvOpIAdd, u32_t, bytes, c32(0u - 4u));
        uint32_t fits = alu(SpvOpUGreaterThanEqual, bool_t, last, byte_off);
        uint32_t inb = alu(SpvOpLogicalAnd, bool_t, enough, fits);
        uint32_t safe = select(u32_t, inb, byte_off, c32(0));
        uint32_t widx = alu(SpvOpShiftRightLogical, u32_t, safe, c32(2));
        uint32_t raw = load_word(buf, widx);
        return select(u32_t, inb, raw, c32(0));
    }

    uint32_t masked_load(uint32_t buf, uint32_t guard, uint32_t byte_off)
    {
        uint32_t safe = select(u32_t, guard, byte_off, c32(0));
        uint32_t widx = alu(SpvOpShiftRightLogical, u32_t, safe, c32(2));
        uint32_t raw = load_word(buf, widx);
        return select(u32_t, guard, raw, c32(0));
    }

    uint32_t mix_values(std::span<const uint32_t> vals)
    {
        if (vals.size() == 12) {
            auto group = [&](unsigned base_i, uint32_t w1, uint32_t w3) {
                uint32_t a = alu(SpvOpBitwiseXor, u32_t, vals[base_i],
                                 alu(SpvOpIMul, u32_t, vals[base_i + 1], c32(w1)));
                uint32_t b = alu(SpvOpBitwiseXor, u32_t, vals[base_i + 2],
                                 alu(SpvOpIMul, u32_t, vals[base_i + 3], c32(w3)));
                return alu(SpvOpIAdd, u32_t, a, b);
            };
            uint32_t g0 = group(0, 3u, 5u);
            uint32_t g1 = group(4, 7u, 11u);
            uint32_t g2 = group(8, 13u, 17u);
            uint32_t acc = alu(SpvOpIAdd, u32_t, g0, alu(SpvOpIMul, u32_t, g1, c32(19u)));
            return alu(SpvOpIAdd, u32_t, acc, alu(SpvOpIMul, u32_t, g2, c32(23u)));
        }
        uint32_t acc = vals[0];
        for (size_t i = 1; i < vals.size(); ++i)
            acc = alu(SpvOpBitwiseXor, u32_t, alu(SpvOpIMul, u32_t, acc, c32(3u)), vals[i]);
        return acc;
    }

    std::vector<uint32_t> build(BvhWindowCase mode)
    {
        void_t = id();
        fn_t = id();
        bool_t = id();
        u32_t = id();
        v3u32_t = id();
        ptr_in_v3 = id();
        ptr_in_u32 = id();
        arr_t = id();
        buf_t = id();
        ptr_sb_buf = id();
        ptr_sb_u32 = id();
        gl_gid = id();
        nodes = id();
        indices = id();
        out = id();
        main_fn = id();

        emit(decos, SpvOpDecorate, {arr_t, SpvDecorationArrayStride, 4});
        emit(decos, SpvOpDecorate, {buf_t, SpvDecorationBlock});
        emit(decos, SpvOpMemberDecorate, {buf_t, 0, SpvDecorationOffset, 0});
        for (auto [var, binding] : std::array<std::pair<uint32_t, uint32_t>, 3>{
                 {{nodes, 0}, {indices, 1}, {out, 2}}}) {
            emit(decos, SpvOpDecorate, {var, SpvDecorationDescriptorSet, 0});
            emit(decos, SpvOpDecorate, {var, SpvDecorationBinding, binding});
        }
        emit(decos, SpvOpDecorate, {gl_gid, SpvDecorationBuiltIn, SpvBuiltInGlobalInvocationId});

        emit(types, SpvOpTypeVoid, {void_t});
        emit(types, SpvOpTypeFunction, {fn_t, void_t});
        emit(types, SpvOpTypeBool, {bool_t});
        emit(types, SpvOpTypeInt, {u32_t, 32, 0});
        emit(types, SpvOpTypeVector, {v3u32_t, u32_t, 3});
        emit(types, SpvOpTypePointer, {ptr_in_v3, SpvStorageClassInput, v3u32_t});
        emit(types, SpvOpTypePointer, {ptr_in_u32, SpvStorageClassInput, u32_t});
        emit(types, SpvOpTypeRuntimeArray, {arr_t, u32_t});
        emit(types, SpvOpTypeStruct, {buf_t, arr_t});
        emit(types, SpvOpTypePointer, {ptr_sb_buf, SpvStorageClassStorageBuffer, buf_t});
        emit(types, SpvOpTypePointer, {ptr_sb_u32, SpvStorageClassStorageBuffer, u32_t});
        emit(types, SpvOpVariable, {ptr_in_v3, gl_gid, SpvStorageClassInput});
        emit(types, SpvOpVariable, {ptr_sb_buf, nodes, SpvStorageClassStorageBuffer});
        emit(types, SpvOpVariable, {ptr_sb_buf, indices, SpvStorageClassStorageBuffer});
        emit(types, SpvOpVariable, {ptr_sb_buf, out, SpvStorageClassStorageBuffer});

        uint32_t ptr_wg_u32 = 0, wg_var = 0;
        if (mode == BvhWindowCase::OkMasked || mode == BvhWindowCase::Predicate) {
            uint32_t wg_arr_t = id(), ptr_wg = id();
            ptr_wg_u32 = id();
            wg_var = id();
            emit(types, SpvOpTypeArray, {wg_arr_t, u32_t, c32(1)});
            emit(types, SpvOpTypePointer, {ptr_wg, SpvStorageClassWorkgroup, wg_arr_t});
            emit(types, SpvOpTypePointer, {ptr_wg_u32, SpvStorageClassWorkgroup, u32_t});
            emit(types, SpvOpVariable, {ptr_wg, wg_var, SpvStorageClassWorkgroup});
        }

        uint32_t entry_lbl = id();
        emit(body, SpvOpFunction, {void_t, main_fn, SpvFunctionControlMaskNone, fn_t});
        emit(body, SpvOpLabel, {entry_lbl});

        uint32_t gid_ptr = id();
        emit(body, SpvOpAccessChain, {ptr_in_u32, gid_ptr, gl_gid, c32(0)});
        uint32_t tid = id();
        emit(body, SpvOpLoad, {u32_t, tid, gid_ptr});

        uint32_t idx_len = id();
        emit(body, SpvOpArrayLength, {u32_t, idx_len, indices, 0});
        uint32_t idx_bytes = alu(SpvOpShiftLeftLogical, u32_t, idx_len, c32(2));
        uint32_t idx_off = alu(SpvOpShiftLeftLogical, u32_t, tid, c32(2));
        uint32_t node_idx = checked_load(indices, idx_bytes, idx_off);

        uint32_t base = alu(SpvOpIMul, u32_t, node_idx, c32(48));
        uint32_t nodes_len = id();
        emit(body, SpvOpArrayLength, {u32_t, nodes_len, nodes, 0});
        uint32_t bytes = alu(SpvOpShiftLeftLogical, u32_t, nodes_len, c32(2));

        auto window_guard = [&](uint32_t b, uint32_t w, uint16_t comb_op = SpvOpLogicalAnd) {
            uint32_t enough = alu(SpvOpUGreaterThanEqual, bool_t, bytes, c32(w));
            uint32_t last = alu(SpvOpIAdd, u32_t, bytes, c32(0u - w));
            uint32_t fits = alu(SpvOpUGreaterThanEqual, bool_t, last, b);
            return alu(comb_op, bool_t, enough, fits);
        };
        auto offset_for = [&](uint32_t b, uint32_t k) {
            return k ? alu(SpvOpIAdd, u32_t, b, c32(4u * k)) : b;
        };

        uint32_t result = 0;
        if (mode == BvhWindowCase::OkMasked || mode == BvhWindowCase::Predicate) {
            uint32_t wg_ptr = id();
            emit(body, SpvOpAccessChain, {ptr_wg_u32, wg_ptr, wg_var, c32(0)});
            emit(body, SpvOpStore, {wg_ptr, c32(0)});
            emit(body, SpvOpControlBarrier,
                 {c32(SpvScopeWorkgroup), c32(SpvScopeWorkgroup),
                  c32(SpvMemorySemanticsAcquireReleaseMask | SpvMemorySemanticsWorkgroupMemoryMask)});
            uint32_t wg_zero = id();
            emit(body, SpvOpLoad, {u32_t, wg_zero, wg_ptr});
            uint32_t guard = window_guard(base, 48u);
            unsigned count = mode == BvhWindowCase::OkMasked ? 12u : 4u;
            std::vector<uint32_t> vals;
            vals.reserve(count);
            for (unsigned k = 0; k < count; ++k) {
                uint32_t g = guard;
                if (mode == BvhWindowCase::Predicate) {
                    uint32_t bit = alu(SpvOpBitwiseAnd, u32_t, tid, c32(1u << k));
                    uint32_t pred = alu(SpvOpINotEqual, bool_t, bit, c32(0));
                    g = alu(SpvOpLogicalAnd, bool_t, guard, pred);
                }
                vals.push_back(masked_load(nodes, g, offset_for(base, k)));
            }
            result = alu(SpvOpBitwiseXor, u32_t, mix_values(vals), wg_zero);
        } else {
            uint32_t base1 = 0, guard = 0;
            if (mode == BvhWindowCase::Monotone) {
                guard = window_guard(base, 48u, SpvOpLogicalOr);
            } else if (mode == BvhWindowCase::LimitStraddle) {
                guard = window_guard(base, 8u);
            } else if (mode == BvhWindowCase::Base) {
                base1 = alu(SpvOpIMul, u32_t, alu(SpvOpBitwiseXor, u32_t, node_idx, c32(1)), c32(48));
                guard = alu(SpvOpLogicalAnd, bool_t, window_guard(base, 48u), window_guard(base1, 48u));
            } else {
                guard = window_guard(base, 48u);
            }

            uint32_t then_lbl = id(), merge_lbl = id();
            emit(body, SpvOpSelectionMerge, {merge_lbl, SpvSelectionControlMaskNone});
            emit(body, SpvOpBranchConditional, {guard, then_lbl, merge_lbl});
            emit(body, SpvOpLabel, {then_lbl});

            uint32_t then_val = 0, then_exit = then_lbl;
            if (mode == BvhWindowCase::OkIf) {
                std::vector<uint32_t> vals;
                vals.reserve(12);
                for (unsigned k = 0; k < 12; ++k)
                    vals.push_back(checked_load(nodes, bytes, offset_for(base, k)));
                then_val = mix_values(vals);
            } else if (mode == BvhWindowCase::Gap) {
                std::array<uint32_t, 4> vals{};
                const unsigned ks[4] = {0, 2, 4, 6};
                for (unsigned i = 0; i < 4; ++i)
                    vals[i] = checked_load(nodes, bytes, offset_for(base, ks[i]));
                then_val = mix_values(vals);
            } else if (mode == BvhWindowCase::Short) {
                uint32_t v0 = checked_load(nodes, bytes, base);
                then_val = v0;
            } else if (mode == BvhWindowCase::Monotone) {
                std::array<uint32_t, 4> vals{};
                for (unsigned k = 0; k < 4; ++k)
                    vals[k] = checked_load(nodes, bytes, offset_for(base, k));
                then_val = mix_values(vals);
            } else if (mode == BvhWindowCase::LimitStraddle) {
                std::array<uint32_t, 2> vals = {
                    checked_load(nodes, bytes, offset_for(base, 1)),
                    checked_load(nodes, bytes, offset_for(base, 2)),
                };
                then_val = mix_values(vals);
            } else if (mode == BvhWindowCase::Base) {
                std::array<uint32_t, 4> vals = {
                    checked_load(nodes, bytes, offset_for(base, 0)),
                    checked_load(nodes, bytes, offset_for(base1, 1)),
                    checked_load(nodes, bytes, offset_for(base, 2)),
                    checked_load(nodes, bytes, offset_for(base1, 3)),
                };
                then_val = mix_values(vals);
            } else if (mode == BvhWindowCase::Branch) {
                uint32_t d0 = checked_load(nodes, bytes, offset_for(base, 0));
                uint32_t b1_cond = alu(SpvOpINotEqual, bool_t,
                                       alu(SpvOpBitwiseAnd, u32_t, tid, c32(1)), c32(0));
                uint32_t b1_then = id(), b1_merge = id();
                emit(body, SpvOpSelectionMerge, {b1_merge, SpvSelectionControlMaskNone});
                emit(body, SpvOpBranchConditional, {b1_cond, b1_then, b1_merge});
                emit(body, SpvOpLabel, {b1_then});
                uint32_t d1 = checked_load(nodes, bytes, offset_for(base, 1));
                store_word(out, alu(SpvOpIAdd, u32_t, tid, c32(64)), d1);
                emit(body, SpvOpBranch, {b1_merge});
                emit(body, SpvOpLabel, {b1_merge});
                uint32_t p1 = id();
                emit(body, SpvOpPhi, {u32_t, p1, d1, b1_then, c32(0), then_lbl});

                uint32_t b2_cond = alu(SpvOpINotEqual, bool_t,
                                       alu(SpvOpBitwiseAnd, u32_t, tid, c32(2)), c32(0));
                uint32_t b2_then = id(), b2_merge = id();
                emit(body, SpvOpSelectionMerge, {b2_merge, SpvSelectionControlMaskNone});
                emit(body, SpvOpBranchConditional, {b2_cond, b2_then, b2_merge});
                emit(body, SpvOpLabel, {b2_then});
                uint32_t d2 = checked_load(nodes, bytes, offset_for(base, 2));
                store_word(out, alu(SpvOpIAdd, u32_t, tid, c32(128)), d2);
                emit(body, SpvOpBranch, {b2_merge});
                emit(body, SpvOpLabel, {b2_merge});
                uint32_t p2 = id();
                emit(body, SpvOpPhi, {u32_t, p2, d2, b2_then, c32(0), b1_merge});

                uint32_t d3 = checked_load(nodes, bytes, offset_for(base, 3));
                std::array<uint32_t, 4> vals = {d0, p1, p2, d3};
                then_val = mix_values(vals);
                then_exit = b2_merge;
            }

            emit(body, SpvOpBranch, {merge_lbl});
            emit(body, SpvOpLabel, {merge_lbl});
            result = id();
            emit(body, SpvOpPhi, {u32_t, result, then_val, then_exit, c32(0), entry_lbl});
        }

        store_word(out, tid, result);
        emit(body, SpvOpReturn, {});
        emit(body, SpvOpFunctionEnd, {});

        std::vector<uint32_t> mod = {SpvMagicNumber, 0x00010300u, 0u, next_id, 0u};
        emit(mod, SpvOpCapability, {SpvCapabilityShader});
        emit(mod, SpvOpMemoryModel, {SpvAddressingModelLogical, SpvMemoryModelGLSL450});
        emit(mod, SpvOpEntryPoint, {SpvExecutionModelGLCompute, main_fn, 0x6e69616du, 0u, gl_gid});
        emit(mod, SpvOpExecutionMode, {main_fn, SpvExecutionModeLocalSize, 64, 1, 1});
        mod.insert(mod.end(), decos.begin(), decos.end());
        mod.insert(mod.end(), types.begin(), types.end());
        mod.insert(mod.end(), body.begin(), body.end());
        return mod;
    }
};

uint32_t bvh_node_mix_cpu(const std::array<uint32_t, 12>& d)
{
    auto group = [&](unsigned base_i, uint32_t w1, uint32_t w3) {
        return (d[base_i] ^ (d[base_i + 1] * w1)) + (d[base_i + 2] ^ (d[base_i + 3] * w3));
    };
    const uint32_t g0 = group(0, 3u, 5u);
    const uint32_t g1 = group(4, 7u, 11u);
    const uint32_t g2 = group(8, 13u, 17u);
    return g0 + (g1 * 19u) + (g2 * 23u);
}

void check_bvh_window_join()
{
    piano_direct_air_abi abi{};
    abi.bindings = 7u;
    abi.writes = 4u;
    abi.root_offset = UINT32_MAX;
    abi.region_offset = UINT32_MAX;
    abi.blob_binding = UINT32_MAX;
    abi.storage_bindings[0] = 1u;
    abi.storage_bindings[1] = 2u;
    abi.storage_bindings[2] = 3u;

    const bool inspect_opcodes = !std::getenv("PIANO_TEST_NO_DISASSEMBLY");
    const auto compile_air = [&](BvhWindowCase mode, uint32_t allowed_isam = UINT32_MAX) {
        SpvBuilder builder;
        const auto spv = builder.build(mode);
        Shader shader;
        const char* error = nullptr;
        const int rc = allowed_isam == UINT32_MAX
                           ? piano_direct_compile_air_spirv(PIANO_GPU_CHIP_ID, 0, spv.data(), spv.size(),
                                                            "main", &abi, &shader.code, &error)
                           : piano_direct_compile_masked_storage(PIANO_GPU_CHIP_ID, 0, spv.data(), spv.size(),
                                                                 "main", &abi, allowed_isam, &shader.code, &error);
        if (rc)
            throw std::runtime_error(error ? error : "BVH window compile failed");
        return shader;
    };

    // 1. 48-byte LinearBVHNode fixtures: both enclosing-if and branchless masked forms
    //    join dwords 0-3, 4-7, 8-11 into 3x v4 isam.v.base1 loads and record prefix[0] = 4.
    const auto joined_if = compile_air(BvhWindowCase::OkIf);
    const auto scalar_if = compile_air(BvhWindowCase::OkIf, 3u);
    REQUIRE(joined_if.code.isam_bindings == 3u && joined_if.code.writes == 4u);
    REQUIRE(joined_if.code.isam_prefix_words[0] == 4u && joined_if.code.isam_prefix_words[1] == 0u);
    REQUIRE(scalar_if.code.isam_bindings == 3u && scalar_if.code.isam_prefix_words[0] == 0u);

    const auto joined_masked = compile_air(BvhWindowCase::OkMasked);
    const auto scalar_masked = compile_air(BvhWindowCase::OkMasked, 3u);
    REQUIRE(joined_masked.code.isam_bindings == 3u && joined_masked.code.writes == 4u);
    REQUIRE(joined_masked.code.isam_prefix_words[0] == 4u && joined_masked.code.isam_prefix_words[1] == 0u);
    REQUIRE(scalar_masked.code.isam_bindings == 3u && scalar_masked.code.isam_prefix_words[0] == 0u);

    if (inspect_opcodes) {
        const auto op_j_if = inspect(joined_if.code);
        const auto op_s_if = inspect(scalar_if.code);
        const auto op_j_mask = inspect(joined_masked.code);
        const auto op_s_mask = inspect(scalar_masked.code);
        std::cout << "bvh_window_if: v4=" << op_j_if.isam_v4 << " v1=" << op_j_if.isam_v1
                  << " units=" << joined_if.code.instruction_units << " (scalar v1=" << op_s_if.isam_v1
                  << " units=" << scalar_if.code.instruction_units << ")\n";
        std::cout << "bvh_window_masked: v4=" << op_j_mask.isam_v4 << " v1=" << op_j_mask.isam_v1
                  << " units=" << joined_masked.code.instruction_units << " (scalar v1=" << op_s_mask.isam_v1
                  << " units=" << scalar_masked.code.instruction_units << ")\n";
        REQUIRE(op_j_if.isam_v4 == 3u && op_j_if.isam_v3 == 0u && op_j_if.isam_v2 == 0u && op_j_if.isam_v1 == 1u);
        REQUIRE(op_s_if.isam_v4 == 0u && op_s_if.isam_v1 == 13u);
        REQUIRE(joined_if.code.instruction_units < scalar_if.code.instruction_units);
        REQUIRE(op_j_mask.isam_v4 == 3u && op_j_mask.isam_v3 == 0u && op_j_mask.isam_v2 == 0u && op_j_mask.isam_v1 == 1u);
        REQUIRE(op_s_mask.isam_v4 == 0u && op_s_mask.isam_v1 == 13u);
        REQUIRE(joined_masked.code.instruction_units < scalar_masked.code.instruction_units);
    }

    // 2. CPU reference equivalence over ragged buffer shapes including the last node at buffer end.
    constexpr uint64_t heap = UINT64_C(0x200000000);
    std::vector<uint8_t> backing(192);
    for (size_t i = 0; i < backing.size(); ++i)
        backing[i] = uint8_t((i * 73u + 19u) & 0xffu);
    auto read_u32 = [&](size_t bytes, uint64_t addr) {
        REQUIRE(addr + 4 <= bytes);
        uint32_t v = 0;
        for (unsigned b = 0; b < 4; ++b)
            v |= uint32_t(backing[addr + b]) << (8u * b);
        return v;
    };
    const uint32_t sizes[] = {0, 1, 3, 4, 7, 8, 12, 15, 16, 20, 44, 47, 48, 49, 51, 52, 56, 60,
                              92, 95, 96, 97, 100, 140, 143, 144, 148};
    const uint32_t node_indices[] = {0u, 1u, 2u, 3u, 4u, 0x05555554u, 0x05555555u, 0x05555556u,
                                     0x10000000u, 0xffffffffu};
    for (uint32_t bytes : sizes) {
        const bool joined_ok = isam_range({heap, bytes}, joined_if.code.isam_prefix_words[0]);
        REQUIRE(joined_ok == (bytes >= 16u));
        const uint32_t aligned = bytes & ~3u;
        for (uint32_t nidx : node_indices) {
            const uint32_t base = nidx * 48u;
            const bool guard = aligned >= 48u && (aligned - 48u) >= base;

            // Scalar reference (per-word guarded loads)
            uint32_t scalar_out = 0u;
            if (guard) {
                std::array<uint32_t, 12> d{};
                for (unsigned k = 0; k < 12; ++k) {
                    const uint32_t off = base + 4u * k;
                    const bool inb = aligned >= 4u && (aligned - 4u) >= off;
                    d[k] = inb ? read_u32(bytes, off) : 0u;
                }
                scalar_out = bvh_node_mix_cpu(d);
            }

            if (joined_ok) {
                // Enclosing-if joined path: 3x v4 loads inside if(guard)
                uint32_t joined_if_out = 0u;
                if (guard) {
                    std::array<uint32_t, 12> d{};
                    for (unsigned g = 0; g < 3; ++g) {
                        const uint64_t addr64 = uint64_t(base) + 16ull * g;
                        REQUIRE(addr64 <= UINT32_MAX && addr64 + 16ull <= bytes);
                        for (unsigned c = 0; c < 4; ++c)
                            d[4u * g + c] = read_u32(bytes, addr64 + 4ull * c);
                    }
                    joined_if_out = bvh_node_mix_cpu(d);
                }
                REQUIRE(joined_if_out == scalar_out);

                // Branchless masked joined path: 3x v4 loads at guard ? base+16g : 0
                std::array<uint32_t, 12> dm{};
                for (unsigned g = 0; g < 3; ++g) {
                    const uint64_t addr64 = guard ? (uint64_t(base) + 16ull * g) : 0ull;
                    REQUIRE(addr64 <= UINT32_MAX && addr64 + 16ull <= bytes);
                    for (unsigned c = 0; c < 4; ++c) {
                        const uint32_t raw = read_u32(bytes, addr64 + 4ull * c);
                        dm[4u * g + c] = guard ? raw : 0u;
                    }
                }
                const uint32_t joined_masked_out = bvh_node_mix_cpu(dm);
                REQUIRE(joined_masked_out == scalar_out);
            }
        }
    }

    // 3. Mutants that must refuse window joining and stay scalar.
    for (const auto& [name, mode] : std::array<std::pair<const char*, BvhWindowCase>, 7>{{
             {"ADJ_GAP", BvhWindowCase::Gap},
             {"ADJ_SHORT", BvhWindowCase::Short},
             {"ADJ_BRANCH", BvhWindowCase::Branch},
             {"ADJ_MONOTONE", BvhWindowCase::Monotone},
             {"ADJ_PREDICATE", BvhWindowCase::Predicate},
             {"ADJ_LIMIT_STRADDLE", BvhWindowCase::LimitStraddle},
             {"ADJ_BASE", BvhWindowCase::Base},
         }}) {
        const auto mutant = compile_air(mode);
        REQUIRE(mutant.code.isam_bindings == 3u && mutant.code.isam_prefix_words[0] == 0u);
        if (inspect_opcodes) {
            const auto op = inspect(mutant.code);
            if (op.isam_v4 || op.isam_v3 || op.isam_v2)
                throw std::runtime_error(std::string("mutant unexpectedly joined: ") + name);
            REQUIRE(op.isam_v1 >= 2u);
        }
    }
    std::cout << "48-byte LinearBVHNode v4 window join, CPU ragged-shape reference, and 7 mutants passed\n";
}

} // namespace

int main(int argc, char** argv)
{
    try {
        if (argc == 2) {
            check_tile(load(argv[1]), {"tile_product", false});
            return 0;
        }
        if (argc == 3 && std::string_view(argv[1]) == "guarded") {
            check_tile(load(argv[2]), {"tile_product_guarded", true});
            return 0;
        }
        if (argc == 3 && (std::string_view(argv[1]) == "gemm" || std::string_view(argv[1]) == "gemm-off")) {
            // gemm-off runs with PIANO_DIRECT_MPS_GEMM=0 in the environment.
            check_gemm(load(argv[2]), std::string_view(argv[1]) == "gemm");
            return 0;
        }
        if (argc == 3 && std::string_view(argv[1]) == "tiers") {
            if (std::getenv("PIANO_TEST_NO_DISASSEMBLY"))
                return 0;
            check_tiers(load(argv[2]));
            return 0;
        }
        if (argc == 3 && (std::string_view(argv[1]) == "fast_corners_like" ||
                          std::string_view(argv[1]) == "hysteresis_like")) {
            check_air(load(argv[2]), {argv[1], {32, 16, 1}, 1});
            return 0;
        }
        if (argc == 3 && std::string_view(argv[1]) == "turns") {
            check_air(load(argv[2]), {"read_turns", {64, 1, 1}, 1});
            check_air(load(argv[2]), {"write_turns", {64, 1, 1}, 0});
            return 0;
        }
        if (argc != 5 && argc != 6)
            return 2;
        const auto spirv = read_spirv(argv[1]);
        Shader logical;
        const char* error = nullptr;
        if (piano_direct_compile(PIANO_GPU_CHIP_ID, 0, spirv.data(), spirv.size(),
                                 "main", &logical.code, &error))
            throw std::runtime_error(error);
        REQUIRE(logical.code.isam_bindings == 3 && logical.code.writes == 4);
        const bool inspect_opcodes = !std::getenv("PIANO_TEST_NO_DISASSEMBLY");
        if (inspect_opcodes) {
            const auto op = inspect(logical.code);
            REQUIRE(op.isam == 2 && op.stg == 1 && !op.ldg && !op.ldib);
        }
        check_pm4(logical.code);
        check_batch(spirv, load(argv[2]));
        check_large_fallback(spirv);
        check_bvh_window_join();
        if (argc == 6) {
            const auto words = read_spirv(argv[5]);
            Shader dynamic;
            if (piano_direct_compile(PIANO_GPU_CHIP_ID, 0, words.data(), words.size(),
                                     "main", &dynamic.code, &error))
                throw std::runtime_error(error);
            REQUIRE(dynamic.code.bindings == 7 && dynamic.code.writes == 4 && !dynamic.code.isam_bindings);
            if (inspect_opcodes) {
                const auto ops = inspect(dynamic.code);
                REQUIRE(ops.ldg == 1 && ops.stg == 1 && !ops.isam && !ops.ldib);
                std::cout << "dynamic scalar SSBO selection uses one global load and one global store\n";
            }
        }

        const auto vector_air = load(argv[2]);
        check_air(vector_air, {"vector_add", {64, 1, 1}, 3});
        check_air(vector_air, {"vector_triad", {64, 1, 1}, 3});
        check_air(load(argv[3]), {"matmul_tiled", {8, 8, 1}, 3});
        const auto gb = load(argv[4]);
        check_air(gb, {"gb_horizon_half", {16, 2, 1}, 0});
        for (const char* entry : {"gb_face_tracking", "gb_feature_matching", "gb_path_tracer"})
            check_read_only_mark(gb, entry, {32, 1, 1});
        for (const auto& [name, mask] : std::initializer_list<std::pair<const char*, uint32_t>>{
                {"background-blur", 0x11}, {"fluid-simulation", 1}, {"photo-filter", 5},
                {"face-tracking", 0}, {"horizon-detection", 1}, {"super-resolution", 1},
                {"video-filter", 1}, {"raw", 1}, {"feature-matching", 0},
                {"particle-physics", 1}}) {
            const auto fixture = gb71::make_fixture(name);
            for (const auto& step : fixture.steps)
                if (!step.buffers.empty())
                    check_air(gb, {step.entry, step.local, mask}, step.shared, step.constants);
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
