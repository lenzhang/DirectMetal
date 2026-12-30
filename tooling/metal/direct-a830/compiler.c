/* SPDX-License-Identifier: MIT */
#include "compiler.h"
#include "gfx/DirectGraphicsCompiler.h"
#include "gfx/DirectGraphicsGlobalNir.h"
#include "gfx/DirectTextureClampNir.h"
#include "rt/ray_query.h"
#include "PianoGpuInputs.h"
#include "service/DirectTarget.h"

#include "compiler/glsl_types.h"
#include "compiler/spirv/nir_spirv.h"
#include "compiler/spirv/spirv.h"
#include "freedreno_dev_info.h"
#include "adreno_common.xml.h"
#include "ir3/ir3_compiler.h"
#include "ir3/ir3_nir.h"
#include "ir3/ir3_shader.h"
#include "nir_builder.h"
#include "tile_shuffle.h"
#include "tile_trips.h"
#include "tile_lanes.h"
#include "gemm_a830.h"
#include "tile_loops.h"
#include "tile_liveness.h"
#include "air_reads.h"
#include "air_adjacent.h"
#include "air_packed.h"
#include "air_streams.h"
#include "air_vectors.h"
#include "dense_copy.h"
#include "ushort.h"
#include "native_half.h"
#include "tile_exchanges.h"
#include "tile_records.h"
#include "tile_votes.h"
#include "tile_halves.h"
#include "tile_barriers.h"
#include "tile_rows.h"
#include "private_unread.h"
#include "tile_induction.h"
#include "storage_extent.h"
#include "private_windows.h"
#include "grid_partition.h"
#include "tile_payload.h"
#include "tile_outputs.h"
#include "tile_remainder.h"
#include "tile_exports.h"
#include "gfx/DirectGraphicsXRNir.h"
#include "util/ralloc.h"

#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum direct_opt_pass_bit {
   PASS_STRAIGHT_EXPORTS = 0,
   PASS_NATIVE_HALF,
   PASS_PRIVATE_VECTORS,
   PASS_TIGHTEN_TILE_BOUNDS,
   PASS_PIPELINE_TILE_READS,
   PASS_TILE_EXCHANGES,
   PASS_TILE_SHUFFLE,
   PASS_INDIRECT_DEREFS,
   PASS_PACK_TILE_PAYLOAD,
   PASS_PROVE_ACTIVE_READS,
   PASS_DROP_INACTIVE_TILES,
   PASS_FORWARD_RECORDS,
   PASS_FACTOR_RECORD_READ,
   PASS_USHORT_ADDRESS,
   PASS_PARTITION_GRID,
   PASS_ROLL_TILE_REMAINDER,
   PASS_COUNT_TILE_VOTES,
   PASS_TILE_VOTES,
   PASS_PRIVATE_WINDOWS,
   PASS_PACK_PRIVATE_ARRAYS,
   PASS_LIFT_AIR_TAPS,
   PASS_REUSE_AIR_COMPONENTS,
   PASS_FACTOR_TAP_OFFSETS,
   PASS_REUSE_PACKED_TAPS,
   PASS_FOLD_CLAMPED_UINT,
   PASS_FOLD_BRANCH_WORD_ZERO,
   PASS_FOLD_LANE_LIMIT,
   PASS_SHARE_TILE_OUTPUTS,
   PASS_FOLD_BUFFER_KIND,
   PASS_AIR_GLOBAL_OFFSET,
   PASS_VECTOR_COPY,
   PASS_FOLD_SATURATED_INF,
   PASS_ADJACENT_WORDS,
   PASS_PREFIX_PROMOTE,
   PASS_KEEP_LOOPS,
   PASS_KEEP_STEPS,
   PASS_KEEP_LANE_MOVES,
   PASS_KEEP_TURNS,
   PASS_SHARE_LANE_MOVES,
   PASS_SETTLE_THREAD_CHECKS,
   PASS_TILE_HALVES,
   PASS_IDLE_BARRIERS,
   PASS_TILE_ROWS,
   PASS_UNREAD_ELEMENTS,
   PASS_STREAMS,
   PASS_ADJACENT_HALVES,
   PASS_BIT_COUNT,
};

/* A second compile of one variant, taken over the first: its dump replaces the first one's. */
#define AGAIN_PASSES (UINT64_C(1) << PASS_KEEP_LOOPS | UINT64_C(1) << PASS_KEEP_STEPS | \
                      UINT64_C(1) << PASS_KEEP_LANE_MOVES | UINT64_C(1) << PASS_KEEP_TURNS)

static const char *const direct_opt_pass_names[PASS_BIT_COUNT] = {
   [PASS_STRAIGHT_EXPORTS] = "straight_exports",
   [PASS_NATIVE_HALF] = "native_half",
   [PASS_PRIVATE_VECTORS] = "private_vectors",
   [PASS_TIGHTEN_TILE_BOUNDS] = "tighten_tile_bounds",
   [PASS_PIPELINE_TILE_READS] = "pipeline_tile_reads",
   [PASS_TILE_EXCHANGES] = "tile_exchanges",
   [PASS_TILE_SHUFFLE] = "tile_shuffle",
   [PASS_INDIRECT_DEREFS] = "indirect_derefs",
   [PASS_PACK_TILE_PAYLOAD] = "pack_tile_payload",
   [PASS_PROVE_ACTIVE_READS] = "prove_active_reads",
   [PASS_DROP_INACTIVE_TILES] = "drop_inactive_tiles",
   [PASS_FORWARD_RECORDS] = "forward_records",
   [PASS_FACTOR_RECORD_READ] = "factor_record_read",
   [PASS_USHORT_ADDRESS] = "ushort_address",
   [PASS_PARTITION_GRID] = "partition_grid",
   [PASS_ROLL_TILE_REMAINDER] = "roll_tile_remainder",
   [PASS_COUNT_TILE_VOTES] = "count_tile_votes",
   [PASS_TILE_VOTES] = "tile_votes",
   [PASS_PRIVATE_WINDOWS] = "private_windows",
   [PASS_PACK_PRIVATE_ARRAYS] = "pack_private_arrays",
   [PASS_LIFT_AIR_TAPS] = "lift_air_taps",
   [PASS_REUSE_AIR_COMPONENTS] = "reuse_air_components",
   [PASS_FACTOR_TAP_OFFSETS] = "factor_tap_offsets",
   [PASS_REUSE_PACKED_TAPS] = "reuse_packed_taps",
   [PASS_FOLD_CLAMPED_UINT] = "fold_clamped_uint",
   [PASS_FOLD_BRANCH_WORD_ZERO] = "fold_branch_word_zero",
   [PASS_FOLD_LANE_LIMIT] = "fold_lane_limit",
   [PASS_SHARE_TILE_OUTPUTS] = "share_tile_outputs",
   [PASS_FOLD_BUFFER_KIND] = "fold_buffer_kind",
   [PASS_AIR_GLOBAL_OFFSET] = "air_global_offset",
   [PASS_VECTOR_COPY] = "vector_copy",
   [PASS_FOLD_SATURATED_INF] = "fold_saturated_inf",
   [PASS_ADJACENT_WORDS] = "adjacent_words",
   [PASS_PREFIX_PROMOTE] = "prefix_promote",
   [PASS_KEEP_LOOPS] = "keep_loops",
   [PASS_KEEP_STEPS] = "keep_steps",
   [PASS_KEEP_LANE_MOVES] = "keep_lane_moves",
   [PASS_KEEP_TURNS] = "keep_turns",
   [PASS_SHARE_LANE_MOVES] = "share_lane_moves",
   [PASS_SETTLE_THREAD_CHECKS] = "settle_thread_checks",
   [PASS_TILE_HALVES] = "tile_halves",
   [PASS_IDLE_BARRIERS] = "idle_barriers",
   [PASS_TILE_ROWS] = "tile_rows",
   [PASS_UNREAD_ELEMENTS] = "unread_elements",
   [PASS_STREAMS] = "streams",
   [PASS_ADJACENT_HALVES] = "adjacent_halves",
};

static const char *
wavesize_option_name(enum ir3_wavesize_option opt)
{
   switch (opt) {
   case IR3_SINGLE_ONLY:
      return "single_only";
   case IR3_SINGLE_OR_DOUBLE:
      return "single_or_double";
   case IR3_DOUBLE_ONLY:
      return "double_only";
   default:
      return "unknown";
   }
}

static const char *
grid_part_name(enum piano_grid_part part)
{
   switch (part) {
   case PIANO_GRID_WHOLE:
      return "whole";
   case PIANO_GRID_PREFIX:
      return "prefix";
   case PIANO_GRID_LAST:
      return "last";
   default:
      return "unknown";
   }
}

static void
sanitize_tsv_field(const char *src, char *dst, size_t cap)
{
   if (!cap)
      return;
   if (!src || !*src) {
      snprintf(dst, cap, "-");
      return;
   }
   size_t out = 0;
   for (const char *p = src; *p && out + 1 < cap; ++p) {
      const unsigned char c = (unsigned char)*p;
      dst[out++] = (c == '\t' || c == '\n' || c == '\r') ? '_' : (char)c;
   }
   dst[out] = '\0';
}

static void
format_pass_list(uint64_t mask, char *dst, size_t cap)
{
   if (!cap)
      return;
   if (!mask) {
      snprintf(dst, cap, "none");
      return;
   }
   size_t pos = 0;
   for (unsigned i = 0; i < PASS_BIT_COUNT; ++i) {
      if (!(mask & (UINT64_C(1) << i)))
         continue;
      const int n = snprintf(dst + pos, cap - pos, "%s%s", pos ? "," : "", direct_opt_pass_names[i]);
      if (n < 0 || (size_t)n >= cap - pos) {
         pos = cap - 1;
         break;
      }
      pos += (size_t)n;
   }
   dst[pos] = '\0';
}

static void
dump_compiled_variant(uint64_t key, const char *entry,
                      const struct ir3_shader_variant *v,
                      const struct ir3_compiler_options *compiler_options,
                      const struct ir3_shader_options *shader_options,
                      const struct fd_dev_info *dev_info,
                      const struct piano_direct_shader *out,
                      const struct piano_direct_air_abi *abi,
                      uint32_t allowed_isam, enum piano_grid_part part,
                      uint64_t pass_mask)
{
   char key_hex[17];
   snprintf(key_hex, sizeof(key_hex), "%016" PRIx64, key);

   char label_buf[256], entry_buf[256], passes_buf[1024];
   const char *label = piano_direct_compile_label();
   const char *raw_label = label && *label ? label : entry;
   sanitize_tsv_field(raw_label, label_buf, sizeof(label_buf));
   sanitize_tsv_field(entry, entry_buf, sizeof(entry_buf));
   format_pass_list(pass_mask, passes_buf, sizeof(passes_buf));

   const struct ir3_const_state *cs = ir3_const_state(v);
   const uint32_t branchstack = ir3_shader_branchstack_hw(v);
   const unsigned full_regs = (unsigned)(v->info.max_reg + 1);
   const unsigned half_regs = (unsigned)(v->info.max_half_reg + 1);
   const unsigned non_nops = v->info.instrs_count >= v->info.nops_count
      ? v->info.instrs_count - v->info.nops_count : 0;

   char *isa_data = NULL;
   size_t isa_size = 0;
   FILE *isa_stream = open_memstream(&isa_data, &isa_size);
   if (isa_stream) {
      fprintf(isa_stream,
              "; direct-isa key=%s label=%s entry=%s local=%ux%ux%u part=%s allowed_isam=0x%x blake3=%s\n",
              key_hex, label_buf, entry_buf,
              v->local_size[0], v->local_size[1], v->local_size[2],
              grid_part_name(part), allowed_isam, v->blake3_str);
      if (v->disasm_info.disasm)
         fputs(v->disasm_info.disasm, isa_stream);
      if (fclose(isa_stream) != 0)
         isa_size = 0;
   }

   char *stats_data = NULL;
   size_t stats_size = 0;
   FILE *stats_stream = open_memstream(&stats_data, &stats_size);
   if (stats_stream) {
      gfx_ir3_compile_rdlock();
      const unsigned shader_debug = ir3_shader_debug;
      gfx_ir3_compile_rdunlock();
      fprintf(stats_stream,
              "key=%s\n"
              "label=%s\n"
              "entry=%s\n"
              "blake3=%s\n"
              "local=%ux%ux%u\n"
              "local_x=%u\n"
              "local_y=%u\n"
              "local_z=%u\n"
              "instrs=%u\n"
              "non_nops=%u\n"
              "nops=%u\n"
              "mov=%u\n"
              "cov=%u\n"
              "sizedwords=%u\n"
              "binary_bytes=%u\n"
              "instrlen=%u\n"
              "instr_cache_units=%u\n"
              "ss=%u\n"
              "sy=%u\n"
              "sstall=%u\n"
              "systall=%u\n"
              "full_regs=%u\n"
              "half_regs=%u\n"
              "max_waves=%d\n"
              "subgroup_size=%u\n"
              "double_threadsize=%u\n"
              "constlen=%u\n"
              "branchstack=%u\n"
              "shared_bytes=%u\n"
              "pvtmem_bytes=%u\n"
              "pvtmem_per_wave=%u\n"
              "loops=%u\n"
              "preamble_instrs=%u\n"
              "early_preamble=%u\n"
              "stp=%u\n"
              "ldp=%u\n"
              "cat0=%u\n"
              "cat1=%u\n"
              "cat2=%u\n"
              "cat3=%u\n"
              "cat4=%u\n"
              "cat5=%u\n"
              "cat6=%u\n"
              "cat7=%u\n"
              "merged_regs=%u\n"
              "linear_dispatch=%u\n"
              "round_robin=%u\n"
              "uses_ray_intersection=%u\n"
              "argument_dwords=%u\n"
              "storage_dwords=%u\n"
              "root_dwords=%u\n"
              "air_data_dwords=%u\n"
              "constant_ubo=%d\n"
              "constant_data_bytes=%u\n"
              "driver_ubo=%d\n"
              "driver_dwords=%u\n"
              "ubo_push_ranges=%u\n"
              "ubo_push_size=%u\n"
              "ir3_api_wavesize=%s\n"
              "ir3_real_wavesize=%s\n"
              "ir3_push_ubo_with_preamble=%u\n"
              "ir3_storage_16bit=%u\n"
              "ir3_storage_8bit=%u\n"
              "ir3_disable_cache=%u\n"
              "ir3_shader_debug=0x%x\n"
              "physical_spirv=%u\n"
              "has_abi=%u\n"
              "grid_part=%s\n"
              "allowed_isam=0x%x\n"
              "bindings=0x%x\n"
              "writes=0x%x\n"
              "isam_bindings=0x%x\n"
              "isam_byte_bindings=0x%x\n"
              "bindless_textures=%u\n"
              "bindless_samplers=%u\n"
              "bindless_images=%u\n"
              "pack_tile_payload=%u\n"
              "fold_tile_exports=%u\n"
              "drain_tile_exports=%u\n"
              "passes=%s\n",
              key_hex, label_buf, entry_buf, v->blake3_str,
              v->local_size[0], v->local_size[1], v->local_size[2],
              v->local_size[0], v->local_size[1], v->local_size[2],
              v->info.instrs_count, non_nops, v->info.nops_count,
              v->info.mov_count, v->info.cov_count, v->info.sizedwords,
              v->info.size, v->instrlen, dev_info->props.instr_cache_size,
              v->info.ss, v->info.sy, v->info.sstall, v->info.systall,
              full_regs, half_regs, v->info.max_waves,
              v->info.subgroup_size, v->info.double_threadsize ? 1u : 0u,
              v->constlen, branchstack, v->shared_size,
              v->pvtmem_size, v->pvtmem_size && v->pvtmem_per_wave ? 1u : 0u,
              v->loops, v->info.preamble_instrs_count,
              v->early_preamble ? 1u : 0u,
              v->info.stp_count, v->info.ldp_count,
              v->info.instrs_per_cat[0], v->info.instrs_per_cat[1],
              v->info.instrs_per_cat[2], v->info.instrs_per_cat[3],
              v->info.instrs_per_cat[4], v->info.instrs_per_cat[5],
              v->info.instrs_per_cat[6], v->info.instrs_per_cat[7],
              v->mergedregs ? 1u : 0u,
              v->cs.force_linear_dispatch ? 1u : 0u,
              v->cs.round_robin_mode ? 1u : 0u,
              v->info.uses_ray_intersection ? 1u : 0u,
              out->argument_dwords, out->storage_dwords, out->root_dwords, out->air_data_dwords,
              cs->consts_ubo.idx, v->constant_data_size,
              cs->driver_params_ubo.idx, cs->driver_params_ubo.size,
              cs->ubo_state.num_enabled, cs->ubo_state.size,
              wavesize_option_name(shader_options->api_wavesize),
              wavesize_option_name(shader_options->real_wavesize),
              compiler_options->push_ubo_with_preamble ? 1u : 0u,
              compiler_options->storage_16bit ? 1u : 0u,
              compiler_options->storage_8bit ? 1u : 0u,
              compiler_options->disable_cache ? 1u : 0u,
              shader_debug,
              out->physical_spirv ? 1u : 0u,
              abi ? 1u : 0u,
              grid_part_name(part),
              allowed_isam,
              out->bindings, out->writes, out->isam_bindings, out->isam_byte_bindings,
              out->bindless_textures ? 1u : 0u,
              out->bindless_samplers ? 1u : 0u,
              out->bindless_images ? 1u : 0u,
              piano_direct_pack_tile_payload_enabled() ? 1u : 0u,
              piano_direct_fold_tile_exports_enabled() ? 1u : 0u,
              out->drain_tile_exports ? 1u : 0u,
              passes_buf);
      if (fclose(stats_stream) != 0)
         stats_size = 0;
   }

   char row_buf[2048];
   const int row_len = snprintf(
      row_buf, sizeof(row_buf),
      "%s\t%s\t%ux%ux%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%d\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%s\t0x%x\t0x%x\t%s\n",
      key_hex, label_buf,
      v->local_size[0], v->local_size[1], v->local_size[2],
      v->info.instrs_count, v->info.nops_count,
      v->info.ss, v->info.sy, v->info.sstall, v->info.systall,
      full_regs, half_regs, v->info.max_waves, v->constlen, branchstack,
      v->shared_size, v->pvtmem_size, v->instrlen, v->info.sizedwords,
      v->info.subgroup_size, v->info.double_threadsize ? 1u : 0u,
      v->info.preamble_instrs_count, v->early_preamble ? 1u : 0u,
      v->cs.force_linear_dispatch ? 1u : 0u,
      grid_part_name(part), allowed_isam, out->isam_bindings, passes_buf);

   if (v->disasm_info.disasm && isa_data && isa_size && stats_data && stats_size && row_len > 0 &&
       (size_t)row_len < sizeof(row_buf))
      piano_target_captured(&(struct piano_target_capture){
         .key = key, .replaces = pass_mask & AGAIN_PASSES,
         .isa = isa_data, .isa_bytes = isa_size, .stats = stats_data, .stats_bytes = stats_size,
         .row = row_buf, .row_bytes = (size_t)row_len});

   free(isa_data);
   free(stats_data);
}

/* The buffer interface every such pipeline presents: the parameter struct
 * and the two operands as translated storage buffers, the result through
 * its root record, no images, and no per-dispatch remainder region. */
static bool
gemm_interface(const struct piano_direct_air_abi *abi)
{
   if (abi->bindings != 0x3c000000u || abi->writes != 0x08000000u || abi->descriptor_count ||
       abi->rt_count || abi->blob_bytes || !abi->storage_bindings[26] || !abi->storage_bindings[28] ||
       !abi->storage_bindings[29])
      return false;
   for (size_t i = 0; i < abi->spec_count; ++i)
      if (abi->specs[i].kind == PIANO_DIRECT_SPEC_REGION && abi->specs[i].value)
         return false;
   return true;
}

struct storage_lowering {
   uint32_t bindings;
   uint32_t declared_bindings;
   uint32_t opaque;
   uint32_t writes;
   uint32_t storage_reads;
   uint32_t narrow_storage;
   uint32_t byte_reads;
   uint32_t ordered_storage;
   uint32_t isam_bindings;
   uint32_t root_offset;
   uint32_t region_offset;
   uint32_t push_word_mask;
   uint32_t zero_push_word_mask;
   uint32_t address_push_mask;
   uint32_t blob_binding;
   uint32_t blob_bytes;
   bool atomic64;
   bool tile_reads;
   struct ir3_driver_ubo arguments;
   struct ir3_driver_ubo air_storage;
   struct ir3_driver_ubo air_roots;
   struct ir3_driver_ubo air_data;
   const struct piano_direct_air_abi *abi;
   bool unsupported;
};

static uint32_t
air_storage_slot(const struct piano_direct_air_abi *abi, uint32_t binding)
{
   if (binding != UINT32_MAX)
      for (uint32_t i = 0; i < PIANO_DIRECT_BINDINGS; ++i)
         if (abi->storage_bindings[i] == binding + 1)
            return i;
   for (size_t i = 0; i < abi->descriptor_count; ++i) {
      const struct piano_direct_descriptor *d = &abi->descriptors[i];
      if (d->flags == PIANO_DIRECT_LOOKUP && d->binding == binding &&
          d->heap_index < PIANO_DIRECT_LOOKUP_COUNT)
         return PIANO_DIRECT_BINDINGS + 1 + d->heap_index;
   }
   return UINT32_MAX;
}

static int
spirv_addressing(const uint32_t *words, size_t count, const char *entry, bool *has_entry)
{
   if (!words || count < 5 || words[0] != SpvMagicNumber)
      return -1;

   const size_t entry_bytes = strlen(entry);
   int addressing = -1;
   for (size_t i = 5; i < count;) {
      unsigned length = words[i] >> 16;
      unsigned op = words[i] & 0xffff;
      if (!length || length > count - i)
         return -1;
      if (op == SpvOpMemoryModel) {
         if (length != 3 || addressing != -1 ||
             (words[i + 1] != SpvAddressingModelLogical &&
              words[i + 1] != SpvAddressingModelPhysicalStorageBuffer64))
            return -1;
         addressing = words[i + 1];
      }
      if (op == SpvOpEntryPoint && length >= 4 && words[i + 1] == SpvExecutionModelGLCompute) {
         const char *name = (const char *)&words[i + 3];
         const char *end = memchr(name, '\0', (length - 3) * sizeof(uint32_t));
         if (!end)
            return -1;
         *has_entry |= (size_t)(end - name) == entry_bytes && !memcmp(name, entry, entry_bytes);
      }
      i += length;
   }
   return addressing;
}

/* VTN calls these three intrinsics "Vulkan" because of the SPIR-V
 * environment, but their values are just NIR SSA. Replace set-0 scalar SSBO
 * bindings with a compile-time slot, followed by a zero byte offset. */
static bool
lower_resource(nir_builder *b, nir_intrinsic_instr *intr, void *state)
{
   struct storage_lowering *lowering = state;
   switch (intr->intrinsic) {
   case nir_intrinsic_vulkan_resource_index: {
      uint32_t binding = nir_intrinsic_binding(intr);
      nir_scalar index = nir_scalar_resolved(intr->src[0].ssa, 0);
      if (lowering->blob_bytes && binding == lowering->blob_binding)
         binding = PIANO_DIRECT_BINDINGS;
      else if (lowering->abi)
         binding = air_storage_slot(lowering->abi, binding);
      if (nir_intrinsic_desc_type(intr) != nir_descriptor_type_storage_buffer ||
          nir_intrinsic_desc_set(intr) != 0 ||
          binding > PIANO_DIRECT_BINDINGS + (lowering->abi ? PIANO_DIRECT_LOOKUP_COUNT : 0) ||
          !nir_scalar_is_const(index) || nir_scalar_as_uint(index) != 0) {
         lowering->unsupported = true;
         return false;
      }
      b->cursor = nir_before_instr(&intr->instr);
      if (binding < PIANO_DIRECT_BINDINGS)
         lowering->declared_bindings |= 1u << binding;
      nir_def_replace(&intr->def, nir_imm_ivec3(b, binding, 0, 0));
      return true;
   }
   case nir_intrinsic_load_vulkan_descriptor:
      nir_def_replace(&intr->def, intr->src[0].ssa);
      return true;
   case nir_intrinsic_vulkan_resource_reindex:
      lowering->unsupported = true;
      return false;
   default:
      return false;
   }
}

static bool
collect_storage_access(nir_builder *b, nir_intrinsic_instr *intr, void *state)
{
   struct storage_lowering *lowering = state;
   const bool store = intr->intrinsic == nir_intrinsic_store_ssbo;
   const bool load = intr->intrinsic == nir_intrinsic_load_ssbo;
   /* Holding address alternatives live increases pressure on atomic
    * reductions. Limit the scheduling change to shared-only barriers. */
   if (intr->intrinsic == nir_intrinsic_deref_atomic ||
       intr->intrinsic == nir_intrinsic_deref_atomic_swap ||
       (intr->intrinsic == nir_intrinsic_barrier &&
        (nir_intrinsic_memory_modes(intr) & ~nir_var_mem_shared)))
      lowering->tile_reads = false;
   if (!load && !store && intr->intrinsic != nir_intrinsic_ssbo_atomic &&
       intr->intrinsic != nir_intrinsic_ssbo_atomic_swap)
      return false;

   nir_scalar index = nir_scalar_resolved(intr->src[store ? 1 : 0].ssa, 0);
   if (!nir_scalar_is_const(index)) {
      if (!load)
         lowering->writes |= lowering->declared_bindings;
      return false;
   }
   const uint64_t slot = nir_scalar_as_uint(index);
   if (slot >= PIANO_DIRECT_BINDINGS)
      return false;
   const uint32_t bit = 1u << slot;
   const unsigned bits = store ? intr->src[0].ssa->bit_size : intr->def.bit_size;
   if ((load || store) && (bits == 8 || bits == 16))
      lowering->narrow_storage |= bit;
   if (load) {
      lowering->storage_reads |= bit;
      if (bits == 8 && intr->def.num_components == 1)
         lowering->byte_reads |= bit;
      else if (bits != 32 && bits != 16)
         lowering->ordered_storage |= bit;
      if (nir_intrinsic_access(intr) & (ACCESS_COHERENT | ACCESS_VOLATILE))
         lowering->ordered_storage |= bit;
   } else {
      lowering->writes |= bit;
   }
   return false;
}

/* The translator measures every view with OpArrayLength(words) * 4.
 * Its Vulkan binder pads descriptors, but Direct binds exact byte ranges.
 * Recover the last partial word for slots with narrow accesses before
 * folding the AIR guards. Leave logical SPIR-V array lengths alone. */
static bool
air_narrow_bytes(nir_builder *b, nir_alu_instr *alu, void *state)
{
   if (alu->op != nir_op_ishl || alu->def.num_components != 1 || alu->def.bit_size != 32 ||
       !air_literal(tile_operand(&alu->def, nir_op_ishl, 1), 2))
      return false;
   nir_def *words = tile_operand(&alu->def, nir_op_ishl, 0);
   nir_def *remaining = tile_operand(words, nir_op_ushr, 0);
   nir_def *size = tile_operand(remaining, nir_op_usub_sat, 0);
   if (!air_literal(tile_operand(words, nir_op_ushr, 1), 2) ||
       !air_literal(tile_operand(remaining, nir_op_usub_sat, 1), 0) ||
       !size || !nir_def_is_intrinsic(size))
      return false;
   nir_intrinsic_instr *query = nir_def_as_intrinsic(size);
   uint32_t slot;
   const struct storage_lowering *lowering = state;
   if (query->intrinsic != nir_intrinsic_get_ssbo_size || !air_record(query, &slot) ||
       slot >= PIANO_DIRECT_BINDINGS || !(lowering->narrow_storage & (1u << slot)))
      return false;
   nir_def_replace(&alu->def, size);
   return true;
}

/* AIR selects (fits ? byte_offset : 0) before converting to an element
 * index. If the true arm fits this exact binding, only the first element
 * must still be checked. The halfword shift cannot increase the offset. */
static bool
air_clamped_narrow(nir_def *index, unsigned binding, unsigned shift, unsigned width)
{
   if (index->bit_size != 32 || index->num_components != 1 || shift > 1 || width != (1u << shift))
      return false;
   nir_def *safe = air_word_index(index);
   if (shift) {
      if (!air_literal(tile_operand(safe, nir_op_ushr, 1), 1))
         return false;
      safe = tile_operand(safe, nir_op_ushr, 0);
   }
   nir_def *guard = tile_operand(safe, nir_op_bcsel, 0);
   nir_def *offset = tile_operand(safe, nir_op_bcsel, 1);
   nir_def *enough = tile_operand(guard, nir_op_iand, 0);
   nir_def *fits = tile_operand(guard, nir_op_iand, 1);
   nir_def *last = tile_operand(fits, nir_op_uge, 0);
   nir_def *size = tile_operand(last, nir_op_iadd, 0);
   nir_op op = width == 1 ? nir_op_ine : nir_op_uge;
   if (!offset || !air_literal(tile_operand(safe, nir_op_bcsel, 2), 0) ||
       tile_operand(fits, nir_op_uge, 1) != offset ||
       !air_literal(tile_operand(last, nir_op_iadd, 1), 0u - width) ||
       !size || !nir_def_is_intrinsic(size) || tile_operand(enough, op, 0) != size ||
       !air_literal(tile_operand(enough, op, 1), width == 1 ? 0 : width))
      return false;
   nir_intrinsic_instr *query = nir_def_as_intrinsic(size);
   uint32_t slot;
   return query->intrinsic == nir_intrinsic_get_ssbo_size && air_record(query, &slot) && slot == binding;
}

/* One vec4 in the CS argument UBO per binding: { IOVA.lo, IOVA.hi, bytes, 0 }.
 * Check the entire access before adding the offset to the 64-bit base. In
 * particular, offset + width - 1 is not safe as a 32-bit bounds check. */
static bool
lower_storage(nir_builder *b, nir_intrinsic_instr *intr, void *state)
{
   struct storage_lowering *lowering = state;
   const bool store = intr->intrinsic == nir_intrinsic_store_ssbo;
   const bool size_query = intr->intrinsic == nir_intrinsic_get_ssbo_size;
   const bool swap = intr->intrinsic == nir_intrinsic_ssbo_atomic_swap;
   const bool atomic = swap || intr->intrinsic == nir_intrinsic_ssbo_atomic;
   if (!store && !size_query && !atomic && intr->intrinsic != nir_intrinsic_load_ssbo)
      return false;

   nir_atomic_op op = atomic ? nir_intrinsic_atomic_op(intr) : nir_atomic_op_iadd;
   if (atomic) {
      const unsigned bits = intr->def.bit_size;
      const bool valid_op = op == nir_atomic_op_iadd || op == nir_atomic_op_imin ||
                            op == nir_atomic_op_umin || op == nir_atomic_op_imax ||
                            op == nir_atomic_op_umax || op == nir_atomic_op_iand ||
                            op == nir_atomic_op_ior || op == nir_atomic_op_ixor ||
                            op == nir_atomic_op_xchg || op == nir_atomic_op_cmpxchg;
      if (!valid_op || (bits != 32 && (bits != 64 || !lowering->atomic64 ||
                                      op == nir_atomic_op_imin || op == nir_atomic_op_imax))) {
         lowering->unsupported = true;
         return false;
      }
   }

   nir_scalar index = nir_scalar_resolved(intr->src[store ? 1 : 0].ssa, 0);
   const bool dynamic = !nir_scalar_is_const(index);
   const uint64_t binding = dynamic ? 0 : nir_scalar_as_uint(index);
   if (binding > PIANO_DIRECT_BINDINGS + (lowering->abi ? PIANO_DIRECT_LOOKUP_COUNT : 0) ||
       (dynamic && (lowering->abi || !lowering->declared_bindings))) {
      lowering->unsupported = true;
      return false;
   }

   /* Both the constant blob and ID lookups are immutable internal SSBOs.
    * They never consume a Metal slot or participate in its 31-bit masks. */
   const bool lookup = binding > PIANO_DIRECT_BINDINGS;
   const bool blob = binding >= PIANO_DIRECT_BINDINGS;
   if (blob && ((!lookup && !lowering->blob_bytes) || store || atomic)) {
      lowering->unsupported = true;
      return false;
   }
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *base_words, *size;
   if (dynamic) {
      /* A logical pointer can select among the scalar SSBO declarations.
       * Clip the UBO lookup itself before applying the normal bounds check. */
      const uint32_t mask = lowering->declared_bindings;
      const unsigned slots = util_last_bit(mask);
      lowering->bindings |= mask;
      lowering->opaque |= mask;
      nir_def *slot = nir_channel(b, intr->src[store ? 1 : 0].ssa, 0);
      nir_def *clipped = nir_umin_imm(b, slot, slots - 1);
      nir_def *declared = nir_iand_imm(b, nir_ushr(b, nir_imm_int(b, mask), clipped), 1);
      nir_def *valid = nir_iand(b, nir_ieq(b, slot, clipped), nir_ine_imm(b, declared, 0));
      nir_def *record = ir3_load_driver_ubo_indirect(b, 4, &lowering->arguments, 0, clipped, slots);
      base_words = nir_trim_vector(b, record, 2);
      size = nir_bcsel(b, valid, nir_channel(b, record, 2), nir_imm_int(b, 0));
   } else if (lookup) {
      unsigned row = binding - PIANO_DIRECT_BINDINGS - 1;
      nir_def *record = ir3_load_driver_ubo(b, 4, &lowering->air_data,
                                            PIANO_DIRECT_LOOKUP_DWORD + 4 * row);
      base_words = nir_trim_vector(b, record, 2);
      size = nir_channel(b, record, 2);
   } else if (blob) {
      base_words = ir3_load_driver_ubo(b, 2, &lowering->air_data, PIANO_DIRECT_AIR_BLOB_DWORD);
      size = nir_imm_int(b, lowering->blob_bytes);
   } else {
      lowering->bindings |= 1u << binding;
      if (store || atomic)
         lowering->writes |= 1u << binding;
      struct ir3_driver_ubo *records = lowering->abi ? &lowering->air_storage : &lowering->arguments;
      nir_def *record = ir3_load_driver_ubo(b, 4, records, binding * 4);
      base_words = nir_trim_vector(b, record, 2);
      size = nir_channel(b, record, 2);
   }
   if (size_query) {
      nir_def_replace(&intr->def, size);
      return true;
   }

   nir_def *value = store ? intr->src[0].ssa : &intr->def;
   unsigned width = value->num_components * MAX2(value->bit_size, 8) / 8;
   nir_def *offset = intr->src[store ? 2 : 1].ssa;
   unsigned shift = nir_intrinsic_offset_shift(intr);
   if (!dynamic && !blob && atomic)
      lowering->opaque |= 1u << binding;
   const bool cached = !blob && !dynamic && (lowering->isam_bindings & (1u << binding));
   const bool byte_load = !store && !atomic && width == 1 && value->bit_size == 8;
   const bool clamped = lowering->abi && !blob && !dynamic && !atomic && width <= 2 &&
                        air_clamped_narrow(offset, binding, shift, width);
   const bool checked = cached && lowering->abi && !store && !atomic &&
                        (clamped || (shift == 2 && value->bit_size == 32 && value->num_components == 1 &&
                                     !nir_intrinsic_access(intr) && air_checked_word(offset, binding)));
   nir_def *in_bounds;
   if (clamped) {
      offset = nir_ishl_imm(b, offset, shift);
      in_bounds = nir_uge_imm(b, size, width);
   } else {
      nir_def *offset_fits = nir_ule_imm(b, offset, UINT32_MAX >> shift);
      offset = nir_ishl_imm(b, offset, shift);
      in_bounds = nir_iand(b, nir_uge_imm(b, size, width),
                           nir_uge(b, nir_iadd_imm(b, size, -(int)width), offset));
      in_bounds = nir_iand(b, in_bounds, offset_fits);
   }
   /* A masked AIR vector may already carry the exact whole-span
    * check. Use its true address only behind that guard. On failure
    * the sole consumer discards the entire load, including word zero. */
   if (lowering->abi && !blob && !dynamic && !store && !atomic && shift == 2 &&
       value->bit_size == 32 && value->num_components > 1 && !nir_intrinsic_access(intr) &&
       !((lowering->ordered_storage | lowering->writes) & (1u << binding))) {
      nir_def *guard = air_result_guard(value);
      nir_def *covered = air_guarded_offset(b, air_word_index(intr->src[1].ssa), guard, binding, width);
      if (covered) {
         in_bounds = guard;
         offset = covered;
      }
   }
   nir_def *base = nir_pack_64_2x32(b, base_words);
   if (atomic) {
      nir_def *low_address = nir_iadd(b, nir_channel(b, base_words, 0), offset);
      nir_def *aligned = nir_ieq_imm(b, nir_iand_imm(b, low_address, width - 1), 0);
      in_bounds = nir_iand(b, in_bounds, aligned);
   }
   /* Read-only scalar accesses can select a safe address before loading.
    * ISAM dispatches provide a complete first word. For a streaming alias
    * fallback even byte zero of the view may be missing or concurrently
    * written. Use the immutable null record at the start of the physical
    * root table instead. Keep the full width, shift and result checks. */
   const bool narrow_select = (byte_load || lowering->tile_reads || (lowering->abi && cached && width == 2)) &&
                              !store && !atomic && !blob && !dynamic &&
                              value->num_components == 1 && (byte_load || width == 2 || width == 4) &&
                              nir_intrinsic_align_mul(intr) <= 4 && !nir_intrinsic_align_offset(intr) &&
                              !((lowering->ordered_storage | lowering->writes) & (1u << binding)) &&
                              (cached || (lowering->abi && (byte_load || lowering->air_roots.size)));
   /* A vector through a descriptor stays inside the descriptor whatever its
    * offset is (Turnip relies on the same for robust storage buffers), so it
    * needs no branch either: the check only picks the result. A branch per
    * load ends the block the scheduler works in, and every load of an
    * unrolled loop then waits for the one before it. */
   const bool vector_select = lowering->abi && cached && !store && !atomic &&
                              value->bit_size == 32 && value->num_components > 1;
   const bool select = narrow_select || vector_select;
   if (!checked && !select)
      nir_push_if(b, in_bounds);
   else if (!checked && cached)
      offset = nir_bcsel(b, in_bounds, offset, nir_imm_int(b, 0));
   nir_def *offset64 = nir_u2u64(b, offset);
   nir_def *address = nir_iadd(b, base, offset64);
   if (select && !cached) {
      nir_def *root = ir3_load_driver_ubo(b, 2, &lowering->arguments, 0);
      nir_def *null_address = nir_pack_64_2x32(b, root);
      if (byte_load && clamped) {
         /* An empty view also clamps its offset to zero. Select the base
          * once per binding and let all spans share that address check. */
         base = nir_bcsel(b, in_bounds, base, null_address);
         address = nir_iadd(b, base, offset64);
      } else {
         address = nir_bcsel(b, in_bounds, address, null_address);
      }
   }
   nir_def *loaded = NULL;
   if (store) {
      nir_store_global(b, value, address,
                       .align_mul = nir_intrinsic_align_mul(intr),
                       .align_offset = nir_intrinsic_align_offset(intr),
                       .write_mask = nir_intrinsic_write_mask(intr),
                       .access = nir_intrinsic_access(intr));
   } else {
      nir_def *load;
      if (swap)
         load = nir_global_atomic_swap(b, value->bit_size, address, intr->src[2].ssa,
                                       intr->src[3].ssa, .atomic_op = op);
      else if (atomic)
         load = nir_global_atomic(b, value->bit_size, address, intr->src[2].ssa,
                                  .atomic_op = op);
      else if (cached) {
         const unsigned slot = util_bitcount(lowering->isam_bindings & ((1u << binding) - 1));
         nir_def *desc = nir_bindless_resource_ir3(b, 32, nir_imm_int(b, slot),
                                                  .desc_set = PIANO_DIRECT_STORAGE_SET);
         if (byte_load) {
            /* Dispatch proved the exact view consists of complete words. */
            nir_def *word = nir_load_ssbo(b, 1, 32, desc, nir_iand_imm(b, offset, ~3u),
                                         .align_mul = 4,
                                         .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
            nir_def *shift = nir_ishl_imm(b, nir_iand_imm(b, offset, 3), 3);
            load = nir_u2u8(b, nir_iand_imm(b, nir_ushr(b, word, shift), 255));
         } else {
            load = nir_load_ssbo(b, value->num_components, value->bit_size, desc, offset,
                                 .align_mul = nir_intrinsic_align_mul(intr),
                                 .align_offset = nir_intrinsic_align_offset(intr),
                                 .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
         }
      } else
         load = nir_load_global(b, value->num_components, value->bit_size, address,
                                .align_mul = nir_intrinsic_align_mul(intr),
                                .align_offset = nir_intrinsic_align_offset(intr),
                                .access = (nir_intrinsic_access(intr) & ~ACCESS_CAN_SPECULATE) |
                                          (blob ? ACCESS_CAN_REORDER : 0));
      if (checked) {
         loaded = load;
      } else if (select) {
         loaded = nir_bcsel(b, in_bounds, load, nir_imm_zero(b, 1, value->bit_size));
      } else {
         nir_push_else(b, NULL);
         loaded = nir_imm_zero(b, value->num_components, value->bit_size);
         nir_pop_if(b, NULL);
         loaded = nir_if_phi(b, load, loaded);
      }
   }
   if (store)
      nir_pop_if(b, NULL);
   if (loaded)
      nir_def_replace(&intr->def, loaded);
   else
      nir_instr_remove(&intr->instr);
   return true;
}

/* Keep get_ssbo_size visible until all accesses have matched their
 * AIR guards. Process only the original size queries on the second pass. */
static bool
lower_storage_access(nir_builder *b, nir_intrinsic_instr *intr, void *state)
{
   return intr->intrinsic != nir_intrinsic_get_ssbo_size && lower_storage(b, intr, state);
}

static bool
lower_storage_size(nir_builder *b, nir_intrinsic_instr *intr, void *state)
{
   return intr->intrinsic == nir_intrinsic_get_ssbo_size && lower_storage(b, intr, state);
}

static bool
mark_reorderable_global_load(nir_builder *b, nir_intrinsic_instr *intr, void *unused)
{
   if (intr->intrinsic != nir_intrinsic_load_global &&
       intr->intrinsic != nir_intrinsic_load_global_offset)
      return false;

   const enum gl_access_qualifier access = nir_intrinsic_access(intr);
   const unsigned immutable = ACCESS_NON_WRITEABLE | ACCESS_RESTRICT;
   if ((access & immutable) != immutable ||
       (access & (ACCESS_COHERENT | ACCESS_VOLATILE | ACCESS_CAN_REORDER)))
      return false;

   nir_intrinsic_set_access(intr, access | ACCESS_CAN_REORDER);
   return true;
}

static bool
check_global_atomic(nir_builder *b, nir_intrinsic_instr *intr, void *state)
{
   struct storage_lowering *lowering = state;
   if (intr->intrinsic != nir_intrinsic_global_atomic &&
       intr->intrinsic != nir_intrinsic_global_atomic_swap)
      return false;

   switch (nir_intrinsic_atomic_op(intr)) {
   case nir_atomic_op_imin:
   case nir_atomic_op_imax:
      lowering->unsupported |= intr->def.bit_size != 32;
      break;
   case nir_atomic_op_iadd:
   case nir_atomic_op_umin:
   case nir_atomic_op_umax:
   case nir_atomic_op_iand:
   case nir_atomic_op_ior:
   case nir_atomic_op_ixor:
   case nir_atomic_op_xchg:
   case nir_atomic_op_cmpxchg:
      lowering->unsupported |= intr->def.bit_size != 32 &&
                               (intr->def.bit_size != 64 || !lowering->atomic64);
      break;
   default:
      lowering->unsupported = true;
   }
   return false;
}

static void
shared_type_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   *align = glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   *size = *align * glsl_get_vector_elements(type);
}

static bool
lower_static_root_load(nir_builder *b, nir_intrinsic_instr *intr, void *state)
{
   struct storage_lowering *lowering = state;
   if ((intr->intrinsic != nir_intrinsic_load_global &&
        intr->intrinsic != nir_intrinsic_load_global_offset) ||
       (nir_intrinsic_access(intr) & (ACCESS_VOLATILE | ACCESS_COHERENT)) ||
       intr->def.bit_size != 64 || intr->def.num_components != 1)
      return false;

   uint64_t offset = 0;
   if (intr->intrinsic == nir_intrinsic_load_global_offset) {
      if (!nir_src_is_const(intr->src[1]))
         return false;
      offset = nir_src_as_uint(intr->src[1]) << nir_intrinsic_offset_shift(intr);
   }
   nir_def *base = intr->src[0].ssa;
   while (nir_def_is_alu(base)) {
      nir_alu_instr *add = nir_def_as_alu(base);
      if (add->op != nir_op_iadd)
         return false;
      const unsigned constant = nir_src_is_const(add->src[0].src) ? 0 : 1;
      if (!nir_src_is_const(add->src[constant].src))
         return false;
      offset += nir_src_as_uint(add->src[constant].src);
      base = add->src[1 - constant].src.ssa;
   }
   if (!nir_def_is_intrinsic(base))
      return false;
   nir_intrinsic_instr *push = nir_def_as_intrinsic(base);
   if (push->intrinsic != nir_intrinsic_load_push_constant ||
       !nir_src_is_const(push->src[0]) ||
       nir_src_as_uint(push->src[0]) + nir_intrinsic_base(push) != lowering->root_offset ||
       offset % 8 || offset >= (PIANO_ROOT_FIRST_SLOT + PIANO_DIRECT_BINDINGS) * PIANO_ROOT_ENTRY_BYTES)
      return false;

   /* The existing root table also backs a UBO for statically addressed
    * fields. Avoid streaming reads of these uniform values on every lane.
    * Dynamic pointer lookup continues to use the physical table address. */
   b->cursor = nir_before_instr(&intr->instr);
   unsigned entry = offset / PIANO_ROOT_ENTRY_BYTES;
   if (entry >= PIANO_ROOT_FIRST_SLOT)
      lowering->opaque |= 1u << (entry - PIANO_ROOT_FIRST_SLOT);
   nir_def *words = ir3_load_driver_ubo(b, 2, &lowering->air_roots, offset / 4);
   nir_def_replace(&intr->def, nir_pack_64_2x32(b, words));
   return true;
}

struct buffer_kind_fold {
   bool narrow;
   uint32_t bind_offsets;
};

/* pack_roots writes zero to the kind field of every ordinary buffer but
 * those of bind_offsets, whose bytes past a word it holds. The validated
 * per-slot length also has zero high bits. Only direct slots qualify,
 * never the merged resident ranges following them. */
static bool
fold_buffer_kind(nir_builder *b, nir_intrinsic_instr *intr, void *state)
{
   const struct buffer_kind_fold *fold = state;
   uint32_t byte;
   if (intr->intrinsic != nir_intrinsic_load_ubo || intr->def.bit_size != 32 ||
       !air_literal(intr->src[0].ssa, PIANO_DIRECT_AIR_ROOT_UBO) ||
       !tile_literal(intr->src[1].ssa, &byte) || byte % 4)
      return false;
   nir_def *value = &intr->def;
   b->cursor = nir_after_instr(&intr->instr);
   for (unsigned i = 0; i < intr->def.num_components; ++i) {
      unsigned field = byte + i * 4;
      unsigned slot = field / PIANO_ROOT_ENTRY_BYTES - PIANO_ROOT_FIRST_SLOT;
      unsigned at = field % PIANO_ROOT_ENTRY_BYTES;
      if (slot < PIANO_DIRECT_BINDINGS && at >= (fold->narrow ? 20 : 24) &&
          (at != 24 || !(fold->bind_offsets & (1u << slot))))
         value = nir_vector_insert_imm(b, value, nir_imm_int(b, 0), i);
   }
   if (value == &intr->def)
      return false;
   nir_def_rewrite_uses_after(&intr->def, value);
   return true;
}

static bool
lower_air_push(nir_builder *b, nir_intrinsic_instr *intr, void *state)
{
   if (intr->intrinsic != nir_intrinsic_load_push_constant)
      return false;

   struct storage_lowering *lowering = state;
   nir_scalar offset = nir_scalar_resolved(intr->src[0].ssa, 0);
   if (!nir_scalar_is_const(offset)) {
      lowering->unsupported = true;
      return false;
   }

   const uint64_t byte = nir_scalar_as_uint(offset) + nir_intrinsic_base(intr);
   b->cursor = nir_before_instr(&intr->instr);
   if (byte == lowering->root_offset && intr->def.num_components == 1 &&
       intr->def.bit_size == 64) {
      /* The dynamic resident table can resolve addresses in any slot. */
      lowering->opaque = UINT32_MAX;
      nir_def *words = ir3_load_driver_ubo(b, 2, &lowering->arguments, 0);
      nir_def_replace(&intr->def, nir_pack_64_2x32(b, words));
      return true;
   }
   const unsigned components = intr->def.num_components;
   if (intr->def.bit_size == 64 && components == 1 && !(byte % 8) &&
       byte < PIANO_DIRECT_AIR_PUSH_BYTES && (lowering->address_push_mask & (1u << (byte / 4)))) {
      nir_def *words = ir3_load_driver_ubo(b, 2, &lowering->air_data, byte / 4);
      nir_def_replace(&intr->def, nir_pack_64_2x32(b, words));
      return true;
   }
   if (intr->def.bit_size == 32 && !(byte % 4) &&
       byte + 4 * components <= PIANO_DIRECT_AIR_PUSH_BYTES) {
      const uint32_t words = ((1u << components) - 1) << (byte / 4);
      if (!(words & ~lowering->zero_push_word_mask)) {
         nir_def_replace(&intr->def, nir_imm_zero(b, components, 32));
         return true;
      }
      if (!(words & ~lowering->push_word_mask)) {
         nir_def_replace(&intr->def, ir3_load_driver_ubo(b, components, &lowering->air_data, byte / 4));
         return true;
      }
   }
   lowering->unsupported = true;
   return false;
}

static const struct piano_direct_descriptor *
find_descriptor(const struct piano_direct_air_abi *abi, const nir_variable *var)
{
   if (!abi || !var || var->data.descriptor_set > 1)
      return NULL;
   for (size_t i = 0; i < abi->descriptor_count; ++i)
      if (abi->descriptors[i].binding == var->data.binding &&
          !(abi->descriptors[i].flags & PIANO_DIRECT_LOOKUP) &&
          !!(abi->descriptors[i].flags & PIANO_DIRECT_TEX_HEAP) == var->data.descriptor_set)
         return &abi->descriptors[i];
   return NULL;
}

struct texture_lowering {
   const struct piano_direct_air_abi *abi;
   struct ir3_driver_ubo *air_data;
   bool unsupported;
};

/* The descriptors one heap element takes: each heap class, and a twinned sampler's twin. */
static unsigned
heap_stride(const struct piano_direct_air_abi *abi)
{
   unsigned stride = 0;
   for (size_t i = 0; i < abi->descriptor_count; ++i)
      if (abi->descriptors[i].flags & PIANO_DIRECT_TEX_HEAP)
         stride += 1 + !!(abi->descriptors[i].flags & PIANO_DIRECT_TEX_LINEAR_TWIN);
   return stride;
}

/* Set 0 starts with scalar bindings. Set 1 is interleaved by class so
 * dynamic element indices need only a multiply-add, with no per-pipeline
 * maximum allocation and no conflict with the typed buffer set. */
static nir_def *
descriptor_index(nir_builder *b, const struct piano_direct_air_abi *abi,
                 const struct piano_direct_descriptor *desc, nir_deref_instr *deref,
                 unsigned extra)
{
   nir_def *base = nir_imm_int(b, desc->heap_index + extra);
   if (!(desc->flags & PIANO_DIRECT_TEX_HEAP))
      return base;
   return nir_iadd(b, base, nir_imul_imm(b, nir_u2u32(b, deref->arr.index.ssa), heap_stride(abi)));
}

/* The dispatch's view-class row holds two equally sized sets: linear-view bits, then ASTC LDR/sRGB
 * sampled-result clamp bits. An out-of-range heap index reads the last word, never past the row. */
static nir_def *
view_class_bit(nir_builder *b, struct texture_lowering *lowering, nir_def *texture, bool clamp)
{
   nir_def *record = ir3_load_driver_ubo(b, 4, lowering->air_data, PIANO_DIRECT_LINEAR_VIEWS_DWORD);
   nir_def *words = nir_ushr_imm(b, nir_channel(b, record, 2), 3);
   nir_def *last = nir_iadd_imm(b, words, -1);
   nir_def *word = nir_umin(b, nir_ushr_imm(b, texture, 5), last);
   if (clamp)
      word = nir_iadd(b, word, words);
   nir_def *address = nir_iadd(b, nir_pack_64_2x32(b, nir_trim_vector(b, record, 2)),
                               nir_u2u64(b, nir_ishl_imm(b, word, 2)));
   nir_def *bits = nir_load_global(b, 1, 32, address, .align_mul = 4,
                                   .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
   return nir_iand_imm(b, nir_ushr(b, bits, nir_iand_imm(b, texture, 31)), 1);
}

static const struct piano_direct_descriptor *
image_binding(const struct piano_direct_air_abi *abi, nir_deref_instr *deref)
{
   if (!deref)
      return NULL;
   bool array = deref->deref_type == nir_deref_type_array;
   nir_deref_instr *root = array ? nir_deref_instr_parent(deref) : deref;
   if (!root || root->deref_type != nir_deref_type_var)
      return NULL;
   const struct piano_direct_descriptor *desc = find_descriptor(abi, root->var);
   return desc && array == !!(desc->flags & PIANO_DIRECT_TEX_HEAP) ? desc : NULL;
}

static enum gfx_xr_class
descriptor_xr(const struct piano_direct_descriptor *desc)
{
   const bool srgb = desc->flags & PIANO_DIRECT_TEX_XR_SRGB;
   if (desc->flags & PIANO_DIRECT_TEX_BGR_XR)
      return srgb ? GFX_XR_BGR_SRGB : GFX_XR_BGR;
   if (desc->flags & PIANO_DIRECT_TEX_BGRA_XR)
      return srgb ? GFX_XR_BGRA_SRGB : GFX_XR_BGRA;
   return GFX_XR_NONE;
}

/* `texture` carries the texture's slot from its source to the sampler's: a twinned sampler
 * (PIANO_DIRECT_TEX_LINEAR_TWIN) takes its linear twin where that view is not a cubic one. */
static const struct piano_direct_descriptor *
lower_texture_src(nir_builder *b, nir_tex_instr *tex, nir_tex_src_type kind,
                  struct texture_lowering *lowering, nir_def **texture)
{
   const int index = nir_tex_instr_src_index(tex, kind);
   if (index < 0)
      return NULL;

   nir_deref_instr *deref = nir_src_as_deref(tex->src[index].src);
   const bool sampler = kind == nir_tex_src_sampler_deref;
   const unsigned flag = sampler ? PIANO_DIRECT_TEX_SAMPLER : PIANO_DIRECT_TEX_SAMPLED;
   const struct piano_direct_descriptor *desc = image_binding(lowering->abi, deref);
   if (!desc || !(desc->flags & flag)) {
      lowering->unsupported = true;
      return NULL;
   }
   nir_def *slot = descriptor_index(b, lowering->abi, desc, deref,
                                    sampler && (desc->flags & PIANO_DIRECT_TEX_SAMPLED));
   if (!sampler)
      *texture = slot;
   else if ((desc->flags & PIANO_DIRECT_TEX_LINEAR_TWIN) && *texture)
      slot = nir_iadd(b, slot, view_class_bit(b, lowering, *texture, false));
   nir_def *handle = nir_bindless_resource_ir3(b, 32, slot, .desc_set = 0);
   nir_src_rewrite(&tex->src[index].src, handle);
   tex->src[index].src_type = sampler ? nir_tex_src_sampler_handle : nir_tex_src_texture_handle;
   return desc;
}

static bool
lower_textures(nir_builder *b, nir_instr *instr, void *state)
{
   struct texture_lowering *lowering = state;
   b->cursor = nir_before_instr(instr);
   if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      nir_def *texture = NULL;
      const struct piano_direct_descriptor *sampled =
         lower_texture_src(b, tex, nir_tex_src_texture_deref, lowering, &texture);
      const bool sampler = lower_texture_src(b, tex, nir_tex_src_sampler_deref, lowering, &texture);
      lowering->unsupported |= !sampled;
      if (texture)
         gfx_clamp_unorm_texture(b, tex, view_class_bit(b, lowering, texture, true));
      if (sampled && descriptor_xr(sampled) != GFX_XR_NONE)
         gfx_decode_xr_texture(b, tex, descriptor_xr(sampled));
      return sampled || sampler;
   }
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   bool writes = intr->intrinsic == nir_intrinsic_image_deref_store;
   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_sparse_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
      break;
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
      writes = true;
      break;
   default:
      return false;
   }
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   const bool array = deref && deref->deref_type == nir_deref_type_array;
   nir_deref_instr *root = array ? nir_deref_instr_parent(deref) : deref;
   const struct piano_direct_descriptor *desc = root && root->deref_type == nir_deref_type_var
      ? find_descriptor(lowering->abi, root->var) : NULL;
   const bool heap = desc && (desc->flags & PIANO_DIRECT_TEX_HEAP);
   /* A heap storage image may have any class (1D, 2D, 3D, cube; arrayed), as a
    * direct binding may: the engine fills each heap entry from the bound
    * texture's own layout (image_descriptor), and the IBO descriptor's extent
    * bounds the access as Turnip's robustImageAccess relies on (conformance D05). */
   if (!desc || !(desc->flags & PIANO_DIRECT_TEX_STORAGE) ||
       array != (heap || desc->storage_levels) ||
       (writes && !(desc->flags & PIANO_DIRECT_TEX_WRITE))) {
      lowering->unsupported = true;
      return false;
   }
   nir_def *index = descriptor_index(b, lowering->abi, desc, deref, 0);
   if (desc->storage_levels) {
      nir_def *level = deref->arr.index.ssa;
      index = nir_iadd(b, index, nir_umin(b, nir_u2u32(b, level), nir_imm_int(b, desc->storage_levels - 1)));
   }
   nir_def *handle = nir_bindless_resource_ir3(b, 32, index, .desc_set = 0);
   const bool sparse = intr->intrinsic == nir_intrinsic_image_deref_sparse_load;
   const bool load = sparse || intr->intrinsic == nir_intrinsic_image_deref_load;
   nir_rewrite_image_intrinsic(intr, handle, nir_image_intrinsic_type_bindless);
   if (load && descriptor_xr(desc) != GFX_XR_NONE) {
      b->cursor = nir_after_instr(instr);
      nir_def *texel = gfx_texel(b, &intr->def, sparse);
      gfx_rewrite_texel(b, &intr->def, sparse, gfx_decode_xr(b, texel, descriptor_xr(desc), false, 0));
   }
   return true;
}

static bool
supported_variables(const nir_shader *nir, const struct piano_direct_air_abi *abi)
{
   nir_foreach_variable_in_shader(var, nir) {
      switch (var->data.mode) {
      case nir_var_mem_ssbo:
         /* Arrays of buffers require dynamic binding resolution. An array
          * inside a buffer block is ordinary buffer data. */
         if (glsl_type_is_array(var->type) ||
             (abi && (var->data.descriptor_set ||
                      (var->data.binding != abi->blob_binding &&
                       air_storage_slot(abi, var->data.binding) == UINT32_MAX))))
            return false;
         break;
      case nir_var_mem_global:
      case nir_var_mem_push_const:
         if (!abi)
            return false;
         break;
      case nir_var_mem_shared:
      case nir_var_system_value:
      case nir_var_shader_temp:
      case nir_var_mem_constant:
         break;
      case nir_var_uniform:
      case nir_var_image: {
         const struct piano_direct_descriptor *desc = find_descriptor(abi, var);
         const bool array = glsl_type_is_array(var->type);
         if (!desc || array != (!!(desc->flags & PIANO_DIRECT_TEX_HEAP) || desc->storage_levels) ||
             (desc->storage_levels && glsl_get_length(var->type) != desc->storage_levels))
            return false;
         break;
      }
      default:
         return false;
      }
   }
   return true;
}

/* Mesa 38c71656bed: the shaders whose workgroup order follows the slices. */
static bool
writes_3d_image(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_image_store:
            case nir_intrinsic_bindless_image_store:
            case nir_intrinsic_image_atomic:
            case nir_intrinsic_bindless_image_atomic:
            case nir_intrinsic_image_atomic_swap:
            case nir_intrinsic_bindless_image_atomic_swap:
               if (nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_3D || nir_intrinsic_image_array(intr))
                  return true;
               break;
            default:
               break;
            }
         }
      }
   }
   return false;
}

static struct ir3_shader_variant *
compile_compute_variant(struct ir3_compiler *compiler, nir_shader *nir,
                        const struct ir3_shader_options *options, bool linear,
                        bool write_disasm, struct ir3_shader **owner)
{
   gfx_ir3_compile_rdlock();
   struct ir3_shader *shader = *owner = ir3_shader_from_nir(compiler, nir, options);
   if (linear)
      shader->cs.force_linear_dispatch = true;
   /* ir3_max_const_compute budgets the local buffer before codegen fills
    * v->shared_size. Include specialized threadgroup arrays here so the
    * preamble and immediates fit alongside shared memory in both banks. */
   shader->cs.req_local_mem = nir->info.shared_size;
   const struct ir3_shader_key key = {0};
   struct ir3_shader_variant *variant = ir3_shader_create_variant(shader, &key, write_disasm);
   gfx_ir3_compile_rdunlock();
   return variant;
}

/* Metal's front end asks for loops to be unrolled, as MLX does for every loop over a tile. An array
 * they index then stays in registers where it fits, and goes through private memory more often
 * where it does not. Only register allocation tells which. */
enum loop_form {
   UNROLL,       /* every loop that asks */
   KEEP_STEPS,   /* the loops over a tile, not a loop over tiles round them */
   KEEP_MOVES,   /* all, and each product exchanges its own cells, though others exchange the same */
   KEEP_TURNS,   /* those whose turns NIR counts itself */
   KEEP_LOOPS,   /* none: leave them to ir3's own limit */
};

struct asked_loops {
   enum loop_form form;
   uint64_t below;     /* refuse code that reaches private memory this often or more */
   unsigned above;     /* refuse code that fits this many waves or fewer */
   bool taken;         /* out: a loop was unrolled on request */
   bool counted;       /* out: only count_tile_turns() told how often one runs */
   bool steps;         /* out: a loop over tiles was among them */
   bool shared;        /* out: products share exchanges */
   uint64_t accesses;  /* out: words one thread moves to and from private memory */
   unsigned waves;     /* out: waves whose registers fit */
};

/* The products of a tile share their cells once its loops are unrolled, and those of the next tile share
 * nothing with them: unrolling the loop over tiles as well (MLX's blocks: 4 steps of 8 by 8 products) saves
 * its counter and lets loads and sums overlap, 1172 cycles a block against 1470, for a third more registers
 * (763, and no more registers than the loops, since read_tile_rows() takes the exchanges out).
 * That pays while enough waves are left to work through each other's waits. With fewer than this, the other
 * forms are tried in turn until one fits more. What products far apart share waits in registers: MLX's
 * qmv_mma kernels save 4 % of their instructions so and lose a third of their waves. TurnipMetal also
 * compiles such kernels both ways; it takes the one with the fewer registers. */
#define BUSY_WAVES 7

/* What a kernel may grow to on request, counted before the arithmetic of its indices folds away: MPS's
 * recurrent networks ask for millions. The product of two private 16 by 16 matrices, 61092, compiles in 3 s
 * on an M5 Pro and moves 5498 words where its loops move 19695. 24 by 24, 165394, takes 11 s and gains
 * nothing. onepluspad-2pro-macos 18df90662 stops at 8192 of LLVM's instructions. */
#define ASKED_SIZE 65536

/* Instructions after every asked loop of a known count is unrolled. */
static uint64_t
asked_size(struct exec_list *list, uint64_t copies)
{
   uint64_t size = 0;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         nir_foreach_instr(instr, nir_cf_node_as_block(node))
            size += instr->type == nir_instr_type_alu || instr->type == nir_instr_type_intrinsic ||
                    instr->type == nir_instr_type_tex ? copies : 0;
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         size += asked_size(&nif->then_list, copies) + asked_size(&nif->else_list, copies);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         const bool asked = loop->control == nir_loop_control_unroll;
         size += asked_size(&loop->body, asked ? copies * MAX2(loop->info->max_trip_count, 1) : copies);
      }
   }
   return size;
}

static unsigned
count_asked_loops(struct exec_list *list, bool clear)
{
   unsigned count = 0;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         count += count_asked_loops(&nif->then_list, clear) + count_asked_loops(&nif->else_list, clear);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         count += (loop->control == nir_loop_control_unroll) + count_asked_loops(&loop->body, clear);
         if (clear && loop->control == nir_loop_control_unroll)
            loop->control = nir_loop_control_none;
      }
   }
   return count;
}

/* Counters as values: SPIR-V keeps them in variables. */
static void
read_loop_counters(nir_shader *nir)
{
   nir_lower_vars_to_ssa(nir);
   nir_opt_copy_prop(nir);
   nir_opt_constant_folding(nir);
   nir_opt_dce(nir);
}

/* Whether requests stand. */
static bool
take_asked_loops(nir_shader *nir, struct asked_loops *loops)
{
   struct exec_list *body = &nir_shader_get_entrypoint(nir)->body;
   if (!count_asked_loops(body, false))
      return false;
   for (bool count = loops->form < KEEP_TURNS; loops->form != KEEP_LOOPS; count = false) {
      /* The counts are readable without variables. */
      nir_shader *plain = nir_shader_clone(NULL, nir);
      nir_function_impl *impl = nir_shader_get_entrypoint(plain);
      read_loop_counters(plain);
      const bool counted = count && count_tile_turns(plain, loops->form == KEEP_STEPS, &loops->steps);
      nir_metadata_require(impl, nir_metadata_loop_analysis, nir_var_all, (int)true);
      const uint64_t size = asked_size(&impl->body, 1);
      ralloc_free(plain);
      if (size <= ASKED_SIZE) {
         if (counted) {
            read_loop_counters(nir);
            loops->counted = count_tile_turns(nir, loops->form == KEEP_STEPS, &loops->steps);
         }
         return true;
      }
      if (!counted)
         break;
   }
   count_asked_loops(body, true);
   return false;
}

#define LOOP_DEPTHS 8

/* The most often a loop at each depth runs, as far as that is known. */
static void
loop_trips(struct exec_list *list, unsigned depth, uint64_t runs, uint64_t trips[LOOP_DEPTHS])
{
   trips[depth] = MAX2(trips[depth], runs);
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         loop_trips(&nif->then_list, depth, runs, trips);
         loop_trips(&nif->else_list, depth, runs, trips);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         loop_trips(&loop->body, MIN2(depth + 1, LOOP_DEPTHS - 1),
                    runs * MAX2(loop->info->max_trip_count, 1), trips);
      }
   }
}

/* Words the finished code moves to and from private memory, for arrays and for registers that ran
 * out alike. ldp and stp are ir3-cat6.xml, the loops the branches back of ir3-cat0.xml. */
static uint64_t
private_accesses(const struct ir3_shader_variant *v, const uint64_t trips[LOOP_DEPTHS])
{
   const uint64_t *code = (const uint64_t *)v->bin;
   const int64_t count = (v->constant_data_size ? v->info.constant_data_offset : v->info.size) / 8;
   uint64_t words = 0;
   for (int64_t i = 0; i < count; ++i) {
      const unsigned category = code[i] >> 61, opcode = code[i] >> 54 & 31;
      if (category != 6 || (opcode != 2 && opcode != 5))
         continue;
      unsigned depth = 0;
      int64_t header = -1;
      for (int64_t j = i + 1; j < count; ++j) {
         const int32_t offset = (int32_t)code[j];
         /* A loop with several branches back is one loop. */
         if (code[j] >> 61 == 0 && offset < 0 && j + offset <= i && j + offset != header) {
            header = j + offset;
            ++depth;
         }
      }
      words += (code[i] >> 24 & 0xff) * trips[MIN2(depth, LOOP_DEPTHS - 1)];
   }
   return words;
}

/* Specialize once for each mode so the normal compiler has no pass
 * bookkeeping, even inside loops, and always passes false to ir3. */
static ALWAYS_INLINE int
compile_grid_partition(uint32_t chip_id, uint64_t uche_trap,
                       const uint32_t *words, size_t count, const char *entry,
                       const char *metal_entry,
                       const struct piano_direct_air_abi *abi, uint32_t allowed_isam,
                       enum piano_grid_part part, struct piano_direct_shader *out,
                       const char **error, bool dump_isa, struct asked_loops *loops)
{
   *out = (struct piano_direct_shader){0};
   bool has_entry = false;
   const int addressing = entry && *entry ? spirv_addressing(words, count, entry, &has_entry) : -1;
   const bool physical = addressing == SpvAddressingModelPhysicalStorageBuffer64;
   *error = "expected logical compute SPIR-V or physical SPIR-V with the direct AIR ABI";
   if (addressing < 0 || (physical && !abi))
      return -1;
   if (!has_entry) {
      *error = "SPIR-V compute entry point was not found";
      return -1;
   }
   *error = "invalid direct AIR binding or specialization data";
   if (abi && ((abi->bindings >> PIANO_DIRECT_BINDINGS) ||
               (abi->writes & ~abi->bindings) ||
               (abi->region_offset != UINT32_MAX &&
                (abi->region_offset % 4 || abi->region_offset > PIANO_DIRECT_AIR_PUSH_BYTES - 32)) ||
               (abi->blob_bytes > UINT32_MAX - 15) ||
               (abi->descriptor_count && !abi->descriptors) ||
               (abi->push_word_count && !abi->push_words) ||
               abi->spec_count > UINT32_MAX || (abi->spec_count && !abi->specs)))
      return -1;

   if (abi) {
      for (size_t i = 0; i < abi->rt_count; ++i) {
         const struct piano_direct_rt_slot *slot = &abi->rt_slots[i];
         if (slot->slot >= PIANO_DIRECT_BINDINGS || (abi->bindings & (1u << slot->slot)) ||
             (slot->kind != PIANO_RT_BLAS && slot->kind != PIANO_RT_TLAS))
            return -1;
      }
   }

   const struct fd_dev_id id = { .chip_id = chip_id };
   const struct fd_dev_info info = fd_dev_info(&id);
   if (chip_id != PIANO_GPU_CHIP_ID || info.chip != A8XX) {
      *error = "the compiler target must match the PianoA830";
      return -1;
   }

   glsl_type_singleton_init_or_ref();
   const struct ir3_compiler_options compiler_options = {
      .push_ubo_with_preamble = info.props.load_shader_consts_via_preamble,
      .disable_cache = true,
      .bindless_fb_read_descriptor = -1,
      .bindless_fb_read_slot = -1,
      .storage_16bit = info.props.storage_16bit,
      .storage_8bit = info.props.storage_8bit,
      .uche_trap_base = uche_trap,
   };
   struct ir3_compiler *compiler = gfx_ir3_compiler_create(&id, &info, &compiler_options);
   /* Direct accepts larger grids than Vulkan's 65535 groups per axis.
    * Never use that API limit to prove a Direct byte offset in range. */
   for (unsigned axis = 0; axis < 3; ++axis)
      compiler->nir_options.max_workgroup_count[axis] = UINT32_MAX;
   const struct spirv_to_nir_options spirv_options = {
      .environment = NIR_SPIRV_VULKAN,
      /* Mesa's implemented capability set includes PhysicalStorageBufferAddresses. */
      .ssbo_addr_format = nir_address_format_vec2_index_32bit_offset,
      .ubo_addr_format = nir_address_format_vec2_index_32bit_offset,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .push_const_addr_format = nir_address_format_32bit_offset,
      .shared_addr_format = nir_address_format_32bit_offset,
      .min_ssbo_alignment = 4,
   };
   nir_shader *nir = NULL;
   struct ir3_shader *shader = NULL;
   struct ir3_shader_variant *v = NULL;
   struct nir_spirv_specialization *spec = NULL;
   int result = -1;
   if (abi && abi->spec_count) {
      *error = "SPIR-V specialization allocation failed";
      spec = vtn_alloc_specialization(abi->spec_count);
      if (!spec)
         goto done;
      for (size_t i = 0; i < abi->spec_count; ++i)
         if (!vtn_add_specialization_entry(spec, i, abi->specs[i].id,
                                           sizeof(abi->specs[i].value), &abi->specs[i].value, true))
            goto done;
   }

   nir = spirv_to_nir(words, count, spec, MESA_SHADER_COMPUTE, entry,
                      &spirv_options, ir3_get_compiler_options(compiler));
   *error = "SPIR-V import failed";
   if (!nir)
      goto done;

   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_inline_functions);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_deref);
   nir_remove_non_cmat_call_entrypoints(nir);
   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_all);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_system_values);
   NIR_PASS(_, nir, direct_global_ignore_read_only);
   loops->taken = take_asked_loops(nir, loops);

   const uint32_t bind_offsets = abi ? abi->bind_offsets : 0;
   struct storage_lowering lowering = {
      .arguments = { .idx = PIANO_DIRECT_ARGUMENT_UBO },
      .air_storage = { .idx = PIANO_DIRECT_AIR_STORAGE_UBO },
      .air_roots = { .idx = PIANO_DIRECT_AIR_ROOT_UBO },
      .air_data = { .idx = PIANO_DIRECT_AIR_UBO },
      .abi = abi,
      .root_offset = abi ? abi->root_offset : UINT32_MAX,
      .region_offset = abi ? abi->region_offset : UINT32_MAX,
      .blob_binding = abi ? abi->blob_binding : UINT32_MAX,
      .blob_bytes = abi ? (abi->blob_bytes + 15) & ~15u : 0,
      .atomic64 = info.props.has_64b_ssbo_atomics,
   };
   uint32_t blas_slots = 0, tlas_slots = 0;
   if (!piano_direct_lower_ray_queries(nir, abi, &lowering.arguments,
                                       &blas_slots, &tlas_slots, error))
      goto done;

   *error = "unsupported resource declaration for direct compute";
   if (!supported_variables(nir, abi))
      goto done;

   /* IR3 reserves slot 0. Slot 1 is the native argument table and internal
    * driver-parameter/constant-data UBOs are allocated beyond it. */
   nir->info.num_ubos = abi ? PIANO_DIRECT_AIR_ROOT_UBO + 1 : PIANO_DIRECT_ARGUMENT_UBO + 1;
   if (abi) {
      lowering.bindings = abi->bindings | blas_slots | tlas_slots;
      lowering.writes = abi->writes;
      /* Start with full ranges for all physical slots. Static root
       * accesses must independently prove their address and width. */
      lowering.opaque = abi->writes | blas_slots | tlas_slots;
      for (unsigned i = 0; i < PIANO_DIRECT_BINDINGS; ++i)
         if (!abi->storage_bindings[i])
            lowering.opaque |= 1u << i;
      if (abi->region_offset != UINT32_MAX)
         lowering.push_word_mask = 0xffu << (abi->region_offset / 4);
      for (size_t i = 0; i < abi->push_word_count; ++i) {
         const uint32_t byte = abi->push_words[i].offset;
         *error = "invalid reflected AIR push constant offset";
         if (byte % 4 || byte >= PIANO_DIRECT_AIR_PUSH_BYTES)
            goto done;
         if (abi->push_words[i].kind == PIANO_DIRECT_PUSH_EXECUTION_STATUS ||
             abi->push_words[i].kind == PIANO_DIRECT_PUSH_GUEST_BASE) {
            if (byte % 8)
               goto done;
            lowering.address_push_mask |= 1u << (byte / 4);
            lowering.push_word_mask |= 3u << (byte / 4);
         }
         lowering.push_word_mask |= 1u << (byte / 4);
         if (abi->push_words[i].kind == PIANO_DIRECT_PUSH_BIND_OFFSET &&
             (abi->push_words[i].index >= PIANO_DIRECT_BINDINGS ||
              !(bind_offsets & (1u << abi->push_words[i].index))))
            lowering.zero_push_word_mask |= 1u << (byte / 4);
      }
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
               nir_address_format_32bit_offset);
      NIR_PASS(_, nir, nir_convert_address_format, nir_var_mem_global,
               nir_address_format_64bit_global, nir_address_format_64bit_global_32bit_offset);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
               nir_address_format_64bit_global_32bit_offset);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_algebraic);
      NIR_PASS(_, nir, nir_opt_dead_cf);
      NIR_PASS(_, nir, nir_opt_dce);
      /* Also where every buffer is a raw pointer: a store may alias the table's
       * physical address for all NIR knows, so each store of a loop would read
       * its slot's address, length and null entry again. */
      if (lowering.root_offset != UINT32_MAX) {
         nir_shader_intrinsics_pass(nir, lower_static_root_load, nir_metadata_control_flow, &lowering);
         NIR_PASS(_, nir, nir_opt_dce);
      }
      nir_shader_intrinsics_pass(nir, lower_air_push, nir_metadata_control_flow, &lowering);
      *error = "AIR SPIR-V reads unsupported compute push data";
      if (lowering.unsupported)
         goto done;
      NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_mem_push_const, NULL);
      if (abi->descriptor_count) {
         struct texture_lowering textures = { .abi = abi, .air_data = &lowering.air_data };
         nir_shader_instructions_pass(nir, lower_textures, nir_metadata_control_flow, &textures);
         *error = "unsupported AIR image or sampler access";
         if (textures.unsupported)
            goto done;
         NIR_PASS(_, nir, nir_opt_dce);
         NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_uniform | nir_var_image, NULL);
         nir_foreach_variable_with_modes(var, nir, nir_var_uniform | nir_var_image) {
            *error = "AIR retains an unsupported image or sampler dereference";
            goto done;
         }
      }
   }
   if (!abi || nir->info.num_ssbos || abi->blob_bytes) {
      nir_shader_intrinsics_pass(nir, lower_resource, nir_metadata_control_flow, &lowering);
      if (lowering.unsupported)
         goto done;

      /* Expose local copies of invocation IDs before offset analysis. */
      if (!abi)
         NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ssbo,
               nir_address_format_vec2_index_32bit_offset);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      if (metal_entry && piano_direct_mps_gemm_enabled() && abi && piano_direct_mps_gemm_entry(metal_entry) &&
          !gemm_interface(abi) && (getenv("PIANO_DIRECT_TRACE") || getenv("PIANO_METAL_DIRECT_TRACE")))
         fprintf(stderr, "direct-gemm: %s kept the translated shader: buffer interface (bindings %08x writes %08x "
                 "descriptors %zu rt %zu blob %zu)\n", metal_entry, abi->bindings, abi->writes,
                 abi->descriptor_count, abi->rt_count, abi->blob_bytes);
      /* The replacement addresses whole words from each slot's base. */
      if (metal_entry && piano_direct_mps_gemm_enabled() && abi && !bind_offsets && gemm_interface(abi) &&
          piano_direct_mps_gemm_entry(metal_entry)) {
         struct piano_gemm_config gemm;
         char reason[GP_REASON] = "unrecognised access form";
         if (piano_gemm_recognize(nir, &gemm, reason)) {
            if (getenv("PIANO_DIRECT_TRACE") || getenv("PIANO_METAL_DIRECT_TRACE"))
               fprintf(stderr, "direct-gemm: %s tile %ux%u on %u threads replaced\n", metal_entry,
                       gemm.tile_n, gemm.tile_m, gemm.threads);
            nir_shader *replacement = piano_gemm_build(ir3_get_compiler_options(compiler), &gemm);
            ralloc_free(nir);
            nir = replacement;
            /* Staged tiles read shared memory; keep the select form of the
             * bounds-checked scalar loads. */
            lowering.tile_reads = true;
         } else if (getenv("PIANO_DIRECT_TRACE") || getenv("PIANO_METAL_DIRECT_TRACE")) {
            fprintf(stderr, "direct-gemm: %s kept the translated shader: %s\n", metal_entry, reason);
         }
      }
      nir_foreach_variable_with_modes(var, nir, nir_var_mem_shared)
         lowering.tile_reads = true;
      nir_shader_intrinsics_pass(nir, collect_storage_access, nir_metadata_all, &lowering);
      if (abi && lowering.narrow_storage)
         nir_shader_alu_pass(nir, air_narrow_bytes, nir_metadata_control_flow, &lowering);
      uint32_t read_only = lowering.storage_reads & ~lowering.writes & ~lowering.ordered_storage;
      lowering.isam_bindings = allowed_isam & read_only;
      /* A containing-word load may touch beyond the original byte interval. */
      lowering.opaque |= lowering.isam_bindings & lowering.byte_reads;
      if (abi && read_only &&
          nir_shader_alu_pass(nir, join_air_reads, nir_metadata_control_flow, &read_only))
         NIR_PASS(_, nir, nir_opt_dce);
      struct air_parameters params = { .cached = lowering.isam_bindings };
      if (abi && params.cached &&
          nir_shader_intrinsics_pass(nir, share_air_parameters, nir_metadata_control_flow, &params))
         NIR_PASS(_, nir, nir_opt_dce);
      storage_intervals(nir, &out->intervals, &lowering.opaque, abi != NULL,
                        physical && !lowering.arguments.size && lowering.air_roots.size && !abi->rt_count &&
                           !bind_offsets, /* its proof takes the last field of a root entry for zero */
                        lowering.writes);
      nir_shader_intrinsics_pass(nir, lower_storage_access, nir_metadata_none, &lowering);
      nir_shader_intrinsics_pass(nir, lower_storage_size, nir_metadata_control_flow, &lowering);
      if (abi)
         nir_shader_alu_pass(nir, fold_air_span, nir_metadata_control_flow, NULL);
      if (lowering.unsupported)
         goto done;

      /* The original bindings no longer back any NIR variable access.
       * Remove their declarations before ir3 sizes its SSBO analysis tables. */
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_mem_ssbo, NULL);
      nir_foreach_variable_with_modes(var, nir, nir_var_mem_ssbo) {
         *error = "SPIR-V retains an unsupported storage buffer dereference";
         goto done;
      }
   }
   nir->info.num_ssbos = 0;

   nir_shader_intrinsics_pass(nir, check_global_atomic, nir_metadata_all, &lowering);
   *error = "unsupported global atomic operation or width";
   if (lowering.unsupported)
      goto done;

   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared, shared_type_info);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared, nir_address_format_32bit_offset);
   NIR_PASS(_, nir, nir_lower_memory_model);
   /* Raw AIR pointers can alias other Metal slots or heap views. Keep their
    * ordering unless SPIR-V supplies both immutability and non-aliasing.
    * ir3_finalize_nir vectorizes adjacent global loads/stores in either case,
    * respecting alignment, dependencies and atomic/barrier instructions. */
   if (physical)
      nir_shader_intrinsics_pass(nir, mark_reorderable_global_load, nir_metadata_all, NULL);
   const struct nir_lower_compute_system_values_options sysvals = {0};
   NIR_PASS(_, nir, nir_lower_compute_system_values, &sysvals);

   const uint16_t *local = nir->info.workgroup_size;
   *error = "workgroup dimensions exceed A830 limits";
   if (nir->info.workgroup_size_variable || !local[0] || !local[1] || !local[2] ||
       (uint64_t)local[0] * local[1] * local[2] > compiler->max_variable_workgroup_size)
      goto done;
   if (nir->info.shared_size > info.cs_shared_mem_size) {
      static _Thread_local char message[160];
      snprintf(message, sizeof(message), "specialized shared memory needs %u bytes (A830 limit %u)",
               nir->info.shared_size, info.cs_shared_mem_size);
      *error = message;
      goto done;
   }

   if (lowering.arguments.size)
      ir3_update_driver_ubo(nir, &lowering.arguments, "piano_direct_arguments");
   if (lowering.air_storage.size)
      ir3_update_driver_ubo(nir, &lowering.air_storage, "piano_direct_air_storage");
   if (lowering.air_roots.size)
      ir3_update_driver_ubo(nir, &lowering.air_roots, "piano_direct_air_roots");
   if (lowering.air_data.size)
      ir3_update_driver_ubo(nir, &lowering.air_data, "piano_direct_air_data");
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   struct ir3_shader_options options = {
      .api_wavesize = IR3_SINGLE_ONLY,
      .real_wavesize = IR3_SINGLE_ONLY,
   };
   static const uint64_t forms[] = {
      [UNROLL] = 0, [KEEP_STEPS] = UINT64_C(1) << PASS_KEEP_STEPS, [KEEP_MOVES] = UINT64_C(1) << PASS_KEEP_LANE_MOVES,
      [KEEP_TURNS] = UINT64_C(1) << PASS_KEEP_TURNS, [KEEP_LOOPS] = UINT64_C(1) << PASS_KEEP_LOOPS,
   };
   uint64_t pass_mask = forms[loops->form];
   bool straight_exports = false;
   if (abi && lowering.isam_bindings && nir->info.shared_size) {
      const bool fold = piano_direct_fold_tile_exports_enabled();
      const bool single = ALIGN_POT(nir->info.shared_size, 1024) > info.cs_shared_mem_size / 2;
      straight_exports = compact_exports(nir, info.cs_shared_mem_size, fold) && single && !fold;
      if (straight_exports)
         pass_mask |= UINT64_C(1) << PASS_STRAIGHT_EXPORTS;
   }
   gfx_ir3_compile_rdlock();
   ir3_finalize_nir(compiler, &options.nir_options, nir);
   gfx_ir3_compile_rdunlock();
   if (abi && lowering.isam_bindings) {
      bool fused = false;
      while (join_adjacent_halves(nir)) {
         fused = true;
         NIR_PASS(_, nir, nir_opt_dce);
      }
      if (fused) {
         pass_mask |= UINT64_C(1) << PASS_ADJACENT_HALVES;
         struct ir3_optimize_options opt = {0};
         ir3_optimize_loop(compiler, &opt, nir);
      }
   }
   if (nir_shader_alu_pass(nir, lower_native_half, nir_metadata_control_flow, NULL)) {
      pass_mask |= UINT64_C(1) << PASS_NATIVE_HALF;
      struct ir3_optimize_options opt = {0};
      ir3_optimize_loop(compiler, &opt, nir);
   }
   if (lower_private_vectors(nir)) {
      pass_mask |= UINT64_C(1) << PASS_PRIVATE_VECTORS;
      struct ir3_optimize_options opt = {0};
      ir3_optimize_loop(compiler, &opt, nir);
   }
   const nir_load_store_vectorize_options tile_vec = {
      .modes = nir_var_mem_shared,
      .callback = can_join_tile_reads,
   };
   bool compact = tighten_tile_bounds(nir);
   if (compact) {
      pass_mask |= UINT64_C(1) << PASS_TIGHTEN_TILE_BOUNDS;
      struct ir3_optimize_options opt = {0};
      ir3_optimize_loop(compiler, &opt, nir);
   }
   bool widened = false;
   if (nir->info.shared_size) {
      remove_tile_fill_barriers(nir);
      /* One SIMD group's tile fill becomes every thread's work; the
       * proof assumes linear dispatch and the cleanups expose the
       * straight-line loads the later passes pattern-match. */
      widened = widen_coop_tile_fill(nir, info.threadsize_base);
      if (widened) {
         struct ir3_optimize_options opt = {0};
         ir3_optimize_loop(compiler, &opt, nir);
      }
      nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
         nir_loop *loop = nir_block_get_following_loop(block);
         if (loop && pipeline_tile_reads(nir, loop)) {
            pass_mask |= UINT64_C(1) << PASS_PIPELINE_TILE_READS;
            struct ir3_optimize_options opt = {0};
            ir3_optimize_loop(compiler, &opt, nir);
            /* Unrolling can expose adjacent words after ir3's vectorization
             * pass. Join only plain shared reads, retaining the reduction
             * order and every workgroup synchronization point. */
            NIR_PASS(_, nir, nir_opt_load_store_vectorize, &tile_vec);
            break;
         }
      }
      NIR_PASS(_, nir, nir_opt_combine_barriers, NULL, NULL);
   }
   bool linear = widened || (compiler->has_shfl && lower_tile_exchanges(nir, info.threadsize_base));
   if (linear) {
      pass_mask |= UINT64_C(1) << PASS_TILE_EXCHANGES;
      NIR_PASS(_, nir, nir_opt_cse);
      NIR_PASS(_, nir, nir_opt_dce);
   }
   struct tile_exchanges exchanges = {0};
   if (compiler->has_shfl && info.threadsize_base >= 32 &&
       nir_shader_intrinsics_pass(nir, lower_tile_shuffle, nir_metadata_control_flow, &exchanges)) {
      pass_mask |= UINT64_C(1) << PASS_TILE_SHUFFLE;
      NIR_PASS(_, nir, nir_opt_cse);
      NIR_PASS(_, nir, nir_opt_dce);
   }
   if (compiler->has_shfl && loops->counted && loops->form != KEEP_MOVES && share_lane_moves(nir)) {
      loops->shared = true;
      pass_mask |= UINT64_C(1) << PASS_SHARE_LANE_MOVES;
      do
         NIR_PASS(_, nir, nir_opt_cse);
      while (share_lane_moves(nir));
      NIR_PASS(_, nir, nir_opt_dce);
   }
   /* Small operand vectors carried alongside an indexed accumulator
    * otherwise stay live as whole arrays during register allocation. */
   if (linear && compact) {
      pass_mask |= UINT64_C(1) << PASS_INDIRECT_DEREFS;
      NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees, nir_var_function_temp, 4);
   }
   bool packed_records = false;
   /* Gate the whole pass, including early address forwarding. Keep the
    * five-word stride and separate vote scratch on the default path. */
   if (abi && linear && compact && piano_direct_pack_tile_payload_enabled() && tile_has_ballot(nir) &&
       partition_grid(nir, PIANO_GRID_WHOLE) && forward_record_addresses(nir, info.threadsize_base)) {
      NIR_PASS(_, nir, nir_opt_dce);
      packed_records = pack_tile_payload(nir, info.threadsize_base, 16);
      if (packed_records) {
         pass_mask |= UINT64_C(1) << PASS_PACK_TILE_PAYLOAD;
         struct ir3_optimize_options opt = {0};
         ir3_optimize_loop(compiler, &opt, nir);
      }
   }
   bool defer_bounds = linear && compact && lowering.isam_bindings &&
                       part == PIANO_GRID_WHOLE && tile_has_ballot(nir) && multiple_tile_remainders(nir);
   bool changed = linear && compact && !defer_bounds && prove_active_reads(nir);
   if (changed)
      pass_mask |= UINT64_C(1) << PASS_PROVE_ACTIVE_READS;
   if (linear && compact) {
      bool dropped = drop_inactive_tiles(nir);
      if (dropped)
         pass_mask |= UINT64_C(1) << PASS_DROP_INACTIVE_TILES;
      changed |= dropped;
   }
   if (changed) {
      struct ir3_optimize_options opt = {0};
      ir3_optimize_loop(compiler, &opt, nir);
      NIR_PASS(_, nir, nir_opt_load_store_vectorize, &tile_vec);
   }
   if (linear && forward_record_addresses(nir, info.threadsize_base)) {
      pass_mask |= UINT64_C(1) << PASS_FORWARD_RECORDS;
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_opt_load_store_vectorize, &tile_vec);
      unsigned wave = info.threadsize_base;
      if (nir_shader_intrinsics_pass(nir, factor_record_read, nir_metadata_control_flow, &wave)) {
         pass_mask |= UINT64_C(1) << PASS_FACTOR_RECORD_READ;
         NIR_PASS(_, nir, nir_opt_cse);
         NIR_PASS(_, nir, nir_opt_dce);
      }
   }
   if (nir_shader_alu_pass(nir, lower_ushort_address, nir_metadata_control_flow, NULL)) {
      pass_mask |= UINT64_C(1) << PASS_USHORT_ADDRESS;
      NIR_PASS(_, nir, nir_opt_dce);
   }
   unsigned threads = local[0] * local[1] * local[2];
   bool compaction = linear && tile_has_ballot(nir);
   if (compaction && abi && !abi->descriptor_count && !abi->rt_count) {
      out->partition_axis = partition_grid(nir, part);
      if (out->partition_axis && part != PIANO_GRID_WHOLE) {
         pass_mask |= UINT64_C(1) << PASS_PARTITION_GRID;
         struct ir3_optimize_options opt = {0};
         ir3_optimize_loop(compiler, &opt, nir);
      }
   }
   while (fold_empty_tile_votes(nir) || (compaction &&
          (nir_shader_alu_pass(nir, rejoin_tile_mask, nir_metadata_control_flow, NULL) ||
           forward_tile_completion(nir)))) {
      struct ir3_optimize_options opt = {0};
      ir3_optimize_loop(compiler, &opt, nir);
   }
   if (compaction && drop_inactive_tiles(nir)) {
      pass_mask |= UINT64_C(1) << PASS_DROP_INACTIVE_TILES;
      struct ir3_optimize_options opt = {0};
      ir3_optimize_loop(compiler, &opt, nir);
   }
   if (compaction && nir_shader_phi_pass(nir, narrow_tile_index, nir_metadata_control_flow, NULL)) {
      struct ir3_optimize_options opt = {0};
      ir3_optimize_loop(compiler, &opt, nir);
   }
   if (compaction && defer_bounds) {
      while (roll_tile_remainder(nir)) {
         pass_mask |= UINT64_C(1) << PASS_ROLL_TILE_REMAINDER;
         nir_validate_shader(nir, "rolled tile remainder");
      }
   }
   if (compaction && count_tile_votes(nir)) {
      pass_mask |= UINT64_C(1) << PASS_COUNT_TILE_VOTES;
      NIR_PASS(_, nir, nir_opt_cse);
      NIR_PASS(_, nir, nir_opt_dce);
   }
   if (abi && nir->info.shared_size && has_atomic_reduction(nir))
      fold_vote_entry_joins(nir);
   if (lower_tile_votes(nir, info.threadsize_base, info.cs_shared_mem_size, linear, packed_records)) {
      pass_mask |= UINT64_C(1) << PASS_TILE_VOTES;
      linear |= threads > info.threadsize_base;
      NIR_PASS(_, nir, nir_opt_cse);
      NIR_PASS(_, nir, nir_opt_dce);
   }
   if (nir->info.shared_size)
      merge_tile_joins(nir);
   /* Single-size waves share the register file in hardware allocation groups. */
   unsigned groups = DIV_ROUND_UP(threads, info.threadsize_base * info.wave_granularity);
   unsigned reg_bytes = (compiler->reg_size_vec4 / groups) * 16;
   struct private_windows plan = {0};
   if (compiler->has_pvtmem && abi && lowering.isam_bindings && !linear &&
       private_windows(nir, info.cs_shared_mem_size, reg_bytes, &plan)) {
      struct ir3_optimize_options opt = {0};
      if (hoist_window_words(nir, util_bitcount(lowering.isam_bindings)))
         ir3_optimize_loop(compiler, &opt, nir);
      const nir_opt_peephole_select_options select = { .limit = 64, .expensive_alu_ok = true };
      nir_opt_peephole_select(nir, &select);
      nir_opt_copy_prop(nir);
      nir_shader_alu_pass(nir, storage_mask, nir_metadata_control_flow, NULL);
      for (;;) {
         nir_metadata_require(nir_shader_get_entrypoint(nir), nir_metadata_dominance);
         if (!nir_shader_phi_pass(nir, drop_masked_merge, nir_metadata_control_flow, NULL))
            break;
         ir3_optimize_loop(compiler, &opt, nir);
      }
      while (nir_shader_alu_pass(nir, rejoin_tile_mask, nir_metadata_control_flow, NULL) ||
             drop_inactive_tiles(nir))
         ir3_optimize_loop(compiler, &opt, nir);
      /* Recollect after DCE and CFG changes. */
      plan = (struct private_windows){0};
      if (private_windows(nir, info.cs_shared_mem_size, reg_bytes, &plan)) {
         pass_mask |= UINT64_C(1) << PASS_PRIVATE_WINDOWS;
         split_private_windows(nir, &plan);
         nir_validate_shader(nir, "split private windows");
      }
   }
   if (compiler->has_pvtmem && pack_private_arrays(nir, reg_bytes)) {
      pass_mask |= UINT64_C(1) << PASS_PACK_PRIVATE_ARRAYS;
      NIR_PASS(_, nir, nir_opt_dce);
   }
   if (abi && lowering.isam_bindings && lift_air_taps(nir, lowering.isam_bindings)) {
      pass_mask |= UINT64_C(1) << PASS_LIFT_AIR_TAPS;
      const nir_opt_peephole_select_options opt = { .limit = 16, .indirect_load_ok = true, .expensive_alu_ok = true };
      NIR_PASS(_, nir, nir_opt_peephole_select, &opt);
      NIR_PASS(_, nir, nir_opt_cse);
      NIR_PASS(_, nir, nir_opt_dce);
   }
   if (abi && lowering.isam_bindings && reuse_air_components(nir)) {
      pass_mask |= UINT64_C(1) << PASS_REUSE_AIR_COMPONENTS;
      struct ir3_optimize_options opt = {0};
      ir3_optimize_loop(compiler, &opt, nir);
   }
   if (abi && lowering.isam_bindings && !nir->info.shared_size &&
       nir_shader_alu_pass(nir, factor_tap_offsets, nir_metadata_control_flow, NULL)) {
      pass_mask |= UINT64_C(1) << PASS_FACTOR_TAP_OFFSETS;
      /* Expose single-row tables to NIR small constant encoding. */
      NIR_PASS(_, nir, nir_split_array_vars, nir_var_function_temp);
      nir_shader_alu_pass(nir, fold_masked_subtract, nir_metadata_control_flow, NULL);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_cse);
      NIR_PASS(_, nir, nir_opt_dce);
   }
   if (abi && lowering.isam_bindings && reuse_packed_taps(nir, lowering.isam_bindings)) {
      pass_mask |= UINT64_C(1) << PASS_REUSE_PACKED_TAPS;
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_opt_cse);
      NIR_PASS(_, nir, nir_opt_dce);
   }
   if (abi && lowering.isam_bindings)
      schedule_air_options(nir, lowering.isam_bindings);
   if (abi && lowering.isam_bindings &&
       nir_shader_alu_pass(nir, fold_clamped_uint, nir_metadata_control_flow, NULL)) {
      pass_mask |= UINT64_C(1) << PASS_FOLD_CLAMPED_UINT;
      early_packed_word(nir, lowering.isam_bindings);
      NIR_PASS(_, nir, nir_opt_cse);
      NIR_PASS(_, nir, nir_opt_dce);
   }
   if (abi && (compaction || has_atomic_reduction(nir)) &&
       nir_shader_alu_pass(nir, fold_masked_subtract, nir_metadata_control_flow, NULL)) {
      NIR_PASS(_, nir, nir_opt_cse);
      NIR_PASS(_, nir, nir_opt_dce);
   }
   if (abi && lowering.isam_bindings &&
       nir_shader_intrinsics_pass(nir, fold_branch_word_zero, nir_metadata_control_flow, NULL)) {
      pass_mask |= UINT64_C(1) << PASS_FOLD_BRANCH_WORD_ZERO;
      NIR_PASS(_, nir, nir_opt_cse);
      NIR_PASS(_, nir, nir_opt_dce);
   }
   unsigned wave = info.threadsize_base;
   if (nir->info.shared_size &&
       nir_shader_alu_pass(nir, fold_lane_limit, nir_metadata_control_flow, &wave)) {
      pass_mask |= UINT64_C(1) << PASS_FOLD_LANE_LIMIT;
      linear = true;
      struct ir3_optimize_options opt = {0};
      ir3_optimize_loop(compiler, &opt, nir);
   }
   if (abi && nir->info.shared_size && lowering.isam_bindings && share_tile_outputs(nir)) {
      pass_mask |= UINT64_C(1) << PASS_SHARE_TILE_OUTPUTS;
      if (!abi->rt_count &&
          nir_shader_intrinsics_pass(nir, fold_buffer_kind, nir_metadata_control_flow,
                                     &(struct buffer_kind_fold){ .bind_offsets = bind_offsets }))
         pass_mask |= UINT64_C(1) << PASS_FOLD_BUFFER_KIND;
      struct ir3_optimize_options opt = {0};
      ir3_optimize_loop(compiler, &opt, nir);
   }
   /* Keep the tuned schedules for vote tiles and register/shared splits. */
   if (abi && !abi->rt_count && !compaction && lowering.air_roots.size &&
       (!nir->info.shared_size || (nir->info.uses_control_barrier && !plan.count)) &&
       nir_shader_intrinsics_pass(nir, fold_buffer_kind, nir_metadata_control_flow,
                                  &(struct buffer_kind_fold){ .narrow = true, .bind_offsets = bind_offsets })) {
      pass_mask |= UINT64_C(1) << PASS_FOLD_BUFFER_KIND;
      struct ir3_optimize_options opt = {0};
      ir3_optimize_loop(compiler, &opt, nir);
      bool folded = nir_shader_alu_pass(nir, narrow_span, nir_metadata_control_flow, NULL);
      folded |= nir_shader_alu_pass(nir, fold_masked_subtract, nir_metadata_control_flow, NULL);
      if (folded) {
         NIR_PASS(_, nir, nir_opt_dce);
         NIR_PASS(_, nir, nir_opt_cse);
      }
   }
   if (abi && !compaction &&
       nir_shader_intrinsics_pass(nir, air_global_offset, nir_metadata_control_flow, NULL)) {
      pass_mask |= UINT64_C(1) << PASS_AIR_GLOBAL_OFFSET;
      const nir_load_store_vectorize_options vec = {
         .modes = nir_var_mem_global,
         .callback = join_air_globals,
      };
      NIR_PASS(_, nir, nir_opt_load_store_vectorize, &vec);
      NIR_PASS(_, nir, nir_opt_dce);
   }
   if (abi && !abi->rt_count && !compaction && !nir->info.shared_size && loops->form != KEEP_LOOPS) {
      const struct air_streams streams = {lowering.isam_bindings, lowering.writes, lowering.air_storage.idx};
      struct ir3_optimize_options opt = {0};
      /* ir3 unrolls the loops too, but after this. */
      if (stream_loops(nir, &streams))
         ir3_optimize_loop(compiler, &opt, nir);
      if (check_streams_once(nir, &streams)) {
         pass_mask |= UINT64_C(1) << PASS_STREAMS;
         ir3_optimize_loop(compiler, &opt, nir);
      }
   }
   if (abi && !abi->rt_count && !nir->info.shared_size &&
       !bind_offsets && vector_copy(nir, lowering.isam_bindings, lowering.writes, wave)) {
      pass_mask |= UINT64_C(1) << PASS_VECTOR_COPY;
      struct ir3_optimize_options opt = {0};
      ir3_optimize_loop(compiler, &opt, nir);
      nir_opt_sink(nir, nir_move_alu);
      linear = true;
   }
   if (abi && nir_shader_alu_pass(nir, fold_saturated_inf, nir_metadata_control_flow, NULL)) {
      pass_mask |= UINT64_C(1) << PASS_FOLD_SATURATED_INF;
      struct ir3_optimize_options opt = {0};
      ir3_optimize_loop(compiler, &opt, nir);
      share_air_arithmetic(nir);
   }
   if (nir->info.shared_size && settle_thread_checks(nir, info.threadsize_base)) {
      pass_mask |= UINT64_C(1) << PASS_SETTLE_THREAD_CHECKS;
      struct ir3_optimize_options opt = {0};
      ir3_optimize_loop(compiler, &opt, nir);
   }
   if (nir->info.shared_size) {
      struct hash_table *ranges = _mesa_pointer_hash_table_create(NULL);
      const bool stored = nir_shader_intrinsics_pass(nir, store_tile_field, nir_metadata_control_flow, ranges);
      ralloc_free(ranges);
      if (stored) {
         pass_mask |= UINT64_C(1) << PASS_TILE_HALVES;
         struct ir3_optimize_options opt = {0};
         ir3_optimize_loop(compiler, &opt, nir);
      }
   }
   if (nir->info.shared_size && drop_idle_barriers(nir, info.threadsize_base)) {
      pass_mask |= UINT64_C(1) << PASS_IDLE_BARRIERS;
      struct ir3_optimize_options opt = {0};
      ir3_optimize_loop(compiler, &opt, nir);
   }
   if (compiler->has_shfl && nir->info.shared_size && read_tile_rows(nir, info.threadsize_base)) {
      pass_mask |= UINT64_C(1) << PASS_TILE_ROWS;
      /* The cells a thread keeps of a tile for nobody. */
      if (drop_unread_elements(nir))
         pass_mask |= UINT64_C(1) << PASS_UNREAD_ELEMENTS;
      struct ir3_optimize_options opt = {0};
      ir3_optimize_loop(compiler, &opt, nir);
   }
   /* Only the full-mask whole-grid variant can acquire new descriptor
    * requirements. Partial masks, grid slabs and the streaming fallback
    * must always accept the original ranges. */
   nir_shader *variants[2] = {0};
   uint8_t prefixes[2][PIANO_DIRECT_BINDINGS] = {0};
   if (abi && lowering.isam_bindings && allowed_isam == UINT32_MAX && part == PIANO_GRID_WHOLE) {
      nir_shader *joined = nir_shader_clone(NULL, nir);
      bool changed = join_adjacent_words(joined, lowering.isam_bindings, prefixes[0]);
      changed |= early_branch_tap(joined, lowering.isam_bindings);
      changed |= reuse_middle_word(joined, lowering.isam_bindings);
      /* Price the longer live ranges of speculative read-only loads
       * against both the ordinary and the adjacent-word variants. */
      memcpy(prefixes[1], prefixes[0], sizeof(prefixes[0]));
      struct air_prefix requirements = {lowering.isam_bindings, prefixes[1]};
      nir_shader *early = nir_shader_clone(NULL, joined);
      bool folded = nir_shader_alu_pass(early, fold_vector_check, nir_metadata_control_flow, &requirements);
      folded |= nir_shader_alu_pass(early, fold_first_word, nir_metadata_control_flow, &lowering.isam_bindings);
      folded |= nir_shader_alu_pass(early, fold_prefix_size, nir_metadata_control_flow, &requirements);
      if (folded || changed) {
         if (folded) {
            NIR_PASS(_, early, nir_opt_constant_folding);
            NIR_PASS(_, early, nir_opt_dead_cf);
         }
         NIR_PASS(_, early, nir_opt_cse);
         NIR_PASS(_, early, nir_opt_dce);
         if (nir_shader_intrinsics_pass(early, promote_prefix, nir_metadata_control_flow, &requirements)) {
            if (nir_shader_alu_pass(early, fold_prefix_size, nir_metadata_control_flow, &requirements)) {
               NIR_PASS(_, early, nir_opt_constant_folding);
               NIR_PASS(_, early, nir_opt_dead_cf);
            }
            NIR_PASS(_, early, nir_opt_cse);
            NIR_PASS(_, early, nir_opt_dce);
            share_air_arithmetic(early);
            variants[1] = early;
         }
      }
      if (!variants[1])
         ralloc_free(early);
      if (nir_shader_alu_pass(joined, fold_first_word, nir_metadata_control_flow, &lowering.isam_bindings)) {
         NIR_PASS(_, joined, nir_opt_constant_folding);
         NIR_PASS(_, joined, nir_opt_dead_cf);
         changed = true;
      }
      if (changed) {
         NIR_PASS(_, joined, nir_opt_cse);
         NIR_PASS(_, joined, nir_opt_dce);
         variants[0] = joined;
      } else {
         ralloc_free(joined);
      }
   }
   const bool write_disasm = dump_isa;
   struct ir3_shader_variant *trial = NULL;
   struct ir3_shader *candidate = NULL;
   out->writes_3d_image = writes_3d_image(nir);
   uint64_t trips[LOOP_DEPTHS] = {0};
   if (loops->taken || loops->form == KEEP_LOOPS) {
      nir_function_impl *impl = nir_shader_get_entrypoint(nir);
      nir_metadata_require(impl, nir_metadata_loop_analysis, nir_var_all, (int)true);
      loop_trips(&impl->body, 0, 1, trips);
   }
   v = compile_compute_variant(compiler, nir, &options, linear, write_disasm, &shader);
   nir = NULL; /* owned by shader */
   *error = "ir3 compilation or assembly failed";
   if (!v || !v->bin || !v->info.size) {
      for (unsigned i = 0; i < ARRAY_SIZE(variants); i++)
         ralloc_free(variants[i]);
      goto done;
   }
   int selected_trial = -1;
   for (unsigned i = 0; i < ARRAY_SIZE(variants); i++) {
      nir_shader *joined = variants[i];
      if (!joined)
         continue;
      trial = compile_compute_variant(compiler, joined, &options, linear, write_disasm, &candidate);
      /* Scheduling and register allocation see the longer component live
       * ranges. Price those after assembly, before publishing any metadata. */
      if (trial && trial->bin && trial->info.size && trial->instrlen <= v->instrlen &&
          (!i || trial->info.sstall + trial->info.systall <= v->info.sstall + v->info.systall) &&
          trial->info.max_reg <= v->info.max_reg && trial->info.max_half_reg <= v->info.max_half_reg &&
          trial->info.max_waves >= v->info.max_waves && trial->pvtmem_size <= v->pvtmem_size &&
          trial->info.subgroup_size == v->info.subgroup_size &&
          trial->info.double_threadsize == v->info.double_threadsize &&
          trial->shared_size == v->shared_size && !trial->num_samp && !ir3_shader_num_uavs(trial) &&
          !trial->bindless_ubo && ir3_const_state(trial)->driver_params_ubo.size <= 16 &&
          ir3_shader_branchstack_hw(trial) <= ir3_shader_branchstack_hw(v)) {
         /* A prefix can shrink an unrolled tile below the instruction
          * cache limit without reducing the tile's UCHE working set.
          * Keep the faster binary and its actual length, but preserve
          * the pre-promotion drain for single-resident exports. */
         if (i && straight_exports && v->instrlen > info.props.instr_cache_size &&
             trial->instrlen <= info.props.instr_cache_size)
            out->drain_tile_exports = true;
         SWAP(v, trial);
         SWAP(shader, candidate);
         memcpy(out->isam_prefix_words, prefixes[i], sizeof(prefixes[i]));
         selected_trial = (int)i;
      }
      ralloc_free(trial);
      ir3_shader_destroy(candidate);
   }
   if (selected_trial == 0)
      pass_mask |= UINT64_C(1) << PASS_ADJACENT_WORDS;
   else if (selected_trial == 1)
      pass_mask |= UINT64_C(1) << PASS_PREFIX_PROMOTE;

   const struct ir3_const_state *cs = ir3_const_state(v);
   *error = "ir3 variant requires unsupported descriptor state";
   if (v->num_samp || ir3_shader_num_uavs(v) || v->bindless_ubo ||
       ((!abi || !abi->descriptor_count) &&
        (v->bindless_samp || v->bindless_ibo || (v->bindless_tex && !lowering.isam_bindings))))
      goto done;
   *error = "ir3 variant requires unsupported driver parameters or subgroup size";
   if (cs->driver_params_ubo.size > 16 || v->info.subgroup_size != info.threadsize_base)
      goto done;
   *error = "ir3 private memory exceeds the Gen8 item-size field";
   if (v->pvtmem_size > 65536)
      goto done;

   if (loops->taken || loops->form == KEEP_LOOPS)
      loops->accesses = private_accesses(v, trips);
   loops->waves = v->info.max_waves;
   if (loops->accesses >= loops->below || (loops->above && loops->waves <= loops->above))
      goto done;

   *error = "shader binary allocation failed";
   out->binary = malloc(v->info.size);
   if (!out->binary)
      goto done;
   memcpy(out->binary, v->bin, v->info.size);
   out->binary_bytes = v->info.size;
   out->instruction_units = v->instrlen;
   out->instruction_cache_units = info.props.instr_cache_size;
   out->subgroup_size = v->info.subgroup_size;
   memcpy(out->local, v->local_size, sizeof(out->local));
   out->bindings = lowering.bindings;
   out->writes = lowering.writes;
   for (unsigned i = 0; i < PIANO_DIRECT_BINDINGS; ++i) {
      uint32_t bit = 1u << i;
      if (lowering.opaque & bit)
         out->intervals.root[i] = UINT8_MAX;
      else if ((lowering.bindings & bit) && !out->intervals.root[i])
         out->unused_bindings |= bit; /* descriptor size query only */
   }
   out->isam_bindings = lowering.isam_bindings;
   out->isam_byte_bindings = lowering.isam_bindings & lowering.byte_reads;
   out->storage_dwords = lowering.air_storage.size;
   out->root_dwords = lowering.air_roots.size;
   out->constlen = v->constlen;
   out->constant_data_offset = v->info.constant_data_offset;
   out->constant_data_bytes = v->constant_data_size;
   out->argument_dwords = lowering.arguments.size;
   out->air_data_dwords = lowering.air_data.size;
   out->region_offset = lowering.region_offset;
   out->constant_ubo = cs->consts_ubo.idx;
   out->driver_ubo = cs->driver_params_ubo.idx;
   out->driver_dwords = cs->driver_params_ubo.size;
   out->shared_bytes = v->shared_size;
   out->branchstack = ir3_shader_branchstack_hw(v);
   out->full_regs = v->info.max_reg + 1;
   out->half_regs = v->info.max_half_reg + 1;
   out->workgroup_id = ir3_find_sysval_regid(v, SYSTEM_VALUE_WORKGROUP_ID);
   out->local_id = ir3_find_sysval_regid(v, SYSTEM_VALUE_LOCAL_INVOCATION_ID);
   out->double_threadsize = v->info.double_threadsize;
   out->supports_double_threadsize = info.props.supports_double_threadsize;
   out->merged_regs = v->mergedregs;
   out->early_preamble = v->early_preamble;
   out->round_robin = v->cs.round_robin_mode;
   out->linear_dispatch = v->cs.force_linear_dispatch;
   out->physical_spirv = physical;
   out->uses_root_table = abi && (lowering.arguments.size || lowering.air_roots.size);
   out->uses_ray_intersection = v->info.uses_ray_intersection;
   out->blas_slots = blas_slots;
   out->tlas_slots = tlas_slots;
   out->uses_air_blob = lowering.blob_bytes && lowering.air_data.size > PIANO_DIRECT_AIR_BLOB_DWORD;
   out->bindless_textures = v->bindless_tex;
   out->bindless_samplers = v->bindless_samp;
   out->bindless_images = v->bindless_ibo;
   if (v->pvtmem_size) {
      out->private_item_units = util_next_power_of_two(DIV_ROUND_UP(v->pvtmem_size, 512));
      out->private_per_wave = v->pvtmem_per_wave;
   }
   if (dump_isa) {
      const uint64_t variant_key =
         piano_direct_variant_hash(chip_id, words, count, entry, metal_entry, abi,
                                   allowed_isam, part, v->local_size);
      dump_compiled_variant(variant_key, entry, v, &compiler_options, &options, &info,
                            out, abi, allowed_isam, part, pass_mask);
   }
   *error = NULL;
   result = 0;

done:
   if (spec)
      vtn_free_specialization(spec);
   ralloc_free(v);
   if (shader)
      ir3_shader_destroy(shader);
   ralloc_free(nir);
   ir3_compiler_destroy(compiler);
   glsl_type_singleton_decref();
   return result;
}

static ALWAYS_INLINE int
compile_grid_loops(uint32_t chip_id, uint64_t uche_trap,
                   const uint32_t *words, size_t count, const char *entry,
                   const char *metal_entry,
                   const struct piano_direct_air_abi *abi, uint32_t allowed_isam,
                   enum piano_grid_part part, struct piano_direct_shader *out,
                   const char **error, bool dump_isa)
{
   struct asked_loops loops = {.below = UINT64_MAX}, first = {0};
   int kept = -1; /* what *out holds */
   for (;;) {
      struct piano_direct_shader shader;
      const char *refusal;
      const enum loop_form form = loops.form;
      /* Taken as it is, not only where it fits more waves than the first. */
      const bool whole = form == UNROLL || (form == KEEP_TURNS && !loops.above);
      const int result = compile_grid_partition(chip_id, uche_trap, words, count, entry, metal_entry, abi,
                                                allowed_isam, part, &shader, &refusal, dump_isa, &loops);
      if (form == UNROLL)
         first = loops;
      if (form == UNROLL || !result) {
         free(form == UNROLL ? NULL : out->binary);
         *out = shader;
         *error = refusal;
         kept = result;
      }

      if (form == UNROLL && loops.counted && (result || loops.accesses)) {
         /* Too much for the registers, or for ir3: go on as if the turns were not known. */
         loops = (struct asked_loops){.form = KEEP_TURNS, .below = UINT64_MAX};
      } else if (whole && !result && loops.taken && loops.accesses) {
         loops = (struct asked_loops){.form = KEEP_LOOPS, .below = loops.accesses};
      } else if (first.counted && first.waves < BUSY_WAVES && !whole == !!result && form < KEEP_TURNS) {
         enum loop_form next = form + 1;
         next += next == KEEP_STEPS && !first.steps;
         next += next == KEEP_MOVES && !first.shared;
         loops = (struct asked_loops){.form = next, .below = 1, .above = first.waves};
      } else {
         return kept;
      }
   }
}

static ATTRIBUTE_NOINLINE int
compile_grid_with_capture(uint32_t chip_id, uint64_t uche_trap,
                          const uint32_t *words, size_t count, const char *entry,
                          const char *metal_entry,
                          const struct piano_direct_air_abi *abi, uint32_t allowed_isam,
                          enum piano_grid_part part, struct piano_direct_shader *out,
                          const char **error)
{
   return compile_grid_loops(chip_id, uche_trap, words, count, entry, metal_entry,
                             abi, allowed_isam, part, out, error, true);
}

int
piano_direct_compile_grid_partition_entry(uint32_t chip_id, uint64_t uche_trap,
                                          const uint32_t *words, size_t count, const char *entry,
                                          const char *metal_entry,
                                          const struct piano_direct_air_abi *abi, uint32_t allowed_isam,
                                          enum piano_grid_part part, struct piano_direct_shader *out,
                                          const char **error)
{
   if (piano_direct_dump_isa_enabled())
      return compile_grid_with_capture(chip_id, uche_trap, words, count, entry, metal_entry,
                                       abi, allowed_isam, part, out, error);
   return compile_grid_loops(chip_id, uche_trap, words, count, entry, metal_entry,
                             abi, allowed_isam, part, out, error, false);
}

int
piano_direct_compile_grid_partition(uint32_t chip_id, uint64_t uche_trap,
                                    const uint32_t *words, size_t count, const char *entry,
                                    const struct piano_direct_air_abi *abi, uint32_t allowed_isam,
                                    enum piano_grid_part part, struct piano_direct_shader *out,
                                    const char **error)
{
   return piano_direct_compile_grid_partition_entry(chip_id, uche_trap, words, count, entry, NULL, abi,
                                                    allowed_isam, part, out, error);
}

int
piano_direct_compile(uint32_t chip_id, uint64_t uche_trap,
                     const uint32_t *words, size_t count, const char *entry,
                     struct piano_direct_shader *out, const char **error)
{
   return piano_direct_compile_grid_partition(chip_id, uche_trap, words, count, entry,
                                              NULL, UINT32_MAX, PIANO_GRID_WHOLE, out, error);
}

int
piano_direct_compile_air_spirv(uint32_t chip_id, uint64_t uche_trap,
                              const uint32_t *words, size_t count, const char *entry,
                              const struct piano_direct_air_abi *abi,
                              struct piano_direct_shader *out, const char **error)
{
   return piano_direct_compile_grid_partition(chip_id, uche_trap, words, count, entry,
                                              abi, UINT32_MAX, PIANO_GRID_WHOLE, out, error);
}

int
piano_direct_compile_masked_storage(uint32_t chip_id, uint64_t uche_trap,
                                    const uint32_t *words, size_t count, const char *entry,
                                    const struct piano_direct_air_abi *abi, uint32_t allowed_isam,
                                    struct piano_direct_shader *out, const char **error)
{
   return piano_direct_compile_grid_partition(chip_id, uche_trap, words, count, entry,
                                              abi, allowed_isam, PIANO_GRID_WHOLE, out, error);
}

int
piano_direct_compile_global_storage(uint32_t chip_id, uint64_t uche_trap,
                                    const uint32_t *words, size_t count, const char *entry,
                                    const struct piano_direct_air_abi *abi,
                                    struct piano_direct_shader *out, const char **error)
{
   return piano_direct_compile_grid_partition(chip_id, uche_trap, words, count, entry,
                                              abi, 0, PIANO_GRID_WHOLE, out, error);
}
