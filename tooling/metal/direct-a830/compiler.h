/* SPDX-License-Identifier: MIT */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
   PIANO_DIRECT_BINDINGS = 31,
   /* The texture slots of a tile function's color attachments, the last eight. */
   PIANO_DIRECT_TILE_TEXTURE = 120,
   PIANO_DIRECT_ARGUMENT_UBO = 1,
   PIANO_DIRECT_AIR_UBO = 2,
   PIANO_DIRECT_AIR_STORAGE_UBO = 3,
   PIANO_DIRECT_AIR_ROOT_UBO = 4,
   PIANO_DIRECT_STORAGE_SET = 1,
   PIANO_DIRECT_AIR_PUSH_BYTES = 128,
   PIANO_DIRECT_AIR_BLOB_DWORD = PIANO_DIRECT_AIR_PUSH_BYTES / 4,
   PIANO_DIRECT_LOOKUP_DWORD = PIANO_DIRECT_AIR_BLOB_DWORD + 4,
   PIANO_DIRECT_LOOKUP_COUNT = 4,
   /* The dispatch's view-class row: linear-view bits, then ASTC LDR/sRGB result-clamp bits. */
   PIANO_DIRECT_LINEAR_VIEWS_DWORD = PIANO_DIRECT_LOOKUP_DWORD + 4 * PIANO_DIRECT_LOOKUP_COUNT,
   PIANO_DIRECT_AIR_DATA_DWORDS = PIANO_DIRECT_LINEAR_VIEWS_DWORD + 4,
};

enum piano_direct_spec_kind {
   PIANO_DIRECT_SPEC_FIXED,
   PIANO_DIRECT_SPEC_LOCAL_X,
   PIANO_DIRECT_SPEC_LOCAL_Y,
   PIANO_DIRECT_SPEC_LOCAL_Z,
   PIANO_DIRECT_SPEC_FLAT_LOCAL,
   PIANO_DIRECT_SPEC_REGION,
   PIANO_DIRECT_SPEC_THREADGROUP_LENGTH,
   PIANO_DIRECT_SPEC_TEXTURE_ALPHA,
   PIANO_DIRECT_SPEC_SAMPLER_STATE,
   /* For imageblock dimensions, spec.index is the byte size of one cell. */
   PIANO_DIRECT_SPEC_IMAGEBLOCK_WIDTH,
   PIANO_DIRECT_SPEC_IMAGEBLOCK_HEIGHT,
   /* The render area of a tile function's pass. */
   PIANO_DIRECT_SPEC_RENDER_AREA_WIDTH,
   PIANO_DIRECT_SPEC_RENDER_AREA_HEIGHT,
};

struct piano_direct_spec {
   uint32_t id;
   uint32_t value;
   uint32_t kind;
   uint32_t index;
   uint32_t mask;
};

/* The value of a PIANO_DIRECT_SPEC_SAMPLER_STATE constant of `mask` for the bound sampler's word
 * (sampler_word()). A kernel reads the filters (bits 1 and 2) beside the pixel-coordinate bit (0)
 * only to tell a nearest pixel sampler. Under that mask every normalized sampler is one state, 0,
 * which the pipeline's own program is compiled for: its filter must not cost a variant. */
static inline uint32_t
piano_direct_sampler_state(uint32_t word, uint32_t mask)
{
   return mask == 7 && !(word & 1) ? 0 : word & mask;
}

enum piano_direct_descriptor_flags {
   PIANO_DIRECT_TEX_SAMPLED = 1,
   PIANO_DIRECT_TEX_STORAGE = 2,
   PIANO_DIRECT_TEX_SAMPLER = 4,
   PIANO_DIRECT_TEX_WRITE = 8,
   PIANO_DIRECT_TEX_INTEGER_SAMPLER = 16,
   /* Added to the per-dispatch copy, included in the native cache key. */
   PIANO_DIRECT_TEX_BGR_XR = 32,
   PIANO_DIRECT_TEX_BGRA_XR = 64,
   PIANO_DIRECT_TEX_XR_SRGB = 128,
   /* Logical set 1, interleaved by image/sampler class after fixed slots. */
   PIANO_DIRECT_TEX_HEAP = 256,
   /* Synthetic SSBO. heap_index selects its address/length row in AIR data. */
   PIANO_DIRECT_LOOKUP = 512,
   /* A runtime sampler without a texture of its own (a separate or heap sampler): its linear
    * twin (tex::without_cubic) takes the next slot, in the heap the next class of the element.
    * A sample through it adds the bit of its paired texture's slot in the dispatch's
    * linear-view set (PIANO_DIRECT_LINEAR_VIEWS_DWORD): bit k where slot k holds a sampled view
    * without the cubic filter, so cubic filtering is decided per sampled pair. */
   PIANO_DIRECT_TEX_LINEAR_TWIN = 1024,
};

enum piano_direct_sample_type {
   PIANO_DIRECT_TEX_FLOAT,
   PIANO_DIRECT_TEX_SINT,
   PIANO_DIRECT_TEX_UINT,
};

struct piano_direct_descriptor {
   uint32_t binding;
   uint32_t heap_index;
   uint32_t flags;
   uint32_t texture_slot;
   uint32_t sample_type;
   uint32_t sampler_slot;
   uint32_t sampler_state;
   uint32_t min_lod_bits, max_lod_bits;
   uint32_t storage_levels; // StorageTextureLevelViews array length, zero for ordinary bindings.
};

enum piano_direct_push_kind {
   PIANO_DIRECT_PUSH_TEXTURE_LEVELS,
   PIANO_DIRECT_PUSH_TEXTURE_INTEGER_CHANNELS,
   PIANO_DIRECT_PUSH_TEXTURE_ALPHA,
   PIANO_DIRECT_PUSH_SAMPLER_STATE,
   PIANO_DIRECT_PUSH_BIND_OFFSET, /* of slot `index`: zero in a shader without bind_offsets for it */
   PIANO_DIRECT_PUSH_EXECUTION_STATUS,
   PIANO_DIRECT_PUSH_GUEST_BASE,
   PIANO_DIRECT_PUSH_RENDER_AREA, /* index 0: the layers of a mesh draw's pass; 1: its viewports */
};

struct piano_direct_push_word {
   uint32_t offset;
   uint32_t kind;
   uint32_t index;
   uint32_t mask;
};

struct piano_direct_rt_slot {
   uint32_t set;
   uint32_t binding;
   uint32_t slot;
   uint32_t kind;
};

struct piano_direct_air_abi {
   uint32_t bindings;
   uint32_t writes;
   uint32_t root_offset; /* UINT32_MAX if unused */
   uint32_t region_offset; /* UINT32_MAX if unused */
   uint32_t threadgroup_mask;
   uint32_t static_threadgroup_bytes;
   uint32_t blob_binding; /* UINT32_MAX if unused */
   const uint8_t *blob;
   size_t blob_bytes;
   const struct piano_direct_spec *specs;
   size_t spec_count;
   const struct piano_direct_descriptor *descriptors;
   size_t descriptor_count;
   const struct piano_direct_push_word *push_words;
   size_t push_word_count;
   const struct piano_direct_rt_slot *rt_slots;
   size_t rt_count;
   /* Indexed by Metal slot. Zero means physical, otherwise SPIR-V binding + 1. */
   uint32_t storage_bindings[PIANO_DIRECT_BINDINGS];
   /* The slots a dispatch may bind at an address that is no multiple of four. Their range starts at
    * the word below, and the shader adds the one to three bytes left over: a push word of a
    * descriptor slot, the last field of a physical slot's root entry. Both are zero, and compiled as
    * zero, for every other slot. The translator leaves this zero; the engine asks for the variant. */
   uint32_t bind_offsets;
};

/* A bounded postorder expression graph. References are one-based. Zero
 * denotes no memory operation and UINT8_MAX a failed proof. Each node
 * computes an inclusive range of unsigned values, except that the final
 * ACCESS adds the byte width to produce an exclusive upper bound. */
enum piano_interval_op {
   PIANO_CONSTANT, PIANO_LOCAL_ID, PIANO_GROUP_ID, PIANO_GROUP_COUNT,
   PIANO_PUSH_WORD, PIANO_INLINE_WORD, PIANO_ADD, PIANO_MUL, PIANO_SHL,
   PIANO_SHR, PIANO_MAX, PIANO_UNION, PIANO_MASK, PIANO_OR, PIANO_MIN, PIANO_BELOW, PIANO_INTERSECT, PIANO_ACCESS,
   PIANO_SUB, PIANO_CHECKED_WORD,
};
enum { PIANO_INTERVAL_TERMS = 128 };
struct piano_interval_term {
   uint32_t value;
   uint8_t op, a, b, aux;
};
struct piano_direct_intervals {
   uint8_t root[PIANO_DIRECT_BINDINGS];
   uint8_t count;
   struct piano_interval_term terms[PIANO_INTERVAL_TERMS];
};

struct piano_direct_shader {
   void *binary;
   uint32_t binary_bytes;
   uint32_t instruction_units;
   uint32_t instruction_cache_units;
   uint32_t subgroup_size;
   uint16_t local[3];
   uint8_t private_item_units; /* 512-byte units */
   uint8_t private_per_wave;
   uint32_t bindings;
   uint32_t writes;
   uint32_t isam_bindings;
   uint32_t isam_byte_bindings; /* containing words require whole-word views */
   uint32_t storage_dwords;
   uint32_t root_dwords;
   uint32_t constlen;
   uint32_t constant_data_offset;
   uint32_t constant_data_bytes;
   uint32_t argument_dwords;
   uint32_t air_data_dwords;
   uint32_t region_offset;
   int32_t constant_ubo;
   int32_t driver_ubo;
   uint32_t driver_dwords;
   uint32_t shared_bytes;
   uint32_t branchstack;
   uint32_t full_regs;
   uint32_t half_regs;
   uint32_t workgroup_id;
   uint32_t local_id;
   uint8_t double_threadsize;
   uint8_t supports_double_threadsize;
   uint8_t merged_regs;
   uint8_t early_preamble;
   uint8_t round_robin;
   uint8_t linear_dispatch;
   uint8_t writes_3d_image; /* stores to a 3D or array image */
   uint8_t physical_spirv;
   uint8_t uses_root_table;
   uint8_t uses_ray_intersection;
   uint32_t blas_slots;
   uint32_t tlas_slots;
   uint8_t uses_air_blob;
   uint8_t bindless_textures;
   uint8_t bindless_samplers;
   uint8_t bindless_images;
   uint32_t unused_bindings;
   struct piano_direct_intervals intervals;
   /* Minimum complete dwords for unconditional vector reads, by Metal slot. */
   uint8_t isam_prefix_words[PIANO_DIRECT_BINDINGS];
   uint8_t partition_axis; /* one-based, zero for indivisible grids */
   uint8_t drain_tile_exports; /* preserve the pre-promotion CS boundary */
};

struct piano_direct_driver_params {
   uint32_t words[16];
};

int piano_direct_compile(uint32_t chip_id, uint64_t uche_trap,
                         const uint32_t *words, size_t count, const char *entry,
                         struct piano_direct_shader *out, const char **error);
int piano_direct_compile_air_spirv(uint32_t chip_id, uint64_t uche_trap,
                                  const uint32_t *words, size_t count, const char *entry,
                                  const struct piano_direct_air_abi *abi,
                                  struct piano_direct_shader *out, const char **error);
int piano_direct_compile_masked_storage(uint32_t chip_id, uint64_t uche_trap,
                                        const uint32_t *words, size_t count, const char *entry,
                                        const struct piano_direct_air_abi *abi, uint32_t allowed_isam,
                                        struct piano_direct_shader *out, const char **error);
/* One process-wide choice for both native cache keys and lowering. */
bool piano_direct_pack_tile_payload_enabled(void);
bool piano_direct_fold_tile_exports_enabled(void);
/* Default on; PIANO_DIRECT_MPS_GEMM=0 keeps the translated MPS shaders. */
bool piano_direct_mps_gemm_enabled(void);
/* True for the two MetalPerformanceShaders FP32 matrix-multiply entry names. */
bool piano_direct_mps_gemm_entry(const char *metal_entry);
enum piano_grid_part { PIANO_GRID_WHOLE, PIANO_GRID_PREFIX, PIANO_GRID_LAST };
int piano_direct_compile_grid_partition(uint32_t chip_id, uint64_t uche_trap,
                                        const uint32_t *words, size_t count, const char *entry,
                                        const struct piano_direct_air_abi *abi, uint32_t allowed_isam,
                                        enum piano_grid_part part, struct piano_direct_shader *out, const char **error);
/* Same, naming the Metal function a translated SPIR-V entry came from (NULL
 * for logical SPIR-V). Only the MPS GEMM recognition reads that name. */
int piano_direct_compile_grid_partition_entry(uint32_t chip_id, uint64_t uche_trap,
                                              const uint32_t *words, size_t count, const char *entry,
                                              const char *metal_entry,
                                              const struct piano_direct_air_abi *abi, uint32_t allowed_isam,
                                              enum piano_grid_part part, struct piano_direct_shader *out, const char **error);
int piano_direct_compile_global_storage(uint32_t chip_id, uint64_t uche_trap,
                                        const uint32_t *words, size_t count, const char *entry,
                                        const struct piano_direct_air_abi *abi,
                                        struct piano_direct_shader *out, const char **error);
typedef int (*piano_direct_air_consumer)(void *context, const uint32_t *words,
                                        size_t count, const char *entry,
                                        const struct piano_direct_air_abi *abi);
struct piano_direct_function_constant {
   uint32_t index;
   uint32_t metal_data_type;
   const uint8_t *bytes;
   size_t length;
   const char *name;
   size_t name_length;
};

struct piano_argument_spec {
   uint32_t data_type, index, count, alignment;
};
struct piano_argument_layout {
   const void *layout;
   uint64_t bytes, alignment;
};
struct piano_argument_layout piano_argument_layout(
   const struct piano_argument_spec *specs, size_t count,
   const void *input, size_t bytes, const char *entry, uint32_t index,
   const struct piano_direct_function_constant *constants, size_t constant_count);
uint32_t piano_argument_texture_flags(uint32_t format);
void piano_argument_release(const void *layout);
bool piano_argument_place(const void *layout, uint32_t index, bool constant,
                          uint64_t *offset, struct piano_argument_layout *nested);

struct piano_direct_reflected_binding {
   uint32_t type, access, index, data_type, texture_type, array_length;
   uint64_t alignment, data_size;
   bool used, argument, depth;
};

bool piano_direct_compute_reflection(const void *library, size_t length, const char *entry,
                                   const struct piano_direct_function_constant *constants, size_t constant_count,
                                   void *context, void (*visit)(void *, const void *, size_t,
                                                        const struct piano_direct_reflected_binding *));
struct piano_direct_linked_function {
   const uint8_t *input;
   size_t bytes;
   const char *entry;
   const char *specialized_name;
   const struct piano_direct_function_constant *constants;
   size_t constant_count;
   uint32_t visibility;
};
bool piano_direct_dynamic_library(const void *input, size_t bytes, bool validate, void *context,
                                  void (*visit)(void *, const void *, size_t));
/* The scan between a mesh draw's object and mesh dispatches, or the pass that reads an indirect draw's object grid:
   SPIR-V, entry "main", with the work, status, arguments and records buffers at bindings 0 to 3. */
bool piano_direct_mesh_pass(bool object_arguments, void *context, void (*visit)(void *, const uint32_t *, size_t));
/* What a shader decodes of a rasterization rate map whose picture is as large as the screen: the bytes written, or with no
   `out` their number. 0: no such map. */
size_t piano_direct_rate_map(uint32_t width, uint32_t height, uint32_t layers, uint8_t *out, size_t capacity);
uint32_t piano_direct_function_word(const struct piano_direct_linked_function *linked, size_t count,
                                    const struct piano_direct_linked_function *candidate);
struct piano_direct_compute_info {
   uint32_t static_threadgroup_bytes;
   uint32_t max_total_threads;
   uint32_t thread_execution_width;
   /* Of an object or mesh function, zero for any other: its payload, in bytes and in words of an object
      threadgroup's slot of the work buffer; and one mesh threadgroup's words of records, its mesh type's
      vertices and primitives, and the indices of one primitive. */
   uint32_t payload_bytes, payload_words;
   uint32_t group_words, vertices, primitives, corners;
};
struct piano_direct_compute_caps {
   uint32_t shared_bytes;
   uint32_t native_subgroup_size;
   uint32_t max_subgroups;
};
struct piano_direct_compute_caps piano_direct_compute_capabilities(uint32_t chip_id);
int piano_direct_linked_air_info(const uint8_t *input, size_t bytes, const char *entry, bool raytracing,
                                 const struct piano_direct_function_constant *constants, size_t constant_count,
                                 const struct piano_direct_linked_function *linked, size_t linked_count,
                                 uint32_t max_threads, struct piano_direct_compute_caps caps,
                                 struct piano_direct_compute_info *info,
                                 char *error, size_t capacity);
int piano_direct_translate_air(const uint8_t *input, size_t bytes, const char *entry,
                               const uint32_t local[3], bool raytracing,
                               const struct piano_direct_function_constant *constants, size_t constant_count,
                               piano_direct_air_consumer consume,
                               void *context, char *error, size_t capacity);
int piano_direct_translate_linked_air(const uint8_t *input, size_t bytes, const char *entry,
                                      const uint32_t local[3], bool raytracing,
                                      const struct piano_direct_function_constant *constants, size_t constant_count,
                                      const struct piano_direct_linked_function *linked, size_t linked_count,
                                      struct piano_direct_compute_caps caps,
                                      piano_direct_air_consumer consume,
                                      void *context, char *error, size_t capacity);
struct piano_direct_driver_params piano_direct_compute_params(const uint32_t groups[3],
                                                               uint32_t subgroup);

#ifdef __cplusplus
}
#endif
