// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_SDPA_H
#define BAREMETAL_SDPA_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Tensor element format for scaled dot-product attention. All formats
// accumulate Q*K^T, online softmax statistics, and P*V strictly in float32.
typedef enum bm_sdpa_dtype {
    BM_SDPA_F32 = 0,
    BM_SDPA_F16 = 1,
    BM_SDPA_BF16 = 2,
} bm_sdpa_dtype;

// Execution path chosen by bm_sdpa_plan_make.
typedef enum bm_sdpa_mode {
    BM_SDPA_MODE_PREFILL = 0,
    BM_SDPA_MODE_DECODE = 1,
} bm_sdpa_mode;

// Shape and options for scaled dot-product attention on contiguous row-major
// 4D buffers:
//   Q, O: [batch, heads_q,  seq_q,  head_dim]
//   K, V: [batch, heads_kv, seq_kv, head_dim]
//
// Constraints:
// - batch, heads_q, heads_kv, seq_q, seq_kv must all be non-zero.
// - heads_q must be a positive multiple of heads_kv (GQA ratio >= 1).
// - head_dim must be 64 or 128.
// - scale must be finite and strictly positive (typically 1 / sqrt(head_dim)).
// - When causal != 0, seq_kv >= seq_q is required; query index i attends to
//   key indices j <= i + (seq_kv - seq_q) (bottom-right KV-cache alignment,
//   so seq_q == seq_kv gives j <= i and seq_q == 1 attends to 0 .. seq_kv-1).
typedef struct bm_sdpa_desc {
    uint32_t batch;
    uint32_t heads_q;
    uint32_t heads_kv;
    uint32_t seq_q;
    uint32_t seq_kv;
    uint32_t head_dim;
    float scale;
    int causal;
    bm_sdpa_dtype dtype;
} bm_sdpa_desc;

// Kernel geometry, split-KV configuration, and required buffer byte lengths
// computed from a validated bm_sdpa_desc.
typedef struct bm_sdpa_plan {
    bm_sdpa_mode mode;
    uint32_t block_q;
    uint32_t block_kv;
    uint32_t simdgroups;
    uint32_t splits;
    uint32_t gqa_tile;
    uint32_t grid_mode;
    size_t q_bytes;
    size_t kv_bytes;
    size_t o_bytes;
    size_t scratch_bytes;
} bm_sdpa_plan;

typedef struct bm_sdpa_engine bm_sdpa_engine;

// Validates desc and computes the execution plan and minimum buffer byte
// lengths for contiguous K/V ([batch, heads_kv, seq_kv, head_dim]).
// plan_out may be NULL when only validation is needed.
bm_status bm_sdpa_plan_make(const bm_sdpa_desc *desc, bm_sdpa_plan *plan_out);

// Validates desc and kv_stride, computing the execution plan and minimum
// buffer byte lengths for strided K/V ([batch, heads_kv, kv_stride, head_dim])
// where only positions [0, desc->seq_kv) are read.
// Passing kv_stride == 0 selects the contiguous stride desc->seq_kv; non-zero
// kv_stride must satisfy desc->seq_kv <= kv_stride <= INT32_MAX.
// plan_out may be NULL when only validation is needed.
bm_status bm_sdpa_plan_make_strided(const bm_sdpa_desc *desc,
                                    uint32_t kv_stride,
                                    bm_sdpa_plan *plan_out);

// Creates a Metal SDPA engine backed purely by custom Metal shaders (no MPS,
// MPSGraph, or Accelerate compute). device and queue are bridged id<MTLDevice>
// and id<MTLCommandQueue> handles; either or both may be NULL to use the
// system default Metal device and a newly created command queue.
bm_status bm_sdpa_create(void *device, void *queue, bm_sdpa_engine **out);

// Releases an engine created by bm_sdpa_create. Passing NULL is a no-op.
void bm_sdpa_free(bm_sdpa_engine *engine);

// Compiles and caches the Metal compute pipeline(s) and private scratch
// storage required for desc so subsequent encode/run calls perform neither
// shader compilation nor buffer allocation.
bm_status bm_sdpa_prepare(bm_sdpa_engine *engine, const bm_sdpa_desc *desc);

// Encodes scaled dot-product attention into command_buffer (bridged
// id<MTLCommandBuffer>) without committing or waiting. q_buf, k_buf, v_buf,
// and o_buf are bridged id<MTLBuffer> handles whose lengths must meet or
// exceed plan.q_bytes, plan.kv_bytes, plan.kv_bytes, and plan.o_bytes.
bm_status bm_sdpa_encode(bm_sdpa_engine *engine, void *command_buffer,
                         const bm_sdpa_desc *desc, void *q_buf, void *k_buf,
                         void *v_buf, void *o_buf);

// Strided variant of bm_sdpa_encode for K/V buffers laid out as
// [batch, heads_kv, kv_stride, head_dim] (kv_stride == 0 uses desc->seq_kv).
// Only [0, desc->seq_kv) per KV head is read; trailing slots [seq_kv,
// kv_stride) are never accessed. k_buf and v_buf lengths must meet or exceed
// the kv_bytes reported by bm_sdpa_plan_make_strided.
bm_status bm_sdpa_encode_strided(bm_sdpa_engine *engine, void *command_buffer,
                                 const bm_sdpa_desc *desc, uint32_t kv_stride,
                                 void *q_buf, void *k_buf, void *v_buf,
                                 void *o_buf);

// Encodes, commits, and waits for SDPA on the engine's command queue.
// When gpu_ns_out is non-NULL, waits for command buffer completion and writes
// (GPUEndTime - GPUStartTime) * 1e9 when available (0.0 otherwise).
// When gpu_ns_out is NULL, waits via a Metal shared event with a 60-second
// timeout.
bm_status bm_sdpa_run(bm_sdpa_engine *engine, const bm_sdpa_desc *desc,
                      void *q_buf, void *k_buf, void *v_buf, void *o_buf,
                      double *gpu_ns_out);

// Strided variant of bm_sdpa_run for K/V buffers laid out as
// [batch, heads_kv, kv_stride, head_dim] (kv_stride == 0 uses desc->seq_kv).
bm_status bm_sdpa_run_strided(bm_sdpa_engine *engine, const bm_sdpa_desc *desc,
                              uint32_t kv_stride, void *q_buf, void *k_buf,
                              void *v_buf, void *o_buf, double *gpu_ns_out);

// ---------------------------------------------------------------------------
// PagedAttention & Quantized (Int8 / Q4) KV-Cache FlashDecoding
// ---------------------------------------------------------------------------

// Storage format for paged K/V caches ([num_blocks, heads_kv, block_size, ...]).
// All formats accumulate Q*K^T, online softmax statistics, P*V, and split-KV
// merges strictly in float32. Quantized formats dequantize on the fly under
// MTLMathModeSafe with bit-exact parity to Apple MPSGraph dequantizeTensor.
typedef enum bm_sdpa_kv_format {
    // Matches desc.dtype (FP32 / FP16 / BF16):
    //   K_cache, V_cache: [num_blocks, heads_kv, block_size, head_dim]
    //   group_size must be 0, has_zeros must be 0, scales/zeros NULL.
    BM_SDPA_KV_NATIVE = 0,
    // Per-group 8-bit quantized KV cache (group_size in {32, 64, head_dim}):
    //   has_zeros == 0 (symmetric signed int8_t):
    //     K_cache, V_cache: int8_t  [num_blocks, heads_kv, block_size, head_dim]
    //     K_scales, V_scales: fp16  [num_blocks, heads_kv, block_size, ng]
    //     K_zeros, V_zeros: NULL
    //     Dequant: (half)(scale * (half)(int8_t)q)
    //   has_zeros != 0 (affine unsigned uint8_t):
    //     K_cache, V_cache: uint8_t [num_blocks, heads_kv, block_size, head_dim]
    //     K_scales, V_scales: fp16  [num_blocks, heads_kv, block_size, ng]
    //     K_zeros, V_zeros: uint8_t [num_blocks, heads_kv, block_size, ng]
    //     Dequant: (half)(scale * (half)((int)q - (int)zp))
    BM_SDPA_KV_I8 = 1,
    // Per-group packed 4-bit quantized KV cache (group_size in {32, 64, head_dim}):
    //   K_cache, V_cache: packed uint4 (low nibble=even d, high nibble=odd d)
    //                     [num_blocks, heads_kv, block_size, head_dim / 2] bytes
    //   K_scales, V_scales: fp16 [num_blocks, heads_kv, block_size, ng]
    //   K_zeros, V_zeros: NULL when has_zeros == 0 (zp = 0); when has_zeros != 0,
    //                     linearly packed uint4 (low nibble=even group, high=odd)
    //                     (((num_blocks * heads_kv * block_size * ng) + 1) / 2) bytes
    //   Dequant: (half)(scale * (half)((int)q - (int)zp))
    BM_SDPA_KV_Q4 = 2,
} bm_sdpa_kv_format;

// Descriptor for zero-copy split-KV PagedAttention with per-sequence variable
// context lengths seq_lens[batch] (each clamped to [0, max_seq_kv]) and
// indirect physical page table block_tables[batch, max_blocks_per_seq].
//
// Constraints:
// - batch, heads_q, heads_kv, max_seq_kv, num_blocks must be non-zero.
// - seq_q must be in [1, 16] (single-token or speculative/tree decode).
// - heads_q must be a positive multiple of heads_kv (GQA ratio >= 1).
// - head_dim must be 64 or 128; block_size must be 16 or 32.
// - max_blocks_per_seq must be >= ceil(max_seq_kv / block_size).
// - max_seq_kv, num_blocks, max_blocks_per_seq must be <= INT32_MAX.
// - scale must be finite and strictly positive.
// - BM_SDPA_KV_NATIVE supports FP32/FP16/BF16 with group_size == 0 and
//   has_zeros == 0. BM_SDPA_KV_I8 and BM_SDPA_KV_Q4 support FP16/BF16 Q/O
//   with group_size in {32, 64, head_dim} (dividing head_dim).
// - When causal != 0, query qi in [0, seq_q) of sequence b attends to keys
//   j <= qi + (seq_len - seq_q) (bottom-right alignment; seq_q == 1 attends
//   to all [0, seq_len)). Unreferenced pages and trailing slots [seq_len,
//   block_end) are never read; out-of-range block_tables entries (>= num_blocks)
//   are safely skipped; seq_len == 0 yields clean zero output.
typedef struct bm_sdpa_paged_desc {
    uint32_t batch;
    uint32_t heads_q;
    uint32_t heads_kv;
    uint32_t seq_q;
    uint32_t max_seq_kv;
    uint32_t head_dim;
    uint32_t block_size;
    uint32_t num_blocks;
    uint32_t max_blocks_per_seq;
    uint32_t group_size;
    float scale;
    int causal;
    bm_sdpa_dtype dtype;
    bm_sdpa_kv_format kv_format;
    int has_zeros;
} bm_sdpa_paged_desc;

// Execution plan and overflow-checked byte lengths for bm_sdpa_paged_*.
typedef struct bm_sdpa_paged_plan {
    uint32_t simdgroups;
    uint32_t splits;
    uint32_t gqa_tile;
    uint32_t q_pack;
    uint32_t num_groups;
    size_t q_bytes;
    size_t o_bytes;
    size_t k_cache_bytes;
    size_t v_cache_bytes;
    size_t k_scale_bytes;
    size_t v_scale_bytes;
    size_t k_zero_bytes;
    size_t v_zero_bytes;
    size_t block_table_bytes;
    size_t seq_lens_bytes;
    size_t scratch_bytes;
} bm_sdpa_paged_plan;

// Bridged id<MTLBuffer> handles for bm_sdpa_paged_encode and bm_sdpa_paged_run.
// k_scales/v_scales may be NULL for BM_SDPA_KV_NATIVE; k_zeros/v_zeros may be
// NULL whenever has_zeros == 0.
typedef struct bm_sdpa_paged_buffers {
    void *q;
    void *k_cache;
    void *v_cache;
    void *k_scales;
    void *v_scales;
    void *k_zeros;
    void *v_zeros;
    void *block_tables;
    void *seq_lens;
    void *o;
} bm_sdpa_paged_buffers;

// Validates desc and computes the paged split-KV execution plan and exact
// minimum buffer byte lengths. plan_out may be NULL for validation only.
bm_status bm_sdpa_paged_plan_make(const bm_sdpa_paged_desc *desc,
                                  bm_sdpa_paged_plan *plan_out);

// Pre-compiles and caches Metal compute pipelines and private scratch storage
// for paged attention so subsequent encode/run calls perform neither shader
// compilation nor buffer allocation. Thread-safe on shared engine handles.
bm_status bm_sdpa_paged_prepare(bm_sdpa_engine *engine,
                                const bm_sdpa_paged_desc *desc);

// Encodes paged FlashDecoding into command_buffer (bridged id<MTLCommandBuffer>)
// without committing or waiting. Validates all required buffer handles and
// lengths against plan_out from bm_sdpa_paged_plan_make. Thread-safe.
bm_status bm_sdpa_paged_encode(bm_sdpa_engine *engine, void *command_buffer,
                               const bm_sdpa_paged_desc *desc,
                               const bm_sdpa_paged_buffers *bufs);

// Encodes, commits, and waits for paged FlashDecoding on engine's command queue.
// When gpu_ns_out is non-NULL, waits for completion and writes GPU duration in
// nanoseconds; when NULL, waits via the engine's shared event (60s timeout).
// Thread-safe across concurrent callers sharing an engine handle.
bm_status bm_sdpa_paged_run(bm_sdpa_engine *engine,
                            const bm_sdpa_paged_desc *desc,
                            const bm_sdpa_paged_buffers *bufs,
                            double *gpu_ns_out);

// Host helper: quantizes IEEE binary16 paged KV tensor
// [num_blocks, heads_kv, block_size, head_dim] into BM_SDPA_KV_I8 format.
// When has_zeros == 0, packs symmetric signed int8_t into dst_q and ignores
// dst_zeros_u8 (may be NULL). When has_zeros != 0, packs affine uint8_t into
// dst_q and uint8_t zero-points into dst_zeros_u8.
bm_status bm_sdpa_quantize_kv_i8(uint32_t num_blocks, uint32_t heads_kv,
                                 uint32_t block_size, uint32_t head_dim,
                                 uint32_t group_size, int has_zeros,
                                 const uint16_t *src_f16, uint8_t *dst_q,
                                 uint16_t *dst_scales_f16,
                                 uint8_t *dst_zeros_u8);

// Host helper: dequantizes BM_SDPA_KV_I8 pages back to IEEE binary16, matching
// Apple MPSGraph dequantizeTensor(Int8/UInt8 -> Float16) bit for bit.
bm_status bm_sdpa_dequantize_kv_i8(uint32_t num_blocks, uint32_t heads_kv,
                                   uint32_t block_size, uint32_t head_dim,
                                   uint32_t group_size, int has_zeros,
                                   const uint8_t *src_q,
                                   const uint16_t *src_scales_f16,
                                   const uint8_t *src_zeros_u8,
                                   uint16_t *dst_f16);

// Host helper: quantizes IEEE binary16 paged KV tensor
// [num_blocks, heads_kv, block_size, head_dim] into BM_SDPA_KV_Q4 format
// (packed uint4 low=even, high=odd). When has_zeros != 0, packs uint4
// zero-points linearly into dst_zeros_u4; when has_zeros == 0, uses zp = 0
// (symmetric non-negative) and dst_zeros_u4 may be NULL.
bm_status bm_sdpa_quantize_kv_q4(uint32_t num_blocks, uint32_t heads_kv,
                                 uint32_t block_size, uint32_t head_dim,
                                 uint32_t group_size, int has_zeros,
                                 const uint16_t *src_f16, uint8_t *dst_q_u4,
                                 uint16_t *dst_scales_f16,
                                 uint8_t *dst_zeros_u4);

// Host helper: dequantizes BM_SDPA_KV_Q4 pages back to IEEE binary16, matching
// Apple MPSGraph dequantizeTensor(UInt4 -> Float16) bit for bit.
bm_status bm_sdpa_dequantize_kv_q4(uint32_t num_blocks, uint32_t heads_kv,
                                   uint32_t block_size, uint32_t head_dim,
                                   uint32_t group_size, int has_zeros,
                                   const uint8_t *src_q_u4,
                                   const uint16_t *src_scales_f16,
                                   const uint8_t *src_zeros_u4,
                                   uint16_t *dst_f16);

#ifdef __cplusplus
}
#endif

#endif
