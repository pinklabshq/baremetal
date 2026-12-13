// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_TRANSFORMER_H
#define BAREMETAL_TRANSFORMER_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/mlops.h>
#include <baremetal/qgemm.h>
#include <baremetal/sdpa.h>
#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// End-to-end quantized pre-norm Llama-3 / Qwen Transformer layer (W4A16):
//   1. h1       = RMSNorm(x, norm_attn_w, eps)
//   2. Q, K, V  = W4A16(h1, W_qkv)
//   3. Q, K     = RoPE(Q, K, pos_offset..pos_offset+seq_q-1), append K, V to KV cache
//   4. attn_out = Causal GQA SDPA(Q, K_active, V_active, 1 / sqrt(head_dim))
//   5. o_out    = W4A16(transpose(attn_out), W_o)
//   6. res_mid  = x + o_out;  h2 = RMSNorm(res_mid, norm_ffn_w, eps)
//   7. gate, up = W4A16(h2, W_gate_up);  ffn_mid = SiLU(gate) * up
//   8. out      = res_mid + W4A16(ffn_mid, W_down)
//
// Activations, norm weights, and KV cache are IEEE-754 binary16 (FP16).
// Weights use blockwise 4-bit W4A16 layout (see baremetal/qgemm.h) with fused
// row-wise W_qkv [hidden_dim + 2*heads_kv*head_dim, hidden_dim] and fused
// W_gate_up [2*intermediate_dim, hidden_dim]. All reductions, rotations,
// softmax statistics, nonlinearities, matmuls, and residual adds accumulate
// strictly in float32 before converting to binary16 on store.

typedef enum bm_transformer_mode {
    // Selects single-command-buffer GPU for decode and short prefill, and
    // whole-machine GPU + CPU SME2 hybrid above the measured prefill crossover
    // when all buffers use shared memory.
    BM_TRANSFORMER_AUTO = 0,
    // Pure single-command-buffer Metal GPU execution (accepts shared or private
    // MTLBuffers).
    BM_TRANSFORMER_GPU = 1,
    // Whole-machine Metal GPU + CPU SME2 hybrid execution (requires
    // MTLStorageModeShared on every input, weight, cache, and output buffer).
    BM_TRANSFORMER_HETERO = 2,
} bm_transformer_mode;

typedef struct bm_transformer_w4a16_desc {
    uint32_t hidden_dim;
    uint32_t intermediate_dim;
    uint32_t heads_q;
    uint32_t heads_kv;
    uint32_t head_dim;
    uint32_t group_size;
    uint32_t max_seq_len;
    float eps;
    float rope_theta;
    bm_rope_layout rope_layout;
    int has_zeros;
} bm_transformer_w4a16_desc;

// Bridged id<MTLBuffer> handles for one layer's weights. When desc.has_zeros is
// 0, every *_z pointer must be NULL; when 1, every *_z pointer must be valid.
typedef struct bm_transformer_w4a16_weights {
    void *norm_attn_w;
    void *norm_ffn_w;
    void *qkv_w;
    void *qkv_s;
    void *qkv_z;
    void *o_w;
    void *o_s;
    void *o_z;
    void *gate_up_w;
    void *gate_up_s;
    void *gate_up_z;
    void *down_w;
    void *down_s;
    void *down_z;
} bm_transformer_w4a16_weights;

typedef struct bm_transformer_w4a16 bm_transformer_w4a16;

// Validates a layer descriptor. Returns BM_OK on success or BM_ERR_ARG /
// BM_ERR_RANGE on invalid dimensions, unsupported parameters, or byte overflow.
bm_status bm_transformer_w4a16_desc_check(const bm_transformer_w4a16_desc *desc);

// Concatenates two row-major W4A16 weight matrices [n_a, k] and [n_b, k]
// row-wise into [n_a + n_b, k], linearly bit-repacking zeros_u4 across odd
// nibble boundaries when z_a, z_b, and z_out are non-NULL. Output buffers must
// not overlap input buffers.
bm_status bm_transformer_w4a16_concat_weights(
    uint32_t n_a, uint32_t n_b, uint32_t k, uint32_t group_size,
    const uint8_t *w_a, const uint16_t *s_a, const uint8_t *z_a,
    const uint8_t *w_b, const uint16_t *s_b, const uint8_t *z_b,
    uint8_t *w_out, uint16_t *s_out, uint8_t *z_out);

// Creates a W4A16 Transformer layer engine. device and queue are bridged
// id<MTLDevice> and id<MTLCommandQueue> handles; either or both may be NULL to
// use the default Metal device and a new command queue.
bm_status bm_transformer_w4a16_create(void *device, void *queue,
                                      const bm_transformer_w4a16_desc *desc,
                                      bm_transformer_w4a16 **out, char *message,
                                      size_t message_size);

// Releases an engine created by bm_transformer_w4a16_create. Accepts NULL.
void bm_transformer_w4a16_free(bm_transformer_w4a16 *layer);

// Pre-allocates intermediate scratch buffers, precomputes RoPE cos/sin tables
// up to pos_offset + seq_q, and pre-compiles all GPU and hetero pipelines so
// subsequent timed encode/run calls perform neither allocation nor compilation.
bm_status bm_transformer_w4a16_prepare(bm_transformer_w4a16 *layer,
                                       uint32_t seq_q, uint32_t pos_offset,
                                       bm_transformer_mode mode, char *message,
                                       size_t message_size);

// Encodes the entire Transformer layer into command_buffer (bridged
// id<MTLCommandBuffer>) on the Metal GPU without committing or waiting.
// x_buf and out_buf have shape [seq_q, hidden_dim] FP16 (out_buf may alias
// x_buf); k_cache_buf and v_cache_buf have shape [heads_kv, max_seq_len,
// head_dim] FP16 and are updated at positions [pos_offset, pos_offset + seq_q).
bm_status bm_transformer_w4a16_encode(
    bm_transformer_w4a16 *layer, void *command_buffer,
    const bm_transformer_w4a16_weights *weights, void *x_buf, void *k_cache_buf,
    void *v_cache_buf, void *out_buf, uint32_t seq_q, uint32_t pos_offset);

// Executes the entire Transformer layer in the requested mode and waits for
// completion. When gpu_ns_out is non-NULL, writes total measured Metal GPU
// execution duration in nanoseconds to *gpu_ns_out. Rejects MTLStorageModePrivate
// buffers on all operands with BM_ERR_ARG in BM_TRANSFORMER_HETERO mode.
bm_status bm_transformer_w4a16_run(bm_transformer_w4a16 *layer,
                                   const bm_transformer_w4a16_weights *weights,
                                   void *x_buf, void *k_cache_buf,
                                   void *v_cache_buf, void *out_buf,
                                   uint32_t seq_q, uint32_t pos_offset,
                                   bm_transformer_mode mode,
                                   double *gpu_ns_out);

// ---------------------------------------------------------------------------
// Paged & Quantized (Int8 / Q4) KV-Cache & Continuous-Batching Decode Path
// ---------------------------------------------------------------------------

// Descriptor for single-command-buffer paged and/or quantized KV-cache layer
// execution across batch independent sequences (total active tokens M =
// batch * seq_q).
//
// Constraints:
// - batch >= 1; seq_q in [1, 16]; batch * seq_q must not overflow uint32_t.
// - 1 <= max_seq_kv <= layer_desc.max_seq_len.
// - block_size must be 16 or 32; num_blocks in [1, INT32_MAX].
// - max_blocks_per_seq >= ceil(max_seq_kv / block_size) and <= INT32_MAX.
// - kv_format == BM_SDPA_KV_NATIVE requires kv_group_size == 0 and
//   kv_has_zeros == 0.
// - kv_format in {BM_SDPA_KV_I8, BM_SDPA_KV_Q4} requires kv_group_size in
//   {32, 64, head_dim} dividing head_dim and kv_has_zeros in {0, 1}.
typedef struct bm_transformer_w4a16_paged_kv_desc {
    uint32_t batch;
    uint32_t seq_q;
    uint32_t max_seq_kv;
    uint32_t block_size;
    uint32_t num_blocks;
    uint32_t max_blocks_per_seq;
    bm_sdpa_kv_format kv_format;
    uint32_t kv_group_size;
    int kv_has_zeros;
} bm_transformer_w4a16_paged_kv_desc;

// Bridged id<MTLBuffer> handles for one layer's paged KV-cache pool and shared
// batch metadata.
// - k_cache, v_cache: paged pools sized per bm_sdpa_paged_plan_make
//   ([num_blocks, heads_kv, block_size, ...] in BM_SDPA_KV_{NATIVE,I8,Q4}).
// - k_scales, v_scales: FP16 [num_blocks, heads_kv, block_size, ng] for
//   BM_SDPA_KV_I8 / BM_SDPA_KV_Q4; must be NULL for BM_SDPA_KV_NATIVE.
// - k_zeros, v_zeros: uint8 (I8) or linearly packed uint4 (Q4) zero-points
//   when kv_has_zeros == 1; must be NULL when kv_has_zeros == 0.
// - block_tables: uint32_t [batch, max_blocks_per_seq] physical block IDs.
//   Out-of-range block IDs (>= num_blocks) are safely skipped on GPU without
//   out-of-bounds reads or writes.
// - seq_lens: uint32_t [batch] post-append sequence length per sequence b
//   (clamped to [0, max_seq_kv]). For query qi in [0, seq_q), logical KV slot
//   is kv_pos = (int)sl - (int)seq_q + (int)qi; slots with kv_pos < 0 are
//   skipped cleanly.
// - pos_offsets: optional uint32_t [batch] explicit per-sequence RoPE starting
//   position (token qi uses RoPE position pos_offsets[b] + qi, clamped to
//   < max_seq_len). When NULL, RoPE uses the derived KV slot position kv_pos
//   (or 0 when kv_pos < 0).
typedef struct bm_transformer_w4a16_paged_kv_buffers {
    void *k_cache;
    void *v_cache;
    void *k_scales;
    void *v_scales;
    void *k_zeros;
    void *v_zeros;
    void *block_tables;
    void *seq_lens;
    void *pos_offsets;
} bm_transformer_w4a16_paged_kv_buffers;

// Validates paged against layer_desc and optionally fills plan_out with the
// exact minimum per-layer KV pool and metadata byte lengths.
bm_status bm_transformer_w4a16_paged_kv_desc_check(
    const bm_transformer_w4a16_desc *layer_desc,
    const bm_transformer_w4a16_paged_kv_desc *paged,
    bm_sdpa_paged_plan *plan_out);

// Pre-allocates scratch buffers for M = batch * seq_q tokens, precomputes RoPE
// cos/sin tables up to max_seq_kv, and pre-compiles all paged KV and W4A16
// Metal pipelines so subsequent paged_encode/paged_run calls perform neither
// allocation nor shader compilation. Thread-safe on shared layer handles.
bm_status bm_transformer_w4a16_paged_prepare(
    bm_transformer_w4a16 *layer,
    const bm_transformer_w4a16_paged_kv_desc *paged, char *message,
    size_t message_size);

// Encodes the full W4A16 Transformer layer with fused RoPE + paged/quantized
// KV-cache append + PagedAttention into command_buffer without committing or
// waiting. x_buf and out_buf have shape [batch * seq_q, hidden_dim] FP16
// (row-major [batch, seq_q, hidden_dim]; out_buf may alias x_buf). Thread-safe.
bm_status bm_transformer_w4a16_paged_encode(
    bm_transformer_w4a16 *layer, void *command_buffer,
    const bm_transformer_w4a16_weights *weights,
    const bm_transformer_w4a16_paged_kv_buffers *kv, void *x_buf, void *out_buf,
    const bm_transformer_w4a16_paged_kv_desc *paged);

// Executes the paged/quantized KV-cache Transformer layer on the engine's
// command queue and waits for completion. When gpu_ns_out is non-NULL, writes
// measured Metal GPU execution duration in nanoseconds to *gpu_ns_out.
// Thread-safe across concurrent callers sharing a layer handle.
bm_status bm_transformer_w4a16_paged_run(
    bm_transformer_w4a16 *layer, const bm_transformer_w4a16_weights *weights,
    const bm_transformer_w4a16_paged_kv_buffers *kv, void *x_buf, void *out_buf,
    const bm_transformer_w4a16_paged_kv_desc *paged, double *gpu_ns_out);

#ifdef __cplusplus
}
#endif

#endif
