// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_TRANSFORMER_BITNET_H
#define BAREMETAL_TRANSFORMER_BITNET_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/bitnet.h>
#include <baremetal/mlops.h>
#include <baremetal/sdpa.h>
#include <baremetal/status.h>
#include <baremetal/transformer.h>

#ifdef __cplusplus
extern "C" {
#endif

// End-to-end BitNet b1.58 pre-norm Llama-3 / Qwen ternary Transformer layer:
//   1. (a1_q, s1)   = Quant(RMSNorm(x, norm_attn_w, eps), act_mode)
//   2. qkv_f32      = BitNet(a1_q, s1, W_qkv_pos, W_qkv_neg, qkv_scale)
//   3. Q, K         = RoPE(Q, K, pos_offset..pos_offset+seq_q-1), append K, V
//   4. attn_out     = Causal GQA SDPA(Q, K_active, V_active, 1 / sqrt(D))
//   5. (a_o_q, s_o) = Quant(OptSubLN(transpose(attn_out), attn_sub_norm_w, eps), act_mode)
//   6. o_f32        = BitNet(a_o_q, s_o, W_o_pos, W_o_neg, o_scale)
//   7. res_mid      = x + o_f32;
//      (a2_q, s2)   = Quant(RMSNorm(res_mid, norm_ffn_w, eps), act_mode)
//   8. gu_f32       = BitNet(a2_q, s2, W_gu_pos, W_gu_neg, gate_up_scale)
//   9. (a_d_q, s_d) = Quant(OptSubLN(SiLU(gate) * up, ffn_sub_norm_w, eps), act_mode)
//  10. down_f32     = BitNet(a_d_q, s_d, W_down_pos, W_down_neg, down_scale)
//  11. out          = res_mid + down_f32 (supports out == x)
//
// Per-token symmetric absmax quantization maps each float32 row v to signed
// integers in [-127, +127] (BM_BITNET_A8) or [-7, +7] (BM_BITNET_A4) using
// IEEE nearest-even conversion (rint on Metal, vcvtnq_s32_f32 on ARM64 NEON) with
// scale = max(|v|) / qmax (0 when the row is identically zero).
//
// Input/output activations, norm weights, and KV cache are IEEE-754 binary16
// (FP16). Ternary weights use 2-bit (w_pos, w_neg) bit-planes (see
// baremetal/bitnet.h) with fused row-wise W_qkv [H + 2*Hkv*D, H] and W_gate_up
// [2*I, H]. All reductions, scales, rotations, softmax statistics, nonlinearities,
// and residual additions accumulate strictly in float32 (ternary dots in exact
// int32 scaled in float32).

typedef struct bm_transformer_bitnet_desc {
    uint32_t hidden_dim;
    uint32_t intermediate_dim;
    uint32_t heads_q;
    uint32_t heads_kv;
    uint32_t head_dim;
    uint32_t max_seq_len;
    float eps;
    float rope_theta;
    bm_rope_layout rope_layout;
    bm_bitnet_act_mode act_mode;
    int has_sub_norm;
} bm_transformer_bitnet_desc;

// Bridged id<MTLBuffer> handles for one BitNet b1.58 layer's weights plus
// optional host int32_t per-row weight sums (for W1.58A4 CPU SME2 BMOPA;
// computed automatically when NULL) and finite float32 weight scales.
// When desc.has_sub_norm is 0, attn_sub_norm_w and ffn_sub_norm_w must be
// NULL; when 1, both must be valid FP16 buffers ([H] and [I] respectively).
typedef struct bm_transformer_bitnet_weights {
    void *norm_attn_w;
    void *norm_ffn_w;
    void *attn_sub_norm_w;
    void *ffn_sub_norm_w;
    void *qkv_pos;
    void *qkv_neg;
    const int32_t *qkv_wsum;
    float qkv_scale;
    void *o_pos;
    void *o_neg;
    const int32_t *o_wsum;
    float o_scale;
    void *gate_up_pos;
    void *gate_up_neg;
    const int32_t *gate_up_wsum;
    float gate_up_scale;
    void *down_pos;
    void *down_neg;
    const int32_t *down_wsum;
    float down_scale;
} bm_transformer_bitnet_weights;

typedef struct bm_transformer_bitnet bm_transformer_bitnet;

// Validates a BitNet b1.58 Transformer layer descriptor. Returns BM_OK on
// success or BM_ERR_ARG / BM_ERR_RANGE on invalid parameters or byte overflow.
bm_status bm_transformer_bitnet_desc_check(
    const bm_transformer_bitnet_desc *desc);

// Concatenates two row-major ternary bit-plane weight matrices [n_a, k] and
// [n_b, k] row-wise into [n_a + n_b, k], masking unused high tail bits past k
// and optionally concatenating per-row int32_t weight sums when wsum_a,
// wsum_b, and wsum_out are all non-NULL. Output buffers must not overlap input
// buffers or each other.
bm_status bm_transformer_bitnet_concat_weights(
    uint32_t n_a, uint32_t n_b, uint32_t k, const uint32_t *pos_a,
    const uint32_t *neg_a, const int32_t *wsum_a, const uint32_t *pos_b,
    const uint32_t *neg_b, const int32_t *wsum_b, uint32_t *pos_out,
    uint32_t *neg_out, int32_t *wsum_out);

// Creates a BitNet b1.58 Transformer layer engine. device and queue are bridged
// id<MTLDevice> and id<MTLCommandQueue> handles; either or both may be NULL to
// use the default Metal device and a new command queue.
bm_status bm_transformer_bitnet_create(void *device, void *queue,
                                       const bm_transformer_bitnet_desc *desc,
                                       bm_transformer_bitnet **out,
                                       char *message, size_t message_size);

// Releases an engine created by bm_transformer_bitnet_create. Accepts NULL.
void bm_transformer_bitnet_free(bm_transformer_bitnet *layer);

// Pre-allocates intermediate scratch buffers, precomputes RoPE cos/sin tables
// up to pos_offset + seq_q, and pre-compiles all GPU and hetero pipelines so
// subsequent timed encode/run calls perform neither allocation nor compilation.
// Returns BM_OK immediately when seq_q == 0 (with pos_offset <= max_seq_len)
// and BM_ERR_RANGE when pos_offset + seq_q > max_seq_len.
bm_status bm_transformer_bitnet_prepare(bm_transformer_bitnet *layer,
                                        uint32_t seq_q, uint32_t pos_offset,
                                        bm_transformer_mode mode, char *message,
                                        size_t message_size);

// Encodes the entire BitNet b1.58 Transformer layer into command_buffer
// (bridged id<MTLCommandBuffer>) on the Metal GPU without committing or
// waiting. Accepts both MTLStorageModeShared and MTLStorageModePrivate buffers.
// x_buf and out_buf have shape [seq_q, hidden_dim] FP16 (out_buf may alias
// x_buf); k_cache_buf and v_cache_buf have shape [heads_kv, max_seq_len,
// head_dim] FP16 and are updated at [pos_offset, pos_offset + seq_q).
bm_status bm_transformer_bitnet_encode(
    bm_transformer_bitnet *layer, void *command_buffer,
    const bm_transformer_bitnet_weights *weights, void *x_buf,
    void *k_cache_buf, void *v_cache_buf, void *out_buf, uint32_t seq_q,
    uint32_t pos_offset);

// Executes the entire BitNet b1.58 Transformer layer in the requested mode and
// waits for completion. When gpu_ns_out is non-NULL, writes total measured
// Metal GPU execution duration in nanoseconds to *gpu_ns_out (0.0 when a path
// completes purely on CPU). In BM_TRANSFORMER_HETERO mode, rejects any
// MTLStorageModePrivate operand buffer with BM_ERR_ARG; in BM_TRANSFORMER_AUTO
// mode, private buffers fall back cleanly to BM_TRANSFORMER_GPU.
bm_status bm_transformer_bitnet_run(
    bm_transformer_bitnet *layer, const bm_transformer_bitnet_weights *weights,
    void *x_buf, void *k_cache_buf, void *v_cache_buf, void *out_buf,
    uint32_t seq_q, uint32_t pos_offset, bm_transformer_mode mode,
    double *gpu_ns_out);

// ---------------------------------------------------------------------------
// Paged & Quantized (Int8 / Q4) KV-Cache & Continuous-Batching Layer Path
// ---------------------------------------------------------------------------

// Unified paged KV descriptor and buffer structs shared with W4A16 layers so
// callers manage one common paged KV pool layout across model families.
typedef bm_transformer_w4a16_paged_kv_desc bm_transformer_bitnet_paged_kv_desc;
typedef bm_transformer_w4a16_paged_kv_buffers
    bm_transformer_bitnet_paged_kv_buffers;

// Validates paged against layer_desc and optionally fills plan_out with the
// exact minimum per-layer KV pool and metadata byte lengths.
bm_status bm_transformer_bitnet_paged_kv_desc_check(
    const bm_transformer_bitnet_desc *layer_desc,
    const bm_transformer_bitnet_paged_kv_desc *paged,
    bm_sdpa_paged_plan *plan_out);

// Pre-allocates scratch buffers for M = batch * seq_q tokens, precomputes RoPE
// cos/sin tables up to max_seq_kv, and pre-compiles all paged KV, BitNet, and
// SDPA Metal pipelines so subsequent paged_encode/paged_run calls perform
// neither allocation nor shader compilation. Thread-safe on shared handles.
bm_status bm_transformer_bitnet_paged_prepare(
    bm_transformer_bitnet *layer,
    const bm_transformer_bitnet_paged_kv_desc *paged, char *message,
    size_t message_size);

// Encodes the full BitNet b1.58 Transformer layer (both W1.58A8 and W1.58A4,
// with or without SubLN) with fused float32 QKV RoPE + paged/quantized
// KV-cache append + PagedAttention into command_buffer without committing or
// waiting. x_buf and out_buf have shape [batch * seq_q, hidden_dim] FP16
// (row-major [batch, seq_q, hidden_dim]; out_buf may alias x_buf). Accepts
// both MTLStorageModeShared and MTLStorageModePrivate buffers. Thread-safe.
bm_status bm_transformer_bitnet_paged_encode(
    bm_transformer_bitnet *layer, void *command_buffer,
    const bm_transformer_bitnet_weights *weights,
    const bm_transformer_bitnet_paged_kv_buffers *kv, void *x_buf,
    void *out_buf, const bm_transformer_bitnet_paged_kv_desc *paged);

// Executes the paged/quantized KV-cache BitNet b1.58 Transformer layer on the
// engine's command queue and waits for completion. When gpu_ns_out is
// non-NULL, writes measured Metal GPU execution duration in nanoseconds to
// *gpu_ns_out. Thread-safe across concurrent callers sharing a layer handle.
bm_status bm_transformer_bitnet_paged_run(
    bm_transformer_bitnet *layer, const bm_transformer_bitnet_weights *weights,
    const bm_transformer_bitnet_paged_kv_buffers *kv, void *x_buf,
    void *out_buf, const bm_transformer_bitnet_paged_kv_desc *paged,
    double *gpu_ns_out);

#ifdef __cplusplus
}
#endif

#endif
