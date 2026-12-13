// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_LLM_MOE_H
#define BAREMETAL_LLM_MOE_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/llm.h>
#include <baremetal/mlops.h>
#include <baremetal/moe.h>
#include <baremetal/qgemm.h>
#include <baremetal/sdpa.h>
#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Complete end-to-end multi-layer quantized sparse Mixture-of-Experts (MoE)
// LLM inference engine (W4A16) for architectures such as Qwen3-30B-A3B and
// Mixtral-8x7B:
//   1. Embedding lookup (FP16 or on-the-fly dequantized W4A16 table [V, H])
//   2. L stacked MoE Transformer layers sharing one attention scratch set and
//      ping-pong hidden buffers:
//        a. Pre-attention RMSNorm (float32 reduction)
//        b. Fused W_qkv W4A16 projection [q_dim + 2*kv_dim, hidden_dim],
//           supporting decoupled q_dim = heads_q * head_dim != hidden_dim
//        c. Single-dispatch fused optional per-head QK-RMSNorm (float32) +
//           RoPE (float32, half-split or interleaved) + zero-copy strided
//           FP16 or paged NATIVE/Int8/Q4 KV-cache append (bit-exact with
//           bm_sdpa_quantize_kv_{i8,q4} and race-free atomic Q4 zero-point
//           updates when group_size == head_dim)
//        d. Causal GQA FlashAttention / Split-KV FlashDecoding / PagedAttention
//        e. W_o W4A16 projection [hidden_dim, q_dim]
//        f. Fused Residual + Post-Attention RMSNorm
//        g. Fused sparse W4A16 MoE FFN (bm_moe_w4a16)
//        h. Residual add (fused with next layer's RMSNorm across stacked layers)
//   3. Final RMSNorm (last token only or all tokens)
//   4. Vocabulary LM head projection (W4A16 or FP16 [V, H], e.g. V = 151,936)
//   5. Optional 2-stage deterministic GPU argmax (lowest index wins) and
//      strict float32 host sampling via bm_llm_sample_f16
//
// In BM_LLM_MOE_GPU mode, stages 1 through 5 encode into one single Metal
// command buffer with zero intermediate host waits. In BM_LLM_MOE_HETERO mode,
// attention projections, FlashAttention, MoE FFN, and LM head run across both
// the Metal GPU and CPU SME2 engines over unified MTLStorageModeShared buffers.
// All operations on a given handle are serialized internally for thread safety.

#define BM_LLM_MOE_PAGED_MAX_BATCH 16u
#define BM_LLM_MOE_PAGED_MAX_SEQ_Q 16u

typedef enum bm_llm_moe_mode {
    // Selects single-command-buffer Metal GPU for decode and fine-grained MoE
    // prefill, and whole-machine GPU + CPU SME2 hybrid above the coarse-MoE
    // prefill crossover when all buffers use shared memory.
    BM_LLM_MOE_AUTO = 0,
    // Pure single-command-buffer Metal GPU execution (accepts shared or
    // private MTLBuffers).
    BM_LLM_MOE_GPU = 1,
    // Whole-machine Metal GPU + CPU SME2 hybrid execution (requires
    // MTLStorageModeShared on every weight, KV-cache, and output buffer).
    BM_LLM_MOE_HETERO = 2,
} bm_llm_moe_mode;

// Architecture descriptor for one sparse MoE Transformer layer.
// Note: q_dim = heads_q * head_dim is independent of hidden_dim (for example,
// Qwen3-30B-A3B uses hidden_dim = 2048 with heads_q = 32, head_dim = 128 so
// q_dim = 4096 != hidden_dim). moe.hidden must equal hidden_dim.
typedef struct bm_moe_layer_w4a16_desc {
    uint32_t hidden_dim;
    uint32_t heads_q;
    uint32_t heads_kv;
    uint32_t head_dim;
    uint32_t attn_group_size;
    int attn_has_zeros;
    // 1: apply per-head float32 RMSNorm to Q (q_norm_w[head_dim]) and K
    //    (k_norm_w[head_dim]) before RoPE (Qwen3 style).
    // 0: no QK-RMSNorm (Mixtral style; q_norm_w and k_norm_w must be NULL).
    int has_qk_norm;
    uint32_t max_seq_len;
    float eps;
    float rope_theta;
    bm_rope_layout rope_layout;
    bm_moe_w4a16_desc moe;
} bm_moe_layer_w4a16_desc;

// Bridged id<MTLBuffer> handles for one MoE Transformer layer's weights.
// - norm_attn_w, norm_ffn_w: [hidden_dim] FP16
// - q_norm_w, k_norm_w: [head_dim] FP16 when has_qk_norm != 0, else NULL
// - qkv_{w,s,z}: [q_dim + 2*heads_kv*head_dim, hidden_dim] W4A16
// - o_{w,s,z}: [hidden_dim, q_dim] W4A16
// - moe: per-expert contiguous W4A16 MoE FFN weights
typedef struct bm_moe_layer_w4a16_weights {
    void *norm_attn_w;
    void *norm_ffn_w;
    void *q_norm_w;
    void *k_norm_w;
    void *qkv_w;
    void *qkv_s;
    void *qkv_z;
    void *o_w;
    void *o_s;
    void *o_z;
    bm_moe_w4a16_weights moe;
} bm_moe_layer_w4a16_weights;

// Full-model descriptor for a multi-layer sparse MoE LLM.
// Quantized embeddings (embed_is_w4a16 == 1) and W4A16 LM head
// (lm_head_is_fp16 == 0) use layer.attn_group_size as their group size.
typedef struct bm_llm_moe_w4a16_desc {
    uint32_t num_layers;
    uint32_t vocab_size;
    bm_moe_layer_w4a16_desc layer;
    // 0: FP16 [vocab_size, hidden_dim] embedding table.
    // 1: W4A16 [vocab_size, hidden_dim] quantized embedding table.
    int embed_is_w4a16;
    // 0: symmetric W4A16 LM head (lm_head_z must be NULL).
    // 1: affine W4A16 LM head with linearly packed uint4 zero-points.
    // Must be 0 when lm_head_is_fp16 == 1.
    int lm_head_has_zeros;
    // 0: W4A16 LM head (default).
    // 1: FP16 [vocab_size, hidden_dim] LM head (lm_head_has_zeros must be 0;
    //    lm_head_s and lm_head_z must be NULL).
    int lm_head_is_fp16;
} bm_llm_moe_w4a16_desc;

// Bridged id<MTLBuffer> handles for the full MoE LLM. For tied embeddings and
// LM head, embed_* and lm_head_* may point to the same MTLBuffer handles.
// layers must point to desc.num_layers weight structs; distinct layers may
// point to distinct or aliased/banked weight buffers (identical MoE weight
// structs automatically share one internal bm_moe_w4a16 executor).
typedef struct bm_llm_moe_w4a16_weights {
    void *embed_w;
    void *embed_s;
    void *embed_z;
    const bm_moe_layer_w4a16_weights *layers;
    void *norm_final_w;
    void *lm_head_w;
    void *lm_head_s;
    void *lm_head_z;
} bm_llm_moe_w4a16_weights;

// Per-layer contiguous strided FP16 KV-cache buffer arrays (desc.num_layers
// entries each). Each k[l] and v[l] is a bridged id<MTLBuffer> of shape
// [heads_kv, max_seq_len, head_dim] FP16.
typedef struct bm_llm_moe_w4a16_kv_cache {
    void **k;
    void **v;
} bm_llm_moe_w4a16_kv_cache;

// Descriptor for continuous-batching paged and/or quantized (NATIVE, Int8, Q4)
// KV-cache decode across batch sequences, each decoding seq_q tokens.
// seq_lens[b] holds the total KV length of sequence b INCLUDING the seq_q new
// tokens appended by the current call (so new token qi in [0, seq_q) writes to
// logical position (seq_lens[b] - seq_q) + qi and attends over [0, seq_lens[b])
// with bottom-right causal alignment when seq_q > 1). A padded batch slot with
// seq_lens[b] == 0 skips KV writes and produces zero attention output.
typedef struct bm_llm_moe_w4a16_paged_kv_desc {
    uint32_t batch;
    uint32_t seq_q;
    uint32_t max_seq_kv;
    uint32_t block_size;
    uint32_t num_blocks;
    uint32_t max_blocks_per_seq;
    bm_sdpa_kv_format kv_format;
    uint32_t kv_group_size;
    int kv_has_zeros;
} bm_llm_moe_w4a16_paged_kv_desc;

// Single-layer paged KV-cache buffer bundle (bridged id<MTLBuffer> handles).
typedef struct bm_moe_layer_w4a16_paged_kv {
    void *k_cache;
    void *v_cache;
    void *k_scales;
    void *v_scales;
    void *k_zeros;
    void *v_zeros;
    void *block_tables;
    void *seq_lens;
} bm_moe_layer_w4a16_paged_kv;

// Multi-layer paged KV-cache buffer arrays (desc.num_layers entries per array
// for k_*/v_*, plus shared block_tables [batch, max_blocks_per_seq] uint32_t
// and seq_lens [batch] uint32_t).
typedef struct bm_llm_moe_w4a16_paged_kv_cache {
    void **k_cache;
    void **v_cache;
    void **k_scales;
    void **v_scales;
    void **k_zeros;
    void **v_zeros;
    void *block_tables;
    void *seq_lens;
} bm_llm_moe_w4a16_paged_kv_cache;

typedef struct bm_moe_layer_w4a16 bm_moe_layer_w4a16;
typedef struct bm_llm_moe_w4a16 bm_llm_moe_w4a16;

// ---------------------------------------------------------------------------
// Single MoE Transformer Layer API (bm_moe_layer_w4a16)
// ---------------------------------------------------------------------------

// Validates a single MoE Transformer layer descriptor.
bm_status bm_moe_layer_w4a16_desc_check(const bm_moe_layer_w4a16_desc *desc);

// Creates a single MoE Transformer layer engine bound to weights.
bm_status bm_moe_layer_w4a16_create(void *device, void *queue,
                                    const bm_moe_layer_w4a16_desc *desc,
                                    const bm_moe_layer_w4a16_weights *weights,
                                    bm_moe_layer_w4a16 **out, char *message,
                                    size_t message_size);

// Releases an engine created by bm_moe_layer_w4a16_create. Accepts NULL.
void bm_moe_layer_w4a16_free(bm_moe_layer_w4a16 *layer);

// Pre-allocates scratch buffers, RoPE tables up to pos_offset + seq_q, and
// GPU/hetero pipelines for contiguous strided KV execution.
bm_status bm_moe_layer_w4a16_prepare(bm_moe_layer_w4a16 *layer, uint32_t seq_q,
                                     uint32_t pos_offset, bm_llm_moe_mode mode,
                                     char *message, size_t message_size);

// Encodes one full MoE Transformer layer (RMSNorm -> W_qkv -> fused
// QK-RMSNorm+RoPE+strided KV append -> SDPA -> W_o -> Res+RMSNorm ->
// bm_moe_w4a16_encode -> ResAdd) into command_buffer without committing.
// x_buf and out_buf have shape [seq_q, hidden_dim] FP16 (out_buf may alias
// x_buf).
bm_status bm_moe_layer_w4a16_encode(bm_moe_layer_w4a16 *layer,
                                    void *command_buffer, void *x_buf,
                                    void *k_cache_buf, void *v_cache_buf,
                                    void *out_buf, uint32_t seq_q,
                                    uint32_t pos_offset);

// Executes one full MoE Transformer layer in mode and waits for completion.
// Strictly rejects MTLStorageModePrivate on every weight, KV-cache, input, and
// output buffer in BM_LLM_MOE_HETERO mode.
bm_status bm_moe_layer_w4a16_run(bm_moe_layer_w4a16 *layer, void *x_buf,
                                 void *k_cache_buf, void *v_cache_buf,
                                 void *out_buf, uint32_t seq_q,
                                 uint32_t pos_offset, bm_llm_moe_mode mode,
                                 double *gpu_ns_out);

// Pre-allocates scratch, RoPE tables, and pipelines for paged/quantized KV
// execution on a single layer.
bm_status bm_moe_layer_w4a16_paged_prepare(
    bm_moe_layer_w4a16 *layer, const bm_llm_moe_w4a16_paged_kv_desc *paged_desc,
    char *message, size_t message_size);

// Encodes one full MoE Transformer layer with fused QK-RMSNorm + RoPE + paged
// NATIVE/Int8/Q4 KV-cache append and PagedAttention into command_buffer.
// x_buf and out_buf have shape [batch * seq_q, hidden_dim] FP16.
bm_status bm_moe_layer_w4a16_paged_encode(
    bm_moe_layer_w4a16 *layer, void *command_buffer,
    const bm_llm_moe_w4a16_paged_kv_desc *paged_desc,
    const bm_moe_layer_w4a16_paged_kv *paged_kv, void *x_buf, void *out_buf);

// Executes one full MoE Transformer layer with paged/quantized KV on the GPU
// in one command buffer and waits for completion.
bm_status bm_moe_layer_w4a16_paged_run(
    bm_moe_layer_w4a16 *layer, const bm_llm_moe_w4a16_paged_kv_desc *paged_desc,
    const bm_moe_layer_w4a16_paged_kv *paged_kv, void *x_buf, void *out_buf,
    double *gpu_ns_out);

// ---------------------------------------------------------------------------
// Complete Multi-Layer Sparse MoE LLM API (bm_llm_moe_w4a16)
// ---------------------------------------------------------------------------

// Validates a full-model sparse MoE LLM descriptor.
bm_status bm_llm_moe_w4a16_desc_check(const bm_llm_moe_w4a16_desc *desc);

// Validates a paged KV descriptor against a validated model descriptor.
bm_status bm_llm_moe_w4a16_paged_desc_check(
    const bm_llm_moe_w4a16_desc *desc,
    const bm_llm_moe_w4a16_paged_kv_desc *paged_desc);

// Creates a complete multi-layer sparse MoE W4A16 LLM engine bound to weights.
// device and queue are bridged id<MTLDevice> and id<MTLCommandQueue> handles;
// either or both may be NULL.
bm_status bm_llm_moe_w4a16_create(void *device, void *queue,
                                  const bm_llm_moe_w4a16_desc *desc,
                                  const bm_llm_moe_w4a16_weights *weights,
                                  bm_llm_moe_w4a16 **out, char *message,
                                  size_t message_size);

// Releases an engine created by bm_llm_moe_w4a16_create. Accepts NULL.
void bm_llm_moe_w4a16_free(bm_llm_moe_w4a16 *llm);

// Pre-allocates ping-pong activation buffers, token/argmax/logits scratch,
// RoPE tables up to pos_offset + seq_q, per-layer MoE handles, and GPU/hetero
// pipelines so subsequent timed calls do neither allocation nor compilation.
bm_status bm_llm_moe_w4a16_prepare(bm_llm_moe_w4a16 *llm, uint32_t seq_q,
                                   uint32_t pos_offset, bm_llm_moe_mode mode,
                                   char *message, size_t message_size);

// Encodes the full forward pass (embedding -> all L MoE Transformer layers ->
// final RMSNorm -> LM head -> optional 2-stage GPU argmax) into command_buffer
// without committing or waiting. tokens_buf holds >= seq_q uint32_t token IDs.
// logits_buf may be NULL when argmax_buf is non-NULL and
// (logits_last_only == 1 || seq_q == 1).
bm_status bm_llm_moe_w4a16_forward_encode(bm_llm_moe_w4a16 *llm,
                                          void *command_buffer,
                                          const bm_llm_moe_w4a16_kv_cache *kv,
                                          void *tokens_buf, uint32_t seq_q,
                                          uint32_t pos_offset,
                                          int logits_last_only,
                                          void *logits_buf, void *argmax_buf);

// Executes a full forward pass from host token IDs in mode and waits for
// completion. Validates every tokens[i] < vocab_size on CPU (returning
// BM_ERR_RANGE on out-of-range IDs). Strictly rejects MTLStorageModePrivate on
// all buffers in BM_LLM_MOE_HETERO mode.
bm_status bm_llm_moe_w4a16_forward(bm_llm_moe_w4a16 *llm,
                                   const bm_llm_moe_w4a16_kv_cache *kv,
                                   const uint32_t *tokens, uint32_t seq_q,
                                   uint32_t pos_offset, int logits_last_only,
                                   void *logits_buf, uint32_t *argmax_token_out,
                                   bm_llm_moe_mode mode, double *gpu_ns_out);

// Runs prompt prefill followed by autoregressive single-token generation for
// max_new_tokens tokens into out_tokens[0..max_new_tokens - 1]. Uses fused
// 4-byte GPU argmax readback when sample == NULL or sample->temperature == 0,
// and strict float32 bm_llm_sample_f16 otherwise.
bm_status bm_llm_moe_w4a16_generate(bm_llm_moe_w4a16 *llm,
                                    const bm_llm_moe_w4a16_kv_cache *kv,
                                    const uint32_t *prompt_tokens,
                                    uint32_t prompt_len,
                                    uint32_t max_new_tokens,
                                    const bm_llm_sample_params *sample,
                                    bm_llm_moe_mode mode, uint32_t *out_tokens,
                                    double *prefill_ns_out,
                                    double *decode_ns_out);

// Pre-allocates scratch, RoPE tables, and GPU pipelines for continuous-
// batching paged/quantized (NATIVE, Int8, Q4) KV-cache decode.
bm_status bm_llm_moe_w4a16_paged_prepare(
    bm_llm_moe_w4a16 *llm, const bm_llm_moe_w4a16_paged_kv_desc *paged_desc,
    char *message, size_t message_size);

// Encodes a full batched paged/quantized KV forward pass into one single
// command_buffer without committing or waiting. tokens_buf holds
// [batch * seq_q] uint32_t token IDs (row b * seq_q + qi). When
// logits_last_only == 1, writes [batch, vocab_size] FP16 logits (last token of
// each sequence); when 0, writes [batch * seq_q, vocab_size]. logits_buf may
// be NULL when argmax_buf is non-NULL and (logits_last_only == 1 ||
// seq_q == 1). argmax_buf (when non-NULL) receives [batch] uint32_t argmax IDs.
bm_status bm_llm_moe_w4a16_paged_forward_encode(
    bm_llm_moe_w4a16 *llm, void *command_buffer,
    const bm_llm_moe_w4a16_paged_kv_desc *paged_desc,
    const bm_llm_moe_w4a16_paged_kv_cache *paged_kv, void *tokens_buf,
    int logits_last_only, void *logits_buf, void *argmax_buf);

// Executes a full batched paged/quantized KV forward pass in one single Metal
// command buffer and waits for completion. argmax_tokens_out (when non-NULL)
// receives [batch] uint32_t argmax token IDs.
bm_status bm_llm_moe_w4a16_paged_forward(
    bm_llm_moe_w4a16 *llm, const bm_llm_moe_w4a16_paged_kv_desc *paged_desc,
    const bm_llm_moe_w4a16_paged_kv_cache *paged_kv, const uint32_t *tokens,
    int logits_last_only, void *logits_buf, uint32_t *argmax_tokens_out,
    double *gpu_ns_out);

#ifdef __cplusplus
}
#endif

#endif
