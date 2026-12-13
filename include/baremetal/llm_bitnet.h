// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_LLM_BITNET_H
#define BAREMETAL_LLM_BITNET_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/llm.h>
#include <baremetal/transformer_bitnet.h>

#ifdef __cplusplus
extern "C" {
#endif

// Complete end-to-end multi-layer BitNet b1.58 ternary LLM inference engine
// (W1.58A8 and W1.58A4):
//   1. Embedding lookup (FP16 or on-the-fly dequantized W4A16 table [V, H])
//   2. L stacked BitNet b1.58 ternary Transformer layers sharing one scratch
//      executor with per-layer 2-bit bit-plane weights and persistent FP16 KV
//      caches (optional BitNet SubLN and online per-token absmax quantization)
//   3. Final RMSNorm (last token only or all seq_q tokens)
//   4. Vocabulary LM head projection (W4A16 or optional FP16 [V, H])
//   5. Optional fused 2-stage deterministic GPU argmax (lowest index wins)
//      and strict float32 host top-k / top-p nucleus sampler (bm_llm_sample_f16)
//
// In BM_LLM_GPU mode, stages 1 through 5 encode into one single Metal command
// buffer with zero intermediate host waits, zero per-token allocations, and
// zero runtime shader compilation after prepare. In BM_LLM_HETERO mode, all L
// Transformer layers run across CPU NEON (zero-Metal M=1 decode) or whole-
// machine Metal GPU + CPU SME2 (SMOPA for W1.58A8, 4-tile BMOPA for W1.58A4
// prefill) over unified MTLStorageModeShared buffers. All operations on a
// given bm_llm_bitnet handle are serialized internally for thread safety.

typedef struct bm_llm_bitnet_desc {
    uint32_t num_layers;
    uint32_t vocab_size;
    bm_transformer_bitnet_desc layer;
    // Group size (32, 64, or 128) for W4A16 embedding and/or W4A16 LM head.
    // layer.hidden_dim must be a multiple when embed_is_w4a16 == 1 or
    // lm_head_is_fp16 == 0. When both embed and LM head are FP16, must be 0 or
    // a valid group size.
    uint32_t lm_head_group_size;
    // 0: FP16 [vocab_size, hidden_dim] embedding table.
    // 1: W4A16 [vocab_size, hidden_dim] quantized embedding table (enables
    //    exact tied weights with a W4A16 LM head).
    int embed_is_w4a16;
    // 0: symmetric W4A16 LM head (lm_head_z must be NULL).
    // 1: affine W4A16 LM head with linearly packed uint4 zero-points.
    // Must be 0 when lm_head_is_fp16 == 1.
    int lm_head_has_zeros;
    // 0: W4A16 LM head (default).
    // 1: FP16 [vocab_size, hidden_dim] LM head (lm_head_has_zeros must be 0;
    //    lm_head_s and lm_head_z must be NULL).
    int lm_head_is_fp16;
} bm_llm_bitnet_desc;

// Bridged id<MTLBuffer> handles for the full BitNet b1.58 model. For tied
// embeddings and LM head, embed_* and lm_head_* may point to the same
// MTLBuffer handles. layers must point to an array of desc.num_layers weight
// structs.
typedef struct bm_llm_bitnet_weights {
    void *embed_w;
    void *embed_s;
    void *embed_z;
    const bm_transformer_bitnet_weights *layers;
    void *norm_final_w;
    void *lm_head_w;
    void *lm_head_s;
    void *lm_head_z;
} bm_llm_bitnet_weights;

// Per-layer persistent KV-cache buffer arrays (desc.num_layers entries each).
// Each k[l] and v[l] is a bridged id<MTLBuffer> of shape
// [heads_kv, max_seq_len, head_dim] FP16.
typedef struct bm_llm_bitnet_kv_cache {
    void **k;
    void **v;
} bm_llm_bitnet_kv_cache;

typedef struct bm_llm_bitnet bm_llm_bitnet;

// Validates a full-model BitNet b1.58 descriptor. Returns BM_OK on success or
// BM_ERR_ARG / BM_ERR_RANGE on invalid dimensions, options, or byte overflow.
bm_status bm_llm_bitnet_desc_check(const bm_llm_bitnet_desc *desc);

// Creates a multi-layer BitNet b1.58 LLM engine sharing one BitNet Transformer
// scratch executor across all layers. device and queue are bridged
// id<MTLDevice> and id<MTLCommandQueue> handles; either or both may be NULL.
bm_status bm_llm_bitnet_create(void *device, void *queue,
                               const bm_llm_bitnet_desc *desc,
                               bm_llm_bitnet **out, char *message,
                               size_t message_size);

// Releases an engine created by bm_llm_bitnet_create. Accepts NULL.
void bm_llm_bitnet_free(bm_llm_bitnet *llm);

// Pre-allocates ping-pong activation buffers, token/argmax/logits scratch,
// RoPE tables up to pos_offset + seq_q, and all GPU/hetero pipelines so
// subsequent forward and generate calls perform neither allocation nor
// runtime shader compilation.
bm_status bm_llm_bitnet_prepare(bm_llm_bitnet *llm, uint32_t seq_q,
                                uint32_t pos_offset, bm_llm_mode mode,
                                char *message, size_t message_size);

// Encodes the full forward pass (embedding -> all L BitNet layers -> final
// RMSNorm -> LM head -> optional GPU argmax) into command_buffer without
// committing or waiting. tokens_buf holds >= seq_q uint32_t token IDs. When
// logits_last_only is 1, writes [1, vocab_size] FP16 logits for token
// seq_q - 1; when 0, writes [seq_q, vocab_size] FP16 logits. logits_buf may be
// NULL when argmax_buf is non-NULL and (logits_last_only == 1 || seq_q == 1).
// argmax_buf (when non-NULL) receives the uint32_t argmax of the last token's
// logits.
bm_status bm_llm_bitnet_forward_encode(
    bm_llm_bitnet *llm, void *command_buffer,
    const bm_llm_bitnet_weights *weights, const bm_llm_bitnet_kv_cache *kv,
    void *tokens_buf, uint32_t seq_q, uint32_t pos_offset, int logits_last_only,
    void *logits_buf, void *argmax_buf);

// Executes a full forward pass from host token IDs in the requested mode and
// waits for completion. Every tokens[i] is validated < vocab_size on the CPU
// before any GPU dispatch (returning BM_ERR_RANGE on out-of-range IDs).
// Rejects MTLStorageModePrivate on all buffers in BM_LLM_HETERO mode and falls
// back cleanly to BM_LLM_GPU on private buffers in BM_LLM_AUTO mode. When
// gpu_ns_out is non-NULL, writes measured Metal GPU execution time in ns (0.0
// when execution completes purely on CPU).
bm_status bm_llm_bitnet_forward(bm_llm_bitnet *llm,
                                const bm_llm_bitnet_weights *weights,
                                const bm_llm_bitnet_kv_cache *kv,
                                const uint32_t *tokens, uint32_t seq_q,
                                uint32_t pos_offset, int logits_last_only,
                                void *logits_buf, uint32_t *argmax_token_out,
                                bm_llm_mode mode, double *gpu_ns_out);

// Runs prompt prefill followed by autoregressive single-token generation for
// max_new_tokens tokens into out_tokens[0..max_new_tokens - 1]. When sample is
// NULL or temperature == 0, uses fused GPU argmax (reading back only 4 bytes
// per GPU step) or CPU argmax (on pure-CPU decode). Writes measured prefill
// and decode wall durations in nanoseconds to prefill_ns_out and decode_ns_out
// when non-NULL.
bm_status bm_llm_bitnet_generate(bm_llm_bitnet *llm,
                                 const bm_llm_bitnet_weights *weights,
                                 const bm_llm_bitnet_kv_cache *kv,
                                 const uint32_t *prompt_tokens,
                                 uint32_t prompt_len, uint32_t max_new_tokens,
                                 const bm_llm_sample_params *sample,
                                 bm_llm_mode mode, uint32_t *out_tokens,
                                 double *prefill_ns_out, double *decode_ns_out);

// ---------------------------------------------------------------------------
// Paged & Quantized (Int8 / Q4) KV-Cache & Continuous-Batching BitNet Engine
// ---------------------------------------------------------------------------

// Per-layer paged KV-cache pools (desc.num_layers entries per array) plus
// batch metadata shared across all layers. Identical layout to
// bm_llm_w4a16_paged_kv_cache.
typedef bm_llm_w4a16_paged_kv_cache bm_llm_bitnet_paged_kv_cache;

// Pre-allocates all ping-pong activation, argmax, private batch logits, and
// RoPE scratch buffers and pre-compiles all paged KV, BitNet layer, and
// LM-head pipelines so subsequent paged_forward calls perform neither
// allocation nor shader compilation. Thread-safe on shared llm handles.
bm_status bm_llm_bitnet_paged_prepare(
    bm_llm_bitnet *llm, const bm_transformer_bitnet_paged_kv_desc *paged,
    char *message, size_t message_size);

// Encodes the full multi-layer continuous-batching BitNet forward pass
// (embedding -> all L stacked paged/quantized BitNet Transformer layers ->
// batch-aware final RMSNorm -> LM head -> optional multi-sequence 2-stage
// deterministic GPU argmax) into one single command_buffer without committing
// or waiting.
// - tokens_buf: >= batch * seq_q uint32_t token IDs in row-major [batch, seq_q].
// - Let lm_rows = logits_last_only ? batch : (batch * seq_q).
//   When logits_last_only == 1, extracts token qi = seq_q - 1 of every sequence
//   b in [0, batch) before the final RMSNorm and LM head.
//   When logits_last_only == 0, evaluates all batch * seq_q tokens.
// - logits_buf (when non-NULL): [lm_rows, vocab_size] FP16 output logits.
//   May be NULL when argmax_buf is non-NULL and (logits_last_only == 1 ||
//   seq_q == 1), using internal private [batch, vocab_size] scratch so callers
//   read back only 4 * batch bytes per step.
// - argmax_buf (when non-NULL): [lm_rows] uint32_t deterministic argmax token
//   IDs (lowest index wins ties). Thread-safe.
bm_status bm_llm_bitnet_paged_forward_encode(
    bm_llm_bitnet *llm, void *command_buffer,
    const bm_llm_bitnet_weights *weights,
    const bm_llm_bitnet_paged_kv_cache *kv, void *tokens_buf,
    const bm_transformer_bitnet_paged_kv_desc *paged, int logits_last_only,
    void *logits_buf, void *argmax_buf);

// Executes a full multi-layer paged/quantized continuous-batching BitNet
// forward pass from host token IDs [batch * seq_q] (row-major [batch, seq_q])
// and waits for completion. Validates every tokens[i] < vocab_size on CPU
// before any GPU dispatch (returning BM_ERR_RANGE on out-of-range IDs). When
// argmax_tokens_out is non-NULL, writes lm_rows = (logits_last_only ? batch :
// batch * seq_q) deterministic argmax token IDs. When gpu_ns_out is non-NULL,
// writes measured Metal GPU execution duration in nanoseconds. Thread-safe.
bm_status bm_llm_bitnet_paged_forward(
    bm_llm_bitnet *llm, const bm_llm_bitnet_weights *weights,
    const bm_llm_bitnet_paged_kv_cache *kv, const uint32_t *tokens,
    const bm_transformer_bitnet_paged_kv_desc *paged, int logits_last_only,
    void *logits_buf, uint32_t *argmax_tokens_out, double *gpu_ns_out);

#ifdef __cplusplus
}
#endif

#endif
