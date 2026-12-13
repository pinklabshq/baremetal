// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_LLM_H
#define BAREMETAL_LLM_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>
#include <baremetal/transformer.h>

#ifdef __cplusplus
extern "C" {
#endif

// Complete end-to-end multi-layer quantized LLM inference engine (W4A16):
//   1. Embedding lookup (FP16 or on-the-fly dequantized W4A16 table [V, H])
//   2. L stacked quantized Transformer layers sharing one scratch executor
//      with per-layer weights and persistent FP16 KV caches
//   3. Final RMSNorm (last token only or all seq_q tokens)
//   4. Vocabulary LM head projection (W4A16 or optional FP16 [V, H])
//   5. Optional fused 2-stage deterministic GPU argmax (lowest index wins)
//      and strict float32 host top-k / top-p nucleus sampler
//
// In BM_LLM_GPU mode, stages 1 through 5 encode into one single Metal command
// buffer with zero intermediate host waits, zero per-token allocations, and
// zero runtime shader compilation after prepare. In BM_LLM_HETERO mode, all L
// Transformer layers run across both the Metal GPU and CPU SME2 cores over
// unified MTLStorageModeShared buffers.

#define BM_LLM_MAX_LAYERS 128u

typedef enum bm_llm_mode {
    // Selects single-command-buffer GPU for decode and short prefill, and
    // whole-machine GPU + CPU SME2 hybrid above the prefill crossover when
    // every buffer uses shared memory.
    BM_LLM_AUTO = 0,
    // Pure single-command-buffer Metal GPU execution (accepts shared or
    // private MTLBuffers).
    BM_LLM_GPU = 1,
    // Whole-machine Metal GPU + CPU SME2 hybrid execution (requires
    // MTLStorageModeShared on every weight, KV-cache, and output buffer).
    BM_LLM_HETERO = 2,
} bm_llm_mode;

typedef struct bm_llm_w4a16_desc {
    uint32_t num_layers;
    uint32_t vocab_size;
    bm_transformer_w4a16_desc layer;
    // 0: FP16 [vocab_size, hidden_dim] embedding table.
    // 1: W4A16 [vocab_size, hidden_dim] quantized embedding table (enables
    //    exact tied weights with a W4A16 LM head).
    int embed_is_w4a16;
    // 0: symmetric W4A16 LM head (lm_head_z must be NULL).
    // 1: affine W4A16 LM head with linearly packed uint4 zero-points.
    int lm_head_has_zeros;
    // 0: W4A16 LM head (default).
    // 1: FP16 [vocab_size, hidden_dim] LM head (lm_head_has_zeros must be 0;
    //    lm_head_s and lm_head_z must be NULL).
    int lm_head_is_fp16;
} bm_llm_w4a16_desc;

// Bridged id<MTLBuffer> handles for the full model. For tied embeddings and LM
// head, embed_* and lm_head_* may point to the same MTLBuffer handles.
// layers must point to an array of desc.num_layers weight structs.
typedef struct bm_llm_w4a16_weights {
    void *embed_w;
    void *embed_s;
    void *embed_z;
    const bm_transformer_w4a16_weights *layers;
    void *norm_final_w;
    void *lm_head_w;
    void *lm_head_s;
    void *lm_head_z;
} bm_llm_w4a16_weights;

// Per-layer persistent KV-cache buffer arrays (desc.num_layers entries each).
// Each k[l] and v[l] is a bridged id<MTLBuffer> of shape
// [heads_kv, max_seq_len, head_dim] FP16.
typedef struct bm_llm_w4a16_kv_cache {
    void **k;
    void **v;
} bm_llm_w4a16_kv_cache;

// Token sampling configuration. temperature == 0 selects deterministic greedy
// argmax (lowest index wins ties). temperature > 0 selects strict float32
// softmax with temperature scaling, optional top_k (0 disables), and top_p
// nucleus filtering in (0, 1].
typedef struct bm_llm_sample_params {
    float temperature;
    uint32_t top_k;
    float top_p;
    uint64_t seed;
} bm_llm_sample_params;

typedef struct bm_llm_w4a16 bm_llm_w4a16;

// Validates a full-model descriptor. Returns BM_OK on success or BM_ERR_ARG /
// BM_ERR_RANGE on invalid dimensions, unsupported options, or byte overflow.
bm_status bm_llm_w4a16_desc_check(const bm_llm_w4a16_desc *desc);

// Creates a multi-layer W4A16 LLM engine sharing one transformer scratch
// executor across all layers. device and queue are bridged id<MTLDevice> and
// id<MTLCommandQueue> handles; either or both may be NULL.
bm_status bm_llm_w4a16_create(void *device, void *queue,
                              const bm_llm_w4a16_desc *desc,
                              bm_llm_w4a16 **out, char *message,
                              size_t message_size);

// Releases an engine created by bm_llm_w4a16_create. Accepts NULL.
void bm_llm_w4a16_free(bm_llm_w4a16 *llm);

// Pre-allocates ping-pong activation buffers, token/argmax/logits scratch,
// RoPE tables up to pos_offset + seq_q, and all GPU/hetero pipelines so
// subsequent forward and generate calls do neither allocation nor compilation.
bm_status bm_llm_w4a16_prepare(bm_llm_w4a16 *llm, uint32_t seq_q,
                               uint32_t pos_offset, bm_llm_mode mode,
                               char *message, size_t message_size);

// Encodes the full forward pass (embedding -> all L layers -> final RMSNorm ->
// LM head -> optional GPU argmax) into command_buffer without committing or
// waiting. tokens_buf holds >= seq_q uint32_t token IDs. When logits_last_only
// is 1, writes [1, vocab_size] FP16 logits for token seq_q - 1; when 0, writes
// [seq_q, vocab_size] FP16 logits. logits_buf may be NULL when argmax_buf is
// non-NULL and (logits_last_only == 1 || seq_q == 1). argmax_buf (when
// non-NULL) receives the uint32_t argmax of the last token's logits.
bm_status bm_llm_w4a16_forward_encode(
    bm_llm_w4a16 *llm, void *command_buffer,
    const bm_llm_w4a16_weights *weights, const bm_llm_w4a16_kv_cache *kv,
    void *tokens_buf, uint32_t seq_q, uint32_t pos_offset, int logits_last_only,
    void *logits_buf, void *argmax_buf);

// Executes a full forward pass from host token IDs in the requested mode and
// waits for completion. Every tokens[i] is validated < vocab_size on the CPU
// before any GPU dispatch (returning BM_ERR_RANGE on out-of-range IDs).
// Rejects MTLStorageModePrivate on all buffers in BM_LLM_HETERO mode. When
// gpu_ns_out is non-NULL, writes measured Metal GPU execution time in ns.
bm_status bm_llm_w4a16_forward(bm_llm_w4a16 *llm,
                               const bm_llm_w4a16_weights *weights,
                               const bm_llm_w4a16_kv_cache *kv,
                               const uint32_t *tokens, uint32_t seq_q,
                               uint32_t pos_offset, int logits_last_only,
                               void *logits_buf, uint32_t *argmax_token_out,
                               bm_llm_mode mode, double *gpu_ns_out);

// Samples one token ID from FP16 logits [vocab_size] in strict float32.
// Supports greedy argmax (params == NULL or temperature == 0) and deterministic
// splitmix64-seeded temperature + top-k + top-p nucleus sampling. Returns
// BM_ERR_ARG on invalid parameters and BM_ERR_NONFINITE on non-finite logits.
bm_status bm_llm_sample_f16(const uint16_t *logits_f16, uint32_t vocab_size,
                            const bm_llm_sample_params *params,
                            uint64_t *rng_state, uint32_t *token_out);

// Runs prompt prefill followed by autoregressive single-token generation for
// max_new_tokens tokens into out_tokens[0..max_new_tokens - 1]. When sample is
// NULL or temperature == 0, uses fused GPU argmax reading back only 4 bytes
// per step. Writes measured prefill and decode wall durations in nanoseconds
// to prefill_ns_out and decode_ns_out when non-NULL.
bm_status bm_llm_w4a16_generate(bm_llm_w4a16 *llm,
                                const bm_llm_w4a16_weights *weights,
                                const bm_llm_w4a16_kv_cache *kv,
                                const uint32_t *prompt_tokens,
                                uint32_t prompt_len, uint32_t max_new_tokens,
                                const bm_llm_sample_params *sample,
                                bm_llm_mode mode, uint32_t *out_tokens,
                                double *prefill_ns_out, double *decode_ns_out);

#ifdef __cplusplus
}
#endif

#endif
