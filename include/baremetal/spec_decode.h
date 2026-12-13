// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_SPEC_DECODE_H
#define BAREMETAL_SPEC_DECODE_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/llm.h>
#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Lossless baremetal speculative decoding engine composing a draft bm_llm_w4a16
// model and a target bm_llm_w4a16 model with identical vocab_size:
//   - Greedy decoding (sample == NULL || sample->temperature == 0.0f) chains
//     all gamma draft passes, the (gamma + 1)-token batched target verification
//     pass, 2-stage deterministic GPU argmax, greedy acceptance/rollback, and
//     zero-copy paged seq_lens rollback inside ONE single MTLCommandBuffer
//     (reading back < 96 bytes when target_logits_buf == NULL).
//   - Stochastic decoding (sample != NULL && sample->temperature > 0.0f)
//     implements exact Leviathan/Chen lossless rejection sampling in strict
//     float32 using identical temperature, top-k, and top-p filtering to
//     bm_llm_sample_f16.
//   - Supports both strided FP16 KV caches and paged NATIVE/I8/Q4 KV caches
//     with zero-copy KV rollback, fused seq_q = 2 draft KV synchronization on
//     full acceptance, optional adaptive gamma control, and thread safety via
//     an internal mutex.

#define BM_SPEC_MAX_GAMMA 16u

typedef struct bm_spec_decode_w4a16_desc {
    bm_llm_w4a16_desc draft;
    bm_llm_w4a16_desc target;
    // Maximum speculative draft length per step (1 .. BM_SPEC_MAX_GAMMA).
    uint32_t max_gamma;
    // Starting speculative draft length (1 .. max_gamma).
    uint32_t initial_gamma;
    // 0: keep cur_gamma fixed. 1: increase by 1 on full accept (up to
    // max_gamma) and decrease by 1 on zero accept (down to 1).
    int adaptive_gamma;
} bm_spec_decode_w4a16_desc;

// Cumulative counters and durations reported by generate / paged_generate.
// emitted_tokens counts tokens emitted across all speculative decode steps
// (equal to max_new_tokens - 1, and equal to accepted_tokens + steps).
typedef struct bm_spec_decode_w4a16_stats {
    uint64_t steps;
    uint64_t draft_tokens;
    uint64_t accepted_tokens;
    uint64_t emitted_tokens;
    uint64_t bonus_tokens;
    double prefill_ns;
    double decode_ns;
    double gpu_ns;
} bm_spec_decode_w4a16_stats;

// Persistent per-stream speculative decoding cursor updated in place by
// bm_spec_decode_w4a16_step and bm_spec_decode_w4a16_paged_step.
// - pos: number of committed tokens already present in target KV ([0..pos-1]).
// - cur_token: latest accepted token for position pos (not yet in KV caches).
// - draft_needs_sync: 1 when the prior step accepted all draft tokens and
//   draft KV still lacks draft_sync_token at position pos - 1 (requires
//   pos >= 1); 0 when draft KV already matches [0..pos-1].
// - cur_gamma: working draft length in [1, max_gamma].
typedef struct bm_spec_decode_w4a16_step_state {
    uint32_t pos;
    uint32_t cur_token;
    uint32_t draft_sync_token;
    int draft_needs_sync;
    uint32_t cur_gamma;
} bm_spec_decode_w4a16_step_state;

typedef struct bm_spec_decode_w4a16 bm_spec_decode_w4a16;

// Validates a speculative decoding descriptor. Returns BM_OK on success or
// BM_ERR_ARG / BM_ERR_RANGE on invalid dimensions, mismatched vocab_size,
// out-of-range gamma, invalid adaptive_gamma, or byte-size overflow.
bm_status bm_spec_decode_w4a16_desc_check(
    const bm_spec_decode_w4a16_desc *desc);

// Creates a speculative decoding engine owning internal draft and target
// bm_llm_w4a16 instances sharing device and queue (bridged id<MTLDevice> and
// id<MTLCommandQueue>; either or both may be NULL).
bm_status bm_spec_decode_w4a16_create(void *device, void *queue,
                                      const bm_spec_decode_w4a16_desc *desc,
                                      bm_spec_decode_w4a16 **out, char *message,
                                      size_t message_size);

// Releases an engine created by bm_spec_decode_w4a16_create. Accepts NULL.
void bm_spec_decode_w4a16_free(bm_spec_decode_w4a16 *spec);

// Enables (1, default) or disables (0, host-chained multi-CB fallback) single-
// command-buffer GPU chaining for greedy speculative decode steps. Thread-safe.
bm_status bm_spec_decode_w4a16_set_gpu_chain(bm_spec_decode_w4a16 *spec,
                                             int enabled);

// Returns 1 when single-command-buffer GPU chaining is enabled, 0 otherwise.
// Thread-safe.
int bm_spec_decode_w4a16_get_gpu_chain(const bm_spec_decode_w4a16 *spec);

// Pre-allocates scratch buffers, RoPE tables up to max_kv_len, and all draft /
// target Metal pipelines for strided FP16 speculative decoding (and optional
// prompt_len prefill when prompt_len > 0) so subsequent timed calls do neither
// allocation nor shader compilation. Thread-safe.
bm_status bm_spec_decode_w4a16_prepare(bm_spec_decode_w4a16 *spec,
                                       uint32_t prompt_len, uint32_t max_kv_len,
                                       char *message, size_t message_size);

// Pre-allocates scratch buffers, RoPE tables, and all draft / target paged
// Metal pipelines for NATIVE/I8/Q4 speculative decoding (batch must be 1 on
// both descriptors). Thread-safe.
bm_status bm_spec_decode_w4a16_paged_prepare(
    bm_spec_decode_w4a16 *spec,
    const bm_transformer_w4a16_paged_kv_desc *draft_paged,
    const bm_transformer_w4a16_paged_kv_desc *target_paged, char *message,
    size_t message_size);

// Verifies gamma proposed draft_tokens against draft_logits_f16 [gamma, V] and
// target_logits_f16 [gamma + 1, V] in strict float32.
// - Greedy (sample == NULL || sample->temperature == 0.0f): deterministic
//   lowest-index argmax (NaN skipped, matching GPU argmax); draft_logits_f16
//   may be NULL.
// - Stochastic (sample != NULL && sample->temperature > 0.0f): exact lossless
//   rejection sampling using identical temperature, top_k, and top_p filtering
//   to bm_llm_sample_f16; requires non-NULL draft_logits_f16 and rng_state;
//   returns BM_ERR_NONFINITE if any draft or target logit is non-finite.
// Writes n_emitted (1 .. gamma + 1) tokens to out_tokens, accepted count
// (0 .. gamma) to *n_accepted_out, and emitted count to *n_emitted_out.
bm_status bm_spec_verify_f16(const uint32_t *draft_tokens,
                             const uint16_t *draft_logits_f16,
                             const uint16_t *target_logits_f16,
                             uint32_t vocab_size, uint32_t gamma,
                             const bm_llm_sample_params *sample,
                             uint64_t *rng_state, uint32_t *out_tokens,
                             uint32_t *n_accepted_out,
                             uint32_t *n_emitted_out);

// Executes one strided FP16 speculative decoding step starting from *state and
// updates *state in place with the committed position, next token, draft sync
// flag, and (when adaptive_gamma == 1) updated cur_gamma.
// - Clamps effective gamma automatically to min(state->cur_gamma,
//   min_max_seq - state->pos - 1); when state->pos + 1 == min_max_seq, runs a
//   single target decode step (eff_gamma = 0).
// - target_logits_buf (optional bridged id<MTLBuffer>): when non-NULL, receives
//   [eff_gamma + 1, vocab_size] FP16 target verification logits; when NULL in
//   greedy mode, writes to internal private scratch and reads back < 96 bytes.
// - out_tokens (optional, capacity >= eff_gamma + 1), n_accepted_out,
//   n_emitted_out, and gpu_ns_out are written when non-NULL. Thread-safe.
bm_status bm_spec_decode_w4a16_step(
    bm_spec_decode_w4a16 *spec, const bm_llm_w4a16_weights *draft_weights,
    const bm_llm_w4a16_kv_cache *draft_kv,
    const bm_llm_w4a16_weights *target_weights,
    const bm_llm_w4a16_kv_cache *target_kv,
    bm_spec_decode_w4a16_step_state *state,
    const bm_llm_sample_params *sample, uint64_t *rng_state,
    void *target_logits_buf, uint32_t *out_tokens, uint32_t *n_accepted_out,
    uint32_t *n_emitted_out, double *gpu_ns_out);

// Executes one paged (NATIVE / I8 / Q4) speculative decoding step starting from
// *state, updating *state in place and rolling back draft_kv->seq_lens[0] and
// target_kv->seq_lens[0] to exact committed lengths with zero KV byte copies.
// Both draft_paged and target_paged must have batch == 1; pos_offsets in both
// KV caches must be NULL. Optional outputs behave identically to
// bm_spec_decode_w4a16_step. Thread-safe.
bm_status bm_spec_decode_w4a16_paged_step(
    bm_spec_decode_w4a16 *spec, const bm_llm_w4a16_weights *draft_weights,
    const bm_llm_w4a16_paged_kv_cache *draft_kv,
    const bm_transformer_w4a16_paged_kv_desc *draft_paged,
    const bm_llm_w4a16_weights *target_weights,
    const bm_llm_w4a16_paged_kv_cache *target_kv,
    const bm_transformer_w4a16_paged_kv_desc *target_paged,
    bm_spec_decode_w4a16_step_state *state,
    const bm_llm_sample_params *sample, uint64_t *rng_state,
    void *target_logits_buf, uint32_t *out_tokens, uint32_t *n_accepted_out,
    uint32_t *n_emitted_out, double *gpu_ns_out);

// Runs full strided FP16 prompt prefill (using prefill_mode) followed by
// lossless speculative generation of max_new_tokens tokens into
// out_tokens[0 .. max_new_tokens - 1]. Writes cumulative metrics to *stats_out
// when non-NULL. Thread-safe.
bm_status bm_spec_decode_w4a16_generate(
    bm_spec_decode_w4a16 *spec, const bm_llm_w4a16_weights *draft_weights,
    const bm_llm_w4a16_kv_cache *draft_kv,
    const bm_llm_w4a16_weights *target_weights,
    const bm_llm_w4a16_kv_cache *target_kv, const uint32_t *prompt_tokens,
    uint32_t prompt_len, uint32_t max_new_tokens,
    const bm_llm_sample_params *sample, bm_llm_mode prefill_mode,
    uint32_t *out_tokens, bm_spec_decode_w4a16_stats *stats_out);

// Runs full paged (NATIVE / I8 / Q4) prompt prefill (automatically chunked in
// slices of <= 16 tokens) followed by lossless paged speculative generation of
// max_new_tokens tokens into out_tokens[0 .. max_new_tokens - 1]. Writes
// cumulative metrics to *stats_out when non-NULL. Thread-safe.
bm_status bm_spec_decode_w4a16_paged_generate(
    bm_spec_decode_w4a16 *spec, const bm_llm_w4a16_weights *draft_weights,
    const bm_llm_w4a16_paged_kv_cache *draft_kv,
    const bm_transformer_w4a16_paged_kv_desc *draft_paged,
    const bm_llm_w4a16_weights *target_weights,
    const bm_llm_w4a16_paged_kv_cache *target_kv,
    const bm_transformer_w4a16_paged_kv_desc *target_paged,
    const uint32_t *prompt_tokens, uint32_t prompt_len, uint32_t max_new_tokens,
    const bm_llm_sample_params *sample, uint32_t *out_tokens,
    bm_spec_decode_w4a16_stats *stats_out);

#ifdef __cplusplus
}
#endif

#endif
