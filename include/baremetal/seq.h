// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_SEQ_H
#define BAREMETAL_SEQ_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal sequence dynamic programming and structured
// prediction engine across 10-core ARM64 NEON CPU, Metal GPU
// (MTLMathModeSafe), and zero-copy unified-memory concurrent GPU + CPU
// execution:
//   1. Exact log-domain Connectionist Temporal Classification (CTC) negative
//      log-likelihood loss and fused gradient (supporting both raw logits with
//      fused log-softmax and pre-computed log-probabilities, zero-length
//      targets, repeated consecutive labels, and impossible alignment lengths).
//   2. Exact anti-diagonal wavefront Soft-DTW distance (gamma > 0) and exact
//      hard DTW (gamma == 0) with exact adjoint backpropagation (dX, dY).
//   3. Exact batched linear-chain CRF / HMM forward-backward log-partition,
//      posterior node marginals, batch-summed transition marginals, and
//      exact Viterbi decoding with deterministic lowest-state tie-breaking.
//   4. Exact batched CTC greedy (beam_width == 1) and prefix beam search
//      decoding with blank/non-blank log-probability merging over collapsed
//      prefixes and deterministic lexicographic tie-breaking.

#define BM_SEQ_MAX_THREADS 16u
#define BM_SEQ_MAX_BEAM_WIDTH 32u

// Exact byte sizes written to output buffers by composable _encode APIs:
//   - ctc_loss_grad_f32_encode:
//       loss_buf:    batch * 4 bytes
//       dlogits_buf: batch * max_time * vocab_size * 4 bytes (when non-NULL)
//   - soft_dtw_f32_encode:
//       dist_buf:    batch * 4 bytes
//       dx_buf:      batch * len_x * dim * 4 bytes (when non-NULL)
//       dy_buf:      batch * len_y * dim * 4 bytes (when non-NULL)
//   - viterbi_f32_encode:
//       path_buf:       batch * max_time * 4 bytes
//       best_score_buf: batch * 4 bytes
//   - crf_f32_encode:
//       log_z_buf:      batch * 4 bytes
//       node_marg_buf:  batch * max_time * num_states * 4 bytes (when non-NULL)
//       trans_marg_buf: num_states * num_states * 4 bytes (when non-NULL)
//   - ctc_beam_search_f32_encode:
//       out_tokens_buf: batch * top_k * max_out_len * 4 bytes
//       out_lens_buf:   batch * top_k * 4 bytes
//       out_scores_buf: batch * top_k * 4 bytes
#define BM_SEQ_F32_BYTES 4u
#define BM_SEQ_I32_BYTES 4u
#define BM_SEQ_U32_BYTES 4u

typedef enum bm_seq_mode {
    BM_SEQ_AUTO = 0,
    BM_SEQ_GPU = 1,
    BM_SEQ_CPU = 2,
    BM_SEQ_HETERO = 3
} bm_seq_mode;

// ---------------------------------------------------------------------------
// 1. Exact Log-Domain CTC Loss & Fused Gradient
// ---------------------------------------------------------------------------
// Inputs:
//   logits[B * T * V]       row-major [b][t][v] float32.
//   in_lens[B]              optional uint32_t (NULL -> uniform max_time);
//                           each entry must satisfy 0 <= in_lens[b] <= T.
//   targets[B * L_max]      row-major [b][l] int32_t (may be NULL only when
//                           max_target_len == 0); active labels l < target_lens[b]
//                           must satisfy 0 <= label < V and label != blank_id.
//   target_lens[B]          optional uint32_t (NULL -> uniform max_target_len);
//                           each entry must satisfy 0 <= target_lens[b] <= L_max.
//
// Gradient contract:
//   - input_is_log_probs == 0: logits are raw unnormalized scores; computes
//       y[t, v] = log_softmax(logits[t])[v], loss = -log Z(y), and
//       dlogits[t, v] = exp(y[t, v]) - exp(log_ab(t, v) - log Z) for t < T_b.
//   - input_is_log_probs != 0: logits are pre-computed log-probabilities y;
//       computes loss = -log Z(y) and
//       dlogits[t, v] = -exp(log_ab(t, v) - log Z) for t < T_b.
//   - Padded frames t >= in_lens[b] always receive dlogits[t, v] = 0.0f.
//   - Impossible lengths (in_lens[b] < target_lens[b] + consecutive_repeats):
//       zero_infinity != 0 -> loss = 0.0f, dlogits = 0.0f;
//       zero_infinity == 0 -> loss = +INFINITY, dlogits = 0.0f.
//   - Empty targets (target_lens[b] == 0):
//       if in_lens[b] == 0 -> loss = 0.0f, dlogits = 0.0f;
//       if in_lens[b] > 0  -> single all-blank path, loss = -sum_t y[t, blank].

typedef struct bm_seq_ctc_desc {
    uint32_t batch;
    uint32_t max_time;
    uint32_t vocab_size;
    uint32_t max_target_len;
    uint32_t blank_id;
    uint32_t input_is_log_probs;
    uint32_t zero_infinity;
} bm_seq_ctc_desc;

bm_status bm_seq_ctc_desc_check(const bm_seq_ctc_desc *desc);

// ---------------------------------------------------------------------------
// 2. Exact Anti-Diagonal Wavefront Soft-DTW Distance & Adjoint Gradient
// ---------------------------------------------------------------------------
// Inputs:
//   x[B * N * D]   row-major [b][i][d] float32.
//   x_lens[B]      optional uint32_t (NULL -> uniform len_x); 1 <= x_lens[b] <= N.
//   y[B * M * D]   row-major [b][j][d] float32.
//   y_lens[B]      optional uint32_t (NULL -> uniform len_y); 1 <= y_lens[b] <= M.
//
// Pairwise cost: C[i, j] = sum_{d=0}^{D-1} (X[i, d] - Y[j, d])^2.
//   - gamma > 0: R[i, j] = C[i-1, j-1] + min_gamma(R[i-1, j], R[i, j-1], R[i-1, j-1])
//     with min_gamma(a, b, c) = -gamma * log(exp(-a/gamma) + exp(-b/gamma) + exp(-c/gamma)).
//     Adjoint E[i, j] = d R[N_b, M_b] / d C[i-1, j-1], and
//       dX[i, d] = sum_j 2 * E[i, j] * (X[i, d] - Y[j, d]),
//       dY[j, d] = sum_i 2 * E[i, j] * (Y[j, d] - X[i, d]).
//   - gamma == 0: exact hard DTW with deterministic tie-breaking preferring
//     diagonal (i-1, j-1), then up (i-1, j), then left (i, j-1); E[i, j] is 1
//     on the unique optimal alignment path and 0 elsewhere.
//   - Padded rows i >= x_lens[b] in dx_out and j >= y_lens[b] in dy_out are 0.0f.

typedef struct bm_seq_soft_dtw_desc {
    uint32_t batch;
    uint32_t len_x;
    uint32_t len_y;
    uint32_t dim;
    float gamma;
} bm_seq_soft_dtw_desc;

bm_status bm_seq_soft_dtw_desc_check(const bm_seq_soft_dtw_desc *desc);

// ---------------------------------------------------------------------------
// 3. Exact Batched Linear-Chain CRF / HMM Forward-Backward & Viterbi Decoding
// ---------------------------------------------------------------------------
// Score of state path y[0 .. T_b-1] in {0 .. K-1}:
//   S(y) = s[y_0] + emit[b, 0, y_0]
//          + sum_{t=1}^{T_b-1} (trans[y_{t-1}, y_t] + emit[b, t, y_t])
//          + f[y_{T_b-1}]
// where start_trans (s) and end_trans (f) default to 0 when NULL, and
// seq_lens[b] (default max_time when NULL) must satisfy 1 <= seq_lens[b] <= T.
//
// Viterbi:
//   - path_out[B * T] holds optimal state indices for 0 <= t < seq_lens[b] and
//     -1 for padded t >= seq_lens[b]. Ties break deterministically toward the
//     lowest state index (strict > update).
//   - best_score_out[B] holds exact maximum path score S(y*).
//
// CRF / HMM forward-backward:
//   - log_z_out[B] holds exact log-partition log sum_y exp(S(y)).
//   - node_marg_out[B * T * K] (optional) holds exact posterior marginals
//     P(y_t = k | x_b) summing to 1 over k for t < seq_lens[b] (0 for padded t).
//   - trans_marg_out[K * K] (optional) holds exact batch-summed transition
//     marginals d(sum_b log Z_b) / d trans[i, j].

typedef struct bm_seq_crf_desc {
    uint32_t batch;
    uint32_t max_time;
    uint32_t num_states;
} bm_seq_crf_desc;

bm_status bm_seq_crf_desc_check(const bm_seq_crf_desc *desc);

// ---------------------------------------------------------------------------
// 4. Exact Batched CTC Greedy & Prefix Beam Search Decoder
// ---------------------------------------------------------------------------
// At each frame 0 <= t < in_lens[b], evaluates blank_id plus the top M_nb
// non-blank tokens (where M_nb = min(V - 1, eff_M), eff_M = prune_top_m when
// prune_top_m > 0 else min(V, max(beam_width * 2, 16))) with deterministic
// lowest-token-id tie-breaking. When V <= eff_M, all V tokens are evaluated
// without pruning.
//
// Merges blank/non-blank log-probabilities (p_b, p_nb) over identical
// collapsed prefixes via logaddexp, prunes to beam_width hypotheses per step
// ordered by descending total score logaddexp(p_b, p_nb) with deterministic
// lexicographic token-sequence tie-breaking (shorter prefix wins if one is a
// prefix of another), and writes top_k decoded beams per batch item:
//   - out_tokens[B * top_k * max_out_len]: decoded token IDs (unused tail = -1).
//   - out_lens[B * top_k]: number of tokens written (min(decoded_len, max_out_len)).
//   - out_scores[B * top_k]: exact log-probability (-INFINITY for missing beams).

typedef struct bm_seq_ctc_beam_desc {
    uint32_t batch;
    uint32_t max_time;
    uint32_t vocab_size;
    uint32_t blank_id;
    uint32_t beam_width;
    uint32_t top_k;
    uint32_t max_out_len;
    uint32_t input_is_log_probs;
    uint32_t prune_top_m;
} bm_seq_ctc_beam_desc;

bm_status bm_seq_ctc_beam_desc_check(const bm_seq_ctc_beam_desc *desc);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core ARM64 NEON)
// threads == 0 selects automatic P-core sizing; threads > BM_SEQ_MAX_THREADS
// returns BM_ERR_RANGE. Safe for concurrent callers.
// ---------------------------------------------------------------------------

bm_status bm_cpu_seq_ctc_loss_grad_f32(const bm_seq_ctc_desc *desc,
                                       const float *logits,
                                       const uint32_t *in_lens,
                                       const int32_t *targets,
                                       const uint32_t *target_lens,
                                       float *loss_out, float *dlogits_out,
                                       uint32_t threads);

bm_status bm_cpu_seq_soft_dtw_f32(const bm_seq_soft_dtw_desc *desc,
                                  const float *x, const uint32_t *x_lens,
                                  const float *y, const uint32_t *y_lens,
                                  float *dist_out, float *dx_out, float *dy_out,
                                  uint32_t threads);

bm_status bm_cpu_seq_viterbi_f32(const bm_seq_crf_desc *desc, const float *emit,
                                 const float *trans, const float *start_trans,
                                 const float *end_trans,
                                 const uint32_t *seq_lens, int32_t *path_out,
                                 float *best_score_out, uint32_t threads);

bm_status bm_cpu_seq_crf_f32(const bm_seq_crf_desc *desc, const float *emit,
                             const float *trans, const float *start_trans,
                             const float *end_trans, const uint32_t *seq_lens,
                             float *log_z_out, float *node_marg_out,
                             float *trans_marg_out, uint32_t threads);

bm_status bm_cpu_seq_ctc_beam_search_f32(const bm_seq_ctc_beam_desc *desc,
                                         const float *logits,
                                         const uint32_t *in_lens,
                                         int32_t *out_tokens,
                                         uint32_t *out_lens, float *out_scores,
                                         uint32_t threads);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core CPU) Sequence DP Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_seq bm_gpu_seq;

// Creates a thread-safe Metal GPU and whole-machine sequence DP engine.
// Either or both of device and queue may be NULL; passing both requires
// queue.device == device (else BM_ERR_ARG). Shaders compile at runtime under
// MTLMathModeSafe into a per-device cached MTLLibrary.
bm_status bm_gpu_seq_create(void *device, void *queue, bm_seq_mode mode,
                            bm_gpu_seq **out, char *message,
                            size_t message_size);

// Releases all Metal resources and scratch pools owned by eng. Accepts NULL.
void bm_gpu_seq_free(bm_gpu_seq *eng);

// Configures the GPU work fraction for BM_SEQ_HETERO: gpu_frac in (0.0f, 1.0f)
// pins the split ratio, gpu_frac == 0.0f restores automatic adaptive balancing,
// and any non-finite or out-of-range value returns BM_ERR_ARG.
bm_status bm_gpu_seq_set_split(bm_gpu_seq *eng, float gpu_frac);

// Composable single-command-buffer GPU encoders (zero host waits). Accept
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte aligned
// offsets. Pre-validate bounds and pre-allocate all scratch before opening any
// compute encoder; recycle scratch via a per-slot MTLSharedEvent pool.

bm_status bm_gpu_seq_ctc_loss_grad_f32_encode(
    bm_gpu_seq *eng, void *command_buffer, const bm_seq_ctc_desc *desc,
    void *logits_buf, size_t logits_off, void *in_lens_buf, size_t in_lens_off,
    void *targets_buf, size_t targets_off, void *target_lens_buf,
    size_t target_lens_off, void *loss_buf, size_t loss_off, void *dlogits_buf,
    size_t dlogits_off);

bm_status bm_gpu_seq_soft_dtw_f32_encode(
    bm_gpu_seq *eng, void *command_buffer, const bm_seq_soft_dtw_desc *desc,
    void *x_buf, size_t x_off, void *x_lens_buf, size_t x_lens_off, void *y_buf,
    size_t y_off, void *y_lens_buf, size_t y_lens_off, void *dist_buf,
    size_t dist_off, void *dx_buf, size_t dx_off, void *dy_buf, size_t dy_off);

bm_status bm_gpu_seq_viterbi_f32_encode(
    bm_gpu_seq *eng, void *command_buffer, const bm_seq_crf_desc *desc,
    void *emit_buf, size_t emit_off, void *trans_buf, size_t trans_off,
    void *start_trans_buf, size_t start_trans_off, void *end_trans_buf,
    size_t end_trans_off, void *seq_lens_buf, size_t seq_lens_off,
    void *path_buf, size_t path_off, void *best_score_buf,
    size_t best_score_off);

bm_status bm_gpu_seq_crf_f32_encode(
    bm_gpu_seq *eng, void *command_buffer, const bm_seq_crf_desc *desc,
    void *emit_buf, size_t emit_off, void *trans_buf, size_t trans_off,
    void *start_trans_buf, size_t start_trans_off, void *end_trans_buf,
    size_t end_trans_off, void *seq_lens_buf, size_t seq_lens_off,
    void *log_z_buf, size_t log_z_off, void *node_marg_buf,
    size_t node_marg_off, void *trans_marg_buf, size_t trans_marg_off);

bm_status bm_gpu_seq_ctc_beam_search_f32_encode(
    bm_gpu_seq *eng, void *command_buffer, const bm_seq_ctc_beam_desc *desc,
    void *logits_buf, size_t logits_off, void *in_lens_buf, size_t in_lens_off,
    void *out_tokens_buf, size_t out_tokens_off, void *out_lens_buf,
    size_t out_lens_off, void *out_scores_buf, size_t out_scores_off);

// Blocking execution APIs honoring the mode chosen at bm_gpu_seq_create.
// Strictly reject MTLStorageModePrivate buffers (BM_ERR_ARG) on every active
// buffer slot when mode is BM_SEQ_CPU or BM_SEQ_HETERO; BM_SEQ_AUTO and
// BM_SEQ_GPU support MTLStorageModePrivate on all sizes including B == 1 /
// T == 1 / N == 1. Safe for concurrent callers sharing eng.
// When gpu_ns_out is non-NULL and GPU execution occurred, writes pure GPU
// timestamp duration in nanoseconds (0.0 on pure CPU runs).

bm_status bm_gpu_seq_ctc_loss_grad_f32(bm_gpu_seq *eng,
                                       const bm_seq_ctc_desc *desc,
                                       void *logits_buf, void *in_lens_buf,
                                       void *targets_buf, void *target_lens_buf,
                                       void *loss_buf, void *dlogits_buf,
                                       double *gpu_ns_out);

bm_status bm_gpu_seq_soft_dtw_f32(bm_gpu_seq *eng,
                                  const bm_seq_soft_dtw_desc *desc, void *x_buf,
                                  void *x_lens_buf, void *y_buf,
                                  void *y_lens_buf, void *dist_buf,
                                  void *dx_buf, void *dy_buf,
                                  double *gpu_ns_out);

bm_status bm_gpu_seq_viterbi_f32(bm_gpu_seq *eng, const bm_seq_crf_desc *desc,
                                 void *emit_buf, void *trans_buf,
                                 void *start_trans_buf, void *end_trans_buf,
                                 void *seq_lens_buf, void *path_buf,
                                 void *best_score_buf, double *gpu_ns_out);

bm_status bm_gpu_seq_crf_f32(bm_gpu_seq *eng, const bm_seq_crf_desc *desc,
                             void *emit_buf, void *trans_buf,
                             void *start_trans_buf, void *end_trans_buf,
                             void *seq_lens_buf, void *log_z_buf,
                             void *node_marg_buf, void *trans_marg_buf,
                             double *gpu_ns_out);

bm_status bm_gpu_seq_ctc_beam_search_f32(bm_gpu_seq *eng,
                                         const bm_seq_ctc_beam_desc *desc,
                                         void *logits_buf, void *in_lens_buf,
                                         void *out_tokens_buf,
                                         void *out_lens_buf,
                                         void *out_scores_buf,
                                         double *gpu_ns_out);

#ifdef __cplusplus
}
#endif

#endif
