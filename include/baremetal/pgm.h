// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_PGM_H
#define BAREMETAL_PGM_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Probabilistic Graphical Models, Exact Tree
// Inference, Damped Loopy Belief Propagation, TRW-S/MPLP Dual-Decomposition
// MAP, Graphical Lasso Sparse Precision Estimation, LDA Variational CAVI, and
// Chow-Liu Structure Learning engine across 10-core pure normal-mode ARM64
// NEON CPU (src/cpu_pgm.c), 20-core runtime-compiled Metal GPU (src/gpu_pgm.m,
// MTLMathModeSafe), and zero-copy unified-memory concurrent GPU + CPU
// execution (BM_PGM_HETERO), with zero Apple compute framework dependencies:
//   1. Batched Exact Tree-Structured Pairwise MRF Belief Propagation
//      (upward-downward log-domain sum-product marginals, pairwise marginals,
//      exact log Z, and max-product global MAP states & energy).
//   2. Single-CB Parallel Damped Log-Domain Loopy Belief Propagation
//      (sum-product and max-product on general sparse-CSR pairwise factor
//      graphs with early convergence exit and exact Bethe free energy).
//   3. Single-CB Parallel Tree-Reweighted / Edge-Colored MPLP Dual-
//      Decomposition MAP Solver (monotonic non-increasing dual upper bound
//      D(mu), weak duality P(x) <= D(mu), exact integrality gap, and
//      vertex-colored ICM primal decoding).
//   4. Batched Graphical Lasso (Witten-Friedman-Tibshirani Block Coordinate
//      Descent) Sparse Inverse-Covariance Estimation (symmetric positive-
//      definite precision Theta, covariance W = Theta^-1, exact duality gap,
//      and isolated-node screening).
//   5. Batched Coordinate-Ascent Mean-Field Variational Inference (CAVI) for
//      Latent Dirichlet Allocation & Dirichlet-Multinomial Topic Models
//      (exact baremetal digamma/lgamma, log-sum-exp responsibilities phi,
//      Dirichlet parameters gamma, exact document ELBO, and sufficient
//      statistics).
//   6. Batched Exact Pairwise Mutual Information Matrix & Chow-Liu
//      Maximum-Weight Spanning Tree Structure Learning (bitplane popcount
//      exact joint histograms, Dirichlet smoothing, marginal entropies,
//      canonical Prim MST parent array, total tree MI, and exact BIC score).
//
// Buffer & composable Metal _encode conventions:
//   - All buffer byte offsets passed to _encode APIs must be 4-byte aligned
//     (off = 4 is supported on every buffer slot; guarded against 32-bit
//     shader-offset wraparound).
//   - Every _encode API accepts an optional summary buffer
//     (BM_PGM_SUMMARY_WORDS 32-bit words = 48 bytes):
//       words[0..2]  (float):    operation metrics {total, aux, peak}
//       words[3]     (float):    status code: 0.0f = BM_OK,
//                                1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE,
//                                3.0f = BM_ERR_MEMORY
//       words[4..7]  (uint32_t): primary exact counts
//       words[8]     (uint32_t): max iterations / steps
//       words[9..10] (float):    scaled sum-of-squares pair {sc, ss}
//       words[11]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE,
//                                4 = MEMORY)

#define BM_PGM_MAX_THREADS 16u
#define BM_PGM_NO_PARENT 0xFFFFFFFFu
#define BM_PGM_MAX_TREE_K 64u
#define BM_PGM_MAX_LBP_K 32u
#define BM_PGM_MAX_TRW_K 32u
#define BM_PGM_MAX_GLASSO_P 128u
#define BM_PGM_MAX_CAVI_K 128u
#define BM_PGM_MAX_CL_K 16u
#define BM_PGM_MAX_CL_N 1024u
#define BM_PGM_SUMMARY_WORDS 12u

// Execution placement for bm_gpu_pgm.
typedef enum bm_pgm_mode {
    BM_PGM_AUTO = 0,
    BM_PGM_GPU = 1,
    BM_PGM_CPU = 2,
    BM_PGM_HETERO = 3
} bm_pgm_mode;

// Inference mode for exact tree and loopy belief propagation.
typedef enum bm_pgm_inference {
    BM_PGM_SUM_PRODUCT = 0, // marginals + log Z / Bethe free energy
    BM_PGM_MAX_PRODUCT = 1, // global MAP / max-marginals
    BM_PGM_BOTH = 2         // tree_exact only: sum-product AND max-product
} bm_pgm_inference;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL omits an
// optional buffer.
typedef struct bm_pgm_buf {
    void *buf;
    size_t off;
} bm_pgm_buf;

// 1. Batched Exact Tree-Structured Pairwise MRF parameters.
//    parent[N]: uint32_t parent of node i (BM_PGM_NO_PARENT for unique root).
//    unary[B, N, K]: log-potential theta_i(x_i).
//    pairwise[B, N, K, K]: for non-root i, psi_{parent[i], i}(x_parent, x_i);
//                          slot [b, root, :, :] is ignored.
typedef struct bm_pgm_tree_params {
    uint32_t batch;        // B >= 1
    uint32_t n_nodes;      // N >= 2
    uint32_t n_states;     // K in [2, BM_PGM_MAX_TREE_K]
    bm_pgm_inference kind; // SUM_PRODUCT, MAX_PRODUCT, or BOTH
    uint32_t threads;      // 0 = auto, <= BM_PGM_MAX_THREADS
    uint32_t flags;        // must be 0
} bm_pgm_tree_params;

// 2. Damped Log-Domain Loopy Belief Propagation parameters.
//    Sparse CSR over 2*E directed half-edges: row_ptr[N+1], col_idx[2E],
//    rev_idx[2E], edge_id[2E]. For undirected edge e = {u, v} with u < v,
//    pairwise[b, e, a, c] = psi_e(x_u = a, x_v = c).
typedef struct bm_pgm_lbp_params {
    uint32_t batch;        // B >= 1
    uint32_t n_nodes;      // N >= 2
    uint32_t n_edges;      // undirected edges E >= 0
    uint32_t n_states;     // K in [2, BM_PGM_MAX_LBP_K]
    bm_pgm_inference kind; // SUM_PRODUCT or MAX_PRODUCT
    uint32_t max_iters;    // 0 = default (50), <= 500
    float damping;         // finite in [0, 1) (default 0.5f)
    float tol;             // 0 = default (1e-5f), else finite in (0, 1)
    uint32_t threads;      // 0 = auto, <= BM_PGM_MAX_THREADS
    uint32_t flags;        // must be 0
} bm_pgm_lbp_params;

// 3. Parallel TRW-S / MPLP Dual-Decomposition MAP parameters.
//    Uses the same canonical sparse-CSR graph layout as LBP. Optional rho[E]
//    overrides edge-appearance weights in (0, 1]; NULL uses default_rho.
typedef struct bm_pgm_trw_params {
    uint32_t batch;     // B >= 1
    uint32_t n_nodes;   // N >= 2
    uint32_t n_edges;   // undirected edges E >= 0
    uint32_t n_states;  // K in [2, BM_PGM_MAX_TRW_K]
    uint32_t max_iters; // 0 = default (50), <= 500
    float default_rho;  // 0 = default (0.5f), else finite in (0, 1]
    float tol;          // 0 = default (1e-5f), else finite in (0, 1)
    uint32_t threads;   // 0 = auto, <= BM_PGM_MAX_THREADS
    uint32_t flags;     // must be 0
} bm_pgm_trw_params;

// 4. Batched Graphical Lasso (GLASSO BCD) parameters.
//    S[B, P, P]: empirical symmetric PSD covariance matrices (S_ii > 0).
//    Optional lambda_vec[B] overrides scalar params->lambda per batch item.
typedef struct bm_pgm_glasso_params {
    uint32_t batch;     // B >= 1
    uint32_t dim;       // P in [2, BM_PGM_MAX_GLASSO_P]
    uint32_t max_iters; // 0 = default (100), <= 1000
    float lambda;       // off-diagonal L1 penalty > 0 finite
    float tol;          // 0 = default (1e-5f), else finite in (0, 1)
    uint32_t threads;   // 0 = auto, <= BM_PGM_MAX_THREADS
    uint32_t flags;     // must be 0
} bm_pgm_glasso_params;

// 5. Batched LDA / Dirichlet-Multinomial Variational E-Step CAVI parameters.
//    Sparse CSR documents: doc_ptr[B+1], word_ids[nnz] (< V),
//    word_counts[nnz] (>= 0). alpha[K] > 0, beta[K, V] > 0.
typedef struct bm_pgm_cavi_params {
    uint32_t batch;      // B documents >= 1
    uint32_t vocab_size; // V >= 1
    uint32_t nnz;        // total CSR entries == doc_ptr[B]
    uint32_t n_topics;   // K in [1, BM_PGM_MAX_CAVI_K]
    uint32_t max_iters;  // 0 = default (20), <= 200
    float tol;           // 0 = default (1e-5f), else finite in (0, 1)
    uint32_t threads;    // 0 = auto, <= BM_PGM_MAX_THREADS
    uint32_t flags;      // must be 0
} bm_pgm_cavi_params;

// 6. Batched Pairwise Mutual Information & Chow-Liu MST parameters.
//    data[B, M, N]: uint32_t discrete observations in [0, K).
typedef struct bm_pgm_chow_liu_params {
    uint32_t batch;     // B datasets >= 1
    uint32_t n_samples; // M >= 1
    uint32_t n_vars;    // N in [2, BM_PGM_MAX_CL_N]
    uint32_t n_states;  // K in [2, BM_PGM_MAX_CL_K]
    float smoothing;    // Dirichlet pseudocount >= 0 finite (default 0.0f)
    uint32_t threads;   // 0 = auto, <= BM_PGM_MAX_THREADS
    uint32_t flags;     // must be 0
} bm_pgm_chow_liu_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to keep steady-state MTLSharedEvent spin waits without timestamp
// readback overhead. Exact uint32_t counts are populated even when output
// buffers use MTLStorageModePrivate.
typedef struct bm_pgm_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iterations;
    uint32_t counts[4];
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_pgm_info;

// ---------------------------------------------------------------------------
// Default Constructors, Parameter Validators (NONFINITE > RANGE > ARG) &
// Sparse-CSR Topology Builder
// ---------------------------------------------------------------------------

bm_pgm_tree_params bm_pgm_tree_params_default(uint32_t batch, uint32_t n_nodes,
                                              uint32_t n_states,
                                              bm_pgm_inference kind);
bm_pgm_lbp_params bm_pgm_lbp_params_default(uint32_t batch, uint32_t n_nodes,
                                            uint32_t n_edges, uint32_t n_states,
                                            bm_pgm_inference kind);
bm_pgm_trw_params bm_pgm_trw_params_default(uint32_t batch, uint32_t n_nodes,
                                            uint32_t n_edges,
                                            uint32_t n_states);
bm_pgm_glasso_params bm_pgm_glasso_params_default(uint32_t batch, uint32_t dim,
                                                  float lambda);
bm_pgm_cavi_params bm_pgm_cavi_params_default(uint32_t batch,
                                              uint32_t vocab_size, uint32_t nnz,
                                              uint32_t n_topics);
bm_pgm_chow_liu_params bm_pgm_chow_liu_params_default(uint32_t batch,
                                                      uint32_t n_samples,
                                                      uint32_t n_vars,
                                                      uint32_t n_states);

bm_status bm_pgm_tree_params_check(const bm_pgm_tree_params *p);
bm_status bm_pgm_lbp_params_check(const bm_pgm_lbp_params *p);
bm_status bm_pgm_trw_params_check(const bm_pgm_trw_params *p);
bm_status bm_pgm_glasso_params_check(const bm_pgm_glasso_params *p);
bm_status bm_pgm_cavi_params_check(const bm_pgm_cavi_params *p);
bm_status bm_pgm_chow_liu_params_check(const bm_pgm_chow_liu_params *p);

// Builds a canonical sparse-CSR graph from undirected edges (edge_u[e],
// edge_v[e]). Rejects self-loops, out-of-range endpoints, and duplicate
// undirected edges with BM_ERR_RANGE.
bm_status bm_pgm_csr_from_edges(uint32_t n_nodes, uint32_t n_edges,
                                const uint32_t *edge_u, const uint32_t *edge_v,
                                uint32_t *row_ptr_out, uint32_t *col_idx_out,
                                uint32_t *rev_idx_out, uint32_t *edge_id_out);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_pgm_tree_exact_f32(const uint32_t *parent, const float *unary,
                                    const float *pairwise, float *node_marg_out,
                                    float *edge_marg_out, float *log_z_out,
                                    uint32_t *map_states_out,
                                    float *map_energy_out,
                                    const bm_pgm_tree_params *params,
                                    bm_pgm_info *info);

bm_status bm_cpu_pgm_lbp_f32(const uint32_t *row_ptr, const uint32_t *col_idx,
                             const uint32_t *rev_idx, const uint32_t *edge_id,
                             const float *unary, const float *pairwise,
                             float *node_belief_out, float *edge_belief_out,
                             uint32_t *map_states_out, float *bethe_fe_out,
                             uint32_t *iters_out,
                             const bm_pgm_lbp_params *params,
                             bm_pgm_info *info);

bm_status bm_cpu_pgm_trw_map_f32(const uint32_t *row_ptr,
                                 const uint32_t *col_idx,
                                 const uint32_t *rev_idx,
                                 const uint32_t *edge_id, const float *unary,
                                 const float *pairwise, const float *rho,
                                 uint32_t *map_states_out,
                                 float *dual_bound_out, float *primal_score_out,
                                 float *gap_out, uint32_t *iters_out,
                                 const bm_pgm_trw_params *params,
                                 bm_pgm_info *info);

bm_status bm_cpu_pgm_glasso_f32(const float *S, const float *lambda_vec,
                                float *theta_out, float *cov_out,
                                float *gap_out, uint32_t *iters_out,
                                const bm_pgm_glasso_params *params,
                                bm_pgm_info *info);

bm_status bm_cpu_pgm_cavi_f32(const uint32_t *doc_ptr, const uint32_t *word_ids,
                              const float *word_counts, const float *alpha,
                              const float *beta, float *gamma_out,
                              float *phi_out, float *elbo_out,
                              float *sstats_out, uint32_t *iters_out,
                              const bm_pgm_cavi_params *params,
                              bm_pgm_info *info);

bm_status bm_cpu_pgm_chow_liu_f32(const uint32_t *data, float *mi_out,
                                  float *entropy_out, uint32_t *parent_out,
                                  float *tree_mi_out, float *bic_out,
                                  const bm_pgm_chow_liu_params *params,
                                  bm_pgm_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core CPU) PGM Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_pgm bm_gpu_pgm;

bm_status bm_gpu_pgm_create(void *device, void *queue, bm_pgm_mode mode,
                            bm_gpu_pgm **out, char *message,
                            size_t message_size);
void bm_gpu_pgm_free(bm_gpu_pgm *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_PGM_HETERO splits, or restores
// adaptive shape-keyed calibration when gpu_frac == 0.0f. Values outside
// [0.0f, 1.0f) return BM_ERR_RANGE; non-finite values return BM_ERR_NONFINITE.
bm_status bm_gpu_pgm_set_split(bm_gpu_pgm *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off = 4 supported on every buffer slot, guarded against 32-bit
// shader-offset wraparound). Validate ALL arguments, device ownership, bounds,
// full M x M and M x N overlaps, PSO threadgroup/simdgroup invariants, and
// pre-allocate ALL scratch buffers (enforcing UINT32_MAX per-buffer & 4 GiB
// total caps) BEFORE opening [cb computeCommandEncoder]. Recycle scratch via a
// per-slot MTLSharedEvent pool with zero completion handlers.
//
// Documented exact output byte lengths (verified with 0xA5 guard canaries
// immediately following off + documented_bytes):
//   - tree_exact_f32_encode: node_marg_out (B*N*K*4 B, req for SUM/BOTH),
//                            edge_marg_out (B*N*K*K*4 B, opt),
//                            log_z_out (B*4 B, req for SUM/BOTH),
//                            map_states_out (B*N*4 B, req for MAX/BOTH),
//                            map_energy_out (B*4 B, req for MAX/BOTH),
//                            summary (48 B, opt)
//   - lbp_f32_encode:        node_belief_out (B*N*K*4 B),
//                            edge_belief_out (B*E*K*K*4 B, opt),
//                            map_states_out (B*N*4 B, opt),
//                            bethe_fe_out (B*4 B, opt),
//                            iters_out (B*4 B, opt), summary (48 B, opt)
//   - trw_map_f32_encode:    map_states_out (B*N*4 B),
//                            dual_bound_out (B*4 B),
//                            primal_score_out (B*4 B),
//                            gap_out (B*4 B, opt),
//                            iters_out (B*4 B, opt), summary (48 B, opt)
//   - glasso_f32_encode:     theta_out (B*P*P*4 B),
//                            cov_out (B*P*P*4 B, opt),
//                            gap_out (B*4 B, opt),
//                            iters_out (B*4 B, opt), summary (48 B, opt)
//   - cavi_f32_encode:       gamma_out (B*K*4 B),
//                            phi_out (nnz*K*4 B, opt),
//                            elbo_out (B*4 B, opt),
//                            sstats_out (K*V*4 B, opt),
//                            iters_out (B*4 B, opt), summary (48 B, opt)
//   - chow_liu_f32_encode:   mi_out (B*N*N*4 B),
//                            entropy_out (B*N*4 B, opt),
//                            parent_out (B*N*4 B, opt),
//                            tree_mi_out (B*4 B, opt),
//                            bic_out (B*4 B, opt), summary (48 B, opt)

bm_status bm_gpu_pgm_tree_exact_f32_encode(
    bm_gpu_pgm *ctx, void *cb, bm_pgm_buf parent, bm_pgm_buf unary,
    bm_pgm_buf pairwise, bm_pgm_buf node_marg_out, bm_pgm_buf edge_marg_out,
    bm_pgm_buf log_z_out, bm_pgm_buf map_states_out, bm_pgm_buf map_energy_out,
    bm_pgm_buf summary, const bm_pgm_tree_params *params);

bm_status bm_gpu_pgm_lbp_f32_encode(
    bm_gpu_pgm *ctx, void *cb, bm_pgm_buf row_ptr, bm_pgm_buf col_idx,
    bm_pgm_buf rev_idx, bm_pgm_buf edge_id, bm_pgm_buf unary,
    bm_pgm_buf pairwise, bm_pgm_buf node_belief_out, bm_pgm_buf edge_belief_out,
    bm_pgm_buf map_states_out, bm_pgm_buf bethe_fe_out, bm_pgm_buf iters_out,
    bm_pgm_buf summary, const bm_pgm_lbp_params *params);

bm_status bm_gpu_pgm_trw_map_f32_encode(
    bm_gpu_pgm *ctx, void *cb, bm_pgm_buf row_ptr, bm_pgm_buf col_idx,
    bm_pgm_buf rev_idx, bm_pgm_buf edge_id, bm_pgm_buf unary,
    bm_pgm_buf pairwise, bm_pgm_buf rho, bm_pgm_buf map_states_out,
    bm_pgm_buf dual_bound_out, bm_pgm_buf primal_score_out, bm_pgm_buf gap_out,
    bm_pgm_buf iters_out, bm_pgm_buf summary, const bm_pgm_trw_params *params);

bm_status bm_gpu_pgm_glasso_f32_encode(
    bm_gpu_pgm *ctx, void *cb, bm_pgm_buf S, bm_pgm_buf lambda_vec,
    bm_pgm_buf theta_out, bm_pgm_buf cov_out, bm_pgm_buf gap_out,
    bm_pgm_buf iters_out, bm_pgm_buf summary,
    const bm_pgm_glasso_params *params);

bm_status bm_gpu_pgm_cavi_f32_encode(
    bm_gpu_pgm *ctx, void *cb, bm_pgm_buf doc_ptr, bm_pgm_buf word_ids,
    bm_pgm_buf word_counts, bm_pgm_buf alpha, bm_pgm_buf beta,
    bm_pgm_buf gamma_out, bm_pgm_buf phi_out, bm_pgm_buf elbo_out,
    bm_pgm_buf sstats_out, bm_pgm_buf iters_out, bm_pgm_buf summary,
    const bm_pgm_cavi_params *params);

bm_status bm_gpu_pgm_chow_liu_f32_encode(
    bm_gpu_pgm *ctx, void *cb, bm_pgm_buf data, bm_pgm_buf mi_out,
    bm_pgm_buf entropy_out, bm_pgm_buf parent_out, bm_pgm_buf tree_mi_out,
    bm_pgm_buf bic_out, bm_pgm_buf summary,
    const bm_pgm_chow_liu_params *params);

// Synchronous operations honoring ctx's configured bm_pgm_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_PGM_CPU and BM_PGM_HETERO with BM_ERR_ARG; accept
// MTLStorageModePrivate cleanly under BM_PGM_GPU and BM_PGM_AUTO (routing to
// GPU whenever any buffer is private). Safe for concurrent callers sharing ctx.

bm_status bm_gpu_pgm_tree_exact_f32(
    bm_gpu_pgm *ctx, bm_pgm_buf parent, bm_pgm_buf unary, bm_pgm_buf pairwise,
    bm_pgm_buf node_marg_out, bm_pgm_buf edge_marg_out, bm_pgm_buf log_z_out,
    bm_pgm_buf map_states_out, bm_pgm_buf map_energy_out,
    const bm_pgm_tree_params *params, bm_pgm_info *info);

bm_status bm_gpu_pgm_lbp_f32(bm_gpu_pgm *ctx, bm_pgm_buf row_ptr,
                             bm_pgm_buf col_idx, bm_pgm_buf rev_idx,
                             bm_pgm_buf edge_id, bm_pgm_buf unary,
                             bm_pgm_buf pairwise, bm_pgm_buf node_belief_out,
                             bm_pgm_buf edge_belief_out,
                             bm_pgm_buf map_states_out, bm_pgm_buf bethe_fe_out,
                             bm_pgm_buf iters_out,
                             const bm_pgm_lbp_params *params,
                             bm_pgm_info *info);

bm_status bm_gpu_pgm_trw_map_f32(bm_gpu_pgm *ctx, bm_pgm_buf row_ptr,
                                 bm_pgm_buf col_idx, bm_pgm_buf rev_idx,
                                 bm_pgm_buf edge_id, bm_pgm_buf unary,
                                 bm_pgm_buf pairwise, bm_pgm_buf rho,
                                 bm_pgm_buf map_states_out,
                                 bm_pgm_buf dual_bound_out,
                                 bm_pgm_buf primal_score_out,
                                 bm_pgm_buf gap_out, bm_pgm_buf iters_out,
                                 const bm_pgm_trw_params *params,
                                 bm_pgm_info *info);

bm_status bm_gpu_pgm_glasso_f32(bm_gpu_pgm *ctx, bm_pgm_buf S,
                                bm_pgm_buf lambda_vec, bm_pgm_buf theta_out,
                                bm_pgm_buf cov_out, bm_pgm_buf gap_out,
                                bm_pgm_buf iters_out,
                                const bm_pgm_glasso_params *params,
                                bm_pgm_info *info);

bm_status bm_gpu_pgm_cavi_f32(bm_gpu_pgm *ctx, bm_pgm_buf doc_ptr,
                              bm_pgm_buf word_ids, bm_pgm_buf word_counts,
                              bm_pgm_buf alpha, bm_pgm_buf beta,
                              bm_pgm_buf gamma_out, bm_pgm_buf phi_out,
                              bm_pgm_buf elbo_out, bm_pgm_buf sstats_out,
                              bm_pgm_buf iters_out,
                              const bm_pgm_cavi_params *params,
                              bm_pgm_info *info);

bm_status bm_gpu_pgm_chow_liu_f32(bm_gpu_pgm *ctx, bm_pgm_buf data,
                                  bm_pgm_buf mi_out, bm_pgm_buf entropy_out,
                                  bm_pgm_buf parent_out, bm_pgm_buf tree_mi_out,
                                  bm_pgm_buf bic_out,
                                  const bm_pgm_chow_liu_params *params,
                                  bm_pgm_info *info);

#ifdef __cplusplus
}
#endif

#endif
