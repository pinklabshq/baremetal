// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_CLUSTER_H
#define BAREMETAL_CLUSTER_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal clustering and statistical ML engine across
// Dual-SME2 / 10-core NEON CPU, Metal GPU (MTLMathModeSafe), and unified-memory
// heterogeneous execution:
//   - Zero-materialization fused K-Means Euclidean assignment and multi-step
//     Lloyd's EM (FP32 on CPU/GPU/HETERO, FP64 on Dual-SME2 CPU), with
//     deterministic lowest-index tie-breaking, automatic cancellation-safe
//     direct refinement, and deterministic farthest-point empty-cluster
//     recovery.
//   - Deterministic seeded and greedy K-Means++ initialization via built-in
//     Philox-4x32-10 with O(N * D) incremental D^2 distance updates.
//   - Zero-materialization fused diagonal-covariance Gaussian Mixture Model EM
//     with mean-shifted quadratic expansion, automatic direct fallback, and
//     exact variance flooring (reg_covar >= 1e-6).
//   - Single-pass fused L2-regularized binary logistic regression objective,
//     analytic gradient, and L-BFGS solver using overflow-free softplus.

#define BM_CLUSTER_MAX_THREADS 16u
#define BM_CLUSTER_KMPP_MAX_TRIALS 64u
#define BM_CLUSTER_GMM_MIN_REG_COVAR 1e-6
#define BM_CLUSTER_LOGREG_DEFAULT_LBFGS_M 10u
#define BM_CLUSTER_LOGREG_MAX_LBFGS_M 32u

// Execution placement for bm_gpu_cluster.
typedef enum bm_cluster_mode {
    BM_CLUSTER_AUTO = 0,
    BM_CLUSTER_GPU = 1,
    BM_CLUSTER_CPU = 2,
    BM_CLUSTER_HETERO = 3
} bm_cluster_mode;

// Element precision for data and model parameters.
typedef enum bm_cluster_dtype {
    BM_CLUSTER_F32 = 0,
    BM_CLUSTER_F64 = 1
} bm_cluster_dtype;

// Execution flags for bm_cluster_kmeans_params.flags.
enum {
    // Run exactly max_iters Lloyd's updates without early tolerance stop.
    BM_CLUSTER_KM_FIXED_ITERS = 1u << 0
};

// Execution flags for bm_cluster_gmm_params.flags.
enum {
    // Run exactly max_iters EM updates without early log-likelihood stop.
    BM_CLUSTER_GMM_FIXED_ITERS = 1u << 0
};

// Execution flags for bm_cluster_logreg_params.flags.
enum {
    // Fix intercept b = 0 and omit intercept gradient updates.
    BM_CLUSTER_LOGREG_NO_INTERCEPT = 1u << 0,
    // Run exactly max_iters solver updates without early gradient-norm stop.
    BM_CLUSTER_LOGREG_FIXED_ITERS = 1u << 1
};

// Per-call K-Means controls. Passing NULL selects defaults: BM_CLUSTER_F32,
// max_iters = 100, tol = 1e-4, threads = 0 (auto), flags = 0.
typedef struct bm_cluster_kmeans_params {
    bm_cluster_dtype dtype;
    uint32_t max_iters;
    double tol;
    uint32_t threads;
    uint32_t flags;
} bm_cluster_kmeans_params;

// Post-K-Means diagnostics returned when info != NULL.
typedef struct bm_cluster_kmeans_info {
    uint32_t iters;
    uint32_t empty_recovered;
    double inertia;
    double max_shift;
    int converged;
    double gpu_ns;
} bm_cluster_kmeans_info;

// Per-call K-Means++ controls. Passing NULL selects defaults: BM_CLUSTER_F32,
// seed = 0, n_local_trials = 1, threads = 0, flags = 0.
typedef struct bm_cluster_kmeans_pp_params {
    bm_cluster_dtype dtype;
    uint64_t seed;
    uint32_t n_local_trials;
    uint32_t threads;
    uint32_t flags;
} bm_cluster_kmeans_pp_params;

// Per-call Diagonal GMM EM controls. Passing NULL selects defaults:
// BM_CLUSTER_F32, max_iters = 10, tol = 1e-4, reg_covar = 1e-6, threads = 0,
// flags = 0. When reg_covar != 0.0, it must satisfy reg_covar >= 1e-6.
typedef struct bm_cluster_gmm_params {
    bm_cluster_dtype dtype;
    uint32_t max_iters;
    double tol;
    double reg_covar;
    uint32_t threads;
    uint32_t flags;
} bm_cluster_gmm_params;

// Post-GMM diagnostics returned when info != NULL.
typedef struct bm_cluster_gmm_info {
    uint32_t iters;
    double log_likelihood;
    double ll_change;
    int converged;
    double gpu_ns;
} bm_cluster_gmm_info;

// Per-call L2 Logistic Regression controls. Passing NULL selects defaults:
// BM_CLUSTER_F32, lambda = 0.0, tol = 1e-5, max_iters = 100, lbfgs_m = 10,
// threads = 0, flags = 0.
typedef struct bm_cluster_logreg_params {
    bm_cluster_dtype dtype;
    double lambda;
    double tol;
    uint32_t max_iters;
    uint32_t lbfgs_m;
    uint32_t threads;
    uint32_t flags;
} bm_cluster_logreg_params;

// Post-Logistic-Regression diagnostics returned when info != NULL.
typedef struct bm_cluster_logreg_info {
    uint32_t iters;
    uint32_t evals;
    double loss;
    double grad_b;
    double grad_norm_inf;
    int converged;
    double gpu_ns;
} bm_cluster_logreg_info;

// Parameter validators. NULL is accepted and treated as default values.
bm_status bm_cluster_kmeans_params_check(const bm_cluster_kmeans_params *params);
bm_status
bm_cluster_kmeans_pp_params_check(const bm_cluster_kmeans_pp_params *params);
bm_status bm_cluster_gmm_params_check(const bm_cluster_gmm_params *params);
bm_status bm_cluster_logreg_params_check(const bm_cluster_logreg_params *params);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (Dual-SME2 FMOPA + 10-Core Normal-Mode ARM64 NEON)
// ---------------------------------------------------------------------------

// Exact Euclidean squared-distance assignment over row-major x [n, d] and
// centroids [k, d] (float for BM_CLUSTER_F32, double for BM_CLUSTER_F64).
// Writes labels [n] with deterministic lowest-index tie-breaking and optional
// min_dist_sq [n] (same dtype as x; may be NULL). When info != NULL, writes
// exact float64 inertia sum_i ||x_i - c_{labels[i]}||_2^2. Thread-safe.
bm_status bm_cpu_cluster_kmeans_assign(uint32_t n, uint32_t k, uint32_t d,
                                       const void *x, const void *centroids,
                                       uint32_t *labels, void *min_dist_sq,
                                       const bm_cluster_kmeans_params *params,
                                       bm_cluster_kmeans_info *info);

// Multi-step Lloyd's K-Means EM from initial centroids c_init [k, d] into
// c_out [k, d] (c_out == c_init allowed for in-place updates). Writes final
// labels [n] (optional, may be NULL) and final min_dist_sq [n] (optional, may
// be NULL) strictly matching c_out, with deterministic farthest-point empty
// cluster recovery and exact float64 inertia. Thread-safe.
bm_status bm_cpu_cluster_kmeans_fit(uint32_t n, uint32_t k, uint32_t d,
                                    const void *x, const void *c_init,
                                    void *c_out, uint32_t *labels,
                                    void *min_dist_sq,
                                    const bm_cluster_kmeans_params *params,
                                    bm_cluster_kmeans_info *info);

// Deterministic seeded / greedy K-Means++ initialization selecting k <= n
// centers from row-major x [n, d] via Philox-4x32-10 in O(n * d) per center.
// Writes centroids_out [k, d] and optional chosen_indices [k] (may be NULL).
// Thread-safe.
bm_status bm_cpu_cluster_kmeans_pp(uint32_t n, uint32_t k, uint32_t d,
                                   const void *x, void *centroids_out,
                                   uint32_t *chosen_indices,
                                   const bm_cluster_kmeans_pp_params *params,
                                   bm_cluster_kmeans_info *info);

// Zero-materialization fused diagonal-covariance GMM EM over row-major x
// [n, d]. Reads initial weights_init [k] (> 0, finite), means_init [k, d], and
// vars_init [k, d] (> 0, finite), and writes updated parameters to weights_out,
// means_out, and vars_out (each *_out may equal its matching *_init for
// in-place execution). Writes exact float64 log_likelihood when info != NULL.
// Thread-safe.
bm_status bm_cpu_cluster_gmm_em(uint32_t n, uint32_t k, uint32_t d,
                                const void *x, const void *weights_init,
                                const void *means_init, const void *vars_init,
                                void *weights_out, void *means_out,
                                void *vars_out,
                                const bm_cluster_gmm_params *params,
                                bm_cluster_gmm_info *info);

// Fused L2-regularized binary cross-entropy loss and gradient over row-major
// x [n, d], binary targets y [n] in [0, 1], weights w [d], and intercept b
// (forced to 0.0 when BM_CLUSTER_LOGREG_NO_INTERCEPT is set):
//   L(w, b) = (1/n) * sum_i [softplus(x_i . w + b) - y_i * (x_i . w + b)]
//             + 0.5 * lambda * ||w||_2^2
//   grad_w  = (1/n) * X^T (sigmoid(X w + b) - y) + lambda * w
//   grad_b  = (1/n) * sum_i (sigmoid(x_i . w + b) - y_i)
// Writes grad_w_out [d], optional *grad_b_out, optional *loss_out, and optional
// *info. Thread-safe.
bm_status bm_cpu_cluster_logreg_grad(uint32_t n, uint32_t d, const void *x,
                                     const void *y, const void *w, double b,
                                     void *grad_w_out, double *grad_b_out,
                                     double *loss_out,
                                     const bm_cluster_logreg_params *params,
                                     bm_cluster_logreg_info *info);

// Multi-step L-BFGS solver with Armijo backtracking line search minimizing the
// L2-regularized binary cross-entropy objective. w_init [d] may be NULL (zero
// initialization) or equal to w_out [d]. b_out may be NULL when
// BM_CLUSTER_LOGREG_NO_INTERCEPT is set. Thread-safe.
bm_status bm_cpu_cluster_logreg_fit(uint32_t n, uint32_t d, const void *x,
                                    const void *y, const void *w_init,
                                    double b_init, void *w_out, double *b_out,
                                    const bm_cluster_logreg_params *params,
                                    bm_cluster_logreg_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + Dual-SME2 CPU) Cluster Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_cluster bm_gpu_cluster;

// Creates a thread-safe Metal GPU / whole-machine clustering context. Either or
// both of device and queue may be NULL; passing both requires queue.device ==
// device. Compiles all Metal shaders at runtime under MTLMathModeSafe into a
// per-device cached MTLLibrary.
bm_status bm_gpu_cluster_create(void *device, void *queue, bm_cluster_mode mode,
                                bm_gpu_cluster **out, char *message,
                                size_t message_size);

// Releases all resources owned by ctx. NULL is a no-op.
void bm_gpu_cluster_free(bm_gpu_cluster *ctx);

// Overrides the GPU sample fraction in (0, 1] for BM_CLUSTER_HETERO splits, or
// restores automatic adaptive calibration when gpu_frac <= 0.0f.
bm_status bm_gpu_cluster_set_split(bm_gpu_cluster *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders (BM_CLUSTER_F32
// only; BM_CLUSTER_F64 returns BM_ERR_UNSUPPORTED). Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets. Reject undersized, unaligned, wrong-device, or illegally
// overlapping buffer ranges with BM_ERR_ARG.
bm_status bm_gpu_cluster_kmeans_assign_encode(
    bm_gpu_cluster *ctx, void *cb, uint32_t n, uint32_t k, uint32_t d,
    void *x_buf, size_t x_off, void *c_buf, size_t c_off, void *labels_buf,
    size_t labels_off, void *min_dist_buf, size_t min_dist_off,
    const bm_cluster_kmeans_params *params);

bm_status bm_gpu_cluster_kmeans_fit_encode(
    bm_gpu_cluster *ctx, void *cb, uint32_t n, uint32_t k, uint32_t d,
    void *x_buf, size_t x_off, void *c_init_buf, size_t c_init_off,
    void *c_out_buf, size_t c_out_off, void *labels_buf, size_t labels_off,
    void *min_dist_buf, size_t min_dist_off,
    const bm_cluster_kmeans_params *params);

// ll_out_buf (optional float32 scalar holding total log-likelihood) may be NULL.
bm_status bm_gpu_cluster_gmm_em_encode(
    bm_gpu_cluster *ctx, void *cb, uint32_t n, uint32_t k, uint32_t d,
    void *x_buf, size_t x_off, void *w_init_buf, size_t w_init_off,
    void *mu_init_buf, size_t mu_init_off, void *var_init_buf,
    size_t var_init_off, void *w_out_buf, size_t w_out_off, void *mu_out_buf,
    size_t mu_out_off, void *var_out_buf, size_t var_out_off, void *ll_out_buf,
    size_t ll_out_off, const bm_cluster_gmm_params *params);

// out_scalars_buf (optional float32[2] holding {loss, grad_b}) may be NULL.
bm_status bm_gpu_cluster_logreg_grad_encode(
    bm_gpu_cluster *ctx, void *cb, uint32_t n, uint32_t d, void *x_buf,
    size_t x_off, void *y_buf, size_t y_off, void *w_buf, size_t w_off, float b,
    void *grad_w_buf, size_t grad_w_off, void *out_scalars_buf,
    size_t out_scalars_off, const bm_cluster_logreg_params *params);

// Synchronous operations honoring ctx's configured bm_cluster_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active buffer
// slot under BM_CLUSTER_CPU and BM_CLUSTER_HETERO with BM_ERR_ARG; support
// MTLStorageModePrivate cleanly under BM_CLUSTER_GPU and BM_CLUSTER_AUTO
// (routing FP32 to GPU; FP64 returns BM_ERR_UNSUPPORTED on GPU/HETERO and on
// private AUTO buffers). Passing info == NULL uses steady-state MTLSharedEvent
// spin waits after initial hetero calibration. Thread-safe.
bm_status bm_gpu_cluster_kmeans_assign(bm_gpu_cluster *ctx, uint32_t n,
                                       uint32_t k, uint32_t d, void *x_buf,
                                       void *c_buf, void *labels_buf,
                                       void *min_dist_buf,
                                       const bm_cluster_kmeans_params *params,
                                       bm_cluster_kmeans_info *info);

bm_status bm_gpu_cluster_kmeans_fit(bm_gpu_cluster *ctx, uint32_t n, uint32_t k,
                                    uint32_t d, void *x_buf, void *c_init_buf,
                                    void *c_out_buf, void *labels_buf,
                                    void *min_dist_buf,
                                    const bm_cluster_kmeans_params *params,
                                    bm_cluster_kmeans_info *info);

bm_status bm_gpu_cluster_kmeans_pp(bm_gpu_cluster *ctx, uint32_t n, uint32_t k,
                                   uint32_t d, void *x_buf, void *c_out_buf,
                                   void *chosen_indices_buf,
                                   const bm_cluster_kmeans_pp_params *params,
                                   bm_cluster_kmeans_info *info);

bm_status bm_gpu_cluster_gmm_em(bm_gpu_cluster *ctx, uint32_t n, uint32_t k,
                                uint32_t d, void *x_buf, void *w_init_buf,
                                void *mu_init_buf, void *var_init_buf,
                                void *w_out_buf, void *mu_out_buf,
                                void *var_out_buf,
                                const bm_cluster_gmm_params *params,
                                bm_cluster_gmm_info *info);

bm_status bm_gpu_cluster_logreg_grad(bm_gpu_cluster *ctx, uint32_t n,
                                     uint32_t d, void *x_buf, void *y_buf,
                                     void *w_buf, float b, void *grad_w_buf,
                                     void *out_scalars_buf,
                                     const bm_cluster_logreg_params *params,
                                     bm_cluster_logreg_info *info);

bm_status bm_gpu_cluster_logreg_fit(bm_gpu_cluster *ctx, uint32_t n, uint32_t d,
                                    void *x_buf, void *y_buf, void *w_init_buf,
                                    float b_init, void *w_out_buf, float *b_out,
                                    const bm_cluster_logreg_params *params,
                                    bm_cluster_logreg_info *info);

#ifdef __cplusplus
}
#endif

#endif
