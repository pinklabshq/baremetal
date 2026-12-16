// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_OT_H
#define BAREMETAL_OT_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Optimal Transport, Flash-Sinkhorn, Sliced
// Wasserstein, and Auction Linear Sum Assignment engine across 10-core NEON +
// Dual-SME2 CPU, 20-core Metal GPU (MTLMathModeSafe), and unified-memory
// heterogeneous execution:
//   - Zero-materialization "Flash-Sinkhorn" log-domain entropic optimal
//     transport over point clouds X[n, d] and Y[m, d] with O(n + m) working
//     memory (never materializing the n x m cost matrix in DRAM), supporting
//     L2^2, L2, and Cosine cost metrics, balanced Sinkhorn-Knopp and unbalanced
//     KL-penalized Sinkhorn (tau = rho / (rho + eps)), geometric epsilon-
//     scaling annealing, and debiased Sinkhorn divergence div_eps(a, b).
//   - Exact dense-cost matrix log-domain Sinkhorn over arbitrary asymmetric
//     C[n, m] with optional materialized transport plan P[n, m].
//   - Zero-materialization FlashAttention-style barycentric transport map
//     T_i = (sum_j P_ij V_j) / (sum_j P_ij) in O(n * k) output memory.
//   - Exact 1D and Sliced Wasserstein-p (p = 1 or p = 2) distance over L
//     deterministic Philox-4x32-10 L2-normalized (or block-orthogonalized or
//     caller-supplied) projection directions, supporting both uniform (n == m)
//     and general weighted (a[n], b[m]) quantile CDF merges.
//   - Parallel Bertsekas epsilon-scaling Auction Linear Sum Assignment over
//     square cost matrices C[n, n], guaranteeing a valid bijection assign[n]
//     with deterministic lowest-row tie-breaking and monotonic price updates.

#define BM_OT_MAX_THREADS 16u
#define BM_OT_SINKHORN_SUMMARY_FLOATS 4u
#define BM_OT_SW_OUT_FLOATS 1u
#define BM_OT_AUCTION_SUMMARY_FLOATS 4u

// Execution placement for bm_gpu_ot.
typedef enum bm_ot_mode {
    BM_OT_AUTO = 0,
    BM_OT_GPU = 1,
    BM_OT_CPU = 2,
    BM_OT_HETERO = 3
} bm_ot_mode;

// Point-cloud ground cost metric for Flash-Sinkhorn and Barycentric Map.
//   - BM_OT_METRIC_L2_SQ:  C_ij = max(0, ||x_i||^2 + ||y_j||^2 - 2 x_i . y_j)
//   - BM_OT_METRIC_L2:     C_ij = sqrt(max(0, ||x_i||^2 + ||y_j||^2 - 2 x_i . y_j))
//   - BM_OT_METRIC_COSINE: C_ij = 1 - clamp((x_i . y_j) * inv_nx * inv_ny, -1, 1)
//     where inv_n = (||v|| > 0) ? 1 / ||v|| : 0.
typedef enum bm_ot_metric {
    BM_OT_METRIC_L2_SQ = 0,
    BM_OT_METRIC_L2 = 1,
    BM_OT_METRIC_COSINE = 2
} bm_ot_metric;

// Execution flags for bm_ot_sinkhorn_params.flags.
enum {
    // Run exact max_iters updates without early convergence exit.
    BM_OT_SINKHORN_FIXED_ITERS = 1u << 0,
    // Also evaluate symmetric self-OT terms OT_eps(a, a) and OT_eps(b, b) to
    // populate info->sinkhorn_div = OT_eps(a, b) - 0.5*OT_eps(a, a) - 0.5*OT_eps(b, b).
    // Supported on point-cloud Flash-Sinkhorn (synchronous API).
    BM_OT_SINKHORN_COMPUTE_DIVERGENCE = 1u << 1,
    // Force exact <P, C> transport cost evaluation even when info == NULL.
    BM_OT_SINKHORN_COMPUTE_COST = 1u << 2
};

// Execution flags for bm_ot_sw_params.flags.
enum {
    // Block-orthogonalize generated Philox directions in blocks of min(d, rem)
    // via modified Gram-Schmidt (ignored when caller passes explicit theta).
    BM_OT_SW_ORTHOGONAL = 1u << 0
};

// Per-call Sinkhorn controls. Passing NULL selects defaults:
// metric = BM_OT_METRIC_L2_SQ, eps = 0.1f, eps_init = 0.0f (no annealing),
// eps_decay = 0.0f, rho = 0.0f (balanced), max_iters = 100u, check_every = 5u,
// tol = 1e-4, threads = 0u (auto), flags = 0u.
// When eps_init > eps, epsilon anneals geometrically at iteration t as
// eps_t = max(eps, eps_init * decay^t), where decay defaults to
// pow(eps / eps_init, 2.0 / max(1, max_iters)) when eps_decay == 0.0f.
// When rho > 0.0f, applies unbalanced KL marginal penalty with
// tau = rho / (rho + eps_t).
typedef struct bm_ot_sinkhorn_params {
    bm_ot_metric metric;
    float eps;
    float eps_init;
    float eps_decay;
    float rho;
    uint32_t max_iters;
    uint32_t check_every;
    double tol;
    uint32_t threads;
    uint32_t flags;
} bm_ot_sinkhorn_params;

// Post-Sinkhorn diagnostics returned when info != NULL.
typedef struct bm_ot_sinkhorn_info {
    uint32_t iters;
    int converged;
    double transport_cost; // <P, C> = sum_{i,j} P_ij C_ij
    double entropic_cost;  // dual entropic OT objective OT_eps(a, b)
    double sinkhorn_div;   // debiased divergence when COMPUTE_DIVERGENCE set
    double marginal_l1;    // ||P 1 - target_row||_1
    double gpu_ns;
} bm_ot_sinkhorn_info;

// Per-call Barycentric Map controls. Passing NULL selects defaults:
// metric = BM_OT_METRIC_L2_SQ, eps = 0.1f, threads = 0u, flags = 0u.
typedef struct bm_ot_bary_params {
    bm_ot_metric metric;
    float eps;
    uint32_t threads;
    uint32_t flags;
} bm_ot_bary_params;

// Post-Barycentric diagnostics returned when info != NULL.
typedef struct bm_ot_bary_info {
    double gpu_ns;
} bm_ot_bary_info;

// Per-call Sliced Wasserstein-p controls. Passing NULL selects defaults:
// p = 2u (W_2), seed = 0x57533131ull, threads = 0u, flags = 0u.
// Valid p values are 1u (W_1) and 2u (W_2).
typedef struct bm_ot_sw_params {
    uint32_t p;
    uint64_t seed;
    uint32_t threads;
    uint32_t flags;
} bm_ot_sw_params;

// Post-Sliced-Wasserstein diagnostics returned when info != NULL.
typedef struct bm_ot_sw_info {
    double distance; // SW_p(X, Y) = (mean_l W_p^p)^{1/p}
    double gpu_ns;
} bm_ot_sw_info;

// Per-call Bertsekas Epsilon-Scaling Auction controls. Passing NULL selects
// defaults: eps_init = 0.0f (auto from reduced cost scale), eps_final = 0.0f
// (auto precision-safe target), eps_factor = 6.0f (shrink factor per stage,
// must be > 1.0f when non-zero), max_iters = 0u (auto 20000u), threads = 0u,
// flags = 0u.
typedef struct bm_ot_auction_params {
    float eps_init;
    float eps_final;
    float eps_factor;
    uint32_t max_iters;
    uint32_t threads;
    uint32_t flags;
} bm_ot_auction_params;

// Post-Auction diagnostics returned when info != NULL.
typedef struct bm_ot_auction_info {
    uint32_t iters;
    uint32_t eps_stages;
    int converged;
    double total_cost; // sum_i C[i, assign[i]] in double
    double final_eps;
    double gpu_ns;
} bm_ot_auction_info;

// Parameter validators. NULL is accepted and treated as default values.
bm_status bm_ot_sinkhorn_params_check(const bm_ot_sinkhorn_params *params);
bm_status bm_ot_bary_params_check(const bm_ot_bary_params *params);
bm_status bm_ot_sw_params_check(const bm_ot_sw_params *params);
bm_status bm_ot_auction_params_check(const bm_ot_auction_params *params);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (Dual-SME2 FMOPA + 10-Core Normal-Mode ARM64 NEON)
// ---------------------------------------------------------------------------

// Zero-materialization Flash-Sinkhorn log-domain optimal transport over
// row-major x[n, d] with strictly positive probability weights a[n] and
// y[m, d] with strictly positive probability weights b[m]. Writes converged
// dual potentials f_out[n] and g_out[m] without allocating an n x m cost
// matrix. Thread-safe.
bm_status bm_cpu_ot_sinkhorn_f32(uint32_t n, uint32_t m, uint32_t d,
                                 const float *x, const float *y, const float *a,
                                 const float *b, float *f_out, float *g_out,
                                 const bm_ot_sinkhorn_params *params,
                                 bm_ot_sinkhorn_info *info);

// Exact dense-cost matrix log-domain Sinkhorn over row-major cost matrix
// c[n, m] with strictly positive probability weights a[n] and b[m]. Writes
// dual potentials f_out[n], g_out[m], and optional materialized transport plan
// p_out[n, m] when p_out != NULL. Thread-safe.
bm_status bm_cpu_ot_sinkhorn_dense_f32(uint32_t n, uint32_t m, const float *c,
                                       const float *a, const float *b,
                                       float *f_out, float *g_out, float *p_out,
                                       const bm_ot_sinkhorn_params *params,
                                       bm_ot_sinkhorn_info *info);

// Zero-materialization FlashAttention-style barycentric transport map:
// given potentials f[n], g[m], point clouds x[n, d], y[m, d], strictly positive
// weights a[n], b[m], and payload v[m, k], computes normalized row projections
// t_out[n, k] where T_i = (sum_j P_ij V_j) / (sum_j P_ij) without materializing
// an n x m matrix. Thread-safe.
bm_status bm_cpu_ot_barycentric_map_f32(uint32_t n, uint32_t m, uint32_t d,
                                        uint32_t k, const float *x,
                                        const float *y, const float *a,
                                        const float *b, const float *f,
                                        const float *g, const float *v,
                                        float *t_out,
                                        const bm_ot_bary_params *params,
                                        bm_ot_bary_info *info);

// Exact 1D and Sliced Wasserstein-p (p = 1 or 2) distance over n_proj
// projections of row-major x[n, d] and y[m, d].
//   - a[n] and b[m] are optional: pass BOTH NULL for uniform weights (fast path
//     when n == m; exact uniform CDF merge when n != m), or pass BOTH non-NULL
//     for arbitrary strictly positive probability weights.
//   - theta[n_proj, d] is optional: pass NULL to generate deterministic
//     Philox-4x32-10 L2-normalized Gaussian directions (or [1.0] when d == 1 &&
//     n_proj == 1), or pass explicit caller directions.
//   - proj_out[n_proj] is optional: when non-NULL, receives per-projection W_p^p.
//   - dist_out receives SW_p(X, Y) when non-NULL.
// Thread-safe.
bm_status bm_cpu_ot_sliced_wasserstein_f32(
    uint32_t n, uint32_t m, uint32_t d, uint32_t n_proj, const float *x,
    const float *y, const float *a, const float *b, const float *theta,
    float *proj_out, double *dist_out, const bm_ot_sw_params *params,
    bm_ot_sw_info *info);

// Parallel Bertsekas epsilon-scaling Auction Linear Sum Assignment over square
// row-major cost matrix c[n, n]. Writes a valid bijection assign_out[n]
// minimizing sum_i c[i * n + assign_out[i]]. Thread-safe.
bm_status bm_cpu_ot_auction_f32(uint32_t n, const float *c,
                                uint32_t *assign_out,
                                const bm_ot_auction_params *params,
                                bm_ot_auction_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + Dual-SME2/10-Core CPU) OT Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_ot bm_gpu_ot;

// Creates a thread-safe Metal GPU / whole-machine Optimal Transport context.
// Either or both of device and queue may be NULL; passing both requires
// queue.device == device. Compiles all Metal shaders at runtime under
// MTLMathModeSafe into a per-device cached MTLLibrary.
bm_status bm_gpu_ot_create(void *device, void *queue, bm_ot_mode mode,
                           bm_gpu_ot **out, char *message, size_t message_size);

// Releases all resources owned by ctx. NULL is a no-op.
void bm_gpu_ot_free(bm_gpu_ot *ctx);

// Overrides the GPU workload fraction in (0, 1] for BM_OT_HETERO splits, or
// restores automatic adaptive calibration when gpu_frac <= 0.0f.
bm_status bm_gpu_ot_set_split(bm_gpu_ot *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets. Pre-validate all bounds, pipeline threadgroup limits, and
// pre-allocate all scratch before opening any compute encoder on cb. Recycle
// scratch via per-slot MTLSharedEvent without addCompletedHandler callbacks.

// Encodes Flash-Sinkhorn onto cb. summary_buf is optional (may be NULL); when
// non-NULL, writes exact BM_OT_SINKHORN_SUMMARY_FLOATS (4) floats at
// summary_off: {transport_cost, entropic_cost, marginal_l1, (float)iters_done}.
bm_status bm_gpu_ot_sinkhorn_encode(
    bm_gpu_ot *ctx, void *cb, uint32_t n, uint32_t m, uint32_t d, void *x_buf,
    size_t x_off, void *y_buf, size_t y_off, void *a_buf, size_t a_off,
    void *b_buf, size_t b_off, void *f_buf, size_t f_off, void *g_buf,
    size_t g_off, void *summary_buf, size_t summary_off,
    const bm_ot_sinkhorn_params *params);

// Encodes dense-cost matrix log-domain Sinkhorn onto cb. p_buf (optional
// materialized plan [n, m]) and summary_buf (optional 4 floats) may be NULL.
bm_status bm_gpu_ot_sinkhorn_dense_encode(
    bm_gpu_ot *ctx, void *cb, uint32_t n, uint32_t m, void *c_buf, size_t c_off,
    void *a_buf, size_t a_off, void *b_buf, size_t b_off, void *f_buf,
    size_t f_off, void *g_buf, size_t g_off, void *p_buf, size_t p_off,
    void *summary_buf, size_t summary_off, const bm_ot_sinkhorn_params *params);

// Encodes zero-materialization Flash barycentric transport map onto cb.
// Writes exact n * k floats to t_buf at t_off.
bm_status bm_gpu_ot_barycentric_map_encode(
    bm_gpu_ot *ctx, void *cb, uint32_t n, uint32_t m, uint32_t d, uint32_t k,
    void *x_buf, size_t x_off, void *y_buf, size_t y_off, void *a_buf,
    size_t a_off, void *b_buf, size_t b_off, void *f_buf, size_t f_off,
    void *g_buf, size_t g_off, void *v_buf, size_t v_off, void *t_buf,
    size_t t_off, const bm_ot_bary_params *params);

// Encodes exact 1D / Sliced Wasserstein-p onto cb.
//   - a_buf and b_buf must be either both NULL (uniform) or both non-NULL.
//   - theta_buf is optional (NULL generates deterministic Philox directions).
//   - proj_buf is optional (when non-NULL, writes n_proj floats at proj_off).
//   - dist_buf is required and receives exact BM_OT_SW_OUT_FLOATS (1) float at
//     dist_off holding SW_p(X, Y).
bm_status bm_gpu_ot_sliced_wasserstein_encode(
    bm_gpu_ot *ctx, void *cb, uint32_t n, uint32_t m, uint32_t d,
    uint32_t n_proj, void *x_buf, size_t x_off, void *y_buf, size_t y_off,
    void *a_buf, size_t a_off, void *b_buf, size_t b_off, void *theta_buf,
    size_t theta_off, void *proj_buf, size_t proj_off, void *dist_buf,
    size_t dist_off, const bm_ot_sw_params *params);

// Encodes parallel Bertsekas epsilon-scaling Auction LSAP onto cb.
// Writes exact n uint32_t column assignments to assign_buf at assign_off, and
// optional BM_OT_AUCTION_SUMMARY_FLOATS (4) floats to summary_buf at
// summary_off: {total_cost, (float)iters_done, (float)eps_stages,
// (float)converged}.
bm_status bm_gpu_ot_auction_encode(bm_gpu_ot *ctx, void *cb, uint32_t n,
                                   void *c_buf, size_t c_off, void *assign_buf,
                                   size_t assign_off, void *summary_buf,
                                   size_t summary_off,
                                   const bm_ot_auction_params *params);

// Synchronous operations honoring ctx's configured bm_ot_mode (AUTO, GPU, CPU,
// or HETERO). Strictly reject MTLStorageModePrivate on EVERY active buffer slot
// under BM_OT_CPU and BM_OT_HETERO with BM_ERR_ARG; support
// MTLStorageModePrivate cleanly under BM_OT_GPU and BM_OT_AUTO (including small
// n == 1). Passing info == NULL uses steady-state MTLSharedEvent spin waits
// after initial shape-key-aware calibration. Thread-safe.
bm_status bm_gpu_ot_sinkhorn_f32(bm_gpu_ot *ctx, uint32_t n, uint32_t m,
                                 uint32_t d, void *x_buf, void *y_buf,
                                 void *a_buf, void *b_buf, void *f_buf,
                                 void *g_buf,
                                 const bm_ot_sinkhorn_params *params,
                                 bm_ot_sinkhorn_info *info);

bm_status bm_gpu_ot_sinkhorn_dense_f32(bm_gpu_ot *ctx, uint32_t n, uint32_t m,
                                       void *c_buf, void *a_buf, void *b_buf,
                                       void *f_buf, void *g_buf, void *p_buf,
                                       const bm_ot_sinkhorn_params *params,
                                       bm_ot_sinkhorn_info *info);

bm_status bm_gpu_ot_barycentric_map_f32(
    bm_gpu_ot *ctx, uint32_t n, uint32_t m, uint32_t d, uint32_t k, void *x_buf,
    void *y_buf, void *a_buf, void *b_buf, void *f_buf, void *g_buf,
    void *v_buf, void *t_buf, const bm_ot_bary_params *params,
    bm_ot_bary_info *info);

bm_status bm_gpu_ot_sliced_wasserstein_f32(
    bm_gpu_ot *ctx, uint32_t n, uint32_t m, uint32_t d, uint32_t n_proj,
    void *x_buf, void *y_buf, void *a_buf, void *b_buf, void *theta_buf,
    void *proj_buf, double *dist_out, const bm_ot_sw_params *params,
    bm_ot_sw_info *info);

bm_status bm_gpu_ot_auction_f32(bm_gpu_ot *ctx, uint32_t n, void *c_buf,
                                void *assign_buf,
                                const bm_ot_auction_params *params,
                                bm_ot_auction_info *info);

#ifdef __cplusplus
}
#endif

#endif
