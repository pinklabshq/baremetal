// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_GP_H
#define BAREMETAL_GP_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Gaussian Process Regression, Stationary Kernel
// Matrices, Exact/Inducing-Point SGPR, Matrix-Free Preconditioned Conjugate
// Gradient, and Batched Bayesian Optimization Acquisition Engine across
// 10-core normal-mode ARM64 NEON + Dual-SME2 CPU, runtime-compiled Metal GPU
// (MTLMathModeSafe), and zero-copy unified-memory concurrent GPU + CPU
// execution (zero Apple compute framework dependencies):
//
//   1. Dense Stationary Kernel Matrices & Zero-Materialization Matrix-Free
//      Kernel-Vector Products:
//        - Isotropic and ARD RBF (Squared Exponential), Matern-1/2,
//          Matern-3/2, Matern-5/2, and Rational Quadratic covariance matrices
//          K(X, Y) with optional symmetric diagonal noise sigma_n^2 I.
//        - Zero-materialization matrix-free (K(X, X) + sigma_n^2 I) * V
//          streaming X in threadgroup/L2 tiles with 0 MiB N x N allocation.
//   2. Exact Cholesky GP Training, Log-Marginal-Likelihood, Analytic
//      Hyperparameter Gradients & Posterior Prediction:
//        - Lower Cholesky factor L of K + sigma_n^2 I, alpha = (K+sigma_n^2 I)^{-1} y,
//          exact 48-bit Knuth TwoSum LML = -0.5 y^T alpha - sum(log diag L)
//          - 0.5 N log(2 pi), and analytic gradients d LML / d(log sigma_f),
//          d LML / d(log sigma_n), d LML / d(log ell_d) (d = 0..D-1).
//        - Exact predictive posterior mean mu* = K_* alpha, variance
//          var* = diag(K_{**}) - ||L^{-1} K_*^T||_2^2, and optional full
//          posterior covariance Sigma*.
//   3. Scalable Inducing-Point Sparse GP Regression (Titsias VFE & FITC):
//        - O(N M^2 + M^3) tiled zero-materialization B = L_mm^{-1} K_{mn}
//          accumulation inside a single MTLCommandBuffer or whole-machine
//          row-split GPU + CPU execution, outputting exact ELBO / FITC LML,
//          Cholesky factors (L_m, L_a), posterior mean weights alpha_m, and
//          O(N_test M^2) predictive (mean, var).
//   4. Single-Command-Buffer Matrix-Free Preconditioned Conjugate Gradient:
//        - Solves (K(X, X) + sigma_n^2 I) * V = B for R right-hand sides via
//          zero-materialization tiled matvecs + rank-r Pivoted-Cholesky
//          Woodbury preconditioner (P = sigma_n^2 I + L_r L_r^T) with
//          indirect-dispatch early convergence and honest breakdown detection.
//   5. Batched Bayesian Optimization Acquisition Engine:
//        - Expected Improvement (EI), numerically stable deep-tail Log-EI
//          (LogEI via subtraction-free Laplace continued fraction), Upper
//          Confidence Bound (UCB), Probability of Improvement (PI), and
//          reparameterized Philox4x32-10 Cholesky Monte Carlo q-Batch EI (qEI)
//          with deterministic lowest-index exact argmax selection.

#define BM_GP_MAX_THREADS 16u
#define BM_GP_MAX_DIM 1024u
#define BM_GP_MAX_MVM_RHS 64u
#define BM_GP_MAX_PRECOND_RANK 64u
#define BM_GP_MAX_SGPR_M 2048u
#define BM_GP_MAX_Q 16u
#define BM_GP_MAX_MC 65536u
#define BM_GP_MAX_CG_ITERS 512u

// Exact documented summary buffer sizes (float32 counts) for composable
// single-command-buffer _encode APIs. Every summary writes an unambiguous
// status code at summary_out[3]:
//   0.0f = OK
//   1.0f = non-finite input or intermediate (BM_ERR_NONFINITE)
//   2.0f = out-of-range / non-SPD / negative variance / breakdown (BM_ERR_RANGE)
#define BM_GP_KERNEL_SUMMARY_FLOATS 4u
#define BM_GP_MVM_SUMMARY_FLOATS 4u
#define BM_GP_FIT_SUMMARY_FLOATS 4u
#define BM_GP_PREDICT_SUMMARY_FLOATS 4u
#define BM_GP_SGPR_SUMMARY_FLOATS 4u
#define BM_GP_CG_SUMMARY_FLOATS 4u
#define BM_GP_ACQ_SUMMARY_FLOATS 4u

// Execution placement for bm_gpu_gp.
typedef enum bm_gp_mode {
    BM_GP_AUTO = 0,
    BM_GP_GPU = 1,
    BM_GP_CPU = 2,
    BM_GP_HETERO = 3
} bm_gp_mode;

// Supported stationary covariance kernels k(x, y) = sigma_f^2 * phi(r^2),
// where r^2 = sum_{d=0}^{D-1} ((x_d - y_d) / ell_d)^2.
typedef enum bm_gp_kernel_type {
    BM_GP_KERNEL_RBF = 0,      // exp(-0.5 * r^2)
    BM_GP_KERNEL_MATERN12 = 1, // exp(-r)
    BM_GP_KERNEL_MATERN32 = 2, // (1 + sqrt(3)*r) * exp(-sqrt(3)*r)
    BM_GP_KERNEL_MATERN52 = 3, // (1 + sqrt(5)*r + 5/3*r^2) * exp(-sqrt(5)*r)
    BM_GP_KERNEL_RQ = 4        // (1 + r^2 / (2 * rq_alpha))^(-rq_alpha)
} bm_gp_kernel_type;

// Sparse GP approximation objective.
typedef enum bm_gp_sgpr_method {
    BM_GP_SGPR_VFE = 0, // Titsias Variational Free Energy (exact ELBO)
    BM_GP_SGPR_FITC = 1 // Fully Independent Training Conditional
} bm_gp_sgpr_method;

// Bayesian optimization acquisition function.
typedef enum bm_gp_acq_type {
    BM_GP_ACQ_EI = 0,     // Expected Improvement (q == 1)
    BM_GP_ACQ_LOG_EI = 1, // Numerically stable Log-Expected Improvement (q == 1)
    BM_GP_ACQ_UCB = 2,    // Upper Confidence Bound: +/-mu + ucb_kappa * sigma (q == 1)
    BM_GP_ACQ_PI = 3,     // Probability of Improvement (q == 1)
    BM_GP_ACQ_QEI = 4     // Reparameterized Monte Carlo q-Batch EI (1 <= q <= 16)
} bm_gp_acq_type;

// Operation flags.
enum {
    // Symmetric kernel matrix K(X, X): requires n == m; y may be NULL or x;
    // adds noise_std^2 to diagonal entries and enforces exact K[i,j] == K[j,i].
    BM_GP_KERNEL_SYMMETRIC = 1u << 0,
    // Write only upper triangle (j >= i) for symmetric kernel construction;
    // strictly lower triangle is untouched. Requires BM_GP_KERNEL_SYMMETRIC.
    BM_GP_KERNEL_UPPER_ONLY = 1u << 1,
    // Include observation noise variance sigma_n^2 in predictive var_out and
    // cov_out diagonal.
    BM_GP_PREDICT_OBS_VAR = 1u << 2,
    // Minimize objective instead of maximize in acquisition evaluation.
    BM_GP_ACQ_MINIMIZE = 1u << 3
};

// Per-call threading and flags controls. Passing NULL selects defaults
// (threads = 0 = all performance cores, flags = 0).
typedef struct bm_gp_params {
    uint32_t threads;
    uint32_t flags;
} bm_gp_params;

// Stationary kernel hyperparameters.
// - signal_std > 0 (sigma_f^2 finite and > 0).
// - lengthscale > 0 (used when lengthscales pointer is NULL; when lengthscales
//   is non-NULL, every entry lengthscales[d] must be finite and > 0 with
//   finite 1 / (ell_d^2)).
// - noise_std >= 0 (strictly > 0 for SGPR and for PCG with precond_rank > 0).
// - rq_alpha > 0 when type == BM_GP_KERNEL_RQ (must always be finite).
typedef struct bm_gp_kernel_params {
    bm_gp_kernel_type type;
    float signal_std;
    float lengthscale;
    float noise_std;
    float rq_alpha;
} bm_gp_kernel_params;

// ---------------------------------------------------------------------------
// Operation Descriptors
// ---------------------------------------------------------------------------

typedef struct bm_gp_kernel_desc {
    uint32_t n;
    uint32_t m;
    uint32_t d;
    bm_gp_kernel_params kernel;
    uint32_t flags;
} bm_gp_kernel_desc;

typedef struct bm_gp_mvm_desc {
    uint32_t n;
    uint32_t d;
    uint32_t r;
    bm_gp_kernel_params kernel;
    uint32_t flags;
} bm_gp_mvm_desc;

typedef struct bm_gp_fit_desc {
    uint32_t n;
    uint32_t d;
    bm_gp_kernel_params kernel;
    uint32_t flags;
} bm_gp_fit_desc;

typedef struct bm_gp_predict_desc {
    uint32_t n_train;
    uint32_t n_test;
    uint32_t d;
    bm_gp_kernel_params kernel;
    uint32_t flags;
} bm_gp_predict_desc;

typedef struct bm_gp_sgpr_desc {
    uint32_t n;
    uint32_t m;
    uint32_t d;
    bm_gp_sgpr_method method;
    bm_gp_kernel_params kernel;
    float jitter;
    uint32_t flags;
} bm_gp_sgpr_desc;

typedef struct bm_gp_sgpr_predict_desc {
    uint32_t m;
    uint32_t n_test;
    uint32_t d;
    bm_gp_kernel_params kernel;
    uint32_t flags;
} bm_gp_sgpr_predict_desc;

// Zero values for optional solver controls select defaults:
//   max_iters = 64, tol = 1e-4f.
// precond_rank == 0 uses Jacobi diagonal preconditioning; precond_rank in
// [1, BM_GP_MAX_PRECOND_RANK] builds a rank-r Pivoted-Cholesky Woodbury
// preconditioner P = sigma_n^2 I + L_r L_r^T (requires noise_std > 0).
typedef struct bm_gp_cg_desc {
    uint32_t n;
    uint32_t d;
    uint32_t r;
    bm_gp_kernel_params kernel;
    uint32_t precond_rank;
    uint32_t max_iters;
    float tol;
    uint32_t flags;
} bm_gp_cg_desc;

// Acquisition descriptor.
// - EI, LOG_EI, UCB, PI require q == 1; cov_or_var has layout [n_cand] float32.
// - QEI accepts 1 <= q <= BM_GP_MAX_Q; mean has layout [n_cand, q] and
//   cov_or_var has layout [n_cand, q, q] row-major float32.
// - n_mc == 0 selects default 64 for QEI.
// - For LOG_EI at var == 0 and delta <= 0, writes finite sentinel -1e30f.
typedef struct bm_gp_acq_desc {
    uint32_t n_cand;
    uint32_t q;
    bm_gp_acq_type type;
    float f_best;
    float xi;
    float ucb_kappa;
    uint32_t n_mc;
    uint64_t seed;
    uint32_t flags;
} bm_gp_acq_desc;

// ---------------------------------------------------------------------------
// Optional Diagnostics (pass NULL on hot GPU paths to skip timestamp readback)
// ---------------------------------------------------------------------------

typedef struct bm_gp_info {
    double gpu_ns;
} bm_gp_info;

typedef struct bm_gp_fit_info {
    double lml;
    double quad_form;
    double logdet_half;
    uint32_t spd_fail_row;
    double gpu_ns;
} bm_gp_fit_info;

typedef struct bm_gp_sgpr_info {
    double elbo;
    double trace_penalty;
    double logdet_half;
    uint32_t spd_fail_row;
    double gpu_ns;
} bm_gp_sgpr_info;

typedef struct bm_gp_cg_info {
    double rel_residual;
    uint32_t iters_done;
    uint32_t eff_precond_rank;
    int converged;
    double gpu_ns;
} bm_gp_cg_info;

typedef struct bm_gp_acq_info {
    double best_val;
    uint32_t best_idx;
    double gpu_ns;
} bm_gp_acq_info;

// ---------------------------------------------------------------------------
// Pure Descriptor & Parameter Validators
// ---------------------------------------------------------------------------

bm_status bm_gp_params_check(const bm_gp_params *params,
                             uint32_t allowed_flags);
bm_status bm_gp_kernel_params_check(const bm_gp_kernel_params *kp,
                                    int require_pos_noise);
bm_status bm_gp_kernel_desc_check(const bm_gp_kernel_desc *desc);
bm_status bm_gp_mvm_desc_check(const bm_gp_mvm_desc *desc);
bm_status bm_gp_fit_desc_check(const bm_gp_fit_desc *desc);
bm_status bm_gp_predict_desc_check(const bm_gp_predict_desc *desc);
bm_status bm_gp_sgpr_desc_check(const bm_gp_sgpr_desc *desc);
bm_status bm_gp_sgpr_predict_desc_check(const bm_gp_sgpr_predict_desc *desc);
bm_status bm_gp_cg_desc_check(const bm_gp_cg_desc *desc);
bm_status bm_gp_acq_desc_check(const bm_gp_acq_desc *desc);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Normal-Mode ARM64 NEON + Dual-SME2)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

// Dense stationary kernel matrix k_out[n * m].
// y may be NULL only when BM_GP_KERNEL_SYMMETRIC is set (uses x).
// lengthscales[d] is optional (NULL selects isotropic desc->kernel.lengthscale).
bm_status bm_cpu_gp_kernel_f32(const bm_gp_kernel_desc *desc, const float *x,
                               const float *y, const float *lengthscales,
                               float *k_out, const bm_gp_params *params,
                               bm_gp_info *info);

// Zero-materialization matrix-free kernel-vector product:
//   y_out[n * r] = (K(X, X) + sigma_n^2 I) * v[n * r].
bm_status bm_cpu_gp_kernel_mvm_f32(const bm_gp_mvm_desc *desc, const float *x,
                                   const float *lengthscales, const float *v,
                                   float *y_out, const bm_gp_params *params,
                                   bm_gp_info *info);

// Exact Cholesky GP training:
//   L_out[n * n]:   lower Cholesky factor of K(X, X) + sigma_n^2 I
//                   (strictly upper triangle zeroed).
//   alpha_out[n]:   (K + sigma_n^2 I)^{-1} y.
//   grad_out[2+d]:  optional analytic gradients:
//                     [0]     = d LML / d(log sigma_f)
//                     [1]     = d LML / d(log sigma_n)
//                     [2 + j] = d LML / d(log ell_j), j = 0..d-1.
bm_status bm_cpu_gp_fit_exact_f32(const bm_gp_fit_desc *desc, const float *x,
                                  const float *y, const float *lengthscales,
                                  float *l_out, float *alpha_out,
                                  float *grad_out, const bm_gp_params *params,
                                  bm_gp_fit_info *info);

// Exact GP posterior prediction from Cholesky factor L[n_train * n_train] and
// weights alpha[n_train]:
//   mean_out[n_test]:           predictive mean K(X_test, X_train) * alpha.
//   var_out[n_test] (opt):      predictive variance diag(K**) - ||L^{-1} K_*^T||^2.
//   cov_out[n_test^2] (opt):    full posterior covariance K** - V^T V.
bm_status bm_cpu_gp_predict_f32(const bm_gp_predict_desc *desc,
                                const float *x_train, const float *l_factor,
                                const float *alpha, const float *x_test,
                                const float *lengthscales, float *mean_out,
                                float *var_out, float *cov_out,
                                const bm_gp_params *params, bm_gp_info *info);

// Scalable inducing-point SGPR fit (Titsias VFE or FITC):
//   lm_out[m * m]:      lower Cholesky factor of K(Z, Z) + jitter * I.
//   la_out[m * m]:      lower Cholesky factor of A = I + B_tilde^T B_tilde.
//   alpha_m_out[m]:     posterior mean weights w = L_m^{-T} L_a^{-T} beta.
bm_status bm_cpu_gp_sgpr_fit_f32(const bm_gp_sgpr_desc *desc, const float *x,
                                 const float *y, const float *z,
                                 const float *lengthscales, float *lm_out,
                                 float *la_out, float *alpha_m_out,
                                 const bm_gp_params *params,
                                 bm_gp_sgpr_info *info);

// SGPR posterior prediction on x_test[n_test * d] from inducing points z[m * d]
// and factors (lm, la, alpha_m) produced by sgpr_fit.
// var_out is optional (if NULL, lm and la are not read).
bm_status bm_cpu_gp_sgpr_predict_f32(const bm_gp_sgpr_predict_desc *desc,
                                     const float *z, const float *lm_factor,
                                     const float *la_factor,
                                     const float *alpha_m, const float *x_test,
                                     const float *lengthscales, float *mean_out,
                                     float *var_out, const bm_gp_params *params,
                                     bm_gp_info *info);

// Matrix-free Preconditioned Conjugate Gradient solve:
//   (K(X, X) + sigma_n^2 I) * v_out[n * r] = b[n * r].
bm_status bm_cpu_gp_cg_solve_f32(const bm_gp_cg_desc *desc, const float *x,
                                 const float *lengthscales, const float *b,
                                 float *v_out, const bm_gp_params *params,
                                 bm_gp_cg_info *info);

// Batched Bayesian Optimization acquisition evaluation + exact lowest-index
// argmax selection. best_idx_out and info are optional.
bm_status bm_cpu_gp_acq_f32(const bm_gp_acq_desc *desc, const float *mean,
                            const float *cov_or_var, float *acq_out,
                            uint32_t *best_idx_out, const bm_gp_params *params,
                            bm_gp_acq_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON/Dual-SME2 CPU) Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_gp bm_gpu_gp;

// Creates a thread-safe Metal GPU / whole-machine GP engine context.
// Either or both of device and queue may be NULL; passing both requires
// queue.device == device. Shaders compile at runtime under MTLMathModeSafe
// into a per-device cached MTLLibrary.
bm_status bm_gpu_gp_create(void *device, void *queue, bm_gp_mode mode,
                           bm_gpu_gp **out, char *message, size_t message_size);

// Releases all Metal resources and scratch pools owned by ctx. NULL is a no-op.
void bm_gpu_gp_free(bm_gpu_gp *ctx);

// Configures the GPU workload fraction for BM_GP_HETERO: gpu_frac in
// (0.0f, 1.0f) pins the split ratio, gpu_frac == 0.0f restores shape-key-aware
// adaptive calibration, and any non-finite or out-of-range value returns
// BM_ERR_ARG.
bm_status bm_gpu_gp_set_split(bm_gpu_gp *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// offsets. Validate all bounds, overlaps, parameters, and pipeline threadgroup
// limits and pre-allocate all scratch BEFORE opening any compute encoder on cb.
// Recycle temporary scratch via a per-slot MTLSharedEvent pool with zero
// completion handlers.
//
// Exact documented output byte lengths (verified with 0xA5 guard canaries
// immediately following off + documented_bytes, including off = 4u):
//   - kernel_f32_encode:        k_out: n * m * 4, summary_out (opt): 16 B
//   - kernel_mvm_f32_encode:    y_out: n * r * 4, summary_out (opt): 16 B
//   - fit_exact_f32_encode:     l_out: n * n * 4, alpha_out: n * 4,
//                               grad_out (opt): (2 + d) * 4,
//                               summary_out (opt): 16 B
//   - predict_f32_encode:       mean_out: n_test * 4,
//                               var_out (opt): n_test * 4,
//                               cov_out (opt): n_test * n_test * 4,
//                               summary_out (opt): 16 B
//   - sgpr_fit_f32_encode:      lm_out: m * m * 4, la_out: m * m * 4,
//                               alpha_m_out: m * 4, summary_out (opt): 16 B
//   - sgpr_predict_f32_encode:  mean_out: n_test * 4,
//                               var_out (opt): n_test * 4,
//                               summary_out (opt): 16 B
//   - cg_solve_f32_encode:      v_out: n * r * 4, summary_out (opt): 16 B
//   - acq_f32_encode:           acq_out: n_cand * 4,
//                               best_idx_out (opt): 4 B,
//                               summary_out (opt): 16 B

bm_status bm_gpu_gp_kernel_f32_encode(
    bm_gpu_gp *ctx, void *cb, const bm_gp_kernel_desc *desc, void *x_buf,
    size_t x_off, void *y_buf, size_t y_off, void *ls_buf, size_t ls_off,
    void *k_out_buf, size_t k_out_off, void *summary_buf, size_t summary_off,
    const bm_gp_params *params);

bm_status bm_gpu_gp_kernel_mvm_f32_encode(
    bm_gpu_gp *ctx, void *cb, const bm_gp_mvm_desc *desc, void *x_buf,
    size_t x_off, void *ls_buf, size_t ls_off, void *v_buf, size_t v_off,
    void *y_out_buf, size_t y_out_off, void *summary_buf, size_t summary_off,
    const bm_gp_params *params);

bm_status bm_gpu_gp_fit_exact_f32_encode(
    bm_gpu_gp *ctx, void *cb, const bm_gp_fit_desc *desc, void *x_buf,
    size_t x_off, void *y_buf, size_t y_off, void *ls_buf, size_t ls_off,
    void *l_out_buf, size_t l_out_off, void *alpha_out_buf,
    size_t alpha_out_off, void *grad_out_buf, size_t grad_out_off,
    void *summary_buf, size_t summary_off, const bm_gp_params *params);

bm_status bm_gpu_gp_predict_f32_encode(
    bm_gpu_gp *ctx, void *cb, const bm_gp_predict_desc *desc,
    void *x_train_buf, size_t x_train_off, void *l_buf, size_t l_off,
    void *alpha_buf, size_t alpha_off, void *x_test_buf, size_t x_test_off,
    void *ls_buf, size_t ls_off, void *mean_out_buf, size_t mean_out_off,
    void *var_out_buf, size_t var_out_off, void *cov_out_buf,
    size_t cov_out_off, void *summary_buf, size_t summary_off,
    const bm_gp_params *params);

bm_status bm_gpu_gp_sgpr_fit_f32_encode(
    bm_gpu_gp *ctx, void *cb, const bm_gp_sgpr_desc *desc, void *x_buf,
    size_t x_off, void *y_buf, size_t y_off, void *z_buf, size_t z_off,
    void *ls_buf, size_t ls_off, void *lm_out_buf, size_t lm_out_off,
    void *la_out_buf, size_t la_out_off, void *alpha_m_out_buf,
    size_t alpha_m_out_off, void *summary_buf, size_t summary_off,
    const bm_gp_params *params);

bm_status bm_gpu_gp_sgpr_predict_f32_encode(
    bm_gpu_gp *ctx, void *cb, const bm_gp_sgpr_predict_desc *desc, void *z_buf,
    size_t z_off, void *lm_buf, size_t lm_off, void *la_buf, size_t la_off,
    void *alpha_m_buf, size_t alpha_m_off, void *x_test_buf, size_t x_test_off,
    void *ls_buf, size_t ls_off, void *mean_out_buf, size_t mean_out_off,
    void *var_out_buf, size_t var_out_off, void *summary_buf,
    size_t summary_off, const bm_gp_params *params);

bm_status bm_gpu_gp_cg_solve_f32_encode(
    bm_gpu_gp *ctx, void *cb, const bm_gp_cg_desc *desc, void *x_buf,
    size_t x_off, void *ls_buf, size_t ls_off, void *b_buf, size_t b_off,
    void *v_out_buf, size_t v_out_off, void *summary_buf, size_t summary_off,
    const bm_gp_params *params);

bm_status bm_gpu_gp_acq_f32_encode(
    bm_gpu_gp *ctx, void *cb, const bm_gp_acq_desc *desc, void *mean_buf,
    size_t mean_off, void *cov_or_var_buf, size_t cov_or_var_off,
    void *acq_out_buf, size_t acq_out_off, void *best_idx_out_buf,
    size_t best_idx_out_off, void *summary_buf, size_t summary_off,
    const bm_gp_params *params);

// Synchronous operations honoring ctx's configured bm_gp_mode (AUTO, GPU, CPU,
// or HETERO). Strictly reject MTLStorageModePrivate on EVERY active buffer slot
// under BM_GP_CPU and BM_GP_HETERO with BM_ERR_ARG; support
// MTLStorageModePrivate cleanly under BM_GP_GPU and BM_GP_AUTO (including
// minimal 1-item edge shapes without CPU shortcutting). Thread-safe for
// concurrent callers sharing ctx.

bm_status bm_gpu_gp_kernel_f32(bm_gpu_gp *ctx, const bm_gp_kernel_desc *desc,
                               void *x_buf, void *y_buf, void *ls_buf,
                               void *k_out_buf, const bm_gp_params *params,
                               bm_gp_info *info);

bm_status bm_gpu_gp_kernel_mvm_f32(bm_gpu_gp *ctx, const bm_gp_mvm_desc *desc,
                                   void *x_buf, void *ls_buf, void *v_buf,
                                   void *y_out_buf, const bm_gp_params *params,
                                   bm_gp_info *info);

bm_status bm_gpu_gp_fit_exact_f32(bm_gpu_gp *ctx, const bm_gp_fit_desc *desc,
                                  void *x_buf, void *y_buf, void *ls_buf,
                                  void *l_out_buf, void *alpha_out_buf,
                                  void *grad_out_buf,
                                  const bm_gp_params *params,
                                  bm_gp_fit_info *info);

bm_status bm_gpu_gp_predict_f32(bm_gpu_gp *ctx, const bm_gp_predict_desc *desc,
                                void *x_train_buf, void *l_buf, void *alpha_buf,
                                void *x_test_buf, void *ls_buf,
                                void *mean_out_buf, void *var_out_buf,
                                void *cov_out_buf, const bm_gp_params *params,
                                bm_gp_info *info);

bm_status bm_gpu_gp_sgpr_fit_f32(bm_gpu_gp *ctx, const bm_gp_sgpr_desc *desc,
                                 void *x_buf, void *y_buf, void *z_buf,
                                 void *ls_buf, void *lm_out_buf,
                                 void *la_out_buf, void *alpha_m_out_buf,
                                 const bm_gp_params *params,
                                 bm_gp_sgpr_info *info);

bm_status bm_gpu_gp_sgpr_predict_f32(bm_gpu_gp *ctx,
                                     const bm_gp_sgpr_predict_desc *desc,
                                     void *z_buf, void *lm_buf, void *la_buf,
                                     void *alpha_m_buf, void *x_test_buf,
                                     void *ls_buf, void *mean_out_buf,
                                     void *var_out_buf,
                                     const bm_gp_params *params,
                                     bm_gp_info *info);

bm_status bm_gpu_gp_cg_solve_f32(bm_gpu_gp *ctx, const bm_gp_cg_desc *desc,
                                 void *x_buf, void *ls_buf, void *b_buf,
                                 void *v_out_buf, const bm_gp_params *params,
                                 bm_gp_cg_info *info);

bm_status bm_gpu_gp_acq_f32(bm_gpu_gp *ctx, const bm_gp_acq_desc *desc,
                            void *mean_buf, void *cov_or_var_buf,
                            void *acq_out_buf, void *best_idx_out_buf,
                            const bm_gp_params *params, bm_gp_acq_info *info);

#ifdef __cplusplus
}
#endif

#endif
