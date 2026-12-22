// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_STAT_H
#define BAREMETAL_STAT_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal high-dimensional statistics, IRLS generalized linear
// models, strong-rule Elastic-Net / Lasso regularization paths, Cox
// proportional-hazards survival analysis, spatial Kriging GLS, batched spectral
// linear mixed-effects REML/ML, and bit-identical Philox4x32-10 wild bootstrap
// engine across 10-core pure normal-mode ARM64 NEON CPU (src/cpu_stat.c),
// 20-core runtime-compiled Metal GPU (src/gpu_stat.m, MTLMathModeSafe), and
// zero-copy unified-memory concurrent GPU + CPU execution (BM_STAT_HETERO),
// with zero Apple compute framework dependencies:
//   1. Whole-Machine Iteratively Reweighted Least Squares (IRLS) GLMs
//      (Gaussian, Logistic/Binomial, Poisson, Gamma) with optional observation
//      weights, offsets, L2 ridge penalty, step-halving deviance guard, exact
//      Fisher-information standard errors, Wald z-statistics, log-likelihood,
//      residual deviance, and AIC.
//   2. Whole-Machine Strong-Rule Cyclic Coordinate-Descent Lasso & Elastic-Net
//      Regularization Path across L penalties with optional standardization,
//      warm starts, covariance updates, and exact KKT active-set verification.
//   3. Whole-Machine Cox Proportional-Hazards Partial-Likelihood Survival
//      Analysis (Breslow and exact Efron tied-event approximations) via exact
//      O(N P^2) prefix-weighted Newton-Raphson, Breslow cumulative baseline
//      hazard, partial log-likelihood, exact O(N log N) Harrell's C-index, and
//      observed-information standard errors.
//   4. Whole-Machine Empirical Variogram & Ordinary / Universal Spatial
//      Kriging GLS Engine (Spherical, Exponential, Gaussian, Matern-3/2,
//      Matern-5/2 covariance models with nugget/sill/range) via Cholesky-Schur
//      factorization, outputting exact BLUP predictions and non-negative
//      Kriging prediction variances.
//   5. Batched Spectral Linear Mixed-Effects Model (LMM) Exact REML / ML
//      Profile Likelihood & Henderson BLUP Random Effects across B traits with
//      shared-design grid search, per-trait Brent refinement, exact GLS fixed
//      effects, heritability/ICC, LRT, and Wald p-values.
//   6. Bit-Identical Whole-Machine Parallel Wild / Rademacher / Mammen /
//      Gaussian Multiplier Bootstrap driven by counter-based Philox4x32-10
//      (seed, stream), computing replicate coefficients, empirical covariance,
//      bias-corrected percentile confidence intervals, and family-wise max-T
//      Westfall-Young adjusted p-values.
//
// Buffer & composable Metal _encode conventions:
//   - All buffer byte offsets passed to _encode APIs must be 4-byte aligned
//     (off = 4 is supported on every buffer slot; guarded against 32-bit
//     shader-offset wraparound).
//   - Every _encode API accepts an optional summary buffer
//     (BM_STAT_SUMMARY_WORDS 32-bit words = 48 bytes):
//       words[0..2]  (float):    operation metrics {total, aux, peak}
//       words[3]     (float):    status code: 0.0f = BM_OK,
//                                1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE,
//                                3.0f = BM_ERR_MEMORY
//       words[4..7]  (uint32_t): primary exact counts
//       words[8]     (uint32_t): max iterations / steps
//       words[9..10] (float):    scaled sum-of-squares pair {sc, ss}
//       words[11]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE,
//                                4 = MEMORY)

#define BM_STAT_MAX_THREADS 16u
#define BM_STAT_MAX_GLM_P 256u
#define BM_STAT_MAX_ENET_P 2048u
#define BM_STAT_MAX_ENET_L 256u
#define BM_STAT_MAX_COX_P 128u
#define BM_STAT_MAX_KRIG_N 8192u
#define BM_STAT_MAX_KRIG_BINS 256u
#define BM_STAT_MAX_LMM_P 64u
#define BM_STAT_MAX_LMM_GRID 128u
#define BM_STAT_MAX_BOOT_P 128u
#define BM_STAT_MAX_BOOT_B 65536u
#define BM_STAT_SUMMARY_WORDS 12u

// Execution placement for bm_gpu_stat.
typedef enum bm_stat_mode {
    BM_STAT_AUTO = 0,
    BM_STAT_GPU = 1,
    BM_STAT_CPU = 2,
    BM_STAT_HETERO = 3
} bm_stat_mode;

// GLM exponential-family distribution and link.
typedef enum bm_stat_glm_family {
    BM_STAT_GLM_GAUSSIAN = 0, // identity link: mu = eta
    BM_STAT_GLM_LOGISTIC = 1, // logit link: mu = sigmoid(eta), y in [0, 1]
    BM_STAT_GLM_POISSON = 2,  // log link: mu = exp(eta), y >= 0
    BM_STAT_GLM_GAMMA = 3     // log link: mu = exp(eta), y > 0
} bm_stat_glm_family;

// Tied event-time partial-likelihood approximation for Cox PH regression.
typedef enum bm_stat_cox_ties {
    BM_STAT_COX_BRESLOW = 0,
    BM_STAT_COX_EFRON = 1
} bm_stat_cox_ties;

// Isotropic parametric covariance family for spatial Kriging.
typedef enum bm_stat_cov_model {
    BM_STAT_COV_SPHERICAL = 0,
    BM_STAT_COV_EXPONENTIAL = 1,
    BM_STAT_COV_GAUSSIAN = 2,
    BM_STAT_COV_MATERN32 = 3,
    BM_STAT_COV_MATERN52 = 4
} bm_stat_cov_model;

// Profile likelihood criterion for batched linear mixed-effects models.
typedef enum bm_stat_lmm_criterion {
    BM_STAT_LMM_REML = 0,
    BM_STAT_LMM_ML = 1
} bm_stat_lmm_criterion;

// Multiplier distribution for deterministic wild bootstrap resampling.
typedef enum bm_stat_boot_kind {
    BM_STAT_BOOT_RADEMACHER = 0, // {-1, +1} with probability 1/2 each
    BM_STAT_BOOT_MAMMEN = 1,     // two-point Mammen distribution
    BM_STAT_BOOT_GAUSSIAN = 2    // standard normal N(0, 1)
} bm_stat_boot_kind;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL omits an
// optional buffer.
typedef struct bm_stat_buf {
    void *buf;
    size_t off;
} bm_stat_buf;

// 1. IRLS Generalized Linear Model parameters.
typedef struct bm_stat_glm_params {
    uint32_t n;                 // observations N >= 1
    uint32_t p;                 // predictors P in [1, BM_STAT_MAX_GLM_P]
    bm_stat_glm_family family;  // GAUSSIAN, LOGISTIC, POISSON, or GAMMA
    uint32_t max_iters;         // 0 = default (25), <= 200
    float l2_penalty;           // lambda >= 0 finite (default 0.0f)
    float tol;                  // 0 = default (1e-6f), else finite in (0, 1)
    uint32_t threads;           // 0 = auto, <= BM_STAT_MAX_THREADS
    uint32_t flags;             // must be 0
} bm_stat_glm_params;

// 2. Strong-Rule Coordinate-Descent Lasso / Elastic-Net path parameters.
typedef struct bm_stat_enet_params {
    uint32_t n;            // observations N >= 1
    uint32_t p;            // predictors P in [1, BM_STAT_MAX_ENET_P]
    uint32_t n_lambdas;    // path length L in [1, BM_STAT_MAX_ENET_L]
    float alpha;           // L1/L2 mixing finite in (0, 1] (default 1.0f)
    uint32_t max_iters;    // 0 = default (200), <= 5000
    float tol;             // 0 = default (1e-5f), else finite in (0, 1)
    uint32_t standardize;  // 0 = raw (X, y), 1 = standardize columns & center y
    uint32_t threads;      // 0 = auto, <= BM_STAT_MAX_THREADS
    uint32_t flags;        // must be 0
} bm_stat_enet_params;

// 3. Cox Proportional-Hazards Survival Analysis parameters.
typedef struct bm_stat_cox_params {
    uint32_t n;            // observations N >= 2
    uint32_t p;            // covariates P in [1, BM_STAT_MAX_COX_P]
    bm_stat_cox_ties ties; // BRESLOW or EFRON
    uint32_t max_iters;    // 0 = default (25), <= 200
    float l2_penalty;      // lambda >= 0 finite (default 0.0f)
    float tol;             // 0 = default (1e-6f), else finite in (0, 1)
    uint32_t threads;      // 0 = auto, <= BM_STAT_MAX_THREADS
    uint32_t flags;        // must be 0
} bm_stat_cox_params;

// 4. Empirical Variogram & Ordinary / Universal Spatial Kriging parameters.
typedef struct bm_stat_kriging_params {
    uint32_t n_obs;          // observation sites N in [2, BM_STAT_MAX_KRIG_N]
    uint32_t n_query;        // query sites M >= 1
    uint32_t dim;            // spatial dimension d in {2, 3}
    bm_stat_cov_model model; // SPHERICAL, EXPONENTIAL, GAUSSIAN, MATERN32, 52
    uint32_t trend_order;    // 0 = Ordinary Kriging, 1 = Universal linear drift
    uint32_t n_vario_bins;   // 0 = skip variogram, else <= BM_STAT_MAX_KRIG_BINS
    float sill;              // partial sill > 0 finite (default 1.0f)
    float range;             // correlation range > 0 finite (default 1.0f)
    float nugget;            // nugget variance >= 0 finite (default 0.0f)
    float vario_max_dist;    // 0 = auto (2 * range), else > 0 finite
    uint32_t threads;        // 0 = auto, <= BM_STAT_MAX_THREADS
    uint32_t flags;          // must be 0
} bm_stat_kriging_params;

// 5. Batched Spectral Linear Mixed-Effects Model (REML / ML) parameters.
typedef struct bm_stat_lmm_params {
    uint32_t batch;                   // traits B >= 1
    uint32_t n;                       // observations N >= 2
    uint32_t p;                       // fixed effects P in [1, BM_STAT_MAX_LMM_P], P < N
    bm_stat_lmm_criterion criterion;  // REML or ML
    uint32_t grid_size;               // 0 = default (32), else [4, BM_STAT_MAX_LMM_GRID]
    uint32_t brent_iters;             // 0 = default (16), else [1, 64]
    float h2_min;                     // lower heritability bound in [0, 0.999]
    float h2_max;                     // upper heritability bound in (h2_min, 0.9999]
    uint32_t threads;                 // 0 = auto, <= BM_STAT_MAX_THREADS
    uint32_t flags;                   // must be 0
} bm_stat_lmm_params;

// 6. Bit-Identical Parallel Wild Bootstrap & Westfall-Young Max-T parameters.
typedef struct bm_stat_bootstrap_params {
    uint32_t n_boot;        // bootstrap replicates B in [2, BM_STAT_MAX_BOOT_B]
    uint32_t n;             // observations N >= 2
    uint32_t p;             // predictors P in [1, BM_STAT_MAX_BOOT_P]
    bm_stat_boot_kind kind; // RADEMACHER, MAMMEN, or GAUSSIAN
    float l2_penalty;       // lambda >= 0 finite (default 0.0f)
    float ci_alpha;         // 0 = default (0.05f), else finite in (0, 0.5)
    uint64_t seed;          // Philox4x32-10 64-bit key
    uint64_t stream;        // Philox4x32-10 64-bit stream identifier
    uint32_t threads;       // 0 = auto, <= BM_STAT_MAX_THREADS
    uint32_t flags;         // must be 0
} bm_stat_bootstrap_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to keep steady-state MTLSharedEvent spin waits without timestamp
// readback overhead. Exact uint32_t counts are populated even when output
// buffers use MTLStorageModePrivate.
typedef struct bm_stat_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iterations;
    uint32_t counts[4];
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_stat_info;

// ---------------------------------------------------------------------------
// Default Constructors & Parameter Validators (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_stat_glm_params bm_stat_glm_params_default(uint32_t n, uint32_t p,
                                              bm_stat_glm_family family);
bm_stat_enet_params bm_stat_enet_params_default(uint32_t n, uint32_t p,
                                                uint32_t n_lambdas,
                                                float alpha);
bm_stat_cox_params bm_stat_cox_params_default(uint32_t n, uint32_t p,
                                              bm_stat_cox_ties ties);
bm_stat_kriging_params bm_stat_kriging_params_default(uint32_t n_obs,
                                                      uint32_t n_query,
                                                      uint32_t dim,
                                                      bm_stat_cov_model model);
bm_stat_lmm_params bm_stat_lmm_params_default(uint32_t batch, uint32_t n,
                                              uint32_t p,
                                              bm_stat_lmm_criterion criterion);
bm_stat_bootstrap_params
bm_stat_bootstrap_params_default(uint32_t n_boot, uint32_t n, uint32_t p,
                                 bm_stat_boot_kind kind);

bm_status bm_stat_glm_params_check(const bm_stat_glm_params *p);
bm_status bm_stat_enet_params_check(const bm_stat_enet_params *p);
bm_status bm_stat_cox_params_check(const bm_stat_cox_params *p);
bm_status bm_stat_kriging_params_check(const bm_stat_kriging_params *p);
bm_status bm_stat_lmm_params_check(const bm_stat_lmm_params *p);
bm_status bm_stat_bootstrap_params_check(const bm_stat_bootstrap_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON + Baremetal SME2)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_stat_glm_fit_f32(const float *X, const float *y,
                                  const float *weights, const float *offset,
                                  float *beta_out, float *se_out, float *z_out,
                                  float *mu_out, float *metrics_out,
                                  const bm_stat_glm_params *params,
                                  bm_stat_info *info);

bm_status bm_cpu_stat_enet_path_f32(const float *X, const float *y,
                                    const float *lambdas, float *beta_path_out,
                                    float *intercept_out, uint32_t *iters_out,
                                    const bm_stat_enet_params *params,
                                    bm_stat_info *info);

bm_status bm_cpu_stat_cox_fit_f32(const float *X, const float *time,
                                  const uint32_t *event, float *beta_out,
                                  float *se_out, float *h0_out,
                                  float *metrics_out,
                                  const bm_stat_cox_params *params,
                                  bm_stat_info *info);

bm_status bm_cpu_stat_kriging_f32(const float *obs_coords,
                                  const float *obs_values,
                                  const float *query_coords, float *pred_out,
                                  float *var_out, float *vario_out,
                                  uint32_t *vario_cnt_out,
                                  const bm_stat_kriging_params *params,
                                  bm_stat_info *info);

bm_status bm_cpu_stat_lmm_reml_f32(const float *UtX, const float *UtY,
                                   const float *eigvals, float *beta_out,
                                   float *h2_out, float *loglik_out,
                                   float *sigma2_out, float *se_out,
                                   float *lrt_out, float *pval_out,
                                   float *blup_out,
                                   const bm_stat_lmm_params *params,
                                   bm_stat_info *info);

bm_status bm_cpu_stat_bootstrap_f32(const float *X, const float *y,
                                    float *beta_boot_out, float *beta_hat_out,
                                    float *cov_out, float *ci_lo_out,
                                    float *ci_hi_out, float *pval_wy_out,
                                    const bm_stat_bootstrap_params *params,
                                    bm_stat_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core CPU) Statistical Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_stat bm_gpu_stat;

bm_status bm_gpu_stat_create(void *device, void *queue, bm_stat_mode mode,
                             bm_gpu_stat **out, char *message,
                             size_t message_size);
void bm_gpu_stat_free(bm_gpu_stat *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_STAT_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f. Values
// outside [0.0f, 1.0f) return BM_ERR_RANGE; non-finite values return
// BM_ERR_NONFINITE.
bm_status bm_gpu_stat_set_split(bm_gpu_stat *ctx, float gpu_frac);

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
//   - glm_fit_f32_encode:   beta_out (P*4 B), se_out (P*4 B, opt),
//                           z_out (P*4 B, opt), mu_out (N*4 B, opt),
//                           metrics_out (16 B, opt), summary (48 B, opt)
//   - enet_path_f32_encode: beta_path_out (L*P*4 B),
//                           intercept_out (L*4 B, opt),
//                           iters_out (L*4 B, opt), summary (48 B, opt)
//   - cox_fit_f32_encode:   beta_out (P*4 B), se_out (P*4 B, opt),
//                           h0_out (N*4 B, opt), metrics_out (16 B, opt),
//                           summary (48 B, opt)
//   - kriging_f32_encode:   pred_out (M*4 B), var_out (M*4 B),
//                           vario_out (bins*4 B, opt),
//                           vario_cnt_out (bins*4 B, opt), summary (48 B, opt)
//   - lmm_reml_f32_encode:  beta_out (B*P*4 B), h2_out (B*4 B),
//                           loglik_out (B*4 B), sigma2_out (B*4 B, opt),
//                           se_out (B*P*4 B, opt), lrt_out (B*4 B, opt),
//                           pval_out (B*4 B, opt), blup_out (B*N*4 B, opt),
//                           summary (48 B, opt)
//   - bootstrap_f32_encode: beta_boot_out (B*P*4 B), beta_hat_out (P*4 B, opt),
//                           cov_out (P*P*4 B, opt), ci_lo_out (P*4 B, opt),
//                           ci_hi_out (P*4 B, opt), pval_wy_out (P*4 B, opt),
//                           summary (48 B, opt)

bm_status bm_gpu_stat_glm_fit_f32_encode(
    bm_gpu_stat *ctx, void *cb, bm_stat_buf X, bm_stat_buf y,
    bm_stat_buf weights, bm_stat_buf offset, bm_stat_buf beta_out,
    bm_stat_buf se_out, bm_stat_buf z_out, bm_stat_buf mu_out,
    bm_stat_buf metrics_out, bm_stat_buf summary,
    const bm_stat_glm_params *params);

bm_status bm_gpu_stat_enet_path_f32_encode(
    bm_gpu_stat *ctx, void *cb, bm_stat_buf X, bm_stat_buf y,
    bm_stat_buf lambdas, bm_stat_buf beta_path_out, bm_stat_buf intercept_out,
    bm_stat_buf iters_out, bm_stat_buf summary,
    const bm_stat_enet_params *params);

bm_status bm_gpu_stat_cox_fit_f32_encode(
    bm_gpu_stat *ctx, void *cb, bm_stat_buf X, bm_stat_buf time,
    bm_stat_buf event, bm_stat_buf beta_out, bm_stat_buf se_out,
    bm_stat_buf h0_out, bm_stat_buf metrics_out, bm_stat_buf summary,
    const bm_stat_cox_params *params);

bm_status bm_gpu_stat_kriging_f32_encode(
    bm_gpu_stat *ctx, void *cb, bm_stat_buf obs_coords, bm_stat_buf obs_values,
    bm_stat_buf query_coords, bm_stat_buf pred_out, bm_stat_buf var_out,
    bm_stat_buf vario_out, bm_stat_buf vario_cnt_out, bm_stat_buf summary,
    const bm_stat_kriging_params *params);

bm_status bm_gpu_stat_lmm_reml_f32_encode(
    bm_gpu_stat *ctx, void *cb, bm_stat_buf UtX, bm_stat_buf UtY,
    bm_stat_buf eigvals, bm_stat_buf beta_out, bm_stat_buf h2_out,
    bm_stat_buf loglik_out, bm_stat_buf sigma2_out, bm_stat_buf se_out,
    bm_stat_buf lrt_out, bm_stat_buf pval_out, bm_stat_buf blup_out,
    bm_stat_buf summary, const bm_stat_lmm_params *params);

bm_status bm_gpu_stat_bootstrap_f32_encode(
    bm_gpu_stat *ctx, void *cb, bm_stat_buf X, bm_stat_buf y,
    bm_stat_buf beta_boot_out, bm_stat_buf beta_hat_out, bm_stat_buf cov_out,
    bm_stat_buf ci_lo_out, bm_stat_buf ci_hi_out, bm_stat_buf pval_wy_out,
    bm_stat_buf summary, const bm_stat_bootstrap_params *params);

// Synchronous operations honoring ctx's configured bm_stat_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_STAT_CPU and BM_STAT_HETERO with BM_ERR_ARG; accept
// MTLStorageModePrivate cleanly under BM_STAT_GPU and BM_STAT_AUTO (routing to
// GPU whenever any buffer is private). Safe for concurrent callers sharing ctx.

bm_status bm_gpu_stat_glm_fit_f32(bm_gpu_stat *ctx, bm_stat_buf X,
                                  bm_stat_buf y, bm_stat_buf weights,
                                  bm_stat_buf offset, bm_stat_buf beta_out,
                                  bm_stat_buf se_out, bm_stat_buf z_out,
                                  bm_stat_buf mu_out, bm_stat_buf metrics_out,
                                  const bm_stat_glm_params *params,
                                  bm_stat_info *info);

bm_status bm_gpu_stat_enet_path_f32(bm_gpu_stat *ctx, bm_stat_buf X,
                                    bm_stat_buf y, bm_stat_buf lambdas,
                                    bm_stat_buf beta_path_out,
                                    bm_stat_buf intercept_out,
                                    bm_stat_buf iters_out,
                                    const bm_stat_enet_params *params,
                                    bm_stat_info *info);

bm_status bm_gpu_stat_cox_fit_f32(bm_gpu_stat *ctx, bm_stat_buf X,
                                  bm_stat_buf time, bm_stat_buf event,
                                  bm_stat_buf beta_out, bm_stat_buf se_out,
                                  bm_stat_buf h0_out, bm_stat_buf metrics_out,
                                  const bm_stat_cox_params *params,
                                  bm_stat_info *info);

bm_status bm_gpu_stat_kriging_f32(bm_gpu_stat *ctx, bm_stat_buf obs_coords,
                                  bm_stat_buf obs_values,
                                  bm_stat_buf query_coords,
                                  bm_stat_buf pred_out, bm_stat_buf var_out,
                                  bm_stat_buf vario_out,
                                  bm_stat_buf vario_cnt_out,
                                  const bm_stat_kriging_params *params,
                                  bm_stat_info *info);

bm_status bm_gpu_stat_lmm_reml_f32(bm_gpu_stat *ctx, bm_stat_buf UtX,
                                   bm_stat_buf UtY, bm_stat_buf eigvals,
                                   bm_stat_buf beta_out, bm_stat_buf h2_out,
                                   bm_stat_buf loglik_out,
                                   bm_stat_buf sigma2_out, bm_stat_buf se_out,
                                   bm_stat_buf lrt_out, bm_stat_buf pval_out,
                                   bm_stat_buf blup_out,
                                   const bm_stat_lmm_params *params,
                                   bm_stat_info *info);

bm_status bm_gpu_stat_bootstrap_f32(bm_gpu_stat *ctx, bm_stat_buf X,
                                    bm_stat_buf y, bm_stat_buf beta_boot_out,
                                    bm_stat_buf beta_hat_out,
                                    bm_stat_buf cov_out, bm_stat_buf ci_lo_out,
                                    bm_stat_buf ci_hi_out,
                                    bm_stat_buf pval_wy_out,
                                    const bm_stat_bootstrap_params *params,
                                    bm_stat_info *info);

#ifdef __cplusplus
}
#endif

#endif
