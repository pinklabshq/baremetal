// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_ECON_H
#define BAREMETAL_ECON_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Computational Macroeconomics, Dynamic Programming,
// Heterogeneous-Agent General Equilibrium, Rational-Expectations DSGE, and
// Mean-Field Games Engine across 10-core pure normal-mode ARM64 NEON CPU
// (src/cpu_econ.c), 20-core runtime-compiled Metal GPU kernels
// (src/gpu_econ.m, MTLMathModeSafe), and zero-copy unified-memory concurrent
// GPU + CPU execution (BM_ECON_HETERO), with zero Apple compute framework
// dependencies:
//
//   1. Batched Stochastic Dynamic Programming Value-Function Iteration (VFI)
//      and Howard Policy Improvement (bm_{cpu,gpu}_econ_vfi_f32):
//      Solves infinite-horizon stochastic neoclassical growth Bellman equations
//      V(k, z) = max_{k'} { u_gamma(z k^alpha + (1 - delta) k - k')
//                           + beta sum_{z'} Pi(z, z') V(k', z') }
//      using Topkis supermodular monotonicity pruning, Howard policy
//      improvement sweeps, and exact Bellman residual evaluation.
//
//   2. Batched Carroll Endogenous Grid Method (EGM) Income-Fluctuation Solver
//      (bm_{cpu,gpu}_econ_egm_f32):
//      Solves incomplete-markets Bewley-Huggett-Aiyagari household Euler
//      equations c(a, z)^(-gamma) = beta (1 + r) E[c(a', z')^(-gamma)] subject
//      to borrowing constraint a' >= a_min by inverting marginal utility on the
//      exogenous post-decision asset grid and linearly interpolating back onto
//      exogenous assets with exact corner-region handling.
//
//   3. Batched Heterogeneous-Agent Stationary Wealth Distribution (Young
//      Lottery Histogram) and Aiyagari General-Equilibrium Interest-Rate
//      Clearing (bm_{cpu,gpu}_econ_aiyagari_f32):
//      Computes invariant wealth-income distributions g(a, z) via Young's
//      non-stochastic 2-point lottery forward operator, evaluates aggregate
//      capital supply K^s(r) and wealth Gini coefficient, and solves general-
//      equilibrium clearing K^s(r*) = K^d(r*) via safeguarded bracketed
//      Brent/secant root-finding coupled with warm-started EGM.
//
//   4. Batched Linear Rational-Expectations DSGE Generalized Schur (Klein QZ)
//      Policy-Function, IRF, and Unconditional Moments Solver
//      (bm_{cpu,gpu}_econ_dsge_qz_f32):
//      Solves A E_t[x_{t+1}] = B x_t + C eps_t via baremetal real generalized
//      Schur (QZ) decomposition with stable/explosive eigenvalue reordering,
//      Blanchard-Kahn determinacy classification, unique policy extraction
//      (P, Q) satisfying x_{t+1} = P x_t + Q eps_{t+1}, impulse responses, and
//      exact discrete Lyapunov doubling for unconditional covariance Sigma.
//
//   5. Single-CB Continuous-Time Achdou-Han-Lasry-Lions-Moll Mean-Field Game
//      (HJB Implicit Upwind + KFE Adjoint Fokker-Planck,
//       bm_{cpu,gpu}_econ_mfg_hjb_f32):
//      Solves coupled continuous-time HJB upwind finite-difference PDEs
//      rho v = u(c) + s d_a v + Lambda v and exact discrete adjoint Kolmogorov
//      Forward Equations A^T g = 0 preserving sum(g) = 1 and M-matrix
//      monotonicity inside a single Metal command buffer.
//
//   6. Batched Walrasian General-Equilibrium Excess-Demand and Arrow-Debreu
//      Pure-Exchange Homotopy-Newton Solver (bm_{cpu,gpu}_econ_walras_f32):
//      Solves N-good, H-household CES and Cobb-Douglas Walrasian equilibrium
//      prices p* in Delta^(N-1) satisfying Z(p*) = 0 and Walras's Law
//      p . Z(p) = 0 via log-price damped Newton-Raphson with exact analytical
//      excess-demand Jacobians and homotopy/tatonnement fallback.
//
// Status priority:
//   - Structural / NULL / alignment / device / bounds / overlap / invalid enum
//     or flag errors return BM_ERR_ARG.
//   - Non-finite floats return BM_ERR_NONFINITE strictly before range checks
//     return BM_ERR_RANGE, across descriptors, shared buffers, and private
//     buffers, whether info is NULL or non-NULL.

#define BM_ECON_MAX_THREADS 16u
#define BM_ECON_SUMMARY_WORDS 8u

// Pillar 1 limits (Stochastic VFI + Howard Policy Iteration)
#define BM_ECON_VFI_MAX_BATCH 16384u
#define BM_ECON_VFI_MIN_K 4u
#define BM_ECON_VFI_MAX_K 4096u
#define BM_ECON_VFI_MAX_Z 32u
#define BM_ECON_VFI_MAX_ITERS 4096u
#define BM_ECON_VFI_MAX_HOWARD 256u
#define BM_ECON_VFI_PARAM_STRIDE 4u
#define BM_ECON_VFI_FLAG_SHARED_MARKOV 1u
#define BM_ECON_VFI_FLAG_FIXED_ITERS 2u

// Pillar 2 limits (Carroll Endogenous Grid Method)
#define BM_ECON_EGM_MAX_BATCH 65536u
#define BM_ECON_EGM_MIN_A 4u
#define BM_ECON_EGM_MAX_A 4096u
#define BM_ECON_EGM_MAX_Z 32u
#define BM_ECON_EGM_MAX_ITERS 4096u
#define BM_ECON_EGM_PARAM_STRIDE 4u
#define BM_ECON_EGM_FLAG_SHARED_MARKOV 1u
#define BM_ECON_EGM_FLAG_FIXED_ITERS 2u

// Pillar 3 limits (Aiyagari General Equilibrium & Young Lottery Distribution)
#define BM_ECON_AIYAGARI_MAX_BATCH 16384u
#define BM_ECON_AIYAGARI_MIN_A 4u
#define BM_ECON_AIYAGARI_MAX_A 4096u
#define BM_ECON_AIYAGARI_MAX_Z 32u
#define BM_ECON_AIYAGARI_MAX_GE_ITERS 128u
#define BM_ECON_AIYAGARI_MAX_EGM_ITERS 4096u
#define BM_ECON_AIYAGARI_MAX_DIST_ITERS 16384u
#define BM_ECON_AIYAGARI_PARAM_STRIDE 5u
#define BM_ECON_AIYAGARI_EQ_STRIDE 4u
#define BM_ECON_AIYAGARI_RESID_STRIDE 2u
#define BM_ECON_AIYAGARI_FLAG_SHARED_MARKOV 1u
#define BM_ECON_AIYAGARI_FLAG_FIXED_ITERS 2u

// Pillar 4 limits (DSGE Klein QZ Generalized Schur)
#define BM_ECON_DSGE_MAX_BATCH 65536u
#define BM_ECON_DSGE_MIN_VARS 2u
#define BM_ECON_DSGE_MAX_VARS 32u
#define BM_ECON_DSGE_MAX_IRF 256u
#define BM_ECON_DSGE_RESID_STRIDE 2u

// Pillar 5 limits (Continuous-Time Achdou-Moll Mean-Field Game HJB + KFE)
#define BM_ECON_MFG_MAX_BATCH 16384u
#define BM_ECON_MFG_MIN_A 8u
#define BM_ECON_MFG_MAX_A 4096u
#define BM_ECON_MFG_MAX_Z 16u
#define BM_ECON_MFG_MAX_HJB_ITERS 2048u
#define BM_ECON_MFG_MAX_KFE_ITERS 4096u
#define BM_ECON_MFG_PARAM_STRIDE 4u
#define BM_ECON_MFG_RESID_STRIDE 3u
#define BM_ECON_MFG_FLAG_SHARED_MARKOV 1u
#define BM_ECON_MFG_FLAG_FIXED_ITERS 2u

// Pillar 6 limits (Walrasian Arrow-Debreu Pure-Exchange Equilibrium)
#define BM_ECON_WALRAS_MAX_BATCH 65536u
#define BM_ECON_WALRAS_MIN_GOODS 2u
#define BM_ECON_WALRAS_MAX_GOODS 128u
#define BM_ECON_WALRAS_MAX_HOUSEHOLDS 1024u
#define BM_ECON_WALRAS_MAX_ITERS 512u
#define BM_ECON_WALRAS_STATS_STRIDE 3u
#define BM_ECON_WALRAS_FLAG_FIXED_ITERS 1u

// Execution placement for bm_gpu_econ.
typedef enum bm_econ_mode {
    BM_ECON_AUTO = 0,
    BM_ECON_GPU = 1,
    BM_ECON_CPU = 2,
    BM_ECON_HETERO = 3
} bm_econ_mode;

// Operating mode for Pillar 3 Aiyagari engine.
typedef enum bm_econ_aiyagari_mode {
    BM_ECON_AIYAGARI_EQUILIBRIUM = 0,
    BM_ECON_AIYAGARI_DISTRIBUTION = 1
} bm_econ_aiyagari_mode;

// Blanchard-Kahn determinacy classification written to bk_status_out in Pillar
// 4 DSGE Klein QZ.
typedef enum bm_econ_dsge_bk {
    BM_ECON_DSGE_DETERMINATE = 0,
    BM_ECON_DSGE_INDETERMINATE = 1,
    BM_ECON_DSGE_EXPLOSIVE = 2
} bm_econ_dsge_bk;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL leaves an
// optional buffer omitted.
typedef struct bm_econ_buf {
    void *buf;
    size_t off;
} bm_econ_buf;

// 1. Batched Stochastic Dynamic Programming VFI + Howard Policy Improvement.
// econ_params_in layout: [B * 4] = (beta, gamma, alpha, delta).
// State arrays use layout [b][z][i] where i in [0, n_k), z in [0, n_z).
typedef struct bm_econ_vfi_params {
    uint32_t batch;        // B in [1, 16384]
    uint32_t n_k;          // Nk in [4, 4096]
    uint32_t n_z;          // Nz in [1, 32]
    uint32_t max_iters;    // [1, 4096]
    uint32_t howard_steps; // [0, 256] (0 = pure Bellman iteration)
    float tol;             // 0 -> 1e-6f, >= 0
    uint32_t threads;      // 0 = auto, <= BM_ECON_MAX_THREADS
    uint32_t flags;        // bitmask of BM_ECON_VFI_FLAG_*
} bm_econ_vfi_params;

// 2. Batched Carroll Endogenous Grid Method (EGM) Euler Solver.
// econ_params_in layout: [B * 4] = (beta, gamma, r, w).
// State arrays use layout [b][z][i] where i in [0, n_a), z in [0, n_z).
typedef struct bm_econ_egm_params {
    uint32_t batch;     // B in [1, 65536]
    uint32_t n_a;       // Na in [4, 4096]
    uint32_t n_z;       // Nz in [1, 32]
    uint32_t max_iters; // [1, 4096]
    float tol;          // 0 -> 1e-6f, >= 0
    uint32_t threads;   // 0 = auto, <= BM_ECON_MAX_THREADS
    uint32_t flags;     // bitmask of BM_ECON_EGM_FLAG_*
} bm_econ_egm_params;

// 3. Batched Stationary Wealth Distribution & Aiyagari General Equilibrium.
// econ_params_in layout: [B * 5] = (beta, gamma, alpha, delta, tfp_a).
// eq_out layout: [B * 4] = (r_star, w_star, k_supply, gini).
// resid_out layout: [B * 2] = (ge_rel_resid, dist_l1_resid).
typedef struct bm_econ_aiyagari_params {
    uint32_t batch;              // B in [1, 16384]
    uint32_t n_a;                // Na in [4, 4096]
    uint32_t n_z;                // Nz in [1, 32]
    bm_econ_aiyagari_mode mode;  // EQUILIBRIUM or DISTRIBUTION
    uint32_t max_ge_iters;       // 0 -> 32, <= 128
    uint32_t max_egm_iters;      // 0 -> 400, <= 4096
    uint32_t max_dist_iters;     // 0 -> 2000, <= 16384
    float r_lo;                  // 0 with r_hi == 0 -> auto bracket
    float r_hi;                  // when explicit, r_lo < r_hi
    float tol_ge;                // 0 -> 1e-5f, >= 0
    float tol_egm;               // 0 -> 1e-6f, >= 0
    float tol_dist;              // 0 -> 1e-6f, >= 0
    uint32_t threads;            // 0 = auto, <= BM_ECON_MAX_THREADS
    uint32_t flags;              // bitmask of BM_ECON_AIYAGARI_FLAG_*
} bm_econ_aiyagari_params;

// 4. Batched Linear Rational-Expectations DSGE Klein QZ Solver.
// a_in, b_in, p_out, cov_out: [B * N * N] row-major.
// c_in, q_out: [B * N * S] row-major.
// irf_out (optional): [B * H * N * S] row-major [b][h][i][s].
// resid_out (optional): [B * 2] = (||A P^2 - B P||_inf, lyap_inf_resid).
typedef struct bm_econ_dsge_qz_params {
    uint32_t batch;       // B in [1, 65536]
    uint32_t n_vars;      // N in [2, 32]
    uint32_t n_predet;    // n1 in [1, N - 1]
    uint32_t n_shocks;    // S in [1, N]
    uint32_t irf_horizon; // H in [0, 256]
    float qz_cutoff;      // 0 -> 1.0f, in (0, 2.0f]
    uint32_t threads;     // 0 = auto, <= BM_ECON_MAX_THREADS
    uint32_t flags;       // must be 0
} bm_econ_dsge_qz_params;

// 5. Continuous-Time Achdou-Moll Mean-Field Game (HJB Upwind + Adjoint KFE).
// econ_params_in layout: [B * 4] = (rho, gamma, r, w).
// lambda_in layout: Poisson generator rows summing to 0, off-diagonals >= 0.
// resid_out layout: [B * 3] = (hjb_inf_resid, kfe_l1_resid, k_agg).
typedef struct bm_econ_mfg_hjb_params {
    uint32_t batch;         // B in [1, 16384]
    uint32_t n_a;           // Na in [8, 4096]
    uint32_t n_z;           // Nz in [1, 16]
    uint32_t max_hjb_iters; // [1, 2048]
    uint32_t max_kfe_iters; // 0 -> 200, <= 4096
    float dt_hjb;           // 0 -> 100.0f, > 0
    float dt_kfe;           // 0 -> 50.0f, > 0
    float tol_hjb;          // 0 -> 1e-6f, >= 0
    float tol_kfe;          // 0 -> 1e-6f, >= 0
    uint32_t threads;       // 0 = auto, <= BM_ECON_MAX_THREADS
    uint32_t flags;         // bitmask of BM_ECON_MFG_FLAG_*
} bm_econ_mfg_hjb_params;

// 6. Batched Walrasian General-Equilibrium Pure-Exchange Solver.
// alpha_in, endow_in layout: [B * H * N] row-major [b][h][j].
// sigma_in layout: [B * H] (CES elasticity > 0; |sigma - 1| < 1e-5 => CD).
// stats_out layout: [B * 3] = (||Z(p*)||_inf, |p* . Z(p*)|, iters).
typedef struct bm_econ_walras_params {
    uint32_t batch;        // B in [1, 65536]
    uint32_t n_goods;      // N in [2, 128]
    uint32_t n_households; // H in [1, 1024]
    uint32_t max_iters;    // [1, 512]
    float tol;             // 0 -> 1e-6f, >= 0
    uint32_t threads;      // 0 = auto, <= BM_ECON_MAX_THREADS
    uint32_t flags;        // bitmask of BM_ECON_WALRAS_FLAG_*
} bm_econ_walras_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to avoid GPU timestamp readback overhead.
typedef struct bm_econ_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iters_used;
    uint32_t aux_count;
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_econ_info;

// ---------------------------------------------------------------------------
// Parameter Validators
// ---------------------------------------------------------------------------

bm_status bm_econ_vfi_params_check(const bm_econ_vfi_params *p);
bm_status bm_econ_egm_params_check(const bm_econ_egm_params *p);
bm_status bm_econ_aiyagari_params_check(const bm_econ_aiyagari_params *p);
bm_status bm_econ_dsge_qz_params_check(const bm_econ_dsge_qz_params *p);
bm_status bm_econ_mfg_hjb_params_check(const bm_econ_mfg_hjb_params *p);
bm_status bm_econ_walras_params_check(const bm_econ_walras_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_econ_vfi_f32(
    const float *k_grid_in, const float *z_grid_in, const float *pi_in,
    const float *econ_params_in, const float *v_init_in, float *v_out,
    float *policy_k_out, uint32_t *policy_idx_out, float *policy_c_out,
    float *resid_out, const bm_econ_vfi_params *params, bm_econ_info *info);

bm_status bm_cpu_econ_egm_f32(
    const float *a_grid_in, const float *z_grid_in, const float *pi_in,
    const float *econ_params_in, const float *c_init_in, float *c_out,
    float *a_prime_out, float *euler_err_out, const bm_econ_egm_params *params,
    bm_econ_info *info);

bm_status bm_cpu_econ_aiyagari_f32(
    const float *a_grid_in, const float *z_grid_in, const float *pi_in,
    const float *econ_params_in, const float *a_prime_in, float *g_out,
    float *c_out, float *a_prime_out, float *eq_out, float *resid_out,
    const bm_econ_aiyagari_params *params, bm_econ_info *info);

bm_status bm_cpu_econ_dsge_qz_f32(
    const float *a_in, const float *b_in, const float *c_in, float *p_out,
    float *q_out, uint32_t *bk_status_out, float *irf_out, float *cov_out,
    float *resid_out, const bm_econ_dsge_qz_params *params,
    bm_econ_info *info);

bm_status bm_cpu_econ_mfg_hjb_f32(
    const float *a_grid_in, const float *z_grid_in, const float *lambda_in,
    const float *econ_params_in, const float *v_init_in, float *v_out,
    float *c_out, float *g_out, float *s_out, float *resid_out,
    const bm_econ_mfg_hjb_params *params, bm_econ_info *info);

bm_status bm_cpu_econ_walras_f32(
    const float *alpha_in, const float *endow_in, const float *sigma_in,
    const float *p_init_in, float *p_out, float *z_out, float *stats_out,
    const bm_econ_walras_params *params, bm_econ_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_econ bm_gpu_econ;

bm_status bm_gpu_econ_create(void *device, void *queue, bm_econ_mode mode,
                             bm_gpu_econ **out, char *message,
                             size_t message_size);
void bm_gpu_econ_free(bm_gpu_econ *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_ECON_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f. Non-finite
// values return BM_ERR_NONFINITE; values outside [0.0f, 1.0f) return
// BM_ERR_RANGE.
bm_status bm_gpu_econ_set_split(bm_gpu_econ *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off = 4 supported on every slot, guarded against 32-bit offset
// wraparound). Pre-allocate ALL scratch (UINT32_MAX per-buffer, 4 GiB total)
// and validate ALL bounds, device matches, full overlaps, and exact PSO
// threadgroup / simdgroup limits BEFORE opening any compute encoder on cb.
//
// Optional summary buffer (BM_ECON_SUMMARY_WORDS 32-bit words = 32 bytes):
//   words[0..2] (float):    operation metrics (total / RMS / peak)
//   words[3]    (float):    status code: 0.0f = BM_OK,
//                           1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE
//   words[4]    (uint32_t): exact processed item count
//   words[5]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE)
//   words[6]    (uint32_t): max iterations used
//   words[7]    (uint32_t): auxiliary count

bm_status bm_gpu_econ_vfi_f32_encode(
    bm_gpu_econ *ctx, void *cb, bm_econ_buf k_grid_in, bm_econ_buf z_grid_in,
    bm_econ_buf pi_in, bm_econ_buf econ_params_in, bm_econ_buf v_init_in,
    bm_econ_buf v_out, bm_econ_buf policy_k_out, bm_econ_buf policy_idx_out,
    bm_econ_buf policy_c_out, bm_econ_buf resid_out, bm_econ_buf summary,
    const bm_econ_vfi_params *params);

bm_status bm_gpu_econ_egm_f32_encode(
    bm_gpu_econ *ctx, void *cb, bm_econ_buf a_grid_in, bm_econ_buf z_grid_in,
    bm_econ_buf pi_in, bm_econ_buf econ_params_in, bm_econ_buf c_init_in,
    bm_econ_buf c_out, bm_econ_buf a_prime_out, bm_econ_buf euler_err_out,
    bm_econ_buf summary, const bm_econ_egm_params *params);

bm_status bm_gpu_econ_aiyagari_f32_encode(
    bm_gpu_econ *ctx, void *cb, bm_econ_buf a_grid_in, bm_econ_buf z_grid_in,
    bm_econ_buf pi_in, bm_econ_buf econ_params_in, bm_econ_buf a_prime_in,
    bm_econ_buf g_out, bm_econ_buf c_out, bm_econ_buf a_prime_out,
    bm_econ_buf eq_out, bm_econ_buf resid_out, bm_econ_buf summary,
    const bm_econ_aiyagari_params *params);

bm_status bm_gpu_econ_dsge_qz_f32_encode(
    bm_gpu_econ *ctx, void *cb, bm_econ_buf a_in, bm_econ_buf b_in,
    bm_econ_buf c_in, bm_econ_buf p_out, bm_econ_buf q_out,
    bm_econ_buf bk_status_out, bm_econ_buf irf_out, bm_econ_buf cov_out,
    bm_econ_buf resid_out, bm_econ_buf summary,
    const bm_econ_dsge_qz_params *params);

bm_status bm_gpu_econ_mfg_hjb_f32_encode(
    bm_gpu_econ *ctx, void *cb, bm_econ_buf a_grid_in, bm_econ_buf z_grid_in,
    bm_econ_buf lambda_in, bm_econ_buf econ_params_in, bm_econ_buf v_init_in,
    bm_econ_buf v_out, bm_econ_buf c_out, bm_econ_buf g_out, bm_econ_buf s_out,
    bm_econ_buf resid_out, bm_econ_buf summary,
    const bm_econ_mfg_hjb_params *params);

bm_status bm_gpu_econ_walras_f32_encode(
    bm_gpu_econ *ctx, void *cb, bm_econ_buf alpha_in, bm_econ_buf endow_in,
    bm_econ_buf sigma_in, bm_econ_buf p_init_in, bm_econ_buf p_out,
    bm_econ_buf z_out, bm_econ_buf stats_out, bm_econ_buf summary,
    const bm_econ_walras_params *params);

// Synchronous operations honoring ctx's configured bm_econ_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_ECON_CPU and BM_ECON_HETERO with BM_ERR_ARG; accept
// MTLStorageModePrivate cleanly under BM_ECON_GPU and BM_ECON_AUTO. Safe for
// concurrent callers sharing ctx.

bm_status bm_gpu_econ_vfi_f32(
    bm_gpu_econ *ctx, bm_econ_buf k_grid_in, bm_econ_buf z_grid_in,
    bm_econ_buf pi_in, bm_econ_buf econ_params_in, bm_econ_buf v_init_in,
    bm_econ_buf v_out, bm_econ_buf policy_k_out, bm_econ_buf policy_idx_out,
    bm_econ_buf policy_c_out, bm_econ_buf resid_out,
    const bm_econ_vfi_params *params, bm_econ_info *info);

bm_status bm_gpu_econ_egm_f32(
    bm_gpu_econ *ctx, bm_econ_buf a_grid_in, bm_econ_buf z_grid_in,
    bm_econ_buf pi_in, bm_econ_buf econ_params_in, bm_econ_buf c_init_in,
    bm_econ_buf c_out, bm_econ_buf a_prime_out, bm_econ_buf euler_err_out,
    const bm_econ_egm_params *params, bm_econ_info *info);

bm_status bm_gpu_econ_aiyagari_f32(
    bm_gpu_econ *ctx, bm_econ_buf a_grid_in, bm_econ_buf z_grid_in,
    bm_econ_buf pi_in, bm_econ_buf econ_params_in, bm_econ_buf a_prime_in,
    bm_econ_buf g_out, bm_econ_buf c_out, bm_econ_buf a_prime_out,
    bm_econ_buf eq_out, bm_econ_buf resid_out,
    const bm_econ_aiyagari_params *params, bm_econ_info *info);

bm_status bm_gpu_econ_dsge_qz_f32(
    bm_gpu_econ *ctx, bm_econ_buf a_in, bm_econ_buf b_in, bm_econ_buf c_in,
    bm_econ_buf p_out, bm_econ_buf q_out, bm_econ_buf bk_status_out,
    bm_econ_buf irf_out, bm_econ_buf cov_out, bm_econ_buf resid_out,
    const bm_econ_dsge_qz_params *params, bm_econ_info *info);

bm_status bm_gpu_econ_mfg_hjb_f32(
    bm_gpu_econ *ctx, bm_econ_buf a_grid_in, bm_econ_buf z_grid_in,
    bm_econ_buf lambda_in, bm_econ_buf econ_params_in, bm_econ_buf v_init_in,
    bm_econ_buf v_out, bm_econ_buf c_out, bm_econ_buf g_out, bm_econ_buf s_out,
    bm_econ_buf resid_out, const bm_econ_mfg_hjb_params *params,
    bm_econ_info *info);

bm_status bm_gpu_econ_walras_f32(
    bm_gpu_econ *ctx, bm_econ_buf alpha_in, bm_econ_buf endow_in,
    bm_econ_buf sigma_in, bm_econ_buf p_init_in, bm_econ_buf p_out,
    bm_econ_buf z_out, bm_econ_buf stats_out,
    const bm_econ_walras_params *params, bm_econ_info *info);

#ifdef __cplusplus
}
#endif

#endif
