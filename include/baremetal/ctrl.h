// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_CTRL_H
#define BAREMETAL_CTRL_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal control theory, algebraic Riccati synthesis,
// Lyapunov/Sylvester equations, receding-horizon linear MPC, balanced model
// order reduction, zonotope reachability, and stochastic MPPI engine across
// 10-core pure normal-mode ARM64 NEON CPU (src/cpu_ctrl.c), 20-core
// runtime-compiled Metal GPU (src/gpu_ctrl.m, MTLMathModeSafe), and
// zero-copy unified-memory concurrent GPU + CPU execution (BM_CTRL_HETERO),
// with zero Apple compute framework dependencies:
//   1. Batched Discrete & Continuous Algebraic Riccati Solver (DARE / CARE)
//      via quadratic-convergence Structure-Preserving Doubling (SDA) and exact
//      Cayley transform, outputting stabilizing P, optimal LQR gain K, and
//      optional exact Real-Schur closed-loop spectral radius / stability flag.
//   2. Batched Discrete/Continuous Lyapunov & General Sylvester Matrix
//      Equation Solver via Smith / Bilinear Doubling (for Schur/Hurwitz-stable
//      Lyapunov) and Hessenberg-Schur Bartels-Stewart block back-substitution
//      (for general Sylvester and indefinite fallback).
//   3. Whole-Machine Stage-Wise Riccati-Factorized Receding-Horizon Linear MPC
//      Solver via ADMM with reusable O(T (n^3 + m^3)) backward Riccati
//      factorization, O(T (n^2 + n m + m^2)) per-iteration linear solve, and
//      exact forward dynamics rollout with box state/input constraints.
//   4. Batched Balanced Truncation Model Order Reduction (MOR) & Hankel
//      Singular Values via Gramian doubling, Cholesky / PSD square-root
//      factors, parallel tournament One-Sided Jacobi SVD, and exact balanced
//      truncation (Ar, Br, Cr) inside a single MTLCommandBuffer.
//   5. Whole-Machine Zonotope Reachability & Polytopic Safety Tube Propagation
//      Z_{k+1} = A Z_k (+) B U_k (+) W_k with exact Girard order reduction
//      (principal generator retention + exact interval-hull box wrapping) and
//      halfspace support-function safety margins rho_{Z_k}(H_r) <= h_r.
//   6. Bit-Identical Whole-Machine Batched MPPI (Model Predictive Path
//      Integral) Stochastic Optimal Control via Philox4x32-10 and shared
//      op-for-op Box-Muller Gaussian sampling, obstacle-barrier costs, and
//      deterministic chunked log-sum-exp importance-weighted control updates.
//
// Buffer & composable Metal _encode conventions:
//   - All buffer byte offsets passed to _encode APIs must be 4-byte aligned
//     (off = 4 is supported on every buffer slot; guarded against 32-bit
//     shader-offset wraparound).
//   - Every _encode API accepts an optional summary buffer
//     (BM_CTRL_SUMMARY_WORDS 32-bit words = 48 bytes):
//       words[0..2]  (float):    operation metrics {total, aux, peak}
//       words[3]     (float):    status code: 0.0f = BM_OK,
//                                1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE,
//                                3.0f = BM_ERR_MEMORY
//       words[4..7]  (uint32_t): primary exact counts
//       words[8]     (uint32_t): max iterations / steps
//       words[9..10] (float):    scaled sum-of-squares pair {sc, ss}
//       words[11]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE,
//                                4 = MEMORY)

#define BM_CTRL_MAX_THREADS 16u
#define BM_CTRL_MAX_N 32u
#define BM_CTRL_MAX_M 16u
#define BM_CTRL_MAX_MPC_HORIZON 512u
#define BM_CTRL_MAX_ZONO_HORIZON 256u
#define BM_CTRL_MAX_ZONO_GENS 256u
#define BM_CTRL_MAX_ZONO_AUX_GENS 64u
#define BM_CTRL_MAX_ZONO_HALFSPACES 256u
#define BM_CTRL_MAX_MPPI_SAMPLES 65536u
#define BM_CTRL_MAX_MPPI_HORIZON 256u
#define BM_CTRL_MAX_MPPI_OBSTACLES 32u
#define BM_CTRL_MAX_MPPI_ITERS 16u
#define BM_CTRL_SUMMARY_WORDS 12u

// Execution placement for bm_gpu_ctrl.
typedef enum bm_ctrl_mode {
    BM_CTRL_AUTO = 0,
    BM_CTRL_GPU = 1,
    BM_CTRL_CPU = 2,
    BM_CTRL_HETERO = 3
} bm_ctrl_mode;

// Time domain for Riccati (DARE/CARE) and balanced model reduction.
typedef enum bm_ctrl_time_kind {
    BM_CTRL_TIME_DISCRETE = 0,
    BM_CTRL_TIME_CONTINUOUS = 1
} bm_ctrl_time_kind;

// Matrix equation family for bm_*_ctrl_lyapunov_f32.
typedef enum bm_ctrl_lyap_kind {
    BM_CTRL_LYAP_DISCRETE = 0,
    BM_CTRL_LYAP_CONTINUOUS = 1,
    BM_CTRL_SYLVESTER = 2
} bm_ctrl_lyap_kind;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL omits an
// optional buffer.
typedef struct bm_ctrl_buf {
    void *buf;
    size_t off;
} bm_ctrl_buf;

// 1. Batched Discrete / Continuous Algebraic Riccati (DARE / CARE) parameters.
typedef struct bm_ctrl_riccati_params {
    uint32_t batch;         // B >= 1
    uint32_t n;             // state dim in [1, BM_CTRL_MAX_N]
    uint32_t m;             // input dim in [1, BM_CTRL_MAX_M]
    bm_ctrl_time_kind kind; // DISCRETE (DARE) or CONTINUOUS (CARE)
    uint32_t max_iters;     // 0 = default (32), <= 128
    float tol;              // 0 = default (1e-6f), else finite in (0, 1)
    float cayley_gamma;     // 0 = auto shift for CARE, else > 0 finite
    uint32_t threads;       // 0 = auto, <= BM_CTRL_MAX_THREADS
    uint32_t flags;         // must be 0
} bm_ctrl_riccati_params;

// 2. Batched Lyapunov & General Sylvester equation parameters.
typedef struct bm_ctrl_lyap_params {
    uint32_t batch;         // B >= 1
    uint32_t n;             // rows of X in [1, BM_CTRL_MAX_N]
    uint32_t m;             // cols of X in [1, BM_CTRL_MAX_N] (m == n for LYAP)
    bm_ctrl_lyap_kind kind; // LYAP_DISCRETE, LYAP_CONTINUOUS, or SYLVESTER
    uint32_t max_iters;     // 0 = default (32), <= 128
    float tol;              // 0 = default (1e-6f), else finite in (0, 1)
    float cayley_gamma;     // 0 = auto shift for continuous LYAP, else > 0
    uint32_t threads;       // 0 = auto, <= BM_CTRL_MAX_THREADS
    uint32_t flags;         // must be 0
} bm_ctrl_lyap_params;

// 3. Stage-Wise Riccati-ADMM Linear MPC parameters.
typedef struct bm_ctrl_mpc_params {
    uint32_t batch;     // B >= 1
    uint32_t horizon;   // T in [1, BM_CTRL_MAX_MPC_HORIZON]
    uint32_t n;         // state dim in [1, BM_CTRL_MAX_N]
    uint32_t m;         // input dim in [1, BM_CTRL_MAX_M]
    uint32_t max_iters; // 0 = default (100), <= 2000
    float rho;          // 0 = auto ADMM penalty, else > 0 finite
    float alpha;        // 0 = default (1.6f), else finite in [1.0f, 1.9f]
    float eps_abs;      // 0 = default (1e-5f), else finite in (0, 1)
    float eps_rel;      // 0 = default (1e-5f), else finite in [0, 1)
    uint32_t threads;   // 0 = auto, <= BM_CTRL_MAX_THREADS
    uint32_t flags;     // must be 0
} bm_ctrl_mpc_params;

// 4. Batched Balanced Truncation Model Order Reduction (MOR) parameters.
typedef struct bm_ctrl_balred_params {
    uint32_t batch;         // B >= 1
    uint32_t n;             // full order in [1, BM_CTRL_MAX_N]
    uint32_t p;             // input dim in [1, BM_CTRL_MAX_N]
    uint32_t q;             // output dim in [1, BM_CTRL_MAX_N]
    uint32_t r;             // reduced order in [1, n]
    bm_ctrl_time_kind kind; // DISCRETE or CONTINUOUS
    uint32_t max_iters;     // 0 = default (32), <= 128
    float tol;              // 0 = default (1e-6f), else finite in (0, 1)
    uint32_t threads;       // 0 = auto, <= BM_CTRL_MAX_THREADS
    uint32_t flags;         // must be 0
} bm_ctrl_balred_params;

// 5. Batched Zonotope Reachability & Halfspace Safety Tube parameters.
typedef struct bm_ctrl_zonotope_params {
    uint32_t batch;        // B >= 1
    uint32_t horizon;      // T in [1, BM_CTRL_MAX_ZONO_HORIZON]
    uint32_t n;            // state dim in [1, BM_CTRL_MAX_N]
    uint32_t m;            // input dim in [0, BM_CTRL_MAX_M]
    uint32_t g0;           // initial generators in [1, BM_CTRL_MAX_ZONO_GENS]
    uint32_t gu;           // input generators in [0, BM_CTRL_MAX_ZONO_AUX_GENS]
    uint32_t gw;           // disturbance generators in [0, BM_CTRL_MAX_ZONO_AUX_GENS]
    uint32_t max_gens;     // Girard budget in [n, BM_CTRL_MAX_ZONO_GENS]
    uint32_t n_halfspaces; // safety halfspaces in [0, BM_CTRL_MAX_ZONO_HALFSPACES]
    uint32_t threads;      // 0 = auto, <= BM_CTRL_MAX_THREADS
    uint32_t flags;        // must be 0
} bm_ctrl_zonotope_params;

// 6. Bit-Identical Batched MPPI Stochastic Optimal Control parameters.
typedef struct bm_ctrl_mppi_params {
    uint32_t batch;       // B >= 1
    uint32_t n_samples;   // K in [1, BM_CTRL_MAX_MPPI_SAMPLES]
    uint32_t horizon;     // T in [1, BM_CTRL_MAX_MPPI_HORIZON]
    uint32_t n;           // state dim in [1, BM_CTRL_MAX_N]
    uint32_t m;           // input dim in [1, BM_CTRL_MAX_M]
    uint32_t n_obstacles; // obstacles in [0, BM_CTRL_MAX_MPPI_OBSTACLES]
    uint32_t n_iters;     // 0 = default (1), <= BM_CTRL_MAX_MPPI_ITERS
    float lambda;         // temperature > 0 finite (default 1.0f)
    float noise_std;      // 0 = exact lambda*R^{-1} cov, else > 0 finite
    uint64_t seed;        // Philox4x32-10 64-bit key
    uint32_t threads;     // 0 = auto, <= BM_CTRL_MAX_THREADS
    uint32_t flags;       // must be 0
} bm_ctrl_mppi_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to keep steady-state MTLSharedEvent spin waits without timestamp
// readback overhead. Exact uint32_t counts are populated even when output
// buffers use MTLStorageModePrivate.
typedef struct bm_ctrl_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iterations;
    uint32_t counts[4];
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_ctrl_info;

// ---------------------------------------------------------------------------
// Default Constructors & Parameter Validators (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_ctrl_riccati_params bm_ctrl_riccati_params_default(uint32_t batch,
                                                      uint32_t n, uint32_t m,
                                                      bm_ctrl_time_kind kind);
bm_ctrl_lyap_params bm_ctrl_lyap_params_default(uint32_t batch, uint32_t n,
                                                uint32_t m,
                                                bm_ctrl_lyap_kind kind);
bm_ctrl_mpc_params bm_ctrl_mpc_params_default(uint32_t batch, uint32_t horizon,
                                              uint32_t n, uint32_t m);
bm_ctrl_balred_params bm_ctrl_balred_params_default(uint32_t batch, uint32_t n,
                                                    uint32_t p, uint32_t q,
                                                    uint32_t r,
                                                    bm_ctrl_time_kind kind);
bm_ctrl_zonotope_params bm_ctrl_zonotope_params_default(uint32_t batch,
                                                        uint32_t horizon,
                                                        uint32_t n, uint32_t m,
                                                        uint32_t g0,
                                                        uint32_t max_gens);
bm_ctrl_mppi_params bm_ctrl_mppi_params_default(uint32_t batch,
                                                uint32_t n_samples,
                                                uint32_t horizon, uint32_t n,
                                                uint32_t m);

bm_status bm_ctrl_riccati_params_check(const bm_ctrl_riccati_params *p);
bm_status bm_ctrl_lyap_params_check(const bm_ctrl_lyap_params *p);
bm_status bm_ctrl_mpc_params_check(const bm_ctrl_mpc_params *p);
bm_status bm_ctrl_balred_params_check(const bm_ctrl_balred_params *p);
bm_status bm_ctrl_zonotope_params_check(const bm_ctrl_zonotope_params *p);
bm_status bm_ctrl_mppi_params_check(const bm_ctrl_mppi_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_ctrl_riccati_f32(const float *A, const float *B_mat,
                                  const float *Q, const float *R, float *P_out,
                                  float *K_out, float *rho_out,
                                  uint32_t *stable_out,
                                  const bm_ctrl_riccati_params *params,
                                  bm_ctrl_info *info);

bm_status bm_cpu_ctrl_lyapunov_f32(const float *A, const float *B_mat,
                                   const float *C_mat, float *X_out,
                                   const bm_ctrl_lyap_params *params,
                                   bm_ctrl_info *info);

bm_status bm_cpu_ctrl_mpc_solve_f32(
    const float *A, const float *B_mat, const float *c_drift, const float *Q,
    const float *R, const float *Qf, const float *q_lin, const float *r_lin,
    const float *qf_lin, const float *x0, const float *x_min,
    const float *x_max, const float *u_min, const float *u_max, float *X_out,
    float *U_out, float *cost_out, uint32_t *iters_out,
    const bm_ctrl_mpc_params *params, bm_ctrl_info *info);

bm_status bm_cpu_ctrl_balred_f32(const float *A, const float *B_mat,
                                 const float *C_mat, float *Ar_out,
                                 float *Br_out, float *Cr_out, float *hsv_out,
                                 const bm_ctrl_balred_params *params,
                                 bm_ctrl_info *info);

bm_status bm_cpu_ctrl_zonotope_reach_f32(
    const float *A, const float *B_mat, const float *c0, const float *G0,
    const float *cu, const float *Gu, const float *cw, const float *Gw,
    const float *H_mat, const float *h_vec, float *c_out, float *G_out,
    float *margin_out, uint32_t *safe_out,
    const bm_ctrl_zonotope_params *params, bm_ctrl_info *info);

bm_status bm_cpu_ctrl_mppi_f32(
    const float *A, const float *B_mat, const float *c_drift, const float *Q,
    const float *R, const float *Qf, const float *x0, const float *x_ref,
    const float *u_nom, const float *u_min, const float *u_max,
    const float *obstacles, float *U_out, float *X_out, float *cost_out,
    const bm_ctrl_mppi_params *params, bm_ctrl_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Control Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_ctrl bm_gpu_ctrl;

bm_status bm_gpu_ctrl_create(void *device, void *queue, bm_ctrl_mode mode,
                             bm_gpu_ctrl **out, char *message,
                             size_t message_size);
void bm_gpu_ctrl_free(bm_gpu_ctrl *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_CTRL_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f. Values
// outside [0.0f, 1.0f) return BM_ERR_RANGE; non-finite values return
// BM_ERR_NONFINITE.
bm_status bm_gpu_ctrl_set_split(bm_gpu_ctrl *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off = 4 supported on every buffer slot, guarded against 32-bit
// shader-offset wraparound). Validate ALL arguments, bounds, full M x M and
// M x N overlaps, PSO threadgroup/simdgroup invariants, and pre-allocate ALL
// scratch buffers (enforcing UINT32_MAX per-buffer & 4 GiB total caps) BEFORE
// opening [cb computeCommandEncoder]. Recycle scratch via a per-slot
// MTLSharedEvent pool with zero completion handlers.
//
// Documented exact output byte lengths (verified with 0xA5 guard canaries
// immediately following off + documented_bytes):
//   - riccati_f32_encode:        P_out (B*n*n*4 B), K_out (B*m*n*4 B, opt),
//                                rho_out (B*4 B, opt), stable_out (B*4 B, opt),
//                                summary (48 B, opt)
//   - lyapunov_f32_encode:       X_out (B*n*m*4 B), summary (48 B, opt)
//   - mpc_solve_f32_encode:      X_out (B*(T+1)*n*4 B), U_out (B*T*m*4 B),
//                                cost_out (B*4 B, opt), iters_out (B*4 B, opt),
//                                summary (48 B, opt)
//   - balred_f32_encode:         Ar_out (B*r*r*4 B), Br_out (B*r*p*4 B),
//                                Cr_out (B*q*r*4 B), hsv_out (B*n*4 B, opt),
//                                summary (48 B, opt)
//   - zonotope_reach_f32_encode: c_out (B*(T+1)*n*4 B),
//                                G_out (B*(T+1)*n*max_gens*4 B),
//                                margin_out (B*(T+1)*n_h*4 B, opt),
//                                safe_out (B*4 B, opt), summary (48 B, opt)
//   - mppi_f32_encode:           U_out (B*T*m*4 B),
//                                X_out (B*(T+1)*n*4 B, opt),
//                                cost_out (B*4 B, opt), summary (48 B, opt)

bm_status bm_gpu_ctrl_riccati_f32_encode(
    bm_gpu_ctrl *ctx, void *cb, bm_ctrl_buf A, bm_ctrl_buf B_mat,
    bm_ctrl_buf Q, bm_ctrl_buf R, bm_ctrl_buf P_out, bm_ctrl_buf K_out,
    bm_ctrl_buf rho_out, bm_ctrl_buf stable_out, bm_ctrl_buf summary,
    const bm_ctrl_riccati_params *params);

bm_status bm_gpu_ctrl_lyapunov_f32_encode(
    bm_gpu_ctrl *ctx, void *cb, bm_ctrl_buf A, bm_ctrl_buf B_mat,
    bm_ctrl_buf C_mat, bm_ctrl_buf X_out, bm_ctrl_buf summary,
    const bm_ctrl_lyap_params *params);

bm_status bm_gpu_ctrl_mpc_solve_f32_encode(
    bm_gpu_ctrl *ctx, void *cb, bm_ctrl_buf A, bm_ctrl_buf B_mat,
    bm_ctrl_buf c_drift, bm_ctrl_buf Q, bm_ctrl_buf R, bm_ctrl_buf Qf,
    bm_ctrl_buf q_lin, bm_ctrl_buf r_lin, bm_ctrl_buf qf_lin, bm_ctrl_buf x0,
    bm_ctrl_buf x_min, bm_ctrl_buf x_max, bm_ctrl_buf u_min, bm_ctrl_buf u_max,
    bm_ctrl_buf X_out, bm_ctrl_buf U_out, bm_ctrl_buf cost_out,
    bm_ctrl_buf iters_out, bm_ctrl_buf summary,
    const bm_ctrl_mpc_params *params);

bm_status bm_gpu_ctrl_balred_f32_encode(
    bm_gpu_ctrl *ctx, void *cb, bm_ctrl_buf A, bm_ctrl_buf B_mat,
    bm_ctrl_buf C_mat, bm_ctrl_buf Ar_out, bm_ctrl_buf Br_out,
    bm_ctrl_buf Cr_out, bm_ctrl_buf hsv_out, bm_ctrl_buf summary,
    const bm_ctrl_balred_params *params);

bm_status bm_gpu_ctrl_zonotope_reach_f32_encode(
    bm_gpu_ctrl *ctx, void *cb, bm_ctrl_buf A, bm_ctrl_buf B_mat,
    bm_ctrl_buf c0, bm_ctrl_buf G0, bm_ctrl_buf cu, bm_ctrl_buf Gu,
    bm_ctrl_buf cw, bm_ctrl_buf Gw, bm_ctrl_buf H_mat, bm_ctrl_buf h_vec,
    bm_ctrl_buf c_out, bm_ctrl_buf G_out, bm_ctrl_buf margin_out,
    bm_ctrl_buf safe_out, bm_ctrl_buf summary,
    const bm_ctrl_zonotope_params *params);

bm_status bm_gpu_ctrl_mppi_f32_encode(
    bm_gpu_ctrl *ctx, void *cb, bm_ctrl_buf A, bm_ctrl_buf B_mat,
    bm_ctrl_buf c_drift, bm_ctrl_buf Q, bm_ctrl_buf R, bm_ctrl_buf Qf,
    bm_ctrl_buf x0, bm_ctrl_buf x_ref, bm_ctrl_buf u_nom, bm_ctrl_buf u_min,
    bm_ctrl_buf u_max, bm_ctrl_buf obstacles, bm_ctrl_buf U_out,
    bm_ctrl_buf X_out, bm_ctrl_buf cost_out, bm_ctrl_buf summary,
    const bm_ctrl_mppi_params *params);

// Synchronous operations honoring ctx's configured bm_ctrl_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_CTRL_CPU and BM_CTRL_HETERO with BM_ERR_ARG; accept
// MTLStorageModePrivate cleanly under BM_CTRL_GPU and BM_CTRL_AUTO (routing to
// GPU whenever any buffer is private). Safe for concurrent callers sharing ctx.

bm_status bm_gpu_ctrl_riccati_f32(bm_gpu_ctrl *ctx, bm_ctrl_buf A,
                                  bm_ctrl_buf B_mat, bm_ctrl_buf Q,
                                  bm_ctrl_buf R, bm_ctrl_buf P_out,
                                  bm_ctrl_buf K_out, bm_ctrl_buf rho_out,
                                  bm_ctrl_buf stable_out,
                                  const bm_ctrl_riccati_params *params,
                                  bm_ctrl_info *info);

bm_status bm_gpu_ctrl_lyapunov_f32(bm_gpu_ctrl *ctx, bm_ctrl_buf A,
                                   bm_ctrl_buf B_mat, bm_ctrl_buf C_mat,
                                   bm_ctrl_buf X_out,
                                   const bm_ctrl_lyap_params *params,
                                   bm_ctrl_info *info);

bm_status bm_gpu_ctrl_mpc_solve_f32(
    bm_gpu_ctrl *ctx, bm_ctrl_buf A, bm_ctrl_buf B_mat, bm_ctrl_buf c_drift,
    bm_ctrl_buf Q, bm_ctrl_buf R, bm_ctrl_buf Qf, bm_ctrl_buf q_lin,
    bm_ctrl_buf r_lin, bm_ctrl_buf qf_lin, bm_ctrl_buf x0, bm_ctrl_buf x_min,
    bm_ctrl_buf x_max, bm_ctrl_buf u_min, bm_ctrl_buf u_max, bm_ctrl_buf X_out,
    bm_ctrl_buf U_out, bm_ctrl_buf cost_out, bm_ctrl_buf iters_out,
    const bm_ctrl_mpc_params *params, bm_ctrl_info *info);

bm_status bm_gpu_ctrl_balred_f32(bm_gpu_ctrl *ctx, bm_ctrl_buf A,
                                 bm_ctrl_buf B_mat, bm_ctrl_buf C_mat,
                                 bm_ctrl_buf Ar_out, bm_ctrl_buf Br_out,
                                 bm_ctrl_buf Cr_out, bm_ctrl_buf hsv_out,
                                 const bm_ctrl_balred_params *params,
                                 bm_ctrl_info *info);

bm_status bm_gpu_ctrl_zonotope_reach_f32(
    bm_gpu_ctrl *ctx, bm_ctrl_buf A, bm_ctrl_buf B_mat, bm_ctrl_buf c0,
    bm_ctrl_buf G0, bm_ctrl_buf cu, bm_ctrl_buf Gu, bm_ctrl_buf cw,
    bm_ctrl_buf Gw, bm_ctrl_buf H_mat, bm_ctrl_buf h_vec, bm_ctrl_buf c_out,
    bm_ctrl_buf G_out, bm_ctrl_buf margin_out, bm_ctrl_buf safe_out,
    const bm_ctrl_zonotope_params *params, bm_ctrl_info *info);

bm_status bm_gpu_ctrl_mppi_f32(
    bm_gpu_ctrl *ctx, bm_ctrl_buf A, bm_ctrl_buf B_mat, bm_ctrl_buf c_drift,
    bm_ctrl_buf Q, bm_ctrl_buf R, bm_ctrl_buf Qf, bm_ctrl_buf x0,
    bm_ctrl_buf x_ref, bm_ctrl_buf u_nom, bm_ctrl_buf u_min, bm_ctrl_buf u_max,
    bm_ctrl_buf obstacles, bm_ctrl_buf U_out, bm_ctrl_buf X_out,
    bm_ctrl_buf cost_out, const bm_ctrl_mppi_params *params,
    bm_ctrl_info *info);

#ifdef __cplusplus
}
#endif

#endif
