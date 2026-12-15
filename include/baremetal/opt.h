// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_OPT_H
#define BAREMETAL_OPT_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal numerical optimization, state estimation, and convex
// quadratic programming engine across 10-core ARM64 NEON / Dual-SME2 CPU,
// Metal GPU (MTLMathModeSafe), and zero-copy unified-memory concurrent
// GPU + CPU execution:
//   1. Batched and large dense Convex Quadratic Programming via operator-
//      splitting ADMM (FP32 on CPU/GPU/HETERO, FP64 on CPU).
//   2. Batched discrete-time Kalman Filter and Rauch-Tung-Striebel (RTS)
//      Smoother with optional Joseph-form covariance stabilization (FP32 on
//      CPU/GPU/HETERO, FP64 on CPU).
//   3. Single- and multi-RHS Non-Negative Least Squares via Dual-SME2 Gram
//      SYRK + parallel Block Principal Pivoting and Nesterov FISTA with
//      adaptive gradient restart (FP32 on CPU/GPU/HETERO, FP64 on CPU).
//   4. Box-constrained L-BFGS-B over built-in fused regression and benchmark
//      objectives (Logistic, Huber, Ridge, Softplus, Quadratic, Rosenbrock)
//      with generalized Cauchy point, active-set two-loop recursion, and
//      projected Armijo backtracking line search.
//
// All FP32 Metal GPU paths compile and execute under strict MTLMathModeSafe.

#define BM_OPT_MAX_THREADS 16u
#define BM_OPT_QP_MAX_DIM 4096u
#define BM_OPT_KALMAN_MAX_STATE 64u
#define BM_OPT_KALMAN_MAX_MEAS 32u
#define BM_OPT_KALMAN_MAX_CTRL 32u
#define BM_OPT_LBFGSB_MAX_HISTORY 32u

typedef enum bm_opt_mode {
    BM_OPT_AUTO = 0,
    BM_OPT_GPU = 1,
    BM_OPT_CPU = 2,
    BM_OPT_HETERO = 3
} bm_opt_mode;

typedef enum bm_opt_nnls_algo {
    BM_OPT_NNLS_AUTO = 0,
    BM_OPT_NNLS_FISTA = 1,
    BM_OPT_NNLS_BPP = 2
} bm_opt_nnls_algo;

typedef enum bm_opt_objective {
    BM_OPT_OBJ_LOGISTIC = 0,
    BM_OPT_OBJ_HUBER = 1,
    BM_OPT_OBJ_RIDGE = 2,
    BM_OPT_OBJ_SOFTPLUS = 3,
    BM_OPT_OBJ_QUADRATIC = 4,
    BM_OPT_OBJ_ROSENBROCK = 5
} bm_opt_objective;

// ---------------------------------------------------------------------------
// 1. Batched & Large Convex Quadratic Programming via ADMM
// ---------------------------------------------------------------------------
// For each b in [0, batch), solves:
//   min_{x in R^n}  0.5 * x^T P_b x + q_b^T x
//   subject to      l_b <= A_b x <= u_b   (when m > 0)
//                   lb_b <= x <= ub_b     (when lb or ub is non-NULL)
//
// Layouts (row-major):
//   P:  [batch, n, n] when shared_pa == 0, or [n, n] when shared_pa != 0
//   q:  [batch, n]
//   A:  [batch, m, n] when shared_pa == 0, or [m, n] when shared_pa != 0
//   l, u: [batch, m]  (may contain +/-INFINITY; NULL when m == 0)
//   lb, ub: optional [batch, n] box bounds (NULL side is unbounded)
//   x_out: [batch, n] primal solution
//   y_out: optional [batch, m] dual multipliers for l <= A x <= u
//          (y_i > 0 at upper bound u_i, y_i < 0 at lower bound l_i)

typedef struct bm_opt_qp_desc {
    uint32_t batch;          // >= 1
    uint32_t n;              // variable dimension in [1, BM_OPT_QP_MAX_DIM]
    uint32_t m;              // linear constraint count >= 0
    uint32_t shared_pa;      // 0: per-batch P, A; 1: shared P, A across batch
    uint32_t max_iters;      // 0 selects default 250
    uint32_t check_interval; // 0 selects default 25
    uint32_t adaptive_rho;   // 0: fixed rho; 1: adaptive penalty rescaling
    double rho;              // ADMM penalty > 0 (0.0 selects auto)
    double sigma;            // proximal regularization > 0 (0.0 selects 1e-6)
    double alpha;            // over-relaxation in (0, 2) (0.0 selects 1.6)
    double eps_abs;          // absolute KKT tolerance >= 0 (0.0 selects 1e-4)
    double eps_rel;          // relative KKT tolerance >= 0 (0.0 selects 1e-4)
} bm_opt_qp_desc;

typedef struct bm_opt_qp_info {
    uint32_t max_iters_used;
    uint32_t converged_count;
    double max_primal_res;
    double max_dual_res;
} bm_opt_qp_info;

bm_status bm_opt_qp_desc_check(const bm_opt_qp_desc *desc);

// ---------------------------------------------------------------------------
// 2. Batched Discrete-Time Kalman Filter & RTS Smoother
// ---------------------------------------------------------------------------
// For each trajectory b in [0, batch) and step t = 0 .. steps - 1:
//   Predict:
//     x_{t|t-1} = F x_{t-1|t-1} + G u_t      (x_{-1|-1} = x0, G u_t if p > 0)
//     P_{t|t-1} = F P_{t-1|t-1} F^T + Q      (P_{-1|-1} = P0)
//   Update:
//     nu_t      = y_t - H x_{t|t-1}
//     S_t       = H P_{t|t-1} H^T + R        (SPD m x m, factored via L_S)
//     K_t       = P_{t|t-1} H^T S_t^{-1}
//     x_{t|t}   = x_{t|t-1} + K_t nu_t
//     P_{t|t}   = Joseph: (I - K_t H) P_{t|t-1} (I - K_t H)^T + K_t R K_t^T
//                 Standard: symmetrized (I - K_t H) P_{t|t-1}
//     loglik   += -0.5 * (m * ln(2*pi) + 2 * sum ln(diag(L_S)) + ||L_S^{-1} nu_t||^2)
//
// RTS Smoother runs the forward filter then sweeps backward t = T-2 .. 0:
//     C_t       = P_{t|t} F^T P_{t+1|t}^{-1}
//     x_{t|T}   = x_{t|t} + C_t (x_{t+1|T} - x_{t+1|t})
//     P_{t|T}   = P_{t|t} + C_t (P_{t+1|T} - P_{t+1|t}) C_t^T
//
// Layouts (row-major):
//   F: [B, n, n] (or [n, n] if shared_model != 0)
//   G: [B, n, p] (or [n, p] if shared_model != 0); NULL when ctrl_dim == 0
//   H: [B, m, n] (or [m, n] if shared_model != 0)
//   Q: [B, n, n] (or [n, n] if shared_model != 0)
//   R: [B, m, m] (or [m, m] if shared_model != 0)
//   x0: [B, n], P0: [B, n, n]
//   Y: [B, T, m], U: [B, T, p] (NULL when ctrl_dim == 0)
//   x_out: [B, T, n] (filtered x_{t|t} or smoothed x_{t|T})
//   P_out: optional; [B, T, n, n] if store_all_P != 0, else [B, n, n]
//          (final P_{T-1|T-1} for filter, initial P_{0|T} for smoother)
//   loglik_out: optional [B] total trajectory log-likelihood

typedef struct bm_opt_kalman_desc {
    uint32_t batch;        // >= 1
    uint32_t steps;        // T >= 1
    uint32_t state_dim;    // n in [1, BM_OPT_KALMAN_MAX_STATE]
    uint32_t meas_dim;     // m in [1, BM_OPT_KALMAN_MAX_MEAS]
    uint32_t ctrl_dim;     // p in [0, BM_OPT_KALMAN_MAX_CTRL]
    uint32_t shared_model; // 0: per-batch F,G,H,Q,R; 1: shared across batch
    uint32_t joseph_form;  // 0: standard symmetrized; 1: Joseph stabilized
    uint32_t store_all_P;  // 0: single [B, n, n]; 1: full [B, T, n, n]
} bm_opt_kalman_desc;

bm_status bm_opt_kalman_desc_check(const bm_opt_kalman_desc *desc);

// ---------------------------------------------------------------------------
// 3. Multi-RHS Non-Negative Least Squares (NNLS)
// ---------------------------------------------------------------------------
// Solves min_{X >= 0} 0.5 * ||A X - B||_F^2 where:
//   A:     [m, n]     row-major design matrix
//   B:     [m, k_rhs] row-major right-hand sides
//   X_out: [n, k_rhs] row-major non-negative solution

typedef struct bm_opt_nnls_desc {
    uint32_t m;         // rows of A and B >= 1
    uint32_t n;         // cols of A / rows of X >= 1
    uint32_t k_rhs;     // right-hand sides >= 1
    uint32_t max_iters; // 0 selects default
    bm_opt_nnls_algo algo;
    double tol; // KKT optimality tolerance >= 0 (0.0 selects default)
} bm_opt_nnls_desc;

typedef struct bm_opt_nnls_info {
    uint32_t max_iters_used;
    uint32_t converged_rhs;
    double max_kkt_res;
} bm_opt_nnls_info;

bm_status bm_opt_nnls_desc_check(const bm_opt_nnls_desc *desc);

// ---------------------------------------------------------------------------
// 4. Box-Constrained L-BFGS-B
// ---------------------------------------------------------------------------
// Minimizes f(x) over lb <= x <= ub for built-in fused objectives:
//   LOGISTIC:   (1/N) sum ln(1 + exp(-y_i (X_i . x))) + 0.5 * l2 * ||x||^2
//               with y_i in {-1, +1}
//   HUBER:      (1/N) sum h_delta(X_i . x - y_i) + 0.5 * l2 * ||x||^2
//   RIDGE:      (1/(2N)) ||X x - y||^2 + 0.5 * l2 * ||x||^2
//   SOFTPLUS:   (1/N) sum (1/delta) ln(1 + exp(delta*(1 - y_i*(X_i.x))))
//               + 0.5 * l2 * ||x||^2
//   QUADRATIC:  0.5 * x^T X x + y^T x + 0.5 * l2 * ||x||^2
//               with X [D, D] symmetric SPD and y [D]
//   ROSENBROCK: sum_{j=0}^{D-2} (100*(x_{j+1} - x_j^2)^2 + (1 - x_j)^2)
//               (X and y unused / may be NULL; requires dim >= 2)
//
// lb and ub are optional [dim] vectors (NULL side is unbounded).
// x_init is optional [dim] (NULL starts at projected zero; exact x_init ==
// x_out aliasing is supported, partial overlap returns BM_ERR_ARG).

typedef struct bm_opt_lbfgsb_desc {
    bm_opt_objective objective;
    uint32_t n_samples; // N (>= 1 for data objectives; == dim for QUADRATIC)
    uint32_t dim;       // D (>= 1; >= 2 for ROSENBROCK)
    uint32_t history;   // L-BFGS pairs m in [1, 32] (0 selects default 10)
    uint32_t max_iters; // 0 selects default 100
    double l2_reg;      // >= 0.0
    double delta;       // Huber delta / Softplus beta (> 0, 0.0 selects 1.0)
    double gtol;        // projected gradient inf-norm tol (0.0 selects default)
    double ftol;        // relative objective change tol >= 0.0 (0.0 disables)
} bm_opt_lbfgsb_desc;

typedef struct bm_opt_lbfgsb_info {
    uint32_t iters_used;
    uint32_t evals_used;
    uint32_t converged;
    double final_obj;
    double proj_grad_inf;
} bm_opt_lbfgsb_info;

// GPU summary buffer layout for bm_gpu_opt_lbfgsb_encode (4 floats = 16 B):
//   [0]=final_obj, [1]=proj_grad_inf, [2]=(float)iters_used, [3]=(float)converged.
#define BM_OPT_LBFGSB_SUMMARY_FLOATS 4u

bm_status bm_opt_lbfgsb_desc_check(const bm_opt_lbfgsb_desc *desc);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core ARM64 NEON & Dual-SME2)
// threads == 0 selects automatic sizing; threads > BM_OPT_MAX_THREADS returns
// BM_ERR_RANGE. Safe for concurrent callers.
// ---------------------------------------------------------------------------

bm_status bm_cpu_opt_qp_admm(const bm_opt_qp_desc *desc, const float *P,
                             const float *q, const float *A, const float *l,
                             const float *u, const float *lb, const float *ub,
                             float *x_out, float *y_out,
                             bm_opt_qp_info *info_out, uint32_t threads);

bm_status bm_cpu_opt_qp_admm_f64(const bm_opt_qp_desc *desc, const double *P,
                                 const double *q, const double *A,
                                 const double *l, const double *u,
                                 const double *lb, const double *ub,
                                 double *x_out, double *y_out,
                                 bm_opt_qp_info *info_out, uint32_t threads);

bm_status bm_cpu_opt_kalman_filter(const bm_opt_kalman_desc *desc,
                                   const float *F, const float *G,
                                   const float *H, const float *Q,
                                   const float *R, const float *x0,
                                   const float *P0, const float *Y,
                                   const float *U, float *x_filt, float *P_out,
                                   float *loglik_out, uint32_t threads);

bm_status bm_cpu_opt_kalman_filter_f64(const bm_opt_kalman_desc *desc,
                                       const double *F, const double *G,
                                       const double *H, const double *Q,
                                       const double *R, const double *x0,
                                       const double *P0, const double *Y,
                                       const double *U, double *x_filt,
                                       double *P_out, double *loglik_out,
                                       uint32_t threads);

bm_status bm_cpu_opt_kalman_smooth(const bm_opt_kalman_desc *desc,
                                   const float *F, const float *G,
                                   const float *H, const float *Q,
                                   const float *R, const float *x0,
                                   const float *P0, const float *Y,
                                   const float *U, float *x_smooth,
                                   float *P_out, float *loglik_out,
                                   uint32_t threads);

bm_status bm_cpu_opt_kalman_smooth_f64(const bm_opt_kalman_desc *desc,
                                       const double *F, const double *G,
                                       const double *H, const double *Q,
                                       const double *R, const double *x0,
                                       const double *P0, const double *Y,
                                       const double *U, double *x_smooth,
                                       double *P_out, double *loglik_out,
                                       uint32_t threads);

bm_status bm_cpu_opt_nnls(const bm_opt_nnls_desc *desc, const float *A,
                          const float *B, float *X_out,
                          bm_opt_nnls_info *info_out, uint32_t threads);

bm_status bm_cpu_opt_nnls_f64(const bm_opt_nnls_desc *desc, const double *A,
                              const double *B, double *X_out,
                              bm_opt_nnls_info *info_out, uint32_t threads);

bm_status bm_cpu_opt_lbfgsb(const bm_opt_lbfgsb_desc *desc, const float *X,
                            const float *y, const float *lb, const float *ub,
                            const float *x_init, float *x_out,
                            bm_opt_lbfgsb_info *info_out, uint32_t threads);

bm_status bm_cpu_opt_lbfgsb_f64(const bm_opt_lbfgsb_desc *desc, const double *X,
                                const double *y, const double *lb,
                                const double *ub, const double *x_init,
                                double *x_out, bm_opt_lbfgsb_info *info_out,
                                uint32_t threads);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core CPU) Optimization Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_opt bm_gpu_opt;

// Creates a thread-safe Metal GPU and whole-machine optimization engine.
// Either or both of device and queue may be NULL; passing both requires
// queue.device == device (else BM_ERR_ARG). Shaders compile at runtime under
// MTLMathModeSafe into a per-device cached MTLLibrary.
bm_status bm_gpu_opt_create(void *device, void *queue, bm_opt_mode mode,
                            bm_gpu_opt **out, char *message,
                            size_t message_size);

// Releases all Metal resources and scratch pools owned by eng. Accepts NULL.
void bm_gpu_opt_free(bm_gpu_opt *eng);

// Configures the GPU work fraction for BM_OPT_HETERO: gpu_frac in
// (0.0f, 1.0f) pins the split ratio, gpu_frac == 0.0f restores automatic
// adaptive balancing, and any non-finite or out-of-range value returns
// BM_ERR_ARG.
bm_status bm_gpu_opt_set_split(bm_gpu_opt *eng, float gpu_frac);

// Composable single-command-buffer GPU encoders (zero host waits). Accept
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets. Recycle temporary scratch via a per-slot MTLSharedEvent pool.
bm_status bm_gpu_opt_qp_admm_encode(
    bm_gpu_opt *eng, void *command_buffer, const bm_opt_qp_desc *desc,
    void *P_buf, size_t P_off, void *q_buf, size_t q_off, void *A_buf,
    size_t A_off, void *l_buf, size_t l_off, void *u_buf, size_t u_off,
    void *lb_buf, size_t lb_off, void *ub_buf, size_t ub_off, void *x_buf,
    size_t x_off, void *y_buf, size_t y_off);

bm_status bm_gpu_opt_kalman_filter_encode(
    bm_gpu_opt *eng, void *command_buffer, const bm_opt_kalman_desc *desc,
    void *F_buf, size_t F_off, void *G_buf, size_t G_off, void *H_buf,
    size_t H_off, void *Q_buf, size_t Q_off, void *R_buf, size_t R_off,
    void *x0_buf, size_t x0_off, void *P0_buf, size_t P0_off, void *Y_buf,
    size_t Y_off, void *U_buf, size_t U_off, void *x_filt_buf,
    size_t x_filt_off, void *P_out_buf, size_t P_out_off, void *loglik_buf,
    size_t loglik_off);

bm_status bm_gpu_opt_kalman_smooth_encode(
    bm_gpu_opt *eng, void *command_buffer, const bm_opt_kalman_desc *desc,
    void *F_buf, size_t F_off, void *G_buf, size_t G_off, void *H_buf,
    size_t H_off, void *Q_buf, size_t Q_off, void *R_buf, size_t R_off,
    void *x0_buf, size_t x0_off, void *P0_buf, size_t P0_off, void *Y_buf,
    size_t Y_off, void *U_buf, size_t U_off, void *x_smooth_buf,
    size_t x_smooth_off, void *P_out_buf, size_t P_out_off, void *loglik_buf,
    size_t loglik_off);

bm_status bm_gpu_opt_nnls_encode(bm_gpu_opt *eng, void *command_buffer,
                                 const bm_opt_nnls_desc *desc, void *A_buf,
                                 size_t A_off, void *B_buf, size_t B_off,
                                 void *X_buf, size_t X_off);

bm_status bm_gpu_opt_lbfgsb_encode(
    bm_gpu_opt *eng, void *command_buffer, const bm_opt_lbfgsb_desc *desc,
    void *X_buf, size_t X_off, void *y_buf, size_t y_off, void *lb_buf,
    size_t lb_off, void *ub_buf, size_t ub_off, void *x_init_buf,
    size_t x_init_off, void *x_out_buf, size_t x_out_off, void *summary_buf,
    size_t summary_off);

// Blocking execution APIs honoring the mode chosen at bm_gpu_opt_create.
// Strictly reject MTLStorageModePrivate buffers (BM_ERR_ARG) on every active
// buffer slot when mode is BM_OPT_CPU or BM_OPT_HETERO; BM_OPT_AUTO routes
// private buffers to GPU. Safe for concurrent callers sharing eng.
// When gpu_ns_out is non-NULL and GPU execution occurred, writes pure GPU
// timestamp duration in nanoseconds (0.0 on pure CPU runs).
bm_status bm_gpu_opt_qp_admm(bm_gpu_opt *eng, const bm_opt_qp_desc *desc,
                             void *P_buf, void *q_buf, void *A_buf, void *l_buf,
                             void *u_buf, void *lb_buf, void *ub_buf,
                             void *x_buf, void *y_buf, bm_opt_qp_info *info_out,
                             double *gpu_ns_out);

bm_status bm_gpu_opt_kalman_filter(bm_gpu_opt *eng,
                                   const bm_opt_kalman_desc *desc, void *F_buf,
                                   void *G_buf, void *H_buf, void *Q_buf,
                                   void *R_buf, void *x0_buf, void *P0_buf,
                                   void *Y_buf, void *U_buf, void *x_filt_buf,
                                   void *P_out_buf, void *loglik_buf,
                                   double *gpu_ns_out);

bm_status bm_gpu_opt_kalman_smooth(bm_gpu_opt *eng,
                                   const bm_opt_kalman_desc *desc, void *F_buf,
                                   void *G_buf, void *H_buf, void *Q_buf,
                                   void *R_buf, void *x0_buf, void *P0_buf,
                                   void *Y_buf, void *U_buf, void *x_smooth_buf,
                                   void *P_out_buf, void *loglik_buf,
                                   double *gpu_ns_out);

bm_status bm_gpu_opt_nnls(bm_gpu_opt *eng, const bm_opt_nnls_desc *desc,
                          void *A_buf, void *B_buf, void *X_buf,
                          bm_opt_nnls_info *info_out, double *gpu_ns_out);

bm_status bm_gpu_opt_lbfgsb(bm_gpu_opt *eng, const bm_opt_lbfgsb_desc *desc,
                            void *X_buf, void *y_buf, void *lb_buf,
                            void *ub_buf, void *x_init_buf, void *x_out_buf,
                            bm_opt_lbfgsb_info *info_out, double *gpu_ns_out);

#ifdef __cplusplus
}
#endif

#endif
