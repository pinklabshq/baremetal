// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_LP_H
#define BAREMETAL_LP_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal large-scale sparse linear, convex quadratic, and
// second-order cone optimization engine across 10-core normal-mode ARM64 NEON
// CPU, runtime-compiled Metal GPU (MTLMathModeSafe), and zero-copy unified-
// memory concurrent GPU + CPU execution (zero Apple compute framework
// dependencies):
//
//   1. Modified Ruiz + Pock-Chambolle sparse matrix equilibration
//      (bm_{cpu,gpu}_lp_equilibrate_f32 + _encode):
//      Computes iterative L_inf Ruiz row and column scaling (D_r, D_c)
//      followed by optional L_1 Pock-Chambolle scaling on sparse CSR matrices
//      A in R^{m x n}, outputting strictly positive diagonals D_r, D_c and
//      A_tilde = D_r * A * D_c inside one MTLCommandBuffer.
//   2. Restarted adaptive Primal-Dual Hybrid Gradient (PDLP) LP solver
//      (bm_{cpu,gpu}_lp_pdlp_f32 + _encode):
//      Solves batched or single large-scale sparse linear programs
//        min  c^T x   s.t.  l_c <= A x <= u_c,   l_x <= x <= u_x
//      inside one MTLCommandBuffer with fused SpMV primal/dual steps,
//      adaptive step sizes, average-iterate KKT restarts, adaptive primal
//      weight updates, 48-bit Knuth TwoSum reductions, Farkas primal/dual
//      infeasibility certificates, and indirect-dispatch early exit.
//   3. Matrix-free sparse convex Quadratic Programming ADMM solver
//      (bm_{cpu,gpu}_lp_qp_admm_f32 + _encode):
//      Solves batched or single large-scale sparse convex QPs
//        min  0.5 * x^T P x + q^T x   s.t.  l <= A x <= u
//      (P >= 0 sparse symmetric full-CSR) inside one MTLCommandBuffer using
//      OSQP-style over-relaxed ADMM with warm-started Jacobi-preconditioned
//      inner Conjugate Gradient (zero dense fill-in), adaptive rho rescaling,
//      and indirect-dispatch KKT early exit.
//   4. Batched Euclidean product-cone projection
//      (bm_{cpu,gpu}_lp_cone_project_f32 + _encode):
//      Projects z onto Cartesian products of Zero ({0}), Non-negative Orthant
//      (R_+^d), Box ([l, u]^d), Second-Order / Lorentz cones (Q_d), Rotated
//      Second-Order cones (Q_d^r), and Free cones (R^d) with overflow-proof
//      norms and exact orthogonal Q_d^r <-> Q_d isometry.
//   5. Matrix-free sparse Second-Order Cone Programming solver
//      (bm_{cpu,gpu}_lp_socp_f32 + _encode):
//      Solves conic standard-form SOCPs
//        min  c^T x   s.t.  A x + s = b,   s in K
//      inside one MTLCommandBuffer using restarted adaptive PDHG splitting,
//      exact Moreau slack recovery, Farkas infeasibility certificates, and
//      indirect-dispatch KKT early exit.
//
// Alignment and composability conventions:
//   - Every _encode buffer offset must be 4-byte aligned (off = 4 works on
//     every slot). _encode APIs accept both MTLStorageModePrivate and Shared
//     buffers and take an optional 16-byte summary buffer (4 floats) whose
//     element [3] encodes 0.0f = BM_OK, 1.0f = BM_ERR_NONFINITE,
//     2.0f = BM_ERR_RANGE (non-finite strictly outranks range).
//   - In LP/QP/BOX bounds, -INFINITY in a lower bound and +INFINITY in an
//     upper bound represent unbounded sides (NULL bound pointers likewise
//     denote unbounded sides). NaN in any input returns BM_ERR_NONFINITE;
//     +INFINITY in a lower bound, -INFINITY in an upper bound, or l > u
//     returns BM_ERR_RANGE.

#define BM_LP_MAX_THREADS 16u
#define BM_LP_MAX_DIM (1u << 24)
#define BM_LP_MAX_NNZ (1u << 26)
#define BM_LP_MAX_BATCH 4096u
#define BM_LP_MAX_ITERS 65536u
#define BM_LP_MAX_RUIZ_ITERS 64u
#define BM_LP_MAX_CG_ITERS 256u
#define BM_LP_SUMMARY_FLOATS 4u

typedef enum bm_lp_mode {
    BM_LP_AUTO = 0,
    BM_LP_GPU = 1,
    BM_LP_CPU = 2,
    BM_LP_HETERO = 3
} bm_lp_mode;

typedef enum bm_lp_solve_status {
    BM_LP_STATUS_OPTIMAL = 0,
    BM_LP_STATUS_MAX_ITERS = 1,
    BM_LP_STATUS_PRIMAL_INFEASIBLE = 2,
    BM_LP_STATUS_DUAL_INFEASIBLE = 3,
    BM_LP_STATUS_NUMERICAL = 4
} bm_lp_solve_status;

typedef enum bm_lp_cone_type {
    BM_LP_CONE_ZERO = 0,
    BM_LP_CONE_NONNEG = 1,
    BM_LP_CONE_BOX = 2,
    BM_LP_CONE_SOC = 3,
    BM_LP_CONE_RSOC = 4,
    BM_LP_CONE_FREE = 5
} bm_lp_cone_type;

// Operation flags (unknown bits return BM_ERR_ARG).
enum {
    // Equilibration: allow ruiz_iters == 0 to run zero Ruiz passes instead of
    // selecting the default of 10 passes.
    BM_LP_EQUIL_ZERO_RUIZ = 1u << 0,

    // PDLP: run all max_iters without early KKT/infeasibility exit.
    BM_LP_PDLP_FIXED_ITERS = 1u << 0,
    // PDLP: disable average-iterate KKT restarts and primal weight updates.
    BM_LP_PDLP_NO_RESTART = 1u << 1,
    // PDLP: disable adaptive step-size updates (keep fixed initial step).
    BM_LP_PDLP_NO_ADAPT_STEP = 1u << 2,
    // PDLP: disable primal/dual infeasibility certificate checks.
    BM_LP_PDLP_NO_INFEAS_CHECK = 1u << 3,

    // ADMM-QP: run all max_iters without early KKT exit.
    BM_LP_QP_FIXED_ITERS = 1u << 0,
    // ADMM-QP: disable adaptive rho rescaling.
    BM_LP_QP_NO_ADAPT_RHO = 1u << 1,

    // SOCP: run all max_iters without early KKT/infeasibility exit.
    BM_LP_SOCP_FIXED_ITERS = 1u << 0,
    // SOCP: disable average-iterate KKT restarts and primal weight updates.
    BM_LP_SOCP_NO_RESTART = 1u << 1,
    // SOCP: disable adaptive step-size updates.
    BM_LP_SOCP_NO_ADAPT_STEP = 1u << 2,
    // SOCP: disable primal/dual infeasibility certificate checks.
    BM_LP_SOCP_NO_INFEAS_CHECK = 1u << 3
};

// Per-call CPU threading controls. Passing NULL selects defaults
// (threads = 0 = all performance cores, flags = 0).
typedef struct bm_lp_params {
    uint32_t threads;
    uint32_t flags;
} bm_lp_params;

// ---------------------------------------------------------------------------
// 1. Modified Ruiz + Pock-Chambolle Sparse Matrix Equilibration
// ---------------------------------------------------------------------------
typedef struct bm_lp_equilibrate_desc {
    uint32_t m;              // rows >= 1
    uint32_t n;              // cols >= 1
    uint32_t nnz;            // non-zeros >= 0
    uint32_t ruiz_iters;     // 0 -> default 10 (unless BM_LP_EQUIL_ZERO_RUIZ)
    uint32_t pock_chambolle; // 0: off, 1: append one L_1 Pock-Chambolle pass
    uint32_t flags;
    float min_norm;          // 0.0f -> default 1e-6f
    float max_scale;         // 0.0f -> default 1e8f (clamps D_r, D_c)
} bm_lp_equilibrate_desc;

// ---------------------------------------------------------------------------
// 2. Restarted Adaptive PDLP Sparse Linear Programming Solver
// ---------------------------------------------------------------------------
// Solves n_batch >= 1 LPs sharing sparse constraint matrix A (m x n):
//   min  c_b^T x_b   s.t.  l_{c,b} <= A x_b <= u_{c,b},  l_{x,b} <= x_b <= u_{x,b}
typedef struct bm_lp_pdlp_desc {
    uint32_t m;              // constraint rows >= 1
    uint32_t n;              // primal variables >= 1
    uint32_t nnz;            // non-zeros of A >= 0
    uint32_t n_batch;        // scenario count >= 1
    uint32_t max_iters;      // 0 -> default 500
    uint32_t check_interval; // 0 -> default 32
    uint32_t flags;
    float tol_primal;        // 0.0f -> default 1e-4f
    float tol_dual;          // 0.0f -> default 1e-4f
    float tol_gap;           // 0.0f -> default 1e-4f
    float init_step;         // 0.0f -> auto (0.9 / ||A||_2 estimate)
    float init_weight;       // 0.0f -> auto primal weight omega
} bm_lp_pdlp_desc;

// ---------------------------------------------------------------------------
// 3. Matrix-Free Sparse Convex Quadratic Programming ADMM Solver
// ---------------------------------------------------------------------------
// Solves n_batch >= 1 QPs sharing sparse symmetric full-CSR P (n x n, P >= 0)
// and sparse CSR A (m x n, m >= 0):
//   min  0.5 * x_b^T P x_b + q_b^T x_b   s.t.  l_b <= A x_b <= u_b
typedef struct bm_lp_qp_desc {
    uint32_t m;              // constraint rows >= 0
    uint32_t n;              // primal variables >= 1
    uint32_t p_nnz;          // non-zeros of P >= 0
    uint32_t a_nnz;          // non-zeros of A (must be 0 when m == 0)
    uint32_t n_batch;        // scenario count >= 1
    uint32_t max_iters;      // 0 -> default 200
    uint32_t cg_max_iters;   // 0 -> default 20
    uint32_t check_interval; // 0 -> default 20
    uint32_t flags;
    float rho;               // 0.0f -> default 0.1f
    float sigma;             // 0.0f -> default 1e-6f
    float alpha;             // 0.0f -> default 1.6f (must be in (0, 2))
    float eps_abs;           // 0.0f -> default 1e-4f
    float eps_rel;           // 0.0f -> default 1e-4f
    float cg_tol;            // 0.0f -> adaptive inner CG tolerance
} bm_lp_qp_desc;

// ---------------------------------------------------------------------------
// 4. Batched Product-Cone Euclidean Projection
// ---------------------------------------------------------------------------
// Projects z in R^n onto K = K_0 x ... x K_{n_cones - 1}.
// When uniform_dim > 0, all n_cones blocks share uniform_type and uniform_dim
// (n == n_cones * uniform_dim) and cone_types/cone_offsets must be NULL.
// When uniform_dim == 0, cone_types[n_cones] and cone_offsets[n_cones + 1]
// define each block (cone_offsets[0] == 0, strictly increasing, last == n).
typedef struct bm_lp_cone_desc {
    uint32_t n;
    uint32_t n_cones;
    uint32_t uniform_dim;
    bm_lp_cone_type uniform_type;
    uint32_t flags;
} bm_lp_cone_desc;

// ---------------------------------------------------------------------------
// 5. Matrix-Free Sparse Second-Order Cone Programming Solver
// ---------------------------------------------------------------------------
// Solves min c^T x  s.t.  A x + s = b,  s in K, where K is a product of
// ZERO, FREE, NONNEG, SOC, and RSOC cones partitioning [0, m).
typedef struct bm_lp_socp_desc {
    uint32_t m;              // conic constraint rows >= 1
    uint32_t n;              // primal variables >= 1
    uint32_t nnz;            // non-zeros of A >= 0
    uint32_t n_cones;        // number of cone blocks >= 1
    uint32_t max_iters;      // 0 -> default 500
    uint32_t check_interval; // 0 -> default 32
    uint32_t flags;
    float tol_primal;        // 0.0f -> default 1e-4f
    float tol_dual;          // 0.0f -> default 1e-4f
    float tol_gap;           // 0.0f -> default 1e-4f
    float init_step;         // 0.0f -> auto (0.9 / ||A||_2 estimate)
    float init_weight;       // 0.0f -> auto primal weight omega
} bm_lp_socp_desc;

// ---------------------------------------------------------------------------
// Optional diagnostics (pass NULL in hot GPU loops: non-NULL info waits on
// command-buffer timestamps instead of using the fast shared-event spin wait)
// ---------------------------------------------------------------------------

typedef struct bm_lp_equilibrate_info {
    double init_row_ratio;
    double final_row_ratio;
    double final_col_ratio;
    double min_dr;
    double max_dr;
    double min_dc;
    double max_dc;
    double gpu_ns;
} bm_lp_equilibrate_info;

typedef struct bm_lp_pdlp_info {
    bm_lp_solve_status status;
    uint32_t iterations;
    uint32_t converged_count;
    uint32_t restarts;
    double primal_obj;
    double dual_obj;
    double primal_res;
    double dual_res;
    double rel_gap;
    double gpu_ns;
} bm_lp_pdlp_info;

typedef struct bm_lp_qp_info {
    bm_lp_solve_status status;
    uint32_t iterations;
    uint32_t cg_iters_total;
    uint32_t converged_count;
    double objective;
    double primal_res;
    double dual_res;
    double comp_slack;
    double gpu_ns;
} bm_lp_qp_info;

typedef struct bm_lp_cone_info {
    double max_abs_out;
    double l2_out;
    double l2_diff;
    double gpu_ns;
} bm_lp_cone_info;

typedef struct bm_lp_socp_info {
    bm_lp_solve_status status;
    uint32_t iterations;
    uint32_t converged;
    uint32_t restarts;
    double primal_obj;
    double dual_obj;
    double primal_res;
    double dual_res;
    double rel_gap;
    double comp_slack;
    double gpu_ns;
} bm_lp_socp_info;

// ---------------------------------------------------------------------------
// Validators and Sparse CSR Transpose Helper
// ---------------------------------------------------------------------------

bm_status bm_lp_params_check(const bm_lp_params *params);
bm_status bm_lp_equilibrate_desc_check(const bm_lp_equilibrate_desc *desc);
bm_status bm_lp_pdlp_desc_check(const bm_lp_pdlp_desc *desc);
bm_status bm_lp_qp_desc_check(const bm_lp_qp_desc *desc);
bm_status bm_lp_cone_desc_check(const bm_lp_cone_desc *desc);
bm_status bm_lp_socp_desc_check(const bm_lp_socp_desc *desc);

// Computes the exact CSR representation of A^T (i.e. CSC of A) in O(m+n+nnz).
// Validates CSR structure and value finiteness (BM_ERR_NONFINITE > BM_ERR_RANGE)
// and rejects overlapping output buffers with BM_ERR_ARG.
bm_status bm_lp_csr_transpose_f32(uint32_t m, uint32_t n, uint32_t nnz,
                                  const uint32_t *a_row_ptr,
                                  const uint32_t *a_col_idx, const float *a_val,
                                  uint32_t *at_row_ptr_out,
                                  uint32_t *at_col_idx_out, float *at_val_out);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint outputs. Inputs and outputs
// must not overlap.
// ---------------------------------------------------------------------------

bm_status bm_cpu_lp_equilibrate_f32(const bm_lp_equilibrate_desc *desc,
                                    const uint32_t *a_row_ptr,
                                    const uint32_t *a_col_idx,
                                    const float *a_val, float *dr_out,
                                    float *dc_out, float *a_scaled_out,
                                    const bm_lp_params *params,
                                    bm_lp_equilibrate_info *info);

bm_status bm_cpu_lp_pdlp_f32(const bm_lp_pdlp_desc *desc,
                             const uint32_t *a_row_ptr,
                             const uint32_t *a_col_idx, const float *a_val,
                             const uint32_t *at_row_ptr,
                             const uint32_t *at_col_idx, const float *at_val,
                             const float *c, const float *l_c, const float *u_c,
                             const float *l_x, const float *u_x, float *x_io,
                             float *y_io, const bm_lp_params *params,
                             bm_lp_pdlp_info *info);

bm_status bm_cpu_lp_qp_admm_f32(const bm_lp_qp_desc *desc,
                                const uint32_t *p_row_ptr,
                                const uint32_t *p_col_idx, const float *p_val,
                                const uint32_t *a_row_ptr,
                                const uint32_t *a_col_idx, const float *a_val,
                                const uint32_t *at_row_ptr,
                                const uint32_t *at_col_idx, const float *at_val,
                                const float *q, const float *l, const float *u,
                                float *x_io, float *z_io, float *y_io,
                                const bm_lp_params *params,
                                bm_lp_qp_info *info);

bm_status bm_cpu_lp_cone_project_f32(const bm_lp_cone_desc *desc,
                                     const uint32_t *cone_types,
                                     const uint32_t *cone_offsets,
                                     const float *z_in, const float *box_l,
                                     const float *box_u, float *x_out,
                                     const bm_lp_params *params,
                                     bm_lp_cone_info *info);

bm_status bm_cpu_lp_socp_f32(const bm_lp_socp_desc *desc,
                             const uint32_t *a_row_ptr,
                             const uint32_t *a_col_idx, const float *a_val,
                             const uint32_t *at_row_ptr,
                             const uint32_t *at_col_idx, const float *at_val,
                             const float *c, const float *b,
                             const uint32_t *cone_types,
                             const uint32_t *cone_offsets, float *x_io,
                             float *s_io, float *y_io,
                             const bm_lp_params *params,
                             bm_lp_socp_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Optimization Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_lp bm_gpu_lp;

// Creates a thread-safe Metal GPU / whole-machine optimization engine.
// device and queue may each be NULL; when both are supplied, queue.device
// must equal device. Shaders compile at runtime under MTLMathModeSafe into a
// per-device cached MTLLibrary.
bm_status bm_gpu_lp_create(void *device, void *queue, bm_lp_mode mode,
                           bm_gpu_lp **out, char *message, size_t message_size);

// Releases all Metal resources and scratch pools owned by ctx. Accepts NULL.
void bm_gpu_lp_free(bm_gpu_lp *ctx);

// Configures the GPU share for BM_LP_HETERO: gpu_frac in (0.0f, 1.0f) pins
// the split fraction, gpu_frac == 0.0f restores adaptive per-shape calibration,
// and any non-finite or out-of-range value returns BM_ERR_ARG.
bm_status bm_gpu_lp_set_split(bm_gpu_lp *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// offsets on every slot. Validate all bounds, overlaps, and threadgroup limits
// and acquire scratch before opening any compute encoder; recycle temporary
// scratch via a per-slot MTLSharedEvent pool with zero completion handlers.
//
// Exact documented output byte lengths (verified with 0xA5 guard canaries):
//   - equilibrate:  dr_out m * 4; dc_out n * 4; a_scaled_out (opt if nnz>0) nnz * 4
//   - pdlp:         x_io n_batch * n * 4; y_io (opt) n_batch * m * 4
//   - qp_admm:      x_io n_batch * n * 4; z_io (opt, m>0) n_batch * m * 4;
//                   y_io (opt, m>0) n_batch * m * 4
//   - cone_project: x_out n * 4
//   - socp:         x_io n * 4; s_io (opt) m * 4; y_io (opt) m * 4
//   - summary (opt, every op): 16 bytes (4 floats; [3] = 0 OK, 1 NF, 2 RANGE)

bm_status bm_gpu_lp_equilibrate_f32_encode(
    bm_gpu_lp *ctx, void *cb, const bm_lp_equilibrate_desc *desc,
    void *a_row_ptr_buf, size_t a_row_ptr_off, void *a_col_idx_buf,
    size_t a_col_idx_off, void *a_val_buf, size_t a_val_off, void *dr_out_buf,
    size_t dr_out_off, void *dc_out_buf, size_t dc_out_off,
    void *a_scaled_out_buf, size_t a_scaled_out_off, void *summary_buf,
    size_t summary_off, const bm_lp_params *params);

bm_status bm_gpu_lp_pdlp_f32_encode(
    bm_gpu_lp *ctx, void *cb, const bm_lp_pdlp_desc *desc, void *a_row_ptr_buf,
    size_t a_row_ptr_off, void *a_col_idx_buf, size_t a_col_idx_off,
    void *a_val_buf, size_t a_val_off, void *at_row_ptr_buf,
    size_t at_row_ptr_off, void *at_col_idx_buf, size_t at_col_idx_off,
    void *at_val_buf, size_t at_val_off, void *c_buf, size_t c_off,
    void *l_c_buf, size_t l_c_off, void *u_c_buf, size_t u_c_off, void *l_x_buf,
    size_t l_x_off, void *u_x_buf, size_t u_x_off, void *x_io_buf,
    size_t x_io_off, void *y_io_buf, size_t y_io_off, void *summary_buf,
    size_t summary_off, const bm_lp_params *params);

bm_status bm_gpu_lp_qp_admm_f32_encode(
    bm_gpu_lp *ctx, void *cb, const bm_lp_qp_desc *desc, void *p_row_ptr_buf,
    size_t p_row_ptr_off, void *p_col_idx_buf, size_t p_col_idx_off,
    void *p_val_buf, size_t p_val_off, void *a_row_ptr_buf,
    size_t a_row_ptr_off, void *a_col_idx_buf, size_t a_col_idx_off,
    void *a_val_buf, size_t a_val_off, void *at_row_ptr_buf,
    size_t at_row_ptr_off, void *at_col_idx_buf, size_t at_col_idx_off,
    void *at_val_buf, size_t at_val_off, void *q_buf, size_t q_off, void *l_buf,
    size_t l_off, void *u_buf, size_t u_off, void *x_io_buf, size_t x_io_off,
    void *z_io_buf, size_t z_io_off, void *y_io_buf, size_t y_io_off,
    void *summary_buf, size_t summary_off, const bm_lp_params *params);

bm_status bm_gpu_lp_cone_project_f32_encode(
    bm_gpu_lp *ctx, void *cb, const bm_lp_cone_desc *desc, void *cone_types_buf,
    size_t cone_types_off, void *cone_offsets_buf, size_t cone_offsets_off,
    void *z_in_buf, size_t z_in_off, void *box_l_buf, size_t box_l_off,
    void *box_u_buf, size_t box_u_off, void *x_out_buf, size_t x_out_off,
    void *summary_buf, size_t summary_off, const bm_lp_params *params);

bm_status bm_gpu_lp_socp_f32_encode(
    bm_gpu_lp *ctx, void *cb, const bm_lp_socp_desc *desc, void *a_row_ptr_buf,
    size_t a_row_ptr_off, void *a_col_idx_buf, size_t a_col_idx_off,
    void *a_val_buf, size_t a_val_off, void *at_row_ptr_buf,
    size_t at_row_ptr_off, void *at_col_idx_buf, size_t at_col_idx_off,
    void *at_val_buf, size_t at_val_off, void *c_buf, size_t c_off, void *b_buf,
    size_t b_off, void *cone_types_buf, size_t cone_types_off,
    void *cone_offsets_buf, size_t cone_offsets_off, void *x_io_buf,
    size_t x_io_off, void *s_io_buf, size_t s_io_off, void *y_io_buf,
    size_t y_io_off, void *summary_buf, size_t summary_off,
    const bm_lp_params *params);

// Synchronous operations honoring ctx's configured bm_lp_mode. Strictly
// reject MTLStorageModePrivate on every active buffer slot under BM_LP_CPU
// and BM_LP_HETERO with BM_ERR_ARG; accept MTLStorageModePrivate cleanly
// under BM_LP_GPU and BM_LP_AUTO at every problem size. Thread-safe for
// concurrent callers sharing ctx.

bm_status bm_gpu_lp_equilibrate_f32(bm_gpu_lp *ctx,
                                    const bm_lp_equilibrate_desc *desc,
                                    void *a_row_ptr_buf, void *a_col_idx_buf,
                                    void *a_val_buf, void *dr_out_buf,
                                    void *dc_out_buf, void *a_scaled_out_buf,
                                    const bm_lp_params *params,
                                    bm_lp_equilibrate_info *info);

bm_status bm_gpu_lp_pdlp_f32(bm_gpu_lp *ctx, const bm_lp_pdlp_desc *desc,
                             void *a_row_ptr_buf, void *a_col_idx_buf,
                             void *a_val_buf, void *at_row_ptr_buf,
                             void *at_col_idx_buf, void *at_val_buf,
                             void *c_buf, void *l_c_buf, void *u_c_buf,
                             void *l_x_buf, void *u_x_buf, void *x_io_buf,
                             void *y_io_buf, const bm_lp_params *params,
                             bm_lp_pdlp_info *info);

bm_status bm_gpu_lp_qp_admm_f32(bm_gpu_lp *ctx, const bm_lp_qp_desc *desc,
                                void *p_row_ptr_buf, void *p_col_idx_buf,
                                void *p_val_buf, void *a_row_ptr_buf,
                                void *a_col_idx_buf, void *a_val_buf,
                                void *at_row_ptr_buf, void *at_col_idx_buf,
                                void *at_val_buf, void *q_buf, void *l_buf,
                                void *u_buf, void *x_io_buf, void *z_io_buf,
                                void *y_io_buf, const bm_lp_params *params,
                                bm_lp_qp_info *info);

bm_status bm_gpu_lp_cone_project_f32(bm_gpu_lp *ctx,
                                     const bm_lp_cone_desc *desc,
                                     void *cone_types_buf,
                                     void *cone_offsets_buf, void *z_in_buf,
                                     void *box_l_buf, void *box_u_buf,
                                     void *x_out_buf,
                                     const bm_lp_params *params,
                                     bm_lp_cone_info *info);

bm_status bm_gpu_lp_socp_f32(bm_gpu_lp *ctx, const bm_lp_socp_desc *desc,
                             void *a_row_ptr_buf, void *a_col_idx_buf,
                             void *a_val_buf, void *at_row_ptr_buf,
                             void *at_col_idx_buf, void *at_val_buf,
                             void *c_buf, void *b_buf, void *cone_types_buf,
                             void *cone_offsets_buf, void *x_io_buf,
                             void *s_io_buf, void *y_io_buf,
                             const bm_lp_params *params,
                             bm_lp_socp_info *info);

#ifdef __cplusplus
}
#endif

#endif
