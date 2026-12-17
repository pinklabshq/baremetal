// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_SLAM_H
#define BAREMETAL_SLAM_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Visual-Inertial Odometry, Matrix-Free Schur-
// Complement Sparse Bundle Adjustment, and SE(3) Pose-Graph SLAM engine
// across 10-core normal-mode ARM64 NEON CPU, runtime-compiled Metal GPU
// (MTLMathModeSafe), and zero-copy unified-memory concurrent GPU + CPU
// execution (zero Apple compute framework dependencies):
//   1. Exact SO(3) / SE(3) Lie-group algebra (Rodrigues Exp/Log with
//      small-angle Taylor branches and pi-neighborhood extraction, right
//      Jacobians J_r and J_r^{-1}) and batched on-manifold Forster et al.
//      IMU preintegration (Delta_R, Delta_v, Delta_p, 9x9 symmetric
//      covariance propagation, and 5x3x3 bias Jacobians).
//   2. Batched Pinhole & Brown-Conrady radial-tangential reprojection
//      residuals, Huber / Cauchy IRLS robust weighting, and exact analytic
//      2x6 camera-pose & 2x3 landmark Jacobians in a single coalesced pass.
//   3. Single-command-buffer Matrix-Free Schur-Complement Levenberg-Marquardt
//      Sparse Bundle Adjustment solving (U_d - W V_d^{-1} W^T) delta_c = b_s
//      via Block-Jacobi Preconditioned Conjugate Gradient without ever
//      materializing the O(N_cams^2) dense reduced camera matrix.
//   4. Single-command-buffer batched SE(3) Pose-Graph Optimization (PGO) via
//      on-manifold Lie-algebra residuals e_ij = Log(Z_ij^{-1} T_i^{-1} T_j),
//      exact 6x6 right-Jacobian inverses J_r^{-1}(e_ij), matrix-free 6x6
//      Block-Jacobi PCG over the sparse graph Hessian, gauge-fixing anchor
//      poses, and on-manifold retraction T_i <- T_i * Exp(delta_xi_i).
//
// Mathematical & memory layout conventions:
//   - SO(3) rotation R:         9 floats row-major [R00..R22]
//   - SE(3) pose T = (R, t):   12 floats [R00..R22, tx, ty, tz]
//   - SE(3) tangent xi in R^6:  6 floats [phi_x, phi_y, phi_z, rho_x, rho_y,
//                               rho_z] (rotation first, translation second);
//                               Exp(xi) = (Exp(phi), J_l(phi) * rho)
//   - IMU gyro / accel:        [batch, n_samples, 3] row-major float32
//   - IMU cov_out:             [batch, 81] 9x9 symmetric row-major float32
//                              ordered [delta_phi(0..2), delta_v(3..5),
//                              delta_p(6..8)]
//   - IMU jac_out:             [batch, 45] 5 packed 3x3 row-major matrices:
//                              [0..8]=dR/dbg, [9..17]=dv/dbg, [18..26]=dv/dba,
//                              [27..35]=dp/dbg, [36..44]=dp/dba
//   - Reprojection pose pert:  left-perturbation T_cw' = Exp(delta_xi) * T_cw;
//                              point pert X_w' = X_w + delta_p
//   - PGO edge_info:           [n_edges, 21] upper-triangular packed symmetric
//                              6x6 information matrix Omega_ij (row r=0..5,
//                              col c=r..5); NULL selects identity I_6
//   - PGO pose retraction:     right-perturbation T_i <- T_i * Exp(delta_xi_i)

#define BM_SLAM_MAX_THREADS 16u
#define BM_SLAM_POSE_FLOATS 12u
#define BM_SLAM_IMU_COV_FLOATS 81u
#define BM_SLAM_IMU_JAC_FLOATS 45u
#define BM_SLAM_INFO_FLOATS 21u

// Exact documented summary buffer sizes (float32 counts) for composable
// single-command-buffer _encode APIs. Every summary places an unambiguous
// status code at summary_out[3]:
//   0.0f = OK
//   1.0f = non-finite input/intermediate (BM_ERR_NONFINITE)
//   2.0f = out-of-range / non-positive depth / breakdown (BM_ERR_RANGE)
#define BM_SLAM_IMU_SUMMARY_FLOATS 4u
#define BM_SLAM_REPROJ_SUMMARY_FLOATS 4u
#define BM_SLAM_BA_SUMMARY_FLOATS 8u
#define BM_SLAM_PGO_SUMMARY_FLOATS 8u

// Execution placement for bm_gpu_slam.
typedef enum bm_slam_mode {
    BM_SLAM_AUTO = 0,
    BM_SLAM_GPU = 1,
    BM_SLAM_CPU = 2,
    BM_SLAM_HETERO = 3
} bm_slam_mode;

// Robust loss function for reprojection residuals and pose-graph edges.
// Cost term is 0.5 * rho(s) where s = ||e||^2 (BA) or e^T Omega e (PGO), and
// IRLS weight is w = sqrt(rho'(s)).
typedef enum bm_slam_loss {
    BM_SLAM_LOSS_L2 = 0,
    BM_SLAM_LOSS_HUBER = 1,
    BM_SLAM_LOSS_CAUCHY = 2
} bm_slam_loss;

// Operation flags.
enum {
    // Execute exact max_lm_iters LM outer iterations in BA without early exit.
    BM_SLAM_BA_FIXED_ITERS = 1u << 0,
    // Execute exact max_lm_iters LM outer iterations in PGO without early exit.
    BM_SLAM_PGO_FIXED_ITERS = 1u << 1
};

// Per-call threading and flags controls. Passing NULL selects defaults
// (threads = 0 = all performance cores, flags = 0).
typedef struct bm_slam_params {
    uint32_t threads;
    uint32_t flags;
} bm_slam_params;

// Pinhole + Brown-Conrady radial-tangential camera intrinsics.
// fx > 0, fy > 0 required; all fields must be finite.
typedef struct bm_slam_intrinsics {
    float fx;
    float fy;
    float cx;
    float cy;
    float k1;
    float k2;
    float p1;
    float p2;
} bm_slam_intrinsics;

// ---------------------------------------------------------------------------
// 1. Batched On-Manifold Forster IMU Preintegration Descriptor
// ---------------------------------------------------------------------------
// Integrates `batch` keyframe intervals of `n_samples` IMU measurements each.
// When dt_arr == NULL, constant positive `dt` is used for every sample.
// Continuous-time white-noise densities sigma_g (rad/s/sqrt(Hz)) and sigma_a
// (m/s^2/sqrt(Hz)) must be finite and >= 0.
typedef struct bm_slam_imu_desc {
    uint32_t batch;
    uint32_t n_samples;
    float dt;
    float sigma_g;
    float sigma_a;
    uint32_t flags;
} bm_slam_imu_desc;

// ---------------------------------------------------------------------------
// 2. Batched Brown-Conrady Reprojection & Analytic Jacobian Descriptor
// ---------------------------------------------------------------------------
// Evaluates `n_obs` observations over `n_cams` poses and `n_pts` 3D landmarks.
// huber_delta must be finite and > 0 when loss != BM_SLAM_LOSS_L2.
// min_depth == 0.0f selects default 1e-4f; any observation with Z < min_depth
// triggers BM_ERR_RANGE.
typedef struct bm_slam_reproj_desc {
    uint32_t n_cams;
    uint32_t n_pts;
    uint32_t n_obs;
    bm_slam_intrinsics intr;
    bm_slam_loss loss;
    float huber_delta;
    float min_depth;
    uint32_t flags;
} bm_slam_reproj_desc;

// ---------------------------------------------------------------------------
// 3. Matrix-Free Schur-Complement LM Sparse Bundle Adjustment Descriptor
// ---------------------------------------------------------------------------
// Solves nonlinear least-squares BA over `n_cams` poses (first `n_fixed_cams`
// held fixed for gauge fixation, 0 <= n_fixed_cams < n_cams), `n_pts` 3D
// landmarks, and `n_obs` observations.
// Zero values for optional solver controls select defaults:
//   max_lm_iters = 10, max_pcg_iters = 32, lambda_init = 1e-3f,
//   lambda_min = 1e-7f, lambda_max = 1e7f, pcg_rtol = 1e-3f,
//   cost_rtol = 1e-6f, grad_tol = 1e-6f, min_depth = 1e-4f.
typedef struct bm_slam_ba_desc {
    uint32_t n_cams;
    uint32_t n_pts;
    uint32_t n_obs;
    uint32_t n_fixed_cams;
    bm_slam_intrinsics intr;
    bm_slam_loss loss;
    float huber_delta;
    float min_depth;
    uint32_t max_lm_iters;
    uint32_t max_pcg_iters;
    float lambda_init;
    float lambda_min;
    float lambda_max;
    float pcg_rtol;
    float cost_rtol;
    float grad_tol;
    uint32_t flags;
} bm_slam_ba_desc;

// ---------------------------------------------------------------------------
// 4. Batched SE(3) Pose-Graph Optimization (PGO) Descriptor
// ---------------------------------------------------------------------------
// Optimizes `n_poses` SE(3) poses connected by `n_edges` relative-pose edges
// with `n_fixed_poses` leading anchor poses held strictly invariant
// (0 <= n_fixed_poses < n_poses; typically n_fixed_poses = 1 fixing pose 0).
// Zero values for optional solver controls select defaults:
//   max_lm_iters = 15, max_pcg_iters = 40, lambda_init = 1e-3f,
//   lambda_min = 1e-7f, lambda_max = 1e7f, pcg_rtol = 1e-4f,
//   cost_rtol = 1e-7f, grad_tol = 1e-6f.
typedef struct bm_slam_pgo_desc {
    uint32_t n_poses;
    uint32_t n_edges;
    uint32_t n_fixed_poses;
    bm_slam_loss loss;
    float huber_delta;
    uint32_t max_lm_iters;
    uint32_t max_pcg_iters;
    float lambda_init;
    float lambda_min;
    float lambda_max;
    float pcg_rtol;
    float cost_rtol;
    float grad_tol;
    uint32_t flags;
} bm_slam_pgo_desc;

// Optional diagnostics populated when info != NULL. Pass NULL on hot GPU paths
// to keep steady-state MTLSharedEvent spin waits without timestamp readbacks.
typedef struct bm_slam_imu_info {
    double gpu_ns;
} bm_slam_imu_info;

typedef struct bm_slam_reproj_info {
    double total_cost;
    double rmse_px;
    double gpu_ns;
} bm_slam_reproj_info;

typedef struct bm_slam_ba_info {
    double cost_init;
    double cost_final;
    double final_lambda;
    uint32_t lm_iters;
    uint32_t lm_accepted;
    uint32_t pcg_iters;
    int converged;
    double gpu_ns;
} bm_slam_ba_info;

typedef struct bm_slam_pgo_info {
    double cost_init;
    double cost_final;
    double final_lambda;
    uint32_t lm_iters;
    uint32_t lm_accepted;
    uint32_t pcg_iters;
    int converged;
    double gpu_ns;
} bm_slam_pgo_info;

// ---------------------------------------------------------------------------
// Pure Parameter / Descriptor Validators & Exact SO(3) / SE(3) Lie Algebra
// ---------------------------------------------------------------------------

bm_status bm_slam_params_check(const bm_slam_params *params,
                               uint32_t allowed_flags);
bm_status bm_slam_intrinsics_check(const bm_slam_intrinsics *intr);
bm_status bm_slam_imu_desc_check(const bm_slam_imu_desc *desc);
bm_status bm_slam_reproj_desc_check(const bm_slam_reproj_desc *desc);
bm_status bm_slam_ba_desc_check(const bm_slam_ba_desc *desc);
bm_status bm_slam_pgo_desc_check(const bm_slam_pgo_desc *desc);

void bm_slam_so3_exp_f32(const float phi[3], float r_out[9]);
void bm_slam_so3_log_f32(const float r_mat[9], float phi_out[3]);
void bm_slam_so3_jr_f32(const float phi[3], float jr_out[9]);
void bm_slam_so3_jr_inv_f32(const float phi[3], float jr_inv_out[9]);

void bm_slam_se3_exp_f32(const float xi[6], float t_out[12]);
void bm_slam_se3_log_f32(const float t_mat[12], float xi_out[6]);
void bm_slam_se3_jr_inv_f32(const float xi[6], float jr_inv_out[36]);
void bm_slam_se3_compose_f32(const float t1[12], const float t2[12],
                             float out[12]);
void bm_slam_se3_inverse_f32(const float t_mat[12], float out[12]);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

// Batched on-manifold Forster IMU preintegration.
// dt_arr, bias_g, bias_a, cov_out, jac_out, params, and info are optional.
bm_status bm_cpu_slam_imu_preint_f32(
    const bm_slam_imu_desc *desc, const float *gyro, const float *accel,
    const float *dt_arr, const float *bias_g, const float *bias_a,
    float *delta_r_out, float *delta_v_out, float *delta_p_out, float *cov_out,
    float *jac_out, const bm_slam_params *params, bm_slam_imu_info *info);

// Batched Pinhole & Brown-Conrady reprojection residuals, robust weights, and
// analytic 2x6 camera-pose & 2x3 landmark Jacobians.
// j_cam_out, j_pt_out, weight_out, params, and info are optional.
bm_status bm_cpu_slam_reproj_jac_f32(
    const bm_slam_reproj_desc *desc, const float *poses, const float *points,
    const uint32_t *obs_cam, const uint32_t *obs_pt, const float *obs_uv,
    float *res_out, float *j_cam_out, float *j_pt_out, float *weight_out,
    const bm_slam_params *params, bm_slam_reproj_info *info);

// Evaluates the exact matrix-free damped Schur complement operator
// y_cam_out = (U_d - W V_d^{-1} W^T) x_cam at the given (poses, points) and
// damping lambda > 0 without materializing the dense reduced camera matrix.
bm_status bm_cpu_slam_ba_schur_matvec_f32(
    const bm_slam_ba_desc *desc, const float *poses, const float *points,
    const uint32_t *obs_cam, const uint32_t *obs_pt, const float *obs_uv,
    float lambda, const float *x_cam, float *y_cam_out,
    const bm_slam_params *params);

// Matrix-free Schur-complement Levenberg-Marquardt Sparse Bundle Adjustment.
// poses_out and points_out must not overlap inputs or each other.
bm_status bm_cpu_slam_ba_lm_f32(
    const bm_slam_ba_desc *desc, const float *poses_in, const float *points_in,
    const uint32_t *obs_cam, const uint32_t *obs_pt, const float *obs_uv,
    float *poses_out, float *points_out, const bm_slam_params *params,
    bm_slam_ba_info *info);

// On-manifold SE(3) Pose-Graph Optimization via Levenberg-Marquardt and
// matrix-free 6x6 Block-Jacobi PCG. edge_info may be NULL (identity I_6).
bm_status bm_cpu_slam_pgo_lm_f32(
    const bm_slam_pgo_desc *desc, const float *poses_in,
    const uint32_t *edge_i, const uint32_t *edge_j, const float *edge_meas,
    const float *edge_info, float *poses_out, const bm_slam_params *params,
    bm_slam_pgo_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) SLAM Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_slam bm_gpu_slam;

// Creates a thread-safe Metal GPU / whole-machine SLAM engine context.
// Either or both of device and queue may be NULL; passing both requires
// queue.device == device. Shaders compile at runtime under MTLMathModeSafe
// into a per-device cached MTLLibrary.
bm_status bm_gpu_slam_create(void *device, void *queue, bm_slam_mode mode,
                             bm_gpu_slam **out, char *message,
                             size_t message_size);

// Releases all Metal resources and scratch pools owned by ctx. NULL is a no-op.
void bm_gpu_slam_free(bm_gpu_slam *ctx);

// Configures the GPU workload fraction for BM_SLAM_HETERO: gpu_frac in
// (0.0f, 1.0f) pins the split ratio, gpu_frac == 0.0f restores shape-key-aware
// adaptive calibration, and any non-finite or out-of-range value returns
// BM_ERR_ARG.
bm_status bm_gpu_slam_set_split(bm_gpu_slam *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// offsets. Validate all bounds, overlaps, indices, and pipeline threadgroup
// limits and pre-allocate all scratch BEFORE opening any compute encoder on cb.
// Recycle temporary scratch via a per-slot MTLSharedEvent pool with zero
// completion handlers.
//
// Exact documented output byte lengths (verified with 0xA5 guard canaries
// immediately following off + documented_bytes, including off = 4u):
//   - imu_preint_f32_encode:
//       delta_r_out: batch * 9 * 4, delta_v_out: batch * 3 * 4,
//       delta_p_out: batch * 3 * 4, cov_out (opt): batch * 81 * 4,
//       jac_out (opt): batch * 45 * 4, summary_out (opt): 16 B
//   - reproj_jac_f32_encode:
//       res_out: n_obs * 2 * 4, j_cam_out (opt): n_obs * 12 * 4,
//       j_pt_out (opt): n_obs * 6 * 4, weight_out (opt): n_obs * 4,
//       summary_out (opt): 16 B
//   - ba_lm_f32_encode:
//       poses_out: n_cams * 12 * 4, points_out: n_pts * 3 * 4,
//       summary_out (opt): 32 B
//   - pgo_lm_f32_encode:
//       poses_out: n_poses * 12 * 4, summary_out (opt): 32 B

bm_status bm_gpu_slam_imu_preint_f32_encode(
    bm_gpu_slam *ctx, void *cb, const bm_slam_imu_desc *desc, void *gyro_buf,
    size_t gyro_off, void *accel_buf, size_t accel_off, void *dt_buf,
    size_t dt_off, void *bias_g_buf, size_t bias_g_off, void *bias_a_buf,
    size_t bias_a_off, void *delta_r_buf, size_t delta_r_off,
    void *delta_v_buf, size_t delta_v_off, void *delta_p_buf,
    size_t delta_p_off, void *cov_buf, size_t cov_off, void *jac_buf,
    size_t jac_off, void *summary_buf, size_t summary_off,
    const bm_slam_params *params);

bm_status bm_gpu_slam_reproj_jac_f32_encode(
    bm_gpu_slam *ctx, void *cb, const bm_slam_reproj_desc *desc,
    void *poses_buf, size_t poses_off, void *points_buf, size_t points_off,
    void *obs_cam_buf, size_t obs_cam_off, void *obs_pt_buf, size_t obs_pt_off,
    void *obs_uv_buf, size_t obs_uv_off, void *res_buf, size_t res_off,
    void *j_cam_buf, size_t j_cam_off, void *j_pt_buf, size_t j_pt_off,
    void *weight_buf, size_t weight_off, void *summary_buf, size_t summary_off,
    const bm_slam_params *params);

bm_status bm_gpu_slam_ba_lm_f32_encode(
    bm_gpu_slam *ctx, void *cb, const bm_slam_ba_desc *desc, void *poses_in_buf,
    size_t poses_in_off, void *points_in_buf, size_t points_in_off,
    void *obs_cam_buf, size_t obs_cam_off, void *obs_pt_buf, size_t obs_pt_off,
    void *obs_uv_buf, size_t obs_uv_off, void *poses_out_buf,
    size_t poses_out_off, void *points_out_buf, size_t points_out_off,
    void *summary_buf, size_t summary_off, const bm_slam_params *params);

bm_status bm_gpu_slam_pgo_lm_f32_encode(
    bm_gpu_slam *ctx, void *cb, const bm_slam_pgo_desc *desc,
    void *poses_in_buf, size_t poses_in_off, void *edge_i_buf,
    size_t edge_i_off, void *edge_j_buf, size_t edge_j_off,
    void *edge_meas_buf, size_t edge_meas_off, void *edge_info_buf,
    size_t edge_info_off, void *poses_out_buf, size_t poses_out_off,
    void *summary_buf, size_t summary_off, const bm_slam_params *params);

// Synchronous operations honoring ctx's configured bm_slam_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_SLAM_CPU and BM_SLAM_HETERO with BM_ERR_ARG; support
// MTLStorageModePrivate cleanly under BM_SLAM_GPU and BM_SLAM_AUTO (including
// minimal 1-element edge cases without CPU shortcutting). Thread-safe for
// concurrent callers sharing ctx.

bm_status bm_gpu_slam_imu_preint_f32(
    bm_gpu_slam *ctx, const bm_slam_imu_desc *desc, void *gyro_buf,
    void *accel_buf, void *dt_buf, void *bias_g_buf, void *bias_a_buf,
    void *delta_r_buf, void *delta_v_buf, void *delta_p_buf, void *cov_buf,
    void *jac_buf, const bm_slam_params *params, bm_slam_imu_info *info);

bm_status bm_gpu_slam_reproj_jac_f32(
    bm_gpu_slam *ctx, const bm_slam_reproj_desc *desc, void *poses_buf,
    void *points_buf, void *obs_cam_buf, void *obs_pt_buf, void *obs_uv_buf,
    void *res_buf, void *j_cam_buf, void *j_pt_buf, void *weight_buf,
    const bm_slam_params *params, bm_slam_reproj_info *info);

bm_status bm_gpu_slam_ba_lm_f32(
    bm_gpu_slam *ctx, const bm_slam_ba_desc *desc, void *poses_in_buf,
    void *points_in_buf, void *obs_cam_buf, void *obs_pt_buf, void *obs_uv_buf,
    void *poses_out_buf, void *points_out_buf, const bm_slam_params *params,
    bm_slam_ba_info *info);

bm_status bm_gpu_slam_pgo_lm_f32(
    bm_gpu_slam *ctx, const bm_slam_pgo_desc *desc, void *poses_in_buf,
    void *edge_i_buf, void *edge_j_buf, void *edge_meas_buf,
    void *edge_info_buf, void *poses_out_buf, const bm_slam_params *params,
    bm_slam_pgo_info *info);

#ifdef __cplusplus
}
#endif

#endif
