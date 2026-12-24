// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_LIDAR_H
#define BAREMETAL_LIDAR_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal autonomous 3D LiDAR perception and point-cloud
// processing engine across 10-core pure normal-mode ARM64 NEON CPU
// (src/cpu_lidar.c), 20-core runtime-compiled Metal GPU kernels
// (src/gpu_lidar.m, MTLMathModeSafe), and zero-copy unified-memory concurrent
// GPU + CPU execution (BM_LIDAR_HETERO), with zero Apple compute framework
// dependencies:
//
//   1. Batched deterministic 3D ground-plane RANSAC + least-squares PCA
//      refinement (bm_{cpu,gpu}_lidar_ground_f32): scores n_hyps hashed
//      3-point plane hypotheses (n, d) per scan under a verticality prior
//      |n_z| >= min_nz, counts inliers |n^T p + d| <= tau, refines the winner
//      with the smallest covariance eigenvector of its inliers, and returns the
//      normalized plane (n_z >= 0), per-point signed heights, and labels.
//
//   2. Batched local PCA surface normals, curvature, and 33-D FPFH descriptors
//      (bm_{cpu,gpu}_lidar_fpfh_f32): per-point covariance PCA normal oriented
//      toward a viewpoint, surface variation lambda_0 / (lambda_0 + lambda_1 +
//      lambda_2), Darboux (theta, alpha, phi) SPFH, and the distance-weighted
//      FPFH = SPFH_i + (1/K) sum_j SPFH_j / |p_i - p_j|, each 11-bin
//      sub-histogram normalized to sum 100.
//
//   3. Batched 3D Normal Distributions Transform scan-to-map registration
//      (bm_{cpu,gpu}_lidar_ndt_f32): damped SE(3) Gauss-Newton on the
//      Magnusson score -d1 exp(-d2/2 r^T Sigma_v^-1 r) over a dense Gaussian
//      voxel grid, with exact analytical gradient and Gauss-Newton Hessian in
//      the left-perturbation Lie algebra se(3).
//
//   4. Batched plane-to-plane Generalized ICP (bm_{cpu,gpu}_lidar_gicp_f32):
//      Levenberg-Marquardt on sum_i rho(r_i^T (C_B + R C_A R^T)^-1 r_i),
//      r_i = R p_i + t - q_i, with exact se(3) residual Jacobian, Huber or
//      Tukey IRLS weights, and a damped 6x6 Cholesky solve.
//
//   5. Batched PointPillars bird's-eye-view scatter-encode
//      (bm_{cpu,gpu}_lidar_pillar_f32): bins (x, y, z, intensity) points into
//      an H x W pillar grid (first max_per_pillar points by index), augments
//      each with centroid and pillar-center offsets, and max-pools fused
//      9->C linear + BatchNorm + ReLU into a dense [C][H][W] pseudo-image.
//
//   6. Batched full-waveform multi-echo Gaussian decomposition
//      (bm_{cpu,gpu}_lidar_waveform_f32): Levenberg-Marquardt fit of
//      y(t) = b + sum_k A_k exp(-(t - mu_k)^2 / (2 sigma_k^2)) with exact
//      analytical Jacobian, positivity-preserving step rejection, and echoes
//      returned in increasing range order.
//
// Status priority:
//   - Structural / NULL / alignment / device / bounds / overlap / enum / flag
//     errors return BM_ERR_ARG.
//   - Non-finite floats return BM_ERR_NONFINITE strictly before range checks
//     return BM_ERR_RANGE, across descriptors, shared buffers and private
//     buffers, whether info is NULL or not.
//
// Optional _encode summary buffer (BM_LIDAR_SUMMARY_WORDS = 12 words = 48 B):
//   words[0..2]  (float):    {total_value, aux_value, output_peak}
//   words[3]     (float):    status code: 0.0f = BM_OK,
//                            1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE
//   words[4..7]  (uint32_t): {items_processed, aux_count, iters_used, 0}
//   words[8..9]  (float):    scaled sum-of-squares pair {ssq_sc, ssq_ss}
//   words[10]    (float):    output_rms
//   words[11]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE)

#define BM_LIDAR_MAX_THREADS 16u
#define BM_LIDAR_SUMMARY_WORDS 12u
#define BM_LIDAR_DIAG_STRIDE 4u
// Points are [x, y, z, w]; w is the intensity in the pillar encoder and is
// otherwise ignored (but must be finite).
#define BM_LIDAR_POINT_STRIDE 4u
// Output poses are row-major 3x4 [R | t].
#define BM_LIDAR_POSE_STRIDE 12u
// Initial poses are twists (omega_x, omega_y, omega_z, t_x, t_y, t_z): the
// rotation is exp([omega]_x) and the translation is t.
#define BM_LIDAR_TWIST_STRIDE 6u
// Symmetric 3x3 covariances are packed {xx, xy, xz, yy, yz, zz}.
#define BM_LIDAR_COV_STRIDE 6u

// Pillar 1: ground-plane RANSAC + PCA refinement
#define BM_LIDAR_GROUND_MAX_SCANS 65536u
#define BM_LIDAR_GROUND_MIN_POINTS 3u
#define BM_LIDAR_GROUND_MAX_POINTS 1048576u
#define BM_LIDAR_GROUND_MAX_HYPS 4096u
#define BM_LIDAR_GROUND_MAX_REFINE 16u

// Pillar 2: PCA normals + FPFH
#define BM_LIDAR_FPFH_MIN_POINTS 2u
#define BM_LIDAR_FPFH_MAX_POINTS 4194304u
#define BM_LIDAR_FPFH_MIN_K 2u
#define BM_LIDAR_FPFH_MAX_K 64u
#define BM_LIDAR_FPFH_BINS 11u
#define BM_LIDAR_FPFH_DIM 33u
#define BM_LIDAR_NORMAL_STRIDE 4u

// Pillar 3: NDT
#define BM_LIDAR_NDT_MAX_SCANS 65536u
#define BM_LIDAR_NDT_MIN_POINTS 6u
#define BM_LIDAR_NDT_MAX_POINTS 1048576u
#define BM_LIDAR_NDT_MAX_ITERS 64u
#define BM_LIDAR_NDT_MAX_GRID 4096u
#define BM_LIDAR_NDT_MAX_VOXELS 16777216u
// Voxels are {mu_x, mu_y, mu_z, valid (0 or 1), icov xx, xy, xz, yy, yz, zz,
// 0, 0}.
#define BM_LIDAR_NDT_VOXEL_STRIDE 12u

// Pillar 4: GICP
#define BM_LIDAR_GICP_MAX_SCANS 65536u
#define BM_LIDAR_GICP_MIN_PAIRS 3u
#define BM_LIDAR_GICP_MAX_PAIRS 1048576u
#define BM_LIDAR_GICP_MAX_ITERS 64u

// Pillar 5: PointPillars BEV
#define BM_LIDAR_PILLAR_MAX_SCANS 4096u
#define BM_LIDAR_PILLAR_MAX_POINTS 1048576u
#define BM_LIDAR_PILLAR_MAX_TOTAL_POINTS 268435456u
#define BM_LIDAR_PILLAR_MAX_GRID 1024u
#define BM_LIDAR_PILLAR_MAX_CELLS 262144u
#define BM_LIDAR_PILLAR_MAX_CHANNELS 128u
#define BM_LIDAR_PILLAR_MAX_PER_PILLAR 1024u
#define BM_LIDAR_PILLAR_FEATS 9u
// Per-channel BatchNorm rows are {bias, gamma, beta, mean, var}.
#define BM_LIDAR_PILLAR_BN_STRIDE 5u

// Pillar 6: full-waveform decomposition
#define BM_LIDAR_WAVE_MAX_PULSES 1048576u
#define BM_LIDAR_WAVE_MIN_SAMPLES 8u
#define BM_LIDAR_WAVE_MAX_SAMPLES 1024u
#define BM_LIDAR_WAVE_MAX_ECHOES 4u
#define BM_LIDAR_WAVE_MAX_ITERS 128u
// Pulse parameters are {b, A_1, mu_1, sigma_1, ..., A_K, mu_K, sigma_K}.
#define BM_LIDAR_WAVE_PARAMS(k) (1u + 3u * (k))

// Execution placement for bm_gpu_lidar.
typedef enum bm_lidar_mode {
    BM_LIDAR_AUTO = 0,
    BM_LIDAR_GPU = 1,
    BM_LIDAR_CPU = 2,
    BM_LIDAR_HETERO = 3
} bm_lidar_mode;

// GICP robust IRLS kernel.
typedef enum bm_lidar_robust {
    BM_LIDAR_ROBUST_NONE = 0,
    BM_LIDAR_ROBUST_HUBER = 1,
    BM_LIDAR_ROBUST_TUKEY = 2
} bm_lidar_robust;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL omits an
// optional buffer.
typedef struct bm_lidar_buf {
    void *buf;
    size_t off;
} bm_lidar_buf;

// 1. Ground plane. points_in is [n_scans][n_points][4].
//    plane_out is [n_scans][4] = {n_x, n_y, n_z, d} with |n| = 1, n_z >= 0.
//    Optional height_out [n_scans][n_points] (n^T p + d), label_out
//    (uint32_t) [n_scans][n_points] (1 = ground, |height| <= tau), and
//    diag_out [n_scans][4] = {inliers, inlier_ratio, inlier_rms, curvature}.
//    Hypothesis h of scan s samples three distinct points from a 32-bit hash
//    of (seed, s, h); ties in inlier count keep the lowest h.
typedef struct bm_lidar_ground_params {
    uint32_t n_scans;  // [1, 65536]
    uint32_t n_points; // [3, 1048576]
    uint32_t n_hyps;   // [1, 4096]
    uint32_t n_refine; // [0, 16] least-squares refinement passes
    float dist_thresh; // tau > 0
    float min_nz;      // [0, 1] verticality prior on hypotheses
    uint32_t seed;     // hypothesis sampler seed
    uint32_t threads;  // 0 = auto, <= BM_LIDAR_MAX_THREADS
    uint32_t flags;    // reserved (must be 0)
} bm_lidar_ground_params;

// 2. Normals + FPFH. points_in is [n_points][4]; nbr_in (uint32_t) is
//    [n_points][k] neighbour indices (entries equal to the point itself or at
//    zero distance are skipped in the pair features).
//    normal_out is [n_points][4] = {n_x, n_y, n_z, curvature}, the normal
//    oriented so n^T (viewpoint - p) >= 0. fpfh_out is [n_points][33]:
//    bins [0, 11) theta, [11, 22) alpha, [22, 33) phi, each summing to 100
//    (or all 0 when a point has no valid pair). Optional diag_out
//    [n_points][4] = {lambda_0, lambda_1, lambda_2, valid_pairs}.
typedef struct bm_lidar_fpfh_params {
    uint32_t n_points; // [2, 4194304]
    uint32_t k;        // [2, 64]
    float view_x;      // viewpoint for normal orientation (finite)
    float view_y;
    float view_z;
    uint32_t threads;  // 0 = auto, <= BM_LIDAR_MAX_THREADS
    uint32_t flags;    // reserved (must be 0)
} bm_lidar_fpfh_params;

// 3. NDT. points_in is [n_scans][n_points][4]; voxels_in is
//    [grid_z][grid_y][grid_x][12] (BM_LIDAR_NDT_VOXEL_STRIDE). Voxel (ix, iy,
//    iz) covers origin + voxel_size * [i, i + 1) per axis. Optional init_in
//    [n_scans][6] twists (NULL = identity). pose_out is [n_scans][12].
//    Optional diag_out [n_scans][4] = {score, matched, iters, step_norm} at the
//    last evaluated pose.
typedef struct bm_lidar_ndt_params {
    uint32_t n_scans;  // [1, 65536]
    uint32_t n_points; // [6, 1048576]
    uint32_t n_iters;  // [1, 64]
    uint32_t grid_x;   // [1, 4096], grid_x * grid_y * grid_z <= 16777216
    uint32_t grid_y;
    uint32_t grid_z;
    float voxel_size;  // > 0
    float origin_x;    // finite
    float origin_y;
    float origin_z;
    float d1;          // > 0 (0 -> 1)
    float d2;          // > 0 (0 -> 1)
    float damping;     // >= 0 Marquardt diagonal scale (0 -> 1e-4)
    float tol;         // >= 0 stop when |delta xi| < tol (0 -> run n_iters)
    uint32_t threads;  // 0 = auto, <= BM_LIDAR_MAX_THREADS
    uint32_t flags;    // reserved (must be 0)
} bm_lidar_ndt_params;

// 4. GICP. src_in, tgt_in are [n_scans][n_pairs][4] correspondences.
//    Optional cov_src_in / cov_tgt_in are [n_scans][n_pairs][6] (NULL = 0 for
//    the source and identity for the target, which collapses GICP to
//    point-to-point). Optional init_in [n_scans][6]. pose_out is
//    [n_scans][12]. Optional diag_out [n_scans][4] = {cost, rms_mahalanobis,
//    iters, accepted_steps} at the best accepted pose.
typedef struct bm_lidar_gicp_params {
    uint32_t n_scans;  // [1, 65536]
    uint32_t n_pairs;  // [3, 1048576]
    uint32_t n_iters;  // [1, 64] cost evaluations
    uint32_t robust;   // bm_lidar_robust
    float robust_k;    // > 0 when robust != NONE (0 -> 1)
    float cov_eps;     // >= 0 added to the combined covariance diagonal
    float lambda0;     // >= 0 initial LM damping (0 -> 1e-4)
    float tol;         // >= 0 stop when |delta xi| < tol (0 -> run n_iters)
    uint32_t threads;  // 0 = auto, <= BM_LIDAR_MAX_THREADS
    uint32_t flags;    // reserved (must be 0)
} bm_lidar_gicp_params;

// 5. PointPillars. points_in is [n_scans][n_points][4] = {x, y, z, i}.
//    weight_in is [n_channels][9]; bn_in is [n_channels][5]
//    (bias, gamma, beta, mean, var). Pillar (row r, column c) covers
//    x in x_min + pillar_size * [c, c + 1), y in y_min + pillar_size * [r,
//    r + 1); points outside the grid or z in [z_min, z_max] are dropped, as
//    are points past the first max_per_pillar (by index) of a pillar. The 9
//    point features are {x, y, z, i, x - x_c, y - y_c, z - z_c, x - x_p,
//    y - y_p} (centroid c of the kept points, pillar centre p).
//    bev_out is [n_scans][n_channels][grid_h][grid_w], 0 in empty pillars.
//    Optional count_out (uint32_t) [n_scans][grid_h][grid_w] and feat_out
//    [n_scans][n_points][9] (0 for dropped points).
typedef struct bm_lidar_pillar_params {
    uint32_t n_scans;        // [1, 4096]
    uint32_t n_points;       // [1, 1048576], n_scans * n_points <= 2^28
    uint32_t n_channels;     // [1, 128]
    uint32_t grid_w;         // [1, 1024], grid_w * grid_h <= 262144
    uint32_t grid_h;         // [1, 1024]
    uint32_t max_per_pillar; // [1, 1024]
    float x_min;             // finite
    float y_min;             // finite
    float pillar_size;       // > 0
    float z_min;             // finite
    float z_max;             // finite, >= z_min
    float bn_eps;            // >= 0 (0 -> 1e-3)
    uint32_t threads;        // 0 = auto, <= BM_LIDAR_MAX_THREADS
    uint32_t flags;          // reserved (must be 0)
} bm_lidar_pillar_params;

// 6. Full waveform. wave_in is [n_pulses][n_samples] (sample index is the
//    time axis). Optional init_in [n_pulses][1 + 3K] (NULL = baseline from the
//    window ends plus greedy residual peaks with sigma_init).
//    params_out is [n_pulses][1 + 3K] with echoes sorted by mu. Optional
//    diag_out [n_pulses][4] = {rms_residual, iters, model_area, data_area}
//    with model_area = sum_k A_k sigma_k sqrt(2 pi) and data_area =
//    sum_t (y_t - b).
typedef struct bm_lidar_waveform_params {
    uint32_t n_pulses;  // [1, 1048576]
    uint32_t n_samples; // [8, 1024]
    uint32_t n_echoes;  // [1, 4]
    uint32_t n_iters;   // [1, 128] cost evaluations
    float sigma_init;   // > 0 (0 -> 2)
    float sigma_min;    // > 0 (0 -> 0.25)
    float lambda0;      // >= 0 initial LM damping (0 -> 1e-3)
    float tol;          // >= 0 stop when the relative cost decrease < tol
    uint32_t threads;   // 0 = auto, <= BM_LIDAR_MAX_THREADS
    uint32_t flags;     // reserved (must be 0)
} bm_lidar_waveform_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to keep zero-overhead MTLSharedEvent spin waits.
//   ground:   total = sum inliers, aux = max inlier_rms, count = rejected
//             hypotheses, rms/peak over heights.
//   fpfh:     total = sum curvature, aux = max curvature, count = skipped
//             pairs, rms/peak over fpfh_out.
//   ndt:      total = sum score, aux = max step_norm, count = scans stopped
//             by tol, rms/peak over pose_out.
//   gicp:     total = sum cost, aux = max rms_mahalanobis, count = scans
//             stopped by tol, rms/peak over pose_out.
//   pillar:   total = kept points, aux = max kept per pillar, count = dropped
//             points, rms/peak over bev_out.
//   waveform: total = sum model_area, aux = max rms_residual, count = pulses
//             stopped by tol, rms/peak over params_out.
typedef struct bm_lidar_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iters_used;
    uint32_t aux_count;
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_lidar_info;

// ---------------------------------------------------------------------------
// Default Constructors & Parameter Validators (ARG -> NONFINITE -> RANGE)
// ---------------------------------------------------------------------------

bm_lidar_ground_params bm_lidar_ground_params_default(uint32_t n_scans,
                                                      uint32_t n_points,
                                                      uint32_t n_hyps);
bm_lidar_fpfh_params bm_lidar_fpfh_params_default(uint32_t n_points,
                                                  uint32_t k);
bm_lidar_ndt_params bm_lidar_ndt_params_default(uint32_t n_scans,
                                                uint32_t n_points,
                                                uint32_t n_iters);
bm_lidar_gicp_params bm_lidar_gicp_params_default(uint32_t n_scans,
                                                  uint32_t n_pairs,
                                                  uint32_t n_iters);
bm_lidar_pillar_params bm_lidar_pillar_params_default(uint32_t n_scans,
                                                      uint32_t n_points,
                                                      uint32_t n_channels);
bm_lidar_waveform_params bm_lidar_waveform_params_default(uint32_t n_pulses,
                                                          uint32_t n_samples,
                                                          uint32_t n_echoes);

bm_status bm_lidar_ground_params_check(const bm_lidar_ground_params *p);
bm_status bm_lidar_fpfh_params_check(const bm_lidar_fpfh_params *p);
bm_status bm_lidar_ndt_params_check(const bm_lidar_ndt_params *p);
bm_status bm_lidar_gicp_params_check(const bm_lidar_gicp_params *p);
bm_status bm_lidar_pillar_params_check(const bm_lidar_pillar_params *p);
bm_status bm_lidar_waveform_params_check(const bm_lidar_waveform_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_lidar_ground_f32(const float *points_in, float *plane_out,
                                  float *height_out, uint32_t *label_out,
                                  float *diag_out,
                                  const bm_lidar_ground_params *params,
                                  bm_lidar_info *info);

bm_status bm_cpu_lidar_fpfh_f32(const float *points_in, const uint32_t *nbr_in,
                                float *normal_out, float *fpfh_out,
                                float *diag_out,
                                const bm_lidar_fpfh_params *params,
                                bm_lidar_info *info);

bm_status bm_cpu_lidar_ndt_f32(const float *points_in, const float *voxels_in,
                               const float *init_in, float *pose_out,
                               float *diag_out,
                               const bm_lidar_ndt_params *params,
                               bm_lidar_info *info);

bm_status bm_cpu_lidar_gicp_f32(const float *src_in, const float *tgt_in,
                                const float *cov_src_in,
                                const float *cov_tgt_in, const float *init_in,
                                float *pose_out, float *diag_out,
                                const bm_lidar_gicp_params *params,
                                bm_lidar_info *info);

bm_status bm_cpu_lidar_pillar_f32(const float *points_in,
                                  const float *weight_in, const float *bn_in,
                                  float *bev_out, uint32_t *count_out,
                                  float *feat_out,
                                  const bm_lidar_pillar_params *params,
                                  bm_lidar_info *info);

bm_status bm_cpu_lidar_waveform_f32(const float *wave_in, const float *init_in,
                                    float *params_out, float *diag_out,
                                    const bm_lidar_waveform_params *params,
                                    bm_lidar_info *info);

// NDT map builder: bins points_in [n_points][4] into the grid described by
// params (grid_*, voxel_size, origin_*) and writes voxels_out
// [grid_z][grid_y][grid_x][12]. A voxel with at least min_points points gets
// valid = 1, its mean, and the inverse of (covariance + reg * max_eig * I);
// other voxels are zeroed. Points outside the grid are ignored.
bm_status bm_cpu_lidar_ndt_build_map_f32(const float *points_in,
                                         uint32_t n_points,
                                         const bm_lidar_ndt_params *params,
                                         uint32_t min_points, float reg,
                                         float *voxels_out);

// NDT objective at a 3x4 pose for one scan: score = -d1 sum exp(-d2/2 m_i),
// grad_out[6] its derivative under left perturbation exp(xi) * T with
// xi = (omega, nu), and optional hess_out[36] the Gauss-Newton Hessian.
bm_status bm_cpu_lidar_ndt_eval_f32(const float *points_in,
                                    const float *voxels_in,
                                    const float *pose_in,
                                    const bm_lidar_ndt_params *params,
                                    double *score_out, double *grad_out,
                                    double *hess_out, uint32_t *matched_out);

// Waveform model and Jacobian for one pulse: model_out [n_samples] and
// optional jac_out [n_samples][1 + 3K] (d model / d params).
bm_status bm_cpu_lidar_waveform_eval_f32(const float *params_in,
                                         uint32_t n_samples, uint32_t n_echoes,
                                         float *model_out, float *jac_out);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) LiDAR Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_lidar bm_gpu_lidar;

bm_status bm_gpu_lidar_create(void *device, void *queue, bm_lidar_mode mode,
                              bm_gpu_lidar **out, char *message,
                              size_t message_size);
void bm_gpu_lidar_free(bm_gpu_lidar *ctx);

// Overrides the GPU fraction in (0.0f, 1.0f) for BM_LIDAR_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f. Non-finite
// values return BM_ERR_NONFINITE; values outside [0.0f, 1.0f) return
// BM_ERR_RANGE.
bm_status bm_gpu_lidar_set_split(bm_gpu_lidar *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (guarded against 32-bit shader-offset wraparound). Never read
// shared input contents on the CPU, so upstream GPU kernels in the same
// command buffer may produce the inputs. Validate every argument, device
// ownership, bounds and overlap, and allocate all scratch before opening
// [cb computeCommandEncoder].

bm_status bm_gpu_lidar_ground_f32_encode(bm_gpu_lidar *ctx, void *cb,
                                         bm_lidar_buf points_in,
                                         bm_lidar_buf plane_out,
                                         bm_lidar_buf height_out,
                                         bm_lidar_buf label_out,
                                         bm_lidar_buf diag_out,
                                         bm_lidar_buf summary,
                                         const bm_lidar_ground_params *params);

bm_status bm_gpu_lidar_fpfh_f32_encode(bm_gpu_lidar *ctx, void *cb,
                                       bm_lidar_buf points_in,
                                       bm_lidar_buf nbr_in,
                                       bm_lidar_buf normal_out,
                                       bm_lidar_buf fpfh_out,
                                       bm_lidar_buf diag_out,
                                       bm_lidar_buf summary,
                                       const bm_lidar_fpfh_params *params);

bm_status bm_gpu_lidar_ndt_f32_encode(bm_gpu_lidar *ctx, void *cb,
                                      bm_lidar_buf points_in,
                                      bm_lidar_buf voxels_in,
                                      bm_lidar_buf init_in,
                                      bm_lidar_buf pose_out,
                                      bm_lidar_buf diag_out,
                                      bm_lidar_buf summary,
                                      const bm_lidar_ndt_params *params);

bm_status bm_gpu_lidar_gicp_f32_encode(
    bm_gpu_lidar *ctx, void *cb, bm_lidar_buf src_in, bm_lidar_buf tgt_in,
    bm_lidar_buf cov_src_in, bm_lidar_buf cov_tgt_in, bm_lidar_buf init_in,
    bm_lidar_buf pose_out, bm_lidar_buf diag_out, bm_lidar_buf summary,
    const bm_lidar_gicp_params *params);

bm_status bm_gpu_lidar_pillar_f32_encode(
    bm_gpu_lidar *ctx, void *cb, bm_lidar_buf points_in,
    bm_lidar_buf weight_in, bm_lidar_buf bn_in, bm_lidar_buf bev_out,
    bm_lidar_buf count_out, bm_lidar_buf feat_out, bm_lidar_buf summary,
    const bm_lidar_pillar_params *params);

bm_status bm_gpu_lidar_waveform_f32_encode(
    bm_gpu_lidar *ctx, void *cb, bm_lidar_buf wave_in, bm_lidar_buf init_in,
    bm_lidar_buf params_out, bm_lidar_buf diag_out, bm_lidar_buf summary,
    const bm_lidar_waveform_params *params);

// Synchronous operations honoring ctx's bm_lidar_mode (AUTO, GPU, CPU, or
// HETERO). Reject MTLStorageModePrivate on every active buffer slot under
// BM_LIDAR_CPU and BM_LIDAR_HETERO with BM_ERR_ARG; accept it under
// BM_LIDAR_GPU and BM_LIDAR_AUTO (routing to the GPU whenever any buffer is
// private). Safe for concurrent callers sharing ctx.

bm_status bm_gpu_lidar_ground_f32(bm_gpu_lidar *ctx, bm_lidar_buf points_in,
                                  bm_lidar_buf plane_out,
                                  bm_lidar_buf height_out,
                                  bm_lidar_buf label_out,
                                  bm_lidar_buf diag_out,
                                  const bm_lidar_ground_params *params,
                                  bm_lidar_info *info);

bm_status bm_gpu_lidar_fpfh_f32(bm_gpu_lidar *ctx, bm_lidar_buf points_in,
                                bm_lidar_buf nbr_in, bm_lidar_buf normal_out,
                                bm_lidar_buf fpfh_out, bm_lidar_buf diag_out,
                                const bm_lidar_fpfh_params *params,
                                bm_lidar_info *info);

bm_status bm_gpu_lidar_ndt_f32(bm_gpu_lidar *ctx, bm_lidar_buf points_in,
                               bm_lidar_buf voxels_in, bm_lidar_buf init_in,
                               bm_lidar_buf pose_out, bm_lidar_buf diag_out,
                               const bm_lidar_ndt_params *params,
                               bm_lidar_info *info);

bm_status bm_gpu_lidar_gicp_f32(bm_gpu_lidar *ctx, bm_lidar_buf src_in,
                                bm_lidar_buf tgt_in, bm_lidar_buf cov_src_in,
                                bm_lidar_buf cov_tgt_in, bm_lidar_buf init_in,
                                bm_lidar_buf pose_out, bm_lidar_buf diag_out,
                                const bm_lidar_gicp_params *params,
                                bm_lidar_info *info);

bm_status bm_gpu_lidar_pillar_f32(bm_gpu_lidar *ctx, bm_lidar_buf points_in,
                                  bm_lidar_buf weight_in, bm_lidar_buf bn_in,
                                  bm_lidar_buf bev_out, bm_lidar_buf count_out,
                                  bm_lidar_buf feat_out,
                                  const bm_lidar_pillar_params *params,
                                  bm_lidar_info *info);

bm_status bm_gpu_lidar_waveform_f32(bm_gpu_lidar *ctx, bm_lidar_buf wave_in,
                                    bm_lidar_buf init_in,
                                    bm_lidar_buf params_out,
                                    bm_lidar_buf diag_out,
                                    const bm_lidar_waveform_params *params,
                                    bm_lidar_info *info);

#ifdef __cplusplus
}
#endif

#endif
