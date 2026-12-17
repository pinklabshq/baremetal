// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_VISION_H
#define BAREMETAL_VISION_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Computer Vision Geometry, Optical Flow (LK & TV-L1),
// Semi-Global Stereo Matching (SGM), and Epipolar RANSAC + LM Engine across
// 10-core normal-mode ARM64 NEON CPU, runtime-compiled Metal GPU
// (MTLMathModeSafe), and zero-copy unified-memory concurrent GPU + CPU
// execution (zero Apple compute framework dependencies):
//
//   1. Multi-Scale Pyramidal Lucas-Kanade Sparse Feature Tracking:
//        - Exact 5-tap Burt-Adelson Gaussian image pyramids (L = 1..6 levels)
//          with coarse-to-fine inverse-compositional iterative Lucas-Kanade
//          (2x2 Scharr or central-difference structure tensor, optional 6-DOF
//          affine warp refinement, bilinear interpolation, min-eigenvalue, OOB,
//          and optional forward-backward consistency mask).
//   2. Single-CB Coarse-to-Fine Dense TV-L1 Optical Flow:
//        - Exact Zach-Pock-Bischof primal-dual TV-L1 solver (multi-scale
//          Gaussian pyramid, linearized brightness-constancy warping, exact
//          thresholding, backward-divergence / forward-gradient Chambolle dual
//          projection, and optional 3x3 median filtering) across single or
//          batched frame pairs inside one MTLCommandBuffer.
//   3. Single-CB Dense Semi-Global Stereo Matching (Census + 4/8-Path SGM):
//        - Exact 5x5 (24-bit) or 7x9 (62-bit) Census transform, Hamming cost
//          volume (H, W, D) for 1 <= D <= 256, Hirschmueller 4-path or 8-path
//          integer dynamic-programming cost aggregation with P1/P2 smoothness
//          penalties (P2 >= P1), Winner-Take-All + quadratic parabola subpixel
//          refinement, optional uniqueness ratio check, and optional Left-Right
//          consistency check inside one MTLCommandBuffer.
//   4. Single-CB Batched Epipolar Geometry & Homography RANSAC + Exact LM:
//        - Counter-based Philox-4x32-10 deterministic minimal-sample generation
//          (Hartley-normalized 4-pt DLT Homography H, normalized 8-pt or 7-pt
//          cubic Fundamental Matrix F with exact rank-2 SVD enforcement),
//          massively parallel symmetric-transfer / Sampson error MSAC scoring
//          with deterministic tie-breaking, and exact Levenberg-Marquardt
//          nonlinear refinement (8-DOF local chart for H; exact 7-DOF
//          SO(3) x SO(3) x S^1 rank-2 manifold for F) inside one
//          MTLCommandBuffer.
//   5. Whole-Machine Unified-Memory BM_VISION_HETERO Engine:
//        - Shape-key-aware adaptive GPU + 10-core NEON CPU execution on strict
//          128-byte cache-line-disjoint boundaries across keypoint partitions
//          (LK), multi-frame batches (TV-L1 and SGM), and hypothesis partitions
//          (Homography and Fundamental RANSAC), honoring frac <= 0.0 on CPU.

#define BM_VISION_MAX_THREADS 16u
#define BM_VISION_MAX_IMG_DIM 16384u
#define BM_VISION_MAX_PYR_LEVELS 6u
#define BM_VISION_MAX_LK_WIN_RADIUS 15u
#define BM_VISION_MAX_LK_ITERS 64u
#define BM_VISION_MAX_LK_POINTS 4194304u
#define BM_VISION_MAX_BATCH 64u
#define BM_VISION_MAX_TVL1_SCALES 6u
#define BM_VISION_MAX_TVL1_WARPS 32u
#define BM_VISION_MAX_TVL1_ITERS 256u
#define BM_VISION_MAX_SGM_DISP 256u
#define BM_VISION_MAX_SGM_P2 4096u
#define BM_VISION_MAX_RANSAC_CORR 1048576u
#define BM_VISION_MAX_RANSAC_HYP 262144u
#define BM_VISION_MAX_LM_ITERS 64u

// Finite sentinel written to disparity_out for pixels failing uniqueness or
// Left-Right consistency checks.
#define BM_VISION_DISP_INVALID (-1.0f)

// Exact documented summary buffer sizes (float32 counts) for composable
// single-command-buffer _encode APIs. Every summary writes an unambiguous
// status code at summary_out[3]:
//   0.0f = OK
//   1.0f = non-finite input or intermediate (BM_ERR_NONFINITE)
//   2.0f = out-of-range / degenerate / invalid state (BM_ERR_RANGE)
#define BM_VISION_LK_SUMMARY_FLOATS 4u
#define BM_VISION_FLOW_SUMMARY_FLOATS 4u
#define BM_VISION_SGM_SUMMARY_FLOATS 4u
#define BM_VISION_RANSAC_SUMMARY_FLOATS 4u

// Execution placement for bm_gpu_vision.
typedef enum bm_vision_mode {
    BM_VISION_AUTO = 0,
    BM_VISION_GPU = 1,
    BM_VISION_CPU = 2,
    BM_VISION_HETERO = 3
} bm_vision_mode;

// Census transform window size for Semi-Global Stereo Matching.
typedef enum bm_vision_census_size {
    BM_VISION_CENSUS_5X5 = 0, // 5x5 window -> 24-bit descriptor
    BM_VISION_CENSUS_7X9 = 1  // 7 rows x 9 cols -> 62-bit descriptor
} bm_vision_census_size;

// Operation flags.
enum {
    // LK: use central differences [-0.5, 0, +0.5] instead of 3x3 Scharr.
    BM_VISION_LK_CENTRAL_DIFF = 1u << 0,
    // LK: enable forward-backward consistency check (reject if > fb_max_err).
    BM_VISION_LK_FB_CHECK = 1u << 1,
    // LK: enable 6-DOF inverse-compositional affine patch tracking.
    BM_VISION_LK_AFFINE = 1u << 2,

    // TV-L1: apply 3x3 median filter to (u, v) after each outer warp.
    BM_VISION_FLOW_MEDIAN_FILTER = 1u << 0,

    // SGM: disable subpixel quadratic parabola refinement (integer WTA only).
    BM_VISION_SGM_NO_SUBPIXEL = 1u << 0,
    // SGM: enable Left-Right consistency check against right-view WTA.
    BM_VISION_SGM_LR_CHECK = 1u << 1,

    // Fundamental RANSAC: use 7-point cubic solver (up to 3 roots/sample)
    // instead of Hartley-normalized 8-point DLT + rank-2 SVD.
    BM_VISION_RANSAC_F_7PT = 1u << 0
};

// Per-call threading and flags controls. Passing NULL selects defaults
// (threads = 0 = all performance cores, flags = 0).
typedef struct bm_vision_params {
    uint32_t threads;
    uint32_t flags;
} bm_vision_params;

// ---------------------------------------------------------------------------
// Operation Descriptors
// ---------------------------------------------------------------------------

// Pyramidal Lucas-Kanade descriptor.
// - height, width >= 4 and <= BM_VISION_MAX_IMG_DIM.
// - n_pts in [1, BM_VISION_MAX_LK_POINTS].
// - pyr_levels in [1, BM_VISION_MAX_PYR_LEVELS]; coarsest level >= 2x2.
// - win_radius in [1, BM_VISION_MAX_LK_WIN_RADIUS] (window = (2r+1) x (2r+1)).
// - max_iters in [1, BM_VISION_MAX_LK_ITERS].
// - eps >= 0 (convergence step threshold in pixels; 0 runs all max_iters).
// - min_eig_thresh >= 0 (minimum normalized structure-tensor eigenvalue).
// - fb_max_err > 0 required when BM_VISION_LK_FB_CHECK is set (always finite).
typedef struct bm_vision_lk_desc {
    uint32_t height;
    uint32_t width;
    uint32_t n_pts;
    uint32_t pyr_levels;
    uint32_t win_radius;
    uint32_t max_iters;
    float eps;
    float min_eig_thresh;
    float fb_max_err;
    uint32_t flags;
} bm_vision_lk_desc;

// Coarse-to-fine dense TV-L1 optical flow descriptor.
// - batch in [1, BM_VISION_MAX_BATCH].
// - height, width >= 4 and <= BM_VISION_MAX_IMG_DIM.
// - n_scales in [1, BM_VISION_MAX_TVL1_SCALES]; coarsest level >= 2x2.
// - n_warps in [1, BM_VISION_MAX_TVL1_WARPS].
// - n_iters in [1, BM_VISION_MAX_TVL1_ITERS].
// - tau in (0, 0.25f] (Chambolle dual step stability bound).
// - lambda > 0 (L1 data fidelity weight).
// - theta > 0 (primal-dual coupling parameter).
typedef struct bm_vision_flow_tvl1_desc {
    uint32_t batch;
    uint32_t height;
    uint32_t width;
    uint32_t n_scales;
    uint32_t n_warps;
    uint32_t n_iters;
    float tau;
    float lambda;
    float theta;
    uint32_t flags;
} bm_vision_flow_tvl1_desc;

// Dense Semi-Global Stereo Matching descriptor.
// - batch in [1, BM_VISION_MAX_BATCH].
// - height, width >= 4 and <= BM_VISION_MAX_IMG_DIM.
// - num_disparities in [1, BM_VISION_MAX_SGM_DISP] (fast paths for 32/64/128/256).
// - census: BM_VISION_CENSUS_5X5 or BM_VISION_CENSUS_7X9.
// - num_paths: 4 (H/V) or 8 (H/V + 4 diagonals).
// - p1 >= 1, p2 >= p1, p2 <= BM_VISION_MAX_SGM_P2.
// - uniqueness_ratio in [0.0f, 1.0f] (0 disables uniqueness rejection).
// - lr_max_diff <= BM_VISION_MAX_SGM_DISP (used when BM_VISION_SGM_LR_CHECK set).
typedef struct bm_vision_stereo_sgm_desc {
    uint32_t batch;
    uint32_t height;
    uint32_t width;
    uint32_t num_disparities;
    bm_vision_census_size census;
    uint32_t num_paths;
    uint32_t p1;
    uint32_t p2;
    float uniqueness_ratio;
    uint32_t lr_max_diff;
    uint32_t flags;
} bm_vision_stereo_sgm_desc;

// Batched RANSAC + Levenberg-Marquardt descriptor (shared by Homography and
// Fundamental Matrix).
// - n_corr >= 4 (Homography), >= 7 (7-pt Fundamental), >= 8 (8-pt Fundamental),
//   and <= BM_VISION_MAX_RANSAC_CORR.
// - n_hyp in [1, BM_VISION_MAX_RANSAC_HYP].
// - inlier_thresh > 0 (finite pixel threshold t; inliers satisfy err^2 <= t^2).
// - lm_max_iters in [0, BM_VISION_MAX_LM_ITERS] (0 skips LM refinement).
// - lm_lambda >= 0 (0 selects default initial damping 1e-3f).
// - seed: 64-bit Philox-4x32-10 key for deterministic minimal sampling.
typedef struct bm_vision_ransac_desc {
    uint32_t n_corr;
    uint32_t n_hyp;
    float inlier_thresh;
    uint32_t lm_max_iters;
    float lm_lambda;
    uint64_t seed;
    uint32_t flags;
} bm_vision_ransac_desc;

// ---------------------------------------------------------------------------
// Optional Diagnostics (pass NULL on hot GPU paths to skip timestamp readback)
// ---------------------------------------------------------------------------

typedef struct bm_vision_lk_info {
    uint32_t n_tracked;
    double mean_err;
    double gpu_ns;
} bm_vision_lk_info;

typedef struct bm_vision_flow_info {
    double mean_mag;
    double max_mag;
    double gpu_ns;
} bm_vision_flow_info;

typedef struct bm_vision_sgm_info {
    uint32_t n_valid;
    double mean_disp;
    double gpu_ns;
} bm_vision_sgm_info;

typedef struct bm_vision_ransac_info {
    uint32_t n_inliers;
    uint32_t best_hyp;
    uint32_t lm_iters_done;
    double best_cost;
    double refined_cost;
    double gpu_ns;
} bm_vision_ransac_info;

// ---------------------------------------------------------------------------
// Pure Descriptor & Parameter Validators
// ---------------------------------------------------------------------------

bm_status bm_vision_params_check(const bm_vision_params *params,
                                 uint32_t allowed_flags);
bm_status bm_vision_lk_desc_check(const bm_vision_lk_desc *desc);
bm_status bm_vision_flow_tvl1_desc_check(const bm_vision_flow_tvl1_desc *desc);
bm_status bm_vision_stereo_sgm_desc_check(const bm_vision_stereo_sgm_desc *desc);
bm_status bm_vision_ransac_homography_desc_check(
    const bm_vision_ransac_desc *desc);
bm_status bm_vision_ransac_fundamental_desc_check(
    const bm_vision_ransac_desc *desc);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

// Multi-scale pyramidal Lucas-Kanade sparse feature tracking.
// - img0, img1: [height * width] row-major float32 grayscale images.
// - pts0:       [n_pts * 2] (x, y) keypoint coordinates in img0.
// - pts1_init:  optional [n_pts * 2] initial estimates in img1 (NULL -> pts0).
// - pts1_out:   [n_pts * 2] tracked (x, y) coordinates in img1.
// - status_out: [n_pts] uint32_t tracking status (1 = tracked, 0 = lost).
// - err_out:    optional [n_pts] float32 mean absolute patch photometric error.
bm_status bm_cpu_vision_lk_track_f32(
    const bm_vision_lk_desc *desc, const float *img0, const float *img1,
    const float *pts0, const float *pts1_init, float *pts1_out,
    uint32_t *status_out, float *err_out, const bm_vision_params *params,
    bm_vision_lk_info *info);

// Coarse-to-fine dense Zach-Pock-Bischof TV-L1 optical flow.
// - img0, img1:           [batch * height * width] float32 images.
// - flow_u_out, flow_v_out: [batch * height * width] horizontal and vertical
//   optical flow in pixels.
bm_status bm_cpu_vision_flow_tvl1_f32(
    const bm_vision_flow_tvl1_desc *desc, const float *img0, const float *img1,
    float *flow_u_out, float *flow_v_out, const bm_vision_params *params,
    bm_vision_flow_info *info);

// Dense Census + 4/8-path Semi-Global Stereo Matching.
// - img_left, img_right: [batch * height * width] float32 rectified stereo images.
// - disp_out:            [batch * height * width] float32 left-view disparity
//   in [0, num_disparities - 1] (or BM_VISION_DISP_INVALID = -1.0f if rejected).
bm_status bm_cpu_vision_stereo_sgm_f32(
    const bm_vision_stereo_sgm_desc *desc, const float *img_left,
    const float *img_right, float *disp_out, const bm_vision_params *params,
    bm_vision_sgm_info *info);

// Batched 4-point DLT Homography RANSAC + exact 8-DOF Levenberg-Marquardt.
// - pts0, pts1:      [n_corr * 2] (x, y) and (x', y') correspondences.
// - h_out:           [9] row-major 3x3 Homography (||H||_F = 1, canonical sign).
// - inlier_mask_out: optional [n_corr] uint32_t (1 = inlier, 0 = outlier).
bm_status bm_cpu_vision_ransac_homography_f32(
    const bm_vision_ransac_desc *desc, const float *pts0, const float *pts1,
    float *h_out, uint32_t *inlier_mask_out, const bm_vision_params *params,
    bm_vision_ransac_info *info);

// Batched 7-pt / normalized 8-pt Fundamental Matrix RANSAC + exact 7-DOF
// rank-2 manifold Levenberg-Marquardt refinement.
// - pts0, pts1:      [n_corr * 2] (x, y) and (x', y') correspondences.
// - f_out:           [9] row-major 3x3 Fundamental Matrix (det(F) == 0,
//                    ||F||_F = 1, canonical sign).
// - inlier_mask_out: optional [n_corr] uint32_t (1 = inlier, 0 = outlier).
bm_status bm_cpu_vision_ransac_fundamental_f32(
    const bm_vision_ransac_desc *desc, const float *pts0, const float *pts1,
    float *f_out, uint32_t *inlier_mask_out, const bm_vision_params *params,
    bm_vision_ransac_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_vision bm_gpu_vision;

// Creates a thread-safe Metal GPU / whole-machine vision engine context.
// Either or both of device and queue may be NULL; passing both requires
// queue.device == device. Shaders compile at runtime under MTLMathModeSafe
// into a per-device cached MTLLibrary.
bm_status bm_gpu_vision_create(void *device, void *queue, bm_vision_mode mode,
                               bm_gpu_vision **out, char *message,
                               size_t message_size);

// Releases all Metal resources and scratch pools owned by ctx. NULL is a no-op.
void bm_gpu_vision_free(bm_gpu_vision *ctx);

// Configures the GPU workload fraction for BM_VISION_HETERO: gpu_frac in
// (0.0f, 1.0f) pins the split ratio, gpu_frac == 0.0f restores shape-key-aware
// adaptive calibration, and any non-finite or out-of-range value returns
// BM_ERR_ARG.
bm_status bm_gpu_vision_set_split(bm_gpu_vision *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// offsets. Validate all bounds, overlaps, parameters, and pipeline threadgroup
// limits and pre-allocate all scratch BEFORE opening any compute encoder on cb.
// Recycle temporary scratch via a per-slot MTLSharedEvent pool with zero
// completion handlers.
//
// Exact documented output byte lengths (verified with 0xA5 guard canaries
// immediately following off + documented_bytes, including off = 4u):
//   - lk_track_f32_encode:           pts1_out: n_pts * 8 B,
//                                    status_out: n_pts * 4 B,
//                                    err_out (opt): n_pts * 4 B,
//                                    summary_out (opt): 16 B
//   - flow_tvl1_f32_encode:          flow_u_out: batch * H * W * 4 B,
//                                    flow_v_out: batch * H * W * 4 B,
//                                    summary_out (opt): 16 B
//   - stereo_sgm_f32_encode:         disp_out: batch * H * W * 4 B,
//                                    summary_out (opt): 16 B
//   - ransac_homography_f32_encode:  h_out: 36 B,
//                                    inlier_mask_out (opt): n_corr * 4 B,
//                                    summary_out (opt): 16 B
//   - ransac_fundamental_f32_encode: f_out: 36 B,
//                                    inlier_mask_out (opt): n_corr * 4 B,
//                                    summary_out (opt): 16 B

bm_status bm_gpu_vision_lk_track_f32_encode(
    bm_gpu_vision *ctx, void *cb, const bm_vision_lk_desc *desc, void *img0_buf,
    size_t img0_off, void *img1_buf, size_t img1_off, void *pts0_buf,
    size_t pts0_off, void *pts1_init_buf, size_t pts1_init_off,
    void *pts1_out_buf, size_t pts1_out_off, void *status_out_buf,
    size_t status_out_off, void *err_out_buf, size_t err_out_off,
    void *summary_buf, size_t summary_off, const bm_vision_params *params);

bm_status bm_gpu_vision_flow_tvl1_f32_encode(
    bm_gpu_vision *ctx, void *cb, const bm_vision_flow_tvl1_desc *desc,
    void *img0_buf, size_t img0_off, void *img1_buf, size_t img1_off,
    void *flow_u_out_buf, size_t flow_u_out_off, void *flow_v_out_buf,
    size_t flow_v_out_off, void *summary_buf, size_t summary_off,
    const bm_vision_params *params);

bm_status bm_gpu_vision_stereo_sgm_f32_encode(
    bm_gpu_vision *ctx, void *cb, const bm_vision_stereo_sgm_desc *desc,
    void *img_left_buf, size_t img_left_off, void *img_right_buf,
    size_t img_right_off, void *disp_out_buf, size_t disp_out_off,
    void *summary_buf, size_t summary_off, const bm_vision_params *params);

bm_status bm_gpu_vision_ransac_homography_f32_encode(
    bm_gpu_vision *ctx, void *cb, const bm_vision_ransac_desc *desc,
    void *pts0_buf, size_t pts0_off, void *pts1_buf, size_t pts1_off,
    void *h_out_buf, size_t h_out_off, void *inlier_mask_out_buf,
    size_t inlier_mask_out_off, void *summary_buf, size_t summary_off,
    const bm_vision_params *params);

bm_status bm_gpu_vision_ransac_fundamental_f32_encode(
    bm_gpu_vision *ctx, void *cb, const bm_vision_ransac_desc *desc,
    void *pts0_buf, size_t pts0_off, void *pts1_buf, size_t pts1_off,
    void *f_out_buf, size_t f_out_off, void *inlier_mask_out_buf,
    size_t inlier_mask_out_off, void *summary_buf, size_t summary_off,
    const bm_vision_params *params);

// Synchronous operations honoring ctx's configured bm_vision_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active buffer
// slot under BM_VISION_CPU and BM_VISION_HETERO with BM_ERR_ARG; support
// MTLStorageModePrivate cleanly under BM_VISION_GPU and BM_VISION_AUTO
// (including minimal edge shapes without CPU shortcutting). Thread-safe for
// concurrent callers sharing ctx.

bm_status bm_gpu_vision_lk_track_f32(
    bm_gpu_vision *ctx, const bm_vision_lk_desc *desc, void *img0_buf,
    void *img1_buf, void *pts0_buf, void *pts1_init_buf, void *pts1_out_buf,
    void *status_out_buf, void *err_out_buf, const bm_vision_params *params,
    bm_vision_lk_info *info);

bm_status bm_gpu_vision_flow_tvl1_f32(
    bm_gpu_vision *ctx, const bm_vision_flow_tvl1_desc *desc, void *img0_buf,
    void *img1_buf, void *flow_u_out_buf, void *flow_v_out_buf,
    const bm_vision_params *params, bm_vision_flow_info *info);

bm_status bm_gpu_vision_stereo_sgm_f32(
    bm_gpu_vision *ctx, const bm_vision_stereo_sgm_desc *desc,
    void *img_left_buf, void *img_right_buf, void *disp_out_buf,
    const bm_vision_params *params, bm_vision_sgm_info *info);

bm_status bm_gpu_vision_ransac_homography_f32(
    bm_gpu_vision *ctx, const bm_vision_ransac_desc *desc, void *pts0_buf,
    void *pts1_buf, void *h_out_buf, void *inlier_mask_out_buf,
    const bm_vision_params *params, bm_vision_ransac_info *info);

bm_status bm_gpu_vision_ransac_fundamental_f32(
    bm_gpu_vision *ctx, const bm_vision_ransac_desc *desc, void *pts0_buf,
    void *pts1_buf, void *f_out_buf, void *inlier_mask_out_buf,
    const bm_vision_params *params, bm_vision_ransac_info *info);

#ifdef __cplusplus
}
#endif

#endif
