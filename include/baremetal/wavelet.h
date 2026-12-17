// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_WAVELET_H
#define BAREMETAL_WAVELET_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal multi-level Wavelet Lifting (1D / 2D / 3D DWT &
// IDWT), single-command-buffer wavelet denoising (VisuShrink, BayesShrink,
// SureShrink), and Compressive Sensing MRI (CS-MRI) FISTA reconstruction
// engine across 10-core normal-mode ARM64 NEON CPU, runtime-compiled Metal GPU
// (MTLMathModeSafe), and zero-copy unified-memory concurrent GPU + CPU
// execution (zero Apple compute framework dependencies):
//
//   1. Exact lifting-scheme 1D & 2D multi-level DWT / IDWT supporting Haar,
//      Cohen-Daubechies-Feauveau 5/3 (CDF53), Cohen-Daubechies-Feauveau 9/7
//      (CDF97), and Daubechies-4 (DB4) with whole-sample symmetric (SYMMETRIC)
//      and periodic (PERIODIC) boundaries across arbitrary levels >= 1 and
//      non-power-of-two / odd dimensions. Supports both out-of-place and exact
//      in-place execution.
//   2. Separable 3D volumetric multi-level DWT / IDWT over [batch, D, H, W]
//      fusing XY tile lifting in Metal threadgroup SRAM with coalesced Z-pencil
//      lifting inside one MTLCommandBuffer, plus 128-byte cache-line-disjoint
//      Z-slab / Y-slab concurrent HETERO execution.
//   3. Single-command-buffer 2D multi-level wavelet denoising chaining fused
//      tile 2D DWT -> exact radix-histogram MAD noise estimation
//      (sigma = median(|HH1|) / 0.6745) + Fixed / VisuShrink / BayesShrink /
//      SureShrink soft/hard/Garrote thresholding -> fused tile 2D IDWT.
//   4. Single-command-buffer Compressive Sensing MRI (CS-MRI) reconstruction
//      solving:
//          min_x 0.5 ||M F x - y||_2^2 + lambda_w ||W_detail x||_1
//                + lambda_tv TV(x)
//      via Nesterov-accelerated FISTA over complex 2D k-space acquisitions
//      y = M * F(x), where F is the normalized 2D DFT scaled by 1/sqrt(H * W)
//      and x, y are interleaved float32 complex arrays [batch, H, W, 2].
//
// Subband memory layout (Mallat dyadic pyramid, row-major float32):
//   - 1D [batch, N]: at level l (active length L_l, starting L_0 = N),
//     low-pass occupies [0 .. nL-1] with nL = (L_l + 1) / 2 and high-pass
//     occupies [nL .. L_l-1] with nH = L_l / 2; level l+1 recurses on [0..nL-1].
//   - 2D [batch, H, W]: at level l (active top-left H_l x W_l inside stride W),
//     rows split at nextW = (W_l + 1) / 2 and columns split at
//     nextH = (H_l + 1) / 2 into LL (top-left), LH (top-right), HL
//     (bottom-left), and HH (bottom-right); level l+1 recurses on LL.
//   - 3D [batch, D, H, W]: at level l (active D_l x H_l x W_l inside D x H x W),
//     XY planes lift first, followed by Z pencils; level l+1 recurses on the
//     LLL octant [0..nextD-1] x [0..nextH-1] x [0..nextW-1].

#define BM_WAVELET_MAX_THREADS 16u
#define BM_WAVELET_MAX_LEVELS 20u

// Exact documented summary buffer sizes (float32 counts) for composable
// single-command-buffer _encode APIs. Every summary writes an unambiguous
// status code at summary_out[3]:
//   0.0f = OK
//   1.0f = non-finite input or intermediate (BM_ERR_NONFINITE)
//   2.0f = out-of-range value or invalid mask/parameter (BM_ERR_RANGE)
#define BM_WAVELET_DWT_SUMMARY_FLOATS 4u
#define BM_WAVELET_DENOISE_SUMMARY_FLOATS 4u
#define BM_WAVELET_CS_MRI_SUMMARY_FLOATS 4u

// Execution placement for bm_gpu_wavelet.
typedef enum bm_wavelet_mode {
    BM_WAVELET_AUTO = 0,
    BM_WAVELET_GPU = 1,
    BM_WAVELET_CPU = 2,
    BM_WAVELET_HETERO = 3
} bm_wavelet_mode;

// Supported lifting-scheme wavelet families.
typedef enum bm_wavelet_family {
    BM_WAVELET_HAAR = 0,
    BM_WAVELET_CDF53 = 1,
    BM_WAVELET_CDF97 = 2,
    BM_WAVELET_DB4 = 3
} bm_wavelet_family;

// Boundary extension policy.
typedef enum bm_wavelet_boundary {
    BM_WAVELET_SYMMETRIC = 0,
    BM_WAVELET_PERIODIC = 1
} bm_wavelet_boundary;

// Shrinkage nonlinearity for wavelet denoising.
typedef enum bm_wavelet_thresh_mode {
    BM_WAVELET_THRESH_SOFT = 0,
    BM_WAVELET_THRESH_HARD = 1,
    BM_WAVELET_THRESH_GARROTE = 2
} bm_wavelet_thresh_mode;

// Threshold selection policy for wavelet denoising.
typedef enum bm_wavelet_shrink_rule {
    BM_WAVELET_SHRINK_FIXED = 0,
    BM_WAVELET_SHRINK_VISUSHRINK = 1,
    BM_WAVELET_SHRINK_BAYESSHRINK = 2,
    BM_WAVELET_SHRINK_SURESHRINK = 3
} bm_wavelet_shrink_rule;

// Operation flags.
enum {
    // Also apply L1 soft-thresholding to the coarsest LL subband in CS-MRI.
    BM_WAVELET_CS_MRI_THRESH_LL = 1u << 0,
    // Project imaginary part to zero after each CS-MRI proximal step.
    BM_WAVELET_CS_MRI_REAL_PROJ = 1u << 1
};

// Per-call threading and flags controls. Passing NULL selects defaults
// (threads = 0 = all performance cores, flags = 0).
typedef struct bm_wavelet_params {
    uint32_t threads;
    uint32_t flags;
} bm_wavelet_params;

// ---------------------------------------------------------------------------
// Transform, Denoiser, and CS-MRI Descriptors
// ---------------------------------------------------------------------------

typedef struct bm_wavelet_1d_desc {
    uint32_t batch;
    uint32_t n;
    uint32_t levels;
    bm_wavelet_family family;
    bm_wavelet_boundary boundary;
    uint32_t flags;
} bm_wavelet_1d_desc;

typedef struct bm_wavelet_2d_desc {
    uint32_t batch;
    uint32_t height;
    uint32_t width;
    uint32_t levels;
    bm_wavelet_family family;
    bm_wavelet_boundary boundary;
    uint32_t flags;
} bm_wavelet_2d_desc;

typedef struct bm_wavelet_3d_desc {
    uint32_t batch;
    uint32_t depth;
    uint32_t height;
    uint32_t width;
    uint32_t levels;
    bm_wavelet_family family;
    bm_wavelet_boundary boundary;
    uint32_t flags;
} bm_wavelet_3d_desc;

// Multi-level 2D wavelet denoiser descriptor.
// - When rule == BM_WAVELET_SHRINK_FIXED, `threshold` (>= 0) is applied
//   directly to all detail subbands (LH, HL, HH) across all levels.
// - For VISUSHRINK, BAYESSHRINK, and SURESHRINK: when `sigma_override > 0.0f`,
//   uses `sigma_override` directly; when `sigma_override == 0.0f`, estimates
//   noise standard deviation per image via sigma = median(|HH1|) / 0.6745.
typedef struct bm_wavelet_denoise_2d_desc {
    uint32_t batch;
    uint32_t height;
    uint32_t width;
    uint32_t levels;
    bm_wavelet_family family;
    bm_wavelet_boundary boundary;
    bm_wavelet_thresh_mode thresh_mode;
    bm_wavelet_shrink_rule rule;
    float threshold;
    float sigma_override;
    uint32_t flags;
} bm_wavelet_denoise_2d_desc;

// Undersampled 2D Compressive Sensing MRI (FISTA) descriptor.
// - height and width must be powers of two in [8, 2048].
// - kspace_in and x_out have layout [batch, height, width, 2] float32
//   (interleaved {re, im}). mask has layout [height, width] float32 with
//   entries in [0, 1].
// - step_size == 0.0f selects default 1.0f (exact 1/L for normalized DFT).
// - tv_iters == 0 selects default 4 when lambda_tv > 0.0f, or 0 otherwise.
typedef struct bm_wavelet_cs_mri_desc {
    uint32_t batch;
    uint32_t height;
    uint32_t width;
    uint32_t levels;
    bm_wavelet_family family;
    bm_wavelet_boundary boundary;
    uint32_t max_iters;
    uint32_t tv_iters;
    float lambda_w;
    float lambda_tv;
    float step_size;
    uint32_t flags;
} bm_wavelet_cs_mri_desc;

// Optional diagnostics populated when info != NULL. Pass NULL on hot GPU paths
// to use MTLSharedEvent spin waits without GPU timestamp readbacks.
typedef struct bm_wavelet_info {
    double gpu_ns;
} bm_wavelet_info;

typedef struct bm_wavelet_denoise_info {
    double sigma_est;
    double mean_threshold;
    double zero_frac;
    double gpu_ns;
} bm_wavelet_denoise_info;

typedef struct bm_wavelet_cs_mri_info {
    double obj_init;
    double obj_final;
    uint32_t iters_done;
    double gpu_ns;
} bm_wavelet_cs_mri_info;

// ---------------------------------------------------------------------------
// Pure Descriptor Validators & Level Helpers
// ---------------------------------------------------------------------------

// Maximum number of dyadic levels supported for a 1D dimension of length `len`
// (count of steps where active length stays >= 2, capped at
// BM_WAVELET_MAX_LEVELS). Returns 0 for len < 2.
uint32_t bm_wavelet_max_levels(uint32_t len);

bm_status bm_wavelet_params_check(const bm_wavelet_params *params,
                                  uint32_t allowed_flags);
bm_status bm_wavelet_1d_desc_check(const bm_wavelet_1d_desc *desc);
bm_status bm_wavelet_2d_desc_check(const bm_wavelet_2d_desc *desc);
bm_status bm_wavelet_3d_desc_check(const bm_wavelet_3d_desc *desc);
bm_status bm_wavelet_denoise_2d_desc_check(
    const bm_wavelet_denoise_2d_desc *desc);
bm_status bm_wavelet_cs_mri_desc_check(const bm_wavelet_cs_mri_desc *desc);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// DWT/IDWT/denoise support both out-of-place and exact in-place (in == out);
// partial byte-range overlap returns BM_ERR_ARG.
// ---------------------------------------------------------------------------

bm_status bm_cpu_wavelet_dwt_1d_f32(const bm_wavelet_1d_desc *desc,
                                    const float *in, float *out,
                                    const bm_wavelet_params *params,
                                    bm_wavelet_info *info);

bm_status bm_cpu_wavelet_idwt_1d_f32(const bm_wavelet_1d_desc *desc,
                                     const float *in, float *out,
                                     const bm_wavelet_params *params,
                                     bm_wavelet_info *info);

bm_status bm_cpu_wavelet_dwt_2d_f32(const bm_wavelet_2d_desc *desc,
                                    const float *in, float *out,
                                    const bm_wavelet_params *params,
                                    bm_wavelet_info *info);

bm_status bm_cpu_wavelet_idwt_2d_f32(const bm_wavelet_2d_desc *desc,
                                     const float *in, float *out,
                                     const bm_wavelet_params *params,
                                     bm_wavelet_info *info);

bm_status bm_cpu_wavelet_dwt_3d_f32(const bm_wavelet_3d_desc *desc,
                                    const float *in, float *out,
                                    const bm_wavelet_params *params,
                                    bm_wavelet_info *info);

bm_status bm_cpu_wavelet_idwt_3d_f32(const bm_wavelet_3d_desc *desc,
                                     const float *in, float *out,
                                     const bm_wavelet_params *params,
                                     bm_wavelet_info *info);

bm_status bm_cpu_wavelet_denoise_2d_f32(const bm_wavelet_denoise_2d_desc *desc,
                                        const float *in, float *out,
                                        const bm_wavelet_params *params,
                                        bm_wavelet_denoise_info *info);

// x_init is optional (NULL starts from zero-filled adjoint F^*(M * y)); exact
// in-place x_init == x_out is allowed, while x_out overlapping kspace_in or
// mask returns BM_ERR_ARG.
bm_status bm_cpu_wavelet_cs_mri_f32(const bm_wavelet_cs_mri_desc *desc,
                                    const float *kspace_in, const float *mask,
                                    const float *x_init, float *x_out,
                                    const bm_wavelet_params *params,
                                    bm_wavelet_cs_mri_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Wavelet Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_wavelet bm_gpu_wavelet;

// Creates a thread-safe Metal GPU / whole-machine wavelet engine context.
// Either or both of device and queue may be NULL; passing both requires
// queue.device == device. Shaders compile at runtime under MTLMathModeSafe
// into a per-device cached MTLLibrary.
bm_status bm_gpu_wavelet_create(void *device, void *queue, bm_wavelet_mode mode,
                                bm_gpu_wavelet **out, char *message,
                                size_t message_size);

// Releases all Metal resources and scratch pools owned by ctx. NULL is a no-op.
void bm_gpu_wavelet_free(bm_gpu_wavelet *ctx);

// Configures the GPU workload fraction for BM_WAVELET_HETERO: gpu_frac in
// (0.0f, 1.0f) pins the split ratio, gpu_frac == 0.0f restores shape-key-aware
// adaptive calibration, and any non-finite or out-of-range value returns
// BM_ERR_ARG.
bm_status bm_gpu_wavelet_set_split(bm_gpu_wavelet *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// offsets. Validate all bounds, overlaps, parameters, and pipeline threadgroup
// limits and pre-allocate all scratch BEFORE opening any compute encoder on cb.
// Recycle temporary scratch via a per-slot MTLSharedEvent pool with zero
// completion handlers.
//
// Exact documented output byte lengths (verified with 0xA5 guard canaries
// immediately following off + documented_bytes, including off = 4u):
//   - dwt_1d / idwt_1d:
//       out_buf: batch * n * 4, summary_buf (opt): 16 B
//   - dwt_2d / idwt_2d / denoise_2d:
//       out_buf: batch * height * width * 4, summary_buf (opt): 16 B
//   - dwt_3d / idwt_3d:
//       out_buf: batch * depth * height * width * 4, summary_buf (opt): 16 B
//   - cs_mri:
//       x_out_buf: batch * height * width * 8, summary_buf (opt): 16 B

bm_status bm_gpu_wavelet_dwt_1d_f32_encode(
    bm_gpu_wavelet *ctx, void *cb, const bm_wavelet_1d_desc *desc, void *in_buf,
    size_t in_off, void *out_buf, size_t out_off, void *summary_buf,
    size_t summary_off, const bm_wavelet_params *params);

bm_status bm_gpu_wavelet_idwt_1d_f32_encode(
    bm_gpu_wavelet *ctx, void *cb, const bm_wavelet_1d_desc *desc, void *in_buf,
    size_t in_off, void *out_buf, size_t out_off, void *summary_buf,
    size_t summary_off, const bm_wavelet_params *params);

bm_status bm_gpu_wavelet_dwt_2d_f32_encode(
    bm_gpu_wavelet *ctx, void *cb, const bm_wavelet_2d_desc *desc, void *in_buf,
    size_t in_off, void *out_buf, size_t out_off, void *summary_buf,
    size_t summary_off, const bm_wavelet_params *params);

bm_status bm_gpu_wavelet_idwt_2d_f32_encode(
    bm_gpu_wavelet *ctx, void *cb, const bm_wavelet_2d_desc *desc, void *in_buf,
    size_t in_off, void *out_buf, size_t out_off, void *summary_buf,
    size_t summary_off, const bm_wavelet_params *params);

bm_status bm_gpu_wavelet_dwt_3d_f32_encode(
    bm_gpu_wavelet *ctx, void *cb, const bm_wavelet_3d_desc *desc, void *in_buf,
    size_t in_off, void *out_buf, size_t out_off, void *summary_buf,
    size_t summary_off, const bm_wavelet_params *params);

bm_status bm_gpu_wavelet_idwt_3d_f32_encode(
    bm_gpu_wavelet *ctx, void *cb, const bm_wavelet_3d_desc *desc, void *in_buf,
    size_t in_off, void *out_buf, size_t out_off, void *summary_buf,
    size_t summary_off, const bm_wavelet_params *params);

bm_status bm_gpu_wavelet_denoise_2d_f32_encode(
    bm_gpu_wavelet *ctx, void *cb, const bm_wavelet_denoise_2d_desc *desc,
    void *in_buf, size_t in_off, void *out_buf, size_t out_off,
    void *summary_buf, size_t summary_off, const bm_wavelet_params *params);

bm_status bm_gpu_wavelet_cs_mri_f32_encode(
    bm_gpu_wavelet *ctx, void *cb, const bm_wavelet_cs_mri_desc *desc,
    void *kspace_buf, size_t kspace_off, void *mask_buf, size_t mask_off,
    void *x_init_buf, size_t x_init_off, void *x_out_buf, size_t x_out_off,
    void *summary_buf, size_t summary_off, const bm_wavelet_params *params);

// Synchronous operations honoring ctx's configured bm_wavelet_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_WAVELET_CPU and BM_WAVELET_HETERO with BM_ERR_ARG;
// support MTLStorageModePrivate cleanly under BM_WAVELET_GPU and
// BM_WAVELET_AUTO (including minimal 1-item edge shapes without CPU
// shortcutting). Thread-safe for concurrent callers sharing ctx.

bm_status bm_gpu_wavelet_dwt_1d_f32(bm_gpu_wavelet *ctx,
                                    const bm_wavelet_1d_desc *desc,
                                    void *in_buf, void *out_buf,
                                    const bm_wavelet_params *params,
                                    bm_wavelet_info *info);

bm_status bm_gpu_wavelet_idwt_1d_f32(bm_gpu_wavelet *ctx,
                                     const bm_wavelet_1d_desc *desc,
                                     void *in_buf, void *out_buf,
                                     const bm_wavelet_params *params,
                                     bm_wavelet_info *info);

bm_status bm_gpu_wavelet_dwt_2d_f32(bm_gpu_wavelet *ctx,
                                    const bm_wavelet_2d_desc *desc,
                                    void *in_buf, void *out_buf,
                                    const bm_wavelet_params *params,
                                    bm_wavelet_info *info);

bm_status bm_gpu_wavelet_idwt_2d_f32(bm_gpu_wavelet *ctx,
                                     const bm_wavelet_2d_desc *desc,
                                     void *in_buf, void *out_buf,
                                     const bm_wavelet_params *params,
                                     bm_wavelet_info *info);

bm_status bm_gpu_wavelet_dwt_3d_f32(bm_gpu_wavelet *ctx,
                                    const bm_wavelet_3d_desc *desc,
                                    void *in_buf, void *out_buf,
                                    const bm_wavelet_params *params,
                                    bm_wavelet_info *info);

bm_status bm_gpu_wavelet_idwt_3d_f32(bm_gpu_wavelet *ctx,
                                     const bm_wavelet_3d_desc *desc,
                                     void *in_buf, void *out_buf,
                                     const bm_wavelet_params *params,
                                     bm_wavelet_info *info);

bm_status bm_gpu_wavelet_denoise_2d_f32(bm_gpu_wavelet *ctx,
                                        const bm_wavelet_denoise_2d_desc *desc,
                                        void *in_buf, void *out_buf,
                                        const bm_wavelet_params *params,
                                        bm_wavelet_denoise_info *info);

bm_status bm_gpu_wavelet_cs_mri_f32(bm_gpu_wavelet *ctx,
                                    const bm_wavelet_cs_mri_desc *desc,
                                    void *kspace_buf, void *mask_buf,
                                    void *x_init_buf, void *x_out_buf,
                                    const bm_wavelet_params *params,
                                    bm_wavelet_cs_mri_info *info);

#ifdef __cplusplus
}
#endif

#endif
