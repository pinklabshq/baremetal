// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_TOMO_H
#define BAREMETAL_TOMO_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Computed Tomography (CT) and Inverse Radon
// Reconstruction engine across 10-core normal-mode ARM64 NEON CPU, runtime-
// compiled Metal GPU (MTLMathModeSafe), and zero-copy unified-memory
// concurrent GPU + CPU execution (zero Apple compute framework dependencies):
//   1. 2D Parallel-Beam Radon Forward Projection (ray-driven bilinear line
//      integrals with fixed step ds and exact clipping to [0, W-1] x [0, H-1]).
//   2. 2D Parallel-Beam Exact Adjoint Backprojection R^T (pixel-driven gather
//      matching R to machine precision with optional baremetal FFT ramp filter)
//      and Filtered Back-Projection (FBP, baremetal zero-padded radix-2/4 real
//      FFT ramp filter + pixel-driven linear backprojection in one command
//      buffer).
//   3. Single-Command-Buffer Iterative Algebraic Reconstruction (SIRT and
//      ordered-subset OS-SART with exact D_row / D_col normalization and box
//      constraints).
//   4. 3D Circular Cone-Beam Feldkamp-Davis-Kress (FDK) Reconstruction (cosine
//      cone-weighting + baremetal horizontal FFT ramp filter + 1/U^2 distance-
//      weighted 3D voxel-driven bilinear cone-beam backprojection with whole-
//      machine Z-slice splitting).
//   5. Single-Command-Buffer 2D/3D Isotropic Total-Variation (TV) Chambolle-
//      Pock Primal-Dual Denoising.

#define BM_TOMO_MAX_THREADS 16u
#define BM_TOMO_MAX_DET 65536u
#define BM_TOMO_MAX_SUBSETS 64u

// Exact byte sizes written to output buffers by composable _encode APIs
// (verified with 0xA5 guard canaries immediately following documented bytes):
//   - radon2d_f32_encode:    batch * n_angles * n_det * 4
//   - backproj2d_f32_encode: batch * height * width * 4
//   - fbp2d_f32_encode:      batch * height * width * 4
//   - sirt2d_f32_encode:     batch * height * width * 4
//   - fdk3d_f32_encode:      nz * ny * nx * 4
//   - tv_denoise_f32_encode: batch * nz * ny * nx * 4
#define BM_TOMO_F32_BYTES 4u

typedef enum bm_tomo_mode {
    BM_TOMO_AUTO = 0,
    BM_TOMO_GPU = 1,
    BM_TOMO_CPU = 2,
    BM_TOMO_HETERO = 3
} bm_tomo_mode;

// Frequency-domain ramp filter window for 2D FBP, filtered backprojection, and
// 3D cone-beam FDK. Applied via zero-padded power-of-2 radix-2/4 real FFT of
// length bm_tomo_filter_fft_len(n_det).
typedef enum bm_tomo_filter {
    BM_TOMO_FILTER_NONE = 0,
    BM_TOMO_FILTER_RAM_LAK = 1,
    BM_TOMO_FILTER_SHEPP_LOGAN = 2,
    BM_TOMO_FILTER_COSINE = 3,
    BM_TOMO_FILTER_HAMMING = 4,
    BM_TOMO_FILTER_HANN = 5
} bm_tomo_filter;

// ---------------------------------------------------------------------------
// 1. 2D Parallel-Beam Radon Forward Projection Descriptor
// ---------------------------------------------------------------------------
// Layouts (row-major float32):
//   img[batch * height * width]          [b][y][x]
//   theta[n_angles]                      projection angles in radians
//   sino[batch * n_angles * n_det]       [b][a][u]
//
// Geometry:
//   Pixel center:  cx = 0.5 * (width - 1), cy = 0.5 * (height - 1)
//   Detector bin:  cd = 0.5 * (n_det - 1) + det_offset
//   Signed offset: t_u = (u - cd) * (det_pitch / pix_size)  (in pixel widths)
//   Ray sample k:  s_k = k * (ds / pix_size)
//                  px = cx + t_u * cos(theta[a]) - s_k * sin(theta[a])
//                  py = cy + t_u * sin(theta[a]) + s_k * cos(theta[a])
//   Sum over ray samples intersecting the zero-padded bilinear support
//   (-1, width) x (-1, height) (zero outside [0, width-1] x [0, height-1]):
//                  sino[b, a, u] = ds * sum_k bilinear_zero(img[b], px, py)

typedef struct bm_tomo_radon2d_desc {
    uint32_t batch;
    uint32_t height;
    uint32_t width;
    uint32_t n_angles;
    uint32_t n_det;
    float pix_size;
    float det_pitch;
    float det_offset;
    float ds;
} bm_tomo_radon2d_desc;

// ---------------------------------------------------------------------------
// 2. 2D Parallel-Beam Adjoint Backprojection & FBP Descriptors
// ---------------------------------------------------------------------------
// Adjoint backprojection (bm_{cpu,gpu}_tomo_backproj2d_f32):
//   When filter == BM_TOMO_FILTER_NONE, evaluates the exact algebraic adjoint
//   R^T of bm_{cpu,gpu}_tomo_radon2d_f32 so <R x, y> == <x, R^T y> to machine
//   precision across arbitrary shapes, angles, det_pitch, det_offset, and ds.
//   When filter != BM_TOMO_FILTER_NONE, applies the frequency-domain ramp
//   filter (cutoff in (0, 1], 0 -> 1.0) to each sinogram row before R^T.
//
// Filtered Back-Projection (bm_{cpu,gpu}_tomo_fbp2d_f32):
//   Applies the baremetal zero-padded radix-2/4 real FFT ramp filter to each
//   sinogram row and chains pixel-driven linear detector backprojection inside
//   one command buffer:
//     u_f = ((x - cx) * cos(th) + (y - cy) * sin(th)) * (pix_size / det_pitch)
//           + cd
//     img[b, y, x] = scale * sum_a lerp(sino_filt[b, a], u_f)
//   where scale defaults to pi / n_angles when bp_scale == 0.0f.

typedef struct bm_tomo_backproj2d_desc {
    bm_tomo_radon2d_desc geom;
    bm_tomo_filter filter;
    float cutoff;
} bm_tomo_backproj2d_desc;

typedef struct bm_tomo_fbp2d_desc {
    bm_tomo_radon2d_desc geom;
    bm_tomo_filter filter;
    float cutoff;
    float bp_scale;
} bm_tomo_fbp2d_desc;

// ---------------------------------------------------------------------------
// 3. 2D Iterative Algebraic Reconstruction (SIRT / OS-SART) Descriptor
// ---------------------------------------------------------------------------
// Chains n_iters sweeps (each sweeping s = 0 .. n_subsets - 1 over strided
// angular subsets a = s, s + n_subsets, ...) inside one command buffer:
//   D_row[a, u]    = 1 / max((R * 1)[a, u], 0.05 * ds)
//   D_col[s, y, x] = 1 / max((R_s^T * 1)[y, x], 0.05 * ds)
//   x_{k+1} = clamp(x_k + omega * D_col_s * R_s^T (D_row * (b - R_s x_k)),
//                   box_lo, box_hi)
// n_subsets == 1 selects pure SIRT (Landweber with diagonal preconditioning);
// n_subsets > 1 selects ordered-subset OS-SART. When init_zero != 0, starts
// from x_0 = clamp(0, box_lo, box_hi); otherwise warm-starts from img_io.

typedef struct bm_tomo_sirt2d_desc {
    bm_tomo_radon2d_desc geom;
    uint32_t n_iters;
    uint32_t n_subsets;
    float omega;
    float box_lo;
    float box_hi;
    uint32_t init_zero;
} bm_tomo_sirt2d_desc;

// ---------------------------------------------------------------------------
// 4. 3D Circular Cone-Beam FDK Backprojection Descriptor
// ---------------------------------------------------------------------------
// Layouts (row-major float32):
//   proj[n_angles * det_v * det_u]  [a][iv][iu]
//   theta[n_angles]                 gantry angles in radians
//   vol[nz * ny * nx]               [iz][iy][ix]
//
// Circular cone-beam geometry:
//   Source at S(beta) = (sid * cos(beta), sid * sin(beta), 0),
//   detector axis e_u = (-sin(beta), cos(beta), 0), e_v = (0, 0, 1).
//   Step 1: cosine weight p_w(a,iv,iu) = proj * sdd / sqrt(sdd^2 + u^2 + v^2).
//   Step 2: 1D horizontal ramp filter along iu with effective isocenter pitch
//           det_u_pitch * (sid / sdd).
//   Step 3: 3D voxel-driven bilinear backprojection:
//     U = 1 - (X * cos(beta) + Y * sin(beta)) / sid
//     u_phys = (sdd / (sid * U)) * (-X * sin(beta) + Y * cos(beta))
//     v_phys = (sdd / (sid * U)) * Z
//     vol[iz, iy, ix] = scale * sum_a (1 / U^2) * bilinear(p_filt[a], u_f, v_f)
//   where scale defaults to pi / n_angles when bp_scale == 0.0f.

typedef struct bm_tomo_fdk3d_desc {
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t n_angles;
    uint32_t det_u;
    uint32_t det_v;
    float sid;
    float sdd;
    float det_u_pitch;
    float det_v_pitch;
    float det_u_offset;
    float det_v_offset;
    float vox_x;
    float vox_y;
    float vox_z;
    bm_tomo_filter filter;
    float cutoff;
    float bp_scale;
} bm_tomo_fdk3d_desc;

// ---------------------------------------------------------------------------
// 5. 2D/3D Isotropic Total-Variation (TV) Chambolle-Pock Denoising Descriptor
// ---------------------------------------------------------------------------
// Solves min_u 0.5 * ||u - f||_2^2 + lambda * sum ||grad u||_2 via n_iters
// Chambolle-Pock primal-dual iterations (set nz == 1 for 2D images):
//   L^2 = 4 * ((nx > 1) + (ny > 1) + (nz > 1))
//   p^{k+1} = proj_{||.||_2 <= lambda}(p^k + sigma_k * grad(u_bar^k))
//   u^{k+1} = (u^k + tau_k * div(p^{k+1}) + tau_k * f) / (1 + tau_k)
//   u_bar^{k+1} = u^{k+1} + theta_k * (u^{k+1} - u^k)
// When tau == 0.0f or sigma == 0.0f, selects stable defaults tau = sigma =
// 0.99 / sqrt(L^2) (and theta = 1.0f when theta == 0.0f). When accelerated != 0
// and tau/sigma are positive (or defaulted), applies Chambolle-Pock Algorithm 2
// strong-convexity acceleration: theta_k = 1 / sqrt(1 + 2 * tau_k),
// tau_{k+1} = theta_k * tau_k, sigma_{k+1} = sigma_k / theta_k.

typedef struct bm_tomo_tv_desc {
    uint32_t batch;
    uint32_t nz;
    uint32_t ny;
    uint32_t nx;
    uint32_t n_iters;
    float lambda;
    float tau;
    float sigma;
    float theta;
    uint32_t accelerated;
} bm_tomo_tv_desc;

// Pure descriptor validation and sizing helpers.
uint32_t bm_tomo_filter_fft_len(uint32_t n_det);
bm_status bm_tomo_radon2d_desc_check(const bm_tomo_radon2d_desc *desc);
bm_status bm_tomo_backproj2d_desc_check(const bm_tomo_backproj2d_desc *desc);
bm_status bm_tomo_fbp2d_desc_check(const bm_tomo_fbp2d_desc *desc);
bm_status bm_tomo_sirt2d_desc_check(const bm_tomo_sirt2d_desc *desc);
bm_status bm_tomo_fdk3d_desc_check(const bm_tomo_fdk3d_desc *desc);
bm_status bm_tomo_tv_desc_check(const bm_tomo_tv_desc *desc);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Normal-Mode ARM64 NEON)
// threads == 0 selects automatic P-core sizing; threads > BM_TOMO_MAX_THREADS
// returns BM_ERR_RANGE. Safe for concurrent callers on disjoint outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_tomo_radon2d_f32(const bm_tomo_radon2d_desc *desc,
                                  const float *img, const float *theta,
                                  float *sino_out, uint32_t threads);

bm_status bm_cpu_tomo_backproj2d_f32(const bm_tomo_backproj2d_desc *desc,
                                     const float *sino, const float *theta,
                                     float *img_out, uint32_t threads);

bm_status bm_cpu_tomo_fbp2d_f32(const bm_tomo_fbp2d_desc *desc,
                                const float *sino, const float *theta,
                                float *img_out, uint32_t threads);

bm_status bm_cpu_tomo_sirt2d_f32(const bm_tomo_sirt2d_desc *desc,
                                 const float *sino, const float *theta,
                                 float *img_io, uint32_t threads);

bm_status bm_cpu_tomo_fdk3d_f32(const bm_tomo_fdk3d_desc *desc,
                                const float *proj, const float *theta,
                                float *vol_out, uint32_t threads);

bm_status bm_cpu_tomo_tv_denoise_f32(const bm_tomo_tv_desc *desc,
                                     const float *f_in, float *u_out,
                                     uint32_t threads);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Tomography Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_tomo bm_gpu_tomo;

// Creates a thread-safe Metal GPU and whole-machine tomography engine.
// Either or both of device and queue may be NULL; passing both requires
// queue.device == device (else BM_ERR_ARG). Shaders compile at runtime under
// MTLMathModeSafe into a per-device cached MTLLibrary.
bm_status bm_gpu_tomo_create(void *device, void *queue, bm_tomo_mode mode,
                             bm_gpu_tomo **out, char *message,
                             size_t message_size);

// Releases all Metal resources and scratch pools owned by eng. Accepts NULL.
void bm_gpu_tomo_free(bm_gpu_tomo *eng);

// Configures the GPU work fraction for BM_TOMO_HETERO: gpu_frac in (0.0f, 1.0f)
// pins the split ratio, gpu_frac == 0.0f restores automatic adaptive balancing,
// and any non-finite or out-of-range value returns BM_ERR_ARG.
bm_status bm_gpu_tomo_set_split(bm_gpu_tomo *eng, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte aligned
// offsets. Validate all descriptors, bounds, overlaps, threadgroup limits, and
// pre-allocate all scratch BEFORE opening any compute encoder; recycle scratch
// via a per-slot MTLSharedEvent pool with zero completion handlers.

bm_status bm_gpu_tomo_radon2d_f32_encode(
    bm_gpu_tomo *eng, void *command_buffer, const bm_tomo_radon2d_desc *desc,
    void *img_buf, size_t img_off, void *theta_buf, size_t theta_off,
    void *sino_buf, size_t sino_off);

bm_status bm_gpu_tomo_backproj2d_f32_encode(
    bm_gpu_tomo *eng, void *command_buffer, const bm_tomo_backproj2d_desc *desc,
    void *sino_buf, size_t sino_off, void *theta_buf, size_t theta_off,
    void *img_buf, size_t img_off);

bm_status bm_gpu_tomo_fbp2d_f32_encode(
    bm_gpu_tomo *eng, void *command_buffer, const bm_tomo_fbp2d_desc *desc,
    void *sino_buf, size_t sino_off, void *theta_buf, size_t theta_off,
    void *img_buf, size_t img_off);

bm_status bm_gpu_tomo_sirt2d_f32_encode(
    bm_gpu_tomo *eng, void *command_buffer, const bm_tomo_sirt2d_desc *desc,
    void *sino_buf, size_t sino_off, void *theta_buf, size_t theta_off,
    void *img_io_buf, size_t img_io_off);

bm_status bm_gpu_tomo_fdk3d_f32_encode(
    bm_gpu_tomo *eng, void *command_buffer, const bm_tomo_fdk3d_desc *desc,
    void *proj_buf, size_t proj_off, void *theta_buf, size_t theta_off,
    void *vol_buf, size_t vol_off);

bm_status bm_gpu_tomo_tv_denoise_f32_encode(
    bm_gpu_tomo *eng, void *command_buffer, const bm_tomo_tv_desc *desc,
    void *f_buf, size_t f_off, void *u_buf, size_t u_off);

// Blocking execution APIs honoring the mode chosen at bm_gpu_tomo_create.
// Strictly reject MTLStorageModePrivate buffers (BM_ERR_ARG) on every active
// buffer slot when mode is BM_TOMO_CPU or BM_TOMO_HETERO; BM_TOMO_AUTO and
// BM_TOMO_GPU support MTLStorageModePrivate cleanly on all sizes including 1x1
// and n_angles == 1. Safe for concurrent callers sharing eng.
// When gpu_ns_out is non-NULL and GPU execution occurred, writes pure GPU
// timestamp duration in nanoseconds (0.0 on pure CPU runs).

bm_status bm_gpu_tomo_radon2d_f32(bm_gpu_tomo *eng,
                                  const bm_tomo_radon2d_desc *desc,
                                  void *img_buf, void *theta_buf,
                                  void *sino_buf, double *gpu_ns_out);

bm_status bm_gpu_tomo_backproj2d_f32(bm_gpu_tomo *eng,
                                     const bm_tomo_backproj2d_desc *desc,
                                     void *sino_buf, void *theta_buf,
                                     void *img_buf, double *gpu_ns_out);

bm_status bm_gpu_tomo_fbp2d_f32(bm_gpu_tomo *eng,
                                const bm_tomo_fbp2d_desc *desc, void *sino_buf,
                                void *theta_buf, void *img_buf,
                                double *gpu_ns_out);

bm_status bm_gpu_tomo_sirt2d_f32(bm_gpu_tomo *eng,
                                 const bm_tomo_sirt2d_desc *desc,
                                 void *sino_buf, void *theta_buf,
                                 void *img_io_buf, double *gpu_ns_out);

bm_status bm_gpu_tomo_fdk3d_f32(bm_gpu_tomo *eng,
                                const bm_tomo_fdk3d_desc *desc, void *proj_buf,
                                void *theta_buf, void *vol_buf,
                                double *gpu_ns_out);

bm_status bm_gpu_tomo_tv_denoise_f32(bm_gpu_tomo *eng,
                                     const bm_tomo_tv_desc *desc, void *f_buf,
                                     void *u_buf, double *gpu_ns_out);

#ifdef __cplusplus
}
#endif

#endif
