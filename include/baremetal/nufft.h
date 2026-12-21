// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_NUFFT_H
#define BAREMETAL_NUFFT_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Non-Uniform Fast Fourier Transform (NUFFT Type 1/2/3
// in 1D/2D/3D), Batched Prime-Length Chirp-Z / Bluestein Zoom FFT, and
// Pipe-Menon Density Compensation + Toeplitz-Embedded CG-NUFFT 2D Inverse
// Reconstruction engine across 10-core pure normal-mode ARM64 NEON CPU
// (src/cpu_nufft.c), 20-core runtime-compiled Metal GPU (src/gpu_nufft.m,
// MTLMathModeSafe), and concurrent unified-memory GPU + CPU execution
// (BM_NUFFT_HETERO) with zero Apple compute frameworks inside libbaremetal:
//   1. Type-1 Non-Uniform to Uniform (1D/2D/3D):
//        F[k] = sum_{j=0}^{M-1} c[j] * exp(i * sign * (k . x[j]))
//      for k_d in [-floor(N_d / 2), ceil(N_d / 2) - 1] (centered order by
//      default, or wrap-around FFT order when BM_NUFFT_FLAG_FFT_ORDER is set),
//      using the Exponential-of-Semicircle (ES) spreading kernel
//      psi(z) = exp(beta * (sqrt(1 - z^2) - 1)) with oversampling >= 2,
//      tunable kernel width w in {4, 6, 8, 10, 12}, contention-free tiled
//      spreading, self-contained power-of-two radix-2/4/8 FFTs, and exact
//      32-point Gauss-Legendre deconvolution.
//   2. Type-2 Uniform to Non-Uniform (1D/2D/3D, exact adjoint of Type-1):
//        c[j] = sum_k F[k] * exp(i * sign * (k . x[j]))
//      via exact ES pre-deconvolution, zero-padded oversampled FFT, and
//      gather-only zero-atomic ES kernel interpolation.
//   3. Type-3 Non-Uniform to Non-Uniform (1D/2D):
//        f[k] = sum_{j=0}^{M-1} c[j] * exp(i * sign * (s[k] . x[j]))
//      for arbitrary real source coordinates x[j] and target frequencies s[k]
//      via automatic bounding-box centering, pre/post phase modulation,
//      oversampled ES spreading, baremetal FFT, and continuous ES
//      interpolation + post-deconvolution.
//   4. Batched Arbitrary-Length Chirp-Z / Bluestein Zoom FFT:
//        y[k] = sum_{n=0}^{N-1} x[n] * A^(-n) * W^(n * k),  k = 0..M-1
//      for non-zero complex A, W (magnitude-1 zoom contours and guarded
//      complex spirals) via Bluestein chirp convolution using fused
//      power-of-two FFT convolution.
//   5. Pipe-Menon Density Compensation & Toeplitz-Embedded CG-NUFFT 2D
//      Inverse Reconstruction:
//        min_x ||W^(1/2) (A x - y)||_2^2 + lambda ||x||_2^2
//      where A is the 2D Type-2 NUFFT with sign `isign` and A^H is its exact
//      Type-1 adjoint with sign `-isign`, solving the normal equations
//        (A^H W A + lambda I) x = A^H (W y)
//      inside one MTLCommandBuffer using optional iterative Pipe-Menon
//      self-gridding weights, a single doubled-grid Type-1 PSF transform
//      for the block-Toeplitz Gram kernel, and pruned + fused 2D FFT
//      Conjugate Gradient iterations.
//
// Memory layouts:
//   - Complex float32 arrays store interleaved {re, im} float pairs (8 bytes).
//   - Uniform frequency grids are row-major with X fastest:
//       1D: F[ix]                       (nx complex elements per batch)
//       2D: F[iy * nx + ix]             (ny * nx complex elements per batch)
//       3D: F[(iz * ny + iy) * nx + ix] (nz * ny * nx complex elements/batch)
//   - Batched transforms store consecutive batch items contiguously: item b
//     occupies [b * slice_elems, (b + 1) * slice_elems). By default
//     (BM_NUFFT_FLAG_PER_BATCH_COORDS clear), non-uniform coordinate arrays
//     (x, y, z, s, sx, sy) and recon weights (w_in, w_out) have length M (or K)
//     shared across all batch items; setting BM_NUFFT_FLAG_PER_BATCH_COORDS
//     supplies length batch * M (or batch * K) with independent trajectories
//     per batch item.
//   - Every buffer byte offset passed to GPU / _encode APIs must be 4-byte
//     aligned (off4 = 4u is supported on every buffer slot) and guarded
//     against 32-bit wraparound.

#define BM_NUFFT_MAX_THREADS 16u
#define BM_NUFFT_MIN_WIDTH 4u
#define BM_NUFFT_MAX_WIDTH 12u
#define BM_NUFFT_DEFAULT_WIDTH 8u
#define BM_NUFFT_MAX_1D (1u << 21)
#define BM_NUFFT_MAX_2D 2048u
#define BM_NUFFT_MAX_3D 256u
#define BM_NUFFT_MAX_POINTS (1u << 25)
#define BM_NUFFT_MAX_BATCH (1u << 16)
#define BM_NUFFT_MAX_CZT_LEN (1u << 21)
#define BM_NUFFT_MAX_CZT_FFT (1u << 22)
#define BM_NUFFT_MAX_TYPE3_1D (1u << 21)
#define BM_NUFFT_MAX_TYPE3_2D 4096u
#define BM_NUFFT_MAX_PM_ITERS 64u
#define BM_NUFFT_DEFAULT_PM_ITERS 10u
#define BM_NUFFT_MAX_CG_ITERS 512u
#define BM_NUFFT_DEFAULT_CG_ITERS 20u
#define BM_NUFFT_DEFAULT_CG_TOL 1e-6f
#define BM_NUFFT_MAX_BYTES ((uint64_t)1ull << 30)
#define BM_NUFFT_SUMMARY_WORDS 8u

#define BM_NUFFT_FLAG_NONE 0u
// Selects standard FFT wrap-around mode ordering instead of centered
// [-floor(N/2), ceil(N/2) - 1] ordering.
#define BM_NUFFT_FLAG_FFT_ORDER (1u << 0)
// Supplies independent non-uniform coordinate (and recon weight) arrays per
// batch item instead of sharing one trajectory across the batch.
#define BM_NUFFT_FLAG_PER_BATCH_COORDS (1u << 1)
// Forces recon_2d to run all cg_iters iterations without early tolerance exit.
#define BM_NUFFT_FLAG_RECON_FIXED_ITERS (1u << 2)

typedef enum bm_nufft_mode {
    BM_NUFFT_AUTO = 0,
    BM_NUFFT_GPU = 1,
    BM_NUFFT_CPU = 2,
    BM_NUFFT_HETERO = 3
} bm_nufft_mode;

typedef enum bm_nufft_sign {
    BM_NUFFT_SIGN_NEG = -1,
    BM_NUFFT_SIGN_POS = 1
} bm_nufft_sign;

// Per-call execution controls for Type-1, Type-2, Type-3, and CZT.
// Passing NULL selects defaults (threads = 0, kernel_width = 8, flags = 0,
// type3_nf_x = 0, type3_nf_y = 0).
typedef struct bm_nufft_params {
    uint32_t threads;
    uint32_t kernel_width; // 0 -> default (8); otherwise one of {4, 6, 8, 10, 12}
    uint32_t flags;
    uint32_t type3_nf_x;   // optional power-of-2 fine FFT size X for Type-3 (0 = auto)
    uint32_t type3_nf_y;   // optional power-of-2 fine FFT size Y for Type-3 2D (0 = auto)
    uint32_t reserved;
} bm_nufft_params;

// Per-call execution controls for Pipe-Menon + Toeplitz CG-NUFFT 2D
// reconstruction. Passing NULL selects defaults (threads = 0, kernel_width = 8,
// flags = 0, pm_iters = 10 when w_in == NULL, cg_iters = 20, lambda = 0.0f,
// cg_tol = 1e-6f).
typedef struct bm_nufft_recon_params {
    uint32_t threads;
    uint32_t kernel_width; // 0 -> default (8); otherwise one of {4, 6, 8, 10, 12}
    uint32_t flags;
    uint32_t pm_iters;     // Pipe-Menon iterations [0, 64] (0 -> uniform weights when w_in == NULL)
    uint32_t cg_iters;     // Max CG iterations [1, 512] (0 -> default 20)
    float lambda;          // Tikhonov L2 regularization >= 0.0f
    float cg_tol;          // Relative normal-equations residual tolerance >= 0.0f (0 -> fixed iters)
    uint32_t reserved;
} bm_nufft_recon_params;

// Optional diagnostics from synchronous calls. Pass NULL in timed loops to
// use steady-state MTLSharedEvent spin waits without GPU timestamp readbacks.
typedef struct bm_nufft_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t grid_n0;      // fine FFT length X (or CZT FFT length L)
    uint32_t grid_n1;      // fine FFT length Y (or 1)
    uint32_t grid_n2;      // fine FFT length Z (or 1)
    uint32_t iters_used;   // CG iterations executed (recon_2d), else 0
    double gpu_ns;
    double rel_residual;   // final normal-equations relative residual (recon_2d)
    double output_peak;    // max_i |out[i]| computed overflow-free in double
    uint64_t bytes_in;
    uint64_t bytes_out;
} bm_nufft_info;

// ---------------------------------------------------------------------------
// Pure Validation & Sizing Helpers
// ---------------------------------------------------------------------------

// Validates params (NULL is valid). Checks kernel_width in {0, 4, 6, 8, 10, 12},
// allowed flag bits, reserved == 0, and optional power-of-2 Type-3 grid hints.
bm_status bm_nufft_params_check(const bm_nufft_params *params,
                                uint32_t allowed_flags, int allow_type3_hints);

// Validates recon params (NULL is valid). Checks non-finite floats first
// (BM_ERR_NONFINITE strictly prioritized over BM_ERR_RANGE).
bm_status bm_nufft_recon_params_check(const bm_nufft_recon_params *params);

// Power-of-two oversampled fine FFT length for uniform grid dimension n and
// kernel width w (0 -> default), or 0 if invalid.
uint32_t bm_nufft_fine_len(uint32_t n, uint32_t kernel_width);

// Power-of-two Bluestein FFT convolution length for CZT input n_in and output
// n_out, or 0 if invalid or above BM_NUFFT_MAX_CZT_FFT.
uint32_t bm_nufft_czt_fft_len(uint32_t n_in, uint32_t n_out);

// Optimal Exponential-of-Semicircle shape parameter beta for width w
// (0 -> default), or 0.0 if w is invalid.
double bm_nufft_es_beta(uint32_t kernel_width);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Safe for concurrent callers sharing no outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_nufft_type1_1d_c32(const float *x, const float *c, uint32_t m,
                                    uint32_t nx, uint32_t batch,
                                    bm_nufft_sign isign, float *f_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info);

bm_status bm_cpu_nufft_type1_2d_c32(const float *x, const float *y,
                                    const float *c, uint32_t m, uint32_t nx,
                                    uint32_t ny, uint32_t batch,
                                    bm_nufft_sign isign, float *f_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info);

bm_status bm_cpu_nufft_type1_3d_c32(const float *x, const float *y,
                                    const float *z, const float *c, uint32_t m,
                                    uint32_t nx, uint32_t ny, uint32_t nz,
                                    uint32_t batch, bm_nufft_sign isign,
                                    float *f_out, const bm_nufft_params *params,
                                    bm_nufft_info *info);

bm_status bm_cpu_nufft_type2_1d_c32(const float *x, const float *f, uint32_t m,
                                    uint32_t nx, uint32_t batch,
                                    bm_nufft_sign isign, float *c_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info);

bm_status bm_cpu_nufft_type2_2d_c32(const float *x, const float *y,
                                    const float *f, uint32_t m, uint32_t nx,
                                    uint32_t ny, uint32_t batch,
                                    bm_nufft_sign isign, float *c_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info);

bm_status bm_cpu_nufft_type2_3d_c32(const float *x, const float *y,
                                    const float *z, const float *f, uint32_t m,
                                    uint32_t nx, uint32_t ny, uint32_t nz,
                                    uint32_t batch, bm_nufft_sign isign,
                                    float *c_out, const bm_nufft_params *params,
                                    bm_nufft_info *info);

bm_status bm_cpu_nufft_type3_1d_c32(const float *x, const float *c, uint32_t m,
                                    const float *s, uint32_t k, uint32_t batch,
                                    bm_nufft_sign isign, float *f_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info);

bm_status bm_cpu_nufft_type3_2d_c32(const float *x, const float *y,
                                    const float *c, uint32_t m,
                                    const float *sx, const float *sy,
                                    uint32_t k, uint32_t batch,
                                    bm_nufft_sign isign, float *f_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info);

bm_status bm_cpu_nufft_czt_c32(const float *x_in, uint32_t n_in, uint32_t n_out,
                               uint32_t batch, float a_re, float a_im,
                               float w_re, float w_im, float *y_out,
                               const bm_nufft_params *params,
                               bm_nufft_info *info);

bm_status bm_cpu_nufft_recon_2d_c32(const float *x, const float *y,
                                    const float *y_meas, const float *w_in,
                                    uint32_t m, uint32_t nx, uint32_t ny,
                                    uint32_t batch, bm_nufft_sign isign,
                                    float *x_out, float *w_out,
                                    const bm_nufft_recon_params *params,
                                    bm_nufft_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) NUFFT Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_nufft bm_gpu_nufft;

// Buffer handle + 4-byte-aligned byte offset. buf == NULL leaves an optional
// buffer (w_in, w_out, summary) omitted.
typedef struct bm_nufft_buf {
    void *buf;
    size_t off;
} bm_nufft_buf;

bm_status bm_gpu_nufft_create(void *device, void *queue, bm_nufft_mode mode,
                              bm_gpu_nufft **out, char *message,
                              size_t message_size);

void bm_gpu_nufft_free(bm_gpu_nufft *ctx);

// Overrides the BM_NUFFT_HETERO GPU share in (0, 1), or restores adaptive
// per-shape calibration when gpu_frac == 0.0f. Non-finite values return
// BM_ERR_NONFINITE; values outside [0, 1) return BM_ERR_RANGE.
bm_status bm_gpu_nufft_set_split(bm_gpu_nufft *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (guarded against 32-bit wraparound). Validate all bounds,
// overlaps, and capacities and pre-allocate all scratch and cached lookup
// buffers BEFORE opening any compute encoder; recycle scratch via a per-slot
// MTLSharedEvent pool with zero completion handlers.
//
// Optional summary buffer (BM_NUFFT_SUMMARY_WORDS uint32_t words = 32 bytes):
//   [0] items (batch count)
//   [1] grid_n0 (fine FFT X / CZT L)
//   [2] status code: 0 = BM_OK, 1 = BM_ERR_NONFINITE, 2 = BM_ERR_RANGE
//       (strictly checked/written before summary outputs [3..5])
//   [3] iters_used (recon_2d) or grid_n1
//   [4] float32 bit-pattern of rel_residual (recon_2d) or grid_n2
//   [5] float32 bit-pattern of output_peak
//   [6..7] 0

bm_status bm_gpu_nufft_type1_1d_c32_encode(bm_gpu_nufft *ctx, void *cb,
                                           bm_nufft_buf x, bm_nufft_buf c,
                                           uint32_t m, uint32_t nx,
                                           uint32_t batch, bm_nufft_sign isign,
                                           bm_nufft_buf f_out,
                                           const bm_nufft_params *params,
                                           bm_nufft_buf summary);

bm_status bm_gpu_nufft_type1_2d_c32_encode(bm_gpu_nufft *ctx, void *cb,
                                           bm_nufft_buf x, bm_nufft_buf y,
                                           bm_nufft_buf c, uint32_t m,
                                           uint32_t nx, uint32_t ny,
                                           uint32_t batch, bm_nufft_sign isign,
                                           bm_nufft_buf f_out,
                                           const bm_nufft_params *params,
                                           bm_nufft_buf summary);

bm_status bm_gpu_nufft_type1_3d_c32_encode(bm_gpu_nufft *ctx, void *cb,
                                           bm_nufft_buf x, bm_nufft_buf y,
                                           bm_nufft_buf z, bm_nufft_buf c,
                                           uint32_t m, uint32_t nx, uint32_t ny,
                                           uint32_t nz, uint32_t batch,
                                           bm_nufft_sign isign,
                                           bm_nufft_buf f_out,
                                           const bm_nufft_params *params,
                                           bm_nufft_buf summary);

bm_status bm_gpu_nufft_type2_1d_c32_encode(bm_gpu_nufft *ctx, void *cb,
                                           bm_nufft_buf x, bm_nufft_buf f,
                                           uint32_t m, uint32_t nx,
                                           uint32_t batch, bm_nufft_sign isign,
                                           bm_nufft_buf c_out,
                                           const bm_nufft_params *params,
                                           bm_nufft_buf summary);

bm_status bm_gpu_nufft_type2_2d_c32_encode(bm_gpu_nufft *ctx, void *cb,
                                           bm_nufft_buf x, bm_nufft_buf y,
                                           bm_nufft_buf f, uint32_t m,
                                           uint32_t nx, uint32_t ny,
                                           uint32_t batch, bm_nufft_sign isign,
                                           bm_nufft_buf c_out,
                                           const bm_nufft_params *params,
                                           bm_nufft_buf summary);

bm_status bm_gpu_nufft_type2_3d_c32_encode(bm_gpu_nufft *ctx, void *cb,
                                           bm_nufft_buf x, bm_nufft_buf y,
                                           bm_nufft_buf z, bm_nufft_buf f,
                                           uint32_t m, uint32_t nx, uint32_t ny,
                                           uint32_t nz, uint32_t batch,
                                           bm_nufft_sign isign,
                                           bm_nufft_buf c_out,
                                           const bm_nufft_params *params,
                                           bm_nufft_buf summary);

bm_status bm_gpu_nufft_type3_1d_c32_encode(bm_gpu_nufft *ctx, void *cb,
                                           bm_nufft_buf x, bm_nufft_buf c,
                                           uint32_t m, bm_nufft_buf s,
                                           uint32_t k, uint32_t batch,
                                           bm_nufft_sign isign,
                                           bm_nufft_buf f_out,
                                           const bm_nufft_params *params,
                                           bm_nufft_buf summary);

bm_status bm_gpu_nufft_type3_2d_c32_encode(bm_gpu_nufft *ctx, void *cb,
                                           bm_nufft_buf x, bm_nufft_buf y,
                                           bm_nufft_buf c, uint32_t m,
                                           bm_nufft_buf sx, bm_nufft_buf sy,
                                           uint32_t k, uint32_t batch,
                                           bm_nufft_sign isign,
                                           bm_nufft_buf f_out,
                                           const bm_nufft_params *params,
                                           bm_nufft_buf summary);

bm_status bm_gpu_nufft_czt_c32_encode(bm_gpu_nufft *ctx, void *cb,
                                      bm_nufft_buf x_in, uint32_t n_in,
                                      uint32_t n_out, uint32_t batch,
                                      float a_re, float a_im, float w_re,
                                      float w_im, bm_nufft_buf y_out,
                                      const bm_nufft_params *params,
                                      bm_nufft_buf summary);

bm_status bm_gpu_nufft_recon_2d_c32_encode(
    bm_gpu_nufft *ctx, void *cb, bm_nufft_buf x, bm_nufft_buf y,
    bm_nufft_buf y_meas, bm_nufft_buf w_in, uint32_t m, uint32_t nx,
    uint32_t ny, uint32_t batch, bm_nufft_sign isign, bm_nufft_buf x_out,
    bm_nufft_buf w_out, const bm_nufft_recon_params *params,
    bm_nufft_buf summary);

// Synchronous calls honoring ctx's configured bm_nufft_mode (AUTO, GPU, CPU,
// or HETERO). Strictly reject MTLStorageModePrivate on every active buffer
// slot under BM_NUFFT_CPU and BM_NUFFT_HETERO with BM_ERR_ARG; accept
// MTLStorageModePrivate under BM_NUFFT_GPU and BM_NUFFT_AUTO (routing to GPU).

bm_status bm_gpu_nufft_type1_1d_c32(bm_gpu_nufft *ctx, bm_nufft_buf x,
                                    bm_nufft_buf c, uint32_t m, uint32_t nx,
                                    uint32_t batch, bm_nufft_sign isign,
                                    bm_nufft_buf f_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info);

bm_status bm_gpu_nufft_type1_2d_c32(bm_gpu_nufft *ctx, bm_nufft_buf x,
                                    bm_nufft_buf y, bm_nufft_buf c, uint32_t m,
                                    uint32_t nx, uint32_t ny, uint32_t batch,
                                    bm_nufft_sign isign, bm_nufft_buf f_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info);

bm_status bm_gpu_nufft_type1_3d_c32(bm_gpu_nufft *ctx, bm_nufft_buf x,
                                    bm_nufft_buf y, bm_nufft_buf z,
                                    bm_nufft_buf c, uint32_t m, uint32_t nx,
                                    uint32_t ny, uint32_t nz, uint32_t batch,
                                    bm_nufft_sign isign, bm_nufft_buf f_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info);

bm_status bm_gpu_nufft_type2_1d_c32(bm_gpu_nufft *ctx, bm_nufft_buf x,
                                    bm_nufft_buf f, uint32_t m, uint32_t nx,
                                    uint32_t batch, bm_nufft_sign isign,
                                    bm_nufft_buf c_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info);

bm_status bm_gpu_nufft_type2_2d_c32(bm_gpu_nufft *ctx, bm_nufft_buf x,
                                    bm_nufft_buf y, bm_nufft_buf f, uint32_t m,
                                    uint32_t nx, uint32_t ny, uint32_t batch,
                                    bm_nufft_sign isign, bm_nufft_buf c_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info);

bm_status bm_gpu_nufft_type2_3d_c32(bm_gpu_nufft *ctx, bm_nufft_buf x,
                                    bm_nufft_buf y, bm_nufft_buf z,
                                    bm_nufft_buf f, uint32_t m, uint32_t nx,
                                    uint32_t ny, uint32_t nz, uint32_t batch,
                                    bm_nufft_sign isign, bm_nufft_buf c_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info);

bm_status bm_gpu_nufft_type3_1d_c32(bm_gpu_nufft *ctx, bm_nufft_buf x,
                                    bm_nufft_buf c, uint32_t m, bm_nufft_buf s,
                                    uint32_t k, uint32_t batch,
                                    bm_nufft_sign isign, bm_nufft_buf f_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info);

bm_status bm_gpu_nufft_type3_2d_c32(bm_gpu_nufft *ctx, bm_nufft_buf x,
                                    bm_nufft_buf y, bm_nufft_buf c, uint32_t m,
                                    bm_nufft_buf sx, bm_nufft_buf sy,
                                    uint32_t k, uint32_t batch,
                                    bm_nufft_sign isign, bm_nufft_buf f_out,
                                    const bm_nufft_params *params,
                                    bm_nufft_info *info);

bm_status bm_gpu_nufft_czt_c32(bm_gpu_nufft *ctx, bm_nufft_buf x_in,
                               uint32_t n_in, uint32_t n_out, uint32_t batch,
                               float a_re, float a_im, float w_re, float w_im,
                               bm_nufft_buf y_out,
                               const bm_nufft_params *params,
                               bm_nufft_info *info);

bm_status bm_gpu_nufft_recon_2d_c32(bm_gpu_nufft *ctx, bm_nufft_buf x,
                                    bm_nufft_buf y, bm_nufft_buf y_meas,
                                    bm_nufft_buf w_in, uint32_t m, uint32_t nx,
                                    uint32_t ny, uint32_t batch,
                                    bm_nufft_sign isign, bm_nufft_buf x_out,
                                    bm_nufft_buf w_out,
                                    const bm_nufft_recon_params *params,
                                    bm_nufft_info *info);

#ifdef __cplusplus
}
#endif

#endif
