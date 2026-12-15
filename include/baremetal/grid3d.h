// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_GRID3D_H
#define BAREMETAL_GRID3D_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/fft.h>
#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine 3D volumetric compute engine across 10-core normal-mode ARM64
// NEON CPU, Metal GPU (MTLMathModeSafe), and zero-copy unified-memory
// concurrent GPU + CPU execution:
//   1. Power-of-two 3D Fast Fourier Transform (C2C, R2C, C2R) for arbitrary
//      Dz x Dy x Dx (each power of two in [2, 512]).
//   2. 7-point and 27-point 3D finite-difference stencils (FP32 on CPU/GPU,
//      FP64 on CPU) with Dirichlet zero, Neumann clamp, and periodic toroidal
//      boundary conditions.
//   3. Multi-step 3D Heat Diffusion and 3D 2nd-Order Acoustic Wave FDTD
//      time-steppers (2nd-order 7-pt, 4th-order 13-pt, 8th-order 25-pt star
//      stencils, optional uniform damping or boundary sponge/PML layer).
//   4. 3D separable volumetric filtering [C, Dz, Dy, Dx] (odd radii 0..7 per
//      axis) and 3D depthwise convolution [B, C, Dz, Dy, Dx] (3x3x3 and 5x5x5)
//      with optional per-channel bias and ReLU/SiLU activation.
//
// All FP32 paths accumulate strictly in IEEE-754 float32 (MTLMathModeSafe on
// Metal GPU). Row-major volumetric indexing:
//   idx(z, y, x) = (z * dy + y) * dx + x.

#define BM_GRID3D_FFT_MIN_DIM 2u
#define BM_GRID3D_FFT_MAX_DIM 512u
#define BM_GRID3D_MAX_THREADS 16u
#define BM_GRID3D_SEP_MAX_RADIUS 7u

typedef enum bm_grid3d_mode {
    BM_GRID3D_AUTO = 0,
    BM_GRID3D_GPU = 1,
    BM_GRID3D_CPU = 2,
    BM_GRID3D_HETERO = 3
} bm_grid3d_mode;

typedef enum bm_grid3d_bc {
    BM_GRID3D_BC_ZERO = 0,     // Dirichlet zero outside [0, D)
    BM_GRID3D_BC_CLAMP = 1,    // Neumann zero-gradient clamp to [0, D - 1]
    BM_GRID3D_BC_PERIODIC = 2  // Toroidal modulo wrap into [0, D)
} bm_grid3d_bc;

typedef enum bm_grid3d_fft_dir {
    BM_GRID3D_FFT_FORWARD = 0, // exp(-i * 2*pi * (kz*z/Dz + ky*y/Dy + kx*x/Dx))
    BM_GRID3D_FFT_INVERSE = 1  // exp(+i * 2*pi * (kz*z/Dz + ky*y/Dy + kx*x/Dx))
} bm_grid3d_fft_dir;

typedef enum bm_grid3d_fft_scale {
    BM_GRID3D_FFT_SCALE_NONE = 0,
    BM_GRID3D_FFT_SCALE_INV_N = 1 // multiply output by 1 / (Dz * Dy * Dx)
} bm_grid3d_fft_scale;

typedef enum bm_grid3d_wave_order {
    BM_GRID3D_WAVE_ORDER2 = 2, // 7-point star (radius 1)
    BM_GRID3D_WAVE_ORDER4 = 4, // 13-point star (radius 2)
    BM_GRID3D_WAVE_ORDER8 = 8  // 25-point star (radius 4)
} bm_grid3d_wave_order;

typedef enum bm_grid3d_act {
    BM_GRID3D_ACT_NONE = 0,
    BM_GRID3D_ACT_RELU = 1,
    BM_GRID3D_ACT_SILU = 2
} bm_grid3d_act;

// ---------------------------------------------------------------------------
// 1. 3D Power-of-Two FFT (C2C, R2C, C2R)
// ---------------------------------------------------------------------------
// Layouts (row-major):
//   C2C: [dz, dy, dx] bm_cfloat -> [dz, dy, dx] bm_cfloat (in-place allowed)
//   R2C: [dz, dy, dx] float     -> [dz, dy, dx/2 + 1] bm_cfloat (FORWARD only)
//   C2R: [dz, dy, dx/2 + 1] bm_cfloat -> [dz, dy, dx] float (INVERSE only)

typedef struct bm_grid3d_fft_desc {
    uint32_t dz;
    uint32_t dy;
    uint32_t dx;
    bm_grid3d_fft_dir dir;
    bm_grid3d_fft_scale scale;
} bm_grid3d_fft_desc;

bm_status bm_grid3d_fft_desc_check(const bm_grid3d_fft_desc *desc);
size_t bm_grid3d_fft_c2c_bytes(const bm_grid3d_fft_desc *desc);
size_t bm_grid3d_fft_real_bytes(const bm_grid3d_fft_desc *desc);
size_t bm_grid3d_fft_r2c_bytes(const bm_grid3d_fft_desc *desc);

// ---------------------------------------------------------------------------
// 2. 7-Point & 27-Point 3D Finite-Difference Stencils
// ---------------------------------------------------------------------------
// 7-point weights[7]:
//   w[0] = (0,0,0) center
//   w[1] = (0,0,-1) x-1,  w[2] = (0,0,+1) x+1
//   w[3] = (0,-1,0) y-1,  w[4] = (0,+1,0) y+1
//   w[5] = (-1,0,0) z-1,  w[6] = (+1,0,0) z+1
// 27-point weights[27]:
//   w[(kz + 1) * 9 + (ky + 1) * 3 + (kx + 1)] for kz, ky, kx in {-1, 0, +1}.

typedef struct bm_grid3d_stencil_desc {
    uint32_t dz;
    uint32_t dy;
    uint32_t dx;
    bm_grid3d_bc bc;
} bm_grid3d_stencil_desc;

bm_status bm_grid3d_stencil_desc_check(const bm_grid3d_stencil_desc *desc);

// ---------------------------------------------------------------------------
// 3. Multi-Step 3D Heat Diffusion & 3D Acoustic Wave FDTD
// ---------------------------------------------------------------------------
// Heat step:
//   u^{t+1} = u^t + alpha * (u[x-1] + u[x+1] + u[y-1] + u[y+1]
//                            + u[z-1] + u[z+1] - 6 * u^t)
// Acoustic Wave step (2nd/4th/8th-order star Laplacian lap(u^t)):
//   With local damping factor g >= 0 (0 when damping == 0; uniform damping
//   when pml_width == 0; quadratic boundary sponge g = damping * s^2 with
//   s = max(sx, sy, sz), s_a = max(0, (pml_width - dist_a) / pml_width)
//   otherwise):
//     u^{t+1} = (2 * u^t - (1 - g) * u^{t-1} + c2 * lap(u^t)) / (1 + g)
//   When damping == 0, reduces strictly to 2 * u^t - u^{t-1} + c2 * lap(u^t).

typedef struct bm_grid3d_heat_desc {
    uint32_t dz;
    uint32_t dy;
    uint32_t dx;
    uint32_t n_steps;
    float alpha;
    bm_grid3d_bc bc;
} bm_grid3d_heat_desc;

typedef struct bm_grid3d_wave_desc {
    uint32_t dz;
    uint32_t dy;
    uint32_t dx;
    uint32_t n_steps;
    float c2;
    float damping;
    uint32_t pml_width;
    bm_grid3d_wave_order order;
    bm_grid3d_bc bc;
} bm_grid3d_wave_desc;

bm_status bm_grid3d_heat_desc_check(const bm_grid3d_heat_desc *desc);
bm_status bm_grid3d_wave_desc_check(const bm_grid3d_wave_desc *desc);

// ---------------------------------------------------------------------------
// 4. 3D Separable Volumetric Filtering & 3D Depthwise Convolution
// ---------------------------------------------------------------------------
// Separable conv: [channels, dz, dy, dx] float32, applying kx[2*rx+1] along X,
// ky[2*ry+1] along Y, and kz[2*rz+1] along Z. Each radius is in [0, 7].
// Depthwise conv3d: [batch, channels, dz, dy, dx] float32 (NCDHW), weights
// [channels, ksize, ksize, ksize] float32 (OIDHW with groups = channels),
// ksize in {3, 5}, optional bias[channels], optional ReLU/SiLU activation.

typedef struct bm_grid3d_sep_conv_desc {
    uint32_t channels;
    uint32_t dz;
    uint32_t dy;
    uint32_t dx;
    uint32_t rx;
    uint32_t ry;
    uint32_t rz;
    bm_grid3d_bc bc;
} bm_grid3d_sep_conv_desc;

typedef struct bm_grid3d_dw_conv_desc {
    uint32_t batch;
    uint32_t channels;
    uint32_t dz;
    uint32_t dy;
    uint32_t dx;
    uint32_t ksize;
    bm_grid3d_bc bc;
    bm_grid3d_act act;
} bm_grid3d_dw_conv_desc;

bm_status bm_grid3d_sep_conv_desc_check(const bm_grid3d_sep_conv_desc *desc);
bm_status bm_grid3d_dw_conv_desc_check(const bm_grid3d_dw_conv_desc *desc);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Normal-Mode ARM64 NEON)
// threads == 0 selects automatic sizing; threads > BM_GRID3D_MAX_THREADS
// returns BM_ERR_RANGE. Safe for concurrent callers.
// ---------------------------------------------------------------------------

bm_status bm_cpu_grid3d_fft_c2c(const bm_grid3d_fft_desc *desc,
                                const bm_cfloat *in, bm_cfloat *out,
                                uint32_t threads);

bm_status bm_cpu_grid3d_fft_r2c(const bm_grid3d_fft_desc *desc, const float *in,
                                bm_cfloat *out, uint32_t threads);

bm_status bm_cpu_grid3d_fft_c2r(const bm_grid3d_fft_desc *desc,
                                const bm_cfloat *in, float *out,
                                uint32_t threads);

bm_status bm_cpu_grid3d_stencil7(const bm_grid3d_stencil_desc *desc,
                                 const float *in, float *out,
                                 const float weights[7], uint32_t threads);

bm_status bm_cpu_grid3d_stencil7_f64(const bm_grid3d_stencil_desc *desc,
                                     const double *in, double *out,
                                     const double weights[7], uint32_t threads);

bm_status bm_cpu_grid3d_stencil27(const bm_grid3d_stencil_desc *desc,
                                  const float *in, float *out,
                                  const float weights[27], uint32_t threads);

bm_status bm_cpu_grid3d_stencil27_f64(const bm_grid3d_stencil_desc *desc,
                                      const double *in, double *out,
                                      const double weights[27],
                                      uint32_t threads);

bm_status bm_cpu_grid3d_heat_steps(const bm_grid3d_heat_desc *desc,
                                   const float *in, float *out,
                                   uint32_t threads);

// Advances acoustic wave field by desc->n_steps from (u_prev, u_curr) into
// u_out_curr (t = 1 + n_steps) and optional u_out_prev (t = n_steps, may be
// NULL). Input and output buffers must be disjoint.
bm_status bm_cpu_grid3d_wave_steps(const bm_grid3d_wave_desc *desc,
                                   const float *u_prev, const float *u_curr,
                                   float *u_out_curr, float *u_out_prev,
                                   uint32_t threads);

bm_status bm_cpu_grid3d_sep_conv(const bm_grid3d_sep_conv_desc *desc,
                                 const float *in, float *out, const float *kz,
                                 const float *ky, const float *kx,
                                 uint32_t threads);

bm_status bm_cpu_grid3d_dw_conv3d(const bm_grid3d_dw_conv_desc *desc,
                                  const float *in, const float *weights,
                                  const float *bias, float *out,
                                  uint32_t threads);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) 3D Grid Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_grid3d bm_gpu_grid3d;

// Creates a thread-safe Metal GPU and whole-machine 3D volumetric engine.
// Either or both of device and queue may be NULL; passing both requires
// queue.device == device (else BM_ERR_ARG). Shaders compile at runtime under
// MTLMathModeSafe into a per-device cached MTLLibrary.
bm_status bm_gpu_grid3d_create(void *device, void *queue, bm_grid3d_mode mode,
                               bm_gpu_grid3d **out, char *message,
                               size_t message_size);

// Releases all Metal resources and scratch pools owned by eng. Accepts NULL.
void bm_gpu_grid3d_free(bm_gpu_grid3d *eng);

// Configures the GPU work fraction for BM_GRID3D_HETERO: gpu_frac in
// (0.0f, 1.0f) pins the split ratio, gpu_frac == 0.0f restores automatic
// adaptive balancing, and any non-finite or out-of-range value returns
// BM_ERR_ARG.
bm_status bm_gpu_grid3d_set_split(bm_gpu_grid3d *eng, float gpu_frac);

// Composable single-command-buffer GPU encoders (zero host waits). Accept
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets. Recycle temporary scratch via a per-slot MTLSharedEvent pool.
bm_status bm_gpu_grid3d_fft_c2c_encode(bm_gpu_grid3d *eng, void *command_buffer,
                                       const bm_grid3d_fft_desc *desc,
                                       void *in_buf, size_t in_off,
                                       void *out_buf, size_t out_off);

bm_status bm_gpu_grid3d_fft_r2c_encode(bm_gpu_grid3d *eng, void *command_buffer,
                                       const bm_grid3d_fft_desc *desc,
                                       void *in_buf, size_t in_off,
                                       void *out_buf, size_t out_off);

bm_status bm_gpu_grid3d_fft_c2r_encode(bm_gpu_grid3d *eng, void *command_buffer,
                                       const bm_grid3d_fft_desc *desc,
                                       void *in_buf, size_t in_off,
                                       void *out_buf, size_t out_off);

bm_status bm_gpu_grid3d_stencil7_encode(bm_gpu_grid3d *eng,
                                        void *command_buffer,
                                        const bm_grid3d_stencil_desc *desc,
                                        void *in_buf, size_t in_off,
                                        void *out_buf, size_t out_off,
                                        const float weights[7]);

bm_status bm_gpu_grid3d_stencil27_encode(bm_gpu_grid3d *eng,
                                         void *command_buffer,
                                         const bm_grid3d_stencil_desc *desc,
                                         void *in_buf, size_t in_off,
                                         void *out_buf, size_t out_off,
                                         const float weights[27]);

bm_status bm_gpu_grid3d_heat_steps_encode(bm_gpu_grid3d *eng,
                                          void *command_buffer,
                                          const bm_grid3d_heat_desc *desc,
                                          void *in_buf, size_t in_off,
                                          void *out_buf, size_t out_off);

bm_status bm_gpu_grid3d_wave_steps_encode(
    bm_gpu_grid3d *eng, void *command_buffer, const bm_grid3d_wave_desc *desc,
    void *u_prev_buf, size_t u_prev_off, void *u_curr_buf, size_t u_curr_off,
    void *u_out_curr_buf, size_t u_out_curr_off, void *u_out_prev_buf,
    size_t u_out_prev_off);

bm_status bm_gpu_grid3d_sep_conv_encode(bm_gpu_grid3d *eng,
                                        void *command_buffer,
                                        const bm_grid3d_sep_conv_desc *desc,
                                        void *in_buf, size_t in_off,
                                        void *out_buf, size_t out_off,
                                        const float *kz, const float *ky,
                                        const float *kx);

bm_status bm_gpu_grid3d_dw_conv3d_encode(
    bm_gpu_grid3d *eng, void *command_buffer,
    const bm_grid3d_dw_conv_desc *desc, void *in_buf, size_t in_off,
    void *weights_buf, size_t weights_off, void *bias_buf, size_t bias_off,
    void *out_buf, size_t out_off);

// Blocking execution APIs honoring the mode chosen at bm_gpu_grid3d_create.
// Strictly reject MTLStorageModePrivate buffers (BM_ERR_ARG) on every active
// buffer slot when mode is BM_GRID3D_CPU or BM_GRID3D_HETERO; BM_GRID3D_AUTO
// falls back to GPU for private buffers. Safe for concurrent callers sharing
// eng. When gpu_ns_out is non-NULL and GPU execution occurred, writes pure GPU
// timestamp duration in nanoseconds (0.0 on pure CPU runs).
bm_status bm_gpu_grid3d_fft_c2c(bm_gpu_grid3d *eng,
                                const bm_grid3d_fft_desc *desc, void *in_buf,
                                void *out_buf, double *gpu_ns_out);

bm_status bm_gpu_grid3d_fft_r2c(bm_gpu_grid3d *eng,
                                const bm_grid3d_fft_desc *desc, void *in_buf,
                                void *out_buf, double *gpu_ns_out);

bm_status bm_gpu_grid3d_fft_c2r(bm_gpu_grid3d *eng,
                                const bm_grid3d_fft_desc *desc, void *in_buf,
                                void *out_buf, double *gpu_ns_out);

bm_status bm_gpu_grid3d_stencil7(bm_gpu_grid3d *eng,
                                 const bm_grid3d_stencil_desc *desc,
                                 void *in_buf, void *out_buf,
                                 const float weights[7], double *gpu_ns_out);

bm_status bm_gpu_grid3d_stencil27(bm_gpu_grid3d *eng,
                                  const bm_grid3d_stencil_desc *desc,
                                  void *in_buf, void *out_buf,
                                  const float weights[27], double *gpu_ns_out);

bm_status bm_gpu_grid3d_heat_steps(bm_gpu_grid3d *eng,
                                   const bm_grid3d_heat_desc *desc,
                                   void *in_buf, void *out_buf,
                                   double *gpu_ns_out);

bm_status bm_gpu_grid3d_wave_steps(bm_gpu_grid3d *eng,
                                   const bm_grid3d_wave_desc *desc,
                                   void *u_prev_buf, void *u_curr_buf,
                                   void *u_out_curr_buf, void *u_out_prev_buf,
                                   double *gpu_ns_out);

bm_status bm_gpu_grid3d_sep_conv(bm_gpu_grid3d *eng,
                                 const bm_grid3d_sep_conv_desc *desc,
                                 void *in_buf, void *out_buf, const float *kz,
                                 const float *ky, const float *kx,
                                 double *gpu_ns_out);

bm_status bm_gpu_grid3d_dw_conv3d(bm_gpu_grid3d *eng,
                                  const bm_grid3d_dw_conv_desc *desc,
                                  void *in_buf, void *weights_buf,
                                  void *bias_buf, void *out_buf,
                                  double *gpu_ns_out);

#ifdef __cplusplus
}
#endif

#endif
