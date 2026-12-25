// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_ULTRASOUND_H
#define BAREMETAL_ULTRASOUND_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Medical ultrasound and photoacoustic imaging on the CPU (src/cpu_ultrasound.c,
// pure normal-mode ARM64 NEON over the performance cores), the GPU
// (src/gpu_ultrasound.m, runtime-compiled Metal, MTLMathModeSafe) and both at
// once over unified memory (BM_ULTRASOUND_HETERO). No Apple compute framework
// is called.
//
//   1. Delay-and-sum receive beamforming with a Mallart-Fink coherence factor
//      (bm_{cpu,gpu}_ultrasound_das_f32). Baseband IQ channel data from a
//      0-degree plane-wave transmit is focused on an (x, z) grid:
//        tau(x, z, e) = (z + sqrt((x - x_e)^2 + z^2)) / c
//      sampled at s = (tau - t0) * fs with linear or Keys cubic interpolation,
//      phase-rotated by exp(+i 2 pi f_demod tau), masked by a dynamic
//      F-number aperture |x - x_e| <= z / (2 F#) and weighted by a rect, Hann
//      or Tukey receive window:
//        y  = sum_e w_e v_e / sum_e w_e
//        CF = |sum_e v_e|^2 / (M sum_e |v_e|^2)
//      over the M elements whose samples fall inside the record.
//
//   2. Coherent plane-wave compounding (bm_{cpu,gpu}_ultrasound_cpwc_f32).
//      Steered transmits theta_a use
//        tau(x, z; a, e) = (z cos theta_a + x sin theta_a
//                           + sqrt((x - x_e)^2 + z^2)) / c.
//      DAS mode sums the per-angle normalized DAS images. MVDR mode sums the
//      delayed channels over angles, estimates the spatially smoothed L x L
//      covariance R over the n_elem - L + 1 subarrays, loads its diagonal by
//      loading * tr(R) / L and applies the Capon weights
//        w = R^-1 1 / (1^H R^-1 1).
//
//   3. Zero-angle f-k (Stolt) migration (bm_{cpu,gpu}_ultrasound_stolt_f32).
//      A real RF frame p(t, x) is transformed by a 2D FFT, remapped along the
//      temporal frequency axis by the exact plane-wave dispersion relation
//        omega(K, kx) = c (K^2 + kx^2) / (2 K),   |K| >= |kx|
//      with linear or cubic interpolation and the obliquity Jacobian
//      1 - kx^2 / K^2, and inverse transformed to a complex image on the grid
//      z_n = n c / (2 fs), x_j = j dx.
//
//   4. 2D nonlinear Westervelt propagation (bm_{cpu,gpu}_ultrasound_westervelt_f32)
//        p_tt (1 - k p) = c^2 lap(p) + delta lap(p_t) + k p_t^2,
//        k = 2 beta / (rho c^2)
//      with fourth-order spatial differences, leapfrog time steps,
//      antisymmetric ghost cells (p = 0 half a cell past each edge pair) and an
//      optional quadratic sponge layer. The leapfrog energy
//        E = h^2 / 2 sum [ ((p^n - p^n-1) / dt)^2 / c^2 - p^n lap(p^n-1) ]
//      is reported per field and is conserved when beta = delta = 0 and no
//      sponge or source is active.
//
//   5. Kasai color-flow Doppler (bm_{cpu,gpu}_ultrasound_doppler_f32). Each
//      slow-time ensemble is projected off an orthonormal polynomial clutter
//      basis of order 0, 1 or 2, then
//        R1 = sum_{n=0}^{N-2} r_{n+1} conj(r_n)
//        R0 = (sum_{n=0}^{N-2} |r_n|^2 + sum_{n=1}^{N-1} |r_n|^2) / 2
//        v  = c PRF arg(R1) / (4 pi f0)
//        var = 2 PRF^2 (1 - |R1| / R0) (c / (4 pi f0))^2
//        pow = 10 log10(R0 / ((N - 1) ref_power))
//      so |R1| <= R0 always holds and a pure tone gives var = 0.
//
//   6. Photoacoustic tomography (bm_{cpu,gpu}_ultrasound_pat_f32). Xu-Wang
//      universal back-projection
//        p0(r) = sum_d w_d b_d(|r - r_d| / c) / sum_d w_d,
//        b_d(t) = 2 p_d(t) - 2 t dp_d/dt,
//      plain delay-and-sum back-projection, and its exact adjoint, the forward
//      spherical-mean projection, so <F x, y> = <x, F^T y>.
//
// Status priority: structural, NULL, alignment, device, bounds, overlap,
// enum and flag errors return BM_ERR_ARG; non-finite parameters or results
// return BM_ERR_NONFINITE before out-of-range values return BM_ERR_RANGE.
//
// Optional _encode summary buffer (BM_ULTRASOUND_SUMMARY_WORDS = 12 words):
//   words[0..2]  (float):    {total_value, aux_value, output_peak}
//   words[3]     (float):    0.0f = BM_OK, 1.0f = BM_ERR_NONFINITE,
//                            2.0f = BM_ERR_RANGE
//   words[4..7]  (uint32_t): {items, aux_count, steps, 0}
//   words[8..9]  (float):    scaled sum of squares {scale, sum}
//   words[10]    (float):    output_rms
//   words[11]    (uint32_t): raw status bits (1 = NONFINITE, 2 = RANGE)
//
// total_value is the sum of |y| over the primary output (complex magnitude for
// complex outputs), output_rms its root mean square and output_peak its
// largest magnitude.

#define BM_ULTRASOUND_MAX_THREADS 16u
#define BM_ULTRASOUND_SUMMARY_WORDS 12u
#define BM_ULTRASOUND_DIAG_STRIDE 4u

#define BM_ULTRASOUND_MAX_FRAMES 1024u
#define BM_ULTRASOUND_MAX_ELEMS 1024u
#define BM_ULTRASOUND_MIN_SAMPLES 4u
#define BM_ULTRASOUND_MAX_SAMPLES 65536u
#define BM_ULTRASOUND_MAX_GRID 4096u
#define BM_ULTRASOUND_MAX_ANGLES 64u
#define BM_ULTRASOUND_MVDR_MAX_SUB 16u
#define BM_ULTRASOUND_MVDR_MAX_ELEMS 256u
#define BM_ULTRASOUND_STOLT_MIN_DIM 8u
#define BM_ULTRASOUND_STOLT_MAX_DIM 1024u
#define BM_ULTRASOUND_WV_MIN_DIM 8u
#define BM_ULTRASOUND_WV_MAX_STEPS 65536u
#define BM_ULTRASOUND_WV_MAX_SOURCES 64u
#define BM_ULTRASOUND_WV_MAX_SENSORS 64u
#define BM_ULTRASOUND_WV_MAX_CFL 0.6f
#define BM_ULTRASOUND_DOP_MAX_PIXELS 16777216u
#define BM_ULTRASOUND_DOP_MIN_PULSES 2u
#define BM_ULTRASOUND_DOP_MAX_PULSES 256u
#define BM_ULTRASOUND_PAT_MAX_SENSORS 4096u

#define BM_ULTRASOUND_DAS_FLAG_CF_WEIGHT 1u
#define BM_ULTRASOUND_STOLT_FLAG_NO_JACOBIAN 1u

// Execution placement for bm_gpu_ultrasound.
typedef enum bm_ultrasound_mode {
    BM_ULTRASOUND_AUTO = 0,
    BM_ULTRASOUND_GPU = 1,
    BM_ULTRASOUND_CPU = 2,
    BM_ULTRASOUND_HETERO = 3
} bm_ultrasound_mode;

typedef enum bm_ultrasound_apod {
    BM_ULTRASOUND_APOD_RECT = 0,
    BM_ULTRASOUND_APOD_HANN = 1,
    BM_ULTRASOUND_APOD_TUKEY = 2
} bm_ultrasound_apod;

typedef enum bm_ultrasound_interp {
    BM_ULTRASOUND_INTERP_LINEAR = 0,
    BM_ULTRASOUND_INTERP_CUBIC = 1
} bm_ultrasound_interp;

typedef enum bm_ultrasound_beamformer {
    BM_ULTRASOUND_BF_DAS = 0,
    BM_ULTRASOUND_BF_MVDR = 1
} bm_ultrasound_beamformer;

typedef enum bm_ultrasound_wall {
    BM_ULTRASOUND_WALL_NONE = 0,
    BM_ULTRASOUND_WALL_MEAN = 1,
    BM_ULTRASOUND_WALL_LINEAR = 2,
    BM_ULTRASOUND_WALL_QUADRATIC = 3
} bm_ultrasound_wall;

typedef enum bm_ultrasound_pat_mode {
    BM_ULTRASOUND_PAT_UBP = 0,
    BM_ULTRASOUND_PAT_DAS = 1,
    BM_ULTRASOUND_PAT_FORWARD = 2
} bm_ultrasound_pat_mode;

// Metal buffer handle plus a 4-byte-aligned byte offset. buf == NULL omits an
// optional buffer.
typedef struct bm_ultrasound_buf {
    void *buf;
    size_t off;
} bm_ultrasound_buf;

// 1. Delay-and-sum with coherence factor.
//    iq_in      [n_frames][n_elem][n_samp] complex (interleaved re, im)
//    elem_x_in  [n_elem] lateral element positions (m), elements at z = 0
//    img_out    [n_frames][nz][nx] complex
//    cf_out     optional [n_frames][nz][nx]
//    bmode_out  optional [n_frames][nz][nx] dB in [-dyn_range_db, 0]:
//               20 log10(|y| (CF if CF_WEIGHT) / ref_level), clamped
//    Pixel (iz, ix) sits at (x0 + ix dx, z0 + iz dz).
typedef struct bm_ultrasound_das_params {
    uint32_t n_frames; // [1, 1024]
    uint32_t n_elem;   // [1, 1024]
    uint32_t n_samp;   // [4, 65536]
    uint32_t nz;       // [1, 4096]
    uint32_t nx;       // [1, 4096]
    float c;           // sound speed > 0
    float fs;          // sampling rate > 0
    float t0;          // time of sample 0
    float f_demod;     // >= 0, phase rotation frequency
    float z0;          // >= 0
    float dz;          // > 0
    float x0;
    float dx;          // > 0
    float f_number;    // >= 0, 0 = full aperture
    float tukey_alpha; // [0, 1]
    float ref_level;   // >= 0 (0 -> 1)
    float dyn_range_db;// >= 0 (0 -> 60)
    uint32_t apod;     // bm_ultrasound_apod
    uint32_t interp;   // bm_ultrasound_interp
    uint32_t threads;  // 0 = all performance cores, <= 16
    uint32_t flags;    // BM_ULTRASOUND_DAS_FLAG_*
} bm_ultrasound_das_params;

// 2. Coherent plane-wave compounding (DAS or MVDR).
//    iq_in      [n_frames][n_angles][n_elem][n_samp] complex
//    angles_in  [n_angles] steering angles (rad), |theta| < pi / 2
//    elem_x_in  [n_elem]
//    img_out    [n_frames][nz][nx] complex
//    diag_out   optional [n_frames][nz][nx][4]:
//               MVDR {Re 1^H w, Im 1^H w, w^H R w, 1^H R 1 / L^2}
//               DAS  {active element-angle count, 0, 0, 0}
typedef struct bm_ultrasound_cpwc_params {
    uint32_t n_frames;  // [1, 1024]
    uint32_t n_angles;  // [1, 64]
    uint32_t n_elem;    // [1, 1024]; [2, 256] for MVDR
    uint32_t n_samp;    // [4, 65536]
    uint32_t nz;        // [1, 4096]
    uint32_t nx;        // [1, 4096]
    float c, fs, t0, f_demod;
    float z0, dz, x0, dx;
    float f_number;     // DAS mode, >= 0
    float tukey_alpha;  // [0, 1]
    float mvdr_loading; // >= 0 (0 -> 0.01)
    uint32_t mvdr_sub;  // L in [1, 16], L <= n_elem; ignored in DAS mode
    uint32_t beamformer;// bm_ultrasound_beamformer
    uint32_t apod;      // DAS mode window
    uint32_t interp;
    uint32_t threads;
    uint32_t flags;     // reserved, 0
} bm_ultrasound_cpwc_params;

// 3. Zero-angle Stolt f-k migration.
//    rf_in   [n_frames][nt][nx] real
//    img_out [n_frames][nt][nx] complex
typedef struct bm_ultrasound_stolt_params {
    uint32_t n_frames; // [1, 1024]
    uint32_t nt;       // power of two in [8, 1024]
    uint32_t nx;       // power of two in [8, 1024]
    float c;           // > 0
    float fs;          // > 0
    float dx;          // > 0
    uint32_t interp;   // bm_ultrasound_interp
    uint32_t threads;
    uint32_t flags;    // BM_ULTRASOUND_STOLT_FLAG_*
} bm_ultrasound_stolt_params;

// 4. 2D nonlinear Westervelt propagation.
//    p_in        [n_fields][nz][nx] pressure at step 0
//    pprev_in    optional [n_fields][nz][nx] pressure at step -1 (NULL: p_in)
//    src_idx_in  [n_src] cell indices iz * nx + ix (required when n_src > 0)
//    src_sig_in  [n_src][n_steps] forcing added as dt^2 s after each step
//    sens_idx_in [n_sensors] cell indices (required when n_sensors > 0)
//    p_out       [n_fields][nz][nx] pressure after n_steps
//    pprev_out   optional [n_fields][nz][nx] pressure one step before
//    trace_out   optional [n_fields][n_sensors][n_steps]: pressure at steps
//                0 .. n_steps - 1
//    diag_out    optional [n_fields][4] {E_final, E_initial, max |p_out|,
//                E_final / E_initial (0 when E_initial == 0)}
typedef struct bm_ultrasound_westervelt_params {
    uint32_t n_fields;     // [1, 1024]
    uint32_t nz;           // [8, 4096]
    uint32_t nx;           // [8, 4096]
    uint32_t n_steps;      // [1, 65536]
    uint32_t n_src;        // [0, 64]
    uint32_t n_sensors;    // [0, 64]
    float c;               // > 0
    float rho;             // > 0
    float beta;            // >= 0
    float delta;           // >= 0, diffusivity of sound
    float dt;              // > 0, c dt / h <= 0.6
    float h;               // > 0
    uint32_t sponge_width; // cells, <= min(nz, nx) / 2
    float sponge_strength; // [0, 1]
    uint32_t threads;
    uint32_t flags;        // reserved, 0
} bm_ultrasound_westervelt_params;

// 5. Kasai color-flow Doppler.
//    iq_in    [n_pix][n_pulses] complex
//    vel_out  [n_pix] m/s
//    var_out  optional [n_pix] (m/s)^2
//    pow_out  optional [n_pix] dB in [-dyn_range_db, +inf)
//    r_out    optional [n_pix][4] {R0, Re R1, Im R1, |R1| / R0}
typedef struct bm_ultrasound_doppler_params {
    uint32_t n_pix;    // [1, 16777216]
    uint32_t n_pulses; // [2, 256], > polynomial order + 1
    uint32_t wall;     // bm_ultrasound_wall
    float c;           // > 0
    float prf;         // > 0
    float f0;          // > 0
    float ref_power;   // >= 0 (0 -> 1)
    float dyn_range_db;// >= 0 (0 -> 60)
    uint32_t threads;
    uint32_t flags;    // reserved, 0
} bm_ultrasound_doppler_params;

// 6. Photoacoustic back-projection and its adjoint.
//    UBP, DAS:  data_in [n_frames][n_sensors][n_t], data_out [n_frames][ny][nx]
//    FORWARD:   data_in [n_frames][ny][nx], data_out [n_frames][n_sensors][n_t]
//    sensor_xy_in [n_sensors][2]
//    weight_in    optional [n_sensors] w_d (NULL: all 1); sum must be > 0
//    Pixel (iy, ix) sits at (x0 + ix dx, y0 + iy dy).
typedef struct bm_ultrasound_pat_params {
    uint32_t n_frames;  // [1, 1024]
    uint32_t n_sensors; // [1, 4096]
    uint32_t n_t;       // [4, 65536]
    uint32_t ny;        // [1, 4096]
    uint32_t nx;        // [1, 4096]
    float c, fs, t0;
    float x0, dx, y0, dy;
    uint32_t mode;      // bm_ultrasound_pat_mode
    uint32_t threads;
    uint32_t flags;     // reserved, 0
} bm_ultrasound_pat_params;

// Filled when info != NULL. Pass NULL inside timed loops.
typedef struct bm_ultrasound_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t steps;
    uint32_t aux_count;
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_ultrasound_info;

bm_ultrasound_das_params bm_ultrasound_das_params_default(
    uint32_t n_frames, uint32_t n_elem, uint32_t n_samp, uint32_t nz,
    uint32_t nx);
bm_ultrasound_cpwc_params bm_ultrasound_cpwc_params_default(
    uint32_t n_frames, uint32_t n_angles, uint32_t n_elem, uint32_t n_samp,
    uint32_t nz, uint32_t nx);
bm_ultrasound_stolt_params bm_ultrasound_stolt_params_default(uint32_t n_frames,
                                                              uint32_t nt,
                                                              uint32_t nx);
bm_ultrasound_westervelt_params bm_ultrasound_westervelt_params_default(
    uint32_t n_fields, uint32_t nz, uint32_t nx, uint32_t n_steps);
bm_ultrasound_doppler_params bm_ultrasound_doppler_params_default(
    uint32_t n_pix, uint32_t n_pulses);
bm_ultrasound_pat_params bm_ultrasound_pat_params_default(uint32_t n_frames,
                                                          uint32_t n_sensors,
                                                          uint32_t n_t,
                                                          uint32_t ny,
                                                          uint32_t nx);

bm_status bm_ultrasound_das_params_check(const bm_ultrasound_das_params *p);
bm_status bm_ultrasound_cpwc_params_check(const bm_ultrasound_cpwc_params *p);
bm_status bm_ultrasound_stolt_params_check(const bm_ultrasound_stolt_params *p);
bm_status bm_ultrasound_westervelt_params_check(
    const bm_ultrasound_westervelt_params *p);
bm_status bm_ultrasound_doppler_params_check(
    const bm_ultrasound_doppler_params *p);
bm_status bm_ultrasound_pat_params_check(const bm_ultrasound_pat_params *p);

// CPU entry points. Safe for concurrent callers with disjoint outputs.
bm_status bm_cpu_ultrasound_das_f32(const float *iq_in, const float *elem_x_in,
                                    float *img_out, float *cf_out,
                                    float *bmode_out,
                                    const bm_ultrasound_das_params *params,
                                    bm_ultrasound_info *info);
bm_status bm_cpu_ultrasound_cpwc_f32(const float *iq_in, const float *angles_in,
                                     const float *elem_x_in, float *img_out,
                                     float *diag_out,
                                     const bm_ultrasound_cpwc_params *params,
                                     bm_ultrasound_info *info);
bm_status bm_cpu_ultrasound_stolt_f32(const float *rf_in, float *img_out,
                                      const bm_ultrasound_stolt_params *params,
                                      bm_ultrasound_info *info);
bm_status bm_cpu_ultrasound_westervelt_f32(
    const float *p_in, const float *pprev_in, const uint32_t *src_idx_in,
    const float *src_sig_in, const uint32_t *sens_idx_in, float *p_out,
    float *pprev_out, float *trace_out, float *diag_out,
    const bm_ultrasound_westervelt_params *params, bm_ultrasound_info *info);
bm_status bm_cpu_ultrasound_doppler_f32(
    const float *iq_in, float *vel_out, float *var_out, float *pow_out,
    float *r_out, const bm_ultrasound_doppler_params *params,
    bm_ultrasound_info *info);
bm_status bm_cpu_ultrasound_pat_f32(const float *data_in,
                                    const float *sensor_xy_in,
                                    const float *weight_in, float *data_out,
                                    const bm_ultrasound_pat_params *params,
                                    bm_ultrasound_info *info);

// GPU and whole-machine context. void * takes bridged id<MTLDevice>,
// id<MTLCommandQueue>, id<MTLCommandBuffer> and id<MTLBuffer>.
typedef struct bm_gpu_ultrasound bm_gpu_ultrasound;

bm_status bm_gpu_ultrasound_create(void *device, void *queue,
                                   bm_ultrasound_mode mode,
                                   bm_gpu_ultrasound **out, char *message,
                                   size_t message_size);
void bm_gpu_ultrasound_free(bm_gpu_ultrasound *ctx);

// Fixes the GPU share of BM_ULTRASOUND_HETERO splits to gpu_frac in (0, 1),
// or returns to measured calibration when gpu_frac == 0. Non-finite values
// return BM_ERR_NONFINITE; values outside [0, 1) return BM_ERR_RANGE.
bm_status bm_gpu_ultrasound_set_split(bm_gpu_ultrasound *ctx, float gpu_frac);

// Encoders append work to a caller's command buffer without waiting. Buffers
// may be MTLStorageModeShared or MTLStorageModePrivate with 4-byte-aligned
// offsets. Inputs are never read on the CPU, so earlier work in the same
// command buffer may produce them. Data-dependent errors land in the optional
// summary buffer.
bm_status bm_gpu_ultrasound_das_f32_encode(
    bm_gpu_ultrasound *ctx, void *cb, bm_ultrasound_buf iq_in,
    bm_ultrasound_buf elem_x_in, bm_ultrasound_buf img_out,
    bm_ultrasound_buf cf_out, bm_ultrasound_buf bmode_out,
    bm_ultrasound_buf summary, const bm_ultrasound_das_params *params);
bm_status bm_gpu_ultrasound_cpwc_f32_encode(
    bm_gpu_ultrasound *ctx, void *cb, bm_ultrasound_buf iq_in,
    bm_ultrasound_buf angles_in, bm_ultrasound_buf elem_x_in,
    bm_ultrasound_buf img_out, bm_ultrasound_buf diag_out,
    bm_ultrasound_buf summary, const bm_ultrasound_cpwc_params *params);
bm_status bm_gpu_ultrasound_stolt_f32_encode(
    bm_gpu_ultrasound *ctx, void *cb, bm_ultrasound_buf rf_in,
    bm_ultrasound_buf img_out, bm_ultrasound_buf summary,
    const bm_ultrasound_stolt_params *params);
bm_status bm_gpu_ultrasound_westervelt_f32_encode(
    bm_gpu_ultrasound *ctx, void *cb, bm_ultrasound_buf p_in,
    bm_ultrasound_buf pprev_in, bm_ultrasound_buf src_idx_in,
    bm_ultrasound_buf src_sig_in, bm_ultrasound_buf sens_idx_in,
    bm_ultrasound_buf p_out, bm_ultrasound_buf pprev_out,
    bm_ultrasound_buf trace_out, bm_ultrasound_buf diag_out,
    bm_ultrasound_buf summary, const bm_ultrasound_westervelt_params *params);
bm_status bm_gpu_ultrasound_doppler_f32_encode(
    bm_gpu_ultrasound *ctx, void *cb, bm_ultrasound_buf iq_in,
    bm_ultrasound_buf vel_out, bm_ultrasound_buf var_out,
    bm_ultrasound_buf pow_out, bm_ultrasound_buf r_out,
    bm_ultrasound_buf summary, const bm_ultrasound_doppler_params *params);
bm_status bm_gpu_ultrasound_pat_f32_encode(
    bm_gpu_ultrasound *ctx, void *cb, bm_ultrasound_buf data_in,
    bm_ultrasound_buf sensor_xy_in, bm_ultrasound_buf weight_in,
    bm_ultrasound_buf data_out, bm_ultrasound_buf summary,
    const bm_ultrasound_pat_params *params);

// Synchronous calls in the context's mode. BM_ULTRASOUND_CPU and
// BM_ULTRASOUND_HETERO need MTLStorageModeShared buffers (BM_ERR_ARG
// otherwise); BM_ULTRASOUND_AUTO runs on the GPU when any buffer is private.
// Safe for concurrent callers sharing ctx.
bm_status bm_gpu_ultrasound_das_f32(bm_gpu_ultrasound *ctx,
                                    bm_ultrasound_buf iq_in,
                                    bm_ultrasound_buf elem_x_in,
                                    bm_ultrasound_buf img_out,
                                    bm_ultrasound_buf cf_out,
                                    bm_ultrasound_buf bmode_out,
                                    const bm_ultrasound_das_params *params,
                                    bm_ultrasound_info *info);
bm_status bm_gpu_ultrasound_cpwc_f32(bm_gpu_ultrasound *ctx,
                                     bm_ultrasound_buf iq_in,
                                     bm_ultrasound_buf angles_in,
                                     bm_ultrasound_buf elem_x_in,
                                     bm_ultrasound_buf img_out,
                                     bm_ultrasound_buf diag_out,
                                     const bm_ultrasound_cpwc_params *params,
                                     bm_ultrasound_info *info);
bm_status bm_gpu_ultrasound_stolt_f32(bm_gpu_ultrasound *ctx,
                                      bm_ultrasound_buf rf_in,
                                      bm_ultrasound_buf img_out,
                                      const bm_ultrasound_stolt_params *params,
                                      bm_ultrasound_info *info);
bm_status bm_gpu_ultrasound_westervelt_f32(
    bm_gpu_ultrasound *ctx, bm_ultrasound_buf p_in, bm_ultrasound_buf pprev_in,
    bm_ultrasound_buf src_idx_in, bm_ultrasound_buf src_sig_in,
    bm_ultrasound_buf sens_idx_in, bm_ultrasound_buf p_out,
    bm_ultrasound_buf pprev_out, bm_ultrasound_buf trace_out,
    bm_ultrasound_buf diag_out, const bm_ultrasound_westervelt_params *params,
    bm_ultrasound_info *info);
bm_status bm_gpu_ultrasound_doppler_f32(
    bm_gpu_ultrasound *ctx, bm_ultrasound_buf iq_in, bm_ultrasound_buf vel_out,
    bm_ultrasound_buf var_out, bm_ultrasound_buf pow_out,
    bm_ultrasound_buf r_out, const bm_ultrasound_doppler_params *params,
    bm_ultrasound_info *info);
bm_status bm_gpu_ultrasound_pat_f32(bm_gpu_ultrasound *ctx,
                                    bm_ultrasound_buf data_in,
                                    bm_ultrasound_buf sensor_xy_in,
                                    bm_ultrasound_buf weight_in,
                                    bm_ultrasound_buf data_out,
                                    const bm_ultrasound_pat_params *params,
                                    bm_ultrasound_info *info);

#ifdef __cplusplus
}
#endif

#endif
