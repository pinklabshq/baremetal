// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_SAR_H
#define BAREMETAL_SAR_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Synthetic Aperture Radar (SAR) Backprojection,
// Omega-K Migration, Phase-Gradient Autofocus (PGA), and Interferometric SAR
// (InSAR) engine across 10-core normal-mode ARM64 NEON CPU, runtime-compiled
// Metal GPU (MTLMathModeSafe), and unified-memory concurrent GPU + CPU
// execution with zero Apple compute framework dependencies:
//   1. Matched-Filter Range Compression & Stretch Dechirp:
//      Frequency-domain LFM chirp matched filter IFFT(FFT(raw) * conj(FFT(w*ref)))
//      and optional time-domain stretch dechirp FFT(raw * conj(ref) * w) with
//      Rectangular, Hann, Hamming, and 5-bar -40 dB Taylor sidelobe weighting.
//   2. Arbitrary-Trajectory 3D Time-Domain Backprojection (TDBP):
//      Coherent SLC image formation from arbitrary curved 3D sensor paths and
//      ground elevation DEMs using 48-bit compensated two-way slant range and
//      carrier-phase reduction exp(+j * 4*pi*f_c/c * (R_k - R_ref)) with
//      linear, 4-tap Catmull-Rom cubic, or 8-tap Hann-windowed sinc range
//      interpolation.
//   3. Wavenumber-Domain Omega-K (w-k) Migration with Stolt Interpolation:
//      Single-CB 2D azimuth-range FFT, exact unitary Reference Function
//      Multiply exp(+j * (R_ref * sqrt(k_r^2 - k_x^2) - R_ref * k_r)), exact
//      Stolt change-of-variables mapping k_y = sqrt(k_r^2 - k_x^2) for
//      broadside and squinted stripmap geometries, and 2D inverse FFT.
//   4. Iterative Phase-Gradient Autofocus (PGA):
//      Single-CB Wahl-Eichel maximum-likelihood azimuth phase-error estimator
//      with strongest-target selection per range bin, zero-Doppler circular
//      shift, profile-adaptive or geometric azimuth windowing, cumulative
//      phase integration with linear-ramp detrending, and phase compensation.
//   5. Interferometric SAR (InSAR) Coherence, Goldstein Filter & 2D DCT-WLS
//      Phase Unwrapping:
//      Multilook complex interferogram I = <slc1 * conj(slc2)>, exact complex
//      coherence magnitude gamma in [0, 1], wrapped phase psi = arg(I),
//      50%-overlap 4-color Goldstein adaptive spectral filtering, and exact
//      2D DCT-II Neumann Poisson / DCT-preconditioned WLS-PCG unwrapping.
//
// Complex float32 layout and composable Metal _encode conventions:
//   - Complex float32 arrays store interleaved {re, im} float pairs (8 bytes).
//   - Every buffer byte offset passed to _encode APIs must be 4-byte aligned
//     (off4 = 4u is supported on every buffer slot).
//   - Every _encode API accepts an optional summary_buf (16 bytes, 4 floats)
//     reporting distinct status codes in summary_out[3]:
//       0.0f = BM_OK, 1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE.

#define BM_SAR_MAX_THREADS 16u
#define BM_SAR_MIN_FFT 16u
#define BM_SAR_MAX_FFT 16384u
#define BM_SAR_MAX_2D_FFT 4096u
#define BM_SAR_MAX_PGA_ITERS 32u
#define BM_SAR_MAX_ML_RADIUS 15u
#define BM_SAR_MAX_WLS_ITERS 128u
#define BM_SAR_SUMMARY_FLOATS 4u
#define BM_SAR_C_LIGHT_DEFAULT 299792458.0f

// Operation flag bits (validated per operation; unknown bits return BM_ERR_ARG).
#define BM_SAR_FLAG_REF_IS_SPECTRUM (1u << 0)
#define BM_SAR_FLAG_DECHIRP (1u << 1)
#define BM_SAR_FLAG_OMEGA_K_RFM_ONLY (1u << 2)
#define BM_SAR_FLAG_PGA_GEOMETRIC_WIN (1u << 3)
#define BM_SAR_FLAG_INSAR_FIXED_ITERS (1u << 4)

// Execution placement for bm_gpu_sar.
typedef enum bm_sar_mode {
    BM_SAR_AUTO = 0,
    BM_SAR_GPU = 1,
    BM_SAR_CPU = 2,
    BM_SAR_HETERO = 3
} bm_sar_mode;

// Sidelobe taper window for range compression and stretch dechirp.
//   RECT:    w[i] = 1
//   HANN:    w[i] = 0.5 - 0.5 * cos(2*pi*(i + 0.5) / L)
//   HAMMING: w[i] = 0.54 - 0.46 * cos(2*pi*(i + 0.5) / L)
//   TAYLOR:  5-bar -40 dB peak-normalized Taylor cosine series
typedef enum bm_sar_window {
    BM_SAR_WIN_RECT = 0,
    BM_SAR_WIN_HANN = 1,
    BM_SAR_WIN_HAMMING = 2,
    BM_SAR_WIN_TAYLOR = 3
} bm_sar_window;

// Range / wavenumber interpolation kernel for TDBP and Omega-K Stolt mapping.
//   LINEAR: 2-tap linear interpolation
//   CUBIC:  4-tap Catmull-Rom cubic interpolation
//   SINC8:  8-tap Hann-windowed sinc interpolation
typedef enum bm_sar_interp {
    BM_SAR_INTERP_LINEAR = 0,
    BM_SAR_INTERP_CUBIC = 1,
    BM_SAR_INTERP_SINC8 = 2
} bm_sar_interp;

// 1. Matched-filter range compression & stretch dechirp parameters.
//   raw: [n_az, n_range] complex float32
//   ref: [ref_len] complex float32 (or [n_fft] if BM_SAR_FLAG_REF_IS_SPECTRUM)
//   out: [n_az, out_len] complex float32 (out_len == 0 -> n_range)
// Supports exact in-place out == raw when out_len == n_range.
typedef struct bm_sar_range_compress_params {
    uint32_t n_az;
    uint32_t n_range;
    uint32_t ref_len;
    uint32_t n_fft;   // 0 -> auto pow2 >= max(16, n_range, ref_len), <= 16384
    uint32_t out_len; // 0 -> n_range; else 1 .. resolved n_fft
    bm_sar_window window;
    uint32_t threads; // 0 -> all performance cores
    uint32_t flags;   // 0, REF_IS_SPECTRUM, or DECHIRP (mutually exclusive)
} bm_sar_range_compress_params;

// 2. Arbitrary-trajectory 3D Time-Domain Backprojection (TDBP) parameters.
//   rc_data:    [n_az, n_range] complex float32 (range-compressed pulses)
//   sensor_pos: [n_az, 3] float32 (x_k, y_k, z_k in meters)
//   dem:        optional [ny, nx] float32 ground elevation z(y, x) (NULL -> z0)
//   slc_out:    [ny, nx] complex float32
typedef struct bm_sar_backproject_params {
    uint32_t ny;
    uint32_t nx;
    uint32_t n_az;
    uint32_t n_range;
    float x0;
    float y0;
    float z0;
    float dx;        // > 0
    float dy;        // > 0
    float r0;        // >= 0
    float dr;        // > 0
    float f_carrier; // >= 0 (Hz)
    float c_light;   // 0.0f -> 299792458.0f; else > 0 (m/s)
    float r_ref;     // optional reference slant range subtracted from phase (m)
    bm_sar_interp interp;
    uint32_t threads; // 0 -> all performance cores
    uint32_t flags;   // reserved (must be 0)
} bm_sar_backproject_params;

// 3. Wavenumber-domain Omega-K migration parameters.
//   rc_in:   [n_az, n_range] complex float32 (range-compressed stripmap echoes)
//   slc_out: [n_az, n_range] complex float32 (supports in-place slc_out == rc_in)
typedef struct bm_sar_omega_k_params {
    uint32_t n_az;    // power of 2 in [16, 4096]
    uint32_t n_range; // power of 2 in [16, 4096]
    float dx_az;      // azimuth sensor spacing (m, > 0)
    float dr;         // slant-range sample spacing (m, > 0)
    float r0;         // near slant range of range bin 0 (m, >= 0)
    float r_ref;      // 0.0f -> r0 + 0.5 * n_range * dr; else > 0 (m)
    float f_carrier;  // carrier frequency (Hz, > 0)
    float c_light;    // 0.0f -> 299792458.0f; else > 0 (m/s)
    float squint_rad; // squint angle in (-1.4f, 1.4f) rad (0 = broadside)
    bm_sar_interp interp;
    uint32_t threads; // 0 -> all performance cores
    uint32_t flags;   // 0 or BM_SAR_FLAG_OMEGA_K_RFM_ONLY
} bm_sar_omega_k_params;

// 4. Iterative Phase-Gradient Autofocus (PGA) parameters.
//   slc_in:        [n_az, n_range] complex float32
//   slc_out:       [n_az, n_range] complex float32 (supports in-place)
//   phase_err_out: optional [n_az] float32 (estimated phase error in standard
//                  FFT azimuth bin order, radians)
typedef struct bm_sar_pga_params {
    uint32_t n_az;          // power of 2 in [16, 4096]
    uint32_t n_range;       // >= 1
    uint32_t n_iters;       // 1 .. 32
    uint32_t init_half_win; // 0 -> n_az / 4; else 1 .. n_az / 2
    uint32_t min_half_win;  // 0 -> auto in [2, 8]; else 1 .. resolved init
    float win_thresh_ratio; // 0.0f -> 0.02f; else in (0, 1)
    uint32_t threads;       // 0 -> all performance cores
    uint32_t flags;         // 0 or BM_SAR_FLAG_PGA_GEOMETRIC_WIN
} bm_sar_pga_params;

// 5. Interferometric SAR (InSAR) coherence, multilook, Goldstein filter &
//    2D DCT-II Poisson / WLS-PCG phase unwrapping parameters.
//   slc1:          [ny, nx] complex float32 (master SLC)
//   slc2:          [ny, nx] complex float32 (slave SLC)
//   unwrapped_out: [ny, nx] float32 (required, zero-mean unwrapped phase)
//   coherence_out: optional [ny, nx] float32 (gamma in [0, 1])
//   wrapped_out:   optional [ny, nx] float32 (psi in (-pi, pi])
//   interf_out:    optional [ny, nx] complex float32 (filtered interferogram)
typedef struct bm_sar_insar_params {
    uint32_t ny;              // power of 2 in [16, 4096]
    uint32_t nx;              // power of 2 in [16, 4096]
    uint32_t ml_ry;           // multilook Y half-width in [0, 15]
    uint32_t ml_rx;           // multilook X half-width in [0, 15]
    float goldstein_alpha;    // in [0.0f, 1.0f]; 0.0f disables Goldstein
    uint32_t goldstein_patch; // 0 -> 32; else {16, 32, 64} <= min(ny, nx)
    uint32_t wls_iters;       // 0 -> direct 2D DCT-II Poisson; 1..128 -> PCG
    float wls_rtol;           // 0.0f -> 1e-5f; relative residual tol (> 0)
    float weight_floor;       // 0.0f -> 1e-3f; min coherence^2 weight in (0,1]
    uint32_t threads;         // 0 -> all performance cores
    uint32_t flags;           // 0 or BM_SAR_FLAG_INSAR_FIXED_ITERS
} bm_sar_insar_params;

// Optional execution diagnostics returned by synchronous CPU/GPU calls.
// Pass NULL on timed GPU loops to stay on shared-event spin-wait without
// timestamp readback overhead.
typedef struct bm_sar_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iters_used;
    uint32_t converged;
    uint32_t final_half_win;
    double input_energy;
    double output_energy;
    double peak_mag;
    double mean_coherence;
    double final_rel_res;
    double gpu_ns;
} bm_sar_info;

// Pure parameter helpers, LFM chirp generator, and validators.
uint32_t bm_sar_next_pow2(uint32_t n, uint32_t min_pow2);
bm_status bm_sar_gen_lfm_chirp_f32(float *ref_out, uint32_t ref_len,
                                   float chirp_rate_hz_s, float fs_hz);
bm_status bm_sar_range_compress_params_check(
    const bm_sar_range_compress_params *params);
bm_status bm_sar_backproject_params_check(
    const bm_sar_backproject_params *params);
bm_status bm_sar_omega_k_params_check(const bm_sar_omega_k_params *params);
bm_status bm_sar_pga_params_check(const bm_sar_pga_params *params);
bm_status bm_sar_insar_params_check(const bm_sar_insar_params *params);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Safe for concurrent callers sharing no mutable output ranges.
// ---------------------------------------------------------------------------

bm_status bm_cpu_sar_range_compress_f32(
    const float *raw, const float *ref, float *out,
    const bm_sar_range_compress_params *params, bm_sar_info *info);

bm_status bm_cpu_sar_backproject_f32(
    const float *rc_data, const float *sensor_pos, const float *dem,
    float *slc_out, const bm_sar_backproject_params *params, bm_sar_info *info);

bm_status bm_cpu_sar_omega_k_f32(const float *rc_in, float *slc_out,
                                 const bm_sar_omega_k_params *params,
                                 bm_sar_info *info);

bm_status bm_cpu_sar_pga_autofocus_f32(const float *slc_in, float *slc_out,
                                       float *phase_err_out,
                                       const bm_sar_pga_params *params,
                                       bm_sar_info *info);

bm_status bm_cpu_sar_insar_unwrap_f32(const float *slc1, const float *slc2,
                                      float *unwrapped_out,
                                      float *coherence_out, float *wrapped_out,
                                      float *interf_out,
                                      const bm_sar_insar_params *params,
                                      bm_sar_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) SAR Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_sar bm_gpu_sar;

// Creates a thread-safe Metal GPU / whole-machine SAR engine.
// Either or both of device and queue may be NULL; passing both requires
// queue.device == device. Shaders compile at runtime under MTLMathModeSafe
// into a per-device cached MTLLibrary.
bm_status bm_gpu_sar_create(void *device, void *queue, bm_sar_mode mode,
                            bm_gpu_sar **out, char *message,
                            size_t message_size);

// Releases all Metal resources and scratch pools owned by ctx. NULL is a no-op.
void bm_gpu_sar_free(bm_gpu_sar *ctx);

// Overrides the GPU workload fraction in (0.0f, 1.0f) for BM_SAR_HETERO splits,
// or restores shape-key-aware adaptive calibration when gpu_frac == 0.0f.
bm_status bm_gpu_sar_set_split(bm_gpu_sar *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// offsets (off4 = 4u supported everywhere). Validate all bounds, overlaps
// (M x M and M x N), and pipeline threadgroup limits, and pre-allocate ALL
// scratch BEFORE opening any compute encoder on cb. Recycle scratch via a
// per-slot MTLSharedEvent pool with zero completion handlers.
//
// Documented exact output byte lengths (verified with 0xA5 guard canaries
// immediately following off + documented_bytes):
//   - range_compress_f32_encode: out (n_az * out_len * 8 B),
//                                optional summary (16 B)
//   - backproject_f32_encode:    slc_out (ny * nx * 8 B),
//                                optional summary (16 B)
//   - omega_k_f32_encode:        slc_out (n_az * n_range * 8 B),
//                                optional summary (16 B)
//   - pga_autofocus_f32_encode:  slc_out (n_az * n_range * 8 B),
//                                optional phase_err (n_az * 4 B),
//                                optional summary (16 B)
//   - insar_unwrap_f32_encode:   unwrapped (ny * nx * 4 B),
//                                optional coherence (ny * nx * 4 B),
//                                optional wrapped (ny * nx * 4 B),
//                                optional interf (ny * nx * 8 B),
//                                optional summary (16 B)

bm_status bm_gpu_sar_range_compress_f32_encode(
    bm_gpu_sar *ctx, void *cb, void *raw_buf, size_t raw_off, void *ref_buf,
    size_t ref_off, void *out_buf, size_t out_off, void *summary_buf,
    size_t summary_off, const bm_sar_range_compress_params *params);

bm_status bm_gpu_sar_backproject_f32_encode(
    bm_gpu_sar *ctx, void *cb, void *rc_buf, size_t rc_off, void *pos_buf,
    size_t pos_off, void *dem_buf, size_t dem_off, void *slc_out_buf,
    size_t slc_out_off, void *summary_buf, size_t summary_off,
    const bm_sar_backproject_params *params);

bm_status bm_gpu_sar_omega_k_f32_encode(
    bm_gpu_sar *ctx, void *cb, void *rc_in_buf, size_t rc_in_off,
    void *slc_out_buf, size_t slc_out_off, void *summary_buf,
    size_t summary_off, const bm_sar_omega_k_params *params);

bm_status bm_gpu_sar_pga_autofocus_f32_encode(
    bm_gpu_sar *ctx, void *cb, void *slc_in_buf, size_t slc_in_off,
    void *slc_out_buf, size_t slc_out_off, void *phase_err_buf,
    size_t phase_err_off, void *summary_buf, size_t summary_off,
    const bm_sar_pga_params *params);

bm_status bm_gpu_sar_insar_unwrap_f32_encode(
    bm_gpu_sar *ctx, void *cb, void *slc1_buf, size_t slc1_off, void *slc2_buf,
    size_t slc2_off, void *unwrapped_buf, size_t unwrapped_off,
    void *coherence_buf, size_t coherence_off, void *wrapped_buf,
    size_t wrapped_off, void *interf_buf, size_t interf_off, void *summary_buf,
    size_t summary_off, const bm_sar_insar_params *params);

// Synchronous operations honoring ctx's configured bm_sar_mode (AUTO, GPU, CPU,
// or HETERO). Strictly reject MTLStorageModePrivate on EVERY active buffer slot
// under BM_SAR_CPU and BM_SAR_HETERO with BM_ERR_ARG; support
// MTLStorageModePrivate cleanly under BM_SAR_GPU and BM_SAR_AUTO (including
// minimal edge shapes). Safe for concurrent callers sharing ctx.

bm_status bm_gpu_sar_range_compress_f32(
    bm_gpu_sar *ctx, void *raw_buf, void *ref_buf, void *out_buf,
    const bm_sar_range_compress_params *params, bm_sar_info *info);

bm_status bm_gpu_sar_backproject_f32(
    bm_gpu_sar *ctx, void *rc_buf, void *pos_buf, void *dem_buf,
    void *slc_out_buf, const bm_sar_backproject_params *params,
    bm_sar_info *info);

bm_status bm_gpu_sar_omega_k_f32(bm_gpu_sar *ctx, void *rc_in_buf,
                                 void *slc_out_buf,
                                 const bm_sar_omega_k_params *params,
                                 bm_sar_info *info);

bm_status bm_gpu_sar_pga_autofocus_f32(bm_gpu_sar *ctx, void *slc_in_buf,
                                       void *slc_out_buf, void *phase_err_buf,
                                       const bm_sar_pga_params *params,
                                       bm_sar_info *info);

bm_status bm_gpu_sar_insar_unwrap_f32(bm_gpu_sar *ctx, void *slc1_buf,
                                      void *slc2_buf, void *unwrapped_buf,
                                      void *coherence_buf, void *wrapped_buf,
                                      void *interf_buf,
                                      const bm_sar_insar_params *params,
                                      bm_sar_info *info);

#ifdef __cplusplus
}
#endif

#endif
