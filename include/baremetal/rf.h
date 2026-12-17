// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_RF_H
#define BAREMETAL_RF_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Phased-Array Radar and Sonar Signal Processing Engine
// across 10-core ARM64 NEON + Dual-SME2 CPU, runtime-compiled Metal GPU
// (MTLMathModeSafe), and unified-memory concurrent GPU + CPU execution (zero
// Apple compute framework dependencies):
//   1. Batched Linear-FM Pulse Compression (fast-time FFT matched filter
//      IFFT(FFT(x) * conj(FFT(ref))) up to n_fft = 16384) and Single-CB Fused
//      Range-Doppler Map (fast-time matched filter + Hann/Hamming/Blackman/
//      Taylor slow-time Doppler FFT + coherent, non-coherent, or per-RX power
//      and dB integration).
//   2. Single-CB 2D Constant False Alarm Rate Target Detector (CA-CFAR,
//      OS-CFAR, GO-CFAR, SO-CFAR) with configurable guard/training cells,
//      periodic Doppler wrap, mirror/zero range boundaries, optional 3x3
//      local-peak NMS, and deterministic compacted detection lists.
//   3. Zero-Materialization 3D Time-Domain Delay-and-Sum (DAS) Beamforming
//      (linear or 4-tap Catmull-Rom cubic interpolation across real RF or
//      complex baseband I/Q with optional apodization and two-way TX geometry)
//      and Narrowband Frequency-Domain Phased-Array Beamforming (Y = W^H X).
//   4. Single-CB Adaptive MVDR (Capon) Beamforming (spatial covariance with
//      optional Forward-Backward Spatial Smoothing + Hermitian Cholesky
//      spectrum & distortionless weights) and Subspace MUSIC Direction-of-
//      Arrival Estimation (exact parallel Hermitian cyclic-Jacobi
//      eigendecomposition + noise-subspace pseudospectrum).
//
// Complex float32 layout & composable Metal _encode API conventions:
//   - Interleaved complex float32 values are stored as consecutive {re, im}
//     float pairs (2 floats = 8 bytes per complex sample).
//   - All float, uint32_t, bm_rf_cfar_det, and uint8_t buffer byte offsets
//     passed to _encode APIs must be 4-byte aligned (off4 = 4u is supported on
//     every buffer slot).
//   - Every _encode API accepts an optional summary_buf (16 bytes, 4 floats)
//     reporting distinct status codes in summary_out[3]:
//       0.0f = BM_OK, 1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE.

#define BM_RF_MAX_THREADS 16u
#define BM_RF_MIN_FFT 16u
#define BM_RF_MAX_FFT 16384u
#define BM_RF_MAX_DOPPLER_FFT 4096u
#define BM_RF_CFAR_MAX_HALF_WIN 64u
#define BM_RF_CFAR_OS_MAX_TRAIN 256u
#define BM_RF_DOA_MAX_RX 64u
#define BM_RF_DOA_MAX_JACOBI_SWEEPS 32u
#define BM_RF_SUMMARY_FLOATS 4u

// Operation flag bits (validated per operation; unknown bits return BM_ERR_ARG).
#define BM_RF_FLAG_REF_IS_SPECTRUM (1u << 0)
#define BM_RF_FLAG_SKIP_PULSE_COMPRESS (1u << 1)
#define BM_RF_FLAG_DOPPLER_SHIFT (1u << 2)
#define BM_RF_FLAG_CFAR_NMS_3X3 (1u << 3)
#define BM_RF_FLAG_DAS_TWO_WAY (1u << 4)
#define BM_RF_FLAG_PER_POINT_APOD (1u << 5)
#define BM_RF_FLAG_NO_CONJ_W (1u << 6)
#define BM_RF_FLAG_DOA_FBSS (1u << 7)
#define BM_RF_FLAG_PER_BIN_STEERING (1u << 8)
#define BM_RF_FLAG_OUT_LOG_DB (1u << 9)

// Execution placement for bm_gpu_rf.
typedef enum bm_rf_mode {
    BM_RF_AUTO = 0,
    BM_RF_GPU = 1,
    BM_RF_CPU = 2,
    BM_RF_HETERO = 3
} bm_rf_mode;

// Spectral taper window applied along fast-time or slow-time axes.
//   RECT:     w[n] = 1
//   HANN:     w[n] = 0.5 - 0.5 * cos(2*pi*n / L)
//   HAMMING:  w[n] = 0.54 - 0.46 * cos(2*pi*n / L)
//   BLACKMAN: w[n] = 0.42 - 0.5 * cos(2*pi*n / L) + 0.08 * cos(4*pi*n / L)
//   TAYLOR:   4-bar -35 dB peak-normalized Taylor cosine series
typedef enum bm_rf_window {
    BM_RF_WIN_RECT = 0,
    BM_RF_WIN_HANN = 1,
    BM_RF_WIN_HAMMING = 2,
    BM_RF_WIN_BLACKMAN = 3,
    BM_RF_WIN_TAYLOR = 4
} bm_rf_window;

// RX channel integration mode for Range-Doppler maps.
//   NONCOHERENT: P[d, r] = sum_rx |D[rx, d, r]|^2       -> [n_doppler, n_range]
//   COHERENT:    P[d, r] = |sum_rx D[rx, d, r]|^2       -> [n_doppler, n_range]
//   PER_RX:      P[rx, d, r] = |D[rx, d, r]|^2          -> [n_rx, n_doppler, n_range]
typedef enum bm_rf_rd_combine {
    BM_RF_RD_NONCOHERENT = 0,
    BM_RF_RD_COHERENT = 1,
    BM_RF_RD_PER_RX = 2
} bm_rf_rd_combine;

// Output scale for Range-Doppler maps.
typedef enum bm_rf_rd_output {
    BM_RF_OUT_POWER = 0,
    BM_RF_OUT_LOG_DB = 1
} bm_rf_rd_output;

// 2D CFAR background noise estimator variants.
typedef enum bm_rf_cfar_method {
    BM_RF_CFAR_CA = 0,
    BM_RF_CFAR_OS = 1,
    BM_RF_CFAR_GO = 2,
    BM_RF_CFAR_SO = 3
} bm_rf_cfar_method;

// Range-axis boundary policy for 2D CFAR (Doppler axis is always periodic).
typedef enum bm_rf_cfar_range_bc {
    BM_RF_RANGE_BC_MIRROR = 0,
    BM_RF_RANGE_BC_ZERO = 1
} bm_rf_cfar_range_bc;

// Signal sample representation for time-domain Delay-and-Sum beamforming.
typedef enum bm_rf_signal_kind {
    BM_RF_SIGNAL_REAL = 0,
    BM_RF_SIGNAL_COMPLEX = 1
} bm_rf_signal_kind;

// Fractional-sample interpolation kernel for time-domain DAS beamforming.
typedef enum bm_rf_das_interp {
    BM_RF_INTERP_LINEAR = 0,
    BM_RF_INTERP_CUBIC = 1
} bm_rf_das_interp;

// Adaptive / subspace Direction-of-Arrival estimator variant.
typedef enum bm_rf_doa_method {
    BM_RF_DOA_MVDR = 0,
    BM_RF_DOA_MUSIC = 1
} bm_rf_doa_method;

// Compacted 2D CFAR target detection entry (20 bytes, 4-byte aligned).
typedef struct bm_rf_cfar_det {
    uint32_t map_idx;
    uint32_t doppler_idx;
    uint32_t range_idx;
    float power;
    float snr;
} bm_rf_cfar_det;

// 1a. Batched fast-time FFT matched-filter pulse compression parameters.
//   x:   [batch, n_samples] complex float32
//   ref: [ref_len] complex float32 (or [n_fft] if BM_RF_FLAG_REF_IS_SPECTRUM)
//   out: [batch, out_len] complex float32 (out_len == 0 -> n_samples)
// Supports exact in-place out == x when out_len == n_samples.
typedef struct bm_rf_pulse_compress_params {
    uint32_t batch;
    uint32_t n_samples;
    uint32_t ref_len;
    uint32_t n_fft;   // 0 -> auto pow2 >= max(16, n_samples, ref_len), <= 16384
    uint32_t out_len; // 0 -> n_samples; else 1 .. resolved n_fft
    bm_rf_window window;
    uint32_t threads; // 0 -> all performance cores
    uint32_t flags;   // 0 or BM_RF_FLAG_REF_IS_SPECTRUM
} bm_rf_pulse_compress_params;

// 1b. Fused Range-Doppler map parameters.
//   cpi:    [n_rx, n_pulses, n_samples] complex float32
//   ref:    [ref_len] complex float32 (NULL iff BM_RF_FLAG_SKIP_PULSE_COMPRESS)
//   rd_out: [n_doppler, n_range] (NONCOHERENT/COHERENT) or
//           [n_rx, n_doppler, n_range] (PER_RX) real float32
typedef struct bm_rf_range_doppler_params {
    uint32_t n_rx;
    uint32_t n_pulses;
    uint32_t n_samples;
    uint32_t ref_len;     // 0 iff BM_RF_FLAG_SKIP_PULSE_COMPRESS
    uint32_t n_fft_range; // 0 -> auto pow2 >= max(16, n_samples, ref_len), <= 16384
    uint32_t n_range;     // 0 -> n_samples; else 1 .. resolved n_fft_range
    uint32_t n_doppler;   // 0 -> auto pow2 >= max(16, n_pulses), <= 4096
    bm_rf_window fast_window;
    bm_rf_window slow_window;
    bm_rf_rd_combine combine;
    bm_rf_rd_output output;
    float log_floor;  // 0.0f -> 1e-12f; must be finite and >= 0.0f
    uint32_t threads; // 0 -> all performance cores
    uint32_t flags;   // REF_IS_SPECTRUM | SKIP_PULSE_COMPRESS | DOPPLER_SHIFT
} bm_rf_range_doppler_params;

// 2. 2D Constant False Alarm Rate detector parameters.
//   power_maps:    [n_maps, n_doppler, n_range] real float32 (finite, >= 0)
//   det_mask_out:  optional [n_maps, n_doppler, n_range] uint8_t (0 or 1)
//   threshold_out: optional [n_maps, n_doppler, n_range] real float32
//   dets_out:      optional [max_dets] bm_rf_cfar_det (deterministic order)
//   det_count_out: optional uint32_t[1] (total detections before truncation)
typedef struct bm_rf_cfar2d_params {
    uint32_t n_maps;
    uint32_t n_doppler;
    uint32_t n_range;
    uint32_t guard_doppler;
    uint32_t guard_range;
    uint32_t train_doppler;
    uint32_t train_range;
    bm_rf_cfar_method method;
    bm_rf_cfar_range_bc range_bc;
    uint32_t os_rank; // 0-based order statistic in [0, N_train - 1] for OS-CFAR
    float alpha;      // finite > 0.0f false-alarm multiplier
    uint32_t max_dets;
    uint32_t threads; // 0 -> all performance cores
    uint32_t flags;   // 0 or BM_RF_FLAG_CFAR_NMS_3X3
} bm_rf_cfar2d_params;

// 3a. 3D Time-Domain Delay-and-Sum (DAS) beamforming parameters.
//   rx_data:   [n_rx, n_samples] float (REAL) or complex float32 (COMPLEX)
//   rx_pos:    [n_rx, 3] float sensor coordinates (meters)
//   focal_pts: [n_pts, 3] float 3D focal coordinates (meters)
//   apod:      optional [n_rx] or [n_pts, n_rx] (PER_POINT_APOD) real float32
//   out:       [n_pts] float (REAL) or complex float32 (COMPLEX)
typedef struct bm_rf_das_params {
    uint32_t n_rx;
    uint32_t n_samples;
    uint32_t n_pts;
    bm_rf_signal_kind signal_kind;
    bm_rf_das_interp interp;
    float fs;        // sampling frequency (Hz), finite > 0
    float c_sound;   // wave propagation speed (m/s), finite > 0
    float t0;        // recording start time (s), finite
    float f_carrier; // optional baseband carrier demodulation frequency (Hz)
    float tx_pos[3]; // TX origin (m) used when BM_RF_FLAG_DAS_TWO_WAY is set
    uint32_t threads;
    uint32_t flags;  // DAS_TWO_WAY | PER_POINT_APOD
} bm_rf_das_params;

// 3b. Narrowband frequency-domain phased-array beamforming parameters.
//   W: [n_freq, n_beams, n_rx] complex float32 (row b is beam b weight vector)
//   X: [n_freq, n_rx, n_snap] complex float32
//   Y: [n_freq, n_beams, n_snap] complex float32
// Computes Y[f, b, s] = sum_r conj(W[f, b, r]) * X[f, r, s] (or without conj
// when BM_RF_FLAG_NO_CONJ_W is set).
typedef struct bm_rf_beamform_freq_params {
    uint32_t n_freq;
    uint32_t n_beams;
    uint32_t n_rx;
    uint32_t n_snap;
    uint32_t threads;
    uint32_t flags; // 0 or BM_RF_FLAG_NO_CONJ_W
} bm_rf_beamform_freq_params;

// 4. Batched adaptive MVDR (Capon) & subspace MUSIC DoA parameters.
//   X:               [n_bins, n_rx, n_snap] complex float32 (n_rx <= 64)
//   steering:        [n_grid, n_rx] or [n_bins, n_grid, n_rx] complex float32
//   spectrum_out:    [n_bins, n_grid] real float32
//   weights_out:     optional [n_bins, n_grid, n_rx] complex float32 (MVDR only)
//   eigenvalues_out: optional [n_bins, n_rx] real float32 (MUSIC only, ascending)
typedef struct bm_rf_doa_params {
    uint32_t n_bins;
    uint32_t n_rx;
    uint32_t n_snap;
    uint32_t n_grid;
    uint32_t n_sources; // MUSIC: 1 .. n_rx - 1; MVDR: ignored (0 allowed)
    bm_rf_doa_method method;
    float diag_load;          // >= 0.0f finite diagonal loading delta
    float floor_eps;          // 0.0f -> 1e-12f; finite >= 0.0f
    uint32_t max_jacobi_sweeps; // 0 -> 12; 1 .. 32 for MUSIC
    uint32_t threads;
    uint32_t flags; // DOA_FBSS | PER_BIN_STEERING | OUT_LOG_DB
} bm_rf_doa_params;

// Optional execution diagnostics returned by synchronous CPU/GPU calls.
// Pass NULL on hot GPU loops to stay on shared-event spin-wait without
// timestamp readback overhead.
typedef struct bm_rf_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t det_count;
    uint32_t jacobi_sweeps;
    double peak_value;
    double gpu_ns;
} bm_rf_info;

// Pure parameter helpers and validators.
uint32_t bm_rf_next_pow2(uint32_t n, uint32_t min_pow2);
uint32_t bm_rf_cfar2d_train_count(uint32_t guard_d, uint32_t guard_r,
                                  uint32_t train_d, uint32_t train_r);
bm_status bm_rf_pulse_compress_params_check(
    const bm_rf_pulse_compress_params *params);
bm_status bm_rf_range_doppler_params_check(
    const bm_rf_range_doppler_params *params);
bm_status bm_rf_cfar2d_params_check(const bm_rf_cfar2d_params *params);
bm_status bm_rf_das_params_check(const bm_rf_das_params *params);
bm_status bm_rf_beamform_freq_params_check(
    const bm_rf_beamform_freq_params *params);
bm_status bm_rf_doa_params_check(const bm_rf_doa_params *params);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core ARM64 NEON + Dual-SME2)
// Safe for concurrent callers sharing no mutable output ranges.
// ---------------------------------------------------------------------------

bm_status bm_cpu_rf_pulse_compress_f32(const float *x, const float *ref,
                                       float *out,
                                       const bm_rf_pulse_compress_params *params,
                                       bm_rf_info *info);

bm_status bm_cpu_rf_range_doppler_f32(const float *cpi, const float *ref,
                                      float *rd_out,
                                      const bm_rf_range_doppler_params *params,
                                      bm_rf_info *info);

bm_status bm_cpu_rf_cfar2d_f32(const float *power_maps, uint8_t *det_mask_out,
                               float *threshold_out, bm_rf_cfar_det *dets_out,
                               uint32_t *det_count_out,
                               const bm_rf_cfar2d_params *params,
                               bm_rf_info *info);

bm_status bm_cpu_rf_beamform_das_f32(const float *rx_data, const float *rx_pos,
                                     const float *focal_pts, const float *apod,
                                     float *out, const bm_rf_das_params *params,
                                     bm_rf_info *info);

bm_status bm_cpu_rf_beamform_freq_f32(const float *W, const float *X, float *Y,
                                      const bm_rf_beamform_freq_params *params,
                                      bm_rf_info *info);

bm_status bm_cpu_rf_mvdr_music_f32(const float *X, const float *steering,
                                   float *spectrum_out, float *weights_out,
                                   float *eigenvalues_out,
                                   const bm_rf_doa_params *params,
                                   bm_rf_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core CPU) RF Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_rf bm_gpu_rf;

// Creates a thread-safe Metal GPU / whole-machine RF signal processing engine.
// Either or both of device and queue may be NULL; passing both requires
// queue.device == device. Shaders compile at runtime under MTLMathModeSafe into
// a per-device cached MTLLibrary.
bm_status bm_gpu_rf_create(void *device, void *queue, bm_rf_mode mode,
                           bm_gpu_rf **out, char *message, size_t message_size);

// Releases all Metal resources and scratch pools owned by ctx. NULL is a no-op.
void bm_gpu_rf_free(bm_gpu_rf *ctx);

// Overrides the GPU workload fraction in (0.0f, 1.0f) for BM_RF_HETERO splits,
// or restores shape-key-aware adaptive calibration when gpu_frac == 0.0f.
bm_status bm_gpu_rf_set_split(bm_gpu_rf *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// offsets (off4 = 4u supported everywhere). Validate all bounds, overlaps
// (M x M and M x N), and pipeline threadgroup limits, and pre-allocate ALL
// scratch BEFORE opening any compute encoder on cb. Recycle scratch via a
// per-slot MTLSharedEvent pool with zero completion handlers.
//
// Documented exact output byte lengths (verified with 0xA5 guard canaries
// immediately following off + documented_bytes):
//   - pulse_compress_f32_encode: out (batch * out_len * 8 B),
//                                optional summary (16 B)
//   - range_doppler_f32_encode:  rd_out (maps * n_doppler * n_range * 4 B,
//                                where maps = n_rx for PER_RX else 1),
//                                optional summary (16 B)
//   - cfar2d_f32_encode:         optional det_mask (n_maps * n_doppler * n_range B),
//                                optional threshold (n_maps * n_doppler * n_range * 4 B),
//                                optional dets (max_dets * 20 B),
//                                optional det_count (4 B),
//                                optional summary (16 B)
//   - beamform_das_f32_encode:   out (n_pts * (4 or 8) B),
//                                optional summary (16 B)
//   - beamform_freq_f32_encode:  Y (n_freq * n_beams * n_snap * 8 B),
//                                optional summary (16 B)
//   - mvdr_music_f32_encode:     spectrum (n_bins * n_grid * 4 B),
//                                optional weights (n_bins * n_grid * n_rx * 8 B),
//                                optional eigenvalues (n_bins * n_rx * 4 B),
//                                optional summary (16 B)

bm_status bm_gpu_rf_pulse_compress_f32_encode(
    bm_gpu_rf *ctx, void *cb, void *x_buf, size_t x_off, void *ref_buf,
    size_t ref_off, void *out_buf, size_t out_off, void *summary_buf,
    size_t summary_off, const bm_rf_pulse_compress_params *params);

bm_status bm_gpu_rf_range_doppler_f32_encode(
    bm_gpu_rf *ctx, void *cb, void *cpi_buf, size_t cpi_off, void *ref_buf,
    size_t ref_off, void *rd_out_buf, size_t rd_out_off, void *summary_buf,
    size_t summary_off, const bm_rf_range_doppler_params *params);

bm_status bm_gpu_rf_cfar2d_f32_encode(
    bm_gpu_rf *ctx, void *cb, void *power_buf, size_t power_off,
    void *det_mask_buf, size_t det_mask_off, void *threshold_buf,
    size_t threshold_off, void *dets_buf, size_t dets_off,
    void *det_count_buf, size_t det_count_off, void *summary_buf,
    size_t summary_off, const bm_rf_cfar2d_params *params);

bm_status bm_gpu_rf_beamform_das_f32_encode(
    bm_gpu_rf *ctx, void *cb, void *rx_data_buf, size_t rx_data_off,
    void *rx_pos_buf, size_t rx_pos_off, void *focal_pts_buf,
    size_t focal_pts_off, void *apod_buf, size_t apod_off, void *out_buf,
    size_t out_off, void *summary_buf, size_t summary_off,
    const bm_rf_das_params *params);

bm_status bm_gpu_rf_beamform_freq_f32_encode(
    bm_gpu_rf *ctx, void *cb, void *W_buf, size_t W_off, void *X_buf,
    size_t X_off, void *Y_buf, size_t Y_off, void *summary_buf,
    size_t summary_off, const bm_rf_beamform_freq_params *params);

bm_status bm_gpu_rf_mvdr_music_f32_encode(
    bm_gpu_rf *ctx, void *cb, void *X_buf, size_t X_off, void *steering_buf,
    size_t steering_off, void *spectrum_buf, size_t spectrum_off,
    void *weights_buf, size_t weights_off, void *eigenvalues_buf,
    size_t eigenvalues_off, void *summary_buf, size_t summary_off,
    const bm_rf_doa_params *params);

// Synchronous operations honoring ctx's configured bm_rf_mode (AUTO, GPU, CPU,
// or HETERO). Strictly reject MTLStorageModePrivate on EVERY active buffer slot
// under BM_RF_CPU and BM_RF_HETERO with BM_ERR_ARG; support
// MTLStorageModePrivate cleanly under BM_RF_GPU and BM_RF_AUTO (including
// minimal 1-item edge shapes). Safe for concurrent callers sharing ctx.

bm_status bm_gpu_rf_pulse_compress_f32(bm_gpu_rf *ctx, void *x_buf,
                                       void *ref_buf, void *out_buf,
                                       const bm_rf_pulse_compress_params *params,
                                       bm_rf_info *info);

bm_status bm_gpu_rf_range_doppler_f32(bm_gpu_rf *ctx, void *cpi_buf,
                                      void *ref_buf, void *rd_out_buf,
                                      const bm_rf_range_doppler_params *params,
                                      bm_rf_info *info);

bm_status bm_gpu_rf_cfar2d_f32(bm_gpu_rf *ctx, void *power_buf,
                               void *det_mask_buf, void *threshold_buf,
                               void *dets_buf, void *det_count_buf,
                               const bm_rf_cfar2d_params *params,
                               bm_rf_info *info);

bm_status bm_gpu_rf_beamform_das_f32(bm_gpu_rf *ctx, void *rx_data_buf,
                                     void *rx_pos_buf, void *focal_pts_buf,
                                     void *apod_buf, void *out_buf,
                                     const bm_rf_das_params *params,
                                     bm_rf_info *info);

bm_status bm_gpu_rf_beamform_freq_f32(bm_gpu_rf *ctx, void *W_buf, void *X_buf,
                                      void *Y_buf,
                                      const bm_rf_beamform_freq_params *params,
                                      bm_rf_info *info);

bm_status bm_gpu_rf_mvdr_music_f32(bm_gpu_rf *ctx, void *X_buf,
                                   void *steering_buf, void *spectrum_buf,
                                   void *weights_buf, void *eigenvalues_buf,
                                   const bm_rf_doa_params *params,
                                   bm_rf_info *info);

#ifdef __cplusplus
}
#endif

#endif
