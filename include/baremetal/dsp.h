// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_DSP_H
#define BAREMETAL_DSP_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/fft.h>
#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Audio and digital signal processing engine covering multi-channel 1D FIR and
// overlap-save FFT convolution, parallel affine prefix-scan cascaded biquad
// IIR filtering with persistent streaming state, fused STFT / inverse STFT /
// Log-Mel spectrogram extraction, and cross-/auto-correlation across 10-core
// ARM64 NEON + Dual-SME2 CPU, Metal GPU, and whole-machine unified-memory
// execution.
//
// Numerical contracts:
//   - Strict float32 accumulation on every FP16 and FP32 path (MTLMathModeSafe
//     on Metal GPU; float32 NEON and SME2 FMOPA accumulation on CPU).
//   - Biquad coefficients and states, STFT/ISTFT/Log-Mel tensors, and
//     cross-correlation outputs are always float32; FIR, Biquad signals, and
//     cross-correlation inputs support BM_DSP_F32 (float) and BM_DSP_F16
//     (IEEE-754 binary16 encoded as uint16_t).
//   - Biquad state_out may alias state_in identically for streaming updates;
//     xcorr y may equal x or be NULL for auto-correlation. Partial overlaps
//     between outputs and any input or other output return BM_ERR_ARG.

#define BM_DSP_FIR_MAX_TAPS 65536u
#define BM_DSP_BIQUAD_MAX_SECTIONS 16u
#define BM_DSP_STFT_MIN_FFT 64u
#define BM_DSP_STFT_MAX_FFT 4096u
#define BM_DSP_LOGMEL_MAX_MELS 1024u

typedef enum bm_dsp_dtype {
    BM_DSP_F32 = 0,
    BM_DSP_F16 = 1
} bm_dsp_dtype;

typedef enum bm_dsp_mode {
    BM_DSP_AUTO = 0,
    BM_DSP_GPU = 1,
    BM_DSP_CPU = 2,
    BM_DSP_HETERO = 3
} bm_dsp_mode;

typedef enum bm_dsp_conv_mode {
    BM_DSP_CONV_CAUSAL = 0, // out_len = L; y[t] = sum_{k=0}^{K-1} h[k]*x[t-k]
    BM_DSP_CONV_VALID = 1,  // out_len = L-K+1; y[t] = sum h[k]*x[t+K-1-k]
    BM_DSP_CONV_SAME = 2    // out_len = L; pad = (K-1)/2; sum h[k]*x[t+pad-k]
} bm_dsp_conv_mode;

typedef enum bm_dsp_window {
    BM_DSP_WIN_RECT = 0,    // w[i] = 1.0
    BM_DSP_WIN_HANN = 1,    // periodic Hann: 0.5 - 0.5*cos(2*pi*i/win_len)
    BM_DSP_WIN_HAMMING = 2  // periodic Hamming: 0.54 - 0.46*cos(2*pi*i/win_len)
} bm_dsp_window;

enum {
    // FIR flags
    BM_DSP_FIR_PER_BATCH_FILTER = 1u << 0,

    // Biquad flags
    BM_DSP_BIQUAD_PER_BATCH_COEFFS = 1u << 0,

    // STFT center_pad modes
    BM_DSP_PAD_NONE = 0u,
    BM_DSP_PAD_ZERO = 1u,
    BM_DSP_PAD_REFLECT = 2u,

    // Log-Mel flags
    BM_DSP_LOGMEL_LN = 0u,
    BM_DSP_LOGMEL_LOG10 = 1u << 0
};

typedef struct bm_dsp_fir_desc {
    bm_dsp_dtype dtype;
    bm_dsp_conv_mode mode;
    uint32_t batch;
    uint32_t signal_len;
    uint32_t filter_len;
    uint32_t flags; // 0 (shared h[K]) or BM_DSP_FIR_PER_BATCH_FILTER (h[B, K])
} bm_dsp_fir_desc;

typedef struct bm_dsp_biquad_desc {
    bm_dsp_dtype dtype;
    uint32_t batch;
    uint32_t signal_len;
    uint32_t sections; // 1 .. BM_DSP_BIQUAD_MAX_SECTIONS
    uint32_t flags;    // 0 (shared [S,5]) or BM_DSP_BIQUAD_PER_BATCH_COEFFS
} bm_dsp_biquad_desc;

typedef struct bm_dsp_stft_desc {
    uint32_t batch;
    uint32_t signal_len;
    uint32_t n_fft;   // power of two in [64, 4096]
    uint32_t hop_len; // >= 1
    uint32_t win_len; // 1 .. n_fft (centered inside n_fft when win_len < n_fft)
    bm_dsp_window window;
    uint32_t center_pad; // BM_DSP_PAD_NONE, BM_DSP_PAD_ZERO, or BM_DSP_PAD_REFLECT
} bm_dsp_stft_desc;

typedef struct bm_dsp_logmel_desc {
    bm_dsp_stft_desc stft;
    uint32_t n_mels; // 1 .. BM_DSP_LOGMEL_MAX_MELS
    float eps;       // > 0, finite floor before logarithm
    uint32_t flags;  // BM_DSP_LOGMEL_LN or BM_DSP_LOGMEL_LOG10
} bm_dsp_logmel_desc;

typedef struct bm_dsp_xcorr_desc {
    bm_dsp_dtype dtype;
    uint32_t batch;
    uint32_t signal_len;
    uint32_t max_lag; // 1 .. signal_len
    uint32_t flags;   // 0
} bm_dsp_xcorr_desc;

// Descriptor validation and derived dimension helpers.
bm_status bm_dsp_fir_desc_check(const bm_dsp_fir_desc *desc);
uint32_t bm_dsp_fir_out_len(const bm_dsp_fir_desc *desc);

bm_status bm_dsp_biquad_desc_check(const bm_dsp_biquad_desc *desc);

bm_status bm_dsp_stft_desc_check(const bm_dsp_stft_desc *desc);
uint32_t bm_dsp_stft_num_frames(const bm_dsp_stft_desc *desc);

bm_status bm_dsp_logmel_desc_check(const bm_dsp_logmel_desc *desc);

bm_status bm_dsp_xcorr_desc_check(const bm_dsp_xcorr_desc *desc);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core ARM64 NEON + Dual-SME2 Mel GEMM)
// ---------------------------------------------------------------------------

// Batched 1D FIR / overlap-save FFT convolution.
// Layouts (all desc->dtype):
//   x: [batch, signal_len]
//   h: [filter_len] (shared) or [batch, filter_len] (PER_BATCH_FILTER)
//   y: [batch, bm_dsp_fir_out_len(desc)]
// threads == 0 selects all performance cores automatically.
bm_status bm_cpu_dsp_fir(const bm_dsp_fir_desc *desc, const void *x,
                         const void *h, void *y, uint32_t threads);

// Cascaded Direct-Form II Transposed biquad IIR filter.
// Layouts:
//   x, y:         [batch, signal_len]           (desc->dtype)
//   coeffs:       [sections, 5] or [batch, sections, 5] (float32: b0,b1,b2,a1,a2)
//   state_in/out: [batch, sections, 2]          (float32: w1, w2; optional,
//                                                state_out == state_in allowed)
bm_status bm_cpu_dsp_biquad(const bm_dsp_biquad_desc *desc, const void *x,
                            const float *coeffs, const float *state_in, void *y,
                            float *state_out, uint32_t threads);

// Forward Short-Time Fourier Transform (FP32).
// Layouts:
//   x:   [batch, signal_len]                  (float)
//   out: [batch, n_frames, n_fft / 2 + 1]     (bm_cfloat)
bm_status bm_cpu_dsp_stft(const bm_dsp_stft_desc *desc, const float *x,
                          bm_cfloat *out, uint32_t threads);

// Inverse STFT via overlap-add with window-squared normalization (FP32).
// Layouts:
//   spec: [batch, n_frames, n_fft / 2 + 1]    (bm_cfloat)
//   out:  [batch, signal_len]                 (float)
bm_status bm_cpu_dsp_istft(const bm_dsp_stft_desc *desc, const bm_cfloat *spec,
                           float *out, uint32_t threads);

// Fused Log-Mel spectrogram: log(max(eps, |STFT(x)|^2 @ mel^T)) (FP32).
// Layouts:
//   x:   [batch, signal_len]                  (float)
//   mel: [n_mels, n_fft / 2 + 1]              (float, row-major)
//   out: [batch, n_frames, n_mels]            (float)
bm_status bm_cpu_dsp_logmel(const bm_dsp_logmel_desc *desc, const float *x,
                            const float *mel, float *out, uint32_t threads);

// Multi-channel 1D cross-correlation and auto-correlation:
//   r[b, lag] = sum_{t=0}^{L-1-lag} x[b, t + lag] * y[b, t]
// Passing y == NULL or y == x computes auto-correlation.
// Layouts:
//   x, y: [batch, signal_len]                 (desc->dtype; y optional)
//   r:    [batch, max_lag]                    (float32)
bm_status bm_cpu_dsp_xcorr(const bm_dsp_xcorr_desc *desc, const void *x,
                           const void *y, float *r, uint32_t threads);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core CPU) DSP Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_dsp bm_gpu_dsp;

// Creates a thread-safe Metal GPU / whole-machine DSP engine handle. Either or
// both of device and queue may be NULL; passing both requires
// queue.device == device. Compiles Metal shaders at runtime under
// MTLMathModeSafe into a per-device cached MTLLibrary.
bm_status bm_gpu_dsp_create(void *device, void *queue, bm_dsp_mode mode,
                            bm_gpu_dsp **out, char *message,
                            size_t message_size);

// Releases all resources owned by eng. Accepts NULL.
void bm_gpu_dsp_free(bm_gpu_dsp *eng);

// Sets an explicit GPU work fraction in (0, 1] for BM_DSP_HETERO, or restores
// adaptive calibration when gpu_frac <= 0.
bm_status bm_gpu_dsp_set_split(bm_gpu_dsp *eng, float gpu_frac);

// Composable zero-wait single-command-buffer encoders. Accept
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets. Reject undersized, unaligned, wrong-device, or partially
// overlapping buffer ranges with BM_ERR_ARG.
bm_status bm_gpu_dsp_fir_encode(bm_gpu_dsp *eng, void *cb,
                                const bm_dsp_fir_desc *desc, void *x_buf,
                                size_t x_off, void *h_buf, size_t h_off,
                                void *y_buf, size_t y_off);

bm_status bm_gpu_dsp_biquad_encode(bm_gpu_dsp *eng, void *cb,
                                   const bm_dsp_biquad_desc *desc, void *x_buf,
                                   size_t x_off, void *coeffs_buf,
                                   size_t coeffs_off, void *state_in_buf,
                                   size_t state_in_off, void *y_buf,
                                   size_t y_off, void *state_out_buf,
                                   size_t state_out_off);

bm_status bm_gpu_dsp_stft_encode(bm_gpu_dsp *eng, void *cb,
                                 const bm_dsp_stft_desc *desc, void *x_buf,
                                 size_t x_off, void *out_buf, size_t out_off);

bm_status bm_gpu_dsp_istft_encode(bm_gpu_dsp *eng, void *cb,
                                  const bm_dsp_stft_desc *desc, void *spec_buf,
                                  size_t spec_off, void *out_buf,
                                  size_t out_off);

bm_status bm_gpu_dsp_logmel_encode(bm_gpu_dsp *eng, void *cb,
                                   const bm_dsp_logmel_desc *desc, void *x_buf,
                                   size_t x_off, void *mel_buf, size_t mel_off,
                                   void *out_buf, size_t out_off);

bm_status bm_gpu_dsp_xcorr_encode(bm_gpu_dsp *eng, void *cb,
                                  const bm_dsp_xcorr_desc *desc, void *x_buf,
                                  size_t x_off, void *y_buf, size_t y_off,
                                  void *r_buf, size_t r_off);

// Synchronous execution honoring eng's configured bm_dsp_mode (AUTO, GPU, CPU,
// or HETERO). Strictly rejects MTLStorageModePrivate on every active buffer
// slot when running in BM_DSP_CPU or BM_DSP_HETERO (BM_ERR_ARG); BM_DSP_AUTO
// falls back to GPU for private buffers. Writes pure GPU kernel duration in
// nanoseconds to *gpu_ns_out when non-NULL (0.0 for pure CPU runs).
bm_status bm_gpu_dsp_fir(bm_gpu_dsp *eng, const bm_dsp_fir_desc *desc,
                         void *x_buf, void *h_buf, void *y_buf,
                         double *gpu_ns_out);

bm_status bm_gpu_dsp_biquad(bm_gpu_dsp *eng, const bm_dsp_biquad_desc *desc,
                            void *x_buf, void *coeffs_buf, void *state_in_buf,
                            void *y_buf, void *state_out_buf,
                            double *gpu_ns_out);

bm_status bm_gpu_dsp_stft(bm_gpu_dsp *eng, const bm_dsp_stft_desc *desc,
                          void *x_buf, void *out_buf, double *gpu_ns_out);

bm_status bm_gpu_dsp_istft(bm_gpu_dsp *eng, const bm_dsp_stft_desc *desc,
                           void *spec_buf, void *out_buf, double *gpu_ns_out);

bm_status bm_gpu_dsp_logmel(bm_gpu_dsp *eng, const bm_dsp_logmel_desc *desc,
                            void *x_buf, void *mel_buf, void *out_buf,
                            double *gpu_ns_out);

bm_status bm_gpu_dsp_xcorr(bm_gpu_dsp *eng, const bm_dsp_xcorr_desc *desc,
                           void *x_buf, void *y_buf, void *r_buf,
                           double *gpu_ns_out);

#ifdef __cplusplus
}
#endif

#endif
