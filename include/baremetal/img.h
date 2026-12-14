// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_IMG_H
#define BAREMETAL_IMG_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine image and vision processing across multi-threaded ARM64 NEON
// CPU, Metal GPU (MTLMathModeSafe), and zero-copy unified-memory execution.
//
// Numerical and layout contracts:
//   - Strict float32 arithmetic and accumulation on every U8, F16, and F32
//     filter and resize path (MTLMathModeSafe on Metal GPU; U8 symmetric
//     normalized GPU ring staging stores intermediate horizontal rows in
//     normalized [0, 1] half4 with strict float32 arithmetic). U8 outputs
//     quantize via clamp(floor(acc + 0.5f), 0, 255).
//   - Interleaved row-major pixels: channels in {1, 4} (grayscale R or RGBA).
//     stride_elems == 0 defaults to width * channels; otherwise stride_elems >=
//     width * channels. Row-tail padding elements [width * channels,
//     stride_elems) are never read or written.
//   - Gaussian weights: w[d] = exp(-(d * d) / (2 * sigma * sigma)) evaluated
//     in double for d in [-radius, +radius], normalized by 1.0 / sum(w) in
//     double, then cast to float32. radius in [1, BM_IMG_MAX_RADIUS].
//   - Bilateral filter: radius in [1, BM_IMG_MAX_BILATERAL_RADIUS], U8 or F32
//     (U8 values use [0.0f, 255.0f] scale). For channels == 1, dr2 = (q - p)^2;
//     for channels == 4, dr2 = (Rq - Rp)^2 + (Gq - Gp)^2 + (Bq - Bp)^2,
//     R/G/B are filtered with w = exp(-((dx^2 + dy^2)/(2 * sigma_space^2)) -
//     dr2 / (2 * sigma_range^2)), and alpha is copied unchanged (dst.a = src.a).
//   - Resize: half-pixel-center coordinates
//     sx = ((double)dx + 0.5) * ((double)src_w / (double)dst_w) - 0.5 and
//     sy = ((double)dy + 0.5) * ((double)src_h / (double)dst_h) - 0.5 with
//     clamped source indices. BILINEAR uses 2 taps; BICUBIC (Keys cubic
//     a = -0.5, base support 2) and LANCZOS3 (windowed sinc a = 3, base
//     support 3) use anti-aliased separable support scaling
//     scale = max(1.0, (double)src_dim / (double)dst_dim) with weights
//     normalized to sum to 1.0 in double and cast to float32.
//   - Sobel: 3x3 per-channel gradient magnitude sqrt(Gx^2 + Gy^2) with
//     Gx = (-p00 + p02 - 2*p10 + 2*p12 - p20 + p22) and
//     Gy = (-p00 - 2*p01 - p02 + p20 + 2*p21 + p22) across all channels.
//   - Histogram & Equalization (U8): exact uint32_t counts in
//     hist_out[c * 256 + bin]. Equalization maps via integer CDF with cdf_min
//     equal to the first non-zero bin: identity if total == cdf_min, else
//     lut[v] = (uint8_t)lround(((double)(cdf[v] - cdf_min) * 255.0) /
//                              (double)(total - cdf_min)). For 4-channel RGBA8,
//     R, G, B are equalized and alpha is preserved unchanged (dst.a = src.a).

#define BM_IMG_MAX_RADIUS 31u
#define BM_IMG_MAX_BILATERAL_RADIUS 15u
#define BM_IMG_HIST_BINS 256u

typedef enum bm_img_dtype {
    BM_IMG_U8 = 0,
    BM_IMG_F32 = 1,
    BM_IMG_F16 = 2
} bm_img_dtype;

typedef enum bm_img_border {
    BM_IMG_BORDER_CLAMP = 0,
    BM_IMG_BORDER_ZERO = 1
} bm_img_border;

typedef enum bm_img_interp {
    BM_IMG_INTERP_BILINEAR = 0,
    BM_IMG_INTERP_BICUBIC = 1,
    BM_IMG_INTERP_LANCZOS3 = 2
} bm_img_interp;

typedef enum bm_img_mode {
    BM_IMG_AUTO = 0,
    BM_IMG_GPU = 1,
    BM_IMG_CPU = 2,
    BM_IMG_HETERO = 3
} bm_img_mode;

typedef struct bm_img_desc {
    bm_img_dtype dtype;
    uint32_t width;
    uint32_t height;
    uint32_t channels;
    uint32_t stride_elems;
} bm_img_desc;

// Validates desc: non-NULL, valid dtype, channels in {1, 4}, width >= 1,
// height >= 1, stride_elems == 0 or stride_elems >= width * channels, and
// overflow-free total image byte length. Returns BM_OK, BM_ERR_ARG, or
// BM_ERR_RANGE.
bm_status bm_img_desc_check(const bm_img_desc *desc);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core NEON L1-strip-fused filters & parallel vision)
// threads == 0 selects automatically; threads > BM_SME_MAX_THREADS returns
// BM_ERR_RANGE. Overlapping src and dst buffers return BM_ERR_ARG.
// ---------------------------------------------------------------------------

bm_status bm_cpu_img_gaussian(const bm_img_desc *src_desc, const void *src,
                              const bm_img_desc *dst_desc, void *dst,
                              uint32_t radius, float sigma,
                              bm_img_border border, uint32_t threads);

bm_status bm_cpu_img_sep_conv2d(const bm_img_desc *src_desc, const void *src,
                                const bm_img_desc *dst_desc, void *dst,
                                uint32_t radius, const float *kx,
                                const float *ky, bm_img_border border,
                                uint32_t threads);

bm_status bm_cpu_img_bilateral(const bm_img_desc *src_desc, const void *src,
                               const bm_img_desc *dst_desc, void *dst,
                               uint32_t radius, float sigma_space,
                               float sigma_range, bm_img_border border,
                               uint32_t threads);

bm_status bm_cpu_img_resize(const bm_img_desc *src_desc, const void *src,
                            const bm_img_desc *dst_desc, void *dst,
                            bm_img_interp interp, uint32_t threads);

bm_status bm_cpu_img_sobel(const bm_img_desc *src_desc, const void *src,
                           const bm_img_desc *dst_desc, void *dst,
                           bm_img_border border, uint32_t threads);

// Computes exact 256-bin per-channel histogram of a U8 image into
// hist_out[channels * 256].
bm_status bm_cpu_img_histogram(const bm_img_desc *src_desc, const void *src,
                               uint32_t *hist_out, uint32_t threads);

// Equalizes a U8 image (1-channel gray, or RGBA8 RGB channels with alpha
// preserved unchanged).
bm_status bm_cpu_img_equalize(const bm_img_desc *src_desc, const void *src,
                              const bm_img_desc *dst_desc, void *dst,
                              uint32_t threads);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Image Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_img bm_gpu_img;

// Creates a thread-safe Metal GPU and whole-machine image engine. Either or
// both of device and queue may be NULL; passing both requires
// queue.device == device (else BM_ERR_ARG). Compiles Metal shaders at runtime
// under MTLMathModeSafe into a per-device cached MTLLibrary.
bm_status bm_gpu_img_create(void *device, void *queue, bm_img_mode mode,
                            bm_gpu_img **out, char *message,
                            size_t message_size);

// Releases all Metal resources and scratch pools owned by eng. Accepts NULL.
void bm_gpu_img_free(bm_gpu_img *eng);

// Configures the GPU output row fraction for BM_IMG_HETERO: gpu_frac in
// (0.0f, 1.0f) pins the split ratio, gpu_frac == 0.0f restores automatic
// adaptive balancing, and any non-finite value or value outside [0.0f, 1.0f]
// returns BM_ERR_ARG.
bm_status bm_gpu_img_set_split(bm_gpu_img *eng, float gpu_frac);

// Composable single-command-buffer GPU encoders (zero host waits). Accept
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets. Reject undersized, unaligned, wrong-device, or overlapping
// buffer ranges with BM_ERR_ARG.
bm_status bm_gpu_img_gaussian_encode(bm_gpu_img *eng, void *command_buffer,
                                     const bm_img_desc *src_desc,
                                     void *src_buf, size_t src_off,
                                     const bm_img_desc *dst_desc,
                                     void *dst_buf, size_t dst_off,
                                     uint32_t radius, float sigma,
                                     bm_img_border border);

bm_status bm_gpu_img_sep_conv2d_encode(bm_gpu_img *eng, void *command_buffer,
                                       const bm_img_desc *src_desc,
                                       void *src_buf, size_t src_off,
                                       const bm_img_desc *dst_desc,
                                       void *dst_buf, size_t dst_off,
                                       uint32_t radius, const float *kx,
                                       const float *ky, bm_img_border border);

bm_status bm_gpu_img_bilateral_encode(bm_gpu_img *eng, void *command_buffer,
                                      const bm_img_desc *src_desc,
                                      void *src_buf, size_t src_off,
                                      const bm_img_desc *dst_desc,
                                      void *dst_buf, size_t dst_off,
                                      uint32_t radius, float sigma_space,
                                      float sigma_range, bm_img_border border);

bm_status bm_gpu_img_resize_encode(bm_gpu_img *eng, void *command_buffer,
                                   const bm_img_desc *src_desc, void *src_buf,
                                   size_t src_off, const bm_img_desc *dst_desc,
                                   void *dst_buf, size_t dst_off,
                                   bm_img_interp interp);

bm_status bm_gpu_img_sobel_encode(bm_gpu_img *eng, void *command_buffer,
                                  const bm_img_desc *src_desc, void *src_buf,
                                  size_t src_off, const bm_img_desc *dst_desc,
                                  void *dst_buf, size_t dst_off,
                                  bm_img_border border);

bm_status bm_gpu_img_histogram_encode(bm_gpu_img *eng, void *command_buffer,
                                      const bm_img_desc *src_desc,
                                      void *src_buf, size_t src_off,
                                      void *hist_buf, size_t hist_off);

bm_status bm_gpu_img_equalize_encode(bm_gpu_img *eng, void *command_buffer,
                                     const bm_img_desc *src_desc,
                                     void *src_buf, size_t src_off,
                                     const bm_img_desc *dst_desc,
                                     void *dst_buf, size_t dst_off);

// Blocking execution APIs honoring the mode chosen at bm_gpu_img_create.
// Strictly reject MTLStorageModePrivate buffers (BM_ERR_ARG) on every active
// buffer slot when mode is BM_IMG_CPU or BM_IMG_HETERO; BM_IMG_AUTO falls back
// to GPU for private buffers. Safe for concurrent calls sharing eng. When
// gpu_ns_out is non-NULL and GPU execution occurred, writes GPU timestamp
// duration in nanoseconds (0.0 on pure CPU execution).
bm_status bm_gpu_img_gaussian(bm_gpu_img *eng, const bm_img_desc *src_desc,
                              void *src_buf, const bm_img_desc *dst_desc,
                              void *dst_buf, uint32_t radius, float sigma,
                              bm_img_border border, double *gpu_ns_out);

bm_status bm_gpu_img_sep_conv2d(bm_gpu_img *eng, const bm_img_desc *src_desc,
                                void *src_buf, const bm_img_desc *dst_desc,
                                void *dst_buf, uint32_t radius,
                                const float *kx, const float *ky,
                                bm_img_border border, double *gpu_ns_out);

bm_status bm_gpu_img_bilateral(bm_gpu_img *eng, const bm_img_desc *src_desc,
                               void *src_buf, const bm_img_desc *dst_desc,
                               void *dst_buf, uint32_t radius,
                               float sigma_space, float sigma_range,
                               bm_img_border border, double *gpu_ns_out);

bm_status bm_gpu_img_resize(bm_gpu_img *eng, const bm_img_desc *src_desc,
                            void *src_buf, const bm_img_desc *dst_desc,
                            void *dst_buf, bm_img_interp interp,
                            double *gpu_ns_out);

bm_status bm_gpu_img_sobel(bm_gpu_img *eng, const bm_img_desc *src_desc,
                           void *src_buf, const bm_img_desc *dst_desc,
                           void *dst_buf, bm_img_border border,
                           double *gpu_ns_out);

bm_status bm_gpu_img_histogram(bm_gpu_img *eng, const bm_img_desc *src_desc,
                               void *src_buf, void *hist_buf,
                               double *gpu_ns_out);

bm_status bm_gpu_img_equalize(bm_gpu_img *eng, const bm_img_desc *src_desc,
                              void *src_buf, const bm_img_desc *dst_desc,
                              void *dst_buf, double *gpu_ns_out);

#ifdef __cplusplus
}
#endif

#endif
