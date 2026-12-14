// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/img.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static pthread_once_t img_p_cores_once = PTHREAD_ONCE_INIT;
static uint32_t img_cached_p_cores = 1u;

static void detect_p_cores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_SME_MAX_THREADS) {
        cores = BM_SME_MAX_THREADS;
    }
    img_cached_p_cores = cores;
}

static uint32_t get_p_cores(void)
{
    pthread_once(&img_p_cores_once, detect_p_cores);
    return img_cached_p_cores;
}

// 4-slot mutex-protected reusable CPU scratch cache so hot repeated calls avoid
// macOS MALLOC_LARGE mmap/munmap page-fault churn while remaining 100% TSan-safe.
#define IMG_CPU_SCRATCH_SLOTS 4u

typedef struct img_cpu_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} img_cpu_scratch_slot;

static pthread_mutex_t g_img_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static img_cpu_scratch_slot g_img_scratch[IMG_CPU_SCRATCH_SLOTS];

static void *cpu_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) {
        bytes = 64u;
    }
    *slot_out = -1;
    // Cap cached buffers at 32 MiB so transient giant calls don't pin memory.
    if (bytes <= 32u * 1024u * 1024u) {
        pthread_mutex_lock(&g_img_scratch_lock);
        for (uint32_t i = 0u; i < IMG_CPU_SCRATCH_SLOTS; i++) {
            if (!g_img_scratch[i].in_use) {
                if (g_img_scratch[i].cap < bytes) {
                    size_t new_cap = bytes < 262144u ? 262144u : bytes;
                    void *np = realloc(g_img_scratch[i].ptr, new_cap);
                    if (np == NULL) {
                        pthread_mutex_unlock(&g_img_scratch_lock);
                        return NULL;
                    }
                    g_img_scratch[i].ptr = np;
                    g_img_scratch[i].cap = new_cap;
                }
                g_img_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *res = g_img_scratch[i].ptr;
                pthread_mutex_unlock(&g_img_scratch_lock);
                return res;
            }
        }
        pthread_mutex_unlock(&g_img_scratch_lock);
    }
    return malloc(bytes);
}

static void cpu_scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_img_scratch_lock);
        g_img_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_img_scratch_lock);
    } else {
        free(ptr);
    }
}

static __attribute__((destructor)) void cpu_img_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_img_scratch_lock);
    for (uint32_t i = 0u; i < IMG_CPU_SCRATCH_SLOTS; i++) {
        free(g_img_scratch[i].ptr);
        g_img_scratch[i].ptr = NULL;
        g_img_scratch[i].cap = 0u;
        g_img_scratch[i].in_use = 0;
    }
    pthread_mutex_unlock(&g_img_scratch_lock);
}

static inline size_t img_elem_bytes(bm_img_dtype dt)
{
    switch (dt) {
    case BM_IMG_U8:
        return 1u;
    case BM_IMG_F16:
        return 2u;
    case BM_IMG_F32:
        return 4u;
    default:
        return 0u;
    }
}

static inline uint32_t img_eff_stride(const bm_img_desc *d)
{
    return d->stride_elems == 0u ? (d->width * d->channels) : d->stride_elems;
}

static inline size_t img_total_bytes(const bm_img_desc *d)
{
    return (size_t)d->height * (size_t)img_eff_stride(d) *
           img_elem_bytes(d->dtype);
}

static inline int img_ranges_overlap(const void *a, size_t a_bytes,
                                     const void *b, size_t b_bytes)
{
    if (a_bytes == 0u || b_bytes == 0u) {
        return 0;
    }
    uintptr_t ua = (uintptr_t)a;
    uintptr_t ub = (uintptr_t)b;
    if (ua < ub) {
        return (ub - ua) < a_bytes;
    }
    return (ua - ub) < b_bytes;
}

static inline uint8_t quantize_u8_scalar(float v)
{
    float q = floorf(v + 0.5f);
    if (q <= 0.0f) {
        return 0u;
    }
    if (q >= 255.0f) {
        return 255u;
    }
    return (uint8_t)q;
}

static inline uint8x16_t quantize_u8_x16(float32x4_t a0, float32x4_t a1,
                                         float32x4_t a2, float32x4_t a3)
{
    const float32x4_t half = vdupq_n_f32(0.5f);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t v255 = vdupq_n_f32(255.0f);
    uint32x4_t u0 = vcvtq_u32_f32(
        vminq_f32(vmaxq_f32(vrndmq_f32(vaddq_f32(a0, half)), zero), v255));
    uint32x4_t u1 = vcvtq_u32_f32(
        vminq_f32(vmaxq_f32(vrndmq_f32(vaddq_f32(a1, half)), zero), v255));
    uint32x4_t u2 = vcvtq_u32_f32(
        vminq_f32(vmaxq_f32(vrndmq_f32(vaddq_f32(a2, half)), zero), v255));
    uint32x4_t u3 = vcvtq_u32_f32(
        vminq_f32(vmaxq_f32(vrndmq_f32(vaddq_f32(a3, half)), zero), v255));
    uint16x8_t w01 = vcombine_u16(vqmovn_u32(u0), vqmovn_u32(u1));
    uint16x8_t w23 = vcombine_u16(vqmovn_u32(u2), vqmovn_u32(u3));
    return vcombine_u8(vqmovn_u16(w01), vqmovn_u16(w23));
}

static inline uint8x8_t quantize_u8_x8(float32x4_t a0, float32x4_t a1)
{
    const float32x4_t half = vdupq_n_f32(0.5f);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t v255 = vdupq_n_f32(255.0f);
    uint32x4_t u0 = vcvtq_u32_f32(
        vminq_f32(vmaxq_f32(vrndmq_f32(vaddq_f32(a0, half)), zero), v255));
    uint32x4_t u1 = vcvtq_u32_f32(
        vminq_f32(vmaxq_f32(vrndmq_f32(vaddq_f32(a1, half)), zero), v255));
    return vqmovn_u16(vcombine_u16(vqmovn_u32(u0), vqmovn_u32(u1)));
}

static inline float f16_to_f32_scalar(uint16_t bits)
{
    __fp16 h;
    memcpy(&h, &bits, sizeof h);
    return (float)h;
}

static inline uint16_t f32_to_f16_scalar(float v)
{
    __fp16 h = (__fp16)v;
    uint16_t bits = 0u;
    memcpy(&bits, &h, sizeof bits);
    return bits;
}

// Accurate (< 1 ULP) NEON exp(x) for non-positive inputs x <= 0 (used in
// bilateral range+spatial weights; underflows cleanly to 0 below -87.3).
static inline float32x4_t neon_exp_neg_f32_v(float32x4_t x)
{
    const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187045e-6f);

    float32x4_t xf = vmaxq_f32(x, vdupq_n_f32(-87.3f));
    float32x4_t k = vrndnq_f32(vmulq_f32(xf, inv_ln2));
    float32x4_t r = vfmsq_f32(xf, k, ln2_hi);
    r = vfmsq_f32(r, k, ln2_lo);

    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t p23 =
        vfmaq_f32(vdupq_n_f32(0x1.000000p-1f), vdupq_n_f32(0x1.5554dep-3f), r);
    float32x4_t p45 =
        vfmaq_f32(vdupq_n_f32(0x1.5554b8p-5f), vdupq_n_f32(0x1.120b66p-7f), r);
    float32x4_t poly = vfmaq_f32(
        r, r2,
        vfmaq_f32(p23, r2,
                  vfmaq_f32(p45, r2, vdupq_n_f32(0x1.6d7580p-10f))));

    int32x4_t ki = vcvtq_s32_f32(k);
    float32x4_t s = vreinterpretq_f32_s32(
        vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23));
    float32x4_t res = vfmaq_f32(s, poly, s);
    return vbslq_f32(vcleq_f32(x, vdupq_n_f32(-87.3f)), vdupq_n_f32(0.0f), res);
}

static uint32_t choose_img_threads(uint32_t req, uint32_t rows, uint32_t cols,
                                   size_t min_work)
{
    if (req == 1u || rows <= 1u) {
        return 1u;
    }
    if ((size_t)rows * (size_t)cols < min_work && req == 0u) {
        return 1u;
    }
    uint32_t nt = (req == 0u) ? get_p_cores() : req;
    if (nt > BM_SME_MAX_THREADS) {
        nt = BM_SME_MAX_THREADS;
    }
    if (nt > rows) {
        nt = rows;
    }
    return nt < 1u ? 1u : nt;
}

static inline int valid_border(bm_img_border b)
{
    return b == BM_IMG_BORDER_CLAMP || b == BM_IMG_BORDER_ZERO;
}

static inline int valid_interp(bm_img_interp m)
{
    return m == BM_IMG_INTERP_BILINEAR || m == BM_IMG_INTERP_BICUBIC ||
           m == BM_IMG_INTERP_LANCZOS3;
}

static inline int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi)
{
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

bm_status bm_img_desc_check(const bm_img_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    size_t eb = img_elem_bytes(desc->dtype);
    if (eb == 0u) {
        return BM_ERR_ARG;
    }
    if (desc->channels != 1u && desc->channels != 4u) {
        return BM_ERR_ARG;
    }
    if (desc->width == 0u || desc->height == 0u) {
        return BM_ERR_ARG;
    }
    if (desc->width > UINT32_MAX / desc->channels) {
        return BM_ERR_RANGE;
    }
    uint32_t min_stride = desc->width * desc->channels;
    if (desc->stride_elems != 0u && desc->stride_elems < min_stride) {
        return BM_ERR_ARG;
    }
    uint32_t eff = desc->stride_elems == 0u ? min_stride : desc->stride_elems;
    if ((size_t)desc->height > SIZE_MAX / eb / (size_t)eff) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

static bm_status check_same_shape_pair(const bm_img_desc *src_desc,
                                       const void *src,
                                       const bm_img_desc *dst_desc,
                                       const void *dst, uint32_t threads)
{
    if (src == NULL || dst == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SME_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    bm_status st = bm_img_desc_check(src_desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_img_desc_check(dst_desc);
    if (st != BM_OK) {
        return st;
    }
    if (src_desc->dtype != dst_desc->dtype ||
        src_desc->width != dst_desc->width ||
        src_desc->height != dst_desc->height ||
        src_desc->channels != dst_desc->channels) {
        return BM_ERR_ARG;
    }
    if (img_ranges_overlap(src, img_total_bytes(src_desc), dst,
                           img_total_bytes(dst_desc))) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Shared exact Gaussian & Equalization LUT helpers (hidden for gpu_img.m)
// ---------------------------------------------------------------------------

__attribute__((visibility("hidden"))) void
bm_img_build_gaussian_kernel(uint32_t radius, float sigma, float *out_k)
{
    double tmp[2u * BM_IMG_MAX_RADIUS + 1u];
    double inv2s2 = 1.0 / (2.0 * (double)sigma * (double)sigma);
    double sum = 0.0;
    int32_t ir = (int32_t)radius;
    for (int32_t d = -ir; d <= ir; d++) {
        double v = exp(-(double)(d * d) * inv2s2);
        tmp[d + ir] = v;
        sum += v;
    }
    double inv_sum = 1.0 / sum;
    uint32_t klen = 2u * radius + 1u;
    for (uint32_t i = 0u; i < klen; i++) {
        out_k[i] = (float)(tmp[i] * inv_sum);
    }
}

__attribute__((visibility("hidden"))) void
bm_img_build_equalize_lut(uint32_t channels, uint64_t total_pixels,
                          const uint32_t *hist, uint8_t lut[4][256])
{
    uint32_t eq_ch = (channels == 4u) ? 3u : 1u;
    for (uint32_t c = 0u; c < eq_ch; c++) {
        const uint32_t *h = hist + (size_t)c * 256u;
        uint64_t cdf[256];
        uint64_t acc = 0u;
        uint64_t cdf_min = 0u;
        int found_min = 0;
        for (uint32_t v = 0u; v < 256u; v++) {
            acc += (uint64_t)h[v];
            cdf[v] = acc;
            if (!found_min && acc > 0u) {
                cdf_min = acc;
                found_min = 1;
            }
        }
        if (!found_min || total_pixels <= cdf_min) {
            for (uint32_t v = 0u; v < 256u; v++) {
                lut[c][v] = (uint8_t)v;
            }
        } else {
            double denom = (double)(total_pixels - cdf_min);
            for (uint32_t v = 0u; v < 256u; v++) {
                if (cdf[v] <= cdf_min) {
                    lut[c][v] = 0u;
                } else {
                    long q = lround(((double)(cdf[v] - cdf_min) * 255.0) /
                                    denom);
                    if (q < 0l) {
                        q = 0l;
                    } else if (q > 255l) {
                        q = 255l;
                    }
                    lut[c][v] = (uint8_t)q;
                }
            }
        }
    }
    if (channels == 4u) {
        for (uint32_t v = 0u; v < 256u; v++) {
            lut[3][v] = (uint8_t)v;
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Separable 2D Convolution & Gaussian Blur (10-Core NEON L1-Strip-Fused)
// ---------------------------------------------------------------------------

typedef struct sep_conv_ctx {
    bm_img_desc src_desc;
    bm_img_desc dst_desc;
    const void *src;
    void *dst;
    uint32_t radius;
    float kx[2u * BM_IMG_MAX_RADIUS + 1u];
    float ky[2u * BM_IMG_MAX_RADIUS + 1u];
    int sym_x;
    int sym_y;
    bm_img_border border;
    uint32_t row_start;
    uint32_t row_end;
    uint32_t parts;
    uint32_t tile_w;
    size_t ring_floats_per_part;
    float *ring_pool;
} sep_conv_ctx;

static inline void load_src_row_f32_tile(const void *src, bm_img_dtype dt,
                                         uint32_t src_stride, uint32_t width,
                                         uint32_t ch, int32_t sy, uint32_t height,
                                         int32_t x_lo, uint32_t count_px,
                                         bm_img_border border, float *out)
{
    uint32_t total_elems = count_px * ch;
    if (sy < 0 || sy >= (int32_t)height) {
        if (border == BM_IMG_BORDER_ZERO) {
            memset(out, 0, (size_t)total_elems * sizeof(float));
            return;
        }
        sy = clamp_i32(sy, 0, (int32_t)height - 1);
    }

    int32_t w_i = (int32_t)width;
    int32_t x_hi = x_lo + (int32_t)count_px;

    // Fast interior slice [ib_lo, ib_hi) that needs zero border checks.
    int32_t ib_lo = x_lo < 0 ? 0 : x_lo;
    int32_t ib_hi = x_hi > w_i ? w_i : x_hi;

    // Left border [x_lo, ib_lo)
    for (int32_t x = x_lo; x < ib_lo; x++) {
        float *dp = out + (size_t)(x - x_lo) * ch;
        if (border == BM_IMG_BORDER_ZERO) {
            for (uint32_t c = 0u; c < ch; c++) {
                dp[c] = 0.0f;
            }
        } else {
            size_t sidx = (size_t)sy * src_stride;
            if (dt == BM_IMG_F32) {
                const float *sp = (const float *)src + sidx;
                for (uint32_t c = 0u; c < ch; c++) {
                    dp[c] = sp[c];
                }
            } else if (dt == BM_IMG_U8) {
                const uint8_t *sp = (const uint8_t *)src + sidx;
                for (uint32_t c = 0u; c < ch; c++) {
                    dp[c] = (float)sp[c];
                }
            } else {
                const uint16_t *sp = (const uint16_t *)src + sidx;
                for (uint32_t c = 0u; c < ch; c++) {
                    dp[c] = f16_to_f32_scalar(sp[c]);
                }
            }
        }
    }

    // Interior [ib_lo, ib_hi)
    if (ib_lo < ib_hi) {
        uint32_t n_elems = (uint32_t)(ib_hi - ib_lo) * ch;
        float *dp = out + (size_t)(ib_lo - x_lo) * ch;
        size_t sidx = (size_t)sy * src_stride + (size_t)ib_lo * ch;
        if (dt == BM_IMG_F32) {
            memcpy(dp, (const float *)src + sidx, (size_t)n_elems * sizeof(float));
        } else if (dt == BM_IMG_U8) {
            const uint8_t *sp = (const uint8_t *)src + sidx;
            uint32_t i = 0u;
            for (; i + 16u <= n_elems; i += 16u) {
                uint8x16_t b = vld1q_u8(sp + i);
                uint16x8_t lo = vmovl_u8(vget_low_u8(b));
                uint16x8_t hi = vmovl_u8(vget_high_u8(b));
                vst1q_f32(dp + i + 0u, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))));
                vst1q_f32(dp + i + 4u, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo))));
                vst1q_f32(dp + i + 8u, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))));
                vst1q_f32(dp + i + 12u, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi))));
            }
            for (; i < n_elems; i++) {
                dp[i] = (float)sp[i];
            }
        } else {
            const uint16_t *sp = (const uint16_t *)src + sidx;
            uint32_t i = 0u;
            for (; i + 8u <= n_elems; i += 8u) {
                float16x8_t hv = vld1q_f16((const float16_t *)(sp + i));
                vst1q_f32(dp + i + 0u, vcvt_f32_f16(vget_low_f16(hv)));
                vst1q_f32(dp + i + 4u, vcvt_f32_f16(vget_high_f16(hv)));
            }
            for (; i < n_elems; i++) {
                dp[i] = f16_to_f32_scalar(sp[i]);
            }
        }
    }

    // Right border [ib_hi, x_hi)
    for (int32_t x = ib_hi; x < x_hi; x++) {
        float *dp = out + (size_t)(x - x_lo) * ch;
        if (border == BM_IMG_BORDER_ZERO) {
            for (uint32_t c = 0u; c < ch; c++) {
                dp[c] = 0.0f;
            }
        } else {
            size_t sidx = (size_t)sy * src_stride + (size_t)(width - 1u) * ch;
            if (dt == BM_IMG_F32) {
                const float *sp = (const float *)src + sidx;
                for (uint32_t c = 0u; c < ch; c++) {
                    dp[c] = sp[c];
                }
            } else if (dt == BM_IMG_U8) {
                const uint8_t *sp = (const uint8_t *)src + sidx;
                for (uint32_t c = 0u; c < ch; c++) {
                    dp[c] = (float)sp[c];
                }
            } else {
                const uint16_t *sp = (const uint16_t *)src + sidx;
                for (uint32_t c = 0u; c < ch; c++) {
                    dp[c] = f16_to_f32_scalar(sp[c]);
                }
            }
        }
    }
}

// Horizontal 1D convolution from a contiguous float32 padded row buffer
// `in_row` (pointing at x_start - radius) of length (tile_w + 2*radius) * ch
// into `out_row` of length tile_w * ch.
static void hconv_f32_row(const float *in_row, float *out_row, uint32_t tile_w,
                          uint32_t ch, uint32_t radius, const float *kx,
                          int sym_x)
{
    const uint32_t n_elems = tile_w * ch;
    const uint32_t r_off = radius * ch;
    const float *center = in_row + r_off;

    if (sym_x) {
        const float kc = kx[radius];
        uint32_t i = 0u;
        for (; i + 16u <= n_elems; i += 16u) {
            float32x4_t a0 = vmulq_n_f32(vld1q_f32(center + i + 0u), kc);
            float32x4_t a1 = vmulq_n_f32(vld1q_f32(center + i + 4u), kc);
            float32x4_t a2 = vmulq_n_f32(vld1q_f32(center + i + 8u), kc);
            float32x4_t a3 = vmulq_n_f32(vld1q_f32(center + i + 12u), kc);
            for (uint32_t d = 1u; d <= radius; d++) {
                float w = kx[radius - d];
                uint32_t dc = d * ch;
                const float *lp = center + i - dc;
                const float *rp = center + i + dc;
                a0 = vfmaq_n_f32(a0, vaddq_f32(vld1q_f32(lp + 0u), vld1q_f32(rp + 0u)), w);
                a1 = vfmaq_n_f32(a1, vaddq_f32(vld1q_f32(lp + 4u), vld1q_f32(rp + 4u)), w);
                a2 = vfmaq_n_f32(a2, vaddq_f32(vld1q_f32(lp + 8u), vld1q_f32(rp + 8u)), w);
                a3 = vfmaq_n_f32(a3, vaddq_f32(vld1q_f32(lp + 12u), vld1q_f32(rp + 12u)), w);
            }
            vst1q_f32(out_row + i + 0u, a0);
            vst1q_f32(out_row + i + 4u, a1);
            vst1q_f32(out_row + i + 8u, a2);
            vst1q_f32(out_row + i + 12u, a3);
        }
        for (; i + 4u <= n_elems; i += 4u) {
            float32x4_t a0 = vmulq_n_f32(vld1q_f32(center + i), kc);
            for (uint32_t d = 1u; d <= radius; d++) {
                float w = kx[radius - d];
                uint32_t dc = d * ch;
                a0 = vfmaq_n_f32(
                    a0, vaddq_f32(vld1q_f32(center + i - dc),
                                  vld1q_f32(center + i + dc)),
                    w);
            }
            vst1q_f32(out_row + i, a0);
        }
        for (; i < n_elems; i++) {
            const float *cp = center + i;
            float a = cp[0] * kc;
            for (uint32_t d = 1u; d <= radius; d++) {
                ptrdiff_t dc = (ptrdiff_t)(d * ch);
                a = fmaf(cp[-dc] + cp[dc], kx[radius - d], a);
            }
            out_row[i] = a;
        }
    } else {
        const uint32_t klen = 2u * radius + 1u;
        uint32_t i = 0u;
        for (; i + 16u <= n_elems; i += 16u) {
            float w0 = kx[0];
            float32x4_t a0 = vmulq_n_f32(vld1q_f32(in_row + i + 0u), w0);
            float32x4_t a1 = vmulq_n_f32(vld1q_f32(in_row + i + 4u), w0);
            float32x4_t a2 = vmulq_n_f32(vld1q_f32(in_row + i + 8u), w0);
            float32x4_t a3 = vmulq_n_f32(vld1q_f32(in_row + i + 12u), w0);
            for (uint32_t j = 1u; j < klen; j++) {
                float w = kx[j];
                const float *p = in_row + i + j * ch;
                a0 = vfmaq_n_f32(a0, vld1q_f32(p + 0u), w);
                a1 = vfmaq_n_f32(a1, vld1q_f32(p + 4u), w);
                a2 = vfmaq_n_f32(a2, vld1q_f32(p + 8u), w);
                a3 = vfmaq_n_f32(a3, vld1q_f32(p + 12u), w);
            }
            vst1q_f32(out_row + i + 0u, a0);
            vst1q_f32(out_row + i + 4u, a1);
            vst1q_f32(out_row + i + 8u, a2);
            vst1q_f32(out_row + i + 12u, a3);
        }
        for (; i + 4u <= n_elems; i += 4u) {
            float32x4_t a0 = vmulq_n_f32(vld1q_f32(in_row + i), kx[0]);
            for (uint32_t j = 1u; j < klen; j++) {
                a0 = vfmaq_n_f32(a0, vld1q_f32(in_row + i + j * ch), kx[j]);
            }
            vst1q_f32(out_row + i, a0);
        }
        for (; i < n_elems; i++) {
            float a = in_row[i] * kx[0];
            for (uint32_t j = 1u; j < klen; j++) {
                a = fmaf(in_row[i + j * ch], kx[j], a);
            }
            out_row[i] = a;
        }
    }
}

static void store_f32_to_dst(const float *acc_row, void *dst, bm_img_dtype dt,
                             size_t dst_elem_off, uint32_t n_elems)
{
    if (dt == BM_IMG_F32) {
        memcpy((float *)dst + dst_elem_off, acc_row,
               (size_t)n_elems * sizeof(float));
    } else if (dt == BM_IMG_U8) {
        uint8_t *dp = (uint8_t *)dst + dst_elem_off;
        uint32_t i = 0u;
        for (; i + 16u <= n_elems; i += 16u) {
            vst1q_u8(dp + i,
                     quantize_u8_x16(vld1q_f32(acc_row + i + 0u),
                                     vld1q_f32(acc_row + i + 4u),
                                     vld1q_f32(acc_row + i + 8u),
                                     vld1q_f32(acc_row + i + 12u)));
        }
        for (; i + 8u <= n_elems; i += 8u) {
            vst1_u8(dp + i, quantize_u8_x8(vld1q_f32(acc_row + i + 0u),
                                           vld1q_f32(acc_row + i + 4u)));
        }
        for (; i < n_elems; i++) {
            dp[i] = quantize_u8_scalar(acc_row[i]);
        }
    } else {
        uint16_t *dp = (uint16_t *)dst + dst_elem_off;
        uint32_t i = 0u;
        for (; i + 8u <= n_elems; i += 8u) {
            float16x4_t lo = vcvt_f16_f32(vld1q_f32(acc_row + i + 0u));
            float16x4_t hi = vcvt_f16_f32(vld1q_f32(acc_row + i + 4u));
            vst1q_f16((float16_t *)(dp + i), vcombine_f16(lo, hi));
        }
        for (; i < n_elems; i++) {
            dp[i] = f32_to_f16_scalar(acc_row[i]);
        }
    }
}

static void vconv_ring_row(float *const *ptrs, uint32_t klen, uint32_t radius,
                           const float *ky, int sym_y, uint32_t n_elems,
                           void *dst, bm_img_dtype dt, size_t dst_elem_off,
                           float *tmp_out)
{
    float *out = (dt == BM_IMG_F32) ? ((float *)dst + dst_elem_off) : tmp_out;

    if (sym_y) {
        const float kc = ky[radius];
        const float *rc = ptrs[radius];
        uint32_t i = 0u;
        for (; i + 16u <= n_elems; i += 16u) {
            float32x4_t a0 = vmulq_n_f32(vld1q_f32(rc + i + 0u), kc);
            float32x4_t a1 = vmulq_n_f32(vld1q_f32(rc + i + 4u), kc);
            float32x4_t a2 = vmulq_n_f32(vld1q_f32(rc + i + 8u), kc);
            float32x4_t a3 = vmulq_n_f32(vld1q_f32(rc + i + 12u), kc);
            for (uint32_t d = 1u; d <= radius; d++) {
                float w = ky[radius - d];
                const float *r0 = ptrs[radius - d] + i;
                const float *r1 = ptrs[radius + d] + i;
                a0 = vfmaq_n_f32(a0, vaddq_f32(vld1q_f32(r0 + 0u), vld1q_f32(r1 + 0u)), w);
                a1 = vfmaq_n_f32(a1, vaddq_f32(vld1q_f32(r0 + 4u), vld1q_f32(r1 + 4u)), w);
                a2 = vfmaq_n_f32(a2, vaddq_f32(vld1q_f32(r0 + 8u), vld1q_f32(r1 + 8u)), w);
                a3 = vfmaq_n_f32(a3, vaddq_f32(vld1q_f32(r0 + 12u), vld1q_f32(r1 + 12u)), w);
            }
            vst1q_f32(out + i + 0u, a0);
            vst1q_f32(out + i + 4u, a1);
            vst1q_f32(out + i + 8u, a2);
            vst1q_f32(out + i + 12u, a3);
        }
        for (; i + 4u <= n_elems; i += 4u) {
            float32x4_t a0 = vmulq_n_f32(vld1q_f32(rc + i), kc);
            for (uint32_t d = 1u; d <= radius; d++) {
                float w = ky[radius - d];
                a0 = vfmaq_n_f32(
                    a0, vaddq_f32(vld1q_f32(ptrs[radius - d] + i),
                                  vld1q_f32(ptrs[radius + d] + i)),
                    w);
            }
            vst1q_f32(out + i, a0);
        }
        for (; i < n_elems; i++) {
            float a = rc[i] * kc;
            for (uint32_t d = 1u; d <= radius; d++) {
                a = fmaf(ptrs[radius - d][i] + ptrs[radius + d][i],
                         ky[radius - d], a);
            }
            out[i] = a;
        }
    } else {
        uint32_t i = 0u;
        for (; i + 16u <= n_elems; i += 16u) {
            const float *r0 = ptrs[0] + i;
            float w0 = ky[0];
            float32x4_t a0 = vmulq_n_f32(vld1q_f32(r0 + 0u), w0);
            float32x4_t a1 = vmulq_n_f32(vld1q_f32(r0 + 4u), w0);
            float32x4_t a2 = vmulq_n_f32(vld1q_f32(r0 + 8u), w0);
            float32x4_t a3 = vmulq_n_f32(vld1q_f32(r0 + 12u), w0);
            for (uint32_t j = 1u; j < klen; j++) {
                float w = ky[j];
                const float *rj = ptrs[j] + i;
                a0 = vfmaq_n_f32(a0, vld1q_f32(rj + 0u), w);
                a1 = vfmaq_n_f32(a1, vld1q_f32(rj + 4u), w);
                a2 = vfmaq_n_f32(a2, vld1q_f32(rj + 8u), w);
                a3 = vfmaq_n_f32(a3, vld1q_f32(rj + 12u), w);
            }
            vst1q_f32(out + i + 0u, a0);
            vst1q_f32(out + i + 4u, a1);
            vst1q_f32(out + i + 8u, a2);
            vst1q_f32(out + i + 12u, a3);
        }
        for (; i + 4u <= n_elems; i += 4u) {
            float32x4_t a0 = vmulq_n_f32(vld1q_f32(ptrs[0] + i), ky[0]);
            for (uint32_t j = 1u; j < klen; j++) {
                a0 = vfmaq_n_f32(a0, vld1q_f32(ptrs[j] + i), ky[j]);
            }
            vst1q_f32(out + i, a0);
        }
        for (; i < n_elems; i++) {
            float a = ptrs[0][i] * ky[0];
            for (uint32_t j = 1u; j < klen; j++) {
                a = fmaf(ptrs[j][i], ky[j], a);
            }
            out[i] = a;
        }
    }

    if (dt != BM_IMG_F32) {
        store_f32_to_dst(tmp_out, dst, dt, dst_elem_off, n_elems);
    }
}

static void sep_conv_worker(void *vctx, uint32_t part)
{
    const sep_conv_ctx *ctx = (const sep_conv_ctx *)vctx;
    const uint32_t total_rows = ctx->row_end - ctx->row_start;
    const uint32_t y_lo = ctx->row_start + (uint32_t)(((uint64_t)part * total_rows) / ctx->parts);
    const uint32_t y_hi = ctx->row_start + (uint32_t)(((uint64_t)(part + 1u) * total_rows) / ctx->parts);
    if (y_lo >= y_hi) {
        return;
    }

    const uint32_t width = ctx->src_desc.width;
    const uint32_t height = ctx->src_desc.height;
    const uint32_t ch = ctx->src_desc.channels;
    const bm_img_dtype dt = ctx->src_desc.dtype;
    const uint32_t src_st = img_eff_stride(&ctx->src_desc);
    const uint32_t dst_st = img_eff_stride(&ctx->dst_desc);
    const uint32_t r = ctx->radius;
    const uint32_t klen = 2u * r + 1u;
    const uint32_t tile_w = ctx->tile_w;
    const uint32_t tile_elems = tile_w * ch;
    const uint32_t pad_elems = (tile_w + 2u * r) * ch;

    float *base = ctx->ring_pool + (size_t)part * ctx->ring_floats_per_part;
    float *ring = base;
    float *in_pad = base + (size_t)klen * tile_elems;
    float *tmp_out = in_pad + pad_elems;
    float *r_ptrs[2u * BM_IMG_MAX_RADIUS + 1u];

    for (uint32_t x0 = 0u; x0 < width; x0 += tile_w) {
        const uint32_t tw = (x0 + tile_w <= width) ? tile_w : (width - x0);
        const uint32_t te = tw * ch;
        const int32_t x_lo = (int32_t)x0 - (int32_t)r;
        const uint32_t load_px = tw + 2u * r;
        const int is_direct_f32 = (dt == BM_IMG_F32 && x0 >= r && x0 + tw + r <= width);

        // Pre-fill top 2*r rows: [y_lo - r .. y_lo + r - 1]
        for (uint32_t t = 0u; t < 2u * r; t++) {
            int32_t sy = (int32_t)y_lo - (int32_t)r + (int32_t)t;
            float *dst_ring = ring + (size_t)t * tile_elems;
            if (is_direct_f32 && sy >= 0 && sy < (int32_t)height) {
                const float *sp = (const float *)ctx->src +
                                  (size_t)sy * src_st + (size_t)x_lo * ch;
                hconv_f32_row(sp, dst_ring, tw, ch, r, ctx->kx, ctx->sym_x);
            } else {
                load_src_row_f32_tile(ctx->src, dt, src_st, width, ch, sy,
                                      height, x_lo, load_px, ctx->border,
                                      in_pad);
                hconv_f32_row(in_pad, dst_ring, tw, ch, r, ctx->kx, ctx->sym_x);
            }
        }

        uint32_t write_slot = 2u * r;
        for (uint32_t y = y_lo; y < y_hi; y++) {
            int32_t sy = (int32_t)y + (int32_t)r;
            float *dst_ring = ring + (size_t)write_slot * tile_elems;
            if (is_direct_f32 && sy >= 0 && sy < (int32_t)height) {
                const float *sp = (const float *)ctx->src +
                                  (size_t)sy * src_st + (size_t)x_lo * ch;
                hconv_f32_row(sp, dst_ring, tw, ch, r, ctx->kx, ctx->sym_x);
            } else {
                load_src_row_f32_tile(ctx->src, dt, src_st, width, ch, sy,
                                      height, x_lo, load_px, ctx->border,
                                      in_pad);
                hconv_f32_row(in_pad, dst_ring, tw, ch, r, ctx->kx, ctx->sym_x);
            }

            uint32_t s = write_slot + 1u;
            if (s == klen) {
                s = 0u;
            }
            for (uint32_t j = 0u; j < klen; j++) {
                r_ptrs[j] = ring + (size_t)s * tile_elems;
                s++;
                if (s == klen) {
                    s = 0u;
                }
            }

            size_t dst_off = (size_t)y * dst_st + (size_t)x0 * ch;
            vconv_ring_row(r_ptrs, klen, r, ctx->ky, ctx->sym_y, te, ctx->dst,
                           dt, dst_off, tmp_out);

            write_slot++;
            if (write_slot == klen) {
                write_slot = 0u;
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_img_sep_conv2d_rows(const bm_img_desc *src_desc, const void *src,
                           const bm_img_desc *dst_desc, void *dst,
                           uint32_t radius, const float *kx, const float *ky,
                           bm_img_border border, uint32_t threads,
                           uint32_t row_start, uint32_t row_end)
{
    if (row_start >= row_end || row_end > src_desc->height) {
        return BM_OK;
    }
    const uint32_t klen = 2u * radius + 1u;
    const uint32_t ch = src_desc->channels;
    uint32_t tile_w = (48u * 1024u) / (klen * ch * (uint32_t)sizeof(float));
    tile_w = (tile_w / 16u) * 16u;
    if (ch == 4u) {
        if (tile_w < 32u) {
            tile_w = 32u;
        }
        if (tile_w > 256u) {
            tile_w = 256u;
        }
    } else {
        if (tile_w < 64u) {
            tile_w = 64u;
        }
        if (tile_w > 1024u) {
            tile_w = 1024u;
        }
    }
    if (tile_w > src_desc->width) {
        tile_w = src_desc->width;
    }

    uint32_t rows = row_end - row_start;
    uint32_t nt = choose_img_threads(threads, rows, src_desc->width, 4096u);

    size_t ring_floats =
        ((size_t)klen + 1u) * (size_t)tile_w * ch +
        (size_t)(tile_w + 2u * radius) * ch + 32u;
    // Pad per-part stride to 128-byte cacheline multiple (32 floats)
    ring_floats = (ring_floats + 31u) & ~(size_t)31u;
    int scratch_slot = -1;
    float *pool = (float *)cpu_scratch_borrow(
        (size_t)nt * ring_floats * sizeof(float), &scratch_slot);
    if (pool == NULL) {
        return BM_ERR_MEMORY;
    }

    int sym_x = 1, sym_y = 1;
    for (uint32_t d = 1u; d <= radius; d++) {
        if (kx[radius - d] != kx[radius + d]) {
            sym_x = 0;
        }
        if (ky[radius - d] != ky[radius + d]) {
            sym_y = 0;
        }
    }

    sep_conv_ctx ctx = {
        .src_desc = *src_desc,
        .dst_desc = *dst_desc,
        .src = src,
        .dst = dst,
        .radius = radius,
        .sym_x = sym_x,
        .sym_y = sym_y,
        .border = border,
        .row_start = row_start,
        .row_end = row_end,
        .parts = nt,
        .tile_w = tile_w,
        .ring_floats_per_part = ring_floats,
        .ring_pool = pool,
    };
    memcpy(ctx.kx, kx, (size_t)klen * sizeof(float));
    memcpy(ctx.ky, ky, (size_t)klen * sizeof(float));

    if (nt == 1u) {
        sep_conv_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(sep_conv_worker, &ctx, nt);
    }
    cpu_scratch_release(scratch_slot, pool);
    return BM_OK;
}

bm_status bm_cpu_img_sep_conv2d(const bm_img_desc *src_desc, const void *src,
                                const bm_img_desc *dst_desc, void *dst,
                                uint32_t radius, const float *kx,
                                const float *ky, bm_img_border border,
                                uint32_t threads)
{
    bm_status st = check_same_shape_pair(src_desc, src, dst_desc, dst, threads);
    if (st != BM_OK) {
        return st;
    }
    if (radius == 0u || radius > BM_IMG_MAX_RADIUS || kx == NULL ||
        ky == NULL || !valid_border(border)) {
        return BM_ERR_ARG;
    }
    uint32_t klen = 2u * radius + 1u;
    for (uint32_t i = 0u; i < klen; i++) {
        if (!isfinite(kx[i]) || !isfinite(ky[i])) {
            return BM_ERR_ARG;
        }
    }
    return bm_cpu_img_sep_conv2d_rows(src_desc, src, dst_desc, dst, radius, kx,
                                      ky, border, threads, 0u,
                                      src_desc->height);
}

bm_status bm_cpu_img_gaussian(const bm_img_desc *src_desc, const void *src,
                              const bm_img_desc *dst_desc, void *dst,
                              uint32_t radius, float sigma,
                              bm_img_border border, uint32_t threads)
{
    bm_status st = check_same_shape_pair(src_desc, src, dst_desc, dst, threads);
    if (st != BM_OK) {
        return st;
    }
    if (radius == 0u || radius > BM_IMG_MAX_RADIUS || !isfinite(sigma) ||
        sigma <= 0.0f || !valid_border(border)) {
        return BM_ERR_ARG;
    }
    float k[2u * BM_IMG_MAX_RADIUS + 1u];
    bm_img_build_gaussian_kernel(radius, sigma, k);
    return bm_cpu_img_sep_conv2d_rows(src_desc, src, dst_desc, dst, radius, k,
                                      k, border, threads, 0u, src_desc->height);
}

// ---------------------------------------------------------------------------
// 2. Edge-Preserving 2D Bilateral Filter (10-Core NEON + 256-entry U8 LUT)
// ---------------------------------------------------------------------------

typedef struct bilat_ctx {
    bm_img_desc src_desc;
    bm_img_desc dst_desc;
    const void *src;
    void *dst;
    uint32_t radius;
    float neg_inv2ss;
    float neg_inv2sr;
    float sp[2u * BM_IMG_MAX_BILATERAL_RADIUS + 1u];
    float rlut[256];
    bm_img_border border;
    uint32_t row_start;
    uint32_t row_end;
    uint32_t parts;
} bilat_ctx;

static void bilat_worker(void *vctx, uint32_t part)
{
    const bilat_ctx *ctx = (const bilat_ctx *)vctx;
    const uint32_t total_rows = ctx->row_end - ctx->row_start;
    const uint32_t y_lo = ctx->row_start + (uint32_t)(((uint64_t)part * total_rows) / ctx->parts);
    const uint32_t y_hi = ctx->row_start + (uint32_t)(((uint64_t)(part + 1u) * total_rows) / ctx->parts);
    if (y_lo >= y_hi) {
        return;
    }

    const uint32_t w = ctx->src_desc.width;
    const uint32_t h = ctx->src_desc.height;
    const uint32_t ch = ctx->src_desc.channels;
    const uint32_t src_st = img_eff_stride(&ctx->src_desc);
    const uint32_t dst_st = img_eff_stride(&ctx->dst_desc);
    const int32_t r = (int32_t)ctx->radius;
    const int32_t wm1 = (int32_t)w - 1;
    const int32_t hm1 = (int32_t)h - 1;
    const bm_img_border border = ctx->border;
    const float *sp = ctx->sp;
    const float *rlut = ctx->rlut;

    if (ctx->src_desc.dtype == BM_IMG_U8) {
        const uint8_t *sbase = (const uint8_t *)ctx->src;
        uint8_t *dbase = (uint8_t *)ctx->dst;
        if (ch == 4u) {
            for (uint32_t y = y_lo; y < y_hi; y++) {
                const uint8_t *crow = sbase + (size_t)y * src_st;
                uint8_t *drow = dbase + (size_t)y * dst_st;
                for (uint32_t x = 0u; x < w; x++) {
                    const uint8_t *cp = crow + (size_t)x * 4u;
                    int32_t cr = cp[0], cg = cp[1], cb = cp[2];
                    float32x4_t acc = vdupq_n_f32(0.0f);
                    const int interior_x =
                        ((int32_t)x >= r && (int32_t)x + r <= wm1);
                    for (int32_t dy = -r; dy <= r; dy++) {
                        float wy = sp[dy + r];
                        int32_t sy = (int32_t)y + dy;
                        int y_oob = (sy < 0 || sy > hm1);
                        if (y_oob && border == BM_IMG_BORDER_ZERO) {
                            float wr = rlut[cr] * rlut[cg] * rlut[cb];
                            float row_ws = 0.0f;
                            for (int32_t dx = -r; dx <= r; dx++) {
                                row_ws += sp[dx + r];
                            }
                            float wt = wy * row_ws * wr;
                            acc = vsetq_lane_f32(vgetq_lane_f32(acc, 3) + wt,
                                                 acc, 3);
                            continue;
                        }
                        if (y_oob) {
                            sy = clamp_i32(sy, 0, hm1);
                        }
                        const uint8_t *qrow = sbase + (size_t)sy * src_st;
                        if (interior_x) {
                            const uint8_t *qp =
                                qrow + (size_t)((int32_t)x - r) * 4u;
                            for (int32_t dx = -r; dx <= r; dx++, qp += 4) {
                                int32_t dr = (int32_t)qp[0] - cr;
                                int32_t dg = (int32_t)qp[1] - cg;
                                int32_t db = (int32_t)qp[2] - cb;
                                if (dr < 0) dr = -dr;
                                if (dg < 0) dg = -dg;
                                if (db < 0) db = -db;
                                float wt = wy * sp[dx + r] *
                                           (rlut[dr] * rlut[dg] * rlut[db]);
                                float32x4_t qv = {(float)qp[0], (float)qp[1],
                                                  (float)qp[2], 1.0f};
                                acc = vfmaq_n_f32(acc, qv, wt);
                            }
                        } else {
                            for (int32_t dx = -r; dx <= r; dx++) {
                                int32_t sx = (int32_t)x + dx;
                                int x_oob = (sx < 0 || sx > wm1);
                                float qr = 0.0f, qg = 0.0f, qb = 0.0f;
                                int32_t dr = cr, dg = cg, db = cb;
                                if (!x_oob || border == BM_IMG_BORDER_CLAMP) {
                                    sx = clamp_i32(sx, 0, wm1);
                                    const uint8_t *qp = qrow + (size_t)sx * 4u;
                                    qr = (float)qp[0];
                                    qg = (float)qp[1];
                                    qb = (float)qp[2];
                                    dr = (int32_t)qp[0] - cr;
                                    dg = (int32_t)qp[1] - cg;
                                    db = (int32_t)qp[2] - cb;
                                    if (dr < 0) dr = -dr;
                                    if (dg < 0) dg = -dg;
                                    if (db < 0) db = -db;
                                }
                                float wt = wy * sp[dx + r] *
                                           (rlut[dr] * rlut[dg] * rlut[db]);
                                float32x4_t qv = {qr, qg, qb, 1.0f};
                                acc = vfmaq_n_f32(acc, qv, wt);
                            }
                        }
                    }
                    float ws = vgetq_lane_f32(acc, 3);
                    float inv_w = ws > 0.0f ? (1.0f / ws) : 0.0f;
                    uint8_t *dp = drow + (size_t)x * 4u;
                    dp[0] = quantize_u8_scalar(vgetq_lane_f32(acc, 0) * inv_w);
                    dp[1] = quantize_u8_scalar(vgetq_lane_f32(acc, 1) * inv_w);
                    dp[2] = quantize_u8_scalar(vgetq_lane_f32(acc, 2) * inv_w);
                    dp[3] = cp[3];
                }
            }
        } else {
            for (uint32_t y = y_lo; y < y_hi; y++) {
                const uint8_t *crow = sbase + (size_t)y * src_st;
                uint8_t *drow = dbase + (size_t)y * dst_st;
                for (uint32_t x = 0u; x < w; x++) {
                    int32_t c0 = crow[x];
                    float sum = 0.0f, wsum = 0.0f;
                    const int interior_x =
                        ((int32_t)x >= r && (int32_t)x + r <= wm1);
                    for (int32_t dy = -r; dy <= r; dy++) {
                        float wy = sp[dy + r];
                        int32_t sy = (int32_t)y + dy;
                        int y_oob = (sy < 0 || sy > hm1);
                        if (y_oob && border == BM_IMG_BORDER_ZERO) {
                            float wr = rlut[c0];
                            float row_ws = 0.0f;
                            for (int32_t dx = -r; dx <= r; dx++) {
                                row_ws += sp[dx + r];
                            }
                            wsum += wy * row_ws * wr;
                            continue;
                        }
                        if (y_oob) {
                            sy = clamp_i32(sy, 0, hm1);
                        }
                        const uint8_t *qrow = sbase + (size_t)sy * src_st;
                        if (interior_x) {
                            const uint8_t *qp = qrow + ((int32_t)x - r);
                            for (int32_t dx = -r; dx <= r; dx++, qp++) {
                                int32_t dv = (int32_t)(*qp) - c0;
                                if (dv < 0) dv = -dv;
                                float wt = wy * sp[dx + r] * rlut[dv];
                                sum = fmaf((float)(*qp), wt, sum);
                                wsum += wt;
                            }
                        } else {
                            for (int32_t dx = -r; dx <= r; dx++) {
                                int32_t sx = (int32_t)x + dx;
                                int x_oob = (sx < 0 || sx > wm1);
                                float qv = 0.0f;
                                int32_t dv = c0;
                                if (!x_oob || border == BM_IMG_BORDER_CLAMP) {
                                    sx = clamp_i32(sx, 0, wm1);
                                    qv = (float)qrow[sx];
                                    dv = (int32_t)qrow[sx] - c0;
                                    if (dv < 0) dv = -dv;
                                }
                                float wt = wy * sp[dx + r] * rlut[dv];
                                sum = fmaf(qv, wt, sum);
                                wsum += wt;
                            }
                        }
                    }
                    drow[x] = quantize_u8_scalar(wsum > 0.0f ? (sum / wsum)
                                                             : 0.0f);
                }
            }
        }
        return;
    }

    // F32 Bilateral (NEON 4 pixels/iter in interior!)
    const float *sbase = (const float *)ctx->src;
    float *dbase = (float *)ctx->dst;
    const float nss = ctx->neg_inv2ss;
    const float nsr = ctx->neg_inv2sr;
    const float32x4_t v_nsr = vdupq_n_f32(nsr);

    if (ch == 4u) {
        for (uint32_t y = y_lo; y < y_hi; y++) {
            const float *crow = sbase + (size_t)y * src_st;
            float *drow = dbase + (size_t)y * dst_st;
            uint32_t x = 0u;
            // Vectorized 4-pixel interior strip: x >= r && x + 3 + r <= wm1
            for (; x < w; ) {
                if ((int32_t)x >= r && (int32_t)x + 3 + r <= wm1) {
                    float32x4x4_t c4 = vld4q_f32(crow + (size_t)x * 4u);
                    float32x4_t sr = vdupq_n_f32(0.0f);
                    float32x4_t sg = vdupq_n_f32(0.0f);
                    float32x4_t sb = vdupq_n_f32(0.0f);
                    float32x4_t ws = vdupq_n_f32(0.0f);
                    for (int32_t dy = -r; dy <= r; dy++) {
                        float sy2 = (float)(dy * dy) * nss;
                        int32_t sy = (int32_t)y + dy;
                        int y_oob = (sy < 0 || sy > hm1);
                        if (y_oob && border == BM_IMG_BORDER_ZERO) {
                            float32x4_t dr2 = vfmaq_f32(
                                vfmaq_f32(vmulq_f32(c4.val[0], c4.val[0]),
                                          c4.val[1], c4.val[1]),
                                c4.val[2], c4.val[2]);
                            float32x4_t dr2s = vmulq_f32(dr2, v_nsr);
                            for (int32_t dx = -r; dx <= r; dx++) {
                                float32x4_t arg = vaddq_f32(
                                    dr2s,
                                    vdupq_n_f32(sy2 + (float)(dx * dx) * nss));
                                ws = vaddq_f32(ws, neon_exp_neg_f32_v(arg));
                            }
                            continue;
                        }
                        if (y_oob) {
                            sy = clamp_i32(sy, 0, hm1);
                        }
                        const float *qrow = sbase + (size_t)sy * src_st;
                        for (int32_t dx = -r; dx <= r; dx++) {
                            float32x4x4_t q4 = vld4q_f32(
                                qrow + (size_t)((int32_t)x + dx) * 4u);
                            float32x4_t dr = vsubq_f32(q4.val[0], c4.val[0]);
                            float32x4_t dg = vsubq_f32(q4.val[1], c4.val[1]);
                            float32x4_t db = vsubq_f32(q4.val[2], c4.val[2]);
                            float32x4_t dr2 = vfmaq_f32(
                                vfmaq_f32(vmulq_f32(dr, dr), dg, dg), db, db);
                            float32x4_t arg = vfmaq_f32(
                                vdupq_n_f32(sy2 + (float)(dx * dx) * nss), dr2,
                                v_nsr);
                            float32x4_t wt = neon_exp_neg_f32_v(arg);
                            sr = vfmaq_f32(sr, q4.val[0], wt);
                            sg = vfmaq_f32(sg, q4.val[1], wt);
                            sb = vfmaq_f32(sb, q4.val[2], wt);
                            ws = vaddq_f32(ws, wt);
                        }
                    }
                    float32x4x4_t o4;
                    o4.val[0] = vdivq_f32(sr, ws);
                    o4.val[1] = vdivq_f32(sg, ws);
                    o4.val[2] = vdivq_f32(sb, ws);
                    o4.val[3] = c4.val[3];
                    vst4q_f32(drow + (size_t)x * 4u, o4);
                    x += 4u;
                } else {
                    const float *cp = crow + (size_t)x * 4u;
                    float cr = cp[0], cg = cp[1], cb = cp[2];
                    float sr = 0.0f, sg = 0.0f, sb = 0.0f, ws = 0.0f;
                    for (int32_t dy = -r; dy <= r; dy++) {
                        float sy2 = (float)(dy * dy) * nss;
                        int32_t sy = (int32_t)y + dy;
                        int y_oob = (sy < 0 || sy > hm1);
                        const float *qrow =
                            (y_oob && border == BM_IMG_BORDER_ZERO)
                                ? NULL
                                : (sbase + (size_t)clamp_i32(sy, 0, hm1) * src_st);
                        for (int32_t dx = -r; dx <= r; dx++) {
                            int32_t sx = (int32_t)x + dx;
                            int oob = (qrow == NULL) ||
                                      ((sx < 0 || sx > wm1) &&
                                       border == BM_IMG_BORDER_ZERO);
                            float qr = 0.0f, qg = 0.0f, qb = 0.0f;
                            if (!oob) {
                                const float *qp =
                                    qrow + (size_t)clamp_i32(sx, 0, wm1) * 4u;
                                qr = qp[0];
                                qg = qp[1];
                                qb = qp[2];
                            }
                            float dr = qr - cr, dg = qg - cg, db = qb - cb;
                            float dr2 = dr * dr + dg * dg + db * db;
                            float wt =
                                expf(sy2 + (float)(dx * dx) * nss + dr2 * nsr);
                            sr = fmaf(qr, wt, sr);
                            sg = fmaf(qg, wt, sg);
                            sb = fmaf(qb, wt, sb);
                            ws += wt;
                        }
                    }
                    float inv_w = ws > 0.0f ? (1.0f / ws) : 0.0f;
                    float *dp = drow + (size_t)x * 4u;
                    dp[0] = sr * inv_w;
                    dp[1] = sg * inv_w;
                    dp[2] = sb * inv_w;
                    dp[3] = cp[3];
                    x++;
                }
            }
        }
    } else {
        for (uint32_t y = y_lo; y < y_hi; y++) {
            const float *crow = sbase + (size_t)y * src_st;
            float *drow = dbase + (size_t)y * dst_st;
            for (uint32_t x = 0u; x < w; ) {
                if ((int32_t)x >= r && (int32_t)x + 3 + r <= wm1) {
                    float32x4_t c0 = vld1q_f32(crow + x);
                    float32x4_t sm = vdupq_n_f32(0.0f);
                    float32x4_t ws = vdupq_n_f32(0.0f);
                    for (int32_t dy = -r; dy <= r; dy++) {
                        float sy2 = (float)(dy * dy) * nss;
                        int32_t sy = (int32_t)y + dy;
                        int y_oob = (sy < 0 || sy > hm1);
                        if (y_oob && border == BM_IMG_BORDER_ZERO) {
                            float32x4_t dr2s =
                                vmulq_f32(vmulq_f32(c0, c0), v_nsr);
                            for (int32_t dx = -r; dx <= r; dx++) {
                                ws = vaddq_f32(
                                    ws,
                                    neon_exp_neg_f32_v(vaddq_f32(
                                        dr2s,
                                        vdupq_n_f32(sy2 +
                                                    (float)(dx * dx) * nss))));
                            }
                            continue;
                        }
                        if (y_oob) {
                            sy = clamp_i32(sy, 0, hm1);
                        }
                        const float *qrow = sbase + (size_t)sy * src_st;
                        for (int32_t dx = -r; dx <= r; dx++) {
                            float32x4_t qv = vld1q_f32(qrow + ((int32_t)x + dx));
                            float32x4_t d = vsubq_f32(qv, c0);
                            float32x4_t arg = vfmaq_f32(
                                vdupq_n_f32(sy2 + (float)(dx * dx) * nss),
                                vmulq_f32(d, d), v_nsr);
                            float32x4_t wt = neon_exp_neg_f32_v(arg);
                            sm = vfmaq_f32(sm, qv, wt);
                            ws = vaddq_f32(ws, wt);
                        }
                    }
                    vst1q_f32(drow + x, vdivq_f32(sm, ws));
                    x += 4u;
                } else {
                    float c0 = crow[x];
                    float sm = 0.0f, ws = 0.0f;
                    for (int32_t dy = -r; dy <= r; dy++) {
                        float sy2 = (float)(dy * dy) * nss;
                        int32_t sy = (int32_t)y + dy;
                        int y_oob = (sy < 0 || sy > hm1);
                        const float *qrow =
                            (y_oob && border == BM_IMG_BORDER_ZERO)
                                ? NULL
                                : (sbase + (size_t)clamp_i32(sy, 0, hm1) * src_st);
                        for (int32_t dx = -r; dx <= r; dx++) {
                            int32_t sx = (int32_t)x + dx;
                            int oob = (qrow == NULL) ||
                                      ((sx < 0 || sx > wm1) &&
                                       border == BM_IMG_BORDER_ZERO);
                            float qv =
                                oob ? 0.0f : qrow[clamp_i32(sx, 0, wm1)];
                            float d = qv - c0;
                            float wt =
                                expf(sy2 + (float)(dx * dx) * nss + d * d * nsr);
                            sm = fmaf(qv, wt, sm);
                            ws += wt;
                        }
                    }
                    drow[x] = ws > 0.0f ? (sm / ws) : 0.0f;
                    x++;
                }
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_img_bilateral_rows(const bm_img_desc *src_desc, const void *src,
                          const bm_img_desc *dst_desc, void *dst,
                          uint32_t radius, float sigma_space, float sigma_range,
                          bm_img_border border, uint32_t threads,
                          uint32_t row_start, uint32_t row_end)
{
    if (row_start >= row_end || row_end > src_desc->height) {
        return BM_OK;
    }
    uint32_t rows = row_end - row_start;
    uint32_t nt = choose_img_threads(threads, rows, src_desc->width, 1024u);

    double inv2ss = -1.0 / (2.0 * (double)sigma_space * (double)sigma_space);
    double inv2sr = -1.0 / (2.0 * (double)sigma_range * (double)sigma_range);

    bilat_ctx ctx = {
        .src_desc = *src_desc,
        .dst_desc = *dst_desc,
        .src = src,
        .dst = dst,
        .radius = radius,
        .neg_inv2ss = (float)inv2ss,
        .neg_inv2sr = (float)inv2sr,
        .border = border,
        .row_start = row_start,
        .row_end = row_end,
        .parts = nt,
    };
    int32_t ir = (int32_t)radius;
    for (int32_t d = -ir; d <= ir; d++) {
        ctx.sp[d + ir] = (float)exp((double)(d * d) * inv2ss);
    }
    for (uint32_t d = 0u; d < 256u; d++) {
        ctx.rlut[d] = (float)exp((double)(d * d) * inv2sr);
    }

    if (nt == 1u) {
        bilat_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(bilat_worker, &ctx, nt);
    }
    return BM_OK;
}

bm_status bm_cpu_img_bilateral(const bm_img_desc *src_desc, const void *src,
                               const bm_img_desc *dst_desc, void *dst,
                               uint32_t radius, float sigma_space,
                               float sigma_range, bm_img_border border,
                               uint32_t threads)
{
    bm_status st = check_same_shape_pair(src_desc, src, dst_desc, dst, threads);
    if (st != BM_OK) {
        return st;
    }
    if (src_desc->dtype != BM_IMG_U8 && src_desc->dtype != BM_IMG_F32) {
        return BM_ERR_ARG;
    }
    if (radius == 0u || radius > BM_IMG_MAX_BILATERAL_RADIUS ||
        !isfinite(sigma_space) || sigma_space <= 0.0f ||
        !isfinite(sigma_range) || sigma_range <= 0.0f ||
        !valid_border(border)) {
        return BM_ERR_ARG;
    }
    return bm_cpu_img_bilateral_rows(src_desc, src, dst_desc, dst, radius,
                                     sigma_space, sigma_range, border, threads,
                                     0u, src_desc->height);
}

// ---------------------------------------------------------------------------
// 3. High-Quality Image Resize (Bilinear, Keys Bicubic a=-0.5, AA Lanczos-3)
// ---------------------------------------------------------------------------

typedef struct res_axis_table {
    int32_t *start;
    uint32_t *count;
    size_t *offset;
    float *weights;
    uint32_t max_taps;
} res_axis_table;

static void res_axis_free(res_axis_table *t)
{
    free(t->start);
    free(t->count);
    free(t->offset);
    free(t->weights);
    memset(t, 0, sizeof *t);
}

static double res_kernel_eval(double u, bm_img_interp interp)
{
    double au = fabs(u);
    if (interp == BM_IMG_INTERP_BICUBIC) {
        if (au < 1.0) {
            return (1.5 * au - 2.5) * au * au + 1.0;
        }
        if (au < 2.0) {
            return ((-0.5 * au + 2.5) * au - 4.0) * au + 2.0;
        }
        return 0.0;
    }
    // BM_IMG_INTERP_LANCZOS3
    if (au < 1e-12) {
        return 1.0;
    }
    if (au >= 3.0) {
        return 0.0;
    }
    double px = M_PI * au;
    double px3 = px * (1.0 / 3.0);
    return (sin(px) * sin(px3)) / (px * px3);
}

static bm_status res_axis_build(uint32_t src_d, uint32_t dst_d,
                                bm_img_interp interp, res_axis_table *out)
{
    memset(out, 0, sizeof *out);
    out->start = malloc((size_t)dst_d * sizeof(int32_t));
    out->count = malloc((size_t)dst_d * sizeof(uint32_t));
    out->offset = malloc((size_t)dst_d * sizeof(size_t));
    if (out->start == NULL || out->count == NULL || out->offset == NULL) {
        res_axis_free(out);
        return BM_ERR_MEMORY;
    }

    const double ratio = (double)src_d / (double)dst_d;
    const double fscale =
        (interp == BM_IMG_INTERP_BILINEAR || ratio <= 1.0) ? 1.0 : ratio;
    const double base_a = (interp == BM_IMG_INTERP_BILINEAR)  ? 1.0
                          : (interp == BM_IMG_INTERP_BICUBIC) ? 2.0
                                                              : 3.0;
    const double support = base_a * fscale;

    // Pass 1: determine exact tap span and total weights count
    size_t total_w = 0u;
    uint32_t max_t = 0u;
    for (uint32_t i = 0u; i < dst_d; i++) {
        double s = ((double)i + 0.5) * ratio - 0.5;
        int32_t t0, t1;
        if (interp == BM_IMG_INTERP_BILINEAR) {
            t0 = (int32_t)floor(s);
            t1 = t0 + 1;
        } else {
            t0 = (int32_t)ceil(s - support);
            t1 = (int32_t)floor(s + support);
            if (t1 < t0) {
                t0 = (int32_t)floor(s + 0.5);
                t1 = t0;
            }
        }
        uint32_t cnt = (uint32_t)(t1 - t0 + 1);
        out->start[i] = t0;
        out->count[i] = cnt;
        out->offset[i] = total_w;
        total_w += cnt;
        if (cnt > max_t) {
            max_t = cnt;
        }
    }
    out->max_taps = max_t;
    out->weights = malloc(total_w * sizeof(float));
    if (out->weights == NULL) {
        res_axis_free(out);
        return BM_ERR_MEMORY;
    }

    // Pass 2: evaluate in double, normalize to sum 1.0, cast to float32
    double *tmp = malloc((size_t)max_t * sizeof(double));
    if (tmp == NULL) {
        res_axis_free(out);
        return BM_ERR_MEMORY;
    }
    for (uint32_t i = 0u; i < dst_d; i++) {
        double s = ((double)i + 0.5) * ratio - 0.5;
        int32_t t0 = out->start[i];
        uint32_t cnt = out->count[i];
        float *wp = out->weights + out->offset[i];
        if (interp == BM_IMG_INTERP_BILINEAR) {
            double frac = s - (double)t0;
            wp[0] = (float)(1.0 - frac);
            wp[1] = (float)frac;
        } else {
            double wsum = 0.0;
            for (uint32_t k = 0u; k < cnt; k++) {
                double u = (s - (double)(t0 + (int32_t)k)) / fscale;
                double w = res_kernel_eval(u, interp);
                tmp[k] = w;
                wsum += w;
            }
            if (fabs(wsum) > 1e-12) {
                double inv = 1.0 / wsum;
                for (uint32_t k = 0u; k < cnt; k++) {
                    wp[k] = (float)(tmp[k] * inv);
                }
            } else {
                for (uint32_t k = 0u; k < cnt; k++) {
                    wp[k] = (k == cnt / 2u) ? 1.0f : 0.0f;
                }
            }
        }
    }
    free(tmp);
    return BM_OK;
}

typedef struct resize_ctx {
    bm_img_desc src_desc;
    bm_img_desc dst_desc;
    const void *src;
    void *dst;
    res_axis_table tx;
    res_axis_table ty;
    uint32_t row_start;
    uint32_t row_end;
    uint32_t parts;
    uint32_t ring_h;
    size_t part_floats;
    float *ring_pool;
    int32_t *tag_pool;
    float **ptr_pool;
} resize_ctx;

static void resize_h_row(const void *src, bm_img_dtype dt, uint32_t src_st,
                         uint32_t src_w, uint32_t ch, uint32_t sy,
                         uint32_t dst_w, const res_axis_table *tx,
                         float *src_f32_buf, float *out_row)
{
    // Convert source row to contiguous float32 once so horizontal gather reads
    // pure L1 float32 vectors cleanly across U8/F16/F32.
    const float *srow;
    if (dt == BM_IMG_F32) {
        srow = (const float *)src + (size_t)sy * src_st;
    } else {
        uint32_t n_elems = src_w * ch;
        size_t sidx = (size_t)sy * src_st;
        if (dt == BM_IMG_U8) {
            const uint8_t *sp = (const uint8_t *)src + sidx;
            uint32_t i = 0u;
            for (; i + 16u <= n_elems; i += 16u) {
                uint8x16_t b = vld1q_u8(sp + i);
                uint16x8_t lo = vmovl_u8(vget_low_u8(b));
                uint16x8_t hi = vmovl_u8(vget_high_u8(b));
                vst1q_f32(src_f32_buf + i + 0u,
                          vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))));
                vst1q_f32(src_f32_buf + i + 4u,
                          vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo))));
                vst1q_f32(src_f32_buf + i + 8u,
                          vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))));
                vst1q_f32(src_f32_buf + i + 12u,
                          vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi))));
            }
            for (; i < n_elems; i++) {
                src_f32_buf[i] = (float)sp[i];
            }
        } else {
            const uint16_t *sp = (const uint16_t *)src + sidx;
            uint32_t i = 0u;
            for (; i + 8u <= n_elems; i += 8u) {
                float16x8_t hv = vld1q_f16((const float16_t *)(sp + i));
                vst1q_f32(src_f32_buf + i + 0u, vcvt_f32_f16(vget_low_f16(hv)));
                vst1q_f32(src_f32_buf + i + 4u,
                          vcvt_f32_f16(vget_high_f16(hv)));
            }
            for (; i < n_elems; i++) {
                src_f32_buf[i] = f16_to_f32_scalar(sp[i]);
            }
        }
        srow = src_f32_buf;
    }

    const int32_t wm1 = (int32_t)src_w - 1;
    if (ch == 4u) {
        for (uint32_t dx = 0u; dx < dst_w; dx++) {
            int32_t t0 = tx->start[dx];
            uint32_t cnt = tx->count[dx];
            const float *wp = tx->weights + tx->offset[dx];
            float32x4_t acc = vdupq_n_f32(0.0f);
            if (t0 >= 0 && t0 + (int32_t)cnt - 1 <= wm1) {
                const float *sp = srow + (size_t)t0 * 4u;
                for (uint32_t k = 0u; k < cnt; k++) {
                    acc = vfmaq_n_f32(acc, vld1q_f32(sp + (size_t)k * 4u),
                                      wp[k]);
                }
            } else {
                for (uint32_t k = 0u; k < cnt; k++) {
                    int32_t ix = clamp_i32(t0 + (int32_t)k, 0, wm1);
                    acc = vfmaq_n_f32(acc, vld1q_f32(srow + (size_t)ix * 4u),
                                      wp[k]);
                }
            }
            vst1q_f32(out_row + (size_t)dx * 4u, acc);
        }
    } else {
        for (uint32_t dx = 0u; dx < dst_w; dx++) {
            int32_t t0 = tx->start[dx];
            uint32_t cnt = tx->count[dx];
            const float *wp = tx->weights + tx->offset[dx];
            float acc = 0.0f;
            if (t0 >= 0 && t0 + (int32_t)cnt - 1 <= wm1) {
                const float *sp = srow + t0;
                for (uint32_t k = 0u; k < cnt; k++) {
                    acc = fmaf(sp[k], wp[k], acc);
                }
            } else {
                for (uint32_t k = 0u; k < cnt; k++) {
                    int32_t ix = clamp_i32(t0 + (int32_t)k, 0, wm1);
                    acc = fmaf(srow[ix], wp[k], acc);
                }
            }
            out_row[dx] = acc;
        }
    }
}

static void resize_worker(void *vctx, uint32_t part)
{
    const resize_ctx *ctx = (const resize_ctx *)vctx;
    const uint32_t total_rows = ctx->row_end - ctx->row_start;
    const uint32_t y_lo = ctx->row_start + (uint32_t)(((uint64_t)part * total_rows) / ctx->parts);
    const uint32_t y_hi = ctx->row_start + (uint32_t)(((uint64_t)(part + 1u) * total_rows) / ctx->parts);
    if (y_lo >= y_hi) {
        return;
    }

    const uint32_t src_w = ctx->src_desc.width;
    const uint32_t src_h = ctx->src_desc.height;
    const uint32_t dst_w = ctx->dst_desc.width;
    const uint32_t ch = ctx->src_desc.channels;
    const bm_img_dtype dt = ctx->src_desc.dtype;
    const uint32_t src_st = img_eff_stride(&ctx->src_desc);
    const uint32_t dst_st = img_eff_stride(&ctx->dst_desc);
    const uint32_t dst_elems = dst_w * ch;
    const uint32_t ring_h = ctx->ring_h;
    const int32_t hm1 = (int32_t)src_h - 1;

    float *base = ctx->ring_pool + (size_t)part * ctx->part_floats;
    float *ring = base;
    float *src_f32_buf = ring + (size_t)ring_h * dst_elems;
    float *tmp_out = src_f32_buf + (size_t)src_w * ch;
    int32_t *tags = ctx->tag_pool + (size_t)part * ring_h;
    for (uint32_t s = 0u; s < ring_h; s++) {
        tags[s] = -1;
    }

    float **ptrs = ctx->ptr_pool + (size_t)part * ctx->ty.max_taps;

    for (uint32_t dy = y_lo; dy < y_hi; dy++) {
        int32_t t0 = ctx->ty.start[dy];
        uint32_t cnt = ctx->ty.count[dy];
        const float *wy = ctx->ty.weights + ctx->ty.offset[dy];

        for (uint32_t k = 0u; k < cnt; k++) {
            uint32_t sy = (uint32_t)clamp_i32(t0 + (int32_t)k, 0, hm1);
            uint32_t slot = sy % ring_h;
            float *rrow = ring + (size_t)slot * dst_elems;
            if (tags[slot] != (int32_t)sy) {
                resize_h_row(ctx->src, dt, src_st, src_w, ch, sy, dst_w,
                             &ctx->tx, src_f32_buf, rrow);
                tags[slot] = (int32_t)sy;
            }
            ptrs[k] = rrow;
        }

        size_t dst_off = (size_t)dy * dst_st;
        float *out = (dt == BM_IMG_F32) ? ((float *)ctx->dst + dst_off)
                                        : tmp_out;
        uint32_t i = 0u;
        for (; i + 16u <= dst_elems; i += 16u) {
            const float *r0 = ptrs[0] + i;
            float w0 = wy[0];
            float32x4_t a0 = vmulq_n_f32(vld1q_f32(r0 + 0u), w0);
            float32x4_t a1 = vmulq_n_f32(vld1q_f32(r0 + 4u), w0);
            float32x4_t a2 = vmulq_n_f32(vld1q_f32(r0 + 8u), w0);
            float32x4_t a3 = vmulq_n_f32(vld1q_f32(r0 + 12u), w0);
            for (uint32_t k = 1u; k < cnt; k++) {
                float w = wy[k];
                const float *rk = ptrs[k] + i;
                a0 = vfmaq_n_f32(a0, vld1q_f32(rk + 0u), w);
                a1 = vfmaq_n_f32(a1, vld1q_f32(rk + 4u), w);
                a2 = vfmaq_n_f32(a2, vld1q_f32(rk + 8u), w);
                a3 = vfmaq_n_f32(a3, vld1q_f32(rk + 12u), w);
            }
            vst1q_f32(out + i + 0u, a0);
            vst1q_f32(out + i + 4u, a1);
            vst1q_f32(out + i + 8u, a2);
            vst1q_f32(out + i + 12u, a3);
        }
        for (; i + 4u <= dst_elems; i += 4u) {
            float32x4_t a0 = vmulq_n_f32(vld1q_f32(ptrs[0] + i), wy[0]);
            for (uint32_t k = 1u; k < cnt; k++) {
                a0 = vfmaq_n_f32(a0, vld1q_f32(ptrs[k] + i), wy[k]);
            }
            vst1q_f32(out + i, a0);
        }
        for (; i < dst_elems; i++) {
            float a = ptrs[0][i] * wy[0];
            for (uint32_t k = 1u; k < cnt; k++) {
                a = fmaf(ptrs[k][i], wy[k], a);
            }
            out[i] = a;
        }
        if (dt != BM_IMG_F32) {
            store_f32_to_dst(tmp_out, ctx->dst, dt, dst_off, dst_elems);
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_img_resize_rows(const bm_img_desc *src_desc, const void *src,
                       const bm_img_desc *dst_desc, void *dst,
                       bm_img_interp interp, uint32_t threads,
                       uint32_t row_start, uint32_t row_end)
{
    if (row_start >= row_end || row_end > dst_desc->height) {
        return BM_OK;
    }
    res_axis_table tx = {0}, ty = {0};
    bm_status st = res_axis_build(src_desc->width, dst_desc->width, interp, &tx);
    if (st != BM_OK) {
        return st;
    }
    st = res_axis_build(src_desc->height, dst_desc->height, interp, &ty);
    if (st != BM_OK) {
        res_axis_free(&tx);
        return st;
    }

    uint32_t rows = row_end - row_start;
    uint32_t nt = choose_img_threads(threads, rows, dst_desc->width, 4096u);
    uint32_t ring_h = ty.max_taps + 2u;
    if (ring_h > src_desc->height) {
        ring_h = src_desc->height;
    }

    size_t dst_elems = (size_t)dst_desc->width * dst_desc->channels;
    size_t src_elems = (size_t)src_desc->width * src_desc->channels;
    size_t part_floats = ((size_t)ring_h + 1u) * dst_elems + src_elems + 32u;
    part_floats = (part_floats + 31u) & ~(size_t)31u;

    float *ring_pool = malloc((size_t)nt * part_floats * sizeof(float));
    int32_t *tag_pool = malloc((size_t)nt * ring_h * sizeof(int32_t));
    float **ptr_pool = malloc((size_t)nt * ty.max_taps * sizeof(float *));
    if (ring_pool == NULL || tag_pool == NULL || ptr_pool == NULL) {
        free(ring_pool);
        free(tag_pool);
        free(ptr_pool);
        res_axis_free(&tx);
        res_axis_free(&ty);
        return BM_ERR_MEMORY;
    }

    resize_ctx ctx = {
        .src_desc = *src_desc,
        .dst_desc = *dst_desc,
        .src = src,
        .dst = dst,
        .tx = tx,
        .ty = ty,
        .row_start = row_start,
        .row_end = row_end,
        .parts = nt,
        .ring_h = ring_h,
        .part_floats = part_floats,
        .ring_pool = ring_pool,
        .tag_pool = tag_pool,
        .ptr_pool = ptr_pool,
    };
    if (nt == 1u) {
        resize_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(resize_worker, &ctx, nt);
    }
    free(ring_pool);
    free(tag_pool);
    free(ptr_pool);
    res_axis_free(&tx);
    res_axis_free(&ty);
    return BM_OK;
}

bm_status bm_cpu_img_resize(const bm_img_desc *src_desc, const void *src,
                            const bm_img_desc *dst_desc, void *dst,
                            bm_img_interp interp, uint32_t threads)
{
    if (src == NULL || dst == NULL || !valid_interp(interp)) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SME_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    bm_status st = bm_img_desc_check(src_desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_img_desc_check(dst_desc);
    if (st != BM_OK) {
        return st;
    }
    if (src_desc->dtype != dst_desc->dtype ||
        src_desc->channels != dst_desc->channels) {
        return BM_ERR_ARG;
    }
    if (img_ranges_overlap(src, img_total_bytes(src_desc), dst,
                           img_total_bytes(dst_desc))) {
        return BM_ERR_ARG;
    }
    return bm_cpu_img_resize_rows(src_desc, src, dst_desc, dst, interp, threads,
                                  0u, dst_desc->height);
}

// ---------------------------------------------------------------------------
// 4. Fused 3x3 Sobel Gradient Magnitude (10-Core NEON)
// ---------------------------------------------------------------------------

typedef struct sobel_ctx {
    bm_img_desc src_desc;
    bm_img_desc dst_desc;
    const void *src;
    void *dst;
    bm_img_border border;
    uint32_t row_start;
    uint32_t row_end;
    uint32_t parts;
} sobel_ctx;

static inline float load_sobel_elem(const void *src, bm_img_dtype dt,
                                    uint32_t src_st, int32_t w, int32_t h,
                                    uint32_t ch, int32_t x, int32_t y,
                                    uint32_t c, bm_img_border border)
{
    if (x < 0 || x >= w || y < 0 || y >= h) {
        if (border == BM_IMG_BORDER_ZERO) {
            return 0.0f;
        }
        x = clamp_i32(x, 0, w - 1);
        y = clamp_i32(y, 0, h - 1);
    }
    size_t idx = (size_t)y * src_st + (size_t)x * ch + c;
    return (dt == BM_IMG_F32) ? ((const float *)src)[idx]
                              : (float)((const uint8_t *)src)[idx];
}

static void sobel_worker(void *vctx, uint32_t part)
{
    const sobel_ctx *ctx = (const sobel_ctx *)vctx;
    const uint32_t total_rows = ctx->row_end - ctx->row_start;
    const uint32_t y_lo = ctx->row_start + (uint32_t)(((uint64_t)part * total_rows) / ctx->parts);
    const uint32_t y_hi = ctx->row_start + (uint32_t)(((uint64_t)(part + 1u) * total_rows) / ctx->parts);
    if (y_lo >= y_hi) {
        return;
    }

    const uint32_t w = ctx->src_desc.width;
    const uint32_t h = ctx->src_desc.height;
    const uint32_t ch = ctx->src_desc.channels;
    const bm_img_dtype dt = ctx->src_desc.dtype;
    const uint32_t src_st = img_eff_stride(&ctx->src_desc);
    const uint32_t dst_st = img_eff_stride(&ctx->dst_desc);
    const bm_img_border border = ctx->border;
    const float32x4_t two = vdupq_n_f32(2.0f);

    for (uint32_t y = y_lo; y < y_hi; y++) {
        const int y_int = (y > 0u && y + 1u < h);
        const uint32_t y0 = (y > 0u) ? (y - 1u) : 0u;
        const uint32_t y2 = (y + 1u < h) ? (y + 1u) : (h - 1u);
        const int fast_y = y_int || (border == BM_IMG_BORDER_CLAMP);

        // Left border pixel x = 0
        for (uint32_t c = 0u; c < ch; c++) {
            float p00 = load_sobel_elem(ctx->src, dt, src_st, (int32_t)w, (int32_t)h, ch, -1, (int32_t)y - 1, c, border);
            float p01 = load_sobel_elem(ctx->src, dt, src_st, (int32_t)w, (int32_t)h, ch, 0, (int32_t)y - 1, c, border);
            float p02 = load_sobel_elem(ctx->src, dt, src_st, (int32_t)w, (int32_t)h, ch, 1, (int32_t)y - 1, c, border);
            float p10 = load_sobel_elem(ctx->src, dt, src_st, (int32_t)w, (int32_t)h, ch, -1, (int32_t)y, c, border);
            float p12 = load_sobel_elem(ctx->src, dt, src_st, (int32_t)w, (int32_t)h, ch, 1, (int32_t)y, c, border);
            float p20 = load_sobel_elem(ctx->src, dt, src_st, (int32_t)w, (int32_t)h, ch, -1, (int32_t)y + 1, c, border);
            float p21 = load_sobel_elem(ctx->src, dt, src_st, (int32_t)w, (int32_t)h, ch, 0, (int32_t)y + 1, c, border);
            float p22 = load_sobel_elem(ctx->src, dt, src_st, (int32_t)w, (int32_t)h, ch, 1, (int32_t)y + 1, c, border);
            float gx = (p02 - p00) + 2.0f * (p12 - p10) + (p22 - p20);
            float gy = (p20 - p00) + 2.0f * (p21 - p01) + (p22 - p02);
            float mag = sqrtf(fmaf(gx, gx, gy * gy));
            size_t di = (size_t)y * dst_st + c;
            if (dt == BM_IMG_F32) {
                ((float *)ctx->dst)[di] = mag;
            } else {
                ((uint8_t *)ctx->dst)[di] = quantize_u8_scalar(mag);
            }
        }
        if (w == 1u) {
            continue;
        }

        // Interior pixels x in [1, w - 1)
        if (fast_y && w > 2u) {
            uint32_t e_lo = ch;
            uint32_t e_hi = (w - 1u) * ch;
            if (dt == BM_IMG_F32) {
                const float *r0 = (const float *)ctx->src + (size_t)y0 * src_st;
                const float *r1 = (const float *)ctx->src + (size_t)y * src_st;
                const float *r2 = (const float *)ctx->src + (size_t)y2 * src_st;
                float *dr = (float *)ctx->dst + (size_t)y * dst_st;
                uint32_t i = e_lo;
                for (; i + 4u <= e_hi; i += 4u) {
                    float32x4_t p00 = vld1q_f32(r0 + i - ch);
                    float32x4_t p01 = vld1q_f32(r0 + i);
                    float32x4_t p02 = vld1q_f32(r0 + i + ch);
                    float32x4_t p10 = vld1q_f32(r1 + i - ch);
                    float32x4_t p12 = vld1q_f32(r1 + i + ch);
                    float32x4_t p20 = vld1q_f32(r2 + i - ch);
                    float32x4_t p21 = vld1q_f32(r2 + i);
                    float32x4_t p22 = vld1q_f32(r2 + i + ch);
                    float32x4_t gx = vaddq_f32(
                        vfmaq_f32(vsubq_f32(p02, p00), two, vsubq_f32(p12, p10)),
                        vsubq_f32(p22, p20));
                    float32x4_t gy = vaddq_f32(
                        vfmaq_f32(vsubq_f32(p20, p00), two, vsubq_f32(p21, p01)),
                        vsubq_f32(p22, p02));
                    vst1q_f32(dr + i,
                              vsqrtq_f32(vfmaq_f32(vmulq_f32(gx, gx), gy, gy)));
                }
                for (; i < e_hi; i++) {
                    float gx = (r0[i + ch] - r0[i - ch]) +
                               2.0f * (r1[i + ch] - r1[i - ch]) +
                               (r2[i + ch] - r2[i - ch]);
                    float gy = (r2[i - ch] - r0[i - ch]) +
                               2.0f * (r2[i] - r0[i]) +
                               (r2[i + ch] - r0[i + ch]);
                    dr[i] = sqrtf(fmaf(gx, gx, gy * gy));
                }
            } else {
                const uint8_t *r0 =
                    (const uint8_t *)ctx->src + (size_t)y0 * src_st;
                const uint8_t *r1 =
                    (const uint8_t *)ctx->src + (size_t)y * src_st;
                const uint8_t *r2 =
                    (const uint8_t *)ctx->src + (size_t)y2 * src_st;
                uint8_t *dr = (uint8_t *)ctx->dst + (size_t)y * dst_st;
                uint32_t i = e_lo;
                for (; i + 8u <= e_hi; i += 8u) {
                    int16x8_t q00 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r0 + i - ch)));
                    int16x8_t q01 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r0 + i)));
                    int16x8_t q02 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r0 + i + ch)));
                    int16x8_t q10 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r1 + i - ch)));
                    int16x8_t q12 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r1 + i + ch)));
                    int16x8_t q20 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r2 + i - ch)));
                    int16x8_t q21 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r2 + i)));
                    int16x8_t q22 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r2 + i + ch)));

                    int16x8_t d1 = vsubq_s16(q12, q10);
                    int16x8_t gx_s = vaddq_s16(
                        vaddq_s16(vsubq_s16(q02, q00), vaddq_s16(d1, d1)),
                        vsubq_s16(q22, q20));
                    int16x8_t d2 = vsubq_s16(q21, q01);
                    int16x8_t gy_s = vaddq_s16(
                        vaddq_s16(vsubq_s16(q20, q00), vaddq_s16(d2, d2)),
                        vsubq_s16(q22, q02));

                    float32x4_t gx0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(gx_s)));
                    float32x4_t gx1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(gx_s)));
                    float32x4_t gy0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(gy_s)));
                    float32x4_t gy1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(gy_s)));
                    float32x4_t m0 = vsqrtq_f32(vfmaq_f32(vmulq_f32(gx0, gx0), gy0, gy0));
                    float32x4_t m1 = vsqrtq_f32(vfmaq_f32(vmulq_f32(gx1, gx1), gy1, gy1));
                    vst1_u8(dr + i, quantize_u8_x8(m0, m1));
                }
                for (; i < e_hi; i++) {
                    float gx = ((float)r0[i + ch] - (float)r0[i - ch]) +
                               2.0f * ((float)r1[i + ch] - (float)r1[i - ch]) +
                               ((float)r2[i + ch] - (float)r2[i - ch]);
                    float gy = ((float)r2[i - ch] - (float)r0[i - ch]) +
                               2.0f * ((float)r2[i] - (float)r0[i]) +
                               ((float)r2[i + ch] - (float)r0[i + ch]);
                    dr[i] = quantize_u8_scalar(sqrtf(fmaf(gx, gx, gy * gy)));
                }
            }
        } else if (w > 2u) {
            for (uint32_t x = 1u; x + 1u < w; x++) {
                for (uint32_t c = 0u; c < ch; c++) {
                    float p00 = load_sobel_elem(ctx->src, dt, src_st, (int32_t)w, (int32_t)h, ch, (int32_t)x - 1, (int32_t)y - 1, c, border);
                    float p01 = load_sobel_elem(ctx->src, dt, src_st, (int32_t)w, (int32_t)h, ch, (int32_t)x, (int32_t)y - 1, c, border);
                    float p02 = load_sobel_elem(ctx->src, dt, src_st, (int32_t)w, (int32_t)h, ch, (int32_t)x + 1, (int32_t)y - 1, c, border);
                    float p10 = load_sobel_elem(ctx->src, dt, src_st, (int32_t)w, (int32_t)h, ch, (int32_t)x - 1, (int32_t)y, c, border);
                    float p12 = load_sobel_elem(ctx->src, dt, src_st, (int32_t)w, (int32_t)h, ch, (int32_t)x + 1, (int32_t)y, c, border);
                    float p20 = load_sobel_elem(ctx->src, dt, src_st, (int32_t)w, (int32_t)h, ch, (int32_t)x - 1, (int32_t)y + 1, c, border);
                    float p21 = load_sobel_elem(ctx->src, dt, src_st, (int32_t)w, (int32_t)h, ch, (int32_t)x, (int32_t)y + 1, c, border);
                    float p22 = load_sobel_elem(ctx->src, dt, src_st, (int32_t)w, (int32_t)h, ch, (int32_t)x + 1, (int32_t)y + 1, c, border);
                    float gx = (p02 - p00) + 2.0f * (p12 - p10) + (p22 - p20);
                    float gy = (p20 - p00) + 2.0f * (p21 - p01) + (p22 - p02);
                    float mag = sqrtf(fmaf(gx, gx, gy * gy));
                    size_t di = (size_t)y * dst_st + (size_t)x * ch + c;
                    if (dt == BM_IMG_F32) {
                        ((float *)ctx->dst)[di] = mag;
                    } else {
                        ((uint8_t *)ctx->dst)[di] = quantize_u8_scalar(mag);
                    }
                }
            }
        }

        // Right border pixel x = w - 1
        {
            uint32_t x = w - 1u;
            for (uint32_t c = 0u; c < ch; c++) {
                float p00 = load_sobel_elem(ctx->src, dt, src_st, (int32_t)w, (int32_t)h, ch, (int32_t)x - 1, (int32_t)y - 1, c, border);
                float p01 = load_sobel_elem(ctx->src, dt, src_st, (int32_t)w, (int32_t)h, ch, (int32_t)x, (int32_t)y - 1, c, border);
                float p02 = load_sobel_elem(ctx->src, dt, src_st, (int32_t)w, (int32_t)h, ch, (int32_t)x + 1, (int32_t)y - 1, c, border);
                float p10 = load_sobel_elem(ctx->src, dt, src_st, (int32_t)w, (int32_t)h, ch, (int32_t)x - 1, (int32_t)y, c, border);
                float p12 = load_sobel_elem(ctx->src, dt, src_st, (int32_t)w, (int32_t)h, ch, (int32_t)x + 1, (int32_t)y, c, border);
                float p20 = load_sobel_elem(ctx->src, dt, src_st, (int32_t)w, (int32_t)h, ch, (int32_t)x - 1, (int32_t)y + 1, c, border);
                float p21 = load_sobel_elem(ctx->src, dt, src_st, (int32_t)w, (int32_t)h, ch, (int32_t)x, (int32_t)y + 1, c, border);
                float p22 = load_sobel_elem(ctx->src, dt, src_st, (int32_t)w, (int32_t)h, ch, (int32_t)x + 1, (int32_t)y + 1, c, border);
                float gx = (p02 - p00) + 2.0f * (p12 - p10) + (p22 - p20);
                float gy = (p20 - p00) + 2.0f * (p21 - p01) + (p22 - p02);
                float mag = sqrtf(fmaf(gx, gx, gy * gy));
                size_t di = (size_t)y * dst_st + (size_t)x * ch + c;
                if (dt == BM_IMG_F32) {
                    ((float *)ctx->dst)[di] = mag;
                } else {
                    ((uint8_t *)ctx->dst)[di] = quantize_u8_scalar(mag);
                }
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_img_sobel_rows(const bm_img_desc *src_desc, const void *src,
                      const bm_img_desc *dst_desc, void *dst,
                      bm_img_border border, uint32_t threads,
                      uint32_t row_start, uint32_t row_end)
{
    if (row_start >= row_end || row_end > src_desc->height) {
        return BM_OK;
    }
    uint32_t rows = row_end - row_start;
    uint32_t nt = choose_img_threads(threads, rows, src_desc->width, 16384u);
    sobel_ctx ctx = {
        .src_desc = *src_desc,
        .dst_desc = *dst_desc,
        .src = src,
        .dst = dst,
        .border = border,
        .row_start = row_start,
        .row_end = row_end,
        .parts = nt,
    };
    if (nt == 1u) {
        sobel_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(sobel_worker, &ctx, nt);
    }
    return BM_OK;
}

bm_status bm_cpu_img_sobel(const bm_img_desc *src_desc, const void *src,
                           const bm_img_desc *dst_desc, void *dst,
                           bm_img_border border, uint32_t threads)
{
    bm_status st = check_same_shape_pair(src_desc, src, dst_desc, dst, threads);
    if (st != BM_OK) {
        return st;
    }
    if ((src_desc->dtype != BM_IMG_U8 && src_desc->dtype != BM_IMG_F32) ||
        !valid_border(border)) {
        return BM_ERR_ARG;
    }
    return bm_cpu_img_sobel_rows(src_desc, src, dst_desc, dst, border, threads,
                                 0u, src_desc->height);
}

// ---------------------------------------------------------------------------
// 5. 256-Bin Per-Channel Histogram & Fused Equalization (10-Core Parallel)
// ---------------------------------------------------------------------------

typedef struct hist_ctx {
    bm_img_desc src_desc;
    const uint8_t *src;
    uint32_t row_start;
    uint32_t row_end;
    uint32_t parts;
    uint32_t *locals; // [parts][4 * channels * 256]
} hist_ctx;

static void hist_worker(void *vctx, uint32_t part)
{
    const hist_ctx *ctx = (const hist_ctx *)vctx;
    const uint32_t total_rows = ctx->row_end - ctx->row_start;
    const uint32_t y_lo = ctx->row_start + (uint32_t)(((uint64_t)part * total_rows) / ctx->parts);
    const uint32_t y_hi = ctx->row_start + (uint32_t)(((uint64_t)(part + 1u) * total_rows) / ctx->parts);
    const uint32_t ch = ctx->src_desc.channels;
    const size_t bins = (size_t)ch * 256u;
    uint32_t *h0 = ctx->locals + (size_t)part * (4u * bins);
    uint32_t *h1 = h0 + bins;
    uint32_t *h2 = h0 + 2u * bins;
    uint32_t *h3 = h0 + 3u * bins;
    memset(h0, 0, 4u * bins * sizeof(uint32_t));
    if (y_lo >= y_hi) {
        return;
    }

    const uint32_t w = ctx->src_desc.width;
    const uint32_t st = img_eff_stride(&ctx->src_desc);
    const uint8_t *sbase = ctx->src;

    if (ch == 4u) {
        if (st == w * 4u) {
            const uint8_t *p = sbase + (size_t)y_lo * st;
            const size_t npix = (size_t)(y_hi - y_lo) * w;
            size_t i = 0u;
            for (; i + 4u <= npix; i += 4u, p += 16) {
                uint64_t q0, q1;
                memcpy(&q0, p, sizeof q0);
                memcpy(&q1, p + 8, sizeof q1);
                h0[q0 & 255u]++;
                h0[256u + ((q0 >> 8) & 255u)]++;
                h0[512u + ((q0 >> 16) & 255u)]++;
                h0[768u + ((q0 >> 24) & 255u)]++;
                h1[(q0 >> 32) & 255u]++;
                h1[256u + ((q0 >> 40) & 255u)]++;
                h1[512u + ((q0 >> 48) & 255u)]++;
                h1[768u + (q0 >> 56)]++;
                h2[q1 & 255u]++;
                h2[256u + ((q1 >> 8) & 255u)]++;
                h2[512u + ((q1 >> 16) & 255u)]++;
                h2[768u + ((q1 >> 24) & 255u)]++;
                h3[(q1 >> 32) & 255u]++;
                h3[256u + ((q1 >> 40) & 255u)]++;
                h3[512u + ((q1 >> 48) & 255u)]++;
                h3[768u + (q1 >> 56)]++;
            }
            for (; i < npix; i++, p += 4) {
                h0[p[0]]++;
                h0[256u + p[1]]++;
                h0[512u + p[2]]++;
                h0[768u + p[3]]++;
            }
        } else {
            for (uint32_t y = y_lo; y < y_hi; y++) {
                const uint8_t *p = sbase + (size_t)y * st;
                uint32_t x = 0u;
                for (; x + 4u <= w; x += 4u, p += 16) {
                    uint64_t q0, q1;
                    memcpy(&q0, p, sizeof q0);
                    memcpy(&q1, p + 8, sizeof q1);
                    h0[q0 & 255u]++;
                    h0[256u + ((q0 >> 8) & 255u)]++;
                    h0[512u + ((q0 >> 16) & 255u)]++;
                    h0[768u + ((q0 >> 24) & 255u)]++;
                    h1[(q0 >> 32) & 255u]++;
                    h1[256u + ((q0 >> 40) & 255u)]++;
                    h1[512u + ((q0 >> 48) & 255u)]++;
                    h1[768u + (q0 >> 56)]++;
                    h2[q1 & 255u]++;
                    h2[256u + ((q1 >> 8) & 255u)]++;
                    h2[512u + ((q1 >> 16) & 255u)]++;
                    h2[768u + ((q1 >> 24) & 255u)]++;
                    h3[(q1 >> 32) & 255u]++;
                    h3[256u + ((q1 >> 40) & 255u)]++;
                    h3[512u + ((q1 >> 48) & 255u)]++;
                    h3[768u + (q1 >> 56)]++;
                }
                for (; x < w; x++, p += 4) {
                    h0[p[0]]++;
                    h0[256u + p[1]]++;
                    h0[512u + p[2]]++;
                    h0[768u + p[3]]++;
                }
            }
        }
    } else {
        if (st == w) {
            const uint8_t *p = sbase + (size_t)y_lo * st;
            const size_t n = (size_t)(y_hi - y_lo) * w;
            size_t i = 0u;
            for (; i + 8u <= n; i += 8u, p += 8) {
                uint64_t q;
                memcpy(&q, p, sizeof q);
                h0[q & 255u]++;
                h1[(q >> 8) & 255u]++;
                h2[(q >> 16) & 255u]++;
                h3[(q >> 24) & 255u]++;
                h0[(q >> 32) & 255u]++;
                h1[(q >> 40) & 255u]++;
                h2[(q >> 48) & 255u]++;
                h3[q >> 56]++;
            }
            for (; i < n; i++, p++) {
                h0[*p]++;
            }
        } else {
            for (uint32_t y = y_lo; y < y_hi; y++) {
                const uint8_t *p = sbase + (size_t)y * st;
                uint32_t x = 0u;
                for (; x + 8u <= w; x += 8u, p += 8) {
                    uint64_t q;
                    memcpy(&q, p, sizeof q);
                    h0[q & 255u]++;
                    h1[(q >> 8) & 255u]++;
                    h2[(q >> 16) & 255u]++;
                    h3[(q >> 24) & 255u]++;
                    h0[(q >> 32) & 255u]++;
                    h1[(q >> 40) & 255u]++;
                    h2[(q >> 48) & 255u]++;
                    h3[q >> 56]++;
                }
                for (; x < w; x++, p++) {
                    h0[*p]++;
                }
            }
        }
    }

    for (size_t b = 0u; b < bins; b++) {
        h0[b] += h1[b] + h2[b] + h3[b];
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_img_histogram_rows(const bm_img_desc *src_desc, const void *src,
                          uint32_t *hist_out, uint32_t threads,
                          uint32_t row_start, uint32_t row_end)
{
    const size_t bins = (size_t)src_desc->channels * 256u;
    if (row_start >= row_end || row_end > src_desc->height) {
        memset(hist_out, 0, bins * sizeof(uint32_t));
        return BM_OK;
    }
    uint32_t rows = row_end - row_start;
    uint32_t nt = choose_img_threads(threads, rows, src_desc->width, 16384u);
    int scratch_slot = -1;
    uint32_t *locals = (uint32_t *)cpu_scratch_borrow(
        (size_t)nt * 4u * bins * sizeof(uint32_t), &scratch_slot);
    if (locals == NULL) {
        return BM_ERR_MEMORY;
    }
    hist_ctx ctx = {
        .src_desc = *src_desc,
        .src = (const uint8_t *)src,
        .row_start = row_start,
        .row_end = row_end,
        .parts = nt,
        .locals = locals,
    };
    if (nt == 1u) {
        hist_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(hist_worker, &ctx, nt);
    }
    memcpy(hist_out, locals, bins * sizeof(uint32_t));
    for (uint32_t t = 1u; t < nt; t++) {
        const uint32_t *lt = locals + (size_t)t * (4u * bins);
        for (size_t b = 0u; b < bins; b++) {
            hist_out[b] += lt[b];
        }
    }
    cpu_scratch_release(scratch_slot, locals);
    return BM_OK;
}

bm_status bm_cpu_img_histogram(const bm_img_desc *src_desc, const void *src,
                               uint32_t *hist_out, uint32_t threads)
{
    if (src == NULL || hist_out == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_SME_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    bm_status st = bm_img_desc_check(src_desc);
    if (st != BM_OK) {
        return st;
    }
    if (src_desc->dtype != BM_IMG_U8) {
        return BM_ERR_ARG;
    }
    size_t hist_bytes = (size_t)src_desc->channels * 256u * sizeof(uint32_t);
    if (img_ranges_overlap(src, img_total_bytes(src_desc), hist_out,
                           hist_bytes)) {
        return BM_ERR_ARG;
    }
    return bm_cpu_img_histogram_rows(src_desc, src, hist_out, threads, 0u,
                                     src_desc->height);
}

typedef struct eq_ctx {
    bm_img_desc src_desc;
    bm_img_desc dst_desc;
    const uint8_t *src;
    uint8_t *dst;
    uint8_t lut[4][256];
    uint32_t row_start;
    uint32_t row_end;
    uint32_t parts;
} eq_ctx;

static void eq_worker(void *vctx, uint32_t part)
{
    const eq_ctx *ctx = (const eq_ctx *)vctx;
    const uint32_t total_rows = ctx->row_end - ctx->row_start;
    const uint32_t y_lo = ctx->row_start + (uint32_t)(((uint64_t)part * total_rows) / ctx->parts);
    const uint32_t y_hi = ctx->row_start + (uint32_t)(((uint64_t)(part + 1u) * total_rows) / ctx->parts);
    if (y_lo >= y_hi) {
        return;
    }

    const uint32_t w = ctx->src_desc.width;
    const uint32_t ch = ctx->src_desc.channels;
    const uint32_t src_st = img_eff_stride(&ctx->src_desc);
    const uint32_t dst_st = img_eff_stride(&ctx->dst_desc);
    const uint8_t *l0 = ctx->lut[0];
    const uint8_t *l1 = ctx->lut[1];
    const uint8_t *l2 = ctx->lut[2];

    if (ch == 4u) {
        for (uint32_t y = y_lo; y < y_hi; y++) {
            const uint8_t *sp = ctx->src + (size_t)y * src_st;
            uint8_t *dp = ctx->dst + (size_t)y * dst_st;
            uint32_t x = 0u;
            for (; x + 4u <= w; x += 4u, sp += 16, dp += 16) {
                dp[0] = l0[sp[0]]; dp[1] = l1[sp[1]]; dp[2] = l2[sp[2]]; dp[3] = sp[3];
                dp[4] = l0[sp[4]]; dp[5] = l1[sp[5]]; dp[6] = l2[sp[6]]; dp[7] = sp[7];
                dp[8] = l0[sp[8]]; dp[9] = l1[sp[9]]; dp[10] = l2[sp[10]]; dp[11] = sp[11];
                dp[12] = l0[sp[12]]; dp[13] = l1[sp[13]]; dp[14] = l2[sp[14]]; dp[15] = sp[15];
            }
            for (; x < w; x++, sp += 4, dp += 4) {
                dp[0] = l0[sp[0]];
                dp[1] = l1[sp[1]];
                dp[2] = l2[sp[2]];
                dp[3] = sp[3];
            }
        }
    } else {
        for (uint32_t y = y_lo; y < y_hi; y++) {
            const uint8_t *sp = ctx->src + (size_t)y * src_st;
            uint8_t *dp = ctx->dst + (size_t)y * dst_st;
            uint32_t x = 0u;
            for (; x + 8u <= w; x += 8u) {
                dp[x + 0u] = l0[sp[x + 0u]];
                dp[x + 1u] = l0[sp[x + 1u]];
                dp[x + 2u] = l0[sp[x + 2u]];
                dp[x + 3u] = l0[sp[x + 3u]];
                dp[x + 4u] = l0[sp[x + 4u]];
                dp[x + 5u] = l0[sp[x + 5u]];
                dp[x + 6u] = l0[sp[x + 6u]];
                dp[x + 7u] = l0[sp[x + 7u]];
            }
            for (; x < w; x++) {
                dp[x] = l0[sp[x]];
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_img_equalize_lut_rows(const bm_img_desc *src_desc, const void *src,
                             const bm_img_desc *dst_desc, void *dst,
                             const uint8_t lut[4][256], uint32_t threads,
                             uint32_t row_start, uint32_t row_end)
{
    if (row_start >= row_end || row_end > src_desc->height) {
        return BM_OK;
    }
    uint32_t rows = row_end - row_start;
    uint32_t nt = choose_img_threads(threads, rows, src_desc->width, 16384u);
    eq_ctx ctx = {
        .src_desc = *src_desc,
        .dst_desc = *dst_desc,
        .src = (const uint8_t *)src,
        .dst = (uint8_t *)dst,
        .row_start = row_start,
        .row_end = row_end,
        .parts = nt,
    };
    memcpy(ctx.lut, lut, sizeof ctx.lut);
    if (nt == 1u) {
        eq_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(eq_worker, &ctx, nt);
    }
    return BM_OK;
}

bm_status bm_cpu_img_equalize(const bm_img_desc *src_desc, const void *src,
                              const bm_img_desc *dst_desc, void *dst,
                              uint32_t threads)
{
    bm_status st = check_same_shape_pair(src_desc, src, dst_desc, dst, threads);
    if (st != BM_OK) {
        return st;
    }
    if (src_desc->dtype != BM_IMG_U8) {
        return BM_ERR_ARG;
    }
    uint32_t hist[4u * 256u];
    st = bm_cpu_img_histogram_rows(src_desc, src, hist, threads, 0u,
                                   src_desc->height);
    if (st != BM_OK) {
        return st;
    }
    uint8_t lut[4][256];
    uint64_t total_px = (uint64_t)src_desc->width * (uint64_t)src_desc->height;
    bm_img_build_equalize_lut(src_desc->channels, total_px, hist, lut);
    return bm_cpu_img_equalize_lut_rows(src_desc, src, dst_desc, dst, lut,
                                        threads, 0u, src_desc->height);
}
