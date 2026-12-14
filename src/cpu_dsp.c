// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/dsp.h>
#include <baremetal/fft.h>
#include <baremetal/sme.h>

#include "linalg_pool.h"

#define BM_DSP_PI 3.14159265358979323846264338327950288
#define BM_DSP_MAX_BYTES ((size_t)4u << 30)
#define BM_DSP_FIR_DIRECT_MAX_K 64u
#define BM_DSP_XCORR_DIRECT_MAX_LAG 128u
#define BM_DSP_BIQUAD_COND_LIMIT 1000.0
#define BM_DSP_STFT_BATCH_CHUNK 64u
#define BM_DSP_LOGMEL_MACRO_FRAMES 4096u

static pthread_once_t g_dsp_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_dsp_pcores = 1u;

static void detect_dsp_pcores(void)
{
    uint32_t c = 0u;
    size_t sz = sizeof c;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &c, &sz, NULL, 0) != 0 ||
        c == 0u) {
        c = 1u;
    }
    if (c > BM_SME_MAX_THREADS) {
        c = BM_SME_MAX_THREADS;
    }
    g_dsp_pcores = c;
}

static uint32_t dsp_pcores(void)
{
    pthread_once(&g_dsp_pcores_once, detect_dsp_pcores);
    return g_dsp_pcores;
}

static bm_status resolve_threads(uint32_t req, uint32_t *out)
{
    if (req > BM_SME_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    *out = (req == 0u) ? dsp_pcores() : req;
    return BM_OK;
}

static int is_pow2_u32(uint32_t v)
{
    return v != 0u && (v & (v - 1u)) == 0u;
}

static uint32_t next_pow2_u32(uint32_t v)
{
    if (v <= 1u) {
        return 1u;
    }
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

static int mul_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static size_t dsp_elem_bytes(bm_dsp_dtype dt)
{
    return dt == BM_DSP_F16 ? sizeof(uint16_t) : sizeof(float);
}

static int ptrs_overlap(const void *a, size_t a_len, const void *b,
                        size_t b_len)
{
    if (a == NULL || b == NULL || a_len == 0u || b_len == 0u) {
        return 0;
    }
    uintptr_t aa = (uintptr_t)a;
    uintptr_t bb = (uintptr_t)b;
    if (aa < bb) {
        return (bb - aa) < a_len;
    }
    return (aa - bb) < b_len;
}

static inline float f16_to_f32(uint16_t bits)
{
    __fp16 h;
    memcpy(&h, &bits, sizeof h);
    return (float)h;
}

static inline uint16_t f32_to_f16(float v)
{
    __fp16 h = (__fp16)v;
    uint16_t bits = 0u;
    memcpy(&bits, &h, sizeof bits);
    return bits;
}

static inline float load_dsp_f32(const void *p, size_t idx, bm_dsp_dtype dt)
{
    if (dt == BM_DSP_F16) {
        return f16_to_f32(((const uint16_t *)p)[idx]);
    }
    return ((const float *)p)[idx];
}

static inline void store_dsp_f32(void *p, size_t idx, float v, bm_dsp_dtype dt)
{
    if (dt == BM_DSP_F16) {
        ((uint16_t *)p)[idx] = f32_to_f16(v);
    } else {
        ((float *)p)[idx] = v;
    }
}

static void convert_f16_to_f32(const uint16_t *src, float *dst, size_t n)
{
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        float16x8_t hv = vld1q_f16((const __fp16 *)(src + i));
        vst1q_f32(dst + i, vcvt_f32_f16(vget_low_f16(hv)));
        vst1q_f32(dst + i + 4u, vcvt_f32_f16(vget_high_f16(hv)));
    }
    for (; i < n; i++) {
        dst[i] = f16_to_f32(src[i]);
    }
}

static void convert_f32_to_f16(const float *src, uint16_t *dst, size_t n)
{
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i));
        float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + i + 4u));
        vst1q_f16((__fp16 *)(dst + i), vcombine_f16(lo, hi));
    }
    for (; i < n; i++) {
        dst[i] = f32_to_f16(src[i]);
    }
}

static inline void tr4x4_f32(float32x4_t *r0, float32x4_t *r1, float32x4_t *r2,
                             float32x4_t *r3)
{
    float32x4_t t0 = vtrn1q_f32(*r0, *r1);
    float32x4_t t1 = vtrn2q_f32(*r0, *r1);
    float32x4_t t2 = vtrn1q_f32(*r2, *r3);
    float32x4_t t3 = vtrn2q_f32(*r2, *r3);
    *r0 = vreinterpretq_f32_f64(
        vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    *r2 = vreinterpretq_f32_f64(
        vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    *r1 = vreinterpretq_f32_f64(
        vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
    *r3 = vreinterpretq_f32_f64(
        vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
}

// Vectorized <= 1 ULP natural log for normal positive float32x4_t inputs
// (clamped to eps > 0; subnormals handled cleanly via scalar logf fallback).
static inline float32x4_t neon_log_pos_f32(float32x4_t x)
{
    uint32x4_t xi = vreinterpretq_u32_f32(x);
    uint32x4_t sub = vcltq_u32(xi, vdupq_n_u32(0x00800000u));
    uint32x4_t inf = vcgeq_u32(xi, vdupq_n_u32(0x7f800000u));
    uint32x4_t spec = vorrq_u32(sub, inf);
    if (vmaxvq_u32(spec) != 0u) {
        float tmp[4];
        vst1q_f32(tmp, x);
        for (int i = 0; i < 4; i++) {
            tmp[i] = logf(tmp[i]);
        }
        return vld1q_f32(tmp);
    }
    const uint32x4_t c_half_sqrt2 = vdupq_n_u32(0x3f3504f3u);
    const uint32x4_t c_mant_mask = vdupq_n_u32(0x007fffffu);
    uint32x4_t tmp = vsubq_u32(xi, c_half_sqrt2);
    int32x4_t e = vshrq_n_s32(vreinterpretq_s32_u32(tmp), 23);
    float32x4_t m = vreinterpretq_f32_u32(
        vaddq_u32(vandq_u32(tmp, c_mant_mask), c_half_sqrt2));
    float32x4_t r = vsubq_f32(m, vdupq_n_f32(1.0f));
    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t r4 = vmulq_f32(r2, r2);
    float32x4_t r8 = vmulq_f32(r4, r4);
    float32x4_t p0 =
        vfmaq_f32(vdupq_n_f32(-0x1.fffffep-2f), vdupq_n_f32(0x1.555548p-2f), r);
    float32x4_t p1 =
        vfmaq_f32(vdupq_n_f32(-0x1.0001f8p-2f), vdupq_n_f32(0x1.99a7b6p-3f), r);
    float32x4_t p2 =
        vfmaq_f32(vdupq_n_f32(-0x1.548f8cp-3f), vdupq_n_f32(0x1.22463ep-3f), r);
    float32x4_t p3 =
        vfmaq_f32(vdupq_n_f32(-0x1.0bb94cp-3f), vdupq_n_f32(0x1.088b42p-3f), r);
    float32x4_t poly = vmulq_f32(
        r2, vfmaq_f32(vfmaq_f32(vfmaq_f32(p0, r2, p1), r4,
                                vfmaq_f32(p2, r2, p3)),
                      r8, vdupq_n_f32(-0x1.4a4e3cp-4f)));
    float32x4_t ef = vcvtq_f32_s32(e);
    float32x4_t lo =
        vfmaq_f32(poly, ef, vdupq_n_f32(1.428606765330187045e-6f));
    float32x4_t a = vmulq_f32(ef, vdupq_n_f32(0.693145751953125f));
    float32x4_t s = vaddq_f32(a, r);
    float32x4_t v = vsubq_f32(s, a);
    float32x4_t err = vaddq_f32(vsubq_f32(a, vsubq_f32(s, v)), vsubq_f32(r, v));
    return vaddq_f32(s, vaddq_f32(err, lo));
}

// Double-float log10(x) = ln(x) * log10(e) accurate to <= 1 ULP.
static inline float32x4_t neon_log10_pos_f32(float32x4_t x)
{
    uint32x4_t xi = vreinterpretq_u32_f32(x);
    uint32x4_t sub = vcltq_u32(xi, vdupq_n_u32(0x00800000u));
    uint32x4_t inf = vcgeq_u32(xi, vdupq_n_u32(0x7f800000u));
    if (vmaxvq_u32(vorrq_u32(sub, inf)) != 0u) {
        float tmp[4];
        vst1q_f32(tmp, x);
        for (int i = 0; i < 4; i++) {
            tmp[i] = log10f(tmp[i]);
        }
        return vld1q_f32(tmp);
    }
    const uint32x4_t c_half_sqrt2 = vdupq_n_u32(0x3f3504f3u);
    const uint32x4_t c_mant_mask = vdupq_n_u32(0x007fffffu);
    uint32x4_t tmp = vsubq_u32(xi, c_half_sqrt2);
    int32x4_t e = vshrq_n_s32(vreinterpretq_s32_u32(tmp), 23);
    float32x4_t m = vreinterpretq_f32_u32(
        vaddq_u32(vandq_u32(tmp, c_mant_mask), c_half_sqrt2));
    float32x4_t r = vsubq_f32(m, vdupq_n_f32(1.0f));
    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t r4 = vmulq_f32(r2, r2);
    float32x4_t r8 = vmulq_f32(r4, r4);
    float32x4_t p0 =
        vfmaq_f32(vdupq_n_f32(-0x1.fffffep-2f), vdupq_n_f32(0x1.555548p-2f), r);
    float32x4_t p1 =
        vfmaq_f32(vdupq_n_f32(-0x1.0001f8p-2f), vdupq_n_f32(0x1.99a7b6p-3f), r);
    float32x4_t p2 =
        vfmaq_f32(vdupq_n_f32(-0x1.548f8cp-3f), vdupq_n_f32(0x1.22463ep-3f), r);
    float32x4_t p3 =
        vfmaq_f32(vdupq_n_f32(-0x1.0bb94cp-3f), vdupq_n_f32(0x1.088b42p-3f), r);
    float32x4_t poly = vmulq_f32(
        r2, vfmaq_f32(vfmaq_f32(vfmaq_f32(p0, r2, p1), r4,
                                vfmaq_f32(p2, r2, p3)),
                      r8, vdupq_n_f32(-0x1.4a4e3cp-4f)));
    float32x4_t ef = vcvtq_f32_s32(e);
    float32x4_t lo =
        vfmaq_f32(poly, ef, vdupq_n_f32(1.428606765330187045e-6f));
    float32x4_t a = vmulq_f32(ef, vdupq_n_f32(0.693145751953125f));
    float32x4_t s = vaddq_f32(a, r);
    float32x4_t v = vsubq_f32(s, a);
    float32x4_t ln_lo =
        vaddq_f32(vaddq_f32(vsubq_f32(a, vsubq_f32(s, v)), vsubq_f32(r, v)), lo);
    // Double-float multiply (s + ln_lo) * (inv_ln10_hi + inv_ln10_lo)
    const float32x4_t k_hi = vdupq_n_f32(0x1.bcb7b2p-2f);
    const float32x4_t k_lo = vdupq_n_f32(-0x1.5b235ep-27f);
    float32x4_t prod_hi = vmulq_f32(s, k_hi);
    float32x4_t prod_err = vfmaq_f32(vnegq_f32(prod_hi), s, k_hi);
    float32x4_t prod_lo =
        vfmaq_f32(vfmaq_f32(prod_err, s, k_lo), ln_lo, k_hi);
    return vaddq_f32(prod_hi, prod_lo);
}

// ---------------------------------------------------------------------------
// Public Descriptor Validation & Derived Dimension Helpers
// ---------------------------------------------------------------------------

bm_status bm_dsp_fir_desc_check(const bm_dsp_fir_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->dtype != BM_DSP_F32 && desc->dtype != BM_DSP_F16) {
        return BM_ERR_ARG;
    }
    if (desc->mode != BM_DSP_CONV_CAUSAL && desc->mode != BM_DSP_CONV_VALID &&
        desc->mode != BM_DSP_CONV_SAME) {
        return BM_ERR_ARG;
    }
    if (desc->batch == 0u || desc->signal_len == 0u ||
        desc->filter_len == 0u || desc->filter_len > BM_DSP_FIR_MAX_TAPS) {
        return BM_ERR_ARG;
    }
    if ((desc->flags & ~BM_DSP_FIR_PER_BATCH_FILTER) != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->mode == BM_DSP_CONV_VALID &&
        desc->signal_len < desc->filter_len) {
        return BM_ERR_ARG;
    }
    const size_t eb = dsp_elem_bytes(desc->dtype);
    const uint32_t out_len = (desc->mode == BM_DSP_CONV_VALID)
                                 ? (desc->signal_len - desc->filter_len + 1u)
                                 : desc->signal_len;
    size_t bl = 0u, bo = 0u, xb = 0u, yb = 0u, hb = 0u;
    size_t h_batch =
        (desc->flags & BM_DSP_FIR_PER_BATCH_FILTER) ? desc->batch : 1u;
    if (mul_ovf(desc->batch, desc->signal_len, &bl) || mul_ovf(bl, eb, &xb) ||
        mul_ovf(desc->batch, out_len, &bo) || mul_ovf(bo, eb, &yb) ||
        mul_ovf(h_batch, desc->filter_len, &hb) || mul_ovf(hb, eb, &hb)) {
        return BM_ERR_ARG;
    }
    if (xb > BM_DSP_MAX_BYTES || yb > BM_DSP_MAX_BYTES ||
        hb > BM_DSP_MAX_BYTES) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

uint32_t bm_dsp_fir_out_len(const bm_dsp_fir_desc *desc)
{
    if (bm_dsp_fir_desc_check(desc) != BM_OK) {
        return 0u;
    }
    return (desc->mode == BM_DSP_CONV_VALID)
               ? (desc->signal_len - desc->filter_len + 1u)
               : desc->signal_len;
}

bm_status bm_dsp_biquad_desc_check(const bm_dsp_biquad_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->dtype != BM_DSP_F32 && desc->dtype != BM_DSP_F16) {
        return BM_ERR_ARG;
    }
    if (desc->batch == 0u || desc->signal_len == 0u || desc->sections == 0u ||
        desc->sections > BM_DSP_BIQUAD_MAX_SECTIONS) {
        return BM_ERR_ARG;
    }
    if ((desc->flags & ~BM_DSP_BIQUAD_PER_BATCH_COEFFS) != 0u) {
        return BM_ERR_ARG;
    }
    const size_t eb = dsp_elem_bytes(desc->dtype);
    size_t bl = 0u, xyb = 0u, cb = 0u, sb = 0u;
    size_t c_batch =
        (desc->flags & BM_DSP_BIQUAD_PER_BATCH_COEFFS) ? desc->batch : 1u;
    if (mul_ovf(desc->batch, desc->signal_len, &bl) ||
        mul_ovf(bl, eb, &xyb) || mul_ovf(c_batch, desc->sections, &cb) ||
        mul_ovf(cb, 5u * sizeof(float), &cb) ||
        mul_ovf(desc->batch, desc->sections, &sb) ||
        mul_ovf(sb, 2u * sizeof(float), &sb)) {
        return BM_ERR_ARG;
    }
    if (xyb > BM_DSP_MAX_BYTES || cb > BM_DSP_MAX_BYTES ||
        sb > BM_DSP_MAX_BYTES) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_dsp_stft_desc_check(const bm_dsp_stft_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->batch == 0u || desc->signal_len == 0u) {
        return BM_ERR_ARG;
    }
    if (!is_pow2_u32(desc->n_fft) || desc->n_fft < BM_DSP_STFT_MIN_FFT ||
        desc->n_fft > BM_DSP_STFT_MAX_FFT) {
        return BM_ERR_ARG;
    }
    if (desc->hop_len == 0u || desc->win_len == 0u ||
        desc->win_len > desc->n_fft) {
        return BM_ERR_ARG;
    }
    if (desc->window != BM_DSP_WIN_RECT && desc->window != BM_DSP_WIN_HANN &&
        desc->window != BM_DSP_WIN_HAMMING) {
        return BM_ERR_ARG;
    }
    if (desc->center_pad != BM_DSP_PAD_NONE &&
        desc->center_pad != BM_DSP_PAD_ZERO &&
        desc->center_pad != BM_DSP_PAD_REFLECT) {
        return BM_ERR_ARG;
    }
    if (desc->center_pad == BM_DSP_PAD_NONE &&
        desc->signal_len < desc->n_fft) {
        return BM_ERR_ARG;
    }
    uint64_t nf64 =
        (desc->center_pad == BM_DSP_PAD_NONE)
            ? (1ull + (uint64_t)(desc->signal_len - desc->n_fft) / desc->hop_len)
            : (1ull + (uint64_t)desc->signal_len / desc->hop_len);
    if (nf64 == 0ull || nf64 > UINT32_MAX) {
        return BM_ERR_ARG;
    }
    const size_t k_bins = (size_t)(desc->n_fft >> 1) + 1u;
    size_t xb = 0u, tf = 0u, sb = 0u;
    if (mul_ovf(desc->batch, desc->signal_len, &xb) ||
        mul_ovf(xb, sizeof(float), &xb) ||
        mul_ovf(desc->batch, (size_t)nf64, &tf) || mul_ovf(tf, k_bins, &sb) ||
        mul_ovf(sb, sizeof(bm_cfloat), &sb)) {
        return BM_ERR_ARG;
    }
    if (xb > BM_DSP_MAX_BYTES || sb > BM_DSP_MAX_BYTES) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

uint32_t bm_dsp_stft_num_frames(const bm_dsp_stft_desc *desc)
{
    if (bm_dsp_stft_desc_check(desc) != BM_OK) {
        return 0u;
    }
    if (desc->center_pad == BM_DSP_PAD_NONE) {
        return 1u + (desc->signal_len - desc->n_fft) / desc->hop_len;
    }
    return 1u + desc->signal_len / desc->hop_len;
}

bm_status bm_dsp_logmel_desc_check(const bm_dsp_logmel_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_dsp_stft_desc_check(&desc->stft);
    if (st != BM_OK) {
        return st;
    }
    if (desc->n_mels == 0u || desc->n_mels > BM_DSP_LOGMEL_MAX_MELS) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->eps) || desc->eps <= 0.0f) {
        return BM_ERR_ARG;
    }
    if ((desc->flags & ~BM_DSP_LOGMEL_LOG10) != 0u) {
        return BM_ERR_ARG;
    }
    const uint32_t nf = bm_dsp_stft_num_frames(&desc->stft);
    const size_t k_bins = (size_t)(desc->stft.n_fft >> 1) + 1u;
    size_t mb = 0u, tf = 0u, ob = 0u;
    if (mul_ovf(desc->n_mels, k_bins, &mb) ||
        mul_ovf(mb, sizeof(float), &mb) ||
        mul_ovf(desc->stft.batch, nf, &tf) ||
        mul_ovf(tf, desc->n_mels, &ob) || mul_ovf(ob, sizeof(float), &ob)) {
        return BM_ERR_ARG;
    }
    if (mb > BM_DSP_MAX_BYTES || ob > BM_DSP_MAX_BYTES) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_dsp_xcorr_desc_check(const bm_dsp_xcorr_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->dtype != BM_DSP_F32 && desc->dtype != BM_DSP_F16) {
        return BM_ERR_ARG;
    }
    if (desc->batch == 0u || desc->signal_len == 0u || desc->max_lag == 0u ||
        desc->max_lag > desc->signal_len || desc->flags != 0u) {
        return BM_ERR_ARG;
    }
    const size_t eb = dsp_elem_bytes(desc->dtype);
    size_t bl = 0u, xb = 0u, rb = 0u;
    if (mul_ovf(desc->batch, desc->signal_len, &bl) || mul_ovf(bl, eb, &xb) ||
        mul_ovf(desc->batch, desc->max_lag, &rb) ||
        mul_ovf(rb, sizeof(float), &rb)) {
        return BM_ERR_ARG;
    }
    if (xb > BM_DSP_MAX_BYTES || rb > BM_DSP_MAX_BYTES) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Subsystem 1: Multi-Channel 1D FIR & Overlap-Save Long Convolution
// ---------------------------------------------------------------------------

static uint32_t fir_mode_n0(bm_dsp_conv_mode mode, uint32_t K)
{
    if (mode == BM_DSP_CONV_VALID) {
        return K - 1u;
    }
    if (mode == BM_DSP_CONV_SAME) {
        return (K - 1u) >> 1;
    }
    return 0u;
}

typedef struct fir_direct_ctx {
    const float *x_f32;
    const float *h_rev; // [K] or [B, K]
    float *y_f32;
    uint32_t L;
    uint32_t K;
    uint32_t out_len;
    uint32_t n0;
    uint32_t per_batch;
    uint32_t b_start;
    uint32_t b_count;
    uint32_t xy_b_base;
    uint32_t t_start; // used when b_count == 1
    uint32_t t_count;
} fir_direct_ctx;

static void fir_direct_kernel_span(const float *xb, const float *hrev,
                                   float *yb, uint32_t L, uint32_t K,
                                   uint32_t n0, uint32_t t_begin,
                                   uint32_t t_end)
{
    // Interior region where [t + n0 - (K - 1), t + n0] lies fully inside [0, L)
    const uint32_t int_start = (K - 1u > n0) ? (K - 1u - n0) : 0u;
    const uint32_t int_end = (L > n0) ? (L - n0) : 0u;
    uint32_t t = t_begin;

    // Left boundary
    const uint32_t left_lim = (t_end < int_start) ? t_end : int_start;
    while (t < left_lim) {
        float acc = 0.0f;
        const int64_t x_base = (int64_t)t + (int64_t)n0 - (int64_t)(K - 1u);
        for (uint32_t j = 0u; j < K; j++) {
            const int64_t xi = x_base + (int64_t)j;
            if (xi >= 0 && xi < (int64_t)L) {
                acc = fmaf(hrev[j], xb[xi], acc);
            }
        }
        yb[t++] = acc;
    }

    // Interior: 16 outputs x 4 taps unrolled NEON (direct loads, zero vext)
    const uint32_t mid_lim = (t_end < int_end) ? t_end : int_end;
    while (t + 16u <= mid_lim) {
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
        const float *xp = xb + ((int64_t)t + (int64_t)n0 - (int64_t)(K - 1u));
        uint32_t j = 0u;
        for (; j + 3u < K; j += 4u) {
            float32x4_t hv = vld1q_f32(hrev + j);
            a0 = vfmaq_laneq_f32(a0, vld1q_f32(xp + j), hv, 0);
            a1 = vfmaq_laneq_f32(a1, vld1q_f32(xp + j + 4u), hv, 0);
            a2 = vfmaq_laneq_f32(a2, vld1q_f32(xp + j + 8u), hv, 0);
            a3 = vfmaq_laneq_f32(a3, vld1q_f32(xp + j + 12u), hv, 0);
            a0 = vfmaq_laneq_f32(a0, vld1q_f32(xp + j + 1u), hv, 1);
            a1 = vfmaq_laneq_f32(a1, vld1q_f32(xp + j + 5u), hv, 1);
            a2 = vfmaq_laneq_f32(a2, vld1q_f32(xp + j + 9u), hv, 1);
            a3 = vfmaq_laneq_f32(a3, vld1q_f32(xp + j + 13u), hv, 1);
            a0 = vfmaq_laneq_f32(a0, vld1q_f32(xp + j + 2u), hv, 2);
            a1 = vfmaq_laneq_f32(a1, vld1q_f32(xp + j + 6u), hv, 2);
            a2 = vfmaq_laneq_f32(a2, vld1q_f32(xp + j + 10u), hv, 2);
            a3 = vfmaq_laneq_f32(a3, vld1q_f32(xp + j + 14u), hv, 2);
            a0 = vfmaq_laneq_f32(a0, vld1q_f32(xp + j + 3u), hv, 3);
            a1 = vfmaq_laneq_f32(a1, vld1q_f32(xp + j + 7u), hv, 3);
            a2 = vfmaq_laneq_f32(a2, vld1q_f32(xp + j + 11u), hv, 3);
            a3 = vfmaq_laneq_f32(a3, vld1q_f32(xp + j + 15u), hv, 3);
        }
        for (; j < K; j++) {
            float32x4_t hv = vdupq_n_f32(hrev[j]);
            a0 = vfmaq_f32(a0, vld1q_f32(xp + j), hv);
            a1 = vfmaq_f32(a1, vld1q_f32(xp + j + 4u), hv);
            a2 = vfmaq_f32(a2, vld1q_f32(xp + j + 8u), hv);
            a3 = vfmaq_f32(a3, vld1q_f32(xp + j + 12u), hv);
        }
        vst1q_f32(yb + t, a0);
        vst1q_f32(yb + t + 4u, a1);
        vst1q_f32(yb + t + 8u, a2);
        vst1q_f32(yb + t + 12u, a3);
        t += 16u;
    }
    while (t < mid_lim) {
        float acc = 0.0f;
        const float *xp = xb + ((int64_t)t + (int64_t)n0 - (int64_t)(K - 1u));
        for (uint32_t j = 0u; j < K; j++) {
            acc = fmaf(hrev[j], xp[j], acc);
        }
        yb[t++] = acc;
    }

    // Right boundary
    while (t < t_end) {
        float acc = 0.0f;
        const int64_t x_base = (int64_t)t + (int64_t)n0 - (int64_t)(K - 1u);
        for (uint32_t j = 0u; j < K; j++) {
            const int64_t xi = x_base + (int64_t)j;
            if (xi >= 0 && xi < (int64_t)L) {
                acc = fmaf(hrev[j], xb[xi], acc);
            }
        }
        yb[t++] = acc;
    }
}

static void fir_direct_part(void *vctx, uint32_t c, uint32_t chunks)
{
    const fir_direct_ctx *ctx = (const fir_direct_ctx *)vctx;
    if (ctx->b_count == 1u) {
        const uint32_t b = ctx->b_start;
        const uint32_t b_xy = b - ctx->xy_b_base;
        const uint32_t i0 =
            ctx->t_start + (uint32_t)(((uint64_t)ctx->t_count * c) / chunks);
        const uint32_t i1 =
            ctx->t_start +
            (uint32_t)(((uint64_t)ctx->t_count * (c + 1u)) / chunks);
        if (i0 < i1) {
            const float *xb = ctx->x_f32 + (size_t)b_xy * ctx->L;
            const float *hb =
                ctx->h_rev + (ctx->per_batch ? (size_t)b * ctx->K : 0u);
            float *yb = ctx->y_f32 + (size_t)b_xy * ctx->out_len;
            fir_direct_kernel_span(xb, hb, yb, ctx->L, ctx->K, ctx->n0, i0, i1);
        }
        return;
    }
    const size_t total = (size_t)ctx->b_count * ctx->out_len;
    const size_t p0 = (total * c) / chunks;
    const size_t p1 = (total * (c + 1u)) / chunks;
    for (size_t pos = p0; pos < p1;) {
        const uint32_t lb = (uint32_t)(pos / ctx->out_len);
        const uint32_t b = ctx->b_start + lb;
        const uint32_t b_xy = b - ctx->xy_b_base;
        const uint32_t t0 = (uint32_t)(pos - (size_t)lb * ctx->out_len);
        const size_t b_next = (size_t)(lb + 1u) * ctx->out_len;
        const uint32_t t1 =
            (uint32_t)(b_next < p1 ? ctx->out_len : (p1 - (size_t)lb * ctx->out_len));
        const float *xb = ctx->x_f32 + (size_t)b_xy * ctx->L;
        const float *hb =
            ctx->h_rev + (ctx->per_batch ? (size_t)b * ctx->K : 0u);
        float *yb = ctx->y_f32 + (size_t)b_xy * ctx->out_len;
        fir_direct_kernel_span(xb, hb, yb, ctx->L, ctx->K, ctx->n0, t0, t1);
        pos = (size_t)lb * ctx->out_len + t1;
    }
}

typedef struct fir_ols_ctx {
    const float *x_f32;
    const bm_cfloat *Hf;
    float *y_f32;
    bm_cpu_fft *r2c;
    bm_cpu_fft *c2r;
    uint32_t L;
    uint32_t K;
    uint32_t out_len;
    uint32_t n0;
    uint32_t n_fft;
    uint32_t hop;
    uint32_t per_batch;
    uint32_t b_start;
    uint32_t b_count;
    uint32_t xy_b_base;
    uint32_t t_start;
    uint32_t t_end;
    uint32_t n_blocks; // per batch slice
    _Atomic int err;
} fir_ols_ctx;

static void fir_ols_part(void *vctx, uint32_t c, uint32_t chunks)
{
    fir_ols_ctx *ctx = (fir_ols_ctx *)vctx;
    const uint32_t total_blks = ctx->b_count * ctx->n_blocks;
    const uint32_t b0 = (uint32_t)(((uint64_t)total_blks * c) / chunks);
    const uint32_t b1 = (uint32_t)(((uint64_t)total_blks * (c + 1u)) / chunks);
    if (b0 >= b1) {
        return;
    }
    const uint32_t n_fft = ctx->n_fft;
    const uint32_t k_bins = (n_fft >> 1) + 1u;
    float *ubuf = (float *)malloc((size_t)n_fft * 2u * sizeof(float));
    bm_cfloat *fbuf = (bm_cfloat *)malloc((size_t)k_bins * sizeof(bm_cfloat));
    if (ubuf == NULL || fbuf == NULL) {
        free(ubuf);
        free(fbuf);
        ctx->err = 1;
        return;
    }
    float *vbuf = ubuf + n_fft;
    const uint32_t k1 = ctx->K - 1u;

    for (uint32_t idx = b0; idx < b1; idx++) {
        const uint32_t lb = idx / ctx->n_blocks;
        const uint32_t blk = idx - lb * ctx->n_blocks;
        const uint32_t b = ctx->b_start + lb;
        const uint32_t b_xy = b - ctx->xy_b_base;
        const uint32_t out_base =
            (ctx->b_count == 1u ? ctx->t_start : 0u) + blk * ctx->hop;
        const uint32_t out_lim =
            (ctx->b_count == 1u) ? ctx->t_end : ctx->out_len;
        if (out_base >= out_lim) {
            continue;
        }
        const float *xb = ctx->x_f32 + (size_t)b_xy * ctx->L;
        const int64_t x_start =
            (int64_t)out_base + (int64_t)ctx->n0 - (int64_t)k1;
        if (x_start >= 0 && x_start + (int64_t)n_fft <= (int64_t)ctx->L) {
            memcpy(ubuf, xb + x_start, (size_t)n_fft * sizeof(float));
        } else {
            for (uint32_t s = 0u; s < n_fft; s++) {
                const int64_t xi = x_start + (int64_t)s;
                ubuf[s] = (xi >= 0 && xi < (int64_t)ctx->L) ? xb[xi] : 0.0f;
            }
        }
        if (bm_cpu_fft_run(ctx->r2c, ubuf, fbuf) != BM_OK) {
            ctx->err = 1;
            break;
        }
        const bm_cfloat *Hb =
            ctx->Hf + (ctx->per_batch ? (size_t)b * k_bins : 0u);
        uint32_t k = 0u;
        for (; k + 4u <= k_bins; k += 4u) {
            float32x4x2_t xv = vld2q_f32(&fbuf[k].re);
            float32x4x2_t hv = vld2q_f32(&Hb[k].re);
            float32x4x2_t yv;
            yv.val[0] = vfmsq_f32(vmulq_f32(xv.val[0], hv.val[0]), xv.val[1],
                                  hv.val[1]);
            yv.val[1] = vfmaq_f32(vmulq_f32(xv.val[0], hv.val[1]), xv.val[1],
                                  hv.val[0]);
            vst2q_f32(&fbuf[k].re, yv);
        }
        for (; k < k_bins; k++) {
            const float xr = fbuf[k].re, xi = fbuf[k].im;
            const float hr = Hb[k].re, hi = Hb[k].im;
            fbuf[k].re = fmaf(xr, hr, -xi * hi);
            fbuf[k].im = fmaf(xr, hi, xi * hr);
        }
        if (bm_cpu_fft_run(ctx->c2r, fbuf, vbuf) != BM_OK) {
            ctx->err = 1;
            break;
        }
        const uint32_t valid =
            (out_lim - out_base < ctx->hop) ? (out_lim - out_base) : ctx->hop;
        memcpy(ctx->y_f32 + (size_t)b_xy * ctx->out_len + out_base, vbuf + k1,
               (size_t)valid * sizeof(float));
    }
    free(ubuf);
    free(fbuf);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_dsp_fir_slice(const bm_dsp_fir_desc *desc, const void *x, const void *h,
                     void *y, uint32_t b_start, uint32_t b_end,
                     uint32_t t_start, uint32_t t_end, uint32_t threads_req)
{
    bm_status st = bm_dsp_fir_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (x == NULL || h == NULL || y == NULL) {
        return BM_ERR_ARG;
    }
    uint32_t threads = 1u;
    st = resolve_threads(threads_req, &threads);
    if (st != BM_OK) {
        return st;
    }
    const uint32_t B = desc->batch, L = desc->signal_len, K = desc->filter_len;
    const uint32_t out_len = bm_dsp_fir_out_len(desc);
    const uint32_t per_batch =
        (desc->flags & BM_DSP_FIR_PER_BATCH_FILTER) ? 1u : 0u;
    if (b_start >= b_end || b_end > B || t_start >= t_end || t_end > out_len) {
        return BM_ERR_ARG;
    }
    if (b_end - b_start > 1u && (t_start != 0u || t_end != out_len)) {
        return BM_ERR_ARG;
    }

    const size_t eb = dsp_elem_bytes(desc->dtype);
    const size_t x_bytes = (size_t)B * L * eb;
    const size_t h_bytes = (size_t)(per_batch ? B : 1u) * K * eb;
    const size_t y_bytes = (size_t)B * out_len * eb;
    if (ptrs_overlap(y, y_bytes, x, x_bytes) ||
        ptrs_overlap(y, y_bytes, h, h_bytes)) {
        return BM_ERR_ARG;
    }

    const uint32_t b_count = b_end - b_start;
    const uint32_t n0 = fir_mode_n0(desc->mode, K);

    // For FP16, stage active slice to strict float32 working buffers.
    float *x_stage = NULL, *y_stage = NULL;
    const float *x_f32 = (const float *)x;
    float *y_f32 = (float *)y;
    uint32_t xy_b_base = 0u;
    if (desc->dtype == BM_DSP_F16) {
        x_stage = (float *)malloc((size_t)b_count * L * sizeof(float));
        y_stage = (float *)malloc((size_t)b_count * out_len * sizeof(float));
        if (x_stage == NULL || y_stage == NULL) {
            free(x_stage);
            free(y_stage);
            return BM_ERR_MEMORY;
        }
        convert_f16_to_f32((const uint16_t *)x + (size_t)b_start * L, x_stage,
                           (size_t)b_count * L);
        x_f32 = x_stage;
        y_f32 = y_stage;
        xy_b_base = b_start;
    }

    const uint32_t span_len = (b_count == 1u) ? (t_end - t_start) : out_len;
    const int use_direct = (K <= BM_DSP_FIR_DIRECT_MAX_K || span_len < 512u);

    if (use_direct) {
        const size_t h_cnt = (size_t)(per_batch ? B : 1u) * K;
        float *h_rev = (float *)malloc(h_cnt * sizeof(float));
        if (h_rev == NULL) {
            free(x_stage);
            free(y_stage);
            return BM_ERR_MEMORY;
        }
        const uint32_t hb0 = per_batch ? b_start : 0u;
        const uint32_t hb1 = per_batch ? b_end : 1u;
        for (uint32_t b = hb0; b < hb1; b++) {
            float *dst = h_rev + (size_t)b * K;
            for (uint32_t k = 0u; k < K; k++) {
                dst[k] = load_dsp_f32(h, (size_t)b * K + (K - 1u - k),
                                      desc->dtype);
            }
        }
        fir_direct_ctx ctx = {
            .x_f32 = x_f32,
            .h_rev = h_rev,
            .y_f32 = y_f32,
            .L = L,
            .K = K,
            .out_len = out_len,
            .n0 = n0,
            .per_batch = per_batch,
            .b_start = b_start,
            .b_count = b_count,
            .xy_b_base = xy_b_base,
            .t_start = t_start,
            .t_count = t_end - t_start,
        };
        const uint64_t work = (uint64_t)b_count * span_len * K;
        uint32_t eff_t = (work < 65536ull) ? 1u : threads;
        uint32_t chunks = eff_t > 1u ? (eff_t * 4u) : 1u;
        if (chunks > BM_POOL_MAX_CHUNKS) {
            chunks = BM_POOL_MAX_CHUNKS;
        }
        bm_pool_run(fir_direct_part, &ctx, eff_t, chunks);
        free(h_rev);
    } else {
        uint32_t n_fft = next_pow2_u32(K) * 2u;
        if (n_fft < 512u) {
            n_fft = 512u;
        }
        if (K <= 1024u && n_fft < 4096u && span_len >= 4096u) {
            n_fft = 4096u;
        }
        if (n_fft > BM_FFT_MAX_1D) {
            n_fft = BM_FFT_MAX_1D;
        }
        const uint32_t hop = n_fft - K + 1u;
        const uint32_t k_bins = (n_fft >> 1) + 1u;
        const bm_fft_desc d_r2c = {1u, n_fft, 1u, 1u, BM_FFT_R2C,
                                   BM_FFT_FORWARD, BM_FFT_SCALE_NONE};
        const bm_fft_desc d_c2r = {1u, n_fft, 1u, 1u, BM_FFT_C2R,
                                   BM_FFT_INVERSE, BM_FFT_SCALE_INV_N};
        bm_cpu_fft *r2c = NULL, *c2r = NULL;
        st = bm_cpu_fft_create(&d_r2c, 1u, &r2c);
        if (st == BM_OK) {
            st = bm_cpu_fft_create(&d_c2r, 1u, &c2r);
        }
        float *hpad = (float *)calloc(n_fft, sizeof(float));
        bm_cfloat *Hf = (bm_cfloat *)malloc((size_t)(per_batch ? B : 1u) *
                                            k_bins * sizeof(bm_cfloat));
        if (st != BM_OK || hpad == NULL || Hf == NULL) {
            bm_cpu_fft_free(r2c);
            bm_cpu_fft_free(c2r);
            free(hpad);
            free(Hf);
            free(x_stage);
            free(y_stage);
            return st != BM_OK ? st : BM_ERR_MEMORY;
        }
        const uint32_t hb0 = per_batch ? b_start : 0u;
        const uint32_t hb1 = per_batch ? b_end : 1u;
        for (uint32_t b = hb0; b < hb1; b++) {
            memset(hpad, 0, (size_t)n_fft * sizeof(float));
            for (uint32_t k = 0u; k < K; k++) {
                hpad[k] = load_dsp_f32(h, (size_t)b * K + k, desc->dtype);
            }
            st = bm_cpu_fft_run(r2c, hpad, Hf + (size_t)b * k_bins);
            if (st != BM_OK) {
                break;
            }
        }
        free(hpad);
        if (st == BM_OK) {
            const uint32_t n_blocks = (span_len + hop - 1u) / hop;
            fir_ols_ctx ctx = {
                .x_f32 = x_f32,
                .Hf = Hf,
                .y_f32 = y_f32,
                .r2c = r2c,
                .c2r = c2r,
                .L = L,
                .K = K,
                .out_len = out_len,
                .n0 = n0,
                .n_fft = n_fft,
                .hop = hop,
                .per_batch = per_batch,
                .b_start = b_start,
                .b_count = b_count,
                .xy_b_base = xy_b_base,
                .t_start = t_start,
                .t_end = t_end,
                .n_blocks = n_blocks,
                .err = 0,
            };
            const uint32_t total_blks = b_count * n_blocks;
            uint32_t eff_t = (total_blks <= 1u) ? 1u : threads;
            uint32_t chunks = eff_t > 1u ? (eff_t * 4u) : 1u;
            if (chunks > total_blks) {
                chunks = total_blks;
            }
            if (chunks > BM_POOL_MAX_CHUNKS) {
                chunks = BM_POOL_MAX_CHUNKS;
            }
            bm_pool_run(fir_ols_part, &ctx, eff_t, chunks);
            if (ctx.err != 0) {
                st = BM_ERR_MEMORY;
            }
        }
        bm_cpu_fft_free(r2c);
        bm_cpu_fft_free(c2r);
        free(Hf);
    }

    if (desc->dtype == BM_DSP_F16) {
        if (st == BM_OK) {
            if (b_count == 1u) {
                convert_f32_to_f16(
                    y_stage + t_start,
                    (uint16_t *)y + (size_t)b_start * out_len + t_start,
                    t_end - t_start);
            } else {
                convert_f32_to_f16(y_stage,
                                   (uint16_t *)y + (size_t)b_start * out_len,
                                   (size_t)b_count * out_len);
            }
        }
        free(x_stage);
        free(y_stage);
    }
    return st;
}

bm_status bm_cpu_dsp_fir(const bm_dsp_fir_desc *desc, const void *x,
                         const void *h, void *y, uint32_t threads)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t out_len = bm_dsp_fir_out_len(desc);
    if (out_len == 0u) {
        return BM_ERR_ARG;
    }
    return bm_cpu_dsp_fir_slice(desc, x, h, y, 0u, desc->batch, 0u, out_len,
                                threads);
}

// ---------------------------------------------------------------------------
// Subsystem 2: Parallel Affine Prefix-Scan Cascaded Biquad IIR Filter
// ---------------------------------------------------------------------------

// Exact double-precision state-transition matrix M^steps for ns (1..4)
// cascaded DF2T sections via repeated squaring of the 2*ns x 2*ns system
// matrix. Returns max(|P|) so callers can verify conditioning cleanly.
static double biquad_group_power_f64(const float *sec_coeffs, uint32_t ns,
                                     uint32_t steps, double P[8][8])
{
    const uint32_t D = ns * 2u;
    double M[8][8];
    memset(M, 0, sizeof M);
    double b0[4], g1[4], g2[4], na1[4], na2[4];
    for (uint32_t s = 0u; s < ns; s++) {
        b0[s] = (double)sec_coeffs[s * 5u + 0u];
        const double a1 = (double)sec_coeffs[s * 5u + 3u];
        const double a2 = (double)sec_coeffs[s * 5u + 4u];
        g1[s] = (double)sec_coeffs[s * 5u + 1u] - a1 * b0[s];
        g2[s] = (double)sec_coeffs[s * 5u + 2u] - a2 * b0[s];
        na1[s] = -a1;
        na2[s] = -a2;
    }
    // Single-step exact state matrix M (2*ns x 2*ns, block lower-triangular)
    for (uint32_t d = 0u; d < D; d++) {
        double w1[4] = {0.0, 0.0, 0.0, 0.0};
        double w2[4] = {0.0, 0.0, 0.0, 0.0};
        if ((d & 1u) == 0u) {
            w1[d >> 1] = 1.0;
        } else {
            w2[d >> 1] = 1.0;
        }
        double v = 0.0;
        for (uint32_t s = 0u; s < ns; s++) {
            const double yv = b0[s] * v + w1[s];
            const double nw1 = na1[s] * w1[s] + g1[s] * v + w2[s];
            const double nw2 = na2[s] * w1[s] + g2[s] * v;
            w1[s] = nw1;
            w2[s] = nw2;
            v = yv;
        }
        for (uint32_t s = 0u; s < ns; s++) {
            M[2u * s + 0u][d] = w1[s];
            M[2u * s + 1u][d] = w2[s];
        }
    }
    memset(P, 0, 64u * sizeof(double));
    for (uint32_t i = 0u; i < D; i++) {
        P[i][i] = 1.0;
    }
    uint32_t e = steps;
    while (e > 0u) {
        if (e & 1u) {
            double T[8][8];
            memset(T, 0, sizeof T);
            for (uint32_t i = 0u; i < D; i++) {
                const uint32_t cmax = (i | 1u) + 1u;
                for (uint32_t k = 0u; k < cmax; k++) {
                    const double pik = P[i][k];
                    if (pik == 0.0) {
                        continue;
                    }
                    const uint32_t kmax = (k | 1u) + 1u;
                    for (uint32_t j = 0u; j < kmax; j++) {
                        T[i][j] += pik * M[k][j];
                    }
                }
            }
            memcpy(P, T, sizeof T);
        }
        e >>= 1;
        if (e > 0u) {
            double T[8][8];
            memset(T, 0, sizeof T);
            for (uint32_t i = 0u; i < D; i++) {
                const uint32_t cmax = (i | 1u) + 1u;
                for (uint32_t k = 0u; k < cmax; k++) {
                    const double mik = M[i][k];
                    if (mik == 0.0) {
                        continue;
                    }
                    const uint32_t kmax = (k | 1u) + 1u;
                    for (uint32_t j = 0u; j < kmax; j++) {
                        T[i][j] += mik * M[k][j];
                    }
                }
            }
            memcpy(M, T, sizeof T);
        }
    }
    double mx = 0.0;
    for (uint32_t i = 0u; i < D; i++) {
        for (uint32_t j = 0u; j < D; j++) {
            const double a = fabs(P[i][j]);
            if (a > mx) {
                mx = a;
            }
        }
    }
    return mx;
}

typedef struct bq_pass1_ctx {
    const float *src;
    float *dst;
    const float *coeffs;
    double *z_blk; // [b_count * nb_per_ch, 8]
    uint32_t L;
    uint32_t S;
    uint32_t s0;
    uint32_t ns;
    uint32_t per_batch;
    uint32_t b_start;
    uint32_t b_count;
    uint32_t xy_b_base;
    uint32_t nb_per_ch;
    uint32_t B_blk;
} bq_pass1_ctx;

// Fused 1..4-section 8-block (2 x float32x4_t) NEON kernel with 4x4 transpose.
// Runs vectorized up to min(lens[0..7]) and finishes each block's exact tail!
static void bq_run_8full_f32(const float *src_ptrs[8], float *dst_ptrs[8],
                             const uint32_t lens[8], uint32_t ns,
                             const float b0[4], const float g1[4],
                             const float g2[4], const float na1[4],
                             const float na2[4], double z_out[8][8])
{
    uint32_t min_len = lens[0];
    for (uint32_t k = 1u; k < 8u; k++) {
        if (lens[k] < min_len) {
            min_len = lens[k];
        }
    }
    float32x4_t w1a0 = vdupq_n_f32(0.0f), w2a0 = w1a0;
    float32x4_t w1b0 = w1a0, w2b0 = w1a0;
    float32x4_t w1a1 = w1a0, w2a1 = w1a0, w1b1 = w1a0, w2b1 = w1a0;
    float32x4_t w1a2 = w1a0, w2a2 = w1a0, w1b2 = w1a0, w2b2 = w1a0;
    float32x4_t w1a3 = w1a0, w2a3 = w1a0, w1b3 = w1a0, w2b3 = w1a0;

    // Pack coefficients for all 4 sections into 5 NEON registers (zero spills!)
    const float32x4_t vb0 = vld1q_f32(b0);
    const float32x4_t vg1 = vld1q_f32(g1);
    const float32x4_t vg2 = vld1q_f32(g2);
    const float32x4_t vna1 = vld1q_f32(na1);
    const float32x4_t vna2 = vld1q_f32(na2);

    uint32_t i = 0u;
    for (; i + 3u < min_len; i += 4u) {
        float32x4_t xa0 = vld1q_f32(src_ptrs[0] + i);
        float32x4_t xa1 = vld1q_f32(src_ptrs[1] + i);
        float32x4_t xa2 = vld1q_f32(src_ptrs[2] + i);
        float32x4_t xa3 = vld1q_f32(src_ptrs[3] + i);
        float32x4_t xb0 = vld1q_f32(src_ptrs[4] + i);
        float32x4_t xb1 = vld1q_f32(src_ptrs[5] + i);
        float32x4_t xb2 = vld1q_f32(src_ptrs[6] + i);
        float32x4_t xb3 = vld1q_f32(src_ptrs[7] + i);
        tr4x4_f32(&xa0, &xa1, &xa2, &xa3);
        tr4x4_f32(&xb0, &xb1, &xb2, &xb3);
        float32x4_t xas[4] = {xa0, xa1, xa2, xa3};
        float32x4_t xbs[4] = {xb0, xb1, xb2, xb3};
        float32x4_t yas[4], ybs[4];
        for (int u = 0; u < 4; u++) {
            float32x4_t va = xas[u], vb = xbs[u];
            // Section 0
            {
                float32x4_t ya = vfmaq_laneq_f32(w1a0, va, vb0, 0);
                float32x4_t yb = vfmaq_laneq_f32(w1b0, vb, vb0, 0);
                float32x4_t ta = vfmaq_laneq_f32(
                    vfmaq_laneq_f32(w2a0, va, vg1, 0), w1a0, vna1, 0);
                float32x4_t tb = vfmaq_laneq_f32(
                    vfmaq_laneq_f32(w2b0, vb, vg1, 0), w1b0, vna1, 0);
                w2a0 = vfmaq_laneq_f32(vmulq_laneq_f32(va, vg2, 0), w1a0, vna2,
                                       0);
                w2b0 = vfmaq_laneq_f32(vmulq_laneq_f32(vb, vg2, 0), w1b0, vna2,
                                       0);
                w1a0 = ta;
                w1b0 = tb;
                va = ya;
                vb = yb;
            }
            if (ns > 1u) {
                float32x4_t ya = vfmaq_laneq_f32(w1a1, va, vb0, 1);
                float32x4_t yb = vfmaq_laneq_f32(w1b1, vb, vb0, 1);
                float32x4_t ta = vfmaq_laneq_f32(
                    vfmaq_laneq_f32(w2a1, va, vg1, 1), w1a1, vna1, 1);
                float32x4_t tb = vfmaq_laneq_f32(
                    vfmaq_laneq_f32(w2b1, vb, vg1, 1), w1b1, vna1, 1);
                w2a1 = vfmaq_laneq_f32(vmulq_laneq_f32(va, vg2, 1), w1a1, vna2,
                                       1);
                w2b1 = vfmaq_laneq_f32(vmulq_laneq_f32(vb, vg2, 1), w1b1, vna2,
                                       1);
                w1a1 = ta;
                w1b1 = tb;
                va = ya;
                vb = yb;
            }
            if (ns > 2u) {
                float32x4_t ya = vfmaq_laneq_f32(w1a2, va, vb0, 2);
                float32x4_t yb = vfmaq_laneq_f32(w1b2, vb, vb0, 2);
                float32x4_t ta = vfmaq_laneq_f32(
                    vfmaq_laneq_f32(w2a2, va, vg1, 2), w1a2, vna1, 2);
                float32x4_t tb = vfmaq_laneq_f32(
                    vfmaq_laneq_f32(w2b2, vb, vg1, 2), w1b2, vna1, 2);
                w2a2 = vfmaq_laneq_f32(vmulq_laneq_f32(va, vg2, 2), w1a2, vna2,
                                       2);
                w2b2 = vfmaq_laneq_f32(vmulq_laneq_f32(vb, vg2, 2), w1b2, vna2,
                                       2);
                w1a2 = ta;
                w1b2 = tb;
                va = ya;
                vb = yb;
            }
            if (ns > 3u) {
                float32x4_t ya = vfmaq_laneq_f32(w1a3, va, vb0, 3);
                float32x4_t yb = vfmaq_laneq_f32(w1b3, vb, vb0, 3);
                float32x4_t ta = vfmaq_laneq_f32(
                    vfmaq_laneq_f32(w2a3, va, vg1, 3), w1a3, vna1, 3);
                float32x4_t tb = vfmaq_laneq_f32(
                    vfmaq_laneq_f32(w2b3, vb, vg1, 3), w1b3, vna1, 3);
                w2a3 = vfmaq_laneq_f32(vmulq_laneq_f32(va, vg2, 3), w1a3, vna2,
                                       3);
                w2b3 = vfmaq_laneq_f32(vmulq_laneq_f32(vb, vg2, 3), w1b3, vna2,
                                       3);
                w1a3 = ta;
                w1b3 = tb;
                va = ya;
                vb = yb;
            }
            yas[u] = va;
            ybs[u] = vb;
        }
        tr4x4_f32(&yas[0], &yas[1], &yas[2], &yas[3]);
        tr4x4_f32(&ybs[0], &ybs[1], &ybs[2], &ybs[3]);
        vst1q_f32(dst_ptrs[0] + i, yas[0]);
        vst1q_f32(dst_ptrs[1] + i, yas[1]);
        vst1q_f32(dst_ptrs[2] + i, yas[2]);
        vst1q_f32(dst_ptrs[3] + i, yas[3]);
        vst1q_f32(dst_ptrs[4] + i, ybs[0]);
        vst1q_f32(dst_ptrs[5] + i, ybs[1]);
        vst1q_f32(dst_ptrs[6] + i, ybs[2]);
        vst1q_f32(dst_ptrs[7] + i, ybs[3]);
    }

    float sw1[4][8], sw2[4][8];
    vst1q_f32(&sw1[0][0], w1a0);
    vst1q_f32(&sw1[0][4], w1b0);
    vst1q_f32(&sw2[0][0], w2a0);
    vst1q_f32(&sw2[0][4], w2b0);
    vst1q_f32(&sw1[1][0], w1a1);
    vst1q_f32(&sw1[1][4], w1b1);
    vst1q_f32(&sw2[1][0], w2a1);
    vst1q_f32(&sw2[1][4], w2b1);
    vst1q_f32(&sw1[2][0], w1a2);
    vst1q_f32(&sw1[2][4], w1b2);
    vst1q_f32(&sw2[2][0], w2a2);
    vst1q_f32(&sw2[2][4], w2b2);
    vst1q_f32(&sw1[3][0], w1a3);
    vst1q_f32(&sw1[3][4], w1b3);
    vst1q_f32(&sw2[3][0], w2a3);
    vst1q_f32(&sw2[3][4], w2b3);

    for (uint32_t k = 0u; k < 8u; k++) {
        float w1[4] = {sw1[0][k], sw1[1][k], sw1[2][k], sw1[3][k]};
        float w2[4] = {sw2[0][k], sw2[1][k], sw2[2][k], sw2[3][k]};
        for (uint32_t t = i; t < lens[k]; t++) {
            float v = src_ptrs[k][t];
            for (uint32_t s = 0u; s < ns; s++) {
                float yv = fmaf(b0[s], v, w1[s]);
                float nw1 = fmaf(na1[s], w1[s], fmaf(g1[s], v, w2[s]));
                w2[s] = fmaf(na2[s], w1[s], g2[s] * v);
                w1[s] = nw1;
                v = yv;
            }
            dst_ptrs[k][t] = v;
        }
        for (uint32_t s = 0u; s < ns; s++) {
            z_out[k][2u * s + 0u] = (double)w1[s];
            z_out[k][2u * s + 1u] = (double)w2[s];
        }
    }
}

static void bq_pass1_part(void *vctx, uint32_t c, uint32_t chunks)
{
    bq_pass1_ctx *ctx = (bq_pass1_ctx *)vctx;
    const uint32_t total = ctx->b_count * ctx->nb_per_ch;
    const uint32_t i0 = (uint32_t)(((uint64_t)total * c) / chunks);
    const uint32_t i1 = (uint32_t)(((uint64_t)total * (c + 1u)) / chunks);
    if (i0 >= i1) {
        return;
    }
    uint32_t idx = i0;
    while (idx < i1) {
        // 8-block fused NEON whenever 8 consecutive blocks share coefficients
        // (supports varying tail lengths via min_len + exact scalar tail).
        int can8 = (idx + 8u <= i1);
        const uint32_t b_first = ctx->b_start + (idx / ctx->nb_per_ch);
        const float *src_ptrs[8];
        float *dst_ptrs[8];
        uint32_t lens[8];
        if (can8) {
            for (uint32_t k = 0u; k < 8u; k++) {
                const uint32_t lb = (idx + k) / ctx->nb_per_ch;
                const uint32_t blk = (idx + k) - lb * ctx->nb_per_ch;
                const uint32_t b = ctx->b_start + lb;
                const uint32_t b_xy = b - ctx->xy_b_base;
                const uint32_t t0 = blk * ctx->B_blk;
                if ((ctx->per_batch && b != b_first) || t0 >= ctx->L) {
                    can8 = 0;
                    break;
                }
                const uint32_t t1 =
                    (t0 + ctx->B_blk < ctx->L) ? (t0 + ctx->B_blk) : ctx->L;
                lens[k] = t1 - t0;
                src_ptrs[k] = ctx->src + (size_t)b_xy * ctx->L + t0;
                dst_ptrs[k] = ctx->dst + (size_t)b_xy * ctx->L + t0;
            }
        }
        if (can8) {
            const float *cb =
                ctx->coeffs +
                (ctx->per_batch ? (size_t)b_first * ctx->S * 5u : 0u) +
                (size_t)ctx->s0 * 5u;
            float b0[4] = {1.0f, 1.0f, 1.0f, 1.0f};
            float g1[4] = {0.0f}, g2[4] = {0.0f};
            float na1[4] = {0.0f}, na2[4] = {0.0f};
            for (uint32_t s = 0u; s < ctx->ns; s++) {
                b0[s] = cb[s * 5u + 0u];
                const float a1 = cb[s * 5u + 3u], a2 = cb[s * 5u + 4u];
                g1[s] = cb[s * 5u + 1u] - a1 * b0[s];
                g2[s] = cb[s * 5u + 2u] - a2 * b0[s];
                na1[s] = -a1;
                na2[s] = -a2;
            }
            double z8[8][8];
            memset(z8, 0, sizeof z8);
            bq_run_8full_f32(src_ptrs, dst_ptrs, lens, ctx->ns, b0, g1, g2, na1,
                             na2, z8);
            for (uint32_t k = 0u; k < 8u; k++) {
                memcpy(ctx->z_blk + (size_t)(idx + k) * 8u, z8[k],
                       8u * sizeof(double));
            }
            idx += 8u;
            continue;
        }
        // Scalar/tail block
        const uint32_t lb = idx / ctx->nb_per_ch;
        const uint32_t blk = idx - lb * ctx->nb_per_ch;
        const uint32_t b = ctx->b_start + lb;
        const uint32_t t0 = blk * ctx->B_blk;
        const uint32_t t1 =
            (t0 + ctx->B_blk < ctx->L) ? (t0 + ctx->B_blk) : ctx->L;
        const float *cb = ctx->coeffs +
                          (ctx->per_batch ? (size_t)b * ctx->S * 5u : 0u) +
                          (size_t)ctx->s0 * 5u;
        float b0[4] = {0.0f}, g1[4] = {0.0f}, g2[4] = {0.0f};
        float na1[4] = {0.0f}, na2[4] = {0.0f};
        float w1[4] = {0.0f}, w2[4] = {0.0f};
        for (uint32_t s = 0u; s < ctx->ns; s++) {
            b0[s] = cb[s * 5u + 0u];
            const float a1 = cb[s * 5u + 3u], a2 = cb[s * 5u + 4u];
            g1[s] = cb[s * 5u + 1u] - a1 * b0[s];
            g2[s] = cb[s * 5u + 2u] - a2 * b0[s];
            na1[s] = -a1;
            na2[s] = -a2;
        }
        const float *xp = ctx->src + (size_t)(b - ctx->xy_b_base) * ctx->L;
        float *yp = ctx->dst + (size_t)(b - ctx->xy_b_base) * ctx->L;
        for (uint32_t t = t0; t < t1; t++) {
            float v = xp[t];
            for (uint32_t s = 0u; s < ctx->ns; s++) {
                const float yv = fmaf(b0[s], v, w1[s]);
                const float nw1 = fmaf(na1[s], w1[s], fmaf(g1[s], v, w2[s]));
                w2[s] = fmaf(na2[s], w1[s], g2[s] * v);
                w1[s] = nw1;
                v = yv;
            }
            yp[t] = v;
        }
        double *zo = ctx->z_blk + (size_t)idx * 8u;
        for (uint32_t s = 0u; s < ctx->ns; s++) {
            zo[2u * s + 0u] = (double)w1[s];
            zo[2u * s + 1u] = (double)w2[s];
        }
        idx++;
    }
}

typedef struct bq_pass3_ctx {
    float *dst;
    const float *coeffs;
    const double *s_in; // [b_count * nb_per_ch, 8]
    uint32_t L;
    uint32_t S;
    uint32_t s0;
    uint32_t ns;
    uint32_t per_batch;
    uint32_t b_start;
    uint32_t b_count;
    uint32_t xy_b_base;
    uint32_t nb_per_ch;
    uint32_t B_blk;
} bq_pass3_ctx;

// Vectorized 8-block (2 x float32x4_t) Zero-Input Response (ZIR) Pass 3!
static void bq_zir_8_f32(float *dst_ptrs[8], const uint32_t lens[8],
                         uint32_t ns, const float b0[4], const float g1[4],
                         const float g2[4], const float na1[4],
                         const float na2[4], const float init_w1[4][8],
                         const float init_w2[4][8], float decay_thresh)
{
    uint32_t min_len = lens[0];
    for (uint32_t k = 1u; k < 8u; k++) {
        if (lens[k] < min_len) {
            min_len = lens[k];
        }
    }
    float32x4_t w1a0 = vld1q_f32(&init_w1[0][0]);
    float32x4_t w1b0 = vld1q_f32(&init_w1[0][4]);
    float32x4_t w2a0 = vld1q_f32(&init_w2[0][0]);
    float32x4_t w2b0 = vld1q_f32(&init_w2[0][4]);
    float32x4_t w1a1 = vld1q_f32(&init_w1[1][0]);
    float32x4_t w1b1 = vld1q_f32(&init_w1[1][4]);
    float32x4_t w2a1 = vld1q_f32(&init_w2[1][0]);
    float32x4_t w2b1 = vld1q_f32(&init_w2[1][4]);
    float32x4_t w1a2 = vld1q_f32(&init_w1[2][0]);
    float32x4_t w1b2 = vld1q_f32(&init_w1[2][4]);
    float32x4_t w2a2 = vld1q_f32(&init_w2[2][0]);
    float32x4_t w2b2 = vld1q_f32(&init_w2[2][4]);
    float32x4_t w1a3 = vld1q_f32(&init_w1[3][0]);
    float32x4_t w1b3 = vld1q_f32(&init_w1[3][4]);
    float32x4_t w2a3 = vld1q_f32(&init_w2[3][0]);
    float32x4_t w2b3 = vld1q_f32(&init_w2[3][4]);

    const float32x4_t vb0 = vld1q_f32(b0);
    const float32x4_t vg1 = vld1q_f32(g1);
    const float32x4_t vg2 = vld1q_f32(g2);
    const float32x4_t vna1 = vld1q_f32(na1);
    const float32x4_t vna2 = vld1q_f32(na2);

    uint32_t i = 0u;
    int decayed = 0;
    for (; i + 3u < min_len; i += 4u) {
        float32x4_t yas[4], ybs[4];
        for (int u = 0; u < 4; u++) {
            // Section 0 has zero input v == 0 -> only 2 FMAs + 1 MUL!
            float32x4_t va = w1a0, vb = w1b0;
            {
                float32x4_t ta = vfmaq_laneq_f32(w2a0, w1a0, vna1, 0);
                float32x4_t tb = vfmaq_laneq_f32(w2b0, w1b0, vna1, 0);
                w2a0 = vmulq_laneq_f32(w1a0, vna2, 0);
                w2b0 = vmulq_laneq_f32(w1b0, vna2, 0);
                w1a0 = ta;
                w1b0 = tb;
            }
            if (ns > 1u) {
                float32x4_t ya = vfmaq_laneq_f32(w1a1, va, vb0, 1);
                float32x4_t yb = vfmaq_laneq_f32(w1b1, vb, vb0, 1);
                float32x4_t ta = vfmaq_laneq_f32(
                    vfmaq_laneq_f32(w2a1, va, vg1, 1), w1a1, vna1, 1);
                float32x4_t tb = vfmaq_laneq_f32(
                    vfmaq_laneq_f32(w2b1, vb, vg1, 1), w1b1, vna1, 1);
                w2a1 = vfmaq_laneq_f32(vmulq_laneq_f32(va, vg2, 1), w1a1, vna2,
                                       1);
                w2b1 = vfmaq_laneq_f32(vmulq_laneq_f32(vb, vg2, 1), w1b1, vna2,
                                       1);
                w1a1 = ta;
                w1b1 = tb;
                va = ya;
                vb = yb;
            }
            if (ns > 2u) {
                float32x4_t ya = vfmaq_laneq_f32(w1a2, va, vb0, 2);
                float32x4_t yb = vfmaq_laneq_f32(w1b2, vb, vb0, 2);
                float32x4_t ta = vfmaq_laneq_f32(
                    vfmaq_laneq_f32(w2a2, va, vg1, 2), w1a2, vna1, 2);
                float32x4_t tb = vfmaq_laneq_f32(
                    vfmaq_laneq_f32(w2b2, vb, vg1, 2), w1b2, vna1, 2);
                w2a2 = vfmaq_laneq_f32(vmulq_laneq_f32(va, vg2, 2), w1a2, vna2,
                                       2);
                w2b2 = vfmaq_laneq_f32(vmulq_laneq_f32(vb, vg2, 2), w1b2, vna2,
                                       2);
                w1a2 = ta;
                w1b2 = tb;
                va = ya;
                vb = yb;
            }
            if (ns > 3u) {
                float32x4_t ya = vfmaq_laneq_f32(w1a3, va, vb0, 3);
                float32x4_t yb = vfmaq_laneq_f32(w1b3, vb, vb0, 3);
                float32x4_t ta = vfmaq_laneq_f32(
                    vfmaq_laneq_f32(w2a3, va, vg1, 3), w1a3, vna1, 3);
                float32x4_t tb = vfmaq_laneq_f32(
                    vfmaq_laneq_f32(w2b3, vb, vg1, 3), w1b3, vna1, 3);
                w2a3 = vfmaq_laneq_f32(vmulq_laneq_f32(va, vg2, 3), w1a3, vna2,
                                       3);
                w2b3 = vfmaq_laneq_f32(vmulq_laneq_f32(vb, vg2, 3), w1b3, vna2,
                                       3);
                w1a3 = ta;
                w1b3 = tb;
                va = ya;
                vb = yb;
            }
            yas[u] = va;
            ybs[u] = vb;
        }
        tr4x4_f32(&yas[0], &yas[1], &yas[2], &yas[3]);
        tr4x4_f32(&ybs[0], &ybs[1], &ybs[2], &ybs[3]);
        vst1q_f32(dst_ptrs[0] + i, vaddq_f32(vld1q_f32(dst_ptrs[0] + i), yas[0]));
        vst1q_f32(dst_ptrs[1] + i, vaddq_f32(vld1q_f32(dst_ptrs[1] + i), yas[1]));
        vst1q_f32(dst_ptrs[2] + i, vaddq_f32(vld1q_f32(dst_ptrs[2] + i), yas[2]));
        vst1q_f32(dst_ptrs[3] + i, vaddq_f32(vld1q_f32(dst_ptrs[3] + i), yas[3]));
        vst1q_f32(dst_ptrs[4] + i, vaddq_f32(vld1q_f32(dst_ptrs[4] + i), ybs[0]));
        vst1q_f32(dst_ptrs[5] + i, vaddq_f32(vld1q_f32(dst_ptrs[5] + i), ybs[1]));
        vst1q_f32(dst_ptrs[6] + i, vaddq_f32(vld1q_f32(dst_ptrs[6] + i), ybs[2]));
        vst1q_f32(dst_ptrs[7] + i, vaddq_f32(vld1q_f32(dst_ptrs[7] + i), ybs[3]));

        if ((i & 63u) == 60u) {
            float32x4_t m = vmaxq_f32(
                vmaxq_f32(vabsq_f32(w1a0), vabsq_f32(w2a0)),
                vmaxq_f32(vabsq_f32(w1b0), vabsq_f32(w2b0)));
            if (ns > 1u) {
                m = vmaxq_f32(m, vmaxq_f32(vmaxq_f32(vabsq_f32(w1a1),
                                                     vabsq_f32(w2a1)),
                                           vmaxq_f32(vabsq_f32(w1b1),
                                                     vabsq_f32(w2b1))));
            }
            if (ns > 2u) {
                m = vmaxq_f32(m, vmaxq_f32(vmaxq_f32(vabsq_f32(w1a2),
                                                     vabsq_f32(w2a2)),
                                           vmaxq_f32(vabsq_f32(w1b2),
                                                     vabsq_f32(w2b2))));
            }
            if (ns > 3u) {
                m = vmaxq_f32(m, vmaxq_f32(vmaxq_f32(vabsq_f32(w1a3),
                                                     vabsq_f32(w2a3)),
                                           vmaxq_f32(vabsq_f32(w1b3),
                                                     vabsq_f32(w2b3))));
            }
            if (vmaxvq_f32(m) < decay_thresh) {
                decayed = 1;
                break;
            }
        }
    }
    if (decayed) {
        return;
    }

    float sw1[4][8], sw2[4][8];
    vst1q_f32(&sw1[0][0], w1a0);
    vst1q_f32(&sw1[0][4], w1b0);
    vst1q_f32(&sw2[0][0], w2a0);
    vst1q_f32(&sw2[0][4], w2b0);
    vst1q_f32(&sw1[1][0], w1a1);
    vst1q_f32(&sw1[1][4], w1b1);
    vst1q_f32(&sw2[1][0], w2a1);
    vst1q_f32(&sw2[1][4], w2b1);
    vst1q_f32(&sw1[2][0], w1a2);
    vst1q_f32(&sw1[2][4], w1b2);
    vst1q_f32(&sw2[2][0], w2a2);
    vst1q_f32(&sw2[2][4], w2b2);
    vst1q_f32(&sw1[3][0], w1a3);
    vst1q_f32(&sw1[3][4], w1b3);
    vst1q_f32(&sw2[3][0], w2a3);
    vst1q_f32(&sw2[3][4], w2b3);

    for (uint32_t k = 0u; k < 8u; k++) {
        float w1[4] = {sw1[0][k], sw1[1][k], sw1[2][k], sw1[3][k]};
        float w2[4] = {sw2[0][k], sw2[1][k], sw2[2][k], sw2[3][k]};
        for (uint32_t t = i; t < lens[k]; t++) {
            float v = 0.0f;
            for (uint32_t s = 0u; s < ns; s++) {
                const float yv = fmaf(b0[s], v, w1[s]);
                const float nw1 = fmaf(na1[s], w1[s], fmaf(g1[s], v, w2[s]));
                w2[s] = fmaf(na2[s], w1[s], g2[s] * v);
                w1[s] = nw1;
                v = yv;
            }
            dst_ptrs[k][t] += v;
        }
    }
}

static void bq_pass3_part(void *vctx, uint32_t c, uint32_t chunks)
{
    const bq_pass3_ctx *ctx = (const bq_pass3_ctx *)vctx;
    const uint32_t total = ctx->b_count * ctx->nb_per_ch;
    const uint32_t i0 = (uint32_t)(((uint64_t)total * c) / chunks);
    const uint32_t i1 = (uint32_t)(((uint64_t)total * (c + 1u)) / chunks);
    uint32_t idx = i0;
    while (idx < i1) {
        int can8 = (idx + 8u <= i1);
        const uint32_t b_first = ctx->b_start + (idx / ctx->nb_per_ch);
        float *dst_ptrs[8];
        uint32_t lens[8];
        float init_w1[4][8], init_w2[4][8];
        memset(init_w1, 0, sizeof init_w1);
        memset(init_w2, 0, sizeof init_w2);
        double max_m0 = 0.0;
        if (can8) {
            for (uint32_t k = 0u; k < 8u; k++) {
                const uint32_t lb = (idx + k) / ctx->nb_per_ch;
                const uint32_t blk = (idx + k) - lb * ctx->nb_per_ch;
                const uint32_t b = ctx->b_start + lb;
                const uint32_t t0 = blk * ctx->B_blk;
                if ((ctx->per_batch && b != b_first) || t0 >= ctx->L) {
                    can8 = 0;
                    break;
                }
                const uint32_t t1 =
                    (t0 + ctx->B_blk < ctx->L) ? (t0 + ctx->B_blk) : ctx->L;
                lens[k] = t1 - t0;
                dst_ptrs[k] =
                    ctx->dst + (size_t)(b - ctx->xy_b_base) * ctx->L + t0;
                const double *si = ctx->s_in + (size_t)(idx + k) * 8u;
                for (uint32_t s = 0u; s < ctx->ns; s++) {
                    const double v1 = si[2u * s + 0u], v2 = si[2u * s + 1u];
                    init_w1[s][k] = (float)v1;
                    init_w2[s][k] = (float)v2;
                    if (fabs(v1) > max_m0) max_m0 = fabs(v1);
                    if (fabs(v2) > max_m0) max_m0 = fabs(v2);
                }
            }
        }
        if (can8) {
            if (max_m0 > 0.0) {
                const float *cb =
                    ctx->coeffs +
                    (ctx->per_batch ? (size_t)b_first * ctx->S * 5u : 0u) +
                    (size_t)ctx->s0 * 5u;
                float b0[4] = {1.0f, 1.0f, 1.0f, 1.0f};
                float g1[4] = {0.0f}, g2[4] = {0.0f};
                float na1[4] = {0.0f}, na2[4] = {0.0f};
                for (uint32_t s = 0u; s < ctx->ns; s++) {
                    b0[s] = cb[s * 5u + 0u];
                    const float a1 = cb[s * 5u + 3u], a2 = cb[s * 5u + 4u];
                    g1[s] = cb[s * 5u + 1u] - a1 * b0[s];
                    g2[s] = cb[s * 5u + 2u] - a2 * b0[s];
                    na1[s] = -a1;
                    na2[s] = -a2;
                }
                const float thresh = (float)(max_m0 * 1e-10);
                bq_zir_8_f32(dst_ptrs, lens, ctx->ns, b0, g1, g2, na1, na2,
                             init_w1, init_w2, thresh > 1e-18f ? thresh : 1e-18f);
            }
            idx += 8u;
            continue;
        }

        const double *si = ctx->s_in + (size_t)idx * 8u;
        double mag0 = 0.0;
        for (uint32_t d = 0u; d < ctx->ns * 2u; d++) {
            mag0 += fabs(si[d]);
        }
        if (mag0 == 0.0) {
            idx++;
            continue;
        }
        const uint32_t lb = idx / ctx->nb_per_ch;
        const uint32_t blk = idx - lb * ctx->nb_per_ch;
        const uint32_t b = ctx->b_start + lb;
        const uint32_t t0 = blk * ctx->B_blk;
        const uint32_t t1 =
            (t0 + ctx->B_blk < ctx->L) ? (t0 + ctx->B_blk) : ctx->L;
        if (t0 >= t1) {
            idx++;
            continue;
        }
        const float *cb = ctx->coeffs +
                          (ctx->per_batch ? (size_t)b * ctx->S * 5u : 0u) +
                          (size_t)ctx->s0 * 5u;
        float b0[4] = {0.0f}, g1[4] = {0.0f}, g2[4] = {0.0f};
        float na1[4] = {0.0f}, na2[4] = {0.0f};
        float w1[4] = {0.0f}, w2[4] = {0.0f};
        for (uint32_t s = 0u; s < ctx->ns; s++) {
            b0[s] = cb[s * 5u + 0u];
            const float a1 = cb[s * 5u + 3u], a2 = cb[s * 5u + 4u];
            g1[s] = cb[s * 5u + 1u] - a1 * b0[s];
            g2[s] = cb[s * 5u + 2u] - a2 * b0[s];
            na1[s] = -a1;
            na2[s] = -a2;
            w1[s] = (float)si[2u * s + 0u];
            w2[s] = (float)si[2u * s + 1u];
        }
        float *yp = ctx->dst + (size_t)(b - ctx->xy_b_base) * ctx->L;
        const float thresh = (float)(mag0 * 1e-10);
        const float cut = thresh > 1e-18f ? thresh : 1e-18f;
        for (uint32_t t = t0; t < t1; t++) {
            float v = 0.0f;
            for (uint32_t s = 0u; s < ctx->ns; s++) {
                const float yv = fmaf(b0[s], v, w1[s]);
                const float nw1 = fmaf(na1[s], w1[s], fmaf(g1[s], v, w2[s]));
                w2[s] = fmaf(na2[s], w1[s], g2[s] * v);
                w1[s] = nw1;
                v = yv;
            }
            yp[t] += v;
            if (((t - t0) & 63u) == 63u) {
                float m = 0.0f;
                for (uint32_t s = 0u; s < ctx->ns; s++) {
                    m += fabsf(w1[s]) + fabsf(w2[s]);
                }
                if (m < cut) {
                    break;
                }
            }
        }
        idx++;
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_dsp_biquad_slice(const bm_dsp_biquad_desc *desc, const void *x,
                        const float *coeffs, const float *state_in, void *y,
                        float *state_out, uint32_t b_start, uint32_t b_end,
                        uint32_t threads_req)
{
    bm_status st = bm_dsp_biquad_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (x == NULL || coeffs == NULL || y == NULL) {
        return BM_ERR_ARG;
    }
    uint32_t threads = 1u;
    st = resolve_threads(threads_req, &threads);
    if (st != BM_OK) {
        return st;
    }
    const uint32_t B = desc->batch, L = desc->signal_len, S = desc->sections;
    const uint32_t per_batch =
        (desc->flags & BM_DSP_BIQUAD_PER_BATCH_COEFFS) ? 1u : 0u;
    if (b_start >= b_end || b_end > B) {
        return BM_ERR_ARG;
    }
    const size_t eb = dsp_elem_bytes(desc->dtype);
    const size_t xy_bytes = (size_t)B * L * eb;
    const size_t c_bytes = (size_t)(per_batch ? B : 1u) * S * 5u * sizeof(float);
    const size_t st_bytes = (size_t)B * S * 2u * sizeof(float);

    if (ptrs_overlap(y, xy_bytes, x, xy_bytes) ||
        ptrs_overlap(y, xy_bytes, coeffs, c_bytes) ||
        ptrs_overlap(y, xy_bytes, state_in, st_bytes) ||
        ptrs_overlap(y, xy_bytes, state_out, st_bytes)) {
        return BM_ERR_ARG;
    }
    if (state_out != NULL) {
        if (ptrs_overlap(state_out, st_bytes, x, xy_bytes) ||
            ptrs_overlap(state_out, st_bytes, coeffs, c_bytes)) {
            return BM_ERR_ARG;
        }
        if (state_in != NULL && state_out != state_in &&
            ptrs_overlap(state_out, st_bytes, state_in, st_bytes)) {
            return BM_ERR_ARG;
        }
    }

    const uint32_t b_count = b_end - b_start;

    // Fast sequential path for short signals where pool/scan overhead exceeds
    // compute (strict float32 accumulation, exact streaming state update).
    if (L < 4096u && b_count == 1u) {
        const uint32_t b = b_start;
        const float *cb = coeffs + (per_batch ? (size_t)b * S * 5u : 0u);
        float w1[BM_DSP_BIQUAD_MAX_SECTIONS];
        float w2[BM_DSP_BIQUAD_MAX_SECTIONS];
        float b0[BM_DSP_BIQUAD_MAX_SECTIONS], g1[BM_DSP_BIQUAD_MAX_SECTIONS];
        float g2[BM_DSP_BIQUAD_MAX_SECTIONS], na1[BM_DSP_BIQUAD_MAX_SECTIONS];
        float na2[BM_DSP_BIQUAD_MAX_SECTIONS];
        for (uint32_t s = 0u; s < S; s++) {
            b0[s] = cb[s * 5u + 0u];
            const float a1 = cb[s * 5u + 3u], a2 = cb[s * 5u + 4u];
            g1[s] = cb[s * 5u + 1u] - a1 * b0[s];
            g2[s] = cb[s * 5u + 2u] - a2 * b0[s];
            na1[s] = -a1;
            na2[s] = -a2;
            w1[s] = state_in != NULL ? state_in[((size_t)b * S + s) * 2u + 0u]
                                     : 0.0f;
            w2[s] = state_in != NULL ? state_in[((size_t)b * S + s) * 2u + 1u]
                                     : 0.0f;
        }
        for (uint32_t t = 0u; t < L; t++) {
            float v = load_dsp_f32(x, (size_t)b * L + t, desc->dtype);
            for (uint32_t s = 0u; s < S; s++) {
                const float yv = fmaf(b0[s], v, w1[s]);
                const float nw1 = fmaf(na1[s], w1[s], fmaf(g1[s], v, w2[s]));
                w2[s] = fmaf(na2[s], w1[s], g2[s] * v);
                w1[s] = nw1;
                v = yv;
            }
            store_dsp_f32(y, (size_t)b * L + t, v, desc->dtype);
        }
        if (state_out != NULL) {
            for (uint32_t s = 0u; s < S; s++) {
                state_out[((size_t)b * S + s) * 2u + 0u] = w1[s];
                state_out[((size_t)b * S + s) * 2u + 1u] = w2[s];
            }
        }
        return BM_OK;
    }

    // Stage FP16 to strict float32 so multi-group cascades never truncate
    // intermediate sections to binary16!
    float *x_stage = NULL, *y_stage = NULL;
    const float *x_f32 = (const float *)x;
    float *y_f32 = (float *)y;
    uint32_t xy_b_base = 0u;
    if (desc->dtype == BM_DSP_F16) {
        x_stage = (float *)malloc((size_t)b_count * L * sizeof(float));
        y_stage = (float *)malloc((size_t)b_count * L * sizeof(float));
        if (x_stage == NULL || y_stage == NULL) {
            free(x_stage);
            free(y_stage);
            return BM_ERR_MEMORY;
        }
        convert_f16_to_f32((const uint16_t *)x + (size_t)b_start * L, x_stage,
                           (size_t)b_count * L);
        x_f32 = x_stage;
        y_f32 = y_stage;
        xy_b_base = b_start;
    }

    // Choose time-blocks per channel so each core runs ~8 blocks (2 x float32x4)
    // and total blocks stay L1/L2-friendly with balanced 10-core scheduling.
    uint32_t target_blks = threads * 8u;
    uint32_t nb_per_ch = (target_blks + b_count - 1u) / b_count;
    if (nb_per_ch < 1u) {
        nb_per_ch = 1u;
    }
    // Keep blocks >= 256 samples so 4x4 NEON amortizes cleanly; for shared
    // coeffs or single-batch, align nb_per_ch up so total_blks is a multiple of 8
    // when L is large enough.
    const uint32_t max_nb = (L >= 256u) ? (L / 256u) : 1u;
    if (nb_per_ch > max_nb) {
        nb_per_ch = max_nb;
    }
    if (per_batch && nb_per_ch >= 8u) {
        nb_per_ch = (nb_per_ch + 7u) & ~7u;
        if (nb_per_ch > max_nb) {
            nb_per_ch = (max_nb >= 8u) ? (max_nb & ~7u) : max_nb;
        }
    }
    if (nb_per_ch == 0u) {
        nb_per_ch = 1u;
    }
    const uint32_t B_blk = (L + nb_per_ch - 1u) / nb_per_ch;
    const uint32_t actual_nb = (L + B_blk - 1u) / B_blk;
    const uint32_t total_blks = b_count * actual_nb;

    double *z_blk = (double *)calloc((size_t)total_blks * 8u, sizeof(double));
    double *s_in = (double *)calloc((size_t)total_blks * 8u, sizeof(double));
    if (z_blk == NULL || s_in == NULL) {
        free(z_blk);
        free(s_in);
        free(x_stage);
        free(y_stage);
        return BM_ERR_MEMORY;
    }

    // Process sections in groups of up to 4 (automatically dropping group size
    // if an extreme identical-pole cascade exceeds conditioning threshold).
    uint32_t s_cur = 0u;
    while (s_cur < S) {
        uint32_t ns = (S - s_cur > 4u) ? 4u : (S - s_cur);
        double P_shared[8][8];
        if (!per_batch) {
            while (ns > 1u) {
                double cond = biquad_group_power_f64(coeffs + s_cur * 5u, ns,
                                                     B_blk, P_shared);
                if (cond <= BM_DSP_BIQUAD_COND_LIMIT) {
                    break;
                }
                ns = (ns > 2u) ? 2u : 1u;
            }
            if (ns == 1u) {
                (void)biquad_group_power_f64(coeffs + s_cur * 5u, 1u, B_blk,
                                             P_shared);
            }
        }

        const float *src = (s_cur == 0u) ? x_f32 : y_f32;
        bq_pass1_ctx p1 = {
            .src = src,
            .dst = y_f32,
            .coeffs = coeffs,
            .z_blk = z_blk,
            .L = L,
            .S = S,
            .s0 = s_cur,
            .ns = ns,
            .per_batch = per_batch,
            .b_start = b_start,
            .b_count = b_count,
            .xy_b_base = xy_b_base,
            .nb_per_ch = actual_nb,
            .B_blk = B_blk,
        };
        uint32_t chunks = threads;
        if (chunks > total_blks) {
            chunks = total_blks;
        }
        if (chunks > BM_POOL_MAX_CHUNKS) {
            chunks = BM_POOL_MAX_CHUNKS;
        }
        bm_pool_run(bq_pass1_part, &p1, threads, chunks);

        // Pass 2: Exact double-precision prefix scan over actual_nb blocks!
        const uint32_t D = ns * 2u;
        const uint32_t last_len = L - (actual_nb - 1u) * B_blk;
        double P_last_shared[8][8];
        if (!per_batch && state_out != NULL) {
            if (last_len == B_blk) {
                memcpy(P_last_shared, P_shared, sizeof P_shared);
            } else {
                (void)biquad_group_power_f64(coeffs + s_cur * 5u, ns, last_len,
                                             P_last_shared);
            }
        }

        int need_pass3 = 0;
        for (uint32_t lb = 0u; lb < b_count; lb++) {
            const uint32_t b = b_start + lb;
            double P_cur[8][8], P_last[8][8];
            if (per_batch) {
                const float *cb = coeffs + ((size_t)b * S + s_cur) * 5u;
                (void)biquad_group_power_f64(cb, ns, B_blk, P_cur);
                if (state_out != NULL) {
                    if (last_len == B_blk) {
                        memcpy(P_last, P_cur, sizeof P_cur);
                    } else {
                        (void)biquad_group_power_f64(cb, ns, last_len, P_last);
                    }
                }
            } else {
                memcpy(P_cur, P_shared, sizeof P_shared);
                if (state_out != NULL) {
                    memcpy(P_last, P_last_shared, sizeof P_last_shared);
                }
            }

            double st_vec[8] = {0.0};
            if (state_in != NULL) {
                for (uint32_t s = 0u; s < ns; s++) {
                    st_vec[2u * s + 0u] =
                        (double)state_in[((size_t)b * S + (s_cur + s)) * 2u + 0u];
                    st_vec[2u * s + 1u] =
                        (double)state_in[((size_t)b * S + (s_cur + s)) * 2u + 1u];
                }
            }
            for (uint32_t blk = 0u; blk < actual_nb; blk++) {
                const size_t idx = (size_t)lb * actual_nb + blk;
                memcpy(s_in + idx * 8u, st_vec, 8u * sizeof(double));
                for (uint32_t d = 0u; d < D; d++) {
                    if (st_vec[d] != 0.0) {
                        need_pass3 = 1;
                    }
                }
                const double(*Pm)[8] =
                    (blk + 1u == actual_nb && state_out != NULL)
                        ? (const double(*)[8])P_last
                        : (const double(*)[8])P_cur;
                if (blk + 1u < actual_nb || state_out != NULL) {
                    double nxt[8] = {0.0};
                    const double *zb = z_blk + idx * 8u;
                    for (uint32_t r = 0u; r < D; r++) {
                        double acc = 0.0;
                        const uint32_t cmax = (r | 1u) + 1u;
                        for (uint32_t c = 0u; c < cmax; c++) {
                            acc += Pm[r][c] * st_vec[c];
                        }
                        nxt[r] = acc + zb[r];
                    }
                    memcpy(st_vec, nxt, 8u * sizeof(double));
                }
            }
            if (state_out != NULL) {
                for (uint32_t s = 0u; s < ns; s++) {
                    state_out[((size_t)b * S + (s_cur + s)) * 2u + 0u] =
                        (float)st_vec[2u * s + 0u];
                    state_out[((size_t)b * S + (s_cur + s)) * 2u + 1u] =
                        (float)st_vec[2u * s + 1u];
                }
            }
        }

        if (need_pass3) {
            bq_pass3_ctx p3 = {
                .dst = y_f32,
                .coeffs = coeffs,
                .s_in = s_in,
                .L = L,
                .S = S,
                .s0 = s_cur,
                .ns = ns,
                .per_batch = per_batch,
                .b_start = b_start,
                .b_count = b_count,
                .xy_b_base = xy_b_base,
                .nb_per_ch = actual_nb,
                .B_blk = B_blk,
            };
            uint32_t c3 = threads * 2u;
            if (c3 > total_blks) {
                c3 = total_blks;
            }
            if (c3 > BM_POOL_MAX_CHUNKS) {
                c3 = BM_POOL_MAX_CHUNKS;
            }
            bm_pool_run(bq_pass3_part, &p3, threads, c3);
        }

        s_cur += ns;
    }

    free(z_blk);
    free(s_in);
    if (desc->dtype == BM_DSP_F16) {
        convert_f32_to_f16(y_stage, (uint16_t *)y + (size_t)b_start * L,
                           (size_t)b_count * L);
        free(x_stage);
        free(y_stage);
    }
    return BM_OK;
}

bm_status bm_cpu_dsp_biquad(const bm_dsp_biquad_desc *desc, const void *x,
                            const float *coeffs, const float *state_in, void *y,
                            float *state_out, uint32_t threads)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    return bm_cpu_dsp_biquad_slice(desc, x, coeffs, state_in, y, state_out, 0u,
                                   desc->batch, threads);
}

// ---------------------------------------------------------------------------
// Subsystem 3: Fused STFT, ISTFT (Overlap-Add), & Whisper Log-Mel Spectrogram
// ---------------------------------------------------------------------------

static void build_stft_window(const bm_dsp_stft_desc *desc, float *w_pad)
{
    memset(w_pad, 0, (size_t)desc->n_fft * sizeof(float));
    const uint32_t pad = (desc->n_fft - desc->win_len) >> 1;
    const double inv_wl = 2.0 * BM_DSP_PI / (double)desc->win_len;
    for (uint32_t i = 0u; i < desc->win_len; i++) {
        double v = 1.0;
        if (desc->window == BM_DSP_WIN_HANN) {
            v = 0.5 - 0.5 * cos(inv_wl * (double)i);
        } else if (desc->window == BM_DSP_WIN_HAMMING) {
            v = 0.54 - 0.46 * cos(inv_wl * (double)i);
        }
        w_pad[pad + i] = (float)v;
    }
}

static inline int64_t reflect_index(int64_t idx, int64_t L)
{
    if (L <= 1) {
        return 0;
    }
    while (idx < 0 || idx >= L) {
        if (idx < 0) {
            idx = -idx;
        }
        if (idx >= L) {
            idx = 2 * (L - 1) - idx;
        }
    }
    return idx;
}

static void gather_windowed_frame(const float *xb, uint32_t L, uint32_t n_fft,
                                  uint32_t hop, uint32_t center_pad,
                                  uint32_t frame, const float *w_pad,
                                  float *dst)
{
    const int64_t pad = (center_pad == BM_DSP_PAD_NONE) ? 0 : (int64_t)(n_fft >> 1);
    const int64_t base = (int64_t)frame * (int64_t)hop - pad;
    if (base >= 0 && base + (int64_t)n_fft <= (int64_t)L) {
        const float *src = xb + base;
        for (uint32_t i = 0u; i < n_fft; i += 4u) {
            vst1q_f32(dst + i, vmulq_f32(vld1q_f32(src + i),
                                         vld1q_f32(w_pad + i)));
        }
    } else if (center_pad == BM_DSP_PAD_REFLECT) {
        for (uint32_t i = 0u; i < n_fft; i++) {
            const int64_t ri = reflect_index(base + (int64_t)i, (int64_t)L);
            dst[i] = xb[ri] * w_pad[i];
        }
    } else {
        for (uint32_t i = 0u; i < n_fft; i++) {
            const int64_t si = base + (int64_t)i;
            dst[i] = (si >= 0 && si < (int64_t)L) ? (xb[si] * w_pad[i]) : 0.0f;
        }
    }
}

typedef struct stft_cpu_ctx {
    const bm_dsp_stft_desc *desc;
    const float *x;
    const float *w_pad;
    bm_cfloat *spec_out; // non-NULL for STFT
    float *pwr_out;      // non-NULL for Log-Mel power stage
    bm_cpu_fft *fft_batch;
    bm_cpu_fft *fft_one;
    uint32_t n_frames;
    uint32_t f_start; // global frame start
    uint32_t f_count; // global frame count
    uint32_t pwr_stride;
    _Atomic int err;
} stft_cpu_ctx;

static void stft_cpu_part(void *vctx, uint32_t c, uint32_t chunks)
{
    stft_cpu_ctx *ctx = (stft_cpu_ctx *)vctx;
    const uint32_t i0 = (uint32_t)(((uint64_t)ctx->f_count * c) / chunks);
    const uint32_t i1 = (uint32_t)(((uint64_t)ctx->f_count * (c + 1u)) / chunks);
    if (i0 >= i1) {
        return;
    }
    const bm_dsp_stft_desc *d = ctx->desc;
    const uint32_t n_fft = d->n_fft;
    const uint32_t k_bins = (n_fft >> 1) + 1u;
    const uint32_t B_chk = BM_DSP_STFT_BATCH_CHUNK;
    float *wbuf = (float *)malloc((size_t)B_chk * n_fft * sizeof(float));
    bm_cfloat *cbuf =
        (ctx->pwr_out != NULL)
            ? (bm_cfloat *)malloc((size_t)B_chk * k_bins * sizeof(bm_cfloat))
            : NULL;
    if (wbuf == NULL || (ctx->pwr_out != NULL && cbuf == NULL)) {
        free(wbuf);
        free(cbuf);
        ctx->err = 1;
        return;
    }

    uint32_t cur = i0;
    while (cur < i1) {
        const uint32_t rem = i1 - cur;
        const uint32_t cnt = (rem >= B_chk && ctx->fft_batch != NULL) ? B_chk : 1u;
        for (uint32_t u = 0u; u < cnt; u++) {
            const uint32_t gf = ctx->f_start + cur + u;
            const uint32_t b = gf / ctx->n_frames;
            const uint32_t f = gf - b * ctx->n_frames;
            gather_windowed_frame(ctx->x + (size_t)b * d->signal_len,
                                  d->signal_len, n_fft, d->hop_len,
                                  d->center_pad, f, ctx->w_pad,
                                  wbuf + (size_t)u * n_fft);
        }
        bm_cpu_fft *pl = (cnt == B_chk) ? ctx->fft_batch : ctx->fft_one;
        if (ctx->spec_out != NULL) {
            bm_cfloat *dst =
                ctx->spec_out + (size_t)(ctx->f_start + cur) * k_bins;
            if (bm_cpu_fft_run(pl, wbuf, dst) != BM_OK) {
                ctx->err = 1;
                break;
            }
        } else {
            if (bm_cpu_fft_run(pl, wbuf, cbuf) != BM_OK) {
                ctx->err = 1;
                break;
            }
            for (uint32_t u = 0u; u < cnt; u++) {
                const bm_cfloat *src = cbuf + (size_t)u * k_bins;
                float *po =
                    ctx->pwr_out + (size_t)(cur + u) * ctx->pwr_stride;
                uint32_t k = 0u;
                for (; k + 4u <= k_bins; k += 4u) {
                    float32x4x2_t z = vld2q_f32(&src[k].re);
                    float32x4_t p = vfmaq_f32(vmulq_f32(z.val[0], z.val[0]),
                                              z.val[1], z.val[1]);
                    vst1q_f32(po + k, p);
                }
                for (; k < k_bins; k++) {
                    po[k] = fmaf(src[k].re, src[k].re, src[k].im * src[k].im);
                }
            }
        }
        cur += cnt;
    }

    free(wbuf);
    free(cbuf);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_dsp_stft_slice(const bm_dsp_stft_desc *desc, const float *x,
                      bm_cfloat *out, uint32_t f_start, uint32_t f_count,
                      uint32_t threads_req)
{
    bm_status st = bm_dsp_stft_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (x == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    uint32_t threads = 1u;
    st = resolve_threads(threads_req, &threads);
    if (st != BM_OK) {
        return st;
    }
    const uint32_t nf = bm_dsp_stft_num_frames(desc);
    const uint32_t total_f = desc->batch * nf;
    if (f_count == 0u || f_start > total_f || f_count > total_f - f_start) {
        return BM_ERR_ARG;
    }
    const size_t k_bins = (size_t)(desc->n_fft >> 1) + 1u;
    const size_t x_bytes = (size_t)desc->batch * desc->signal_len * sizeof(float);
    const size_t o_bytes = (size_t)total_f * k_bins * sizeof(bm_cfloat);
    if (ptrs_overlap(out, o_bytes, x, x_bytes)) {
        return BM_ERR_ARG;
    }

    float *w_pad = (float *)malloc((size_t)desc->n_fft * sizeof(float));
    if (w_pad == NULL) {
        return BM_ERR_MEMORY;
    }
    build_stft_window(desc, w_pad);

    const bm_fft_desc d_one = {1u, desc->n_fft, 1u, 1u, BM_FFT_R2C,
                               BM_FFT_FORWARD, BM_FFT_SCALE_NONE};
    const bm_fft_desc d_chk = {1u, desc->n_fft, 1u, BM_DSP_STFT_BATCH_CHUNK,
                               BM_FFT_R2C, BM_FFT_FORWARD, BM_FFT_SCALE_NONE};
    bm_cpu_fft *fft_one = NULL, *fft_batch = NULL;
    st = bm_cpu_fft_create(&d_one, 1u, &fft_one);
    if (st == BM_OK && f_count >= BM_DSP_STFT_BATCH_CHUNK) {
        st = bm_cpu_fft_create(&d_chk, 1u, &fft_batch);
    }
    if (st != BM_OK) {
        bm_cpu_fft_free(fft_one);
        bm_cpu_fft_free(fft_batch);
        free(w_pad);
        return st;
    }

    stft_cpu_ctx ctx = {
        .desc = desc,
        .x = x,
        .w_pad = w_pad,
        .spec_out = out,
        .pwr_out = NULL,
        .fft_batch = fft_batch,
        .fft_one = fft_one,
        .n_frames = nf,
        .f_start = f_start,
        .f_count = f_count,
        .pwr_stride = (uint32_t)k_bins,
        .err = 0,
    };
    uint32_t eff_t = (f_count < 8u) ? 1u : threads;
    uint32_t chunks = eff_t > 1u ? (eff_t * 4u) : 1u;
    if (chunks > f_count) {
        chunks = f_count;
    }
    if (chunks > BM_POOL_MAX_CHUNKS) {
        chunks = BM_POOL_MAX_CHUNKS;
    }
    bm_pool_run(stft_cpu_part, &ctx, eff_t, chunks);
    if (ctx.err != 0) {
        st = BM_ERR_MEMORY;
    }
    bm_cpu_fft_free(fft_one);
    bm_cpu_fft_free(fft_batch);
    free(w_pad);
    return st;
}

bm_status bm_cpu_dsp_stft(const bm_dsp_stft_desc *desc, const float *x,
                          bm_cfloat *out, uint32_t threads)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t nf = bm_dsp_stft_num_frames(desc);
    if (nf == 0u) {
        return BM_ERR_ARG;
    }
    return bm_cpu_dsp_stft_slice(desc, x, out, 0u, desc->batch * nf, threads);
}

typedef struct istft_cpu_ctx {
    const bm_dsp_stft_desc *desc;
    const bm_cfloat *spec;
    const float *w_pad;
    const float *inv_den;
    float *out;
    bm_cpu_fft *c2r;
    uint32_t n_frames;
    _Atomic int err;
} istft_cpu_ctx;

static void istft_cpu_part(void *vctx, uint32_t c, uint32_t chunks)
{
    istft_cpu_ctx *ctx = (istft_cpu_ctx *)vctx;
    const bm_dsp_stft_desc *d = ctx->desc;
    const uint32_t b0 = (uint32_t)(((uint64_t)d->batch * c) / chunks);
    const uint32_t b1 = (uint32_t)(((uint64_t)d->batch * (c + 1u)) / chunks);
    if (b0 >= b1) {
        return;
    }
    const uint32_t n_fft = d->n_fft;
    const uint32_t k_bins = (n_fft >> 1) + 1u;
    const int64_t pad =
        (d->center_pad == BM_DSP_PAD_NONE) ? 0 : (int64_t)(n_fft >> 1);
    float *tbuf = (float *)malloc((size_t)n_fft * sizeof(float));
    if (tbuf == NULL) {
        ctx->err = 1;
        return;
    }
    for (uint32_t b = b0; b < b1; b++) {
        float *yb = ctx->out + (size_t)b * d->signal_len;
        memset(yb, 0, (size_t)d->signal_len * sizeof(float));
        const bm_cfloat *sb =
            ctx->spec + (size_t)b * ctx->n_frames * k_bins;
        for (uint32_t f = 0u; f < ctx->n_frames; f++) {
            if (bm_cpu_fft_run(ctx->c2r, sb + (size_t)f * k_bins, tbuf) !=
                BM_OK) {
                ctx->err = 1;
                free(tbuf);
                return;
            }
            const int64_t base = (int64_t)f * (int64_t)d->hop_len - pad;
            const int64_t n0 = (base < 0) ? -base : 0;
            const int64_t n1 =
                (base + (int64_t)n_fft > (int64_t)d->signal_len)
                    ? ((int64_t)d->signal_len - base)
                    : (int64_t)n_fft;
            if (n0 >= n1) {
                continue;
            }
            uint32_t n = (uint32_t)n0;
            float *dst = yb + (base + n0);
            const float *src = tbuf + n0;
            const float *wp = ctx->w_pad + n0;
            const uint32_t cnt = (uint32_t)(n1 - n0);
            uint32_t i = 0u;
            for (; i + 4u <= cnt; i += 4u) {
                float32x4_t acc = vld1q_f32(dst + i);
                acc = vfmaq_f32(acc, vld1q_f32(src + i), vld1q_f32(wp + i));
                vst1q_f32(dst + i, acc);
            }
            for (; i < cnt; i++) {
                dst[i] = fmaf(src[i], wp[i], dst[i]);
            }
            (void)n;
        }
        uint32_t t = 0u;
        for (; t + 4u <= d->signal_len; t += 4u) {
            vst1q_f32(yb + t,
                      vmulq_f32(vld1q_f32(yb + t), vld1q_f32(ctx->inv_den + t)));
        }
        for (; t < d->signal_len; t++) {
            yb[t] *= ctx->inv_den[t];
        }
    }
    free(tbuf);
}

bm_status bm_cpu_dsp_istft(const bm_dsp_stft_desc *desc, const bm_cfloat *spec,
                           float *out, uint32_t threads_req)
{
    bm_status st = bm_dsp_stft_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (spec == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    uint32_t threads = 1u;
    st = resolve_threads(threads_req, &threads);
    if (st != BM_OK) {
        return st;
    }
    const uint32_t nf = bm_dsp_stft_num_frames(desc);
    const size_t k_bins = (size_t)(desc->n_fft >> 1) + 1u;
    const size_t s_bytes =
        (size_t)desc->batch * nf * k_bins * sizeof(bm_cfloat);
    const size_t o_bytes =
        (size_t)desc->batch * desc->signal_len * sizeof(float);
    if (ptrs_overlap(out, o_bytes, spec, s_bytes)) {
        return BM_ERR_ARG;
    }

    float *w_pad = (float *)malloc((size_t)desc->n_fft * sizeof(float));
    float *inv_den = (float *)calloc(desc->signal_len, sizeof(float));
    if (w_pad == NULL || inv_den == NULL) {
        free(w_pad);
        free(inv_den);
        return BM_ERR_MEMORY;
    }
    build_stft_window(desc, w_pad);
    const int64_t pad =
        (desc->center_pad == BM_DSP_PAD_NONE) ? 0 : (int64_t)(desc->n_fft >> 1);
    for (uint32_t f = 0u; f < nf; f++) {
        const int64_t base = (int64_t)f * (int64_t)desc->hop_len - pad;
        for (uint32_t n = 0u; n < desc->n_fft; n++) {
            const int64_t t = base + (int64_t)n;
            if (t >= 0 && t < (int64_t)desc->signal_len) {
                inv_den[t] = fmaf(w_pad[n], w_pad[n], inv_den[t]);
            }
        }
    }
    for (uint32_t t = 0u; t < desc->signal_len; t++) {
        inv_den[t] = (inv_den[t] > 1e-12f) ? (1.0f / inv_den[t]) : 0.0f;
    }

    const bm_fft_desc d_c2r = {1u, desc->n_fft, 1u, 1u, BM_FFT_C2R,
                               BM_FFT_INVERSE, BM_FFT_SCALE_INV_N};
    bm_cpu_fft *c2r = NULL;
    st = bm_cpu_fft_create(&d_c2r, 1u, &c2r);
    if (st != BM_OK) {
        free(w_pad);
        free(inv_den);
        return st;
    }

    istft_cpu_ctx ctx = {
        .desc = desc,
        .spec = spec,
        .w_pad = w_pad,
        .inv_den = inv_den,
        .out = out,
        .c2r = c2r,
        .n_frames = nf,
        .err = 0,
    };
    uint32_t eff_t = (desc->batch <= 1u) ? 1u : threads;
    uint32_t chunks = (desc->batch < eff_t) ? desc->batch : eff_t;
    bm_pool_run(istft_cpu_part, &ctx, eff_t, chunks);
    if (ctx.err != 0) {
        st = BM_ERR_MEMORY;
    }
    bm_cpu_fft_free(c2r);
    free(w_pad);
    free(inv_den);
    return st;
}

typedef struct logmel_log_ctx {
    float *data;
    size_t count;
    float eps;
    int is_log10;
} logmel_log_ctx;

static void logmel_log_part(void *vctx, uint32_t c, uint32_t chunks)
{
    const logmel_log_ctx *ctx = (const logmel_log_ctx *)vctx;
    const size_t i0 = (ctx->count * c) / chunks;
    const size_t i1 = (ctx->count * (c + 1u)) / chunks;
    float *p = ctx->data;
    const float32x4_t veps = vdupq_n_f32(ctx->eps);
    size_t i = i0;
    if (ctx->is_log10) {
        for (; i + 4u <= i1; i += 4u) {
            float32x4_t v = vmaxq_f32(vld1q_f32(p + i), veps);
            vst1q_f32(p + i, neon_log10_pos_f32(v));
        }
        for (; i < i1; i++) {
            const float v = p[i] > ctx->eps ? p[i] : ctx->eps;
            p[i] = log10f(v);
        }
    } else {
        for (; i + 4u <= i1; i += 4u) {
            float32x4_t v = vmaxq_f32(vld1q_f32(p + i), veps);
            vst1q_f32(p + i, neon_log_pos_f32(v));
        }
        for (; i < i1; i++) {
            const float v = p[i] > ctx->eps ? p[i] : ctx->eps;
            p[i] = logf(v);
        }
    }
}

typedef struct mel_neon_ctx {
    const float *P;
    const float *mel; // [n_mels, K]
    float *out;
    uint32_t M;
    uint32_t N;
    uint32_t K;
} mel_neon_ctx;

static void mel_neon_part(void *vctx, uint32_t c, uint32_t chunks)
{
    const mel_neon_ctx *ctx = (const mel_neon_ctx *)vctx;
    const uint32_t r0 = (uint32_t)(((uint64_t)ctx->M * c) / chunks);
    const uint32_t r1 = (uint32_t)(((uint64_t)ctx->M * (c + 1u)) / chunks);
    const uint32_t K = ctx->K, N = ctx->N;
    for (uint32_t m = r0; m < r1; m++) {
        const float *pm = ctx->P + (size_t)m * K;
        float *om = ctx->out + (size_t)m * N;
        uint32_t n = 0u;
        for (; n + 4u <= N; n += 4u) {
            const float *w0 = ctx->mel + (size_t)(n + 0u) * K;
            const float *w1 = ctx->mel + (size_t)(n + 1u) * K;
            const float *w2 = ctx->mel + (size_t)(n + 2u) * K;
            const float *w3 = ctx->mel + (size_t)(n + 3u) * K;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
            uint32_t k = 0u;
            for (; k + 4u <= K; k += 4u) {
                float32x4_t xv = vld1q_f32(pm + k);
                a0 = vfmaq_f32(a0, xv, vld1q_f32(w0 + k));
                a1 = vfmaq_f32(a1, xv, vld1q_f32(w1 + k));
                a2 = vfmaq_f32(a2, xv, vld1q_f32(w2 + k));
                a3 = vfmaq_f32(a3, xv, vld1q_f32(w3 + k));
            }
            float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1);
            float s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
            for (; k < K; k++) {
                const float xk = pm[k];
                s0 = fmaf(xk, w0[k], s0);
                s1 = fmaf(xk, w1[k], s1);
                s2 = fmaf(xk, w2[k], s2);
                s3 = fmaf(xk, w3[k], s3);
            }
            om[n + 0u] = s0;
            om[n + 1u] = s1;
            om[n + 2u] = s2;
            om[n + 3u] = s3;
        }
        for (; n < N; n++) {
            const float *wn = ctx->mel + (size_t)n * K;
            float32x4_t a = vdupq_n_f32(0.0f);
            uint32_t k = 0u;
            for (; k + 4u <= K; k += 4u) {
                a = vfmaq_f32(a, vld1q_f32(pm + k), vld1q_f32(wn + k));
            }
            float s = vaddvq_f32(a);
            for (; k < K; k++) {
                s = fmaf(pm[k], wn[k], s);
            }
            om[n] = s;
        }
    }
}

// Cached immutable R2C CPU FFT plans (n_fft = 64..4096) & reusable scratch pool
// to eliminate per-call mmap/munmap page faults during BM_DSP_HETERO Log-Mel.
static pthread_mutex_t g_dsp_cpu_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static bm_cpu_fft *g_stft_fft_one[7];
static bm_cpu_fft *g_stft_fft_batch[7];
static float *g_mel_pool_buf[4];
static size_t g_mel_pool_cap[4];
static int g_mel_pool_count = 0;

static bm_status get_cached_stft_ffts(uint32_t n_fft, bm_cpu_fft **one_out,
                                      bm_cpu_fft **batch_out)
{
    uint32_t lg = 0u;
    while ((1u << lg) < n_fft) {
        lg++;
    }
    const uint32_t idx = lg - 6u;
    pthread_mutex_lock(&g_dsp_cpu_cache_lock);
    if (g_stft_fft_one[idx] == NULL) {
        const bm_fft_desc d1 = {1u, n_fft, 1u, 1u, BM_FFT_R2C, BM_FFT_FORWARD,
                                BM_FFT_SCALE_NONE};
        const bm_fft_desc db = {1u,        n_fft,      1u,
                                BM_DSP_STFT_BATCH_CHUNK, BM_FFT_R2C,
                                BM_FFT_FORWARD,          BM_FFT_SCALE_NONE};
        bm_cpu_fft *p1 = NULL, *pb = NULL;
        bm_status st = bm_cpu_fft_create(&d1, 1u, &p1);
        if (st == BM_OK) {
            st = bm_cpu_fft_create(&db, 1u, &pb);
        }
        if (st != BM_OK) {
            bm_cpu_fft_free(p1);
            bm_cpu_fft_free(pb);
            pthread_mutex_unlock(&g_dsp_cpu_cache_lock);
            return st;
        }
        g_stft_fft_one[idx] = p1;
        g_stft_fft_batch[idx] = pb;
    }
    *one_out = g_stft_fft_one[idx];
    *batch_out = g_stft_fft_batch[idx];
    pthread_mutex_unlock(&g_dsp_cpu_cache_lock);
    return BM_OK;
}

static float *borrow_mel_scratch(size_t need_floats, size_t *cap_out)
{
    float *buf = NULL;
    size_t cap = 0u;
    pthread_mutex_lock(&g_dsp_cpu_cache_lock);
    if (g_mel_pool_count > 0) {
        g_mel_pool_count--;
        buf = g_mel_pool_buf[g_mel_pool_count];
        cap = g_mel_pool_cap[g_mel_pool_count];
    }
    pthread_mutex_unlock(&g_dsp_cpu_cache_lock);
    if (buf == NULL || cap < need_floats) {
        free(buf);
        buf = (float *)malloc(need_floats * sizeof(float));
        cap = (buf != NULL) ? need_floats : 0u;
    }
    *cap_out = cap;
    return buf;
}

static void return_mel_scratch(float *buf, size_t cap)
{
    if (buf == NULL) {
        return;
    }
    const size_t max_cached_floats = ((size_t)32u << 20) / sizeof(float);
    pthread_mutex_lock(&g_dsp_cpu_cache_lock);
    if (cap <= max_cached_floats && g_mel_pool_count < 4) {
        g_mel_pool_buf[g_mel_pool_count] = buf;
        g_mel_pool_cap[g_mel_pool_count] = cap;
        g_mel_pool_count++;
        buf = NULL;
    }
    pthread_mutex_unlock(&g_dsp_cpu_cache_lock);
    free(buf);
}

__attribute__((destructor)) static void dsp_cpu_cache_cleanup(void)
{
    pthread_mutex_lock(&g_dsp_cpu_cache_lock);
    for (int i = 0; i < 7; i++) {
        bm_cpu_fft_free(g_stft_fft_one[i]);
        bm_cpu_fft_free(g_stft_fft_batch[i]);
        g_stft_fft_one[i] = NULL;
        g_stft_fft_batch[i] = NULL;
    }
    for (int i = 0; i < g_mel_pool_count; i++) {
        free(g_mel_pool_buf[i]);
        g_mel_pool_buf[i] = NULL;
        g_mel_pool_cap[i] = 0u;
    }
    g_mel_pool_count = 0;
    pthread_mutex_unlock(&g_dsp_cpu_cache_lock);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_dsp_logmel_slice(const bm_dsp_logmel_desc *desc, const float *x,
                        const float *mel, float *out, uint32_t f_start,
                        uint32_t f_count, uint32_t threads_req)
{
    bm_status st = bm_dsp_logmel_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (x == NULL || mel == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    uint32_t threads = 1u;
    st = resolve_threads(threads_req, &threads);
    if (st != BM_OK) {
        return st;
    }
    const bm_dsp_stft_desc *sd = &desc->stft;
    const uint32_t nf = bm_dsp_stft_num_frames(sd);
    const uint32_t total_f = sd->batch * nf;
    if (f_count == 0u || f_start > total_f || f_count > total_f - f_start) {
        return BM_ERR_ARG;
    }
    const uint32_t k_bins = (sd->n_fft >> 1) + 1u;
    const uint32_t n_mels = desc->n_mels;
    const size_t x_bytes = (size_t)sd->batch * sd->signal_len * sizeof(float);
    const size_t m_bytes = (size_t)n_mels * k_bins * sizeof(float);
    const size_t o_bytes = (size_t)total_f * n_mels * sizeof(float);
    if (ptrs_overlap(out, o_bytes, x, x_bytes) ||
        ptrs_overlap(out, o_bytes, mel, m_bytes)) {
        return BM_ERR_ARG;
    }

    const uint32_t macro =
        (f_count < BM_DSP_LOGMEL_MACRO_FRAMES) ? f_count : BM_DSP_LOGMEL_MACRO_FRAMES;
    float w_pad[BM_DSP_STFT_MAX_FFT];
    const int use_sme =
        bm_sme_present() && (macro >= 16u && n_mels >= 16u && k_bins >= 16u);
    const size_t p_elems = (size_t)macro * k_bins;
    const size_t mt_elems = use_sme ? ((size_t)k_bins * n_mels) : 0u;
    size_t scratch_cap = 0u;
    float *scratch = borrow_mel_scratch(p_elems + mt_elems, &scratch_cap);
    if (scratch == NULL) {
        return BM_ERR_MEMORY;
    }
    float *p_buf = scratch;
    float *mel_t = use_sme ? (scratch + p_elems) : NULL;

    build_stft_window(sd, w_pad);
    if (use_sme) {
        for (uint32_t m = 0u; m < n_mels; m++) {
            const float *src = mel + (size_t)m * k_bins;
            for (uint32_t k = 0u; k < k_bins; k++) {
                mel_t[(size_t)k * n_mels + m] = src[k];
            }
        }
    }

    bm_cpu_fft *fft_one = NULL, *fft_batch = NULL;
    st = get_cached_stft_ffts(sd->n_fft, &fft_one, &fft_batch);
    if (st != BM_OK) {
        return_mel_scratch(scratch, scratch_cap);
        return st;
    }

    const int is_log10 = (desc->flags & BM_DSP_LOGMEL_LOG10) ? 1 : 0;
    for (uint32_t off = 0u; off < f_count && st == BM_OK; off += macro) {
        const uint32_t cnt =
            (f_count - off < macro) ? (f_count - off) : macro;
        stft_cpu_ctx sctx = {
            .desc = sd,
            .x = x,
            .w_pad = w_pad,
            .spec_out = NULL,
            .pwr_out = p_buf,
            .fft_batch = (cnt >= BM_DSP_STFT_BATCH_CHUNK) ? fft_batch : NULL,
            .fft_one = fft_one,
            .n_frames = nf,
            .f_start = f_start + off,
            .f_count = cnt,
            .pwr_stride = k_bins,
            .err = 0,
        };
        uint32_t eff_t = (cnt < 8u) ? 1u : threads;
        uint32_t chunks = eff_t > 1u ? (eff_t * 4u) : 1u;
        if (chunks > cnt) {
            chunks = cnt;
        }
        if (chunks > BM_POOL_MAX_CHUNKS) {
            chunks = BM_POOL_MAX_CHUNKS;
        }
        bm_pool_run(stft_cpu_part, &sctx, eff_t, chunks);
        if (sctx.err != 0) {
            st = BM_ERR_MEMORY;
            break;
        }

        float *out_chunk = out + (size_t)(f_start + off) * n_mels;
        if (use_sme && cnt >= 16u) {
            st = bm_sme_sgemm(cnt, n_mels, k_bins, p_buf, mel_t, out_chunk,
                              threads);
            if (st != BM_OK) {
                break;
            }
        } else {
            mel_neon_ctx mctx = {p_buf, mel, out_chunk, cnt, n_mels, k_bins};
            bm_pool_run(mel_neon_part, &mctx, eff_t, chunks);
        }

        const size_t n_el = (size_t)cnt * n_mels;
        logmel_log_ctx lctx = {out_chunk, n_el, desc->eps, is_log10};
        uint32_t lt = (n_el < 4096u) ? 1u : threads;
        uint32_t lc = lt > 1u ? (lt * 2u) : 1u;
        if (lc > BM_POOL_MAX_CHUNKS) {
            lc = BM_POOL_MAX_CHUNKS;
        }
        bm_pool_run(logmel_log_part, &lctx, lt, lc);
    }

    return_mel_scratch(scratch, scratch_cap);
    return st;
}

bm_status bm_cpu_dsp_logmel(const bm_dsp_logmel_desc *desc, const float *x,
                            const float *mel, float *out, uint32_t threads)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t nf = bm_dsp_stft_num_frames(&desc->stft);
    if (nf == 0u) {
        return BM_ERR_ARG;
    }
    return bm_cpu_dsp_logmel_slice(desc, x, mel, out, 0u,
                                   desc->stft.batch * nf, threads);
}

// ---------------------------------------------------------------------------
// Subsystem 4: Multi-Channel 1D Cross-Correlation & Auto-Correlation
// ---------------------------------------------------------------------------

typedef struct xcorr_direct_ctx {
    const float *x;
    const float *y;
    float *partials; // [chunks, max_lag] for B==1, or direct into r for B>1
    float *r;
    uint32_t L;
    uint32_t max_lag;
    uint32_t b_start;
    uint32_t b_count;
    uint32_t xy_b_base;
} xcorr_direct_ctx;

static void xcorr_direct_span(const float *xb, const float *yb, float *dst,
                              uint32_t L, uint32_t max_lag, uint32_t t0,
                              uint32_t t1)
{
    uint32_t lag = 0u;
    for (; lag + 3u < max_lag; lag += 4u) {
        const uint32_t lim = (L - (lag + 3u) < t1) ? (L - (lag + 3u)) : t1;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
        uint32_t t = t0;
        for (; t + 4u <= lim; t += 4u) {
            float32x4_t yv = vld1q_f32(yb + t);
            a0 = vfmaq_f32(a0, vld1q_f32(xb + t + lag + 0u), yv);
            a1 = vfmaq_f32(a1, vld1q_f32(xb + t + lag + 1u), yv);
            a2 = vfmaq_f32(a2, vld1q_f32(xb + t + lag + 2u), yv);
            a3 = vfmaq_f32(a3, vld1q_f32(xb + t + lag + 3u), yv);
        }
        float s[4] = {vaddvq_f32(a0), vaddvq_f32(a1), vaddvq_f32(a2),
                      vaddvq_f32(a3)};
        for (uint32_t u = 0u; u < 4u; u++) {
            const uint32_t lu = lag + u;
            const uint32_t ulim = (L - lu < t1) ? (L - lu) : t1;
            for (uint32_t tt = t; tt < ulim; tt++) {
                s[u] = fmaf(xb[tt + lu], yb[tt], s[u]);
            }
            dst[lu] = s[u];
        }
    }
    for (; lag < max_lag; lag++) {
        const uint32_t lim = (L - lag < t1) ? (L - lag) : t1;
        float32x4_t a = vdupq_n_f32(0.0f);
        uint32_t t = t0;
        for (; t + 4u <= lim; t += 4u) {
            a = vfmaq_f32(a, vld1q_f32(xb + t + lag), vld1q_f32(yb + t));
        }
        float s = vaddvq_f32(a);
        for (; t < lim; t++) {
            s = fmaf(xb[t + lag], yb[t], s);
        }
        dst[lag] = s;
    }
}

static void xcorr_direct_part(void *vctx, uint32_t c, uint32_t chunks)
{
    const xcorr_direct_ctx *ctx = (const xcorr_direct_ctx *)vctx;
    if (ctx->partials != NULL) {
        const uint32_t b_xy = ctx->b_start - ctx->xy_b_base;
        const uint32_t t0 = (uint32_t)(((uint64_t)ctx->L * c) / chunks);
        const uint32_t t1 = (uint32_t)(((uint64_t)ctx->L * (c + 1u)) / chunks);
        float *dst = ctx->partials + (size_t)c * ctx->max_lag;
        memset(dst, 0, (size_t)ctx->max_lag * sizeof(float));
        if (t0 < t1) {
            xcorr_direct_span(ctx->x + (size_t)b_xy * ctx->L,
                              ctx->y + (size_t)b_xy * ctx->L, dst, ctx->L,
                              ctx->max_lag, t0, t1);
        }
        return;
    }
    const uint32_t b0 = (uint32_t)(((uint64_t)ctx->b_count * c) / chunks);
    const uint32_t b1 = (uint32_t)(((uint64_t)ctx->b_count * (c + 1u)) / chunks);
    for (uint32_t lb = b0; lb < b1; lb++) {
        const uint32_t b = ctx->b_start + lb;
        const uint32_t b_xy = b - ctx->xy_b_base;
        xcorr_direct_span(ctx->x + (size_t)b_xy * ctx->L,
                          ctx->y + (size_t)b_xy * ctx->L,
                          ctx->r + (size_t)b * ctx->max_lag, ctx->L,
                          ctx->max_lag, 0u, ctx->L);
    }
}

typedef struct xcorr_fft_ctx {
    const float *x;
    const float *y;
    float *r;
    bm_cpu_fft *r2c;
    bm_cpu_fft *c2r;
    uint32_t L;
    uint32_t max_lag;
    uint32_t n_fft;
    uint32_t hop;
    uint32_t is_auto;
    uint32_t b_start;
    uint32_t b_count;
    uint32_t xy_b_base;
    _Atomic int err;
} xcorr_fft_ctx;

static void xcorr_fft_part(void *vctx, uint32_t c, uint32_t chunks)
{
    xcorr_fft_ctx *ctx = (xcorr_fft_ctx *)vctx;
    const uint32_t lb0 = (uint32_t)(((uint64_t)ctx->b_count * c) / chunks);
    const uint32_t lb1 = (uint32_t)(((uint64_t)ctx->b_count * (c + 1u)) / chunks);
    if (lb0 >= lb1) {
        return;
    }
    const uint32_t n_fft = ctx->n_fft;
    const uint32_t k_bins = (n_fft >> 1) + 1u;
    const uint32_t hop = ctx->hop;
    const uint32_t n_blocks = (ctx->L + hop - 1u) / hop;
    float *ux = (float *)malloc((size_t)n_fft * 2u * sizeof(float));
    bm_cfloat *fx =
        (bm_cfloat *)malloc((size_t)k_bins * 3u * sizeof(bm_cfloat));
    if (ux == NULL || fx == NULL) {
        free(ux);
        free(fx);
        ctx->err = 1;
        return;
    }
    float *uy = ux + n_fft;
    bm_cfloat *fy = fx + k_bins;
    bm_cfloat *acc = fy + k_bins;

    for (uint32_t lb = lb0; lb < lb1; lb++) {
        const uint32_t b = ctx->b_start + lb;
        const uint32_t b_xy = b - ctx->xy_b_base;
        const float *xb = ctx->x + (size_t)b_xy * ctx->L;
        const float *yb = ctx->y + (size_t)b_xy * ctx->L;
        memset(acc, 0, (size_t)k_bins * sizeof(bm_cfloat));
        for (uint32_t m = 0u; m < n_blocks; m++) {
            const uint32_t t0 = m * hop;
            const uint32_t x_len =
                (ctx->L - t0 < n_fft) ? (ctx->L - t0) : n_fft;
            const uint32_t y_len = (ctx->L - t0 < hop) ? (ctx->L - t0) : hop;
            memcpy(ux, xb + t0, (size_t)x_len * sizeof(float));
            if (x_len < n_fft) {
                memset(ux + x_len, 0, (size_t)(n_fft - x_len) * sizeof(float));
            }
            if (bm_cpu_fft_run(ctx->r2c, ux, fx) != BM_OK) {
                ctx->err = 1;
                break;
            }
            if (ctx->is_auto && n_blocks == 1u) {
                for (uint32_t k = 0u; k < k_bins; k++) {
                    acc[k].re =
                        fmaf(fx[k].re, fx[k].re, fx[k].im * fx[k].im);
                    acc[k].im = 0.0f;
                }
            } else {
                memcpy(uy, yb + t0, (size_t)y_len * sizeof(float));
                if (y_len < n_fft) {
                    memset(uy + y_len, 0,
                           (size_t)(n_fft - y_len) * sizeof(float));
                }
                if (bm_cpu_fft_run(ctx->r2c, uy, fy) != BM_OK) {
                    ctx->err = 1;
                    break;
                }
                // acc += fx * conj(fy)
                uint32_t k = 0u;
                for (; k + 4u <= k_bins; k += 4u) {
                    float32x4x2_t xv = vld2q_f32(&fx[k].re);
                    float32x4x2_t yv = vld2q_f32(&fy[k].re);
                    float32x4x2_t av = vld2q_f32(&acc[k].re);
                    av.val[0] = vfmaq_f32(
                        vfmaq_f32(av.val[0], xv.val[0], yv.val[0]), xv.val[1],
                        yv.val[1]);
                    av.val[1] = vfmsq_f32(
                        vfmaq_f32(av.val[1], xv.val[1], yv.val[0]), xv.val[0],
                        yv.val[1]);
                    vst2q_f32(&acc[k].re, av);
                }
                for (; k < k_bins; k++) {
                    const float xr = fx[k].re, xi = fx[k].im;
                    const float yr = fy[k].re, yi = fy[k].im;
                    acc[k].re = fmaf(xr, yr, fmaf(xi, yi, acc[k].re));
                    acc[k].im = fmaf(xi, yr, fmaf(-xr, yi, acc[k].im));
                }
            }
        }
        if (ctx->err != 0) {
            break;
        }
        if (bm_cpu_fft_run(ctx->c2r, acc, ux) != BM_OK) {
            ctx->err = 1;
            break;
        }
        memcpy(ctx->r + (size_t)b * ctx->max_lag, ux,
               (size_t)ctx->max_lag * sizeof(float));
    }
    free(ux);
    free(fx);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_dsp_xcorr_slice(const bm_dsp_xcorr_desc *desc, const void *x,
                       const void *y, float *r, uint32_t b_start,
                       uint32_t b_end, uint32_t threads_req)
{
    bm_status st = bm_dsp_xcorr_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (x == NULL || r == NULL) {
        return BM_ERR_ARG;
    }
    uint32_t threads = 1u;
    st = resolve_threads(threads_req, &threads);
    if (st != BM_OK) {
        return st;
    }
    const uint32_t B = desc->batch, L = desc->signal_len;
    const uint32_t max_lag = desc->max_lag;
    if (b_start >= b_end || b_end > B) {
        return BM_ERR_ARG;
    }
    const void *y_eff = (y != NULL) ? y : x;
    const int is_auto = (y_eff == x);
    const size_t eb = dsp_elem_bytes(desc->dtype);
    const size_t x_bytes = (size_t)B * L * eb;
    const size_t r_bytes = (size_t)B * max_lag * sizeof(float);
    if (ptrs_overlap(r, r_bytes, x, x_bytes) ||
        ptrs_overlap(r, r_bytes, y_eff, x_bytes)) {
        return BM_ERR_ARG;
    }

    const uint32_t b_count = b_end - b_start;
    float *x_stage = NULL, *y_stage = NULL;
    const float *x_f32 = (const float *)x;
    const float *y_f32 = (const float *)y_eff;
    uint32_t xy_b_base = 0u;
    if (desc->dtype == BM_DSP_F16) {
        x_stage = (float *)malloc((size_t)b_count * L * sizeof(float));
        if (x_stage == NULL) {
            return BM_ERR_MEMORY;
        }
        convert_f16_to_f32((const uint16_t *)x + (size_t)b_start * L, x_stage,
                           (size_t)b_count * L);
        x_f32 = x_stage;
        xy_b_base = b_start;
        if (is_auto) {
            y_f32 = x_f32;
        } else {
            y_stage = (float *)malloc((size_t)b_count * L * sizeof(float));
            if (y_stage == NULL) {
                free(x_stage);
                return BM_ERR_MEMORY;
            }
            convert_f16_to_f32((const uint16_t *)y_eff + (size_t)b_start * L,
                               y_stage, (size_t)b_count * L);
            y_f32 = y_stage;
        }
    }

    if (max_lag <= BM_DSP_XCORR_DIRECT_MAX_LAG || L < 512u) {
        if (b_count == 1u && L >= 8192u && threads > 1u) {
            uint32_t chunks = threads;
            if (chunks > BM_POOL_MAX_CHUNKS) {
                chunks = BM_POOL_MAX_CHUNKS;
            }
            float *parts =
                (float *)calloc((size_t)chunks * max_lag, sizeof(float));
            if (parts == NULL) {
                free(x_stage);
                free(y_stage);
                return BM_ERR_MEMORY;
            }
            xcorr_direct_ctx ctx = {x_f32,   y_f32, parts,   r,        L,
                                    max_lag, b_start, 1u,    xy_b_base};
            bm_pool_run(xcorr_direct_part, &ctx, threads, chunks);
            float *rb = r + (size_t)b_start * max_lag;
            for (uint32_t lag = 0u; lag < max_lag; lag++) {
                float s = 0.0f;
                for (uint32_t c = 0u; c < chunks; c++) {
                    s += parts[(size_t)c * max_lag + lag];
                }
                rb[lag] = s;
            }
            free(parts);
        } else {
            xcorr_direct_ctx ctx = {x_f32,   y_f32, NULL,    r,        L,
                                    max_lag, b_start, b_count, xy_b_base};
            uint32_t eff_t = (b_count <= 1u) ? 1u : threads;
            uint32_t chunks = (b_count < eff_t) ? b_count : eff_t;
            bm_pool_run(xcorr_direct_part, &ctx, eff_t, chunks);
        }
    } else {
        // Exact FFT-based cross-correlation: single full FFT when
        // L + max_lag - 1 <= BM_FFT_MAX_1D and either max_lag > 4096 or L <= 4*max_lag,
        // else blocked overlap-save FFT correlation (exact, L2-resident, supports any L!).
        uint64_t full_need = (uint64_t)L + (uint64_t)max_lag - 1ull;
        uint32_t n_fft = 0u, hop = 0u;
        if (full_need <= BM_FFT_MAX_1D &&
            (max_lag > 4096u || L <= 4u * max_lag)) {
            n_fft = next_pow2_u32((uint32_t)full_need);
            if (n_fft < BM_FFT_MIN_1D) {
                n_fft = BM_FFT_MIN_1D;
            }
            hop = L;
        } else {
            uint64_t n2 = (uint64_t)next_pow2_u32(max_lag) * 2ull;
            if (n2 < 512ull) {
                n2 = 512ull;
            }
            if (n2 > BM_FFT_MAX_1D) {
                n2 = BM_FFT_MAX_1D;
            }
            n_fft = (uint32_t)n2;
            hop = n_fft - max_lag + 1u;
            if (hop == 0u) {
                free(x_stage);
                free(y_stage);
                return BM_ERR_UNSUPPORTED;
            }
        }
        const uint32_t fft_t = (b_count == 1u) ? threads : 1u;
        const bm_fft_desc d_r2c = {1u, n_fft, 1u, 1u, BM_FFT_R2C,
                                   BM_FFT_FORWARD, BM_FFT_SCALE_NONE};
        const bm_fft_desc d_c2r = {1u, n_fft, 1u, 1u, BM_FFT_C2R,
                                   BM_FFT_INVERSE, BM_FFT_SCALE_INV_N};
        bm_cpu_fft *r2c = NULL, *c2r = NULL;
        st = bm_cpu_fft_create(&d_r2c, fft_t, &r2c);
        if (st == BM_OK) {
            st = bm_cpu_fft_create(&d_c2r, fft_t, &c2r);
        }
        if (st == BM_OK) {
            xcorr_fft_ctx ctx = {x_f32,   y_f32, r, r2c,     c2r,
                                 L,       max_lag, n_fft, hop, (uint32_t)is_auto,
                                 b_start, b_count, xy_b_base, 0};
            if (b_count == 1u) {
                xcorr_fft_part(&ctx, 0u, 1u);
            } else {
                uint32_t chunks = (b_count < threads) ? b_count : threads;
                if (chunks > BM_POOL_MAX_CHUNKS) {
                    chunks = BM_POOL_MAX_CHUNKS;
                }
                bm_pool_run(xcorr_fft_part, &ctx, threads, chunks);
            }
            if (ctx.err != 0) {
                st = BM_ERR_MEMORY;
            }
        }
        bm_cpu_fft_free(r2c);
        bm_cpu_fft_free(c2r);
    }

    free(x_stage);
    free(y_stage);
    return st;
}

bm_status bm_cpu_dsp_xcorr(const bm_dsp_xcorr_desc *desc, const void *x,
                           const void *y, float *r, uint32_t threads)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    return bm_cpu_dsp_xcorr_slice(desc, x, y, r, 0u, desc->batch, threads);
}
