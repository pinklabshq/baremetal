// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/mlops.h>

#include "linalg_pool.h"

#define MLOPS_PAR_BYTES_MEM (131072u)
#define MLOPS_PAR_BYTES_EXP (65536u)
#define MLOPS_STACK_F32 (4096u)
#define MLOPS_ROPE_STACK (2048u)

static pthread_once_t p_cores_once = PTHREAD_ONCE_INIT;
static uint32_t cached_p_cores = 1u;

static void detect_p_cores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_MLOPS_MAX_THREADS) {
        cores = BM_MLOPS_MAX_THREADS;
    }
    cached_p_cores = cores;
}

static uint32_t get_p_cores(void)
{
    pthread_once(&p_cores_once, detect_p_cores);
    return cached_p_cores;
}

static int valid_dtype(bm_mlops_dtype dtype)
{
    return dtype == BM_MLOPS_F32 || dtype == BM_MLOPS_F16 ||
           dtype == BM_MLOPS_BF16;
}

size_t bm_mlops_dtype_bytes(bm_mlops_dtype dtype)
{
    switch (dtype) {
    case BM_MLOPS_F32:
        return 4u;
    case BM_MLOPS_F16:
    case BM_MLOPS_BF16:
        return 2u;
    default:
        return 0u;
    }
}

static int mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0u && b > UINT64_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static uint32_t pick_threads(uint32_t requested, uint64_t work_bytes,
                             uint64_t threshold_bytes, uint64_t items)
{
    if (items <= 1u || requested == 1u) {
        return 1u;
    }
    uint32_t t;
    if (requested == 0u) {
        if (work_bytes < threshold_bytes) {
            return 1u;
        }
        t = get_p_cores();
    } else {
        uint32_t max_t = get_p_cores();
        t = requested < max_t ? requested : max_t;
    }
    if ((uint64_t)t > items) {
        t = (uint32_t)items;
    }
    if (t > BM_POOL_MAX_CHUNKS) {
        t = BM_POOL_MAX_CHUNKS;
    }
    return t > 0u ? t : 1u;
}

static uint32_t pick_chunks(uint32_t threads, uint64_t items,
                            uint64_t work_bytes)
{
    if (threads <= 1u) {
        return 1u;
    }
    uint32_t chunks = threads;
    if (work_bytes >= (uint64_t)threads * (1024u << 10)) {
        chunks = threads * 4u;
    } else if (work_bytes >= (uint64_t)threads * (256u << 10)) {
        chunks = threads * 2u;
    }
    if (chunks > BM_POOL_MAX_CHUNKS) {
        chunks = BM_POOL_MAX_CHUNKS;
    }
    if ((uint64_t)chunks > items) {
        chunks = (uint32_t)items;
    }
    return chunks;
}

// ---------------------------------------------------------------------------
// Scalar and NEON FP16 / BF16 conversions (strict IEEE-754 ties-to-even)
// ---------------------------------------------------------------------------

static inline float f16_u16_to_f32(uint16_t bits)
{
    float16_t h;
    memcpy(&h, &bits, sizeof h);
    return (float)h;
}

static inline uint16_t f32_to_f16_u16(float v)
{
    float16_t h = (float16_t)v;
    uint16_t bits;
    memcpy(&bits, &h, sizeof bits);
    return bits;
}

static inline float bf16_u16_to_f32(uint16_t bits)
{
    uint32_t u = (uint32_t)bits << 16;
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static inline uint16_t f32_to_bf16_u16(float v)
{
    uint32_t u;
    memcpy(&u, &v, sizeof u);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

static inline void load8_f16_to_f32(const uint16_t *p, float32x4_t *v0,
                                    float32x4_t *v1)
{
    float16x8_t h = vld1q_f16((const float16_t *)p);
    *v0 = vcvt_f32_f16(vget_low_f16(h));
    *v1 = vcvt_f32_f16(vget_high_f16(h));
}

static inline void store8_f32_to_f16(uint16_t *p, float32x4_t v0,
                                     float32x4_t v1)
{
    float16x8_t h = vcombine_f16(vcvt_f16_f32(v0), vcvt_f16_f32(v1));
    vst1q_f16((float16_t *)p, h);
}

static inline void load8_bf16_to_f32(const uint16_t *p, float32x4_t *v0,
                                     float32x4_t *v1)
{
    uint16x8_t b = vld1q_u16(p);
    *v0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16));
    *v1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b), 16));
}

static inline uint16x4_t cvt4_f32_to_bf16(float32x4_t v)
{
    uint32x4_t u = vreinterpretq_u32_f32(v);
    uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1u));
    uint32x4_t bias = vaddq_u32(vdupq_n_u32(0x7FFFu), lsb);
    uint32x4_t r = vaddq_u32(u, bias);
    uint32x4_t is_nan = vcgtq_u32(vandq_u32(u, vdupq_n_u32(0x7FFFFFFFu)),
                                  vdupq_n_u32(0x7F800000u));
    uint32x4_t qnan = vorrq_u32(u, vdupq_n_u32(0x00400000u));
    r = vbslq_u32(is_nan, qnan, r);
    return vshrn_n_u32(r, 16);
}

static inline void store8_f32_to_bf16(uint16_t *p, float32x4_t v0,
                                      float32x4_t v1)
{
    uint16x8_t b = vcombine_u16(cvt4_f32_to_bf16(v0), cvt4_f32_to_bf16(v1));
    vst1q_u16(p, b);
}

static inline float load1_as_f32(const void *base, size_t idx,
                                 bm_mlops_dtype dtype)
{
    if (dtype == BM_MLOPS_F32) {
        return ((const float *)base)[idx];
    }
    if (dtype == BM_MLOPS_F16) {
        return f16_u16_to_f32(((const uint16_t *)base)[idx]);
    }
    return bf16_u16_to_f32(((const uint16_t *)base)[idx]);
}

static inline void store1_from_f32(void *base, size_t idx, float v,
                                   bm_mlops_dtype dtype)
{
    if (dtype == BM_MLOPS_F32) {
        ((float *)base)[idx] = v;
    } else if (dtype == BM_MLOPS_F16) {
        ((uint16_t *)base)[idx] = f32_to_f16_u16(v);
    } else {
        ((uint16_t *)base)[idx] = f32_to_bf16_u16(v);
    }
}

// ---------------------------------------------------------------------------
// Fast NEON expf: Cody-Waite range reduction + degree-6 Estrin polynomial.
// Max error <= 1 ULP across [-87, +88] with split-exponent subnormal handling.
// ---------------------------------------------------------------------------

static inline float32x4_t neon_expf4(float32x4_t x)
{
    const float32x4_t lo = vdupq_n_f32(-104.0f);
    const float32x4_t hi = vdupq_n_f32(88.72283935546875f);
    x = vmaxq_f32(vminq_f32(x, hi), lo);

    const float32x4_t inv_ln2 = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187045e-6f);

    float32x4_t n = vrndnq_f32(vmulq_f32(x, inv_ln2));
    float32x4_t r = vfmsq_f32(x, n, ln2_hi);
    r = vfmsq_f32(r, n, ln2_lo);

    const float32x4_t c1 = vdupq_n_f32(1.0f);
    const float32x4_t c2 = vdupq_n_f32(0.5f);
    const float32x4_t c3 = vdupq_n_f32(0.1666666716337204f);
    const float32x4_t c4 = vdupq_n_f32(0.0416666641831398f);
    const float32x4_t c5 = vdupq_n_f32(0.0083333672955632f);
    const float32x4_t c6 = vdupq_n_f32(0.0013889660825953f);

    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t p01 = vfmaq_f32(c1, r, c1);
    float32x4_t p23 = vfmaq_f32(c2, r, c3);
    float32x4_t p45 = vfmaq_f32(c4, r, c5);
    float32x4_t poly = vfmaq_f32(p45, r2, c6);
    poly = vfmaq_f32(p23, r2, poly);
    poly = vfmaq_f32(p01, r2, poly);

    int32x4_t ni = vcvtq_s32_f32(n);
    int32x4_t n1 = vshrq_n_s32(ni, 1);
    int32x4_t n2 = vsubq_s32(ni, n1);
    float32x4_t s1 = vreinterpretq_f32_s32(
        vshlq_n_s32(vaddq_s32(n1, vdupq_n_s32(127)), 23));
    float32x4_t s2 = vreinterpretq_f32_s32(
        vshlq_n_s32(vaddq_s32(n2, vdupq_n_s32(127)), 23));
    return vmulq_f32(vmulq_f32(poly, s1), s2);
}

// ---------------------------------------------------------------------------
// 1. RMSNorm
// ---------------------------------------------------------------------------

static void rmsnorm_row_f32(const float *x, const float *w, float *out,
                            uint32_t dim, float eps)
{
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    uint32_t j = 0u;
    for (; j + 16u <= dim; j += 16u) {
        float32x4_t v0 = vld1q_f32(x + j);
        float32x4_t v1 = vld1q_f32(x + j + 4u);
        float32x4_t v2 = vld1q_f32(x + j + 8u);
        float32x4_t v3 = vld1q_f32(x + j + 12u);
        a0 = vfmaq_f32(a0, v0, v0);
        a1 = vfmaq_f32(a1, v1, v1);
        a2 = vfmaq_f32(a2, v2, v2);
        a3 = vfmaq_f32(a3, v3, v3);
    }
    for (; j + 4u <= dim; j += 4u) {
        float32x4_t v0 = vld1q_f32(x + j);
        a0 = vfmaq_f32(a0, v0, v0);
    }
    float ss = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; j < dim; j++) {
        ss += x[j] * x[j];
    }
    float inv = 1.0f / sqrtf(ss / (float)dim + eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    j = 0u;
    for (; j + 16u <= dim; j += 16u) {
        float32x4_t x0 = vmulq_f32(vld1q_f32(x + j), vinv);
        float32x4_t x1 = vmulq_f32(vld1q_f32(x + j + 4u), vinv);
        float32x4_t x2 = vmulq_f32(vld1q_f32(x + j + 8u), vinv);
        float32x4_t x3 = vmulq_f32(vld1q_f32(x + j + 12u), vinv);
        vst1q_f32(out + j, vmulq_f32(x0, vld1q_f32(w + j)));
        vst1q_f32(out + j + 4u, vmulq_f32(x1, vld1q_f32(w + j + 4u)));
        vst1q_f32(out + j + 8u, vmulq_f32(x2, vld1q_f32(w + j + 8u)));
        vst1q_f32(out + j + 12u, vmulq_f32(x3, vld1q_f32(w + j + 12u)));
    }
    for (; j + 4u <= dim; j += 4u) {
        float32x4_t x0 = vmulq_f32(vld1q_f32(x + j), vinv);
        vst1q_f32(out + j, vmulq_f32(x0, vld1q_f32(w + j)));
    }
    for (; j < dim; j++) {
        out[j] = x[j] * inv * w[j];
    }
}

static void rmsnorm_row_f16(const uint16_t *x, const uint16_t *w, uint16_t *out,
                            uint32_t dim, float eps)
{
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    uint32_t j = 0u;
    for (; j + 16u <= dim; j += 16u) {
        float32x4_t v0, v1, v2, v3;
        load8_f16_to_f32(x + j, &v0, &v1);
        load8_f16_to_f32(x + j + 8u, &v2, &v3);
        a0 = vfmaq_f32(a0, v0, v0);
        a1 = vfmaq_f32(a1, v1, v1);
        a2 = vfmaq_f32(a2, v2, v2);
        a3 = vfmaq_f32(a3, v3, v3);
    }
    for (; j + 8u <= dim; j += 8u) {
        float32x4_t v0, v1;
        load8_f16_to_f32(x + j, &v0, &v1);
        a0 = vfmaq_f32(a0, v0, v0);
        a1 = vfmaq_f32(a1, v1, v1);
    }
    float ss = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; j < dim; j++) {
        float v = f16_u16_to_f32(x[j]);
        ss += v * v;
    }
    float inv = 1.0f / sqrtf(ss / (float)dim + eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    j = 0u;
    for (; j + 8u <= dim; j += 8u) {
        float32x4_t x0, x1, w0, w1;
        load8_f16_to_f32(x + j, &x0, &x1);
        load8_f16_to_f32(w + j, &w0, &w1);
        store8_f32_to_f16(out + j, vmulq_f32(vmulq_f32(x0, vinv), w0),
                          vmulq_f32(vmulq_f32(x1, vinv), w1));
    }
    for (; j < dim; j++) {
        float y = f16_u16_to_f32(x[j]) * inv * f16_u16_to_f32(w[j]);
        out[j] = f32_to_f16_u16(y);
    }
}

static void rmsnorm_row_bf16(const uint16_t *x, const uint16_t *w,
                             uint16_t *out, uint32_t dim, float eps)
{
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    uint32_t j = 0u;
    for (; j + 16u <= dim; j += 16u) {
        float32x4_t v0, v1, v2, v3;
        load8_bf16_to_f32(x + j, &v0, &v1);
        load8_bf16_to_f32(x + j + 8u, &v2, &v3);
        a0 = vfmaq_f32(a0, v0, v0);
        a1 = vfmaq_f32(a1, v1, v1);
        a2 = vfmaq_f32(a2, v2, v2);
        a3 = vfmaq_f32(a3, v3, v3);
    }
    for (; j + 8u <= dim; j += 8u) {
        float32x4_t v0, v1;
        load8_bf16_to_f32(x + j, &v0, &v1);
        a0 = vfmaq_f32(a0, v0, v0);
        a1 = vfmaq_f32(a1, v1, v1);
    }
    float ss = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; j < dim; j++) {
        float v = bf16_u16_to_f32(x[j]);
        ss += v * v;
    }
    float inv = 1.0f / sqrtf(ss / (float)dim + eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    j = 0u;
    for (; j + 8u <= dim; j += 8u) {
        float32x4_t x0, x1, w0, w1;
        load8_bf16_to_f32(x + j, &x0, &x1);
        load8_bf16_to_f32(w + j, &w0, &w1);
        store8_f32_to_bf16(out + j, vmulq_f32(vmulq_f32(x0, vinv), w0),
                           vmulq_f32(vmulq_f32(x1, vinv), w1));
    }
    for (; j < dim; j++) {
        float y = bf16_u16_to_f32(x[j]) * inv * bf16_u16_to_f32(w[j]);
        out[j] = f32_to_bf16_u16(y);
    }
}

typedef struct rmsnorm_ctx {
    const void *x;
    const void *w;
    void *out;
    uint32_t rows;
    uint32_t dim;
    float eps;
    bm_mlops_dtype dtype;
} rmsnorm_ctx;

static void rmsnorm_chunk(void *raw, uint32_t index, uint32_t chunks)
{
    const rmsnorm_ctx *c = raw;
    uint32_t r0 = (uint32_t)(((uint64_t)c->rows * index) / chunks);
    uint32_t r1 = (uint32_t)(((uint64_t)c->rows * (index + 1u)) / chunks);
    size_t stride = (size_t)c->dim;
    if (c->dtype == BM_MLOPS_F32) {
        const float *xp = c->x;
        const float *wp = c->w;
        float *yp = c->out;
        for (uint32_t r = r0; r < r1; r++) {
            rmsnorm_row_f32(xp + (size_t)r * stride, wp,
                            yp + (size_t)r * stride, c->dim, c->eps);
        }
    } else if (c->dtype == BM_MLOPS_F16) {
        const uint16_t *xp = c->x;
        const uint16_t *wp = c->w;
        uint16_t *yp = c->out;
        for (uint32_t r = r0; r < r1; r++) {
            rmsnorm_row_f16(xp + (size_t)r * stride, wp,
                            yp + (size_t)r * stride, c->dim, c->eps);
        }
    } else {
        const uint16_t *xp = c->x;
        const uint16_t *wp = c->w;
        uint16_t *yp = c->out;
        for (uint32_t r = r0; r < r1; r++) {
            rmsnorm_row_bf16(xp + (size_t)r * stride, wp,
                             yp + (size_t)r * stride, c->dim, c->eps);
        }
    }
}

typedef struct rmsnorm_1row_f32_ctx {
    const float *x;
    const float *w;
    float *out;
    uint32_t dim;
    float inv;
    float slice_ss[BM_POOL_MAX_CHUNKS];
} rmsnorm_1row_f32_ctx;

static void rmsnorm_1row_f32_pass1(void *raw, uint32_t index, uint32_t chunks)
{
    rmsnorm_1row_f32_ctx *c = raw;
    uint32_t lo = (uint32_t)(((uint64_t)c->dim * index) / chunks);
    uint32_t hi = (uint32_t)(((uint64_t)c->dim * (index + 1u)) / chunks);
    const float *x = c->x;
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    uint32_t j = lo;
    for (; j + 16u <= hi; j += 16u) {
        float32x4_t v0 = vld1q_f32(x + j);
        float32x4_t v1 = vld1q_f32(x + j + 4u);
        float32x4_t v2 = vld1q_f32(x + j + 8u);
        float32x4_t v3 = vld1q_f32(x + j + 12u);
        a0 = vfmaq_f32(a0, v0, v0);
        a1 = vfmaq_f32(a1, v1, v1);
        a2 = vfmaq_f32(a2, v2, v2);
        a3 = vfmaq_f32(a3, v3, v3);
    }
    for (; j + 4u <= hi; j += 4u) {
        float32x4_t v0 = vld1q_f32(x + j);
        a0 = vfmaq_f32(a0, v0, v0);
    }
    float ss = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; j < hi; j++) {
        ss += x[j] * x[j];
    }
    c->slice_ss[index] = ss;
}

static void rmsnorm_1row_f32_pass2(void *raw, uint32_t index, uint32_t chunks)
{
    const rmsnorm_1row_f32_ctx *c = raw;
    uint32_t lo = (uint32_t)(((uint64_t)c->dim * index) / chunks);
    uint32_t hi = (uint32_t)(((uint64_t)c->dim * (index + 1u)) / chunks);
    const float *x = c->x;
    const float *w = c->w;
    float *out = c->out;
    float inv = c->inv;
    float32x4_t vinv = vdupq_n_f32(inv);
    uint32_t j = lo;
    for (; j + 16u <= hi; j += 16u) {
        vst1q_f32(out + j,
                  vmulq_f32(vmulq_f32(vld1q_f32(x + j), vinv), vld1q_f32(w + j)));
        vst1q_f32(out + j + 4u,
                  vmulq_f32(vmulq_f32(vld1q_f32(x + j + 4u), vinv),
                            vld1q_f32(w + j + 4u)));
        vst1q_f32(out + j + 8u,
                  vmulq_f32(vmulq_f32(vld1q_f32(x + j + 8u), vinv),
                            vld1q_f32(w + j + 8u)));
        vst1q_f32(out + j + 12u,
                  vmulq_f32(vmulq_f32(vld1q_f32(x + j + 12u), vinv),
                            vld1q_f32(w + j + 12u)));
    }
    for (; j + 4u <= hi; j += 4u) {
        vst1q_f32(out + j,
                  vmulq_f32(vmulq_f32(vld1q_f32(x + j), vinv), vld1q_f32(w + j)));
    }
    for (; j < hi; j++) {
        out[j] = x[j] * inv * w[j];
    }
}

bm_status bm_cpu_rmsnorm(const void *x, const void *weight, void *out,
                         uint32_t rows, uint32_t dim, float eps,
                         bm_mlops_dtype dtype, uint32_t threads)
{
    if (x == NULL || weight == NULL || out == NULL || rows == 0u || dim == 0u ||
        !isfinite(eps) || eps < 0.0f || !valid_dtype(dtype) ||
        threads > BM_MLOPS_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    uint64_t elems = 0u, bytes = 0u;
    size_t eb = bm_mlops_dtype_bytes(dtype);
    if (mul_u64_ovf(rows, dim, &elems) || mul_u64_ovf(elems, eb, &bytes)) {
        return BM_ERR_ARG;
    }
    uint64_t work = bytes <= UINT64_MAX / 2u ? bytes * 2u : UINT64_MAX;
    if (dtype == BM_MLOPS_F32 && rows <= 2u && dim >= 32768u && threads != 1u) {
        uint32_t t =
            pick_threads(threads, work, MLOPS_PAR_BYTES_MEM, dim / 4096u);
        if (t > 1u) {
            const float *xp = x;
            float *yp = out;
            for (uint32_t r = 0u; r < rows; r++) {
                rmsnorm_1row_f32_ctx rc;
                rc.x = xp + (size_t)r * dim;
                rc.w = weight;
                rc.out = yp + (size_t)r * dim;
                rc.dim = dim;
                rc.inv = 0.0f;
                bm_pool_run(rmsnorm_1row_f32_pass1, &rc, t, t);
                float ss = 0.0f;
                for (uint32_t i = 0u; i < t; i++) {
                    ss += rc.slice_ss[i];
                }
                rc.inv = 1.0f / sqrtf(ss / (float)dim + eps);
                bm_pool_run(rmsnorm_1row_f32_pass2, &rc, t, t);
            }
            return BM_OK;
        }
    }
    rmsnorm_ctx ctx = {x, weight, out, rows, dim, eps, dtype};
    uint32_t t = pick_threads(threads, work, MLOPS_PAR_BYTES_MEM, rows);
    if (t <= 1u) {
        rmsnorm_chunk(&ctx, 0u, 1u);
    } else {
        uint32_t chunks = pick_chunks(t, rows, work);
        bm_pool_run(rmsnorm_chunk, &ctx, t, chunks);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 2. Fused Residual + RMSNorm
// ---------------------------------------------------------------------------

static void res_rmsnorm_row_f32(const float *x, const float *res,
                                const float *w, float *res_out, float *norm_out,
                                uint32_t dim, float eps)
{
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    uint32_t j = 0u;
    for (; j + 16u <= dim; j += 16u) {
        float32x4_t s0 = vaddq_f32(vld1q_f32(x + j), vld1q_f32(res + j));
        float32x4_t s1 =
            vaddq_f32(vld1q_f32(x + j + 4u), vld1q_f32(res + j + 4u));
        float32x4_t s2 =
            vaddq_f32(vld1q_f32(x + j + 8u), vld1q_f32(res + j + 8u));
        float32x4_t s3 =
            vaddq_f32(vld1q_f32(x + j + 12u), vld1q_f32(res + j + 12u));
        vst1q_f32(res_out + j, s0);
        vst1q_f32(res_out + j + 4u, s1);
        vst1q_f32(res_out + j + 8u, s2);
        vst1q_f32(res_out + j + 12u, s3);
        a0 = vfmaq_f32(a0, s0, s0);
        a1 = vfmaq_f32(a1, s1, s1);
        a2 = vfmaq_f32(a2, s2, s2);
        a3 = vfmaq_f32(a3, s3, s3);
    }
    for (; j + 4u <= dim; j += 4u) {
        float32x4_t s0 = vaddq_f32(vld1q_f32(x + j), vld1q_f32(res + j));
        vst1q_f32(res_out + j, s0);
        a0 = vfmaq_f32(a0, s0, s0);
    }
    float ss = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; j < dim; j++) {
        float s = x[j] + res[j];
        res_out[j] = s;
        ss += s * s;
    }
    float inv = 1.0f / sqrtf(ss / (float)dim + eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    j = 0u;
    for (; j + 16u <= dim; j += 16u) {
        float32x4_t r0 = vmulq_f32(vld1q_f32(res_out + j), vinv);
        float32x4_t r1 = vmulq_f32(vld1q_f32(res_out + j + 4u), vinv);
        float32x4_t r2 = vmulq_f32(vld1q_f32(res_out + j + 8u), vinv);
        float32x4_t r3 = vmulq_f32(vld1q_f32(res_out + j + 12u), vinv);
        vst1q_f32(norm_out + j, vmulq_f32(r0, vld1q_f32(w + j)));
        vst1q_f32(norm_out + j + 4u, vmulq_f32(r1, vld1q_f32(w + j + 4u)));
        vst1q_f32(norm_out + j + 8u, vmulq_f32(r2, vld1q_f32(w + j + 8u)));
        vst1q_f32(norm_out + j + 12u, vmulq_f32(r3, vld1q_f32(w + j + 12u)));
    }
    for (; j + 4u <= dim; j += 4u) {
        float32x4_t r0 = vmulq_f32(vld1q_f32(res_out + j), vinv);
        vst1q_f32(norm_out + j, vmulq_f32(r0, vld1q_f32(w + j)));
    }
    for (; j < dim; j++) {
        norm_out[j] = res_out[j] * inv * w[j];
    }
}

static void res_rmsnorm_row_f16(const uint16_t *x, const uint16_t *res,
                                const uint16_t *w, uint16_t *res_out,
                                uint16_t *norm_out, uint32_t dim, float eps)
{
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    uint32_t j = 0u;
    for (; j + 8u <= dim; j += 8u) {
        float32x4_t x0, x1, r0, r1;
        load8_f16_to_f32(x + j, &x0, &x1);
        load8_f16_to_f32(res + j, &r0, &r1);
        float32x4_t s0 = vaddq_f32(x0, r0);
        float32x4_t s1 = vaddq_f32(x1, r1);
        float16x4_t h0 = vcvt_f16_f32(s0);
        float16x4_t h1 = vcvt_f16_f32(s1);
        vst1q_f16((float16_t *)(res_out + j), vcombine_f16(h0, h1));
        float32x4_t q0 = vcvt_f32_f16(h0);
        float32x4_t q1 = vcvt_f32_f16(h1);
        a0 = vfmaq_f32(a0, q0, q0);
        a1 = vfmaq_f32(a1, q1, q1);
    }
    float ss = vaddvq_f32(vaddq_f32(a0, a1));
    for (; j < dim; j++) {
        uint16_t rh = f32_to_f16_u16(f16_u16_to_f32(x[j]) +
                                     f16_u16_to_f32(res[j]));
        res_out[j] = rh;
        float q = f16_u16_to_f32(rh);
        ss += q * q;
    }
    float inv = 1.0f / sqrtf(ss / (float)dim + eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    j = 0u;
    for (; j + 8u <= dim; j += 8u) {
        float32x4_t r0, r1, w0, w1;
        load8_f16_to_f32(res_out + j, &r0, &r1);
        load8_f16_to_f32(w + j, &w0, &w1);
        store8_f32_to_f16(norm_out + j, vmulq_f32(vmulq_f32(r0, vinv), w0),
                          vmulq_f32(vmulq_f32(r1, vinv), w1));
    }
    for (; j < dim; j++) {
        float y = f16_u16_to_f32(res_out[j]) * inv * f16_u16_to_f32(w[j]);
        norm_out[j] = f32_to_f16_u16(y);
    }
}

static void res_rmsnorm_row_bf16(const uint16_t *x, const uint16_t *res,
                                 const uint16_t *w, uint16_t *res_out,
                                 uint16_t *norm_out, uint32_t dim, float eps)
{
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    uint32_t j = 0u;
    for (; j + 8u <= dim; j += 8u) {
        float32x4_t x0, x1, r0, r1;
        load8_bf16_to_f32(x + j, &x0, &x1);
        load8_bf16_to_f32(res + j, &r0, &r1);
        uint16x4_t b0 = cvt4_f32_to_bf16(vaddq_f32(x0, r0));
        uint16x4_t b1 = cvt4_f32_to_bf16(vaddq_f32(x1, r1));
        vst1q_u16(res_out + j, vcombine_u16(b0, b1));
        float32x4_t q0 = vreinterpretq_f32_u32(vshll_n_u16(b0, 16));
        float32x4_t q1 = vreinterpretq_f32_u32(vshll_n_u16(b1, 16));
        a0 = vfmaq_f32(a0, q0, q0);
        a1 = vfmaq_f32(a1, q1, q1);
    }
    float ss = vaddvq_f32(vaddq_f32(a0, a1));
    for (; j < dim; j++) {
        uint16_t rb = f32_to_bf16_u16(bf16_u16_to_f32(x[j]) +
                                      bf16_u16_to_f32(res[j]));
        res_out[j] = rb;
        float q = bf16_u16_to_f32(rb);
        ss += q * q;
    }
    float inv = 1.0f / sqrtf(ss / (float)dim + eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    j = 0u;
    for (; j + 8u <= dim; j += 8u) {
        float32x4_t r0, r1, w0, w1;
        load8_bf16_to_f32(res_out + j, &r0, &r1);
        load8_bf16_to_f32(w + j, &w0, &w1);
        store8_f32_to_bf16(norm_out + j, vmulq_f32(vmulq_f32(r0, vinv), w0),
                           vmulq_f32(vmulq_f32(r1, vinv), w1));
    }
    for (; j < dim; j++) {
        float y = bf16_u16_to_f32(res_out[j]) * inv * bf16_u16_to_f32(w[j]);
        norm_out[j] = f32_to_bf16_u16(y);
    }
}

typedef struct res_rmsnorm_ctx {
    const void *x;
    const void *res;
    const void *w;
    void *res_out;
    void *norm_out;
    uint32_t rows;
    uint32_t dim;
    float eps;
    bm_mlops_dtype dtype;
} res_rmsnorm_ctx;

static void res_rmsnorm_chunk(void *raw, uint32_t index, uint32_t chunks)
{
    const res_rmsnorm_ctx *c = raw;
    uint32_t r0 = (uint32_t)(((uint64_t)c->rows * index) / chunks);
    uint32_t r1 = (uint32_t)(((uint64_t)c->rows * (index + 1u)) / chunks);
    size_t stride = (size_t)c->dim;
    if (c->dtype == BM_MLOPS_F32) {
        const float *xp = c->x;
        const float *rp = c->res;
        const float *wp = c->w;
        float *rop = c->res_out;
        float *nop = c->norm_out;
        for (uint32_t r = r0; r < r1; r++) {
            size_t off = (size_t)r * stride;
            res_rmsnorm_row_f32(xp + off, rp + off, wp, rop + off, nop + off,
                                c->dim, c->eps);
        }
    } else if (c->dtype == BM_MLOPS_F16) {
        const uint16_t *xp = c->x;
        const uint16_t *rp = c->res;
        const uint16_t *wp = c->w;
        uint16_t *rop = c->res_out;
        uint16_t *nop = c->norm_out;
        for (uint32_t r = r0; r < r1; r++) {
            size_t off = (size_t)r * stride;
            res_rmsnorm_row_f16(xp + off, rp + off, wp, rop + off, nop + off,
                                c->dim, c->eps);
        }
    } else {
        const uint16_t *xp = c->x;
        const uint16_t *rp = c->res;
        const uint16_t *wp = c->w;
        uint16_t *rop = c->res_out;
        uint16_t *nop = c->norm_out;
        for (uint32_t r = r0; r < r1; r++) {
            size_t off = (size_t)r * stride;
            res_rmsnorm_row_bf16(xp + off, rp + off, wp, rop + off, nop + off,
                                 c->dim, c->eps);
        }
    }
}

bm_status bm_cpu_res_rmsnorm(const void *x, const void *residual,
                             const void *weight, void *res_out, void *norm_out,
                             uint32_t rows, uint32_t dim, float eps,
                             bm_mlops_dtype dtype, uint32_t threads)
{
    if (x == NULL || residual == NULL || weight == NULL || res_out == NULL ||
        norm_out == NULL || res_out == norm_out || rows == 0u || dim == 0u ||
        !isfinite(eps) || eps < 0.0f || !valid_dtype(dtype) ||
        threads > BM_MLOPS_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    uint64_t elems = 0u, bytes = 0u;
    size_t eb = bm_mlops_dtype_bytes(dtype);
    if (mul_u64_ovf(rows, dim, &elems) || mul_u64_ovf(elems, eb, &bytes)) {
        return BM_ERR_ARG;
    }
    res_rmsnorm_ctx ctx = {x,    residual, weight, res_out, norm_out,
                           rows, dim,      eps,    dtype};
    uint64_t work = bytes <= UINT64_MAX / 4u ? bytes * 4u : UINT64_MAX;
    uint32_t t = pick_threads(threads, work, MLOPS_PAR_BYTES_MEM, rows);
    if (t <= 1u) {
        res_rmsnorm_chunk(&ctx, 0u, 1u);
    } else {
        uint32_t chunks = pick_chunks(t, rows, work);
        bm_pool_run(res_rmsnorm_chunk, &ctx, t, chunks);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 3. LayerNorm (two-pass centered variance in strict float32)
// ---------------------------------------------------------------------------

static void layernorm_row_f32(const float *x, const float *w, const float *b,
                              float *out, uint32_t dim, float eps)
{
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f);
    float32x4_t s3 = vdupq_n_f32(0.0f);
    uint32_t j = 0u;
    for (; j + 16u <= dim; j += 16u) {
        s0 = vaddq_f32(s0, vld1q_f32(x + j));
        s1 = vaddq_f32(s1, vld1q_f32(x + j + 4u));
        s2 = vaddq_f32(s2, vld1q_f32(x + j + 8u));
        s3 = vaddq_f32(s3, vld1q_f32(x + j + 12u));
    }
    for (; j + 4u <= dim; j += 4u) {
        s0 = vaddq_f32(s0, vld1q_f32(x + j));
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; j < dim; j++) {
        sum += x[j];
    }
    float mean = sum / (float)dim;
    float32x4_t vmean = vdupq_n_f32(mean);

    float32x4_t v0 = vdupq_n_f32(0.0f);
    float32x4_t v1 = vdupq_n_f32(0.0f);
    float32x4_t v2 = vdupq_n_f32(0.0f);
    float32x4_t v3 = vdupq_n_f32(0.0f);
    j = 0u;
    for (; j + 16u <= dim; j += 16u) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(x + j), vmean);
        float32x4_t d1 = vsubq_f32(vld1q_f32(x + j + 4u), vmean);
        float32x4_t d2 = vsubq_f32(vld1q_f32(x + j + 8u), vmean);
        float32x4_t d3 = vsubq_f32(vld1q_f32(x + j + 12u), vmean);
        v0 = vfmaq_f32(v0, d0, d0);
        v1 = vfmaq_f32(v1, d1, d1);
        v2 = vfmaq_f32(v2, d2, d2);
        v3 = vfmaq_f32(v3, d3, d3);
    }
    for (; j + 4u <= dim; j += 4u) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(x + j), vmean);
        v0 = vfmaq_f32(v0, d0, d0);
    }
    float var_sum = vaddvq_f32(vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3)));
    for (; j < dim; j++) {
        float d = x[j] - mean;
        var_sum += d * d;
    }
    float inv = 1.0f / sqrtf(var_sum / (float)dim + eps);
    float32x4_t vinv = vdupq_n_f32(inv);

    j = 0u;
    for (; j + 4u <= dim; j += 4u) {
        float32x4_t y = vmulq_f32(vsubq_f32(vld1q_f32(x + j), vmean), vinv);
        if (w != NULL) {
            y = vmulq_f32(y, vld1q_f32(w + j));
        }
        if (b != NULL) {
            y = vaddq_f32(y, vld1q_f32(b + j));
        }
        vst1q_f32(out + j, y);
    }
    for (; j < dim; j++) {
        float y = (x[j] - mean) * inv;
        if (w != NULL) {
            y *= w[j];
        }
        if (b != NULL) {
            y += b[j];
        }
        out[j] = y;
    }
}

static void layernorm_row_16(const uint16_t *x, const uint16_t *w,
                             const uint16_t *b, uint16_t *out, uint32_t dim,
                             float eps, int is_bf16)
{
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    uint32_t j = 0u;
    for (; j + 8u <= dim; j += 8u) {
        float32x4_t x0, x1;
        if (is_bf16) {
            load8_bf16_to_f32(x + j, &x0, &x1);
        } else {
            load8_f16_to_f32(x + j, &x0, &x1);
        }
        s0 = vaddq_f32(s0, x0);
        s1 = vaddq_f32(s1, x1);
    }
    float sum = vaddvq_f32(vaddq_f32(s0, s1));
    for (; j < dim; j++) {
        sum += is_bf16 ? bf16_u16_to_f32(x[j]) : f16_u16_to_f32(x[j]);
    }
    float mean = sum / (float)dim;
    float32x4_t vmean = vdupq_n_f32(mean);

    float32x4_t v0 = vdupq_n_f32(0.0f);
    float32x4_t v1 = vdupq_n_f32(0.0f);
    j = 0u;
    for (; j + 8u <= dim; j += 8u) {
        float32x4_t x0, x1;
        if (is_bf16) {
            load8_bf16_to_f32(x + j, &x0, &x1);
        } else {
            load8_f16_to_f32(x + j, &x0, &x1);
        }
        float32x4_t d0 = vsubq_f32(x0, vmean);
        float32x4_t d1 = vsubq_f32(x1, vmean);
        v0 = vfmaq_f32(v0, d0, d0);
        v1 = vfmaq_f32(v1, d1, d1);
    }
    float var_sum = vaddvq_f32(vaddq_f32(v0, v1));
    for (; j < dim; j++) {
        float d =
            (is_bf16 ? bf16_u16_to_f32(x[j]) : f16_u16_to_f32(x[j])) - mean;
        var_sum += d * d;
    }
    float inv = 1.0f / sqrtf(var_sum / (float)dim + eps);
    float32x4_t vinv = vdupq_n_f32(inv);

    j = 0u;
    for (; j + 8u <= dim; j += 8u) {
        float32x4_t x0, x1;
        if (is_bf16) {
            load8_bf16_to_f32(x + j, &x0, &x1);
        } else {
            load8_f16_to_f32(x + j, &x0, &x1);
        }
        float32x4_t y0 = vmulq_f32(vsubq_f32(x0, vmean), vinv);
        float32x4_t y1 = vmulq_f32(vsubq_f32(x1, vmean), vinv);
        if (w != NULL) {
            float32x4_t w0, w1;
            if (is_bf16) {
                load8_bf16_to_f32(w + j, &w0, &w1);
            } else {
                load8_f16_to_f32(w + j, &w0, &w1);
            }
            y0 = vmulq_f32(y0, w0);
            y1 = vmulq_f32(y1, w1);
        }
        if (b != NULL) {
            float32x4_t b0, b1;
            if (is_bf16) {
                load8_bf16_to_f32(b + j, &b0, &b1);
            } else {
                load8_f16_to_f32(b + j, &b0, &b1);
            }
            y0 = vaddq_f32(y0, b0);
            y1 = vaddq_f32(y1, b1);
        }
        if (is_bf16) {
            store8_f32_to_bf16(out + j, y0, y1);
        } else {
            store8_f32_to_f16(out + j, y0, y1);
        }
    }
    for (; j < dim; j++) {
        float xv = is_bf16 ? bf16_u16_to_f32(x[j]) : f16_u16_to_f32(x[j]);
        float y = (xv - mean) * inv;
        if (w != NULL) {
            y *= is_bf16 ? bf16_u16_to_f32(w[j]) : f16_u16_to_f32(w[j]);
        }
        if (b != NULL) {
            y += is_bf16 ? bf16_u16_to_f32(b[j]) : f16_u16_to_f32(b[j]);
        }
        out[j] = is_bf16 ? f32_to_bf16_u16(y) : f32_to_f16_u16(y);
    }
}

typedef struct layernorm_ctx {
    const void *x;
    const void *w;
    const void *b;
    void *out;
    uint32_t rows;
    uint32_t dim;
    float eps;
    bm_mlops_dtype dtype;
} layernorm_ctx;

static void layernorm_chunk(void *raw, uint32_t index, uint32_t chunks)
{
    const layernorm_ctx *c = raw;
    uint32_t r0 = (uint32_t)(((uint64_t)c->rows * index) / chunks);
    uint32_t r1 = (uint32_t)(((uint64_t)c->rows * (index + 1u)) / chunks);
    size_t stride = (size_t)c->dim;
    if (c->dtype == BM_MLOPS_F32) {
        const float *xp = c->x;
        float *yp = c->out;
        for (uint32_t r = r0; r < r1; r++) {
            layernorm_row_f32(xp + (size_t)r * stride, c->w, c->b,
                              yp + (size_t)r * stride, c->dim, c->eps);
        }
    } else {
        int is_bf16 = c->dtype == BM_MLOPS_BF16;
        const uint16_t *xp = c->x;
        uint16_t *yp = c->out;
        for (uint32_t r = r0; r < r1; r++) {
            layernorm_row_16(xp + (size_t)r * stride, c->w, c->b,
                             yp + (size_t)r * stride, c->dim, c->eps, is_bf16);
        }
    }
}

bm_status bm_cpu_layernorm(const void *x, const void *weight, const void *bias,
                           void *out, uint32_t rows, uint32_t dim, float eps,
                           bm_mlops_dtype dtype, uint32_t threads)
{
    if (x == NULL || out == NULL || rows == 0u || dim == 0u || !isfinite(eps) ||
        eps < 0.0f || !valid_dtype(dtype) || threads > BM_MLOPS_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    uint64_t elems = 0u, bytes = 0u;
    size_t eb = bm_mlops_dtype_bytes(dtype);
    if (mul_u64_ovf(rows, dim, &elems) || mul_u64_ovf(elems, eb, &bytes)) {
        return BM_ERR_ARG;
    }
    layernorm_ctx ctx = {x, weight, bias, out, rows, dim, eps, dtype};
    uint64_t work = bytes <= UINT64_MAX / 2u ? bytes * 2u : UINT64_MAX;
    uint32_t t = pick_threads(threads, work, MLOPS_PAR_BYTES_MEM, rows);
    if (t <= 1u) {
        layernorm_chunk(&ctx, 0u, 1u);
    } else {
        uint32_t chunks = pick_chunks(t, rows, work);
        bm_pool_run(layernorm_chunk, &ctx, t, chunks);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 4. Row-wise Softmax (single-row parallel slice rescaling + multi-row pool)
// ---------------------------------------------------------------------------

static void softmax_row_f32(const float *x, float *out, uint32_t dim)
{
    float32x4_t m0 = vdupq_n_f32(-INFINITY);
    float32x4_t m1 = vdupq_n_f32(-INFINITY);
    float32x4_t m2 = vdupq_n_f32(-INFINITY);
    float32x4_t m3 = vdupq_n_f32(-INFINITY);
    uint32_t j = 0u;
    for (; j + 16u <= dim; j += 16u) {
        m0 = vmaxq_f32(m0, vld1q_f32(x + j));
        m1 = vmaxq_f32(m1, vld1q_f32(x + j + 4u));
        m2 = vmaxq_f32(m2, vld1q_f32(x + j + 8u));
        m3 = vmaxq_f32(m3, vld1q_f32(x + j + 12u));
    }
    for (; j + 4u <= dim; j += 4u) {
        m0 = vmaxq_f32(m0, vld1q_f32(x + j));
    }
    float row_max =
        vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    for (; j < dim; j++) {
        if (x[j] > row_max) {
            row_max = x[j];
        }
    }

    float32x4_t vmax = vdupq_n_f32(row_max);
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    j = 0u;
    for (; j + 8u <= dim; j += 8u) {
        float32x4_t e0 = neon_expf4(vsubq_f32(vld1q_f32(x + j), vmax));
        float32x4_t e1 = neon_expf4(vsubq_f32(vld1q_f32(x + j + 4u), vmax));
        vst1q_f32(out + j, e0);
        vst1q_f32(out + j + 4u, e1);
        s0 = vaddq_f32(s0, e0);
        s1 = vaddq_f32(s1, e1);
    }
    for (; j + 4u <= dim; j += 4u) {
        float32x4_t e0 = neon_expf4(vsubq_f32(vld1q_f32(x + j), vmax));
        vst1q_f32(out + j, e0);
        s0 = vaddq_f32(s0, e0);
    }
    float sum = vaddvq_f32(vaddq_f32(s0, s1));
    for (; j < dim; j++) {
        float e = expf(x[j] - row_max);
        out[j] = e;
        sum += e;
    }

    float inv = 1.0f / sum;
    float32x4_t vinv = vdupq_n_f32(inv);
    j = 0u;
    for (; j + 16u <= dim; j += 16u) {
        vst1q_f32(out + j, vmulq_f32(vld1q_f32(out + j), vinv));
        vst1q_f32(out + j + 4u, vmulq_f32(vld1q_f32(out + j + 4u), vinv));
        vst1q_f32(out + j + 8u, vmulq_f32(vld1q_f32(out + j + 8u), vinv));
        vst1q_f32(out + j + 12u, vmulq_f32(vld1q_f32(out + j + 12u), vinv));
    }
    for (; j + 4u <= dim; j += 4u) {
        vst1q_f32(out + j, vmulq_f32(vld1q_f32(out + j), vinv));
    }
    for (; j < dim; j++) {
        out[j] *= inv;
    }
}

static void softmax_row_16(const uint16_t *x, uint16_t *out, uint32_t dim,
                           int is_bf16)
{
    float32x4_t m0 = vdupq_n_f32(-INFINITY);
    float32x4_t m1 = vdupq_n_f32(-INFINITY);
    uint32_t j = 0u;
    for (; j + 8u <= dim; j += 8u) {
        float32x4_t x0, x1;
        if (is_bf16) {
            load8_bf16_to_f32(x + j, &x0, &x1);
        } else {
            load8_f16_to_f32(x + j, &x0, &x1);
        }
        m0 = vmaxq_f32(m0, x0);
        m1 = vmaxq_f32(m1, x1);
    }
    float row_max = vmaxvq_f32(vmaxq_f32(m0, m1));
    for (; j < dim; j++) {
        float v = is_bf16 ? bf16_u16_to_f32(x[j]) : f16_u16_to_f32(x[j]);
        if (v > row_max) {
            row_max = v;
        }
    }

    float32x4_t vmax = vdupq_n_f32(row_max);
    if (dim <= MLOPS_STACK_F32) {
        float tmp[MLOPS_STACK_F32];
        float32x4_t s0 = vdupq_n_f32(0.0f);
        float32x4_t s1 = vdupq_n_f32(0.0f);
        j = 0u;
        for (; j + 8u <= dim; j += 8u) {
            float32x4_t x0, x1;
            if (is_bf16) {
                load8_bf16_to_f32(x + j, &x0, &x1);
            } else {
                load8_f16_to_f32(x + j, &x0, &x1);
            }
            float32x4_t e0 = neon_expf4(vsubq_f32(x0, vmax));
            float32x4_t e1 = neon_expf4(vsubq_f32(x1, vmax));
            vst1q_f32(tmp + j, e0);
            vst1q_f32(tmp + j + 4u, e1);
            s0 = vaddq_f32(s0, e0);
            s1 = vaddq_f32(s1, e1);
        }
        float sum = vaddvq_f32(vaddq_f32(s0, s1));
        for (; j < dim; j++) {
            float v = is_bf16 ? bf16_u16_to_f32(x[j]) : f16_u16_to_f32(x[j]);
            float e = expf(v - row_max);
            tmp[j] = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        float32x4_t vinv = vdupq_n_f32(inv);
        j = 0u;
        for (; j + 8u <= dim; j += 8u) {
            float32x4_t y0 = vmulq_f32(vld1q_f32(tmp + j), vinv);
            float32x4_t y1 = vmulq_f32(vld1q_f32(tmp + j + 4u), vinv);
            if (is_bf16) {
                store8_f32_to_bf16(out + j, y0, y1);
            } else {
                store8_f32_to_f16(out + j, y0, y1);
            }
        }
        for (; j < dim; j++) {
            float y = tmp[j] * inv;
            out[j] = is_bf16 ? f32_to_bf16_u16(y) : f32_to_f16_u16(y);
        }
        return;
    }

    // Large-dim FP16/BF16: streaming pass 2 sum + pass 3 write (zero alloc).
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    j = 0u;
    for (; j + 8u <= dim; j += 8u) {
        float32x4_t x0, x1;
        if (is_bf16) {
            load8_bf16_to_f32(x + j, &x0, &x1);
        } else {
            load8_f16_to_f32(x + j, &x0, &x1);
        }
        s0 = vaddq_f32(s0, neon_expf4(vsubq_f32(x0, vmax)));
        s1 = vaddq_f32(s1, neon_expf4(vsubq_f32(x1, vmax)));
    }
    float sum = vaddvq_f32(vaddq_f32(s0, s1));
    for (; j < dim; j++) {
        float v = is_bf16 ? bf16_u16_to_f32(x[j]) : f16_u16_to_f32(x[j]);
        sum += expf(v - row_max);
    }
    float inv = 1.0f / sum;
    float32x4_t vinv = vdupq_n_f32(inv);
    j = 0u;
    for (; j + 8u <= dim; j += 8u) {
        float32x4_t x0, x1;
        if (is_bf16) {
            load8_bf16_to_f32(x + j, &x0, &x1);
        } else {
            load8_f16_to_f32(x + j, &x0, &x1);
        }
        float32x4_t y0 = vmulq_f32(neon_expf4(vsubq_f32(x0, vmax)), vinv);
        float32x4_t y1 = vmulq_f32(neon_expf4(vsubq_f32(x1, vmax)), vinv);
        if (is_bf16) {
            store8_f32_to_bf16(out + j, y0, y1);
        } else {
            store8_f32_to_f16(out + j, y0, y1);
        }
    }
    for (; j < dim; j++) {
        float v = is_bf16 ? bf16_u16_to_f32(x[j]) : f16_u16_to_f32(x[j]);
        float y = expf(v - row_max) * inv;
        out[j] = is_bf16 ? f32_to_bf16_u16(y) : f32_to_f16_u16(y);
    }
}

// Parallel single-row FP32 softmax: each chunk computes its local max, writes
// exp(x - local_max) into its disjoint slice of out (safe when out == x),
// and records (local_max, local_sum). Pass 2 rescales every slice by
// exp(local_max - global_max) / global_sum so expf runs only once per element.
typedef struct softmax_1row_f32_ctx {
    const float *x;
    float *out;
    uint32_t dim;
    float slice_max[BM_POOL_MAX_CHUNKS];
    float slice_sum[BM_POOL_MAX_CHUNKS];
    float slice_scale[BM_POOL_MAX_CHUNKS];
} softmax_1row_f32_ctx;

static void softmax_1row_f32_pass1(void *raw, uint32_t index, uint32_t chunks)
{
    softmax_1row_f32_ctx *c = raw;
    uint32_t lo = (uint32_t)(((uint64_t)c->dim * index) / chunks);
    uint32_t hi = (uint32_t)(((uint64_t)c->dim * (index + 1u)) / chunks);
    const float *x = c->x;
    float *out = c->out;
    float32x4_t m0 = vdupq_n_f32(-INFINITY);
    float32x4_t m1 = vdupq_n_f32(-INFINITY);
    uint32_t j = lo;
    for (; j + 8u <= hi; j += 8u) {
        m0 = vmaxq_f32(m0, vld1q_f32(x + j));
        m1 = vmaxq_f32(m1, vld1q_f32(x + j + 4u));
    }
    float lmax = vmaxvq_f32(vmaxq_f32(m0, m1));
    for (; j < hi; j++) {
        if (x[j] > lmax) {
            lmax = x[j];
        }
    }
    float32x4_t vm = vdupq_n_f32(lmax);
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    j = lo;
    for (; j + 8u <= hi; j += 8u) {
        float32x4_t e0 = neon_expf4(vsubq_f32(vld1q_f32(x + j), vm));
        float32x4_t e1 = neon_expf4(vsubq_f32(vld1q_f32(x + j + 4u), vm));
        vst1q_f32(out + j, e0);
        vst1q_f32(out + j + 4u, e1);
        s0 = vaddq_f32(s0, e0);
        s1 = vaddq_f32(s1, e1);
    }
    float lsum = vaddvq_f32(vaddq_f32(s0, s1));
    for (; j < hi; j++) {
        float e = expf(x[j] - lmax);
        out[j] = e;
        lsum += e;
    }
    c->slice_max[index] = lmax;
    c->slice_sum[index] = lsum;
}

static void softmax_1row_f32_pass2(void *raw, uint32_t index, uint32_t chunks)
{
    softmax_1row_f32_ctx *c = raw;
    uint32_t lo = (uint32_t)(((uint64_t)c->dim * index) / chunks);
    uint32_t hi = (uint32_t)(((uint64_t)c->dim * (index + 1u)) / chunks);
    float sc = c->slice_scale[index];
    float32x4_t vsc = vdupq_n_f32(sc);
    float *out = c->out;
    uint32_t j = lo;
    for (; j + 16u <= hi; j += 16u) {
        vst1q_f32(out + j, vmulq_f32(vld1q_f32(out + j), vsc));
        vst1q_f32(out + j + 4u, vmulq_f32(vld1q_f32(out + j + 4u), vsc));
        vst1q_f32(out + j + 8u, vmulq_f32(vld1q_f32(out + j + 8u), vsc));
        vst1q_f32(out + j + 12u, vmulq_f32(vld1q_f32(out + j + 12u), vsc));
    }
    for (; j + 4u <= hi; j += 4u) {
        vst1q_f32(out + j, vmulq_f32(vld1q_f32(out + j), vsc));
    }
    for (; j < hi; j++) {
        out[j] *= sc;
    }
}

typedef struct softmax_ctx {
    const void *x;
    void *out;
    uint32_t rows;
    uint32_t dim;
    bm_mlops_dtype dtype;
} softmax_ctx;

static void softmax_chunk(void *raw, uint32_t index, uint32_t chunks)
{
    const softmax_ctx *c = raw;
    uint32_t r0 = (uint32_t)(((uint64_t)c->rows * index) / chunks);
    uint32_t r1 = (uint32_t)(((uint64_t)c->rows * (index + 1u)) / chunks);
    size_t stride = (size_t)c->dim;
    if (c->dtype == BM_MLOPS_F32) {
        const float *xp = c->x;
        float *yp = c->out;
        for (uint32_t r = r0; r < r1; r++) {
            softmax_row_f32(xp + (size_t)r * stride, yp + (size_t)r * stride,
                            c->dim);
        }
    } else {
        int is_bf16 = c->dtype == BM_MLOPS_BF16;
        const uint16_t *xp = c->x;
        uint16_t *yp = c->out;
        for (uint32_t r = r0; r < r1; r++) {
            softmax_row_16(xp + (size_t)r * stride, yp + (size_t)r * stride,
                           c->dim, is_bf16);
        }
    }
}

bm_status bm_cpu_softmax(const void *x, void *out, uint32_t rows, uint32_t dim,
                         bm_mlops_dtype dtype, uint32_t threads)
{
    if (x == NULL || out == NULL || rows == 0u || dim == 0u ||
        !valid_dtype(dtype) || threads > BM_MLOPS_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    uint64_t elems = 0u, bytes = 0u;
    size_t eb = bm_mlops_dtype_bytes(dtype);
    if (mul_u64_ovf(rows, dim, &elems) || mul_u64_ovf(elems, eb, &bytes)) {
        return BM_ERR_ARG;
    }
    uint64_t work = bytes <= UINT64_MAX / 2u ? bytes * 2u : UINT64_MAX;

    // Single-row (or very few rows) large-vocab FP32 fast path: split dim
    // across P-cores so 1x32000 and 1x128256 run across all performance cores.
    if (dtype == BM_MLOPS_F32 && rows <= 4u && dim >= 8192u && threads != 1u) {
        uint32_t t = pick_threads(threads, work, MLOPS_PAR_BYTES_EXP,
                                  dim / 1024u);
        if (t > 1u) {
            const float *xp = x;
            float *yp = out;
            for (uint32_t r = 0u; r < rows; r++) {
                softmax_1row_f32_ctx sc;
                sc.x = xp + (size_t)r * dim;
                sc.out = yp + (size_t)r * dim;
                sc.dim = dim;
                bm_pool_run(softmax_1row_f32_pass1, &sc, t, t);
                float gmax = -INFINITY;
                for (uint32_t i = 0u; i < t; i++) {
                    if (sc.slice_max[i] > gmax) {
                        gmax = sc.slice_max[i];
                    }
                }
                float gsum = 0.0f;
                for (uint32_t i = 0u; i < t; i++) {
                    float factor = expf(sc.slice_max[i] - gmax);
                    sc.slice_scale[i] = factor;
                    gsum += sc.slice_sum[i] * factor;
                }
                float inv = 1.0f / gsum;
                for (uint32_t i = 0u; i < t; i++) {
                    sc.slice_scale[i] *= inv;
                }
                bm_pool_run(softmax_1row_f32_pass2, &sc, t, t);
            }
            return BM_OK;
        }
    }

    softmax_ctx ctx = {x, out, rows, dim, dtype};
    uint32_t t = pick_threads(threads, work, MLOPS_PAR_BYTES_EXP, rows);
    if (t <= 1u) {
        softmax_chunk(&ctx, 0u, 1u);
    } else {
        uint32_t chunks = pick_chunks(t, rows, work);
        bm_pool_run(softmax_chunk, &ctx, t, chunks);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 5. RoPE and Fused Q+K RoPE
// ---------------------------------------------------------------------------

static void rope_apply_vec_half_f32(const float *x, float *out,
                                    const float *cos_row, const float *sin_row,
                                    uint32_t half_d)
{
    uint32_t j = 0u;
    for (; j + 4u <= half_d; j += 4u) {
        float32x4_t x0 = vld1q_f32(x + j);
        float32x4_t x1 = vld1q_f32(x + half_d + j);
        float32x4_t cv = vld1q_f32(cos_row + j);
        float32x4_t sv = vld1q_f32(sin_row + j);
        float32x4_t y0 = vfmsq_f32(vmulq_f32(x0, cv), x1, sv);
        float32x4_t y1 = vfmaq_f32(vmulq_f32(x1, cv), x0, sv);
        vst1q_f32(out + j, y0);
        vst1q_f32(out + half_d + j, y1);
    }
    for (; j < half_d; j++) {
        float x0 = x[j];
        float x1 = x[half_d + j];
        float cv = cos_row[j];
        float sv = sin_row[j];
        out[j] = x0 * cv - x1 * sv;
        out[half_d + j] = x1 * cv + x0 * sv;
    }
}

static void rope_apply_vec_inter_f32(const float *x, float *out,
                                     const float *cos_row, const float *sin_row,
                                     uint32_t half_d)
{
    uint32_t j = 0u;
    for (; j + 4u <= half_d; j += 4u) {
        float32x4x2_t pair = vld2q_f32(x + 2u * j);
        float32x4_t cv = vld1q_f32(cos_row + j);
        float32x4_t sv = vld1q_f32(sin_row + j);
        float32x4x2_t res;
        res.val[0] = vfmsq_f32(vmulq_f32(pair.val[0], cv), pair.val[1], sv);
        res.val[1] = vfmaq_f32(vmulq_f32(pair.val[1], cv), pair.val[0], sv);
        vst2q_f32(out + 2u * j, res);
    }
    for (; j < half_d; j++) {
        float x0 = x[2u * j];
        float x1 = x[2u * j + 1u];
        float cv = cos_row[j];
        float sv = sin_row[j];
        out[2u * j] = x0 * cv - x1 * sv;
        out[2u * j + 1u] = x1 * cv + x0 * sv;
    }
}

static void rope_apply_vec_16(const uint16_t *x, uint16_t *out,
                              const float *cos_row, const float *sin_row,
                              uint32_t half_d, bm_rope_layout layout,
                              int is_bf16)
{
    if (layout == BM_ROPE_HALF_SPLIT) {
        uint32_t j = 0u;
        for (; j + 8u <= half_d; j += 8u) {
            float32x4_t a0, a1, b0, b1;
            if (is_bf16) {
                load8_bf16_to_f32(x + j, &a0, &a1);
                load8_bf16_to_f32(x + half_d + j, &b0, &b1);
            } else {
                load8_f16_to_f32(x + j, &a0, &a1);
                load8_f16_to_f32(x + half_d + j, &b0, &b1);
            }
            float32x4_t c0 = vld1q_f32(cos_row + j);
            float32x4_t c1 = vld1q_f32(cos_row + j + 4u);
            float32x4_t s0 = vld1q_f32(sin_row + j);
            float32x4_t s1 = vld1q_f32(sin_row + j + 4u);
            float32x4_t y00 = vfmsq_f32(vmulq_f32(a0, c0), b0, s0);
            float32x4_t y01 = vfmsq_f32(vmulq_f32(a1, c1), b1, s1);
            float32x4_t y10 = vfmaq_f32(vmulq_f32(b0, c0), a0, s0);
            float32x4_t y11 = vfmaq_f32(vmulq_f32(b1, c1), a1, s1);
            if (is_bf16) {
                store8_f32_to_bf16(out + j, y00, y01);
                store8_f32_to_bf16(out + half_d + j, y10, y11);
            } else {
                store8_f32_to_f16(out + j, y00, y01);
                store8_f32_to_f16(out + half_d + j, y10, y11);
            }
        }
        for (; j < half_d; j++) {
            float x0 = is_bf16 ? bf16_u16_to_f32(x[j]) : f16_u16_to_f32(x[j]);
            float x1 = is_bf16 ? bf16_u16_to_f32(x[half_d + j])
                               : f16_u16_to_f32(x[half_d + j]);
            float cv = cos_row[j];
            float sv = sin_row[j];
            float y0 = x0 * cv - x1 * sv;
            float y1 = x1 * cv + x0 * sv;
            out[j] = is_bf16 ? f32_to_bf16_u16(y0) : f32_to_f16_u16(y0);
            out[half_d + j] =
                is_bf16 ? f32_to_bf16_u16(y1) : f32_to_f16_u16(y1);
        }
    } else {
        uint32_t j = 0u;
        for (; j + 4u <= half_d; j += 4u) {
            uint16x4x2_t pair = vld2_u16(x + 2u * j);
            float32x4_t x0, x1;
            if (is_bf16) {
                x0 = vreinterpretq_f32_u32(vshll_n_u16(pair.val[0], 16));
                x1 = vreinterpretq_f32_u32(vshll_n_u16(pair.val[1], 16));
            } else {
                x0 = vcvt_f32_f16(vreinterpret_f16_u16(pair.val[0]));
                x1 = vcvt_f32_f16(vreinterpret_f16_u16(pair.val[1]));
            }
            float32x4_t cv = vld1q_f32(cos_row + j);
            float32x4_t sv = vld1q_f32(sin_row + j);
            float32x4_t y0 = vfmsq_f32(vmulq_f32(x0, cv), x1, sv);
            float32x4_t y1 = vfmaq_f32(vmulq_f32(x1, cv), x0, sv);
            uint16x4x2_t res;
            if (is_bf16) {
                res.val[0] = cvt4_f32_to_bf16(y0);
                res.val[1] = cvt4_f32_to_bf16(y1);
            } else {
                res.val[0] = vreinterpret_u16_f16(vcvt_f16_f32(y0));
                res.val[1] = vreinterpret_u16_f16(vcvt_f16_f32(y1));
            }
            vst2_u16(out + 2u * j, res);
        }
        for (; j < half_d; j++) {
            float x0 = is_bf16 ? bf16_u16_to_f32(x[2u * j])
                               : f16_u16_to_f32(x[2u * j]);
            float x1 = is_bf16 ? bf16_u16_to_f32(x[2u * j + 1u])
                               : f16_u16_to_f32(x[2u * j + 1u]);
            float cv = cos_row[j];
            float sv = sin_row[j];
            float y0 = x0 * cv - x1 * sv;
            float y1 = x1 * cv + x0 * sv;
            out[2u * j] = is_bf16 ? f32_to_bf16_u16(y0) : f32_to_f16_u16(y0);
            out[2u * j + 1u] =
                is_bf16 ? f32_to_bf16_u16(y1) : f32_to_f16_u16(y1);
        }
    }
}

static void rope_apply_vec(const void *x, void *out, const float *cos_row,
                           const float *sin_row, uint32_t half_d,
                           bm_rope_layout layout, bm_mlops_dtype dtype)
{
    if (dtype == BM_MLOPS_F32) {
        if (layout == BM_ROPE_HALF_SPLIT) {
            rope_apply_vec_half_f32(x, out, cos_row, sin_row, half_d);
        } else {
            rope_apply_vec_inter_f32(x, out, cos_row, sin_row, half_d);
        }
    } else {
        rope_apply_vec_16(x, out, cos_row, sin_row, half_d, layout,
                          dtype == BM_MLOPS_BF16);
    }
}

typedef struct rope_ctx {
    const void *q_in;
    const void *k_in;
    void *q_out;
    void *k_out;
    const float *cos_table;
    const float *sin_table;
    const float *inv_freq;
    uint32_t batch;
    uint32_t heads_q;
    uint32_t heads_kv;
    uint32_t seq_len;
    uint32_t head_dim;
    uint32_t pos_offset;
    bm_rope_layout layout;
    bm_mlops_dtype dtype;
} rope_ctx;

// When precomputed tables exist, split over total (b, h, s) contiguous rows.
static void rope_table_chunk(void *raw, uint32_t index, uint32_t chunks)
{
    const rope_ctx *c = raw;
    uint32_t half_d = c->head_dim / 2u;
    size_t eb = bm_mlops_dtype_bytes(c->dtype);
    size_t row_bytes = (size_t)c->head_dim * eb;
    uint64_t q_rows = (uint64_t)c->batch * c->heads_q * c->seq_len;
    uint64_t k_rows = (uint64_t)c->batch * c->heads_kv * c->seq_len;
    uint64_t total = q_rows + k_rows;
    uint64_t i0 = (total * index) / chunks;
    uint64_t i1 = (total * (index + 1u)) / chunks;

    for (uint64_t idx = i0; idx < i1; idx++) {
        uint64_t local;
        const uint8_t *src;
        uint8_t *dst;
        if (idx < q_rows) {
            local = idx;
            src = (const uint8_t *)c->q_in + local * row_bytes;
            dst = (uint8_t *)c->q_out + local * row_bytes;
        } else {
            local = idx - q_rows;
            src = (const uint8_t *)c->k_in + local * row_bytes;
            dst = (uint8_t *)c->k_out + local * row_bytes;
        }
        uint32_t s = (uint32_t)(local % c->seq_len);
        size_t pos_off = (size_t)((uint64_t)c->pos_offset + s) * half_d;
        rope_apply_vec(src, dst, c->cos_table + pos_off,
                       c->sin_table + pos_off, half_d, c->layout, c->dtype);
    }
}

// When computing cos/sin on the fly, split across sequence positions s so
// sinf/cosf runs once per (pos, j) and is reused across all B * (Hq + Hkv).
static void rope_onthefly_chunk(void *raw, uint32_t index, uint32_t chunks)
{
    const rope_ctx *c = raw;
    uint32_t half_d = c->head_dim / 2u;
    size_t eb = bm_mlops_dtype_bytes(c->dtype);
    size_t row_bytes = (size_t)c->head_dim * eb;
    uint32_t s0 = (uint32_t)(((uint64_t)c->seq_len * index) / chunks);
    uint32_t s1 = (uint32_t)(((uint64_t)c->seq_len * (index + 1u)) / chunks);

    float cos_stack[MLOPS_ROPE_STACK];
    float sin_stack[MLOPS_ROPE_STACK];
    float *cos_buf = cos_stack;
    float *sin_buf = sin_stack;
    float *heap_buf = NULL;
    if (half_d > MLOPS_ROPE_STACK) {
        heap_buf = malloc((size_t)half_d * 2u * sizeof(float));
        if (heap_buf == NULL) {
            return;
        }
        cos_buf = heap_buf;
        sin_buf = heap_buf + half_d;
    }

    for (uint32_t s = s0; s < s1; s++) {
        float pos = (float)((uint64_t)c->pos_offset + s);
        for (uint32_t j = 0u; j < half_d; j++) {
            float angle = pos * c->inv_freq[j];
            cos_buf[j] = cosf(angle);
            sin_buf[j] = sinf(angle);
        }
        for (uint32_t b = 0u; b < c->batch; b++) {
            for (uint32_t h = 0u; h < c->heads_q; h++) {
                uint64_t row =
                    ((uint64_t)b * c->heads_q + h) * c->seq_len + s;
                rope_apply_vec((const uint8_t *)c->q_in + row * row_bytes,
                               (uint8_t *)c->q_out + row * row_bytes, cos_buf,
                               sin_buf, half_d, c->layout, c->dtype);
            }
            for (uint32_t h = 0u; h < c->heads_kv; h++) {
                uint64_t row =
                    ((uint64_t)b * c->heads_kv + h) * c->seq_len + s;
                rope_apply_vec((const uint8_t *)c->k_in + row * row_bytes,
                               (uint8_t *)c->k_out + row * row_bytes, cos_buf,
                               sin_buf, half_d, c->layout, c->dtype);
            }
        }
    }
    free(heap_buf);
}

static bm_status cpu_rope_common(const void *q_in, const void *k_in,
                                 void *q_out, void *k_out,
                                 const float *cos_table,
                                 const float *sin_table, uint32_t batch,
                                 uint32_t heads_q, uint32_t heads_kv,
                                 uint32_t seq_len, uint32_t head_dim,
                                 uint32_t pos_offset, float theta_base,
                                 bm_rope_layout layout, bm_mlops_dtype dtype,
                                 uint32_t threads)
{
    if (q_in == NULL || q_out == NULL || batch == 0u || heads_q == 0u ||
        seq_len == 0u || head_dim == 0u || (head_dim & 1u) != 0u ||
        !valid_dtype(dtype) ||
        (layout != BM_ROPE_HALF_SPLIT && layout != BM_ROPE_INTERLEAVED) ||
        threads > BM_MLOPS_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (heads_kv > 0u && (k_in == NULL || k_out == NULL)) {
        return BM_ERR_ARG;
    }
    if ((cos_table == NULL) != (sin_table == NULL)) {
        return BM_ERR_ARG;
    }
    if (cos_table == NULL && (!isfinite(theta_base) || theta_base <= 0.0f)) {
        return BM_ERR_ARG;
    }
    uint32_t half_d = head_dim / 2u;
    size_t eb = bm_mlops_dtype_bytes(dtype);
    uint64_t bh_q = 0u, bh_kv = 0u, bh_tot = 0u, rows = 0u, elems = 0u,
             bytes = 0u;
    if (mul_u64_ovf(batch, heads_q, &bh_q) ||
        mul_u64_ovf(batch, heads_kv, &bh_kv) || bh_q > UINT64_MAX - bh_kv) {
        return BM_ERR_ARG;
    }
    bh_tot = bh_q + bh_kv;
    if (mul_u64_ovf(bh_tot, seq_len, &rows) ||
        mul_u64_ovf(rows, head_dim, &elems) ||
        mul_u64_ovf(elems, eb, &bytes)) {
        return BM_ERR_ARG;
    }
    uint64_t end_pos = (uint64_t)pos_offset + (uint64_t)seq_len;
    uint64_t tbl_elems = 0u, tbl_bytes = 0u;
    if (mul_u64_ovf(end_pos, half_d, &tbl_elems) ||
        mul_u64_ovf(tbl_elems, sizeof(float), &tbl_bytes)) {
        return BM_ERR_ARG;
    }
    (void)tbl_bytes;

    uint64_t work = bytes <= UINT64_MAX / 2u ? bytes * 2u : UINT64_MAX;
    if (cos_table != NULL) {
        rope_ctx ctx = {q_in,     k_in,     q_out,    k_out,      cos_table,
                        sin_table, NULL,    batch,    heads_q,    heads_kv,
                        seq_len,  head_dim, pos_offset, layout,   dtype};
        uint32_t t = pick_threads(threads, work, MLOPS_PAR_BYTES_MEM, rows);
        if (t <= 1u) {
            rope_table_chunk(&ctx, 0u, 1u);
        } else {
            uint32_t chunks = pick_chunks(t, rows, work);
            bm_pool_run(rope_table_chunk, &ctx, t, chunks);
        }
        return BM_OK;
    }

    float freq_stack[MLOPS_ROPE_STACK];
    float *inv_freq = freq_stack;
    float *freq_heap = NULL;
    if (half_d > MLOPS_ROPE_STACK) {
        freq_heap = malloc((size_t)half_d * sizeof(float));
        if (freq_heap == NULL) {
            return BM_ERR_MEMORY;
        }
        inv_freq = freq_heap;
    }
    double inv_d = -2.0 / (double)head_dim;
    for (uint32_t j = 0u; j < half_d; j++) {
        inv_freq[j] = (float)pow((double)theta_base, inv_d * (double)j);
    }

    // If seq_len == 1, precompute single position's cos/sin and reuse across
    // all B*(Hq+Hkv) heads in parallel if large.
    if (seq_len == 1u) {
        float cos_stack[MLOPS_ROPE_STACK];
        float sin_stack[MLOPS_ROPE_STACK];
        float *cb = cos_stack;
        float *sb = sin_stack;
        float *cs_heap = NULL;
        if (half_d > MLOPS_ROPE_STACK) {
            cs_heap = malloc((size_t)half_d * 2u * sizeof(float));
            if (cs_heap == NULL) {
                free(freq_heap);
                return BM_ERR_MEMORY;
            }
            cb = cs_heap;
            sb = cs_heap + half_d;
        }
        float pos = (float)pos_offset;
        for (uint32_t j = 0u; j < half_d; j++) {
            float angle = pos * inv_freq[j];
            cb[j] = cosf(angle);
            sb[j] = sinf(angle);
        }
        rope_ctx ctx = {q_in,     k_in,    q_out,   k_out,   cb,
                        sb,       NULL,    batch,   heads_q, heads_kv,
                        1u,       head_dim, 0u,     layout,  dtype};
        uint32_t t = pick_threads(threads, work, MLOPS_PAR_BYTES_MEM, rows);
        if (t <= 1u) {
            rope_table_chunk(&ctx, 0u, 1u);
        } else {
            uint32_t chunks = pick_chunks(t, rows, work);
            bm_pool_run(rope_table_chunk, &ctx, t, chunks);
        }
        free(cs_heap);
        free(freq_heap);
        return BM_OK;
    }

    if (half_d > MLOPS_ROPE_STACK) {
        // Test allocation once before pool dispatch if huge head_dim.
        float *probe = malloc((size_t)half_d * 2u * sizeof(float));
        if (probe == NULL) {
            free(freq_heap);
            return BM_ERR_MEMORY;
        }
        free(probe);
    }
    rope_ctx ctx = {q_in,     k_in,     q_out,    k_out,      NULL,
                    NULL,     inv_freq, batch,    heads_q,    heads_kv,
                    seq_len,  head_dim, pos_offset, layout,   dtype};
    uint32_t t = pick_threads(threads, work, MLOPS_PAR_BYTES_EXP, seq_len);
    if (t <= 1u) {
        rope_onthefly_chunk(&ctx, 0u, 1u);
    } else {
        uint32_t chunks = pick_chunks(t, seq_len, work);
        bm_pool_run(rope_onthefly_chunk, &ctx, t, chunks);
    }
    free(freq_heap);
    return BM_OK;
}

bm_status bm_cpu_rope(const void *x, void *out, const float *cos_table,
                      const float *sin_table, uint32_t batch, uint32_t heads,
                      uint32_t seq_len, uint32_t head_dim, uint32_t pos_offset,
                      float theta_base, bm_rope_layout layout,
                      bm_mlops_dtype dtype, uint32_t threads)
{
    return cpu_rope_common(x, NULL, out, NULL, cos_table, sin_table, batch,
                           heads, 0u, seq_len, head_dim, pos_offset, theta_base,
                           layout, dtype, threads);
}

bm_status bm_cpu_rope_qk(const void *q_in, const void *k_in, void *q_out,
                         void *k_out, const float *cos_table,
                         const float *sin_table, uint32_t batch,
                         uint32_t heads_q, uint32_t heads_kv, uint32_t seq_len,
                         uint32_t head_dim, uint32_t pos_offset,
                         float theta_base, bm_rope_layout layout,
                         bm_mlops_dtype dtype, uint32_t threads)
{
    if (heads_kv == 0u) {
        return BM_ERR_ARG;
    }
    return cpu_rope_common(q_in, k_in, q_out, k_out, cos_table, sin_table,
                           batch, heads_q, heads_kv, seq_len, head_dim,
                           pos_offset, theta_base, layout, dtype, threads);
}

// ---------------------------------------------------------------------------
// 6. Fused SwiGLU: out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
// ---------------------------------------------------------------------------

typedef struct swiglu_ctx {
    const void *gate;
    const void *up;
    void *out;
    uint64_t count;
    bm_mlops_dtype dtype;
} swiglu_ctx;

static void swiglu_chunk(void *raw, uint32_t index, uint32_t chunks)
{
    const swiglu_ctx *c = raw;
    uint64_t lo = (c->count * index) / chunks;
    uint64_t hi = (c->count * (index + 1u)) / chunks;
    const float32x4_t one = vdupq_n_f32(1.0f);

    if (c->dtype == BM_MLOPS_F32) {
        const float *g = c->gate;
        const float *u = c->up;
        float *y = c->out;
        uint64_t i = lo;
        for (; i + 8u <= hi; i += 8u) {
            float32x4_t g0 = vld1q_f32(g + i);
            float32x4_t g1 = vld1q_f32(g + i + 4u);
            float32x4_t u0 = vld1q_f32(u + i);
            float32x4_t u1 = vld1q_f32(u + i + 4u);
            float32x4_t d0 = vaddq_f32(one, neon_expf4(vnegq_f32(g0)));
            float32x4_t d1 = vaddq_f32(one, neon_expf4(vnegq_f32(g1)));
            vst1q_f32(y + i, vmulq_f32(vdivq_f32(g0, d0), u0));
            vst1q_f32(y + i + 4u, vmulq_f32(vdivq_f32(g1, d1), u1));
        }
        for (; i + 4u <= hi; i += 4u) {
            float32x4_t g0 = vld1q_f32(g + i);
            float32x4_t u0 = vld1q_f32(u + i);
            float32x4_t d0 = vaddq_f32(one, neon_expf4(vnegq_f32(g0)));
            vst1q_f32(y + i, vmulq_f32(vdivq_f32(g0, d0), u0));
        }
        for (; i < hi; i++) {
            float gv = g[i];
            float denom = 1.0f + expf(-gv);
            y[i] = (gv / denom) * u[i];
        }
    } else {
        int is_bf16 = c->dtype == BM_MLOPS_BF16;
        const uint16_t *g = c->gate;
        const uint16_t *u = c->up;
        uint16_t *y = c->out;
        uint64_t i = lo;
        for (; i + 8u <= hi; i += 8u) {
            float32x4_t g0, g1, u0, u1;
            if (is_bf16) {
                load8_bf16_to_f32(g + i, &g0, &g1);
                load8_bf16_to_f32(u + i, &u0, &u1);
            } else {
                load8_f16_to_f32(g + i, &g0, &g1);
                load8_f16_to_f32(u + i, &u0, &u1);
            }
            float32x4_t d0 = vaddq_f32(one, neon_expf4(vnegq_f32(g0)));
            float32x4_t d1 = vaddq_f32(one, neon_expf4(vnegq_f32(g1)));
            float32x4_t r0 = vmulq_f32(vdivq_f32(g0, d0), u0);
            float32x4_t r1 = vmulq_f32(vdivq_f32(g1, d1), u1);
            if (is_bf16) {
                store8_f32_to_bf16(y + i, r0, r1);
            } else {
                store8_f32_to_f16(y + i, r0, r1);
            }
        }
        for (; i < hi; i++) {
            float gv = load1_as_f32(g, (size_t)i, c->dtype);
            float uv = load1_as_f32(u, (size_t)i, c->dtype);
            float rv = (gv / (1.0f + expf(-gv))) * uv;
            store1_from_f32(y, (size_t)i, rv, c->dtype);
        }
    }
}

bm_status bm_cpu_swiglu(const void *gate, const void *up, void *out,
                        uint64_t count, bm_mlops_dtype dtype, uint32_t threads)
{
    if (gate == NULL || up == NULL || out == NULL || count == 0u ||
        !valid_dtype(dtype) || threads > BM_MLOPS_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    uint64_t bytes = 0u;
    size_t eb = bm_mlops_dtype_bytes(dtype);
    if (mul_u64_ovf(count, eb, &bytes)) {
        return BM_ERR_ARG;
    }
    swiglu_ctx ctx = {gate, up, out, count, dtype};
    uint64_t work = bytes <= UINT64_MAX / 3u ? bytes * 3u : UINT64_MAX;
    uint32_t t =
        pick_threads(threads, work, MLOPS_PAR_BYTES_EXP, (count + 255u) / 256u);
    if (t <= 1u) {
        swiglu_chunk(&ctx, 0u, 1u);
    } else {
        uint32_t chunks = pick_chunks(t, (count + 255u) / 256u, work);
        bm_pool_run(swiglu_chunk, &ctx, t, chunks);
    }
    return BM_OK;
}
