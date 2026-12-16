// SPDX-License-Identifier: Apache-2.0
#pragma STDC FP_CONTRACT OFF

#include <arm_neon.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/fin.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON quantitative finance engine:
//   1. Batched analytic BSM + 5 exact Greeks & safeguarded Halley/log-price IV
//   2. Batched 1D Crank-Nicolson + Rannacher PDE (European, American, Barrier)
//   3. Batched 2D Heston Craig-Sneyd ADI PDE (sinh-clustered non-uniform grids)
//   4. Philox4x32-10 Longstaff-Schwartz American/Bermudan Monte Carlo (LSM)
//   5. Correlated Cholesky Portfolio VaR / CVaR & full BSM revaluation engine

#define FIN_MAX_BYTES ((size_t)4u << 30)
#define FIN_CPU_SCRATCH_SLOTS 4u
#define FIN_CPU_SCRATCH_CAP_BYTES (32u * 1024u * 1024u)

#define FIN_PHILOX_M0 0xD2511F53u
#define FIN_PHILOX_M1 0xCD9E8D57u
#define FIN_PHILOX_W0 0x9E3779B9u
#define FIN_PHILOX_W1 0xBB67AE85u

#define FIN_TAG_LSM_ANTI 0x4C534D30u
#define FIN_TAG_LSM_STD  0x4C534D31u
#define FIN_TAG_VAR_ANTI 0x56415230u
#define FIN_TAG_VAR_STD  0x56415231u

#define FIN_INV_SQRT2_F   0.70710678118654752440f
#define FIN_INV_SQRT2PI_F 0.39894228040143267794f
#define FIN_INV_SQRTPI_F  0.56418958354775628695f
#define FIN_SQRT2PI_F     2.50662827463100050242f

static pthread_once_t g_fin_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_fin_pcores = 1u;

static void detect_fin_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_FIN_MAX_THREADS) {
        cores = BM_FIN_MAX_THREADS;
    }
    if (cores > BM_SME_MAX_THREADS) {
        cores = BM_SME_MAX_THREADS;
    }
    g_fin_pcores = cores;
}

static uint32_t fin_pcores(void)
{
    pthread_once(&g_fin_pcores_once, detect_fin_pcores);
    return g_fin_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint64_t work_items,
                                uint64_t min_per_thread)
{
    uint32_t n = requested == 0u ? fin_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) {
        n = BM_SME_MAX_THREADS;
    }
    if (min_per_thread > 0u) {
        uint64_t cap = work_items / min_per_thread;
        if (cap < 1u) {
            cap = 1u;
        }
        if ((uint64_t)n > cap) {
            n = (uint32_t)cap;
        }
    }
    if ((uint64_t)n > work_items) {
        n = work_items > 0u ? (uint32_t)work_items : 1u;
    }
    return n < 1u ? 1u : n;
}

// ---------------------------------------------------------------------------
// Bounded CPU Scratch Cache (<= 32 MiB Total, __attribute__((destructor)))
// ---------------------------------------------------------------------------

typedef struct fin_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} fin_scratch_slot;

static pthread_mutex_t g_fin_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static fin_scratch_slot g_fin_scratch[FIN_CPU_SCRATCH_SLOTS];
static size_t g_fin_scratch_total_cap = 0u;

static void *fin_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) {
        bytes = 64u;
    }
    *slot_out = -1;
    if (bytes <= FIN_CPU_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_fin_scratch_lock);
        for (uint32_t i = 0u; i < FIN_CPU_SCRATCH_SLOTS; i++) {
            if (!g_fin_scratch[i].in_use && g_fin_scratch[i].cap >= bytes) {
                g_fin_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *res = g_fin_scratch[i].ptr;
                pthread_mutex_unlock(&g_fin_scratch_lock);
                return res;
            }
        }
        for (uint32_t i = 0u; i < FIN_CPU_SCRATCH_SLOTS; i++) {
            if (!g_fin_scratch[i].in_use) {
                size_t new_cap = bytes < 65536u ? 65536u : bytes;
                size_t cur_cap = g_fin_scratch[i].cap;
                if (g_fin_scratch_total_cap - cur_cap + new_cap <=
                    FIN_CPU_SCRATCH_CAP_BYTES) {
                    void *np = realloc(g_fin_scratch[i].ptr, new_cap);
                    if (np == NULL) {
                        pthread_mutex_unlock(&g_fin_scratch_lock);
                        return NULL;
                    }
                    g_fin_scratch_total_cap =
                        g_fin_scratch_total_cap - cur_cap + new_cap;
                    g_fin_scratch[i].ptr = np;
                    g_fin_scratch[i].cap = new_cap;
                    g_fin_scratch[i].in_use = 1;
                    *slot_out = (int)i;
                    pthread_mutex_unlock(&g_fin_scratch_lock);
                    return np;
                }
            }
        }
        pthread_mutex_unlock(&g_fin_scratch_lock);
    }
    return malloc(bytes);
}

static void fin_scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_fin_scratch_lock);
        g_fin_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_fin_scratch_lock);
    } else {
        free(ptr);
    }
}

static __attribute__((destructor)) void cpu_fin_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_fin_scratch_lock);
    for (uint32_t i = 0u; i < FIN_CPU_SCRATCH_SLOTS; i++) {
        free(g_fin_scratch[i].ptr);
        g_fin_scratch[i].ptr = NULL;
        g_fin_scratch[i].cap = 0u;
        g_fin_scratch[i].in_use = 0;
    }
    g_fin_scratch_total_cap = 0u;
    pthread_mutex_unlock(&g_fin_scratch_lock);
}

// ---------------------------------------------------------------------------
// Overflow, Overlap, & Bit Helpers
// ---------------------------------------------------------------------------

static inline int mul_ovf_sz(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline int ranges_overlap(const void *a, size_t ab, const void *b,
                                 size_t bb)
{
    if (a == NULL || b == NULL || ab == 0u || bb == 0u) {
        return 0;
    }
    uintptr_t ua = (uintptr_t)a;
    uintptr_t ub = (uintptr_t)b;
    if (ua < ub) {
        return ub - ua < ab;
    }
    return ua - ub < bb;
}

typedef struct ptr_range {
    const void *p;
    size_t n;
} ptr_range;

static int check_all_overlaps(const ptr_range *outs, size_t n_outs,
                              const ptr_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].p == NULL || outs[i].n == 0u) {
            continue;
        }
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (ranges_overlap(outs[i].p, outs[i].n, outs[j].p, outs[j].n)) {
                return 1;
            }
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (ranges_overlap(outs[i].p, outs[i].n, ins[j].p, ins[j].n)) {
                return 1;
            }
        }
    }
    return 0;
}

static inline uint32_t f32_to_bits(float v)
{
    uint32_t b;
    memcpy(&b, &v, sizeof b);
    return b;
}

static inline float bits_to_f32(uint32_t b)
{
    float v;
    memcpy(&v, &b, sizeof v);
    return v;
}

static inline uint32_t float_order_key(float x)
{
    uint32_t b = f32_to_bits(x);
    if (b == 0x80000000u) {
        b = 0u;
    }
    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}

static inline float order_key_to_float(uint32_t k)
{
    uint32_t b = (k & 0x80000000u) ? (k ^ 0x80000000u) : ~k;
    return bits_to_f32(b);
}

static inline int32_t clamp_f32_to_i32(float v, int32_t lo, int32_t hi)
{
    if (!isfinite(v) || v <= (float)lo) {
        return lo;
    }
    if (v >= (float)hi) {
        return hi;
    }
    return (int32_t)v;
}

// ---------------------------------------------------------------------------
// Baremetal <= 1 ULP FP32 Scalar & NEON Transcendentals (CPU == GPU Safe)
// ---------------------------------------------------------------------------

static inline void two_sum_f32_s(float a, float b, float *s, float *e)
{
    float sum = a + b;
    float v = sum - a;
    *s = sum;
    *e = (a - (sum - v)) + (b - v);
}

static inline void two_sum_f32_v(float32x4_t a, float32x4_t b, float32x4_t *s,
                                 float32x4_t *e)
{
    float32x4_t sum = vaddq_f32(a, b);
    float32x4_t v = vsubq_f32(sum, a);
    *s = sum;
    *e = vaddq_f32(vsubq_f32(a, vsubq_f32(sum, v)), vsubq_f32(b, v));
}

static inline float fin_exp_norm_f32_s(float x)
{
    float k = rintf(x * 1.4426950408889634f);
    float r = fmaf(-k, 0.693145751953125f, x);
    r = fmaf(-k, 1.428606765330187045e-6f, r);
    float r2 = r * r;
    float p23 = fmaf(0x1.5554dep-3f, r, 0x1.000000p-1f);
    float p45 = fmaf(0x1.120b66p-7f, r, 0x1.5554b8p-5f);
    float poly = fmaf(r2, fmaf(r2, fmaf(0x1.6d7580p-10f, r2, p45), p23), r);
    int32_t ki = (int32_t)k;
    float s = bits_to_f32((uint32_t)(ki + 127) << 23);
    return fmaf(poly, s, s);
}

static inline float fin_exp_f32_s(float x)
{
    uint32_t xi = f32_to_bits(x);
    uint32_t ax = xi & 0x7fffffffu;
    if (ax < 0x42ad47aeu) { // |x| < 86.64 (normal output)
        return fin_exp_norm_f32_s(x);
    }
    if (ax > 0x7f800000u) {
        return x;
    }
    if (x >= 88.72283935546875f) {
        return INFINITY;
    }
    if (x <= -87.3365478515625f) { // DAZ/FTZ-consistent normal threshold
        return 0.0f;
    }
    float k = rintf(x * 1.4426950408889634f);
    float r = fmaf(-k, 0.693145751953125f, x);
    r = fmaf(-k, 1.428606765330187045e-6f, r);
    float r2 = r * r;
    float p23 = fmaf(0x1.5554dep-3f, r, 0x1.000000p-1f);
    float p45 = fmaf(0x1.120b66p-7f, r, 0x1.5554b8p-5f);
    float poly = fmaf(r2, fmaf(r2, fmaf(0x1.6d7580p-10f, r2, p45), p23), r);
    int32_t ki = (int32_t)k;
    int32_t k1 = ki >> 1;
    int32_t k2 = ki - k1;
    float s1 = bits_to_f32((uint32_t)(k1 + 127) << 23);
    float s2 = bits_to_f32((uint32_t)(k2 + 127) << 23);
    return fmaf(poly, s1, s1) * s2;
}

static inline float32x4_t fin_exp_f32_v(float32x4_t x)
{
    const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187045e-6f);

    float32x4_t xf =
        vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.3365478515625f)),
                  vdupq_n_f32(89.0f));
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
        vfmaq_f32(p23, r2, vfmaq_f32(p45, r2, vdupq_n_f32(0x1.6d7580p-10f))));

    int32x4_t ki = vcvtq_s32_f32(k);
    int32x4_t k1 = vshrq_n_s32(ki, 1);
    int32x4_t k2 = vsubq_s32(ki, k1);
    float32x4_t s1 = vreinterpretq_f32_s32(
        vshlq_n_s32(vaddq_s32(k1, vdupq_n_s32(127)), 23));
    float32x4_t s2 = vreinterpretq_f32_s32(
        vshlq_n_s32(vaddq_s32(k2, vdupq_n_s32(127)), 23));
    float32x4_t res = vmulq_f32(vfmaq_f32(s1, poly, s1), s2);

    res = vbslq_f32(vcgeq_f32(x, vdupq_n_f32(88.72283935546875f)),
                    vdupq_n_f32(INFINITY), res);
    res = vbslq_f32(vcleq_f32(x, vdupq_n_f32(-87.3365478515625f)),
                    vdupq_n_f32(0.0f), res);
    res = vbslq_f32(vceqq_f32(x, x), res, x);
    return res;
}

static inline float fin_log_f32_s(float x)
{
    uint32_t xi = f32_to_bits(x);
    uint32_t ax = xi & 0x7fffffffu;
    if (ax == 0u) {
        return -INFINITY;
    }
    if (ax > 0x7f800000u) {
        return x;
    }
    if ((xi & 0x80000000u) != 0u) {
        return NAN;
    }
    if (xi == 0x7f800000u) {
        return INFINITY;
    }
    int32_t e_bias = 0;
    if (xi < 0x00800000u) {
        uint32_t sh = (uint32_t)__builtin_clz(xi) - 8u;
        xi = ((xi << sh) & 0x007fffffu) | 0x3f800000u;
        e_bias = -126 - (int32_t)sh;
    }
    uint32_t tmp = xi - 0x3f3504f3u;
    int32_t e = ((int32_t)tmp >> 23) + e_bias;
    float m = bits_to_f32((tmp & 0x007fffffu) + 0x3f3504f3u);

    float r = m - 1.0f;
    float r2 = r * r;
    float r4 = r2 * r2;
    float r8 = r4 * r4;
    float p0 = fmaf(0x1.555548p-2f, r, -0x1.fffffep-2f);
    float p1 = fmaf(0x1.99a7b6p-3f, r, -0x1.0001f8p-2f);
    float p2 = fmaf(0x1.22463ep-3f, r, -0x1.548f8cp-3f);
    float p3 = fmaf(0x1.088b42p-3f, r, -0x1.0bb94cp-3f);
    float poly =
        r2 * fmaf(r8, -0x1.4a4e3cp-4f,
                  fmaf(r4, fmaf(r2, p3, p2), fmaf(r2, p1, p0)));

    float ef = (float)e;
    float lo = fmaf(ef, 1.428606765330187045e-6f, poly);
    float s, err;
    two_sum_f32_s(ef * 0.693145751953125f, r, &s, &err);
    return s + (err + lo);
}

static inline float32x4_t fin_log_norm_f32_v(float32x4_t x)
{
    uint32x4_t xi = vreinterpretq_u32_f32(x);
    uint32x4_t tmp = vsubq_u32(xi, vdupq_n_u32(0x3f3504f3u));
    int32x4_t e = vshrq_n_s32(vreinterpretq_s32_u32(tmp), 23);
    float32x4_t m = vreinterpretq_f32_u32(
        vaddq_u32(vandq_u32(tmp, vdupq_n_u32(0x007fffffu)),
                  vdupq_n_u32(0x3f3504f3u)));

    float32x4_t r = vsubq_f32(m, vdupq_n_f32(1.0f));
    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t r4 = vmulq_f32(r2, r2);
    float32x4_t r8 = vmulq_f32(r4, r4);

    float32x4_t p0 = vfmaq_f32(vdupq_n_f32(-0x1.fffffep-2f),
                               vdupq_n_f32(0x1.555548p-2f), r);
    float32x4_t p1 = vfmaq_f32(vdupq_n_f32(-0x1.0001f8p-2f),
                               vdupq_n_f32(0x1.99a7b6p-3f), r);
    float32x4_t p2 = vfmaq_f32(vdupq_n_f32(-0x1.548f8cp-3f),
                               vdupq_n_f32(0x1.22463ep-3f), r);
    float32x4_t p3 = vfmaq_f32(vdupq_n_f32(-0x1.0bb94cp-3f),
                               vdupq_n_f32(0x1.088b42p-3f), r);
    float32x4_t poly = vmulq_f32(
        r2, vfmaq_f32(vfmaq_f32(vfmaq_f32(p0, r2, p1), r4,
                                vfmaq_f32(p2, r2, p3)),
                      r8, vdupq_n_f32(-0x1.4a4e3cp-4f)));

    float32x4_t ef = vcvtq_f32_s32(e);
    float32x4_t lo = vfmaq_f32(poly, ef, vdupq_n_f32(1.428606765330187045e-6f));
    float32x4_t s, err;
    two_sum_f32_v(vmulq_f32(ef, vdupq_n_f32(0.693145751953125f)), r, &s, &err);
    return vaddq_f32(s, vaddq_f32(err, lo));
}

// Cancellation-free <= 1-2 ULP standard normal CDF Phi(x) across full float32
// domain, including deep tails |x| in [5.6, 13.2] via 6-level continued
// fraction for erfc(a).
static inline float fin_norm_cdf_f32_s(float x)
{
    if (!isfinite(x)) {
        return isnan(x) ? x : (x > 0.0f ? 1.0f : 0.0f);
    }
    float a = fabsf(x) * FIN_INV_SQRT2_F;
    if (a <= 0.92f) {
        float u = a * a;
        float u2 = u * u;
        float u4 = u2 * u2;
        float p01 = fmaf(0x1.ce2e24p-4f, u, -0x1.812744p-2f);
        float p23 = fmaf(0x1.54df1cp-8f, u, -0x1.b810e8p-6f);
        float p45 = fmaf(0x1.5f958ep-14f, u, -0x1.ab1074p-11f);
        float pu = fmaf(u4, p45, fmaf(u2, p23, p01));
        float erf_a = fmaf(a, fmaf(u, pu, 0x1.06eba8p-3f), a);
        return (x >= 0.0f) ? fmaf(0.5f, erf_a, 0.5f)
                           : fmaf(-0.5f, erf_a, 0.5f);
    }
    if (a < 4.0f) {
        float t = a - 2.0f;
        float t2 = t * t;
        float t4 = t2 * t2;
        float q01 = fmaf(-0x1.ac325cp-2f, t, -0x1.5d6ccap+0f);
        float q23 = fmaf(-0x1.0dc22ap-6f, t, 0x1.385108p-4f);
        float q45 = fmaf(-0x1.80730cp-11f, t, 0x1.d40a0ap-9f);
        float q67 = fmaf(-0x1.4d8b60p-16f, t, 0x1.1bd014p-13f);
        float ql = fmaf(t4,
                        fmaf(t4, 0x1.b93140p-20f, fmaf(t2, q67, q45)),
                        fmaf(t2, q23, q01));
        float a2_hi = a * a;
        float a2_lo = fmaf(a, a, -a2_hi);
        float ex = fin_exp_norm_f32_s(ql - a2_hi);
        float erfc_a = fmaf(-ex, a2_lo, ex);
        return (x >= 0.0f) ? fmaf(-0.5f, erfc_a, 1.0f) : (0.5f * erfc_a);
    }
    if (a < 9.30f) {
        float cf = a + 3.0f / a;
        cf = a + 2.5f / cf;
        cf = a + 2.0f / cf;
        cf = a + 1.5f / cf;
        cf = a + 1.0f / cf;
        cf = a + 0.5f / cf;
        float a2_hi = a * a;
        float a2_lo = fmaf(a, a, -a2_hi);
        float ex = fin_exp_norm_f32_s(-a2_hi);
        ex = fmaf(-ex, a2_lo, ex);
        float erfc_a = (FIN_INV_SQRTPI_F * ex) / cf;
        return (x >= 0.0f) ? fmaf(-0.5f, erfc_a, 1.0f) : (0.5f * erfc_a);
    }
    return (x >= 0.0f) ? 1.0f : 0.0f;
}

static inline float32x4_t fin_norm_cdf_f32_v(float32x4_t x)
{
    float32x4_t a = vmulq_f32(vabsq_f32(x), vdupq_n_f32(FIN_INV_SQRT2_F));
    uint32x4_t is_pos = vcgeq_f32(x, vdupq_n_f32(0.0f));
    uint32x4_t is_small = vcleq_f32(a, vdupq_n_f32(0.92f));
    uint32x4_t is_mid = vcltq_f32(a, vdupq_n_f32(4.0f));

    // Small [0, 0.92]
    float32x4_t u = vmulq_f32(a, a);
    float32x4_t u2 = vmulq_f32(u, u);
    float32x4_t u4 = vmulq_f32(u2, u2);
    float32x4_t p01 = vfmaq_f32(vdupq_n_f32(-0x1.812744p-2f),
                                vdupq_n_f32(0x1.ce2e24p-4f), u);
    float32x4_t p23 = vfmaq_f32(vdupq_n_f32(-0x1.b810e8p-6f),
                                vdupq_n_f32(0x1.54df1cp-8f), u);
    float32x4_t p45 = vfmaq_f32(vdupq_n_f32(-0x1.ab1074p-11f),
                                vdupq_n_f32(0x1.5f958ep-14f), u);
    float32x4_t pu = vfmaq_f32(vfmaq_f32(p01, u2, p23), u4, p45);
    float32x4_t erf_s =
        vfmaq_f32(a, a, vfmaq_f32(vdupq_n_f32(0x1.06eba8p-3f), u, pu));
    float32x4_t phi_s =
        vbslq_f32(is_pos,
                  vfmaq_f32(vdupq_n_f32(0.5f), vdupq_n_f32(0.5f), erf_s),
                  vfmsq_f32(vdupq_n_f32(0.5f), vdupq_n_f32(0.5f), erf_s));

    // Mid (0.92, 4.0)
    float32x4_t ac = vminq_f32(a, vdupq_n_f32(4.0f));
    float32x4_t t = vsubq_f32(ac, vdupq_n_f32(2.0f));
    float32x4_t t2 = vmulq_f32(t, t);
    float32x4_t t4 = vmulq_f32(t2, t2);
    float32x4_t q01 = vfmaq_f32(vdupq_n_f32(-0x1.5d6ccap+0f),
                                vdupq_n_f32(-0x1.ac325cp-2f), t);
    float32x4_t q23 = vfmaq_f32(vdupq_n_f32(0x1.385108p-4f),
                                vdupq_n_f32(-0x1.0dc22ap-6f), t);
    float32x4_t q45 = vfmaq_f32(vdupq_n_f32(0x1.d40a0ap-9f),
                                vdupq_n_f32(-0x1.80730cp-11f), t);
    float32x4_t q67 = vfmaq_f32(vdupq_n_f32(0x1.1bd014p-13f),
                                vdupq_n_f32(-0x1.4d8b60p-16f), t);
    float32x4_t ql = vfmaq_f32(
        vfmaq_f32(q01, t2, q23), t4,
        vfmaq_f32(vfmaq_f32(q45, t2, q67), t4, vdupq_n_f32(0x1.b93140p-20f)));
    float32x4_t a2_hi = vmulq_f32(ac, ac);
    float32x4_t a2_lo = vfmaq_f32(vnegq_f32(a2_hi), ac, ac);
    float32x4_t ex = fin_exp_f32_v(vsubq_f32(ql, a2_hi));
    float32x4_t erfc_m = vfmsq_f32(ex, ex, a2_lo);
    float32x4_t phi_m =
        vbslq_f32(is_pos,
                  vfmsq_f32(vdupq_n_f32(1.0f), vdupq_n_f32(0.5f), erfc_m),
                  vmulq_f32(vdupq_n_f32(0.5f), erfc_m));

    float32x4_t res = vbslq_f32(is_small, phi_s, phi_m);

    // Slow tail path only if any slot has a >= 4.0 or NaN
    uint32x4_t need_tail = vmvnq_u32(is_mid);
    if (vmaxvq_u32(need_tail) != 0u) {
        float xa[4], ra[4];
        uint32_t ta[4];
        vst1q_f32(xa, x);
        vst1q_f32(ra, res);
        vst1q_u32(ta, need_tail);
        for (int k = 0; k < 4; k++) {
            if (ta[k] != 0u) {
                ra[k] = fin_norm_cdf_f32_s(xa[k]);
            }
        }
        res = vld1q_f32(ra);
    }
    return res;
}

// ---------------------------------------------------------------------------
// Deterministic Counter-Based Philox4x32-10 + Box-Muller (Bit-Identical GPU)
// ---------------------------------------------------------------------------

static inline void philox4x32_10_s(uint32_t c0, uint32_t c1, uint32_t c2,
                                   uint32_t c3, uint32_t k0, uint32_t k1,
                                   uint32_t out[4])
{
    for (int s = 0; s < 10; s++) {
        uint64_t p0 = (uint64_t)FIN_PHILOX_M0 * (uint64_t)c0;
        uint64_t p1 = (uint64_t)FIN_PHILOX_M1 * (uint64_t)c2;
        uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        uint32_t n1 = (uint32_t)p1;
        uint32_t n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        uint32_t n3 = (uint32_t)p0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        k0 += FIN_PHILOX_W0;
        k1 += FIN_PHILOX_W1;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

static inline float fin_u_open_f32_s(uint32_t u)
{
    return fmaf((float)(u >> 9), 0x1.0p-23f, 0x1.0p-24f);
}

static inline float fin_bm_log_f32_s(float x)
{
    uint32_t xi = f32_to_bits(x);
    uint32_t tmp = xi - 0x3f3504f3u;
    int32_t e = (int32_t)tmp >> 23;
    float m = bits_to_f32((tmp & 0x007fffffu) + 0x3f3504f3u);
    float r = m - 1.0f;
    float r2 = r * r;
    float r4 = r2 * r2;
    float r8 = r4 * r4;
    float p0 = fmaf(0x1.555548p-2f, r, -0x1.fffffep-2f);
    float p1 = fmaf(0x1.99a7b6p-3f, r, -0x1.0001f8p-2f);
    float p2 = fmaf(0x1.22463ep-3f, r, -0x1.548f8cp-3f);
    float p3 = fmaf(0x1.088b42p-3f, r, -0x1.0bb94cp-3f);
    float poly = r2 * fmaf(r8, -0x1.4a4e3cp-4f,
                           fmaf(r4, fmaf(r2, p3, p2), fmaf(r2, p1, p0)));
    float ef = (float)e;
    float lo = fmaf(ef, 1.428606765330187045e-6f, poly);
    return fmaf(ef, 0.693145751953125f, r + lo);
}

static inline void fin_sincospi2_f32_s(float u, float *sn, float *cs)
{
    float u4 = u * 4.0f;
    float qf = rintf(u4);
    uint32_t q = (uint32_t)(int32_t)qf;
    float t = u4 - qf;
    float t2 = t * t;
    float t4 = t2 * t2;
    float s01 = fmaf(t2, -0x1.4abbcep-1f, 0x1.921fb6p+0f);
    float s23 = fmaf(t2, -0x1.32ca9ep-8f, 0x1.466bbap-4f);
    float sr = t * fmaf(t4, fmaf(t4, 0x1.4bc87ap-13f, s23), s01);
    float c01 = fmaf(t2, 0x1.03c1f0p-2f, -0x1.3bd3ccp+0f);
    float c23 = fmaf(t2, 0x1.e1ece8p-11f, -0x1.55d3c2p-6f);
    float cr =
        fmaf(t2, fmaf(t4, fmaf(t4, -0x1.a20280p-16f, c23), c01), 1.0f);
    int sw = (q & 1u) != 0u;
    uint32_t s_neg = (q & 2u) << 30;
    uint32_t c_neg = ((q + 1u) & 2u) << 30;
    *sn = bits_to_f32(f32_to_bits(sw ? cr : sr) ^ s_neg);
    *cs = bits_to_f32(f32_to_bits(sw ? sr : cr) ^ c_neg);
}

static inline void philox_normals4_s(uint32_t c0, uint32_t c1, uint32_t tag,
                                     uint64_t seed, float z[4])
{
    uint32_t u[4];
    philox4x32_10_s(c0, c1, tag, 0u, (uint32_t)seed, (uint32_t)(seed >> 32), u);
    float u0 = fin_u_open_f32_s(u[0]);
    float u1 = fin_u_open_f32_s(u[1]);
    float u2 = fin_u_open_f32_s(u[2]);
    float u3 = fin_u_open_f32_s(u[3]);
    float r0 = sqrtf(-2.0f * fin_bm_log_f32_s(u0));
    float r1 = sqrtf(-2.0f * fin_bm_log_f32_s(u2));
    float s0, cs0, s1, cs1;
    fin_sincospi2_f32_s(u1, &s0, &cs0);
    fin_sincospi2_f32_s(u3, &s1, &cs1);
    z[0] = r0 * cs0;
    z[1] = r0 * s0;
    z[2] = r1 * cs1;
    z[3] = r1 * s1;
}

static inline void philox4x32_10_v(uint32x4_t c0, uint32x4_t c1, uint32x4_t c2,
                                   uint32x4_t c3, uint32_t k0_s, uint32_t k1_s,
                                   uint32x4_t out[4])
{
    const uint32x2_t vm0 = vdup_n_u32(FIN_PHILOX_M0);
    const uint32x4_t vm0q = vdupq_n_u32(FIN_PHILOX_M0);
    const uint32x2_t vm1 = vdup_n_u32(FIN_PHILOX_M1);
    const uint32x4_t vm1q = vdupq_n_u32(FIN_PHILOX_M1);
    uint32_t ks0 = k0_s, ks1 = k1_s;
    for (int s = 0; s < 10; s++) {
        uint64x2_t p0l = vmull_u32(vget_low_u32(c0), vm0);
        uint64x2_t p0h = vmull_high_u32(c0, vm0q);
        uint32x4_t l0 = vuzp1q_u32(vreinterpretq_u32_u64(p0l),
                                   vreinterpretq_u32_u64(p0h));
        uint32x4_t h0 = vuzp2q_u32(vreinterpretq_u32_u64(p0l),
                                   vreinterpretq_u32_u64(p0h));
        uint64x2_t p1l = vmull_u32(vget_low_u32(c2), vm1);
        uint64x2_t p1h = vmull_high_u32(c2, vm1q);
        uint32x4_t l1 = vuzp1q_u32(vreinterpretq_u32_u64(p1l),
                                   vreinterpretq_u32_u64(p1h));
        uint32x4_t h1 = vuzp2q_u32(vreinterpretq_u32_u64(p1l),
                                   vreinterpretq_u32_u64(p1h));
        uint32x4_t n0 = veorq_u32(veorq_u32(h1, c1), vdupq_n_u32(ks0));
        uint32x4_t n2 = veorq_u32(veorq_u32(h0, c3), vdupq_n_u32(ks1));
        c0 = n0;
        c1 = l1;
        c2 = n2;
        c3 = l0;
        ks0 += FIN_PHILOX_W0;
        ks1 += FIN_PHILOX_W1;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

static inline float32x4_t fin_u_open_f32_v(uint32x4_t u)
{
    return vfmaq_f32(vdupq_n_f32(0x1.0p-24f), vcvtq_f32_u32(vshrq_n_u32(u, 9)),
                     vdupq_n_f32(0x1.0p-23f));
}

static inline float32x4_t fin_bm_log_f32_v(float32x4_t x)
{
    uint32x4_t xi = vreinterpretq_u32_f32(x);
    uint32x4_t tmp = vsubq_u32(xi, vdupq_n_u32(0x3f3504f3u));
    int32x4_t e = vshrq_n_s32(vreinterpretq_s32_u32(tmp), 23);
    float32x4_t m = vreinterpretq_f32_u32(
        vaddq_u32(vandq_u32(tmp, vdupq_n_u32(0x007fffffu)),
                  vdupq_n_u32(0x3f3504f3u)));
    float32x4_t r = vsubq_f32(m, vdupq_n_f32(1.0f));
    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t r4 = vmulq_f32(r2, r2);
    float32x4_t r8 = vmulq_f32(r4, r4);
    float32x4_t p0 = vfmaq_f32(vdupq_n_f32(-0x1.fffffep-2f),
                               vdupq_n_f32(0x1.555548p-2f), r);
    float32x4_t p1 = vfmaq_f32(vdupq_n_f32(-0x1.0001f8p-2f),
                               vdupq_n_f32(0x1.99a7b6p-3f), r);
    float32x4_t p2 = vfmaq_f32(vdupq_n_f32(-0x1.548f8cp-3f),
                               vdupq_n_f32(0x1.22463ep-3f), r);
    float32x4_t p3 = vfmaq_f32(vdupq_n_f32(-0x1.0bb94cp-3f),
                               vdupq_n_f32(0x1.088b42p-3f), r);
    float32x4_t poly = vmulq_f32(
        r2, vfmaq_f32(vfmaq_f32(vfmaq_f32(p0, r2, p1), r4,
                                vfmaq_f32(p2, r2, p3)),
                      r8, vdupq_n_f32(-0x1.4a4e3cp-4f)));
    float32x4_t ef = vcvtq_f32_s32(e);
    float32x4_t lo = vfmaq_f32(poly, ef, vdupq_n_f32(1.428606765330187045e-6f));
    return vfmaq_f32(vaddq_f32(r, lo), ef, vdupq_n_f32(0.693145751953125f));
}

static inline void fin_sincospi2_f32_v(float32x4_t u, float32x4_t *sn,
                                       float32x4_t *cs)
{
    float32x4_t u4 = vmulq_f32(u, vdupq_n_f32(4.0f));
    float32x4_t qf = vrndnq_f32(u4);
    uint32x4_t q = vreinterpretq_u32_s32(vcvtq_s32_f32(qf));
    float32x4_t t = vsubq_f32(u4, qf);
    float32x4_t t2 = vmulq_f32(t, t);
    float32x4_t t4 = vmulq_f32(t2, t2);
    float32x4_t s01 = vfmaq_f32(vdupq_n_f32(0x1.921fb6p+0f),
                                vdupq_n_f32(-0x1.4abbcep-1f), t2);
    float32x4_t s23 = vfmaq_f32(vdupq_n_f32(0x1.466bbap-4f),
                                vdupq_n_f32(-0x1.32ca9ep-8f), t2);
    float32x4_t sr = vmulq_f32(
        t, vfmaq_f32(s01, t4,
                     vfmaq_f32(s23, t4, vdupq_n_f32(0x1.4bc87ap-13f))));
    float32x4_t c01 = vfmaq_f32(vdupq_n_f32(-0x1.3bd3ccp+0f),
                                vdupq_n_f32(0x1.03c1f0p-2f), t2);
    float32x4_t c23 = vfmaq_f32(vdupq_n_f32(-0x1.55d3c2p-6f),
                                vdupq_n_f32(0x1.e1ece8p-11f), t2);
    float32x4_t cr = vfmaq_f32(
        vdupq_n_f32(1.0f), t2,
        vfmaq_f32(c01, t4,
                  vfmaq_f32(c23, t4, vdupq_n_f32(-0x1.a20280p-16f))));
    uint32x4_t sw = vtstq_u32(q, vdupq_n_u32(1u));
    uint32x4_t s_neg = vshlq_n_u32(vandq_u32(q, vdupq_n_u32(2u)), 30);
    uint32x4_t c_neg = vshlq_n_u32(
        vandq_u32(vaddq_u32(q, vdupq_n_u32(1u)), vdupq_n_u32(2u)), 30);
    *sn = vreinterpretq_f32_u32(
        veorq_u32(vreinterpretq_u32_f32(vbslq_f32(sw, cr, sr)), s_neg));
    *cs = vreinterpretq_f32_u32(
        veorq_u32(vreinterpretq_u32_f32(vbslq_f32(sw, sr, cr)), c_neg));
}

static inline void philox_normals4_v(uint32x4_t c0, uint32x4_t c1, uint32_t tag,
                                     uint64_t seed, float32x4_t z[4])
{
    uint32x4_t u[4];
    philox4x32_10_v(c0, c1, vdupq_n_u32(tag), vdupq_n_u32(0u), (uint32_t)seed,
                    (uint32_t)(seed >> 32), u);
    float32x4_t u0 = fin_u_open_f32_v(u[0]);
    float32x4_t u1 = fin_u_open_f32_v(u[1]);
    float32x4_t u2 = fin_u_open_f32_v(u[2]);
    float32x4_t u3 = fin_u_open_f32_v(u[3]);
    float32x4_t r0 =
        vsqrtq_f32(vmulq_f32(vdupq_n_f32(-2.0f), fin_bm_log_f32_v(u0)));
    float32x4_t r1 =
        vsqrtq_f32(vmulq_f32(vdupq_n_f32(-2.0f), fin_bm_log_f32_v(u2)));
    float32x4_t s0, cs0, s1, cs1;
    fin_sincospi2_f32_v(u1, &s0, &cs0);
    fin_sincospi2_f32_v(u3, &s1, &cs1);
    z[0] = vmulq_f32(r0, cs0);
    z[1] = vmulq_f32(r0, s0);
    z[2] = vmulq_f32(r1, cs1);
    z[3] = vmulq_f32(r1, s1);
}

// ---------------------------------------------------------------------------
// Public Descriptor, Contract, & Sizing Helpers
// ---------------------------------------------------------------------------

bm_status bm_fin_params_check(const bm_fin_params *params)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (params->flags != 0u) {
        return BM_ERR_ARG;
    }
    if (params->threads > BM_FIN_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

size_t bm_fin_bsm_out_bytes(uint32_t n)
{
    size_t b = 0u;
    if (n == 0u || mul_ovf_sz((size_t)n, (size_t)BM_FIN_BSM_COMPONENTS * 4u, &b)) {
        return 0u;
    }
    return b;
}

size_t bm_fin_var_chol_bytes(uint32_t n_assets)
{
    if (n_assets == 0u || n_assets > BM_FIN_VAR_MAX_ASSETS) {
        return 0u;
    }
    return (size_t)n_assets * (size_t)n_assets * sizeof(float);
}

bm_status bm_fin_bsm_desc_check(const bm_fin_bsm_desc *desc)
{
    if (desc == NULL || desc->n == 0u || desc->flags != 0u) {
        return BM_ERR_ARG;
    }
    size_t ob = bm_fin_bsm_out_bytes(desc->n);
    if (ob == 0u || ob > FIN_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_fin_iv_desc_check(const bm_fin_iv_desc *desc)
{
    if (desc == NULL || desc->n == 0u) {
        return BM_ERR_ARG;
    }
    if (desc->max_iters > 128u) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(desc->tol) || !isfinite(desc->vol_min) ||
        !isfinite(desc->vol_max)) {
        return BM_ERR_NONFINITE;
    }
    float tol = desc->tol == 0.0f ? 1e-6f : desc->tol;
    float vmin = desc->vol_min == 0.0f ? 1e-4f : desc->vol_min;
    float vmax = desc->vol_max == 0.0f ? 10.0f : desc->vol_max;
    if (!(tol > 0.0f && tol <= 0.1f) || !(vmin > 0.0f) ||
        !(vmin < vmax && vmax <= 100.0f)) {
        return BM_ERR_RANGE;
    }
    size_t ob = 0u;
    if (mul_ovf_sz((size_t)desc->n, sizeof(float), &ob) || ob > FIN_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_fin_pde1d_desc_check(const bm_fin_pde1d_desc *desc)
{
    if (desc == NULL || desc->batch == 0u || desc->flags != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->n_s < 16u || desc->n_s > BM_FIN_PDE1D_MAX_NS || desc->n_t < 2u ||
        desc->n_t > BM_FIN_PDE1D_MAX_NT) {
        return BM_ERR_RANGE;
    }
    size_t cb = 0u;
    if (mul_ovf_sz((size_t)desc->batch, sizeof(bm_fin_pde1d_contract), &cb) ||
        cb > FIN_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

static void pde1d_grid_bounds(const bm_fin_pde1d_contract *c, float *x_min_out,
                              float *x_max_out)
{
    float x0 = fin_log_f32_s(c->spot);
    float xk = fin_log_f32_s(c->strike);
    float mu = c->rate - c->div_yield - 0.5f * c->vol * c->vol;
    float w = fmaxf(5.5f * c->vol * sqrtf(c->maturity), 0.5f);
    float xlo = fminf(x0, xk) - w - fmaxf(-mu * c->maturity, 0.0f);
    float xhi = fmaxf(x0, xk) + w + fmaxf(mu * c->maturity, 0.0f);
    if (c->s_min > 0.0f) {
        xlo = fin_log_f32_s(c->s_min);
    }
    if (c->s_max > 0.0f) {
        xhi = fin_log_f32_s(c->s_max);
    }
    if (c->barrier_type == BM_FIN_BARRIER_DOWN_OUT) {
        xlo = fin_log_f32_s(c->barrier);
    } else if (c->barrier_type == BM_FIN_BARRIER_UP_OUT) {
        xhi = fin_log_f32_s(c->barrier);
    }
    *x_min_out = xlo;
    *x_max_out = xhi;
}

bm_status bm_fin_pde1d_contract_check(const bm_fin_pde1d_contract *c,
                                      uint32_t n_s, uint32_t n_t)
{
    if (c == NULL || n_s < 16u || n_s > BM_FIN_PDE1D_MAX_NS || n_t < 2u ||
        n_t > BM_FIN_PDE1D_MAX_NT) {
        return BM_ERR_ARG;
    }
    if (!isfinite(c->spot) || !isfinite(c->strike) || !isfinite(c->rate) ||
        !isfinite(c->div_yield) || !isfinite(c->vol) ||
        !isfinite(c->maturity) || !isfinite(c->barrier) ||
        !isfinite(c->s_min) || !isfinite(c->s_max)) {
        return BM_ERR_NONFINITE;
    }
    if (!(c->spot > 0.0f) || !(c->strike > 0.0f) || !(c->vol > 0.0f) ||
        !(c->maturity > 0.0f) || c->s_min < 0.0f || c->s_max < 0.0f ||
        c->is_put > 1u || c->exercise > 1u || c->barrier_type > 2u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(c->spot / c->strike) || !isfinite(c->strike / c->spot) ||
        fabsf(fin_log_f32_s(c->spot) - fin_log_f32_s(c->strike)) > 20.0f) {
        return BM_ERR_RANGE;
    }
    if (c->barrier_type != BM_FIN_BARRIER_NONE && !(c->barrier > 0.0f)) {
        return BM_ERR_ARG;
    }
    // Check already-knocked-out barrier contracts (still validate basic rates)
    float df_r = fin_exp_f32_s(-c->rate * c->maturity);
    float df_q = fin_exp_f32_s(-c->div_yield * c->maturity);
    if (!isfinite(df_r) || !isfinite(df_q) || !(df_r > 0.0f) ||
        !(df_q > 0.0f)) {
        return BM_ERR_RANGE;
    }
    float dt = c->maturity / (float)n_t;
    if (!isfinite(dt) || !(dt > 0.0f)) {
        return BM_ERR_RANGE;
    }
    if ((c->barrier_type == BM_FIN_BARRIER_DOWN_OUT &&
         c->spot <= c->barrier) ||
        (c->barrier_type == BM_FIN_BARRIER_UP_OUT && c->spot >= c->barrier)) {
        return BM_OK;
    }
    float xlo = 0.0f, xhi = 0.0f;
    pde1d_grid_bounds(c, &xlo, &xhi);
    if (!isfinite(xlo) || !isfinite(xhi) || !(xhi - xlo > 1e-5f)) {
        return BM_ERR_RANGE;
    }
    float x0 = fin_log_f32_s(c->spot);
    if (x0 < xlo || x0 > xhi) {
        return BM_ERR_RANGE;
    }
    float dx = (xhi - xlo) / (float)(n_s - 1u);
    float inv_dx = 1.0f / dx;
    float inv_dx2 = inv_dx * inv_dx;
    float s_hi = fin_exp_f32_s(xhi);
    float s_lo = fin_exp_f32_s(xlo);
    float alpha = 0.5f * c->vol * c->vol * inv_dx2;
    float drift = c->rate - c->div_yield - 0.5f * c->vol * c->vol;
    if (!isfinite(inv_dx) || !isfinite(inv_dx2) || !isfinite(s_hi) ||
        !isfinite(s_lo) || !(s_lo > 0.0f) || !isfinite(alpha) ||
        !isfinite(drift * inv_dx) || !isfinite(alpha * dt) ||
        !isfinite(s_hi * df_q) || !isfinite(c->strike * df_r)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_fin_heston_desc_check(const bm_fin_heston_desc *desc)
{
    if (desc == NULL || desc->batch == 0u || desc->flags != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->theta)) {
        return BM_ERR_NONFINITE;
    }
    float th = (desc->theta == 0.0f) ? 0.5f : desc->theta;
    if (desc->n_s < 16u || desc->n_s > BM_FIN_HESTON_MAX_NS || desc->n_v < 8u ||
        desc->n_v > BM_FIN_HESTON_MAX_NV || desc->n_t < 2u ||
        desc->n_t > BM_FIN_HESTON_MAX_NT || !(th >= 0.5f && th <= 1.0f)) {
        return BM_ERR_RANGE;
    }
    size_t grid_b = 0u;
    if (mul_ovf_sz((size_t)desc->batch,
                   (size_t)desc->n_s * (size_t)desc->n_v * sizeof(float),
                   &grid_b) ||
        grid_b > FIN_MAX_BYTES / 6u) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

static void heston_grid_params(const bm_fin_heston_contract *c, float *x_min_o,
                               float *x_max_o, float *dx_c_o, float *v_max_o,
                               float *dv_c_o)
{
    float x0 = fin_log_f32_s(c->spot);
    float xk = fin_log_f32_s(c->strike);
    float v_ref = fmaxf(c->v0, c->eta);
    float sig_rt = sqrtf(v_ref * c->maturity);
    float w = (c->s_span > 0.0f)
                  ? c->s_span
                  : fmaxf(4.5f * sig_rt + 1.5f * c->sigma_v * sqrtf(c->maturity),
                          2.5f);
    *x_min_o = fminf(x0, xk) - w;
    *x_max_o = fmaxf(x0, xk) + w;
    *dx_c_o = fmaxf(0.25f, 0.4f * sig_rt);
    float vmax = (c->v_max > 0.0f)
                     ? c->v_max
                     : fmaxf(fmaxf(10.0f * c->v0, 10.0f * c->eta), 5.0f);
    float dv = fmaxf(vmax / 50.0f, fminf(c->v0, c->eta));
    if (dv < 1e-3f * vmax) {
        dv = 1e-3f * vmax;
    }
    *v_max_o = vmax;
    *dv_c_o = dv;
}

bm_status bm_fin_heston_contract_check(const bm_fin_heston_contract *c,
                                       const bm_fin_heston_desc *desc)
{
    if (c == NULL || desc == NULL) {
        return BM_ERR_ARG;
    }
    bm_status ds = bm_fin_heston_desc_check(desc);
    if (ds != BM_OK) {
        return ds;
    }
    if (c->pad0 != 0u || c->pad1 != 0u || c->is_put > 1u || c->exercise > 1u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(c->spot) || !isfinite(c->strike) || !isfinite(c->rate) ||
        !isfinite(c->div_yield) || !isfinite(c->v0) || !isfinite(c->kappa) ||
        !isfinite(c->eta) || !isfinite(c->sigma_v) || !isfinite(c->rho) ||
        !isfinite(c->maturity) || !isfinite(c->v_max) || !isfinite(c->s_span)) {
        return BM_ERR_NONFINITE;
    }
    if (!(c->spot > 0.0f) || !(c->strike > 0.0f) || !(c->v0 > 0.0f) ||
        c->kappa < 0.0f || !(c->eta > 0.0f) || c->sigma_v < 0.0f ||
        !(c->maturity > 0.0f) || c->v_max < 0.0f || c->s_span < 0.0f) {
        return BM_ERR_ARG;
    }
    if (fabsf(c->rho) > 0.999f) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(c->spot / c->strike) || !isfinite(c->strike / c->spot) ||
        fabsf(fin_log_f32_s(c->spot) - fin_log_f32_s(c->strike)) > 20.0f) {
        return BM_ERR_RANGE;
    }
    if (c->v_max > 0.0f && !(c->v_max > c->v0)) {
        return BM_ERR_RANGE;
    }
    float dt = c->maturity / (float)desc->n_t;
    float df_r = fin_exp_f32_s(-c->rate * c->maturity);
    float df_q = fin_exp_f32_s(-c->div_yield * c->maturity);
    if (!isfinite(dt) || !(dt > 0.0f) || !isfinite(df_r) || !isfinite(df_q) ||
        !(df_r > 0.0f) || !(df_q > 0.0f)) {
        return BM_ERR_RANGE;
    }
    float x_min, x_max, dx_c, v_max, dv_c;
    heston_grid_params(c, &x_min, &x_max, &dx_c, &v_max, &dv_c);
    float s_hi = fin_exp_f32_s(x_max);
    float s_lo = fin_exp_f32_s(x_min);
    if (!isfinite(x_min) || !isfinite(x_max) || !(x_max - x_min > 1e-4f) ||
        !isfinite(s_hi) || !isfinite(s_lo) || !(s_lo > 0.0f) ||
        !isfinite(v_max) || !(v_max > c->v0) || !isfinite(dv_c) ||
        !(dv_c > 0.0f) || !isfinite(s_hi * df_q) ||
        !isfinite(c->strike * df_r)) {
        return BM_ERR_RANGE;
    }
    // Check finest step inverses for extreme float32 ratio safety
    float u_v = asinhf(v_max / dv_c);
    float v1 = dv_c * sinhf(u_v / (float)(desc->n_v - 1u));
    float xk = fin_log_f32_s(c->strike);
    float xi_lo = asinhf((x_min - xk) / dx_c);
    float xi_hi = asinhf((x_max - xk) / dx_c);
    float dxi = (xi_hi - xi_lo) / (float)(desc->n_s - 1u);
    float hx_min = dx_c * sinhf(dxi);
    if (!isfinite(v1) || !(v1 > 0.0f) || !isfinite(1.0f / (v1 * v1)) ||
        !isfinite(hx_min) || !(hx_min > 0.0f) ||
        !isfinite(1.0f / (hx_min * hx_min)) ||
        !isfinite(c->sigma_v * c->sigma_v * v_max / (v1 * v1))) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_fin_lsm_desc_check(const bm_fin_lsm_desc *desc)
{
    if (desc == NULL || desc->pad0 != 0u || desc->is_put > 1u) {
        return BM_ERR_ARG;
    }
    if ((desc->flags & ~BM_FIN_LSM_ANTITHETIC) != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->n_paths < 4u || desc->n_steps < 2u ||
        desc->n_steps > BM_FIN_LSM_MAX_STEPS) {
        return BM_ERR_RANGE;
    }
    if ((desc->flags & BM_FIN_LSM_ANTITHETIC) != 0u &&
        (desc->n_paths & 1u) != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->exercise_stride > desc->n_steps) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(desc->spot) || !isfinite(desc->strike) ||
        !isfinite(desc->rate) || !isfinite(desc->div_yield) ||
        !isfinite(desc->vol) || !isfinite(desc->maturity)) {
        return BM_ERR_NONFINITE;
    }
    if (!(desc->spot > 0.0f) || !(desc->strike > 0.0f) || !(desc->vol > 0.0f) ||
        !(desc->maturity > 0.0f)) {
        return BM_ERR_ARG;
    }
    float dt = desc->maturity / (float)desc->n_steps;
    float df = fin_exp_f32_s(-desc->rate * dt);
    float sig_dt = desc->vol * sqrtf(dt);
    float inv_k = 1.0f / desc->strike;
    float mu_dt =
        (desc->rate - desc->div_yield - 0.5f * desc->vol * desc->vol) * dt;
    if (!isfinite(dt) || !(dt > 0.0f) || !isfinite(df) || !(df > 0.0f) ||
        !isfinite(sig_dt) || !(sig_dt > 0.0f) || !isfinite(inv_k) ||
        !isfinite(mu_dt) || !isfinite(desc->spot * inv_k) ||
        !isfinite(desc->strike / desc->spot) ||
        fabsf(fin_log_f32_s(desc->spot) - fin_log_f32_s(desc->strike)) >
            20.0f) {
        return BM_ERR_RANGE;
    }
    size_t path_b = 0u;
    if (mul_ovf_sz((size_t)desc->n_paths, (size_t)desc->n_steps, &path_b) ||
        mul_ovf_sz(path_b, sizeof(float), &path_b) || path_b > FIN_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_fin_var_desc_check(const bm_fin_var_desc *desc)
{
    if (desc == NULL || desc->pad0 != 0u) {
        return BM_ERR_ARG;
    }
    if ((desc->flags & ~BM_FIN_VAR_ANTITHETIC) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->alpha)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->n_scen < 2u || desc->n_assets == 0u ||
        desc->n_assets > BM_FIN_VAR_MAX_ASSETS ||
        desc->n_options > BM_FIN_VAR_MAX_OPTIONS ||
        !(desc->alpha > 0.5f && desc->alpha < 1.0f)) {
        return BM_ERR_RANGE;
    }
    if ((desc->flags & BM_FIN_VAR_ANTITHETIC) != 0u &&
        (desc->n_scen & 1u) != 0u) {
        return BM_ERR_ARG;
    }
    size_t pb = 0u;
    if (mul_ovf_sz((size_t)desc->n_scen, sizeof(float), &pb) ||
        pb > FIN_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_fin_var_option_check(const bm_fin_var_option *opt,
                                  uint32_t n_assets)
{
    if (opt == NULL || opt->asset_idx >= n_assets || opt->is_put > 1u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(opt->position) || !isfinite(opt->spot) ||
        !isfinite(opt->strike) || !isfinite(opt->rate) ||
        !isfinite(opt->div_yield) || !isfinite(opt->vol) ||
        !isfinite(opt->maturity) || !isfinite(opt->base_price)) {
        return BM_ERR_NONFINITE;
    }
    if (!(opt->spot > 0.0f) || !(opt->strike > 0.0f) || !(opt->vol > 0.0f) ||
        !(opt->maturity > 0.0f)) {
        return BM_ERR_ARG;
    }
    float vst = opt->vol * sqrtf(opt->maturity);
    float df_r = fin_exp_f32_s(-opt->rate * opt->maturity);
    float df_q = fin_exp_f32_s(-opt->div_yield * opt->maturity);
    if (!isfinite(vst) || !(vst > 0.0f) || !isfinite(1.0f / vst) ||
        !isfinite(df_r) || !isfinite(df_q) || !isfinite(opt->spot * df_q) ||
        !isfinite(opt->strike * df_r)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 1A: Batched Analytic BSM + 5 Exact Greeks (10-Core NEON)
// ---------------------------------------------------------------------------

static inline void bsm_eval_scalar(float s, float k, float r, float q,
                                   float vol, float t, uint8_t put,
                                   float *price, float *delta, float *gamma,
                                   float *vega, float *theta, float *rho)
{
    if (!isfinite(s) || !isfinite(k) || !isfinite(r) || !isfinite(q) ||
        !isfinite(vol) || !isfinite(t) || !(s > 0.0f) || !(k > 0.0f) ||
        !(vol > 0.0f) || !(t > 0.0f)) {
        *price = NAN;
        *delta = NAN;
        *gamma = NAN;
        *vega = NAN;
        *theta = NAN;
        *rho = NAN;
        return;
    }
    float sqrt_t = sqrtf(t);
    float vst = vol * sqrt_t;
    float d1 =
        (fin_log_f32_s(s) - fin_log_f32_s(k) + (r - q + 0.5f * vol * vol) * t) /
        vst;
    float d2 = d1 - vst;
    float df_q = fin_exp_f32_s(-q * t);
    float df_r = fin_exp_f32_s(-r * t);
    float sd = s * df_q;
    float kd = k * df_r;
    float pdf1 = FIN_INV_SQRT2PI_F * fin_exp_f32_s(-0.5f * d1 * d1);
    float sd_pdf1 = sd * pdf1;
    float gam = (df_q * pdf1) / (s * vst);
    float veg = sd_pdf1 * sqrt_t;
    float theta_core = -(sd_pdf1 * vol) / (2.0f * sqrt_t);

    if (put == 0u) {
        float n1 = fin_norm_cdf_f32_s(d1);
        float n2 = fin_norm_cdf_f32_s(d2);
        *price = fmaf(sd, n1, -kd * n2);
        *delta = df_q * n1;
        *gamma = gam;
        *vega = veg;
        *theta = theta_core - r * kd * n2 + q * sd * n1;
        *rho = kd * t * n2;
    } else {
        float nm1 = fin_norm_cdf_f32_s(-d1);
        float nm2 = fin_norm_cdf_f32_s(-d2);
        *price = fmaf(kd, nm2, -sd * nm1);
        *delta = -df_q * nm1;
        *gamma = gam;
        *vega = veg;
        *theta = theta_core + r * kd * nm2 - q * sd * nm1;
        *rho = -kd * t * nm2;
    }
}

typedef struct bsm_job {
    uint32_t total_n;
    uint32_t i0;
    uint32_t i1;
    uint32_t parts;
    const float *spot;
    const float *strike;
    const float *rate;
    const float *div_yield;
    const float *vol;
    const float *maturity;
    const uint8_t *is_put;
    float *out;
} bsm_job;

static void bsm_worker(void *ctx, uint32_t idx)
{
    const bsm_job *J = (const bsm_job *)ctx;
    const uint32_t cnt = J->i1 - J->i0;
    const uint32_t lo =
        J->i0 + (uint32_t)(((uint64_t)cnt * (uint64_t)idx) / J->parts);
    const uint32_t hi =
        J->i0 + (uint32_t)(((uint64_t)cnt * (uint64_t)(idx + 1u)) / J->parts);
    const size_t N = (size_t)J->total_n;
    float *out_p = J->out;
    float *out_d = J->out + N;
    float *out_g = J->out + 2u * N;
    float *out_v = J->out + 3u * N;
    float *out_th = J->out + 4u * N;
    float *out_rh = J->out + 5u * N;

    uint32_t i = lo;
    const float32x4_t v_half = vdupq_n_f32(0.5f);
    const float32x4_t v_neg_half = vdupq_n_f32(-0.5f);
    const float32x4_t v_inv_s2pi = vdupq_n_f32(FIN_INV_SQRT2PI_F);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const uint32x4_t v_exp_mask = vdupq_n_u32(0x7f800000u);

    for (; i + 4u <= hi; i += 4u) {
        float32x4_t s = vld1q_f32(J->spot + i);
        float32x4_t k = vld1q_f32(J->strike + i);
        float32x4_t r = vld1q_f32(J->rate + i);
        float32x4_t q =
            J->div_yield ? vld1q_f32(J->div_yield + i) : v_zero;
        float32x4_t vol = vld1q_f32(J->vol + i);
        float32x4_t t = vld1q_f32(J->maturity + i);

        // Normal positive & finite fast-path guard
        uint32x4_t s_norm = vandq_u32(
            vcgtq_u32(vreinterpretq_u32_f32(s), vdupq_n_u32(0x007fffffu)),
            vcltq_u32(vreinterpretq_u32_f32(s), v_exp_mask));
        uint32x4_t k_norm = vandq_u32(
            vcgtq_u32(vreinterpretq_u32_f32(k), vdupq_n_u32(0x007fffffu)),
            vcltq_u32(vreinterpretq_u32_f32(k), v_exp_mask));
        uint32x4_t vol_ok = vandq_u32(
            vcgtq_f32(vol, v_zero),
            vcltq_u32(vreinterpretq_u32_f32(vol), v_exp_mask));
        uint32x4_t t_ok = vandq_u32(
            vcgtq_f32(t, v_zero),
            vcltq_u32(vreinterpretq_u32_f32(t), v_exp_mask));
        uint32x4_t rq_ok = vandq_u32(
            vcltq_u32(vandq_u32(vreinterpretq_u32_f32(r),
                                vdupq_n_u32(0x7fffffffu)),
                      v_exp_mask),
            vcltq_u32(vandq_u32(vreinterpretq_u32_f32(q),
                                vdupq_n_u32(0x7fffffffu)),
                      v_exp_mask));
        uint32x4_t ok = vandq_u32(vandq_u32(s_norm, k_norm),
                                  vandq_u32(vandq_u32(vol_ok, t_ok), rq_ok));

        if (vminvq_u32(ok) == 0u) {
            for (uint32_t j = 0u; j < 4u; j++) {
                uint32_t ii = i + j;
                bsm_eval_scalar(J->spot[ii], J->strike[ii], J->rate[ii],
                                J->div_yield ? J->div_yield[ii] : 0.0f,
                                J->vol[ii], J->maturity[ii],
                                J->is_put ? J->is_put[ii] : 0u, &out_p[ii],
                                &out_d[ii], &out_g[ii], &out_v[ii],
                                &out_th[ii], &out_rh[ii]);
            }
            continue;
        }

        float32x4_t sqrt_t = vsqrtq_f32(t);
        float32x4_t vst = vmulq_f32(vol, sqrt_t);
        float32x4_t lsk = vsubq_f32(fin_log_norm_f32_v(s), fin_log_norm_f32_v(k));
        float32x4_t drift =
            vfmaq_f32(vsubq_f32(r, q), v_half, vmulq_f32(vol, vol));
        float32x4_t d1 = vdivq_f32(vfmaq_f32(lsk, drift, t), vst);
        float32x4_t d2 = vsubq_f32(d1, vst);

        float32x4_t df_q = fin_exp_f32_v(vnegq_f32(vmulq_f32(q, t)));
        float32x4_t df_r = fin_exp_f32_v(vnegq_f32(vmulq_f32(r, t)));
        float32x4_t sd = vmulq_f32(s, df_q);
        float32x4_t kd = vmulq_f32(k, df_r);

        float32x4_t pdf1 =
            vmulq_f32(v_inv_s2pi,
                      fin_exp_f32_v(vmulq_f32(v_neg_half, vmulq_f32(d1, d1))));
        float32x4_t sd_pdf1 = vmulq_f32(sd, pdf1);
        float32x4_t gam =
            vdivq_f32(vmulq_f32(df_q, pdf1), vmulq_f32(s, vst));
        float32x4_t veg = vmulq_f32(sd_pdf1, sqrt_t);
        float32x4_t theta_core = vnegq_f32(
            vdivq_f32(vmulq_f32(sd_pdf1, vol), vaddq_f32(sqrt_t, sqrt_t)));

        uint32x4_t put_m = vdupq_n_u32(0u);
        if (J->is_put != NULL) {
            uint32_t pm[4] = {J->is_put[i] ? 0xffffffffu : 0u,
                              J->is_put[i + 1u] ? 0xffffffffu : 0u,
                              J->is_put[i + 2u] ? 0xffffffffu : 0u,
                              J->is_put[i + 3u] ? 0xffffffffu : 0u};
            put_m = vld1q_u32(pm);
        }

        // Compute sign-flipped d1/d2 so one pair of norm_cdf calls serves both
        // calls (+d1, +d2) and puts (-d1, -d2) with zero cancellation!
        float32x4_t sd1 = vbslq_f32(put_m, vnegq_f32(d1), d1);
        float32x4_t sd2 = vbslq_f32(put_m, vnegq_f32(d2), d2);
        float32x4_t n1 = fin_norm_cdf_f32_v(sd1);
        float32x4_t n2 = fin_norm_cdf_f32_v(sd2);

        float32x4_t sdn1 = vmulq_f32(sd, n1);
        float32x4_t kdn2 = vmulq_f32(kd, n2);
        float32x4_t price_c = vsubq_f32(sdn1, kdn2);
        float32x4_t price = vbslq_f32(put_m, vnegq_f32(price_c), price_c);

        float32x4_t dfqn1 = vmulq_f32(df_q, n1);
        float32x4_t delta = vbslq_f32(put_m, vnegq_f32(dfqn1), dfqn1);

        float32x4_t rkdn2 = vmulq_f32(r, kdn2);
        float32x4_t qsdn1 = vmulq_f32(q, sdn1);
        float32x4_t th_adj = vsubq_f32(qsdn1, rkdn2);
        float32x4_t theta =
            vbslq_f32(put_m, vsubq_f32(theta_core, th_adj),
                      vaddq_f32(theta_core, th_adj));

        float32x4_t rho_c = vmulq_f32(kdn2, t);
        float32x4_t rho = vbslq_f32(put_m, vnegq_f32(rho_c), rho_c);

        vst1q_f32(out_p + i, price);
        vst1q_f32(out_d + i, delta);
        vst1q_f32(out_g + i, gam);
        vst1q_f32(out_v + i, veg);
        vst1q_f32(out_th + i, theta);
        vst1q_f32(out_rh + i, rho);
    }
    for (; i < hi; i++) {
        bsm_eval_scalar(J->spot[i], J->strike[i], J->rate[i],
                        J->div_yield ? J->div_yield[i] : 0.0f, J->vol[i],
                        J->maturity[i], J->is_put ? J->is_put[i] : 0u,
                        &out_p[i], &out_d[i], &out_g[i], &out_v[i], &out_th[i],
                        &out_rh[i]);
    }
}

__attribute__((visibility("hidden"))) void bm_cpu_fin_bsm_greeks_range_f32(
    uint32_t total_n, uint32_t i0, uint32_t i1, const float *spot,
    const float *strike, const float *rate, const float *div_yield,
    const float *vol, const float *maturity, const uint8_t *is_put, float *out,
    uint32_t threads)
{
    if (i1 <= i0) {
        return;
    }
    uint32_t cnt = i1 - i0;
    uint32_t nt = resolve_threads(threads, (uint64_t)cnt, 4096u);
    bsm_job job = {
        .total_n = total_n,
        .i0 = i0,
        .i1 = i1,
        .parts = nt,
        .spot = spot,
        .strike = strike,
        .rate = rate,
        .div_yield = div_yield,
        .vol = vol,
        .maturity = maturity,
        .is_put = is_put,
        .out = out,
    };
    if (nt == 1u) {
        bsm_worker(&job, 0u);
    } else {
        bm_sme_pool_run(bsm_worker, &job, nt);
    }
}

bm_status bm_cpu_fin_bsm_greeks_f32(
    const bm_fin_bsm_desc *desc, const float *spot, const float *strike,
    const float *rate, const float *div_yield, const float *vol,
    const float *maturity, const uint8_t *is_put, float *out,
    const bm_fin_params *params)
{
    bm_status st = bm_fin_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    st = bm_fin_bsm_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (spot == NULL || strike == NULL || rate == NULL || vol == NULL ||
        maturity == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t n = (size_t)desc->n;
    const size_t fb = n * sizeof(float);
    const size_t ob = bm_fin_bsm_out_bytes(desc->n);
    const ptr_range outs[1] = {{out, ob}};
    const ptr_range ins[7] = {
        {spot, fb},
        {strike, fb},
        {rate, fb},
        {div_yield, div_yield ? fb : 0u},
        {vol, fb},
        {maturity, fb},
        {is_put, is_put ? n : 0u},
    };
    if (check_all_overlaps(outs, 1u, ins, 7u)) {
        return BM_ERR_ARG;
    }
    uint32_t req = params ? params->threads : 0u;
    bm_cpu_fin_bsm_greeks_range_f32(desc->n, 0u, desc->n, spot, strike, rate,
                                    div_yield, vol, maturity, is_put, out, req);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 1B: Safeguarded Halley / Log-Price Implied Volatility Inversion
// ---------------------------------------------------------------------------

static inline void bsm_otm_eval(float sd, float kd, float x, float sqrt_t,
                                float vol, int otm_put, float *price_o,
                                float *vega_o, float *d1d2_o)
{
    float vst = vol * sqrt_t;
    float half_vst = 0.5f * vst;
    float d1 = x / vst + half_vst;
    float d2 = d1 - vst;
    float pdf1 = FIN_INV_SQRT2PI_F * fin_exp_f32_s(-0.5f * d1 * d1);
    *vega_o = sd * pdf1 * sqrt_t;
    *d1d2_o = d1 * d2;
    if (otm_put) {
        float nm1 = fin_norm_cdf_f32_s(-d1);
        float nm2 = fin_norm_cdf_f32_s(-d2);
        *price_o = fmaxf(fmaf(kd, nm2, -sd * nm1), 0.0f);
    } else {
        float n1 = fin_norm_cdf_f32_s(d1);
        float n2 = fin_norm_cdf_f32_s(d2);
        *price_o = fmaxf(fmaf(sd, n1, -kd * n2), 0.0f);
    }
}

static inline float iv_invert_scalar(float price, float spot, float strike,
                                     float rate, float div_yield, float mat,
                                     uint8_t is_put, uint32_t max_iters,
                                     float tol, float vol_min, float vol_max,
                                     uint8_t *status_o)
{
    if (!isfinite(price) || !isfinite(spot) || !isfinite(strike) ||
        !isfinite(rate) || !isfinite(div_yield) || !isfinite(mat)) {
        *status_o = (uint8_t)BM_FIN_IV_NON_FINITE;
        return NAN;
    }
    if (!(spot > 0.0f) || !(strike > 0.0f) || !(mat > 0.0f) || price < 0.0f) {
        *status_o = (uint8_t)BM_FIN_IV_OUT_OF_BOUNDS;
        return 0.0f;
    }
    float df_q = fin_exp_f32_s(-div_yield * mat);
    float df_r = fin_exp_f32_s(-rate * mat);
    float sd = spot * df_q;
    float kd = strike * df_r;
    if (!isfinite(sd) || !isfinite(kd) || !(sd > 0.0f) || !(kd > 0.0f)) {
        *status_o = (uint8_t)BM_FIN_IV_OUT_OF_BOUNDS;
        return 0.0f;
    }

    float intrinsic =
        is_put ? fmaxf(kd - sd, 0.0f) : fmaxf(sd - kd, 0.0f);
    float upper = is_put ? kd : sd;
    float time_val = price - intrinsic;
    if (!(time_val > 0.0f) || !(price < upper)) {
        *status_o = (uint8_t)BM_FIN_IV_OUT_OF_BOUNDS;
        return 0.0f;
    }

    float scale = fmaxf(sd, kd);
    float tol_abs = tol * fmaxf(scale, 1e-30f);
    float tol_iter = fminf(tol_abs, fmaxf(tol * time_val, 1e-7f * scale));

    int otm_put = (sd > kd) ? 1 : 0;
    float x = fin_log_f32_s(sd) - fin_log_f32_s(kd);
    float sqrt_t = sqrtf(mat);

    float p_lo, v_lo, d_lo;
    bsm_otm_eval(sd, kd, x, sqrt_t, vol_min, otm_put, &p_lo, &v_lo, &d_lo);
    if (time_val < p_lo) {
        if (p_lo - time_val <= tol_abs) {
            *status_o = (uint8_t)BM_FIN_IV_CONVERGED;
            return vol_min;
        }
        *status_o = (uint8_t)BM_FIN_IV_OUT_OF_BOUNDS;
        return 0.0f;
    }

    float p_hi, v_hi, d_hi;
    bsm_otm_eval(sd, kd, x, sqrt_t, vol_max, otm_put, &p_hi, &v_hi, &d_hi);
    if (time_val > p_hi) {
        if (time_val - p_hi <= tol_abs) {
            *status_o = (uint8_t)BM_FIN_IV_CONVERGED;
            return vol_max;
        }
        *status_o = (uint8_t)BM_FIN_IV_OUT_OF_BOUNDS;
        return 0.0f;
    }

    float lo = vol_min;
    float hi = vol_max;
    float ax = fabsf(x);
    float sig_infl = sqrtf((2.0f * ax) / mat);
    float sig_mid = fminf(fmaxf(sig_infl, lo), hi);
    float p_infl = 0.0f, v_infl = 0.0f, d_infl = 0.0f;
    int use_log = 0;
    float log_target = 0.0f;
    float sigma = 0.5f * (lo + hi);

    if (ax > 1e-4f && sig_mid > lo && sig_mid < hi) {
        bsm_otm_eval(sd, kd, x, sqrt_t, sig_mid, otm_put, &p_infl, &v_infl,
                     &d_infl);
        if (p_infl < time_val) {
            lo = sig_mid;
            // Concave region: linear Halley
            float bs_g = (FIN_SQRT2PI_F / sqrt_t) * (time_val / scale);
            sigma = fmaxf(sig_mid, bs_g);
            if (!(sigma > lo && sigma < hi)) {
                sigma = 0.5f * (lo + hi);
            }
        } else {
            hi = sig_mid;
            // Convex deep-OTM region: log-price Halley
            use_log = 1;
            log_target = fin_log_f32_s(time_val);
            float lr = fmaxf(2.0f * (fin_log_f32_s(scale) - log_target), 0.5f);
            float g0 = ax / (sqrt_t * sqrtf(lr));
            sigma = (g0 > lo && g0 < hi) ? g0 : (0.5f * (lo + hi));
        }
    } else {
        float bs_g = (FIN_SQRT2PI_F / sqrt_t) * (time_val / scale);
        sigma = (bs_g > lo && bs_g < hi) ? bs_g : (0.5f * (lo + hi));
        if (time_val < 1e-3f * scale && ax > 0.1f) {
            use_log = 1;
            log_target = fin_log_f32_s(time_val);
        }
    }

    for (uint32_t it = 0u; it < max_iters; it++) {
        float p, vega, d1d2;
        bsm_otm_eval(sd, kd, x, sqrt_t, sigma, otm_put, &p, &vega, &d1d2);
        float diff = p - time_val;
        if (diff < 0.0f) {
            if (sigma > lo) {
                lo = sigma;
            }
        } else {
            if (sigma < hi) {
                hi = sigma;
            }
        }
        if (fabsf(diff) <= tol_iter ||
            (hi - lo) <= 1e-6f * fmaxf(1.0f, sigma)) {
            break;
        }
        float ds;
        if (use_log && p > 1e-36f && vega > 1e-36f) {
            float g = fin_log_f32_s(p) - log_target;
            float gp = vega / p;
            float h = g / gp;
            float gpp_gp = (d1d2 / sigma) - gp;
            float denom = 1.0f - 0.5f * h * gpp_gp;
            ds = (denom > 0.25f && denom < 4.0f) ? (-h / denom) : (-h);
        } else if (vega > 1e-36f) {
            float h = diff / vega;
            float denom = 1.0f - 0.5f * h * (d1d2 / sigma);
            ds = (denom > 0.25f && denom < 4.0f) ? (-h / denom) : (-h);
        } else {
            ds = 0.5f * (lo + hi) - sigma;
        }
        float cand = sigma + ds;
        if (!isfinite(cand) || !(cand > lo && cand < hi)) {
            cand = 0.5f * (lo + hi);
        }
        float moved = fabsf(cand - sigma);
        sigma = cand;
        if (moved <= 1e-7f * fmaxf(1.0f, sigma) && fabsf(diff) <= tol_abs) {
            break;
        }
    }

    *status_o = (uint8_t)BM_FIN_IV_CONVERGED;
    return sigma;
}

typedef struct iv_job {
    uint32_t i0;
    uint32_t i1;
    uint32_t parts;
    uint32_t max_iters;
    float tol;
    float vol_min;
    float vol_max;
    const float *price;
    const float *spot;
    const float *strike;
    const float *rate;
    const float *div_yield;
    const float *maturity;
    const uint8_t *is_put;
    float *iv_out;
    uint8_t *status_out;
} iv_job;

static void iv_worker(void *ctx, uint32_t idx)
{
    const iv_job *J = (const iv_job *)ctx;
    const uint32_t cnt = J->i1 - J->i0;
    const uint32_t lo =
        J->i0 + (uint32_t)(((uint64_t)cnt * (uint64_t)idx) / J->parts);
    const uint32_t hi =
        J->i0 + (uint32_t)(((uint64_t)cnt * (uint64_t)(idx + 1u)) / J->parts);
    for (uint32_t i = lo; i < hi; i++) {
        uint8_t st = 0u;
        float iv = iv_invert_scalar(
            J->price[i], J->spot[i], J->strike[i], J->rate[i],
            J->div_yield ? J->div_yield[i] : 0.0f, J->maturity[i],
            J->is_put ? J->is_put[i] : 0u, J->max_iters, J->tol, J->vol_min,
            J->vol_max, &st);
        J->iv_out[i] = iv;
        if (J->status_out != NULL) {
            J->status_out[i] = st;
        }
    }
}

__attribute__((visibility("hidden"))) void bm_cpu_fin_implied_vol_range_f32(
    const bm_fin_iv_desc *desc, uint32_t i0, uint32_t i1, const float *price,
    const float *spot, const float *strike, const float *rate,
    const float *div_yield, const float *maturity, const uint8_t *is_put,
    float *iv_out, uint8_t *status_out, uint32_t threads)
{
    if (i1 <= i0) {
        return;
    }
    uint32_t cnt = i1 - i0;
    uint32_t nt = resolve_threads(threads, (uint64_t)cnt, 1024u);
    iv_job job = {
        .i0 = i0,
        .i1 = i1,
        .parts = nt,
        .max_iters = desc->max_iters == 0u ? 32u : desc->max_iters,
        .tol = desc->tol == 0.0f ? 1e-6f : desc->tol,
        .vol_min = desc->vol_min == 0.0f ? 1e-4f : desc->vol_min,
        .vol_max = desc->vol_max == 0.0f ? 10.0f : desc->vol_max,
        .price = price,
        .spot = spot,
        .strike = strike,
        .rate = rate,
        .div_yield = div_yield,
        .maturity = maturity,
        .is_put = is_put,
        .iv_out = iv_out,
        .status_out = status_out,
    };
    if (nt == 1u) {
        iv_worker(&job, 0u);
    } else {
        bm_sme_pool_run(iv_worker, &job, nt);
    }
}

bm_status bm_cpu_fin_implied_vol_f32(
    const bm_fin_iv_desc *desc, const float *price, const float *spot,
    const float *strike, const float *rate, const float *div_yield,
    const float *maturity, const uint8_t *is_put, float *iv_out,
    uint8_t *status_out, const bm_fin_params *params)
{
    bm_status st = bm_fin_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    st = bm_fin_iv_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (price == NULL || spot == NULL || strike == NULL || rate == NULL ||
        maturity == NULL || iv_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t n = (size_t)desc->n;
    const size_t fb = n * sizeof(float);
    const ptr_range outs[2] = {
        {iv_out, fb},
        {status_out, status_out ? n : 0u},
    };
    const ptr_range ins[7] = {
        {price, fb},
        {spot, fb},
        {strike, fb},
        {rate, fb},
        {div_yield, div_yield ? fb : 0u},
        {maturity, fb},
        {is_put, is_put ? n : 0u},
    };
    if (check_all_overlaps(outs, 2u, ins, 7u)) {
        return BM_ERR_ARG;
    }
    uint32_t req = params ? params->threads : 0u;
    bm_cpu_fin_implied_vol_range_f32(desc, 0u, desc->n, price, spot, strike,
                                     rate, div_yield, maturity, is_put, iv_out,
                                     status_out, req);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2: Batched 1D Black-Scholes Crank-Nicolson & Rannacher PDE Solver
// ---------------------------------------------------------------------------

static inline void pde1d_bc(const bm_fin_pde1d_contract *c, float s_lo,
                            float s_hi, float tau, float *bc_lo, float *bc_hi)
{
    float df_r = fin_exp_f32_s(-c->rate * tau);
    float df_q = fin_exp_f32_s(-c->div_yield * tau);
    if (c->barrier_type == BM_FIN_BARRIER_DOWN_OUT || c->is_put == 0u) {
        *bc_lo = 0.0f;
    } else {
        float asym = fmaxf(c->strike * df_r - s_lo * df_q, 0.0f);
        if (c->exercise == BM_FIN_AMERICAN) {
            float pay = fmaxf(c->strike - s_lo, 0.0f);
            asym = fmaxf(asym, pay);
        }
        *bc_lo = asym;
    }
    if (c->barrier_type == BM_FIN_BARRIER_UP_OUT || c->is_put != 0u) {
        *bc_hi = 0.0f;
    } else {
        float asym = fmaxf(s_hi * df_q - c->strike * df_r, 0.0f);
        if (c->exercise == BM_FIN_AMERICAN) {
            float pay = fmaxf(s_hi - c->strike, 0.0f);
            asym = fmaxf(asym, pay);
        }
        *bc_hi = asym;
    }
}

static void pde1d_solve_one(const bm_fin_pde1d_contract *c, uint32_t n_s,
                            uint32_t n_t, float *work, float *price_o,
                            float *delta_o, float *gamma_o)
{
    if ((c->barrier_type == BM_FIN_BARRIER_DOWN_OUT &&
         c->spot <= c->barrier) ||
        (c->barrier_type == BM_FIN_BARRIER_UP_OUT && c->spot >= c->barrier)) {
        *price_o = 0.0f;
        if (delta_o) {
            *delta_o = 0.0f;
        }
        if (gamma_o) {
            *gamma_o = 0.0f;
        }
        return;
    }

    float xlo = 0.0f, xhi = 0.0f;
    pde1d_grid_bounds(c, &xlo, &xhi);
    float dx = (xhi - xlo) / (float)(n_s - 1u);
    float inv_dx = 1.0f / dx;
    float dt = c->maturity / (float)n_t;

    float alpha = 0.5f * c->vol * c->vol * inv_dx * inv_dx;
    float drift = c->rate - c->div_yield - 0.5f * c->vol * c->vol;
    float beta = 0.5f * drift * inv_dx;
    float l_op, d_op, u_op;
    if (fabsf(beta) <= alpha) {
        l_op = alpha - beta;
        d_op = -2.0f * alpha - c->rate;
        u_op = alpha + beta;
    } else if (drift >= 0.0f) {
        l_op = alpha;
        u_op = alpha + drift * inv_dx;
        d_op = -2.0f * alpha - drift * inv_dx - c->rate;
    } else {
        l_op = alpha - drift * inv_dx;
        u_op = alpha;
        d_op = -2.0f * alpha + drift * inv_dx - c->rate;
    }

    // work layout: V[n_s], payoff[n_s], rhs[n_s], c_prime[n_s], inv_b[n_s]
    float *V = work;
    float *pay = work + n_s;
    float *rhs = work + 2u * n_s;
    float *cp = work + 3u * n_s;
    float *ib = work + 4u * n_s;

    float s_lo = fin_exp_f32_s(xlo);
    float s_hi = fin_exp_f32_s(xhi);

    for (uint32_t i = 0u; i < n_s; i++) {
        float si = fin_exp_f32_s(xlo + (float)i * dx);
        float p = c->is_put ? fmaxf(c->strike - si, 0.0f)
                            : fmaxf(si - c->strike, 0.0f);
        pay[i] = p;
        V[i] = p;
    }
    if (c->barrier_type == BM_FIN_BARRIER_DOWN_OUT) {
        V[0] = 0.0f;
        pay[0] = 0.0f;
    }
    if (c->barrier_type == BM_FIN_BARRIER_UP_OUT) {
        V[n_s - 1u] = 0.0f;
        pay[n_s - 1u] = 0.0f;
    }

    const uint32_t m = n_s - 2u; // interior nodes 1..n_s-2
    const uint32_t total_steps = n_t + 1u;
    float tau = 0.0f;

    // Pre-factor CN matrix once (steps >= 2)
    const float a_cn = -0.5f * dt * l_op;
    const float b_cn = 1.0f - 0.5f * dt * d_op;
    const float c_cn = -0.5f * dt * u_op;

    const int am_plain = (c->exercise == BM_FIN_AMERICAN &&
                          c->barrier_type == BM_FIN_BARRIER_NONE);
    const int am_barrier = (c->exercise == BM_FIN_AMERICAN &&
                            c->barrier_type != BM_FIN_BARRIER_NONE);

    // Pre-factor standard Thomas for European / Barrier
    int cn_factored = 0;

    for (uint32_t st = 0u; st < total_steps; st++) {
        const int is_ran = (st < 2u);
        const float step_dt = is_ran ? (0.5f * dt) : dt;
        const float th = is_ran ? 1.0f : 0.5f;
        tau += step_dt;

        const float a = is_ran ? (-step_dt * l_op) : a_cn;
        const float b = is_ran ? (1.0f - step_dt * d_op) : b_cn;
        const float cu = is_ran ? (-step_dt * u_op) : c_cn;

        float bc_lo = 0.0f, bc_hi = 0.0f;
        pde1d_bc(c, s_lo, s_hi, tau, &bc_lo, &bc_hi);

        if (is_ran) {
            for (uint32_t i = 0u; i < m; i++) {
                rhs[i] = V[i + 1u];
            }
        } else {
            const float w_ex = (1.0f - th) * step_dt;
            const float ra = w_ex * l_op;
            const float rc = w_ex * u_op;
            const float rr = 1.0f - w_ex * c->rate;
            for (uint32_t i = 0u; i < m; i++) {
                float vc = V[i + 1u];
                rhs[i] = fmaf(rr, vc, fmaf(ra, V[i] - vc, rc * (V[i + 2u] - vc)));
            }
        }
        rhs[0] -= a * bc_lo;
        rhs[m - 1u] -= cu * bc_hi;

        if (am_plain) {
            if (c->is_put) {
                // Exact Brennan-Schwartz for American Put:
                // Backward elimination (upper diagonal cu), forward sub with max(pay)
                ib[m - 1u] = b;
                cp[m - 1u] = rhs[m - 1u];
                for (uint32_t k = m - 1u; k > 0u; k--) {
                    float mult = cu / ib[k];
                    ib[k - 1u] = b - mult * a;
                    cp[k - 1u] = rhs[k - 1u] - mult * cp[k];
                }
                V[0] = bc_lo;
                V[n_s - 1u] = bc_hi;
                float prev = fmaxf(pay[1], cp[0] / ib[0]);
                V[1] = prev;
                for (uint32_t k = 1u; k < m; k++) {
                    float cand = (cp[k] - a * prev) / ib[k];
                    prev = fmaxf(pay[k + 1u], cand);
                    V[k + 1u] = prev;
                }
            } else {
                // Exact Brennan-Schwartz for American Call:
                // Forward elimination (lower diagonal a), backward sub with max(pay)
                ib[0] = b;
                cp[0] = rhs[0];
                for (uint32_t k = 1u; k < m; k++) {
                    float mult = a / ib[k - 1u];
                    ib[k] = b - mult * cu;
                    cp[k] = rhs[k] - mult * cp[k - 1u];
                }
                V[0] = bc_lo;
                V[n_s - 1u] = bc_hi;
                float next = fmaxf(pay[m], cp[m - 1u] / ib[m - 1u]);
                V[m] = next;
                for (uint32_t k = m - 1u; k > 0u; k--) {
                    float cand = (cp[k - 1u] - cu * next) / ib[k - 1u];
                    next = fmaxf(pay[k], cand);
                    V[k] = next;
                }
            }
        } else if (am_barrier) {
            // Exact Howard Policy Iteration for American Barrier LCP
            V[0] = bc_lo;
            V[n_s - 1u] = bc_hi;
            for (int hit = 0; hit < 16; hit++) {
                // Build active-set tridiagonal & solve via Thomas
                int changed = 0;
                // Forward sweep
                float prev_c = 0.0f;
                float prev_r = 0.0f;
                for (uint32_t k = 0u; k < m; k++) {
                    float vl = (k == 0u) ? bc_lo : V[k];
                    float vr = (k + 1u == m) ? bc_hi : V[k + 2u];
                    float r_k = rhs[k] + (k == 0u ? a * bc_lo : 0.0f) +
                                (k + 1u == m ? cu * bc_hi : 0.0f);
                    int act = (fmaf(a, vl, fmaf(b, pay[k + 1u], cu * vr)) > r_k);
                    float ak = act ? 0.0f : a;
                    float bk = act ? 1.0f : b;
                    float ck = act ? 0.0f : cu;
                    float rk = act ? pay[k + 1u] : rhs[k];
                    float inv_d = 1.0f / (bk - ak * prev_c);
                    prev_c = ck * inv_d;
                    prev_r = (rk - ak * prev_r) * inv_d;
                    cp[k] = prev_c;
                    ib[k] = prev_r;
                }
                float nxt = ib[m - 1u];
                if (fabsf(nxt - V[m]) > 1e-6f * fmaxf(1.0f, fabsf(nxt))) {
                    changed = 1;
                }
                V[m] = nxt;
                for (uint32_t k = m - 1u; k > 0u; k--) {
                    nxt = ib[k - 1u] - cp[k - 1u] * nxt;
                    if (fabsf(nxt - V[k]) > 1e-6f * fmaxf(1.0f, fabsf(nxt))) {
                        changed = 1;
                    }
                    V[k] = nxt;
                }
                if (!changed) {
                    break;
                }
            }
        } else {
            // European or European Barrier: Thomas with pre-factored CN
            if (is_ran || !cn_factored) {
                float inv_d = 1.0f / b;
                ib[0] = inv_d;
                cp[0] = cu * inv_d;
                for (uint32_t k = 1u; k < m; k++) {
                    inv_d = 1.0f / (b - a * cp[k - 1u]);
                    ib[k] = inv_d;
                    cp[k] = cu * inv_d;
                }
                if (!is_ran) {
                    cn_factored = 1;
                }
            }
            float y = rhs[0] * ib[0];
            V[1] = y;
            for (uint32_t k = 1u; k < m; k++) {
                y = (rhs[k] - a * y) * ib[k];
                V[k + 1u] = y;
            }
            for (uint32_t k = m - 1u; k > 0u; k--) {
                V[k] -= cp[k - 1u] * V[k + 1u];
            }
            V[0] = bc_lo;
            V[n_s - 1u] = bc_hi;
        }
    }

    // Cubic Lagrange interpolation at x0 = ln(spot) + exact Delta / Gamma
    float x0 = fin_log_f32_s(c->spot);
    float u_pos = (x0 - xlo) * inv_dx;
    int32_t idx = clamp_f32_to_i32(floorf(u_pos), 0, (int32_t)n_s - 2);
    float t = u_pos - (float)idx;
    if (t < 0.0f) {
        t = 0.0f;
    } else if (t > 1.0f) {
        t = 1.0f;
    }

    float val = 0.0f, dv_dx = 0.0f, d2v_dx2 = 0.0f;
    if (idx >= 1 && idx <= (int32_t)n_s - 3) {
        float y0 = V[idx - 1];
        float y1 = V[idx];
        float y2 = V[idx + 1];
        float y3 = V[idx + 2];
        float w0 = -t * (t - 1.0f) * (t - 2.0f) * (1.0f / 6.0f);
        float w1 = (t + 1.0f) * (t - 1.0f) * (t - 2.0f) * 0.5f;
        float w2 = -(t + 1.0f) * t * (t - 2.0f) * 0.5f;
        float w3 = (t + 1.0f) * t * (t - 1.0f) * (1.0f / 6.0f);
        val = w0 * y0 + w1 * y1 + w2 * y2 + w3 * y3;

        float dw0 = -(3.0f * t * t - 6.0f * t + 2.0f) * (1.0f / 6.0f);
        float dw1 = (3.0f * t * t - 4.0f * t - 1.0f) * 0.5f;
        float dw2 = -(3.0f * t * t - 2.0f * t - 2.0f) * 0.5f;
        float dw3 = (3.0f * t * t - 1.0f) * (1.0f / 6.0f);
        dv_dx = (dw0 * y0 + dw1 * y1 + dw2 * y2 + dw3 * y3) * inv_dx;

        float d2w0 = -(t - 1.0f);
        float d2w1 = (3.0f * t - 2.0f);
        float d2w2 = -(3.0f * t - 1.0f);
        float d2w3 = t;
        d2v_dx2 =
            (d2w0 * y0 + d2w1 * y1 + d2w2 * y2 + d2w3 * y3) * inv_dx * inv_dx;
    } else {
        float y1 = V[idx];
        float y2 = V[idx + 1];
        val = fmaf(t, y2 - y1, y1);
        dv_dx = (y2 - y1) * inv_dx;
        if (idx == 0) {
            d2v_dx2 = (V[2] - 2.0f * V[1] + V[0]) * inv_dx * inv_dx;
        } else {
            d2v_dx2 = (V[n_s - 1u] - 2.0f * V[n_s - 2u] + V[n_s - 3u]) *
                      inv_dx * inv_dx;
        }
    }

    *price_o = val;
    if (delta_o != NULL) {
        *delta_o = dv_dx / c->spot;
    }
    if (gamma_o != NULL) {
        *gamma_o = (d2v_dx2 - dv_dx) / (c->spot * c->spot);
    }
}

typedef struct pde1d_job {
    uint32_t b0;
    uint32_t b1;
    uint32_t n_s;
    uint32_t n_t;
    uint32_t parts;
    const bm_fin_pde1d_contract *contracts;
    float *price_out;
    float *delta_out;
    float *gamma_out;
    float *work_base;
    size_t work_per_thread;
} pde1d_job;

static void pde1d_worker(void *ctx, uint32_t idx)
{
    const pde1d_job *J = (const pde1d_job *)ctx;
    const uint32_t cnt = J->b1 - J->b0;
    const uint32_t lo =
        J->b0 + (uint32_t)(((uint64_t)cnt * (uint64_t)idx) / J->parts);
    const uint32_t hi =
        J->b0 + (uint32_t)(((uint64_t)cnt * (uint64_t)(idx + 1u)) / J->parts);
    float *w = J->work_base + (size_t)idx * J->work_per_thread;
    for (uint32_t b = lo; b < hi; b++) {
        pde1d_solve_one(&J->contracts[b], J->n_s, J->n_t, w, &J->price_out[b],
                        J->delta_out ? &J->delta_out[b] : NULL,
                        J->gamma_out ? &J->gamma_out[b] : NULL);
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_fin_pde_1d_range_f32(
    const bm_fin_pde1d_desc *desc, uint32_t b0, uint32_t b1,
    const bm_fin_pde1d_contract *contracts, float *price_out, float *delta_out,
    float *gamma_out, uint32_t threads)
{
    if (b1 <= b0) {
        return BM_OK;
    }
    uint32_t cnt = b1 - b0;
    uint32_t nt = resolve_threads(threads, (uint64_t)cnt, 1u);
    size_t wpt = 5u * (size_t)desc->n_s;
    size_t tot_b = (size_t)nt * wpt * sizeof(float);
    int slot = -1;
    float *wbuf = (float *)fin_scratch_borrow(tot_b, &slot);
    if (wbuf == NULL) {
        return BM_ERR_MEMORY;
    }
    pde1d_job job = {
        .b0 = b0,
        .b1 = b1,
        .n_s = desc->n_s,
        .n_t = desc->n_t,
        .parts = nt,
        .contracts = contracts,
        .price_out = price_out,
        .delta_out = delta_out,
        .gamma_out = gamma_out,
        .work_base = wbuf,
        .work_per_thread = wpt,
    };
    if (nt == 1u) {
        pde1d_worker(&job, 0u);
    } else {
        bm_sme_pool_run(pde1d_worker, &job, nt);
    }
    fin_scratch_release(slot, wbuf);
    return BM_OK;
}

bm_status bm_cpu_fin_pde_1d_f32(
    const bm_fin_pde1d_desc *desc, const bm_fin_pde1d_contract *contracts,
    float *price_out, float *delta_out, float *gamma_out,
    const bm_fin_params *params)
{
    bm_status st = bm_fin_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    st = bm_fin_pde1d_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (contracts == NULL || price_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t B = (size_t)desc->batch;
    const size_t ob = B * sizeof(float);
    const size_t cb = B * sizeof(bm_fin_pde1d_contract);
    const ptr_range outs[3] = {
        {price_out, ob},
        {delta_out, delta_out ? ob : 0u},
        {gamma_out, gamma_out ? ob : 0u},
    };
    const ptr_range ins[1] = {{contracts, cb}};
    if (check_all_overlaps(outs, 3u, ins, 1u)) {
        return BM_ERR_ARG;
    }
    for (uint32_t b = 0u; b < desc->batch; b++) {
        st = bm_fin_pde1d_contract_check(&contracts[b], desc->n_s, desc->n_t);
        if (st != BM_OK) {
            return st;
        }
    }
    uint32_t req = params ? params->threads : 0u;
    return bm_cpu_fin_pde_1d_range_f32(desc, 0u, desc->batch, contracts,
                                       price_out, delta_out, gamma_out, req);
}

// ---------------------------------------------------------------------------
// Pillar 3: 2D Heston Stochastic-Volatility Craig-Sneyd ADI PDE Solver
// ---------------------------------------------------------------------------

static inline void heston_bc_x(const bm_fin_heston_contract *c, float s_lo,
                               float s_hi, float tau, float *bc_lo,
                               float *bc_hi)
{
    float df_r = fin_exp_f32_s(-c->rate * tau);
    float df_q = fin_exp_f32_s(-c->div_yield * tau);
    if (c->is_put) {
        float a = fmaxf(c->strike * df_r - s_lo * df_q, 0.0f);
        if (c->exercise == BM_FIN_AMERICAN) {
            a = fmaxf(a, fmaxf(c->strike - s_lo, 0.0f));
        }
        *bc_lo = a;
        *bc_hi = 0.0f;
    } else {
        float a = fmaxf(s_hi * df_q - c->strike * df_r, 0.0f);
        if (c->exercise == BM_FIN_AMERICAN) {
            a = fmaxf(a, fmaxf(s_hi - c->strike, 0.0f));
        }
        *bc_lo = 0.0f;
        *bc_hi = a;
    }
}

static inline void build_nonunif_diff1(const float *g, uint32_t n, float *d1m,
                                       float *d10, float *d1p, float *d2m,
                                       float *d20, float *d2p)
{
    d1m[0] = 0.0f;
    d10[0] = -1.0f / (g[1] - g[0]);
    d1p[0] = 1.0f / (g[1] - g[0]);
    d2m[0] = d20[0] = d2p[0] = 0.0f;
    for (uint32_t i = 1u; i + 1u < n; i++) {
        float hm = g[i] - g[i - 1u];
        float hp = g[i + 1u] - g[i];
        float hs = hm + hp;
        d1m[i] = -hp / (hm * hs);
        d10[i] = (hp - hm) / (hm * hp);
        d1p[i] = hm / (hp * hs);
        d2m[i] = 2.0f / (hm * hs);
        d20[i] = -2.0f / (hm * hp);
        d2p[i] = 2.0f / (hp * hs);
    }
    d1m[n - 1u] = d10[n - 1u] = d1p[n - 1u] = 0.0f;
    d2m[n - 1u] = d20[n - 1u] = d2p[n - 1u] = 0.0f;
}

static inline void heston_row_a1_coeffs(float vj, float r, float q,
                                        const float *xg, const float *dx1m,
                                        const float *dx10, const float *dx1p,
                                        const float *dx2m, const float *dx20,
                                        const float *dx2p, uint32_t i,
                                        float *lx_o, float *dx_o, float *ux_o)
{
    float diff = 0.5f * vj;
    float drift = r - q - 0.5f * vj;
    float lx = diff * dx2m[i] + drift * dx1m[i];
    float dx = diff * dx20[i] + drift * dx10[i] - 0.5f * r;
    float ux = diff * dx2p[i] + drift * dx1p[i];
    if (lx < 0.0f || ux < 0.0f) {
        if (drift >= 0.0f) {
            float inv_hp = 1.0f / (xg[i + 1u] - xg[i]);
            lx = diff * dx2m[i];
            dx = diff * dx20[i] - drift * inv_hp - 0.5f * r;
            ux = diff * dx2p[i] + drift * inv_hp;
        } else {
            float inv_hm = 1.0f / (xg[i] - xg[i - 1u]);
            lx = diff * dx2m[i] - drift * inv_hm;
            dx = diff * dx20[i] + drift * inv_hm - 0.5f * r;
            ux = diff * dx2p[i];
        }
    }
    *lx_o = lx;
    *dx_o = dx;
    *ux_o = ux;
}

static inline void heston_col_a2_coeffs(const bm_fin_heston_contract *c,
                                        const float *vg, const float *dv1m,
                                        const float *dv10, const float *dv1p,
                                        const float *dv2m, const float *dv20,
                                        const float *dv2p, uint32_t n_v,
                                        uint32_t j, float *lv_o, float *dv_o,
                                        float *uv_o)
{
    if (j == 0u) {
        float drift = c->kappa * c->eta;
        float inv_hp = 1.0f / (vg[1] - vg[0]);
        *lv_o = 0.0f;
        *dv_o = -drift * inv_hp - 0.5f * c->rate;
        *uv_o = drift * inv_hp;
        return;
    }
    if (j + 1u == n_v) {
        *lv_o = 0.0f;
        *dv_o = -0.5f * c->rate;
        *uv_o = 0.0f;
        return;
    }
    float vj = vg[j];
    float diff = 0.5f * c->sigma_v * c->sigma_v * vj;
    float drift = c->kappa * (c->eta - vj);
    float lv = diff * dv2m[j] + drift * dv1m[j];
    float dv = diff * dv20[j] + drift * dv10[j] - 0.5f * c->rate;
    float uv = diff * dv2p[j] + drift * dv1p[j];
    if (lv < 0.0f || uv < 0.0f) {
        if (drift >= 0.0f) {
            float inv_hp = 1.0f / (vg[j + 1u] - vg[j]);
            lv = diff * dv2m[j];
            dv = diff * dv20[j] - drift * inv_hp - 0.5f * c->rate;
            uv = diff * dv2p[j] + drift * inv_hp;
        } else {
            float inv_hm = 1.0f / (vg[j] - vg[j - 1u]);
            lv = diff * dv2m[j] - drift * inv_hm;
            dv = diff * dv20[j] + drift * inv_hm - 0.5f * c->rate;
            uv = diff * dv2p[j];
        }
    }
    *lv_o = lv;
    *dv_o = dv;
    *uv_o = uv;
}

static size_t heston_work_floats_per_thread(uint32_t n_s, uint32_t n_v)
{
    size_t grid = (size_t)n_s * (size_t)n_v;
    // 6 full grids: V, Y0_base, Y1, Y2, A2V, lambda (American)
    // + 1D arrays: 10 * n_s + 14 * n_v + 3 * grid (lx/dx/ux)
    return 9u * grid + 10u * (size_t)n_s + 14u * (size_t)n_v;
}

static void heston_solve_one(const bm_fin_heston_contract *c, uint32_t n_s,
                             uint32_t n_v, uint32_t n_t, float theta_cn,
                             float *work, float *price_o)
{
    const size_t ns = (size_t)n_s;
    const size_t nv = (size_t)n_v;
    const size_t grid = ns * nv;

    float *V = work;
    float *Y0b = V + grid;
    float *Y1 = Y0b + grid;
    float *Y2 = Y1 + grid;
    float *A2V = Y2 + grid;
    float *lam = A2V + grid;
    float *A1_l = lam + grid;
    float *A1_d = A1_l + grid;
    float *A1_u = A1_d + grid;
    float *p1d = A1_u + grid;

    float *xg = p1d; p1d += ns;
    float *pay = p1d; p1d += ns;
    float *dx1m = p1d; p1d += ns;
    float *dx10 = p1d; p1d += ns;
    float *dx1p = p1d; p1d += ns;
    float *dx2m = p1d; p1d += ns;
    float *dx20 = p1d; p1d += ns;
    float *dx2p = p1d; p1d += ns;
    float *tx_cp = p1d; p1d += ns;
    float *tx_y = p1d; p1d += ns;

    float *vg = p1d; p1d += nv;
    float *dv1m = p1d; p1d += nv;
    float *dv10 = p1d; p1d += nv;
    float *dv1p = p1d; p1d += nv;
    float *dv2m = p1d; p1d += nv;
    float *dv20 = p1d; p1d += nv;
    float *dv2p = p1d; p1d += nv;
    float *lv_a = p1d; p1d += nv;
    float *dv_a = p1d; p1d += nv;
    float *uv_a = p1d; p1d += nv;
    float *tv_cp = p1d; p1d += nv;
    float *tv_ib = p1d; p1d += nv;
    float *tv_cp_r = p1d; p1d += nv;
    float *tv_ib_r = p1d;

    float x_min, x_max, dx_c, v_max, dv_c;
    heston_grid_params(c, &x_min, &x_max, &dx_c, &v_max, &dv_c);
    float xk = fin_log_f32_s(c->strike);
    float xi_lo = asinhf((x_min - xk) / dx_c);
    float xi_hi = asinhf((x_max - xk) / dx_c);
    for (uint32_t i = 0u; i < n_s; i++) {
        float frac = (float)i / (float)(n_s - 1u);
        xg[i] = xk + dx_c * sinhf(xi_lo + (xi_hi - xi_lo) * frac);
        float si = fin_exp_f32_s(xg[i]);
        pay[i] = c->is_put ? fmaxf(c->strike - si, 0.0f)
                           : fmaxf(si - c->strike, 0.0f);
    }
    float u_v = asinhf(v_max / dv_c);
    for (uint32_t j = 0u; j < n_v; j++) {
        float frac = (float)j / (float)(n_v - 1u);
        vg[j] = (j == 0u) ? 0.0f : (dv_c * sinhf(u_v * frac));
    }

    build_nonunif_diff1(xg, n_s, dx1m, dx10, dx1p, dx2m, dx20, dx2p);
    build_nonunif_diff1(vg, n_v, dv1m, dv10, dv1p, dv2m, dv20, dv2p);

    for (uint32_t j = 0u; j < n_v; j++) {
        heston_col_a2_coeffs(c, vg, dv1m, dv10, dv1p, dv2m, dv20, dv2p, n_v, j,
                             &lv_a[j], &dv_a[j], &uv_a[j]);
        for (uint32_t i = 1u; i + 1u < n_s; i++) {
            size_t ij = (size_t)j * ns + i;
            heston_row_a1_coeffs(vg[j], c->rate, c->div_yield, xg, dx1m, dx10,
                                 dx1p, dx2m, dx20, dx2p, i, &A1_l[ij],
                                 &A1_d[ij], &A1_u[ij]);
        }
    }

    for (uint32_t j = 0u; j < n_v; j++) {
        memcpy(V + (size_t)j * ns, pay, ns * sizeof(float));
    }
    if (c->exercise == BM_FIN_AMERICAN) {
        memset(lam, 0, grid * sizeof(float));
    }

    const float dt = c->maturity / (float)n_t;
    const float s_lo = fin_exp_f32_s(xg[0]);
    const float s_hi = fin_exp_f32_s(xg[n_s - 1u]);
    const float rho_sv = c->rho * c->sigma_v;

    // Pre-factor v-sweep Thomas for both Rannacher (dt/2, theta=1) and CN (dt, theta_cn)
    for (int mode = 0; mode < 2; mode++) {
        float w_v = (mode == 0) ? (0.5f * dt) : (theta_cn * dt);
        float *cpv = (mode == 0) ? tv_cp_r : tv_cp;
        float *ibv = (mode == 0) ? tv_ib_r : tv_ib;
        float prev_c = 0.0f;
        for (uint32_t j = 0u; j < n_v; j++) {
            float av = -w_v * lv_a[j];
            float bv = 1.0f - w_v * dv_a[j];
            float cv = -w_v * uv_a[j];
            float inv_d = 1.0f / (bv - av * prev_c);
            ibv[j] = inv_d;
            prev_c = cv * inv_d;
            cpv[j] = prev_c;
        }
    }

    const uint32_t total_steps = n_t + 1u;
    float tau = 0.0f;

    for (uint32_t st = 0u; st < total_steps; st++) {
        const int is_ran = (st < 2u);
        const float sdt = is_ran ? (0.5f * dt) : dt;
        const float th = is_ran ? 1.0f : theta_cn;
        const float w_th = th * sdt;
        const float *cpv = is_ran ? tv_cp_r : tv_cp;
        const float *ibv = is_ran ? tv_ib_r : tv_ib;
        tau += sdt;

        float bc_lo = 0.0f, bc_hi = 0.0f;
        heston_bc_x(c, s_lo, s_hi, tau, &bc_lo, &bc_hi);

        // Phase 1: Predictor Y0 + fused x-sweep 1 -> Y1_rhs = Y1 - w_th * A2V
        for (uint32_t j = 0u; j < n_v; j++) {
            const size_t row = (size_t)j * ns;
            const float vj = vg[j];
            const float m_c = rho_sv * vj;
            const int has_a0 = (j > 0u && j + 1u < n_v && m_c != 0.0f);
            const size_t row_m = (j > 0u) ? (size_t)(j - 1u) * ns : 0u;
            const size_t row_p = (j + 1u < n_v) ? (size_t)(j + 1u) * ns : row;

            // Compute A0V, A1V, A2V, Y0_base and solve x-sweep 1 along row j
            float prev_c = 0.0f;
            float prev_y = 0.0f;
            for (uint32_t i = 1u; i + 1u < n_s; i++) {
                size_t ij = row + i;
                float vc = V[ij];
                float a1v =
                    A1_l[ij] * V[ij - 1u] + A1_d[ij] * vc + A1_u[ij] * V[ij + 1u];
                float a2v = dv_a[j] * vc;
                if (j > 0u) {
                    a2v += lv_a[j] * V[row_m + i];
                }
                if (j + 1u < n_v) {
                    a2v += uv_a[j] * V[row_p + i];
                }
                float a0v = 0.0f;
                if (has_a0) {
                    float vx_m = dx1m[i] * V[row_m + i - 1u] +
                                 dx10[i] * V[row_m + i] +
                                 dx1p[i] * V[row_m + i + 1u];
                    float vx_0 = dx1m[i] * V[ij - 1u] + dx10[i] * vc +
                                 dx1p[i] * V[ij + 1u];
                    float vx_p = dx1m[i] * V[row_p + i - 1u] +
                                 dx10[i] * V[row_p + i] +
                                 dx1p[i] * V[row_p + i + 1u];
                    a0v = m_c * (dv1m[j] * vx_m + dv10[j] * vx_0 +
                                 dv1p[j] * vx_p);
                }
                float lam_t =
                    (c->exercise == BM_FIN_AMERICAN) ? (sdt * lam[ij]) : 0.0f;
                float y0 = vc + sdt * (a0v + a1v + a2v) + lam_t;
                // Store Y0 - 0.5*sdt*A0V - w_th*A1V for Phase 3 corrector
                Y0b[ij] = y0 - 0.5f * sdt * a0v - w_th * a1v;
                A2V[ij] = a2v;

                float r_x = y0 - w_th * a1v;
                float ax = -w_th * A1_l[ij];
                float bx = 1.0f - w_th * A1_d[ij];
                float cx = -w_th * A1_u[ij];
                if (i == 1u) {
                    r_x -= ax * bc_lo;
                    ax = 0.0f;
                }
                if (i + 2u == n_s) {
                    r_x -= cx * bc_hi;
                    cx = 0.0f;
                }
                float inv_d = 1.0f / (bx - ax * prev_c);
                prev_c = cx * inv_d;
                prev_y = (r_x - ax * prev_y) * inv_d;
                tx_cp[i] = prev_c;
                tx_y[i] = prev_y;
            }
            Y1[row] = bc_lo;
            Y1[row + ns - 1u] = bc_hi;
            float nxt = tx_y[n_s - 2u];
            Y1[row + ns - 2u] = nxt - w_th * A2V[row + ns - 2u];
            for (uint32_t i = n_s - 2u; i > 1u; i--) {
                nxt = tx_y[i - 1u] - tx_cp[i - 1u] * nxt;
                Y1[row + i - 1u] = nxt - w_th * A2V[row + i - 1u];
            }
        }

        // Phase 2: Implicit v-sweep 1 (vectorized across 4 adjacent x columns)
        for (uint32_t j = 0u; j < n_v; j++) {
            Y2[(size_t)j * ns] = bc_lo;
            Y2[(size_t)j * ns + ns - 1u] = bc_hi;
        }
        uint32_t i_col = 1u;
        for (; i_col + 4u <= n_s - 1u; i_col += 4u) {
            float32x4_t y = vmulq_f32(vld1q_f32(Y1 + i_col), vdupq_n_f32(ibv[0]));
            vst1q_f32(Y2 + i_col, y);
            for (uint32_t j = 1u; j < n_v; j++) {
                float32x4_t av = vdupq_n_f32(-w_th * lv_a[j]);
                float32x4_t rh = vld1q_f32(Y1 + (size_t)j * ns + i_col);
                y = vmulq_f32(vfmsq_f32(rh, av, y), vdupq_n_f32(ibv[j]));
                vst1q_f32(Y2 + (size_t)j * ns + i_col, y);
            }
            for (uint32_t j = n_v - 1u; j > 0u; j--) {
                float32x4_t cur = vld1q_f32(Y2 + (size_t)(j - 1u) * ns + i_col);
                y = vfmsq_f32(cur, vdupq_n_f32(cpv[j - 1u]), y);
                vst1q_f32(Y2 + (size_t)(j - 1u) * ns + i_col, y);
            }
        }
        for (; i_col + 1u < n_s; i_col++) {
            float y = Y1[i_col] * ibv[0];
            Y2[i_col] = y;
            for (uint32_t j = 1u; j < n_v; j++) {
                float av = -w_th * lv_a[j];
                y = (Y1[(size_t)j * ns + i_col] - av * y) * ibv[j];
                Y2[(size_t)j * ns + i_col] = y;
            }
            for (uint32_t j = n_v - 1u; j > 0u; j--) {
                y = Y2[(size_t)(j - 1u) * ns + i_col] - cpv[j - 1u] * y;
                Y2[(size_t)(j - 1u) * ns + i_col] = y;
            }
        }

        // Phase 3: Mixed-derivative corrector + fused x-sweep 2 (Craig-Sneyd)
        if (!is_ran) {
            for (uint32_t j = 0u; j < n_v; j++) {
                const size_t row = (size_t)j * ns;
                const float vj = vg[j];
                const float m_c = rho_sv * vj;
                const int has_a0 = (j > 0u && j + 1u < n_v && m_c != 0.0f);
                const size_t row_m = (j > 0u) ? (size_t)(j - 1u) * ns : 0u;
                const size_t row_p =
                    (j + 1u < n_v) ? (size_t)(j + 1u) * ns : row;

                float prev_c = 0.0f;
                float prev_y = 0.0f;
                for (uint32_t i = 1u; i + 1u < n_s; i++) {
                    size_t ij = row + i;
                    float a0y2 = 0.0f;
                    if (has_a0) {
                        float vx_m = dx1m[i] * Y2[row_m + i - 1u] +
                                     dx10[i] * Y2[row_m + i] +
                                     dx1p[i] * Y2[row_m + i + 1u];
                        float vx_0 = dx1m[i] * Y2[ij - 1u] + dx10[i] * Y2[ij] +
                                     dx1p[i] * Y2[ij + 1u];
                        float vx_p = dx1m[i] * Y2[row_p + i - 1u] +
                                     dx10[i] * Y2[row_p + i] +
                                     dx1p[i] * Y2[row_p + i + 1u];
                        a0y2 = m_c * (dv1m[j] * vx_m + dv10[j] * vx_0 +
                                      dv1p[j] * vx_p);
                    }
                    // Y0b already holds Y0 - 0.5*sdt*A0V - w_th*A1V
                    float r_x = Y0b[ij] + 0.5f * sdt * a0y2;
                    float ax = -w_th * A1_l[ij];
                    float bx = 1.0f - w_th * A1_d[ij];
                    float cx = -w_th * A1_u[ij];
                    if (i == 1u) {
                        r_x -= ax * bc_lo;
                        ax = 0.0f;
                    }
                    if (i + 2u == n_s) {
                        r_x -= cx * bc_hi;
                        cx = 0.0f;
                    }
                    float inv_d = 1.0f / (bx - ax * prev_c);
                    prev_c = cx * inv_d;
                    prev_y = (r_x - ax * prev_y) * inv_d;
                    tx_cp[i] = prev_c;
                    tx_y[i] = prev_y;
                }
                Y1[row] = bc_lo;
                Y1[row + ns - 1u] = bc_hi;
                float nxt = tx_y[n_s - 2u];
                Y1[row + ns - 2u] = nxt - w_th * A2V[row + ns - 2u];
                for (uint32_t i = n_s - 2u; i > 1u; i--) {
                    nxt = tx_y[i - 1u] - tx_cp[i - 1u] * nxt;
                    Y1[row + i - 1u] = nxt - w_th * A2V[row + i - 1u];
                }
            }

            // Phase 4: Implicit v-sweep 2 -> Y2
            i_col = 1u;
            for (; i_col + 4u <= n_s - 1u; i_col += 4u) {
                float32x4_t y =
                    vmulq_f32(vld1q_f32(Y1 + i_col), vdupq_n_f32(ibv[0]));
                vst1q_f32(Y2 + i_col, y);
                for (uint32_t j = 1u; j < n_v; j++) {
                    float32x4_t av = vdupq_n_f32(-w_th * lv_a[j]);
                    float32x4_t rh = vld1q_f32(Y1 + (size_t)j * ns + i_col);
                    y = vmulq_f32(vfmsq_f32(rh, av, y), vdupq_n_f32(ibv[j]));
                    vst1q_f32(Y2 + (size_t)j * ns + i_col, y);
                }
                for (uint32_t j = n_v - 1u; j > 0u; j--) {
                    float32x4_t cur =
                        vld1q_f32(Y2 + (size_t)(j - 1u) * ns + i_col);
                    y = vfmsq_f32(cur, vdupq_n_f32(cpv[j - 1u]), y);
                    vst1q_f32(Y2 + (size_t)(j - 1u) * ns + i_col, y);
                }
            }
            for (; i_col + 1u < n_s; i_col++) {
                float y = Y1[i_col] * ibv[0];
                Y2[i_col] = y;
                for (uint32_t j = 1u; j < n_v; j++) {
                    float av = -w_th * lv_a[j];
                    y = (Y1[(size_t)j * ns + i_col] - av * y) * ibv[j];
                    Y2[(size_t)j * ns + i_col] = y;
                }
                for (uint32_t j = n_v - 1u; j > 0u; j--) {
                    y = Y2[(size_t)(j - 1u) * ns + i_col] - cpv[j - 1u] * y;
                    Y2[(size_t)(j - 1u) * ns + i_col] = y;
                }
            }
        }

        // Update V^{n+1} (+ Ikonen-Toivanen operator splitting if American)
        if (c->exercise == BM_FIN_AMERICAN) {
            float inv_sdt = 1.0f / sdt;
            for (uint32_t j = 0u; j < n_v; j++) {
                size_t row = (size_t)j * ns;
                V[row] = bc_lo;
                V[row + ns - 1u] = bc_hi;
                for (uint32_t i = 1u; i + 1u < n_s; i++) {
                    size_t ij = row + i;
                    float v_hat = Y2[ij];
                    float v_cand = v_hat - sdt * lam[ij];
                    float g = pay[i];
                    if (g > v_cand) {
                        V[ij] = g;
                        lam[ij] = fmaxf(0.0f, lam[ij] + (g - v_hat) * inv_sdt);
                    } else {
                        V[ij] = v_cand;
                        lam[ij] = 0.0f;
                    }
                }
            }
        } else {
            memcpy(V, Y2, grid * sizeof(float));
        }
    }

    // Bilinear / bicubic interpolation at (ln(spot), v0)
    float x0 = fin_log_f32_s(c->spot);
    uint32_t ix = 0u;
    while (ix + 2u < n_s && xg[ix + 1u] < x0) {
        ix++;
    }
    uint32_t iv = 0u;
    while (iv + 2u < n_v && vg[iv + 1u] < c->v0) {
        iv++;
    }
    float tx = (x0 - xg[ix]) / (xg[ix + 1u] - xg[ix]);
    float tv = (c->v0 - vg[iv]) / (vg[iv + 1u] - vg[iv]);
    tx = fminf(fmaxf(tx, 0.0f), 1.0f);
    tv = fminf(fmaxf(tv, 0.0f), 1.0f);
    float v00 = V[(size_t)iv * ns + ix];
    float v10 = V[(size_t)iv * ns + ix + 1u];
    float v01 = V[(size_t)(iv + 1u) * ns + ix];
    float v11 = V[(size_t)(iv + 1u) * ns + ix + 1u];
    float a0 = fmaf(tx, v10 - v00, v00);
    float a1 = fmaf(tx, v11 - v01, v01);
    *price_o = fmaf(tv, a1 - a0, a0);
}

typedef struct heston_job {
    uint32_t b0;
    uint32_t b1;
    uint32_t n_s;
    uint32_t n_v;
    uint32_t n_t;
    float theta;
    uint32_t parts;
    const bm_fin_heston_contract *contracts;
    float *price_out;
    float *work_base;
    size_t work_per_thread;
} heston_job;

static void heston_worker(void *ctx, uint32_t idx)
{
    const heston_job *J = (const heston_job *)ctx;
    const uint32_t cnt = J->b1 - J->b0;
    const uint32_t lo =
        J->b0 + (uint32_t)(((uint64_t)cnt * (uint64_t)idx) / J->parts);
    const uint32_t hi =
        J->b0 + (uint32_t)(((uint64_t)cnt * (uint64_t)(idx + 1u)) / J->parts);
    float *w = J->work_base + (size_t)idx * J->work_per_thread;
    for (uint32_t b = lo; b < hi; b++) {
        heston_solve_one(&J->contracts[b], J->n_s, J->n_v, J->n_t, J->theta, w,
                         &J->price_out[b]);
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_fin_heston_adi_range_f32(
    const bm_fin_heston_desc *desc, uint32_t b0, uint32_t b1,
    const bm_fin_heston_contract *contracts, float *price_out, uint32_t threads)
{
    if (b1 <= b0) {
        return BM_OK;
    }
    uint32_t cnt = b1 - b0;
    uint32_t nt = resolve_threads(threads, (uint64_t)cnt, 1u);
    size_t wpt = heston_work_floats_per_thread(desc->n_s, desc->n_v);
    size_t tot_b = 0u;
    if (mul_ovf_sz((size_t)nt, wpt, &tot_b) ||
        mul_ovf_sz(tot_b, sizeof(float), &tot_b)) {
        return BM_ERR_RANGE;
    }
    int slot = -1;
    float *wbuf = (float *)fin_scratch_borrow(tot_b, &slot);
    if (wbuf == NULL) {
        return BM_ERR_MEMORY;
    }
    heston_job job = {
        .b0 = b0,
        .b1 = b1,
        .n_s = desc->n_s,
        .n_v = desc->n_v,
        .n_t = desc->n_t,
        .theta = desc->theta == 0.0f ? 0.5f : desc->theta,
        .parts = nt,
        .contracts = contracts,
        .price_out = price_out,
        .work_base = wbuf,
        .work_per_thread = wpt,
    };
    if (nt == 1u) {
        heston_worker(&job, 0u);
    } else {
        bm_sme_pool_run(heston_worker, &job, nt);
    }
    fin_scratch_release(slot, wbuf);
    return BM_OK;
}

bm_status bm_cpu_fin_heston_adi_f32(
    const bm_fin_heston_desc *desc, const bm_fin_heston_contract *contracts,
    float *price_out, const bm_fin_params *params)
{
    bm_status st = bm_fin_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    st = bm_fin_heston_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (contracts == NULL || price_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t B = (size_t)desc->batch;
    const ptr_range outs[1] = {{price_out, B * sizeof(float)}};
    const ptr_range ins[1] = {{contracts, B * sizeof(bm_fin_heston_contract)}};
    if (check_all_overlaps(outs, 1u, ins, 1u)) {
        return BM_ERR_ARG;
    }
    for (uint32_t b = 0u; b < desc->batch; b++) {
        st = bm_fin_heston_contract_check(&contracts[b], desc);
        if (st != BM_OK) {
            return st;
        }
    }
    uint32_t req = params ? params->threads : 0u;
    return bm_cpu_fin_heston_adi_range_f32(desc, 0u, desc->batch, contracts,
                                           price_out, req);
}

// ---------------------------------------------------------------------------
// Pillar 4: Longstaff-Schwartz Least-Squares Monte Carlo (LSM) American Pricer
// ---------------------------------------------------------------------------

typedef struct lsm_gen_job {
    const bm_fin_lsm_desc *desc;
    uint32_t parts;
    float mu_dt;
    float sig_dt;
    float *paths;
    float *cf;
    uint32_t *ex_step;
} lsm_gen_job;

static void lsm_gen_worker(void *ctx, uint32_t idx)
{
    const lsm_gen_job *J = (const lsm_gen_job *)ctx;
    const bm_fin_lsm_desc *D = J->desc;
    const uint32_t np = D->n_paths;
    const uint32_t ns = D->n_steps;
    const int anti = (D->flags & BM_FIN_LSM_ANTITHETIC) != 0u;
    const uint32_t n_work = anti ? (np >> 1) : np;
    const uint32_t lo = (uint32_t)(((uint64_t)n_work * idx) / J->parts);
    const uint32_t hi = (uint32_t)(((uint64_t)n_work * (idx + 1u)) / J->parts);
    const uint32_t half = np >> 1;
    const uint32_t tag = anti ? FIN_TAG_LSM_ANTI : FIN_TAG_LSM_STD;
    const uint32_t n_blocks = (ns + 3u) >> 2;

    for (uint32_t w = lo; w < hi; w++) {
        float lp = 0.0f;
        float ln = 0.0f;
        for (uint32_t tb = 0u; tb < n_blocks; tb++) {
            float z[4];
            philox_normals4_s(w, tb, tag, D->seed, z);
            uint32_t t_base = tb << 2;
            uint32_t t_lim = (t_base + 4u < ns) ? (t_base + 4u) : ns;
            for (uint32_t k = 0u; t_base + k < t_lim; k++) {
                uint32_t t = t_base + k;
                float zk = z[k];
                lp = fmaf(J->sig_dt, zk, lp + J->mu_dt);
                float sp = D->spot * fin_exp_f32_s(lp);
                J->paths[(size_t)t * np + w] = sp;
                if (anti) {
                    ln = fmaf(-J->sig_dt, zk, ln + J->mu_dt);
                    float sn = D->spot * fin_exp_f32_s(ln);
                    J->paths[(size_t)t * np + half + w] = sn;
                }
            }
        }
        float sp_end = J->paths[(size_t)(ns - 1u) * np + w];
        float hp = D->is_put ? fmaxf(D->strike - sp_end, 0.0f)
                             : fmaxf(sp_end - D->strike, 0.0f);
        J->cf[w] = hp;
        J->ex_step[w] = (hp > 0.0f) ? ns : 0u;
        if (anti) {
            float sn_end = J->paths[(size_t)(ns - 1u) * np + half + w];
            float hn = D->is_put ? fmaxf(D->strike - sn_end, 0.0f)
                                 : fmaxf(sn_end - D->strike, 0.0f);
            J->cf[half + w] = hn;
            J->ex_step[half + w] = (hn > 0.0f) ? ns : 0u;
        }
    }
}

typedef struct lsm_accum_part {
    double G[10]; // symmetric 4x4: (0,0),(0,1),(0,2),(0,3),(1,1),(1,2),(1,3),(2,2),(2,3),(3,3)
    double rhs[4];
    uint64_t itm;
} lsm_accum_part;

typedef struct lsm_step_job {
    uint32_t np;
    uint32_t parts;
    uint32_t is_put;
    uint32_t step_label;
    float strike;
    float inv_strike;
    float df;
    const float *s_row;
    float *cf;
    uint32_t *ex_step;
    lsm_accum_part *acc;
    float beta[4];
} lsm_step_job;

static void lsm_accum_worker(void *ctx, uint32_t idx)
{
    const lsm_step_job *J = (const lsm_step_job *)ctx;
    const uint32_t lo = (uint32_t)(((uint64_t)J->np * idx) / J->parts);
    const uint32_t hi = (uint32_t)(((uint64_t)J->np * (idx + 1u)) / J->parts);
    double G[10] = {0};
    double rhs[4] = {0};
    uint64_t itm = 0ull;

    for (uint32_t p = lo; p < hi; p++) {
        float s = J->s_row[p];
        float h = J->is_put ? (J->strike - s) : (s - J->strike);
        if (h > 0.0f) {
            float x = fminf(s * J->inv_strike, 16.0f);
            float x2 = x * x;
            float b0 = 1.0f;
            float b1 = 1.0f - x;
            float b2 = fmaf(0.5f, x2, fmaf(-2.0f, x, 1.0f));
            float b3 =
                fmaf(-(1.0f / 6.0f) * x, x2, fmaf(1.5f, x2, fmaf(-3.0f, x, 1.0f)));
            double d0 = (double)b0, d1 = (double)b1, d2 = (double)b2,
                   d3 = (double)b3;
            double y = (double)(J->df * J->cf[p]);
            G[0] += d0 * d0;
            G[1] += d0 * d1;
            G[2] += d0 * d2;
            G[3] += d0 * d3;
            G[4] += d1 * d1;
            G[5] += d1 * d2;
            G[6] += d1 * d3;
            G[7] += d2 * d2;
            G[8] += d2 * d3;
            G[9] += d3 * d3;
            rhs[0] += d0 * y;
            rhs[1] += d1 * y;
            rhs[2] += d2 * y;
            rhs[3] += d3 * y;
            itm++;
        }
    }
    memcpy(J->acc[idx].G, G, sizeof G);
    memcpy(J->acc[idx].rhs, rhs, sizeof rhs);
    J->acc[idx].itm = itm;
}

static void lsm_update_worker(void *ctx, uint32_t idx)
{
    const lsm_step_job *J = (const lsm_step_job *)ctx;
    const uint32_t lo = (uint32_t)(((uint64_t)J->np * idx) / J->parts);
    const uint32_t hi = (uint32_t)(((uint64_t)J->np * (idx + 1u)) / J->parts);
    const float b0c = J->beta[0], b1c = J->beta[1], b2c = J->beta[2],
                b3c = J->beta[3];

    for (uint32_t p = lo; p < hi; p++) {
        float y = J->df * J->cf[p];
        float s = J->s_row[p];
        float h = J->is_put ? (J->strike - s) : (s - J->strike);
        if (h > 0.0f) {
            float x = fminf(s * J->inv_strike, 16.0f);
            float x2 = x * x;
            float b1 = 1.0f - x;
            float b2 = fmaf(0.5f, x2, fmaf(-2.0f, x, 1.0f));
            float b3 =
                fmaf(-(1.0f / 6.0f) * x, x2, fmaf(1.5f, x2, fmaf(-3.0f, x, 1.0f)));
            float cont = fmaf(b3c, b3, fmaf(b2c, b2, fmaf(b1c, b1, b0c)));
            if (h >= cont) {
                J->cf[p] = h;
                J->ex_step[p] = J->step_label;
                continue;
            }
        }
        J->cf[p] = y;
    }
}

static void lsm_discount_worker(void *ctx, uint32_t idx)
{
    const lsm_step_job *J = (const lsm_step_job *)ctx;
    const uint32_t lo = (uint32_t)(((uint64_t)J->np * idx) / J->parts);
    const uint32_t hi = (uint32_t)(((uint64_t)J->np * (idx + 1u)) / J->parts);
    float32x4_t vdf = vdupq_n_f32(J->df);
    uint32_t p = lo;
    for (; p + 4u <= hi; p += 4u) {
        vst1q_f32(J->cf + p, vmulq_f32(vld1q_f32(J->cf + p), vdf));
    }
    for (; p < hi; p++) {
        J->cf[p] *= J->df;
    }
}

static void solve_4x4_chol_f64(const double G_sym[10], const double rhs[4],
                               float beta_out[4])
{
    double A[4][4] = {
        {G_sym[0], G_sym[1], G_sym[2], G_sym[3]},
        {G_sym[1], G_sym[4], G_sym[5], G_sym[6]},
        {G_sym[2], G_sym[5], G_sym[7], G_sym[8]},
        {G_sym[3], G_sym[6], G_sym[8], G_sym[9]},
    };
    double tr = (A[0][0] + A[1][1] + A[2][2] + A[3][3]) * 0.25;
    double reg = 1e-6 * tr + 1e-10;
    for (int i = 0; i < 4; i++) {
        A[i][i] += reg;
    }
    double L[4][4] = {{0}};
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j <= i; j++) {
            double sum = A[i][j];
            for (int k = 0; k < j; k++) {
                sum -= L[i][k] * L[j][k];
            }
            if (i == j) {
                if (!(sum > 1e-30)) {
                    sum = 1e-30;
                }
                L[i][j] = sqrt(sum);
            } else {
                L[i][j] = sum / L[j][j];
            }
        }
    }
    double y[4];
    for (int i = 0; i < 4; i++) {
        double sum = rhs[i];
        for (int k = 0; k < i; k++) {
            sum -= L[i][k] * y[k];
        }
        y[i] = sum / L[i][i];
    }
    double x[4];
    for (int i = 3; i >= 0; i--) {
        double sum = y[i];
        for (int k = i + 1; k < 4; k++) {
            sum -= L[k][i] * x[k];
        }
        x[i] = sum / L[i][i];
    }
    for (int i = 0; i < 4; i++) {
        beta_out[i] = isfinite(x[i]) ? (float)x[i] : 0.0f;
    }
}

bm_status bm_cpu_fin_lsm_american_f32(const bm_fin_lsm_desc *desc,
                                      float *summary_out,
                                      const bm_fin_params *params)
{
    bm_status st = bm_fin_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    st = bm_fin_lsm_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (summary_out == NULL) {
        return BM_ERR_ARG;
    }

    const uint32_t np = desc->n_paths;
    const uint32_t ns = desc->n_steps;
    const uint32_t stride =
        desc->exercise_stride == 0u ? 1u : desc->exercise_stride;
    const float dt = desc->maturity / (float)ns;
    const float df = fin_exp_f32_s(-desc->rate * dt);
    const float mu_dt =
        (desc->rate - desc->div_yield - 0.5f * desc->vol * desc->vol) * dt;
    const float sig_dt = desc->vol * sqrtf(dt);
    const uint32_t req = params ? params->threads : 0u;
    const uint32_t nt = resolve_threads(req, (uint64_t)np, 2048u);

    size_t paths_b = (size_t)np * (size_t)ns * sizeof(float);
    size_t cf_b = (size_t)np * sizeof(float);
    size_t ex_b = (size_t)np * sizeof(uint32_t);
    size_t tot_b = paths_b + cf_b + ex_b;

    int slot = -1;
    uint8_t *raw = (uint8_t *)fin_scratch_borrow(tot_b, &slot);
    if (raw == NULL) {
        return BM_ERR_MEMORY;
    }
    float *paths = (float *)raw;
    float *cf = (float *)(raw + paths_b);
    uint32_t *ex_step = (uint32_t *)(raw + paths_b + cf_b);

    // 1. Forward antithetic GBM path generation
    lsm_gen_job gjob = {
        .desc = desc,
        .parts = nt,
        .mu_dt = mu_dt,
        .sig_dt = sig_dt,
        .paths = paths,
        .cf = cf,
        .ex_step = ex_step,
    };
    if (nt == 1u) {
        lsm_gen_worker(&gjob, 0u);
    } else {
        bm_sme_pool_run(lsm_gen_worker, &gjob, nt);
    }

    // 2. Backward dynamic programming across exercise dates
    lsm_accum_part acc_parts[BM_FIN_MAX_THREADS];
    lsm_step_job sjob = {
        .np = np,
        .parts = nt,
        .is_put = desc->is_put,
        .step_label = 0u,
        .strike = desc->strike,
        .inv_strike = 1.0f / desc->strike,
        .df = df,
        .s_row = NULL,
        .cf = cf,
        .ex_step = ex_step,
        .acc = acc_parts,
        .beta = {0},
    };

    for (uint32_t t = ns - 1u; t > 0u; t--) {
        uint32_t step_idx = t - 1u; // corresponds to time (step_idx + 1) * dt
        sjob.s_row = paths + (size_t)step_idx * np;
        sjob.step_label = step_idx + 1u;
        if (((step_idx + 1u) % stride) != 0u) {
            if (nt == 1u) {
                lsm_discount_worker(&sjob, 0u);
            } else {
                bm_sme_pool_run(lsm_discount_worker, &sjob, nt);
            }
            continue;
        }
        if (nt == 1u) {
            lsm_accum_worker(&sjob, 0u);
        } else {
            bm_sme_pool_run(lsm_accum_worker, &sjob, nt);
        }
        double G_tot[10] = {0};
        double rhs_tot[4] = {0};
        uint64_t itm_tot = 0ull;
        for (uint32_t k = 0u; k < nt; k++) {
            for (int j = 0; j < 10; j++) {
                G_tot[j] += acc_parts[k].G[j];
            }
            for (int j = 0; j < 4; j++) {
                rhs_tot[j] += acc_parts[k].rhs[j];
            }
            itm_tot += acc_parts[k].itm;
        }
        if (itm_tot == 0ull) {
            if (nt == 1u) {
                lsm_discount_worker(&sjob, 0u);
            } else {
                bm_sme_pool_run(lsm_discount_worker, &sjob, nt);
            }
            continue;
        }
        solve_4x4_chol_f64(G_tot, rhs_tot, sjob.beta);
        if (nt == 1u) {
            lsm_update_worker(&sjob, 0u);
        } else {
            bm_sme_pool_run(lsm_update_worker, &sjob, nt);
        }
    }

    // 3. Final discount from step 1 (tau = dt) to t = 0 + statistics
    const int anti = (desc->flags & BM_FIN_LSM_ANTITHETIC) != 0u;
    double sum_v = 0.0;
    uint64_t ex_cnt = 0ull;
    double sum_ex_t = 0.0;
    for (uint32_t p = 0u; p < np; p++) {
        double vp = (double)(df * cf[p]);
        sum_v += vp;
        if (ex_step[p] > 0u) {
            ex_cnt++;
            sum_ex_t += (double)ex_step[p] * (double)dt;
        }
    }
    double mean_v = sum_v / (double)np;
    double se = 0.0;
    if (anti) {
        uint32_t half = np >> 1;
        double sum_sq = 0.0;
        for (uint32_t p = 0u; p < half; p++) {
            double pair_avg =
                0.5 * ((double)(df * cf[p]) + (double)(df * cf[half + p]));
            double d = pair_avg - mean_v;
            sum_sq += d * d;
        }
        double var_pair = (half > 1u) ? (sum_sq / (double)(half - 1u)) : 0.0;
        se = sqrt(var_pair / (double)half);
    } else {
        double sum_sq = 0.0;
        for (uint32_t p = 0u; p < np; p++) {
            double d = (double)(df * cf[p]) - mean_v;
            sum_sq += d * d;
        }
        double var_p = (np > 1u) ? (sum_sq / (double)(np - 1u)) : 0.0;
        se = sqrt(var_p / (double)np);
    }

    float imm = desc->is_put ? fmaxf(desc->strike - desc->spot, 0.0f)
                             : fmaxf(desc->spot - desc->strike, 0.0f);
    summary_out[0] = fmaxf(imm, (float)mean_v);
    summary_out[1] = (float)se;
    summary_out[2] = (float)((double)ex_cnt / (double)np);
    summary_out[3] =
        (ex_cnt > 0ull) ? (float)(sum_ex_t / (double)ex_cnt) : 0.0f;

    fin_scratch_release(slot, raw);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5: Correlated Portfolio VaR / CVaR & Full-Revaluation Engine
// ---------------------------------------------------------------------------

typedef struct var_opt_pre {
    uint32_t asset_idx;
    uint32_t is_put;
    float position;
    float spot;
    float log_s_over_k;
    float drift_t;
    float inv_vst;
    float vst;
    float df_q;
    float kd;
    float base_price;
} var_opt_pre;

static void var_precompute_opts(const bm_fin_var_option *opts, uint32_t n_opts,
                                var_opt_pre *out)
{
    for (uint32_t k = 0u; k < n_opts; k++) {
        const bm_fin_var_option *o = &opts[k];
        float vst = o->vol * sqrtf(o->maturity);
        out[k].asset_idx = o->asset_idx;
        out[k].is_put = o->is_put;
        out[k].position = o->position;
        out[k].spot = o->spot;
        out[k].log_s_over_k =
            fin_log_f32_s(o->spot) - fin_log_f32_s(o->strike);
        out[k].drift_t =
            (o->rate - o->div_yield + 0.5f * o->vol * o->vol) * o->maturity;
        out[k].inv_vst = 1.0f / vst;
        out[k].vst = vst;
        out[k].df_q = fin_exp_f32_s(-o->div_yield * o->maturity);
        out[k].kd = o->strike * fin_exp_f32_s(-o->rate * o->maturity);
        out[k].base_price = o->base_price;
    }
}

typedef struct var_scen_part {
    uint32_t hist11[2048];
    double sum_pnl;
    double sum_sq;
} var_scen_part;

typedef struct var_scen_job {
    const bm_fin_var_desc *desc;
    uint32_t s0;
    uint32_t s1;
    uint32_t parts;
    const float *chol_l;
    const float *mu;
    const float *delta;
    const float *gamma;
    const var_opt_pre *opts;
    float *pnl_out;
    var_scen_part *acc;
} var_scen_job;

static void var_scen_worker(void *ctx, uint32_t idx)
{
    const var_scen_job *J = (const var_scen_job *)ctx;
    const bm_fin_var_desc *D = J->desc;
    const uint32_t M = D->n_assets;
    const uint32_t K = D->n_options;
    const int anti = (D->flags & BM_FIN_VAR_ANTITHETIC) != 0u;
    const uint32_t half = D->n_scen >> 1;
    const uint32_t tag = anti ? FIN_TAG_VAR_ANTI : FIN_TAG_VAR_STD;
    const uint32_t n_q = (M + 3u) >> 2;
    const uint32_t cnt = J->s1 - J->s0;
    const uint32_t lo = J->s0 + (uint32_t)(((uint64_t)cnt * idx) / J->parts);
    const uint32_t hi =
        J->s0 + (uint32_t)(((uint64_t)cnt * (idx + 1u)) / J->parts);

    var_scen_part *P = &J->acc[idx];
    memset(P->hist11, 0, sizeof P->hist11);
    double sum_p = 0.0;
    double sum_q = 0.0;

    float32x4_t gv[BM_FIN_VAR_MAX_ASSETS];
    float32x4_t rv[BM_FIN_VAR_MAX_ASSETS];

    uint32_t s = lo;
    // Vectorized 4 scenarios at a time via NEON
    for (; s + 4u <= hi; s += 4u) {
        uint32_t pair_a[4];
        float sgn_a[4];
        for (int u = 0; u < 4; u++) {
            uint32_t su = s + (uint32_t)u;
            if (anti && su >= half) {
                pair_a[u] = su - half;
                sgn_a[u] = -1.0f;
            } else {
                pair_a[u] = su;
                sgn_a[u] = 1.0f;
            }
        }
        uint32x4_t v_pair = vld1q_u32(pair_a);
        float32x4_t v_sgn = vld1q_f32(sgn_a);

        for (uint32_t q = 0u; q < n_q; q++) {
            float32x4_t z4[4];
            philox_normals4_v(v_pair, vdupq_n_u32(q), tag, D->seed, z4);
            uint32_t base = q << 2;
            uint32_t lim = (base + 4u < M) ? (base + 4u) : M;
            for (uint32_t c = 0u; base + c < lim; c++) {
                gv[base + c] = vmulq_f32(z4[c], v_sgn);
            }
        }

        float32x4_t pnl = vdupq_n_f32(0.0f);
        for (uint32_t i = 0u; i < M; i++) {
            const float *Li = J->chol_l + (size_t)i * M;
            float32x4_t zi = J->mu ? vdupq_n_f32(J->mu[i]) : vdupq_n_f32(0.0f);
            uint32_t j = 0u;
            for (; j + 4u <= i + 1u; j += 4u) {
                zi = vfmaq_n_f32(zi, gv[j], Li[j]);
                zi = vfmaq_n_f32(zi, gv[j + 1u], Li[j + 1u]);
                zi = vfmaq_n_f32(zi, gv[j + 2u], Li[j + 2u]);
                zi = vfmaq_n_f32(zi, gv[j + 3u], Li[j + 3u]);
            }
            for (; j <= i; j++) {
                zi = vfmaq_n_f32(zi, gv[j], Li[j]);
            }
            rv[i] = zi;
            pnl = vfmaq_n_f32(pnl, zi, J->delta[i]);
            if (J->gamma != NULL) {
                pnl = vfmaq_n_f32(pnl, vmulq_f32(zi, zi), 0.5f * J->gamma[i]);
            }
        }

        for (uint32_t k = 0u; k < K; k++) {
            const var_opt_pre *o = &J->opts[k];
            float32x4_t ra = rv[o->asset_idx];
            float32x4_t exp_ra = fin_exp_f32_v(ra);
            float32x4_t sd =
                vmulq_f32(vmulq_f32(vdupq_n_f32(o->spot * o->df_q), exp_ra),
                          vdupq_n_f32(1.0f));
            // ln(S_shock/K) = log_s_over_k + ra
            float32x4_t d1 = vmulq_f32(
                vaddq_f32(vaddq_f32(vdupq_n_f32(o->log_s_over_k), ra),
                          vdupq_n_f32(o->drift_t)),
                vdupq_n_f32(o->inv_vst));
            float32x4_t d2 = vsubq_f32(d1, vdupq_n_f32(o->vst));
            float32x4_t val;
            if (o->is_put == 0u) {
                float32x4_t n1 = fin_norm_cdf_f32_v(d1);
                float32x4_t n2 = fin_norm_cdf_f32_v(d2);
                val = vfmsq_f32(vmulq_f32(sd, n1), vdupq_n_f32(o->kd), n2);
            } else {
                float32x4_t nm1 = fin_norm_cdf_f32_v(vnegq_f32(d1));
                float32x4_t nm2 = fin_norm_cdf_f32_v(vnegq_f32(d2));
                val = vfmsq_f32(vmulq_f32(vdupq_n_f32(o->kd), nm2), sd, nm1);
            }
            pnl = vfmaq_n_f32(pnl, vsubq_f32(val, vdupq_n_f32(o->base_price)),
                              o->position);
        }

        float pa[4];
        vst1q_f32(pa, pnl);
        if (J->pnl_out != NULL) {
            vst1q_f32(J->pnl_out + s, pnl);
        }
        for (int u = 0; u < 4; u++) {
            float pv = pa[u];
            sum_p += (double)pv;
            sum_q += (double)pv * (double)pv;
            uint32_t key = float_order_key(-pv);
            P->hist11[key >> 21]++;
        }
    }

    // Scalar tail
    float gs[BM_FIN_VAR_MAX_ASSETS];
    float rs[BM_FIN_VAR_MAX_ASSETS];
    for (; s < hi; s++) {
        uint32_t pair = (anti && s >= half) ? (s - half) : s;
        float sgn = (anti && s >= half) ? -1.0f : 1.0f;
        for (uint32_t q = 0u; q < n_q; q++) {
            float z4[4];
            philox_normals4_s(pair, q, tag, D->seed, z4);
            uint32_t base = q << 2;
            uint32_t lim = (base + 4u < M) ? (base + 4u) : M;
            for (uint32_t c = 0u; base + c < lim; c++) {
                gs[base + c] = z4[c] * sgn;
            }
        }
        float pnl = 0.0f;
        for (uint32_t i = 0u; i < M; i++) {
            const float *Li = J->chol_l + (size_t)i * M;
            float zi = J->mu ? J->mu[i] : 0.0f;
            for (uint32_t j = 0u; j <= i; j++) {
                zi = fmaf(Li[j], gs[j], zi);
            }
            rs[i] = zi;
            pnl = fmaf(J->delta[i], zi, pnl);
            if (J->gamma != NULL) {
                pnl = fmaf(0.5f * J->gamma[i], zi * zi, pnl);
            }
        }
        for (uint32_t k = 0u; k < K; k++) {
            const var_opt_pre *o = &J->opts[k];
            float ra = rs[o->asset_idx];
            float sd = o->spot * o->df_q * fin_exp_f32_s(ra);
            float d1 = (o->log_s_over_k + ra + o->drift_t) * o->inv_vst;
            float d2 = d1 - o->vst;
            float val;
            if (o->is_put == 0u) {
                val = fmaf(sd, fin_norm_cdf_f32_s(d1),
                           -o->kd * fin_norm_cdf_f32_s(d2));
            } else {
                val = fmaf(o->kd, fin_norm_cdf_f32_s(-d2),
                           -sd * fin_norm_cdf_f32_s(-d1));
            }
            pnl = fmaf(o->position, val - o->base_price, pnl);
        }
        if (J->pnl_out != NULL) {
            J->pnl_out[s] = pnl;
        }
        sum_p += (double)pnl;
        sum_q += (double)pnl * (double)pnl;
        uint32_t key = float_order_key(-pnl);
        P->hist11[key >> 21]++;
    }

    P->sum_pnl = sum_p;
    P->sum_sq = sum_q;
}

typedef struct var_fin_part {
    uint32_t hist_mid[2048];
    double gt_sum;
    uint64_t gt_cnt;
    double cvar_sq_pnl;
} var_fin_part;

typedef struct var_fin_job {
    uint32_t n_scen;
    uint32_t parts;
    uint32_t b0;
    double mean_pnl;
    const float *pnl;
    var_fin_part *acc;
} var_fin_job;

static void var_fin_pass2_worker(void *ctx, uint32_t idx)
{
    const var_fin_job *J = (const var_fin_job *)ctx;
    const uint32_t lo = (uint32_t)(((uint64_t)J->n_scen * idx) / J->parts);
    const uint32_t hi =
        (uint32_t)(((uint64_t)J->n_scen * (idx + 1u)) / J->parts);
    var_fin_part *P = &J->acc[idx];
    memset(P->hist_mid, 0, sizeof P->hist_mid);
    double gt_s = 0.0;
    uint64_t gt_c = 0ull;
    double sq_c = 0.0;
    const double mp = J->mean_pnl;
    const uint32_t b0 = J->b0;

    for (uint32_t s = lo; s < hi; s++) {
        float pv = J->pnl[s];
        double dp = (double)pv - mp;
        sq_c += dp * dp;
        float loss = -pv;
        uint32_t key = float_order_key(loss);
        uint32_t hb = key >> 21;
        if (hb > b0) {
            gt_s += (double)loss;
            gt_c++;
        } else if (hb == b0) {
            P->hist_mid[(key >> 10) & 2047u]++;
        }
    }
    P->gt_sum = gt_s;
    P->gt_cnt = gt_c;
    P->cvar_sq_pnl = sq_c;
}

typedef struct var_fin3_part {
    uint32_t hist_lo[1024];
    double gt_sum;
    uint64_t gt_cnt;
} var_fin3_part;

typedef struct var_fin3_job {
    uint32_t n_scen;
    uint32_t parts;
    uint32_t b0;
    uint32_t b1;
    const float *pnl;
    var_fin3_part *acc;
} var_fin3_job;

static void var_fin_pass3_worker(void *ctx, uint32_t idx)
{
    const var_fin3_job *J = (const var_fin3_job *)ctx;
    const uint32_t lo = (uint32_t)(((uint64_t)J->n_scen * idx) / J->parts);
    const uint32_t hi =
        (uint32_t)(((uint64_t)J->n_scen * (idx + 1u)) / J->parts);
    var_fin3_part *P = &J->acc[idx];
    memset(P->hist_lo, 0, sizeof P->hist_lo);
    double gt_s = 0.0;
    uint64_t gt_c = 0ull;
    const uint32_t b0 = J->b0;
    const uint32_t b1 = J->b1;

    for (uint32_t s = lo; s < hi; s++) {
        float loss = -J->pnl[s];
        uint32_t key = float_order_key(loss);
        if ((key >> 21) == b0) {
            uint32_t mb = (key >> 10) & 2047u;
            if (mb > b1) {
                gt_s += (double)loss;
                gt_c++;
            } else if (mb == b1) {
                P->hist_lo[key & 1023u]++;
            }
        }
    }
    P->gt_sum = gt_s;
    P->gt_cnt = gt_c;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_fin_portfolio_var_scen_range_f32(
    const bm_fin_var_desc *desc, uint32_t s0, uint32_t s1, const float *chol_l,
    const float *mu, const float *delta, const float *gamma,
    const bm_fin_var_option *options, float *pnl_out, uint32_t hist11_out[2048],
    double *sum_pnl_out, double *sum_sq_out, uint32_t threads)
{
    memset(hist11_out, 0, 2048u * sizeof(uint32_t));
    *sum_pnl_out = 0.0;
    *sum_sq_out = 0.0;
    if (s1 <= s0) {
        return BM_OK;
    }
    uint32_t cnt = s1 - s0;
    uint32_t nt = resolve_threads(threads, (uint64_t)cnt, 1024u);

    var_opt_pre opt_pre[BM_FIN_VAR_MAX_OPTIONS];
    if (desc->n_options > 0u) {
        var_precompute_opts(options, desc->n_options, opt_pre);
    }

    int slot = -1;
    var_scen_part *acc = (var_scen_part *)fin_scratch_borrow(
        (size_t)nt * sizeof(var_scen_part), &slot);
    if (acc == NULL) {
        return BM_ERR_MEMORY;
    }
    var_scen_job job = {
        .desc = desc,
        .s0 = s0,
        .s1 = s1,
        .parts = nt,
        .chol_l = chol_l,
        .mu = mu,
        .delta = delta,
        .gamma = gamma,
        .opts = opt_pre,
        .pnl_out = pnl_out,
        .acc = acc,
    };
    if (nt == 1u) {
        var_scen_worker(&job, 0u);
    } else {
        bm_sme_pool_run(var_scen_worker, &job, nt);
    }
    double sp = 0.0, sq = 0.0;
    for (uint32_t k = 0u; k < nt; k++) {
        sp += acc[k].sum_pnl;
        sq += acc[k].sum_sq;
        for (uint32_t b = 0u; b < 2048u; b++) {
            hist11_out[b] += acc[k].hist11[b];
        }
    }
    *sum_pnl_out = sp;
    *sum_sq_out = sq;
    fin_scratch_release(slot, acc);
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_fin_portfolio_var_finalize_f32(uint32_t n_scen, float alpha,
                                      const float *pnl,
                                      const uint32_t hist11[2048],
                                      double sum_pnl, float summary_out[4],
                                      uint32_t threads)
{
    uint32_t k_var = (uint32_t)floor((double)alpha * (double)(n_scen - 1u));
    if (k_var >= n_scen) {
        k_var = n_scen - 1u;
    }
    uint32_t cum = 0u;
    uint32_t b0 = 2047u;
    for (uint32_t b = 0u; b < 2048u; b++) {
        if (cum + hist11[b] > k_var) {
            b0 = b;
            break;
        }
        cum += hist11[b];
    }

    const double mean_pnl = sum_pnl / (double)n_scen;
    const uint32_t nt = resolve_threads(threads, (uint64_t)n_scen, 4096u);

    int slot = -1;
    var_fin_part *acc2 = (var_fin_part *)fin_scratch_borrow(
        (size_t)nt * sizeof(var_fin_part), &slot);
    if (acc2 == NULL) {
        return BM_ERR_MEMORY;
    }
    var_fin_job j2 = {
        .n_scen = n_scen,
        .parts = nt,
        .b0 = b0,
        .mean_pnl = mean_pnl,
        .pnl = pnl,
        .acc = acc2,
    };
    if (nt == 1u) {
        var_fin_pass2_worker(&j2, 0u);
    } else {
        bm_sme_pool_run(var_fin_pass2_worker, &j2, nt);
    }

    uint32_t h_mid[2048] = {0};
    double gt_sum = 0.0;
    uint64_t gt_cnt = 0ull;
    double sq_c = 0.0;
    for (uint32_t k = 0u; k < nt; k++) {
        gt_sum += acc2[k].gt_sum;
        gt_cnt += acc2[k].gt_cnt;
        sq_c += acc2[k].cvar_sq_pnl;
        for (uint32_t b = 0u; b < 2048u; b++) {
            h_mid[b] += acc2[k].hist_mid[b];
        }
    }
    fin_scratch_release(slot, acc2);

    uint32_t b1 = 2047u;
    for (uint32_t b = 0u; b < 2048u; b++) {
        if (cum + h_mid[b] > k_var) {
            b1 = b;
            break;
        }
        cum += h_mid[b];
    }

    int slot3 = -1;
    var_fin3_part *acc3 = (var_fin3_part *)fin_scratch_borrow(
        (size_t)nt * sizeof(var_fin3_part), &slot3);
    if (acc3 == NULL) {
        return BM_ERR_MEMORY;
    }
    var_fin3_job j3 = {
        .n_scen = n_scen,
        .parts = nt,
        .b0 = b0,
        .b1 = b1,
        .pnl = pnl,
        .acc = acc3,
    };
    if (nt == 1u) {
        var_fin_pass3_worker(&j3, 0u);
    } else {
        bm_sme_pool_run(var_fin_pass3_worker, &j3, nt);
    }
    uint32_t h_lo[1024] = {0};
    for (uint32_t k = 0u; k < nt; k++) {
        gt_sum += acc3[k].gt_sum;
        gt_cnt += acc3[k].gt_cnt;
        for (uint32_t b = 0u; b < 1024u; b++) {
            h_lo[b] += acc3[k].hist_lo[b];
        }
    }
    fin_scratch_release(slot3, acc3);

    uint32_t b2 = 1023u;
    for (uint32_t b = 0u; b < 1024u; b++) {
        if (cum + h_lo[b] > k_var) {
            b2 = b;
            break;
        }
        cum += h_lo[b];
    }
    for (uint32_t b = b2 + 1u; b < 1024u; b++) {
        if (h_lo[b] > 0u) {
            uint32_t k_full = (b0 << 21) | (b1 << 10) | b;
            gt_sum += (double)h_lo[b] * (double)order_key_to_float(k_full);
            gt_cnt += (uint64_t)h_lo[b];
        }
    }

    uint32_t var_key = (b0 << 21) | (b1 << 10) | b2;
    float var_val = order_key_to_float(var_key);
    uint64_t tail_cnt = (uint64_t)(n_scen - k_var);
    uint64_t eq_cnt = (tail_cnt > gt_cnt) ? (tail_cnt - gt_cnt) : 0ull;
    double cvar_val =
        (gt_sum + (double)eq_cnt * (double)var_val) / (double)tail_cnt;
    if (cvar_val < (double)var_val) {
        cvar_val = (double)var_val;
    }

    double std_pnl =
        (n_scen > 1u) ? sqrt(fmax(0.0, sq_c / (double)(n_scen - 1u))) : 0.0;
    summary_out[0] = var_val;
    summary_out[1] = (float)cvar_val;
    summary_out[2] = (float)mean_pnl;
    summary_out[3] = (float)std_pnl;
    return BM_OK;
}

bm_status bm_cpu_fin_portfolio_var_f32(
    const bm_fin_var_desc *desc, const float *chol_l, const float *mu,
    const float *delta, const float *gamma, const bm_fin_var_option *options,
    float *pnl_out, float *summary_out, const bm_fin_params *params)
{
    bm_status st = bm_fin_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    st = bm_fin_var_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (chol_l == NULL || delta == NULL || summary_out == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->n_options > 0u && options == NULL) {
        return BM_ERR_ARG;
    }
    const size_t M = (size_t)desc->n_assets;
    const size_t N = (size_t)desc->n_scen;
    const ptr_range outs[2] = {
        {pnl_out, pnl_out ? N * sizeof(float) : 0u},
        {summary_out, (size_t)BM_FIN_VAR_SUMMARY_FLOATS * sizeof(float)},
    };
    const ptr_range ins[5] = {
        {chol_l, M * M * sizeof(float)},
        {mu, mu ? M * sizeof(float) : 0u},
        {delta, M * sizeof(float)},
        {gamma, gamma ? M * sizeof(float) : 0u},
        {options,
         desc->n_options ? (size_t)desc->n_options * sizeof(bm_fin_var_option)
                         : 0u},
    };
    if (check_all_overlaps(outs, 2u, ins, 5u)) {
        return BM_ERR_ARG;
    }

    // Validate finite small parameter arrays
    for (size_t i = 0u; i < M; i++) {
        if (!isfinite(delta[i]) || (mu && !isfinite(mu[i])) ||
            (gamma && !isfinite(gamma[i]))) {
            return BM_ERR_NONFINITE;
        }
        for (size_t j = 0u; j <= i; j++) {
            if (!isfinite(chol_l[i * M + j])) {
                return BM_ERR_NONFINITE;
            }
        }
    }
    for (uint32_t k = 0u; k < desc->n_options; k++) {
        st = bm_fin_var_option_check(&options[k], desc->n_assets);
        if (st != BM_OK) {
            return st;
        }
    }

    float *pnl_use = pnl_out;
    int pnl_slot = -1;
    if (pnl_use == NULL) {
        pnl_use = (float *)fin_scratch_borrow(N * sizeof(float), &pnl_slot);
        if (pnl_use == NULL) {
            return BM_ERR_MEMORY;
        }
    }

    uint32_t req = params ? params->threads : 0u;
    uint32_t hist11[2048];
    double sum_pnl = 0.0, sum_sq = 0.0;
    st = bm_cpu_fin_portfolio_var_scen_range_f32(
        desc, 0u, desc->n_scen, chol_l, mu, delta, gamma, options, pnl_use,
        hist11, &sum_pnl, &sum_sq, req);
    if (st == BM_OK) {
        st = bm_cpu_fin_portfolio_var_finalize_f32(
            desc->n_scen, desc->alpha, pnl_use, hist11, sum_pnl, summary_out,
            req);
    }
    if (pnl_out == NULL) {
        fin_scratch_release(pnl_slot, pnl_use);
    }
    return st;
}
