// SPDX-License-Identifier: Apache-2.0
#pragma STDC FP_CONTRACT OFF

#include <arm_neon.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/battery.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON Electrochemical Energy Storage & Lithium-Ion
// Battery Physics engine. Emits zero SVE instructions outside streaming mode
// and makes zero Apple compute framework calls.

#define BAT_HIDDEN __attribute__((visibility("hidden")))
#define BAT_MAX_RAM_BYTES ((uint64_t)6ull << 30)
#define BAT_ST_NONFINITE 1u
#define BAT_ST_RANGE 2u
#define BAT_ST_MEMORY 4u

#define BAT_F_CONST 96485.33212
#define BAT_F_CONST_F 96485.332f
#define BAT_R_CONST 8.314462618
#define BAT_R_CONST_F 8.3144626f
#define BAT_PI 3.14159265358979323846
#define BAT_PI_F 3.14159265358979323846f
#define BAT_HALF_PI_F 1.57079632679489661923f
#define BAT_TWO_PI_F 6.28318530717958647692f

// ---------------------------------------------------------------------------
// Performance-Core Detection & Per-Thread TLS Scratch
// ---------------------------------------------------------------------------

static pthread_once_t g_bat_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_bat_pcores = 1u;

static void detect_bat_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_BATTERY_MAX_THREADS) cores = BM_BATTERY_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_bat_pcores = cores;
}

BAT_HIDDEN uint32_t bm_battery_pcores(void)
{
    pthread_once(&g_bat_pcores_once, detect_bat_pcores);
    return g_bat_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_battery_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

#define BAT_TLS_SLOTS 16u

typedef struct bat_tls_slot {
    void *ptr;
    size_t cap;
    int in_use;
} bat_tls_slot;

typedef struct bat_tls_pool {
    bat_tls_slot slots[BAT_TLS_SLOTS];
} bat_tls_pool;

static pthread_once_t g_bat_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_bat_tls_key;

static void bat_tls_destroy(void *p)
{
    bat_tls_pool *tp = (bat_tls_pool *)p;
    if (tp != NULL) {
        for (uint32_t i = 0u; i < BAT_TLS_SLOTS; i++) free(tp->slots[i].ptr);
        free(tp);
    }
}

static void bat_tls_key_init(void)
{
    pthread_key_create(&g_bat_tls_key, bat_tls_destroy);
}

static void *bat_scratch_alloc(size_t bytes, int *slot_out)
{
    const size_t tls_cap = 64u * 1024u * 1024u;
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= tls_cap) {
        pthread_once(&g_bat_tls_once, bat_tls_key_init);
        bat_tls_pool *tp = (bat_tls_pool *)pthread_getspecific(g_bat_tls_key);
        if (tp == NULL) {
            tp = (bat_tls_pool *)calloc(1u, sizeof(bat_tls_pool));
            if (tp != NULL) pthread_setspecific(g_bat_tls_key, tp);
        }
        if (tp != NULL) {
            for (uint32_t i = 0u; i < BAT_TLS_SLOTS; i++) {
                if (!tp->slots[i].in_use) {
                    if (tp->slots[i].cap < bytes) {
                        void *np = realloc(tp->slots[i].ptr, bytes);
                        if (np == NULL) return NULL;
                        tp->slots[i].ptr = np;
                        tp->slots[i].cap = bytes;
                    }
                    tp->slots[i].in_use = 1;
                    *slot_out = (int)i;
                    return tp->slots[i].ptr;
                }
            }
        }
    }
    return malloc(bytes);
}

static void bat_scratch_free(void *ptr, int slot)
{
    if (ptr == NULL) return;
    if (slot >= 0 && (uint32_t)slot < BAT_TLS_SLOTS) {
        bat_tls_pool *tp = (bat_tls_pool *)pthread_getspecific(g_bat_tls_key);
        if (tp != NULL) {
            tp->slots[slot].in_use = 0;
            return;
        }
    }
    free(ptr);
}

// ---------------------------------------------------------------------------
// Pointer-Overlap, Safe Scaling & Diagnostics Helpers
// ---------------------------------------------------------------------------

typedef struct bat_ptr_range {
    const void *ptr;
    size_t len;
} bat_ptr_range;

static inline int ptr_ranges_overlap(bat_ptr_range a, bat_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    uintptr_t a0 = (uintptr_t)a.ptr;
    uintptr_t b0 = (uintptr_t)b.ptr;
    if (a0 < b0) return (b0 - a0) < a.len;
    return (a0 - b0) < b.len;
}

static int check_cpu_overlaps(const bat_ptr_range *outs, size_t n_outs,
                              const bat_ptr_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].ptr == NULL || outs[i].len == 0u) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (ptr_ranges_overlap(outs[i], outs[j])) return 1;
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (ptr_ranges_overlap(outs[i], ins[j])) return 1;
        }
    }
    return 0;
}

static inline bm_status flags_to_status(uint32_t fl)
{
    if ((fl & BAT_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((fl & BAT_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((fl & BAT_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline void ssq_add_d(double *sc, double *ss, double x)
{
    double ax = fabs(x);
    if (ax == 0.0) return;
    if (!isfinite(ax)) {
        *sc = ax;
        *ss = 1.0;
        return;
    }
    if (!isfinite(*sc)) return;
    if (*sc == 0.0) {
        *sc = ax;
        *ss = 1.0;
    } else if (ax > *sc) {
        double r = *sc / ax;
        *ss = 1.0 + (*ss) * (r * r);
        *sc = ax;
    } else {
        double r = ax / (*sc);
        *ss += r * r;
    }
}

static inline void ssq_merge_d(double *sc, double *ss, double b_sc, double b_ss)
{
    if (b_sc == 0.0) return;
    if (!isfinite(b_sc) || !isfinite(b_ss)) {
        *sc = b_sc;
        *ss = b_ss;
        return;
    }
    if (!isfinite(*sc)) return;
    if (*sc == 0.0) {
        *sc = b_sc;
        *ss = b_ss;
    } else if (b_sc >= *sc) {
        double r = (*sc) / b_sc;
        *ss = b_ss + (*ss) * (r * r);
        *sc = b_sc;
    } else {
        double r = b_sc / (*sc);
        *ss += b_ss * (r * r);
    }
}

static inline double ssq_rms_d(double sc, double ss, size_t n)
{
    if (n == 0u || sc == 0.0 || !isfinite(sc) || !isfinite(ss)) return 0.0;
    return sc * sqrt(ss / (double)n);
}

// Pure normal-mode ARM64 NEON finiteness check with explicit vceqq_f32 NaN
// detection before any vmaxq_f32 call (fmaxnm silently suppresses NaN).
static inline int check_all_finite_neon(const float *a, size_t n)
{
    size_t i = 0u;
    uint32x4_t ok = vdupq_n_u32(0xFFFFFFFFu);
    float32x4_t vinf = vdupq_n_f32(INFINITY);
    for (; i + 4u <= n; i += 4u) {
        float32x4_t v = vld1q_f32(a + i);
        uint32x4_t eq = vceqq_f32(v, v);
        uint32x4_t lt = vcltq_f32(vabsq_f32(v), vinf);
        ok = vandq_u32(ok, vandq_u32(eq, lt));
    }
    if (vminvq_u32(ok) == 0u) return 0;
    for (; i < n; i++) {
        if (!isfinite(a[i])) return 0;
    }
    return 1;
}

// Fast accurate 4-wide NEON expf for finite inputs (0 below -88, clamped <= 87.3).
static inline float32x4_t neon_expf4_clamped(float32x4_t x)
{
    uint32x4_t under = vcltq_f32(x, vdupq_n_f32(-88.0f));
    float32x4_t lo = vdupq_n_f32(-87.3f);
    float32x4_t hi = vdupq_n_f32(87.3f);
    x = vminq_f32(vmaxq_f32(x, lo), hi);
    const float32x4_t inv_ln2 = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
    float32x4_t fx = vrndaq_f32(vmulq_f32(x, inv_ln2));
    int32x4_t k = vcvtq_s32_f32(fx);
    float32x4_t r = vfmsq_f32(x, fx, ln2_hi);
    r = vfmsq_f32(r, fx, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vfmaq_f32(r, p, vmulq_f32(r, r));
    p = vaddq_f32(p, vdupq_n_f32(1.0f));
    int32x4_t pow2 = vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23);
    float32x4_t res = vmulq_f32(p, vreinterpretq_f32_s32(pow2));
    return vbslq_f32(under, vdupq_n_f32(0.0f), res);
}

static inline float32x4_t neon_expm1f4_pos(float32x4_t x)
{
    uint32x4_t sm = vcltq_f32(x, vdupq_n_f32(0.02f));
    float32x4_t x2 = vmulq_f32(x, x);
    float32x4_t ts = vfmaq_f32(x, x2,
        vfmaq_f32(vdupq_n_f32(0.5f), x, vdupq_n_f32(1.0f / 6.0f)));
    float32x4_t ex = vsubq_f32(neon_expf4_clamped(x), vdupq_n_f32(1.0f));
    return vbslq_f32(sm, ts, ex);
}

// Fast accurate 4-wide NEON tanh(x) = 1 - 2 / (exp(2x) + 1) using negative exp.
static inline float32x4_t neon_tanhf4(float32x4_t x)
{
    float32x4_t ax = vabsq_f32(x);
    float32x4_t e = neon_expf4_clamped(vmulq_f32(vdupq_n_f32(-2.0f), ax));
    float32x4_t num = vsubq_f32(vdupq_n_f32(1.0f), e);
    float32x4_t den = vaddq_f32(vdupq_n_f32(1.0f), e);
    float32x4_t t = vdivq_f32(num, den);
    uint32x4_t sgn = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x80000000u));
    return vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(t), sgn));
}

// Fast 4-wide NEON logf for strictly positive finite x.
static inline float32x4_t neon_logf4_pos(float32x4_t x)
{
    int32x4_t xi = vreinterpretq_s32_f32(x);
    int32x4_t exp_i = vsubq_s32(vshrq_n_s32(xi, 23), vdupq_n_s32(127));
    int32x4_t mant_i = vorrq_s32(vandq_s32(xi, vdupq_n_s32(0x007FFFFF)),
                                 vdupq_n_s32(0x3F800000));
    float32x4_t m = vreinterpretq_f32_s32(mant_i);
    uint32x4_t gt = vcgtq_f32(m, vdupq_n_f32(1.41421356237f));
    m = vbslq_f32(gt, vmulq_f32(m, vdupq_n_f32(0.5f)), m);
    exp_i = vaddq_s32(exp_i, vreinterpretq_s32_u32(vshrq_n_u32(gt, 31)));
    float32x4_t f = vsubq_f32(m, vdupq_n_f32(1.0f));
    float32x4_t u = vdivq_f32(f, vaddq_f32(m, vdupq_n_f32(1.0f)));
    float32x4_t u2 = vmulq_f32(u, u);
    float32x4_t p = vdupq_n_f32(0.22222222f);
    p = vfmaq_f32(vdupq_n_f32(0.28571429f), p, u2);
    p = vfmaq_f32(vdupq_n_f32(0.40000000f), p, u2);
    p = vfmaq_f32(vdupq_n_f32(0.66666667f), p, u2);
    p = vfmaq_f32(vdupq_n_f32(2.0f), p, u2);
    float32x4_t lm = vmulq_f32(u, p);
    float32x4_t ef = vcvtq_f32_s32(exp_i);
    return vfmaq_f32(lm, ef, vdupq_n_f32(0.69314718056f));
}

// Fast 4-wide NEON asinhf(x) = sign(x) * log(|x| + sqrt(x^2 + 1)) (safe near 0).
static inline float32x4_t neon_asinhf4(float32x4_t x)
{
    float32x4_t ax = vabsq_f32(x);
    float32x4_t x2 = vmulq_f32(ax, ax);
    float32x4_t r = neon_logf4_pos(vaddq_f32(ax, vsqrtq_f32(vaddq_f32(x2, vdupq_n_f32(1.0f)))));
    // Small-x Taylor x - x^3/6 + 3*x^5/40 for |x| < 0.05 to avoid log(1+x) cancellation
    float32x4_t ts = vmulq_f32(ax, vfmaq_f32(vdupq_n_f32(1.0f),
        x2, vfmaq_f32(vdupq_n_f32(-1.0f / 6.0f), x2, vdupq_n_f32(3.0f / 40.0f))));
    uint32x4_t sm = vcltq_f32(ax, vdupq_n_f32(0.05f));
    float32x4_t mag = vbslq_f32(sm, ts, r);
    uint32x4_t sgn = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x80000000u));
    return vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(mag), sgn));
}

// Safe scalar expm1f(-u) = 1 - exp(-u) for u >= 0 without small-u cancellation.
static inline float one_minus_exp_neg_f32(float u)
{
    if (u <= 0.0f) return 0.0f;
    if (u < 1.0e-3f) return u * (1.0f - 0.5f * u + (1.0f / 6.0f) * u * u);
    if (u > 80.0f) return 1.0f;
    return -expm1f(-u);
}

// ---------------------------------------------------------------------------
// Analytical OCV Functions (Shared Across SPMe, DFN, and BMS EKF)
// ---------------------------------------------------------------------------

static inline void ocv_cathode_eval(float y, float *u_out, float *du_out)
{
    float yc = y < 1.0e-4f ? 1.0e-4f : (y > 0.9999f ? 0.9999f : y);
    float th = tanhf(6.0f * (yc - 0.55f));
    float e1 = expf(-12.0f * yc);
    float e2 = expf(10.0f * (yc - 1.0f));
    if (u_out != NULL) {
        *u_out = 4.35f - 0.85f * yc - 0.12f * th + 0.06f * e1 - 0.05f * e2;
    }
    if (du_out != NULL) {
        float sech2 = 1.0f - th * th;
        *du_out = -0.85f - 0.72f * sech2 - 0.72f * e1 - 0.50f * e2;
    }
}

static inline void ocv_anode_eval(float x, float *u_out, float *du_out)
{
    float xc = x < 1.0e-4f ? 1.0e-4f : (x > 0.9999f ? 0.9999f : x);
    float th = tanhf(8.0f * (xc - 0.20f));
    float e1 = expf(-18.0f * xc);
    float e2 = expf(12.0f * (xc - 1.0f));
    if (u_out != NULL) {
        *u_out = 0.16f - 0.08f * th + 0.45f * e1 - 0.02f * e2;
    }
    if (du_out != NULL) {
        float sech2 = 1.0f - th * th;
        *du_out = -0.64f * sech2 - 8.10f * e1 - 0.24f * e2;
    }
}

static inline void ocv_ecm_eval(float soc, float *u_out, float *du_out)
{
    float zc = soc < 0.0f ? 0.0f : (soc > 1.0f ? 1.0f : soc);
    float th = tanhf(5.0f * (zc - 0.15f));
    float e1 = expf(-15.0f * zc);
    float e2 = expf(8.0f * (zc - 1.0f));
    if (u_out != NULL) {
        *u_out = 3.00f + 1.15f * zc + 0.12f * th - 0.08f * e1 + 0.06f * e2;
    }
    if (du_out != NULL) {
        float sech2 = 1.0f - th * th;
        *du_out = 1.15f + 0.60f * sech2 + 1.20f * e1 + 0.48f * e2;
    }
}

static inline void ocv_cathode_eval_neon4(float32x4_t y, float32x4_t *u_out)
{
    float32x4_t yc =
        vminq_f32(vmaxq_f32(y, vdupq_n_f32(1.0e-4f)), vdupq_n_f32(0.9999f));
    float32x4_t th = neon_tanhf4(
        vmulq_f32(vdupq_n_f32(6.0f), vsubq_f32(yc, vdupq_n_f32(0.55f))));
    float32x4_t e1 = neon_expf4_clamped(vmulq_f32(vdupq_n_f32(-12.0f), yc));
    float32x4_t e2 = neon_expf4_clamped(
        vmulq_f32(vdupq_n_f32(10.0f), vsubq_f32(yc, vdupq_n_f32(1.0f))));
    float32x4_t u = vfmsq_f32(vdupq_n_f32(4.35f), vdupq_n_f32(0.85f), yc);
    u = vfmsq_f32(u, vdupq_n_f32(0.12f), th);
    u = vfmaq_f32(u, vdupq_n_f32(0.06f), e1);
    u = vfmsq_f32(u, vdupq_n_f32(0.05f), e2);
    *u_out = u;
}

static inline void ocv_anode_eval_neon4(float32x4_t x, float32x4_t *u_out)
{
    float32x4_t xc =
        vminq_f32(vmaxq_f32(x, vdupq_n_f32(1.0e-4f)), vdupq_n_f32(0.9999f));
    float32x4_t th = neon_tanhf4(
        vmulq_f32(vdupq_n_f32(8.0f), vsubq_f32(xc, vdupq_n_f32(0.20f))));
    float32x4_t e1 = neon_expf4_clamped(vmulq_f32(vdupq_n_f32(-18.0f), xc));
    float32x4_t e2 = neon_expf4_clamped(
        vmulq_f32(vdupq_n_f32(12.0f), vsubq_f32(xc, vdupq_n_f32(1.0f))));
    float32x4_t u = vfmsq_f32(vdupq_n_f32(0.16f), vdupq_n_f32(0.08f), th);
    u = vfmaq_f32(u, vdupq_n_f32(0.45f), e1);
    u = vfmsq_f32(u, vdupq_n_f32(0.02f), e2);
    *u_out = u;
}

static inline int neon_vec4_all_finite(float32x4_t v)
{
    uint32x4_t eq = vceqq_f32(v, v);
    uint32x4_t lt = vcltq_f32(vabsq_f32(v), vdupq_n_f32(INFINITY));
    return vminvq_u32(vandq_u32(eq, lt)) != 0u;
}

static inline void ocv_ecm_eval_neon4(float32x4_t soc, float32x4_t *u_out,
                                      float32x4_t *du_out)
{
    float32x4_t zc = vminq_f32(vmaxq_f32(soc, vdupq_n_f32(0.0f)), vdupq_n_f32(1.0f));
    float32x4_t th = neon_tanhf4(vmulq_f32(vdupq_n_f32(5.0f),
                                           vsubq_f32(zc, vdupq_n_f32(0.15f))));
    float32x4_t e1 = neon_expf4_clamped(vmulq_f32(vdupq_n_f32(-15.0f), zc));
    float32x4_t e2 = neon_expf4_clamped(
        vmulq_f32(vdupq_n_f32(8.0f), vsubq_f32(zc, vdupq_n_f32(1.0f))));
    float32x4_t u = vfmaq_f32(vdupq_n_f32(3.00f), vdupq_n_f32(1.15f), zc);
    u = vfmaq_f32(u, vdupq_n_f32(0.12f), th);
    u = vfmsq_f32(u, vdupq_n_f32(0.08f), e1);
    u = vfmaq_f32(u, vdupq_n_f32(0.06f), e2);
    *u_out = u;
    float32x4_t sech2 = vfmsq_f32(vdupq_n_f32(1.0f), th, th);
    float32x4_t du = vfmaq_f32(vdupq_n_f32(1.15f), vdupq_n_f32(0.60f), sech2);
    du = vfmaq_f32(du, vdupq_n_f32(1.20f), e1);
    du = vfmaq_f32(du, vdupq_n_f32(0.48f), e2);
    *du_out = du;
}

bm_status bm_battery_ocv_cathode_f32(float y, float *u_out, float *du_out)
{
    if (u_out == NULL && du_out == NULL) return BM_ERR_ARG;
    if (!isfinite(y)) return BM_ERR_NONFINITE;
    if (y < 0.0f || y > 1.0f) return BM_ERR_RANGE;
    ocv_cathode_eval(y, u_out, du_out);
    return BM_OK;
}

bm_status bm_battery_ocv_anode_f32(float x, float *u_out, float *du_out)
{
    if (u_out == NULL && du_out == NULL) return BM_ERR_ARG;
    if (!isfinite(x)) return BM_ERR_NONFINITE;
    if (x < 0.0f || x > 1.0f) return BM_ERR_RANGE;
    ocv_anode_eval(x, u_out, du_out);
    return BM_OK;
}

bm_status bm_battery_ocv_ecm_f32(float soc, float *u_out, float *du_out)
{
    if (u_out == NULL && du_out == NULL) return BM_ERR_ARG;
    if (!isfinite(soc)) return BM_ERR_NONFINITE;
    if (soc < 0.0f || soc > 1.0f) return BM_ERR_RANGE;
    ocv_ecm_eval(soc, u_out, du_out);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Default Parameter Constructors & Strict Validators (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_battery_spme_params bm_battery_spme_params_default(uint32_t batch,
                                                      uint32_t n_steps,
                                                      float dt)
{
    bm_battery_spme_params p;
    memset(&p, 0, sizeof p);
    p.batch = batch;
    p.n_steps = n_steps;
    p.n_r = 16u;
    p.n_e = 12u;
    p.dt = dt;
    p.cs_n_max = 30555.0f;
    p.cs_p_max = 51554.0f;
    p.d_e = 7.5e-10f;
    p.kappa_e = 1.1f;
    p.t_plus = 0.363f;
    p.eps_en = 0.30f;
    p.eps_es = 0.40f;
    p.eps_ep = 0.30f;
    return p;
}

bm_battery_dfn_params bm_battery_dfn_params_default(uint32_t batch,
                                                    uint32_t n_steps, float dt)
{
    bm_battery_dfn_params p;
    memset(&p, 0, sizeof p);
    p.batch = batch;
    p.n_steps = n_steps;
    p.n_n = 10u;
    p.n_s = 6u;
    p.n_p = 10u;
    p.n_r = 8u;
    p.max_newton = 12u;
    p.dt = dt;
    p.cs_n_max = 30555.0f;
    p.cs_p_max = 51554.0f;
    p.d_e = 7.5e-10f;
    p.kappa_e = 1.1f;
    p.t_plus = 0.363f;
    p.eps_en = 0.30f;
    p.eps_es = 0.40f;
    p.eps_ep = 0.30f;
    p.sigma_n = 100.0f;
    p.sigma_p = 10.0f;
    p.tol = 1.0e-5f;
    return p;
}

bm_battery_eis_params bm_battery_eis_params_default(uint32_t batch,
                                                    uint32_t n_freqs,
                                                    bm_battery_eis_model model)
{
    bm_battery_eis_params p;
    memset(&p, 0, sizeof p);
    p.batch = batch;
    p.n_freqs = n_freqs;
    p.model = model;
    return p;
}

bm_battery_aging_params bm_battery_aging_params_default(uint32_t batch,
                                                        uint32_t n_cycles)
{
    bm_battery_aging_params p;
    memset(&p, 0, sizeof p);
    p.batch = batch;
    p.n_cycles = n_cycles;
    p.sample_stride = 0u;
    p.k_sei_ref = 2.0e-22f;
    p.ea_sei = 48000.0f;
    p.alpha_sei = 0.5f;
    p.k_pl_ref = 5.0e-7f;
    p.ea_pl = 35000.0f;
    p.c_pl_crit = 1.5f;
    p.k_lam = 1.2e-5f;
    p.sei_cap_factor = 1.5e6f;
    p.sei_res_factor = 2.0e5f;
    p.t_ref = 298.15f;
    p.eol_soh = 0.80f;
    return p;
}

bm_battery_thermal3d_params bm_battery_thermal3d_params_default(
    uint32_t nx, uint32_t ny, uint32_t nz, uint32_t n_steps, float dt)
{
    bm_battery_thermal3d_params p;
    memset(&p, 0, sizeof p);
    p.nx = nx;
    p.ny = ny;
    p.nz = nz;
    p.n_steps = n_steps;
    p.dt = dt;
    p.dx = 0.005f;
    p.dy = 0.005f;
    p.dz = 0.005f;
    p.rho = 2100.0f;
    p.cp = 1000.0f;
    p.kx = 20.0f;
    p.ky = 20.0f;
    p.kz = 1.5f;
    p.h_conv = 0.0f;
    p.h_face = 0.0f;
    p.t_amb = 298.15f;
    p.q_uniform = 0.0f;
    for (int f = 0; f < 6; f++) p.bc_type[f] = BM_BATTERY_THERMAL_BC_ADIABATIC;
    p.arrh_a[0] = 1.667e15f;
    p.arrh_a[1] = 2.500e13f;
    p.arrh_a[2] = 6.667e13f;
    p.arrh_a[3] = 5.140e25f;
    p.arrh_ea[0] = 1.3508e5f;
    p.arrh_ea[1] = 1.3508e5f;
    p.arrh_ea[2] = 1.3960e5f;
    p.arrh_ea[3] = 2.7400e5f;
    p.arrh_dh[0] = 3.85e4f;
    p.arrh_dh[1] = 2.57e5f;
    p.arrh_dh[2] = 1.57e5f;
    p.arrh_dh[3] = 6.20e4f;
    p.t_runaway = 450.0f;
    return p;
}

bm_battery_bms_ekf_params bm_battery_bms_ekf_params_default(uint32_t batch,
                                                            uint32_t n_steps,
                                                            float dt)
{
    bm_battery_bms_ekf_params p;
    memset(&p, 0, sizeof p);
    p.batch = batch;
    p.n_steps = n_steps;
    p.n_ocv = 0u;
    p.dt = dt;
    p.nis_thresh = 9.0f;
    p.r0_adapt_rate = 0.0f;
    p.soh_adapt_rate = 0.0f;
    p.i_adapt_min = 0.5f;
    return p;
}

bm_status bm_battery_spme_params_check(const bm_battery_spme_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    const uint32_t nr = p->n_r == 0u ? 16u : p->n_r;
    const uint32_t ne = p->n_e == 0u ? 12u : p->n_e;
    if (p->batch == 0u || p->batch > BM_BATTERY_SPME_MAX_BATCH ||
        p->n_steps == 0u || p->n_steps > BM_BATTERY_SPME_MAX_STEPS ||
        nr < BM_BATTERY_SPME_MIN_NR || nr > BM_BATTERY_SPME_MAX_NR ||
        ne < BM_BATTERY_SPME_MIN_NE || ne > BM_BATTERY_SPME_MAX_NE ||
        p->threads > BM_BATTERY_MAX_THREADS ||
        (p->flags & ~(BM_BATTERY_SPME_FLAG_BACKWARD_EULER |
                      BM_BATTERY_SPME_FLAG_SHARED_CURRENT)) != 0u) {
        return BM_ERR_ARG;
    }
    const float fs[9] = {p->dt,     p->cs_n_max, p->cs_p_max,
                         p->d_e,    p->kappa_e,  p->t_plus,
                         p->eps_en, p->eps_es,   p->eps_ep};
    for (int i = 0; i < 9; i++) {
        if (!isfinite(fs[i])) return BM_ERR_NONFINITE;
    }
    const float cs_nm = p->cs_n_max == 0.0f ? 30555.0f : p->cs_n_max;
    const float cs_pm = p->cs_p_max == 0.0f ? 51554.0f : p->cs_p_max;
    const float d_e = p->d_e == 0.0f ? 7.5e-10f : p->d_e;
    const float k_e = p->kappa_e == 0.0f ? 1.1f : p->kappa_e;
    const float tp = p->t_plus == 0.0f ? 0.363f : p->t_plus;
    const float een = p->eps_en == 0.0f ? 0.30f : p->eps_en;
    const float ees = p->eps_es == 0.0f ? 0.40f : p->eps_es;
    const float eep = p->eps_ep == 0.0f ? 0.30f : p->eps_ep;
    if (p->dt <= 0.0f || cs_nm <= 0.0f || cs_pm <= 0.0f || d_e <= 0.0f ||
        k_e <= 0.0f || tp <= 0.0f || tp >= 1.0f || een <= 0.0f || een > 1.0f ||
        ees <= 0.0f || ees > 1.0f || eep <= 0.0f || eep > 1.0f) {
        return BM_ERR_RANGE;
    }
    if (p->cs_n_max < 0.0f || p->cs_p_max < 0.0f || p->d_e < 0.0f ||
        p->kappa_e < 0.0f || p->t_plus < 0.0f || p->eps_en < 0.0f ||
        p->eps_es < 0.0f || p->eps_ep < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(d_e * p->dt) || (d_e * p->dt) <= 0.0f ||
        !isfinite(k_e * powf(een, 1.5f)) || (k_e * powf(een, 1.5f)) <= 0.0f ||
        !isfinite(k_e * powf(ees, 1.5f)) || (k_e * powf(ees, 1.5f)) <= 0.0f ||
        !isfinite(k_e * powf(eep, 1.5f)) || (k_e * powf(eep, 1.5f)) <= 0.0f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_battery_dfn_params_check(const bm_battery_dfn_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    const uint32_t nn = p->n_n == 0u ? 10u : p->n_n;
    const uint32_t ns = p->n_s == 0u ? 6u : p->n_s;
    const uint32_t np = p->n_p == 0u ? 10u : p->n_p;
    const uint32_t nr = p->n_r == 0u ? 8u : p->n_r;
    const uint32_t mn = p->max_newton == 0u ? 12u : p->max_newton;
    if (p->batch == 0u || p->batch > BM_BATTERY_DFN_MAX_BATCH ||
        p->n_steps == 0u || p->n_steps > BM_BATTERY_DFN_MAX_STEPS ||
        nn < BM_BATTERY_DFN_MIN_SEG || nn > BM_BATTERY_DFN_MAX_SEG ||
        ns < BM_BATTERY_DFN_MIN_SEG || ns > BM_BATTERY_DFN_MAX_SEG ||
        np < BM_BATTERY_DFN_MIN_SEG || np > BM_BATTERY_DFN_MAX_SEG ||
        (nn + ns + np) > BM_BATTERY_DFN_MAX_NX ||
        nr < BM_BATTERY_DFN_MIN_NR || nr > BM_BATTERY_DFN_MAX_NR ||
        mn > BM_BATTERY_DFN_MAX_NEWTON ||
        p->threads > BM_BATTERY_MAX_THREADS ||
        (p->flags & ~(BM_BATTERY_DFN_FLAG_SHARED_CURRENT |
                      BM_BATTERY_DFN_FLAG_FIXED_ITERS)) != 0u) {
        return BM_ERR_ARG;
    }
    const float fs[12] = {p->dt,     p->cs_n_max, p->cs_p_max, p->d_e,
                          p->kappa_e, p->t_plus,  p->eps_en,   p->eps_es,
                          p->eps_ep, p->sigma_n,  p->sigma_p,  p->tol};
    for (int i = 0; i < 12; i++) {
        if (!isfinite(fs[i])) return BM_ERR_NONFINITE;
    }
    const float cs_nm = p->cs_n_max == 0.0f ? 30555.0f : p->cs_n_max;
    const float cs_pm = p->cs_p_max == 0.0f ? 51554.0f : p->cs_p_max;
    const float d_e = p->d_e == 0.0f ? 7.5e-10f : p->d_e;
    const float k_e = p->kappa_e == 0.0f ? 1.1f : p->kappa_e;
    const float tp = p->t_plus == 0.0f ? 0.363f : p->t_plus;
    const float een = p->eps_en == 0.0f ? 0.30f : p->eps_en;
    const float ees = p->eps_es == 0.0f ? 0.40f : p->eps_es;
    const float eep = p->eps_ep == 0.0f ? 0.30f : p->eps_ep;
    const float sn = p->sigma_n == 0.0f ? 100.0f : p->sigma_n;
    const float sp = p->sigma_p == 0.0f ? 10.0f : p->sigma_p;
    if (p->dt <= 0.0f || cs_nm <= 0.0f || cs_pm <= 0.0f || d_e <= 0.0f ||
        k_e <= 0.0f || tp <= 0.0f || tp >= 1.0f || een <= 0.0f || een > 1.0f ||
        ees <= 0.0f || ees > 1.0f || eep <= 0.0f || eep > 1.0f || sn <= 0.0f ||
        sp <= 0.0f || p->tol < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (p->cs_n_max < 0.0f || p->cs_p_max < 0.0f || p->d_e < 0.0f ||
        p->kappa_e < 0.0f || p->t_plus < 0.0f || p->eps_en < 0.0f ||
        p->eps_es < 0.0f || p->eps_ep < 0.0f || p->sigma_n < 0.0f ||
        p->sigma_p < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(d_e * p->dt) || (d_e * p->dt) <= 0.0f) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_battery_eis_params_check(const bm_battery_eis_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->batch == 0u || p->batch > BM_BATTERY_EIS_MAX_BATCH ||
        p->n_freqs == 0u || p->n_freqs > BM_BATTERY_EIS_MAX_FREQS ||
        (int)p->model < BM_BATTERY_EIS_RANDLES ||
        (int)p->model > BM_BATTERY_EIS_P2D_SPHERICAL ||
        p->threads > BM_BATTERY_MAX_THREADS ||
        (p->flags & ~(BM_BATTERY_EIS_FLAG_BLOCKING_WARBURG |
                      BM_BATTERY_EIS_FLAG_KRAMERS_KRONIG)) != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_battery_aging_params_check(const bm_battery_aging_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->batch == 0u || p->batch > BM_BATTERY_AGING_MAX_BATCH ||
        p->n_cycles == 0u || p->n_cycles > BM_BATTERY_AGING_MAX_CYCLES ||
        p->sample_stride > p->n_cycles ||
        p->threads > BM_BATTERY_MAX_THREADS || p->flags != 0u) {
        return BM_ERR_ARG;
    }
    const float fs[11] = {p->k_sei_ref,      p->ea_sei,         p->alpha_sei,
                          p->k_pl_ref,       p->ea_pl,          p->c_pl_crit,
                          p->k_lam,          p->sei_cap_factor, p->sei_res_factor,
                          p->t_ref,          p->eol_soh};
    for (int i = 0; i < 11; i++) {
        if (!isfinite(fs[i])) return BM_ERR_NONFINITE;
    }
    const float t_ref = p->t_ref == 0.0f ? 298.15f : p->t_ref;
    const float eol = p->eol_soh == 0.0f ? 0.80f : p->eol_soh;
    if (p->k_sei_ref < 0.0f || p->ea_sei < 0.0f || p->alpha_sei < 0.0f ||
        p->alpha_sei > 1.0f || p->k_pl_ref < 0.0f || p->ea_pl < 0.0f ||
        p->c_pl_crit < 0.0f || p->k_lam < 0.0f || p->sei_cap_factor < 0.0f ||
        p->sei_res_factor < 0.0f || t_ref <= 0.0f || p->t_ref < 0.0f ||
        eol <= 0.0f || eol >= 1.0f || p->eol_soh < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(p->ea_sei / (BAT_R_CONST_F * t_ref)) ||
        !isfinite(p->ea_pl / (BAT_R_CONST_F * t_ref))) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status
bm_battery_thermal3d_params_check(const bm_battery_thermal3d_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->nx < BM_BATTERY_THERMAL_MIN_DIM || p->nx > BM_BATTERY_THERMAL_MAX_DIM ||
        p->ny < BM_BATTERY_THERMAL_MIN_DIM || p->ny > BM_BATTERY_THERMAL_MAX_DIM ||
        p->nz < BM_BATTERY_THERMAL_MIN_DIM || p->nz > BM_BATTERY_THERMAL_MAX_DIM ||
        p->n_steps == 0u || p->n_steps > BM_BATTERY_THERMAL_MAX_STEPS ||
        p->threads > BM_BATTERY_MAX_THREADS || p->flags != 0u) {
        return BM_ERR_ARG;
    }
    uint64_t ncells = (uint64_t)p->nx * (uint64_t)p->ny * (uint64_t)p->nz;
    if (ncells > BM_BATTERY_THERMAL_MAX_CELLS) return BM_ERR_ARG;
    for (int f = 0; f < 6; f++) {
        if (p->bc_type[f] > BM_BATTERY_THERMAL_BC_CONVECTIVE) return BM_ERR_ARG;
    }
    const float fs[14] = {p->dt,        p->dx,     p->dy,     p->dz,
                          p->rho,       p->cp,     p->kx,     p->ky,
                          p->kz,        p->h_conv, p->h_face, p->t_amb,
                          p->q_uniform, p->t_runaway};
    for (int i = 0; i < 14; i++) {
        if (!isfinite(fs[i])) return BM_ERR_NONFINITE;
    }
    for (int s = 0; s < 4; s++) {
        if (!isfinite(p->arrh_a[s]) || !isfinite(p->arrh_ea[s]) ||
            !isfinite(p->arrh_dh[s])) {
            return BM_ERR_NONFINITE;
        }
    }
    const float rho = p->rho == 0.0f ? 2100.0f : p->rho;
    const float cp = p->cp == 0.0f ? 1000.0f : p->cp;
    const float kx = p->kx == 0.0f ? 20.0f : p->kx;
    const float ky = p->ky == 0.0f ? 20.0f : p->ky;
    const float kz = p->kz == 0.0f ? 1.5f : p->kz;
    const float t_amb = p->t_amb == 0.0f ? 298.15f : p->t_amb;
    const float t_run = p->t_runaway == 0.0f ? 450.0f : p->t_runaway;
    if (p->dt <= 0.0f || p->dx <= 0.0f || p->dy <= 0.0f || p->dz <= 0.0f ||
        rho <= 0.0f || cp <= 0.0f || kx <= 0.0f || ky <= 0.0f || kz <= 0.0f ||
        p->rho < 0.0f || p->cp < 0.0f || p->kx < 0.0f || p->ky < 0.0f ||
        p->kz < 0.0f || p->h_conv < 0.0f || p->h_face < 0.0f ||
        t_amb <= 0.0f || p->t_amb < 0.0f || t_run <= 0.0f ||
        p->t_runaway < 0.0f) {
        return BM_ERR_RANGE;
    }
    const float rcp = rho * cp;
    if (!isfinite(rcp) || rcp <= 0.0f) return BM_ERR_RANGE;
    const float ax = (kx * p->dt) / (rcp * p->dx * p->dx);
    const float ay = (ky * p->dt) / (rcp * p->dy * p->dy);
    const float az = (kz * p->dt) / (rcp * p->dz * p->dz);
    const float bx = (p->h_face * p->dt) / (rcp * p->dx);
    const float by = (p->h_face * p->dt) / (rcp * p->dy);
    const float bz = (p->h_face * p->dt) / (rcp * p->dz);
    const float hc = (p->h_conv * p->dt) / rcp;
    const float qu = (p->q_uniform * p->dt) / rcp;
    const float rcp_inv_dt = rcp / p->dt;
    if (!isfinite(ax) || !isfinite(ay) || !isfinite(az) || !isfinite(bx) ||
        !isfinite(by) || !isfinite(bz) || !isfinite(hc) || !isfinite(qu) ||
        !isfinite(rcp_inv_dt) || ax > 1.0e20f || ay > 1.0e20f ||
        az > 1.0e20f || hc > 1.0e20f) {
        return BM_ERR_RANGE;
    }
    const float fx = p->h_face * p->dx / kx;
    const float fy = p->h_face * p->dy / ky;
    const float fz = p->h_face * p->dz / kz;
    if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz)) return BM_ERR_RANGE;
    for (int s = 0; s < 4; s++) {
        if (p->arrh_a[s] < 0.0f || p->arrh_ea[s] < 0.0f || p->arrh_dh[s] < 0.0f) {
            return BM_ERR_RANGE;
        }
        float ea_r = p->arrh_ea[s] / BAT_R_CONST_F;
        float dT = p->arrh_dh[s] / cp;
        if (!isfinite(ea_r) || !isfinite(dT) || dT > 1.0e20f) return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_battery_bms_ekf_params_check(const bm_battery_bms_ekf_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->batch == 0u || p->batch > BM_BATTERY_EKF_MAX_BATCH ||
        p->n_steps == 0u || p->n_steps > BM_BATTERY_EKF_MAX_STEPS ||
        (p->n_ocv != 0u && (p->n_ocv < 2u || p->n_ocv > BM_BATTERY_EKF_MAX_OCV)) ||
        p->threads > BM_BATTERY_MAX_THREADS || p->flags != 0u) {
        return BM_ERR_ARG;
    }
    const float fs[5] = {p->dt, p->nis_thresh, p->r0_adapt_rate,
                         p->soh_adapt_rate, p->i_adapt_min};
    for (int i = 0; i < 5; i++) {
        if (!isfinite(fs[i])) return BM_ERR_NONFINITE;
    }
    if (p->dt <= 0.0f || p->nis_thresh < 0.0f || p->r0_adapt_rate < 0.0f ||
        p->soh_adapt_rate < 0.0f || p->i_adapt_min < 0.0f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 1: Batched Single-Particle Model with Electrolyte (SPMe)
// ===========================================================================

typedef struct spme_thom {
    float cp[BM_BATTERY_SPME_MAX_NR];
    float inv_d[BM_BATTERY_SPME_MAX_NR];
} spme_thom;

static int spme_prefactor_sphere(uint32_t nr, float theta, float lam,
                                 spme_thom *out)
{
    float prev_cp = 0.0f;
    for (uint32_t k = 0u; k < nr; k++) {
        float vk = (float)(3u * k * k + 3u * k + 1u);
        float a_lo = (k > 0u) ? (float)(3u * k * k) : 0.0f;
        float a_hi = (k + 1u < nr) ? (float)(3u * (k + 1u) * (k + 1u)) : 0.0f;
        float sub = -theta * lam * a_lo;
        float diag = vk + theta * lam * (a_lo + a_hi);
        float sup = -theta * lam * a_hi;
        float denom = diag - sub * prev_cp;
        if (!isfinite(denom) || denom <= 0.0f) return 0;
        float inv_d = 1.0f / denom;
        if (!isfinite(inv_d) || inv_d <= 0.0f) return 0;
        out->inv_d[k] = inv_d;
        prev_cp = sup * inv_d;
        out->cp[k] = prev_cp;
    }
    return 1;
}

static inline void spme_step_sphere(uint32_t nr, float theta, float lam,
                                    float surf_coeff, float j_s,
                                    const spme_thom *th, float *c, float *rhs)
{
    // Exact delta-form update: (V + theta*lam*L)*dc = -lam*L*c - surf_coeff*j_s.
    // Preserves constant states bit-for-bit at j_s == 0 and eliminates float32
    // rounding drift in total lithium mass conservation.
    for (uint32_t k = 0u; k < nr; k++) {
        float ck = c[k];
        float r = 0.0f;
        if (k + 1u < nr) {
            float a_hi = (float)(3u * (k + 1u) * (k + 1u));
            r += lam * a_hi * (c[k + 1u] - ck);
        }
        if (k > 0u) {
            float a_lo = (float)(3u * k * k);
            r -= lam * a_lo * (ck - c[k - 1u]);
        }
        if (k + 1u == nr) r -= surf_coeff * j_s;
        rhs[k] = r;
    }
    // Forward sweep on dc stored in rhs
    rhs[0] *= th->inv_d[0];
    for (uint32_t k = 1u; k < nr; k++) {
        float sub = -theta * lam * (float)(3u * k * k);
        rhs[k] = (rhs[k] - sub * rhs[k - 1u]) * th->inv_d[k];
    }
    // Backward substitution + accumulate c += dc
    c[nr - 1u] += rhs[nr - 1u];
    for (uint32_t k = nr - 1u; k > 0u; k--) {
        rhs[k - 1u] -= th->cp[k - 1u] * rhs[k];
        c[k - 1u] += rhs[k - 1u];
    }
}

static int cell_validate_cfg_segs(const float *cfg, float cs_n_max,
                                  float cs_p_max, float dt, uint32_t nr,
                                  uint32_t nen, uint32_t nes, uint32_t nep,
                                  float d_e, float kappa_e, float een,
                                  float ees, float eep, uint32_t *st_out)
{
    uint32_t fl = 0u;
    for (uint32_t i = 0u; i < BM_BATTERY_SPME_CFG_STRIDE; i++) {
        if (!isfinite(cfg[i])) fl |= BAT_ST_NONFINITE;
    }
    if ((fl & BAT_ST_NONFINITE) != 0u) {
        *st_out |= fl;
        return 0;
    }
    const float cs_n0 = cfg[0], cs_p0 = cfg[1], ce0 = cfg[2], temp = cfg[3];
    const float r_pn = cfg[4], r_pp = cfg[5], d_sn = cfg[6], d_sp = cfg[7];
    const float k_n = cfg[8], k_p = cfg[9], l_n = cfg[10], l_s = cfg[11];
    const float l_p = cfg[12], eps_sn = cfg[13], eps_sp = cfg[14];
    const float r_ct = cfg[15];
    if (cs_n0 <= 0.0f || cs_n0 >= cs_n_max || cs_p0 <= 0.0f ||
        cs_p0 >= cs_p_max || ce0 <= 0.0f || temp <= 0.0f || r_pn <= 0.0f ||
        r_pp <= 0.0f || d_sn <= 0.0f || d_sp <= 0.0f || k_n <= 0.0f ||
        k_p <= 0.0f || l_n <= 0.0f || l_s <= 0.0f || l_p <= 0.0f ||
        eps_sn <= 0.0f || eps_sn > 1.0f || eps_sp <= 0.0f || eps_sp > 1.0f ||
        r_ct < 0.0f) {
        *st_out |= BAT_ST_RANGE;
        return 0;
    }
    const float dr_n = r_pn / (float)nr;
    const float dr_p = r_pp / (float)nr;
    const float lam_n = (d_sn * dt) / (dr_n * dr_n);
    const float lam_p = (d_sp * dt) / (dr_p * dr_p);
    const float an = 3.0f * eps_sn / r_pn;
    const float ap = 3.0f * eps_sp / r_pp;
    const float jdn = an * BAT_F_CONST_F * l_n;
    const float jdp = ap * BAT_F_CONST_F * l_p;
    const float sc_n = 3.0f * (float)(nr * nr * nr) * dt / r_pn;
    const float sc_p = 3.0f * (float)(nr * nr * nr) * dt / r_pp;
    const float rt_f = (2.0f * BAT_R_CONST_F * temp) / BAT_F_CONST_F;
    const float dx_n = l_n / (float)nen;
    const float dx_s = l_s / (float)nes;
    const float dx_p = l_p / (float)nep;
    const float r_ohm = l_n / (3.0f * kappa_e * powf(een, 1.5f)) +
                        l_s / (kappa_e * powf(ees, 1.5f)) +
                        l_p / (3.0f * kappa_e * powf(eep, 1.5f));
    const float j0n_base = k_n * cs_n_max;
    const float j0p_base = k_p * cs_p_max;
    if (!isfinite(lam_n) || !isfinite(lam_p) || lam_n <= 0.0f || lam_p <= 0.0f ||
        lam_n > 1.0e20f || lam_p > 1.0e20f || !isfinite(jdn) || jdn <= 0.0f ||
        !isfinite(jdp) || jdp <= 0.0f || !isfinite(sc_n) || sc_n <= 0.0f ||
        !isfinite(sc_p) || sc_p <= 0.0f || !isfinite(rt_f) || rt_f <= 0.0f ||
        !isfinite(dx_n) || dx_n <= 0.0f || !isfinite(dx_s) || dx_s <= 0.0f ||
        !isfinite(dx_p) || dx_p <= 0.0f || !isfinite(r_ohm) ||
        !isfinite(d_e * dt / (dx_n * dx_n)) ||
        !isfinite(d_e * dt / (dx_s * dx_s)) ||
        !isfinite(d_e * dt / (dx_p * dx_p)) || !isfinite(j0n_base) ||
        j0n_base <= 0.0f || !isfinite(j0p_base) || j0p_base <= 0.0f) {
        *st_out |= BAT_ST_RANGE;
        return 0;
    }
    return 1;
}

typedef struct spme_work {
    const float *cell_cfg;
    const float *i_app_in;
    float *v_out;
    float *cs_n_out;
    float *cs_p_out;
    float *ce_out;
    float *summary_out;
    const bm_battery_spme_params *params;
    uint32_t b0, b1, parts;
    _Atomic uint32_t err_flags;
    double tot_part[BM_BATTERY_MAX_THREADS];
    double aux_part[BM_BATTERY_MAX_THREADS];
    double sc_part[BM_BATTERY_MAX_THREADS];
    double ss_part[BM_BATTERY_MAX_THREADS];
    double pk_part[BM_BATTERY_MAX_THREADS];
} spme_work;

static void spme_worker(void *ctx, uint32_t tid)
{
    spme_work *w = (spme_work *)ctx;
    const bm_battery_spme_params *p = w->params;
    const uint32_t nb = w->b1 - w->b0;
    const uint32_t c0 = w->b0 + (uint32_t)(((uint64_t)nb * tid) / w->parts);
    const uint32_t c1 = w->b0 + (uint32_t)(((uint64_t)nb * (tid + 1u)) / w->parts);
    if (c0 >= c1) return;

    const uint32_t nt = p->n_steps;
    const uint32_t nr = p->n_r == 0u ? 16u : p->n_r;
    const uint32_t ne = p->n_e == 0u ? 12u : p->n_e;
    const uint32_t nen = ne / 3u;
    const uint32_t nes = ne / 3u;
    const uint32_t nep = ne - nen - nes;
    const float dt = p->dt;
    const float theta = (p->flags & BM_BATTERY_SPME_FLAG_BACKWARD_EULER) ? 1.0f : 0.5f;
    const int shared_i = (p->flags & BM_BATTERY_SPME_FLAG_SHARED_CURRENT) != 0u;
    const float cs_nm = p->cs_n_max == 0.0f ? 30555.0f : p->cs_n_max;
    const float cs_pm = p->cs_p_max == 0.0f ? 51554.0f : p->cs_p_max;
    const float d_e = p->d_e == 0.0f ? 7.5e-10f : p->d_e;
    const float k_e = p->kappa_e == 0.0f ? 1.1f : p->kappa_e;
    const float tp = p->t_plus == 0.0f ? 0.363f : p->t_plus;
    const float een = p->eps_en == 0.0f ? 0.30f : p->eps_en;
    const float ees = p->eps_es == 0.0f ? 0.40f : p->eps_es;
    const float eep = p->eps_ep == 0.0f ? 0.30f : p->eps_ep;
    const float ke_n = k_e * powf(een, 1.5f);
    const float ke_s = k_e * powf(ees, 1.5f);
    const float ke_p = k_e * powf(eep, 1.5f);
    const float de_n = d_e * powf(een, 1.5f);
    const float de_s = d_e * powf(ees, 1.5f);
    const float de_p = d_e * powf(eep, 1.5f);
    const float inv_nr3 = 1.0f / (float)(nr * nr * nr);

    uint32_t loc_fl = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    // Validate shared current on every thread so no worker runs with NaN
    if (shared_i && !check_all_finite_neon(w->i_app_in, nt)) {
        loc_fl |= BAT_ST_NONFINITE;
    }

    float csn[BM_BATTERY_SPME_MAX_NR], csp[BM_BATTERY_SPME_MAX_NR];
    float rhs_r[BM_BATTERY_SPME_MAX_NR];
    float ce[BM_BATTERY_SPME_MAX_NE], ce_rhs[BM_BATTERY_SPME_MAX_NE];
    float ce_sub[BM_BATTERY_SPME_MAX_NE], ce_cp[BM_BATTERY_SPME_MAX_NE];
    float ce_invd[BM_BATTERY_SPME_MAX_NE], ce_cap[BM_BATTERY_SPME_MAX_NE];
    float ce_fl[BM_BATTERY_SPME_MAX_NE];

    for (uint32_t b = c0; b < c1; b++) {
        // 4-wide NEON vectorized fast path across 4 independent SPMe cells
        if (b + 4u <= c1 && (loc_fl & (BAT_ST_NONFINITE | BAT_ST_RANGE)) == 0u) {
            int ok4 = 1;
            spme_thom th_n4[4], th_p4[4];
            float ce_sub4[BM_BATTERY_SPME_MAX_NE][4];
            float ce_cp4[BM_BATTERY_SPME_MAX_NE][4];
            float ce_id4[BM_BATTERY_SPME_MAX_NE][4];
            float ce_cap4[BM_BATTERY_SPME_MAX_NE][4];
            float ce_fl4[BM_BATTERY_SPME_MAX_NE][4];
            float lam_n_a[4], lam_p_a[4], jdn_a[4], jdp_a[4], sc_n_a[4], sc_p_a[4];
            float rt2_a[4], cpref_a[4], rohm_a[4], j0np_a[4], j0pp_a[4];
            float csn0_a[4], csp0_a[4], ce0_a[4];
            for (uint32_t ln = 0u; ln < 4u; ln++) {
                const float *cf =
                    w->cell_cfg + (size_t)(b + ln) * BM_BATTERY_SPME_CFG_STRIDE;
                const float *ip = shared_i ? w->i_app_in
                                           : (w->i_app_in + (size_t)(b + ln) * nt);
                if (!shared_i && !check_all_finite_neon(ip, nt)) {
                    loc_fl |= BAT_ST_NONFINITE;
                    ok4 = 0;
                    continue;
                }
                uint32_t cfl = 0u;
                if (!cell_validate_cfg_segs(cf, cs_nm, cs_pm, dt, nr, nen, nes,
                                            nep, d_e, k_e, een, ees, eep, &cfl)) {
                    loc_fl |= cfl;
                    ok4 = 0;
                    continue;
                }
                csn0_a[ln] = cf[0]; csp0_a[ln] = cf[1]; ce0_a[ln] = cf[2];
                float r_pn = cf[4], r_pp = cf[5], d_sn = cf[6], d_sp = cf[7];
                float k_n = cf[8], k_p = cf[9], l_n = cf[10], l_s = cf[11];
                float l_p = cf[12], eps_sn = cf[13], eps_sp = cf[14];
                float dr_n = r_pn / (float)nr, dr_p = r_pp / (float)nr;
                lam_n_a[ln] = (d_sn * dt) / (dr_n * dr_n);
                lam_p_a[ln] = (d_sp * dt) / (dr_p * dr_p);
                jdn_a[ln] = (3.0f * eps_sn / r_pn) * BAT_F_CONST_F * l_n;
                jdp_a[ln] = (3.0f * eps_sp / r_pp) * BAT_F_CONST_F * l_p;
                sc_n_a[ln] = 3.0f * (float)(nr * nr * nr) * dt / r_pn;
                sc_p_a[ln] = 3.0f * (float)(nr * nr * nr) * dt / r_pp;
                rt2_a[ln] = (2.0f * BAT_R_CONST_F * cf[3]) / BAT_F_CONST_F;
                cpref_a[ln] = rt2_a[ln] * (1.0f - tp);
                rohm_a[ln] = l_n / (3.0f * ke_n) + l_s / ke_s +
                             l_p / (3.0f * ke_p) + cf[15];
                j0np_a[ln] = k_n * cs_nm;
                j0pp_a[ln] = k_p * cs_pm;
                if (!spme_prefactor_sphere(nr, theta, lam_n_a[ln], &th_n4[ln]) ||
                    !spme_prefactor_sphere(nr, theta, lam_p_a[ln], &th_p4[ln])) {
                    loc_fl |= BAT_ST_RANGE;
                    ok4 = 0;
                    continue;
                }
                float dx_n = l_n / (float)nen, dx_s = l_s / (float)nes;
                float dx_p = l_p / (float)nep;
                for (uint32_t i = 0u; i < ne; i++) {
                    float eps_i = (i < nen) ? een : (i < nen + nes ? ees : eep);
                    float dx_i = (i < nen) ? dx_n : (i < nen + nes ? dx_s : dx_p);
                    ce_cap4[i][ln] = eps_i * dx_i / dt;
                }
                for (uint32_t i = 0u; i + 1u < ne; i++) {
                    float d0 = (i < nen) ? de_n : (i < nen + nes ? de_s : de_p);
                    float d1 = (i + 1u < nen) ? de_n : (i + 1u < nen + nes ? de_s : de_p);
                    float dx0 = (i < nen) ? dx_n : (i < nen + nes ? dx_s : dx_p);
                    float dx1 = (i + 1u < nen) ? dx_n : (i + 1u < nen + nes ? dx_s : dx_p);
                    ce_fl4[i][ln] = 1.0f / (0.5f * (dx0 / d0 + dx1 / d1));
                }
                ce_fl4[ne - 1u][ln] = 0.0f;
                float prev = 0.0f;
                for (uint32_t i = 0u; i < ne; i++) {
                    float flo = (i > 0u) ? ce_fl4[i - 1u][ln] : 0.0f;
                    float fhi = ce_fl4[i][ln];
                    float sub = -theta * flo;
                    float diag = ce_cap4[i][ln] + theta * (flo + fhi);
                    float sup = -theta * fhi;
                    float den = diag - sub * prev;
                    if (!isfinite(den) || den <= 0.0f) {
                        loc_fl |= BAT_ST_RANGE;
                        ok4 = 0;
                        break;
                    }
                    ce_sub4[i][ln] = sub;
                    ce_id4[i][ln] = 1.0f / den;
                    prev = sup * ce_id4[i][ln];
                    ce_cp4[i][ln] = prev;
                }
            }
            if (ok4) {
                float32x4_t v_csn[BM_BATTERY_SPME_MAX_NR], v_csp[BM_BATTERY_SPME_MAX_NR];
                float32x4_t v_rhs[BM_BATTERY_SPME_MAX_NR];
                float32x4_t v_thn_cp[BM_BATTERY_SPME_MAX_NR], v_thn_id[BM_BATTERY_SPME_MAX_NR];
                float32x4_t v_thp_cp[BM_BATTERY_SPME_MAX_NR], v_thp_id[BM_BATTERY_SPME_MAX_NR];
                float32x4_t v_ce[BM_BATTERY_SPME_MAX_NE], v_cer[BM_BATTERY_SPME_MAX_NE];
                float32x4_t v_cesub[BM_BATTERY_SPME_MAX_NE], v_cecp[BM_BATTERY_SPME_MAX_NE];
                float32x4_t v_ceid[BM_BATTERY_SPME_MAX_NE], v_cecap[BM_BATTERY_SPME_MAX_NE];
                float32x4_t v_cefl[BM_BATTERY_SPME_MAX_NE];
                float32x4_t csn0_v = vld1q_f32(csn0_a), csp0_v = vld1q_f32(csp0_a);
                float32x4_t ce0_v = vld1q_f32(ce0_a);
                for (uint32_t k = 0u; k < nr; k++) {
                    v_csn[k] = csn0_v;
                    v_csp[k] = csp0_v;
                    float tn_cp[4] = {th_n4[0].cp[k], th_n4[1].cp[k], th_n4[2].cp[k], th_n4[3].cp[k]};
                    float tn_id[4] = {th_n4[0].inv_d[k], th_n4[1].inv_d[k], th_n4[2].inv_d[k], th_n4[3].inv_d[k]};
                    float tp_cp[4] = {th_p4[0].cp[k], th_p4[1].cp[k], th_p4[2].cp[k], th_p4[3].cp[k]};
                    float tp_id[4] = {th_p4[0].inv_d[k], th_p4[1].inv_d[k], th_p4[2].inv_d[k], th_p4[3].inv_d[k]};
                    v_thn_cp[k] = vld1q_f32(tn_cp);
                    v_thn_id[k] = vld1q_f32(tn_id);
                    v_thp_cp[k] = vld1q_f32(tp_cp);
                    v_thp_id[k] = vld1q_f32(tp_id);
                }
                for (uint32_t i = 0u; i < ne; i++) {
                    v_ce[i] = ce0_v;
                    v_cesub[i] = vld1q_f32(ce_sub4[i]);
                    v_cecp[i] = vld1q_f32(ce_cp4[i]);
                    v_ceid[i] = vld1q_f32(ce_id4[i]);
                    v_cecap[i] = vld1q_f32(ce_cap4[i]);
                    v_cefl[i] = vld1q_f32(ce_fl4[i]);
                }
                float32x4_t v_lamn = vld1q_f32(lam_n_a), v_lamp = vld1q_f32(lam_p_a);
                float32x4_t v_jdn = vld1q_f32(jdn_a), v_jdp = vld1q_f32(jdp_a);
                float32x4_t v_scn = vld1q_f32(sc_n_a), v_scp = vld1q_f32(sc_p_a);
                float32x4_t v_rt2 = vld1q_f32(rt2_a), v_cpref = vld1q_f32(cpref_a);
                float32x4_t v_rohm = vld1q_f32(rohm_a);
                float32x4_t v_j0np = vld1q_f32(j0np_a), v_j0pp = vld1q_f32(j0pp_a);
                float32x4_t v_th_n = vmulq_f32(vdupq_n_f32(-theta), v_lamn);
                float32x4_t v_th_p = vmulq_f32(vdupq_n_f32(-theta), v_lamp);
                float32x4_t v_src_n = vdupq_n_f32((1.0f - tp) / (BAT_F_CONST_F * (float)nen));
                float32x4_t v_src_p = vdupq_n_f32(-(1.0f - tp) / (BAT_F_CONST_F * (float)nep));
                float32x4_t v_csnm = vdupq_n_f32(cs_nm), v_cspm = vdupq_n_f32(cs_pm);
                float32x4_t v_one = vdupq_n_f32(1.0f), v_two = vdupq_n_f32(2.0f);
                float32x4_t v_lo = vdupq_n_f32(1.0e-4f), v_hi = vdupq_n_f32(0.9999f);
                float32x4_t v_inv_nen = vdupq_n_f32(1.0f / (float)nen);
                float32x4_t v_inv_nep = vdupq_n_f32(1.0f / (float)nep);
                float32x4_t v_last = vdupq_n_f32(0.0f);
                float32x4_t v_etan = vdupq_n_f32(0.0f), v_etap = vdupq_n_f32(0.0f);
                const float *ip0 = shared_i ? w->i_app_in : (w->i_app_in + (size_t)(b + 0u) * nt);
                const float *ip1 = shared_i ? w->i_app_in : (w->i_app_in + (size_t)(b + 1u) * nt);
                const float *ip2 = shared_i ? w->i_app_in : (w->i_app_in + (size_t)(b + 2u) * nt);
                const float *ip3 = shared_i ? w->i_app_in : (w->i_app_in + (size_t)(b + 3u) * nt);
                float *vr0 = w->v_out + (size_t)(b + 0u) * nt;
                float *vr1 = w->v_out + (size_t)(b + 1u) * nt;
                float *vr2 = w->v_out + (size_t)(b + 2u) * nt;
                float *vr3 = w->v_out + (size_t)(b + 3u) * nt;
                int v_ok = 1;

                for (uint32_t t = 0u; t < nt; t++) {
                    float ia[4] = {ip0[t], ip1[t], ip2[t], ip3[t]};
                    float32x4_t v_i = vld1q_f32(ia);
                    float32x4_t v_jn = vdivq_f32(v_i, v_jdn);
                    float32x4_t v_jp = vdivq_f32(vnegq_f32(v_i), v_jdp);

                    // Anode radial Thomas (exact delta-form)
                    for (uint32_t k = 0u; k < nr; k++) {
                        float32x4_t ck = v_csn[k];
                        float32x4_t r = vdupq_n_f32(0.0f);
                        if (k + 1u < nr) {
                            float32x4_t ah = vdupq_n_f32((float)(3u * (k + 1u) * (k + 1u)));
                            r = vfmaq_f32(r, vmulq_f32(v_lamn, ah), vsubq_f32(v_csn[k + 1u], ck));
                        }
                        if (k > 0u) {
                            float32x4_t al = vdupq_n_f32((float)(3u * k * k));
                            r = vfmsq_f32(r, vmulq_f32(v_lamn, al), vsubq_f32(ck, v_csn[k - 1u]));
                        }
                        if (k + 1u == nr) r = vfmsq_f32(r, v_scn, v_jn);
                        v_rhs[k] = r;
                    }
                    v_rhs[0] = vmulq_f32(v_rhs[0], v_thn_id[0]);
                    for (uint32_t k = 1u; k < nr; k++) {
                        float32x4_t sub = vmulq_f32(v_th_n, vdupq_n_f32((float)(3u * k * k)));
                        v_rhs[k] = vmulq_f32(vfmsq_f32(v_rhs[k], sub, v_rhs[k - 1u]), v_thn_id[k]);
                    }
                    v_csn[nr - 1u] = vaddq_f32(v_csn[nr - 1u], v_rhs[nr - 1u]);
                    for (uint32_t k = nr - 1u; k > 0u; k--) {
                        v_rhs[k - 1u] = vfmsq_f32(v_rhs[k - 1u], v_thn_cp[k - 1u], v_rhs[k]);
                        v_csn[k - 1u] = vaddq_f32(v_csn[k - 1u], v_rhs[k - 1u]);
                    }

                    // Cathode radial Thomas (exact delta-form)
                    for (uint32_t k = 0u; k < nr; k++) {
                        float32x4_t ck = v_csp[k];
                        float32x4_t r = vdupq_n_f32(0.0f);
                        if (k + 1u < nr) {
                            float32x4_t ah = vdupq_n_f32((float)(3u * (k + 1u) * (k + 1u)));
                            r = vfmaq_f32(r, vmulq_f32(v_lamp, ah), vsubq_f32(v_csp[k + 1u], ck));
                        }
                        if (k > 0u) {
                            float32x4_t al = vdupq_n_f32((float)(3u * k * k));
                            r = vfmsq_f32(r, vmulq_f32(v_lamp, al), vsubq_f32(ck, v_csp[k - 1u]));
                        }
                        if (k + 1u == nr) r = vfmsq_f32(r, v_scp, v_jp);
                        v_rhs[k] = r;
                    }
                    v_rhs[0] = vmulq_f32(v_rhs[0], v_thp_id[0]);
                    for (uint32_t k = 1u; k < nr; k++) {
                        float32x4_t sub = vmulq_f32(v_th_p, vdupq_n_f32((float)(3u * k * k)));
                        v_rhs[k] = vmulq_f32(vfmsq_f32(v_rhs[k], sub, v_rhs[k - 1u]), v_thp_id[k]);
                    }
                    v_csp[nr - 1u] = vaddq_f32(v_csp[nr - 1u], v_rhs[nr - 1u]);
                    for (uint32_t k = nr - 1u; k > 0u; k--) {
                        v_rhs[k - 1u] = vfmsq_f32(v_rhs[k - 1u], v_thp_cp[k - 1u], v_rhs[k]);
                        v_csp[k - 1u] = vaddq_f32(v_csp[k - 1u], v_rhs[k - 1u]);
                    }

                    // 1D Electrolyte Thomas (exact delta-form salt conservation)
                    (void)v_cecap;
                    for (uint32_t i = 0u; i < ne; i++) {
                        float32x4_t r = vdupq_n_f32(0.0f);
                        if (i + 1u < ne) {
                            r = vfmaq_f32(r, v_cefl[i], vsubq_f32(v_ce[i + 1u], v_ce[i]));
                        }
                        if (i > 0u) {
                            r = vfmsq_f32(r, v_cefl[i - 1u], vsubq_f32(v_ce[i], v_ce[i - 1u]));
                        }
                        if (i < nen) r = vfmaq_f32(r, v_i, v_src_n);
                        else if (i >= nen + nes) r = vfmaq_f32(r, v_i, v_src_p);
                        v_cer[i] = r;
                    }
                    v_cer[0] = vmulq_f32(v_cer[0], v_ceid[0]);
                    for (uint32_t i = 1u; i < ne; i++) {
                        v_cer[i] = vmulq_f32(vfmsq_f32(v_cer[i], v_cesub[i], v_cer[i - 1u]), v_ceid[i]);
                    }
                    v_ce[ne - 1u] = vaddq_f32(v_ce[ne - 1u], v_cer[ne - 1u]);
                    for (uint32_t i = ne - 1u; i > 0u; i--) {
                        v_cer[i - 1u] = vfmsq_f32(v_cer[i - 1u], v_cecp[i - 1u], v_cer[i]);
                        v_ce[i - 1u] = vaddq_f32(v_ce[i - 1u], v_cer[i - 1u]);
                    }

                    float32x4_t cen = vdupq_n_f32(0.0f), cep = vdupq_n_f32(0.0f);
                    for (uint32_t i = 0u; i < nen; i++) cen = vaddq_f32(cen, v_ce[i]);
                    for (uint32_t i = nen + nes; i < ne; i++) cep = vaddq_f32(cep, v_ce[i]);
                    cen = vmulq_f32(cen, v_inv_nen);
                    cep = vmulq_f32(cep, v_inv_nep);
                    if (!neon_vec4_all_finite(cen) || !neon_vec4_all_finite(cep) ||
                        !neon_vec4_all_finite(v_csn[nr - 1u]) ||
                        !neon_vec4_all_finite(v_csp[nr - 1u])) {
                        loc_fl |= BAT_ST_NONFINITE;
                        v_ok = 0;
                        break;
                    }
                    cen = vmaxq_f32(cen, v_one);
                    cep = vmaxq_f32(cep, v_one);
                    float32x4_t xsc = vminq_f32(vmaxq_f32(vdivq_f32(v_csn[nr - 1u], v_csnm), v_lo), v_hi);
                    float32x4_t ysc = vminq_f32(vmaxq_f32(vdivq_f32(v_csp[nr - 1u], v_cspm), v_lo), v_hi);
                    float32x4_t un, up;
                    ocv_anode_eval_neon4(xsc, &un);
                    ocv_cathode_eval_neon4(ysc, &up);
                    float32x4_t j0n = vmulq_f32(vmulq_f32(v_j0np, vsqrtq_f32(cen)),
                                                vsqrtq_f32(vmulq_f32(xsc, vsubq_f32(v_one, xsc))));
                    float32x4_t j0p = vmulq_f32(vmulq_f32(v_j0pp, vsqrtq_f32(cep)),
                                                vsqrtq_f32(vmulq_f32(ysc, vsubq_f32(v_one, ysc))));
                    v_etan = vmulq_f32(v_rt2, neon_asinhf4(vdivq_f32(v_jn, vmulq_f32(v_two, j0n))));
                    v_etap = vmulq_f32(v_rt2, neon_asinhf4(vdivq_f32(v_jp, vmulq_f32(v_two, j0p))));
                    float32x4_t dphic = vmulq_f32(v_cpref, neon_logf4_pos(vdivq_f32(cep, cen)));
                    float32x4_t vv = vaddq_f32(vsubq_f32(up, un), vsubq_f32(v_etap, v_etan));
                    vv = vfmsq_f32(vaddq_f32(vv, dphic), v_i, v_rohm);
                    if (!neon_vec4_all_finite(vv)) {
                        loc_fl |= BAT_ST_NONFINITE;
                        v_ok = 0;
                        break;
                    }
                    float va[4];
                    vst1q_f32(va, vv);
                    vr0[t] = va[0]; vr1[t] = va[1]; vr2[t] = va[2]; vr3[t] = va[3];
                    for (int ln = 0; ln < 4; ln++) {
                        ssq_add_d(&sc, &ss, (double)va[ln]);
                        double av = fabs((double)va[ln]);
                        if (av > pk) pk = av;
                    }
                    v_last = vv;
                }
                if (v_ok) {
                    float vla[4], ena[4], epa[4];
                    vst1q_f32(vla, v_last);
                    vst1q_f32(ena, v_etan);
                    vst1q_f32(epa, v_etap);
                    for (uint32_t ln = 0u; ln < 4u; ln++) {
                        double wn = 0.0, wp = 0.0;
                        for (uint32_t k = 0u; k < nr; k++) {
                            float cn_a[4], cp_a[4];
                            vst1q_f32(cn_a, v_csn[k]);
                            vst1q_f32(cp_a, v_csp[k]);
                            double vk = (double)(3u * k * k + 3u * k + 1u);
                            wn += vk * (double)cn_a[ln];
                            wp += vk * (double)cp_a[ln];
                            if (w->cs_n_out) w->cs_n_out[(size_t)(b + ln) * nr + k] = cn_a[ln];
                            if (w->cs_p_out) w->cs_p_out[(size_t)(b + ln) * nr + k] = cp_a[ln];
                        }
                        float ce_tot = 0.0f;
                        for (uint32_t i = 0u; i < ne; i++) {
                            float cea[4];
                            vst1q_f32(cea, v_ce[i]);
                            ce_tot += cea[ln];
                            if (w->ce_out) w->ce_out[(size_t)(b + ln) * ne + i] = cea[ln];
                        }
                        float csn_s[4], csp_s[4];
                        vst1q_f32(csn_s, v_csn[nr - 1u]);
                        vst1q_f32(csp_s, v_csp[nr - 1u]);
                        float x_avg = (float)(wn * (double)inv_nr3 / (double)cs_nm);
                        float y_avg = (float)(wp * (double)inv_nr3 / (double)cs_pm);
                        if (w->summary_out != NULL) {
                            float *sr = w->summary_out +
                                        (size_t)(b + ln) * BM_BATTERY_SPME_SUM_STRIDE;
                            sr[0] = vla[ln];
                            sr[1] = csn_s[ln] / cs_nm;
                            sr[2] = csp_s[ln] / cs_pm;
                            sr[3] = x_avg;
                            sr[4] = y_avg;
                            sr[5] = ena[ln];
                            sr[6] = epa[ln];
                            sr[7] = ce_tot / (float)ne;
                        }
                        tot += (double)vla[ln];
                        aux += (double)x_avg;
                    }
                }
                b += 3u;
                continue;
            }
            b += 3u;
            continue;
        }
        const float *cfg = w->cell_cfg + (size_t)b * BM_BATTERY_SPME_CFG_STRIDE;
        const float *i_ptr = shared_i ? w->i_app_in : (w->i_app_in + (size_t)b * nt);
        if (!shared_i && !check_all_finite_neon(i_ptr, nt)) {
            loc_fl |= BAT_ST_NONFINITE;
        }
        uint32_t cfl = 0u;
        int ok = cell_validate_cfg_segs(cfg, cs_nm, cs_pm, dt, nr, nen, nes,
                                        nep, d_e, k_e, een, ees, eep, &cfl);
        loc_fl |= cfl;
        if (!ok || (loc_fl & (BAT_ST_NONFINITE | BAT_ST_RANGE)) != 0u) continue;

        const float cs_n0 = cfg[0], cs_p0 = cfg[1], ce0 = cfg[2], temp = cfg[3];
        const float r_pn = cfg[4], r_pp = cfg[5], d_sn = cfg[6], d_sp = cfg[7];
        const float k_n = cfg[8], k_p = cfg[9], l_n = cfg[10], l_s = cfg[11];
        const float l_p = cfg[12], eps_sn = cfg[13], eps_sp = cfg[14];
        const float r_contact = cfg[15];

        const float dr_n = r_pn / (float)nr;
        const float dr_p = r_pp / (float)nr;
        const float lam_n = (d_sn * dt) / (dr_n * dr_n);
        const float lam_p = (d_sp * dt) / (dr_p * dr_p);
        const float an = 3.0f * eps_sn / r_pn;
        const float ap = 3.0f * eps_sp / r_pp;
        const float jdn = an * BAT_F_CONST_F * l_n;
        const float jdp = ap * BAT_F_CONST_F * l_p;
        const float sc_n = 3.0f * (float)(nr * nr * nr) * dt / r_pn;
        const float sc_p = 3.0f * (float)(nr * nr * nr) * dt / r_pp;
        const float rt_f2 = (2.0f * BAT_R_CONST_F * temp) / BAT_F_CONST_F;
        const float conc_pref = rt_f2 * (1.0f - tp);
        const float r_e_ohm =
            l_n / (3.0f * ke_n) + l_s / ke_s + l_p / (3.0f * ke_p);

        spme_thom th_n, th_p;
        if (!spme_prefactor_sphere(nr, theta, lam_n, &th_n) ||
            !spme_prefactor_sphere(nr, theta, lam_p, &th_p)) {
            loc_fl |= BAT_ST_RANGE;
            continue;
        }

        // Prefactor 1D electrolyte conservative FVM Thomas system
        const float dx_n = l_n / (float)nen;
        const float dx_s = l_s / (float)nes;
        const float dx_p = l_p / (float)nep;
        for (uint32_t i = 0u; i < ne; i++) {
            float eps_i = (i < nen) ? een : (i < nen + nes ? ees : eep);
            float dx_i = (i < nen) ? dx_n : (i < nen + nes ? dx_s : dx_p);
            ce_cap[i] = eps_i * dx_i / dt;
            ce[i] = ce0;
        }
        for (uint32_t i = 0u; i + 1u < ne; i++) {
            float d0 = (i < nen) ? de_n : (i < nen + nes ? de_s : de_p);
            float d1 = (i + 1u < nen) ? de_n : (i + 1u < nen + nes ? de_s : de_p);
            float dx0 = (i < nen) ? dx_n : (i < nen + nes ? dx_s : dx_p);
            float dx1 = (i + 1u < nen) ? dx_n : (i + 1u < nen + nes ? dx_s : dx_p);
            // Exact harmonic face conductance: 2 / (dx0/d0 + dx1/d1)
            float res_f = 0.5f * (dx0 / d0 + dx1 / d1);
            ce_fl[i] = 1.0f / res_f;
        }
        ce_fl[ne - 1u] = 0.0f;
        {
            float prev = 0.0f;
            int eok = 1;
            for (uint32_t i = 0u; i < ne; i++) {
                float fl_lo = (i > 0u) ? ce_fl[i - 1u] : 0.0f;
                float fl_hi = ce_fl[i];
                float sub = -theta * fl_lo;
                float diag = ce_cap[i] + theta * (fl_lo + fl_hi);
                float sup = -theta * fl_hi;
                float den = diag - sub * prev;
                if (!isfinite(den) || den <= 0.0f) {
                    eok = 0;
                    break;
                }
                ce_sub[i] = sub;
                ce_invd[i] = 1.0f / den;
                prev = sup * ce_invd[i];
                ce_cp[i] = prev;
            }
            if (!eok) {
                loc_fl |= BAT_ST_RANGE;
                continue;
            }
        }

        for (uint32_t k = 0u; k < nr; k++) {
            csn[k] = cs_n0;
            csp[k] = cs_p0;
        }

        float *v_row = w->v_out + (size_t)b * nt;
        float v_last = 0.0f, eta_n_last = 0.0f, eta_p_last = 0.0f;
        const float src_n_fac = (1.0f - tp) / (BAT_F_CONST_F * (float)nen);
        const float src_p_fac = -(1.0f - tp) / (BAT_F_CONST_F * (float)nep);
        const float j0n_pref = k_n * cs_nm;
        const float j0p_pref = k_p * cs_pm;

        for (uint32_t t = 0u; t < nt; t++) {
            const float i_app = i_ptr[t];
            const float j_n = i_app / jdn;
            const float j_p = -i_app / jdp;

            spme_step_sphere(nr, theta, lam_n, sc_n, j_n, &th_n, csn, rhs_r);
            spme_step_sphere(nr, theta, lam_p, sc_p, j_p, &th_p, csp, rhs_r);

            // 1D Electrolyte FVM step (exact delta-form salt conservation)
            for (uint32_t i = 0u; i < ne; i++) {
                float r = 0.0f;
                if (i + 1u < ne) r += ce_fl[i] * (ce[i + 1u] - ce[i]);
                if (i > 0u) r -= ce_fl[i - 1u] * (ce[i] - ce[i - 1u]);
                if (i < nen) r += i_app * src_n_fac;
                else if (i >= nen + nes) r += i_app * src_p_fac;
                ce_rhs[i] = r;
            }
            ce_rhs[0] *= ce_invd[0];
            for (uint32_t i = 1u; i < ne; i++) {
                ce_rhs[i] = (ce_rhs[i] - ce_sub[i] * ce_rhs[i - 1u]) * ce_invd[i];
            }
            ce[ne - 1u] += ce_rhs[ne - 1u];
            for (uint32_t i = ne - 1u; i > 0u; i--) {
                ce_rhs[i - 1u] -= ce_cp[i - 1u] * ce_rhs[i];
                ce[i - 1u] += ce_rhs[i - 1u];
            }

            float ce_n_avg = 0.0f, ce_p_avg = 0.0f;
            for (uint32_t i = 0u; i < nen; i++) ce_n_avg += ce[i];
            for (uint32_t i = nen + nes; i < ne; i++) ce_p_avg += ce[i];
            ce_n_avg /= (float)nen;
            ce_p_avg /= (float)nep;
            if (!isfinite(ce_n_avg) || !isfinite(ce_p_avg) ||
                !isfinite(csn[nr - 1u]) || !isfinite(csp[nr - 1u])) {
                loc_fl |= BAT_ST_NONFINITE;
                break;
            }
            float ce_n_pos = ce_n_avg > 1.0f ? ce_n_avg : 1.0f;
            float ce_p_pos = ce_p_avg > 1.0f ? ce_p_avg : 1.0f;

            float xs = csn[nr - 1u] / cs_nm;
            float ys = csp[nr - 1u] / cs_pm;
            float xsc = xs < 1.0e-4f ? 1.0e-4f : (xs > 0.9999f ? 0.9999f : xs);
            float ysc = ys < 1.0e-4f ? 1.0e-4f : (ys > 0.9999f ? 0.9999f : ys);

            float u_n = 0.0f, u_p = 0.0f;
            ocv_anode_eval(xsc, &u_n, NULL);
            ocv_cathode_eval(ysc, &u_p, NULL);

            float j0_n = j0n_pref * sqrtf(ce_n_pos) * sqrtf(xsc * (1.0f - xsc));
            float j0_p = j0p_pref * sqrtf(ce_p_pos) * sqrtf(ysc * (1.0f - ysc));
            float eta_n = (j_n == 0.0f) ? 0.0f : (rt_f2 * asinhf(j_n / (2.0f * j0_n)));
            float eta_p = (j_p == 0.0f) ? 0.0f : (rt_f2 * asinhf(j_p / (2.0f * j0_p)));
            float dphi_c = conc_pref * logf(ce_p_pos / ce_n_pos);
            float v = (u_p - u_n) + (eta_p - eta_n) + dphi_c -
                      i_app * (r_e_ohm + r_contact);
            if (!isfinite(v)) {
                loc_fl |= BAT_ST_NONFINITE;
                break;
            }
            v_row[t] = v;
            v_last = v;
            eta_n_last = eta_n;
            eta_p_last = eta_p;
            ssq_add_d(&sc, &ss, (double)v);
            double av = fabs((double)v);
            if (av > pk) pk = av;
        }
        if ((loc_fl & BAT_ST_NONFINITE) != 0u) continue;

        double wn = 0.0, wp = 0.0;
        for (uint32_t k = 0u; k < nr; k++) {
            double vk = (double)(3u * k * k + 3u * k + 1u);
            wn += vk * (double)csn[k];
            wp += vk * (double)csp[k];
        }
        float x_avg = (float)(wn * (double)inv_nr3 / (double)cs_nm);
        float y_avg = (float)(wp * (double)inv_nr3 / (double)cs_pm);
        float ce_tot = 0.0f;
        for (uint32_t i = 0u; i < ne; i++) ce_tot += ce[i];
        float ce_avg = ce_tot / (float)ne;

        if (w->cs_n_out != NULL) {
            memcpy(w->cs_n_out + (size_t)b * nr, csn, (size_t)nr * sizeof(float));
        }
        if (w->cs_p_out != NULL) {
            memcpy(w->cs_p_out + (size_t)b * nr, csp, (size_t)nr * sizeof(float));
        }
        if (w->ce_out != NULL) {
            memcpy(w->ce_out + (size_t)b * ne, ce, (size_t)ne * sizeof(float));
        }
        if (w->summary_out != NULL) {
            float *sr = w->summary_out + (size_t)b * BM_BATTERY_SPME_SUM_STRIDE;
            sr[0] = v_last;
            sr[1] = csn[nr - 1u] / cs_nm;
            sr[2] = csp[nr - 1u] / cs_pm;
            sr[3] = x_avg;
            sr[4] = y_avg;
            sr[5] = eta_n_last;
            sr[6] = eta_p_last;
            sr[7] = ce_avg;
        }
        tot += (double)v_last;
        aux += (double)x_avg;
    }

    if (loc_fl != 0u) {
        atomic_fetch_or_explicit(&w->err_flags, loc_fl, memory_order_relaxed);
    }
    w->tot_part[tid] = tot;
    w->aux_part[tid] = aux;
    w->sc_part[tid] = sc;
    w->ss_part[tid] = ss;
    w->pk_part[tid] = pk;
}

BAT_HIDDEN bm_status bm_battery_cpu_spme_range(
    const float *cell_cfg, const float *i_app_in, float *v_out, float *cs_n_out,
    float *cs_p_out, float *ce_out, float *summary_out,
    const bm_battery_spme_params *params, uint32_t b0, uint32_t b1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    if (b0 >= b1) {
        if (tot_out) *tot_out = 0.0;
        if (aux_out) *aux_out = 0.0;
        if (sc_out) *sc_out = 0.0;
        if (ss_out) *ss_out = 0.0;
        if (pk_out) *pk_out = 0.0;
        return BM_OK;
    }
    uint32_t nb = b1 - b0;
    uint32_t parts = resolve_threads(params->threads, nb, 2u);
    spme_work w;
    memset(&w, 0, sizeof w);
    w.cell_cfg = cell_cfg;
    w.i_app_in = i_app_in;
    w.v_out = v_out;
    w.cs_n_out = cs_n_out;
    w.cs_p_out = cs_p_out;
    w.ce_out = ce_out;
    w.summary_out = summary_out;
    w.params = params;
    w.b0 = b0;
    w.b1 = b1;
    w.parts = parts;
    atomic_init(&w.err_flags, 0u);
    if (parts == 1u) {
        spme_worker(&w, 0u);
    } else {
        bm_sme_pool_run(spme_worker, &w, parts);
    }
    bm_status st =
        flags_to_status(atomic_load_explicit(&w.err_flags, memory_order_relaxed));
    if (st != BM_OK) return st;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t t = 0u; t < parts; t++) {
        tot += w.tot_part[t];
        aux += w.aux_part[t];
        ssq_merge_d(&sc, &ss, w.sc_part[t], w.ss_part[t]);
        if (w.pk_part[t] > pk) pk = w.pk_part[t];
    }
    if (tot_out) *tot_out = tot;
    if (aux_out) *aux_out = aux;
    if (sc_out) *sc_out = sc;
    if (ss_out) *ss_out = ss;
    if (pk_out) *pk_out = pk;
    return BM_OK;
}

bm_status bm_cpu_battery_spme_f32(const float *cell_cfg, const float *i_app_in,
                                  float *v_out, float *cs_n_out,
                                  float *cs_p_out, float *ce_out,
                                  float *summary_out,
                                  const bm_battery_spme_params *params,
                                  bm_battery_info *info)
{
    bm_status st = bm_battery_spme_params_check(params);
    if (st != BM_OK) return st;
    if (cell_cfg == NULL || i_app_in == NULL || v_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint64_t B = params->batch, Nt = params->n_steps;
    const uint64_t Nr = params->n_r == 0u ? 16u : params->n_r;
    const uint64_t Ne = params->n_e == 0u ? 12u : params->n_e;
    const int shared_i = (params->flags & BM_BATTERY_SPME_FLAG_SHARED_CURRENT) != 0u;
    const size_t sz_cfg = (size_t)(B * BM_BATTERY_SPME_CFG_STRIDE * 4ull);
    const size_t sz_i = (size_t)((shared_i ? Nt : B * Nt) * 4ull);
    const size_t sz_v = (size_t)(B * Nt * 4ull);
    const size_t sz_r = (size_t)(B * Nr * 4ull);
    const size_t sz_e = (size_t)(B * Ne * 4ull);
    const size_t sz_s = (size_t)(B * BM_BATTERY_SPME_SUM_STRIDE * 4ull);

    bat_ptr_range ins[2] = {{cell_cfg, sz_cfg}, {i_app_in, sz_i}};
    bat_ptr_range outs[5] = {
        {v_out, sz_v},
        {cs_n_out, cs_n_out ? sz_r : 0u},
        {cs_p_out, cs_p_out ? sz_r : 0u},
        {ce_out, ce_out ? sz_e : 0u},
        {summary_out, summary_out ? sz_s : 0u},
    };
    if (check_cpu_overlaps(outs, 5u, ins, 2u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_battery_cpu_spme_range(cell_cfg, i_app_in, v_out, cs_n_out, cs_p_out,
                                   ce_out, summary_out, params, 0u,
                                   params->batch, &tot, &aux, &sc, &ss, &pk);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->iters_used = params->n_steps;
        info->aux_count = (uint32_t)Nr;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms_d(sc, ss, (size_t)(B * Nt));
        info->output_peak = pk;
    }
    return st;
}

// ===========================================================================
// PILLAR 2: Doyle-Fuller-Newman Pseudo-2D (DFN / P2D) Porous-Electrode Solver
// ===========================================================================

// Invert strictly monotone phi_se = U(c_free - alpha_s * j) + (2RT/F)*asinh(j/(2*j0))
// for pore-wall flux j and exact derivative dj / d(phi_se) >= 0.
static inline void dfn_solve_bv_local(float dphi, float c_free, float alpha_s,
                                      float cs_max, float j0, float rt_f2,
                                      int is_cathode, float *j_inout,
                                      float *dj_dphi_out, float *cs_surf_out)
{
    const float j0_2 = 2.0f * j0;
    float j = *j_inout;
    // Clamp j so c_surf = c_free - alpha_s * j stays safely inside (0, cs_max)
    const float c_lo = 1.0e-4f * cs_max;
    const float c_hi = 0.9999f * cs_max;
    const float j_max = (alpha_s > 0.0f) ? (c_free - c_lo) / alpha_s : 1.0e10f;
    const float j_min = (alpha_s > 0.0f) ? (c_free - c_hi) / alpha_s : -1.0e10f;
    if (j > j_max) j = j_max;
    if (j < j_min) j = j_min;

    float dphi_dj = 1.0f;
    float cs_s = c_free - alpha_s * j;
    for (int it = 0; it < 6; it++) {
        cs_s = c_free - alpha_s * j;
        float s = cs_s / cs_max;
        if (s < 1.0e-4f) s = 1.0e-4f;
        if (s > 0.9999f) s = 0.9999f;
        float u = 0.0f, du = 0.0f;
        if (is_cathode) ocv_cathode_eval(s, &u, &du);
        else ocv_anode_eval(s, &u, &du);
        float ratio = j / j0_2;
        float eta = rt_f2 * asinhf(ratio);
        float f = (u + eta) - dphi;
        // df/dj = du * (-alpha_s / cs_max) + rt_f2 / sqrt(j0_2^2 + j^2) > 0
        float denom_bv = hypotf(j0_2, j);
        dphi_dj = (rt_f2 / denom_bv) - du * (alpha_s / cs_max);
        if (!isfinite(dphi_dj) || dphi_dj <= 0.0f) {
            dphi_dj = 1.0f;
            break;
        }
        float step = f / dphi_dj;
        // Damped step inside (j_min, j_max)
        float jn = j - step;
        if (!isfinite(jn)) break;
        if (jn > j_max) jn = 0.5f * (j + j_max);
        if (jn < j_min) jn = 0.5f * (j + j_min);
        j = jn;
        if (fabsf(f) <= 1.0e-7f) break;
    }
    cs_s = c_free - alpha_s * j;
    *j_inout = j;
    *dj_dphi_out = (isfinite(dphi_dj) && dphi_dj > 0.0f) ? (1.0f / dphi_dj) : 0.0f;
    *cs_surf_out = cs_s;
}

// Exact 2x2 block-tridiagonal Thomas solver of length Nx:
//   L[i]*u[i-1] + D[i]*u[i] + U[i]*u[i+1] = rhs[i], u[i] = [dphi_s, dphi_e]^T.
// Off-diagonals L[i], U[i] are diagonal 2x2 (stored as 2 floats: [s, e]).
static int dfn_block_thomas2(uint32_t nx, const float *ls, const float *le,
                             const float *d00, const float *d01,
                             const float *d10, const float *d11,
                             const float *us, const float *ue,
                             const float *r0, const float *r1, float *x0,
                             float *x1)
{
    float c00[BM_BATTERY_DFN_MAX_NX], c01[BM_BATTERY_DFN_MAX_NX];
    float c10[BM_BATTERY_DFN_MAX_NX], c11[BM_BATTERY_DFN_MAX_NX];
    float y0[BM_BATTERY_DFN_MAX_NX], y1[BM_BATTERY_DFN_MAX_NX];

    for (uint32_t i = 0u; i < nx; i++) {
        float m00 = d00[i], m01 = d01[i], m10 = d10[i], m11 = d11[i];
        float b0 = r0[i], b1 = r1[i];
        if (i > 0u) {
            float l0 = ls[i], l1 = le[i];
            m00 -= l0 * c00[i - 1u];
            m01 -= l0 * c01[i - 1u];
            m10 -= l1 * c10[i - 1u];
            m11 -= l1 * c11[i - 1u];
            b0 -= l0 * y0[i - 1u];
            b1 -= l1 * y1[i - 1u];
        }
        float det = m00 * m11 - m01 * m10;
        if (!isfinite(det) || fabsf(det) < 1.0e-30f) return 0;
        float iv00 = m11 / det, iv01 = -m01 / det;
        float iv10 = -m10 / det, iv11 = m00 / det;
        y0[i] = iv00 * b0 + iv01 * b1;
        y1[i] = iv10 * b0 + iv11 * b1;
        float u0 = us[i], u1 = ue[i];
        c00[i] = iv00 * u0;
        c01[i] = iv01 * u1;
        c10[i] = iv10 * u0;
        c11[i] = iv11 * u1;
    }
    x0[nx - 1u] = y0[nx - 1u];
    x1[nx - 1u] = y1[nx - 1u];
    for (uint32_t i = nx - 1u; i > 0u; i--) {
        uint32_t k = i - 1u;
        x0[k] = y0[k] - c00[k] * x0[i] - c01[k] * x1[i];
        x1[k] = y1[k] - c10[k] * x0[i] - c11[k] * x1[i];
    }
    return 1;
}

typedef struct dfn_work {
    const float *cell_cfg;
    const float *i_app_in;
    float *v_out;
    float *ce_out;
    float *phi_e_out;
    float *phi_s_out;
    float *j_out;
    float *cs_surf_out;
    float *summary_out;
    const bm_battery_dfn_params *params;
    uint32_t b0, b1, parts;
    _Atomic uint32_t err_flags;
    _Atomic uint32_t max_it;
    double tot_part[BM_BATTERY_MAX_THREADS];
    double aux_part[BM_BATTERY_MAX_THREADS];
    double sc_part[BM_BATTERY_MAX_THREADS];
    double ss_part[BM_BATTERY_MAX_THREADS];
    double pk_part[BM_BATTERY_MAX_THREADS];
} dfn_work;

static void dfn_worker(void *ctx, uint32_t tid)
{
    dfn_work *w = (dfn_work *)ctx;
    const bm_battery_dfn_params *p = w->params;
    const uint32_t nb = w->b1 - w->b0;
    const uint32_t c0 = w->b0 + (uint32_t)(((uint64_t)nb * tid) / w->parts);
    const uint32_t c1 = w->b0 + (uint32_t)(((uint64_t)nb * (tid + 1u)) / w->parts);
    if (c0 >= c1) return;

    const uint32_t nt = p->n_steps;
    const uint32_t nn = p->n_n == 0u ? 10u : p->n_n;
    const uint32_t ns = p->n_s == 0u ? 6u : p->n_s;
    const uint32_t np = p->n_p == 0u ? 10u : p->n_p;
    const uint32_t nx = nn + ns + np;
    const uint32_t nr = p->n_r == 0u ? 8u : p->n_r;
    const uint32_t max_nwt = p->max_newton == 0u ? 12u : p->max_newton;
    const float dt = p->dt;
    const float tol = p->tol == 0.0f ? 1.0e-5f : p->tol;
    const int shared_i = (p->flags & BM_BATTERY_DFN_FLAG_SHARED_CURRENT) != 0u;
    const int fixed_it = (p->flags & BM_BATTERY_DFN_FLAG_FIXED_ITERS) != 0u;
    const float cs_nm = p->cs_n_max == 0.0f ? 30555.0f : p->cs_n_max;
    const float cs_pm = p->cs_p_max == 0.0f ? 51554.0f : p->cs_p_max;
    const float d_e = p->d_e == 0.0f ? 7.5e-10f : p->d_e;
    const float k_e = p->kappa_e == 0.0f ? 1.1f : p->kappa_e;
    const float tp = p->t_plus == 0.0f ? 0.363f : p->t_plus;
    const float een = p->eps_en == 0.0f ? 0.30f : p->eps_en;
    const float ees = p->eps_es == 0.0f ? 0.40f : p->eps_es;
    const float eep = p->eps_ep == 0.0f ? 0.30f : p->eps_ep;
    const float sig_n_raw = p->sigma_n == 0.0f ? 100.0f : p->sigma_n;
    const float sig_p_raw = p->sigma_p == 0.0f ? 10.0f : p->sigma_p;
    const float ke_n = k_e * powf(een, 1.5f);
    const float ke_s = k_e * powf(ees, 1.5f);
    const float ke_p = k_e * powf(eep, 1.5f);
    const float de_n = d_e * powf(een, 1.5f);
    const float de_s = d_e * powf(ees, 1.5f);
    const float de_p = d_e * powf(eep, 1.5f);
    const float inv_nr3 = 1.0f / (float)(nr * nr * nr);

    uint32_t loc_fl = 0u, loc_max_it = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    if (shared_i && !check_all_finite_neon(w->i_app_in, nt)) {
        loc_fl |= BAT_ST_NONFINITE;
    }

    float cs_mat[BM_BATTERY_DFN_MAX_NX * BM_BATTERY_DFN_MAX_NR];
    float cs_free_mat[BM_BATTERY_DFN_MAX_NX * BM_BATTERY_DFN_MAX_NR];
    float g_imp_n[BM_BATTERY_DFN_MAX_NR], g_imp_p[BM_BATTERY_DFN_MAX_NR];
    float rhs_r[BM_BATTERY_DFN_MAX_NR];
    float ce[BM_BATTERY_DFN_MAX_NX], ce_prev[BM_BATTERY_DFN_MAX_NX];
    float ce_rhs[BM_BATTERY_DFN_MAX_NX], ce_sub[BM_BATTERY_DFN_MAX_NX];
    float ce_cp[BM_BATTERY_DFN_MAX_NX], ce_invd[BM_BATTERY_DFN_MAX_NX];
    float ce_cap[BM_BATTERY_DFN_MAX_NX], ce_fl[BM_BATTERY_DFN_MAX_NX];
    float ke_fl[BM_BATTERY_DFN_MAX_NX], gs_fl[BM_BATTERY_DFN_MAX_NX];
    float phi_s[BM_BATTERY_DFN_MAX_NX], phi_e[BM_BATTERY_DFN_MAX_NX];
    float j_arr[BM_BATTERY_DFN_MAX_NX], cs_surf[BM_BATTERY_DFN_MAX_NX];
    float dj_arr[BM_BATTERY_DFN_MAX_NX];
    float ls[BM_BATTERY_DFN_MAX_NX], le[BM_BATTERY_DFN_MAX_NX];
    float us[BM_BATTERY_DFN_MAX_NX], ue[BM_BATTERY_DFN_MAX_NX];
    float d00[BM_BATTERY_DFN_MAX_NX], d01[BM_BATTERY_DFN_MAX_NX];
    float d10[BM_BATTERY_DFN_MAX_NX], d11[BM_BATTERY_DFN_MAX_NX];
    float r0[BM_BATTERY_DFN_MAX_NX], r1[BM_BATTERY_DFN_MAX_NX];
    float dx0[BM_BATTERY_DFN_MAX_NX], dx1[BM_BATTERY_DFN_MAX_NX];

    for (uint32_t b = c0; b < c1; b++) {
        const float *cfg = w->cell_cfg + (size_t)b * BM_BATTERY_DFN_CFG_STRIDE;
        const float *i_ptr = shared_i ? w->i_app_in : (w->i_app_in + (size_t)b * nt);
        if (!shared_i && !check_all_finite_neon(i_ptr, nt)) {
            loc_fl |= BAT_ST_NONFINITE;
        }
        uint32_t cfl = 0u;
        int ok = cell_validate_cfg_segs(cfg, cs_nm, cs_pm, dt, nr, nn, ns, np,
                                        d_e, k_e, een, ees, eep, &cfl);
        loc_fl |= cfl;
        if (!ok || (loc_fl & (BAT_ST_NONFINITE | BAT_ST_RANGE)) != 0u) continue;

        const float cs_n0 = cfg[0], cs_p0 = cfg[1], ce0 = cfg[2], temp = cfg[3];
        const float r_pn = cfg[4], r_pp = cfg[5], d_sn = cfg[6], d_sp = cfg[7];
        const float k_n = cfg[8], k_p = cfg[9], l_n = cfg[10], l_s = cfg[11];
        const float l_p = cfg[12], eps_sn = cfg[13], eps_sp = cfg[14];
        const float r_contact = cfg[15];

        const float sig_n = sig_n_raw * powf(eps_sn, 1.5f);
        const float sig_p = sig_p_raw * powf(eps_sp, 1.5f);
        const float dr_n = r_pn / (float)nr, dr_p = r_pp / (float)nr;
        const float lam_n = (d_sn * dt) / (dr_n * dr_n);
        const float lam_p = (d_sp * dt) / (dr_p * dr_p);
        const float an = 3.0f * eps_sn / r_pn, ap = 3.0f * eps_sp / r_pp;
        const float sc_n = 3.0f * (float)(nr * nr * nr) * dt / r_pn;
        const float sc_p = 3.0f * (float)(nr * nr * nr) * dt / r_pp;
        const float rt_f2 = (2.0f * BAT_R_CONST_F * temp) / BAT_F_CONST_F;
        const float kd_ratio = rt_f2 * (1.0f - tp);

        const float dx_n = l_n / (float)nn;
        const float dx_s = l_s / (float)ns;
        const float dx_p = l_p / (float)np;
        const float g_tab_n = (2.0f * sig_n) / dx_n;
        const float g_solid_n = sig_n / dx_n;
        const float g_solid_p = sig_p / dx_p;
        if (!isfinite(g_tab_n) || g_tab_n <= 0.0f || !isfinite(g_solid_p) ||
            g_solid_p <= 0.0f) {
            loc_fl |= BAT_ST_RANGE;
            continue;
        }

        // Backward-Euler (theta = 1.0) prefactor for radial Schur complement
        spme_thom th_n, th_p;
        if (!spme_prefactor_sphere(nr, 1.0f, lam_n, &th_n) ||
            !spme_prefactor_sphere(nr, 1.0f, lam_p, &th_p)) {
            loc_fl |= BAT_ST_RANGE;
            continue;
        }
        // Normalized-flux impulse responses g_imp = M^{-1} (sc * e_{Nr-1})
        for (uint32_t k = 0u; k < nr; k++) {
            g_imp_n[k] = 0.0f;
            g_imp_p[k] = 0.0f;
        }
        spme_step_sphere(nr, 1.0f, lam_n, sc_n, -1.0f, &th_n, g_imp_n, rhs_r);
        spme_step_sphere(nr, 1.0f, lam_p, sc_p, -1.0f, &th_p, g_imp_p, rhs_r);
        const float alpha_n = g_imp_n[nr - 1u];
        const float alpha_p = g_imp_p[nr - 1u];

        // Prefactor 1D electrolyte diffusion & potential conductances
        double salt_init = 0.0;
        for (uint32_t i = 0u; i < nx; i++) {
            float eps_i = (i < nn) ? een : (i < nn + ns ? ees : eep);
            float dx_i = (i < nn) ? dx_n : (i < nn + ns ? dx_s : dx_p);
            ce_cap[i] = eps_i * dx_i / dt;
            ce[i] = ce0;
            salt_init += (double)eps_i * (double)dx_i * (double)ce0;
        }
        for (uint32_t i = 0u; i + 1u < nx; i++) {
            float d0 = (i < nn) ? de_n : (i < nn + ns ? de_s : de_p);
            float d1 = (i + 1u < nn) ? de_n : (i + 1u < nn + ns ? de_s : de_p);
            float k0 = (i < nn) ? ke_n : (i < nn + ns ? ke_s : ke_p);
            float k1 = (i + 1u < nn) ? ke_n : (i + 1u < nn + ns ? ke_s : ke_p);
            float dx0_i = (i < nn) ? dx_n : (i < nn + ns ? dx_s : dx_p);
            float dx1_i = (i + 1u < nn) ? dx_n : (i + 1u < nn + ns ? dx_s : dx_p);
            ce_fl[i] = 1.0f / (0.5f * (dx0_i / d0 + dx1_i / d1));
            ke_fl[i] = 1.0f / (0.5f * (dx0_i / k0 + dx1_i / k1));
            if (i + 1u < nn) gs_fl[i] = g_solid_n;
            else if (i >= nn + ns) gs_fl[i] = g_solid_p;
            else gs_fl[i] = 0.0f;
        }
        ce_fl[nx - 1u] = 0.0f;
        ke_fl[nx - 1u] = 0.0f;
        gs_fl[nx - 1u] = 0.0f;
        {
            float prev = 0.0f;
            int eok = 1;
            for (uint32_t i = 0u; i < nx; i++) {
                float fl_lo = (i > 0u) ? ce_fl[i - 1u] : 0.0f;
                float fl_hi = ce_fl[i];
                float sub = -fl_lo;
                float diag = ce_cap[i] + fl_lo + fl_hi;
                float sup = -fl_hi;
                float den = diag - sub * prev;
                if (!isfinite(den) || den <= 0.0f) {
                    eok = 0;
                    break;
                }
                ce_sub[i] = sub;
                ce_invd[i] = 1.0f / den;
                prev = sup * ce_invd[i];
                ce_cp[i] = prev;
            }
            if (!eok) {
                loc_fl |= BAT_ST_RANGE;
                continue;
            }
        }

        // Initialize solid profiles & equilibrium potentials
        float u_n0 = 0.0f, u_p0 = 0.0f;
        ocv_anode_eval(cs_n0 / cs_nm, &u_n0, NULL);
        ocv_cathode_eval(cs_p0 / cs_pm, &u_p0, NULL);
        for (uint32_t i = 0u; i < nx; i++) {
            float *ci = cs_mat + (size_t)i * nr;
            if (i < nn) {
                for (uint32_t k = 0u; k < nr; k++) ci[k] = cs_n0;
                phi_s[i] = 0.0f;
                phi_e[i] = -u_n0;
                cs_surf[i] = cs_n0;
            } else if (i >= nn + ns) {
                for (uint32_t k = 0u; k < nr; k++) ci[k] = cs_p0;
                phi_s[i] = u_p0 - u_n0;
                phi_e[i] = -u_n0;
                cs_surf[i] = cs_p0;
            } else {
                for (uint32_t k = 0u; k < nr; k++) ci[k] = 0.0f;
                phi_s[i] = 0.0f;
                phi_e[i] = -u_n0;
                cs_surf[i] = 0.0f;
            }
            j_arr[i] = 0.0f;
        }

        float *v_row = w->v_out + (size_t)b * nt;
        float v_last = u_p0 - u_n0;
        float max_res_last = 0.0f;
        uint32_t total_iters = 0u;
        const float j0n_pref = k_n * cs_nm;
        const float j0p_pref = k_p * cs_pm;
        const float aFdx_n = an * BAT_F_CONST_F * dx_n;
        const float aFdx_p = ap * BAT_F_CONST_F * dx_p;
        const float om_tp_an = (1.0f - tp) * an * dx_n;
        const float om_tp_ap = (1.0f - tp) * ap * dx_p;

        for (uint32_t t = 0u; t < nt; t++) {
            const float i_app = i_ptr[t];
            memcpy(ce_prev, ce, (size_t)nx * sizeof(float));

            // Exact zero-flux radial relaxation c_free = M^{-1}(V * c^n)
            for (uint32_t i = 0u; i < nx; i++) {
                if (i >= nn && i < nn + ns) continue;
                float *dst = cs_free_mat + (size_t)i * nr;
                memcpy(dst, cs_mat + (size_t)i * nr, (size_t)nr * sizeof(float));
                if (i < nn) {
                    spme_step_sphere(nr, 1.0f, lam_n, sc_n, 0.0f, &th_n, dst, rhs_r);
                } else {
                    spme_step_sphere(nr, 1.0f, lam_p, sc_p, 0.0f, &th_p, dst, rhs_r);
                }
            }

            // Coupled damped Newton-Picard loop on (phi_s, phi_e, c_e, j)
            uint32_t it_used = 0u;
            float res_norm = 0.0f;
            for (uint32_t nwt = 0u; nwt < max_nwt; nwt++) {
                it_used = nwt + 1u;
                // 1. Evaluate local j_i and exact dj_i / d(phi_s - phi_e)
                for (uint32_t i = 0u; i < nx; i++) {
                    if (i < nn) {
                        float ce_pos = ce[i] > 1.0f ? ce[i] : 1.0f;
                        float cf = cs_free_mat[(size_t)i * nr + (nr - 1u)];
                        float s_est = cs_surf[i] / cs_nm;
                        if (s_est < 1.0e-4f) s_est = 1.0e-4f;
                        if (s_est > 0.9999f) s_est = 0.9999f;
                        float j0 = j0n_pref * sqrtf(ce_pos) * sqrtf(s_est * (1.0f - s_est));
                        dfn_solve_bv_local(phi_s[i] - phi_e[i], cf, alpha_n,
                                           cs_nm, j0, rt_f2, 0, &j_arr[i],
                                           &dj_arr[i], &cs_surf[i]);
                    } else if (i >= nn + ns) {
                        float ce_pos = ce[i] > 1.0f ? ce[i] : 1.0f;
                        float cf = cs_free_mat[(size_t)i * nr + (nr - 1u)];
                        float s_est = cs_surf[i] / cs_pm;
                        if (s_est < 1.0e-4f) s_est = 1.0e-4f;
                        if (s_est > 0.9999f) s_est = 0.9999f;
                        float j0 = j0p_pref * sqrtf(ce_pos) * sqrtf(s_est * (1.0f - s_est));
                        dfn_solve_bv_local(phi_s[i] - phi_e[i], cf, alpha_p,
                                           cs_pm, j0, rt_f2, 1, &j_arr[i],
                                           &dj_arr[i], &cs_surf[i]);
                    } else {
                        j_arr[i] = 0.0f;
                        dj_arr[i] = 0.0f;
                        cs_surf[i] = 0.0f;
                    }
                }

                // 2. Assemble exact 2x2 block-tridiagonal Jacobian & residual
                //    Solid: F_s,i = sum_faces g_s*(phi_s,i - phi_s,nb) + a*F*dx*j_i + I_bc = 0
                //    Elec:  F_e,i = sum_faces k_e*(phi_e,i - phi_e,nb - kd*ln(ce_i/ce_nb)) - a*F*dx*j_i = 0
                res_norm = 0.0f;
                for (uint32_t i = 0u; i < nx; i++) {
                    float gls = (i > 0u) ? gs_fl[i - 1u] : 0.0f;
                    float gus = gs_fl[i];
                    float gle = (i > 0u) ? ke_fl[i - 1u] : 0.0f;
                    float gue = ke_fl[i];
                    float fs = 0.0f, fe = 0.0f;

                    float ce_i = ce[i] > 1.0f ? ce[i] : 1.0f;
                    if (i > 0u) {
                        float ce_m = ce[i - 1u] > 1.0f ? ce[i - 1u] : 1.0f;
                        fe += gle * ((phi_e[i] - phi_e[i - 1u]) -
                                     kd_ratio * logf(ce_i / ce_m));
                    }
                    if (i + 1u < nx) {
                        float ce_p = ce[i + 1u] > 1.0f ? ce[i + 1u] : 1.0f;
                        fe += gue * ((phi_e[i] - phi_e[i + 1u]) -
                                     kd_ratio * logf(ce_i / ce_p));
                    }

                    if (i < nn) {
                        float tab_c = (i == 0u) ? g_tab_n : 0.0f;
                        fs = tab_c * phi_s[i];
                        if (i > 0u) fs += gls * (phi_s[i] - phi_s[i - 1u]);
                        if (i + 1u < nn) fs += gus * (phi_s[i] - phi_s[i + 1u]);
                        float src = aFdx_n * j_arr[i];
                        float dsrc = aFdx_n * dj_arr[i];
                        fs += src;
                        fe -= src;
                        ls[i] = -gls;
                        us[i] = -gus;
                        le[i] = -gle;
                        ue[i] = -gue;
                        d00[i] = tab_c + gls + gus + dsrc;
                        d01[i] = -dsrc;
                        d10[i] = -dsrc;
                        d11[i] = gle + gue + dsrc;
                    } else if (i >= nn + ns) {
                        if (i > nn + ns) fs += gls * (phi_s[i] - phi_s[i - 1u]);
                        if (i + 1u < nx) fs += gus * (phi_s[i] - phi_s[i + 1u]);
                        if (i + 1u == nx) fs += i_app;
                        float src = aFdx_p * j_arr[i];
                        float dsrc = aFdx_p * dj_arr[i];
                        fs += src;
                        fe -= src;
                        ls[i] = -gls;
                        us[i] = -gus;
                        le[i] = -gle;
                        ue[i] = -gue;
                        d00[i] = gls + gus + dsrc;
                        d01[i] = -dsrc;
                        d10[i] = -dsrc;
                        d11[i] = gle + gue + dsrc;
                    } else {
                        // Separator: dummy solid equation 1*dphi_s = 0
                        ls[i] = 0.0f;
                        us[i] = 0.0f;
                        le[i] = -gle;
                        ue[i] = -gue;
                        d00[i] = 1.0f;
                        d01[i] = 0.0f;
                        d10[i] = 0.0f;
                        d11[i] = gle + gue;
                        fs = 0.0f;
                    }
                    r0[i] = -fs;
                    r1[i] = -fe;
                    float m = fabsf(fs) > fabsf(fe) ? fabsf(fs) : fabsf(fe);
                    if (m > res_norm) res_norm = m;
                }

                if (!dfn_block_thomas2(nx, ls, le, d00, d01, d10, d11, us, ue,
                                       r0, r1, dx0, dx1)) {
                    loc_fl |= BAT_ST_RANGE;
                    break;
                }

                float max_dphi = 0.0f;
                for (uint32_t i = 0u; i < nx; i++) {
                    float a0 = fabsf(dx0[i]), a1 = fabsf(dx1[i]);
                    if (a0 > max_dphi) max_dphi = a0;
                    if (a1 > max_dphi) max_dphi = a1;
                }
                float damp = max_dphi > 0.25f ? (0.25f / max_dphi) : 1.0f;
                for (uint32_t i = 0u; i < nx; i++) {
                    if (i < nn || i >= nn + ns) phi_s[i] += damp * dx0[i];
                    phi_e[i] += damp * dx1[i];
                }

                // 3. Recompute j_arr at updated potentials & update c_e conservatively
                for (uint32_t i = 0u; i < nx; i++) {
                    if (i < nn) {
                        float ce_pos = ce[i] > 1.0f ? ce[i] : 1.0f;
                        float cf = cs_free_mat[(size_t)i * nr + (nr - 1u)];
                        float s_est = cs_surf[i] / cs_nm;
                        if (s_est < 1.0e-4f) s_est = 1.0e-4f;
                        if (s_est > 0.9999f) s_est = 0.9999f;
                        float j0 = j0n_pref * sqrtf(ce_pos) * sqrtf(s_est * (1.0f - s_est));
                        dfn_solve_bv_local(phi_s[i] - phi_e[i], cf, alpha_n,
                                           cs_nm, j0, rt_f2, 0, &j_arr[i],
                                           &dj_arr[i], &cs_surf[i]);
                    } else if (i >= nn + ns) {
                        float ce_pos = ce[i] > 1.0f ? ce[i] : 1.0f;
                        float cf = cs_free_mat[(size_t)i * nr + (nr - 1u)];
                        float s_est = cs_surf[i] / cs_pm;
                        if (s_est < 1.0e-4f) s_est = 1.0e-4f;
                        if (s_est > 0.9999f) s_est = 0.9999f;
                        float j0 = j0p_pref * sqrtf(ce_pos) * sqrtf(s_est * (1.0f - s_est));
                        dfn_solve_bv_local(phi_s[i] - phi_e[i], cf, alpha_p,
                                           cs_pm, j0, rt_f2, 1, &j_arr[i],
                                           &dj_arr[i], &cs_surf[i]);
                    }
                }
                for (uint32_t i = 0u; i < nx; i++) {
                    float src = (i < nn) ? (om_tp_an * j_arr[i])
                                : (i >= nn + ns ? (om_tp_ap * j_arr[i]) : 0.0f);
                    ce_rhs[i] = ce_cap[i] * ce_prev[i] + src;
                }
                float max_dce = 0.0f;
                float ce_new0 = ce_rhs[0] * ce_invd[0];
                ce_rhs[0] = ce_new0;
                for (uint32_t i = 1u; i < nx; i++) {
                    ce_rhs[i] = (ce_rhs[i] - ce_sub[i] * ce_rhs[i - 1u]) * ce_invd[i];
                }
                for (uint32_t i = nx - 1u; i > 0u; i--) {
                    ce_rhs[i - 1u] -= ce_cp[i - 1u] * ce_rhs[i];
                }
                for (uint32_t i = 0u; i < nx; i++) {
                    float dc = fabsf(ce_rhs[i] - ce[i]) / ce0;
                    if (dc > max_dce) max_dce = dc;
                    ce[i] = ce_rhs[i];
                }

                float scale_r = fabsf(i_app) > 1.0f ? fabsf(i_app) : 1.0f;
                if (!fixed_it && nwt >= 1u && max_dphi <= tol &&
                    max_dce <= tol && (res_norm / scale_r) <= tol) {
                    break;
                }
            }
            if ((loc_fl & (BAT_ST_NONFINITE | BAT_ST_RANGE)) != 0u) break;
            total_iters += it_used;
            if (it_used > loc_max_it) loc_max_it = it_used;
            max_res_last = res_norm;

            // Exact Schur radial solid-phase update
            for (uint32_t i = 0u; i < nx; i++) {
                if (i >= nn && i < nn + ns) continue;
                const float *cf = cs_free_mat + (size_t)i * nr;
                float *dst = cs_mat + (size_t)i * nr;
                const float *gi = (i < nn) ? g_imp_n : g_imp_p;
                float ji = j_arr[i];
                for (uint32_t k = 0u; k < nr; k++) {
                    dst[k] = cf[k] - ji * gi[k];
                }
                cs_surf[i] = dst[nr - 1u];
            }

            float v = phi_s[nx - 1u] - (0.5f * dx_p / sig_p) * i_app -
                      i_app * r_contact;
            if (!isfinite(v)) {
                loc_fl |= BAT_ST_NONFINITE;
                break;
            }
            v_row[t] = v;
            v_last = v;
            ssq_add_d(&sc, &ss, (double)v);
            double av = fabs((double)v);
            if (av > pk) pk = av;
        }
        if ((loc_fl & (BAT_ST_NONFINITE | BAT_ST_RANGE)) != 0u) continue;
        for (uint32_t i = 0u; i < nx; i++) {
            if (!isfinite(ce[i]) || !isfinite(phi_e[i]) ||
                !isfinite(phi_s[i]) || !isfinite(j_arr[i]) ||
                !isfinite(cs_surf[i])) {
                loc_fl |= BAT_ST_NONFINITE;
                break;
            }
        }
        if ((loc_fl & BAT_ST_NONFINITE) != 0u) continue;

        // Conservation diagnostics at final step
        double qn_sum = 0.0, qp_sum = 0.0, salt_fin = 0.0;
        double xn_sum = 0.0, yp_sum = 0.0;
        for (uint32_t i = 0u; i < nx; i++) {
            float eps_i = (i < nn) ? een : (i < nn + ns ? ees : eep);
            float dx_i = (i < nn) ? dx_n : (i < nn + ns ? dx_s : dx_p);
            salt_fin += (double)eps_i * (double)dx_i * (double)ce[i];
            if (i < nn) {
                qn_sum += (double)aFdx_n * (double)j_arr[i];
                double wn = 0.0;
                const float *ci = cs_mat + (size_t)i * nr;
                for (uint32_t k = 0u; k < nr; k++) {
                    wn += (double)(3u * k * k + 3u * k + 1u) * (double)ci[k];
                }
                xn_sum += wn * (double)inv_nr3 / (double)cs_nm;
            } else if (i >= nn + ns) {
                qp_sum += (double)aFdx_p * (double)j_arr[i];
                double wp = 0.0;
                const float *ci = cs_mat + (size_t)i * nr;
                for (uint32_t k = 0u; k < nr; k++) {
                    wp += (double)(3u * k * k + 3u * k + 1u) * (double)ci[k];
                }
                yp_sum += wp * (double)inv_nr3 / (double)cs_pm;
            }
        }
        double i_last = (double)i_ptr[nt - 1u];
        double i_den = fabs(i_last) > 1.0 ? fabs(i_last) : 1.0;
        float qn_err = (float)((qn_sum - i_last) / i_den);
        float qp_err = (float)((qp_sum + i_last) / i_den);
        float ce_err = (float)((salt_fin - salt_init) / salt_init);

        if (w->ce_out) memcpy(w->ce_out + (size_t)b * nx, ce, (size_t)nx * 4u);
        if (w->phi_e_out) memcpy(w->phi_e_out + (size_t)b * nx, phi_e, (size_t)nx * 4u);
        if (w->phi_s_out) memcpy(w->phi_s_out + (size_t)b * nx, phi_s, (size_t)nx * 4u);
        if (w->j_out) memcpy(w->j_out + (size_t)b * nx, j_arr, (size_t)nx * 4u);
        if (w->cs_surf_out) memcpy(w->cs_surf_out + (size_t)b * nx, cs_surf, (size_t)nx * 4u);
        if (w->summary_out != NULL) {
            float *sr = w->summary_out + (size_t)b * BM_BATTERY_DFN_SUM_STRIDE;
            sr[0] = v_last;
            sr[1] = qn_err;
            sr[2] = qp_err;
            sr[3] = ce_err;
            sr[4] = (float)(xn_sum / (double)nn);
            sr[5] = (float)(yp_sum / (double)np);
            sr[6] = max_res_last;
            sr[7] = (float)total_iters / (float)nt;
        }
        tot += (double)v_last;
        aux += fabs((double)ce_err);
    }

    if (loc_fl != 0u) {
        atomic_fetch_or_explicit(&w->err_flags, loc_fl, memory_order_relaxed);
    }
    if (loc_max_it > 0u) {
        uint32_t cur = atomic_load_explicit(&w->max_it, memory_order_relaxed);
        while (loc_max_it > cur &&
               !atomic_compare_exchange_weak_explicit(
                   &w->max_it, &cur, loc_max_it, memory_order_relaxed,
                   memory_order_relaxed)) {
        }
    }
    w->tot_part[tid] = tot;
    w->aux_part[tid] = aux;
    w->sc_part[tid] = sc;
    w->ss_part[tid] = ss;
    w->pk_part[tid] = pk;
}

BAT_HIDDEN bm_status bm_battery_cpu_dfn_range(
    const float *cell_cfg, const float *i_app_in, float *v_out, float *ce_out,
    float *phi_e_out, float *phi_s_out, float *j_out, float *cs_surf_out,
    float *summary_out, const bm_battery_dfn_params *params, uint32_t b0,
    uint32_t b1, uint32_t *max_it_out, double *tot_out, double *aux_out,
    double *sc_out, double *ss_out, double *pk_out)
{
    if (b0 >= b1) {
        if (max_it_out) *max_it_out = 0u;
        if (tot_out) *tot_out = 0.0;
        if (aux_out) *aux_out = 0.0;
        if (sc_out) *sc_out = 0.0;
        if (ss_out) *ss_out = 0.0;
        if (pk_out) *pk_out = 0.0;
        return BM_OK;
    }
    uint32_t nb = b1 - b0;
    uint32_t parts = resolve_threads(params->threads, nb, 1u);
    dfn_work w;
    memset(&w, 0, sizeof w);
    w.cell_cfg = cell_cfg;
    w.i_app_in = i_app_in;
    w.v_out = v_out;
    w.ce_out = ce_out;
    w.phi_e_out = phi_e_out;
    w.phi_s_out = phi_s_out;
    w.j_out = j_out;
    w.cs_surf_out = cs_surf_out;
    w.summary_out = summary_out;
    w.params = params;
    w.b0 = b0;
    w.b1 = b1;
    w.parts = parts;
    atomic_init(&w.err_flags, 0u);
    atomic_init(&w.max_it, 0u);
    if (parts == 1u) dfn_worker(&w, 0u);
    else bm_sme_pool_run(dfn_worker, &w, parts);

    bm_status st =
        flags_to_status(atomic_load_explicit(&w.err_flags, memory_order_relaxed));
    if (st != BM_OK) return st;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t t = 0u; t < parts; t++) {
        tot += w.tot_part[t];
        aux += w.aux_part[t];
        ssq_merge_d(&sc, &ss, w.sc_part[t], w.ss_part[t]);
        if (w.pk_part[t] > pk) pk = w.pk_part[t];
    }
    if (max_it_out) *max_it_out = atomic_load_explicit(&w.max_it, memory_order_relaxed);
    if (tot_out) *tot_out = tot;
    if (aux_out) *aux_out = aux;
    if (sc_out) *sc_out = sc;
    if (ss_out) *ss_out = ss;
    if (pk_out) *pk_out = pk;
    return BM_OK;
}

bm_status bm_cpu_battery_dfn_f32(const float *cell_cfg, const float *i_app_in,
                                 float *v_out, float *ce_out, float *phi_e_out,
                                 float *phi_s_out, float *j_out,
                                 float *cs_surf_out, float *summary_out,
                                 const bm_battery_dfn_params *params,
                                 bm_battery_info *info)
{
    bm_status st = bm_battery_dfn_params_check(params);
    if (st != BM_OK) return st;
    if (cell_cfg == NULL || i_app_in == NULL || v_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint64_t B = params->batch, Nt = params->n_steps;
    const uint64_t Nx = (params->n_n == 0u ? 10u : params->n_n) +
                        (params->n_s == 0u ? 6u : params->n_s) +
                        (params->n_p == 0u ? 10u : params->n_p);
    const int shared_i = (params->flags & BM_BATTERY_DFN_FLAG_SHARED_CURRENT) != 0u;
    const size_t sz_cfg = (size_t)(B * BM_BATTERY_DFN_CFG_STRIDE * 4ull);
    const size_t sz_i = (size_t)((shared_i ? Nt : B * Nt) * 4ull);
    const size_t sz_v = (size_t)(B * Nt * 4ull);
    const size_t sz_x = (size_t)(B * Nx * 4ull);
    const size_t sz_s = (size_t)(B * BM_BATTERY_DFN_SUM_STRIDE * 4ull);

    bat_ptr_range ins[2] = {{cell_cfg, sz_cfg}, {i_app_in, sz_i}};
    bat_ptr_range outs[7] = {
        {v_out, sz_v},
        {ce_out, ce_out ? sz_x : 0u},
        {phi_e_out, phi_e_out ? sz_x : 0u},
        {phi_s_out, phi_s_out ? sz_x : 0u},
        {j_out, j_out ? sz_x : 0u},
        {cs_surf_out, cs_surf_out ? sz_x : 0u},
        {summary_out, summary_out ? sz_s : 0u},
    };
    if (check_cpu_overlaps(outs, 7u, ins, 2u)) return BM_ERR_ARG;

    uint32_t mit = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_battery_cpu_dfn_range(cell_cfg, i_app_in, v_out, ce_out, phi_e_out,
                                  phi_s_out, j_out, cs_surf_out, summary_out,
                                  params, 0u, params->batch, &mit, &tot, &aux,
                                  &sc, &ss, &pk);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->iters_used = mit;
        info->aux_count = (uint32_t)Nx;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms_d(sc, ss, (size_t)(B * Nt));
        info->output_peak = pk;
    }
    return st;
}

// ===========================================================================
// PILLAR 3: Batched Electrochemical Impedance Spectroscopy (EIS)
// ===========================================================================

typedef struct cpx_f {
    float re;
    float im;
} cpx_f;

static inline cpx_f cpx_add(cpx_f a, cpx_f b)
{
    return (cpx_f){a.re + b.re, a.im + b.im};
}

static inline cpx_f cpx_sub(cpx_f a, cpx_f b)
{
    return (cpx_f){a.re - b.re, a.im - b.im};
}

static inline cpx_f cpx_mul(cpx_f a, cpx_f b)
{
    return (cpx_f){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

// Overflow-free complex division via Smith's scaling.
static inline cpx_f cpx_div(cpx_f a, cpx_f b)
{
    float br = fabsf(b.re), bi = fabsf(b.im);
    if (br >= bi) {
        float r = b.im / b.re;
        float d = b.re + b.im * r;
        return (cpx_f){(a.re + a.im * r) / d, (a.im - a.re * r) / d};
    }
    float r = b.re / b.im;
    float d = b.im + b.re * r;
    return (cpx_f){(a.re * r + a.im) / d, (a.im * r - a.re) / d};
}

static inline cpx_f cpx_inv(cpx_f b)
{
    return cpx_div((cpx_f){1.0f, 0.0f}, b);
}

// Principal complex square root (Re >= 0), overflow-free via hypotf.
static inline cpx_f cpx_sqrt(cpx_f z)
{
    float r = hypotf(z.re, z.im);
    if (r == 0.0f) return (cpx_f){0.0f, 0.0f};
    if (z.re >= 0.0f) {
        float u = sqrtf(0.5f * (r + z.re));
        return (cpx_f){u, 0.5f * z.im / u};
    }
    float v = sqrtf(0.5f * (r - z.re));
    float s = z.im < 0.0f ? -v : v;
    return (cpx_f){0.5f * fabsf(z.im) / v, s};
}

// Overflow-free complex tanh(x + i*y) for x >= 0 via e^{-2x} formulation.
static inline cpx_f cpx_tanh_pos_re(float x, float y)
{
    if (x > 12.0f) return (cpx_f){1.0f, 0.0f};
    float e2 = expf(-2.0f * x);
    float e4 = e2 * e2;
    float two_y = 2.0f * y;
    float c2 = cosf(two_y), s2 = sinf(two_y);
    float den = (1.0f + e4) + 2.0f * e2 * c2;
    return (cpx_f){(1.0f - e4) / den, (2.0f * e2 * s2) / den};
}

// Exact Finite-Length Warburg: tanh(sqrt(j*w*tau)) / sqrt(j*w*tau).
static inline cpx_f eis_warburg_flw(float wtau)
{
    if (wtau <= 0.0f) return (cpx_f){1.0f, 0.0f};
    if (wtau < 1.0e-5f) {
        // 1 - z^2/3 + 2*z^4/15 with z^2 = j*wtau, z^4 = -wtau^2
        return (cpx_f){1.0f - (2.0f / 15.0f) * wtau * wtau, -(1.0f / 3.0f) * wtau};
    }
    float u = sqrtf(0.5f * wtau);
    cpx_f th = cpx_tanh_pos_re(u, u);
    return cpx_div(th, (cpx_f){u, u});
}

// Exact Blocking Warburg: coth(sqrt(j*w*tau)) / sqrt(j*w*tau).
static inline cpx_f eis_warburg_fsw(float wtau)
{
    if (wtau < 1.0e-5f) {
        // 1/z^2 + 1/3 - z^2/45 = (1/3) + j*(-1/wtau - wtau/45)
        return (cpx_f){1.0f / 3.0f, -1.0f / wtau - wtau / 45.0f};
    }
    float u = sqrtf(0.5f * wtau);
    cpx_f th = cpx_tanh_pos_re(u, u);
    return cpx_inv(cpx_mul(th, (cpx_f){u, u}));
}

// Exact Spherical solid-phase diffusion: tanh(z) / (z - tanh(z)), z = sqrt(j*w*tau).
static inline cpx_f eis_warburg_sphere(float wtau)
{
    if (wtau < 1.0e-4f) {
        // 3/z^2 + 1/5 - z^2/175 = (1/5) + j*(-3/wtau - wtau/175)
        return (cpx_f){0.2f, -3.0f / wtau - wtau / 175.0f};
    }
    float u = sqrtf(0.5f * wtau);
    cpx_f z = {u, u};
    cpx_f th = cpx_tanh_pos_re(u, u);
    return cpx_div(th, cpx_sub(z, th));
}

// Evaluate single cell EIS point at angular frequency omega.
static inline cpx_f eis_eval_point(float omega, float log_omega, float r0,
                                   float r_ct, float q_dl, float alpha,
                                   float c_ang, float s_ang, float r_w,
                                   float tau_w, float r_ion, float l_ind,
                                   bm_battery_eis_model model, int blocking)
{
    float w_pow = (q_dl > 0.0f)
                      ? ((alpha == 1.0f) ? omega : expf(alpha * log_omega))
                      : 0.0f;
    cpx_f y_cpe = {q_dl * w_pow * c_ang, q_dl * w_pow * s_ang};

    cpx_f z_diff = {0.0f, 0.0f};
    if (r_w > 0.0f) {
        float wtau = omega * tau_w;
        cpx_f wf;
        if (model == BM_BATTERY_EIS_P2D_SPHERICAL) {
            wf = eis_warburg_sphere(wtau);
        } else if (blocking) {
            wf = eis_warburg_fsw(wtau);
        } else {
            wf = eis_warburg_flw(wtau);
        }
        z_diff = (cpx_f){r_w * wf.re, r_w * wf.im};
    }

    cpx_f z_far = {r_ct + z_diff.re, z_diff.im};
    cpx_f y_tot = cpx_add(y_cpe, cpx_inv(z_far));
    cpx_f z_int = cpx_inv(y_tot);

    cpx_f z_el = z_int;
    if ((model == BM_BATTERY_EIS_DE_LEVIE ||
         model == BM_BATTERY_EIS_P2D_SPHERICAL) &&
        r_ion > 0.0f) {
        // Z_pore = sqrt(R_ion * Z_int) * coth(sqrt(R_ion / Z_int))
        cpx_f ratio = cpx_div((cpx_f){r_ion, 0.0f}, z_int);
        cpx_f gam = cpx_sqrt(ratio);
        float gm = hypotf(gam.re, gam.im);
        if (gm < 1.0e-3f) {
            // Z_int * (1 + ratio/3 - ratio^2/45)
            z_el = cpx_add(z_int, (cpx_f){r_ion / 3.0f, 0.0f});
        } else {
            cpx_f th = cpx_tanh_pos_re(gam.re, gam.im);
            cpx_f z0 = cpx_sqrt((cpx_f){r_ion * z_int.re, r_ion * z_int.im});
            z_el = cpx_div(z0, th);
        }
    }

    return (cpx_f){r0 + z_el.re, omega * l_ind + z_el.im};
}

typedef struct eis_work {
    const float *cell_eis;
    const float *freq_hz;
    float *z_re;
    float *z_im;
    float *features;
    const bm_battery_eis_params *params;
    uint32_t b0, b1, parts;
    _Atomic uint32_t err_flags;
    double tot_part[BM_BATTERY_MAX_THREADS];
    double aux_part[BM_BATTERY_MAX_THREADS];
    double sc_part[BM_BATTERY_MAX_THREADS];
    double ss_part[BM_BATTERY_MAX_THREADS];
    double pk_part[BM_BATTERY_MAX_THREADS];
} eis_work;

static void eis_worker(void *ctx, uint32_t tid)
{
    eis_work *w = (eis_work *)ctx;
    const bm_battery_eis_params *p = w->params;
    const uint32_t nb = w->b1 - w->b0;
    const uint32_t c0 = w->b0 + (uint32_t)(((uint64_t)nb * tid) / w->parts);
    const uint32_t c1 = w->b0 + (uint32_t)(((uint64_t)nb * (tid + 1u)) / w->parts);
    if (c0 >= c1) return;

    const uint32_t nf = p->n_freqs;
    const int blocking = (p->flags & BM_BATTERY_EIS_FLAG_BLOCKING_WARBURG) != 0u;
    const int do_kk = (p->flags & BM_BATTERY_EIS_FLAG_KRAMERS_KRONIG) != 0u;
    uint32_t loc_fl = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    // Validate shared frequencies on thread 0 (all threads also check range)
    float omegas[BM_BATTERY_EIS_MAX_FREQS];
    float log_omegas[BM_BATTERY_EIS_MAX_FREQS];
    for (uint32_t k = 0u; k < nf; k++) {
        float fk = w->freq_hz[k];
        if (!isfinite(fk)) {
            loc_fl |= BAT_ST_NONFINITE;
            omegas[k] = 1.0f;
            log_omegas[k] = 0.0f;
        } else if (fk <= 0.0f) {
            loc_fl |= BAT_ST_RANGE;
            omegas[k] = 1.0f;
            log_omegas[k] = 0.0f;
        } else {
            float om = BAT_TWO_PI_F * fk;
            if (!isfinite(om) || om <= 0.0f) {
                loc_fl |= BAT_ST_RANGE;
                omegas[k] = 1.0f;
                log_omegas[k] = 0.0f;
            } else {
                omegas[k] = om;
                log_omegas[k] = logf(om);
            }
        }
    }

    for (uint32_t b = c0; b < c1; b++) {
        const float *cfg = w->cell_eis + (size_t)b * BM_BATTERY_EIS_CFG_STRIDE;
        uint32_t cfl = 0u;
        for (uint32_t i = 0u; i < 8u; i++) {
            if (!isfinite(cfg[i])) cfl |= BAT_ST_NONFINITE;
        }
        if ((cfl & BAT_ST_NONFINITE) != 0u) {
            loc_fl |= cfl;
            continue;
        }
        const float r0 = cfg[0], r_ct = cfg[1], q_dl = cfg[2], alpha = cfg[3];
        const float r_w = cfg[4], tau_w = cfg[5], r_ion = cfg[6], l_ind = cfg[7];
        if (r0 < 0.0f || r_ct <= 0.0f || q_dl < 0.0f || alpha <= 0.0f ||
            alpha > 1.0f || r_w < 0.0f || tau_w < 0.0f ||
            (r_w > 0.0f && tau_w <= 0.0f) || r_ion < 0.0f || l_ind < 0.0f) {
            loc_fl |= BAT_ST_RANGE;
            continue;
        }
        if ((loc_fl & (BAT_ST_NONFINITE | BAT_ST_RANGE)) != 0u) continue;

        const float ang = BAT_HALF_PI_F * alpha;
        const float c_ang = (alpha == 1.0f) ? 0.0f : cosf(ang);
        const float s_ang = (alpha == 1.0f) ? 1.0f : sinf(ang);

        float *zr = w->z_re + (size_t)b * nf;
        float *zi = w->z_im + (size_t)b * nf;

        float z_re_hf = 0.0f, z_re_lf = 0.0f;
        float f_max_v = -1.0f, f_min_v = FLT_MAX;
        float z_im_min = FLT_MAX, f_peak = w->freq_hz[0];
        float z_mag_max = 0.0f, ph_min = FLT_MAX;

        for (uint32_t k = 0u; k < nf; k++) {
            const float fk = w->freq_hz[k];
            const float om = omegas[k];
            if ((r_w > 0.0f && !isfinite(om * tau_w)) ||
                (l_ind > 0.0f && !isfinite(om * l_ind))) {
                loc_fl |= BAT_ST_RANGE;
                break;
            }
            cpx_f z = eis_eval_point(om, log_omegas[k], r0, r_ct, q_dl, alpha,
                                     c_ang, s_ang, r_w, tau_w, r_ion, l_ind,
                                     p->model, blocking);
            if (!isfinite(z.re) || !isfinite(z.im)) {
                loc_fl |= BAT_ST_RANGE;
                break;
            }
            zr[k] = z.re;
            zi[k] = z.im;
            float mag = hypotf(z.re, z.im);
            float ph = atan2f(z.im, z.re);
            if (fk > f_max_v) {
                f_max_v = fk;
                z_re_hf = z.re;
            }
            if (fk < f_min_v) {
                f_min_v = fk;
                z_re_lf = z.re;
            }
            if (z.im < z_im_min) {
                z_im_min = z.im;
                f_peak = fk;
            }
            if (mag > z_mag_max) z_mag_max = mag;
            if (ph < ph_min) ph_min = ph;
            ssq_add_d(&sc, &ss, (double)mag);
            if ((double)mag > pk) pk = (double)mag;
        }
        if ((loc_fl & (BAT_ST_NONFINITE | BAT_ST_RANGE)) != 0u) continue;

        // Optional Kramers-Kronig residual via Cauchy principal-value quadrature
        float kk_res = 0.0f;
        if (do_kk && nf >= 4u) {
            double num = 0.0, den = 0.0;
            for (uint32_t k = 1u; k + 1u < nf; k++) {
                double wk = (double)omegas[k];
                double zrk = (double)zr[k];
                double dlog_k = log((double)omegas[k + 1u] / (double)omegas[k - 1u]);
                double dzdu = (fabs(dlog_k) > 1e-30)
                                  ? (((double)zr[k + 1u] - (double)zr[k - 1u]) / dlog_k)
                                  : 0.0;
                double integral = 0.0;
                for (uint32_t m = 0u; m + 1u < nf; m++) {
                    double w0 = (double)omegas[m], w1 = (double)omegas[m + 1u];
                    double du = log(w1 / w0);
                    if (fabs(du) <= 1e-30) continue;
                    double dw0 = w0 * w0 - wk * wk;
                    double dw1 = w1 * w1 - wk * wk;
                    double g0 = (m == k || fabs(dw0) <= 1e-30 * wk * wk)
                                    ? (0.5 * dzdu / wk)
                                    : ((((double)zr[m] - zrk) * w0) / dw0);
                    double g1 = (m + 1u == k || fabs(dw1) <= 1e-30 * wk * wk)
                                    ? (0.5 * dzdu / wk)
                                    : ((((double)zr[m + 1u] - zrk) * w1) / dw1);
                    integral += 0.5 * (g0 + g1) * du;
                }
                double zi_kk = (2.0 * wk / BAT_PI) * integral;
                double diff = zi_kk - (double)zi[k];
                num += diff * diff;
                den += (double)zr[k] * (double)zr[k] + (double)zi[k] * (double)zi[k];
            }
            kk_res = (den > 1e-24 && isfinite(num) && isfinite(den))
                         ? (float)sqrt(num / den)
                         : 0.0f;
            if (!isfinite(kk_res)) kk_res = 0.0f;
        }

        if (w->features != NULL) {
            float *fr = w->features + (size_t)b * BM_BATTERY_EIS_FEAT_STRIDE;
            fr[0] = z_re_hf;
            fr[1] = z_re_lf;
            fr[2] = z_im_min;
            fr[3] = f_peak;
            fr[4] = z_mag_max;
            fr[5] = ph_min;
            fr[6] = z_re_lf - z_re_hf;
            fr[7] = kk_res;
        }
        tot += (double)z_re_lf;
        aux += (double)(-z_im_min);
    }

    if (loc_fl != 0u) {
        atomic_fetch_or_explicit(&w->err_flags, loc_fl, memory_order_relaxed);
    }
    w->tot_part[tid] = tot;
    w->aux_part[tid] = aux;
    w->sc_part[tid] = sc;
    w->ss_part[tid] = ss;
    w->pk_part[tid] = pk;
}

BAT_HIDDEN bm_status bm_battery_cpu_eis_range(
    const float *cell_eis_in, const float *freq_hz_in, float *z_re_out,
    float *z_im_out, float *features_out, const bm_battery_eis_params *params,
    uint32_t b0, uint32_t b1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out)
{
    if (b0 >= b1) {
        if (tot_out) *tot_out = 0.0;
        if (aux_out) *aux_out = 0.0;
        if (sc_out) *sc_out = 0.0;
        if (ss_out) *ss_out = 0.0;
        if (pk_out) *pk_out = 0.0;
        return BM_OK;
    }
    uint32_t nb = b1 - b0;
    uint32_t parts = resolve_threads(params->threads, nb, 8u);
    eis_work w;
    memset(&w, 0, sizeof w);
    w.cell_eis = cell_eis_in;
    w.freq_hz = freq_hz_in;
    w.z_re = z_re_out;
    w.z_im = z_im_out;
    w.features = features_out;
    w.params = params;
    w.b0 = b0;
    w.b1 = b1;
    w.parts = parts;
    atomic_init(&w.err_flags, 0u);
    if (parts == 1u) eis_worker(&w, 0u);
    else bm_sme_pool_run(eis_worker, &w, parts);

    bm_status st =
        flags_to_status(atomic_load_explicit(&w.err_flags, memory_order_relaxed));
    if (st != BM_OK) return st;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t t = 0u; t < parts; t++) {
        tot += w.tot_part[t];
        aux += w.aux_part[t];
        ssq_merge_d(&sc, &ss, w.sc_part[t], w.ss_part[t]);
        if (w.pk_part[t] > pk) pk = w.pk_part[t];
    }
    if (tot_out) *tot_out = tot;
    if (aux_out) *aux_out = aux;
    if (sc_out) *sc_out = sc;
    if (ss_out) *ss_out = ss;
    if (pk_out) *pk_out = pk;
    return BM_OK;
}

bm_status bm_cpu_battery_eis_f32(const float *cell_eis_in,
                                 const float *freq_hz_in, float *z_re_out,
                                 float *z_im_out, float *features_out,
                                 const bm_battery_eis_params *params,
                                 bm_battery_info *info)
{
    bm_status st = bm_battery_eis_params_check(params);
    if (st != BM_OK) return st;
    if (cell_eis_in == NULL || freq_hz_in == NULL || z_re_out == NULL ||
        z_im_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint64_t B = params->batch, Nf = params->n_freqs;
    const size_t sz_cfg = (size_t)(B * BM_BATTERY_EIS_CFG_STRIDE * 4ull);
    const size_t sz_f = (size_t)(Nf * 4ull);
    const size_t sz_z = (size_t)(B * Nf * 4ull);
    const size_t sz_ft = (size_t)(B * BM_BATTERY_EIS_FEAT_STRIDE * 4ull);

    bat_ptr_range ins[2] = {{cell_eis_in, sz_cfg}, {freq_hz_in, sz_f}};
    bat_ptr_range outs[3] = {
        {z_re_out, sz_z},
        {z_im_out, sz_z},
        {features_out, features_out ? sz_ft : 0u}};
    if (check_cpu_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_battery_cpu_eis_range(cell_eis_in, freq_hz_in, z_re_out, z_im_out,
                                  features_out, params, 0u, params->batch, &tot,
                                  &aux, &sc, &ss, &pk);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->iters_used = params->n_freqs;
        info->aux_count = params->n_freqs;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms_d(sc, ss, (size_t)(B * Nf));
        info->output_peak = pk;
    }
    return st;
}

// ===========================================================================
// PILLAR 4: Batched Calendar & Cycle Aging (SEI Growth & Lithium Plating)
// ===========================================================================

typedef struct aging_work {
    const float *cell_aging;
    float *state_out;
    float *soh_trace_out;
    const bm_battery_aging_params *params;
    uint32_t b0, b1, parts;
    _Atomic uint32_t err_flags;
    _Atomic uint32_t eol_count;
    double tot_part[BM_BATTERY_MAX_THREADS];
    double aux_part[BM_BATTERY_MAX_THREADS];
    double sc_part[BM_BATTERY_MAX_THREADS];
    double ss_part[BM_BATTERY_MAX_THREADS];
    double pk_part[BM_BATTERY_MAX_THREADS];
} aging_work;

static void aging_worker(void *ctx, uint32_t tid)
{
    aging_work *w = (aging_work *)ctx;
    const bm_battery_aging_params *p = w->params;
    const uint32_t nb = w->b1 - w->b0;
    const uint32_t c0 = w->b0 + (uint32_t)(((uint64_t)nb * tid) / w->parts);
    const uint32_t c1 = w->b0 + (uint32_t)(((uint64_t)nb * (tid + 1u)) / w->parts);
    if (c0 >= c1) return;

    const uint32_t nc = p->n_cycles;
    const uint32_t stride = p->sample_stride;
    const uint32_t n_samp = (stride > 0u) ? ((nc + stride - 1u) / stride) : 0u;
    const float t_ref = p->t_ref == 0.0f ? 298.15f : p->t_ref;
    const float eol_soh = p->eol_soh == 0.0f ? 0.80f : p->eol_soh;
    const float inv_tref = 1.0f / t_ref;
    const float ea_sei_r = p->ea_sei / BAT_R_CONST_F;
    const float ea_pl_r = p->ea_pl / BAT_R_CONST_F;

    uint32_t loc_fl = 0u, loc_eol = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    for (uint32_t b = c0; b < c1; b++) {
        // 4-wide NEON fast path across 4 independent aging cells (stride == 0)
        if (stride == 0u && b + 4u <= c1 &&
            (loc_fl & (BAT_ST_NONFINITE | BAT_ST_RANGE)) == 0u) {
            int ok4 = 1;
            float l0a[4], q0a[4], r0a[4], llima[4], twok[4], consa[4];
            float cchga[4], dlama[4], plpa[4], plfrt[4], r0sa[4], iq0a[4];
            for (uint32_t ln = 0u; ln < 4u; ln++) {
                const float *cf =
                    w->cell_aging + (size_t)(b + ln) * BM_BATTERY_AGING_CFG_STRIDE;
                uint32_t cfl = 0u;
                for (uint32_t i = 0u; i < BM_BATTERY_AGING_CFG_STRIDE; i++) {
                    if (!isfinite(cf[i])) cfl |= BAT_ST_NONFINITE;
                }
                if ((cfl & BAT_ST_NONFINITE) != 0u) {
                    loc_fl |= cfl;
                    ok4 = 0;
                    continue;
                }
                float l0 = cf[0], q0 = cf[1], r0 = cf[2], temp = cf[3];
                float c_chg = cf[4], c_dis = cf[5], dod = cf[6], soc_avg = cf[7];
                float dt_cyc = cf[8], l_lim = cf[9], eta_sei = cf[10], km = cf[11];
                if (l0 < 0.0f || q0 <= 0.0f || r0 < 0.0f || temp <= 0.0f ||
                    c_chg < 0.0f || c_dis < 0.0f || dod < 0.0f || dod > 1.0f ||
                    soc_avg < 0.0f || soc_avg > 1.0f || dt_cyc <= 0.0f ||
                    l_lim < 0.0f || km <= 0.0f) {
                    loc_fl |= BAT_ST_RANGE;
                    ok4 = 0;
                    continue;
                }
                float d_inv_t = (1.0f / temp) - inv_tref;
                float es = -ea_sei_r * d_inv_t -
                           (p->alpha_sei * BAT_F_CONST_F * eta_sei) /
                               (BAT_R_CONST_F * temp);
                float ep = -ea_pl_r * d_inv_t;
                if (!isfinite(es) || es > 85.0f || !isfinite(ep) || ep > 85.0f) {
                    loc_fl |= BAT_ST_RANGE;
                    ok4 = 0;
                    continue;
                }
                float keff = p->k_sei_ref * km * expf(es);
                float tk = 2.0f * keff * dt_cyc;
                float co = p->c_pl_crit * expf(ep);
                if (!isfinite(keff) || !isfinite(tk) || !isfinite(co)) {
                    loc_fl |= BAT_ST_RANGE;
                    ok4 = 0;
                    continue;
                }
                const float c_sum = c_chg + c_dis;
                const float t_chg = (c_chg > 0.0f && dod > 0.0f) ? (dod * 3600.0f / c_chg) : 0.0f;
                const float d_lam = p->k_lam * powf(dod, 1.5f) * c_sum *
                                    (1.0f + 0.2f * soc_avg);
                const float pl_p = p->k_pl_ref * t_chg;
                const float pl_f = (0.5f * BAT_F_CONST_F) / (BAT_R_CONST_F * temp);
                if (!isfinite(c_sum) || !isfinite(t_chg) || !isfinite(d_lam) ||
                    !isfinite(pl_p) || !isfinite(pl_f)) {
                    loc_fl |= BAT_ST_RANGE;
                    ok4 = 0;
                    continue;
                }
                l0a[ln] = l0; q0a[ln] = q0; r0a[ln] = r0; llima[ln] = l_lim;
                twok[ln] = tk; consa[ln] = co; cchga[ln] = c_chg;
                dlama[ln] = d_lam;
                plpa[ln] = pl_p;
                plfrt[ln] = pl_f;
                r0sa[ln] = r0 > 1.0e-6f ? r0 : 1.0e-6f;
                iq0a[ln] = (q0 >= 1.0e-36f && q0 <= 1.0e36f) ? (1.0f / q0) : 0.0f;
            }
            if (ok4) {
                int fast_sq = 1, fast_q0 = 1;
                for (uint32_t ln = 0u; ln < 4u; ln++) {
                    float u0 = l0a[ln] + llima[ln];
                    float u_est = u0 + sqrtf((float)nc * twok[ln]);
                    if (!isfinite(u_est) || u_est > 1.0e16f || twok[ln] > 1.0e32f ||
                        ((u0 > 0.0f && u0 < 1.0e-18f) && twok[ln] < 1.0e-36f) ||
                        (u0 == 0.0f && twok[ln] > 0.0f && twok[ln] < 1.0e-36f)) {
                        fast_sq = 0;
                    }
                    if (iq0a[ln] == 0.0f) fast_q0 = 0;
                }
                float32x4_t vl0 = vld1q_f32(l0a), vq0 = vld1q_f32(q0a);
                float32x4_t vr0 = vld1q_f32(r0a), vllim = vld1q_f32(llima);
                float32x4_t v2k = vld1q_f32(twok), vcons = vld1q_f32(consa);
                float32x4_t vcchg = vld1q_f32(cchga), vdlam = vld1q_f32(dlama);
                float32x4_t vplp = vld1q_f32(plpa), vplfrt = vld1q_f32(plfrt);
                float32x4_t vr0s = vld1q_f32(r0sa), viq0 = vld1q_f32(iq0a);
                float32x4_t vs2k = vsqrtq_f32(v2k);
                float32x4_t vl = vl0, vqpl = vdupq_n_f32(0.0f);
                float32x4_t vlam = vdupq_n_f32(0.0f), vsoh = vdupq_n_f32(1.0f);
                float32x4_t vrint = vr0, veol = vdupq_n_f32(0.0f);
                float32x4_t vzero = vdupq_n_f32(0.0f), vone = vdupq_n_f32(1.0f);
                float32x4_t v02 = vdupq_n_f32(0.2f), v099 = vdupq_n_f32(0.99f);
                float32x4_t v05 = vdupq_n_f32(0.5f), v005 = vdupq_n_f32(0.05f);
                float32x4_t v025 = vdupq_n_f32(0.25f), v20 = vdupq_n_f32(20.0f);
                float32x4_t vscap = vdupq_n_f32(p->sei_cap_factor);
                float32x4_t vsres = vdupq_n_f32(p->sei_res_factor);
                float32x4_t veol_thr = vdupq_n_f32(eol_soh);
                int has_pl = (vmaxvq_f32(vplp) > 0.0f);

                for (uint32_t c = 0u; c < nc; c++) {
                    float32x4_t u = vaddq_f32(vl, vllim);
                    float32x4_t sq;
                    if (fast_sq) {
                        sq = vsqrtq_f32(vfmaq_f32(v2k, u, u));
                    } else {
                        float32x4_t vm = vmaxq_f32(u, vs2k);
                        uint32x4_t mpos = vcgtq_f32(vm, vzero);
                        float32x4_t vms = vbslq_f32(mpos, vm, vone);
                        float32x4_t su = vdivq_f32(u, vms);
                        float32x4_t sk = vdivq_f32(vs2k, vms);
                        sq = vbslq_f32(mpos,
                                       vmulq_f32(vm, vsqrtq_f32(vfmaq_f32(vmulq_f32(su, su), sk, sk))),
                                       vzero);
                    }
                    float32x4_t den = vaddq_f32(sq, u);
                    uint32x4_t pos = vcgtq_f32(den, vzero);
                    float32x4_t dl = vbslq_f32(pos, vdivq_f32(v2k, vbslq_f32(pos, den, vone)), vzero);
                    vl = vaddq_f32(vl, dl);

                    if (has_pl) {
                        float32x4_t af = vmaxq_f32(vsubq_f32(vone, vlam), v02);
                        float32x4_t ceff = vdivq_f32(vcchg, af);
                        float32x4_t rmult = vfmaq_f32(vone, v05, vsubq_f32(vdivq_f32(vrint, vr0s), vone));
                        float32x4_t etapl = vmulq_f32(v005, vfmsq_f32(vcons, ceff, rmult));
                        uint32x4_t neg = vandq_u32(vcltq_f32(etapl, vzero), vcgtq_f32(vplp, vzero));
                        if (vmaxvq_u32(neg) != 0u) {
                            float32x4_t arg = vminq_f32(vmulq_f32(vnegq_f32(vplfrt), etapl), v20);
                            arg = vmaxq_f32(arg, vzero);
                            float32x4_t dq = vmulq_f32(vplp, neon_expm1f4_pos(arg));
                            vqpl = vaddq_f32(vqpl, vbslq_f32(neg, dq, vzero));
                        }
                    }

                    vlam = vminq_f32(vaddq_f32(vlam, vdlam), v099);
                    float32x4_t dl_tot = vsubq_f32(vl, vl0);
                    float32x4_t qsei = vmulq_f32(vscap, dl_tot);
                    float32x4_t qtot = vaddq_f32(qsei, vqpl);
                    float32x4_t lli_raw = fast_q0 ? vmulq_f32(qtot, viq0) : vdivq_f32(qtot, vq0);
                    float32x4_t lli = vminq_f32(lli_raw, vone);
                    float32x4_t capf = vmaxq_f32(vminq_f32(vsubq_f32(vone, lli), vsubq_f32(vone, vlam)), vzero);
                    float32x4_t prev_soh = vsoh;
                    vsoh = capf;
                    vrint = vfmaq_f32(vfmaq_f32(vr0, vsres, dl_tot), v025, vmulq_f32(vr0, vlam));

                    uint32x4_t hit = vandq_u32(vceqq_f32(veol, vzero), vcleq_f32(vsoh, veol_thr));
                    if (vmaxvq_u32(hit) != 0u) {
                        float32x4_t dsoh = vsubq_f32(prev_soh, vsoh);
                        uint32x4_t gt = vcgtq_f32(dsoh, vzero);
                        float32x4_t frac = vbslq_f32(gt,
                            vdivq_f32(vsubq_f32(prev_soh, veol_thr), vbslq_f32(gt, dsoh, vone)),
                            vone);
                        veol = vbslq_f32(hit, vaddq_f32(vdupq_n_f32((float)c), frac), veol);
                    }
                }
                float32x4_t qsei = vmulq_f32(vscap, vsubq_f32(vl, vl0));
                float32x4_t qtot = vaddq_f32(qsei, vqpl);
                float32x4_t lli_raw = fast_q0 ? vmulq_f32(qtot, viq0) : vdivq_f32(qtot, vq0);
                float32x4_t lli = vminq_f32(lli_raw, vone);
                float32x4_t qrem = vmulq_f32(vq0, vsoh);
                if (!neon_vec4_all_finite(vl) || !neon_vec4_all_finite(vsoh) ||
                    !neon_vec4_all_finite(vrint) || !neon_vec4_all_finite(vqpl) ||
                    !neon_vec4_all_finite(qtot) || !neon_vec4_all_finite(qrem)) {
                    loc_fl |= BAT_ST_NONFINITE;
                } else {
                    float la[4], soha[4], qra[4], ria[4], llia[4], lama[4], qpa[4], eola[4];
                    vst1q_f32(la, vl); vst1q_f32(soha, vsoh); vst1q_f32(qra, qrem);
                    vst1q_f32(ria, vrint); vst1q_f32(llia, lli); vst1q_f32(lama, vlam);
                    vst1q_f32(qpa, vqpl); vst1q_f32(eola, veol);
                    for (uint32_t ln = 0u; ln < 4u; ln++) {
                        if (eola[ln] > 0.0f) loc_eol++;
                        float *sr = w->state_out +
                                    (size_t)(b + ln) * BM_BATTERY_AGING_STATE_STRIDE;
                        sr[0] = la[ln]; sr[1] = soha[ln]; sr[2] = qra[ln];
                        sr[3] = ria[ln]; sr[4] = llia[ln]; sr[5] = lama[ln];
                        sr[6] = qpa[ln]; sr[7] = eola[ln];
                        tot += (double)soha[ln];
                        aux += (double)ria[ln];
                        ssq_add_d(&sc, &ss, (double)soha[ln]);
                        if ((double)soha[ln] > pk) pk = (double)soha[ln];
                    }
                }
            }
            b += 3u;
            continue;
        }
        const float *cfg = w->cell_aging + (size_t)b * BM_BATTERY_AGING_CFG_STRIDE;
        uint32_t cfl = 0u;
        for (uint32_t i = 0u; i < BM_BATTERY_AGING_CFG_STRIDE; i++) {
            if (!isfinite(cfg[i])) cfl |= BAT_ST_NONFINITE;
        }
        if ((cfl & BAT_ST_NONFINITE) != 0u) {
            loc_fl |= cfl;
            continue;
        }
        const float l0 = cfg[0], q0 = cfg[1], r0 = cfg[2], temp = cfg[3];
        const float c_chg = cfg[4], c_dis = cfg[5], dod = cfg[6], soc_avg = cfg[7];
        const float dt_cyc = cfg[8], l_lim = cfg[9], eta_sei = cfg[10], km = cfg[11];

        if (l0 < 0.0f || q0 <= 0.0f || r0 < 0.0f || temp <= 0.0f ||
            c_chg < 0.0f || c_dis < 0.0f || dod < 0.0f || dod > 1.0f ||
            soc_avg < 0.0f || soc_avg > 1.0f || dt_cyc <= 0.0f ||
            l_lim < 0.0f || km <= 0.0f) {
            loc_fl |= BAT_ST_RANGE;
            continue;
        }

        // Derived Arrhenius & Tafel exponents (consistent CPU/GPU overflow check)
        const float inv_t = 1.0f / temp;
        const float d_inv_t = inv_t - inv_tref;
        const float exp_sei_arg = -ea_sei_r * d_inv_t -
                                  (p->alpha_sei * BAT_F_CONST_F * eta_sei) /
                                      (BAT_R_CONST_F * temp);
        const float exp_pl_arg = -ea_pl_r * d_inv_t;
        if (!isfinite(exp_sei_arg) || exp_sei_arg > 85.0f ||
            !isfinite(exp_pl_arg) || exp_pl_arg > 85.0f) {
            loc_fl |= BAT_ST_RANGE;
            continue;
        }
        const float k_eff = p->k_sei_ref * km * expf(exp_sei_arg);
        const float two_k_dt = 2.0f * k_eff * dt_cyc;
        const float c_onset = p->c_pl_crit * expf(exp_pl_arg);
        if (!isfinite(k_eff) || !isfinite(two_k_dt) || !isfinite(c_onset)) {
            loc_fl |= BAT_ST_RANGE;
            continue;
        }
        if ((loc_fl & (BAT_ST_NONFINITE | BAT_ST_RANGE)) != 0u) continue;

        const float c_sum = c_chg + c_dis;
        const float t_chg = (c_chg > 0.0f && dod > 0.0f) ? (dod * 3600.0f / c_chg) : 0.0f;
        const float d_lam_step =
            p->k_lam * powf(dod, 1.5f) * c_sum * (1.0f + 0.2f * soc_avg);
        const float pl_pref = p->k_pl_ref * t_chg;
        const float pl_f_rt = (0.5f * BAT_F_CONST_F) / (BAT_R_CONST_F * temp);
        if (!isfinite(c_sum) || !isfinite(t_chg) || !isfinite(d_lam_step) ||
            !isfinite(pl_pref) || !isfinite(pl_f_rt)) {
            loc_fl |= BAT_ST_RANGE;
            continue;
        }
        const float r0_safe = r0 > 1.0e-6f ? r0 : 1.0e-6f;
        const int fast_q0 = (q0 >= 1.0e-36f && q0 <= 1.0e36f);
        const float inv_q0 = fast_q0 ? (1.0f / q0) : 0.0f;
        const float s2k = sqrtf(two_k_dt);
        const float u_init = l0 + l_lim;
        const float u_est = u_init + sqrtf((float)nc * two_k_dt);
        const int fast_sq = isfinite(u_est) && u_est <= 1.0e16f && two_k_dt <= 1.0e32f &&
                            !((u_init > 0.0f && u_init < 1.0e-18f) && two_k_dt < 1.0e-36f) &&
                            !(u_init == 0.0f && two_k_dt > 0.0f && two_k_dt < 1.0e-36f);

        float l_sei = l0;
        float q_pl = 0.0f;
        float lam = 0.0f;
        float soh = 1.0f;
        float r_int = r0;
        float eol_cyc = 0.0f;
        float *tr = (w->soh_trace_out != NULL && stride > 0u)
                        ? (w->soh_trace_out + (size_t)b * n_samp)
                        : NULL;

        for (uint32_t c = 0u; c < nc; c++) {
            // Exact cancellation-free analytical sub-step for dL/dt = k_eff / (L + L_lim)
            float u = l_sei + l_lim;
            float sq = fast_sq ? sqrtf(u * u + two_k_dt) : hypotf(u, s2k);
            float dl = (sq + u > 0.0f) ? (two_k_dt / (sq + u)) : 0.0f;
            l_sei += dl;

            // Lithium plating under cold high-rate charging (eta_pl < 0)
            if (pl_pref > 0.0f) {
                float active_frac = (1.0f - lam) > 0.2f ? (1.0f - lam) : 0.2f;
                float c_eff = c_chg / active_frac;
                float r_mult = 1.0f + 0.5f * (r_int / r0_safe - 1.0f);
                float eta_pl = 0.05f * (c_onset - c_eff * r_mult);
                if (eta_pl < 0.0f) {
                    float arg = -pl_f_rt * eta_pl;
                    if (arg > 20.0f) arg = 20.0f;
                    q_pl += pl_pref * expm1f(arg);
                }
            }

            // Mechanical LAM + coupled LLI, SoH, R_int
            lam += d_lam_step;
            if (lam > 0.99f) lam = 0.99f;
            float q_sei = p->sei_cap_factor * (l_sei - l0);
            float q_tot = q_sei + q_pl;
            float lli = fast_q0 ? (q_tot * inv_q0) : (q_tot / q0);
            if (lli > 1.0f) lli = 1.0f;
            float cap_frac = (1.0f - lli) < (1.0f - lam) ? (1.0f - lli) : (1.0f - lam);
            if (cap_frac < 0.0f) cap_frac = 0.0f;
            float prev_soh = soh;
            soh = cap_frac;
            r_int = r0 + p->sei_res_factor * (l_sei - l0) + 0.25f * r0 * lam;

            if (eol_cyc == 0.0f && soh <= eol_soh) {
                float frac = (prev_soh > soh)
                                 ? ((prev_soh - eol_soh) / (prev_soh - soh))
                                 : 1.0f;
                eol_cyc = (float)c + frac;
            }
            if (tr != NULL && (c % stride) == 0u) {
                tr[c / stride] = soh;
            }
        }

        float q_sei_fin = p->sei_cap_factor * (l_sei - l0);
        float q_tot_fin = q_sei_fin + q_pl;
        float lli_fin = fast_q0 ? (q_tot_fin * inv_q0) : (q_tot_fin / q0);
        if (lli_fin > 1.0f) lli_fin = 1.0f;
        float q_rem = q0 * soh;
        if (!isfinite(l_sei) || !isfinite(soh) || !isfinite(r_int) ||
            !isfinite(q_pl) || !isfinite(q_tot_fin) || !isfinite(q_rem)) {
            loc_fl |= BAT_ST_NONFINITE;
            continue;
        }
        if (eol_cyc > 0.0f) loc_eol++;

        float *sr = w->state_out + (size_t)b * BM_BATTERY_AGING_STATE_STRIDE;
        sr[0] = l_sei;
        sr[1] = soh;
        sr[2] = q_rem;
        sr[3] = r_int;
        sr[4] = lli_fin;
        sr[5] = lam;
        sr[6] = q_pl;
        sr[7] = eol_cyc;
        tot += (double)soh;
        aux += (double)r_int;
        ssq_add_d(&sc, &ss, (double)soh);
        if ((double)soh > pk) pk = (double)soh;
    }

    if (loc_fl != 0u) {
        atomic_fetch_or_explicit(&w->err_flags, loc_fl, memory_order_relaxed);
    }
    if (loc_eol > 0u) {
        atomic_fetch_add_explicit(&w->eol_count, loc_eol, memory_order_relaxed);
    }
    w->tot_part[tid] = tot;
    w->aux_part[tid] = aux;
    w->sc_part[tid] = sc;
    w->ss_part[tid] = ss;
    w->pk_part[tid] = pk;
}

BAT_HIDDEN bm_status bm_battery_cpu_aging_range(
    const float *cell_aging_in, float *state_out, float *soh_trace_out,
    const bm_battery_aging_params *params, uint32_t b0, uint32_t b1,
    uint32_t *eol_cnt_out, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out)
{
    if (b0 >= b1) {
        if (eol_cnt_out) *eol_cnt_out = 0u;
        if (tot_out) *tot_out = 0.0;
        if (aux_out) *aux_out = 0.0;
        if (sc_out) *sc_out = 0.0;
        if (ss_out) *ss_out = 0.0;
        if (pk_out) *pk_out = 0.0;
        return BM_OK;
    }
    uint32_t nb = b1 - b0;
    uint32_t parts = resolve_threads(params->threads, nb, 4u);
    aging_work w;
    memset(&w, 0, sizeof w);
    w.cell_aging = cell_aging_in;
    w.state_out = state_out;
    w.soh_trace_out = soh_trace_out;
    w.params = params;
    w.b0 = b0;
    w.b1 = b1;
    w.parts = parts;
    atomic_init(&w.err_flags, 0u);
    atomic_init(&w.eol_count, 0u);
    if (parts == 1u) aging_worker(&w, 0u);
    else bm_sme_pool_run(aging_worker, &w, parts);

    bm_status st =
        flags_to_status(atomic_load_explicit(&w.err_flags, memory_order_relaxed));
    if (st != BM_OK) return st;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t t = 0u; t < parts; t++) {
        tot += w.tot_part[t];
        aux += w.aux_part[t];
        ssq_merge_d(&sc, &ss, w.sc_part[t], w.ss_part[t]);
        if (w.pk_part[t] > pk) pk = w.pk_part[t];
    }
    if (eol_cnt_out) *eol_cnt_out = atomic_load_explicit(&w.eol_count, memory_order_relaxed);
    if (tot_out) *tot_out = tot;
    if (aux_out) *aux_out = aux;
    if (sc_out) *sc_out = sc;
    if (ss_out) *ss_out = ss;
    if (pk_out) *pk_out = pk;
    return BM_OK;
}

bm_status bm_cpu_battery_aging_f32(const float *cell_aging_in, float *state_out,
                                   float *soh_trace_out,
                                   const bm_battery_aging_params *params,
                                   bm_battery_info *info)
{
    bm_status st = bm_battery_aging_params_check(params);
    if (st != BM_OK) return st;
    if (cell_aging_in == NULL || state_out == NULL) return BM_ERR_ARG;
    if (params->sample_stride == 0u && soh_trace_out != NULL) return BM_ERR_ARG;
    const uint64_t B = params->batch;
    const uint64_t n_samp =
        params->sample_stride > 0u
            ? ((uint64_t)params->n_cycles + params->sample_stride - 1ull) /
                  params->sample_stride
            : 0ull;
    const size_t sz_in = (size_t)(B * BM_BATTERY_AGING_CFG_STRIDE * 4ull);
    const size_t sz_st = (size_t)(B * BM_BATTERY_AGING_STATE_STRIDE * 4ull);
    const size_t sz_tr = (size_t)(B * n_samp * 4ull);

    bat_ptr_range ins[1] = {{cell_aging_in, sz_in}};
    bat_ptr_range outs[2] = {
        {state_out, sz_st}, {soh_trace_out, soh_trace_out ? sz_tr : 0u}};
    if (check_cpu_overlaps(outs, 2u, ins, 1u)) return BM_ERR_ARG;

    uint32_t eol_cnt = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_battery_cpu_aging_range(cell_aging_in, state_out, soh_trace_out,
                                    params, 0u, params->batch, &eol_cnt, &tot,
                                    &aux, &sc, &ss, &pk);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->iters_used = params->n_cycles;
        info->aux_count = eol_cnt;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms_d(sc, ss, (size_t)B);
        info->output_peak = pk;
    }
    return st;
}

// ===========================================================================
// PILLAR 5: 3D Electro-Thermal Pack & 4-Stage Arrhenius Thermal Runaway
// ===========================================================================

typedef struct adi_line_thom {
    float sub[BM_BATTERY_THERMAL_MAX_DIM];
    float cp[BM_BATTERY_THERMAL_MAX_DIM];
    float inv_d[BM_BATTERY_THERMAL_MAX_DIM];
    uint32_t bc_lo, bc_hi;
    float beta_lo, beta_hi;
} adi_line_thom;

static int adi_prefactor_1d(uint32_t n, float alpha, uint32_t bc_lo,
                            uint32_t bc_hi, float beta_face, adi_line_thom *th)
{
    th->bc_lo = bc_lo;
    th->bc_hi = bc_hi;
    th->beta_lo = (bc_lo == BM_BATTERY_THERMAL_BC_CONVECTIVE) ? beta_face : 0.0f;
    th->beta_hi = (bc_hi == BM_BATTERY_THERMAL_BC_CONVECTIVE) ? beta_face : 0.0f;
    float prev = 0.0f;
    for (uint32_t i = 0u; i < n; i++) {
        float sub = 0.0f, diag = 1.0f, sup = 0.0f;
        if (i == 0u) {
            if (bc_lo == BM_BATTERY_THERMAL_BC_DIRICHLET) {
                diag = 1.0f;
            } else {
                diag = 1.0f + alpha + th->beta_lo;
                sup = -alpha;
            }
        } else if (i + 1u == n) {
            if (bc_hi == BM_BATTERY_THERMAL_BC_DIRICHLET) {
                diag = 1.0f;
            } else {
                sub = -alpha;
                diag = 1.0f + alpha + th->beta_hi;
            }
        } else {
            sub = -alpha;
            diag = 1.0f + 2.0f * alpha;
            sup = -alpha;
        }
        float den = diag - sub * prev;
        if (!isfinite(den) || den <= 0.0f) return 0;
        th->sub[i] = sub;
        th->inv_d[i] = 1.0f / den;
        prev = sup * th->inv_d[i];
        th->cp[i] = prev;
    }
    return 1;
}

typedef struct th3d_work {
    const bm_battery_thermal3d_params *params;
    const float *elec_in;
    float *t_cur;
    float *t_tmp;
    float *c_cur;
    float *q_exo_out;
    adi_line_thom thx, thy, thz;
    float dt, inv_rcp, rho_cp_inv_dt, h_dt_rcp, qu_dt_rcp, t_amb, t_run;
    float arrh_a[4], arrh_ea_r[4], arrh_dt[4];
    int record_q;
    uint32_t phase, parts;
    _Atomic uint32_t err_flags;
} th3d_work;

static void th3d_worker(void *ctx, uint32_t tid)
{
    th3d_work *w = (th3d_work *)ctx;
    const bm_battery_thermal3d_params *p = w->params;
    const uint32_t nx = p->nx, ny = p->ny, nz = p->nz;
    const size_t nxy = (size_t)nx * ny;

    if (w->phase == 0u) {
        // Phase 0: Fused 4-stage Arrhenius + Bernardi + Z-sweep ADI
        const uint32_t y0 = (uint32_t)(((uint64_t)ny * tid) / w->parts);
        const uint32_t y1 = (uint32_t)(((uint64_t)ny * (tid + 1u)) / w->parts);
        const int dir_x0 = p->bc_type[0] == BM_BATTERY_THERMAL_BC_DIRICHLET;
        const int dir_x1 = p->bc_type[1] == BM_BATTERY_THERMAL_BC_DIRICHLET;
        const int dir_y0 = p->bc_type[2] == BM_BATTERY_THERMAL_BC_DIRICHLET;
        const int dir_y1 = p->bc_type[3] == BM_BATTERY_THERMAL_BC_DIRICHLET;
        const int dir_z0 = p->bc_type[4] == BM_BATTERY_THERMAL_BC_DIRICHLET;
        const int dir_z1 = p->bc_type[5] == BM_BATTERY_THERMAL_BC_DIRICHLET;
        const adi_line_thom *tz = &w->thz;
        const float dt = w->dt;
        const float t_amb = w->t_amb;
        const float h_dt = w->h_dt_rcp;
        const float qu_dt = w->qu_dt_rcp;
        const float inv_rcp = w->inv_rcp;
        const float rho_cp_inv_dt = w->rho_cp_inv_dt;
        float zbuf[BM_BATTERY_THERMAL_MAX_DIM];

        for (uint32_t y = y0; y < y1; y++) {
            const int y_dir = (y == 0u && dir_y0) || (y + 1u == ny && dir_y1);
            for (uint32_t x = 0u; x < nx; x++) {
                const int xy_dir = y_dir || (x == 0u && dir_x0) ||
                                   (x + 1u == nx && dir_x1);
                for (uint32_t z = 0u; z < nz; z++) {
                    const size_t idx = (size_t)z * nxy + (size_t)y * nx + x;
                    const int is_dir = xy_dir || (z == 0u && dir_z0) ||
                                       (z + 1u == nz && dir_z1);
                    if (is_dir) {
                        zbuf[z] = t_amb;
                        if (w->record_q && w->q_exo_out != NULL) {
                            w->q_exo_out[idx] = 0.0f;
                        }
                        continue;
                    }
                    float t_val = w->t_cur[idx];
                    float t_pos = t_val > 1.0f ? t_val : 1.0f;
                    float *cr = w->c_cur + idx * 4u;
                    float dt_exo = 0.0f;
                    for (int s = 0; s < 4; s++) {
                        float cs = cr[s];
                        if (cs > 0.0f && w->arrh_a[s] > 0.0f) {
                            float ex = -w->arrh_ea_r[s] / t_pos;
                            float k = (ex < -85.0f) ? 0.0f : (w->arrh_a[s] * expf(ex));
                            float rate = (s == 2) ? (k * (1.0f - cs + 0.05f)) : k;
                            float dc = cs * one_minus_exp_neg_f32(rate * dt);
                            cr[s] = cs - dc;
                            dt_exo += w->arrh_dt[s] * dc;
                        }
                    }
                    float dt_elec = qu_dt;
                    if (w->elec_in != NULL) {
                        const float *el = w->elec_in + idx * 4u;
                        float q_e = el[0] * (el[1] - t_val * el[2]) + el[3];
                        dt_elec += q_e * dt * inv_rcp;
                    }
                    // Implicit volumetric convection: (T + dT_src + h_dt*T_amb)/(1 + h_dt)
                    float rhs = (t_val + dt_exo + dt_elec + h_dt * t_amb) /
                                (1.0f + h_dt);
                    if (z == 0u && tz->beta_lo > 0.0f) rhs += tz->beta_lo * t_amb;
                    if (z + 1u == nz && tz->beta_hi > 0.0f) rhs += tz->beta_hi * t_amb;
                    zbuf[z] = rhs;
                    if (w->record_q && w->q_exo_out != NULL) {
                        w->q_exo_out[idx] = dt_exo * rho_cp_inv_dt;
                    }
                }
                if (xy_dir) {
                    for (uint32_t z = 0u; z < nz; z++) {
                        w->t_tmp[(size_t)z * nxy + (size_t)y * nx + x] = t_amb;
                    }
                    continue;
                }
                zbuf[0] *= tz->inv_d[0];
                for (uint32_t z = 1u; z < nz; z++) {
                    zbuf[z] = (zbuf[z] - tz->sub[z] * zbuf[z - 1u]) * tz->inv_d[z];
                }
                for (uint32_t z = nz - 1u; z > 0u; z--) {
                    zbuf[z - 1u] -= tz->cp[z - 1u] * zbuf[z];
                }
                for (uint32_t z = 0u; z < nz; z++) {
                    w->t_tmp[(size_t)z * nxy + (size_t)y * nx + x] = zbuf[z];
                }
            }
        }
    } else if (w->phase == 1u) {
        // Phase 1: Y-sweep ADI (t_tmp -> t_cur)
        const uint32_t z0 = (uint32_t)(((uint64_t)nz * tid) / w->parts);
        const uint32_t z1 = (uint32_t)(((uint64_t)nz * (tid + 1u)) / w->parts);
        const adi_line_thom *ty = &w->thy;
        const float t_amb = w->t_amb;
        const int dir_x0 = p->bc_type[0] == BM_BATTERY_THERMAL_BC_DIRICHLET;
        const int dir_x1 = p->bc_type[1] == BM_BATTERY_THERMAL_BC_DIRICHLET;
        const int dir_z0 = p->bc_type[4] == BM_BATTERY_THERMAL_BC_DIRICHLET;
        const int dir_z1 = p->bc_type[5] == BM_BATTERY_THERMAL_BC_DIRICHLET;
        float ybuf[BM_BATTERY_THERMAL_MAX_DIM];

        for (uint32_t z = z0; z < z1; z++) {
            const int z_dir = (z == 0u && dir_z0) || (z + 1u == nz && dir_z1);
            for (uint32_t x = 0u; x < nx; x++) {
                const int xz_dir = z_dir || (x == 0u && dir_x0) ||
                                   (x + 1u == nx && dir_x1);
                if (xz_dir) {
                    for (uint32_t y = 0u; y < ny; y++) {
                        w->t_cur[(size_t)z * nxy + (size_t)y * nx + x] = t_amb;
                    }
                    continue;
                }
                for (uint32_t y = 0u; y < ny; y++) {
                    float v = w->t_tmp[(size_t)z * nxy + (size_t)y * nx + x];
                    if (y == 0u) {
                        if (ty->bc_lo == BM_BATTERY_THERMAL_BC_DIRICHLET) v = t_amb;
                        else if (ty->beta_lo > 0.0f) v += ty->beta_lo * t_amb;
                    }
                    if (y + 1u == ny) {
                        if (ty->bc_hi == BM_BATTERY_THERMAL_BC_DIRICHLET) v = t_amb;
                        else if (ty->beta_hi > 0.0f) v += ty->beta_hi * t_amb;
                    }
                    ybuf[y] = v;
                }
                ybuf[0] *= ty->inv_d[0];
                for (uint32_t y = 1u; y < ny; y++) {
                    ybuf[y] = (ybuf[y] - ty->sub[y] * ybuf[y - 1u]) * ty->inv_d[y];
                }
                for (uint32_t y = ny - 1u; y > 0u; y--) {
                    ybuf[y - 1u] -= ty->cp[y - 1u] * ybuf[y];
                }
                for (uint32_t y = 0u; y < ny; y++) {
                    w->t_cur[(size_t)z * nxy + (size_t)y * nx + x] = ybuf[y];
                }
            }
        }
    } else {
        // Phase 2: X-sweep ADI (t_cur -> t_cur in place per row)
        const uint32_t n_rows = ny * nz;
        const uint32_t r0 = (uint32_t)(((uint64_t)n_rows * tid) / w->parts);
        const uint32_t r1 = (uint32_t)(((uint64_t)n_rows * (tid + 1u)) / w->parts);
        const adi_line_thom *tx = &w->thx;
        const float t_amb = w->t_amb;
        const int dir_y0 = p->bc_type[2] == BM_BATTERY_THERMAL_BC_DIRICHLET;
        const int dir_y1 = p->bc_type[3] == BM_BATTERY_THERMAL_BC_DIRICHLET;
        const int dir_z0 = p->bc_type[4] == BM_BATTERY_THERMAL_BC_DIRICHLET;
        const int dir_z1 = p->bc_type[5] == BM_BATTERY_THERMAL_BC_DIRICHLET;

        for (uint32_t r = r0; r < r1; r++) {
            const uint32_t z = r / ny;
            const uint32_t y = r % ny;
            float *row = w->t_cur + (size_t)r * nx;
            if ((y == 0u && dir_y0) || (y + 1u == ny && dir_y1) ||
                (z == 0u && dir_z0) || (z + 1u == nz && dir_z1)) {
                for (uint32_t x = 0u; x < nx; x++) row[x] = t_amb;
                continue;
            }
            if (tx->bc_lo == BM_BATTERY_THERMAL_BC_DIRICHLET) row[0] = t_amb;
            else if (tx->beta_lo > 0.0f) row[0] += tx->beta_lo * t_amb;
            if (tx->bc_hi == BM_BATTERY_THERMAL_BC_DIRICHLET) row[nx - 1u] = t_amb;
            else if (tx->beta_hi > 0.0f) row[nx - 1u] += tx->beta_hi * t_amb;

            row[0] *= tx->inv_d[0];
            for (uint32_t x = 1u; x < nx; x++) {
                row[x] = (row[x] - tx->sub[x] * row[x - 1u]) * tx->inv_d[x];
            }
            for (uint32_t x = nx - 1u; x > 0u; x--) {
                row[x - 1u] -= tx->cp[x - 1u] * row[x];
            }
        }
    }
}

bm_status bm_cpu_battery_thermal3d_f32(const float *t_in,
                                       const float *c_react_in,
                                       const float *elec_in, float *t_out,
                                       float *c_react_out, float *q_exo_out,
                                       float *pack_summary_out,
                                       const bm_battery_thermal3d_params *params,
                                       bm_battery_info *info)
{
    bm_status st = bm_battery_thermal3d_params_check(params);
    if (st != BM_OK) return st;
    if (t_in == NULL || c_react_in == NULL || t_out == NULL ||
        c_react_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t n = (size_t)params->nx * params->ny * params->nz;
    const size_t sz_n = n * sizeof(float);
    const size_t sz_n4 = n * 4u * sizeof(float);
    const size_t sz_sum = BM_BATTERY_THERMAL_SUM_STRIDE * sizeof(float);

    bat_ptr_range ins[3] = {
        {t_in, sz_n}, {c_react_in, sz_n4}, {elec_in, elec_in ? sz_n4 : 0u}};
    bat_ptr_range outs[4] = {
        {t_out, sz_n},
        {c_react_out, sz_n4},
        {q_exo_out, q_exo_out ? sz_n : 0u},
        {pack_summary_out, pack_summary_out ? sz_sum : 0u},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;

    // Validate all inputs with strict NONFINITE > RANGE priority
    uint32_t fl = 0u;
    if (!check_all_finite_neon(t_in, n) ||
        !check_all_finite_neon(c_react_in, n * 4u) ||
        (elec_in != NULL && !check_all_finite_neon(elec_in, n * 4u))) {
        return BM_ERR_NONFINITE;
    }
    for (size_t i = 0u; i < n; i++) {
        if (t_in[i] <= 0.0f) {
            fl |= BAT_ST_RANGE;
            break;
        }
    }
    if (fl == 0u) {
        for (size_t i = 0u; i < n * 4u; i++) {
            float cv = c_react_in[i];
            if (cv < 0.0f || cv > 1.0f) {
                fl |= BAT_ST_RANGE;
                break;
            }
        }
    }
    if (fl != 0u) return flags_to_status(fl);

    const float rho = params->rho == 0.0f ? 2100.0f : params->rho;
    const float cp = params->cp == 0.0f ? 1000.0f : params->cp;
    const float kx = params->kx == 0.0f ? 20.0f : params->kx;
    const float ky = params->ky == 0.0f ? 20.0f : params->ky;
    const float kz = params->kz == 0.0f ? 1.5f : params->kz;
    const float t_amb = params->t_amb == 0.0f ? 298.15f : params->t_amb;
    const float t_run = params->t_runaway == 0.0f ? 450.0f : params->t_runaway;
    const float rcp = rho * cp;
    const float ax = (kx * params->dt) / (rcp * params->dx * params->dx);
    const float ay = (ky * params->dt) / (rcp * params->dy * params->dy);
    const float az = (kz * params->dt) / (rcp * params->dz * params->dz);
    const float bx = (params->h_face * params->dt) / (rcp * params->dx);
    const float by = (params->h_face * params->dt) / (rcp * params->dy);
    const float bz = (params->h_face * params->dt) / (rcp * params->dz);

    th3d_work w;
    memset(&w, 0, sizeof w);
    w.params = params;
    w.elec_in = elec_in;
    w.t_cur = t_out;
    w.c_cur = c_react_out;
    w.q_exo_out = q_exo_out;
    w.dt = params->dt;
    w.inv_rcp = 1.0f / rcp;
    w.rho_cp_inv_dt = rcp / params->dt;
    w.h_dt_rcp = (params->h_conv * params->dt) / rcp;
    w.qu_dt_rcp = (params->q_uniform * params->dt) / rcp;
    w.t_amb = t_amb;
    w.t_run = t_run;
    for (int s = 0; s < 4; s++) {
        w.arrh_a[s] = params->arrh_a[s];
        w.arrh_ea_r[s] = params->arrh_ea[s] / BAT_R_CONST_F;
        w.arrh_dt[s] = params->arrh_dh[s] / cp;
    }
    if (!adi_prefactor_1d(params->nx, ax, params->bc_type[0], params->bc_type[1],
                          bx, &w.thx) ||
        !adi_prefactor_1d(params->ny, ay, params->bc_type[2], params->bc_type[3],
                          by, &w.thy) ||
        !adi_prefactor_1d(params->nz, az, params->bc_type[4], params->bc_type[5],
                          bz, &w.thz)) {
        return BM_ERR_RANGE;
    }

    int tmp_slot = -1;
    float *t_tmp = (float *)bat_scratch_alloc(sz_n, &tmp_slot);
    if (t_tmp == NULL) return BM_ERR_MEMORY;
    w.t_tmp = t_tmp;

    memcpy(t_out, t_in, sz_n);
    memcpy(c_react_out, c_react_in, sz_n4);

    for (uint32_t step = 0u; step < params->n_steps; step++) {
        w.record_q = (step + 1u == params->n_steps) ? 1 : 0;
        w.phase = 0u;
        w.parts = resolve_threads(params->threads, params->ny, 1u);
        if (w.parts == 1u) th3d_worker(&w, 0u);
        else bm_sme_pool_run(th3d_worker, &w, w.parts);

        w.phase = 1u;
        w.parts = resolve_threads(params->threads, params->nz, 1u);
        if (w.parts == 1u) th3d_worker(&w, 0u);
        else bm_sme_pool_run(th3d_worker, &w, w.parts);

        w.phase = 2u;
        w.parts = resolve_threads(params->threads, params->ny * params->nz, 4u);
        if (w.parts == 1u) th3d_worker(&w, 0u);
        else bm_sme_pool_run(th3d_worker, &w, w.parts);
    }

    bat_scratch_free(t_tmp, tmp_slot);

    // Check output finiteness & compute pack summary / info diagnostics
    if (!check_all_finite_neon(t_out, n) ||
        (q_exo_out != NULL && !check_all_finite_neon(q_exo_out, n))) {
        return BM_ERR_NONFINITE;
    }

    if (pack_summary_out != NULL || info != NULL) {
        double t_sum = 0.0, t_max = -DBL_MAX, t_min = DBL_MAX;
        double exo_e = 0.0, sc = 0.0, ss = 0.0, max_q = 0.0;
        uint32_t run_cnt = 0u;
        for (size_t i = 0u; i < n; i++) {
            double tv = (double)t_out[i];
            t_sum += tv;
            if (tv > t_max) t_max = tv;
            if (tv < t_min) t_min = tv;
            if (tv >= (double)t_run) run_cnt++;
            ssq_add_d(&sc, &ss, tv);
            for (int s = 0; s < 4; s++) {
                double dc = (double)c_react_in[i * 4u + (size_t)s] -
                            (double)c_react_out[i * 4u + (size_t)s];
                exo_e += (double)params->arrh_dh[s] * dc;
            }
            if (q_exo_out != NULL && (double)q_exo_out[i] > max_q) {
                max_q = (double)q_exo_out[i];
            }
        }
        double t_mean = t_sum / (double)n;
        double exo_mean = exo_e / (double)n;
        double therm_mean = t_mean * (double)cp;
        if (pack_summary_out != NULL) {
            pack_summary_out[0] = (float)t_mean;
            pack_summary_out[1] = (float)t_max;
            pack_summary_out[2] = (float)t_min;
            pack_summary_out[3] = (float)exo_mean;
            pack_summary_out[4] = (float)therm_mean;
            pack_summary_out[5] = (float)((double)run_cnt / (double)n);
            pack_summary_out[6] = (float)run_cnt;
            pack_summary_out[7] = (float)max_q;
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->cpu_items = (uint32_t)n;
            info->iters_used = params->n_steps;
            info->aux_count = run_cnt;
            info->total_value = t_mean;
            info->aux_value = exo_mean;
            info->output_rms = ssq_rms_d(sc, ss, n);
            info->output_peak = fabs(t_max) > fabs(t_min) ? fabs(t_max) : fabs(t_min);
        }
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 6: Batched 2-RC Thevenin ECM + Joseph-Form EKF BMS Estimator
// ===========================================================================

static inline void ekf_ocv_table_eval(float soc, const float *tab,
                                      uint32_t n_ocv, float *u_out,
                                      float *du_out)
{
    float zc = soc < 0.0f ? 0.0f : (soc > 1.0f ? 1.0f : soc);
    float pos = zc * (float)(n_ocv - 1u);
    uint32_t idx = (uint32_t)pos;
    if (idx >= n_ocv - 1u) idx = n_ocv - 2u;
    float frac = pos - (float)idx;
    float u0 = tab[idx], u1 = tab[idx + 1u];
    *u_out = u0 + frac * (u1 - u0);
    *du_out = (u1 - u0) * (float)(n_ocv - 1u);
}

static int ekf_check_psd_p0(const float *p0)
{
    const float p00 = p0[0], p01 = p0[1], p02 = p0[2];
    const float p11 = p0[3], p12 = p0[4], p22 = p0[5];
    if (p00 < 0.0f || p11 < 0.0f || p22 < 0.0f) return 0;
    const float sc = fmaxf(fmaxf(p00, p11), fmaxf(p22, 1.0e-30f));
    const float a00 = p00 / sc, a01 = p01 / sc, a02 = p02 / sc;
    const float a11 = p11 / sc, a12 = p12 / sc, a22 = p22 / sc;
    const float m01 = a00 * a11 - a01 * a01;
    const float m02 = a00 * a22 - a02 * a02;
    const float m12 = a11 * a22 - a12 * a12;
    const float det = a00 * m12 - a01 * (a01 * a22 - a12 * a02) +
                      a02 * (a01 * a12 - a11 * a02);
    if (!isfinite(det) || m01 < -1.0e-5f || m02 < -1.0e-5f || m12 < -1.0e-5f ||
        det < -1.0e-5f) {
        return 0;
    }
    return 1;
}

typedef struct ekf_work {
    const float *x0_in;
    const float *p0_in;
    const float *ecm_cfg;
    const float *i_meas;
    const float *v_meas;
    const float *ocv_tab;
    float *soc_out;
    float *v_pred_out;
    float *nis_out;
    float *state_out;
    const bm_battery_bms_ekf_params *params;
    uint32_t b0, b1, parts;
    _Atomic uint32_t err_flags;
    _Atomic uint32_t fault_total;
    double tot_part[BM_BATTERY_MAX_THREADS];
    double aux_part[BM_BATTERY_MAX_THREADS];
    double sc_part[BM_BATTERY_MAX_THREADS];
    double ss_part[BM_BATTERY_MAX_THREADS];
    double pk_part[BM_BATTERY_MAX_THREADS];
} ekf_work;

static void ekf_worker(void *ctx, uint32_t tid)
{
    ekf_work *w = (ekf_work *)ctx;
    const bm_battery_bms_ekf_params *p = w->params;
    const uint32_t nb = w->b1 - w->b0;
    const uint32_t c0 = w->b0 + (uint32_t)(((uint64_t)nb * tid) / w->parts);
    const uint32_t c1 = w->b0 + (uint32_t)(((uint64_t)nb * (tid + 1u)) / w->parts);
    if (c0 >= c1) return;

    const uint32_t nt = p->n_steps;
    const uint32_t n_ocv = p->n_ocv;
    const float dt = p->dt;
    const float nis_thr = p->nis_thresh == 0.0f ? 9.0f : p->nis_thresh;
    const float r0_gain = p->r0_adapt_rate;
    const float soh_gain = p->soh_adapt_rate;
    const float i_min = p->i_adapt_min == 0.0f ? 0.5f : p->i_adapt_min;

    uint32_t loc_fl = 0u, loc_faults = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    if (n_ocv >= 2u) {
        for (uint32_t k = 0u; k < n_ocv; k++) {
            if (!isfinite(w->ocv_tab[k])) loc_fl |= BAT_ST_NONFINITE;
            else if (k > 0u && w->ocv_tab[k] < w->ocv_tab[k - 1u]) loc_fl |= BAT_ST_RANGE;
        }
    }

    for (uint32_t b = c0; b < c1; b++) {
        // 4-wide NEON fast path across 4 independent EKF cells (analytical OCV)
        if (n_ocv == 0u && b + 4u <= c1 &&
            (loc_fl & (BAT_ST_NONFINITE | BAT_ST_RANGE)) == 0u) {
            int ok4 = 1;
            float s0a[4], v10a[4], v20a[4];
            float p00a[4], p01a[4], p02a[4], p11a[4], p12a[4], p22a[4];
            float qna[4], r0a[4], a1a[4], a2a[4], b1a[4], b2a[4];
            float qsa[4], q1a[4], q2a[4], rma[4], etaa[4], soha[4];
            for (uint32_t ln = 0u; ln < 4u; ln++) {
                const float *x0 = w->x0_in + (size_t)(b + ln) * 3u;
                const float *p0 = w->p0_in + (size_t)(b + ln) * 6u;
                const float *cf = w->ecm_cfg + (size_t)(b + ln) * BM_BATTERY_EKF_CFG_STRIDE;
                const float *im = w->i_meas + (size_t)(b + ln) * nt;
                const float *vm = w->v_meas + (size_t)(b + ln) * nt;
                uint32_t cfl = 0u;
                for (uint32_t i = 0u; i < 3u; i++) if (!isfinite(x0[i])) cfl |= BAT_ST_NONFINITE;
                for (uint32_t i = 0u; i < 6u; i++) if (!isfinite(p0[i])) cfl |= BAT_ST_NONFINITE;
                for (uint32_t i = 0u; i < 12u; i++) if (!isfinite(cf[i])) cfl |= BAT_ST_NONFINITE;
                if (!check_all_finite_neon(im, nt) || !check_all_finite_neon(vm, nt)) {
                    cfl |= BAT_ST_NONFINITE;
                }
                if ((cfl & BAT_ST_NONFINITE) != 0u) {
                    loc_fl |= cfl;
                    ok4 = 0;
                    continue;
                }
                float q_nom = cf[0], r0i = cf[1], r1 = cf[2], c1v = cf[3];
                float r2 = cf[4], c2v = cf[5], qs = cf[6], qv1 = cf[7], qv2 = cf[8];
                float rm = cf[9], ec = cf[10], si = cf[11];
                if (x0[0] < 0.0f || x0[0] > 1.0f || !ekf_check_psd_p0(p0) ||
                    q_nom <= 0.0f || r0i < 0.0f || r1 <= 0.0f || c1v <= 0.0f ||
                    r2 <= 0.0f || c2v <= 0.0f || qs < 0.0f || qv1 < 0.0f ||
                    qv2 < 0.0f || rm <= 0.0f || ec <= 0.0f || ec > 1.0f ||
                    si <= 0.0f || si > 2.0f) {
                    loc_fl |= BAT_ST_RANGE;
                    ok4 = 0;
                    continue;
                }
                float tau1 = r1 * c1v, tau2 = r2 * c2v;
                float dt1 = dt / tau1, dt2 = dt / tau2, qe0 = q_nom * si;
                if (!isfinite(tau1) || tau1 <= 0.0f || !isfinite(tau2) ||
                    tau2 <= 0.0f || !isfinite(dt1) || !isfinite(dt2) ||
                    !isfinite(qe0) || qe0 <= 0.0f || !isfinite(dt / qe0)) {
                    loc_fl |= BAT_ST_RANGE;
                    ok4 = 0;
                    continue;
                }
                float om1 = one_minus_exp_neg_f32(dt1);
                float om2 = one_minus_exp_neg_f32(dt2);
                s0a[ln] = x0[0]; v10a[ln] = x0[1]; v20a[ln] = x0[2];
                p00a[ln] = p0[0]; p01a[ln] = p0[1]; p02a[ln] = p0[2];
                p11a[ln] = p0[3]; p12a[ln] = p0[4]; p22a[ln] = p0[5];
                qna[ln] = q_nom; r0a[ln] = r0i;
                a1a[ln] = 1.0f - om1; a2a[ln] = 1.0f - om2;
                b1a[ln] = r1 * om1; b2a[ln] = r2 * om2;
                qsa[ln] = qs; q1a[ln] = qv1; q2a[ln] = qv2;
                rma[ln] = rm; etaa[ln] = ec; soha[ln] = si;
            }
            if (ok4) {
                float32x4_t vsoc = vld1q_f32(s0a), vv1 = vld1q_f32(v10a), vv2 = vld1q_f32(v20a);
                float32x4_t P00 = vld1q_f32(p00a), P01 = vld1q_f32(p01a), P02 = vld1q_f32(p02a);
                float32x4_t P11 = vld1q_f32(p11a), P12 = vld1q_f32(p12a), P22 = vld1q_f32(p22a);
                float32x4_t vqn = vld1q_f32(qna), vr0 = vld1q_f32(r0a), vr0i = vr0;
                float32x4_t va1 = vld1q_f32(a1a), va2 = vld1q_f32(a2a);
                float32x4_t vb1 = vld1q_f32(b1a), vb2 = vld1q_f32(b2a);
                float32x4_t vqs = vld1q_f32(qsa), vq1 = vld1q_f32(q1a), vq2 = vld1q_f32(q2a);
                float32x4_t vrm = vld1q_f32(rma), veta = vld1q_f32(etaa), vsoh = vld1q_f32(soha);
                float32x4_t vip = vdupq_n_f32(0.0f);
                uint32x4_t vflt = vdupq_n_u32(0u);
                float32x4_t vzero = vdupq_n_f32(0.0f), vone = vdupq_n_f32(1.0f);
                float32x4_t vhalf = vdupq_n_f32(0.5f), vdt = vdupq_n_f32(dt);
                float32x4_t vnthr = vdupq_n_f32(nis_thr);
                float32x4_t va1_2 = vmulq_f32(va1, va1), va2_2 = vmulq_f32(va2, va2);
                float32x4_t va12 = vmulq_f32(va1, va2);
                const float *im0 = w->i_meas + (size_t)(b + 0u) * nt;
                const float *im1 = w->i_meas + (size_t)(b + 1u) * nt;
                const float *im2 = w->i_meas + (size_t)(b + 2u) * nt;
                const float *im3 = w->i_meas + (size_t)(b + 3u) * nt;
                const float *vm0 = w->v_meas + (size_t)(b + 0u) * nt;
                const float *vm1 = w->v_meas + (size_t)(b + 1u) * nt;
                const float *vm2 = w->v_meas + (size_t)(b + 2u) * nt;
                const float *vm3 = w->v_meas + (size_t)(b + 3u) * nt;
                float *sr0 = w->soc_out + (size_t)(b + 0u) * nt;
                float *sr1 = w->soc_out + (size_t)(b + 1u) * nt;
                float *sr2 = w->soc_out + (size_t)(b + 2u) * nt;
                float *sr3 = w->soc_out + (size_t)(b + 3u) * nt;
                float *vp0 = w->v_pred_out ? (w->v_pred_out + (size_t)(b + 0u) * nt) : NULL;
                float *vp1 = w->v_pred_out ? (w->v_pred_out + (size_t)(b + 1u) * nt) : NULL;
                float *vp2 = w->v_pred_out ? (w->v_pred_out + (size_t)(b + 2u) * nt) : NULL;
                float *vp3 = w->v_pred_out ? (w->v_pred_out + (size_t)(b + 3u) * nt) : NULL;
                float *ni0 = w->nis_out ? (w->nis_out + (size_t)(b + 0u) * nt) : NULL;
                float *ni1 = w->nis_out ? (w->nis_out + (size_t)(b + 1u) * nt) : NULL;
                float *ni2 = w->nis_out ? (w->nis_out + (size_t)(b + 2u) * nt) : NULL;
                float *ni3 = w->nis_out ? (w->nis_out + (size_t)(b + 3u) * nt) : NULL;
                int v_ok = 1;

                for (uint32_t t = 0u; t < nt; t++) {
                    float ia[4] = {im0[t], im1[t], im2[t], im3[t]};
                    float va[4] = {vm0[t], vm1[t], vm2[t], vm3[t]};
                    float32x4_t vik = vld1q_f32(ia), vvk = vld1q_f32(va);
                    float32x4_t veff = vbslq_f32(vcltq_f32(vik, vzero), veta, vone);
                    float32x4_t vqe = vmulq_f32(vqn, vsoh);
                    float32x4_t ds = vdivq_f32(vmulq_f32(vmulq_f32(veff, vdt), vik), vqe);
                    float32x4_t soc_m_raw = vsubq_f32(vsoc, ds);
                    if (!neon_vec4_all_finite(soc_m_raw)) {
                        loc_fl |= BAT_ST_NONFINITE;
                        v_ok = 0;
                        break;
                    }
                    float32x4_t soc_m = vminq_f32(vmaxq_f32(soc_m_raw, vzero), vone);
                    float32x4_t v1_m = vfmaq_f32(vmulq_f32(va1, vv1), vb1, vik);
                    float32x4_t v2_m = vfmaq_f32(vmulq_f32(va2, vv2), vb2, vik);

                    float32x4_t M00 = vaddq_f32(P00, vqs);
                    float32x4_t M01 = vmulq_f32(va1, P01);
                    float32x4_t M02 = vmulq_f32(va2, P02);
                    float32x4_t M11 = vfmaq_f32(vq1, va1_2, P11);
                    float32x4_t M12 = vmulq_f32(va12, P12);
                    float32x4_t M22 = vfmaq_f32(vq2, va2_2, P22);

                    float32x4_t ocv, h0;
                    ocv_ecm_eval_neon4(soc_m, &ocv, &h0);
                    float32x4_t vhat = vfmsq_f32(vsubq_f32(vsubq_f32(ocv, v1_m), v2_m), vr0, vik);
                    float32x4_t inn = vsubq_f32(vvk, vhat);

                    float32x4_t ph0 = vsubq_f32(vfmsq_f32(vmulq_f32(M00, h0), vone, M01), M02);
                    float32x4_t ph1 = vsubq_f32(vfmsq_f32(vmulq_f32(M01, h0), vone, M11), M12);
                    float32x4_t ph2 = vsubq_f32(vfmsq_f32(vmulq_f32(M02, h0), vone, M12), M22);
                    float32x4_t S = vaddq_f32(vsubq_f32(vsubq_f32(vmulq_f32(h0, ph0), ph1), ph2), vrm);
                    if (!neon_vec4_all_finite(S) || vminvq_f32(S) <= 0.0f) {
                        loc_fl |= BAT_ST_NONFINITE;
                        v_ok = 0;
                        break;
                    }
                    float32x4_t K0 = vdivq_f32(ph0, S);
                    float32x4_t K1 = vdivq_f32(ph1, S);
                    float32x4_t K2 = vdivq_f32(ph2, S);
                    float32x4_t nis = vdivq_f32(vmulq_f32(inn, inn), S);
                    vflt = vaddq_u32(vflt, vshrq_n_u32(vcgtq_f32(nis, vnthr), 31));

                    float32x4_t soc_raw = vfmaq_f32(soc_m, K0, inn);
                    if (!neon_vec4_all_finite(soc_raw)) {
                        loc_fl |= BAT_ST_NONFINITE;
                        v_ok = 0;
                        break;
                    }
                    vsoc = vminq_f32(vmaxq_f32(soc_raw, vzero), vone);
                    vv1 = vfmaq_f32(v1_m, K1, inn);
                    vv2 = vfmaq_f32(v2_m, K2, inn);

                    float32x4_t A00 = vfmsq_f32(vone, K0, h0), A01 = K0, A02 = K0;
                    float32x4_t A10 = vnegq_f32(vmulq_f32(K1, h0)), A11 = vaddq_f32(vone, K1), A12 = K1;
                    float32x4_t A20 = vnegq_f32(vmulq_f32(K2, h0)), A21 = K2, A22 = vaddq_f32(vone, K2);

                    float32x4_t T00 = vfmaq_f32(vfmaq_f32(vmulq_f32(A00, M00), A01, M01), A02, M02);
                    float32x4_t T01 = vfmaq_f32(vfmaq_f32(vmulq_f32(A00, M01), A01, M11), A02, M12);
                    float32x4_t T02 = vfmaq_f32(vfmaq_f32(vmulq_f32(A00, M02), A01, M12), A02, M22);
                    float32x4_t T10 = vfmaq_f32(vfmaq_f32(vmulq_f32(A10, M00), A11, M01), A12, M02);
                    float32x4_t T11 = vfmaq_f32(vfmaq_f32(vmulq_f32(A10, M01), A11, M11), A12, M12);
                    float32x4_t T12 = vfmaq_f32(vfmaq_f32(vmulq_f32(A10, M02), A11, M12), A12, M22);
                    float32x4_t T20 = vfmaq_f32(vfmaq_f32(vmulq_f32(A20, M00), A21, M01), A22, M02);
                    float32x4_t T21 = vfmaq_f32(vfmaq_f32(vmulq_f32(A20, M01), A21, M11), A22, M12);
                    float32x4_t T22 = vfmaq_f32(vfmaq_f32(vmulq_f32(A20, M02), A21, M12), A22, M22);

                    P00 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(vrm, vmulq_f32(K0, K0)), T00, A00), T01, A01), T02, A02);
                    P01 = vfmaq_f32(vmulq_f32(vrm, vmulq_f32(K0, K1)), vhalf,
                        vaddq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(T00, A10), T01, A11), T02, A12),
                                  vfmaq_f32(vfmaq_f32(vmulq_f32(T10, A00), T11, A01), T12, A02)));
                    P02 = vfmaq_f32(vmulq_f32(vrm, vmulq_f32(K0, K2)), vhalf,
                        vaddq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(T00, A20), T01, A21), T02, A22),
                                  vfmaq_f32(vfmaq_f32(vmulq_f32(T20, A00), T21, A01), T22, A02)));
                    P11 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(vrm, vmulq_f32(K1, K1)), T10, A10), T11, A11), T12, A12);
                    P12 = vfmaq_f32(vmulq_f32(vrm, vmulq_f32(K1, K2)), vhalf,
                        vaddq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(T10, A20), T11, A21), T12, A22),
                                  vfmaq_f32(vfmaq_f32(vmulq_f32(T20, A10), T21, A11), T22, A12)));
                    P22 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(vrm, vmulq_f32(K2, K2)), T20, A20), T21, A21), T22, A22);

                    if (r0_gain > 0.0f) {
                        uint32x4_t m = vcgtq_f32(vabsq_f32(vsubq_f32(vik, vip)), vdupq_n_f32(i_min));
                        uint32x4_t big_i = vcgtq_f32(vabsq_f32(vik), vdupq_n_f32(1.0e18f));
                        float32x4_t ik_nz = vbslq_f32(big_i, vik, vone);
                        float32x4_t dr_big = vmulq_f32(vdupq_n_f32(r0_gain), vdivq_f32(inn, ik_nz));
                        float32x4_t dr_std = vdivq_f32(vmulq_f32(vdupq_n_f32(r0_gain), vmulq_f32(inn, vik)),
                                                       vfmaq_f32(vone, vik, vik));
                        float32x4_t dr = vbslq_f32(big_i, dr_big, dr_std);
                        float32x4_t rn_raw = vsubq_f32(vr0, dr);
                        float32x4_t rn_chk = vbslq_f32(m, rn_raw, vr0);
                        if (!neon_vec4_all_finite(rn_chk)) {
                            loc_fl |= BAT_ST_NONFINITE;
                            v_ok = 0;
                            break;
                        }
                        float32x4_t rn = vminq_f32(vmaxq_f32(rn_raw, vmulq_f32(vhalf, vr0i)),
                                                   vfmaq_f32(vdupq_n_f32(1.0e-4f), vdupq_n_f32(4.0f), vr0i));
                        vr0 = vbslq_f32(m, rn, vr0);
                    }
                    if (soh_gain > 0.0f) {
                        uint32x4_t m = vcgtq_f32(vabsq_f32(vik), vdupq_n_f32(i_min));
                        float32x4_t sgn = vbslq_f32(vcgtq_f32(vik, vzero), vone, vdupq_n_f32(-1.0f));
                        float32x4_t sn_raw = vfmsq_f32(vsoh, vdupq_n_f32(soh_gain),
                                                       vmulq_f32(sgn, vmulq_f32(K0, inn)));
                        float32x4_t sn_chk = vbslq_f32(m, sn_raw, vsoh);
                        if (!neon_vec4_all_finite(sn_chk)) {
                            loc_fl |= BAT_ST_NONFINITE;
                            v_ok = 0;
                            break;
                        }
                        float32x4_t sn = vminq_f32(vmaxq_f32(sn_raw, vdupq_n_f32(0.3f)), vdupq_n_f32(1.2f));
                        vsoh = vbslq_f32(m, sn, vsoh);
                    }
                    vip = vik;

                    float sa[4];
                    vst1q_f32(sa, vsoc);
                    sr0[t] = sa[0]; sr1[t] = sa[1]; sr2[t] = sa[2]; sr3[t] = sa[3];
                    if (vp0) {
                        float vpa[4];
                        vst1q_f32(vpa, vhat);
                        vp0[t] = vpa[0]; vp1[t] = vpa[1]; vp2[t] = vpa[2]; vp3[t] = vpa[3];
                    }
                    if (ni0) {
                        float nia[4];
                        vst1q_f32(nia, nis);
                        ni0[t] = nia[0]; ni1[t] = nia[1]; ni2[t] = nia[2]; ni3[t] = nia[3];
                    }
                    for (int ln = 0; ln < 4; ln++) {
                        ssq_add_d(&sc, &ss, (double)sa[ln]);
                        if ((double)sa[ln] > pk) pk = (double)sa[ln];
                    }
                }
                if (v_ok) {
                    if (!neon_vec4_all_finite(vsoc) || !neon_vec4_all_finite(vv1) ||
                        !neon_vec4_all_finite(vv2) || !neon_vec4_all_finite(P00) ||
                        !neon_vec4_all_finite(P01) || !neon_vec4_all_finite(P02) ||
                        !neon_vec4_all_finite(P11) || !neon_vec4_all_finite(P12) ||
                        !neon_vec4_all_finite(P22) || !neon_vec4_all_finite(vr0) ||
                        !neon_vec4_all_finite(vsoh)) {
                        loc_fl |= BAT_ST_NONFINITE;
                    } else {
                        float sa[4], v1a[4], v2a[4], q00[4], q01[4], q02[4];
                        float q11[4], q12[4], q22[4], r0o[4], soho[4];
                        uint32_t flto[4];
                        vst1q_f32(sa, vsoc); vst1q_f32(v1a, vv1); vst1q_f32(v2a, vv2);
                        vst1q_f32(q00, P00); vst1q_f32(q01, P01); vst1q_f32(q02, P02);
                        vst1q_f32(q11, P11); vst1q_f32(q12, P12); vst1q_f32(q22, P22);
                        vst1q_f32(r0o, vr0); vst1q_f32(soho, vsoh);
                        vst1q_u32(flto, vflt);
                        for (uint32_t ln = 0u; ln < 4u; ln++) {
                            loc_faults += flto[ln];
                            float *st_r = w->state_out +
                                          (size_t)(b + ln) * BM_BATTERY_EKF_STATE_STRIDE;
                            st_r[0] = sa[ln]; st_r[1] = v1a[ln]; st_r[2] = v2a[ln];
                            st_r[3] = q00[ln]; st_r[4] = q01[ln]; st_r[5] = q02[ln];
                            st_r[6] = q11[ln]; st_r[7] = q12[ln]; st_r[8] = q22[ln];
                            st_r[9] = r0o[ln]; st_r[10] = soho[ln];
                            st_r[11] = (float)flto[ln];
                            tot += (double)sa[ln];
                            aux += (double)soho[ln];
                        }
                    }
                }
            }
            b += 3u;
            continue;
        }
        const float *x0 = w->x0_in + (size_t)b * 3u;
        const float *p0 = w->p0_in + (size_t)b * 6u;
        const float *cfg = w->ecm_cfg + (size_t)b * BM_BATTERY_EKF_CFG_STRIDE;
        const float *im = w->i_meas + (size_t)b * nt;
        const float *vm = w->v_meas + (size_t)b * nt;

        uint32_t cfl = 0u;
        for (uint32_t i = 0u; i < 3u; i++) if (!isfinite(x0[i])) cfl |= BAT_ST_NONFINITE;
        for (uint32_t i = 0u; i < 6u; i++) if (!isfinite(p0[i])) cfl |= BAT_ST_NONFINITE;
        for (uint32_t i = 0u; i < 12u; i++) if (!isfinite(cfg[i])) cfl |= BAT_ST_NONFINITE;
        if (!check_all_finite_neon(im, nt) || !check_all_finite_neon(vm, nt)) {
            cfl |= BAT_ST_NONFINITE;
        }
        if ((cfl & BAT_ST_NONFINITE) != 0u) {
            loc_fl |= cfl;
            continue;
        }

        const float q_nom = cfg[0], r0_init = cfg[1], r1 = cfg[2], c1_v = cfg[3];
        const float r2 = cfg[4], c2_v = cfg[5];
        const float q_s = cfg[6], q_v1 = cfg[7], q_v2 = cfg[8];
        const float r_meas = cfg[9], eta_c = cfg[10], soh_init = cfg[11];

        if (x0[0] < 0.0f || x0[0] > 1.0f || !ekf_check_psd_p0(p0) ||
            q_nom <= 0.0f || r0_init < 0.0f || r1 <= 0.0f || c1_v <= 0.0f ||
            r2 <= 0.0f || c2_v <= 0.0f || q_s < 0.0f || q_v1 < 0.0f ||
            q_v2 < 0.0f || r_meas <= 0.0f || eta_c <= 0.0f || eta_c > 1.0f ||
            soh_init <= 0.0f || soh_init > 2.0f) {
            loc_fl |= BAT_ST_RANGE;
            continue;
        }
        const float tau1 = r1 * c1_v, tau2 = r2 * c2_v;
        const float dt_tau1 = dt / tau1, dt_tau2 = dt / tau2;
        const float q_eff0 = q_nom * soh_init;
        if (!isfinite(tau1) || tau1 <= 0.0f || !isfinite(tau2) || tau2 <= 0.0f ||
            !isfinite(dt_tau1) || !isfinite(dt_tau2) || !isfinite(q_eff0) ||
            q_eff0 <= 0.0f || !isfinite(dt / q_eff0)) {
            loc_fl |= BAT_ST_RANGE;
            continue;
        }
        if ((loc_fl & (BAT_ST_NONFINITE | BAT_ST_RANGE)) != 0u) continue;

        const float om1 = one_minus_exp_neg_f32(dt_tau1);
        const float om2 = one_minus_exp_neg_f32(dt_tau2);
        const float a1 = 1.0f - om1;
        const float a2 = 1.0f - om2;
        const float b1_rc = r1 * om1;
        const float b2_rc = r2 * om2;

        float soc = x0[0], v1 = x0[1], v2 = x0[2];
        float P00 = p0[0], P01 = p0[1], P02 = p0[2];
        float P11 = p0[3], P12 = p0[4], P22 = p0[5];
        float r0 = r0_init, soh = soh_init;
        float i_prev = 0.0f;
        uint32_t faults = 0u;

        float *soc_row = w->soc_out + (size_t)b * nt;
        float *vp_row = w->v_pred_out ? (w->v_pred_out + (size_t)b * nt) : NULL;
        float *nis_row = w->nis_out ? (w->nis_out + (size_t)b * nt) : NULL;

        for (uint32_t t = 0u; t < nt; t++) {
            const float ik = im[t];
            const float vk = vm[t];
            const float eff_eta = (ik < 0.0f) ? eta_c : 1.0f;
            const float q_eff = q_nom * soh;

            // 1. Exact discrete exponential state predict
            float soc_m = soc - (eff_eta * dt * ik) / q_eff;
            if (!isfinite(soc_m)) {
                loc_fl |= BAT_ST_NONFINITE;
                break;
            }
            if (soc_m < 0.0f) soc_m = 0.0f;
            if (soc_m > 1.0f) soc_m = 1.0f;
            float v1_m = a1 * v1 + b1_rc * ik;
            float v2_m = a2 * v2 + b2_rc * ik;

            // Diagonal F = diag(1, a1, a2) covariance predict P- = F P F^T + Q
            float M00 = P00 + q_s;
            float M01 = a1 * P01;
            float M02 = a2 * P02;
            float M11 = a1 * a1 * P11 + q_v1;
            float M12 = a1 * a2 * P12;
            float M22 = a2 * a2 * P22 + q_v2;

            // 2. OCV + analytical Jacobian H = [h0, -1, -1]
            float ocv = 0.0f, h0 = 0.0f;
            if (n_ocv >= 2u) ekf_ocv_table_eval(soc_m, w->ocv_tab, n_ocv, &ocv, &h0);
            else ocv_ecm_eval(soc_m, &ocv, &h0);

            float v_hat = ocv - v1_m - v2_m - r0 * ik;
            float innov = vk - v_hat;

            // P- H^T
            float ph0 = M00 * h0 - M01 - M02;
            float ph1 = M01 * h0 - M11 - M12;
            float ph2 = M02 * h0 - M12 - M22;
            float S = h0 * ph0 - ph1 - ph2 + r_meas;
            if (!isfinite(S) || S <= 0.0f) {
                loc_fl |= BAT_ST_NONFINITE;
                break;
            }
            float K0 = ph0 / S, K1 = ph1 / S, K2 = ph2 / S;
            float nis = (innov * innov) / S;
            if (nis > nis_thr) faults++;

            // 3. State update
            float soc_u = soc_m + K0 * innov;
            if (!isfinite(soc_u)) {
                loc_fl |= BAT_ST_NONFINITE;
                break;
            }
            soc = soc_u < 0.0f ? 0.0f : (soc_u > 1.0f ? 1.0f : soc_u);
            v1 = v1_m + K1 * innov;
            v2 = v2_m + K2 * innov;

            // 4. Exact Joseph-form symmetric PSD covariance update:
            //    A = I - K*H; P+ = A * M * A^T + R * K * K^T
            const float A00 = 1.0f - K0 * h0, A01 = K0, A02 = K0;
            const float A10 = -K1 * h0, A11 = 1.0f + K1, A12 = K1;
            const float A20 = -K2 * h0, A21 = K2, A22 = 1.0f + K2;

            // T = A * M (3x3)
            const float T00 = A00 * M00 + A01 * M01 + A02 * M02;
            const float T01 = A00 * M01 + A01 * M11 + A02 * M12;
            const float T02 = A00 * M02 + A01 * M12 + A02 * M22;
            const float T10 = A10 * M00 + A11 * M01 + A12 * M02;
            const float T11 = A10 * M01 + A11 * M11 + A12 * M12;
            const float T12 = A10 * M02 + A11 * M12 + A12 * M22;
            const float T20 = A20 * M00 + A21 * M01 + A22 * M02;
            const float T21 = A20 * M01 + A21 * M11 + A22 * M12;
            const float T22 = A20 * M02 + A21 * M12 + A22 * M22;

            P00 = T00 * A00 + T01 * A01 + T02 * A02 + r_meas * K0 * K0;
            P01 = 0.5f * ((T00 * A10 + T01 * A11 + T02 * A12) +
                          (T10 * A00 + T11 * A01 + T12 * A02)) +
                  r_meas * K0 * K1;
            P02 = 0.5f * ((T00 * A20 + T01 * A21 + T02 * A22) +
                          (T20 * A00 + T21 * A01 + T22 * A02)) +
                  r_meas * K0 * K2;
            P11 = T10 * A10 + T11 * A11 + T12 * A12 + r_meas * K1 * K1;
            P12 = 0.5f * ((T10 * A20 + T11 * A21 + T12 * A22) +
                          (T20 * A10 + T21 * A11 + T22 * A12)) +
                  r_meas * K1 * K2;
            P22 = T20 * A20 + T21 * A21 + T22 * A22 + r_meas * K2 * K2;

            // 5. Optional online R0 & capacity SoH tracking
            if (r0_gain > 0.0f && fabsf(ik - i_prev) > i_min) {
                float dr = (fabsf(ik) > 1.0e18f)
                               ? (r0_gain * (innov / ik))
                               : (r0_gain * (innov * ik) / (ik * ik + 1.0f));
                float rn = r0 - dr;
                if (!isfinite(rn)) {
                    loc_fl |= BAT_ST_NONFINITE;
                    break;
                }
                float r_lo = 0.5f * r0_init, r_hi = 4.0f * r0_init + 1.0e-4f;
                r0 = rn < r_lo ? r_lo : (rn > r_hi ? r_hi : rn);
            }
            if (soh_gain > 0.0f && fabsf(ik) > i_min) {
                float sgn_i = ik > 0.0f ? 1.0f : -1.0f;
                float sn = soh - soh_gain * sgn_i * K0 * innov;
                if (!isfinite(sn)) {
                    loc_fl |= BAT_ST_NONFINITE;
                    break;
                }
                soh = sn < 0.3f ? 0.3f : (sn > 1.2f ? 1.2f : sn);
            }
            i_prev = ik;

            soc_row[t] = soc;
            if (vp_row) vp_row[t] = v_hat;
            if (nis_row) nis_row[t] = nis;
            ssq_add_d(&sc, &ss, (double)soc);
            if ((double)soc > pk) pk = (double)soc;
        }
        if ((loc_fl & BAT_ST_NONFINITE) != 0u) continue;
        if (!isfinite(soc) || !isfinite(v1) || !isfinite(v2) || !isfinite(P00) ||
            !isfinite(P01) || !isfinite(P02) || !isfinite(P11) ||
            !isfinite(P12) || !isfinite(P22) || !isfinite(r0) || !isfinite(soh)) {
            loc_fl |= BAT_ST_NONFINITE;
            continue;
        }

        loc_faults += faults;
        float *sr = w->state_out + (size_t)b * BM_BATTERY_EKF_STATE_STRIDE;
        sr[0] = soc;
        sr[1] = v1;
        sr[2] = v2;
        sr[3] = P00;
        sr[4] = P01;
        sr[5] = P02;
        sr[6] = P11;
        sr[7] = P12;
        sr[8] = P22;
        sr[9] = r0;
        sr[10] = soh;
        sr[11] = (float)faults;
        tot += (double)soc;
        aux += (double)soh;
    }

    if (loc_fl != 0u) {
        atomic_fetch_or_explicit(&w->err_flags, loc_fl, memory_order_relaxed);
    }
    if (loc_faults > 0u) {
        atomic_fetch_add_explicit(&w->fault_total, loc_faults, memory_order_relaxed);
    }
    w->tot_part[tid] = tot;
    w->aux_part[tid] = aux;
    w->sc_part[tid] = sc;
    w->ss_part[tid] = ss;
    w->pk_part[tid] = pk;
}

BAT_HIDDEN bm_status bm_battery_cpu_bms_ekf_range(
    const float *x0_in, const float *p0_in, const float *ecm_cfg_in,
    const float *i_meas_in, const float *v_meas_in, const float *ocv_table_in,
    float *soc_out, float *v_pred_out, float *nis_out, float *state_out,
    const bm_battery_bms_ekf_params *params, uint32_t b0, uint32_t b1,
    uint32_t *fault_cnt_out, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out)
{
    if (b0 >= b1) {
        if (fault_cnt_out) *fault_cnt_out = 0u;
        if (tot_out) *tot_out = 0.0;
        if (aux_out) *aux_out = 0.0;
        if (sc_out) *sc_out = 0.0;
        if (ss_out) *ss_out = 0.0;
        if (pk_out) *pk_out = 0.0;
        return BM_OK;
    }
    uint32_t nb = b1 - b0;
    uint32_t parts = resolve_threads(params->threads, nb, 4u);
    ekf_work w;
    memset(&w, 0, sizeof w);
    w.x0_in = x0_in;
    w.p0_in = p0_in;
    w.ecm_cfg = ecm_cfg_in;
    w.i_meas = i_meas_in;
    w.v_meas = v_meas_in;
    w.ocv_tab = ocv_table_in;
    w.soc_out = soc_out;
    w.v_pred_out = v_pred_out;
    w.nis_out = nis_out;
    w.state_out = state_out;
    w.params = params;
    w.b0 = b0;
    w.b1 = b1;
    w.parts = parts;
    atomic_init(&w.err_flags, 0u);
    atomic_init(&w.fault_total, 0u);
    if (parts == 1u) ekf_worker(&w, 0u);
    else bm_sme_pool_run(ekf_worker, &w, parts);

    bm_status st =
        flags_to_status(atomic_load_explicit(&w.err_flags, memory_order_relaxed));
    if (st != BM_OK) return st;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t t = 0u; t < parts; t++) {
        tot += w.tot_part[t];
        aux += w.aux_part[t];
        ssq_merge_d(&sc, &ss, w.sc_part[t], w.ss_part[t]);
        if (w.pk_part[t] > pk) pk = w.pk_part[t];
    }
    if (fault_cnt_out) *fault_cnt_out = atomic_load_explicit(&w.fault_total, memory_order_relaxed);
    if (tot_out) *tot_out = tot;
    if (aux_out) *aux_out = aux;
    if (sc_out) *sc_out = sc;
    if (ss_out) *ss_out = ss;
    if (pk_out) *pk_out = pk;
    return BM_OK;
}

bm_status bm_cpu_battery_bms_ekf_f32(const float *x0_in, const float *p0_in,
                                     const float *ecm_cfg_in,
                                     const float *i_meas_in,
                                     const float *v_meas_in,
                                     const float *ocv_table_in, float *soc_out,
                                     float *v_pred_out, float *nis_out,
                                     float *state_out,
                                     const bm_battery_bms_ekf_params *params,
                                     bm_battery_info *info)
{
    bm_status st = bm_battery_bms_ekf_params_check(params);
    if (st != BM_OK) return st;
    if (x0_in == NULL || p0_in == NULL || ecm_cfg_in == NULL ||
        i_meas_in == NULL || v_meas_in == NULL || soc_out == NULL ||
        state_out == NULL) {
        return BM_ERR_ARG;
    }
    if ((params->n_ocv >= 2u && ocv_table_in == NULL) ||
        (params->n_ocv == 0u && ocv_table_in != NULL)) {
        return BM_ERR_ARG;
    }
    const uint64_t B = params->batch, Nt = params->n_steps;
    const size_t sz_x0 = (size_t)(B * 3ull * 4ull);
    const size_t sz_p0 = (size_t)(B * 6ull * 4ull);
    const size_t sz_cfg = (size_t)(B * BM_BATTERY_EKF_CFG_STRIDE * 4ull);
    const size_t sz_bt = (size_t)(B * Nt * 4ull);
    const size_t sz_st = (size_t)(B * BM_BATTERY_EKF_STATE_STRIDE * 4ull);
    const size_t sz_ocv = (size_t)(params->n_ocv * 4ull);

    bat_ptr_range ins[6] = {
        {x0_in, sz_x0},
        {p0_in, sz_p0},
        {ecm_cfg_in, sz_cfg},
        {i_meas_in, sz_bt},
        {v_meas_in, sz_bt},
        {ocv_table_in, ocv_table_in ? sz_ocv : 0u},
    };
    bat_ptr_range outs[4] = {
        {soc_out, sz_bt},
        {v_pred_out, v_pred_out ? sz_bt : 0u},
        {nis_out, nis_out ? sz_bt : 0u},
        {state_out, sz_st},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 6u)) return BM_ERR_ARG;

    uint32_t faults = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_battery_cpu_bms_ekf_range(x0_in, p0_in, ecm_cfg_in, i_meas_in,
                                      v_meas_in, ocv_table_in, soc_out,
                                      v_pred_out, nis_out, state_out, params,
                                      0u, params->batch, &faults, &tot, &aux,
                                      &sc, &ss, &pk);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->iters_used = params->n_steps;
        info->aux_count = faults;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms_d(sc, ss, (size_t)(B * Nt));
        info->output_peak = pk;
    }
    return st;
}
