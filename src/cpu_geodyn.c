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

#include <baremetal/geodyn.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON Computational Geodynamics, Tectonics & Planetary
// Mantle Physics engine. Emits zero SVE instructions outside streaming mode
// and makes zero Apple compute framework calls.

#define GEO_HIDDEN __attribute__((visibility("hidden")))
#define GEO_MAX_RAM_BYTES ((uint64_t)6ull << 30)
#define GEO_ST_NONFINITE 1u
#define GEO_ST_RANGE 2u
#define GEO_ST_MEMORY 4u

#define GEO_PI 3.14159265358979323846
#define GEO_PI_F 3.14159265358979323846f
#define GEO_HALF_PI_F 1.57079632679489661923f
#define GEO_TWO_PI_F 6.28318530717958647692f
#define GEO_INV_TWO_PI_F 0.15915494309189533577f

// ---------------------------------------------------------------------------
// Performance-Core Detection & Per-Thread TLS Scratch (pthread_key_t cleanup)
// ---------------------------------------------------------------------------

static pthread_once_t g_geo_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_geo_pcores = 1u;

static void detect_geo_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_GEODYN_MAX_THREADS) cores = BM_GEODYN_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_geo_pcores = cores;
}

GEO_HIDDEN uint32_t bm_geodyn_pcores(void)
{
    pthread_once(&g_geo_pcores_once, detect_geo_pcores);
    return g_geo_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_geodyn_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

#define GEO_TLS_SLOTS 16u

typedef struct geo_tls_slot {
    void *ptr;
    size_t cap;
    int in_use;
} geo_tls_slot;

typedef struct geo_tls_pool {
    geo_tls_slot slots[GEO_TLS_SLOTS];
} geo_tls_pool;

static pthread_once_t g_geo_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_geo_tls_key;

static void geo_tls_destroy(void *p)
{
    geo_tls_pool *tp = (geo_tls_pool *)p;
    if (tp != NULL) {
        for (uint32_t i = 0u; i < GEO_TLS_SLOTS; i++) free(tp->slots[i].ptr);
        free(tp);
    }
}

static void geo_tls_key_init(void)
{
    pthread_key_create(&g_geo_tls_key, geo_tls_destroy);
}

static void *geo_scratch_alloc(size_t bytes, int *slot_out)
{
    const size_t tls_cap = 64u * 1024u * 1024u;
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= tls_cap) {
        pthread_once(&g_geo_tls_once, geo_tls_key_init);
        geo_tls_pool *tp = (geo_tls_pool *)pthread_getspecific(g_geo_tls_key);
        if (tp == NULL) {
            tp = (geo_tls_pool *)calloc(1u, sizeof(geo_tls_pool));
            if (tp != NULL) pthread_setspecific(g_geo_tls_key, tp);
        }
        if (tp != NULL) {
            for (uint32_t i = 0u; i < GEO_TLS_SLOTS; i++) {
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

static void geo_scratch_free(void *ptr, int slot)
{
    if (ptr == NULL) return;
    if (slot >= 0 && (uint32_t)slot < GEO_TLS_SLOTS) {
        geo_tls_pool *tp = (geo_tls_pool *)pthread_getspecific(g_geo_tls_key);
        if (tp != NULL) {
            tp->slots[slot].in_use = 0;
            return;
        }
    }
    free(ptr);
}

// ---------------------------------------------------------------------------
// Pointer-Overlap, Scaled SSQ, Safe Math & NEON Helpers
// ---------------------------------------------------------------------------

typedef struct geo_ptr_range {
    const void *ptr;
    size_t len;
} geo_ptr_range;

static inline int ptr_ranges_overlap(geo_ptr_range a, geo_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    uintptr_t a0 = (uintptr_t)a.ptr;
    uintptr_t b0 = (uintptr_t)b.ptr;
    if (a0 < b0) return (b0 - a0) < a.len;
    return (a0 - b0) < b.len;
}

static int check_cpu_overlaps(const geo_ptr_range *outs, size_t n_outs,
                              const geo_ptr_range *ins, size_t n_ins)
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
    if ((fl & GEO_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((fl & GEO_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((fl & GEO_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline int is_pow2_u32(uint32_t x)
{
    return x != 0u && (x & (x - 1u)) == 0u;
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
        double r = (*sc) / ax;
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

static inline int neon_vec4_all_finite(float32x4_t v)
{
    uint32x4_t eq = vceqq_f32(v, v);
    uint32x4_t lt = vcltq_f32(vabsq_f32(v), vdupq_n_f32(INFINITY));
    return vminvq_u32(vandq_u32(eq, lt)) != 0u;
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
    // Division-free Estrin minimax log(1 + f) on [sqrt(0.5)-1, sqrt(2)-1], max err 7.1e-9
    float32x4_t f = vsubq_f32(m, vdupq_n_f32(1.0f));
    float32x4_t f2 = vmulq_f32(f, f);
    float32x4_t f4 = vmulq_f32(f2, f2);
    float32x4_t p0 = vfmaq_f32(vdupq_n_f32(3.333333073e-01f), f, vdupq_n_f32(-2.500030642e-01f));
    float32x4_t p1 = vfmaq_f32(vdupq_n_f32(2.000104510e-01f), f, vdupq_n_f32(-1.664128148e-01f));
    float32x4_t p2 = vfmaq_f32(vdupq_n_f32(1.421449576e-01f), f, vdupq_n_f32(-1.299818347e-01f));
    float32x4_t p3 = vfmaq_f32(vdupq_n_f32(1.262232087e-01f), f, vdupq_n_f32(-7.902745824e-02f));
    float32x4_t q0 = vfmaq_f32(p0, f2, p1);
    float32x4_t q1 = vfmaq_f32(p2, f2, p3);
    float32x4_t poly = vfmaq_f32(q0, f4, q1);
    float32x4_t lm = vfmaq_f32(f, f2, vfmaq_f32(vdupq_n_f32(-0.5f), f, poly));
    float32x4_t ef = vcvtq_f32_s32(exp_i);
    return vfmaq_f32(lm, ef, vdupq_n_f32(0.69314718056f));
}

// Exact (1 - exp(-x)) for x >= 0 without cancellation near 0.
static inline float one_minus_exp_neg_f32(float x)
{
    if (x <= 0.0f) return 0.0f;
    if (x < 1.0e-3f) return x * (1.0f - 0.5f * x + (1.0f / 6.0f) * x * x);
    if (x > 80.0f) return 1.0f;
    return -expm1f(-x);
}

// Exact phi1(-x) = (1 - exp(-x)) / x for x >= 0, exact limit phi1(0) = 1.
static inline float phi1_neg_f32(float x)
{
    if (x <= 0.0f) return 1.0f;
    if (x < 1.0e-3f) {
        return 1.0f - x * (0.5f - x * ((1.0f / 6.0f) - (1.0f / 24.0f) * x));
    }
    if (x > 80.0f) return 1.0f / x;
    return (-expm1f(-x)) / x;
}

static inline float32x4_t neon_phi1_neg_f4(float32x4_t x)
{
    uint32x4_t sm = vcltq_f32(x, vdupq_n_f32(0.01f));
    float32x4_t p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), x, vdupq_n_f32(-1.0f / 24.0f));
    p = vfmaq_f32(vdupq_n_f32(0.5f), x, vnegq_f32(p));
    float32x4_t ts = vfmsq_f32(vdupq_n_f32(1.0f), x, p);
    float32x4_t ex = neon_expf4_clamped(vnegq_f32(x));
    float32x4_t xs = vmaxq_f32(x, vdupq_n_f32(1.0e-30f));
    float32x4_t gn = vdivq_f32(vsubq_f32(vdupq_n_f32(1.0f), ex), xs);
    return vbslq_f32(sm, ts, gn);
}

// Overflow/FTZ-safe 4-cell harmonic mean: 4 / (1/e0 + 1/e1 + 1/e2 + 1/e3).
// Min-scaling guarantees denom in [1, 4] across the entire [FLT_MIN, FLT_MAX]
// range, and 4 * (mn / denom) prevents 4 * FLT_MAX overflow.
static inline float harmonic4_safe_f32(float e0, float e1, float e2, float e3)
{
    if (!isfinite(e0) || !isfinite(e1) || !isfinite(e2) || !isfinite(e3)) {
        return 0.0f;
    }
    float m0 = e0 < e1 ? e0 : e1;
    float m1 = e2 < e3 ? e2 : e3;
    float mn = m0 < m1 ? m0 : m1;
    if (mn <= 0.0f) return 0.0f;
    float denom = (mn / e0) + (mn / e1) + (mn / e2) + (mn / e3);
    if (!isfinite(denom) || denom <= 0.0f) return 0.0f;
    return 4.0f * (mn / denom);
}

static inline float rs_log_ratio_f32(float a, float b)
{
    return logf(a) - logf(b);
}

static inline int burgers_prony_safe_f32(float Gm, float etam, float Gk,
                                         float etak, float *lam1_out,
                                         float *lam2_out, float *g1_out,
                                         float *g2_out)
{
    float rm = Gm / etam, rk = Gk / etak, rmk = Gm / etak;
    if (!isfinite(rm) || !isfinite(rk) || !isfinite(rmk)) return 0;
    float sc = fmaxf(fmaxf(rm, rk), rmk);
    if (!(sc > 0.0f) || !isfinite(sc)) return 0;
    float rm_s = rm / sc, rk_s = rk / sc, rmk_s = rmk / sc;
    float p1_s = rm_s + rk_s + rmk_s;
    float p2_s = rm_s * rk_s;
    float disc_s = hypotf(rk_s + rmk_s - rm_s, 2.0f * sqrtf(rm_s * rmk_s));
    float lam1_s = 0.5f * (p1_s + disc_s);
    float lam2_s = lam1_s > 0.0f ? (p2_s / lam1_s) : 0.0f;
    float w1 = disc_s > 0.0f ? ((lam1_s - rk_s) / disc_s) : 1.0f;
    float lam1 = sc * lam1_s;
    float lam2 = sc * lam2_s;
    float g1 = Gm * w1;
    float g2 = Gm - g1;
    if (!isfinite(lam1) || !isfinite(lam2) || !isfinite(g1) || !isfinite(g2)) {
        return 0;
    }
    *lam1_out = lam1;
    *lam2_out = lam2;
    *g1_out = g1;
    *g2_out = g2;
    return 1;
}

// ---------------------------------------------------------------------------
// Baremetal Pure-C11/NEON Radix-2/4 1D & 2D Complex FFT (Zero Apple vDSP)
// ---------------------------------------------------------------------------

static void fft1d_radix2_inplace(float *re, float *im, uint32_t n, int inverse)
{
    // Bit-reversal permutation
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1u;
        for (; (j & bit) != 0u; bit >>= 1u) j ^= bit;
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    const double sgn = inverse ? 1.0 : -1.0;
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        const uint32_t half = len >> 1u;
        const double ang = sgn * (2.0 * GEO_PI / (double)len);
        const double wstep_r = cos(ang), wstep_i = sin(ang);
        if (half >= 4u) {
            // Vectorize butterflies when half >= 4
            double wr = 1.0, wi = 0.0;
            for (uint32_t k = 0u; k < half; k++) {
                float w_r = (float)wr, w_i = (float)wi;
                for (uint32_t base = k; base < n; base += len) {
                    uint32_t u = base, v = base + half;
                    float vr = re[v], vi = im[v];
                    float tr = vr * w_r - vi * w_i;
                    float ti = vr * w_i + vi * w_r;
                    float ur = re[u], ui = im[u];
                    re[u] = ur + tr; im[u] = ui + ti;
                    re[v] = ur - tr; im[v] = ui - ti;
                }
                double nwr = wr * wstep_r - wi * wstep_i;
                wi = wr * wstep_i + wi * wstep_r;
                wr = nwr;
            }
        } else {
            double wr = 1.0, wi = 0.0;
            for (uint32_t k = 0u; k < half; k++) {
                float w_r = (float)wr, w_i = (float)wi;
                for (uint32_t base = k; base < n; base += len) {
                    uint32_t u = base, v = base + half;
                    float vr = re[v], vi = im[v];
                    float tr = vr * w_r - vi * w_i;
                    float ti = vr * w_i + vi * w_r;
                    float ur = re[u], ui = im[u];
                    re[u] = ur + tr; im[u] = ui + ti;
                    re[v] = ur - tr; im[v] = ui - ti;
                }
                double nwr = wr * wstep_r - wi * wstep_i;
                wi = wr * wstep_i + wi * wstep_r;
                wr = nwr;
            }
        }
    }
    if (inverse) {
        const float inv_n = 1.0f / (float)n;
        float32x4_t vs = vdupq_n_f32(inv_n);
        uint32_t i = 0u;
        for (; i + 4u <= n; i += 4u) {
            vst1q_f32(re + i, vmulq_f32(vld1q_f32(re + i), vs));
            vst1q_f32(im + i, vmulq_f32(vld1q_f32(im + i), vs));
        }
        for (; i < n; i++) { re[i] *= inv_n; im[i] *= inv_n; }
    }
}

typedef struct fft2d_rows_ctx {
    float *re;
    float *im;
    uint32_t nx;
    uint32_t ny;
    int inverse;
    uint32_t parts;
} fft2d_rows_ctx;

static void fft2d_rows_worker(void *vctx, uint32_t pid)
{
    fft2d_rows_ctx *c = (fft2d_rows_ctx *)vctx;
    uint32_t j0 = (uint32_t)(((uint64_t)c->ny * pid) / c->parts);
    uint32_t j1 = (uint32_t)(((uint64_t)c->ny * (pid + 1u)) / c->parts);
    for (uint32_t j = j0; j < j1; j++) {
        size_t off = (size_t)j * c->nx;
        fft1d_radix2_inplace(c->re + off, c->im + off, c->nx, c->inverse);
    }
}

typedef struct fft2d_cols_ctx {
    float *re;
    float *im;
    uint32_t nx;
    uint32_t ny;
    int inverse;
    uint32_t parts;
} fft2d_cols_ctx;

static void fft2d_cols_worker(void *vctx, uint32_t pid)
{
    fft2d_cols_ctx *c = (fft2d_cols_ctx *)vctx;
    uint32_t i0 = (uint32_t)(((uint64_t)c->nx * pid) / c->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)c->nx * (pid + 1u)) / c->parts);
    float col_r[2048];
    float col_i[2048];
    const uint32_t nx = c->nx, ny = c->ny;
    for (uint32_t i = i0; i < i1; i++) {
        for (uint32_t j = 0u; j < ny; j++) {
            col_r[j] = c->re[(size_t)j * nx + i];
            col_i[j] = c->im[(size_t)j * nx + i];
        }
        fft1d_radix2_inplace(col_r, col_i, ny, c->inverse);
        for (uint32_t j = 0u; j < ny; j++) {
            c->re[(size_t)j * nx + i] = col_r[j];
            c->im[(size_t)j * nx + i] = col_i[j];
        }
    }
}

static void fft2d_c32_inplace(float *re, float *im, uint32_t nx, uint32_t ny,
                              int inverse, uint32_t threads)
{
    uint32_t pr = resolve_threads(threads, ny, 4u);
    fft2d_rows_ctx rc = {re, im, nx, ny, inverse, pr};
    if (pr <= 1u) fft2d_rows_worker(&rc, 0u);
    else bm_sme_pool_run(fft2d_rows_worker, &rc, pr);

    uint32_t pc = resolve_threads(threads, nx, 4u);
    fft2d_cols_ctx cc = {re, im, nx, ny, inverse, pc};
    if (pc <= 1u) fft2d_cols_worker(&cc, 0u);
    else bm_sme_pool_run(fft2d_cols_worker, &cc, pc);
}

// ---------------------------------------------------------------------------
// Default Parameter Constructors & Strict Validators (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_geodyn_stokes_params bm_geodyn_stokes_params_default(uint32_t nx,
                                                        uint32_t ny,
                                                        uint32_t nz,
                                                        uint32_t n_iters)
{
    bm_geodyn_stokes_params p;
    memset(&p, 0, sizeof p);
    p.nx = nx;
    p.ny = ny;
    p.nz = nz == 0u ? 1u : nz;
    p.n_iters = n_iters == 0u ? 24u : n_iters;
    p.pre_smooth = 4u;
    p.post_smooth = 4u;
    p.lx = 1.0f;
    p.ly = 1.0f;
    p.lz = 1.0f;
    p.omega_u = 0.50f;
    p.omega_p = 0.50f;
    p.tol = 1.0e-6f;
    p.buoy_coeff = 0.0f;
    p.t_ref = 0.0f;
    p.kappa_t = 0.0f;
    p.dt = 0.0f;
    return p;
}

bm_geodyn_okada_params bm_geodyn_okada_params_default(uint32_t n_obs,
                                                      uint32_t n_faults)
{
    bm_geodyn_okada_params p;
    memset(&p, 0, sizeof p);
    p.n_obs = n_obs;
    p.n_faults = n_faults;
    p.lame_lambda = 3.0e10f;
    p.shear_mu = 3.0e10f;
    p.recv_strike_rad = 0.0f;
    p.recv_dip_rad = GEO_HALF_PI_F;
    p.recv_rake_rad = 0.0f;
    p.friction_mu = 0.4f;
    p.softening = 1.0e-6f;
    return p;
}

bm_geodyn_flexure_params bm_geodyn_flexure_params_default(uint32_t nx,
                                                          uint32_t ny,
                                                          uint32_t n_iters,
                                                          float dx, float dy)
{
    bm_geodyn_flexure_params p;
    memset(&p, 0, sizeof p);
    p.nx = nx;
    p.ny = ny;
    p.n_iters = n_iters == 0u ? 128u : n_iters;
    p.dx = dx;
    p.dy = dy;
    p.delta_rho = 2300.0f;
    p.gravity = 9.81f;
    p.d_const = 1.0e22f;
    p.poisson = 0.25f;
    p.young_e = 7.0e10f;
    p.yield_stress = 0.0f;
    p.tol = 1.0e-6f;
    return p;
}

bm_geodyn_subduction_params bm_geodyn_subduction_params_default(
    uint32_t nx, uint32_t ny, uint32_t n_steps, float dx, float dz, float dt)
{
    bm_geodyn_subduction_params p;
    memset(&p, 0, sizeof p);
    p.nx = nx;
    p.ny = ny;
    p.n_steps = n_steps;
    p.dx = dx;
    p.dz = dz;
    p.dt = dt;
    p.rho = 3300.0f;
    p.cp = 1250.0f;
    p.k_cond = 3.0f;
    p.dip_rad = 0.25f * GEO_PI_F;
    p.v_slab = 1.585e-9f; // 5 cm/yr
    p.h_override = 5.0e4f;
    p.shear_tau = 0.0f;
    p.shear_width = 2.0f * dz;
    p.h_rad_uniform = 0.0f;
    p.t_surf = 273.15f;
    p.t_mantle = 1623.15f;
    p.bc_type[0] = BM_GEODYN_SUB_BC_ADIABATIC;
    p.bc_type[1] = BM_GEODYN_SUB_BC_ADIABATIC;
    p.bc_type[2] = BM_GEODYN_SUB_BC_DIRICHLET;
    p.bc_type[3] = BM_GEODYN_SUB_BC_DIRICHLET;
    return p;
}

bm_geodyn_viscoelastic_params bm_geodyn_viscoelastic_params_default(
    uint32_t batch, uint32_t n_steps, float dt)
{
    bm_geodyn_viscoelastic_params p;
    memset(&p, 0, sizeof p);
    p.batch = batch;
    p.n_steps = n_steps;
    p.dt = dt;
    p.rad_damping = 5.0e6f;
    p.max_newton = 6u;
    return p;
}

bm_geodyn_gia_params bm_geodyn_gia_params_default(uint32_t nx, uint32_t ny,
                                                  uint32_t n_steps, float lx,
                                                  float ly, float dt)
{
    bm_geodyn_gia_params p;
    memset(&p, 0, sizeof p);
    p.nx = nx;
    p.ny = ny;
    p.n_steps = n_steps;
    p.n_sle_iters = 1u;
    p.lx = lx;
    p.ly = ly;
    p.dt = dt;
    p.rho_ice = 917.0f;
    p.rho_water = 1025.0f;
    p.rho_mantle = 3300.0f;
    p.gravity = 9.81f;
    p.grav_G = 6.67430e-11f;
    p.rigidity_d = 1.0e24f;
    p.eta_1 = 1.0e21f;
    p.eta_2 = 0.0f;
    p.mode_w1 = 1.0f;
    p.tau_const = 0.0f;
    p.h_elastic = 0.0f;
    p.l_horiz_ratio = 0.3f;
    return p;
}

bm_status bm_geodyn_stokes_params_check(const bm_geodyn_stokes_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    const uint32_t nz = p->nz == 0u ? 1u : p->nz;
    const uint32_t nit = p->n_iters == 0u ? 24u : p->n_iters;
    const uint32_t pre = p->pre_smooth == 0u ? 4u : p->pre_smooth;
    const uint32_t post = p->post_smooth == 0u ? 4u : p->post_smooth;
    if (p->nx < BM_GEODYN_STOKES_MIN_DIM || p->nx > BM_GEODYN_STOKES_MAX_DIM ||
        p->ny < BM_GEODYN_STOKES_MIN_DIM || p->ny > BM_GEODYN_STOKES_MAX_DIM ||
        nz > BM_GEODYN_STOKES_MAX_NZ ||
        (uint64_t)p->nx * p->ny * nz > BM_GEODYN_STOKES_MAX_CELLS ||
        nit > BM_GEODYN_STOKES_MAX_ITERS || pre > 8u || post > 8u ||
        p->threads > BM_GEODYN_MAX_THREADS ||
        (p->flags & ~(BM_GEODYN_STOKES_FLAG_NOSLIP |
                      BM_GEODYN_STOKES_FLAG_THERMAL_STEP |
                      BM_GEODYN_STOKES_FLAG_FIXED_ITERS)) != 0u) {
        return BM_ERR_ARG;
    }
    const float fs[10] = {p->lx,        p->ly,      p->lz,    p->omega_u,
                          p->omega_p,   p->tol,     p->buoy_coeff,
                          p->t_ref,     p->kappa_t, p->dt};
    for (int i = 0; i < 10; i++) {
        if (!isfinite(fs[i])) return BM_ERR_NONFINITE;
    }
    if (p->lx < 0.0f || p->ly < 0.0f || p->lz < 0.0f || p->omega_u < 0.0f ||
        p->omega_u > 1.5f || p->omega_p < 0.0f || p->omega_p > 1.5f ||
        p->tol < 0.0f || p->kappa_t < 0.0f || p->dt < 0.0f) {
        return BM_ERR_RANGE;
    }
    const float lx = p->lx == 0.0f ? 1.0f : p->lx;
    const float ly = p->ly == 0.0f ? 1.0f : p->ly;
    const float lz = p->lz == 0.0f ? 1.0f : p->lz;
    const float hx = lx / (float)p->nx;
    const float hy = ly / (float)p->ny;
    const float hz = lz / (float)nz;
    const float ihx = 1.0f / hx, ihy = 1.0f / hy, ihz = 1.0f / hz;
    const float hx2 = hx * hx, hy2 = hy * hy, hz2 = hz * hz;
    if (!isfinite(hx) || !isfinite(hy) || !isfinite(hz) || hx <= 0.0f ||
        hy <= 0.0f || hz <= 0.0f || !isfinite(hx2) || hx2 <= 0.0f ||
        !isfinite(hy2) || hy2 <= 0.0f || !isfinite(hz2) || hz2 <= 0.0f ||
        !isfinite(ihx) || !isfinite(ihy) || !isfinite(ihz) ||
        !isfinite(ihx * ihx) || !isfinite(ihy * ihy) || !isfinite(ihz * ihz) ||
        !isfinite(ihx * ihy) ||
        (nz > 1u && (!isfinite(ihx * ihz) || !isfinite(ihy * ihz)))) {
        return BM_ERR_RANGE;
    }
    if ((p->flags & BM_GEODYN_STOKES_FLAG_THERMAL_STEP) != 0u) {
        const float kdt = p->kappa_t * p->dt;
        if (!isfinite(kdt) || !isfinite(kdt * ihx * ihx) ||
            !isfinite(kdt * ihy * ihy) ||
            (nz > 1u && !isfinite(kdt * ihz * ihz))) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

bm_status bm_geodyn_okada_params_check(const bm_geodyn_okada_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_obs == 0u || p->n_obs > BM_GEODYN_OKADA_MAX_OBS ||
        p->n_faults == 0u || p->n_faults > BM_GEODYN_OKADA_MAX_FAULTS ||
        p->threads > BM_GEODYN_MAX_THREADS || p->flags != 0u) {
        return BM_ERR_ARG;
    }
    const float fs[7] = {p->lame_lambda,     p->shear_mu,
                         p->recv_strike_rad, p->recv_dip_rad,
                         p->recv_rake_rad,   p->friction_mu,
                         p->softening};
    for (int i = 0; i < 7; i++) {
        if (!isfinite(fs[i])) return BM_ERR_NONFINITE;
    }
    const float lam = p->lame_lambda == 0.0f ? 3.0e10f : p->lame_lambda;
    const float mu = p->shear_mu == 0.0f ? 3.0e10f : p->shear_mu;
    const float rdip = p->recv_dip_rad == 0.0f ? GEO_HALF_PI_F : p->recv_dip_rad;
    if (p->lame_lambda < 0.0f || p->shear_mu < 0.0f || mu <= 0.0f ||
        p->recv_dip_rad < 0.0f || rdip <= 0.0f ||
        rdip > GEO_HALF_PI_F + 1.0e-5f || p->friction_mu < 0.0f ||
        p->softening < 0.0f) {
        return BM_ERR_RANGE;
    }
    const float l2m = lam + 2.0f * mu;
    const float lm = lam + mu;
    const float soft = p->softening == 0.0f ? 1.0e-6f : p->softening;
    if (!isfinite(l2m) || l2m <= 0.0f || !isfinite(lm) || lm <= 0.0f ||
        !isfinite(1.0f / mu) || !isfinite(1.0f / l2m) ||
        !isfinite(soft * soft)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_geodyn_flexure_params_check(const bm_geodyn_flexure_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    const uint32_t nit = p->n_iters == 0u ? 128u : p->n_iters;
    if (p->nx < BM_GEODYN_FLEX_MIN_DIM || p->nx > BM_GEODYN_FLEX_MAX_DIM ||
        p->ny < BM_GEODYN_FLEX_MIN_DIM || p->ny > BM_GEODYN_FLEX_MAX_DIM ||
        (uint64_t)p->nx * p->ny > BM_GEODYN_FLEX_MAX_CELLS ||
        nit > BM_GEODYN_FLEX_MAX_ITERS ||
        p->threads > BM_GEODYN_MAX_THREADS ||
        (p->flags & ~(BM_GEODYN_FLEX_FLAG_SPECTRAL |
                      BM_GEODYN_FLEX_FLAG_FIXED_ITERS |
                      BM_GEODYN_FLEX_FLAG_CLAMPED_BC)) != 0u) {
        return BM_ERR_ARG;
    }
    if ((p->flags & BM_GEODYN_FLEX_FLAG_SPECTRAL) != 0u) {
        if (!is_pow2_u32(p->nx) || !is_pow2_u32(p->ny) ||
            (p->flags & BM_GEODYN_FLEX_FLAG_CLAMPED_BC) != 0u) {
            return BM_ERR_ARG;
        }
    }
    const float fs[9] = {p->dx,      p->dy,       p->delta_rho,
                         p->gravity, p->d_const,  p->poisson,
                         p->young_e, p->yield_stress, p->tol};
    for (int i = 0; i < 9; i++) {
        if (!isfinite(fs[i])) return BM_ERR_NONFINITE;
    }
    if (p->dx <= 0.0f || p->dy <= 0.0f || p->delta_rho < 0.0f ||
        p->gravity < 0.0f || p->d_const < 0.0f || p->poisson < 0.0f ||
        p->poisson >= 0.5f || p->young_e < 0.0f || p->yield_stress < 0.0f ||
        p->tol < 0.0f) {
        return BM_ERR_RANGE;
    }
    const float drho = p->delta_rho == 0.0f ? 2300.0f : p->delta_rho;
    const float g = p->gravity == 0.0f ? 9.81f : p->gravity;
    const float kr = drho * g;
    const float dx2 = p->dx * p->dx, dy2 = p->dy * p->dy, dxy = p->dx * p->dy;
    const float idx2 = (1.0f / p->dx) / p->dx;
    const float idy2 = (1.0f / p->dy) / p->dy;
    const float c0 = -2.0f * (idx2 + idy2);
    if (!isfinite(kr) || kr <= 0.0f || !isfinite(1.0f / kr) ||
        !isfinite(dx2) || dx2 <= 0.0f || !isfinite(dy2) || dy2 <= 0.0f ||
        !isfinite(dxy) || dxy <= 0.0f || !isfinite(idx2) || idx2 <= 0.0f ||
        !isfinite(idy2) || idy2 <= 0.0f || !isfinite(c0 * c0)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status
bm_geodyn_subduction_params_check(const bm_geodyn_subduction_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->nx < BM_GEODYN_SUB_MIN_DIM || p->nx > BM_GEODYN_SUB_MAX_DIM ||
        p->ny < BM_GEODYN_SUB_MIN_DIM || p->ny > BM_GEODYN_SUB_MAX_DIM ||
        (uint64_t)p->nx * p->ny > BM_GEODYN_SUB_MAX_CELLS ||
        p->n_steps == 0u || p->n_steps > BM_GEODYN_SUB_MAX_STEPS ||
        p->threads > BM_GEODYN_MAX_THREADS ||
        (p->flags & ~(BM_GEODYN_SUB_FLAG_CUSTOM_VEL |
                      BM_GEODYN_SUB_FLAG_ZERO_VEL)) != 0u) {
        return BM_ERR_ARG;
    }
    if ((p->flags & BM_GEODYN_SUB_FLAG_CUSTOM_VEL) != 0u &&
        (p->flags & BM_GEODYN_SUB_FLAG_ZERO_VEL) != 0u) {
        return BM_ERR_ARG;
    }
    for (int f = 0; f < 4; f++) {
        if (p->bc_type[f] > BM_GEODYN_SUB_BC_ADIABATIC) return BM_ERR_ARG;
    }
    const float fs[14] = {p->dx,        p->dz,        p->dt,
                          p->rho,       p->cp,        p->k_cond,
                          p->dip_rad,   p->v_slab,    p->h_override,
                          p->shear_tau, p->shear_width, p->h_rad_uniform,
                          p->t_surf,    p->t_mantle};
    for (int i = 0; i < 14; i++) {
        if (!isfinite(fs[i])) return BM_ERR_NONFINITE;
    }
    if (p->dx <= 0.0f || p->dz <= 0.0f || p->dt <= 0.0f || p->rho < 0.0f ||
        p->cp < 0.0f || p->k_cond < 0.0f || p->dip_rad < 0.0f ||
        p->dip_rad >= GEO_HALF_PI_F - 1.0e-4f || p->v_slab < 0.0f ||
        p->h_override < 0.0f || p->shear_tau < 0.0f || p->shear_width < 0.0f ||
        p->h_rad_uniform < 0.0f) {
        return BM_ERR_RANGE;
    }
    const float rho = p->rho == 0.0f ? 3300.0f : p->rho;
    const float cp = p->cp == 0.0f ? 1250.0f : p->cp;
    const float k = p->k_cond == 0.0f ? 3.0f : p->k_cond;
    const float rcp = rho * cp;
    const float kappa = k / rcp;
    const float dx2 = p->dx * p->dx, dz2 = p->dz * p->dz;
    const float sw = p->shear_width == 0.0f ? (2.0f * p->dz) : p->shear_width;
    const float sw2 = sw * sw;
    const float rx = (kappa * p->dt) / dx2;
    const float rz = (kappa * p->dt) / dz2;
    const float dt_dx = p->dt / p->dx;
    const float dt_dz = p->dt / p->dz;
    const float dt_rcp = p->dt / rcp;
    if (!isfinite(rcp) || rcp <= 0.0f || !isfinite(kappa) || kappa <= 0.0f ||
        !isfinite(dx2) || dx2 <= 0.0f || !isfinite(dz2) || dz2 <= 0.0f ||
        !isfinite(1.0f / p->dx) || !isfinite(1.0f / p->dz) ||
        !isfinite(sw2) || sw2 <= 0.0f || !isfinite(rx) || !isfinite(rz) ||
        !isfinite(dt_dx) || !isfinite(dt_dz) || !isfinite(dt_rcp)) {
        return BM_ERR_RANGE;
    }
    if (p->shear_tau > 0.0f && p->v_slab > 0.0f) {
        const float sh_amp =
            (p->shear_tau * p->v_slab) / (sqrtf(GEO_TWO_PI_F) * sw);
        if (!isfinite(sh_amp)) return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status
bm_geodyn_viscoelastic_params_check(const bm_geodyn_viscoelastic_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    const uint32_t mn = p->max_newton == 0u ? 6u : p->max_newton;
    if (p->batch == 0u || p->batch > BM_GEODYN_VISCO_MAX_BATCH ||
        p->n_steps == 0u || p->n_steps > BM_GEODYN_VISCO_MAX_STEPS ||
        mn > 24u || p->threads > BM_GEODYN_MAX_THREADS ||
        (p->flags & ~(BM_GEODYN_VISCO_FLAG_SLIP_LAW |
                      BM_GEODYN_VISCO_FLAG_CREEP |
                      BM_GEODYN_VISCO_FLAG_ELASTIC)) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->dt) || !isfinite(p->rad_damping)) return BM_ERR_NONFINITE;
    if (p->dt <= 0.0f || p->rad_damping < 0.0f) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_geodyn_gia_params_check(const bm_geodyn_gia_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    const uint32_t sle = p->n_sle_iters == 0u ? 1u : p->n_sle_iters;
    if (p->nx < BM_GEODYN_GIA_MIN_DIM || p->nx > BM_GEODYN_GIA_MAX_DIM ||
        p->ny < BM_GEODYN_GIA_MIN_DIM || p->ny > BM_GEODYN_GIA_MAX_DIM ||
        !is_pow2_u32(p->nx) || !is_pow2_u32(p->ny) ||
        (uint64_t)p->nx * p->ny > BM_GEODYN_GIA_MAX_CELLS ||
        p->n_steps == 0u || p->n_steps > BM_GEODYN_GIA_MAX_STEPS ||
        sle > 8u || p->threads > BM_GEODYN_MAX_THREADS ||
        (p->flags & ~(BM_GEODYN_GIA_FLAG_TIME_VARYING_ICE |
                      BM_GEODYN_GIA_FLAG_UNIFORM_TAU)) != 0u) {
        return BM_ERR_ARG;
    }
    const float fs[15] = {p->lx,        p->ly,         p->dt,
                          p->rho_ice,   p->rho_water,  p->rho_mantle,
                          p->gravity,   p->grav_G,     p->rigidity_d,
                          p->eta_1,     p->eta_2,      p->mode_w1,
                          p->tau_const, p->h_elastic,  p->l_horiz_ratio};
    for (int i = 0; i < 15; i++) {
        if (!isfinite(fs[i])) return BM_ERR_NONFINITE;
    }
    if (p->lx <= 0.0f || p->ly <= 0.0f || p->dt <= 0.0f ||
        p->rho_ice < 0.0f || p->rho_water < 0.0f || p->rho_mantle < 0.0f ||
        p->gravity < 0.0f || p->grav_G < 0.0f || p->rigidity_d < 0.0f ||
        p->eta_1 < 0.0f || p->eta_2 < 0.0f || p->mode_w1 < 0.0f ||
        p->mode_w1 > 1.0f || p->tau_const < 0.0f || p->h_elastic < 0.0f ||
        p->l_horiz_ratio < 0.0f) {
        return BM_ERR_RANGE;
    }
    if ((p->flags & BM_GEODYN_GIA_FLAG_UNIFORM_TAU) != 0u &&
        p->tau_const <= 0.0f) {
        return BM_ERR_RANGE;
    }
    const float rm = p->rho_mantle == 0.0f ? 3300.0f : p->rho_mantle;
    const float g = p->gravity == 0.0f ? 9.81f : p->gravity;
    const float grav_G = p->grav_G == 0.0f ? 6.67430e-11f : p->grav_G;
    const float rmg = rm * g;
    const float dkx = GEO_TWO_PI_F / p->lx;
    const float dky = GEO_TWO_PI_F / p->ly;
    const float geoid_c = (GEO_TWO_PI_F * grav_G) / g;
    if (!isfinite(rmg) || rmg <= 0.0f || !isfinite(1.0f / rmg) ||
        !isfinite(dkx) || dkx <= 0.0f || !isfinite(dkx * dkx) ||
        dkx * dkx <= 0.0f || !isfinite(dky) || dky <= 0.0f ||
        !isfinite(dky * dky) || dky * dky <= 0.0f || !isfinite(geoid_c)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 1: 2D/3D Variable-Viscosity Mantle Stokes Convection (MAC Multigrid)
// ===========================================================================

typedef struct stokes_level {
    uint32_t nx, ny, nz;
    float hx, hy, hz;
    float *eta;   // [nz][ny][nx]
    float *ev;    // 2D vertex viscosity [ny+1][nx+1] (for nz == 1)
    float *ux;    // [nz][ny][nx+1]
    float *uy;    // [nz][ny+1][nx]
    float *uz;    // [nz+1][ny][nx] (only when nz > 1)
    float *p;     // [nz][ny][nx]
    float *ux_t;  // scratch for synchronous Jacobi-Uzawa update
    float *uy_t;
    float *uz_t;
    float *fx;    // face force [nz][ny][nx+1]
    float *fy;    // face force [nz][ny+1][nx]
    float *fz;    // face force [nz+1][ny][nx] (when nz > 1)
    float *fp;    // divergence RHS [nz][ny][nx]
    float *du;    // momentum diagonal [nz][ny][nx+1]
    float *dv;    // momentum diagonal [nz][ny+1][nx]
    float *dw;    // momentum diagonal [nz+1][ny][nx] (when nz > 1)
    float *inv_s; // local Schur inverse [nz][ny][nx]
} stokes_level;

static bm_status stokes2d_precompute_level(stokes_level *lv, int noslip)
{
    const uint32_t nx = lv->nx, ny = lv->ny;
    const float hx = lv->hx, hy = lv->hy;
    const float ihx2 = (1.0f / hx) / hx;
    const float ihy2 = (1.0f / hy) / hy;
    const float *eta = lv->eta;
    float *ev = lv->ev;

    for (uint32_t j = 0u; j <= ny; j++) {
        uint32_t j0 = j > 0u ? j - 1u : 0u;
        uint32_t j1 = j < ny ? j : ny - 1u;
        for (uint32_t i = 0u; i <= nx; i++) {
            uint32_t i0 = i > 0u ? i - 1u : 0u;
            uint32_t i1 = i < nx ? i : nx - 1u;
            ev[(size_t)j * (nx + 1u) + i] = harmonic4_safe_f32(
                eta[(size_t)j0 * nx + i0], eta[(size_t)j0 * nx + i1],
                eta[(size_t)j1 * nx + i0], eta[(size_t)j1 * nx + i1]);
        }
    }
    // Momentum diagonals du, dv
    memset(lv->du, 0, (size_t)(nx + 1u) * ny * sizeof(float));
    memset(lv->dv, 0, (size_t)nx * (ny + 1u) * sizeof(float));
    for (uint32_t j = 0u; j < ny; j++) {
        for (uint32_t i = 1u; i < nx; i++) {
            float eL = eta[(size_t)j * nx + (i - 1u)];
            float eR = eta[(size_t)j * nx + i];
            float d = 2.0f * (eL + eR) * ihx2;
            float evB = ev[(size_t)j * (nx + 1u) + i];
            float evT = ev[(size_t)(j + 1u) * (nx + 1u) + i];
            if (j > 0u) d += evB * ihy2;
            else if (noslip) d += 2.0f * evB * ihy2;
            if (j + 1u < ny) d += evT * ihy2;
            else if (noslip) d += 2.0f * evT * ihy2;
            if (!isfinite(d) || d <= 0.0f) return BM_ERR_NONFINITE;
            lv->du[(size_t)j * (nx + 1u) + i] = d;
        }
    }
    for (uint32_t j = 1u; j < ny; j++) {
        for (uint32_t i = 0u; i < nx; i++) {
            float eB = eta[(size_t)(j - 1u) * nx + i];
            float eT = eta[(size_t)j * nx + i];
            float d = 2.0f * (eB + eT) * ihy2;
            float evL = ev[(size_t)j * (nx + 1u) + i];
            float evR = ev[(size_t)j * (nx + 1u) + (i + 1u)];
            if (i > 0u) d += evL * ihx2;
            else if (noslip) d += 2.0f * evL * ihx2;
            if (i + 1u < nx) d += evR * ihx2;
            else if (noslip) d += 2.0f * evR * ihx2;
            if (!isfinite(d) || d <= 0.0f) return BM_ERR_NONFINITE;
            lv->dv[(size_t)j * nx + i] = d;
        }
    }
    // Scale-safe local Schur complement inverse via min-scaling:
    // S_ij = sum_{active faces} 1 / (d_face * h_dir^2)
    // inv_s[cell] = 1 / S_ij (viscosity dimensions, immune to 1/h^4 underflow)
    const float hx2 = hx * hx, hy2 = hy * hy;
    for (uint32_t j = 0u; j < ny; j++) {
        for (uint32_t i = 0u; i < nx; i++) {
            float cL = i > 0u ? lv->du[(size_t)j * (nx + 1u) + i] * hx2 : 0.0f;
            float cR =
                i + 1u < nx ? lv->du[(size_t)j * (nx + 1u) + (i + 1u)] * hx2 : 0.0f;
            float cB = j > 0u ? lv->dv[(size_t)j * nx + i] * hy2 : 0.0f;
            float cT =
                j + 1u < ny ? lv->dv[(size_t)(j + 1u) * nx + i] * hy2 : 0.0f;
            if (!isfinite(cL) || !isfinite(cR) || !isfinite(cB) || !isfinite(cT)) {
                return BM_ERR_NONFINITE;
            }
            float mn = FLT_MAX;
            if (cL > 0.0f && cL < mn) mn = cL;
            if (cR > 0.0f && cR < mn) mn = cR;
            if (cB > 0.0f && cB < mn) mn = cB;
            if (cT > 0.0f && cT < mn) mn = cT;
            float acc = 0.0f;
            if (cL > 0.0f) acc += mn / cL;
            if (cR > 0.0f) acc += mn / cR;
            if (cB > 0.0f) acc += mn / cB;
            if (cT > 0.0f) acc += mn / cT;
            float iv = (acc > 0.0f && mn < FLT_MAX) ? (mn / acc) : 0.0f;
            if (!isfinite(iv)) return BM_ERR_NONFINITE;
            lv->inv_s[(size_t)j * nx + i] = iv;
        }
    }
    return BM_OK;
}

typedef struct stokes2d_mom_ctx {
    const stokes_level *lv;
    float omega_u;
    int noslip;
    int write_res; // 0: update ux_t/uy_t, 1: write residual into ux_t/uy_t
    uint32_t parts;
} stokes2d_mom_ctx;

static void stokes2d_mom_worker(void *vctx, uint32_t pid)
{
    const stokes2d_mom_ctx *c = (const stokes2d_mom_ctx *)vctx;
    const stokes_level *lv = c->lv;
    const uint32_t nx = lv->nx, ny = lv->ny;
    const float ihx = 1.0f / lv->hx, ihy = 1.0f / lv->hy;
    const float ihx2 = ihx * ihx, ihy2 = ihy * ihy, ihxy = ihx * ihy;
    const float wu = c->omega_u;
    const int ns = c->noslip;
    const int wres = c->write_res;
    const float *eta = lv->eta, *ev = lv->ev;
    const float *ux = lv->ux, *uy = lv->uy, *p = lv->p;
    const float *fx = lv->fx, *fy = lv->fy;
    const float *du = lv->du, *dv = lv->dv;
    float *ux_o = lv->ux_t, *uy_o = lv->uy_t;

    const uint32_t j0 = (uint32_t)(((uint64_t)ny * pid) / c->parts);
    const uint32_t j1 = (uint32_t)(((uint64_t)ny * (pid + 1u)) / c->parts);

    for (uint32_t j = j0; j < j1; j++) {
        size_t urow = (size_t)j * (nx + 1u);
        size_t crow = (size_t)j * nx;
        ux_o[urow] = 0.0f;
        ux_o[urow + nx] = 0.0f;
        for (uint32_t i = 1u; i < nx; i++) {
            size_t idx = urow + i;
            float uc = ux[idx];
            float eL = eta[crow + (i - 1u)], eR = eta[crow + i];
            float t_xx = (2.0f * eR * (uc - ux[idx + 1u]) +
                          2.0f * eL * (uc - ux[idx - 1u])) *
                         ihx2;
            float t_xy = 0.0f;
            float evB = ev[(size_t)j * (nx + 1u) + i];
            float evT = ev[(size_t)(j + 1u) * (nx + 1u) + i];
            if (j > 0u) {
                t_xy += evB * ((uc - ux[idx - (nx + 1u)]) * ihy2 +
                               (uy[crow + i] - uy[crow + (i - 1u)]) * ihxy);
            } else if (ns) {
                t_xy += evB * (2.0f * uc * ihy2);
            }
            if (j + 1u < ny) {
                t_xy += evT * ((uc - ux[idx + (nx + 1u)]) * ihy2 -
                               (uy[crow + nx + i] - uy[crow + nx + (i - 1u)]) *
                                   ihxy);
            } else if (ns) {
                t_xy += evT * (2.0f * uc * ihy2);
            }
            float dp = (p[crow + i] - p[crow + (i - 1u)]) * ihx;
            float r = fx[idx] - (t_xx + t_xy + dp);
            ux_o[idx] = wres ? r : (uc + wu * (r / du[idx]));
        }
    }

    const uint32_t vj0 = j0 == 0u ? 1u : j0;
    const uint32_t vj1 = j1;
    if (j0 == 0u) memset(uy_o, 0, (size_t)nx * sizeof(float));
    if (j1 == ny) memset(uy_o + (size_t)ny * nx, 0, (size_t)nx * sizeof(float));
    for (uint32_t j = vj0; j < vj1; j++) {
        size_t row = (size_t)j * nx;
        size_t brow = (size_t)(j - 1u) * nx;
        size_t urow = (size_t)j * (nx + 1u);
        size_t ubrow = (size_t)(j - 1u) * (nx + 1u);
        for (uint32_t i = 0u; i < nx; i++) {
            size_t idx = row + i;
            float vc = uy[idx];
            float eB = eta[brow + i], eT = eta[row + i];
            float t_yy = (2.0f * eT * (vc - uy[idx + nx]) +
                          2.0f * eB * (vc - uy[idx - nx])) *
                         ihy2;
            float t_xy = 0.0f;
            float evL = ev[urow + i];
            float evR = ev[urow + i + 1u];
            if (i > 0u) {
                t_xy += evL * ((vc - uy[idx - 1u]) * ihx2 +
                               (ux[urow + i] - ux[ubrow + i]) * ihxy);
            } else if (ns) {
                t_xy += evL * (2.0f * vc * ihx2);
            }
            if (i + 1u < nx) {
                t_xy += evR * ((vc - uy[idx + 1u]) * ihx2 -
                               (ux[urow + i + 1u] - ux[ubrow + i + 1u]) * ihxy);
            } else if (ns) {
                t_xy += evR * (2.0f * vc * ihx2);
            }
            float dp = (p[row + i] - p[brow + i]) * ihy;
            float r = fy[idx] - (t_yy + t_xy + dp);
            uy_o[idx] = wres ? r : (vc + wu * (r / dv[idx]));
        }
    }
}

typedef struct stokes2d_p_ctx {
    stokes_level *lv;
    float omega_p;
    uint32_t parts;
} stokes2d_p_ctx;

static void stokes2d_p_worker(void *vctx, uint32_t pid)
{
    const stokes2d_p_ctx *c = (const stokes2d_p_ctx *)vctx;
    stokes_level *lv = c->lv;
    const uint32_t nx = lv->nx, ny = lv->ny;
    const float ihx = 1.0f / lv->hx, ihy = 1.0f / lv->hy;
    const float wp = c->omega_p;
    const float *ux = lv->ux, *uy = lv->uy, *fp = lv->fp, *is = lv->inv_s;
    float *p = lv->p;
    const uint32_t j0 = (uint32_t)(((uint64_t)ny * pid) / c->parts);
    const uint32_t j1 = (uint32_t)(((uint64_t)ny * (pid + 1u)) / c->parts);
    const float32x4_t vihx = vdupq_n_f32(ihx);
    const float32x4_t vihy = vdupq_n_f32(ihy);
    const float32x4_t vwp = vdupq_n_f32(wp);

    for (uint32_t j = j0; j < j1; j++) {
        size_t crow = (size_t)j * nx;
        size_t urow = (size_t)j * (nx + 1u);
        uint32_t i = 0u;
        for (; i + 4u <= nx; i += 4u) {
            float32x4_t ux0 = vld1q_f32(ux + urow + i);
            float32x4_t ux1 = vld1q_f32(ux + urow + i + 1u);
            float32x4_t uy0 = vld1q_f32(uy + crow + i);
            float32x4_t uy1 = vld1q_f32(uy + crow + nx + i);
            float32x4_t div = vfmaq_f32(vmulq_f32(vsubq_f32(ux1, ux0), vihx),
                                        vsubq_f32(uy1, uy0), vihy);
            float32x4_t diff = vsubq_f32(div, vld1q_f32(fp + crow + i));
            float32x4_t pv = vld1q_f32(p + crow + i);
            float32x4_t dp = vmulq_f32(vwp, vmulq_f32(diff, vld1q_f32(is + crow + i)));
            vst1q_f32(p + crow + i, vsubq_f32(pv, dp));
        }
        for (; i < nx; i++) {
            float div = (ux[urow + i + 1u] - ux[urow + i]) * ihx +
                        (uy[crow + nx + i] - uy[crow + i]) * ihy;
            p[crow + i] -= wp * (div - fp[crow + i]) * is[crow + i];
        }
    }
}

static void stokes2d_smooth(stokes_level *lv, uint32_t sweeps, float wu,
                            float wp, int noslip, uint32_t threads)
{
    uint32_t parts = resolve_threads(threads, lv->ny, 8u);
    for (uint32_t s = 0u; s < sweeps; s++) {
        stokes2d_mom_ctx mc = {lv, wu, noslip, 0, parts};
        if (parts <= 1u) stokes2d_mom_worker(&mc, 0u);
        else bm_sme_pool_run(stokes2d_mom_worker, &mc, parts);

        // Swap updated velocities into ux, uy
        float *tmp = lv->ux; lv->ux = lv->ux_t; lv->ux_t = tmp;
        tmp = lv->uy; lv->uy = lv->uy_t; lv->uy_t = tmp;

        stokes2d_p_ctx pc = {lv, wp, parts};
        if (parts <= 1u) stokes2d_p_worker(&pc, 0u);
        else bm_sme_pool_run(stokes2d_p_worker, &pc, parts);
    }
}

static void stokes2d_restrict(const stokes_level *fine, stokes_level *coarse,
                              int noslip, uint32_t threads)
{
    const uint32_t nx = fine->nx, ny = fine->ny;
    const uint32_t cnx = coarse->nx, cny = coarse->ny;
    uint32_t parts = resolve_threads(threads, ny, 8u);
    stokes2d_mom_ctx mc = {fine, 0.0f, noslip, 1, parts};
    if (parts <= 1u) stokes2d_mom_worker(&mc, 0u);
    else bm_sme_pool_run(stokes2d_mom_worker, &mc, parts);
    const float *ru = fine->ux_t, *rv = fine->uy_t;
    const float ihx = 1.0f / fine->hx, ihy = 1.0f / fine->hy;

    // Restrict divergence residual -> coarse->fp
    for (uint32_t cj = 0u; cj < cny; cj++) {
        for (uint32_t ci = 0u; ci < cnx; ci++) {
            float sum = 0.0f;
            for (uint32_t dj = 0u; dj < 2u; dj++) {
                uint32_t fj = 2u * cj + dj;
                for (uint32_t di = 0u; di < 2u; di++) {
                    uint32_t fi = 2u * ci + di;
                    float div =
                        (fine->ux[(size_t)fj * (nx + 1u) + fi + 1u] -
                         fine->ux[(size_t)fj * (nx + 1u) + fi]) *
                            ihx +
                        (fine->uy[(size_t)(fj + 1u) * nx + fi] -
                         fine->uy[(size_t)fj * nx + fi]) *
                            ihy;
                    sum += fine->fp[(size_t)fj * nx + fi] - div;
                }
            }
            coarse->fp[(size_t)cj * cnx + ci] = 0.25f * sum;
        }
    }
    // Full-weighting staggered face restriction -> coarse->fx, coarse->fy
    memset(coarse->fx, 0, (size_t)(cnx + 1u) * cny * sizeof(float));
    for (uint32_t cj = 0u; cj < cny; cj++) {
        size_t f0 = (size_t)(2u * cj) * (nx + 1u);
        size_t f1 = (size_t)(2u * cj + 1u) * (nx + 1u);
        for (uint32_t ci = 1u; ci < cnx; ci++) {
            uint32_t fi = 2u * ci;
            coarse->fx[(size_t)cj * (cnx + 1u) + ci] =
                0.25f * (ru[f0 + fi] + ru[f1 + fi]) +
                0.125f * (ru[f0 + fi - 1u] + ru[f0 + fi + 1u] +
                          ru[f1 + fi - 1u] + ru[f1 + fi + 1u]);
        }
    }
    memset(coarse->fy, 0, (size_t)cnx * (cny + 1u) * sizeof(float));
    for (uint32_t cj = 1u; cj < cny; cj++) {
        uint32_t fj = 2u * cj;
        for (uint32_t ci = 0u; ci < cnx; ci++) {
            uint32_t fi = 2u * ci;
            coarse->fy[(size_t)cj * cnx + ci] =
                0.25f * (rv[(size_t)fj * nx + fi] +
                         rv[(size_t)fj * nx + fi + 1u]) +
                0.125f * (rv[(size_t)(fj - 1u) * nx + fi] +
                          rv[(size_t)(fj + 1u) * nx + fi] +
                          rv[(size_t)(fj - 1u) * nx + fi + 1u] +
                          rv[(size_t)(fj + 1u) * nx + fi + 1u]);
        }
    }
    memset(coarse->ux, 0, (size_t)(cnx + 1u) * cny * sizeof(float));
    memset(coarse->uy, 0, (size_t)cnx * (cny + 1u) * sizeof(float));
    memset(coarse->p, 0, (size_t)cnx * cny * sizeof(float));
}

static void stokes2d_prolongate(stokes_level *fine, const stokes_level *coarse)
{
    const uint32_t nx = fine->nx, ny = fine->ny;
    const uint32_t cnx = coarse->nx, cny = coarse->ny;
    for (uint32_t cj = 0u; cj < cny; cj++) {
        for (uint32_t ci = 0u; ci < cnx; ci++) {
            float pv = coarse->p[(size_t)cj * cnx + ci];
            fine->p[(size_t)(2u * cj) * nx + 2u * ci] += pv;
            fine->p[(size_t)(2u * cj) * nx + 2u * ci + 1u] += pv;
            fine->p[(size_t)(2u * cj + 1u) * nx + 2u * ci] += pv;
            fine->p[(size_t)(2u * cj + 1u) * nx + 2u * ci + 1u] += pv;
        }
    }
    for (uint32_t j = 0u; j < ny; j++) {
        float yc = 0.5f * (float)j - 0.25f;
        int j0i = (int)floorf(yc);
        uint32_t cj0 = j0i < 0 ? 0u : ((uint32_t)j0i >= cny ? cny - 1u : (uint32_t)j0i);
        uint32_t cj1 = cj0 + 1u < cny ? cj0 + 1u : cny - 1u;
        float wy = yc - (float)cj0;
        if (wy < 0.0f) wy = 0.0f;
        if (wy > 1.0f) wy = 1.0f;
        const float *r0 = coarse->ux + (size_t)cj0 * (cnx + 1u);
        const float *r1 = coarse->ux + (size_t)cj1 * (cnx + 1u);
        float *dst = fine->ux + (size_t)j * (nx + 1u);
        for (uint32_t i = 1u; i < nx; i++) {
            uint32_t ci = i >> 1u;
            float v;
            if ((i & 1u) == 0u) {
                v = (1.0f - wy) * r0[ci] + wy * r1[ci];
            } else {
                float v0 = 0.5f * (r0[ci] + r0[ci + 1u]);
                float v1 = 0.5f * (r1[ci] + r1[ci + 1u]);
                v = (1.0f - wy) * v0 + wy * v1;
            }
            dst[i] += v;
        }
    }
    for (uint32_t j = 1u; j < ny; j++) {
        uint32_t cj = j >> 1u;
        int even_j = (j & 1u) == 0u;
        const float *r0 = coarse->uy + (size_t)cj * cnx;
        const float *r1 = coarse->uy + (size_t)(even_j ? cj : cj + 1u) * cnx;
        float *dst = fine->uy + (size_t)j * nx;
        for (uint32_t i = 0u; i < nx; i++) {
            float xc = 0.5f * (float)i - 0.25f;
            int i0i = (int)floorf(xc);
            uint32_t ci0 = i0i < 0 ? 0u : ((uint32_t)i0i >= cnx ? cnx - 1u : (uint32_t)i0i);
            uint32_t ci1 = ci0 + 1u < cnx ? ci0 + 1u : cnx - 1u;
            float wx = xc - (float)ci0;
            if (wx < 0.0f) wx = 0.0f;
            if (wx > 1.0f) wx = 1.0f;
            float v;
            if (even_j) {
                v = (1.0f - wx) * r0[ci0] + wx * r0[ci1];
            } else {
                float v0 = 0.5f * (r0[ci0] + r1[ci0]);
                float v1 = 0.5f * (r0[ci1] + r1[ci1]);
                v = (1.0f - wx) * v0 + wx * v1;
            }
            dst[i] += v;
        }
    }
}

static void stokes2d_vcycle(stokes_level *levels, uint32_t n_lv, uint32_t l,
                            uint32_t pre, uint32_t post, float wu, float wp,
                            int noslip, uint32_t threads)
{
    if (l + 1u == n_lv) {
        stokes2d_smooth(&levels[l], 64u, wu, wp, noslip, 1u);
        return;
    }
    stokes2d_smooth(&levels[l], pre, wu, wp, noslip, threads);
    stokes2d_restrict(&levels[l], &levels[l + 1u], noslip, threads);
    stokes2d_vcycle(levels, n_lv, l + 1u, pre, post, wu, wp, noslip, threads);
    stokes2d_prolongate(&levels[l], &levels[l + 1u]);
    stokes2d_smooth(&levels[l], post, wu, wp, noslip, threads);
}

// 3D Staggered MAC Variable-Viscosity Stokes Smoother (nz >= 2)
static bm_status stokes3d_solve(const float *eta, const float *fx_c,
                                const float *fy_c, const float *fz_c, float *ux,
                                float *uy, float *uz, float *p, uint32_t nx,
                                uint32_t ny, uint32_t nz, float hx, float hy,
                                float hz, uint32_t n_iters,
                                uint32_t sweeps_per_iter, float wu, float wp,
                                int noslip)
{
    const size_t n_cells = (size_t)nx * ny * nz;
    const size_t n_ux = (size_t)(nx + 1u) * ny * nz;
    const size_t n_uy = (size_t)nx * (ny + 1u) * nz;
    const size_t n_uz = (size_t)nx * ny * (nz + 1u);
    float *ux_t = (float *)calloc(n_ux, sizeof(float));
    float *uy_t = (float *)calloc(n_uy, sizeof(float));
    float *uz_t = (float *)calloc(n_uz, sizeof(float));
    float *du = (float *)calloc(n_ux, sizeof(float));
    float *dv = (float *)calloc(n_uy, sizeof(float));
    float *dw = (float *)calloc(n_uz, sizeof(float));
    float *inv_s = (float *)calloc(n_cells, sizeof(float));
    if (!ux_t || !uy_t || !uz_t || !du || !dv || !dw || !inv_s) {
        free(ux_t); free(uy_t); free(uz_t);
        free(du); free(dv); free(dw); free(inv_s);
        return BM_ERR_MEMORY;
    }
    const float ihx = 1.0f / hx, ihy = 1.0f / hy, ihz = 1.0f / hz;
    const float ihx2 = ihx * ihx, ihy2 = ihy * ihy, ihz2 = ihz * ihz;
    const float ihxy = ihx * ihy, ihxz = ihx * ihz, ihyz = ihy * ihz;
    const float hx2 = hx * hx, hy2 = hy * hy, hz2 = hz * hz;

    // Precompute diagonals
    bm_status pre_st = BM_OK;
    for (uint32_t k = 0u; k < nz && pre_st == BM_OK; k++) {
        for (uint32_t j = 0u; j < ny && pre_st == BM_OK; j++) {
            for (uint32_t i = 1u; i < nx; i++) {
                float eL = eta[((size_t)k * ny + j) * nx + (i - 1u)];
                float eR = eta[((size_t)k * ny + j) * nx + i];
                float eavg = harmonic4_safe_f32(eL, eR, eL, eR);
                float d = 2.0f * (eL + eR) * ihx2;
                if (j > 0u) d += eavg * ihy2; else if (noslip) d += 2.0f * eavg * ihy2;
                if (j + 1u < ny) d += eavg * ihy2; else if (noslip) d += 2.0f * eavg * ihy2;
                if (k > 0u) d += eavg * ihz2; else if (noslip) d += 2.0f * eavg * ihz2;
                if (k + 1u < nz) d += eavg * ihz2; else if (noslip) d += 2.0f * eavg * ihz2;
                if (!isfinite(d) || d <= 0.0f) { pre_st = BM_ERR_NONFINITE; break; }
                du[((size_t)k * ny + j) * (nx + 1u) + i] = d;
            }
        }
    }
    for (uint32_t k = 0u; k < nz && pre_st == BM_OK; k++) {
        for (uint32_t j = 1u; j < ny && pre_st == BM_OK; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                float eB = eta[((size_t)k * ny + (j - 1u)) * nx + i];
                float eT = eta[((size_t)k * ny + j) * nx + i];
                float eavg = harmonic4_safe_f32(eB, eT, eB, eT);
                float d = 2.0f * (eB + eT) * ihy2;
                if (i > 0u) d += eavg * ihx2; else if (noslip) d += 2.0f * eavg * ihx2;
                if (i + 1u < nx) d += eavg * ihx2; else if (noslip) d += 2.0f * eavg * ihx2;
                if (k > 0u) d += eavg * ihz2; else if (noslip) d += 2.0f * eavg * ihz2;
                if (k + 1u < nz) d += eavg * ihz2; else if (noslip) d += 2.0f * eavg * ihz2;
                if (!isfinite(d) || d <= 0.0f) { pre_st = BM_ERR_NONFINITE; break; }
                dv[((size_t)k * (ny + 1u) + j) * nx + i] = d;
            }
        }
    }
    for (uint32_t k = 1u; k < nz && pre_st == BM_OK; k++) {
        for (uint32_t j = 0u; j < ny && pre_st == BM_OK; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                float eF = eta[((size_t)(k - 1u) * ny + j) * nx + i];
                float eK = eta[((size_t)k * ny + j) * nx + i];
                float eavg = harmonic4_safe_f32(eF, eK, eF, eK);
                float d = 2.0f * (eF + eK) * ihz2;
                if (i > 0u) d += eavg * ihx2; else if (noslip) d += 2.0f * eavg * ihx2;
                if (i + 1u < nx) d += eavg * ihx2; else if (noslip) d += 2.0f * eavg * ihx2;
                if (j > 0u) d += eavg * ihy2; else if (noslip) d += 2.0f * eavg * ihy2;
                if (j + 1u < ny) d += eavg * ihy2; else if (noslip) d += 2.0f * eavg * ihy2;
                if (!isfinite(d) || d <= 0.0f) { pre_st = BM_ERR_NONFINITE; break; }
                dw[((size_t)k * ny + j) * nx + i] = d;
            }
        }
    }
    for (uint32_t k = 0u; k < nz && pre_st == BM_OK; k++) {
        for (uint32_t j = 0u; j < ny && pre_st == BM_OK; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                float cs[6] = {
                    i > 0u ? du[((size_t)k * ny + j) * (nx + 1u) + i] * hx2 : 0.0f,
                    i + 1u < nx ? du[((size_t)k * ny + j) * (nx + 1u) + i + 1u] * hx2 : 0.0f,
                    j > 0u ? dv[((size_t)k * (ny + 1u) + j) * nx + i] * hy2 : 0.0f,
                    j + 1u < ny ? dv[((size_t)k * (ny + 1u) + j + 1u) * nx + i] * hy2 : 0.0f,
                    k > 0u ? dw[((size_t)k * ny + j) * nx + i] * hz2 : 0.0f,
                    k + 1u < nz ? dw[((size_t)(k + 1u) * ny + j) * nx + i] * hz2 : 0.0f,
                };
                float mn = FLT_MAX;
                for (int q = 0; q < 6; q++) {
                    if (!isfinite(cs[q])) { pre_st = BM_ERR_NONFINITE; break; }
                    if (cs[q] > 0.0f && cs[q] < mn) mn = cs[q];
                }
                if (pre_st != BM_OK) break;
                float acc = 0.0f;
                for (int q = 0; q < 6; q++) if (cs[q] > 0.0f) acc += mn / cs[q];
                float iv = (acc > 0.0f && mn < FLT_MAX) ? (mn / acc) : 0.0f;
                if (!isfinite(iv)) { pre_st = BM_ERR_NONFINITE; break; }
                inv_s[((size_t)k * ny + j) * nx + i] = iv;
            }
        }
    }
    if (pre_st != BM_OK) {
        free(ux_t); free(uy_t); free(uz_t);
        free(du); free(dv); free(dw); free(inv_s);
        return pre_st;
    }

    const uint32_t total_sw = n_iters * sweeps_per_iter;
    for (uint32_t sw = 0u; sw < total_sw; sw++) {
        // ux update
        for (uint32_t k = 0u; k < nz; k++) {
            for (uint32_t j = 0u; j < ny; j++) {
                for (uint32_t i = 1u; i < nx; i++) {
                    size_t idx = ((size_t)k * ny + j) * (nx + 1u) + i;
                    size_t cL = ((size_t)k * ny + j) * nx + (i - 1u);
                    size_t cR = cL + 1u;
                    float uc = ux[idx], eL = eta[cL], eR = eta[cR];
                    float eavg = harmonic4_safe_f32(eL, eR, eL, eR);
                    float res = (2.0f * eR * (uc - ux[idx + 1u]) +
                                 2.0f * eL * (uc - ux[idx - 1u])) * ihx2;
                    if (j > 0u) {
                        res += eavg * ((uc - ux[idx - (nx + 1u)]) * ihy2 +
                                       (uy[((size_t)k * (ny + 1u) + j) * nx + i] -
                                        uy[((size_t)k * (ny + 1u) + j) * nx + (i - 1u)]) * ihxy);
                    } else if (noslip) res += eavg * (2.0f * uc * ihy2);
                    if (j + 1u < ny) {
                        res += eavg * ((uc - ux[idx + (nx + 1u)]) * ihy2 -
                                       (uy[((size_t)k * (ny + 1u) + j + 1u) * nx + i] -
                                        uy[((size_t)k * (ny + 1u) + j + 1u) * nx + (i - 1u)]) * ihxy);
                    } else if (noslip) res += eavg * (2.0f * uc * ihy2);
                    if (k > 0u) {
                        res += eavg * ((uc - ux[idx - (size_t)ny * (nx + 1u)]) * ihz2 +
                                       (uz[((size_t)k * ny + j) * nx + i] -
                                        uz[((size_t)k * ny + j) * nx + (i - 1u)]) * ihxz);
                    } else if (noslip) res += eavg * (2.0f * uc * ihz2);
                    if (k + 1u < nz) {
                        res += eavg * ((uc - ux[idx + (size_t)ny * (nx + 1u)]) * ihz2 -
                                       (uz[((size_t)(k + 1u) * ny + j) * nx + i] -
                                        uz[((size_t)(k + 1u) * ny + j) * nx + (i - 1u)]) * ihxz);
                    } else if (noslip) res += eavg * (2.0f * uc * ihz2);
                    float f_face = 0.5f * (fx_c[cL] + fx_c[cR]);
                    float dp = (p[cR] - p[cL]) * ihx;
                    ux_t[idx] = uc + wu * ((f_face - (res + dp)) / du[idx]);
                }
            }
        }
        // uy update
        for (uint32_t k = 0u; k < nz; k++) {
            for (uint32_t j = 1u; j < ny; j++) {
                for (uint32_t i = 0u; i < nx; i++) {
                    size_t idx = ((size_t)k * (ny + 1u) + j) * nx + i;
                    size_t cB = ((size_t)k * ny + (j - 1u)) * nx + i;
                    size_t cT = ((size_t)k * ny + j) * nx + i;
                    float vc = uy[idx], eB = eta[cB], eT = eta[cT];
                    float eavg = harmonic4_safe_f32(eB, eT, eB, eT);
                    float res = (2.0f * eT * (vc - uy[idx + nx]) +
                                 2.0f * eB * (vc - uy[idx - nx])) * ihy2;
                    if (i > 0u) {
                        res += eavg * ((vc - uy[idx - 1u]) * ihx2 +
                                       (ux[((size_t)k * ny + j) * (nx + 1u) + i] -
                                        ux[((size_t)k * ny + j - 1u) * (nx + 1u) + i]) * ihxy);
                    } else if (noslip) res += eavg * (2.0f * vc * ihx2);
                    if (i + 1u < nx) {
                        res += eavg * ((vc - uy[idx + 1u]) * ihx2 -
                                       (ux[((size_t)k * ny + j) * (nx + 1u) + i + 1u] -
                                        ux[((size_t)k * ny + j - 1u) * (nx + 1u) + i + 1u]) * ihxy);
                    } else if (noslip) res += eavg * (2.0f * vc * ihx2);
                    if (k > 0u) {
                        res += eavg * ((vc - uy[idx - (size_t)(ny + 1u) * nx]) * ihz2 +
                                       (uz[((size_t)k * ny + j) * nx + i] -
                                        uz[((size_t)k * ny + j - 1u) * nx + i]) * ihyz);
                    } else if (noslip) res += eavg * (2.0f * vc * ihz2);
                    if (k + 1u < nz) {
                        res += eavg * ((vc - uy[idx + (size_t)(ny + 1u) * nx]) * ihz2 -
                                       (uz[((size_t)(k + 1u) * ny + j) * nx + i] -
                                        uz[((size_t)(k + 1u) * ny + j - 1u) * nx + i]) * ihyz);
                    } else if (noslip) res += eavg * (2.0f * vc * ihz2);
                    float f_face = 0.5f * (fy_c[cB] + fy_c[cT]);
                    float dp = (p[cT] - p[cB]) * ihy;
                    uy_t[idx] = vc + wu * ((f_face - (res + dp)) / dv[idx]);
                }
            }
        }
        // uz update
        for (uint32_t k = 1u; k < nz; k++) {
            for (uint32_t j = 0u; j < ny; j++) {
                for (uint32_t i = 0u; i < nx; i++) {
                    size_t idx = ((size_t)k * ny + j) * nx + i;
                    size_t cF = ((size_t)(k - 1u) * ny + j) * nx + i;
                    size_t cK = idx;
                    float wc = uz[idx], eF = eta[cF], eK = eta[cK];
                    float eavg = harmonic4_safe_f32(eF, eK, eF, eK);
                    float res = (2.0f * eK * (wc - uz[idx + (size_t)ny * nx]) +
                                 2.0f * eF * (wc - uz[idx - (size_t)ny * nx])) * ihz2;
                    if (i > 0u) {
                        res += eavg * ((wc - uz[idx - 1u]) * ihx2 +
                                       (ux[((size_t)k * ny + j) * (nx + 1u) + i] -
                                        ux[((size_t)(k - 1u) * ny + j) * (nx + 1u) + i]) * ihxz);
                    } else if (noslip) res += eavg * (2.0f * wc * ihx2);
                    if (i + 1u < nx) {
                        res += eavg * ((wc - uz[idx + 1u]) * ihx2 -
                                       (ux[((size_t)k * ny + j) * (nx + 1u) + i + 1u] -
                                        ux[((size_t)(k - 1u) * ny + j) * (nx + 1u) + i + 1u]) * ihxz);
                    } else if (noslip) res += eavg * (2.0f * wc * ihx2);
                    if (j > 0u) {
                        res += eavg * ((wc - uz[idx - nx]) * ihy2 +
                                       (uy[((size_t)k * (ny + 1u) + j) * nx + i] -
                                        uy[((size_t)(k - 1u) * (ny + 1u) + j) * nx + i]) * ihyz);
                    } else if (noslip) res += eavg * (2.0f * wc * ihy2);
                    if (j + 1u < ny) {
                        res += eavg * ((wc - uz[idx + nx]) * ihy2 -
                                       (uy[((size_t)k * (ny + 1u) + j + 1u) * nx + i] -
                                        uy[((size_t)(k - 1u) * (ny + 1u) + j + 1u) * nx + i]) * ihyz);
                    } else if (noslip) res += eavg * (2.0f * wc * ihy2);
                    float f_face = 0.5f * (fz_c[cF] + fz_c[cK]);
                    float dp = (p[cK] - p[cF]) * ihz;
                    uz_t[idx] = wc + wu * ((f_face - (res + dp)) / dw[idx]);
                }
            }
        }
        memcpy(ux, ux_t, n_ux * sizeof(float));
        memcpy(uy, uy_t, n_uy * sizeof(float));
        memcpy(uz, uz_t, n_uz * sizeof(float));
        for (uint32_t k = 0u; k < nz; k++) {
            for (uint32_t j = 0u; j < ny; j++) {
                for (uint32_t i = 0u; i < nx; i++) {
                    size_t cidx = ((size_t)k * ny + j) * nx + i;
                    size_t uidx = ((size_t)k * ny + j) * (nx + 1u) + i;
                    size_t vidx = ((size_t)k * (ny + 1u) + j) * nx + i;
                    float div = (ux[uidx + 1u] - ux[uidx]) * ihx +
                                (uy[vidx + nx] - uy[vidx]) * ihy +
                                (uz[cidx + (size_t)ny * nx] - uz[cidx]) * ihz;
                    p[cidx] -= wp * div * inv_s[cidx];
                }
            }
        }
    }
    free(ux_t); free(uy_t); free(uz_t);
    free(du); free(dv); free(dw); free(inv_s);
    return BM_OK;
}

bm_status bm_cpu_geodyn_stokes_f32(const float *eta_in, const float *fx_in,
                                   const float *fy_in, const float *fz_in,
                                   const float *temp_in, float *ux_out,
                                   float *uy_out, float *uz_out, float *p_out,
                                   float *temp_out, float *stokes_summary_out,
                                   const bm_geodyn_stokes_params *params,
                                   bm_geodyn_info *info)
{
    bm_status st = bm_geodyn_stokes_params_check(params);
    if (st != BM_OK) return st;
    const uint32_t nx = params->nx, ny = params->ny;
    const uint32_t nz = params->nz == 0u ? 1u : params->nz;
    if (eta_in == NULL || fx_in == NULL || fy_in == NULL || ux_out == NULL ||
        uy_out == NULL || p_out == NULL) {
        return BM_ERR_ARG;
    }
    if (nz > 1u && (fz_in == NULL || uz_out == NULL)) return BM_ERR_ARG;
    if ((params->flags & BM_GEODYN_STOKES_FLAG_THERMAL_STEP) != 0u &&
        (temp_in == NULL || temp_out == NULL)) {
        return BM_ERR_ARG;
    }

    const size_t n = (size_t)nx * ny * nz;
    const size_t n_ux = (size_t)(nx + 1u) * ny * nz;
    const size_t n_uy = (size_t)nx * (ny + 1u) * nz;
    const size_t n_uz = (size_t)nx * ny * (nz + 1u);
    geo_ptr_range ins[5] = {
        {eta_in, n * 4u},
        {fx_in, n * 4u},
        {fy_in, n * 4u},
        {fz_in, fz_in ? n * 4u : 0u},
        {temp_in, temp_in ? n * 4u : 0u},
    };
    geo_ptr_range outs[6] = {
        {ux_out, n_ux * 4u},
        {uy_out, n_uy * 4u},
        {uz_out, uz_out ? n_uz * 4u : 0u},
        {p_out, n * 4u},
        {temp_out, temp_out ? n * 4u : 0u},
        {stokes_summary_out,
         stokes_summary_out ? BM_GEODYN_STOKES_SUM_STRIDE * 4u : 0u},
    };
    if (check_cpu_overlaps(outs, 6u, ins, 5u)) return BM_ERR_ARG;

    // Input validation: strict NONFINITE > RANGE
    uint32_t vflags = 0u;
    if (!check_all_finite_neon(eta_in, n) || !check_all_finite_neon(fx_in, n) ||
        !check_all_finite_neon(fy_in, n) ||
        (fz_in != NULL && !check_all_finite_neon(fz_in, n)) ||
        (temp_in != NULL && !check_all_finite_neon(temp_in, n))) {
        return BM_ERR_NONFINITE;
    }
    for (size_t i = 0u; i < n; i++) {
        if (eta_in[i] <= 0.0f) {
            vflags |= GEO_ST_RANGE;
            break;
        }
    }
    if (vflags != 0u) return flags_to_status(vflags);

    const uint32_t nit = params->n_iters == 0u ? 24u : params->n_iters;
    const uint32_t pre = params->pre_smooth == 0u ? 4u : params->pre_smooth;
    const uint32_t post = params->post_smooth == 0u ? 4u : params->post_smooth;
    const float lx = params->lx == 0.0f ? 1.0f : params->lx;
    const float ly = params->ly == 0.0f ? 1.0f : params->ly;
    const float lz = params->lz == 0.0f ? 1.0f : params->lz;
    const float hx = lx / (float)nx, hy = ly / (float)ny, hz = lz / (float)nz;
    const float wu = params->omega_u == 0.0f ? 0.50f : params->omega_u;
    const float wp = params->omega_p == 0.0f ? 0.50f : params->omega_p;
    const int noslip = (params->flags & BM_GEODYN_STOKES_FLAG_NOSLIP) != 0u;

    memset(ux_out, 0, n_ux * sizeof(float));
    memset(uy_out, 0, n_uy * sizeof(float));
    if (uz_out != NULL) memset(uz_out, 0, n_uz * sizeof(float));
    memset(p_out, 0, n * sizeof(float));

    // Effective cell fy with optional thermal buoyancy
    int fy_slot = -1;
    float *fy_eff = (float *)geo_scratch_alloc(n * sizeof(float), &fy_slot);
    if (fy_eff == NULL) return BM_ERR_MEMORY;
    if (temp_in != NULL && params->buoy_coeff != 0.0f) {
        const float bc = params->buoy_coeff, tr = params->t_ref;
        for (size_t i = 0u; i < n; i++) {
            float v = fy_in[i] + bc * (temp_in[i] - tr);
            if (!isfinite(v)) {
                geo_scratch_free(fy_eff, fy_slot);
                return BM_ERR_NONFINITE;
            }
            fy_eff[i] = v;
        }
    } else {
        memcpy(fy_eff, fy_in, n * sizeof(float));
    }

    uint32_t iters_used = nit;
    if (nz == 1u) {
        // Build 2D multigrid hierarchy
        stokes_level levels[16];
        memset(levels, 0, sizeof levels);
        uint32_t n_lv = 0u;
        uint32_t lnx = nx, lny = ny;
        float lhx = hx, lhy = hy;
        while (n_lv < 16u) {
            stokes_level *lv = &levels[n_lv];
            lv->nx = lnx; lv->ny = lny; lv->nz = 1u;
            lv->hx = lhx; lv->hy = lhy; lv->hz = hz;
            size_t cn = (size_t)lnx * lny;
            size_t un = (size_t)(lnx + 1u) * lny;
            size_t vn = (size_t)lnx * (lny + 1u);
            size_t en = (size_t)(lnx + 1u) * (lny + 1u);
            lv->ev = (float *)calloc(en, sizeof(float));
            lv->ux_t = (float *)calloc(un, sizeof(float));
            lv->uy_t = (float *)calloc(vn, sizeof(float));
            lv->fx = (float *)calloc(un, sizeof(float));
            lv->fy = (float *)calloc(vn, sizeof(float));
            lv->fp = (float *)calloc(cn, sizeof(float));
            lv->du = (float *)calloc(un, sizeof(float));
            lv->dv = (float *)calloc(vn, sizeof(float));
            lv->inv_s = (float *)calloc(cn, sizeof(float));
            if (n_lv == 0u) {
                lv->eta = (float *)eta_in;
                lv->ux = ux_out;
                lv->uy = uy_out;
                lv->p = p_out;
            } else {
                lv->eta = (float *)calloc(cn, sizeof(float));
                lv->ux = (float *)calloc(un, sizeof(float));
                lv->uy = (float *)calloc(vn, sizeof(float));
                lv->p = (float *)calloc(cn, sizeof(float));
            }
            if (!lv->ev || !lv->ux_t || !lv->uy_t || !lv->fx || !lv->fy ||
                !lv->fp || !lv->du || !lv->dv || !lv->inv_s || !lv->eta ||
                !lv->ux || !lv->uy || !lv->p) {
                for (uint32_t q = 0u; q <= n_lv; q++) {
                    free(levels[q].ev); free(levels[q].ux_t); free(levels[q].uy_t);
                    free(levels[q].fx); free(levels[q].fy); free(levels[q].fp);
                    free(levels[q].du); free(levels[q].dv); free(levels[q].inv_s);
                    if (q > 0u) {
                        free(levels[q].eta); free(levels[q].ux);
                        free(levels[q].uy); free(levels[q].p);
                    }
                }
                geo_scratch_free(fy_eff, fy_slot);
                return BM_ERR_MEMORY;
            }
            if (n_lv == 0u) {
                // Average cell forces to interior MAC faces
                for (uint32_t j = 0u; j < ny; j++) {
                    for (uint32_t i = 1u; i < nx; i++) {
                        lv->fx[(size_t)j * (nx + 1u) + i] =
                            0.5f * (fx_in[(size_t)j * nx + (i - 1u)] +
                                    fx_in[(size_t)j * nx + i]);
                    }
                }
                for (uint32_t j = 1u; j < ny; j++) {
                    for (uint32_t i = 0u; i < nx; i++) {
                        lv->fy[(size_t)j * nx + i] =
                            0.5f * (fy_eff[(size_t)(j - 1u) * nx + i] +
                                    fy_eff[(size_t)j * nx + i]);
                    }
                }
            } else {
                const stokes_level *f = &levels[n_lv - 1u];
                for (uint32_t cj = 0u; cj < lny; cj++) {
                    for (uint32_t ci = 0u; ci < lnx; ci++) {
                        float e00 = f->eta[(size_t)(2u * cj) * f->nx + 2u * ci];
                        float e10 = f->eta[(size_t)(2u * cj) * f->nx + 2u * ci + 1u];
                        float e01 = f->eta[(size_t)(2u * cj + 1u) * f->nx + 2u * ci];
                        float e11 = f->eta[(size_t)(2u * cj + 1u) * f->nx + 2u * ci + 1u];
                        // Scale-safe geometric mean via log
                        float gm = expf(0.25f * (logf(e00) + logf(e10) +
                                                 logf(e01) + logf(e11)));
                        lv->eta[(size_t)cj * lnx + ci] =
                            isfinite(gm) && gm > 0.0f ? gm
                                                      : harmonic4_safe_f32(e00, e10, e01, e11);
                    }
                }
            }
            bm_status pre_st = stokes2d_precompute_level(lv, noslip);
            if (pre_st != BM_OK) {
                for (uint32_t q = 0u; q <= n_lv; q++) {
                    free(levels[q].ev); free(levels[q].ux_t); free(levels[q].uy_t);
                    free(levels[q].fx); free(levels[q].fy); free(levels[q].fp);
                    free(levels[q].du); free(levels[q].dv); free(levels[q].inv_s);
                    if (q > 0u) {
                        free(levels[q].eta); free(levels[q].ux);
                        free(levels[q].uy); free(levels[q].p);
                    }
                }
                geo_scratch_free(fy_eff, fy_slot);
                return pre_st;
            }
            n_lv++;
            if (lnx < 8u || lny < 8u || (lnx & 1u) != 0u || (lny & 1u) != 0u) {
                break;
            }
            lnx >>= 1u; lny >>= 1u;
            lhx *= 2.0f; lhy *= 2.0f;
        }

        for (uint32_t it = 0u; it < nit; it++) {
            stokes2d_vcycle(levels, n_lv, 0u, pre, post, wu, wp, noslip,
                            params->threads);
        }
        // Ensure final result resides in ux_out, uy_out (smooth swaps pointers)
        if (levels[0].ux != ux_out) {
            memcpy(ux_out, levels[0].ux, n_ux * sizeof(float));
            levels[0].ux_t = levels[0].ux;
            levels[0].ux = ux_out;
        }
        if (levels[0].uy != uy_out) {
            memcpy(uy_out, levels[0].uy, n_uy * sizeof(float));
            levels[0].uy_t = levels[0].uy;
            levels[0].uy = uy_out;
        }

        // Subtract mean pressure (unique gauge)
        double psum = 0.0;
        for (size_t i = 0u; i < n; i++) psum += (double)p_out[i];
        float pmean = (float)(psum / (double)n);
        for (size_t i = 0u; i < n; i++) p_out[i] -= pmean;

        // Compute optional summary & diagnostics
        double mom_num = 0.0, mom_den = 0.0;
        if (stokes_summary_out != NULL) {
            uint32_t parts = resolve_threads(params->threads, ny, 8u);
            stokes2d_mom_ctx mc = {&levels[0], 0.0f, noslip, 1, parts};
            if (parts <= 1u) stokes2d_mom_worker(&mc, 0u);
            else bm_sme_pool_run(stokes2d_mom_worker, &mc, parts);
            for (size_t i = 0u; i < n_ux; i++) {
                mom_num += (double)levels[0].ux_t[i] * (double)levels[0].ux_t[i];
                mom_den += (double)levels[0].fx[i] * (double)levels[0].fx[i];
            }
            for (size_t i = 0u; i < n_uy; i++) {
                mom_num += (double)levels[0].uy_t[i] * (double)levels[0].uy_t[i];
                mom_den += (double)levels[0].fy[i] * (double)levels[0].fy[i];
            }
        }

        for (uint32_t q = 0u; q < n_lv; q++) {
            free(levels[q].ev);
            if (levels[q].ux_t != ux_out) free(levels[q].ux_t);
            if (levels[q].uy_t != uy_out) free(levels[q].uy_t);
            free(levels[q].fx); free(levels[q].fy); free(levels[q].fp);
            free(levels[q].du); free(levels[q].dv); free(levels[q].inv_s);
            if (q > 0u) {
                free(levels[q].eta); free(levels[q].ux);
                free(levels[q].uy); free(levels[q].p);
            }
        }

        if (stokes_summary_out != NULL) {
            double max_div = 0.0, u_sc = 0.0, u_ss = 0.0, u_pk = 0.0;
            double p_sc = 0.0, p_ss = 0.0, ke = 0.0;
            const float ihx = 1.0f / hx, ihy = 1.0f / hy;
            for (uint32_t j = 0u; j < ny; j++) {
                for (uint32_t i = 0u; i < nx; i++) {
                    float u0 = ux_out[(size_t)j * (nx + 1u) + i];
                    float u1 = ux_out[(size_t)j * (nx + 1u) + i + 1u];
                    float v0 = uy_out[(size_t)j * nx + i];
                    float v1 = uy_out[(size_t)(j + 1u) * nx + i];
                    double div = fabs((double)(u1 - u0) * (double)ihx +
                                      (double)(v1 - v0) * (double)ihy);
                    if (div > max_div) max_div = div;
                    double uc = 0.5 * ((double)u0 + (double)u1);
                    double vc = 0.5 * ((double)v0 + (double)v1);
                    double spd = hypot(uc, vc);
                    ssq_add_d(&u_sc, &u_ss, spd);
                    if (spd > u_pk) u_pk = spd;
                    ke += 0.5 * (uc * uc + vc * vc);
                    ssq_add_d(&p_sc, &p_ss, (double)p_out[(size_t)j * nx + i]);
                }
            }
            stokes_summary_out[0] =
                (float)(sqrt(mom_num) / (sqrt(mom_den) + 1.0e-30));
            stokes_summary_out[1] = (float)max_div;
            stokes_summary_out[2] = (float)ssq_rms_d(u_sc, u_ss, n);
            stokes_summary_out[3] = (float)u_pk;
            stokes_summary_out[4] = (float)ssq_rms_d(p_sc, p_ss, n);
            stokes_summary_out[5] = (float)(ke / (double)n);
            stokes_summary_out[6] = (float)iters_used;
            stokes_summary_out[7] = 0.0f;
        }
    } else {
        // 3D variable-viscosity Stokes
        bm_status s3_st = stokes3d_solve(eta_in, fx_in, fy_eff, fz_in, ux_out,
                                         uy_out, uz_out, p_out, nx, ny, nz, hx,
                                         hy, hz, nit, pre + post, wu, wp,
                                         noslip);
        if (s3_st != BM_OK) {
            geo_scratch_free(fy_eff, fy_slot);
            return s3_st;
        }
        double psum = 0.0;
        for (size_t i = 0u; i < n; i++) psum += (double)p_out[i];
        float pmean = (float)(psum / (double)n);
        for (size_t i = 0u; i < n; i++) p_out[i] -= pmean;
        if (stokes_summary_out != NULL) {
            double max_div = 0.0, u_sc = 0.0, u_ss = 0.0, u_pk = 0.0;
            double p_sc = 0.0, p_ss = 0.0, ke = 0.0;
            const float ihx = 1.0f / hx, ihy = 1.0f / hy, ihz = 1.0f / hz;
            for (uint32_t k = 0u; k < nz; k++) {
                for (uint32_t j = 0u; j < ny; j++) {
                    for (uint32_t i = 0u; i < nx; i++) {
                        size_t cidx = ((size_t)k * ny + j) * nx + i;
                        size_t uidx = ((size_t)k * ny + j) * (nx + 1u) + i;
                        size_t vidx = ((size_t)k * (ny + 1u) + j) * nx + i;
                        float u0 = ux_out[uidx], u1 = ux_out[uidx + 1u];
                        float v0 = uy_out[vidx], v1 = uy_out[vidx + nx];
                        float w0 = uz_out[cidx], w1 = uz_out[cidx + (size_t)ny * nx];
                        double div = fabs((double)(u1 - u0) * ihx +
                                          (double)(v1 - v0) * ihy +
                                          (double)(w1 - w0) * ihz);
                        if (div > max_div) max_div = div;
                        double uc = 0.5 * ((double)u0 + u1);
                        double vc = 0.5 * ((double)v0 + v1);
                        double wc = 0.5 * ((double)w0 + w1);
                        double spd = sqrt(uc * uc + vc * vc + wc * wc);
                        ssq_add_d(&u_sc, &u_ss, spd);
                        if (spd > u_pk) u_pk = spd;
                        ke += 0.5 * (uc * uc + vc * vc + wc * wc);
                        ssq_add_d(&p_sc, &p_ss, (double)p_out[cidx]);
                    }
                }
            }
            stokes_summary_out[0] = 0.0f;
            stokes_summary_out[1] = (float)max_div;
            stokes_summary_out[2] = (float)ssq_rms_d(u_sc, u_ss, n);
            stokes_summary_out[3] = (float)u_pk;
            stokes_summary_out[4] = (float)ssq_rms_d(p_sc, p_ss, n);
            stokes_summary_out[5] = (float)(ke / (double)n);
            stokes_summary_out[6] = (float)iters_used;
            stokes_summary_out[7] = 0.0f;
        }
    }

    // Optional single-step conservative upwind thermal advection-diffusion
    if ((params->flags & BM_GEODYN_STOKES_FLAG_THERMAL_STEP) != 0u) {
        const float dt = params->dt, kap = params->kappa_t;
        const float ihx = 1.0f / hx, ihy = 1.0f / hy, ihz = 1.0f / hz;
        const float rx = (kap * dt) * ihx * ihx;
        const float ry = (kap * dt) * ihy * ihy;
        const float rz = (kap * dt) * ihz * ihz;
        for (uint32_t k = 0u; k < nz; k++) {
            for (uint32_t j = 0u; j < ny; j++) {
                for (uint32_t i = 0u; i < nx; i++) {
                    size_t c = ((size_t)k * ny + j) * nx + i;
                    float tc = temp_in[c];
                    float tL = i > 0u ? temp_in[c - 1u] : tc;
                    float tR = i + 1u < nx ? temp_in[c + 1u] : tc;
                    float tB = j > 0u ? temp_in[c - nx] : tc;
                    float tT = j + 1u < ny ? temp_in[c + nx] : tc;
                    float diff = rx * (tL - 2.0f * tc + tR) +
                                 ry * (tB - 2.0f * tc + tT);
                    size_t uidx = ((size_t)k * ny + j) * (nx + 1u) + i;
                    size_t vidx = ((size_t)k * (ny + 1u) + j) * nx + i;
                    float uL = ux_out[uidx], uR = ux_out[uidx + 1u];
                    float vB = uy_out[vidx], vT = uy_out[vidx + nx];
                    float flxR = uR >= 0.0f ? uR * tc : uR * tR;
                    float flxL = uL >= 0.0f ? uL * tL : uL * tc;
                    float flxT = vT >= 0.0f ? vT * tc : vT * tT;
                    float flxB = vB >= 0.0f ? vB * tB : vB * tc;
                    float adv = -dt * ((flxR - flxL) * ihx + (flxT - flxB) * ihy);
                    if (nz > 1u) {
                        size_t pl = (size_t)ny * nx;
                        float tF = k > 0u ? temp_in[c - pl] : tc;
                        float tK = k + 1u < nz ? temp_in[c + pl] : tc;
                        diff += rz * (tF - 2.0f * tc + tK);
                        float wF = uz_out[c], wK = uz_out[c + pl];
                        float flxK = wK >= 0.0f ? wK * tc : wK * tK;
                        float flxF = wF >= 0.0f ? wF * tF : wF * tc;
                        adv -= dt * (flxK - flxF) * ihz;
                    }
                    temp_out[c] = tc + diff + adv;
                }
            }
        }
    }

    geo_scratch_free(fy_eff, fy_slot);

    if (!check_all_finite_neon(ux_out, n_ux) ||
        !check_all_finite_neon(uy_out, n_uy) ||
        (uz_out != NULL && !check_all_finite_neon(uz_out, n_uz)) ||
        !check_all_finite_neon(p_out, n) ||
        (temp_out != NULL && !check_all_finite_neon(temp_out, n)) ||
        (stokes_summary_out != NULL &&
         !check_all_finite_neon(stokes_summary_out,
                                BM_GEODYN_STOKES_SUM_STRIDE))) {
        return BM_ERR_NONFINITE;
    }

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        double sc = 0.0, ss = 0.0, pk = 0.0, max_div = 0.0, ke = 0.0;
        const float ihx = 1.0f / hx, ihy = 1.0f / hy, ihz = 1.0f / hz;
        for (uint32_t k = 0u; k < nz; k++) {
            for (uint32_t j = 0u; j < ny; j++) {
                for (uint32_t i = 0u; i < nx; i++) {
                    size_t cidx = ((size_t)k * ny + j) * nx + i;
                    size_t uidx = ((size_t)k * ny + j) * (nx + 1u) + i;
                    size_t vidx = ((size_t)k * (ny + 1u) + j) * nx + i;
                    float u0 = ux_out[uidx], u1 = ux_out[uidx + 1u];
                    float v0 = uy_out[vidx], v1 = uy_out[vidx + nx];
                    double div = (double)(u1 - u0) * ihx + (double)(v1 - v0) * ihy;
                    double uc = 0.5 * ((double)u0 + u1), vc = 0.5 * ((double)v0 + v1);
                    double wc = 0.0;
                    if (nz > 1u) {
                        float w0 = uz_out[cidx], w1 = uz_out[cidx + (size_t)ny * nx];
                        div += (double)(w1 - w0) * ihz;
                        wc = 0.5 * ((double)w0 + w1);
                    }
                    double ad = fabs(div);
                    if (ad > max_div) max_div = ad;
                    double spd = sqrt(uc * uc + vc * vc + wc * wc);
                    ssq_add_d(&sc, &ss, spd);
                    if (spd > pk) pk = spd;
                    ke += 0.5 * (uc * uc + vc * vc + wc * wc);
                }
            }
        }
        info->cpu_items = (uint32_t)n;
        info->iters_used = iters_used;
        info->total_value = ke;
        info->aux_value = max_div;
        info->output_rms = ssq_rms_d(sc, ss, n);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 2: Exact Okada (1985/1992) Rectangular Fault Dislocation + dCFS
// ===========================================================================

typedef struct okada_fault_pre {
    float xf, yf, depth_c;
    float half_l, half_w;
    float sphi, cphi;
    float sd, cd;
    float u1, u2, u3i; // u3i = -u3 so +u3 is tensile opening/inflation
    int vert;
} okada_fault_pre;

typedef struct okada_recv_pre {
    float lam, mu, alpha, f_1a, f_a, f1, f2, fric_mu, soft2;
    float nx, ny, nz;
    float sx, sy, sz;
    int need_grad;
} okada_recv_pre;

static inline void okada_eval_ua_corner(
    float xi, float et, float q, float sd, float cd, float s_z,
    float f1, float f2, float u1, float u2, float u3i, float soft2,
    int need_grad, float sgn, float val[3], float gx[3], float gy[3],
    float gz[3])
{
    float R2 = xi * xi + et * et + q * q;
    if (R2 < soft2) R2 = soft2;
    float R = sqrtf(R2);
    float invR = 1.0f / R;
    float invR3 = (invR / R2);
    float d_xi = R + xi, d_et = R + et;
    int s_xi = fabsf(d_xi) < 1.0e-12f * R;
    int s_et = fabsf(d_et) < 1.0e-12f * R;
    float x11 = s_xi ? 0.0f : (invR / d_xi);
    float y11 = s_et ? 0.0f : (invR / d_et);
    float ale = s_et ? -logf(fmaxf(R - et, 1.0e-30f)) : logf(d_et);
    float axi = s_xi ? -logf(fmaxf(R - xi, 1.0e-30f)) : logf(d_xi);
    float tt = (fabsf(q) < 1.0e-12f * R) ? 0.0f : atanf((xi * et) / (q * R));

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
    if (u1 != 0.0f) {
        float a0 = 0.5f * tt + f2 * xi * q * y11;
        float a1 = f2 * q * invR;
        float a2 = f1 * ale - f2 * q * q * y11;
        v0 += u1 * a0; v1 += u1 * (a1 * cd - a2 * sd); v2 += u1 * (a1 * sd + a2 * cd);
    }
    if (u2 != 0.0f) {
        float a0 = f2 * q * invR;
        float a1 = 0.5f * tt + f2 * et * q * x11;
        float a2 = f1 * axi - f2 * q * q * x11;
        v0 += u2 * a0; v1 += u2 * (a1 * cd - a2 * sd); v2 += u2 * (a1 * sd + a2 * cd);
    }
    if (u3i != 0.0f) {
        float a0 = -f1 * ale - f2 * q * q * y11;
        float a1 = -f1 * axi - f2 * q * q * x11;
        float a2 = 0.5f * tt - f2 * q * (et * x11 + xi * y11);
        v0 += u3i * a0; v1 += u3i * (a1 * cd - a2 * sd); v2 += u3i * (a1 * sd + a2 * cd);
    }
    val[0] += sgn * v0; val[1] += sgn * v1; val[2] += sgn * v2;

    if (!need_grad) return;

    float x32 = s_xi ? 0.0f : (((2.0f * R + xi) * invR3) / (d_xi * d_xi));
    float y32 = s_et ? 0.0f : (((2.0f * R + et) * invR3) / (d_et * d_et));
    float xq2 = xi * xi + q * q, eq2 = et * et + q * q;
    float tt_xi = (fabsf(q) < 1.0e-12f * R || xq2 < 1.0e-24f * R2) ? 0.0f : (q * et) / (R * xq2);
    float tt_et = (fabsf(q) < 1.0e-12f * R || eq2 < 1.0e-24f * R2) ? 0.0f : (q * xi) / (R * eq2);
    float tt_q = (xq2 < 1.0e-24f * R2 || eq2 < 1.0e-24f * R2)
                     ? 0.0f
                     : -(xi * et * invR) * ((1.0f / xq2) + (1.0f / eq2));
    float dx0 = 0.0f, dx1 = 0.0f, dx2 = 0.0f;
    float de0 = 0.0f, de1 = 0.0f, de2 = 0.0f;
    float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f;
    if (u1 != 0.0f) {
        float x0 = 0.5f * tt_xi + f2 * q * (y11 - xi * xi * y32);
        float x1 = -f2 * xi * q * invR3;
        float x2 = f1 * xi * y11 + f2 * xi * q * q * y32;
        float e0 = 0.5f * tt_et - f2 * xi * q * invR3;
        float e1 = -f2 * et * q * invR3;
        float e2 = f1 * invR + f2 * q * q * invR3;
        float q0 = 0.5f * tt_q + f2 * xi * (y11 - q * q * y32);
        float q1 = f2 * (invR - q * q * invR3);
        float q2 = f1 * q * y11 - f2 * q * (2.0f * y11 - q * q * y32);
        dx0 += u1 * x0; dx1 += u1 * (x1 * cd - x2 * sd); dx2 += u1 * (x1 * sd + x2 * cd);
        de0 += u1 * e0; de1 += u1 * (e1 * cd - e2 * sd); de2 += u1 * (e1 * sd + e2 * cd);
        dq0 += u1 * q0; dq1 += u1 * (q1 * cd - q2 * sd); dq2 += u1 * (q1 * sd + q2 * cd);
    }
    if (u2 != 0.0f) {
        float x0 = -f2 * xi * q * invR3;
        float x1 = 0.5f * tt_xi - f2 * et * q * invR3;
        float x2 = f1 * invR + f2 * q * q * invR3;
        float e0 = -f2 * et * q * invR3;
        float e1 = 0.5f * tt_et + f2 * q * (x11 - et * et * x32);
        float e2 = f1 * et * x11 + f2 * et * q * q * x32;
        float q0 = f2 * (invR - q * q * invR3);
        float q1 = 0.5f * tt_q + f2 * et * (x11 - q * q * x32);
        float q2 = f1 * q * x11 - f2 * q * (2.0f * x11 - q * q * x32);
        dx0 += u2 * x0; dx1 += u2 * (x1 * cd - x2 * sd); dx2 += u2 * (x1 * sd + x2 * cd);
        de0 += u2 * e0; de1 += u2 * (e1 * cd - e2 * sd); de2 += u2 * (e1 * sd + e2 * cd);
        dq0 += u2 * q0; dq1 += u2 * (q1 * cd - q2 * sd); dq2 += u2 * (q1 * sd + q2 * cd);
    }
    if (u3i != 0.0f) {
        float x0 = -f1 * xi * y11 + f2 * xi * q * q * y32;
        float x1 = -f1 * invR + f2 * q * q * invR3;
        float x2 = 0.5f * tt_xi - f2 * q * (-et * invR3 + y11 - xi * xi * y32);
        float e0 = -f1 * invR + f2 * q * q * invR3;
        float e1 = -f1 * et * x11 + f2 * et * q * q * x32;
        float e2 = 0.5f * tt_et - f2 * q * (x11 - et * et * x32 - xi * invR3);
        float q0 = -f1 * q * y11 - f2 * q * (2.0f * y11 - q * q * y32);
        float q1 = -f1 * q * x11 - f2 * q * (2.0f * x11 - q * q * x32);
        float q2 = 0.5f * tt_q - f2 * ((et * x11 + xi * y11) - q * q * (et * x32 + xi * y32));
        dx0 += u3i * x0; dx1 += u3i * (x1 * cd - x2 * sd); dx2 += u3i * (x1 * sd + x2 * cd);
        de0 += u3i * e0; de1 += u3i * (e1 * cd - e2 * sd); de2 += u3i * (e1 * sd + e2 * cd);
        dq0 += u3i * q0; dq1 += u3i * (q1 * cd - q2 * sd); dq2 += u3i * (q1 * sd + q2 * cd);
    }
    gx[0] += sgn * dx0; gx[1] += sgn * dx1; gx[2] += sgn * dx2;
    gy[0] += sgn * (de0 * cd + dq0 * sd);
    gy[1] += sgn * (de1 * cd + dq1 * sd);
    gy[2] += sgn * (de2 * cd + dq2 * sd);
    gz[0] += sgn * (s_z * (de0 * sd - dq0 * cd));
    gz[1] += sgn * (s_z * (de1 * sd - dq1 * cd));
    gz[2] += sgn * (s_z * (de2 * sd - dq2 * cd));
}

static inline void okada_eval_ubc_corner(
    float xi, float et, float q, float z, float sd, float cd, int vert,
    float alpha, float f_1a, float f_a, float u1, float u2, float u3i,
    float soft2, int need_grad, float sgn, float val[3], float gx[3],
    float gy[3], float gz[3])
{
    float R2 = xi * xi + et * et + q * q;
    if (R2 < soft2) R2 = soft2;
    float R = sqrtf(R2);
    float invR = 1.0f / R;
    float invR3 = invR / R2;
    float invR5 = invR3 / R2;
    float d_xi = R + xi, d_et = R + et;
    int s_xi = fabsf(d_xi) < 1.0e-12f * R;
    int s_et = fabsf(d_et) < 1.0e-12f * R;
    float x11 = s_xi ? 0.0f : (invR / d_xi);
    float y11 = s_et ? 0.0f : (invR / d_et);
    float x32 = s_xi ? 0.0f : (((2.0f * R + xi) * invR3) / (d_xi * d_xi));
    float y32 = s_et ? 0.0f : (((2.0f * R + et) * invR3) / (d_et * d_et));
    float ale = s_et ? -logf(fmaxf(R - et, 1.0e-30f)) : logf(d_et);
    float tt = (fabsf(q) < 1.0e-12f * R) ? 0.0f : atanf((xi * et) / (q * R));
    float d_t = et * sd - q * cd;
    float y_t = et * cd + q * sd;
    float Rd = fmaxf(R + d_t, 1.0e-12f * R);
    float Rd2 = Rd * Rd, Rd3 = Rd2 * Rd;
    float D11 = invR / Rd;
    float xq2 = xi * xi + q * q;
    float I1, I2, I3, I4, I5;
    float I1_x = 0.0f, I1_y = 0.0f, I1_z = 0.0f;
    float I2_x = 0.0f, I2_y = 0.0f, I2_z = 0.0f;
    float I3_x = 0.0f, I3_y = 0.0f, I3_z = 0.0f;
    float I4_x = 0.0f, I4_y = 0.0f, I4_z = 0.0f;
    float I5_x = 0.0f, I5_y = 0.0f, I5_z = 0.0f;
    float ale_x = xi * y11;
    float ale_y = invR * cd + q * y11 * sd;
    float ale_z = -(invR * sd - q * y11 * cd);

    if (vert) {
        I4 = -q / Rd;
        I5 = -(xi * sd) / Rd;
        I3 = 0.5f * ((et / Rd) + (y_t * q) / Rd2 - ale);
        I2 = -ale - I3;
        I1 = -0.5f * (xi * q) / Rd2;
        if (need_grad) {
            I4_x = (xi * q * invR) / Rd2;
            I4_y = -sd / Rd + (q * y_t * invR) / Rd2;
            I4_z = -q * D11;
            I5_x = -sd / Rd + (xi * xi * sd * invR) / Rd2;
            I5_y = (xi * sd * y_t * invR) / Rd2;
            I5_z = -xi * sd * D11;
            I3_x = 0.5f * (-(et * xi * invR) / Rd2 - (2.0f * y_t * q * xi * invR) / Rd3 - ale_x);
            I3_y = 0.5f * (-(et * y_t * invR) / Rd2 + (2.0f * y_t * sd) / Rd2 -
                           (2.0f * y_t * q * y_t * invR) / Rd3 - ale_y);
            I3_z = 0.5f * (-sd / Rd + et * D11 + (2.0f * y_t * q * D11) / Rd - ale_z);
            I2_x = -ale_x - I3_x; I2_y = -ale_y - I3_y; I2_z = -ale_z - I3_z;
            I1_x = -0.5f * q / Rd2 + (xi * xi * q * invR) / Rd3;
            I1_y = -0.5f * (xi * sd) / Rd2 + (xi * q * y_t * invR) / Rd3;
            I1_z = -(xi * q * D11) / Rd;
        }
    } else {
        float X = sqrtf(fmaxf(xq2, 1.0e-30f * R2));
        // Stabilized log1p formula for I4 = (ln(Rd) - sd*ln(R+et)) / cd
        if (!s_et && sd > 0.0f) {
            float w = (-q - et * (cd / (1.0f + sd))) / d_et;
            float wc = w * cd;
            float l1 = (fabsf(wc) < 0.5f) ? log1pf(wc) : logf(Rd / d_et);
            I4 = (l1 / cd) + (cd / (1.0f + sd)) * ale;
        } else {
            I4 = (logf(Rd) - sd * ale) / cd;
        }
        // Singularity-free atan2(D, N) formula for I5 (eliminates pi/cd blow-up!)
        float RX = R + X;
        float N = et * (X + q * cd) + X * RX * sd;
        float D = xi * RX * cd;
        I5 = (-2.0f / cd) * atan2f(D, N);
        I3 = ((y_t / Rd) / cd) - ale + (sd / cd) * I4;
        I2 = -ale - I3;
        I1 = -(xi / (cd * Rd)) - (sd / cd) * I5;
        if (need_grad) {
            I4_x = (xi * D11 - sd * ale_x) / cd;
            I4_y = (y_t * D11 - sd * ale_y) / cd;
            I4_z = (-invR - sd * ale_z) / cd;
            I3_x = (-(y_t * xi * invR) / Rd2) / cd - ale_x + (sd / cd) * I4_x;
            I3_y = ((1.0f / Rd) - (y_t * y_t * invR) / Rd2) / cd - ale_y + (sd / cd) * I4_y;
            I3_z = (y_t * D11) / cd - ale_z + (sd / cd) * I4_z;
            I2_x = -ale_x - I3_x; I2_y = -ale_y - I3_y; I2_z = -ale_z - I3_z;
            float nd2 = N * N + D * D;
            if (nd2 > 1.0e-30f * R2 * R2) {
                float inv_nd2 = (2.0f / cd) / nd2;
                float X_x = xi / X, X_y = (q * sd) / X, X_z = (q * cd) / X;
                float R_x = xi * invR, R_y = y_t * invR, R_z = -d_t * invR;
                float RX_x = R_x + X_x, RX_y = R_y + X_y, RX_z = R_z + X_z;
                float N_x = et * X_x + (X_x * RX + X * RX_x) * sd;
                float N_y = cd * (X + q * cd) + et * (X_y + sd * cd) + (X_y * RX + X * RX_y) * sd;
                float N_z = -sd * (X + q * cd) + et * (X_z + cd * cd) + (X_z * RX + X * RX_z) * sd;
                float D_x = (RX + xi * RX_x) * cd;
                float D_y = xi * RX_y * cd;
                float D_z = xi * RX_z * cd;
                I5_x = inv_nd2 * (D * N_x - N * D_x);
                I5_y = inv_nd2 * (D * N_y - N * D_y);
                I5_z = inv_nd2 * (D * N_z - N * D_z);
            }
            I1_x = ((-1.0f / Rd) + (xi * xi * invR) / Rd2) / cd - (sd / cd) * I5_x;
            I1_y = ((xi * y_t * invR) / Rd2) / cd - (sd / cd) * I5_y;
            I1_z = (-xi * D11) / cd - (sd / cd) * I5_z;
        }
    }

    float invRe = s_et ? 0.0f : (1.0f / d_et);
    float A = q * invRe;
    float qR = q * invR;
    // uB displacement
    float vb0 = 0.0f, vb1 = 0.0f, vb2 = 0.0f;
    if (u1 != 0.0f) {
        vb0 += u1 * (xi * q * y11 + tt + f_1a * I1 * sd);
        vb1 += u1 * (y_t * q * y11 + A * cd + f_1a * I2 * sd);
        vb2 += u1 * (d_t * q * y11 + A * sd + f_1a * I4 * sd);
    }
    if (u2 != 0.0f) {
        vb0 += u2 * (qR - f_1a * I3 * sd * cd);
        vb1 += u2 * (y_t * q * x11 + cd * tt - f_1a * I1 * sd * cd);
        vb2 += u2 * (d_t * q * x11 + sd * tt - f_1a * I5 * sd * cd);
    }
    if (u3i != 0.0f) {
        vb0 += u3i * (-q * q * y11 + f_1a * I3 * sd * sd);
        vb1 += u3i * (d_t * q * x11 + sd * (xi * q * y11 - tt) + f_1a * I1 * sd * sd);
        vb2 += u3i * (-y_t * q * x11 - cd * (xi * q * y11 - tt) + f_1a * I5 * sd * sd);
    }

    // uC displacement (needed for z != 0 AND for du/dz at z == 0!)
    float vc0 = 0.0f, vc1 = 0.0f, vc2 = 0.0f;
    float c_t = d_t + z;
    float h = q * cd - z;
    float Z32 = sd * invR3 - h * y32;
    if (z != 0.0f || need_grad) {
        if (u1 != 0.0f) {
            float a0 = f_a * xi * y11 * cd - alpha * xi * q * Z32;
            float a1 = f_a * (cd * invR + 2.0f * q * y11 * sd) - alpha * c_t * q * invR3;
            float a2 = f_a * q * y11 * cd - alpha * (c_t * et * invR3 - z * y11 + xi * xi * Z32);
            vc0 -= u1 * a0; vc1 -= u1 * (a1 * cd - a2 * sd); vc2 += u1 * (a1 * sd + a2 * cd);
        }
        if (u2 != 0.0f) {
            float a0 = f_a * cd * invR - q * y11 * sd - alpha * c_t * q * invR3;
            float a1 = f_a * y_t * x11 - alpha * c_t * et * q * x32;
            float a2 = -d_t * x11 - xi * y11 * sd - alpha * c_t * (x11 - q * q * x32);
            vc0 -= u2 * a0; vc1 -= u2 * (a1 * cd - a2 * sd); vc2 += u2 * (a1 * sd + a2 * cd);
        }
        if (u3i != 0.0f) {
            float a0 = -f_a * (sd * invR + q * y11 * cd) - alpha * (z * y11 - q * q * Z32);
            float a1 = f_a * 2.0f * xi * y11 * sd + d_t * x11 - alpha * c_t * (x11 - q * q * x32);
            float a2 = f_a * (y_t * x11 + xi * y11 * cd) + alpha * q * (c_t * et * x32 + xi * Z32);
            vc0 -= u3i * a0; vc1 -= u3i * (a1 * cd - a2 * sd); vc2 += u3i * (a1 * sd + a2 * cd);
        }
    }

    val[0] += sgn * (vb0 + z * vc0);
    val[1] += sgn * (vb1 + z * vc1);
    val[2] += sgn * (vb2 + z * vc2);

    if (!need_grad) return;

    // uB gradients + uC term in du/dz
    float eq2 = et * et + q * q;
    float tt_xi = (fabsf(q) < 1.0e-12f * R || xq2 < 1.0e-24f * R2) ? 0.0f : (q * et) / (R * xq2);
    float tt_et = (fabsf(q) < 1.0e-12f * R || eq2 < 1.0e-24f * R2) ? 0.0f : (q * xi) / (R * eq2);
    float tt_q = (xq2 < 1.0e-24f * R2 || eq2 < 1.0e-24f * R2)
                     ? 0.0f
                     : -(xi * et * invR) * ((1.0f / xq2) + (1.0f / eq2));
    float tt_x = tt_xi;
    float tt_y = tt_et * cd + tt_q * sd;
    float tt_z = -(tt_et * sd - tt_q * cd);
    float y11_x = -xi * y32;
    float y11_y = -invR3 * cd - q * y32 * sd;
    float y11_z = invR3 * sd - q * y32 * cd;
    float x11_x = -invR3;
    float x11_y = -et * x32 * cd - q * x32 * sd;
    float x11_z = et * x32 * sd - q * x32 * cd;
    float A_x = -A * ale_x, A_y = sd * invRe - A * ale_y, A_z = cd * invRe - A * ale_z;
    float qR_x = -xi * q * invR3;
    float qR_y = sd * invR - q * y_t * invR3;
    float qR_z = cd * invR + q * d_t * invR3;

    float bx0 = 0.0f, bx1 = 0.0f, bx2 = 0.0f;
    float by0 = 0.0f, by1 = 0.0f, by2 = 0.0f;
    float bz0 = vc0, bz1 = vc1, bz2 = vc2;
    if (u1 != 0.0f) {
        bx0 += u1 * (q * y11 + xi * q * y11_x + tt_x + f_1a * I1_x * sd);
        by0 += u1 * (xi * (sd * y11 + q * y11_y) + tt_y + f_1a * I1_y * sd);
        bz0 += u1 * (xi * (cd * y11 + q * y11_z) + tt_z + f_1a * I1_z * sd);
        bx1 += u1 * (y_t * q * y11_x + A_x * cd + f_1a * I2_x * sd);
        by1 += u1 * (q * y11 + y_t * (sd * y11 + q * y11_y) + A_y * cd + f_1a * I2_y * sd);
        bz1 += u1 * (y_t * (cd * y11 + q * y11_z) + A_z * cd + f_1a * I2_z * sd);
        bx2 += u1 * (d_t * q * y11_x + A_x * sd + f_1a * I4_x * sd);
        by2 += u1 * (d_t * (sd * y11 + q * y11_y) + A_y * sd + f_1a * I4_y * sd);
        bz2 += u1 * (-q * y11 + d_t * (cd * y11 + q * y11_z) + A_z * sd + f_1a * I4_z * sd);
    }
    if (u2 != 0.0f) {
        bx0 += u2 * (qR_x - f_1a * I3_x * sd * cd);
        by0 += u2 * (qR_y - f_1a * I3_y * sd * cd);
        bz0 += u2 * (qR_z - f_1a * I3_z * sd * cd);
        bx1 += u2 * (y_t * q * x11_x + cd * tt_x - f_1a * I1_x * sd * cd);
        by1 += u2 * (q * x11 + y_t * (sd * x11 + q * x11_y) + cd * tt_y - f_1a * I1_y * sd * cd);
        bz1 += u2 * (y_t * (cd * x11 + q * x11_z) + cd * tt_z - f_1a * I1_z * sd * cd);
        bx2 += u2 * (d_t * q * x11_x + sd * tt_x - f_1a * I5_x * sd * cd);
        by2 += u2 * (d_t * (sd * x11 + q * x11_y) + sd * tt_y - f_1a * I5_y * sd * cd);
        bz2 += u2 * (-q * x11 + d_t * (cd * x11 + q * x11_z) + sd * tt_z - f_1a * I5_z * sd * cd);
    }
    if (u3i != 0.0f) {
        bx0 += u3i * (-q * q * y11_x + f_1a * I3_x * sd * sd);
        by0 += u3i * (-2.0f * q * sd * y11 - q * q * y11_y + f_1a * I3_y * sd * sd);
        bz0 += u3i * (-2.0f * q * cd * y11 - q * q * y11_z + f_1a * I3_z * sd * sd);
        bx1 += u3i * (d_t * q * x11_x + sd * (q * y11 + xi * q * y11_x - tt_x) + f_1a * I1_x * sd * sd);
        by1 += u3i * (d_t * (sd * x11 + q * x11_y) + sd * (xi * (sd * y11 + q * y11_y) - tt_y) + f_1a * I1_y * sd * sd);
        bz1 += u3i * (-q * x11 + d_t * (cd * x11 + q * x11_z) + sd * (xi * (cd * y11 + q * y11_z) - tt_z) + f_1a * I1_z * sd * sd);
        bx2 += u3i * (-y_t * q * x11_x - cd * (q * y11 + xi * q * y11_x - tt_x) + f_1a * I5_x * sd * sd);
        by2 += u3i * (-q * x11 - y_t * (sd * x11 + q * x11_y) - cd * (xi * (sd * y11 + q * y11_y) - tt_y) + f_1a * I5_y * sd * sd);
        bz2 += u3i * (-y_t * (cd * x11 + q * x11_z) - cd * (xi * (cd * y11 + q * y11_z) - tt_z) + f_1a * I5_z * sd * sd);
    }

    // Add z * d(uC)/d(x, y, z) only when z != 0
    if (z != 0.0f) {
        float x53 = s_xi ? 0.0f : (((8.0f * R2 + 9.0f * R * xi + 3.0f * xi * xi) * invR5) /
                                   (d_xi * d_xi * d_xi));
        float y53 = s_et ? 0.0f : (((8.0f * R2 + 9.0f * R * et + 3.0f * et * et) * invR5) /
                                   (d_et * d_et * d_et));
        float x32_x = -3.0f * invR5, x32_y = -y_t * x53, x32_z = d_t * x53;
        float y32_x = -xi * y53;
        float y32_y = -3.0f * invR5 * cd - q * sd * y53;
        float y32_z = 3.0f * invR5 * sd - q * cd * y53;
        float Z32_x = -3.0f * xi * sd * invR5 - h * y32_x;
        float Z32_y = -3.0f * y_t * sd * invR5 - sd * cd * y32 - h * y32_y;
        float Z32_z = 3.0f * d_t * sd * invR5 + sd * sd * y32 - h * y32_z;
        float iR_x = -xi * invR3, iR_y = -y_t * invR3, iR_z = d_t * invR3;
        float iR3_x = -3.0f * xi * invR5, iR3_y = -3.0f * y_t * invR5, iR3_z = 3.0f * d_t * invR5;
        float cx0 = 0.0f, cx1 = 0.0f, cx2 = 0.0f;
        float cy0 = 0.0f, cy1 = 0.0f, cy2 = 0.0f;
        float cz0 = 0.0f, cz1 = 0.0f, cz2 = 0.0f;
        if (u1 != 0.0f) {
            float x0 = f_a * (y11 + xi * y11_x) * cd - alpha * q * (Z32 + xi * Z32_x);
            float x1 = f_a * (cd * iR_x + 2.0f * q * y11_x * sd) - alpha * c_t * q * iR3_x;
            float x2 = f_a * q * y11_x * cd - alpha * (c_t * et * iR3_x - z * y11_x + 2.0f * xi * Z32 + xi * xi * Z32_x);
            float y0_ = f_a * xi * y11_y * cd - alpha * xi * (sd * Z32 + q * Z32_y);
            float y1_ = f_a * (cd * iR_y + 2.0f * (sd * y11 + q * y11_y) * sd) - alpha * c_t * (sd * invR3 + q * iR3_y);
            float y2_ = f_a * (sd * y11 + q * y11_y) * cd - alpha * (c_t * (cd * invR3 + et * iR3_y) - z * y11_y + xi * xi * Z32_y);
            float z0_ = f_a * xi * y11_z * cd - alpha * xi * (cd * Z32 + q * Z32_z);
            float z1_ = f_a * (cd * iR_z + 2.0f * (cd * y11 + q * y11_z) * sd) - alpha * c_t * (cd * invR3 + q * iR3_z);
            float z2_ = f_a * (cd * y11 + q * y11_z) * cd - alpha * (c_t * (-sd * invR3 + et * iR3_z) - (y11 + z * y11_z) + xi * xi * Z32_z);
            cx0 -= u1 * x0; cx1 -= u1 * (x1 * cd - x2 * sd); cx2 += u1 * (x1 * sd + x2 * cd);
            cy0 -= u1 * y0_; cy1 -= u1 * (y1_ * cd - y2_ * sd); cy2 += u1 * (y1_ * sd + y2_ * cd);
            cz0 -= u1 * z0_; cz1 -= u1 * (z1_ * cd - z2_ * sd); cz2 += u1 * (z1_ * sd + z2_ * cd);
        }
        if (u2 != 0.0f) {
            float x0 = f_a * cd * iR_x - q * y11_x * sd - alpha * c_t * q * iR3_x;
            float x1 = f_a * y_t * x11_x - alpha * c_t * et * q * x32_x;
            float x2 = -d_t * x11_x - (y11 + xi * y11_x) * sd - alpha * c_t * (x11_x - q * q * x32_x);
            float y0_ = f_a * cd * iR_y - (sd * y11 + q * y11_y) * sd - alpha * c_t * (sd * invR3 + q * iR3_y);
            float y1_ = f_a * (x11 + y_t * x11_y) - alpha * c_t * (cd * q * x32 + et * sd * x32 + et * q * x32_y);
            float y2_ = -d_t * x11_y - xi * y11_y * sd - alpha * c_t * (x11_y - 2.0f * q * sd * x32 - q * q * x32_y);
            float z0_ = f_a * cd * iR_z - (cd * y11 + q * y11_z) * sd - alpha * c_t * (cd * invR3 + q * iR3_z);
            float z1_ = f_a * y_t * x11_z - alpha * c_t * (-sd * q * x32 + et * cd * x32 + et * q * x32_z);
            float z2_ = x11 - d_t * x11_z - xi * y11_z * sd - alpha * c_t * (x11_z - 2.0f * q * cd * x32 - q * q * x32_z);
            cx0 -= u2 * x0; cx1 -= u2 * (x1 * cd - x2 * sd); cx2 += u2 * (x1 * sd + x2 * cd);
            cy0 -= u2 * y0_; cy1 -= u2 * (y1_ * cd - y2_ * sd); cy2 += u2 * (y1_ * sd + y2_ * cd);
            cz0 -= u2 * z0_; cz1 -= u2 * (z1_ * cd - z2_ * sd); cz2 += u2 * (z1_ * sd + z2_ * cd);
        }
        if (u3i != 0.0f) {
            float x0 = -f_a * (sd * iR_x + q * y11_x * cd) - alpha * (z * y11_x - q * q * Z32_x);
            float x1 = f_a * 2.0f * (y11 + xi * y11_x) * sd + d_t * x11_x - alpha * c_t * (x11_x - q * q * x32_x);
            float x2 = f_a * (y_t * x11_x + (y11 + xi * y11_x) * cd) + alpha * q * (c_t * et * x32_x + Z32 + xi * Z32_x);
            float y0_ = -f_a * (sd * iR_y + (sd * y11 + q * y11_y) * cd) - alpha * (z * y11_y - 2.0f * q * sd * Z32 - q * q * Z32_y);
            float y1_ = f_a * 2.0f * xi * y11_y * sd + d_t * x11_y - alpha * c_t * (x11_y - 2.0f * q * sd * x32 - q * q * x32_y);
            float y2_ = f_a * (x11 + y_t * x11_y + xi * y11_y * cd) + alpha * sd * (c_t * et * x32 + xi * Z32) +
                        alpha * q * (c_t * (cd * x32 + et * x32_y) + xi * Z32_y);
            float z0_ = -f_a * (sd * iR_z + (cd * y11 + q * y11_z) * cd) - alpha * (y11 + z * y11_z - 2.0f * q * cd * Z32 - q * q * Z32_z);
            float z1_ = f_a * 2.0f * xi * y11_z * sd - x11 + d_t * x11_z - alpha * c_t * (x11_z - 2.0f * q * cd * x32 - q * q * x32_z);
            float z2_ = f_a * (y_t * x11_z + xi * y11_z * cd) + alpha * cd * (c_t * et * x32 + xi * Z32) +
                        alpha * q * (c_t * (-sd * x32 + et * x32_z) + xi * Z32_z);
            cx0 -= u3i * x0; cx1 -= u3i * (x1 * cd - x2 * sd); cx2 += u3i * (x1 * sd + x2 * cd);
            cy0 -= u3i * y0_; cy1 -= u3i * (y1_ * cd - y2_ * sd); cy2 += u3i * (y1_ * sd + y2_ * cd);
            cz0 -= u3i * z0_; cz1 -= u3i * (z1_ * cd - z2_ * sd); cz2 += u3i * (z1_ * sd + z2_ * cd);
        }
        bx0 += z * cx0; bx1 += z * cx1; bx2 += z * cx2;
        by0 += z * cy0; by1 += z * cy1; by2 += z * cy2;
        bz0 += z * cz0; bz1 += z * cz1; bz2 += z * cz2;
    } else {
        // At z == 0, ua(r) - ua(i) cancels for val, gx, gy and contributes +2*(de*sd - dq*cd) to bz
        float f1 = 0.5f * (1.0f - alpha), f2 = 0.5f * alpha;
        float de0 = 0.0f, de1 = 0.0f, de2 = 0.0f;
        float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f;
        if (u1 != 0.0f) {
            float e0 = 0.5f * tt_et - f2 * xi * q * invR3;
            float e1 = -f2 * et * q * invR3;
            float e2 = f1 * invR + f2 * q * q * invR3;
            float q0 = 0.5f * tt_q + f2 * xi * (y11 - q * q * y32);
            float q1 = f2 * (invR - q * q * invR3);
            float q2 = f1 * q * y11 - f2 * q * (2.0f * y11 - q * q * y32);
            de0 += u1 * e0; de1 += u1 * (e1 * cd - e2 * sd); de2 += u1 * (e1 * sd + e2 * cd);
            dq0 += u1 * q0; dq1 += u1 * (q1 * cd - q2 * sd); dq2 += u1 * (q1 * sd + q2 * cd);
        }
        if (u2 != 0.0f) {
            float e0 = -f2 * et * q * invR3;
            float e1 = 0.5f * tt_et + f2 * q * (x11 - et * et * x32);
            float e2 = f1 * et * x11 + f2 * et * q * q * x32;
            float q0 = f2 * (invR - q * q * invR3);
            float q1 = 0.5f * tt_q + f2 * et * (x11 - q * q * x32);
            float q2 = f1 * q * x11 - f2 * q * (2.0f * x11 - q * q * x32);
            de0 += u2 * e0; de1 += u2 * (e1 * cd - e2 * sd); de2 += u2 * (e1 * sd + e2 * cd);
            dq0 += u2 * q0; dq1 += u2 * (q1 * cd - q2 * sd); dq2 += u2 * (q1 * sd + q2 * cd);
        }
        if (u3i != 0.0f) {
            float e0 = -f1 * invR + f2 * q * q * invR3;
            float e1 = -f1 * et * x11 + f2 * et * q * q * x32;
            float e2 = 0.5f * tt_et - f2 * q * (x11 - et * et * x32 - xi * invR3);
            float q0 = -f1 * q * y11 - f2 * q * (2.0f * y11 - q * q * y32);
            float q1 = -f1 * q * x11 - f2 * q * (2.0f * x11 - q * q * x32);
            float q2 = 0.5f * tt_q - f2 * ((et * x11 + xi * y11) - q * q * (et * x32 + xi * y32));
            de0 += u3i * e0; de1 += u3i * (e1 * cd - e2 * sd); de2 += u3i * (e1 * sd + e2 * cd);
            dq0 += u3i * q0; dq1 += u3i * (q1 * cd - q2 * sd); dq2 += u3i * (q1 * sd + q2 * cd);
        }
        bz0 += 2.0f * (de0 * sd - dq0 * cd);
        bz1 += 2.0f * (de1 * sd - dq1 * cd);
        bz2 += 2.0f * (de2 * sd - dq2 * cd);
    }

    gx[0] += sgn * bx0; gx[1] += sgn * bx1; gx[2] += sgn * bx2;
    gy[0] += sgn * by0; gy[1] += sgn * by1; gy[2] += sgn * by2;
    gz[0] += sgn * bz0; gz[1] += sgn * bz1; gz[2] += sgn * bz2;
}

typedef struct okada_range_ctx {
    const float *obs_xyz;
    const okada_fault_pre *fpre;
    uint32_t n_faults;
    const okada_recv_pre *rpre;
    float *disp_out;
    float *grad_out;
    float *stress_out;
    float *cfs_out;
    uint32_t o0, o1;
    uint32_t parts;
    _Atomic uint32_t status_flags;
    double tot_part[BM_GEODYN_MAX_THREADS];
    double aux_part[BM_GEODYN_MAX_THREADS];
    double sc_part[BM_GEODYN_MAX_THREADS];
    double ss_part[BM_GEODYN_MAX_THREADS];
    double pk_part[BM_GEODYN_MAX_THREADS];
} okada_range_ctx;

static void okada_range_worker(void *vctx, uint32_t pid)
{
    okada_range_ctx *c = (okada_range_ctx *)vctx;
    const uint32_t n = c->o1 - c->o0;
    const uint32_t s0 = c->o0 + (uint32_t)(((uint64_t)n * pid) / c->parts);
    const uint32_t s1 = c->o0 + (uint32_t)(((uint64_t)n * (pid + 1u)) / c->parts);
    const okada_recv_pre rp = *c->rpre;
    const uint32_t nf = c->n_faults;
    const okada_fault_pre *fpre = c->fpre;
    uint32_t fl = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    for (uint32_t o = s0; o < s1; o++) {
        float ox = c->obs_xyz[(size_t)o * 3u + 0u];
        float oy = c->obs_xyz[(size_t)o * 3u + 1u];
        float oz = c->obs_xyz[(size_t)o * 3u + 2u];
        if (!isfinite(ox) || !isfinite(oy) || !isfinite(oz)) {
            fl |= GEO_ST_NONFINITE;
            continue;
        }
        if (oz > 0.0f) {
            fl |= GEO_ST_RANGE;
            continue;
        }

        double ux_g = 0.0, uy_g = 0.0, uz_g = 0.0;
        double gg[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

        for (uint32_t f = 0u; f < nf; f++) {
            const okada_fault_pre fp = fpre[f];
            float dx = ox - fp.xf, dy = oy - fp.yf;
            // Local fault coords: e1 = (sphi, cphi), e2 = (-cphi, sphi)
            float lx = dx * fp.sphi + dy * fp.cphi;
            float ly = -dx * fp.cphi + dy * fp.sphi;
            float d_r = fp.depth_c + oz;
            float p_r = ly * fp.cd + d_r * fp.sd;
            float q_r = ly * fp.sd - d_r * fp.cd;
            float d_i = fp.depth_c - oz;
            float p_i = ly * fp.cd + d_i * fp.sd;
            float q_i = ly * fp.sd - d_i * fp.cd;

            float val[3] = {0.0f, 0.0f, 0.0f};
            float gx[3] = {0.0f, 0.0f, 0.0f};
            float gy[3] = {0.0f, 0.0f, 0.0f};
            float gz[3] = {0.0f, 0.0f, 0.0f};

            const float xis[2] = {lx + fp.half_l, lx - fp.half_l};
            const float er[2] = {p_r + fp.half_w, p_r - fp.half_w};
            const float ei[2] = {p_i + fp.half_w, p_i - fp.half_w};
            const float sgns[2] = {1.0f, -1.0f};

            for (int a = 0; a < 2; a++) {
                for (int b = 0; b < 2; b++) {
                    float sgn = sgns[a] * sgns[b];
                    if (oz != 0.0f) {
                        okada_eval_ua_corner(xis[a], er[b], q_r, fp.sd, fp.cd,
                                             1.0f, rp.f1, rp.f2, fp.u1, fp.u2,
                                             fp.u3i, rp.soft2, rp.need_grad,
                                             sgn, val, gx, gy, gz);
                        okada_eval_ua_corner(xis[a], ei[b], q_i, fp.sd, fp.cd,
                                             -1.0f, rp.f1, rp.f2, fp.u1, fp.u2,
                                             fp.u3i, rp.soft2, rp.need_grad,
                                             -sgn, val, gx, gy, gz);
                    }
                    okada_eval_ubc_corner(xis[a], ei[b], q_i, oz, fp.sd, fp.cd,
                                          fp.vert, rp.alpha, rp.f_1a, rp.f_a,
                                          fp.u1, fp.u2, fp.u3i, rp.soft2,
                                          rp.need_grad, sgn, val, gx, gy, gz);
                }
            }

            float ul0 = val[0] * GEO_INV_TWO_PI_F;
            float ul1 = val[1] * GEO_INV_TWO_PI_F;
            float ul2 = val[2] * GEO_INV_TWO_PI_F;
            // Rotate local -> global: u_glob = R * u_loc, R = [[sphi, -cphi, 0], [cphi, sphi, 0], [0, 0, 1]]
            ux_g += (double)(fp.sphi * ul0 - fp.cphi * ul1);
            uy_g += (double)(fp.cphi * ul0 + fp.sphi * ul1);
            uz_g += (double)ul2;

            if (rp.need_grad) {
                float L[9] = {
                    gx[0] * GEO_INV_TWO_PI_F, gy[0] * GEO_INV_TWO_PI_F, gz[0] * GEO_INV_TWO_PI_F,
                    gx[1] * GEO_INV_TWO_PI_F, gy[1] * GEO_INV_TWO_PI_F, gz[1] * GEO_INV_TWO_PI_F,
                    gx[2] * GEO_INV_TWO_PI_F, gy[2] * GEO_INV_TWO_PI_F, gz[2] * GEO_INV_TWO_PI_F,
                };
                // G_glob = R * L * R^T
                float r00 = fp.sphi, r01 = -fp.cphi;
                float r10 = fp.cphi, r11 = fp.sphi;
                // M = R * L
                float m00 = r00 * L[0] + r01 * L[3], m01 = r00 * L[1] + r01 * L[4], m02 = r00 * L[2] + r01 * L[5];
                float m10 = r10 * L[0] + r11 * L[3], m11 = r10 * L[1] + r11 * L[4], m12 = r10 * L[2] + r11 * L[5];
                float m20 = L[6], m21 = L[7], m22 = L[8];
                gg[0] += (double)(m00 * r00 + m01 * r01);
                gg[1] += (double)(m00 * r10 + m01 * r11);
                gg[2] += (double)m02;
                gg[3] += (double)(m10 * r00 + m11 * r01);
                gg[4] += (double)(m10 * r10 + m11 * r11);
                gg[5] += (double)m12;
                gg[6] += (double)(m20 * r00 + m21 * r01);
                gg[7] += (double)(m20 * r10 + m21 * r11);
                gg[8] += (double)m22;
            }
        }

        float ux_f = (float)ux_g, uy_f = (float)uy_g, uz_f = (float)uz_g;
        if (!isfinite(ux_f) || !isfinite(uy_f) || !isfinite(uz_f)) {
            fl |= GEO_ST_NONFINITE;
            continue;
        }
        c->disp_out[(size_t)o * 3u + 0u] = ux_f;
        c->disp_out[(size_t)o * 3u + 1u] = uy_f;
        c->disp_out[(size_t)o * 3u + 2u] = uz_f;
        double dmag = sqrt(ux_g * ux_g + uy_g * uy_g + uz_g * uz_g);
        tot += dmag;
        ssq_add_d(&sc, &ss, dmag);
        if (dmag > pk) pk = dmag;

        if (rp.need_grad) {
            float g0 = (float)gg[0], g1 = (float)gg[1], g2 = (float)gg[2];
            float g3 = (float)gg[3], g4 = (float)gg[4], g5 = (float)gg[5];
            float g6 = (float)gg[6], g7 = (float)gg[7], g8 = (float)gg[8];
            if (!isfinite(g0) || !isfinite(g1) || !isfinite(g2) ||
                !isfinite(g3) || !isfinite(g4) || !isfinite(g5) ||
                !isfinite(g6) || !isfinite(g7) || !isfinite(g8)) {
                fl |= GEO_ST_NONFINITE;
                continue;
            }
            if (c->grad_out != NULL) {
                float *go = c->grad_out + (size_t)o * 9u;
                go[0] = g0; go[1] = g1; go[2] = g2;
                go[3] = g3; go[4] = g4; go[5] = g5;
                go[6] = g6; go[7] = g7; go[8] = g8;
            }
            float div = g0 + g4 + g8;
            float sxx = rp.lam * div + 2.0f * rp.mu * g0;
            float syy = rp.lam * div + 2.0f * rp.mu * g4;
            float szz = rp.lam * div + 2.0f * rp.mu * g8;
            float sxy = rp.mu * (g1 + g3);
            float sxz = rp.mu * (g2 + g6);
            float syz = rp.mu * (g5 + g7);
            if (!isfinite(sxx) || !isfinite(syy) || !isfinite(szz) ||
                !isfinite(sxy) || !isfinite(sxz) || !isfinite(syz)) {
                fl |= GEO_ST_NONFINITE;
                continue;
            }
            if (c->stress_out != NULL) {
                float *so = c->stress_out + (size_t)o * 6u;
                so[0] = sxx; so[1] = syy; so[2] = szz;
                so[3] = sxy; so[4] = sxz; so[5] = syz;
            }
            if (c->cfs_out != NULL) {
                float tx = sxx * rp.nx + sxy * rp.ny + sxz * rp.nz;
                float ty = sxy * rp.nx + syy * rp.ny + syz * rp.nz;
                float tz = sxz * rp.nx + syz * rp.ny + szz * rp.nz;
                float sig_n = tx * rp.nx + ty * rp.ny + tz * rp.nz;
                float tau = tx * rp.sx + ty * rp.sy + tz * rp.sz;
                float cfs = tau + rp.fric_mu * sig_n;
                if (!isfinite(cfs)) {
                    fl |= GEO_ST_NONFINITE;
                    continue;
                }
                c->cfs_out[o] = cfs;
                aux += (double)cfs;
            }
        }
    }
    if (fl != 0u) {
        atomic_fetch_or_explicit(&c->status_flags, fl, memory_order_relaxed);
    }
    c->tot_part[pid] = tot;
    c->aux_part[pid] = aux;
    c->sc_part[pid] = sc;
    c->ss_part[pid] = ss;
    c->pk_part[pid] = pk;
}

GEO_HIDDEN bm_status bm_geodyn_cpu_okada_range(
    const float *obs_xyz_in, const float *faults_in, float *disp_out,
    float *grad_out, float *stress_out, float *cfs_out,
    const bm_geodyn_okada_params *params, uint32_t o0, uint32_t o1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    if (o0 >= o1) {
        if (tot_out) *tot_out = 0.0;
        if (aux_out) *aux_out = 0.0;
        if (sc_out) *sc_out = 0.0;
        if (ss_out) *ss_out = 0.0;
        if (pk_out) *pk_out = 0.0;
        return BM_OK;
    }
    const uint32_t nf = params->n_faults;
    // Validate & precompute fault patches (NONFINITE > RANGE)
    int fslot = -1;
    okada_fault_pre *fpre = (okada_fault_pre *)geo_scratch_alloc(
        (size_t)nf * sizeof(okada_fault_pre), &fslot);
    if (fpre == NULL) return BM_ERR_MEMORY;
    uint32_t fflags = 0u;
    for (uint32_t f = 0u; f < nf; f++) {
        const float *row = faults_in + (size_t)f * BM_GEODYN_OKADA_FAULT_STRIDE;
        int bad_nf = 0;
        for (uint32_t k = 0u; k < BM_GEODYN_OKADA_FAULT_STRIDE; k++) {
            if (!isfinite(row[k])) bad_nf = 1;
        }
        if (bad_nf) {
            fflags |= GEO_ST_NONFINITE;
            continue;
        }
        float dc = row[2], L = row[3], W = row[4], str = row[5], dip = row[6];
        if (dc <= 0.0f || L <= 0.0f || W <= 0.0f || dip <= 0.0f ||
            dip > GEO_HALF_PI_F + 1.0e-5f) {
            fflags |= GEO_ST_RANGE;
            continue;
        }
        float sd = sinf(dip), cd = cosf(dip);
        int vert = fabsf(cd) < 1.0e-3f;
        if (vert) { cd = 0.0f; sd = 1.0f; }
        if (dc - 0.5f * W * sd < -1.0e-4f * (dc + W)) {
            fflags |= GEO_ST_RANGE;
            continue;
        }
        fpre[f].xf = row[0];
        fpre[f].yf = row[1];
        fpre[f].depth_c = dc;
        fpre[f].half_l = 0.5f * L;
        fpre[f].half_w = 0.5f * W;
        fpre[f].sphi = sinf(str);
        fpre[f].cphi = cosf(str);
        fpre[f].sd = sd;
        fpre[f].cd = cd;
        fpre[f].u1 = row[7];
        fpre[f].u2 = row[8];
        fpre[f].u3i = -row[9]; // +u3 = tensile opening/inflation
        fpre[f].vert = vert;
    }
    if ((fflags & GEO_ST_NONFINITE) != 0u) {
        geo_scratch_free(fpre, fslot);
        return BM_ERR_NONFINITE;
    }
    // Check obs non-finite priority even if faults had RANGE
    if (fflags != 0u) {
        const size_t n_obs_floats = (size_t)(o1 - o0) * 3u;
        if (!check_all_finite_neon(obs_xyz_in + (size_t)o0 * 3u, n_obs_floats)) {
            geo_scratch_free(fpre, fslot);
            return BM_ERR_NONFINITE;
        }
        geo_scratch_free(fpre, fslot);
        return BM_ERR_RANGE;
    }

    const float lam = params->lame_lambda == 0.0f ? 3.0e10f : params->lame_lambda;
    const float mu = params->shear_mu == 0.0f ? 3.0e10f : params->shear_mu;
    const float alpha = (lam + mu) / (lam + 2.0f * mu);
    const float rdip = params->recv_dip_rad == 0.0f ? GEO_HALF_PI_F : params->recv_dip_rad;
    const float rs = sinf(params->recv_strike_rad), rc = cosf(params->recv_strike_rad);
    const float rsd = sinf(rdip), rcd = cosf(rdip);
    const float rr_s = sinf(params->recv_rake_rad), rr_c = cosf(params->recv_rake_rad);
    const float soft = params->softening == 0.0f ? 1.0e-6f : params->softening;
    okada_recv_pre rpre;
    rpre.lam = lam; rpre.mu = mu; rpre.alpha = alpha;
    rpre.f_1a = (1.0f - alpha) / alpha;
    rpre.f_a = 1.0f - alpha;
    rpre.f1 = 0.5f * (1.0f - alpha);
    rpre.f2 = 0.5f * alpha;
    rpre.fric_mu = params->friction_mu;
    rpre.soft2 = fmaxf(soft * soft, 1.0e-20f);
    // Receiver fault normal n = e_s x e_u and rake slip s = cos(rake)*e_s + sin(rake)*e_u
    float esx = rs, esy = rc, esz = 0.0f;
    float eux = -rc * rcd, euy = rs * rcd, euz = rsd;
    rpre.nx = esy * euz - esz * euy;
    rpre.ny = esz * eux - esx * euz;
    rpre.nz = esx * euy - esy * eux;
    rpre.sx = rr_c * esx + rr_s * eux;
    rpre.sy = rr_c * esy + rr_s * euy;
    rpre.sz = rr_c * esz + rr_s * euz;
    rpre.need_grad = (grad_out != NULL || stress_out != NULL || cfs_out != NULL);

    uint32_t parts = resolve_threads(params->threads, o1 - o0, 64u);
    okada_range_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.obs_xyz = obs_xyz_in;
    ctx.fpre = fpre;
    ctx.n_faults = nf;
    ctx.rpre = &rpre;
    ctx.disp_out = disp_out;
    ctx.grad_out = grad_out;
    ctx.stress_out = stress_out;
    ctx.cfs_out = cfs_out;
    ctx.o0 = o0;
    ctx.o1 = o1;
    ctx.parts = parts;
    atomic_init(&ctx.status_flags, 0u);

    if (parts <= 1u) okada_range_worker(&ctx, 0u);
    else bm_sme_pool_run(okada_range_worker, &ctx, parts);

    geo_scratch_free(fpre, fslot);
    uint32_t fl = atomic_load_explicit(&ctx.status_flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t p = 0u; p < parts; p++) {
        tot += ctx.tot_part[p];
        aux += ctx.aux_part[p];
        ssq_merge_d(&sc, &ss, ctx.sc_part[p], ctx.ss_part[p]);
        if (ctx.pk_part[p] > pk) pk = ctx.pk_part[p];
    }
    if (tot_out) *tot_out = tot;
    if (aux_out) *aux_out = aux;
    if (sc_out) *sc_out = sc;
    if (ss_out) *ss_out = ss;
    if (pk_out) *pk_out = pk;
    return BM_OK;
}

bm_status bm_cpu_geodyn_okada_f32(const float *obs_xyz_in,
                                  const float *faults_in, float *disp_out,
                                  float *grad_out, float *stress_out,
                                  float *cfs_out,
                                  const bm_geodyn_okada_params *params,
                                  bm_geodyn_info *info)
{
    bm_status st = bm_geodyn_okada_params_check(params);
    if (st != BM_OK) return st;
    if (obs_xyz_in == NULL || faults_in == NULL || disp_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t no = params->n_obs, nf = params->n_faults;
    geo_ptr_range ins[2] = {
        {obs_xyz_in, no * 3u * 4u},
        {faults_in, nf * BM_GEODYN_OKADA_FAULT_STRIDE * 4u},
    };
    geo_ptr_range outs[4] = {
        {disp_out, no * 3u * 4u},
        {grad_out, grad_out ? no * 9u * 4u : 0u},
        {stress_out, stress_out ? no * 6u * 4u : 0u},
        {cfs_out, cfs_out ? no * 4u : 0u},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_geodyn_cpu_okada_range(obs_xyz_in, faults_in, disp_out, grad_out,
                                   stress_out, cfs_out, params, 0u,
                                   params->n_obs, &tot, &aux, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_obs;
        info->aux_count = params->n_faults;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms_d(sc, ss, no);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 3: 2D Thin-Plate Lithospheric Flexure & Elastic-Plastic Compensation
// ===========================================================================

typedef struct flex_lap_ctx {
    const float *src;
    const float *d_arr;
    float d_const;
    float *dst;
    uint32_t nx, ny;
    float idx2, idy2;
    int clamped;
    int mul_d; // 1: dst = D * lap(src), 0: dst = lap(src) + kr * orig_p
    const float *orig_p;
    float kr;
    uint32_t parts;
} flex_lap_ctx;

static void flex_lap_worker(void *vctx, uint32_t pid)
{
    const flex_lap_ctx *c = (const flex_lap_ctx *)vctx;
    const uint32_t nx = c->nx, ny = c->ny;
    const uint32_t j0 = (uint32_t)(((uint64_t)ny * pid) / c->parts);
    const uint32_t j1 = (uint32_t)(((uint64_t)ny * (pid + 1u)) / c->parts);
    const float idx2 = c->idx2, idy2 = c->idy2;
    const float *src = c->src;
    float *dst = c->dst;
    const int clamped = c->clamped;
    const int mul_d = c->mul_d;
    const float *da = c->d_arr;
    const float dc = c->d_const;
    const float *op = c->orig_p;
    const float kr = c->kr;

    for (uint32_t j = j0; j < j1; j++) {
        uint32_t jm = j > 0u ? j - 1u : (clamped ? ny : ny - 1u);
        uint32_t jp = j + 1u < ny ? j + 1u : (clamped ? ny : 0u);
        const float *rc = src + (size_t)j * nx;
        const float *rb = jm < ny ? src + (size_t)jm * nx : NULL;
        const float *rt = jp < ny ? src + (size_t)jp * nx : NULL;
        float *out = dst + (size_t)j * nx;
        const float *dr = (mul_d && da != NULL) ? da + (size_t)j * nx : NULL;
        const float *opr = (!mul_d && op != NULL) ? op + (size_t)j * nx : NULL;

        for (uint32_t i = 0u; i < nx; i++) {
            float vc = rc[i];
            float vL = i > 0u ? rc[i - 1u] : (clamped ? 0.0f : rc[nx - 1u]);
            float vR = i + 1u < nx ? rc[i + 1u] : (clamped ? 0.0f : rc[0]);
            float vB = rb != NULL ? rb[i] : 0.0f;
            float vT = rt != NULL ? rt[i] : 0.0f;
            float lap = (vL - 2.0f * vc + vR) * idx2 +
                        (vB - 2.0f * vc + vT) * idy2;
            if (mul_d) {
                float dval = dr != NULL ? dr[i] : dc;
                out[i] = dval * lap;
            } else {
                out[i] = lap + kr * opr[i];
            }
        }
    }
}

static void flex_apply_A(const float *p, const float *d_arr, float d_const,
                         float *m_tmp, float *ap, uint32_t nx, uint32_t ny,
                         float idx2, float idy2, float kr, int clamped,
                         uint32_t threads)
{
    uint32_t parts = resolve_threads(threads, ny, 8u);
    flex_lap_ctx c1 = {p, d_arr, d_const, m_tmp, nx, ny, idx2, idy2, clamped,
                       1, NULL, 0.0f, parts};
    if (parts <= 1u) flex_lap_worker(&c1, 0u);
    else bm_sme_pool_run(flex_lap_worker, &c1, parts);

    flex_lap_ctx c2 = {m_tmp, NULL, 0.0f, ap, nx, ny, idx2, idy2, clamped,
                       0, p, kr, parts};
    if (parts <= 1u) flex_lap_worker(&c2, 0u);
    else bm_sme_pool_run(flex_lap_worker, &c2, parts);
}

static double dot_f32_neon(const float *a, const float *b, size_t n)
{
    double acc = 0.0;
    size_t i = 0u;
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
    for (; i + 4u <= n; i += 4u) {
        float32x4_t va = vld1q_f32(a + i);
        float32x4_t vb = vld1q_f32(b + i);
        s0 = vfmaq_f64(s0, vcvt_f64_f32(vget_low_f32(va)),
                       vcvt_f64_f32(vget_low_f32(vb)));
        s1 = vfmaq_f64(s1, vcvt_high_f64_f32(va), vcvt_high_f64_f32(vb));
    }
    float64x2_t s = vaddq_f64(s0, s1);
    acc = vgetq_lane_f64(s, 0) + vgetq_lane_f64(s, 1);
    for (; i < n; i++) acc += (double)a[i] * (double)b[i];
    return acc;
}

bm_status bm_cpu_geodyn_flexure_f32(const float *load_in, const float *d_in,
                                    float *w_out, float *moment_out,
                                    float *stress_out, float *flex_summary_out,
                                    const bm_geodyn_flexure_params *params,
                                    bm_geodyn_info *info)
{
    bm_status st = bm_geodyn_flexure_params_check(params);
    if (st != BM_OK) return st;
    if (load_in == NULL || w_out == NULL) return BM_ERR_ARG;

    const uint32_t nx = params->nx, ny = params->ny;
    const size_t n = (size_t)nx * ny;
    geo_ptr_range ins[2] = {
        {load_in, n * 4u},
        {d_in, d_in ? n * 4u : 0u},
    };
    geo_ptr_range outs[4] = {
        {w_out, n * 4u},
        {moment_out, moment_out ? n * 3u * 4u : 0u},
        {stress_out, stress_out ? n * 4u : 0u},
        {flex_summary_out, flex_summary_out ? BM_GEODYN_FLEX_SUM_STRIDE * 4u : 0u},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;

    if (!check_all_finite_neon(load_in, n) ||
        (d_in != NULL && !check_all_finite_neon(d_in, n))) {
        return BM_ERR_NONFINITE;
    }
    if (d_in != NULL) {
        for (size_t i = 0u; i < n; i++) {
            if (d_in[i] < 0.0f) return BM_ERR_RANGE;
        }
    }

    const float drho = params->delta_rho == 0.0f ? 2300.0f : params->delta_rho;
    const float g = params->gravity == 0.0f ? 9.81f : params->gravity;
    const float kr = drho * g;
    const float dx = params->dx, dy = params->dy;
    const float idx2 = (1.0f / dx) / dx, idy2 = (1.0f / dy) / dy;
    const float nu = params->poisson == 0.0f ? 0.25f : params->poisson;
    const float young = params->young_e == 0.0f ? 7.0e10f : params->young_e;
    const float tol = params->tol == 0.0f ? 1.0e-6f : params->tol;
    const uint32_t max_it = params->n_iters == 0u ? 128u : params->n_iters;
    const int spectral = (params->flags & BM_GEODYN_FLEX_FLAG_SPECTRAL) != 0u;
    const int clamped = (params->flags & BM_GEODYN_FLEX_FLAG_CLAMPED_BC) != 0u;
    const int fixed_it = (params->flags & BM_GEODYN_FLEX_FLAG_FIXED_ITERS) != 0u;

    uint32_t iters_used = 1u;
    double rel_res = 0.0;

    if (spectral) {
        const float d0 = d_in != NULL ? d_in[0] : params->d_const;
        int sr = -1, si = -1;
        float *re = (float *)geo_scratch_alloc(n * sizeof(float), &sr);
        float *im = (float *)geo_scratch_alloc(n * sizeof(float), &si);
        if (re == NULL || im == NULL) {
            geo_scratch_free(re, sr);
            geo_scratch_free(im, si);
            return BM_ERR_MEMORY;
        }
        memcpy(re, load_in, n * sizeof(float));
        memset(im, 0, n * sizeof(float));
        fft2d_c32_inplace(re, im, nx, ny, 0, params->threads);

        for (uint32_t ky = 0u; ky < ny; ky++) {
            float sy = sinf((GEO_PI_F * (float)ky) / (float)ny);
            float ly = 4.0f * idy2 * sy * sy;
            size_t row = (size_t)ky * nx;
            for (uint32_t kx = 0u; kx < nx; kx++) {
                float sx = sinf((GEO_PI_F * (float)kx) / (float)nx);
                float lx = 4.0f * idx2 * sx * sx;
                float lam = lx + ly;
                float denom = (d0 > 0.0f ? d0 * (lam * lam) : 0.0f) + kr;
                if (!isfinite(denom) || denom <= 0.0f) {
                    geo_scratch_free(re, sr);
                    geo_scratch_free(im, si);
                    return BM_ERR_NONFINITE;
                }
                re[row + kx] /= denom;
                im[row + kx] /= denom;
            }
        }
        fft2d_c32_inplace(re, im, nx, ny, 1, params->threads);
        memcpy(w_out, re, n * sizeof(float));
        geo_scratch_free(re, sr);
        geo_scratch_free(im, si);
        iters_used = 1u;
    } else {
        // Variable-rigidity matrix-free biharmonic PCG
        double q_norm2 = dot_f32_neon(load_in, load_in, n);
        if (q_norm2 == 0.0) {
            memset(w_out, 0, n * sizeof(float));
            iters_used = 0u;
        } else {
            int s0 = -1, s1 = -1, s2 = -1, s3 = -1, s4 = -1, s5 = -1;
            float *r = (float *)geo_scratch_alloc(n * sizeof(float), &s0);
            float *z = (float *)geo_scratch_alloc(n * sizeof(float), &s1);
            float *p = (float *)geo_scratch_alloc(n * sizeof(float), &s2);
            float *ap = (float *)geo_scratch_alloc(n * sizeof(float), &s3);
            float *mt = (float *)geo_scratch_alloc(n * sizeof(float), &s4);
            float *diag = (float *)geo_scratch_alloc(n * sizeof(float), &s5);
            if (!r || !z || !p || !ap || !mt || !diag) {
                geo_scratch_free(r, s0); geo_scratch_free(z, s1);
                geo_scratch_free(p, s2); geo_scratch_free(ap, s3);
                geo_scratch_free(mt, s4); geo_scratch_free(diag, s5);
                return BM_ERR_MEMORY;
            }
            const float c0 = -2.0f * (idx2 + idy2);
            const float c02 = c0 * c0, cx2 = idx2 * idx2, cy2 = idy2 * idy2;
            const float dc = params->d_const;
            for (uint32_t j = 0u; j < ny; j++) {
                uint32_t jm = j > 0u ? j - 1u : (clamped ? ny : ny - 1u);
                uint32_t jp = j + 1u < ny ? j + 1u : (clamped ? ny : 0u);
                for (uint32_t i = 0u; i < nx; i++) {
                    size_t idx = (size_t)j * nx + i;
                    float dC = d_in != NULL ? d_in[idx] : dc;
                    float dL = d_in != NULL ? (i > 0u ? d_in[idx - 1u] : (clamped ? 0.0f : d_in[(size_t)j * nx + nx - 1u])) : (i > 0u || !clamped ? dc : 0.0f);
                    float dR = d_in != NULL ? (i + 1u < nx ? d_in[idx + 1u] : (clamped ? 0.0f : d_in[(size_t)j * nx])) : (i + 1u < nx || !clamped ? dc : 0.0f);
                    float dB = d_in != NULL ? (jm < ny ? d_in[(size_t)jm * nx + i] : 0.0f) : (jm < ny ? dc : 0.0f);
                    float dT = d_in != NULL ? (jp < ny ? d_in[(size_t)jp * nx + i] : 0.0f) : (jp < ny ? dc : 0.0f);
                    float dval = dC * c02 + (dL + dR) * cx2 + (dB + dT) * cy2 + kr;
                    if (!isfinite(dval) || dval <= 0.0f) {
                        geo_scratch_free(r, s0); geo_scratch_free(z, s1);
                        geo_scratch_free(p, s2); geo_scratch_free(ap, s3);
                        geo_scratch_free(mt, s4); geo_scratch_free(diag, s5);
                        return BM_ERR_NONFINITE;
                    }
                    diag[idx] = dval;
                }
            }
            memset(w_out, 0, n * sizeof(float));
            memcpy(r, load_in, n * sizeof(float));
            double rz = 0.0;
            for (size_t i = 0u; i < n; i++) {
                z[i] = r[i] / diag[i];
                p[i] = z[i];
                rz += (double)r[i] * (double)z[i];
            }
            const double target2 = (double)tol * (double)tol * q_norm2;
            iters_used = 0u;
            for (uint32_t it = 0u; it < max_it; it++) {
                iters_used = it + 1u;
                flex_apply_A(p, d_in, dc, mt, ap, nx, ny, idx2, idy2, kr,
                             clamped, params->threads);
                double pap = dot_f32_neon(p, ap, n);
                if (!isfinite(pap) || !isfinite(rz)) {
                    geo_scratch_free(r, s0); geo_scratch_free(z, s1);
                    geo_scratch_free(p, s2); geo_scratch_free(ap, s3);
                    geo_scratch_free(mt, s4); geo_scratch_free(diag, s5);
                    return BM_ERR_NONFINITE;
                }
                if (pap <= 0.0) break;
                float alpha = (float)(rz / pap);
                if (!isfinite(alpha)) break;
                double rz_new = 0.0, rr = 0.0;
                for (size_t i = 0u; i < n; i++) {
                    w_out[i] += alpha * p[i];
                    float ri = r[i] - alpha * ap[i];
                    r[i] = ri;
                    float zi = ri / diag[i];
                    z[i] = zi;
                    rz_new += (double)ri * (double)zi;
                    rr += (double)ri * (double)ri;
                }
                rel_res = sqrt(rr / (q_norm2 + 1.0e-30));
                if (!fixed_it && rr <= target2) break;
                if (rz <= 0.0) break;
                float beta = (float)(rz_new / rz);
                if (!isfinite(beta)) break;
                float32x4_t vb = vdupq_n_f32(beta);
                size_t i = 0u;
                for (; i + 4u <= n; i += 4u) {
                    vst1q_f32(p + i, vfmaq_f32(vld1q_f32(z + i), vb, vld1q_f32(p + i)));
                }
                for (; i < n; i++) p[i] = z[i] + beta * p[i];
                rz = rz_new;
            }
            geo_scratch_free(r, s0); geo_scratch_free(z, s1);
            geo_scratch_free(p, s2); geo_scratch_free(ap, s3);
            geo_scratch_free(mt, s4); geo_scratch_free(diag, s5);
        }
    }

    if (!check_all_finite_neon(w_out, n)) return BM_ERR_NONFINITE;

    // Optional bending moments & surface fiber stress
    double stress_max = 0.0;
    if (moment_out != NULL || stress_out != NULL || flex_summary_out != NULL) {
        const float i4dxy = 0.25f / (dx * dy);
        const float te_fac = (12.0f * (1.0f - nu * nu)) / young;
        const float ystr = params->yield_stress;
        const float dc = params->d_const;
        for (uint32_t j = 0u; j < ny; j++) {
            uint32_t jm = j > 0u ? j - 1u : (clamped ? ny : ny - 1u);
            uint32_t jp = j + 1u < ny ? j + 1u : (clamped ? ny : 0u);
            for (uint32_t i = 0u; i < nx; i++) {
                uint32_t im = i > 0u ? i - 1u : (clamped ? nx : nx - 1u);
                uint32_t ip = i + 1u < nx ? i + 1u : (clamped ? nx : 0u);
                size_t idx = (size_t)j * nx + i;
                float wc = w_out[idx];
                float wL = im < nx ? w_out[(size_t)j * nx + im] : 0.0f;
                float wR = ip < nx ? w_out[(size_t)j * nx + ip] : 0.0f;
                float wB = jm < ny ? w_out[(size_t)jm * nx + i] : 0.0f;
                float wT = jp < ny ? w_out[(size_t)jp * nx + i] : 0.0f;
                float wBL = (jm < ny && im < nx) ? w_out[(size_t)jm * nx + im] : 0.0f;
                float wBR = (jm < ny && ip < nx) ? w_out[(size_t)jm * nx + ip] : 0.0f;
                float wTL = (jp < ny && im < nx) ? w_out[(size_t)jp * nx + im] : 0.0f;
                float wTR = (jp < ny && ip < nx) ? w_out[(size_t)jp * nx + ip] : 0.0f;
                float wxx = (wL - 2.0f * wc + wR) * idx2;
                float wyy = (wB - 2.0f * wc + wT) * idy2;
                float wxy = (wTR - wTL - wBR + wBL) * i4dxy;
                float dval = d_in != NULL ? d_in[idx] : dc;
                float mxx = -dval * (wxx + nu * wyy);
                float myy = -dval * (wyy + nu * wxx);
                float mxy = -dval * (1.0f - nu) * wxy;
                if (moment_out != NULL) {
                    moment_out[idx * 3u + 0u] = mxx;
                    moment_out[idx * 3u + 1u] = myy;
                    moment_out[idx * 3u + 2u] = mxy;
                }
                float sig = 0.0f;
                if (dval > 0.0f) {
                    float te = cbrtf(te_fac) * cbrtf(dval);
                    float mscale = fmaxf(fmaxf(fabsf(mxx), fabsf(myy)), fabsf(mxy));
                    if (te > 0.0f && mscale > 0.0f) {
                        float ax = mxx / mscale, ay = myy / mscale, axy = mxy / mscale;
                        float eqm = mscale * sqrtf(fmaxf(ax * ax - ax * ay + ay * ay + 3.0f * axy * axy, 0.0f));
                        sig = (6.0f * eqm) / (te * te);
                    }
                }
                if (!isfinite(mxx) || !isfinite(myy) || !isfinite(mxy) || !isfinite(sig)) {
                    return BM_ERR_NONFINITE;
                }
                if (ystr > 0.0f && sig > ystr) sig = ystr;
                if (stress_out != NULL) stress_out[idx] = sig;
                if ((double)sig > stress_max) stress_max = (double)sig;
            }
        }
    }

    if (flex_summary_out != NULL || info != NULL) {
        double wmin = (double)w_out[0], wmax = (double)w_out[0];
        double lsum = 0.0, bsum = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        const double area = (double)dx * (double)dy;
        for (size_t i = 0u; i < n; i++) {
            double wv = (double)w_out[i];
            if (wv < wmin) wmin = wv;
            if (wv > wmax) wmax = wv;
            lsum += (double)load_in[i] * area;
            bsum += (double)kr * wv * area;
            ssq_add_d(&sc, &ss, wv);
            if (fabs(wv) > pk) pk = fabs(wv);
        }
        double rel_buoy = fabs(bsum - lsum) / (fabs(lsum) + 1.0e-12);
        if (flex_summary_out != NULL) {
            flex_summary_out[0] = (float)wmax;
            flex_summary_out[1] = (float)wmin;
            flex_summary_out[2] = (float)lsum;
            flex_summary_out[3] = (float)bsum;
            flex_summary_out[4] = (float)rel_buoy;
            flex_summary_out[5] = (float)stress_max;
            flex_summary_out[6] = (float)rel_res;
            flex_summary_out[7] = (float)iters_used;
            if (!check_all_finite_neon(flex_summary_out,
                                       BM_GEODYN_FLEX_SUM_STRIDE)) {
                return BM_ERR_NONFINITE;
            }
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->cpu_items = (uint32_t)n;
            info->iters_used = iters_used;
            info->total_value = bsum;
            info->aux_value = rel_buoy;
            info->output_rms = ssq_rms_d(sc, ss, n);
            info->output_peak = pk;
        }
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 4: 2D Subduction-Zone Corner-Flow & Implicit Upwind-ADI Thermal Engine
// ===========================================================================

static void subduction_eval_batchelor_vel(float *vx, float *vz, uint32_t nx,
                                          uint32_t ny, float dx, float dz,
                                          float dip_rad, float v_slab,
                                          float h_op)
{
    const float sd = sinf(dip_rad), cd = cosf(dip_rad);
    const float td = sd / cd;
    const float x0 = h_op / td;
    const float denom = dip_rad * dip_rad - sd * sd;
    const float C = (dip_rad * cd - sd) / denom;
    const float D = (-dip_rad * sd) / denom;
    const float vs_x = v_slab * cd, vs_z = v_slab * sd;

    for (uint32_t j = 0u; j < ny; j++) {
        float z = (float)j * dz;
        float x_slab = z / td;
        for (uint32_t i = 0u; i < nx; i++) {
            float x = (float)i * dx;
            size_t idx = (size_t)j * nx + i;
            if (x <= x_slab + 1.0e-6f * dx) {
                // Inside subducting slab
                vx[idx] = vs_x;
                vz[idx] = vs_z;
            } else if (z < h_op) {
                // Rigid overriding plate
                vx[idx] = 0.0f;
                vz[idx] = 0.0f;
            } else {
                // Mantle wedge: exact Batchelor (1967) corner flow
                float rx = x - x0, rz = z - h_op;
                float phi = atan2f(rz, rx);
                if (phi < 0.0f) phi = 0.0f;
                if (phi > dip_rad) phi = dip_rad;
                float sp = sinf(phi), cp = cosf(phi);
                float ur = v_slab * (C * (sp + phi * cp) - D * phi * sp);
                float up = -v_slab * (C * phi * sp + D * (phi * cp - sp));
                vx[idx] = ur * cp - up * sp;
                vz[idx] = ur * sp + up * cp;
            }
        }
    }
}

typedef struct sub_sweep_ctx {
    const float *t_src;
    float *t_dst;
    const float *vel;
    const float *h_tot;
    uint32_t nx, ny;
    float r_diff;
    float dt_dh;
    float half_dt_rcp;
    uint32_t bc_lo, bc_hi;
    uint32_t parts;
} sub_sweep_ctx;

static void sub_xsweep_worker(void *vctx, uint32_t pid)
{
    const sub_sweep_ctx *c = (const sub_sweep_ctx *)vctx;
    const uint32_t nx = c->nx, ny = c->ny;
    const uint32_t j0 = (uint32_t)(((uint64_t)ny * pid) / c->parts);
    const uint32_t j1 = (uint32_t)(((uint64_t)ny * (pid + 1u)) / c->parts);
    const float rx = c->r_diff, dtdx = c->dt_dh, hsrc = c->half_dt_rcp;
    const uint32_t bL = c->bc_lo, bR = c->bc_hi;
    float cp[2048], dp[2048];

    for (uint32_t j = j0; j < j1; j++) {
        size_t row = (size_t)j * nx;
        const float *ts = c->t_src + row;
        const float *vx = c->vel + row;
        const float *ht = c->h_tot + row;
        float *td = c->t_dst + row;

        // Forward Thomas sweep along x (strictly diagonally dominant M-matrix)
        float prev_c = 0.0f, prev_d = 0.0f;
        for (uint32_t i = 0u; i < nx; i++) {
            float sub = 0.0f, diag = 1.0f, sup = 0.0f;
            float rhs = ts[i];
            if (i == 0u) {
                if (bL == BM_GEODYN_SUB_BC_DIRICHLET) {
                    diag = 1.0f;
                } else {
                    float u = vx[0];
                    float um = u < 0.0f ? (-u) * dtdx : 0.0f;
                    diag = 1.0f + rx + um;
                    sup = -(rx + um);
                    rhs += hsrc * ht[0];
                }
            } else if (i + 1u == nx) {
                if (bR == BM_GEODYN_SUB_BC_DIRICHLET) {
                    diag = 1.0f;
                } else {
                    float u = vx[i];
                    float up = u > 0.0f ? u * dtdx : 0.0f;
                    sub = -(rx + up);
                    diag = 1.0f + rx + up;
                    rhs += hsrc * ht[i];
                }
            } else {
                float u = vx[i];
                float up = u > 0.0f ? u * dtdx : 0.0f;
                float um = u < 0.0f ? (-u) * dtdx : 0.0f;
                sub = -(rx + up);
                diag = 1.0f + 2.0f * rx + up + um;
                sup = -(rx + um);
                rhs += hsrc * ht[i];
            }
            float den = diag - sub * prev_c;
            prev_c = sup / den;
            prev_d = (rhs - sub * prev_d) / den;
            cp[i] = prev_c;
            dp[i] = prev_d;
        }
        td[nx - 1u] = dp[nx - 1u];
        for (int i = (int)nx - 2; i >= 0; i--) {
            td[i] = dp[i] - cp[i] * td[i + 1];
        }
    }
}

static void sub_zsweep_worker(void *vctx, uint32_t pid)
{
    const sub_sweep_ctx *c = (const sub_sweep_ctx *)vctx;
    const uint32_t nx = c->nx, ny = c->ny;
    const uint32_t i0 = (uint32_t)(((uint64_t)nx * pid) / c->parts);
    const uint32_t i1 = (uint32_t)(((uint64_t)nx * (pid + 1u)) / c->parts);
    const float rz = c->r_diff, dtdz = c->dt_dh, hsrc = c->half_dt_rcp;
    const uint32_t bT = c->bc_lo, bB = c->bc_hi;
    float cp[2048], dp[2048];

    for (uint32_t i = i0; i < i1; i++) {
        float prev_c = 0.0f, prev_d = 0.0f;
        for (uint32_t j = 0u; j < ny; j++) {
            size_t idx = (size_t)j * nx + i;
            float sub = 0.0f, diag = 1.0f, sup = 0.0f;
            float rhs = c->t_src[idx];
            if (j == 0u) {
                if (bT == BM_GEODYN_SUB_BC_DIRICHLET) {
                    diag = 1.0f;
                } else {
                    float w = c->vel[idx];
                    float wm = w < 0.0f ? (-w) * dtdz : 0.0f;
                    diag = 1.0f + rz + wm;
                    sup = -(rz + wm);
                    rhs += hsrc * c->h_tot[idx];
                }
            } else if (j + 1u == ny) {
                if (bB == BM_GEODYN_SUB_BC_DIRICHLET) {
                    diag = 1.0f;
                } else {
                    float w = c->vel[idx];
                    float wp = w > 0.0f ? w * dtdz : 0.0f;
                    sub = -(rz + wp);
                    diag = 1.0f + rz + wp;
                    rhs += hsrc * c->h_tot[idx];
                }
            } else {
                float w = c->vel[idx];
                float wp = w > 0.0f ? w * dtdz : 0.0f;
                float wm = w < 0.0f ? (-w) * dtdz : 0.0f;
                sub = -(rz + wp);
                diag = 1.0f + 2.0f * rz + wp + wm;
                sup = -(rz + wm);
                rhs += hsrc * c->h_tot[idx];
            }
            float den = diag - sub * prev_c;
            prev_c = sup / den;
            prev_d = (rhs - sub * prev_d) / den;
            cp[j] = prev_c;
            dp[j] = prev_d;
        }
        c->t_dst[(size_t)(ny - 1u) * nx + i] = dp[ny - 1u];
        for (int j = (int)ny - 2; j >= 0; j--) {
            c->t_dst[(size_t)j * nx + i] =
                dp[j] - cp[j] * c->t_dst[(size_t)(j + 1) * nx + i];
        }
    }
}

bm_status bm_cpu_geodyn_subduction_f32(const float *temp_in,
                                       const float *h_rad_in,
                                       const float *vx_in, const float *vz_in,
                                       float *temp_out, float *vx_out,
                                       float *vz_out, float *heat_flux_out,
                                       float *slab_geotherm_out,
                                       float *sub_summary_out,
                                       const bm_geodyn_subduction_params *params,
                                       bm_geodyn_info *info)
{
    bm_status st = bm_geodyn_subduction_params_check(params);
    if (st != BM_OK) return st;
    if (temp_in == NULL || temp_out == NULL) return BM_ERR_ARG;
    const int custom_vel = (params->flags & BM_GEODYN_SUB_FLAG_CUSTOM_VEL) != 0u;
    const int zero_vel = (params->flags & BM_GEODYN_SUB_FLAG_ZERO_VEL) != 0u;
    if (custom_vel && (vx_in == NULL || vz_in == NULL)) return BM_ERR_ARG;

    const uint32_t nx = params->nx, ny = params->ny;
    const size_t n = (size_t)nx * ny;
    geo_ptr_range ins[4] = {
        {temp_in, n * 4u},
        {h_rad_in, h_rad_in ? n * 4u : 0u},
        {vx_in, custom_vel ? n * 4u : 0u},
        {vz_in, custom_vel ? n * 4u : 0u},
    };
    geo_ptr_range outs[6] = {
        {temp_out, n * 4u},
        {vx_out, vx_out ? n * 4u : 0u},
        {vz_out, vz_out ? n * 4u : 0u},
        {heat_flux_out, heat_flux_out ? (size_t)nx * 4u : 0u},
        {slab_geotherm_out, slab_geotherm_out ? (size_t)ny * 4u : 0u},
        {sub_summary_out, sub_summary_out ? BM_GEODYN_SUB_SUM_STRIDE * 4u : 0u},
    };
    if (check_cpu_overlaps(outs, 6u, ins, 4u)) return BM_ERR_ARG;

    if (!check_all_finite_neon(temp_in, n) ||
        (h_rad_in != NULL && !check_all_finite_neon(h_rad_in, n)) ||
        (custom_vel && (!check_all_finite_neon(vx_in, n) ||
                        !check_all_finite_neon(vz_in, n)))) {
        return BM_ERR_NONFINITE;
    }

    int svx = -1, svz = -1, sht = -1, stmp = -1;
    float *vx = vx_out ? vx_out : (float *)geo_scratch_alloc(n * sizeof(float), &svx);
    float *vz = vz_out ? vz_out : (float *)geo_scratch_alloc(n * sizeof(float), &svz);
    float *ht = (float *)geo_scratch_alloc(n * sizeof(float), &sht);
    float *ttmp = (float *)geo_scratch_alloc(n * sizeof(float), &stmp);
    if (!vx || !vz || !ht || !ttmp) {
        if (!vx_out) geo_scratch_free(vx, svx);
        if (!vz_out) geo_scratch_free(vz, svz);
        geo_scratch_free(ht, sht);
        geo_scratch_free(ttmp, stmp);
        return BM_ERR_MEMORY;
    }

    const float dx = params->dx, dz = params->dz, dt = params->dt;
    const float dip = params->dip_rad == 0.0f ? (0.25f * GEO_PI_F) : params->dip_rad;
    if (zero_vel) {
        memset(vx, 0, n * sizeof(float));
        memset(vz, 0, n * sizeof(float));
    } else if (custom_vel) {
        memcpy(vx, vx_in, n * sizeof(float));
        memcpy(vz, vz_in, n * sizeof(float));
    } else {
        subduction_eval_batchelor_vel(vx, vz, nx, ny, dx, dz, dip,
                                      params->v_slab, params->h_override);
    }

    // Build total volumetric heat production H_tot = H_rad_uniform + H_rad_in + H_shear
    const float sd = sinf(dip), cd = cosf(dip);
    const float sw = params->shear_width == 0.0f ? (2.0f * dz) : params->shear_width;
    const float sh_amp =
        (params->shear_tau > 0.0f && params->v_slab > 0.0f)
            ? (params->shear_tau * params->v_slab) / (sqrtf(GEO_TWO_PI_F) * sw)
            : 0.0f;
    const float inv_2sw2 = 0.5f / (sw * sw);
    double energy_src = 0.0;
    const float rho = params->rho == 0.0f ? 3300.0f : params->rho;
    const float cp = params->cp == 0.0f ? 1250.0f : params->cp;
    const float kcond = params->k_cond == 0.0f ? 3.0f : params->k_cond;
    const float rcp = rho * cp;
    const double cell_area = (double)dx * (double)dz;

    for (uint32_t j = 0u; j < ny; j++) {
        float z = (float)j * dz;
        for (uint32_t i = 0u; i < nx; i++) {
            size_t idx = (size_t)j * nx + i;
            float h = params->h_rad_uniform + (h_rad_in ? h_rad_in[idx] : 0.0f);
            if (sh_amp > 0.0f && z >= params->h_override) {
                float x = (float)i * dx;
                float d_slab = x * sd - z * cd;
                float e = -(d_slab * d_slab) * inv_2sw2;
                if (e > -80.0f) h += sh_amp * expf(e);
            }
            if (!isfinite(h)) {
                if (!vx_out) geo_scratch_free(vx, svx);
                if (!vz_out) geo_scratch_free(vz, svz);
                geo_scratch_free(ht, sht);
                geo_scratch_free(ttmp, stmp);
                return BM_ERR_NONFINITE;
            }
            ht[idx] = h;
            energy_src += (double)h * (double)dt * (double)params->n_steps * cell_area;
        }
    }

    memcpy(temp_out, temp_in, n * sizeof(float));
    const float kappa = kcond / rcp;
    const float rx = (kappa * dt) / (dx * dx);
    const float rz = (kappa * dt) / (dz * dz);
    const float dtdx = dt / dx, dtdz = dt / dz;
    const float half_dt_rcp = 0.5f * (dt / rcp);
    const uint32_t px = resolve_threads(params->threads, ny, 4u);
    const uint32_t pz = resolve_threads(params->threads, nx, 4u);

    for (uint32_t step = 0u; step < params->n_steps; step++) {
        sub_sweep_ctx xc = {temp_out, ttmp, vx, ht, nx, ny, rx, dtdx,
                            half_dt_rcp, params->bc_type[0], params->bc_type[1], px};
        if (px <= 1u) sub_xsweep_worker(&xc, 0u);
        else bm_sme_pool_run(sub_xsweep_worker, &xc, px);

        sub_sweep_ctx zc = {ttmp, temp_out, vz, ht, nx, ny, rz, dtdz,
                            half_dt_rcp, params->bc_type[2], params->bc_type[3], pz};
        if (pz <= 1u) sub_zsweep_worker(&zc, 0u);
        else bm_sme_pool_run(sub_zsweep_worker, &zc, pz);
    }

    if (!vx_out) geo_scratch_free(vx, svx);
    if (!vz_out) geo_scratch_free(vz, svz);
    geo_scratch_free(ht, sht);
    geo_scratch_free(ttmp, stmp);

    if (!check_all_finite_neon(temp_out, n)) return BM_ERR_NONFINITE;

    double q_sum = 0.0, q_max = 0.0;
    if (heat_flux_out != NULL || sub_summary_out != NULL) {
        for (uint32_t i = 0u; i < nx; i++) {
            float q = kcond * (temp_out[nx + i] - temp_out[i]) / dz;
            if (!isfinite(q)) return BM_ERR_NONFINITE;
            if (heat_flux_out != NULL) heat_flux_out[i] = q;
            q_sum += (double)q;
            if (fabs((double)q) > q_max) q_max = fabs((double)q);
        }
    }
    if (slab_geotherm_out != NULL) {
        const float td = sd / cd;
        for (uint32_t j = 0u; j < ny; j++) {
            float xs = ((float)j * dz) / td;
            float fi = xs / dx;
            if (fi < 0.0f) fi = 0.0f;
            if (fi > (float)(nx - 1u)) fi = (float)(nx - 1u);
            uint32_t i0 = (uint32_t)fi;
            uint32_t i1 = i0 + 1u < nx ? i0 + 1u : nx - 1u;
            float frac = fi - (float)i0;
            float gv = (1.0f - frac) * temp_out[(size_t)j * nx + i0] +
                       frac * temp_out[(size_t)j * nx + i1];
            if (!isfinite(gv)) return BM_ERR_NONFINITE;
            slab_geotherm_out[j] = gv;
        }
    }

    if (sub_summary_out != NULL || info != NULL) {
        double tsum = 0.0, tmin = (double)temp_out[0], tmax = (double)temp_out[0];
        double e_init = 0.0, e_fin = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (size_t i = 0u; i < n; i++) {
            double ti = (double)temp_in[i], tf = (double)temp_out[i];
            tsum += tf;
            if (tf < tmin) tmin = tf;
            if (tf > tmax) tmax = tf;
            e_init += (double)rcp * ti * cell_area;
            e_fin += (double)rcp * tf * cell_area;
            ssq_add_d(&sc, &ss, tf);
            if (fabs(tf) > pk) pk = fabs(tf);
        }
        if (sub_summary_out != NULL) {
            sub_summary_out[0] = (float)(tsum / (double)n);
            sub_summary_out[1] = (float)tmax;
            sub_summary_out[2] = (float)tmin;
            sub_summary_out[3] = (float)(q_sum / (double)nx);
            sub_summary_out[4] = (float)q_max;
            sub_summary_out[5] = (float)e_init;
            sub_summary_out[6] = (float)e_fin;
            sub_summary_out[7] = (float)energy_src;
            if (!check_all_finite_neon(sub_summary_out,
                                       BM_GEODYN_SUB_SUM_STRIDE)) {
                return BM_ERR_NONFINITE;
            }
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->cpu_items = (uint32_t)n;
            info->iters_used = params->n_steps;
            info->total_value = e_fin;
            info->aux_value = q_sum / (double)nx;
            info->output_rms = ssq_rms_d(sc, ss, n);
            info->output_peak = pk;
        }
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 5: Batched Maxwell/Burgers Viscoelastic Relaxation & Rate-and-State
// ===========================================================================

static inline float rs_theta_step(float theta0, float V, float Dc, float h,
                                  int slip_law, float *dln_th_dz_out)
{
    float x = (V * h) / Dc;
    if (!slip_law) {
        // Dieterich aging law: d(theta)/dt = 1 - V*theta/Dc
        // Exact at constant V: theta(h) = theta0*e^{-x} + h*phi1(-x)
        float ex = x > 80.0f ? 0.0f : expf(-x);
        float p1 = phi1_neg_f32(x);
        float th = theta0 * ex + h * p1;
        if (dln_th_dz_out != NULL) {
            // d(th)/dx = -theta0*e^{-x} + h*(x*e^{-x} - (1-e^{-x}))/x^2
            // Compute d(th)/dz = x * d(th)/dx cleanly without 1/x^2 cancellation
            float dp1_dx;
            if (x < 1.0e-3f) {
                dp1_dx = -0.5f + x * ((1.0f / 3.0f) - 0.125f * x);
            } else {
                dp1_dx = (ex - p1) / x;
            }
            float dth_dz = x * (-theta0 * ex + h * dp1_dx);
            *dln_th_dz_out = th > 0.0f ? (dth_dz / th) : 0.0f;
        }
        return th;
    } else {
        // Ruina slip law: d(theta)/dt = -(V*theta/Dc)*ln(V*theta/Dc)
        // Let y = ln(V*theta/Dc): y(h) = y0 * e^{-x} (overflow-free log sum)
        float y0 = fmaxf(logf(V) + logf(fmaxf(theta0, FLT_MIN)) - logf(Dc),
                         -69.07755279f);
        float ex = x > 80.0f ? 0.0f : expf(-x);
        float y1 = y0 * ex;
        float y1c = y1 < -60.0f ? -60.0f : (y1 > 60.0f ? 60.0f : y1);
        float th = (Dc / V) * expf(y1c);
        if (dln_th_dz_out != NULL) {
            // ln(th) = ln(Dc) - ln(V) + y0*e^{-x}
            // d(ln th)/dz = -1 + e^{-x}*(1 - x*y0)
            *dln_th_dz_out = -1.0f + ex * (1.0f - x * y0);
        }
        return th;
    }
}

static inline float rs_solve_stage(float z_init, float theta_prev, float tau_rhs,
                                   float sigma_n, float mu0, float a, float b,
                                   float Dc, float V0, float k_spr,
                                   float eta_rad, float h, int slip_law,
                                   uint32_t max_newton, float *theta_out,
                                   float *mu_out)
{
    float z = z_init;
    const float damp = eta_rad + k_spr * h;
    const float log_v0_dc = rs_log_ratio_f32(V0, Dc);
    float th = theta_prev;
    float mu = mu0;
    for (uint32_t it = 0u; it < max_newton; it++) {
        if (!isfinite(z)) return z;
        float zc = z < -50.0f ? -50.0f : (z > 35.0f ? 35.0f : z);
        float V = V0 * expf(zc);
        float dln_th_dz = 0.0f;
        th = rs_theta_step(theta_prev, V, Dc, h, slip_law, &dln_th_dz);
        float lth = fmaxf(log_v0_dc + logf(fmaxf(th, FLT_MIN)), -69.07755279f);
        mu = mu0 + a * zc + b * lth;
        float F = sigma_n * mu + damp * V - tau_rhs;
        float dF = sigma_n * (a + b * dln_th_dz) + damp * V;
        float floor_dF = 0.25f * sigma_n * a + 1.0e-12f;
        if (dF < floor_dF) dF = floor_dF;
        float dz = -F / dF;
        if (!isfinite(dz)) return dz;
        if (dz > 4.0f) dz = 4.0f;
        if (dz < -4.0f) dz = -4.0f;
        z = zc + dz;
        if (fabsf(dz) < 1.0e-6f) break;
    }
    if (!isfinite(z)) return z;
    float zc = z < -50.0f ? -50.0f : (z > 35.0f ? 35.0f : z);
    float V = V0 * expf(zc);
    th = rs_theta_step(theta_prev, V, Dc, h, slip_law, NULL);
    mu = mu0 + a * zc +
         b * fmaxf(log_v0_dc + logf(fmaxf(th, FLT_MIN)), -69.07755279f);
    *theta_out = th;
    *mu_out = mu;
    return zc;
}

typedef struct visco_range_ctx {
    const float *patch_cfg;
    const float *strain_rate;
    float *stress_out;
    float *mu_out;
    float *vel_out;
    float *state_out;
    uint32_t n_steps;
    float dt;
    float rad_damping;
    uint32_t max_newton;
    uint32_t flags;
    uint32_t b0, b1;
    uint32_t parts;
    _Atomic uint32_t status_flags;
    double tot_part[BM_GEODYN_MAX_THREADS];
    double aux_part[BM_GEODYN_MAX_THREADS];
    double sc_part[BM_GEODYN_MAX_THREADS];
    double ss_part[BM_GEODYN_MAX_THREADS];
    double pk_part[BM_GEODYN_MAX_THREADS];
} visco_range_ctx;

static void visco_range_worker(void *vctx, uint32_t pid)
{
    visco_range_ctx *c = (visco_range_ctx *)vctx;
    const uint32_t nb = c->b1 - c->b0;
    const uint32_t s0 = c->b0 + (uint32_t)(((uint64_t)nb * pid) / c->parts);
    const uint32_t s1 = c->b0 + (uint32_t)(((uint64_t)nb * (pid + 1u)) / c->parts);
    const uint32_t nt = c->n_steps;
    const float dt = c->dt;
    const float eta_rad = c->rad_damping;
    const uint32_t max_nwt = c->max_newton;
    const int slip_law = (c->flags & BM_GEODYN_VISCO_FLAG_SLIP_LAW) != 0u;
    const int creep = (c->flags & BM_GEODYN_VISCO_FLAG_CREEP) != 0u;
    const int elastic_fl = (c->flags & BM_GEODYN_VISCO_FLAG_ELASTIC) != 0u;
    const float gamma = 0.29289321881345248f; // 1 - 1/sqrt(2) SDIRK2
    uint32_t fl = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    // Fast 4-wide NEON path for pure Maxwell / Burgers batches with prescribed slip rate (k_spr == 0)
    // and scalar exact path for general / coupled spring-slider patches.
    for (uint32_t b = s0; b < s1; ) {
        // Check if next 4 patches are valid and eligible for 4-wide NEON Maxwell+Burgers fast path
        if (b + 4u <= s1 && !creep && !slip_law && c->strain_rate == NULL &&
            c->vel_out == NULL) {
            int can_neon = 1;
            float sig1_4[4], sig2_4[4], e1_4[4], e2_4[4], c1_4[4], c2_4[4];
            float ed4[4], mu04[4], a4[4], b4[4], dc4[4], v04[4], vi4[4], th4[4];
            for (int k = 0; k < 4; k++) {
                const float *cfg = c->patch_cfg + (size_t)(b + (uint32_t)k) * BM_GEODYN_VISCO_CFG_STRIDE;
                int nf_bad = 0;
                for (int q = 0; q < 16; q++) if (!isfinite(cfg[q])) nf_bad = 1;
                const int is_el_k = elastic_fl || cfg[1] >= 1.0e30f;
                if (nf_bad || cfg[0] <= 0.0f || (!is_el_k && cfg[1] <= 0.0f) ||
                    cfg[2] < 0.0f || cfg[3] < 0.0f ||
                    (cfg[2] > 0.0f && !is_el_k && cfg[3] <= 0.0f) ||
                    cfg[6] <= 0.0f || cfg[7] < 0.0f ||
                    cfg[8] <= 0.0f || cfg[9] < 0.0f || cfg[10] <= 0.0f ||
                    cfg[11] <= 0.0f || cfg[12] <= 0.0f || cfg[13] <= 0.0f ||
                    cfg[14] != 0.0f || cfg[15] < 0.0f) {
                    can_neon = 0;
                    break;
                }
                const float Gm = cfg[0], etam = cfg[1], Gk = cfg[2], etak = cfg[3];
                const float sig0 = cfg[4], ed = cfg[5];
                ed4[k] = ed;
                mu04[k] = cfg[7]; a4[k] = cfg[8]; b4[k] = cfg[9];
                dc4[k] = cfg[10]; v04[k] = cfg[11]; vi4[k] = cfg[12]; th4[k] = cfg[13];
                if (is_el_k) {
                    sig1_4[k] = sig0; sig2_4[k] = 0.0f;
                    e1_4[k] = 1.0f; e2_4[k] = 0.0f;
                    c1_4[k] = Gm * dt * ed; c2_4[k] = 0.0f;
                } else if (!(Gk > 0.0f && etak > 0.0f)) {
                    float xm = (Gm / etam) * dt;
                    sig1_4[k] = sig0; sig2_4[k] = 0.0f;
                    e1_4[k] = xm > 80.0f ? 0.0f : expf(-xm);
                    e2_4[k] = 0.0f;
                    c1_4[k] = dt * Gm * phi1_neg_f32(xm) * ed;
                    c2_4[k] = 0.0f;
                    if (!isfinite(xm) || !isfinite(c1_4[k])) { can_neon = 0; break; }
                } else {
                    float lam1 = 0.0f, lam2 = 0.0f, g1 = 0.0f, g2 = 0.0f;
                    if (!burgers_prony_safe_f32(Gm, etam, Gk, etak, &lam1, &lam2,
                                                &g1, &g2)) {
                        can_neon = 0;
                        break;
                    }
                    float w1 = g1 / Gm;
                    sig1_4[k] = sig0 * w1;
                    sig2_4[k] = sig0 - sig1_4[k];
                    float x1 = lam1 * dt, x2 = lam2 * dt;
                    e1_4[k] = x1 > 80.0f ? 0.0f : expf(-x1);
                    e2_4[k] = x2 > 80.0f ? 0.0f : expf(-x2);
                    c1_4[k] = dt * g1 * phi1_neg_f32(x1) * ed;
                    c2_4[k] = dt * g2 * phi1_neg_f32(x2) * ed;
                    if (!isfinite(x1) || !isfinite(x2) || !isfinite(c1_4[k]) ||
                        !isfinite(c2_4[k])) {
                        can_neon = 0;
                        break;
                    }
                }
                if (vi4[k] / v04[k] > 1.0e30f || vi4[k] / v04[k] < 1.0e-30f ||
                    v04[k] / dc4[k] > 1.0e30f || v04[k] / dc4[k] < 1.0e-30f) {
                    can_neon = 0;
                    break;
                }
            }
            if (can_neon) {
                float32x4_t vs1 = vld1q_f32(sig1_4);
                float32x4_t vs2 = vld1q_f32(sig2_4);
                float32x4_t ve1 = vld1q_f32(e1_4);
                float32x4_t ve2 = vld1q_f32(e2_4);
                float32x4_t vc1 = vld1q_f32(c1_4);
                float32x4_t vc2 = vld1q_f32(c2_4);
                float32x4_t vmu0 = vld1q_f32(mu04);
                float32x4_t va = vld1q_f32(a4);
                float32x4_t vb = vld1q_f32(b4);
                float32x4_t vdc = vld1q_f32(dc4);
                float32x4_t vv0 = vld1q_f32(v04);
                float32x4_t vvi = vld1q_f32(vi4);
                float32x4_t vth = vld1q_f32(th4);
                float32x4_t vdt = vdupq_n_f32(dt);

                float32x4_t xt = vdivq_f32(vmulq_f32(vvi, vdt), vdc);
                float32x4_t et_dec = neon_expf4_clamped(vnegq_f32(xt));
                float32x4_t th_add = vmulq_f32(vdt, neon_phi1_neg_f4(xt));
                float32x4_t base_mu = vfmaq_f32(vmu0, va, neon_logf4_pos(vdivq_f32(vvi, vv0)));
                float32x4_t v0_dc = vdivq_f32(vv0, vdc);
                float32x4_t vfloor = vdupq_n_f32(1.0e-30f);
                float32x4_t vsig = vaddq_f32(vs1, vs2);
                float32x4_t vtpk = vabsq_f32(vsig);
                const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
                uint32x4_t nf_acc = vdupq_n_u32(0u);

                float *so0 = c->stress_out + (size_t)(b + 0u) * nt;
                float *so1 = c->stress_out + (size_t)(b + 1u) * nt;
                float *so2 = c->stress_out + (size_t)(b + 2u) * nt;
                float *so3 = c->stress_out + (size_t)(b + 3u) * nt;
                float *mo0 = c->mu_out + (size_t)(b + 0u) * nt;
                float *mo1 = c->mu_out + (size_t)(b + 1u) * nt;
                float *mo2 = c->mu_out + (size_t)(b + 2u) * nt;
                float *mo3 = c->mu_out + (size_t)(b + 3u) * nt;

                uint32_t t = 0u;
                for (; t + 4u <= nt; t += 4u) {
                    float32x4_t sg_r[4], mu_r[4];
                    for (int q = 0; q < 4; q++) {
                        vs1 = vfmaq_f32(vc1, vs1, ve1);
                        vs2 = vfmaq_f32(vc2, vs2, ve2);
                        vsig = vaddq_f32(vs1, vs2);
                        vth = vfmaq_f32(th_add, vth, et_dec);
                        float32x4_t vmu = vfmaq_f32(base_mu, vb,
                            neon_logf4_pos(vmaxq_f32(vmulq_f32(v0_dc, vth), vfloor)));
                        vtpk = vmaxq_f32(vtpk, vabsq_f32(vsig));
                        nf_acc = vorrq_u32(nf_acc,
                            vorrq_u32(vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vsig), exp_m), exp_m),
                                      vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vmu), exp_m), exp_m)));
                        sg_r[q] = vsig;
                        mu_r[q] = vmu;
                    }
                    // 4x4 NEON transpose -> 16-byte sequential stores per patch
                    float32x4_t s01_l = vtrn1q_f32(sg_r[0], sg_r[1]);
                    float32x4_t s01_h = vtrn2q_f32(sg_r[0], sg_r[1]);
                    float32x4_t s23_l = vtrn1q_f32(sg_r[2], sg_r[3]);
                    float32x4_t s23_h = vtrn2q_f32(sg_r[2], sg_r[3]);
                    vst1q_f32(so0 + t, vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(s01_l), vreinterpretq_f64_f32(s23_l))));
                    vst1q_f32(so1 + t, vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(s01_h), vreinterpretq_f64_f32(s23_h))));
                    vst1q_f32(so2 + t, vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(s01_l), vreinterpretq_f64_f32(s23_l))));
                    vst1q_f32(so3 + t, vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(s01_h), vreinterpretq_f64_f32(s23_h))));

                    float32x4_t m01_l = vtrn1q_f32(mu_r[0], mu_r[1]);
                    float32x4_t m01_h = vtrn2q_f32(mu_r[0], mu_r[1]);
                    float32x4_t m23_l = vtrn1q_f32(mu_r[2], mu_r[3]);
                    float32x4_t m23_h = vtrn2q_f32(mu_r[2], mu_r[3]);
                    vst1q_f32(mo0 + t, vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(m01_l), vreinterpretq_f64_f32(m23_l))));
                    vst1q_f32(mo1 + t, vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(m01_h), vreinterpretq_f64_f32(m23_h))));
                    vst1q_f32(mo2 + t, vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(m01_l), vreinterpretq_f64_f32(m23_l))));
                    vst1q_f32(mo3 + t, vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(m01_h), vreinterpretq_f64_f32(m23_h))));
                }
                for (; t < nt; t++) {
                    vs1 = vfmaq_f32(vc1, vs1, ve1);
                    vs2 = vfmaq_f32(vc2, vs2, ve2);
                    vsig = vaddq_f32(vs1, vs2);
                    vth = vfmaq_f32(th_add, vth, et_dec);
                    float32x4_t vmu = vfmaq_f32(base_mu, vb,
                        neon_logf4_pos(vmaxq_f32(vmulq_f32(v0_dc, vth), vfloor)));
                    vtpk = vmaxq_f32(vtpk, vabsq_f32(vsig));
                    nf_acc = vorrq_u32(nf_acc,
                        vorrq_u32(vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vsig), exp_m), exp_m),
                                  vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vmu), exp_m), exp_m)));
                    float st_s[4], st_m[4];
                    vst1q_f32(st_s, vsig);
                    vst1q_f32(st_m, vmu);
                    so0[t] = st_s[0]; so1[t] = st_s[1]; so2[t] = st_s[2]; so3[t] = st_s[3];
                    mo0[t] = st_m[0]; mo1[t] = st_m[1]; mo2[t] = st_m[2]; mo3[t] = st_m[3];
                }
                int ok_v = (vmaxvq_u32(nf_acc) == 0u) && neon_vec4_all_finite(vth);
                if (!ok_v) fl |= GEO_ST_NONFINITE;
                if (ok_v) {
                    float f_sig[4], f_th[4], f_tpk[4], f_mu[4];
                    vst1q_f32(f_sig, vsig);
                    vst1q_f32(f_th, vth);
                    vst1q_f32(f_tpk, vtpk);
                    f_mu[0] = mo0[nt - 1u]; f_mu[1] = mo1[nt - 1u];
                    f_mu[2] = mo2[nt - 1u]; f_mu[3] = mo3[nt - 1u];
                    for (int k = 0; k < 4; k++) {
                        uint32_t bi = b + (uint32_t)k;
                        float eps_f = (float)((double)ed4[k] * (double)dt * (double)nt);
                        float slip_f = (float)((double)vi4[k] * (double)dt * (double)nt);
                        if (!isfinite(eps_f) || !isfinite(slip_f)) {
                            fl |= GEO_ST_NONFINITE;
                            continue;
                        }
                        if (c->state_out != NULL) {
                            float *st_r = c->state_out + (size_t)bi * BM_GEODYN_VISCO_STATE_STRIDE;
                            st_r[0] = f_sig[k];
                            st_r[1] = eps_f;
                            st_r[2] = f_mu[k];
                            st_r[3] = vi4[k];
                            st_r[4] = f_th[k];
                            st_r[5] = slip_f;
                            st_r[6] = f_tpk[k];
                            st_r[7] = vi4[k];
                        }
                        tot += (double)f_sig[k];
                        aux += (double)f_mu[k];
                        ssq_add_d(&sc, &ss, (double)f_sig[k]);
                        if (fabs((double)f_sig[k]) > pk) pk = fabs((double)f_sig[k]);
                    }
                }
                b += 4u;
                continue;
            }
        }

        // Scalar exact path (handles Burgers, Creep, Slip law, Spring-Slider SDIRK2, validation)
        const float *cfg = c->patch_cfg + (size_t)b * BM_GEODYN_VISCO_CFG_STRIDE;
        int nf_bad = 0;
        for (int q = 0; q < 16; q++) if (!isfinite(cfg[q])) nf_bad = 1;
        if (c->strain_rate != NULL) {
            const float *sr = c->strain_rate + (size_t)b * nt;
            if (!check_all_finite_neon(sr, nt)) nf_bad = 1;
        }
        if (nf_bad) {
            fl |= GEO_ST_NONFINITE;
            b++;
            continue;
        }
        const float Gm = cfg[0], etam = cfg[1], Gk = cfg[2], etak = cfg[3];
        const float sig0 = cfg[4], ed_bg = cfg[5], sig_n = cfg[6], mu0 = cfg[7];
        const float a = cfg[8], bp = cfg[9], Dc = cfg[10], V0 = cfg[11];
        const float V_init = cfg[12], th_init = cfg[13], k_spr = cfg[14], V_pl = cfg[15];
        const int is_el = elastic_fl || etam >= 1.0e30f;
        if (Gm <= 0.0f || (!is_el && etam <= 0.0f) || Gk < 0.0f || etak < 0.0f ||
            (Gk > 0.0f && !is_el && etak <= 0.0f) || sig_n <= 0.0f || mu0 < 0.0f ||
            a <= 0.0f || bp < 0.0f || Dc <= 0.0f || V0 <= 0.0f || V_init <= 0.0f ||
            th_init <= 0.0f || k_spr < 0.0f || V_pl < 0.0f) {
            fl |= GEO_ST_RANGE;
            b++;
            continue;
        }

        const int is_burgers = (!is_el && Gk > 0.0f && etak > 0.0f);
        float sig1 = sig0, sig2 = 0.0f, eps_k = 0.0f, eps_v = 0.0f, eps_tot = 0.0f;
        float e1_dec = 1.0f, e2_dec = 1.0f, c1_ed = Gm * dt, c2_ed = 0.0f;
        float ek_dec = 1.0f, ek_om = 0.0f;

        int ok_b = 1;
        if (creep) {
            if (is_burgers) {
                float xk = (Gk / etak) * dt;
                ek_dec = xk > 80.0f ? 0.0f : expf(-xk);
                ek_om = one_minus_exp_neg_f32(xk);
            }
        } else if (!is_el) {
            if (!is_burgers) {
                float xm = (Gm / etam) * dt;
                e1_dec = xm > 80.0f ? 0.0f : expf(-xm);
                c1_ed = dt * Gm * phi1_neg_f32(xm);
                if (!isfinite(c1_ed)) { ok_b = 0; fl |= GEO_ST_NONFINITE; }
            } else {
                // Exact 2-mode Burgers Prony decomposition (min/max overflow-safe)
                float lam1 = 0.0f, lam2 = 0.0f, g1 = 0.0f, g2 = 0.0f;
                if (!burgers_prony_safe_f32(Gm, etam, Gk, etak, &lam1, &lam2,
                                            &g1, &g2)) {
                    ok_b = 0;
                    fl |= GEO_ST_NONFINITE;
                } else {
                    float w1 = g1 / Gm;
                    sig1 = sig0 * w1;
                    sig2 = sig0 - sig1;
                    float x1 = lam1 * dt, x2 = lam2 * dt;
                    e1_dec = x1 > 80.0f ? 0.0f : expf(-x1);
                    e2_dec = x2 > 80.0f ? 0.0f : expf(-x2);
                    c1_ed = dt * g1 * phi1_neg_f32(x1);
                    c2_ed = dt * g2 * phi1_neg_f32(x2);
                    if (!isfinite(c1_ed) || !isfinite(c2_ed)) {
                        ok_b = 0;
                        fl |= GEO_ST_NONFINITE;
                    }
                }
            }
        }

        float V = V_init, th = th_init, slip = 0.0f;
        float z_cur = rs_log_ratio_f32(V_init, V0);
        float base_mu_sc = mu0 + a * z_cur;
        float x_sc = (V_init / Dc) * dt;
        float et_sc = x_sc > 80.0f ? 0.0f : expf(-x_sc);
        float th_add_sc = dt * phi1_neg_f32(x_sc);
        float log_v0_dc_sc = rs_log_ratio_f32(V0, Dc);
        float mu_cur = base_mu_sc;
        float tau_pk = fabsf(sig0), vel_pk = V_init;
        float *so = c->stress_out + (size_t)b * nt;
        float *mo = c->mu_out + (size_t)b * nt;
        float *vo = c->vel_out ? (c->vel_out + (size_t)b * nt) : NULL;
        const float *sr = c->strain_rate ? (c->strain_rate + (size_t)b * nt) : NULL;

        float sig_cur = sig0;
        for (uint32_t t = 0u; t < nt && ok_b; t++) {
            float ed = sr != NULL ? sr[t] : ed_bg;
            float sig_prev = sig_cur;
            if (creep) {
                if (!is_el) {
                    eps_v += (sig0 / etam) * dt;
                    if (is_burgers) {
                        eps_k = eps_k * ek_dec + (sig0 / Gk) * ek_om;
                    }
                }
                eps_tot = (sig0 / Gm) + eps_k + eps_v;
                sig_cur = eps_tot;
            } else {
                sig1 = sig1 * e1_dec + c1_ed * ed;
                if (is_burgers) sig2 = sig2 * e2_dec + c2_ed * ed;
                sig_cur = is_burgers ? (sig1 + sig2) : sig1;
                eps_tot += ed * dt;
            }

            if (k_spr == 0.0f) {
                // Prescribed slip rate V = V_init
                if (!slip_law) th = th * et_sc + th_add_sc;
                else th = rs_theta_step(th, V_init, Dc, dt, 1, NULL);
                V = V_init;
                slip += V * dt;
                mu_cur = base_mu_sc +
                         bp * fmaxf(log_v0_dc_sc + logf(fmaxf(th, FLT_MIN)),
                                    -69.07755279f);
            } else {
                // Coupled spring-slider + radiation damping via 2-stage L-stable SDIRK2
                float h1 = gamma * dt, h2 = (1.0f - gamma) * dt;
                float t_base = (float)t * dt;
                float s_mid = sig_prev + gamma * (sig_cur - sig_prev);
                float tau_rhs1 = s_mid + k_spr * (V_pl * (t_base + h1) - slip);
                float th1 = th, mu1 = mu0;
                float z1 = rs_solve_stage(z_cur, th, tau_rhs1, sig_n, mu0, a, bp,
                                          Dc, V0, k_spr, eta_rad, h1, slip_law,
                                          max_nwt, &th1, &mu1);
                if (!isfinite(z1)) { ok_b = 0; fl |= GEO_ST_NONFINITE; break; }
                float V1 = V0 * expf(z1);
                float slip1 = slip + h1 * V1;

                float tau_rhs2 = sig_cur + k_spr * (V_pl * (t_base + dt) - slip1);
                float th2 = th1, mu2 = mu1;
                float z2 = rs_solve_stage(z1, th1, tau_rhs2, sig_n, mu0, a, bp,
                                          Dc, V0, k_spr, eta_rad, h2, slip_law,
                                          max_nwt, &th2, &mu2);
                if (!isfinite(z2)) { ok_b = 0; fl |= GEO_ST_NONFINITE; break; }
                z_cur = z2;
                V = V0 * expf(z2);
                th = th2;
                mu_cur = mu2;
                slip = slip1 + h2 * V;
            }
            if (!isfinite(sig_cur) || !isfinite(mu_cur) || !isfinite(V) ||
                !isfinite(th) || !isfinite(slip) || !isfinite(eps_tot)) {
                ok_b = 0;
                fl |= GEO_ST_NONFINITE;
                break;
            }
            so[t] = sig_cur;
            mo[t] = mu_cur;
            if (vo != NULL) vo[t] = V;
            if (fabsf(sig_cur) > tau_pk) tau_pk = fabsf(sig_cur);
            if (V > vel_pk) vel_pk = V;
        }
        if (ok_b) {
            if (c->state_out != NULL) {
                float *st_r = c->state_out + (size_t)b * BM_GEODYN_VISCO_STATE_STRIDE;
                st_r[0] = sig_cur;
                st_r[1] = eps_tot;
                st_r[2] = mu_cur;
                st_r[3] = V;
                st_r[4] = th;
                st_r[5] = slip;
                st_r[6] = tau_pk;
                st_r[7] = vel_pk;
            }
            tot += (double)sig_cur;
            aux += (double)mu_cur;
            ssq_add_d(&sc, &ss, (double)sig_cur);
            if (fabs((double)sig_cur) > pk) pk = fabs((double)sig_cur);
        }
        b++;
    }
    if (fl != 0u) {
        atomic_fetch_or_explicit(&c->status_flags, fl, memory_order_relaxed);
    }
    c->tot_part[pid] = tot;
    c->aux_part[pid] = aux;
    c->sc_part[pid] = sc;
    c->ss_part[pid] = ss;
    c->pk_part[pid] = pk;
}

GEO_HIDDEN bm_status bm_geodyn_cpu_viscoelastic_range(
    const float *patch_cfg_in, const float *strain_rate_in, float *stress_out,
    float *mu_out, float *vel_out, float *state_out,
    const bm_geodyn_viscoelastic_params *params, uint32_t b0, uint32_t b1,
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
    const float rad = params->rad_damping == 0.0f ? 5.0e6f : params->rad_damping;
    const uint32_t mn = params->max_newton == 0u ? 6u : params->max_newton;
    uint32_t parts = resolve_threads(params->threads, b1 - b0, 64u);
    visco_range_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.patch_cfg = patch_cfg_in;
    ctx.strain_rate = strain_rate_in;
    ctx.stress_out = stress_out;
    ctx.mu_out = mu_out;
    ctx.vel_out = vel_out;
    ctx.state_out = state_out;
    ctx.n_steps = params->n_steps;
    ctx.dt = params->dt;
    ctx.rad_damping = rad;
    ctx.max_newton = mn;
    ctx.flags = params->flags;
    ctx.b0 = b0;
    ctx.b1 = b1;
    ctx.parts = parts;
    atomic_init(&ctx.status_flags, 0u);

    if (parts <= 1u) visco_range_worker(&ctx, 0u);
    else bm_sme_pool_run(visco_range_worker, &ctx, parts);

    uint32_t fl = atomic_load_explicit(&ctx.status_flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t p = 0u; p < parts; p++) {
        tot += ctx.tot_part[p];
        aux += ctx.aux_part[p];
        ssq_merge_d(&sc, &ss, ctx.sc_part[p], ctx.ss_part[p]);
        if (ctx.pk_part[p] > pk) pk = ctx.pk_part[p];
    }
    if (tot_out) *tot_out = tot;
    if (aux_out) *aux_out = aux;
    if (sc_out) *sc_out = sc;
    if (ss_out) *ss_out = ss;
    if (pk_out) *pk_out = pk;
    return BM_OK;
}

bm_status bm_cpu_geodyn_viscoelastic_f32(
    const float *patch_cfg_in, const float *strain_rate_in, float *stress_out,
    float *mu_out, float *vel_out, float *state_out,
    const bm_geodyn_viscoelastic_params *params, bm_geodyn_info *info)
{
    bm_status st = bm_geodyn_viscoelastic_params_check(params);
    if (st != BM_OK) return st;
    if (patch_cfg_in == NULL || stress_out == NULL || mu_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t B = params->batch, Nt = params->n_steps;
    const size_t bt = B * Nt * 4u;
    geo_ptr_range ins[2] = {
        {patch_cfg_in, B * BM_GEODYN_VISCO_CFG_STRIDE * 4u},
        {strain_rate_in, strain_rate_in ? bt : 0u},
    };
    geo_ptr_range outs[4] = {
        {stress_out, bt},
        {mu_out, bt},
        {vel_out, vel_out ? bt : 0u},
        {state_out, state_out ? B * BM_GEODYN_VISCO_STATE_STRIDE * 4u : 0u},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_geodyn_cpu_viscoelastic_range(
        patch_cfg_in, strain_rate_in, stress_out, mu_out, vel_out, state_out,
        params, 0u, params->batch, &tot, &aux, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->iters_used = params->n_steps;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms_d(sc, ss, B);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 6: Spectral Glacial Isostatic Adjustment (GIA) & Sea-Level Equation
// ===========================================================================

bm_status bm_cpu_geodyn_gia_f32(const float *ice_load_in,
                                const float *ice_scale_in,
                                const float *ocean_mask_in, float *uplift_out,
                                float *geoid_out, float *rsl_out,
                                float *horiz_u_out, float *horiz_v_out,
                                float *gia_summary_out,
                                const bm_geodyn_gia_params *params,
                                bm_geodyn_info *info)
{
    bm_status st = bm_geodyn_gia_params_check(params);
    if (st != BM_OK) return st;
    if (ice_load_in == NULL || uplift_out == NULL || geoid_out == NULL ||
        rsl_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t nx = params->nx, ny = params->ny, nt = params->n_steps;
    const size_t n = (size_t)nx * ny;
    const int tv_ice = (params->flags & BM_GEODYN_GIA_FLAG_TIME_VARYING_ICE) != 0u;
    const size_t ice_elems = tv_ice ? (size_t)nt * n : n;
    geo_ptr_range ins[3] = {
        {ice_load_in, ice_elems * 4u},
        {ice_scale_in, (!tv_ice && ice_scale_in) ? (size_t)nt * 4u : 0u},
        {ocean_mask_in, ocean_mask_in ? n * 4u : 0u},
    };
    geo_ptr_range outs[6] = {
        {uplift_out, n * 4u},
        {geoid_out, n * 4u},
        {rsl_out, n * 4u},
        {horiz_u_out, horiz_u_out ? n * 4u : 0u},
        {horiz_v_out, horiz_v_out ? n * 4u : 0u},
        {gia_summary_out, gia_summary_out ? BM_GEODYN_GIA_SUM_STRIDE * 4u : 0u},
    };
    if (check_cpu_overlaps(outs, 6u, ins, 3u)) return BM_ERR_ARG;

    if (!check_all_finite_neon(ice_load_in, ice_elems) ||
        (!tv_ice && ice_scale_in != NULL && !check_all_finite_neon(ice_scale_in, nt)) ||
        (ocean_mask_in != NULL && !check_all_finite_neon(ocean_mask_in, n))) {
        return BM_ERR_NONFINITE;
    }
    double ocean_area_sum = 0.0;
    if (ocean_mask_in != NULL) {
        for (size_t i = 0u; i < n; i++) {
            float m = ocean_mask_in[i];
            if (m < 0.0f || m > 1.0f) return BM_ERR_RANGE;
            ocean_area_sum += (double)m;
        }
    }

    const float rho_i = params->rho_ice == 0.0f ? 917.0f : params->rho_ice;
    const float rho_w = params->rho_water == 0.0f ? 1025.0f : params->rho_water;
    const float rho_m = params->rho_mantle == 0.0f ? 3300.0f : params->rho_mantle;
    const float grav = params->gravity == 0.0f ? 9.81f : params->gravity;
    const float grav_G = params->grav_G == 0.0f ? 6.67430e-11f : params->grav_G;
    const float rig_d = params->rigidity_d;
    const float eta1 = params->eta_1 == 0.0f ? 1.0e21f : params->eta_1;
    const float eta2 = params->eta_2;
    const int two_mode = eta2 > 0.0f;
    const float w1 = two_mode ? (params->mode_w1 == 0.0f ? 0.5f : params->mode_w1) : 1.0f;
    const float w2 = two_mode ? (1.0f - w1) : 0.0f;
    const float h_el = params->h_elastic;
    const float l_rat = params->l_horiz_ratio == 0.0f ? 0.3f : params->l_horiz_ratio;
    const uint32_t n_sle = params->n_sle_iters == 0u ? 1u : params->n_sle_iters;
    const int unif_tau = (params->flags & BM_GEODYN_GIA_FLAG_UNIFORM_TAU) != 0u;
    const float rmg = rho_m * grav;
    const float dkx = GEO_TWO_PI_F / params->lx;
    const float dky = GEO_TWO_PI_F / params->ly;
    const float geoid_c = (GEO_TWO_PI_F * grav_G) / grav;

    int s0 = -1, s1 = -1, s2 = -1, s3 = -1, s4 = -1, s5 = -1;
    float *re = (float *)geo_scratch_alloc(n * sizeof(float), &s0);
    float *im = (float *)geo_scratch_alloc(n * sizeof(float), &s1);
    float *m1r = (float *)geo_scratch_alloc(n * sizeof(float), &s2);
    float *m1i = (float *)geo_scratch_alloc(n * sizeof(float), &s3);
    float *m2r = two_mode ? (float *)geo_scratch_alloc(n * sizeof(float), &s4) : NULL;
    float *m2i = two_mode ? (float *)geo_scratch_alloc(n * sizeof(float), &s5) : NULL;
    if (!re || !im || !m1r || !m1i || (two_mode && (!m2r || !m2i))) {
        geo_scratch_free(re, s0); geo_scratch_free(im, s1);
        geo_scratch_free(m1r, s2); geo_scratch_free(m1i, s3);
        geo_scratch_free(m2r, s4); geo_scratch_free(m2i, s5);
        return BM_ERR_MEMORY;
    }
    memset(m1r, 0, n * sizeof(float));
    memset(m1i, 0, n * sizeof(float));
    if (two_mode) {
        memset(m2r, 0, n * sizeof(float));
        memset(m2i, 0, n * sizeof(float));
    }
    memset(rsl_out, 0, n * sizeof(float));

    // Precompute per-mode spectral transfer coefficients
    int sk = -1;
    float *spec_tbl = (float *)geo_scratch_alloc(n * 8u * sizeof(float), &sk);
    if (spec_tbl == NULL) {
        geo_scratch_free(re, s0); geo_scratch_free(im, s1);
        geo_scratch_free(m1r, s2); geo_scratch_free(m1i, s3);
        geo_scratch_free(m2r, s4); geo_scratch_free(m2i, s5);
        return BM_ERR_MEMORY;
    }
    for (uint32_t j = 0u; j < ny; j++) {
        int ky_i = (j <= ny / 2u) ? (int)j : (int)j - (int)ny;
        float ky = (float)ky_i * dky;
        for (uint32_t i = 0u; i < nx; i++) {
            int kx_i = (i <= nx / 2u) ? (int)i : (int)i - (int)nx;
            float kx = (float)kx_i * dkx;
            size_t idx = (size_t)j * nx + i;
            float *tbl = spec_tbl + idx * 8u;
            if (i == 0u && j == 0u) {
                memset(tbl, 0, 8u * sizeof(float));
                continue;
            }
            float k2 = kx * kx + ky * ky;
            float kmag = sqrtf(k2);
            float deff = rmg + (rig_d > 0.0f ? rig_d * (k2 * k2) : 0.0f);
            if (!isfinite(deff) || deff <= 0.0f) {
                geo_scratch_free(spec_tbl, sk);
                geo_scratch_free(re, s0); geo_scratch_free(im, s1);
                geo_scratch_free(m1r, s2); geo_scratch_free(m1i, s3);
                geo_scratch_free(m2r, s4); geo_scratch_free(m2i, s5);
                return BM_ERR_NONFINITE;
            }
            float g_deff = grav / deff;
            float tau1 = unif_tau ? params->tau_const : ((2.0f * eta1 * kmag) / deff);
            float x1 = tau1 > 0.0f ? (params->dt / tau1) : 100.0f;
            float e1 = x1 > 80.0f ? 0.0f : expf(-x1);
            float om1 = one_minus_exp_neg_f32(x1);
            float e2 = 0.0f, om2 = 0.0f;
            if (two_mode) {
                float tau2 = unif_tau ? params->tau_const : ((2.0f * eta2 * kmag) / deff);
                float x2 = tau2 > 0.0f ? (params->dt / tau2) : 100.0f;
                e2 = x2 > 80.0f ? 0.0f : expf(-x2);
                om2 = one_minus_exp_neg_f32(x2);
            }
            tbl[0] = g_deff;
            tbl[1] = e1;
            tbl[2] = -w1 * g_deff * om1;
            tbl[3] = e2;
            tbl[4] = -w2 * g_deff * om2;
            tbl[5] = -h_el * g_deff;
            tbl[6] = geoid_c / kmag;
            tbl[7] = kmag;
        }
    }

    double last_c_eust = 0.0, last_ice_sum = 0.0, last_wtr_sum = 0.0;
    for (uint32_t step = 0u; step < nt; step++) {
        const float *ice_cur = tv_ice ? (ice_load_in + (size_t)step * n) : ice_load_in;
        const float isc = (!tv_ice && ice_scale_in != NULL) ? ice_scale_in[step] : 1.0f;
        double ice_sum = 0.0;
        for (size_t i = 0u; i < n; i++) ice_sum += (double)ice_cur[i] * (double)isc;

        for (uint32_t sle = 0u; sle < n_sle; sle++) {
            const int commit_mode = (sle + 1u == n_sle);
            // Assemble total load sigma_L = rho_i * I + rho_w * S_ocean
            for (size_t i = 0u; i < n; i++) {
                float oc = ocean_mask_in ? ocean_mask_in[i] : 0.0f;
                re[i] = rho_i * (ice_cur[i] * isc) + rho_w * (oc * rsl_out[i]);
                im[i] = 0.0f;
            }
            fft2d_c32_inplace(re, im, nx, ny, 0, params->threads);

            // Spectral viscoelastic normal-mode update + packed IFFT (geoid + i * uplift)
            for (size_t idx = 0u; idx < n; idx++) {
                const float *tbl = spec_tbl + idx * 8u;
                float lr = re[idx], li = im[idx];
                float nw1r = m1r[idx] * tbl[1] + lr * tbl[2];
                float nw1i = m1i[idx] * tbl[1] + li * tbl[2];
                float ur_r = lr * tbl[5] + nw1r;
                float ur_i = li * tbl[5] + nw1i;
                if (two_mode) {
                    float nw2r = m2r[idx] * tbl[3] + lr * tbl[4];
                    float nw2i = m2i[idx] * tbl[3] + li * tbl[4];
                    ur_r += nw2r; ur_i += nw2i;
                    if (commit_mode) { m2r[idx] = nw2r; m2i[idx] = nw2i; }
                }
                if (commit_mode) { m1r[idx] = nw1r; m1i[idx] = nw1i; }
                float gr = tbl[6] * (lr + rho_m * ur_r);
                float gi = tbl[6] * (li + rho_m * ur_i);
                // Pack Z_hat = geoid_hat + i * ur_hat = (gr - ur_i) + i*(gi + ur_r)
                re[idx] = gr - ur_i;
                im[idx] = gi + ur_r;
            }
            fft2d_c32_inplace(re, im, nx, ny, 1, params->threads);

            // Unpack geoid = Re(Z), uplift = Im(Z), enforce exact eustatic mass balance
            double oc_int = 0.0;
            for (size_t i = 0u; i < n; i++) {
                float gv = re[i], uv = im[i];
                geoid_out[i] = gv;
                uplift_out[i] = uv;
                if (ocean_mask_in != NULL) {
                    oc_int += (double)ocean_mask_in[i] * ((double)gv - (double)uv);
                }
            }
            double c_eust = 0.0, wtr_sum = 0.0;
            if (ocean_mask_in != NULL && ocean_area_sum > 0.0) {
                c_eust = -(((double)rho_i / (double)rho_w) * ice_sum + oc_int) /
                         ocean_area_sum;
                float cf = (float)c_eust;
                for (size_t i = 0u; i < n; i++) {
                    float m = ocean_mask_in[i];
                    float s = m * ((geoid_out[i] - uplift_out[i]) + cf);
                    rsl_out[i] = s;
                    wtr_sum += (double)s;
                }
            } else {
                memset(rsl_out, 0, n * sizeof(float));
            }
            last_c_eust = c_eust;
            last_ice_sum = ice_sum;
            last_wtr_sum = wtr_sum;
        }
    }

    // Optional horizontal displacements (u_x + i*u_y) via single packed 2D IFFT
    if (horiz_u_out != NULL || horiz_v_out != NULL) {
        // Compute final ur_hat by forward FFT of uplift_out (or use m1 + m2 + elastic directly)
        for (size_t i = 0u; i < n; i++) { re[i] = uplift_out[i]; im[i] = 0.0f; }
        fft2d_c32_inplace(re, im, nx, ny, 0, params->threads);
        for (uint32_t j = 0u; j < ny; j++) {
            int ky_i = (j <= ny / 2u) ? (int)j : (int)j - (int)ny;
            float ky = (float)ky_i * dky;
            int nyq_y = (j == ny / 2u);
            for (uint32_t i = 0u; i < nx; i++) {
                int kx_i = (i <= nx / 2u) ? (int)i : (int)i - (int)nx;
                float kx = (float)kx_i * dkx;
                int nyq_x = (i == nx / 2u);
                size_t idx = (size_t)j * nx + i;
                float kmag = spec_tbl[idx * 8u + 7u];
                if (kmag <= 0.0f) { re[idx] = 0.0f; im[idx] = 0.0f; continue; }
                float ur = re[idx], ui = im[idx];
                // u_x_hat = i*(kx/k)*l*ur_hat, u_y_hat = i*(ky/k)*l*ur_hat
                // Pack H_hat = u_x_hat + i*u_y_hat = (l/k)*(-ky + i*kx)*ur_hat
                float fx = nyq_x ? 0.0f : (l_rat * (kx / kmag));
                float fy = nyq_y ? 0.0f : (l_rat * (ky / kmag));
                re[idx] = -fy * ur - fx * ui;
                im[idx] = fx * ur - fy * ui;
            }
        }
        fft2d_c32_inplace(re, im, nx, ny, 1, params->threads);
        if (horiz_u_out != NULL) memcpy(horiz_u_out, re, n * sizeof(float));
        if (horiz_v_out != NULL) memcpy(horiz_v_out, im, n * sizeof(float));
    }

    geo_scratch_free(spec_tbl, sk);
    geo_scratch_free(re, s0); geo_scratch_free(im, s1);
    geo_scratch_free(m1r, s2); geo_scratch_free(m1i, s3);
    geo_scratch_free(m2r, s4); geo_scratch_free(m2i, s5);

    if (!check_all_finite_neon(uplift_out, n) ||
        !check_all_finite_neon(geoid_out, n) ||
        !check_all_finite_neon(rsl_out, n) ||
        (horiz_u_out != NULL && !check_all_finite_neon(horiz_u_out, n)) ||
        (horiz_v_out != NULL && !check_all_finite_neon(horiz_v_out, n))) {
        return BM_ERR_NONFINITE;
    }

    if (gia_summary_out != NULL || info != NULL) {
        double umin = (double)uplift_out[0], umax = (double)uplift_out[0];
        double g_sc = 0.0, g_ss = 0.0, u_sc = 0.0, u_ss = 0.0, u_pk = 0.0;
        for (size_t i = 0u; i < n; i++) {
            double uv = (double)uplift_out[i], gv = (double)geoid_out[i];
            if (uv < umin) umin = uv;
            if (uv > umax) umax = uv;
            ssq_add_d(&u_sc, &u_ss, uv);
            ssq_add_d(&g_sc, &g_ss, gv);
            if (fabs(uv) > u_pk) u_pk = fabs(uv);
        }
        double cell_a = ((double)params->lx / (double)nx) * ((double)params->ly / (double)ny);
        double ice_m = (double)rho_i * last_ice_sum * cell_a;
        double wtr_m = (double)rho_w * last_wtr_sum * cell_a;
        double m_err = (ocean_mask_in != NULL && ocean_area_sum > 0.0)
                           ? fabs(ice_m + wtr_m) / (fabs(ice_m) + 1.0e-12)
                           : 0.0;
        if (gia_summary_out != NULL) {
            gia_summary_out[0] = (float)umin;
            gia_summary_out[1] = (float)umax;
            gia_summary_out[2] = (float)ssq_rms_d(g_sc, g_ss, n);
            gia_summary_out[3] = (float)last_c_eust;
            gia_summary_out[4] = (float)ice_m;
            gia_summary_out[5] = (float)wtr_m;
            gia_summary_out[6] = (float)m_err;
            gia_summary_out[7] = (float)(ocean_area_sum / (double)n);
            if (!check_all_finite_neon(gia_summary_out,
                                       BM_GEODYN_GIA_SUM_STRIDE)) {
                return BM_ERR_NONFINITE;
            }
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->cpu_items = (uint32_t)n;
            info->iters_used = nt;
            info->total_value = ice_m + wtr_m;
            info->aux_value = m_err;
            info->output_rms = ssq_rms_d(u_sc, u_ss, n);
            info->output_peak = u_pk;
        }
    }
    return BM_OK;
}
