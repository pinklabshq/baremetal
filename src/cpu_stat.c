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

#include <baremetal/lapack.h>
#include <baremetal/sme.h>
#include <baremetal/stat.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON statistical modeling engine (optionally calling
// baremetal SME2 GEMM / LAPACK helpers from libbaremetal). Emits zero SVE
// instructions outside streaming mode and makes zero Apple compute framework
// calls.

#define STAT_HIDDEN __attribute__((visibility("hidden")))
#define STAT_MAX_RAM_BYTES ((uint64_t)6ull << 30)
#define STAT_ST_NONFINITE 1u
#define STAT_ST_RANGE 2u
#define STAT_ST_MEMORY 4u
#define STAT_LOG_2PI 1.83787706640934548356
#define STAT_SQRT3 1.73205080756887729353
#define STAT_SQRT5 2.23606797749978969641
#define STAT_SQRT2 1.41421356237309504880
#define STAT_BOOT_KBLK 32u

// ---------------------------------------------------------------------------
// Performance-Core Detection & Per-Thread TLS Scratch (pthread_key_t cleanup)
// ---------------------------------------------------------------------------

static pthread_once_t g_stat_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_stat_pcores = 1u;

static void detect_stat_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_STAT_MAX_THREADS) cores = BM_STAT_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_stat_pcores = cores;
}

STAT_HIDDEN uint32_t bm_stat_pcores(void)
{
    pthread_once(&g_stat_pcores_once, detect_stat_pcores);
    return g_stat_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_stat_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

#define STAT_TLS_SLOTS 16u

typedef struct stat_tls_slot {
    void *ptr;
    size_t cap;
    int in_use;
} stat_tls_slot;

typedef struct stat_tls_pool {
    stat_tls_slot slots[STAT_TLS_SLOTS];
} stat_tls_pool;

static pthread_once_t g_stat_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_stat_tls_key;

static void stat_tls_destroy(void *p)
{
    stat_tls_pool *tp = (stat_tls_pool *)p;
    if (tp != NULL) {
        for (uint32_t i = 0u; i < STAT_TLS_SLOTS; i++) free(tp->slots[i].ptr);
        free(tp);
    }
}

static void stat_tls_key_init(void)
{
    pthread_key_create(&g_stat_tls_key, stat_tls_destroy);
}

static void *stat_scratch_alloc(size_t bytes, int *slot_out)
{
    const size_t tls_cap = 64u * 1024u * 1024u;
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= tls_cap) {
        pthread_once(&g_stat_tls_once, stat_tls_key_init);
        stat_tls_pool *tp = (stat_tls_pool *)pthread_getspecific(g_stat_tls_key);
        if (tp == NULL) {
            tp = (stat_tls_pool *)calloc(1u, sizeof(stat_tls_pool));
            if (tp != NULL) pthread_setspecific(g_stat_tls_key, tp);
        }
        if (tp != NULL) {
            for (uint32_t i = 0u; i < STAT_TLS_SLOTS; i++) {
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

static void stat_scratch_free(void *ptr, int slot)
{
    if (ptr == NULL) return;
    if (slot >= 0 && (uint32_t)slot < STAT_TLS_SLOTS) {
        stat_tls_pool *tp = (stat_tls_pool *)pthread_getspecific(g_stat_tls_key);
        if (tp != NULL) {
            tp->slots[slot].in_use = 0;
            return;
        }
    }
    free(ptr);
}

// ---------------------------------------------------------------------------
// Pointer-Overlap, Safe Scaling & Shared Bit-Exact PRNG / Special Functions
// ---------------------------------------------------------------------------

typedef struct stat_ptr_range {
    const void *ptr;
    size_t len;
} stat_ptr_range;

static inline int ptr_ranges_overlap(stat_ptr_range a, stat_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    uintptr_t a0 = (uintptr_t)a.ptr;
    uintptr_t b0 = (uintptr_t)b.ptr;
    if (a0 < b0) return (b0 - a0) < a.len;
    return (a0 - b0) < b.len;
}

static int check_cpu_overlaps(const stat_ptr_range *outs, size_t n_outs,
                              const stat_ptr_range *ins, size_t n_ins)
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
    if ((fl & STAT_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((fl & STAT_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((fl & STAT_ST_RANGE) != 0u) return BM_ERR_RANGE;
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

static inline double norm_dist_d(const float *a, const float *b, uint32_t dim)
{
    double d0 = (double)a[0] - (double)b[0];
    double d1 = (double)a[1] - (double)b[1];
    double d2 = dim > 2u ? ((double)a[2] - (double)b[2]) : 0.0;
    double m = fabs(d0);
    if (fabs(d1) > m) m = fabs(d1);
    if (fabs(d2) > m) m = fabs(d2);
    if (m == 0.0) return 0.0;
    double r0 = d0 / m, r1 = d1 / m, r2 = d2 / m;
    return m * sqrt(r0 * r0 + r1 * r1 + r2 * r2);
}

// Pure normal-mode ARM64 NEON 4-wide expf (< 1.5 ULP on [-87, 88], zero Apple calls)
static inline float32x4_t stat_vexpq_f32(float32x4_t x)
{
    const float32x4_t vlo = vdupq_n_f32(-87.0f);
    const float32x4_t vhi = vdupq_n_f32(88.0f);
    uint32x4_t under = vcltq_f32(x, vlo);
    float32x4_t xc = vminq_f32(vmaxq_f32(x, vlo), vhi);
    const float32x4_t inv_ln2 = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
    float32x4_t n = vrndnq_f32(vmulq_f32(xc, inv_ln2));
    float32x4_t r = vfmsq_f32(vfmsq_f32(xc, n, ln2_hi), n, ln2_lo);
    float32x4_t poly = vdupq_n_f32(0.00138888892f);
    poly = vfmaq_f32(vdupq_n_f32(0.00833333377f), poly, r);
    poly = vfmaq_f32(vdupq_n_f32(0.0416666679f), poly, r);
    poly = vfmaq_f32(vdupq_n_f32(0.166666672f), poly, r);
    poly = vfmaq_f32(vdupq_n_f32(0.5f), poly, r);
    poly = vfmaq_f32(r, vmulq_f32(r, r), poly);
    poly = vaddq_f32(vdupq_n_f32(1.0f), poly);
    int32x4_t ni = vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127));
    float32x4_t pow2n = vreinterpretq_f32_s32(vshlq_n_s32(ni, 23));
    float32x4_t res = vmulq_f32(poly, pow2n);
    return vbslq_f32(under, vdupq_n_f32(0.0f), res);
}

static inline float32x4_t stat_vkrig_cov4(bm_stat_cov_model model,
                                          float32x4_t dist, float sill,
                                          float inv_range)
{
    const float32x4_t vsill = vdupq_n_f32(sill);
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    float32x4_t u = vmulq_f32(dist, vdupq_n_f32(inv_range));
    float32x4_t out = vzero;
    switch (model) {
    case BM_STAT_COV_EXPONENTIAL:
        out = vmulq_f32(vsill, stat_vexpq_f32(vnegq_f32(u)));
        break;
    case BM_STAT_COV_GAUSSIAN:
        out = vmulq_f32(vsill, stat_vexpq_f32(vnegq_f32(vmulq_f32(u, u))));
        break;
    case BM_STAT_COV_MATERN32: {
        float32x4_t s = vmulq_f32(vdupq_n_f32((float)STAT_SQRT3), u);
        out = vmulq_f32(vmulq_f32(vsill, vaddq_f32(vone, s)),
                        stat_vexpq_f32(vnegq_f32(s)));
        break;
    }
    case BM_STAT_COV_MATERN52: {
        float32x4_t s = vmulq_f32(vdupq_n_f32((float)STAT_SQRT5), u);
        float32x4_t poly = vfmaq_f32(vaddq_f32(vone, s),
                                     vmulq_f32(s, s), vdupq_n_f32(1.0f / 3.0f));
        out = vmulq_f32(vmulq_f32(vsill, poly), stat_vexpq_f32(vnegq_f32(s)));
        break;
    }
    case BM_STAT_COV_SPHERICAL: {
        uint32x4_t ge1 = vcgeq_f32(u, vone);
        float32x4_t u3 = vmulq_f32(vmulq_f32(u, u), u);
        float32x4_t poly = vfmaq_f32(vfmsq_f32(vone, vdupq_n_f32(1.5f), u),
                                     vdupq_n_f32(0.5f), u3);
        out = vbslq_f32(ge1, vzero, vmulq_f32(vsill, poly));
        break;
    }
    }
    return vbslq_f32(vcleq_f32(dist, vzero), vsill, out);
}

static inline double softplus_d(double x)
{
    if (x > 30.0) return x;
    if (x < -30.0) return exp(x);
    return x > 0.0 ? (x + log1p(exp(-x))) : log1p(exp(x));
}

static inline double sigmoid_d(double x)
{
    if (x >= 0.0) {
        double e = exp(-x);
        return 1.0 / (1.0 + e);
    }
    double e = exp(x);
    return e / (1.0 + e);
}

// Acklam-style rational normal quantile (shared identically between CPU & GPU)
static inline float stat_probit_f(float p)
{
    if (p <= 1e-7f) p = 1e-7f;
    if (p >= 1.0f - 1e-7f) p = 1.0f - 1e-7f;
    const float a1 = -3.969683028665376e+01f;
    const float a2 =  2.209460984245205e+02f;
    const float a3 = -2.759285104469687e+02f;
    const float a4 =  1.383577518672690e+02f;
    const float a5 = -3.066479806614716e+01f;
    const float a6 =  2.506628277459239e+00f;
    const float b1 = -5.447609879822406e+01f;
    const float b2 =  1.615858368580409e+02f;
    const float b3 = -1.556989798598866e+02f;
    const float b4 =  6.680131188771972e+01f;
    const float b5 = -1.328068155288572e+01f;
    const float c1 = -7.784894002430293e-03f;
    const float c2 = -3.223964580411365e-01f;
    const float c3 = -2.400758277161838e+00f;
    const float c4 = -2.549732539343734e+00f;
    const float c5 =  4.374664141464968e+00f;
    const float c6 =  2.938163982698783e+00f;
    const float d1 =  7.784695709041462e-03f;
    const float d2 =  3.224671290700398e-01f;
    const float d3 =  2.445134137142996e+00f;
    const float d4 =  3.754408661907416e+00f;
    const float plo = 0.02425f, phi = 1.0f - plo;
    if (p < plo) {
        float q = sqrtf(-2.0f * logf(p));
        float num = fmaf(fmaf(fmaf(fmaf(fmaf(c1, q, c2), q, c3), q, c4), q, c5), q, c6);
        float den = fmaf(fmaf(fmaf(fmaf(d1, q, d2), q, d3), q, d4), q, 1.0f);
        return num / den;
    }
    if (p > phi) {
        float q = sqrtf(-2.0f * logf(1.0f - p));
        float num = fmaf(fmaf(fmaf(fmaf(fmaf(c1, q, c2), q, c3), q, c4), q, c5), q, c6);
        float den = fmaf(fmaf(fmaf(fmaf(d1, q, d2), q, d3), q, d4), q, 1.0f);
        return -(num / den);
    }
    float q = p - 0.5f;
    float r = q * q;
    float num = fmaf(fmaf(fmaf(fmaf(fmaf(a1, r, a2), r, a3), r, a4), r, a5), r, a6) * q;
    float den = fmaf(fmaf(fmaf(fmaf(fmaf(b1, r, b2), r, b3), r, b4), r, b5), r, 1.0f);
    return num / den;
}

static inline float stat_erfc_pos_f(float x)
{
    if (x <= 0.0f) return 1.0f;
    if (x >= 10.0f) return 0.0f;
    float t = 1.0f / fmaf(0.3275911f, x, 1.0f);
    float poly = fmaf(t, 1.061405429f, -1.453152027f);
    poly = fmaf(t, poly, 1.421413741f);
    poly = fmaf(t, poly, -0.284496736f);
    poly = fmaf(t, poly, 0.254829592f);
    float r = (poly * t) * expf(-(x * x));
    if (r < 0.0f) r = 0.0f;
    if (r > 1.0f) r = 1.0f;
    return r;
}

static inline float stat_norm_cdf_f(float z)
{
    float ax = fabsf(z) * 0.7071067811865475f;
    float ec = stat_erfc_pos_f(ax);
    return z >= 0.0f ? (1.0f - 0.5f * ec) : (0.5f * ec);
}

// Shared bit-exact Philox4x32-10 + minimax Box-Muller (identical to GPU MSL)
typedef struct stat_u32x4 {
    uint32_t x, y, z, w;
} stat_u32x4;

static inline stat_u32x4 stat_philox4x32_10(uint32_t c0, uint32_t c1,
                                           uint32_t c2, uint32_t c3,
                                           uint32_t k0, uint32_t k1)
{
    const uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
    const uint32_t W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
    for (uint32_t it = 0u; it < 10u; it++) {
        uint64_t p0 = (uint64_t)M0 * (uint64_t)c0;
        uint64_t p1 = (uint64_t)M1 * (uint64_t)c2;
        uint32_t hi0 = (uint32_t)(p0 >> 32), lo0 = (uint32_t)p0;
        uint32_t hi1 = (uint32_t)(p1 >> 32), lo1 = (uint32_t)p1;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    stat_u32x4 out = {c0, c1, c2, c3};
    return out;
}

static inline float stat_bits_to_f32(uint32_t u)
{
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static inline uint32_t stat_f32_to_bits(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    return u;
}

static inline float stat_logf_exact(float x)
{
    uint32_t ix = stat_f32_to_bits(x);
    int32_t e = (int32_t)(ix >> 23) - 127;
    uint32_t im = (ix & 0x007FFFFFu) | 0x3F800000u;
    if (im > 0x3FB504F3u) {
        im -= 0x00800000u;
        e += 1;
    }
    float m = stat_bits_to_f32(im);
    float t = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float p = fmaf(t2, 0.11111111f, 0.14285714f);
    p = fmaf(t2, p, 0.2f);
    p = fmaf(t2, p, 0.33333334f);
    float t2x = 2.0f * t;
    float lm = fmaf(t2x * t2, p, t2x);
    float ef = (float)e;
    return fmaf(ef, 0.693145751953125f, fmaf(ef, 1.4286068203094172e-6f, lm));
}

static inline void stat_sincos_turn(float u, float *s_out, float *c_out)
{
    float qf = floorf(fmaf(4.0f, u, 0.5f));
    uint32_t q = (uint32_t)(int32_t)qf;
    float r = fmaf(4.0f, u, -qf) * 1.5707963267948966f;
    float r2 = r * r;
    float sp = fmaf(r2, 2.75573192e-6f, -1.98412698e-4f);
    sp = fmaf(r2, sp, 8.33333333e-3f);
    sp = fmaf(r2, sp, -1.66666667e-1f);
    float sr = fmaf(r * r2, sp, r);
    float cp = fmaf(r2, 2.48015873e-5f, -1.38888889e-3f);
    cp = fmaf(r2, cp, 4.16666667e-2f);
    cp = fmaf(r2, cp, -0.5f);
    float cr = fmaf(r2, cp, 1.0f);
    switch (q & 3u) {
    case 0u: *s_out = sr; *c_out = cr; return;
    case 1u: *s_out = cr; *c_out = -sr; return;
    case 2u: *s_out = -sr; *c_out = -cr; return;
    default: *s_out = -cr; *c_out = sr; return;
    }
}

static inline void stat_box_muller(uint32_t r0, uint32_t r1, float *z0,
                                   float *z1)
{
    float u0 = ((float)(r0 >> 8) + 0.5f) * 5.9604644775390625e-8f;
    float u1 = ((float)(r1 >> 8) + 0.5f) * 5.9604644775390625e-8f;
    float rad = sqrtf(-2.0f * stat_logf_exact(u0));
    float s, c;
    stat_sincos_turn(u1, &s, &c);
    *z0 = rad * c;
    *z1 = rad * s;
}

static inline float stat_mammen_val(uint32_t r)
{
    // p = (sqrt(5) + 1) / (2 * sqrt(5)) = 0.72360679774997897 -> threshold in [0, 2^32)
    // v_neg = -(sqrt(5) - 1) / 2 = -0.6180339887498949f
    // v_pos =  (sqrt(5) + 1) / 2 =  1.6180339887498949f
    const uint32_t thresh = 3107867164u;
    return r < thresh ? -0.6180339887498949f : 1.6180339887498949f;
}

// ---------------------------------------------------------------------------
// Dense Double-Precision Small SPD Cholesky & Inverse Diagonal Helpers
// ---------------------------------------------------------------------------

// Factors SPD matrix A[p*p] in place into lower-triangular L. Returns 1 on
// success, 0 if not positive-definite or non-finite.
static int chol_factor_d(double *A, uint32_t p)
{
    for (uint32_t i = 0u; i < p; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            double s = A[(size_t)i * p + j];
            if (!isfinite(s)) return 0;
            for (uint32_t k = 0u; k < j; k++) {
                s -= A[(size_t)i * p + k] * A[(size_t)j * p + k];
            }
            if (i == j) {
                if (!(s > 0.0) || !isfinite(s)) return 0;
                A[(size_t)i * p + i] = sqrt(s);
            } else {
                A[(size_t)i * p + j] = s / A[(size_t)j * p + j];
            }
        }
    }
    return 1;
}

// Solves L L^T x = b given lower-triangular factor L[p*p].
static void chol_solve_d(const double *L, const double *b, double *x,
                         uint32_t p)
{
    for (uint32_t i = 0u; i < p; i++) {
        double s = b[i];
        for (uint32_t k = 0u; k < i; k++) s -= L[(size_t)i * p + k] * x[k];
        x[i] = s / L[(size_t)i * p + i];
    }
    for (uint32_t ii = p; ii > 0u; ii--) {
        uint32_t i = ii - 1u;
        double s = x[i];
        for (uint32_t k = i + 1u; k < p; k++) s -= L[(size_t)k * p + i] * x[k];
        x[i] = s / L[(size_t)i * p + i];
    }
}

// Computes diag((L L^T)^{-1}) into inv_diag[p] using scratch col[p].
static void chol_inv_diag_d(const double *L, double *inv_diag, double *col,
                            uint32_t p)
{
    for (uint32_t j = 0u; j < p; j++) {
        for (uint32_t i = 0u; i < j; i++) col[i] = 0.0;
        col[j] = 1.0 / L[(size_t)j * p + j];
        double acc = col[j] * col[j];
        for (uint32_t i = j + 1u; i < p; i++) {
            double s = 0.0;
            for (uint32_t k = j; k < i; k++) s -= L[(size_t)i * p + k] * col[k];
            double v = s / L[(size_t)i * p + i];
            col[i] = v;
            acc += v * v;
        }
        inv_diag[j] = acc;
    }
}

// ---------------------------------------------------------------------------
// Default Constructors & Strict Parameter Validators (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_stat_glm_params bm_stat_glm_params_default(uint32_t n, uint32_t p,
                                              bm_stat_glm_family family)
{
    bm_stat_glm_params out;
    memset(&out, 0, sizeof out);
    out.n = n;
    out.p = p;
    out.family = family;
    out.max_iters = 25u;
    out.l2_penalty = 0.0f;
    out.tol = 1e-6f;
    return out;
}

bm_stat_enet_params bm_stat_enet_params_default(uint32_t n, uint32_t p,
                                                uint32_t n_lambdas,
                                                float alpha)
{
    bm_stat_enet_params out;
    memset(&out, 0, sizeof out);
    out.n = n;
    out.p = p;
    out.n_lambdas = n_lambdas;
    out.alpha = alpha;
    out.max_iters = 200u;
    out.tol = 1e-5f;
    return out;
}

bm_stat_cox_params bm_stat_cox_params_default(uint32_t n, uint32_t p,
                                              bm_stat_cox_ties ties)
{
    bm_stat_cox_params out;
    memset(&out, 0, sizeof out);
    out.n = n;
    out.p = p;
    out.ties = ties;
    out.max_iters = 25u;
    out.l2_penalty = 0.0f;
    out.tol = 1e-6f;
    return out;
}

bm_stat_kriging_params bm_stat_kriging_params_default(uint32_t n_obs,
                                                      uint32_t n_query,
                                                      uint32_t dim,
                                                      bm_stat_cov_model model)
{
    bm_stat_kriging_params out;
    memset(&out, 0, sizeof out);
    out.n_obs = n_obs;
    out.n_query = n_query;
    out.dim = dim;
    out.model = model;
    out.sill = 1.0f;
    out.range = 1.0f;
    out.nugget = 0.0f;
    return out;
}

bm_stat_lmm_params bm_stat_lmm_params_default(uint32_t batch, uint32_t n,
                                              uint32_t p,
                                              bm_stat_lmm_criterion criterion)
{
    bm_stat_lmm_params out;
    memset(&out, 0, sizeof out);
    out.batch = batch;
    out.n = n;
    out.p = p;
    out.criterion = criterion;
    out.grid_size = 32u;
    out.brent_iters = 16u;
    out.h2_min = 0.0f;
    out.h2_max = 0.999f;
    return out;
}

bm_stat_bootstrap_params
bm_stat_bootstrap_params_default(uint32_t n_boot, uint32_t n, uint32_t p,
                                 bm_stat_boot_kind kind)
{
    bm_stat_bootstrap_params out;
    memset(&out, 0, sizeof out);
    out.n_boot = n_boot;
    out.n = n;
    out.p = p;
    out.kind = kind;
    out.l2_penalty = 0.0f;
    out.ci_alpha = 0.05f;
    out.seed = 0x51A7B007ull;
    out.stream = 0ull;
    return out;
}

bm_status bm_stat_glm_params_check(const bm_stat_glm_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->l2_penalty) || !isfinite(p->tol)) return BM_ERR_NONFINITE;
    if (p->flags != 0u) return BM_ERR_ARG;
    if (p->family < BM_STAT_GLM_GAUSSIAN || p->family > BM_STAT_GLM_GAMMA) {
        return BM_ERR_RANGE;
    }
    if (p->n == 0u || p->p == 0u || p->p > BM_STAT_MAX_GLM_P ||
        p->max_iters > 200u || p->threads > BM_STAT_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->l2_penalty < 0.0f) return BM_ERR_RANGE;
    if (p->tol != 0.0f && (p->tol <= 0.0f || p->tol >= 1.0f)) {
        return BM_ERR_RANGE;
    }
    if (p->l2_penalty == 0.0f && p->p > p->n) return BM_ERR_RANGE;
    uint64_t x_bytes = (uint64_t)p->n * (uint64_t)p->p * sizeof(float);
    if (x_bytes > STAT_MAX_RAM_BYTES) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_stat_enet_params_check(const bm_stat_enet_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->alpha) || !isfinite(p->tol)) return BM_ERR_NONFINITE;
    if (p->flags != 0u) return BM_ERR_ARG;
    if (p->n == 0u || p->p == 0u || p->p > BM_STAT_MAX_ENET_P ||
        p->n_lambdas == 0u || p->n_lambdas > BM_STAT_MAX_ENET_L ||
        p->max_iters > 5000u || p->standardize > 1u ||
        p->threads > BM_STAT_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->alpha <= 0.0f || p->alpha > 1.0f) return BM_ERR_RANGE;
    if (p->tol != 0.0f && (p->tol <= 0.0f || p->tol >= 1.0f)) {
        return BM_ERR_RANGE;
    }
    uint64_t x_bytes = (uint64_t)p->n * (uint64_t)p->p * sizeof(float);
    if (x_bytes > STAT_MAX_RAM_BYTES) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_stat_cox_params_check(const bm_stat_cox_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->l2_penalty) || !isfinite(p->tol)) return BM_ERR_NONFINITE;
    if (p->flags != 0u) return BM_ERR_ARG;
    if (p->ties < BM_STAT_COX_BRESLOW || p->ties > BM_STAT_COX_EFRON) {
        return BM_ERR_RANGE;
    }
    if (p->n < 2u || p->p == 0u || p->p > BM_STAT_MAX_COX_P ||
        p->max_iters > 200u || p->threads > BM_STAT_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->l2_penalty < 0.0f) return BM_ERR_RANGE;
    if (p->tol != 0.0f && (p->tol <= 0.0f || p->tol >= 1.0f)) {
        return BM_ERR_RANGE;
    }
    uint64_t x_bytes = (uint64_t)p->n * (uint64_t)p->p * sizeof(float);
    if (x_bytes > STAT_MAX_RAM_BYTES) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_stat_kriging_params_check(const bm_stat_kriging_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->sill) || !isfinite(p->range) || !isfinite(p->nugget) ||
        !isfinite(p->vario_max_dist)) {
        return BM_ERR_NONFINITE;
    }
    if (p->flags != 0u) return BM_ERR_ARG;
    if (p->model < BM_STAT_COV_SPHERICAL || p->model > BM_STAT_COV_MATERN52) {
        return BM_ERR_RANGE;
    }
    if (p->n_obs < 2u || p->n_obs > BM_STAT_MAX_KRIG_N || p->n_query == 0u ||
        (p->dim != 2u && p->dim != 3u) || p->trend_order > 1u ||
        p->n_vario_bins > BM_STAT_MAX_KRIG_BINS ||
        p->threads > BM_STAT_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    uint32_t trend_p = p->trend_order == 0u ? 1u : (p->dim + 1u);
    if (p->n_obs < trend_p) return BM_ERR_RANGE;
    if (!(p->sill > 0.0f) || !(p->range > 0.0f) || p->nugget < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (p->vario_max_dist < 0.0f) return BM_ERR_RANGE;
    uint64_t k_bytes = (uint64_t)p->n_obs * (uint64_t)p->n_obs * sizeof(float);
    uint64_t q_bytes = (uint64_t)p->n_query * (uint64_t)p->dim * sizeof(float);
    if (k_bytes + q_bytes > STAT_MAX_RAM_BYTES) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_stat_lmm_params_check(const bm_stat_lmm_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->h2_min) || !isfinite(p->h2_max)) return BM_ERR_NONFINITE;
    if (p->flags != 0u) return BM_ERR_ARG;
    if (p->criterion < BM_STAT_LMM_REML || p->criterion > BM_STAT_LMM_ML) {
        return BM_ERR_RANGE;
    }
    if (p->batch == 0u || p->n < 2u || p->p == 0u || p->p > BM_STAT_MAX_LMM_P ||
        p->p >= p->n || p->threads > BM_STAT_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->grid_size != 0u &&
        (p->grid_size < 4u || p->grid_size > BM_STAT_MAX_LMM_GRID)) {
        return BM_ERR_RANGE;
    }
    if (p->brent_iters > 64u) return BM_ERR_RANGE;
    if (p->h2_min < 0.0f || p->h2_min >= 0.999f || p->h2_max <= p->h2_min ||
        p->h2_max > 0.9999f) {
        return BM_ERR_RANGE;
    }
    uint64_t y_bytes = (uint64_t)p->batch * (uint64_t)p->n * sizeof(float);
    uint64_t x_bytes = (uint64_t)p->n * (uint64_t)p->p * sizeof(float);
    if (y_bytes + x_bytes > STAT_MAX_RAM_BYTES) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_stat_bootstrap_params_check(const bm_stat_bootstrap_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->l2_penalty) || !isfinite(p->ci_alpha)) {
        return BM_ERR_NONFINITE;
    }
    if (p->flags != 0u) return BM_ERR_ARG;
    if (p->kind < BM_STAT_BOOT_RADEMACHER || p->kind > BM_STAT_BOOT_GAUSSIAN) {
        return BM_ERR_RANGE;
    }
    if (p->n_boot < 2u || p->n_boot > BM_STAT_MAX_BOOT_B || p->n < 2u ||
        p->p == 0u || p->p > BM_STAT_MAX_BOOT_P ||
        p->threads > BM_STAT_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->l2_penalty < 0.0f) return BM_ERR_RANGE;
    if (p->l2_penalty == 0.0f && p->p > p->n) return BM_ERR_RANGE;
    if (p->ci_alpha != 0.0f && (p->ci_alpha <= 0.0f || p->ci_alpha >= 0.5f)) {
        return BM_ERR_RANGE;
    }
    uint64_t x_bytes = (uint64_t)p->n * (uint64_t)p->p * sizeof(float);
    uint64_t b_bytes = (uint64_t)p->n_boot * (uint64_t)p->p * sizeof(float);
    if (x_bytes + b_bytes > STAT_MAX_RAM_BYTES) return BM_ERR_RANGE;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 1. Whole-Machine IRLS Generalized Linear Models (Gaussian/Logistic/Poisson/Gamma)
// ---------------------------------------------------------------------------

typedef struct glm_validate_ctx {
    const float *X, *y, *w, *off;
    uint32_t n, p;
    bm_stat_glm_family family;
    uint32_t parts;
    _Atomic uint32_t flags;
} glm_validate_ctx;

static void glm_validate_part(void *arg, uint32_t tid)
{
    glm_validate_ctx *c = (glm_validate_ctx *)arg;
    uint32_t i0 = (uint32_t)(((uint64_t)c->n * tid) / c->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)c->n * (tid + 1u)) / c->parts);
    uint32_t fl = 0u;
    const uint32_t p = c->p;
    for (uint32_t i = i0; i < i1; i++) {
        float yi = c->y[i];
        if (!isfinite(yi)) {
            fl |= STAT_ST_NONFINITE;
        } else {
            if (c->family == BM_STAT_GLM_LOGISTIC && (yi < 0.0f || yi > 1.0f)) {
                fl |= STAT_ST_RANGE;
            } else if (c->family == BM_STAT_GLM_POISSON && yi < 0.0f) {
                fl |= STAT_ST_RANGE;
            } else if (c->family == BM_STAT_GLM_GAMMA && !(yi > 0.0f)) {
                fl |= STAT_ST_RANGE;
            }
        }
        if (c->w != NULL) {
            float wi = c->w[i];
            if (!isfinite(wi)) fl |= STAT_ST_NONFINITE;
            else if (wi < 0.0f) fl |= STAT_ST_RANGE;
        }
        if (c->off != NULL) {
            if (!isfinite(c->off[i])) fl |= STAT_ST_NONFINITE;
        }
        const float *xi = c->X + (size_t)i * p;
        for (uint32_t j = 0u; j < p; j++) {
            if (!isfinite(xi[j])) {
                fl |= STAT_ST_NONFINITE;
                break;
            }
        }
    }
    if (fl != 0u) atomic_fetch_or_explicit(&c->flags, fl, memory_order_relaxed);
}

STAT_HIDDEN bm_status bm_stat_cpu_glm_validate_range(
    const float *X, const float *y, const float *weights, const float *offset,
    uint32_t i0, uint32_t i1, uint32_t p, bm_stat_glm_family family,
    uint32_t threads_req)
{
    uint32_t span = i1 > i0 ? (i1 - i0) : 0u;
    if (span == 0u) return BM_OK;
    uint32_t vparts = resolve_threads(threads_req, span, 4096u);
    glm_validate_ctx vc = {
        X + (size_t)i0 * p, y + i0, weights != NULL ? (weights + i0) : NULL,
        offset != NULL ? (offset + i0) : NULL, span, p, family, vparts, 0u};
    atomic_init(&vc.flags, 0u);
    if (vparts == 1u) glm_validate_part(&vc, 0u);
    else bm_sme_pool_run(glm_validate_part, &vc, vparts);
    return flags_to_status(atomic_load_explicit(&vc.flags, memory_order_relaxed));
}

static inline void glm_eval_obs(bm_stat_glm_family fam, double eta, double y,
                                double w, double *mu_o, double *s_o,
                                double *W_o, double *ll_o, double *dev_o,
                                int *bad)
{
    if (!isfinite(eta)) {
        *bad = 1;
        return;
    }
    double mu = 0.0, s = 0.0, W = 0.0, ll = 0.0, dev = 0.0;
    if (fam == BM_STAT_GLM_GAUSSIAN) {
        mu = eta;
        double r = y - mu;
        s = w * r;
        W = w;
        dev = w * r * r;
        ll = -0.5 * w * (r * r + STAT_LOG_2PI);
    } else if (fam == BM_STAT_GLM_LOGISTIC) {
        double ec = eta < -30.0 ? -30.0 : (eta > 30.0 ? 30.0 : eta);
        mu = sigmoid_d(eta);
        double muc = sigmoid_d(ec);
        s = w * (y - mu);
        double v = muc * (1.0 - muc);
        W = w * (v > 1e-12 ? v : 1e-12);
        double sp = softplus_d(eta);
        ll = w * (y * eta - sp);
        double sat = 0.0;
        if (y > 0.0 && y < 1.0) sat = y * log(y) + (1.0 - y) * log(1.0 - y);
        dev = 2.0 * w * (sat - (y * eta - sp));
        if (dev < 0.0) dev = 0.0;
    } else if (fam == BM_STAT_GLM_POISSON) {
        if (eta > 60.0) {
            *bad = 1;
            return;
        }
        mu = exp(eta);
        s = w * (y - mu);
        W = w * (mu > 1e-12 ? mu : 1e-12);
        ll = w * (y * eta - mu - lgamma(y + 1.0));
        double d = (y > 0.0 ? y * (log(y) - eta) : 0.0) - (y - mu);
        dev = 2.0 * w * (d > 0.0 ? d : 0.0);
    } else { // GAMMA (log link)
        if (eta > 60.0 || eta < -60.0) {
            *bad = 1;
            return;
        }
        mu = exp(eta);
        double r = y / mu;
        s = w * (r - 1.0);
        W = w;
        ll = -w * (r + eta);
        double d = (r - 1.0) - (log(y) - eta);
        dev = 2.0 * w * (d > 0.0 ? d : 0.0);
    }
    if (!isfinite(mu) || !isfinite(s) || !isfinite(W) || !isfinite(ll) ||
        !isfinite(dev)) {
        *bad = 1;
        return;
    }
    *mu_o = mu;
    *s_o = s;
    *W_o = W;
    *ll_o = ll;
    *dev_o = dev;
}

// Single-pass NEON-fused weighted Gram + score + deviance accumulation over
// observations [i0, i1). Used by both standalone CPU and concurrent HETERO.
typedef struct glm_accum_ctx {
    const float *X, *y, *w, *off;
    const float *beta_f;
    float *mu_out;
    uint32_t i0, i1, p;
    bm_stat_glm_family family;
    int need_gram;
    uint32_t parts;
    double *H_parts; // [parts * p * p]
    double *g_parts; // [parts * p]
    double *ll_parts;
    double *dev_parts;
    _Atomic uint32_t bad;
} glm_accum_ctx;

static void glm_accum_part(void *arg, uint32_t tid)
{
    glm_accum_ctx *c = (glm_accum_ctx *)arg;
    uint32_t span = c->i1 - c->i0;
    uint32_t a = c->i0 + (uint32_t)(((uint64_t)span * tid) / c->parts);
    uint32_t b = c->i0 + (uint32_t)(((uint64_t)span * (tid + 1u)) / c->parts);
    const uint32_t p = c->p;
    const float *bf = c->beta_f;
    double *H = c->need_gram ? (c->H_parts + (size_t)tid * p * p) : NULL;
    double *g = c->need_gram ? (c->g_parts + (size_t)tid * p) : NULL;
    if (H != NULL) memset(H, 0, (size_t)p * p * sizeof(double));
    if (g != NULL) memset(g, 0, (size_t)p * sizeof(double));
    double ll_sum = 0.0, dev_sum = 0.0;
    int local_bad = 0;

    // Row-blocked L1-hot accumulation (64 rows per tile)
    float Xw[64 * BM_STAT_MAX_GLM_P];
    float sbuf[64];
    const uint32_t BLK = 64u;
    for (uint32_t i_blk = a; i_blk < b && !local_bad; i_blk += BLK) {
        uint32_t nb = (b - i_blk) < BLK ? (b - i_blk) : BLK;
        for (uint32_t r = 0u; r < nb; r++) {
            uint32_t i = i_blk + r;
            const float *xi = c->X + (size_t)i * p;
            float32x4_t acc = vdupq_n_f32(0.0f);
            uint32_t j = 0u;
            for (; j + 4u <= p; j += 4u) {
                acc = vfmaq_f32(acc, vld1q_f32(xi + j), vld1q_f32(bf + j));
            }
            double eta = (double)vaddvq_f32(acc);
            for (; j < p; j++) eta += (double)xi[j] * (double)bf[j];
            if (c->off != NULL) eta += (double)c->off[i];
            double wi = c->w != NULL ? (double)c->w[i] : 1.0;
            double mu = 0.0, s = 0.0, W = 0.0, ll = 0.0, dev = 0.0;
            glm_eval_obs(c->family, eta, (double)c->y[i], wi, &mu, &s, &W, &ll,
                         &dev, &local_bad);
            if (local_bad) break;
            ll_sum += ll;
            dev_sum += dev;
            if (c->mu_out != NULL) c->mu_out[i] = (float)mu;
            if (c->need_gram) {
                sbuf[r] = (float)s;
                float sw = (float)sqrt(W);
                float32x4_t vsw = vdupq_n_f32(sw);
                float *dst = Xw + (size_t)r * p;
                uint32_t k = 0u;
                for (; k + 4u <= p; k += 4u) {
                    vst1q_f32(dst + k, vmulq_f32(vld1q_f32(xi + k), vsw));
                }
                for (; k < p; k++) dst[k] = xi[k] * sw;
            }
        }
        if (local_bad || !c->need_gram) continue;
        // Accumulate score g += X^T s
        for (uint32_t r = 0u; r < nb; r++) {
            const float *xi = c->X + (size_t)(i_blk + r) * p;
            double sr = (double)sbuf[r];
            for (uint32_t j = 0u; j < p; j++) g[j] += sr * (double)xi[j];
        }
        // Accumulate lower triangle of H += Xw^T Xw using 4-row NEON outer products
        for (uint32_t u = 0u; u < p; u++) {
            double *Hu = H + (size_t)u * p;
            uint32_t v = 0u;
            for (; v + 4u <= u + 1u; v += 4u) {
                float32x4_t a0 = vdupq_n_f32(0.0f);
                for (uint32_t r = 0u; r < nb; r++) {
                    const float *xr = Xw + (size_t)r * p;
                    a0 = vfmaq_f32(a0, vdupq_n_f32(xr[u]), vld1q_f32(xr + v));
                }
                float tmp[4];
                vst1q_f32(tmp, a0);
                Hu[v + 0u] += (double)tmp[0];
                Hu[v + 1u] += (double)tmp[1];
                Hu[v + 2u] += (double)tmp[2];
                Hu[v + 3u] += (double)tmp[3];
            }
            for (; v <= u; v++) {
                float s0 = 0.0f;
                for (uint32_t r = 0u; r < nb; r++) {
                    const float *xr = Xw + (size_t)r * p;
                    s0 = fmaf(xr[u], xr[v], s0);
                }
                Hu[v] += (double)s0;
            }
        }
    }
    c->ll_parts[tid] = ll_sum;
    c->dev_parts[tid] = dev_sum;
    if (local_bad) atomic_store_explicit(&c->bad, 1u, memory_order_relaxed);
}

static inline uint32_t float_to_asc_key(float f)
{
    uint32_t u = (f == 0.0f) ? 0u : stat_f32_to_bits(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

static void radix_sort_floats_asc(float *a, float *tmp, uint32_t n)
{
    if (n <= 1u) return;
    float *src = a, *dst = tmp;
    for (uint32_t shift = 0u; shift < 32u; shift += 8u) {
        uint32_t cnt[256];
        memset(cnt, 0, sizeof cnt);
        for (uint32_t i = 0u; i < n; i++) {
            cnt[(float_to_asc_key(src[i]) >> shift) & 0xFFu]++;
        }
        uint32_t acc = 0u;
        for (uint32_t b = 0u; b < 256u; b++) {
            uint32_t c = cnt[b];
            cnt[b] = acc;
            acc += c;
        }
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t bk = (float_to_asc_key(src[i]) >> shift) & 0xFFu;
            dst[cnt[bk]++] = src[i];
        }
        float *sw = src;
        src = dst;
        dst = sw;
    }
}

typedef struct glm_sme_panel_ctx {
    const float *X, *y, *w, *off, *beta_f;
    float *Xw, *XwT, *mu_out;
    uint32_t pos, nb, p, parts;
    bm_stat_glm_family family;
    double *g_parts, *ll_parts, *dev_parts;
    _Atomic uint32_t bad;
} glm_sme_panel_ctx;

static void glm_sme_panel_part(void *arg, uint32_t tid)
{
    glm_sme_panel_ctx *c = (glm_sme_panel_ctx *)arg;
    uint32_t r0 = (uint32_t)(((uint64_t)c->nb * tid) / c->parts);
    uint32_t r1 = (uint32_t)(((uint64_t)c->nb * (tid + 1u)) / c->parts);
    const uint32_t p = c->p, nb = c->nb;
    const float *bf = c->beta_f;
    float gf[BM_STAT_MAX_GLM_P];
    memset(gf, 0, (size_t)p * sizeof(float));
    double ll_s = 0.0, dev_s = 0.0;
    int bad = 0;

    uint32_t r = r0;
    // 4-row cache-friendly NEON weighting + 4x4 vtrnq_f32 transpose into XwT (zero L1 thrash!)
    for (; r + 4u <= r1 && !bad; r += 4u) {
        const float *xptrs[4];
        float sw4[4], sc4[4];
        for (uint32_t q = 0u; q < 4u; q++) {
            uint32_t i = c->pos + r + q;
            const float *xi = c->X + (size_t)i * p;
            xptrs[q] = xi;
            float32x4_t acc = vdupq_n_f32(0.0f);
            uint32_t j = 0u;
            for (; j + 4u <= p; j += 4u) {
                acc = vfmaq_f32(acc, vld1q_f32(xi + j), vld1q_f32(bf + j));
            }
            double eta = (double)vaddvq_f32(acc);
            for (; j < p; j++) eta += (double)xi[j] * (double)bf[j];
            if (c->off != NULL) eta += (double)c->off[i];
            double wi = c->w != NULL ? (double)c->w[i] : 1.0;
            double mu = 0.0, s = 0.0, W = 0.0, ll = 0.0, dev = 0.0;
            glm_eval_obs(c->family, eta, (double)c->y[i], wi, &mu, &s, &W, &ll,
                         &dev, &bad);
            if (bad) break;
            ll_s += ll;
            dev_s += dev;
            if (c->mu_out != NULL) c->mu_out[i] = (float)mu;
            sw4[q] = (float)sqrt(W);
            sc4[q] = (float)s;
        }
        if (bad) break;
        float *xw0 = c->Xw + (size_t)(r + 0u) * p;
        float *xw1 = c->Xw + (size_t)(r + 1u) * p;
        float *xw2 = c->Xw + (size_t)(r + 2u) * p;
        float *xw3 = c->Xw + (size_t)(r + 3u) * p;
        float32x4_t vsw0 = vdupq_n_f32(sw4[0]), vsw1 = vdupq_n_f32(sw4[1]);
        float32x4_t vsw2 = vdupq_n_f32(sw4[2]), vsw3 = vdupq_n_f32(sw4[3]);
        float32x4_t vsc0 = vdupq_n_f32(sc4[0]), vsc1 = vdupq_n_f32(sc4[1]);
        float32x4_t vsc2 = vdupq_n_f32(sc4[2]), vsc3 = vdupq_n_f32(sc4[3]);
        uint32_t k = 0u;
        for (; k + 4u <= p; k += 4u) {
            float32x4_t a0 = vld1q_f32(xptrs[0] + k);
            float32x4_t a1 = vld1q_f32(xptrs[1] + k);
            float32x4_t a2 = vld1q_f32(xptrs[2] + k);
            float32x4_t a3 = vld1q_f32(xptrs[3] + k);
            float32x4_t gk = vld1q_f32(gf + k);
            gk = vfmaq_f32(gk, vsc0, a0);
            gk = vfmaq_f32(gk, vsc1, a1);
            gk = vfmaq_f32(gk, vsc2, a2);
            gk = vfmaq_f32(gk, vsc3, a3);
            vst1q_f32(gf + k, gk);
            float32x4_t w0 = vmulq_f32(a0, vsw0);
            float32x4_t w1 = vmulq_f32(a1, vsw1);
            float32x4_t w2 = vmulq_f32(a2, vsw2);
            float32x4_t w3 = vmulq_f32(a3, vsw3);
            vst1q_f32(xw0 + k, w0);
            vst1q_f32(xw1 + k, w1);
            vst1q_f32(xw2 + k, w2);
            vst1q_f32(xw3 + k, w3);
            float32x4x2_t t01 = vtrnq_f32(w0, w1);
            float32x4x2_t t23 = vtrnq_f32(w2, w3);
            vst1q_f32(c->XwT + (size_t)(k + 0u) * nb + r,
                      vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0])));
            vst1q_f32(c->XwT + (size_t)(k + 1u) * nb + r,
                      vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1])));
            vst1q_f32(c->XwT + (size_t)(k + 2u) * nb + r,
                      vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0])));
            vst1q_f32(c->XwT + (size_t)(k + 3u) * nb + r,
                      vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1])));
        }
        for (; k < p; k++) {
            float x0 = xptrs[0][k], x1 = xptrs[1][k], x2 = xptrs[2][k], x3 = xptrs[3][k];
            gf[k] = fmaf(sc4[3], x3, fmaf(sc4[2], x2, fmaf(sc4[1], x1, fmaf(sc4[0], x0, gf[k]))));
            xw0[k] = x0 * sw4[0]; xw1[k] = x1 * sw4[1]; xw2[k] = x2 * sw4[2]; xw3[k] = x3 * sw4[3];
            c->XwT[(size_t)k * nb + r + 0u] = xw0[k];
            c->XwT[(size_t)k * nb + r + 1u] = xw1[k];
            c->XwT[(size_t)k * nb + r + 2u] = xw2[k];
            c->XwT[(size_t)k * nb + r + 3u] = xw3[k];
        }
    }
    for (; r < r1 && !bad; r++) {
        uint32_t i = c->pos + r;
        const float *xi = c->X + (size_t)i * p;
        float32x4_t acc = vdupq_n_f32(0.0f);
        uint32_t j = 0u;
        for (; j + 4u <= p; j += 4u) {
            acc = vfmaq_f32(acc, vld1q_f32(xi + j), vld1q_f32(bf + j));
        }
        double eta = (double)vaddvq_f32(acc);
        for (; j < p; j++) eta += (double)xi[j] * (double)bf[j];
        if (c->off != NULL) eta += (double)c->off[i];
        double wi = c->w != NULL ? (double)c->w[i] : 1.0;
        double mu = 0.0, s = 0.0, W = 0.0, ll = 0.0, dev = 0.0;
        glm_eval_obs(c->family, eta, (double)c->y[i], wi, &mu, &s, &W, &ll,
                     &dev, &bad);
        if (bad) break;
        ll_s += ll;
        dev_s += dev;
        if (c->mu_out != NULL) c->mu_out[i] = (float)mu;
        float sw = (float)sqrt(W), sf = (float)s;
        float *xwr = c->Xw + (size_t)r * p;
        for (uint32_t k = 0u; k < p; k++) {
            float xk = xi[k];
            gf[k] = fmaf(sf, xk, gf[k]);
            float v = xk * sw;
            xwr[k] = v;
            c->XwT[(size_t)k * nb + r] = v;
        }
    }
    double *g = c->g_parts + (size_t)tid * p;
    for (uint32_t k = 0u; k < p; k++) g[k] += (double)gf[k];
    c->ll_parts[tid] += ll_s;
    c->dev_parts[tid] += dev_s;
    if (bad) atomic_store_explicit(&c->bad, 1u, memory_order_relaxed);
}

STAT_HIDDEN bm_status bm_stat_cpu_glm_partial_range(
    const float *X, const float *y, const float *weights, const float *offset,
    const float *beta_f, float *mu_out, uint32_t i0, uint32_t i1, uint32_t p,
    bm_stat_glm_family family, int need_gram, uint32_t threads_req,
    double *H_out, double *g_out, double *ll_out, double *dev_out)
{
    uint32_t span = i1 > i0 ? (i1 - i0) : 0u;
    if (span == 0u) {
        if (need_gram) {
            memset(H_out, 0, (size_t)p * p * sizeof(double));
            memset(g_out, 0, (size_t)p * sizeof(double));
        }
        *ll_out = 0.0;
        *dev_out = 0.0;
        return BM_OK;
    }
    // SME2-accelerated panel path for large (N, P) IRLS Gram matrices
    if (need_gram && bm_sme_present() && p >= 32u && span >= 1024u &&
        (threads_req == 0u || threads_req >= 2u)) {
        const uint32_t nb_cap = span < 1024u ? span : 1024u;
        uint32_t parts = resolve_threads(threads_req, nb_cap, 128u);
        int pslot = -1;
        size_t f_bytes =
            ((size_t)2u * nb_cap * p + (size_t)p * p) * sizeof(float);
        size_t d_off = (f_bytes + 7u) & ~(size_t)7u;
        size_t d_bytes = ((size_t)parts * p + 2u * parts) * sizeof(double);
        uint8_t *pws = (uint8_t *)stat_scratch_alloc(d_off + d_bytes, &pslot);
        if (pws == NULL) return BM_ERR_MEMORY;
        float *Xw = (float *)pws;
        float *XwT = Xw + (size_t)nb_cap * p;
        float *Htmp = XwT + (size_t)nb_cap * p;
        double *g_parts = (double *)(pws + d_off);
        double *ll_parts = g_parts + (size_t)parts * p;
        double *dev_parts = ll_parts + parts;
        memset(g_parts, 0, d_bytes);
        memset(H_out, 0, (size_t)p * p * sizeof(double));
        uint32_t sme_thr = threads_req == 0u ? 0u : threads_req;

        for (uint32_t pos = i0; pos < i1; pos += nb_cap) {
            uint32_t nb = (i1 - pos) < nb_cap ? (i1 - pos) : nb_cap;
            uint32_t pp = parts < nb ? parts : nb;
            glm_sme_panel_ctx pc = {X, y, weights, offset, beta_f, Xw, XwT,
                                    mu_out, pos, nb, p, pp, family, g_parts,
                                    ll_parts, dev_parts, 0u};
            atomic_init(&pc.bad, 0u);
            if (pp == 1u) glm_sme_panel_part(&pc, 0u);
            else bm_sme_pool_run(glm_sme_panel_part, &pc, pp);
            if (atomic_load_explicit(&pc.bad, memory_order_relaxed) != 0u) {
                stat_scratch_free(pws, pslot);
                return BM_ERR_NONFINITE;
            }
            bm_status sst = bm_sme_sgemm(p, p, nb, XwT, Xw, Htmp, sme_thr);
            if (sst != BM_OK) {
                stat_scratch_free(pws, pslot);
                return sst;
            }
            size_t tot_pp = (size_t)p * p;
            for (size_t k = 0u; k < tot_pp; k++) H_out[k] += (double)Htmp[k];
        }
        double ll = 0.0, dev = 0.0;
        memset(g_out, 0, (size_t)p * sizeof(double));
        for (uint32_t t = 0u; t < parts; t++) {
            ll += ll_parts[t];
            dev += dev_parts[t];
            const double *gt = g_parts + (size_t)t * p;
            for (uint32_t j = 0u; j < p; j++) g_out[j] += gt[j];
        }
        // Symmetrize H_out explicitly
        for (uint32_t u = 0u; u < p; u++) {
            for (uint32_t v = 0u; v < u; v++) {
                double m = 0.5 * (H_out[(size_t)u * p + v] + H_out[(size_t)v * p + u]);
                H_out[(size_t)u * p + v] = m;
                H_out[(size_t)v * p + u] = m;
            }
        }
        *ll_out = ll;
        *dev_out = dev;
        stat_scratch_free(pws, pslot);
        return BM_OK;
    }
    uint32_t parts = resolve_threads(threads_req, span, 256u);
    size_t h_elems = need_gram ? (size_t)parts * p * p : 1u;
    size_t g_elems = need_gram ? (size_t)parts * p : 1u;
    size_t tot_bytes = (h_elems + g_elems + 2u * parts) * sizeof(double);
    int slot = -1;
    double *ws = (double *)stat_scratch_alloc(tot_bytes, &slot);
    if (ws == NULL) return BM_ERR_MEMORY;
    double *H_parts = ws;
    double *g_parts = H_parts + h_elems;
    double *ll_parts = g_parts + g_elems;
    double *dev_parts = ll_parts + parts;

    glm_accum_ctx ac;
    memset(&ac, 0, sizeof ac);
    ac.X = X;
    ac.y = y;
    ac.w = weights;
    ac.off = offset;
    ac.beta_f = beta_f;
    ac.mu_out = mu_out;
    ac.i0 = i0;
    ac.i1 = i1;
    ac.p = p;
    ac.family = family;
    ac.need_gram = need_gram;
    ac.parts = parts;
    ac.H_parts = H_parts;
    ac.g_parts = g_parts;
    ac.ll_parts = ll_parts;
    ac.dev_parts = dev_parts;
    atomic_init(&ac.bad, 0u);

    if (parts == 1u) glm_accum_part(&ac, 0u);
    else bm_sme_pool_run(glm_accum_part, &ac, parts);

    if (atomic_load_explicit(&ac.bad, memory_order_relaxed) != 0u) {
        stat_scratch_free(ws, slot);
        return BM_ERR_NONFINITE;
    }
    double ll = 0.0, dev = 0.0;
    for (uint32_t t = 0u; t < parts; t++) {
        ll += ll_parts[t];
        dev += dev_parts[t];
    }
    if (need_gram) {
        memset(H_out, 0, (size_t)p * p * sizeof(double));
        memset(g_out, 0, (size_t)p * sizeof(double));
        for (uint32_t t = 0u; t < parts; t++) {
            const double *Ht = H_parts + (size_t)t * p * p;
            const double *gt = g_parts + (size_t)t * p;
            for (uint32_t j = 0u; j < p; j++) g_out[j] += gt[j];
            for (uint32_t u = 0u; u < p; u++) {
                for (uint32_t v = 0u; v <= u; v++) {
                    H_out[(size_t)u * p + v] += Ht[(size_t)u * p + v];
                }
            }
        }
        for (uint32_t u = 0u; u < p; u++) {
            for (uint32_t v = 0u; v < u; v++) {
                H_out[(size_t)v * p + u] = H_out[(size_t)u * p + v];
            }
        }
    }
    *ll_out = ll;
    *dev_out = dev;
    stat_scratch_free(ws, slot);
    return BM_OK;
}

bm_status bm_cpu_stat_glm_fit_f32(const float *X, const float *y,
                                  const float *weights, const float *offset,
                                  float *beta_out, float *se_out, float *z_out,
                                  float *mu_out, float *metrics_out,
                                  const bm_stat_glm_params *params,
                                  bm_stat_info *info)
{
    bm_status st = bm_stat_glm_params_check(params);
    if (st != BM_OK) return st;
    if (X == NULL || y == NULL || beta_out == NULL) return BM_ERR_ARG;

    const uint32_t n = params->n, p = params->p;
    const stat_ptr_range outs[] = {
        {beta_out, (size_t)p * sizeof(float)},
        {se_out, se_out != NULL ? (size_t)p * sizeof(float) : 0u},
        {z_out, z_out != NULL ? (size_t)p * sizeof(float) : 0u},
        {mu_out, mu_out != NULL ? (size_t)n * sizeof(float) : 0u},
        {metrics_out, metrics_out != NULL ? 4u * sizeof(float) : 0u},
    };
    const stat_ptr_range ins[] = {
        {X, (size_t)n * p * sizeof(float)},
        {y, (size_t)n * sizeof(float)},
        {weights, weights != NULL ? (size_t)n * sizeof(float) : 0u},
        {offset, offset != NULL ? (size_t)n * sizeof(float) : 0u},
    };
    if (check_cpu_overlaps(outs, 5u, ins, 4u)) return BM_ERR_ARG;

    uint32_t vparts = resolve_threads(params->threads, n, 4096u);
    glm_validate_ctx vc = {X, y, weights, offset, n, p, params->family, vparts,
                           0u};
    atomic_init(&vc.flags, 0u);
    if (vparts == 1u) glm_validate_part(&vc, 0u);
    else bm_sme_pool_run(glm_validate_part, &vc, vparts);
    st = flags_to_status(atomic_load_explicit(&vc.flags, memory_order_relaxed));
    if (st != BM_OK) return st;

    const uint32_t max_iters = params->max_iters == 0u ? 25u : params->max_iters;
    const double tol = params->tol == 0.0f ? 1e-6 : (double)params->tol;
    const double lam = (double)params->l2_penalty;

    double beta[BM_STAT_MAX_GLM_P];
    double trial[BM_STAT_MAX_GLM_P];
    double step[BM_STAT_MAX_GLM_P];
    double g[BM_STAT_MAX_GLM_P];
    double inv_d[BM_STAT_MAX_GLM_P];
    double col[BM_STAT_MAX_GLM_P];
    float beta_f[BM_STAT_MAX_GLM_P];
    memset(beta, 0, (size_t)p * sizeof(double));
    memset(beta_f, 0, (size_t)p * sizeof(float));

    int hslot = -1;
    double *H = (double *)stat_scratch_alloc((size_t)p * p * sizeof(double),
                                             &hslot);
    if (H == NULL) return BM_ERR_MEMORY;

    double ll = 0.0, dev = 0.0;
    st = bm_stat_cpu_glm_partial_range(X, y, weights, offset, beta_f, NULL, 0u,
                                       n, p, params->family, 1, params->threads,
                                       H, g, &ll, &dev);
    if (st != BM_OK) {
        stat_scratch_free(H, hslot);
        return st;
    }
    double obj = 0.5 * dev;
    uint32_t it_used = 0u;

    for (uint32_t it = 0u; it < max_iters; it++) {
        for (uint32_t j = 0u; j < p; j++) {
            H[(size_t)j * p + j] += lam;
            g[j] -= lam * beta[j];
        }
        if (!chol_factor_d(H, p)) {
            stat_scratch_free(H, hslot);
            return BM_ERR_RANGE;
        }
        chol_solve_d(H, g, step, p);
        double max_step = 0.0, max_b = 1.0, max_g = 0.0;
        for (uint32_t j = 0u; j < p; j++) {
            if (!isfinite(step[j])) {
                stat_scratch_free(H, hslot);
                return BM_ERR_NONFINITE;
            }
            if (fabs(step[j]) > max_step) max_step = fabs(step[j]);
            if (fabs(beta[j]) > max_b) max_b = fabs(beta[j]);
            if (fabs(g[j]) > max_g) max_g = fabs(g[j]);
        }

        // Step-halving deviance guard ensuring monotone descent of penalized deviance
        double alpha = 1.0;
        double new_ll = ll, new_dev = dev, new_obj = obj;
        int accepted = 0;
        for (uint32_t ls = 0u; ls <= 16u; ls++) {
            double b2 = 0.0;
            for (uint32_t j = 0u; j < p; j++) {
                trial[j] = beta[j] + alpha * step[j];
                beta_f[j] = (float)trial[j];
                b2 += trial[j] * trial[j];
            }
            bm_status est = bm_stat_cpu_glm_partial_range(
                X, y, weights, offset, beta_f, NULL, 0u, n, p, params->family,
                0, params->threads, NULL, NULL, &new_ll, &new_dev);
            if (est == BM_OK) {
                new_obj = 0.5 * new_dev + 0.5 * lam * b2;
                if (isfinite(new_obj) &&
                    new_obj <= obj + 1e-6 * (1.0 + fabs(obj))) {
                    accepted = 1;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if (!accepted) {
            for (uint32_t j = 0u; j < p; j++) beta_f[j] = (float)beta[j];
            break;
        }
        for (uint32_t j = 0u; j < p; j++) {
            beta[j] = trial[j];
            beta_f[j] = (float)beta[j];
        }
        ll = new_ll;
        dev = new_dev;
        obj = new_obj;
        it_used = it + 1u;

        // Recompute Fisher matrix & score at updated beta
        st = bm_stat_cpu_glm_partial_range(X, y, weights, offset, beta_f, NULL,
                                           0u, n, p, params->family, 1,
                                           params->threads, H, g, &ll, &dev);
        if (st != BM_OK) {
            stat_scratch_free(H, hslot);
            return st;
        }
        double new_gmax = 0.0;
        for (uint32_t j = 0u; j < p; j++) {
            double gj = fabs(g[j] - lam * beta[j]);
            if (gj > new_gmax) new_gmax = gj;
        }
        if (params->family == BM_STAT_GLM_GAUSSIAN && alpha == 1.0) break;
        if (alpha * max_step <= tol * max_b && new_gmax / (double)n <= tol) {
            break;
        }
    }

    // Final Fisher information SE & Wald z at converged beta
    if (se_out != NULL || z_out != NULL) {
        for (uint32_t j = 0u; j < p; j++) H[(size_t)j * p + j] += lam;
        if (!chol_factor_d(H, p)) {
            stat_scratch_free(H, hslot);
            return BM_ERR_RANGE;
        }
        chol_inv_diag_d(H, inv_d, col, p);
    }
    if (mu_out != NULL) {
        double tmp_ll = 0.0, tmp_dev = 0.0;
        st = bm_stat_cpu_glm_partial_range(X, y, weights, offset, beta_f,
                                           mu_out, 0u, n, p, params->family, 0,
                                           params->threads, NULL, NULL, &tmp_ll,
                                           &tmp_dev);
        if (st != BM_OK) {
            stat_scratch_free(H, hslot);
            return st;
        }
    }

    double sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t j = 0u; j < p; j++) {
        float bj = (float)beta[j];
        if (!isfinite(bj)) {
            stat_scratch_free(H, hslot);
            return BM_ERR_NONFINITE;
        }
        beta_out[j] = bj;
        if (fabs((double)bj) > pk) pk = fabs((double)bj);
        ssq_add_d(&sc, &ss, (double)bj);
        if (se_out != NULL || z_out != NULL) {
            double se = sqrt(inv_d[j] > 0.0 ? inv_d[j] : 0.0);
            if (se_out != NULL) se_out[j] = (float)se;
            if (z_out != NULL) z_out[j] = se > 0.0 ? (float)(beta[j] / se) : 0.0f;
        }
    }
    double aic = -2.0 * ll + 2.0 * (double)p;
    if (metrics_out != NULL) {
        metrics_out[0] = (float)ll;
        metrics_out[1] = (float)dev;
        metrics_out[2] = (float)aic;
        metrics_out[3] = (float)it_used;
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = n;
        info->iterations = it_used;
        info->counts[0] = n;
        info->counts[1] = p;
        info->total_value = ll;
        info->aux_value = dev;
        info->output_rms = ssq_rms_d(sc, ss, p);
        info->output_peak = pk;
    }
    stat_scratch_free(H, hslot);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 2. Whole-Machine Strong-Rule Coordinate-Descent Lasso / Elastic-Net Path
// ---------------------------------------------------------------------------

typedef struct enet_val_ctx {
    const float *X, *y;
    uint32_t n, p, parts;
    _Atomic uint32_t flags;
} enet_val_ctx;

static void enet_val_part(void *arg, uint32_t tid)
{
    enet_val_ctx *c = (enet_val_ctx *)arg;
    uint32_t i0 = (uint32_t)(((uint64_t)c->n * tid) / c->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)c->n * (tid + 1u)) / c->parts);
    uint32_t fl = 0u;
    for (uint32_t i = i0; i < i1; i++) {
        if (!isfinite(c->y[i])) fl |= STAT_ST_NONFINITE;
        const float *xi = c->X + (size_t)i * c->p;
        for (uint32_t j = 0u; j < c->p; j++) {
            if (!isfinite(xi[j])) {
                fl |= STAT_ST_NONFINITE;
                break;
            }
        }
    }
    if (fl != 0u) atomic_fetch_or_explicit(&c->flags, fl, memory_order_relaxed);
}

typedef struct enet_gram_ctx {
    const float *X, *y;
    uint32_t i0, i1, p, parts;
    float *G_parts; // [parts * p * p]
    double *c_parts; // [parts * p]
    double *xm_parts; // [parts * p]
    double *ym_parts; // [parts]
    int need_means;
} enet_gram_ctx;

static void enet_gram_part(void *arg, uint32_t tid)
{
    enet_gram_ctx *c = (enet_gram_ctx *)arg;
    uint32_t span = c->i1 - c->i0;
    uint32_t a = c->i0 + (uint32_t)(((uint64_t)span * tid) / c->parts);
    uint32_t b = c->i0 + (uint32_t)(((uint64_t)span * (tid + 1u)) / c->parts);
    const uint32_t p = c->p;
    float *Gp = c->G_parts + (size_t)tid * p * p;
    double *cp = c->c_parts + (size_t)tid * p;
    double *xmp = c->need_means ? (c->xm_parts + (size_t)tid * p) : NULL;
    memset(Gp, 0, (size_t)p * p * sizeof(float));
    memset(cp, 0, (size_t)p * sizeof(double));
    if (xmp != NULL) memset(xmp, 0, (size_t)p * sizeof(double));
    double ym = 0.0;

    for (uint32_t i = a; i < b; i++) {
        const float *xi = c->X + (size_t)i * p;
        double yi = (double)c->y[i];
        ym += yi;
        for (uint32_t j = 0u; j < p; j++) {
            double xj = (double)xi[j];
            cp[j] += xj * yi;
            if (xmp != NULL) xmp[j] += xj;
        }
    }
    if (c->need_means) c->ym_parts[tid] = ym;

    // Tiled NEON lower-triangle X^T X accumulation
    const uint32_t RBLK = 64u;
    for (uint32_t i_blk = a; i_blk < b; i_blk += RBLK) {
        uint32_t nb = (b - i_blk) < RBLK ? (b - i_blk) : RBLK;
        for (uint32_t u = 0u; u < p; u++) {
            float *Gu = Gp + (size_t)u * p;
            uint32_t v = 0u;
            for (; v + 4u <= u + 1u; v += 4u) {
                float32x4_t acc = vld1q_f32(Gu + v);
                for (uint32_t r = 0u; r < nb; r++) {
                    const float *xr = c->X + (size_t)(i_blk + r) * p;
                    acc = vfmaq_f32(acc, vdupq_n_f32(xr[u]), vld1q_f32(xr + v));
                }
                vst1q_f32(Gu + v, acc);
            }
            for (; v <= u; v++) {
                float s0 = Gu[v];
                for (uint32_t r = 0u; r < nb; r++) {
                    const float *xr = c->X + (size_t)(i_blk + r) * p;
                    s0 = fmaf(xr[u], xr[v], s0);
                }
                Gu[v] = s0;
            }
        }
    }
}

typedef struct enet_fused_ctx {
    const float *X, *y;
    float *Xt; // [p * nb]
    uint32_t i0, nb, p, parts;
    int need_means;
    double *c_parts, *xm_parts, *ym_parts;
    _Atomic uint32_t bad;
} enet_fused_ctx;

// Fused 1-pass NEON 4x4 transpose + X^T y + sum(X) + sum(y) + finiteness check!
static void enet_fused_part(void *arg, uint32_t tid)
{
    enet_fused_ctx *c = (enet_fused_ctx *)arg;
    uint32_t r0 = (uint32_t)(((uint64_t)c->nb * tid) / c->parts);
    uint32_t r1 = (uint32_t)(((uint64_t)c->nb * (tid + 1u)) / c->parts);
    const uint32_t p = c->p, nb = c->nb;
    float cf[BM_STAT_MAX_ENET_P], xmf[BM_STAT_MAX_ENET_P];
    memset(cf, 0, (size_t)p * sizeof(float));
    if (c->need_means) memset(xmf, 0, (size_t)p * sizeof(float));
    double ym = 0.0;
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    uint32x4_t nf_acc = vdupq_n_u32(0u);
    uint32_t bd = 0u;
    uint32_t r = r0;
    for (; r + 4u <= r1; r += 4u) {
        const float *s0 = c->X + (size_t)(c->i0 + r + 0u) * p;
        const float *s1 = c->X + (size_t)(c->i0 + r + 1u) * p;
        const float *s2 = c->X + (size_t)(c->i0 + r + 2u) * p;
        const float *s3 = c->X + (size_t)(c->i0 + r + 3u) * p;
        float y0 = c->y[c->i0 + r + 0u], y1 = c->y[c->i0 + r + 1u];
        float y2 = c->y[c->i0 + r + 2u], y3 = c->y[c->i0 + r + 3u];
        if (!isfinite(y0) || !isfinite(y1) || !isfinite(y2) || !isfinite(y3)) bd = 1u;
        ym += (double)y0 + (double)y1 + (double)y2 + (double)y3;
        float32x4_t vy0 = vdupq_n_f32(y0), vy1 = vdupq_n_f32(y1);
        float32x4_t vy2 = vdupq_n_f32(y2), vy3 = vdupq_n_f32(y3);
        uint32_t j = 0u;
        if (c->need_means) {
            for (; j + 4u <= p; j += 4u) {
                float32x4_t a0 = vld1q_f32(s0 + j), a1 = vld1q_f32(s1 + j);
                float32x4_t a2 = vld1q_f32(s2 + j), a3 = vld1q_f32(s3 + j);
                nf_acc = vorrq_u32(nf_acc, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(a0), exp_mask), exp_mask));
                nf_acc = vorrq_u32(nf_acc, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(a1), exp_mask), exp_mask));
                nf_acc = vorrq_u32(nf_acc, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(a2), exp_mask), exp_mask));
                nf_acc = vorrq_u32(nf_acc, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(a3), exp_mask), exp_mask));
                float32x4_t cj = vld1q_f32(cf + j);
                cj = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(cj, a0, vy0), a1, vy1), a2, vy2), a3, vy3);
                vst1q_f32(cf + j, cj);
                float32x4_t xm = vaddq_f32(vld1q_f32(xmf + j),
                                           vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
                vst1q_f32(xmf + j, xm);
                float32x4x2_t t01 = vtrnq_f32(a0, a1);
                float32x4x2_t t23 = vtrnq_f32(a2, a3);
                vst1q_f32(c->Xt + (size_t)(j + 0u) * nb + r,
                          vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0])));
                vst1q_f32(c->Xt + (size_t)(j + 1u) * nb + r,
                          vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1])));
                vst1q_f32(c->Xt + (size_t)(j + 2u) * nb + r,
                          vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0])));
                vst1q_f32(c->Xt + (size_t)(j + 3u) * nb + r,
                          vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1])));
            }
        } else {
            for (; j + 4u <= p; j += 4u) {
                float32x4_t a0 = vld1q_f32(s0 + j), a1 = vld1q_f32(s1 + j);
                float32x4_t a2 = vld1q_f32(s2 + j), a3 = vld1q_f32(s3 + j);
                nf_acc = vorrq_u32(nf_acc, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(a0), exp_mask), exp_mask));
                nf_acc = vorrq_u32(nf_acc, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(a1), exp_mask), exp_mask));
                nf_acc = vorrq_u32(nf_acc, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(a2), exp_mask), exp_mask));
                nf_acc = vorrq_u32(nf_acc, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(a3), exp_mask), exp_mask));
                float32x4_t cj = vld1q_f32(cf + j);
                cj = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(cj, a0, vy0), a1, vy1), a2, vy2), a3, vy3);
                vst1q_f32(cf + j, cj);
                float32x4x2_t t01 = vtrnq_f32(a0, a1);
                float32x4x2_t t23 = vtrnq_f32(a2, a3);
                vst1q_f32(c->Xt + (size_t)(j + 0u) * nb + r,
                          vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0])));
                vst1q_f32(c->Xt + (size_t)(j + 1u) * nb + r,
                          vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1])));
                vst1q_f32(c->Xt + (size_t)(j + 2u) * nb + r,
                          vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0])));
                vst1q_f32(c->Xt + (size_t)(j + 3u) * nb + r,
                          vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1])));
            }
        }
        for (; j < p; j++) {
            float x0 = s0[j], x1 = s1[j], x2 = s2[j], x3 = s3[j];
            if (!isfinite(x0) || !isfinite(x1) || !isfinite(x2) || !isfinite(x3)) bd = 1u;
            cf[j] = fmaf(x3, y3, fmaf(x2, y2, fmaf(x1, y1, fmaf(x0, y0, cf[j]))));
            if (c->need_means) xmf[j] += x0 + x1 + x2 + x3;
            c->Xt[(size_t)j * nb + r + 0u] = x0;
            c->Xt[(size_t)j * nb + r + 1u] = x1;
            c->Xt[(size_t)j * nb + r + 2u] = x2;
            c->Xt[(size_t)j * nb + r + 3u] = x3;
        }
    }
    for (; r < r1; r++) {
        const float *src = c->X + (size_t)(c->i0 + r) * p;
        float yi = c->y[c->i0 + r];
        if (!isfinite(yi)) bd = 1u;
        ym += (double)yi;
        for (uint32_t j = 0u; j < p; j++) {
            float v = src[j];
            if (!isfinite(v)) bd = 1u;
            cf[j] = fmaf(v, yi, cf[j]);
            if (c->need_means) xmf[j] += v;
            c->Xt[(size_t)j * nb + r] = v;
        }
    }
    if (vmaxvq_u32(nf_acc) != 0u) bd = 1u;
    double *cp = c->c_parts + (size_t)tid * p;
    double *xmp = c->need_means ? (c->xm_parts + (size_t)tid * p) : NULL;
    for (uint32_t j = 0u; j < p; j++) {
        cp[j] += (double)cf[j];
        if (xmp != NULL) xmp[j] += (double)xmf[j];
    }
    if (c->need_means) c->ym_parts[tid] += ym;
    if (bd != 0u) atomic_store_explicit(&c->bad, 1u, memory_order_relaxed);
}

// Computes unnormalized G_out = X[i0:i1]^T X[i0:i1] (row-major p x p),
// c_out = X[i0:i1]^T y[i0:i1], and optional column sums xm_out / ym_out.
// Also validates finiteness of X[i0:i1], y[i0:i1] in the same pass!
STAT_HIDDEN bm_status bm_stat_cpu_enet_gram_range(
    const float *X, const float *y, uint32_t i0, uint32_t i1, uint32_t p,
    int need_means, uint32_t threads_req, float *G_out, double *c_out,
    double *xm_out, double *ym_out)
{
    uint32_t span = i1 > i0 ? (i1 - i0) : 0u;
    memset(G_out, 0, (size_t)p * p * sizeof(float));
    memset(c_out, 0, (size_t)p * sizeof(double));
    if (need_means) {
        memset(xm_out, 0, (size_t)p * sizeof(double));
        *ym_out = 0.0;
    }
    if (span == 0u) return BM_OK;

    // Fast path: baremetal SME2 SGEMM + single-pass fused transpose/vec/validate
    if (bm_sme_present() && p >= 64u && (uint64_t)span * p * p >= 4000000ull &&
        (threads_req == 0u || threads_req >= 2u)) {
        const uint32_t max_nb = 8192u;
        uint32_t nb_cap = span < max_nb ? span : max_nb;
        uint32_t tp_max = resolve_threads(threads_req, nb_cap, 256u);
        size_t f_bytes = ((size_t)p * nb_cap + (size_t)p * p) * sizeof(float);
        size_t d_off = (f_bytes + 7u) & ~(size_t)7u;
        size_t d_bytes = ((size_t)tp_max * p * (need_means ? 2u : 1u) + tp_max) * sizeof(double);
        int tslot = -1;
        uint8_t *tws = (uint8_t *)stat_scratch_alloc(d_off + d_bytes, &tslot);
        if (tws == NULL) return BM_ERR_MEMORY;
        float *Xt = (float *)tws;
        float *Gtmp = Xt + (size_t)p * nb_cap;
        double *c_parts = (double *)(tws + d_off);
        double *xm_parts = need_means ? (c_parts + (size_t)tp_max * p) : NULL;
        double *ym_parts = need_means ? (xm_parts + (size_t)tp_max * p)
                                      : (c_parts + (size_t)tp_max * p);
        memset(c_parts, 0, d_bytes);

        uint32_t sme_thr = threads_req == 0u ? 0u : threads_req;
        for (uint32_t pos = i0; pos < i1; pos += nb_cap) {
            uint32_t nb = (i1 - pos) < nb_cap ? (i1 - pos) : nb_cap;
            uint32_t tp = tp_max < nb ? tp_max : nb;
            enet_fused_ctx fc = {X, y, Xt, pos, nb, p, tp, need_means,
                                 c_parts, xm_parts, ym_parts, 0u};
            atomic_init(&fc.bad, 0u);
            if (tp == 1u) enet_fused_part(&fc, 0u);
            else bm_sme_pool_run(enet_fused_part, &fc, tp);
            if (atomic_load_explicit(&fc.bad, memory_order_relaxed) != 0u) {
                stat_scratch_free(tws, tslot);
                return BM_ERR_NONFINITE;
            }

            bm_status sst = bm_sme_sgemm(p, p, nb, Xt, X + (size_t)pos * p,
                                         Gtmp, sme_thr);
            if (sst != BM_OK) {
                stat_scratch_free(tws, tslot);
                return sst;
            }
            size_t pp = (size_t)p * p;
            size_t idx = 0u;
            for (; idx + 4u <= pp; idx += 4u) {
                vst1q_f32(G_out + idx,
                          vaddq_f32(vld1q_f32(G_out + idx),
                                    vld1q_f32(Gtmp + idx)));
            }
            for (; idx < pp; idx++) G_out[idx] += Gtmp[idx];
        }
        for (uint32_t t = 0u; t < tp_max; t++) {
            for (uint32_t j = 0u; j < p; j++) {
                c_out[j] += c_parts[(size_t)t * p + j];
                if (need_means) xm_out[j] += xm_parts[(size_t)t * p + j];
            }
            if (need_means) *ym_out += ym_parts[t];
        }
        stat_scratch_free(tws, tslot);
        return BM_OK;
    }

    // Validate finiteness in parallel across [i0, i1) for small/NEON path too
    for (uint32_t i = i0; i < i1; i++) {
        if (!isfinite(y[i])) return BM_ERR_NONFINITE;
        const float *xi = X + (size_t)i * p;
        for (uint32_t j = 0u; j < p; j++) if (!isfinite(xi[j])) return BM_ERR_NONFINITE;
    }

    uint32_t parts = resolve_threads(threads_req, span, 256u);
    int gslot = -1;
    size_t g_bytes = (size_t)parts * p * p * sizeof(float);
    size_t d_bytes =
        ((size_t)parts * p * (need_means ? 2u : 1u) + parts) * sizeof(double);
    size_t tot = ((g_bytes + 7u) & ~(size_t)7u) + d_bytes;
    uint8_t *ws = (uint8_t *)stat_scratch_alloc(tot, &gslot);
    if (ws == NULL) return BM_ERR_MEMORY;
    float *G_parts = (float *)ws;
    double *c_parts = (double *)(ws + ((g_bytes + 7u) & ~(size_t)7u));
    double *xm_parts = need_means ? (c_parts + (size_t)parts * p) : NULL;
    double *ym_parts =
        need_means ? (xm_parts + (size_t)parts * p) : (c_parts + (size_t)parts * p);

    enet_gram_ctx gc = {X, y, i0, i1, p, parts, G_parts, c_parts, xm_parts,
                        ym_parts, need_means};
    if (parts == 1u) enet_gram_part(&gc, 0u);
    else bm_sme_pool_run(enet_gram_part, &gc, parts);

    for (uint32_t t = 0u; t < parts; t++) {
        const float *Gt = G_parts + (size_t)t * p * p;
        for (uint32_t u = 0u; u < p; u++) {
            for (uint32_t v = 0u; v <= u; v++) {
                G_out[(size_t)u * p + v] += Gt[(size_t)u * p + v];
            }
        }
        for (uint32_t j = 0u; j < p; j++) {
            c_out[j] += c_parts[(size_t)t * p + j];
            if (need_means) xm_out[j] += xm_parts[(size_t)t * p + j];
        }
        if (need_means) *ym_out += ym_parts[t];
    }
    for (uint32_t u = 0u; u < p; u++) {
        for (uint32_t v = 0u; v < u; v++) {
            G_out[(size_t)v * p + u] = G_out[(size_t)u * p + v];
        }
    }
    stat_scratch_free(ws, gslot);
    return BM_OK;
}

static inline float soft_thresh_f(float z, float thr)
{
    if (z > thr) return z - thr;
    if (z < -thr) return z + thr;
    return 0.0f;
}

// Solves the complete L-lambda strong-rule covariance-update Coordinate Descent
// path from normalized G[p*p] and c[p], guaranteeing 100% full-feature KKT
// optimality at every lambda_l.
STAT_HIDDEN bm_status bm_stat_cpu_enet_cd_solve(
    const float *G, const float *c_vec, const float *lambdas,
    const float *x_mean, const float *x_std, float y_mean, uint32_t p,
    uint32_t L, float alpha, uint32_t max_iters, float tol, uint32_t standardize,
    float *beta_path_out, float *intercept_out, uint32_t *iters_out,
    uint32_t *max_it_out, double *ssq_sc_out, double *ssq_ss_out,
    double *peak_out, double *sum_out)
{
    int slot = -1;
    size_t bytes = ((size_t)p * 2u * sizeof(float)) +
                   ((size_t)p * 2u * sizeof(uint32_t)) + 64u;
    uint8_t *ws = (uint8_t *)stat_scratch_alloc(bytes, &slot);
    if (ws == NULL) return BM_ERR_MEMORY;
    float *beta = (float *)ws;
    float *grad = beta + p; // grad[j] = c_j - (G * beta)_j
    uint32_t *active = (uint32_t *)(grad + p);
    uint8_t *in_act = (uint8_t *)(active + p);

    memset(beta, 0, (size_t)p * sizeof(float));
    memcpy(grad, c_vec, (size_t)p * sizeof(float));
    memset(in_act, 0, p);
    uint32_t n_act = 0u;
    uint32_t max_it_seen = 0u;
    double sc = 0.0, ss = 0.0, pk = 0.0, bsum = 0.0;

    for (uint32_t l = 0u; l < L; l++) {
        const float lam = lambdas[l];
        const float l1 = lam * alpha;
        const float l2 = lam * (1.0f - alpha);

        // Tibshirani strong-rule warm-start screening (for non-increasing path)
        if (l > 0u && lam <= lambdas[l - 1u]) {
            float sr_thr = alpha * (2.0f * lam - lambdas[l - 1u]);
            if (sr_thr < 0.0f) sr_thr = 0.0f;
            for (uint32_t j = 0u; j < p; j++) {
                if (!in_act[j] && fabsf(grad[j]) >= sr_thr) {
                    in_act[j] = 1u;
                    active[n_act++] = j;
                }
            }
        } else {
            for (uint32_t j = 0u; j < p; j++) {
                if (!in_act[j] && fabsf(grad[j]) > l1) {
                    in_act[j] = 1u;
                    active[n_act++] = j;
                }
            }
        }

        uint32_t it_l = 0u;
        for (;;) {
            // Active-set cyclic coordinate descent
            while (it_l < max_iters) {
                float max_d = 0.0f;
                for (uint32_t idx = 0u; idx < n_act; idx++) {
                    uint32_t j = active[idx];
                    float g_jj = G[(size_t)j * p + j];
                    if (standardize && x_std[j] == 0.0f) continue;
                    float denom = g_jj + l2;
                    if (!(denom > 0.0f)) continue;
                    float old_b = beta[j];
                    float z = grad[j] + g_jj * old_b;
                    float new_b = soft_thresh_f(z, l1) / denom;
                    float delta = new_b - old_b;
                    if (delta != 0.0f) {
                        beta[j] = new_b;
                        float ad = fabsf(delta);
                        if (ad > max_d) max_d = ad;
                        const float *Gj = G + (size_t)j * p;
                        float32x4_t vd = vdupq_n_f32(-delta);
                        uint32_t k = 0u;
                        for (; k + 4u <= p; k += 4u) {
                            float32x4_t gk = vld1q_f32(grad + k);
                            gk = vfmaq_f32(gk, vd, vld1q_f32(Gj + k));
                            vst1q_f32(grad + k, gk);
                        }
                        for (; k < p; k++) grad[k] = fmaf(-delta, Gj[k], grad[k]);
                    }
                }
                it_l++;
                if (max_d <= tol) break;
            }

            // Recompute exact gradient grad = c - G * beta over active set to
            // eliminate floating-point drift before KKT verification.
            memcpy(grad, c_vec, (size_t)p * sizeof(float));
            for (uint32_t idx = 0u; idx < n_act; idx++) {
                uint32_t j = active[idx];
                float bj = beta[j];
                if (bj == 0.0f) continue;
                const float *Gj = G + (size_t)j * p;
                float32x4_t vb = vdupq_n_f32(-bj);
                uint32_t k = 0u;
                for (; k + 4u <= p; k += 4u) {
                    float32x4_t gk = vld1q_f32(grad + k);
                    gk = vfmaq_f32(gk, vb, vld1q_f32(Gj + k));
                    vst1q_f32(grad + k, gk);
                }
                for (; k < p; k++) grad[k] = fmaf(-bj, Gj[k], grad[k]);
            }

            // 100% full-feature KKT verification
            uint32_t viol = 0u;
            float kkt_tol = tol > 1e-5f ? tol : 1e-5f;
            for (uint32_t j = 0u; j < p; j++) {
                if (standardize && x_std[j] == 0.0f) continue;
                if (beta[j] == 0.0f) {
                    if (fabsf(grad[j]) > l1 + kkt_tol) {
                        if (!in_act[j]) {
                            in_act[j] = 1u;
                            active[n_act++] = j;
                        }
                        viol++;
                    }
                } else {
                    float sg = beta[j] > 0.0f ? 1.0f : -1.0f;
                    float res = fabsf(grad[j] - l2 * beta[j] - l1 * sg);
                    if (res > kkt_tol * (1.0f + fabsf(beta[j]))) viol++;
                }
            }
            if (viol == 0u || it_l >= max_iters) break;
        }

        if (it_l > max_it_seen) max_it_seen = it_l;
        if (iters_out != NULL) iters_out[l] = it_l;

        float *dst = beta_path_out + (size_t)l * p;
        double icpt = standardize ? (double)y_mean : 0.0;
        for (uint32_t j = 0u; j < p; j++) {
            float bj = beta[j];
            if (standardize) {
                bj = x_std[j] > 0.0f ? (bj / x_std[j]) : 0.0f;
                icpt -= (double)x_mean[j] * (double)bj;
            }
            if (!isfinite(bj)) {
                stat_scratch_free(ws, slot);
                return BM_ERR_NONFINITE;
            }
            dst[j] = bj;
            bsum += (double)bj;
            if (fabs((double)bj) > pk) pk = fabs((double)bj);
            ssq_add_d(&sc, &ss, (double)bj);
        }
        if (intercept_out != NULL) intercept_out[l] = (float)icpt;
    }

    if (max_it_out != NULL) *max_it_out = max_it_seen;
    if (ssq_sc_out != NULL) *ssq_sc_out = sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = ss;
    if (peak_out != NULL) *peak_out = pk;
    if (sum_out != NULL) *sum_out = bsum;
    stat_scratch_free(ws, slot);
    return BM_OK;
}

bm_status bm_cpu_stat_enet_path_f32(const float *X, const float *y,
                                    const float *lambdas, float *beta_path_out,
                                    float *intercept_out, uint32_t *iters_out,
                                    const bm_stat_enet_params *params,
                                    bm_stat_info *info)
{
    bm_status st = bm_stat_enet_params_check(params);
    if (st != BM_OK) return st;
    if (X == NULL || y == NULL || lambdas == NULL || beta_path_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t n = params->n, p = params->p, L = params->n_lambdas;
    const stat_ptr_range outs[] = {
        {beta_path_out, (size_t)L * p * sizeof(float)},
        {intercept_out, intercept_out != NULL ? (size_t)L * sizeof(float) : 0u},
        {iters_out, iters_out != NULL ? (size_t)L * sizeof(uint32_t) : 0u},
    };
    const stat_ptr_range ins[] = {
        {X, (size_t)n * p * sizeof(float)},
        {y, (size_t)n * sizeof(float)},
        {lambdas, (size_t)L * sizeof(float)},
    };
    if (check_cpu_overlaps(outs, 3u, ins, 3u)) return BM_ERR_ARG;

    // Validate finiteness first across lambdas and (X, y) (NONFINITE > RANGE)
    uint32_t lfl = 0u;
    for (uint32_t l = 0u; l < L; l++) {
        if (!isfinite(lambdas[l])) lfl |= STAT_ST_NONFINITE;
        else if (!(lambdas[l] > 0.0f)) lfl |= STAT_ST_RANGE;
    }
    uint32_t vparts = resolve_threads(params->threads, n, 4096u);
    enet_val_ctx vc = {X, y, n, p, vparts, 0u};
    atomic_init(&vc.flags, lfl);
    if (vparts == 1u) enet_val_part(&vc, 0u);
    else bm_sme_pool_run(enet_val_part, &vc, vparts);
    st = flags_to_status(atomic_load_explicit(&vc.flags, memory_order_relaxed));
    if (st != BM_OK) return st;

    int slot = -1;
    size_t g_bytes = (size_t)p * p * sizeof(float);
    size_t extra_f = (size_t)p * 3u * sizeof(float);
    size_t extra_d = (size_t)p * 2u * sizeof(double);
    size_t tot = ((g_bytes + extra_f + 7u) & ~(size_t)7u) + extra_d;
    uint8_t *ws = (uint8_t *)stat_scratch_alloc(tot, &slot);
    if (ws == NULL) return BM_ERR_MEMORY;
    float *G = (float *)ws;
    float *c_vec = G + (size_t)p * p;
    float *x_mean = c_vec + p;
    float *x_std = x_mean + p;
    double *c_d = (double *)(ws + ((g_bytes + extra_f + 7u) & ~(size_t)7u));
    double *xm_d = c_d + p;
    double ym_d = 0.0;

    st = bm_stat_cpu_enet_gram_range(X, y, 0u, n, p, params->standardize != 0u,
                                     params->threads, G, c_d, xm_d, &ym_d);
    if (st != BM_OK) {
        stat_scratch_free(ws, slot);
        return st;
    }

    const double inv_n = 1.0 / (double)n;
    float y_mean = (float)(ym_d * inv_n);
    if (params->standardize) {
        for (uint32_t j = 0u; j < p; j++) {
            double mj = xm_d[j] * inv_n;
            x_mean[j] = (float)mj;
            double var = (double)G[(size_t)j * p + j] * inv_n - mj * mj;
            x_std[j] = var > 1e-12 ? (float)sqrt(var) : 0.0f;
        }
        for (uint32_t u = 0u; u < p; u++) {
            double su = (double)x_std[u];
            double mu = (double)x_mean[u];
            c_vec[u] = su > 0.0 ? (float)((c_d[u] * inv_n - mu * y_mean) / su)
                                : 0.0f;
            for (uint32_t v = 0u; v <= u; v++) {
                double sv = (double)x_std[v];
                double mv = (double)x_mean[v];
                float val = 0.0f;
                if (su > 0.0 && sv > 0.0) {
                    val = (float)((((double)G[(size_t)u * p + v] * inv_n -
                                    mu * mv) /
                                   su) /
                                  sv);
                }
                G[(size_t)u * p + v] = val;
                G[(size_t)v * p + u] = val;
            }
        }
    } else {
        for (uint32_t j = 0u; j < p; j++) {
            x_mean[j] = 0.0f;
            x_std[j] = 1.0f;
            c_vec[j] = (float)(c_d[j] * inv_n);
        }
        size_t pp = (size_t)p * p;
        for (size_t k = 0u; k < pp; k++) G[k] = (float)((double)G[k] * inv_n);
    }

    const uint32_t max_iters =
        params->max_iters == 0u ? 200u : params->max_iters;
    const float tol = params->tol == 0.0f ? 1e-5f : params->tol;
    uint32_t max_it = 0u;
    double sc = 0.0, ss = 0.0, pk = 0.0, bsum = 0.0;
    st = bm_stat_cpu_enet_cd_solve(G, c_vec, lambdas, x_mean, x_std, y_mean, p,
                                   L, params->alpha, max_iters, tol,
                                   params->standardize, beta_path_out,
                                   intercept_out, iters_out, &max_it, &sc, &ss,
                                   &pk, &bsum);
    stat_scratch_free(ws, slot);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = n;
        info->iterations = max_it;
        info->counts[0] = n;
        info->counts[1] = p;
        info->counts[2] = L;
        info->total_value = bsum;
        info->aux_value = pk;
        info->output_rms = ssq_rms_d(sc, ss, (size_t)L * p);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 3. Whole-Machine Cox Proportional-Hazards Survival Analysis (Breslow / Efron)
// ---------------------------------------------------------------------------

typedef struct cox_rec {
    float time;
    uint32_t event;
    uint32_t orig_idx;
} cox_rec;

typedef struct cox_val_ctx {
    const float *X, *time;
    const uint32_t *event;
    uint32_t n, p, parts;
    _Atomic uint32_t flags;
    _Atomic uint32_t ev_cnt;
    double *xsum_parts; // [parts * p]
} cox_val_ctx;

static void cox_val_part(void *arg, uint32_t tid)
{
    cox_val_ctx *c = (cox_val_ctx *)arg;
    uint32_t i0 = (uint32_t)(((uint64_t)c->n * tid) / c->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)c->n * (tid + 1u)) / c->parts);
    uint32_t fl = 0u, ev = 0u;
    const uint32_t p = c->p;
    double *xs = c->xsum_parts + (size_t)tid * p;
    memset(xs, 0, (size_t)p * sizeof(double));
    for (uint32_t i = i0; i < i1; i++) {
        if (!isfinite(c->time[i])) fl |= STAT_ST_NONFINITE;
        if (c->event[i] > 1u) fl |= STAT_ST_RANGE;
        else ev += c->event[i];
        const float *xi = c->X + (size_t)i * p;
        for (uint32_t j = 0u; j < p; j++) {
            float v = xi[j];
            if (!isfinite(v)) fl |= STAT_ST_NONFINITE;
            else xs[j] += (double)v;
        }
    }
    if (fl != 0u) atomic_fetch_or_explicit(&c->flags, fl, memory_order_relaxed);
    if (ev != 0u) atomic_fetch_add_explicit(&c->ev_cnt, ev, memory_order_relaxed);
}

typedef struct cox_gather_ctx {
    const float *X;
    const cox_rec *recs;
    const float *xmean;
    float *Xc; // [n * p] sorted & centered
    uint32_t n, p, parts;
} cox_gather_ctx;

static void cox_gather_part(void *arg, uint32_t tid)
{
    cox_gather_ctx *c = (cox_gather_ctx *)arg;
    uint32_t i0 = (uint32_t)(((uint64_t)c->n * tid) / c->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)c->n * (tid + 1u)) / c->parts);
    const uint32_t p = c->p;
    for (uint32_t i = i0; i < i1; i++) {
        const float *src = c->X + (size_t)c->recs[i].orig_idx * p;
        float *dst = c->Xc + (size_t)i * p;
        uint32_t j = 0u;
        for (; j + 4u <= p; j += 4u) {
            vst1q_f32(dst + j,
                      vsubq_f32(vld1q_f32(src + j), vld1q_f32(c->xmean + j)));
        }
        for (; j < p; j++) dst[j] = src[j] - c->xmean[j];
    }
}

typedef struct cox_eta_ctx {
    const float *Xc, *beta_f;
    float *eta;
    uint32_t n, p, parts;
    double *emax_parts;
    _Atomic uint32_t bad;
} cox_eta_ctx;

static void cox_eta_part(void *arg, uint32_t tid)
{
    cox_eta_ctx *c = (cox_eta_ctx *)arg;
    uint32_t i0 = (uint32_t)(((uint64_t)c->n * tid) / c->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)c->n * (tid + 1u)) / c->parts);
    const uint32_t p = c->p;
    double emax = -DBL_MAX;
    for (uint32_t i = i0; i < i1; i++) {
        const float *xi = c->Xc + (size_t)i * p;
        float32x4_t acc = vdupq_n_f32(0.0f);
        uint32_t j = 0u;
        for (; j + 4u <= p; j += 4u) {
            acc = vfmaq_f32(acc, vld1q_f32(xi + j), vld1q_f32(c->beta_f + j));
        }
        double e = (double)vaddvq_f32(acc);
        for (; j < p; j++) e += (double)xi[j] * (double)c->beta_f[j];
        if (!isfinite(e)) {
            atomic_store_explicit(&c->bad, 1u, memory_order_relaxed);
            return;
        }
        c->eta[i] = (float)e;
        if (e > emax) emax = e;
    }
    c->emax_parts[tid] = emax;
}

typedef struct cox_wgram_ctx {
    const float *Xc;
    const float *weff;   // [n] non-negative effective weights
    const float *delta_s; // [n] (event - weff) for score
    uint32_t i0, i1, p, parts;
    double *H_parts; // [parts * p * p]
    double *g_parts; // [parts * p]
} cox_wgram_ctx;

static void cox_wgram_part(void *arg, uint32_t tid)
{
    cox_wgram_ctx *c = (cox_wgram_ctx *)arg;
    uint32_t span = c->i1 - c->i0;
    uint32_t a = c->i0 + (uint32_t)(((uint64_t)span * tid) / c->parts);
    uint32_t b = c->i0 + (uint32_t)(((uint64_t)span * (tid + 1u)) / c->parts);
    const uint32_t p = c->p;
    double *H = c->H_parts + (size_t)tid * p * p;
    double *g = c->g_parts + (size_t)tid * p;
    memset(H, 0, (size_t)p * p * sizeof(double));
    memset(g, 0, (size_t)p * sizeof(double));

    float Xw[64 * BM_STAT_MAX_COX_P];
    const uint32_t BLK = 64u;
    for (uint32_t i_blk = a; i_blk < b; i_blk += BLK) {
        uint32_t nb = (b - i_blk) < BLK ? (b - i_blk) : BLK;
        for (uint32_t r = 0u; r < nb; r++) {
            uint32_t i = i_blk + r;
            const float *xi = c->Xc + (size_t)i * p;
            double ds = (double)c->delta_s[i];
            for (uint32_t j = 0u; j < p; j++) g[j] += ds * (double)xi[j];
            float sw = sqrtf(c->weff[i] > 0.0f ? c->weff[i] : 0.0f);
            float32x4_t vsw = vdupq_n_f32(sw);
            float *dst = Xw + (size_t)r * p;
            uint32_t j = 0u;
            for (; j + 4u <= p; j += 4u) {
                vst1q_f32(dst + j, vmulq_f32(vld1q_f32(xi + j), vsw));
            }
            for (; j < p; j++) dst[j] = xi[j] * sw;
        }
        for (uint32_t u = 0u; u < p; u++) {
            double *Hu = H + (size_t)u * p;
            uint32_t v = 0u;
            for (; v + 4u <= u + 1u; v += 4u) {
                float32x4_t acc = vdupq_n_f32(0.0f);
                for (uint32_t r = 0u; r < nb; r++) {
                    const float *xr = Xw + (size_t)r * p;
                    acc = vfmaq_f32(acc, vdupq_n_f32(xr[u]), vld1q_f32(xr + v));
                }
                float tmp[4];
                vst1q_f32(tmp, acc);
                Hu[v + 0u] += (double)tmp[0];
                Hu[v + 1u] += (double)tmp[1];
                Hu[v + 2u] += (double)tmp[2];
                Hu[v + 3u] += (double)tmp[3];
            }
            for (; v <= u; v++) {
                float s0 = 0.0f;
                for (uint32_t r = 0u; r < nb; r++) {
                    const float *xr = Xw + (size_t)r * p;
                    s0 = fmaf(xr[u], xr[v], s0);
                }
                Hu[v] += (double)s0;
            }
        }
    }
}

typedef struct cox_sme_panel_ctx {
    const float *Xc, *weff, *delta_s;
    float *Xw, *XwT;
    uint32_t pos, nb, p, parts;
    double *g_parts;
} cox_sme_panel_ctx;

static void cox_sme_panel_part(void *arg, uint32_t tid)
{
    cox_sme_panel_ctx *c = (cox_sme_panel_ctx *)arg;
    uint32_t r0 = (uint32_t)(((uint64_t)c->nb * tid) / c->parts);
    uint32_t r1 = (uint32_t)(((uint64_t)c->nb * (tid + 1u)) / c->parts);
    const uint32_t p = c->p, nb = c->nb;
    float gf[BM_STAT_MAX_COX_P];
    memset(gf, 0, (size_t)p * sizeof(float));
    uint32_t r = r0;
    for (; r + 4u <= r1; r += 4u) {
        uint32_t i0 = c->pos + r;
        const float *x0 = c->Xc + (size_t)(i0 + 0u) * p;
        const float *x1 = c->Xc + (size_t)(i0 + 1u) * p;
        const float *x2 = c->Xc + (size_t)(i0 + 2u) * p;
        const float *x3 = c->Xc + (size_t)(i0 + 3u) * p;
        float sw0 = sqrtf(c->weff[i0 + 0u] > 0.0f ? c->weff[i0 + 0u] : 0.0f);
        float sw1 = sqrtf(c->weff[i0 + 1u] > 0.0f ? c->weff[i0 + 1u] : 0.0f);
        float sw2 = sqrtf(c->weff[i0 + 2u] > 0.0f ? c->weff[i0 + 2u] : 0.0f);
        float sw3 = sqrtf(c->weff[i0 + 3u] > 0.0f ? c->weff[i0 + 3u] : 0.0f);
        float32x4_t vsw0 = vdupq_n_f32(sw0), vsw1 = vdupq_n_f32(sw1);
        float32x4_t vsw2 = vdupq_n_f32(sw2), vsw3 = vdupq_n_f32(sw3);
        float32x4_t vd0 = vdupq_n_f32(c->delta_s[i0 + 0u]);
        float32x4_t vd1 = vdupq_n_f32(c->delta_s[i0 + 1u]);
        float32x4_t vd2 = vdupq_n_f32(c->delta_s[i0 + 2u]);
        float32x4_t vd3 = vdupq_n_f32(c->delta_s[i0 + 3u]);
        float *xw0 = c->Xw + (size_t)(r + 0u) * p;
        float *xw1 = c->Xw + (size_t)(r + 1u) * p;
        float *xw2 = c->Xw + (size_t)(r + 2u) * p;
        float *xw3 = c->Xw + (size_t)(r + 3u) * p;
        uint32_t k = 0u;
        for (; k + 4u <= p; k += 4u) {
            float32x4_t a0 = vld1q_f32(x0 + k), a1 = vld1q_f32(x1 + k);
            float32x4_t a2 = vld1q_f32(x2 + k), a3 = vld1q_f32(x3 + k);
            float32x4_t gk = vld1q_f32(gf + k);
            gk = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(gk, vd0, a0), vd1, a1), vd2, a2), vd3, a3);
            vst1q_f32(gf + k, gk);
            float32x4_t w0 = vmulq_f32(a0, vsw0), w1 = vmulq_f32(a1, vsw1);
            float32x4_t w2 = vmulq_f32(a2, vsw2), w3 = vmulq_f32(a3, vsw3);
            vst1q_f32(xw0 + k, w0); vst1q_f32(xw1 + k, w1);
            vst1q_f32(xw2 + k, w2); vst1q_f32(xw3 + k, w3);
            float32x4x2_t t01 = vtrnq_f32(w0, w1);
            float32x4x2_t t23 = vtrnq_f32(w2, w3);
            vst1q_f32(c->XwT + (size_t)(k + 0u) * nb + r,
                      vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0])));
            vst1q_f32(c->XwT + (size_t)(k + 1u) * nb + r,
                      vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1])));
            vst1q_f32(c->XwT + (size_t)(k + 2u) * nb + r,
                      vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0])));
            vst1q_f32(c->XwT + (size_t)(k + 3u) * nb + r,
                      vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1])));
        }
        for (; k < p; k++) {
            gf[k] = fmaf(c->delta_s[i0 + 3u], x3[k],
                         fmaf(c->delta_s[i0 + 2u], x2[k],
                              fmaf(c->delta_s[i0 + 1u], x1[k],
                                   fmaf(c->delta_s[i0 + 0u], x0[k], gf[k]))));
            xw0[k] = x0[k] * sw0; xw1[k] = x1[k] * sw1;
            xw2[k] = x2[k] * sw2; xw3[k] = x3[k] * sw3;
            c->XwT[(size_t)k * nb + r + 0u] = xw0[k];
            c->XwT[(size_t)k * nb + r + 1u] = xw1[k];
            c->XwT[(size_t)k * nb + r + 2u] = xw2[k];
            c->XwT[(size_t)k * nb + r + 3u] = xw3[k];
        }
    }
    for (; r < r1; r++) {
        uint32_t i = c->pos + r;
        const float *xi = c->Xc + (size_t)i * p;
        float ds = c->delta_s[i];
        float sw = sqrtf(c->weff[i] > 0.0f ? c->weff[i] : 0.0f);
        float *xwr = c->Xw + (size_t)r * p;
        for (uint32_t k = 0u; k < p; k++) {
            float xk = xi[k];
            gf[k] = fmaf(ds, xk, gf[k]);
            float v = xk * sw;
            xwr[k] = v;
            c->XwT[(size_t)k * nb + r] = v;
        }
    }
    double *g = c->g_parts + (size_t)tid * p;
    for (uint32_t k = 0u; k < p; k++) g[k] += (double)gf[k];
}

STAT_HIDDEN bm_status bm_stat_cpu_cox_wgram_range(
    const float *Xc, const float *weff, const float *delta_s, uint32_t i0,
    uint32_t i1, uint32_t p, uint32_t threads_req, double *H_out, double *g_out)
{
    uint32_t span = i1 > i0 ? (i1 - i0) : 0u;
    memset(H_out, 0, (size_t)p * p * sizeof(double));
    memset(g_out, 0, (size_t)p * sizeof(double));
    if (span == 0u) return BM_OK;
    // Dual-SME2 accelerated path for large (span, p) Cox weighted Gram
    if (bm_sme_present() && p >= 32u && span >= 512u &&
        (threads_req == 0u || threads_req >= 2u)) {
        const uint32_t nb_cap = span < 1024u ? span : 1024u;
        uint32_t parts = resolve_threads(threads_req, nb_cap, 128u);
        int pslot = -1;
        size_t f_bytes =
            ((size_t)2u * nb_cap * p + (size_t)p * p) * sizeof(float);
        size_t d_off = (f_bytes + 7u) & ~(size_t)7u;
        size_t d_bytes = (size_t)parts * p * sizeof(double);
        uint8_t *pws = (uint8_t *)stat_scratch_alloc(d_off + d_bytes, &pslot);
        if (pws == NULL) return BM_ERR_MEMORY;
        float *Xw = (float *)pws;
        float *XwT = Xw + (size_t)nb_cap * p;
        float *Htmp = XwT + (size_t)nb_cap * p;
        double *g_parts = (double *)(pws + d_off);
        memset(g_parts, 0, d_bytes);
        uint32_t sme_thr = threads_req == 0u ? 0u : threads_req;
        for (uint32_t pos = i0; pos < i1; pos += nb_cap) {
            uint32_t nb = (i1 - pos) < nb_cap ? (i1 - pos) : nb_cap;
            uint32_t pp = parts < nb ? parts : nb;
            cox_sme_panel_ctx pc = {Xc, weff, delta_s, Xw, XwT, pos, nb, p, pp,
                                    g_parts};
            if (pp == 1u) cox_sme_panel_part(&pc, 0u);
            else bm_sme_pool_run(cox_sme_panel_part, &pc, pp);
            bm_status sst = bm_sme_sgemm(p, p, nb, XwT, Xw, Htmp, sme_thr);
            if (sst != BM_OK) {
                stat_scratch_free(pws, pslot);
                return sst;
            }
            size_t tot_pp = (size_t)p * p;
            for (size_t k = 0u; k < tot_pp; k++) H_out[k] += (double)Htmp[k];
        }
        for (uint32_t t = 0u; t < parts; t++) {
            const double *gt = g_parts + (size_t)t * p;
            for (uint32_t j = 0u; j < p; j++) g_out[j] += gt[j];
        }
        for (uint32_t u = 0u; u < p; u++) {
            for (uint32_t v = 0u; v < u; v++) {
                double m = 0.5 * (H_out[(size_t)u * p + v] + H_out[(size_t)v * p + u]);
                H_out[(size_t)u * p + v] = m;
                H_out[(size_t)v * p + u] = m;
            }
        }
        stat_scratch_free(pws, pslot);
        return BM_OK;
    }
    uint32_t parts = resolve_threads(threads_req, span, 256u);
    int slot = -1;
    double *ws = (double *)stat_scratch_alloc(
        ((size_t)parts * p * p + (size_t)parts * p) * sizeof(double), &slot);
    if (ws == NULL) return BM_ERR_MEMORY;
    double *H_parts = ws;
    double *g_parts = ws + (size_t)parts * p * p;

    cox_wgram_ctx wc = {Xc, weff, delta_s, i0, i1, p, parts, H_parts, g_parts};
    if (parts == 1u) cox_wgram_part(&wc, 0u);
    else bm_sme_pool_run(cox_wgram_part, &wc, parts);

    for (uint32_t t = 0u; t < parts; t++) {
        const double *Ht = H_parts + (size_t)t * p * p;
        const double *gt = g_parts + (size_t)t * p;
        for (uint32_t j = 0u; j < p; j++) g_out[j] += gt[j];
        for (uint32_t u = 0u; u < p; u++) {
            for (uint32_t v = 0u; v <= u; v++) {
                H_out[(size_t)u * p + v] += Ht[(size_t)u * p + v];
            }
        }
    }
    for (uint32_t u = 0u; u < p; u++) {
        for (uint32_t v = 0u; v < u; v++) {
            H_out[(size_t)v * p + u] = H_out[(size_t)u * p + v];
        }
    }
    stat_scratch_free(ws, slot);
    return BM_OK;
}

typedef struct cox_sub_ctx {
    const float *Xc;
    const float *ew; // exp(eta - emax)
    const cox_rec *recs;
    const uint32_t *blk_a, *blk_b;
    const double *S0_blk, *D0_blk;
    const double *S1_blk; // [n_blocks * p]
    const double *D1_blk; // [n_blocks * p]
    uint32_t n_blocks, p, parts;
    bm_stat_cox_ties ties;
    double *H_parts; // [parts * p * p]
} cox_sub_ctx;

static void cox_sub_part(void *arg, uint32_t tid)
{
    cox_sub_ctx *c = (cox_sub_ctx *)arg;
    uint32_t m0 = (uint32_t)(((uint64_t)c->n_blocks * tid) / c->parts);
    uint32_t m1 = (uint32_t)(((uint64_t)c->n_blocks * (tid + 1u)) / c->parts);
    const uint32_t p = c->p;
    double *H = c->H_parts + (size_t)tid * p * p;
    memset(H, 0, (size_t)p * p * sizeof(double));
    for (uint32_t m = m0; m < m1; m++) {
        uint32_t a = c->blk_a[m], b = c->blk_b[m];
        uint32_t dm = 0u;
        for (uint32_t i = a; i < b; i++) dm += c->recs[i].event;
        if (dm == 0u) continue;
        double S0 = c->S0_blk[m], D0 = c->D0_blk[m];
        const double *s1_v = c->S1_blk + (size_t)m * p;
        const double *d1_v = c->D1_blk + (size_t)m * p;
        double css = 0.0, csd = 0.0, cdd = 0.0;
        if (c->ties == BM_STAT_COX_BRESLOW || dm == 1u) {
            double inv = 1.0 / S0;
            css = (double)dm * inv * inv;
        } else {
            for (uint32_t l = 0u; l < dm; l++) {
                double f = (double)l / (double)dm;
                double A0 = S0 - f * D0;
                double inv2 = 1.0 / (A0 * A0);
                css += inv2;
                csd += f * inv2;
                cdd += f * f * inv2;
            }
        }
        if (csd == 0.0 && cdd == 0.0) {
            for (uint32_t u = 0u; u < p; u++) {
                double su = css * s1_v[u];
                double *Hu = H + (size_t)u * p;
                for (uint32_t v = 0u; v <= u; v++) Hu[v] += su * s1_v[v];
            }
        } else {
            for (uint32_t u = 0u; u < p; u++) {
                double su = s1_v[u], du = d1_v[u];
                double *Hu = H + (size_t)u * p;
                for (uint32_t v = 0u; v <= u; v++) {
                    Hu[v] += css * su * s1_v[v] -
                             csd * (su * d1_v[v] + du * s1_v[v]) + cdd * du * d1_v[v];
                }
            }
        }
    }
}

// O(N log N) Fenwick tree for exact Harrell's C-index
typedef struct cox_eta_rank {
    float eta;
    uint32_t pos;
} cox_eta_rank;

static inline void bit_add(uint32_t *bit, uint32_t n, uint32_t idx, uint32_t v)
{
    for (uint32_t i = idx; i <= n; i += i & (~i + 1u)) bit[i] += v;
}

static inline uint32_t bit_sum(const uint32_t *bit, uint32_t idx)
{
    uint32_t s = 0u;
    for (uint32_t i = idx; i > 0u; i -= i & (~i + 1u)) s += bit[i];
    return s;
}

static void radix_sort_eta_ranks(cox_eta_rank *a, cox_eta_rank *tmp, uint32_t n)
{
    if (n <= 1u) return;
    cox_eta_rank *src = a, *dst = tmp;
    for (uint32_t shift = 0u; shift < 32u; shift += 8u) {
        uint32_t cnt[256];
        memset(cnt, 0, sizeof cnt);
        for (uint32_t i = 0u; i < n; i++) {
            cnt[(float_to_asc_key(src[i].eta) >> shift) & 0xFFu]++;
        }
        uint32_t acc = 0u;
        for (uint32_t b = 0u; b < 256u; b++) {
            uint32_t c = cnt[b];
            cnt[b] = acc;
            acc += c;
        }
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t bk = (float_to_asc_key(src[i].eta) >> shift) & 0xFFu;
            dst[cnt[bk]++] = src[i];
        }
        cox_eta_rank *sw = src;
        src = dst;
        dst = sw;
    }
}

static void radix_sort_cox_recs(cox_rec *recs, cox_rec *tmp, uint32_t n)
{
    if (n <= 1u) return;
    // Pass 0: stable partition by event ASC (censored 0 before event 1, preserving orig_idx ASC)
    uint32_t n0 = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        if (recs[i].event == 0u) n0++;
    }
    uint32_t p0 = 0u, p1 = n0;
    for (uint32_t i = 0u; i < n; i++) {
        if (recs[i].event == 0u) tmp[p0++] = recs[i];
        else tmp[p1++] = recs[i];
    }
    memcpy(recs, tmp, (size_t)n * sizeof(cox_rec));

    // Passes 1..4: stable 8-bit LSD radix sort by descending time key (~float_to_asc_key)
    cox_rec *src = recs, *dst = tmp;
    for (uint32_t shift = 0u; shift < 32u; shift += 8u) {
        uint32_t cnt[256];
        memset(cnt, 0, sizeof cnt);
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t k = ~float_to_asc_key(src[i].time);
            cnt[(k >> shift) & 0xFFu]++;
        }
        uint32_t acc = 0u;
        for (uint32_t b = 0u; b < 256u; b++) {
            uint32_t c = cnt[b];
            cnt[b] = acc;
            acc += c;
        }
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t k = ~float_to_asc_key(src[i].time);
            dst[cnt[(k >> shift) & 0xFFu]++] = src[i];
        }
        cox_rec *sw = src;
        src = dst;
        dst = sw;
    }
}

static double cox_compute_cindex(const cox_rec *recs, const float *eta,
                                 uint32_t n, const uint32_t *blk_a,
                                 const uint32_t *blk_b, uint32_t n_blocks)
{
    size_t er_b = ((size_t)n * 2u * sizeof(cox_eta_rank) + 7u) & ~(size_t)7u;
    size_t rk_b = ((size_t)n * sizeof(uint32_t) + 7u) & ~(size_t)7u;
    size_t bt_b = ((size_t)n + 1u) * sizeof(uint32_t);
    int cslot = -1;
    uint8_t *ws = (uint8_t *)stat_scratch_alloc(er_b + rk_b + bt_b, &cslot);
    if (ws == NULL) return 0.5;
    cox_eta_rank *er = (cox_eta_rank *)ws;
    uint32_t *rank = (uint32_t *)(ws + er_b);
    uint32_t *bit = (uint32_t *)(ws + er_b + rk_b);
    memset(bit, 0, bt_b);
    for (uint32_t i = 0u; i < n; i++) {
        er[i].eta = eta[i];
        er[i].pos = i;
    }
    radix_sort_eta_ranks(er, er + n, n);
    uint32_t r = 1u;
    for (uint32_t i = 0u; i < n; i++) {
        if (i > 0u && er[i].eta != er[i - 1u].eta) r++;
        rank[er[i].pos] = r;
    }
    uint32_t max_r = r;

    uint64_t comp = 0ull, conc = 0ull, tied = 0ull, inserted = 0ull;
    // Blocks are sorted descending by time: every already-inserted record has
    // t_j > tau_m. Within block m, censored records (event == 0) have t_j == tau_m
    // and are comparable with events (event == 1) in block m.
    for (uint32_t m = 0u; m < n_blocks; m++) {
        uint32_t a = blk_a[m], b = blk_b[m];
        // First insert censored records at tau_m
        for (uint32_t i = a; i < b; i++) {
            if (recs[i].event == 0u) {
                bit_add(bit, max_r, rank[i], 1u);
                inserted++;
            }
        }
        // Query all events at tau_m against all records with t_j > tau_m or (t_j == tau_m, censored)
        for (uint32_t i = a; i < b; i++) {
            if (recs[i].event != 0u) {
                uint32_t rk = rank[i];
                uint32_t le = bit_sum(bit, rk);
                uint32_t lt = rk > 1u ? bit_sum(bit, rk - 1u) : 0u;
                conc += (uint64_t)lt;
                tied += (uint64_t)(le - lt);
                comp += inserted;
            }
        }
        // Now insert events at tau_m for subsequent blocks (which have strictly smaller times)
        for (uint32_t i = a; i < b; i++) {
            if (recs[i].event != 0u) {
                bit_add(bit, max_r, rank[i], 1u);
                inserted++;
            }
        }
    }
    stat_scratch_free(ws, cslot);
    if (comp == 0ull) return 0.5;
    return ((double)conc + 0.5 * (double)tied) / (double)comp;
}

// Evaluates Cox partial log-likelihood, and when need_gh != 0 also fills
// weff[n], delta_s[n], s0/d0/s1/d1 block arrays for exact Newton step.
static bm_status cox_eval_state(
    const float *Xc, const cox_rec *recs, const uint32_t *blk_a,
    const uint32_t *blk_b, uint32_t n_blocks, uint32_t n, uint32_t p,
    bm_stat_cox_ties ties, const float *beta_f, int need_gh, uint32_t threads,
    float *eta, float *ew, float *weff, float *delta_s, double *S0_blk,
    double *D0_blk, double *S1_blk, double *D1_blk, double *alpha_blk,
    double *gamma_blk, double *ll_out, double *emax_out, double *H_out,
    double *g_out)
{
    uint32_t parts = resolve_threads(threads, n, 2048u);
    double emax_parts[BM_STAT_MAX_THREADS];
    cox_eta_ctx ec = {Xc, beta_f, eta, n, p, parts, emax_parts, 0u};
    atomic_init(&ec.bad, 0u);
    if (parts == 1u) cox_eta_part(&ec, 0u);
    else bm_sme_pool_run(cox_eta_part, &ec, parts);
    if (atomic_load_explicit(&ec.bad, memory_order_relaxed) != 0u) {
        return BM_ERR_NONFINITE;
    }
    double emax = emax_parts[0];
    for (uint32_t t = 1u; t < parts; t++) {
        if (emax_parts[t] > emax) emax = emax_parts[t];
    }
    *emax_out = emax;

    for (uint32_t i = 0u; i < n; i++) {
        double d = (double)eta[i] - emax;
        ew[i] = d < -80.0 ? 0.0f : (float)exp(d);
    }

    // Forward prefix scan over tie blocks (time descending -> risk set grows monotonically)
    double S0 = 0.0;
    double S1_run[BM_STAT_MAX_COX_P];
    if (need_gh) memset(S1_run, 0, (size_t)p * sizeof(double));
    double ll = 0.0;

    for (uint32_t m = 0u; m < n_blocks; m++) {
        uint32_t a = blk_a[m], b = blk_b[m];
        double D0 = 0.0, eta_ev = 0.0;
        uint32_t dm = 0u;
        double *D1m = need_gh ? (D1_blk + (size_t)m * p) : NULL;
        if (D1m != NULL) memset(D1m, 0, (size_t)p * sizeof(double));

        for (uint32_t i = a; i < b; i++) {
            double ei = (double)ew[i];
            S0 += ei;
            if (need_gh) {
                const float *xi = Xc + (size_t)i * p;
                for (uint32_t j = 0u; j < p; j++) S1_run[j] += ei * (double)xi[j];
            }
            if (recs[i].event != 0u) {
                dm++;
                D0 += ei;
                eta_ev += (double)eta[i] - emax;
                if (D1m != NULL) {
                    const float *xi = Xc + (size_t)i * p;
                    for (uint32_t j = 0u; j < p; j++) D1m[j] += ei * (double)xi[j];
                }
            }
        }
        S0_blk[m] = S0;
        D0_blk[m] = D0;
        if (need_gh) {
            memcpy(S1_blk + (size_t)m * p, S1_run, (size_t)p * sizeof(double));
        }

        double am = 0.0, gm = 0.0;
        if (dm > 0u) {
            if (!(S0 > 0.0) || !isfinite(S0)) return BM_ERR_NONFINITE;
            ll += eta_ev;
            if (ties == BM_STAT_COX_BRESLOW || dm == 1u) {
                ll -= (double)dm * log(S0);
                am = (double)dm / S0;
            } else {
                for (uint32_t l = 0u; l < dm; l++) {
                    double f = (double)l / (double)dm;
                    double A0 = S0 - f * D0;
                    if (!(A0 > 0.0) || !isfinite(A0)) return BM_ERR_NONFINITE;
                    ll -= log(A0);
                    double inv = 1.0 / A0;
                    am += inv;
                    gm += f * inv;
                }
            }
        }
        alpha_blk[m] = am;
        gamma_blk[m] = gm;
    }
    if (!isfinite(ll)) return BM_ERR_NONFINITE;
    *ll_out = ll;
    if (!need_gh) return BM_OK;

    // Suffix sum of alpha_blk gives exact cumulative weight per block
    double cum_a = 0.0;
    for (uint32_t mm = n_blocks; mm > 0u; mm--) {
        uint32_t m = mm - 1u;
        cum_a += alpha_blk[m];
        double gm = gamma_blk[m];
        for (uint32_t i = blk_a[m]; i < blk_b[m]; i++) {
            double w = (double)ew[i] *
                       (cum_a - (recs[i].event != 0u ? gm : 0.0));
            if (w < 0.0) w = 0.0;
            weff[i] = (float)w;
            delta_s[i] = (float)((recs[i].event != 0u ? 1.0 : 0.0) - w);
        }
    }

    bm_status st = bm_stat_cpu_cox_wgram_range(Xc, weff, delta_s, 0u, n, p,
                                               threads, H_out, g_out);
    if (st != BM_OK) return st;

    // Subtract sum_m sum_l a_bar_{m,l} a_bar_{m,l}^T in parallel across blocks
    uint32_t sparts = resolve_threads(threads, n_blocks, 64u);
    int sslot = -1;
    double *Hsub = (double *)stat_scratch_alloc(
        (size_t)sparts * p * p * sizeof(double), &sslot);
    if (Hsub == NULL) return BM_ERR_MEMORY;
    cox_sub_ctx scx = {Xc, ew, recs, blk_a, blk_b, S0_blk, D0_blk, S1_blk,
                       D1_blk, n_blocks, p, sparts, ties, Hsub};
    if (sparts == 1u) cox_sub_part(&scx, 0u);
    else bm_sme_pool_run(cox_sub_part, &scx, sparts);

    for (uint32_t t = 0u; t < sparts; t++) {
        const double *Ht = Hsub + (size_t)t * p * p;
        for (uint32_t u = 0u; u < p; u++) {
            for (uint32_t v = 0u; v <= u; v++) {
                H_out[(size_t)u * p + v] -= Ht[(size_t)u * p + v];
            }
        }
    }
    for (uint32_t u = 0u; u < p; u++) {
        for (uint32_t v = 0u; v < u; v++) {
            H_out[(size_t)v * p + u] = H_out[(size_t)u * p + v];
        }
    }
    stat_scratch_free(Hsub, sslot);
    return BM_OK;
}

STAT_HIDDEN bm_status bm_stat_cpu_cox_prep(
    const float *X, const float *time, const uint32_t *event, uint32_t n,
    uint32_t p, uint32_t threads_req, float *Xc_out, uint32_t *orig_idx_out,
    uint32_t *ev_s_out, uint32_t *blk_a_out, uint32_t *blk_b_out,
    float *xmean_out, uint32_t *n_blocks_out, uint32_t *total_events_out)
{
    uint32_t vparts = resolve_threads(threads_req, n, 4096u);
    double xsum_parts[BM_STAT_MAX_THREADS * BM_STAT_MAX_COX_P];
    cox_val_ctx vc = {X, time, event, n, p, vparts, 0u, 0u, xsum_parts};
    atomic_init(&vc.flags, 0u);
    atomic_init(&vc.ev_cnt, 0u);
    if (vparts == 1u) cox_val_part(&vc, 0u);
    else bm_sme_pool_run(cox_val_part, &vc, vparts);
    bm_status st = flags_to_status(
        atomic_load_explicit(&vc.flags, memory_order_relaxed));
    if (st != BM_OK) return st;
    uint32_t total_events =
        atomic_load_explicit(&vc.ev_cnt, memory_order_relaxed);
    if (total_events == 0u) return BM_ERR_RANGE;

    for (uint32_t j = 0u; j < p; j++) {
        double s = 0.0;
        for (uint32_t t = 0u; t < vparts; t++) s += xsum_parts[(size_t)t * p + j];
        xmean_out[j] = (float)(s / (double)n);
    }

    int rslot = -1;
    cox_rec *recs =
        (cox_rec *)stat_scratch_alloc((size_t)n * 2u * sizeof(cox_rec), &rslot);
    if (recs == NULL) return BM_ERR_MEMORY;
    for (uint32_t i = 0u; i < n; i++) {
        recs[i].time = time[i];
        recs[i].event = event[i];
        recs[i].orig_idx = i;
    }
    radix_sort_cox_recs(recs, recs + n, n);

    uint32_t n_blocks = 0u;
    for (uint32_t i = 0u; i < n;) {
        uint32_t j = i + 1u;
        while (j < n && recs[j].time == recs[i].time) j++;
        blk_a_out[n_blocks] = i;
        blk_b_out[n_blocks] = j;
        n_blocks++;
        i = j;
    }
    for (uint32_t i = 0u; i < n; i++) {
        orig_idx_out[i] = recs[i].orig_idx;
        ev_s_out[i] = recs[i].event;
    }
    uint32_t gparts = resolve_threads(threads_req, n, 2048u);
    cox_gather_ctx gc = {X, recs, xmean_out, Xc_out, n, p, gparts};
    if (gparts == 1u) cox_gather_part(&gc, 0u);
    else bm_sme_pool_run(cox_gather_part, &gc, gparts);
    stat_scratch_free(recs, rslot);
    *n_blocks_out = n_blocks;
    *total_events_out = total_events;
    return BM_OK;
}

typedef struct cox_p1_ctx {
    const float *Xc, *eta;
    float *ew;
    float emax;
    uint32_t n, p, parts;
    int need_gh;
    double *ch_s0;
    double *ch_s1; // [parts * p]
} cox_p1_ctx;

static void cox_p1_part(void *arg, uint32_t tid)
{
    cox_p1_ctx *c = (cox_p1_ctx *)arg;
    uint32_t r0 = (uint32_t)(((uint64_t)c->n * tid) / c->parts);
    uint32_t r1 = (uint32_t)(((uint64_t)c->n * (tid + 1u)) / c->parts);
    const uint32_t p = c->p;
    float32x4_t vemax = vdupq_n_f32(c->emax);
    uint32_t i = r0;
    double s0 = 0.0;
    for (; i + 4u <= r1; i += 4u) {
        float32x4_t d = vsubq_f32(vld1q_f32(c->eta + i), vemax);
        float32x4_t e = stat_vexpq_f32(d);
        vst1q_f32(c->ew + i, e);
        float tmp[4];
        vst1q_f32(tmp, e);
        s0 += (double)tmp[0] + (double)tmp[1] + (double)tmp[2] + (double)tmp[3];
    }
    for (; i < r1; i++) {
        double d = (double)c->eta[i] - (double)c->emax;
        float e = d < -80.0 ? 0.0f : (float)exp(d);
        c->ew[i] = e;
        s0 += (double)e;
    }
    c->ch_s0[tid] = s0;
    if (c->need_gh) {
        float s1f[BM_STAT_MAX_COX_P];
        memset(s1f, 0, (size_t)p * sizeof(float));
        for (uint32_t k = r0; k < r1; k++) {
            float32x4_t ve = vdupq_n_f32(c->ew[k]);
            const float *xk = c->Xc + (size_t)k * p;
            uint32_t j = 0u;
            for (; j + 4u <= p; j += 4u) {
                vst1q_f32(s1f + j, vfmaq_f32(vld1q_f32(s1f + j), ve, vld1q_f32(xk + j)));
            }
            for (; j < p; j++) s1f[j] = fmaf(c->ew[k], xk[j], s1f[j]);
        }
        double *dst = c->ch_s1 + (size_t)tid * p;
        for (uint32_t j = 0u; j < p; j++) dst[j] = (double)s1f[j];
    }
}

typedef struct cox_blk_par_ctx {
    const float *Xc, *eta, *ew;
    const uint32_t *ev_s, *blk_a, *blk_b;
    const double *ch_s0, *ch_s1;
    double *S0_blk, *alpha_blk, *gamma_blk;
    double *ch_ll, *ch_asum, *Hsub_parts;
    double emax;
    uint32_t n, n_blocks, p, parts;
    bm_stat_cox_ties ties;
    int need_gh;
    _Atomic uint32_t bad;
} cox_blk_par_ctx;

static void cox_blk_par_part(void *arg, uint32_t tid)
{
    cox_blk_par_ctx *c = (cox_blk_par_ctx *)arg;
    const uint32_t p = c->p, n_blk = c->n_blocks;
    uint32_t r0 = (uint32_t)(((uint64_t)c->n * tid) / c->parts);
    uint32_t r1 = (uint32_t)(((uint64_t)c->n * (tid + 1u)) / c->parts);
    // Binary search tie blocks with blk_b[m] in (r0, r1]
    uint32_t lo = 0u, hi = n_blk;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (c->blk_b[mid] <= r0) lo = mid + 1u; else hi = mid;
    }
    uint32_t m_lo = lo;
    lo = m_lo; hi = n_blk;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (c->blk_b[mid] <= r1) lo = mid + 1u; else hi = mid;
    }
    uint32_t m_hi = lo;

    double S0 = c->ch_s0[tid], ll = 0.0, asum = 0.0;
    double s1_v[BM_STAT_MAX_COX_P], d1_v[BM_STAT_MAX_COX_P];
    float Hf[BM_STAT_MAX_COX_P * BM_STAT_MAX_COX_P];
    float avec[BM_STAT_MAX_COX_P];
    uint32_t hf_cnt = 0u;
    double *H = c->need_gh ? (c->Hsub_parts + (size_t)tid * p * p) : NULL;
    if (c->need_gh) {
        memcpy(s1_v, c->ch_s1 + (size_t)tid * p, (size_t)p * sizeof(double));
        memset(H, 0, (size_t)p * p * sizeof(double));
        memset(Hf, 0, (size_t)p * p * sizeof(float));
    }

    uint32_t cur = r0;
    for (uint32_t m = m_lo; m < m_hi; m++) {
        uint32_t a = c->blk_a[m], b = c->blk_b[m];
        for (uint32_t i = cur; i < b; i++) {
            double ei = (double)c->ew[i];
            S0 += ei;
            if (c->need_gh) {
                const float *xi = c->Xc + (size_t)i * p;
                float64x2_t vei = vdupq_n_f64(ei);
                uint32_t j = 0u;
                for (; j + 4u <= p; j += 4u) {
                    float32x4_t xf = vld1q_f32(xi + j);
                    vst1q_f64(s1_v + j + 0u, vfmaq_f64(vld1q_f64(s1_v + j + 0u), vei, vcvt_f64_f32(vget_low_f32(xf))));
                    vst1q_f64(s1_v + j + 2u, vfmaq_f64(vld1q_f64(s1_v + j + 2u), vei, vcvt_f64_f32(vget_high_f32(xf))));
                }
                for (; j < p; j++) s1_v[j] += ei * (double)xi[j];
            }
        }
        cur = b;
        uint32_t dm = 0u;
        double D0 = 0.0, eev = 0.0;
        for (uint32_t i = a; i < b; i++) {
            if (c->ev_s[i] != 0u) {
                dm++;
                D0 += (double)c->ew[i];
                eev += (double)c->eta[i] - c->emax;
            }
        }
        c->S0_blk[m] = S0;
        double am = 0.0, gm = 0.0, css = 0.0, csd = 0.0, cdd = 0.0;
        if (dm > 0u) {
            if (!(S0 > 0.0) || !isfinite(S0)) {
                atomic_store_explicit(&c->bad, 1u, memory_order_relaxed);
                return;
            }
            ll += eev;
            if (c->ties == BM_STAT_COX_BRESLOW || dm == 1u) {
                ll -= (double)dm * log(S0);
                double inv = 1.0 / S0;
                am = (double)dm * inv;
                css = (double)dm * inv * inv;
            } else {
                for (uint32_t l = 0u; l < dm; l++) {
                    double f = (double)l / (double)dm;
                    double A0 = S0 - f * D0;
                    if (!(A0 > 0.0) || !isfinite(A0)) {
                        atomic_store_explicit(&c->bad, 1u, memory_order_relaxed);
                        return;
                    }
                    ll -= log(A0);
                    double inv = 1.0 / A0;
                    double inv2 = inv * inv;
                    am += inv; gm += f * inv;
                    css += inv2; csd += f * inv2; cdd += f * f * inv2;
                }
            }
        }
        c->alpha_blk[m] = am;
        c->gamma_blk[m] = gm;
        asum += am;
        if (c->need_gh && css > 0.0) {
            if (csd == 0.0 && cdd == 0.0) {
                double sc_css = sqrt(css);
                for (uint32_t j = 0u; j < p; j++) avec[j] = (float)(sc_css * s1_v[j]);
                for (uint32_t u = 0u; u < p; u++) {
                    float32x4_t vau = vdupq_n_f32(avec[u]);
                    float *Hfu = Hf + (size_t)u * p;
                    uint32_t v = 0u;
                    for (; v + 4u <= u + 1u; v += 4u) {
                        vst1q_f32(Hfu + v, vfmaq_f32(vld1q_f32(Hfu + v), vau, vld1q_f32(avec + v)));
                    }
                    for (; v <= u; v++) Hfu[v] = fmaf(avec[u], avec[v], Hfu[v]);
                }
                if (++hf_cnt >= 256u) {
                    for (uint32_t u = 0u; u < p; u++) {
                        double *Hu = H + (size_t)u * p;
                        float *Hfu = Hf + (size_t)u * p;
                        for (uint32_t v = 0u; v <= u; v++) {
                            Hu[v] += (double)Hfu[v];
                            Hfu[v] = 0.0f;
                        }
                    }
                    hf_cnt = 0u;
                }
            } else {
                memset(d1_v, 0, (size_t)p * sizeof(double));
                for (uint32_t i = a; i < b; i++) {
                    if (c->ev_s[i] != 0u) {
                        double ei = (double)c->ew[i];
                        const float *xi = c->Xc + (size_t)i * p;
                        for (uint32_t j = 0u; j < p; j++) d1_v[j] += ei * (double)xi[j];
                    }
                }
                for (uint32_t u = 0u; u < p; u++) {
                    double su = s1_v[u], du = d1_v[u];
                    double *Hu = H + (size_t)u * p;
                    for (uint32_t v = 0u; v <= u; v++) {
                        Hu[v] += css * su * s1_v[v] -
                                 csd * (su * d1_v[v] + du * s1_v[v]) + cdd * du * d1_v[v];
                    }
                }
            }
        }
    }
    if (c->need_gh && hf_cnt > 0u) {
        for (uint32_t u = 0u; u < p; u++) {
            double *Hu = H + (size_t)u * p;
            const float *Hfu = Hf + (size_t)u * p;
            for (uint32_t v = 0u; v <= u; v++) Hu[v] += (double)Hfu[v];
        }
    }
    c->ch_ll[tid] = ll;
    c->ch_asum[tid] = asum;
}

typedef struct cox_weff_par_ctx {
    const float *ew;
    const uint32_t *ev_s, *blk_a, *blk_b;
    const double *alpha_blk, *gamma_blk, *ch_asuf;
    float *weff, *delta_s;
    uint32_t n, n_blocks, parts;
} cox_weff_par_ctx;

static void cox_weff_par_part(void *arg, uint32_t tid)
{
    cox_weff_par_ctx *c = (cox_weff_par_ctx *)arg;
    uint32_t n_blk = c->n_blocks;
    uint32_t r0 = (uint32_t)(((uint64_t)c->n * tid) / c->parts);
    uint32_t r1 = (uint32_t)(((uint64_t)c->n * (tid + 1u)) / c->parts);
    uint32_t lo = 0u, hi = n_blk;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (c->blk_b[mid] <= r0) lo = mid + 1u; else hi = mid;
    }
    uint32_t m_lo = lo;
    lo = m_lo; hi = n_blk;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (c->blk_b[mid] <= r1) lo = mid + 1u; else hi = mid;
    }
    uint32_t m_hi = lo;
    double cum_a = c->ch_asuf[tid];
    for (uint32_t mm = m_hi; mm > m_lo; mm--) {
        uint32_t m = mm - 1u;
        cum_a += c->alpha_blk[m];
        double gm = c->gamma_blk[m];
        for (uint32_t i = c->blk_a[m]; i < c->blk_b[m]; i++) {
            double w = (double)c->ew[i] * (cum_a - (c->ev_s[i] != 0u ? gm : 0.0));
            if (w < 0.0) w = 0.0;
            c->weff[i] = (float)w;
            c->delta_s[i] = (float)((c->ev_s[i] != 0u ? 1.0 : 0.0) - w);
        }
    }
}

STAT_HIDDEN bm_status bm_stat_cpu_cox_prefix_sub(
    const float *Xc, const uint32_t *ev_s, const uint32_t *blk_a,
    const uint32_t *blk_b, uint32_t n_blocks, uint32_t n, uint32_t p,
    bm_stat_cox_ties ties, const float *beta_f, int need_gh, uint32_t threads,
    float *eta, float *ew, float *weff, float *delta_s, double *S0_blk,
    double *ll_out, double *emax_out, double *Hsub_out)
{
    uint32_t parts = resolve_threads(threads, n, 2048u);
    double emax_parts[BM_STAT_MAX_THREADS];
    cox_eta_ctx ec = {Xc, beta_f, eta, n, p, parts, emax_parts, 0u};
    atomic_init(&ec.bad, 0u);
    if (parts == 1u) cox_eta_part(&ec, 0u);
    else bm_sme_pool_run(cox_eta_part, &ec, parts);
    if (atomic_load_explicit(&ec.bad, memory_order_relaxed) != 0u) {
        return BM_ERR_NONFINITE;
    }
    double emax = emax_parts[0];
    for (uint32_t t = 1u; t < parts; t++) {
        if (emax_parts[t] > emax) emax = emax_parts[t];
    }
    *emax_out = emax;

    double ch_s0[BM_STAT_MAX_THREADS], ch_ll[BM_STAT_MAX_THREADS];
    double ch_asum[BM_STAT_MAX_THREADS], ch_asuf[BM_STAT_MAX_THREADS];
    double ch_s1[BM_STAT_MAX_THREADS * BM_STAT_MAX_COX_P];
    cox_p1_ctx p1 = {Xc, eta, ew, (float)emax, n, p, parts, need_gh, ch_s0, ch_s1};
    if (parts == 1u) cox_p1_part(&p1, 0u);
    else bm_sme_pool_run(cox_p1_part, &p1, parts);

    // Exclusive prefix over chunk totals (parts <= 10 -> < 1 us)
    double run_s0 = 0.0;
    for (uint32_t t = 0u; t < parts; t++) {
        double v = ch_s0[t];
        ch_s0[t] = run_s0;
        run_s0 += v;
    }
    if (need_gh) {
        double run_s1[BM_STAT_MAX_COX_P];
        memset(run_s1, 0, (size_t)p * sizeof(double));
        for (uint32_t t = 0u; t < parts; t++) {
            double *row = ch_s1 + (size_t)t * p;
            for (uint32_t j = 0u; j < p; j++) {
                double v = row[j];
                row[j] = run_s1[j];
                run_s1[j] += v;
            }
        }
    }

    int dslot = -1;
    size_t dneed = (size_t)n_blocks * 2u + (need_gh ? (size_t)parts * p * p : 0u);
    double *db = (double *)stat_scratch_alloc(dneed * sizeof(double), &dslot);
    if (db == NULL) return BM_ERR_MEMORY;
    double *alpha_blk = db;
    double *gamma_blk = alpha_blk + n_blocks;
    double *Hparts = need_gh ? (gamma_blk + n_blocks) : NULL;

    cox_blk_par_ctx bc = {Xc, eta, ew, ev_s, blk_a, blk_b, ch_s0, ch_s1, S0_blk,
                          alpha_blk, gamma_blk, ch_ll, ch_asum, Hparts, emax, n,
                          n_blocks, p, parts, ties, need_gh, 0u};
    atomic_init(&bc.bad, 0u);
    if (parts == 1u) cox_blk_par_part(&bc, 0u);
    else bm_sme_pool_run(cox_blk_par_part, &bc, parts);
    if (atomic_load_explicit(&bc.bad, memory_order_relaxed) != 0u) {
        stat_scratch_free(db, dslot);
        return BM_ERR_NONFINITE;
    }

    double ll = 0.0;
    for (uint32_t t = 0u; t < parts; t++) ll += ch_ll[t];
    if (!isfinite(ll)) {
        stat_scratch_free(db, dslot);
        return BM_ERR_NONFINITE;
    }
    *ll_out = ll;
    if (!need_gh) {
        stat_scratch_free(db, dslot);
        return BM_OK;
    }

    // Exclusive suffix over chunk alpha sums -> parallel weff & delta_s
    double suf = 0.0;
    for (uint32_t tt = parts; tt > 0u; tt--) {
        uint32_t t = tt - 1u;
        ch_asuf[t] = suf;
        suf += ch_asum[t];
    }
    cox_weff_par_ctx wc = {ew, ev_s, blk_a, blk_b, alpha_blk, gamma_blk,
                           ch_asuf, weff, delta_s, n, n_blocks, parts};
    if (parts == 1u) cox_weff_par_part(&wc, 0u);
    else bm_sme_pool_run(cox_weff_par_part, &wc, parts);

    memset(Hsub_out, 0, (size_t)p * p * sizeof(double));
    for (uint32_t t = 0u; t < parts; t++) {
        const double *Ht = Hparts + (size_t)t * p * p;
        for (uint32_t u = 0u; u < p; u++) {
            for (uint32_t v = 0u; v <= u; v++) {
                Hsub_out[(size_t)u * p + v] += Ht[(size_t)u * p + v];
            }
        }
    }
    stat_scratch_free(db, dslot);
    return BM_OK;
}

STAT_HIDDEN double bm_stat_cpu_cox_cindex_sorted(
    const uint32_t *ev_s, const float *eta, uint32_t n, const uint32_t *blk_a,
    const uint32_t *blk_b, uint32_t n_blocks)
{
    cox_rec *recs = (cox_rec *)malloc((size_t)n * sizeof(cox_rec));
    if (recs == NULL) return 0.5;
    for (uint32_t i = 0u; i < n; i++) {
        recs[i].time = 0.0f;
        recs[i].event = ev_s[i];
        recs[i].orig_idx = i;
    }
    double ci = cox_compute_cindex(recs, eta, n, blk_a, blk_b, n_blocks);
    free(recs);
    return ci;
}

bm_status bm_cpu_stat_cox_fit_f32(const float *X, const float *time,
                                  const uint32_t *event, float *beta_out,
                                  float *se_out, float *h0_out,
                                  float *metrics_out,
                                  const bm_stat_cox_params *params,
                                  bm_stat_info *info)
{
    bm_status st = bm_stat_cox_params_check(params);
    if (st != BM_OK) return st;
    if (X == NULL || time == NULL || event == NULL || beta_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t n = params->n, p = params->p;
    const stat_ptr_range outs[] = {
        {beta_out, (size_t)p * sizeof(float)},
        {se_out, se_out != NULL ? (size_t)p * sizeof(float) : 0u},
        {h0_out, h0_out != NULL ? (size_t)n * sizeof(float) : 0u},
        {metrics_out, metrics_out != NULL ? 4u * sizeof(float) : 0u},
    };
    const stat_ptr_range ins[] = {
        {X, (size_t)n * p * sizeof(float)},
        {time, (size_t)n * sizeof(float)},
        {event, (size_t)n * sizeof(uint32_t)},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;

    uint32_t vparts = resolve_threads(params->threads, n, 4096u);
    double xsum_parts[BM_STAT_MAX_THREADS * BM_STAT_MAX_COX_P];
    cox_val_ctx vc = {X, time, event, n, p, vparts, 0u, 0u, xsum_parts};
    atomic_init(&vc.flags, 0u);
    atomic_init(&vc.ev_cnt, 0u);
    if (vparts == 1u) cox_val_part(&vc, 0u);
    else bm_sme_pool_run(cox_val_part, &vc, vparts);
    st = flags_to_status(atomic_load_explicit(&vc.flags, memory_order_relaxed));
    if (st != BM_OK) return st;
    uint32_t total_events = atomic_load_explicit(&vc.ev_cnt, memory_order_relaxed);
    if (total_events == 0u) return BM_ERR_RANGE;

    float xmean[BM_STAT_MAX_COX_P];
    for (uint32_t j = 0u; j < p; j++) {
        double s = 0.0;
        for (uint32_t t = 0u; t < vparts; t++) s += xsum_parts[(size_t)t * p + j];
        xmean[j] = (float)(s / (double)n);
    }

    cox_rec *recs = (cox_rec *)malloc((size_t)n * 2u * sizeof(cox_rec));
    float *Xc = (float *)malloc((size_t)n * p * sizeof(float));
    float *fbuf = (float *)malloc((size_t)n * 4u * sizeof(float));
    uint32_t *blks = (uint32_t *)malloc((size_t)n * 2u * sizeof(uint32_t));
    if (recs == NULL || Xc == NULL || fbuf == NULL || blks == NULL) {
        free(recs);
        free(Xc);
        free(fbuf);
        free(blks);
        return BM_ERR_MEMORY;
    }
    for (uint32_t i = 0u; i < n; i++) {
        recs[i].time = time[i];
        recs[i].event = event[i];
        recs[i].orig_idx = i;
    }
    radix_sort_cox_recs(recs, recs + n, n);

    uint32_t *blk_a = blks;
    uint32_t *blk_b = blks + n;
    uint32_t n_blocks = 0u;
    for (uint32_t i = 0u; i < n;) {
        uint32_t j = i + 1u;
        while (j < n && recs[j].time == recs[i].time) j++;
        blk_a[n_blocks] = i;
        blk_b[n_blocks] = j;
        n_blocks++;
        i = j;
    }

    uint32_t gparts = resolve_threads(params->threads, n, 2048u);
    cox_gather_ctx gc = {X, recs, xmean, Xc, n, p, gparts};
    if (gparts == 1u) cox_gather_part(&gc, 0u);
    else bm_sme_pool_run(cox_gather_part, &gc, gparts);

    size_t d_need = (size_t)n_blocks * (4u + 2u * p) + (size_t)p * p;
    double *dbuf = (double *)malloc(d_need * sizeof(double));
    if (dbuf == NULL) {
        free(recs);
        free(Xc);
        free(fbuf);
        free(blks);
        return BM_ERR_MEMORY;
    }
    double *S0_blk = dbuf;
    double *D0_blk = S0_blk + n_blocks;
    double *alpha_blk = D0_blk + n_blocks;
    double *gamma_blk = alpha_blk + n_blocks;
    double *S1_blk = gamma_blk + n_blocks;
    double *D1_blk = S1_blk + (size_t)n_blocks * p;
    double *H = D1_blk + (size_t)n_blocks * p;

    float *eta = fbuf;
    float *ew = eta + n;
    float *weff = ew + n;
    float *delta_s = weff + n;

    double beta[BM_STAT_MAX_COX_P], trial[BM_STAT_MAX_COX_P];
    double step[BM_STAT_MAX_COX_P], g[BM_STAT_MAX_COX_P];
    double inv_d[BM_STAT_MAX_COX_P], col[BM_STAT_MAX_COX_P];
    float beta_f[BM_STAT_MAX_COX_P];
    memset(beta, 0, (size_t)p * sizeof(double));
    memset(beta_f, 0, (size_t)p * sizeof(float));

    const uint32_t max_iters = params->max_iters == 0u ? 25u : params->max_iters;
    const double tol = params->tol == 0.0f ? 1e-6 : (double)params->tol;
    const double lam = (double)params->l2_penalty;

    double ll = 0.0, emax = 0.0;
    st = cox_eval_state(Xc, recs, blk_a, blk_b, n_blocks, n, p, params->ties,
                        beta_f, 1, params->threads, eta, ew, weff, delta_s,
                        S0_blk, D0_blk, S1_blk, D1_blk, alpha_blk, gamma_blk,
                        &ll, &emax, H, g);
    if (st != BM_OK) goto cox_cleanup;

    double pen_ll = ll;
    uint32_t it_used = 0u;
    double max_score = 0.0;

    for (uint32_t it = 0u; it < max_iters; it++) {
        for (uint32_t j = 0u; j < p; j++) {
            H[(size_t)j * p + j] += lam;
            g[j] -= lam * beta[j];
        }
        if (!chol_factor_d(H, p)) {
            st = BM_ERR_RANGE;
            goto cox_cleanup;
        }
        chol_solve_d(H, g, step, p);
        double max_step = 0.0, max_b = 1.0;
        for (uint32_t j = 0u; j < p; j++) {
            if (!isfinite(step[j])) {
                st = BM_ERR_NONFINITE;
                goto cox_cleanup;
            }
            if (fabs(step[j]) > max_step) max_step = fabs(step[j]);
            if (fabs(beta[j]) > max_b) max_b = fabs(beta[j]);
        }

        double alpha = 1.0, new_ll = ll, new_pen = pen_ll, new_emax = emax;
        int accepted = 0;
        for (uint32_t ls = 0u; ls <= 16u; ls++) {
            double b2 = 0.0;
            for (uint32_t j = 0u; j < p; j++) {
                trial[j] = beta[j] + alpha * step[j];
                beta_f[j] = (float)trial[j];
                b2 += trial[j] * trial[j];
            }
            bm_status est = cox_eval_state(
                Xc, recs, blk_a, blk_b, n_blocks, n, p, params->ties, beta_f, 0,
                params->threads, eta, ew, weff, delta_s, S0_blk, D0_blk, S1_blk,
                D1_blk, alpha_blk, gamma_blk, &new_ll, &new_emax, NULL, NULL);
            if (est == BM_OK) {
                new_pen = new_ll - 0.5 * lam * b2;
                if (isfinite(new_pen) &&
                    new_pen >= pen_ll - 1e-6 * (1.0 + fabs(pen_ll))) {
                    accepted = 1;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if (!accepted) {
            for (uint32_t j = 0u; j < p; j++) beta_f[j] = (float)beta[j];
            break;
        }
        for (uint32_t j = 0u; j < p; j++) {
            beta[j] = trial[j];
            beta_f[j] = (float)beta[j];
        }
        ll = new_ll;
        pen_ll = new_pen;
        emax = new_emax;
        it_used = it + 1u;

        st = cox_eval_state(Xc, recs, blk_a, blk_b, n_blocks, n, p,
                            params->ties, beta_f, 1, params->threads, eta, ew,
                            weff, delta_s, S0_blk, D0_blk, S1_blk, D1_blk,
                            alpha_blk, gamma_blk, &ll, &emax, H, g);
        if (st != BM_OK) goto cox_cleanup;

        max_score = 0.0;
        for (uint32_t j = 0u; j < p; j++) {
            double sg = fabs(g[j] - lam * beta[j]);
            if (sg > max_score) max_score = sg;
        }
        if (alpha * max_step <= tol * max_b && max_score / (double)n <= tol) {
            break;
        }
    }

    if (se_out != NULL) {
        for (uint32_t j = 0u; j < p; j++) H[(size_t)j * p + j] += lam;
        if (!chol_factor_d(H, p)) {
            st = BM_ERR_RANGE;
            goto cox_cleanup;
        }
        chol_inv_diag_d(H, inv_d, col, p);
    }

    // Breslow cumulative baseline hazard H0(t_i) shifted back from xmean centering
    if (h0_out != NULL) {
        double mean_dot = 0.0;
        for (uint32_t j = 0u; j < p; j++) mean_dot += (double)xmean[j] * beta[j];
        double shift = exp(-(emax + mean_dot));
        double h0_cum = 0.0;
        for (uint32_t mm = n_blocks; mm > 0u; mm--) {
            uint32_t m = mm - 1u;
            uint32_t dm = 0u;
            for (uint32_t i = blk_a[m]; i < blk_b[m]; i++) dm += recs[i].event;
            if (dm > 0u) h0_cum += ((double)dm / S0_blk[m]) * shift;
            float hv = (float)h0_cum;
            for (uint32_t i = blk_a[m]; i < blk_b[m]; i++) {
                h0_out[recs[i].orig_idx] = hv;
            }
        }
    }

    double cidx = 0.5;
    if (metrics_out != NULL || info != NULL) {
        cidx = cox_compute_cindex(recs, eta, n, blk_a, blk_b, n_blocks);
    }

    double sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t j = 0u; j < p; j++) {
        float bj = (float)beta[j];
        if (!isfinite(bj)) {
            st = BM_ERR_NONFINITE;
            goto cox_cleanup;
        }
        beta_out[j] = bj;
        if (fabs((double)bj) > pk) pk = fabs((double)bj);
        ssq_add_d(&sc, &ss, (double)bj);
        if (se_out != NULL) se_out[j] = (float)sqrt(inv_d[j] > 0.0 ? inv_d[j] : 0.0);
    }
    if (metrics_out != NULL) {
        metrics_out[0] = (float)ll;
        metrics_out[1] = (float)cidx;
        metrics_out[2] = (float)max_score;
        metrics_out[3] = (float)it_used;
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = n;
        info->iterations = it_used;
        info->counts[0] = n;
        info->counts[1] = total_events;
        info->counts[2] = n_blocks;
        info->total_value = ll;
        info->aux_value = cidx;
        info->output_rms = ssq_rms_d(sc, ss, p);
        info->output_peak = pk;
    }
    st = BM_OK;

cox_cleanup:
    free(dbuf);
    free(blks);
    free(fbuf);
    free(Xc);
    free(recs);
    return st;
}

// ---------------------------------------------------------------------------
// 4. Whole-Machine Empirical Variogram & Spatial Kriging GLS Engine
// ---------------------------------------------------------------------------

static inline double krig_cov_eval(bm_stat_cov_model model, double dist,
                                   double sill, double range)
{
    if (dist <= 0.0) return sill;
    double u = dist / range;
    switch (model) {
    case BM_STAT_COV_SPHERICAL:
        if (u >= 1.0) return 0.0;
        return sill * (1.0 - 1.5 * u + 0.5 * u * u * u);
    case BM_STAT_COV_EXPONENTIAL:
        return sill * exp(-u);
    case BM_STAT_COV_GAUSSIAN:
        return sill * exp(-(u * u));
    case BM_STAT_COV_MATERN32: {
        double s = STAT_SQRT3 * u;
        return sill * (1.0 + s) * exp(-s);
    }
    case BM_STAT_COV_MATERN52: {
        double s = STAT_SQRT5 * u;
        return sill * (1.0 + s + (s * s) / 3.0) * exp(-s);
    }
    }
    return 0.0;
}

typedef struct krig_build_k_ctx {
    const float *obs_coords, *obs_values;
    float *K; // [N * N] row-major
    uint32_t n, dim, n_bins, parts;
    int fast_f32;
    bm_stat_cov_model model;
    double sill, range, nugget, max_dist;
    double *vsum_parts;    // [parts * n_bins]
    uint32_t *vcnt_parts;  // [parts * n_bins]
} krig_build_k_ctx;

static void krig_build_k_part(void *arg, uint32_t tid)
{
    krig_build_k_ctx *c = (krig_build_k_ctx *)arg;
    const uint32_t n = c->n, dim = c->dim, n_bins = c->n_bins;
    double *vs = n_bins > 0u ? (c->vsum_parts + (size_t)tid * n_bins) : NULL;
    uint32_t *vc = n_bins > 0u ? (c->vcnt_parts + (size_t)tid * n_bins) : NULL;
    if (vs != NULL) memset(vs, 0, (size_t)n_bins * sizeof(double));
    if (vc != NULL) memset(vc, 0, (size_t)n_bins * sizeof(uint32_t));
    const float diag_val = (float)(c->sill + c->nugget);
    const float sill_f = (float)c->sill;
    const float inv_rng = (float)(1.0 / c->range);

    uint32_t r0 = (uint32_t)(((uint64_t)n * tid) / c->parts);
    uint32_t r1 = (uint32_t)(((uint64_t)n * (tid + 1u)) / c->parts);
    for (uint32_t i = r0; i < r1; i++) {
        const float *si = c->obs_coords + (size_t)i * dim;
        float *Ki = c->K + (size_t)i * n;
        double zi = (double)c->obs_values[i];
        if (c->fast_f32) {
            float32x4_t x0 = vdupq_n_f32(si[0]);
            float32x4_t y0 = vdupq_n_f32(si[1]);
            float32x4_t z0 = dim > 2u ? vdupq_n_f32(si[2]) : vdupq_n_f32(0.0f);
            uint32_t j = 0u;
            if (dim == 2u) {
                for (; j + 4u <= n; j += 4u) {
                    float32x4x2_t cj = vld2q_f32(c->obs_coords + (size_t)j * 2u);
                    float32x4_t dx = vsubq_f32(x0, cj.val[0]);
                    float32x4_t dy = vsubq_f32(y0, cj.val[1]);
                    float32x4_t d = vsqrtq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy));
                    vst1q_f32(Ki + j, stat_vkrig_cov4(c->model, d, sill_f, inv_rng));
                }
            } else {
                for (; j + 4u <= n; j += 4u) {
                    float32x4x3_t cj = vld3q_f32(c->obs_coords + (size_t)j * 3u);
                    float32x4_t dx = vsubq_f32(x0, cj.val[0]);
                    float32x4_t dy = vsubq_f32(y0, cj.val[1]);
                    float32x4_t dz = vsubq_f32(z0, cj.val[2]);
                    float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                    vst1q_f32(Ki + j, stat_vkrig_cov4(c->model, vsqrtq_f32(d2), sill_f, inv_rng));
                }
            }
            for (; j < n; j++) {
                double d = norm_dist_d(si, c->obs_coords + (size_t)j * dim, dim);
                Ki[j] = (float)krig_cov_eval(c->model, d, c->sill, c->range);
            }
            Ki[i] = diag_val;
            if (n_bins > 0u) {
                for (uint32_t jj = 0u; jj < i; jj++) {
                    double d = norm_dist_d(si, c->obs_coords + (size_t)jj * dim, dim);
                    if (d < c->max_dist) {
                        uint32_t b = (uint32_t)((d / c->max_dist) * (double)n_bins);
                        if (b >= n_bins) b = n_bins - 1u;
                        double dz = zi - (double)c->obs_values[jj];
                        vs[b] += 0.5 * dz * dz;
                        vc[b] += 1u;
                    }
                }
            }
        } else {
            for (uint32_t j = 0u; j < n; j++) {
                if (j == i) {
                    Ki[j] = diag_val;
                    continue;
                }
                const float *sj = c->obs_coords + (size_t)j * dim;
                double d = norm_dist_d(si, sj, dim);
                Ki[j] = (float)krig_cov_eval(c->model, d, c->sill, c->range);
                if (n_bins > 0u && j < i && d < c->max_dist) {
                    uint32_t b = (uint32_t)((d / c->max_dist) * (double)n_bins);
                    if (b >= n_bins) b = n_bins - 1u;
                    double dz = zi - (double)c->obs_values[j];
                    vs[b] += 0.5 * dz * dz;
                    vc[b] += 1u;
                }
            }
        }
    }
}

typedef struct krig_qcov_ctx {
    const float *obs_coords, *query_coords;
    float *Ksq; // [n_obs * mb] row-major (rows = obs, cols = query chunk)
    uint32_t n_obs, q_start, mb, dim, parts;
    int fast_f32;
    bm_stat_cov_model model;
    double sill, range;
} krig_qcov_ctx;

static void krig_qcov_part(void *arg, uint32_t tid)
{
    krig_qcov_ctx *c = (krig_qcov_ctx *)arg;
    uint32_t i0 = (uint32_t)(((uint64_t)c->n_obs * tid) / c->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)c->n_obs * (tid + 1u)) / c->parts);
    const uint32_t dim = c->dim, mb = c->mb;
    const float sill_f = (float)c->sill;
    const float inv_rng = (float)(1.0 / c->range);
    const float *qbase = c->query_coords + (size_t)c->q_start * dim;
    for (uint32_t i = i0; i < i1; i++) {
        const float *si = c->obs_coords + (size_t)i * dim;
        float *row = c->Ksq + (size_t)i * mb;
        uint32_t j = 0u;
        if (c->fast_f32) {
            float32x4_t x0 = vdupq_n_f32(si[0]);
            float32x4_t y0 = vdupq_n_f32(si[1]);
            float32x4_t z0 = dim > 2u ? vdupq_n_f32(si[2]) : vdupq_n_f32(0.0f);
            if (dim == 2u) {
                for (; j + 4u <= mb; j += 4u) {
                    float32x4x2_t qj = vld2q_f32(qbase + (size_t)j * 2u);
                    float32x4_t dx = vsubq_f32(x0, qj.val[0]);
                    float32x4_t dy = vsubq_f32(y0, qj.val[1]);
                    float32x4_t d = vsqrtq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy));
                    vst1q_f32(row + j, stat_vkrig_cov4(c->model, d, sill_f, inv_rng));
                }
            } else {
                for (; j + 4u <= mb; j += 4u) {
                    float32x4x3_t qj = vld3q_f32(qbase + (size_t)j * 3u);
                    float32x4_t dx = vsubq_f32(x0, qj.val[0]);
                    float32x4_t dy = vsubq_f32(y0, qj.val[1]);
                    float32x4_t dz = vsubq_f32(z0, qj.val[2]);
                    float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                    vst1q_f32(row + j, stat_vkrig_cov4(c->model, vsqrtq_f32(d2), sill_f, inv_rng));
                }
            }
        }
        for (; j < mb; j++) {
            const float *qj = qbase + (size_t)j * dim;
            double d = norm_dist_d(si, qj, dim);
            row[j] = (float)krig_cov_eval(c->model, d, c->sill, c->range);
        }
    }
}

typedef struct krig_qfin_ctx {
    const float *Ksq;   // original K_{S, Q} [n_obs * mb]
    const float *A_mat; // L^{-1} K_{S, Q} [n_obs * mb]
    const float *query_coords;
    const float *alpha_w; // [n_obs]
    const float *Vf;      // [n_obs * trend_p]
    const double *beta_gls;
    const double *Lf;     // [trend_p * trend_p]
    float *pred_out, *var_out;
    uint32_t n_obs, q_start, mb, dim, trend_p, parts;
    double sill;
    double *ssq_sc, *ssq_ss, *peak, *psum;
    _Atomic uint32_t bad;
} krig_qfin_ctx;

static void krig_qfin_part(void *arg, uint32_t tid)
{
    krig_qfin_ctx *c = (krig_qfin_ctx *)arg;
    uint32_t j0 = (uint32_t)(((uint64_t)c->mb * tid) / c->parts);
    uint32_t j1 = (uint32_t)(((uint64_t)c->mb * (tid + 1u)) / c->parts);
    const uint32_t n = c->n_obs, mb = c->mb, tp = c->trend_p;
    double sc = 0.0, ss = 0.0, pk = 0.0, ps = 0.0;

    // Row-major cache-friendly 64-query blocks eliminate stride-mb cache thrashing!
    float pred_b[64], asq_b[64], vfa_b[4][64];
    for (uint32_t jb = j0; jb < j1; jb += 64u) {
        uint32_t cnt = (j1 - jb) < 64u ? (j1 - jb) : 64u;
        memset(pred_b, 0, cnt * sizeof(float));
        memset(asq_b, 0, cnt * sizeof(float));
        for (uint32_t k = 0u; k < tp; k++) memset(vfa_b[k], 0, cnt * sizeof(float));

        for (uint32_t i = 0u; i < n; i++) {
            const float *kr = c->Ksq + (size_t)i * mb + jb;
            const float *ar = c->A_mat + (size_t)i * mb + jb;
            const float awi = c->alpha_w[i];
            const float *vfi = c->Vf + (size_t)i * tp;
            float32x4_t vaw = vdupq_n_f32(awi);
            float32x4_t vf0 = vdupq_n_f32(vfi[0]);
            uint32_t t = 0u;
            if (tp == 1u) {
                for (; t + 4u <= cnt; t += 4u) {
                    float32x4_t kv = vld1q_f32(kr + t);
                    float32x4_t av = vld1q_f32(ar + t);
                    vst1q_f32(pred_b + t, vfmaq_f32(vld1q_f32(pred_b + t), kv, vaw));
                    vst1q_f32(asq_b + t, vfmaq_f32(vld1q_f32(asq_b + t), av, av));
                    vst1q_f32(vfa_b[0] + t, vfmaq_f32(vld1q_f32(vfa_b[0] + t), av, vf0));
                }
            } else {
                for (; t + 4u <= cnt; t += 4u) {
                    float32x4_t kv = vld1q_f32(kr + t);
                    float32x4_t av = vld1q_f32(ar + t);
                    vst1q_f32(pred_b + t, vfmaq_f32(vld1q_f32(pred_b + t), kv, vaw));
                    vst1q_f32(asq_b + t, vfmaq_f32(vld1q_f32(asq_b + t), av, av));
                    for (uint32_t k = 0u; k < tp; k++) {
                        vst1q_f32(vfa_b[k] + t,
                                  vfmaq_f32(vld1q_f32(vfa_b[k] + t), av,
                                            vdupq_n_f32(vfi[k])));
                    }
                }
            }
            for (; t < cnt; t++) {
                float kij = kr[t], aij = ar[t];
                pred_b[t] = fmaf(kij, awi, pred_b[t]);
                asq_b[t] = fmaf(aij, aij, asq_b[t]);
                for (uint32_t k = 0u; k < tp; k++) vfa_b[k][t] = fmaf(vfi[k], aij, vfa_b[k][t]);
            }
        }

        for (uint32_t t = 0u; t < cnt; t++) {
            uint32_t qidx = c->q_start + jb + t;
            const float *qc = c->query_coords + (size_t)qidx * c->dim;
            double f[4] = {1.0, 0.0, 0.0, 0.0};
            if (tp > 1u) {
                f[1] = (double)qc[0];
                f[2] = (double)qc[1];
                if (tp > 3u) f[3] = (double)qc[2];
            }
            double pred = (double)pred_b[t];
            for (uint32_t k = 0u; k < tp; k++) pred += f[k] * c->beta_gls[k];
            double u[4] = {0.0, 0.0, 0.0, 0.0};
            double lagr = 0.0;
            for (uint32_t k = 0u; k < tp; k++) {
                double s = f[k] - (double)vfa_b[k][t];
                for (uint32_t l = 0u; l < k; l++) s -= c->Lf[(size_t)k * tp + l] * u[l];
                u[k] = s / c->Lf[(size_t)k * tp + k];
                lagr += u[k] * u[k];
            }
            double kv = c->sill - (double)asq_b[t] + lagr;
            if (kv < 0.0 && kv > -1e-4 * c->sill) kv = 0.0;
            if (!isfinite(pred) || !isfinite(kv)) {
                atomic_store_explicit(&c->bad, 1u, memory_order_relaxed);
                return;
            }
            if (kv < 0.0) kv = 0.0;
            c->pred_out[qidx] = (float)pred;
            c->var_out[qidx] = (float)kv;
            ps += pred;
            if (fabs(pred) > pk) pk = fabs(pred);
            ssq_add_d(&sc, &ss, pred);
        }
    }
    c->ssq_sc[tid] = sc;
    c->ssq_ss[tid] = ss;
    c->peak[tid] = pk;
    c->psum[tid] = ps;
}

static int coords_safe_f32(const float *p, size_t cnt, double range)
{
    if (!(range >= 1e-6 && range <= 1e6)) return 0;
    for (size_t i = 0u; i < cnt; i++) {
        float a = fabsf(p[i]);
        if (a > 1e6f) return 0;
    }
    return 1;
}

// Evaluates Kriging predictions + variances for query range [q0, q1) given
// pre-factored lower-triangular Cholesky L[n_obs * n_obs], dual weights
// alpha_w[n_obs], Vf[n_obs * trend_p], beta_gls[trend_p], and Lf[trend_p^2].
STAT_HIDDEN bm_status bm_stat_cpu_kriging_query_range(
    const float *obs_coords, const float *query_coords, const float *L,
    const float *alpha_w, const float *Vf, const double *beta_gls,
    const double *Lf, float *pred_out, float *var_out, uint32_t n_obs,
    uint32_t q0, uint32_t q1, uint32_t dim, uint32_t trend_p,
    bm_stat_cov_model model, double sill, double range, uint32_t threads_req,
    double *sum_out, double *ssq_sc_out, double *ssq_ss_out, double *peak_out)
{
    uint32_t span = q1 > q0 ? (q1 - q0) : 0u;
    double tot_sc = 0.0, tot_ss = 0.0, tot_pk = 0.0, tot_sum = 0.0;
    if (span == 0u) {
        if (sum_out != NULL) *sum_out = 0.0;
        if (ssq_sc_out != NULL) *ssq_sc_out = 0.0;
        if (ssq_ss_out != NULL) *ssq_ss_out = 0.0;
        if (peak_out != NULL) *peak_out = 0.0;
        return BM_OK;
    }

    // Chunk queries to keep Ksq + A_mat <= 32 MiB inside L2/SLC
    uint32_t max_mb = (uint32_t)((16u * 1024u * 1024u) /
                                 ((size_t)n_obs * 2u * sizeof(float)));
    if (max_mb < 64u) max_mb = 64u;
    if (max_mb > 1024u) max_mb = 1024u;
    if (max_mb > span) max_mb = span;

    int slot = -1;
    float *ws = (float *)stat_scratch_alloc(
        (size_t)n_obs * max_mb * 2u * sizeof(float), &slot);
    if (ws == NULL) return BM_ERR_MEMORY;
    float *Ksq = ws;
    float *A_mat = ws + (size_t)n_obs * max_mb;

    uint32_t cparts = resolve_threads(threads_req, n_obs, 32u);
    uint32_t fparts = resolve_threads(threads_req, max_mb, 32u);
    uint32_t trsm_thr = threads_req == 0u ? 0u : threads_req;
    int fast_f32 = coords_safe_f32(obs_coords, (size_t)n_obs * dim, range) &&
                   coords_safe_f32(query_coords + (size_t)q0 * dim,
                                   (size_t)span * dim, range);

    for (uint32_t qs = q0; qs < q1; qs += max_mb) {
        uint32_t mb = (q1 - qs) < max_mb ? (q1 - qs) : max_mb;
        krig_qcov_ctx qc = {obs_coords, query_coords, Ksq, n_obs, qs, mb, dim,
                            cparts, fast_f32, model, sill, range};
        if (cparts == 1u) krig_qcov_part(&qc, 0u);
        else bm_sme_pool_run(krig_qcov_part, &qc, cparts);

        memcpy(A_mat, Ksq, (size_t)n_obs * mb * sizeof(float));
        bm_status tst = bm_cpu_strsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER,
                                     BM_LAPACK_NO_TRANS, BM_LAPACK_NON_UNIT,
                                     n_obs, mb, 1.0f, L, n_obs, A_mat, mb,
                                     trsm_thr);
        if (tst != BM_OK) {
            stat_scratch_free(ws, slot);
            return tst;
        }

        double sc_p[BM_STAT_MAX_THREADS], ss_p[BM_STAT_MAX_THREADS];
        double pk_p[BM_STAT_MAX_THREADS], sum_p[BM_STAT_MAX_THREADS];
        uint32_t fp = fparts < mb ? fparts : mb;
        if (fp < 1u) fp = 1u;
        krig_qfin_ctx fc = {Ksq, A_mat, query_coords, alpha_w, Vf, beta_gls, Lf,
                            pred_out, var_out, n_obs, qs, mb, dim, trend_p, fp,
                            sill, sc_p, ss_p, pk_p, sum_p, 0u};
        atomic_init(&fc.bad, 0u);
        if (fp == 1u) krig_qfin_part(&fc, 0u);
        else bm_sme_pool_run(krig_qfin_part, &fc, fp);
        if (atomic_load_explicit(&fc.bad, memory_order_relaxed) != 0u) {
            stat_scratch_free(ws, slot);
            return BM_ERR_NONFINITE;
        }
        for (uint32_t t = 0u; t < fp; t++) {
            ssq_merge_d(&tot_sc, &tot_ss, sc_p[t], ss_p[t]);
            if (pk_p[t] > tot_pk) tot_pk = pk_p[t];
            tot_sum += sum_p[t];
        }
    }

    if (sum_out != NULL) *sum_out = tot_sum;
    if (ssq_sc_out != NULL) *ssq_sc_out = tot_sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = tot_ss;
    if (peak_out != NULL) *peak_out = tot_pk;
    stat_scratch_free(ws, slot);
    return BM_OK;
}

// Factors K = L L^T and computes GLS dual weights alpha_w, Vf, beta_gls, Lf
// plus optional empirical variogram. Used by CPU and HETERO.
STAT_HIDDEN bm_status bm_stat_cpu_kriging_setup(
    const float *obs_coords, const float *obs_values,
    const bm_stat_kriging_params *params, float *L_out, float *alpha_w_out,
    float *Vf_out, double *beta_gls_out, double *Lf_out, float *vario_out,
    uint32_t *vario_cnt_out)
{
    const uint32_t n = params->n_obs, dim = params->dim;
    const uint32_t tp = params->trend_order == 0u ? 1u : (dim + 1u);
    const uint32_t n_bins = (params->n_vario_bins > 0u &&
                             (vario_out != NULL || vario_cnt_out != NULL))
                                ? params->n_vario_bins
                                : 0u;
    const double max_dist = params->vario_max_dist > 0.0f
                                ? (double)params->vario_max_dist
                                : (2.0 * (double)params->range);

    uint32_t parts = resolve_threads(params->threads, n, 32u);
    double *vsum_p = NULL;
    uint32_t *vcnt_p = NULL;
    if (n_bins > 0u) {
        vsum_p = (double *)calloc((size_t)parts * n_bins, sizeof(double));
        vcnt_p = (uint32_t *)calloc((size_t)parts * n_bins, sizeof(uint32_t));
        if (vsum_p == NULL || vcnt_p == NULL) {
            free(vsum_p);
            free(vcnt_p);
            return BM_ERR_MEMORY;
        }
    }

    int fast_f32 = coords_safe_f32(obs_coords, (size_t)n * dim, (double)params->range);
    krig_build_k_ctx bc = {obs_coords, obs_values, L_out, n, dim, n_bins, parts,
                           fast_f32, params->model, (double)params->sill,
                           (double)params->range, (double)params->nugget,
                           max_dist, vsum_p, vcnt_p};
    if (parts == 1u) krig_build_k_part(&bc, 0u);
    else bm_sme_pool_run(krig_build_k_part, &bc, parts);

    if (n_bins > 0u) {
        for (uint32_t b = 0u; b < n_bins; b++) {
            double s = 0.0;
            uint32_t cnt = 0u;
            for (uint32_t t = 0u; t < parts; t++) {
                s += vsum_p[(size_t)t * n_bins + b];
                cnt += vcnt_p[(size_t)t * n_bins + b];
            }
            if (vario_out != NULL) vario_out[b] = cnt > 0u ? (float)(s / (double)cnt) : 0.0f;
            if (vario_cnt_out != NULL) vario_cnt_out[b] = cnt;
        }
        free(vsum_p);
        free(vcnt_p);
    }

    // Cholesky K = L L^T via baremetal bm_cpu_spotrf (zero Apple calls)
    int32_t potrf_info = 0;
    bm_status st = bm_cpu_spotrf(BM_LAPACK_LOWER, n, L_out, n, &potrf_info,
                                 params->threads == 0u ? 0u : params->threads);
    if (st != BM_OK) return st;
    if (potrf_info != 0) return BM_ERR_RANGE;

    // Build [F | z] (n x (tp + 1)) and solve L * [Vf | vz] = [F | z]
    const uint32_t nrhs = tp + 1u;
    int fslot = -1;
    float *FZ = (float *)stat_scratch_alloc((size_t)n * nrhs * sizeof(float),
                                            &fslot);
    if (FZ == NULL) return BM_ERR_MEMORY;
    for (uint32_t i = 0u; i < n; i++) {
        float *row = FZ + (size_t)i * nrhs;
        row[0] = 1.0f;
        if (tp > 1u) {
            const float *si = obs_coords + (size_t)i * dim;
            row[1] = si[0];
            row[2] = si[1];
            if (tp > 3u) row[3] = si[2];
        }
        row[tp] = obs_values[i];
    }
    st = bm_cpu_strsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER, BM_LAPACK_NO_TRANS,
                      BM_LAPACK_NON_UNIT, n, nrhs, 1.0f, L_out, n, FZ, nrhs,
                      params->threads == 0u ? 0u : params->threads);
    if (st != BM_OK) {
        stat_scratch_free(FZ, fslot);
        return st;
    }

    // Form G_F = Vf^T Vf (tp x tp) and rhs_F = Vf^T vz
    double Gf[16], rhs_f[4];
    memset(Gf, 0, sizeof Gf);
    memset(rhs_f, 0, sizeof rhs_f);
    for (uint32_t i = 0u; i < n; i++) {
        const float *row = FZ + (size_t)i * nrhs;
        double vzi = (double)row[tp];
        for (uint32_t a = 0u; a < tp; a++) {
            float vfa = row[a];
            Vf_out[(size_t)i * tp + a] = vfa;
            rhs_f[a] += (double)vfa * vzi;
            for (uint32_t b = 0u; b <= a; b++) {
                Gf[(size_t)a * tp + b] += (double)vfa * (double)row[b];
            }
        }
    }
    for (uint32_t a = 0u; a < tp; a++) {
        for (uint32_t b = 0u; b < a; b++) Gf[(size_t)b * tp + a] = Gf[(size_t)a * tp + b];
    }
    if (!chol_factor_d(Gf, tp)) {
        stat_scratch_free(FZ, fslot);
        return BM_ERR_RANGE;
    }
    memcpy(Lf_out, Gf, (size_t)tp * tp * sizeof(double));
    chol_solve_d(Gf, rhs_f, beta_gls_out, tp);

    // Compute residual in whitened space: r = vz - Vf * beta_gls, then solve L^T alpha = r
    for (uint32_t i = 0u; i < n; i++) {
        const float *row = FZ + (size_t)i * nrhs;
        double s = (double)row[tp];
        for (uint32_t a = 0u; a < tp; a++) s -= (double)row[a] * beta_gls_out[a];
        alpha_w_out[i] = (float)s;
    }
    stat_scratch_free(FZ, fslot);

    st = bm_cpu_strsm(BM_LAPACK_LEFT, BM_LAPACK_LOWER, BM_LAPACK_TRANS,
                      BM_LAPACK_NON_UNIT, n, 1u, 1.0f, L_out, n, alpha_w_out,
                      1u, params->threads == 0u ? 0u : params->threads);
    return st;
}

bm_status bm_cpu_stat_kriging_f32(const float *obs_coords,
                                  const float *obs_values,
                                  const float *query_coords, float *pred_out,
                                  float *var_out, float *vario_out,
                                  uint32_t *vario_cnt_out,
                                  const bm_stat_kriging_params *params,
                                  bm_stat_info *info)
{
    bm_status st = bm_stat_kriging_params_check(params);
    if (st != BM_OK) return st;
    if (obs_coords == NULL || obs_values == NULL || query_coords == NULL ||
        pred_out == NULL || var_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t n = params->n_obs, m = params->n_query, dim = params->dim;
    const uint32_t tp = params->trend_order == 0u ? 1u : (dim + 1u);
    const size_t vb = (size_t)params->n_vario_bins;
    const stat_ptr_range outs[] = {
        {pred_out, (size_t)m * sizeof(float)},
        {var_out, (size_t)m * sizeof(float)},
        {vario_out, (vario_out != NULL && vb > 0u) ? vb * sizeof(float) : 0u},
        {vario_cnt_out,
         (vario_cnt_out != NULL && vb > 0u) ? vb * sizeof(uint32_t) : 0u},
    };
    const stat_ptr_range ins[] = {
        {obs_coords, (size_t)n * dim * sizeof(float)},
        {obs_values, (size_t)n * sizeof(float)},
        {query_coords, (size_t)m * dim * sizeof(float)},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;

    for (size_t i = 0u; i < (size_t)n * dim; i++) {
        if (!isfinite(obs_coords[i])) return BM_ERR_NONFINITE;
    }
    for (uint32_t i = 0u; i < n; i++) {
        if (!isfinite(obs_values[i])) return BM_ERR_NONFINITE;
    }
    for (size_t i = 0u; i < (size_t)m * dim; i++) {
        if (!isfinite(query_coords[i])) return BM_ERR_NONFINITE;
    }

    float *L = (float *)malloc((size_t)n * n * sizeof(float));
    float *alpha_w = (float *)malloc((size_t)n * sizeof(float));
    float *Vf = (float *)malloc((size_t)n * tp * sizeof(float));
    if (L == NULL || alpha_w == NULL || Vf == NULL) {
        free(L);
        free(alpha_w);
        free(Vf);
        return BM_ERR_MEMORY;
    }
    double beta_gls[4], Lf[16];
    st = bm_stat_cpu_kriging_setup(obs_coords, obs_values, params, L, alpha_w,
                                   Vf, beta_gls, Lf, vario_out, vario_cnt_out);
    if (st != BM_OK) {
        free(L);
        free(alpha_w);
        free(Vf);
        return st;
    }

    double tot_sum = 0.0, tot_sc = 0.0, tot_ss = 0.0, tot_pk = 0.0;
    st = bm_stat_cpu_kriging_query_range(
        obs_coords, query_coords, L, alpha_w, Vf, beta_gls, Lf, pred_out,
        var_out, n, 0u, m, dim, tp, params->model, (double)params->sill,
        (double)params->range, params->threads, &tot_sum, &tot_sc, &tot_ss,
        &tot_pk);
    free(L);
    free(alpha_w);
    free(Vf);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = m;
        info->iterations = 1u;
        info->counts[0] = n;
        info->counts[1] = m;
        info->total_value = tot_sum;
        info->aux_value = beta_gls[0];
        info->output_rms = ssq_rms_d(tot_sc, tot_ss, m);
        info->output_peak = tot_pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 5. Batched Spectral Linear Mixed-Effects Model (LMM) Exact REML / ML & BLUP
// ---------------------------------------------------------------------------

typedef struct lmm_grid_data {
    uint32_t G, n, p;
    double logdet_XtX;
    double h2_grid[BM_STAT_MAX_LMM_GRID];
    double logdet_const[BM_STAT_MAX_LMM_GRID]; // L0 + (REML ? Lx - log|XtX| : 0)
    float *W_grid; // [G * n]
    float *Q_grid; // [G * p * n] where Q_g[k, i] = (W_g * UtX * L_g^{-T})[i, k]
    double A0[BM_STAT_MAX_LMM_P * BM_STAT_MAX_LMM_P];
    double L0_mat[BM_STAT_MAX_LMM_P * BM_STAT_MAX_LMM_P];
    double logdet_h0; // at h2 = 0 (for LRT)
} lmm_grid_data;

static bm_status lmm_eval_single_h2(
    const float *UtX, const float *yi, const float *eig, uint32_t n, uint32_t p,
    bm_stat_lmm_criterion crit, double logdet_XtX, double h2, double *ll_out,
    double *sigma2_out, double *beta_out, double *se_out)
{
    double A[BM_STAT_MAX_LMM_P * BM_STAT_MAX_LMM_P];
    double c[BM_STAT_MAX_LMM_P];
    double L[BM_STAT_MAX_LMM_P * BM_STAT_MAX_LMM_P];
    double b[BM_STAT_MAX_LMM_P];
    memset(A, 0, (size_t)p * p * sizeof(double));
    memset(c, 0, (size_t)p * sizeof(double));

    double L0 = 0.0, yWy = 0.0;
    const double omh = 1.0 - h2;
    for (uint32_t i = 0u; i < n; i++) {
        double vi = h2 * (double)eig[i] + omh;
        if (!(vi > 0.0) || !isfinite(vi)) return BM_ERR_RANGE;
        double wi = 1.0 / vi;
        L0 += log(vi);
        double yv = (double)yi[i];
        double wy = wi * yv;
        yWy += wy * yv;
        const float *xi = UtX + (size_t)i * p;
        for (uint32_t u = 0u; u < p; u++) {
            double xu = (double)xi[u];
            c[u] += wy * xu;
            double wxu = wi * xu;
            double *Au = A + (size_t)u * p;
            for (uint32_t v = 0u; v <= u; v++) Au[v] += wxu * (double)xi[v];
        }
    }
    for (uint32_t u = 0u; u < p; u++) {
        for (uint32_t v = 0u; v < u; v++) A[(size_t)v * p + u] = A[(size_t)u * p + v];
    }
    memcpy(L, A, (size_t)p * p * sizeof(double));
    if (!chol_factor_d(L, p)) return BM_ERR_RANGE;
    double Lx = 0.0;
    for (uint32_t u = 0u; u < p; u++) Lx += 2.0 * log(L[(size_t)u * p + u]);

    // Forward solve L * z = c -> c^T A^{-1} c = ||z||^2, and backward solve L^T b = z
    double z[BM_STAT_MAX_LMM_P];
    double quad = 0.0;
    for (uint32_t u = 0u; u < p; u++) {
        double s = c[u];
        for (uint32_t k = 0u; k < u; k++) s -= L[(size_t)u * p + k] * z[k];
        z[u] = s / L[(size_t)u * p + u];
        quad += z[u] * z[u];
    }
    double rss = yWy - quad;
    if (rss < 1e-30 * (1.0 + yWy)) rss = 1e-30 * (1.0 + yWy);

    double dof = (crit == BM_STAT_LMM_REML) ? (double)(n - p) : (double)n;
    double s2 = rss / dof;
    double pen = (crit == BM_STAT_LMM_REML) ? (L0 + Lx - logdet_XtX) : L0;
    double ll = -0.5 * (dof * (STAT_LOG_2PI + 1.0 + log(s2)) + pen);
    if (!isfinite(ll)) return BM_ERR_NONFINITE;
    *ll_out = ll;
    if (sigma2_out != NULL) *sigma2_out = s2;

    if (beta_out != NULL || se_out != NULL) {
        for (uint32_t uu = p; uu > 0u; uu--) {
            uint32_t u = uu - 1u;
            double s = z[u];
            for (uint32_t k = u + 1u; k < p; k++) s -= L[(size_t)k * p + u] * b[k];
            b[u] = s / L[(size_t)u * p + u];
        }
        if (beta_out != NULL) memcpy(beta_out, b, (size_t)p * sizeof(double));
        if (se_out != NULL) {
            double inv_d[BM_STAT_MAX_LMM_P], col[BM_STAT_MAX_LMM_P];
            chol_inv_diag_d(L, inv_d, col, p);
            for (uint32_t u = 0u; u < p; u++) {
                se_out[u] = sqrt(s2 * (inv_d[u] > 0.0 ? inv_d[u] : 0.0));
            }
        }
    }
    return BM_OK;
}

static bm_status lmm_build_grid(const float *UtX, const float *eig, uint32_t n,
                                uint32_t p, bm_stat_lmm_criterion crit,
                                uint32_t G, float h2_min, float h2_max,
                                lmm_grid_data *gd)
{
    memset(gd, 0, sizeof *gd);
    gd->G = G;
    gd->n = n;
    gd->p = p;
    gd->W_grid = (float *)malloc((size_t)G * n * sizeof(float));
    gd->Q_grid = (float *)malloc((size_t)G * p * n * sizeof(float));
    if (gd->W_grid == NULL || gd->Q_grid == NULL) {
        free(gd->W_grid);
        free(gd->Q_grid);
        gd->W_grid = NULL;
        gd->Q_grid = NULL;
        return BM_ERR_MEMORY;
    }

    // Compute exact log|X^T X| once (at h2 = 0, W = I)
    memset(gd->A0, 0, (size_t)p * p * sizeof(double));
    for (uint32_t i = 0u; i < n; i++) {
        const float *xi = UtX + (size_t)i * p;
        for (uint32_t u = 0u; u < p; u++) {
            double xu = (double)xi[u];
            for (uint32_t v = 0u; v <= u; v++) {
                gd->A0[(size_t)u * p + v] += xu * (double)xi[v];
            }
        }
    }
    for (uint32_t u = 0u; u < p; u++) {
        for (uint32_t v = 0u; v < u; v++) {
            gd->A0[(size_t)v * p + u] = gd->A0[(size_t)u * p + v];
        }
    }
    memcpy(gd->L0_mat, gd->A0, (size_t)p * p * sizeof(double));
    if (!chol_factor_d(gd->L0_mat, p)) {
        free(gd->W_grid);
        free(gd->Q_grid);
        return BM_ERR_RANGE;
    }
    double ld0 = 0.0;
    for (uint32_t u = 0u; u < p; u++) ld0 += 2.0 * log(gd->L0_mat[(size_t)u * p + u]);
    gd->logdet_XtX = ld0;
    gd->logdet_h0 = 0.0; // at h2=0: L0=0 and Lx - log|XtX| = 0

    double A[BM_STAT_MAX_LMM_P * BM_STAT_MAX_LMM_P];
    double L[BM_STAT_MAX_LMM_P * BM_STAT_MAX_LMM_P];
    for (uint32_t g = 0u; g < G; g++) {
        double h2 = (double)h2_min +
                    ((double)h2_max - (double)h2_min) * ((double)g / (double)(G - 1u));
        gd->h2_grid[g] = h2;
        const double omh = 1.0 - h2;
        float *Wg = gd->W_grid + (size_t)g * n;
        memset(A, 0, (size_t)p * p * sizeof(double));
        double L0 = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            double vi = h2 * (double)eig[i] + omh;
            if (!(vi > 0.0) || !isfinite(vi)) {
                free(gd->W_grid);
                free(gd->Q_grid);
                return BM_ERR_RANGE;
            }
            double wi = 1.0 / vi;
            Wg[i] = (float)wi;
            L0 += log(vi);
            const float *xi = UtX + (size_t)i * p;
            for (uint32_t u = 0u; u < p; u++) {
                double wxu = wi * (double)xi[u];
                for (uint32_t v = 0u; v <= u; v++) {
                    A[(size_t)u * p + v] += wxu * (double)xi[v];
                }
            }
        }
        for (uint32_t u = 0u; u < p; u++) {
            for (uint32_t v = 0u; v < u; v++) A[(size_t)v * p + u] = A[(size_t)u * p + v];
        }
        memcpy(L, A, (size_t)p * p * sizeof(double));
        if (!chol_factor_d(L, p)) {
            free(gd->W_grid);
            free(gd->Q_grid);
            return BM_ERR_RANGE;
        }
        double Lx = 0.0;
        for (uint32_t u = 0u; u < p; u++) Lx += 2.0 * log(L[(size_t)u * p + u]);
        gd->logdet_const[g] =
            (crit == BM_STAT_LMM_REML) ? (L0 + Lx - ld0) : L0;

        // Solve L * q_i = w_i * x_i for each i -> store Q_grid[g, k, i]
        float *Qg = gd->Q_grid + (size_t)g * p * n;
        for (uint32_t i = 0u; i < n; i++) {
            double wi = (double)Wg[i];
            const float *xi = UtX + (size_t)i * p;
            double qv[BM_STAT_MAX_LMM_P];
            for (uint32_t k = 0u; k < p; k++) {
                double s = wi * (double)xi[k];
                for (uint32_t l = 0u; l < k; l++) s -= L[(size_t)k * p + l] * qv[l];
                qv[k] = s / L[(size_t)k * p + k];
                Qg[(size_t)k * n + i] = (float)qv[k];
            }
        }
    }
    return BM_OK;
}

typedef struct lmm_batch_ctx {
    const float *UtX, *UtY, *eig;
    const lmm_grid_data *gd;
    float *beta_out, *h2_out, *ll_out, *s2_out, *se_out, *lrt_out, *pval_out,
        *blup_out;
    uint32_t b0, b1, brent_iters, parts;
    bm_stat_lmm_criterion crit;
    double *ssq_sc, *ssq_ss, *peak, *sum;
    _Atomic uint32_t flags;
} lmm_batch_ctx;

static void lmm_batch_part(void *arg, uint32_t tid)
{
    lmm_batch_ctx *c = (lmm_batch_ctx *)arg;
    uint32_t span = c->b1 - c->b0;
    uint32_t a = c->b0 + (uint32_t)(((uint64_t)span * tid) / c->parts);
    uint32_t b_end = c->b0 + (uint32_t)(((uint64_t)span * (tid + 1u)) / c->parts);
    const lmm_grid_data *gd = c->gd;
    const uint32_t n = gd->n, p = gd->p, G = gd->G;
    const double dof =
        (c->crit == BM_STAT_LMM_REML) ? (double)(n - p) : (double)n;
    const double inv_phi = 0.6180339887498948482; // (sqrt(5) - 1) / 2

    int y2slot = -1;
    float *y2 = (float *)stat_scratch_alloc((size_t)n * sizeof(float), &y2slot);
    if (y2 == NULL) {
        atomic_fetch_or_explicit(&c->flags, STAT_ST_MEMORY,
                                 memory_order_relaxed);
        return;
    }

    double sc = 0.0, ss = 0.0, pk = 0.0, lsum = 0.0;
    for (uint32_t b = a; b < b_end; b++) {
        const float *yb = c->UtY + (size_t)b * n;
        // Validate finiteness of trait y_b and precompute y_b^2
        uint32_t i = 0u;
        for (; i + 4u <= n; i += 4u) {
            float32x4_t vy = vld1q_f32(yb + i);
            vst1q_f32(y2 + i, vmulq_f32(vy, vy));
        }
        for (; i < n; i++) y2[i] = yb[i] * yb[i];
        int nf = 0;
        for (uint32_t k = 0u; k < n; k++) {
            if (!isfinite(yb[k])) {
                nf = 1;
                break;
            }
        }
        if (nf) {
            atomic_fetch_or_explicit(&c->flags, STAT_ST_NONFINITE,
                                     memory_order_relaxed);
            break;
        }

        // 1. Evaluate all G shared grid points via NEON dot products
        uint32_t best_g = 0u;
        double best_ll = -DBL_MAX;
        for (uint32_t g = 0u; g < G; g++) {
            const float *Wg = gd->W_grid + (size_t)g * n;
            const float *Qg = gd->Q_grid + (size_t)g * p * n;
            float32x4_t acc_y = vdupq_n_f32(0.0f);
            uint32_t k = 0u;
            for (; k + 4u <= n; k += 4u) {
                acc_y = vfmaq_f32(acc_y, vld1q_f32(y2 + k), vld1q_f32(Wg + k));
            }
            double yWy = (double)vaddvq_f32(acc_y);
            for (; k < n; k++) yWy += (double)y2[k] * (double)Wg[k];

            double quad = 0.0;
            for (uint32_t j = 0u; j < p; j++) {
                const float *Qgj = Qg + (size_t)j * n;
                float32x4_t aq = vdupq_n_f32(0.0f);
                uint32_t t = 0u;
                for (; t + 4u <= n; t += 4u) {
                    aq = vfmaq_f32(aq, vld1q_f32(yb + t), vld1q_f32(Qgj + t));
                }
                double zj = (double)vaddvq_f32(aq);
                for (; t < n; t++) zj += (double)yb[t] * (double)Qgj[t];
                quad += zj * zj;
            }
            double rss = yWy - quad;
            if (rss < 1e-30 * (1.0 + yWy)) rss = 1e-30 * (1.0 + yWy);
            double ll = -0.5 * (dof * (STAT_LOG_2PI + 1.0 + log(rss / dof)) +
                                gd->logdet_const[g]);
            if (ll > best_ll) {
                best_ll = ll;
                best_g = g;
            }
        }

        // 2. Golden-section refinement around best_g
        double lo = best_g > 0u ? gd->h2_grid[best_g - 1u] : gd->h2_grid[0];
        double hi = (best_g + 1u < G) ? gd->h2_grid[best_g + 1u]
                                      : gd->h2_grid[G - 1u];
        double best_h2 = gd->h2_grid[best_g];
        if (c->brent_iters > 0u && hi > lo) {
            double x1 = hi - inv_phi * (hi - lo);
            double x2 = lo + inv_phi * (hi - lo);
            double f1 = -DBL_MAX, f2 = -DBL_MAX;
            lmm_eval_single_h2(c->UtX, yb, c->eig, n, p, c->crit,
                               gd->logdet_XtX, x1, &f1, NULL, NULL, NULL);
            lmm_eval_single_h2(c->UtX, yb, c->eig, n, p, c->crit,
                               gd->logdet_XtX, x2, &f2, NULL, NULL, NULL);
            for (uint32_t it = 0u; it < c->brent_iters; it++) {
                if (f1 > f2) {
                    hi = x2;
                    x2 = x1;
                    f2 = f1;
                    x1 = hi - inv_phi * (hi - lo);
                    lmm_eval_single_h2(c->UtX, yb, c->eig, n, p, c->crit,
                                       gd->logdet_XtX, x1, &f1, NULL, NULL,
                                       NULL);
                } else {
                    lo = x1;
                    x1 = x2;
                    f1 = f2;
                    x2 = lo + inv_phi * (hi - lo);
                    lmm_eval_single_h2(c->UtX, yb, c->eig, n, p, c->crit,
                                       gd->logdet_XtX, x2, &f2, NULL, NULL,
                                       NULL);
                }
            }
            if (f1 > best_ll) {
                best_ll = f1;
                best_h2 = x1;
            }
            if (f2 > best_ll) {
                best_ll = f2;
                best_h2 = x2;
            }
        }

        // 3. Final exact GLS beta, SE, sigma2, LRT, Wald p-value & spectral BLUP
        double final_ll = 0.0, final_s2 = 0.0;
        double beta_b[BM_STAT_MAX_LMM_P], se_b[BM_STAT_MAX_LMM_P];
        bm_status fst = lmm_eval_single_h2(
            c->UtX, yb, c->eig, n, p, c->crit, gd->logdet_XtX, best_h2,
            &final_ll, &final_s2, beta_b,
            (c->se_out != NULL || c->pval_out != NULL) ? se_b : NULL);
        if (fst != BM_OK) {
            atomic_fetch_or_explicit(
                &c->flags,
                fst == BM_ERR_NONFINITE ? STAT_ST_NONFINITE : STAT_ST_RANGE,
                memory_order_relaxed);
            break;
        }
        float *bdst = c->beta_out + (size_t)b * p;
        int out_bad = !isfinite((float)final_ll) || !isfinite((float)final_s2);
        for (uint32_t j = 0u; j < p; j++) {
            float bj = (float)beta_b[j];
            if (!isfinite(bj)) out_bad = 1;
            bdst[j] = bj;
            if (c->se_out != NULL) {
                float sj = (float)se_b[j];
                if (!isfinite(sj)) out_bad = 1;
                c->se_out[(size_t)b * p + j] = sj;
            }
        }
        if (out_bad) {
            atomic_fetch_or_explicit(&c->flags, STAT_ST_NONFINITE,
                                     memory_order_relaxed);
            break;
        }
        c->h2_out[b] = (float)best_h2;
        c->ll_out[b] = (float)final_ll;
        if (c->s2_out != NULL) c->s2_out[b] = (float)final_s2;

        if (c->lrt_out != NULL) {
            double ll0 = 0.0;
            if (lmm_eval_single_h2(c->UtX, yb, c->eig, n, p, c->crit,
                                   gd->logdet_XtX, 0.0, &ll0, NULL, NULL,
                                   NULL) == BM_OK) {
                double lrt = 2.0 * (final_ll - ll0);
                c->lrt_out[b] = lrt > 0.0 ? (float)lrt : 0.0f;
            } else {
                c->lrt_out[b] = 0.0f;
            }
        }
        if (c->pval_out != NULL) {
            double se_last = se_b[p - 1u];
            double z = se_last > 0.0 ? fabs(beta_b[p - 1u]) / se_last : 0.0;
            c->pval_out[b] = stat_erfc_pos_f((float)(z / STAT_SQRT2));
        }
        if (c->blup_out != NULL) {
            float *udst = c->blup_out + (size_t)b * n;
            const double omh = 1.0 - best_h2;
            for (uint32_t k = 0u; k < n; k++) {
                const float *xk = c->UtX + (size_t)k * p;
                double xb = 0.0;
                for (uint32_t j = 0u; j < p; j++) xb += (double)xk[j] * beta_b[j];
                double res = (double)yb[k] - xb;
                double d_k = (double)c->eig[k];
                double shrink = (best_h2 * d_k) / (best_h2 * d_k + omh);
                udst[k] = (float)(shrink * res);
            }
        }

        lsum += final_ll;
        if (fabs(final_ll) > pk) pk = fabs(final_ll);
        ssq_add_d(&sc, &ss, final_ll);
    }

    c->ssq_sc[tid] = sc;
    c->ssq_ss[tid] = ss;
    c->peak[tid] = pk;
    c->sum[tid] = lsum;
    stat_scratch_free(y2, y2slot);
}

STAT_HIDDEN bm_status bm_stat_cpu_lmm_range(
    const float *UtX, const float *UtY, const float *eigvals, float *beta_out,
    float *h2_out, float *loglik_out, float *sigma2_out, float *se_out,
    float *lrt_out, float *pval_out, float *blup_out,
    const bm_stat_lmm_params *params, uint32_t b0, uint32_t b1,
    double *sum_out, double *ssq_sc_out, double *ssq_ss_out, double *peak_out)
{
    uint32_t span = b1 > b0 ? (b1 - b0) : 0u;
    if (span == 0u) {
        if (sum_out != NULL) *sum_out = 0.0;
        if (ssq_sc_out != NULL) *ssq_sc_out = 0.0;
        if (ssq_ss_out != NULL) *ssq_ss_out = 0.0;
        if (peak_out != NULL) *peak_out = 0.0;
        return BM_OK;
    }
    const uint32_t G = params->grid_size == 0u ? 32u : params->grid_size;
    const uint32_t bi = params->brent_iters == 0u ? 16u : params->brent_iters;

    lmm_grid_data gd;
    bm_status st = lmm_build_grid(UtX, eigvals, params->n, params->p,
                                  params->criterion, G, params->h2_min,
                                  params->h2_max, &gd);
    if (st != BM_OK) return st;

    uint32_t parts = resolve_threads(params->threads, span, 2u);
    double sc_p[BM_STAT_MAX_THREADS], ss_p[BM_STAT_MAX_THREADS];
    double pk_p[BM_STAT_MAX_THREADS], sum_p[BM_STAT_MAX_THREADS];
    lmm_batch_ctx bc = {UtX, UtY, eigvals, &gd, beta_out, h2_out, loglik_out,
                        sigma2_out, se_out, lrt_out, pval_out, blup_out, b0, b1,
                        bi, parts, params->criterion, sc_p, ss_p, pk_p, sum_p,
                        0u};
    atomic_init(&bc.flags, 0u);
    if (parts == 1u) lmm_batch_part(&bc, 0u);
    else bm_sme_pool_run(lmm_batch_part, &bc, parts);

    free(gd.W_grid);
    free(gd.Q_grid);
    st = flags_to_status(atomic_load_explicit(&bc.flags, memory_order_relaxed));
    if (st != BM_OK) return st;

    double sc = 0.0, ss = 0.0, pk = 0.0, tot = 0.0;
    for (uint32_t t = 0u; t < parts; t++) {
        ssq_merge_d(&sc, &ss, sc_p[t], ss_p[t]);
        if (pk_p[t] > pk) pk = pk_p[t];
        tot += sum_p[t];
    }
    if (sum_out != NULL) *sum_out = tot;
    if (ssq_sc_out != NULL) *ssq_sc_out = sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = ss;
    if (peak_out != NULL) *peak_out = pk;
    return BM_OK;
}

bm_status bm_cpu_stat_lmm_reml_f32(const float *UtX, const float *UtY,
                                   const float *eigvals, float *beta_out,
                                   float *h2_out, float *loglik_out,
                                   float *sigma2_out, float *se_out,
                                   float *lrt_out, float *pval_out,
                                   float *blup_out,
                                   const bm_stat_lmm_params *params,
                                   bm_stat_info *info)
{
    bm_status st = bm_stat_lmm_params_check(params);
    if (st != BM_OK) return st;
    if (UtX == NULL || UtY == NULL || eigvals == NULL || beta_out == NULL ||
        h2_out == NULL || loglik_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t B = params->batch, n = params->n, p = params->p;
    const stat_ptr_range outs[] = {
        {beta_out, (size_t)B * p * sizeof(float)},
        {h2_out, (size_t)B * sizeof(float)},
        {loglik_out, (size_t)B * sizeof(float)},
        {sigma2_out, sigma2_out != NULL ? (size_t)B * sizeof(float) : 0u},
        {se_out, se_out != NULL ? (size_t)B * p * sizeof(float) : 0u},
        {lrt_out, lrt_out != NULL ? (size_t)B * sizeof(float) : 0u},
        {pval_out, pval_out != NULL ? (size_t)B * sizeof(float) : 0u},
        {blup_out, blup_out != NULL ? (size_t)B * n * sizeof(float) : 0u},
    };
    const stat_ptr_range ins[] = {
        {UtX, (size_t)n * p * sizeof(float)},
        {UtY, (size_t)B * n * sizeof(float)},
        {eigvals, (size_t)n * sizeof(float)},
    };
    if (check_cpu_overlaps(outs, 8u, ins, 3u)) return BM_ERR_ARG;

    // Validate finiteness FIRST across UtX, eigvals, and UtY (NONFINITE > RANGE)
    uint32_t vfl = 0u;
    for (size_t i = 0u; i < (size_t)n * p; i++) {
        if (!isfinite(UtX[i])) {
            vfl |= STAT_ST_NONFINITE;
            break;
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        if (!isfinite(eigvals[i])) vfl |= STAT_ST_NONFINITE;
        else if (eigvals[i] < 0.0f) vfl |= STAT_ST_RANGE;
    }
    if ((vfl & STAT_ST_NONFINITE) == 0u) {
        for (size_t i = 0u; i < (size_t)B * n; i++) {
            if (!isfinite(UtY[i])) {
                vfl |= STAT_ST_NONFINITE;
                break;
            }
        }
    }
    st = flags_to_status(vfl);
    if (st != BM_OK) return st;

    double sum = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_stat_cpu_lmm_range(UtX, UtY, eigvals, beta_out, h2_out, loglik_out,
                               sigma2_out, se_out, lrt_out, pval_out, blup_out,
                               params, 0u, B, &sum, &sc, &ss, &pk);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->iterations = params->brent_iters == 0u ? 16u : params->brent_iters;
        info->counts[0] = B;
        info->counts[1] = n;
        info->counts[2] = p;
        info->total_value = sum;
        info->aux_value = pk;
        info->output_rms = ssq_rms_d(sc, ss, B);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 6. Bit-Identical Parallel Wild / Rademacher / Mammen / Gaussian Bootstrap
// ---------------------------------------------------------------------------

typedef struct boot_prep_gram_ctx {
    const float *X, *y;
    float *G, *rhs;
    uint32_t n, p, parts;
    _Atomic uint32_t bad;
} boot_prep_gram_ctx;

static void boot_prep_val_part(void *arg, uint32_t tid)
{
    boot_prep_gram_ctx *c = (boot_prep_gram_ctx *)arg;
    uint32_t a = (uint32_t)(((uint64_t)c->n * tid) / c->parts);
    uint32_t b = (uint32_t)(((uint64_t)c->n * (tid + 1u)) / c->parts);
    const uint32_t p = c->p;
    for (uint32_t i = a; i < b; i++) {
        if (!isfinite(c->y[i])) {
            atomic_store_explicit(&c->bad, 1u, memory_order_relaxed);
            return;
        }
        const float *xi = c->X + (size_t)i * p;
        for (uint32_t j = 0u; j < p; j++) {
            if (!isfinite(xi[j])) {
                atomic_store_explicit(&c->bad, 1u, memory_order_relaxed);
                return;
            }
        }
    }
}

static void boot_prep_gram_part(void *arg, uint32_t tid)
{
    boot_prep_gram_ctx *c = (boot_prep_gram_ctx *)arg;
    const uint32_t n = c->n, p = c->p;
    float xu[STAT_BOOT_KBLK];
    // Striped over u; exact canonical k0 += 32 sequential FMA order in 4-wide NEON -> bit-identical!
    for (uint32_t u = tid; u < p; u += c->parts) {
        float *Gu = c->G + (size_t)u * p;
        float sr_tot = 0.0f;
        for (uint32_t v = 0u; v <= u; v++) Gu[v] = 0.0f;
        for (uint32_t k0 = 0u; k0 < n; k0 += STAT_BOOT_KBLK) {
            uint32_t kc = (n - k0) < STAT_BOOT_KBLK ? (n - k0) : STAT_BOOT_KBLK;
            float sr = 0.0f;
            for (uint32_t t = 0u; t < kc; t++) {
                float xv = c->X[(size_t)(k0 + t) * p + u];
                xu[t] = xv;
                sr = fmaf(xv, c->y[k0 + t], sr);
            }
            sr_tot += sr;
            uint32_t v = 0u;
            for (; v + 4u <= u + 1u; v += 4u) {
                float32x4_t acc = vdupq_n_f32(0.0f);
                for (uint32_t t = 0u; t < kc; t++) {
                    acc = vfmaq_f32(acc, vdupq_n_f32(xu[t]),
                                    vld1q_f32(c->X + (size_t)(k0 + t) * p + v));
                }
                vst1q_f32(Gu + v, vaddq_f32(vld1q_f32(Gu + v), acc));
            }
            for (; v <= u; v++) {
                float sg = 0.0f;
                for (uint32_t t = 0u; t < kc; t++) {
                    sg = fmaf(xu[t], c->X[(size_t)(k0 + t) * p + v], sg);
                }
                Gu[v] += sg;
            }
        }
        c->rhs[u] = sr_tot;
    }
}

typedef struct boot_prep_a_ctx {
    const float *X, *y, *beta_hat, *Ginv;
    float *A_out, *se_hc0;
    uint32_t n, p, parts;
    _Atomic uint32_t bad;
} boot_prep_a_ctx;

static void boot_prep_a_part(void *arg, uint32_t tid)
{
    boot_prep_a_ctx *c = (boot_prep_a_ctx *)arg;
    uint32_t a = (uint32_t)(((uint64_t)c->n * tid) / c->parts);
    uint32_t b = (uint32_t)(((uint64_t)c->n * (tid + 1u)) / c->parts);
    const uint32_t p = c->p;
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    uint32x4_t nf_acc = vdupq_n_u32(0u);
    for (uint32_t i = a; i < b; i++) {
        const float *xi = c->X + (size_t)i * p;
        float yh = 0.0f;
        for (uint32_t j = 0u; j < p; j++) yh = fmaf(xi[j], c->beta_hat[j], yh);
        float ei = c->y[i] - yh;
        if (!isfinite(ei)) {
            atomic_store_explicit(&c->bad, 1u, memory_order_relaxed);
            return;
        }
        float *Ai = c->A_out + (size_t)i * p;
        float32x4_t vei = vdupq_n_f32(ei);
        uint32_t j = 0u;
        for (; j + 4u <= p; j += 4u) {
            float32x4_t s = vdupq_n_f32(0.0f);
            for (uint32_t k = 0u; k < p; k++) {
                s = vfmaq_f32(s, vdupq_n_f32(xi[k]),
                              vld1q_f32(c->Ginv + (size_t)k * p + j));
            }
            float32x4_t av = vmulq_f32(vei, s);
            nf_acc = vorrq_u32(nf_acc,
                               vceqq_u32(vandq_u32(vreinterpretq_u32_f32(av), exp_mask),
                                         exp_mask));
            vst1q_f32(Ai + j, av);
        }
        for (; j < p; j++) {
            float s = 0.0f;
            for (uint32_t k = 0u; k < p; k++) {
                s = fmaf(xi[k], c->Ginv[(size_t)k * p + j], s);
            }
            float aij = ei * s;
            if (!isfinite(aij)) {
                atomic_store_explicit(&c->bad, 1u, memory_order_relaxed);
                return;
            }
            Ai[j] = aij;
        }
    }
    if (vmaxvq_u32(nf_acc) != 0u) {
        atomic_store_explicit(&c->bad, 1u, memory_order_relaxed);
    }
}

static void boot_prep_se_part(void *arg, uint32_t tid)
{
    boot_prep_a_ctx *c = (boot_prep_a_ctx *)arg;
    const uint32_t n = c->n, p = c->p;
    for (uint32_t j = tid; j < p; j += c->parts) {
        float s2 = 0.0f;
        for (uint32_t i = 0u; i < n; i++) {
            float aij = c->A_out[(size_t)i * p + j];
            s2 = fmaf(aij, aij, s2);
        }
        c->se_hc0[j] = sqrtf(s2 > 0.0f ? s2 : 0.0f);
    }
}

// Shared canonical base OLS & influence matrix A[n * p]:
//   G = X^T X + lambda * I  (chunked K=32 exact float32 FMA order)
//   beta_hat = G^{-1} X^T y
//   A[i, j] = e_i * (X G^{-1})[i, j],  se_hc0[j] = sqrt(sum_i A[i, j]^2)
// Computed identically on CPU and GPU so ALL modes are literal bit-exact.
STAT_HIDDEN bm_status bm_stat_cpu_bootstrap_prep(
    const float *X, const float *y, uint32_t n, uint32_t p, float l2_penalty,
    uint32_t threads_req, float *beta_hat_out, float *A_out, float *se_hc0_out)
{
    float G[BM_STAT_MAX_BOOT_P * BM_STAT_MAX_BOOT_P];
    float rhs[BM_STAT_MAX_BOOT_P];
    memset(G, 0, (size_t)p * p * sizeof(float));
    memset(rhs, 0, (size_t)p * sizeof(float));

    uint32_t vparts = resolve_threads(threads_req, n, 1024u);
    boot_prep_gram_ctx gc = {X, y, G, rhs, n, p, vparts, 0u};
    atomic_init(&gc.bad, 0u);
    if (vparts == 1u) boot_prep_val_part(&gc, 0u);
    else bm_sme_pool_run(boot_prep_val_part, &gc, vparts);
    if (atomic_load_explicit(&gc.bad, memory_order_relaxed) != 0u) {
        return BM_ERR_NONFINITE;
    }

    uint32_t gparts = resolve_threads(threads_req, p, 2u);
    gc.parts = gparts;
    if (gparts == 1u) boot_prep_gram_part(&gc, 0u);
    else bm_sme_pool_run(boot_prep_gram_part, &gc, gparts);

    for (uint32_t u = 0u; u < p; u++) {
        G[(size_t)u * p + u] += l2_penalty;
        for (uint32_t v = 0u; v < u; v++) G[(size_t)v * p + u] = G[(size_t)u * p + v];
    }

    // Float32 Cholesky L L^T = G (identical op-for-op with GPU boot_prep)
    float L[BM_STAT_MAX_BOOT_P * BM_STAT_MAX_BOOT_P];
    memcpy(L, G, (size_t)p * p * sizeof(float));
    for (uint32_t i = 0u; i < p; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            float s = L[(size_t)i * p + j];
            if (!isfinite(s)) return BM_ERR_NONFINITE;
            for (uint32_t k = 0u; k < j; k++) {
                s = fmaf(-L[(size_t)i * p + k], L[(size_t)j * p + k], s);
            }
            if (i == j) {
                if (!(s > 0.0f) || !isfinite(s)) return BM_ERR_RANGE;
                L[(size_t)i * p + i] = sqrtf(s);
            } else {
                L[(size_t)i * p + j] = s / L[(size_t)j * p + j];
            }
        }
    }
    // Solve L L^T beta_hat = rhs
    float tmp[BM_STAT_MAX_BOOT_P];
    for (uint32_t i = 0u; i < p; i++) {
        float s = rhs[i];
        for (uint32_t k = 0u; k < i; k++) s = fmaf(-L[(size_t)i * p + k], tmp[k], s);
        tmp[i] = s / L[(size_t)i * p + i];
    }
    for (uint32_t ii = p; ii > 0u; ii--) {
        uint32_t i = ii - 1u;
        float s = tmp[i];
        for (uint32_t k = i + 1u; k < p; k++) s = fmaf(-L[(size_t)k * p + i], beta_hat_out[k], s);
        beta_hat_out[i] = s / L[(size_t)i * p + i];
        if (!isfinite(beta_hat_out[i])) return BM_ERR_NONFINITE;
    }

    // Build G^{-1} explicitly (p <= 128) via forward/back solve of L L^T Ginv = I
    float Ginv[BM_STAT_MAX_BOOT_P * BM_STAT_MAX_BOOT_P];
    for (uint32_t col = 0u; col < p; col++) {
        float z[BM_STAT_MAX_BOOT_P];
        for (uint32_t i = 0u; i < col; i++) z[i] = 0.0f;
        z[col] = 1.0f / L[(size_t)col * p + col];
        for (uint32_t i = col + 1u; i < p; i++) {
            float s = 0.0f;
            for (uint32_t k = col; k < i; k++) s = fmaf(-L[(size_t)i * p + k], z[k], s);
            z[i] = s / L[(size_t)i * p + i];
        }
        for (uint32_t ii = p; ii > 0u; ii--) {
            uint32_t i = ii - 1u;
            float s = z[i];
            for (uint32_t k = i + 1u; k < p; k++) {
                s = fmaf(-L[(size_t)k * p + i], Ginv[(size_t)k * p + col], s);
            }
            Ginv[(size_t)i * p + col] = s / L[(size_t)i * p + i];
        }
    }

    // Compute A[i, j] = e_i * sum_k X[i, k] * Ginv[k, j] and HC0 SE in parallel
    uint32_t aparts = resolve_threads(threads_req, n, 256u);
    boot_prep_a_ctx ac = {X, y, beta_hat_out, Ginv, A_out, se_hc0_out,
                          n, p, aparts, 0u};
    atomic_init(&ac.bad, 0u);
    if (aparts == 1u) boot_prep_a_part(&ac, 0u);
    else bm_sme_pool_run(boot_prep_a_part, &ac, aparts);
    if (atomic_load_explicit(&ac.bad, memory_order_relaxed) != 0u) {
        return BM_ERR_NONFINITE;
    }

    uint32_t sparts = resolve_threads(threads_req, p, 2u);
    ac.parts = sparts;
    if (sparts == 1u) boot_prep_se_part(&ac, 0u);
    else bm_sme_pool_run(boot_prep_se_part, &ac, sparts);
    return BM_OK;
}

typedef struct boot_rep_ctx {
    const float *A;        // [n * p]
    const float *beta_hat; // [p]
    float *beta_boot;      // [n_boot * p]
    uint32_t b0, b1, n, p, parts;
    bm_stat_boot_kind kind;
    uint32_t seed_lo, seed_hi, stream_lo, stream_hi;
    _Atomic uint32_t bad;
} boot_rep_ctx;

// Generates 32 deterministic multipliers for replicate b and k-chunk blk = k0 / 32
static inline void boot_gen_chunk32(uint32_t b, uint32_t blk,
                                    bm_stat_boot_kind kind, uint32_t seed_lo,
                                    uint32_t seed_hi, uint32_t stream_lo,
                                    uint32_t stream_hi, float out32[32])
{
    if (kind == BM_STAT_BOOT_RADEMACHER) {
        // 1 Philox call produces 128 bits = 4 chunks of 32 Rademacher signs
        uint32_t grp = blk >> 2;
        uint32_t word_idx = blk & 3u;
        stat_u32x4 r = stat_philox4x32_10(b, grp, stream_lo, stream_hi, seed_lo,
                                         seed_hi);
        uint32_t w = (word_idx == 0u) ? r.x
                     : (word_idx == 1u) ? r.y
                     : (word_idx == 2u) ? r.z
                                        : r.w;
        for (uint32_t t = 0u; t < 32u; t++) {
            out32[t] = ((w >> t) & 1u) ? 1.0f : -1.0f;
        }
    } else if (kind == BM_STAT_BOOT_MAMMEN) {
        for (uint32_t q = 0u; q < 8u; q++) {
            stat_u32x4 r = stat_philox4x32_10(b, blk * 8u + q, stream_lo,
                                             stream_hi, seed_lo, seed_hi);
            out32[q * 4u + 0u] = stat_mammen_val(r.x);
            out32[q * 4u + 1u] = stat_mammen_val(r.y);
            out32[q * 4u + 2u] = stat_mammen_val(r.z);
            out32[q * 4u + 3u] = stat_mammen_val(r.w);
        }
    } else {
        for (uint32_t q = 0u; q < 8u; q++) {
            stat_u32x4 r = stat_philox4x32_10(b, blk * 8u + q, stream_lo,
                                             stream_hi, seed_lo, seed_hi);
            stat_box_muller(r.x, r.y, &out32[q * 4u + 0u], &out32[q * 4u + 1u]);
            stat_box_muller(r.z, r.w, &out32[q * 4u + 2u], &out32[q * 4u + 3u]);
        }
    }
}

static void boot_rep_part(void *arg, uint32_t tid)
{
    boot_rep_ctx *c = (boot_rep_ctx *)arg;
    uint32_t span = c->b1 - c->b0;
    uint32_t a = c->b0 + (uint32_t)(((uint64_t)span * tid) / c->parts);
    uint32_t b_end = c->b0 + (uint32_t)(((uint64_t)span * (tid + 1u)) / c->parts);
    const uint32_t n = c->n, p = c->p;
    float v[32];
    float acc[BM_STAT_MAX_BOOT_P];

    for (uint32_t b = a; b < b_end; b++) {
        memset(acc, 0, (size_t)p * sizeof(float));
        stat_u32x4 cached_r = {0u, 0u, 0u, 0u};
        for (uint32_t k0 = 0u, blk = 0u; k0 < n; k0 += STAT_BOOT_KBLK, blk++) {
            uint32_t kc = (n - k0) < STAT_BOOT_KBLK ? (n - k0) : STAT_BOOT_KBLK;
            if (c->kind == BM_STAT_BOOT_RADEMACHER) {
                uint32_t wi = blk & 3u;
                if (wi == 0u) {
                    cached_r = stat_philox4x32_10(b, blk >> 2, c->stream_lo,
                                                  c->stream_hi, c->seed_lo,
                                                  c->seed_hi);
                }
                uint32_t w = (wi == 0u) ? cached_r.x
                             : (wi == 1u) ? cached_r.y
                             : (wi == 2u) ? cached_r.z
                                          : cached_r.w;
                for (uint32_t t = 0u; t < kc; t++) v[t] = ((w >> t) & 1u) ? 1.0f : -1.0f;
            } else {
                boot_gen_chunk32(b, blk, c->kind, c->seed_lo, c->seed_hi,
                                 c->stream_lo, c->stream_hi, v);
            }
            // Exact canonical k = 0..kc-1 FMA order across 16-col & 4-col NEON strips:
            // literal bit-for-bit identical (memcmp == 0) to GPU kernel!
            uint32_t j = 0u;
            for (; j + 16u <= p; j += 16u) {
                float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f);
                float32x4_t c2 = vdupq_n_f32(0.0f), c3 = vdupq_n_f32(0.0f);
                for (uint32_t t = 0u; t < kc; t++) {
                    const float *Ar = c->A + (size_t)(k0 + t) * p + j;
                    float32x4_t vt = vdupq_n_f32(v[t]);
                    c0 = vfmaq_f32(c0, vt, vld1q_f32(Ar + 0u));
                    c1 = vfmaq_f32(c1, vt, vld1q_f32(Ar + 4u));
                    c2 = vfmaq_f32(c2, vt, vld1q_f32(Ar + 8u));
                    c3 = vfmaq_f32(c3, vt, vld1q_f32(Ar + 12u));
                }
                vst1q_f32(acc + j + 0u, vaddq_f32(vld1q_f32(acc + j + 0u), c0));
                vst1q_f32(acc + j + 4u, vaddq_f32(vld1q_f32(acc + j + 4u), c1));
                vst1q_f32(acc + j + 8u, vaddq_f32(vld1q_f32(acc + j + 8u), c2));
                vst1q_f32(acc + j + 12u, vaddq_f32(vld1q_f32(acc + j + 12u), c3));
            }
            for (; j + 4u <= p; j += 4u) {
                float32x4_t csum = vdupq_n_f32(0.0f);
                for (uint32_t t = 0u; t < kc; t++) {
                    const float *Ar = c->A + (size_t)(k0 + t) * p + j;
                    csum = vfmaq_f32(csum, vdupq_n_f32(v[t]), vld1q_f32(Ar));
                }
                vst1q_f32(acc + j, vaddq_f32(vld1q_f32(acc + j), csum));
            }
            for (; j < p; j++) {
                float s = 0.0f;
                for (uint32_t t = 0u; t < kc; t++) {
                    s = fmaf(v[t], c->A[(size_t)(k0 + t) * p + j], s);
                }
                acc[j] += s;
            }
        }
        float *dst = c->beta_boot + (size_t)b * p;
        for (uint32_t j = 0u; j < p; j++) {
            float val = c->beta_hat[j] + acc[j];
            if (!isfinite(val)) {
                atomic_store_explicit(&c->bad, 1u, memory_order_relaxed);
                return;
            }
            dst[j] = val;
        }
    }
}

STAT_HIDDEN bm_status bm_stat_cpu_bootstrap_range(
    const float *A, const float *beta_hat, float *beta_boot, uint32_t b0,
    uint32_t b1, uint32_t n, uint32_t p, bm_stat_boot_kind kind, uint64_t seed,
    uint64_t stream, uint32_t threads_req)
{
    uint32_t span = b1 > b0 ? (b1 - b0) : 0u;
    if (span == 0u) return BM_OK;
    uint32_t parts = resolve_threads(threads_req, span, 16u);
    boot_rep_ctx rc = {A, beta_hat, beta_boot, b0, b1, n, p, parts, kind,
                       (uint32_t)seed, (uint32_t)(seed >> 32), (uint32_t)stream,
                       (uint32_t)(stream >> 32), 0u};
    atomic_init(&rc.bad, 0u);
    if (parts == 1u) boot_rep_part(&rc, 0u);
    else bm_sme_pool_run(boot_rep_part, &rc, parts);
    return atomic_load_explicit(&rc.bad, memory_order_relaxed) != 0u
               ? BM_ERR_NONFINITE
               : BM_OK;
}

typedef struct boot_post_ctx {
    const float *beta_boot, *beta_hat, *se_hc0;
    const float *mean_f;
    float *t_obs, *inv_se;
    uint32_t B, p, parts;
    int need_cov, need_pwy, need_info;
    double *mean_parts;    // [parts * p]
    double *cov_parts;     // [parts * p * p]
    uint32_t *ge_parts;    // [parts * p]
    double *bsum_parts;    // [parts]
    double *sc_parts;      // [parts]
    double *ss_parts;      // [parts]
    double *pk_parts;      // [parts]
} boot_post_ctx;

static void boot_post_p1_part(void *arg, uint32_t tid)
{
    boot_post_ctx *c = (boot_post_ctx *)arg;
    uint32_t a = (uint32_t)(((uint64_t)c->B * tid) / c->parts);
    uint32_t b_end = (uint32_t)(((uint64_t)c->B * (tid + 1u)) / c->parts);
    const uint32_t p = c->p;
    double *mp = c->mean_parts + (size_t)tid * p;
    uint32_t *gp = c->ge_parts + (size_t)tid * p;
    if (c->need_cov) memset(mp, 0, (size_t)p * sizeof(double));
    if (c->need_pwy) memset(gp, 0, (size_t)p * sizeof(uint32_t));
    double bsum = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    for (uint32_t b = a; b < b_end; b++) {
        const float *row = c->beta_boot + (size_t)b * p;
        if (c->need_cov) {
            for (uint32_t j = 0u; j < p; j++) mp[j] += (double)row[j];
        }
        if (c->need_info) {
            float rpk = 0.0f;
            float32x4_t vpk = vdupq_n_f32(0.0f);
            float32x4_t vsm = vdupq_n_f32(0.0f);
            uint32_t j = 0u;
            for (; j + 4u <= p; j += 4u) {
                float32x4_t v = vld1q_f32(row + j);
                vpk = vmaxq_f32(vpk, vabsq_f32(v));
                vsm = vaddq_f32(vsm, v);
            }
            rpk = vmaxvq_f32(vpk);
            double rsum = (double)vaddvq_f32(vsm);
            for (; j < p; j++) {
                float af = fabsf(row[j]);
                if (af > rpk) rpk = af;
                rsum += (double)row[j];
            }
            bsum += rsum;
            double rpk_d = (double)rpk;
            if (rpk_d > pk) pk = rpk_d;
            if (rpk_d > 0.0) {
                double inv_r = 1.0 / rpk_d;
                double rss = 0.0;
                for (uint32_t k = 0u; k < p; k++) {
                    double q = (double)row[k] * inv_r;
                    rss += q * q;
                }
                ssq_merge_d(&sc, &ss, rpk_d, rss);
            }
        }
        if (c->need_pwy) {
            float32x4_t vmt = vdupq_n_f32(0.0f);
            uint32_t j = 0u;
            for (; j + 4u <= p; j += 4u) {
                float32x4_t d = vabsq_f32(vsubq_f32(vld1q_f32(row + j),
                                                    vld1q_f32(c->beta_hat + j)));
                vmt = vmaxq_f32(vmt, vmulq_f32(d, vld1q_f32(c->inv_se + j)));
            }
            float max_t = vmaxvq_f32(vmt);
            for (; j < p; j++) {
                float tj = fabsf(row[j] - c->beta_hat[j]) * c->inv_se[j];
                if (tj > max_t) max_t = tj;
            }
            for (uint32_t k = 0u; k < p; k++) {
                if (max_t >= c->t_obs[k]) gp[k]++;
            }
        }
    }
    c->bsum_parts[tid] = bsum;
    c->sc_parts[tid] = sc;
    c->ss_parts[tid] = ss;
    c->pk_parts[tid] = pk;
}

static void boot_post_cov_part(void *arg, uint32_t tid)
{
    boot_post_ctx *c = (boot_post_ctx *)arg;
    uint32_t a = (uint32_t)(((uint64_t)c->B * tid) / c->parts);
    uint32_t b_end = (uint32_t)(((uint64_t)c->B * (tid + 1u)) / c->parts);
    const uint32_t p = c->p;
    double *cov = c->cov_parts + (size_t)tid * p * p;
    memset(cov, 0, (size_t)p * p * sizeof(double));
    float dblk[64 * BM_STAT_MAX_BOOT_P];
    const uint32_t BLK = 64u;
    for (uint32_t b0 = a; b0 < b_end; b0 += BLK) {
        uint32_t nb = (b_end - b0) < BLK ? (b_end - b0) : BLK;
        for (uint32_t r = 0u; r < nb; r++) {
            const float *row = c->beta_boot + (size_t)(b0 + r) * p;
            float *dst = dblk + (size_t)r * p;
            uint32_t j = 0u;
            for (; j + 4u <= p; j += 4u) {
                vst1q_f32(dst + j, vsubq_f32(vld1q_f32(row + j),
                                             vld1q_f32(c->mean_f + j)));
            }
            for (; j < p; j++) dst[j] = row[j] - c->mean_f[j];
        }
        for (uint32_t u = 0u; u < p; u++) {
            double *cu = cov + (size_t)u * p;
            uint32_t v = 0u;
            for (; v + 4u <= u + 1u; v += 4u) {
                float32x4_t acc = vdupq_n_f32(0.0f);
                for (uint32_t r = 0u; r < nb; r++) {
                    const float *dr = dblk + (size_t)r * p;
                    acc = vfmaq_f32(acc, vdupq_n_f32(dr[u]), vld1q_f32(dr + v));
                }
                cu[v + 0u] += (double)vgetq_lane_f32(acc, 0);
                cu[v + 1u] += (double)vgetq_lane_f32(acc, 1);
                cu[v + 2u] += (double)vgetq_lane_f32(acc, 2);
                cu[v + 3u] += (double)vgetq_lane_f32(acc, 3);
            }
            for (; v <= u; v++) {
                float acc = 0.0f;
                for (uint32_t r = 0u; r < nb; r++) {
                    const float *dr = dblk + (size_t)r * p;
                    acc = fmaf(dr[u], dr[v], acc);
                }
                cu[v] += (double)acc;
            }
        }
    }
}

STAT_HIDDEN bm_status bm_stat_cpu_bootstrap_post(
    const float *beta_boot, const float *beta_hat, const float *se_hc0,
    uint32_t B, uint32_t p, float ci_alpha, uint32_t threads_req,
    float *cov_out, float *ci_lo_out, float *ci_hi_out, float *pval_wy_out,
    double *sum_out, double *ssq_sc_out, double *ssq_ss_out, double *peak_out)
{
    uint32_t parts = resolve_threads(threads_req, B, 256u);
    int need_cov = cov_out != NULL;
    int need_pwy = pval_wy_out != NULL;
    int need_info = (sum_out != NULL || ssq_sc_out != NULL ||
                     ssq_ss_out != NULL || peak_out != NULL);

    float t_obs[BM_STAT_MAX_BOOT_P], inv_se[BM_STAT_MAX_BOOT_P];
    if (need_pwy) {
        for (uint32_t j = 0u; j < p; j++) {
            inv_se[j] = se_hc0[j] > 0.0f ? (1.0f / se_hc0[j]) : 0.0f;
            t_obs[j] = fabsf(beta_hat[j]) * inv_se[j];
        }
    }

    size_t mp_e = need_cov ? (size_t)parts * p : 1u;
    size_t cp_e = need_cov ? (size_t)parts * p * p : 1u;
    size_t gp_e = need_pwy ? (size_t)parts * p : 1u;
    size_t bytes = (mp_e + cp_e + 4u * parts) * sizeof(double) +
                   gp_e * sizeof(uint32_t);
    int wslot = -1;
    double *ws = (double *)stat_scratch_alloc(bytes, &wslot);
    if (ws == NULL) return BM_ERR_MEMORY;
    double *mean_parts = ws;
    double *cov_parts = mean_parts + mp_e;
    double *bsum_parts = cov_parts + cp_e;
    double *sc_parts = bsum_parts + parts;
    double *ss_parts = sc_parts + parts;
    double *pk_parts = ss_parts + parts;
    uint32_t *ge_parts = (uint32_t *)(pk_parts + parts);

    float mean_f[BM_STAT_MAX_BOOT_P];
    memset(mean_f, 0, (size_t)p * sizeof(float));

    boot_post_ctx pc = {beta_boot, beta_hat, se_hc0, mean_f, t_obs, inv_se,
                        B, p, parts, need_cov, need_pwy, need_info,
                        mean_parts, cov_parts, ge_parts, bsum_parts,
                        sc_parts, ss_parts, pk_parts};
    if (need_cov || need_pwy || need_info) {
        if (parts == 1u) boot_post_p1_part(&pc, 0u);
        else bm_sme_pool_run(boot_post_p1_part, &pc, parts);
    }

    double sc = 0.0, ss = 0.0, pk = 0.0, bsum = 0.0;
    if (need_info) {
        for (uint32_t t = 0u; t < parts; t++) {
            bsum += bsum_parts[t];
            if (pk_parts[t] > pk) pk = pk_parts[t];
            ssq_merge_d(&sc, &ss, sc_parts[t], ss_parts[t]);
        }
    }
    if (need_pwy) {
        float denom = (float)(B + 1u);
        for (uint32_t j = 0u; j < p; j++) {
            uint32_t ge = 0u;
            for (uint32_t t = 0u; t < parts; t++) ge += ge_parts[(size_t)t * p + j];
            pval_wy_out[j] = (float)(1u + ge) / denom;
        }
    }
    if (need_cov) {
        for (uint32_t j = 0u; j < p; j++) {
            double s = 0.0;
            for (uint32_t t = 0u; t < parts; t++) s += mean_parts[(size_t)t * p + j];
            mean_f[j] = (float)(s / (double)B);
        }
        if (parts == 1u) boot_post_cov_part(&pc, 0u);
        else bm_sme_pool_run(boot_post_cov_part, &pc, parts);
        double inv_bm1 = 1.0 / (double)(B - 1u);
        for (uint32_t u = 0u; u < p; u++) {
            for (uint32_t v = 0u; v <= u; v++) {
                double s = 0.0;
                for (uint32_t t = 0u; t < parts; t++) {
                    s += cov_parts[(size_t)t * p * p + (size_t)u * p + v];
                }
                float val = (float)(s * inv_bm1);
                if (!isfinite(val)) {
                    stat_scratch_free(ws, wslot);
                    return BM_ERR_NONFINITE;
                }
                cov_out[(size_t)u * p + v] = val;
                cov_out[(size_t)v * p + u] = val;
            }
        }
    }
    stat_scratch_free(ws, wslot);

    if (ci_lo_out != NULL || ci_hi_out != NULL) {
        int sslot = -1;
        float *col =
            (float *)stat_scratch_alloc((size_t)B * 2u * sizeof(float), &sslot);
        if (col == NULL) return BM_ERR_MEMORY;
        float *ctmp = col + B;
        float z_lo = stat_probit_f(0.5f * ci_alpha);
        float z_hi = stat_probit_f(1.0f - 0.5f * ci_alpha);
        for (uint32_t j = 0u; j < p; j++) {
            uint32_t less_cnt = 0u;
            float bh = beta_hat[j];
            for (uint32_t b = 0u; b < B; b++) {
                float v = beta_boot[(size_t)b * p + j];
                col[b] = v;
                if (v < bh) less_cnt++;
            }
            radix_sort_floats_asc(col, ctmp, B);
            float a1 = 0.5f * ci_alpha;
            float a2 = 1.0f - 0.5f * ci_alpha;
            if (less_cnt > 0u && less_cnt < B) {
                float z0 = stat_probit_f((float)less_cnt / (float)B);
                a1 = stat_norm_cdf_f(2.0f * z0 + z_lo);
                a2 = stat_norm_cdf_f(2.0f * z0 + z_hi);
            }
            uint32_t i1 = (uint32_t)(a1 * (float)(B - 1u) + 0.5f);
            uint32_t i2 = (uint32_t)(a2 * (float)(B - 1u) + 0.5f);
            if (i1 >= B) i1 = B - 1u;
            if (i2 >= B) i2 = B - 1u;
            if (ci_lo_out != NULL) ci_lo_out[j] = col[i1];
            if (ci_hi_out != NULL) ci_hi_out[j] = col[i2];
        }
        stat_scratch_free(col, sslot);
    }

    if (sum_out != NULL) *sum_out = bsum;
    if (ssq_sc_out != NULL) *ssq_sc_out = sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = ss;
    if (peak_out != NULL) *peak_out = pk;
    return BM_OK;
}

bm_status bm_cpu_stat_bootstrap_f32(const float *X, const float *y,
                                    float *beta_boot_out, float *beta_hat_out,
                                    float *cov_out, float *ci_lo_out,
                                    float *ci_hi_out, float *pval_wy_out,
                                    const bm_stat_bootstrap_params *params,
                                    bm_stat_info *info)
{
    bm_status st = bm_stat_bootstrap_params_check(params);
    if (st != BM_OK) return st;
    if (X == NULL || y == NULL || beta_boot_out == NULL) return BM_ERR_ARG;

    const uint32_t B = params->n_boot, n = params->n, p = params->p;
    const stat_ptr_range outs[] = {
        {beta_boot_out, (size_t)B * p * sizeof(float)},
        {beta_hat_out, beta_hat_out != NULL ? (size_t)p * sizeof(float) : 0u},
        {cov_out, cov_out != NULL ? (size_t)p * p * sizeof(float) : 0u},
        {ci_lo_out, ci_lo_out != NULL ? (size_t)p * sizeof(float) : 0u},
        {ci_hi_out, ci_hi_out != NULL ? (size_t)p * sizeof(float) : 0u},
        {pval_wy_out, pval_wy_out != NULL ? (size_t)p * sizeof(float) : 0u},
    };
    const stat_ptr_range ins[] = {
        {X, (size_t)n * p * sizeof(float)},
        {y, (size_t)n * sizeof(float)},
    };
    if (check_cpu_overlaps(outs, 6u, ins, 2u)) return BM_ERR_ARG;

    int aslot = -1;
    float *A = (float *)stat_scratch_alloc((size_t)n * p * sizeof(float), &aslot);
    if (A == NULL) return BM_ERR_MEMORY;
    float beta_hat[BM_STAT_MAX_BOOT_P], se_hc0[BM_STAT_MAX_BOOT_P];
    st = bm_stat_cpu_bootstrap_prep(X, y, n, p, params->l2_penalty,
                                    params->threads, beta_hat, A, se_hc0);
    if (st != BM_OK) {
        stat_scratch_free(A, aslot);
        return st;
    }
    if (beta_hat_out != NULL) memcpy(beta_hat_out, beta_hat, (size_t)p * sizeof(float));

    st = bm_stat_cpu_bootstrap_range(A, beta_hat, beta_boot_out, 0u, B, n, p,
                                     params->kind, params->seed, params->stream,
                                     params->threads);
    stat_scratch_free(A, aslot);
    if (st != BM_OK) return st;

    const float alpha = params->ci_alpha == 0.0f ? 0.05f : params->ci_alpha;
    double sum = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    if (cov_out != NULL || ci_lo_out != NULL || ci_hi_out != NULL ||
        pval_wy_out != NULL || info != NULL) {
        st = bm_stat_cpu_bootstrap_post(
            beta_boot_out, beta_hat, se_hc0, B, p, alpha, params->threads,
            cov_out, ci_lo_out, ci_hi_out, pval_wy_out,
            info != NULL ? &sum : NULL, info != NULL ? &sc : NULL,
            info != NULL ? &ss : NULL, info != NULL ? &pk : NULL);
        if (st != BM_OK) return st;
    }

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->iterations = 1u;
        info->counts[0] = B;
        info->counts[1] = n;
        info->counts[2] = p;
        info->total_value = sum;
        info->aux_value = pk;
        info->output_rms = ssq_rms_d(sc, ss, (size_t)B * p);
        info->output_peak = pk;
    }
    return BM_OK;
}
