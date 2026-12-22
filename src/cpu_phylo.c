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

#include <baremetal/phylo.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON computational phylogenetics and evolutionary
// inference engine. Emits zero SVE instructions outside streaming mode and
// contains zero Apple compute framework calls.

#define PHYLO_HIDDEN __attribute__((visibility("hidden")))
#define PHYLO_PI 3.14159265358979323846264338327950288
#define PHYLO_LN2 0.693147180559945309417232121458176568
#define PHYLO_LN2_HI 0.693145751953125f
#define PHYLO_LN2_LO 1.428606765330187045e-6f
#define PHYLO_INV_LN2 1.44269504088896340736f
#define PHYLO_MAX_RAM_BYTES ((uint64_t)6ull << 30)
#define PHYLO_ST_NONFINITE 1u
#define PHYLO_ST_RANGE 2u
#define PHYLO_ST_MEMORY 4u
#define PHYLO_MAX_STACK 14u
#define PHYLO_NR_CANDS 6u

// ---------------------------------------------------------------------------
// Performance-Core Detection & Per-Thread TLS Scratch (pthread_key_t cleanup)
// ---------------------------------------------------------------------------

static pthread_once_t g_phylo_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_phylo_pcores = 1u;

static void detect_phylo_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_PHYLO_MAX_THREADS) cores = BM_PHYLO_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_phylo_pcores = cores;
}

PHYLO_HIDDEN uint32_t bm_phylo_pcores(void)
{
    pthread_once(&g_phylo_pcores_once, detect_phylo_pcores);
    return g_phylo_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_phylo_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

#define PHYLO_TLS_SLOTS 8u

typedef struct phylo_tls_slot {
    void *ptr;
    size_t cap;
    int in_use;
} phylo_tls_slot;

typedef struct phylo_tls_pool {
    phylo_tls_slot slots[PHYLO_TLS_SLOTS];
} phylo_tls_pool;

static pthread_once_t g_phylo_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_phylo_tls_key;

static void phylo_tls_destroy(void *p)
{
    phylo_tls_pool *tp = (phylo_tls_pool *)p;
    if (tp != NULL) {
        for (uint32_t i = 0u; i < PHYLO_TLS_SLOTS; i++) free(tp->slots[i].ptr);
        free(tp);
    }
}

static void phylo_tls_key_init(void)
{
    pthread_key_create(&g_phylo_tls_key, phylo_tls_destroy);
}

static void *phylo_scratch_alloc(size_t bytes, int *slot_out)
{
    const size_t tls_cap = 64u * 1024u * 1024u;
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= tls_cap) {
        pthread_once(&g_phylo_tls_once, phylo_tls_key_init);
        phylo_tls_pool *tp =
            (phylo_tls_pool *)pthread_getspecific(g_phylo_tls_key);
        if (tp == NULL) {
            tp = (phylo_tls_pool *)calloc(1u, sizeof(phylo_tls_pool));
            if (tp != NULL) pthread_setspecific(g_phylo_tls_key, tp);
        }
        if (tp != NULL) {
            for (uint32_t i = 0u; i < PHYLO_TLS_SLOTS; i++) {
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

static void phylo_scratch_free(void *ptr, int slot)
{
    if (ptr == NULL) return;
    if (slot >= 0 && (uint32_t)slot < PHYLO_TLS_SLOTS) {
        phylo_tls_pool *tp =
            (phylo_tls_pool *)pthread_getspecific(g_phylo_tls_key);
        if (tp != NULL) {
            tp->slots[slot].in_use = 0;
            return;
        }
    }
    free(ptr);
}

static inline int mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & PHYLO_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & PHYLO_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & PHYLO_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

typedef struct phylo_ptr_range {
    const void *ptr;
    size_t len;
} phylo_ptr_range;

static inline int ptr_ranges_overlap(phylo_ptr_range a, phylo_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    uintptr_t a0 = (uintptr_t)a.ptr;
    uintptr_t b0 = (uintptr_t)b.ptr;
    if (a0 < b0) return (b0 - a0) < a.len;
    return (a0 - b0) < b.len;
}

static int check_cpu_overlaps(const phylo_ptr_range *outs, size_t n_outs,
                              const phylo_ptr_range *ins, size_t n_ins)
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

// Overflow/underflow-safe scaled sum-of-squares accumulator in double.
typedef struct phylo_ssq_d {
    double sc;
    double ss;
    double peak;
} phylo_ssq_d;

static inline void ssq_add_d(phylo_ssq_d *a, double x)
{
    double ax = fabs(x);
    if (!isfinite(ax)) return;
    if (ax > a->peak) a->peak = ax;
    if (ax == 0.0) return;
    if (a->sc == 0.0) {
        a->sc = ax;
        a->ss = 1.0;
    } else if (ax > a->sc) {
        double r = a->sc / ax;
        a->ss = a->ss * (r * r) + 1.0;
        a->sc = ax;
    } else {
        double r = ax / a->sc;
        a->ss += r * r;
    }
}

static inline void ssq_merge_d(phylo_ssq_d *dst, const phylo_ssq_d *src)
{
    if (src->peak > dst->peak) dst->peak = src->peak;
    if (src->sc == 0.0) return;
    if (dst->sc == 0.0) {
        dst->sc = src->sc;
        dst->ss = src->ss;
    } else if (src->sc > dst->sc) {
        double r = dst->sc / src->sc;
        dst->ss = src->ss + dst->ss * (r * r);
        dst->sc = src->sc;
    } else {
        double r = src->sc / dst->sc;
        dst->ss += src->ss * (r * r);
    }
}

static inline double ssq_rms_d(const phylo_ssq_d *a, uint64_t count)
{
    if (count == 0ull || a->sc == 0.0) return 0.0;
    return a->sc * sqrt(a->ss / (double)count);
}

// ---------------------------------------------------------------------------
// Deterministic Counter-Based Philox-4x32-10 & Op-for-Op Shared Math
// (Matched identically under MTLMathModeSafe + precise:: in src/gpu_phylo.m)
// ---------------------------------------------------------------------------

#pragma STDC FP_CONTRACT OFF
static inline void phylo_philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2,
                                       uint32_t c3, uint32_t k0, uint32_t k1,
                                       uint32_t out[4])
{
    const uint32_t M0 = 0xD2511F53u;
    const uint32_t M1 = 0xCD9E8D57u;
    const uint32_t W0 = 0x9E3779B9u;
    const uint32_t W1 = 0xBB67AE85u;
    for (uint32_t step = 0u; step < 10u; step++) {
        uint64_t p0 = (uint64_t)M0 * (uint64_t)c0;
        uint64_t p1 = (uint64_t)M1 * (uint64_t)c2;
        uint32_t hi0 = (uint32_t)(p0 >> 32);
        uint32_t lo0 = (uint32_t)p0;
        uint32_t hi1 = (uint32_t)(p1 >> 32);
        uint32_t lo1 = (uint32_t)p1;
        uint32_t n0 = hi1 ^ c1 ^ k0;
        uint32_t n1 = lo1;
        uint32_t n2 = hi0 ^ c3 ^ k1;
        uint32_t n3 = lo0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        k0 += W0;
        k1 += W1;
    }
    out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
}

static inline float wf_u01(uint32_t u)
{
    return ((float)(u >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

static inline uint32_t f32_to_u32(float x)
{
    uint32_t u;
    memcpy(&u, &x, sizeof u);
    return u;
}

static inline float u32_to_f32(uint32_t u)
{
    float x;
    memcpy(&x, &u, sizeof x);
    return x;
}

// Op-for-op FMA-only natural log for positive normal float32 (< 1 ULP).
static inline float wf_logf(float x)
{
    if (x <= 0.0f) return -INFINITY;
    uint32_t bits = f32_to_u32(x);
    int e = (int)((bits >> 23) & 0xFFu) - 127;
    if (e == -127) {
        x *= 16777216.0f;
        bits = f32_to_u32(x);
        e = (int)((bits >> 23) & 0xFFu) - 127 - 24;
    }
    float m = u32_to_f32((bits & 0x007FFFFFu) | 0x3F800000u);
    if (m > 1.41421356237f) {
        m *= 0.5f;
        e += 1;
    }
    float t = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float p = 0.090909091f;
    p = fmaf(p, t2, 0.111111111f);
    p = fmaf(p, t2, 0.142857143f);
    p = fmaf(p, t2, 0.200000000f);
    p = fmaf(p, t2, 0.333333333f);
    p = fmaf(p, t2, 1.000000000f);
    float ln_m = (2.0f * t) * p;
    float ef = (float)e;
    return fmaf(ef, PHYLO_LN2_HI, fmaf(ef, PHYLO_LN2_LO, ln_m));
}

static inline float wf_log1pf(float x)
{
    if (fabsf(x) < 1e-4f) {
        float p = -0.25f;
        p = fmaf(p, x, 0.333333343f);
        p = fmaf(p, x, -0.5f);
        p = fmaf(p, x, 1.0f);
        return x * p;
    }
    return wf_logf(1.0f + x);
}

static inline float wf_expf(float x)
{
    if (x < -87.33654475f) return 0.0f;
    if (x > 88.72283935f) return INFINITY;
    float kf = floorf(fmaf(x, PHYLO_INV_LN2, 0.5f));
    int ki = (int)kf;
    float r = fmaf(-kf, PHYLO_LN2_LO, fmaf(-kf, PHYLO_LN2_HI, x));
    float p = 1.98412698e-4f;
    p = fmaf(p, r, 1.38888889e-3f);
    p = fmaf(p, r, 8.33333333e-3f);
    p = fmaf(p, r, 4.16666667e-2f);
    p = fmaf(p, r, 1.66666667e-1f);
    p = fmaf(p, r, 5.00000000e-1f);
    p = fmaf(p, r, 1.00000000e+0f);
    p = fmaf(p, r, 1.00000000e+0f);
    int k1 = ki >> 1;
    int k2 = ki - k1;
    float s1 = u32_to_f32((uint32_t)(k1 + 127) << 23);
    float s2 = u32_to_f32((uint32_t)(k2 + 127) << 23);
    return (p * s1) * s2;
}

static inline float wf_lgamma_int(uint32_t k)
{
    static const float tbl[16] = {
        0.0f,           0.0f,           0.693147181f,   1.791759469f,
        3.178053830f,   4.787491743f,   6.579251212f,   8.525161361f,
        10.604602903f,  12.801827480f,  15.104412573f,  17.502307846f,
        19.987214496f,  22.552163853f,  25.191221183f,  27.899271384f
    };
    if (k < 16u) return tbl[k];
    float x = (float)k;
    float inv_x = 1.0f / x;
    float inv_x2 = inv_x * inv_x;
    float corr = fmaf(-1.0f / 360.0f, inv_x2, 1.0f / 12.0f) * inv_x;
    return fmaf(x + 0.5f, wf_logf(x), (-x + 0.918938533f) + corr);
}
#pragma STDC FP_CONTRACT ON

// ---------------------------------------------------------------------------
// Pure Model Constructors, Packing Helpers & Parameter Validators
// ---------------------------------------------------------------------------

bm_status bm_phylo_rate_matrix_jc69(float mu, float *q_out, float *pi_out)
{
    if (q_out == NULL) return BM_ERR_ARG;
    if (pi_out != NULL &&
        ptr_ranges_overlap((phylo_ptr_range){q_out, 16u * sizeof(float)},
                           (phylo_ptr_range){pi_out, 4u * sizeof(float)})) {
        return BM_ERR_ARG;
    }
    if (!isfinite(mu)) return BM_ERR_NONFINITE;
    if (mu <= 0.0f || !isfinite(-3.0f * mu)) return BM_ERR_RANGE;
    for (uint32_t i = 0u; i < 4u; i++) {
        for (uint32_t j = 0u; j < 4u; j++) {
            q_out[i * 4u + j] = (i == j) ? (-3.0f * mu) : mu;
        }
        if (pi_out != NULL) pi_out[i] = 0.25f;
    }
    return BM_OK;
}

static bm_status build_reversible_q(uint32_t S, const double *exch,
                                    const float *pi, int normalize,
                                    float *q_out)
{
    uint32_t st_flags = 0u;
    double pi_sum = 0.0;
    for (uint32_t i = 0u; i < S; i++) {
        if (!isfinite(pi[i])) st_flags |= PHYLO_ST_NONFINITE;
        else if (pi[i] <= 0.0f) st_flags |= PHYLO_ST_RANGE;
        else pi_sum += (double)pi[i];
    }
    if ((st_flags & PHYLO_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if (st_flags != 0u || fabs(pi_sum - 1.0) > 1e-3) return BM_ERR_RANGE;

    double Q[BM_PHYLO_MAX_STATES * BM_PHYLO_MAX_STATES];
    double rate_sum = 0.0;
    for (uint32_t i = 0u; i < S; i++) {
        double row = 0.0;
        for (uint32_t j = 0u; j < S; j++) {
            if (i == j) continue;
            double v = exch[i * S + j] * (double)pi[j];
            Q[i * S + j] = v;
            row += v;
        }
        Q[i * S + i] = -row;
        rate_sum += (double)pi[i] * row;
    }
    if (normalize) {
        if (!(rate_sum > 0.0) || !isfinite(rate_sum)) return BM_ERR_RANGE;
        for (uint32_t i = 0u; i < S * S; i++) Q[i] /= rate_sum;
    }
    for (uint32_t i = 0u; i < S * S; i++) {
        q_out[i] = (float)Q[i];
        if (!isfinite(q_out[i])) return BM_ERR_NONFINITE;
    }
    return BM_OK;
}

bm_status bm_phylo_rate_matrix_hky85(float kappa, const float pi[4],
                                     int normalize, float *q_out)
{
    if (pi == NULL || q_out == NULL) return BM_ERR_ARG;
    uint32_t f = 0u;
    if (!isfinite(kappa)) f |= PHYLO_ST_NONFINITE;
    else if (kappa <= 0.0f) f |= PHYLO_ST_RANGE;
    for (uint32_t i = 0u; i < 4u; i++) {
        if (!isfinite(pi[i])) f |= PHYLO_ST_NONFINITE;
        else if (pi[i] <= 0.0f) f |= PHYLO_ST_RANGE;
    }
    if ((f & PHYLO_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if (f != 0u) return BM_ERR_RANGE;

    // Order: 0=A, 1=C, 2=G, 3=T. Transitions: (0,2) and (1,3).
    double exch[16];
    for (uint32_t i = 0u; i < 4u; i++) {
        for (uint32_t j = 0u; j < 4u; j++) {
            if (i == j) exch[i * 4u + j] = 0.0;
            else if ((i ^ j) == 2u) exch[i * 4u + j] = (double)kappa;
            else exch[i * 4u + j] = 1.0;
        }
    }
    return build_reversible_q(4u, exch, pi, normalize, q_out);
}

bm_status bm_phylo_rate_matrix_gtr(const float rates6[6], const float pi[4],
                                   int normalize, float *q_out)
{
    if (rates6 == NULL || pi == NULL || q_out == NULL) return BM_ERR_ARG;
    uint32_t f = 0u;
    for (uint32_t k = 0u; k < 6u; k++) {
        if (!isfinite(rates6[k])) f |= PHYLO_ST_NONFINITE;
        else if (rates6[k] < 0.0f) f |= PHYLO_ST_RANGE;
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        if (!isfinite(pi[i])) f |= PHYLO_ST_NONFINITE;
        else if (pi[i] <= 0.0f) f |= PHYLO_ST_RANGE;
    }
    if ((f & PHYLO_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if (f != 0u) return BM_ERR_RANGE;

    double exch[16];
    memset(exch, 0, sizeof exch);
    uint32_t idx = 0u;
    for (uint32_t i = 0u; i < 4u; i++) {
        for (uint32_t j = i + 1u; j < 4u; j++) {
            double r = (double)rates6[idx++];
            exch[i * 4u + j] = r;
            exch[j * 4u + i] = r;
        }
    }
    return build_reversible_q(4u, exch, pi, normalize, q_out);
}

bm_status bm_phylo_rate_matrix_rev20(const float exchange190[190],
                                     const float pi[20], int normalize,
                                     float *q_out)
{
    if (exchange190 == NULL || pi == NULL || q_out == NULL) return BM_ERR_ARG;
    uint32_t f = 0u;
    for (uint32_t k = 0u; k < 190u; k++) {
        if (!isfinite(exchange190[k])) f |= PHYLO_ST_NONFINITE;
        else if (exchange190[k] < 0.0f) f |= PHYLO_ST_RANGE;
    }
    for (uint32_t i = 0u; i < 20u; i++) {
        if (!isfinite(pi[i])) f |= PHYLO_ST_NONFINITE;
        else if (pi[i] <= 0.0f) f |= PHYLO_ST_RANGE;
    }
    if ((f & PHYLO_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if (f != 0u) return BM_ERR_RANGE;

    double exch[400];
    memset(exch, 0, sizeof exch);
    uint32_t idx = 0u;
    for (uint32_t i = 0u; i < 20u; i++) {
        for (uint32_t j = i + 1u; j < 20u; j++) {
            double r = (double)exchange190[idx++];
            exch[i * 20u + j] = r;
            exch[j * 20u + i] = r;
        }
    }
    return build_reversible_q(20u, exch, pi, normalize, q_out);
}

// Regularized lower incomplete gamma P(a, x) via series / continued fraction.
static double inc_gamma_p(double a, double x)
{
    if (x <= 0.0) return 0.0;
    double lga = lgamma(a);
    if (x < a + 1.0) {
        double ap = a;
        double term = 1.0 / a;
        double sum = term;
        for (int n = 1; n <= 400; n++) {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if (fabs(term) < fabs(sum) * 1e-14) break;
        }
        return sum * exp(-x + a * log(x) - lga);
    }
    double b = x + 1.0 - a;
    double c = 1.0 / 1e-30;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= 400; i++) {
        double an = -(double)i * ((double)i - a);
        b += 2.0;
        d = an * d + b;
        if (fabs(d) < 1e-30) d = 1e-30;
        c = b + an / c;
        if (fabs(c) < 1e-30) c = 1e-30;
        d = 1.0 / d;
        double del = d * c;
        h *= del;
        if (fabs(del - 1.0) < 1e-14) break;
    }
    double q = exp(-x + a * log(x) - lga) * h;
    return 1.0 - q;
}

static double gamma_quantile(double a, double p)
{
    double lo = 0.0;
    double hi = a + 10.0 * sqrt(a) + 20.0;
    while (inc_gamma_p(a, hi) < p && hi < 1e9) hi *= 2.0;
    for (int it = 0; it < 100; it++) {
        double mid = 0.5 * (lo + hi);
        if (inc_gamma_p(a, mid) < p) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

bm_status bm_phylo_discrete_gamma_rates(float alpha, uint32_t n_cats,
                                        float *rates_out, float *weights_out)
{
    if (rates_out == NULL) return BM_ERR_ARG;
    if (!isfinite(alpha)) return BM_ERR_NONFINITE;
    if (alpha <= 0.0f || n_cats == 0u || n_cats > BM_PHYLO_MAX_RATES) {
        return BM_ERR_RANGE;
    }
    if (n_cats == 1u) {
        rates_out[0] = 1.0f;
        if (weights_out != NULL) weights_out[0] = 1.0f;
        return BM_OK;
    }
    double a = (double)alpha;
    double cut[BM_PHYLO_MAX_RATES + 1u];
    cut[0] = 0.0;
    for (uint32_t c = 1u; c < n_cats; c++) {
        cut[c] = gamma_quantile(a, (double)c / (double)n_cats);
    }
    double prev = 0.0;
    double sum = 0.0;
    double r[BM_PHYLO_MAX_RATES];
    for (uint32_t c = 0u; c < n_cats; c++) {
        double cur = (c + 1u == n_cats) ? 1.0 : inc_gamma_p(a + 1.0, cut[c + 1u]);
        r[c] = (double)n_cats * (cur - prev);
        if (r[c] < 1e-12) r[c] = 1e-12;
        sum += r[c];
        prev = cur;
    }
    double scale = (double)n_cats / sum;
    for (uint32_t c = 0u; c < n_cats; c++) {
        rates_out[c] = (float)(r[c] * scale);
        if (weights_out != NULL) weights_out[c] = 1.0f / (float)n_cats;
    }
    return BM_OK;
}

bm_status bm_phylo_pack_dna_planar(const uint8_t *states, uint32_t n_taxa,
                                   uint32_t n_sites, uint32_t *packed_out)
{
    if (states == NULL || packed_out == NULL) return BM_ERR_ARG;
    if (n_taxa == 0u || n_taxa > BM_PHYLO_MAX_TAXA || n_sites == 0u ||
        n_sites > 1048576u) {
        return BM_ERR_RANGE;
    }
    const uint32_t nw = (n_sites + 31u) / 32u;
    for (uint32_t t = 0u; t < n_taxa; t++) {
        const uint8_t *row = states + (size_t)t * n_sites;
        uint32_t *hi_p = packed_out + (size_t)t * 3u * nw;
        uint32_t *lo_p = hi_p + nw;
        uint32_t *va_p = lo_p + nw;
        for (uint32_t w = 0u; w < nw; w++) {
            uint32_t hi = 0u, lo = 0u, va = 0u;
            uint32_t base = w * 32u;
            uint32_t lim = n_sites - base;
            if (lim > 32u) lim = 32u;
            for (uint32_t b = 0u; b < lim; b++) {
                uint8_t s = row[base + b];
                uint32_t bit = 1u << b;
                // A=1 (hi=0,lo=0), G=4 (hi=0,lo=1), C=2 (hi=1,lo=0), T=8 (hi=1,lo=1)
                if (s == 1u) {
                    va |= bit;
                } else if (s == 4u) {
                    lo |= bit; va |= bit;
                } else if (s == 2u) {
                    hi |= bit; va |= bit;
                } else if (s == 8u) {
                    hi |= bit; lo |= bit; va |= bit;
                }
            }
            hi_p[w] = hi;
            lo_p[w] = lo;
            va_p[w] = va;
        }
    }
    return BM_OK;
}

bm_status bm_phylo_pack_dna_4bit(const uint8_t *states, uint32_t n_taxa,
                                 uint32_t n_sites, uint32_t *packed_out)
{
    if (states == NULL || packed_out == NULL) return BM_ERR_ARG;
    if (n_taxa == 0u || n_taxa > BM_PHYLO_MAX_TAXA || n_sites == 0u ||
        n_sites > 1048576u) {
        return BM_ERR_RANGE;
    }
    const uint32_t nw = (n_sites + 7u) / 8u;
    for (uint32_t t = 0u; t < n_taxa; t++) {
        const uint8_t *row = states + (size_t)t * n_sites;
        uint32_t *dst = packed_out + (size_t)t * nw;
        for (uint32_t w = 0u; w < nw; w++) {
            uint32_t word = 0u;
            uint32_t base = w * 8u;
            uint32_t lim = n_sites - base;
            if (lim > 8u) lim = 8u;
            for (uint32_t k = 0u; k < lim; k++) {
                uint8_t s = row[base + k] & 0xFu;
                word |= ((uint32_t)s) << (4u * k);
            }
            dst[w] = word;
        }
    }
    return BM_OK;
}

bm_status bm_phylo_nj_to_postorder(const bm_phylo_nj_merge *merges,
                                   uint32_t n_taxa,
                                   bm_phylo_postorder_op *ops_out,
                                   float *branch_lens_out)
{
    if (merges == NULL || ops_out == NULL || branch_lens_out == NULL) {
        return BM_ERR_ARG;
    }
    if (n_taxa < 3u || n_taxa > BM_PHYLO_MAX_TREE_TAXA) return BM_ERR_RANGE;
    const uint32_t n_int = n_taxa - 1u;
    const uint32_t n_nodes = 2u * n_taxa - 1u;
    phylo_ptr_range outs[2] = {
        {ops_out, (size_t)n_int * sizeof(bm_phylo_postorder_op)},
        {branch_lens_out, (size_t)(2u * n_int) * sizeof(float)},
    };
    phylo_ptr_range ins[1] = {{merges, (size_t)n_int * sizeof(bm_phylo_nj_merge)}};
    if (check_cpu_overlaps(outs, 2u, ins, 1u)) return BM_ERR_ARG;

    for (uint32_t s = 0u; s < n_int; s++) {
        if (!isfinite(merges[s].left_len) || !isfinite(merges[s].right_len)) {
            return BM_ERR_NONFINITE;
        }
    }
    uint8_t *state = (uint8_t *)calloc((size_t)2u * n_nodes, 1u);
    if (state == NULL) return BM_ERR_MEMORY;
    uint8_t *defined = state;
    uint8_t *used = state + n_nodes;
    for (uint32_t i = 0u; i < n_taxa; i++) defined[i] = 1u;

    for (uint32_t s = 0u; s < n_int; s++) {
        const bm_phylo_nj_merge *m = &merges[s];
        if (m->parent < n_taxa || m->parent >= n_nodes ||
            m->left >= n_nodes || m->right >= n_nodes || m->left == m->right ||
            defined[m->parent] != 0u || defined[m->left] == 0u ||
            defined[m->right] == 0u || used[m->left] != 0u ||
            used[m->right] != 0u) {
            free(state);
            return BM_ERR_RANGE;
        }
        defined[m->parent] = 1u;
        used[m->left] = 1u;
        used[m->right] = 1u;
    }
    free(state);

    for (uint32_t s = 0u; s < n_int; s++) {
        const bm_phylo_nj_merge *m = &merges[s];
        ops_out[s].parent = m->parent;
        ops_out[s].left = m->left;
        ops_out[s].right = m->right;
        ops_out[s].left_edge = 2u * s;
        ops_out[s].right_edge = 2u * s + 1u;
        ops_out[s].reserved = 0u;
        branch_lens_out[2u * s] = m->left_len < 0.0f ? 0.0f : m->left_len;
        branch_lens_out[2u * s + 1u] = m->right_len < 0.0f ? 0.0f : m->right_len;
    }
    return BM_OK;
}

bm_status bm_phylo_patristic_dist_f32(const bm_phylo_nj_merge *merges,
                                      uint32_t n_taxa, float *patristic_out)
{
    if (merges == NULL || patristic_out == NULL) return BM_ERR_ARG;
    if (n_taxa < 3u || n_taxa > BM_PHYLO_MAX_TREE_TAXA) return BM_ERR_RANGE;
    const uint32_t n_int = n_taxa - 1u;
    const uint32_t n_nodes = 2u * n_taxa - 1u;
    phylo_ptr_range outs[1] = {{patristic_out, (size_t)n_taxa * n_taxa * sizeof(float)}};
    phylo_ptr_range ins[1] = {{merges, (size_t)n_int * sizeof(bm_phylo_nj_merge)}};
    if (check_cpu_overlaps(outs, 1u, ins, 1u)) return BM_ERR_ARG;

    for (uint32_t s = 0u; s < n_int; s++) {
        if (!isfinite(merges[s].left_len) || !isfinite(merges[s].right_len)) {
            return BM_ERR_NONFINITE;
        }
    }
    uint32_t *parent = (uint32_t *)malloc((size_t)n_nodes * sizeof(uint32_t));
    double *plen = (double *)malloc((size_t)n_nodes * sizeof(double));
    uint32_t *depth = (uint32_t *)calloc(n_nodes, sizeof(uint32_t));
    double *rdist = (double *)calloc(n_nodes, sizeof(double));
    uint8_t *defined = (uint8_t *)calloc(n_nodes, 1u);
    if (parent == NULL || plen == NULL || depth == NULL || rdist == NULL ||
        defined == NULL) {
        free(parent); free(plen); free(depth); free(rdist); free(defined);
        return BM_ERR_MEMORY;
    }
    for (uint32_t i = 0u; i < n_nodes; i++) {
        parent[i] = UINT32_MAX;
        plen[i] = 0.0;
        defined[i] = i < n_taxa ? 1u : 0u;
    }
    for (uint32_t s = 0u; s < n_int; s++) {
        const bm_phylo_nj_merge *m = &merges[s];
        if (m->parent < n_taxa || m->parent >= n_nodes ||
            m->left >= n_nodes || m->right >= n_nodes || m->left == m->right ||
            defined[m->parent] != 0u || defined[m->left] == 0u ||
            defined[m->right] == 0u || parent[m->left] != UINT32_MAX ||
            parent[m->right] != UINT32_MAX) {
            free(parent); free(plen); free(depth); free(rdist); free(defined);
            return BM_ERR_RANGE;
        }
        defined[m->parent] = 1u;
        parent[m->left] = m->parent;
        parent[m->right] = m->parent;
        plen[m->left] = (double)m->left_len;
        plen[m->right] = (double)m->right_len;
    }
    // Root-to-node distances and depths top-down (reverse postorder)
    for (int s = (int)n_int - 1; s >= 0; s--) {
        uint32_t p = merges[s].parent;
        uint32_t l = merges[s].left;
        uint32_t r = merges[s].right;
        depth[l] = depth[p] + 1u;
        depth[r] = depth[p] + 1u;
        rdist[l] = rdist[p] + plen[l];
        rdist[r] = rdist[p] + plen[r];
    }
    // Compute exact patristic distance via LCA on ancestor chains
    for (uint32_t i = 0u; i < n_taxa; i++) {
        patristic_out[(size_t)i * n_taxa + i] = 0.0f;
        for (uint32_t j = i + 1u; j < n_taxa; j++) {
            uint32_t u = i, v = j;
            while (depth[u] > depth[v]) u = parent[u];
            while (depth[v] > depth[u]) v = parent[v];
            while (u != v) {
                u = parent[u];
                v = parent[v];
            }
            double d = rdist[i] + rdist[j] - 2.0 * rdist[u];
            patristic_out[(size_t)i * n_taxa + j] = (float)d;
            patristic_out[(size_t)j * n_taxa + i] = (float)d;
        }
    }
    free(parent); free(plen); free(depth); free(rdist); free(defined);
    return BM_OK;
}

bm_status bm_phylo_kingman_coalescent_f32(uint32_t n_samples, uint32_t n_reps,
                                          float n_e, uint64_t seed,
                                          float *tmrca_out,
                                          float *tree_len_out)
{
    if (tmrca_out == NULL && tree_len_out == NULL) return BM_ERR_ARG;
    if (!isfinite(n_e)) return BM_ERR_NONFINITE;
    if (n_samples < 2u || n_reps == 0u || n_e <= 0.0f ||
        (uint64_t)n_reps * 4ull > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    if (tmrca_out != NULL && tree_len_out != NULL &&
        ptr_ranges_overlap((phylo_ptr_range){tmrca_out, (size_t)n_reps * 4u},
                           (phylo_ptr_range){tree_len_out, (size_t)n_reps * 4u})) {
        return BM_ERR_ARG;
    }
    const uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFull);
    const uint32_t k1 = (uint32_t)(seed >> 32);
    const double two_ne = 2.0 * (double)n_e;
    for (uint32_t rep = 0u; rep < n_reps; rep++) {
        double tmrca = 0.0;
        double tlen = 0.0;
        uint32_t k = n_samples;
        uint32_t step = 0u;
        while (k >= 2u) {
            uint32_t r[4];
            phylo_philox4x32_10(rep, step++, 0x4B494E47u, 0u, k0, k1, r);
            for (uint32_t idx = 0u; idx < 4u && k >= 2u; idx++) {
                double u = (double)wf_u01(r[idx]);
                double rate = ((double)k * (double)(k - 1u)) / (2.0 * two_ne);
                double dt = -log(u) / rate;
                tmrca += dt;
                tlen += (double)k * dt;
                k--;
            }
        }
        float ft = (float)tmrca;
        float fl = (float)tlen;
        if ((tmrca_out != NULL && !isfinite(ft)) ||
            (tree_len_out != NULL && !isfinite(fl))) {
            return BM_ERR_RANGE;
        }
        if (tmrca_out != NULL) tmrca_out[rep] = ft;
        if (tree_len_out != NULL) tree_len_out[rep] = fl;
    }
    return BM_OK;
}

bm_status bm_phylo_trans_params_check(const bm_phylo_trans_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u || p->threads > BM_PHYLO_MAX_THREADS) return BM_ERR_ARG;
    if ((p->n_states != 4u && p->n_states != 20u) || p->n_branches == 0u ||
        p->n_rates == 0u || p->n_rates > BM_PHYLO_MAX_RATES) {
        return BM_ERR_RANGE;
    }
    uint64_t elems = 0ull, bytes = 0ull;
    if (mul_u64_ovf(p->n_branches, p->n_rates, &elems) ||
        mul_u64_ovf(elems, (uint64_t)p->n_states * p->n_states, &elems) ||
        mul_u64_ovf(elems, 4ull, &bytes) || bytes > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_phylo_felsenstein_params_check(
    const bm_phylo_felsenstein_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u || p->threads > BM_PHYLO_MAX_THREADS) return BM_ERR_ARG;
    if (p->n_taxa < 2u || p->n_taxa > BM_PHYLO_MAX_TREE_TAXA ||
        p->n_branches < 2u * (p->n_taxa - 1u) || p->n_sites == 0u ||
        p->n_rates == 0u || p->n_rates > BM_PHYLO_MAX_RATES ||
        (p->n_states != 4u && p->n_states != 20u)) {
        return BM_ERR_RANGE;
    }
    uint64_t tip_bytes = 0ull, p_bytes = 0ull, site_bytes = 0ull;
    if (mul_u64_ovf(p->n_taxa, p->n_sites, &tip_bytes) ||
        tip_bytes > (uint64_t)UINT32_MAX ||
        mul_u64_ovf(p->n_sites, 4ull, &site_bytes) ||
        site_bytes > (uint64_t)UINT32_MAX ||
        mul_u64_ovf(p->n_branches,
                    (uint64_t)p->n_rates * p->n_states * p->n_states * 4ull,
                    &p_bytes) ||
        p_bytes > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_phylo_nni_params_check(const bm_phylo_nni_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u || p->threads > BM_PHYLO_MAX_THREADS) return BM_ERR_ARG;
    // Strict NONFINITE > RANGE priority on descriptor floats
    if (!isfinite(p->min_branch_len) || !isfinite(p->max_branch_len)) {
        return BM_ERR_NONFINITE;
    }
    if (p->n_taxa < 4u || p->n_taxa > BM_PHYLO_MAX_TREE_TAXA ||
        p->n_branches < 2u * (p->n_taxa - 1u) || p->n_sites == 0u ||
        p->n_rates == 0u || p->n_rates > BM_PHYLO_MAX_RATES ||
        (p->n_states != 4u && p->n_states != 20u) ||
        p->n_nr_iters > BM_PHYLO_MAX_NR_ITERS) {
        return BM_ERR_RANGE;
    }
    if (p->min_branch_len < 0.0f || p->max_branch_len < 0.0f) {
        return BM_ERR_RANGE;
    }
    float tmin = p->min_branch_len > 0.0f ? p->min_branch_len : 1e-6f;
    float tmax = p->max_branch_len > 0.0f ? p->max_branch_len : 10.0f;
    if (!(tmin < tmax)) return BM_ERR_RANGE;
    uint64_t tip_bytes = 0ull, site_bytes = 0ull, p_bytes = 0ull;
    if (p->n_branches == UINT32_MAX ||
        mul_u64_ovf(p->n_taxa, p->n_sites, &tip_bytes) ||
        tip_bytes > (uint64_t)UINT32_MAX ||
        mul_u64_ovf(p->n_sites, 4ull, &site_bytes) ||
        site_bytes > (uint64_t)UINT32_MAX ||
        mul_u64_ovf((uint64_t)p->n_branches + 1ull,
                    (uint64_t)p->n_rates * p->n_states * p->n_states * 4ull,
                    &p_bytes) ||
        p_bytes > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_phylo_dist_params_check(const bm_phylo_dist_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u || p->threads > BM_PHYLO_MAX_THREADS) return BM_ERR_ARG;
    if (p->model < BM_PHYLO_DIST_P || p->model > BM_PHYLO_DIST_K2P ||
        p->pack_fmt < BM_PHYLO_PACK_PLANAR || p->pack_fmt > BM_PHYLO_PACK_4BIT) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->max_dist)) return BM_ERR_NONFINITE;
    if (p->max_dist < 0.0f) return BM_ERR_RANGE;
    if (p->n_taxa < 2u || p->n_taxa > BM_PHYLO_MAX_TAXA ||
        p->n_sites == 0u || p->n_sites > 1048576u) {
        return BM_ERR_RANGE;
    }
    uint64_t out_bytes = 0ull;
    if (mul_u64_ovf(p->n_taxa, p->n_taxa, &out_bytes) ||
        mul_u64_ovf(out_bytes, 4ull, &out_bytes) ||
        out_bytes > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_phylo_nj_params_check(const bm_phylo_nj_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~BM_PHYLO_NJ_FLAG_CLAMP_NEG) != 0u ||
        p->threads > BM_PHYLO_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (p->method != BM_PHYLO_TREE_NJ && p->method != BM_PHYLO_TREE_UPGMA) {
        return BM_ERR_ARG;
    }
    if (p->n_taxa < 3u || p->n_taxa > BM_PHYLO_MAX_TREE_TAXA) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_phylo_wf_params_check(const bm_phylo_wf_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u || p->threads > BM_PHYLO_MAX_THREADS) return BM_ERR_ARG;
    // Strict NONFINITE > RANGE priority across all float fields
    if (!isfinite(p->sel_s) || !isfinite(p->dom_h) || !isfinite(p->mut_u) ||
        !isfinite(p->mut_v)) {
        return BM_ERR_NONFINITE;
    }
    if (p->n_loci == 0u || p->n_gens == 0u ||
        p->n_gens > (UINT32_MAX / 4u - 1u) || p->n_demes == 0u ||
        p->n_demes > BM_PHYLO_MAX_DEMES || p->n_e == 0u ||
        p->n_e > 100000000u || p->n_sfs_bins > BM_PHYLO_MAX_SFS_BINS) {
        return BM_ERR_RANGE;
    }
    if (p->mut_u < 0.0f || p->mut_u > 1.0f || p->mut_v < 0.0f ||
        p->mut_v > 1.0f) {
        return BM_ERR_RANGE;
    }
    float s2 = 2.0f * p->sel_s;
    float h2 = 2.0f * p->dom_h;
    float hs2 = h2 * p->sel_s;
    float w_aa_f = 1.0f + s2;
    float w_het_f = 1.0f + hs2;
    double w_aa = 1.0 + 2.0 * (double)p->sel_s;
    double w_het = 1.0 + 2.0 * (double)p->dom_h * (double)p->sel_s;
    if (!isfinite(s2) || !isfinite(h2) || !isfinite(hs2) ||
        !isfinite(2.0f * s2) || !isfinite(2.0f * hs2) ||
        !isfinite(w_aa_f) || !isfinite(w_het_f) ||
        !(w_aa_f > 0.0f) || !(w_het_f > 0.0f) ||
        !(w_aa > 0.0) || !(w_het > 0.0)) {
        return BM_ERR_RANGE;
    }
    uint64_t pop_bytes = 0ull;
    if (mul_u64_ovf(p->n_loci, p->n_demes, &pop_bytes) ||
        mul_u64_ovf(pop_bytes, 4ull, &pop_bytes) ||
        pop_bytes > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Op 1: Continuous-Time Markov Substitution Transition Matrices P(t)=exp(Q t)
// ---------------------------------------------------------------------------

typedef struct phylo_q_decomp {
    uint32_t S;
    int reversible;
    double Q[BM_PHYLO_MAX_STATES * BM_PHYLO_MAX_STATES];
    double Q2[BM_PHYLO_MAX_STATES * BM_PHYLO_MAX_STATES];
    double V[BM_PHYLO_MAX_STATES * BM_PHYLO_MAX_STATES];
    double W[BM_PHYLO_MAX_STATES * BM_PHYLO_MAX_STATES];
    double lam[BM_PHYLO_MAX_STATES];
    double pi[BM_PHYLO_MAX_STATES];
} phylo_q_decomp;

// Symmetric cyclic Jacobi eigensolver in double with norm-scaled threshold.
static void sym_jacobi_d64(uint32_t n, double *A, double *U)
{
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            U[i * n + j] = (i == j) ? 1.0 : 0.0;
        }
    }
    double amax = 0.0;
    for (uint32_t i = 0u; i < n * n; i++) {
        double v = fabs(A[i]);
        if (v > amax) amax = v;
    }
    if (amax == 0.0) return;
    const double tol = 1e-15 * amax;
    for (uint32_t sweep = 0u; sweep < 64u; sweep++) {
        double off_max = 0.0;
        for (uint32_t p = 0u; p < n; p++) {
            for (uint32_t q = p + 1u; q < n; q++) {
                double apq = A[p * n + q];
                double aabs = fabs(apq);
                if (aabs > off_max) off_max = aabs;
                if (aabs <= tol) continue;
                double app = A[p * n + p];
                double aqq = A[q * n + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0)
                               ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                               : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                A[p * n + p] = app - t * apq;
                A[q * n + q] = aqq + t * apq;
                A[p * n + q] = 0.0;
                A[q * n + p] = 0.0;
                for (uint32_t r = 0u; r < n; r++) {
                    if (r == p || r == q) continue;
                    double arp = A[r * n + p];
                    double arq = A[r * n + q];
                    double np = c * arp - s * arq;
                    double nq = s * arp + c * arq;
                    A[r * n + p] = np;
                    A[p * n + r] = np;
                    A[r * n + q] = nq;
                    A[q * n + r] = nq;
                }
                for (uint32_t r = 0u; r < n; r++) {
                    double urp = U[r * n + p];
                    double urq = U[r * n + q];
                    U[r * n + p] = c * urp - s * urq;
                    U[r * n + q] = s * urp + c * urq;
                }
            }
        }
        if (off_max <= tol) break;
    }
}

static bm_status phylo_validate_and_decomp_q(const float *q_mat,
                                             const float *pi, uint32_t S,
                                             phylo_q_decomp *out)
{
    memset(out, 0, sizeof *out);
    out->S = S;
    uint32_t flags = 0u;
    double qmax = 0.0;
    for (uint32_t i = 0u; i < S; i++) {
        double rsum = 0.0;
        for (uint32_t j = 0u; j < S; j++) {
            float v = q_mat[i * S + j];
            if (!isfinite(v)) {
                flags |= PHYLO_ST_NONFINITE;
                continue;
            }
            double dv = (double)v;
            out->Q[i * S + j] = dv;
            if (fabs(dv) > qmax) qmax = fabs(dv);
            if (i != j && dv < -1e-6) flags |= PHYLO_ST_RANGE;
            rsum += dv;
        }
        if ((flags & PHYLO_ST_NONFINITE) == 0u) {
            double row_tol = 1e-3 * (qmax > 1.0 ? qmax : 1.0);
            if (fabs(rsum) > row_tol) flags |= PHYLO_ST_RANGE;
        }
    }
    double pi_sum = 0.0;
    if (pi != NULL) {
        for (uint32_t i = 0u; i < S; i++) {
            if (!isfinite(pi[i])) flags |= PHYLO_ST_NONFINITE;
            else if (pi[i] <= 0.0f) flags |= PHYLO_ST_RANGE;
            else {
                out->pi[i] = (double)pi[i];
                pi_sum += (double)pi[i];
            }
        }
        if ((flags & PHYLO_ST_NONFINITE) == 0u && fabs(pi_sum - 1.0) > 1e-3) {
            flags |= PHYLO_ST_RANGE;
        }
    }
    if (flags != 0u) return flags_to_status(flags);

    // Precompute Q^2 for exact derivatives and Pade fallback
    for (uint32_t i = 0u; i < S; i++) {
        for (uint32_t j = 0u; j < S; j++) {
            double s = 0.0;
            for (uint32_t k = 0u; k < S; k++) {
                s += out->Q[i * S + k] * out->Q[k * S + j];
            }
            out->Q2[i * S + j] = s;
        }
    }

    // Check detailed balance for similarity-symmetrized eigendecomposition
    int rev = (pi != NULL);
    if (rev) {
        double rev_tol = 1e-4 * (qmax > 1.0 ? qmax : 1.0);
        for (uint32_t i = 0u; i < S && rev; i++) {
            for (uint32_t j = i + 1u; j < S; j++) {
                double d = fabs(out->pi[i] * out->Q[i * S + j] -
                                out->pi[j] * out->Q[j * S + i]);
                if (d > rev_tol) {
                    rev = 0;
                    break;
                }
            }
        }
    }
    out->reversible = rev;
    if (rev) {
        double sp[BM_PHYLO_MAX_STATES];
        double A[BM_PHYLO_MAX_STATES * BM_PHYLO_MAX_STATES];
        double U[BM_PHYLO_MAX_STATES * BM_PHYLO_MAX_STATES];
        for (uint32_t i = 0u; i < S; i++) sp[i] = sqrt(out->pi[i]);
        for (uint32_t i = 0u; i < S; i++) {
            A[i * S + i] = out->Q[i * S + i];
            for (uint32_t j = i + 1u; j < S; j++) {
                double aij = 0.5 * ((sp[i] / sp[j]) * out->Q[i * S + j] +
                                    (sp[j] / sp[i]) * out->Q[j * S + i]);
                A[i * S + j] = aij;
                A[j * S + i] = aij;
            }
        }
        sym_jacobi_d64(S, A, U);
        for (uint32_t k = 0u; k < S; k++) {
            double ev = A[k * S + k];
            if (fabs(ev) < 1e-9 * (qmax > 1.0 ? qmax : 1.0) || ev > 0.0) {
                ev = 0.0;
            }
            out->lam[k] = ev;
        }
        for (uint32_t i = 0u; i < S; i++) {
            for (uint32_t k = 0u; k < S; k++) {
                out->V[i * S + k] = U[i * S + k] / sp[i];
                out->W[k * S + i] = U[i * S + k] * sp[i];
            }
        }
    }
    return BM_OK;
}

static void mat_mul_d64(uint32_t S, const double *A, const double *B, double *C)
{
    for (uint32_t i = 0u; i < S; i++) {
        for (uint32_t j = 0u; j < S; j++) {
            double s = 0.0;
            for (uint32_t k = 0u; k < S; k++) s += A[i * S + k] * B[k * S + j];
            C[i * S + j] = s;
        }
    }
}

// Scaling-and-squaring Pade [6/6] matrix exponential for non-reversible Q.
static void expm_pade6_d64(uint32_t S, const double *M, double *P_out)
{
    const uint32_t SS = S * S;
    double norm_inf = 0.0;
    for (uint32_t i = 0u; i < S; i++) {
        double rs = 0.0;
        for (uint32_t j = 0u; j < S; j++) rs += fabs(M[i * S + j]);
        if (rs > norm_inf) norm_inf = rs;
    }
    int sq = 0;
    if (norm_inf > 0.25) {
        double e = ceil(log2(norm_inf / 0.25));
        if (e > 30.0) e = 30.0;
        sq = (int)e;
    }
    double scale = ldexp(1.0, -sq);
    double B[400], B2[400], B4[400], B6[400];
    double U[400], V[400], T[400], D[400], N[400];
    for (uint32_t i = 0u; i < SS; i++) B[i] = M[i] * scale;
    mat_mul_d64(S, B, B, B2);
    mat_mul_d64(S, B2, B2, B4);
    mat_mul_d64(S, B4, B2, B6);

    // Pade [6/6] coefficients: b_k = (12-k)! 6! / (12! k! (6-k)!)
    const double b0 = 1.0;
    const double b1 = 0.5;
    const double b2 = 5.0 / 44.0;
    const double b3 = 1.0 / 66.0;
    const double b4 = 1.0 / 792.0;
    const double b5 = 1.0 / 15840.0;
    const double b6 = 1.0 / 665280.0;
    for (uint32_t i = 0u; i < SS; i++) {
        double eye = ((i / S) == (i % S)) ? 1.0 : 0.0;
        T[i] = b1 * eye + b3 * B2[i] + b5 * B4[i];
        V[i] = b0 * eye + b2 * B2[i] + b4 * B4[i] + b6 * B6[i];
    }
    mat_mul_d64(S, B, T, U);
    for (uint32_t i = 0u; i < SS; i++) {
        N[i] = V[i] + U[i];
        D[i] = V[i] - U[i];
    }
    // Solve D * X = N via Gaussian elimination with partial pivoting (direct /)
    for (uint32_t k = 0u; k < S; k++) {
        uint32_t piv = k;
        double best = fabs(D[k * S + k]);
        for (uint32_t r = k + 1u; r < S; r++) {
            double v = fabs(D[r * S + k]);
            if (v > best) { best = v; piv = r; }
        }
        if (piv != k) {
            for (uint32_t c = 0u; c < S; c++) {
                double td = D[k * S + c]; D[k * S + c] = D[piv * S + c]; D[piv * S + c] = td;
                double tn = N[k * S + c]; N[k * S + c] = N[piv * S + c]; N[piv * S + c] = tn;
            }
        }
        double diag = D[k * S + k];
        for (uint32_t r = k + 1u; r < S; r++) {
            double f = D[r * S + k] / diag;
            D[r * S + k] = 0.0;
            for (uint32_t c = k + 1u; c < S; c++) D[r * S + c] -= f * D[k * S + c];
            for (uint32_t c = 0u; c < S; c++) N[r * S + c] -= f * N[k * S + c];
        }
    }
    double X[400];
    for (int r = (int)S - 1; r >= 0; r--) {
        double diag = D[(uint32_t)r * S + (uint32_t)r];
        for (uint32_t c = 0u; c < S; c++) {
            double s = N[(uint32_t)r * S + c];
            for (uint32_t k = (uint32_t)r + 1u; k < S; k++) {
                s -= D[(uint32_t)r * S + k] * X[k * S + c];
            }
            X[(uint32_t)r * S + c] = s / diag;
        }
    }
    for (int s = 0; s < sq; s++) {
        mat_mul_d64(S, X, X, T);
        memcpy(X, T, (size_t)SS * sizeof(double));
    }
    // Clamp tiny numerical noise < 0 and normalize rows
    for (uint32_t i = 0u; i < S; i++) {
        double rs = 0.0;
        for (uint32_t j = 0u; j < S; j++) {
            double v = X[i * S + j];
            if (v < 0.0 && v > -1e-6) v = 0.0;
            X[i * S + j] = v;
            rs += v;
        }
        if (rs > 0.0 && fabs(rs - 1.0) < 1e-3) {
            for (uint32_t j = 0u; j < S; j++) X[i * S + j] /= rs;
        }
    }
    memcpy(P_out, X, (size_t)SS * sizeof(double));
}

static void eval_trans_one(const phylo_q_decomp *qd, double t, double rc,
                           float *p_dst, float *dp_dst, float *d2p_dst)
{
    const uint32_t S = qd->S;
    const uint32_t SS = S * S;
    const double rt = rc * t;
    if (qd->reversible) {
        double e0[BM_PHYLO_MAX_STATES];
        double e1[BM_PHYLO_MAX_STATES];
        double e2[BM_PHYLO_MAX_STATES];
        for (uint32_t k = 0u; k < S; k++) {
            double l = qd->lam[k];
            double arg = l * rt;
            double ek = (arg < -700.0) ? 0.0 : exp(arg);
            e0[k] = ek;
            if (dp_dst != NULL) e1[k] = (rc * l) * ek;
            if (d2p_dst != NULL) e2[k] = (rc * rc * l * l) * ek;
        }
        for (uint32_t i = 0u; i < S; i++) {
            const double *Vi = qd->V + i * S;
            for (uint32_t j = 0u; j < S; j++) {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0;
                for (uint32_t k = 0u; k < S; k++) {
                    double vwk = Vi[k] * qd->W[k * S + j];
                    s0 += vwk * e0[k];
                    if (dp_dst != NULL) s1 += vwk * e1[k];
                    if (d2p_dst != NULL) s2 += vwk * e2[k];
                }
                if (s0 < 0.0 && s0 > -1e-6) s0 = 0.0;
                p_dst[i * S + j] = (float)s0;
                if (dp_dst != NULL) dp_dst[i * S + j] = (float)s1;
                if (d2p_dst != NULL) d2p_dst[i * S + j] = (float)s2;
            }
        }
    } else {
        double M[400], P[400], dP[400], d2P[400];
        for (uint32_t i = 0u; i < SS; i++) M[i] = qd->Q[i] * rt;
        expm_pade6_d64(S, M, P);
        for (uint32_t i = 0u; i < SS; i++) p_dst[i] = (float)P[i];
        if (dp_dst != NULL) {
            mat_mul_d64(S, qd->Q, P, dP);
            for (uint32_t i = 0u; i < SS; i++) dp_dst[i] = (float)(rc * dP[i]);
        }
        if (d2p_dst != NULL) {
            mat_mul_d64(S, qd->Q2, P, d2P);
            for (uint32_t i = 0u; i < SS; i++) {
                d2p_dst[i] = (float)(rc * rc * d2P[i]);
            }
        }
    }
}

typedef struct trans_job {
    const phylo_q_decomp *qd;
    const float *branch_lens;
    const float *rate_cats;
    float *p_out;
    float *dp_out;
    float *d2p_out;
    uint32_t n_rates;
    uint32_t b0;
    uint32_t b1;
    uint32_t parts;
    phylo_ssq_d ssq[BM_SME_MAX_THREADS];
    _Atomic uint32_t flags;
} trans_job;

static void trans_worker(void *vctx, uint32_t tid)
{
    trans_job *j = (trans_job *)vctx;
    const uint32_t span = j->b1 - j->b0;
    const uint32_t lo = j->b0 + (uint32_t)(((uint64_t)span * tid) / j->parts);
    const uint32_t hi =
        j->b0 + (uint32_t)(((uint64_t)span * (tid + 1u)) / j->parts);
    const uint32_t S = j->qd->S;
    const uint32_t SS = S * S;
    const uint32_t C = j->n_rates;
    phylo_ssq_d acc = {0.0, 0.0, 0.0};
    uint32_t lf = 0u;
    for (uint32_t b = lo; b < hi; b++) {
        float tb = j->branch_lens[b];
        if (!isfinite(tb)) { lf |= PHYLO_ST_NONFINITE; continue; }
        if (tb < 0.0f) { lf |= PHYLO_ST_RANGE; continue; }
        for (uint32_t c = 0u; c < C; c++) {
            double rc = j->rate_cats != NULL ? (double)j->rate_cats[c] : 1.0;
            size_t base = ((size_t)b * C + c) * SS;
            float *pd = j->p_out + base;
            float *dp = j->dp_out != NULL ? (j->dp_out + base) : NULL;
            float *d2 = j->d2p_out != NULL ? (j->d2p_out + base) : NULL;
            eval_trans_one(j->qd, (double)tb, rc, pd, dp, d2);
            for (uint32_t k = 0u; k < SS; k++) {
                if (!isfinite(pd[k]) || (dp != NULL && !isfinite(dp[k])) ||
                    (d2 != NULL && !isfinite(d2[k]))) {
                    lf |= PHYLO_ST_NONFINITE;
                } else {
                    ssq_add_d(&acc, (double)pd[k]);
                }
            }
        }
    }
    if (lf != 0u) atomic_fetch_or_explicit(&j->flags, lf, memory_order_relaxed);
    j->ssq[tid] = acc;
}

PHYLO_HIDDEN bm_status bm_phylo_cpu_trans_range(
    const float *q_mat, const float *pi, const float *branch_lens,
    const float *rate_cats, float *p_out, float *dp_out, float *d2p_out,
    const bm_phylo_trans_params *params, uint32_t b0, uint32_t b1,
    double *ssq_sc_out, double *ssq_ss_out, double *peak_out)
{
    uint32_t flags = 0u;
    // Validate branch_lens & rate_cats with strict NONFINITE > RANGE priority
    for (uint32_t b = 0u; b < params->n_branches; b++) {
        if (!isfinite(branch_lens[b])) flags |= PHYLO_ST_NONFINITE;
        else if (branch_lens[b] < 0.0f) flags |= PHYLO_ST_RANGE;
    }
    if (rate_cats != NULL) {
        for (uint32_t c = 0u; c < params->n_rates; c++) {
            if (!isfinite(rate_cats[c])) flags |= PHYLO_ST_NONFINITE;
            else if (rate_cats[c] < 0.0f) flags |= PHYLO_ST_RANGE;
        }
    } else if (params->n_rates > 1u) {
        return BM_ERR_ARG;
    }
    phylo_q_decomp qd;
    bm_status qst =
        phylo_validate_and_decomp_q(q_mat, pi, params->n_states, &qd);
    if (qst == BM_ERR_NONFINITE) flags |= PHYLO_ST_NONFINITE;
    else if (qst == BM_ERR_RANGE) flags |= PHYLO_ST_RANGE;
    else if (qst != BM_OK) return qst;
    if (flags != 0u) return flags_to_status(flags);

    if (b1 <= b0) {
        if (ssq_sc_out != NULL) *ssq_sc_out = 0.0;
        if (ssq_ss_out != NULL) *ssq_ss_out = 0.0;
        if (peak_out != NULL) *peak_out = 0.0;
        return BM_OK;
    }
    uint32_t span = b1 - b0;
    uint32_t parts = resolve_threads(params->threads, span,
                                     params->n_states == 20u ? 2u : 16u);
    trans_job job;
    memset(&job, 0, sizeof job);
    job.qd = &qd;
    job.branch_lens = branch_lens;
    job.rate_cats = rate_cats;
    job.p_out = p_out;
    job.dp_out = dp_out;
    job.d2p_out = d2p_out;
    job.n_rates = params->n_rates;
    job.b0 = b0;
    job.b1 = b1;
    job.parts = parts;
    atomic_init(&job.flags, 0u);
    if (parts == 1u) trans_worker(&job, 0u);
    else bm_sme_pool_run(trans_worker, &job, parts);

    uint32_t jf = atomic_load_explicit(&job.flags, memory_order_relaxed);
    if (jf != 0u) return flags_to_status(jf);
    phylo_ssq_d tot = {0.0, 0.0, 0.0};
    for (uint32_t i = 0u; i < parts; i++) ssq_merge_d(&tot, &job.ssq[i]);
    if (ssq_sc_out != NULL) *ssq_sc_out = tot.sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = tot.ss;
    if (peak_out != NULL) *peak_out = tot.peak;
    return BM_OK;
}

bm_status bm_cpu_phylo_trans_probs_f32(const float *q_mat, const float *pi,
                                       const float *branch_lens,
                                       const float *rate_cats, float *p_out,
                                       float *dp_out, float *d2p_out,
                                       const bm_phylo_trans_params *params,
                                       bm_phylo_info *info)
{
    bm_status st = bm_phylo_trans_params_check(params);
    if (st != BM_OK) return st;
    if (q_mat == NULL || branch_lens == NULL || p_out == NULL) {
        return BM_ERR_ARG;
    }
    if (rate_cats == NULL && params->n_rates > 1u) return BM_ERR_ARG;
    const size_t q_bytes = (size_t)params->n_states * params->n_states * 4u;
    const size_t out_bytes = (size_t)params->n_branches * params->n_rates *
                             params->n_states * params->n_states * 4u;
    phylo_ptr_range outs[3] = {
        {p_out, out_bytes},
        {dp_out, dp_out != NULL ? out_bytes : 0u},
        {d2p_out, d2p_out != NULL ? out_bytes : 0u},
    };
    phylo_ptr_range ins[4] = {
        {q_mat, q_bytes},
        {pi, pi != NULL ? (size_t)params->n_states * 4u : 0u},
        {branch_lens, (size_t)params->n_branches * 4u},
        {rate_cats, rate_cats != NULL ? (size_t)params->n_rates * 4u : 0u},
    };
    if (check_cpu_overlaps(outs, 3u, ins, 4u)) return BM_ERR_ARG;

    double sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_phylo_cpu_trans_range(q_mat, pi, branch_lens, rate_cats, p_out,
                                  dp_out, d2p_out, params, 0u,
                                  params->n_branches, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_branches;
        phylo_ssq_d tot = {sc, ss, pk};
        uint64_t cnt = (uint64_t)params->n_branches * params->n_rates *
                       params->n_states * params->n_states;
        info->output_rms = ssq_rms_d(&tot, cnt);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Op 2: BEAGLE-Class Felsenstein Pruning (Sethi-Ullman O(log N) Stack +
// Exact Power-of-Two Integer Exponent Rescaling)
// ---------------------------------------------------------------------------

typedef struct phylo_sched_op {
    uint32_t left_is_tip;
    uint32_t right_is_tip;
    uint32_t left_id;
    uint32_t right_id;
    uint32_t left_edge;
    uint32_t right_edge;
    uint32_t dst_slot;
    uint32_t flags;
} phylo_sched_op;

// Validates postorder binary tree ops and compiles an exact Sethi-Ullman
// O(log N) stack schedule (stack depth <= 13 for any tree up to 4096 taxa).
static bm_status phylo_build_schedule(const bm_phylo_postorder_op *ops,
                                      uint32_t n_taxa, uint32_t n_branches,
                                      phylo_sched_op *sched_out)
{
    const uint32_t n_int = n_taxa - 1u;
    const uint32_t n_nodes = 2u * n_taxa - 1u;
    uint32_t *op_idx = (uint32_t *)malloc((size_t)n_nodes * sizeof(uint32_t));
    uint8_t *used = (uint8_t *)calloc(n_nodes, sizeof(uint8_t));
    uint32_t *su = (uint32_t *)calloc(n_nodes, sizeof(uint32_t));
    uint32_t *slot_of = (uint32_t *)calloc(n_nodes, sizeof(uint32_t));
    if (op_idx == NULL || used == NULL || su == NULL || slot_of == NULL) {
        free(op_idx); free(used); free(su); free(slot_of);
        return BM_ERR_MEMORY;
    }
    for (uint32_t i = 0u; i < n_nodes; i++) op_idx[i] = UINT32_MAX;

    for (uint32_t k = 0u; k < n_int; k++) {
        const bm_phylo_postorder_op *op = &ops[k];
        if (op->reserved != 0u || op->parent < n_taxa ||
            op->parent >= n_nodes || op->left >= n_nodes ||
            op->right >= n_nodes || op->left == op->right ||
            op->left_edge >= n_branches || op->right_edge >= n_branches ||
            op_idx[op->parent] != UINT32_MAX || used[op->left] != 0u ||
            used[op->right] != 0u) {
            free(op_idx); free(used); free(su); free(slot_of);
            return BM_ERR_RANGE;
        }
        if ((op->left >= n_taxa && op_idx[op->left] == UINT32_MAX) ||
            (op->right >= n_taxa && op_idx[op->right] == UINT32_MAX)) {
            free(op_idx); free(used); free(su); free(slot_of);
            return BM_ERR_RANGE;
        }
        used[op->left] = 1u;
        used[op->right] = 1u;
        op_idx[op->parent] = k;
        uint32_t dL = op->left < n_taxa ? 0u : su[op->left];
        uint32_t dR = op->right < n_taxa ? 0u : su[op->right];
        if (dL == 0u && dR == 0u) su[op->parent] = 1u;
        else if (dL == 0u) su[op->parent] = dR;
        else if (dR == 0u) su[op->parent] = dL;
        else if (dL == dR) su[op->parent] = dL + 1u;
        else su[op->parent] = dL > dR ? dL : dR;
    }

    const uint32_t root = ops[n_int - 1u].parent;
    if (su[root] > PHYLO_MAX_STACK) {
        free(op_idx); free(used); free(su); free(slot_of);
        return BM_ERR_RANGE;
    }

    // Iterative Sethi-Ullman DFS assigning explicit stack slots [0..13]
    typedef struct su_frame {
        uint32_t node;
        uint32_t base_slot;
        uint8_t state;
    } su_frame;
    su_frame *stk = (su_frame *)malloc((size_t)(n_int + 2u) * sizeof(su_frame));
    if (stk == NULL) {
        free(op_idx); free(used); free(su); free(slot_of);
        return BM_ERR_MEMORY;
    }
    uint32_t sp = 0u;
    uint32_t emit = 0u;
    stk[sp++] = (su_frame){root, 0u, 0u};
    while (sp > 0u) {
        su_frame *f = &stk[sp - 1u];
        const bm_phylo_postorder_op *op = &ops[op_idx[f->node]];
        uint32_t L = op->left, R = op->right;
        uint32_t dL = L < n_taxa ? 0u : su[L];
        uint32_t dR = R < n_taxa ? 0u : su[R];
        if (f->state == 0u) {
            f->state = 1u;
            if (dL > 0u && dR > 0u) {
                if (dL >= dR) {
                    uint32_t s1 = f->base_slot;
                    uint32_t s2 = f->base_slot + 1u;
                    stk[sp++] = (su_frame){R, s2, 0u};
                    stk[sp++] = (su_frame){L, s1, 0u};
                } else {
                    uint32_t s1 = f->base_slot;
                    uint32_t s2 = f->base_slot + 1u;
                    stk[sp++] = (su_frame){L, s2, 0u};
                    stk[sp++] = (su_frame){R, s1, 0u};
                }
            } else if (dL > 0u) {
                stk[sp++] = (su_frame){L, f->base_slot, 0u};
            } else if (dR > 0u) {
                stk[sp++] = (su_frame){R, f->base_slot, 0u};
            }
        } else {
            slot_of[f->node] = f->base_slot;
            phylo_sched_op *so = &sched_out[emit++];
            so->left_is_tip = L < n_taxa ? 1u : 0u;
            so->right_is_tip = R < n_taxa ? 1u : 0u;
            so->left_id = L < n_taxa ? L : slot_of[L];
            so->right_id = R < n_taxa ? R : slot_of[R];
            so->left_edge = op->left_edge;
            so->right_edge = op->right_edge;
            so->dst_slot = f->base_slot;
            so->flags = (f->node == root) ? 1u : 0u;
            sp--;
        }
    }
    free(stk);
    free(op_idx); free(used); free(su); free(slot_of);
    return (emit == n_int) ? BM_OK : BM_ERR_RANGE;
}

static inline float pow2_scale_extract(float m, int *exp_out)
{
    if (m >= FLT_MIN && m <= FLT_MAX) {
        int e = (int)((f32_to_u32(m) >> 23) & 0xFFu) - 127;
        if (e >= -125 && e <= 125) {
            *exp_out = e;
            return u32_to_f32((uint32_t)(127 - e) << 23);
        }
    }
    int e = 0;
    (void)frexpf(m, &e);
    *exp_out = e;
    return ldexpf(1.0f, -e);
}

typedef struct fels_job {
    const phylo_sched_op *sched;
    uint32_t n_int;
    uint32_t n_taxa;
    uint32_t n_branches;
    uint32_t n_sites;
    uint32_t n_rates;
    uint32_t n_states;
    const uint8_t *tip_states;
    const float *site_weights;
    const float *trans_probs;
    const float *tip_lut_dna; // [n_branches * n_rates * 16 * 4]
    const float *p_col_dna;   // [n_branches * n_rates * 16] transposed cols
    const float *aa_rowsum;   // [n_branches * n_rates * 20]
    const float *pi;
    const float *rate_weights;
    float *site_logl_out;
    uint32_t s0;
    uint32_t s1;
    uint32_t parts;
    double tot_logl[BM_SME_MAX_THREADS];
    phylo_ssq_d ssq[BM_SME_MAX_THREADS];
    _Atomic uint32_t flags;
} fels_job;

static void fels_worker_dna(void *vctx, uint32_t tid)
{
    fels_job *j = (fels_job *)vctx;
    const uint32_t span = j->s1 - j->s0;
    const uint32_t lo = j->s0 + (uint32_t)(((uint64_t)span * tid) / j->parts);
    const uint32_t hi =
        j->s0 + (uint32_t)(((uint64_t)span * (tid + 1u)) / j->parts);
    const uint32_t n_int = j->n_int;
    const uint32_t n_sites = j->n_sites;
    const uint32_t C = j->n_rates;
    const phylo_sched_op *sched = j->sched;
    const float32x4_t v_pi = vld1q_f32(j->pi);
    double sum_logl = 0.0;
    phylo_ssq_d acc = {0.0, 0.0, 0.0};
    uint32_t lf = 0u;

    float32x4_t stk_v[PHYLO_MAX_STACK];
    int stk_e[PHYLO_MAX_STACK];

    for (uint32_t s = lo; s < hi; s++) {
        double cat_s[BM_PHYLO_MAX_RATES];
        int cat_e[BM_PHYLO_MAX_RATES];
        int max_e = INT_MIN;
        int any_pos = 0;

        for (uint32_t c = 0u; c < C; c++) {
            for (uint32_t op_i = 0u; op_i < n_int; op_i++) {
                const phylo_sched_op op = sched[op_i];
                float32x4_t vL, vR;
                int eL = 0, eR = 0;
                if (op.left_is_tip) {
                    uint8_t st =
                        j->tip_states[(size_t)op.left_id * n_sites + s];
                    if (st == 0u || st > 15u) {
                        lf |= PHYLO_ST_RANGE;
                        st = 15u;
                    }
                    const float *lut =
                        j->tip_lut_dna +
                        (((size_t)op.left_edge * C + c) * 16u + st) * 4u;
                    vL = vld1q_f32(lut);
                } else {
                    float32x4_t ch = stk_v[op.left_id];
                    eL = stk_e[op.left_id];
                    const float *pc =
                        j->p_col_dna + ((size_t)op.left_edge * C + c) * 16u;
                    vL = vmulq_laneq_f32(vld1q_f32(pc + 0u), ch, 0);
                    vL = vfmaq_laneq_f32(vL, vld1q_f32(pc + 4u), ch, 1);
                    vL = vfmaq_laneq_f32(vL, vld1q_f32(pc + 8u), ch, 2);
                    vL = vfmaq_laneq_f32(vL, vld1q_f32(pc + 12u), ch, 3);
                }
                if (op.right_is_tip) {
                    uint8_t st =
                        j->tip_states[(size_t)op.right_id * n_sites + s];
                    if (st == 0u || st > 15u) {
                        lf |= PHYLO_ST_RANGE;
                        st = 15u;
                    }
                    const float *lut =
                        j->tip_lut_dna +
                        (((size_t)op.right_edge * C + c) * 16u + st) * 4u;
                    vR = vld1q_f32(lut);
                } else {
                    float32x4_t ch = stk_v[op.right_id];
                    eR = stk_e[op.right_id];
                    const float *pc =
                        j->p_col_dna + ((size_t)op.right_edge * C + c) * 16u;
                    vR = vmulq_laneq_f32(vld1q_f32(pc + 0u), ch, 0);
                    vR = vfmaq_laneq_f32(vR, vld1q_f32(pc + 4u), ch, 1);
                    vR = vfmaq_laneq_f32(vR, vld1q_f32(pc + 8u), ch, 2);
                    vR = vfmaq_laneq_f32(vR, vld1q_f32(pc + 12u), ch, 3);
                }
                float32x4_t vp = vmulq_f32(vL, vR);
                int esum = (eL <= INT_MIN / 8 || eR <= INT_MIN / 8)
                               ? (INT_MIN / 4)
                               : (eL + eR);
                float m = vmaxvq_f32(vp);
                if (!isfinite(m)) {
                    lf |= PHYLO_ST_NONFINITE;
                    stk_v[op.dst_slot] = vdupq_n_f32(0.0f);
                    stk_e[op.dst_slot] = INT_MIN / 4;
                } else if (m <= 0.0f || esum <= INT_MIN / 8) {
                    stk_v[op.dst_slot] = vdupq_n_f32(0.0f);
                    stk_e[op.dst_slot] = INT_MIN / 4;
                } else {
                    int de = 0;
                    float sc = pow2_scale_extract(m, &de);
                    stk_v[op.dst_slot] = vmulq_n_f32(vp, sc);
                    stk_e[op.dst_slot] = esum + de;
                }
            }
            float32x4_t root_v = stk_v[0];
            int root_e = stk_e[0];
            float dot = vaddvq_f32(vmulq_f32(root_v, v_pi));
            double wc =
                j->rate_weights != NULL ? (double)j->rate_weights[c]
                                        : (1.0 / (double)C);
            if (root_e > INT_MIN / 8 && dot > 0.0f && isfinite(dot)) {
                cat_s[c] = wc * (double)dot;
                cat_e[c] = root_e;
                if (root_e > max_e) max_e = root_e;
                any_pos = 1;
            } else {
                cat_s[c] = 0.0;
                cat_e[c] = INT_MIN / 4;
            }
        }

        double site_ll = -INFINITY;
        if (any_pos) {
            double mix = 0.0;
            for (uint32_t c = 0u; c < C; c++) {
                if (cat_s[c] > 0.0) {
                    int diff = cat_e[c] - max_e;
                    if (diff > -1000) mix += ldexp(cat_s[c], diff);
                }
            }
            site_ll = (double)max_e * PHYLO_LN2 + log(mix);
        }
        float out_f = (float)site_ll;
        j->site_logl_out[s] = out_f;
        double sw = j->site_weights != NULL ? (double)j->site_weights[s] : 1.0;
        if (isfinite(site_ll)) {
            sum_logl += sw * site_ll;
            ssq_add_d(&acc, (double)out_f);
        }
    }
    if (lf != 0u) atomic_fetch_or_explicit(&j->flags, lf, memory_order_relaxed);
    j->tot_logl[tid] = sum_logl;
    j->ssq[tid] = acc;
}

static void fels_worker_aa(void *vctx, uint32_t tid)
{
    fels_job *j = (fels_job *)vctx;
    const uint32_t span = j->s1 - j->s0;
    const uint32_t lo = j->s0 + (uint32_t)(((uint64_t)span * tid) / j->parts);
    const uint32_t hi =
        j->s0 + (uint32_t)(((uint64_t)span * (tid + 1u)) / j->parts);
    const uint32_t n_int = j->n_int;
    const uint32_t n_sites = j->n_sites;
    const uint32_t C = j->n_rates;
    const phylo_sched_op *sched = j->sched;
    double sum_logl = 0.0;
    phylo_ssq_d acc = {0.0, 0.0, 0.0};
    uint32_t lf = 0u;

    // 4-site NEON vectorized AA pruning: stk_v[slot][state] holds 4 sites
    float32x4_t stk_v[PHYLO_MAX_STACK][20];
    int stk_e[PHYLO_MAX_STACK][4];

    for (uint32_t s = lo; s < hi; s += 4u) {
        uint32_t rem = hi - s;
        if (rem > 4u) rem = 4u;
        double cat_s[BM_PHYLO_MAX_RATES][4];
        int cat_e[BM_PHYLO_MAX_RATES][4];
        int max_e[4] = {INT_MIN, INT_MIN, INT_MIN, INT_MIN};
        int any_pos[4] = {0, 0, 0, 0};

        for (uint32_t c = 0u; c < C; c++) {
            for (uint32_t op_i = 0u; op_i < n_int; op_i++) {
                const phylo_sched_op op = sched[op_i];
                float32x4_t vL[20], vR[20];
                int eL[4] = {0, 0, 0, 0};
                int eR[4] = {0, 0, 0, 0};

                if (op.left_is_tip) {
                    const float *P =
                        j->trans_probs + ((size_t)op.left_edge * C + c) * 400u;
                    const float *RS =
                        j->aa_rowsum + ((size_t)op.left_edge * C + c) * 20u;
                    const uint8_t *trow =
                        j->tip_states + (size_t)op.left_id * n_sites + s;
                    uint8_t st[4];
                    for (uint32_t k = 0u; k < 4u; k++) {
                        st[k] = k < rem ? trow[k] : 20u;
                    }
                    for (uint32_t i = 0u; i < 20u; i++) {
                        const float *Pi = P + i * 20u;
                        float tmp[4];
                        for (uint32_t k = 0u; k < 4u; k++) {
                            float pv = st[k] < 20u ? Pi[st[k]] : RS[i];
                            tmp[k] = pv > 0.0f ? pv : 0.0f;
                        }
                        vL[i] = vld1q_f32(tmp);
                    }
                } else {
                    const float *P =
                        j->trans_probs + ((size_t)op.left_edge * C + c) * 400u;
                    const float32x4_t *ch = stk_v[op.left_id];
                    for (uint32_t k = 0u; k < 4u; k++) eL[k] = stk_e[op.left_id][k];
                    for (uint32_t i = 0u; i < 20u; i++) {
                        const float *Pi = P + i * 20u;
                        float32x4_t a0 = vmulq_n_f32(ch[0], Pi[0]);
                        float32x4_t a1 = vmulq_n_f32(ch[1], Pi[1]);
                        for (uint32_t col = 2u; col < 20u; col += 2u) {
                            a0 = vfmaq_n_f32(a0, ch[col], Pi[col]);
                            a1 = vfmaq_n_f32(a1, ch[col + 1u], Pi[col + 1u]);
                        }
                        vL[i] = vaddq_f32(a0, a1);
                    }
                }

                if (op.right_is_tip) {
                    const float *P =
                        j->trans_probs + ((size_t)op.right_edge * C + c) * 400u;
                    const float *RS =
                        j->aa_rowsum + ((size_t)op.right_edge * C + c) * 20u;
                    const uint8_t *trow =
                        j->tip_states + (size_t)op.right_id * n_sites + s;
                    uint8_t st[4];
                    for (uint32_t k = 0u; k < 4u; k++) {
                        st[k] = k < rem ? trow[k] : 20u;
                    }
                    for (uint32_t i = 0u; i < 20u; i++) {
                        const float *Pi = P + i * 20u;
                        float tmp[4];
                        for (uint32_t k = 0u; k < 4u; k++) {
                            float pv = st[k] < 20u ? Pi[st[k]] : RS[i];
                            tmp[k] = pv > 0.0f ? pv : 0.0f;
                        }
                        vR[i] = vld1q_f32(tmp);
                    }
                } else {
                    const float *P =
                        j->trans_probs + ((size_t)op.right_edge * C + c) * 400u;
                    const float32x4_t *ch = stk_v[op.right_id];
                    for (uint32_t k = 0u; k < 4u; k++) eR[k] = stk_e[op.right_id][k];
                    for (uint32_t i = 0u; i < 20u; i++) {
                        const float *Pi = P + i * 20u;
                        float32x4_t a0 = vmulq_n_f32(ch[0], Pi[0]);
                        float32x4_t a1 = vmulq_n_f32(ch[1], Pi[1]);
                        for (uint32_t col = 2u; col < 20u; col += 2u) {
                            a0 = vfmaq_n_f32(a0, ch[col], Pi[col]);
                            a1 = vfmaq_n_f32(a1, ch[col + 1u], Pi[col + 1u]);
                        }
                        vR[i] = vaddq_f32(a0, a1);
                    }
                }

                float32x4_t vmax = vdupq_n_f32(0.0f);
                float32x4_t *dst = stk_v[op.dst_slot];
                for (uint32_t i = 0u; i < 20u; i++) {
                    float32x4_t vp = vmulq_f32(vL[i], vR[i]);
                    dst[i] = vp;
                    vmax = vmaxq_f32(vmax, vp);
                }
                float m4[4], sc4[4];
                vst1q_f32(m4, vmax);
                for (uint32_t k = 0u; k < 4u; k++) {
                    int esum = (eL[k] <= INT_MIN / 8 || eR[k] <= INT_MIN / 8)
                                   ? (INT_MIN / 4)
                                   : (eL[k] + eR[k]);
                    if (!isfinite(m4[k])) {
                        if (k < rem) lf |= PHYLO_ST_NONFINITE;
                        sc4[k] = 0.0f;
                        stk_e[op.dst_slot][k] = INT_MIN / 4;
                    } else if (m4[k] <= 0.0f || esum <= INT_MIN / 8) {
                        sc4[k] = 0.0f;
                        stk_e[op.dst_slot][k] = INT_MIN / 4;
                    } else {
                        int de = 0;
                        sc4[k] = pow2_scale_extract(m4[k], &de);
                        stk_e[op.dst_slot][k] = esum + de;
                    }
                }
                float32x4_t vsc = vld1q_f32(sc4);
                for (uint32_t i = 0u; i < 20u; i++) {
                    dst[i] = vmulq_f32(dst[i], vsc);
                }
            }

            float32x4_t vdot = vdupq_n_f32(0.0f);
            for (uint32_t i = 0u; i < 20u; i++) {
                vdot = vfmaq_n_f32(vdot, stk_v[0][i], j->pi[i]);
            }
            float dot4[4];
            vst1q_f32(dot4, vdot);
            double wc =
                j->rate_weights != NULL ? (double)j->rate_weights[c]
                                        : (1.0 / (double)C);
            for (uint32_t k = 0u; k < rem; k++) {
                int re = stk_e[0][k];
                if (re > INT_MIN / 8 && dot4[k] > 0.0f && isfinite(dot4[k])) {
                    cat_s[c][k] = wc * (double)dot4[k];
                    cat_e[c][k] = re;
                    if (re > max_e[k]) max_e[k] = re;
                    any_pos[k] = 1;
                } else {
                    cat_s[c][k] = 0.0;
                    cat_e[c][k] = INT_MIN / 4;
                }
            }
        }

        for (uint32_t k = 0u; k < rem; k++) {
            double site_ll = -INFINITY;
            if (any_pos[k]) {
                double mix = 0.0;
                for (uint32_t c = 0u; c < C; c++) {
                    if (cat_s[c][k] > 0.0) {
                        int diff = cat_e[c][k] - max_e[k];
                        if (diff > -1000) mix += ldexp(cat_s[c][k], diff);
                    }
                }
                site_ll = (double)max_e[k] * PHYLO_LN2 + log(mix);
            }
            float out_f = (float)site_ll;
            j->site_logl_out[s + k] = out_f;
            double sw = j->site_weights != NULL
                            ? (double)j->site_weights[s + k]
                            : 1.0;
            if (isfinite(site_ll)) {
                sum_logl += sw * site_ll;
                ssq_add_d(&acc, (double)out_f);
            }
        }
    }
    if (lf != 0u) atomic_fetch_or_explicit(&j->flags, lf, memory_order_relaxed);
    j->tot_logl[tid] = sum_logl;
    j->ssq[tid] = acc;
}

PHYLO_HIDDEN bm_status bm_phylo_cpu_felsenstein_range(
    const bm_phylo_postorder_op *ops, const uint8_t *tip_states,
    const float *site_weights, const float *trans_probs, const float *pi,
    const float *rate_weights, float *site_logl_out,
    const bm_phylo_felsenstein_params *params, uint32_t s0, uint32_t s1,
    double *tot_logl_out, double *ssq_sc_out, double *ssq_ss_out,
    double *peak_out)
{
    const uint32_t S = params->n_states;
    const uint32_t SS = S * S;
    const uint32_t C = params->n_rates;
    const uint32_t E = params->n_branches;
    const uint32_t n_int = params->n_taxa - 1u;

    // Validate float inputs with strict NONFINITE > RANGE priority
    uint32_t flags = 0u;
    double pi_sum = 0.0;
    for (uint32_t i = 0u; i < S; i++) {
        if (!isfinite(pi[i])) flags |= PHYLO_ST_NONFINITE;
        else if (pi[i] <= 0.0f) flags |= PHYLO_ST_RANGE;
        else pi_sum += (double)pi[i];
    }
    if ((flags & PHYLO_ST_NONFINITE) == 0u && fabs(pi_sum - 1.0) > 1e-3) {
        flags |= PHYLO_ST_RANGE;
    }
    if (rate_weights != NULL) {
        double rw_sum = 0.0;
        for (uint32_t c = 0u; c < C; c++) {
            if (!isfinite(rate_weights[c])) flags |= PHYLO_ST_NONFINITE;
            else if (rate_weights[c] <= 0.0f) flags |= PHYLO_ST_RANGE;
            else rw_sum += (double)rate_weights[c];
        }
        if ((flags & PHYLO_ST_NONFINITE) == 0u && fabs(rw_sum - 1.0) > 1e-3) {
            flags |= PHYLO_ST_RANGE;
        }
    }
    if (site_weights != NULL) {
        for (uint32_t s = s0; s < s1; s++) {
            if (!isfinite(site_weights[s])) flags |= PHYLO_ST_NONFINITE;
            else if (site_weights[s] < 0.0f) flags |= PHYLO_ST_RANGE;
        }
    }
    const size_t total_p = (size_t)E * C * SS;
    for (size_t k = 0u; k < total_p; k++) {
        if (!isfinite(trans_probs[k])) flags |= PHYLO_ST_NONFINITE;
        else if (trans_probs[k] < -1e-6f) flags |= PHYLO_ST_RANGE;
    }
    if (flags != 0u) return flags_to_status(flags);

    phylo_sched_op *sched =
        (phylo_sched_op *)malloc((size_t)n_int * sizeof(phylo_sched_op));
    if (sched == NULL) return BM_ERR_MEMORY;
    bm_status sst = phylo_build_schedule(ops, params->n_taxa, E, sched);
    if (sst != BM_OK) {
        free(sched);
        return sst;
    }
    if (s1 <= s0) {
        free(sched);
        if (tot_logl_out != NULL) *tot_logl_out = 0.0;
        if (ssq_sc_out != NULL) *ssq_sc_out = 0.0;
        if (ssq_ss_out != NULL) *ssq_ss_out = 0.0;
        if (peak_out != NULL) *peak_out = 0.0;
        return BM_OK;
    }

    int lut_slot = -1, pcol_slot = -1, rs_slot = -1;
    float *tip_lut = NULL, *p_col = NULL, *aa_rs = NULL;
    if (S == 4u) {
        tip_lut = (float *)phylo_scratch_alloc(
            (size_t)E * C * 16u * 4u * sizeof(float), &lut_slot);
        p_col = (float *)phylo_scratch_alloc(
            (size_t)E * C * 16u * sizeof(float), &pcol_slot);
        if (tip_lut == NULL || p_col == NULL) {
            phylo_scratch_free(tip_lut, lut_slot);
            phylo_scratch_free(p_col, pcol_slot);
            free(sched);
            return BM_ERR_MEMORY;
        }
        for (uint32_t e = 0u; e < E; e++) {
            for (uint32_t c = 0u; c < C; c++) {
                const float *P = trans_probs + ((size_t)e * C + c) * 16u;
                float *pc = p_col + ((size_t)e * C + c) * 16u;
                for (uint32_t j = 0u; j < 4u; j++) {
                    for (uint32_t i = 0u; i < 4u; i++) {
                        float v = P[i * 4u + j];
                        pc[j * 4u + i] = v < 0.0f ? 0.0f : v;
                    }
                }
                float *lut = tip_lut + ((size_t)e * C + c) * 64u;
                memset(lut, 0, 4u * sizeof(float));
                for (uint32_t m = 1u; m < 16u; m++) {
                    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (uint32_t j = 0u; j < 4u; j++) {
                        if ((m & (1u << j)) != 0u) {
                            sum[0] += pc[j * 4u + 0u];
                            sum[1] += pc[j * 4u + 1u];
                            sum[2] += pc[j * 4u + 2u];
                            sum[3] += pc[j * 4u + 3u];
                        }
                    }
                    memcpy(lut + m * 4u, sum, sizeof sum);
                }
            }
        }
    } else {
        aa_rs = (float *)phylo_scratch_alloc(
            (size_t)E * C * 20u * sizeof(float), &rs_slot);
        if (aa_rs == NULL) {
            free(sched);
            return BM_ERR_MEMORY;
        }
        for (uint32_t e = 0u; e < E; e++) {
            for (uint32_t c = 0u; c < C; c++) {
                const float *P = trans_probs + ((size_t)e * C + c) * 400u;
                float *rs = aa_rs + ((size_t)e * C + c) * 20u;
                for (uint32_t i = 0u; i < 20u; i++) {
                    float s = 0.0f;
                    for (uint32_t j = 0u; j < 20u; j++) {
                        float v = P[i * 20u + j];
                        s += v < 0.0f ? 0.0f : v;
                    }
                    rs[i] = s;
                }
            }
        }
    }

    uint32_t span = s1 - s0;
    uint32_t parts = resolve_threads(params->threads, span, S == 20u ? 8u : 32u);
    fels_job job;
    memset(&job, 0, sizeof job);
    job.sched = sched;
    job.n_int = n_int;
    job.n_taxa = params->n_taxa;
    job.n_branches = E;
    job.n_sites = params->n_sites;
    job.n_rates = C;
    job.n_states = S;
    job.tip_states = tip_states;
    job.site_weights = site_weights;
    job.trans_probs = trans_probs;
    job.tip_lut_dna = tip_lut;
    job.p_col_dna = p_col;
    job.aa_rowsum = aa_rs;
    job.pi = pi;
    job.rate_weights = rate_weights;
    job.site_logl_out = site_logl_out;
    job.s0 = s0;
    job.s1 = s1;
    job.parts = parts;
    atomic_init(&job.flags, 0u);

    if (S == 4u) {
        if (parts == 1u) fels_worker_dna(&job, 0u);
        else bm_sme_pool_run(fels_worker_dna, &job, parts);
    } else {
        if (parts == 1u) fels_worker_aa(&job, 0u);
        else bm_sme_pool_run(fels_worker_aa, &job, parts);
    }

    phylo_scratch_free(tip_lut, lut_slot);
    phylo_scratch_free(p_col, pcol_slot);
    phylo_scratch_free(aa_rs, rs_slot);
    free(sched);

    uint32_t jf = atomic_load_explicit(&job.flags, memory_order_relaxed);
    if (jf != 0u) return flags_to_status(jf);
    double total = 0.0;
    phylo_ssq_d ssq = {0.0, 0.0, 0.0};
    for (uint32_t i = 0u; i < parts; i++) {
        total += job.tot_logl[i];
        ssq_merge_d(&ssq, &job.ssq[i]);
    }
    if (tot_logl_out != NULL) *tot_logl_out = total;
    if (ssq_sc_out != NULL) *ssq_sc_out = ssq.sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = ssq.ss;
    if (peak_out != NULL) *peak_out = ssq.peak;
    return BM_OK;
}

bm_status bm_cpu_phylo_felsenstein_f32(
    const bm_phylo_postorder_op *ops, const uint8_t *tip_states,
    const float *site_weights, const float *trans_probs, const float *pi,
    const float *rate_weights, float *site_logl_out, double *total_logl_out,
    const bm_phylo_felsenstein_params *params, bm_phylo_info *info)
{
    bm_status st = bm_phylo_felsenstein_params_check(params);
    if (st != BM_OK) return st;
    if (ops == NULL || tip_states == NULL || trans_probs == NULL ||
        pi == NULL || site_logl_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t ops_bytes =
        (size_t)(params->n_taxa - 1u) * sizeof(bm_phylo_postorder_op);
    const size_t tip_bytes = (size_t)params->n_taxa * params->n_sites;
    const size_t sw_bytes = (size_t)params->n_sites * 4u;
    const size_t p_bytes = (size_t)params->n_branches * params->n_rates *
                           params->n_states * params->n_states * 4u;
    phylo_ptr_range outs[1] = {{site_logl_out, sw_bytes}};
    phylo_ptr_range ins[6] = {
        {ops, ops_bytes},
        {tip_states, tip_bytes},
        {site_weights, site_weights != NULL ? sw_bytes : 0u},
        {trans_probs, p_bytes},
        {pi, (size_t)params->n_states * 4u},
        {rate_weights, rate_weights != NULL ? (size_t)params->n_rates * 4u : 0u},
    };
    if (check_cpu_overlaps(outs, 1u, ins, 6u)) return BM_ERR_ARG;

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_phylo_cpu_felsenstein_range(ops, tip_states, site_weights,
                                        trans_probs, pi, rate_weights,
                                        site_logl_out, params, 0u,
                                        params->n_sites, &tot, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (total_logl_out != NULL) *total_logl_out = tot;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_sites;
        info->total_value = tot;
        phylo_ssq_d ssq = {sc, ss, pk};
        info->output_rms = ssq_rms_d(&ssq, params->n_sites);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Op 3: Parallel Branch-Length Derivatives, Safeguarded Newton-Raphson &
// All 2*(N_taxa - 3) NNI Topology Search Scoring
// ---------------------------------------------------------------------------

typedef struct phylo_tree_topo {
    uint32_t n_taxa;
    uint32_t n_int;
    uint32_t n_nodes;
    uint32_t n_inner;
    uint32_t root;
    int has_root_inner;
    uint32_t root_edge_l;
    uint32_t root_edge_r;
    uint32_t *parent;    // [n_nodes]
    uint32_t *sibling;   // [n_nodes]
    uint32_t *left;      // [n_nodes]
    uint32_t *right;     // [n_nodes]
    uint32_t *edge_up;   // [n_nodes] branch index to parent
    uint32_t *edge_l;    // [n_nodes]
    uint32_t *edge_r;    // [n_nodes]
    bm_phylo_nni_edge *nni_edges; // [n_inner]
} phylo_tree_topo;

static void phylo_topo_free(phylo_tree_topo *t)
{
    free(t->parent); free(t->sibling); free(t->left); free(t->right);
    free(t->edge_up); free(t->edge_l); free(t->edge_r); free(t->nni_edges);
    memset(t, 0, sizeof *t);
}

static bm_status phylo_topo_build(const bm_phylo_postorder_op *ops,
                                  uint32_t n_taxa, uint32_t n_branches,
                                  phylo_tree_topo *t)
{
    memset(t, 0, sizeof *t);
    const uint32_t n_int = n_taxa - 1u;
    const uint32_t n_nodes = 2u * n_taxa - 1u;
    const uint32_t n_inner = n_taxa - 3u;
    t->n_taxa = n_taxa;
    t->n_int = n_int;
    t->n_nodes = n_nodes;
    t->n_inner = n_inner;

    t->parent = (uint32_t *)malloc((size_t)n_nodes * sizeof(uint32_t));
    t->sibling = (uint32_t *)malloc((size_t)n_nodes * sizeof(uint32_t));
    t->left = (uint32_t *)malloc((size_t)n_nodes * sizeof(uint32_t));
    t->right = (uint32_t *)malloc((size_t)n_nodes * sizeof(uint32_t));
    t->edge_up = (uint32_t *)malloc((size_t)n_nodes * sizeof(uint32_t));
    t->edge_l = (uint32_t *)malloc((size_t)n_nodes * sizeof(uint32_t));
    t->edge_r = (uint32_t *)malloc((size_t)n_nodes * sizeof(uint32_t));
    t->nni_edges = (bm_phylo_nni_edge *)malloc(
        (size_t)(n_inner > 0u ? n_inner : 1u) * sizeof(bm_phylo_nni_edge));
    uint8_t *defined = (uint8_t *)calloc(n_nodes, sizeof(uint8_t));
    uint8_t *used = (uint8_t *)calloc(n_nodes, sizeof(uint8_t));
    uint8_t *edge_used = (uint8_t *)calloc(n_branches, sizeof(uint8_t));
    if (t->parent == NULL || t->sibling == NULL || t->left == NULL ||
        t->right == NULL || t->edge_up == NULL || t->edge_l == NULL ||
        t->edge_r == NULL || t->nni_edges == NULL || defined == NULL ||
        used == NULL || edge_used == NULL) {
        free(defined); free(used); free(edge_used);
        phylo_topo_free(t);
        return BM_ERR_MEMORY;
    }
    for (uint32_t i = 0u; i < n_nodes; i++) {
        t->parent[i] = UINT32_MAX;
        t->sibling[i] = UINT32_MAX;
        t->left[i] = UINT32_MAX;
        t->right[i] = UINT32_MAX;
        t->edge_up[i] = UINT32_MAX;
        t->edge_l[i] = UINT32_MAX;
        t->edge_r[i] = UINT32_MAX;
        if (i < n_taxa) defined[i] = 1u;
    }

    for (uint32_t k = 0u; k < n_int; k++) {
        const bm_phylo_postorder_op *op = &ops[k];
        if (op->reserved != 0u || op->parent < n_taxa ||
            op->parent >= n_nodes || op->left >= n_nodes ||
            op->right >= n_nodes || op->left == op->right ||
            op->left_edge >= n_branches || op->right_edge >= n_branches ||
            op->left_edge == op->right_edge || defined[op->parent] != 0u ||
            defined[op->left] == 0u || defined[op->right] == 0u ||
            used[op->left] != 0u || used[op->right] != 0u ||
            edge_used[op->left_edge] != 0u || edge_used[op->right_edge] != 0u) {
            free(defined); free(used); free(edge_used);
            phylo_topo_free(t);
            return BM_ERR_RANGE;
        }
        defined[op->parent] = 1u;
        used[op->left] = 1u;
        used[op->right] = 1u;
        edge_used[op->left_edge] = 1u;
        edge_used[op->right_edge] = 1u;
        t->parent[op->left] = op->parent;
        t->parent[op->right] = op->parent;
        t->sibling[op->left] = op->right;
        t->sibling[op->right] = op->left;
        t->left[op->parent] = op->left;
        t->right[op->parent] = op->right;
        t->edge_up[op->left] = op->left_edge;
        t->edge_up[op->right] = op->right_edge;
        t->edge_l[op->parent] = op->left_edge;
        t->edge_r[op->parent] = op->right_edge;
    }
    free(defined); free(used); free(edge_used);

    t->root = ops[n_int - 1u].parent;
    uint32_t rootL = t->left[t->root];
    uint32_t rootR = t->right[t->root];
    t->root_edge_l = t->edge_l[t->root];
    t->root_edge_r = t->edge_r[t->root];
    t->has_root_inner = (rootL >= n_taxa && rootR >= n_taxa) ? 1 : 0;

    // Enumerate exact N_taxa - 3 unrooted internal edges deterministically:
    // all non-root internal nodes u with parent(u) != root in postorder,
    // followed by the merged root edge (rootL, rootR) if both are internal.
    uint32_t idx = 0u;
    for (uint32_t k = 0u; k + 1u < n_int; k++) {
        uint32_t u = ops[k].parent;
        uint32_t p = t->parent[u];
        if (p == t->root) continue;
        bm_phylo_nni_edge *ne = &t->nni_edges[idx++];
        ne->node_u = u;
        ne->node_v = p;
        ne->child_a = t->left[u];
        ne->child_b = t->right[u];
        ne->child_c = t->sibling[u];
        ne->child_d = t->parent[p];
        ne->edge_id = t->edge_up[u];
        ne->edge_id2 = UINT32_MAX;
    }
    if (t->has_root_inner) {
        bm_phylo_nni_edge *ne = &t->nni_edges[idx++];
        ne->node_u = rootL;
        ne->node_v = rootR;
        ne->child_a = t->left[rootL];
        ne->child_b = t->right[rootL];
        ne->child_c = t->left[rootR];
        ne->child_d = t->right[rootR];
        ne->edge_id = t->root_edge_l;
        ne->edge_id2 = t->root_edge_r;
    }
    if (idx != n_inner) {
        phylo_topo_free(t);
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

static inline void mul_mat_vec_f32(uint32_t S, const float *P, const float *v,
                                   float *out)
{
    if (S == 4u) {
        float32x4_t vv = vld1q_f32(v);
        out[0] = vaddvq_f32(vmulq_f32(vld1q_f32(P + 0u), vv));
        out[1] = vaddvq_f32(vmulq_f32(vld1q_f32(P + 4u), vv));
        out[2] = vaddvq_f32(vmulq_f32(vld1q_f32(P + 8u), vv));
        out[3] = vaddvq_f32(vmulq_f32(vld1q_f32(P + 12u), vv));
        return;
    }
    for (uint32_t i = 0u; i < 20u; i++) {
        const float *Pi = P + i * 20u;
        float32x4_t s0 = vmulq_f32(vld1q_f32(Pi + 0u), vld1q_f32(v + 0u));
        s0 = vfmaq_f32(s0, vld1q_f32(Pi + 4u), vld1q_f32(v + 4u));
        s0 = vfmaq_f32(s0, vld1q_f32(Pi + 8u), vld1q_f32(v + 8u));
        s0 = vfmaq_f32(s0, vld1q_f32(Pi + 12u), vld1q_f32(v + 12u));
        s0 = vfmaq_f32(s0, vld1q_f32(Pi + 16u), vld1q_f32(v + 16u));
        out[i] = vaddvq_f32(s0);
    }
}

static inline void tip_prop_vec_f32(uint32_t S, const float *P, uint8_t state,
                                    float *out, uint32_t *lf)
{
    if (S == 4u) {
        if (state == 0u || state > 15u) {
            *lf |= PHYLO_ST_RANGE;
            state = 15u;
        }
        for (uint32_t i = 0u; i < 4u; i++) {
            float s = 0.0f;
            for (uint32_t j = 0u; j < 4u; j++) {
                if ((state & (1u << j)) != 0u) s += P[i * 4u + j];
            }
            out[i] = s;
        }
    } else {
        if (state < 20u) {
            for (uint32_t i = 0u; i < 20u; i++) out[i] = P[i * 20u + state];
        } else {
            for (uint32_t i = 0u; i < 20u; i++) {
                float s = 0.0f;
                for (uint32_t j = 0u; j < 20u; j++) s += P[i * 20u + j];
                out[i] = s;
            }
        }
    }
}

static inline void rescale_vec_f32(uint32_t S, float *v, int *exp_io,
                                   uint32_t *lf)
{
    float m = 0.0f;
    for (uint32_t i = 0u; i < S; i++) {
        if (!isfinite(v[i])) {
            *lf |= PHYLO_ST_NONFINITE;
            for (uint32_t k = 0u; k < S; k++) v[k] = 0.0f;
            *exp_io = INT_MIN / 4;
            return;
        }
        if (v[i] > m) m = v[i];
    }
    if (m <= 0.0f || *exp_io <= INT_MIN / 8) {
        for (uint32_t k = 0u; k < S; k++) v[k] = 0.0f;
        *exp_io = INT_MIN / 4;
        return;
    }
    int de = 0;
    float sc = pow2_scale_extract(m, &de);
    for (uint32_t i = 0u; i < S; i++) v[i] *= sc;
    *exp_io += de;
}

static inline double bilinear_pi_f32(uint32_t S, const float *pi,
                                     const float *u, const float *P,
                                     const float *v)
{
    double sum = 0.0;
    for (uint32_t i = 0u; i < S; i++) {
        const float *Pi = P + i * S;
        double row = 0.0;
        for (uint32_t j = 0u; j < S; j++) row += (double)Pi[j] * (double)v[j];
        sum += (double)pi[i] * (double)u[i] * row;
    }
    return sum;
}

typedef struct nni_pass1_job {
    const bm_phylo_postorder_op *ops;
    const phylo_tree_topo *topo;
    const uint8_t *tip_states;
    const float *site_weights;
    const float *pi;
    const float *rate_weights;
    const float *P_all;     // [(E + has_root_inner) * C * SS]
    const float *dP_all;    // [E * C * SS]
    const float *d2P_all;   // [E * C * SS]
    uint32_t n_branches;
    uint32_t n_sites;
    uint32_t n_rates;
    uint32_t n_states;
    uint32_t s0;
    uint32_t s1;
    uint32_t parts;
    double *grad_parts;     // [parts * n_branches]
    double *hess_parts;     // [parts * n_branches]
    double *nni_parts;      // [parts * 2 * n_inner]
    double base_parts[BM_SME_MAX_THREADS];
    _Atomic uint32_t flags;
} nni_pass1_job;

static void nni_pass1_worker(void *vctx, uint32_t tid)
{
    nni_pass1_job *j = (nni_pass1_job *)vctx;
    const phylo_tree_topo *t = j->topo;
    const uint32_t span = j->s1 - j->s0;
    const uint32_t lo = j->s0 + (uint32_t)(((uint64_t)span * tid) / j->parts);
    const uint32_t hi =
        j->s0 + (uint32_t)(((uint64_t)span * (tid + 1u)) / j->parts);
    const uint32_t S = j->n_states;
    const uint32_t SS = S * S;
    const uint32_t C = j->n_rates;
    const uint32_t n_nodes = t->n_nodes;
    const uint32_t n_int = t->n_int;
    const uint32_t n_taxa = t->n_taxa;
    const uint32_t n_inner = t->n_inner;
    const uint32_t E = j->n_branches;

    double *g_acc = j->grad_parts + (size_t)tid * E;
    double *h_acc = j->hess_parts + (size_t)tid * E;
    double *n_acc = j->nni_parts + (size_t)tid * (2u * n_inner);
    memset(g_acc, 0, (size_t)E * sizeof(double));
    memset(h_acc, 0, (size_t)E * sizeof(double));
    memset(n_acc, 0, (size_t)(2u * n_inner) * sizeof(double));

    const size_t clv_cnt = (size_t)n_nodes * C;
    float *down_clv = (float *)malloc(clv_cnt * S * sizeof(float));
    float *prop_down = (float *)malloc(clv_cnt * S * sizeof(float));
    float *up_clv = (float *)malloc(clv_cnt * S * sizeof(float));
    float *prop_up = (float *)malloc(clv_cnt * S * sizeof(float));
    int *down_exp = (int *)malloc(clv_cnt * sizeof(int));
    int *up_exp = (int *)malloc(clv_cnt * sizeof(int));
    int *prop_up_exp = (int *)malloc(clv_cnt * sizeof(int));
    if (down_clv == NULL || prop_down == NULL || up_clv == NULL ||
        prop_up == NULL || down_exp == NULL || up_exp == NULL ||
        prop_up_exp == NULL) {
        free(down_clv); free(prop_down); free(up_clv); free(prop_up);
        free(down_exp); free(up_exp); free(prop_up_exp);
        atomic_fetch_or_explicit(&j->flags, PHYLO_ST_MEMORY,
                                 memory_order_relaxed);
        return;
    }

    double base_ll = 0.0;
    uint32_t lf = 0u;
    float tip_ind[BM_PHYLO_MAX_STATES];
    float ab[BM_PHYLO_MAX_STATES], cd[BM_PHYLO_MAX_STATES];

    for (uint32_t s = lo; s < hi; s++) {
        const double sw =
            j->site_weights != NULL ? (double)j->site_weights[s] : 1.0;

        // 1. Postorder up-pass across all rate categories
        for (uint32_t c = 0u; c < C; c++) {
            for (uint32_t tip = 0u; tip < n_taxa; tip++) {
                uint8_t st = j->tip_states[(size_t)tip * j->n_sites + s];
                uint32_t eu = t->edge_up[tip];
                const float *P = j->P_all + ((size_t)eu * C + c) * SS;
                float *pd = prop_down + ((size_t)tip * C + c) * S;
                tip_prop_vec_f32(S, P, st, pd, &lf);
                down_exp[(size_t)tip * C + c] = 0;
            }
            for (uint32_t k = 0u; k < n_int; k++) {
                const bm_phylo_postorder_op *op = &j->ops[k];
                uint32_t u = op->parent, l = op->left, r = op->right;
                const float *pL = prop_down + ((size_t)l * C + c) * S;
                const float *pR = prop_down + ((size_t)r * C + c) * S;
                float *du = down_clv + ((size_t)u * C + c) * S;
                int eL = down_exp[(size_t)l * C + c];
                int eR = down_exp[(size_t)r * C + c];
                int eu_exp = (eL <= INT_MIN / 8 || eR <= INT_MIN / 8)
                                 ? (INT_MIN / 4)
                                 : (eL + eR);
                for (uint32_t i = 0u; i < S; i++) du[i] = pL[i] * pR[i];
                rescale_vec_f32(S, du, &eu_exp, &lf);
                down_exp[(size_t)u * C + c] = eu_exp;
                if (u != t->root) {
                    uint32_t eu = t->edge_up[u];
                    const float *P = j->P_all + ((size_t)eu * C + c) * SS;
                    float *pd = prop_down + ((size_t)u * C + c) * S;
                    mul_mat_vec_f32(S, P, du, pd);
                }
            }
        }

        // Root site log-likelihood
        double r_cat[BM_PHYLO_MAX_RATES];
        int r_exp[BM_PHYLO_MAX_RATES];
        int r_maxe = INT_MIN;
        for (uint32_t c = 0u; c < C; c++) {
            const float *dr = down_clv + ((size_t)t->root * C + c) * S;
            int re = down_exp[(size_t)t->root * C + c];
            double dot = 0.0;
            for (uint32_t i = 0u; i < S; i++) {
                dot += (double)j->pi[i] * (double)dr[i];
            }
            double wc = j->rate_weights != NULL ? (double)j->rate_weights[c]
                                                : (1.0 / (double)C);
            if (re > INT_MIN / 8 && dot > 0.0 && isfinite(dot)) {
                r_cat[c] = wc * dot;
                r_exp[c] = re;
                if (re > r_maxe) r_maxe = re;
            } else {
                r_cat[c] = 0.0;
                r_exp[c] = INT_MIN / 4;
            }
        }
        double site_ll0 = -INFINITY;
        if (r_maxe > INT_MIN / 8) {
            double mix = 0.0;
            for (uint32_t c = 0u; c < C; c++) {
                if (r_cat[c] > 0.0 && r_exp[c] - r_maxe > -1000) {
                    mix += ldexp(r_cat[c], r_exp[c] - r_maxe);
                }
            }
            if (mix > 0.0) {
                site_ll0 = (double)r_maxe * PHYLO_LN2 + log(mix);
                base_ll += sw * site_ll0;
            }
        }

        // 2. Preorder down-pass across all rate categories
        for (uint32_t c = 0u; c < C; c++) {
            uint32_t rL = t->left[t->root], rR = t->right[t->root];
            memcpy(up_clv + ((size_t)rL * C + c) * S,
                   prop_down + ((size_t)rR * C + c) * S, S * sizeof(float));
            up_exp[(size_t)rL * C + c] = down_exp[(size_t)rR * C + c];
            memcpy(up_clv + ((size_t)rR * C + c) * S,
                   prop_down + ((size_t)rL * C + c) * S, S * sizeof(float));
            up_exp[(size_t)rR * C + c] = down_exp[(size_t)rL * C + c];

            for (int k = (int)n_int - 2; k >= 0; k--) {
                uint32_t u = j->ops[k].parent;
                uint32_t eu = t->edge_up[u];
                const float *P = j->P_all + ((size_t)eu * C + c) * SS;
                const float *uc = up_clv + ((size_t)u * C + c) * S;
                float *pu = prop_up + ((size_t)u * C + c) * S;
                mul_mat_vec_f32(S, P, uc, pu);
                int pu_e = up_exp[(size_t)u * C + c];
                rescale_vec_f32(S, pu, &pu_e, &lf);
                prop_up_exp[(size_t)u * C + c] = pu_e;

                uint32_t cl = t->left[u], cr = t->right[u];
                const float *pR = prop_down + ((size_t)cr * C + c) * S;
                const float *pL = prop_down + ((size_t)cl * C + c) * S;
                int eR = down_exp[(size_t)cr * C + c];
                int eL = down_exp[(size_t)cl * C + c];
                float *ul = up_clv + ((size_t)cl * C + c) * S;
                float *ur = up_clv + ((size_t)cr * C + c) * S;
                int ul_e = (pu_e <= INT_MIN / 8 || eR <= INT_MIN / 8)
                               ? (INT_MIN / 4)
                               : (pu_e + eR);
                int ur_e = (pu_e <= INT_MIN / 8 || eL <= INT_MIN / 8)
                               ? (INT_MIN / 4)
                               : (pu_e + eL);
                for (uint32_t i = 0u; i < S; i++) {
                    ul[i] = pu[i] * pR[i];
                    ur[i] = pu[i] * pL[i];
                }
                rescale_vec_f32(S, ul, &ul_e, &lf);
                rescale_vec_f32(S, ur, &ur_e, &lf);
                up_exp[(size_t)cl * C + c] = ul_e;
                up_exp[(size_t)cr * C + c] = ur_e;
            }
        }

        // 3. Exact analytical derivatives (dL/dt_e, d^2L/dt_e^2) on every branch
        for (uint32_t v = 0u; v < n_nodes; v++) {
            if (v == t->root) continue;
            uint32_t ev = t->edge_up[v];
            if (v < n_taxa) {
                uint8_t st = j->tip_states[(size_t)v * j->n_sites + s];
                if (S == 4u) {
                    if (st == 0u || st > 15u) st = 15u;
                    for (uint32_t i = 0u; i < 4u; i++) {
                        tip_ind[i] = ((st & (1u << i)) != 0u) ? 1.0f : 0.0f;
                    }
                } else {
                    for (uint32_t i = 0u; i < 20u; i++) {
                        tip_ind[i] = (st < 20u) ? ((i == st) ? 1.0f : 0.0f)
                                                : 1.0f;
                    }
                }
            }
            double f0[BM_PHYLO_MAX_RATES], f1[BM_PHYLO_MAX_RATES],
                f2[BM_PHYLO_MAX_RATES];
            int ex[BM_PHYLO_MAX_RATES];
            int max_e = INT_MIN;
            for (uint32_t c = 0u; c < C; c++) {
                int ue = up_exp[(size_t)v * C + c];
                int de = v < n_taxa ? 0 : down_exp[(size_t)v * C + c];
                if (ue <= INT_MIN / 8 || de <= INT_MIN / 8) {
                    f0[c] = f1[c] = f2[c] = 0.0;
                    ex[c] = INT_MIN / 4;
                    continue;
                }
                const float *uc = up_clv + ((size_t)v * C + c) * S;
                const float *dc =
                    v < n_taxa ? tip_ind : (down_clv + ((size_t)v * C + c) * S);
                const float *P = j->P_all + ((size_t)ev * C + c) * SS;
                const float *dP = j->dP_all + ((size_t)ev * C + c) * SS;
                const float *d2P = j->d2P_all + ((size_t)ev * C + c) * SS;
                double wc = j->rate_weights != NULL ? (double)j->rate_weights[c]
                                                    : (1.0 / (double)C);
                f0[c] = wc * bilinear_pi_f32(S, j->pi, uc, P, dc);
                f1[c] = wc * bilinear_pi_f32(S, j->pi, uc, dP, dc);
                f2[c] = wc * bilinear_pi_f32(S, j->pi, uc, d2P, dc);
                ex[c] = ue + de;
                if (ex[c] > max_e) max_e = ex[c];
            }
            if (max_e > INT_MIN / 8) {
                double L = 0.0, dL = 0.0, d2L = 0.0;
                for (uint32_t c = 0u; c < C; c++) {
                    if (ex[c] > INT_MIN / 8 && ex[c] - max_e > -1000) {
                        double s2 = ldexp(1.0, ex[c] - max_e);
                        L += f0[c] * s2;
                        dL += f1[c] * s2;
                        d2L += f2[c] * s2;
                    }
                }
                if (L > 0.0 && isfinite(L)) {
                    double r1 = dL / L;
                    double r2 = d2L / L - r1 * r1;
                    g_acc[ev] += sw * r1;
                    h_acc[ev] += sw * r2;
                }
            }
        }

        // 4. Score all 2*(N_taxa - 3) NNI alternative topologies
        for (uint32_t idx = 0u; idx < n_inner; idx++) {
            const bm_phylo_nni_edge *ne = &t->nni_edges[idx];
            const int is_root_edge = (ne->edge_id2 != UINT32_MAX);
            const uint32_t p_slot = is_root_edge ? E : ne->edge_id;
            double m0[BM_PHYLO_MAX_RATES], m1[BM_PHYLO_MAX_RATES],
                m2[BM_PHYLO_MAX_RATES];
            int ex[BM_PHYLO_MAX_RATES];
            int max_e = INT_MIN;
            for (uint32_t c = 0u; c < C; c++) {
                const float *pA = prop_down + ((size_t)ne->child_a * C + c) * S;
                const float *pB = prop_down + ((size_t)ne->child_b * C + c) * S;
                const float *pC = prop_down + ((size_t)ne->child_c * C + c) * S;
                const float *pD =
                    is_root_edge
                        ? (prop_down + ((size_t)ne->child_d * C + c) * S)
                        : (prop_up + ((size_t)ne->node_v * C + c) * S);
                int eA = down_exp[(size_t)ne->child_a * C + c];
                int eB = down_exp[(size_t)ne->child_b * C + c];
                int eC = down_exp[(size_t)ne->child_c * C + c];
                int eD = is_root_edge
                             ? down_exp[(size_t)ne->child_d * C + c]
                             : prop_up_exp[(size_t)ne->node_v * C + c];
                if (eA <= INT_MIN / 8 || eB <= INT_MIN / 8 ||
                    eC <= INT_MIN / 8 || eD <= INT_MIN / 8) {
                    m0[c] = m1[c] = m2[c] = 0.0;
                    ex[c] = INT_MIN / 4;
                    continue;
                }
                const float *P = j->P_all + ((size_t)p_slot * C + c) * SS;
                double wc = j->rate_weights != NULL ? (double)j->rate_weights[c]
                                                    : (1.0 / (double)C);
                // Current ((A, B), (C, D))
                for (uint32_t i = 0u; i < S; i++) {
                    ab[i] = pA[i] * pB[i];
                    cd[i] = pC[i] * pD[i];
                }
                m0[c] = wc * bilinear_pi_f32(S, j->pi, ab, P, cd);
                // Move 0: ((A, C), (B, D))
                for (uint32_t i = 0u; i < S; i++) {
                    ab[i] = pA[i] * pC[i];
                    cd[i] = pB[i] * pD[i];
                }
                m1[c] = wc * bilinear_pi_f32(S, j->pi, ab, P, cd);
                // Move 1: ((A, D), (C, B))
                for (uint32_t i = 0u; i < S; i++) {
                    ab[i] = pA[i] * pD[i];
                    cd[i] = pC[i] * pB[i];
                }
                m2[c] = wc * bilinear_pi_f32(S, j->pi, ab, P, cd);
                ex[c] = eA + eB + eC + eD;
                if (ex[c] > max_e) max_e = ex[c];
            }
            if (max_e > INT_MIN / 8) {
                double L0 = 0.0, L1 = 0.0, L2 = 0.0;
                for (uint32_t c = 0u; c < C; c++) {
                    if (ex[c] > INT_MIN / 8 && ex[c] - max_e > -1000) {
                        double s2 = ldexp(1.0, ex[c] - max_e);
                        L0 += m0[c] * s2;
                        L1 += m1[c] * s2;
                        L2 += m2[c] * s2;
                    }
                }
                if (L0 > 0.0 && L1 > 0.0) n_acc[2u * idx + 0u] += sw * log(L1 / L0);
                if (L0 > 0.0 && L2 > 0.0) n_acc[2u * idx + 1u] += sw * log(L2 / L0);
            }
        }
    }

    free(down_clv); free(prop_down); free(up_clv); free(prop_up);
    free(down_exp); free(up_exp); free(prop_up_exp);
    j->base_parts[tid] = base_ll;
    if (lf != 0u) atomic_fetch_or_explicit(&j->flags, lf, memory_order_relaxed);
}

// Evaluates candidate branch lengths (PHYLO_NR_CANDS per branch) against the
// exact directional CLVs of the tree for safeguarded monotonic Newton ascent.
typedef struct nni_cand_job {
    const bm_phylo_postorder_op *ops;
    const phylo_tree_topo *topo;
    const uint8_t *tip_states;
    const float *site_weights;
    const float *pi;
    const float *rate_weights;
    const float *P_base;      // [E * C * SS]
    const float *P_cand;      // [E * PHYLO_NR_CANDS * C * SS]
    const float *dP_cand;     // optional [E * PHYLO_NR_CANDS * C * SS]
    const float *d2P_cand;    // optional [E * PHYLO_NR_CANDS * C * SS]
    uint32_t n_branches;
    uint32_t n_sites;
    uint32_t n_rates;
    uint32_t n_states;
    uint32_t s0;
    uint32_t s1;
    uint32_t parts;
    double *ll_parts;         // [parts * E * PHYLO_NR_CANDS]
    double *g_parts;          // optional [parts * E * PHYLO_NR_CANDS]
    double *h_parts;          // optional [parts * E * PHYLO_NR_CANDS]
    _Atomic uint32_t flags;
} nni_cand_job;

static void nni_cand_worker(void *vctx, uint32_t tid)
{
    nni_cand_job *j = (nni_cand_job *)vctx;
    const phylo_tree_topo *t = j->topo;
    const uint32_t span = j->s1 - j->s0;
    const uint32_t lo = j->s0 + (uint32_t)(((uint64_t)span * tid) / j->parts);
    const uint32_t hi =
        j->s0 + (uint32_t)(((uint64_t)span * (tid + 1u)) / j->parts);
    const uint32_t S = j->n_states;
    const uint32_t SS = S * S;
    const uint32_t C = j->n_rates;
    const uint32_t n_nodes = t->n_nodes;
    const uint32_t n_int = t->n_int;
    const uint32_t n_taxa = t->n_taxa;
    const uint32_t E = j->n_branches;
    const size_t ec_cnt = (size_t)E * PHYLO_NR_CANDS;

    double *ll_acc = j->ll_parts + (size_t)tid * ec_cnt;
    memset(ll_acc, 0, ec_cnt * sizeof(double));
    double *g_acc = j->g_parts != NULL ? (j->g_parts + (size_t)tid * ec_cnt) : NULL;
    double *h_acc = j->h_parts != NULL ? (j->h_parts + (size_t)tid * ec_cnt) : NULL;
    if (g_acc != NULL) memset(g_acc, 0, ec_cnt * sizeof(double));
    if (h_acc != NULL) memset(h_acc, 0, ec_cnt * sizeof(double));

    const size_t clv_cnt = (size_t)n_nodes * C;
    float *down_clv = (float *)malloc(clv_cnt * S * sizeof(float));
    float *prop_down = (float *)malloc(clv_cnt * S * sizeof(float));
    float *up_clv = (float *)malloc(clv_cnt * S * sizeof(float));
    float *prop_up = (float *)malloc(clv_cnt * S * sizeof(float));
    int *down_exp = (int *)malloc(clv_cnt * sizeof(int));
    int *up_exp = (int *)malloc(clv_cnt * sizeof(int));
    if (down_clv == NULL || prop_down == NULL || up_clv == NULL ||
        prop_up == NULL || down_exp == NULL || up_exp == NULL) {
        free(down_clv); free(prop_down); free(up_clv); free(prop_up);
        free(down_exp); free(up_exp);
        atomic_fetch_or_explicit(&j->flags, PHYLO_ST_MEMORY,
                                 memory_order_relaxed);
        return;
    }

    uint32_t lf = 0u;
    float tip_ind[BM_PHYLO_MAX_STATES];
    for (uint32_t s = lo; s < hi; s++) {
        const double sw =
            j->site_weights != NULL ? (double)j->site_weights[s] : 1.0;
        for (uint32_t c = 0u; c < C; c++) {
            for (uint32_t tip = 0u; tip < n_taxa; tip++) {
                uint8_t st = j->tip_states[(size_t)tip * j->n_sites + s];
                uint32_t eu = t->edge_up[tip];
                const float *P = j->P_base + ((size_t)eu * C + c) * SS;
                tip_prop_vec_f32(S, P, st,
                                 prop_down + ((size_t)tip * C + c) * S, &lf);
                down_exp[(size_t)tip * C + c] = 0;
            }
            for (uint32_t k = 0u; k < n_int; k++) {
                const bm_phylo_postorder_op *op = &j->ops[k];
                uint32_t u = op->parent, l = op->left, r = op->right;
                const float *pL = prop_down + ((size_t)l * C + c) * S;
                const float *pR = prop_down + ((size_t)r * C + c) * S;
                float *du = down_clv + ((size_t)u * C + c) * S;
                int eL = down_exp[(size_t)l * C + c];
                int eR = down_exp[(size_t)r * C + c];
                int eu_exp = (eL <= INT_MIN / 8 || eR <= INT_MIN / 8)
                                 ? (INT_MIN / 4)
                                 : (eL + eR);
                for (uint32_t i = 0u; i < S; i++) du[i] = pL[i] * pR[i];
                rescale_vec_f32(S, du, &eu_exp, &lf);
                down_exp[(size_t)u * C + c] = eu_exp;
                if (u != t->root) {
                    uint32_t eu = t->edge_up[u];
                    const float *P = j->P_base + ((size_t)eu * C + c) * SS;
                    mul_mat_vec_f32(S, P, du,
                                    prop_down + ((size_t)u * C + c) * S);
                }
            }
            uint32_t rL = t->left[t->root], rR = t->right[t->root];
            memcpy(up_clv + ((size_t)rL * C + c) * S,
                   prop_down + ((size_t)rR * C + c) * S, S * sizeof(float));
            up_exp[(size_t)rL * C + c] = down_exp[(size_t)rR * C + c];
            memcpy(up_clv + ((size_t)rR * C + c) * S,
                   prop_down + ((size_t)rL * C + c) * S, S * sizeof(float));
            up_exp[(size_t)rR * C + c] = down_exp[(size_t)rL * C + c];
            for (int k = (int)n_int - 2; k >= 0; k--) {
                uint32_t u = j->ops[k].parent;
                uint32_t eu = t->edge_up[u];
                const float *P = j->P_base + ((size_t)eu * C + c) * SS;
                const float *uc = up_clv + ((size_t)u * C + c) * S;
                float *pu = prop_up + ((size_t)u * C + c) * S;
                mul_mat_vec_f32(S, P, uc, pu);
                int pu_e = up_exp[(size_t)u * C + c];
                rescale_vec_f32(S, pu, &pu_e, &lf);
                uint32_t cl = t->left[u], cr = t->right[u];
                const float *pR = prop_down + ((size_t)cr * C + c) * S;
                const float *pL = prop_down + ((size_t)cl * C + c) * S;
                int eR = down_exp[(size_t)cr * C + c];
                int eL = down_exp[(size_t)cl * C + c];
                float *ul = up_clv + ((size_t)cl * C + c) * S;
                float *ur = up_clv + ((size_t)cr * C + c) * S;
                int ul_e = (pu_e <= INT_MIN / 8 || eR <= INT_MIN / 8)
                               ? (INT_MIN / 4)
                               : (pu_e + eR);
                int ur_e = (pu_e <= INT_MIN / 8 || eL <= INT_MIN / 8)
                               ? (INT_MIN / 4)
                               : (pu_e + eL);
                for (uint32_t i = 0u; i < S; i++) {
                    ul[i] = pu[i] * pR[i];
                    ur[i] = pu[i] * pL[i];
                }
                rescale_vec_f32(S, ul, &ul_e, &lf);
                rescale_vec_f32(S, ur, &ur_e, &lf);
                up_exp[(size_t)cl * C + c] = ul_e;
                up_exp[(size_t)cr * C + c] = ur_e;
            }
        }

        for (uint32_t v = 0u; v < n_nodes; v++) {
            if (v == t->root) continue;
            uint32_t ev = t->edge_up[v];
            if (v < n_taxa) {
                uint8_t st = j->tip_states[(size_t)v * j->n_sites + s];
                if (S == 4u) {
                    if (st == 0u || st > 15u) st = 15u;
                    for (uint32_t i = 0u; i < 4u; i++) {
                        tip_ind[i] = ((st & (1u << i)) != 0u) ? 1.0f : 0.0f;
                    }
                } else {
                    for (uint32_t i = 0u; i < 20u; i++) {
                        tip_ind[i] = (st < 20u) ? ((i == st) ? 1.0f : 0.0f)
                                                : 1.0f;
                    }
                }
            }
            for (uint32_t ci = 0u; ci < PHYLO_NR_CANDS; ci++) {
                double f0[BM_PHYLO_MAX_RATES], f1[BM_PHYLO_MAX_RATES],
                    f2[BM_PHYLO_MAX_RATES];
                int ex[BM_PHYLO_MAX_RATES];
                int max_e = INT_MIN;
                const size_t cbase = ((size_t)ev * PHYLO_NR_CANDS + ci) * C;
                for (uint32_t c = 0u; c < C; c++) {
                    int ue = up_exp[(size_t)v * C + c];
                    int de = v < n_taxa ? 0 : down_exp[(size_t)v * C + c];
                    if (ue <= INT_MIN / 8 || de <= INT_MIN / 8) {
                        f0[c] = f1[c] = f2[c] = 0.0;
                        ex[c] = INT_MIN / 4;
                        continue;
                    }
                    const float *uc = up_clv + ((size_t)v * C + c) * S;
                    const float *dc = v < n_taxa
                                          ? tip_ind
                                          : (down_clv + ((size_t)v * C + c) * S);
                    const float *P = j->P_cand + (cbase + c) * SS;
                    double wc = j->rate_weights != NULL
                                    ? (double)j->rate_weights[c]
                                    : (1.0 / (double)C);
                    f0[c] = wc * bilinear_pi_f32(S, j->pi, uc, P, dc);
                    if (g_acc != NULL) {
                        const float *dP = j->dP_cand + (cbase + c) * SS;
                        const float *d2P = j->d2P_cand + (cbase + c) * SS;
                        f1[c] = wc * bilinear_pi_f32(S, j->pi, uc, dP, dc);
                        f2[c] = wc * bilinear_pi_f32(S, j->pi, uc, d2P, dc);
                    }
                    ex[c] = ue + de;
                    if (ex[c] > max_e) max_e = ex[c];
                }
                if (max_e > INT_MIN / 8) {
                    double L = 0.0, dL = 0.0, d2L = 0.0;
                    for (uint32_t c = 0u; c < C; c++) {
                        if (ex[c] > INT_MIN / 8 && ex[c] - max_e > -1000) {
                            double s2 = ldexp(1.0, ex[c] - max_e);
                            L += f0[c] * s2;
                            if (g_acc != NULL) {
                                dL += f1[c] * s2;
                                d2L += f2[c] * s2;
                            }
                        }
                    }
                    if (L > 0.0 && isfinite(L)) {
                        size_t slot = (size_t)ev * PHYLO_NR_CANDS + ci;
                        ll_acc[slot] += sw * ((double)max_e * PHYLO_LN2 + log(L));
                        if (g_acc != NULL) {
                            double r1 = dL / L;
                            g_acc[slot] += sw * r1;
                            h_acc[slot] += sw * (d2L / L - r1 * r1);
                        }
                    }
                }
            }
        }
    }

    free(down_clv); free(prop_down); free(up_clv); free(prop_up);
    free(down_exp); free(up_exp);
    if (lf != 0u) atomic_fetch_or_explicit(&j->flags, lf, memory_order_relaxed);
}

static bm_status nni_validate_inputs(const float *site_weights,
                                     const float *q_mat, const float *pi,
                                     const float *branch_lens,
                                     const float *rate_cats,
                                     const float *rate_weights,
                                     const bm_phylo_nni_params *p,
                                     phylo_q_decomp *qd_out)
{
    uint32_t flags = 0u;
    for (uint32_t b = 0u; b < p->n_branches; b++) {
        if (!isfinite(branch_lens[b])) flags |= PHYLO_ST_NONFINITE;
        else if (branch_lens[b] < 0.0f) flags |= PHYLO_ST_RANGE;
    }
    if (rate_cats != NULL) {
        for (uint32_t c = 0u; c < p->n_rates; c++) {
            if (!isfinite(rate_cats[c])) flags |= PHYLO_ST_NONFINITE;
            else if (rate_cats[c] < 0.0f) flags |= PHYLO_ST_RANGE;
        }
    } else if (p->n_rates > 1u) {
        return BM_ERR_ARG;
    }
    if (rate_weights != NULL) {
        double rw_sum = 0.0;
        for (uint32_t c = 0u; c < p->n_rates; c++) {
            if (!isfinite(rate_weights[c])) flags |= PHYLO_ST_NONFINITE;
            else if (rate_weights[c] <= 0.0f) flags |= PHYLO_ST_RANGE;
            else rw_sum += (double)rate_weights[c];
        }
        if ((flags & PHYLO_ST_NONFINITE) == 0u && fabs(rw_sum - 1.0) > 1e-3) {
            flags |= PHYLO_ST_RANGE;
        }
    }
    if (site_weights != NULL) {
        for (uint32_t s = 0u; s < p->n_sites; s++) {
            if (!isfinite(site_weights[s])) flags |= PHYLO_ST_NONFINITE;
            else if (site_weights[s] < 0.0f) flags |= PHYLO_ST_RANGE;
        }
    }
    bm_status qst = phylo_validate_and_decomp_q(q_mat, pi, p->n_states, qd_out);
    if (qst == BM_ERR_NONFINITE) flags |= PHYLO_ST_NONFINITE;
    else if (qst == BM_ERR_RANGE) flags |= PHYLO_ST_RANGE;
    else if (qst != BM_OK) return qst;
    return flags_to_status(flags);
}

PHYLO_HIDDEN bm_status bm_phylo_cpu_nni_pass1_range(
    const bm_phylo_postorder_op *ops, const uint8_t *tip_states,
    const float *site_weights, const float *q_mat, const float *pi,
    const float *branch_lens, const float *rate_cats, const float *rate_weights,
    const bm_phylo_nni_params *params, uint32_t s0, uint32_t s1,
    double *grad_sum_out, double *hess_sum_out, double *nni_sum_out,
    double *base_logl_out, bm_phylo_nni_edge *nni_edges_out)
{
    phylo_q_decomp qd;
    bm_status st = nni_validate_inputs(site_weights, q_mat, pi, branch_lens,
                                       rate_cats, rate_weights, params, &qd);
    if (st != BM_OK) return st;

    phylo_tree_topo topo;
    st = phylo_topo_build(ops, params->n_taxa, params->n_branches, &topo);
    if (st != BM_OK) return st;
    if (nni_edges_out != NULL) {
        memcpy(nni_edges_out, topo.nni_edges,
               (size_t)topo.n_inner * sizeof(bm_phylo_nni_edge));
    }

    const uint32_t E = params->n_branches;
    const uint32_t C = params->n_rates;
    const uint32_t S = params->n_states;
    const uint32_t SS = S * S;
    const uint32_t p_slots = E + (topo.has_root_inner ? 1u : 0u);

    float *P_all = (float *)malloc((size_t)p_slots * C * SS * sizeof(float));
    float *dP_all = (float *)malloc((size_t)E * C * SS * sizeof(float));
    float *d2P_all = (float *)malloc((size_t)E * C * SS * sizeof(float));
    if (P_all == NULL || dP_all == NULL || d2P_all == NULL) {
        free(P_all); free(dP_all); free(d2P_all);
        phylo_topo_free(&topo);
        return BM_ERR_MEMORY;
    }
    for (uint32_t b = 0u; b < E; b++) {
        for (uint32_t c = 0u; c < C; c++) {
            double rc = rate_cats != NULL ? (double)rate_cats[c] : 1.0;
            size_t off = ((size_t)b * C + c) * SS;
            eval_trans_one(&qd, (double)branch_lens[b], rc, P_all + off,
                           dP_all + off, d2P_all + off);
        }
    }
    if (topo.has_root_inner) {
        double t_root = (double)branch_lens[topo.root_edge_l] +
                        (double)branch_lens[topo.root_edge_r];
        for (uint32_t c = 0u; c < C; c++) {
            double rc = rate_cats != NULL ? (double)rate_cats[c] : 1.0;
            size_t off = ((size_t)E * C + c) * SS;
            eval_trans_one(&qd, t_root, rc, P_all + off, NULL, NULL);
        }
    }

    memset(grad_sum_out, 0, (size_t)E * sizeof(double));
    memset(hess_sum_out, 0, (size_t)E * sizeof(double));
    memset(nni_sum_out, 0, (size_t)(2u * topo.n_inner) * sizeof(double));
    *base_logl_out = 0.0;
    if (s1 <= s0) {
        free(P_all); free(dP_all); free(d2P_all);
        phylo_topo_free(&topo);
        return BM_OK;
    }

    uint32_t span = s1 - s0;
    uint32_t parts = resolve_threads(params->threads, span, 16u);
    double *g_parts = (double *)malloc((size_t)parts * E * sizeof(double));
    double *h_parts = (double *)malloc((size_t)parts * E * sizeof(double));
    double *n_parts =
        (double *)malloc((size_t)parts * 2u * topo.n_inner * sizeof(double));
    if (g_parts == NULL || h_parts == NULL || n_parts == NULL) {
        free(g_parts); free(h_parts); free(n_parts);
        free(P_all); free(dP_all); free(d2P_all);
        phylo_topo_free(&topo);
        return BM_ERR_MEMORY;
    }

    nni_pass1_job job;
    memset(&job, 0, sizeof job);
    job.ops = ops;
    job.topo = &topo;
    job.tip_states = tip_states;
    job.site_weights = site_weights;
    job.pi = pi;
    job.rate_weights = rate_weights;
    job.P_all = P_all;
    job.dP_all = dP_all;
    job.d2P_all = d2P_all;
    job.n_branches = E;
    job.n_sites = params->n_sites;
    job.n_rates = C;
    job.n_states = S;
    job.s0 = s0;
    job.s1 = s1;
    job.parts = parts;
    job.grad_parts = g_parts;
    job.hess_parts = h_parts;
    job.nni_parts = n_parts;
    atomic_init(&job.flags, 0u);

    if (parts == 1u) nni_pass1_worker(&job, 0u);
    else bm_sme_pool_run(nni_pass1_worker, &job, parts);

    uint32_t jf = atomic_load_explicit(&job.flags, memory_order_relaxed);
    if (jf == 0u) {
        double base = 0.0;
        for (uint32_t t_i = 0u; t_i < parts; t_i++) {
            base += job.base_parts[t_i];
            const double *gp = g_parts + (size_t)t_i * E;
            const double *hp = h_parts + (size_t)t_i * E;
            const double *np = n_parts + (size_t)t_i * 2u * topo.n_inner;
            for (uint32_t b = 0u; b < E; b++) {
                grad_sum_out[b] += gp[b];
                hess_sum_out[b] += hp[b];
            }
            for (uint32_t m = 0u; m < 2u * topo.n_inner; m++) {
                nni_sum_out[m] += np[m];
            }
        }
        *base_logl_out = base;
    }

    free(g_parts); free(h_parts); free(n_parts);
    free(P_all); free(dP_all); free(d2P_all);
    phylo_topo_free(&topo);
    return flags_to_status(jf);
}

PHYLO_HIDDEN void bm_phylo_nr_build_cands(const float *cur_t,
                                          const double *grad,
                                          const double *hess, uint32_t E,
                                          float tmin, float tmax,
                                          float *cands_out)
{
    static const double alphas[PHYLO_NR_CANDS] = {
        1.0, 0.5, 0.25, 0.0625, 0.01, 0.001
    };
    for (uint32_t b = 0u; b < E; b++) {
        double t = (double)cur_t[b];
        double g = grad[b], h = hess[b];
        double raw = 0.0;
        if (isfinite(g) && isfinite(h) && fabs(g) > 1e-12) {
            if (h < -1e-6) {
                raw = -g / h;
                double cap = fmax(2.0 * t, 0.5);
                if (raw > cap) raw = cap;
                if (raw < -cap) raw = -cap;
            } else {
                double step_sz = fmax(0.25 * t, 1e-3);
                raw = g > 0.0 ? step_sz : -step_sz;
            }
        }
        double target = t + raw;
        if (target < (double)tmin) target = (double)tmin;
        if (target > (double)tmax) target = (double)tmax;
        double d = target - t;
        for (uint32_t ci = 0u; ci < PHYLO_NR_CANDS; ci++) {
            double tc = t + alphas[ci] * d;
            if (tc < (double)tmin) tc = (double)tmin;
            if (tc > (double)tmax) tc = (double)tmax;
            cands_out[(size_t)b * PHYLO_NR_CANDS + ci] = (float)tc;
        }
    }
}

PHYLO_HIDDEN bm_status bm_phylo_cpu_nni_eval_cands_range(
    const bm_phylo_postorder_op *ops, const uint8_t *tip_states,
    const float *site_weights, const float *q_mat, const float *pi,
    const float *base_branch_lens, const float *cand_lens,
    const float *rate_cats, const float *rate_weights,
    const bm_phylo_nni_params *params, uint32_t s0, uint32_t s1,
    int want_derivs, double *ll_sum_out, double *g_sum_out, double *h_sum_out)
{
    phylo_q_decomp qd;
    bm_status st = phylo_validate_and_decomp_q(q_mat, pi, params->n_states, &qd);
    if (st != BM_OK) return st;
    phylo_tree_topo topo;
    st = phylo_topo_build(ops, params->n_taxa, params->n_branches, &topo);
    if (st != BM_OK) return st;

    const uint32_t E = params->n_branches;
    const uint32_t C = params->n_rates;
    const uint32_t S = params->n_states;
    const uint32_t SS = S * S;
    const size_t ec_cnt = (size_t)E * PHYLO_NR_CANDS;

    float *P_base = (float *)malloc((size_t)E * C * SS * sizeof(float));
    float *P_cand = (float *)malloc(ec_cnt * C * SS * sizeof(float));
    float *dP_cand =
        want_derivs ? (float *)malloc(ec_cnt * C * SS * sizeof(float)) : NULL;
    float *d2P_cand =
        want_derivs ? (float *)malloc(ec_cnt * C * SS * sizeof(float)) : NULL;
    if (P_base == NULL || P_cand == NULL ||
        (want_derivs && (dP_cand == NULL || d2P_cand == NULL))) {
        free(P_base); free(P_cand); free(dP_cand); free(d2P_cand);
        phylo_topo_free(&topo);
        return BM_ERR_MEMORY;
    }
    for (uint32_t b = 0u; b < E; b++) {
        for (uint32_t c = 0u; c < C; c++) {
            double rc = rate_cats != NULL ? (double)rate_cats[c] : 1.0;
            eval_trans_one(&qd, (double)base_branch_lens[b], rc,
                           P_base + ((size_t)b * C + c) * SS, NULL, NULL);
            for (uint32_t ci = 0u; ci < PHYLO_NR_CANDS; ci++) {
                size_t idx = ((size_t)b * PHYLO_NR_CANDS + ci) * C + c;
                eval_trans_one(&qd,
                               (double)cand_lens[(size_t)b * PHYLO_NR_CANDS + ci],
                               rc, P_cand + idx * SS,
                               want_derivs ? (dP_cand + idx * SS) : NULL,
                               want_derivs ? (d2P_cand + idx * SS) : NULL);
            }
        }
    }

    memset(ll_sum_out, 0, ec_cnt * sizeof(double));
    if (want_derivs) {
        memset(g_sum_out, 0, ec_cnt * sizeof(double));
        memset(h_sum_out, 0, ec_cnt * sizeof(double));
    }
    if (s1 <= s0) {
        free(P_base); free(P_cand); free(dP_cand); free(d2P_cand);
        phylo_topo_free(&topo);
        return BM_OK;
    }

    uint32_t parts = resolve_threads(params->threads, s1 - s0, 16u);
    double *ll_p = (double *)malloc((size_t)parts * ec_cnt * sizeof(double));
    double *g_p = want_derivs
                      ? (double *)malloc((size_t)parts * ec_cnt * sizeof(double))
                      : NULL;
    double *h_p = want_derivs
                      ? (double *)malloc((size_t)parts * ec_cnt * sizeof(double))
                      : NULL;
    if (ll_p == NULL || (want_derivs && (g_p == NULL || h_p == NULL))) {
        free(ll_p); free(g_p); free(h_p);
        free(P_base); free(P_cand); free(dP_cand); free(d2P_cand);
        phylo_topo_free(&topo);
        return BM_ERR_MEMORY;
    }

    nni_cand_job job;
    memset(&job, 0, sizeof job);
    job.ops = ops;
    job.topo = &topo;
    job.tip_states = tip_states;
    job.site_weights = site_weights;
    job.pi = pi;
    job.rate_weights = rate_weights;
    job.P_base = P_base;
    job.P_cand = P_cand;
    job.dP_cand = dP_cand;
    job.d2P_cand = d2P_cand;
    job.n_branches = E;
    job.n_sites = params->n_sites;
    job.n_rates = C;
    job.n_states = S;
    job.s0 = s0;
    job.s1 = s1;
    job.parts = parts;
    job.ll_parts = ll_p;
    job.g_parts = g_p;
    job.h_parts = h_p;
    atomic_init(&job.flags, 0u);

    if (parts == 1u) nni_cand_worker(&job, 0u);
    else bm_sme_pool_run(nni_cand_worker, &job, parts);

    uint32_t jf = atomic_load_explicit(&job.flags, memory_order_relaxed);
    if (jf == 0u) {
        for (uint32_t t_i = 0u; t_i < parts; t_i++) {
            const double *lp = ll_p + (size_t)t_i * ec_cnt;
            for (size_t k = 0u; k < ec_cnt; k++) ll_sum_out[k] += lp[k];
            if (want_derivs) {
                const double *gp = g_p + (size_t)t_i * ec_cnt;
                const double *hp = h_p + (size_t)t_i * ec_cnt;
                for (size_t k = 0u; k < ec_cnt; k++) {
                    g_sum_out[k] += gp[k];
                    h_sum_out[k] += hp[k];
                }
            }
        }
    }

    free(ll_p); free(g_p); free(h_p);
    free(P_base); free(P_cand); free(dP_cand); free(d2P_cand);
    phylo_topo_free(&topo);
    return flags_to_status(jf);
}

bm_status bm_cpu_phylo_nni_score_f32(
    const bm_phylo_postorder_op *ops, const uint8_t *tip_states,
    const float *site_weights, const float *q_mat, const float *pi,
    const float *branch_lens, const float *rate_cats, const float *rate_weights,
    float *grad_out, float *hess_out, float *nni_delta_out,
    float *opt_branch_lens_out, bm_phylo_nni_edge *nni_edges_out,
    double *base_logl_out, const bm_phylo_nni_params *params,
    bm_phylo_info *info)
{
    bm_status st = bm_phylo_nni_params_check(params);
    if (st != BM_OK) return st;
    if (ops == NULL || tip_states == NULL || q_mat == NULL || pi == NULL ||
        branch_lens == NULL || grad_out == NULL || hess_out == NULL ||
        nni_delta_out == NULL) {
        return BM_ERR_ARG;
    }
    if (rate_cats == NULL && params->n_rates > 1u) return BM_ERR_ARG;

    const uint32_t E = params->n_branches;
    const uint32_t n_inner = params->n_taxa - 3u;
    phylo_ptr_range outs[5] = {
        {grad_out, (size_t)E * 4u},
        {hess_out, (size_t)E * 4u},
        {nni_delta_out, (size_t)(2u * n_inner) * 4u},
        {opt_branch_lens_out, opt_branch_lens_out != NULL ? (size_t)E * 4u : 0u},
        {nni_edges_out, nni_edges_out != NULL
                            ? (size_t)n_inner * sizeof(bm_phylo_nni_edge)
                            : 0u},
    };
    phylo_ptr_range ins[8] = {
        {ops, (size_t)(params->n_taxa - 1u) * sizeof(bm_phylo_postorder_op)},
        {tip_states, (size_t)params->n_taxa * params->n_sites},
        {site_weights, site_weights != NULL ? (size_t)params->n_sites * 4u : 0u},
        {q_mat, (size_t)params->n_states * params->n_states * 4u},
        {pi, (size_t)params->n_states * 4u},
        {branch_lens, (size_t)E * 4u},
        {rate_cats, rate_cats != NULL ? (size_t)params->n_rates * 4u : 0u},
        {rate_weights, rate_weights != NULL ? (size_t)params->n_rates * 4u : 0u},
    };
    if (check_cpu_overlaps(outs, 5u, ins, 8u)) return BM_ERR_ARG;

    double *g_sum = (double *)malloc((size_t)E * sizeof(double));
    double *h_sum = (double *)malloc((size_t)E * sizeof(double));
    double *n_sum = (double *)malloc((size_t)(2u * n_inner) * sizeof(double));
    if (g_sum == NULL || h_sum == NULL || n_sum == NULL) {
        free(g_sum); free(h_sum); free(n_sum);
        return BM_ERR_MEMORY;
    }

    double base_ll = 0.0;
    st = bm_phylo_cpu_nni_pass1_range(ops, tip_states, site_weights, q_mat, pi,
                                      branch_lens, rate_cats, rate_weights,
                                      params, 0u, params->n_sites, g_sum, h_sum,
                                      n_sum, &base_ll, nni_edges_out);
    if (st != BM_OK) {
        free(g_sum); free(h_sum); free(n_sum);
        return st;
    }

    phylo_ssq_d ssq = {0.0, 0.0, 0.0};
    for (uint32_t b = 0u; b < E; b++) {
        grad_out[b] = (float)g_sum[b];
        hess_out[b] = (float)h_sum[b];
    }
    for (uint32_t m = 0u; m < 2u * n_inner; m++) {
        nni_delta_out[m] = (float)n_sum[m];
        ssq_add_d(&ssq, (double)nni_delta_out[m]);
    }

    if (opt_branch_lens_out != NULL) {
        const float tmin =
            params->min_branch_len > 0.0f ? params->min_branch_len : 1e-6f;
        const float tmax =
            params->max_branch_len > 0.0f ? params->max_branch_len : 10.0f;
        for (uint32_t b = 0u; b < E; b++) opt_branch_lens_out[b] = branch_lens[b];

        if (params->n_nr_iters == 0u) {
            float *cands =
                (float *)malloc((size_t)E * PHYLO_NR_CANDS * sizeof(float));
            if (cands == NULL) {
                free(g_sum); free(h_sum); free(n_sum);
                return BM_ERR_MEMORY;
            }
            bm_phylo_nr_build_cands(opt_branch_lens_out, g_sum, h_sum, E, tmin,
                                    tmax, cands);
            for (uint32_t b = 0u; b < E; b++) {
                opt_branch_lens_out[b] = cands[(size_t)b * PHYLO_NR_CANDS];
            }
            free(cands);
        } else {
            const size_t ec_cnt = (size_t)E * PHYLO_NR_CANDS;
            float *cands = (float *)malloc(ec_cnt * sizeof(float));
            double *cur_ll = (double *)malloc((size_t)E * sizeof(double));
            double *cur_g = (double *)malloc((size_t)E * sizeof(double));
            double *cur_h = (double *)malloc((size_t)E * sizeof(double));
            double *cand_ll = (double *)malloc(ec_cnt * sizeof(double));
            double *cand_g = (double *)malloc(ec_cnt * sizeof(double));
            double *cand_h = (double *)malloc(ec_cnt * sizeof(double));
            if (cands == NULL || cur_ll == NULL || cur_g == NULL ||
                cur_h == NULL || cand_ll == NULL || cand_g == NULL ||
                cand_h == NULL) {
                free(cands); free(cur_ll); free(cur_g); free(cur_h);
                free(cand_ll); free(cand_g); free(cand_h);
                free(g_sum); free(h_sum); free(n_sum);
                return BM_ERR_MEMORY;
            }
            for (uint32_t b = 0u; b < E; b++) {
                cur_ll[b] = base_ll;
                cur_g[b] = g_sum[b];
                cur_h[b] = h_sum[b];
            }
            for (uint32_t it = 0u; it < params->n_nr_iters; it++) {
                bm_phylo_nr_build_cands(opt_branch_lens_out, cur_g, cur_h, E,
                                        tmin, tmax, cands);
                int need_d = (it + 1u < params->n_nr_iters) ? 1 : 0;
                st = bm_phylo_cpu_nni_eval_cands_range(
                    ops, tip_states, site_weights, q_mat, pi, branch_lens,
                    cands, rate_cats, rate_weights, params, 0u, params->n_sites,
                    need_d, cand_ll, cand_g, cand_h);
                if (st != BM_OK) {
                    free(cands); free(cur_ll); free(cur_g); free(cur_h);
                    free(cand_ll); free(cand_g); free(cand_h);
                    free(g_sum); free(h_sum); free(n_sum);
                    return st;
                }
                for (uint32_t b = 0u; b < E; b++) {
                    double best_ll = cur_ll[b];
                    int best_ci = -1;
                    for (uint32_t ci = 0u; ci < PHYLO_NR_CANDS; ci++) {
                        double l = cand_ll[(size_t)b * PHYLO_NR_CANDS + ci];
                        if (isfinite(l) && l > best_ll) {
                            best_ll = l;
                            best_ci = (int)ci;
                        }
                    }
                    if (best_ci >= 0) {
                        size_t slot =
                            (size_t)b * PHYLO_NR_CANDS + (uint32_t)best_ci;
                        opt_branch_lens_out[b] = cands[slot];
                        cur_ll[b] = best_ll;
                        if (need_d) {
                            cur_g[b] = cand_g[slot];
                            cur_h[b] = cand_h[slot];
                        }
                    } else if (need_d) {
                        cur_g[b] = 0.0;
                    }
                }
            }
            free(cands); free(cur_ll); free(cur_g); free(cur_h);
            free(cand_ll); free(cand_g); free(cand_h);
        }
    }

    if (base_logl_out != NULL) *base_logl_out = base_ll;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_sites;
        info->iters_used = params->n_nr_iters;
        info->aux_count = 2u * n_inner;
        info->total_value = base_ll;
        info->output_rms = ssq_rms_d(&ssq, 2u * n_inner);
        info->output_peak = ssq.peak;
    }
    free(g_sum); free(h_sum); free(n_sum);
    return BM_OK;
}


// ---------------------------------------------------------------------------
// Op 4: Whole-Machine Bit-Packed DNA Pairwise Evolutionary Distance Matrix
// (p-distance, JC69, K2P with NEON vcntq_u8 popcount & gap masking)
// ---------------------------------------------------------------------------

static inline float eval_dna_dist(uint32_t n_valid, uint32_t n_ts,
                                  uint32_t n_tv, bm_phylo_dist_model model,
                                  float max_dist)
{
    if (n_valid == 0u) return max_dist;
    double inv_v = 1.0 / (double)n_valid;
    double P = (double)n_ts * inv_v;
    double Q = (double)n_tv * inv_v;
    if (model == BM_PHYLO_DIST_P) {
        double d = P + Q;
        return (float)(d > (double)max_dist ? (double)max_dist : d);
    }
    if (model == BM_PHYLO_DIST_JC69) {
        double p = P + Q;
        double a = 1.0 - (4.0 / 3.0) * p;
        if (!(a > 1e-12)) return max_dist;
        double d = -0.75 * log(a);
        if (!isfinite(d) || d > (double)max_dist) return max_dist;
        return (float)(d < 0.0 ? 0.0 : d);
    }
    // BM_PHYLO_DIST_K2P
    double a = 1.0 - 2.0 * P - Q;
    double b = 1.0 - 2.0 * Q;
    if (!(a > 1e-12) || !(b > 1e-12)) return max_dist;
    double d = -0.5 * log(a) - 0.25 * log(b);
    if (!isfinite(d) || d > (double)max_dist) return max_dist;
    return (float)(d < 0.0 ? 0.0 : d);
}

// Converts BM_PHYLO_PACK_4BIT ([n_taxa, ceil(n_sites/8)]) into planar layout
// ([n_taxa, 3, ceil(n_sites/32)]) with unused tail bits strictly zeroed.
static void unpack_4bit_to_planar(const uint32_t *src4, uint32_t n_taxa,
                                  uint32_t n_sites, uint32_t *dst_planar)
{
    const uint32_t nw4 = (n_sites + 7u) / 8u;
    const uint32_t nw = (n_sites + 31u) / 32u;
    for (uint32_t t = 0u; t < n_taxa; t++) {
        const uint32_t *srow = src4 + (size_t)t * nw4;
        uint32_t *hi_p = dst_planar + (size_t)t * 3u * nw;
        uint32_t *lo_p = hi_p + nw;
        uint32_t *va_p = lo_p + nw;
        for (uint32_t w = 0u; w < nw; w++) {
            uint32_t hi = 0u, lo = 0u, va = 0u;
            uint32_t base = w * 32u;
            uint32_t lim = n_sites - base;
            if (lim > 32u) lim = 32u;
            for (uint32_t b = 0u; b < lim; b++) {
                uint32_t site = base + b;
                uint32_t nib = (srow[site >> 3] >> (4u * (site & 7u))) & 0xFu;
                uint32_t bit = 1u << b;
                if (nib == 1u) {
                    va |= bit;
                } else if (nib == 4u) {
                    lo |= bit; va |= bit;
                } else if (nib == 2u) {
                    hi |= bit; va |= bit;
                } else if (nib == 8u) {
                    hi |= bit; lo |= bit; va |= bit;
                }
            }
            hi_p[w] = hi;
            lo_p[w] = lo;
            va_p[w] = va;
        }
    }
}

// Fast NEON 128-bit vcntq_u8 popcount of (valid, transitions, transversions)
// across nw 32-bit words (tail mask applied cleanly to word nw - 1).
static inline void count_pair_neon(const uint32_t *hi_a, const uint32_t *lo_a,
                                   const uint32_t *va_a, const uint32_t *hi_b,
                                   const uint32_t *lo_b, const uint32_t *va_b,
                                   uint32_t nw, uint32_t tail_mask,
                                   uint32_t *v_out, uint32_t *ts_out,
                                   uint32_t *tv_out)
{
    uint32_t full = nw > 0u ? (nw - 1u) : 0u;
    uint32_t w = 0u;
    uint32x4_t tot_v = vdupq_n_u32(0u);
    uint32x4_t tot_ts = vdupq_n_u32(0u);
    uint32x4_t tot_tv = vdupq_n_u32(0u);

    while (w + 4u <= full) {
        uint8x16_t acc_v = vdupq_n_u8(0u);
        uint8x16_t acc_ts = vdupq_n_u8(0u);
        uint8x16_t acc_tv = vdupq_n_u8(0u);
        // Up to 30 chunks of 8 bits <= 240 < 255 without u8 overflow
        uint32_t lim = w + 120u;
        if (lim > full) lim = full;
        for (; w + 4u <= lim; w += 4u) {
            uint32x4_t va = vandq_u32(vld1q_u32(va_a + w), vld1q_u32(va_b + w));
            uint32x4_t dh = veorq_u32(vld1q_u32(hi_a + w), vld1q_u32(hi_b + w));
            uint32x4_t dl = veorq_u32(vld1q_u32(lo_a + w), vld1q_u32(lo_b + w));
            uint32x4_t tv = vandq_u32(dh, va);
            uint32x4_t ts = vandq_u32(dl, vbicq_u32(va, tv));
            acc_v = vaddq_u8(acc_v, vcntq_u8(vreinterpretq_u8_u32(va)));
            acc_tv = vaddq_u8(acc_tv, vcntq_u8(vreinterpretq_u8_u32(tv)));
            acc_ts = vaddq_u8(acc_ts, vcntq_u8(vreinterpretq_u8_u32(ts)));
        }
        tot_v = vpadalq_u16(tot_v, vpaddlq_u8(acc_v));
        tot_tv = vpadalq_u16(tot_tv, vpaddlq_u8(acc_tv));
        tot_ts = vpadalq_u16(tot_ts, vpaddlq_u8(acc_ts));
    }

    uint32_t cv = vaddvq_u32(tot_v);
    uint32_t cts = vaddvq_u32(tot_ts);
    uint32_t ctv = vaddvq_u32(tot_tv);
    for (; w < full; w++) {
        uint32_t v = va_a[w] & va_b[w];
        uint32_t tv = (hi_a[w] ^ hi_b[w]) & v;
        uint32_t ts = (lo_a[w] ^ lo_b[w]) & (v & ~tv);
        cv += (uint32_t)__builtin_popcount(v);
        ctv += (uint32_t)__builtin_popcount(tv);
        cts += (uint32_t)__builtin_popcount(ts);
    }
    if (nw > 0u) {
        uint32_t v = (va_a[full] & va_b[full]) & tail_mask;
        uint32_t tv = (hi_a[full] ^ hi_b[full]) & v;
        uint32_t ts = (lo_a[full] ^ lo_b[full]) & (v & ~tv);
        cv += (uint32_t)__builtin_popcount(v);
        ctv += (uint32_t)__builtin_popcount(tv);
        cts += (uint32_t)__builtin_popcount(ts);
    }
    *v_out = cv;
    *ts_out = cts;
    *tv_out = ctv;
}

typedef struct dist_job {
    const uint32_t *planar;
    float *dist_out;
    uint32_t n_taxa;
    uint32_t nw;
    uint32_t tail_mask;
    bm_phylo_dist_model model;
    float max_dist;
    uint32_t r0;
    uint32_t r1;
    uint32_t parts;
    _Atomic uint32_t next_row;
    phylo_ssq_d ssq[BM_SME_MAX_THREADS];
} dist_job;

// Computes upper-triangle pairs (i, j) with i in [r0, r1) and j > i, writing
// strictly inside rows [r0, r1) (mirroring D[j, i] only when j < r1 so HETERO
// rows [0, split) and [split, N) remain 100% cache-line-disjoint!).
static void dist_worker(void *vctx, uint32_t tid)
{
    dist_job *j = (dist_job *)vctx;
    const uint32_t N = j->n_taxa;
    const uint32_t nw = j->nw;
    const size_t stride = (size_t)3u * nw;
    phylo_ssq_d acc = {0.0, 0.0, 0.0};

    for (;;) {
        uint32_t i =
            atomic_fetch_add_explicit(&j->next_row, 1u, memory_order_relaxed);
        if (i >= j->r1) break;
        const uint32_t *hi_i = j->planar + (size_t)i * stride;
        const uint32_t *lo_i = hi_i + nw;
        const uint32_t *va_i = lo_i + nw;
        float *row_i = j->dist_out + (size_t)i * N;
        row_i[i] = 0.0f;
        for (uint32_t col = i + 1u; col < N; col++) {
            const uint32_t *hi_j = j->planar + (size_t)col * stride;
            const uint32_t *lo_j = hi_j + nw;
            const uint32_t *va_j = lo_j + nw;
            uint32_t cv = 0u, cts = 0u, ctv = 0u;
            count_pair_neon(hi_i, lo_i, va_i, hi_j, lo_j, va_j, nw,
                            j->tail_mask, &cv, &cts, &ctv);
            float d = eval_dna_dist(cv, cts, ctv, j->model, j->max_dist);
            row_i[col] = d;
            ssq_add_d(&acc, (double)d);
            if (col < j->r1) {
                j->dist_out[(size_t)col * N + i] = d;
                ssq_add_d(&acc, (double)d);
            }
        }
    }
    j->ssq[tid] = acc;
}

typedef struct mirror_job {
    float *D;
    uint32_t N;
    uint32_t split;
    uint32_t parts;
    int want_ssq;
    phylo_ssq_d ssq[BM_SME_MAX_THREADS];
} mirror_job;

static void mirror_worker(void *vctx, uint32_t tid)
{
    mirror_job *j = (mirror_job *)vctx;
    const uint32_t N = j->N;
    const uint32_t sp = j->split;
    const uint32_t rows = N - sp;
    const uint32_t r0 = sp + (uint32_t)(((uint64_t)rows * tid) / j->parts);
    const uint32_t r1 =
        sp + (uint32_t)(((uint64_t)rows * (tid + 1u)) / j->parts);
    phylo_ssq_d acc = {0.0, 0.0, 0.0};
    // 32x32 cache-blocked transpose copy D[sp..N-1, 0..sp-1] = D[0..sp-1, sp..N-1]^T
    for (uint32_t i0 = r0; i0 < r1; i0 += 32u) {
        uint32_t i1 = i0 + 32u < r1 ? i0 + 32u : r1;
        for (uint32_t c0 = 0u; c0 < sp; c0 += 32u) {
            uint32_t c1 = c0 + 32u < sp ? c0 + 32u : sp;
            for (uint32_t i = i0; i < i1; i++) {
                float *dst = j->D + (size_t)i * N + c0;
                if (j->want_ssq) {
                    for (uint32_t c = c0; c < c1; c++) {
                        float v = j->D[(size_t)c * N + i];
                        dst[c - c0] = v;
                        ssq_add_d(&acc, (double)v);
                    }
                } else {
                    for (uint32_t c = c0; c < c1; c++) {
                        dst[c - c0] = j->D[(size_t)c * N + i];
                    }
                }
            }
        }
    }
    if (j->want_ssq) j->ssq[tid] = acc;
}

PHYLO_HIDDEN void bm_phylo_cpu_dist_mirror(float *dist_mat, uint32_t n_taxa,
                                           uint32_t split, uint32_t threads,
                                           double *ssq_sc_out,
                                           double *ssq_ss_out)
{
    if (ssq_sc_out != NULL) *ssq_sc_out = 0.0;
    if (ssq_ss_out != NULL) *ssq_ss_out = 0.0;
    if (split == 0u || split >= n_taxa) return;
    uint32_t rows = n_taxa - split;
    uint32_t parts = resolve_threads(threads, rows, 32u);
    mirror_job job;
    memset(&job, 0, sizeof job);
    job.D = dist_mat;
    job.N = n_taxa;
    job.split = split;
    job.parts = parts;
    job.want_ssq = (ssq_sc_out != NULL && ssq_ss_out != NULL) ? 1 : 0;
    if (parts == 1u) mirror_worker(&job, 0u);
    else bm_sme_pool_run(mirror_worker, &job, parts);
    if (job.want_ssq) {
        phylo_ssq_d tot = {0.0, 0.0, 0.0};
        for (uint32_t t = 0u; t < parts; t++) ssq_merge_d(&tot, &job.ssq[t]);
        *ssq_sc_out = tot.sc;
        *ssq_ss_out = tot.ss;
    }
}

PHYLO_HIDDEN bm_status bm_phylo_cpu_dist_range(
    const uint32_t *packed_seq, float *dist_out,
    const bm_phylo_dist_params *params, uint32_t r0, uint32_t r1,
    double *ssq_sc_out, double *ssq_ss_out, double *peak_out)
{
    const uint32_t N = params->n_taxa;
    const uint32_t L = params->n_sites;
    const uint32_t nw = (L + 31u) / 32u;
    const uint32_t rem_bits = L & 31u;
    const uint32_t tail_mask =
        rem_bits == 0u ? 0xFFFFFFFFu : ((1u << rem_bits) - 1u);
    const float max_dist = params->max_dist > 0.0f ? params->max_dist : 10.0f;

    if (r1 <= r0) {
        if (ssq_sc_out != NULL) *ssq_sc_out = 0.0;
        if (ssq_ss_out != NULL) *ssq_ss_out = 0.0;
        if (peak_out != NULL) *peak_out = 0.0;
        return BM_OK;
    }

    int tmp_slot = -1;
    uint32_t *tmp_planar = NULL;
    const uint32_t *planar = packed_seq;
    if (params->pack_fmt == BM_PHYLO_PACK_4BIT) {
        size_t pbytes = (size_t)N * 3u * nw * sizeof(uint32_t);
        tmp_planar = (uint32_t *)phylo_scratch_alloc(pbytes, &tmp_slot);
        if (tmp_planar == NULL) return BM_ERR_MEMORY;
        unpack_4bit_to_planar(packed_seq, N, L, tmp_planar);
        planar = tmp_planar;
    }

    uint32_t parts = resolve_threads(params->threads, r1 - r0, 4u);
    dist_job job;
    memset(&job, 0, sizeof job);
    job.planar = planar;
    job.dist_out = dist_out;
    job.n_taxa = N;
    job.nw = nw;
    job.tail_mask = tail_mask;
    job.model = params->model;
    job.max_dist = max_dist;
    job.r0 = r0;
    job.r1 = r1;
    job.parts = parts;
    atomic_init(&job.next_row, r0);

    if (parts == 1u) dist_worker(&job, 0u);
    else bm_sme_pool_run(dist_worker, &job, parts);

    phylo_scratch_free(tmp_planar, tmp_slot);
    phylo_ssq_d tot = {0.0, 0.0, 0.0};
    for (uint32_t t = 0u; t < parts; t++) ssq_merge_d(&tot, &job.ssq[t]);
    if (ssq_sc_out != NULL) *ssq_sc_out = tot.sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = tot.ss;
    if (peak_out != NULL) *peak_out = tot.peak;
    return BM_OK;
}

bm_status bm_cpu_phylo_dist_matrix_f32(const uint32_t *packed_seq,
                                       float *dist_out,
                                       const bm_phylo_dist_params *params,
                                       bm_phylo_info *info)
{
    bm_status st = bm_phylo_dist_params_check(params);
    if (st != BM_OK) return st;
    if (packed_seq == NULL || dist_out == NULL) return BM_ERR_ARG;

    const size_t in_bytes =
        params->pack_fmt == BM_PHYLO_PACK_PLANAR
            ? ((size_t)params->n_taxa * 3u * ((params->n_sites + 31u) / 32u) *
               4u)
            : ((size_t)params->n_taxa * ((params->n_sites + 7u) / 8u) * 4u);
    const size_t out_bytes = (size_t)params->n_taxa * params->n_taxa * 4u;
    phylo_ptr_range outs[1] = {{dist_out, out_bytes}};
    phylo_ptr_range ins[1] = {{packed_seq, in_bytes}};
    if (check_cpu_overlaps(outs, 1u, ins, 1u)) return BM_ERR_ARG;

    double sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_phylo_cpu_dist_range(packed_seq, dist_out, params, 0u,
                                 params->n_taxa, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_taxa;
        phylo_ssq_d tot = {sc, ss, pk};
        info->output_rms =
            ssq_rms_d(&tot, (uint64_t)params->n_taxa * params->n_taxa);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Op 5: Exact Saitou-Nei Neighbor-Joining (NJ) & UPGMA Tree Reconstruction
// ---------------------------------------------------------------------------

typedef struct nj_cand {
    float val;
    uint32_t i;
    uint32_t j;
    uint32_t ca;
    uint32_t cb;
} nj_cand;

static inline int nj_cand_better(const nj_cand *a, const nj_cand *b)
{
    if (a->val < b->val) return 1;
    if (a->val > b->val) return 0;
    if (a->ca < b->ca) return 1;
    if (a->ca > b->ca) return 0;
    return a->cb < b->cb;
}

typedef struct nj_argmin_job {
    const float *D;
    const float *r;
    const uint32_t *cid;
    uint32_t n;
    uint32_t stride;
    float fn2;
    int is_upgma;
    uint32_t parts;
    nj_cand best[BM_SME_MAX_THREADS];
} nj_argmin_job;

static void nj_argmin_worker(void *vctx, uint32_t tid)
{
    nj_argmin_job *j = (nj_argmin_job *)vctx;
    const uint32_t n = j->n;
    const uint32_t stride = j->stride;
    const uint32_t half = n >> 1;
    const uint32_t lo = (uint32_t)(((uint64_t)half * tid) / j->parts);
    const uint32_t hi = (uint32_t)(((uint64_t)half * (tid + 1u)) / j->parts);

    nj_cand best = {INFINITY, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
    const float fn2 = j->fn2;
    const float *r = j->r;
    const uint32_t *cid = j->cid;
    const int is_upgma = j->is_upgma;

    // Pair row p with mirrored row (n - 1 - p) for balanced lower-triangle scan
    uint32_t row_list[2];
    for (uint32_t p = lo; p < hi; p++) {
        row_list[0] = p;
        row_list[1] = n - 1u - p;
        for (uint32_t ri = 0u; ri < 2u; ri++) {
            uint32_t row = row_list[ri];
            if (row == 0u) continue;
            const float *Dr = j->D + (size_t)row * stride;
            const float r_row = is_upgma ? 0.0f : r[row];
            const uint32_t cid_row = cid[row];
            uint32_t col = 0u;
            if (!is_upgma) {
                float32x4_t vfn2 = vdupq_n_f32(fn2);
                float32x4_t vrrow = vdupq_n_f32(r_row);
                for (; col + 4u <= row; col += 4u) {
                    float32x4_t vd = vld1q_f32(Dr + col);
                    float32x4_t vrc = vld1q_f32(r + col);
                    float32x4_t vq =
                        vsubq_f32(vsubq_f32(vmulq_f32(vfn2, vd), vrrow), vrc);
                    float m = vminvq_f32(vq);
                    if (m <= best.val) {
                        float q4[4];
                        vst1q_f32(q4, vq);
                        for (uint32_t k = 0u; k < 4u; k++) {
                            if (q4[k] <= best.val) {
                                uint32_t c = col + k;
                                uint32_t ca = cid[c] < cid_row ? cid[c] : cid_row;
                                uint32_t cb = cid[c] < cid_row ? cid_row : cid[c];
                                nj_cand cur = {q4[k], c, row, ca, cb};
                                if (nj_cand_better(&cur, &best)) best = cur;
                            }
                        }
                    }
                }
            } else {
                for (; col + 4u <= row; col += 4u) {
                    float32x4_t vd = vld1q_f32(Dr + col);
                    float m = vminvq_f32(vd);
                    if (m <= best.val) {
                        float d4[4];
                        vst1q_f32(d4, vd);
                        for (uint32_t k = 0u; k < 4u; k++) {
                            if (d4[k] <= best.val) {
                                uint32_t c = col + k;
                                uint32_t ca = cid[c] < cid_row ? cid[c] : cid_row;
                                uint32_t cb = cid[c] < cid_row ? cid_row : cid[c];
                                nj_cand cur = {d4[k], c, row, ca, cb};
                                if (nj_cand_better(&cur, &best)) best = cur;
                            }
                        }
                    }
                }
            }
            for (; col < row; col++) {
                float q = is_upgma ? Dr[col] : (fn2 * Dr[col] - r_row - r[col]);
                if (q <= best.val) {
                    uint32_t ca = cid[col] < cid_row ? cid[col] : cid_row;
                    uint32_t cb = cid[col] < cid_row ? cid_row : cid[col];
                    nj_cand cur = {q, col, row, ca, cb};
                    if (nj_cand_better(&cur, &best)) best = cur;
                }
            }
        }
    }
    if ((n & 1u) != 0u && tid == 0u) {
        uint32_t row = half;
        if (row > 0u) {
            const float *Dr = j->D + (size_t)row * stride;
            const float r_row = is_upgma ? 0.0f : r[row];
            const uint32_t cid_row = cid[row];
            for (uint32_t col = 0u; col < row; col++) {
                float q = is_upgma ? Dr[col] : (fn2 * Dr[col] - r_row - r[col]);
                if (q <= best.val) {
                    uint32_t ca = cid[col] < cid_row ? cid[col] : cid_row;
                    uint32_t cb = cid[col] < cid_row ? cid_row : cid[col];
                    nj_cand cur = {q, col, row, ca, cb};
                    if (nj_cand_better(&cur, &best)) best = cur;
                }
            }
        }
    }
    j->best[tid] = best;
}

bm_status bm_cpu_phylo_neighbor_join_f32(const float *dist_mat,
                                         bm_phylo_nj_merge *merges_out,
                                         const bm_phylo_nj_params *params,
                                         bm_phylo_info *info)
{
    bm_status st = bm_phylo_nj_params_check(params);
    if (st != BM_OK) return st;
    if (dist_mat == NULL || merges_out == NULL) return BM_ERR_ARG;

    const uint32_t N = params->n_taxa;
    const size_t d_bytes = (size_t)N * N * 4u;
    const size_t m_bytes = (size_t)(N - 1u) * sizeof(bm_phylo_nj_merge);
    phylo_ptr_range outs[1] = {{merges_out, m_bytes}};
    phylo_ptr_range ins[1] = {{dist_mat, d_bytes}};
    if (check_cpu_overlaps(outs, 1u, ins, 1u)) return BM_ERR_ARG;

    // Validate dist_mat with strict NONFINITE > RANGE priority
    uint32_t flags = 0u;
    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t j = 0u; j < N; j++) {
            float v = dist_mat[(size_t)i * N + j];
            if (!isfinite(v)) flags |= PHYLO_ST_NONFINITE;
            else if (v < 0.0f) flags |= PHYLO_ST_RANGE;
        }
        float d0 = dist_mat[(size_t)i * N + i];
        if (isfinite(d0) && fabsf(d0) > 1e-5f) flags |= PHYLO_ST_RANGE;
    }
    if (flags != 0u) return flags_to_status(flags);

    const uint32_t stride = (N + 3u) & ~3u;
    int d_slot = -1;
    float *D = (float *)phylo_scratch_alloc((size_t)N * stride * sizeof(float),
                                            &d_slot);
    float *r = (float *)malloc((size_t)stride * sizeof(float));
    uint32_t *cid = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    uint32_t *csize = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    float *cheight = (float *)calloc(N, sizeof(float));
    float *tmp_new = (float *)malloc((size_t)N * sizeof(float));
    if (D == NULL || r == NULL || cid == NULL || csize == NULL ||
        cheight == NULL || tmp_new == NULL) {
        phylo_scratch_free(D, d_slot);
        free(r); free(cid); free(csize); free(cheight); free(tmp_new);
        return BM_ERR_MEMORY;
    }

    const int is_upgma = (params->method == BM_PHYLO_TREE_UPGMA) ? 1 : 0;
    const int clamp_neg = (params->flags & BM_PHYLO_NJ_FLAG_CLAMP_NEG) != 0u;
    int nj_range_err = 0;

    // Symmetrize D = 0.5*D + 0.5*D^T with exact 0 diagonal & compute initial row sums
    for (uint32_t i = 0u; i < N; i++) {
        cid[i] = i;
        csize[i] = 1u;
        float *Di = D + (size_t)i * stride;
        double rsum = 0.0;
        for (uint32_t j = 0u; j < N; j++) {
            float v = (i == j) ? 0.0f
                               : (0.5f * dist_mat[(size_t)i * N + j] +
                                  0.5f * dist_mat[(size_t)j * N + i]);
            Di[j] = v;
            rsum += (double)v;
        }
        for (uint32_t j = N; j < stride; j++) Di[j] = 0.0f;
        r[i] = (float)rsum;
        if (!is_upgma && !isfinite(r[i])) nj_range_err = 1;
    }
    if (nj_range_err) {
        phylo_scratch_free(D, d_slot);
        free(r); free(cid); free(csize); free(cheight); free(tmp_new);
        return BM_ERR_RANGE;
    }

    phylo_ssq_d ssq = {0.0, 0.0, 0.0};
    double total_len = 0.0;
    uint32_t n = N;
    uint32_t step = 0u;

    while (n >= 3u) {
        // Periodic exact row-sum refresh every 64 steps to prevent float32 drift
        if (!is_upgma && step > 0u && (step & 63u) == 0u) {
            for (uint32_t i = 0u; i < n; i++) {
                const float *Di = D + (size_t)i * stride;
                double s = 0.0;
                for (uint32_t j = 0u; j < n; j++) s += (double)Di[j];
                r[i] = (float)s;
                if (!isfinite(r[i])) {
                    nj_range_err = 1;
                    break;
                }
            }
            if (nj_range_err) break;
        }
        nj_cand best;
        if (!is_upgma && n == 3u) {
            // For n == 3 in NJ, all three pairs satisfy Q_ij = -(d01+d02+d12)
            // identically; choose the canonical pair with smallest cluster IDs.
            best = (nj_cand){0.0f, 0u, 1u,
                             cid[0] < cid[1] ? cid[0] : cid[1],
                             cid[0] < cid[1] ? cid[1] : cid[0]};
            const uint32_t pairs[2][2] = {{0u, 2u}, {1u, 2u}};
            for (int pi = 0; pi < 2; pi++) {
                uint32_t a = pairs[pi][0], b = pairs[pi][1];
                uint32_t ca = cid[a] < cid[b] ? cid[a] : cid[b];
                uint32_t cb = cid[a] < cid[b] ? cid[b] : cid[a];
                nj_cand cur = {0.0f, a, b, ca, cb};
                if (nj_cand_better(&cur, &best)) best = cur;
            }
        } else if (!is_upgma && n == 4u) {
            // For n == 4 in NJ, complementary pairs (a,b) and (c,d) have
            // identical Q = -(d_ac + d_ad + d_bc + d_bd) = (d_ab + d_cd) - sum.
            // Evaluate the 3 exact quartet sums 0.5*d_ab + 0.5*d_cd and break
            // ties canonically by smallest cluster IDs without overflow.
            const uint32_t qpairs[6][4] = {
                {0u, 1u, 2u, 3u}, {2u, 3u, 0u, 1u},
                {0u, 2u, 1u, 3u}, {1u, 3u, 0u, 2u},
                {0u, 3u, 1u, 2u}, {1u, 2u, 0u, 3u},
            };
            best = (nj_cand){INFINITY, UINT32_MAX, UINT32_MAX, UINT32_MAX,
                             UINT32_MAX};
            for (int qi = 0; qi < 6; qi++) {
                uint32_t a = qpairs[qi][0], b = qpairs[qi][1];
                uint32_t c = qpairs[qi][2], d = qpairs[qi][3];
                float score = 0.5f * D[(size_t)a * stride + b] +
                              0.5f * D[(size_t)c * stride + d];
                uint32_t ca = cid[a] < cid[b] ? cid[a] : cid[b];
                uint32_t cb = cid[a] < cid[b] ? cid[b] : cid[a];
                nj_cand cur = {score, a, b, ca, cb};
                if (nj_cand_better(&cur, &best)) best = cur;
            }
        } else {
            uint32_t parts = resolve_threads(params->threads, n >> 1, 32u);
            nj_argmin_job job;
            memset(&job, 0, sizeof job);
            job.D = D;
            job.r = r;
            job.cid = cid;
            job.n = n;
            job.stride = stride;
            job.fn2 = (float)(n - 2u);
            job.is_upgma = is_upgma;
            job.parts = parts;
            if (parts == 1u) nj_argmin_worker(&job, 0u);
            else bm_sme_pool_run(nj_argmin_worker, &job, parts);

            best = job.best[0];
            for (uint32_t t = 1u; t < parts; t++) {
                if (nj_cand_better(&job.best[t], &best)) best = job.best[t];
            }
        }
        if (best.i >= n || best.j >= n || best.i == best.j ||
            !isfinite(best.val)) {
            nj_range_err = 1;
            break;
        }
        uint32_t lo = best.i < best.j ? best.i : best.j;
        uint32_t hi = best.i < best.j ? best.j : best.i;
        float dij = D[(size_t)lo * stride + hi];

        float len_lo = 0.0f, len_hi = 0.0f, h_new = dij;
        if (!is_upgma) {
            float delta = (r[lo] - r[hi]) / (float)(n - 2u);
            len_lo = 0.5f * dij + 0.5f * delta;
            len_hi = dij - len_lo;
            if (clamp_neg) {
                if (len_lo < 0.0f) len_lo = 0.0f;
                if (len_hi < 0.0f) len_hi = 0.0f;
            }
        } else {
            h_new = 0.5f * dij;
            len_lo = h_new - cheight[lo];
            len_hi = h_new - cheight[hi];
            if (len_lo < 0.0f) len_lo = 0.0f;
            if (len_hi < 0.0f) len_hi = 0.0f;
        }
        if (!isfinite(len_lo) || !isfinite(len_hi) || !isfinite(h_new)) {
            nj_range_err = 1;
            break;
        }

        uint32_t new_id = N + step;
        bm_phylo_nj_merge *m = &merges_out[step];
        m->parent = new_id;
        // Canonical child ordering by cluster id for deterministic tree layout
        if (cid[lo] < cid[hi]) {
            m->left = cid[lo];
            m->right = cid[hi];
            m->left_len = len_lo;
            m->right_len = len_hi;
        } else {
            m->left = cid[hi];
            m->right = cid[lo];
            m->left_len = len_hi;
            m->right_len = len_lo;
        }
        m->height = h_new;
        total_len += (double)len_lo + (double)len_hi;
        ssq_add_d(&ssq, (double)len_lo);
        ssq_add_d(&ssq, (double)len_hi);

        // Compute distances from new node u to all active k != lo, hi
        const float *Dlo = D + (size_t)lo * stride;
        const float *Dhi = D + (size_t)hi * stride;
        uint32_t s_lo = csize[lo], s_hi = csize[hi];
        uint32_t s_tot = s_lo + s_hi;
        float w_lo = (float)s_lo / (float)s_tot;
        float w_hi = (float)s_hi / (float)s_tot;
        double r_new = 0.0;
        for (uint32_t k = 0u; k < n; k++) {
            if (k == lo || k == hi) {
                tmp_new[k] = 0.0f;
                continue;
            }
            float d_uk;
            if (!is_upgma) {
                d_uk = 0.5f * Dlo[k] + 0.5f * Dhi[k] - 0.5f * dij;
                r[k] = r[k] - Dlo[k] - Dhi[k] + d_uk;
                if (!isfinite(r[k])) nj_range_err = 1;
            } else {
                d_uk = w_lo * Dlo[k] + w_hi * Dhi[k];
            }
            if (!isfinite(d_uk)) nj_range_err = 1;
            tmp_new[k] = d_uk;
            r_new += (double)d_uk;
        }
        if (!is_upgma && !isfinite((float)r_new)) nj_range_err = 1;
        if (nj_range_err) break;

        // Compact active slots: slot lo <- new_id; slot hi <- slot (n - 1)
        const uint32_t last = n - 1u;
        float *Dlo_w = D + (size_t)lo * stride;
        for (uint32_t k = 0u; k < n; k++) {
            Dlo_w[k] = tmp_new[k];
            D[(size_t)k * stride + lo] = tmp_new[k];
        }
        Dlo_w[lo] = 0.0f;
        cid[lo] = new_id;
        csize[lo] = s_tot;
        cheight[lo] = is_upgma ? h_new : 0.0f;
        r[lo] = (float)r_new;

        if (hi != last) {
            float *Dhi_w = D + (size_t)hi * stride;
            const float *Dlast = D + (size_t)last * stride;
            memcpy(Dhi_w, Dlast, (size_t)last * sizeof(float));
            Dhi_w[hi] = 0.0f;
            for (uint32_t k = 0u; k < last; k++) {
                if (k != hi) D[(size_t)k * stride + hi] = Dlast[k];
            }
            cid[hi] = cid[last];
            csize[hi] = csize[last];
            cheight[hi] = cheight[last];
            r[hi] = r[last];
        }
        n--;
        step++;
    }

    if (nj_range_err) {
        phylo_scratch_free(D, d_slot);
        free(r); free(cid); free(csize); free(cheight); free(tmp_new);
        return BM_ERR_RANGE;
    }

    // Final merge of the last 2 remaining clusters (slots 0 and 1)
    {
        float d01 = D[1];
        float len0 = 0.0f, len1 = 0.0f, h_root = d01;
        if (!is_upgma) {
            len0 = 0.5f * d01;
            len1 = d01 - len0;
            if (clamp_neg) {
                if (len0 < 0.0f) len0 = 0.0f;
                if (len1 < 0.0f) len1 = 0.0f;
            }
        } else {
            h_root = 0.5f * d01;
            len0 = h_root - cheight[0];
            len1 = h_root - cheight[1];
            if (len0 < 0.0f) len0 = 0.0f;
            if (len1 < 0.0f) len1 = 0.0f;
        }
        bm_phylo_nj_merge *m = &merges_out[step];
        m->parent = N + step;
        if (cid[0] < cid[1]) {
            m->left = cid[0]; m->right = cid[1];
            m->left_len = len0; m->right_len = len1;
        } else {
            m->left = cid[1]; m->right = cid[0];
            m->left_len = len1; m->right_len = len0;
        }
        m->height = h_root;
        total_len += (double)len0 + (double)len1;
        ssq_add_d(&ssq, (double)len0);
        ssq_add_d(&ssq, (double)len1);
    }

    phylo_scratch_free(D, d_slot);
    free(r); free(cid); free(csize); free(cheight); free(tmp_new);
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = N;
        info->iters_used = N - 1u;
        info->total_value = total_len;
        info->output_rms = ssq_rms_d(&ssq, 2ull * (N - 1u));
        info->output_peak = ssq.peak;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Op 6: Batched Exact Multi-Locus Diploid Wright-Fisher Simulator
// (Op-for-Op Bit-Identical Philox-4x32-10 + Exact BINS / Hormann BTRS)
// ---------------------------------------------------------------------------

#pragma STDC FP_CONTRACT OFF
static inline uint32_t wf_binomial_sample(uint32_t n, float p, uint32_t locus,
                                          uint32_t gen, uint32_t deme,
                                          uint32_t k0, uint32_t k1)
{
    if (p <= 0.0f) return 0u;
    if (p >= 1.0f) return n;
    int flipped = (p > 0.5f);
    float pp = flipped ? (1.0f - p) : p;
    float nf = (float)n;
    float mean = nf * pp;

    if (mean < 10.0f) {
        // Exact BINS inverse-CDF walk
        uint32_t r[4];
        phylo_philox4x32_10(locus, gen, deme, 0u, k0, k1, r);
        float u = wf_u01(r[0]);
        float q = 1.0f - pp;
        float pk = wf_expf(nf * wf_log1pf(-pp));
        float ratio = pp / q;
        float g = ratio * (float)(n + 1u);
        uint32_t k = 0u;
        uint32_t kmax = n < 120u ? n : 120u;
        while (k < kmax && u > pk) {
            u -= pk;
            k++;
            pk = pk * (g / (float)k - ratio);
            if (!(pk >= 1e-30f)) break;
        }
        return flipped ? (n - k) : k;
    }

    // Exact Hormann (1993) BTRS Transformed Rejection with Squeeze
    float q = 1.0f - pp;
    float spq = sqrtf(mean * q);
    float b = fmaf(2.53f, spq, 1.15f);
    float a = fmaf(0.01f, pp, fmaf(0.0248f, b, -0.0873f));
    float c = mean + 0.5f;
    float v_r = 0.92f - 4.2f / b;
    float urvr = 0.86f * v_r;
    float alpha = (2.83f + 5.1f / b) * spq;
    float lpq = wf_logf(pp / q);
    uint32_t m = (uint32_t)floorf((nf + 1.0f) * pp);
    if (m > n) m = n;
    float h = wf_lgamma_int(m) + wf_lgamma_int(n - m);

    for (uint32_t iter = 0u; iter < 128u; iter++) {
        uint32_t r[4];
        phylo_philox4x32_10(locus, gen, deme, iter, k0, k1, r);
        for (uint32_t pair = 0u; pair < 2u; pair++) {
            float v = wf_u01(r[pair * 2u]);
            if (v <= urvr) {
                float u = v / v_r - 0.43f;
                float kf = floorf(fmaf(2.0f * a / (0.5f - fabsf(u)) + b, u, c));
                if (kf < 0.0f) kf = 0.0f;
                if (kf > nf) kf = nf;
                uint32_t k = (uint32_t)kf;
                return flipped ? (n - k) : k;
            }
            float u;
            if (v >= v_r) {
                u = wf_u01(r[pair * 2u + 1u]) - 0.5f;
            } else {
                u = v / v_r - 0.93f;
                u = (u < 0.0f ? -0.5f : 0.5f) - u;
                v = wf_u01(r[pair * 2u + 1u]) * v_r;
            }
            float us = 0.5f - fabsf(u);
            if (us < 0.013f && v > us) continue;
            float kf = floorf(fmaf(2.0f * a / us + b, u, c));
            if (kf < 0.0f || kf > nf) continue;
            uint32_t k = (uint32_t)kf;
            float v_scaled = (v * alpha) / (a / (us * us) + b);
            float rhs = fmaf((float)k - (float)m, lpq,
                             (h - wf_lgamma_int(k)) - wf_lgamma_int(n - k));
            if (wf_logf(v_scaled) <= rhs) {
                return flipped ? (n - k) : k;
            }
        }
    }
    return flipped ? (n - m) : m;
}
#pragma STDC FP_CONTRACT ON

typedef struct wf_job {
    const float *init_freq;
    const float *mig_mat;
    float *final_freq_out;
    float *traj_out;
    const bm_phylo_wf_params *p;
    uint32_t b0;
    uint32_t b1;
    uint32_t parts;
    double *het_parts;      // optional [parts * (G + 1)]
    uint32_t *sfs_parts;    // optional [parts * n_sfs_bins]
    uint64_t fix_cnt[BM_SME_MAX_THREADS];
    uint64_t loss_cnt[BM_SME_MAX_THREADS];
    phylo_ssq_d ssq[BM_SME_MAX_THREADS];
    _Atomic uint32_t flags;
} wf_job;

#pragma STDC FP_CONTRACT OFF
static void wf_worker(void *vctx, uint32_t tid)
{
    wf_job *j = (wf_job *)vctx;
    const bm_phylo_wf_params *p = j->p;
    const uint32_t span = j->b1 - j->b0;
    const uint32_t lo = j->b0 + (uint32_t)(((uint64_t)span * tid) / j->parts);
    const uint32_t hi =
        j->b0 + (uint32_t)(((uint64_t)span * (tid + 1u)) / j->parts);
    const uint32_t D = p->n_demes;
    const uint32_t G = p->n_gens;
    const uint32_t two_ne = 2u * p->n_e;
    const float inv_2ne = 1.0f / (float)two_ne;
    const float s = p->sel_s;
    const float h = p->dom_h;
    const float u_mut = p->mut_u;
    const float v_mut = p->mut_v;
    const uint32_t k0 = (uint32_t)(p->seed & 0xFFFFFFFFull);
    const uint32_t k1 = (uint32_t)(p->seed >> 32);
    const uint32_t nbins = p->n_sfs_bins;
    const int has_mig = (j->mig_mat != NULL && D > 1u);

    double *h_acc =
        j->het_parts != NULL ? (j->het_parts + (size_t)tid * (G + 1u)) : NULL;
    uint32_t *s_acc =
        j->sfs_parts != NULL ? (j->sfs_parts + (size_t)tid * nbins) : NULL;
    if (h_acc != NULL) memset(h_acc, 0, (size_t)(G + 1u) * sizeof(double));
    if (s_acc != NULL) memset(s_acc, 0, (size_t)nbins * sizeof(uint32_t));

    uint64_t fix_c = 0ull, loss_c = 0ull;
    phylo_ssq_d acc = {0.0, 0.0, 0.0};
    uint32_t lf = 0u;
    float cur[BM_PHYLO_MAX_DEMES];
    float post[BM_PHYLO_MAX_DEMES];
    float mig[BM_PHYLO_MAX_DEMES];

    for (uint32_t b = lo; b < hi; b++) {
        for (uint32_t d = 0u; d < D; d++) {
            float p0 = j->init_freq[(size_t)b * D + d];
            if (!isfinite(p0)) {
                lf |= PHYLO_ST_NONFINITE;
                cur[d] = 0.0f;
            } else if (p0 < 0.0f || p0 > 1.0f) {
                lf |= PHYLO_ST_RANGE;
                cur[d] = 0.0f;
            } else {
                cur[d] = p0;
            }
            if (h_acc != NULL) {
                h_acc[0] += 2.0 * (double)cur[d] * (1.0 - (double)cur[d]);
            }
            if (j->traj_out != NULL) {
                j->traj_out[((size_t)b * (G + 1u) + 0u) * D + d] = cur[d];
            }
        }

        for (uint32_t g = 0u; g < G; g++) {
            for (uint32_t d = 0u; d < D; d++) {
                float pc = cur[d];
                float qc = 1.0f - pc;
                float ps = pc;
                if (s != 0.0f && pc > 0.0f && pc < 1.0f) {
                    float num = pc * fmaf(2.0f * s, fmaf(h, qc, pc), 1.0f);
                    float den = fmaf(2.0f * s * pc, fmaf(2.0f * h, qc, pc), 1.0f);
                    ps = num / den;
                }
                float pm = fmaf(ps, 1.0f - u_mut, (1.0f - ps) * v_mut);
                if (pm < 0.0f) pm = 0.0f;
                if (pm > 1.0f) pm = 1.0f;
                post[d] = pm;
            }
            if (has_mig) {
                for (uint32_t d = 0u; d < D; d++) {
                    const float *Mr = j->mig_mat + (size_t)d * D;
                    float sm = 0.0f;
                    for (uint32_t k = 0u; k < D; k++) sm = fmaf(Mr[k], post[k], sm);
                    if (sm < 0.0f) sm = 0.0f;
                    if (sm > 1.0f) sm = 1.0f;
                    mig[d] = sm;
                }
            } else {
                for (uint32_t d = 0u; d < D; d++) mig[d] = post[d];
            }

            for (uint32_t d = 0u; d < D; d++) {
                uint32_t k =
                    wf_binomial_sample(two_ne, mig[d], b, g, d, k0, k1);
                float pn = (float)k * inv_2ne;
                cur[d] = pn;
                if (h_acc != NULL) {
                    h_acc[g + 1u] += 2.0 * (double)pn * (1.0 - (double)pn);
                }
                if (j->traj_out != NULL) {
                    j->traj_out[((size_t)b * (G + 1u) + (g + 1u)) * D + d] = pn;
                }
            }
        }

        for (uint32_t d = 0u; d < D; d++) {
            float pf = cur[d];
            j->final_freq_out[(size_t)b * D + d] = pf;
            ssq_add_d(&acc, (double)pf);
            if (pf >= 1.0f) fix_c++;
            else if (pf <= 0.0f) loss_c++;
            if (s_acc != NULL) {
                uint32_t bin = (uint32_t)floorf(pf * (float)nbins);
                if (bin >= nbins) bin = nbins - 1u;
                s_acc[bin]++;
            }
        }
    }

    j->fix_cnt[tid] = fix_c;
    j->loss_cnt[tid] = loss_c;
    j->ssq[tid] = acc;
    if (lf != 0u) atomic_fetch_or_explicit(&j->flags, lf, memory_order_relaxed);
}
#pragma STDC FP_CONTRACT ON

PHYLO_HIDDEN bm_status bm_phylo_cpu_wf_range(
    const float *init_freq, const float *mig_mat, float *final_freq_out,
    double *het_sum_out, uint32_t *sfs_out, float *traj_out,
    const bm_phylo_wf_params *params, uint32_t b0, uint32_t b1,
    uint64_t *fix_cnt_out, uint64_t *loss_cnt_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out)
{
    const uint32_t D = params->n_demes;
    const uint32_t G = params->n_gens;
    const uint32_t nbins = params->n_sfs_bins;

    // Validate migration matrix with strict NONFINITE > RANGE priority
    uint32_t mflags = 0u;
    if (mig_mat != NULL) {
        for (uint32_t d = 0u; d < D; d++) {
            double rsum = 0.0;
            for (uint32_t k = 0u; k < D; k++) {
                float v = mig_mat[(size_t)d * D + k];
                if (!isfinite(v)) mflags |= PHYLO_ST_NONFINITE;
                else if (v < 0.0f) mflags |= PHYLO_ST_RANGE;
                else rsum += (double)v;
            }
            if ((mflags & PHYLO_ST_NONFINITE) == 0u && fabs(rsum - 1.0) > 1e-3) {
                mflags |= PHYLO_ST_RANGE;
            }
        }
    }
    // Check init_freq in [b0, b1) up front so NONFINITE outranks mig RANGE
    for (uint32_t b = b0; b < b1; b++) {
        for (uint32_t d = 0u; d < D; d++) {
            float v = init_freq[(size_t)b * D + d];
            if (!isfinite(v)) mflags |= PHYLO_ST_NONFINITE;
            else if (v < 0.0f || v > 1.0f) mflags |= PHYLO_ST_RANGE;
        }
    }
    if (mflags != 0u) return flags_to_status(mflags);

    if (het_sum_out != NULL) memset(het_sum_out, 0, (size_t)(G + 1u) * sizeof(double));
    if (sfs_out != NULL && nbins > 0u) {
        memset(sfs_out, 0, (size_t)nbins * sizeof(uint32_t));
    }
    if (b1 <= b0) {
        if (fix_cnt_out != NULL) *fix_cnt_out = 0ull;
        if (loss_cnt_out != NULL) *loss_cnt_out = 0ull;
        if (ssq_sc_out != NULL) *ssq_sc_out = 0.0;
        if (ssq_ss_out != NULL) *ssq_ss_out = 0.0;
        if (peak_out != NULL) *peak_out = 0.0;
        return BM_OK;
    }

    uint32_t parts = resolve_threads(params->threads, b1 - b0, 16u);
    double *het_p =
        het_sum_out != NULL
            ? (double *)malloc((size_t)parts * (G + 1u) * sizeof(double))
            : NULL;
    uint32_t *sfs_p =
        (sfs_out != NULL && nbins > 0u)
            ? (uint32_t *)malloc((size_t)parts * nbins * sizeof(uint32_t))
            : NULL;
    if ((het_sum_out != NULL && het_p == NULL) ||
        (sfs_out != NULL && nbins > 0u && sfs_p == NULL)) {
        free(het_p); free(sfs_p);
        return BM_ERR_MEMORY;
    }

    wf_job job;
    memset(&job, 0, sizeof job);
    job.init_freq = init_freq;
    job.mig_mat = mig_mat;
    job.final_freq_out = final_freq_out;
    job.traj_out = traj_out;
    job.p = params;
    job.b0 = b0;
    job.b1 = b1;
    job.parts = parts;
    job.het_parts = het_p;
    job.sfs_parts = sfs_p;
    atomic_init(&job.flags, 0u);

    if (parts == 1u) wf_worker(&job, 0u);
    else bm_sme_pool_run(wf_worker, &job, parts);

    uint32_t jf = atomic_load_explicit(&job.flags, memory_order_relaxed);
    if (jf == 0u) {
        uint64_t fc = 0ull, lc = 0ull;
        phylo_ssq_d tot = {0.0, 0.0, 0.0};
        for (uint32_t t = 0u; t < parts; t++) {
            fc += job.fix_cnt[t];
            lc += job.loss_cnt[t];
            ssq_merge_d(&tot, &job.ssq[t]);
            if (het_sum_out != NULL) {
                const double *hp = het_p + (size_t)t * (G + 1u);
                for (uint32_t g = 0u; g <= G; g++) het_sum_out[g] += hp[g];
            }
            if (sfs_out != NULL && nbins > 0u) {
                const uint32_t *sp = sfs_p + (size_t)t * nbins;
                for (uint32_t k = 0u; k < nbins; k++) sfs_out[k] += sp[k];
            }
        }
        if (fix_cnt_out != NULL) *fix_cnt_out = fc;
        if (loss_cnt_out != NULL) *loss_cnt_out = lc;
        if (ssq_sc_out != NULL) *ssq_sc_out = tot.sc;
        if (ssq_ss_out != NULL) *ssq_ss_out = tot.ss;
        if (peak_out != NULL) *peak_out = tot.peak;
    }

    free(het_p); free(sfs_p);
    return flags_to_status(jf);
}

bm_status bm_cpu_phylo_wf_sim_f32(const float *init_freq, const float *mig_mat,
                                  float *final_freq_out, float *het_traj_out,
                                  uint32_t *sfs_out, float *traj_out,
                                  double *fix_prob_out,
                                  const bm_phylo_wf_params *params,
                                  bm_phylo_info *info)
{
    bm_status st = bm_phylo_wf_params_check(params);
    if (st != BM_OK) return st;
    if (init_freq == NULL || final_freq_out == NULL) return BM_ERR_ARG;
    if (sfs_out != NULL && params->n_sfs_bins == 0u) return BM_ERR_ARG;

    const size_t pop_bytes = (size_t)params->n_loci * params->n_demes * 4u;
    const size_t mig_bytes = (size_t)params->n_demes * params->n_demes * 4u;
    const size_t het_bytes = (size_t)(params->n_gens + 1u) * 4u;
    const size_t sfs_bytes = (size_t)params->n_sfs_bins * 4u;
    uint64_t traj_bytes64 = 0ull;
    if (traj_out != NULL &&
        (mul_u64_ovf(params->n_loci, (uint64_t)(params->n_gens + 1u),
                     &traj_bytes64) ||
         mul_u64_ovf(traj_bytes64, (uint64_t)params->n_demes * 4ull,
                     &traj_bytes64) ||
         traj_bytes64 > (uint64_t)UINT32_MAX)) {
        return BM_ERR_RANGE;
    }
    const size_t traj_bytes = (size_t)traj_bytes64;

    phylo_ptr_range outs[4] = {
        {final_freq_out, pop_bytes},
        {het_traj_out, het_traj_out != NULL ? het_bytes : 0u},
        {sfs_out, sfs_out != NULL ? sfs_bytes : 0u},
        {traj_out, traj_out != NULL ? traj_bytes : 0u},
    };
    phylo_ptr_range ins[2] = {
        {init_freq, pop_bytes},
        {mig_mat, mig_mat != NULL ? mig_bytes : 0u},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;

    double *het_sum =
        het_traj_out != NULL
            ? (double *)malloc((size_t)(params->n_gens + 1u) * sizeof(double))
            : NULL;
    if (het_traj_out != NULL && het_sum == NULL) return BM_ERR_MEMORY;

    uint64_t fc = 0ull, lc = 0ull;
    double sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_phylo_cpu_wf_range(init_freq, mig_mat, final_freq_out, het_sum,
                               sfs_out, traj_out, params, 0u, params->n_loci,
                               &fc, &lc, &sc, &ss, &pk);
    if (st != BM_OK) {
        free(het_sum);
        return st;
    }
    const uint64_t total_pops = (uint64_t)params->n_loci * params->n_demes;
    if (het_traj_out != NULL) {
        double inv = 1.0 / (double)total_pops;
        for (uint32_t g = 0u; g <= params->n_gens; g++) {
            het_traj_out[g] = (float)(het_sum[g] * inv);
        }
    }
    free(het_sum);
    double fix_p = (double)fc / (double)total_pops;
    double loss_p = (double)lc / (double)total_pops;
    if (fix_prob_out != NULL) *fix_prob_out = fix_p;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_loci;
        info->iters_used = params->n_gens;
        info->aux_count = (uint32_t)(fc > UINT32_MAX ? UINT32_MAX : fc);
        info->total_value = fix_p;
        info->aux_value = loss_p;
        phylo_ssq_d tot = {sc, ss, pk};
        info->output_rms = ssq_rms_d(&tot, total_pops);
        info->output_peak = pk;
    }
    return BM_OK;
}
