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

#include <baremetal/sme.h>
#include <baremetal/ts.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON time-series analytics and forecasting engine.
// Emits zero SVE instructions outside streaming mode and contains zero Apple
// compute framework calls.

#define TS_HIDDEN __attribute__((visibility("hidden")))
#define TS_PI 3.14159265358979323846264338327950288
#define TS_TWO_PI 6.28318530717958647692528676655900576
#define TS_MAX_RAM_BYTES ((uint64_t)6ull << 30)
#define TS_ST_NONFINITE 1u
#define TS_ST_RANGE 2u
#define TS_ST_MEMORY 4u

// ---------------------------------------------------------------------------
// Performance-Core Detection & Per-Thread TLS Scratch (pthread_key_t cleanup)
// ---------------------------------------------------------------------------

static pthread_once_t g_ts_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_ts_pcores = 1u;

static void detect_ts_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_TS_MAX_THREADS) cores = BM_TS_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_ts_pcores = cores;
}

TS_HIDDEN uint32_t bm_ts_pcores(void)
{
    pthread_once(&g_ts_pcores_once, detect_ts_pcores);
    return g_ts_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_ts_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

#define TS_TLS_SLOTS 8u

typedef struct ts_tls_slot {
    void *ptr;
    size_t cap;
    int in_use;
} ts_tls_slot;

typedef struct ts_tls_pool {
    ts_tls_slot slots[TS_TLS_SLOTS];
} ts_tls_pool;

static pthread_once_t g_ts_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_ts_tls_key;

static void ts_tls_destroy(void *p)
{
    ts_tls_pool *tp = (ts_tls_pool *)p;
    if (tp != NULL) {
        for (uint32_t i = 0u; i < TS_TLS_SLOTS; i++) free(tp->slots[i].ptr);
        free(tp);
    }
}

static void ts_tls_key_init(void)
{
    pthread_key_create(&g_ts_tls_key, ts_tls_destroy);
}

static void *ts_scratch_alloc(size_t bytes, int *slot_out)
{
    const size_t tls_cap = 64u * 1024u * 1024u;
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= tls_cap) {
        pthread_once(&g_ts_tls_once, ts_tls_key_init);
        ts_tls_pool *tp = (ts_tls_pool *)pthread_getspecific(g_ts_tls_key);
        if (tp == NULL) {
            tp = (ts_tls_pool *)calloc(1u, sizeof(ts_tls_pool));
            if (tp != NULL) pthread_setspecific(g_ts_tls_key, tp);
        }
        if (tp != NULL) {
            for (uint32_t i = 0u; i < TS_TLS_SLOTS; i++) {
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

static void ts_scratch_free(void *ptr, int slot)
{
    if (ptr == NULL) return;
    if (slot >= 0 && (uint32_t)slot < TS_TLS_SLOTS) {
        ts_tls_pool *tp = (ts_tls_pool *)pthread_getspecific(g_ts_tls_key);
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
    if ((f & TS_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & TS_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & TS_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

typedef struct ts_ptr_range {
    const void *ptr;
    size_t len;
} ts_ptr_range;

static inline int ptr_ranges_overlap(ts_ptr_range a, ts_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    uintptr_t a0 = (uintptr_t)a.ptr;
    uintptr_t b0 = (uintptr_t)b.ptr;
    if (a0 < b0) return (b0 - a0) < a.len;
    return (a0 - b0) < b.len;
}

static int check_cpu_overlaps(const ts_ptr_range *outs, size_t n_outs,
                              const ts_ptr_range *ins, size_t n_ins)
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
typedef struct ts_ssq_d {
    double sc;
    double ss;
    double peak;
} ts_ssq_d;

static inline void ssq_add_d(ts_ssq_d *a, double x)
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

static inline void ssq_merge_d(ts_ssq_d *dst, const ts_ssq_d *src)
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

static inline double ssq_rms_d(const ts_ssq_d *a, uint64_t count)
{
    if (count == 0ull || a->sc == 0.0) return 0.0;
    return a->sc * sqrt(a->ss / (double)count);
}

static uint32_t scan_f32_finite(const float *arr, size_t n)
{
    uint32_t i = 0u;
    uint32_t mask = 0u;
    // Fast NEON exponent-all-ones test across 4 floats per step
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    for (; (size_t)i + 4u <= n; i += 4u) {
        uint32x4_t v = vld1q_u32((const uint32_t *)(arr + i));
        uint32x4_t eq = vceqq_u32(vandq_u32(v, exp_mask), exp_mask);
        if (vmaxvq_u32(eq) != 0u) return TS_ST_NONFINITE;
    }
    for (; (size_t)i < n; i++) {
        if (!isfinite(arr[i])) mask |= TS_ST_NONFINITE;
    }
    return mask;
}

static inline uint32_t next_pow2_u32(uint32_t x)
{
    if (x <= 1u) return 1u;
    uint32_t p = 1u;
    while (p < x && p <= (1u << 30)) p <<= 1u;
    return p;
}

// ---------------------------------------------------------------------------
// Strict Parameter Validators (NONFINITE > RANGE priority)
// ---------------------------------------------------------------------------

bm_status bm_ts_mp_params_check(const bm_ts_mp_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~BM_TS_MP_FLAG_EXACT_EXCL) != 0u) return BM_ERR_RANGE;
    if (p->threads > BM_TS_MAX_THREADS) return BM_ERR_RANGE;
    if (p->batch == 0u || p->len_a < 4u || p->len_a > BM_TS_MAX_SERIES_LEN) {
        return BM_ERR_RANGE;
    }
    if (p->window < 4u || p->window > p->len_a) return BM_ERR_RANGE;
    uint32_t nb = p->len_b == 0u ? p->len_a : p->len_b;
    if (nb < p->window || nb > BM_TS_MAX_SERIES_LEN) return BM_ERR_RANGE;
    uint32_t la = p->len_a - p->window + 1u;
    uint32_t excl = ((p->flags & BM_TS_MP_FLAG_EXACT_EXCL) != 0u ||
                     p->excl_zone != 0u)
                        ? p->excl_zone
                        : (p->window / 4u);
    if (p->len_b == 0u && excl >= la) return BM_ERR_RANGE;
    uint64_t bytes = 0ull;
    if (mul_u64_ovf(p->batch, (uint64_t)p->len_a * 4ull, &bytes) ||
        bytes > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    if (mul_u64_ovf(p->batch, (uint64_t)nb * 4ull, &bytes) ||
        bytes > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_ts_pelt_params_check(const bm_ts_pelt_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->penalty) || !isfinite(p->var_floor)) {
        return BM_ERR_NONFINITE;
    }
    if (p->flags != 0u || p->threads > BM_TS_MAX_THREADS) return BM_ERR_RANGE;
    if (p->cost < BM_TS_PELT_L2 || p->cost > BM_TS_PELT_POISSON) {
        return BM_ERR_RANGE;
    }
    if (p->batch == 0u || p->len < 2u || p->len > BM_TS_MAX_SERIES_LEN) {
        return BM_ERR_RANGE;
    }
    uint32_t min_l = (p->cost == BM_TS_PELT_GAUSSIAN) ? 2u : 1u;
    if (p->min_seg_len < min_l || p->min_seg_len > p->len) {
        return BM_ERR_RANGE;
    }
    if (p->penalty < 0.0f || p->var_floor < 0.0f) return BM_ERR_RANGE;
    uint64_t bytes = 0ull;
    if (mul_u64_ovf(p->batch, (uint64_t)p->len * 4ull, &bytes) ||
        bytes > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    if (p->max_cps > 0u) {
        if (mul_u64_ovf(p->batch, (uint64_t)p->max_cps * 4ull, &bytes) ||
            bytes > (uint64_t)UINT32_MAX) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

bm_status bm_ts_ls_params_check(const bm_ts_ls_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~BM_TS_LS_FLAG_SHARED_TIMES) != 0u) return BM_ERR_RANGE;
    if (p->threads > BM_TS_MAX_THREADS) return BM_ERR_RANGE;
    if (p->norm < BM_TS_LS_GENERALIZED || p->norm > BM_TS_LS_STANDARD) {
        return BM_ERR_RANGE;
    }
    if (p->algo < BM_TS_LS_ALGO_AUTO || p->algo > BM_TS_LS_ALGO_FFT) {
        return BM_ERR_RANGE;
    }
    uint32_t min_n = (p->norm == BM_TS_LS_GENERALIZED) ? 4u : 3u;
    if (p->batch == 0u || p->len < min_n || p->len > BM_TS_MAX_SERIES_LEN ||
        p->n_freqs == 0u || p->n_freqs > BM_TS_MAX_SERIES_LEN) {
        return BM_ERR_RANGE;
    }
    if (p->oversample != 0u && (p->oversample < 2u || p->oversample > 8u)) {
        return BM_ERR_RANGE;
    }
    uint64_t bytes = 0ull;
    if (mul_u64_ovf(p->batch, (uint64_t)p->len * 4ull, &bytes) ||
        bytes > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    if (mul_u64_ovf(p->batch, (uint64_t)p->n_freqs * 4ull, &bytes) ||
        bytes > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_ts_dmd_params_check(const bm_ts_dmd_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->dt) || !isfinite(p->sv_tol)) return BM_ERR_NONFINITE;
    if (p->flags != 0u || p->threads > BM_TS_MAX_THREADS) return BM_ERR_RANGE;
    if (p->mode < BM_TS_DMD_EXACT || p->mode > BM_TS_DMD_HANKEL_SSA) {
        return BM_ERR_RANGE;
    }
    if (p->dt < 0.0f || p->sv_tol < 0.0f || p->sv_tol >= 1.0f) {
        return BM_ERR_RANGE;
    }
    if (p->batch == 0u || p->dim == 0u || p->dim > BM_TS_MAX_DMD_DIM ||
        p->len < 3u || p->len > BM_TS_MAX_SERIES_LEN) {
        return BM_ERR_RANGE;
    }
    uint32_t delay_l = 1u;
    if (p->mode == BM_TS_DMD_HANKEL_SSA) {
        if (p->delay_len < 2u || p->delay_len + 2u > p->len) {
            return BM_ERR_RANGE;
        }
        delay_l = p->delay_len;
    } else if (p->delay_len > 1u) {
        return BM_ERR_RANGE;
    }
    uint64_t d_eff64 = (uint64_t)p->dim * (uint64_t)delay_l;
    if (d_eff64 > BM_TS_MAX_DMD_DIM) return BM_ERR_RANGE;
    uint32_t d_eff = (uint32_t)d_eff64;
    uint32_t m_cols = p->len - delay_l;
    uint32_t max_r = d_eff < m_cols ? d_eff : m_cols;
    if (max_r > BM_TS_MAX_DMD_RANK) max_r = BM_TS_MAX_DMD_RANK;
    if (p->rank == 0u || p->rank > max_r) return BM_ERR_RANGE;
    if (p->horizon > 4096u) return BM_ERR_RANGE;
    uint64_t bytes = 0ull;
    if (mul_u64_ovf(p->batch, (uint64_t)p->dim * p->len * 4ull, &bytes) ||
        bytes > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    if (p->horizon > 0u) {
        if (mul_u64_ovf(p->batch, (uint64_t)p->dim * p->horizon * 4ull,
                        &bytes) ||
            bytes > (uint64_t)UINT32_MAX) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

bm_status bm_ts_ets_params_check(const bm_ts_ets_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->alpha) || !isfinite(p->beta) || !isfinite(p->gamma) ||
        !isfinite(p->phi)) {
        return BM_ERR_NONFINITE;
    }
    if (p->flags != 0u || p->threads > BM_TS_MAX_THREADS) return BM_ERR_RANGE;
    if (p->model < BM_TS_ETS_ANN || p->model > BM_TS_ETS_AAdM) {
        return BM_ERR_RANGE;
    }
    if (p->optimize > 1u || p->grid_size > BM_TS_MAX_ETS_GRID ||
        p->nm_iters > BM_TS_MAX_ETS_NM_ITERS) {
        return BM_ERR_RANGE;
    }
    int is_seasonal = (p->model >= BM_TS_ETS_AAA);
    uint32_t m = p->season_len == 0u ? (is_seasonal ? 0u : 1u) : p->season_len;
    if (is_seasonal) {
        if (m < 2u || m > BM_TS_MAX_ETS_SEASON) return BM_ERR_RANGE;
    } else {
        if (m != 1u) return BM_ERR_RANGE;
    }
    uint32_t min_len = is_seasonal ? (2u * m) : 4u;
    if (p->batch == 0u || p->len < min_len || p->len > BM_TS_MAX_SERIES_LEN ||
        p->horizon > 4096u) {
        return BM_ERR_RANGE;
    }
    if (p->optimize == 0u) {
        if (p->alpha <= 0.0f || p->alpha >= 1.0f) return BM_ERR_RANGE;
        if (p->beta < 0.0f || p->beta > p->alpha) return BM_ERR_RANGE;
        if (p->gamma < 0.0f || p->gamma > 1.0f - p->alpha + 1e-6f) {
            return BM_ERR_RANGE;
        }
        float phi = p->phi == 0.0f ? 1.0f : p->phi;
        if (phi <= 0.0f || phi > 1.0f) return BM_ERR_RANGE;
    }
    uint64_t bytes = 0ull;
    if (mul_u64_ovf(p->batch, (uint64_t)p->len * 4ull, &bytes) ||
        bytes > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    if (p->horizon > 0u) {
        if (mul_u64_ovf(p->batch, (uint64_t)p->horizon * 4ull, &bytes) ||
            bytes > (uint64_t)UINT32_MAX) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

bm_status bm_ts_acf_stl_params_check(const bm_ts_acf_stl_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u || p->threads > BM_TS_MAX_THREADS) return BM_ERR_RANGE;
    if (p->unbiased > 1u || p->loess_degree > BM_TS_MAX_STL_DEGREE ||
        p->inner_iters > BM_TS_MAX_STL_ITERS ||
        p->outer_iters > BM_TS_MAX_STL_ITERS) {
        return BM_ERR_RANGE;
    }
    if (p->batch == 0u || p->len < 4u || p->len > BM_TS_MAX_SERIES_LEN) {
        return BM_ERR_RANGE;
    }
    if (p->max_lag >= p->len) return BM_ERR_RANGE;
    if (p->period >= 2u && p->len < 2u * p->period) return BM_ERR_RANGE;
    if (p->trend_window != 0u &&
        (p->trend_window < 3u || (p->trend_window & 1u) == 0u)) {
        return BM_ERR_RANGE;
    }
    if (p->seasonal_window != 0u &&
        (p->seasonal_window < 3u || (p->seasonal_window & 1u) == 0u)) {
        return BM_ERR_RANGE;
    }
    uint64_t bytes = 0ull;
    if (mul_u64_ovf(p->batch, (uint64_t)p->len * 4ull, &bytes) ||
        bytes > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    uint64_t ccf_len = 2ull * (uint64_t)p->max_lag + 1ull;
    if (mul_u64_ovf(p->batch, ccf_len * 4ull, &bytes) ||
        bytes > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 1. Exact Z-Normalized Matrix Profile (SCAMP / STOMP Self-Join & AB-Join)
// ---------------------------------------------------------------------------

static inline double mp_exact_centered_dist(const float *a, uint32_t i,
                                            double mu_a, double sig_a,
                                            int flat_a, const float *b,
                                            uint32_t j, double mu_b,
                                            double sig_b, int flat_b,
                                            uint32_t m)
{
    if (flat_a && flat_b) return 0.0;
    if (flat_a || flat_b) return sqrt((double)m);
    double acc = 0.0;
    for (uint32_t k = 0u; k < m; k++) {
        double za = ((double)a[i + k] - mu_a) / sig_a;
        double zb = ((double)b[j + k] - mu_b) / sig_b;
        double d = za - zb;
        acc += d * d;
    }
    return sqrt(acc);
}

static void mp_precompute_stats(const float *x, uint32_t n, uint32_t m,
                                double *mu_out, double *sig_out,
                                double *inv_norm_out, double *df_out,
                                double *dg_out, uint8_t *flat_out,
                                double *scale_out, double *gmean_out)
{
    const uint32_t L = n - m + 1u;
    double gmean = 0.0;
    for (uint32_t i = 0u; i < n; i++) gmean += (double)x[i];
    gmean /= (double)n;
    double max_abs = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double a = fabs((double)x[i] - gmean);
        if (a > max_abs) max_abs = a;
    }
    int exp_max = 0;
    double scale = 1.0;
    if (max_abs > 0.0) {
        (void)frexp(max_abs, &exp_max);
        scale = ldexp(1.0, -exp_max);
    }
    *scale_out = scale;
    *gmean_out = gmean;

    // Exact compensated sliding mean & centered Welford/direct variance
    double s1 = 0.0;
    for (uint32_t k = 0u; k < m; k++) s1 += ((double)x[k] - gmean) * scale;
    for (uint32_t i = 0u; i < L; i++) {
        if (i > 0u) {
            s1 += ((double)x[i + m - 1u] - (double)x[i - 1u]) * scale;
        }
        double mu_s = s1 / (double)m;
        double mu_raw = gmean + mu_s / scale;
        mu_out[i] = mu_raw;
        double ss = 0.0;
        for (uint32_t k = 0u; k < m; k++) {
            double d = ((double)x[i + k] - gmean) * scale - mu_s;
            ss += d * d;
        }
        double sig_s = sqrt(ss / (double)m);
        double sig_raw = sig_s / scale;
        sig_out[i] = sig_raw;
        // Scale-invariant flat/constant subsequence detection
        int is_flat = (ss <= 0.0 || sig_raw <= 1e-7 * fabs(mu_raw));
        flat_out[i] = (uint8_t)is_flat;
        inv_norm_out[i] = is_flat ? 0.0 : (1.0 / sqrt(ss));
    }
    for (uint32_t i = 0u; i + 1u < L; i++) {
        double x0 = ((double)x[i] - gmean) * scale;
        double x1 = ((double)x[i + m] - gmean) * scale;
        double m0 = (mu_out[i] - gmean) * scale;
        double m1 = (mu_out[i + 1u] - gmean) * scale;
        df_out[i] = 0.5 * (x1 - x0);
        dg_out[i] = (x1 - m1) + (x0 - m0);
    }
    if (L > 0u) {
        df_out[L - 1u] = 0.0;
        dg_out[L - 1u] = 0.0;
    }
}

typedef struct mp_diag_job {
    const float *a;
    const float *b;
    const double *mu_a, *mu_b;
    const double *sig_a, *sig_b;
    const double *inv_a, *inv_b;
    const double *df_a, *dg_a;
    const double *df_b, *dg_b;
    const uint8_t *flat_a, *flat_b;
    double scale_a, gmean_a;
    double scale_b, gmean_b;
    uint32_t la, lb, m, excl;
    int self_join;
    uint32_t n_parts;
    double *part_lcorr;
    uint32_t *part_lidx;
    double *part_rcorr;
    uint32_t *part_ridx;
} mp_diag_job;

static inline void mp_upd(double c, uint32_t j, double *bc, uint32_t *bi)
{
    if (c > *bc || (c == *bc && j < *bi)) {
        *bc = c;
        *bi = j;
    }
}

static void mp_diag_worker(void *v, uint32_t pid)
{
    mp_diag_job *J = (mp_diag_job *)v;
    const uint32_t la = J->la, lb = J->lb, m = J->m;
    double *lc = J->part_lcorr + (size_t)pid * la;
    uint32_t *li = J->part_lidx + (size_t)pid * la;
    double *rc = J->part_rcorr + (size_t)pid * la;
    uint32_t *ri = J->part_ridx + (size_t)pid * la;
    for (uint32_t i = 0u; i < la; i++) {
        lc[i] = -2.0;
        li[i] = UINT32_MAX;
        rc[i] = -2.0;
        ri[i] = UINT32_MAX;
    }

    if (J->self_join) {
        const uint32_t d_start = J->excl + 1u;
        const uint32_t d_end = la;
        for (uint32_t d = d_start + pid; d < d_end; d += J->n_parts) {
            uint32_t steps = la - d;
            double cov = 0.0;
            // Exact initial centered covariance on diagonal d at i = 0
            double ma0 = (J->mu_a[0] - J->gmean_a) * J->scale_a;
            double mb0 = (J->mu_b[d] - J->gmean_b) * J->scale_b;
            for (uint32_t k = 0u; k < m; k++) {
                double xa = ((double)J->a[k] - J->gmean_a) * J->scale_a - ma0;
                double xb = ((double)J->b[d + k] - J->gmean_b) * J->scale_b - mb0;
                cov += xa * xb;
            }
            for (uint32_t i = 0u; i < steps; i++) {
                uint32_t j = i + d;
                if (i > 0u) {
                    if ((i & 1023u) == 0u) {
                        cov = 0.0;
                        double mai = (J->mu_a[i] - J->gmean_a) * J->scale_a;
                        double mbj = (J->mu_b[j] - J->gmean_b) * J->scale_b;
                        for (uint32_t k = 0u; k < m; k++) {
                            double xa = ((double)J->a[i + k] - J->gmean_a) *
                                            J->scale_a -
                                        mai;
                            double xb = ((double)J->b[j + k] - J->gmean_b) *
                                            J->scale_b -
                                        mbj;
                            cov += xa * xb;
                        }
                    } else {
                        cov += J->df_a[i - 1u] * J->dg_b[j - 1u] +
                               J->dg_a[i - 1u] * J->df_b[j - 1u];
                    }
                }
                double c;
                if (J->flat_a[i] || J->flat_b[j]) {
                    c = (J->flat_a[i] && J->flat_b[j]) ? 1.0 : 0.5;
                } else {
                    c = cov * J->inv_a[i] * J->inv_b[j];
                    if (c > 1.0) c = 1.0;
                    if (c < -1.0) c = -1.0;
                    if (c >= 0.99999) {
                        double ed = mp_exact_centered_dist(
                            J->a, i, J->mu_a[i], J->sig_a[i], 0, J->b, j,
                            J->mu_b[j], J->sig_b[j], 0, m);
                        c = 1.0 - (ed * ed) / (2.0 * (double)m);
                        if (c > 1.0) c = 1.0;
                    }
                }
                mp_upd(c, j, &rc[i], &ri[i]);
                mp_upd(c, i, &lc[j], &li[j]);
            }
        }
        return;
    }

    // AB-join: all diagonals d in [-(la-1), +(lb-1)]
    const int64_t d_min = -((int64_t)la - 1);
    const int64_t d_max = (int64_t)lb - 1;
    const uint64_t n_diags = (uint64_t)(d_max - d_min + 1);
    for (uint64_t dk = pid; dk < n_diags; dk += J->n_parts) {
        int64_t d = d_min + (int64_t)dk;
        uint32_t i0 = (d < 0) ? (uint32_t)(-d) : 0u;
        uint32_t j0 = (d > 0) ? (uint32_t)d : 0u;
        uint32_t steps = (la - i0 < lb - j0) ? (la - i0) : (lb - j0);
        double cov = 0.0;
        for (uint32_t s = 0u; s < steps; s++) {
            uint32_t i = i0 + s, j = j0 + s;
            if (s == 0u || (s & 1023u) == 0u) {
                cov = 0.0;
                double mai = (J->mu_a[i] - J->gmean_a) * J->scale_a;
                double mbj = (J->mu_b[j] - J->gmean_b) * J->scale_b;
                for (uint32_t k = 0u; k < m; k++) {
                    double xa = ((double)J->a[i + k] - J->gmean_a) *
                                    J->scale_a -
                                mai;
                    double xb = ((double)J->b[j + k] - J->gmean_b) *
                                    J->scale_b -
                                mbj;
                    cov += xa * xb;
                }
            } else {
                cov += J->df_a[i - 1u] * J->dg_b[j - 1u] +
                       J->dg_a[i - 1u] * J->df_b[j - 1u];
            }
            double c;
            if (J->flat_a[i] || J->flat_b[j]) {
                c = (J->flat_a[i] && J->flat_b[j]) ? 1.0 : 0.5;
            } else {
                c = cov * J->inv_a[i] * J->inv_b[j];
                if (c > 1.0) c = 1.0;
                if (c < -1.0) c = -1.0;
                if (c >= 0.99999) {
                    double ed = mp_exact_centered_dist(
                        J->a, i, J->mu_a[i], J->sig_a[i], 0, J->b, j,
                        J->mu_b[j], J->sig_b[j], 0, m);
                    c = 1.0 - (ed * ed) / (2.0 * (double)m);
                    if (c > 1.0) c = 1.0;
                }
            }
            if (j < i) mp_upd(c, j, &lc[i], &li[i]);
            else mp_upd(c, j, &rc[i], &ri[i]);
        }
    }
}

static bm_status mp_one_series(const float *a, const float *b, float *prof_out,
                               uint32_t *idx_out, float *left_out,
                               float *right_out, uint32_t na, uint32_t nb,
                               uint32_t m, uint32_t excl, int self_join,
                               uint32_t threads, ts_ssq_d *ssq_out,
                               double *motif_min_out)
{
    const uint32_t la = na - m + 1u;
    const uint32_t lb = nb - m + 1u;
    const float max_d = 2.0f * sqrtf((float)m);

    uint32_t n_parts =
        resolve_threads(threads, self_join ? (la - excl) : (la + lb - 1u), 16u);
    if (la < 256u) n_parts = 1u;

    size_t st_a_bytes = (size_t)la * (5u * sizeof(double) + 1u);
    size_t st_b_bytes = self_join ? 0u : (size_t)lb * (5u * sizeof(double) + 1u);
    size_t part_bytes = (size_t)n_parts * (size_t)la *
                        (2u * sizeof(double) + 2u * sizeof(uint32_t));
    size_t total_ws = st_a_bytes + st_b_bytes + part_bytes + 128u;
    int slot = -1;
    uint8_t *ws = (uint8_t *)ts_scratch_alloc(total_ws, &slot);
    if (ws == NULL) return BM_ERR_MEMORY;

    uint8_t *cur = ws;
    double *mu_a = (double *)cur; cur += (size_t)la * sizeof(double);
    double *sig_a = (double *)cur; cur += (size_t)la * sizeof(double);
    double *inv_a = (double *)cur; cur += (size_t)la * sizeof(double);
    double *df_a = (double *)cur; cur += (size_t)la * sizeof(double);
    double *dg_a = (double *)cur; cur += (size_t)la * sizeof(double);

    double *mu_b = mu_a, *sig_b = sig_a, *inv_b = inv_a, *df_b = df_a, *dg_b = dg_a;
    if (!self_join) {
        mu_b = (double *)cur; cur += (size_t)lb * sizeof(double);
        sig_b = (double *)cur; cur += (size_t)lb * sizeof(double);
        inv_b = (double *)cur; cur += (size_t)lb * sizeof(double);
        df_b = (double *)cur; cur += (size_t)lb * sizeof(double);
        dg_b = (double *)cur; cur += (size_t)lb * sizeof(double);
    }

    double *part_lcorr = (double *)cur;
    cur += (size_t)n_parts * la * sizeof(double);
    double *part_rcorr = (double *)cur;
    cur += (size_t)n_parts * la * sizeof(double);
    uint32_t *part_lidx = (uint32_t *)cur;
    cur += (size_t)n_parts * la * sizeof(uint32_t);
    uint32_t *part_ridx = (uint32_t *)cur;
    cur += (size_t)n_parts * la * sizeof(uint32_t);
    uint8_t *flat_a = cur; cur += la;
    uint8_t *flat_b = self_join ? flat_a : cur;

    double scale_a = 1.0, gmean_a = 0.0, scale_b = 1.0, gmean_b = 0.0;
    mp_precompute_stats(a, na, m, mu_a, sig_a, inv_a, df_a, dg_a, flat_a,
                        &scale_a, &gmean_a);
    if (self_join) {
        scale_b = scale_a;
        gmean_b = gmean_a;
    } else {
        mp_precompute_stats(b, nb, m, mu_b, sig_b, inv_b, df_b, dg_b, flat_b,
                            &scale_b, &gmean_b);
    }

    mp_diag_job job = {
        a, self_join ? a : b, mu_a, mu_b, sig_a, sig_b, inv_a, inv_b,
        df_a, dg_a, df_b, dg_b, flat_a, flat_b, scale_a, gmean_a, scale_b,
        gmean_b, la, lb, m, excl, self_join, n_parts, part_lcorr, part_lidx,
        part_rcorr, part_ridx
    };
    if (n_parts > 1u) {
        bm_sme_pool_run(mp_diag_worker, &job, n_parts);
    } else {
        mp_diag_worker(&job, 0u);
    }

    const float *b_src = self_join ? a : b;
    double local_min = DBL_MAX;
    for (uint32_t i = 0u; i < la; i++) {
        double blc = -2.0, brc = -2.0;
        uint32_t bli = UINT32_MAX, bri = UINT32_MAX;
        for (uint32_t p = 0u; p < n_parts; p++) {
            size_t off = (size_t)p * la + i;
            if (part_lidx[off] != UINT32_MAX) {
                mp_upd(part_lcorr[off], part_lidx[off], &blc, &bli);
            }
            if (part_ridx[off] != UINT32_MAX) {
                mp_upd(part_rcorr[off], part_ridx[off], &brc, &bri);
            }
        }
        double bc = blc;
        uint32_t bi = bli;
        if (bri != UINT32_MAX) mp_upd(brc, bri, &bc, &bi);

        float d_main = max_d;
        if (bi != UINT32_MAX) {
            d_main = (float)mp_exact_centered_dist(
                a, i, mu_a[i], sig_a[i], flat_a[i], b_src, bi, mu_b[bi],
                sig_b[bi], flat_b[bi], m);
        }
        prof_out[i] = d_main;
        idx_out[i] = bi;
        if (ssq_out != NULL) ssq_add_d(ssq_out, (double)d_main);
        if ((double)d_main < local_min) local_min = (double)d_main;

        if (left_out != NULL) {
            left_out[i] = (bli != UINT32_MAX)
                              ? (float)mp_exact_centered_dist(
                                    a, i, mu_a[i], sig_a[i], flat_a[i], b_src,
                                    bli, mu_b[bli], sig_b[bli], flat_b[bli], m)
                              : max_d;
        }
        if (right_out != NULL) {
            right_out[i] = (bri != UINT32_MAX)
                               ? (float)mp_exact_centered_dist(
                                     a, i, mu_a[i], sig_a[i], flat_a[i], b_src,
                                     bri, mu_b[bri], sig_b[bri], flat_b[bri], m)
                               : max_d;
        }
    }
    if (motif_min_out != NULL) {
        *motif_min_out = (local_min < DBL_MAX) ? local_min : (double)max_d;
    }
    ts_scratch_free(ws, slot);
    return BM_OK;
}

typedef struct mp_batch_job {
    const float *series_a;
    const float *series_b;
    float *profile_out;
    uint32_t *index_out;
    float *left_out;
    float *right_out;
    uint32_t b0, b1;
    uint32_t na, nb, m, excl;
    int self_join;
    uint32_t n_parts;
    _Atomic uint32_t status_flags;
    ts_ssq_d ssq[BM_SME_MAX_THREADS];
    double min_d[BM_SME_MAX_THREADS];
} mp_batch_job;

static void mp_batch_worker(void *v, uint32_t pid)
{
    mp_batch_job *J = (mp_batch_job *)v;
    const uint32_t la = J->na - J->m + 1u;
    ts_ssq_d acc = {0.0, 0.0, 0.0};
    double lmin = DBL_MAX;
    for (uint32_t b = J->b0 + pid; b < J->b1; b += J->n_parts) {
        const float *sa = J->series_a + (size_t)b * J->na;
        const float *sb =
            J->self_join ? NULL : (J->series_b + (size_t)b * J->nb);
        uint32_t sf = scan_f32_finite(sa, J->na);
        if (!J->self_join) sf |= scan_f32_finite(sb, J->nb);
        if (sf != 0u) {
            atomic_fetch_or(&J->status_flags, sf);
            continue;
        }
        double bm_min = DBL_MAX;
        bm_status st = mp_one_series(
            sa, sb, J->profile_out + (size_t)b * la,
            J->index_out + (size_t)b * la,
            J->left_out != NULL ? (J->left_out + (size_t)b * la) : NULL,
            J->right_out != NULL ? (J->right_out + (size_t)b * la) : NULL,
            J->na, J->nb, J->m, J->excl, J->self_join, 1u, &acc, &bm_min);
        if (st == BM_ERR_MEMORY) {
            atomic_fetch_or(&J->status_flags, TS_ST_MEMORY);
        } else if (bm_min < lmin) {
            lmin = bm_min;
        }
    }
    J->ssq[pid] = acc;
    J->min_d[pid] = lmin;
}

TS_HIDDEN bm_status bm_ts_cpu_mp_range(
    const float *series_a, const float *series_b, float *profile_out,
    uint32_t *index_out, float *left_profile_out, float *right_profile_out,
    const bm_ts_mp_params *params, uint32_t b0, uint32_t b1,
    double *motif_min_out, double *ssq_sc_out, double *ssq_ss_out,
    double *peak_out)
{
    if (b0 >= b1) return BM_OK;
    const int self_join = (series_b == NULL);
    const uint32_t na = params->len_a;
    const uint32_t nb = self_join ? na : (params->len_b == 0u ? na : params->len_b);
    const uint32_t m = params->window;
    const uint32_t excl =
        self_join ? (((params->flags & BM_TS_MP_FLAG_EXACT_EXCL) != 0u ||
                      params->excl_zone != 0u)
                         ? params->excl_zone
                         : (m / 4u))
                  : 0u;
    const uint32_t span = b1 - b0;

    if (span == 1u) {
        const float *sa = series_a + (size_t)b0 * na;
        const float *sb = self_join ? NULL : (series_b + (size_t)b0 * nb);
        uint32_t sf = scan_f32_finite(sa, na);
        if (!self_join) sf |= scan_f32_finite(sb, nb);
        if (sf != 0u) return flags_to_status(sf);
        const uint32_t la = na - m + 1u;
        ts_ssq_d acc = {0.0, 0.0, 0.0};
        double lmin = DBL_MAX;
        bm_status st = mp_one_series(
            sa, sb, profile_out + (size_t)b0 * la,
            index_out + (size_t)b0 * la,
            left_profile_out != NULL ? (left_profile_out + (size_t)b0 * la)
                                     : NULL,
            right_profile_out != NULL ? (right_profile_out + (size_t)b0 * la)
                                      : NULL,
            na, nb, m, excl, self_join, params->threads, &acc, &lmin);
        if (st != BM_OK) return st;
        if (motif_min_out != NULL) *motif_min_out = lmin;
        if (ssq_sc_out != NULL) *ssq_sc_out = acc.sc;
        if (ssq_ss_out != NULL) *ssq_ss_out = acc.ss;
        if (peak_out != NULL) *peak_out = acc.peak;
        return BM_OK;
    }

    uint32_t n_parts = resolve_threads(params->threads, span, 1u);
    mp_batch_job job;
    memset(&job, 0, sizeof job);
    job.series_a = series_a;
    job.series_b = series_b;
    job.profile_out = profile_out;
    job.index_out = index_out;
    job.left_out = left_profile_out;
    job.right_out = right_profile_out;
    job.b0 = b0;
    job.b1 = b1;
    job.na = na;
    job.nb = nb;
    job.m = m;
    job.excl = excl;
    job.self_join = self_join;
    job.n_parts = n_parts;
    atomic_init(&job.status_flags, 0u);
    for (uint32_t i = 0u; i < n_parts; i++) job.min_d[i] = DBL_MAX;

    if (n_parts > 1u) bm_sme_pool_run(mp_batch_worker, &job, n_parts);
    else mp_batch_worker(&job, 0u);

    uint32_t sf = atomic_load(&job.status_flags);
    if (sf != 0u) return flags_to_status(sf);

    ts_ssq_d merged = {0.0, 0.0, 0.0};
    double gmin = DBL_MAX;
    for (uint32_t i = 0u; i < n_parts; i++) {
        ssq_merge_d(&merged, &job.ssq[i]);
        if (job.min_d[i] < gmin) gmin = job.min_d[i];
    }
    if (motif_min_out != NULL) *motif_min_out = gmin;
    if (ssq_sc_out != NULL) *ssq_sc_out = merged.sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = merged.ss;
    if (peak_out != NULL) *peak_out = merged.peak;
    return BM_OK;
}

bm_status bm_cpu_ts_matrix_profile_f32(
    const float *series_a, const float *series_b, float *profile_out,
    uint32_t *index_out, float *left_profile_out, float *right_profile_out,
    const bm_ts_mp_params *params, bm_ts_info *info)
{
    bm_status st = bm_ts_mp_params_check(params);
    if (st != BM_OK) return st;
    if (series_a == NULL || profile_out == NULL || index_out == NULL) {
        return BM_ERR_ARG;
    }
    if (series_b == NULL && params->len_b != 0u && params->len_b != params->len_a) {
        return BM_ERR_RANGE;
    }
    const uint32_t B = params->batch;
    const uint32_t na = params->len_a;
    const uint32_t nb =
        (series_b == NULL) ? na : (params->len_b == 0u ? na : params->len_b);
    const uint32_t la = na - params->window + 1u;

    const size_t a_bytes = (size_t)B * na * sizeof(float);
    const size_t b_bytes = (series_b != NULL) ? (size_t)B * nb * sizeof(float) : 0u;
    const size_t out_bytes = (size_t)B * la * sizeof(float);
    const ts_ptr_range outs[4] = {
        {profile_out, out_bytes},
        {index_out, out_bytes},
        {left_profile_out, left_profile_out != NULL ? out_bytes : 0u},
        {right_profile_out, right_profile_out != NULL ? out_bytes : 0u},
    };
    const ts_ptr_range ins[2] = {
        {series_a, a_bytes},
        {series_b, b_bytes},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;

    double mmin = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_ts_cpu_mp_range(series_a, series_b, profile_out, index_out,
                            left_profile_out, right_profile_out, params, 0u, B,
                            &mmin, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->aux_count = la;
        info->total_value = mmin;
        ts_ssq_d a = {sc, ss, pk};
        info->output_rms = ssq_rms_d(&a, (uint64_t)B * la);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 2. Batched Exact PELT Multi-Changepoint Detection (Delayed-Prune Exactness)
// ---------------------------------------------------------------------------

static inline double pelt_seg_cost(bm_ts_pelt_cost model, double s1, double s2,
                                   uint32_t seg_n, double vfloor)
{
    double dn = (double)seg_n;
    if (model == BM_TS_PELT_L2) {
        double c = s2 - (s1 * s1) / dn;
        return c > 0.0 ? c : 0.0;
    }
    if (model == BM_TS_PELT_GAUSSIAN) {
        double sse = s2 - (s1 * s1) / dn;
        if (sse < 0.0) sse = 0.0;
        double var = sse / dn;
        return dn * log(var + vfloor);
    }
    // BM_TS_PELT_POISSON: 2 * S * (1 - log(S / n)), 0*log(0) = 0
    if (s1 <= 0.0) return 0.0;
    return 2.0 * s1 * (1.0 - log(s1 / dn));
}

static bm_status pelt_one_series(const float *y, uint32_t n,
                                 bm_ts_pelt_cost model, uint32_t min_seg,
                                 uint32_t max_cps, double beta, double vfloor,
                                 uint32_t *cp_out, uint32_t *n_cp_out,
                                 float *cost_out, double *cost_d_out,
                                 uint32_t *ncp_stat_out)
{
    // Strict NONFINITE > RANGE scan over the entire series
    uint32_t sf = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        float v = y[i];
        if (!isfinite(v)) sf |= TS_ST_NONFINITE;
        else if (model == BM_TS_PELT_POISSON && v < 0.0f) sf |= TS_ST_RANGE;
    }
    if (sf != 0u) return flags_to_status(sf);

    size_t ws_bytes = (size_t)(n + 1u) * (3u * sizeof(double) + 3u * sizeof(uint32_t)) +
                      (size_t)(n + 1u) * sizeof(double) + 128u;
    int slot = -1;
    uint8_t *ws = (uint8_t *)ts_scratch_alloc(ws_bytes, &slot);
    if (ws == NULL) return BM_ERR_MEMORY;

    uint8_t *cur = ws;
    double *pfx1 = (double *)cur; cur += (size_t)(n + 1u) * sizeof(double);
    double *pfx2 = (double *)cur; cur += (size_t)(n + 1u) * sizeof(double);
    double *F = (double *)cur; cur += (size_t)(n + 1u) * sizeof(double);
    double *cand_val = (double *)cur; cur += (size_t)(n + 1u) * sizeof(double);
    uint32_t *prev = (uint32_t *)cur; cur += (size_t)(n + 1u) * sizeof(uint32_t);
    uint32_t *act = (uint32_t *)cur; cur += (size_t)(n + 1u) * sizeof(uint32_t);
    uint32_t *kill = (uint32_t *)cur;

    // Mean-center L2 and Gaussian series for catastrophic-cancellation immunity
    double shift = 0.0;
    if (model != BM_TS_PELT_POISSON) {
        for (uint32_t i = 0u; i < n; i++) shift += (double)y[i];
        shift /= (double)n;
    }
    pfx1[0] = 0.0;
    pfx2[0] = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double d = (double)y[i] - shift;
        pfx1[i + 1u] = pfx1[i] + d;
        pfx2[i + 1u] = pfx2[i] + d * d;
    }

    F[0] = -beta;
    prev[0] = 0u;
    for (uint32_t t = 1u; t < min_seg; t++) {
        F[t] = DBL_MAX;
        prev[t] = 0u;
    }

    uint32_t n_act = 1u;
    act[0] = 0u;
    kill[0] = n + 2u;

    for (uint32_t t = min_seg; t <= n; t++) {
        if (t >= 2u * min_seg) {
            uint32_t s_new = t - min_seg;
            if (F[s_new] < 0.5 * DBL_MAX) {
                act[n_act] = s_new;
                kill[n_act] = n + 2u;
                n_act++;
            }
        }
        const double p1t = pfx1[t];
        const double p2t = pfx2[t];
        double best_v = DBL_MAX;
        uint32_t best_s = 0u;

        // Vectorized NEON fast path for L2 cost over active candidates
        uint32_t k = 0u;
        if (model == BM_TS_PELT_L2) {
            const float64x2_t vp1t = vdupq_n_f64(p1t);
            const float64x2_t vp2t = vdupq_n_f64(p2t);
            const float64x2_t vzero = vdupq_n_f64(0.0);
            for (; k + 2u <= n_act; k += 2u) {
                uint32_t s0 = act[k], s1 = act[k + 1u];
                double d1_arr[2] = {pfx1[s0], pfx1[s1]};
                double d2_arr[2] = {pfx2[s0], pfx2[s1]};
                double f_arr[2] = {F[s0], F[s1]};
                double dn_arr[2] = {(double)(t - s0), (double)(t - s1)};
                float64x2_t ds1 = vsubq_f64(vp1t, vld1q_f64(d1_arr));
                float64x2_t ds2 = vsubq_f64(vp2t, vld1q_f64(d2_arr));
                float64x2_t vdn = vld1q_f64(dn_arr);
                float64x2_t seg = vmaxq_f64(
                    vsubq_f64(ds2, vdivq_f64(vmulq_f64(ds1, ds1), vdn)), vzero);
                float64x2_t tot = vaddq_f64(vld1q_f64(f_arr), seg);
                double res[2];
                vst1q_f64(res, tot);
                cand_val[k] = res[0];
                cand_val[k + 1u] = res[1];
                if (res[0] < best_v || (res[0] == best_v && s0 < best_s)) {
                    best_v = res[0];
                    best_s = s0;
                }
                if (res[1] < best_v || (res[1] == best_v && s1 < best_s)) {
                    best_v = res[1];
                    best_s = s1;
                }
            }
        }
        for (; k < n_act; k++) {
            uint32_t s = act[k];
            double c = pelt_seg_cost(model, p1t - pfx1[s], p2t - pfx2[s],
                                     t - s, vfloor);
            double v = F[s] + c;
            cand_val[k] = v;
            if (v < best_v || (v == best_v && s < best_s)) {
                best_v = v;
                best_s = s;
            }
        }

        const double ft = best_v + beta;
        F[t] = ft;
        prev[t] = best_s;

        // Exact delayed-prune Killick-Fearnhead-Eckley test (K = 0 for all 3 models).
        // A candidate dominated at t is strictly dominated for every T >= t + min_seg.
        const double prune_thresh = ft + 1e-9 * (1.0 + fabs(ft));
        const uint32_t next_t = t + 1u;
        const uint32_t kill_t = t + min_seg;
        uint32_t wr = 0u;
        for (uint32_t j = 0u; j < n_act; j++) {
            uint32_t kt = kill[j];
            if (cand_val[j] >= prune_thresh && kill_t < kt) kt = kill_t;
            if (kt > next_t) {
                act[wr] = act[j];
                kill[wr] = kt;
                wr++;
            }
        }
        n_act = wr;
    }

    // Backtrack changepoints in reverse, then emit ascending
    uint32_t cnt = 0u;
    uint32_t cur_t = n;
    while (cur_t > 0u) {
        uint32_t p = prev[cur_t];
        if (p == 0u) break;
        act[cnt++] = p;
        cur_t = p;
    }
    if (cp_out != NULL && cnt > max_cps) {
        ts_scratch_free(ws, slot);
        return BM_ERR_RANGE;
    }
    if (n_cp_out != NULL) *n_cp_out = cnt;
    if (cp_out != NULL) {
        for (uint32_t i = 0u; i < cnt; i++) {
            cp_out[i] = act[cnt - 1u - i];
        }
        for (uint32_t i = cnt; i < max_cps; i++) cp_out[i] = 0u;
    }
    double final_cost = F[n];
    if (!isfinite(final_cost) || !isfinite((float)final_cost)) {
        ts_scratch_free(ws, slot);
        return BM_ERR_RANGE;
    }
    if (cost_out != NULL) *cost_out = (float)final_cost;
    if (cost_d_out != NULL) *cost_d_out = final_cost;
    if (ncp_stat_out != NULL) *ncp_stat_out = cnt;
    ts_scratch_free(ws, slot);
    return BM_OK;
}

typedef struct pelt_job {
    const float *series;
    uint32_t *cp_out;
    uint32_t *n_cp_out;
    float *cost_out;
    const bm_ts_pelt_params *p;
    uint32_t b0, b1, n_parts;
    double vfloor;
    _Atomic uint32_t status_flags;
    double tot_cost[BM_SME_MAX_THREADS];
    uint64_t tot_cps[BM_SME_MAX_THREADS];
    ts_ssq_d ssq[BM_SME_MAX_THREADS];
} pelt_job;

static void pelt_worker(void *v, uint32_t pid)
{
    pelt_job *J = (pelt_job *)v;
    const bm_ts_pelt_params *p = J->p;
    const uint32_t n = p->len;
    const uint32_t mc = p->max_cps;
    double sum_c = 0.0;
    uint64_t sum_k = 0ull;
    ts_ssq_d acc = {0.0, 0.0, 0.0};

    for (uint32_t b = J->b0 + pid; b < J->b1; b += J->n_parts) {
        double cd = 0.0;
        uint32_t kc = 0u;
        bm_status st = pelt_one_series(
            J->series + (size_t)b * n, n, p->cost, p->min_seg_len, mc,
            (double)p->penalty, J->vfloor,
            J->cp_out != NULL ? (J->cp_out + (size_t)b * mc) : NULL,
            J->n_cp_out + b,
            J->cost_out != NULL ? (J->cost_out + b) : NULL, &cd, &kc);
        if (st == BM_ERR_NONFINITE) {
            atomic_fetch_or(&J->status_flags, TS_ST_NONFINITE);
        } else if (st == BM_ERR_RANGE) {
            atomic_fetch_or(&J->status_flags, TS_ST_RANGE);
        } else if (st == BM_ERR_MEMORY) {
            atomic_fetch_or(&J->status_flags, TS_ST_MEMORY);
        } else {
            sum_c += cd;
            sum_k += kc;
            ssq_add_d(&acc, cd);
        }
    }
    J->tot_cost[pid] = sum_c;
    J->tot_cps[pid] = sum_k;
    J->ssq[pid] = acc;
}

TS_HIDDEN bm_status bm_ts_cpu_pelt_range(
    const float *series, uint32_t *cp_out, uint32_t *n_cp_out, float *cost_out,
    const bm_ts_pelt_params *params, uint32_t b0, uint32_t b1,
    double *tot_cost_out, uint64_t *tot_cps_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out)
{
    if (b0 >= b1) return BM_OK;
    const uint32_t span = b1 - b0;
    uint32_t n_parts = resolve_threads(params->threads, span, 1u);
    pelt_job job;
    memset(&job, 0, sizeof job);
    job.series = series;
    job.cp_out = cp_out;
    job.n_cp_out = n_cp_out;
    job.cost_out = cost_out;
    job.p = params;
    job.b0 = b0;
    job.b1 = b1;
    job.n_parts = n_parts;
    job.vfloor = params->var_floor > 0.0f ? (double)params->var_floor : 1e-6;
    atomic_init(&job.status_flags, 0u);

    if (n_parts > 1u) bm_sme_pool_run(pelt_worker, &job, n_parts);
    else pelt_worker(&job, 0u);

    uint32_t sf = atomic_load(&job.status_flags);
    if (sf != 0u) return flags_to_status(sf);

    double tc = 0.0;
    uint64_t tk = 0ull;
    ts_ssq_d merged = {0.0, 0.0, 0.0};
    for (uint32_t i = 0u; i < n_parts; i++) {
        tc += job.tot_cost[i];
        tk += job.tot_cps[i];
        ssq_merge_d(&merged, &job.ssq[i]);
    }
    if (tot_cost_out != NULL) *tot_cost_out = tc;
    if (tot_cps_out != NULL) *tot_cps_out = tk;
    if (ssq_sc_out != NULL) *ssq_sc_out = merged.sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = merged.ss;
    if (peak_out != NULL) *peak_out = merged.peak;
    return BM_OK;
}

bm_status bm_cpu_ts_pelt_f32(const float *series, uint32_t *cp_out,
                             uint32_t *n_cp_out, float *cost_out,
                             const bm_ts_pelt_params *params, bm_ts_info *info)
{
    bm_status st = bm_ts_pelt_params_check(params);
    if (st != BM_OK) return st;
    if (series == NULL || n_cp_out == NULL) return BM_ERR_ARG;
    if (cp_out != NULL && params->max_cps == 0u) return BM_ERR_ARG;

    const uint32_t B = params->batch;
    const size_t in_bytes = (size_t)B * params->len * sizeof(float);
    const size_t cp_bytes =
        cp_out != NULL ? (size_t)B * params->max_cps * sizeof(uint32_t) : 0u;
    const size_t b4_bytes = (size_t)B * sizeof(uint32_t);
    const ts_ptr_range outs[3] = {
        {cp_out, cp_bytes},
        {n_cp_out, b4_bytes},
        {cost_out, cost_out != NULL ? b4_bytes : 0u},
    };
    const ts_ptr_range ins[1] = {{series, in_bytes}};
    if (check_cpu_overlaps(outs, 3u, ins, 1u)) return BM_ERR_ARG;

    double tc = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint64_t tk = 0ull;
    st = bm_ts_cpu_pelt_range(series, cp_out, n_cp_out, cost_out, params, 0u, B,
                              &tc, &tk, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->aux_count = (uint32_t)(tk > UINT32_MAX ? UINT32_MAX : tk);
        info->total_value = tc;
        ts_ssq_d a = {sc, ss, pk};
        info->output_rms = ssq_rms_d(&a, B);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Pure-C11 Radix-2 Cooley-Tukey Complex FFT (Zero Apple Frameworks)
// sign = -1 for forward (e^{-i 2pi k n / N}), +1 for inverse (e^{+i 2pi k n / N})
// ---------------------------------------------------------------------------

static void ts_fft_c64(double *re, double *im, uint32_t n, int sign)
{
    if (n <= 1u) return;
    // Bit-reversal permutation
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1u;
        for (; (j & bit) != 0u; bit >>= 1u) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        uint32_t half = len >> 1u;
        double ang = (double)sign * (TS_TWO_PI / (double)len);
        double wlen_r = cos(ang);
        double wlen_i = sin(ang);
        for (uint32_t i = 0u; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            for (uint32_t j = 0u; j < half; j++) {
                uint32_t u = i + j;
                uint32_t v = u + half;
                double vr = re[v] * wr - im[v] * wi;
                double vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
                double nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Unevenly-Sampled Lomb-Scargle Periodogram (Direct + Press-Rybicki FFT)
// ---------------------------------------------------------------------------

static inline double ls_eval_power(double C, double S, double YC, double YS,
                                   double CC, double CS, bm_ts_ls_norm norm)
{
    double SS = 1.0 - CC;
    double hCC = CC, hSS = SS, hCS = CS;
    if (norm == BM_TS_LS_GENERALIZED) {
        hCC -= C * C;
        hSS -= S * S;
        hCS -= C * S;
    }
    double theta = 0.5 * atan2(2.0 * hCS, hCC - hSS);
    double ct = cos(theta), st = sin(theta);
    double lam1 = ct * ct * hCC + 2.0 * ct * st * hCS + st * st * hSS;
    double lam2 = st * st * hCC - 2.0 * ct * st * hCS + ct * ct * hSS;
    double u1 = ct * YC + st * YS;
    double u2 = -st * YC + ct * YS;
    double p = 0.0;
    if (lam1 > 1e-12) p += (u1 * u1) / lam1;
    if (lam2 > 1e-12) p += (u2 * u2) / lam2;
    if (!(p > 0.0)) p = 0.0;
    if (p > 1.0) p = 1.0;
    return p;
}

// Exact Baluev (2008) false-alarm probability upper bound in [0, 1].
static double ls_baluev_fap(double z, uint32_t n, double var_t, double f_max,
                            bm_ts_ls_norm norm)
{
    if (z <= 0.0) return 1.0;
    if (z >= 1.0) return 0.0;
    double nu = (norm == BM_TS_LS_GENERALIZED) ? (double)(n - 3u) : (double)(n - 2u);
    if (nu <= 1.0) return 1.0 - z;
    double one_mz = 1.0 - z;
    double log_ps = 0.5 * nu * log(one_mz);
    double ps = exp(log_ps);
    double t_eff = sqrt(4.0 * TS_PI * (var_t > 0.0 ? var_t : 0.0));
    double W = f_max * t_eff;
    double log_gamma_ratio = lgamma(0.5 * nu) - lgamma(0.5 * (nu - 1.0));
    double tau = 0.0;
    if (W > 0.0) {
        double log_tau = log(W) + log_gamma_ratio + 0.5 * log(z) +
                         0.5 * (nu - 1.0) * log(one_mz);
        tau = (log_tau < -700.0) ? 0.0 : exp(log_tau);
    }
    if (ps >= 1.0) return 1.0;
    // 1 - (1 - ps) * exp(-tau) = -expm1(log1p(-ps) - tau), cancellation-free
    double expo = log1p(-ps) - tau;
    double fap = (expo < -700.0) ? 1.0 : -expm1(expo);
    if (!(fap >= 0.0)) fap = 0.0;
    if (fap > 1.0) fap = 1.0;
    return fap;
}

static int ls_check_uniform_grid(const float *freqs, uint32_t nf,
                                 double *w0_out, double *dw_out)
{
    if (nf < 4u) return 0;
    double w0 = (double)freqs[0];
    double dw = (double)freqs[1] - w0;
    if (!(dw > 0.0) || w0 < 0.0) return 0;
    double tol = 1e-4 * dw;
    for (uint32_t k = 2u; k < nf; k++) {
        double pred = w0 + (double)k * dw;
        if (fabs((double)freqs[k] - pred) > tol * (1.0 + (double)k * 1e-3)) {
            return 0;
        }
    }
    *w0_out = w0;
    *dw_out = dw;
    return 1;
}

// 6-point centered Lagrange extirpolation (Press & Rybicki 1989) onto [0, M-1].
static void ls_extirpolate_c(double u, double vr, double vi, double *re,
                             double *im, uint32_t M)
{
    double u_mod = fmod(u, (double)M);
    if (u_mod < 0.0) u_mod += (double)M;
    const uint32_t mask = M - 1u;
    int64_t j0 = (int64_t)floor(u_mod) - 2;
    double d = u_mod - (double)(j0 + 2); // in [0, 1)
    // Exact check if u_mod is near an integer grid node
    if (fabs(d) < 1e-12) {
        uint32_t idx = (uint32_t)(j0 + 2) & mask;
        re[idx] += vr;
        im[idx] += vi;
        return;
    }
    // 6-pt Lagrange weights on nodes {-2, -1, 0, 1, 2, 3} at x = d
    static const double inv_den[6] = {
        -1.0 / 120.0, 1.0 / 24.0, -1.0 / 12.0,
         1.0 / 12.0, -1.0 / 24.0,  1.0 / 120.0
    };
    double dx[6] = {d + 2.0, d + 1.0, d, d - 1.0, d - 2.0, d - 3.0};
    double prod = dx[0] * dx[1] * dx[2] * dx[3] * dx[4] * dx[5];
    for (int m = 0; m < 6; m++) {
        double w = (prod / dx[m]) * inv_den[m];
        uint32_t idx = (uint32_t)(j0 + m) & mask;
        re[idx] += vr * w;
        im[idx] += vi * w;
    }
}

static bm_status ls_one_series(const float *t_in, const float *y_in,
                               const float *w_in, const float *freqs,
                               uint32_t n, uint32_t nf, bm_ts_ls_norm norm,
                               bm_ts_ls_algo algo, uint32_t oversample,
                               int uniform_ok, double w0, double dw,
                               double f_max, float *p_out, float *pf_out,
                               float *pp_out, float *fap_out, ts_ssq_d *ssq_out)
{
    uint32_t sf = 0u;
    double wsum = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        float ti = t_in[i], yi = y_in[i];
        if (!isfinite(ti) || !isfinite(yi)) sf |= TS_ST_NONFINITE;
        if (w_in != NULL) {
            float wi = w_in[i];
            if (!isfinite(wi)) sf |= TS_ST_NONFINITE;
            else if (wi < 0.0f) sf |= TS_ST_RANGE;
            else wsum += (double)wi;
        }
    }
    if (w_in == NULL) wsum = (double)n;
    else if (!(wsum > 0.0)) sf |= TS_ST_RANGE;
    if (sf != 0u) return flags_to_status(sf);

    int slot = -1;
    double *ws = (double *)ts_scratch_alloc((size_t)n * 3u * sizeof(double) + 64u,
                                            &slot);
    if (ws == NULL) return BM_ERR_MEMORY;
    double *ts = ws;
    double *yn = ws + n;
    double *wn = ws + 2u * n;

    double t_mean = 0.0, y_mean = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double wi = (w_in != NULL ? (double)w_in[i] : 1.0) / wsum;
        wn[i] = wi;
        t_mean += wi * (double)t_in[i];
        y_mean += wi * (double)y_in[i];
    }
    double var_t = 0.0, y_max_abs = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double dt = (double)t_in[i] - t_mean;
        ts[i] = dt;
        var_t += wn[i] * dt * dt;
        double dy = (double)y_in[i] - y_mean;
        yn[i] = dy;
        double ady = fabs(dy);
        if (ady > y_max_abs) y_max_abs = ady;
    }
    // Scale-free variance computation (immune to overflow/FTZ)
    int is_flat = (y_max_abs == 0.0);
    if (!is_flat) {
        double yy_s = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            double r = yn[i] / y_max_abs;
            yy_s += wn[i] * r * r;
        }
        double sig_y = y_max_abs * sqrt(yy_s);
        if (!(sig_y > 0.0) || sig_y <= 1e-14 * fabs(y_mean)) {
            is_flat = 1;
        } else {
            for (uint32_t i = 0u; i < n; i++) yn[i] = yn[i] / sig_y;
        }
    }

    if (is_flat) {
        for (uint32_t k = 0u; k < nf; k++) {
            p_out[k] = 0.0f;
            if (ssq_out != NULL) ssq_add_d(ssq_out, 0.0);
        }
        if (pf_out != NULL) *pf_out = freqs[0];
        if (pp_out != NULL) *pp_out = 0.0f;
        if (fap_out != NULL) *fap_out = 1.0f;
        ts_scratch_free(ws, slot);
        return BM_OK;
    }

    // Decide Press-Rybicki FFT vs direct evaluation
    int use_fft = 0;
    uint32_t M_fft = 0u;
    if (uniform_ok && (algo == BM_TS_LS_ALGO_FFT ||
                       (algo == BM_TS_LS_ALGO_AUTO && nf >= 4096u && n >= 1024u))) {
        uint32_t os = oversample == 0u ? 4u : oversample;
        uint64_t need = (uint64_t)os * (uint64_t)nf * 4ull;
        if (need <= 262144ull) {
            M_fft = next_pow2_u32((uint32_t)(need < 64ull ? 64ull : need));
            if (M_fft >= 4u * nf && M_fft <= 262144u) use_fft = 1;
        }
    }

    double best_p = -1.0;
    uint32_t best_k = 0u;

    if (use_fft) {
        int fslot = -1;
        double *fbuf =
            (double *)ts_scratch_alloc((size_t)M_fft * 6u * sizeof(double),
                                       &fslot);
        if (fbuf == NULL) {
            ts_scratch_free(ws, slot);
            return BM_ERR_MEMORY;
        }
        memset(fbuf, 0, (size_t)M_fft * 6u * sizeof(double));
        double *yc_r = fbuf;
        double *yc_i = fbuf + M_fft;
        double *c1_r = fbuf + 2u * M_fft;
        double *c1_i = fbuf + 3u * M_fft;
        double *c2_r = fbuf + 4u * M_fft;
        double *c2_i = fbuf + 5u * M_fft;

        double inv_dt = (double)M_fft * dw / TS_TWO_PI;
        for (uint32_t i = 0u; i < n; i++) {
            double u = ts[i] * inv_dt;
            double wi = wn[i];
            double wy = wi * yn[i];
            double c0 = cos(w0 * ts[i]), s0 = sin(w0 * ts[i]);
            ls_extirpolate_c(u, wy * c0, wy * s0, yc_r, yc_i, M_fft);
            if (norm == BM_TS_LS_GENERALIZED) {
                ls_extirpolate_c(u, wi * c0, wi * s0, c1_r, c1_i, M_fft);
            }
            double c20 = c0 * c0 - s0 * s0;
            double s20 = 2.0 * c0 * s0;
            ls_extirpolate_c(2.0 * u, wi * c20, wi * s20, c2_r, c2_i, M_fft);
        }
        ts_fft_c64(yc_r, yc_i, M_fft, +1);
        if (norm == BM_TS_LS_GENERALIZED) ts_fft_c64(c1_r, c1_i, M_fft, +1);
        ts_fft_c64(c2_r, c2_i, M_fft, +1);

        for (uint32_t k = 0u; k < nf; k++) {
            double C = (norm == BM_TS_LS_GENERALIZED) ? c1_r[k] : 0.0;
            double S = (norm == BM_TS_LS_GENERALIZED) ? c1_i[k] : 0.0;
            double YC = yc_r[k], YS = yc_i[k];
            double CC = 0.5 * (1.0 + c2_r[k]);
            double CS = 0.5 * c2_i[k];
            double p = ls_eval_power(C, S, YC, YS, CC, CS, norm);
            float pf = (float)p;
            p_out[k] = pf;
            if (ssq_out != NULL) ssq_add_d(ssq_out, (double)pf);
            if ((double)pf > best_p) {
                best_p = (double)pf;
                best_k = k;
            }
        }
        ts_scratch_free(fbuf, fslot);
    } else {
        // Exact direct tiled evaluation (arbitrary omega_k)
        for (uint32_t k = 0u; k < nf; k++) {
            double om = (double)freqs[k];
            double C = 0.0, S = 0.0, YC = 0.0, YS = 0.0, CC = 0.0, CS = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                double ph = om * ts[i];
                double c = cos(ph), s = sin(ph);
                double wi = wn[i], wy = wi * yn[i];
                C += wi * c;
                S += wi * s;
                YC += wy * c;
                YS += wy * s;
                CC += wi * c * c;
                CS += wi * c * s;
            }
            double p = ls_eval_power(C, S, YC, YS, CC, CS, norm);
            float pf = (float)p;
            p_out[k] = pf;
            if (ssq_out != NULL) ssq_add_d(ssq_out, (double)pf);
            if ((double)pf > best_p) {
                best_p = (double)pf;
                best_k = k;
            }
        }
    }

    if (pf_out != NULL) *pf_out = freqs[best_k];
    if (pp_out != NULL) *pp_out = (float)best_p;
    if (fap_out != NULL) {
        *fap_out = (float)ls_baluev_fap(best_p, n, var_t, f_max, norm);
    }
    ts_scratch_free(ws, slot);
    return BM_OK;
}

typedef struct ls_job {
    const float *times, *values, *weights, *freqs;
    float *power_out, *peak_freq_out, *peak_power_out, *fap_out;
    const bm_ts_ls_params *p;
    uint32_t b0, b1, n_parts;
    int shared_times, uniform_ok;
    double w0, dw, f_max;
    _Atomic uint32_t status_flags;
    double sum_peak[BM_SME_MAX_THREADS];
    ts_ssq_d ssq[BM_SME_MAX_THREADS];
} ls_job;

static void ls_worker(void *v, uint32_t pid)
{
    ls_job *J = (ls_job *)v;
    const bm_ts_ls_params *p = J->p;
    const uint32_t n = p->len, nf = p->n_freqs;
    double sp = 0.0;
    ts_ssq_d acc = {0.0, 0.0, 0.0};
    for (uint32_t b = J->b0 + pid; b < J->b1; b += J->n_parts) {
        const float *tb = J->shared_times ? J->times : (J->times + (size_t)b * n);
        const float *yb = J->values + (size_t)b * n;
        const float *wb = J->weights != NULL ? (J->weights + (size_t)b * n) : NULL;
        float pp = 0.0f;
        bm_status st = ls_one_series(
            tb, yb, wb, J->freqs, n, nf, p->norm, p->algo, p->oversample,
            J->uniform_ok, J->w0, J->dw, J->f_max,
            J->power_out + (size_t)b * nf,
            J->peak_freq_out != NULL ? (J->peak_freq_out + b) : NULL, &pp,
            J->fap_out != NULL ? (J->fap_out + b) : NULL, &acc);
        if (st == BM_ERR_NONFINITE) atomic_fetch_or(&J->status_flags, TS_ST_NONFINITE);
        else if (st == BM_ERR_RANGE) atomic_fetch_or(&J->status_flags, TS_ST_RANGE);
        else if (st == BM_ERR_MEMORY) atomic_fetch_or(&J->status_flags, TS_ST_MEMORY);
        else {
            if (J->peak_power_out != NULL) J->peak_power_out[b] = pp;
            sp += (double)pp;
        }
    }
    J->sum_peak[pid] = sp;
    J->ssq[pid] = acc;
}

// Pure ARM64 NEON 4-wide float32 sincos with Cody-Waite range reduction
// (accurate to < 5e-7 across |x| < 1e4; falls back to libm for huge phases).
static inline void neon_sincos4_f32(float32x4_t x, float32x4_t *s_out,
                                    float32x4_t *c_out)
{
    const float32x4_t inv_pi2 = vdupq_n_f32(0.63661977236758134308f);
    const float32x4_t pi2_hi = vdupq_n_f32(1.5707962512969970703125f);
    const float32x4_t pi2_lo = vdupq_n_f32(7.549789948768648e-8f);
    float32x4_t kf = vrndnq_f32(vmulq_f32(x, inv_pi2));
    int32x4_t q = vcvtq_s32_f32(kf);
    float32x4_t r = vfmsq_f32(vfmsq_f32(x, kf, pi2_hi), kf, pi2_lo);
    float32x4_t r2 = vmulq_f32(r, r);

    // Minimax sin(r) on [-pi/4, pi/4]: r * (1 + r2*(-1/6 + r2*(1/120 + r2*(-1/5040))))
    float32x4_t sp = vdupq_n_f32(-1.9515295891e-4f);
    sp = vfmaq_f32(vdupq_n_f32(8.3321608736e-3f), sp, r2);
    sp = vfmaq_f32(vdupq_n_f32(-1.6666654611e-1f), sp, r2);
    float32x4_t sv = vfmaq_f32(r, vmulq_f32(r, r2), sp);

    // Minimax cos(r) on [-pi/4, pi/4]: 1 + r2*(-1/2 + r2*(1/24 + r2*(-1/720 + r2*1/40320)))
    float32x4_t cp = vdupq_n_f32(2.443315711809948e-5f);
    cp = vfmaq_f32(vdupq_n_f32(-1.388731625493765e-3f), cp, r2);
    cp = vfmaq_f32(vdupq_n_f32(4.166664568298827e-2f), cp, r2);
    cp = vfmaq_f32(vdupq_n_f32(-0.5f), cp, r2);
    float32x4_t cv = vfmaq_f32(vdupq_n_f32(1.0f), r2, cp);

    // Quadrant reconstruction: q & 1 swaps sin/cos; sign flips from bits 0 and 1
    uint32x4_t swap = vtstq_u32(vreinterpretq_u32_s32(q), vdupq_n_u32(1u));
    float32x4_t s1 = vbslq_f32(swap, cv, sv);
    float32x4_t c1 = vbslq_f32(swap, sv, cv);
    uint32x4_t s_neg = vshlq_n_u32(vandq_u32(vreinterpretq_u32_s32(q), vdupq_n_u32(2u)), 30);
    uint32x4_t q1 = vreinterpretq_u32_s32(vaddq_s32(q, vdupq_n_s32(1)));
    uint32x4_t c_neg = vshlq_n_u32(vandq_u32(q1, vdupq_n_u32(2u)), 30);
    *s_out = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(s1), s_neg));
    *c_out = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(c1), c_neg));
}

typedef struct ls_shared_job {
    const float *ts_f;     // [n] centered timestamps (f32)
    const double *ts_d;    // [n] centered timestamps (f64)
    const float *yn_f;     // [span * n] normalized y / (sig * n)
    const uint8_t *flat;   // [span]
    const float *freqs;    // [nf]
    float *power_out;      // [B * nf]
    bm_ts_ls_norm norm;
    uint32_t b0, span, n, nf, n_parts;
    float max_abs_t;
    _Atomic uint32_t status_flags;
} ls_shared_job;

static void ls_shared_worker(void *v, uint32_t pid)
{
    ls_shared_job *J = (ls_shared_job *)v;
    const uint32_t n = J->n, nf = J->nf, span = J->span, b0 = J->b0;
    const uint32_t f0 = (uint32_t)((uint64_t)nf * pid / J->n_parts);
    const uint32_t f1 = (uint32_t)((uint64_t)nf * (pid + 1u) / J->n_parts);
    if (f0 >= f1) return;

    int slot = -1;
    float *cs_buf = (float *)ts_scratch_alloc((size_t)n * 2u * sizeof(float) + 64u, &slot);
    if (cs_buf == NULL) {
        atomic_fetch_or(&J->status_flags, TS_ST_MEMORY);
        return;
    }
    float *cb = cs_buf;
    float *sb = cs_buf + n;
    const double inv_n = 1.0 / (double)n;
    const float *ts_f = J->ts_f;
    const double *ts_d = J->ts_d;
    const float *yn_f = J->yn_f;
    const uint8_t *flat = J->flat;

    for (uint32_t k = f0; k < f1; k++) {
        const double om = (double)J->freqs[k];
        const float om_f = J->freqs[k];
        double C = 0.0, S = 0.0, CC = 0.0, CS = 0.0;
        if (fabsf(om_f) * J->max_abs_t < 4096.0f) {
            float32x4_t vom = vdupq_n_f32(om_f);
            float32x4_t vc_sum = vdupq_n_f32(0.0f), vs_sum = vdupq_n_f32(0.0f);
            float32x4_t vcc_sum = vdupq_n_f32(0.0f), vcs_sum = vdupq_n_f32(0.0f);
            uint32_t i = 0u;
            for (; i + 4u <= n; i += 4u) {
                float32x4_t ph = vmulq_f32(vom, vld1q_f32(ts_f + i));
                float32x4_t sv, cv;
                neon_sincos4_f32(ph, &sv, &cv);
                vst1q_f32(cb + i, cv);
                vst1q_f32(sb + i, sv);
                vc_sum = vaddq_f32(vc_sum, cv);
                vs_sum = vaddq_f32(vs_sum, sv);
                vcc_sum = vfmaq_f32(vcc_sum, cv, cv);
                vcs_sum = vfmaq_f32(vcs_sum, cv, sv);
            }
            C = (double)vaddvq_f32(vc_sum);
            S = (double)vaddvq_f32(vs_sum);
            CC = (double)vaddvq_f32(vcc_sum);
            CS = (double)vaddvq_f32(vcs_sum);
            for (; i < n; i++) {
                double ph = om * ts_d[i];
                double cv = cos(ph), sv = sin(ph);
                cb[i] = (float)cv; sb[i] = (float)sv;
                C += cv; S += sv; CC += cv * cv; CS += cv * sv;
            }
        } else {
            for (uint32_t i = 0u; i < n; i++) {
                double ph = om * ts_d[i];
                double cv = cos(ph), sv = sin(ph);
                cb[i] = (float)cv;
                sb[i] = (float)sv;
                C += cv;
                S += sv;
                CC += cv * cv;
                CS += cv * sv;
            }
        }
        C *= inv_n; S *= inv_n; CC *= inv_n; CS *= inv_n;
        double SS = 1.0 - CC;
        double hCC = CC, hSS = SS, hCS = CS;
        if (J->norm == BM_TS_LS_GENERALIZED) {
            hCC -= C * C; hSS -= S * S; hCS -= C * S;
        }
        double th = 0.5 * atan2(2.0 * hCS, hCC - hSS);
        double ct = cos(th), st = sin(th);
        double lam1 = ct * ct * hCC + 2.0 * ct * st * hCS + st * st * hSS;
        double lam2 = st * st * hCC - 2.0 * ct * st * hCS + ct * ct * hSS;
        double inv1 = (lam1 > 1e-12) ? (1.0 / lam1) : 0.0;
        double inv2 = (lam2 > 1e-12) ? (1.0 / lam2) : 0.0;

        // 4-series blocked NEON dot product against shared cb/sb
        uint32_t br = 0u;
        for (; br + 4u <= span; br += 4u) {
            const float *y0 = yn_f + (size_t)(br + 0u) * n;
            const float *y1 = yn_f + (size_t)(br + 1u) * n;
            const float *y2 = yn_f + (size_t)(br + 2u) * n;
            const float *y3 = yn_f + (size_t)(br + 3u) * n;
            float32x4_t c0 = vdupq_n_f32(0.0f), s0 = vdupq_n_f32(0.0f);
            float32x4_t c1 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
            float32x4_t c2 = vdupq_n_f32(0.0f), s2 = vdupq_n_f32(0.0f);
            float32x4_t c3 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
            uint32_t i = 0u;
            for (; i + 4u <= n; i += 4u) {
                float32x4_t vc = vld1q_f32(cb + i);
                float32x4_t vs = vld1q_f32(sb + i);
                float32x4_t vy0 = vld1q_f32(y0 + i);
                float32x4_t vy1 = vld1q_f32(y1 + i);
                float32x4_t vy2 = vld1q_f32(y2 + i);
                float32x4_t vy3 = vld1q_f32(y3 + i);
                c0 = vfmaq_f32(c0, vy0, vc); s0 = vfmaq_f32(s0, vy0, vs);
                c1 = vfmaq_f32(c1, vy1, vc); s1 = vfmaq_f32(s1, vy1, vs);
                c2 = vfmaq_f32(c2, vy2, vc); s2 = vfmaq_f32(s2, vy2, vs);
                c3 = vfmaq_f32(c3, vy3, vc); s3 = vfmaq_f32(s3, vy3, vs);
            }
            double yc[4] = {vaddvq_f32(c0), vaddvq_f32(c1), vaddvq_f32(c2), vaddvq_f32(c3)};
            double ys[4] = {vaddvq_f32(s0), vaddvq_f32(s1), vaddvq_f32(s2), vaddvq_f32(s3)};
            for (; i < n; i++) {
                double cv = (double)cb[i], sv = (double)sb[i];
                yc[0] += (double)y0[i] * cv; ys[0] += (double)y0[i] * sv;
                yc[1] += (double)y1[i] * cv; ys[1] += (double)y1[i] * sv;
                yc[2] += (double)y2[i] * cv; ys[2] += (double)y2[i] * sv;
                yc[3] += (double)y3[i] * cv; ys[3] += (double)y3[i] * sv;
            }
            for (uint32_t q = 0u; q < 4u; q++) {
                float pf = 0.0f;
                if (!flat[br + q]) {
                    double u1 = ct * yc[q] + st * ys[q];
                    double u2 = -st * yc[q] + ct * ys[q];
                    double p = u1 * u1 * inv1 + u2 * u2 * inv2;
                    if (!isfinite(p) || p < 0.0) p = 0.0;
                    if (p > 1.0) p = 1.0;
                    pf = (float)p;
                }
                J->power_out[(size_t)(b0 + br + q) * nf + k] = pf;
            }
        }
        for (; br < span; br++) {
            float pf = 0.0f;
            if (!flat[br]) {
                const float *yb = yn_f + (size_t)br * n;
                float32x4_t vc0 = vdupq_n_f32(0.0f), vs0 = vdupq_n_f32(0.0f);
                uint32_t i = 0u;
                for (; i + 4u <= n; i += 4u) {
                    float32x4_t vy = vld1q_f32(yb + i);
                    vc0 = vfmaq_f32(vc0, vy, vld1q_f32(cb + i));
                    vs0 = vfmaq_f32(vs0, vy, vld1q_f32(sb + i));
                }
                double yc = (double)vaddvq_f32(vc0), ys = (double)vaddvq_f32(vs0);
                for (; i < n; i++) {
                    yc += (double)yb[i] * (double)cb[i];
                    ys += (double)yb[i] * (double)sb[i];
                }
                double u1 = ct * yc + st * ys;
                double u2 = -st * yc + ct * ys;
                double p = u1 * u1 * inv1 + u2 * u2 * inv2;
                if (!isfinite(p) || p < 0.0) p = 0.0;
                if (p > 1.0) p = 1.0;
                pf = (float)p;
            }
            J->power_out[(size_t)(b0 + br) * nf + k] = pf;
        }
    }
    ts_scratch_free(cs_buf, slot);
}

TS_HIDDEN bm_status bm_ts_cpu_ls_range(
    const float *times, const float *values, const float *weights,
    const float *freqs, float *power_out, float *peak_freq_out,
    float *peak_power_out, float *fap_out, const bm_ts_ls_params *params,
    uint32_t b0, uint32_t b1, double *sum_peak_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out)
{
    if (b0 >= b1) return BM_OK;
    const uint32_t nf = params->n_freqs, n = params->len;
    // Validate freqs first (strict NONFINITE > RANGE)
    uint32_t f_sf = 0u;
    double w_max = 0.0;
    for (uint32_t k = 0u; k < nf; k++) {
        if (!isfinite(freqs[k])) f_sf |= TS_ST_NONFINITE;
        else {
            double aw = fabs((double)freqs[k]);
            if (aw > w_max) w_max = aw;
        }
    }
    if (f_sf != 0u) return flags_to_status(f_sf);

    double w0 = 0.0, dw = 0.0;
    int uniform_ok = ls_check_uniform_grid(freqs, nf, &w0, &dw);
    const uint32_t span = b1 - b0;
    const int shared_t = (params->flags & BM_TS_LS_FLAG_SHARED_TIMES) != 0u;
    const uint32_t os_u = params->oversample == 0u ? 4u : params->oversample;
    const int fft_fits =
        uniform_ok && ((uint64_t)os_u * (uint64_t)nf * 4ull <= 262144ull);
    const int use_fft =
        fft_fits &&
        ((params->algo == BM_TS_LS_ALGO_FFT) ||
         (params->algo == BM_TS_LS_ALGO_AUTO && nf >= 4096u && n >= 1024u));

    // Fast shared-times direct NEON path: share cos/sin(w*t) across all series in [b0, b1)
    if (shared_t && weights == NULL && !use_fft && span >= 4u) {
        uint32_t sf = scan_f32_finite(times, n);
        sf |= scan_f32_finite(values + (size_t)b0 * n, (size_t)span * n);
        if (sf != 0u) return flags_to_status(sf);

        size_t need = (size_t)n * (sizeof(double) + sizeof(float)) +
                      (size_t)span * n * sizeof(float) + (size_t)span + 128u;
        int slot = -1;
        uint8_t *ws = (uint8_t *)ts_scratch_alloc(need, &slot);
        if (ws == NULL) return BM_ERR_MEMORY;
        double *ts_d = (double *)ws;
        float *ts_f = (float *)(ts_d + n);
        float *yn_f = ts_f + n;
        uint8_t *flat = (uint8_t *)(yn_f + (size_t)span * n);

        double t_mean = 0.0;
        for (uint32_t i = 0u; i < n; i++) t_mean += (double)times[i];
        t_mean /= (double)n;
        double var_t = 0.0;
        float max_abs_t = 0.0f;
        for (uint32_t i = 0u; i < n; i++) {
            double d = (double)times[i] - t_mean;
            ts_d[i] = d;
            float df = (float)d;
            ts_f[i] = df;
            if (fabsf(df) > max_abs_t) max_abs_t = fabsf(df);
            var_t += d * d;
        }
        var_t /= (double)n;

        const double inv_n = 1.0 / (double)n;
        for (uint32_t br = 0u; br < span; br++) {
            const float *yb = values + (size_t)(b0 + br) * n;
            float *yd = yn_f + (size_t)br * n;
            double ym = 0.0;
            for (uint32_t i = 0u; i < n; i++) ym += (double)yb[i];
            ym *= inv_n;
            double ymax = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                double a = fabs((double)yb[i] - ym);
                if (a > ymax) ymax = a;
            }
            double sig = 0.0;
            if (ymax > 0.0) {
                double ss = 0.0;
                for (uint32_t i = 0u; i < n; i++) {
                    double r = ((double)yb[i] - ym) / ymax;
                    ss += r * r;
                }
                sig = ymax * sqrt(ss * inv_n);
            }
            if (!(sig > 0.0) || sig <= 1e-12 * fabs(ym)) {
                flat[br] = 1u;
                memset(yd, 0, (size_t)n * sizeof(float));
            } else {
                flat[br] = 0u;
                double sc = inv_n / sig;
                for (uint32_t i = 0u; i < n; i++) {
                    yd[i] = (float)(((double)yb[i] - ym) * sc);
                }
            }
        }

        uint32_t n_parts = resolve_threads(params->threads, nf, 16u);
        ls_shared_job sj;
        memset(&sj, 0, sizeof sj);
        sj.ts_f = ts_f;
        sj.ts_d = ts_d;
        sj.yn_f = yn_f;
        sj.flat = flat;
        sj.freqs = freqs;
        sj.power_out = power_out;
        sj.norm = params->norm;
        sj.b0 = b0;
        sj.span = span;
        sj.n = n;
        sj.nf = nf;
        sj.n_parts = n_parts;
        sj.max_abs_t = max_abs_t;
        atomic_init(&sj.status_flags, 0u);
        if (n_parts > 1u) bm_sme_pool_run(ls_shared_worker, &sj, n_parts);
        else ls_shared_worker(&sj, 0u);

        uint32_t wsf = atomic_load(&sj.status_flags);
        if (wsf != 0u) {
            ts_scratch_free(ws, slot);
            return flags_to_status(wsf);
        }

        const double f_max = w_max / TS_TWO_PI;
        double sp = 0.0;
        ts_ssq_d merged = {0.0, 0.0, 0.0};
        const int want_ssq = (ssq_sc_out != NULL || ssq_ss_out != NULL || peak_out != NULL);
        for (uint32_t br = 0u; br < span; br++) {
            uint32_t b = b0 + br;
            const float *pb = power_out + (size_t)b * nf;
            double bp = -1.0;
            uint32_t bk = 0u;
            if (flat[br]) {
                bp = 0.0; bk = 0u;
                if (want_ssq) ssq_add_d(&merged, 0.0);
            } else {
                for (uint32_t k = 0u; k < nf; k++) {
                    double v = (double)pb[k];
                    if (want_ssq) ssq_add_d(&merged, v);
                    if (v > bp) { bp = v; bk = k; }
                }
            }
            if (peak_freq_out != NULL) peak_freq_out[b] = freqs[bk];
            if (peak_power_out != NULL) peak_power_out[b] = (float)bp;
            if (fap_out != NULL) {
                fap_out[b] = (float)ls_baluev_fap(bp, n, var_t, f_max, params->norm);
            }
            sp += bp;
        }
        ts_scratch_free(ws, slot);
        if (sum_peak_out != NULL) *sum_peak_out = sp;
        if (ssq_sc_out != NULL) *ssq_sc_out = merged.sc;
        if (ssq_ss_out != NULL) *ssq_ss_out = merged.ss;
        if (peak_out != NULL) *peak_out = merged.peak;
        return BM_OK;
    }

    uint32_t n_parts = resolve_threads(params->threads, span, 1u);
    ls_job job;
    memset(&job, 0, sizeof job);
    job.times = times;
    job.values = values;
    job.weights = weights;
    job.freqs = freqs;
    job.power_out = power_out;
    job.peak_freq_out = peak_freq_out;
    job.peak_power_out = peak_power_out;
    job.fap_out = fap_out;
    job.p = params;
    job.b0 = b0;
    job.b1 = b1;
    job.n_parts = n_parts;
    job.shared_times = shared_t;
    job.uniform_ok = uniform_ok;
    job.w0 = w0;
    job.dw = dw;
    job.f_max = w_max / TS_TWO_PI;
    atomic_init(&job.status_flags, 0u);

    if (n_parts > 1u) bm_sme_pool_run(ls_worker, &job, n_parts);
    else ls_worker(&job, 0u);

    uint32_t sf = atomic_load(&job.status_flags);
    if (sf != 0u) return flags_to_status(sf);

    double sp = 0.0;
    ts_ssq_d merged = {0.0, 0.0, 0.0};
    for (uint32_t i = 0u; i < n_parts; i++) {
        sp += job.sum_peak[i];
        ssq_merge_d(&merged, &job.ssq[i]);
    }
    if (sum_peak_out != NULL) *sum_peak_out = sp;
    if (ssq_sc_out != NULL) *ssq_sc_out = merged.sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = merged.ss;
    if (peak_out != NULL) *peak_out = merged.peak;
    return BM_OK;
}

bm_status bm_cpu_ts_lomb_scargle_f32(
    const float *times, const float *values, const float *weights,
    const float *freqs, float *power_out, float *peak_freq_out,
    float *peak_power_out, float *fap_out, const bm_ts_ls_params *params,
    bm_ts_info *info)
{
    bm_status st = bm_ts_ls_params_check(params);
    if (st != BM_OK) return st;
    if (times == NULL || values == NULL || freqs == NULL || power_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t B = params->batch, N = params->len, F = params->n_freqs;
    const int shared_t = (params->flags & BM_TS_LS_FLAG_SHARED_TIMES) != 0u;
    const size_t t_bytes = (size_t)(shared_t ? 1u : B) * N * sizeof(float);
    const size_t v_bytes = (size_t)B * N * sizeof(float);
    const size_t f_bytes = (size_t)F * sizeof(float);
    const size_t p_bytes = (size_t)B * F * sizeof(float);
    const size_t b_bytes = (size_t)B * sizeof(float);
    const ts_ptr_range outs[4] = {
        {power_out, p_bytes},
        {peak_freq_out, peak_freq_out != NULL ? b_bytes : 0u},
        {peak_power_out, peak_power_out != NULL ? b_bytes : 0u},
        {fap_out, fap_out != NULL ? b_bytes : 0u},
    };
    const ts_ptr_range ins[4] = {
        {times, t_bytes},
        {values, v_bytes},
        {weights, weights != NULL ? v_bytes : 0u},
        {freqs, f_bytes},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 4u)) return BM_ERR_ARG;

    double sp = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_ts_cpu_ls_range(times, values, weights, freqs, power_out,
                            peak_freq_out, peak_power_out, fap_out, params,
                            0u, B, &sp, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->aux_count = F;
        info->total_value = sp / (double)B;
        ts_ssq_d a = {sc, ss, pk};
        info->output_rms = ssq_rms_d(&a, (uint64_t)B * F);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 4. Batched Exact Dynamic Mode Decomposition (DMD) & Hankel SSA
//    Condition-preserving Householder LQ/QR + One-Sided Jacobi SVD +
//    Hessenberg + Francis Double-Shift Real Schur + Exact Koopman Forecast
// ---------------------------------------------------------------------------

// One-sided Jacobi SVD of A (m x n, row-major, m >= n) -> A = U * diag(S) * V^T
// Uses contiguous column-major transpose + float64x2_t NEON inner kernels.
static void dmd_jacobi_svd_d(double *A, uint32_t m, uint32_t n, double *S,
                             double *V)
{
    int slot = -1;
    const size_t at_n = (size_t)n * m;
    const size_t vt_n = (size_t)n * n;
    double *ws = (double *)ts_scratch_alloc((at_n + vt_n) * sizeof(double) + 64u, &slot);
    if (ws != NULL) {
        double *At = ws;
        double *Vt = ws + at_n;
        for (uint32_t i = 0u; i < m; i++) {
            for (uint32_t j = 0u; j < n; j++) At[(size_t)j * m + i] = A[(size_t)i * n + j];
        }
        memset(Vt, 0, vt_n * sizeof(double));
        for (uint32_t i = 0u; i < n; i++) Vt[(size_t)i * n + i] = 1.0;

        double max_col2 = 0.0;
        for (uint32_t j = 0u; j < n; j++) {
            const double *aj = At + (size_t)j * m;
            double s2 = 0.0;
            for (uint32_t i = 0u; i < m; i++) s2 += aj[i] * aj[i];
            if (s2 > max_col2) max_col2 = s2;
        }
        const double null_cut = 1e-22 * max_col2;
        for (uint32_t sw = 0u; sw < 30u; sw++) {
            int converged = 1;
            for (uint32_t p = 0u; p < n; p++) {
                double *ap = At + (size_t)p * m;
                double *vp = Vt + (size_t)p * n;
                for (uint32_t q = p + 1u; q < n; q++) {
                    double *aq = At + (size_t)q * m;
                    double *vq = Vt + (size_t)q * n;
                    float64x2_t vpp = vdupq_n_f64(0.0);
                    float64x2_t vqq = vdupq_n_f64(0.0);
                    float64x2_t vpq = vdupq_n_f64(0.0);
                    uint32_t i = 0u;
                    for (; i + 2u <= m; i += 2u) {
                        float64x2_t a0 = vld1q_f64(ap + i);
                        float64x2_t b0 = vld1q_f64(aq + i);
                        vpp = vfmaq_f64(vpp, a0, a0);
                        vqq = vfmaq_f64(vqq, b0, b0);
                        vpq = vfmaq_f64(vpq, a0, b0);
                    }
                    double app = vgetq_lane_f64(vpp, 0) + vgetq_lane_f64(vpp, 1);
                    double aqq = vgetq_lane_f64(vqq, 0) + vgetq_lane_f64(vqq, 1);
                    double apq = vgetq_lane_f64(vpq, 0) + vgetq_lane_f64(vpq, 1);
                    for (; i < m; i++) {
                        app += ap[i] * ap[i];
                        aqq += aq[i] * aq[i];
                        apq += ap[i] * aq[i];
                    }
                    double scale = sqrt(app * aqq);
                    if (scale <= null_cut || fabs(apq) <= 1e-13 * scale) continue;
                    converged = 0;
                    double tau = (aqq - app) / (2.0 * apq);
                    double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                            : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                    double c = 1.0 / sqrt(1.0 + t * t);
                    double s = t * c;
                    float64x2_t vc = vdupq_n_f64(c), vs = vdupq_n_f64(s);
                    for (i = 0u; i + 2u <= m; i += 2u) {
                        float64x2_t a0 = vld1q_f64(ap + i);
                        float64x2_t b0 = vld1q_f64(aq + i);
                        vst1q_f64(ap + i, vfmsq_f64(vmulq_f64(vc, a0), vs, b0));
                        vst1q_f64(aq + i, vfmaq_f64(vmulq_f64(vs, a0), vc, b0));
                    }
                    for (; i < m; i++) {
                        double a0 = ap[i], b0 = aq[i];
                        ap[i] = c * a0 - s * b0;
                        aq[i] = s * a0 + c * b0;
                    }
                    for (i = 0u; i + 2u <= n; i += 2u) {
                        float64x2_t a0 = vld1q_f64(vp + i);
                        float64x2_t b0 = vld1q_f64(vq + i);
                        vst1q_f64(vp + i, vfmsq_f64(vmulq_f64(vc, a0), vs, b0));
                        vst1q_f64(vq + i, vfmaq_f64(vmulq_f64(vs, a0), vc, b0));
                    }
                    for (; i < n; i++) {
                        double a0 = vp[i], b0 = vq[i];
                        vp[i] = c * a0 - s * b0;
                        vq[i] = s * a0 + c * b0;
                    }
                }
            }
            if (converged) break;
        }
        uint32_t perm[BM_TS_MAX_DMD_DIM];
        for (uint32_t j = 0u; j < n; j++) {
            double *aj = At + (size_t)j * m;
            double ss = 0.0;
            for (uint32_t i = 0u; i < m; i++) ss += aj[i] * aj[i];
            double nj = sqrt(ss);
            S[j] = nj;
            if (nj > 0.0) {
                for (uint32_t i = 0u; i < m; i++) aj[i] /= nj;
            }
            perm[j] = j;
        }
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t best = i;
            for (uint32_t j = i + 1u; j < n; j++) {
                if (S[perm[j]] > S[perm[best]]) best = j;
            }
            uint32_t tp = perm[i]; perm[i] = perm[best]; perm[best] = tp;
        }
        double s_tmp[BM_TS_MAX_DMD_DIM];
        for (uint32_t j = 0u; j < n; j++) s_tmp[j] = S[perm[j]];
        for (uint32_t j = 0u; j < n; j++) {
            S[j] = s_tmp[j];
            const double *aj = At + (size_t)perm[j] * m;
            const double *vj = Vt + (size_t)perm[j] * n;
            for (uint32_t i = 0u; i < m; i++) A[(size_t)i * n + j] = aj[i];
            for (uint32_t i = 0u; i < n; i++) V[(size_t)i * n + j] = vj[i];
        }
        ts_scratch_free(ws, slot);
        return;
    }

    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) V[i * n + j] = (i == j) ? 1.0 : 0.0;
    }
    const uint32_t max_sweeps = 30u;
    for (uint32_t sw = 0u; sw < max_sweeps; sw++) {
        int converged = 1;
        for (uint32_t p = 0u; p < n; p++) {
            for (uint32_t q = p + 1u; q < n; q++) {
                double app = 0.0, aqq = 0.0, apq = 0.0;
                for (uint32_t i = 0u; i < m; i++) {
                    double vp = A[i * n + p], vq = A[i * n + q];
                    app += vp * vp;
                    aqq += vq * vq;
                    apq += vp * vq;
                }
                double scale = sqrt(app * aqq);
                if (scale == 0.0 || fabs(apq) <= 1e-13 * scale) continue;
                converged = 0;
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                for (uint32_t i = 0u; i < m; i++) {
                    double vp = A[i * n + p], vq = A[i * n + q];
                    A[i * n + p] = c * vp - s * vq;
                    A[i * n + q] = s * vp + c * vq;
                }
                for (uint32_t i = 0u; i < n; i++) {
                    double vp = V[i * n + p], vq = V[i * n + q];
                    V[i * n + p] = c * vp - s * vq;
                    V[i * n + q] = s * vp + c * vq;
                }
            }
        }
        if (converged) break;
    }
    for (uint32_t j = 0u; j < n; j++) {
        double ss = 0.0;
        for (uint32_t i = 0u; i < m; i++) ss += A[i * n + j] * A[i * n + j];
        double nj = sqrt(ss);
        S[j] = nj;
        if (nj > 0.0) {
            for (uint32_t i = 0u; i < m; i++) A[i * n + j] /= nj;
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t best = i;
        for (uint32_t j = i + 1u; j < n; j++) {
            if (S[j] > S[best]) best = j;
        }
        if (best != i) {
            double ts = S[i]; S[i] = S[best]; S[best] = ts;
            for (uint32_t r = 0u; r < m; r++) {
                double t = A[r * n + i];
                A[r * n + i] = A[r * n + best];
                A[r * n + best] = t;
            }
            for (uint32_t r = 0u; r < n; r++) {
                double t = V[r * n + i];
                V[r * n + i] = V[r * n + best];
                V[r * n + best] = t;
            }
        }
    }
}

// Householder reduction to upper Hessenberg: H = Z^T A Z (n x n row-major)
static void dmd_hessenberg_d(double *H, double *Z, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) Z[i * n + j] = (i == j) ? 1.0 : 0.0;
    }
    if (n <= 2u) return;
    double v[BM_TS_MAX_DMD_RANK];
    for (uint32_t k = 0u; k + 2u < n; k++) {
        double scale = 0.0;
        for (uint32_t i = k + 1u; i < n; i++) {
            double a = fabs(H[i * n + k]);
            if (a > scale) scale = a;
        }
        if (scale == 0.0) continue;
        double ss = 0.0;
        for (uint32_t i = k + 1u; i < n; i++) {
            v[i] = H[i * n + k] / scale;
            ss += v[i] * v[i];
        }
        double norm = sqrt(ss);
        double sig = (v[k + 1u] >= 0.0) ? norm : -norm;
        v[k + 1u] += sig;
        double beta = 1.0 / (sig * v[k + 1u]);
        // Left apply: H[k+1..n-1, k..n-1] -= beta * v * (v^T H)
        for (uint32_t j = k; j < n; j++) {
            double dot = 0.0;
            for (uint32_t i = k + 1u; i < n; i++) dot += v[i] * H[i * n + j];
            dot *= beta;
            for (uint32_t i = k + 1u; i < n; i++) H[i * n + j] -= dot * v[i];
        }
        // Right apply: H[0..n-1, k+1..n-1] -= beta * (H v) * v^T
        for (uint32_t i = 0u; i < n; i++) {
            double dot = 0.0;
            for (uint32_t j = k + 1u; j < n; j++) dot += H[i * n + j] * v[j];
            dot *= beta;
            for (uint32_t j = k + 1u; j < n; j++) H[i * n + j] -= dot * v[j];
        }
        // Accumulate Z: Z[0..n-1, k+1..n-1] -= beta * (Z v) * v^T
        for (uint32_t i = 0u; i < n; i++) {
            double dot = 0.0;
            for (uint32_t j = k + 1u; j < n; j++) dot += Z[i * n + j] * v[j];
            dot *= beta;
            for (uint32_t j = k + 1u; j < n; j++) Z[i * n + j] -= dot * v[j];
        }
        for (uint32_t i = k + 2u; i < n; i++) H[i * n + k] = 0.0;
    }
}

// Implicit double-shift Francis QR iteration on upper Hessenberg H (n x n).
// Produces Real Schur form H = Z^T A Z and extracts complex eigenvalues.
static void dmd_francis_schur_d(double *H, double *Z, uint32_t n,
                                double *eig_re, double *eig_im)
{
    dmd_hessenberg_d(H, Z, n);
    if (n == 0u) return;
    double norm_h = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = (i > 0u ? i - 1u : 0u); j < n; j++) {
            norm_h += fabs(H[i * n + j]);
        }
    }
    const double eps = 2.220446049250313e-16;
    int hi = (int)n - 1;
    int iter = 0;
    int total_iter = 0;
    const int max_total = (int)(60u * n + 100u);

    while (hi >= 0 && total_iter < max_total) {
        if (hi == 0) {
            eig_re[0] = H[0];
            eig_im[0] = 0.0;
            break;
        }
        // Find smallest index lo such that H[lo, lo-1] is negligible
        int lo = hi;
        while (lo > 0) {
            double s = fabs(H[(lo - 1) * n + (lo - 1)]) + fabs(H[lo * n + lo]);
            if (s == 0.0) s = norm_h;
            if (fabs(H[lo * n + (lo - 1)]) <= eps * s) {
                H[lo * n + (lo - 1)] = 0.0;
                break;
            }
            lo--;
        }
        if (lo == hi) {
            eig_re[hi] = H[hi * n + hi];
            eig_im[hi] = 0.0;
            hi--;
            iter = 0;
            continue;
        }
        if (lo == hi - 1) {
            // Deflate 2x2 block at [hi-1..hi]
            double a = H[(hi - 1) * n + (hi - 1)];
            double b = H[(hi - 1) * n + hi];
            double c = H[hi * n + (hi - 1)];
            double d = H[hi * n + hi];
            double tr = 0.5 * (a + d);
            double diff = 0.5 * (a - d);
            double disc = diff * diff + b * c;
            if (disc >= 0.0) {
                double sq = sqrt(disc);
                eig_re[hi - 1] = tr + sq;
                eig_im[hi - 1] = 0.0;
                eig_re[hi] = tr - sq;
                eig_im[hi] = 0.0;
            } else {
                double sq = sqrt(-disc);
                eig_re[hi - 1] = tr;
                eig_im[hi - 1] = sq;
                eig_re[hi] = tr;
                eig_im[hi] = -sq;
            }
            hi -= 2;
            iter = 0;
            continue;
        }
        iter++;
        total_iter++;

        // Compute implicit double shift (Wilkinson / exceptional)
        double h11 = H[(hi - 1) * n + (hi - 1)];
        double h12 = H[(hi - 1) * n + hi];
        double h21 = H[hi * n + (hi - 1)];
        double h22 = H[hi * n + hi];
        double s_sh, t_sh;
        if (iter % 10 == 0) {
            double ex = fabs(H[hi * n + (hi - 1)]) +
                        fabs(H[(hi - 1) * n + (hi - 2)]);
            s_sh = 1.5 * ex;
            t_sh = ex * ex;
        } else {
            s_sh = h11 + h22;
            t_sh = h11 * h22 - h12 * h21;
        }

        // First column of (H - s1 I)(H - s2 I) at index lo
        double x = H[lo * n + lo] * (H[lo * n + lo] - s_sh) +
                   H[lo * n + (lo + 1)] * H[(lo + 1) * n + lo] + t_sh;
        double y = H[(lo + 1) * n + lo] *
                   (H[lo * n + lo] + H[(lo + 1) * n + (lo + 1)] - s_sh);
        double z = H[(lo + 1) * n + lo] * H[(lo + 2) * n + (lo + 1)];

        // Bulge chasing with 3x3 (and trailing 2x2) Householder reflectors
        for (int k = lo; k <= hi - 1; k++) {
            int last = (k == hi - 1);
            if (k > lo) {
                x = H[k * n + (k - 1)];
                y = H[(k + 1) * n + (k - 1)];
                z = last ? 0.0 : H[(k + 2) * n + (k - 1)];
            }
            double sc = fabs(x) + fabs(y) + fabs(z);
            if (sc == 0.0) continue;
            x /= sc; y /= sc; z /= sc;
            double nm = sqrt(x * x + y * y + z * z);
            if (x < 0.0) nm = -nm;
            double v0 = x + nm;
            double v1 = y, v2 = z;
            double b_h = 1.0 / (nm * v0);
            if (k > lo) H[k * n + (k - 1)] = -nm * sc;
            if (k > lo) H[(k + 1) * n + (k - 1)] = 0.0;
            if (k > lo && !last) H[(k + 2) * n + (k - 1)] = 0.0;

            int j0 = (k > lo) ? k : lo;
            for (int j = j0; j < (int)n; j++) {
                double dot = v0 * H[k * n + j] + v1 * H[(k + 1) * n + j] +
                             (last ? 0.0 : v2 * H[(k + 2) * n + j]);
                dot *= b_h;
                H[k * n + j] -= dot * v0;
                H[(k + 1) * n + j] -= dot * v1;
                if (!last) H[(k + 2) * n + j] -= dot * v2;
            }
            int imax = (k + 3 < hi) ? (k + 3) : hi;
            for (int i = 0; i <= imax; i++) {
                double dot = H[i * n + k] * v0 + H[i * n + (k + 1)] * v1 +
                             (last ? 0.0 : H[i * n + (k + 2)] * v2);
                dot *= b_h;
                H[i * n + k] -= dot * v0;
                H[i * n + (k + 1)] -= dot * v1;
                if (!last) H[i * n + (k + 2)] -= dot * v2;
            }
            for (int i = 0; i < (int)n; i++) {
                double dot = Z[i * n + k] * v0 + Z[i * n + (k + 1)] * v1 +
                             (last ? 0.0 : Z[i * n + (k + 2)] * v2);
                dot *= b_h;
                Z[i * n + k] -= dot * v0;
                Z[i * n + (k + 1)] -= dot * v1;
                if (!last) Z[i * n + (k + 2)] -= dot * v2;
            }
        }
    }
    // Extract any remaining unconverged diagonal entries defensively
    while (hi >= 0) {
        eig_re[hi] = H[hi * n + hi];
        eig_im[hi] = 0.0;
        hi--;
    }
}

// Compute complex right eigenvector of quasi-upper-triangular Real Schur T
// for eigenvalue (lr, li) located at block ending at row m_idx, then map W = Z*v.
static void dmd_schur_eigvecs_d(const double *T, const double *Z, uint32_t n,
                                const double *eig_re, const double *eig_im,
                                double *Wr, double *Wi)
{
    double vr[BM_TS_MAX_DMD_RANK], vi[BM_TS_MAX_DMD_RANK];
    uint32_t k = 0u;
    while (k < n) {
        int is_cplx = (k + 1u < n && fabs(eig_im[k]) > 0.0);
        double lr = eig_re[k], li = eig_im[k];
        memset(vr, 0, n * sizeof(double));
        memset(vi, 0, n * sizeof(double));
        if (!is_cplx) {
            vr[k] = 1.0;
            for (int i = (int)k - 1; i >= 0; ) {
                if (i > 0 && fabs(T[i * n + (i - 1)]) > 1e-12 * (fabs(T[i * n + i]) + fabs(T[(i - 1) * n + (i - 1)]) + 1e-30)) {
                    // 2x2 real block at (i-1, i)
                    double r0 = 0.0, r1 = 0.0;
                    for (uint32_t j = (uint32_t)(i + 1); j <= k; j++) {
                        r0 -= T[(i - 1) * n + j] * vr[j];
                        r1 -= T[i * n + j] * vr[j];
                    }
                    double a00 = T[(i - 1) * n + (i - 1)] - lr;
                    double a01 = T[(i - 1) * n + i];
                    double a10 = T[i * n + (i - 1)];
                    double a11 = T[i * n + i] - lr;
                    double det = a00 * a11 - a01 * a10;
                    if (fabs(det) < 1e-24) det = (det >= 0.0 ? 1e-24 : -1e-24);
                    vr[i - 1] = (a11 * r0 - a01 * r1) / det;
                    vr[i] = (-a10 * r0 + a00 * r1) / det;
                    i -= 2;
                } else {
                    double rhs = 0.0;
                    for (uint32_t j = (uint32_t)(i + 1); j <= k; j++) {
                        rhs -= T[i * n + j] * vr[j];
                    }
                    double d = T[i * n + i] - lr;
                    if (fabs(d) < 1e-14) d = (d >= 0.0 ? 1e-14 : -1e-14);
                    vr[i] = rhs / d;
                    i -= 1;
                }
            }
            // Map through Z and normalize
            double nrm = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                double sr = 0.0;
                for (uint32_t j = 0u; j <= k; j++) sr += Z[i * n + j] * vr[j];
                Wr[i * n + k] = sr;
                Wi[i * n + k] = 0.0;
                nrm += sr * sr;
            }
            nrm = sqrt(nrm);
            if (nrm > 0.0) {
                for (uint32_t i = 0u; i < n; i++) Wr[i * n + k] /= nrm;
            }
            k += 1u;
        } else {
            // 2x2 complex conjugate block at (k, k+1)
            double a = T[k * n + k], b = T[k * n + (k + 1u)];
            double c = T[(k + 1u) * n + k], d = T[(k + 1u) * n + (k + 1u)];
            if (fabs(b) >= fabs(c)) {
                vr[k] = b; vi[k] = 0.0;
                vr[k + 1u] = lr - a; vi[k + 1u] = li;
            } else {
                vr[k] = lr - d; vi[k] = li;
                vr[k + 1u] = c; vi[k + 1u] = 0.0;
            }
            for (int i = (int)k - 1; i >= 0; ) {
                if (i > 0 && fabs(T[i * n + (i - 1)]) > 1e-12 * (fabs(T[i * n + i]) + fabs(T[(i - 1) * n + (i - 1)]) + 1e-30)) {
                    // 2x2 real Schur block at (i-1, i) for complex eigenvalue (lr, li)
                    double r0r = 0.0, r0i = 0.0, r1r = 0.0, r1i = 0.0;
                    for (uint32_t j = (uint32_t)(i + 1); j <= k + 1u; j++) {
                        double t0 = T[(i - 1) * n + j], t1 = T[i * n + j];
                        r0r -= t0 * vr[j]; r0i -= t0 * vi[j];
                        r1r -= t1 * vr[j]; r1i -= t1 * vi[j];
                    }
                    double a00 = T[(i - 1) * n + (i - 1)] - lr;
                    double a01 = T[(i - 1) * n + i];
                    double a10 = T[i * n + (i - 1)];
                    double a11 = T[i * n + i] - lr;
                    double dr = (a00 * a11 - li * li) - a01 * a10;
                    double di = -li * (a00 + a11);
                    double den = dr * dr + di * di;
                    if (den < 1e-28) den = 1e-28;
                    double n0r = a11 * r0r + li * r0i - a01 * r1r;
                    double n0i = a11 * r0i - li * r0r - a01 * r1i;
                    double n1r = -a10 * r0r + a00 * r1r + li * r1i;
                    double n1i = -a10 * r0i + a00 * r1i - li * r1r;
                    vr[i - 1] = (n0r * dr + n0i * di) / den;
                    vi[i - 1] = (n0i * dr - n0r * di) / den;
                    vr[i] = (n1r * dr + n1i * di) / den;
                    vi[i] = (n1i * dr - n1r * di) / den;
                    i -= 2;
                } else {
                    double rr = 0.0, ri = 0.0;
                    for (uint32_t j = (uint32_t)(i + 1); j <= k + 1u; j++) {
                        rr -= T[i * n + j] * vr[j];
                        ri -= T[i * n + j] * vi[j];
                    }
                    double dr = T[i * n + i] - lr, di = -li;
                    double den = dr * dr + di * di;
                    if (den < 1e-28) den = 1e-28;
                    vr[i] = (rr * dr + ri * di) / den;
                    vi[i] = (ri * dr - rr * di) / den;
                    i -= 1;
                }
            }
            double nrm = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                double sr = 0.0, si = 0.0;
                for (uint32_t j = 0u; j <= k + 1u; j++) {
                    sr += Z[i * n + j] * vr[j];
                    si += Z[i * n + j] * vi[j];
                }
                Wr[i * n + k] = sr;
                Wi[i * n + k] = si;
                Wr[i * n + (k + 1u)] = sr;
                Wi[i * n + (k + 1u)] = -si;
                nrm += sr * sr + si * si;
            }
            nrm = sqrt(nrm);
            if (nrm > 0.0) {
                for (uint32_t i = 0u; i < n; i++) {
                    Wr[i * n + k] /= nrm;
                    Wi[i * n + k] /= nrm;
                    Wr[i * n + (k + 1u)] /= nrm;
                    Wi[i * n + (k + 1u)] /= nrm;
                }
            }
            k += 2u;
        }
    }
}

// Complex pivoted Gaussian elimination for W * b = rhs (n x n)
static void dmd_solve_amp_d(const double *Wr, const double *Wi,
                            const double *rhs_r, uint32_t n, double *amp_out)
{
    double Ar[BM_TS_MAX_DMD_RANK * BM_TS_MAX_DMD_RANK];
    double Ai[BM_TS_MAX_DMD_RANK * BM_TS_MAX_DMD_RANK];
    double br[BM_TS_MAX_DMD_RANK], bi[BM_TS_MAX_DMD_RANK];
    memcpy(Ar, Wr, (size_t)n * n * sizeof(double));
    memcpy(Ai, Wi, (size_t)n * n * sizeof(double));
    for (uint32_t i = 0u; i < n; i++) { br[i] = rhs_r[i]; bi[i] = 0.0; }

    for (uint32_t k = 0u; k < n; k++) {
        uint32_t piv = k;
        double best = Ar[k * n + k] * Ar[k * n + k] + Ai[k * n + k] * Ai[k * n + k];
        for (uint32_t i = k + 1u; i < n; i++) {
            double v = Ar[i * n + k] * Ar[i * n + k] + Ai[i * n + k] * Ai[i * n + k];
            if (v > best) { best = v; piv = i; }
        }
        if (piv != k) {
            for (uint32_t j = k; j < n; j++) {
                double tr = Ar[k * n + j]; Ar[k * n + j] = Ar[piv * n + j]; Ar[piv * n + j] = tr;
                double ti = Ai[k * n + j]; Ai[k * n + j] = Ai[piv * n + j]; Ai[piv * n + j] = ti;
            }
            double tr = br[k]; br[k] = br[piv]; br[piv] = tr;
            double ti = bi[k]; bi[k] = bi[piv]; bi[piv] = ti;
        }
        double pr = Ar[k * n + k], pi_v = Ai[k * n + k];
        double den = pr * pr + pi_v * pi_v;
        if (den < 1e-24) {
            // Regularize defective/nearly singular pivot cleanly
            Ar[k * n + k] += 1e-6;
            pr = Ar[k * n + k];
            den = pr * pr + pi_v * pi_v;
        }
        for (uint32_t i = k + 1u; i < n; i++) {
            double xr = Ar[i * n + k], xi = Ai[i * n + k];
            double fr = (xr * pr + xi * pi_v) / den;
            double fi = (xi * pr - xr * pi_v) / den;
            for (uint32_t j = k + 1u; j < n; j++) {
                Ar[i * n + j] -= (fr * Ar[k * n + j] - fi * Ai[k * n + j]);
                Ai[i * n + j] -= (fr * Ai[k * n + j] + fi * Ar[k * n + j]);
            }
            br[i] -= (fr * br[k] - fi * bi[k]);
            bi[i] -= (fr * bi[k] + fi * br[k]);
        }
    }
    for (int i = (int)n - 1; i >= 0; i--) {
        double sr = br[i], si = bi[i];
        for (uint32_t j = (uint32_t)(i + 1); j < n; j++) {
            sr -= (Ar[i * n + j] * br[j] - Ai[i * n + j] * bi[j]);
            si -= (Ar[i * n + j] * bi[j] + Ai[i * n + j] * br[j]);
        }
        double pr = Ar[i * n + i], pi_v = Ai[i * n + i];
        double den = pr * pr + pi_v * pi_v;
        if (den < 1e-24) { br[i] = 0.0; bi[i] = 0.0; }
        else {
            br[i] = (sr * pr + si * pi_v) / den;
            bi[i] = (si * pr - sr * pi_v) / den;
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        amp_out[i] = hypot(br[i], bi[i]);
    }
}

static bm_status dmd_one_series(const float *Y_in, uint32_t D, uint32_t T,
                                uint32_t r_req, uint32_t H, bm_ts_dmd_mode mode,
                                uint32_t delay_l, double dt, double sv_tol,
                                float *eig_re_out, float *eig_im_out,
                                float *rate_re_out, float *rate_im_out,
                                float *amp_out, float *fc_out, float *recon_out,
                                ts_ssq_d *ssq_out, double *spec_rad_out)
{
    uint32_t sf = scan_f32_finite(Y_in, (size_t)D * T);
    if (sf != 0u) return flags_to_status(sf);

    const uint32_t L_del = (mode == BM_TS_DMD_HANKEL_SSA) ? delay_l : 1u;
    const uint32_t De = D * L_del;
    const uint32_t K_cols = T - L_del + 1u; // total delay columns
    const uint32_t M = K_cols - 1u;         // snapshot pairs (X, X')
    const uint32_t P = (De < M) ? De : M;

    // Power-of-two scale factor for overflow/underflow immunity
    double max_abs = 0.0;
    for (size_t i = 0u; i < (size_t)D * T; i++) {
        double a = fabs((double)Y_in[i]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs == 0.0) {
        for (uint32_t k = 0u; k < r_req; k++) {
            eig_re_out[k] = 0.0f; eig_im_out[k] = 0.0f;
            if (rate_re_out != NULL) rate_re_out[k] = 0.0f;
            if (rate_im_out != NULL) rate_im_out[k] = 0.0f;
            if (amp_out != NULL) amp_out[k] = 0.0f;
            if (ssq_out != NULL) ssq_add_d(ssq_out, 0.0);
        }
        if (fc_out != NULL && H > 0u) memset(fc_out, 0, (size_t)D * H * sizeof(float));
        if (recon_out != NULL) memset(recon_out, 0, (size_t)D * T * sizeof(float));
        if (spec_rad_out != NULL) *spec_rad_out = 0.0;
        return BM_OK;
    }
    int exp_max = 0;
    (void)frexp(max_abs, &exp_max);
    const double sc = ldexp(1.0, -exp_max);
    const double inv_sc = ldexp(1.0, exp_max);

    // Workspace allocation
    const size_t n_X = (size_t)De * M;
    const size_t n_P2 = (size_t)P * P;
    const size_t n_DeP = (size_t)De * P;
    const size_t n_r2 = (size_t)r_req * r_req;
    size_t ws_doubles = 2u * n_X + 3u * n_DeP + 4u * n_P2 + 6u * n_r2 +
                        (size_t)M + 6u * (size_t)De + 8u * (size_t)r_req + 64u;
    int slot = -1;
    double *ws = (double *)ts_scratch_alloc(ws_doubles * sizeof(double), &slot);
    if (ws == NULL) return BM_ERR_MEMORY;

    double *cur = ws;
    double *X = cur; cur += n_X;
    double *Xp = cur; cur += n_X;
    double *U_mat = cur; cur += n_DeP;
    double *Yq = cur; cur += n_DeP;
    double *Fr = cur; cur += n_DeP;
    double *L_sq = cur; cur += n_P2;
    double *V_sq = cur; cur += n_P2;
    double *Atil = cur; cur += n_r2;
    double *T_sch = cur; cur += n_r2;
    double *Z_sch = cur; cur += n_r2;
    double *Wr = cur; cur += n_r2;
    double *Wi = cur; cur += n_r2;
    double *S_val = cur; cur += P;
    double *hv = cur; cur += (M > De ? M : De);
    double *x_last = cur; cur += De;
    double *x_first = cur; cur += De;
    double *z_vec = cur; cur += r_req;
    double *z_next = cur; cur += r_req;
    double *er = cur; cur += r_req;
    double *ei = cur; cur += r_req;
    double *amps = cur; cur += r_req;

    // Assemble scaled snapshot matrices X [De, M] and Xp [De, M]
    for (uint32_t l = 0u; l < L_del; l++) {
        for (uint32_t d = 0u; d < D; d++) {
            uint32_t row = l * D + d;
            const float *src = Y_in + (size_t)d * T;
            for (uint32_t t = 0u; t < M; t++) {
                X[(size_t)row * M + t] = (double)src[t + l] * sc;
                Xp[(size_t)row * M + t] = (double)src[t + 1u + l] * sc;
            }
            x_first[row] = (double)src[l] * sc;
            x_last[row] = (double)src[M + l] * sc;
        }
    }

    if (De <= M) {
        // Thin LQ of X: Householder QR on X^T [M, De] -> X = L * Q^T
        // Simultaneously apply reflectors to Xp from the right -> Yq = Xp * Q [De, De]
        for (uint32_t k = 0u; k < De; k++) {
            double cmax = 0.0;
            for (uint32_t j = k; j < M; j++) {
                double a = fabs(X[(size_t)k * M + j]);
                if (a > cmax) cmax = a;
            }
            if (cmax == 0.0) continue;
            double ss = 0.0;
            for (uint32_t j = k; j < M; j++) {
                hv[j] = X[(size_t)k * M + j] / cmax;
                ss += hv[j] * hv[j];
            }
            double nm = sqrt(ss);
            double sig = (hv[k] >= 0.0) ? nm : -nm;
            hv[k] += sig;
            double beta = 1.0 / (sig * hv[k]);
            X[(size_t)k * M + k] = -sig * cmax;
            for (uint32_t j = k + 1u; j < M; j++) X[(size_t)k * M + j] = 0.0;
            for (uint32_t i = k + 1u; i < De; i++) {
                double *xi = X + (size_t)i * M;
                float64x2_t vd = vdupq_n_f64(0.0);
                uint32_t j = k;
                for (; j + 2u <= M; j += 2u) {
                    vd = vfmaq_f64(vd, vld1q_f64(xi + j), vld1q_f64(hv + j));
                }
                double dot = vgetq_lane_f64(vd, 0) + vgetq_lane_f64(vd, 1);
                for (; j < M; j++) dot += xi[j] * hv[j];
                dot *= beta;
                float64x2_t vdot = vdupq_n_f64(dot);
                for (j = k; j + 2u <= M; j += 2u) {
                    vst1q_f64(xi + j, vfmsq_f64(vld1q_f64(xi + j), vdot, vld1q_f64(hv + j)));
                }
                for (; j < M; j++) xi[j] -= dot * hv[j];
            }
            for (uint32_t i = 0u; i < De; i++) {
                double *xpi = Xp + (size_t)i * M;
                float64x2_t vd = vdupq_n_f64(0.0);
                uint32_t j = k;
                for (; j + 2u <= M; j += 2u) {
                    vd = vfmaq_f64(vd, vld1q_f64(xpi + j), vld1q_f64(hv + j));
                }
                double dot = vgetq_lane_f64(vd, 0) + vgetq_lane_f64(vd, 1);
                for (; j < M; j++) dot += xpi[j] * hv[j];
                dot *= beta;
                float64x2_t vdot = vdupq_n_f64(dot);
                for (j = k; j + 2u <= M; j += 2u) {
                    vst1q_f64(xpi + j, vfmsq_f64(vld1q_f64(xpi + j), vdot, vld1q_f64(hv + j)));
                }
                for (; j < M; j++) xpi[j] -= dot * hv[j];
            }
        }
        // Extract L [De, De] and Yq = Xp[:, 0..De-1] [De, De]
        for (uint32_t i = 0u; i < De; i++) {
            for (uint32_t j = 0u; j < De; j++) {
                L_sq[i * De + j] = (j <= i) ? X[(size_t)i * M + j] : 0.0;
                Yq[i * De + j] = Xp[(size_t)i * M + j];
            }
        }
        // Jacobi SVD of L_sq [De, De] -> U_mat [De, De], S_val [De], V_sq [De, De]
        memcpy(U_mat, L_sq, n_P2 * sizeof(double));
        dmd_jacobi_svd_d(U_mat, De, De, S_val, V_sq);
    } else {
        // Tall case (De > M): direct One-Sided Jacobi SVD on X [De, M]
        memcpy(U_mat, X, (size_t)De * M * sizeof(double));
        dmd_jacobi_svd_d(U_mat, De, M, S_val, V_sq);
        memcpy(Yq, Xp, (size_t)De * M * sizeof(double));
    }

    // Effective rank truncation
    uint32_t r_eff = 0u;
    double thresh = sv_tol * S_val[0];
    for (uint32_t k = 0u; k < r_req && k < P; k++) {
        if (S_val[k] > thresh && S_val[k] > 0.0) r_eff++;
        else break;
    }

    if (r_eff == 0u) {
        for (uint32_t k = 0u; k < r_req; k++) {
            eig_re_out[k] = 0.0f; eig_im_out[k] = 0.0f;
            if (rate_re_out != NULL) rate_re_out[k] = 0.0f;
            if (rate_im_out != NULL) rate_im_out[k] = 0.0f;
            if (amp_out != NULL) amp_out[k] = 0.0f;
            if (ssq_out != NULL) ssq_add_d(ssq_out, 0.0);
        }
        if (fc_out != NULL && H > 0u) memset(fc_out, 0, (size_t)D * H * sizeof(float));
        if (recon_out != NULL) memset(recon_out, 0, (size_t)D * T * sizeof(float));
        if (spec_rad_out != NULL) *spec_rad_out = 0.0;
        ts_scratch_free(ws, slot);
        return BM_OK;
    }

    // F_r = Yq * V_r * Sigma_r^{-1}  [De, r_eff]
    // Atil = U_r^T * F_r             [r_eff, r_eff]
    for (uint32_t i = 0u; i < De; i++) {
        for (uint32_t j = 0u; j < r_eff; j++) {
            double s = 0.0;
            for (uint32_t k = 0u; k < P; k++) {
                s += Yq[(size_t)i * P + k] * V_sq[(size_t)k * P + j];
            }
            Fr[(size_t)i * r_eff + j] = s / S_val[j];
        }
    }
    for (uint32_t i = 0u; i < r_eff; i++) {
        for (uint32_t j = 0u; j < r_eff; j++) {
            double s = 0.0;
            for (uint32_t k = 0u; k < De; k++) {
                s += U_mat[(size_t)k * P + i] * Fr[(size_t)k * r_eff + j];
            }
            Atil[i * r_eff + j] = s;
        }
    }

    // Real Schur eigendecomposition of Atil [r_eff, r_eff]
    memcpy(T_sch, Atil, (size_t)r_eff * r_eff * sizeof(double));
    dmd_francis_schur_d(T_sch, Z_sch, r_eff, er, ei);

    // Mode amplitudes if requested (project x_first into POD basis U_r^T x_0)
    if (amp_out != NULL) {
        dmd_schur_eigvecs_d(T_sch, Z_sch, r_eff, er, ei, Wr, Wi);
        for (uint32_t i = 0u; i < r_eff; i++) {
            double s = 0.0;
            for (uint32_t k = 0u; k < De; k++) {
                s += U_mat[(size_t)k * P + i] * x_first[k];
            }
            z_vec[i] = s * inv_sc;
        }
        dmd_solve_amp_d(Wr, Wi, z_vec, r_eff, amps);
    }

    // Canonical deterministic ordering of eigenvalues:
    // descending |lambda|, then descending Re(lambda), then Im(lambda) >= 0 first
    uint32_t order[BM_TS_MAX_DMD_RANK];
    for (uint32_t i = 0u; i < r_eff; i++) order[i] = i;
    for (uint32_t i = 0u; i < r_eff; i++) {
        uint32_t best = i;
        for (uint32_t j = i + 1u; j < r_eff; j++) {
            uint32_t a = order[j], b = order[best];
            double ma = er[a] * er[a] + ei[a] * ei[a];
            double mb = er[b] * er[b] + ei[b] * ei[b];
            int better = 0;
            if (ma > mb + 1e-12 * (ma + mb + 1.0)) better = 1;
            else if (fabs(ma - mb) <= 1e-12 * (ma + mb + 1.0)) {
                if (er[a] > er[b] + 1e-12) better = 1;
                else if (fabs(er[a] - er[b]) <= 1e-12 && ei[a] > ei[b]) better = 1;
            }
            if (better) best = j;
        }
        uint32_t tmp = order[i]; order[i] = order[best]; order[best] = tmp;
    }

    double max_rad = 0.0;
    for (uint32_t k = 0u; k < r_req; k++) {
        double lr = (k < r_eff) ? er[order[k]] : 0.0;
        double li = (k < r_eff) ? ei[order[k]] : 0.0;
        double rad = hypot(lr, li);
        if (rad > max_rad) max_rad = rad;
        eig_re_out[k] = (float)lr;
        eig_im_out[k] = (float)li;
        if (ssq_out != NULL) ssq_add_d(ssq_out, rad);
        if (rate_re_out != NULL) {
            rate_re_out[k] = (k < r_eff && rad > 1e-30) ? (float)(log(rad) / dt) : 0.0f;
        }
        if (rate_im_out != NULL) {
            rate_im_out[k] = (k < r_eff && rad > 1e-30) ? (float)(atan2(li, lr) / dt) : 0.0f;
        }
        if (amp_out != NULL) {
            amp_out[k] = (k < r_eff) ? (float)amps[order[k]] : 0.0f;
        }
    }
    if (spec_rad_out != NULL) *spec_rad_out = max_rad;

    // Exact H-step linear Koopman forecast: x_{T-1+h} = F_r * Atil^{h-1} * (U_r^T x_{last})
    if (fc_out != NULL && H > 0u) {
        for (uint32_t i = 0u; i < r_eff; i++) {
            double s = 0.0;
            for (uint32_t k = 0u; k < De; k++) {
                s += U_mat[(size_t)k * P + i] * x_last[k];
            }
            z_vec[i] = s;
        }
        const uint32_t base_row = (L_del - 1u) * D;
        for (uint32_t h = 0u; h < H; h++) {
            if (h > 0u) {
                for (uint32_t i = 0u; i < r_eff; i++) {
                    double s = 0.0;
                    for (uint32_t j = 0u; j < r_eff; j++) {
                        s += Atil[i * r_eff + j] * z_vec[j];
                    }
                    z_next[i] = s;
                }
                memcpy(z_vec, z_next, (size_t)r_eff * sizeof(double));
            }
            for (uint32_t d = 0u; d < D; d++) {
                uint32_t row = base_row + d;
                double s = 0.0;
                for (uint32_t j = 0u; j < r_eff; j++) {
                    s += Fr[(size_t)row * r_eff + j] * z_vec[j];
                }
                double val = s * inv_sc;
                if (!isfinite(val) || !isfinite((float)val)) {
                    ts_scratch_free(ws, slot);
                    return BM_ERR_RANGE;
                }
                fc_out[(size_t)d * H + h] = (float)val;
            }
        }
    }

    // Optional rank-r POD / Hankel-SSA trajectory reconstruction (anti-diagonal averaged)
    if (recon_out != NULL) {
        // Project every delay column c in [0, K_cols-1] onto U_r: h_hat = U_r (U_r^T h_c)
        memset(recon_out, 0, (size_t)D * T * sizeof(float));
        for (uint32_t c = 0u; c < K_cols; c++) {
            for (uint32_t i = 0u; i < r_eff; i++) {
                double s = 0.0;
                for (uint32_t l = 0u; l < L_del; l++) {
                    for (uint32_t d = 0u; d < D; d++) {
                        s += U_mat[(size_t)(l * D + d) * P + i] *
                             ((double)Y_in[(size_t)d * T + (c + l)] * sc);
                    }
                }
                z_vec[i] = s;
            }
            for (uint32_t l = 0u; l < L_del; l++) {
                uint32_t t = c + l;
                for (uint32_t d = 0u; d < D; d++) {
                    uint32_t row = l * D + d;
                    double s = 0.0;
                    for (uint32_t i = 0u; i < r_eff; i++) {
                        s += U_mat[(size_t)row * P + i] * z_vec[i];
                    }
                    recon_out[(size_t)d * T + t] += (float)(s * inv_sc);
                }
            }
        }
        // Divide by exact anti-diagonal multiplicity count
        for (uint32_t t = 0u; t < T; t++) {
            uint32_t lo = (t + 1u > K_cols) ? (t + 1u - K_cols) : 0u;
            uint32_t hi = (t < L_del) ? t : (L_del - 1u);
            float inv_cnt = 1.0f / (float)(hi - lo + 1u);
            for (uint32_t d = 0u; d < D; d++) {
                recon_out[(size_t)d * T + t] *= inv_cnt;
            }
        }
    }

    ts_scratch_free(ws, slot);
    return BM_OK;
}

typedef struct dmd_job {
    const float *snapshots;
    float *eig_re_out, *eig_im_out, *rate_re_out, *rate_im_out;
    float *amp_out, *forecast_out, *recon_out;
    const bm_ts_dmd_params *p;
    uint32_t b0, b1, n_parts;
    double dt, sv_tol;
    _Atomic uint32_t status_flags;
    double max_rad[BM_SME_MAX_THREADS];
    ts_ssq_d ssq[BM_SME_MAX_THREADS];
} dmd_job;

static void dmd_worker(void *v, uint32_t pid)
{
    dmd_job *J = (dmd_job *)v;
    const bm_ts_dmd_params *p = J->p;
    const uint32_t D = p->dim, T = p->len, r = p->rank, H = p->horizon;
    double mrad = 0.0;
    ts_ssq_d acc = {0.0, 0.0, 0.0};
    for (uint32_t b = J->b0 + pid; b < J->b1; b += J->n_parts) {
        double sr = 0.0;
        bm_status st = dmd_one_series(
            J->snapshots + (size_t)b * D * T, D, T, r, H, p->mode,
            p->delay_len, J->dt, J->sv_tol,
            J->eig_re_out + (size_t)b * r, J->eig_im_out + (size_t)b * r,
            J->rate_re_out != NULL ? (J->rate_re_out + (size_t)b * r) : NULL,
            J->rate_im_out != NULL ? (J->rate_im_out + (size_t)b * r) : NULL,
            J->amp_out != NULL ? (J->amp_out + (size_t)b * r) : NULL,
            (J->forecast_out != NULL && H > 0u)
                ? (J->forecast_out + (size_t)b * D * H)
                : NULL,
            J->recon_out != NULL ? (J->recon_out + (size_t)b * D * T) : NULL,
            &acc, &sr);
        if (st == BM_ERR_NONFINITE) atomic_fetch_or(&J->status_flags, TS_ST_NONFINITE);
        else if (st == BM_ERR_RANGE) atomic_fetch_or(&J->status_flags, TS_ST_RANGE);
        else if (st == BM_ERR_MEMORY) atomic_fetch_or(&J->status_flags, TS_ST_MEMORY);
        else if (sr > mrad) mrad = sr;
    }
    J->max_rad[pid] = mrad;
    J->ssq[pid] = acc;
}

TS_HIDDEN bm_status bm_ts_cpu_dmd_range(
    const float *snapshots, float *eig_re_out, float *eig_im_out,
    float *rate_re_out, float *rate_im_out, float *amp_out,
    float *forecast_out, float *recon_out, const bm_ts_dmd_params *params,
    uint32_t b0, uint32_t b1, double *max_rad_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out)
{
    if (b0 >= b1) return BM_OK;
    const uint32_t span = b1 - b0;
    uint32_t n_parts = resolve_threads(params->threads, span, 1u);
    dmd_job job;
    memset(&job, 0, sizeof job);
    job.snapshots = snapshots;
    job.eig_re_out = eig_re_out;
    job.eig_im_out = eig_im_out;
    job.rate_re_out = rate_re_out;
    job.rate_im_out = rate_im_out;
    job.amp_out = amp_out;
    job.forecast_out = forecast_out;
    job.recon_out = recon_out;
    job.p = params;
    job.b0 = b0;
    job.b1 = b1;
    job.n_parts = n_parts;
    job.dt = params->dt > 0.0f ? (double)params->dt : 1.0;
    job.sv_tol = params->sv_tol > 0.0f ? (double)params->sv_tol : 1e-6;
    atomic_init(&job.status_flags, 0u);

    if (n_parts > 1u) bm_sme_pool_run(dmd_worker, &job, n_parts);
    else dmd_worker(&job, 0u);

    uint32_t sf = atomic_load(&job.status_flags);
    if (sf != 0u) return flags_to_status(sf);

    double mr = 0.0;
    ts_ssq_d merged = {0.0, 0.0, 0.0};
    for (uint32_t i = 0u; i < n_parts; i++) {
        if (job.max_rad[i] > mr) mr = job.max_rad[i];
        ssq_merge_d(&merged, &job.ssq[i]);
    }
    if (max_rad_out != NULL) *max_rad_out = mr;
    if (ssq_sc_out != NULL) *ssq_sc_out = merged.sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = merged.ss;
    if (peak_out != NULL) *peak_out = merged.peak;
    return BM_OK;
}

bm_status bm_cpu_ts_dmd_f32(const float *snapshots, float *eig_re_out,
                            float *eig_im_out, float *rate_re_out,
                            float *rate_im_out, float *amp_out,
                            float *forecast_out, float *recon_out,
                            const bm_ts_dmd_params *params, bm_ts_info *info)
{
    bm_status st = bm_ts_dmd_params_check(params);
    if (st != BM_OK) return st;
    if (snapshots == NULL || eig_re_out == NULL || eig_im_out == NULL) {
        return BM_ERR_ARG;
    }
    if (params->horizon > 0u && forecast_out == NULL) return BM_ERR_ARG;
    const uint32_t B = params->batch, D = params->dim, T = params->len;
    const uint32_t r = params->rank, H = params->horizon;
    const size_t in_bytes = (size_t)B * D * T * sizeof(float);
    const size_t r_bytes = (size_t)B * r * sizeof(float);
    const size_t fc_bytes =
        (forecast_out != NULL && H > 0u) ? (size_t)B * D * H * sizeof(float) : 0u;
    const size_t rc_bytes = recon_out != NULL ? in_bytes : 0u;
    const ts_ptr_range outs[7] = {
        {eig_re_out, r_bytes},
        {eig_im_out, r_bytes},
        {rate_re_out, rate_re_out != NULL ? r_bytes : 0u},
        {rate_im_out, rate_im_out != NULL ? r_bytes : 0u},
        {amp_out, amp_out != NULL ? r_bytes : 0u},
        {forecast_out, fc_bytes},
        {recon_out, rc_bytes},
    };
    const ts_ptr_range ins[1] = {{snapshots, in_bytes}};
    if (check_cpu_overlaps(outs, 7u, ins, 1u)) return BM_ERR_ARG;

    double mr = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_ts_cpu_dmd_range(snapshots, eig_re_out, eig_im_out, rate_re_out,
                             rate_im_out, amp_out, forecast_out, recon_out,
                             params, 0u, B, &mr, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->aux_count = r;
        info->total_value = mr;
        ts_ssq_d a = {sc, ss, pk};
        info->output_rms = ssq_rms_d(&a, (uint64_t)B * r);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 5. Batched State-Space Exponential Smoothing (ETS / Holt-Winters)
// ---------------------------------------------------------------------------

static inline double ts_halton(uint32_t idx, uint32_t base)
{
    double f = 1.0, r = 0.0;
    uint32_t i = idx;
    while (i > 0u) {
        f /= (double)base;
        r += f * (double)(i % base);
        i /= base;
    }
    return r;
}

// Deterministic feasible (alpha, beta, gamma, phi) candidate shared by CPU & GPU.
TS_HIDDEN void bm_ts_ets_grid_cand(bm_ts_ets_model model, uint32_t g,
                                   float *a_out, float *b_out, float *ga_out,
                                   float *ph_out)
{
    const int has_trend = (model >= BM_TS_ETS_AAN);
    const int has_damp =
        (model == BM_TS_ETS_AAdN || model == BM_TS_ETS_AAdA ||
         model == BM_TS_ETS_AAdM);
    const int has_seas = (model >= BM_TS_ETS_AAA);

    static const float seeds[8][4] = {
        {0.20f, 0.05f, 0.10f, 0.98f},
        {0.35f, 0.08f, 0.15f, 0.95f},
        {0.50f, 0.10f, 0.20f, 1.00f},
        {0.15f, 0.02f, 0.05f, 0.90f},
        {0.70f, 0.15f, 0.10f, 0.97f},
        {0.10f, 0.01f, 0.25f, 0.99f},
        {0.85f, 0.20f, 0.05f, 0.85f},
        {0.40f, 0.20f, 0.30f, 0.92f},
    };
    double a, b, ga, ph;
    if (g < 8u) {
        a = seeds[g][0];
        b = has_trend ? fmin((double)seeds[g][1], a * 0.95) : 0.0;
        ga = has_seas ? fmin((double)seeds[g][2], (1.0 - a) * 0.95) : 0.0;
        ph = has_damp ? seeds[g][3] : (has_trend ? 1.0 : 0.0);
    } else {
        uint32_t k = g - 7u;
        a = 0.04 + 0.92 * ts_halton(k, 2u);
        b = has_trend ? (a * 0.95 * ts_halton(k, 3u)) : 0.0;
        ga = has_seas ? ((1.0 - a) * 0.95 * ts_halton(k, 5u)) : 0.0;
        ph = has_damp ? (0.80 + 0.20 * ts_halton(k, 7u)) : (has_trend ? 1.0 : 0.0);
    }
    *a_out = (float)a;
    *b_out = (float)b;
    *ga_out = (float)ga;
    *ph_out = (float)ph;
}

static bm_status ets_init_state_d(const float *y, uint32_t T, uint32_t m,
                                  bm_ts_ets_model model, const float *user_init,
                                  double *l0_out, double *b0_out, double *s0_out)
{
    const int has_trend = (model >= BM_TS_ETS_AAN);
    const int has_seas = (model >= BM_TS_ETS_AAA);
    const int mult_seas = (model == BM_TS_ETS_AAdM);

    if (user_init != NULL) {
        uint32_t sf = 0u;
        uint32_t nst = 2u + (has_seas ? m : 1u);
        for (uint32_t i = 0u; i < nst; i++) {
            if (!isfinite(user_init[i])) sf |= TS_ST_NONFINITE;
        }
        if (sf != 0u) return flags_to_status(sf);
        *l0_out = (double)user_init[0];
        *b0_out = has_trend ? (double)user_init[1] : 0.0;
        if (has_seas) {
            for (uint32_t k = 0u; k < m; k++) {
                s0_out[k] = (double)user_init[2u + k];
                if (mult_seas && !(s0_out[k] > 0.0)) return BM_ERR_RANGE;
            }
            if (mult_seas && !(*l0_out + *b0_out > 0.0)) return BM_ERR_RANGE;
        } else {
            s0_out[0] = 0.0;
        }
        return BM_OK;
    }

    if (!has_seas) {
        s0_out[0] = 0.0;
        if (!has_trend) {
            *l0_out = (double)y[0];
            *b0_out = 0.0;
        } else {
            double b0 = (double)y[1] - (double)y[0];
            *b0_out = b0;
            *l0_out = (double)y[0] - b0;
        }
        return BM_OK;
    }

    // Seasonal models (T >= 2*m guaranteed by params_check)
    double mean0 = 0.0, mean1 = 0.0;
    for (uint32_t k = 0u; k < m; k++) {
        mean0 += (double)y[k];
        mean1 += (double)y[m + k];
    }
    mean0 /= (double)m;
    mean1 /= (double)m;
    double b0 = (mean1 - mean0) / (double)m;
    double l0 = mean0 - b0 * 0.5 * (double)(m + 1u);

    if (!mult_seas) {
        double smean = 0.0;
        for (uint32_t k = 0u; k < m; k++) {
            s0_out[k] = (double)y[k] - (l0 + b0 * (double)(k + 1u));
            smean += s0_out[k];
        }
        smean /= (double)m;
        for (uint32_t k = 0u; k < m; k++) s0_out[k] -= smean;
        l0 += smean;
        *l0_out = l0;
        *b0_out = b0;
        return BM_OK;
    }

    // Multiplicative seasonal (AAdM)
    for (uint32_t t = 0u; t < T; t++) {
        if (!(y[t] > 0.0f)) return BM_ERR_RANGE;
    }
    if (!(l0 + b0 > 0.0)) {
        b0 = 0.0;
        l0 = mean0;
    }
    double ssum = 0.0;
    for (uint32_t k = 0u; k < m; k++) {
        double base = l0 + b0 * (double)(k + 1u);
        if (!(base > 1e-12)) base = mean0;
        s0_out[k] = (double)y[k] / base;
        ssum += s0_out[k];
    }
    double smean = ssum / (double)m;
    if (!(smean > 0.0)) return BM_ERR_RANGE;
    for (uint32_t k = 0u; k < m; k++) s0_out[k] /= smean;
    l0 *= smean;
    b0 *= smean;
    *l0_out = l0;
    *b0_out = b0;
    return BM_OK;
}

static int ets_eval_sse_d(const float *y, uint32_t T, uint32_t m,
                          bm_ts_ets_model model, double l0, double b0,
                          const double *s0, double alpha, double beta,
                          double gamma, double phi, double *sse_out,
                          double *l_end, double *b_end, double *s_end,
                          float *resid_out)
{
    const int has_trend = (model >= BM_TS_ETS_AAN);
    const int has_seas = (model >= BM_TS_ETS_AAA);
    const int mult_seas = (model == BM_TS_ETS_AAdM);
    double sring[BM_TS_MAX_ETS_SEASON];
    if (has_seas) memcpy(sring, s0, (size_t)m * sizeof(double));
    double lv = l0;
    double bv = has_trend ? b0 : 0.0;
    double sse = 0.0;
    uint32_t sidx = 0u;

    for (uint32_t t = 0u; t < T; t++) {
        double yt = (double)y[t];
        double lt = has_trend ? (lv + phi * bv) : lv;
        double yhat;
        if (mult_seas) {
            double st_m = sring[sidx];
            if (!(st_m > 1e-12) || !(lt > 1e-12)) return 0;
            yhat = lt * st_m;
            double e = yt - yhat;
            sse += e * e;
            if (resid_out != NULL) resid_out[t] = (float)e;
            double es = e / st_m;
            lv = lt + alpha * es;
            bv = phi * bv + beta * es;
            double ns = st_m + gamma * (e / lt);
            if (!(ns > 1e-12) || !isfinite(lv) || !isfinite(bv) || !isfinite(ns)) {
                return 0;
            }
            sring[sidx] = ns;
            sidx++;
            if (sidx == m) sidx = 0u;
        } else if (has_seas) {
            double st_m = sring[sidx];
            yhat = lt + st_m;
            double e = yt - yhat;
            sse += e * e;
            if (resid_out != NULL) resid_out[t] = (float)e;
            lv = lt + alpha * e;
            bv = phi * bv + beta * e;
            sring[sidx] = st_m + gamma * e;
            sidx++;
            if (sidx == m) sidx = 0u;
        } else {
            yhat = lt;
            double e = yt - yhat;
            sse += e * e;
            if (resid_out != NULL) resid_out[t] = (float)e;
            lv = lt + alpha * e;
            if (has_trend) bv = phi * bv + beta * e;
        }
    }
    if (!isfinite(sse)) return 0;
    *sse_out = sse;
    if (l_end != NULL) *l_end = lv;
    if (b_end != NULL) *b_end = bv;
    if (s_end != NULL && has_seas) {
        // Store final seasonal ring aligned so s_end[0] is next step (T % m)
        for (uint32_t k = 0u; k < m; k++) s_end[k] = sring[(sidx + k) % m];
    }
    return 1;
}

static inline void ets_clamp_hp(bm_ts_ets_model model, double *a, double *b,
                                double *ga, double *ph)
{
    const int has_trend = (model >= BM_TS_ETS_AAN);
    const int has_damp =
        (model == BM_TS_ETS_AAdN || model == BM_TS_ETS_AAdA ||
         model == BM_TS_ETS_AAdM);
    const int has_seas = (model >= BM_TS_ETS_AAA);
    if (*a < 1e-4) *a = 1e-4;
    if (*a > 0.999) *a = 0.999;
    if (!has_trend) { *b = 0.0; *ph = 0.0; }
    else {
        if (*b < 0.0) *b = 0.0;
        if (*b > *a) *b = *a;
        if (!has_damp) *ph = 1.0;
        else {
            if (*ph < 0.50) *ph = 0.50;
            if (*ph > 1.0) *ph = 1.0;
        }
    }
    if (!has_seas) *ga = 0.0;
    else {
        if (*ga < 0.0) *ga = 0.0;
        if (*ga > 1.0 - *a) *ga = 1.0 - *a;
    }
}

static bm_status ets_one_series(const float *y, const float *init_st,
                                const bm_ts_ets_params *p, float *hp_out,
                                float *sse_out, float *aicc_out, float *fc_out,
                                float *var_out, float *resid_out,
                                float *states_out, double *sse_d_out,
                                ts_ssq_d *ssq_out)
{
    const uint32_t T = p->len, H = p->horizon;
    const bm_ts_ets_model model = p->model;
    const int has_trend = (model >= BM_TS_ETS_AAN);
    const int has_damp =
        (model == BM_TS_ETS_AAdN || model == BM_TS_ETS_AAdA ||
         model == BM_TS_ETS_AAdM);
    const int has_seas = (model >= BM_TS_ETS_AAA);
    const int mult_seas = (model == BM_TS_ETS_AAdM);
    const uint32_t m = has_seas ? p->season_len : 1u;

    uint32_t sf = 0u;
    for (uint32_t t = 0u; t < T; t++) {
        if (!isfinite(y[t])) sf |= TS_ST_NONFINITE;
        else if (mult_seas && !(y[t] > 0.0f)) sf |= TS_ST_RANGE;
    }
    if (init_st != NULL) {
        uint32_t nst = 2u + m;
        for (uint32_t i = 0u; i < nst; i++) {
            if (!isfinite(init_st[i])) sf |= TS_ST_NONFINITE;
        }
    }
    if (sf != 0u) return flags_to_status(sf);

    double l0 = 0.0, b0 = 0.0, s0[BM_TS_MAX_ETS_SEASON];
    bm_status ist = ets_init_state_d(y, T, m, model, init_st, &l0, &b0, s0);
    if (ist != BM_OK) return ist;

    double best_a = (double)p->alpha;
    double best_b = has_trend ? (double)p->beta : 0.0;
    double best_ga = has_seas ? (double)p->gamma : 0.0;
    double best_ph = has_trend ? (p->phi > 0.0f ? (double)p->phi : 1.0) : 0.0;
    if (!has_damp && has_trend) best_ph = 1.0;
    double best_sse = DBL_MAX;

    if (p->optimize == 0u) {
        if (!ets_eval_sse_d(y, T, m, model, l0, b0, s0, best_a, best_b,
                            best_ga, best_ph, &best_sse, NULL, NULL, NULL,
                            NULL)) {
            return BM_ERR_RANGE;
        }
    } else {
        const uint32_t G = p->grid_size > 0u ? p->grid_size : 128u;
        // NEON 4-wide fast path for additive models over grid candidates
        uint32_t g = 0u;
        if (!mult_seas) {
            for (; g + 4u <= G; g += 4u) {
                float af[4], bf[4], gf[4], pf[4];
                for (uint32_t j = 0u; j < 4u; j++) {
                    bm_ts_ets_grid_cand(model, g + j, &af[j], &bf[j], &gf[j],
                                        &pf[j]);
                }
                float32x4_t va = vld1q_f32(af);
                float32x4_t vb = vld1q_f32(bf);
                float32x4_t vg = vld1q_f32(gf);
                float32x4_t vp = vld1q_f32(pf);
                float32x4_t vl = vdupq_n_f32((float)l0);
                float32x4_t vbt = vdupq_n_f32((float)b0);
                float32x4_t vsse = vdupq_n_f32(0.0f);
                float32x4_t vsring[BM_TS_MAX_ETS_SEASON];
                if (has_seas) {
                    for (uint32_t k = 0u; k < m; k++) {
                        vsring[k] = vdupq_n_f32((float)s0[k]);
                    }
                }
                uint32_t sidx = 0u;
                for (uint32_t t = 0u; t < T; t++) {
                    float32x4_t vy = vdupq_n_f32(y[t]);
                    float32x4_t lt = has_trend ? vfmaq_f32(vl, vp, vbt) : vl;
                    float32x4_t yh = has_seas ? vaddq_f32(lt, vsring[sidx]) : lt;
                    float32x4_t ve = vsubq_f32(vy, yh);
                    vsse = vfmaq_f32(vsse, ve, ve);
                    vl = vfmaq_f32(lt, va, ve);
                    if (has_trend) vbt = vfmaq_f32(vmulq_f32(vp, vbt), vb, ve);
                    if (has_seas) {
                        vsring[sidx] = vfmaq_f32(vsring[sidx], vg, ve);
                        sidx++;
                        if (sidx == m) sidx = 0u;
                    }
                }
                float res[4];
                vst1q_f32(res, vsse);
                for (uint32_t j = 0u; j < 4u; j++) {
                    double sd = (double)res[j];
                    if (isfinite(sd) && sd < best_sse) {
                        best_sse = sd;
                        best_a = af[j]; best_b = bf[j];
                        best_ga = gf[j]; best_ph = pf[j];
                    }
                }
            }
        }
        for (; g < G; g++) {
            float af, bf, gf, pf;
            bm_ts_ets_grid_cand(model, g, &af, &bf, &gf, &pf);
            double sd = DBL_MAX;
            if (ets_eval_sse_d(y, T, m, model, l0, b0, s0, af, bf, gf, pf, &sd,
                               NULL, NULL, NULL, NULL)) {
                if (sd < best_sse) {
                    best_sse = sd;
                    best_a = af; best_b = bf; best_ga = gf; best_ph = pf;
                }
            }
        }
        if (!(best_sse < 0.5 * DBL_MAX)) return BM_ERR_RANGE;

        // Re-evaluate winner in exact double before optional Nelder-Mead polish
        if (!ets_eval_sse_d(y, T, m, model, l0, b0, s0, best_a, best_b, best_ga,
                            best_ph, &best_sse, NULL, NULL, NULL, NULL)) {
            return BM_ERR_RANGE;
        }

        // Optional deterministic Nelder-Mead simplex polish over active dimensions
        if (p->nm_iters > 0u) {
            uint32_t dim_opt = 1u + (has_trend ? 1u : 0u) +
                               (has_seas ? 1u : 0u) + (has_damp ? 1u : 0u);
            double simp[5][4];
            double fval[5];
            double x0[4] = {best_a, best_b, best_ga, best_ph};
            double step[4] = {0.06, 0.03, 0.05, 0.03};
            uint32_t active[4];
            uint32_t na = 0u;
            active[na++] = 0u;
            if (has_trend) active[na++] = 1u;
            if (has_seas) active[na++] = 2u;
            if (has_damp) active[na++] = 3u;
            memcpy(simp[0], x0, sizeof x0);
            fval[0] = best_sse;
            for (uint32_t i = 0u; i < dim_opt; i++) {
                memcpy(simp[i + 1u], x0, sizeof x0);
                uint32_t idx = active[i];
                simp[i + 1u][idx] += step[idx];
                ets_clamp_hp(model, &simp[i + 1u][0], &simp[i + 1u][1],
                             &simp[i + 1u][2], &simp[i + 1u][3]);
                double v = DBL_MAX;
                if (ets_eval_sse_d(y, T, m, model, l0, b0, s0, simp[i + 1u][0],
                                   simp[i + 1u][1], simp[i + 1u][2],
                                   simp[i + 1u][3], &v, NULL, NULL, NULL, NULL)) {
                    fval[i + 1u] = v;
                } else {
                    fval[i + 1u] = 1e300;
                }
            }
            for (uint32_t it = 0u; it < p->nm_iters; it++) {
                // Sort simplex vertices ascending by fval
                for (uint32_t i = 0u; i <= dim_opt; i++) {
                    uint32_t bi = i;
                    for (uint32_t j = i + 1u; j <= dim_opt; j++) {
                        if (fval[j] < fval[bi]) bi = j;
                    }
                    if (bi != i) {
                        double tf = fval[i]; fval[i] = fval[bi]; fval[bi] = tf;
                        double tx[4];
                        memcpy(tx, simp[i], sizeof tx);
                        memcpy(simp[i], simp[bi], sizeof tx);
                        memcpy(simp[bi], tx, sizeof tx);
                    }
                }
                double cent[4] = {0.0, 0.0, 0.0, 0.0};
                for (uint32_t i = 0u; i < dim_opt; i++) {
                    for (uint32_t d = 0u; d < 4u; d++) cent[d] += simp[i][d];
                }
                for (uint32_t d = 0u; d < 4u; d++) cent[d] /= (double)dim_opt;
                // Reflection
                double xr[4];
                for (uint32_t d = 0u; d < 4u; d++) {
                    xr[d] = cent[d] + 1.0 * (cent[d] - simp[dim_opt][d]);
                }
                ets_clamp_hp(model, &xr[0], &xr[1], &xr[2], &xr[3]);
                double fr = 1e300;
                (void)ets_eval_sse_d(y, T, m, model, l0, b0, s0, xr[0], xr[1],
                                     xr[2], xr[3], &fr, NULL, NULL, NULL, NULL);
                if (fr < fval[0]) {
                    double xe[4];
                    for (uint32_t d = 0u; d < 4u; d++) {
                        xe[d] = cent[d] + 2.0 * (xr[d] - cent[d]);
                    }
                    ets_clamp_hp(model, &xe[0], &xe[1], &xe[2], &xe[3]);
                    double fe = 1e300;
                    (void)ets_eval_sse_d(y, T, m, model, l0, b0, s0, xe[0],
                                         xe[1], xe[2], xe[3], &fe, NULL, NULL,
                                         NULL, NULL);
                    if (fe < fr) {
                        memcpy(simp[dim_opt], xe, sizeof xe);
                        fval[dim_opt] = fe;
                    } else {
                        memcpy(simp[dim_opt], xr, sizeof xr);
                        fval[dim_opt] = fr;
                    }
                } else if (fr < fval[dim_opt - 1u]) {
                    memcpy(simp[dim_opt], xr, sizeof xr);
                    fval[dim_opt] = fr;
                } else {
                    double xc[4];
                    for (uint32_t d = 0u; d < 4u; d++) {
                        xc[d] = cent[d] + 0.5 * (simp[dim_opt][d] - cent[d]);
                    }
                    ets_clamp_hp(model, &xc[0], &xc[1], &xc[2], &xc[3]);
                    double fc = 1e300;
                    (void)ets_eval_sse_d(y, T, m, model, l0, b0, s0, xc[0],
                                         xc[1], xc[2], xc[3], &fc, NULL, NULL,
                                         NULL, NULL);
                    if (fc < fval[dim_opt]) {
                        memcpy(simp[dim_opt], xc, sizeof xc);
                        fval[dim_opt] = fc;
                    } else {
                        for (uint32_t i = 1u; i <= dim_opt; i++) {
                            for (uint32_t d = 0u; d < 4u; d++) {
                                simp[i][d] = simp[0][d] +
                                             0.5 * (simp[i][d] - simp[0][d]);
                            }
                            ets_clamp_hp(model, &simp[i][0], &simp[i][1],
                                         &simp[i][2], &simp[i][3]);
                            double fv = 1e300;
                            (void)ets_eval_sse_d(y, T, m, model, l0, b0, s0,
                                                 simp[i][0], simp[i][1],
                                                 simp[i][2], simp[i][3], &fv,
                                                 NULL, NULL, NULL, NULL);
                            fval[i] = fv;
                        }
                    }
                }
            }
            for (uint32_t i = 0u; i <= dim_opt; i++) {
                if (fval[i] < best_sse) {
                    best_sse = fval[i];
                    best_a = simp[i][0]; best_b = simp[i][1];
                    best_ga = simp[i][2]; best_ph = simp[i][3];
                }
            }
        }
    }

    // Final exact pass recording final states and optional residuals
    double l_end = 0.0, b_end = 0.0, s_end[BM_TS_MAX_ETS_SEASON];
    memset(s_end, 0, sizeof s_end);
    if (!ets_eval_sse_d(y, T, m, model, l0, b0, s0, best_a, best_b, best_ga,
                        best_ph, &best_sse, &l_end, &b_end, s_end, resid_out)) {
        return BM_ERR_RANGE;
    }
    if (!isfinite((float)best_sse)) return BM_ERR_RANGE;

    if (hp_out != NULL) {
        hp_out[0] = (float)best_a;
        hp_out[1] = (float)best_b;
        hp_out[2] = (float)best_ga;
        hp_out[3] = (float)best_ph;
    }
    if (sse_out != NULL) *sse_out = (float)best_sse;
    if (sse_d_out != NULL) *sse_d_out = best_sse;

    // Exact Gaussian AICc = T * log(max(SSE / T, 1e-30)) + 2*k + 2*k*(k+1)/max(1, T-k-1)
    if (aicc_out != NULL) {
        uint32_t k_par = 2u + (has_trend ? 2u : 0u) + (has_damp ? 1u : 0u) +
                         (has_seas ? (m + 1u) : 0u);
        double sig2 = best_sse / (double)T;
        if (sig2 < 1e-30) sig2 = 1e-30;
        double aic = (double)T * log(sig2) + 2.0 * (double)k_par;
        double den = (T > k_par + 1u) ? (double)(T - k_par - 1u) : 1.0;
        double aicc = aic + (2.0 * (double)k_par * (double)(k_par + 1u)) / den;
        *aicc_out = (float)aicc;
    }

    if (states_out != NULL) {
        states_out[0] = (float)l_end;
        states_out[1] = (float)b_end;
        for (uint32_t k = 0u; k < m; k++) states_out[2u + k] = (float)s_end[k];
    }

    // Multi-horizon point forecasts and monotone analytical prediction variances
    double sig2_mle = best_sse / (double)T;
    double phi_sum = 0.0, phi_pow = 1.0;
    double c2_sum = 0.0;
    for (uint32_t h = 1u; h <= H; h++) {
        if (has_trend) {
            phi_pow *= best_ph;
            phi_sum += phi_pow;
        }
        double base = l_end + phi_sum * b_end;
        double fval;
        if (mult_seas) fval = base * s_end[(h - 1u) % m];
        else if (has_seas) fval = base + s_end[(h - 1u) % m];
        else fval = base;
        if (!isfinite((float)fval)) return BM_ERR_RANGE;
        if (fc_out != NULL) fc_out[h - 1u] = (float)fval;
        if (ssq_out != NULL) ssq_add_d(ssq_out, fval);

        if (var_out != NULL) {
            double vh = sig2_mle * (1.0 + c2_sum);
            if (!isfinite((float)vh)) return BM_ERR_RANGE;
            var_out[h - 1u] = (float)vh;
            double cj = best_a + (has_trend ? best_b * phi_sum : 0.0) +
                        ((has_seas && (h % m == 0u)) ? best_ga : 0.0);
            c2_sum += cj * cj;
        }
    }
    if (H == 0u && ssq_out != NULL) ssq_add_d(ssq_out, best_sse);
    return BM_OK;
}

typedef struct ets_job {
    const float *series, *init_states;
    float *params_out, *sse_out, *aicc_out, *forecast_out, *var_out;
    float *resid_out, *states_out;
    const bm_ts_ets_params *p;
    uint32_t b0, b1, n_parts;
    _Atomic uint32_t status_flags;
    double tot_sse[BM_SME_MAX_THREADS];
    ts_ssq_d ssq[BM_SME_MAX_THREADS];
} ets_job;

static void ets_worker(void *v, uint32_t pid)
{
    ets_job *J = (ets_job *)v;
    const bm_ts_ets_params *p = J->p;
    const uint32_t T = p->len, H = p->horizon;
    const uint32_t m = (p->model >= BM_TS_ETS_AAA) ? p->season_len : 1u;
    const uint32_t st_stride = 2u + m;
    double ss_tot = 0.0;
    ts_ssq_d acc = {0.0, 0.0, 0.0};

    for (uint32_t b = J->b0 + pid; b < J->b1; b += J->n_parts) {
        double sd = 0.0;
        bm_status st = ets_one_series(
            J->series + (size_t)b * T,
            J->init_states != NULL ? (J->init_states + (size_t)b * st_stride) : NULL,
            p,
            J->params_out != NULL ? (J->params_out + (size_t)b * 4u) : NULL,
            J->sse_out != NULL ? (J->sse_out + b) : NULL,
            J->aicc_out != NULL ? (J->aicc_out + b) : NULL,
            (J->forecast_out != NULL && H > 0u) ? (J->forecast_out + (size_t)b * H) : NULL,
            (J->var_out != NULL && H > 0u) ? (J->var_out + (size_t)b * H) : NULL,
            J->resid_out != NULL ? (J->resid_out + (size_t)b * T) : NULL,
            J->states_out != NULL ? (J->states_out + (size_t)b * st_stride) : NULL,
            &sd, &acc);
        if (st == BM_ERR_NONFINITE) atomic_fetch_or(&J->status_flags, TS_ST_NONFINITE);
        else if (st == BM_ERR_RANGE) atomic_fetch_or(&J->status_flags, TS_ST_RANGE);
        else if (st == BM_ERR_MEMORY) atomic_fetch_or(&J->status_flags, TS_ST_MEMORY);
        else ss_tot += sd;
    }
    J->tot_sse[pid] = ss_tot;
    J->ssq[pid] = acc;
}

TS_HIDDEN bm_status bm_ts_cpu_ets_range(
    const float *series, const float *init_states, float *params_out,
    float *sse_out, float *aicc_out, float *forecast_out, float *var_out,
    float *resid_out, float *states_out, const bm_ts_ets_params *params,
    uint32_t b0, uint32_t b1, double *tot_sse_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out)
{
    if (b0 >= b1) return BM_OK;
    const uint32_t span = b1 - b0;
    uint32_t n_parts = resolve_threads(params->threads, span, 1u);
    ets_job job;
    memset(&job, 0, sizeof job);
    job.series = series;
    job.init_states = init_states;
    job.params_out = params_out;
    job.sse_out = sse_out;
    job.aicc_out = aicc_out;
    job.forecast_out = forecast_out;
    job.var_out = var_out;
    job.resid_out = resid_out;
    job.states_out = states_out;
    job.p = params;
    job.b0 = b0;
    job.b1 = b1;
    job.n_parts = n_parts;
    atomic_init(&job.status_flags, 0u);

    if (n_parts > 1u) bm_sme_pool_run(ets_worker, &job, n_parts);
    else ets_worker(&job, 0u);

    uint32_t sf = atomic_load(&job.status_flags);
    if (sf != 0u) return flags_to_status(sf);

    double ts = 0.0;
    ts_ssq_d merged = {0.0, 0.0, 0.0};
    for (uint32_t i = 0u; i < n_parts; i++) {
        ts += job.tot_sse[i];
        ssq_merge_d(&merged, &job.ssq[i]);
    }
    if (tot_sse_out != NULL) *tot_sse_out = ts;
    if (ssq_sc_out != NULL) *ssq_sc_out = merged.sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = merged.ss;
    if (peak_out != NULL) *peak_out = merged.peak;
    return BM_OK;
}

bm_status bm_cpu_ts_ets_f32(const float *series, const float *init_states,
                            float *params_out, float *sse_out, float *aicc_out,
                            float *forecast_out, float *var_out,
                            float *resid_out, float *states_out,
                            const bm_ts_ets_params *params, bm_ts_info *info)
{
    bm_status st = bm_ts_ets_params_check(params);
    if (st != BM_OK) return st;
    if (series == NULL || sse_out == NULL) return BM_ERR_ARG;
    if (params->horizon > 0u && forecast_out == NULL) return BM_ERR_ARG;

    const uint32_t B = params->batch, T = params->len, H = params->horizon;
    const uint32_t m = (params->model >= BM_TS_ETS_AAA) ? params->season_len : 1u;
    const uint32_t st_stride = 2u + m;
    const size_t y_bytes = (size_t)B * T * sizeof(float);
    const size_t st_bytes = (size_t)B * st_stride * sizeof(float);
    const size_t hp_bytes = (size_t)B * 4u * sizeof(float);
    const size_t b_bytes = (size_t)B * sizeof(float);
    const size_t h_bytes = H > 0u ? (size_t)B * H * sizeof(float) : 0u;
    const ts_ptr_range outs[7] = {
        {params_out, params_out != NULL ? hp_bytes : 0u},
        {sse_out, b_bytes},
        {aicc_out, aicc_out != NULL ? b_bytes : 0u},
        {forecast_out, forecast_out != NULL ? h_bytes : 0u},
        {var_out, var_out != NULL ? h_bytes : 0u},
        {resid_out, resid_out != NULL ? y_bytes : 0u},
        {states_out, states_out != NULL ? st_bytes : 0u},
    };
    const ts_ptr_range ins[2] = {
        {series, y_bytes},
        {init_states, init_states != NULL ? st_bytes : 0u},
    };
    if (check_cpu_overlaps(outs, 7u, ins, 2u)) return BM_ERR_ARG;

    double ts = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_ts_cpu_ets_range(series, init_states, params_out, sse_out, aicc_out,
                             forecast_out, var_out, resid_out, states_out,
                             params, 0u, B, &ts, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->iters_used = params->optimize ? (params->grid_size ? params->grid_size : 128u) : 1u;
        info->total_value = ts;
        ts_ssq_d a = {sc, ss, pk};
        uint64_t cnt = (H > 0u) ? (uint64_t)B * H : (uint64_t)B;
        info->output_rms = ssq_rms_d(&a, cnt);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 6. Multi-Lag ACF, PACF (Durbin-Levinson), CCF & Robust Loess STL
// ---------------------------------------------------------------------------

static void stl_loess_1d_d(const double *y, const double *rho, uint32_t n,
                           uint32_t win, uint32_t deg, double *out)
{
    if (n == 0u) return;
    uint32_t w = (win < n) ? win : n;
    if (w < 1u) w = 1u;
    uint32_t half = w / 2u;

    for (uint32_t t = 0u; t < n; t++) {
        uint32_t lo, hi;
        if (w >= n) {
            lo = 0u; hi = n - 1u;
        } else if (t < half) {
            lo = 0u; hi = w - 1u;
        } else if (t + half >= n) {
            hi = n - 1u; lo = n - w;
        } else {
            lo = t - half; hi = t + half;
        }
        uint32_t d1 = t - lo, d2 = hi - t;
        double h = (double)((d1 > d2 ? d1 : d2) + 1u);
        double m0 = 0.0, m1 = 0.0, m2 = 0.0, m3 = 0.0, m4 = 0.0;
        double b0 = 0.0, b1 = 0.0, b2 = 0.0;
        for (uint32_t j = lo; j <= hi; j++) {
            double x = ((double)j - (double)t) / h;
            double ax = fabs(x);
            double t3 = 1.0 - ax * ax * ax;
            double wj = (t3 > 0.0) ? (t3 * t3 * t3) : 0.0;
            if (rho != NULL) wj *= rho[j];
            if (wj <= 0.0) continue;
            double yj = y[j];
            m0 += wj;
            b0 += wj * yj;
            if (deg >= 1u) {
                double wx = wj * x;
                double wx2 = wx * x;
                m1 += wx;
                m2 += wx2;
                b1 += wx * yj;
                if (deg >= 2u) {
                    m3 += wx2 * x;
                    m4 += wx2 * x * x;
                    b2 += wx2 * yj;
                }
            }
        }
        if (!(m0 > 1e-30)) {
            out[t] = y[t];
            continue;
        }
        if (deg == 0u) {
            out[t] = b0 / m0;
        } else if (deg == 1u) {
            double det = m0 * m2 - m1 * m1;
            if (fabs(det) > 1e-12 * m0 * m2) out[t] = (m2 * b0 - m1 * b1) / det;
            else out[t] = b0 / m0;
        } else {
            // Exact 3x3 symmetric Hankel normal equations solve for c0 (at x=0)
            double c00 = m2 * m4 - m3 * m3;
            double c01 = -(m1 * m4 - m2 * m3);
            double c02 = m1 * m3 - m2 * m2;
            double det = m0 * c00 + m1 * c01 + m2 * c02;
            double scale_det = m0 * m2 * m4;
            if (scale_det > 0.0 && fabs(det) > 1e-12 * scale_det) {
                out[t] = (c00 * b0 + c01 * b1 + c02 * b2) / det;
            } else {
                double det1 = m0 * m2 - m1 * m1;
                if (fabs(det1) > 1e-12 * m0 * m2) out[t] = (m2 * b0 - m1 * b1) / det1;
                else out[t] = b0 / m0;
            }
        }
    }
}

static void stl_ma_padded_d(const double *src, uint32_t n, uint32_t m,
                            uint32_t win, uint32_t deg, double *dst)
{
    // Exact seasonal-step finite-difference boundary padding preserves BOTH
    // any period-m periodic waveform and any degree-deg polynomial.
    const uint32_t half_l = win / 2u;
    const uint32_t half_r = win - 1u - half_l;
    const double inv_w = 1.0 / (double)win;
    for (uint32_t t = 0u; t < n; t++) {
        double sum = 0.0;
        for (int64_t off = -(int64_t)half_l; off <= (int64_t)half_r; off++) {
            int64_t idx = (int64_t)t + off;
            double val;
            if (idx >= 0 && idx < (int64_t)n) {
                val = src[idx];
            } else if (idx < 0) {
                int64_t i1 = idx + (int64_t)m;
                int64_t i2 = idx + 2 * (int64_t)m;
                int64_t i3 = idx + 3 * (int64_t)m;
                while (i1 < 0) { i1 += (int64_t)m; i2 += (int64_t)m; i3 += (int64_t)m; }
                if (deg >= 2u && i3 < (int64_t)n) {
                    val = 3.0 * src[i1] - 3.0 * src[i2] + src[i3];
                } else if (deg >= 1u && i2 < (int64_t)n) {
                    val = 2.0 * src[i1] - src[i2];
                } else {
                    val = src[i1 < (int64_t)n ? i1 : 0];
                }
            } else {
                int64_t i1 = idx - (int64_t)m;
                int64_t i2 = idx - 2 * (int64_t)m;
                int64_t i3 = idx - 3 * (int64_t)m;
                while (i1 >= (int64_t)n) { i1 -= (int64_t)m; i2 -= (int64_t)m; i3 -= (int64_t)m; }
                if (deg >= 2u && i3 >= 0) {
                    val = 3.0 * src[i1] - 3.0 * src[i2] + src[i3];
                } else if (deg >= 1u && i2 >= 0) {
                    val = 2.0 * src[i1] - src[i2];
                } else {
                    val = src[i1 >= 0 ? i1 : (int64_t)(n - 1u)];
                }
            }
            sum += val;
        }
        dst[t] = sum * inv_w;
    }
}

static int cmp_double_asc(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static bm_status acf_stl_one_series(const float *x_in, const float *y_in,
                                    float *acf_out, float *pacf_out,
                                    float *ccf_out, float *trend_out,
                                    float *seas_out, float *rem_out,
                                    const bm_ts_acf_stl_params *p,
                                    ts_ssq_d *ssq_out, double *lag1_sum_out)
{
    const uint32_t n = p->len;
    const uint32_t L = p->max_lag;
    uint32_t sf = scan_f32_finite(x_in, n);
    if (y_in != NULL) sf |= scan_f32_finite(y_in, n);
    if (sf != 0u) return flags_to_status(sf);

    const int need_acf = (acf_out != NULL || pacf_out != NULL);
    const int need_ccf = (ccf_out != NULL && y_in != NULL);
    const int need_stl =
        (trend_out != NULL || seas_out != NULL || rem_out != NULL);

    // Workspace for centered series, biased ACF, Durbin-Levinson, and STL arrays
    const uint32_t n_fft = (L > 128u && (need_acf || need_ccf))
                               ? next_pow2_u32(2u * n)
                               : 0u;
    size_t ws_d = (size_t)n * (need_stl ? 8u : 2u) +
                  (size_t)(L + 2u) * 3u +
                  (size_t)n_fft * 4u + 128u;
    int slot = -1;
    double *ws = (double *)ts_scratch_alloc(ws_d * sizeof(double), &slot);
    if (ws == NULL) return BM_ERR_MEMORY;
    double *cur = ws;
    double *xc = cur; cur += n;
    double *yc = cur; cur += n;
    double *r_biased = cur; cur += (L + 2u);
    double *phi_cur = cur; cur += (L + 2u);
    double *phi_nxt = cur; cur += (L + 2u);

    // Centered, scale-free normalized x (and y for CCF)
    double mean_x = 0.0;
    for (uint32_t i = 0u; i < n; i++) mean_x += (double)x_in[i];
    mean_x /= (double)n;
    double xmax = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        xc[i] = (double)x_in[i] - mean_x;
        double a = fabs(xc[i]);
        if (a > xmax) xmax = a;
    }
    double norm_x = 0.0;
    if (xmax > 0.0) {
        double ss = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            double r = xc[i] / xmax;
            ss += r * r;
        }
        norm_x = xmax * sqrt(ss);
    }
    int flat_x = !(norm_x > 0.0) || norm_x <= 1e-13 * sqrt((double)n) * fabs(mean_x);
    if (!flat_x) {
        for (uint32_t i = 0u; i < n; i++) xc[i] /= norm_x;
    }

    if (need_acf) {
        if (flat_x) {
            r_biased[0] = 1.0;
            for (uint32_t k = 1u; k <= L; k++) r_biased[k] = 0.0;
        } else if (n_fft > 0u) {
            double *fr = cur, *fi = cur + n_fft;
            memset(fr, 0, (size_t)n_fft * sizeof(double));
            memset(fi, 0, (size_t)n_fft * sizeof(double));
            memcpy(fr, xc, (size_t)n * sizeof(double));
            ts_fft_c64(fr, fi, n_fft, -1);
            for (uint32_t i = 0u; i < n_fft; i++) {
                fr[i] = fr[i] * fr[i] + fi[i] * fi[i];
                fi[i] = 0.0;
            }
            ts_fft_c64(fr, fi, n_fft, +1);
            double inv_n = 1.0 / (double)n_fft;
            r_biased[0] = 1.0;
            for (uint32_t k = 1u; k <= L; k++) {
                double rk = fr[k] * inv_n;
                if (rk > 1.0) rk = 1.0;
                if (rk < -1.0) rk = -1.0;
                r_biased[k] = rk;
            }
        } else {
            r_biased[0] = 1.0;
            for (uint32_t k = 1u; k <= L; k++) {
                uint32_t lim = n - k;
                double s = 0.0;
                uint32_t i = 0u;
                float64x2_t vacc = vdupq_n_f64(0.0);
                for (; i + 2u <= lim; i += 2u) {
                    vacc = vfmaq_f64(vacc, vld1q_f64(xc + i),
                                     vld1q_f64(xc + i + k));
                }
                s = vgetq_lane_f64(vacc, 0) + vgetq_lane_f64(vacc, 1);
                for (; i < lim; i++) s += xc[i] * xc[i + k];
                if (s > 1.0) s = 1.0;
                if (s < -1.0) s = -1.0;
                r_biased[k] = s;
            }
        }
        if (acf_out != NULL) {
            for (uint32_t k = 0u; k <= L; k++) {
                double v = r_biased[k];
                if (p->unbiased && k > 0u) v *= (double)n / (double)(n - k);
                acf_out[k] = (float)v;
                if (ssq_out != NULL) ssq_add_d(ssq_out, v);
            }
        }
        if (lag1_sum_out != NULL) *lag1_sum_out = (L >= 1u) ? r_biased[1] : 1.0;

        // Exact Durbin-Levinson recursion on biased PSD autocorrelations
        if (pacf_out != NULL) {
            pacf_out[0] = 1.0f;
            double v_err = 1.0;
            int stopped = 0;
            for (uint32_t k = 1u; k <= L; k++) {
                if (stopped || v_err <= 1e-12) {
                    pacf_out[k] = 0.0f;
                    stopped = 1;
                    continue;
                }
                double num = r_biased[k];
                for (uint32_t j = 1u; j < k; j++) {
                    num -= phi_cur[j] * r_biased[k - j];
                }
                double kap = num / v_err;
                if (kap >= 1.0 - 1e-7) kap = 1.0 - 1e-7;
                if (kap <= -1.0 + 1e-7) kap = -1.0 + 1e-7;
                pacf_out[k] = (float)kap;
                for (uint32_t j = 1u; j < k; j++) {
                    phi_nxt[j] = phi_cur[j] - kap * phi_cur[k - j];
                }
                phi_nxt[k] = kap;
                memcpy(phi_cur + 1u, phi_nxt + 1u, (size_t)k * sizeof(double));
                v_err *= (1.0 - kap * kap);
            }
        }
    }

    if (need_ccf) {
        double mean_y = 0.0;
        for (uint32_t i = 0u; i < n; i++) mean_y += (double)y_in[i];
        mean_y /= (double)n;
        double ymax = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            yc[i] = (double)y_in[i] - mean_y;
            double a = fabs(yc[i]);
            if (a > ymax) ymax = a;
        }
        double norm_y = 0.0;
        if (ymax > 0.0) {
            double ss = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                double r = yc[i] / ymax;
                ss += r * r;
            }
            norm_y = ymax * sqrt(ss);
        }
        int flat_y = !(norm_y > 0.0) || norm_y <= 1e-13 * sqrt((double)n) * fabs(mean_y);
        if (flat_x || flat_y) {
            for (uint32_t idx = 0u; idx <= 2u * L; idx++) ccf_out[idx] = 0.0f;
        } else {
            for (uint32_t i = 0u; i < n; i++) yc[i] /= norm_y;
            if (n_fft > 0u) {
                double *xr = cur, *xi = cur + n_fft;
                double *yr = cur + 2u * n_fft, *yi = cur + 3u * n_fft;
                memset(xr, 0, (size_t)n_fft * sizeof(double));
                memset(xi, 0, (size_t)n_fft * sizeof(double));
                memset(yr, 0, (size_t)n_fft * sizeof(double));
                memset(yi, 0, (size_t)n_fft * sizeof(double));
                memcpy(xr, xc, (size_t)n * sizeof(double));
                memcpy(yr, yc, (size_t)n * sizeof(double));
                ts_fft_c64(xr, xi, n_fft, -1);
                ts_fft_c64(yr, yi, n_fft, -1);
                // conj(X) * Y -> lag k >= 0 at index k, lag -k at index n_fft - k
                for (uint32_t i = 0u; i < n_fft; i++) {
                    double tr = xr[i] * yr[i] + xi[i] * yi[i];
                    double ti = xr[i] * yi[i] - xi[i] * yr[i];
                    xr[i] = tr;
                    xi[i] = ti;
                }
                ts_fft_c64(xr, xi, n_fft, +1);
                double inv_n = 1.0 / (double)n_fft;
                for (int64_t k = -(int64_t)L; k <= (int64_t)L; k++) {
                    uint32_t fi = (k >= 0) ? (uint32_t)k : (n_fft - (uint32_t)(-k));
                    double v = xr[fi] * inv_n;
                    uint32_t ak = (uint32_t)(k >= 0 ? k : -k);
                    if (p->unbiased && ak > 0u) v *= (double)n / (double)(n - ak);
                    ccf_out[(uint32_t)(k + (int64_t)L)] = (float)v;
                }
            } else {
                for (int64_t k = -(int64_t)L; k <= (int64_t)L; k++) {
                    double s = 0.0;
                    uint32_t ak = (uint32_t)(k >= 0 ? k : -k);
                    uint32_t lim = n - ak;
                    if (k >= 0) {
                        for (uint32_t i = 0u; i < lim; i++) s += xc[i] * yc[i + ak];
                    } else {
                        for (uint32_t i = 0u; i < lim; i++) s += xc[i + ak] * yc[i];
                    }
                    if (p->unbiased && ak > 0u) s *= (double)n / (double)(n - ak);
                    ccf_out[(uint32_t)(k + (int64_t)L)] = (float)s;
                }
            }
        }
    }

    if (need_stl) {
        double *stl_base = cur + (size_t)n_fft * 4u;
        double *Y = stl_base;
        double *T_arr = stl_base + n;
        double *S_arr = stl_base + 2u * n;
        double *rho = stl_base + 3u * n;
        double *tmp0 = stl_base + 4u * n;
        double *tmp1 = stl_base + 5u * n;

        for (uint32_t i = 0u; i < n; i++) {
            Y[i] = (double)x_in[i];
            T_arr[i] = 0.0;
            S_arr[i] = 0.0;
            rho[i] = 1.0;
        }
        const uint32_t per = p->period;
        const uint32_t deg = p->loess_degree;
        const uint32_t s_win = p->seasonal_window > 0u ? p->seasonal_window : 7u;
        uint32_t t_win = p->trend_window;
        if (t_win == 0u) {
            if (per >= 2u) {
                double tw = ceil(1.5 * (double)per / (1.0 - 1.5 / (double)s_win));
                t_win = (uint32_t)tw;
                if ((t_win & 1u) == 0u) t_win++;
                if (t_win < 3u) t_win = 3u;
            } else {
                t_win = (n >= 21u) ? 21u : ((n - 1u) | 1u);
                if (t_win < 3u) t_win = 3u;
            }
        }
        const uint32_t n_in = p->inner_iters > 0u ? p->inner_iters : 2u;
        const uint32_t n_out = p->outer_iters;

        for (uint32_t out_it = 0u; out_it <= n_out; out_it++) {
            for (uint32_t in_it = 0u; in_it < n_in; in_it++) {
                if (per >= 2u) {
                    // 1. Detrend & 2. Cycle-subseries Loess smoothing -> tmp0 (C)
                    for (uint32_t ph = 0u; ph < per; ph++) {
                        uint32_t cnt = (n - 1u - ph) / per + 1u;
                        for (uint32_t c = 0u; c < cnt; c++) {
                            uint32_t idx = ph + c * per;
                            tmp1[c] = Y[idx] - T_arr[idx];
                            S_arr[c] = rho[idx]; // borrow S_arr[0..cnt-1] for sub-weights
                        }
                        stl_loess_1d_d(tmp1, S_arr, cnt, s_win, deg, yc);
                        for (uint32_t c = 0u; c < cnt; c++) {
                            tmp0[ph + c * per] = yc[c];
                        }
                    }
                    // 3. Low-pass MA(per) -> MA(per) -> MA(3) -> Loess_deg(per|1)
                    stl_ma_padded_d(tmp0, n, per, per, deg, tmp1);
                    stl_ma_padded_d(tmp1, n, per, per, deg, yc);
                    stl_ma_padded_d(yc, n, per, 3u, deg, tmp1);
                    uint32_t lp_win = (per | 1u);
                    if (lp_win < 3u) lp_win = 3u;
                    stl_loess_1d_d(tmp1, NULL, n, lp_win, deg, yc);
                    double smean = 0.0;
                    for (uint32_t i = 0u; i < n; i++) {
                        S_arr[i] = tmp0[i] - yc[i];
                        smean += S_arr[i];
                    }
                    smean /= (double)n;
                    for (uint32_t i = 0u; i < n; i++) S_arr[i] -= smean;
                } else {
                    for (uint32_t i = 0u; i < n; i++) S_arr[i] = 0.0;
                }
                // 4. Deseasonalize & Loess trend smoothing
                for (uint32_t i = 0u; i < n; i++) tmp0[i] = Y[i] - S_arr[i];
                stl_loess_1d_d(tmp0, rho, n, t_win, deg, T_arr);
            }
            // Robustness Tukey bisquare weights
            if (out_it < n_out) {
                for (uint32_t i = 0u; i < n; i++) {
                    tmp0[i] = fabs(Y[i] - T_arr[i] - S_arr[i]);
                    tmp1[i] = tmp0[i];
                }
                qsort(tmp1, n, sizeof(double), cmp_double_asc);
                double med = (n & 1u) != 0u
                                 ? tmp1[n / 2u]
                                 : 0.5 * (tmp1[n / 2u - 1u] + tmp1[n / 2u]);
                double h6 = 6.0 * med;
                if (h6 > 1e-12) {
                    for (uint32_t i = 0u; i < n; i++) {
                        double u = tmp0[i] / h6;
                        if (u >= 1.0) rho[i] = 0.0;
                        else {
                            double q = 1.0 - u * u;
                            rho[i] = q * q;
                        }
                    }
                } else {
                    for (uint32_t i = 0u; i < n; i++) rho[i] = 1.0;
                }
            }
        }
        for (uint32_t i = 0u; i < n; i++) {
            float tf = (float)T_arr[i];
            float sf_v = (float)S_arr[i];
            float rf = (float)((double)x_in[i] - (double)tf - (double)sf_v);
            if (trend_out != NULL) trend_out[i] = tf;
            if (seas_out != NULL) seas_out[i] = sf_v;
            if (rem_out != NULL) rem_out[i] = rf;
            if (ssq_out != NULL && acf_out == NULL) ssq_add_d(ssq_out, (double)tf);
        }
    }

    ts_scratch_free(ws, slot);
    return BM_OK;
}

typedef struct acf_stl_job {
    const float *series_x, *series_y;
    float *acf_out, *pacf_out, *ccf_out, *trend_out, *seas_out, *rem_out;
    const bm_ts_acf_stl_params *p;
    uint32_t b0, b1, n_parts;
    _Atomic uint32_t status_flags;
    double lag1_sum[BM_SME_MAX_THREADS];
    ts_ssq_d ssq[BM_SME_MAX_THREADS];
} acf_stl_job;

static void acf_stl_worker(void *v, uint32_t pid)
{
    acf_stl_job *J = (acf_stl_job *)v;
    const bm_ts_acf_stl_params *p = J->p;
    const uint32_t n = p->len, l1 = p->max_lag + 1u, l2 = 2u * p->max_lag + 1u;
    double lsum = 0.0;
    ts_ssq_d acc = {0.0, 0.0, 0.0};
    for (uint32_t b = J->b0 + pid; b < J->b1; b += J->n_parts) {
        double lg = 0.0;
        bm_status st = acf_stl_one_series(
            J->series_x + (size_t)b * n,
            J->series_y != NULL ? (J->series_y + (size_t)b * n) : NULL,
            J->acf_out != NULL ? (J->acf_out + (size_t)b * l1) : NULL,
            J->pacf_out != NULL ? (J->pacf_out + (size_t)b * l1) : NULL,
            J->ccf_out != NULL ? (J->ccf_out + (size_t)b * l2) : NULL,
            J->trend_out != NULL ? (J->trend_out + (size_t)b * n) : NULL,
            J->seas_out != NULL ? (J->seas_out + (size_t)b * n) : NULL,
            J->rem_out != NULL ? (J->rem_out + (size_t)b * n) : NULL, p, &acc,
            &lg);
        if (st == BM_ERR_NONFINITE) atomic_fetch_or(&J->status_flags, TS_ST_NONFINITE);
        else if (st == BM_ERR_RANGE) atomic_fetch_or(&J->status_flags, TS_ST_RANGE);
        else if (st == BM_ERR_MEMORY) atomic_fetch_or(&J->status_flags, TS_ST_MEMORY);
        else lsum += lg;
    }
    J->lag1_sum[pid] = lsum;
    J->ssq[pid] = acc;
}

TS_HIDDEN bm_status bm_ts_cpu_acf_stl_range(
    const float *series_x, const float *series_y, float *acf_out,
    float *pacf_out, float *ccf_out, float *trend_out, float *seasonal_out,
    float *remainder_out, const bm_ts_acf_stl_params *params, uint32_t b0,
    uint32_t b1, double *lag1_sum_out, double *ssq_sc_out, double *ssq_ss_out,
    double *peak_out)
{
    if (b0 >= b1) return BM_OK;
    const uint32_t span = b1 - b0;
    uint32_t n_parts = resolve_threads(params->threads, span, 1u);
    acf_stl_job job;
    memset(&job, 0, sizeof job);
    job.series_x = series_x;
    job.series_y = series_y;
    job.acf_out = acf_out;
    job.pacf_out = pacf_out;
    job.ccf_out = ccf_out;
    job.trend_out = trend_out;
    job.seas_out = seasonal_out;
    job.rem_out = remainder_out;
    job.p = params;
    job.b0 = b0;
    job.b1 = b1;
    job.n_parts = n_parts;
    atomic_init(&job.status_flags, 0u);

    if (n_parts > 1u) bm_sme_pool_run(acf_stl_worker, &job, n_parts);
    else acf_stl_worker(&job, 0u);

    uint32_t sf = atomic_load(&job.status_flags);
    if (sf != 0u) return flags_to_status(sf);

    double ls = 0.0;
    ts_ssq_d merged = {0.0, 0.0, 0.0};
    for (uint32_t i = 0u; i < n_parts; i++) {
        ls += job.lag1_sum[i];
        ssq_merge_d(&merged, &job.ssq[i]);
    }
    if (lag1_sum_out != NULL) *lag1_sum_out = ls;
    if (ssq_sc_out != NULL) *ssq_sc_out = merged.sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = merged.ss;
    if (peak_out != NULL) *peak_out = merged.peak;
    return BM_OK;
}

bm_status bm_cpu_ts_acf_stl_f32(const float *series_x, const float *series_y,
                                float *acf_out, float *pacf_out, float *ccf_out,
                                float *trend_out, float *seasonal_out,
                                float *remainder_out,
                                const bm_ts_acf_stl_params *params,
                                bm_ts_info *info)
{
    bm_status st = bm_ts_acf_stl_params_check(params);
    if (st != BM_OK) return st;
    if (series_x == NULL) return BM_ERR_ARG;
    if (acf_out == NULL && pacf_out == NULL && ccf_out == NULL &&
        trend_out == NULL && seasonal_out == NULL && remainder_out == NULL) {
        return BM_ERR_ARG;
    }
    if (ccf_out != NULL && series_y == NULL) return BM_ERR_ARG;

    const uint32_t B = params->batch, N = params->len, L = params->max_lag;
    const size_t x_bytes = (size_t)B * N * sizeof(float);
    const size_t acf_bytes = (size_t)B * (L + 1u) * sizeof(float);
    const size_t ccf_bytes = (size_t)B * (2u * L + 1u) * sizeof(float);
    const ts_ptr_range outs[6] = {
        {acf_out, acf_out != NULL ? acf_bytes : 0u},
        {pacf_out, pacf_out != NULL ? acf_bytes : 0u},
        {ccf_out, ccf_out != NULL ? ccf_bytes : 0u},
        {trend_out, trend_out != NULL ? x_bytes : 0u},
        {seasonal_out, seasonal_out != NULL ? x_bytes : 0u},
        {remainder_out, remainder_out != NULL ? x_bytes : 0u},
    };
    const ts_ptr_range ins[2] = {
        {series_x, x_bytes},
        {series_y, series_y != NULL ? x_bytes : 0u},
    };
    if (check_cpu_overlaps(outs, 6u, ins, 2u)) return BM_ERR_ARG;

    double ls = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_ts_cpu_acf_stl_range(series_x, series_y, acf_out, pacf_out, ccf_out,
                                 trend_out, seasonal_out, remainder_out, params,
                                 0u, B, &ls, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->aux_count = L + 1u;
        info->total_value = ls / (double)B;
        ts_ssq_d a = {sc, ss, pk};
        uint64_t cnt = acf_out != NULL ? (uint64_t)B * (L + 1u) : (uint64_t)B * N;
        info->output_rms = ssq_rms_d(&a, cnt);
        info->output_peak = pk;
    }
    return BM_OK;
}
