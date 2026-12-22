// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "linalg_pool.h"
#include <baremetal/neuro.h>
#include <baremetal/sme.h>

#pragma clang fp contract(off)

#define HIDDEN __attribute__((visibility("hidden")))

#define NEURO_PI_F 3.14159265358979323846f
#define NEURO_TWO_PI_F 6.28318530717958647692f
#define NEURO_INV_TWO_PI_F 0.15915494309189533577f

// Balloon-Windkessel 3T hemodynamic constants (Friston et al. 2003).
#define BW_KAPPA 0.65f
#define BW_GAMMA 0.41f
#define BW_TAU0 0.98f
#define BW_ALPHA 0.32f
#define BW_INV_ALPHA 3.125f
#define BW_E0 0.34f
#define BW_V0 0.02f
#define BW_K1 (7.0f * BW_E0)
#define BW_K2 2.0f
#define BW_K3 (2.0f * BW_E0 - 0.2f)

// ---------------------------------------------------------------------------
// Per-thread scratch with pthread_key_t destructor (zero thread-exit leaks)
// ---------------------------------------------------------------------------

typedef struct neuro_tls_buf {
    void *ptr;
    size_t cap;
} neuro_tls_buf;

static pthread_once_t g_neuro_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_neuro_tls_key;

static void neuro_tls_dtor(void *p)
{
    neuro_tls_buf *b = (neuro_tls_buf *)p;
    if (b != NULL) {
        free(b->ptr);
        free(b);
    }
}

static void neuro_tls_init(void)
{
    (void)pthread_key_create(&g_neuro_tls_key, neuro_tls_dtor);
}

static void *neuro_tls_get(size_t bytes)
{
    if (bytes < 64u) bytes = 64u;
    pthread_once(&g_neuro_tls_once, neuro_tls_init);
    neuro_tls_buf *b = (neuro_tls_buf *)pthread_getspecific(g_neuro_tls_key);
    if (b == NULL) {
        b = (neuro_tls_buf *)calloc(1u, sizeof *b);
        if (b == NULL) return NULL;
        if (pthread_setspecific(g_neuro_tls_key, b) != 0) {
            free(b);
            return NULL;
        }
    }
    if (b->cap < bytes) {
        void *np = realloc(b->ptr, bytes);
        if (np == NULL) return NULL;
        b->ptr = np;
        b->cap = bytes;
    }
    return b->ptr;
}

// ---------------------------------------------------------------------------
// Common helpers, status priority (NONFINITE > RANGE), and overlap checks
// ---------------------------------------------------------------------------

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline void atomic_record_err(_Atomic int *slot, bm_status st)
{
    if (st == BM_OK) return;
    int cur = atomic_load_explicit(slot, memory_order_relaxed);
    for (;;) {
        bm_status m = merge_err((bm_status)cur, st);
        if ((int)m == cur) break;
        if (atomic_compare_exchange_weak_explicit(
                slot, &cur, (int)m, memory_order_relaxed,
                memory_order_relaxed)) {
            break;
        }
    }
}

typedef struct neuro_ptr_range {
    const void *ptr;
    size_t len;
} neuro_ptr_range;

static inline int ptr_ranges_overlap(neuro_ptr_range a, neuro_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    const uintptr_t ua = (uintptr_t)a.ptr;
    const uintptr_t ub = (uintptr_t)b.ptr;
    if (ua < ub) return (ub - ua) < a.len;
    return (ua - ub) < b.len;
}

static int check_ptr_overlaps(const neuro_ptr_range *outs, size_t n_outs,
                              const neuro_ptr_range *ins, size_t n_ins)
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

static uint32_t resolve_threads(const bm_neuro_params *params, uint64_t work)
{
    if (params != NULL && params->threads > 0u) return params->threads;
    const size_t cap =
        work > (1ull << 30) ? (size_t)(1ull << 30) : (size_t)work;
    uint32_t nt = bm_linalg_parts_for(cap);
    if (nt == 0u) nt = 1u;
    if (nt > BM_NEURO_MAX_THREADS) nt = BM_NEURO_MAX_THREADS;
    return nt;
}

typedef struct scan_nf_ctx {
    const float *const *ptrs;
    size_t n_ptrs;
    size_t count;
    _Atomic int has_nf;
} scan_nf_ctx;

static void scan_nf_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    scan_nf_ctx *c = (scan_nf_ctx *)arg;
    const size_t a = (size_t)(((uint64_t)c->count * idx) / chunks);
    const size_t b = (size_t)(((uint64_t)c->count * (idx + 1u)) / chunks);
    if (a >= b) return;
    const float32x4_t inf_v = vdupq_n_f32(INFINITY);
    for (size_t p = 0u; p < c->n_ptrs; p++) {
        const float *arr = c->ptrs[p];
        if (arr == NULL) continue;
        if (atomic_load_explicit(&c->has_nf, memory_order_relaxed) != 0) return;
        size_t i = a;
        uint32x4_t ok = vdupq_n_u32(0xFFFFFFFFu);
        for (; i + 4u <= b; i += 4u) {
            const float32x4_t v = vld1q_f32(arr + i);
            ok = vandq_u32(ok, vcltq_f32(vabsq_f32(v), inf_v));
        }
        if (vminvq_u32(ok) == 0u) {
            atomic_store_explicit(&c->has_nf, 1, memory_order_relaxed);
            return;
        }
        for (; i < b; i++) {
            if (!isfinite(arr[i])) {
                atomic_store_explicit(&c->has_nf, 1, memory_order_relaxed);
                return;
            }
        }
    }
}

static bm_status scan_arrays_nonfin_parallel(const float *const *ptrs,
                                             size_t n_ptrs, size_t count,
                                             uint32_t threads)
{
    if (count == 0u || n_ptrs == 0u) return BM_OK;
    scan_nf_ctx ctx = {ptrs, n_ptrs, count, 0};
    if (threads <= 1u || count < 16384u) {
        scan_nf_worker(&ctx, 0u, 1u);
    } else {
        uint32_t chunks = threads * 2u;
        if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
        bm_pool_run(scan_nf_worker, &ctx, threads, chunks);
    }
    return atomic_load_explicit(&ctx.has_nf, memory_order_relaxed)
               ? BM_ERR_NONFINITE
               : BM_OK;
}

static void vec_stats_f32(const float *a, size_t n, double *rms_out,
                          double *peak_out)
{
    double pk = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double v = fabs((double)a[i]);
        if (v > pk) pk = v;
    }
    double rms = 0.0;
    if (pk > 0.0 && n > 0u) {
        double ssq = 0.0;
        for (size_t i = 0u; i < n; i++) {
            const double q = (double)a[i] / pk;
            ssq += q * q;
        }
        rms = pk * sqrt(ssq / (double)n);
    }
    *rms_out = rms;
    *peak_out = pk;
}

// Overflow- and underflow-safe Euclidean norm of a float vector via direct / m.
static float safe_norm_f32(const float *a, size_t n)
{
    float m = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        const float v = fabsf(a[i]);
        if (!isfinite(v)) return NAN;
        if (v > m) m = v;
    }
    if (m == 0.0f) return 0.0f;
    double ssq = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double q = (double)a[i] / (double)m;
        ssq += q * q;
    }
    return (float)((double)m * sqrt(ssq));
}

// Pure normal-mode NEON 4-wide expf accurate to ~1 ULP across [-87, +88].
static inline float32x4_t neon_expf4(float32x4_t x)
{
    const float32x4_t lo = vdupq_n_f32(-87.336544f);
    const float32x4_t hi = vdupq_n_f32(88.722839f);
    const uint32x4_t under = vcltq_f32(x, lo);
    x = vmaxq_f32(vminq_f32(x, hi), lo);
    const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
    const float32x4_t kf = vrndnq_f32(vmulq_f32(x, log2e));
    const int32x4_t ki = vcvtq_s32_f32(kf);
    const float32x4_t r = vfmsq_f32(vfmsq_f32(x, kf, ln2_hi), kf, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    const float32x4_t r2 = vmulq_f32(r, r);
    const float32x4_t poly =
        vaddq_f32(vdupq_n_f32(1.0f), vfmaq_f32(r, r2, p));
    const int32x4_t pow2i = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
    const float32x4_t res = vmulq_f32(poly, vreinterpretq_f32_s32(pow2i));
    return vbslq_f32(under, vdupq_n_f32(0.0f), res);
}

// Pure normal-mode NEON 4-wide sincos (Cody-Waite reduction for |x| <= 1e5,
// scalar libm fallback for huge angles).
static inline void neon_sincosf4(float32x4_t x, float32x4_t *s_out,
                                 float32x4_t *c_out)
{
    const uint32x4_t big = vcgtq_f32(vabsq_f32(x), vdupq_n_f32(1e5f));
    if (vmaxvq_u32(big) != 0u) {
        float xv[4], sv[4], cv[4];
        vst1q_f32(xv, x);
        for (int k = 0; k < 4; k++) {
            sv[k] = sinf(xv[k]);
            cv[k] = cosf(xv[k]);
        }
        *s_out = vld1q_f32(sv);
        *c_out = vld1q_f32(cv);
        return;
    }
    const float32x4_t inv_pio2 = vdupq_n_f32(0.63661977236758134308f);
    const float32x4_t pio2_1 = vdupq_n_f32(1.57079625129699707031f);
    const float32x4_t pio2_2 = vdupq_n_f32(7.54978941586159635335e-8f);
    const float32x4_t pio2_3 = vdupq_n_f32(5.39030252995776476554e-15f);
    const float32x4_t qf = vrndnq_f32(vmulq_f32(x, inv_pio2));
    const int32x4_t qi = vcvtq_s32_f32(qf);
    float32x4_t r = vfmsq_f32(x, qf, pio2_1);
    r = vfmsq_f32(r, qf, pio2_2);
    r = vfmsq_f32(r, qf, pio2_3);
    const float32x4_t r2 = vmulq_f32(r, r);
    // Minimax odd polynomial for sin(r) on [-pi/4, pi/4].
    float32x4_t sp = vdupq_n_f32(-1.9515295891e-4f);
    sp = vfmaq_f32(vdupq_n_f32(8.3321608736e-3f), sp, r2);
    sp = vfmaq_f32(vdupq_n_f32(-1.6666654611e-1f), sp, r2);
    const float32x4_t sr = vfmaq_f32(r, vmulq_f32(r, r2), sp);
    // Minimax even polynomial for cos(r) on [-pi/4, pi/4].
    float32x4_t cp = vdupq_n_f32(2.443315711809948e-5f);
    cp = vfmaq_f32(vdupq_n_f32(-1.388731625493765e-3f), cp, r2);
    cp = vfmaq_f32(vdupq_n_f32(4.166664568298827e-2f), cp, r2);
    const float32x4_t cr =
        vfmaq_f32(vfmsq_f32(vdupq_n_f32(1.0f), vdupq_n_f32(0.5f), r2),
                  vmulq_f32(r2, r2), cp);
    const uint32x4_t bit0 =
        vtstq_u32(vreinterpretq_u32_s32(qi), vdupq_n_u32(1u));
    const uint32x4_t bit1 =
        vtstq_u32(vreinterpretq_u32_s32(qi), vdupq_n_u32(2u));
    float32x4_t s = vbslq_f32(bit0, cr, sr);
    float32x4_t c = vbslq_f32(bit0, sr, cr);
    const uint32x4_t neg_s = bit1;
    const uint32x4_t neg_c = veorq_u32(bit0, bit1);
    *s_out = vbslq_f32(neg_s, vnegq_f32(s), s);
    *c_out = vbslq_f32(neg_c, vnegq_f32(c), c);
}

// Singularity-safe u / (1 - exp(-u)) using Taylor expansion near u = 0.
static inline float exprel_inv_f32(float u)
{
    if (!isfinite(u)) return NAN;
    if (fabsf(u) < 1e-2f) {
        const float u2 = u * u;
        return 1.0f + u * (0.5f + u * ((1.0f / 12.0f) - u2 * (1.0f / 720.0f)));
    }
    if (u < -80.0f) return 0.0f;
    if (u > 80.0f) return u;
    return u / (1.0f - expf(-u));
}

static inline float32x4_t neon_exprel_inv_f32(float32x4_t u)
{
    const float32x4_t u2 = vmulq_f32(u, u);
    const float32x4_t taylor = vfmaq_f32(
        vdupq_n_f32(1.0f), u,
        vfmaq_f32(vdupq_n_f32(0.5f), u,
                  vfmsq_f32(vdupq_n_f32(1.0f / 12.0f), u2,
                            vdupq_n_f32(1.0f / 720.0f))));
    const float32x4_t emu = neon_expf4(vnegq_f32(u));
    const float32x4_t denom = vsubq_f32(vdupq_n_f32(1.0f), emu);
    const uint32x4_t near0 = vcltq_f32(vabsq_f32(u), vdupq_n_f32(1e-2f));
    const uint32x4_t tiny = vcltq_f32(u, vdupq_n_f32(-80.0f));
    const uint32x4_t huge = vcgtq_f32(u, vdupq_n_f32(80.0f));
    const float32x4_t safe_den = vbslq_f32(
        vorrq_u32(near0, vorrq_u32(tiny, huge)), vdupq_n_f32(1.0f), denom);
    float32x4_t res = vdivq_f32(u, safe_den);
    res = vbslq_f32(tiny, vdupq_n_f32(0.0f), res);
    res = vbslq_f32(huge, u, res);
    res = vbslq_f32(near0, taylor, res);
    return res;
}

// Pure normal-mode NEON fallback SGEMM: C[m x n] = A[m x k] * B[k x n].
static void neon_sgemm_fallback(size_t m, size_t n, size_t k, const float *a,
                                const float *b, float *c)
{
    for (size_t i = 0u; i < m; i++) {
        float *ci = c + i * n;
        memset(ci, 0, n * sizeof(float));
        const float *ai = a + i * k;
        for (size_t p = 0u; p < k; p++) {
            const float aip = ai[p];
            const float *bp = b + p * n;
            const float32x4_t av = vdupq_n_f32(aip);
            size_t j = 0u;
            for (; j + 4u <= n; j += 4u) {
                float32x4_t cv = vld1q_f32(ci + j);
                cv = vfmaq_f32(cv, av, vld1q_f32(bp + j));
                vst1q_f32(ci + j, cv);
            }
            for (; j < n; j++) ci[j] = fmaf(aip, bp[j], ci[j]);
        }
    }
}

static bm_status neuro_sgemm(size_t m, size_t n, size_t k, const float *a,
                             const float *b, float *c, uint32_t threads)
{
    if (m == 0u || n == 0u) return BM_OK;
    if (k == 0u) {
        memset(c, 0, m * n * sizeof(float));
        return BM_OK;
    }
    if (bm_sme_present()) {
        uint32_t nt = threads == 1u ? 1u : 0u;
        bm_status st = bm_sme_sgemm(m, n, k, a, b, c, nt);
        if (st == BM_OK) return BM_OK;
        if (st != BM_ERR_UNSUPPORTED) return st;
    }
    neon_sgemm_fallback(m, n, k, a, b, c);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Descriptor Defaults, Steady State, and Validation (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_neuro_snn_desc bm_neuro_snn_desc_default(uint32_t n_neurons,
                                            uint32_t n_synapses,
                                            uint32_t n_steps,
                                            bm_neuro_snn_model model)
{
    bm_neuro_snn_desc d;
    memset(&d, 0, sizeof d);
    d.n_neurons = n_neurons;
    d.n_synapses = n_synapses;
    d.n_steps = n_steps;
    d.model = model;
    if (model == BM_NEURO_SNN_ADEX) {
        d.refrac_steps = 40u;
        d.dt = 0.05f;
        d.c_m = 200.0f;
        d.g_l = 10.0f;
        d.e_l = -70.0f;
        d.e_exc = 0.0f;
        d.e_inh = -80.0f;
        d.tau_exc = 5.0f;
        d.tau_inh = 10.0f;
        d.v_thresh = 0.0f;
        d.v_reset = -58.0f;
        d.v_t = -50.0f;
        d.delta_t = 2.0f;
        d.tau_w = 144.0f;
        d.a_adapt = 4.0f;
        d.b_adapt = 80.5f;
    } else {
        d.refrac_steps = 40u;
        d.dt = 0.05f;
        d.c_m = 1.0f;
        d.g_l = 0.3f;
        d.e_l = -54.40093f;
        d.g_na = 120.0f;
        d.e_na = 50.0f;
        d.g_k = 36.0f;
        d.e_k = -77.0f;
        d.e_exc = 0.0f;
        d.e_inh = -80.0f;
        d.tau_exc = 5.0f;
        d.tau_inh = 10.0f;
        d.v_thresh = 0.0f;
        d.v_reset = -65.0f;
        d.v_t = -50.0f;
        d.delta_t = 2.0f;
        d.tau_w = 144.0f;
    }
    return d;
}

bm_neuro_connectome_desc bm_neuro_connectome_desc_default(
    uint32_t n_realizations, uint32_t n_regions, uint32_t n_steps,
    bm_neuro_conn_model model)
{
    bm_neuro_connectome_desc d;
    memset(&d, 0, sizeof d);
    d.n_realizations = n_realizations;
    d.n_regions = n_regions;
    d.n_steps = n_steps;
    d.model = model;
    if (model == BM_NEURO_CONN_WILSON_COWAN) {
        d.dt = 0.01f;
        d.coupling_k = 0.5f;
        d.tau_e = 0.01f;
        d.tau_i = 0.02f;
        d.c_ee = 12.0f;
        d.c_ei = 4.0f;
        d.c_ie = 13.0f;
        d.c_ii = 11.0f;
        d.sig_a = 1.2f;
        d.sig_theta = 2.8f;
    } else {
        d.dt = 0.01f;
        d.coupling_k = 2.0f;
        d.tau_e = 0.01f;
        d.tau_i = 0.02f;
        d.sig_a = 1.0f;
    }
    return d;
}

void bm_neuro_hh_steady_state(float v_mv, float *m_inf, float *h_inf,
                              float *n_inf)
{
    const double vd = (double)v_mv;
    const double um = (vd + 40.0) * 0.1;
    double am;
    if (fabs(um) < 1e-3) {
        const double u2 = um * um;
        am = 1.0 + um * (0.5 + um * ((1.0 / 12.0) - u2 * (1.0 / 720.0)));
    } else if (um < -80.0) {
        am = 0.0;
    } else if (um > 80.0) {
        am = um;
    } else {
        am = um / (-expm1(-um));
    }
    const double bm = 4.0 * exp(-(vd + 65.0) / 18.0);
    const double ah = 0.07 * exp(-(vd + 65.0) / 20.0);
    const double bh = 1.0 / (1.0 + exp(-(vd + 35.0) * 0.1));
    const double un = (vd + 55.0) * 0.1;
    double an;
    if (fabs(un) < 1e-3) {
        const double u2 = un * un;
        an = 0.1 *
             (1.0 + un * (0.5 + un * ((1.0 / 12.0) - u2 * (1.0 / 720.0))));
    } else if (un < -80.0) {
        an = 0.0;
    } else if (un > 80.0) {
        an = 0.1 * un;
    } else {
        an = 0.1 * un / (-expm1(-un));
    }
    const double bn = 0.125 * exp(-(vd + 65.0) / 80.0);
    if (m_inf != NULL) *m_inf = (float)(am / (am + bm));
    if (h_inf != NULL) *h_inf = (float)(ah / (ah + bh));
    if (n_inf != NULL) *n_inf = (float)(an / (an + bn));
}

bm_status bm_neuro_params_check(const bm_neuro_params *params)
{
    if (params == NULL) return BM_OK;
    if (params->flags != 0u) return BM_ERR_ARG;
    if (params->threads > BM_NEURO_MAX_THREADS) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_neuro_snn_desc_check(const bm_neuro_snn_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->flags != 0u ||
        (desc->model != BM_NEURO_SNN_HH && desc->model != BM_NEURO_SNN_ADEX)) {
        return BM_ERR_ARG;
    }
    // Strict NONFINITE > RANGE across all float fields.
    if (!isfinite(desc->dt) || !isfinite(desc->c_m) || !isfinite(desc->g_l) ||
        !isfinite(desc->e_l) || !isfinite(desc->g_na) ||
        !isfinite(desc->e_na) || !isfinite(desc->g_k) || !isfinite(desc->e_k) ||
        !isfinite(desc->e_exc) || !isfinite(desc->e_inh) ||
        !isfinite(desc->tau_exc) || !isfinite(desc->tau_inh) ||
        !isfinite(desc->v_thresh) || !isfinite(desc->v_reset) ||
        !isfinite(desc->v_t) || !isfinite(desc->delta_t) ||
        !isfinite(desc->tau_w) || !isfinite(desc->a_adapt) ||
        !isfinite(desc->b_adapt)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->n_neurons == 0u || desc->n_neurons > BM_NEURO_MAX_NEURONS ||
        desc->n_synapses > BM_NEURO_MAX_SYNAPSES || desc->n_steps == 0u ||
        desc->n_steps > BM_NEURO_MAX_STEPS ||
        desc->refrac_steps > BM_NEURO_MAX_STEPS || !(desc->dt > 0.0f) ||
        !(desc->c_m > 0.0f) || desc->g_l < 0.0f || !(desc->tau_exc > 0.0f) ||
        !(desc->tau_inh > 0.0f)) {
        return BM_ERR_RANGE;
    }
    if (desc->model == BM_NEURO_SNN_HH) {
        if (desc->g_na < 0.0f || desc->g_k < 0.0f) return BM_ERR_RANGE;
    } else {
        if (!(desc->delta_t > 0.0f) || !(desc->tau_w > 0.0f)) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

bm_status bm_neuro_hines_desc_check(const bm_neuro_hines_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->flags != 0u || (desc->scheme != BM_NEURO_HINES_BE &&
                              desc->scheme != BM_NEURO_HINES_CN)) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->dt)) return BM_ERR_NONFINITE;
    if (desc->n_trees == 0u || desc->n_trees > BM_NEURO_MAX_TREES ||
        desc->n_compartments == 0u ||
        desc->n_compartments > BM_NEURO_MAX_COMPARTMENTS ||
        desc->n_steps == 0u || desc->n_steps > BM_NEURO_MAX_STEPS ||
        !(desc->dt > 0.0f)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_neuro_stdp_desc_check(const bm_neuro_stdp_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if ((desc->flags & ~BM_NEURO_STDP_TM) != 0u) return BM_ERR_ARG;
    if (!isfinite(desc->dt) || !isfinite(desc->tau_plus) ||
        !isfinite(desc->tau_minus) || !isfinite(desc->a_plus) ||
        !isfinite(desc->a_minus) || !isfinite(desc->w_min) ||
        !isfinite(desc->w_max) || !isfinite(desc->tm_u0) ||
        !isfinite(desc->tm_tau_rec) || !isfinite(desc->tm_tau_fac)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->n_neurons == 0u || desc->n_neurons > BM_NEURO_MAX_NEURONS ||
        desc->n_synapses == 0u || desc->n_synapses > BM_NEURO_MAX_SYNAPSES ||
        desc->n_steps == 0u || desc->n_steps > BM_NEURO_MAX_STEPS ||
        !(desc->dt > 0.0f) || !(desc->tau_plus > 0.0f) ||
        !(desc->tau_minus > 0.0f) || desc->a_plus < 0.0f ||
        desc->a_minus < 0.0f || desc->w_max < desc->w_min) {
        return BM_ERR_RANGE;
    }
    if ((desc->flags & BM_NEURO_STDP_TM) != 0u) {
        if (!(desc->tm_u0 > 0.0f) || desc->tm_u0 > 1.0f ||
            !(desc->tm_tau_rec > 0.0f) || desc->tm_tau_fac < 0.0f) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

bm_status bm_neuro_spike_match_desc_check(
    const bm_neuro_spike_match_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if ((desc->flags & ~BM_NEURO_MATCH_NORMALIZE) != 0u) return BM_ERR_ARG;
    if (!isfinite(desc->threshold)) return BM_ERR_NONFINITE;
    if (desc->n_channels == 0u || desc->n_channels > BM_NEURO_MAX_CHANNELS ||
        desc->n_samples == 0u || desc->n_samples > BM_NEURO_MAX_SAMPLES ||
        desc->n_templates == 0u || desc->n_templates > BM_NEURO_MAX_TEMPLATES ||
        desc->width == 0u || desc->width > BM_NEURO_MAX_WIDTH ||
        desc->width > desc->n_samples || desc->nms_radius > desc->n_samples ||
        desc->max_spikes > desc->n_samples) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_neuro_source_loc_desc_check(const bm_neuro_source_loc_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->flags != 0u || (desc->method != BM_NEURO_SOURCE_MNE &&
                              desc->method != BM_NEURO_SOURCE_DSPM &&
                              desc->method != BM_NEURO_SOURCE_SLORETA &&
                              desc->method != BM_NEURO_SOURCE_LCMV)) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->lambda)) return BM_ERR_NONFINITE;
    if (desc->n_sensors == 0u || desc->n_sensors > BM_NEURO_MAX_SENSORS ||
        desc->n_dipoles == 0u || desc->n_dipoles > BM_NEURO_MAX_DIPOLES ||
        desc->n_timepoints == 0u ||
        desc->n_timepoints > BM_NEURO_MAX_TIMEPOINTS ||
        !(desc->lambda > 0.0f)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_neuro_connectome_desc_check(const bm_neuro_connectome_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if ((desc->flags & ~BM_NEURO_CONN_BOLD) != 0u ||
        (desc->model != BM_NEURO_CONN_KURAMOTO &&
         desc->model != BM_NEURO_CONN_WILSON_COWAN)) {
        return BM_ERR_ARG;
    }
    if (desc->model == BM_NEURO_CONN_KURAMOTO &&
        (desc->flags & BM_NEURO_CONN_BOLD) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->dt) || !isfinite(desc->coupling_k) ||
        !isfinite(desc->tau_e) || !isfinite(desc->tau_i) ||
        !isfinite(desc->c_ee) || !isfinite(desc->c_ei) ||
        !isfinite(desc->c_ie) || !isfinite(desc->c_ii) ||
        !isfinite(desc->sig_a) || !isfinite(desc->sig_theta)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->n_realizations == 0u ||
        desc->n_realizations > BM_NEURO_MAX_REALIZATIONS ||
        desc->n_regions == 0u || desc->n_regions > BM_NEURO_MAX_REGIONS ||
        desc->n_steps == 0u || desc->n_steps > BM_NEURO_MAX_STEPS ||
        !(desc->dt > 0.0f)) {
        return BM_ERR_RANGE;
    }
    if (desc->model == BM_NEURO_CONN_WILSON_COWAN) {
        if (!(desc->tau_e > 0.0f) || !(desc->tau_i > 0.0f) ||
            !(desc->sig_a > 0.0f)) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 1: Hodgkin-Huxley & AdEx Spiking Neural Network Stepper (CPU NEON)
// ---------------------------------------------------------------------------

HIDDEN bm_status bm_neuro_validate_snn(
    const bm_neuro_snn_desc *desc, const uint32_t *row_ptr,
    const uint32_t *col_idx, const float *weight, const uint32_t *is_inhib,
    const float *i_ext, const float *v_in, const float *m_in, const float *h_in,
    const float *n_in, const float *w_in, const float *g_e_in,
    const float *g_i_in, uint32_t threads)
{
    const uint32_t N = desc->n_neurons;
    const uint32_t E = desc->n_synapses;
    bm_status err = BM_OK;

    // 1. Scan all float arrays for non-finite FIRST (strict NONFINITE > RANGE).
    if (desc->model == BM_NEURO_SNN_HH) {
        const float *arrs[7] = {i_ext, v_in, m_in, h_in, n_in, g_e_in, g_i_in};
        err = merge_err(err, scan_arrays_nonfin_parallel(arrs, 7u, N, threads));
    } else {
        const float *arrs[5] = {i_ext, v_in, w_in, g_e_in, g_i_in};
        err = merge_err(err, scan_arrays_nonfin_parallel(arrs, 5u, N, threads));
    }
    if (E > 0u) {
        const float *wa[1] = {weight};
        err = merge_err(err, scan_arrays_nonfin_parallel(wa, 1u, E, threads));
    }
    if (err == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;

    // 2. Range checks on CSR structure, synaptic weights, conductances, gates.
    if (row_ptr[0] != 0u || row_ptr[N] != E) err = merge_err(err, BM_ERR_RANGE);
    for (uint32_t i = 0u; i < N && err == BM_OK; i++) {
        if (row_ptr[i] > row_ptr[i + 1u]) err = merge_err(err, BM_ERR_RANGE);
    }
    for (uint32_t e = 0u; e < E && err == BM_OK; e++) {
        if (col_idx[e] >= N || is_inhib[e] > 1u || weight[e] < 0.0f) {
            err = merge_err(err, BM_ERR_RANGE);
        }
    }
    for (uint32_t i = 0u; i < N && err == BM_OK; i++) {
        if (g_e_in[i] < 0.0f || g_i_in[i] < 0.0f) {
            err = merge_err(err, BM_ERR_RANGE);
        }
        if (desc->model == BM_NEURO_SNN_HH) {
            if (m_in[i] < 0.0f || m_in[i] > 1.0f || h_in[i] < 0.0f ||
                h_in[i] > 1.0f || n_in[i] < 0.0f || n_in[i] > 1.0f) {
                err = merge_err(err, BM_ERR_RANGE);
            }
        }
    }
    return err;
}

typedef struct snn_step_ctx {
    const bm_neuro_snn_desc *desc;
    const float *i_ext;
    float *v, *m, *h, *n, *w, *ge, *gi;
    uint32_t *refrac, *scnt;
    uint32_t *spike_bits_step; // NULL or [words]
    uint32_t *chunk_spikes[BM_POOL_MAX_CHUNKS];
    uint32_t chunk_nspikes[BM_POOL_MAX_CHUNKS];
    float dec_e, dec_i, dec_w;
    _Atomic int err;
} snn_step_ctx;

static void snn_hh_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    snn_step_ctx *c = (snn_step_ctx *)arg;
    const bm_neuro_snn_desc *d = c->desc;
    const uint32_t N = d->n_neurons;
    // Align chunk boundaries to 32-neuron word boundaries so spike_bits writes
    // never share a uint32 word across threads.
    const uint32_t words = (N + 31u) >> 5u;
    const uint32_t w0 = (uint32_t)(((uint64_t)words * idx) / chunks);
    const uint32_t w1 = (uint32_t)(((uint64_t)words * (idx + 1u)) / chunks);
    const uint32_t a = w0 << 5u;
    uint32_t b = w1 << 5u;
    if (b > N) b = N;
    if (a >= b) {
        c->chunk_nspikes[idx] = 0u;
        return;
    }

    const float dt = d->dt;
    const float inv_cm = 1.0f / d->c_m;
    const float dt_cm = dt * inv_cm;
    const float gl = d->g_l, el = d->e_l;
    const float gna = d->g_na, ena = d->e_na;
    const float gk = d->g_k, ek = d->e_k;
    const float ee = d->e_exc, ei = d->e_inh;
    const float vth = d->v_thresh;
    const float dec_e = c->dec_e, dec_i = c->dec_i;
    const uint32_t refr_set = d->refrac_steps;

    const float32x4_t v_dt = vdupq_n_f32(dt);
    const float32x4_t v_dt_cm = vdupq_n_f32(dt_cm);
    const float32x4_t v_gl = vdupq_n_f32(gl);
    const float32x4_t v_gl_el = vdupq_n_f32(gl * el);
    const float32x4_t v_gna = vdupq_n_f32(gna);
    const float32x4_t v_ena = vdupq_n_f32(ena);
    const float32x4_t v_gk = vdupq_n_f32(gk);
    const float32x4_t v_ek = vdupq_n_f32(ek);
    const float32x4_t v_ee = vdupq_n_f32(ee);
    const float32x4_t v_ei = vdupq_n_f32(ei);
    const float32x4_t v_dece = vdupq_n_f32(dec_e);
    const float32x4_t v_deci = vdupq_n_f32(dec_i);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_inf = vdupq_n_f32(INFINITY);

    uint32_t *sp_out = c->chunk_spikes[idx];
    uint32_t sp_cnt = 0u;
    int bad = 0;

    for (uint32_t w = w0; w < w1; w++) {
        const uint32_t i0 = w << 5u;
        uint32_t i1 = i0 + 32u;
        if (i1 > N) i1 = N;
        uint32_t mask = 0u;

        uint32_t i = i0;
        for (; i + 4u <= i1; i += 4u) {
            const float32x4_t vv = vld1q_f32(c->v + i);
            const float32x4_t vm = vld1q_f32(c->m + i);
            const float32x4_t vh = vld1q_f32(c->h + i);
            const float32x4_t vn = vld1q_f32(c->n + i);
            const float32x4_t vge = vld1q_f32(c->ge + i);
            const float32x4_t vgi = vld1q_f32(c->gi + i);
            const float32x4_t vie = vld1q_f32(c->i_ext + i);

            // Effective conductances & Rush-Larsen voltage update.
            const float32x4_t m2 = vmulq_f32(vm, vm);
            const float32x4_t gna_eff =
                vmulq_f32(v_gna, vmulq_f32(vmulq_f32(m2, vm), vh));
            const float32x4_t n2 = vmulq_f32(vn, vn);
            const float32x4_t gk_eff = vmulq_f32(v_gk, vmulq_f32(n2, n2));
            const float32x4_t gtot = vaddq_f32(
                vaddq_f32(v_gl, vaddq_f32(gna_eff, gk_eff)),
                vaddq_f32(vge, vgi));
            float32x4_t idrv = vaddq_f32(vie, v_gl_el);
            idrv = vfmaq_f32(idrv, gna_eff, v_ena);
            idrv = vfmaq_f32(idrv, gk_eff, v_ek);
            idrv = vfmaq_f32(idrv, vge, v_ee);
            idrv = vfmaq_f32(idrv, vgi, v_ei);

            const float32x4_t x = vmulq_f32(gtot, v_dt_cm);
            const uint32x4_t small_x = vcltq_f32(x, vdupq_n_f32(1e-4f));
            const float32x4_t safe_g = vbslq_f32(small_x, v_one, gtot);
            const float32x4_t vinf = vdivq_f32(idrv, safe_g);
            const float32x4_t ev = neon_expf4(vnegq_f32(x));
            const float32x4_t v_exp =
                vfmaq_f32(vinf, vsubq_f32(vv, vinf), ev);
            const float32x4_t x_tay = vfmaq_f32(
                v_one, x,
                vfmaq_f32(vdupq_n_f32(-0.5f), x, vdupq_n_f32(1.0f / 6.0f)));
            const float32x4_t v_lin = vfmaq_f32(
                vv, vmulq_f32(vfmsq_f32(idrv, gtot, vv), v_dt_cm), x_tay);
            const float32x4_t vnew = vbslq_f32(small_x, v_lin, v_exp);

            // Singularity-safe Hodgkin-Huxley gating rates at pre-step V.
            const float32x4_t um =
                vmulq_f32(vaddq_f32(vv, vdupq_n_f32(40.0f)), vdupq_n_f32(0.1f));
            const float32x4_t am = neon_exprel_inv_f32(um);
            const float32x4_t vp65 = vaddq_f32(vv, vdupq_n_f32(65.0f));
            const float32x4_t bm = vmulq_f32(
                vdupq_n_f32(4.0f),
                neon_expf4(vminq_f32(vmulq_f32(vp65, vdupq_n_f32(-1.0f / 18.0f)),
                                     vdupq_n_f32(40.0f))));
            const float32x4_t ah = vmulq_f32(
                vdupq_n_f32(0.07f),
                neon_expf4(vminq_f32(vmulq_f32(vp65, vdupq_n_f32(-0.05f)),
                                     vdupq_n_f32(40.0f))));
            const float32x4_t bh = vdivq_f32(
                v_one,
                vaddq_f32(v_one,
                          neon_expf4(vminq_f32(
                              vmulq_f32(vaddq_f32(vv, vdupq_n_f32(35.0f)),
                                        vdupq_n_f32(-0.1f)),
                              vdupq_n_f32(40.0f)))));
            const float32x4_t un =
                vmulq_f32(vaddq_f32(vv, vdupq_n_f32(55.0f)), vdupq_n_f32(0.1f));
            const float32x4_t an =
                vmulq_f32(vdupq_n_f32(0.1f), neon_exprel_inv_f32(un));
            const float32x4_t bn = vmulq_f32(
                vdupq_n_f32(0.125f),
                neon_expf4(vminq_f32(vmulq_f32(vp65, vdupq_n_f32(-0.0125f)),
                                     vdupq_n_f32(40.0f))));

            const float32x4_t sm = vaddq_f32(am, bm);
            const float32x4_t sh = vaddq_f32(ah, bh);
            const float32x4_t sn = vaddq_f32(an, bn);
            const float32x4_t minf = vdivq_f32(am, vmaxq_f32(sm, vdupq_n_f32(1e-30f)));
            const float32x4_t hinf = vdivq_f32(ah, vmaxq_f32(sh, vdupq_n_f32(1e-30f)));
            const float32x4_t ninf = vdivq_f32(an, vmaxq_f32(sn, vdupq_n_f32(1e-30f)));
            float32x4_t mnew = vfmaq_f32(
                minf, vsubq_f32(vm, minf), neon_expf4(vnegq_f32(vmulq_f32(sm, v_dt))));
            float32x4_t hnew = vfmaq_f32(
                hinf, vsubq_f32(vh, hinf), neon_expf4(vnegq_f32(vmulq_f32(sh, v_dt))));
            float32x4_t nnew = vfmaq_f32(
                ninf, vsubq_f32(vn, ninf), neon_expf4(vnegq_f32(vmulq_f32(sn, v_dt))));
            mnew = vminq_f32(vmaxq_f32(mnew, v_zero), v_one);
            hnew = vminq_f32(vmaxq_f32(hnew, v_zero), v_one);
            nnew = vminq_f32(vmaxq_f32(nnew, v_zero), v_one);

            const uint32x4_t ok = vandq_u32(
                vcltq_f32(vabsq_f32(vnew), v_inf),
                vandq_u32(vcltq_f32(vabsq_f32(mnew), v_inf),
                          vandq_u32(vcltq_f32(vabsq_f32(hnew), v_inf),
                                    vcltq_f32(vabsq_f32(nnew), v_inf))));
            if (vminvq_u32(ok) == 0u) bad = 1;

            float vprev_a[4], vnew_a[4];
            vst1q_f32(vprev_a, vv);
            vst1q_f32(vnew_a, vnew);
            vst1q_f32(c->v + i, vnew);
            vst1q_f32(c->m + i, mnew);
            vst1q_f32(c->h + i, hnew);
            vst1q_f32(c->n + i, nnew);
            vst1q_f32(c->ge + i, vmulq_f32(vge, v_dece));
            vst1q_f32(c->gi + i, vmulq_f32(vgi, v_deci));

            for (uint32_t k = 0u; k < 4u; k++) {
                const uint32_t idx_n = i + k;
                if (c->refrac[idx_n] > 0u) {
                    c->refrac[idx_n]--;
                } else if (vprev_a[k] < vth && vnew_a[k] >= vth) {
                    c->scnt[idx_n]++;
                    c->refrac[idx_n] = refr_set;
                    mask |= (1u << (idx_n & 31u));
                    sp_out[sp_cnt++] = idx_n;
                }
            }
        }
        for (; i < i1; i++) {
            const float vv = c->v[i], vm = c->m[i], vh = c->h[i], vn = c->n[i];
            const float vge = c->ge[i], vgi = c->gi[i], vie = c->i_ext[i];
            const float gna_eff = gna * vm * vm * vm * vh;
            const float gk_eff = gk * vn * vn * vn * vn;
            const float gtot = gl + gna_eff + gk_eff + vge + vgi;
            const float idrv = vie + gl * el + gna_eff * ena + gk_eff * ek +
                               vge * ee + vgi * ei;
            const float x = gtot * dt_cm;
            float vnew;
            if (x < 1e-4f) {
                vnew = vv + (idrv - gtot * vv) * dt_cm *
                                (1.0f - 0.5f * x + (1.0f / 6.0f) * x * x);
            } else {
                const float vinf = idrv / gtot;
                vnew = vinf + (vv - vinf) * expf(-x);
            }
            const float am = exprel_inv_f32((vv + 40.0f) * 0.1f);
            const float vp65 = vv + 65.0f;
            const float bm = 4.0f * expf(fminf(-vp65 / 18.0f, 40.0f));
            const float ah = 0.07f * expf(fminf(-vp65 * 0.05f, 40.0f));
            const float bh =
                1.0f / (1.0f + expf(fminf(-(vv + 35.0f) * 0.1f, 40.0f)));
            const float an = 0.1f * exprel_inv_f32((vv + 55.0f) * 0.1f);
            const float bn = 0.125f * expf(fminf(-vp65 * 0.0125f, 40.0f));
            const float sm = am + bm, sh = ah + bh, sn = an + bn;
            const float minf = am / fmaxf(sm, 1e-30f);
            const float hinf = ah / fmaxf(sh, 1e-30f);
            const float ninf = an / fmaxf(sn, 1e-30f);
            float mnew = minf + (vm - minf) * expf(-sm * dt);
            float hnew = hinf + (vh - hinf) * expf(-sh * dt);
            float nnew = ninf + (vn - ninf) * expf(-sn * dt);
            if (!isfinite(vnew) || !isfinite(mnew) || !isfinite(hnew) ||
                !isfinite(nnew)) {
                bad = 1;
            } else {
                mnew = fminf(fmaxf(mnew, 0.0f), 1.0f);
                hnew = fminf(fmaxf(hnew, 0.0f), 1.0f);
                nnew = fminf(fmaxf(nnew, 0.0f), 1.0f);
            }
            c->v[i] = vnew;
            c->m[i] = mnew;
            c->h[i] = hnew;
            c->n[i] = nnew;
            c->ge[i] = vge * dec_e;
            c->gi[i] = vgi * dec_i;
            if (c->refrac[i] > 0u) {
                c->refrac[i]--;
            } else if (vv < vth && vnew >= vth) {
                c->scnt[i]++;
                c->refrac[i] = refr_set;
                mask |= (1u << (i & 31u));
                sp_out[sp_cnt++] = i;
            }
        }
        if (c->spike_bits_step != NULL) c->spike_bits_step[w] = mask;
    }
    c->chunk_nspikes[idx] = sp_cnt;
    if (bad) atomic_record_err(&c->err, BM_ERR_NONFINITE);
}

static void snn_adex_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    snn_step_ctx *c = (snn_step_ctx *)arg;
    const bm_neuro_snn_desc *d = c->desc;
    const uint32_t N = d->n_neurons;
    const uint32_t words = (N + 31u) >> 5u;
    const uint32_t w0 = (uint32_t)(((uint64_t)words * idx) / chunks);
    const uint32_t w1 = (uint32_t)(((uint64_t)words * (idx + 1u)) / chunks);
    if (w0 >= w1) {
        c->chunk_nspikes[idx] = 0u;
        return;
    }
    const float dt = d->dt;
    const float dt_cm = dt / d->c_m;
    const float gl = d->g_l, el = d->e_l;
    const float ee = d->e_exc, ei = d->e_inh;
    const float vth = d->v_thresh, vrst = d->v_reset;
    const float vt = d->v_t, dlt = d->delta_t;
    const float aa = d->a_adapt, ba = d->b_adapt;
    const float dec_e = c->dec_e, dec_i = c->dec_i, dec_w = c->dec_w;
    const uint32_t refr_set = d->refrac_steps;
    uint32_t *sp_out = c->chunk_spikes[idx];
    uint32_t sp_cnt = 0u;
    int bad = 0;

    for (uint32_t w = w0; w < w1; w++) {
        const uint32_t i0 = w << 5u;
        uint32_t i1 = i0 + 32u;
        if (i1 > N) i1 = N;
        uint32_t mask = 0u;
        for (uint32_t i = i0; i < i1; i++) {
            const float vv = c->v[i], ww = c->w[i];
            const float vge = c->ge[i], vgi = c->gi[i], vie = c->i_ext[i];
            const float winf = aa * (vv - el);
            float wnew = winf + (ww - winf) * dec_w;
            float vnew;
            if (c->refrac[i] > 0u) {
                vnew = vrst;
                c->refrac[i]--;
            } else {
                const float earg = fminf((vv - vt) / dlt, 20.0f);
                const float iexp = gl * dlt * expf(earg);
                const float gtot = gl + vge + vgi;
                const float idrv =
                    vie + gl * el + iexp - ww + vge * ee + vgi * ei;
                const float x = gtot * dt_cm;
                if (x < 1e-4f) {
                    vnew = vv + (idrv - gtot * vv) * dt_cm *
                                    (1.0f - 0.5f * x + (1.0f / 6.0f) * x * x);
                } else {
                    const float vinf = idrv / gtot;
                    vnew = vinf + (vv - vinf) * expf(-x);
                }
                if (!isfinite(vnew) || !isfinite(wnew)) {
                    bad = 1;
                } else if (vnew >= vth) {
                    c->scnt[i]++;
                    vnew = vrst;
                    wnew += ba;
                    c->refrac[i] = refr_set;
                    mask |= (1u << (i & 31u));
                    sp_out[sp_cnt++] = i;
                }
            }
            if (!isfinite(vnew) || !isfinite(wnew)) bad = 1;
            c->v[i] = vnew;
            c->w[i] = wnew;
            c->ge[i] = vge * dec_e;
            c->gi[i] = vgi * dec_i;
        }
        if (c->spike_bits_step != NULL) c->spike_bits_step[w] = mask;
    }
    c->chunk_nspikes[idx] = sp_cnt;
    if (bad) atomic_record_err(&c->err, BM_ERR_NONFINITE);
}

bm_status bm_cpu_neuro_snn_step_f32(
    const bm_neuro_snn_desc *desc, const uint32_t *row_ptr,
    const uint32_t *col_idx, const float *weight, const uint32_t *is_inhib,
    const float *i_ext, const float *v_in, const float *m_in, const float *h_in,
    const float *n_in, const float *w_in, const float *g_e_in,
    const float *g_i_in, const uint32_t *refrac_in, float *v_out, float *m_out,
    float *h_out, float *n_out, float *w_out, float *g_e_out, float *g_i_out,
    uint32_t *refrac_out, uint32_t *spike_count_out, uint32_t *spike_bits_out,
    const bm_neuro_params *params, bm_neuro_info *info)
{
    bm_status st = bm_neuro_params_check(params);
    if (st != BM_OK) return st;
    st = bm_neuro_snn_desc_check(desc);
    if (st != BM_OK) return st;

    const uint32_t N = desc->n_neurons;
    const uint32_t E = desc->n_synapses;
    const uint32_t T = desc->n_steps;
    const int is_hh = (desc->model == BM_NEURO_SNN_HH);

    if (row_ptr == NULL || i_ext == NULL || v_in == NULL || g_e_in == NULL ||
        g_i_in == NULL || refrac_in == NULL || v_out == NULL ||
        g_e_out == NULL || g_i_out == NULL || refrac_out == NULL ||
        spike_count_out == NULL) {
        return BM_ERR_ARG;
    }
    if (E > 0u && (col_idx == NULL || weight == NULL || is_inhib == NULL)) {
        return BM_ERR_ARG;
    }
    if (is_hh) {
        if (m_in == NULL || h_in == NULL || n_in == NULL || m_out == NULL ||
            h_out == NULL || n_out == NULL) {
            return BM_ERR_ARG;
        }
    } else {
        if (w_in == NULL || w_out == NULL) return BM_ERR_ARG;
    }

    const size_t n4 = (size_t)N * 4u;
    const size_t e4 = (size_t)E * 4u;
    const size_t words = ((size_t)N + 31u) >> 5u;
    const size_t bits_b = spike_bits_out ? (size_t)T * words * 4u : 0u;
    const neuro_ptr_range outs[9] = {
        {v_out, n4},
        {is_hh ? m_out : NULL, is_hh ? n4 : 0u},
        {is_hh ? h_out : NULL, is_hh ? n4 : 0u},
        {is_hh ? n_out : NULL, is_hh ? n4 : 0u},
        {is_hh ? NULL : w_out, is_hh ? 0u : n4},
        {g_e_out, n4},
        {g_i_out, n4},
        {refrac_out, n4},
        {spike_count_out, n4},
    };
    const neuro_ptr_range outs2[1] = {{spike_bits_out, bits_b}};
    const neuro_ptr_range ins[12] = {
        {row_ptr, (size_t)(N + 1u) * 4u},
        {col_idx, e4},
        {weight, e4},
        {is_inhib, e4},
        {i_ext, n4},
        {v_in, n4},
        {is_hh ? m_in : NULL, is_hh ? n4 : 0u},
        {is_hh ? h_in : NULL, is_hh ? n4 : 0u},
        {is_hh ? n_in : NULL, is_hh ? n4 : 0u},
        {is_hh ? NULL : w_in, is_hh ? 0u : n4},
        {g_e_in, n4},
        {g_i_in, n4},
    };
    const neuro_ptr_range ins2[1] = {{refrac_in, n4}};
    if (check_ptr_overlaps(outs, 9u, ins, 12u) ||
        check_ptr_overlaps(outs, 9u, ins2, 1u) ||
        check_ptr_overlaps(outs2, 1u, outs, 9u) ||
        check_ptr_overlaps(outs2, 1u, ins, 12u) ||
        check_ptr_overlaps(outs2, 1u, ins2, 1u)) {
        return BM_ERR_ARG;
    }

    const uint32_t threads =
        resolve_threads(params, (uint64_t)N * (uint64_t)T * 64ull);
    st = bm_neuro_validate_snn(desc, row_ptr, col_idx, weight, is_inhib, i_ext,
                               v_in, m_in, h_in, n_in, w_in, g_e_in, g_i_in,
                               threads);
    if (st != BM_OK) return st;

    // Copy initial state into output buffers; zero spike counts.
    memcpy(v_out, v_in, n4);
    if (is_hh) {
        memcpy(m_out, m_in, n4);
        memcpy(h_out, h_in, n4);
        memcpy(n_out, n_in, n4);
    } else {
        memcpy(w_out, w_in, n4);
    }
    memcpy(g_e_out, g_e_in, n4);
    memcpy(g_i_out, g_i_in, n4);
    memcpy(refrac_out, refrac_in, n4);
    memset(spike_count_out, 0, n4);

    // Scratch for per-chunk spike lists (total size = N uint32s).
    uint32_t *spike_scratch = (uint32_t *)neuro_tls_get(n4);
    if (spike_scratch == NULL) return BM_ERR_MEMORY;

    uint32_t chunks = threads;
    if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
    if (chunks > (uint32_t)words) chunks = (uint32_t)words;
    if (chunks == 0u) chunks = 1u;

    snn_step_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.desc = desc;
    ctx.i_ext = i_ext;
    ctx.v = v_out;
    ctx.m = m_out;
    ctx.h = h_out;
    ctx.n = n_out;
    ctx.w = w_out;
    ctx.ge = g_e_out;
    ctx.gi = g_i_out;
    ctx.refrac = refrac_out;
    ctx.scnt = spike_count_out;
    ctx.dec_e = expf(-desc->dt / desc->tau_exc);
    ctx.dec_i = expf(-desc->dt / desc->tau_inh);
    ctx.dec_w = is_hh ? 1.0f : expf(-desc->dt / desc->tau_w);

    for (uint32_t ch = 0u; ch < chunks; ch++) {
        const uint32_t w0 = (uint32_t)(((uint64_t)words * ch) / chunks);
        ctx.chunk_spikes[ch] = spike_scratch + ((size_t)w0 << 5u);
    }

    for (uint32_t t = 0u; t < T; t++) {
        ctx.spike_bits_step =
            spike_bits_out != NULL ? (spike_bits_out + (size_t)t * words)
                                   : NULL;
        if (chunks <= 1u || N < 1024u) {
            if (is_hh) {
                snn_hh_worker(&ctx, 0u, 1u);
            } else {
                snn_adex_worker(&ctx, 0u, 1u);
            }
        } else {
            bm_pool_run(is_hh ? snn_hh_worker : snn_adex_worker, &ctx, threads,
                        chunks);
        }
        if (atomic_load_explicit(&ctx.err, memory_order_relaxed) != BM_OK) {
            return (bm_status)atomic_load_explicit(&ctx.err,
                                                   memory_order_relaxed);
        }
        // Deterministic event-driven synaptic conductance delivery.
        if (E > 0u) {
            const uint32_t active_ch = (chunks <= 1u || N < 1024u) ? 1u : chunks;
            for (uint32_t ch = 0u; ch < active_ch; ch++) {
                const uint32_t ns = ctx.chunk_nspikes[ch];
                const uint32_t *sl = ctx.chunk_spikes[ch];
                for (uint32_t s = 0u; s < ns; s++) {
                    const uint32_t pre = sl[s];
                    const uint32_t e0 = row_ptr[pre];
                    const uint32_t e1 = row_ptr[pre + 1u];
                    for (uint32_t e = e0; e < e1; e++) {
                        const uint32_t post = col_idx[e];
                        const float wt = weight[e];
                        if (is_inhib[e] != 0u) {
                            g_i_out[post] += wt;
                        } else {
                            g_e_out[post] += wt;
                        }
                    }
                }
            }
        }
    }

    // Final finiteness check on conductances after synaptic delivery.
    for (uint32_t i = 0u; i < N; i++) {
        if (!isfinite(g_e_out[i]) || !isfinite(g_i_out[i])) {
            return BM_ERR_NONFINITE;
        }
    }

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = N;
        vec_stats_f32(v_out, N, &info->output_rms, &info->output_peak);
        uint64_t tot_sp = 0ull;
        double vmin = (double)v_out[0], vmax = (double)v_out[0];
        for (uint32_t i = 0u; i < N; i++) {
            tot_sp += spike_count_out[i];
            if ((double)v_out[i] < vmin) vmin = (double)v_out[i];
            if ((double)v_out[i] > vmax) vmax = (double)v_out[i];
        }
        info->total_spikes = tot_sp;
        const double dur_s = (double)T * (double)desc->dt * 1e-3;
        info->mean_firing_rate =
            dur_s > 0.0 ? (double)tot_sp / ((double)N * dur_s) : 0.0;
        info->min_voltage = vmin;
        info->max_voltage = vmax;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2: Batched Branched-Tree Hines Dendritic Cable Solver (4-Wide NEON)
// ---------------------------------------------------------------------------

typedef struct hines_val_ctx {
    const float *g_ax, *c_m, *g_l, *e_l, *v_init, *g_syn, *e_syn, *i_inj;
    size_t bc;
    _Atomic int err;
} hines_val_ctx;

static void hines_val_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    hines_val_ctx *c = (hines_val_ctx *)arg;
    const size_t a = ((uint64_t)c->bc * idx) / chunks;
    const size_t b = ((uint64_t)c->bc * (idx + 1u)) / chunks;
    int nf = 0, rng = 0;
    const int hgs = (c->g_syn != NULL), hinj = (c->i_inj != NULL);
    for (size_t k = a; k < b; k++) {
        const float ga = c->g_ax[k], cm = c->c_m[k], gl = c->g_l[k];
        const float el = c->e_l[k], vv = c->v_init[k];
        if (!isfinite(ga) || !isfinite(cm) || !isfinite(gl) || !isfinite(el) ||
            !isfinite(vv)) {
            nf = 1;
        } else if (ga < 0.0f || !(cm > 0.0f) || gl < 0.0f) {
            rng = 1;
        }
        if (hgs) {
            const float gs = c->g_syn[k], es = c->e_syn[k];
            if (!isfinite(gs) || !isfinite(es)) nf = 1;
            else if (gs < 0.0f) rng = 1;
        }
        if (hinj && !isfinite(c->i_inj[k])) nf = 1;
    }
    if (nf) atomic_record_err(&c->err, BM_ERR_NONFINITE);
    else if (rng) atomic_record_err(&c->err, BM_ERR_RANGE);
}

HIDDEN bm_status bm_neuro_validate_hines(
    const bm_neuro_hines_desc *desc, const int32_t *parent, const float *g_ax,
    const float *c_m, const float *g_l, const float *e_l, const float *g_syn,
    const float *e_syn, const float *i_inj, const float *v_init,
    uint32_t threads)
{
    const uint32_t B = desc->n_trees;
    const uint32_t C = desc->n_compartments;
    const size_t bc = (size_t)B * C;

    hines_val_ctx ctx = {g_ax, c_m, g_l, e_l, v_init, g_syn, e_syn, i_inj, bc, 0};
    if (threads <= 1u || bc < 4096u) {
        hines_val_worker(&ctx, 0u, 1u);
    } else {
        uint32_t chunks = threads * 2u;
        if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
        bm_pool_run(hines_val_worker, &ctx, threads, chunks);
    }
    bm_status err = (bm_status)atomic_load_explicit(&ctx.err, memory_order_relaxed);
    if (err == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;

    if (parent[0] != -1) return BM_ERR_RANGE;
    for (uint32_t i = 1u; i < C; i++) {
        if (parent[i] < 0 || (uint32_t)parent[i] >= i) return BM_ERR_RANGE;
    }
    return err;
}

typedef struct hines_range_ctx {
    const bm_neuro_hines_desc *desc;
    const int32_t *parent;
    const float *g_ax, *c_m, *g_l, *e_l, *g_syn, *e_syn, *i_inj, *v_init;
    float *v_out, *v_traj_out;
    uint32_t b_lo, b_hi;
    _Atomic int err;
} hines_range_ctx;

static void hines_solve_4_trees(const hines_range_ctx *c, uint32_t b0,
                                uint32_t cnt, float *scratch)
{
    // cnt in {1, 2, 3, 4}; AoSoA-4 layout keeps working set inside L1D.
    const uint32_t C = c->desc->n_compartments;
    const uint32_t T = c->desc->n_steps;
    const int is_cn = (c->desc->scheme == BM_NEURO_HINES_CN);
    const float theta = is_cn ? 0.5f : 1.0f;
    const float inv_th_dt = 1.0f / (theta * c->desc->dt);
    const int32_t *par = c->parent;

    float *vv = scratch;
    float *rr = vv + (size_t)C * 4u;
    float *dd = rr + (size_t)C * 4u;
    float *id = dd + (size_t)C * 4u;
    float *fc = id + (size_t)C * 4u;
    float *ga = fc + (size_t)C * 4u;
    float *ff = ga + (size_t)C * 4u;
    float *cm = ff + (size_t)C * 4u;

    // 1. Pack 4 trees into AoSoA-4 and assemble matrix diagonals & RHS forcing.
    for (uint32_t i = 0u; i < C; i++) {
        for (uint32_t k = 0u; k < 4u; k++) {
            const uint32_t b = b0 + (k < cnt ? k : 0u);
            const size_t idx = (size_t)b * C + i;
            const float gaxi = i > 0u ? c->g_ax[idx] : 0.0f;
            const float cmi = c->c_m[idx] * inv_th_dt;
            const float gli = c->g_l[idx];
            const float eli = c->e_l[idx];
            const float gsi = c->g_syn != NULL ? c->g_syn[idx] : 0.0f;
            const float esi = c->g_syn != NULL ? c->e_syn[idx] : 0.0f;
            const float inj = c->i_inj != NULL ? c->i_inj[idx] : 0.0f;
            const size_t s = (size_t)i * 4u + k;
            vv[s] = c->v_init[idx];
            ga[s] = gaxi;
            cm[s] = cmi;
            dd[s] = cmi + gli + gsi + gaxi;
            ff[s] = gli * eli + gsi * esi + inj;
        }
    }
    // Add child axial conductances to parent diagonals.
    for (uint32_t i = 1u; i < C; i++) {
        const uint32_t p = (uint32_t)par[i];
        float32x4_t dp = vld1q_f32(dd + (size_t)p * 4u);
        dp = vaddq_f32(dp, vld1q_f32(ga + (size_t)i * 4u));
        vst1q_f32(dd + (size_t)p * 4u, dp);
    }

    // 2. Exact leaf-to-root Hines factorization (ONCE across all T steps!).
    int use_fast_inv = 1;
    for (uint32_t i = C - 1u; i >= 1u; i--) {
        const uint32_t p = (uint32_t)par[i];
        const float32x4_t di = vld1q_f32(dd + (size_t)i * 4u);
        const float32x4_t gi = vld1q_f32(ga + (size_t)i * 4u);
        const float32x4_t faci = vdivq_f32(gi, di);
        vst1q_f32(fc + (size_t)i * 4u, faci);
        // Cancellation-free Schur complement: (dp - g) + g * ((di - g) / di).
        const float32x4_t dp = vld1q_f32(dd + (size_t)p * 4u);
        const float32x4_t rem = vdivq_f32(vsubq_f32(di, gi), di);
        const float32x4_t dp_new = vfmaq_f32(vsubq_f32(dp, gi), gi, rem);
        vst1q_f32(dd + (size_t)p * 4u, dp_new);
    }
    for (uint32_t i = 0u; i < C; i++) {
        for (uint32_t k = 0u; k < cnt; k++) {
            const float dval = dd[(size_t)i * 4u + k];
            if (!isfinite(dval)) {
                atomic_record_err((_Atomic int *)&c->err, BM_ERR_NONFINITE);
                return;
            }
            if (!(dval > 0.0f)) {
                atomic_record_err((_Atomic int *)&c->err, BM_ERR_RANGE);
                return;
            }
            if (dval < 1e-18f || dval > 1e18f) use_fast_inv = 0;
        }
        if (use_fast_inv) {
            const float32x4_t di = vld1q_f32(dd + (size_t)i * 4u);
            vst1q_f32(id + (size_t)i * 4u, vdivq_f32(vdupq_n_f32(1.0f), di));
        }
    }

    // 3. Time-stepping loop: O(C) forward elimination + O(C) back-substitution.
    const float32x4_t v_two = vdupq_n_f32(2.0f);
    for (uint32_t t = 0u; t < T; t++) {
        // Form RHS.
        for (uint32_t i = 0u; i < C; i++) {
            const size_t s = (size_t)i * 4u;
            const float32x4_t rhs = vfmaq_f32(vld1q_f32(ff + s),
                                              vld1q_f32(cm + s),
                                              vld1q_f32(vv + s));
            vst1q_f32(rr + s, rhs);
        }
        // Leaf-to-root forward sweep: rhs[p] += fac[i] * rhs[i].
        for (uint32_t i = C - 1u; i >= 1u; i--) {
            const size_t si = (size_t)i * 4u;
            const size_t sp = (size_t)(uint32_t)par[i] * 4u;
            const float32x4_t rp = vfmaq_f32(vld1q_f32(rr + sp),
                                             vld1q_f32(fc + si),
                                             vld1q_f32(rr + si));
            vst1q_f32(rr + sp, rp);
        }
        // Root-to-leaf back-substitution fused with V update (BE: V = sol; CN: V = 2*sol - V).
        {
            const float32x4_t r0 = vld1q_f32(rr);
            const float32x4_t sol0 =
                use_fast_inv ? vmulq_f32(r0, vld1q_f32(id))
                             : vdivq_f32(r0, vld1q_f32(dd));
            vst1q_f32(rr, sol0);
            if (is_cn) {
                vst1q_f32(vv, vsubq_f32(vmulq_f32(v_two, sol0), vld1q_f32(vv)));
            } else {
                vst1q_f32(vv, sol0);
            }
        }
        for (uint32_t i = 1u; i < C; i++) {
            const size_t si = (size_t)i * 4u;
            const size_t sp = (size_t)(uint32_t)par[i] * 4u;
            const float32x4_t num = vfmaq_f32(vld1q_f32(rr + si),
                                              vld1q_f32(ga + si),
                                              vld1q_f32(rr + sp));
            const float32x4_t sol =
                use_fast_inv ? vmulq_f32(num, vld1q_f32(id + si))
                             : vdivq_f32(num, vld1q_f32(dd + si));
            vst1q_f32(rr + si, sol);
            if (is_cn) {
                vst1q_f32(vv + si,
                          vsubq_f32(vmulq_f32(v_two, sol), vld1q_f32(vv + si)));
            } else {
                vst1q_f32(vv + si, sol);
            }
        }
        if (c->v_traj_out != NULL) {
            for (uint32_t k = 0u; k < cnt; k++) {
                float *dst = c->v_traj_out +
                             (((size_t)(b0 + k) * T + t) * C);
                for (uint32_t i = 0u; i < C; i++) {
                    dst[i] = vv[(size_t)i * 4u + k];
                }
            }
        }
    }

    // 4. Unpack final V and verify finiteness.
    for (uint32_t k = 0u; k < cnt; k++) {
        float *dst = c->v_out + (size_t)(b0 + k) * C;
        for (uint32_t i = 0u; i < C; i++) {
            const float val = vv[(size_t)i * 4u + k];
            if (!isfinite(val)) {
                atomic_record_err((_Atomic int *)&c->err, BM_ERR_NONFINITE);
            }
            dst[i] = val;
        }
    }
}

static void hines_range_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    hines_range_ctx *c = (hines_range_ctx *)arg;
    const uint32_t span = c->b_hi - c->b_lo;
    const uint32_t a = c->b_lo + (uint32_t)(((uint64_t)span * idx) / chunks);
    const uint32_t b =
        c->b_lo + (uint32_t)(((uint64_t)span * (idx + 1u)) / chunks);
    if (a >= b) return;
    const size_t sc_bytes = (size_t)c->desc->n_compartments * 32u * sizeof(float);
    float *sc = (float *)neuro_tls_get(sc_bytes);
    if (sc == NULL) {
        atomic_record_err(&c->err, BM_ERR_MEMORY);
        return;
    }
    uint32_t cur = a;
    while (cur < b) {
        const uint32_t cnt = (b - cur >= 4u) ? 4u : (b - cur);
        hines_solve_4_trees(c, cur, cnt, sc);
        cur += cnt;
    }
}

HIDDEN bm_status bm_neuro_cpu_hines_range(
    const bm_neuro_hines_desc *desc, const int32_t *parent, const float *g_ax,
    const float *c_m, const float *g_l, const float *e_l, const float *g_syn,
    const float *e_syn, const float *i_inj, const float *v_init, uint32_t b_lo,
    uint32_t b_hi, float *v_out, float *v_traj_out, uint32_t threads)
{
    if (b_lo >= b_hi) return BM_OK;
    hines_range_ctx ctx = {desc, parent, g_ax, c_m,   g_l,       e_l,
                           g_syn, e_syn, i_inj, v_init, v_out,   v_traj_out,
                           b_lo,  b_hi,  0};
    const uint32_t span = b_hi - b_lo;
    if (threads <= 1u || span < 4u) {
        hines_range_worker(&ctx, 0u, 1u);
    } else {
        uint32_t chunks = threads * 2u;
        if (chunks > span) chunks = span;
        if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
        bm_pool_run(hines_range_worker, &ctx, threads, chunks);
    }
    return (bm_status)atomic_load_explicit(&ctx.err, memory_order_relaxed);
}

bm_status bm_cpu_neuro_hines_f32(
    const bm_neuro_hines_desc *desc, const int32_t *parent, const float *g_ax,
    const float *c_m, const float *g_l, const float *e_l, const float *g_syn,
    const float *e_syn, const float *i_inj, const float *v_init, float *v_out,
    float *v_traj_out, const bm_neuro_params *params, bm_neuro_info *info)
{
    bm_status st = bm_neuro_params_check(params);
    if (st != BM_OK) return st;
    st = bm_neuro_hines_desc_check(desc);
    if (st != BM_OK) return st;

    if (parent == NULL || g_ax == NULL || c_m == NULL || g_l == NULL ||
        e_l == NULL || v_init == NULL || v_out == NULL) {
        return BM_ERR_ARG;
    }
    if (g_syn != NULL && e_syn == NULL) return BM_ERR_ARG;

    const uint32_t B = desc->n_trees;
    const uint32_t C = desc->n_compartments;
    const uint32_t T = desc->n_steps;
    const size_t bc4 = (size_t)B * C * 4u;
    const size_t tr4 = v_traj_out ? (size_t)B * T * C * 4u : 0u;
    const neuro_ptr_range outs[2] = {{v_out, bc4}, {v_traj_out, tr4}};
    const neuro_ptr_range ins[9] = {
        {parent, (size_t)C * 4u},
        {g_ax, bc4},
        {c_m, bc4},
        {g_l, bc4},
        {e_l, bc4},
        {g_syn, g_syn ? bc4 : 0u},
        {g_syn ? e_syn : NULL, g_syn ? bc4 : 0u},
        {i_inj, i_inj ? bc4 : 0u},
        {v_init, bc4},
    };
    if (check_ptr_overlaps(outs, 2u, ins, 9u)) return BM_ERR_ARG;

    const uint32_t threads =
        resolve_threads(params, (uint64_t)B * C * T * 16ull);
    st = bm_neuro_validate_hines(desc, parent, g_ax, c_m, g_l, e_l, g_syn,
                                 g_syn ? e_syn : NULL, i_inj, v_init, threads);
    if (st != BM_OK) return st;

    st = bm_neuro_cpu_hines_range(desc, parent, g_ax, c_m, g_l, e_l, g_syn,
                                  g_syn ? e_syn : NULL, i_inj, v_init, 0u, B,
                                  v_out, v_traj_out, threads);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        const size_t bc = (size_t)B * C;
        vec_stats_f32(v_out, bc, &info->output_rms, &info->output_peak);
        double vmin = (double)v_out[0], vmax = (double)v_out[0];
        for (size_t k = 0u; k < bc; k++) {
            if ((double)v_out[k] < vmin) vmin = (double)v_out[k];
            if ((double)v_out[k] > vmax) vmax = (double)v_out[k];
        }
        info->min_voltage = vmin;
        info->max_voltage = vmax;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3: Pair-Based STDP & Tsodyks-Markram Synaptic Plasticity (CPU NEON)
// ---------------------------------------------------------------------------

typedef struct stdp_val_ctx {
    const uint32_t *col_idx;
    const float *w_in, *tm_u_in, *tm_x_in;
    uint32_t N, E;
    int do_tm;
    _Atomic int err;
} stdp_val_ctx;

static void stdp_val_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    stdp_val_ctx *c = (stdp_val_ctx *)arg;
    const uint32_t a = (uint32_t)(((uint64_t)c->E * idx) / chunks);
    const uint32_t b = (uint32_t)(((uint64_t)c->E * (idx + 1u)) / chunks);
    const uint32_t N = c->N;
    const int do_tm = c->do_tm;
    int nf = 0, rng = 0;
    for (uint32_t e = a; e < b; e++) {
        if (!isfinite(c->w_in[e])) nf = 1;
        if (c->col_idx[e] >= N) rng = 1;
        if (do_tm) {
            const float u = c->tm_u_in[e], x = c->tm_x_in[e];
            if (!isfinite(u) || !isfinite(x)) nf = 1;
            else if (u < 0.0f || u > 1.0f || x < 0.0f || x > 1.0f) rng = 1;
        }
    }
    if (nf) atomic_record_err(&c->err, BM_ERR_NONFINITE);
    else if (rng) atomic_record_err(&c->err, BM_ERR_RANGE);
}

HIDDEN bm_status bm_neuro_validate_stdp(
    const bm_neuro_stdp_desc *desc, const uint32_t *row_ptr,
    const uint32_t *col_idx, const float *weight_in, const float *tm_u_in,
    const float *tm_x_in, const float *x_pre_in, const float *y_post_in,
    uint32_t threads)
{
    const uint32_t N = desc->n_neurons;
    const uint32_t E = desc->n_synapses;
    const int do_tm = (desc->flags & BM_NEURO_STDP_TM) != 0u;
    bm_status err = BM_OK;

    const float *na[2] = {x_pre_in, y_post_in};
    err = merge_err(err, scan_arrays_nonfin_parallel(na, 2u, N, threads));

    stdp_val_ctx ctx = {col_idx, weight_in, tm_u_in, tm_x_in, N, E, do_tm, 0};
    if (threads <= 1u || E < 8192u) {
        stdp_val_worker(&ctx, 0u, 1u);
    } else {
        uint32_t chunks = threads * 2u;
        if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
        bm_pool_run(stdp_val_worker, &ctx, threads, chunks);
    }
    err = merge_err(err, (bm_status)atomic_load_explicit(&ctx.err, memory_order_relaxed));
    if (err == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;

    if (row_ptr[0] != 0u || row_ptr[N] != E) return BM_ERR_RANGE;
    for (uint32_t i = 0u; i < N; i++) {
        if (row_ptr[i] > row_ptr[i + 1u]) return BM_ERR_RANGE;
        if (x_pre_in[i] < 0.0f || y_post_in[i] < 0.0f) return BM_ERR_RANGE;
    }
    return err;
}

typedef struct stdp_trace_ctx {
    const bm_neuro_stdp_desc *desc;
    const uint32_t *pre_sp, *post_sp;
    const float *x_in, *y_in;
    float *x_out, *y_out;
    float *x_hist, *y_hist; // [T * N]
    uint32_t *pre_mask32, *post_mask32; // non-NULL iff T <= 32
    float dp, dm;
    _Atomic int err;
} stdp_trace_ctx;

static void stdp_trace_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    stdp_trace_ctx *c = (stdp_trace_ctx *)arg;
    const uint32_t N = c->desc->n_neurons;
    const uint32_t T = c->desc->n_steps;
    const uint32_t words = (N + 31u) >> 5u;
    const uint32_t a = (uint32_t)(((uint64_t)N * idx) / chunks);
    const uint32_t b = (uint32_t)(((uint64_t)N * (idx + 1u)) / chunks);
    const float dp = c->dp, dm = c->dm;
    int bad = 0;

    for (uint32_t i = a; i < b; i++) {
        float x = c->x_in[i];
        float y = c->y_in[i];
        const uint32_t wi = i >> 5u;
        const uint32_t bi = 1u << (i & 31u);
        uint32_t pm = 0u, qm = 0u;
        for (uint32_t t = 0u; t < T; t++) {
            x *= dp;
            y *= dm;
            c->x_hist[(size_t)t * N + i] = x;
            c->y_hist[(size_t)t * N + i] = y;
            const uint32_t s_pre =
                (c->pre_sp[(size_t)t * words + wi] & bi) != 0u ? 1u : 0u;
            const uint32_t s_post =
                (c->post_sp[(size_t)t * words + wi] & bi) != 0u ? 1u : 0u;
            if (s_pre) {
                x += 1.0f;
                if (T <= 32u) pm |= (1u << t);
            }
            if (s_post) {
                y += 1.0f;
                if (T <= 32u) qm |= (1u << t);
            }
        }
        if (!isfinite(x) || !isfinite(y)) bad = 1;
        c->x_out[i] = x;
        c->y_out[i] = y;
        if (c->pre_mask32 != NULL) c->pre_mask32[i] = pm;
        if (c->post_mask32 != NULL) c->post_mask32[i] = qm;
    }
    if (bad) atomic_record_err(&c->err, BM_ERR_NONFINITE);
}

HIDDEN bm_status bm_neuro_stdp_build_traces_cpu(
    const bm_neuro_stdp_desc *desc, const uint32_t *pre_spikes,
    const uint32_t *post_spikes, const float *x_pre_in, const float *y_post_in,
    float *x_pre_out, float *y_post_out, float *x_hist, float *y_hist,
    uint32_t *pre_mask32, uint32_t *post_mask32, uint32_t threads)
{
    stdp_trace_ctx ctx = {desc,
                          pre_spikes,
                          post_spikes,
                          x_pre_in,
                          y_post_in,
                          x_pre_out,
                          y_post_out,
                          x_hist,
                          y_hist,
                          desc->n_steps <= 32u ? pre_mask32 : NULL,
                          desc->n_steps <= 32u ? post_mask32 : NULL,
                          expf(-desc->dt / desc->tau_plus),
                          expf(-desc->dt / desc->tau_minus),
                          0};
    if (threads <= 1u || desc->n_neurons < 2048u) {
        stdp_trace_worker(&ctx, 0u, 1u);
    } else {
        uint32_t chunks = threads * 2u;
        if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
        bm_pool_run(stdp_trace_worker, &ctx, threads, chunks);
    }
    return (bm_status)atomic_load_explicit(&ctx.err, memory_order_relaxed);
}

typedef struct stdp_edge_ctx {
    const bm_neuro_stdp_desc *desc;
    const uint32_t *row_ptr, *col_idx;
    const float *w_in, *tm_u_in, *tm_x_in;
    const uint32_t *pre_sp, *post_sp;
    const float *x_hist, *y_hist;
    const uint32_t *pre_mask32, *post_mask32;
    float *w_out, *tm_u_out, *tm_x_out;
    uint32_t e_lo, e_hi;
    float d_rec, d_fac, d_rec_all, d_fac_all;
    _Atomic int err;
} stdp_edge_ctx;

// Find row i such that row_ptr[i] <= e < row_ptr[i + 1].
static inline uint32_t csr_row_for_edge(const uint32_t *rp, uint32_t n,
                                        uint32_t e)
{
    uint32_t lo = 0u, hi = n;
    while (lo + 1u < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (rp[mid] <= e) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static void stdp_edge_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    stdp_edge_ctx *c = (stdp_edge_ctx *)arg;
    const bm_neuro_stdp_desc *d = c->desc;
    const uint32_t N = d->n_neurons;
    const uint32_t T = d->n_steps;
    const uint32_t words = (N + 31u) >> 5u;
    const uint32_t span = c->e_hi - c->e_lo;
    const uint32_t ea = c->e_lo + (uint32_t)(((uint64_t)span * idx) / chunks);
    const uint32_t eb =
        c->e_lo + (uint32_t)(((uint64_t)span * (idx + 1u)) / chunks);
    if (ea >= eb) return;

    const float ap = d->a_plus, am = d->a_minus;
    const float wmin = d->w_min, wmax = d->w_max;
    const int do_tm = (d->flags & BM_NEURO_STDP_TM) != 0u;
    const float u0 = d->tm_u0;
    const int has_fac = do_tm && (d->tm_tau_fac > 0.0f);
    const float d_rec = c->d_rec, d_fac = c->d_fac;
    const float d_rec_all = c->d_rec_all, d_fac_all = c->d_fac_all;
    const int fast32 = (T <= 32u && c->pre_mask32 != NULL &&
                        c->post_mask32 != NULL);
    int bad = 0;

    uint32_t row = csr_row_for_edge(c->row_ptr, N, ea);
    uint32_t e = ea;
    while (e < eb) {
        while (row + 1u < N && c->row_ptr[row + 1u] <= e) row++;
        uint32_t row_end = c->row_ptr[row + 1u];
        if (row_end > eb) row_end = eb;

        if (fast32) {
            const uint32_t pm = c->pre_mask32[row];
            for (; e < row_end; e++) {
                const uint32_t col = c->col_idx[e];
                const uint32_t qm = c->post_mask32[col];
                float w = c->w_in[e];
                uint32_t active = pm | qm;
                if (active == 0u) {
                    w = fminf(fmaxf(w, wmin), wmax);
                } else {
                    while (active != 0u) {
                        const uint32_t t = (uint32_t)__builtin_ctz(active);
                        active &= active - 1u;
                        const uint32_t bit = 1u << t;
                        if ((pm & bit) != 0u) {
                            w -= am * c->y_hist[(size_t)t * N + col];
                        }
                        if ((qm & bit) != 0u) {
                            w += ap * c->x_hist[(size_t)t * N + row];
                        }
                        if (!isfinite(w)) {
                            bad = 1;
                            break;
                        }
                        w = fminf(fmaxf(w, wmin), wmax);
                    }
                }
                c->w_out[e] = w;
                if (do_tm) {
                    float u = c->tm_u_in[e];
                    float x = c->tm_x_in[e];
                    if (pm == 0u) {
                        u = has_fac ? (u0 + (u - u0) * d_fac_all) : u0;
                        x = 1.0f + (x - 1.0f) * d_rec_all;
                    } else {
                        for (uint32_t t = 0u; t < T; t++) {
                            u = has_fac ? (u0 + (u - u0) * d_fac) : u0;
                            x = 1.0f + (x - 1.0f) * d_rec;
                            if ((pm & (1u << t)) != 0u) {
                                u = has_fac ? (u + u0 * (1.0f - u)) : u0;
                                x = x * (1.0f - u);
                            }
                        }
                    }
                    if (!isfinite(u) || !isfinite(x)) bad = 1;
                    c->tm_u_out[e] = u;
                    c->tm_x_out[e] = x;
                }
            }
        } else {
            const uint32_t rw = row >> 5u;
            const uint32_t rb = 1u << (row & 31u);
            for (; e < row_end; e++) {
                const uint32_t col = c->col_idx[e];
                const uint32_t cw = col >> 5u;
                const uint32_t cb = 1u << (col & 31u);
                float w = c->w_in[e];
                float u = do_tm ? c->tm_u_in[e] : 0.0f;
                float x = do_tm ? c->tm_x_in[e] : 0.0f;
                for (uint32_t t = 0u; t < T; t++) {
                    const uint32_t sp =
                        (c->pre_sp[(size_t)t * words + rw] & rb) != 0u;
                    const uint32_t sq =
                        (c->post_sp[(size_t)t * words + cw] & cb) != 0u;
                    if (sp) w -= am * c->y_hist[(size_t)t * N + col];
                    if (sq) w += ap * c->x_hist[(size_t)t * N + row];
                    if (!isfinite(w)) {
                        bad = 1;
                        break;
                    }
                    w = fminf(fmaxf(w, wmin), wmax);
                    if (do_tm) {
                        u = has_fac ? (u0 + (u - u0) * d_fac) : u0;
                        x = 1.0f + (x - 1.0f) * d_rec;
                        if (sp) {
                            u = has_fac ? (u + u0 * (1.0f - u)) : u0;
                            x = x * (1.0f - u);
                        }
                    }
                }
                if (!isfinite(w)) bad = 1;
                else w = fminf(fmaxf(w, wmin), wmax);
                c->w_out[e] = w;
                if (do_tm) {
                    if (!isfinite(u) || !isfinite(x)) bad = 1;
                    c->tm_u_out[e] = u;
                    c->tm_x_out[e] = x;
                }
            }
        }
    }
    if (bad) atomic_record_err(&c->err, BM_ERR_NONFINITE);
}

HIDDEN bm_status bm_neuro_cpu_stdp_edge_range(
    const bm_neuro_stdp_desc *desc, const uint32_t *row_ptr,
    const uint32_t *col_idx, const float *weight_in, const float *tm_u_in,
    const float *tm_x_in, const uint32_t *pre_spikes,
    const uint32_t *post_spikes, const float *x_hist, const float *y_hist,
    const uint32_t *pre_mask32, const uint32_t *post_mask32, uint32_t e_lo,
    uint32_t e_hi, float *weight_out, float *tm_u_out, float *tm_x_out,
    uint32_t threads)
{
    if (e_lo >= e_hi) return BM_OK;
    const int do_tm = (desc->flags & BM_NEURO_STDP_TM) != 0u;
    const float d_rec = do_tm ? expf(-desc->dt / desc->tm_tau_rec) : 1.0f;
    const float d_fac = (do_tm && desc->tm_tau_fac > 0.0f)
                            ? expf(-desc->dt / desc->tm_tau_fac)
                            : 0.0f;
    const float d_rec_all =
        do_tm ? expf(-(float)desc->n_steps * desc->dt / desc->tm_tau_rec)
              : 1.0f;
    const float d_fac_all =
        (do_tm && desc->tm_tau_fac > 0.0f)
            ? expf(-(float)desc->n_steps * desc->dt / desc->tm_tau_fac)
            : 0.0f;

    stdp_edge_ctx ctx = {desc,       row_ptr,    col_idx,     weight_in,
                         tm_u_in,    tm_x_in,    pre_spikes,  post_spikes,
                         x_hist,     y_hist,     pre_mask32,  post_mask32,
                         weight_out, tm_u_out,   tm_x_out,    e_lo,
                         e_hi,       d_rec,      d_fac,       d_rec_all,
                         d_fac_all,  0};
    const uint32_t span = e_hi - e_lo;
    if (threads <= 1u || span < 4096u) {
        stdp_edge_worker(&ctx, 0u, 1u);
    } else {
        uint32_t chunks = threads * 2u;
        if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
        bm_pool_run(stdp_edge_worker, &ctx, threads, chunks);
    }
    return (bm_status)atomic_load_explicit(&ctx.err, memory_order_relaxed);
}

bm_status bm_cpu_neuro_stdp_f32(
    const bm_neuro_stdp_desc *desc, const uint32_t *row_ptr,
    const uint32_t *col_idx, const float *weight_in, const float *tm_u_in,
    const float *tm_x_in, const uint32_t *pre_spikes,
    const uint32_t *post_spikes, const float *x_pre_in, const float *y_post_in,
    float *weight_out, float *tm_u_out, float *tm_x_out, float *x_pre_out,
    float *y_post_out, const bm_neuro_params *params, bm_neuro_info *info)
{
    bm_status st = bm_neuro_params_check(params);
    if (st != BM_OK) return st;
    st = bm_neuro_stdp_desc_check(desc);
    if (st != BM_OK) return st;

    const uint32_t N = desc->n_neurons;
    const uint32_t E = desc->n_synapses;
    const uint32_t T = desc->n_steps;
    const int do_tm = (desc->flags & BM_NEURO_STDP_TM) != 0u;

    if (row_ptr == NULL || col_idx == NULL || weight_in == NULL ||
        pre_spikes == NULL || post_spikes == NULL || x_pre_in == NULL ||
        y_post_in == NULL || weight_out == NULL || x_pre_out == NULL ||
        y_post_out == NULL) {
        return BM_ERR_ARG;
    }
    if (do_tm && (tm_u_in == NULL || tm_x_in == NULL || tm_u_out == NULL ||
                  tm_x_out == NULL)) {
        return BM_ERR_ARG;
    }

    const size_t n4 = (size_t)N * 4u;
    const size_t e4 = (size_t)E * 4u;
    const size_t words = ((size_t)N + 31u) >> 5u;
    const size_t sp4 = (size_t)T * words * 4u;
    const neuro_ptr_range outs[5] = {
        {weight_out, e4},
        {do_tm ? tm_u_out : NULL, do_tm ? e4 : 0u},
        {do_tm ? tm_x_out : NULL, do_tm ? e4 : 0u},
        {x_pre_out, n4},
        {y_post_out, n4},
    };
    const neuro_ptr_range ins[9] = {
        {row_ptr, (size_t)(N + 1u) * 4u},
        {col_idx, e4},
        {weight_in, e4},
        {do_tm ? tm_u_in : NULL, do_tm ? e4 : 0u},
        {do_tm ? tm_x_in : NULL, do_tm ? e4 : 0u},
        {pre_spikes, sp4},
        {post_spikes, sp4},
        {x_pre_in, n4},
        {y_post_in, n4},
    };
    if (check_ptr_overlaps(outs, 5u, ins, 9u)) return BM_ERR_ARG;

    const uint32_t threads = resolve_threads(params, (uint64_t)E * 28ull);
    st = bm_neuro_validate_stdp(desc, row_ptr, col_idx, weight_in, tm_u_in,
                                tm_x_in, x_pre_in, y_post_in, threads);
    if (st != BM_OK) return st;

    const size_t hist_el = (size_t)T * N;
    const size_t mask_el = T <= 32u ? (size_t)N : 0u;
    const size_t sc_bytes =
        (2u * hist_el + 2u * mask_el) * sizeof(float);
    float *sc = (float *)malloc(sc_bytes > 64u ? sc_bytes : 64u);
    if (sc == NULL) return BM_ERR_MEMORY;
    float *x_hist = sc;
    float *y_hist = x_hist + hist_el;
    uint32_t *pre_m32 =
        mask_el > 0u ? (uint32_t *)(y_hist + hist_el) : NULL;
    uint32_t *post_m32 = mask_el > 0u ? (pre_m32 + mask_el) : NULL;

    st = bm_neuro_stdp_build_traces_cpu(desc, pre_spikes, post_spikes, x_pre_in,
                                        y_post_in, x_pre_out, y_post_out,
                                        x_hist, y_hist, pre_m32, post_m32,
                                        threads);
    if (st == BM_OK) {
        st = bm_neuro_cpu_stdp_edge_range(desc, row_ptr, col_idx, weight_in,
                                          do_tm ? tm_u_in : NULL,
                                          do_tm ? tm_x_in : NULL, pre_spikes,
                                          post_spikes, x_hist, y_hist, pre_m32,
                                          post_m32, 0u, E, weight_out,
                                          do_tm ? tm_u_out : NULL,
                                          do_tm ? tm_x_out : NULL, threads);
    }
    free(sc);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = E;
        vec_stats_f32(weight_out, E, &info->output_rms, &info->output_peak);
        double sw = 0.0;
        for (uint32_t e = 0u; e < E; e++) sw += (double)weight_out[e];
        info->mean_weight = sw / (double)E;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4: Multi-Channel Neural Probe Spike Template Matching (CPU SME2/NEON)
// ---------------------------------------------------------------------------

HIDDEN bm_status bm_neuro_validate_templates_cpu(
    const bm_neuro_spike_match_desc *desc, const float *templates,
    float *tpl_norms_out, uint32_t threads)
{
    const uint32_t C = desc->n_channels;
    const uint32_t K = desc->n_templates;
    const uint32_t W = desc->width;
    const size_t cw = (size_t)C * W;
    const size_t kcw = (size_t)K * cw;
    const float *ta[1] = {templates};
    bm_status err = scan_arrays_nonfin_parallel(ta, 1u, kcw, threads);
    if (err == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;

    const int do_norm = (desc->flags & BM_NEURO_MATCH_NORMALIZE) != 0u;
    for (uint32_t k = 0u; k < K; k++) {
        const float nrm = safe_norm_f32(templates + (size_t)k * cw, cw);
        if (!isfinite(nrm)) return BM_ERR_NONFINITE;
        if (do_norm && !(nrm > 0.0f)) err = merge_err(err, BM_ERR_RANGE);
        if (tpl_norms_out != NULL) tpl_norms_out[k] = nrm;
    }
    return err;
}

HIDDEN bm_status bm_neuro_validate_spike_match(
    const bm_neuro_spike_match_desc *desc, const float *recording,
    const float *templates, float *tpl_norms_out, uint32_t threads)
{
    const uint32_t C = desc->n_channels;
    const uint32_t T = desc->n_samples;
    const size_t ct = (size_t)C * T;
    bm_status err =
        bm_neuro_validate_templates_cpu(desc, templates, tpl_norms_out, threads);
    if (err == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    const float *ra[1] = {recording};
    return merge_err(err, scan_arrays_nonfin_parallel(ra, 1u, ct, threads));
}

typedef struct trans_tile_ctx {
    const float *src;
    float *dst;
    uint32_t rows, cols, src_ld, col_off;
    float chunk_max[BM_POOL_MAX_CHUNKS];
} trans_tile_ctx;

// Cache-blocked 8x8 transpose: src[rows][src_ld] (cols starting at col_off) -> dst[cols][rows].
static void trans_tile_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    trans_tile_ctx *c = (trans_tile_ctx *)arg;
    const uint32_t rows = c->rows, cols = c->cols;
    const uint32_t sld = c->src_ld, coff = c->col_off;
    const uint32_t j0 = (uint32_t)(((uint64_t)cols * idx) / chunks);
    const uint32_t j1 = (uint32_t)(((uint64_t)cols * (idx + 1u)) / chunks);
    float mx = 0.0f;
    for (uint32_t jb = j0; jb < j1; jb += 8u) {
        const uint32_t je = (jb + 8u < j1) ? (jb + 8u) : j1;
        for (uint32_t ib = 0u; ib < rows; ib += 8u) {
            const uint32_t ie = (ib + 8u < rows) ? (ib + 8u) : rows;
            for (uint32_t i = ib; i < ie; i++) {
                const float *sr = c->src + (size_t)i * sld + coff;
                for (uint32_t j = jb; j < je; j++) {
                    const float v = sr[j];
                    const float av = fabsf(v);
                    if (av > mx) mx = av;
                    c->dst[(size_t)j * rows + i] = v;
                }
            }
        }
    }
    c->chunk_max[idx] = mx;
}

static float transpose_sub_f32_parallel(const float *src, float *dst,
                                        uint32_t rows, uint32_t cols,
                                        uint32_t src_ld, uint32_t col_off,
                                        uint32_t threads)
{
    trans_tile_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.src = src;
    ctx.dst = dst;
    ctx.rows = rows;
    ctx.cols = cols;
    ctx.src_ld = src_ld;
    ctx.col_off = col_off;
    uint32_t active = 1u;
    if (threads <= 1u || (uint64_t)rows * cols < 16384ull) {
        trans_tile_worker(&ctx, 0u, 1u);
    } else {
        active = threads * 2u;
        if (active > BM_POOL_MAX_CHUNKS) active = BM_POOL_MAX_CHUNKS;
        bm_pool_run(trans_tile_worker, &ctx, threads, active);
    }
    float mx = 0.0f;
    for (uint32_t ch = 0u; ch < active; ch++) {
        if (ctx.chunk_max[ch] > mx) mx = ctx.chunk_max[ch];
    }
    return mx;
}

typedef struct sm_rec_scan_ctx {
    const float *rec;
    uint32_t C, T, t0, len;
    _Atomic int has_nf;
} sm_rec_scan_ctx;

static void sm_rec_scan_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    sm_rec_scan_ctx *c = (sm_rec_scan_ctx *)arg;
    const uint32_t c0 = (uint32_t)(((uint64_t)c->C * idx) / chunks);
    const uint32_t c1 = (uint32_t)(((uint64_t)c->C * (idx + 1u)) / chunks);
    const float32x4_t inf_v = vdupq_n_f32(INFINITY);
    for (uint32_t ch = c0; ch < c1; ch++) {
        if (atomic_load_explicit(&c->has_nf, memory_order_relaxed) != 0) return;
        const float *row = c->rec + (size_t)ch * c->T + c->t0;
        uint32_t i = 0u;
        uint32x4_t ok = vdupq_n_u32(0xFFFFFFFFu);
        for (; i + 4u <= c->len; i += 4u) {
            ok = vandq_u32(ok, vcltq_f32(vabsq_f32(vld1q_f32(row + i)), inf_v));
        }
        if (vminvq_u32(ok) == 0u) {
            atomic_store_explicit(&c->has_nf, 1, memory_order_relaxed);
            return;
        }
        for (; i < c->len; i++) {
            if (!isfinite(row[i])) {
                atomic_store_explicit(&c->has_nf, 1, memory_order_relaxed);
                return;
            }
        }
    }
}

typedef struct sm_x_copy_ctx {
    const float *rec;
    float *x_sub;
    uint32_t C, T, t0, win_len;
} sm_x_copy_ctx;

static void sm_x_copy_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    sm_x_copy_ctx *c = (sm_x_copy_ctx *)arg;
    const uint32_t c0 = (uint32_t)(((uint64_t)c->C * idx) / chunks);
    const uint32_t c1 = (uint32_t)(((uint64_t)c->C * (idx + 1u)) / chunks);
    const size_t bytes = (size_t)c->win_len * sizeof(float);
    for (uint32_t ch = c0; ch < c1; ch++) {
        memcpy(c->x_sub + (size_t)ch * c->win_len,
               c->rec + (size_t)ch * c->T + c->t0, bytes);
    }
}

typedef struct sm_shift_acc_ctx {
    const float *p_sub;
    float *acc_kt;
    uint32_t K, w_len, tau0, tb, win_len;
    int first_batch;
} sm_shift_acc_ctx;

static void sm_shift_acc_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    sm_shift_acc_ctx *c = (sm_shift_acc_ctx *)arg;
    const uint32_t K = c->K, wl = c->w_len, tau0 = c->tau0;
    const uint32_t tb = c->tb, win_len = c->win_len;
    const uint32_t k0 = (uint32_t)(((uint64_t)K * idx) / chunks);
    const uint32_t k1 = (uint32_t)(((uint64_t)K * (idx + 1u)) / chunks);
    const size_t diag_stride = (size_t)win_len + 1u;

    for (uint32_t k = k0; k < k1; k++) {
        float *dst = c->acc_kt + (size_t)k * tb;
        const float *pbase =
            c->p_sub + (size_t)k * wl * win_len + (size_t)tau0;
        uint32_t j = 0u;
        for (; j + 8u <= tb; j += 8u) {
            float32x4_t s0 = c->first_batch ? vdupq_n_f32(0.0f) : vld1q_f32(dst + j);
            float32x4_t s1 = c->first_batch ? vdupq_n_f32(0.0f) : vld1q_f32(dst + j + 4u);
            const float *p = pbase + j;
            for (uint32_t dt = 0u; dt < wl; dt++) {
                s0 = vaddq_f32(s0, vld1q_f32(p));
                s1 = vaddq_f32(s1, vld1q_f32(p + 4u));
                p += diag_stride;
            }
            vst1q_f32(dst + j, s0);
            vst1q_f32(dst + j + 4u, s1);
        }
        for (; j + 4u <= tb; j += 4u) {
            float32x4_t s0 = c->first_batch ? vdupq_n_f32(0.0f) : vld1q_f32(dst + j);
            const float *p = pbase + j;
            for (uint32_t dt = 0u; dt < wl; dt++) {
                s0 = vaddq_f32(s0, vld1q_f32(p));
                p += diag_stride;
            }
            vst1q_f32(dst + j, s0);
        }
        for (; j < tb; j++) {
            float s = c->first_batch ? 0.0f : dst[j];
            const float *p = pbase + j;
            for (uint32_t dt = 0u; dt < wl; dt++) {
                s += *p;
                p += diag_stride;
            }
            dst[j] = s;
        }
    }
}

typedef struct sm_store_ctx {
    const float *acc_kt;
    const float *norms;
    float *score_out;
    uint32_t K, tb, t_base;
    int post_div;
    _Atomic int err;
} sm_store_ctx;

static void sm_store_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    sm_store_ctx *c = (sm_store_ctx *)arg;
    const uint32_t K = c->K, tb = c->tb;
    const uint32_t j0 = (uint32_t)(((uint64_t)tb * idx) / chunks);
    const uint32_t j1 = (uint32_t)(((uint64_t)tb * (idx + 1u)) / chunks);
    const float32x4_t inf_v = vdupq_n_f32(INFINITY);
    int bad = 0;

    uint32_t j = j0;
    if (!c->post_div) {
        for (; j + 4u <= j1; j += 4u) {
            float *o0 = c->score_out + (size_t)(c->t_base + j + 0u) * K;
            float *o1 = c->score_out + (size_t)(c->t_base + j + 1u) * K;
            float *o2 = c->score_out + (size_t)(c->t_base + j + 2u) * K;
            float *o3 = c->score_out + (size_t)(c->t_base + j + 3u) * K;
            uint32_t k = 0u;
            uint32x4_t ok = vdupq_n_u32(0xFFFFFFFFu);
            for (; k + 4u <= K; k += 4u) {
                const float32x4_t a0 = vld1q_f32(c->acc_kt + (size_t)(k + 0u) * tb + j);
                const float32x4_t a1 = vld1q_f32(c->acc_kt + (size_t)(k + 1u) * tb + j);
                const float32x4_t a2 = vld1q_f32(c->acc_kt + (size_t)(k + 2u) * tb + j);
                const float32x4_t a3 = vld1q_f32(c->acc_kt + (size_t)(k + 3u) * tb + j);
                const float32x4x2_t t01 = vtrnq_f32(a0, a1);
                const float32x4x2_t t23 = vtrnq_f32(a2, a3);
                const float32x4_t r0 =
                    vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0]));
                const float32x4_t r1 =
                    vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1]));
                const float32x4_t r2 =
                    vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0]));
                const float32x4_t r3 =
                    vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1]));
                ok = vandq_u32(ok, vcltq_f32(vabsq_f32(r0), inf_v));
                ok = vandq_u32(ok, vcltq_f32(vabsq_f32(r1), inf_v));
                ok = vandq_u32(ok, vcltq_f32(vabsq_f32(r2), inf_v));
                ok = vandq_u32(ok, vcltq_f32(vabsq_f32(r3), inf_v));
                vst1q_f32(o0 + k, r0);
                vst1q_f32(o1 + k, r1);
                vst1q_f32(o2 + k, r2);
                vst1q_f32(o3 + k, r3);
            }
            if (vminvq_u32(ok) == 0u) bad = 1;
            for (; k < K; k++) {
                const float *sr = c->acc_kt + (size_t)k * tb + j;
                for (uint32_t r = 0u; r < 4u; r++) {
                    if (!isfinite(sr[r])) bad = 1;
                    c->score_out[(size_t)(c->t_base + j + r) * K + k] = sr[r];
                }
            }
        }
    }
    for (; j < j1; j++) {
        float *out_row = c->score_out + (size_t)(c->t_base + j) * K;
        for (uint32_t k = 0u; k < K; k++) {
            float v = c->acc_kt[(size_t)k * tb + j];
            if (c->post_div) v /= c->norms[k];
            if (!isfinite(v)) bad = 1;
            out_row[k] = v;
        }
    }
    if (bad) atomic_record_err(&c->err, BM_ERR_NONFINITE);
}

// Computes score_out[t * K + k] for t in [t_lo, t_hi) via L2-resident batched-lag SME2 SGEMM:
// Copies X_sub[C x (tb + W - 1)] ONCE per time block, computes w_blk lags in a single
// bm_sme_sgemm(K * w_blk, win_len, C), and shift-accumulates in L2 with NEON.
HIDDEN bm_status bm_neuro_cpu_spike_match_range(
    const bm_neuro_spike_match_desc *desc, const float *recording,
    const float *templates, const float *tpl_norms, uint32_t t_lo,
    uint32_t t_hi, float *score_out, uint32_t threads)
{
    if (t_lo >= t_hi) return BM_OK;
    const uint32_t C = desc->n_channels;
    const uint32_t T = desc->n_samples;
    const uint32_t K = desc->n_templates;
    const uint32_t W = desc->width;
    const int do_norm = (desc->flags & BM_NEURO_MATCH_NORMALIZE) != 0u;
    const uint32_t span = t_hi - t_lo;

    // Validate this slice's recording window [t_lo, t_hi + W - 1) before writing score_out.
    {
        sm_rec_scan_ctx sc = {recording, C, T, t_lo, span + W - 1u, 0};
        if (threads <= 1u || (uint64_t)C * (span + W - 1u) < 32768ull) {
            sm_rec_scan_worker(&sc, 0u, 1u);
        } else {
            uint32_t ch = threads < C ? threads : C;
            if (ch > BM_POOL_MAX_CHUNKS) ch = BM_POOL_MAX_CHUNKS;
            bm_pool_run(sm_rec_scan_worker, &sc, threads, ch);
        }
        if (atomic_load_explicit(&sc.has_nf, memory_order_relaxed) != 0) {
            return BM_ERR_NONFINITE;
        }
    }

    // Choose lag batch size w_blk so K * w_blk <= 512 (keeps packed A <= 256 KB, L2-resident).
    uint32_t w_blk = 512u / K;
    if (w_blk < 1u) w_blk = 1u;
    if (w_blk > W) w_blk = W;

    // Choose L2-resident time block tb so x_sub + acc_kt + p_sub <= ~6 MB.
    uint32_t t_blk = 2048u;
    const uint64_t row_floats =
        (uint64_t)C + (uint64_t)K + (uint64_t)K * w_blk;
    if (row_floats * (t_blk + W) * 4ull > (8ull << 20)) {
        uint64_t tb_est = (8ull << 20) / (row_floats * 4ull);
        t_blk = tb_est > W + 256ull ? (uint32_t)(tb_est - W) : 256u;
    }
    if (t_blk > span) t_blk = span;

    const uint32_t max_win = t_blk + W - 1u;
    const size_t phi_n = ((size_t)K * w_blk * C + 15u) & ~(size_t)15u;
    const size_t x_n = ((size_t)C * max_win + 15u) & ~(size_t)15u;
    const size_t acc_n = ((size_t)K * t_blk + 15u) & ~(size_t)15u;
    const size_t p_n = ((size_t)K * w_blk * max_win + 15u) & ~(size_t)15u;
    const size_t all_phi_floats = (size_t)W * K * C;
    const size_t phi_all_n = (all_phi_floats * sizeof(float) <= (4u << 20))
                                 ? ((all_phi_floats + 15u) & ~(size_t)15u)
                                 : 0u;
    const size_t tot_bytes =
        (phi_all_n + phi_n + x_n + acc_n + p_n) * sizeof(float);

    float *tls = (float *)neuro_tls_get(tot_bytes);
    if (tls == NULL) return BM_ERR_MEMORY;
    float *phi_all = phi_all_n > 0u ? tls : NULL;
    float *phi_b = tls + phi_all_n;
    float *x_sub = phi_b + phi_n;
    float *acc_kt = x_sub + x_n;
    float *p_sub = acc_kt + acc_n;

    int post_div = 0;
    for (uint32_t k = 0u; k < K; k++) {
        if (do_norm && (tpl_norms[k] < 1e-18f || tpl_norms[k] > 1e18f)) {
            post_div = 1;
        }
    }

    if (phi_all != NULL) {
        size_t pos = 0u;
        for (uint32_t tau0 = 0u; tau0 < W; tau0 += w_blk) {
            const uint32_t wl = (W - tau0 < w_blk) ? (W - tau0) : w_blk;
            for (uint32_t k = 0u; k < K; k++) {
                const float inv =
                    (do_norm && !post_div) ? (1.0f / tpl_norms[k]) : 1.0f;
                const float *tk = templates + (size_t)k * C * W;
                for (uint32_t dt = 0u; dt < wl; dt++) {
                    float *dst = phi_all + pos;
                    for (uint32_t c = 0u; c < C; c++) {
                        dst[c] = tk[(size_t)c * W + (tau0 + dt)] * inv;
                    }
                    pos += C;
                }
            }
        }
    }

    bm_status st = BM_OK;
    for (uint32_t off = 0u; off < span && st == BM_OK; off += t_blk) {
        const uint32_t tb = (span - off < t_blk) ? (span - off) : t_blk;
        const uint32_t win_len = tb + W - 1u;
        const size_t ktb = (size_t)K * tb;

        sm_x_copy_ctx cp = {recording, x_sub, C, T, t_lo + off, win_len};
        if (threads <= 1u || (uint64_t)C * win_len < 32768ull) {
            sm_x_copy_worker(&cp, 0u, 1u);
        } else {
            uint32_t ch = threads < C ? threads : C;
            if (ch > BM_POOL_MAX_CHUNKS) ch = BM_POOL_MAX_CHUNKS;
            bm_pool_run(sm_x_copy_worker, &cp, threads, ch);
        }

        size_t phi_off = 0u;
        for (uint32_t tau0 = 0u; tau0 < W && st == BM_OK; tau0 += w_blk) {
            const uint32_t wl = (W - tau0 < w_blk) ? (W - tau0) : w_blk;
            const float *a_use;
            if (phi_all != NULL) {
                a_use = phi_all + phi_off;
                phi_off += (size_t)K * wl * C;
            } else {
                for (uint32_t k = 0u; k < K; k++) {
                    const float inv =
                        (do_norm && !post_div) ? (1.0f / tpl_norms[k]) : 1.0f;
                    const float *tk = templates + (size_t)k * C * W;
                    for (uint32_t dt = 0u; dt < wl; dt++) {
                        float *dst =
                            phi_b + ((size_t)k * wl + dt) * C;
                        for (uint32_t c = 0u; c < C; c++) {
                            dst[c] = tk[(size_t)c * W + (tau0 + dt)] * inv;
                        }
                    }
                }
                a_use = phi_b;
            }
            st = neuro_sgemm((size_t)K * wl, win_len, C, a_use, x_sub, p_sub,
                             threads);
            if (st == BM_OK) {
                sm_shift_acc_ctx ac = {p_sub, acc_kt, K, wl, tau0, tb, win_len,
                                       tau0 == 0u};
                if (threads <= 1u || ktb * wl < 32768u) {
                    sm_shift_acc_worker(&ac, 0u, 1u);
                } else {
                    uint32_t ch = threads < K ? threads : K;
                    if (ch > BM_POOL_MAX_CHUNKS) ch = BM_POOL_MAX_CHUNKS;
                    bm_pool_run(sm_shift_acc_worker, &ac, threads, ch);
                }
            }
        }
        if (st == BM_OK) {
            sm_store_ctx sc = {acc_kt, tpl_norms, score_out, K, tb, t_lo + off,
                               (do_norm && post_div), 0};
            if (threads <= 1u || ktb < 32768u) {
                sm_store_worker(&sc, 0u, 1u);
            } else {
                uint32_t ch = threads * 2u;
                if (ch > BM_POOL_MAX_CHUNKS) ch = BM_POOL_MAX_CHUNKS;
                bm_pool_run(sm_store_worker, &sc, threads, ch);
            }
            st = (bm_status)atomic_load_explicit(&sc.err, memory_order_relaxed);
        }
    }

    return st;
}

typedef struct nms_arg_ctx {
    const float *score;
    uint32_t t_out, K;
    float *best_sc;
    uint32_t *best_k;
    double chunk_max[BM_POOL_MAX_CHUNKS];
} nms_arg_ctx;

static void nms_argmax_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    nms_arg_ctx *c = (nms_arg_ctx *)arg;
    const uint32_t a = (uint32_t)(((uint64_t)c->t_out * idx) / chunks);
    const uint32_t b = (uint32_t)(((uint64_t)c->t_out * (idx + 1u)) / chunks);
    const uint32_t K = c->K;
    double gmax = -DBL_MAX;
    for (uint32_t t = a; t < b; t++) {
        const float *row = c->score + (size_t)t * K;
        float mx = row[0];
        uint32_t mk = 0u;
        uint32_t k = 0u;
        if (K >= 8u) {
            float32x4_t vmax = vld1q_f32(row);
            uint32x4_t vidx = {0u, 1u, 2u, 3u};
            uint32x4_t cur = {4u, 5u, 6u, 7u};
            const uint32x4_t step4 = vdupq_n_u32(4u);
            for (k = 4u; k + 4u <= K; k += 4u) {
                const float32x4_t v = vld1q_f32(row + k);
                const uint32x4_t gt = vcgtq_f32(v, vmax);
                vmax = vbslq_f32(gt, v, vmax);
                vidx = vbslq_u32(gt, cur, vidx);
                cur = vaddq_u32(cur, step4);
            }
            float mv[4];
            uint32_t iv[4];
            vst1q_f32(mv, vmax);
            vst1q_u32(iv, vidx);
            mx = mv[0];
            mk = iv[0];
            for (uint32_t q = 1u; q < 4u; q++) {
                if (mv[q] > mx || (mv[q] == mx && iv[q] < mk)) {
                    mx = mv[q];
                    mk = iv[q];
                }
            }
        } else {
            k = 1u;
        }
        for (; k < K; k++) {
            if (row[k] > mx) {
                mx = row[k];
                mk = k;
            }
        }
        c->best_sc[t] = mx;
        c->best_k[t] = mk;
        if ((double)mx > gmax) gmax = (double)mx;
    }
    c->chunk_max[idx] = gmax;
}

HIDDEN bm_status bm_neuro_spike_match_nms_cpu(
    const bm_neuro_spike_match_desc *desc, const float *score_out,
    const float *tpl_norms, uint32_t *spike_count_out, uint32_t *spike_time_out,
    uint32_t *spike_tpl_out, float *spike_amp_out, double *max_score_out,
    uint32_t threads)
{
    const uint32_t t_out = desc->n_samples - desc->width + 1u;
    const uint32_t K = desc->n_templates;
    const uint32_t R = desc->nms_radius;
    const float thresh = desc->threshold;
    const int do_norm = (desc->flags & BM_NEURO_MATCH_NORMALIZE) != 0u;

    float *best_sc = (float *)malloc((size_t)t_out * sizeof(float));
    uint32_t *best_k = (uint32_t *)malloc((size_t)t_out * sizeof(uint32_t));
    if (best_sc == NULL || best_k == NULL) {
        free(best_sc);
        free(best_k);
        return BM_ERR_MEMORY;
    }

    nms_arg_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.score = score_out;
    ctx.t_out = t_out;
    ctx.K = K;
    ctx.best_sc = best_sc;
    ctx.best_k = best_k;

    uint32_t active_ch = 1u;
    if (threads <= 1u || t_out < 4096u) {
        nms_argmax_worker(&ctx, 0u, 1u);
    } else {
        active_ch = threads * 2u;
        if (active_ch > BM_POOL_MAX_CHUNKS) active_ch = BM_POOL_MAX_CHUNKS;
        bm_pool_run(nms_argmax_worker, &ctx, threads, active_ch);
    }
    double gmax = -DBL_MAX;
    for (uint32_t ch = 0u; ch < active_ch; ch++) {
        if (ctx.chunk_max[ch] > gmax) gmax = ctx.chunk_max[ch];
    }
    if (max_score_out != NULL) *max_score_out = gmax;

    if (spike_count_out != NULL) {
        uint32_t found = 0u;
        const uint32_t cap = desc->max_spikes;
        for (uint32_t t = 0u; t < t_out; t++) {
            const float s = best_sc[t];
            if (s < thresh) continue;
            const uint32_t lo = t > R ? t - R : 0u;
            const uint32_t hi = (t + R < t_out) ? (t + R) : (t_out - 1u);
            int is_peak = 1;
            for (uint32_t j = lo; j < t; j++) {
                if (best_sc[j] >= s) {
                    is_peak = 0;
                    break;
                }
            }
            for (uint32_t j = t + 1u; j <= hi && is_peak; j++) {
                if (best_sc[j] > s) {
                    is_peak = 0;
                    break;
                }
            }
            if (is_peak) {
                if (found < cap) {
                    const uint32_t k = best_k[t];
                    spike_time_out[found] = t;
                    spike_tpl_out[found] = k;
                    spike_amp_out[found] =
                        do_norm ? (s / tpl_norms[k]) : s;
                }
                found++;
            }
        }
        *spike_count_out = found;
    }

    free(best_sc);
    free(best_k);
    return BM_OK;
}

bm_status bm_cpu_neuro_spike_match_f32(
    const bm_neuro_spike_match_desc *desc, const float *recording,
    const float *templates, float *score_out, uint32_t *spike_count_out,
    uint32_t *spike_time_out, uint32_t *spike_tpl_out, float *spike_amp_out,
    const bm_neuro_params *params, bm_neuro_info *info)
{
    bm_status st = bm_neuro_params_check(params);
    if (st != BM_OK) return st;
    st = bm_neuro_spike_match_desc_check(desc);
    if (st != BM_OK) return st;

    if (recording == NULL || templates == NULL || score_out == NULL) {
        return BM_ERR_ARG;
    }
    const int want_peaks = (spike_count_out != NULL);
    if (want_peaks && desc->max_spikes > 0u &&
        (spike_time_out == NULL || spike_tpl_out == NULL ||
         spike_amp_out == NULL)) {
        return BM_ERR_ARG;
    }

    const uint32_t C = desc->n_channels;
    const uint32_t T = desc->n_samples;
    const uint32_t K = desc->n_templates;
    const uint32_t W = desc->width;
    const uint32_t t_out = T - W + 1u;
    const size_t sc4 = (size_t)t_out * K * 4u;
    const size_t ms4 = (want_peaks && desc->max_spikes > 0u)
                           ? (size_t)desc->max_spikes * 4u
                           : 0u;
    const neuro_ptr_range outs[5] = {
        {score_out, sc4},
        {spike_count_out, want_peaks ? 4u : 0u},
        {ms4 ? spike_time_out : NULL, ms4},
        {ms4 ? spike_tpl_out : NULL, ms4},
        {ms4 ? spike_amp_out : NULL, ms4},
    };
    const neuro_ptr_range ins[2] = {
        {recording, (size_t)C * T * 4u},
        {templates, (size_t)K * C * W * 4u},
    };
    if (check_ptr_overlaps(outs, 5u, ins, 2u)) return BM_ERR_ARG;

    const uint32_t threads = resolve_threads(
        params, (uint64_t)t_out * K * C * W * 2ull);
    float norms[BM_NEURO_MAX_TEMPLATES];
    st = bm_neuro_validate_spike_match(desc, recording, templates, norms,
                                       threads);
    if (st != BM_OK) return st;

    st = bm_neuro_cpu_spike_match_range(desc, recording, templates, norms, 0u,
                                        t_out, score_out, threads);
    if (st != BM_OK) return st;

    double max_sc = 0.0;
    if (want_peaks || info != NULL) {
        st = bm_neuro_spike_match_nms_cpu(
            desc, score_out, norms, spike_count_out,
            ms4 ? spike_time_out : NULL, ms4 ? spike_tpl_out : NULL,
            ms4 ? spike_amp_out : NULL, &max_sc, threads);
        if (st != BM_OK) return st;
    }

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = t_out;
        vec_stats_f32(score_out, (size_t)t_out * K, &info->output_rms,
                      &info->output_peak);
        info->detected_spikes = want_peaks ? *spike_count_out : 0u;
        info->max_score = max_sc;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5: EEG/MEG Inverse Source Localization (MNE/dSPM/sLORETA/LCMV)
// ---------------------------------------------------------------------------

typedef struct chol_syrk_ctx {
    double *a;
    uint32_t m, jb, nb;
} chol_syrk_ctx;

static void chol_syrk_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    chol_syrk_ctx *c = (chol_syrk_ctx *)arg;
    const uint32_t m = c->m, jb = c->jb, nb = c->nb;
    const uint32_t start = jb + nb;
    const uint32_t rem = m - start;
    // Triangle-balanced row split so every core does equal FLOPs.
    const uint64_t tot_work = (uint64_t)rem * (rem + 1ull) / 2ull;
    const uint64_t w0 = (tot_work * idx) / chunks;
    const uint64_t w1 = (tot_work * (idx + 1u)) / chunks;
    // Map cumulative triangle work back to row index i_rel in [0, rem].
    uint32_t r0 = (uint32_t)((sqrt(1.0 + 8.0 * (double)w0) - 1.0) * 0.5);
    uint32_t r1 = (idx + 1u == chunks)
                      ? rem
                      : (uint32_t)((sqrt(1.0 + 8.0 * (double)w1) - 1.0) * 0.5);
    while ((uint64_t)r0 * (r0 + 1ull) / 2ull < w0 && r0 < rem) r0++;
    if (idx + 1u < chunks) {
        while ((uint64_t)r1 * (r1 + 1ull) / 2ull < w1 && r1 < rem) r1++;
    }
    if (r0 >= r1) return;

    double *a = c->a;
    for (uint32_t i = start + r0; i < start + r1; i++) {
        double *ai = a + (size_t)i * m;
        const double *li = ai + jb;
        uint32_t k = start;
        for (; k + 4u <= i + 1u; k += 4u) {
            const double *l0 = a + (size_t)(k + 0u) * m + jb;
            const double *l1 = a + (size_t)(k + 1u) * m + jb;
            const double *l2 = a + (size_t)(k + 2u) * m + jb;
            const double *l3 = a + (size_t)(k + 3u) * m + jb;
            float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
            float64x2_t s2 = vdupq_n_f64(0.0), s3 = vdupq_n_f64(0.0);
            uint32_t p = 0u;
            for (; p + 2u <= nb; p += 2u) {
                const float64x2_t vi = vld1q_f64(li + p);
                s0 = vfmaq_f64(s0, vi, vld1q_f64(l0 + p));
                s1 = vfmaq_f64(s1, vi, vld1q_f64(l1 + p));
                s2 = vfmaq_f64(s2, vi, vld1q_f64(l2 + p));
                s3 = vfmaq_f64(s3, vi, vld1q_f64(l3 + p));
            }
            double d0 = vaddvq_f64(s0), d1 = vaddvq_f64(s1);
            double d2 = vaddvq_f64(s2), d3 = vaddvq_f64(s3);
            if (p < nb) {
                const double vip = li[p];
                d0 += vip * l0[p];
                d1 += vip * l1[p];
                d2 += vip * l2[p];
                d3 += vip * l3[p];
            }
            ai[k + 0u] -= d0;
            ai[k + 1u] -= d1;
            ai[k + 2u] -= d2;
            ai[k + 3u] -= d3;
        }
        for (; k <= i; k++) {
            const double *lk = a + (size_t)k * m + jb;
            float64x2_t s0 = vdupq_n_f64(0.0);
            uint32_t p = 0u;
            for (; p + 2u <= nb; p += 2u) {
                s0 = vfmaq_f64(s0, vld1q_f64(li + p), vld1q_f64(lk + p));
            }
            double dd = vaddvq_f64(s0);
            if (p < nb) dd += li[p] * lk[p];
            ai[k] -= dd;
        }
    }
}

// Parallel right-looking blocked NEON double-precision Cholesky (NB = 32).
// Returns BM_OK, BM_ERR_NONFINITE, or BM_ERR_RANGE (if not SPD).
static bm_status chol_factor_f64_par(double *a, uint32_t m, uint32_t threads)
{
    const uint32_t NB = 32u;
    for (uint32_t jb = 0u; jb < m; jb += NB) {
        const uint32_t nb = (m - jb < NB) ? (m - jb) : NB;
        // 1. Factor diagonal NB x NB panel.
        for (uint32_t jj = 0u; jj < nb; jj++) {
            const uint32_t j = jb + jj;
            double *aj = a + (size_t)j * m;
            double s = aj[j];
            for (uint32_t k = jb; k < j; k++) s -= aj[k] * aj[k];
            if (!isfinite(s)) return BM_ERR_NONFINITE;
            if (!(s > 0.0)) return BM_ERR_RANGE;
            const double d = sqrt(s);
            const double inv_d = 1.0 / d;
            const int fast_inv = (d > 1e-18 && d < 1e18);
            aj[j] = d;
            for (uint32_t i = j + 1u; i < jb + nb; i++) {
                double *ai = a + (size_t)i * m;
                double t = ai[j];
                for (uint32_t k = jb; k < j; k++) t -= ai[k] * aj[k];
                const double lij = fast_inv ? (t * inv_d) : (t / d);
                if (!isfinite(lij)) return BM_ERR_NONFINITE;
                ai[j] = lij;
            }
        }
        const uint32_t start = jb + nb;
        if (start >= m) break;
        // 2. Solve panel below diagonal: L[start..m, jb..start).
        for (uint32_t i = start; i < m; i++) {
            double *ai = a + (size_t)i * m;
            for (uint32_t jj = 0u; jj < nb; jj++) {
                const uint32_t j = jb + jj;
                const double *aj = a + (size_t)j * m;
                double t = ai[j];
                for (uint32_t k = jb; k < j; k++) t -= ai[k] * aj[k];
                const double d = aj[j];
                const double lij = t / d;
                if (!isfinite(lij)) return BM_ERR_NONFINITE;
                ai[j] = lij;
            }
        }
        // 3. Trailing symmetric rank-k update (parallel NEON).
        chol_syrk_ctx sc = {a, m, jb, nb};
        const uint32_t rem = m - start;
        if (threads <= 1u || rem < 48u) {
            chol_syrk_worker(&sc, 0u, 1u);
        } else {
            uint32_t ch = threads < rem / 8u ? threads : (rem / 8u);
            if (ch < 2u) ch = 2u;
            if (ch > BM_POOL_MAX_CHUNKS) ch = BM_POOL_MAX_CHUNKS;
            bm_pool_run(chol_syrk_worker, &sc, threads, ch);
        }
    }
    for (uint32_t i = 0u; i < m; i++) {
        memset(a + (size_t)i * m + i + 1u, 0, (size_t)(m - 1u - i) * sizeof(double));
    }
    return BM_OK;
}

typedef struct trsm_l1_ctx {
    const double *r;
    const double *rt; // transposed upper-triangular R^T [M x M] (NULL for mode 1)
    const float *y_f32; // mode 0: G X = Y [M x B]
    const double *c_f64; // mode 2: dSPM G U = L_c [M x M]
    float *out_f32;
    double *ws; // [chunks * M * 16]
    uint32_t m, cols;
    int mode; // 0 = G*X=Y, 1 = R*Rinv=I, 2 = dSPM (G^{-1} L_c)^T
    _Atomic int err;
} trsm_l1_ctx;

// L1-resident 16-column NEON double-precision triangular solver (zero 8 KB L1 conflict!).
static void trsm_l1_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    trsm_l1_ctx *c = (trsm_l1_ctx *)arg;
    const uint32_t m = c->m, cols = c->cols;
    const uint32_t n_blks = (cols + 15u) >> 4u;
    const uint32_t b0 = (uint32_t)(((uint64_t)n_blks * idx) / chunks);
    const uint32_t b1 = (uint32_t)(((uint64_t)n_blks * (idx + 1u)) / chunks);
    if (b0 >= b1) return;

    double *blk = c->ws + (size_t)idx * m * 16u;
    const double *r = c->r;
    const double *rt = c->rt;
    int bad = 0;

    for (uint32_t b = b0; b < b1; b++) {
        const uint32_t j0 = b * 16u;
        const uint32_t jb = (cols - j0 < 16u) ? (cols - j0) : 16u;
        const uint32_t i_start = (c->mode == 1) ? j0 : 0u;

        // Pack 16-col RHS block into contiguous L1 tile blk[m][16].
        if (c->mode == 0) {
            for (uint32_t i = 0u; i < m; i++) {
                double *bi = blk + (size_t)i * 16u;
                const float *yi = c->y_f32 + (size_t)i * cols + j0;
                for (uint32_t k = 0u; k < jb; k++) bi[k] = (double)yi[k];
                for (uint32_t k = jb; k < 16u; k++) bi[k] = 0.0;
            }
        } else if (c->mode == 1) {
            for (uint32_t i = 0u; i < i_start; i++) {
                float *oi = c->out_f32 + (size_t)i * cols + j0;
                for (uint32_t k = 0u; k < jb; k++) oi[k] = 0.0f;
            }
            for (uint32_t i = i_start; i < m; i++) {
                double *bi = blk + (size_t)i * 16u;
                memset(bi, 0, 16u * sizeof(double));
                if (i < j0 + jb) bi[i - j0] = 1.0;
            }
        } else {
            for (uint32_t i = 0u; i < m; i++) {
                double *bi = blk + (size_t)i * 16u;
                const double *ci = c->c_f64 + (size_t)i * cols + j0;
                for (uint32_t k = 0u; k < jb; k++) bi[k] = ci[k];
                for (uint32_t k = jb; k < 16u; k++) bi[k] = 0.0;
            }
        }

        // Forward substitution: R * Z = RHS.
        for (uint32_t i = i_start; i < m; i++) {
            const double *ri = r + (size_t)i * m;
            double *bi = blk + (size_t)i * 16u;
            float64x2_t v0 = vld1q_f64(bi + 0u), v1 = vld1q_f64(bi + 2u);
            float64x2_t v2 = vld1q_f64(bi + 4u), v3 = vld1q_f64(bi + 6u);
            float64x2_t v4 = vld1q_f64(bi + 8u), v5 = vld1q_f64(bi + 10u);
            float64x2_t v6 = vld1q_f64(bi + 12u), v7 = vld1q_f64(bi + 14u);
            for (uint32_t k = i_start; k < i; k++) {
                const float64x2_t rk = vdupq_n_f64(ri[k]);
                const double *bk = blk + (size_t)k * 16u;
                v0 = vfmsq_f64(v0, rk, vld1q_f64(bk + 0u));
                v1 = vfmsq_f64(v1, rk, vld1q_f64(bk + 2u));
                v2 = vfmsq_f64(v2, rk, vld1q_f64(bk + 4u));
                v3 = vfmsq_f64(v3, rk, vld1q_f64(bk + 6u));
                v4 = vfmsq_f64(v4, rk, vld1q_f64(bk + 8u));
                v5 = vfmsq_f64(v5, rk, vld1q_f64(bk + 10u));
                v6 = vfmsq_f64(v6, rk, vld1q_f64(bk + 12u));
                v7 = vfmsq_f64(v7, rk, vld1q_f64(bk + 14u));
            }
            const float64x2_t inv = vdupq_n_f64(1.0 / ri[i]);
            vst1q_f64(bi + 0u, vmulq_f64(v0, inv));
            vst1q_f64(bi + 2u, vmulq_f64(v1, inv));
            vst1q_f64(bi + 4u, vmulq_f64(v2, inv));
            vst1q_f64(bi + 6u, vmulq_f64(v3, inv));
            vst1q_f64(bi + 8u, vmulq_f64(v4, inv));
            vst1q_f64(bi + 10u, vmulq_f64(v5, inv));
            vst1q_f64(bi + 12u, vmulq_f64(v6, inv));
            vst1q_f64(bi + 14u, vmulq_f64(v7, inv));
            if (c->mode == 1) {
                float *oi = c->out_f32 + (size_t)i * cols + j0;
                for (uint32_t k = 0u; k < jb; k++) {
                    const float fv = (float)bi[k];
                    if (!isfinite(fv)) bad = 1;
                    oi[k] = fv;
                }
            }
        }
        if (c->mode == 1) continue;

        // Backward substitution: R^T * X = Z (contiguous loads from rt!).
        for (uint32_t ii = m; ii > 0u; ii--) {
            const uint32_t i = ii - 1u;
            const double *rti = rt + (size_t)i * m;
            double *bi = blk + (size_t)i * 16u;
            float64x2_t v0 = vld1q_f64(bi + 0u), v1 = vld1q_f64(bi + 2u);
            float64x2_t v2 = vld1q_f64(bi + 4u), v3 = vld1q_f64(bi + 6u);
            float64x2_t v4 = vld1q_f64(bi + 8u), v5 = vld1q_f64(bi + 10u);
            float64x2_t v6 = vld1q_f64(bi + 12u), v7 = vld1q_f64(bi + 14u);
            for (uint32_t k = i + 1u; k < m; k++) {
                const float64x2_t rk = vdupq_n_f64(rti[k]);
                const double *bk = blk + (size_t)k * 16u;
                v0 = vfmsq_f64(v0, rk, vld1q_f64(bk + 0u));
                v1 = vfmsq_f64(v1, rk, vld1q_f64(bk + 2u));
                v2 = vfmsq_f64(v2, rk, vld1q_f64(bk + 4u));
                v3 = vfmsq_f64(v3, rk, vld1q_f64(bk + 6u));
                v4 = vfmsq_f64(v4, rk, vld1q_f64(bk + 8u));
                v5 = vfmsq_f64(v5, rk, vld1q_f64(bk + 10u));
                v6 = vfmsq_f64(v6, rk, vld1q_f64(bk + 12u));
                v7 = vfmsq_f64(v7, rk, vld1q_f64(bk + 14u));
            }
            const float64x2_t inv = vdupq_n_f64(1.0 / rti[i]);
            vst1q_f64(bi + 0u, vmulq_f64(v0, inv));
            vst1q_f64(bi + 2u, vmulq_f64(v1, inv));
            vst1q_f64(bi + 4u, vmulq_f64(v2, inv));
            vst1q_f64(bi + 6u, vmulq_f64(v3, inv));
            vst1q_f64(bi + 8u, vmulq_f64(v4, inv));
            vst1q_f64(bi + 10u, vmulq_f64(v5, inv));
            vst1q_f64(bi + 12u, vmulq_f64(v6, inv));
            vst1q_f64(bi + 14u, vmulq_f64(v7, inv));
            if (c->mode == 0) {
                float *oi = c->out_f32 + (size_t)i * cols + j0;
                for (uint32_t k = 0u; k < jb; k++) {
                    const float fv = (float)bi[k];
                    if (!isfinite(fv)) bad = 1;
                    oi[k] = fv;
                }
            } else {
                for (uint32_t k = 0u; k < jb; k++) {
                    const float fv = (float)bi[k];
                    if (!isfinite(fv)) bad = 1;
                    c->out_f32[(size_t)(j0 + k) * m + i] = fv;
                }
            }
        }
    }
    if (bad) atomic_record_err(&c->err, BM_ERR_NONFINITE);
}

static bm_status run_trsm_l1(const double *r, const double *rt,
                             const float *y_f32, const double *c_f64,
                             float *out_f32, double *ws, uint32_t m,
                             uint32_t cols, int mode, uint32_t threads)
{
    const uint32_t n_blks = (cols + 15u) >> 4u;
    uint32_t ch = 1u;
    if (threads > 1u && n_blks > 1u && (uint64_t)m * m * cols >= 65536ull) {
        ch = threads < n_blks ? threads : n_blks;
        if (ch > BM_POOL_MAX_CHUNKS) ch = BM_POOL_MAX_CHUNKS;
    }
    trsm_l1_ctx ctx = {r, rt, y_f32, c_f64, out_f32, ws, m, cols, mode, 0};
    if (ch <= 1u) {
        trsm_l1_worker(&ctx, 0u, 1u);
    } else {
        bm_pool_run(trsm_l1_worker, &ctx, threads, ch);
    }
    return (bm_status)atomic_load_explicit(&ctx.err, memory_order_relaxed);
}

static bm_status sloc_factor_and_solve_cpu(
    const bm_neuro_source_loc_desc *desc, double *g_chol,
    const double *c_chol_in, const float *sensor_data, float *norm_mat_out,
    float *x_mat_out, double *rt, double *ws, uint32_t threads)
{
    const uint32_t M = desc->n_sensors;
    const uint32_t B = desc->n_timepoints;
    bm_status st = chol_factor_f64_par(g_chol, M, threads);
    if (st != BM_OK) return st;

    for (uint32_t i = 0u; i < M; i++) {
        for (uint32_t k = i; k < M; k++) {
            rt[(size_t)i * M + k] = g_chol[(size_t)k * M + i];
        }
    }
    st = run_trsm_l1(g_chol, rt, sensor_data, NULL, x_mat_out, ws, M, B, 0,
                     threads);
    if (st != BM_OK) return st;

    if (norm_mat_out != NULL) {
        if (desc->method == BM_NEURO_SOURCE_DSPM) {
            st = run_trsm_l1(g_chol, rt, NULL, c_chol_in, norm_mat_out, ws, M,
                             M, 2, threads);
        } else {
            st = run_trsm_l1(g_chol, NULL, NULL, NULL, norm_mat_out, ws, M, M,
                             1, threads);
        }
    }
    return st;
}

HIDDEN bm_status bm_neuro_validate_source_loc(
    const bm_neuro_source_loc_desc *desc, const float *lead_field,
    const float *cov, const float *sensor_data, uint32_t threads)
{
    const uint32_t M = desc->n_sensors;
    const uint32_t D = desc->n_dipoles;
    const uint32_t B = desc->n_timepoints;
    bm_status err = BM_OK;
    const float *la[1] = {lead_field};
    const float *ca[1] = {cov};
    const float *ya[1] = {sensor_data};
    err = merge_err(err, scan_arrays_nonfin_parallel(la, 1u, (size_t)M * D, threads));
    err = merge_err(err, scan_arrays_nonfin_parallel(ca, 1u, (size_t)M * M, threads));
    err = merge_err(err, scan_arrays_nonfin_parallel(ya, 1u, (size_t)M * B, threads));
    return err;
}

// Validates C and Y are finite and computes lower Cholesky factor c_chol_out = chol(sym(C)).
// Runs concurrently on CPU while GPU computes Gram G = L L^T + lambda C!
HIDDEN bm_status bm_neuro_source_loc_chol_c_cpu(
    const bm_neuro_source_loc_desc *desc, const float *cov,
    const float *sensor_data, double *c_chol_out, uint32_t threads)
{
    const uint32_t M = desc->n_sensors;
    const uint32_t B = desc->n_timepoints;
    const float *ca[1] = {cov};
    const float *ya[1] = {sensor_data};
    bm_status err = scan_arrays_nonfin_parallel(ca, 1u, (size_t)M * M, threads);
    err = merge_err(err, scan_arrays_nonfin_parallel(ya, 1u, (size_t)M * B, threads));
    if (err != BM_OK) return err;
    for (uint32_t i = 0u; i < M; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            const double cij = 0.5 * ((double)cov[(size_t)i * M + j] +
                                      (double)cov[(size_t)j * M + i]);
            c_chol_out[(size_t)i * M + j] = cij;
            c_chol_out[(size_t)j * M + i] = cij;
        }
    }
    return chol_factor_f64_par(c_chol_out, M, threads);
}

// Factors pre-assembled G [M x M] (using pre-factored c_chol_in) and computes norm_mat_out & x_mat_out.
HIDDEN bm_status bm_neuro_source_loc_prep_from_gram_cpu(
    const bm_neuro_source_loc_desc *desc, const float *gram_in,
    const double *c_chol_in, const float *sensor_data, float *norm_mat_out,
    float *x_mat_out, uint32_t threads)
{
    const uint32_t M = desc->n_sensors;
    const size_t mm = (size_t)M * M;
    const uint32_t max_ch =
        threads > BM_POOL_MAX_CHUNKS ? BM_POOL_MAX_CHUNKS : (threads > 0u ? threads : 1u);
    const size_t ws_d = (size_t)max_ch * M * 16u;
    double *buf = (double *)neuro_tls_get((2u * mm + ws_d) * sizeof(double));
    if (buf == NULL) return BM_ERR_MEMORY;
    double *g_chol = buf;
    double *rt = g_chol + mm;
    double *ws = rt + mm;

    for (uint32_t i = 0u; i < M; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            const double gij = 0.5 * ((double)gram_in[(size_t)i * M + j] +
                                      (double)gram_in[(size_t)j * M + i]);
            g_chol[(size_t)i * M + j] = gij;
            g_chol[(size_t)j * M + i] = gij;
        }
    }
    return sloc_factor_and_solve_cpu(desc, g_chol, c_chol_in, sensor_data,
                                     norm_mat_out, x_mat_out, rt, ws, threads);
}

// Host prep for source localization:
// Computes R (lower Cholesky of G = L L^T + lambda C, or C + lambda I for LCMV),
// R^{-1} (lower inverse for fast GPU/CPU matmul V = R^{-1} L),
// X = G^{-1} Y [M x B], and for dSPM also computes M_dspm = L_c^T R^{-T} R^{-1}
// so s_d^2 = ||M_dspm * L[:, d]||_2^2 in ONE matmul!
HIDDEN bm_status bm_neuro_source_loc_prep_cpu(
    const bm_neuro_source_loc_desc *desc, const float *lead_field,
    const float *cov, const float *sensor_data, float *norm_mat_out,
    float *x_mat_out, uint32_t threads)
{
    const uint32_t M = desc->n_sensors;
    const uint32_t D = desc->n_dipoles;
    const size_t mm = (size_t)M * M;
    const uint32_t max_ch =
        threads > BM_POOL_MAX_CHUNKS ? BM_POOL_MAX_CHUNKS : (threads > 0u ? threads : 1u);
    const size_t ws_d = (size_t)max_ch * M * 16u;
    const size_t gemm_need_f =
        (desc->method != BM_NEURO_SOURCE_LCMV && (uint64_t)M * M * D >= 65536ull)
            ? ((size_t)D * M + mm)
            : 0u;
    const size_t gemm_need_d = (gemm_need_f + 1u) >> 1u;

    double *buf =
        (double *)neuro_tls_get((3u * mm + ws_d + gemm_need_d) * sizeof(double));
    if (buf == NULL) return BM_ERR_MEMORY;
    double *c_chol = buf;
    double *g_chol = c_chol + mm;
    double *rt = g_chol + mm;
    double *ws = rt + mm;
    float *lt = (float *)(ws + ws_d);
    float *llt = lt + (size_t)D * M;

    // 1. Validate covariance C is SPD (symmetrized).
    for (uint32_t i = 0u; i < M; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            const double cij = 0.5 * ((double)cov[(size_t)i * M + j] +
                                      (double)cov[(size_t)j * M + i]);
            c_chol[(size_t)i * M + j] = cij;
            c_chol[(size_t)j * M + i] = cij;
        }
    }
    bm_status st = chol_factor_f64_par(c_chol, M, threads);
    if (st != BM_OK) return st;

    // 2. Form G = L L^T + lambda C (MNE/dSPM/sLORETA) or G = C + lambda I (LCMV).
    const double lam = (double)desc->lambda;
    if (desc->method == BM_NEURO_SOURCE_LCMV) {
        for (uint32_t i = 0u; i < M; i++) {
            for (uint32_t j = 0u; j <= i; j++) {
                double v = 0.5 * ((double)cov[(size_t)i * M + j] +
                                  (double)cov[(size_t)j * M + i]);
                if (i == j) v += lam;
                g_chol[(size_t)i * M + j] = v;
                g_chol[(size_t)j * M + i] = v;
            }
        }
    } else if (gemm_need_f > 0u) {
        const float lmax =
            transpose_sub_f32_parallel(lead_field, lt, M, D, D, 0u, threads);
        if (lmax > 1e-14f && lmax < 1e14f) {
            st = neuro_sgemm(M, M, D, lead_field, lt, llt, threads);
            if (st != BM_OK) return st;
            for (uint32_t i = 0u; i < M; i++) {
                for (uint32_t j = 0u; j <= i; j++) {
                    const double cij = 0.5 * ((double)cov[(size_t)i * M + j] +
                                              (double)cov[(size_t)j * M + i]);
                    const double gij =
                        0.5 * ((double)llt[(size_t)i * M + j] +
                               (double)llt[(size_t)j * M + i]) +
                        lam * cij;
                    g_chol[(size_t)i * M + j] = gij;
                    g_chol[(size_t)j * M + i] = gij;
                }
            }
        } else {
            for (uint32_t i = 0u; i < M; i++) {
                const float *li = lead_field + (size_t)i * D;
                for (uint32_t j = 0u; j <= i; j++) {
                    const float *lj = lead_field + (size_t)j * D;
                    double acc = 0.0;
                    for (uint32_t d = 0u; d < D; d++) {
                        acc += (double)li[d] * (double)lj[d];
                    }
                    const double cij = 0.5 * ((double)cov[(size_t)i * M + j] +
                                              (double)cov[(size_t)j * M + i]);
                    const double gij = acc + lam * cij;
                    g_chol[(size_t)i * M + j] = gij;
                    g_chol[(size_t)j * M + i] = gij;
                }
            }
        }
    } else {
        for (uint32_t i = 0u; i < M; i++) {
            const float *li = lead_field + (size_t)i * D;
            for (uint32_t j = 0u; j <= i; j++) {
                const float *lj = lead_field + (size_t)j * D;
                double acc = 0.0;
                for (uint32_t d = 0u; d < D; d++) {
                    acc += (double)li[d] * (double)lj[d];
                }
                const double cij = 0.5 * ((double)cov[(size_t)i * M + j] +
                                          (double)cov[(size_t)j * M + i]);
                const double gij = acc + lam * cij;
                g_chol[(size_t)i * M + j] = gij;
                g_chol[(size_t)j * M + i] = gij;
            }
        }
    }

    return sloc_factor_and_solve_cpu(desc, g_chol, c_chol, sensor_data,
                                     norm_mat_out, x_mat_out, rt, ws, threads);
}

typedef struct sloc_scale_ctx {
    float *j_slice;
    const float *norm_v; // [M x d_span] or NULL for MNE
    float *norm_out; // [d_span] or NULL
    uint32_t M, B, d_span;
    bm_neuro_source_method method;
    _Atomic int err;
} sloc_scale_ctx;

static void sloc_scale_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    sloc_scale_ctx *c = (sloc_scale_ctx *)arg;
    const uint32_t a = (uint32_t)(((uint64_t)c->d_span * idx) / chunks);
    const uint32_t b = (uint32_t)(((uint64_t)c->d_span * (idx + 1u)) / chunks);
    const uint32_t M = c->M, B = c->B;
    int bad = 0;

    // Process 4 dipoles at a time for coalesced NEON column-norm reads from norm_v[M x d_span].
    uint32_t d = a;
    if (c->method != BM_NEURO_SOURCE_MNE) {
        const float32x4_t vinf = vdupq_n_f32(INFINITY);
        for (; d + 4u <= b; d += 4u) {
            float32x4_t vmax = vdupq_n_f32(0.0f);
            uint32x4_t vok = vdupq_n_u32(0xFFFFFFFFu);
            for (uint32_t m = 0u; m < M; m++) {
                const float32x4_t v =
                    vabsq_f32(vld1q_f32(c->norm_v + (size_t)m * c->d_span + d));
                vok = vandq_u32(vok, vcltq_f32(v, vinf));
                vmax = vmaxq_f32(vmax, v);
            }
            if (vminvq_u32(vok) == 0u) {
                bad = 1;
                continue;
            }
            float mxa[4];
            vst1q_f32(mxa, vmax);
            const float mx_hi =
                fmaxf(fmaxf(mxa[0], mxa[1]), fmaxf(mxa[2], mxa[3]));
            const float mx_lo =
                fminf(fminf(mxa[0], mxa[1]), fminf(mxa[2], mxa[3]));
            double denoms[4] = {0.0, 0.0, 0.0, 0.0};
            if (mx_lo > 1e-14f && mx_hi < 1e14f) {
                float32x4_t ssq = vdupq_n_f32(0.0f);
                for (uint32_t m = 0u; m < M; m++) {
                    const float32x4_t v =
                        vld1q_f32(c->norm_v + (size_t)m * c->d_span + d);
                    ssq = vfmaq_f32(ssq, v, v);
                }
                float ssqa[4];
                vst1q_f32(ssqa, ssq);
                for (uint32_t k = 0u; k < 4u; k++) {
                    const double l2 = sqrt((double)ssqa[k]);
                    denoms[k] = (c->method == BM_NEURO_SOURCE_LCMV) ? (l2 * l2) : l2;
                }
            } else {
                for (uint32_t k = 0u; k < 4u; k++) {
                    double ssq = 0.0;
                    if (mxa[k] > 0.0f) {
                        for (uint32_t m = 0u; m < M; m++) {
                            const double q =
                                (double)c->norm_v[(size_t)m * c->d_span + d + k] /
                                (double)mxa[k];
                            ssq += q * q;
                        }
                    }
                    const double l2 =
                        (mxa[k] > 0.0f) ? ((double)mxa[k] * sqrt(ssq)) : 0.0;
                    denoms[k] = (c->method == BM_NEURO_SOURCE_LCMV) ? (l2 * l2) : l2;
                }
            }
            for (uint32_t k = 0u; k < 4u; k++) {
                float *row = c->j_slice + (size_t)(d + k) * B;
                const double denom = denoms[k];
                if (!isfinite(denom)) {
                    bad = 1;
                    continue;
                }
                if (c->norm_out != NULL) c->norm_out[d + k] = (float)denom;
                if (denom == 0.0) {
                    memset(row, 0, (size_t)B * sizeof(float));
                } else if (denom > 1e-18 && denom < 1e18) {
                    const float inv = (float)(1.0 / denom);
                    const float32x4_t vinv = vdupq_n_f32(inv);
                    uint32x4_t rok = vdupq_n_u32(0xFFFFFFFFu);
                    uint32_t t = 0u;
                    for (; t + 4u <= B; t += 4u) {
                        const float32x4_t v = vmulq_f32(vld1q_f32(row + t), vinv);
                        rok = vandq_u32(rok, vcltq_f32(vabsq_f32(v), vinf));
                        vst1q_f32(row + t, v);
                    }
                    if (vminvq_u32(rok) == 0u) bad = 1;
                    for (; t < B; t++) {
                        row[t] *= inv;
                        if (!isfinite(row[t])) bad = 1;
                    }
                } else {
                    for (uint32_t t = 0u; t < B; t++) {
                        row[t] = (float)((double)row[t] / denom);
                        if (!isfinite(row[t])) bad = 1;
                    }
                }
            }
        }
    }
    for (; d < b; d++) {
        float *row = c->j_slice + (size_t)d * B;
        if (c->method == BM_NEURO_SOURCE_MNE) {
            if (c->norm_out != NULL) c->norm_out[d] = 1.0f;
            for (uint32_t t = 0u; t < B; t++) {
                if (!isfinite(row[t])) bad = 1;
            }
            continue;
        }
        // Compute safe L2 norm of column d of norm_v [M x d_span].
        float mx = 0.0f;
        for (uint32_t m = 0u; m < M; m++) {
            const float v = fabsf(c->norm_v[(size_t)m * c->d_span + d]);
            if (!isfinite(v)) bad = 1;
            if (v > mx) mx = v;
        }
        double ssq = 0.0;
        if (mx > 0.0f) {
            for (uint32_t m = 0u; m < M; m++) {
                const double q =
                    (double)c->norm_v[(size_t)m * c->d_span + d] / (double)mx;
                ssq += q * q;
            }
        }
        const double l2 = (mx > 0.0f) ? ((double)mx * sqrt(ssq)) : 0.0;
        const double denom =
            (c->method == BM_NEURO_SOURCE_LCMV) ? (l2 * l2) : l2;
        if (!isfinite(denom)) {
            bad = 1;
            continue;
        }
        if (c->norm_out != NULL) c->norm_out[d] = (float)denom;
        if (denom == 0.0) {
            memset(row, 0, (size_t)B * sizeof(float));
        } else if (denom > 1e-18 && denom < 1e18) {
            const float inv = (float)(1.0 / denom);
            const float32x4_t vinv = vdupq_n_f32(inv);
            uint32_t t = 0u;
            for (; t + 4u <= B; t += 4u) {
                const float32x4_t v = vmulq_f32(vld1q_f32(row + t), vinv);
                vst1q_f32(row + t, v);
            }
            for (; t < B; t++) row[t] *= inv;
            for (uint32_t k = 0u; k < B; k++) {
                if (!isfinite(row[k])) bad = 1;
            }
        } else {
            for (uint32_t t = 0u; t < B; t++) {
                row[t] = (float)((double)row[t] / denom);
                if (!isfinite(row[t])) bad = 1;
            }
        }
    }
    if (bad) atomic_record_err(&c->err, BM_ERR_NONFINITE);
}

// Computes source_out[d_lo..d_hi, :] and optional norm_out[d_lo..d_hi).
HIDDEN bm_status bm_neuro_cpu_source_loc_range(
    const bm_neuro_source_loc_desc *desc, const float *lead_field,
    const float *norm_mat, const float *x_mat, uint32_t d_lo, uint32_t d_hi,
    float *source_out, float *norm_out, uint32_t threads)
{
    if (d_lo >= d_hi) return BM_OK;
    const uint32_t M = desc->n_sensors;
    const uint32_t D = desc->n_dipoles;
    const uint32_t B = desc->n_timepoints;
    const uint32_t d_span = d_hi - d_lo;

    // Reuse per-thread TLS scratch for lt_sub, l_sub, and v_sub (zero mmap/page-fault churn).
    const int need_v = (desc->method != BM_NEURO_SOURCE_MNE);
    const int full_l = (d_lo == 0u && d_span == D);
    const size_t md_n = ((size_t)d_span * M + 15u) & ~(size_t)15u;
    const size_t tot_f = md_n + (need_v ? md_n : 0u) + (need_v && !full_l ? md_n : 0u);
    float *tls = (float *)neuro_tls_get(tot_f * sizeof(float));
    if (tls == NULL) return BM_ERR_MEMORY;
    float *lt_sub = tls;
    float *v_sub = need_v ? (lt_sub + md_n) : NULL;
    float *l_sub = (need_v && !full_l) ? (v_sub + md_n) : NULL;

    // Parallel 8x8 tiled transpose L[:, d_lo..d_hi) -> lt_sub[d_span][M].
    (void)transpose_sub_f32_parallel(lead_field, lt_sub, M, d_span, D, d_lo,
                                     threads);
    const float *l_use = lead_field;
    if (l_sub != NULL) {
        for (uint32_t m = 0u; m < M; m++) {
            memcpy(l_sub + (size_t)m * d_span,
                   lead_field + (size_t)m * D + d_lo,
                   (size_t)d_span * sizeof(float));
        }
        l_use = l_sub;
    }

    // 1. J_unnorm = L_sub^T [d_span x M] @ X [M x B] -> source_out[d_lo * B].
    float *j_dst = source_out + (size_t)d_lo * B;
    bm_status st = neuro_sgemm(d_span, B, M, lt_sub, x_mat, j_dst, threads);

    // 2. V_sub = norm_mat [M x M] @ L_sub [M x d_span] (when not MNE).
    if (st == BM_OK && need_v) {
        st = neuro_sgemm(M, d_span, M, norm_mat, l_use, v_sub, threads);
    }
    if (st != BM_OK) return st;

    // 3. Normalize each dipole row by s_d (or s_d^2 for LCMV).
    sloc_scale_ctx ctx = {j_dst,
                          v_sub,
                          norm_out != NULL ? (norm_out + d_lo) : NULL,
                          M,
                          B,
                          d_span,
                          desc->method,
                          0};
    if (threads <= 1u || d_span < 256u) {
        sloc_scale_worker(&ctx, 0u, 1u);
    } else {
        uint32_t chunks = threads * 2u;
        if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
        bm_pool_run(sloc_scale_worker, &ctx, threads, chunks);
    }
    return (bm_status)atomic_load_explicit(&ctx.err, memory_order_relaxed);
}

bm_status bm_cpu_neuro_source_loc_f32(
    const bm_neuro_source_loc_desc *desc, const float *lead_field,
    const float *cov, const float *sensor_data, float *source_out,
    float *norm_out, const bm_neuro_params *params, bm_neuro_info *info)
{
    bm_status st = bm_neuro_params_check(params);
    if (st != BM_OK) return st;
    st = bm_neuro_source_loc_desc_check(desc);
    if (st != BM_OK) return st;

    if (lead_field == NULL || cov == NULL || sensor_data == NULL ||
        source_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t M = desc->n_sensors;
    const uint32_t D = desc->n_dipoles;
    const uint32_t B = desc->n_timepoints;
    const neuro_ptr_range outs[2] = {
        {source_out, (size_t)D * B * 4u},
        {norm_out, norm_out ? (size_t)D * 4u : 0u},
    };
    const neuro_ptr_range ins[3] = {
        {lead_field, (size_t)M * D * 4u},
        {cov, (size_t)M * M * 4u},
        {sensor_data, (size_t)M * B * 4u},
    };
    if (check_ptr_overlaps(outs, 2u, ins, 3u)) return BM_ERR_ARG;

    const uint32_t threads = resolve_threads(
        params, (uint64_t)M * D * (M + B) * 2ull);
    st = bm_neuro_validate_source_loc(desc, lead_field, cov, sensor_data,
                                      threads);
    if (st != BM_OK) return st;

    float *norm_mat = (float *)malloc((size_t)M * M * sizeof(float));
    float *x_mat = (float *)malloc((size_t)M * B * sizeof(float));
    if (norm_mat == NULL || x_mat == NULL) {
        free(norm_mat);
        free(x_mat);
        return BM_ERR_MEMORY;
    }

    st = bm_neuro_source_loc_prep_cpu(desc, lead_field, cov, sensor_data,
                                      norm_mat, x_mat, threads);
    if (st == BM_OK) {
        st = bm_neuro_cpu_source_loc_range(desc, lead_field, norm_mat, x_mat,
                                           0u, D, source_out, norm_out,
                                           threads);
    }
    free(norm_mat);
    free(x_mat);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = D;
        vec_stats_f32(source_out, (size_t)D * B, &info->output_rms,
                      &info->output_peak);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 6: Whole-Brain Coupled Kuramoto & Wilson-Cowan Connectome (CPU NEON)
// ---------------------------------------------------------------------------

HIDDEN bm_status bm_neuro_validate_connectome(
    const bm_neuro_connectome_desc *desc, const float *weights,
    const float *state0_in, const float *state1_in, const float *ext_e_in,
    const float *ext_i_in, uint32_t threads)
{
    const uint32_t B = desc->n_realizations;
    const uint32_t N = desc->n_regions;
    const int is_wc = (desc->model == BM_NEURO_CONN_WILSON_COWAN);
    bm_status err = BM_OK;
    const float *wa[1] = {weights};
    const float *sa[4] = {state0_in, state1_in, is_wc ? ext_e_in : NULL,
                          is_wc ? ext_i_in : NULL};
    err = merge_err(err, scan_arrays_nonfin_parallel(wa, 1u, (size_t)N * N, threads));
    err = merge_err(err, scan_arrays_nonfin_parallel(sa, 4u, (size_t)B * N, threads));
    return err;
}

static inline float wc_sigmoid_f32(float x, float a, float theta)
{
    const float z = a * (x - theta);
    if (z > 40.0f) return 1.0f;
    if (z < -40.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-z));
}

static inline float32x4_t neon_wc_sigmoid4(float32x4_t x, float32x4_t a,
                                           float32x4_t theta)
{
    const float32x4_t z = vmulq_f32(a, vsubq_f32(x, theta));
    const float32x4_t zc =
        vmaxq_f32(vminq_f32(z, vdupq_n_f32(40.0f)), vdupq_n_f32(-40.0f));
    return vdivq_f32(vdupq_n_f32(1.0f),
                     vaddq_f32(vdupq_n_f32(1.0f), neon_expf4(vnegq_f32(zc))));
}

static inline void bw_deriv_f32(float e_drive, float s, float f, float v,
                                float q, float *ds, float *df, float *dv,
                                float *dq)
{
    const float fs = f > 1e-4f ? f : 1e-4f;
    const float vs = v > 1e-4f ? v : 1e-4f;
    const float v_ia = powf(vs, BW_INV_ALPHA);
    const float e_f = 1.0f - powf(1.0f - BW_E0, 1.0f / fs);
    *ds = e_drive - BW_KAPPA * s - BW_GAMMA * (f - 1.0f);
    *df = s;
    *dv = (f - v_ia) / BW_TAU0;
    *dq = (f * (e_f / BW_E0) - (v_ia / vs) * q) / BW_TAU0;
}

typedef struct conn_range_ctx {
    const bm_neuro_connectome_desc *desc;
    const float *weights;
    const float *s0_in, *s1_in, *ext_e, *ext_i;
    float *s0_out, *s1_out, *ord_out, *bold_out, *traj_out;
    uint32_t b_lo, b_hi;
    _Atomic int err;
} conn_range_ctx;

// 4-wide NEON Kuramoto RK4 advancing 4 realizations in lockstep (AoSoA-4).
static void conn_kura_4(const conn_range_ctx *c, uint32_t b0, uint32_t cnt,
                        float *sc)
{
    const uint32_t N = c->desc->n_regions;
    const uint32_t T = c->desc->n_steps;
    const float dt = c->desc->dt;
    const float hh = 0.5f * dt;
    const float h6 = dt / 6.0f;
    const float kn = c->desc->coupling_k / (float)N;
    const float *W = c->weights;

    float *th = sc;
    float *om = th + (size_t)N * 4u;
    float *cs = om + (size_t)N * 4u;
    float *sn = cs + (size_t)N * 4u;
    float *k1 = sn + (size_t)N * 4u;
    float *k2 = k1 + (size_t)N * 4u;
    float *k3 = k2 + (size_t)N * 4u;
    float *tmp = k3 + (size_t)N * 4u;

    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t k = 0u; k < 4u; k++) {
            const uint32_t b = b0 + (k < cnt ? k : 0u);
            th[(size_t)i * 4u + k] = c->s0_in[(size_t)b * N + i];
            om[(size_t)i * 4u + k] = c->s1_in[(size_t)b * N + i];
        }
    }

    const float32x4_t v_kn = vdupq_n_f32(kn);
    const float32x4_t v_hh = vdupq_n_f32(hh);
    const float32x4_t v_dt = vdupq_n_f32(dt);
    const float32x4_t v_h6 = vdupq_n_f32(h6);
    const float32x4_t v_two = vdupq_n_f32(2.0f);
    int bad = 0;

    for (uint32_t t = 0u; t < T; t++) {
        // Stage 1: k1 = f(th), tmp = th + hh * k1
        for (uint32_t i = 0u; i < N; i++) {
            float32x4_t sv, cv;
            neon_sincosf4(vld1q_f32(th + (size_t)i * 4u), &sv, &cv);
            vst1q_f32(sn + (size_t)i * 4u, sv);
            vst1q_f32(cs + (size_t)i * 4u, cv);
        }
        for (uint32_t i = 0u; i < N; i++) {
            const float *wi = W + (size_t)i * N;
            float32x4_t ws = vdupq_n_f32(0.0f), wc = vdupq_n_f32(0.0f);
            for (uint32_t j = 0u; j < N; j++) {
                const float32x4_t wv = vdupq_n_f32(wi[j]);
                ws = vfmaq_f32(ws, wv, vld1q_f32(sn + (size_t)j * 4u));
                wc = vfmaq_f32(wc, wv, vld1q_f32(cs + (size_t)j * 4u));
            }
            const size_t si = (size_t)i * 4u;
            const float32x4_t coup = vfmsq_f32(
                vmulq_f32(vld1q_f32(cs + si), ws), vld1q_f32(sn + si), wc);
            const float32x4_t kv = vfmaq_f32(vld1q_f32(om + si), v_kn, coup);
            vst1q_f32(k1 + si, kv);
            vst1q_f32(tmp + si, vfmaq_f32(vld1q_f32(th + si), v_hh, kv));
        }

        // Stage 2: k2 = f(tmp), tmp = th + hh * k2
        for (uint32_t i = 0u; i < N; i++) {
            float32x4_t sv, cv;
            neon_sincosf4(vld1q_f32(tmp + (size_t)i * 4u), &sv, &cv);
            vst1q_f32(sn + (size_t)i * 4u, sv);
            vst1q_f32(cs + (size_t)i * 4u, cv);
        }
        for (uint32_t i = 0u; i < N; i++) {
            const float *wi = W + (size_t)i * N;
            float32x4_t ws = vdupq_n_f32(0.0f), wc = vdupq_n_f32(0.0f);
            for (uint32_t j = 0u; j < N; j++) {
                const float32x4_t wv = vdupq_n_f32(wi[j]);
                ws = vfmaq_f32(ws, wv, vld1q_f32(sn + (size_t)j * 4u));
                wc = vfmaq_f32(wc, wv, vld1q_f32(cs + (size_t)j * 4u));
            }
            const size_t si = (size_t)i * 4u;
            const float32x4_t coup = vfmsq_f32(
                vmulq_f32(vld1q_f32(cs + si), ws), vld1q_f32(sn + si), wc);
            const float32x4_t kv = vfmaq_f32(vld1q_f32(om + si), v_kn, coup);
            vst1q_f32(k2 + si, kv);
            vst1q_f32(tmp + si, vfmaq_f32(vld1q_f32(th + si), v_hh, kv));
        }

        // Stage 3: k3 = f(tmp), tmp = th + dt * k3
        for (uint32_t i = 0u; i < N; i++) {
            float32x4_t sv, cv;
            neon_sincosf4(vld1q_f32(tmp + (size_t)i * 4u), &sv, &cv);
            vst1q_f32(sn + (size_t)i * 4u, sv);
            vst1q_f32(cs + (size_t)i * 4u, cv);
        }
        for (uint32_t i = 0u; i < N; i++) {
            const float *wi = W + (size_t)i * N;
            float32x4_t ws = vdupq_n_f32(0.0f), wc = vdupq_n_f32(0.0f);
            for (uint32_t j = 0u; j < N; j++) {
                const float32x4_t wv = vdupq_n_f32(wi[j]);
                ws = vfmaq_f32(ws, wv, vld1q_f32(sn + (size_t)j * 4u));
                wc = vfmaq_f32(wc, wv, vld1q_f32(cs + (size_t)j * 4u));
            }
            const size_t si = (size_t)i * 4u;
            const float32x4_t coup = vfmsq_f32(
                vmulq_f32(vld1q_f32(cs + si), ws), vld1q_f32(sn + si), wc);
            const float32x4_t kv = vfmaq_f32(vld1q_f32(om + si), v_kn, coup);
            vst1q_f32(k3 + si, kv);
            vst1q_f32(tmp + si, vfmaq_f32(vld1q_f32(th + si), v_dt, kv));
        }

        // Stage 4: k4 = f(tmp), th += h6 * (k1 + 2*k2 + 2*k3 + k4)
        for (uint32_t i = 0u; i < N; i++) {
            float32x4_t sv, cv;
            neon_sincosf4(vld1q_f32(tmp + (size_t)i * 4u), &sv, &cv);
            vst1q_f32(sn + (size_t)i * 4u, sv);
            vst1q_f32(cs + (size_t)i * 4u, cv);
        }
        float32x4_t sum_c = vdupq_n_f32(0.0f), sum_s = vdupq_n_f32(0.0f);
        for (uint32_t i = 0u; i < N; i++) {
            const float *wi = W + (size_t)i * N;
            float32x4_t ws = vdupq_n_f32(0.0f), wc = vdupq_n_f32(0.0f);
            for (uint32_t j = 0u; j < N; j++) {
                const float32x4_t wv = vdupq_n_f32(wi[j]);
                ws = vfmaq_f32(ws, wv, vld1q_f32(sn + (size_t)j * 4u));
                wc = vfmaq_f32(wc, wv, vld1q_f32(cs + (size_t)j * 4u));
            }
            const size_t si = (size_t)i * 4u;
            const float32x4_t coup = vfmsq_f32(
                vmulq_f32(vld1q_f32(cs + si), ws), vld1q_f32(sn + si), wc);
            const float32x4_t k4v = vfmaq_f32(vld1q_f32(om + si), v_kn, coup);
            const float32x4_t acc = vaddq_f32(
                vaddq_f32(vld1q_f32(k1 + si), k4v),
                vmulq_f32(v_two,
                          vaddq_f32(vld1q_f32(k2 + si), vld1q_f32(k3 + si))));
            const float32x4_t th_new =
                vfmaq_f32(vld1q_f32(th + si), v_h6, acc);
            vst1q_f32(th + si, th_new);
            float32x4_t nsv, ncv;
            neon_sincosf4(th_new, &nsv, &ncv);
            sum_s = vaddq_f32(sum_s, nsv);
            sum_c = vaddq_f32(sum_c, ncv);
        }
        float sc_a[4], ss_a[4];
        vst1q_f32(sc_a, sum_c);
        vst1q_f32(ss_a, sum_s);
        for (uint32_t k = 0u; k < cnt; k++) {
            const float r = hypotf(sc_a[k], ss_a[k]) / (float)N;
            if (!isfinite(r)) {
                bad = 1;
                c->ord_out[(size_t)(b0 + k) * T + t] = NAN;
            } else {
                c->ord_out[(size_t)(b0 + k) * T + t] =
                    fminf(fmaxf(r, 0.0f), 1.0f);
            }
            if (c->traj_out != NULL) {
                float *dst = c->traj_out + (((size_t)(b0 + k) * T + t) * N);
                for (uint32_t i = 0u; i < N; i++) {
                    dst[i] = th[(size_t)i * 4u + k];
                }
            }
        }
    }

    for (uint32_t k = 0u; k < cnt; k++) {
        float *dst = c->s0_out + (size_t)(b0 + k) * N;
        for (uint32_t i = 0u; i < N; i++) {
            const float v = th[(size_t)i * 4u + k];
            if (!isfinite(v)) bad = 1;
            dst[i] = v;
        }
    }
    if (bad) atomic_record_err((_Atomic int *)&c->err, BM_ERR_NONFINITE);
}

static void conn_wc_1(const conn_range_ctx *c, uint32_t b, float *sc)
{
    const bm_neuro_connectome_desc *d = c->desc;
    const uint32_t N = d->n_regions;
    const uint32_t T = d->n_steps;
    const float dt = d->dt, hh = 0.5f * dt, h6 = dt / 6.0f;
    const float gn = d->coupling_k / (float)N;
    const float inv_te = 1.0f / d->tau_e, inv_ti = 1.0f / d->tau_i;
    const float cee = d->c_ee, cei = d->c_ei, cie = d->c_ie, cii = d->c_ii;
    const float sa = d->sig_a, sth = d->sig_theta;
    const int do_bold = (d->flags & BM_NEURO_CONN_BOLD) != 0u;
    const float *W = c->weights;
    const float *pe = c->ext_e ? (c->ext_e + (size_t)b * N) : NULL;
    const float *qi = c->ext_i ? (c->ext_i + (size_t)b * N) : NULL;

    float *E = sc;
    float *I = E + N;
    float *k1e = I + N, *k1i = k1e + N;
    float *k2e = k1i + N, *k2i = k2e + N;
    float *k3e = k2i + N, *k3i = k3e + N;
    float *te = k3i + N, *ti = te + N;
    float *bs = ti + N, *bf = bs + N, *bv = bf + N, *bq = bv + N;

    memcpy(E, c->s0_in + (size_t)b * N, (size_t)N * sizeof(float));
    memcpy(I, c->s1_in + (size_t)b * N, (size_t)N * sizeof(float));
    if (do_bold) {
        for (uint32_t i = 0u; i < N; i++) {
            bs[i] = 0.0f;
            bf[i] = 1.0f;
            bv[i] = 1.0f;
            bq[i] = 1.0f;
        }
    }

    int bad = 0;
    for (uint32_t t = 0u; t < T; t++) {
        // Stage 1
        for (uint32_t i = 0u; i < N; i++) {
            const float *wi = W + (size_t)i * N;
            float we = 0.0f;
            for (uint32_t j = 0u; j < N; j++) we = fmaf(wi[j], E[j], we);
            const float in_e = cee * E[i] - cei * I[i] + gn * we + (pe ? pe[i] : 0.0f);
            const float in_i = cie * E[i] - cii * I[i] + (qi ? qi[i] : 0.0f);
            k1e[i] = (-E[i] + wc_sigmoid_f32(in_e, sa, sth)) * inv_te;
            k1i[i] = (-I[i] + wc_sigmoid_f32(in_i, sa, sth)) * inv_ti;
            te[i] = E[i] + hh * k1e[i];
            ti[i] = I[i] + hh * k1i[i];
        }
        // Stage 2
        for (uint32_t i = 0u; i < N; i++) {
            const float *wi = W + (size_t)i * N;
            float we = 0.0f;
            for (uint32_t j = 0u; j < N; j++) we = fmaf(wi[j], te[j], we);
            const float in_e = cee * te[i] - cei * ti[i] + gn * we + (pe ? pe[i] : 0.0f);
            const float in_i = cie * te[i] - cii * ti[i] + (qi ? qi[i] : 0.0f);
            k2e[i] = (-te[i] + wc_sigmoid_f32(in_e, sa, sth)) * inv_te;
            k2i[i] = (-ti[i] + wc_sigmoid_f32(in_i, sa, sth)) * inv_ti;
        }
        for (uint32_t i = 0u; i < N; i++) {
            te[i] = E[i] + hh * k2e[i];
            ti[i] = I[i] + hh * k2i[i];
        }
        // Stage 3
        for (uint32_t i = 0u; i < N; i++) {
            const float *wi = W + (size_t)i * N;
            float we = 0.0f;
            for (uint32_t j = 0u; j < N; j++) we = fmaf(wi[j], te[j], we);
            const float in_e = cee * te[i] - cei * ti[i] + gn * we + (pe ? pe[i] : 0.0f);
            const float in_i = cie * te[i] - cii * ti[i] + (qi ? qi[i] : 0.0f);
            k3e[i] = (-te[i] + wc_sigmoid_f32(in_e, sa, sth)) * inv_te;
            k3i[i] = (-ti[i] + wc_sigmoid_f32(in_i, sa, sth)) * inv_ti;
        }
        for (uint32_t i = 0u; i < N; i++) {
            te[i] = E[i] + dt * k3e[i];
            ti[i] = I[i] + dt * k3i[i];
        }
        // Stage 4 + BOLD RK4 step driven by E_new
        double mean_e = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            const float *wi = W + (size_t)i * N;
            float we = 0.0f;
            for (uint32_t j = 0u; j < N; j++) we = fmaf(wi[j], te[j], we);
            const float in_e = cee * te[i] - cei * ti[i] + gn * we + (pe ? pe[i] : 0.0f);
            const float in_i = cie * te[i] - cii * ti[i] + (qi ? qi[i] : 0.0f);
            const float k4e = (-te[i] + wc_sigmoid_f32(in_e, sa, sth)) * inv_te;
            const float k4i = (-ti[i] + wc_sigmoid_f32(in_i, sa, sth)) * inv_ti;
            const float e0 = E[i];
            const float e_mid = e0 + hh * k2e[i];
            E[i] = e0 + h6 * (k1e[i] + 2.0f * k2e[i] + 2.0f * k3e[i] + k4e);
            I[i] = I[i] + h6 * (k1i[i] + 2.0f * k2i[i] + 2.0f * k3i[i] + k4i);
            if (!isfinite(E[i]) || !isfinite(I[i])) bad = 1;
            mean_e += (double)E[i];

            if (do_bold) {
                float ds1, df1, dv1, dq1, ds2, df2, dv2, dq2;
                float ds3, df3, dv3, dq3, ds4, df4, dv4, dq4;
                const float s0 = bs[i], f0 = bf[i], v0 = bv[i], q0 = bq[i];
                bw_deriv_f32(e0, s0, f0, v0, q0, &ds1, &df1, &dv1, &dq1);
                bw_deriv_f32(e_mid, s0 + hh * ds1, f0 + hh * df1, v0 + hh * dv1,
                             q0 + hh * dq1, &ds2, &df2, &dv2, &dq2);
                bw_deriv_f32(e_mid, s0 + hh * ds2, f0 + hh * df2, v0 + hh * dv2,
                             q0 + hh * dq2, &ds3, &df3, &dv3, &dq3);
                bw_deriv_f32(E[i], s0 + dt * ds3, f0 + dt * df3, v0 + dt * dv3,
                             q0 + dt * dq3, &ds4, &df4, &dv4, &dq4);
                bs[i] = s0 + h6 * (ds1 + 2.0f * ds2 + 2.0f * ds3 + ds4);
                bf[i] = f0 + h6 * (df1 + 2.0f * df2 + 2.0f * df3 + df4);
                bv[i] = v0 + h6 * (dv1 + 2.0f * dv2 + 2.0f * dv3 + dv4);
                bq[i] = q0 + h6 * (dq1 + 2.0f * dq2 + 2.0f * dq3 + dq4);
                if (!isfinite(bs[i]) || !isfinite(bf[i]) || !isfinite(bv[i]) ||
                    !isfinite(bq[i])) {
                    bad = 1;
                }
            }
        }
        c->ord_out[(size_t)b * T + t] = (float)(mean_e / (double)N);
        if (c->traj_out != NULL) {
            memcpy(c->traj_out + (((size_t)b * T + t) * N), E,
                   (size_t)N * sizeof(float));
        }
    }

    memcpy(c->s0_out + (size_t)b * N, E, (size_t)N * sizeof(float));
    memcpy(c->s1_out + (size_t)b * N, I, (size_t)N * sizeof(float));
    if (do_bold) {
        float *bo = c->bold_out + (size_t)b * N;
        for (uint32_t i = 0u; i < N; i++) {
            const float vs = bv[i] > 1e-4f ? bv[i] : 1e-4f;
            const float bold =
                BW_V0 * (BW_K1 * (1.0f - bq[i]) +
                         BW_K2 * (1.0f - bq[i] / vs) + BW_K3 * (1.0f - bv[i]));
            if (!isfinite(bold)) bad = 1;
            bo[i] = bold;
        }
    }
    if (bad) atomic_record_err((_Atomic int *)&c->err, BM_ERR_NONFINITE);
}

static void conn_range_worker(void *arg, uint32_t idx, uint32_t chunks)
{
    conn_range_ctx *c = (conn_range_ctx *)arg;
    const uint32_t span = c->b_hi - c->b_lo;
    const uint32_t a = c->b_lo + (uint32_t)(((uint64_t)span * idx) / chunks);
    const uint32_t b =
        c->b_lo + (uint32_t)(((uint64_t)span * (idx + 1u)) / chunks);
    if (a >= b) return;
    const uint32_t N = c->desc->n_regions;
    const size_t sc_floats =
        c->desc->model == BM_NEURO_CONN_KURAMOTO ? (size_t)N * 32u : (size_t)N * 14u;
    float *sc = (float *)neuro_tls_get(sc_floats * sizeof(float));
    if (sc == NULL) {
        atomic_record_err(&c->err, BM_ERR_MEMORY);
        return;
    }
    if (c->desc->model == BM_NEURO_CONN_KURAMOTO) {
        uint32_t cur = a;
        while (cur < b) {
            const uint32_t cnt = (b - cur >= 4u) ? 4u : (b - cur);
            conn_kura_4(c, cur, cnt, sc);
            cur += cnt;
        }
    } else {
        for (uint32_t r = a; r < b; r++) conn_wc_1(c, r, sc);
    }
    (void)neon_wc_sigmoid4;
}

HIDDEN bm_status bm_neuro_cpu_connectome_range(
    const bm_neuro_connectome_desc *desc, const float *weights,
    const float *state0_in, const float *state1_in, const float *ext_e_in,
    const float *ext_i_in, uint32_t b_lo, uint32_t b_hi, float *state0_out,
    float *state1_out, float *order_param_out, float *bold_out,
    float *traj_out, uint32_t threads)
{
    if (b_lo >= b_hi) return BM_OK;
    conn_range_ctx ctx = {desc,     weights,         state0_in, state1_in,
                          ext_e_in, ext_i_in,        state0_out, state1_out,
                          order_param_out, bold_out, traj_out,  b_lo,
                          b_hi,     0};
    const uint32_t span = b_hi - b_lo;
    if (threads <= 1u || span < 2u) {
        conn_range_worker(&ctx, 0u, 1u);
    } else {
        uint32_t chunks = threads * 2u;
        if (chunks > span) chunks = span;
        if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
        bm_pool_run(conn_range_worker, &ctx, threads, chunks);
    }
    return (bm_status)atomic_load_explicit(&ctx.err, memory_order_relaxed);
}

bm_status bm_cpu_neuro_connectome_f32(
    const bm_neuro_connectome_desc *desc, const float *weights,
    const float *state0_in, const float *state1_in, const float *ext_e_in,
    const float *ext_i_in, float *state0_out, float *state1_out,
    float *order_param_out, float *bold_out, float *traj_out,
    const bm_neuro_params *params, bm_neuro_info *info)
{
    bm_status st = bm_neuro_params_check(params);
    if (st != BM_OK) return st;
    st = bm_neuro_connectome_desc_check(desc);
    if (st != BM_OK) return st;

    const int is_wc = (desc->model == BM_NEURO_CONN_WILSON_COWAN);
    const int do_bold = is_wc && ((desc->flags & BM_NEURO_CONN_BOLD) != 0u);

    if (weights == NULL || state0_in == NULL || state1_in == NULL ||
        state0_out == NULL || order_param_out == NULL) {
        return BM_ERR_ARG;
    }
    if (is_wc && state1_out == NULL) return BM_ERR_ARG;
    if (do_bold && bold_out == NULL) return BM_ERR_ARG;

    const uint32_t B = desc->n_realizations;
    const uint32_t N = desc->n_regions;
    const uint32_t T = desc->n_steps;
    const size_t bn4 = (size_t)B * N * 4u;
    const size_t bt4 = (size_t)B * T * 4u;
    const size_t tr4 = traj_out ? (size_t)B * T * N * 4u : 0u;
    const neuro_ptr_range outs[5] = {
        {state0_out, bn4},
        {is_wc ? state1_out : NULL, is_wc ? bn4 : 0u},
        {order_param_out, bt4},
        {do_bold ? bold_out : NULL, do_bold ? bn4 : 0u},
        {traj_out, tr4},
    };
    const neuro_ptr_range ins[5] = {
        {weights, (size_t)N * N * 4u},
        {state0_in, bn4},
        {state1_in, bn4},
        {(is_wc && ext_e_in) ? ext_e_in : NULL, (is_wc && ext_e_in) ? bn4 : 0u},
        {(is_wc && ext_i_in) ? ext_i_in : NULL, (is_wc && ext_i_in) ? bn4 : 0u},
    };
    if (check_ptr_overlaps(outs, 5u, ins, 5u)) return BM_ERR_ARG;

    const uint32_t threads =
        resolve_threads(params, (uint64_t)B * N * N * T * 8ull);
    st = bm_neuro_validate_connectome(desc, weights, state0_in, state1_in,
                                      is_wc ? ext_e_in : NULL,
                                      is_wc ? ext_i_in : NULL, threads);
    if (st != BM_OK) return st;

    st = bm_neuro_cpu_connectome_range(desc, weights, state0_in, state1_in,
                                       is_wc ? ext_e_in : NULL,
                                       is_wc ? ext_i_in : NULL, 0u, B,
                                       state0_out, is_wc ? state1_out : NULL,
                                       order_param_out,
                                       do_bold ? bold_out : NULL, traj_out,
                                       threads);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        vec_stats_f32(state0_out, (size_t)B * N, &info->output_rms,
                      &info->output_peak);
        double mo = 0.0, fo = 0.0;
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t t = 0u; t < T; t++) {
                mo += (double)order_param_out[(size_t)b * T + t];
            }
            fo += (double)order_param_out[(size_t)b * T + (T - 1u)];
        }
        info->mean_order_param = mo / ((double)B * (double)T);
        info->final_order_param = fo / (double)B;
    }
    return BM_OK;
}
