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

#include <baremetal/pgm.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON Probabilistic Graphical Models engine.
// Emits zero SVE instructions outside streaming mode and makes zero Apple
// compute framework calls.

#define PGM_HIDDEN __attribute__((visibility("hidden")))
#define PGM_MAX_RAM_BYTES ((uint64_t)6ull << 30)
#define PGM_ST_NONFINITE 1u
#define PGM_ST_RANGE 2u
#define PGM_ST_MEMORY 4u
#define PGM_HALF_LOG_2PI 0.91893853320467274178

// ---------------------------------------------------------------------------
// Performance-Core Detection & Per-Thread TLS Scratch
// ---------------------------------------------------------------------------

static pthread_once_t g_pgm_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_pgm_pcores = 1u;

static void detect_pgm_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_PGM_MAX_THREADS) cores = BM_PGM_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_pgm_pcores = cores;
}

PGM_HIDDEN uint32_t bm_pgm_pcores(void)
{
    pthread_once(&g_pgm_pcores_once, detect_pgm_pcores);
    return g_pgm_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_pgm_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

#define PGM_TLS_SLOTS 16u

typedef struct pgm_tls_slot {
    void *ptr;
    size_t cap;
    int in_use;
} pgm_tls_slot;

typedef struct pgm_tls_pool {
    pgm_tls_slot slots[PGM_TLS_SLOTS];
} pgm_tls_pool;

static pthread_once_t g_pgm_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_pgm_tls_key;

static void pgm_tls_destroy(void *p)
{
    pgm_tls_pool *tp = (pgm_tls_pool *)p;
    if (tp != NULL) {
        for (uint32_t i = 0u; i < PGM_TLS_SLOTS; i++) free(tp->slots[i].ptr);
        free(tp);
    }
}

static void pgm_tls_key_init(void)
{
    pthread_key_create(&g_pgm_tls_key, pgm_tls_destroy);
}

static void *pgm_scratch_alloc(size_t bytes, int *slot_out)
{
    const size_t tls_cap = 64u * 1024u * 1024u;
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= tls_cap) {
        pthread_once(&g_pgm_tls_once, pgm_tls_key_init);
        pgm_tls_pool *tp = (pgm_tls_pool *)pthread_getspecific(g_pgm_tls_key);
        if (tp == NULL) {
            tp = (pgm_tls_pool *)calloc(1u, sizeof(pgm_tls_pool));
            if (tp != NULL) pthread_setspecific(g_pgm_tls_key, tp);
        }
        if (tp != NULL) {
            for (uint32_t i = 0u; i < PGM_TLS_SLOTS; i++) {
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

static void pgm_scratch_free(void *ptr, int slot)
{
    if (ptr == NULL) return;
    if (slot >= 0 && (uint32_t)slot < PGM_TLS_SLOTS) {
        pgm_tls_pool *tp = (pgm_tls_pool *)pthread_getspecific(g_pgm_tls_key);
        if (tp != NULL) {
            tp->slots[slot].in_use = 0;
            return;
        }
    }
    free(ptr);
}

// ---------------------------------------------------------------------------
// Pointer-Overlap, Safe Scaling & Special Functions
// ---------------------------------------------------------------------------

typedef struct pgm_ptr_range {
    const void *ptr;
    size_t len;
} pgm_ptr_range;

static inline int ptr_ranges_overlap(pgm_ptr_range a, pgm_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    uintptr_t a0 = (uintptr_t)a.ptr;
    uintptr_t b0 = (uintptr_t)b.ptr;
    if (a0 < b0) return (b0 - a0) < a.len;
    return (a0 - b0) < b.len;
}

static int check_cpu_overlaps(const pgm_ptr_range *outs, size_t n_outs,
                              const pgm_ptr_range *ins, size_t n_ins)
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
    if ((fl & PGM_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((fl & PGM_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((fl & PGM_ST_RANGE) != 0u) return BM_ERR_RANGE;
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

// Pure normal-mode ARM64 NEON 4-wide expf (< 1 ULP on [-87, 88], zero Apple calls).
// Inputs are guaranteed finite by caller before invoking NEON vmaxq/vminq.
static inline float32x4_t pgm_vexpq_f32(float32x4_t x)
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

// Baremetal exact digamma(x) via recurrence + Bernoulli asymptotic expansion (< 1e-14 rel).
static inline double pgm_digamma_d(double x)
{
    double acc = 0.0;
    while (x < 8.0) {
        acc -= 1.0 / x;
        x += 1.0;
    }
    double r = 1.0 / x;
    double r2 = r * r;
    double asym =
        log(x) - 0.5 * r -
        r2 * ((1.0 / 12.0) -
              r2 * ((1.0 / 120.0) -
                    r2 * ((1.0 / 252.0) -
                          r2 * ((1.0 / 240.0) -
                                r2 * ((1.0 / 132.0) -
                                      r2 * (691.0 / 32760.0))))));
    return acc + asym;
}

// Baremetal exact lgamma(x) for x > 0 via recurrence + Stirling expansion (< 1e-14 rel).
static inline double pgm_lgamma_d(double x)
{
    double prod = 1.0;
    double acc = 0.0;
    while (x < 8.0) {
        prod *= x;
        if (prod > 1e100 || prod < 1e-100) {
            acc -= log(prod);
            prod = 1.0;
        }
        x += 1.0;
    }
    acc -= log(prod);
    double r = 1.0 / x;
    double r2 = r * r;
    double asym =
        (x - 0.5) * log(x) - x + PGM_HALF_LOG_2PI +
        r * ((1.0 / 12.0) -
             r2 * ((1.0 / 360.0) -
                   r2 * ((1.0 / 1260.0) -
                         r2 * ((1.0 / 1680.0) - r2 * (1.0 / 1188.0)))));
    return acc + asym;
}

static inline float pgm_lse_f32_neon(const float *v, uint32_t k)
{
    float mx = v[0];
    uint32_t i = 0u;
    if (k >= 4u) {
        float32x4_t v0 = vld1q_f32(v);
        float32x4_t vmax = v0;
        uint32x4_t ok = vceqq_f32(v0, v0);
        i = 4u;
        for (; i + 4u <= k; i += 4u) {
            float32x4_t vi = vld1q_f32(v + i);
            vmax = vmaxq_f32(vmax, vi);
            ok = vandq_u32(ok, vceqq_f32(vi, vi));
        }
        if (vminvq_u32(ok) == 0u) return NAN;
        mx = vmaxvq_f32(vmax);
    }
    for (; i < k; i++) {
        if (isnan(v[i])) return NAN;
        if (v[i] > mx) mx = v[i];
    }
    if (!isfinite(mx)) return NAN;
    float32x4_t vmx = vdupq_n_f32(mx);
    float32x4_t vsum = vdupq_n_f32(0.0f);
    i = 0u;
    for (; i + 4u <= k; i += 4u) {
        float32x4_t d = vsubq_f32(vld1q_f32(v + i), vmx);
        vsum = vaddq_f32(vsum, pgm_vexpq_f32(d));
    }
    double sum = (double)vaddvq_f32(vsum);
    for (; i < k; i++) {
        double d = (double)v[i] - (double)mx;
        if (d > -88.0) sum += exp(d);
    }
    return (float)((double)mx + log(sum));
}

static inline int check_all_finite_f32(const float *a, size_t n)
{
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i])) return 0;
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Default Constructors & Parameter Validators (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_pgm_tree_params bm_pgm_tree_params_default(uint32_t batch, uint32_t n_nodes,
                                              uint32_t n_states,
                                              bm_pgm_inference kind)
{
    bm_pgm_tree_params p;
    memset(&p, 0, sizeof p);
    p.batch = batch;
    p.n_nodes = n_nodes;
    p.n_states = n_states;
    p.kind = kind;
    return p;
}

bm_pgm_lbp_params bm_pgm_lbp_params_default(uint32_t batch, uint32_t n_nodes,
                                            uint32_t n_edges, uint32_t n_states,
                                            bm_pgm_inference kind)
{
    bm_pgm_lbp_params p;
    memset(&p, 0, sizeof p);
    p.batch = batch;
    p.n_nodes = n_nodes;
    p.n_edges = n_edges;
    p.n_states = n_states;
    p.kind = kind;
    p.max_iters = 50u;
    p.damping = 0.5f;
    p.tol = 1e-5f;
    return p;
}

bm_pgm_trw_params bm_pgm_trw_params_default(uint32_t batch, uint32_t n_nodes,
                                            uint32_t n_edges, uint32_t n_states)
{
    bm_pgm_trw_params p;
    memset(&p, 0, sizeof p);
    p.batch = batch;
    p.n_nodes = n_nodes;
    p.n_edges = n_edges;
    p.n_states = n_states;
    p.max_iters = 50u;
    p.default_rho = 0.5f;
    p.tol = 1e-5f;
    return p;
}

bm_pgm_glasso_params bm_pgm_glasso_params_default(uint32_t batch, uint32_t dim,
                                                  float lambda)
{
    bm_pgm_glasso_params p;
    memset(&p, 0, sizeof p);
    p.batch = batch;
    p.dim = dim;
    p.max_iters = 100u;
    p.lambda = lambda;
    p.tol = 1e-5f;
    return p;
}

bm_pgm_cavi_params bm_pgm_cavi_params_default(uint32_t batch,
                                              uint32_t vocab_size, uint32_t nnz,
                                              uint32_t n_topics)
{
    bm_pgm_cavi_params p;
    memset(&p, 0, sizeof p);
    p.batch = batch;
    p.vocab_size = vocab_size;
    p.nnz = nnz;
    p.n_topics = n_topics;
    p.max_iters = 20u;
    p.tol = 1e-5f;
    return p;
}

bm_pgm_chow_liu_params bm_pgm_chow_liu_params_default(uint32_t batch,
                                                      uint32_t n_samples,
                                                      uint32_t n_vars,
                                                      uint32_t n_states)
{
    bm_pgm_chow_liu_params p;
    memset(&p, 0, sizeof p);
    p.batch = batch;
    p.n_samples = n_samples;
    p.n_vars = n_vars;
    p.n_states = n_states;
    p.smoothing = 0.0f;
    return p;
}

bm_status bm_pgm_tree_params_check(const bm_pgm_tree_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u || p->threads > BM_PGM_MAX_THREADS) return BM_ERR_ARG;
    if (p->kind != BM_PGM_SUM_PRODUCT && p->kind != BM_PGM_MAX_PRODUCT &&
        p->kind != BM_PGM_BOTH) {
        return BM_ERR_ARG;
    }
    if (p->batch == 0u || p->n_nodes < 2u || p->n_states < 2u ||
        p->n_states > BM_PGM_MAX_TREE_K) {
        return BM_ERR_RANGE;
    }
    uint64_t pw = (uint64_t)p->batch * p->n_nodes * p->n_states * p->n_states;
    if (pw > PGM_MAX_RAM_BYTES / sizeof(float)) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_pgm_lbp_params_check(const bm_pgm_lbp_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->damping) || !isfinite(p->tol)) return BM_ERR_NONFINITE;
    if (p->flags != 0u || p->threads > BM_PGM_MAX_THREADS) return BM_ERR_ARG;
    if (p->kind != BM_PGM_SUM_PRODUCT && p->kind != BM_PGM_MAX_PRODUCT) {
        return BM_ERR_ARG;
    }
    if (p->batch == 0u || p->n_nodes < 2u || p->n_states < 2u ||
        p->n_states > BM_PGM_MAX_LBP_K || p->max_iters > 500u) {
        return BM_ERR_RANGE;
    }
    if (p->damping < 0.0f || p->damping >= 1.0f) return BM_ERR_RANGE;
    if (p->tol != 0.0f && (p->tol <= 0.0f || p->tol >= 1.0f)) {
        return BM_ERR_RANGE;
    }
    if ((uint64_t)p->n_edges >
        ((uint64_t)p->n_nodes * (p->n_nodes - 1u)) / 2ull) {
        return BM_ERR_RANGE;
    }
    uint64_t pw = (uint64_t)p->batch * (p->n_edges > 0u ? p->n_edges : 1u) *
                  p->n_states * p->n_states;
    if (pw > PGM_MAX_RAM_BYTES / sizeof(float)) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_pgm_trw_params_check(const bm_pgm_trw_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->default_rho) || !isfinite(p->tol)) return BM_ERR_NONFINITE;
    if (p->flags != 0u || p->threads > BM_PGM_MAX_THREADS) return BM_ERR_ARG;
    if (p->batch == 0u || p->n_nodes < 2u || p->n_states < 2u ||
        p->n_states > BM_PGM_MAX_TRW_K || p->max_iters > 500u) {
        return BM_ERR_RANGE;
    }
    if (p->default_rho != 0.0f &&
        (p->default_rho <= 0.0f || p->default_rho > 1.0f)) {
        return BM_ERR_RANGE;
    }
    if (p->tol != 0.0f && (p->tol <= 0.0f || p->tol >= 1.0f)) {
        return BM_ERR_RANGE;
    }
    if ((uint64_t)p->n_edges >
        ((uint64_t)p->n_nodes * (p->n_nodes - 1u)) / 2ull) {
        return BM_ERR_RANGE;
    }
    uint64_t pw = (uint64_t)p->batch * (p->n_edges > 0u ? p->n_edges : 1u) *
                  p->n_states * p->n_states;
    if (pw > PGM_MAX_RAM_BYTES / sizeof(float)) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_pgm_glasso_params_check(const bm_pgm_glasso_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->lambda) || !isfinite(p->tol)) return BM_ERR_NONFINITE;
    if (p->flags != 0u || p->threads > BM_PGM_MAX_THREADS) return BM_ERR_ARG;
    if (p->batch == 0u || p->dim < 2u || p->dim > BM_PGM_MAX_GLASSO_P ||
        p->max_iters > 1000u) {
        return BM_ERR_RANGE;
    }
    if (p->lambda <= 0.0f) return BM_ERR_RANGE;
    if (p->tol != 0.0f && (p->tol <= 0.0f || p->tol >= 1.0f)) {
        return BM_ERR_RANGE;
    }
    uint64_t elems = (uint64_t)p->batch * p->dim * p->dim;
    if (elems > PGM_MAX_RAM_BYTES / sizeof(float)) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_pgm_cavi_params_check(const bm_pgm_cavi_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->tol)) return BM_ERR_NONFINITE;
    if (p->flags != 0u || p->threads > BM_PGM_MAX_THREADS) return BM_ERR_ARG;
    if (p->batch == 0u || p->vocab_size == 0u || p->n_topics == 0u ||
        p->n_topics > BM_PGM_MAX_CAVI_K || p->max_iters > 200u) {
        return BM_ERR_RANGE;
    }
    if (p->tol != 0.0f && (p->tol <= 0.0f || p->tol >= 1.0f)) {
        return BM_ERR_RANGE;
    }
    uint64_t kv = (uint64_t)p->n_topics * p->vocab_size;
    uint64_t bk = (uint64_t)p->batch * p->n_topics;
    uint64_t nk = (uint64_t)p->nnz * p->n_topics;
    if (kv > PGM_MAX_RAM_BYTES / sizeof(float) ||
        bk > PGM_MAX_RAM_BYTES / sizeof(float) ||
        nk > PGM_MAX_RAM_BYTES / sizeof(float)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_pgm_chow_liu_params_check(const bm_pgm_chow_liu_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->smoothing)) return BM_ERR_NONFINITE;
    if (p->flags != 0u || p->threads > BM_PGM_MAX_THREADS) return BM_ERR_ARG;
    if (p->batch == 0u || p->n_samples == 0u || p->n_vars < 2u ||
        p->n_vars > BM_PGM_MAX_CL_N || p->n_states < 2u ||
        p->n_states > BM_PGM_MAX_CL_K) {
        return BM_ERR_RANGE;
    }
    if (p->smoothing < 0.0f) return BM_ERR_RANGE;
    uint64_t data_n = (uint64_t)p->batch * p->n_samples * p->n_vars;
    uint64_t mi_n = (uint64_t)p->batch * p->n_vars * p->n_vars;
    if (data_n > PGM_MAX_RAM_BYTES / sizeof(uint32_t) ||
        mi_n > PGM_MAX_RAM_BYTES / sizeof(float)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Sparse-CSR Undirected Graph Builder & Validator
// ---------------------------------------------------------------------------

bm_status bm_pgm_csr_from_edges(uint32_t n_nodes, uint32_t n_edges,
                                const uint32_t *edge_u, const uint32_t *edge_v,
                                uint32_t *row_ptr_out, uint32_t *col_idx_out,
                                uint32_t *rev_idx_out, uint32_t *edge_id_out)
{
    if (n_nodes < 2u) return BM_ERR_RANGE;
    if (row_ptr_out == NULL) return BM_ERR_ARG;
    if (n_edges > 0u &&
        (edge_u == NULL || edge_v == NULL || col_idx_out == NULL ||
         rev_idx_out == NULL || edge_id_out == NULL)) {
        return BM_ERR_ARG;
    }
    if ((uint64_t)n_edges > ((uint64_t)n_nodes * (n_nodes - 1u)) / 2ull ||
        (uint64_t)n_edges > (uint64_t)UINT32_MAX / 2ull) {
        return BM_ERR_RANGE;
    }

    uint32_t *deg = (uint32_t *)calloc(n_nodes, sizeof(uint32_t));
    uint32_t *cur = (uint32_t *)calloc(n_nodes, sizeof(uint32_t));
    if (deg == NULL || cur == NULL) {
        free(deg);
        free(cur);
        return BM_ERR_MEMORY;
    }

    for (uint32_t e = 0u; e < n_edges; e++) {
        uint32_t u = edge_u[e], v = edge_v[e];
        if (u >= n_nodes || v >= n_nodes || u == v) {
            free(deg);
            free(cur);
            return BM_ERR_RANGE;
        }
        deg[u]++;
        deg[v]++;
    }

    row_ptr_out[0] = 0u;
    for (uint32_t i = 0u; i < n_nodes; i++) {
        row_ptr_out[i + 1u] = row_ptr_out[i] + deg[i];
        cur[i] = row_ptr_out[i];
    }

    for (uint32_t e = 0u; e < n_edges; e++) {
        uint32_t u = edge_u[e], v = edge_v[e];
        uint32_t hu = cur[u]++;
        uint32_t hv = cur[v]++;
        col_idx_out[hu] = v;
        col_idx_out[hv] = u;
        rev_idx_out[hu] = hv;
        rev_idx_out[hv] = hu;
        edge_id_out[hu] = e;
        edge_id_out[hv] = e;
    }

    // Reject duplicate undirected edges via per-vertex marker array O(N + E)
    uint32_t *seen = (uint32_t *)malloc(n_nodes * sizeof(uint32_t));
    if (seen == NULL) {
        free(deg);
        free(cur);
        return BM_ERR_MEMORY;
    }
    memset(seen, 0xFF, n_nodes * sizeof(uint32_t));
    bm_status st = BM_OK;
    for (uint32_t u = 0u; u < n_nodes; u++) {
        for (uint32_t h = row_ptr_out[u]; h < row_ptr_out[u + 1u]; h++) {
            uint32_t v = col_idx_out[h];
            if (seen[v] == u) {
                st = BM_ERR_RANGE;
                break;
            }
            seen[v] = u;
        }
        if (st != BM_OK) break;
    }

    free(seen);
    free(deg);
    free(cur);
    return st;
}

static bm_status validate_csr_graph(uint32_t N, uint32_t E,
                                    const uint32_t *row_ptr,
                                    const uint32_t *col_idx,
                                    const uint32_t *rev_idx,
                                    const uint32_t *edge_id,
                                    uint32_t *edge_u_out, uint32_t *edge_v_out)
{
    if (row_ptr[0] != 0u || row_ptr[N] != 2u * E) return BM_ERR_RANGE;
    for (uint32_t i = 0u; i < N; i++) {
        if (row_ptr[i] > row_ptr[i + 1u]) return BM_ERR_RANGE;
    }
    if (E == 0u) return BM_OK;

    uint32_t *edge_cnt = (uint32_t *)calloc(E, sizeof(uint32_t));
    uint32_t *seen = (uint32_t *)malloc(N * sizeof(uint32_t));
    if (edge_cnt == NULL || seen == NULL) {
        free(edge_cnt);
        free(seen);
        return BM_ERR_MEMORY;
    }
    memset(seen, 0xFF, N * sizeof(uint32_t));

    bm_status st = BM_OK;
    for (uint32_t u = 0u; u < N; u++) {
        uint32_t h0 = row_ptr[u], h1 = row_ptr[u + 1u];
        for (uint32_t h = h0; h < h1; h++) {
            uint32_t v = col_idx[h];
            uint32_t rh = rev_idx[h];
            uint32_t e = edge_id[h];
            if (v >= N || v == u || rh >= 2u * E || rh == h || e >= E) {
                st = BM_ERR_RANGE;
                break;
            }
            if (rev_idx[rh] != h || col_idx[rh] != u || edge_id[rh] != e) {
                st = BM_ERR_RANGE;
                break;
            }
            if (rh < row_ptr[v] || rh >= row_ptr[v + 1u]) {
                st = BM_ERR_RANGE;
                break;
            }
            if (seen[v] == u) {
                st = BM_ERR_RANGE;
                break;
            }
            seen[v] = u;
            edge_cnt[e]++;
            if (u < v && edge_u_out != NULL && edge_v_out != NULL) {
                edge_u_out[e] = u;
                edge_v_out[e] = v;
            }
        }
        if (st != BM_OK) break;
    }
    if (st == BM_OK) {
        for (uint32_t e = 0u; e < E; e++) {
            if (edge_cnt[e] != 2u) {
                st = BM_ERR_RANGE;
                break;
            }
        }
    }

    free(edge_cnt);
    free(seen);
    return st;
}

// ===========================================================================
// PILLAR 1: Batched Exact Tree-Structured Pairwise MRF Inference
// ===========================================================================

typedef struct tree_topo {
    uint32_t N;
    uint32_t root;
    uint32_t n_levels;
    uint32_t *order;      // BFS order (root at index 0)
    uint32_t *level_off;  // n_levels + 1
    uint32_t *child_ptr;  // N + 1
    uint32_t *child_ids;  // N - 1
} tree_topo;

static void tree_topo_free(tree_topo *t)
{
    free(t->order);
    free(t->level_off);
    free(t->child_ptr);
    free(t->child_ids);
    memset(t, 0, sizeof *t);
}

static bm_status tree_topo_build(uint32_t N, const uint32_t *parent,
                                 tree_topo *t)
{
    memset(t, 0, sizeof *t);
    t->N = N;
    uint32_t root = BM_PGM_NO_PARENT;
    uint32_t *ch_cnt = (uint32_t *)calloc(N, sizeof(uint32_t));
    if (ch_cnt == NULL) return BM_ERR_MEMORY;

    for (uint32_t i = 0u; i < N; i++) {
        uint32_t p = parent[i];
        if (p == BM_PGM_NO_PARENT) {
            if (root != BM_PGM_NO_PARENT) {
                free(ch_cnt);
                return BM_ERR_RANGE;
            }
            root = i;
        } else if (p >= N || p == i) {
            free(ch_cnt);
            return BM_ERR_RANGE;
        } else {
            ch_cnt[p]++;
        }
    }
    if (root == BM_PGM_NO_PARENT) {
        free(ch_cnt);
        return BM_ERR_RANGE;
    }

    t->root = root;
    t->order = (uint32_t *)malloc(N * sizeof(uint32_t));
    t->level_off = (uint32_t *)malloc((N + 1u) * sizeof(uint32_t));
    t->child_ptr = (uint32_t *)malloc((N + 1u) * sizeof(uint32_t));
    t->child_ids = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint32_t *cur = (uint32_t *)malloc(N * sizeof(uint32_t));
    if (t->order == NULL || t->level_off == NULL || t->child_ptr == NULL ||
        t->child_ids == NULL || cur == NULL) {
        free(ch_cnt);
        free(cur);
        tree_topo_free(t);
        return BM_ERR_MEMORY;
    }

    t->child_ptr[0] = 0u;
    for (uint32_t i = 0u; i < N; i++) {
        t->child_ptr[i + 1u] = t->child_ptr[i] + ch_cnt[i];
        cur[i] = t->child_ptr[i];
    }
    for (uint32_t i = 0u; i < N; i++) {
        uint32_t p = parent[i];
        if (p != BM_PGM_NO_PARENT) {
            t->child_ids[cur[p]++] = i;
        }
    }

    uint32_t head = 0u, tail = 0u;
    t->order[tail++] = root;
    t->level_off[0] = 0u;
    uint32_t lv = 0u;
    while (head < tail) {
        uint32_t end = tail;
        while (head < end) {
            uint32_t u = t->order[head++];
            for (uint32_t k = t->child_ptr[u]; k < t->child_ptr[u + 1u]; k++) {
                if (tail >= N) {
                    free(ch_cnt);
                    free(cur);
                    tree_topo_free(t);
                    return BM_ERR_RANGE;
                }
                t->order[tail++] = t->child_ids[k];
            }
        }
        t->level_off[++lv] = end;
    }
    free(ch_cnt);
    free(cur);

    if (tail != N) {
        tree_topo_free(t);
        return BM_ERR_RANGE;
    }
    t->n_levels = lv;
    return BM_OK;
}

typedef struct tree_cpu_ctx {
    const tree_topo *topo;
    const uint32_t *parent;
    const float *unary;
    const float *pairwise;
    float *node_marg;
    float *edge_marg;
    float *log_z;
    uint32_t *map_states;
    float *map_energy;
    uint32_t b0, b1;
    uint32_t N, K;
    bm_pgm_inference kind;
    int need_metrics;
    uint32_t n_threads;
    _Atomic uint32_t flags;
    double *part_tot;
    double *part_aux;
    double *part_sc;
    double *part_ss;
    double *part_pk;
} tree_cpu_ctx;

static void tree_cpu_part(void *arg, uint32_t tid)
{
    tree_cpu_ctx *c = (tree_cpu_ctx *)arg;
    const uint32_t total = c->b1 - c->b0;
    const uint32_t i0 = c->b0 + (uint32_t)(((uint64_t)total * tid) / c->n_threads);
    const uint32_t i1 =
        c->b0 + (uint32_t)(((uint64_t)total * (tid + 1u)) / c->n_threads);
    if (i0 >= i1) return;

    const uint32_t N = c->N;
    const uint32_t K = c->K;
    const uint32_t KK = K * K;
    const uint32_t root = c->topo->root;
    const int do_sum =
        (c->kind == BM_PGM_SUM_PRODUCT || c->kind == BM_PGM_BOTH);
    const int do_max =
        (c->kind == BM_PGM_MAX_PRODUCT || c->kind == BM_PGM_BOTH);

    size_t ws_f = (size_t)N * K * (do_sum ? 3u : 0u) +
                  (size_t)N * K * (do_max ? 2u : 0u) + (size_t)K * 2u;
    size_t ws_bytes = ws_f * sizeof(float) +
                      (do_max ? (size_t)N * K * sizeof(uint32_t) : 0u);
    int wslot = -1;
    uint8_t *ws = (uint8_t *)pgm_scratch_alloc(ws_bytes, &wslot);
    if (ws == NULL) {
        atomic_fetch_or_explicit(&c->flags, PGM_ST_MEMORY,
                                 memory_order_relaxed);
        return;
    }

    float *fp = (float *)ws;
    float *h_sum = NULL, *m_up = NULL, *log_b = NULL;
    float *h_max = NULL, *m_max = NULL;
    if (do_sum) {
        h_sum = fp;
        fp += (size_t)N * K;
        m_up = fp;
        fp += (size_t)N * K;
        log_b = fp;
        fp += (size_t)N * K;
    }
    if (do_max) {
        h_max = fp;
        fp += (size_t)N * K;
        m_max = fp;
        fp += (size_t)N * K;
    }
    float *tmp0 = fp;
    fp += K;
    float *tmp1 = fp;
    fp += K;
    uint32_t *backptr = do_max ? (uint32_t *)fp : NULL;

    double ptot = 0.0, paux = 0.0, psc = 0.0, pss = 0.0, ppk = 0.0;

    for (uint32_t b = i0; b < i1; b++) {
        const float *u_b = c->unary + (size_t)b * N * K;
        const float *pw_b = c->pairwise + (size_t)b * N * KK;

        // Validate unary & non-root pairwise finite
        if (!check_all_finite_f32(u_b, (size_t)N * K)) {
            atomic_fetch_or_explicit(&c->flags, PGM_ST_NONFINITE,
                                     memory_order_relaxed);
            break;
        }
        int bad = 0;
        for (uint32_t i = 0u; i < N; i++) {
            if (i == root) continue;
            if (!check_all_finite_f32(pw_b + (size_t)i * KK, KK)) {
                bad = 1;
                break;
            }
        }
        if (bad) {
            atomic_fetch_or_explicit(&c->flags, PGM_ST_NONFINITE,
                                     memory_order_relaxed);
            break;
        }

        // Upward pass (reverse BFS order: leaves -> root)
        for (uint32_t idx = N; idx > 0u; idx--) {
            uint32_t u = c->topo->order[idx - 1u];
            const float *th_u = u_b + (size_t)u * K;
            uint32_t ch0 = c->topo->child_ptr[u];
            uint32_t ch1 = c->topo->child_ptr[u + 1u];

            if (do_sum) {
                float *hu = h_sum + (size_t)u * K;
                memcpy(hu, th_u, K * sizeof(float));
                for (uint32_t ci = ch0; ci < ch1; ci++) {
                    uint32_t ch = c->topo->child_ids[ci];
                    const float *mc = m_up + (size_t)ch * K;
                    uint32_t k = 0u;
                    for (; k + 4u <= K; k += 4u) {
                        vst1q_f32(hu + k,
                                  vaddq_f32(vld1q_f32(hu + k), vld1q_f32(mc + k)));
                    }
                    for (; k < K; k++) hu[k] += mc[k];
                }
            }
            if (do_max) {
                float *hm = h_max + (size_t)u * K;
                memcpy(hm, th_u, K * sizeof(float));
                for (uint32_t ci = ch0; ci < ch1; ci++) {
                    uint32_t ch = c->topo->child_ids[ci];
                    const float *mc = m_max + (size_t)ch * K;
                    uint32_t k = 0u;
                    for (; k + 4u <= K; k += 4u) {
                        vst1q_f32(hm + k,
                                  vaddq_f32(vld1q_f32(hm + k), vld1q_f32(mc + k)));
                    }
                    for (; k < K; k++) hm[k] += mc[k];
                }
            }

            if (u != root) {
                const float *psi = pw_b + (size_t)u * KK;
                const float *hu = do_sum ? (h_sum + (size_t)u * K) : NULL;
                const float *hm = do_max ? (h_max + (size_t)u * K) : NULL;
                float *mu = do_sum ? (m_up + (size_t)u * K) : NULL;
                float *mm = do_max ? (m_max + (size_t)u * K) : NULL;
                uint32_t *bp = do_max ? (backptr + (size_t)u * K) : NULL;

                // Fused single pass over psi[a, c] for both sum-product and max-product
                for (uint32_t a = 0u; a < K; a++) {
                    const float *row = psi + (size_t)a * K;
                    if (do_sum) {
                        uint32_t k = 0u;
                        float mx = -FLT_MAX;
                        if (K >= 4u) {
                            float32x4_t vmax =
                                vaddq_f32(vld1q_f32(row), vld1q_f32(hu));
                            vst1q_f32(tmp0, vmax);
                            k = 4u;
                            for (; k + 4u <= K; k += 4u) {
                                float32x4_t v = vaddq_f32(vld1q_f32(row + k),
                                                          vld1q_f32(hu + k));
                                vst1q_f32(tmp0 + k, v);
                                vmax = vmaxq_f32(vmax, v);
                            }
                            mx = vmaxvq_f32(vmax);
                        }
                        for (; k < K; k++) {
                            float v = row[k] + hu[k];
                            tmp0[k] = v;
                            if (v > mx) mx = v;
                        }
                        if (!isfinite(mx)) {
                            atomic_fetch_or_explicit(&c->flags, PGM_ST_NONFINITE,
                                                     memory_order_relaxed);
                            mu[a] = NAN;
                            continue;
                        }
                        float32x4_t vmx = vdupq_n_f32(mx);
                        float32x4_t vsum = vdupq_n_f32(0.0f);
                        k = 0u;
                        for (; k + 4u <= K; k += 4u) {
                            vsum = vaddq_f32(
                                vsum, pgm_vexpq_f32(vsubq_f32(vld1q_f32(tmp0 + k),
                                                              vmx)));
                        }
                        double sum = (double)vaddvq_f32(vsum);
                        for (; k < K; k++) {
                            double d = (double)tmp0[k] - (double)mx;
                            if (d > -88.0) sum += exp(d);
                        }
                        mu[a] = (float)((double)mx + log(sum));
                        if (!isfinite(mu[a])) {
                            atomic_fetch_or_explicit(&c->flags, PGM_ST_NONFINITE,
                                                     memory_order_relaxed);
                        }
                    }
                    if (do_max) {
                        float best = row[0] + hm[0];
                        uint32_t arg = 0u;
                        for (uint32_t k = 1u; k < K; k++) {
                            float v = row[k] + hm[k];
                            if (v > best) {
                                best = v;
                                arg = k;
                            }
                        }
                        if (!isfinite(best)) {
                            atomic_fetch_or_explicit(&c->flags, PGM_ST_NONFINITE,
                                                     memory_order_relaxed);
                        }
                        mm[a] = best;
                        bp[a] = arg;
                    }
                }
            }
        }

        // Downward sum-product pass (root -> leaves)
        if (do_sum) {
            const float *hr = h_sum + (size_t)root * K;
            float lz = pgm_lse_f32_neon(hr, K);
            if (!isfinite(lz)) {
                atomic_fetch_or_explicit(&c->flags, PGM_ST_NONFINITE,
                                         memory_order_relaxed);
                break;
            }
            if (c->log_z != NULL) c->log_z[b] = lz;
            ptot += (double)lz;

            float *lbr = log_b + (size_t)root * K;
            float *nm_b = c->node_marg + (size_t)b * N * K;
            float *nmr = nm_b + (size_t)root * K;
            for (uint32_t a = 0u; a < K; a++) {
                float lb = hr[a] - lz;
                lbr[a] = lb;
                float pr = expf(lb);
                nmr[a] = pr;
                if (c->need_metrics) {
                    ssq_add_d(&psc, &pss, (double)pr);
                    if ((double)pr > ppk) ppk = (double)pr;
                }
            }

            if (c->edge_marg != NULL) {
                memset(c->edge_marg + ((size_t)b * N + root) * KK, 0,
                       KK * sizeof(float));
            }

            for (uint32_t idx = 1u; idx < N; idx++) {
                uint32_t u = c->topo->order[idx];
                uint32_t p = c->parent[u];
                const float *lbp = log_b + (size_t)p * K;
                const float *mup = m_up + (size_t)u * K;
                const float *hu = h_sum + (size_t)u * K;
                const float *psi = pw_b + (size_t)u * KK;

                for (uint32_t a = 0u; a < K; a++) tmp0[a] = lbp[a] - mup[a];

                // Compute downward message m_{p->u}(c) = lse_a(tmp0[a] + psi[a, c])
                for (uint32_t k = 0u; k < K; k++) tmp1[k] = -FLT_MAX;
                for (uint32_t a = 0u; a < K; a++) {
                    const float *row = psi + (size_t)a * K;
                    float qa = tmp0[a];
                    float32x4_t vqa = vdupq_n_f32(qa);
                    uint32_t k = 0u;
                    for (; k + 4u <= K; k += 4u) {
                        float32x4_t v = vaddq_f32(vqa, vld1q_f32(row + k));
                        vst1q_f32(tmp1 + k, vmaxq_f32(vld1q_f32(tmp1 + k), v));
                    }
                    for (; k < K; k++) {
                        float v = qa + row[k];
                        if (v > tmp1[k]) tmp1[k] = v;
                    }
                }
                // Accumulate exp(qa + psi[a, k] - tmp1[k])
                float *lbu = log_b + (size_t)u * K;
                memset(lbu, 0, K * sizeof(float));
                for (uint32_t a = 0u; a < K; a++) {
                    const float *row = psi + (size_t)a * K;
                    float qa = tmp0[a];
                    float32x4_t vqa = vdupq_n_f32(qa);
                    uint32_t k = 0u;
                    for (; k + 4u <= K; k += 4u) {
                        float32x4_t d = vsubq_f32(
                            vaddq_f32(vqa, vld1q_f32(row + k)),
                            vld1q_f32(tmp1 + k));
                        vst1q_f32(lbu + k,
                                  vaddq_f32(vld1q_f32(lbu + k),
                                            pgm_vexpq_f32(d)));
                    }
                    for (; k < K; k++) {
                        double d = (double)qa + (double)row[k] - (double)tmp1[k];
                        if (d > -88.0) lbu[k] += (float)exp(d);
                    }
                }
                for (uint32_t k = 0u; k < K; k++) {
                    if (!isfinite(tmp1[k])) {
                        lbu[k] = NAN;
                    } else {
                        float md = tmp1[k] + logf(lbu[k]);
                        lbu[k] = hu[k] + md;
                    }
                }
                float lnorm = pgm_lse_f32_neon(lbu, K);
                if (!isfinite(lnorm)) {
                    atomic_fetch_or_explicit(&c->flags, PGM_ST_NONFINITE,
                                             memory_order_relaxed);
                    break;
                }
                float *nmu = nm_b + (size_t)u * K;
                for (uint32_t k = 0u; k < K; k++) {
                    lbu[k] -= lnorm;
                    float pr = expf(lbu[k]);
                    nmu[k] = pr;
                    if (c->need_metrics) {
                        ssq_add_d(&psc, &pss, (double)pr);
                        if ((double)pr > ppk) ppk = (double)pr;
                    }
                }

                if (c->edge_marg != NULL) {
                    float *em = c->edge_marg + ((size_t)b * N + u) * KK;
                    float emx = -FLT_MAX;
                    for (uint32_t a = 0u; a < K; a++) {
                        const float *row = psi + (size_t)a * K;
                        float qa = tmp0[a];
                        for (uint32_t k = 0u; k < K; k++) {
                            float v = qa + row[k] + hu[k];
                            em[(size_t)a * K + k] = v;
                            if (v > emx) emx = v;
                        }
                    }
                    double esum = 0.0;
                    for (uint32_t j = 0u; j < KK; j++) {
                        double d = (double)em[j] - (double)emx;
                        float ev = d > -88.0 ? (float)exp(d) : 0.0f;
                        em[j] = ev;
                        esum += (double)ev;
                    }
                    if (esum > 0.0) {
                        for (uint32_t j = 0u; j < KK; j++) {
                            em[j] = (float)((double)em[j] / esum);
                        }
                    }
                }
            }
        }

        // Downward max-product backtracking (root -> leaves)
        if (do_max) {
            const float *hmr = h_max + (size_t)root * K;
            float best = hmr[0];
            uint32_t rstate = 0u;
            for (uint32_t a = 1u; a < K; a++) {
                if (hmr[a] > best) {
                    best = hmr[a];
                    rstate = a;
                }
            }
            uint32_t *ms = c->map_states + (size_t)b * N;
            ms[root] = rstate;
            for (uint32_t idx = 1u; idx < N; idx++) {
                uint32_t u = c->topo->order[idx];
                uint32_t p = c->parent[u];
                ms[u] = backptr[(size_t)u * K + ms[p]];
            }
            // Exact MAP energy evaluated directly on original potentials in double
            double me = (double)u_b[(size_t)root * K + ms[root]];
            for (uint32_t idx = 1u; idx < N; idx++) {
                uint32_t u = c->topo->order[idx];
                uint32_t p = c->parent[u];
                me += (double)u_b[(size_t)u * K + ms[u]];
                me += (double)pw_b[(size_t)u * KK + (size_t)ms[p] * K + ms[u]];
            }
            if (!isfinite((float)me)) {
                atomic_fetch_or_explicit(&c->flags, PGM_ST_NONFINITE,
                                         memory_order_relaxed);
                break;
            }
            if (c->map_energy != NULL) c->map_energy[b] = (float)me;
            paux += me;
            if (!do_sum) {
                ssq_add_d(&psc, &pss, me);
                if (fabs(me) > ppk) ppk = fabs(me);
            }
        }
    }

    c->part_tot[tid] = ptot;
    c->part_aux[tid] = paux;
    c->part_sc[tid] = psc;
    c->part_ss[tid] = pss;
    c->part_pk[tid] = ppk;
    pgm_scratch_free(ws, wslot);
}

PGM_HIDDEN bm_status bm_pgm_cpu_tree_exact_range(
    const uint32_t *parent, const float *unary, const float *pairwise,
    float *node_marg_out, float *edge_marg_out, float *log_z_out,
    uint32_t *map_states_out, float *map_energy_out,
    const bm_pgm_tree_params *params, uint32_t b0, uint32_t b1,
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
    tree_topo topo;
    bm_status st = tree_topo_build(params->n_nodes, parent, &topo);
    if (st != BM_OK) return st;

    uint32_t nt = resolve_threads(params->threads, b1 - b0, 1u);
    double ptot[BM_SME_MAX_THREADS] = {0};
    double paux[BM_SME_MAX_THREADS] = {0};
    double psc[BM_SME_MAX_THREADS] = {0};
    double pss[BM_SME_MAX_THREADS] = {0};
    double ppk[BM_SME_MAX_THREADS] = {0};

    tree_cpu_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.topo = &topo;
    ctx.parent = parent;
    ctx.unary = unary;
    ctx.pairwise = pairwise;
    ctx.node_marg = node_marg_out;
    ctx.edge_marg = edge_marg_out;
    ctx.log_z = log_z_out;
    ctx.map_states = map_states_out;
    ctx.map_energy = map_energy_out;
    ctx.b0 = b0;
    ctx.b1 = b1;
    ctx.N = params->n_nodes;
    ctx.K = params->n_states;
    ctx.kind = params->kind;
    ctx.need_metrics = (tot_out != NULL || sc_out != NULL);
    ctx.n_threads = nt;
    atomic_init(&ctx.flags, 0u);
    ctx.part_tot = ptot;
    ctx.part_aux = paux;
    ctx.part_sc = psc;
    ctx.part_ss = pss;
    ctx.part_pk = ppk;

    if (nt <= 1u) {
        tree_cpu_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(tree_cpu_part, &ctx, nt);
    }
    tree_topo_free(&topo);

    bm_status res =
        flags_to_status(atomic_load_explicit(&ctx.flags, memory_order_relaxed));
    if (res != BM_OK) return res;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t t = 0u; t < nt; t++) {
        tot += ptot[t];
        aux += paux[t];
        ssq_merge_d(&sc, &ss, psc[t], pss[t]);
        if (ppk[t] > pk) pk = ppk[t];
    }
    if (tot_out) *tot_out = tot;
    if (aux_out) *aux_out = aux;
    if (sc_out) *sc_out = sc;
    if (ss_out) *ss_out = ss;
    if (pk_out) *pk_out = pk;
    return BM_OK;
}

bm_status bm_cpu_pgm_tree_exact_f32(const uint32_t *parent, const float *unary,
                                    const float *pairwise, float *node_marg_out,
                                    float *edge_marg_out, float *log_z_out,
                                    uint32_t *map_states_out,
                                    float *map_energy_out,
                                    const bm_pgm_tree_params *params,
                                    bm_pgm_info *info)
{
    bm_status st = bm_pgm_tree_params_check(params);
    if (st != BM_OK) return st;
    const int do_sum =
        (params->kind == BM_PGM_SUM_PRODUCT || params->kind == BM_PGM_BOTH);
    const int do_max =
        (params->kind == BM_PGM_MAX_PRODUCT || params->kind == BM_PGM_BOTH);
    if (parent == NULL || unary == NULL || pairwise == NULL) return BM_ERR_ARG;
    if (do_sum && (node_marg_out == NULL || log_z_out == NULL)) {
        return BM_ERR_ARG;
    }
    if (do_max && (map_states_out == NULL || map_energy_out == NULL)) {
        return BM_ERR_ARG;
    }

    const size_t B = params->batch, N = params->n_nodes, K = params->n_states;
    pgm_ptr_range ins[3] = {
        {parent, N * sizeof(uint32_t)},
        {unary, B * N * K * sizeof(float)},
        {pairwise, B * N * K * K * sizeof(float)},
    };
    pgm_ptr_range outs[5] = {
        {do_sum ? node_marg_out : NULL, B * N * K * sizeof(float)},
        {do_sum ? edge_marg_out : NULL, B * N * K * K * sizeof(float)},
        {do_sum ? log_z_out : NULL, B * sizeof(float)},
        {do_max ? map_states_out : NULL, B * N * sizeof(uint32_t)},
        {do_max ? map_energy_out : NULL, B * sizeof(float)},
    };
    if (check_cpu_overlaps(outs, 5u, ins, 3u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_pgm_cpu_tree_exact_range(
        parent, unary, pairwise, do_sum ? node_marg_out : NULL,
        do_sum ? edge_marg_out : NULL, do_sum ? log_z_out : NULL,
        do_max ? map_states_out : NULL, do_max ? map_energy_out : NULL, params,
        0u, params->batch, info != NULL ? &tot : NULL,
        info != NULL ? &aux : NULL, info != NULL ? &sc : NULL,
        info != NULL ? &ss : NULL, info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->iterations = 2u;
        info->counts[0] = params->batch;
        info->counts[1] = params->n_nodes;
        info->counts[2] = params->n_states;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms =
            ssq_rms_d(sc, ss, do_sum ? B * N * K : B);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 2: Damped Log-Domain Loopy Belief Propagation + Bethe Free Energy
// ===========================================================================

typedef struct lbp_cpu_ctx {
    const uint32_t *row_ptr;
    const uint32_t *col_idx;
    const uint32_t *rev_idx;
    const uint32_t *edge_id;
    const uint32_t *edge_u;
    const uint32_t *edge_v;
    const uint32_t *edge_h_fwd; // directed half-edge u -> v (u < v)
    const float *unary;
    const float *pairwise;
    float *node_belief;
    float *edge_belief;
    uint32_t *map_states;
    float *bethe_fe;
    uint32_t *iters_out;
    uint32_t b0, b1;
    uint32_t N, E, K, max_iters;
    bm_pgm_inference kind;
    float damping, tol;
    uint32_t n_threads;
    _Atomic uint32_t flags;
    uint32_t *part_max_it;
    uint32_t *part_conv;
    double *part_tot;
    double *part_aux;
    double *part_sc;
    double *part_ss;
    double *part_pk;
} lbp_cpu_ctx;

static void lbp_cpu_part(void *arg, uint32_t tid)
{
    lbp_cpu_ctx *c = (lbp_cpu_ctx *)arg;
    const uint32_t total = c->b1 - c->b0;
    const uint32_t i0 = c->b0 + (uint32_t)(((uint64_t)total * tid) / c->n_threads);
    const uint32_t i1 =
        c->b0 + (uint32_t)(((uint64_t)total * (tid + 1u)) / c->n_threads);
    if (i0 >= i1) return;

    const uint32_t N = c->N, E = c->E, K = c->K, KK = K * K;
    const uint32_t M2 = 2u * E;
    const int is_max = (c->kind == BM_PGM_MAX_PRODUCT);
    const float damp = c->damping;
    const float one_m_d = 1.0f - damp;
    const float tol = c->tol;
    const float init_m = is_max ? 0.0f : -logf((float)K);

    size_t ws_f = (size_t)M2 * K * 2u + (size_t)N * K + (size_t)K * 3u;
    int wslot = -1;
    float *ws = (float *)pgm_scratch_alloc(ws_f * sizeof(float), &wslot);
    if (ws == NULL) {
        atomic_fetch_or_explicit(&c->flags, PGM_ST_MEMORY,
                                 memory_order_relaxed);
        return;
    }

    float *msg_cur = ws;
    float *msg_nxt = msg_cur + (size_t)M2 * K;
    float *sum_in = msg_nxt + (size_t)M2 * K;
    float *q_buf = sum_in + (size_t)N * K;
    float *m_new = q_buf + K;
    float *eb_tmp = m_new + K;

    uint32_t p_max_it = 0u, p_conv = 0u;
    double ptot = 0.0, paux = 0.0, psc = 0.0, pss = 0.0, ppk = 0.0;

    for (uint32_t b = i0; b < i1; b++) {
        const float *u_b = c->unary + (size_t)b * N * K;
        const float *pw_b = c->pairwise + (size_t)b * E * KK;

        if (!check_all_finite_f32(u_b, (size_t)N * K) ||
            (E > 0u && !check_all_finite_f32(pw_b, (size_t)E * KK))) {
            atomic_fetch_or_explicit(&c->flags, PGM_ST_NONFINITE,
                                     memory_order_relaxed);
            break;
        }

        for (size_t j = 0u; j < (size_t)M2 * K; j++) msg_cur[j] = init_m;

        uint32_t it_done = 0u;
        int converged = (E == 0u);
        for (uint32_t it = 0u; it < c->max_iters && E > 0u; it++) {
            float max_delta = 0.0f;

            for (uint32_t u = 0u; u < N; u++) {
                uint32_t h0 = c->row_ptr[u], h1 = c->row_ptr[u + 1u];
                if (h0 == h1) continue;

                const float *th_u = u_b + (size_t)u * K;
                float *su = sum_in + (size_t)u * K;
                memcpy(su, th_u, K * sizeof(float));
                for (uint32_t h = h0; h < h1; h++) {
                    const float *mi = msg_cur + (size_t)c->rev_idx[h] * K;
                    uint32_t k = 0u;
                    for (; k + 4u <= K; k += 4u) {
                        vst1q_f32(su + k,
                                  vaddq_f32(vld1q_f32(su + k), vld1q_f32(mi + k)));
                    }
                    for (; k < K; k++) su[k] += mi[k];
                }

                for (uint32_t h = h0; h < h1; h++) {
                    uint32_t v = c->col_idx[h];
                    uint32_t rh = c->rev_idx[h];
                    uint32_t e = c->edge_id[h];
                    const float *m_in = msg_cur + (size_t)rh * K;
                    for (uint32_t a = 0u; a < K; a++) q_buf[a] = su[a] - m_in[a];

                    const float *psi = pw_b + (size_t)e * KK;
                    if (!is_max) {
                        // Sum-product: m_new[d] = lse_a(q_buf[a] + psi(a, d))
                        if (u < v) {
                            for (uint32_t d = 0u; d < K; d++) eb_tmp[d] = -FLT_MAX;
                            for (uint32_t a = 0u; a < K; a++) {
                                const float *row = psi + (size_t)a * K;
                                float qa = q_buf[a];
                                float32x4_t vqa = vdupq_n_f32(qa);
                                uint32_t d = 0u;
                                for (; d + 4u <= K; d += 4u) {
                                    float32x4_t val =
                                        vaddq_f32(vqa, vld1q_f32(row + d));
                                    vst1q_f32(eb_tmp + d,
                                              vmaxq_f32(vld1q_f32(eb_tmp + d),
                                                        val));
                                }
                                for (; d < K; d++) {
                                    float val = qa + row[d];
                                    if (val > eb_tmp[d]) eb_tmp[d] = val;
                                }
                            }
                            memset(m_new, 0, K * sizeof(float));
                            for (uint32_t a = 0u; a < K; a++) {
                                const float *row = psi + (size_t)a * K;
                                float qa = q_buf[a];
                                float32x4_t vqa = vdupq_n_f32(qa);
                                uint32_t d = 0u;
                                for (; d + 4u <= K; d += 4u) {
                                    float32x4_t dif = vsubq_f32(
                                        vaddq_f32(vqa, vld1q_f32(row + d)),
                                        vld1q_f32(eb_tmp + d));
                                    vst1q_f32(m_new + d,
                                              vaddq_f32(vld1q_f32(m_new + d),
                                                        pgm_vexpq_f32(dif)));
                                }
                                for (; d < K; d++) {
                                    double dif = (double)qa + (double)row[d] -
                                                 (double)eb_tmp[d];
                                    if (dif > -88.0) m_new[d] += (float)exp(dif);
                                }
                            }
                            for (uint32_t d = 0u; d < K; d++) {
                                m_new[d] = eb_tmp[d] + logf(m_new[d]);
                            }
                        } else {
                            // u > v: psi is indexed [x_v = d, x_u = a] -> row d!
                            for (uint32_t d = 0u; d < K; d++) {
                                const float *row = psi + (size_t)d * K;
                                float mx = -FLT_MAX;
                                uint32_t a = 0u;
                                if (K >= 4u) {
                                    float32x4_t vm = vaddq_f32(
                                        vld1q_f32(q_buf), vld1q_f32(row));
                                    vst1q_f32(eb_tmp, vm);
                                    a = 4u;
                                    for (; a + 4u <= K; a += 4u) {
                                        float32x4_t val =
                                            vaddq_f32(vld1q_f32(q_buf + a),
                                                      vld1q_f32(row + a));
                                        vst1q_f32(eb_tmp + a, val);
                                        vm = vmaxq_f32(vm, val);
                                    }
                                    mx = vmaxvq_f32(vm);
                                }
                                for (; a < K; a++) {
                                    float val = q_buf[a] + row[a];
                                    eb_tmp[a] = val;
                                    if (val > mx) mx = val;
                                }
                                float32x4_t vmx = vdupq_n_f32(mx);
                                float32x4_t vsum = vdupq_n_f32(0.0f);
                                a = 0u;
                                for (; a + 4u <= K; a += 4u) {
                                    vsum = vaddq_f32(
                                        vsum,
                                        pgm_vexpq_f32(vsubq_f32(
                                            vld1q_f32(eb_tmp + a), vmx)));
                                }
                                double s = (double)vaddvq_f32(vsum);
                                for (; a < K; a++) {
                                    double dif =
                                        (double)eb_tmp[a] - (double)mx;
                                    if (dif > -88.0) s += exp(dif);
                                }
                                m_new[d] = (float)((double)mx + log(s));
                            }
                        }
                        float norm = pgm_lse_f32_neon(m_new, K);
                        float *mdst = msg_nxt + (size_t)h * K;
                        const float *mold = msg_cur + (size_t)h * K;
                        for (uint32_t d = 0u; d < K; d++) {
                            float nm = m_new[d] - norm;
                            mdst[d] = one_m_d * nm + damp * mold[d];
                        }
                        float norm2 = pgm_lse_f32_neon(mdst, K);
                        for (uint32_t d = 0u; d < K; d++) {
                            mdst[d] -= norm2;
                            float df = fabsf(mdst[d] - mold[d]);
                            if (df > max_delta) max_delta = df;
                        }
                    } else {
                        // Max-product: m_new[d] = max_a(q_buf[a] + psi(a, d))
                        if (u < v) {
                            for (uint32_t d = 0u; d < K; d++) m_new[d] = -FLT_MAX;
                            for (uint32_t a = 0u; a < K; a++) {
                                const float *row = psi + (size_t)a * K;
                                float qa = q_buf[a];
                                float32x4_t vqa = vdupq_n_f32(qa);
                                uint32_t d = 0u;
                                for (; d + 4u <= K; d += 4u) {
                                    float32x4_t val =
                                        vaddq_f32(vqa, vld1q_f32(row + d));
                                    vst1q_f32(m_new + d,
                                              vmaxq_f32(vld1q_f32(m_new + d),
                                                        val));
                                }
                                for (; d < K; d++) {
                                    float val = qa + row[d];
                                    if (val > m_new[d]) m_new[d] = val;
                                }
                            }
                        } else {
                            for (uint32_t d = 0u; d < K; d++) {
                                const float *row = psi + (size_t)d * K;
                                float mx = -FLT_MAX;
                                uint32_t a = 0u;
                                if (K >= 4u) {
                                    float32x4_t vm = vaddq_f32(
                                        vld1q_f32(q_buf), vld1q_f32(row));
                                    a = 4u;
                                    for (; a + 4u <= K; a += 4u) {
                                        vm = vmaxq_f32(
                                            vm,
                                            vaddq_f32(vld1q_f32(q_buf + a),
                                                      vld1q_f32(row + a)));
                                    }
                                    mx = vmaxvq_f32(vm);
                                }
                                for (; a < K; a++) {
                                    float val = q_buf[a] + row[a];
                                    if (val > mx) mx = val;
                                }
                                m_new[d] = mx;
                            }
                        }
                        float mx = m_new[0];
                        for (uint32_t d = 1u; d < K; d++) {
                            if (m_new[d] > mx) mx = m_new[d];
                        }
                        float *mdst = msg_nxt + (size_t)h * K;
                        const float *mold = msg_cur + (size_t)h * K;
                        float mx2 = -FLT_MAX;
                        for (uint32_t d = 0u; d < K; d++) {
                            float nm = m_new[d] - mx;
                            float dm = one_m_d * nm + damp * mold[d];
                            mdst[d] = dm;
                            if (dm > mx2) mx2 = dm;
                        }
                        for (uint32_t d = 0u; d < K; d++) {
                            mdst[d] -= mx2;
                            float df = fabsf(mdst[d] - mold[d]);
                            if (df > max_delta) max_delta = df;
                        }
                    }
                }
            }

            float *sw = msg_cur;
            msg_cur = msg_nxt;
            msg_nxt = sw;
            it_done = it + 1u;
            if (max_delta < tol) {
                converged = 1;
                break;
            }
        }
        if (it_done > p_max_it) p_max_it = it_done;
        if (converged) p_conv++;
        if (c->iters_out != NULL) c->iters_out[b] = it_done;

        // Compute final node sums, node beliefs, MAP states, and Bethe node terms
        double u_bethe = 0.0, h_bethe = 0.0;
        float *nb_b = c->node_belief + (size_t)b * N * K;
        uint32_t *ms_b =
            c->map_states != NULL ? (c->map_states + (size_t)b * N) : NULL;

        for (uint32_t u = 0u; u < N; u++) {
            const float *th_u = u_b + (size_t)u * K;
            float *su = sum_in + (size_t)u * K;
            memcpy(su, th_u, K * sizeof(float));
            uint32_t h0 = c->row_ptr[u], h1 = c->row_ptr[u + 1u];
            uint32_t deg = h1 - h0;
            for (uint32_t h = h0; h < h1; h++) {
                const float *mi = msg_cur + (size_t)c->rev_idx[h] * K;
                for (uint32_t k = 0u; k < K; k++) su[k] += mi[k];
            }

            float *nbu = nb_b + (size_t)u * K;
            float lnorm = pgm_lse_f32_neon(su, K);
            uint32_t best_k = 0u;
            float best_v = su[0];
            double h_node = 0.0;
            for (uint32_t k = 0u; k < K; k++) {
                if (su[k] > best_v) {
                    best_v = su[k];
                    best_k = k;
                }
                double lb = (double)su[k] - (double)lnorm;
                double pr = exp(lb);
                nbu[k] = (float)pr;
                ssq_add_d(&psc, &pss, pr);
                if (pr > ppk) ppk = pr;
                u_bethe -= pr * (double)th_u[k];
                if (pr > 0.0) h_node -= pr * lb;
            }
            h_bethe -= ((double)deg - 1.0) * h_node;
            if (ms_b != NULL) ms_b[u] = best_k;
        }

        // Pairwise edge beliefs & Bethe edge terms
        if (c->edge_belief != NULL || c->bethe_fe != NULL) {
            float *eb_b = c->edge_belief != NULL
                              ? (c->edge_belief + (size_t)b * E * KK)
                              : NULL;
            for (uint32_t e = 0u; e < E; e++) {
                uint32_t u = c->edge_u[e], v = c->edge_v[e];
                uint32_t hf = c->edge_h_fwd[e];
                uint32_t hr = c->rev_idx[hf];
                const float *su = sum_in + (size_t)u * K;
                const float *sv = sum_in + (size_t)v * K;
                const float *m_vu = msg_cur + (size_t)hr * K;
                const float *m_uv = msg_cur + (size_t)hf * K;
                const float *psi = pw_b + (size_t)e * KK;

                for (uint32_t a = 0u; a < K; a++) q_buf[a] = su[a] - m_vu[a];
                for (uint32_t d = 0u; d < K; d++) m_new[d] = sv[d] - m_uv[d];

                float mx = -FLT_MAX;
                for (uint32_t a = 0u; a < K; a++) {
                    for (uint32_t d = 0u; d < K; d++) {
                        float val =
                            q_buf[a] + m_new[d] + psi[(size_t)a * K + d];
                        if (val > mx) mx = val;
                    }
                }
                double esum = 0.0;
                for (uint32_t a = 0u; a < K; a++) {
                    for (uint32_t d = 0u; d < K; d++) {
                        double dif = (double)(q_buf[a] + m_new[d] +
                                              psi[(size_t)a * K + d]) -
                                     (double)mx;
                        if (dif > -88.0) esum += exp(dif);
                    }
                }
                double lZ_e = (double)mx + log(esum);
                double h_edge = 0.0;
                for (uint32_t a = 0u; a < K; a++) {
                    for (uint32_t d = 0u; d < K; d++) {
                        double lb = (double)(q_buf[a] + m_new[d] +
                                             psi[(size_t)a * K + d]) -
                                    lZ_e;
                        double pr = lb > -88.0 ? exp(lb) : 0.0;
                        if (eb_b != NULL) {
                            eb_b[(size_t)e * KK + (size_t)a * K + d] = (float)pr;
                        }
                        u_bethe -= pr * (double)psi[(size_t)a * K + d];
                        if (pr > 0.0) h_edge -= pr * lb;
                    }
                }
                h_bethe += h_edge;
            }
        }

        double f_bethe = u_bethe - h_bethe;
        if (!isfinite((float)f_bethe)) {
            atomic_fetch_or_explicit(&c->flags, PGM_ST_NONFINITE,
                                     memory_order_relaxed);
            break;
        }
        if (c->bethe_fe != NULL) c->bethe_fe[b] = (float)f_bethe;
        ptot += f_bethe;
        paux += (double)it_done;
    }

    c->part_max_it[tid] = p_max_it;
    c->part_conv[tid] = p_conv;
    c->part_tot[tid] = ptot;
    c->part_aux[tid] = paux;
    c->part_sc[tid] = psc;
    c->part_ss[tid] = pss;
    c->part_pk[tid] = ppk;
    pgm_scratch_free(ws, wslot);
}

PGM_HIDDEN bm_status bm_pgm_cpu_lbp_range(
    const uint32_t *row_ptr, const uint32_t *col_idx, const uint32_t *rev_idx,
    const uint32_t *edge_id, const float *unary, const float *pairwise,
    float *node_belief_out, float *edge_belief_out, uint32_t *map_states_out,
    float *bethe_fe_out, uint32_t *iters_out, const bm_pgm_lbp_params *params,
    uint32_t b0, uint32_t b1, uint32_t *max_it_out, uint32_t *conv_out,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    if (b0 >= b1) {
        if (max_it_out) *max_it_out = 0u;
        if (conv_out) *conv_out = 0u;
        if (tot_out) *tot_out = 0.0;
        if (aux_out) *aux_out = 0.0;
        if (sc_out) *sc_out = 0.0;
        if (ss_out) *ss_out = 0.0;
        if (pk_out) *pk_out = 0.0;
        return BM_OK;
    }
    const uint32_t N = params->n_nodes, E = params->n_edges;
    uint32_t *edge_u = E > 0u ? (uint32_t *)malloc(E * sizeof(uint32_t)) : NULL;
    uint32_t *edge_v = E > 0u ? (uint32_t *)malloc(E * sizeof(uint32_t)) : NULL;
    uint32_t *edge_h_fwd =
        E > 0u ? (uint32_t *)malloc(E * sizeof(uint32_t)) : NULL;
    if (E > 0u && (edge_u == NULL || edge_v == NULL || edge_h_fwd == NULL)) {
        free(edge_u);
        free(edge_v);
        free(edge_h_fwd);
        return BM_ERR_MEMORY;
    }
    bm_status st =
        validate_csr_graph(N, E, row_ptr, col_idx, rev_idx, edge_id, edge_u,
                           edge_v);
    if (st != BM_OK) {
        free(edge_u);
        free(edge_v);
        free(edge_h_fwd);
        return st;
    }
    for (uint32_t u = 0u; u < N; u++) {
        for (uint32_t h = row_ptr[u]; h < row_ptr[u + 1u]; h++) {
            uint32_t v = col_idx[h];
            if (u < v) edge_h_fwd[edge_id[h]] = h;
        }
    }

    uint32_t nt = resolve_threads(params->threads, b1 - b0, 1u);
    uint32_t p_mit[BM_SME_MAX_THREADS] = {0};
    uint32_t p_conv[BM_SME_MAX_THREADS] = {0};
    double ptot[BM_SME_MAX_THREADS] = {0};
    double paux[BM_SME_MAX_THREADS] = {0};
    double psc[BM_SME_MAX_THREADS] = {0};
    double pss[BM_SME_MAX_THREADS] = {0};
    double ppk[BM_SME_MAX_THREADS] = {0};

    lbp_cpu_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.row_ptr = row_ptr;
    ctx.col_idx = col_idx;
    ctx.rev_idx = rev_idx;
    ctx.edge_id = edge_id;
    ctx.edge_u = edge_u;
    ctx.edge_v = edge_v;
    ctx.edge_h_fwd = edge_h_fwd;
    ctx.unary = unary;
    ctx.pairwise = pairwise;
    ctx.node_belief = node_belief_out;
    ctx.edge_belief = edge_belief_out;
    ctx.map_states = map_states_out;
    ctx.bethe_fe = bethe_fe_out;
    ctx.iters_out = iters_out;
    ctx.b0 = b0;
    ctx.b1 = b1;
    ctx.N = N;
    ctx.E = E;
    ctx.K = params->n_states;
    ctx.max_iters = params->max_iters == 0u ? 50u : params->max_iters;
    ctx.kind = params->kind;
    ctx.damping = params->damping;
    ctx.tol = params->tol == 0.0f ? 1e-5f : params->tol;
    ctx.n_threads = nt;
    atomic_init(&ctx.flags, 0u);
    ctx.part_max_it = p_mit;
    ctx.part_conv = p_conv;
    ctx.part_tot = ptot;
    ctx.part_aux = paux;
    ctx.part_sc = psc;
    ctx.part_ss = pss;
    ctx.part_pk = ppk;

    if (nt <= 1u) {
        lbp_cpu_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(lbp_cpu_part, &ctx, nt);
    }
    free(edge_u);
    free(edge_v);
    free(edge_h_fwd);

    bm_status res =
        flags_to_status(atomic_load_explicit(&ctx.flags, memory_order_relaxed));
    if (res != BM_OK) return res;

    uint32_t mit = 0u, cv = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t t = 0u; t < nt; t++) {
        if (p_mit[t] > mit) mit = p_mit[t];
        cv += p_conv[t];
        tot += ptot[t];
        aux += paux[t];
        ssq_merge_d(&sc, &ss, psc[t], pss[t]);
        if (ppk[t] > pk) pk = ppk[t];
    }
    if (max_it_out) *max_it_out = mit;
    if (conv_out) *conv_out = cv;
    if (tot_out) *tot_out = tot;
    if (aux_out) *aux_out = aux;
    if (sc_out) *sc_out = sc;
    if (ss_out) *ss_out = ss;
    if (pk_out) *pk_out = pk;
    return BM_OK;
}

bm_status bm_cpu_pgm_lbp_f32(const uint32_t *row_ptr, const uint32_t *col_idx,
                             const uint32_t *rev_idx, const uint32_t *edge_id,
                             const float *unary, const float *pairwise,
                             float *node_belief_out, float *edge_belief_out,
                             uint32_t *map_states_out, float *bethe_fe_out,
                             uint32_t *iters_out,
                             const bm_pgm_lbp_params *params,
                             bm_pgm_info *info)
{
    bm_status st = bm_pgm_lbp_params_check(params);
    if (st != BM_OK) return st;
    if (row_ptr == NULL || unary == NULL || node_belief_out == NULL) {
        return BM_ERR_ARG;
    }
    if (params->n_edges > 0u &&
        (col_idx == NULL || rev_idx == NULL || edge_id == NULL ||
         pairwise == NULL)) {
        return BM_ERR_ARG;
    }

    const size_t B = params->batch, N = params->n_nodes, E = params->n_edges,
                 K = params->n_states;
    pgm_ptr_range ins[6] = {
        {row_ptr, (N + 1u) * sizeof(uint32_t)},
        {col_idx, 2u * E * sizeof(uint32_t)},
        {rev_idx, 2u * E * sizeof(uint32_t)},
        {edge_id, 2u * E * sizeof(uint32_t)},
        {unary, B * N * K * sizeof(float)},
        {pairwise, B * E * K * K * sizeof(float)},
    };
    pgm_ptr_range outs[5] = {
        {node_belief_out, B * N * K * sizeof(float)},
        {edge_belief_out, B * E * K * K * sizeof(float)},
        {map_states_out, B * N * sizeof(uint32_t)},
        {bethe_fe_out, B * sizeof(float)},
        {iters_out, B * sizeof(uint32_t)},
    };
    if (check_cpu_overlaps(outs, 5u, ins, 6u)) return BM_ERR_ARG;

    uint32_t mit = 0u, cv = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_pgm_cpu_lbp_range(
        row_ptr, col_idx, rev_idx, edge_id, unary, pairwise, node_belief_out,
        edge_belief_out, map_states_out, bethe_fe_out, iters_out, params, 0u,
        params->batch, &mit, &cv, &tot, &aux, &sc, &ss, &pk);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->iterations = mit;
        info->counts[0] = params->batch;
        info->counts[1] = cv;
        info->counts[2] = params->n_nodes;
        info->counts[3] = params->n_edges;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms_d(sc, ss, B * N * K);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 3: Parallel Edge-Colored TRW-S / MPLP Dual-Decomposition MAP Solver
// ===========================================================================

typedef struct graph_coloring {
    uint32_t n_ec;
    uint32_t n_vc;
    uint32_t *ec_ptr;    // n_ec + 1
    uint32_t *ec_edges;  // E
    uint32_t *vc_ptr;    // n_vc + 1
    uint32_t *vc_nodes;  // N
    uint32_t *edge_u;    // E (u < v)
    uint32_t *edge_v;    // E
} graph_coloring;

static void graph_coloring_free(graph_coloring *gc)
{
    free(gc->ec_ptr);
    free(gc->ec_edges);
    free(gc->vc_ptr);
    free(gc->vc_nodes);
    free(gc->edge_u);
    free(gc->edge_v);
    memset(gc, 0, sizeof *gc);
}

static bm_status graph_coloring_build(uint32_t N, uint32_t E,
                                      const uint32_t *row_ptr,
                                      const uint32_t *col_idx,
                                      const uint32_t *rev_idx,
                                      const uint32_t *edge_id,
                                      graph_coloring *gc)
{
    memset(gc, 0, sizeof *gc);
    if (E > 0u) {
        gc->edge_u = (uint32_t *)malloc(E * sizeof(uint32_t));
        gc->edge_v = (uint32_t *)malloc(E * sizeof(uint32_t));
        if (gc->edge_u == NULL || gc->edge_v == NULL) {
            graph_coloring_free(gc);
            return BM_ERR_MEMORY;
        }
    }
    bm_status st = validate_csr_graph(N, E, row_ptr, col_idx, rev_idx, edge_id,
                                      gc->edge_u, gc->edge_v);
    if (st != BM_OK) {
        graph_coloring_free(gc);
        return st;
    }

    // Determine max degree to size greedy coloring mark buffers
    uint32_t max_deg = 0u;
    for (uint32_t i = 0u; i < N; i++) {
        uint32_t d = row_ptr[i + 1u] - row_ptr[i];
        if (d > max_deg) max_deg = d;
    }

    // 1. Greedy vertex coloring (uses <= max_deg + 1 colors)
    uint32_t vc_cap = max_deg + 2u;
    uint32_t *vcol = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint32_t *mark = (uint32_t *)malloc(vc_cap * sizeof(uint32_t));
    if (vcol == NULL || mark == NULL) {
        free(vcol);
        free(mark);
        graph_coloring_free(gc);
        return BM_ERR_MEMORY;
    }
    memset(vcol, 0xFF, N * sizeof(uint32_t));
    memset(mark, 0xFF, vc_cap * sizeof(uint32_t));
    uint32_t n_vc = 0u;
    for (uint32_t u = 0u; u < N; u++) {
        for (uint32_t h = row_ptr[u]; h < row_ptr[u + 1u]; h++) {
            uint32_t nb = col_idx[h];
            uint32_t c = vcol[nb];
            if (c < vc_cap) mark[c] = u;
        }
        uint32_t c = 0u;
        while (c < vc_cap && mark[c] == u) c++;
        vcol[u] = c;
        if (c + 1u > n_vc) n_vc = c + 1u;
    }
    free(mark);

    gc->n_vc = n_vc;
    gc->vc_ptr = (uint32_t *)calloc(n_vc + 1u, sizeof(uint32_t));
    gc->vc_nodes = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint32_t *vcur = (uint32_t *)malloc(n_vc * sizeof(uint32_t));
    if (gc->vc_ptr == NULL || gc->vc_nodes == NULL || vcur == NULL) {
        free(vcol);
        free(vcur);
        graph_coloring_free(gc);
        return BM_ERR_MEMORY;
    }
    for (uint32_t u = 0u; u < N; u++) gc->vc_ptr[vcol[u] + 1u]++;
    for (uint32_t c = 0u; c < n_vc; c++) {
        gc->vc_ptr[c + 1u] += gc->vc_ptr[c];
        vcur[c] = gc->vc_ptr[c];
    }
    for (uint32_t u = 0u; u < N; u++) gc->vc_nodes[vcur[vcol[u]]++] = u;
    free(vcol);
    free(vcur);

    // 2. Greedy edge coloring (uses <= 2 * max_deg colors)
    if (E == 0u) {
        gc->n_ec = 0u;
        return BM_OK;
    }
    uint32_t ec_cap = 2u * max_deg + 2u;
    uint32_t *ecol = (uint32_t *)malloc(E * sizeof(uint32_t));
    uint32_t *emark = (uint32_t *)malloc(ec_cap * sizeof(uint32_t));
    if (ecol == NULL || emark == NULL) {
        free(ecol);
        free(emark);
        graph_coloring_free(gc);
        return BM_ERR_MEMORY;
    }
    memset(ecol, 0xFF, E * sizeof(uint32_t));
    memset(emark, 0xFF, ec_cap * sizeof(uint32_t));
    uint32_t n_ec = 0u;
    for (uint32_t e = 0u; e < E; e++) {
        uint32_t u = gc->edge_u[e], v = gc->edge_v[e];
        for (uint32_t h = row_ptr[u]; h < row_ptr[u + 1u]; h++) {
            uint32_t c = ecol[edge_id[h]];
            if (c < ec_cap) emark[c] = e;
        }
        for (uint32_t h = row_ptr[v]; h < row_ptr[v + 1u]; h++) {
            uint32_t c = ecol[edge_id[h]];
            if (c < ec_cap) emark[c] = e;
        }
        uint32_t c = 0u;
        while (c < ec_cap && emark[c] == e) c++;
        ecol[e] = c;
        if (c + 1u > n_ec) n_ec = c + 1u;
    }
    free(emark);

    gc->n_ec = n_ec;
    gc->ec_ptr = (uint32_t *)calloc(n_ec + 1u, sizeof(uint32_t));
    gc->ec_edges = (uint32_t *)malloc(E * sizeof(uint32_t));
    uint32_t *ecur = (uint32_t *)malloc(n_ec * sizeof(uint32_t));
    if (gc->ec_ptr == NULL || gc->ec_edges == NULL || ecur == NULL) {
        free(ecol);
        free(ecur);
        graph_coloring_free(gc);
        return BM_ERR_MEMORY;
    }
    for (uint32_t e = 0u; e < E; e++) gc->ec_ptr[ecol[e] + 1u]++;
    for (uint32_t c = 0u; c < n_ec; c++) {
        gc->ec_ptr[c + 1u] += gc->ec_ptr[c];
        ecur[c] = gc->ec_ptr[c];
    }
    for (uint32_t e = 0u; e < E; e++) gc->ec_edges[ecur[ecol[e]]++] = e;
    free(ecol);
    free(ecur);
    return BM_OK;
}

typedef struct trw_cpu_ctx {
    const graph_coloring *gc;
    const uint32_t *row_ptr;
    const uint32_t *col_idx;
    const uint32_t *edge_id;
    const float *unary;
    const float *pairwise;
    const float *rho;
    uint32_t *map_states;
    float *dual_bound;
    float *primal_score;
    float *gap_out;
    uint32_t *iters_out;
    uint32_t b0, b1;
    uint32_t N, E, K, max_iters;
    float default_rho, tol;
    uint32_t n_threads;
    _Atomic uint32_t flags;
    uint32_t *part_max_it;
    uint32_t *part_tight;
    double *part_tot;
    double *part_aux;
    double *part_sc;
    double *part_ss;
    double *part_pk;
} trw_cpu_ctx;

static double trw_eval_dual(uint32_t N, uint32_t E, uint32_t K,
                            const uint32_t *edge_u, const uint32_t *edge_v,
                            const float *tb, const float *du, const float *dv,
                            const float *pw_b)
{
    (void)edge_u;
    (void)edge_v;
    const uint32_t KK = K * K;
    double dsum = 0.0;
    for (uint32_t i = 0u; i < N; i++) {
        const float *ti = tb + (size_t)i * K;
        float mx = ti[0];
        for (uint32_t a = 1u; a < K; a++) {
            if (ti[a] > mx) mx = ti[a];
        }
        dsum += (double)mx;
    }
    for (uint32_t e = 0u; e < E; e++) {
        const float *psi = pw_b + (size_t)e * KK;
        const float *due = du + (size_t)e * K;
        const float *dve = dv + (size_t)e * K;
        float mx = -FLT_MAX;
        for (uint32_t a = 0u; a < K; a++) {
            const float *row = psi + (size_t)a * K;
            float dua = due[a];
            for (uint32_t d = 0u; d < K; d++) {
                float val = row[d] - dua - dve[d];
                if (val > mx) mx = val;
            }
        }
        dsum += (double)mx;
    }
    return dsum;
}

static void trw_cpu_part(void *arg, uint32_t tid)
{
    trw_cpu_ctx *c = (trw_cpu_ctx *)arg;
    const uint32_t total = c->b1 - c->b0;
    const uint32_t i0 = c->b0 + (uint32_t)(((uint64_t)total * tid) / c->n_threads);
    const uint32_t i1 =
        c->b0 + (uint32_t)(((uint64_t)total * (tid + 1u)) / c->n_threads);
    if (i0 >= i1) return;

    const uint32_t N = c->N, E = c->E, K = c->K, KK = K * K;
    const uint32_t n_ec = c->gc->n_ec;
    const uint32_t n_vc = c->gc->n_vc;
    const float def_rho = c->default_rho;
    const float tol = c->tol;

    size_t ws_f = (size_t)N * K + (size_t)E * K * 2u + (size_t)K * 4u;
    int wslot = -1;
    float *ws = (float *)pgm_scratch_alloc(ws_f * sizeof(float), &wslot);
    if (ws == NULL) {
        atomic_fetch_or_explicit(&c->flags, PGM_ST_MEMORY,
                                 memory_order_relaxed);
        return;
    }

    float *tb = ws;
    float *du = tb + (size_t)N * K;
    float *dv = du + (size_t)E * K;
    float *qu = dv + (size_t)E * K;
    float *qv = qu + K;
    float *mu = qv + K;
    float *mv = mu + K;

    uint32_t p_mit = 0u, p_tight = 0u;
    double ptot = 0.0, paux = 0.0, psc = 0.0, pss = 0.0, ppk = 0.0;

    for (uint32_t b = i0; b < i1; b++) {
        const float *u_b = c->unary + (size_t)b * N * K;
        const float *pw_b = c->pairwise + (size_t)b * E * KK;

        if (!check_all_finite_f32(u_b, (size_t)N * K) ||
            (E > 0u && !check_all_finite_f32(pw_b, (size_t)E * KK))) {
            atomic_fetch_or_explicit(&c->flags, PGM_ST_NONFINITE,
                                     memory_order_relaxed);
            break;
        }

        memcpy(tb, u_b, (size_t)N * K * sizeof(float));
        if (E > 0u) memset(du, 0, (size_t)E * K * 2u * sizeof(float));

        double prev_d = trw_eval_dual(N, E, K, c->gc->edge_u, c->gc->edge_v,
                                      tb, du, dv, pw_b);
        uint32_t it_done = 0u;

        for (uint32_t it = 0u; it < c->max_iters && E > 0u; it++) {
            // Forward + backward sweeps over edge colors
            for (uint32_t pass = 0u; pass < 2u; pass++) {
                for (uint32_t ci = 0u; ci < n_ec; ci++) {
                    uint32_t col = (pass == 0u) ? ci : (n_ec - 1u - ci);
                    uint32_t p0 = c->gc->ec_ptr[col];
                    uint32_t p1 = c->gc->ec_ptr[col + 1u];
                    for (uint32_t ei = p0; ei < p1; ei++) {
                        uint32_t e = c->gc->ec_edges[ei];
                        uint32_t u = c->gc->edge_u[e];
                        uint32_t v = c->gc->edge_v[e];
                        float re = c->rho != NULL ? c->rho[e] : def_rho;
                        float alpha =
                            (pass == 0u) ? (1.0f - 0.5f * re) : (0.5f * re);
                        float oma = 1.0f - alpha;

                        float *tbu = tb + (size_t)u * K;
                        float *tbv = tb + (size_t)v * K;
                        float *due = du + (size_t)e * K;
                        float *dve = dv + (size_t)e * K;
                        const float *psi = pw_b + (size_t)e * KK;

                        for (uint32_t a = 0u; a < K; a++) {
                            qu[a] = tbu[a] - due[a];
                            mu[a] = -FLT_MAX;
                        }
                        for (uint32_t d = 0u; d < K; d++) {
                            qv[d] = tbv[d] - dve[d];
                            mv[d] = -FLT_MAX;
                        }

                        for (uint32_t a = 0u; a < K; a++) {
                            const float *row = psi + (size_t)a * K;
                            float qua = qu[a];
                            float32x4_t vqua = vdupq_n_f32(qua);
                            float best_u = -FLT_MAX;
                            uint32_t d = 0u;
                            if (K >= 4u) {
                                float32x4_t vbu =
                                    vaddq_f32(vld1q_f32(qv), vld1q_f32(row));
                                float32x4_t vmv =
                                    vmaxq_f32(vld1q_f32(mv),
                                              vaddq_f32(vqua, vld1q_f32(row)));
                                vst1q_f32(mv, vmv);
                                d = 4u;
                                for (; d + 4u <= K; d += 4u) {
                                    float32x4_t rv = vld1q_f32(row + d);
                                    vbu = vmaxq_f32(
                                        vbu, vaddq_f32(vld1q_f32(qv + d), rv));
                                    vst1q_f32(
                                        mv + d,
                                        vmaxq_f32(vld1q_f32(mv + d),
                                                  vaddq_f32(vqua, rv)));
                                }
                                best_u = vmaxvq_f32(vbu);
                            }
                            for (; d < K; d++) {
                                float r = row[d];
                                float su_d = qv[d] + r;
                                if (su_d > best_u) best_u = su_d;
                                float sv_d = qua + r;
                                if (sv_d > mv[d]) mv[d] = sv_d;
                            }
                            mu[a] = best_u;
                        }

                        for (uint32_t a = 0u; a < K; a++) {
                            float ndu = -oma * qu[a] + alpha * mu[a];
                            due[a] = ndu;
                            tbu[a] = qu[a] + ndu;
                        }
                        for (uint32_t d = 0u; d < K; d++) {
                            float ndv = -alpha * qv[d] + oma * mv[d];
                            dve[d] = ndv;
                            tbv[d] = qv[d] + ndv;
                        }
                    }
                }
            }

            it_done = it + 1u;
            double cur_d = trw_eval_dual(N, E, K, c->gc->edge_u, c->gc->edge_v,
                                         tb, du, dv, pw_b);
            double drop = prev_d - cur_d;
            prev_d = cur_d;
            if (it >= 2u && drop >= -1e-6 && drop < (double)tol) break;
        }
        if (it_done > p_mit) p_mit = it_done;
        if (c->iters_out != NULL) c->iters_out[b] = it_done;

        // Decode primal labeling: node argmax + 4 vertex-colored parallel ICM sweeps
        uint32_t *ms = c->map_states + (size_t)b * N;
        for (uint32_t i = 0u; i < N; i++) {
            const float *ti = tb + (size_t)i * K;
            uint32_t best = 0u;
            float bv = ti[0];
            for (uint32_t a = 1u; a < K; a++) {
                if (ti[a] > bv) {
                    bv = ti[a];
                    best = a;
                }
            }
            ms[i] = best;
        }
        for (uint32_t sw = 0u; sw < 4u && E > 0u; sw++) {
            int changed = 0;
            for (uint32_t vc = 0u; vc < n_vc; vc++) {
                uint32_t p0 = c->gc->vc_ptr[vc];
                uint32_t p1 = c->gc->vc_ptr[vc + 1u];
                for (uint32_t ni = p0; ni < p1; ni++) {
                    uint32_t u = c->gc->vc_nodes[ni];
                    const float *th_u = u_b + (size_t)u * K;
                    uint32_t h0 = c->row_ptr[u], h1 = c->row_ptr[u + 1u];
                    uint32_t best_a = 0u;
                    float best_s = -FLT_MAX;
                    for (uint32_t a = 0u; a < K; a++) {
                        float sc = th_u[a];
                        for (uint32_t h = h0; h < h1; h++) {
                            uint32_t v = c->col_idx[h];
                            uint32_t e = c->edge_id[h];
                            uint32_t xv = ms[v];
                            const float *psi = pw_b + (size_t)e * KK;
                            sc += (u < v) ? psi[(size_t)a * K + xv]
                                          : psi[(size_t)xv * K + a];
                        }
                        if (sc > best_s) {
                            best_s = sc;
                            best_a = a;
                        }
                    }
                    if (best_a != ms[u]) {
                        ms[u] = best_a;
                        changed = 1;
                    }
                }
            }
            if (!changed) break;
        }

        // Exact primal score P(x) on original potentials in double
        double pscore = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            pscore += (double)u_b[(size_t)i * K + ms[i]];
        }
        for (uint32_t e = 0u; e < E; e++) {
            uint32_t u = c->gc->edge_u[e], v = c->gc->edge_v[e];
            pscore +=
                (double)pw_b[(size_t)e * KK + (size_t)ms[u] * K + ms[v]];
        }
        double gap = prev_d - pscore;
        if (gap < 0.0 && gap > -1e-4) gap = 0.0;
        if (!isfinite((float)prev_d) || !isfinite((float)pscore)) {
            atomic_fetch_or_explicit(&c->flags, PGM_ST_NONFINITE,
                                     memory_order_relaxed);
            break;
        }
        c->dual_bound[b] = (float)prev_d;
        c->primal_score[b] = (float)pscore;
        if (c->gap_out != NULL) c->gap_out[b] = (float)gap;
        if (gap < 1e-4) p_tight++;
        ptot += prev_d;
        paux += pscore;
        ssq_add_d(&psc, &pss, prev_d);
        if (fabs(prev_d) > ppk) ppk = fabs(prev_d);
    }

    c->part_max_it[tid] = p_mit;
    c->part_tight[tid] = p_tight;
    c->part_tot[tid] = ptot;
    c->part_aux[tid] = paux;
    c->part_sc[tid] = psc;
    c->part_ss[tid] = pss;
    c->part_pk[tid] = ppk;
    pgm_scratch_free(ws, wslot);
}

PGM_HIDDEN bm_status bm_pgm_cpu_trw_map_range(
    const uint32_t *row_ptr, const uint32_t *col_idx, const uint32_t *rev_idx,
    const uint32_t *edge_id, const float *unary, const float *pairwise,
    const float *rho, uint32_t *map_states_out, float *dual_bound_out,
    float *primal_score_out, float *gap_out, uint32_t *iters_out,
    const bm_pgm_trw_params *params, uint32_t b0, uint32_t b1,
    uint32_t *max_it_out, uint32_t *tight_out, double *tot_out, double *aux_out,
    double *sc_out, double *ss_out, double *pk_out)
{
    if (b0 >= b1) {
        if (max_it_out) *max_it_out = 0u;
        if (tight_out) *tight_out = 0u;
        if (tot_out) *tot_out = 0.0;
        if (aux_out) *aux_out = 0.0;
        if (sc_out) *sc_out = 0.0;
        if (ss_out) *ss_out = 0.0;
        if (pk_out) *pk_out = 0.0;
        return BM_OK;
    }

    const uint32_t N = params->n_nodes, E = params->n_edges;
    // Strict NONFINITE > RANGE validation on rho before topology range check
    if (rho != NULL && E > 0u) {
        uint32_t rfl = 0u;
        for (uint32_t e = 0u; e < E; e++) {
            if (!isfinite(rho[e])) rfl |= PGM_ST_NONFINITE;
            else if (rho[e] <= 0.0f || rho[e] > 1.0f) rfl |= PGM_ST_RANGE;
        }
        if (rfl != 0u) return flags_to_status(rfl);
    }

    graph_coloring gc;
    bm_status st =
        graph_coloring_build(N, E, row_ptr, col_idx, rev_idx, edge_id, &gc);
    if (st != BM_OK) return st;

    uint32_t nt = resolve_threads(params->threads, b1 - b0, 1u);
    uint32_t p_mit[BM_SME_MAX_THREADS] = {0};
    uint32_t p_tight[BM_SME_MAX_THREADS] = {0};
    double ptot[BM_SME_MAX_THREADS] = {0};
    double paux[BM_SME_MAX_THREADS] = {0};
    double psc[BM_SME_MAX_THREADS] = {0};
    double pss[BM_SME_MAX_THREADS] = {0};
    double ppk[BM_SME_MAX_THREADS] = {0};

    trw_cpu_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.gc = &gc;
    ctx.row_ptr = row_ptr;
    ctx.col_idx = col_idx;
    ctx.edge_id = edge_id;
    ctx.unary = unary;
    ctx.pairwise = pairwise;
    ctx.rho = rho;
    ctx.map_states = map_states_out;
    ctx.dual_bound = dual_bound_out;
    ctx.primal_score = primal_score_out;
    ctx.gap_out = gap_out;
    ctx.iters_out = iters_out;
    ctx.b0 = b0;
    ctx.b1 = b1;
    ctx.N = N;
    ctx.E = E;
    ctx.K = params->n_states;
    ctx.max_iters = params->max_iters == 0u ? 50u : params->max_iters;
    ctx.default_rho = params->default_rho == 0.0f ? 0.5f : params->default_rho;
    ctx.tol = params->tol == 0.0f ? 1e-5f : params->tol;
    ctx.n_threads = nt;
    atomic_init(&ctx.flags, 0u);
    ctx.part_max_it = p_mit;
    ctx.part_tight = p_tight;
    ctx.part_tot = ptot;
    ctx.part_aux = paux;
    ctx.part_sc = psc;
    ctx.part_ss = pss;
    ctx.part_pk = ppk;

    if (nt <= 1u) {
        trw_cpu_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(trw_cpu_part, &ctx, nt);
    }
    graph_coloring_free(&gc);

    bm_status res =
        flags_to_status(atomic_load_explicit(&ctx.flags, memory_order_relaxed));
    if (res != BM_OK) return res;

    uint32_t mit = 0u, tg = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t t = 0u; t < nt; t++) {
        if (p_mit[t] > mit) mit = p_mit[t];
        tg += p_tight[t];
        tot += ptot[t];
        aux += paux[t];
        ssq_merge_d(&sc, &ss, psc[t], pss[t]);
        if (ppk[t] > pk) pk = ppk[t];
    }
    if (max_it_out) *max_it_out = mit;
    if (tight_out) *tight_out = tg;
    if (tot_out) *tot_out = tot;
    if (aux_out) *aux_out = aux;
    if (sc_out) *sc_out = sc;
    if (ss_out) *ss_out = ss;
    if (pk_out) *pk_out = pk;
    return BM_OK;
}

bm_status bm_cpu_pgm_trw_map_f32(const uint32_t *row_ptr,
                                 const uint32_t *col_idx,
                                 const uint32_t *rev_idx,
                                 const uint32_t *edge_id, const float *unary,
                                 const float *pairwise, const float *rho,
                                 uint32_t *map_states_out,
                                 float *dual_bound_out, float *primal_score_out,
                                 float *gap_out, uint32_t *iters_out,
                                 const bm_pgm_trw_params *params,
                                 bm_pgm_info *info)
{
    bm_status st = bm_pgm_trw_params_check(params);
    if (st != BM_OK) return st;
    if (row_ptr == NULL || unary == NULL || map_states_out == NULL ||
        dual_bound_out == NULL || primal_score_out == NULL) {
        return BM_ERR_ARG;
    }
    if (params->n_edges > 0u &&
        (col_idx == NULL || rev_idx == NULL || edge_id == NULL ||
         pairwise == NULL)) {
        return BM_ERR_ARG;
    }

    const size_t B = params->batch, N = params->n_nodes, E = params->n_edges,
                 K = params->n_states;
    pgm_ptr_range ins[7] = {
        {row_ptr, (N + 1u) * sizeof(uint32_t)},
        {col_idx, 2u * E * sizeof(uint32_t)},
        {rev_idx, 2u * E * sizeof(uint32_t)},
        {edge_id, 2u * E * sizeof(uint32_t)},
        {unary, B * N * K * sizeof(float)},
        {pairwise, B * E * K * K * sizeof(float)},
        {rho, E * sizeof(float)},
    };
    pgm_ptr_range outs[5] = {
        {map_states_out, B * N * sizeof(uint32_t)},
        {dual_bound_out, B * sizeof(float)},
        {primal_score_out, B * sizeof(float)},
        {gap_out, B * sizeof(float)},
        {iters_out, B * sizeof(uint32_t)},
    };
    if (check_cpu_overlaps(outs, 5u, ins, 7u)) return BM_ERR_ARG;

    uint32_t mit = 0u, tg = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_pgm_cpu_trw_map_range(
        row_ptr, col_idx, rev_idx, edge_id, unary, pairwise, rho,
        map_states_out, dual_bound_out, primal_score_out, gap_out, iters_out,
        params, 0u, params->batch, &mit, &tg, &tot, &aux, &sc, &ss, &pk);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->iterations = mit;
        info->counts[0] = params->batch;
        info->counts[1] = tg;
        info->counts[2] = params->n_nodes;
        info->counts[3] = params->n_edges;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms_d(sc, ss, B);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 4: Batched Graphical Lasso (Witten-Friedman-Tibshirani BCD)
// ===========================================================================

static inline float soft_thresh_f32(float x, float lam)
{
    if (x > lam) return x - lam;
    if (x < -lam) return x + lam;
    return 0.0f;
}

static int cholesky_spd_logdet_neon(const float *A, uint32_t P, float *L_buf,
                                    double *logdet_out)
{
    for (uint32_t i = 0u; i < P; i++) {
        memcpy(L_buf + (size_t)i * P, A + (size_t)i * P,
               (size_t)(i + 1u) * sizeof(float));
    }
    double ld = 0.0;
    uint32_t nz[BM_PGM_MAX_GLASSO_P];
    float col_k[BM_PGM_MAX_GLASSO_P];
    for (uint32_t k = 0u; k < P; k++) {
        float akk = L_buf[(size_t)k * P + k];
        if (!(akk > 0.0f) || !isfinite(akk)) return 0;
        float d = sqrtf(akk);
        L_buf[(size_t)k * P + k] = d;
        ld += 2.0 * log((double)d);

        uint32_t n_nz = 0u;
        for (uint32_t i = k + 1u; i < P; i++) {
            float lik = L_buf[(size_t)i * P + k];
            if (lik != 0.0f) {
                lik = lik / d;
                L_buf[(size_t)i * P + k] = lik;
                col_k[i] = lik;
                nz[n_nz++] = i;
            } else {
                col_k[i] = 0.0f;
            }
        }
        const uint32_t rem = P - 1u - k;
        if (n_nz == rem && rem >= 8u) {
            for (uint32_t i = k + 1u; i < P; i++) {
                float lik = col_k[i];
                float32x4_t vlik = vdupq_n_f32(lik);
                float *Li = L_buf + (size_t)i * P;
                uint32_t j = k + 1u;
                for (; j + 4u <= i + 1u; j += 4u) {
                    vst1q_f32(Li + j,
                              vfmsq_f32(vld1q_f32(Li + j), vlik,
                                        vld1q_f32(col_k + j)));
                }
                for (; j <= i; j++) Li[j] -= lik * col_k[j];
            }
        } else {
            for (uint32_t a = 0u; a < n_nz; a++) {
                uint32_t i = nz[a];
                float lik = col_k[i];
                float *Li = L_buf + (size_t)i * P;
                for (uint32_t b = 0u; b <= a; b++) {
                    uint32_t j = nz[b];
                    Li[j] -= lik * col_k[j];
                }
            }
        }
    }
    if (logdet_out != NULL) *logdet_out = ld;
    return 1;
}

typedef struct glasso_cpu_ctx {
    const float *S;
    const float *lambda_vec;
    float *theta_out;
    float *cov_out;
    float *gap_out;
    uint32_t *iters_out;
    uint32_t b0, b1;
    uint32_t P, max_iters;
    float lambda, tol;
    int need_metrics;
    uint32_t n_threads;
    _Atomic uint32_t next_b;
    _Atomic uint32_t flags;
    uint32_t *part_max_it;
    uint32_t *part_diag;
    double *part_tot;
    double *part_aux;
    double *part_sc;
    double *part_ss;
    double *part_pk;
} glasso_cpu_ctx;

static void glasso_cpu_part(void *arg, uint32_t tid)
{
    glasso_cpu_ctx *c = (glasso_cpu_ctx *)arg;
    if (c->b0 >= c->b1) return;

    const uint32_t P = c->P;
    const uint32_t PP = P * P;
    const float tol = c->tol;

    size_t ws_bytes = ((size_t)PP * 4u + (size_t)P * 3u) * sizeof(float) +
                      (size_t)P * sizeof(uint8_t);
    int wslot = -1;
    uint8_t *ws = (uint8_t *)pgm_scratch_alloc(ws_bytes, &wslot);
    if (ws == NULL) {
        atomic_fetch_or_explicit(&c->flags, PGM_ST_MEMORY,
                                 memory_order_relaxed);
        return;
    }

    float *L_buf = (float *)ws;
    float *S_sym = L_buf + PP;
    float *W = S_sym + PP;
    float *Bmat = W + PP; // column j holds beta^(j) of length P (Bmat[j*P + k], k!=j)
    float *r = Bmat + PP;
    float *diag_s = r + P;
    float *w_old = diag_s + P;
    uint8_t *active_node = (uint8_t *)(w_old + P);

    uint32_t p_mit = 0u, p_diag = 0u;
    double ptot = 0.0, paux = 0.0, psc = 0.0, pss = 0.0, ppk = 0.0;

    for (;;) {
        if ((atomic_load_explicit(&c->flags, memory_order_relaxed) &
             (PGM_ST_NONFINITE | PGM_ST_MEMORY)) != 0u) {
            break;
        }
        uint32_t ch0 =
            atomic_fetch_add_explicit(&c->next_b, 4u, memory_order_relaxed);
        if (ch0 >= c->b1) break;
        uint32_t ch1 = ch0 + 4u;
        if (ch1 > c->b1) ch1 = c->b1;
        for (uint32_t b = ch0; b < ch1; b++) {
        const float *Sb = c->S + (size_t)b * PP;
        float lam = c->lambda_vec != NULL ? c->lambda_vec[b] : c->lambda;

        // Fused strict NONFINITE > RANGE validation + symmetrization + isolated-node screening
        uint32_t vfl = 0u;
        if (!isfinite(lam)) vfl |= PGM_ST_NONFINITE;
        else if (lam <= 0.0f) vfl |= PGM_ST_RANGE;
        memset(active_node, 0, P);

        for (uint32_t i = 0u; i < P; i++) {
            float sii = Sb[(size_t)i * P + i];
            if (!isfinite(sii)) vfl |= PGM_ST_NONFINITE;
            else if (sii <= 0.0f) vfl |= PGM_ST_RANGE;
            diag_s[i] = sii;
            S_sym[(size_t)i * P + i] = sii;
            for (uint32_t j = i + 1u; j < P; j++) {
                float sij = Sb[(size_t)i * P + j];
                float sji = Sb[(size_t)j * P + i];
                if (!isfinite(sij) || !isfinite(sji)) {
                    vfl |= PGM_ST_NONFINITE;
                } else {
                    float sc = fmaxf(1.0f, fmaxf(fabsf(sij), fabsf(sji)));
                    if (fabsf(sij - sji) > 1e-3f * sc) vfl |= PGM_ST_RANGE;
                    float sym = 0.5f * sij + 0.5f * sji;
                    S_sym[(size_t)i * P + j] = sym;
                    S_sym[(size_t)j * P + i] = sym;
                    if (fabsf(sym) > lam) {
                        active_node[i] = 1u;
                        active_node[j] = 1u;
                    }
                }
            }
        }
        if (vfl != 0u) {
            atomic_fetch_or_explicit(&c->flags, vfl, memory_order_relaxed);
            if ((vfl & PGM_ST_NONFINITE) != 0u) break;
            continue;
        }

        uint32_t n_active = 0u;
        for (uint32_t j = 0u; j < P; j++) n_active += active_node[j];

        float *Th = c->theta_out + (size_t)b * PP;
        float *Cov = c->cov_out != NULL ? (c->cov_out + (size_t)b * PP) : NULL;

        // Exact closed-form diagonal collapse when lam >= max_{i != j} |S_ij|
        if (n_active == 0u) {
            int inv_ok = 1;
            for (uint32_t i = 0u; i < P; i++) {
                float inv = 1.0f / Sb[(size_t)i * P + i];
                if (!(inv > 0.0f) || !isfinite(inv)) {
                    inv_ok = 0;
                    break;
                }
            }
            if (!inv_ok) {
                atomic_fetch_or_explicit(&c->flags, PGM_ST_RANGE,
                                         memory_order_relaxed);
                continue;
            }
            memset(Th, 0, PP * sizeof(float));
            if (Cov != NULL) memset(Cov, 0, PP * sizeof(float));
            double ld_th = 0.0;
            for (uint32_t i = 0u; i < P; i++) {
                float sii = Sb[(size_t)i * P + i];
                float inv = 1.0f / sii;
                Th[(size_t)i * P + i] = inv;
                if (Cov != NULL) Cov[(size_t)i * P + i] = sii;
                ld_th += log((double)inv);
                ssq_add_d(&psc, &pss, (double)inv);
                if ((double)inv > ppk) ppk = (double)inv;
            }
            if (c->gap_out != NULL) c->gap_out[b] = 0.0f;
            if (c->iters_out != NULL) c->iters_out[b] = 0u;
            p_diag++;
            ptot += -ld_th + (double)P;
            continue;
        }

        // Initialize W = diag(S_ii), Bmat = 0
        memset(W, 0, PP * sizeof(float));
        memset(Bmat, 0, PP * sizeof(float));
        for (uint32_t i = 0u; i < P; i++) {
            W[(size_t)i * P + i] = Sb[(size_t)i * P + i];
        }

        uint32_t it_done = 0u;
        const float cd_tol = fminf(tol * 0.05f, 1e-7f);

        for (uint32_t it = 0u; it < c->max_iters; it++) {
            float max_dw = 0.0f;

            for (uint32_t j = 0u; j < P; j++) {
                if (!active_node[j]) continue;

                float *bj = Bmat + (size_t)j * P;
                const float *s_col = S_sym + (size_t)j * P;
                memcpy(w_old, W + (size_t)j * P, P * sizeof(float));
                memset(r, 0, P * sizeof(float));
                bj[j] = 0.0f;

                // r = W_{-j, -j} * beta^(j) using only nonzero beta entries
                for (uint32_t k = 0u; k < P; k++) {
                    if (k == j || bj[k] == 0.0f) continue;
                    float bk = bj[k];
                    const float *Wk = W + (size_t)k * P;
                    float32x4_t vbk = vdupq_n_f32(bk);
                    uint32_t m = 0u;
                    for (; m + 4u <= P; m += 4u) {
                        vst1q_f32(r + m,
                                  vfmaq_f32(vld1q_f32(r + m), vbk,
                                            vld1q_f32(Wk + m)));
                    }
                    for (; m < P; m++) r[m] += bk * Wk[m];
                }

                // Active-set cyclic coordinate descent with zero-coordinate fast skip
                uint32_t act_idx[BM_PGM_MAX_GLASSO_P];
                uint32_t n_act = 0u;
                for (uint32_t cd = 0u; cd < 200u; cd++) {
                    float max_db = 0.0f;
                    n_act = 0u;
                    for (uint32_t k = 0u; k < P; k++) {
                        if (k == j || !active_node[k]) continue;
                        float old_b = bj[k];
                        if (old_b == 0.0f) {
                            float gk0 = s_col[k] - r[k];
                            if (fabsf(gk0) <= lam) continue;
                        }
                        float vkk = diag_s[k];
                        float gk = s_col[k] - (r[k] - vkk * old_b);
                        float st_g = soft_thresh_f32(gk, lam);
                        float new_b = (st_g == 0.0f) ? 0.0f : (st_g / vkk);
                        float delta = new_b - old_b;
                        if (new_b != 0.0f) act_idx[n_act++] = k;
                        if (delta != 0.0f) {
                            bj[k] = new_b;
                            const float *Wk = W + (size_t)k * P;
                            float32x4_t vd = vdupq_n_f32(delta);
                            uint32_t m = 0u;
                            for (; m + 4u <= P; m += 4u) {
                                vst1q_f32(r + m,
                                          vfmaq_f32(vld1q_f32(r + m), vd,
                                                    vld1q_f32(Wk + m)));
                            }
                            for (; m < P; m++) r[m] += delta * Wk[m];
                            float ad = fabsf(delta);
                            if (ad > max_db) max_db = ad;
                        }
                    }
                    if (max_db < cd_tol) break;
                    // Inner active-set convergence loop (skips zero coordinates)
                    for (uint32_t acd = 0u; acd < 40u && n_act > 0u; acd++) {
                        float amax = 0.0f;
                        for (uint32_t ai = 0u; ai < n_act; ai++) {
                            uint32_t k = act_idx[ai];
                            float vkk = diag_s[k];
                            float old_b = bj[k];
                            float gk = s_col[k] - (r[k] - vkk * old_b);
                            float st_g = soft_thresh_f32(gk, lam);
                            float new_b = (st_g == 0.0f) ? 0.0f : (st_g / vkk);
                            float delta = new_b - old_b;
                            if (delta != 0.0f) {
                                bj[k] = new_b;
                                const float *Wk = W + (size_t)k * P;
                                float32x4_t vd = vdupq_n_f32(delta);
                                uint32_t m = 0u;
                                for (; m + 4u <= P; m += 4u) {
                                    vst1q_f32(r + m,
                                              vfmaq_f32(vld1q_f32(r + m), vd,
                                                        vld1q_f32(Wk + m)));
                                }
                                for (; m < P; m++) r[m] += delta * Wk[m];
                                float ad = fabsf(delta);
                                if (ad > amax) amax = ad;
                            }
                        }
                        if (amax < cd_tol) break;
                    }
                }

                // Update row/column j of W with w_{12} = V * beta^(j) = r
                for (uint32_t k = 0u; k < P; k++) {
                    if (k == j) continue;
                    float rk = r[k];
                    W[(size_t)j * P + k] = rk;
                    W[(size_t)k * P + j] = rk;
                    float dw = fabsf(rk - w_old[k]);
                    if (dw > max_dw) max_dw = dw;
                }
            }

            it_done = it + 1u;
            if (max_dw < tol) break;
        }
        if (it_done > p_mit) p_mit = it_done;
        if (c->iters_out != NULL) c->iters_out[b] = it_done;

        // Verify W > 0 via fast sparse-aware NEON right-looking Cholesky when metrics/gap needed
        double logdet_w = 0.0;
        if (c->need_metrics) {
            if (!cholesky_spd_logdet_neon(W, P, L_buf, &logdet_w)) {
                atomic_fetch_or_explicit(&c->flags, PGM_ST_RANGE,
                                         memory_order_relaxed);
                continue;
            }
        }

        // Recover exact precision Theta via Schur complement from converged beta^(j):
        // theta_jj = 1 / (W_jj - w_12^T beta^(j)), theta_{-j, j} = -beta^(j) / schur
        int pd_ok = 1;
        for (uint32_t j = 0u; j < P; j++) {
            if (!active_node[j]) {
                float inv = 1.0f / W[(size_t)j * P + j];
                if (!(inv > 0.0f) || !isfinite(inv)) {
                    pd_ok = 0;
                    break;
                }
                for (uint32_t i = 0u; i < P; i++) Th[(size_t)i * P + j] = 0.0f;
                Th[(size_t)j * P + j] = inv;
                continue;
            }
            const float *bj = Bmat + (size_t)j * P;
            double wb = 0.0;
            for (uint32_t k = 0u; k < P; k++) {
                if (k != j && bj[k] != 0.0f) {
                    wb += (double)W[(size_t)j * P + k] * (double)bj[k];
                }
            }
            double schur = (double)W[(size_t)j * P + j] - wb;
            if (!(schur > 0.0) || !isfinite(schur)) {
                pd_ok = 0;
                break;
            }
            float th_jj = (float)(1.0 / schur);
            if (!(th_jj > 0.0f) || !isfinite(th_jj)) {
                pd_ok = 0;
                break;
            }
            Th[(size_t)j * P + j] = th_jj;
            for (uint32_t i = 0u; i < P; i++) {
                if (i == j) continue;
                float val =
                    bj[i] == 0.0f ? 0.0f : (float)(-(double)bj[i] / schur);
                if (!isfinite(val)) {
                    pd_ok = 0;
                    break;
                }
                Th[(size_t)i * P + j] = val;
            }
            if (!pd_ok) break;
        }
        if (!pd_ok) {
            atomic_fetch_or_explicit(&c->flags, PGM_ST_RANGE,
                                     memory_order_relaxed);
            continue;
        }

        // Symmetrize Theta cleanly preserving exact sparsity
        for (uint32_t i = 0u; i < P; i++) {
            for (uint32_t j = i + 1u; j < P; j++) {
                float a = Th[(size_t)i * P + j];
                float d = Th[(size_t)j * P + i];
                float sym = (a == 0.0f && d == 0.0f)
                                ? 0.0f
                                : (0.5f * a + 0.5f * d);
                Th[(size_t)i * P + j] = sym;
                Th[(size_t)j * P + i] = sym;
            }
        }

        // Always verify strict Theta > 0 via sparse-aware NEON right-looking Cholesky
        double logdet_th = 0.0;
        if (!cholesky_spd_logdet_neon(Th, P, L_buf, &logdet_th)) {
            atomic_fetch_or_explicit(&c->flags, PGM_ST_RANGE,
                                     memory_order_relaxed);
            continue;
        }

        if (Cov != NULL) memcpy(Cov, W, PP * sizeof(float));
        if (c->need_metrics) {
            double tr_st = 0.0, l1_off = 0.0;
            for (uint32_t i = 0u; i < P; i++) {
                for (uint32_t j = 0u; j < P; j++) {
                    float th = Th[(size_t)i * P + j];
                    float s_sym = 0.5f * Sb[(size_t)i * P + j] +
                                  0.5f * Sb[(size_t)j * P + i];
                    tr_st += (double)s_sym * (double)th;
                    if (i != j) l1_off += fabs((double)th);
                    ssq_add_d(&psc, &pss, (double)th);
                    if (fabs((double)th) > ppk) ppk = fabs((double)th);
                }
            }
            double primal = -logdet_th + tr_st + (double)lam * l1_off;
            double dual = logdet_w + (double)P;
            double gap = primal - dual;
            if (gap < 0.0 && gap > -1e-4) gap = 0.0;
            if (!isfinite((float)primal) || !isfinite((float)gap)) {
                atomic_fetch_or_explicit(&c->flags, PGM_ST_NONFINITE,
                                         memory_order_relaxed);
                break;
            }
            if (c->gap_out != NULL) c->gap_out[b] = (float)gap;
            ptot += primal;
            paux += gap;
        }
        }
    }

    c->part_max_it[tid] = p_mit;
    c->part_diag[tid] = p_diag;
    c->part_tot[tid] = ptot;
    c->part_aux[tid] = paux;
    c->part_sc[tid] = psc;
    c->part_ss[tid] = pss;
    c->part_pk[tid] = ppk;
    pgm_scratch_free(ws, wslot);
}

PGM_HIDDEN bm_status bm_pgm_cpu_glasso_range(
    const float *S, const float *lambda_vec, float *theta_out, float *cov_out,
    float *gap_out, uint32_t *iters_out, const bm_pgm_glasso_params *params,
    uint32_t b0, uint32_t b1, uint32_t *max_it_out, uint32_t *diag_out,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    if (b0 >= b1) {
        if (max_it_out) *max_it_out = 0u;
        if (diag_out) *diag_out = 0u;
        if (tot_out) *tot_out = 0.0;
        if (aux_out) *aux_out = 0.0;
        if (sc_out) *sc_out = 0.0;
        if (ss_out) *ss_out = 0.0;
        if (pk_out) *pk_out = 0.0;
        return BM_OK;
    }

    uint32_t nt = resolve_threads(params->threads, b1 - b0, 1u);
    uint32_t p_mit[BM_SME_MAX_THREADS] = {0};
    uint32_t p_diag[BM_SME_MAX_THREADS] = {0};
    double ptot[BM_SME_MAX_THREADS] = {0};
    double paux[BM_SME_MAX_THREADS] = {0};
    double psc[BM_SME_MAX_THREADS] = {0};
    double pss[BM_SME_MAX_THREADS] = {0};
    double ppk[BM_SME_MAX_THREADS] = {0};

    glasso_cpu_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.S = S;
    ctx.lambda_vec = lambda_vec;
    ctx.theta_out = theta_out;
    ctx.cov_out = cov_out;
    ctx.gap_out = gap_out;
    ctx.iters_out = iters_out;
    ctx.b0 = b0;
    ctx.b1 = b1;
    ctx.P = params->dim;
    ctx.max_iters = params->max_iters == 0u ? 100u : params->max_iters;
    ctx.lambda = params->lambda;
    ctx.tol = params->tol == 0.0f ? 1e-5f : params->tol;
    ctx.need_metrics = (gap_out != NULL || tot_out != NULL || sc_out != NULL);
    ctx.n_threads = nt;
    atomic_init(&ctx.next_b, b0);
    atomic_init(&ctx.flags, 0u);
    ctx.part_max_it = p_mit;
    ctx.part_diag = p_diag;
    ctx.part_tot = ptot;
    ctx.part_aux = paux;
    ctx.part_sc = psc;
    ctx.part_ss = pss;
    ctx.part_pk = ppk;

    if (nt <= 1u) {
        glasso_cpu_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(glasso_cpu_part, &ctx, nt);
    }

    bm_status res =
        flags_to_status(atomic_load_explicit(&ctx.flags, memory_order_relaxed));
    if (res != BM_OK) return res;

    uint32_t mit = 0u, dg = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t t = 0u; t < nt; t++) {
        if (p_mit[t] > mit) mit = p_mit[t];
        dg += p_diag[t];
        tot += ptot[t];
        aux += paux[t];
        ssq_merge_d(&sc, &ss, psc[t], pss[t]);
        if (ppk[t] > pk) pk = ppk[t];
    }
    if (max_it_out) *max_it_out = mit;
    if (diag_out) *diag_out = dg;
    if (tot_out) *tot_out = tot;
    if (aux_out) *aux_out = aux;
    if (sc_out) *sc_out = sc;
    if (ss_out) *ss_out = ss;
    if (pk_out) *pk_out = pk;
    return BM_OK;
}

bm_status bm_cpu_pgm_glasso_f32(const float *S, const float *lambda_vec,
                                float *theta_out, float *cov_out,
                                float *gap_out, uint32_t *iters_out,
                                const bm_pgm_glasso_params *params,
                                bm_pgm_info *info)
{
    bm_status st = bm_pgm_glasso_params_check(params);
    if (st != BM_OK) return st;
    if (S == NULL || theta_out == NULL) return BM_ERR_ARG;

    const size_t B = params->batch, P = params->dim;
    pgm_ptr_range ins[2] = {
        {S, B * P * P * sizeof(float)},
        {lambda_vec, B * sizeof(float)},
    };
    pgm_ptr_range outs[4] = {
        {theta_out, B * P * P * sizeof(float)},
        {cov_out, B * P * P * sizeof(float)},
        {gap_out, B * sizeof(float)},
        {iters_out, B * sizeof(uint32_t)},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;

    uint32_t mit = 0u, dg = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_pgm_cpu_glasso_range(
        S, lambda_vec, theta_out, cov_out, gap_out, iters_out, params, 0u,
        params->batch, info != NULL ? &mit : NULL, info != NULL ? &dg : NULL,
        info != NULL ? &tot : NULL, info != NULL ? &aux : NULL,
        info != NULL ? &sc : NULL, info != NULL ? &ss : NULL,
        info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->iterations = mit;
        info->counts[0] = params->batch;
        info->counts[1] = dg;
        info->counts[2] = params->dim;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms_d(sc, ss, B * P * P);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 5: Batched LDA / Dirichlet-Multinomial Variational Inference (CAVI)
// ===========================================================================

typedef struct cavi_cpu_ctx {
    const uint32_t *doc_ptr;
    const uint32_t *word_ids;
    const float *word_counts;
    const float *alpha;
    const float *log_beta_T; // [V, K]
    float *gamma_out;
    float *phi_out;
    float *elbo_out;
    float *sstats_parts;     // [nt, K, V] when use_local_sstats == 1
    _Atomic uint32_t *sstats_atom; // [K, V] float bits when use_local_sstats == 0
    int need_sstats;
    int use_local_sstats;
    uint32_t *iters_out;
    uint32_t b0, b1;
    uint32_t V, K, max_iters;
    float tol;
    double alpha_const; // lgamma(sum alpha) - sum lgamma(alpha_k)
    int need_metrics;
    uint32_t n_threads;
    _Atomic uint32_t flags;
    uint32_t *part_max_it;
    uint32_t *part_conv;
    double *part_tot;
    double *part_aux;
    double *part_sc;
    double *part_ss;
    double *part_pk;
} cavi_cpu_ctx;

static inline void atomic_add_f32(_Atomic uint32_t *dst, float val)
{
    uint32_t old_bits = atomic_load_explicit(dst, memory_order_relaxed);
    for (;;) {
        float f;
        memcpy(&f, &old_bits, sizeof f);
        f += val;
        uint32_t new_bits;
        memcpy(&new_bits, &f, sizeof new_bits);
        if (atomic_compare_exchange_weak_explicit(
                dst, &old_bits, new_bits, memory_order_relaxed,
                memory_order_relaxed)) {
            break;
        }
    }
}

static void cavi_cpu_part(void *arg, uint32_t tid)
{
    cavi_cpu_ctx *c = (cavi_cpu_ctx *)arg;
    const uint32_t total = c->b1 - c->b0;
    const uint32_t i0 = c->b0 + (uint32_t)(((uint64_t)total * tid) / c->n_threads);
    const uint32_t i1 =
        c->b0 + (uint32_t)(((uint64_t)total * (tid + 1u)) / c->n_threads);
    if (i0 >= i1) return;

    const uint32_t V = c->V, K = c->K;
    const uint32_t max_it = c->max_iters;
    const float tol = c->tol;

    float *local_ss =
        (c->need_sstats && c->use_local_sstats)
            ? (c->sstats_parts + (size_t)tid * K * V)
            : NULL;

    float gamma[BM_PGM_MAX_CAVI_K];
    float psi_g[BM_PGM_MAX_CAVI_K];
    float g_acc[BM_PGM_MAX_CAVI_K];
    float phi_tmp[BM_PGM_MAX_CAVI_K];

    uint32_t p_mit = 0u, p_conv = 0u;
    double ptot = 0.0, paux = 0.0, psc = 0.0, pss = 0.0, ppk = 0.0;

    for (uint32_t d = i0; d < i1; d++) {
        uint32_t p0 = c->doc_ptr[d];
        uint32_t p1 = c->doc_ptr[d + 1u];

        // Total token count N_d
        double nd = 0.0;
        for (uint32_t n = p0; n < p1; n++) nd += (double)c->word_counts[n];

        float *gdst = c->gamma_out + (size_t)d * K;
        if (p0 == p1 || nd == 0.0) {
            for (uint32_t k = 0u; k < K; k++) {
                float ak = c->alpha[k];
                gdst[k] = ak;
                if (c->need_metrics) {
                    ssq_add_d(&psc, &pss, (double)ak);
                    if ((double)ak > ppk) ppk = (double)ak;
                }
            }
            if (c->phi_out != NULL) {
                float invk = 1.0f / (float)K;
                for (uint32_t n = p0; n < p1; n++) {
                    float *pdst = c->phi_out + (size_t)n * K;
                    for (uint32_t k = 0u; k < K; k++) pdst[k] = invk;
                }
            }
            if (c->elbo_out != NULL) c->elbo_out[d] = 0.0f;
            if (c->iters_out != NULL) c->iters_out[d] = 0u;
            p_conv++;
            continue;
        }

        double init_add = nd / (double)K;
        for (uint32_t k = 0u; k < K; k++) {
            gamma[k] = (float)((double)c->alpha[k] + init_add);
        }

        uint32_t it_done = 0u;
        int converged = 0;
        double sum_c_lse = 0.0;

        for (uint32_t it = 0u; it < max_it; it++) {
            for (uint32_t k = 0u; k < K; k++) {
                psi_g[k] = (float)pgm_digamma_d((double)gamma[k]);
                g_acc[k] = 0.0f;
            }
            sum_c_lse = 0.0;

            for (uint32_t n = p0; n < p1; n++) {
                uint32_t v = c->word_ids[n];
                float cnt = c->word_counts[n];
                const float *lb = c->log_beta_T + (size_t)v * K;

                float mx = -FLT_MAX;
                uint32_t k = 0u;
                if (K >= 4u) {
                    float32x4_t vm = vaddq_f32(vld1q_f32(psi_g), vld1q_f32(lb));
                    vst1q_f32(phi_tmp, vm);
                    k = 4u;
                    for (; k + 4u <= K; k += 4u) {
                        float32x4_t u =
                            vaddq_f32(vld1q_f32(psi_g + k), vld1q_f32(lb + k));
                        vst1q_f32(phi_tmp + k, u);
                        vm = vmaxq_f32(vm, u);
                    }
                    mx = vmaxvq_f32(vm);
                }
                for (; k < K; k++) {
                    float u = psi_g[k] + lb[k];
                    phi_tmp[k] = u;
                    if (u > mx) mx = u;
                }

                float32x4_t vmx = vdupq_n_f32(mx);
                float32x4_t vsum = vdupq_n_f32(0.0f);
                k = 0u;
                for (; k + 4u <= K; k += 4u) {
                    float32x4_t e =
                        pgm_vexpq_f32(vsubq_f32(vld1q_f32(phi_tmp + k), vmx));
                    vst1q_f32(phi_tmp + k, e);
                    vsum = vaddq_f32(vsum, e);
                }
                double esum = (double)vaddvq_f32(vsum);
                for (; k < K; k++) {
                    double df = (double)phi_tmp[k] - (double)mx;
                    float e = df > -88.0 ? (float)exp(df) : 0.0f;
                    phi_tmp[k] = e;
                    esum += (double)e;
                }

                sum_c_lse += (double)cnt * ((double)mx + log(esum));
                float scale = (float)((double)cnt / esum);
                float32x4_t vsc = vdupq_n_f32(scale);
                k = 0u;
                for (; k + 4u <= K; k += 4u) {
                    vst1q_f32(g_acc + k,
                              vfmaq_f32(vld1q_f32(g_acc + k), vsc,
                                        vld1q_f32(phi_tmp + k)));
                }
                for (; k < K; k++) g_acc[k] += scale * phi_tmp[k];
            }

            float max_dg = 0.0f;
            for (uint32_t k = 0u; k < K; k++) {
                float ng = c->alpha[k] + g_acc[k];
                float dg = fabsf(ng - gamma[k]);
                if (dg > max_dg) max_dg = dg;
                gamma[k] = ng;
            }
            it_done = it + 1u;
            if (max_dg < tol) {
                converged = 1;
                break;
            }
        }

        if (it_done > p_mit) p_mit = it_done;
        if (converged) p_conv++;
        if (c->iters_out != NULL) c->iters_out[d] = it_done;

        // Write converged gamma and evaluate exact ELBO using last (psi_g, gamma)
        double g_sum = 0.0, sum_lg_g = 0.0, dot_g_psi = 0.0;
        for (uint32_t k = 0u; k < K; k++) {
            float gk = gamma[k];
            gdst[k] = gk;
            g_sum += (double)gk;
            sum_lg_g += pgm_lgamma_d((double)gk);
            dot_g_psi += (double)g_acc[k] * (double)psi_g[k];
            if (c->need_metrics) {
                ssq_add_d(&psc, &pss, (double)gk);
                if ((double)gk > ppk) ppk = (double)gk;
            }
        }
        double elbo = c->alpha_const - pgm_lgamma_d(g_sum) + sum_lg_g +
                      sum_c_lse - dot_g_psi;
        if (!isfinite((float)elbo)) {
            atomic_fetch_or_explicit(&c->flags, PGM_ST_NONFINITE,
                                     memory_order_relaxed);
            break;
        }
        if (c->elbo_out != NULL) c->elbo_out[d] = (float)elbo;
        ptot += elbo;
        paux += (double)it_done;

        // Optional phi_out and sufficient statistics using converged psi_g
        if (c->phi_out != NULL || c->need_sstats) {
            for (uint32_t n = p0; n < p1; n++) {
                uint32_t v = c->word_ids[n];
                float cnt = c->word_counts[n];
                const float *lb = c->log_beta_T + (size_t)v * K;
                float mx = psi_g[0] + lb[0];
                for (uint32_t k = 0u; k < K; k++) {
                    float u = psi_g[k] + lb[k];
                    phi_tmp[k] = u;
                    if (u > mx) mx = u;
                }
                double esum = 0.0;
                for (uint32_t k = 0u; k < K; k++) {
                    double df = (double)phi_tmp[k] - (double)mx;
                    float e = df > -88.0 ? (float)exp(df) : 0.0f;
                    phi_tmp[k] = e;
                    esum += (double)e;
                }
                float *pdst = c->phi_out != NULL
                                  ? (c->phi_out + (size_t)n * K)
                                  : NULL;
                for (uint32_t k = 0u; k < K; k++) {
                    float ph = (float)((double)phi_tmp[k] / esum);
                    if (pdst != NULL) pdst[k] = ph;
                    if (c->need_sstats) {
                        float contrib = cnt * ph;
                        if (local_ss != NULL) {
                            local_ss[(size_t)k * V + v] += contrib;
                        } else {
                            atomic_add_f32(&c->sstats_atom[(size_t)k * V + v],
                                           contrib);
                        }
                    }
                }
            }
        }
    }

    c->part_max_it[tid] = p_mit;
    c->part_conv[tid] = p_conv;
    c->part_tot[tid] = ptot;
    c->part_aux[tid] = paux;
    c->part_sc[tid] = psc;
    c->part_ss[tid] = pss;
    c->part_pk[tid] = ppk;
}

typedef struct cavi_lbt_ctx {
    const float *beta;
    float *log_beta_T;
    uint32_t K, V, n_threads;
} cavi_lbt_ctx;

static void cavi_lbt_part(void *arg, uint32_t tid)
{
    cavi_lbt_ctx *c = (cavi_lbt_ctx *)arg;
    uint32_t v0 = (uint32_t)(((uint64_t)c->V * tid) / c->n_threads);
    uint32_t v1 = (uint32_t)(((uint64_t)c->V * (tid + 1u)) / c->n_threads);
    for (uint32_t v = v0; v < v1; v++) {
        float *dst = c->log_beta_T + (size_t)v * c->K;
        for (uint32_t k = 0u; k < c->K; k++) {
            dst[k] = logf(c->beta[(size_t)k * c->V + v]);
        }
    }
}

PGM_HIDDEN bm_status bm_pgm_cpu_cavi_range(
    const uint32_t *doc_ptr, const uint32_t *word_ids, const float *word_counts,
    const float *alpha, const float *beta, float *gamma_out, float *phi_out,
    float *elbo_out, float *sstats_out, uint32_t *iters_out,
    const bm_pgm_cavi_params *params, uint32_t b0, uint32_t b1,
    uint32_t *max_it_out, uint32_t *conv_out, double *tot_out, double *aux_out,
    double *sc_out, double *ss_out, double *pk_out)
{
    if (b0 >= b1) {
        if (sstats_out != NULL) {
            memset(sstats_out, 0,
                   (size_t)params->n_topics * params->vocab_size * sizeof(float));
        }
        if (max_it_out) *max_it_out = 0u;
        if (conv_out) *conv_out = 0u;
        if (tot_out) *tot_out = 0.0;
        if (aux_out) *aux_out = 0.0;
        if (sc_out) *sc_out = 0.0;
        if (ss_out) *ss_out = 0.0;
        if (pk_out) *pk_out = 0.0;
        return BM_OK;
    }

    const uint32_t B = params->batch, V = params->vocab_size,
                   nnz = params->nnz, K = params->n_topics;

    // Strict NONFINITE > RANGE validation across alpha, beta, word_counts, CSR
    uint32_t vfl = 0u;
    double alpha_sum = 0.0, sum_lg_a = 0.0;
    for (uint32_t k = 0u; k < K; k++) {
        float ak = alpha[k];
        if (!isfinite(ak)) vfl |= PGM_ST_NONFINITE;
        else if (ak <= 0.0f) vfl |= PGM_ST_RANGE;
        else {
            alpha_sum += (double)ak;
            sum_lg_a += pgm_lgamma_d((double)ak);
        }
    }
    const size_t kv = (size_t)K * V;
    for (size_t i = 0u; i < kv; i++) {
        float bk = beta[i];
        if (!isfinite(bk)) vfl |= PGM_ST_NONFINITE;
        else if (bk <= 0.0f) vfl |= PGM_ST_RANGE;
    }
    if (doc_ptr[0] != 0u || doc_ptr[B] != nnz) vfl |= PGM_ST_RANGE;
    for (uint32_t d = 0u; d < B; d++) {
        if (doc_ptr[d] > doc_ptr[d + 1u]) {
            vfl |= PGM_ST_RANGE;
            break;
        }
    }
    if (vfl == 0u || (vfl & PGM_ST_NONFINITE) == 0u) {
        // Still check word_counts for NONFINITE so NONFINITE beats RANGE
        uint32_t n0 = (doc_ptr[b0] <= nnz) ? doc_ptr[b0] : 0u;
        uint32_t n1 = (doc_ptr[b1] <= nnz) ? doc_ptr[b1] : nnz;
        if (n0 > n1) {
            n0 = 0u;
            n1 = nnz;
        }
        for (uint32_t n = n0; n < n1; n++) {
            float wc = word_counts[n];
            if (!isfinite(wc)) vfl |= PGM_ST_NONFINITE;
            else if (wc < 0.0f) vfl |= PGM_ST_RANGE;
            if (word_ids[n] >= V) vfl |= PGM_ST_RANGE;
        }
    }
    if (vfl != 0u) return flags_to_status(vfl);

    int lbt_slot = -1;
    float *log_beta_T =
        (float *)pgm_scratch_alloc(kv * sizeof(float), &lbt_slot);
    if (log_beta_T == NULL) return BM_ERR_MEMORY;

    uint32_t nt_v = resolve_threads(params->threads, V, 64u);
    cavi_lbt_ctx lctx = {beta, log_beta_T, K, V, nt_v};
    if (nt_v <= 1u) {
        cavi_lbt_part(&lctx, 0u);
    } else {
        bm_sme_pool_run(cavi_lbt_part, &lctx, nt_v);
    }

    uint32_t nt = resolve_threads(params->threads, b1 - b0, 1u);
    int need_ss = (sstats_out != NULL);
    int use_local = (need_ss && (uint64_t)nt * kv <= 16ull * 1024ull * 1024ull);
    int ss_slot = -1;
    float *ss_parts = NULL;
    _Atomic uint32_t *ss_atom = NULL;
    if (need_ss) {
        if (use_local) {
            ss_parts = (float *)pgm_scratch_alloc(
                (size_t)nt * kv * sizeof(float), &ss_slot);
            if (ss_parts == NULL) {
                pgm_scratch_free(log_beta_T, lbt_slot);
                return BM_ERR_MEMORY;
            }
            memset(ss_parts, 0, (size_t)nt * kv * sizeof(float));
        } else {
            ss_atom = (_Atomic uint32_t *)calloc(kv, sizeof(_Atomic uint32_t));
            if (ss_atom == NULL) {
                pgm_scratch_free(log_beta_T, lbt_slot);
                return BM_ERR_MEMORY;
            }
        }
    }

    uint32_t p_mit[BM_SME_MAX_THREADS] = {0};
    uint32_t p_conv[BM_SME_MAX_THREADS] = {0};
    double ptot[BM_SME_MAX_THREADS] = {0};
    double paux[BM_SME_MAX_THREADS] = {0};
    double psc[BM_SME_MAX_THREADS] = {0};
    double pss[BM_SME_MAX_THREADS] = {0};
    double ppk[BM_SME_MAX_THREADS] = {0};

    cavi_cpu_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.doc_ptr = doc_ptr;
    ctx.word_ids = word_ids;
    ctx.word_counts = word_counts;
    ctx.alpha = alpha;
    ctx.log_beta_T = log_beta_T;
    ctx.gamma_out = gamma_out;
    ctx.phi_out = phi_out;
    ctx.elbo_out = elbo_out;
    ctx.sstats_parts = ss_parts;
    ctx.sstats_atom = ss_atom;
    ctx.need_sstats = need_ss;
    ctx.use_local_sstats = use_local;
    ctx.iters_out = iters_out;
    ctx.b0 = b0;
    ctx.b1 = b1;
    ctx.V = V;
    ctx.K = K;
    ctx.max_iters = params->max_iters == 0u ? 20u : params->max_iters;
    ctx.tol = params->tol == 0.0f ? 1e-5f : params->tol;
    ctx.alpha_const = pgm_lgamma_d(alpha_sum) - sum_lg_a;
    ctx.need_metrics = (tot_out != NULL || sc_out != NULL);
    ctx.n_threads = nt;
    atomic_init(&ctx.flags, 0u);
    ctx.part_max_it = p_mit;
    ctx.part_conv = p_conv;
    ctx.part_tot = ptot;
    ctx.part_aux = paux;
    ctx.part_sc = psc;
    ctx.part_ss = pss;
    ctx.part_pk = ppk;

    if (nt <= 1u) {
        cavi_cpu_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(cavi_cpu_part, &ctx, nt);
    }

    bm_status res =
        flags_to_status(atomic_load_explicit(&ctx.flags, memory_order_relaxed));

    if (res == BM_OK && need_ss) {
        if (use_local) {
            memset(sstats_out, 0, kv * sizeof(float));
            for (uint32_t t = 0u; t < nt; t++) {
                const float *src = ss_parts + (size_t)t * kv;
                size_t i = 0u;
                for (; i + 4u <= kv; i += 4u) {
                    vst1q_f32(sstats_out + i,
                              vaddq_f32(vld1q_f32(sstats_out + i),
                                        vld1q_f32(src + i)));
                }
                for (; i < kv; i++) sstats_out[i] += src[i];
            }
        } else {
            for (size_t i = 0u; i < kv; i++) {
                uint32_t bits =
                    atomic_load_explicit(&ss_atom[i], memory_order_relaxed);
                memcpy(&sstats_out[i], &bits, sizeof(float));
            }
        }
    }

    if (ss_parts != NULL) pgm_scratch_free(ss_parts, ss_slot);
    free(ss_atom);
    pgm_scratch_free(log_beta_T, lbt_slot);
    if (res != BM_OK) return res;

    uint32_t mit = 0u, cv = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t t = 0u; t < nt; t++) {
        if (p_mit[t] > mit) mit = p_mit[t];
        cv += p_conv[t];
        tot += ptot[t];
        aux += paux[t];
        ssq_merge_d(&sc, &ss, psc[t], pss[t]);
        if (ppk[t] > pk) pk = ppk[t];
    }
    if (max_it_out) *max_it_out = mit;
    if (conv_out) *conv_out = cv;
    if (tot_out) *tot_out = tot;
    if (aux_out) *aux_out = aux;
    if (sc_out) *sc_out = sc;
    if (ss_out) *ss_out = ss;
    if (pk_out) *pk_out = pk;
    return BM_OK;
}

bm_status bm_cpu_pgm_cavi_f32(const uint32_t *doc_ptr, const uint32_t *word_ids,
                              const float *word_counts, const float *alpha,
                              const float *beta, float *gamma_out,
                              float *phi_out, float *elbo_out,
                              float *sstats_out, uint32_t *iters_out,
                              const bm_pgm_cavi_params *params,
                              bm_pgm_info *info)
{
    bm_status st = bm_pgm_cavi_params_check(params);
    if (st != BM_OK) return st;
    if (doc_ptr == NULL || alpha == NULL || beta == NULL || gamma_out == NULL) {
        return BM_ERR_ARG;
    }
    if (params->nnz > 0u && (word_ids == NULL || word_counts == NULL)) {
        return BM_ERR_ARG;
    }

    const size_t B = params->batch, V = params->vocab_size,
                 nnz = params->nnz, K = params->n_topics;
    pgm_ptr_range ins[5] = {
        {doc_ptr, (B + 1u) * sizeof(uint32_t)},
        {word_ids, nnz * sizeof(uint32_t)},
        {word_counts, nnz * sizeof(float)},
        {alpha, K * sizeof(float)},
        {beta, K * V * sizeof(float)},
    };
    pgm_ptr_range outs[5] = {
        {gamma_out, B * K * sizeof(float)},
        {phi_out, nnz * K * sizeof(float)},
        {elbo_out, B * sizeof(float)},
        {sstats_out, K * V * sizeof(float)},
        {iters_out, B * sizeof(uint32_t)},
    };
    if (check_cpu_overlaps(outs, 5u, ins, 5u)) return BM_ERR_ARG;

    uint32_t mit = 0u, cv = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_pgm_cpu_cavi_range(
        doc_ptr, word_ids, word_counts, alpha, beta, gamma_out, phi_out,
        elbo_out, sstats_out, iters_out, params, 0u, params->batch,
        info != NULL ? &mit : NULL, info != NULL ? &cv : NULL,
        info != NULL ? &tot : NULL, info != NULL ? &aux : NULL,
        info != NULL ? &sc : NULL, info != NULL ? &ss : NULL,
        info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->iterations = mit;
        info->counts[0] = params->batch;
        info->counts[1] = cv;
        info->counts[2] = params->nnz;
        info->counts[3] = params->n_topics;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms_d(sc, ss, B * K);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 6: Batched Pairwise Mutual Information Matrix & Chow-Liu MST
// ===========================================================================

static inline uint32_t neon_popcount_and_u64(const uint64_t *a,
                                             const uint64_t *b, uint32_t w64_even)
{
    const uint8_t *pa = (const uint8_t *)a;
    const uint8_t *pb = (const uint8_t *)b;
    uint32_t n_vec = w64_even >> 1; // 16 bytes = two uint64_t = 128 samples
    uint32x4_t acc32 = vdupq_n_u32(0u);
    uint32_t i = 0u;
    while (i < n_vec) {
        uint32_t chunk = n_vec - i;
        if (chunk > 30u) chunk = 30u; // 30 * 8 = 240 <= 255 fits in uint8
        uint8x16_t acc8 = vdupq_n_u8(0u);
        for (uint32_t c = 0u; c < chunk; c++, i++) {
            uint8x16_t va = vld1q_u8(pa + (size_t)i * 16u);
            uint8x16_t vb = vld1q_u8(pb + (size_t)i * 16u);
            acc8 = vaddq_u8(acc8, vcntq_u8(vandq_u8(va, vb)));
        }
        uint16x8_t acc16 = vpaddlq_u8(acc8);
        acc32 = vpadalq_u16(acc32, acc16);
    }
    return vaddvq_u32(acc32);
}

typedef struct cl_cpu_ctx {
    const uint32_t *data;
    float *mi_out;
    float *entropy_out;
    uint32_t *parent_out;
    float *tree_mi_out;
    float *bic_out;
    uint32_t b0, b1;
    uint32_t M, N, K;
    float smoothing;
    uint32_t n_threads;
    _Atomic uint32_t flags;
    double *part_tot;
    double *part_aux;
    double *part_sc;
    double *part_ss;
    double *part_pk;
} cl_cpu_ctx;

static void chow_liu_cpu_part(void *arg, uint32_t tid)
{
    cl_cpu_ctx *c = (cl_cpu_ctx *)arg;
    const uint32_t total = c->b1 - c->b0;
    const uint32_t i0 = c->b0 + (uint32_t)(((uint64_t)total * tid) / c->n_threads);
    const uint32_t i1 =
        c->b0 + (uint32_t)(((uint64_t)total * (tid + 1u)) / c->n_threads);
    if (i0 >= i1) return;

    const uint32_t M = c->M, N = c->N, K = c->K;
    const uint32_t Km1 = K - 1u;
    const uint32_t w64 = (M + 63u) >> 6;
    const uint32_t w64_even = (w64 + 1u) & ~1u; // multiple of 16 bytes for NEON
    const double alpha = (double)c->smoothing;
    const double m_eff = (double)M + (double)(K * K) * alpha;
    const double inv_m_eff = 1.0 / m_eff;
    const double d_tree =
        (double)(K - 1u) * (1.0 + (double)(N - 1u) * (double)K);
    const double bic_pen = 0.5 * d_tree * log((double)M);

    // Scratch: bitplanes [N, K-1, w64_even] + counts [N, K] + log_p [N, K] + Prim arrays
    size_t bp_words = (size_t)N * Km1 * w64_even;
    size_t ws_bytes = bp_words * sizeof(uint64_t) +
                      (size_t)N * K * sizeof(uint32_t) +
                      (size_t)N * K * sizeof(double) +
                      (size_t)N * (sizeof(double) + sizeof(float) +
                                   sizeof(uint32_t) + sizeof(uint8_t)) +
                      64u;
    int wslot = -1;
    uint8_t *ws = (uint8_t *)pgm_scratch_alloc(ws_bytes, &wslot);
    if (ws == NULL) {
        atomic_fetch_or_explicit(&c->flags, PGM_ST_MEMORY,
                                 memory_order_relaxed);
        return;
    }

    uintptr_t p_addr = ((uintptr_t)ws + 15u) & ~(uintptr_t)15u;
    uint64_t *bits = (uint64_t *)p_addr;
    double *log_p = (double *)(bits + bp_words);
    double *H = log_p + (size_t)N * K;
    uint32_t *cnt = (uint32_t *)(H + N);
    float *best_w = (float *)(cnt + (size_t)N * K);
    uint32_t *best_p = (uint32_t *)(best_w + N);
    uint8_t *in_tree = (uint8_t *)(best_p + N);

    double ptot = 0.0, paux = 0.0, psc = 0.0, pss = 0.0, ppk = 0.0;

    for (uint32_t b = i0; b < i1; b++) {
        const uint32_t *db = c->data + (size_t)b * M * N;

        memset(bits, 0, bp_words * sizeof(uint64_t));
        memset(cnt, 0, (size_t)N * K * sizeof(uint32_t));

        // Pack bitplanes and validate data[b, m, i] < K
        int bad = 0;
        for (uint32_t m = 0u; m < M; m++) {
            const uint32_t *row = db + (size_t)m * N;
            uint32_t w = m >> 6;
            uint64_t mask = 1ull << (m & 63u);
            for (uint32_t i = 0u; i < N; i++) {
                uint32_t s = row[i];
                if (s >= K) {
                    bad = 1;
                    break;
                }
                cnt[(size_t)i * K + s]++;
                if (s < Km1) {
                    bits[((size_t)i * Km1 + s) * w64_even + w] |= mask;
                }
            }
            if (bad) break;
        }
        if (bad) {
            atomic_fetch_or_explicit(&c->flags, PGM_ST_RANGE,
                                     memory_order_relaxed);
            break;
        }

        // Marginal probabilities, log probabilities, and entropies H(X_i)
        float *mi_b = c->mi_out + (size_t)b * N * N;
        float *ent_b =
            c->entropy_out != NULL ? (c->entropy_out + (size_t)b * N) : NULL;
        double sum_H = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            double hi = 0.0;
            for (uint32_t a = 0u; a < K; a++) {
                double p = ((double)cnt[(size_t)i * K + a] + (double)K * alpha) *
                           inv_m_eff;
                if (p > 0.0) {
                    double lp = log(p);
                    log_p[(size_t)i * K + a] = lp;
                    hi -= p * lp;
                } else {
                    log_p[(size_t)i * K + a] = 0.0;
                }
            }
            if (hi < 0.0) hi = 0.0;
            H[i] = hi;
            sum_H += hi;
            mi_b[(size_t)i * N + i] = (float)hi;
            if (ent_b != NULL) ent_b[i] = (float)hi;
            ssq_add_d(&psc, &pss, hi);
            if (hi > ppk) ppk = hi;
        }

        // Pairwise MI for all i < j using NEON 128-bit AND + vcnt popcount
        uint32_t c_ij[BM_PGM_MAX_CL_K][BM_PGM_MAX_CL_K];
        for (uint32_t i = 0u; i < N; i++) {
            const uint64_t *bi = bits + (size_t)i * Km1 * w64_even;
            const uint32_t *ci = cnt + (size_t)i * K;
            const double *lpi = log_p + (size_t)i * K;

            for (uint32_t j = i + 1u; j < N; j++) {
                const uint64_t *bj = bits + (size_t)j * Km1 * w64_even;
                const uint32_t *cj = cnt + (size_t)j * K;
                const double *lpj = log_p + (size_t)j * K;

                uint32_t col_sum[BM_PGM_MAX_CL_K] = {0};
                for (uint32_t a = 0u; a < Km1; a++) {
                    const uint64_t *bia = bi + (size_t)a * w64_even;
                    uint32_t rsum = 0u;
                    for (uint32_t d = 0u; d < Km1; d++) {
                        uint32_t v = neon_popcount_and_u64(
                            bia, bj + (size_t)d * w64_even, w64_even);
                        c_ij[a][d] = v;
                        rsum += v;
                        col_sum[d] += v;
                    }
                    c_ij[a][Km1] = ci[a] - rsum;
                    col_sum[Km1] += c_ij[a][Km1];
                }
                for (uint32_t d = 0u; d < K; d++) {
                    c_ij[Km1][d] = cj[d] - col_sum[d];
                }

                double mi = 0.0;
                for (uint32_t a = 0u; a < K; a++) {
                    double lpa = lpi[a];
                    for (uint32_t d = 0u; d < K; d++) {
                        double num = (double)c_ij[a][d] + alpha;
                        if (num > 0.0) {
                            double p = num * inv_m_eff;
                            mi += p * (log(p) - lpa - lpj[d]);
                        }
                    }
                }
                if (mi < 0.0) mi = 0.0;
                float mif = (float)mi;
                mi_b[(size_t)i * N + j] = mif;
                mi_b[(size_t)j * N + i] = mif;
                ssq_add_d(&psc, &pss, (double)mif);
                ssq_add_d(&psc, &pss, (double)mif);
                if ((double)mif > ppk) ppk = (double)mif;
            }
        }

        // Canonical Prim Maximum-Weight Spanning Tree rooted at node 0
        uint32_t *par =
            c->parent_out != NULL ? (c->parent_out + (size_t)b * N) : NULL;
        memset(in_tree, 0, N);
        in_tree[0] = 1u;
        if (par != NULL) par[0] = BM_PGM_NO_PARENT;
        for (uint32_t v = 1u; v < N; v++) {
            best_w[v] = mi_b[v];
            best_p[v] = 0u;
        }
        double tree_mi = 0.0;
        for (uint32_t step = 1u; step < N; step++) {
            uint32_t best_u = 0u;
            float best_val = -1.0f;
            for (uint32_t v = 1u; v < N; v++) {
                if (in_tree[v]) continue;
                if (best_u == 0u || best_w[v] > best_val) {
                    best_val = best_w[v];
                    best_u = v;
                }
            }
            in_tree[best_u] = 1u;
            if (par != NULL) par[best_u] = best_p[best_u];
            tree_mi += (double)best_val;

            const float *row_u = mi_b + (size_t)best_u * N;
            for (uint32_t v = 1u; v < N; v++) {
                if (in_tree[v]) continue;
                float w = row_u[v];
                if (w > best_w[v] ||
                    (w == best_w[v] && best_u < best_p[v])) {
                    best_w[v] = w;
                    best_p[v] = best_u;
                }
            }
        }

        double bic = (double)M * (tree_mi - sum_H) - bic_pen;
        if (c->tree_mi_out != NULL) c->tree_mi_out[b] = (float)tree_mi;
        if (c->bic_out != NULL) c->bic_out[b] = (float)bic;
        ptot += tree_mi;
        paux += bic;
    }

    c->part_tot[tid] = ptot;
    c->part_aux[tid] = paux;
    c->part_sc[tid] = psc;
    c->part_ss[tid] = pss;
    c->part_pk[tid] = ppk;
    pgm_scratch_free(ws, wslot);
}

PGM_HIDDEN bm_status bm_pgm_cpu_chow_liu_range(
    const uint32_t *data, float *mi_out, float *entropy_out,
    uint32_t *parent_out, float *tree_mi_out, float *bic_out,
    const bm_pgm_chow_liu_params *params, uint32_t b0, uint32_t b1,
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

    uint32_t nt = resolve_threads(params->threads, b1 - b0, 1u);
    double ptot[BM_SME_MAX_THREADS] = {0};
    double paux[BM_SME_MAX_THREADS] = {0};
    double psc[BM_SME_MAX_THREADS] = {0};
    double pss[BM_SME_MAX_THREADS] = {0};
    double ppk[BM_SME_MAX_THREADS] = {0};

    cl_cpu_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.data = data;
    ctx.mi_out = mi_out;
    ctx.entropy_out = entropy_out;
    ctx.parent_out = parent_out;
    ctx.tree_mi_out = tree_mi_out;
    ctx.bic_out = bic_out;
    ctx.b0 = b0;
    ctx.b1 = b1;
    ctx.M = params->n_samples;
    ctx.N = params->n_vars;
    ctx.K = params->n_states;
    ctx.smoothing = params->smoothing;
    ctx.n_threads = nt;
    atomic_init(&ctx.flags, 0u);
    ctx.part_tot = ptot;
    ctx.part_aux = paux;
    ctx.part_sc = psc;
    ctx.part_ss = pss;
    ctx.part_pk = ppk;

    if (nt <= 1u) {
        chow_liu_cpu_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(chow_liu_cpu_part, &ctx, nt);
    }

    bm_status res =
        flags_to_status(atomic_load_explicit(&ctx.flags, memory_order_relaxed));
    if (res != BM_OK) return res;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t t = 0u; t < nt; t++) {
        tot += ptot[t];
        aux += paux[t];
        ssq_merge_d(&sc, &ss, psc[t], pss[t]);
        if (ppk[t] > pk) pk = ppk[t];
    }
    if (tot_out) *tot_out = tot;
    if (aux_out) *aux_out = aux;
    if (sc_out) *sc_out = sc;
    if (ss_out) *ss_out = ss;
    if (pk_out) *pk_out = pk;
    return BM_OK;
}

bm_status bm_cpu_pgm_chow_liu_f32(const uint32_t *data, float *mi_out,
                                  float *entropy_out, uint32_t *parent_out,
                                  float *tree_mi_out, float *bic_out,
                                  const bm_pgm_chow_liu_params *params,
                                  bm_pgm_info *info)
{
    bm_status st = bm_pgm_chow_liu_params_check(params);
    if (st != BM_OK) return st;
    if (data == NULL || mi_out == NULL) return BM_ERR_ARG;

    const size_t B = params->batch, M = params->n_samples, N = params->n_vars;
    pgm_ptr_range ins[1] = {{data, B * M * N * sizeof(uint32_t)}};
    pgm_ptr_range outs[5] = {
        {mi_out, B * N * N * sizeof(float)},
        {entropy_out, B * N * sizeof(float)},
        {parent_out, B * N * sizeof(uint32_t)},
        {tree_mi_out, B * sizeof(float)},
        {bic_out, B * sizeof(float)},
    };
    if (check_cpu_overlaps(outs, 5u, ins, 1u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_pgm_cpu_chow_liu_range(data, mi_out, entropy_out, parent_out,
                                   tree_mi_out, bic_out, params, 0u,
                                   params->batch, &tot, &aux, &sc, &ss, &pk);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->iterations = params->n_vars - 1u;
        info->counts[0] = params->batch;
        info->counts[1] = params->n_vars;
        info->counts[2] = params->n_samples;
        info->counts[3] = params->n_states;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms_d(sc, ss, B * N * N);
        info->output_peak = pk;
    }
    return BM_OK;
}
