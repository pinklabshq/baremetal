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

#include <baremetal/sme.h>
#include <baremetal/tda.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON Topological Data Analysis and persistent
// homology engine. Emits zero SVE instructions outside streaming mode and
// contains zero Apple compute framework calls.

#define TDA_HIDDEN __attribute__((visibility("hidden")))
#define TDA_MAX_RAM_BYTES ((uint64_t)6ull << 30)
#define TDA_ST_NONFINITE 1u
#define TDA_ST_RANGE 2u
#define TDA_NONE UINT32_MAX

// ---------------------------------------------------------------------------
// Performance-Core Detection & Per-Thread TLS Scratch (pthread_key_t cleanup)
// ---------------------------------------------------------------------------

static pthread_once_t g_tda_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_tda_pcores = 1u;

static void detect_tda_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_TDA_MAX_THREADS) cores = BM_TDA_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_tda_pcores = cores;
}

TDA_HIDDEN uint32_t bm_tda_pcores(void)
{
    pthread_once(&g_tda_pcores_once, detect_tda_pcores);
    return g_tda_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_tda_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

#define TDA_TLS_SLOTS 8u

typedef struct tda_tls_slot {
    void *ptr;
    size_t cap;
    int in_use;
} tda_tls_slot;

typedef struct tda_tls_pool {
    tda_tls_slot slots[TDA_TLS_SLOTS];
} tda_tls_pool;

static pthread_once_t g_tda_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_tda_tls_key;

static void tda_tls_destroy(void *p)
{
    tda_tls_pool *tp = (tda_tls_pool *)p;
    if (tp != NULL) {
        for (uint32_t i = 0u; i < TDA_TLS_SLOTS; i++) free(tp->slots[i].ptr);
        free(tp);
    }
}

static void tda_tls_key_init(void)
{
    pthread_key_create(&g_tda_tls_key, tda_tls_destroy);
}

static void *tda_scratch_alloc(size_t bytes, int *slot_out)
{
    const size_t tls_cap = 64u * 1024u * 1024u;
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= tls_cap) {
        pthread_once(&g_tda_tls_once, tda_tls_key_init);
        tda_tls_pool *tp = (tda_tls_pool *)pthread_getspecific(g_tda_tls_key);
        if (tp == NULL) {
            tp = (tda_tls_pool *)calloc(1u, sizeof(tda_tls_pool));
            if (tp != NULL) pthread_setspecific(g_tda_tls_key, tp);
        }
        if (tp != NULL) {
            for (uint32_t i = 0u; i < TDA_TLS_SLOTS; i++) {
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

static void tda_scratch_free(void *ptr, int slot)
{
    if (ptr == NULL) return;
    if (slot >= 0 && (uint32_t)slot < TDA_TLS_SLOTS) {
        tda_tls_pool *tp = (tda_tls_pool *)pthread_getspecific(g_tda_tls_key);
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
    if ((f & TDA_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & TDA_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline uint32_t f32_to_ord_nonneg(float x)
{
    if (x == 0.0f) return 0u;
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof u);
    return u;
}

static inline float ord_to_f32_nonneg(uint32_t u)
{
    float x = 0.0f;
    memcpy(&x, &u, sizeof x);
    return x;
}

typedef struct tda_ptr_range {
    const void *ptr;
    size_t len;
} tda_ptr_range;

static inline int ptr_ranges_overlap(tda_ptr_range a, tda_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    uintptr_t a0 = (uintptr_t)a.ptr;
    uintptr_t b0 = (uintptr_t)b.ptr;
    if (a0 < b0) return (b0 - a0) < a.len;
    return (a0 - b0) < b.len;
}

static int check_cpu_overlaps(const tda_ptr_range *outs, size_t n_outs,
                              const tda_ptr_range *ins, size_t n_ins)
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

// ---------------------------------------------------------------------------
// Combinatorial Helpers & Strict Parameter Validators (NONFINITE > RANGE)
// ---------------------------------------------------------------------------

uint64_t bm_tda_macaulay_edge(uint32_t i, uint32_t j)
{
    if (i > j) {
        uint32_t t = i;
        i = j;
        j = t;
    }
    uint64_t jj = (uint64_t)j;
    return (jj * (jj - 1ull)) / 2ull + (uint64_t)i;
}

uint64_t bm_tda_macaulay_tri(uint32_t i, uint32_t j, uint32_t k)
{
    if (i > j) { uint32_t t = i; i = j; j = t; }
    if (j > k) { uint32_t t = j; j = k; k = t; }
    if (i > j) { uint32_t t = i; i = j; j = t; }
    uint64_t kk = (uint64_t)k;
    uint64_t jj = (uint64_t)j;
    return (kk * (kk - 1ull) * (kk - 2ull)) / 6ull +
           (jj * (jj - 1ull)) / 2ull + (uint64_t)i;
}

bm_tda_vec_params bm_tda_vec_params_default(uint32_t batch, uint32_t max_bars)
{
    bm_tda_vec_params p;
    memset(&p, 0, sizeof p);
    p.batch = batch;
    p.max_bars = max_bars;
    p.pi_h = 64u;
    p.pi_w = 64u;
    p.pi_b_min = 0.0f;
    p.pi_b_max = 1.0f;
    p.pi_p_min = 0.0f;
    p.pi_p_max = 1.0f;
    p.pi_sigma = 0.05f;
    p.pi_weight = BM_TDA_WEIGHT_LINEAR;
    p.pi_weight_scale = 1.0f;
    p.pl_layers = 5u;
    p.grid_n = 128u;
    p.grid_min = 0.0f;
    p.grid_max = 1.0f;
    return p;
}

bm_status bm_tda_h0_params_check(const bm_tda_h0_params *p)
{
    if (p == NULL || p->flags != 0u) return BM_ERR_ARG;
    if (p->input_kind != BM_TDA_H0_POINTS && p->input_kind != BM_TDA_H0_EDGES) {
        return BM_ERR_ARG;
    }
    if (p->use_max_radius > 1u) return BM_ERR_ARG;
    if (!isfinite(p->max_radius)) return BM_ERR_NONFINITE;
    if (p->max_radius < 0.0f) return BM_ERR_RANGE;
    if (p->batch == 0u || p->n_points < 2u || p->threads > BM_TDA_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->input_kind == BM_TDA_H0_POINTS) {
        if (p->dim == 0u || p->dim > BM_TDA_MAX_DIM) return BM_ERR_RANGE;
        uint64_t tot = 0ull;
        if (mul_u64_ovf(p->batch, (uint64_t)p->n_points * p->dim, &tot) ||
            tot * 4ull > TDA_MAX_RAM_BYTES) {
            return BM_ERR_RANGE;
        }
    } else {
        if (p->n_edges == 0u) return BM_ERR_RANGE;
        uint64_t tot = 0ull;
        if (mul_u64_ovf(p->batch, (uint64_t)p->n_edges, &tot) ||
            tot * 12ull > TDA_MAX_RAM_BYTES) {
            return BM_ERR_RANGE;
        }
    }
    uint64_t out_n = 0ull;
    if (mul_u64_ovf(p->batch, (uint64_t)(p->n_points - 1u), &out_n) ||
        out_n * 8ull > TDA_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_tda_rips_params_check(const bm_tda_rips_params *p)
{
    if (p == NULL || p->flags != 0u) return BM_ERR_ARG;
    if (!isfinite(p->max_radius)) return BM_ERR_NONFINITE;
    if (p->max_radius < 0.0f) return BM_ERR_RANGE;
    if (p->n_points < 2u || p->n_points > BM_TDA_RIPS_MAX_VERTS ||
        p->dim == 0u || p->dim > BM_TDA_MAX_DIM || p->max_edges == 0u ||
        p->threads > BM_TDA_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    uint64_t bytes = (uint64_t)p->n_points * p->dim * 4ull +
                     (uint64_t)p->max_edges * 24ull +
                     (uint64_t)p->max_tris * 36ull;
    if (bytes > TDA_MAX_RAM_BYTES) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_tda_ph_params_check(const bm_tda_ph_params *p)
{
    if (p == NULL || p->flags != 0u) return BM_ERR_ARG;
    if (p->n_verts == 0u || p->threads > BM_TDA_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->n_edges > 0u && p->n_verts < 2u) return BM_ERR_RANGE;
    if (p->n_tris > 0u && p->n_edges < 3u) return BM_ERR_RANGE;
    if (p->n_tets > 0u && p->n_tris < 4u) return BM_ERR_RANGE;
    uint64_t bytes = (uint64_t)p->n_verts * 16ull +
                     (uint64_t)p->n_edges * 24ull +
                     (uint64_t)p->n_tris * 32ull +
                     (uint64_t)p->n_tets * 32ull;
    if (bytes > TDA_MAX_RAM_BYTES) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_tda_cubical_params_check(const bm_tda_cubical_params *p)
{
    if (p == NULL || p->flags != 0u) return BM_ERR_ARG;
    if (!isfinite(p->min_persistence)) return BM_ERR_NONFINITE;
    if (p->min_persistence < 0.0f) return BM_ERR_RANGE;
    if (p->nx < BM_TDA_CUBICAL_MIN_AXIS || p->nx > BM_TDA_CUBICAL_MAX_AXIS ||
        p->ny < BM_TDA_CUBICAL_MIN_AXIS || p->ny > BM_TDA_CUBICAL_MAX_AXIS ||
        p->nz == 0u || p->nz > BM_TDA_CUBICAL_MAX_AXIS ||
        p->threads > BM_TDA_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    uint64_t nvox = (uint64_t)p->nx * p->ny * p->nz;
    if (nvox * 24ull > TDA_MAX_RAM_BYTES) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_tda_vec_params_check(const bm_tda_vec_params *p)
{
    if (p == NULL || p->flags != 0u) return BM_ERR_ARG;
    if (p->pi_weight != BM_TDA_WEIGHT_LINEAR &&
        p->pi_weight != BM_TDA_WEIGHT_RAMP &&
        p->pi_weight != BM_TDA_WEIGHT_ARCTAN) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->pi_b_min) || !isfinite(p->pi_b_max) ||
        !isfinite(p->pi_p_min) || !isfinite(p->pi_p_max) ||
        !isfinite(p->pi_sigma) || !isfinite(p->pi_weight_scale) ||
        !isfinite(p->grid_min) || !isfinite(p->grid_max)) {
        return BM_ERR_NONFINITE;
    }
    if (p->batch == 0u || p->max_bars == 0u ||
        p->threads > BM_TDA_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->pi_h > BM_TDA_PI_MAX_GRID || p->pi_w > BM_TDA_PI_MAX_GRID ||
        p->pl_layers > BM_TDA_PL_MAX_LAYERS ||
        p->grid_n > BM_TDA_PL_MAX_GRID) {
        return BM_ERR_RANGE;
    }
    if (p->pi_h > 0u || p->pi_w > 0u) {
        if (p->pi_h == 0u || p->pi_w == 0u) return BM_ERR_RANGE;
        if (!(p->pi_b_max > p->pi_b_min) || !(p->pi_p_max > p->pi_p_min) ||
            !(p->pi_sigma > 0.0f)) {
            return BM_ERR_RANGE;
        }
        if ((p->pi_weight == BM_TDA_WEIGHT_RAMP ||
             p->pi_weight == BM_TDA_WEIGHT_ARCTAN) &&
            !(p->pi_weight_scale > 0.0f)) {
            return BM_ERR_RANGE;
        }
        if (p->pi_weight == BM_TDA_WEIGHT_LINEAR && p->pi_weight_scale < 0.0f) {
            return BM_ERR_RANGE;
        }
    }
    if (p->grid_n > 0u) {
        if (p->grid_n >= 2u && !(p->grid_max > p->grid_min)) {
            return BM_ERR_RANGE;
        }
        if (p->grid_n == 1u && p->grid_max < p->grid_min) return BM_ERR_RANGE;
    }
    uint64_t in_b = 0ull, pi_b = 0ull, pl_b = 0ull;
    if (mul_u64_ovf(p->batch, (uint64_t)p->max_bars * 8ull, &in_b) ||
        mul_u64_ovf(p->batch, (uint64_t)p->pi_h * p->pi_w * 4ull, &pi_b) ||
        mul_u64_ovf(p->batch, (uint64_t)p->pl_layers * p->grid_n * 4ull,
                    &pl_b)) {
        return BM_ERR_RANGE;
    }
    if (in_b + pi_b + pl_b > TDA_MAX_RAM_BYTES) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_tda_dist_params_check(const bm_tda_dist_params *p)
{
    if (p == NULL || p->flags != 0u) return BM_ERR_ARG;
    if (p->metric != BM_TDA_DIST_BOTTLENECK &&
        p->metric != BM_TDA_DIST_WASSERSTEIN_1 &&
        p->metric != BM_TDA_DIST_WASSERSTEIN_2) {
        return BM_ERR_ARG;
    }
    if (p->batch == 0u || p->max_bars == 0u ||
        p->max_bars > BM_TDA_DIST_MAX_BARS ||
        p->threads > BM_TDA_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    uint64_t out_b = 0ull;
    if (mul_u64_ovf(p->batch, (uint64_t)p->batch * 4ull, &out_b) ||
        out_b > TDA_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Overflow/Underflow-Safe NEON Distance & Transcendental Helpers
// ---------------------------------------------------------------------------

static inline float dist_nd_f32(const float *a, const float *b, uint32_t dim,
                                float scale)
{
    if (scale == 0.0f) {
        uint32_t d = 0u;
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (; d + 4u <= dim; d += 4u) {
            float32x4_t va = vld1q_f32(a + d);
            float32x4_t vb = vld1q_f32(b + d);
            float32x4_t df = vsubq_f32(va, vb);
            acc = vfmaq_f32(acc, df, df);
        }
        float sum = vaddvq_f32(acc);
        for (; d < dim; d++) {
            float df = a[d] - b[d];
            sum = fmaf(df, df, sum);
        }
        return sqrtf(sum);
    }
    float sum = 0.0f;
    for (uint32_t d = 0u; d < dim; d++) {
        float sa = a[d] / scale;
        float sb = b[d] / scale;
        float df = sa - sb;
        sum = fmaf(df, df, sum);
    }
    return scale * sqrtf(sum);
}

static inline float32x4_t neon_expf4(float32x4_t x)
{
    const float32x4_t lo = vdupq_n_f32(-87.33654475f);
    const float32x4_t hi = vdupq_n_f32(88.72283935f);
    const uint32x4_t under = vcltq_f32(x, lo);
    const uint32x4_t over = vcgtq_f32(x, hi);
    float32x4_t xc = vmaxq_f32(vminq_f32(x, hi), lo);

    const float32x4_t inv_ln2 = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187045e-6f);

    float32x4_t kf = vrndnq_f32(vmulq_f32(xc, inv_ln2));
    int32x4_t ki = vcvtq_s32_f32(kf);
    float32x4_t r = vfmsq_f32(xc, kf, ln2_hi);
    r = vfmsq_f32(r, kf, ln2_lo);

    float32x4_t p = vdupq_n_f32(1.3888889e-3f);
    p = vfmaq_f32(vdupq_n_f32(8.3333333e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1666668e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000000e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0000000e+0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0000000e+0f), p, r);

    int32x4_t k1 = vshrq_n_s32(ki, 1);
    int32x4_t k2 = vsubq_s32(ki, k1);
    float32x4_t s1 =
        vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(k1, vdupq_n_s32(127)), 23));
    float32x4_t s2 =
        vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(k2, vdupq_n_s32(127)), 23));
    float32x4_t res = vmulq_f32(vmulq_f32(p, s1), s2);
    res = vbslq_f32(under, vdupq_n_f32(0.0f), res);
    res = vbslq_f32(over, vdupq_n_f32(INFINITY), res);
    return res;
}

// ---------------------------------------------------------------------------
// 1. Batched Exact H0 Persistence (NEON Prim & Elder-Rule Union-Find)
// ---------------------------------------------------------------------------

typedef struct h0_edge_rec {
    float w;
    uint32_t u;
    uint32_t v;
} h0_edge_rec;

static int cmp_h0_edge(const void *pa, const void *pb)
{
    const h0_edge_rec *a = (const h0_edge_rec *)pa;
    const h0_edge_rec *b = (const h0_edge_rec *)pb;
    if (a->w < b->w) return -1;
    if (a->w > b->w) return 1;
    if (a->u < b->u) return -1;
    if (a->u > b->u) return 1;
    if (a->v < b->v) return -1;
    if (a->v > b->v) return 1;
    return 0;
}

static uint32_t uf_find(uint32_t *par, uint32_t x)
{
    while (par[x] != x) {
        par[x] = par[par[x]];
        x = par[x];
    }
    return x;
}

static bm_status h0_solve_points_one(const float *pts, uint32_t n, uint32_t dim,
                                     int use_rad, float max_rad,
                                     float *death_out, uint32_t *beta0_out,
                                     float *total_pers_out, uint32_t *edges_out,
                                     double *sum_pers, double *ssq,
                                     double *peak)
{
    const size_t total_f = (size_t)n * dim;
    float max_abs = 0.0f;
    for (size_t i = 0u; i < total_f; i++) {
        float v = pts[i];
        if (!isfinite(v)) return BM_ERR_NONFINITE;
        float av = fabsf(v);
        if (av > max_abs) max_abs = av;
    }
    const float scale =
        (max_abs > 1e12f || (max_abs > 0.0f && max_abs < 1e-12f)) ? max_abs
                                                                  : 0.0f;

    int sl_buf = -1;
    const size_t need_bytes = (size_t)n * (sizeof(float) + sizeof(uint32_t) +
                                           sizeof(uint8_t)) +
                              (size_t)(n - 1u) * sizeof(h0_edge_rec) + 64u;
    uint8_t *buf = (uint8_t *)tda_scratch_alloc(need_bytes, &sl_buf);
    if (buf == NULL) return BM_ERR_MEMORY;

    float *min_d = (float *)buf;
    uint32_t *min_src = (uint32_t *)(min_d + n);
    h0_edge_rec *mst = (h0_edge_rec *)(min_src + n);
    uint8_t *in_tree = (uint8_t *)(mst + (n - 1u));

    memset(in_tree, 0, n);
    in_tree[0] = 1u;
    uint32_t beta0 = 1u;
    uint32_t k = 0u;

    const float *p0 = pts;
    for (uint32_t v = 1u; v < n; v++) {
        float d = dist_nd_f32(p0, pts + (size_t)v * dim, dim, scale);
        if (!isfinite(d)) {
            tda_scratch_free(buf, sl_buf);
            return BM_ERR_RANGE;
        }
        min_d[v] = d;
        min_src[v] = 0u;
    }
    min_d[0] = 0.0f;
    min_src[0] = 0u;

    for (uint32_t step = 1u; step < n; step++) {
        uint32_t best_v = TDA_NONE;
        float best_w = INFINITY;
        uint32_t best_u = TDA_NONE;
        uint32_t best_hi = TDA_NONE;
        for (uint32_t v = 1u; v < n; v++) {
            if (in_tree[v]) continue;
            float w = min_d[v];
            uint32_t s = min_src[v];
            uint32_t lo = s < v ? s : v;
            uint32_t hi = s < v ? v : s;
            if (best_v == TDA_NONE || w < best_w ||
                (w == best_w &&
                 (lo < best_u || (lo == best_u && hi < best_hi)))) {
                best_v = v;
                best_w = w;
                best_u = lo;
                best_hi = hi;
            }
        }
        if (best_v == TDA_NONE) break;

        uint32_t added = best_v;
        if (use_rad && best_w > max_rad) {
            // Current component exhausted at max_rad; start new component at
            // smallest unvisited vertex.
            uint32_t root = TDA_NONE;
            for (uint32_t v = 1u; v < n; v++) {
                if (!in_tree[v]) {
                    root = v;
                    break;
                }
            }
            if (root == TDA_NONE) break;
            beta0++;
            added = root;
        } else {
            mst[k].w = best_w;
            mst[k].u = best_u;
            mst[k].v = best_hi;
            k++;
        }

        in_tree[added] = 1u;
        const float *pa = pts + (size_t)added * dim;
        for (uint32_t v = 1u; v < n; v++) {
            if (in_tree[v]) continue;
            float d = dist_nd_f32(pa, pts + (size_t)v * dim, dim, scale);
            if (!isfinite(d)) {
                tda_scratch_free(buf, sl_buf);
                return BM_ERR_RANGE;
            }
            if (d < min_d[v] || (d == min_d[v] && added < min_src[v])) {
                min_d[v] = d;
                min_src[v] = added;
            }
        }
    }

    if (k > 1u) qsort(mst, k, sizeof(h0_edge_rec), cmp_h0_edge);

    double tot = 0.0, l_ssq = 0.0, l_pk = 0.0;
    for (uint32_t i = 0u; i < k; i++) {
        float w = mst[i].w;
        death_out[i] = w;
        if (edges_out != NULL) {
            edges_out[i * 2u + 0u] = mst[i].u;
            edges_out[i * 2u + 1u] = mst[i].v;
        }
        double dw = (double)w;
        tot += dw;
        l_ssq += dw * dw;
        if (dw > l_pk) l_pk = dw;
    }
    for (uint32_t i = k; i < n - 1u; i++) {
        death_out[i] = 0.0f;
        if (edges_out != NULL) {
            edges_out[i * 2u + 0u] = 0u;
            edges_out[i * 2u + 1u] = 0u;
        }
    }
    *beta0_out = beta0;
    if (total_pers_out != NULL) {
        float tot_f = (float)tot;
        if (!isfinite(tot_f)) {
            tda_scratch_free(buf, sl_buf);
            return BM_ERR_RANGE;
        }
        *total_pers_out = tot_f;
    }
    *sum_pers += tot;
    *ssq += l_ssq;
    if (l_pk > *peak) *peak = l_pk;

    tda_scratch_free(buf, sl_buf);
    return BM_OK;
}

static bm_status h0_solve_edges_one(const uint32_t *euv, const float *ew,
                                    uint32_t n, uint32_t m, int use_rad,
                                    float max_rad, float *death_out,
                                    uint32_t *beta0_out, float *total_pers_out,
                                    uint32_t *edges_out, double *sum_pers,
                                    double *ssq, double *peak)
{
    uint32_t flags = 0u;
    for (uint32_t e = 0u; e < m; e++) {
        float w = ew[e];
        uint32_t u = euv[e * 2u + 0u];
        uint32_t v = euv[e * 2u + 1u];
        if (!isfinite(w)) flags |= TDA_ST_NONFINITE;
        else if (w < 0.0f) flags |= TDA_ST_RANGE;
        if (u >= n || v >= n) flags |= TDA_ST_RANGE;
    }
    if (flags != 0u) return flags_to_status(flags);

    int sl_buf = -1;
    size_t need_bytes =
        (size_t)m * sizeof(h0_edge_rec) + (size_t)n * sizeof(uint32_t) + 64u;
    uint8_t *buf = (uint8_t *)tda_scratch_alloc(need_bytes, &sl_buf);
    if (buf == NULL) return BM_ERR_MEMORY;

    h0_edge_rec *recs = (h0_edge_rec *)buf;
    uint32_t *par = (uint32_t *)(recs + m);

    uint32_t kept = 0u;
    for (uint32_t e = 0u; e < m; e++) {
        uint32_t u = euv[e * 2u + 0u];
        uint32_t v = euv[e * 2u + 1u];
        float w = ew[e];
        if (u == v) continue;
        if (use_rad && w > max_rad) continue;
        recs[kept].w = w;
        recs[kept].u = u < v ? u : v;
        recs[kept].v = u < v ? v : u;
        kept++;
    }
    if (kept > 1u) qsort(recs, kept, sizeof(h0_edge_rec), cmp_h0_edge);

    for (uint32_t i = 0u; i < n; i++) par[i] = i;
    uint32_t k = 0u;
    double tot = 0.0, l_ssq = 0.0, l_pk = 0.0;
    for (uint32_t i = 0u; i < kept && k < n - 1u; i++) {
        uint32_t ru = uf_find(par, recs[i].u);
        uint32_t rv = uf_find(par, recs[i].v);
        if (ru == rv) continue;
        if (ru < rv) par[rv] = ru;
        else par[ru] = rv;
        float w = recs[i].w;
        death_out[k] = w;
        if (edges_out != NULL) {
            edges_out[k * 2u + 0u] = recs[i].u;
            edges_out[k * 2u + 1u] = recs[i].v;
        }
        double dw = (double)w;
        tot += dw;
        l_ssq += dw * dw;
        if (dw > l_pk) l_pk = dw;
        k++;
    }
    for (uint32_t i = k; i < n - 1u; i++) {
        death_out[i] = 0.0f;
        if (edges_out != NULL) {
            edges_out[i * 2u + 0u] = 0u;
            edges_out[i * 2u + 1u] = 0u;
        }
    }
    *beta0_out = n - k;
    if (total_pers_out != NULL) {
        float tot_f = (float)tot;
        if (!isfinite(tot_f)) {
            tda_scratch_free(buf, sl_buf);
            return BM_ERR_RANGE;
        }
        *total_pers_out = tot_f;
    }
    *sum_pers += tot;
    *ssq += l_ssq;
    if (l_pk > *peak) *peak = l_pk;

    tda_scratch_free(buf, sl_buf);
    return BM_OK;
}

typedef struct h0_worker_ctx {
    const float *points;
    const uint32_t *edge_uv;
    const float *edge_w;
    float *death_out;
    uint32_t *beta0_out;
    float *total_pers_out;
    uint32_t *edges_out;
    const bm_tda_h0_params *p;
    uint32_t b0;
    uint32_t b1;
    uint32_t n_threads;
    _Atomic uint32_t err_flags;
    _Atomic uint32_t oom_flag;
    double th_pers[BM_SME_MAX_THREADS];
    double th_ssq[BM_SME_MAX_THREADS];
    double th_peak[BM_SME_MAX_THREADS];
    uint32_t th_beta0[BM_SME_MAX_THREADS];
    uint32_t th_bars[BM_SME_MAX_THREADS];
} h0_worker_ctx;

static void h0_worker(void *vctx, uint32_t tid)
{
    h0_worker_ctx *c = (h0_worker_ctx *)vctx;
    const bm_tda_h0_params *p = c->p;
    const uint32_t n = p->n_points;
    const uint32_t nm1 = n - 1u;
    double sp = 0.0, ssq = 0.0, pk = 0.0;
    uint32_t sb0 = 0u, sbars = 0u;

    for (uint32_t b = c->b0 + tid; b < c->b1; b += c->n_threads) {
        bm_status st;
        if (p->input_kind == BM_TDA_H0_POINTS) {
            st = h0_solve_points_one(
                c->points + (size_t)b * n * p->dim, n, p->dim,
                (int)p->use_max_radius, p->max_radius,
                c->death_out + (size_t)b * nm1, c->beta0_out + b,
                c->total_pers_out != NULL ? (c->total_pers_out + b) : NULL,
                c->edges_out != NULL ? (c->edges_out + (size_t)b * nm1 * 2u)
                                     : NULL,
                &sp, &ssq, &pk);
        } else {
            st = h0_solve_edges_one(
                c->edge_uv + (size_t)b * p->n_edges * 2u,
                c->edge_w + (size_t)b * p->n_edges, n, p->n_edges,
                (int)p->use_max_radius, p->max_radius,
                c->death_out + (size_t)b * nm1, c->beta0_out + b,
                c->total_pers_out != NULL ? (c->total_pers_out + b) : NULL,
                c->edges_out != NULL ? (c->edges_out + (size_t)b * nm1 * 2u)
                                     : NULL,
                &sp, &ssq, &pk);
        }
        if (st == BM_ERR_MEMORY) {
            atomic_store_explicit(&c->oom_flag, 1u, memory_order_relaxed);
        } else if (st == BM_ERR_NONFINITE) {
            atomic_fetch_or_explicit(&c->err_flags, TDA_ST_NONFINITE,
                                     memory_order_relaxed);
        } else if (st == BM_ERR_RANGE) {
            atomic_fetch_or_explicit(&c->err_flags, TDA_ST_RANGE,
                                     memory_order_relaxed);
        } else {
            uint32_t b0v = c->beta0_out[b];
            sb0 += b0v;
            sbars += n - b0v;
        }
    }
    c->th_pers[tid] = sp;
    c->th_ssq[tid] = ssq;
    c->th_peak[tid] = pk;
    c->th_beta0[tid] = sb0;
    c->th_bars[tid] = sbars;
}

TDA_HIDDEN bm_status bm_tda_cpu_h0_range(
    const float *points, const uint32_t *edge_uv, const float *edge_w,
    float *death_out, uint32_t *beta0_out, float *total_pers_out,
    uint32_t *edges_out, const bm_tda_h0_params *params, uint32_t b0,
    uint32_t b1, double *sum_pers_out, double *ssq_out, double *peak_out,
    uint32_t *tot_bars_out, uint32_t *tot_beta0_out)
{
    if (b1 <= b0) {
        if (sum_pers_out != NULL) *sum_pers_out = 0.0;
        if (ssq_out != NULL) *ssq_out = 0.0;
        if (peak_out != NULL) *peak_out = 0.0;
        if (tot_bars_out != NULL) *tot_bars_out = 0u;
        if (tot_beta0_out != NULL) *tot_beta0_out = 0u;
        return BM_OK;
    }
    uint32_t nt = resolve_threads(params->threads, b1 - b0, 1u);
    h0_worker_ctx w;
    memset(&w, 0, sizeof w);
    w.points = points;
    w.edge_uv = edge_uv;
    w.edge_w = edge_w;
    w.death_out = death_out;
    w.beta0_out = beta0_out;
    w.total_pers_out = total_pers_out;
    w.edges_out = edges_out;
    w.p = params;
    w.b0 = b0;
    w.b1 = b1;
    w.n_threads = nt;
    if (nt == 1u) h0_worker(&w, 0u);
    else bm_sme_pool_run(h0_worker, &w, nt);

    if (atomic_load_explicit(&w.oom_flag, memory_order_relaxed) != 0u) {
        return BM_ERR_MEMORY;
    }
    uint32_t ef = atomic_load_explicit(&w.err_flags, memory_order_relaxed);
    if (ef != 0u) return flags_to_status(ef);

    double sp = 0.0, ssq = 0.0, pk = 0.0;
    uint32_t sb0 = 0u, sbars = 0u;
    for (uint32_t t = 0u; t < nt; t++) {
        sp += w.th_pers[t];
        ssq += w.th_ssq[t];
        if (w.th_peak[t] > pk) pk = w.th_peak[t];
        sb0 += w.th_beta0[t];
        sbars += w.th_bars[t];
    }
    if (sum_pers_out != NULL) *sum_pers_out = sp;
    if (ssq_out != NULL) *ssq_out = ssq;
    if (peak_out != NULL) *peak_out = pk;
    if (tot_bars_out != NULL) *tot_bars_out = sbars;
    if (tot_beta0_out != NULL) *tot_beta0_out = sb0;
    return BM_OK;
}

bm_status bm_cpu_tda_h0_persistence_f32(
    const float *points, const uint32_t *edge_uv, const float *edge_w,
    float *death_out, uint32_t *beta0_out, float *total_pers_out,
    uint32_t *edges_out, const bm_tda_h0_params *params, bm_tda_info *info)
{
    bm_status st = bm_tda_h0_params_check(params);
    if (st != BM_OK) return st;
    if (death_out == NULL || beta0_out == NULL) return BM_ERR_ARG;
    if (params->input_kind == BM_TDA_H0_POINTS) {
        if (points == NULL) return BM_ERR_ARG;
    } else {
        if (edge_uv == NULL || edge_w == NULL) return BM_ERR_ARG;
    }

    const size_t B = params->batch;
    const size_t N = params->n_points;
    const size_t nm1 = N - 1u;
    tda_ptr_range outs[4] = {
        {death_out, B * nm1 * 4u},
        {beta0_out, B * 4u},
        {total_pers_out, total_pers_out != NULL ? B * 4u : 0u},
        {edges_out, edges_out != NULL ? B * nm1 * 8u : 0u},
    };
    tda_ptr_range ins[3] = {
        {points, params->input_kind == BM_TDA_H0_POINTS
                     ? B * N * params->dim * 4u
                     : 0u},
        {edge_uv, params->input_kind == BM_TDA_H0_EDGES
                      ? B * params->n_edges * 8u
                      : 0u},
        {edge_w, params->input_kind == BM_TDA_H0_EDGES
                     ? B * params->n_edges * 4u
                     : 0u},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;

    double sp = 0.0, ssq = 0.0, pk = 0.0;
    uint32_t tot_bars = 0u, tot_b0 = 0u;
    st = bm_tda_cpu_h0_range(points, edge_uv, edge_w, death_out, beta0_out,
                             total_pers_out, edges_out, params, 0u,
                             params->batch, &sp, &ssq, &pk, &tot_bars, &tot_b0);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->counts[0] = tot_bars;
        info->counts[1] = tot_b0;
        info->pair_counts[0] = tot_bars;
        info->total_value = sp;
        info->aux_value = pk;
        info->output_rms =
            sqrt(ssq / (double)((uint64_t)params->batch * (N - 1u)));
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 2. Vietoris-Rips Filtered Clique Complex & Combinatorial Boundary Assembly
// ---------------------------------------------------------------------------

typedef struct rips_edge_tmp {
    float diam;
    uint32_t i;
    uint32_t j;
    uint32_t orig_idx;
} rips_edge_tmp;

typedef struct rips_tri_tmp {
    float diam;
    uint64_t mac;
    uint32_t i, j, k;
    uint32_t e0, e1, e2;
} rips_tri_tmp;

static int cmp_rips_edge(const void *pa, const void *pb)
{
    const rips_edge_tmp *a = (const rips_edge_tmp *)pa;
    const rips_edge_tmp *b = (const rips_edge_tmp *)pb;
    if (a->diam < b->diam) return -1;
    if (a->diam > b->diam) return 1;
    // Macaulay order C(j, 2) + i is strictly increasing in (j, i)
    if (a->j < b->j) return -1;
    if (a->j > b->j) return 1;
    if (a->i < b->i) return -1;
    if (a->i > b->i) return 1;
    return 0;
}

static int cmp_rips_tri(const void *pa, const void *pb)
{
    const rips_tri_tmp *a = (const rips_tri_tmp *)pa;
    const rips_tri_tmp *b = (const rips_tri_tmp *)pb;
    if (a->diam < b->diam) return -1;
    if (a->diam > b->diam) return 1;
    if (a->mac < b->mac) return -1;
    if (a->mac > b->mac) return 1;
    return 0;
}

typedef struct rips_deg_ctx {
    const float *pts;
    uint32_t n;
    uint32_t dim;
    float rmax;
    float scale;
    uint32_t *deg;
    const uint32_t *row_off;
    uint32_t *csr_col;
    float *csr_dist;
    uint32_t *csr_src;
    uint32_t n_threads;
    int fill_mode;
    _Atomic uint32_t err_flags;
} rips_deg_ctx;

static void rips_deg_worker(void *vctx, uint32_t tid)
{
    rips_deg_ctx *c = (rips_deg_ctx *)vctx;
    const uint32_t n = c->n;
    const uint32_t dim = c->dim;
    const float rmax = c->rmax;
    const float sc = c->scale;

    for (uint32_t i = tid; i < n; i += c->n_threads) {
        const float *pi = c->pts + (size_t)i * dim;
        uint32_t cnt = 0u;
        uint32_t base = c->fill_mode ? c->row_off[i] : 0u;
        for (uint32_t j = i + 1u; j < n; j++) {
            float d = dist_nd_f32(pi, c->pts + (size_t)j * dim, dim, sc);
            if (!isfinite(d)) {
                atomic_fetch_or_explicit(&c->err_flags, TDA_ST_RANGE,
                                         memory_order_relaxed);
                return;
            }
            if (d <= rmax) {
                if (c->fill_mode) {
                    uint32_t pos = base + cnt;
                    c->csr_col[pos] = j;
                    c->csr_dist[pos] = d;
                    c->csr_src[pos] = i;
                }
                cnt++;
            }
        }
        if (!c->fill_mode) c->deg[i] = cnt;
    }
}

typedef struct rips_tri_ctx {
    const uint32_t *row_off;
    const uint32_t *csr_col;
    const float *csr_dist;
    const uint32_t *csr_src;
    const uint32_t *orig_to_sorted;
    uint32_t E;
    uint32_t *tri_deg;
    const uint32_t *tri_off;
    rips_tri_tmp *tris;
    uint32_t n_threads;
    int emit_mode;
} rips_tri_ctx;

static void rips_tri_worker(void *vctx, uint32_t tid)
{
    rips_tri_ctx *c = (rips_tri_ctx *)vctx;
    for (uint32_t e = tid; e < c->E; e += c->n_threads) {
        uint32_t i = c->csr_src[e];
        uint32_t j = c->csr_col[e];
        uint32_t pi = e + 1u;
        uint32_t pe = c->row_off[i + 1u];
        uint32_t pj = c->row_off[j];
        uint32_t qj = c->row_off[j + 1u];
        uint32_t cnt = 0u;
        uint32_t out_base = c->emit_mode ? c->tri_off[e] : 0u;
        float dij = c->csr_dist[e];
        uint32_t se_ij = c->emit_mode ? c->orig_to_sorted[e] : 0u;

        while (pi < pe && pj < qj) {
            uint32_t ci = c->csr_col[pi];
            uint32_t cj = c->csr_col[pj];
            if (ci == cj) {
                if (c->emit_mode) {
                    float dik = c->csr_dist[pi];
                    float djk = c->csr_dist[pj];
                    float dm = dij > dik ? dij : dik;
                    if (djk > dm) dm = djk;
                    uint32_t s0 = se_ij;
                    uint32_t s1 = c->orig_to_sorted[pi];
                    uint32_t s2 = c->orig_to_sorted[pj];
                    if (s0 > s1) { uint32_t t = s0; s0 = s1; s1 = t; }
                    if (s1 > s2) { uint32_t t = s1; s1 = s2; s2 = t; }
                    if (s0 > s1) { uint32_t t = s0; s0 = s1; s1 = t; }
                    rips_tri_tmp *tr = &c->tris[out_base + cnt];
                    tr->diam = dm;
                    tr->mac = bm_tda_macaulay_tri(i, j, ci);
                    tr->i = i;
                    tr->j = j;
                    tr->k = ci;
                    tr->e0 = s0;
                    tr->e1 = s1;
                    tr->e2 = s2;
                }
                cnt++;
                pi++;
                pj++;
            } else if (ci < cj) {
                pi++;
            } else {
                pj++;
            }
        }
        if (!c->emit_mode) c->tri_deg[e] = cnt;
    }
}

bm_status bm_cpu_tda_rips_build_f32(
    const float *points, uint32_t *counts_out, uint32_t *edge_bdy_out,
    float *edge_diam_out, uint64_t *edge_macaulay_out, uint32_t *tri_bdy_out,
    float *tri_diam_out, uint32_t *tri_verts_out, uint64_t *tri_macaulay_out,
    const bm_tda_rips_params *params, bm_tda_info *info)
{
    bm_status st = bm_tda_rips_params_check(params);
    if (st != BM_OK) return st;
    if (points == NULL || counts_out == NULL || edge_bdy_out == NULL ||
        edge_diam_out == NULL) {
        return BM_ERR_ARG;
    }
    if (params->max_tris > 0u && tri_bdy_out == NULL) return BM_ERR_ARG;
    if (params->max_tris == 0u &&
        (tri_bdy_out != NULL || tri_diam_out != NULL ||
         tri_verts_out != NULL || tri_macaulay_out != NULL)) {
        return BM_ERR_ARG;
    }

    const uint32_t N = params->n_points;
    const uint32_t D = params->dim;
    const size_t me = params->max_edges;
    const size_t mt = params->max_tris;
    tda_ptr_range outs[8] = {
        {counts_out, 12u},
        {edge_bdy_out, me * 8u},
        {edge_diam_out, me * 4u},
        {edge_macaulay_out, edge_macaulay_out != NULL ? me * 8u : 0u},
        {tri_bdy_out, mt > 0u ? mt * 12u : 0u},
        {tri_diam_out, tri_diam_out != NULL ? mt * 4u : 0u},
        {tri_verts_out, tri_verts_out != NULL ? mt * 12u : 0u},
        {tri_macaulay_out, tri_macaulay_out != NULL ? mt * 8u : 0u},
    };
    tda_ptr_range ins[1] = {{points, (size_t)N * D * 4u}};
    if (check_cpu_overlaps(outs, 8u, ins, 1u)) return BM_ERR_ARG;

    // Validate ALL coordinates first (strict NONFINITE > RANGE)
    float max_abs = 0.0f;
    for (size_t i = 0u; i < (size_t)N * D; i++) {
        float v = points[i];
        if (!isfinite(v)) return BM_ERR_NONFINITE;
        float av = fabsf(v);
        if (av > max_abs) max_abs = av;
    }
    const float scale =
        (max_abs > 1e12f || (max_abs > 0.0f && max_abs < 1e-12f)) ? max_abs
                                                                  : 0.0f;

    uint32_t nt = resolve_threads(params->threads, N, 16u);
    int sl_off = -1;
    uint32_t *deg_and_off = (uint32_t *)tda_scratch_alloc(
        (size_t)(2u * N + 2u) * sizeof(uint32_t), &sl_off);
    if (deg_and_off == NULL) return BM_ERR_MEMORY;
    uint32_t *deg = deg_and_off;
    uint32_t *row_off = deg_and_off + N;

    rips_deg_ctx dc;
    memset(&dc, 0, sizeof dc);
    dc.pts = points;
    dc.n = N;
    dc.dim = D;
    dc.rmax = params->max_radius;
    dc.scale = scale;
    dc.deg = deg;
    dc.n_threads = nt;
    dc.fill_mode = 0;
    if (nt == 1u) rips_deg_worker(&dc, 0u);
    else bm_sme_pool_run(rips_deg_worker, &dc, nt);

    uint32_t ef = atomic_load_explicit(&dc.err_flags, memory_order_relaxed);
    if (ef != 0u) {
        tda_scratch_free(deg_and_off, sl_off);
        return flags_to_status(ef);
    }

    uint64_t E64 = 0ull;
    for (uint32_t i = 0u; i < N; i++) {
        row_off[i] = (uint32_t)E64;
        E64 += (uint64_t)deg[i];
    }
    if (E64 > (uint64_t)params->max_edges) {
        tda_scratch_free(deg_and_off, sl_off);
        return BM_ERR_RANGE;
    }
    const uint32_t E = (uint32_t)E64;
    row_off[N] = E;

    uint32_t F = 0u;
    double sum_d = 0.0, ssq = 0.0, pk = 0.0;

    if (E > 0u) {
        int sl_csr = -1;
        size_t csr_bytes = (size_t)E * (sizeof(uint32_t) * 3u + sizeof(float) +
                                        sizeof(rips_edge_tmp)) +
                           64u;
        uint8_t *csr_mem = (uint8_t *)tda_scratch_alloc(csr_bytes, &sl_csr);
        if (csr_mem == NULL) {
            tda_scratch_free(deg_and_off, sl_off);
            return BM_ERR_MEMORY;
        }
        uint32_t *csr_col = (uint32_t *)csr_mem;
        uint32_t *csr_src = csr_col + E;
        uint32_t *orig_to_sorted = csr_src + E;
        float *csr_dist = (float *)(orig_to_sorted + E);
        rips_edge_tmp *etmp = (rips_edge_tmp *)(csr_dist + E);

        dc.row_off = row_off;
        dc.csr_col = csr_col;
        dc.csr_dist = csr_dist;
        dc.csr_src = csr_src;
        dc.fill_mode = 1;
        if (nt == 1u) rips_deg_worker(&dc, 0u);
        else bm_sme_pool_run(rips_deg_worker, &dc, nt);

        for (uint32_t e = 0u; e < E; e++) {
            etmp[e].diam = csr_dist[e];
            etmp[e].i = csr_src[e];
            etmp[e].j = csr_col[e];
            etmp[e].orig_idx = e;
        }
        if (E > 1u) qsort(etmp, E, sizeof(rips_edge_tmp), cmp_rips_edge);

        for (uint32_t s = 0u; s < E; s++) {
            orig_to_sorted[etmp[s].orig_idx] = s;
            edge_bdy_out[s * 2u + 0u] = etmp[s].i;
            edge_bdy_out[s * 2u + 1u] = etmp[s].j;
            edge_diam_out[s] = etmp[s].diam;
            if (edge_macaulay_out != NULL) {
                edge_macaulay_out[s] =
                    bm_tda_macaulay_edge(etmp[s].i, etmp[s].j);
            }
            double d = (double)etmp[s].diam;
            sum_d += d;
            ssq += d * d;
            if (d > pk) pk = d;
        }

        if (params->max_tris > 0u) {
            int sl_tdeg = -1;
            uint32_t *tdeg_buf = (uint32_t *)tda_scratch_alloc(
                (size_t)(2u * E + 2u) * sizeof(uint32_t), &sl_tdeg);
            if (tdeg_buf == NULL) {
                tda_scratch_free(csr_mem, sl_csr);
                tda_scratch_free(deg_and_off, sl_off);
                return BM_ERR_MEMORY;
            }
            uint32_t *tri_deg = tdeg_buf;
            uint32_t *tri_off = tdeg_buf + E;
            uint32_t ntt = resolve_threads(params->threads, E, 32u);

            rips_tri_ctx tc;
            memset(&tc, 0, sizeof tc);
            tc.row_off = row_off;
            tc.csr_col = csr_col;
            tc.csr_dist = csr_dist;
            tc.csr_src = csr_src;
            tc.orig_to_sorted = orig_to_sorted;
            tc.E = E;
            tc.tri_deg = tri_deg;
            tc.n_threads = ntt;
            tc.emit_mode = 0;
            if (ntt == 1u) rips_tri_worker(&tc, 0u);
            else bm_sme_pool_run(rips_tri_worker, &tc, ntt);

            uint64_t F64 = 0ull;
            for (uint32_t e = 0u; e < E; e++) {
                tri_off[e] = (uint32_t)F64;
                F64 += (uint64_t)tri_deg[e];
            }
            if (F64 > (uint64_t)params->max_tris) {
                tda_scratch_free(tdeg_buf, sl_tdeg);
                tda_scratch_free(csr_mem, sl_csr);
                tda_scratch_free(deg_and_off, sl_off);
                return BM_ERR_RANGE;
            }
            F = (uint32_t)F64;
            tri_off[E] = F;

            if (F > 0u) {
                int sl_tri = -1;
                rips_tri_tmp *tris = (rips_tri_tmp *)tda_scratch_alloc(
                    (size_t)F * sizeof(rips_tri_tmp), &sl_tri);
                if (tris == NULL) {
                    tda_scratch_free(tdeg_buf, sl_tdeg);
                    tda_scratch_free(csr_mem, sl_csr);
                    tda_scratch_free(deg_and_off, sl_off);
                    return BM_ERR_MEMORY;
                }
                tc.tri_off = tri_off;
                tc.tris = tris;
                tc.emit_mode = 1;
                if (ntt == 1u) rips_tri_worker(&tc, 0u);
                else bm_sme_pool_run(rips_tri_worker, &tc, ntt);

                if (F > 1u) qsort(tris, F, sizeof(rips_tri_tmp), cmp_rips_tri);

                for (uint32_t t = 0u; t < F; t++) {
                    tri_bdy_out[t * 3u + 0u] = tris[t].e0;
                    tri_bdy_out[t * 3u + 1u] = tris[t].e1;
                    tri_bdy_out[t * 3u + 2u] = tris[t].e2;
                    if (tri_diam_out != NULL) tri_diam_out[t] = tris[t].diam;
                    if (tri_verts_out != NULL) {
                        tri_verts_out[t * 3u + 0u] = tris[t].i;
                        tri_verts_out[t * 3u + 1u] = tris[t].j;
                        tri_verts_out[t * 3u + 2u] = tris[t].k;
                    }
                    if (tri_macaulay_out != NULL) {
                        tri_macaulay_out[t] = tris[t].mac;
                    }
                }
                tda_scratch_free(tris, sl_tri);
            }
            tda_scratch_free(tdeg_buf, sl_tdeg);
        }
        tda_scratch_free(csr_mem, sl_csr);
    }

    tda_scratch_free(deg_and_off, sl_off);

    counts_out[0] = N;
    counts_out[1] = E;
    counts_out[2] = F;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = N;
        info->counts[0] = N;
        info->counts[1] = E;
        info->counts[2] = F;
        info->total_value = sum_d;
        info->aux_value = (double)((int64_t)N - (int64_t)E + (int64_t)F);
        info->output_rms = E > 0u ? sqrt(ssq / (double)E) : 0.0;
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 3. Ripser-Style Apparent-Pairs & Clearing F2 Persistent Homology Reduction
// ---------------------------------------------------------------------------

// Sparse sorted F2 column XOR: out = a ^ b (both strictly ascending)
static uint32_t f2_xor_sorted(const uint32_t *a, uint32_t na,
                              const uint32_t *b, uint32_t nb, uint32_t *out)
{
    uint32_t ia = 0u, ib = 0u, k = 0u;
    while (ia < na && ib < nb) {
        uint32_t va = a[ia], vb = b[ib];
        if (va < vb) {
            out[k++] = va;
            ia++;
        } else if (vb < va) {
            out[k++] = vb;
            ib++;
        } else {
            ia++;
            ib++;
        }
    }
    while (ia < na) out[k++] = a[ia++];
    while (ib < nb) out[k++] = b[ib++];
    return k;
}

typedef struct ph_col_store {
    uint32_t *arena;
    size_t used;
    size_t cap;
    uint32_t *off;
    uint32_t *len;
} ph_col_store;

static int ph_store_init(ph_col_store *s, uint32_t ncols, size_t init_cap)
{
    memset(s, 0, sizeof *s);
    if (init_cap < 256u) init_cap = 256u;
    s->arena = (uint32_t *)malloc(init_cap * sizeof(uint32_t));
    s->off = (uint32_t *)calloc(ncols > 0u ? ncols : 1u, sizeof(uint32_t));
    s->len = (uint32_t *)calloc(ncols > 0u ? ncols : 1u, sizeof(uint32_t));
    if (s->arena == NULL || s->off == NULL || s->len == NULL) {
        free(s->arena);
        free(s->off);
        free(s->len);
        memset(s, 0, sizeof *s);
        return 0;
    }
    s->cap = init_cap;
    return 1;
}

static void ph_store_free(ph_col_store *s)
{
    free(s->arena);
    free(s->off);
    free(s->len);
    memset(s, 0, sizeof *s);
}

static int ph_store_push(ph_col_store *s, uint32_t col, const uint32_t *data,
                         uint32_t n)
{
    if (n == 0u) {
        s->off[col] = 0u;
        s->len[col] = 0u;
        return 1;
    }
    if (s->used + n > s->cap) {
        size_t ncap = s->cap * 2u;
        while (ncap < s->used + n) ncap *= 2u;
        if (ncap > (size_t)UINT32_MAX) return 0;
        uint32_t *na =
            (uint32_t *)realloc(s->arena, ncap * sizeof(uint32_t));
        if (na == NULL) return 0;
        s->arena = na;
        s->cap = ncap;
    }
    s->off[col] = (uint32_t)s->used;
    s->len[col] = n;
    memcpy(s->arena + s->used, data, n * sizeof(uint32_t));
    s->used += n;
    return 1;
}

// Reduce an F2 coboundary matrix d^k = d_{k+1}^perp (columns u = (n_rows-1)-r,
// rows v = (n_cols-1)-f) via Ripser bottom-up clearing, Bauer apparent-pair
// detection, and sparse left-to-right column elimination.
static bm_status ph_reduce_dim_cpu(const uint32_t *bdy, uint32_t n_rows,
                                   uint32_t n_cols, uint32_t k_bdy,
                                   const uint8_t *cleared_rows_in,
                                   uint8_t *cleared_cols_out,
                                   uint32_t *pairs_out, uint32_t max_pairs,
                                   uint32_t *n_pairs_out,
                                   uint32_t *n_apparent_out,
                                   uint32_t *n_cleared_out)
{
    *n_pairs_out = 0u;
    if (n_cols == 0u || n_rows == 0u) return BM_OK;

    uint32_t *max_face = (uint32_t *)malloc((size_t)n_cols * sizeof(uint32_t));
    uint32_t *min_cof = (uint32_t *)malloc((size_t)n_rows * sizeof(uint32_t));
    uint32_t *deg_u = (uint32_t *)calloc(n_rows, sizeof(uint32_t));
    uint32_t *piv_of_row = (uint32_t *)malloc((size_t)n_cols * sizeof(uint32_t));
    uint32_t *pair_of_col = (uint32_t *)malloc((size_t)n_cols * sizeof(uint32_t));
    if (max_face == NULL || min_cof == NULL || deg_u == NULL ||
        piv_of_row == NULL || pair_of_col == NULL) {
        free(max_face);
        free(min_cof);
        free(deg_u);
        free(piv_of_row);
        free(pair_of_col);
        return BM_ERR_MEMORY;
    }

    for (uint32_t r = 0u; r < n_rows; r++) min_cof[r] = TDA_NONE;
    for (uint32_t c = 0u; c < n_cols; c++) {
        piv_of_row[c] = TDA_NONE;
        pair_of_col[c] = TDA_NONE;
    }

    // Track max facet per cofacet & min cofacet + coboundary degree per facet
    size_t nnz = 0u;
    for (uint32_t c = 0u; c < n_cols; c++) {
        uint32_t rmax = 0u;
        for (uint32_t j = 0u; j < k_bdy; j++) {
            uint32_t r = bdy[(size_t)c * k_bdy + j];
            if (r > rmax) rmax = r;
            if (min_cof[r] == TDA_NONE) min_cof[r] = c;
            if (cleared_rows_in == NULL || !cleared_rows_in[r]) {
                deg_u[(n_rows - 1u) - r]++;
                nnz++;
            }
        }
        max_face[c] = rmax;
    }

    ph_col_store store;
    if (!ph_store_init(&store, n_rows, nnz + (size_t)n_cols * 2u + 256u)) {
        free(max_face);
        free(min_cof);
        free(deg_u);
        free(piv_of_row);
        free(pair_of_col);
        return BM_ERR_MEMORY;
    }

    uint32_t *csr_cur = (uint32_t *)malloc((size_t)n_rows * sizeof(uint32_t));
    if (csr_cur == NULL) {
        ph_store_free(&store);
        free(max_face);
        free(min_cof);
        free(deg_u);
        free(piv_of_row);
        free(pair_of_col);
        return BM_ERR_MEMORY;
    }

    size_t head = 0u;
    for (uint32_t u = 0u; u < n_rows; u++) {
        store.off[u] = (uint32_t)head;
        store.len[u] = deg_u[u];
        csr_cur[u] = (uint32_t)head;
        head += deg_u[u];
    }
    store.used = head;
    for (uint32_t c = 0u; c < n_cols; c++) {
        uint32_t v = (n_cols - 1u) - c;
        for (uint32_t j = 0u; j < k_bdy; j++) {
            uint32_t r = bdy[(size_t)c * k_bdy + j];
            if (cleared_rows_in == NULL || !cleared_rows_in[r]) {
                uint32_t u = (n_rows - 1u) - r;
                store.arena[csr_cur[u]++] = v;
            }
        }
    }
    free(csr_cur);
    free(deg_u);

    // Reverse each column in-place (inserted in ascending c => descending v -> ascending v)
    // and commit exact Bauer apparent pairs
    uint32_t n_app = 0u, n_clr = 0u, n_pairs = 0u;
    for (uint32_t u = 0u; u < n_rows; u++) {
        uint32_t r = (n_rows - 1u) - u;
        if (cleared_rows_in != NULL && cleared_rows_in[r]) {
            n_clr++;
            continue;
        }
        uint32_t len = store.len[u];
        if (len == 0u) continue;
        uint32_t off = store.off[u];
        for (uint32_t a = 0u, b = len - 1u; a < b; a++, b--) {
            uint32_t t = store.arena[off + a];
            store.arena[off + a] = store.arena[off + b];
            store.arena[off + b] = t;
        }
        uint32_t f = min_cof[r];
        if (f != TDA_NONE && max_face[f] == r) {
            uint32_t v = (n_cols - 1u) - f;
            piv_of_row[v] = u;
            pair_of_col[f] = r;
            if (cleared_cols_out != NULL) cleared_cols_out[f] = 1u;
            n_app++;
            n_pairs++;
        }
    }

    size_t work_cap = 256u;
    uint32_t *cur = (uint32_t *)malloc(work_cap * sizeof(uint32_t));
    uint32_t *nxt = (uint32_t *)malloc(work_cap * sizeof(uint32_t));
    if (cur == NULL || nxt == NULL) {
        free(cur);
        free(nxt);
        ph_store_free(&store);
        free(max_face);
        free(min_cof);
        free(piv_of_row);
        free(pair_of_col);
        return BM_ERR_MEMORY;
    }

    bm_status status = BM_OK;
    for (uint32_t u = 0u; u < n_rows; u++) {
        uint32_t len = store.len[u];
        if (len == 0u) continue;
        uint32_t off = store.off[u];
        uint32_t low0 = store.arena[off + len - 1u];
        if (piv_of_row[low0] == u) continue;

        if ((size_t)len > work_cap) {
            size_t ncap = work_cap * 2u;
            while (ncap < (size_t)len) ncap *= 2u;
            uint32_t *nc = (uint32_t *)realloc(cur, ncap * sizeof(uint32_t));
            uint32_t *nn = (uint32_t *)realloc(nxt, ncap * sizeof(uint32_t));
            if (nc == NULL || nn == NULL) {
                if (nc != NULL) cur = nc;
                if (nn != NULL) nxt = nn;
                status = BM_ERR_MEMORY;
                break;
            }
            cur = nc;
            nxt = nn;
            work_cap = ncap;
        }
        uint32_t cur_n = len;
        memcpy(cur, store.arena + off, (size_t)len * sizeof(uint32_t));

        while (cur_n > 0u) {
            uint32_t low = cur[cur_n - 1u];
            uint32_t p = piv_of_row[low];
            if (p == TDA_NONE) {
                piv_of_row[low] = u;
                uint32_t orig_r = (n_rows - 1u) - u;
                uint32_t orig_f = (n_cols - 1u) - low;
                pair_of_col[orig_f] = orig_r;
                if (cleared_cols_out != NULL) cleared_cols_out[orig_f] = 1u;
                if (!ph_store_push(&store, u, cur, cur_n)) {
                    status = BM_ERR_MEMORY;
                }
                n_pairs++;
                break;
            }
            const uint32_t *p_ptr = store.arena + store.off[p];
            uint32_t p_n = store.len[p];
            if ((size_t)cur_n + p_n > work_cap) {
                size_t ncap = work_cap * 2u;
                while (ncap < (size_t)cur_n + p_n) ncap *= 2u;
                uint32_t *nc = (uint32_t *)realloc(cur, ncap * sizeof(uint32_t));
                uint32_t *nn = (uint32_t *)realloc(nxt, ncap * sizeof(uint32_t));
                if (nc == NULL || nn == NULL) {
                    if (nc != NULL) cur = nc;
                    if (nn != NULL) nxt = nn;
                    status = BM_ERR_MEMORY;
                    break;
                }
                cur = nc;
                nxt = nn;
                work_cap = ncap;
            }
            cur_n = f2_xor_sorted(cur, cur_n, p_ptr, p_n, nxt);
            uint32_t *tmp = cur;
            cur = nxt;
            nxt = tmp;
        }
        if (cur_n == 0u) store.len[u] = 0u;
        if (status != BM_OK) break;
    }

    if (status == BM_OK) {
        if (pairs_out != NULL && n_pairs > max_pairs) {
            status = BM_ERR_RANGE;
        } else if (pairs_out != NULL) {
            uint32_t w = 0u;
            for (uint32_t c = 0u; c < n_cols; c++) {
                if (pair_of_col[c] != TDA_NONE) {
                    pairs_out[w * 2u + 0u] = pair_of_col[c];
                    pairs_out[w * 2u + 1u] = c;
                    w++;
                }
            }
        }
    }

    *n_pairs_out = n_pairs;
    *n_apparent_out += n_app;
    *n_cleared_out += n_clr;

    free(cur);
    free(nxt);
    ph_store_free(&store);
    free(max_face);
    free(min_cof);
    free(piv_of_row);
    free(pair_of_col);
    return status;
}

bm_status bm_cpu_tda_ph_reduce_u32(
    const uint32_t *edge_bdy, const uint32_t *tri_bdy, const uint32_t *tet_bdy,
    uint32_t *betti_out, uint32_t *pair_counts_out, uint32_t *h0_pairs_out,
    uint32_t *h1_pairs_out, uint32_t *h2_pairs_out,
    const bm_tda_ph_params *params, bm_tda_info *info)
{
    bm_status st = bm_tda_ph_params_check(params);
    if (st != BM_OK) return st;
    if (betti_out == NULL || pair_counts_out == NULL) return BM_ERR_ARG;
    if (params->n_edges > 0u && edge_bdy == NULL) return BM_ERR_ARG;
    if (params->n_tris > 0u && tri_bdy == NULL) return BM_ERR_ARG;
    if (params->n_tets > 0u && tet_bdy == NULL) return BM_ERR_ARG;
    if (h0_pairs_out != NULL && params->max_h0_pairs == 0u) return BM_ERR_ARG;
    if (h1_pairs_out != NULL && params->max_h1_pairs == 0u) return BM_ERR_ARG;
    if (h2_pairs_out != NULL && params->max_h2_pairs == 0u) return BM_ERR_ARG;

    const uint32_t V = params->n_verts;
    const uint32_t E = params->n_edges;
    const uint32_t F = params->n_tris;
    const uint32_t T = params->n_tets;

    tda_ptr_range outs[5] = {
        {betti_out, 12u},
        {pair_counts_out, 12u},
        {h0_pairs_out, h0_pairs_out != NULL ? (size_t)params->max_h0_pairs * 8u : 0u},
        {h1_pairs_out, h1_pairs_out != NULL ? (size_t)params->max_h1_pairs * 8u : 0u},
        {h2_pairs_out, h2_pairs_out != NULL ? (size_t)params->max_h2_pairs * 8u : 0u},
    };
    tda_ptr_range ins[3] = {
        {edge_bdy, (size_t)E * 8u},
        {tri_bdy, (size_t)F * 12u},
        {tet_bdy, (size_t)T * 16u},
    };
    if (check_cpu_overlaps(outs, 5u, ins, 3u)) return BM_ERR_ARG;

    // Validate all boundary indices and distinctness
    for (uint32_t e = 0u; e < E; e++) {
        uint32_t u = edge_bdy[e * 2u + 0u];
        uint32_t v = edge_bdy[e * 2u + 1u];
        if (u >= V || v >= V || u == v) return BM_ERR_RANGE;
    }
    for (uint32_t t = 0u; t < F; t++) {
        uint32_t a = tri_bdy[t * 3u + 0u];
        uint32_t b = tri_bdy[t * 3u + 1u];
        uint32_t c = tri_bdy[t * 3u + 2u];
        if (a >= E || b >= E || c >= E || a == b || b == c || a == c) {
            return BM_ERR_RANGE;
        }
    }
    for (uint32_t q = 0u; q < T; q++) {
        uint32_t v[4];
        for (uint32_t j = 0u; j < 4u; j++) {
            v[j] = tet_bdy[q * 4u + j];
            if (v[j] >= F) return BM_ERR_RANGE;
        }
        for (uint32_t a = 0u; a < 4u; a++) {
            for (uint32_t b = a + 1u; b < 4u; b++) {
                if (v[a] == v[b]) return BM_ERR_RANGE;
            }
        }
    }

    uint8_t *cleared_tri = F > 0u ? (uint8_t *)calloc(F, 1u) : NULL;
    uint8_t *cleared_edge = E > 0u ? (uint8_t *)calloc(E, 1u) : NULL;
    if ((F > 0u && cleared_tri == NULL) || (E > 0u && cleared_edge == NULL)) {
        free(cleared_tri);
        free(cleared_edge);
        return BM_ERR_MEMORY;
    }

    uint32_t n_h0 = 0u, n_h1 = 0u, n_h2 = 0u;
    uint32_t n_app = 0u, n_clr = 0u;

    // 1. Reduce d_1 (H0) first via Elder-Rule Union-Find -> marks death edges in cleared_edge
    if (E > 0u) {
        uint32_t *par = (uint32_t *)malloc((size_t)V * sizeof(uint32_t));
        uint32_t *min_cof_v = (uint32_t *)malloc((size_t)V * sizeof(uint32_t));
        if (par == NULL || min_cof_v == NULL) {
            free(par);
            free(min_cof_v);
            free(cleared_tri);
            free(cleared_edge);
            return BM_ERR_MEMORY;
        }
        for (uint32_t v = 0u; v < V; v++) {
            par[v] = v;
            min_cof_v[v] = TDA_NONE;
        }
        for (uint32_t e = 0u; e < E; e++) {
            uint32_t u = edge_bdy[e * 2u + 0u];
            uint32_t v = edge_bdy[e * 2u + 1u];
            if (min_cof_v[u] == TDA_NONE) min_cof_v[u] = e;
            if (min_cof_v[v] == TDA_NONE) min_cof_v[v] = e;
        }
        for (uint32_t e = 0u; e < E; e++) {
            uint32_t u = edge_bdy[e * 2u + 0u];
            uint32_t v = edge_bdy[e * 2u + 1u];
            uint32_t vmax = u > v ? u : v;
            uint32_t ru = uf_find(par, u);
            uint32_t rv = uf_find(par, v);
            if (ru == rv) continue;
            uint32_t older = ru < rv ? ru : rv;
            uint32_t younger = ru < rv ? rv : ru;
            par[younger] = older;
            cleared_edge[e] = 1u;
            if (min_cof_v[vmax] == e) n_app++;
            if (h0_pairs_out != NULL) {
                if (n_h0 >= params->max_h0_pairs) {
                    free(par);
                    free(min_cof_v);
                    free(cleared_tri);
                    free(cleared_edge);
                    return BM_ERR_RANGE;
                }
                h0_pairs_out[n_h0 * 2u + 0u] = younger;
                h0_pairs_out[n_h0 * 2u + 1u] = e;
            }
            n_h0++;
        }
        free(par);
        free(min_cof_v);
    }

    // 2. Reduce d^1 = d_2^perp (H1 pairs), clearing death edges & marking H1 death triangles
    if (F > 0u) {
        st = ph_reduce_dim_cpu(tri_bdy, E, F, 3u, cleared_edge, cleared_tri,
                               h1_pairs_out, params->max_h1_pairs, &n_h1,
                               &n_app, &n_clr);
        if (st != BM_OK) {
            free(cleared_tri);
            free(cleared_edge);
            return st;
        }
    }

    // 3. Reduce d^2 = d_3^perp (H2 pairs), clearing H1 death triangles
    if (T > 0u) {
        st = ph_reduce_dim_cpu(tet_bdy, F, T, 4u, cleared_tri, NULL,
                               h2_pairs_out, params->max_h2_pairs, &n_h2,
                               &n_app, &n_clr);
        if (st != BM_OK) {
            free(cleared_tri);
            free(cleared_edge);
            return st;
        }
    }

    free(cleared_tri);
    free(cleared_edge);

    const uint32_t b0 = V - n_h0;
    const uint32_t b1 = (E - n_h0) - n_h1;
    const uint32_t b2 = (F - n_h1) - n_h2;
    const uint32_t b3 = T - n_h2;
    betti_out[0] = b0;
    betti_out[1] = b1;
    betti_out[2] = b2;
    pair_counts_out[0] = n_h0;
    pair_counts_out[1] = n_h1;
    pair_counts_out[2] = n_h2;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = V + E + F + T;
        info->counts[0] = b0;
        info->counts[1] = b1;
        info->counts[2] = b2;
        info->counts[3] = b3;
        info->pair_counts[0] = n_h0;
        info->pair_counts[1] = n_h1;
        info->pair_counts[2] = n_h2;
        info->apparent_pairs = n_app;
        info->cleared_cols = n_clr;
        info->aux_value = (double)((int64_t)b0 - (int64_t)b1 + (int64_t)b2 -
                                   (int64_t)b3);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 4. 2D & 3D Cubical Lower-Star Discrete Morse Persistence
//    Exact Robins-Wood-Sheppard (2011) ProcessLowerStars + Morse Gradients
// ---------------------------------------------------------------------------

// Local 27-cell encoding: m = (sz+1)*9 + (sy+1)*3 + (sx+1) for sx,sy,sz in {-1,0,1}
static const int8_t k_m_dx[27] = {
    -1, 0, 1, -1, 0, 1, -1, 0, 1,
    -1, 0, 1, -1, 0, 1, -1, 0, 1,
    -1, 0, 1, -1, 0, 1, -1, 0, 1};
static const int8_t k_m_dy[27] = {
    -1, -1, -1, 0, 0, 0, 1, 1, 1,
    -1, -1, -1, 0, 0, 0, 1, 1, 1,
    -1, -1, -1, 0, 0, 0, 1, 1, 1};
static const int8_t k_m_dz[27] = {
    -1, -1, -1, -1, -1, -1, -1, -1, -1,
     0,  0,  0,  0,  0,  0,  0,  0,  0,
     1,  1,  1,  1,  1,  1,  1,  1,  1};
static const uint8_t k_m_dim[27] = {
    3, 2, 3, 2, 1, 2, 3, 2, 3,
    2, 1, 2, 1, 0, 1, 2, 1, 2,
    3, 2, 3, 2, 1, 2, 3, 2, 3};

// Canonical 6 axis directions: 0=-x, 1=+x, 2=-y, 3=+y, 4=-z, 5=+z
static const uint8_t k_dir_to_m[6] = {12u, 14u, 10u, 16u, 4u, 22u};

static inline uint32_t local_m(int sx, int sy, int sz)
{
    return (uint32_t)((sz + 1) * 9 + (sy + 1) * 3 + (sx + 1));
}

// Compute exact facets of cell m inside L(x) (zeroing one nonzero coord)
static inline uint32_t cell_facets_mask(uint32_t m)
{
    int sx = k_m_dx[m], sy = k_m_dy[m], sz = k_m_dz[m];
    uint32_t fm = 0u;
    if (sx != 0) fm |= 1u << local_m(0, sy, sz);
    if (sy != 0) fm |= 1u << local_m(sx, 0, sz);
    if (sz != 0) fm |= 1u << local_m(sx, sy, 0);
    return fm;
}

// Compute exact cofacets of cell m inside L(x) (setting one zero coord to +/-1)
static inline uint32_t cell_cofacets_mask(uint32_t m)
{
    int sx = k_m_dx[m], sy = k_m_dy[m], sz = k_m_dz[m];
    uint32_t cm = 0u;
    if (sx == 0) {
        cm |= 1u << local_m(-1, sy, sz);
        cm |= 1u << local_m(1, sy, sz);
    }
    if (sy == 0) {
        cm |= 1u << local_m(sx, -1, sz);
        cm |= 1u << local_m(sx, 1, sz);
    }
    if (sz == 0) {
        cm |= 1u << local_m(sx, sy, -1);
        cm |= 1u << local_m(sx, sy, 1);
    }
    return cm;
}

static inline uint32_t m_to_dir6(uint32_t m)
{
    switch (m) {
    case 12u: return 0u;
    case 14u: return 1u;
    case 10u: return 2u;
    case 16u: return 3u;
    case 4u: return 4u;
    case 22u: return 5u;
    default: return 6u;
    }
}

typedef struct cub_crit_rec {
    float val;
    uint32_t vid;
    uint32_t x, y, z;
    uint8_t m;
} cub_crit_rec;

typedef struct cub_pair_f32 {
    float b;
    float d;
} cub_pair_f32;

static int cmp_cub_pair_f32(const void *pa, const void *pb)
{
    const cub_pair_f32 *a = (const cub_pair_f32 *)pa;
    const cub_pair_f32 *b = (const cub_pair_f32 *)pb;
    if (a->d < b->d) return -1;
    if (a->d > b->d) return 1;
    if (a->b < b->b) return -1;
    if (a->b > b->b) return 1;
    return 0;
}

static int cmp_cub_crit_asc(const void *pa, const void *pb)
{
    const cub_crit_rec *a = (const cub_crit_rec *)pa;
    const cub_crit_rec *b = (const cub_crit_rec *)pb;
    if (a->val < b->val) return -1;
    if (a->val > b->val) return 1;
    if (a->vid < b->vid) return -1;
    if (a->vid > b->vid) return 1;
    return (int)a->m - (int)b->m;
}

static int cmp_cub_crit_desc(const void *pa, const void *pb)
{
    return cmp_cub_crit_asc(pb, pa);
}

static inline uint32_t edge1_id(uint32_t x, uint32_t y, uint32_t z, uint32_t ax,
                                uint32_t nx, uint32_t ny)
{
    return (((z * ny + y) * nx + x) * 3u) + ax;
}

static inline uint32_t face2_id(uint32_t x, uint32_t y, uint32_t z, uint32_t nax,
                                uint32_t nx, uint32_t ny)
{
    return (((z * ny + y) * nx + x) * 3u) + nax;
}

// Convert local 1-cell m at vertex (x,y,z) to global edge1_id
static inline uint32_t local_edge1_id(uint32_t x, uint32_t y, uint32_t z,
                                      uint32_t m, uint32_t nx, uint32_t ny)
{
    int sx = k_m_dx[m], sy = k_m_dy[m], sz = k_m_dz[m];
    uint32_t ex = sx < 0 ? x - 1u : x;
    uint32_t ey = sy < 0 ? y - 1u : y;
    uint32_t ez = sz < 0 ? z - 1u : z;
    uint32_t ax = sx != 0 ? 0u : (sy != 0 ? 1u : 2u);
    return edge1_id(ex, ey, ez, ax, nx, ny);
}

// Convert local 2-cell m at vertex (x,y,z) to global face2_id (nax = missing axis)
static inline uint32_t local_face2_id(uint32_t x, uint32_t y, uint32_t z,
                                      uint32_t m, uint32_t nx, uint32_t ny)
{
    int sx = k_m_dx[m], sy = k_m_dy[m], sz = k_m_dz[m];
    uint32_t fx = sx < 0 ? x - 1u : x;
    uint32_t fy = sy < 0 ? y - 1u : y;
    uint32_t fz = sz < 0 ? z - 1u : z;
    uint32_t nax = sx == 0 ? 0u : (sy == 0 ? 1u : 2u);
    return face2_id(fx, fy, fz, nax, nx, ny);
}

// Exact Robins-Wood-Sheppard (2011) ProcessLowerStars at voxel (x, y, z).
// Outputs:
//   - crit_mask: 27-bit mask of critical cells in L(x)
//   - pair_of[27]: for paired cells, partner m in L(x); else 255
//   - steepest_dir: 0..5 for paired 0-cell, 6 for critical 0-cell
static void rws_process_lower_star(const float *field, uint32_t nx, uint32_t ny,
                                   uint32_t nz, uint32_t x, uint32_t y,
                                   uint32_t z, uint32_t *crit_mask_out,
                                   uint8_t pair_of[27],
                                   uint8_t *steepest_dir_out)
{
    const uint32_t plane = nx * ny;
    const uint32_t vid = z * plane + y * nx + x;
    const float fv = field[vid];

    uint32_t lower_nb = (1u << 13);
    float nb_f[27];
    uint32_t nb_id[27];
    nb_f[13] = fv;
    nb_id[13] = vid;

    for (uint32_t nb = 0u; nb < 27u; nb++) {
        pair_of[nb] = 255u;
        if (nb == 13u) continue;
        int ix = (int)x + k_m_dx[nb];
        int iy = (int)y + k_m_dy[nb];
        int iz = (int)z + k_m_dz[nb];
        if (ix < 0 || ix >= (int)nx || iy < 0 || iy >= (int)ny || iz < 0 ||
            iz >= (int)nz) {
            continue;
        }
        uint32_t nid = (uint32_t)iz * plane + (uint32_t)iy * nx + (uint32_t)ix;
        float nf = field[nid];
        nb_f[nb] = nf;
        nb_id[nb] = nid;
        if (nf < fv || (nf == fv && nid < vid)) {
            lower_nb |= (1u << nb);
        }
    }

    // Build exact L(x) membership mask
    uint32_t in_L = (1u << 13);
    for (uint32_t m = 0u; m < 27u; m++) {
        if (m == 13u) continue;
        int sx = k_m_dx[m], sy = k_m_dy[m], sz = k_m_dz[m];
        uint32_t req = (1u << m);
        if (sx != 0 && sy != 0) {
            req |= (1u << local_m(sx, 0, 0)) | (1u << local_m(0, sy, 0));
        }
        if (sx != 0 && sz != 0) {
            req |= (1u << local_m(sx, 0, 0)) | (1u << local_m(0, 0, sz));
        }
        if (sy != 0 && sz != 0) {
            req |= (1u << local_m(0, sy, 0)) | (1u << local_m(0, 0, sz));
        }
        if (sx != 0 && sy != 0 && sz != 0) {
            req |= (1u << local_m(sx, sy, 0)) | (1u << local_m(sx, 0, sz)) |
                   (1u << local_m(0, sy, sz));
        }
        if ((lower_nb & req) == req) in_L |= (1u << m);
    }

    // Fast path: local minimum (no lower 1-cells)
    const uint32_t edge_mask = (1u << 12) | (1u << 14) | (1u << 10) |
                               (1u << 16) | (1u << 4) | (1u << 22);
    uint32_t lower_edges = in_L & edge_mask;
    if (lower_edges == 0u) {
        *crit_mask_out = (1u << 13);
        *steepest_dir_out = 6u;
        return;
    }

    // Exact ranks rk[nb] in 0..25 under ascending g = (f, id)
    uint8_t rk[27];
    uint32_t nb_bits = lower_nb & ~(1u << 13);
    for (uint32_t tmp = nb_bits; tmp != 0u; tmp &= tmp - 1u) {
        uint32_t a = (uint32_t)__builtin_ctz(tmp);
        uint8_t r = 0u;
        for (uint32_t tmp2 = nb_bits; tmp2 != 0u; tmp2 &= tmp2 - 1u) {
            uint32_t b = (uint32_t)__builtin_ctz(tmp2);
            if (nb_f[b] < nb_f[a] || (nb_f[b] == nb_f[a] && nb_id[b] < nb_id[a])) {
                r++;
            }
        }
        rk[a] = r;
    }

    // Exact Robins-Wood-Sheppard 25-bit key G(alpha) for every cell in L(x)
    uint32_t key[27];
    key[13] = 0u;
    for (uint32_t tmp = in_L & ~(1u << 13); tmp != 0u; tmp &= tmp - 1u) {
        uint32_t m = (uint32_t)__builtin_ctz(tmp);
        uint8_t dim = k_m_dim[m];
        if (dim == 1u) {
            key[m] = ((uint32_t)(rk[m] + 1u) << 20) | 1u;
        } else if (dim == 2u) {
            int sx = k_m_dx[m], sy = k_m_dy[m], sz = k_m_dz[m];
            uint32_t r0 = rk[m];
            uint32_t r1, r2;
            if (sx == 0) {
                r1 = rk[local_m(0, sy, 0)];
                r2 = rk[local_m(0, 0, sz)];
            } else if (sy == 0) {
                r1 = rk[local_m(sx, 0, 0)];
                r2 = rk[local_m(0, 0, sz)];
            } else {
                r1 = rk[local_m(sx, 0, 0)];
                r2 = rk[local_m(0, sy, 0)];
            }
            if (r0 < r1) { uint32_t t = r0; r0 = r1; r1 = t; }
            if (r1 < r2) { uint32_t t = r1; r1 = r2; r2 = t; }
            if (r0 < r1) { uint32_t t = r0; r0 = r1; r1 = t; }
            key[m] = ((r0 + 1u) << 20) | ((r1 + 1u) << 15) |
                     ((r2 + 1u) << 10) | 2u;
        } else {
            int sx = k_m_dx[m], sy = k_m_dy[m], sz = k_m_dz[m];
            uint32_t vs[7] = {
                rk[m],
                rk[local_m(sx, sy, 0)],
                rk[local_m(sx, 0, sz)],
                rk[local_m(0, sy, sz)],
                rk[local_m(sx, 0, 0)],
                rk[local_m(0, sy, 0)],
                rk[local_m(0, 0, sz)],
            };
            // Top 4 descending ranks uniquely identify any 3-cell in L(x)
            for (uint32_t a = 0u; a < 4u; a++) {
                for (uint32_t b = a + 1u; b < 7u; b++) {
                    if (vs[b] > vs[a]) {
                        uint32_t t = vs[a];
                        vs[a] = vs[b];
                        vs[b] = t;
                    }
                }
            }
            key[m] = ((vs[0] + 1u) << 20) | ((vs[1] + 1u) << 15) |
                     ((vs[2] + 1u) << 10) | ((vs[3] + 1u) << 5) | 3u;
        }
    }

    // Pick minimum-key 1-cell delta and pair (x, delta)
    uint32_t delta = 0u;
    uint32_t best_k = UINT32_MAX;
    for (uint32_t tmp = lower_edges; tmp != 0u; tmp &= tmp - 1u) {
        uint32_t e = (uint32_t)__builtin_ctz(tmp);
        if (key[e] < best_k) {
            best_k = key[e];
            delta = e;
        }
    }

    uint32_t resolved = (1u << 13) | (1u << delta);
    pair_of[13] = (uint8_t)delta;
    pair_of[delta] = 13u;
    *steepest_dir_out = (uint8_t)m_to_dir6(delta);

    uint32_t crit_mask = 0u;
    uint32_t pq0 = lower_edges & ~(1u << delta);
    uint32_t pq1 = 0u;
    uint32_t cof_d = cell_cofacets_mask(delta) & in_L;
    for (uint32_t tmp = cof_d; tmp != 0u; tmp &= tmp - 1u) {
        uint32_t b = (uint32_t)__builtin_ctz(tmp);
        uint32_t unp = cell_facets_mask(b) & in_L & ~resolved;
        if (__builtin_popcount(unp) == 1) pq1 |= (1u << b);
    }

    while ((pq1 | pq0) != 0u) {
        while (pq1 != 0u) {
            uint32_t alpha = 0u;
            uint32_t bk = UINT32_MAX;
            for (uint32_t tmp = pq1; tmp != 0u; tmp &= tmp - 1u) {
                uint32_t c = (uint32_t)__builtin_ctz(tmp);
                if (key[c] < bk) {
                    bk = key[c];
                    alpha = c;
                }
            }
            pq1 &= ~(1u << alpha);
            if ((resolved & (1u << alpha)) != 0u) continue;
            uint32_t unp = cell_facets_mask(alpha) & in_L & ~resolved;
            int cnt = __builtin_popcount(unp);
            if (cnt == 0) {
                pq0 |= (1u << alpha);
            } else if (cnt == 1) {
                uint32_t tau = (uint32_t)__builtin_ctz(unp);
                resolved |= (1u << tau) | (1u << alpha);
                pq0 &= ~(1u << tau);
                pair_of[tau] = (uint8_t)alpha;
                pair_of[alpha] = (uint8_t)tau;
                uint32_t cofs =
                    (cell_cofacets_mask(tau) | cell_cofacets_mask(alpha)) &
                    in_L & ~resolved;
                for (uint32_t tmp = cofs; tmp != 0u; tmp &= tmp - 1u) {
                    uint32_t b = (uint32_t)__builtin_ctz(tmp);
                    uint32_t bu = cell_facets_mask(b) & in_L & ~resolved;
                    if (__builtin_popcount(bu) == 1) pq1 |= (1u << b);
                }
            }
        }
        if (pq0 != 0u) {
            uint32_t gamma = 0u;
            uint32_t bk = UINT32_MAX;
            for (uint32_t tmp = pq0; tmp != 0u; tmp &= tmp - 1u) {
                uint32_t c = (uint32_t)__builtin_ctz(tmp);
                if (key[c] < bk) {
                    bk = key[c];
                    gamma = c;
                }
            }
            pq0 &= ~(1u << gamma);
            if ((resolved & (1u << gamma)) != 0u) continue;
            resolved |= (1u << gamma);
            crit_mask |= (1u << gamma);
            uint32_t cofs = cell_cofacets_mask(gamma) & in_L & ~resolved;
            for (uint32_t tmp = cofs; tmp != 0u; tmp &= tmp - 1u) {
                uint32_t b = (uint32_t)__builtin_ctz(tmp);
                uint32_t bu = cell_facets_mask(b) & in_L & ~resolved;
                if (__builtin_popcount(bu) == 1) pq1 |= (1u << b);
            }
        }
    }
    *crit_mask_out = crit_mask;
}

typedef struct cub_scan_ctx {
    const float *field;
    uint32_t nx, ny, nz;
    uint8_t *steep_dir;
    uint8_t *dual_dir;     // 2D 2-cells or 3D 3-cells co-gradient direction
    uint32_t *pair_1to2;   // optional (3D H1 only)
    uint32_t *crit_mask_arr;
    int want_dual;
    int want_3d_h1;
    uint32_t n_threads;
    uint32_t th_c[BM_SME_MAX_THREADS][4];
} cub_scan_ctx;

static void cub_rws_worker(void *vctx, uint32_t tid)
{
    cub_scan_ctx *c = (cub_scan_ctx *)vctx;
    const uint32_t nx = c->nx, ny = c->ny, nz = c->nz;
    const uint32_t plane = nx * ny;
    const uint32_t n_rows = ny * nz;
    uint32_t lc[4] = {0u, 0u, 0u, 0u};

    for (uint32_t row = tid; row < n_rows; row += c->n_threads) {
        uint32_t z = row / ny;
        uint32_t y = row - z * ny;
        for (uint32_t x = 0u; x < nx; x++) {
            uint32_t vid = z * plane + y * nx + x;
            uint32_t cm = 0u;
            uint8_t pair_of[27];
            uint8_t sdir = 6u;
            rws_process_lower_star(c->field, nx, ny, nz, x, y, z, &cm, pair_of,
                                   &sdir);
            c->steep_dir[vid] = sdir;
            c->crit_mask_arr[vid] = cm;
            for (uint32_t tmp = cm; tmp != 0u; tmp &= tmp - 1u) {
                uint32_t m = (uint32_t)__builtin_ctz(tmp);
                lc[k_m_dim[m]]++;
            }
            if (c->want_dual) {
                if (nz == 1u) {
                    // 2D dual on (nx-1)*(ny-1) 2-cells: dirs 0=-x,1=+x,2=-y,3=+y,6=crit
                    const uint32_t m2s[4] = {9u, 11u, 15u, 17u};
                    for (uint32_t qi = 0u; qi < 4u; qi++) {
                        uint32_t m = m2s[qi];
                        if ((cm & (1u << m)) == 0u && pair_of[m] == 255u) {
                            continue;
                        }
                        int sx = k_m_dx[m], sy = k_m_dy[m];
                        uint32_t cx = sx < 0 ? x - 1u : x;
                        uint32_t cy = sy < 0 ? y - 1u : y;
                        uint32_t cid = cy * (nx - 1u) + cx;
                        if ((cm & (1u << m)) != 0u) {
                            c->dual_dir[cid] = 6u;
                        } else {
                            uint32_t p1 = pair_of[m];
                            // Cross p1 from 2-cell (cx, cy): if p1 is x-edge
                            // (sx!=0, sy==0), cross in -sy; if y-edge, cross -sx
                            uint8_t d = 6u;
                            if (k_m_dx[p1] != 0) d = sy > 0 ? 2u : 3u;
                            else d = sx > 0 ? 0u : 1u;
                            c->dual_dir[cid] = d;
                        }
                    }
                } else {
                    // 3D dual on (nx-1)*(ny-1)*(nz-1) 3-cells
                    const uint32_t m3s[8] = {0u, 2u, 6u, 8u, 18u, 20u, 24u, 26u};
                    for (uint32_t qi = 0u; qi < 8u; qi++) {
                        uint32_t m = m3s[qi];
                        if ((cm & (1u << m)) == 0u && pair_of[m] == 255u) {
                            continue;
                        }
                        int sx = k_m_dx[m], sy = k_m_dy[m], sz = k_m_dz[m];
                        uint32_t cx = sx < 0 ? x - 1u : x;
                        uint32_t cy = sy < 0 ? y - 1u : y;
                        uint32_t cz = sz < 0 ? z - 1u : z;
                        uint32_t cid =
                            (cz * (ny - 1u) + cy) * (nx - 1u) + cx;
                        if ((cm & (1u << m)) != 0u) {
                            c->dual_dir[cid] = 6u;
                        } else {
                            uint32_t p2 = pair_of[m];
                            // p2 has one zero coordinate (the normal axis!)
                            uint8_t d = 6u;
                            if (k_m_dx[p2] == 0) d = sx > 0 ? 0u : 1u;
                            else if (k_m_dy[p2] == 0) d = sy > 0 ? 2u : 3u;
                            else d = sz > 0 ? 4u : 5u;
                            c->dual_dir[cid] = d;
                        }
                    }
                }
            }
            if (c->want_3d_h1) {
                for (uint32_t di = 0u; di < 6u; di++) {
                    uint32_t m1 = k_dir_to_m[di];
                    uint8_t p = pair_of[m1];
                    if (p != 255u && k_m_dim[p] == 2u) {
                        uint32_t eid = local_edge1_id(x, y, z, m1, nx, ny);
                        uint32_t fid = local_face2_id(x, y, z, p, nx, ny);
                        c->pair_1to2[eid] = fid;
                    }
                }
            }
        }
    }
    for (int p = 0; p < 4; p++) c->th_c[tid][p] = lc[p];
}

// Trace steepest-descent gradient on 0-cells to unique critical 0-cell
static uint32_t cub_trace_min(const uint8_t *steep_dir, uint32_t nx,
                              uint32_t ny, uint32_t vid)
{
    const uint32_t plane = nx * ny;
    for (;;) {
        uint8_t d = steep_dir[vid];
        if (d >= 6u) return vid;
        if (d == 0u) vid -= 1u;
        else if (d == 1u) vid += 1u;
        else if (d == 2u) vid -= nx;
        else if (d == 3u) vid += nx;
        else if (d == 4u) vid -= plane;
        else vid += plane;
    }
}

// Trace dual co-gradient on top-dim cells (2D 2-cells or 3D 3-cells) to
// critical top-dim cell or virtual exterior TDA_NONE.
static uint32_t cub_trace_dual(const uint8_t *dual_dir, uint32_t cx,
                               uint32_t cy, uint32_t cz, uint32_t dnx,
                               uint32_t dny, uint32_t dnz)
{
    const uint32_t dplane = dnx * dny;
    for (;;) {
        uint32_t cid = cz * dplane + cy * dnx + cx;
        uint8_t d = dual_dir[cid];
        if (d >= 6u) return cid;
        if (d == 0u) {
            if (cx == 0u) return TDA_NONE;
            cx--;
        } else if (d == 1u) {
            if (cx + 1u >= dnx) return TDA_NONE;
            cx++;
        } else if (d == 2u) {
            if (cy == 0u) return TDA_NONE;
            cy--;
        } else if (d == 3u) {
            if (cy + 1u >= dny) return TDA_NONE;
            cy++;
        } else if (d == 4u) {
            if (cz == 0u) return TDA_NONE;
            cz--;
        } else {
            if (cz + 1u >= dnz) return TDA_NONE;
            cz++;
        }
    }
}

// 3D Morse d_2 boundary heap node (ordered by descending max-vertex g(f, id))
typedef struct m3_heap_node {
    float fval;
    uint32_t max_vid;
    uint32_t fid;
} m3_heap_node;

static inline int m3_node_gt(m3_heap_node a, m3_heap_node b)
{
    if (a.fval != b.fval) return a.fval > b.fval;
    if (a.max_vid != b.max_vid) return a.max_vid > b.max_vid;
    return a.fid > b.fid;
}

static int m3_heap_push(m3_heap_node **arr, size_t *sz, size_t *cap,
                        m3_heap_node nd)
{
    if (*sz >= *cap) {
        size_t nc = (*cap) * 2u;
        m3_heap_node *na =
            (m3_heap_node *)realloc(*arr, nc * sizeof(m3_heap_node));
        if (na == NULL) return 0;
        *arr = na;
        *cap = nc;
    }
    size_t i = (*sz)++;
    (*arr)[i] = nd;
    while (i > 0u) {
        size_t p = (i - 1u) >> 1;
        if (!m3_node_gt((*arr)[i], (*arr)[p])) break;
        m3_heap_node t = (*arr)[i];
        (*arr)[i] = (*arr)[p];
        (*arr)[p] = t;
        i = p;
    }
    return 1;
}

static m3_heap_node m3_heap_pop(m3_heap_node *arr, size_t *sz)
{
    m3_heap_node top = arr[0];
    size_t n = --(*sz);
    if (n > 0u) {
        arr[0] = arr[n];
        size_t i = 0u;
        for (;;) {
            size_t l = (i << 1) + 1u, r = l + 1u, best = i;
            if (l < n && m3_node_gt(arr[l], arr[best])) best = l;
            if (r < n && m3_node_gt(arr[r], arr[best])) best = r;
            if (best == i) break;
            m3_heap_node t = arr[i];
            arr[i] = arr[best];
            arr[best] = t;
            i = best;
        }
    }
    return top;
}

static inline m3_heap_node make_face_node(const float *field, uint32_t fid,
                                          uint32_t nx, uint32_t ny)
{
    uint32_t nax = fid % 3u;
    uint32_t base = fid / 3u;
    uint32_t plane = nx * ny;
    uint32_t vs[4];
    if (nax == 0u) {
        vs[0] = base;
        vs[1] = base + nx;
        vs[2] = base + plane;
        vs[3] = base + plane + nx;
    } else if (nax == 1u) {
        vs[0] = base;
        vs[1] = base + 1u;
        vs[2] = base + plane;
        vs[3] = base + plane + 1u;
    } else {
        vs[0] = base;
        vs[1] = base + 1u;
        vs[2] = base + nx;
        vs[3] = base + nx + 1u;
    }
    float mf = field[vs[0]];
    uint32_t mv = vs[0];
    for (int i = 1; i < 4; i++) {
        float f = field[vs[i]];
        if (f > mf || (f == mf && vs[i] > mv)) {
            mf = f;
            mv = vs[i];
        }
    }
    return (m3_heap_node){mf, mv, fid};
}

static int cmp_u32_asc(const void *a, const void *b)
{
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

bm_status bm_cpu_tda_cubical_ph_f32(
    const float *field, uint32_t *crit_counts_out, uint32_t *pair_counts_out,
    float *h0_pairs_out, float *h1_pairs_out, float *h2_pairs_out,
    const bm_tda_cubical_params *params, bm_tda_info *info)
{
    bm_status st = bm_tda_cubical_params_check(params);
    if (st != BM_OK) return st;
    if (field == NULL || crit_counts_out == NULL || pair_counts_out == NULL) {
        return BM_ERR_ARG;
    }
    if (h0_pairs_out != NULL && params->max_h0_pairs == 0u) return BM_ERR_ARG;
    if (h1_pairs_out != NULL && params->max_h1_pairs == 0u) return BM_ERR_ARG;
    if (h2_pairs_out != NULL &&
        (params->max_h2_pairs == 0u || params->nz == 1u)) {
        return BM_ERR_ARG;
    }

    const uint32_t nx = params->nx, ny = params->ny, nz = params->nz;
    const size_t nvox = (size_t)nx * ny * nz;
    tda_ptr_range outs[5] = {
        {crit_counts_out, 16u},
        {pair_counts_out, 12u},
        {h0_pairs_out,
         h0_pairs_out != NULL ? (size_t)params->max_h0_pairs * 8u : 0u},
        {h1_pairs_out,
         h1_pairs_out != NULL ? (size_t)params->max_h1_pairs * 8u : 0u},
        {h2_pairs_out,
         h2_pairs_out != NULL ? (size_t)params->max_h2_pairs * 8u : 0u},
    };
    tda_ptr_range ins[1] = {{field, nvox * 4u}};
    if (check_cpu_overlaps(outs, 5u, ins, 1u)) return BM_ERR_ARG;

    for (size_t i = 0u; i < nvox; i++) {
        if (!isfinite(field[i])) return BM_ERR_NONFINITE;
    }

    const int want_2d_h1 = (nz == 1u && h1_pairs_out != NULL);
    const int want_3d_h2 = (nz >= 2u && h2_pairs_out != NULL);
    const int want_3d_h1 = (nz >= 2u && h1_pairs_out != NULL);
    const int want_dual = want_2d_h1 || want_3d_h2;
    const size_t d_cells =
        nz == 1u ? (size_t)(nx - 1u) * (ny - 1u)
                 : (size_t)(nx - 1u) * (ny - 1u) * (nz - 1u);

    uint8_t *steep_dir = (uint8_t *)malloc(nvox);
    uint32_t *crit_mask_arr = (uint32_t *)malloc(nvox * sizeof(uint32_t));
    uint8_t *dual_dir = want_dual ? (uint8_t *)malloc(d_cells) : NULL;
    uint32_t *pair_1to2 =
        want_3d_h1 ? (uint32_t *)malloc(nvox * 3u * sizeof(uint32_t)) : NULL;
    if (steep_dir == NULL || crit_mask_arr == NULL ||
        (want_dual && dual_dir == NULL) || (want_3d_h1 && pair_1to2 == NULL)) {
        free(steep_dir);
        free(crit_mask_arr);
        free(dual_dir);
        free(pair_1to2);
        return BM_ERR_MEMORY;
    }
    if (want_3d_h1) {
        for (size_t i = 0u; i < nvox * 3u; i++) pair_1to2[i] = TDA_NONE;
    }

    uint32_t nt = resolve_threads(params->threads, ny * nz, 4u);
    cub_scan_ctx sc;
    memset(&sc, 0, sizeof sc);
    sc.field = field;
    sc.nx = nx;
    sc.ny = ny;
    sc.nz = nz;
    sc.steep_dir = steep_dir;
    sc.dual_dir = dual_dir;
    sc.pair_1to2 = pair_1to2;
    sc.crit_mask_arr = crit_mask_arr;
    sc.want_dual = want_dual;
    sc.want_3d_h1 = want_3d_h1;
    sc.n_threads = nt;
    if (nt == 1u) cub_rws_worker(&sc, 0u);
    else bm_sme_pool_run(cub_rws_worker, &sc, nt);

    uint32_t cc[4] = {0u, 0u, 0u, 0u};
    for (uint32_t t = 0u; t < nt; t++) {
        for (int p = 0; p < 4; p++) cc[p] += sc.th_c[t][p];
    }

    // Collect sparse critical cells
    cub_crit_rec *crit0 =
        cc[0] > 0u ? (cub_crit_rec *)malloc((size_t)cc[0] * sizeof(cub_crit_rec))
                   : NULL;
    cub_crit_rec *crit1 =
        cc[1] > 0u ? (cub_crit_rec *)malloc((size_t)cc[1] * sizeof(cub_crit_rec))
                   : NULL;
    cub_crit_rec *crit2 =
        cc[2] > 0u ? (cub_crit_rec *)malloc((size_t)cc[2] * sizeof(cub_crit_rec))
                   : NULL;
    cub_crit_rec *crit3 =
        cc[3] > 0u ? (cub_crit_rec *)malloc((size_t)cc[3] * sizeof(cub_crit_rec))
                   : NULL;
    if ((cc[0] > 0u && crit0 == NULL) || (cc[1] > 0u && crit1 == NULL) ||
        (cc[2] > 0u && crit2 == NULL) || (cc[3] > 0u && crit3 == NULL)) {
        free(crit0); free(crit1); free(crit2); free(crit3);
        free(steep_dir); free(crit_mask_arr); free(dual_dir); free(pair_1to2);
        return BM_ERR_MEMORY;
    }

    uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
    const uint32_t plane = nx * ny;
    for (uint32_t z = 0u; z < nz; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                uint32_t vid = z * plane + y * nx + x;
                uint32_t cm = crit_mask_arr[vid];
                if (cm == 0u) continue;
                float fv = field[vid];
                for (uint32_t tmp = cm; tmp != 0u; tmp &= tmp - 1u) {
                    uint32_t m = (uint32_t)__builtin_ctz(tmp);
                    cub_crit_rec rec = {fv, vid, x, y, z, (uint8_t)m};
                    uint8_t d = k_m_dim[m];
                    if (d == 0u) crit0[w0++] = rec;
                    else if (d == 1u) crit1[w1++] = rec;
                    else if (d == 2u) crit2[w2++] = rec;
                    else crit3[w3++] = rec;
                }
            }
        }
    }

    uint32_t n_h0 = 0u, n_h1 = 0u, n_h2 = 0u;
    double tot_pers = 0.0, max_pers = 0.0, ssq = 0.0;
    const float mp = params->min_persistence;
    bm_status status = BM_OK;

    // 1. Exact H0 Morse Persistence (always compute count; write pairs if non-NULL)
    if (cc[0] > 1u && cc[1] > 0u) {
        if (cc[1] > 1u) qsort(crit1, cc[1], sizeof(cub_crit_rec), cmp_cub_crit_asc);
        uint32_t *vid_to_c0 = (uint32_t *)malloc(nvox * sizeof(uint32_t));
        uint32_t *par = (uint32_t *)malloc((size_t)cc[0] * sizeof(uint32_t));
        cub_pair_f32 *bars =
            (cub_pair_f32 *)malloc((size_t)cc[0] * sizeof(cub_pair_f32));
        if (vid_to_c0 == NULL || par == NULL || bars == NULL) {
            free(vid_to_c0); free(par); free(bars);
            status = BM_ERR_MEMORY;
        } else {
            for (uint32_t i = 0u; i < cc[0]; i++) {
                vid_to_c0[crit0[i].vid] = i;
                par[i] = i;
            }
            for (uint32_t e = 0u; e < cc[1]; e++) {
                uint32_t v0 = crit1[e].vid;
                uint32_t m = crit1[e].m;
                uint32_t x1 = (uint32_t)((int)crit1[e].x + k_m_dx[m]);
                uint32_t y1 = (uint32_t)((int)crit1[e].y + k_m_dy[m]);
                uint32_t z1 = (uint32_t)((int)crit1[e].z + k_m_dz[m]);
                uint32_t v1 = z1 * plane + y1 * nx + x1;
                uint32_t m0 = vid_to_c0[cub_trace_min(steep_dir, nx, ny, v0)];
                uint32_t m1 = vid_to_c0[cub_trace_min(steep_dir, nx, ny, v1)];
                uint32_t r0 = uf_find(par, m0);
                uint32_t r1 = uf_find(par, m1);
                if (r0 == r1) continue;
                int r0_older = (crit0[r0].val < crit0[r1].val) ||
                               (crit0[r0].val == crit0[r1].val &&
                                crit0[r0].vid < crit0[r1].vid);
                uint32_t older = r0_older ? r0 : r1;
                uint32_t younger = r0_older ? r1 : r0;
                par[younger] = older;
                float b = crit0[younger].val;
                float d = crit1[e].val;
                double pers = (double)d - (double)b;
                if ((mp == 0.0f && pers > 0.0) ||
                    (mp > 0.0f && pers >= (double)mp)) {
                    bars[n_h0].b = b;
                    bars[n_h0].d = d;
                    n_h0++;
                }
            }
            if (n_h0 > 1u) qsort(bars, n_h0, sizeof(cub_pair_f32), cmp_cub_pair_f32);
            if (h0_pairs_out != NULL) {
                if (n_h0 > params->max_h0_pairs) {
                    status = BM_ERR_RANGE;
                } else {
                    for (uint32_t i = 0u; i < n_h0; i++) {
                        h0_pairs_out[i * 2u + 0u] = bars[i].b;
                        h0_pairs_out[i * 2u + 1u] = bars[i].d;
                    }
                }
            }
            for (uint32_t i = 0u; i < n_h0; i++) {
                double p = (double)bars[i].d - (double)bars[i].b;
                tot_pers += p;
                ssq += p * p;
                if (p > max_pers) max_pers = p;
            }
            free(vid_to_c0);
            free(par);
            free(bars);
        }
    }

    // 2. Exact 2D H1 Persistence via Alexander Duality on Dual Co-Gradient
    if (status == BM_OK && want_2d_h1 && cc[2] > 0u && cc[1] > 0u) {
        if (cc[1] > 1u) qsort(crit1, cc[1], sizeof(cub_crit_rec), cmp_cub_crit_desc);
        const uint32_t dnx = nx - 1u, dny = ny - 1u;
        const uint32_t ext_id = cc[2];
        uint32_t *cid_to_c2 = (uint32_t *)malloc(d_cells * sizeof(uint32_t));
        uint32_t *par = (uint32_t *)malloc((size_t)(cc[2] + 1u) * sizeof(uint32_t));
        cub_pair_f32 *bars =
            (cub_pair_f32 *)malloc((size_t)cc[2] * sizeof(cub_pair_f32));
        if (cid_to_c2 == NULL || par == NULL || bars == NULL) {
            free(cid_to_c2); free(par); free(bars);
            status = BM_ERR_MEMORY;
        } else {
            for (uint32_t i = 0u; i < cc[2]; i++) {
                int sx = k_m_dx[crit2[i].m], sy = k_m_dy[crit2[i].m];
                uint32_t cx = sx < 0 ? crit2[i].x - 1u : crit2[i].x;
                uint32_t cy = sy < 0 ? crit2[i].y - 1u : crit2[i].y;
                cid_to_c2[cy * dnx + cx] = i;
                par[i] = i;
            }
            par[ext_id] = ext_id;
            for (uint32_t e = 0u; e < cc[1]; e++) {
                int sx = k_m_dx[crit1[e].m], sy = k_m_dy[crit1[e].m];
                uint32_t ex = sx < 0 ? crit1[e].x - 1u : crit1[e].x;
                uint32_t ey = sy < 0 ? crit1[e].y - 1u : crit1[e].y;
                uint32_t q0 = ext_id, q1 = ext_id;
                if (sx != 0) {
                    // horizontal edge (ex..ex+1, ey): adjacent 2-cells (ex, ey-1) and (ex, ey)
                    if (ey > 0u) {
                        uint32_t r = cub_trace_dual(dual_dir, ex, ey - 1u, 0u,
                                                    dnx, dny, 1u);
                        q0 = (r == TDA_NONE) ? ext_id : cid_to_c2[r];
                    }
                    if (ey < dny) {
                        uint32_t r = cub_trace_dual(dual_dir, ex, ey, 0u, dnx,
                                                    dny, 1u);
                        q1 = (r == TDA_NONE) ? ext_id : cid_to_c2[r];
                    }
                } else {
                    // vertical edge (ex, ey..ey+1): adjacent 2-cells (ex-1, ey) and (ex, ey)
                    if (ex > 0u) {
                        uint32_t r = cub_trace_dual(dual_dir, ex - 1u, ey, 0u,
                                                    dnx, dny, 1u);
                        q0 = (r == TDA_NONE) ? ext_id : cid_to_c2[r];
                    }
                    if (ex < dnx) {
                        uint32_t r = cub_trace_dual(dual_dir, ex, ey, 0u, dnx,
                                                    dny, 1u);
                        q1 = (r == TDA_NONE) ? ext_id : cid_to_c2[r];
                    }
                }
                uint32_t r0 = uf_find(par, q0);
                uint32_t r1 = uf_find(par, q1);
                if (r0 == r1) continue;
                int r0_older;
                if (r0 == ext_id) r0_older = 1;
                else if (r1 == ext_id) r0_older = 0;
                else {
                    r0_older = (crit2[r0].val > crit2[r1].val) ||
                               (crit2[r0].val == crit2[r1].val &&
                                crit2[r0].vid > crit2[r1].vid);
                }
                uint32_t older = r0_older ? r0 : r1;
                uint32_t younger = r0_older ? r1 : r0;
                par[younger] = older;
                float b = crit1[e].val;
                float d = crit2[younger].val;
                double pers = (double)d - (double)b;
                if ((mp == 0.0f && pers > 0.0) ||
                    (mp > 0.0f && pers >= (double)mp)) {
                    bars[n_h1].b = b;
                    bars[n_h1].d = d;
                    n_h1++;
                }
            }
            if (n_h1 > 1u) qsort(bars, n_h1, sizeof(cub_pair_f32), cmp_cub_pair_f32);
            if (n_h1 > params->max_h1_pairs) {
                status = BM_ERR_RANGE;
            } else {
                for (uint32_t i = 0u; i < n_h1; i++) {
                    h1_pairs_out[i * 2u + 0u] = bars[i].b;
                    h1_pairs_out[i * 2u + 1u] = bars[i].d;
                }
            }
            free(cid_to_c2);
            free(par);
            free(bars);
        }
    }

    // 3. Exact 3D H2 Persistence via 3D Alexander Duality on Dual Co-Gradient
    if (status == BM_OK && want_3d_h2 && cc[3] > 0u && cc[2] > 0u) {
        if (cc[2] > 1u) qsort(crit2, cc[2], sizeof(cub_crit_rec), cmp_cub_crit_desc);
        const uint32_t dnx = nx - 1u, dny = ny - 1u, dnz = nz - 1u;
        const uint32_t ext_id = cc[3];
        uint32_t *cid_to_c3 = (uint32_t *)malloc(d_cells * sizeof(uint32_t));
        uint32_t *par = (uint32_t *)malloc((size_t)(cc[3] + 1u) * sizeof(uint32_t));
        cub_pair_f32 *bars =
            (cub_pair_f32 *)malloc((size_t)cc[3] * sizeof(cub_pair_f32));
        if (cid_to_c3 == NULL || par == NULL || bars == NULL) {
            free(cid_to_c3); free(par); free(bars);
            status = BM_ERR_MEMORY;
        } else {
            for (uint32_t i = 0u; i < cc[3]; i++) {
                int sx = k_m_dx[crit3[i].m], sy = k_m_dy[crit3[i].m],
                    sz = k_m_dz[crit3[i].m];
                uint32_t cx = sx < 0 ? crit3[i].x - 1u : crit3[i].x;
                uint32_t cy = sy < 0 ? crit3[i].y - 1u : crit3[i].y;
                uint32_t cz = sz < 0 ? crit3[i].z - 1u : crit3[i].z;
                cid_to_c3[(cz * dny + cy) * dnx + cx] = i;
                par[i] = i;
            }
            par[ext_id] = ext_id;
            for (uint32_t f = 0u; f < cc[2]; f++) {
                int sx = k_m_dx[crit2[f].m], sy = k_m_dy[crit2[f].m],
                    sz = k_m_dz[crit2[f].m];
                uint32_t fx = sx < 0 ? crit2[f].x - 1u : crit2[f].x;
                uint32_t fy = sy < 0 ? crit2[f].y - 1u : crit2[f].y;
                uint32_t fz = sz < 0 ? crit2[f].z - 1u : crit2[f].z;
                uint32_t q0 = ext_id, q1 = ext_id;
                if (sx == 0) {
                    if (fx > 0u) {
                        uint32_t r = cub_trace_dual(dual_dir, fx - 1u, fy, fz,
                                                    dnx, dny, dnz);
                        q0 = (r == TDA_NONE) ? ext_id : cid_to_c3[r];
                    }
                    if (fx < dnx) {
                        uint32_t r = cub_trace_dual(dual_dir, fx, fy, fz, dnx,
                                                    dny, dnz);
                        q1 = (r == TDA_NONE) ? ext_id : cid_to_c3[r];
                    }
                } else if (sy == 0) {
                    if (fy > 0u) {
                        uint32_t r = cub_trace_dual(dual_dir, fx, fy - 1u, fz,
                                                    dnx, dny, dnz);
                        q0 = (r == TDA_NONE) ? ext_id : cid_to_c3[r];
                    }
                    if (fy < dny) {
                        uint32_t r = cub_trace_dual(dual_dir, fx, fy, fz, dnx,
                                                    dny, dnz);
                        q1 = (r == TDA_NONE) ? ext_id : cid_to_c3[r];
                    }
                } else {
                    if (fz > 0u) {
                        uint32_t r = cub_trace_dual(dual_dir, fx, fy, fz - 1u,
                                                    dnx, dny, dnz);
                        q0 = (r == TDA_NONE) ? ext_id : cid_to_c3[r];
                    }
                    if (fz < dnz) {
                        uint32_t r = cub_trace_dual(dual_dir, fx, fy, fz, dnx,
                                                    dny, dnz);
                        q1 = (r == TDA_NONE) ? ext_id : cid_to_c3[r];
                    }
                }
                uint32_t r0 = uf_find(par, q0);
                uint32_t r1 = uf_find(par, q1);
                if (r0 == r1) continue;
                int r0_older;
                if (r0 == ext_id) r0_older = 1;
                else if (r1 == ext_id) r0_older = 0;
                else {
                    r0_older = (crit3[r0].val > crit3[r1].val) ||
                               (crit3[r0].val == crit3[r1].val &&
                                crit3[r0].vid > crit3[r1].vid);
                }
                uint32_t older = r0_older ? r0 : r1;
                uint32_t younger = r0_older ? r1 : r0;
                par[younger] = older;
                float b = crit2[f].val;
                float d = crit3[younger].val;
                double pers = (double)d - (double)b;
                if ((mp == 0.0f && pers > 0.0) ||
                    (mp > 0.0f && pers >= (double)mp)) {
                    bars[n_h2].b = b;
                    bars[n_h2].d = d;
                    n_h2++;
                }
            }
            if (n_h2 > 1u) qsort(bars, n_h2, sizeof(cub_pair_f32), cmp_cub_pair_f32);
            if (n_h2 > params->max_h2_pairs) {
                status = BM_ERR_RANGE;
            } else {
                for (uint32_t i = 0u; i < n_h2; i++) {
                    h2_pairs_out[i * 2u + 0u] = bars[i].b;
                    h2_pairs_out[i * 2u + 1u] = bars[i].d;
                }
            }
            free(cid_to_c3);
            free(par);
            free(bars);
        }
    }

    // 4. Exact 3D H1 Persistence via Morse d_2 Boundary Extraction + F2 Reduce
    if (status == BM_OK && want_3d_h1 && cc[2] > 0u && cc[1] > 0u) {
        if (cc[1] > 1u) qsort(crit1, cc[1], sizeof(cub_crit_rec), cmp_cub_crit_asc);
        if (cc[2] > 1u) qsort(crit2, cc[2], sizeof(cub_crit_rec), cmp_cub_crit_asc);
        uint32_t *e_to_c1 = (uint32_t *)malloc(nvox * 3u * sizeof(uint32_t));
        uint32_t *piv = (uint32_t *)malloc((size_t)cc[1] * sizeof(uint32_t));
        cub_pair_f32 *bars =
            (cub_pair_f32 *)malloc((size_t)cc[1] * sizeof(cub_pair_f32));
        ph_col_store store;
        if (e_to_c1 == NULL || piv == NULL || bars == NULL ||
            !ph_store_init(&store, cc[2], (size_t)cc[2] * 4u + 256u)) {
            free(e_to_c1); free(piv); free(bars); ph_store_free(&store);
            status = BM_ERR_MEMORY;
        } else {
            for (size_t i = 0u; i < nvox * 3u; i++) e_to_c1[i] = TDA_NONE;
            for (uint32_t i = 0u; i < cc[1]; i++) {
                uint32_t eid = local_edge1_id(crit1[i].x, crit1[i].y,
                                              crit1[i].z, crit1[i].m, nx, ny);
                e_to_c1[eid] = i;
                piv[i] = TDA_NONE;
            }
            size_t hcap = 256u, ccap = 256u, wcap = 256u;
            m3_heap_node *heap =
                (m3_heap_node *)malloc(hcap * sizeof(m3_heap_node));
            uint32_t *col = (uint32_t *)malloc(ccap * sizeof(uint32_t));
            uint32_t *nxt = (uint32_t *)malloc(wcap * sizeof(uint32_t));
            if (heap == NULL || col == NULL || nxt == NULL) {
                status = BM_ERR_MEMORY;
            } else {
                for (uint32_t f = 0u; f < cc[2] && status == BM_OK; f++) {
                    size_t hsz = 0u;
                    uint32_t fid0 = local_face2_id(crit2[f].x, crit2[f].y,
                                                   crit2[f].z, crit2[f].m, nx,
                                                   ny);
                    if (!m3_heap_push(&heap, &hsz, &hcap,
                                      make_face_node(field, fid0, nx, ny))) {
                        status = BM_ERR_MEMORY;
                        break;
                    }
                    uint32_t col_n = 0u;

                    while (hsz > 0u) {
                        m3_heap_node top = m3_heap_pop(heap, &hsz);
                        // Mod-2 cancellation of duplicate faces in heap
                        uint32_t parity = 1u;
                        while (hsz > 0u && heap[0].fid == top.fid) {
                            (void)m3_heap_pop(heap, &hsz);
                            parity ^= 1u;
                        }
                        if (parity == 0u) continue;
                        uint32_t nax = top.fid % 3u;
                        uint32_t base = top.fid / 3u;
                        uint32_t z = base / plane;
                        uint32_t rem = base - z * plane;
                        uint32_t y = rem / nx;
                        uint32_t x = rem - y * nx;
                        uint32_t b_eids[4];
                        if (nax == 0u) {
                            b_eids[0] = edge1_id(x, y, z, 1u, nx, ny);
                            b_eids[1] = edge1_id(x, y, z + 1u, 1u, nx, ny);
                            b_eids[2] = edge1_id(x, y, z, 2u, nx, ny);
                            b_eids[3] = edge1_id(x, y + 1u, z, 2u, nx, ny);
                        } else if (nax == 1u) {
                            b_eids[0] = edge1_id(x, y, z, 0u, nx, ny);
                            b_eids[1] = edge1_id(x, y, z + 1u, 0u, nx, ny);
                            b_eids[2] = edge1_id(x, y, z, 2u, nx, ny);
                            b_eids[3] = edge1_id(x + 1u, y, z, 2u, nx, ny);
                        } else {
                            b_eids[0] = edge1_id(x, y, z, 0u, nx, ny);
                            b_eids[1] = edge1_id(x, y + 1u, z, 0u, nx, ny);
                            b_eids[2] = edge1_id(x, y, z, 1u, nx, ny);
                            b_eids[3] = edge1_id(x + 1u, y, z, 1u, nx, ny);
                        }
                        for (int bi = 0; bi < 4; bi++) {
                            uint32_t eid = b_eids[bi];
                            uint32_t c1i = e_to_c1[eid];
                            if (c1i != TDA_NONE) {
                                if (col_n >= ccap) {
                                    ccap *= 2u;
                                    uint32_t *nc = (uint32_t *)realloc(
                                        col, ccap * sizeof(uint32_t));
                                    if (nc == NULL) {
                                        status = BM_ERR_MEMORY;
                                        break;
                                    }
                                    col = nc;
                                }
                                col[col_n++] = c1i;
                            } else {
                                uint32_t nf = pair_1to2[eid];
                                if (nf != TDA_NONE && nf != top.fid) {
                                    if (!m3_heap_push(
                                            &heap, &hsz, &hcap,
                                            make_face_node(field, nf, nx,
                                                           ny))) {
                                        status = BM_ERR_MEMORY;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if (status != BM_OK) break;

                    // Sort and cancel mod-2 duplicates in col[0..col_n)
                    if (col_n > 1u) {
                        qsort(col, col_n, sizeof(uint32_t), cmp_u32_asc);
                        uint32_t w = 0u;
                        for (uint32_t i = 0u; i < col_n;) {
                            uint32_t j = i + 1u;
                            while (j < col_n && col[j] == col[i]) j++;
                            if (((j - i) & 1u) != 0u) col[w++] = col[i];
                            i = j;
                        }
                        col_n = w;
                    }

                    // Standard F2 reduction on col
                    while (col_n > 0u) {
                        uint32_t low = col[col_n - 1u];
                        uint32_t p = piv[low];
                        if (p == TDA_NONE) {
                            piv[low] = f;
                            if (!ph_store_push(&store, f, col, col_n)) {
                                status = BM_ERR_MEMORY;
                                break;
                            }
                            float b = crit1[low].val;
                            float d = crit2[f].val;
                            double pers = (double)d - (double)b;
                            if ((mp == 0.0f && pers > 0.0) ||
                                (mp > 0.0f && pers >= (double)mp)) {
                                bars[n_h1].b = b;
                                bars[n_h1].d = d;
                                n_h1++;
                            }
                            break;
                        }
                        const uint32_t *pp = store.arena + store.off[p];
                        uint32_t pn = store.len[p];
                        if ((size_t)col_n + pn > wcap) {
                            size_t nc = wcap * 2u;
                            while (nc < (size_t)col_n + pn) nc *= 2u;
                            uint32_t *nn =
                                (uint32_t *)realloc(nxt, nc * sizeof(uint32_t));
                            uint32_t *ncc =
                                (uint32_t *)realloc(col, nc * sizeof(uint32_t));
                            if (nn == NULL || ncc == NULL) {
                                if (nn != NULL) nxt = nn;
                                if (ncc != NULL) col = ncc;
                                status = BM_ERR_MEMORY;
                                break;
                            }
                            nxt = nn;
                            col = ncc;
                            wcap = nc;
                            ccap = nc;
                        }
                        col_n = f2_xor_sorted(col, col_n, pp, pn, nxt);
                        uint32_t *tmp = col;
                        col = nxt;
                        nxt = tmp;
                    }
                }
            }
            if (status == BM_OK) {
                if (n_h1 > 1u) {
                    qsort(bars, n_h1, sizeof(cub_pair_f32), cmp_cub_pair_f32);
                }
                if (n_h1 > params->max_h1_pairs) {
                    status = BM_ERR_RANGE;
                } else {
                    for (uint32_t i = 0u; i < n_h1; i++) {
                        h1_pairs_out[i * 2u + 0u] = bars[i].b;
                        h1_pairs_out[i * 2u + 1u] = bars[i].d;
                    }
                }
            }
            free(heap);
            free(col);
            free(nxt);
            free(e_to_c1);
            free(piv);
            free(bars);
            ph_store_free(&store);
        }
    }

    free(crit0);
    free(crit1);
    free(crit2);
    free(crit3);
    free(steep_dir);
    free(crit_mask_arr);
    free(dual_dir);
    free(pair_1to2);

    if (status != BM_OK) return status;

    for (int p = 0; p < 4; p++) crit_counts_out[p] = cc[p];
    pair_counts_out[0] = n_h0;
    pair_counts_out[1] = n_h1;
    pair_counts_out[2] = n_h2;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)nvox;
        for (int p = 0; p < 4; p++) info->counts[p] = cc[p];
        info->pair_counts[0] = n_h0;
        info->pair_counts[1] = n_h1;
        info->pair_counts[2] = n_h2;
        info->total_value = tot_pers;
        info->aux_value = (double)((int64_t)cc[0] - (int64_t)cc[1] +
                                   (int64_t)cc[2] - (int64_t)cc[3]);
        info->output_rms = n_h0 > 0u ? sqrt(ssq / (double)n_h0) : 0.0;
        info->output_peak = max_pers;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 5. Persistence Vectorization (PI, Persistence Landscapes, Betti Curves)
// ---------------------------------------------------------------------------

static inline float pi_weight_f32(float p, bm_tda_weight_kind kind, float wsc)
{
    if (p <= 0.0f) return 0.0f;
    if (kind == BM_TDA_WEIGHT_LINEAR) return p;
    if (kind == BM_TDA_WEIGHT_RAMP) {
        float r = p / wsc;
        return r < 1.0f ? r : 1.0f;
    }
    return atanf(p / wsc);
}

typedef struct vec_worker_ctx {
    const float *diagrams;
    const uint32_t *bar_counts;
    float *pi_out;
    float *pl_out;
    uint32_t *betti_out;
    const bm_tda_vec_params *p;
    uint32_t b0, b1, n_threads;
    _Atomic uint32_t err_flags;
    double th_sum[BM_SME_MAX_THREADS];
    double th_ssq[BM_SME_MAX_THREADS];
    double th_peak[BM_SME_MAX_THREADS];
} vec_worker_ctx;

static void vec_worker(void *vctx, uint32_t tid)
{
    vec_worker_ctx *c = (vec_worker_ctx *)vctx;
    const bm_tda_vec_params *p = c->p;
    const uint32_t M = p->max_bars;
    const uint32_t H = p->pi_h, W = p->pi_w;
    const uint32_t K = p->pl_layers, G = p->grid_n;

    float ux[BM_TDA_PI_MAX_GRID];
    float vy[BM_TDA_PI_MAX_GRID];
    float tgrid[BM_TDA_PL_MAX_GRID];
    if (c->pi_out != NULL) {
        const float b_span = p->pi_b_max - p->pi_b_min;
        const float p_span = p->pi_p_max - p->pi_p_min;
        const int b_fin = isfinite(b_span);
        const int p_fin = isfinite(p_span);
        for (uint32_t x = 0u; x < W; x++) {
            float t = ((float)x + 0.5f) / (float)W;
            ux[x] = b_fin ? (p->pi_b_min + t * b_span)
                          : ((1.0f - t) * p->pi_b_min + t * p->pi_b_max);
        }
        for (uint32_t y = 0u; y < H; y++) {
            float t = ((float)y + 0.5f) / (float)H;
            vy[y] = p_fin ? (p->pi_p_min + t * p_span)
                          : ((1.0f - t) * p->pi_p_min + t * p->pi_p_max);
        }
    }
    if (c->pl_out != NULL || c->betti_out != NULL) {
        const float g_span = p->grid_max - p->grid_min;
        const int g_fin = isfinite(g_span);
        for (uint32_t j = 0u; j < G; j++) {
            if (G <= 1u) {
                tgrid[j] = p->grid_min;
            } else {
                float t = (float)j / (float)(G - 1u);
                tgrid[j] = g_fin ? (p->grid_min + t * g_span)
                                 : ((1.0f - t) * p->grid_min + t * p->grid_max);
            }
        }
    }

    // Separable Gaussian chunk buffers (32 bars per tile -> fits in L1 cache)
    float ex[32u * BM_TDA_PI_MAX_GRID];
    float ey[32u * BM_TDA_PI_MAX_GRID];
    double l_sum = 0.0, l_ssq = 0.0, l_pk = 0.0;

    for (uint32_t b = c->b0 + tid; b < c->b1; b += c->n_threads) {
        uint32_t mb = M;
        if (c->bar_counts != NULL) {
            mb = c->bar_counts[b];
            if (mb > M) {
                atomic_fetch_or_explicit(&c->err_flags, TDA_ST_RANGE,
                                         memory_order_relaxed);
                continue;
            }
        }
        const float *dg = c->diagrams + (size_t)b * M * 2u;
        uint32_t lf = 0u;
        float w_max = 0.0f;
        for (uint32_t i = 0u; i < mb; i++) {
            float bi = dg[i * 2u + 0u];
            float di = dg[i * 2u + 1u];
            if (!isfinite(bi) || !isfinite(di)) {
                lf |= TDA_ST_NONFINITE;
                continue;
            }
            if (di < bi) {
                lf |= TDA_ST_RANGE;
                continue;
            }
            if (c->pi_out != NULL) {
                float pi = di - bi;
                if (!isfinite(pi)) lf |= TDA_ST_RANGE;
                else {
                    float wi = pi_weight_f32(pi, p->pi_weight, p->pi_weight_scale);
                    if (wi > w_max) w_max = wi;
                }
            }
        }
        if (lf != 0u) {
            atomic_fetch_or_explicit(&c->err_flags, lf, memory_order_relaxed);
            continue;
        }

        // 1. Separable Persistence Image: I_b = E_y^T * E_x
        if (c->pi_out != NULL) {
            float *img = c->pi_out + (size_t)b * H * W;
            memset(img, 0, (size_t)H * W * sizeof(float));
            const float w_scale =
                (w_max > 1e15f || (w_max > 0.0f && w_max < 1e-15f)) ? w_max
                                                                    : 0.0f;
            const float sig = p->pi_sigma;
            const float32x4_t mhalf = vdupq_n_f32(-0.5f);
            const float32x4_t vsig = vdupq_n_f32(sig);

            for (uint32_t i0 = 0u; i0 < mb; i0 += 32u) {
                uint32_t cnt = mb - i0 < 32u ? (mb - i0) : 32u;
                for (uint32_t k = 0u; k < cnt; k++) {
                    float bi = dg[(i0 + k) * 2u + 0u];
                    float pi = dg[(i0 + k) * 2u + 1u] - bi;
                    float wi = pi_weight_f32(pi, p->pi_weight, p->pi_weight_scale);
                    if (w_scale != 0.0f) wi = wi / w_scale;
                    float *ex_row = ex + (size_t)k * W;
                    float *ey_row = ey + (size_t)k * H;

                    float32x4_t vbi = vdupq_n_f32(bi);
                    uint32_t x = 0u;
                    for (; x + 4u <= W; x += 4u) {
                        float32x4_t du = vdivq_f32(vsubq_f32(vld1q_f32(ux + x), vbi), vsig);
                        float32x4_t z = vmulq_f32(mhalf, vmulq_f32(du, du));
                        vst1q_f32(ex_row + x, neon_expf4(z));
                    }
                    for (; x < W; x++) {
                        float du = (ux[x] - bi) / sig;
                        float z = -0.5f * du * du;
                        ex_row[x] = z < -88.0f ? 0.0f : expf(z);
                    }

                    float32x4_t vpi = vdupq_n_f32(pi);
                    float32x4_t vwi = vdupq_n_f32(wi);
                    uint32_t y = 0u;
                    for (; y + 4u <= H; y += 4u) {
                        float32x4_t dv = vdivq_f32(vsubq_f32(vld1q_f32(vy + y), vpi), vsig);
                        float32x4_t z = vmulq_f32(mhalf, vmulq_f32(dv, dv));
                        vst1q_f32(ey_row + y, vmulq_f32(vwi, neon_expf4(z)));
                    }
                    for (; y < H; y++) {
                        float dv = (vy[y] - pi) / sig;
                        float z = -0.5f * dv * dv;
                        ey_row[y] = z < -88.0f ? 0.0f : (wi * expf(z));
                    }
                }

                // Rank-cnt outer product update: img[y, x] += sum_k ey[k, y] * ex[k, x]
                for (uint32_t y = 0u; y < H; y++) {
                    float *dst = img + (size_t)y * W;
                    for (uint32_t k = 0u; k < cnt; k++) {
                        float wv = ey[(size_t)k * H + y];
                        if (wv == 0.0f) continue;
                        float32x4_t vwv = vdupq_n_f32(wv);
                        const float *ex_row = ex + (size_t)k * W;
                        uint32_t x = 0u;
                        for (; x + 4u <= W; x += 4u) {
                            float32x4_t acc = vld1q_f32(dst + x);
                            acc = vfmaq_f32(acc, vwv, vld1q_f32(ex_row + x));
                            vst1q_f32(dst + x, acc);
                        }
                        for (; x < W; x++) {
                            dst[x] = fmaf(wv, ex_row[x], dst[x]);
                        }
                    }
                }
            }
            if (w_scale != 0.0f) {
                for (size_t p_i = 0u; p_i < (size_t)H * W; p_i++) {
                    img[p_i] *= w_scale;
                    if (!isfinite(img[p_i])) {
                        atomic_fetch_or_explicit(&c->err_flags, TDA_ST_RANGE,
                                                 memory_order_relaxed);
                    }
                }
            }
            for (size_t p_i = 0u; p_i < (size_t)H * W; p_i++) {
                double v = (double)img[p_i];
                l_sum += v;
                l_ssq += v * v;
                if (v > l_pk) l_pk = v;
            }
        }

        // 2. Top-K Persistence Landscapes & Betti Curves
        if (c->pl_out != NULL || c->betti_out != NULL) {
            float *pl_b =
                c->pl_out != NULL ? (c->pl_out + (size_t)b * K * G) : NULL;
            uint32_t *bt_b =
                c->betti_out != NULL ? (c->betti_out + (size_t)b * G) : NULL;

            for (uint32_t j = 0u; j < G; j++) {
                float tj = tgrid[j];
                float top[BM_TDA_PL_MAX_LAYERS];
                if (pl_b != NULL) {
                    for (uint32_t k = 0u; k < K; k++) top[k] = 0.0f;
                }
                uint32_t bc = 0u;
                for (uint32_t i = 0u; i < mb; i++) {
                    float bi = dg[i * 2u + 0u];
                    float di = dg[i * 2u + 1u];
                    if (bi <= tj && tj < di) bc++;
                    if (pl_b != NULL && tj > bi && tj < di) {
                        float a = tj - bi;
                        float d = di - tj;
                        float v = a < d ? a : d;
                        if (v > top[K - 1u]) {
                            uint32_t pos = K - 1u;
                            while (pos > 0u && v > top[pos - 1u]) {
                                top[pos] = top[pos - 1u];
                                pos--;
                            }
                            top[pos] = v;
                        }
                    }
                }
                if (bt_b != NULL) bt_b[j] = bc;
                if (pl_b != NULL) {
                    for (uint32_t k = 0u; k < K; k++) {
                        pl_b[(size_t)k * G + j] = top[k];
                        if (c->pi_out == NULL) {
                            double v = (double)top[k];
                            l_sum += v;
                            l_ssq += v * v;
                            if (v > l_pk) l_pk = v;
                        }
                    }
                }
            }
        }
    }
    c->th_sum[tid] = l_sum;
    c->th_ssq[tid] = l_ssq;
    c->th_peak[tid] = l_pk;
}

TDA_HIDDEN bm_status bm_tda_cpu_vec_range(
    const float *diagrams, const uint32_t *bar_counts, float *pi_out,
    float *pl_out, uint32_t *betti_out, const bm_tda_vec_params *params,
    uint32_t b0, uint32_t b1, double *sum_out, double *ssq_out,
    double *peak_out)
{
    if (b1 <= b0) {
        if (sum_out != NULL) *sum_out = 0.0;
        if (ssq_out != NULL) *ssq_out = 0.0;
        if (peak_out != NULL) *peak_out = 0.0;
        return BM_OK;
    }
    uint32_t nt = resolve_threads(params->threads, b1 - b0, 1u);
    vec_worker_ctx w;
    memset(&w, 0, sizeof w);
    w.diagrams = diagrams;
    w.bar_counts = bar_counts;
    w.pi_out = pi_out;
    w.pl_out = pl_out;
    w.betti_out = betti_out;
    w.p = params;
    w.b0 = b0;
    w.b1 = b1;
    w.n_threads = nt;
    if (nt == 1u) vec_worker(&w, 0u);
    else bm_sme_pool_run(vec_worker, &w, nt);

    uint32_t ef = atomic_load_explicit(&w.err_flags, memory_order_relaxed);
    if (ef != 0u) return flags_to_status(ef);

    double s = 0.0, ssq = 0.0, pk = 0.0;
    for (uint32_t t = 0u; t < nt; t++) {
        s += w.th_sum[t];
        ssq += w.th_ssq[t];
        if (w.th_peak[t] > pk) pk = w.th_peak[t];
    }
    if (sum_out != NULL) *sum_out = s;
    if (ssq_out != NULL) *ssq_out = ssq;
    if (peak_out != NULL) *peak_out = pk;
    return BM_OK;
}

bm_status bm_cpu_tda_vectorize_f32(
    const float *diagrams, const uint32_t *bar_counts, float *pi_out,
    float *pl_out, uint32_t *betti_out, const bm_tda_vec_params *params,
    bm_tda_info *info)
{
    bm_status st = bm_tda_vec_params_check(params);
    if (st != BM_OK) return st;
    if (diagrams == NULL) return BM_ERR_ARG;
    if (pi_out == NULL && pl_out == NULL && betti_out == NULL) {
        return BM_ERR_ARG;
    }
    if (pi_out != NULL && (params->pi_h == 0u || params->pi_w == 0u)) {
        return BM_ERR_RANGE;
    }
    if (pl_out != NULL && (params->pl_layers == 0u || params->grid_n == 0u)) {
        return BM_ERR_RANGE;
    }
    if (betti_out != NULL && params->grid_n == 0u) return BM_ERR_RANGE;

    const size_t B = params->batch;
    tda_ptr_range outs[3] = {
        {pi_out, pi_out != NULL ? B * params->pi_h * params->pi_w * 4u : 0u},
        {pl_out,
         pl_out != NULL ? B * params->pl_layers * params->grid_n * 4u : 0u},
        {betti_out, betti_out != NULL ? B * params->grid_n * 4u : 0u},
    };
    tda_ptr_range ins[2] = {
        {diagrams, B * params->max_bars * 8u},
        {bar_counts, bar_counts != NULL ? B * 4u : 0u},
    };
    if (check_cpu_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;

    double s = 0.0, ssq = 0.0, pk = 0.0;
    st = bm_tda_cpu_vec_range(diagrams, bar_counts, pi_out, pl_out, betti_out,
                              params, 0u, params->batch, &s, &ssq, &pk);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->counts[0] = params->batch;
        info->total_value = s;
        info->aux_value = pk;
        size_t ne = pi_out != NULL
                        ? (B * params->pi_h * params->pi_w)
                        : (pl_out != NULL ? (B * params->pl_layers * params->grid_n)
                                          : (B * params->grid_n));
        info->output_rms = ne > 0u ? sqrt(ssq / (double)ne) : 0.0;
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 6. Batched Exact Bottleneck (d_inf) & p-Wasserstein Diagram Distances
// ---------------------------------------------------------------------------

// Bitmask Hopcroft-Karp: checks if EVERY vertex in left_must (subset of [0, L))
// can be matched to a distinct vertex in [0, R) using bitmask adjacency adj.
// Supports L, R <= BM_TDA_DIST_MAX_BARS (256 -> 4 x uint64_t words).
#define HK_WORDS 4u

typedef struct hk_adj {
    uint64_t w[BM_TDA_DIST_MAX_BARS][HK_WORDS];
} hk_adj;

static int hk_dfs(uint32_t u, const hk_adj *adj, uint32_t n_words,
                  const int *dist_u, uint32_t *match_u, uint32_t *match_v,
                  uint64_t *avail_v)
{
    for (uint32_t wi = 0u; wi < n_words; wi++) {
        uint64_t cand = adj->w[u][wi] & avail_v[wi];
        while (cand != 0ull) {
            uint32_t bit = (uint32_t)__builtin_ctzll(cand);
            uint32_t v = (wi << 6) | bit;
            avail_v[wi] &= ~(1ull << bit);
            uint32_t u2 = match_v[v];
            if (u2 == TDA_NONE ||
                (dist_u[u2] == dist_u[u] + 1 &&
                 hk_dfs(u2, adj, n_words, dist_u, match_u, match_v, avail_v))) {
                match_u[u] = v;
                match_v[v] = u;
                return 1;
            }
            cand = adj->w[u][wi] & avail_v[wi];
        }
    }
    return 0;
}

static int hk_covers_subset(const hk_adj *adj, const uint32_t *must_list,
                            uint32_t n_must, uint32_t R)
{
    if (n_must == 0u) return 1;
    if (n_must > R) return 0;
    const uint32_t n_words = (R + 63u) >> 6;
    uint32_t match_u[BM_TDA_DIST_MAX_BARS];
    uint32_t match_v[BM_TDA_DIST_MAX_BARS];
    int dist_u[BM_TDA_DIST_MAX_BARS];
    uint32_t queue[BM_TDA_DIST_MAX_BARS];

    for (uint32_t i = 0u; i < n_must; i++) match_u[i] = TDA_NONE;
    for (uint32_t j = 0u; j < R; j++) match_v[j] = TDA_NONE;

    uint32_t matched = 0u;
    // Fast greedy initial matching
    for (uint32_t i = 0u; i < n_must; i++) {
        uint32_t u = must_list[i];
        for (uint32_t wi = 0u; wi < n_words; wi++) {
            uint64_t m = adj->w[u][wi];
            while (m != 0ull) {
                uint32_t bit = (uint32_t)__builtin_ctzll(m);
                uint32_t v = (wi << 6) | bit;
                if (match_v[v] == TDA_NONE) {
                    match_u[i] = v;
                    match_v[v] = i;
                    matched++;
                    wi = n_words;
                    break;
                }
                m &= m - 1ull;
            }
        }
    }
    if (matched == n_must) return 1;

    // Remap adj rows into compact 0..n_must-1 indexing for clean DFS
    hk_adj sub;
    for (uint32_t i = 0u; i < n_must; i++) {
        uint32_t u = must_list[i];
        for (uint32_t wi = 0u; wi < n_words; wi++) sub.w[i][wi] = adj->w[u][wi];
    }

    for (;;) {
        uint32_t qh = 0u, qt = 0u;
        for (uint32_t i = 0u; i < n_must; i++) {
            if (match_u[i] == TDA_NONE) {
                dist_u[i] = 0;
                queue[qt++] = i;
            } else {
                dist_u[i] = -1;
            }
        }
        uint64_t avail_v[HK_WORDS] = {0ull, 0ull, 0ull, 0ull};
        for (uint32_t wi = 0u; wi < n_words; wi++) {
            uint32_t rem = R - (wi << 6);
            avail_v[wi] = rem >= 64u ? ~0ull : ((1ull << rem) - 1ull);
        }
        int found = 0;
        while (qh < qt) {
            uint32_t u = queue[qh++];
            for (uint32_t wi = 0u; wi < n_words; wi++) {
                uint64_t cand = sub.w[u][wi] & avail_v[wi];
                while (cand != 0ull) {
                    uint32_t bit = (uint32_t)__builtin_ctzll(cand);
                    uint32_t v = (wi << 6) | bit;
                    avail_v[wi] &= ~(1ull << bit);
                    uint32_t u2 = match_v[v];
                    if (u2 == TDA_NONE) {
                        found = 1;
                    } else if (dist_u[u2] < 0) {
                        dist_u[u2] = dist_u[u] + 1;
                        queue[qt++] = u2;
                    }
                    cand &= cand - 1ull;
                }
            }
        }
        if (!found) break;

        for (uint32_t wi = 0u; wi < n_words; wi++) {
            uint32_t rem = R - (wi << 6);
            avail_v[wi] = rem >= 64u ? ~0ull : ((1ull << rem) - 1ull);
        }
        uint32_t aug = 0u;
        for (uint32_t i = 0u; i < n_must; i++) {
            if (match_u[i] == TDA_NONE &&
                hk_dfs(i, &sub, n_words, dist_u, match_u, match_v, avail_v)) {
                aug++;
            }
        }
        if (aug == 0u) break;
        matched += aug;
        if (matched == n_must) return 1;
    }
    return matched == n_must;
}

static inline float linf_pt(float bx, float dx, float by, float dy)
{
    float a = fabsf(bx - by);
    float b = fabsf(dx - dy);
    return a > b ? a : b;
}

static int bottleneck_feasible(const float *X, uint32_t m, const float *Y,
                               uint32_t n, float delta, hk_adj *adj_xy,
                               hk_adj *adj_yx)
{
    uint32_t x_must[BM_TDA_DIST_MAX_BARS], y_must[BM_TDA_DIST_MAX_BARS];
    uint32_t nxm = 0u, nym = 0u;
    for (uint32_t i = 0u; i < m; i++) {
        if (0.5f * (X[i * 2u + 1u] - X[i * 2u + 0u]) > delta) x_must[nxm++] = i;
    }
    for (uint32_t j = 0u; j < n; j++) {
        if (0.5f * (Y[j * 2u + 1u] - Y[j * 2u + 0u]) > delta) y_must[nym++] = j;
    }
    if (nxm == 0u && nym == 0u) return 1;
    if (nxm > n || nym > m) return 0;

    const uint32_t wn = (n + 63u) >> 6;
    const uint32_t wm = (m + 63u) >> 6;

    // Test 1: X_must covered in Y
    if (nxm > 0u) {
        for (uint32_t k = 0u; k < nxm; k++) {
            uint32_t i = x_must[k];
            for (uint32_t wi = 0u; wi < wn; wi++) adj_xy->w[i][wi] = 0ull;
            float bx = X[i * 2u + 0u], dx = X[i * 2u + 1u];
            uint32_t deg = 0u;
            for (uint32_t j = 0u; j < n; j++) {
                if (linf_pt(bx, dx, Y[j * 2u + 0u], Y[j * 2u + 1u]) <= delta) {
                    adj_xy->w[i][j >> 6] |= 1ull << (j & 63u);
                    deg++;
                }
            }
            if (deg == 0u) return 0;
        }
        if (!hk_covers_subset(adj_xy, x_must, nxm, n)) return 0;
    }

    // Test 2: Y_must covered in X (Mendelsohn-Dulmage theorem)
    if (nym > 0u) {
        for (uint32_t k = 0u; k < nym; k++) {
            uint32_t j = y_must[k];
            for (uint32_t wi = 0u; wi < wm; wi++) adj_yx->w[j][wi] = 0ull;
            float by = Y[j * 2u + 0u], dy = Y[j * 2u + 1u];
            uint32_t deg = 0u;
            for (uint32_t i = 0u; i < m; i++) {
                if (linf_pt(X[i * 2u + 0u], X[i * 2u + 1u], by, dy) <= delta) {
                    adj_yx->w[j][i >> 6] |= 1ull << (i & 63u);
                    deg++;
                }
            }
            if (deg == 0u) return 0;
        }
        if (!hk_covers_subset(adj_yx, y_must, nym, m)) return 0;
    }
    return 1;
}

static float exact_bottleneck_pair(const float *X, uint32_t m, const float *Y,
                                   uint32_t n, hk_adj *a1, hk_adj *a2)
{
    if (m == 0u && n == 0u) return 0.0f;
    float d_hi = 0.0f;
    float d_lo = 0.0f;
    for (uint32_t i = 0u; i < m; i++) {
        float bx = X[i * 2u + 0u], dx = X[i * 2u + 1u];
        float diag = 0.5f * (dx - bx);
        if (diag > d_hi) d_hi = diag;
        float best = diag;
        for (uint32_t j = 0u; j < n; j++) {
            float c = linf_pt(bx, dx, Y[j * 2u + 0u], Y[j * 2u + 1u]);
            if (c < best) best = c;
        }
        if (best > d_lo) d_lo = best;
    }
    for (uint32_t j = 0u; j < n; j++) {
        float by = Y[j * 2u + 0u], dy = Y[j * 2u + 1u];
        float diag = 0.5f * (dy - by);
        if (diag > d_hi) d_hi = diag;
        float best = diag;
        for (uint32_t i = 0u; i < m; i++) {
            float c = linf_pt(X[i * 2u + 0u], X[i * 2u + 1u], by, dy);
            if (c < best) best = c;
        }
        if (best > d_lo) d_lo = best;
    }
    if (d_lo >= d_hi) return d_lo;

    // Exact IEEE-754 float32 bit-space binary search (0 ULP exactness)
    uint32_t lo = f32_to_ord_nonneg(d_lo);
    uint32_t hi = f32_to_ord_nonneg(d_hi);
    if (bottleneck_feasible(X, m, Y, n, d_lo, a1, a2)) return d_lo;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        float dm = ord_to_f32_nonneg(mid);
        if (bottleneck_feasible(X, m, Y, n, dm, a1, a2)) hi = mid;
        else lo = mid + 1u;
    }
    return ord_to_f32_nonneg(lo);
}

// Exact p-Wasserstein (p in {1, 2}) via reduced K x K Jonker-Volgenant
// shortest-augmenting-path linear assignment (zero cancellation sum at end).
static float exact_wasserstein_pair(const float *X, uint32_t m, const float *Y,
                                    uint32_t n, int p_ord)
{
    if (m == 0u && n == 0u) return 0.0f;
    // Scale by max coordinate magnitude to avoid overflow/FTZ across [1e-30, 1e30]
    float max_abs = 0.0f;
    for (uint32_t i = 0u; i < m * 2u; i++) {
        float av = fabsf(X[i]);
        if (av > max_abs) max_abs = av;
    }
    for (uint32_t j = 0u; j < n * 2u; j++) {
        float av = fabsf(Y[j]);
        if (av > max_abs) max_abs = av;
    }
    if (max_abs == 0.0f) return 0.0f;

    double xs[BM_TDA_DIST_MAX_BARS * 2u];
    double ys[BM_TDA_DIST_MAX_BARS * 2u];
    double dx_p[BM_TDA_DIST_MAX_BARS];
    double dy_p[BM_TDA_DIST_MAX_BARS];
    const double sc = (double)max_abs;
    for (uint32_t i = 0u; i < m; i++) {
        double bx = (double)X[i * 2u + 0u] / sc;
        double dx = (double)X[i * 2u + 1u] / sc;
        xs[i * 2u + 0u] = bx;
        xs[i * 2u + 1u] = dx;
        double dg = 0.5 * (dx - bx);
        dx_p[i] = (p_ord == 2) ? (dg * dg) : dg;
    }
    for (uint32_t j = 0u; j < n; j++) {
        double by = (double)Y[j * 2u + 0u] / sc;
        double dy = (double)Y[j * 2u + 1u] / sc;
        ys[j * 2u + 0u] = by;
        ys[j * 2u + 1u] = dy;
        double dg = 0.5 * (dy - by);
        dy_p[j] = (p_ord == 2) ? (dg * dg) : dg;
    }

    if (m == 0u || n == 0u) {
        double s = 0.0;
        for (uint32_t i = 0u; i < m; i++) s += dx_p[i];
        for (uint32_t j = 0u; j < n; j++) s += dy_p[j];
        return (float)(sc * (p_ord == 2 ? sqrt(s) : s));
    }

    const uint32_t K = m > n ? m : n;
    // 1-based Jonker-Volgenant Hungarian on K x K reduced savings matrix
    double u[BM_TDA_DIST_MAX_BARS + 1u];
    double v[BM_TDA_DIST_MAX_BARS + 1u];
    uint32_t p_col[BM_TDA_DIST_MAX_BARS + 1u];
    uint32_t way[BM_TDA_DIST_MAX_BARS + 1u];
    double minv[BM_TDA_DIST_MAX_BARS + 1u];
    uint8_t used[BM_TDA_DIST_MAX_BARS + 1u];

    for (uint32_t i = 0u; i <= K; i++) {
        u[i] = 0.0;
        v[i] = 0.0;
        p_col[i] = 0u;
        way[i] = 0u;
    }

    for (uint32_t i = 1u; i <= K; i++) {
        p_col[0] = i;
        uint32_t j0 = 0u;
        for (uint32_t j = 0u; j <= K; j++) {
            minv[j] = DBL_MAX;
            used[j] = 0u;
        }
        do {
            used[j0] = 1u;
            uint32_t i0 = p_col[j0];
            double delta = DBL_MAX;
            uint32_t j1 = 0u;
            const int valid_i = (i0 <= m);
            double bx = valid_i ? xs[(i0 - 1u) * 2u + 0u] : 0.0;
            double dx = valid_i ? xs[(i0 - 1u) * 2u + 1u] : 0.0;
            double dxi = valid_i ? dx_p[i0 - 1u] : 0.0;
            for (uint32_t j = 1u; j <= K; j++) {
                if (used[j]) continue;
                double a_ij = 0.0;
                if (valid_i && j <= n) {
                    double da = fabs(bx - ys[(j - 1u) * 2u + 0u]);
                    double db = fabs(dx - ys[(j - 1u) * 2u + 1u]);
                    double c = da > db ? da : db;
                    double cp = (p_ord == 2) ? (c * c) : c;
                    double red = cp - dxi - dy_p[j - 1u];
                    a_ij = red < 0.0 ? red : 0.0;
                }
                double cur = a_ij - u[i0] - v[j];
                if (cur < minv[j]) {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if (minv[j] < delta) {
                    delta = minv[j];
                    j1 = j;
                }
            }
            for (uint32_t j = 0u; j <= K; j++) {
                if (used[j]) {
                    u[p_col[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p_col[j0] != 0u);
        do {
            uint32_t j1 = way[j0];
            p_col[j0] = p_col[j1];
            j0 = j1;
        } while (j0 != 0u);
    }

    // Reconstruct positive exact cost directly (zero catastrophic cancellation)
    uint8_t y_matched[BM_TDA_DIST_MAX_BARS];
    memset(y_matched, 0, n);
    double sum_p = 0.0;
    for (uint32_t j = 1u; j <= K; j++) {
        uint32_t i = p_col[j];
        if (i == 0u || i > m) continue;
        uint32_t ii = i - 1u;
        if (j <= n) {
            uint32_t jj = j - 1u;
            double da = fabs(xs[ii * 2u + 0u] - ys[jj * 2u + 0u]);
            double db = fabs(xs[ii * 2u + 1u] - ys[jj * 2u + 1u]);
            double c = da > db ? da : db;
            double cp = (p_ord == 2) ? (c * c) : c;
            if (cp < dx_p[ii] + dy_p[jj]) {
                sum_p += cp;
                y_matched[jj] = 1u;
                continue;
            }
        }
        sum_p += dx_p[ii];
    }
    for (uint32_t j = 0u; j < n; j++) {
        if (!y_matched[j]) sum_p += dy_p[j];
    }
    return (float)(sc * (p_ord == 2 ? sqrt(sum_p) : sum_p));
}

// Decode flat upper-triangular index p in [0, B*(B-1)/2) into (a < b)
static inline void decode_ut_pair(uint32_t p, uint32_t B, uint32_t *a_out,
                                  uint32_t *b_out)
{
    // Rows have lengths (B-1), (B-2), ..., 1.
    // row a starts at S(a) = a*(2*B - 1 - a)/2.
    double disc = (double)(2u * B - 1u) * (double)(2u * B - 1u) - 8.0 * (double)p;
    double af = floor(((double)(2u * B - 1u) - sqrt(disc > 0.0 ? disc : 0.0)) * 0.5);
    uint32_t a = af > 0.0 ? (uint32_t)af : 0u;
    while (a + 1u < B) {
        uint64_t next_s = ((uint64_t)(a + 1u) * (2ull * B - 2ull - a)) >> 1;
        if (next_s <= (uint64_t)p) a++;
        else break;
    }
    while (a > 0u) {
        uint64_t cur_s = ((uint64_t)a * (2ull * B - 1ull - a)) >> 1;
        if (cur_s > (uint64_t)p) a--;
        else break;
    }
    uint64_t s = ((uint64_t)a * (2ull * B - 1ull - a)) >> 1;
    uint32_t b = a + 1u + (uint32_t)((uint64_t)p - s);
    *a_out = a;
    *b_out = b;
}

typedef struct dist_worker_ctx {
    const float *diagrams;
    const uint32_t *bar_counts;
    float *pair_out; // flat upper-triangular distances [P]
    const bm_tda_dist_params *p;
    uint32_t p0, p1, n_threads;
    _Atomic uint32_t err_flags;
    double th_sum[BM_SME_MAX_THREADS];
    double th_ssq[BM_SME_MAX_THREADS];
    double th_peak[BM_SME_MAX_THREADS];
} dist_worker_ctx;

static void dist_worker(void *vctx, uint32_t tid)
{
    dist_worker_ctx *c = (dist_worker_ctx *)vctx;
    const uint32_t B = c->p->batch;
    const uint32_t M = c->p->max_bars;
    const bm_tda_dist_metric met = c->p->metric;
    hk_adj a1, a2;
    double ls = 0.0, lssq = 0.0, lpk = 0.0;

    for (uint32_t p = c->p0 + tid; p < c->p1; p += c->n_threads) {
        uint32_t ia = 0u, ib = 0u;
        decode_ut_pair(p, B, &ia, &ib);
        uint32_t ma = c->bar_counts != NULL ? c->bar_counts[ia] : M;
        uint32_t mb = c->bar_counts != NULL ? c->bar_counts[ib] : M;
        const float *X = c->diagrams + (size_t)ia * M * 2u;
        const float *Y = c->diagrams + (size_t)ib * M * 2u;
        float d;
        if (met == BM_TDA_DIST_BOTTLENECK) {
            d = exact_bottleneck_pair(X, ma, Y, mb, &a1, &a2);
        } else {
            d = exact_wasserstein_pair(X, ma, Y, mb,
                                       met == BM_TDA_DIST_WASSERSTEIN_2 ? 2 : 1);
        }
        if (!isfinite(d)) {
            atomic_fetch_or_explicit(&c->err_flags, TDA_ST_RANGE,
                                     memory_order_relaxed);
            continue;
        }
        c->pair_out[p] = d;
        double dd = (double)d;
        ls += dd;
        lssq += dd * dd;
        if (dd > lpk) lpk = dd;
    }
    c->th_sum[tid] = ls;
    c->th_ssq[tid] = lssq;
    c->th_peak[tid] = lpk;
}

TDA_HIDDEN bm_status bm_tda_validate_diagrams_cpu(
    const float *diagrams, const uint32_t *bar_counts, uint32_t B, uint32_t M)
{
    uint32_t flags = 0u;
    for (uint32_t b = 0u; b < B; b++) {
        uint32_t mb = M;
        if (bar_counts != NULL) {
            mb = bar_counts[b];
            if (mb > M) {
                flags |= TDA_ST_RANGE;
                continue;
            }
        }
        const float *dg = diagrams + (size_t)b * M * 2u;
        for (uint32_t i = 0u; i < mb; i++) {
            float bi = dg[i * 2u + 0u];
            float di = dg[i * 2u + 1u];
            if (!isfinite(bi) || !isfinite(di)) flags |= TDA_ST_NONFINITE;
            else if (di < bi || !isfinite(di - bi)) flags |= TDA_ST_RANGE;
        }
    }
    return flags_to_status(flags);
}

TDA_HIDDEN bm_status bm_tda_cpu_dist_pairs_range(
    const float *diagrams, const uint32_t *bar_counts, float *pair_out,
    const bm_tda_dist_params *params, uint32_t p0, uint32_t p1,
    double *sum_out, double *ssq_out, double *peak_out)
{
    if (p1 <= p0) {
        if (sum_out != NULL) *sum_out = 0.0;
        if (ssq_out != NULL) *ssq_out = 0.0;
        if (peak_out != NULL) *peak_out = 0.0;
        return BM_OK;
    }
    uint32_t nt = resolve_threads(params->threads, p1 - p0, 1u);
    dist_worker_ctx w;
    memset(&w, 0, sizeof w);
    w.diagrams = diagrams;
    w.bar_counts = bar_counts;
    w.pair_out = pair_out;
    w.p = params;
    w.p0 = p0;
    w.p1 = p1;
    w.n_threads = nt;
    if (nt == 1u) dist_worker(&w, 0u);
    else bm_sme_pool_run(dist_worker, &w, nt);

    uint32_t ef = atomic_load_explicit(&w.err_flags, memory_order_relaxed);
    if (ef != 0u) return flags_to_status(ef);

    double s = 0.0, ssq = 0.0, pk = 0.0;
    for (uint32_t t = 0u; t < nt; t++) {
        s += w.th_sum[t];
        ssq += w.th_ssq[t];
        if (w.th_peak[t] > pk) pk = w.th_peak[t];
    }
    if (sum_out != NULL) *sum_out = s;
    if (ssq_out != NULL) *ssq_out = ssq;
    if (peak_out != NULL) *peak_out = pk;
    return BM_OK;
}

TDA_HIDDEN void bm_tda_scatter_sym_matrix(const float *pair_d, uint32_t B,
                                          float *dist_out)
{
    uint32_t p = 0u;
    for (uint32_t a = 0u; a < B; a++) {
        dist_out[(size_t)a * B + a] = 0.0f;
        for (uint32_t b = a + 1u; b < B; b++) {
            float d = pair_d[p++];
            dist_out[(size_t)a * B + b] = d;
            dist_out[(size_t)b * B + a] = d;
        }
    }
}

bm_status bm_cpu_tda_diagram_dist_f32(
    const float *diagrams, const uint32_t *bar_counts, float *dist_out,
    const bm_tda_dist_params *params, bm_tda_info *info)
{
    bm_status st = bm_tda_dist_params_check(params);
    if (st != BM_OK) return st;
    if (diagrams == NULL || dist_out == NULL) return BM_ERR_ARG;

    const uint32_t B = params->batch;
    const uint32_t M = params->max_bars;
    tda_ptr_range outs[1] = {{dist_out, (size_t)B * B * 4u}};
    tda_ptr_range ins[2] = {
        {diagrams, (size_t)B * M * 8u},
        {bar_counts, bar_counts != NULL ? (size_t)B * 4u : 0u},
    };
    if (check_cpu_overlaps(outs, 1u, ins, 2u)) return BM_ERR_ARG;

    st = bm_tda_validate_diagrams_cpu(diagrams, bar_counts, B, M);
    if (st != BM_OK) return st;

    if (B == 1u) {
        dist_out[0] = 0.0f;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->cpu_items = 1u;
            info->counts[0] = 0u;
        }
        return BM_OK;
    }

    const uint64_t P64 = ((uint64_t)B * (B - 1u)) >> 1;
    if (P64 > (uint64_t)UINT32_MAX) return BM_ERR_RANGE;
    const uint32_t P = (uint32_t)P64;

    int sl_p = -1;
    float *pair_d =
        (float *)tda_scratch_alloc((size_t)P * sizeof(float), &sl_p);
    if (pair_d == NULL) return BM_ERR_MEMORY;

    double s = 0.0, ssq = 0.0, pk = 0.0;
    st = bm_tda_cpu_dist_pairs_range(diagrams, bar_counts, pair_d, params, 0u,
                                     P, &s, &ssq, &pk);
    if (st == BM_OK) bm_tda_scatter_sym_matrix(pair_d, B, dist_out);
    tda_scratch_free(pair_d, sl_p);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = P;
        info->counts[0] = P;
        info->total_value = 2.0 * s;
        info->aux_value = pk;
        info->output_rms = sqrt((2.0 * ssq) / (double)((uint64_t)B * B));
        info->output_peak = pk;
    }
    return BM_OK;
}
