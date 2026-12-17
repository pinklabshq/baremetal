// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/gnn.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Normal-mode NEON graph kernels. The only streaming code reached from here
// is bm_sme_sgemm for the dense transforms of GraphSAGE and the layer stack.

#define GNN_CPU_SCRATCH_SLOTS 4u
#define GNN_CPU_SCRATCH_CAP_BYTES (32u * 1024u * 1024u)
#define GNN_CPU_CHUNK_BYTES (8u * 1024u * 1024u)
#define GNN_COEF_CAP 4096u
#define GNN_MIN_WORK_PER_THREAD 32768ull

enum { GNN_F_NONFINITE = 1u, GNN_F_RANGE = 2u };

// Host view of a graph, filled by gpu_gnn.m. Returns 0 for a private graph.
__attribute__((visibility("hidden"))) int
bm_gnn_graph_host(const bm_gnn_graph *g, uint32_t *n_dst, uint32_t *n_src,
                  uint32_t *n_edges, const uint32_t **row_ptr,
                  const uint32_t **col_idx, const uint32_t **t_row_ptr,
                  const uint32_t **t_col_idx);

typedef struct gnn_csr {
    uint32_t n_dst, n_src, n_edges;
    const uint32_t *rp, *ci, *trp, *tci;
} gnn_csr;

static int get_csr(const bm_gnn_graph *g, gnn_csr *c)
{
    if (g == NULL) return 0;
    return bm_gnn_graph_host(g, &c->n_dst, &c->n_src, &c->n_edges, &c->rp,
                             &c->ci, &c->trp, &c->tci);
}

// ---------------------------------------------------------------------------
// Threads, scratch, and flag helpers
// ---------------------------------------------------------------------------

static pthread_once_t g_gnn_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_gnn_pcores = 1u;

static void detect_gnn_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_GNN_MAX_THREADS) cores = BM_GNN_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_gnn_pcores = cores;
}

static uint32_t gnn_threads(uint32_t requested, uint64_t work)
{
    pthread_once(&g_gnn_pcores_once, detect_gnn_pcores);
    uint32_t n = requested == 0u ? g_gnn_pcores : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    uint64_t cap = work / GNN_MIN_WORK_PER_THREAD;
    if (cap < 1u) cap = 1u;
    if ((uint64_t)n > cap) n = (uint32_t)cap;
    return n < 1u ? 1u : n;
}

typedef struct gnn_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} gnn_scratch_slot;

static pthread_mutex_t g_gnn_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static gnn_scratch_slot g_gnn_scratch[GNN_CPU_SCRATCH_SLOTS];
static size_t g_gnn_scratch_total = 0u;

static void *scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= GNN_CPU_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_gnn_scratch_lock);
        for (uint32_t i = 0u; i < GNN_CPU_SCRATCH_SLOTS; i++) {
            if (!g_gnn_scratch[i].in_use && g_gnn_scratch[i].cap >= bytes) {
                g_gnn_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *p = g_gnn_scratch[i].ptr;
                pthread_mutex_unlock(&g_gnn_scratch_lock);
                return p;
            }
        }
        for (uint32_t i = 0u; i < GNN_CPU_SCRATCH_SLOTS; i++) {
            if (g_gnn_scratch[i].in_use) continue;
            size_t want = bytes < 262144u ? 262144u : bytes;
            size_t cur = g_gnn_scratch[i].cap;
            if (g_gnn_scratch_total - cur + want > GNN_CPU_SCRATCH_CAP_BYTES) {
                continue;
            }
            void *np = realloc(g_gnn_scratch[i].ptr, want);
            if (np == NULL) break;
            g_gnn_scratch_total = g_gnn_scratch_total - cur + want;
            g_gnn_scratch[i].ptr = np;
            g_gnn_scratch[i].cap = want;
            g_gnn_scratch[i].in_use = 1;
            *slot_out = (int)i;
            pthread_mutex_unlock(&g_gnn_scratch_lock);
            return np;
        }
        pthread_mutex_unlock(&g_gnn_scratch_lock);
    }
    return malloc(bytes);
}

static void scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_gnn_scratch_lock);
        g_gnn_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_gnn_scratch_lock);
    } else {
        free(ptr);
    }
}

__attribute__((destructor)) static void cpu_gnn_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_gnn_scratch_lock);
    for (uint32_t i = 0u; i < GNN_CPU_SCRATCH_SLOTS; i++) {
        free(g_gnn_scratch[i].ptr);
        g_gnn_scratch[i].ptr = NULL;
        g_gnn_scratch[i].cap = 0u;
        g_gnn_scratch[i].in_use = 0;
    }
    g_gnn_scratch_total = 0u;
    pthread_mutex_unlock(&g_gnn_scratch_lock);
}

static inline int mul_ov(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int overlap(const void *a, size_t alen, const void *b,
                          size_t blen)
{
    if (a == NULL || b == NULL || alen == 0u || blen == 0u) return 0;
    uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
    return x < y + blen && y < x + alen;
}

static inline bm_status flags_status(uint32_t f)
{
    if (f & GNN_F_NONFINITE) return BM_ERR_NONFINITE;
    if (f & GNN_F_RANGE) return BM_ERR_RANGE;
    return BM_OK;
}

static inline uint32_t classify_val(float v)
{
    if (!isfinite(v)) return GNN_F_NONFINITE;
    if (fabsf(v) > BM_GNN_MAX_ABS) return GNN_F_RANGE;
    return 0u;
}

static uint32_t classify_span(const float *p, size_t n)
{
    uint32_t f = 0u;
    for (size_t i = 0u; i < n; i++) f |= classify_val(p[i]);
    return f;
}

static inline uint32x4_t in_ok(float32x4_t v)
{
    return vcleq_f32(vabsq_f32(v), vdupq_n_f32(BM_GNN_MAX_ABS));
}

static inline uint32x4_t out_ok(float32x4_t v)
{
    return vcleq_f32(vabsq_f32(v), vdupq_n_f32(FLT_MAX));
}

static inline int all_ok(uint32x4_t m) { return vminvq_u32(m) != 0u; }

// Edge-and-row balanced cut: smallest r in [r0, r1] whose cost reaches target.
static uint32_t cut_rows(const uint32_t *rp, uint32_t r0, uint32_t r1,
                         uint64_t target)
{
    uint32_t lo = r0, hi = r1;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        uint64_t c = (uint64_t)(rp[mid] - rp[r0]) + (uint64_t)(mid - r0);
        if (c < target) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static void row_bounds(const uint32_t *rp, uint32_t r0, uint32_t r1,
                       uint32_t nt, uint32_t *b)
{
    uint64_t total = (uint64_t)(rp[r1] - rp[r0]) + (uint64_t)(r1 - r0);
    b[0] = r0;
    for (uint32_t t = 1u; t < nt; t++) {
        uint32_t c = cut_rows(rp, r0, r1, (total * t) / nt);
        b[t] = c < b[t - 1u] ? b[t - 1u] : c;
    }
    b[nt] = r1;
}

// ---------------------------------------------------------------------------
// Math helpers
// ---------------------------------------------------------------------------

static inline float32x4_t neon_exp4(float32x4_t x)
{
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-104.0f)), vdupq_n_f32(88.7f));
    float32x4_t n = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.4426950408889634f)));
    float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693145751953125f));
    r = vfmsq_f32(r, n, vdupq_n_f32(1.428606765330187e-06f));
    float32x4_t p = vdupq_n_f32(1.0f / 5040.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 720.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t ni = vcvtq_s32_f32(n);
    int32x4_t n1 = vshrq_n_s32(ni, 1);
    int32x4_t n2 = vsubq_s32(ni, n1);
    float32x4_t s1 = vreinterpretq_f32_s32(
        vshlq_n_s32(vaddq_s32(n1, vdupq_n_s32(127)), 23));
    float32x4_t s2 = vreinterpretq_f32_s32(
        vshlq_n_s32(vaddq_s32(n2, vdupq_n_s32(127)), 23));
    return vmulq_f32(vmulq_f32(p, s1), s2);
}

static inline float act_scalar(float x, bm_gnn_act act)
{
    switch (act) {
    case BM_GNN_ACT_RELU:
        return x > 0.0f ? x : 0.0f;
    case BM_GNN_ACT_GELU: {
        float y = 0.7978845608028654f * (x + 0.044715f * x * x * x);
        float t = 1.0f - 2.0f / (expf(2.0f * y) + 1.0f);
        return 0.5f * x * (1.0f + t);
    }
    case BM_GNN_ACT_SILU:
        return x / (1.0f + expf(-x));
    case BM_GNN_ACT_NONE:
        break;
    }
    return x;
}

static inline float32x4_t act4(float32x4_t x, bm_gnn_act act)
{
    switch (act) {
    case BM_GNN_ACT_RELU:
        return vmaxq_f32(x, vdupq_n_f32(0.0f));
    case BM_GNN_ACT_GELU: {
        float32x4_t x3 = vmulq_f32(vmulq_f32(x, x), x);
        float32x4_t y = vmulq_f32(vdupq_n_f32(0.7978845608028654f),
                                  vfmaq_n_f32(x, x3, 0.044715f));
        float32x4_t e = neon_exp4(vaddq_f32(y, y));
        float32x4_t t =
            vsubq_f32(vdupq_n_f32(1.0f),
                      vdivq_f32(vdupq_n_f32(2.0f),
                                vaddq_f32(e, vdupq_n_f32(1.0f))));
        return vmulq_f32(vmulq_n_f32(x, 0.5f),
                         vaddq_f32(vdupq_n_f32(1.0f), t));
    }
    case BM_GNN_ACT_SILU: {
        float32x4_t e = neon_exp4(vnegq_f32(x));
        return vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0f), e));
    }
    case BM_GNN_ACT_NONE:
        break;
    }
    return x;
}

static inline float dinv_of(const uint32_t *rp, uint32_t j)
{
    uint32_t d = rp[j + 1u] - rp[j];
    return d > 0u ? 1.0f / sqrtf((float)d) : 0.0f;
}

static inline float lrelu(float z, float s) { return z > 0.0f ? z : z * s; }

// ---------------------------------------------------------------------------
// Validators
// ---------------------------------------------------------------------------

static inline int valid_agg(bm_gnn_agg a)
{
    return a >= BM_GNN_AGG_SUM && a <= BM_GNN_AGG_MAX;
}

static inline int valid_act(bm_gnn_act a)
{
    return a >= BM_GNN_ACT_NONE && a <= BM_GNN_ACT_SILU;
}

bm_status bm_gnn_spmm_params_check(const bm_gnn_spmm_params *p)
{
    if (p == NULL || p->flags != 0u || !valid_agg(p->agg)) return BM_ERR_ARG;
    if (p->feat == 0u || p->feat > BM_GNN_MAX_FEAT) return BM_ERR_RANGE;
    if (p->threads > BM_GNN_MAX_THREADS) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_gnn_sage_params_check(const bm_gnn_sage_params *p)
{
    if (p == NULL || p->flags != 0u || !valid_agg(p->agg) ||
        !valid_act(p->act)) {
        return BM_ERR_ARG;
    }
    if (p->f_in == 0u || p->f_in > BM_GNN_MAX_DENSE_FEAT || p->f_out == 0u ||
        p->f_out > BM_GNN_MAX_DENSE_FEAT || p->threads > BM_GNN_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_gnn_gat_params_check(const bm_gnn_gat_params *p)
{
    if (p == NULL || p->flags != 0u) return BM_ERR_ARG;
    if (!isfinite(p->neg_slope)) return BM_ERR_NONFINITE;
    if (p->heads == 0u || p->heads > BM_GNN_MAX_HEADS || p->head_dim == 0u ||
        p->head_dim > BM_GNN_MAX_HEAD_DIM || p->neg_slope < 0.0f ||
        p->neg_slope > 1.0f || p->threads > BM_GNN_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_gnn_softmax_params_check(const bm_gnn_softmax_params *p)
{
    if (p == NULL || p->flags != 0u) return BM_ERR_ARG;
    if (p->heads == 0u || p->heads > BM_GNN_MAX_HEADS ||
        p->threads > BM_GNN_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_gnn_sddmm_params_check(const bm_gnn_sddmm_params *p)
{
    if (p == NULL || p->flags != 0u) return BM_ERR_ARG;
    if (!isfinite(p->scale)) return BM_ERR_NONFINITE;
    if (p->heads == 0u || p->heads > BM_GNN_MAX_HEADS || p->head_dim == 0u ||
        p->head_dim > BM_GNN_MAX_HEAD_DIM ||
        fabsf(p->scale) > BM_GNN_MAX_ABS || p->threads > BM_GNN_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_gnn_scatter_params_check(const bm_gnn_scatter_params *p)
{
    if (p == NULL || p->flags != 0u || p->reduce < BM_GNN_REDUCE_SUM ||
        p->reduce > BM_GNN_REDUCE_MIN) {
        return BM_ERR_ARG;
    }
    if (p->feat == 0u || p->feat > BM_GNN_MAX_FEAT ||
        p->threads > BM_GNN_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_gnn_layer_params_check(const bm_gnn_layer_params *p)
{
    if (p == NULL || p->flags != 0u) return BM_ERR_ARG;
    if (!isfinite(p->ln_eps)) return BM_ERR_NONFINITE;
    if (p->n_layers == 0u || p->n_layers > BM_GNN_MAX_LAYERS ||
        !(p->ln_eps > 0.0f) || p->ln_eps > 1.0f ||
        p->threads > BM_GNN_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    for (uint32_t l = 0u; l < p->n_layers; l++) {
        const bm_gnn_layer_desc *d = &p->layer[l];
        if (d->kind < BM_GNN_LAYER_GCN || d->kind > BM_GNN_LAYER_GATV2 ||
            !valid_act(d->act) || d->residual > 1u || d->layer_norm > 1u) {
            return BM_ERR_ARG;
        }
        if (d->f_in == 0u || d->f_in > BM_GNN_MAX_DENSE_FEAT ||
            d->f_out == 0u || d->f_out > BM_GNN_MAX_DENSE_FEAT) {
            return BM_ERR_RANGE;
        }
        if (l > 0u && d->f_in != p->layer[l - 1u].f_out) return BM_ERR_ARG;
        if (d->residual && d->f_in != d->f_out) return BM_ERR_ARG;
        if (d->kind == BM_GNN_LAYER_SAGE && !valid_agg(d->agg)) {
            return BM_ERR_ARG;
        }
        if (d->kind == BM_GNN_LAYER_GATV2) {
            if (!isfinite(d->neg_slope)) return BM_ERR_NONFINITE;
            if (d->heads == 0u || d->heads > BM_GNN_MAX_HEADS ||
                d->f_out % d->heads != 0u ||
                d->f_out / d->heads > BM_GNN_MAX_HEAD_DIM ||
                d->neg_slope < 0.0f || d->neg_slope > 1.0f) {
                return BM_ERR_RANGE;
            }
        }
    }
    return BM_OK;
}

static size_t layer_floats(const bm_gnn_layer_desc *d)
{
    size_t fi = d->f_in, fo = d->f_out, n = 0u;
    switch (d->kind) {
    case BM_GNN_LAYER_GCN: n = fo * fi + fo; break;
    case BM_GNN_LAYER_SAGE: n = 2u * fo * fi + fo; break;
    case BM_GNN_LAYER_GATV2: n = 2u * fo * fi + 2u * fo; break;
    }
    if (d->layer_norm) n += 2u * fo;
    return n;
}

size_t bm_gnn_layer_weight_count(const bm_gnn_layer_params *p)
{
    if (bm_gnn_layer_params_check(p) != BM_OK) return 0u;
    size_t n = 0u;
    for (uint32_t l = 0u; l < p->n_layers; l++) n += layer_floats(&p->layer[l]);
    return n;
}

// ---------------------------------------------------------------------------
// Row reduction: SpMM (gather X[col]) and scatter (edge rows src[e])
// ---------------------------------------------------------------------------

enum { RR_SUM = 0, RR_MAX = 1, RR_MIN = 2 };

typedef struct rr_job {
    const uint32_t *rp, *ci;
    const float *x;   // gather source [n_src, F] or edge source [E, F]
    const float *w;   // optional edge weights
    float *y;         // output row i lives at y + (i - row0) * ldy
    uint32_t *arg;
    uint32_t F, row0;
    size_t ldy;
    int gather;       // 1: x[col[e]], 0: x[e]
    int op;           // RR_SUM / RR_MAX / RR_MIN
    int post;         // 0 none, 1 mean, 2 gcn
    int gcn_edge;     // scale edges by dinv(j)
    const uint32_t *bounds;
    uint32_t flags[BM_SME_MAX_THREADS];
} rr_job;

static inline const float *rr_src(const rr_job *j, uint32_t e)
{
    size_t row = j->gather ? (size_t)j->ci[e] : (size_t)e;
    return j->x + row * (size_t)j->F;
}

// Sum rows: BWQ quads at feature f0, accumulating into yr when not first.
#define RR_SUM_BLOCK(BWQ)                                                      \
    static void rr_sum_q##BWQ(const rr_job *j, uint32_t e0, uint32_t e1,       \
                              const float *coef, size_t f0, float post,        \
                              int first, float *yr, uint32x4_t *okin,          \
                              uint32x4_t *okout)                               \
    {                                                                          \
        float32x4_t acc[BWQ];                                                  \
        for (int q = 0; q < BWQ; q++) {                                        \
            acc[q] = first ? vdupq_n_f32(0.0f) : vld1q_f32(yr + f0 + 4 * q);  \
        }                                                                      \
        for (uint32_t e = e0; e < e1; e++) {                                   \
            if (e + 8u < e1) __builtin_prefetch(rr_src(j, e + 8u) + f0);       \
            const float *s = rr_src(j, e) + f0;                                \
            const float c = coef != NULL ? coef[e - e0] : post;                \
            for (int q = 0; q < BWQ; q++) {                                    \
                float32x4_t v = vld1q_f32(s + 4 * q);                          \
                *okin = vandq_u32(*okin, in_ok(v));                            \
                acc[q] = vfmaq_n_f32(acc[q], v, c);                            \
            }                                                                  \
        }                                                                      \
        for (int q = 0; q < BWQ; q++) {                                        \
            *okout = vandq_u32(*okout, out_ok(acc[q]));                        \
            vst1q_f32(yr + f0 + 4 * q, acc[q]);                                \
        }                                                                      \
    }

RR_SUM_BLOCK(16)
RR_SUM_BLOCK(4)
RR_SUM_BLOCK(1)

// Max/min rows with first-occurrence arg tracking.
#define RR_EXT_BLOCK(BWQ)                                                      \
    static void rr_ext_q##BWQ(const rr_job *j, uint32_t e0, uint32_t e1,       \
                              const float *coef, size_t f0, int first,         \
                              float *yr, uint32_t *ar, uint32x4_t *okin,       \
                              uint32x4_t *okout)                               \
    {                                                                          \
        const int is_max = (j->op == RR_MAX);                                  \
        float32x4_t acc[BWQ];                                                  \
        uint32x4_t idx[BWQ];                                                   \
        for (int q = 0; q < BWQ; q++) {                                        \
            if (first) {                                                       \
                acc[q] = vdupq_n_f32(is_max ? -INFINITY : INFINITY);           \
                idx[q] = vdupq_n_u32(BM_GNN_ARG_NONE);                         \
            } else {                                                           \
                acc[q] = vld1q_f32(yr + f0 + 4 * q);                           \
                idx[q] = ar != NULL ? vld1q_u32(ar + f0 + 4 * q)               \
                                    : vdupq_n_u32(BM_GNN_ARG_NONE);            \
            }                                                                  \
        }                                                                      \
        for (uint32_t e = e0; e < e1; e++) {                                   \
            const float *s = rr_src(j, e) + f0;                                \
            const float c = coef != NULL ? coef[e - e0] : 1.0f;                \
            const uint32x4_t ev = vdupq_n_u32(e);                              \
            for (int q = 0; q < BWQ; q++) {                                    \
                float32x4_t v = vld1q_f32(s + 4 * q);                          \
                *okin = vandq_u32(*okin, in_ok(v));                            \
                v = vmulq_n_f32(v, c);                                         \
                uint32x4_t better =                                            \
                    is_max ? vcgtq_f32(v, acc[q]) : vcltq_f32(v, acc[q]);      \
                acc[q] = vbslq_f32(better, v, acc[q]);                         \
                idx[q] = vbslq_u32(better, ev, idx[q]);                        \
            }                                                                  \
        }                                                                      \
        for (int q = 0; q < BWQ; q++) {                                        \
            float32x4_t r = e1 > e0 ? acc[q] : vdupq_n_f32(0.0f);              \
            *okout = vandq_u32(*okout, out_ok(r));                             \
            vst1q_f32(yr + f0 + 4 * q, r);                                     \
            if (ar != NULL) vst1q_u32(ar + f0 + 4 * q, idx[q]);                \
        }                                                                      \
    }

RR_EXT_BLOCK(8)
RR_EXT_BLOCK(1)

static uint32_t rr_scalar_tail(const rr_job *j, uint32_t e0, uint32_t e1,
                               const float *coef, size_t f0, float post,
                               int first, float *yr, uint32_t *ar)
{
    uint32_t fl = 0u;
    const int sum = (j->op == RR_SUM);
    for (size_t f = f0; f < j->F; f++) {
        float acc;
        uint32_t best = BM_GNN_ARG_NONE;
        if (!first) {
            acc = yr[f];
            if (ar != NULL) best = ar[f];
        } else {
            acc = sum ? 0.0f : (j->op == RR_MAX ? -INFINITY : INFINITY);
        }
        for (uint32_t e = e0; e < e1; e++) {
            float v = rr_src(j, e)[f];
            fl |= classify_val(v);
            if (sum) {
                acc = fmaf(v, coef != NULL ? coef[e - e0] : post, acc);
            } else {
                float m = v * (coef != NULL ? coef[e - e0] : 1.0f);
                if (j->op == RR_MAX ? (m > acc) : (m < acc)) {
                    acc = m;
                    best = e;
                }
            }
        }
        float r = (sum || e1 > e0) ? acc : 0.0f;
        if (!isfinite(r)) fl |= GNN_F_NONFINITE;
        yr[f] = r;
        if (ar != NULL) ar[f] = best;
    }
    return fl;
}

typedef struct rr_scratch {
    float coef[GNN_COEF_CAP];
    float part[BM_GNN_MAX_FEAT];
    double acc[BM_GNN_MAX_FEAT];
} rr_scratch;

// One output row. Coefficients fold the edge weight, the GCN source factor,
// and the MEAN or GCN row factor, so sums never rescale after the fact. A sum
// row longer than BM_GNN_HUB_DEGREE reduces in chunks of that many edges whose
// float partials add up in double, matching the GPU hub segments and keeping
// float accuracy at any degree.
static uint32_t rr_row(const rr_job *j, uint32_t i, rr_scratch *rs)
{
    const uint32_t e0 = j->rp[i], e1 = j->rp[i + 1u];
    const uint32_t deg = e1 - e0;
    const size_t F = j->F;
    float *yr = j->y + (size_t)(i - j->row0) * j->ldy;
    uint32_t *ar = j->arg != NULL ? j->arg + (size_t)i * F : NULL;
    uint32_t fl = 0u;
    uint32x4_t okin = vdupq_n_u32(~0u), okout = vdupq_n_u32(~0u);
    const int sum = (j->op == RR_SUM);
    float post = 1.0f;
    if (j->post == 1) post = deg > 0u ? 1.0f / (float)deg : 0.0f;
    if (j->post == 2) post = dinv_of(j->rp, i);
    const int need_coef = (j->w != NULL || j->gcn_edge);
    const int hub = sum && deg > BM_GNN_HUB_DEGREE;
    float *coefbuf = rs->coef;
    float *dst = hub ? rs->part : yr;
    uint32_t c0 = e0;
    int first = 1;
    do {
        uint32_t c1 = e1;
        const float *coef = NULL;
        if (hub && c1 - c0 > BM_GNN_HUB_DEGREE) c1 = c0 + BM_GNN_HUB_DEGREE;
        if (need_coef) {
            if (c1 - c0 > GNN_COEF_CAP) c1 = c0 + GNN_COEF_CAP;
            for (uint32_t e = c0; e < c1; e++) {
                float c = sum ? post : 1.0f;
                if (j->w != NULL) {
                    fl |= classify_val(j->w[e]);
                    c *= j->w[e];
                }
                if (j->gcn_edge) c *= dinv_of(j->rp, j->ci[e]);
                coefbuf[e - c0] = c;
            }
            coef = coefbuf;
        }
        size_t f = 0u;
        if (sum) {
            const int fs = hub ? 1 : first;
            for (; f + 64u <= F; f += 64u) {
                rr_sum_q16(j, c0, c1, coef, f, post, fs, dst, &okin, &okout);
            }
            for (; f + 16u <= F; f += 16u) {
                rr_sum_q4(j, c0, c1, coef, f, post, fs, dst, &okin, &okout);
            }
            for (; f + 4u <= F; f += 4u) {
                rr_sum_q1(j, c0, c1, coef, f, post, fs, dst, &okin, &okout);
            }
            if (f < F) {
                fl |= rr_scalar_tail(j, c0, c1, coef, f, post, fs, dst, NULL);
            }
            if (hub) {
                for (size_t q = 0u; q < F; q++) {
                    rs->acc[q] = (first ? 0.0 : rs->acc[q]) + (double)dst[q];
                }
            }
            f = F;
        } else {
            for (; f + 32u <= F; f += 32u) {
                rr_ext_q8(j, c0, c1, coef, f, first, yr, ar, &okin, &okout);
            }
            for (; f + 4u <= F; f += 4u) {
                rr_ext_q1(j, c0, c1, coef, f, first, yr, ar, &okin, &okout);
            }
        }
        if (f < F) {
            fl |= rr_scalar_tail(j, c0, c1, coef, f, post, first, yr, ar);
        }
        first = 0;
        c0 = c1;
    } while (c0 < e1);
    if (hub) {
        for (size_t q = 0u; q < F; q++) {
            const float r = (float)rs->acc[q];
            if (!isfinite(r)) fl |= GNN_F_NONFINITE;
            yr[q] = r;
        }
    }
    if (!all_ok(okin)) {
        for (uint32_t e = e0; e < e1; e++) fl |= classify_span(rr_src(j, e), F);
    }
    if (!all_ok(okout)) fl |= GNN_F_NONFINITE;
    return fl;
}

static void rr_worker(void *ctx, uint32_t t)
{
    rr_job *j = (rr_job *)ctx;
    rr_scratch rs;
    uint32_t fl = 0u;
    for (uint32_t i = j->bounds[t]; i < j->bounds[t + 1u]; i++) {
        fl |= rr_row(j, i, &rs);
    }
    j->flags[t] = fl;
}

static bm_status rr_run(rr_job *j, uint32_t r0, uint32_t r1, uint32_t threads)
{
    if (r1 <= r0) return BM_OK;
    uint64_t work = ((uint64_t)(j->rp[r1] - j->rp[r0]) + (r1 - r0)) * j->F;
    uint32_t nt = gnn_threads(threads, work);
    if (nt > r1 - r0) nt = r1 - r0;
    uint32_t bounds[BM_SME_MAX_THREADS + 1u];
    row_bounds(j->rp, r0, r1, nt, bounds);
    j->bounds = bounds;
    memset(j->flags, 0, sizeof j->flags);
    if (nt == 1u) {
        rr_worker(j, 0u);
    } else {
        bm_sme_pool_run(rr_worker, j, nt);
    }
    uint32_t fl = 0u;
    for (uint32_t t = 0u; t < nt; t++) fl |= j->flags[t];
    return flags_status(fl);
}

static void rr_spmm_setup(rr_job *j, const gnn_csr *c, const float *x,
                          const float *w, float *y, uint32_t F, bm_gnn_agg agg)
{
    memset(j, 0, sizeof *j);
    j->rp = c->rp;
    j->ci = c->ci;
    j->x = x;
    j->w = w;
    j->y = y;
    j->F = F;
    j->ldy = F;
    j->gather = 1;
    j->op = agg == BM_GNN_AGG_MAX ? RR_MAX : RR_SUM;
    j->post = agg == BM_GNN_AGG_MEAN ? 1 : (agg == BM_GNN_AGG_GCN_SYM ? 2 : 0);
    j->gcn_edge = (agg == BM_GNN_AGG_GCN_SYM);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gnn_spmm_rows(const bm_gnn_graph *g, const float *x, const float *w,
                     float *y, const bm_gnn_spmm_params *p, uint32_t r0,
                     uint32_t r1)
{
    gnn_csr c;
    if (!get_csr(g, &c)) return BM_ERR_ARG;
    rr_job j;
    rr_spmm_setup(&j, &c, x, w, y, p->feat, p->agg);
    return rr_run(&j, r0, r1, p->threads);
}

bm_status bm_cpu_gnn_spmm_f32(const bm_gnn_graph *g, const float *x,
                              const float *w, float *y,
                              const bm_gnn_spmm_params *p)
{
    bm_status st = bm_gnn_spmm_params_check(p);
    if (st != BM_OK) return st;
    gnn_csr c;
    if (!get_csr(g, &c) || x == NULL || y == NULL) return BM_ERR_ARG;
    if (p->agg == BM_GNN_AGG_GCN_SYM && c.n_src != c.n_dst) return BM_ERR_ARG;
    size_t xb, yb, wb = (size_t)c.n_edges * 4u;
    if (mul_ov((size_t)c.n_src * p->feat, 4u, &xb) ||
        mul_ov((size_t)c.n_dst * p->feat, 4u, &yb)) {
        return BM_ERR_RANGE;
    }
    if (overlap(y, yb, x, xb) || (w != NULL && overlap(y, yb, w, wb))) {
        return BM_ERR_ARG;
    }
    return bm_cpu_gnn_spmm_rows(g, x, w, y, p, 0u, c.n_dst);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gnn_scatter_rows(const bm_gnn_graph *g, const float *src, float *out,
                        uint32_t *arg, const bm_gnn_scatter_params *p,
                        uint32_t r0, uint32_t r1)
{
    gnn_csr c;
    if (!get_csr(g, &c)) return BM_ERR_ARG;
    rr_job j;
    memset(&j, 0, sizeof j);
    j.rp = c.rp;
    j.ci = c.ci;
    j.x = src;
    j.y = out;
    j.arg = arg;
    j.F = p->feat;
    j.ldy = p->feat;
    j.gather = 0;
    j.op = p->reduce == BM_GNN_REDUCE_MAX
               ? RR_MAX
               : (p->reduce == BM_GNN_REDUCE_MIN ? RR_MIN : RR_SUM);
    j.post = p->reduce == BM_GNN_REDUCE_MEAN ? 1 : 0;
    return rr_run(&j, r0, r1, p->threads);
}

bm_status bm_cpu_gnn_scatter_f32(const bm_gnn_graph *g, const float *src,
                                 float *out, uint32_t *arg,
                                 const bm_gnn_scatter_params *p)
{
    bm_status st = bm_gnn_scatter_params_check(p);
    if (st != BM_OK) return st;
    gnn_csr c;
    if (!get_csr(g, &c) || out == NULL || (src == NULL && c.n_edges > 0u)) {
        return BM_ERR_ARG;
    }
    if (arg != NULL && (p->reduce == BM_GNN_REDUCE_SUM ||
                        p->reduce == BM_GNN_REDUCE_MEAN)) {
        return BM_ERR_ARG;
    }
    size_t sb, ob;
    if (mul_ov((size_t)c.n_edges * p->feat, 4u, &sb) ||
        mul_ov((size_t)c.n_dst * p->feat, 4u, &ob)) {
        return BM_ERR_RANGE;
    }
    if (overlap(out, ob, src, sb) || overlap(arg, ob, src, sb) ||
        overlap(arg, ob, out, ob)) {
        return BM_ERR_ARG;
    }
    return bm_cpu_gnn_scatter_rows(g, src, out, arg, p, 0u, c.n_dst);
}

// ---------------------------------------------------------------------------
// Dense transforms: y[m, n] = x[m, k] W^T (+ bias, act) through SME2
// ---------------------------------------------------------------------------

static uint32_t transpose_w(const float *w, size_t n, size_t k, float *wt,
                            size_t ldt, size_t col0)
{
    uint32_t fl = 0u;
    for (size_t r = 0u; r < n; r++) {
        const float *src = w + r * k;
        for (size_t c = 0u; c < k; c++) {
            float v = src[c];
            fl |= classify_val(v);
            wt[c * ldt + col0 + r] = v;
        }
    }
    return fl;
}

typedef struct epi_job {
    float *y;
    const float *res; // residual rows or NULL
    const float *bias, *gamma, *beta;
    uint32_t n, ld_res;
    bm_gnn_act act;
    int ln;
    float eps;
    const uint32_t *bounds;
    uint32_t flags[BM_SME_MAX_THREADS];
} epi_job;

static uint32_t epi_row(const epi_job *j, size_t r)
{
    float *y = j->y + r * j->n;
    const float *res = j->res != NULL ? j->res + r * j->ld_res : NULL;
    const size_t n = j->n;
    uint32_t fl = 0u;
    if (j->bias != NULL || res != NULL) {
        for (size_t f = 0u; f < n; f++) {
            float v = y[f];
            if (j->bias != NULL) v += j->bias[f];
            if (res != NULL) v += res[f];
            y[f] = v;
        }
    }
    if (j->ln) {
        double mu = 0.0, var = 0.0;
        for (size_t f = 0u; f < n; f++) mu += (double)y[f];
        mu /= (double)n;
        for (size_t f = 0u; f < n; f++) {
            double d = (double)y[f] - mu;
            var += d * d;
        }
        var /= (double)n;
        if (!isfinite(mu) || !isfinite(var)) fl |= GNN_F_NONFINITE;
        float inv = (float)(1.0 / sqrt(var + (double)j->eps));
        if (!isfinite(inv)) fl |= GNN_F_NONFINITE;
        float muf = (float)mu;
        for (size_t f = 0u; f < n; f++) {
            y[f] = (y[f] - muf) * inv * j->gamma[f] + j->beta[f];
        }
    }
    size_t f = 0u;
    uint32x4_t ok = vdupq_n_u32(~0u);
    for (; f + 4u <= n; f += 4u) {
        float32x4_t pre = vld1q_f32(y + f);
        uint32x4_t pok = out_ok(pre);
        float32x4_t v = vbslq_f32(pok, act4(pre, j->act), pre);
        ok = vandq_u32(ok, vandq_u32(pok, out_ok(v)));
        vst1q_f32(y + f, v);
    }
    for (; f < n; f++) {
        float pre = y[f];
        float v = isfinite(pre) ? act_scalar(pre, j->act) : pre;
        if (!isfinite(pre) || !isfinite(v)) fl |= GNN_F_NONFINITE;
        y[f] = v;
    }
    if (!all_ok(ok)) fl |= GNN_F_NONFINITE;
    return fl;
}

static void epi_worker(void *ctx, uint32_t t)
{
    epi_job *j = (epi_job *)ctx;
    uint32_t fl = 0u;
    for (uint32_t r = j->bounds[t]; r < j->bounds[t + 1u]; r++) {
        fl |= epi_row(j, r);
    }
    j->flags[t] = fl;
}

static bm_status epi_run(epi_job *j, uint32_t rows, uint32_t threads)
{
    if (rows == 0u) return BM_OK;
    uint32_t nt = gnn_threads(threads, (uint64_t)rows * j->n);
    if (nt > rows) nt = rows;
    uint32_t bounds[BM_SME_MAX_THREADS + 1u];
    for (uint32_t t = 0u; t <= nt; t++) {
        bounds[t] = (uint32_t)(((uint64_t)rows * t) / nt);
    }
    j->bounds = bounds;
    memset(j->flags, 0, sizeof j->flags);
    if (nt == 1u) {
        epi_worker(j, 0u);
    } else {
        bm_sme_pool_run(epi_worker, j, nt);
    }
    uint32_t fl = 0u;
    for (uint32_t t = 0u; t < nt; t++) fl |= j->flags[t];
    return flags_status(fl);
}

static uint32_t copy_checked(float *dst, const float *src, size_t n)
{
    size_t i = 0u;
    uint32x4_t ok = vdupq_n_u32(~0u);
    for (; i + 4u <= n; i += 4u) {
        float32x4_t v = vld1q_f32(src + i);
        ok = vandq_u32(ok, in_ok(v));
        vst1q_f32(dst + i, v);
    }
    uint32_t fl = 0u;
    for (; i < n; i++) {
        dst[i] = src[i];
        fl |= classify_val(src[i]);
    }
    if (!all_ok(ok)) fl |= classify_span(src, n);
    return fl;
}

// SAGE over rows [r0, r1) in chunks: A = [AGG(X) | X] per chunk row, one SME2
// GEMM against [W_neigh^T ; W_self^T], then bias and activation.
__attribute__((visibility("hidden"))) size_t
bm_cpu_gnn_sage_scratch_bytes(const bm_gnn_sage_params *p, uint32_t rows)
{
    size_t k2 = 2u * (size_t)p->f_in;
    size_t chunk = GNN_CPU_CHUNK_BYTES / (k2 * 4u);
    if (chunk < 1u) chunk = 1u;
    if (chunk > rows) chunk = rows > 0u ? rows : 1u;
    return (chunk * k2 + k2 * (size_t)p->f_out) * 4u;
}

typedef struct sage_cat_job {
    rr_job rr;
    const float *x;
    const uint32_t *bounds;
    uint32_t flags[BM_SME_MAX_THREADS];
} sage_cat_job;

static void sage_cat_worker(void *ctx, uint32_t t)
{
    sage_cat_job *j = (sage_cat_job *)ctx;
    rr_scratch rs;
    uint32_t fl = 0u;
    const size_t fi = j->rr.F;
    for (uint32_t i = j->bounds[t]; i < j->bounds[t + 1u]; i++) {
        fl |= rr_row(&j->rr, i, &rs);
        fl |= copy_checked(j->rr.y + (size_t)(i - j->rr.row0) * j->rr.ldy + fi,
                           j->x + (size_t)i * fi, fi);
    }
    j->flags[t] = fl;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gnn_sage_rows(const bm_gnn_graph *g, const float *x, const float *w,
                     const float *wn, const float *ws, const float *bias,
                     float *y, const bm_gnn_sage_params *p, uint32_t r0,
                     uint32_t r1, void *scratch, size_t scratch_bytes)
{
    gnn_csr c;
    if (!get_csr(g, &c)) return BM_ERR_ARG;
    if (r1 <= r0) return BM_OK;
    const size_t fi = p->f_in, fo = p->f_out, k2 = 2u * fi;
    const size_t need = bm_cpu_gnn_sage_scratch_bytes(p, r1 - r0);
    int slot = -1;
    void *mem = scratch;
    if (mem == NULL || scratch_bytes < need) {
        mem = scratch_borrow(need, &slot);
        if (mem == NULL) return BM_ERR_MEMORY;
    }
    float *wcat = (float *)mem;
    float *acat = wcat + k2 * fo;
    size_t chunk = (need / 4u - k2 * fo) / k2;
    uint32_t fl = transpose_w(wn, fo, fi, wcat, fo, 0u);
    // W_self^T sits below W_neigh^T: rows f_in .. 2 f_in - 1 of wcat.
    fl |= transpose_w(ws, fo, fi, wcat + fi * fo, fo, 0u);
    if (bias != NULL) fl |= classify_span(bias, fo);
    bm_status st = flags_status(fl);
    for (uint32_t q0 = r0; st == BM_OK && q0 < r1;) {
        uint32_t q1 = (uint32_t)((size_t)q0 + chunk < r1 ? q0 + chunk : r1);
        sage_cat_job sj;
        memset(&sj, 0, sizeof sj);
        rr_spmm_setup(&sj.rr, &c, x, w, acat, p->f_in, p->agg);
        sj.rr.ldy = k2;
        sj.rr.row0 = q0;
        sj.x = x;
        uint64_t work = ((uint64_t)(c.rp[q1] - c.rp[q0]) + (q1 - q0)) * fi;
        uint32_t nt = gnn_threads(p->threads, work);
        if (nt > q1 - q0) nt = q1 - q0;
        uint32_t bounds[BM_SME_MAX_THREADS + 1u];
        row_bounds(c.rp, q0, q1, nt, bounds);
        sj.bounds = bounds;
        if (nt == 1u) {
            sage_cat_worker(&sj, 0u);
        } else {
            bm_sme_pool_run(sage_cat_worker, &sj, nt);
        }
        uint32_t cf = 0u;
        for (uint32_t t = 0u; t < nt; t++) cf |= sj.flags[t];
        st = flags_status(cf);
        if (st != BM_OK) break;
        float *yc = y + (size_t)q0 * fo;
        st = bm_sme_sgemm(q1 - q0, fo, k2, acat, wcat, yc, p->threads);
        if (st != BM_OK) break;
        epi_job ej;
        memset(&ej, 0, sizeof ej);
        ej.y = yc;
        ej.bias = bias;
        ej.n = (uint32_t)fo;
        ej.act = p->act;
        st = epi_run(&ej, q1 - q0, p->threads);
        q0 = q1;
    }
    if (mem != scratch) scratch_release(slot, mem);
    return st;
}

bm_status bm_cpu_gnn_sage_f32(const bm_gnn_graph *g, const float *x,
                              const float *w, const float *wn, const float *ws,
                              const float *bias, float *y,
                              const bm_gnn_sage_params *p)
{
    bm_status st = bm_gnn_sage_params_check(p);
    if (st != BM_OK) return st;
    gnn_csr c;
    if (!get_csr(g, &c) || x == NULL || wn == NULL || ws == NULL ||
        y == NULL) {
        return BM_ERR_ARG;
    }
    if (c.n_dst > c.n_src) return BM_ERR_ARG;
    if (p->agg == BM_GNN_AGG_GCN_SYM && c.n_src != c.n_dst) return BM_ERR_ARG;
    size_t xb, yb, wb;
    if (mul_ov((size_t)c.n_src * p->f_in, 4u, &xb) ||
        mul_ov((size_t)c.n_dst * p->f_out, 4u, &yb) ||
        mul_ov((size_t)p->f_out * p->f_in, 4u, &wb)) {
        return BM_ERR_RANGE;
    }
    if (overlap(y, yb, x, xb) || overlap(y, yb, wn, wb) ||
        overlap(y, yb, ws, wb) || overlap(y, yb, bias, p->f_out * 4u) ||
        (w != NULL && overlap(y, yb, w, (size_t)c.n_edges * 4u))) {
        return BM_ERR_ARG;
    }
    return bm_cpu_gnn_sage_rows(g, x, w, wn, ws, bias, y, p, 0u, c.n_dst, NULL,
                                0u);
}

// ---------------------------------------------------------------------------
// GATv2 forward: per row, all heads, online softmax in registers
// ---------------------------------------------------------------------------

typedef struct gat_job {
    const uint32_t *rp, *ci, *trp, *tci;
    const float *q, *k, *v, *a, *out_in, *lse_in, *dout;
    float *out, *lse, *alpha;
    float *dq, *dk, *dv;
    float *delta;
    double *da_thr;
    uint32_t H, D;
    float slope;
    const uint32_t *bounds;
    const uint32_t *sbounds;
    uint32_t flags[BM_SME_MAX_THREADS];
} gat_job;

static inline float dot_lrelu(const float *a, const float *q, const float *k,
                              uint32_t D, float slope, uint32x4_t *ok)
{
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t sl = vdupq_n_f32(slope);
    uint32_t d = 0u;
    for (; d + 8u <= D; d += 8u) {
        float32x4_t k0 = vld1q_f32(k + d), k1 = vld1q_f32(k + d + 4u);
        *ok = vandq_u32(*ok, vandq_u32(in_ok(k0), in_ok(k1)));
        float32x4_t z0 = vaddq_f32(vld1q_f32(q + d), k0);
        float32x4_t z1 = vaddq_f32(vld1q_f32(q + d + 4u), k1);
        z0 = vmaxq_f32(z0, vmulq_f32(z0, sl));
        z1 = vmaxq_f32(z1, vmulq_f32(z1, sl));
        s0 = vfmaq_f32(s0, vld1q_f32(a + d), z0);
        s1 = vfmaq_f32(s1, vld1q_f32(a + d + 4u), z1);
    }
    for (; d + 4u <= D; d += 4u) {
        float32x4_t k0 = vld1q_f32(k + d);
        *ok = vandq_u32(*ok, in_ok(k0));
        float32x4_t z0 = vaddq_f32(vld1q_f32(q + d), k0);
        z0 = vmaxq_f32(z0, vmulq_f32(z0, sl));
        s0 = vfmaq_f32(s0, vld1q_f32(a + d), z0);
    }
    float s = vaddvq_f32(vaddq_f32(s0, s1));
    for (; d < D; d++) {
        if (classify_val(k[d])) *ok = vdupq_n_u32(0u);
        s = fmaf(a[d], lrelu(q[d] + k[d], slope), s);
    }
    return s;
}

static inline void axpby(float *acc, float sc, float p, const float *v,
                         uint32_t D, uint32x4_t *ok)
{
    uint32_t d = 0u;
    for (; d + 4u <= D; d += 4u) {
        float32x4_t x = vld1q_f32(v + d);
        *ok = vandq_u32(*ok, in_ok(x));
        float32x4_t r = vmulq_n_f32(vld1q_f32(acc + d), sc);
        vst1q_f32(acc + d, vfmaq_n_f32(r, x, p));
    }
    for (; d < D; d++) {
        if (classify_val(v[d])) *ok = vdupq_n_u32(0u);
        acc[d] = fmaf(p, v[d], acc[d] * sc);
    }
}

static inline void exp_heads(const float *x, float *y, uint32_t H)
{
    uint32_t h = 0u;
    for (; h + 4u <= H; h += 4u) vst1q_f32(y + h, neon_exp4(vld1q_f32(x + h)));
    for (; h < H; h++) y[h] = expf(x[h]);
}

static uint32_t classify_row_inputs(const gat_job *j, uint32_t i)
{
    const size_t HD = (size_t)j->H * j->D;
    uint32_t fl = classify_span(j->q + (size_t)i * HD, HD);
    for (uint32_t e = j->rp[i]; e < j->rp[i + 1u]; e++) {
        size_t s = (size_t)j->ci[e] * HD;
        fl |= classify_span(j->k + s, HD);
        if (j->v != NULL) fl |= classify_span(j->v + s, HD);
    }
    return fl ? fl : GNN_F_RANGE;
}

// Rows longer than BM_GNN_HUB_DEGREE run in segments of that many edges, each
// with its own float online softmax, merged in order into double totals: the
// split the GPU hub path uses, and float-accurate at any degree.
static uint32_t gat_fwd_row(const gat_job *j, uint32_t i, float *acc,
                            double *accd)
{
    const uint32_t H = j->H, D = j->D;
    const size_t HD = (size_t)H * D;
    const uint32_t e0 = j->rp[i], e1 = j->rp[i + 1u];
    const int segmented = e1 - e0 > BM_GNN_HUB_DEGREE;
    const float *qi = j->q + (size_t)i * HD;
    float m[BM_GNN_MAX_HEADS], s[BM_GNN_MAX_HEADS], l[BM_GNN_MAX_HEADS];
    float t[BM_GNN_MAX_HEADS], sc[BM_GNN_MAX_HEADS], pp[BM_GNN_MAX_HEADS];
    double md[BM_GNN_MAX_HEADS], sd[BM_GNN_MAX_HEADS];
    uint32x4_t ok = vdupq_n_u32(~0u);
    uint32_t fl = 0u;
    for (uint32_t h = 0u; h < H; h++) {
        m[h] = -INFINITY;
        s[h] = 0.0f;
        md[h] = -INFINITY;
        sd[h] = 0.0;
    }
    memset(acc, 0, HD * sizeof(float));
    if (segmented) memset(accd, 0, HD * sizeof(double));
    uint32x4_t qok = vdupq_n_u32(~0u);
    for (size_t d = 0u; d + 4u <= HD; d += 4u) {
        qok = vandq_u32(qok, in_ok(vld1q_f32(qi + d)));
    }
    for (size_t d = HD & ~(size_t)3u; d < HD; d++) {
        if (classify_val(qi[d])) qok = vdupq_n_u32(0u);
    }
    ok = vandq_u32(ok, qok);
    for (uint32_t sb = e0; sb < e1; sb += BM_GNN_HUB_DEGREE) {
        const uint32_t se =
            e1 - sb > BM_GNN_HUB_DEGREE ? sb + BM_GNN_HUB_DEGREE : e1;
        if (sb > e0) {
            for (uint32_t h = 0u; h < H; h++) {
                m[h] = -INFINITY;
                s[h] = 0.0f;
            }
            memset(acc, 0, HD * sizeof(float));
        }
        for (uint32_t e = sb; e < se; e++) {
            const size_t jo = (size_t)j->ci[e] * HD;
            if (e + 2u < e1) {
                __builtin_prefetch(j->k + (size_t)j->ci[e + 2u] * HD);
                __builtin_prefetch(j->v + (size_t)j->ci[e + 2u] * HD);
            }
            for (uint32_t h = 0u; h < H; h++) {
                l[h] = dot_lrelu(j->a + (size_t)h * D, qi + (size_t)h * D,
                                 j->k + jo + (size_t)h * D, D, j->slope, &ok);
                if (j->alpha != NULL) j->alpha[(size_t)e * H + h] = l[h];
            }
            for (uint32_t h = 0u; h < H; h++) {
                float mn = l[h] > m[h] ? l[h] : m[h];
                t[h] = m[h] - mn;
                pp[h] = l[h] - mn;
                m[h] = mn;
            }
            exp_heads(t, sc, H);
            exp_heads(pp, t, H);
            for (uint32_t h = 0u; h < H; h++) {
                s[h] = s[h] * sc[h] + t[h];
                axpby(acc + (size_t)h * D, sc[h], t[h],
                      j->v + jo + (size_t)h * D, D, &ok);
            }
        }
        if (!segmented) break;
        for (uint32_t h = 0u; h < H; h++) {
            const double mn = (double)m[h] > md[h] ? (double)m[h] : md[h];
            const double a1 = sd[h] > 0.0 ? exp(md[h] - mn) : 0.0;
            const double a2 = exp((double)m[h] - mn);
            sd[h] = sd[h] * a1 + (double)s[h] * a2;
            double *ad = accd + (size_t)h * D;
            const float *af = acc + (size_t)h * D;
            for (uint32_t d = 0u; d < D; d++) {
                ad[d] = ad[d] * a1 + (double)af[d] * a2;
            }
            md[h] = mn;
        }
    }
    float *oi = j->out + (size_t)i * HD;
    for (uint32_t h = 0u; h < H; h++) {
        if (segmented) {
            const double inv = 1.0 / sd[h];
            for (uint32_t d = 0u; d < D; d++) {
                float r = (float)(accd[(size_t)h * D + d] * inv);
                if (!isfinite(r)) fl |= GNN_F_NONFINITE;
                oi[(size_t)h * D + d] = r;
            }
            l[h] = (float)(md[h] + log(sd[h]));
        } else {
            float inv = e1 > e0 ? 1.0f / s[h] : 0.0f;
            for (uint32_t d = 0u; d < D; d++) {
                float r = acc[(size_t)h * D + d] * inv;
                if (!isfinite(r)) fl |= GNN_F_NONFINITE;
                oi[(size_t)h * D + d] = r;
            }
            l[h] = e1 > e0 ? m[h] + logf(s[h]) : -INFINITY;
        }
        if (e1 > e0 && !isfinite(l[h])) fl |= GNN_F_NONFINITE;
        if (j->lse != NULL) j->lse[(size_t)i * H + h] = l[h];
    }
    if (j->alpha != NULL) {
        for (uint32_t e = e0; e < e1; e++) {
            float *ar = j->alpha + (size_t)e * H;
            for (uint32_t h = 0u; h < H; h++) t[h] = ar[h] - l[h];
            exp_heads(t, ar, H);
        }
    }
    if (!all_ok(ok)) fl |= classify_row_inputs(j, i);
    return fl;
}

static void gat_fwd_worker(void *ctx, uint32_t t)
{
    gat_job *j = (gat_job *)ctx;
    float acc[BM_GNN_MAX_HEADS * BM_GNN_MAX_HEAD_DIM];
    double accd[BM_GNN_MAX_HEADS * BM_GNN_MAX_HEAD_DIM];
    uint32_t fl = 0u;
    for (uint32_t i = j->bounds[t]; i < j->bounds[t + 1u]; i++) {
        fl |= gat_fwd_row(j, i, acc, accd);
    }
    j->flags[t] = fl;
}

static uint32_t run_rows(void (*worker)(void *, uint32_t), void *job,
                         const uint32_t *rp, uint32_t r0, uint32_t r1,
                         uint64_t cost, uint32_t threads, uint32_t *bounds,
                         const uint32_t **bslot, uint32_t *flags)
{
    if (r1 <= r0) return 0u;
    uint64_t work = ((uint64_t)(rp[r1] - rp[r0]) + (r1 - r0)) * cost;
    uint32_t nt = gnn_threads(threads, work);
    if (nt > r1 - r0) nt = r1 - r0;
    row_bounds(rp, r0, r1, nt, bounds);
    *bslot = bounds;
    memset(flags, 0, BM_SME_MAX_THREADS * sizeof(uint32_t));
    if (nt == 1u) {
        worker(job, 0u);
    } else {
        bm_sme_pool_run(worker, job, nt);
    }
    uint32_t fl = 0u;
    for (uint32_t t = 0u; t < nt; t++) fl |= flags[t];
    return fl;
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_gnn_gatv2_fwd_rows(
    const bm_gnn_graph *g, const float *q, const float *k, const float *v,
    const float *a, float *out, float *lse, float *alpha,
    const bm_gnn_gat_params *p, uint32_t r0, uint32_t r1)
{
    gnn_csr c;
    if (!get_csr(g, &c)) return BM_ERR_ARG;
    uint32_t fl = classify_span(a, (size_t)p->heads * p->head_dim);
    if (fl) return flags_status(fl);
    gat_job j;
    memset(&j, 0, sizeof j);
    j.rp = c.rp;
    j.ci = c.ci;
    j.q = q;
    j.k = k;
    j.v = v;
    j.a = a;
    j.out = out;
    j.lse = lse;
    j.alpha = alpha;
    j.H = p->heads;
    j.D = p->head_dim;
    j.slope = p->neg_slope;
    uint32_t bounds[BM_SME_MAX_THREADS + 1u];
    fl = run_rows(gat_fwd_worker, &j, c.rp, r0, r1, (uint64_t)j.H * j.D * 2u,
                  p->threads, bounds, &j.bounds, j.flags);
    return flags_status(fl);
}

static bm_status gat_shapes(const gnn_csr *c, const bm_gnn_gat_params *p,
                            size_t *qb, size_t *kb, size_t *lb, size_t *ab)
{
    size_t hd = (size_t)p->heads * p->head_dim;
    if (mul_ov((size_t)c->n_dst * hd, 4u, qb) ||
        mul_ov((size_t)c->n_src * hd, 4u, kb) ||
        mul_ov((size_t)c->n_dst * p->heads, 4u, lb) ||
        mul_ov((size_t)c->n_edges * p->heads, 4u, ab)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_cpu_gnn_gatv2_fwd_f32(const bm_gnn_graph *g, const float *q,
                                   const float *k, const float *v,
                                   const float *a, float *out, float *lse,
                                   float *alpha, const bm_gnn_gat_params *p)
{
    bm_status st = bm_gnn_gat_params_check(p);
    if (st != BM_OK) return st;
    gnn_csr c;
    if (!get_csr(g, &c) || q == NULL || k == NULL || v == NULL || a == NULL ||
        out == NULL) {
        return BM_ERR_ARG;
    }
    size_t qb, kb, lb, ab;
    if (gat_shapes(&c, p, &qb, &kb, &lb, &ab) != BM_OK) return BM_ERR_RANGE;
    const size_t avb = (size_t)p->heads * p->head_dim * 4u;
    const void *ins[4] = {q, k, v, a};
    const size_t inl[4] = {qb, kb, kb, avb};
    void *outs[3] = {out, lse, alpha};
    const size_t outl[3] = {qb, lb, ab};
    for (int o = 0; o < 3; o++) {
        for (int i = 0; i < 4; i++) {
            if (overlap(outs[o], outl[o], ins[i], inl[i])) return BM_ERR_ARG;
        }
        for (int o2 = o + 1; o2 < 3; o2++) {
            if (overlap(outs[o], outl[o], outs[o2], outl[o2])) {
                return BM_ERR_ARG;
            }
        }
    }
    return bm_cpu_gnn_gatv2_fwd_rows(g, q, k, v, a, out, lse, alpha, p, 0u,
                                     c.n_dst);
}

// ---------------------------------------------------------------------------
// GATv2 backward: delta = <dout, out>; rows give dq and da; the transposed
// CSR gives dk and dv per source with the softmax terms recomputed.
// ---------------------------------------------------------------------------

static void gat_delta_worker(void *ctx, uint32_t t)
{
    gat_job *j = (gat_job *)ctx;
    const size_t D = j->D, H = j->H;
    uint32_t fl = 0u;
    for (uint32_t i = j->bounds[t]; i < j->bounds[t + 1u]; i++) {
        for (size_t h = 0u; h < H; h++) {
            const float *go = j->dout + ((size_t)i * H + h) * D;
            const float *o = j->out_in + ((size_t)i * H + h) * D;
            float s = 0.0f;
            for (size_t d = 0u; d < D; d++) {
                fl |= classify_val(go[d]) | classify_val(o[d]);
                s = fmaf(go[d], o[d], s);
            }
            if (!isfinite(s)) fl |= GNN_F_NONFINITE;
            j->delta[(size_t)i * H + h] = s;
        }
    }
    j->flags[t] = fl;
}

static void gat_bwd_rows_worker(void *ctx, uint32_t t)
{
    gat_job *j = (gat_job *)ctx;
    const uint32_t H = j->H, D = j->D;
    const size_t HD = (size_t)H * D;
    float zb[BM_GNN_MAX_HEADS * BM_GNN_MAX_HEAD_DIM];
    float dqa[BM_GNN_MAX_HEADS * BM_GNN_MAX_HEAD_DIM];
    float dar[BM_GNN_MAX_HEADS * BM_GNN_MAX_HEAD_DIM];
    double *da = j->da_thr + (size_t)t * HD;
    float sv[BM_GNN_MAX_HEADS], dp[BM_GNN_MAX_HEADS], pv[BM_GNN_MAX_HEADS];
    uint32_t fl = 0u;
    uint32x4_t ok = vdupq_n_u32(~0u);
    memset(da, 0, HD * sizeof(double));
    for (uint32_t i = j->bounds[t]; i < j->bounds[t + 1u]; i++) {
        const uint32_t e0 = j->rp[i], e1 = j->rp[i + 1u];
        const float *qi = j->q + (size_t)i * HD;
        const float *gi = j->dout + (size_t)i * HD;
        const float *li = j->lse_in + (size_t)i * H;
        const float *di = j->delta + (size_t)i * H;
        memset(dqa, 0, HD * sizeof(float));
        memset(dar, 0, HD * sizeof(float));
        {
            size_t d = 0u;
            for (; d + 4u <= HD; d += 4u) {
                ok = vandq_u32(ok, in_ok(vld1q_f32(qi + d)));
            }
            for (; d < HD; d++) fl |= classify_val(qi[d]);
        }
        for (uint32_t h = 0u; e1 > e0 && h < H; h++) {
            fl |= classify_val(li[h]);
        }
        for (uint32_t e = e0; e < e1; e++) {
            const size_t jo = (size_t)j->ci[e] * HD;
            const float *kj = j->k + jo, *vj = j->v + jo;
            for (uint32_t h = 0u; h < H; h++) {
                const size_t o = (size_t)h * D;
                float s = 0.0f, g = 0.0f;
                for (uint32_t d = 0u; d < D; d++) {
                    float z = qi[o + d] + kj[o + d];
                    zb[o + d] = z;
                    s = fmaf(j->a[o + d], lrelu(z, j->slope), s);
                    g = fmaf(gi[o + d], vj[o + d], g);
                }
                sv[h] = s - li[h];
                if (!isfinite(sv[h]) || sv[h] > 88.722839f) {
                    fl |= GNN_F_NONFINITE;
                }
                dp[h] = g;
            }
            {
                size_t d = 0u;
                for (; d + 4u <= HD; d += 4u) {
                    ok = vandq_u32(ok, vandq_u32(in_ok(vld1q_f32(kj + d)),
                                                 in_ok(vld1q_f32(vj + d))));
                }
                for (; d < HD; d++) {
                    fl |= classify_val(kj[d]) | classify_val(vj[d]);
                }
            }
            exp_heads(sv, pv, H);
            for (uint32_t h = 0u; h < H; h++) {
                const size_t o = (size_t)h * D;
                const float ds = pv[h] * (dp[h] - di[h]);
                for (uint32_t d = 0u; d < D; d++) {
                    float z = zb[o + d];
                    float u = lrelu(z, j->slope);
                    float dl = z > 0.0f ? 1.0f : j->slope;
                    dqa[o + d] = fmaf(ds * j->a[o + d], dl, dqa[o + d]);
                    dar[o + d] = fmaf(ds, u, dar[o + d]);
                }
            }
        }
        float *dqi = j->dq + (size_t)i * HD;
        for (size_t d = 0u; d < HD; d++) {
            if (!isfinite(dqa[d])) fl |= GNN_F_NONFINITE;
            dqi[d] = dqa[d];
            da[d] += (double)dar[d];
        }
    }
    if (!all_ok(ok)) fl |= GNN_F_RANGE;
    j->flags[t] = fl;
}

static void gat_bwd_src_worker(void *ctx, uint32_t t)
{
    gat_job *j = (gat_job *)ctx;
    const uint32_t H = j->H, D = j->D;
    const size_t HD = (size_t)H * D;
    float dka[BM_GNN_MAX_HEADS * BM_GNN_MAX_HEAD_DIM];
    float dva[BM_GNN_MAX_HEADS * BM_GNN_MAX_HEAD_DIM];
    float sv[BM_GNN_MAX_HEADS], dp[BM_GNN_MAX_HEADS], pv[BM_GNN_MAX_HEADS];
    uint32_t fl = 0u;
    uint32x4_t ok = vdupq_n_u32(~0u);
    for (uint32_t s = j->sbounds[t]; s < j->sbounds[t + 1u]; s++) {
        const float *kj = j->k + (size_t)s * HD, *vj = j->v + (size_t)s * HD;
        memset(dka, 0, HD * sizeof(float));
        memset(dva, 0, HD * sizeof(float));
        {
            size_t d = 0u;
            for (; d + 4u <= HD; d += 4u) {
                ok = vandq_u32(ok, vandq_u32(in_ok(vld1q_f32(kj + d)),
                                             in_ok(vld1q_f32(vj + d))));
            }
            for (; d < HD; d++) {
                fl |= classify_val(kj[d]) | classify_val(vj[d]);
            }
        }
        for (uint32_t te = j->trp[s]; te < j->trp[s + 1u]; te++) {
            const uint32_t i = j->tci[te];
            const float *qi = j->q + (size_t)i * HD;
            const float *gi = j->dout + (size_t)i * HD;
            const float *li = j->lse_in + (size_t)i * H;
            const float *di = j->delta + (size_t)i * H;
            for (uint32_t h = 0u; h < H; h++) {
                const size_t o = (size_t)h * D;
                float sc = 0.0f, g = 0.0f;
                for (uint32_t d = 0u; d < D; d++) {
                    sc = fmaf(j->a[o + d], lrelu(qi[o + d] + kj[o + d], j->slope),
                              sc);
                    g = fmaf(gi[o + d], vj[o + d], g);
                }
                sv[h] = sc - li[h];
                if (!isfinite(sv[h]) || sv[h] > 88.722839f) {
                    fl |= GNN_F_NONFINITE;
                }
                dp[h] = g;
            }
            exp_heads(sv, pv, H);
            for (uint32_t h = 0u; h < H; h++) {
                const size_t o = (size_t)h * D;
                const float ds = pv[h] * (dp[h] - di[h]);
                for (uint32_t d = 0u; d < D; d++) {
                    float z = qi[o + d] + kj[o + d];
                    float dl = z > 0.0f ? 1.0f : j->slope;
                    dva[o + d] = fmaf(pv[h], gi[o + d], dva[o + d]);
                    dka[o + d] = fmaf(ds * j->a[o + d], dl, dka[o + d]);
                }
            }
        }
        float *dkj = j->dk + (size_t)s * HD, *dvj = j->dv + (size_t)s * HD;
        for (size_t d = 0u; d < HD; d++) {
            if (!isfinite(dka[d]) || !isfinite(dva[d])) fl |= GNN_F_NONFINITE;
            dkj[d] = dka[d];
            dvj[d] = dva[d];
        }
    }
    if (!all_ok(ok)) fl |= GNN_F_RANGE;
    j->flags[t] = fl;
}

__attribute__((visibility("hidden"))) size_t
bm_cpu_gnn_gatv2_bwd_scratch_bytes(uint32_t n_dst,
                                   const bm_gnn_gat_params *p)
{
    return (size_t)n_dst * p->heads * sizeof(float) +
           (size_t)BM_SME_MAX_THREADS * p->heads * p->head_dim *
               sizeof(double);
}

// Pass 1 over destination rows [r0, r1), pass 2 over source rows [s0, s1).
// da_sum receives the double sum of this call's pass-1 contributions.
__attribute__((visibility("hidden"))) bm_status bm_cpu_gnn_gatv2_bwd_part(
    const bm_gnn_graph *g, const float *q, const float *k, const float *v,
    const float *a, const float *out, const float *lse, const float *dout,
    float *dq, float *dk, float *dv, double *da_sum,
    const bm_gnn_gat_params *p, uint32_t r0, uint32_t r1, uint32_t s0,
    uint32_t s1, void *scratch, size_t scratch_bytes)
{
    gnn_csr c;
    if (!get_csr(g, &c) || c.trp == NULL) return BM_ERR_ARG;
    const size_t HD = (size_t)p->heads * p->head_dim;
    uint32_t fl = classify_span(a, HD);
    if (fl) return flags_status(fl);
    const size_t need = bm_cpu_gnn_gatv2_bwd_scratch_bytes(c.n_dst, p);
    int slot = -1;
    void *mem = scratch;
    if (mem == NULL || scratch_bytes < need) {
        mem = scratch_borrow(need, &slot);
        if (mem == NULL) return BM_ERR_MEMORY;
    }
    gat_job j;
    memset(&j, 0, sizeof j);
    j.rp = c.rp;
    j.ci = c.ci;
    j.trp = c.trp;
    j.tci = c.tci;
    j.q = q;
    j.k = k;
    j.v = v;
    j.a = a;
    j.out_in = out;
    j.lse_in = lse;
    j.dout = dout;
    j.dq = dq;
    j.dk = dk;
    j.dv = dv;
    j.H = p->heads;
    j.D = p->head_dim;
    j.slope = p->neg_slope;
    j.da_thr = (double *)mem;
    j.delta = (float *)(j.da_thr + (size_t)BM_SME_MAX_THREADS * HD);
    uint32_t bounds[BM_SME_MAX_THREADS + 1u];
    uint32_t sb[BM_SME_MAX_THREADS + 1u];
    fl = run_rows(gat_delta_worker, &j, c.rp, 0u, c.n_dst, (uint64_t)HD,
                  p->threads, bounds, &j.bounds, j.flags);
    for (size_t d = 0u; d < HD; d++) da_sum[d] = 0.0;
    if (fl == 0u && r1 > r0) {
        uint64_t work = ((uint64_t)(c.rp[r1] - c.rp[r0]) + (r1 - r0)) * HD * 3u;
        uint32_t nt = gnn_threads(p->threads, work);
        if (nt > r1 - r0) nt = r1 - r0;
        row_bounds(c.rp, r0, r1, nt, bounds);
        j.bounds = bounds;
        memset(j.flags, 0, sizeof j.flags);
        if (nt == 1u) {
            gat_bwd_rows_worker(&j, 0u);
        } else {
            bm_sme_pool_run(gat_bwd_rows_worker, &j, nt);
        }
        for (uint32_t t = 0u; t < nt; t++) {
            fl |= j.flags[t];
            for (size_t d = 0u; d < HD; d++) da_sum[d] += j.da_thr[t * HD + d];
        }
    }
    if (fl == 0u && s1 > s0) {
        fl |= run_rows(gat_bwd_src_worker, &j, c.trp, s0, s1,
                       (uint64_t)HD * 3u, p->threads, sb, &j.sbounds, j.flags);
    }
    if (fl & GNN_F_RANGE) {
        uint32_t cf = classify_span(k, (size_t)c.n_src * HD) |
                      classify_span(v, (size_t)c.n_src * HD) |
                      classify_span(q, (size_t)c.n_dst * HD);
        fl = (fl & ~GNN_F_RANGE) | (cf ? cf : GNN_F_RANGE);
    }
    if (mem != scratch) scratch_release(slot, mem);
    return flags_status(fl);
}

bm_status bm_cpu_gnn_gatv2_bwd_f32(const bm_gnn_graph *g, const float *q,
                                   const float *k, const float *v,
                                   const float *a, const float *out,
                                   const float *lse, const float *dout,
                                   float *dq, float *dk, float *dv, float *da,
                                   const bm_gnn_gat_params *p)
{
    bm_status st = bm_gnn_gat_params_check(p);
    if (st != BM_OK) return st;
    gnn_csr c;
    if (!get_csr(g, &c) || c.trp == NULL || q == NULL || k == NULL ||
        v == NULL || a == NULL || out == NULL || lse == NULL || dout == NULL ||
        dq == NULL || dk == NULL || dv == NULL || da == NULL) {
        return BM_ERR_ARG;
    }
    size_t qb, kb, lb, ab;
    if (gat_shapes(&c, p, &qb, &kb, &lb, &ab) != BM_OK) return BM_ERR_RANGE;
    const size_t HD = (size_t)p->heads * p->head_dim;
    const void *ins[7] = {q, k, v, a, out, lse, dout};
    const size_t inl[7] = {qb, kb, kb, HD * 4u, qb, lb, qb};
    void *outs[4] = {dq, dk, dv, da};
    const size_t outl[4] = {qb, kb, kb, HD * 4u};
    for (int o = 0; o < 4; o++) {
        for (int i = 0; i < 7; i++) {
            if (overlap(outs[o], outl[o], ins[i], inl[i])) return BM_ERR_ARG;
        }
        for (int o2 = o + 1; o2 < 4; o2++) {
            if (overlap(outs[o], outl[o], outs[o2], outl[o2])) {
                return BM_ERR_ARG;
            }
        }
    }
    double das[BM_GNN_MAX_HEADS * BM_GNN_MAX_HEAD_DIM];
    st = bm_cpu_gnn_gatv2_bwd_part(g, q, k, v, a, out, lse, dout, dq, dk, dv,
                                   das, p, 0u, c.n_dst, 0u, c.n_src, NULL, 0u);
    if (st != BM_OK) return st;
    for (size_t d = 0u; d < HD; d++) {
        da[d] = (float)das[d];
        if (!isfinite(da[d])) st = BM_ERR_NONFINITE;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Edge softmax
// ---------------------------------------------------------------------------

typedef struct sm_job {
    const uint32_t *rp;
    const float *x;
    float *y, *lse;
    uint32_t H;
    const uint32_t *bounds;
    uint32_t flags[BM_SME_MAX_THREADS];
} sm_job;

static uint32_t sm_row_h1(const sm_job *j, uint32_t i)
{
    const uint32_t e0 = j->rp[i], e1 = j->rp[i + 1u];
    const float *x = j->x;
    float *y = j->y;
    uint32_t fl = 0u;
    if (e1 == e0) {
        if (j->lse != NULL) j->lse[i] = -INFINITY;
        return 0u;
    }
    uint32_t e = e0;
    float32x4_t mv = vdupq_n_f32(-INFINITY);
    uint32x4_t ok = vdupq_n_u32(~0u);
    for (; e + 4u <= e1; e += 4u) {
        float32x4_t v = vld1q_f32(x + e);
        ok = vandq_u32(ok, in_ok(v));
        mv = vmaxq_f32(mv, v);
    }
    float m = vmaxvq_f32(mv);
    for (; e < e1; e++) {
        fl |= classify_val(x[e]);
        m = x[e] > m ? x[e] : m;
    }
    if (!all_ok(ok)) fl |= classify_span(x + e0, e1 - e0);
    if (fl) return fl;
    // Float partial sums over blocks of 256 entries, carried in double, so a
    // hub row of any length keeps the denominator to float precision.
    float32x4_t mm = vdupq_n_f32(m);
    double s = 0.0;
    for (e = e0; e + 4u <= e1;) {
        float32x4_t sv = vdupq_n_f32(0.0f);
        const uint32_t stop = e1 - e > 256u ? e + 256u : e1;
        for (; e + 4u <= stop; e += 4u) {
            float32x4_t p = neon_exp4(vsubq_f32(vld1q_f32(x + e), mm));
            sv = vaddq_f32(sv, p);
            vst1q_f32(y + e, p);
        }
        s += (double)vaddvq_f32(sv);
    }
    for (; e < e1; e++) {
        float p = expf(x[e] - m);
        s += (double)p;
        y[e] = p;
    }
    float inv = (float)(1.0 / s);
    for (e = e0; e + 4u <= e1; e += 4u) {
        vst1q_f32(y + e, vmulq_n_f32(vld1q_f32(y + e), inv));
    }
    for (; e < e1; e++) y[e] *= inv;
    if (j->lse != NULL) j->lse[i] = m + (float)log(s);
    return 0u;
}

static uint32_t sm_row(const sm_job *j, uint32_t i)
{
    const uint32_t H = j->H;
    if (H == 1u) return sm_row_h1(j, i);
    const uint32_t e0 = j->rp[i], e1 = j->rp[i + 1u];
    float m[BM_GNN_MAX_HEADS], t[BM_GNN_MAX_HEADS];
    double s[BM_GNN_MAX_HEADS];
    uint32_t fl = 0u;
    for (uint32_t h = 0u; h < H; h++) {
        m[h] = -INFINITY;
        s[h] = 0.0;
    }
    for (uint32_t e = e0; e < e1; e++) {
        const float *x = j->x + (size_t)e * H;
        for (uint32_t h = 0u; h < H; h++) {
            fl |= classify_val(x[h]);
            m[h] = x[h] > m[h] ? x[h] : m[h];
        }
    }
    if (fl) return fl;
    for (uint32_t e = e0; e < e1; e++) {
        const float *x = j->x + (size_t)e * H;
        float *y = j->y + (size_t)e * H;
        for (uint32_t h = 0u; h < H; h++) t[h] = x[h] - m[h];
        exp_heads(t, y, H);
        for (uint32_t h = 0u; h < H; h++) s[h] += (double)y[h];
    }
    for (uint32_t h = 0u; h < H; h++) t[h] = (float)(1.0 / s[h]);
    for (uint32_t e = e0; e < e1; e++) {
        float *y = j->y + (size_t)e * H;
        for (uint32_t h = 0u; h < H; h++) y[h] *= t[h];
    }
    if (j->lse != NULL) {
        for (uint32_t h = 0u; h < H; h++) {
            j->lse[(size_t)i * H + h] =
                e1 > e0 ? m[h] + (float)log(s[h]) : -INFINITY;
        }
    }
    return 0u;
}

static void sm_worker(void *ctx, uint32_t t)
{
    sm_job *j = (sm_job *)ctx;
    uint32_t fl = 0u;
    for (uint32_t i = j->bounds[t]; i < j->bounds[t + 1u]; i++) {
        fl |= sm_row(j, i);
    }
    j->flags[t] = fl;
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_gnn_edge_softmax_rows(
    const bm_gnn_graph *g, const float *logits, float *alpha, float *lse,
    const bm_gnn_softmax_params *p, uint32_t r0, uint32_t r1)
{
    gnn_csr c;
    if (!get_csr(g, &c)) return BM_ERR_ARG;
    sm_job j;
    memset(&j, 0, sizeof j);
    j.rp = c.rp;
    j.x = logits;
    j.y = alpha;
    j.lse = lse;
    j.H = p->heads;
    uint32_t bounds[BM_SME_MAX_THREADS + 1u];
    uint32_t fl = run_rows(sm_worker, &j, c.rp, r0, r1, (uint64_t)j.H * 2u,
                           p->threads, bounds, &j.bounds, j.flags);
    return flags_status(fl);
}

bm_status bm_cpu_gnn_edge_softmax_f32(const bm_gnn_graph *g,
                                      const float *logits, float *alpha,
                                      float *lse,
                                      const bm_gnn_softmax_params *p)
{
    bm_status st = bm_gnn_softmax_params_check(p);
    if (st != BM_OK) return st;
    gnn_csr c;
    if (!get_csr(g, &c) || alpha == NULL ||
        (logits == NULL && c.n_edges > 0u)) {
        return BM_ERR_ARG;
    }
    size_t ab, lb;
    if (mul_ov((size_t)c.n_edges * p->heads, 4u, &ab) ||
        mul_ov((size_t)c.n_dst * p->heads, 4u, &lb)) {
        return BM_ERR_RANGE;
    }
    if ((alpha != logits && overlap(alpha, ab, logits, ab)) ||
        overlap(lse, lb, logits, ab) || overlap(lse, lb, alpha, ab)) {
        return BM_ERR_ARG;
    }
    return bm_cpu_gnn_edge_softmax_rows(g, logits, alpha, lse, p, 0u, c.n_dst);
}

// ---------------------------------------------------------------------------
// SDDMM over edge ranges
// ---------------------------------------------------------------------------

typedef struct sd_job {
    const uint32_t *rp, *ci;
    const float *q, *k;
    float *out;
    uint32_t H, D, n_dst;
    float scale;
    uint32_t e0, e1, nt;
    uint32_t flags[BM_SME_MAX_THREADS];
} sd_job;

static uint32_t row_of_edge(const uint32_t *rp, uint32_t n, uint32_t e)
{
    uint32_t lo = 0u, hi = n;
    while (lo + 1u < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        if (rp[mid] <= e) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static void sd_worker(void *ctx, uint32_t t)
{
    sd_job *j = (sd_job *)ctx;
    const uint64_t span = j->e1 - j->e0;
    const uint32_t a = j->e0 + (uint32_t)((span * t) / j->nt);
    const uint32_t b = j->e0 + (uint32_t)((span * (t + 1u)) / j->nt);
    const uint32_t H = j->H, D = j->D;
    const size_t HD = (size_t)H * D;
    uint32_t fl = 0u;
    uint32x4_t ok = vdupq_n_u32(~0u);
    if (a >= b) {
        j->flags[t] = 0u;
        return;
    }
    uint32_t i = row_of_edge(j->rp, j->n_dst, a);
    for (uint32_t e = a; e < b; e++) {
        while (j->rp[i + 1u] <= e) i++;
        const float *qi = j->q + (size_t)i * HD;
        const float *kj = j->k + (size_t)j->ci[e] * HD;
        if (e + 4u < b) __builtin_prefetch(j->k + (size_t)j->ci[e + 4u] * HD);
        float *o = j->out + (size_t)e * H;
        for (uint32_t h = 0u; h < H; h++) {
            const float *qh = qi + (size_t)h * D, *kh = kj + (size_t)h * D;
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
            uint32_t d = 0u;
            for (; d + 8u <= D; d += 8u) {
                float32x4_t q0 = vld1q_f32(qh + d), q1 = vld1q_f32(qh + d + 4u);
                float32x4_t k0 = vld1q_f32(kh + d), k1 = vld1q_f32(kh + d + 4u);
                ok = vandq_u32(ok, vandq_u32(vandq_u32(in_ok(q0), in_ok(q1)),
                                             vandq_u32(in_ok(k0), in_ok(k1))));
                s0 = vfmaq_f32(s0, q0, k0);
                s1 = vfmaq_f32(s1, q1, k1);
            }
            for (; d + 4u <= D; d += 4u) {
                float32x4_t q0 = vld1q_f32(qh + d), k0 = vld1q_f32(kh + d);
                ok = vandq_u32(ok, vandq_u32(in_ok(q0), in_ok(k0)));
                s0 = vfmaq_f32(s0, q0, k0);
            }
            float s = vaddvq_f32(vaddq_f32(s0, s1));
            for (; d < D; d++) {
                fl |= classify_val(qh[d]) | classify_val(kh[d]);
                s = fmaf(qh[d], kh[d], s);
            }
            o[h] = s * j->scale;
            if (!isfinite(o[h])) fl |= GNN_F_NONFINITE;
        }
    }
    if (!all_ok(ok)) {
        i = row_of_edge(j->rp, j->n_dst, a);
        for (uint32_t e = a; e < b; e++) {
            while (j->rp[i + 1u] <= e) i++;
            fl |= classify_span(j->q + (size_t)i * HD, HD) |
                  classify_span(j->k + (size_t)j->ci[e] * HD, HD);
        }
    }
    j->flags[t] = fl;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gnn_sddmm_edges(const bm_gnn_graph *g, const float *q, const float *k,
                       float *out, const bm_gnn_sddmm_params *p, uint32_t e0,
                       uint32_t e1)
{
    gnn_csr c;
    if (!get_csr(g, &c)) return BM_ERR_ARG;
    if (e1 <= e0) return BM_OK;
    sd_job j;
    memset(&j, 0, sizeof j);
    j.rp = c.rp;
    j.ci = c.ci;
    j.q = q;
    j.k = k;
    j.out = out;
    j.H = p->heads;
    j.D = p->head_dim;
    j.n_dst = c.n_dst;
    j.scale = p->scale;
    j.e0 = e0;
    j.e1 = e1;
    j.nt = gnn_threads(p->threads, (uint64_t)(e1 - e0) * j.H * j.D);
    if (j.nt > e1 - e0) j.nt = e1 - e0;
    if (j.nt == 1u) {
        sd_worker(&j, 0u);
    } else {
        bm_sme_pool_run(sd_worker, &j, j.nt);
    }
    uint32_t fl = 0u;
    for (uint32_t t = 0u; t < j.nt; t++) fl |= j.flags[t];
    return flags_status(fl);
}

bm_status bm_cpu_gnn_sddmm_f32(const bm_gnn_graph *g, const float *q,
                               const float *k, float *out,
                               const bm_gnn_sddmm_params *p)
{
    bm_status st = bm_gnn_sddmm_params_check(p);
    if (st != BM_OK) return st;
    gnn_csr c;
    if (!get_csr(g, &c) || q == NULL || k == NULL ||
        (out == NULL && c.n_edges > 0u)) {
        return BM_ERR_ARG;
    }
    size_t hd = (size_t)p->heads * p->head_dim, qb, kb, ob;
    if (mul_ov((size_t)c.n_dst * hd, 4u, &qb) ||
        mul_ov((size_t)c.n_src * hd, 4u, &kb) ||
        mul_ov((size_t)c.n_edges * p->heads, 4u, &ob)) {
        return BM_ERR_RANGE;
    }
    if (overlap(out, ob, q, qb) || overlap(out, ob, k, kb)) return BM_ERR_ARG;
    return bm_cpu_gnn_sddmm_edges(g, q, k, out, p, 0u, c.n_edges);
}

// ---------------------------------------------------------------------------
// Multi-layer pipeline
// ---------------------------------------------------------------------------

static bm_status dense_xwt(const float *x, size_t m, size_t kdim,
                           const float *w, size_t n, float *y, float *wt,
                           uint32_t threads)
{
    uint32_t fl = transpose_w(w, n, kdim, wt, n, 0u);
    if (fl) return flags_status(fl);
    return bm_sme_sgemm(m, n, kdim, x, wt, y, threads);
}

bm_status bm_cpu_gnn_layer_f32(const bm_gnn_graph *g, const float *x,
                               const float *weights, float *y,
                               const bm_gnn_layer_params *p)
{
    bm_status st = bm_gnn_layer_params_check(p);
    if (st != BM_OK) return st;
    gnn_csr c;
    if (!get_csr(g, &c) || x == NULL || weights == NULL || y == NULL) {
        return BM_ERR_ARG;
    }
    if (c.n_dst != c.n_src) return BM_ERR_ARG;
    const size_t N = c.n_dst;
    size_t fmax = p->layer[0].f_in;
    for (uint32_t l = 0u; l < p->n_layers; l++) {
        if (p->layer[l].f_out > fmax) fmax = p->layer[l].f_out;
    }
    const size_t nw = bm_gnn_layer_weight_count(p);
    const uint32_t fl0 = p->layer[0].f_in;
    const uint32_t flast = p->layer[p->n_layers - 1u].f_out;
    size_t xb, yb, act_b;
    if (mul_ov(N * fl0, 4u, &xb) || mul_ov(N * flast, 4u, &yb) ||
        mul_ov(N * fmax, 4u, &act_b)) {
        return BM_ERR_RANGE;
    }
    if (overlap(y, yb, x, xb) || overlap(y, yb, weights, nw * 4u)) {
        return BM_ERR_ARG;
    }
    // Four activation buffers plus one transposed weight block.
    float *buf = (float *)malloc(4u * act_b + 2u * fmax * fmax * 4u + 64u);
    if (buf == NULL) return BM_ERR_MEMORY;
    float *cur = buf, *nxt = buf + N * fmax, *t1 = nxt + N * fmax;
    float *t2 = t1 + N * fmax, *wt = t2 + N * fmax;
    st = flags_status(copy_checked(cur, x, N * fl0));
    const float *wp = weights;
    for (uint32_t l = 0u; st == BM_OK && l < p->n_layers; l++) {
        const bm_gnn_layer_desc *d = &p->layer[l];
        const size_t fi = d->f_in, fo = d->f_out;
        float *dst = (l + 1u == p->n_layers) ? y : nxt;
        const float *bias = NULL;
        if (d->kind == BM_GNN_LAYER_GCN) {
            bm_gnn_spmm_params sp = {d->f_in, BM_GNN_AGG_GCN_SYM, p->threads,
                                     0u};
            st = bm_cpu_gnn_spmm_rows(g, cur, NULL, t1, &sp, 0u, c.n_dst);
            if (st == BM_OK) st = dense_xwt(t1, N, fi, wp, fo, dst, wt,
                                            p->threads);
            bias = wp + fo * fi;
            wp += fo * fi + fo;
        } else if (d->kind == BM_GNN_LAYER_SAGE) {
            bm_gnn_sage_params sp = {d->f_in, d->f_out, d->agg,
                                     BM_GNN_ACT_NONE, p->threads, 0u};
            st = bm_cpu_gnn_sage_rows(g, cur, NULL, wp, wp + fo * fi, NULL,
                                      dst, &sp, 0u, c.n_dst, NULL, 0u);
            bias = wp + 2u * fo * fi;
            wp += 2u * fo * fi + fo;
        } else {
            const uint32_t H = d->heads, D = d->f_out / d->heads;
            st = dense_xwt(cur, N, fi, wp, fo, t1, wt, p->threads);
            if (st == BM_OK) st = dense_xwt(cur, N, fi, wp + fo * fi, fo, t2,
                                            wt, p->threads);
            const float *av = wp + 2u * fo * fi;
            if (st == BM_OK) {
                bm_gnn_gat_params gp = {H, D, d->neg_slope, p->threads, 0u};
                st = bm_cpu_gnn_gatv2_fwd_rows(g, t2, t1, t1, av, dst, NULL,
                                               NULL, &gp, 0u, c.n_dst);
            }
            bias = av + fo;
            wp += 2u * fo * fi + 2u * fo;
        }
        if (st != BM_OK) break;
        uint32_t wf = classify_span(bias, fo);
        epi_job ej;
        memset(&ej, 0, sizeof ej);
        ej.y = dst;
        ej.bias = bias;
        ej.res = d->residual ? cur : NULL;
        ej.ld_res = (uint32_t)fi;
        ej.n = (uint32_t)fo;
        ej.act = d->act;
        ej.ln = (int)d->layer_norm;
        ej.eps = p->ln_eps;
        if (d->layer_norm) {
            ej.gamma = wp;
            ej.beta = wp + fo;
            wf |= classify_span(wp, 2u * fo);
            wp += 2u * fo;
        }
        st = flags_status(wf);
        if (st == BM_OK) st = epi_run(&ej, c.n_dst, p->threads);
        if (dst != y) {
            float *tmp = cur;
            cur = nxt;
            nxt = tmp;
        }
    }
    free(buf);
    return st;
}
