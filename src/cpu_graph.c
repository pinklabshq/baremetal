// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/graph.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

#define GRAPH_CPU_SCRATCH_SLOTS 4u
#define GRAPH_CPU_SCRATCH_CAP ((size_t)32u << 20)
#define GRAPH_SKEW_LEAD 640u
#define GRAPH_DEFAULT_BFS_ALPHA 14u
#define GRAPH_DEFAULT_BFS_BETA 24u
#define GRAPH_DEFAULT_PR_DAMPING 0.85
#define GRAPH_DEFAULT_PR_TOL 1e-6
#define GRAPH_DEFAULT_PR_ITERS 100u
#define GRAPH_SSSP_ROLLING_BINS 64u
#define GRAPH_MIN_PARALLEL_V 512u
#define GRAPH_MIN_PARALLEL_E 4096u
// One barrier round trip per BFS level costs 0.73 us with ten threads, so a
// level of GRAPH_BFS_SERIAL_WIDTH vertices cannot pay for it. After
// GRAPH_BFS_SERIAL_LEVELS such levels in a row the search finishes on one
// thread, which is what a caterpillar or a sparse chord graph needs.
#define GRAPH_BFS_SERIAL_WIDTH 64u
#define GRAPH_BFS_SERIAL_LEVELS 8u
// A level wider than this is worth the pool again: the serial run hands the
// search back when the frontier outgrows what one thread does cheaply.
#define GRAPH_BFS_POOL_MIN_WIDTH 256u
// Delta-stepping pays three to four graph_barrier_sync round trips per bin,
// measured at 1.9 us per bin with ten threads, and a bin only earns that back
// once its frontier carries tens of thousands of edges. The probe below tells
// the two regimes apart before the run starts: it walks the first
// GRAPH_SSSP_NARROW_VISITED vertices of the ball around the source, so a narrow
// tail in front of a wide body - a lollipop, a cul-de-sac, a leaf of a power-law
// graph - is caught before the walk gives up.
#define GRAPH_SSSP_NARROW_LEVELS 4096u
#define GRAPH_SSSP_NARROW_WIDTH 512u
#define GRAPH_SSSP_NARROW_VISITED 4096u
#define GRAPH_SSSP_NARROW_ARCS 262144u

// ---------------------------------------------------------------------------
// Hardware Core Detection & Alignment Helpers
// ---------------------------------------------------------------------------

static pthread_once_t g_graph_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_graph_pcores = 1u;

static void detect_graph_pcores(void)
{
    uint32_t c = 0u;
    size_t sz = sizeof c;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &c, &sz, NULL, 0) != 0 ||
        c == 0u) {
        c = 1u;
    }
    if (c > BM_GRAPH_MAX_THREADS) {
        c = BM_GRAPH_MAX_THREADS;
    }
    if (c > BM_SME_MAX_THREADS) {
        c = BM_SME_MAX_THREADS;
    }
    g_graph_pcores = c;
}

static uint32_t graph_pcores(void)
{
    pthread_once(&g_graph_pcores_once, detect_graph_pcores);
    return g_graph_pcores;
}

static int mul_size_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static void *alloc_aligned_128(size_t bytes)
{
    size_t n = bytes > 0u ? bytes : 128u;
    n = (n + 127u) & ~(size_t)127u;
    void *p = NULL;
    if (posix_memalign(&p, 128u, n) != 0) {
        return NULL;
    }
    return p;
}

static inline size_t graph_skew_stride(size_t raw_bytes)
{
    size_t s = (raw_bytes + 127u) & ~(size_t)127u;
    if ((s & 2047u) == 0u) {
        s += GRAPH_SKEW_LEAD;
    }
    return s;
}

static int ptrs_overlap(const void *a, size_t a_len, const void *b,
                        size_t b_len)
{
    if (a == NULL || b == NULL || a_len == 0u || b_len == 0u) {
        return 0;
    }
    uintptr_t aa = (uintptr_t)a;
    uintptr_t bb = (uintptr_t)b;
    if (aa < bb) {
        return (bb - aa) < a_len;
    }
    return (aa - bb) < b_len;
}

static inline uint32_t f32_to_u32(float x)
{
    uint32_t b;
    memcpy(&b, &x, sizeof b);
    return b;
}

static inline float u32_to_f32(uint32_t b)
{
    float x;
    memcpy(&x, &b, sizeof x);
    return x;
}

// ---------------------------------------------------------------------------
// Global CPU Scratch Pool (<= 32 MiB per slot, cleaned up at unload)
// ---------------------------------------------------------------------------

typedef struct graph_cpu_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} graph_cpu_scratch_slot;

static pthread_mutex_t g_graph_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static graph_cpu_scratch_slot g_graph_scratch[GRAPH_CPU_SCRATCH_SLOTS];

static void *cpu_scratch_acquire(size_t bytes, int *slot_out)
{
    *slot_out = -1;
    size_t need = bytes > 0u ? ((bytes + 127u) & ~(size_t)127u) : 128u;
    if (need <= GRAPH_CPU_SCRATCH_CAP) {
        pthread_mutex_lock(&g_graph_scratch_lock);
        int free_idx = -1;
        for (uint32_t i = 0u; i < GRAPH_CPU_SCRATCH_SLOTS; i++) {
            if (!g_graph_scratch[i].in_use) {
                if (g_graph_scratch[i].cap >= need) {
                    g_graph_scratch[i].in_use = 1;
                    void *p = g_graph_scratch[i].ptr;
                    pthread_mutex_unlock(&g_graph_scratch_lock);
                    *slot_out = (int)i;
                    return p;
                }
                if (free_idx < 0) {
                    free_idx = (int)i;
                }
            }
        }
        if (free_idx >= 0) {
            void *p = alloc_aligned_128(need);
            if (p != NULL) {
                free(g_graph_scratch[free_idx].ptr);
                g_graph_scratch[free_idx].ptr = p;
                g_graph_scratch[free_idx].cap = need;
                g_graph_scratch[free_idx].in_use = 1;
                pthread_mutex_unlock(&g_graph_scratch_lock);
                *slot_out = free_idx;
                return p;
            }
        }
        pthread_mutex_unlock(&g_graph_scratch_lock);
    }
    return alloc_aligned_128(need);
}

static void cpu_scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_graph_scratch_lock);
        g_graph_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_graph_scratch_lock);
    } else {
        free(ptr);
    }
}

__attribute__((destructor)) static void cpu_graph_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_graph_scratch_lock);
    for (uint32_t i = 0u; i < GRAPH_CPU_SCRATCH_SLOTS; i++) {
        free(g_graph_scratch[i].ptr);
        g_graph_scratch[i].ptr = NULL;
        g_graph_scratch[i].cap = 0u;
        g_graph_scratch[i].in_use = 0;
    }
    pthread_mutex_unlock(&g_graph_scratch_lock);
}

// ---------------------------------------------------------------------------
// Lock-Free Combining Spin-Barrier
// ---------------------------------------------------------------------------

typedef struct graph_barrier {
    _Alignas(128) _Atomic uint64_t state;
    uint32_t parts;
} graph_barrier;

static inline void graph_barrier_init(graph_barrier *b, uint32_t parts)
{
    atomic_store_explicit(&b->state, 0ull, memory_order_relaxed);
    b->parts = parts;
}

static inline void graph_barrier_sync(graph_barrier *b,
                                      void (*combine)(void *), void *ctx)
{
    if (b->parts <= 1u) {
        if (combine != NULL) {
            combine(ctx);
        }
        return;
    }
    const uint64_t prev =
        atomic_fetch_add_explicit(&b->state, 1ull, memory_order_acq_rel);
    const uint64_t gen = prev >> 32;
    const uint32_t arrived = (uint32_t)(prev & 0xffffffffull) + 1u;
    if (arrived == b->parts) {
        if (combine != NULL) {
            combine(ctx);
        }
        atomic_store_explicit(&b->state, (gen + 1ull) << 32,
                              memory_order_release);
    } else {
        while ((atomic_load_explicit(&b->state, memory_order_acquire) >> 32) ==
               gen) {
            __asm__ volatile("yield");
        }
    }
}

// ---------------------------------------------------------------------------
// Public Validators
// ---------------------------------------------------------------------------

bm_status bm_graph_desc_check(const bm_graph_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->n_vertices == 0u || desc->n_vertices >= (uint32_t)INT32_MAX) {
        return BM_ERR_ARG;
    }
    if ((desc->flags & ~(BM_GRAPH_DIRECTED | BM_GRAPH_SIMPLE)) != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->has_weights != 0 && desc->has_weights != 1) {
        return BM_ERR_ARG;
    }
    size_t tmp = 0u;
    if ((size_t)desc->n_vertices > SIZE_MAX - 1u ||
        mul_size_ovf((size_t)desc->n_vertices + 1u, sizeof(uint32_t), &tmp) ||
        mul_size_ovf((size_t)desc->n_vertices, sizeof(double), &tmp) ||
        mul_size_ovf((size_t)desc->n_edges, sizeof(uint32_t), &tmp) ||
        mul_size_ovf((size_t)desc->n_edges, sizeof(float), &tmp)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_graph_structure_check(const bm_graph_desc *desc,
                                   const uint32_t *row_ptr,
                                   const uint32_t *col_idx,
                                   const float *weights)
{
    bm_status st = bm_graph_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (row_ptr == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t v = desc->n_vertices;
    const uint32_t e = desc->n_edges;
    if (e > 0u && col_idx == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->has_weights && e > 0u && weights == NULL) {
        return BM_ERR_ARG;
    }
    if (!desc->has_weights && weights != NULL) {
        return BM_ERR_ARG;
    }
    if (row_ptr[0] != 0u) {
        return BM_ERR_ARG;
    }
    for (uint32_t u = 0u; u < v; u++) {
        if (row_ptr[u] > row_ptr[u + 1u]) {
            return BM_ERR_ARG;
        }
    }
    if (row_ptr[v] != e) {
        return BM_ERR_ARG;
    }
    for (uint32_t p = 0u; p < e; p++) {
        if (col_idx[p] >= v) {
            return BM_ERR_ARG;
        }
    }
    if (desc->has_weights && e > 0u) {
        for (uint32_t p = 0u; p < e; p++) {
            float w = weights[p];
            if (!isfinite(w)) {
                return BM_ERR_NONFINITE;
            }
            if (w < 0.0f) {
                return BM_ERR_ARG;
            }
        }
    }
    return BM_OK;
}

bm_status bm_graph_bfs_params_check(const bm_graph_bfs_params *params)
{
    if (params == NULL) {
        return BM_ERR_ARG;
    }
    if (params->batch_k > BM_GRAPH_MAX_BATCH_K || params->flags != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_graph_sssp_params_check(const bm_graph_sssp_params *params)
{
    if (params == NULL) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->delta)) {
        return BM_ERR_NONFINITE;
    }
    if (params->batch_k > BM_GRAPH_MAX_BATCH_K || params->flags != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_graph_pagerank_params_check(const bm_graph_pagerank_params *params)
{
    if (params == NULL) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->damping) || !isfinite(params->tol)) {
        return BM_ERR_NONFINITE;
    }
    if (params->damping != 0.0 &&
        (params->damping <= 0.0 || params->damping >= 1.0)) {
        return BM_ERR_ARG;
    }
    if (params->tol < 0.0) {
        return BM_ERR_ARG;
    }
    if (params->dtype != BM_GRAPH_F32 && params->dtype != BM_GRAPH_F64) {
        return BM_ERR_ARG;
    }
    if (params->batch_k > BM_GRAPH_MAX_BATCH_K) {
        return BM_ERR_ARG;
    }
    if ((params->flags & ~BM_GRAPH_PR_FIXED_ITERS) != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal CPU Graph Plan & Hidden Views Shared with src/gpu_graph.m
// ---------------------------------------------------------------------------

typedef struct bm_cpu_graph_view {
    uint32_t v;
    uint32_t e;
    uint32_t flags;
    int has_weights;
    const uint32_t *row_ptr;
    const uint32_t *col_idx;
    const float *weights;
    const uint32_t *in_row_ptr;
    const uint32_t *in_col_idx;
    const uint32_t *out_deg;
    const float *inv_out_deg_f32;
    const double *inv_out_deg_f64;
    uint32_t n_dangling;
    float avg_weight;
    float max_weight;
    // Weight of a typical edge: the octave holding the median of a strided
    // sample of the positive weights.
    float typ_weight;
} bm_cpu_graph_view;

typedef struct bm_cpu_graph_dag_view {
    uint32_t v;
    uint32_t m;
    const uint32_t *dag_rp;
    const uint32_t *dag_ci;
    const uint32_t *dag_src;
    const uint64_t *dag_work_prefix;
    uint64_t total_work;
} bm_cpu_graph_dag_view;

struct bm_cpu_graph {
    bm_graph_desc desc;
    uint32_t threads;

    // Outgoing CSR (owned copies)
    uint32_t *row_ptr;
    uint32_t *col_idx;
    float *weights;

    // Incoming transpose CSR (aliases row_ptr/col_idx for undirected graphs)
    int owns_transpose;
    uint32_t *in_row_ptr;
    uint32_t *in_col_idx;

    // Precomputed degree tables for PageRank / BFS / SSSP
    uint32_t *out_deg;
    float *inv_out_deg_f32;
    double *inv_out_deg_f64;
    uint32_t n_dangling;
    uint32_t max_out_deg;
    float avg_weight;
    float max_weight;
    // Weight of a typical edge: the octave holding the median of a strided
    // sample of the positive weights.
    float typ_weight;

    // Lazy thread-safe degree-ordered simple undirected DAG for Triangles
    pthread_mutex_t dag_lock;
    _Atomic int dag_ready;
    uint32_t dag_m;
    uint32_t *dag_rp;
    uint32_t *dag_ci;
    uint32_t *dag_src;
    uint64_t *dag_work_prefix;
    uint64_t dag_total_work;
};

__attribute__((visibility("hidden"))) void
bm_cpu_graph_get_view(const bm_cpu_graph *g, bm_cpu_graph_view *out)
{
    out->v = g->desc.n_vertices;
    out->e = g->desc.n_edges;
    out->flags = g->desc.flags;
    out->has_weights = g->desc.has_weights;
    out->row_ptr = g->row_ptr;
    out->col_idx = g->col_idx;
    out->weights = g->weights;
    out->in_row_ptr = g->in_row_ptr;
    out->in_col_idx = g->in_col_idx;
    out->out_deg = g->out_deg;
    out->inv_out_deg_f32 = g->inv_out_deg_f32;
    out->inv_out_deg_f64 = g->inv_out_deg_f64;
    out->n_dangling = g->n_dangling;
    out->avg_weight = g->avg_weight;
    out->typ_weight = g->typ_weight;
    out->max_weight = g->max_weight;
}

// ---------------------------------------------------------------------------
// Plan Lifecycle
// ---------------------------------------------------------------------------

bm_status bm_cpu_graph_create(const bm_graph_desc *desc,
                              const uint32_t *row_ptr, const uint32_t *col_idx,
                              const float *weights, uint32_t threads,
                              bm_cpu_graph **out)
{
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_GRAPH_MAX_THREADS || threads > BM_SME_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    bm_status st = bm_graph_structure_check(desc, row_ptr, col_idx, weights);
    if (st != BM_OK) {
        return st;
    }

    const uint32_t v = desc->n_vertices;
    const uint32_t e = desc->n_edges;
    const uint32_t eff_threads = (threads == 0u) ? graph_pcores() : threads;

    bm_cpu_graph *g = calloc(1u, sizeof *g);
    if (g == NULL) {
        return BM_ERR_MEMORY;
    }
    pthread_mutex_init(&g->dag_lock, NULL);
    atomic_store_explicit(&g->dag_ready, 0, memory_order_relaxed);
    g->desc = *desc;
    g->threads = eff_threads;

    g->row_ptr = alloc_aligned_128(((size_t)v + 1u) * sizeof(uint32_t));
    g->col_idx = alloc_aligned_128(((size_t)(e > 0u ? e : 1u)) * sizeof(uint32_t));
    g->out_deg = alloc_aligned_128((size_t)v * sizeof(uint32_t));
    g->inv_out_deg_f32 = alloc_aligned_128((size_t)v * sizeof(float));
    g->inv_out_deg_f64 = alloc_aligned_128((size_t)v * sizeof(double));
    if (desc->has_weights) {
        g->weights =
            alloc_aligned_128(((size_t)(e > 0u ? e : 1u)) * sizeof(float));
    }
    if (!g->row_ptr || !g->col_idx || !g->out_deg || !g->inv_out_deg_f32 ||
        !g->inv_out_deg_f64 || (desc->has_weights && !g->weights)) {
        bm_cpu_graph_free(g);
        return BM_ERR_MEMORY;
    }

    memcpy(g->row_ptr, row_ptr, ((size_t)v + 1u) * sizeof(uint32_t));
    if (e > 0u) {
        memcpy(g->col_idx, col_idx, (size_t)e * sizeof(uint32_t));
        if (desc->has_weights) {
            memcpy(g->weights, weights, (size_t)e * sizeof(float));
        }
    }

    uint32_t dang = 0u;
    uint32_t max_od = 0u;
    for (uint32_t u = 0u; u < v; u++) {
        uint32_t d = g->row_ptr[u + 1u] - g->row_ptr[u];
        g->out_deg[u] = d;
        if (d > max_od) {
            max_od = d;
        }
        if (d == 0u) {
            g->inv_out_deg_f32[u] = 0.0f;
            g->inv_out_deg_f64[u] = 0.0;
            dang++;
        } else {
            g->inv_out_deg_f64[u] = 1.0 / (double)d;
            g->inv_out_deg_f32[u] = (float)(1.0 / (double)d);
        }
    }
    g->n_dangling = dang;
    g->max_out_deg = max_od;

    if (desc->has_weights && e > 0u) {
        double wsum = 0.0;
        uint32_t wn = 0u;
        float wmax = 0.0f;
        for (uint32_t p = 0u; p < e; p++) {
            float w = g->weights[p];
            if (w > 0.0f) {
                wsum += (double)w;
                wn++;
                if (w > wmax) {
                    wmax = w;
                }
            }
        }
        g->avg_weight = wn > 0u ? (float)(wsum / (double)wn) : 1.0f;
        g->max_weight = wmax > 0.0f ? wmax : 1.0f;

        // Delta-Stepping wants a delta near the weight of a typical edge, but
        // the arithmetic mean is not that weight once the distribution spans
        // decades: over 1e-6..1e6 the mean sits at 36000 while half the edges
        // are lighter than 1. Bucket a strided sample of the weights by octave
        // and take the low edge of the median octave, which is exact for a
        // single weight (unit graphs get 1) and never above the median.
        enum { WMED_SAMPLES = 2048, WMED_BINS = 128, WMED_BIAS = 64 };
        uint32_t whist[WMED_BINS] = {0};
        uint32_t wsampled = 0u;
        const uint32_t wstride = (e / WMED_SAMPLES) > 0u ? (e / WMED_SAMPLES) : 1u;
        for (uint32_t p = 0u; p < e; p += wstride) {
            float w = g->weights[p];
            if (w > 0.0f) {
                int b = (int)floorf(log2f(w)) + WMED_BIAS;
                if (b < 0) {
                    b = 0;
                }
                if (b >= WMED_BINS) {
                    b = WMED_BINS - 1;
                }
                whist[b]++;
                wsampled++;
            }
        }
        float wtyp = g->avg_weight;
        if (wsampled > 0u) {
            uint32_t acc = 0u;
            const uint32_t half = wsampled / 2u;
            for (int b = 0; b < WMED_BINS; b++) {
                acc += whist[b];
                if (acc > half) {
                    wtyp = exp2f((float)(b - WMED_BIAS));
                    break;
                }
            }
        }
        g->typ_weight = wtyp > 0.0f ? wtyp : g->avg_weight;
    } else {
        g->avg_weight = 1.0f;
        g->max_weight = 1.0f;
        g->typ_weight = 1.0f;
    }

    if ((desc->flags & BM_GRAPH_DIRECTED) != 0u) {
        g->owns_transpose = 1;
        g->in_row_ptr = alloc_aligned_128(((size_t)v + 1u) * sizeof(uint32_t));
        g->in_col_idx =
            alloc_aligned_128(((size_t)(e > 0u ? e : 1u)) * sizeof(uint32_t));
        uint32_t *cur = malloc((size_t)v * sizeof(uint32_t));
        if (!g->in_row_ptr || !g->in_col_idx || !cur) {
            free(cur);
            bm_cpu_graph_free(g);
            return BM_ERR_MEMORY;
        }
        memset(g->in_row_ptr, 0, ((size_t)v + 1u) * sizeof(uint32_t));
        for (uint32_t p = 0u; p < e; p++) {
            g->in_row_ptr[g->col_idx[p] + 1u]++;
        }
        for (uint32_t u = 0u; u < v; u++) {
            g->in_row_ptr[u + 1u] += g->in_row_ptr[u];
            cur[u] = g->in_row_ptr[u];
        }
        for (uint32_t u = 0u; u < v; u++) {
            uint32_t ks = g->row_ptr[u];
            uint32_t ke = g->row_ptr[u + 1u];
            for (uint32_t p = ks; p < ke; p++) {
                uint32_t dst = g->col_idx[p];
                g->in_col_idx[cur[dst]++] = u;
            }
        }
        free(cur);
    } else {
        g->owns_transpose = 0;
        g->in_row_ptr = g->row_ptr;
        g->in_col_idx = g->col_idx;
    }

    *out = g;
    return BM_OK;
}

void bm_cpu_graph_free(bm_cpu_graph *g)
{
    if (g == NULL) {
        return;
    }
    pthread_mutex_destroy(&g->dag_lock);
    free(g->row_ptr);
    free(g->col_idx);
    free(g->weights);
    if (g->owns_transpose) {
        free(g->in_row_ptr);
        free(g->in_col_idx);
    }
    free(g->out_deg);
    free(g->inv_out_deg_f32);
    free(g->inv_out_deg_f64);
    free(g->dag_rp);
    free(g->dag_ci);
    free(g->dag_src);
    free(g->dag_work_prefix);
    free(g);
}

// ---------------------------------------------------------------------------
// Sorting Helper for Adjacency Lists (Zero Allocations, Fast Small-List)
// ---------------------------------------------------------------------------

static inline void sort_u32_small(uint32_t *a, uint32_t n)
{
    for (uint32_t i = 1u; i < n; i++) {
        uint32_t key = a[i];
        uint32_t j = i;
        while (j > 0u && a[j - 1u] > key) {
            a[j] = a[j - 1u];
            j--;
        }
        a[j] = key;
    }
}

static void sort_u32(uint32_t *a, uint32_t n)
{
    if (n <= 1u) {
        return;
    }
    if (n <= 24u) {
        sort_u32_small(a, n);
        return;
    }
    // Iterative introsort / quicksort with median-of-three pivot
    uint32_t lo_stk[64], hi_stk[64];
    int top = 0;
    lo_stk[top] = 0u;
    hi_stk[top] = n;
    top++;
    while (top > 0) {
        top--;
        uint32_t lo = lo_stk[top];
        uint32_t hi = hi_stk[top];
        while (hi - lo > 24u) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            uint32_t x = a[lo], y = a[mid], z = a[hi - 1u];
            uint32_t piv;
            if ((x <= y && y <= z) || (z <= y && y <= x)) {
                piv = y;
            } else if ((y <= x && x <= z) || (z <= x && x <= y)) {
                piv = x;
            } else {
                piv = z;
            }
            uint32_t i = lo, j = hi - 1u;
            for (;;) {
                while (a[i] < piv) {
                    i++;
                }
                while (a[j] > piv) {
                    j--;
                }
                if (i >= j) {
                    break;
                }
                uint32_t t = a[i];
                a[i] = a[j];
                a[j] = t;
                i++;
                j--;
            }
            uint32_t split = j + 1u;
            if (split - lo > hi - split) {
                if (split - lo > 1u && top < 64) {
                    lo_stk[top] = lo;
                    hi_stk[top] = split;
                    top++;
                }
                lo = split;
            } else {
                if (hi - split > 1u && top < 64) {
                    lo_stk[top] = split;
                    hi_stk[top] = hi;
                    top++;
                }
                hi = split;
            }
        }
        if (hi - lo > 1u) {
            sort_u32_small(a + lo, hi - lo);
        }
    }
}

static uint32_t dedup_sorted_u32(uint32_t *a, uint32_t n)
{
    if (n <= 1u) {
        return n;
    }
    uint32_t w = 1u;
    for (uint32_t i = 1u; i < n; i++) {
        if (a[i] != a[w - 1u]) {
            a[w++] = a[i];
        }
    }
    return w;
}

// ---------------------------------------------------------------------------
// Degree-Ordered Simple Undirected DAG Builder (Lazy, Thread-Safe)
// ---------------------------------------------------------------------------

typedef struct dag_sort_ctx {
    const uint32_t *rp;
    uint32_t *ci;
    uint32_t v;
    _Atomic uint32_t next_v;
} dag_sort_ctx;

static void dag_sort_worker(void *arg, uint32_t tid)
{
    (void)tid;
    dag_sort_ctx *c = (dag_sort_ctx *)arg;
    for (;;) {
        uint32_t s =
            atomic_fetch_add_explicit(&c->next_v, 256u, memory_order_relaxed);
        if (s >= c->v) {
            break;
        }
        uint32_t e = s + 256u;
        if (e > c->v) {
            e = c->v;
        }
        for (uint32_t u = s; u < e; u++) {
            uint32_t ks = c->rp[u];
            uint32_t ke = c->rp[u + 1u];
            if (ke - ks > 1u) {
                sort_u32(c->ci + ks, ke - ks);
            }
        }
    }
}

bm_status bm_cpu_graph_prepare_triangles(bm_cpu_graph *g)
{
    if (g == NULL) {
        return BM_ERR_ARG;
    }
    if (atomic_load_explicit(&g->dag_ready, memory_order_acquire) != 0) {
        return BM_OK;
    }

    pthread_mutex_lock(&g->dag_lock);
    if (atomic_load_explicit(&g->dag_ready, memory_order_relaxed) != 0) {
        pthread_mutex_unlock(&g->dag_lock);
        return BM_OK;
    }

    const uint32_t v = g->desc.n_vertices;
    const uint32_t e = g->desc.n_edges;
    const int is_dir = (g->desc.flags & BM_GRAPH_DIRECTED) != 0u;
    const int is_simple = (g->desc.flags & BM_GRAPH_SIMPLE) != 0u;

    if (e == 0u) {
        g->dag_rp = alloc_aligned_128(((size_t)v + 1u) * sizeof(uint32_t));
        g->dag_ci = alloc_aligned_128(sizeof(uint32_t));
        g->dag_src = alloc_aligned_128(sizeof(uint32_t));
        g->dag_work_prefix = alloc_aligned_128(sizeof(uint64_t));
        if (!g->dag_rp || !g->dag_ci || !g->dag_src || !g->dag_work_prefix) {
            free(g->dag_rp);
            free(g->dag_ci);
            free(g->dag_src);
            free(g->dag_work_prefix);
            g->dag_rp = g->dag_ci = g->dag_src = NULL;
            g->dag_work_prefix = NULL;
            pthread_mutex_unlock(&g->dag_lock);
            return BM_ERR_MEMORY;
        }
        memset(g->dag_rp, 0, ((size_t)v + 1u) * sizeof(uint32_t));
        g->dag_work_prefix[0] = 0ull;
        g->dag_m = 0u;
        g->dag_total_work = 0ull;
        atomic_store_explicit(&g->dag_ready, 1, memory_order_release);
        pthread_mutex_unlock(&g->dag_lock);
        return BM_OK;
    }

    // Step 1: Build clean simple undirected degrees & deduplicated edge lists
    // when needed. For BM_GRAPH_UNDIRECTED | BM_GRAPH_SIMPLE we still strip
    // self-loops and deduplicate during DAG construction so results are always
    // exact even if a caller mis-sets BM_GRAPH_SIMPLE.
    uint32_t *sym_rp = NULL;
    uint32_t *sym_ci = NULL;
    uint32_t *deg = calloc((size_t)v, sizeof(uint32_t));
    if (deg == NULL) {
        pthread_mutex_unlock(&g->dag_lock);
        return BM_ERR_MEMORY;
    }

    if (!is_dir && is_simple) {
        for (uint32_t u = 0u; u < v; u++) {
            deg[u] = g->row_ptr[u + 1u] - g->row_ptr[u];
        }
        sym_rp = g->row_ptr;
        sym_ci = g->col_idx;
    } else {
        // Build deduplicated symmetric undirected neighbor lists per vertex.
        // Every directed edge (u -> w) with u != w contributes both (u, w) and
        // (w, u).
        uint32_t *raw_cnt = calloc((size_t)v, sizeof(uint32_t));
        if (raw_cnt == NULL) {
            free(deg);
            pthread_mutex_unlock(&g->dag_lock);
            return BM_ERR_MEMORY;
        }
        for (uint32_t u = 0u; u < v; u++) {
            uint32_t ks = g->row_ptr[u], ke = g->row_ptr[u + 1u];
            for (uint32_t p = ks; p < ke; p++) {
                uint32_t w = g->col_idx[p];
                if (w != u) {
                    raw_cnt[u]++;
                    if (is_dir) {
                        raw_cnt[w]++;
                    }
                }
            }
        }
        uint64_t raw_tot = 0ull;
        for (uint32_t u = 0u; u < v; u++) {
            raw_tot += raw_cnt[u];
        }
        if (raw_tot > (uint64_t)UINT32_MAX) {
            free(raw_cnt);
            free(deg);
            pthread_mutex_unlock(&g->dag_lock);
            return BM_ERR_RANGE;
        }
        sym_rp = malloc(((size_t)v + 1u) * sizeof(uint32_t));
        sym_ci = malloc((size_t)(raw_tot > 0u ? raw_tot : 1u) * sizeof(uint32_t));
        uint32_t *cur = malloc((size_t)v * sizeof(uint32_t));
        if (!sym_rp || !sym_ci || !cur) {
            free(raw_cnt);
            free(sym_rp);
            free(sym_ci);
            free(cur);
            free(deg);
            pthread_mutex_unlock(&g->dag_lock);
            return BM_ERR_MEMORY;
        }
        sym_rp[0] = 0u;
        for (uint32_t u = 0u; u < v; u++) {
            sym_rp[u + 1u] = sym_rp[u] + raw_cnt[u];
            cur[u] = sym_rp[u];
        }
        free(raw_cnt);
        for (uint32_t u = 0u; u < v; u++) {
            uint32_t ks = g->row_ptr[u], ke = g->row_ptr[u + 1u];
            for (uint32_t p = ks; p < ke; p++) {
                uint32_t w = g->col_idx[p];
                if (w != u) {
                    sym_ci[cur[u]++] = w;
                    if (is_dir) {
                        sym_ci[cur[w]++] = u;
                    }
                }
            }
        }
        free(cur);
        // Sort each row in parallel, then deduplicate to get exact simple deg.
        dag_sort_ctx sc = {.rp = sym_rp, .ci = sym_ci, .v = v};
        atomic_init(&sc.next_v, 0u);
        uint32_t nt = (v >= GRAPH_MIN_PARALLEL_V && g->threads > 1u)
                          ? g->threads
                          : 1u;
        if (nt > 1u) {
            bm_sme_pool_run(dag_sort_worker, &sc, nt);
        } else {
            dag_sort_worker(&sc, 0u);
        }
        // Compact deduplicated rows in-place.
        uint32_t write_pos = 0u;
        for (uint32_t u = 0u; u < v; u++) {
            uint32_t ks = sym_rp[u];
            uint32_t ke = sym_rp[u + 1u];
            uint32_t dn = dedup_sorted_u32(sym_ci + ks, ke - ks);
            if (write_pos != ks && dn > 0u) {
                memmove(sym_ci + write_pos, sym_ci + ks,
                        (size_t)dn * sizeof(uint32_t));
            }
            sym_rp[u] = write_pos;
            write_pos += dn;
            deg[u] = dn;
        }
        sym_rp[v] = write_pos;
    }

    // Step 2: Counting sort vertices by (deg[u], u) ascending -> rank[u].
    uint32_t max_deg = 0u;
    for (uint32_t u = 0u; u < v; u++) {
        if (deg[u] > max_deg) {
            max_deg = deg[u];
        }
    }
    uint32_t *bucket = calloc((size_t)max_deg + 2u, sizeof(uint32_t));
    uint32_t *rank = malloc((size_t)v * sizeof(uint32_t));
    if (!bucket || !rank) {
        free(bucket);
        free(rank);
        free(deg);
        if (sym_rp != g->row_ptr) {
            free(sym_rp);
            free(sym_ci);
        }
        pthread_mutex_unlock(&g->dag_lock);
        return BM_ERR_MEMORY;
    }
    for (uint32_t u = 0u; u < v; u++) {
        bucket[deg[u] + 1u]++;
    }
    for (uint32_t d = 0u; d <= max_deg; d++) {
        bucket[d + 1u] += bucket[d];
    }
    for (uint32_t u = 0u; u < v; u++) {
        rank[u] = bucket[deg[u]]++;
    }
    free(bucket);
    free(deg);

    // Step 3: Orient every simple undirected edge from lower rank to higher
    // rank: a = rank[u], b = rank[w]; emit a -> b when a < b.
    uint32_t *dag_deg = calloc((size_t)v, sizeof(uint32_t));
    uint32_t *dag_rp = alloc_aligned_128(((size_t)v + 1u) * sizeof(uint32_t));
    if (!dag_deg || !dag_rp) {
        free(dag_deg);
        free(dag_rp);
        free(rank);
        if (sym_rp != g->row_ptr) {
            free(sym_rp);
            free(sym_ci);
        }
        pthread_mutex_unlock(&g->dag_lock);
        return BM_ERR_MEMORY;
    }

    for (uint32_t u = 0u; u < v; u++) {
        uint32_t a = rank[u];
        uint32_t ks = sym_rp[u], ke = sym_rp[u + 1u];
        for (uint32_t p = ks; p < ke; p++) {
            uint32_t w = sym_ci[p];
            if (w != u && a < rank[w]) {
                dag_deg[a]++;
            }
        }
    }
    uint64_t m64 = 0ull;
    dag_rp[0] = 0u;
    for (uint32_t a = 0u; a < v; a++) {
        m64 += dag_deg[a];
        dag_rp[a + 1u] = (uint32_t)m64;
    }
    const uint32_t m = (uint32_t)m64;
    uint32_t *dag_ci =
        alloc_aligned_128((size_t)(m > 0u ? m : 1u) * sizeof(uint32_t));
    uint32_t *dag_src =
        alloc_aligned_128((size_t)(m > 0u ? m : 1u) * sizeof(uint32_t));
    uint64_t *dag_wp =
        alloc_aligned_128(((size_t)m + 1u) * sizeof(uint64_t));
    uint32_t *cur = malloc((size_t)v * sizeof(uint32_t));
    if (!dag_ci || !dag_src || !dag_wp || !cur) {
        free(dag_deg);
        free(dag_rp);
        free(dag_ci);
        free(dag_src);
        free(dag_wp);
        free(cur);
        free(rank);
        if (sym_rp != g->row_ptr) {
            free(sym_rp);
            free(sym_ci);
        }
        pthread_mutex_unlock(&g->dag_lock);
        return BM_ERR_MEMORY;
    }
    memcpy(cur, dag_rp, (size_t)v * sizeof(uint32_t));
    for (uint32_t u = 0u; u < v; u++) {
        uint32_t a = rank[u];
        uint32_t ks = sym_rp[u], ke = sym_rp[u + 1u];
        for (uint32_t p = ks; p < ke; p++) {
            uint32_t w = sym_ci[p];
            if (w != u) {
                uint32_t b = rank[w];
                if (a < b) {
                    dag_ci[cur[a]++] = b;
                }
            }
        }
    }
    free(cur);
    free(dag_deg);
    free(rank);
    if (sym_rp != g->row_ptr) {
        free(sym_rp);
        free(sym_ci);
    }

    // Step 4: Sort every DAG row ascending in parallel, deduplicate if simple
    // hint was inaccurate, fill dag_src and exact edge work prefix sum.
    dag_sort_ctx sc2 = {.rp = dag_rp, .ci = dag_ci, .v = v};
    atomic_init(&sc2.next_v, 0u);
    uint32_t nt =
        (v >= GRAPH_MIN_PARALLEL_V && g->threads > 1u) ? g->threads : 1u;
    if (nt > 1u) {
        bm_sme_pool_run(dag_sort_worker, &sc2, nt);
    } else {
        dag_sort_worker(&sc2, 0u);
    }

    uint32_t final_m = 0u;
    for (uint32_t a = 0u; a < v; a++) {
        uint32_t ks = dag_rp[a], ke = dag_rp[a + 1u];
        uint32_t dn = dedup_sorted_u32(dag_ci + ks, ke - ks);
        if (final_m != ks && dn > 0u) {
            memmove(dag_ci + final_m, dag_ci + ks,
                    (size_t)dn * sizeof(uint32_t));
        }
        dag_rp[a] = final_m;
        final_m += dn;
    }
    dag_rp[v] = final_m;

    uint64_t wtot = 0ull;
    dag_wp[0] = 0ull;
    for (uint32_t a = 0u; a < v; a++) {
        uint32_t ks = dag_rp[a], ke = dag_rp[a + 1u];
        for (uint32_t p = ks; p < ke; p++) {
            dag_src[p] = a;
            uint32_t b = dag_ci[p];
            uint32_t la = ke - (p + 1u);
            uint32_t lb = dag_rp[b + 1u] - dag_rp[b];
            uint32_t s = la < lb ? la : lb;
            uint32_t l = la < lb ? lb : la;
            uint64_t ew = (s == 0u) ? 1ull : ((uint64_t)s + ((uint64_t)l >> 2));
            wtot += ew;
            dag_wp[p + 1u] = wtot;
        }
    }

    g->dag_m = final_m;
    g->dag_rp = dag_rp;
    g->dag_ci = dag_ci;
    g->dag_src = dag_src;
    g->dag_work_prefix = dag_wp;
    g->dag_total_work = wtot;
    atomic_store_explicit(&g->dag_ready, 1, memory_order_release);
    pthread_mutex_unlock(&g->dag_lock);
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_graph_get_dag_view(bm_cpu_graph *g, bm_cpu_graph_dag_view *out)
{
    bm_status st = bm_cpu_graph_prepare_triangles(g);
    if (st != BM_OK) {
        return st;
    }
    out->v = g->desc.n_vertices;
    out->m = g->dag_m;
    out->dag_rp = g->dag_rp;
    out->dag_ci = g->dag_ci;
    out->dag_src = g->dag_src;
    out->dag_work_prefix = g->dag_work_prefix;
    out->total_work = g->dag_total_work;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Algorithm 1: 10-Core Beamer Direction-Optimizing Push-Pull BFS
// ---------------------------------------------------------------------------

typedef struct bfs_thread_local {
    _Alignas(128) uint32_t count;
    uint64_t scout_edges;
} bfs_thread_local;

typedef struct bfs_epoch_ctx {
    const bm_cpu_graph *g;
    uint32_t source;
    int32_t *dist;
    int32_t *parent;
    uint32_t alpha;
    uint32_t beta;
    uint32_t parts;
    uint32_t at_once;
    uint32_t narrow_run;
    int to_serial;
    int handback;
    int to_pool;
    int no_switch;
    int resume;

    uint32_t n_words;
    uint32_t *front_list;
    uint32_t *next_list;
    uint64_t *front_bits;
    uint64_t *next_bits;
    uint64_t *vis_bits;

    graph_barrier bar;
    _Alignas(128) _Atomic uint32_t claim;
    _Alignas(128) _Atomic uint32_t next_count;
    bfs_thread_local tls[BM_GRAPH_MAX_THREADS];

    // Shared level state updated only inside barrier combine
    uint32_t cur_size;
    uint32_t prev_size;
    uint64_t cur_edges;
    uint64_t edges_rem;
    int32_t depth;
    int mode; // 0 = push, 1 = pull
    int need_list_to_bits;
    int need_bits_to_list;
    int done;

    // Diagnostics
    uint32_t visited;
    uint32_t max_depth;
    uint32_t push_levels;
    uint32_t pull_levels;
} bfs_epoch_ctx;

static inline void bfs_flush_stage(bfs_epoch_ctx *c, const uint32_t *stg,
                                   uint32_t n)
{
    if (n == 0u) {
        return;
    }
    uint32_t pos =
        atomic_fetch_add_explicit(&c->next_count, n, memory_order_relaxed);
    memcpy(c->next_list + pos, stg, (size_t)n * sizeof(uint32_t));
}

static void bfs_fill_init_range(int32_t *dist, int32_t *parent, uint32_t s,
                                uint32_t e)
{
    int32x4_t vinf = vdupq_n_s32(BM_GRAPH_DIST_INF);
    uint32_t i = s;
    for (; i + 16u <= e; i += 16u) {
        vst1q_s32(dist + i, vinf);
        vst1q_s32(dist + i + 4u, vinf);
        vst1q_s32(dist + i + 8u, vinf);
        vst1q_s32(dist + i + 12u, vinf);
    }
    for (; i + 4u <= e; i += 4u) {
        vst1q_s32(dist + i, vinf);
    }
    for (; i < e; i++) {
        dist[i] = BM_GRAPH_DIST_INF;
    }
    if (parent != NULL) {
        int32x4_t vnp = vdupq_n_s32(BM_GRAPH_NO_PARENT);
        i = s;
        for (; i + 16u <= e; i += 16u) {
            vst1q_s32(parent + i, vnp);
            vst1q_s32(parent + i + 4u, vnp);
            vst1q_s32(parent + i + 8u, vnp);
            vst1q_s32(parent + i + 12u, vnp);
        }
        for (; i + 4u <= e; i += 4u) {
            vst1q_s32(parent + i, vnp);
        }
        for (; i < e; i++) {
            parent[i] = BM_GRAPH_NO_PARENT;
        }
    }
}

static void bfs_combine_init(void *arg)
{
    bfs_epoch_ctx *c = (bfs_epoch_ctx *)arg;
    const uint32_t src = c->source;
    c->dist[src] = 0;
    if (c->parent != NULL) {
        c->parent[src] = (int32_t)src;
    }
    c->front_list[0] = src;
    c->cur_size = 1u;
    c->prev_size = 0u;
    c->cur_edges = (uint64_t)c->g->out_deg[src];
    c->edges_rem = (uint64_t)c->g->desc.n_edges;
    c->depth = 0;
    c->mode = 0;
    c->need_list_to_bits = 0;
    c->need_bits_to_list = 0;
    c->done = (c->cur_edges == 0ull) ? 1 : 0;
    c->visited = 1u;
    c->max_depth = 0u;
    c->push_levels = 0u;
    c->pull_levels = 0u;
    c->narrow_run = 0u;
    c->to_serial = 0;
    atomic_store_explicit(&c->claim, 0u, memory_order_relaxed);
    atomic_store_explicit(&c->next_count, 0u, memory_order_relaxed);
}

static void bfs_combine_after_level(void *arg)
{
    bfs_epoch_ctx *c = (bfs_epoch_ctx *)arg;
    const uint32_t v = c->g->desc.n_vertices;
    uint32_t total = 0u;
    uint64_t edges = 0ull;
    for (uint32_t t = 0u; t < c->parts; t++) {
        total += c->tls[t].count;
        edges += c->tls[t].scout_edges;
    }

    if (c->mode == 0) {
        c->push_levels++;
        uint32_t *tmp = c->front_list;
        c->front_list = c->next_list;
        c->next_list = tmp;
    } else {
        c->pull_levels++;
        uint64_t *tmp = c->front_bits;
        c->front_bits = c->next_bits;
        c->next_bits = tmp;
    }

    if (total == 0u) {
        c->done = 1;
        return;
    }

    c->depth++;
    c->max_depth = (uint32_t)c->depth;
    c->visited += total;
    c->prev_size = c->cur_size;
    c->cur_size = total;
    c->cur_edges = edges;
    if (c->no_switch) {
        c->narrow_run = 0u;
    } else if (total <= GRAPH_BFS_SERIAL_WIDTH) {
        if (++c->narrow_run >= GRAPH_BFS_SERIAL_LEVELS) {
            c->to_serial = 1;
        }
    } else {
        c->narrow_run = 0u;
    }
    if (c->edges_rem > edges) {
        c->edges_rem -= edges;
    } else {
        c->edges_rem = 0ull;
    }

    c->need_list_to_bits = 0;
    c->need_bits_to_list = 0;
    if (c->mode == 0) {
        if (v >= 256u && c->cur_size >= c->prev_size &&
            c->cur_edges > (c->edges_rem / (uint64_t)c->alpha)) {
            c->mode = 1;
            c->need_list_to_bits = 1;
        }
    } else {
        if (c->cur_size < c->prev_size && c->cur_size < (v / c->beta)) {
            c->mode = 0;
            c->need_bits_to_list = 1;
        }
    }
    atomic_store_explicit(&c->claim, 0u, memory_order_relaxed);
    atomic_store_explicit(&c->next_count, 0u, memory_order_relaxed);
}

static void bfs_combine_reset_claim(void *arg)
{
    bfs_epoch_ctx *c = (bfs_epoch_ctx *)arg;
    atomic_store_explicit(&c->claim, 0u, memory_order_relaxed);
    atomic_store_explicit(&c->next_count, 0u, memory_order_relaxed);
}

static void bfs_combine_bits_done(void *arg)
{
    bfs_epoch_ctx *c = (bfs_epoch_ctx *)arg;
    uint32_t *tmp = c->front_list;
    c->front_list = c->next_list;
    c->next_list = tmp;
    c->cur_size = atomic_load_explicit(&c->next_count, memory_order_relaxed);
    atomic_store_explicit(&c->claim, 0u, memory_order_relaxed);
    atomic_store_explicit(&c->next_count, 0u, memory_order_relaxed);
}

// 1 when a serial level has outgrown one thread and the pool should take the
// search back. Only armed while finishing a search the pool started.
static int bfs_hand_back(bfs_epoch_ctx *c, uint32_t width)
{
    if (c->handback && width > GRAPH_BFS_POOL_MIN_WIDTH) {
        c->to_pool = 1;
        return 1;
    }
    return 0;
}

static void bfs_run_serial(bfs_epoch_ctx *c, int parallel_init)
{
    (void)parallel_init;
    const bm_cpu_graph *g = c->g;
    const uint32_t v = g->desc.n_vertices;
    const uint32_t nw = c->n_words;
    // Keep dist[] 100% resident in this core's private L2 cache via 4x-unrolled
    // NEON fill (avoids cross-cluster Modified->Shared transfers on first write).
    bfs_fill_init_range(c->dist, c->parent, 0u, v);
    bfs_combine_init(c);

    const uint32_t *rp = g->row_ptr;
    const uint32_t *ci = g->col_idx;
    const uint32_t *od = g->out_deg;
    int32_t *dist = c->dist;
    int32_t *parent = c->parent;

    // Fast restrict single-queue Push for low-degree high-diameter graphs
    // (2D/3D grids, FEM meshes, road networks): keeps dist[] in private L2,
    // eliminates dist[u] and rp[u+1] alias reloads via level_end + restrict,
    // and avoids 64-bit bitmap store-to-load forwarding chains on adjacent IDs.
    if (g->max_out_deg <= 16u && !c->done) {
        const uint32_t *restrict rrp = rp;
        const uint32_t *restrict rci = ci;
        int32_t *restrict rdist = dist;
        int32_t *restrict rpar = parent;
        uint32_t *restrict q = c->front_list;

        uint32_t head = 0u, tail = 1u, level_end = 1u;
        int32_t nd = 1;
        uint32_t plv = 0u;
        uint64_t edges_rem = c->edges_rem;
        int switched_pull = 0;

        while (head < tail) {
            const uint32_t prev_tail = tail;
            if (rpar == NULL) {
                while (head < level_end) {
                    uint32_t u = q[head++];
                    uint32_t ks = rrp[u], ke = rrp[u + 1u];
                    for (uint32_t p = ks; p < ke; p++) {
                        uint32_t w = rci[p];
                        if (rdist[w] == BM_GRAPH_DIST_INF) {
                            rdist[w] = nd;
                            q[tail++] = w;
                        }
                    }
                }
            } else {
                while (head < level_end) {
                    uint32_t u = q[head++];
                    uint32_t ks = rrp[u], ke = rrp[u + 1u];
                    for (uint32_t p = ks; p < ke; p++) {
                        uint32_t w = rci[p];
                        if (rdist[w] == BM_GRAPH_DIST_INF) {
                            rdist[w] = nd;
                            rpar[w] = (int32_t)u;
                            q[tail++] = w;
                        }
                    }
                }
            }
            plv++;
            uint32_t cnt = tail - prev_tail;
            if (cnt == 0u) {
                break;
            }
            c->depth = nd;
            c->max_depth = (uint32_t)nd;
            c->visited += cnt;
            c->prev_size = c->cur_size;
            c->cur_size = cnt;
            if (bfs_hand_back(c, cnt)) {
                return;
            }
            uint64_t edges = (uint64_t)cnt * (uint64_t)g->max_out_deg;
            c->cur_edges = edges;
            edges_rem = (edges_rem > edges) ? (edges_rem - edges) : 0ull;
            c->edges_rem = edges_rem;
            level_end = tail;
            nd++;

            if (v >= 256u && cnt >= c->prev_size &&
                edges > edges_rem / (uint64_t)c->alpha) {
                memset(c->vis_bits, 0, (size_t)nw * sizeof(uint64_t));
                memset(c->front_bits, 0, (size_t)nw * sizeof(uint64_t));
                for (uint32_t i = 0u; i < tail; i++) {
                    uint32_t x = q[i];
                    c->vis_bits[x >> 6] |= 1ull << (x & 63u);
                }
                for (uint32_t i = prev_tail; i < tail; i++) {
                    uint32_t x = q[i];
                    c->front_bits[x >> 6] |= 1ull << (x & 63u);
                }
                c->mode = 1;
                c->push_levels = plv;
                switched_pull = 1;
                break;
            }
        }
        if (!switched_pull) {
            c->push_levels = plv;
            return;
        }
    } else {
        memset(c->vis_bits, 0, (size_t)nw * sizeof(uint64_t));
        c->vis_bits[c->source >> 6] = 1ull << (c->source & 63u);
    }

    uint64_t *vb_arr = c->vis_bits;

    while (!c->done) {
        const int32_t nd = c->depth + 1;
        uint32_t cnt = 0u;
        uint64_t edges = 0ull;
        if (c->mode == 0) {
            const uint32_t fsz = c->cur_size;
            const uint32_t *fl = c->front_list;
            uint32_t *nl = c->next_list;
            for (uint32_t i = 0u; i < fsz; i++) {
                uint32_t u = fl[i];
                uint32_t ks = rp[u], ke = rp[u + 1u];
                for (uint32_t p = ks; p < ke; p++) {
                    uint32_t w = ci[p];
                    if (dist[w] == BM_GRAPH_DIST_INF) {
                        dist[w] = nd;
                        if (parent != NULL) {
                            parent[w] = (int32_t)u;
                        }
                        vb_arr[w >> 6] |= 1ull << (w & 63u);
                        nl[cnt++] = w;
                        edges += (uint64_t)od[w];
                    }
                }
            }
            c->push_levels++;
            if (cnt == 0u) {
                break;
            }
            uint32_t *tmp = c->front_list;
            c->front_list = c->next_list;
            c->next_list = tmp;
            c->depth = nd;
            c->max_depth = (uint32_t)nd;
            c->visited += cnt;
            c->prev_size = c->cur_size;
            c->cur_size = cnt;
            if (bfs_hand_back(c, cnt)) {
                return;
            }
            c->cur_edges = edges;
            c->edges_rem = (c->edges_rem > edges) ? (c->edges_rem - edges) : 0u;
            if (v >= 256u && cnt >= c->prev_size &&
                edges > c->edges_rem / (uint64_t)c->alpha) {
                memset(c->front_bits, 0, (size_t)nw * sizeof(uint64_t));
                for (uint32_t i = 0u; i < cnt; i++) {
                    uint32_t w = c->front_list[i];
                    c->front_bits[w >> 6] |= 1ull << (w & 63u);
                }
                c->mode = 1;
            }
        } else {
            const uint32_t *irp = g->in_row_ptr;
            const uint32_t *ici = g->in_col_idx;
            const uint32_t *od = g->out_deg;
            const uint64_t *fb = c->front_bits;
            for (uint32_t w = 0u; w < nw; w++) {
                uint64_t vb = c->vis_bits[w];
                uint64_t unvis = ~vb;
                uint32_t base = w << 6;
                if (base + 64u > v) {
                    uint32_t rem = v - base;
                    unvis &= (1ull << rem) - 1ull;
                }
                uint64_t nb = 0ull;
                while (unvis != 0ull) {
                    uint32_t bit = (uint32_t)__builtin_ctzll(unvis);
                    unvis &= unvis - 1ull;
                    uint32_t u = base + bit;
                    uint32_t ks = irp[u], ke = irp[u + 1u];
                    for (uint32_t p = ks; p < ke; p++) {
                        uint32_t nbr = ici[p];
                        if ((fb[nbr >> 6] >> (nbr & 63u)) & 1ull) {
                            c->dist[u] = nd;
                            if (c->parent != NULL) {
                                c->parent[u] = (int32_t)nbr;
                            }
                            nb |= 1ull << bit;
                            cnt++;
                            edges += (uint64_t)od[u];
                            break;
                        }
                    }
                }
                c->next_bits[w] = nb;
                c->vis_bits[w] = vb | nb;
            }
            c->pull_levels++;
            if (cnt == 0u) {
                break;
            }
            uint64_t *tmp = c->front_bits;
            c->front_bits = c->next_bits;
            c->next_bits = tmp;
            c->depth = nd;
            c->max_depth = (uint32_t)nd;
            c->visited += cnt;
            c->prev_size = c->cur_size;
            c->cur_size = cnt;
            if (bfs_hand_back(c, cnt)) {
                return;
            }
            c->cur_edges = edges;
            c->edges_rem = (c->edges_rem > edges) ? (c->edges_rem - edges) : 0u;
            if (cnt < c->prev_size && cnt < (v / c->beta)) {
                uint32_t out_n = 0u;
                for (uint32_t w = 0u; w < nw; w++) {
                    uint64_t bits = c->front_bits[w];
                    uint32_t base = w << 6;
                    while (bits != 0ull) {
                        uint32_t bit = (uint32_t)__builtin_ctzll(bits);
                        bits &= bits - 1ull;
                        c->front_list[out_n++] = base + bit;
                    }
                }
                c->cur_size = out_n;
                c->mode = 0;
            }
        }
    }
}

static void bfs_epoch_worker(void *arg, uint32_t tid)
{
    bfs_epoch_ctx *c = (bfs_epoch_ctx *)arg;
    if (c->at_once != c->parts) {
        if (tid == 0u) {
            bfs_run_serial(c, 0);
        }
        return;
    }

    const bm_cpu_graph *g = c->g;
    const uint32_t v = g->desc.n_vertices;
    const uint32_t nw = c->n_words;
    const uint32_t P = c->parts;
    _Atomic int32_t *adist = (_Atomic int32_t *)c->dist;

    // Parallel initialization (vis_bits/front_bits are built lazily on pull).
    // A handed-back search resumes on the state the serial phase left behind.
    const uint32_t ws = (uint32_t)(((uint64_t)tid * nw) / P);
    const uint32_t we = (uint32_t)(((uint64_t)(tid + 1u) * nw) / P);
    if (!c->resume) {
        const uint32_t vs = (uint32_t)(((uint64_t)tid * v) / P);
        const uint32_t ve = (uint32_t)(((uint64_t)(tid + 1u) * v) / P);
        bfs_fill_init_range(c->dist, c->parent, vs, ve);
        graph_barrier_sync(&c->bar, bfs_combine_init, c);
    }

    const uint32_t *rp = g->row_ptr;
    const uint32_t *ci = g->col_idx;
    const uint32_t *irp = g->in_row_ptr;
    const uint32_t *ici = g->in_col_idx;
    const uint32_t *od = g->out_deg;

    while (!c->done) {
        if (c->to_serial) {
            break;
        }
        const int32_t nd = c->depth + 1;
        uint32_t lcnt = 0u;
        uint64_t ledges = 0ull;

        if (c->mode == 0) {
            const uint32_t fsz = c->cur_size;
            const int low_deg = (g->max_out_deg <= 16u);
            if (c->cur_edges < 8192ull && fsz < 1024u) {
                // Zero-atomic single-core Push on tiny frontiers
                if (tid == 0u) {
                    int32_t *d = c->dist;
                    int32_t *par = c->parent;
                    uint32_t *nl = c->next_list;
                    for (uint32_t i = 0u; i < fsz; i++) {
                        uint32_t u = c->front_list[i];
                        uint32_t ks = rp[u], ke = rp[u + 1u];
                        for (uint32_t p = ks; p < ke; p++) {
                            uint32_t w = ci[p];
                            if (d[w] == BM_GRAPH_DIST_INF) {
                                d[w] = nd;
                                if (par != NULL) {
                                    par[w] = (int32_t)u;
                                }
                                nl[lcnt++] = w;
                                if (!low_deg) {
                                    ledges += (uint64_t)od[w];
                                }
                            }
                        }
                    }
                    if (low_deg) {
                        ledges = (uint64_t)lcnt * (uint64_t)g->max_out_deg;
                    }
                }
            } else if (fsz <= 16u) {
                uint32_t stg[512];
                uint32_t sn = 0u;
                for (uint32_t i = 0u; i < fsz; i++) {
                    uint32_t u = c->front_list[i];
                    uint32_t ks = rp[u], ke = rp[u + 1u];
                    uint32_t deg = ke - ks;
                    uint32_t ps = ks + (uint32_t)(((uint64_t)tid * deg) / P);
                    uint32_t pe =
                        ks + (uint32_t)(((uint64_t)(tid + 1u) * deg) / P);
                    for (uint32_t p = ps; p < pe; p++) {
                        uint32_t w = ci[p];
                        if (atomic_load_explicit(&adist[w],
                                                 memory_order_relaxed) ==
                            BM_GRAPH_DIST_INF) {
                            int32_t exp = BM_GRAPH_DIST_INF;
                            if (atomic_compare_exchange_strong_explicit(
                                    &adist[w], &exp, nd, memory_order_relaxed,
                                    memory_order_relaxed)) {
                                if (c->parent != NULL) {
                                    c->parent[w] = (int32_t)u;
                                }
                                stg[sn++] = w;
                                if (sn == 512u) {
                                    bfs_flush_stage(c, stg, sn);
                                    sn = 0u;
                                }
                                lcnt++;
                                ledges += (uint64_t)od[w];
                            }
                        }
                    }
                }
                if (sn > 0u) {
                    bfs_flush_stage(c, stg, sn);
                }
            } else {
                // Contiguous static partition for spatial locality (zero claim
                // contention on grids/meshes), with dynamic stealing only when
                // high-degree skew is present (avg frontier deg > 32).
                uint32_t stg[512];
                uint32_t sn = 0u;
                if (low_deg || c->cur_edges <= (uint64_t)fsz * 32ull) {
                    const uint32_t s =
                        (uint32_t)(((uint64_t)tid * fsz) / P);
                    const uint32_t e =
                        (uint32_t)(((uint64_t)(tid + 1u) * fsz) / P);
                    for (uint32_t i = s; i < e; i++) {
                        if (i + 8u < e) {
                            uint32_t u_pf = c->front_list[i + 8u];
                            __builtin_prefetch(&rp[u_pf], 0, 1);
                            __builtin_prefetch(&ci[rp[u_pf]], 0, 1);
                        }
                        uint32_t u = c->front_list[i];
                        uint32_t ks = rp[u], ke = rp[u + 1u];
                        for (uint32_t p = ks; p < ke; p++) {
                            uint32_t w = ci[p];
                            if (atomic_load_explicit(&adist[w],
                                                     memory_order_relaxed) ==
                                BM_GRAPH_DIST_INF) {
                                int32_t exp = BM_GRAPH_DIST_INF;
                                if (atomic_compare_exchange_strong_explicit(
                                        &adist[w], &exp, nd,
                                        memory_order_relaxed,
                                        memory_order_relaxed)) {
                                    if (c->parent != NULL) {
                                        c->parent[w] = (int32_t)u;
                                    }
                                    stg[sn++] = w;
                                    if (sn == 512u) {
                                        bfs_flush_stage(c, stg, sn);
                                        sn = 0u;
                                    }
                                    lcnt++;
                                    if (!low_deg) {
                                        ledges += (uint64_t)od[w];
                                    }
                                }
                            }
                        }
                    }
                    if (low_deg) {
                        ledges = (uint64_t)lcnt * (uint64_t)g->max_out_deg;
                    }
                } else {
                    const uint32_t chunk = (fsz >= 1024u) ? 64u : 8u;
                    for (;;) {
                        uint32_t s = atomic_fetch_add_explicit(
                            &c->claim, chunk, memory_order_relaxed);
                        if (s >= fsz) {
                            break;
                        }
                        uint32_t e = s + chunk;
                        if (e > fsz) {
                            e = fsz;
                        }
                        for (uint32_t i = s; i < e; i++) {
                            uint32_t u = c->front_list[i];
                            uint32_t ks = rp[u], ke = rp[u + 1u];
                            for (uint32_t p = ks; p < ke; p++) {
                                uint32_t w = ci[p];
                                if (atomic_load_explicit(
                                        &adist[w], memory_order_relaxed) ==
                                    BM_GRAPH_DIST_INF) {
                                    int32_t exp = BM_GRAPH_DIST_INF;
                                    if (atomic_compare_exchange_strong_explicit(
                                            &adist[w], &exp, nd,
                                            memory_order_relaxed,
                                            memory_order_relaxed)) {
                                        if (c->parent != NULL) {
                                            c->parent[w] = (int32_t)u;
                                        }
                                        stg[sn++] = w;
                                        if (sn == 512u) {
                                            bfs_flush_stage(c, stg, sn);
                                            sn = 0u;
                                        }
                                        lcnt++;
                                        ledges += (uint64_t)od[w];
                                    }
                                }
                            }
                        }
                    }
                }
                if (sn > 0u) {
                    bfs_flush_stage(c, stg, sn);
                }
            }
            c->tls[tid].count = lcnt;
            c->tls[tid].scout_edges = ledges;
            graph_barrier_sync(&c->bar, bfs_combine_after_level, c);
            if (c->done) {
                break;
            }
            if (c->need_list_to_bits) {
                // Zero-atomic word-exclusive build of BOTH vis_bits and
                // front_bits directly from dist[] in one pass!
                const int32_t cur_d = c->depth;
                const int32_t *d = c->dist;
                for (uint32_t w = ws; w < we; w++) {
                    uint32_t base = w << 6;
                    uint32_t end = (base + 64u < v) ? (base + 64u) : v;
                    uint64_t vb = 0ull, fb = 0ull;
                    for (uint32_t u = base; u < end; u++) {
                        int32_t du = d[u];
                        if (du != BM_GRAPH_DIST_INF) {
                            uint64_t b = 1ull << (u - base);
                            vb |= b;
                            if (du == cur_d) {
                                fb |= b;
                            }
                        }
                    }
                    c->vis_bits[w] = vb;
                    c->front_bits[w] = fb;
                }
                graph_barrier_sync(&c->bar, bfs_combine_reset_claim, c);
            }
        } else {
            // Bottom-up Pull: exclusive 64-vertex words -> zero atomics!
            const uint64_t *fb = c->front_bits;
            const uint32_t wchunk = (nw >= 256u) ? 32u : 4u;
            for (;;) {
                uint32_t s = atomic_fetch_add_explicit(&c->claim, wchunk,
                                                       memory_order_relaxed);
                if (s >= nw) {
                    break;
                }
                uint32_t e = s + wchunk;
                if (e > nw) {
                    e = nw;
                }
                for (uint32_t w = s; w < e; w++) {
                    uint64_t vb = c->vis_bits[w];
                    if (vb == ~0ull) {
                        c->next_bits[w] = 0ull;
                        continue;
                    }
                    uint64_t unvis = ~vb;
                    uint32_t base = w << 6;
                    if (base + 64u > v) {
                        uint32_t rem = v - base;
                        unvis &= (1ull << rem) - 1ull;
                    }
                    uint64_t nb = 0ull;
                    while (unvis != 0ull) {
                        uint32_t bit = (uint32_t)__builtin_ctzll(unvis);
                        unvis &= unvis - 1ull;
                        uint32_t u = base + bit;
                        uint32_t ks = irp[u], ke = irp[u + 1u];
                        for (uint32_t p = ks; p < ke; p++) {
                            uint32_t nbr = ici[p];
                            if ((fb[nbr >> 6] >> (nbr & 63u)) & 1ull) {
                                c->dist[u] = nd;
                                if (c->parent != NULL) {
                                    c->parent[u] = (int32_t)nbr;
                                }
                                nb |= 1ull << bit;
                                lcnt++;
                                ledges += (uint64_t)od[u];
                                break;
                            }
                        }
                    }
                    c->next_bits[w] = nb;
                    c->vis_bits[w] = vb | nb;
                }
            }
            c->tls[tid].count = lcnt;
            c->tls[tid].scout_edges = ledges;
            graph_barrier_sync(&c->bar, bfs_combine_after_level, c);
            if (c->done) {
                break;
            }
            if (c->need_bits_to_list) {
                uint32_t stg[64];
                uint32_t sn = 0u;
                for (uint32_t w = ws; w < we; w++) {
                    uint64_t bits = c->front_bits[w];
                    uint32_t base = w << 6;
                    while (bits != 0ull) {
                        uint32_t bit = (uint32_t)__builtin_ctzll(bits);
                        bits &= bits - 1ull;
                        stg[sn++] = base + bit;
                        if (sn == 64u) {
                            bfs_flush_stage(c, stg, sn);
                            sn = 0u;
                        }
                    }
                }
                if (sn > 0u) {
                    bfs_flush_stage(c, stg, sn);
                }
                graph_barrier_sync(&c->bar, bfs_combine_bits_done, c);
            }
        }
    }
}

bm_status bm_cpu_graph_bfs(bm_cpu_graph *g, uint32_t source, int32_t *dist,
                           int32_t *parent, const bm_graph_bfs_params *params,
                           bm_graph_bfs_info *info)
{
    if (g == NULL || dist == NULL || source >= g->desc.n_vertices) {
        return BM_ERR_ARG;
    }
    if (params != NULL) {
        bm_status st = bm_graph_bfs_params_check(params);
        if (st != BM_OK) {
            return st;
        }
    }
    const uint32_t v = g->desc.n_vertices;
    if (parent != NULL && ptrs_overlap(dist, (size_t)v * sizeof(int32_t),
                                       parent, (size_t)v * sizeof(int32_t))) {
        return BM_ERR_ARG;
    }

    const uint32_t alpha = (params != NULL && params->alpha > 0u)
                               ? params->alpha
                               : GRAPH_DEFAULT_BFS_ALPHA;
    const uint32_t beta = (params != NULL && params->beta > 0u)
                              ? params->beta
                              : GRAPH_DEFAULT_BFS_BETA;

    uint32_t parts = g->threads;
    int use_l1_bitmap = 0;
    if (v < GRAPH_MIN_PARALLEL_V || g->desc.n_edges < GRAPH_MIN_PARALLEL_E) {
        parts = 1u;
    } else if (g->max_out_deg <= 16u && v <= 2097152u) {
        // Low-degree meshes (e.g. 2D/3D grids, FEM meshes, road networks) have
        // narrow high-diameter wavefronts where L1-resident 1-bit vis_bits +
        // parallel NEON init avoids multi-core CAS contention and per-level
        // barriers while keeping 100% of neighbor checks in L1D cache.
        use_l1_bitmap = 1;
    }

    const uint32_t nw = (v + 63u) >> 6;
    const size_t list_bytes = graph_skew_stride((size_t)v * sizeof(uint32_t));
    const size_t bits_bytes = graph_skew_stride((size_t)nw * sizeof(uint64_t));
    const size_t total_scratch = 2u * list_bytes + 3u * bits_bytes;
    int slot = -1;
    uint8_t *sc = (uint8_t *)cpu_scratch_acquire(total_scratch, &slot);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }

    bfs_epoch_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.g = g;
    ctx.source = source;
    ctx.dist = dist;
    ctx.parent = parent;
    ctx.alpha = alpha;
    ctx.beta = beta;
    ctx.parts = parts;
    ctx.n_words = nw;
    ctx.front_list = (uint32_t *)sc;
    ctx.next_list = (uint32_t *)(sc + list_bytes);
    ctx.front_bits = (uint64_t *)(sc + 2u * list_bytes);
    ctx.next_bits = (uint64_t *)(sc + 2u * list_bytes + bits_bytes);
    ctx.vis_bits = (uint64_t *)(sc + 2u * list_bytes + 2u * bits_bytes);

    if (parts <= 1u || use_l1_bitmap) {
        ctx.at_once = 1u;
        bfs_run_serial(&ctx, use_l1_bitmap);
    } else {
        graph_barrier_init(&ctx.bar, parts);
        bm_sme_pool_run_report(bfs_epoch_worker, &ctx, parts, &ctx.at_once);
        if (ctx.to_serial && ctx.at_once == ctx.parts) {
            ctx.handback = 1;
            bfs_run_serial(&ctx, 0);
            if (ctx.to_pool) {
                ctx.no_switch = 1;
                ctx.handback = 0;
                ctx.resume = 1;
                ctx.at_once = 0;
                graph_barrier_init(&ctx.bar, parts);
                bm_sme_pool_run_report(bfs_epoch_worker, &ctx, parts,
                                       &ctx.at_once);
            }
        }
    }

    cpu_scratch_release(slot, sc);

    if (info != NULL) {
        info->max_depth = ctx.max_depth;
        info->visited = ctx.visited;
        info->push_levels = ctx.push_levels;
        info->pull_levels = ctx.pull_levels;
        info->gpu_ns = 0.0;
    }
    return BM_OK;
}

// Hidden slice helper for BM_GRAPH_HETERO Pull BFS over disjoint [v_start, v_end)
typedef struct bfs_pull_slice_ctx {
    const bm_cpu_graph *g;
    const uint64_t *front_bits;
    const uint64_t *vis_bits;
    int32_t *dist;
    int32_t *parent;
    int32_t next_depth;
    uint32_t v_start;
    uint32_t v_end;
    uint32_t parts;
    _Alignas(128) _Atomic uint32_t claim;
    struct {
        _Alignas(128) uint32_t found;
        uint64_t edges;
    } tls[BM_GRAPH_MAX_THREADS];
} bfs_pull_slice_ctx;

static void bfs_pull_slice_worker(void *arg, uint32_t tid)
{
    bfs_pull_slice_ctx *c = (bfs_pull_slice_ctx *)arg;
    const uint32_t *irp = c->g->in_row_ptr;
    const uint32_t *ici = c->g->in_col_idx;
    const uint32_t *od = c->g->out_deg;
    const uint64_t *fb = c->front_bits;
    const uint64_t *vb = c->vis_bits;
    const uint32_t v_end = c->v_end;
    const int32_t nd = c->next_depth;

    uint32_t found = 0u;
    uint64_t edges = 0ull;
    const uint32_t chunk = 512u;
    for (;;) {
        uint32_t s = c->v_start + atomic_fetch_add_explicit(
                                      &c->claim, chunk, memory_order_relaxed);
        if (s >= v_end) {
            break;
        }
        uint32_t e = s + chunk;
        if (e > v_end) {
            e = v_end;
        }
        for (uint32_t u = s; u < e; u++) {
            if ((vb[u >> 6] >> (u & 63u)) & 1ull) {
                continue;
            }
            uint32_t ks = irp[u], ke = irp[u + 1u];
            for (uint32_t p = ks; p < ke; p++) {
                uint32_t nbr = ici[p];
                if ((fb[nbr >> 6] >> (nbr & 63u)) & 1ull) {
                    c->dist[u] = nd;
                    if (c->parent != NULL) {
                        c->parent[u] = (int32_t)nbr;
                    }
                    found++;
                    edges += (uint64_t)od[u];
                    break;
                }
            }
        }
    }
    c->tls[tid].found = found;
    c->tls[tid].edges = edges;
}

__attribute__((visibility("hidden"))) void bm_cpu_graph_bfs_pull_slice(
    const bm_cpu_graph *g, const uint64_t *front_bits, const uint64_t *vis_bits,
    int32_t *dist, int32_t *parent, int32_t next_depth, uint32_t v_start,
    uint32_t v_end, uint32_t threads, uint32_t *found_count_out,
    uint64_t *found_edges_out)
{
    if (v_end <= v_start) {
        if (found_count_out != NULL) {
            *found_count_out = 0u;
        }
        if (found_edges_out != NULL) {
            *found_edges_out = 0ull;
        }
        return;
    }
    uint32_t parts = (threads == 0u) ? g->threads : threads;
    if (parts > BM_GRAPH_MAX_THREADS) {
        parts = BM_GRAPH_MAX_THREADS;
    }
    if (v_end - v_start < 1024u) {
        parts = 1u;
    }
    bfs_pull_slice_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.g = g;
    ctx.front_bits = front_bits;
    ctx.vis_bits = vis_bits;
    ctx.dist = dist;
    ctx.parent = parent;
    ctx.next_depth = next_depth;
    ctx.v_start = v_start;
    ctx.v_end = v_end;
    ctx.parts = parts;
    atomic_init(&ctx.claim, 0u);
    if (parts <= 1u) {
        bfs_pull_slice_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(bfs_pull_slice_worker, &ctx, parts);
    }
    uint32_t tf = 0u;
    uint64_t te = 0ull;
    for (uint32_t t = 0u; t < parts; t++) {
        tf += ctx.tls[t].found;
        te += ctx.tls[t].edges;
    }
    if (found_count_out != NULL) {
        *found_count_out = tf;
    }
    if (found_edges_out != NULL) {
        *found_edges_out = te;
    }
}

// ---------------------------------------------------------------------------
// Algorithm 2: 10-Core Parallel Delta-Stepping SSSP
// ---------------------------------------------------------------------------

static inline int atomic_relax_f32(_Atomic uint32_t *slot, float nd)
{
    uint32_t nb = f32_to_u32(nd == 0.0f ? 0.0f : nd);
    uint32_t cur = atomic_load_explicit(slot, memory_order_relaxed);
    while (nb < cur) {
        if (atomic_compare_exchange_weak_explicit(
                slot, &cur, nb, memory_order_relaxed, memory_order_relaxed)) {
            return 1;
        }
    }
    return 0;
}

typedef struct sssp_vec {
    uint32_t *data;
    uint32_t count;
    uint32_t cap;
} sssp_vec;

static int sssp_vec_push(sssp_vec *vec, uint32_t val)
{
    if (vec->count == vec->cap) {
        uint32_t ncap = (vec->cap == 0u) ? 256u : (vec->cap * 2u);
        uint32_t *nd = realloc(vec->data, (size_t)ncap * sizeof(uint32_t));
        if (nd == NULL) {
            return 0;
        }
        vec->data = nd;
        vec->cap = ncap;
    }
    vec->data[vec->count++] = val;
    return 1;
}

typedef struct sssp_tls {
    _Alignas(128) sssp_vec bins[GRAPH_SSSP_ROLLING_BINS];
    sssp_vec overflow;
    sssp_vec same_bin;
    uint32_t offset;
    int oom;
} sssp_tls;

typedef struct sssp_ctx {
    const bm_cpu_graph *g;
    uint32_t source;
    float *dist;
    float delta;
    double inv_delta;
    uint32_t max_iters;
    uint32_t parts;
    uint32_t at_once;

    uint32_t *frontier;
    uint32_t f_size;
    // Set by the combine thread: the current bucket is not backed by a shared
    // bin, so the frontier has to be filled from the per-thread same_bin lists
    // before the next round. Decided there because the fan-in writes the very
    // count a worker would otherwise test.
    int need_copy;
    sssp_vec shared_bins[GRAPH_SSSP_ROLLING_BINS];
    sssp_vec shared_overflow;
    uint64_t cur_bin;
    uint32_t iters;
    int done;
    int oom;

    graph_barrier bar;
    _Alignas(128) _Atomic uint32_t claim;
    sssp_tls tls[BM_GRAPH_MAX_THREADS];
} sssp_ctx;

static inline uint64_t sssp_bin_of(float d, double inv_delta)
{
    double b = (double)d * inv_delta;
    if (b >= (double)UINT64_MAX - 1024.0) {
        return UINT64_MAX - 1ull;
    }
    return (uint64_t)b;
}

static void sssp_combine_init(void *arg)
{
    sssp_ctx *c = (sssp_ctx *)arg;
    c->dist[c->source] = 0.0f;
    c->frontier[0] = c->source;
    c->f_size = 1u;
    c->need_copy = 0;
    c->cur_bin = 0ull;
    c->iters = 0u;
    c->done = (c->g->out_deg[c->source] == 0u) ? 1 : 0;
    atomic_store_explicit(&c->claim, 0u, memory_order_relaxed);
}

static void sssp_combine_step(void *arg)
{
    sssp_ctx *c = (sssp_ctx *)arg;
    c->iters++;
    c->need_copy = 0;
    for (uint32_t t = 0u; t < c->parts; t++) {
        if (c->tls[t].oom) {
            c->oom = 1;
            c->done = 1;
            return;
        }
    }
    if (c->max_iters > 0u && c->iters >= c->max_iters) {
        c->done = 1;
        return;
    }

    // Check if any vertex remains in same_bin
    uint32_t same_tot = 0u;
    for (uint32_t t = 0u; t < c->parts; t++) {
        c->tls[t].offset = same_tot;
        same_tot += c->tls[t].same_bin.count;
    }
    if (same_tot > 0u) {
        // With duplicates pushed the frontier is not resized; a count past v
        // goes through shared_bins instead, which is bounded by the bucket.
        c->f_size = same_tot;
        c->need_copy =
            (c->shared_bins[c->cur_bin & (GRAPH_SSSP_ROLLING_BINS - 1u)].count ==
             0u)
                ? 1
                : 0;
        atomic_store_explicit(&c->claim, 0u, memory_order_relaxed);
        return;
    }

    // Current bucket finished: merge thread-local future bins into shared bins
    for (uint32_t t = 0u; t < c->parts; t++) {
        for (uint32_t b = 0u; b < GRAPH_SSSP_ROLLING_BINS; b++) {
            sssp_vec *src = &c->tls[t].bins[b];
            if (src->count > 0u) {
                sssp_vec *dst = &c->shared_bins[b];
                for (uint32_t i = 0u; i < src->count; i++) {
                    if (!sssp_vec_push(dst, src->data[i])) {
                        c->oom = 1;
                        c->done = 1;
                        return;
                    }
                }
                src->count = 0u;
            }
        }
        sssp_vec *osrc = &c->tls[t].overflow;
        if (osrc->count > 0u) {
            for (uint32_t i = 0u; i < osrc->count; i++) {
                if (!sssp_vec_push(&c->shared_overflow, osrc->data[i])) {
                    c->oom = 1;
                    c->done = 1;
                    return;
                }
            }
            osrc->count = 0u;
        }
    }

    // Advance cur_bin to next non-empty rolling bin
    for (uint32_t off = 1u; off < GRAPH_SSSP_ROLLING_BINS; off++) {
        uint64_t nb = c->cur_bin + (uint64_t)off;
        uint32_t slot = (uint32_t)(nb & (GRAPH_SSSP_ROLLING_BINS - 1u));
        if (c->shared_bins[slot].count > 0u) {
            c->cur_bin = nb;
            c->f_size = c->shared_bins[slot].count;
            atomic_store_explicit(&c->claim, 0u, memory_order_relaxed);
            return;
        }
    }

    // All rolling bins empty: re-bucket shared_overflow around its min bin!
    if (c->shared_overflow.count == 0u) {
        c->done = 1;
        return;
    }
    uint64_t min_b = UINT64_MAX;
    for (uint32_t i = 0u; i < c->shared_overflow.count; i++) {
        uint32_t u = c->shared_overflow.data[i];
        uint64_t ub = sssp_bin_of(c->dist[u], c->inv_delta);
        if (ub < min_b) {
            min_b = ub;
        }
    }
    c->cur_bin = min_b;
    uint32_t keep = 0u;
    for (uint32_t i = 0u; i < c->shared_overflow.count; i++) {
        uint32_t u = c->shared_overflow.data[i];
        uint64_t ub = sssp_bin_of(c->dist[u], c->inv_delta);
        if (ub < min_b + GRAPH_SSSP_ROLLING_BINS) {
            uint32_t slot = (uint32_t)(ub & (GRAPH_SSSP_ROLLING_BINS - 1u));
            if (!sssp_vec_push(&c->shared_bins[slot], u)) {
                c->oom = 1;
                c->done = 1;
                return;
            }
        } else {
            c->shared_overflow.data[keep++] = u;
        }
    }
    c->shared_overflow.count = keep;
    uint32_t cur_slot = (uint32_t)(c->cur_bin & (GRAPH_SSSP_ROLLING_BINS - 1u));
    c->f_size = c->shared_bins[cur_slot].count;
    if (c->f_size == 0u) {
        c->done = 1;
    }
    atomic_store_explicit(&c->claim, 0u, memory_order_relaxed);
}

static void sssp_combine_reset(void *arg)
{
    sssp_ctx *c = (sssp_ctx *)arg;
    atomic_store_explicit(&c->claim, 0u, memory_order_relaxed);
}

// Serial exact Delta-Stepping fallback (used when parts == 1 or pool busy)
static void sssp_run_serial(sssp_ctx *c)
{
    const bm_cpu_graph *g = c->g;
    const uint32_t v = g->desc.n_vertices;
    const uint32_t *rp = g->row_ptr;
    const uint32_t *ci = g->col_idx;
    const float *wt = g->weights;
    const int hw = g->desc.has_weights;

    float32x4_t vinf = vdupq_n_f32(INFINITY);
    uint32_t i = 0u;
    for (; i + 4u <= v; i += 4u) {
        vst1q_f32(c->dist + i, vinf);
    }
    for (; i < v; i++) {
        c->dist[i] = INFINITY;
    }
    c->dist[c->source] = 0.0f;
    c->iters = 0u;
    if (g->out_deg[c->source] == 0u) {
        return;
    }

    sssp_vec cur = {0};
    sssp_vec nxt = {0};
    if (!sssp_vec_push(&cur, c->source)) {
        c->oom = 1;
        return;
    }
    uint64_t cur_bin = 0ull;
    while (cur.count > 0u) {
        c->iters++;
        nxt.count = 0u;
        for (uint32_t idx = 0u; idx < cur.count; idx++) {
            uint32_t u = cur.data[idx];
            float du = c->dist[u];
            if (sssp_bin_of(du, c->inv_delta) > cur_bin) {
                continue;
            }
            uint32_t ks = rp[u], ke = rp[u + 1u];
            for (uint32_t p = ks; p < ke; p++) {
                uint32_t w = ci[p];
                float ew = hw ? wt[p] : 1.0f;
                float nd = du + ew;
                if (nd < c->dist[w]) {
                    c->dist[w] = nd;
                    uint64_t wb = sssp_bin_of(nd, c->inv_delta);
                    int ok;
                    if (wb <= cur_bin) {
                        ok = sssp_vec_push(&nxt, w);
                    } else if (wb < cur_bin + GRAPH_SSSP_ROLLING_BINS) {
                        ok = sssp_vec_push(
                            &c->shared_bins[wb & (GRAPH_SSSP_ROLLING_BINS - 1u)],
                            w);
                    } else {
                        ok = sssp_vec_push(&c->shared_overflow, w);
                    }
                    if (!ok) {
                        c->oom = 1;
                        free(cur.data);
                        free(nxt.data);
                        return;
                    }
                }
            }
        }
        if (c->max_iters > 0u && c->iters >= c->max_iters) {
            break;
        }
        if (nxt.count > 0u) {
            sssp_vec tmp = cur;
            cur = nxt;
            nxt = tmp;
            continue;
        }
        cur.count = 0u;
        int found = 0;
        for (uint32_t off = 1u; off < GRAPH_SSSP_ROLLING_BINS; off++) {
            uint64_t nb = cur_bin + (uint64_t)off;
            uint32_t slot = (uint32_t)(nb & (GRAPH_SSSP_ROLLING_BINS - 1u));
            if (c->shared_bins[slot].count > 0u) {
                cur_bin = nb;
                sssp_vec tmp = cur;
                cur = c->shared_bins[slot];
                c->shared_bins[slot] = tmp;
                c->shared_bins[slot].count = 0u;
                found = 1;
                break;
            }
        }
        if (!found && c->shared_overflow.count > 0u) {
            uint64_t min_b = UINT64_MAX;
            for (uint32_t k = 0u; k < c->shared_overflow.count; k++) {
                uint64_t ub =
                    sssp_bin_of(c->dist[c->shared_overflow.data[k]],
                                c->inv_delta);
                if (ub < min_b) {
                    min_b = ub;
                }
            }
            cur_bin = min_b;
            uint32_t keep = 0u;
            for (uint32_t k = 0u; k < c->shared_overflow.count; k++) {
                uint32_t u = c->shared_overflow.data[k];
                uint64_t ub = sssp_bin_of(c->dist[u], c->inv_delta);
                if (ub == min_b) {
                    if (!sssp_vec_push(&cur, u)) {
                        c->oom = 1;
                        free(cur.data);
                        free(nxt.data);
                        return;
                    }
                } else if (ub < min_b + GRAPH_SSSP_ROLLING_BINS) {
                    if (!sssp_vec_push(
                            &c->shared_bins[ub & (GRAPH_SSSP_ROLLING_BINS - 1u)],
                            u)) {
                        c->oom = 1;
                        free(cur.data);
                        free(nxt.data);
                        return;
                    }
                } else {
                    c->shared_overflow.data[keep++] = u;
                }
            }
            c->shared_overflow.count = keep;
        }
    }
    free(cur.data);
    free(nxt.data);
}

static void sssp_worker(void *arg, uint32_t tid)
{
    sssp_ctx *c = (sssp_ctx *)arg;
    if (c->at_once != c->parts) {
        if (tid == 0u) {
            sssp_run_serial(c);
        }
        return;
    }

    const bm_cpu_graph *g = c->g;
    const uint32_t v = g->desc.n_vertices;
    const uint32_t P = c->parts;
    const uint32_t *rp = g->row_ptr;
    const uint32_t *ci = g->col_idx;
    const float *wt = g->weights;
    const int hw = g->desc.has_weights;
    _Atomic uint32_t *adist = (_Atomic uint32_t *)c->dist;

    const uint32_t vs = (uint32_t)(((uint64_t)tid * v) / P);
    const uint32_t ve = (uint32_t)(((uint64_t)(tid + 1u) * v) / P);
    float32x4_t vinf = vdupq_n_f32(INFINITY);
    uint32_t i = vs;
    for (; i + 4u <= ve; i += 4u) {
        vst1q_f32(c->dist + i, vinf);
    }
    for (; i < ve; i++) {
        c->dist[i] = INFINITY;
    }

    graph_barrier_sync(&c->bar, sssp_combine_init, c);

    sssp_tls *tl = &c->tls[tid];
    while (!c->done) {
        const uint64_t cb = c->cur_bin;
        const uint32_t fsz = c->f_size;
        const uint32_t *fsrc;
        uint32_t cur_slot = (uint32_t)(cb & (GRAPH_SSSP_ROLLING_BINS - 1u));
        int from_shared_bin = (c->shared_bins[cur_slot].count > 0u);
        fsrc = from_shared_bin ? c->shared_bins[cur_slot].data : c->frontier;

        const uint32_t chunk = (fsz >= 512u) ? 64u : 8u;
        for (;;) {
            uint32_t s = atomic_fetch_add_explicit(&c->claim, chunk,
                                                   memory_order_relaxed);
            if (s >= fsz) {
                break;
            }
            uint32_t e = s + chunk;
            if (e > fsz) {
                e = fsz;
            }
            for (uint32_t idx = s; idx < e; idx++) {
                uint32_t u = fsrc[idx];
                float du = u32_to_f32(
                    atomic_load_explicit(&adist[u], memory_order_relaxed));
                if (sssp_bin_of(du, c->inv_delta) > cb) {
                    continue;
                }
                uint32_t ks = rp[u], ke = rp[u + 1u];
                for (uint32_t p = ks; p < ke; p++) {
                    uint32_t w = ci[p];
                    float ew = hw ? wt[p] : 1.0f;
                    float nd = du + ew;
                    if (atomic_relax_f32(&adist[w], nd)) {
                        uint64_t wb = sssp_bin_of(nd, c->inv_delta);
                        int ok;
                        if (wb <= cb) {
                            ok = sssp_vec_push(&tl->same_bin, w);
                        } else if (wb < cb + GRAPH_SSSP_ROLLING_BINS) {
                            ok = sssp_vec_push(
                                &tl->bins[wb & (GRAPH_SSSP_ROLLING_BINS - 1u)],
                                w);
                        } else {
                            ok = sssp_vec_push(&tl->overflow, w);
                        }
                        if (!ok) {
                            tl->oom = 1;
                        }
                    }
                }
            }
        }

        // Synchronize before clearing the consumed shared bin and deciding next
        graph_barrier_sync(&c->bar, sssp_combine_reset, c);
        if (tid == 0u && from_shared_bin) {
            c->shared_bins[cur_slot].count = 0u;
        }
        graph_barrier_sync(&c->bar, sssp_combine_step, c);
        if (c->done) {
            break;
        }

        // If same_bin was non-empty, copy thread-local same_bin into frontier.
        // need_copy is read from the combine, not recomputed here: the fan-in
        // below appends to shared_bins[cur_bin & 63], so a worker that tested
        // that count itself could see tid 0's appends, skip this block and skip
        // the barrier, leaving the threads on two different rounds.
        if (c->need_copy != 0) {
            // Copying into shared_bins[cur_slot] via tid 0? Better: if
            // f_size <= v, parallel copy into c->frontier; else tid 0 grows
            // shared_bins[cur_slot].
            if (c->f_size <= v) {
                if (tl->same_bin.count > 0u) {
                    memcpy(c->frontier + tl->offset, tl->same_bin.data,
                           (size_t)tl->same_bin.count * sizeof(uint32_t));
                    tl->same_bin.count = 0u;
                }
            } else {
                if (tid == 0u) {
                    uint32_t sl = (uint32_t)(c->cur_bin &
                                             (GRAPH_SSSP_ROLLING_BINS - 1u));
                    for (uint32_t t = 0u; t < P; t++) {
                        for (uint32_t k = 0u; k < c->tls[t].same_bin.count;
                             k++) {
                            if (!sssp_vec_push(&c->shared_bins[sl],
                                               c->tls[t].same_bin.data[k])) {
                                c->oom = 1;
                                c->done = 1;
                                break;
                            }
                        }
                        c->tls[t].same_bin.count = 0u;
                    }
                }
            }
            graph_barrier_sync(&c->bar, sssp_combine_reset, c);
        }
    }
}

// 1 when the frontier stays tiny for the first levels, which is what a chain, a
// ring, a road network, a mesh or a caterpillar does: the run then has thousands
// of bins of a handful of edges each and one thread beats the barrier cost of a
// pool. Walks the unit-weight frontier from the source, so weighted graphs get
// the same answer for the same topology.
static int sssp_frontier_stays_narrow(const bm_cpu_graph *g, uint32_t source)
{
    enum { PROBE_SLOTS = 16384 };
    const uint32_t *rp = g->row_ptr;
    const uint32_t *ci = g->col_idx;
    uint32_t *seen = (uint32_t *)calloc(PROBE_SLOTS, sizeof(uint32_t));
    uint32_t cur[GRAPH_SSSP_NARROW_WIDTH];
    uint32_t nxt[GRAPH_SSSP_NARROW_WIDTH];
    if (seen == NULL) {
        return 0;
    }
    const uint32_t mask = PROBE_SLOTS - 1u;
    // Walk a bounded fraction of V before answering: V/64 vertices, capped so
    // the probe stays cheap on a large graph and floored so it still reaches
    // past a short tail in front of a wide body.
    uint32_t budget = g->desc.n_vertices / 64u;
    if (budget > GRAPH_SSSP_NARROW_VISITED) {
        budget = GRAPH_SSSP_NARROW_VISITED;
    }
    if (budget < 64u) {
        budget = 64u;
    }
    uint32_t slot = (source * 2654435761u) & mask;
    while (seen[slot] != 0u) {
        slot = (slot + 1u) & mask;
    }
    seen[slot] = source + 1u;
    cur[0] = source;
    uint32_t cur_n = 1u;
    uint32_t seen_n = 1u;
    uint64_t arcs = 0ull;
    int narrow = 1;
    for (uint32_t lvl = 0u; lvl < GRAPH_SSSP_NARROW_LEVELS && cur_n > 0u; lvl++) {
        uint32_t nxt_n = 0u;
        for (uint32_t i = 0u; i < cur_n; i++) {
            const uint32_t u = cur[i];
            arcs += (uint64_t)(rp[u + 1u] - rp[u]);
            for (uint32_t p = rp[u]; p < rp[u + 1u]; p++) {
                const uint32_t w = ci[p];
                uint32_t ws = (w * 2654435761u) & mask;
                while (seen[ws] != 0u && seen[ws] != w + 1u) {
                    ws = (ws + 1u) & mask;
                }
                if (seen[ws] == w + 1u) {
                    continue;
                }
                seen[ws] = w + 1u;
                seen_n++;
                if (nxt_n == GRAPH_SSSP_NARROW_WIDTH) {
                    narrow = 0;
                    goto done;
                }
                nxt[nxt_n++] = w;
            }
        }
        if (seen_n >= budget || arcs >= GRAPH_SSSP_NARROW_ARCS) {
            break;
        }
        memcpy(cur, nxt, (size_t)nxt_n * sizeof(uint32_t));
        cur_n = nxt_n;
    }
done:
    free(seen);
    return narrow;
}

bm_status bm_cpu_graph_sssp(bm_cpu_graph *g, uint32_t source, float *dist,
                            const bm_graph_sssp_params *params,
                            bm_graph_sssp_info *info)
{
    if (g == NULL || dist == NULL || source >= g->desc.n_vertices) {
        return BM_ERR_ARG;
    }
    if (params != NULL) {
        bm_status st = bm_graph_sssp_params_check(params);
        if (st != BM_OK) {
            return st;
        }
    }

    const uint32_t v = g->desc.n_vertices;
    const uint32_t e = g->desc.n_edges;
    float delta;
    if (params != NULL && params->delta > 0.0f) {
        delta = params->delta;
    } else {
        double avg_deg = (double)e / (double)v;
        delta = g->avg_weight * (avg_deg > 4.0 ? 0.35f : 1.0f);
        if (delta < 1e-6f) {
            delta = 1e-6f;
        }
    }

    uint32_t parts = g->threads;
    if (v < GRAPH_MIN_PARALLEL_V || e < GRAPH_MIN_PARALLEL_E) {
        parts = 1u;
    } else if (parts > 1u && sssp_frontier_stays_narrow(g, source)) {
        parts = 1u;
    }

    // One thread pays a bucket in scans, so a fine delta is what keeps the
    // work down - but only where a bucket holds one wavefront. A path-like
    // graph (fewer than three edges per vertex) walks one bucket per hop
    // either way, and a hub (an out-degree past 64) empties a whole adjacency
    // block into one bucket; on both the fine delta only multiplies buckets by
    // the weight span, which the overflow scan then pays for quadratically. A
    // pool pays a barrier round trip per bucket, where the same cut multiplies
    // the rounds, so its delta is left alone too.
    if (parts <= 1u && g->max_out_deg <= 64u &&
        (uint64_t)e >= 3ull * (uint64_t)v &&
        (params == NULL || params->delta <= 0.0f) && g->typ_weight > 0.0f &&
        g->typ_weight < delta) {
        delta = g->typ_weight;
        if (delta < 1e-6f) {
            delta = 1e-6f;
        }
    }

    sssp_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.g = g;
    ctx.source = source;
    ctx.dist = dist;
    ctx.delta = delta;
    ctx.inv_delta = 1.0 / (double)delta;
    ctx.max_iters = (params != NULL) ? params->max_iters : 0u;
    ctx.parts = parts;

    int slot = -1;
    ctx.frontier =
        (uint32_t *)cpu_scratch_acquire((size_t)v * sizeof(uint32_t), &slot);
    if (ctx.frontier == NULL) {
        return BM_ERR_MEMORY;
    }

    if (parts <= 1u) {
        ctx.at_once = 1u;
        sssp_run_serial(&ctx);
    } else {
        graph_barrier_init(&ctx.bar, parts);
        bm_sme_pool_run_report(sssp_worker, &ctx, parts, &ctx.at_once);
    }

    for (uint32_t b = 0u; b < GRAPH_SSSP_ROLLING_BINS; b++) {
        free(ctx.shared_bins[b].data);
    }
    free(ctx.shared_overflow.data);
    for (uint32_t t = 0u; t < parts; t++) {
        for (uint32_t b = 0u; b < GRAPH_SSSP_ROLLING_BINS; b++) {
            free(ctx.tls[t].bins[b].data);
        }
        free(ctx.tls[t].overflow.data);
        free(ctx.tls[t].same_bin.data);
    }
    cpu_scratch_release(slot, ctx.frontier);

    if (ctx.oom) {
        return BM_ERR_MEMORY;
    }
    if (info != NULL) {
        uint32_t reached = 0u;
        for (uint32_t u = 0u; u < v; u++) {
            if (isfinite(dist[u])) {
                reached++;
            }
        }
        info->iters = ctx.iters;
        info->reached = reached;
        info->gpu_ns = 0.0;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Algorithm 3: Single-Epoch Spin-Barrier Fused Pull PageRank (F32 & F64)
// ---------------------------------------------------------------------------

typedef struct pr_partial {
    _Alignas(128) double l1;
    double dang;
} pr_partial;

typedef struct pr_epoch_ctx {
    const bm_cpu_graph *g;
    bm_graph_dtype dtype;
    double damping;
    double tol;
    uint32_t max_iters;
    int fixed_iters;
    uint32_t parts;
    uint32_t at_once;

    void *r[2];
    void *c[2];
    int cur;

    double base_val;
    double l1_diff;
    uint32_t iters;
    int converged;

    graph_barrier bar;
    _Alignas(128) _Atomic uint32_t claim;
    pr_partial partials[BM_GRAPH_MAX_THREADS];
} pr_epoch_ctx;

static void pr_combine_init(void *arg)
{
    pr_epoch_ctx *p = (pr_epoch_ctx *)arg;
    const double inv_v = 1.0 / (double)p->g->desc.n_vertices;
    const double dang0 = (double)p->g->n_dangling * inv_v;
    p->base_val = (1.0 - p->damping) * inv_v + p->damping * dang0 * inv_v;
    p->cur = 0;
    p->iters = 0u;
    p->l1_diff = 0.0;
    p->converged = 0;
    atomic_store_explicit(&p->claim, 0u, memory_order_relaxed);
}

static void pr_combine_iter(void *arg)
{
    pr_epoch_ctx *p = (pr_epoch_ctx *)arg;
    double l1 = 0.0, dang = 0.0;
    for (uint32_t t = 0u; t < p->parts; t++) {
        l1 += p->partials[t].l1;
        dang += p->partials[t].dang;
    }
    p->iters++;
    p->l1_diff = l1;
    p->cur ^= 1;
    const double inv_v = 1.0 / (double)p->g->desc.n_vertices;
    p->base_val = (1.0 - p->damping) * inv_v + p->damping * dang * inv_v;
    if (!p->fixed_iters && l1 <= p->tol) {
        p->converged = 1;
    }
    atomic_store_explicit(&p->claim, 0u, memory_order_relaxed);
}

static inline float pr_row_sum_f32(const uint32_t *ci, const float *contrib,
                                   uint32_t ks, uint32_t ke)
{
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    uint32_t p = ks;
    for (; p + 4u <= ke; p += 4u) {
        s0 += contrib[ci[p]];
        s1 += contrib[ci[p + 1u]];
        s2 += contrib[ci[p + 2u]];
        s3 += contrib[ci[p + 3u]];
    }
    float sum = (s0 + s1) + (s2 + s3);
    for (; p < ke; p++) {
        sum += contrib[ci[p]];
    }
    return sum;
}

static inline double pr_row_sum_f64(const uint32_t *ci, const double *contrib,
                                    uint32_t ks, uint32_t ke)
{
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    uint32_t p = ks;
    for (; p + 4u <= ke; p += 4u) {
        s0 += contrib[ci[p]];
        s1 += contrib[ci[p + 1u]];
        s2 += contrib[ci[p + 2u]];
        s3 += contrib[ci[p + 3u]];
    }
    double sum = (s0 + s1) + (s2 + s3);
    for (; p < ke; p++) {
        sum += contrib[ci[p]];
    }
    return sum;
}

static void pr_run_serial(pr_epoch_ctx *p)
{
    const bm_cpu_graph *g = p->g;
    const uint32_t v = g->desc.n_vertices;
    const uint32_t *irp = g->in_row_ptr;
    const uint32_t *ici = g->in_col_idx;
    const double d = p->damping;
    const double inv_v = 1.0 / (double)v;

    if (p->dtype == BM_GRAPH_F32) {
        float *r0 = (float *)p->r[0];
        float *c0 = (float *)p->c[0];
        const float init_f = (float)inv_v;
        const float *inv_od = g->inv_out_deg_f32;
        for (uint32_t u = 0u; u < v; u++) {
            r0[u] = init_f;
            c0[u] = init_f * inv_od[u];
        }
        pr_combine_init(p);
        const float df = (float)d;
        for (uint32_t it = 0u; it < p->max_iters; it++) {
            const float *rc = (const float *)p->r[p->cur];
            const float *cc = (const float *)p->c[p->cur];
            float *rn = (float *)p->r[p->cur ^ 1];
            float *cn = (float *)p->c[p->cur ^ 1];
            const float bv = (float)p->base_val;
            double l1 = 0.0, dang = 0.0;
            for (uint32_t u = 0u; u < v; u++) {
                float acc = pr_row_sum_f32(ici, cc, irp[u], irp[u + 1u]);
                float rv = fmaf(df, acc, bv);
                rn[u] = rv;
                float iod = inv_od[u];
                cn[u] = rv * iod;
                l1 += fabs((double)rv - (double)rc[u]);
                if (iod == 0.0f) {
                    dang += (double)rv;
                }
            }
            p->iters++;
            p->l1_diff = l1;
            p->cur ^= 1;
            p->base_val = (1.0 - d) * inv_v + d * dang * inv_v;
            if (!p->fixed_iters && l1 <= p->tol) {
                p->converged = 1;
                break;
            }
        }
    } else {
        double *r0 = (double *)p->r[0];
        double *c0 = (double *)p->c[0];
        const double *inv_od = g->inv_out_deg_f64;
        for (uint32_t u = 0u; u < v; u++) {
            r0[u] = inv_v;
            c0[u] = inv_v * inv_od[u];
        }
        pr_combine_init(p);
        for (uint32_t it = 0u; it < p->max_iters; it++) {
            const double *rc = (const double *)p->r[p->cur];
            const double *cc = (const double *)p->c[p->cur];
            double *rn = (double *)p->r[p->cur ^ 1];
            double *cn = (double *)p->c[p->cur ^ 1];
            const double bv = p->base_val;
            double l1 = 0.0, dang = 0.0;
            for (uint32_t u = 0u; u < v; u++) {
                double acc = pr_row_sum_f64(ici, cc, irp[u], irp[u + 1u]);
                double rv = fma(d, acc, bv);
                rn[u] = rv;
                double iod = inv_od[u];
                cn[u] = rv * iod;
                l1 += fabs(rv - rc[u]);
                if (iod == 0.0) {
                    dang += rv;
                }
            }
            p->iters++;
            p->l1_diff = l1;
            p->cur ^= 1;
            p->base_val = (1.0 - d) * inv_v + d * dang * inv_v;
            if (!p->fixed_iters && l1 <= p->tol) {
                p->converged = 1;
                break;
            }
        }
    }
}

static void pr_epoch_worker(void *arg, uint32_t tid)
{
    pr_epoch_ctx *p = (pr_epoch_ctx *)arg;
    if (p->at_once != p->parts) {
        if (tid == 0u) {
            pr_run_serial(p);
        }
        return;
    }

    const bm_cpu_graph *g = p->g;
    const uint32_t v = g->desc.n_vertices;
    const uint32_t P = p->parts;
    const uint32_t *irp = g->in_row_ptr;
    const uint32_t *ici = g->in_col_idx;
    const double inv_v = 1.0 / (double)v;
    const uint32_t vs = (uint32_t)(((uint64_t)tid * v) / P);
    const uint32_t ve = (uint32_t)(((uint64_t)(tid + 1u) * v) / P);

    if (p->dtype == BM_GRAPH_F32) {
        float *r0 = (float *)p->r[0];
        float *c0 = (float *)p->c[0];
        const float *inv_od = g->inv_out_deg_f32;
        const float init_f = (float)inv_v;
        float32x4_t vinit = vdupq_n_f32(init_f);
        uint32_t u = vs;
        for (; u + 4u <= ve; u += 4u) {
            vst1q_f32(r0 + u, vinit);
            vst1q_f32(c0 + u, vmulq_f32(vinit, vld1q_f32(inv_od + u)));
        }
        for (; u < ve; u++) {
            r0[u] = init_f;
            c0[u] = init_f * inv_od[u];
        }
        graph_barrier_sync(&p->bar, pr_combine_init, p);

        const float df = (float)p->damping;
        const uint32_t chunk = (v >= 8192u) ? 256u : 64u;
        for (uint32_t it = 0u; it < p->max_iters; it++) {
            const float *rc = (const float *)p->r[p->cur];
            const float *cc = (const float *)p->c[p->cur];
            float *rn = (float *)p->r[p->cur ^ 1];
            float *cn = (float *)p->c[p->cur ^ 1];
            const float bv = (float)p->base_val;
            double l1 = 0.0, dang = 0.0;
            for (;;) {
                uint32_t s = atomic_fetch_add_explicit(&p->claim, chunk,
                                                       memory_order_relaxed);
                if (s >= v) {
                    break;
                }
                uint32_t e = s + chunk;
                if (e > v) {
                    e = v;
                }
                for (uint32_t r = s; r < e; r++) {
                    float acc = pr_row_sum_f32(ici, cc, irp[r], irp[r + 1u]);
                    float rv = fmaf(df, acc, bv);
                    rn[r] = rv;
                    float iod = inv_od[r];
                    cn[r] = rv * iod;
                    l1 += fabs((double)rv - (double)rc[r]);
                    if (iod == 0.0f) {
                        dang += (double)rv;
                    }
                }
            }
            p->partials[tid].l1 = l1;
            p->partials[tid].dang = dang;
            graph_barrier_sync(&p->bar, pr_combine_iter, p);
            if (p->converged) {
                break;
            }
        }
    } else {
        double *r0 = (double *)p->r[0];
        double *c0 = (double *)p->c[0];
        const double *inv_od = g->inv_out_deg_f64;
        for (uint32_t u = vs; u < ve; u++) {
            r0[u] = inv_v;
            c0[u] = inv_v * inv_od[u];
        }
        graph_barrier_sync(&p->bar, pr_combine_init, p);

        const double d = p->damping;
        const uint32_t chunk = (v >= 8192u) ? 256u : 64u;
        for (uint32_t it = 0u; it < p->max_iters; it++) {
            const double *rc = (const double *)p->r[p->cur];
            const double *cc = (const double *)p->c[p->cur];
            double *rn = (double *)p->r[p->cur ^ 1];
            double *cn = (double *)p->c[p->cur ^ 1];
            const double bv = p->base_val;
            double l1 = 0.0, dang = 0.0;
            for (;;) {
                uint32_t s = atomic_fetch_add_explicit(&p->claim, chunk,
                                                       memory_order_relaxed);
                if (s >= v) {
                    break;
                }
                uint32_t e = s + chunk;
                if (e > v) {
                    e = v;
                }
                for (uint32_t r = s; r < e; r++) {
                    double acc = pr_row_sum_f64(ici, cc, irp[r], irp[r + 1u]);
                    double rv = fma(d, acc, bv);
                    rn[r] = rv;
                    double iod = inv_od[r];
                    cn[r] = rv * iod;
                    l1 += fabs(rv - rc[r]);
                    if (iod == 0.0) {
                        dang += rv;
                    }
                }
            }
            p->partials[tid].l1 = l1;
            p->partials[tid].dang = dang;
            graph_barrier_sync(&p->bar, pr_combine_iter, p);
            if (p->converged) {
                break;
            }
        }
    }
}

bm_status bm_cpu_graph_pagerank(bm_cpu_graph *g, void *ranks,
                                const bm_graph_pagerank_params *params,
                                bm_graph_pagerank_info *info)
{
    if (g == NULL || ranks == NULL) {
        return BM_ERR_ARG;
    }
    if (params != NULL) {
        bm_status st = bm_graph_pagerank_params_check(params);
        if (st != BM_OK) {
            return st;
        }
    }

    const uint32_t v = g->desc.n_vertices;
    const bm_graph_dtype dtype = (params != NULL) ? params->dtype : BM_GRAPH_F32;
    const double damping = (params != NULL && params->damping > 0.0)
                               ? params->damping
                               : GRAPH_DEFAULT_PR_DAMPING;
    const double tol = (params != NULL && params->tol > 0.0)
                           ? params->tol
                           : GRAPH_DEFAULT_PR_TOL;
    const uint32_t max_iters = (params != NULL && params->max_iters > 0u)
                                   ? params->max_iters
                                   : GRAPH_DEFAULT_PR_ITERS;
    const int fixed_iters =
        (params != NULL && (params->flags & BM_GRAPH_PR_FIXED_ITERS) != 0u) ? 1
                                                                            : 0;

    const size_t eb = (dtype == BM_GRAPH_F64) ? sizeof(double) : sizeof(float);
    const size_t stride = graph_skew_stride((size_t)v * eb);
    int slot = -1;
    uint8_t *sc = (uint8_t *)cpu_scratch_acquire(4u * stride, &slot);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }

    uint32_t parts = g->threads;
    if (v < GRAPH_MIN_PARALLEL_V || g->desc.n_edges < GRAPH_MIN_PARALLEL_E) {
        parts = 1u;
    }

    pr_epoch_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.g = g;
    ctx.dtype = dtype;
    ctx.damping = damping;
    ctx.tol = tol;
    ctx.max_iters = max_iters;
    ctx.fixed_iters = fixed_iters;
    ctx.parts = parts;
    ctx.r[0] = sc;
    ctx.r[1] = sc + stride;
    ctx.c[0] = sc + 2u * stride;
    ctx.c[1] = sc + 3u * stride;

    if (parts <= 1u) {
        ctx.at_once = 1u;
        pr_run_serial(&ctx);
    } else {
        graph_barrier_init(&ctx.bar, parts);
        bm_sme_pool_run_report(pr_epoch_worker, &ctx, parts, &ctx.at_once);
    }

    memcpy(ranks, ctx.r[ctx.cur], (size_t)v * eb);
    cpu_scratch_release(slot, sc);

    if (info != NULL) {
        info->iters = ctx.iters;
        info->l1_diff = ctx.l1_diff;
        info->converged = ctx.converged;
        info->gpu_ns = 0.0;
    }
    return BM_OK;
}

// Hidden slice helper for BM_GRAPH_HETERO PageRank over disjoint [v_start, v_end)
typedef struct pr_slice_ctx {
    const bm_cpu_graph *g;
    const float *r_cur;
    const float *c_cur;
    float *r_next;
    float *c_next;
    uint32_t v_start;
    uint32_t v_end;
    float damping;
    float base_val;
    uint32_t parts;
    _Alignas(128) _Atomic uint32_t claim;
    pr_partial partials[BM_GRAPH_MAX_THREADS];
} pr_slice_ctx;

static void pr_slice_worker(void *arg, uint32_t tid)
{
    pr_slice_ctx *p = (pr_slice_ctx *)arg;
    const uint32_t *irp = p->g->in_row_ptr;
    const uint32_t *ici = p->g->in_col_idx;
    const float *inv_od = p->g->inv_out_deg_f32;
    const float *rc = p->r_cur;
    const float *cc = p->c_cur;
    float *rn = p->r_next;
    float *cn = p->c_next;
    const float df = p->damping;
    const float bv = p->base_val;
    const uint32_t ve = p->v_end;

    double l1 = 0.0, dang = 0.0;
    const uint32_t chunk = 256u;
    for (;;) {
        uint32_t s = p->v_start + atomic_fetch_add_explicit(
                                      &p->claim, chunk, memory_order_relaxed);
        if (s >= ve) {
            break;
        }
        uint32_t e = s + chunk;
        if (e > ve) {
            e = ve;
        }
        for (uint32_t r = s; r < e; r++) {
            float acc = pr_row_sum_f32(ici, cc, irp[r], irp[r + 1u]);
            float rv = fmaf(df, acc, bv);
            rn[r] = rv;
            float iod = inv_od[r];
            cn[r] = rv * iod;
            l1 += fabs((double)rv - (double)rc[r]);
            if (iod == 0.0f) {
                dang += (double)rv;
            }
        }
    }
    p->partials[tid].l1 = l1;
    p->partials[tid].dang = dang;
}

__attribute__((visibility("hidden"))) void bm_cpu_graph_pagerank_step_slice_f32(
    const bm_cpu_graph *g, const float *r_cur, const float *contrib_cur,
    float *r_next, float *contrib_next, uint32_t v_start, uint32_t v_end,
    float damping, float base_val, uint32_t threads, double *l1_out,
    double *dang_out)
{
    if (v_end <= v_start) {
        if (l1_out != NULL) {
            *l1_out = 0.0;
        }
        if (dang_out != NULL) {
            *dang_out = 0.0;
        }
        return;
    }
    uint32_t parts = (threads == 0u) ? g->threads : threads;
    if (parts > BM_GRAPH_MAX_THREADS) {
        parts = BM_GRAPH_MAX_THREADS;
    }
    if (v_end - v_start < 512u) {
        parts = 1u;
    }
    pr_slice_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.g = g;
    ctx.r_cur = r_cur;
    ctx.c_cur = contrib_cur;
    ctx.r_next = r_next;
    ctx.c_next = contrib_next;
    ctx.v_start = v_start;
    ctx.v_end = v_end;
    ctx.damping = damping;
    ctx.base_val = base_val;
    ctx.parts = parts;
    atomic_init(&ctx.claim, 0u);

    if (parts <= 1u) {
        pr_slice_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(pr_slice_worker, &ctx, parts);
    }

    double l1 = 0.0, dang = 0.0;
    for (uint32_t t = 0u; t < parts; t++) {
        l1 += ctx.partials[t].l1;
        dang += ctx.partials[t].dang;
    }
    if (l1_out != NULL) {
        *l1_out = l1;
    }
    if (dang_out != NULL) {
        *dang_out = dang;
    }
}

// Single-epoch lockstep CPU PageRank helper for BM_GRAPH_HETERO:
// Runs up to `steps` iterations over [v_start, v_end) in ONE thread-pool epoch
// with static NNZ-balanced per-core ranges (zero atomic claims, hot L2 reuse)
// and invokes sync_fn inside the combining barrier after each step to exchange
// L1/dangling sums and wake the GPU via MTLSharedEvent.
typedef struct pr_lockstep_ctx {
    const bm_cpu_graph *g;
    float *r[2];
    float *c[2];
    uint32_t v_start;
    uint32_t v_end;
    float damping;
    float base_val;
    uint32_t steps;
    uint32_t cur;
    uint32_t step;
    uint32_t parts;
    uint32_t at_once;
    int stop;
    int (*sync_fn)(void *sync_ctx, uint32_t step, double cpu_l1,
                   double cpu_dang, float *next_base_out);
    void *sync_ctx;
    uint32_t row_bounds[BM_GRAPH_MAX_THREADS + 1u];
    graph_barrier bar;
    pr_partial partials[BM_GRAPH_MAX_THREADS];
} pr_lockstep_ctx;

static void pr_lockstep_combine(void *arg)
{
    pr_lockstep_ctx *p = (pr_lockstep_ctx *)arg;
    double l1 = 0.0, dang = 0.0;
    for (uint32_t t = 0u; t < p->parts; t++) {
        l1 += p->partials[t].l1;
        dang += p->partials[t].dang;
    }
    float next_bv = p->base_val;
    int keep_going = p->sync_fn(p->sync_ctx, p->step, l1, dang, &next_bv);
    p->base_val = next_bv;
    p->cur ^= 1u;
    p->step++;
    if (!keep_going || p->step >= p->steps) {
        p->stop = 1;
    }
}

static void pr_lockstep_run_serial(pr_lockstep_ctx *p)
{
    const uint32_t *irp = p->g->in_row_ptr;
    const uint32_t *ici = p->g->in_col_idx;
    const float *inv_od = p->g->inv_out_deg_f32;
    const float df = p->damping;
    const uint32_t vs = p->v_start;
    const uint32_t ve = p->v_end;

    for (uint32_t s = 0u; s < p->steps; s++) {
        const float *rc = p->r[p->cur];
        const float *cc = p->c[p->cur];
        float *rn = p->r[p->cur ^ 1u];
        float *cn = p->c[p->cur ^ 1u];
        const float bv = p->base_val;
        double l1 = 0.0, dang = 0.0;
        for (uint32_t r = vs; r < ve; r++) {
            float acc = pr_row_sum_f32(ici, cc, irp[r], irp[r + 1u]);
            float rv = fmaf(df, acc, bv);
            rn[r] = rv;
            float iod = inv_od[r];
            cn[r] = rv * iod;
            l1 += fabs((double)rv - (double)rc[r]);
            if (iod == 0.0f) {
                dang += (double)rv;
            }
        }
        float next_bv = bv;
        int keep_going = p->sync_fn(p->sync_ctx, s, l1, dang, &next_bv);
        p->base_val = next_bv;
        p->cur ^= 1u;
        p->step = s + 1u;
        if (!keep_going) {
            break;
        }
    }
}

static void pr_lockstep_worker(void *arg, uint32_t tid)
{
    pr_lockstep_ctx *p = (pr_lockstep_ctx *)arg;
    if (p->at_once != p->parts) {
        if (tid == 0u) {
            pr_lockstep_run_serial(p);
        }
        return;
    }

    const uint32_t *irp = p->g->in_row_ptr;
    const uint32_t *ici = p->g->in_col_idx;
    const float *inv_od = p->g->inv_out_deg_f32;
    const float df = p->damping;
    const uint32_t rs = p->row_bounds[tid];
    const uint32_t re = p->row_bounds[tid + 1u];

    while (!p->stop) {
        const float *rc = p->r[p->cur];
        const float *cc = p->c[p->cur];
        float *rn = p->r[p->cur ^ 1u];
        float *cn = p->c[p->cur ^ 1u];
        const float bv = p->base_val;
        double l1 = 0.0, dang = 0.0;
        for (uint32_t r = rs; r < re; r++) {
            float acc = pr_row_sum_f32(ici, cc, irp[r], irp[r + 1u]);
            float rv = fmaf(df, acc, bv);
            rn[r] = rv;
            float iod = inv_od[r];
            cn[r] = rv * iod;
            l1 += fabs((double)rv - (double)rc[r]);
            if (iod == 0.0f) {
                dang += (double)rv;
            }
        }
        p->partials[tid].l1 = l1;
        p->partials[tid].dang = dang;
        graph_barrier_sync(&p->bar, pr_lockstep_combine, p);
    }
}

__attribute__((visibility("hidden"))) void bm_cpu_graph_pagerank_lockstep_f32(
    const bm_cpu_graph *g, float *r0, float *r1, float *c0, float *c1,
    uint32_t v_start, uint32_t v_end, float damping, float init_base_val,
    uint32_t start_cur, uint32_t steps, uint32_t threads,
    int (*sync_fn)(void *sync_ctx, uint32_t step, double cpu_l1,
                   double cpu_dang, float *next_base_out),
    void *sync_ctx)
{
    if (steps == 0u || sync_fn == NULL) {
        return;
    }
    uint32_t parts = (threads == 0u) ? g->threads : threads;
    if (parts > BM_GRAPH_MAX_THREADS) {
        parts = BM_GRAPH_MAX_THREADS;
    }
    if (v_end <= v_start || (v_end - v_start) < 512u) {
        parts = 1u;
    }

    pr_lockstep_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.g = g;
    ctx.r[0] = r0;
    ctx.r[1] = r1;
    ctx.c[0] = c0;
    ctx.c[1] = c1;
    ctx.v_start = v_start;
    ctx.v_end = v_end;
    ctx.damping = damping;
    ctx.base_val = init_base_val;
    ctx.steps = steps;
    ctx.cur = start_cur & 1u;
    ctx.parts = parts;
    ctx.sync_fn = sync_fn;
    ctx.sync_ctx = sync_ctx;

    if (parts <= 1u) {
        ctx.at_once = 1u;
        pr_lockstep_run_serial(&ctx);
        return;
    }

    // Precompute static NNZ+vertex balanced row bounds across [v_start, v_end)
    const uint32_t *irp = g->in_row_ptr;
    const uint64_t w0 = (uint64_t)irp[v_start] + 4ull * (uint64_t)v_start;
    const uint64_t w1 = (uint64_t)irp[v_end] + 4ull * (uint64_t)v_end;
    const uint64_t tot_w = (w1 > w0) ? (w1 - w0) : 1ull;
    ctx.row_bounds[0] = v_start;
    for (uint32_t t = 1u; t < parts; t++) {
        uint64_t target = w0 + (tot_w * (uint64_t)t) / (uint64_t)parts;
        uint32_t lo = v_start, hi = v_end;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            uint64_t wm = (uint64_t)irp[mid] + 4ull * (uint64_t)mid;
            if (wm < target) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
        ctx.row_bounds[t] = lo;
    }
    ctx.row_bounds[parts] = v_end;

    graph_barrier_init(&ctx.bar, parts);
    bm_sme_pool_run_report(pr_lockstep_worker, &ctx, parts, &ctx.at_once);
}

// ---------------------------------------------------------------------------
// Algorithm 4: 10-Core Lock-Free Afforest / Rem's Union-Find CC
// ---------------------------------------------------------------------------

static inline void cc_link_atomic(_Atomic uint32_t *comp, uint32_t u,
                                  uint32_t v)
{
    uint32_t p1 = atomic_load_explicit(&comp[u], memory_order_relaxed);
    uint32_t p2 = atomic_load_explicit(&comp[v], memory_order_relaxed);
    while (p1 != p2) {
        uint32_t high = p1 > p2 ? p1 : p2;
        uint32_t low = p1 > p2 ? p2 : p1;
        uint32_t p_high =
            atomic_load_explicit(&comp[high], memory_order_relaxed);
        if (p_high == low) {
            break;
        }
        if (p_high == high) {
            if (atomic_compare_exchange_weak_explicit(
                    &comp[high], &p_high, low, memory_order_relaxed,
                    memory_order_relaxed)) {
                break;
            }
        }
        p1 = atomic_load_explicit(&comp[p1], memory_order_relaxed);
        p2 = atomic_load_explicit(&comp[p2], memory_order_relaxed);
    }
}

typedef struct cc_epoch_ctx {
    const bm_cpu_graph *g;
    uint32_t *comp;
    uint32_t parts;
    uint32_t at_once;
    uint32_t giant_comp;
    int skip_giant;
    uint32_t n_components;

    graph_barrier bar;
    _Alignas(128) _Atomic uint32_t claim;
    struct {
        _Alignas(128) uint32_t roots;
    } tls[BM_GRAPH_MAX_THREADS];
} cc_epoch_ctx;

static void cc_combine_sample_giant(void *arg)
{
    cc_epoch_ctx *c = (cc_epoch_ctx *)arg;
    const uint32_t v = c->g->desc.n_vertices;
    atomic_store_explicit(&c->claim, 0u, memory_order_relaxed);
    c->skip_giant = 0;
    c->giant_comp = UINT32_MAX;
    if ((c->g->desc.flags & BM_GRAPH_DIRECTED) != 0u || v < 1024u) {
        return;
    }
    // Sample 1024 vertices to identify dominant component mode
    enum { NSAMP = 1024 };
    uint32_t keys[NSAMP];
    uint32_t step = v / NSAMP;
    if (step == 0u) {
        step = 1u;
    }
    for (uint32_t i = 0u; i < NSAMP; i++) {
        uint32_t u = (i * step) % v;
        uint32_t r = c->comp[u];
        while (c->comp[r] != r) {
            r = c->comp[r];
        }
        keys[i] = r;
    }
    sort_u32(keys, NSAMP);
    uint32_t best_id = keys[0], best_cnt = 1u;
    uint32_t cur_id = keys[0], cur_cnt = 1u;
    for (uint32_t i = 1u; i < NSAMP; i++) {
        if (keys[i] == cur_id) {
            cur_cnt++;
        } else {
            if (cur_cnt > best_cnt) {
                best_cnt = cur_cnt;
                best_id = cur_id;
            }
            cur_id = keys[i];
            cur_cnt = 1u;
        }
    }
    if (cur_cnt > best_cnt) {
        best_cnt = cur_cnt;
        best_id = cur_id;
    }
    if (best_cnt >= 256u) {
        c->giant_comp = best_id;
        c->skip_giant = 1;
    }
}

static void cc_combine_reset(void *arg)
{
    cc_epoch_ctx *c = (cc_epoch_ctx *)arg;
    atomic_store_explicit(&c->claim, 0u, memory_order_relaxed);
}

static void cc_combine_count(void *arg)
{
    cc_epoch_ctx *c = (cc_epoch_ctx *)arg;
    uint32_t tot = 0u;
    for (uint32_t t = 0u; t < c->parts; t++) {
        tot += c->tls[t].roots;
    }
    c->n_components = tot;
}

static void cc_run_serial(cc_epoch_ctx *c)
{
    const bm_cpu_graph *g = c->g;
    const uint32_t v = g->desc.n_vertices;
    const uint32_t *rp = g->row_ptr;
    const uint32_t *ci = g->col_idx;
    uint32_t *comp = c->comp;

    for (uint32_t u = 0u; u < v; u++) {
        comp[u] = u;
    }
    for (uint32_t u = 0u; u < v; u++) {
        uint32_t ks = rp[u], ke = rp[u + 1u];
        for (uint32_t p = ks; p < ke; p++) {
            uint32_t w = ci[p];
            if (w == u) {
                continue;
            }
            uint32_t r1 = u;
            while (comp[r1] != r1) {
                r1 = comp[r1] = comp[comp[r1]];
            }
            uint32_t r2 = w;
            while (comp[r2] != r2) {
                r2 = comp[r2] = comp[comp[r2]];
            }
            if (r1 != r2) {
                if (r1 < r2) {
                    comp[r2] = r1;
                } else {
                    comp[r1] = r2;
                }
            }
        }
    }
    uint32_t roots = 0u;
    for (uint32_t u = 0u; u < v; u++) {
        uint32_t r = comp[u];
        while (comp[r] != r) {
            r = comp[r];
        }
        comp[u] = r;
        if (r == u) {
            roots++;
        }
    }
    c->n_components = roots;
}

static void cc_epoch_worker(void *arg, uint32_t tid)
{
    cc_epoch_ctx *c = (cc_epoch_ctx *)arg;
    if (c->at_once != c->parts) {
        if (tid == 0u) {
            cc_run_serial(c);
        }
        return;
    }

    const bm_cpu_graph *g = c->g;
    const uint32_t v = g->desc.n_vertices;
    const uint32_t P = c->parts;
    const uint32_t *rp = g->row_ptr;
    const uint32_t *ci = g->col_idx;
    _Atomic uint32_t *acomp = (_Atomic uint32_t *)c->comp;

    const uint32_t vs = (uint32_t)(((uint64_t)tid * v) / P);
    const uint32_t ve = (uint32_t)(((uint64_t)(tid + 1u) * v) / P);

    // Init comp[u] = u with NEON
    uint32_t u = vs;
    const uint32_t seq[4] = {0u, 1u, 2u, 3u};
    uint32x4_t vseq = vld1q_u32(seq);
    for (; u + 4u <= ve; u += 4u) {
        vst1q_u32(c->comp + u, vaddq_u32(vdupq_n_u32(u), vseq));
    }
    for (; u < ve; u++) {
        c->comp[u] = u;
    }
    graph_barrier_sync(&c->bar, cc_combine_reset, c);

    // Afforest neighbor sampling passes (k = 0, 1)
    for (uint32_t k = 0u; k < 2u; k++) {
        for (uint32_t x = vs; x < ve; x++) {
            uint32_t ks = rp[x], ke = rp[x + 1u];
            if (ks + k < ke) {
                uint32_t w = ci[ks + k];
                if (w != x) {
                    cc_link_atomic(acomp, x, w);
                }
            }
        }
        graph_barrier_sync(&c->bar, cc_combine_reset, c);
        // Intermediate compression so sample sees roots
        for (uint32_t x = vs; x < ve; x++) {
            uint32_t r = atomic_load_explicit(&acomp[x], memory_order_relaxed);
            uint32_t nr = atomic_load_explicit(&acomp[r], memory_order_relaxed);
            while (nr != r) {
                r = nr;
                nr = atomic_load_explicit(&acomp[r], memory_order_relaxed);
            }
            if (r != x) {
                atomic_store_explicit(&acomp[x], r, memory_order_relaxed);
            }
        }
        graph_barrier_sync(&c->bar, k == 1u ? cc_combine_sample_giant
                                            : cc_combine_reset,
                           c);
    }

    // Full edge linking (skipping giant component vertices on undirected graphs)
    const int skip_g = c->skip_giant;
    const uint32_t giant = c->giant_comp;
    const uint32_t chunk = 512u;
    for (;;) {
        uint32_t s =
            atomic_fetch_add_explicit(&c->claim, chunk, memory_order_relaxed);
        if (s >= v) {
            break;
        }
        uint32_t e = s + chunk;
        if (e > v) {
            e = v;
        }
        for (uint32_t x = s; x < e; x++) {
            if (skip_g &&
                atomic_load_explicit(&acomp[x], memory_order_relaxed) ==
                    giant) {
                continue;
            }
            uint32_t ks = rp[x], ke = rp[x + 1u];
            uint32_t start = (ks + 2u < ke) ? (ks + 2u) : ke;
            for (uint32_t p = start; p < ke; p++) {
                uint32_t w = ci[p];
                if (w != x) {
                    cc_link_atomic(acomp, x, w);
                }
            }
        }
    }
    graph_barrier_sync(&c->bar, cc_combine_reset, c);

    // Final canonical compression & root counting (no concurrent linking)
    uint32_t roots = 0u;
    for (uint32_t x = vs; x < ve; x++) {
        uint32_t r = atomic_load_explicit(&acomp[x], memory_order_relaxed);
        uint32_t nr = atomic_load_explicit(&acomp[r], memory_order_relaxed);
        while (nr != r) {
            r = nr;
            nr = atomic_load_explicit(&acomp[r], memory_order_relaxed);
        }
        atomic_store_explicit(&acomp[x], r, memory_order_relaxed);
        if (r == x) {
            roots++;
        }
    }
    c->tls[tid].roots = roots;
    graph_barrier_sync(&c->bar, cc_combine_count, c);
}

bm_status bm_cpu_graph_cc(bm_cpu_graph *g, uint32_t *comp,
                          bm_graph_cc_info *info)
{
    if (g == NULL || comp == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t v = g->desc.n_vertices;
    uint32_t parts = g->threads;
    if (v < GRAPH_MIN_PARALLEL_V || g->desc.n_edges < GRAPH_MIN_PARALLEL_E) {
        parts = 1u;
    }

    cc_epoch_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.g = g;
    ctx.comp = comp;
    ctx.parts = parts;

    if (parts <= 1u) {
        ctx.at_once = 1u;
        cc_run_serial(&ctx);
    } else {
        graph_barrier_init(&ctx.bar, parts);
        bm_sme_pool_run_report(cc_epoch_worker, &ctx, parts, &ctx.at_once);
    }

    if (info != NULL) {
        info->n_components = ctx.n_components;
        info->iters = 3u;
        info->gpu_ns = 0.0;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Algorithm 5: 10-Core NEON Degree-Ordered DAG Triangle Counting
// ---------------------------------------------------------------------------

static inline uint64_t intersect_sorted_neon_u32(const uint32_t *a, uint32_t na,
                                                 const uint32_t *b, uint32_t nb)
{
    if (na == 0u || nb == 0u) {
        return 0ull;
    }
    if (a[na - 1u] < b[0] || b[nb - 1u] < a[0]) {
        return 0ull;
    }
    if (na > nb) {
        const uint32_t *tp = a;
        a = b;
        b = tp;
        uint32_t tn = na;
        na = nb;
        nb = tn;
    }
    uint64_t cnt = 0ull;
    if (nb >= (na << 3)) {
        uint32_t lo = 0u;
        for (uint32_t i = 0u; i < na; i++) {
            uint32_t key = a[i];
            uint32_t step = 1u;
            uint32_t hi = lo;
            while (hi < nb && b[hi] < key) {
                lo = hi + 1u;
                hi = (step < nb - hi) ? (hi + step) : nb;
                step <<= 1;
            }
            if (hi > nb) {
                hi = nb;
            }
            while (lo < hi) {
                uint32_t mid = lo + ((hi - lo) >> 1);
                if (b[mid] < key) {
                    lo = mid + 1u;
                } else {
                    hi = mid;
                }
            }
            if (lo < nb && b[lo] == key) {
                cnt++;
                lo++;
            }
            if (lo >= nb) {
                break;
            }
        }
        return cnt;
    }

    uint32_t ia = 0u, ib = 0u;
    if (na >= 4u && nb >= 4u) {
        uint32x4_t va = vld1q_u32(a);
        uint32x4_t vb = vld1q_u32(b);
        for (;;) {
            uint32_t a_max = a[ia + 3u];
            uint32_t b_max = b[ib + 3u];
            uint32x4_t vb1 = vextq_u32(vb, vb, 1);
            uint32x4_t vb2 = vextq_u32(vb, vb, 2);
            uint32x4_t vb3 = vextq_u32(vb, vb, 3);
            uint32x4_t m0 = vceqq_u32(va, vb);
            uint32x4_t m1 = vceqq_u32(va, vb1);
            uint32x4_t m2 = vceqq_u32(va, vb2);
            uint32x4_t m3 = vceqq_u32(va, vb3);
            uint32x4_t any = vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3));
            cnt += (uint64_t)vaddvq_u32(vshrq_n_u32(any, 31));
            int adv_a = (a_max <= b_max);
            int adv_b = (b_max <= a_max);
            if (adv_a) {
                ia += 4u;
            }
            if (adv_b) {
                ib += 4u;
            }
            if (ia + 4u > na || ib + 4u > nb) {
                break;
            }
            if (adv_a) {
                va = vld1q_u32(a + ia);
            }
            if (adv_b) {
                vb = vld1q_u32(b + ib);
            }
        }
    }
    while (ia < na && ib < nb) {
        uint32_t x = a[ia], y = b[ib];
        if (x == y) {
            cnt++;
            ia++;
            ib++;
        } else if (x < y) {
            ia++;
        } else {
            ib++;
        }
    }
    return cnt;
}

typedef struct tc_slice_ctx {
    const uint32_t *dag_rp;
    const uint32_t *dag_ci;
    const uint32_t *dag_src;
    uint32_t e_start;
    uint32_t e_end;
    uint32_t parts;
    _Alignas(128) _Atomic uint32_t claim;
    struct {
        _Alignas(128) uint64_t tris;
    } tls[BM_GRAPH_MAX_THREADS];
} tc_slice_ctx;

static void tc_slice_worker(void *arg, uint32_t tid)
{
    tc_slice_ctx *c = (tc_slice_ctx *)arg;
    const uint32_t *rp = c->dag_rp;
    const uint32_t *ci = c->dag_ci;
    const uint32_t *src = c->dag_src;
    const uint32_t ee = c->e_end;
    uint64_t local = 0ull;
    const uint32_t chunk = 256u;

    for (;;) {
        uint32_t s = c->e_start + atomic_fetch_add_explicit(
                                      &c->claim, chunk, memory_order_relaxed);
        if (s >= ee) {
            break;
        }
        uint32_t e = s + chunk;
        if (e > ee) {
            e = ee;
        }
        for (uint32_t p = s; p < e; p++) {
            uint32_t a = src[p];
            uint32_t ae = rp[a + 1u];
            uint32_t la = ae - (p + 1u);
            if (la == 0u) {
                continue;
            }
            uint32_t b = ci[p];
            uint32_t bs = rp[b];
            uint32_t lb = rp[b + 1u] - bs;
            if (lb == 0u) {
                continue;
            }
            local += intersect_sorted_neon_u32(ci + p + 1u, la, ci + bs, lb);
        }
    }
    c->tls[tid].tris = local;
}

__attribute__((visibility("hidden"))) void bm_cpu_graph_triangles_slice(
    const bm_cpu_graph *g, uint32_t e_start, uint32_t e_end, uint32_t threads,
    uint64_t *count_out)
{
    if (e_end <= e_start) {
        *count_out = 0ull;
        return;
    }
    uint32_t parts = (threads == 0u) ? g->threads : threads;
    if (parts > BM_GRAPH_MAX_THREADS) {
        parts = BM_GRAPH_MAX_THREADS;
    }
    if (e_end - e_start < 1024u) {
        parts = 1u;
    }

    tc_slice_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.dag_rp = g->dag_rp;
    ctx.dag_ci = g->dag_ci;
    ctx.dag_src = g->dag_src;
    ctx.e_start = e_start;
    ctx.e_end = e_end;
    ctx.parts = parts;
    atomic_init(&ctx.claim, 0u);

    if (parts <= 1u) {
        tc_slice_worker(&ctx, 0u);
    } else {
        bm_sme_pool_run(tc_slice_worker, &ctx, parts);
    }

    uint64_t tot = 0ull;
    for (uint32_t t = 0u; t < parts; t++) {
        tot += ctx.tls[t].tris;
    }
    *count_out = tot;
}

bm_status bm_cpu_graph_triangles(bm_cpu_graph *g, uint64_t *total_out,
                                 bm_graph_triangles_info *info)
{
    if (g == NULL || (total_out == NULL && info == NULL)) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cpu_graph_prepare_triangles(g);
    if (st != BM_OK) {
        return st;
    }
    uint64_t tris = 0ull;
    bm_cpu_graph_triangles_slice(g, 0u, g->dag_m, g->threads, &tris);
    if (total_out != NULL) {
        *total_out = tris;
    }
    if (info != NULL) {
        info->total_triangles = tris;
        info->gpu_ns = 0.0;
    }
    return BM_OK;
}
