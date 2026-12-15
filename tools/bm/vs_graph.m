// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/graph.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define GVS_CPU_THREADS 10u
#define GVS_PR_ITERS 20u
#define GVS_PR_DAMPING 0.85
#define GVS_TRIAL_SAMPLES 5
#define GVS_TRIAL_WARM_NS 12000000ull
#define GVS_SPIN_TIMEOUT_NS 30000000000ull
#define GVS_MAX_CANDS 10

typedef enum gvs_kind {
    GVS_GPU_PR_F32 = 0,
    GVS_HETERO_PR_F32 = 1,
    GVS_CPU_BFS = 2,
    GVS_GPU_SSSP_F32 = 3,
    GVS_GPU_CC = 4,
    GVS_HETERO_TRIANGLES = 5,
} gvs_kind;

typedef enum gvs_cand_type {
    GC_ACC_SOLVE_PR = 0,
    GC_ACC_BLAS_PR = 1,
    GC_MPSG_L1 = 2,
    GC_MPSG_L0 = 3,
    GC_MPSG_EX_L1 = 4,
    GC_MPSG_EX_L0 = 5,
    GC_ACC_SPMV_BFS = 6,
    GC_GCD_PUSH_BFS = 7,
    GC_CPU_QUEUE_BFS = 8,
    GC_GCD_BF_SSSP = 9,
    GC_CPU_DIJK_SSSP = 10,
    GC_GCD_UF_CC = 11,
    GC_CPU_UF_CC = 12,
    GC_GCD_DAG_MERGE = 13,
    GC_GCD_DAG_BSEARCH = 14,
    GC_CPU_DAG_MERGE = 15,
} gvs_cand_type;

static id<MTLDevice> g_gvs_dev;
static id<MTLCommandQueue> g_gvs_q;
static id<MTLSharedEvent> g_gvs_ev;
static uint64_t g_gvs_sig;

static bm_status gvs_open_metal(char *message, size_t message_size)
{
    if (g_gvs_dev != nil) {
        return BM_OK;
    }
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        snprintf(message, message_size, "this machine has no Metal device");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (q == nil || ev == nil) {
        snprintf(message, message_size,
                 "Metal refused command queue or shared event");
        return BM_ERR_METAL;
    }
    g_gvs_dev = dev;
    g_gvs_q = q;
    g_gvs_ev = ev;
    return BM_OK;
}

static inline uint64_t splitmix64(uint64_t *state)
{
    uint64_t z = (*state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static inline uint32_t f32_bits(float v)
{
    uint32_t u;
    memcpy(&u, &v, sizeof u);
    return u;
}

static inline float u32_f32(uint32_t u)
{
    float v;
    memcpy(&v, &u, sizeof v);
    return v;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static int cmp_u32(const void *a, const void *b)
{
    uint32_t x = *(const uint32_t *)a;
    uint32_t y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

static double shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static int is_gpu_cand(gvs_cand_type ct)
{
    return ct == GC_MPSG_L1 || ct == GC_MPSG_L0 || ct == GC_MPSG_EX_L1 ||
           ct == GC_MPSG_EX_L0;
}

static bm_status wait_cb(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_gvs_sig;
        [cb encodeSignalEvent:g_gvs_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_gvs_ev.signaledValue < sig) {
            if (bm_cpu_now_ns() - t0 > GVS_SPIN_TIMEOUT_NS) {
                return BM_ERR_GPU;
            }
            __asm__ volatile("yield");
        }
        if (cb.status == MTLCommandBufferStatusError) {
            return BM_ERR_GPU;
        }
        return BM_OK;
    }
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted ? BM_OK : BM_ERR_GPU;
}

// ---------------------------------------------------------------------------
// Fast Deterministic Graph Builders (RMAT, 6-nbr 3D Grid, 14-nbr 3D Mesh)
// ---------------------------------------------------------------------------

static void sort_u32_small(uint32_t *a, uint32_t n)
{
    if (n <= 1u) {
        return;
    }
    if (n <= 32u) {
        for (uint32_t i = 1u; i < n; i++) {
            uint32_t key = a[i];
            uint32_t j = i;
            while (j > 0u && a[j - 1u] > key) {
                a[j] = a[j - 1u];
                j--;
            }
            a[j] = key;
        }
        return;
    }
    qsort(a, n, sizeof(uint32_t), cmp_u32);
}

static inline float det_edge_weight(uint32_t u, uint32_t w, uint64_t salt)
{
    uint32_t lo = u < w ? u : w;
    uint32_t hi = u < w ? w : u;
    uint64_t s = ((uint64_t)lo << 32) ^ (uint64_t)hi ^ salt;
    uint64_t r = splitmix64(&s);
    // Deterministic strictly positive weight in [0.5, 4.0]
    return 0.5f + (float)(r & 0xffffu) * (3.5f / 65535.0f);
}

static bm_status build_rmat_graph(uint32_t v, uint32_t avg_deg, int weighted,
                                  uint64_t seed, bm_graph_desc *desc,
                                  uint32_t **rp_out, uint32_t **ci_out,
                                  float **wt_out, uint32_t *source_out)
{
    if (v < 2u || avg_deg == 0u) {
        return BM_ERR_ARG;
    }
    uint32_t scale = 1u;
    while ((1u << scale) < v && scale < 30u) {
        scale++;
    }
    uint64_t target_undir = ((uint64_t)v * (uint64_t)avg_deg) / 2ull;
    if (target_undir == 0ull) {
        target_undir = 1ull;
    }
    if (target_undir > (uint64_t)UINT32_MAX / 4ull) {
        return BM_ERR_RANGE;
    }

    uint32_t *eu = (uint32_t *)malloc((size_t)target_undir * sizeof(uint32_t));
    uint32_t *ev = (uint32_t *)malloc((size_t)target_undir * sizeof(uint32_t));
    uint32_t *deg = (uint32_t *)calloc((size_t)v, sizeof(uint32_t));
    if (!eu || !ev || !deg) {
        free(eu);
        free(ev);
        free(deg);
        return BM_ERR_MEMORY;
    }

    // RMAT probabilities: a=0.57, b=0.19, c=0.19, d=0.05 (scaled to 100)
    uint64_t rng = seed | 1ull;
    uint32_t valid = 0u;
    for (uint64_t i = 0ull; i < target_undir; i++) {
        uint32_t u = 0u, w = 0u;
        uint64_t r = splitmix64(&rng);
        for (uint32_t bit = 0u; bit < scale; bit++) {
            if ((bit & 3u) == 0u && bit > 0u) {
                r = splitmix64(&rng);
            }
            uint32_t q = (uint32_t)((r >> ((bit & 3u) * 16u)) & 0xffffu);
            // 0.57 * 65536 = 37356; +0.19 = 49807; +0.19 = 62259
            uint32_t mask = 1u << (scale - 1u - bit);
            if (q < 37356u) {
                // top-left (0, 0)
            } else if (q < 49807u) {
                w |= mask;
            } else if (q < 62259u) {
                u |= mask;
            } else {
                u |= mask;
                w |= mask;
            }
        }
        if (u >= v) {
            u %= v;
        }
        if (w >= v) {
            w %= v;
        }
        if (u == w) {
            continue;
        }
        eu[valid] = u;
        ev[valid] = w;
        deg[u]++;
        deg[w]++;
        valid++;
    }

    uint32_t *rp = (uint32_t *)malloc(((size_t)v + 1u) * sizeof(uint32_t));
    if (!rp) {
        free(eu);
        free(ev);
        free(deg);
        return BM_ERR_MEMORY;
    }
    uint64_t raw_e = 0ull;
    for (uint32_t u = 0u; u < v; u++) {
        rp[u] = (uint32_t)raw_e;
        raw_e += deg[u];
    }
    rp[v] = (uint32_t)raw_e;
    if (raw_e > UINT32_MAX) {
        free(eu);
        free(ev);
        free(deg);
        free(rp);
        return BM_ERR_RANGE;
    }

    uint32_t *raw_ci =
        (uint32_t *)malloc((size_t)(raw_e > 0u ? raw_e : 1u) * sizeof(uint32_t));
    if (!raw_ci) {
        free(eu);
        free(ev);
        free(deg);
        free(rp);
        return BM_ERR_MEMORY;
    }
    memcpy(deg, rp, (size_t)v * sizeof(uint32_t));
    for (uint32_t i = 0u; i < valid; i++) {
        uint32_t u = eu[i], w = ev[i];
        raw_ci[deg[u]++] = w;
        raw_ci[deg[w]++] = u;
    }
    free(eu);
    free(ev);

    // Sort and deduplicate each row in parallel across 10 cores
    dispatch_apply(GVS_CPU_THREADS,
                   dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t tid) {
                     uint32_t us = (uint32_t)(((uint64_t)tid * v) /
                                              GVS_CPU_THREADS);
                     uint32_t ue = (uint32_t)(((uint64_t)(tid + 1u) * v) /
                                              GVS_CPU_THREADS);
                     for (uint32_t u = us; u < ue; u++) {
                         uint32_t s = rp[u], e = rp[u + 1u];
                         uint32_t n = e - s;
                         sort_u32_small(raw_ci + s, n);
                         uint32_t out = 0u;
                         for (uint32_t k = 0u; k < n; k++) {
                             uint32_t w = raw_ci[s + k];
                             if (w != u &&
                                 (out == 0u || raw_ci[s + out - 1u] != w)) {
                                 raw_ci[s + out++] = w;
                             }
                         }
                         deg[u] = out;
                     }
                   });

    // Compact into final clean CSR
    uint32_t *new_rp = (uint32_t *)malloc(((size_t)v + 1u) * sizeof(uint32_t));
    if (!new_rp) {
        free(deg);
        free(rp);
        free(raw_ci);
        return BM_ERR_MEMORY;
    }
    uint32_t total_e = 0u;
    uint32_t best_src = 0u, best_deg = 0u;
    for (uint32_t u = 0u; u < v; u++) {
        new_rp[u] = total_e;
        if (deg[u] > best_deg) {
            best_deg = deg[u];
            best_src = u;
        }
        total_e += deg[u];
    }
    new_rp[v] = total_e;

    uint32_t *ci = (uint32_t *)malloc((size_t)(total_e > 0u ? total_e : 1u) *
                                      sizeof(uint32_t));
    float *wt = weighted ? (float *)malloc(
                               (size_t)(total_e > 0u ? total_e : 1u) *
                               sizeof(float))
                         : NULL;
    if (!ci || (weighted && !wt)) {
        free(deg);
        free(rp);
        free(raw_ci);
        free(new_rp);
        free(ci);
        free(wt);
        return BM_ERR_MEMORY;
    }

    for (uint32_t u = 0u; u < v; u++) {
        uint32_t s = rp[u], dst = new_rp[u], n = deg[u];
        if (n > 0u) {
            memcpy(ci + dst, raw_ci + s, (size_t)n * sizeof(uint32_t));
            if (weighted) {
                for (uint32_t k = 0u; k < n; k++) {
                    wt[dst + k] = det_edge_weight(u, ci[dst + k], seed ^ 0x55aaull);
                }
            }
        }
    }

    free(deg);
    free(rp);
    free(raw_ci);

    desc->n_vertices = v;
    desc->n_edges = total_e;
    desc->flags = BM_GRAPH_UNDIRECTED | BM_GRAPH_SIMPLE;
    desc->has_weights = weighted ? 1 : 0;
    *rp_out = new_rp;
    *ci_out = ci;
    *wt_out = wt;
    *source_out = best_src;
    return BM_OK;
}

static bm_status build_grid3d_graph(uint32_t nx, uint32_t ny, uint32_t nz,
                                    int tetrahedral, int weighted,
                                    uint64_t seed, bm_graph_desc *desc,
                                    uint32_t **rp_out, uint32_t **ci_out,
                                    float **wt_out, uint32_t *source_out)
{
    uint64_t v64 = (uint64_t)nx * (uint64_t)ny * (uint64_t)nz;
    if (v64 == 0ull || v64 >= (uint64_t)INT32_MAX) {
        return BM_ERR_ARG;
    }
    const uint32_t v = (uint32_t)v64;
    static const int d6[6][3] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0},
                                 {0, 1, 0},  {0, 0, -1}, {0, 0, 1}};
    static const int d14[14][3] = {
        {-1, 0, 0},  {1, 0, 0},   {0, -1, 0}, {0, 1, 0},  {0, 0, -1},
        {0, 0, 1},   {1, 1, 0},   {-1, -1, 0}, {1, 0, 1},  {-1, 0, -1},
        {0, 1, 1},   {0, -1, -1}, {1, 1, 1},  {-1, -1, -1}};
    const int (*dirs)[3] = tetrahedral ? d14 : d6;
    const uint32_t nd = tetrahedral ? 14u : 6u;

    uint32_t *rp = (uint32_t *)malloc(((size_t)v + 1u) * sizeof(uint32_t));
    if (!rp) {
        return BM_ERR_MEMORY;
    }
    uint64_t total_e = 0ull;
    for (uint32_t z = 0u; z < nz; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                uint32_t u = (z * ny + y) * nx + x;
                rp[u] = (uint32_t)total_e;
                for (uint32_t k = 0u; k < nd; k++) {
                    int xx = (int)x + dirs[k][0];
                    int yy = (int)y + dirs[k][1];
                    int zz = (int)z + dirs[k][2];
                    if (xx >= 0 && xx < (int)nx && yy >= 0 && yy < (int)ny &&
                        zz >= 0 && zz < (int)nz) {
                        total_e++;
                    }
                }
            }
        }
    }
    rp[v] = (uint32_t)total_e;
    if (total_e > UINT32_MAX) {
        free(rp);
        return BM_ERR_RANGE;
    }

    uint32_t *ci = (uint32_t *)malloc((size_t)(total_e > 0u ? total_e : 1u) *
                                      sizeof(uint32_t));
    float *wt = weighted ? (float *)malloc(
                               (size_t)(total_e > 0u ? total_e : 1u) *
                               sizeof(float))
                         : NULL;
    if (!ci || (weighted && !wt)) {
        free(rp);
        free(ci);
        free(wt);
        return BM_ERR_MEMORY;
    }

    for (uint32_t z = 0u; z < nz; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                uint32_t u = (z * ny + y) * nx + x;
                uint32_t pos = rp[u];
                uint32_t nbrs[14];
                uint32_t cnt = 0u;
                for (uint32_t k = 0u; k < nd; k++) {
                    int xx = (int)x + dirs[k][0];
                    int yy = (int)y + dirs[k][1];
                    int zz = (int)z + dirs[k][2];
                    if (xx >= 0 && xx < (int)nx && yy >= 0 && yy < (int)ny &&
                        zz >= 0 && zz < (int)nz) {
                        nbrs[cnt++] =
                            ((uint32_t)zz * ny + (uint32_t)yy) * nx +
                            (uint32_t)xx;
                    }
                }
                sort_u32_small(nbrs, cnt);
                for (uint32_t k = 0u; k < cnt; k++) {
                    ci[pos + k] = nbrs[k];
                    if (weighted) {
                        wt[pos + k] =
                            det_edge_weight(u, nbrs[k], seed ^ 0x33ccull);
                    }
                }
            }
        }
    }

    desc->n_vertices = v;
    desc->n_edges = (uint32_t)total_e;
    desc->flags = BM_GRAPH_UNDIRECTED | BM_GRAPH_SIMPLE;
    desc->has_weights = weighted ? 1 : 0;
    *rp_out = rp;
    *ci_out = ci;
    *wt_out = wt;
    *source_out = 0u;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pre-Built Degree-Ordered DAG (shared by CPU/GCD triangle baselines)
// ---------------------------------------------------------------------------

typedef struct gvs_dag {
    uint32_t v;
    uint32_t m;
    uint32_t *rp;
    uint32_t *ci;
    uint32_t *src;
} gvs_dag;

static void gvs_dag_free(gvs_dag *d)
{
    free(d->rp);
    free(d->ci);
    free(d->src);
    memset(d, 0, sizeof *d);
}

static bm_status gvs_dag_build(uint32_t v, const uint32_t *rp,
                               const uint32_t *ci, gvs_dag *out)
{
    memset(out, 0, sizeof *out);
    uint32_t *deg = (uint32_t *)malloc((size_t)v * sizeof(uint32_t));
    uint32_t *drp = (uint32_t *)calloc((size_t)v + 1u, sizeof(uint32_t));
    if (!deg || !drp) {
        free(deg);
        free(drp);
        return BM_ERR_MEMORY;
    }
    uint32_t max_deg = 0u;
    for (uint32_t u = 0u; u < v; u++) {
        uint32_t d = rp[u + 1u] - rp[u];
        deg[u] = d;
        if (d > max_deg) {
            max_deg = d;
        }
    }
    // Counting sort vertices by ascending (deg[u], u) -> rank[u]
    uint32_t *bkt = (uint32_t *)calloc((size_t)max_deg + 2u, sizeof(uint32_t));
    uint32_t *rank = (uint32_t *)malloc((size_t)v * sizeof(uint32_t));
    uint32_t *inv_r = (uint32_t *)malloc((size_t)v * sizeof(uint32_t));
    if (!bkt || !rank || !inv_r) {
        free(deg);
        free(drp);
        free(bkt);
        free(rank);
        free(inv_r);
        return BM_ERR_MEMORY;
    }
    for (uint32_t u = 0u; u < v; u++) {
        bkt[deg[u] + 1u]++;
    }
    for (uint32_t d = 0u; d <= max_deg; d++) {
        bkt[d + 1u] += bkt[d];
    }
    for (uint32_t u = 0u; u < v; u++) {
        uint32_t r = bkt[deg[u]]++;
        rank[u] = r;
        inv_r[r] = u;
    }
    free(bkt);
    free(deg);

    uint64_t m64 = 0ull;
    for (uint32_t ra = 0u; ra < v; ra++) {
        uint32_t u = inv_r[ra];
        uint32_t cnt = 0u;
        for (uint32_t p = rp[u]; p < rp[u + 1u]; p++) {
            uint32_t rw = rank[ci[p]];
            if (rw > ra) {
                cnt++;
            }
        }
        drp[ra] = (uint32_t)m64;
        m64 += cnt;
    }
    drp[v] = (uint32_t)m64;
    const uint32_t m = (uint32_t)m64;
    uint32_t *dci =
        (uint32_t *)malloc((size_t)(m > 0u ? m : 1u) * sizeof(uint32_t));
    uint32_t *dsrc =
        (uint32_t *)malloc((size_t)(m > 0u ? m : 1u) * sizeof(uint32_t));
    if (!dci || !dsrc) {
        free(rank);
        free(inv_r);
        free(drp);
        free(dci);
        free(dsrc);
        return BM_ERR_MEMORY;
    }
    for (uint32_t ra = 0u; ra < v; ra++) {
        uint32_t u = inv_r[ra];
        uint32_t pos = drp[ra];
        for (uint32_t p = rp[u]; p < rp[u + 1u]; p++) {
            uint32_t rw = rank[ci[p]];
            if (rw > ra) {
                dci[pos] = rw;
                dsrc[pos] = ra;
                pos++;
            }
        }
        sort_u32_small(dci + drp[ra], pos - drp[ra]);
    }
    free(rank);
    free(inv_r);
    out->v = v;
    out->m = m;
    out->rp = drp;
    out->ci = dci;
    out->src = dsrc;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Independent 100%-Vertex Pure References
// ---------------------------------------------------------------------------

static void ref_bfs(uint32_t v, const uint32_t *rp, const uint32_t *ci,
                    uint32_t src, int32_t *dist, uint32_t *queue)
{
    for (uint32_t u = 0u; u < v; u++) {
        dist[u] = BM_GRAPH_DIST_INF;
    }
    uint32_t head = 0u, tail = 0u;
    dist[src] = 0;
    queue[tail++] = src;
    while (head < tail) {
        uint32_t u = queue[head++];
        int32_t nd = dist[u] + 1;
        for (uint32_t p = rp[u]; p < rp[u + 1u]; p++) {
            uint32_t w = ci[p];
            if (dist[w] == BM_GRAPH_DIST_INF) {
                dist[w] = nd;
                queue[tail++] = w;
            }
        }
    }
}

typedef struct dijk_item {
    double d;
    uint32_t u;
} dijk_item;

static bm_status ref_dijkstra_f64(uint32_t v, const uint32_t *rp,
                                  const uint32_t *ci, const float *wt,
                                  uint32_t src, double *dist)
{
    for (uint32_t u = 0u; u < v; u++) {
        dist[u] = INFINITY;
    }
    size_t cap = (size_t)v + 16u;
    dijk_item *heap = (dijk_item *)malloc(cap * sizeof(dijk_item));
    if (!heap) {
        return BM_ERR_MEMORY;
    }
    size_t sz = 0u;
    dist[src] = 0.0;
    heap[sz++] = (dijk_item){0.0, src};

    while (sz > 0u) {
        dijk_item top = heap[0];
        sz--;
        if (sz > 0u) {
            dijk_item last = heap[sz];
            size_t idx = 0u;
            for (;;) {
                size_t c0 = (idx << 2) + 1u;
                if (c0 >= sz) {
                    break;
                }
                size_t best = c0;
                for (size_t k = 1u; k < 4u && c0 + k < sz; k++) {
                    if (heap[c0 + k].d < heap[best].d) {
                        best = c0 + k;
                    }
                }
                if (last.d <= heap[best].d) {
                    break;
                }
                heap[idx] = heap[best];
                idx = best;
            }
            heap[idx] = last;
        }
        if (top.d > dist[top.u]) {
            continue;
        }
        uint32_t u = top.u;
        for (uint32_t p = rp[u]; p < rp[u + 1u]; p++) {
            uint32_t w = ci[p];
            double nd = top.d + (double)wt[p];
            if (nd < dist[w]) {
                dist[w] = nd;
                if (sz == cap) {
                    size_t ncap = cap * 2u;
                    dijk_item *nh =
                        (dijk_item *)realloc(heap, ncap * sizeof(dijk_item));
                    if (!nh) {
                        free(heap);
                        return BM_ERR_MEMORY;
                    }
                    heap = nh;
                    cap = ncap;
                }
                size_t idx = sz++;
                while (idx > 0u) {
                    size_t par = (idx - 1u) >> 2;
                    if (heap[par].d <= nd) {
                        break;
                    }
                    heap[idx] = heap[par];
                    idx = par;
                }
                heap[idx] = (dijk_item){nd, w};
            }
        }
    }
    free(heap);
    return BM_OK;
}

static bm_status ref_pagerank_f64(uint32_t v, const uint32_t *rp,
                                  const uint32_t *ci, uint32_t iters,
                                  double damping, double *ranks)
{
    double *cur = (double *)malloc((size_t)v * sizeof(double));
    double *nxt = (double *)malloc((size_t)v * sizeof(double));
    double *inv_od = (double *)malloc((size_t)v * sizeof(double));
    if (!cur || !nxt || !inv_od) {
        free(cur);
        free(nxt);
        free(inv_od);
        return BM_ERR_MEMORY;
    }
    const double inv_v = 1.0 / (double)v;
    for (uint32_t u = 0u; u < v; u++) {
        cur[u] = inv_v;
        uint32_t d = rp[u + 1u] - rp[u];
        inv_od[u] = d > 0u ? (1.0 / (double)d) : 0.0;
    }
    for (uint32_t it = 0u; it < iters; it++) {
        double dang = 0.0;
        for (uint32_t u = 0u; u < v; u++) {
            if (inv_od[u] == 0.0) {
                dang += cur[u];
            }
        }
        double base = (1.0 - damping) * inv_v + damping * dang * inv_v;
        // Undirected graph: in-neighbors == out-neighbors
        for (uint32_t u = 0u; u < v; u++) {
            double s = 0.0;
            for (uint32_t p = rp[u]; p < rp[u + 1u]; p++) {
                uint32_t w = ci[p];
                s += cur[w] * inv_od[w];
            }
            nxt[u] = fma(damping, s, base);
        }
        double *tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    memcpy(ranks, cur, (size_t)v * sizeof(double));
    free(cur);
    free(nxt);
    free(inv_od);
    return BM_OK;
}

static void ref_cc(uint32_t v, const uint32_t *rp, const uint32_t *ci,
                   uint32_t *comp)
{
    for (uint32_t u = 0u; u < v; u++) {
        comp[u] = u;
    }
    for (uint32_t u = 0u; u < v; u++) {
        for (uint32_t p = rp[u]; p < rp[u + 1u]; p++) {
            uint32_t w = ci[p];
            if (w <= u) {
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
    for (uint32_t u = 0u; u < v; u++) {
        uint32_t r = comp[u];
        while (comp[r] != r) {
            r = comp[r];
        }
        comp[u] = r;
    }
}

static uint64_t dag_merge_range(const gvs_dag *d, uint32_t ps, uint32_t pe)
{
    const uint32_t *rp = d->rp;
    const uint32_t *ci = d->ci;
    const uint32_t *src = d->src;
    uint64_t total = 0ull;
    for (uint32_t p = ps; p < pe; p++) {
        uint32_t a = src[p];
        uint32_t b = ci[p];
        uint32_t i = p + 1u, ie = rp[a + 1u];
        uint32_t j = rp[b], je = rp[b + 1u];
        while (i < ie && j < je) {
            uint32_t xa = ci[i];
            uint32_t xb = ci[j];
            if (xa == xb) {
                total++;
                i++;
                j++;
            } else if (xa < xb) {
                i++;
            } else {
                j++;
            }
        }
    }
    return total;
}

static uint64_t dag_bsearch_range(const gvs_dag *d, uint32_t ps, uint32_t pe)
{
    const uint32_t *rp = d->rp;
    const uint32_t *ci = d->ci;
    const uint32_t *src = d->src;
    uint64_t total = 0ull;
    for (uint32_t p = ps; p < pe; p++) {
        uint32_t a = src[p];
        uint32_t b = ci[p];
        uint32_t i = p + 1u, ie = rp[a + 1u];
        uint32_t j = rp[b], je = rp[b + 1u];
        if (i >= ie || j >= je) {
            continue;
        }
        const uint32_t *s_arr = ci + i;
        uint32_t s_len = ie - i;
        const uint32_t *l_arr = ci + j;
        uint32_t l_len = je - j;
        if (s_len > l_len) {
            const uint32_t *ta = s_arr;
            uint32_t tl = s_len;
            s_arr = l_arr;
            s_len = l_len;
            l_arr = ta;
            l_len = tl;
        }
        uint32_t lo_hint = 0u;
        for (uint32_t k = 0u; k < s_len; k++) {
            uint32_t key = s_arr[k];
            uint32_t lo = lo_hint, hi = l_len;
            while (lo < hi) {
                uint32_t mid = lo + ((hi - lo) >> 1);
                if (l_arr[mid] < key) {
                    lo = mid + 1u;
                } else {
                    hi = mid;
                }
            }
            if (lo < l_len && l_arr[lo] == key) {
                total++;
                lo_hint = lo + 1u;
            } else {
                lo_hint = lo;
            }
            if (lo_hint >= l_len) {
                break;
            }
        }
    }
    return total;
}

// ---------------------------------------------------------------------------
// Benchmark State & Lifecycle
// ---------------------------------------------------------------------------

typedef struct gvs_state {
    gvs_kind kind;
    bm_graph_desc desc;
    uint32_t source;
    uint32_t calls;
    int corrupt;
    int ours_is_gpu;
    int ours_use_event;
    int base_use_event;

    int cand_count;
    gvs_cand_type cands[GVS_MAX_CANDS];
    const char *cand_names[GVS_MAX_CANDS];
    int base_idx;

    // Shared graph structure (pre-built strictly outside timing)
    uint32_t *row_ptr;
    uint32_t *col_idx;
    float *weights;
    gvs_dag dag;

    // Baremetal engines
    bm_cpu_graph *cpu_g;
    bm_gpu_graph *gpu_g;

    // Separate input/output storage per side (VS_BASE = 0, VS_OURS = 1)
    int32_t *bfs_out[2];
    float *f32_out[2];
    uint32_t *u32_out[2];
    uint64_t tc_out[2];

    id<MTLBuffer> gpu_out[2];

    // Independent pure references
    int32_t *ref_bfs;
    double *ref_f64;
    uint32_t *ref_u32;
    uint64_t ref_tc;

    // Accelerate Sparse BLAS (PageRank & SpMV BFS)
    long *solve_col_starts;
    int *solve_row_ind;
    float *solve_vals;
    SparseMatrix_Float solve_mat;
    int has_solve;
    sparse_matrix_float blas_mat;
    float *pr_dang_mask;
    float *pr_buf_a;
    float *pr_buf_b;

    // CPU/GCD reusable scratch (pre-allocated strictly outside timing)
    uint32_t *cpu_q_a;
    uint32_t *cpu_q_b;
    uint32_t *cpu_in_next;
    dijk_item *dijk_heap;
    size_t dijk_cap;

    // MPSGraph shared edge tensors & graphs (PageRank, SSSP, CC)
    id<MTLBuffer> mtl_edge_src;
    id<MTLBuffer> mtl_edge_dst;
    id<MTLBuffer> mtl_edge_wt;
    id<MTLBuffer> mtl_inv_od;
    id<MTLBuffer> mtl_dang_mask;
    id<MTLBuffer> mtl_state[2];
    id<MTLBuffer> mtl_changed;

    MPSGraph *mpsg;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
    // Ping-pong feed/result dictionaries (idx 0: state[0]->state[1], idx 1:
    // state[1]->state[0]; for PageRank only idx 0 is used)
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds[2];
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results[2];
    NSArray<MPSGraphTensorData *> *ex_l1_in[2];
    NSArray<MPSGraphTensorData *> *ex_l1_out[2];
    NSArray<MPSGraphTensorData *> *ex_l0_in[2];
    NSArray<MPSGraphTensorData *> *ex_l0_out[2];
    uint32_t mpsg_batch_steps;
} gvs_state;

static void gvs_release(void *ptr)
{
    gvs_state *st = (gvs_state *)ptr;
    if (st == NULL) {
        return;
    }
    @autoreleasepool {
        bm_gpu_graph_free(st->gpu_g);
        bm_cpu_graph_free(st->cpu_g);
        if (st->blas_mat != NULL) {
            sparse_matrix_destroy(st->blas_mat);
            st->blas_mat = NULL;
        }
        gvs_dag_free(&st->dag);
        free(st->row_ptr);
        free(st->col_idx);
        free(st->weights);
        for (int s = 0; s < 2; s++) {
            free(st->bfs_out[s]);
            free(st->f32_out[s]);
            free(st->u32_out[s]);
            st->gpu_out[s] = nil;
            st->mtl_state[s] = nil;
            st->feeds[s] = nil;
            st->results[s] = nil;
            st->ex_l1_in[s] = nil;
            st->ex_l1_out[s] = nil;
            st->ex_l0_in[s] = nil;
            st->ex_l0_out[s] = nil;
        }
        free(st->ref_bfs);
        free(st->ref_f64);
        free(st->ref_u32);
        free(st->solve_col_starts);
        free(st->solve_row_ind);
        free(st->solve_vals);
        free(st->pr_dang_mask);
        free(st->pr_buf_a);
        free(st->pr_buf_b);
        free(st->cpu_q_a);
        free(st->cpu_q_b);
        free(st->cpu_in_next);
        free(st->dijk_heap);

        st->mtl_edge_src = nil;
        st->mtl_edge_dst = nil;
        st->mtl_edge_wt = nil;
        st->mtl_inv_od = nil;
        st->mtl_dang_mask = nil;
        st->mtl_changed = nil;
        st->mpsg = nil;
        st->ed_l1 = nil;
        st->ed_l0 = nil;
        st->ex_l1 = nil;
        st->ex_l0 = nil;
    }
    free(st);
}

// ---------------------------------------------------------------------------
// Pre-Built Apple Accelerate Sparse BLAS Baselines
// ---------------------------------------------------------------------------

static bm_status build_acc_pagerank(gvs_state *st)
{
    const uint32_t v = st->desc.n_vertices;
    const uint32_t e = st->desc.n_edges;
    const uint32_t *rp = st->row_ptr;
    const uint32_t *ci = st->col_idx;

    st->solve_col_starts = (long *)malloc(((size_t)v + 1u) * sizeof(long));
    st->solve_row_ind =
        (int *)malloc((size_t)(e > 0u ? e : 1u) * sizeof(int));
    st->solve_vals =
        (float *)malloc((size_t)(e > 0u ? e : 1u) * sizeof(float));
    st->pr_dang_mask = (float *)calloc((size_t)v, sizeof(float));
    st->pr_buf_a = (float *)malloc((size_t)v * sizeof(float));
    st->pr_buf_b = (float *)malloc((size_t)v * sizeof(float));
    if (!st->solve_col_starts || !st->solve_row_ind || !st->solve_vals ||
        !st->pr_dang_mask || !st->pr_buf_a || !st->pr_buf_b) {
        return BM_ERR_MEMORY;
    }

    // Row u of P^T has entry (u, w) = damping / deg(w). Since graph is
    // undirected, rp/ci already stores all incoming neighbors w of u.
    const float df = (float)GVS_PR_DAMPING;
    for (uint32_t u = 0u; u <= v; u++) {
        st->solve_col_starts[u] = (long)rp[u];
    }
    for (uint32_t u = 0u; u < v; u++) {
        if (rp[u + 1u] == rp[u]) {
            st->pr_dang_mask[u] = 1.0f;
        }
        for (uint32_t p = rp[u]; p < rp[u + 1u]; p++) {
            uint32_t w = ci[p];
            uint32_t dw = rp[w + 1u] - rp[w];
            st->solve_row_ind[p] = (int)w;
            st->solve_vals[p] = dw > 0u ? (df / (float)dw) : 0.0f;
        }
    }

    SparseMatrixStructure sm = {
        .rowCount = (int)v,
        .columnCount = (int)v,
        .columnStarts = st->solve_col_starts,
        .rowIndices = st->solve_row_ind,
        .attributes = {.transpose = true},
        .blockSize = 1,
    };
    st->solve_mat =
        (SparseMatrix_Float){.structure = sm, .data = st->solve_vals};
    st->has_solve = 1;

    // Also pre-build Sparse/BLAS/BLAS.h sparse_matrix_float
    st->blas_mat = sparse_matrix_create_float((sparse_dimension)v,
                                              (sparse_dimension)v);
    if (st->blas_mat != NULL) {
        uint32_t max_deg = 0u;
        for (uint32_t u = 0u; u < v; u++) {
            uint32_t d = rp[u + 1u] - rp[u];
            if (d > max_deg) {
                max_deg = d;
            }
        }
        sparse_index *tmp_idx =
            max_deg > 0u
                ? (sparse_index *)malloc((size_t)max_deg * sizeof(sparse_index))
                : NULL;
        if (max_deg == 0u || tmp_idx != NULL) {
            for (uint32_t u = 0u; u < v; u++) {
                uint32_t s = rp[u], n = rp[u + 1u] - s;
                if (n > 0u) {
                    for (uint32_t k = 0u; k < n; k++) {
                        tmp_idx[k] = (sparse_index)ci[s + k];
                    }
                    sparse_insert_row_float(st->blas_mat, (sparse_index)u,
                                            (sparse_dimension)n,
                                            st->solve_vals + s, tmp_idx);
                }
            }
            sparse_commit(st->blas_mat);
        } else {
            sparse_matrix_destroy(st->blas_mat);
            st->blas_mat = NULL;
        }
        free(tmp_idx);
    }
    return BM_OK;
}

static bm_status build_acc_spmv_bfs(gvs_state *st)
{
    const uint32_t v = st->desc.n_vertices;
    const uint32_t e = st->desc.n_edges;
    const uint32_t *rp = st->row_ptr;
    const uint32_t *ci = st->col_idx;

    st->solve_col_starts = (long *)malloc(((size_t)v + 1u) * sizeof(long));
    st->solve_row_ind =
        (int *)malloc((size_t)(e > 0u ? e : 1u) * sizeof(int));
    st->solve_vals =
        (float *)malloc((size_t)(e > 0u ? e : 1u) * sizeof(float));
    st->pr_buf_a = (float *)malloc((size_t)v * sizeof(float));
    st->pr_buf_b = (float *)malloc((size_t)v * sizeof(float));
    if (!st->solve_col_starts || !st->solve_row_ind || !st->solve_vals ||
        !st->pr_buf_a || !st->pr_buf_b) {
        return BM_ERR_MEMORY;
    }
    for (uint32_t u = 0u; u <= v; u++) {
        st->solve_col_starts[u] = (long)rp[u];
    }
    for (uint32_t p = 0u; p < e; p++) {
        st->solve_row_ind[p] = (int)ci[p];
        st->solve_vals[p] = 1.0f;
    }
    SparseMatrixStructure sm = {
        .rowCount = (int)v,
        .columnCount = (int)v,
        .columnStarts = st->solve_col_starts,
        .rowIndices = st->solve_row_ind,
        .attributes = {.transpose = true},
        .blockSize = 1,
    };
    st->solve_mat =
        (SparseMatrix_Float){.structure = sm, .data = st->solve_vals};
    st->has_solve = 1;
    return BM_OK;
}

static void run_acc_pagerank(const gvs_state *st, int use_blas, float *out)
{
    const uint32_t v = st->desc.n_vertices;
    const float inv_v = 1.0f / (float)v;
    const float df = (float)GVS_PR_DAMPING;
    const float base_tele = (1.0f - df) * inv_v;
    float *cur = ((GVS_PR_ITERS & 1u) == 0u) ? out : st->pr_buf_a;
    float *nxt = st->pr_buf_b;
    vDSP_vfill(&inv_v, cur, 1, (vDSP_Length)v);

    for (uint32_t it = 0u; it < GVS_PR_ITERS; it++) {
        float dang = 0.0f;
        vDSP_dotpr(cur, 1, st->pr_dang_mask, 1, &dang, (vDSP_Length)v);
        float bv = base_tele + df * dang * inv_v;

        if (use_blas) {
            memset(nxt, 0, (size_t)v * sizeof(float));
            sparse_matrix_vector_product_dense_float(
                CblasNoTrans, 1.0f, st->blas_mat, cur, 1, nxt, 1);
        } else {
            DenseVector_Float X = {.count = (int)v, .data = cur};
            DenseVector_Float Y = {.count = (int)v, .data = nxt};
            SparseMultiply(1.0f, st->solve_mat, X, Y);
        }
        vDSP_vsadd(nxt, 1, &bv, nxt, 1, (vDSP_Length)v);

        float *t = cur;
        cur = nxt;
        nxt = t;
    }
    if (cur != out) {
        memcpy(out, cur, (size_t)v * sizeof(float));
    }
}

// ---------------------------------------------------------------------------
// Pre-Built Apple MPSGraph Baselines (PageRank, SSSP, CC)
// ---------------------------------------------------------------------------

static NSArray<MPSGraphTensorData *> *
map_tensors(NSArray<MPSGraphTensor *> *order,
            NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *dict)
{
    NSMutableArray<MPSGraphTensorData *> *arr =
        [NSMutableArray arrayWithCapacity:order.count];
    for (MPSGraphTensor *t in order) {
        MPSGraphTensorData *td = dict[t];
        if (td == nil) {
            return nil;
        }
        [arr addObject:td];
    }
    return arr;
}

static bm_status build_mpsg_edge_buffers(gvs_state *st, int need_weights)
{
    const uint32_t v = st->desc.n_vertices;
    const uint32_t e = st->desc.n_edges;
    if (e == 0u) {
        return BM_ERR_UNSUPPORTED;
    }
    const size_t eb = (size_t)e * sizeof(int32_t);
    st->mtl_edge_src =
        [g_gvs_dev newBufferWithLength:eb options:MTLResourceStorageModeShared];
    st->mtl_edge_dst =
        [g_gvs_dev newBufferWithLength:eb options:MTLResourceStorageModeShared];
    if (st->mtl_edge_src == nil || st->mtl_edge_dst == nil) {
        return BM_ERR_MEMORY;
    }
    int32_t *src_p = (int32_t *)st->mtl_edge_src.contents;
    int32_t *dst_p = (int32_t *)st->mtl_edge_dst.contents;
    for (uint32_t u = 0u; u < v; u++) {
        for (uint32_t p = st->row_ptr[u]; p < st->row_ptr[u + 1u]; p++) {
            src_p[p] = (int32_t)u;
            dst_p[p] = (int32_t)st->col_idx[p];
        }
    }
    if (need_weights) {
        st->mtl_edge_wt = [g_gvs_dev
            newBufferWithLength:(size_t)e * sizeof(float)
                        options:MTLResourceStorageModeShared];
        if (st->mtl_edge_wt == nil) {
            return BM_ERR_MEMORY;
        }
        memcpy(st->mtl_edge_wt.contents, st->weights,
               (size_t)e * sizeof(float));
    }
    return BM_OK;
}

static bm_status compile_mpsg_variants(
    gvs_state *st, MPSGraph *graph,
    NSDictionary<MPSGraphTensor *, MPSGraphShapedType *> *feed_shapes,
    NSArray<MPSGraphTensor *> *targets, int n_slots)
{
    st->mpsg = graph;
    st->ed_l1 = [MPSGraphExecutionDescriptor new];
    MPSGraphCompilationDescriptor *cd_l1 = [MPSGraphCompilationDescriptor new];
    cd_l1.optimizationLevel = MPSGraphOptimizationLevel1;
    st->ed_l1.compilationDescriptor = cd_l1;

    st->ed_l0 = [MPSGraphExecutionDescriptor new];
    MPSGraphCompilationDescriptor *cd_l0 = [MPSGraphCompilationDescriptor new];
    cd_l0.optimizationLevel = MPSGraphOptimizationLevel0;
    st->ed_l0.compilationDescriptor = cd_l0;

    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_gvs_dev];
    @try {
        st->ex_l1 = [graph compileWithDevice:mdev
                                       feeds:feed_shapes
                               targetTensors:targets
                            targetOperations:nil
                       compilationDescriptor:cd_l1];
        if (st->ex_l1 != nil) {
            for (int s = 0; s < n_slots; s++) {
                st->ex_l1_in[s] =
                    map_tensors(st->ex_l1.feedTensors, st->feeds[s]);
                st->ex_l1_out[s] =
                    map_tensors(st->ex_l1.targetTensors, st->results[s]);
                if (st->ex_l1_in[s] == nil || st->ex_l1_out[s] == nil) {
                    st->ex_l1 = nil;
                    break;
                }
            }
        }
    } @catch (NSException *ex) {
        (void)ex;
        st->ex_l1 = nil;
    }

    @try {
        st->ex_l0 = [graph compileWithDevice:mdev
                                       feeds:feed_shapes
                               targetTensors:targets
                            targetOperations:nil
                       compilationDescriptor:cd_l0];
        if (st->ex_l0 != nil) {
            for (int s = 0; s < n_slots; s++) {
                st->ex_l0_in[s] =
                    map_tensors(st->ex_l0.feedTensors, st->feeds[s]);
                st->ex_l0_out[s] =
                    map_tensors(st->ex_l0.targetTensors, st->results[s]);
                if (st->ex_l0_in[s] == nil || st->ex_l0_out[s] == nil) {
                    st->ex_l0 = nil;
                    break;
                }
            }
        }
    } @catch (NSException *ex) {
        (void)ex;
        st->ex_l0 = nil;
    }
    return BM_OK;
}

static bm_status build_mpsg_pagerank(gvs_state *st)
{
    const uint32_t v = st->desc.n_vertices;
    const uint32_t e = st->desc.n_edges;
    bm_status rc = build_mpsg_edge_buffers(st, 0);
    if (rc != BM_OK) {
        return rc;
    }

    st->mtl_inv_od =
        [g_gvs_dev newBufferWithLength:(size_t)v * sizeof(float)
                               options:MTLResourceStorageModeShared];
    st->mtl_dang_mask =
        [g_gvs_dev newBufferWithLength:(size_t)v * sizeof(float)
                               options:MTLResourceStorageModeShared];
    if (st->mtl_inv_od == nil || st->mtl_dang_mask == nil) {
        return BM_ERR_MEMORY;
    }
    float *iod = (float *)st->mtl_inv_od.contents;
    float *dm = (float *)st->mtl_dang_mask.contents;
    for (uint32_t u = 0u; u < v; u++) {
        uint32_t d = st->row_ptr[u + 1u] - st->row_ptr[u];
        iod[u] = d > 0u ? (1.0f / (float)d) : 0.0f;
        dm[u] = d == 0u ? 1.0f : 0.0f;
    }

    @try {
        MPSGraph *g = [MPSGraph new];
        MPSShape *vs = @[ @(v) ];
        MPSShape *es = @[ @(e) ];
        MPSGraphTensor *t_src = [g placeholderWithShape:es
                                               dataType:MPSDataTypeInt32
                                                   name:@"src"];
        MPSGraphTensor *t_dst = [g placeholderWithShape:es
                                               dataType:MPSDataTypeInt32
                                                   name:@"dst"];
        MPSGraphTensor *t_iod = [g placeholderWithShape:vs
                                               dataType:MPSDataTypeFloat32
                                                   name:@"iod"];
        MPSGraphTensor *t_dm = [g placeholderWithShape:vs
                                              dataType:MPSDataTypeFloat32
                                                  name:@"dm"];

        const float inv_v = 1.0f / (float)v;
        const float df = (float)GVS_PR_DAMPING;
        MPSGraphTensor *c_d = [g constantWithScalar:df
                                           dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_tele = [g constantWithScalar:(1.0f - df) * inv_v
                                              dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_dinv = [g constantWithScalar:df * inv_v
                                              dataType:MPSDataTypeFloat32];
        MPSGraphTensor *r = [g constantWithScalar:inv_v
                                            shape:vs
                                         dataType:MPSDataTypeFloat32];

        for (uint32_t it = 0u; it < GVS_PR_ITERS; it++) {
            MPSGraphTensor *contrib = [g multiplicationWithPrimaryTensor:r
                                                         secondaryTensor:t_iod
                                                                    name:nil];
            MPSGraphTensor *msg = [g gatherWithUpdatesTensor:contrib
                                               indicesTensor:t_src
                                                        axis:0
                                             batchDimensions:0
                                                        name:nil];
            MPSGraphTensor *acc =
                [g scatterWithUpdatesTensor:msg
                              indicesTensor:t_dst
                                      shape:vs
                                       axis:0
                                       mode:MPSGraphScatterModeAdd
                                       name:nil];
            MPSGraphTensor *d_prod = [g multiplicationWithPrimaryTensor:r
                                                        secondaryTensor:t_dm
                                                                   name:nil];
            MPSGraphTensor *dang = [g reductionSumWithTensor:d_prod
                                                        axis:0
                                                        name:nil];
            MPSGraphTensor *d_term =
                [g multiplicationWithPrimaryTensor:dang
                                   secondaryTensor:c_dinv
                                              name:nil];
            MPSGraphTensor *bv = [g additionWithPrimaryTensor:c_tele
                                              secondaryTensor:d_term
                                                         name:nil];
            MPSGraphTensor *scaled = [g multiplicationWithPrimaryTensor:c_d
                                                        secondaryTensor:acc
                                                                   name:nil];
            r = [g additionWithPrimaryTensor:scaled
                             secondaryTensor:bv
                                        name:nil];
        }

        MPSGraphTensorData *td_src =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mtl_edge_src
                                                    shape:es
                                                 dataType:MPSDataTypeInt32];
        MPSGraphTensorData *td_dst =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mtl_edge_dst
                                                    shape:es
                                                 dataType:MPSDataTypeInt32];
        MPSGraphTensorData *td_iod =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mtl_inv_od
                                                    shape:vs
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_dm =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mtl_dang_mask
                                                    shape:vs
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_out =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->gpu_out[VS_BASE]
                                                    shape:vs
                                                 dataType:MPSDataTypeFloat32];

        st->feeds[0] =
            @{t_src : td_src, t_dst : td_dst, t_iod : td_iod, t_dm : td_dm};
        st->results[0] = @{r : td_out};

        NSDictionary<MPSGraphTensor *, MPSGraphShapedType *> *fshapes = @{
            t_src : [[MPSGraphShapedType alloc] initWithShape:es
                                                     dataType:MPSDataTypeInt32],
            t_dst : [[MPSGraphShapedType alloc] initWithShape:es
                                                     dataType:MPSDataTypeInt32],
            t_iod :
                [[MPSGraphShapedType alloc] initWithShape:vs
                                                 dataType:MPSDataTypeFloat32],
            t_dm : [[MPSGraphShapedType alloc] initWithShape:vs
                                                    dataType:MPSDataTypeFloat32],
        };
        return compile_mpsg_variants(st, g, fshapes, @[ r ], 1);
    } @catch (NSException *ex) {
        (void)ex;
        return BM_ERR_UNSUPPORTED;
    }
}

static bm_status build_mpsg_sssp(gvs_state *st)
{
    const uint32_t v = st->desc.n_vertices;
    const uint32_t e = st->desc.n_edges;
    bm_status rc = build_mpsg_edge_buffers(st, 1);
    if (rc != BM_OK) {
        return rc;
    }
    const size_t vb = (size_t)v * sizeof(float);
    st->mtl_state[0] = st->gpu_out[VS_BASE];
    st->mtl_state[1] =
        [g_gvs_dev newBufferWithLength:vb options:MTLResourceStorageModeShared];
    st->mtl_changed =
        [g_gvs_dev newBufferWithLength:sizeof(float)
                               options:MTLResourceStorageModeShared];
    if (st->mtl_state[1] == nil || st->mtl_changed == nil) {
        return BM_ERR_MEMORY;
    }

    st->mpsg_batch_steps = 8u;
    @try {
        MPSGraph *g = [MPSGraph new];
        MPSShape *vs = @[ @(v) ];
        MPSShape *es = @[ @(e) ];
        MPSShape *s1 = @[ @(1) ];
        MPSGraphTensor *t_in = [g placeholderWithShape:vs
                                              dataType:MPSDataTypeFloat32
                                                  name:@"din"];
        MPSGraphTensor *t_src = [g placeholderWithShape:es
                                               dataType:MPSDataTypeInt32
                                                   name:@"src"];
        MPSGraphTensor *t_dst = [g placeholderWithShape:es
                                               dataType:MPSDataTypeInt32
                                                   name:@"dst"];
        MPSGraphTensor *t_wt = [g placeholderWithShape:es
                                              dataType:MPSDataTypeFloat32
                                                  name:@"wt"];

        MPSGraphTensor *d = t_in;
        for (uint32_t step = 0u; step < st->mpsg_batch_steps; step++) {
            MPSGraphTensor *du = [g gatherWithUpdatesTensor:d
                                              indicesTensor:t_src
                                                       axis:0
                                            batchDimensions:0
                                                       name:nil];
            MPSGraphTensor *cand = [g additionWithPrimaryTensor:du
                                                secondaryTensor:t_wt
                                                           name:nil];
            d = [g scatterWithDataTensor:d
                           updatesTensor:cand
                           indicesTensor:t_dst
                                    axis:0
                                    mode:MPSGraphScatterModeMin
                                    name:nil];
        }
        MPSGraphTensor *lt = [g lessThanWithPrimaryTensor:d
                                          secondaryTensor:t_in
                                                     name:nil];
        MPSGraphTensor *lt_f = [g castTensor:lt
                                      toType:MPSDataTypeFloat32
                                        name:nil];
        MPSGraphTensor *chg = [g reductionSumWithTensor:lt_f axis:0 name:nil];

        MPSGraphTensorData *td_src =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mtl_edge_src
                                                    shape:es
                                                 dataType:MPSDataTypeInt32];
        MPSGraphTensorData *td_dst =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mtl_edge_dst
                                                    shape:es
                                                 dataType:MPSDataTypeInt32];
        MPSGraphTensorData *td_wt =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mtl_edge_wt
                                                    shape:es
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_s0 =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mtl_state[0]
                                                    shape:vs
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_s1 =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mtl_state[1]
                                                    shape:vs
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_chg =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mtl_changed
                                                    shape:s1
                                                 dataType:MPSDataTypeFloat32];

        st->feeds[0] =
            @{t_in : td_s0, t_src : td_src, t_dst : td_dst, t_wt : td_wt};
        st->results[0] = @{d : td_s1, chg : td_chg};
        st->feeds[1] =
            @{t_in : td_s1, t_src : td_src, t_dst : td_dst, t_wt : td_wt};
        st->results[1] = @{d : td_s0, chg : td_chg};

        NSDictionary<MPSGraphTensor *, MPSGraphShapedType *> *fshapes = @{
            t_in : [[MPSGraphShapedType alloc] initWithShape:vs
                                                    dataType:MPSDataTypeFloat32],
            t_src : [[MPSGraphShapedType alloc] initWithShape:es
                                                     dataType:MPSDataTypeInt32],
            t_dst : [[MPSGraphShapedType alloc] initWithShape:es
                                                     dataType:MPSDataTypeInt32],
            t_wt : [[MPSGraphShapedType alloc] initWithShape:es
                                                    dataType:MPSDataTypeFloat32],
        };
        return compile_mpsg_variants(st, g, fshapes, @[ d, chg ], 2);
    } @catch (NSException *ex) {
        (void)ex;
        return BM_ERR_UNSUPPORTED;
    }
}

static bm_status build_mpsg_cc(gvs_state *st)
{
    const uint32_t v = st->desc.n_vertices;
    const uint32_t e = st->desc.n_edges;
    bm_status rc = build_mpsg_edge_buffers(st, 0);
    if (rc != BM_OK) {
        return rc;
    }
    const size_t vb = (size_t)v * sizeof(int32_t);
    st->mtl_state[0] = st->gpu_out[VS_BASE];
    st->mtl_state[1] =
        [g_gvs_dev newBufferWithLength:vb options:MTLResourceStorageModeShared];
    st->mtl_changed =
        [g_gvs_dev newBufferWithLength:sizeof(int32_t)
                               options:MTLResourceStorageModeShared];
    if (st->mtl_state[1] == nil || st->mtl_changed == nil) {
        return BM_ERR_MEMORY;
    }

    st->mpsg_batch_steps = 4u;
    @try {
        MPSGraph *g = [MPSGraph new];
        MPSShape *vs = @[ @(v) ];
        MPSShape *es = @[ @(e) ];
        MPSShape *s1 = @[ @(1) ];
        MPSGraphTensor *t_in = [g placeholderWithShape:vs
                                              dataType:MPSDataTypeInt32
                                                  name:@"cin"];
        MPSGraphTensor *t_src = [g placeholderWithShape:es
                                               dataType:MPSDataTypeInt32
                                                   name:@"src"];
        MPSGraphTensor *t_dst = [g placeholderWithShape:es
                                               dataType:MPSDataTypeInt32
                                                   name:@"dst"];

        // Batched Shiloach-Vishkin: edge min-hook + pointer doubling
        MPSGraphTensor *c = t_in;
        for (uint32_t step = 0u; step < st->mpsg_batch_steps; step++) {
            MPSGraphTensor *cu = [g gatherWithUpdatesTensor:c
                                              indicesTensor:t_src
                                                       axis:0
                                            batchDimensions:0
                                                       name:nil];
            MPSGraphTensor *cv = [g gatherWithUpdatesTensor:c
                                              indicesTensor:t_dst
                                                       axis:0
                                            batchDimensions:0
                                                       name:nil];
            // Hook parent[cv] = min(parent[cv], cu)
            c = [g scatterWithDataTensor:c
                           updatesTensor:cu
                           indicesTensor:cv
                                    axis:0
                                    mode:MPSGraphScatterModeMin
                                    name:nil];
            // Pointer doubling twice: c = c[c[c]]
            c = [g gatherWithUpdatesTensor:c
                             indicesTensor:c
                                      axis:0
                           batchDimensions:0
                                      name:nil];
            c = [g gatherWithUpdatesTensor:c
                             indicesTensor:c
                                      axis:0
                           batchDimensions:0
                                      name:nil];
        }
        MPSGraphTensor *neq = [g notEqualWithPrimaryTensor:c
                                           secondaryTensor:t_in
                                                      name:nil];
        MPSGraphTensor *neq_i = [g castTensor:neq
                                       toType:MPSDataTypeInt32
                                         name:nil];
        MPSGraphTensor *chg = [g reductionSumWithTensor:neq_i axis:0 name:nil];

        MPSGraphTensorData *td_src =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mtl_edge_src
                                                    shape:es
                                                 dataType:MPSDataTypeInt32];
        MPSGraphTensorData *td_dst =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mtl_edge_dst
                                                    shape:es
                                                 dataType:MPSDataTypeInt32];
        MPSGraphTensorData *td_s0 =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mtl_state[0]
                                                    shape:vs
                                                 dataType:MPSDataTypeInt32];
        MPSGraphTensorData *td_s1 =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mtl_state[1]
                                                    shape:vs
                                                 dataType:MPSDataTypeInt32];
        MPSGraphTensorData *td_chg =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mtl_changed
                                                    shape:s1
                                                 dataType:MPSDataTypeInt32];

        st->feeds[0] = @{t_in : td_s0, t_src : td_src, t_dst : td_dst};
        st->results[0] = @{c : td_s1, chg : td_chg};
        st->feeds[1] = @{t_in : td_s1, t_src : td_src, t_dst : td_dst};
        st->results[1] = @{c : td_s0, chg : td_chg};

        NSDictionary<MPSGraphTensor *, MPSGraphShapedType *> *fshapes = @{
            t_in : [[MPSGraphShapedType alloc] initWithShape:vs
                                                    dataType:MPSDataTypeInt32],
            t_src : [[MPSGraphShapedType alloc] initWithShape:es
                                                     dataType:MPSDataTypeInt32],
            t_dst : [[MPSGraphShapedType alloc] initWithShape:es
                                                     dataType:MPSDataTypeInt32],
        };
        return compile_mpsg_variants(st, g, fshapes, @[ c, chg ], 2);
    } @catch (NSException *ex) {
        (void)ex;
        return BM_ERR_UNSUPPORTED;
    }
}

static bm_status encode_mpsg_slot(const gvs_state *st, gvs_cand_type ct,
                                  int slot, int use_event)
{
    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_gvs_q];
        if (mcb == nil) {
            return BM_ERR_METAL;
        }
        if (ct == GC_MPSG_L1) {
            [st->mpsg encodeToCommandBuffer:mcb
                                      feeds:st->feeds[slot]
                           targetOperations:nil
                          resultsDictionary:st->results[slot]
                        executionDescriptor:st->ed_l1];
        } else if (ct == GC_MPSG_L0) {
            [st->mpsg encodeToCommandBuffer:mcb
                                      feeds:st->feeds[slot]
                           targetOperations:nil
                          resultsDictionary:st->results[slot]
                        executionDescriptor:st->ed_l0];
        } else if (ct == GC_MPSG_EX_L1) {
            [st->ex_l1 encodeToCommandBuffer:mcb
                                 inputsArray:st->ex_l1_in[slot]
                                resultsArray:st->ex_l1_out[slot]
                         executionDescriptor:nil];
        } else {
            [st->ex_l0 encodeToCommandBuffer:mcb
                                 inputsArray:st->ex_l0_in[slot]
                                resultsArray:st->ex_l0_out[slot]
                         executionDescriptor:nil];
        }
        return wait_cb(mcb.commandBuffer, use_event);
    }
}

// ---------------------------------------------------------------------------
// Optimized CPU / 10-Core Apple GCD Baselines
// ---------------------------------------------------------------------------

static void run_acc_spmv_bfs(const gvs_state *st, int32_t *dist)
{
    const uint32_t v = st->desc.n_vertices;
    float *cur = st->pr_buf_a;
    float *nxt = st->pr_buf_b;
    for (uint32_t u = 0u; u < v; u++) {
        dist[u] = BM_GRAPH_DIST_INF;
        cur[u] = 0.0f;
    }
    dist[st->source] = 0;
    cur[st->source] = 1.0f;
    int32_t depth = 0;
    for (;;) {
        DenseVector_Float X = {.count = (int)v, .data = cur};
        DenseVector_Float Y = {.count = (int)v, .data = nxt};
        SparseMultiply(1.0f, st->solve_mat, X, Y);
        uint32_t found = 0u;
        const int32_t nd = depth + 1;
        for (uint32_t u = 0u; u < v; u++) {
            if (nxt[u] > 0.0f && dist[u] == BM_GRAPH_DIST_INF) {
                dist[u] = nd;
                cur[u] = 1.0f;
                found++;
            } else {
                cur[u] = 0.0f;
            }
        }
        if (found == 0u) {
            break;
        }
        depth = nd;
    }
}

static void run_gcd_push_bfs(const gvs_state *st, int32_t *dist)
{
    const uint32_t v = st->desc.n_vertices;
    const uint32_t *rp = st->row_ptr;
    const uint32_t *ci = st->col_idx;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    dispatch_apply(GVS_CPU_THREADS, q, ^(size_t tid) {
      uint32_t vs = (uint32_t)(((uint64_t)tid * v) / GVS_CPU_THREADS);
      uint32_t ve = (uint32_t)(((uint64_t)(tid + 1u) * v) / GVS_CPU_THREADS);
      for (uint32_t u = vs; u < ve; u++) {
          dist[u] = BM_GRAPH_DIST_INF;
      }
    });

    uint32_t *cur = st->cpu_q_a;
    uint32_t *nxt = st->cpu_q_b;
    dist[st->source] = 0;
    cur[0] = st->source;
    uint32_t cur_n = 1u;
    int32_t depth = 0;
    _Atomic int32_t *adist = (_Atomic int32_t *)dist;

    while (cur_n > 0u) {
        const int32_t nd = depth + 1;
        __block _Atomic uint32_t next_n = 0u;
        const uint32_t fsz = cur_n;
        const uint32_t *fcur = cur;
        uint32_t *fnxt = nxt;
        if (fsz < 64u) {
            uint32_t cnt = 0u;
            for (uint32_t i = 0u; i < fsz; i++) {
                uint32_t u = fcur[i];
                for (uint32_t p = rp[u]; p < rp[u + 1u]; p++) {
                    uint32_t w = ci[p];
                    if (dist[w] == BM_GRAPH_DIST_INF) {
                        dist[w] = nd;
                        fnxt[cnt++] = w;
                    }
                }
            }
            cur_n = cnt;
        } else {
            dispatch_apply(GVS_CPU_THREADS, q, ^(size_t tid) {
              uint32_t s =
                  (uint32_t)(((uint64_t)tid * fsz) / GVS_CPU_THREADS);
              uint32_t e =
                  (uint32_t)(((uint64_t)(tid + 1u) * fsz) / GVS_CPU_THREADS);
              uint32_t stg[64];
              uint32_t sn = 0u;
              for (uint32_t i = s; i < e; i++) {
                  uint32_t u = fcur[i];
                  for (uint32_t p = rp[u]; p < rp[u + 1u]; p++) {
                      uint32_t w = ci[p];
                      if (atomic_load_explicit(&adist[w],
                                               memory_order_relaxed) ==
                          BM_GRAPH_DIST_INF) {
                          int32_t exp = BM_GRAPH_DIST_INF;
                          if (atomic_compare_exchange_strong_explicit(
                                  &adist[w], &exp, nd, memory_order_relaxed,
                                  memory_order_relaxed)) {
                              stg[sn++] = w;
                              if (sn == 64u) {
                                  uint32_t off = atomic_fetch_add_explicit(
                                      &next_n, sn, memory_order_relaxed);
                                  memcpy(fnxt + off, stg,
                                         (size_t)sn * sizeof(uint32_t));
                                  sn = 0u;
                              }
                          }
                      }
                  }
              }
              if (sn > 0u) {
                  uint32_t off = atomic_fetch_add_explicit(
                      &next_n, sn, memory_order_relaxed);
                  memcpy(fnxt + off, stg, (size_t)sn * sizeof(uint32_t));
              }
            });
            cur_n = atomic_load_explicit(&next_n, memory_order_relaxed);
        }
        uint32_t *tmp = cur;
        cur = nxt;
        nxt = tmp;
        depth = nd;
    }
}

static void run_cpu_dijk_f32(gvs_state *st, float *dist)
{
    const uint32_t v = st->desc.n_vertices;
    const uint32_t *rp = st->row_ptr;
    const uint32_t *ci = st->col_idx;
    const float *wt = st->weights;
    for (uint32_t u = 0u; u < v; u++) {
        dist[u] = INFINITY;
    }
    dijk_item *heap = st->dijk_heap;
    size_t cap = st->dijk_cap;
    size_t sz = 0u;
    dist[st->source] = 0.0f;
    heap[sz++] = (dijk_item){0.0, st->source};

    while (sz > 0u) {
        dijk_item top = heap[0];
        sz--;
        if (sz > 0u) {
            dijk_item last = heap[sz];
            size_t idx = 0u;
            for (;;) {
                size_t c0 = (idx << 2) + 1u;
                if (c0 >= sz) {
                    break;
                }
                size_t best = c0;
                for (size_t k = 1u; k < 4u && c0 + k < sz; k++) {
                    if (heap[c0 + k].d < heap[best].d) {
                        best = c0 + k;
                    }
                }
                if (last.d <= heap[best].d) {
                    break;
                }
                heap[idx] = heap[best];
                idx = best;
            }
            heap[idx] = last;
        }
        float du = (float)top.d;
        uint32_t u = top.u;
        if (du > dist[u]) {
            continue;
        }
        for (uint32_t p = rp[u]; p < rp[u + 1u]; p++) {
            uint32_t w = ci[p];
            float nd = du + wt[p];
            if (nd < dist[w]) {
                dist[w] = nd;
                if (sz == cap) {
                    size_t ncap = cap * 2u;
                    dijk_item *nh =
                        (dijk_item *)realloc(heap, ncap * sizeof(dijk_item));
                    if (!nh) {
                        return;
                    }
                    heap = nh;
                    cap = ncap;
                    st->dijk_heap = nh;
                    st->dijk_cap = ncap;
                }
                size_t idx = sz++;
                while (idx > 0u) {
                    size_t par = (idx - 1u) >> 2;
                    if (heap[par].d <= (double)nd) {
                        break;
                    }
                    heap[idx] = heap[par];
                    idx = par;
                }
                heap[idx] = (dijk_item){(double)nd, w};
            }
        }
    }
}

static void run_gcd_bf_sssp(const gvs_state *st, float *dist)
{
    const uint32_t v = st->desc.n_vertices;
    const uint32_t *rp = st->row_ptr;
    const uint32_t *ci = st->col_idx;
    const float *wt = st->weights;
    const uint32_t nw = (v + 31u) >> 5;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    for (uint32_t u = 0u; u < v; u++) {
        dist[u] = INFINITY;
    }
    memset(st->cpu_in_next, 0, (size_t)nw * sizeof(uint32_t));
    dist[st->source] = 0.0f;
    uint32_t *cur = st->cpu_q_a;
    uint32_t *nxt = st->cpu_q_b;
    cur[0] = st->source;
    uint32_t cur_n = 1u;
    _Atomic uint32_t *adist = (_Atomic uint32_t *)dist;
    _Atomic uint32_t *amask = (_Atomic uint32_t *)st->cpu_in_next;

    while (cur_n > 0u) {
        __block _Atomic uint32_t next_n = 0u;
        const uint32_t fsz = cur_n;
        const uint32_t *fcur = cur;
        uint32_t *fnxt = nxt;
        dispatch_apply(GVS_CPU_THREADS, q, ^(size_t tid) {
          uint32_t s = (uint32_t)(((uint64_t)tid * fsz) / GVS_CPU_THREADS);
          uint32_t e =
              (uint32_t)(((uint64_t)(tid + 1u) * fsz) / GVS_CPU_THREADS);
          uint32_t stg[64];
          uint32_t sn = 0u;
          for (uint32_t i = s; i < e; i++) {
              uint32_t u = fcur[i];
              float du = u32_f32(
                  atomic_load_explicit(&adist[u], memory_order_relaxed));
              for (uint32_t p = rp[u]; p < rp[u + 1u]; p++) {
                  uint32_t w = ci[p];
                  float nd = du + wt[p];
                  uint32_t nb = f32_bits(nd);
                  uint32_t old =
                      atomic_load_explicit(&adist[w], memory_order_relaxed);
                  int improved = 0;
                  while (nb < old) {
                      if (atomic_compare_exchange_weak_explicit(
                              &adist[w], &old, nb, memory_order_relaxed,
                              memory_order_relaxed)) {
                          improved = 1;
                          break;
                      }
                  }
                  if (improved) {
                      uint32_t bit = 1u << (w & 31u);
                      if ((atomic_fetch_or_explicit(&amask[w >> 5], bit,
                                                    memory_order_relaxed) &
                           bit) == 0u) {
                          stg[sn++] = w;
                          if (sn == 64u) {
                              uint32_t off = atomic_fetch_add_explicit(
                                  &next_n, sn, memory_order_relaxed);
                              memcpy(fnxt + off, stg,
                                     (size_t)sn * sizeof(uint32_t));
                              sn = 0u;
                          }
                      }
                  }
              }
          }
          if (sn > 0u) {
              uint32_t off = atomic_fetch_add_explicit(&next_n, sn,
                                                       memory_order_relaxed);
              memcpy(fnxt + off, stg, (size_t)sn * sizeof(uint32_t));
          }
        });
        cur_n = atomic_load_explicit(&next_n, memory_order_relaxed);
        // Clear bitset for newly added vertices
        for (uint32_t i = 0u; i < cur_n; i++) {
            uint32_t w = nxt[i];
            st->cpu_in_next[w >> 5] = 0u;
        }
        uint32_t *tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
}

static void run_gcd_uf_cc(const gvs_state *st, uint32_t *comp)
{
    const uint32_t v = st->desc.n_vertices;
    const uint32_t *rp = st->row_ptr;
    const uint32_t *ci = st->col_idx;
    _Atomic uint32_t *ac = (_Atomic uint32_t *)comp;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    dispatch_apply(GVS_CPU_THREADS, q, ^(size_t tid) {
      uint32_t vs = (uint32_t)(((uint64_t)tid * v) / GVS_CPU_THREADS);
      uint32_t ve = (uint32_t)(((uint64_t)(tid + 1u) * v) / GVS_CPU_THREADS);
      for (uint32_t u = vs; u < ve; u++) {
          comp[u] = u;
      }
    });

    dispatch_apply(GVS_CPU_THREADS, q, ^(size_t tid) {
      uint32_t vs = (uint32_t)(((uint64_t)tid * v) / GVS_CPU_THREADS);
      uint32_t ve = (uint32_t)(((uint64_t)(tid + 1u) * v) / GVS_CPU_THREADS);
      for (uint32_t u = vs; u < ve; u++) {
          for (uint32_t p = rp[u]; p < rp[u + 1u]; p++) {
              uint32_t w = ci[p];
              if (w == u) {
                  continue;
              }
              uint32_t p1 = atomic_load_explicit(&ac[u], memory_order_relaxed);
              uint32_t p2 = atomic_load_explicit(&ac[w], memory_order_relaxed);
              while (p1 != p2) {
                  uint32_t hi = p1 > p2 ? p1 : p2;
                  uint32_t lo = p1 > p2 ? p2 : p1;
                  uint32_t ph =
                      atomic_load_explicit(&ac[hi], memory_order_relaxed);
                  if (ph == lo) {
                      break;
                  }
                  if (ph == hi) {
                      uint32_t exp = hi;
                      if (atomic_compare_exchange_weak_explicit(
                              &ac[hi], &exp, lo, memory_order_relaxed,
                              memory_order_relaxed)) {
                          break;
                      }
                  }
                  p1 = atomic_load_explicit(&ac[p1], memory_order_relaxed);
                  p2 = atomic_load_explicit(&ac[p2], memory_order_relaxed);
              }
          }
      }
    });

    dispatch_apply(GVS_CPU_THREADS, q, ^(size_t tid) {
      uint32_t vs = (uint32_t)(((uint64_t)tid * v) / GVS_CPU_THREADS);
      uint32_t ve = (uint32_t)(((uint64_t)(tid + 1u) * v) / GVS_CPU_THREADS);
      for (uint32_t u = vs; u < ve; u++) {
          uint32_t r = atomic_load_explicit(&ac[u], memory_order_relaxed);
          uint32_t nr = atomic_load_explicit(&ac[r], memory_order_relaxed);
          while (nr != r) {
              r = nr;
              nr = atomic_load_explicit(&ac[r], memory_order_relaxed);
          }
          atomic_store_explicit(&ac[u], r, memory_order_relaxed);
      }
    });
}

static uint64_t run_gcd_dag_tc(const gvs_state *st, int use_bsearch)
{
    const gvs_dag *d = &st->dag;
    const uint32_t m = d->m;
    if (m == 0u) {
        return 0ull;
    }
    __block _Atomic uint32_t claim = 0u;
    uint64_t partials[GVS_CPU_THREADS];
    memset(partials, 0, sizeof partials);
    uint64_t *pp = partials;
    const uint32_t chunk = (m >= 8192u) ? 512u : 64u;
    dispatch_apply(GVS_CPU_THREADS,
                   dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t tid) {
                     uint64_t sum = 0ull;
                     for (;;) {
                         uint32_t s = atomic_fetch_add_explicit(
                             &claim, chunk, memory_order_relaxed);
                         if (s >= m) {
                             break;
                         }
                         uint32_t e = s + chunk;
                         if (e > m) {
                             e = m;
                         }
                         sum += use_bsearch ? dag_bsearch_range(d, s, e)
                                            : dag_merge_range(d, s, e);
                     }
                     pp[tid] = sum;
                   });
    uint64_t tot = 0ull;
    for (uint32_t t = 0u; t < GVS_CPU_THREADS; t++) {
        tot += partials[t];
    }
    return tot;
}

// ---------------------------------------------------------------------------
// Single-Call Execution & 100%-Vertex Verification
// ---------------------------------------------------------------------------

static bm_status run_base_once(gvs_state *st, int ci, int use_event)
{
    const gvs_cand_type ct = st->cands[ci];
    const uint32_t v = st->desc.n_vertices;

    switch (ct) {
    case GC_ACC_SOLVE_PR:
        run_acc_pagerank(st, 0, (float *)st->gpu_out[VS_BASE].contents);
        return BM_OK;
    case GC_ACC_BLAS_PR:
        run_acc_pagerank(st, 1, (float *)st->gpu_out[VS_BASE].contents);
        return BM_OK;
    case GC_MPSG_L1:
    case GC_MPSG_L0:
    case GC_MPSG_EX_L1:
    case GC_MPSG_EX_L0:
        if (st->kind == GVS_GPU_PR_F32 || st->kind == GVS_HETERO_PR_F32) {
            return encode_mpsg_slot(st, ct, 0, use_event);
        }
        if (st->kind == GVS_GPU_SSSP_F32) {
            float *d0 = (float *)st->mtl_state[0].contents;
            for (uint32_t u = 0u; u < v; u++) {
                d0[u] = INFINITY;
            }
            d0[st->source] = 0.0f;
            int slot = 0;
            const uint32_t max_batches = (v + st->mpsg_batch_steps - 1u) /
                                             st->mpsg_batch_steps +
                                         2u;
            for (uint32_t b = 0u; b < max_batches; b++) {
                bm_status rc = encode_mpsg_slot(st, ct, slot, use_event);
                if (rc != BM_OK) {
                    return rc;
                }
                slot ^= 1;
                float chg = *(const float *)st->mtl_changed.contents;
                if (chg == 0.0f) {
                    break;
                }
            }
            if (slot != 0) {
                memcpy(st->mtl_state[0].contents, st->mtl_state[1].contents,
                       (size_t)v * sizeof(float));
            }
            return BM_OK;
        }
        if (st->kind == GVS_GPU_CC) {
            int32_t *c0 = (int32_t *)st->mtl_state[0].contents;
            for (uint32_t u = 0u; u < v; u++) {
                c0[u] = (int32_t)u;
            }
            int slot = 0;
            for (uint32_t b = 0u; b < 64u; b++) {
                bm_status rc = encode_mpsg_slot(st, ct, slot, use_event);
                if (rc != BM_OK) {
                    return rc;
                }
                slot ^= 1;
                int32_t chg = *(const int32_t *)st->mtl_changed.contents;
                if (chg == 0) {
                    break;
                }
            }
            if (slot != 0) {
                memcpy(st->mtl_state[0].contents, st->mtl_state[1].contents,
                       (size_t)v * sizeof(int32_t));
            }
            return BM_OK;
        }
        return BM_ERR_UNSUPPORTED;
    case GC_ACC_SPMV_BFS:
        run_acc_spmv_bfs(st, st->bfs_out[VS_BASE]);
        return BM_OK;
    case GC_GCD_PUSH_BFS:
        run_gcd_push_bfs(st, st->bfs_out[VS_BASE]);
        return BM_OK;
    case GC_CPU_QUEUE_BFS:
        ref_bfs(v, st->row_ptr, st->col_idx, st->source, st->bfs_out[VS_BASE],
                st->cpu_q_a);
        return BM_OK;
    case GC_GCD_BF_SSSP:
        run_gcd_bf_sssp(st, (float *)st->gpu_out[VS_BASE].contents);
        return BM_OK;
    case GC_CPU_DIJK_SSSP:
        run_cpu_dijk_f32(st, (float *)st->gpu_out[VS_BASE].contents);
        return BM_OK;
    case GC_GCD_UF_CC:
        run_gcd_uf_cc(st, (uint32_t *)st->gpu_out[VS_BASE].contents);
        return BM_OK;
    case GC_CPU_UF_CC:
        ref_cc(v, st->row_ptr, st->col_idx,
               (uint32_t *)st->gpu_out[VS_BASE].contents);
        return BM_OK;
    case GC_GCD_DAG_MERGE:
        st->tc_out[VS_BASE] = run_gcd_dag_tc(st, 0);
        return BM_OK;
    case GC_GCD_DAG_BSEARCH:
        st->tc_out[VS_BASE] = run_gcd_dag_tc(st, 1);
        return BM_OK;
    case GC_CPU_DAG_MERGE:
        st->tc_out[VS_BASE] = dag_merge_range(&st->dag, 0u, st->dag.m);
        return BM_OK;
    }
    return BM_ERR_UNSUPPORTED;
}

static bm_status run_ours_once(gvs_state *st)
{
    switch (st->kind) {
    case GVS_GPU_PR_F32:
    case GVS_HETERO_PR_F32: {
        bm_graph_pagerank_params p = {
            .dtype = BM_GRAPH_F32,
            .damping = GVS_PR_DAMPING,
            .tol = 0.0,
            .max_iters = GVS_PR_ITERS,
            .flags = BM_GRAPH_PR_FIXED_ITERS,
            .batch_k = GVS_PR_ITERS,
        };
        return bm_gpu_graph_pagerank(
            st->gpu_g, (__bridge void *)st->gpu_out[VS_OURS], &p, NULL);
    }
    case GVS_CPU_BFS:
        return bm_cpu_graph_bfs(st->cpu_g, st->source, st->bfs_out[VS_OURS],
                                NULL, NULL, NULL);
    case GVS_GPU_SSSP_F32: {
        bm_graph_sssp_params p = {.delta = 0.0f, .max_iters = 0u, .batch_k = 0u};
        return bm_gpu_graph_sssp(st->gpu_g, st->source,
                                 (__bridge void *)st->gpu_out[VS_OURS], &p,
                                 NULL);
    }
    case GVS_GPU_CC:
        return bm_gpu_graph_cc(st->gpu_g, (__bridge void *)st->gpu_out[VS_OURS],
                               NULL);
    case GVS_HETERO_TRIANGLES: {
        bm_status rc = bm_gpu_graph_triangles(
            st->gpu_g, (__bridge void *)st->gpu_out[VS_OURS], NULL);
        if (rc == BM_OK) {
            st->tc_out[VS_OURS] =
                *(const uint64_t *)st->gpu_out[VS_OURS].contents;
        }
        return rc;
    }
    }
    return BM_ERR_UNSUPPORTED;
}

static void zero_side_output(gvs_state *st, int side)
{
    const uint32_t v = st->desc.n_vertices;
    switch (st->kind) {
    case GVS_GPU_PR_F32:
    case GVS_HETERO_PR_F32:
    case GVS_GPU_SSSP_F32:
        memset(st->gpu_out[side].contents, 0, (size_t)v * sizeof(float));
        break;
    case GVS_CPU_BFS:
        memset(st->bfs_out[side], 0, (size_t)v * sizeof(int32_t));
        break;
    case GVS_GPU_CC:
        memset(st->gpu_out[side].contents, 0, (size_t)v * sizeof(uint32_t));
        break;
    case GVS_HETERO_TRIANGLES:
        st->tc_out[side] = 0ull;
        if (st->gpu_out[side] != nil) {
            *(uint64_t *)st->gpu_out[side].contents = 0ull;
        }
        break;
    }
}

static void verify_side(const gvs_state *st, int side, int *pass_out, char *txt,
                        size_t txt_sz)
{
    const uint32_t v = st->desc.n_vertices;
    switch (st->kind) {
    case GVS_GPU_PR_F32:
    case GVS_HETERO_PR_F32: {
        const float *got = (const float *)st->gpu_out[side].contents;
        size_t bad = 0u;
        double max_abs = 0.0;
        double l1_err = 0.0;
        double sum_got = 0.0;
        for (uint32_t u = 0u; u < v; u++) {
            float gf = got[u];
            double g = (double)gf;
            double r = st->ref_f64[u];
            double err = fabs(g - r);
            double tol = 2e-5 * fabs(r) + 1e-6;
            if (!isfinite(gf) || err > tol) {
                bad++;
            }
            if (isfinite(err)) {
                l1_err += err;
                if (err > max_abs) {
                    max_abs = err;
                }
            }
            if (isfinite(g)) {
                sum_got += g;
            }
        }
        if (!isfinite(sum_got) || fabs(sum_got - 1.0) > 2e-3) {
            bad++;
        }
        *pass_out = (bad == 0u) ? 1 : 0;
        if (bad == 0u) {
            snprintf(txt, txt_sz,
                     "ok %u/%u max_err=%.2e l1=%.2e sum=%.6f", v, v, max_abs,
                     l1_err, sum_got);
        } else {
            snprintf(txt, txt_sz,
                     "FAIL %zu/%u bad max_err=%.2e l1=%.2e sum=%.6f", bad, v,
                     max_abs, l1_err, sum_got);
        }
        return;
    }
    case GVS_CPU_BFS: {
        const int32_t *got = st->bfs_out[side];
        size_t bad = 0u;
        uint32_t reached = 0u;
        for (uint32_t u = 0u; u < v; u++) {
            if (got[u] != st->ref_bfs[u]) {
                bad++;
            }
            if (got[u] != BM_GRAPH_DIST_INF) {
                reached++;
            }
        }
        *pass_out = (bad == 0u) ? 1 : 0;
        if (bad == 0u) {
            snprintf(txt, txt_sz, "ok %u/%u exact (visited=%u)", v, v, reached);
        } else {
            snprintf(txt, txt_sz, "FAIL %zu/%u dist mismatches", bad, v);
        }
        return;
    }
    case GVS_GPU_SSSP_F32: {
        const float *got = (const float *)st->gpu_out[side].contents;
        size_t bad = 0u;
        double max_rel = 0.0;
        uint32_t reached = 0u;
        for (uint32_t u = 0u; u < v; u++) {
            float gf = got[u];
            double r = st->ref_f64[u];
            if (isinf(r)) {
                if (!(isinf(gf) && gf > 0.0f)) {
                    bad++;
                }
            } else {
                reached++;
                double g = (double)gf;
                double err = fabs(g - r);
                double tol = 1e-4 * fabs(r) + 1e-5;
                if (!isfinite(gf) || err > tol) {
                    bad++;
                }
                double rel = r > 0.0 ? (err / r) : err;
                if (isfinite(rel) && rel > max_rel) {
                    max_rel = rel;
                }
            }
        }
        *pass_out = (bad == 0u) ? 1 : 0;
        if (bad == 0u) {
            snprintf(txt, txt_sz, "ok %u/%u max_rel=%.2e (reached=%u)", v, v,
                     max_rel, reached);
        } else {
            snprintf(txt, txt_sz, "FAIL %zu/%u bad max_rel=%.2e", bad, v,
                     max_rel);
        }
        return;
    }
    case GVS_GPU_CC: {
        const uint32_t *got = (const uint32_t *)st->gpu_out[side].contents;
        size_t bad = 0u;
        uint32_t comps = 0u;
        for (uint32_t u = 0u; u < v; u++) {
            if (got[u] != st->ref_u32[u]) {
                bad++;
            }
            if (got[u] == u) {
                comps++;
            }
        }
        *pass_out = (bad == 0u) ? 1 : 0;
        if (bad == 0u) {
            snprintf(txt, txt_sz, "ok %u/%u exact (comps=%u)", v, v, comps);
        } else {
            snprintf(txt, txt_sz, "FAIL %zu/%u label mismatches", bad, v);
        }
        return;
    }
    case GVS_HETERO_TRIANGLES: {
        uint64_t got = st->tc_out[side];
        if (side == VS_OURS && st->gpu_out[VS_OURS] != nil) {
            uint64_t buf_val = *(const uint64_t *)st->gpu_out[VS_OURS].contents;
            if (buf_val != got) {
                got = buf_val;
            }
        }
        int ok = (got == st->ref_tc);
        *pass_out = ok;
        if (ok) {
            snprintf(txt, txt_sz, "ok exact triangles=%llu",
                     (unsigned long long)got);
        } else {
            snprintf(txt, txt_sz, "FAIL got=%llu want=%llu",
                     (unsigned long long)got, (unsigned long long)st->ref_tc);
        }
        return;
    }
    }
}

static bm_status trial_base_cand(gvs_state *st, int ci, int use_event,
                                 double first_ns, double *median_ns)
{
    double samples[GVS_TRIAL_SAMPLES];
    // Brief warm-up (skip extra warm-up if first call was already slow >100ms)
    if (first_ns < 1e8) {
        uint64_t w0 = bm_cpu_now_ns();
        for (int w = 0; w < 4; w++) {
            bm_status rc = run_base_once(st, ci, use_event);
            if (rc != BM_OK) {
                return rc;
            }
            if (bm_cpu_now_ns() - w0 >= GVS_TRIAL_WARM_NS) {
                break;
            }
        }
    }
    int n_samp = (first_ns > 2e8) ? 3 : GVS_TRIAL_SAMPLES;
    for (int i = 0; i < n_samp; i++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc = run_base_once(st, ci, use_event);
        uint64_t dt = bm_cpu_now_ns() - t0;
        if (rc != BM_OK) {
            return rc;
        }
        samples[i] = (double)dt;
    }
    qsort(samples, (size_t)n_samp, sizeof(double), cmp_double);
    *median_ns = samples[n_samp / 2];
    return BM_OK;
}

static bm_status gvs_sample(void *state, int side, uint32_t calls, uint64_t *ns)
{
    gvs_state *st = (gvs_state *)state;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status rc =
            (side == VS_OURS)
                ? run_ours_once(st)
                : run_base_once(st, st->base_idx, st->base_use_event);
        if (rc != BM_OK) {
            return rc;
        }
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Entry Point: vs_graph_prepare
// ---------------------------------------------------------------------------

bm_status vs_graph_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size)
{
    if (request == NULL || pair == NULL || request->name == NULL) {
        return BM_ERR_ARG;
    }
    memset(pair, 0, sizeof *pair);

    gvs_kind kind;
    if (strcmp(request->name, "gpu.graph.pagerank.f32") == 0) {
        kind = GVS_GPU_PR_F32;
    } else if (strcmp(request->name, "graph.hetero.pagerank.f32") == 0) {
        kind = GVS_HETERO_PR_F32;
    } else if (strcmp(request->name, "cpu.graph.bfs") == 0) {
        kind = GVS_CPU_BFS;
    } else if (strcmp(request->name, "gpu.graph.sssp.f32") == 0) {
        kind = GVS_GPU_SSSP_F32;
    } else if (strcmp(request->name, "gpu.graph.cc") == 0) {
        kind = GVS_GPU_CC;
    } else if (strcmp(request->name, "graph.hetero.triangles") == 0) {
        kind = GVS_HETERO_TRIANGLES;
    } else {
        snprintf(message, message_size, "unknown graph vs case: %s",
                 request->name);
        return BM_ERR_ARG;
    }

    const int need_metal = (kind != GVS_CPU_BFS);
    if (need_metal) {
        bm_status mrc = gvs_open_metal(message, message_size);
        if (mrc != BM_OK) {
            return mrc;
        }
    }

    gvs_state *st = (gvs_state *)calloc(1u, sizeof(gvs_state));
    if (st == NULL) {
        snprintf(message, message_size, "out of memory for graph state");
        return BM_ERR_MEMORY;
    }
    st->kind = kind;
    st->corrupt = request->corrupt;
    st->ours_is_gpu = need_metal;

    @autoreleasepool {
        // 1. Build deterministic graph strictly outside timing
        const int weighted = (kind == GVS_GPU_SSSP_F32);
        const int tetra = (kind == GVS_HETERO_TRIANGLES);
        const uint64_t seed = 102ull ^ ((uint64_t)kind * 0x9e3779b97f4a7c15ull);
        bm_status rc = BM_OK;
        if (request->dim_count == 3) {
            rc = build_grid3d_graph((uint32_t)request->dims[0],
                                    (uint32_t)request->dims[1],
                                    (uint32_t)request->dims[2], tetra, weighted,
                                    seed, &st->desc, &st->row_ptr, &st->col_idx,
                                    &st->weights, &st->source);
        } else if (request->dim_count == 2) {
            rc = build_rmat_graph((uint32_t)request->dims[0],
                                  (uint32_t)request->dims[1], weighted, seed,
                                  &st->desc, &st->row_ptr, &st->col_idx,
                                  &st->weights, &st->source);
        } else if (request->dim_count == 1) {
            rc = build_rmat_graph((uint32_t)request->dims[0], 16u, weighted,
                                  seed, &st->desc, &st->row_ptr, &st->col_idx,
                                  &st->weights, &st->source);
        } else {
            snprintf(message, message_size,
                     "%s expects V, VxAvgDeg, or NxMxK size", request->name);
            gvs_release(st);
            return BM_ERR_ARG;
        }
        if (rc != BM_OK) {
            snprintf(message, message_size,
                     "%s failed to build graph (status %d)", request->name,
                     (int)rc);
            gvs_release(st);
            return rc;
        }

        const uint32_t v = st->desc.n_vertices;
        const uint32_t e = st->desc.n_edges;

        // 2. Allocate per-side outputs, scratch, and baremetal engines
        if (kind == GVS_CPU_BFS) {
            st->bfs_out[0] = (int32_t *)calloc((size_t)v, sizeof(int32_t));
            st->bfs_out[1] = (int32_t *)calloc((size_t)v, sizeof(int32_t));
            st->ref_bfs = (int32_t *)calloc((size_t)v, sizeof(int32_t));
            st->cpu_q_a = (uint32_t *)malloc((size_t)v * sizeof(uint32_t));
            st->cpu_q_b = (uint32_t *)malloc((size_t)v * sizeof(uint32_t));
            if (!st->bfs_out[0] || !st->bfs_out[1] || !st->ref_bfs ||
                !st->cpu_q_a || !st->cpu_q_b) {
                gvs_release(st);
                return BM_ERR_MEMORY;
            }
            rc = bm_cpu_graph_create(&st->desc, st->row_ptr, st->col_idx, NULL,
                                     0u, &st->cpu_g);
            if (rc != BM_OK) {
                gvs_release(st);
                return rc;
            }
            ref_bfs(v, st->row_ptr, st->col_idx, st->source, st->ref_bfs,
                    st->cpu_q_a);
            if (build_acc_spmv_bfs(st) == BM_OK) {
                st->cands[st->cand_count] = GC_ACC_SPMV_BFS;
                st->cand_names[st->cand_count++] = "acc.spmv";
            }
            st->cands[st->cand_count] = GC_GCD_PUSH_BFS;
            st->cand_names[st->cand_count++] = "gcd.10t";
            st->cands[st->cand_count] = GC_CPU_QUEUE_BFS;
            st->cand_names[st->cand_count++] = "cpu.1t";
            pair->bytes = (double)e * 8.0 + (double)v * 8.0;
            pair->flops = (double)e;
        } else {
            const bm_graph_mode mode =
                (kind == GVS_HETERO_PR_F32 || kind == GVS_HETERO_TRIANGLES)
                    ? BM_GRAPH_HETERO
                    : BM_GRAPH_GPU;
            char err[256] = "";
            rc = bm_gpu_graph_create((__bridge void *)g_gvs_dev,
                                     (__bridge void *)g_gvs_q, mode, &st->desc,
                                     st->row_ptr, st->col_idx, st->weights,
                                     &st->gpu_g, err, sizeof err);
            if (rc != BM_OK) {
                snprintf(message, message_size, "bm_gpu_graph_create: %s",
                         err[0] ? err : "failed");
                gvs_release(st);
                return rc;
            }

            size_t out_bytes =
                (kind == GVS_HETERO_TRIANGLES)
                    ? sizeof(uint64_t)
                    : ((size_t)v * sizeof(uint32_t));
            for (int s = 0; s < 2; s++) {
                st->gpu_out[s] = [g_gvs_dev
                    newBufferWithLength:out_bytes
                                options:MTLResourceStorageModeShared];
                if (st->gpu_out[s] == nil) {
                    gvs_release(st);
                    return BM_ERR_MEMORY;
                }
            }

            if (kind == GVS_GPU_PR_F32 || kind == GVS_HETERO_PR_F32) {
                st->ref_f64 = (double *)malloc((size_t)v * sizeof(double));
                if (!st->ref_f64) {
                    gvs_release(st);
                    return BM_ERR_MEMORY;
                }
                rc = ref_pagerank_f64(v, st->row_ptr, st->col_idx, GVS_PR_ITERS,
                                      GVS_PR_DAMPING, st->ref_f64);
                if (rc != BM_OK) {
                    gvs_release(st);
                    return rc;
                }
                rc = build_acc_pagerank(st);
                if (rc == BM_OK) {
                    st->cands[st->cand_count] = GC_ACC_SOLVE_PR;
                    st->cand_names[st->cand_count++] = "acc.solve";
                    if (st->blas_mat != NULL) {
                        st->cands[st->cand_count] = GC_ACC_BLAS_PR;
                        st->cand_names[st->cand_count++] = "acc.blas";
                    }
                }
                if (build_mpsg_pagerank(st) == BM_OK) {
                    st->cands[st->cand_count] = GC_MPSG_L1;
                    st->cand_names[st->cand_count++] = "mpsg.L1";
                    st->cands[st->cand_count] = GC_MPSG_L0;
                    st->cand_names[st->cand_count++] = "mpsg.L0";
                    if (st->ex_l1 != nil) {
                        st->cands[st->cand_count] = GC_MPSG_EX_L1;
                        st->cand_names[st->cand_count++] = "mpsg.exL1";
                    }
                    if (st->ex_l0 != nil) {
                        st->cands[st->cand_count] = GC_MPSG_EX_L0;
                        st->cand_names[st->cand_count++] = "mpsg.exL0";
                    }
                }
                pair->bytes = (double)GVS_PR_ITERS *
                              ((double)e * 8.0 + (double)v * 20.0);
                pair->flops =
                    (double)GVS_PR_ITERS * ((double)e + 6.0 * (double)v);
            } else if (kind == GVS_GPU_SSSP_F32) {
                st->ref_f64 = (double *)malloc((size_t)v * sizeof(double));
                st->cpu_q_a = (uint32_t *)malloc((size_t)v * sizeof(uint32_t));
                st->cpu_q_b = (uint32_t *)malloc((size_t)v * sizeof(uint32_t));
                st->cpu_in_next =
                    (uint32_t *)calloc(((size_t)v + 31u) >> 5, sizeof(uint32_t));
                st->dijk_cap = (size_t)e + (size_t)v + 16u;
                st->dijk_heap =
                    (dijk_item *)malloc(st->dijk_cap * sizeof(dijk_item));
                if (!st->ref_f64 || !st->cpu_q_a || !st->cpu_q_b ||
                    !st->cpu_in_next || !st->dijk_heap) {
                    gvs_release(st);
                    return BM_ERR_MEMORY;
                }
                rc = ref_dijkstra_f64(v, st->row_ptr, st->col_idx, st->weights,
                                      st->source, st->ref_f64);
                if (rc != BM_OK) {
                    gvs_release(st);
                    return rc;
                }
                if (build_mpsg_sssp(st) == BM_OK) {
                    st->cands[st->cand_count] = GC_MPSG_L1;
                    st->cand_names[st->cand_count++] = "mpsg.L1";
                    st->cands[st->cand_count] = GC_MPSG_L0;
                    st->cand_names[st->cand_count++] = "mpsg.L0";
                    if (st->ex_l1 != nil) {
                        st->cands[st->cand_count] = GC_MPSG_EX_L1;
                        st->cand_names[st->cand_count++] = "mpsg.exL1";
                    }
                    if (st->ex_l0 != nil) {
                        st->cands[st->cand_count] = GC_MPSG_EX_L0;
                        st->cand_names[st->cand_count++] = "mpsg.exL0";
                    }
                }
                st->cands[st->cand_count] = GC_GCD_BF_SSSP;
                st->cand_names[st->cand_count++] = "gcd.10t";
                st->cands[st->cand_count] = GC_CPU_DIJK_SSSP;
                st->cand_names[st->cand_count++] = "cpu.dijk";
                pair->bytes = (double)e * 12.0 + (double)v * 8.0;
                pair->flops = (double)e * 2.0;
            } else if (kind == GVS_GPU_CC) {
                st->ref_u32 = (uint32_t *)malloc((size_t)v * sizeof(uint32_t));
                if (!st->ref_u32) {
                    gvs_release(st);
                    return BM_ERR_MEMORY;
                }
                ref_cc(v, st->row_ptr, st->col_idx, st->ref_u32);
                if (build_mpsg_cc(st) == BM_OK) {
                    st->cands[st->cand_count] = GC_MPSG_L1;
                    st->cand_names[st->cand_count++] = "mpsg.L1";
                    st->cands[st->cand_count] = GC_MPSG_L0;
                    st->cand_names[st->cand_count++] = "mpsg.L0";
                    if (st->ex_l1 != nil) {
                        st->cands[st->cand_count] = GC_MPSG_EX_L1;
                        st->cand_names[st->cand_count++] = "mpsg.exL1";
                    }
                    if (st->ex_l0 != nil) {
                        st->cands[st->cand_count] = GC_MPSG_EX_L0;
                        st->cand_names[st->cand_count++] = "mpsg.exL0";
                    }
                }
                st->cands[st->cand_count] = GC_GCD_UF_CC;
                st->cand_names[st->cand_count++] = "gcd.10t";
                st->cands[st->cand_count] = GC_CPU_UF_CC;
                st->cand_names[st->cand_count++] = "cpu.uf";
                pair->bytes = (double)e * 8.0 + (double)v * 12.0;
                pair->flops = (double)e;
            } else {
                // GVS_HETERO_TRIANGLES: pre-build DAG on BOTH sides strictly
                // outside timing!
                rc = bm_gpu_graph_prepare_triangles(st->gpu_g);
                if (rc != BM_OK) {
                    gvs_release(st);
                    return rc;
                }
                rc = gvs_dag_build(v, st->row_ptr, st->col_idx, &st->dag);
                if (rc != BM_OK) {
                    gvs_release(st);
                    return rc;
                }
                st->ref_tc = dag_merge_range(&st->dag, 0u, st->dag.m);
                st->cands[st->cand_count] = GC_GCD_DAG_MERGE;
                st->cand_names[st->cand_count++] = "gcd.merge";
                st->cands[st->cand_count] = GC_GCD_DAG_BSEARCH;
                st->cand_names[st->cand_count++] = "gcd.bsearch";
                st->cands[st->cand_count] = GC_CPU_DAG_MERGE;
                st->cand_names[st->cand_count++] = "cpu.dag";

                // Ideal intersection work over the pre-built DAG
                uint64_t comps = 0ull;
                for (uint32_t p = 0u; p < st->dag.m; p++) {
                    uint32_t a = st->dag.src[p];
                    uint32_t b = st->dag.ci[p];
                    uint32_t la = st->dag.rp[a + 1u] - (p + 1u);
                    uint32_t lb = st->dag.rp[b + 1u] - st->dag.rp[b];
                    if (la > 0u && lb > 0u) {
                        comps += (uint64_t)la + (uint64_t)lb;
                    }
                }
                pair->bytes = (double)comps * 4.0 + (double)st->dag.m * 8.0;
                pair->flops = (double)comps;
            }
        }

        // 3. Verify & trial EVERY base candidate
        int best_ci = -1;
        int best_gpu_ci = -1;
        double best_shown = INFINITY;
        double best_gpu_shown = INFINITY;
        size_t used = 0u;
        int printed_any = 0;
        pair->trials[0] = '\0';

        for (int ci = 0; ci < st->cand_count; ci++) {
            int cpass = 0;
            char ctxt[sizeof pair->check[0]] = "";
            zero_side_output(st, VS_BASE);
            uint64_t vt0 = bm_cpu_now_ns();
            rc = run_base_once(st, ci, 0);
            double first_ns = (double)(bm_cpu_now_ns() - vt0);
            if (rc == BM_OK) {
                verify_side(st, VS_BASE, &cpass, ctxt, sizeof ctxt);
            }
            if (rc != BM_OK || !cpass) {
                continue;
            }
            double ns = INFINITY;
            if (trial_base_cand(st, ci, 0, first_ns, &ns) != BM_OK ||
                !isfinite(ns) || ns <= 0.0) {
                continue;
            }
            double sh = shown_4g(ns);
            if (used < sizeof pair->trials) {
                used += (size_t)snprintf(pair->trials + used,
                                         sizeof pair->trials - used,
                                         "%s%s=%.4g", printed_any ? " " : "",
                                         st->cand_names[ci], ns);
                printed_any = 1;
            }
            if (sh < best_shown) {
                best_shown = sh;
                best_ci = ci;
            }
            if (is_gpu_cand(st->cands[ci]) && sh < best_gpu_shown) {
                best_gpu_shown = sh;
                best_gpu_ci = ci;
            }
        }

        if (best_ci < 0) {
            gvs_release(st);
            snprintf(message, message_size,
                     "%s: no baseline candidate passed verification",
                     request->name);
            return BM_ERR_GPU;
        }

        // Symmetric MTLSharedEvent .ev trial on the winning GPU baseline
        st->base_idx = best_ci;
        st->base_use_event = 0;
        if (best_gpu_ci >= 0 && isfinite(best_gpu_shown)) {
            double ev_ns = INFINITY;
            if (trial_base_cand(st, best_gpu_ci, 1, best_gpu_shown, &ev_ns) ==
                    BM_OK &&
                isfinite(ev_ns) && ev_ns > 0.0) {
                char ev_tok[64];
                snprintf(ev_tok, sizeof ev_tok, "%s.ev",
                         st->cand_names[best_gpu_ci]);
                size_t need = strlen(ev_tok) + 18u;
                if (used + need < sizeof pair->trials) {
                    used += (size_t)snprintf(pair->trials + used,
                                             sizeof pair->trials - used,
                                             " %s=%.4g", ev_tok, ev_ns);
                    if (shown_4g(ev_ns) < best_shown) {
                        best_shown = shown_4g(ev_ns);
                        st->base_idx = best_gpu_ci;
                        st->base_use_event = 1;
                    }
                }
            }
        }

        if (st->base_use_event) {
            snprintf(pair->base_call, sizeof pair->base_call, "%s.ev",
                     st->cand_names[st->base_idx]);
        } else {
            snprintf(pair->base_call, sizeof pair->base_call, "%s",
                     st->cand_names[st->base_idx]);
        }

        // Final 100%-verified run of winning base candidate
        zero_side_output(st, VS_BASE);
        rc = run_base_once(st, st->base_idx, st->base_use_event);
        if (rc != BM_OK) {
            gvs_release(st);
            return rc;
        }
        verify_side(st, VS_BASE, &pair->check_pass[VS_BASE],
                    pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // 4. Warm & verify ours (pre-calibrate HETERO calls 0..3 strictly
        // outside timing so adaptive split is settled before timed blocks!)
        if (kind == GVS_HETERO_PR_F32 || kind == GVS_HETERO_TRIANGLES) {
            for (int w = 0; w < 4; w++) {
                rc = run_ours_once(st);
                if (rc != BM_OK) {
                    gvs_release(st);
                    return rc;
                }
            }
        }
        zero_side_output(st, VS_OURS);
        uint64_t ot0 = bm_cpu_now_ns();
        rc = run_ours_once(st);
        uint64_t ours_ns = bm_cpu_now_ns() - ot0;
        if (rc != BM_OK) {
            gvs_release(st);
            return rc;
        }
        verify_side(st, VS_OURS, &pair->check_pass[VS_OURS],
                    pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // 5. --corrupt ours / --corrupt base fault-injection gate
        if (st->corrupt == VS_OURS || st->corrupt == VS_BASE) {
            int cs = st->corrupt;
            if (kind == GVS_CPU_BFS) {
                st->bfs_out[cs][0] = INT32_MIN;
            } else if (kind == GVS_GPU_CC) {
                ((uint32_t *)st->gpu_out[cs].contents)[0] = UINT32_MAX;
            } else if (kind == GVS_HETERO_TRIANGLES) {
                st->tc_out[cs] ^= 1ull;
                if (cs == VS_OURS && st->gpu_out[VS_OURS] != nil) {
                    *(uint64_t *)st->gpu_out[VS_OURS].contents ^= 1ull;
                }
            } else {
                ((float *)st->gpu_out[cs].contents)[0] = NAN;
            }
            verify_side(st, cs, &pair->check_pass[cs], pair->check[cs],
                        sizeof pair->check[cs]);
        }

        // Choose calls per hot sample (~1 ms target per sample, min 1)
        uint32_t calls = 1u;
        if (ours_ns > 0ull && ours_ns < 500000ull) {
            calls = (uint32_t)(1000000ull / ours_ns);
            if (calls > 16u) {
                calls = 16u;
            }
            if (calls < 1u) {
                calls = 1u;
            }
        }
        st->calls = calls;
        pair->state = st;
        pair->sample = gvs_sample;
        pair->release = gvs_release;
        pair->calls = calls;
    }
    return BM_OK;
}
