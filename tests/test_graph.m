// SPDX-License-Identifier: Apache-2.0
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <baremetal/graph.h>

static int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: FAIL: %s\n", __FILE__, __LINE__, #cond);   \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static uint64_t sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// ---------------------------------------------------------------------------
// Test Graph Container & Generators
// ---------------------------------------------------------------------------

typedef struct test_csr {
    bm_graph_desc desc;
    uint32_t *rp;
    uint32_t *ci;
    float *wt;
} test_csr;

static void csr_free(test_csr *g)
{
    free(g->rp);
    free(g->ci);
    free(g->wt);
    memset(g, 0, sizeof *g);
}

typedef struct raw_edge {
    uint32_t u;
    uint32_t v;
    float w;
} raw_edge;

static int cmp_raw_edge(const void *a, const void *b)
{
    const raw_edge *ea = (const raw_edge *)a;
    const raw_edge *eb = (const raw_edge *)b;
    if (ea->u != eb->u) {
        return (ea->u > eb->u) - (ea->u < eb->u);
    }
    return (ea->v > eb->v) - (ea->v < eb->v);
}

static void csr_from_edges(uint32_t v, raw_edge *edges, size_t n_edges,
                           uint32_t flags, int has_weights, int dedup,
                           test_csr *out)
{
    memset(out, 0, sizeof *out);
    if (n_edges > 1u) {
        qsort(edges, n_edges, sizeof(raw_edge), cmp_raw_edge);
    }
    size_t final_e = n_edges;
    if (dedup && n_edges > 0u) {
        size_t w = 0u;
        for (size_t i = 0u; i < n_edges; i++) {
            if (edges[i].u == edges[i].v) {
                continue;
            }
            if (w > 0u && edges[i].u == edges[w - 1u].u &&
                edges[i].v == edges[w - 1u].v) {
                continue;
            }
            edges[w++] = edges[i];
        }
        final_e = w;
    }

    out->desc.n_vertices = v;
    out->desc.n_edges = (uint32_t)final_e;
    out->desc.flags = flags;
    out->desc.has_weights = has_weights;
    out->rp = calloc((size_t)v + 1u, sizeof(uint32_t));
    out->ci = malloc((final_e > 0u ? final_e : 1u) * sizeof(uint32_t));
    out->wt = has_weights
                  ? malloc((final_e > 0u ? final_e : 1u) * sizeof(float))
                  : NULL;

    for (size_t i = 0u; i < final_e; i++) {
        out->rp[edges[i].u + 1u]++;
    }
    for (uint32_t u = 0u; u < v; u++) {
        out->rp[u + 1u] += out->rp[u];
    }
    for (size_t i = 0u; i < final_e; i++) {
        out->ci[i] = edges[i].v;
        if (has_weights) {
            out->wt[i] = edges[i].w;
        }
    }
}

// Uniform random graph: `out_edges` random targets per vertex, no hubs, so the
// highest out-degree stays near `out_edges`.
static void make_er(uint32_t v, uint32_t out_edges, uint64_t seed, test_csr *out)
{
    const size_t cap = (size_t)v * out_edges + 8u;
    raw_edge *edges = malloc(2u * cap * sizeof(raw_edge));
    size_t ne = 0u;
    uint64_t rng = seed | 1ull;
    for (uint32_t u = 0u; u < v; u++) {
        for (uint32_t k = 0u; k < out_edges; k++) {
            uint32_t t = (uint32_t)(sm64(&rng) % v);
            if (t == u) {
                continue;
            }
            edges[ne++] = (raw_edge){u, t, 1.0f};
            edges[ne++] = (raw_edge){t, u, 1.0f};
        }
    }
    csr_from_edges(v, edges, ne, BM_GRAPH_UNDIRECTED | BM_GRAPH_SIMPLE, 0, 0,
                   out);
    free(edges);
}

static void make_rmat(uint32_t v, uint32_t avg_deg, uint64_t seed,
                      int has_weights, test_csr *out)
{
    uint32_t scale = 0u;
    while ((1u << scale) < v) {
        scale++;
    }
    size_t n_undir = ((size_t)v * avg_deg) / 2u;
    raw_edge *edges = malloc((2u * n_undir + 1u) * sizeof(raw_edge));
    size_t ne = 0u;
    uint64_t rng = seed | 1ull;
    for (size_t i = 0u; i < n_undir; i++) {
        uint32_t u = 0u, w = 0u;
        for (uint32_t b = 0u; b < scale; b++) {
            uint32_t r = (uint32_t)(sm64(&rng) & 0xffffu);
            // RMAT (0.57, 0.19, 0.19, 0.05) -> thresholds 37356, 49807, 62259
            uint32_t bit = 1u << (scale - 1u - b);
            if (r < 37356u) {
                // top-left
            } else if (r < 49807u) {
                w |= bit;
            } else if (r < 62259u) {
                u |= bit;
            } else {
                u |= bit;
                w |= bit;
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
        float wt = 0.1f + (float)(sm64(&rng) & 1023u) * (0.9f / 1023.0f);
        edges[ne++] = (raw_edge){u, w, wt};
        edges[ne++] = (raw_edge){w, u, wt};
    }
    csr_from_edges(v, edges, ne, BM_GRAPH_UNDIRECTED | BM_GRAPH_SIMPLE,
                   has_weights, 1, out);
    free(edges);
}

static void make_grid3d(uint32_t nx, uint32_t ny, uint32_t nz, int tet_mesh,
                        int has_weights, uint64_t seed, test_csr *out)
{
    const uint32_t v = nx * ny * nz;
    const size_t max_e = (size_t)v * (tet_mesh ? 14u : 6u);
    raw_edge *edges = malloc(max_e * sizeof(raw_edge));
    size_t ne = 0u;
    uint64_t rng = seed | 1ull;
    const int d6[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    const int d7[7][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 0},
                          {1, 0, 1}, {0, 1, 1}, {1, 1, 1}};
    const int nd = tet_mesh ? 7 : 3;
    for (uint32_t z = 0u; z < nz; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                uint32_t u = (z * ny + y) * nx + x;
                for (int d = 0; d < nd; d++) {
                    uint32_t tx = x + (uint32_t)(tet_mesh ? d7[d][0] : d6[d][0]);
                    uint32_t ty = y + (uint32_t)(tet_mesh ? d7[d][1] : d6[d][1]);
                    uint32_t tz = z + (uint32_t)(tet_mesh ? d7[d][2] : d6[d][2]);
                    if (tx < nx && ty < ny && tz < nz) {
                        uint32_t w = (tz * ny + ty) * nx + tx;
                        float wt =
                            0.1f + (float)(sm64(&rng) & 1023u) * (0.9f / 1023.0f);
                        edges[ne++] = (raw_edge){u, w, wt};
                        edges[ne++] = (raw_edge){w, u, wt};
                    }
                }
            }
        }
    }
    csr_from_edges(v, edges, ne, BM_GRAPH_UNDIRECTED | BM_GRAPH_SIMPLE,
                   has_weights, 1, out);
    free(edges);
}

static void make_clique(uint32_t n, int has_weights, test_csr *out)
{
    size_t ne = (size_t)n * (size_t)(n > 0u ? n - 1u : 0u);
    raw_edge *edges = malloc((ne > 0u ? ne : 1u) * sizeof(raw_edge));
    size_t k = 0u;
    for (uint32_t u = 0u; u < n; u++) {
        for (uint32_t w = 0u; w < n; w++) {
            if (u != w) {
                edges[k++] =
                    (raw_edge){u, w, 0.25f + 0.05f * (float)((u + w) & 7u)};
            }
        }
    }
    csr_from_edges(n, edges, k, BM_GRAPH_UNDIRECTED | BM_GRAPH_SIMPLE,
                   has_weights, 0, out);
    free(edges);
}

static void make_chain(uint32_t n, int has_zero_weights, test_csr *out)
{
    size_t max_e = 2u * (size_t)n;
    raw_edge *edges = malloc(max_e * sizeof(raw_edge));
    size_t ne = 0u;
    for (uint32_t u = 0u; u + 1u < n; u++) {
        float w = 1.0f;
        if (has_zero_weights) {
            if ((u % 5u) == 0u) {
                w = 0.0f;
            } else if ((u % 7u) == 0u) {
                w = 100.0f;
            } else if ((u % 3u) == 0u) {
                w = 0.001f;
            } else {
                w = 1.5f;
            }
        }
        edges[ne++] = (raw_edge){u, u + 1u, w};
        edges[ne++] = (raw_edge){u + 1u, u, w};
    }
    csr_from_edges(n, edges, ne, BM_GRAPH_UNDIRECTED | BM_GRAPH_SIMPLE, 1, 0,
                   out);
    free(edges);
}

// ---------------------------------------------------------------------------
// Exact Pure-Double / Reference Solvers
// ---------------------------------------------------------------------------

static void ref_bfs(const test_csr *g, uint32_t src, int32_t *dist)
{
    const uint32_t v = g->desc.n_vertices;
    for (uint32_t i = 0u; i < v; i++) {
        dist[i] = BM_GRAPH_DIST_INF;
    }
    uint32_t *q = malloc((size_t)v * sizeof(uint32_t));
    uint32_t head = 0u, tail = 0u;
    dist[src] = 0;
    q[tail++] = src;
    while (head < tail) {
        uint32_t u = q[head++];
        int32_t nd = dist[u] + 1;
        for (uint32_t p = g->rp[u]; p < g->rp[u + 1u]; p++) {
            uint32_t w = g->ci[p];
            if (dist[w] == BM_GRAPH_DIST_INF) {
                dist[w] = nd;
                q[tail++] = w;
            }
        }
    }
    free(q);
}

static int verify_bfs_parent_tree(const test_csr *g, uint32_t src,
                                  const int32_t *dist, const int32_t *parent)
{
    const uint32_t v = g->desc.n_vertices;
    if (dist[src] != 0 || parent[src] != (int32_t)src) {
        return 0;
    }
    for (uint32_t u = 0u; u < v; u++) {
        if (u == src) {
            continue;
        }
        if (dist[u] == BM_GRAPH_DIST_INF) {
            if (parent[u] != BM_GRAPH_NO_PARENT) {
                return 0;
            }
            continue;
        }
        int32_t par = parent[u];
        if (par < 0 || (uint32_t)par >= v || dist[par] + 1 != dist[u]) {
            return 0;
        }
        int found = 0;
        for (uint32_t p = g->rp[par]; p < g->rp[par + 1u]; p++) {
            if (g->ci[p] == u) {
                found = 1;
                break;
            }
        }
        if (!found) {
            return 0;
        }
    }
    return 1;
}

// Exact double-precision binary-heap Dijkstra reference
typedef struct heap_item {
    double d;
    uint32_t u;
} heap_item;

static void ref_dijkstra_f64(const test_csr *g, uint32_t src, double *dist)
{
    const uint32_t v = g->desc.n_vertices;
    for (uint32_t i = 0u; i < v; i++) {
        dist[i] = INFINITY;
    }
    size_t cap = (size_t)g->desc.n_edges + (size_t)v + 8u;
    heap_item *h = malloc(cap * sizeof(heap_item));
    size_t hsz = 0u;
    dist[src] = 0.0;
    h[hsz++] = (heap_item){0.0, src};

    while (hsz > 0u) {
        heap_item top = h[0];
        h[0] = h[--hsz];
        size_t i = 0u;
        for (;;) {
            size_t l = 2u * i + 1u, r = l + 1u, s = i;
            if (l < hsz && h[l].d < h[s].d) {
                s = l;
            }
            if (r < hsz && h[r].d < h[s].d) {
                s = r;
            }
            if (s == i) {
                break;
            }
            heap_item t = h[i];
            h[i] = h[s];
            h[s] = t;
            i = s;
        }
        if (top.d > dist[top.u]) {
            continue;
        }
        for (uint32_t p = g->rp[top.u]; p < g->rp[top.u + 1u]; p++) {
            uint32_t w = g->ci[p];
            double ew = g->desc.has_weights ? (double)g->wt[p] : 1.0;
            double nd = top.d + ew;
            if (nd < dist[w]) {
                dist[w] = nd;
                if (hsz == cap) {
                    cap *= 2u;
                    h = realloc(h, cap * sizeof(heap_item));
                }
                size_t k = hsz++;
                h[k] = (heap_item){nd, w};
                while (k > 0u) {
                    size_t par = (k - 1u) >> 1;
                    if (h[par].d <= h[k].d) {
                        break;
                    }
                    heap_item t = h[par];
                    h[par] = h[k];
                    h[k] = t;
                    k = par;
                }
            }
        }
    }
    free(h);
}

static void ref_pagerank_f64(const test_csr *g, double damping, double tol,
                             uint32_t max_iters, int fixed_iters, double *out,
                             uint32_t *iters_out)
{
    const uint32_t v = g->desc.n_vertices;
    double *r0 = malloc((size_t)v * sizeof(double));
    double *r1 = malloc((size_t)v * sizeof(double));
    const double inv_v = 1.0 / (double)v;
    for (uint32_t u = 0u; u < v; u++) {
        r0[u] = inv_v;
    }
    uint32_t it = 0u;
    for (; it < max_iters; it++) {
        double dang = 0.0;
        for (uint32_t u = 0u; u < v; u++) {
            if (g->rp[u + 1u] == g->rp[u]) {
                dang += r0[u];
            }
        }
        double base = (1.0 - damping) * inv_v + damping * dang * inv_v;
        for (uint32_t u = 0u; u < v; u++) {
            r1[u] = base;
        }
        for (uint32_t u = 0u; u < v; u++) {
            uint32_t ks = g->rp[u], ke = g->rp[u + 1u];
            if (ke > ks) {
                double share = damping * r0[u] / (double)(ke - ks);
                for (uint32_t p = ks; p < ke; p++) {
                    r1[g->ci[p]] += share;
                }
            }
        }
        double l1 = 0.0;
        for (uint32_t u = 0u; u < v; u++) {
            l1 += fabs(r1[u] - r0[u]);
        }
        double *tmp = r0;
        r0 = r1;
        r1 = tmp;
        if (!fixed_iters && l1 <= tol) {
            it++;
            break;
        }
    }
    memcpy(out, r0, (size_t)v * sizeof(double));
    if (iters_out != NULL) {
        *iters_out = it;
    }
    free(r0);
    free(r1);
}

static void ref_cc(const test_csr *g, uint32_t *comp, uint32_t *ncomp_out)
{
    const uint32_t v = g->desc.n_vertices;
    for (uint32_t u = 0u; u < v; u++) {
        comp[u] = u;
    }
    for (uint32_t u = 0u; u < v; u++) {
        for (uint32_t p = g->rp[u]; p < g->rp[u + 1u]; p++) {
            uint32_t w = g->ci[p];
            uint32_t r1 = u;
            while (comp[r1] != r1) {
                r1 = comp[r1];
            }
            uint32_t r2 = w;
            while (comp[r2] != r2) {
                r2 = comp[r2];
            }
            if (r1 < r2) {
                comp[r2] = r1;
            } else if (r2 < r1) {
                comp[r1] = r2;
            }
        }
    }
    uint32_t nc = 0u;
    for (uint32_t u = 0u; u < v; u++) {
        uint32_t r = comp[u];
        while (comp[r] != r) {
            r = comp[r];
        }
        comp[u] = r;
        if (r == u) {
            nc++;
        }
    }
    if (ncomp_out != NULL) {
        *ncomp_out = nc;
    }
}

// Exact simple undirected triangle count via sorted adjacency list intersection
static uint64_t ref_triangles(const test_csr *g)
{
    const uint32_t v = g->desc.n_vertices;
    const uint32_t e = g->desc.n_edges;
    if (e == 0u) {
        return 0ull;
    }
    raw_edge *edges = malloc(2u * (size_t)e * sizeof(raw_edge));
    size_t ne = 0u;
    for (uint32_t u = 0u; u < v; u++) {
        for (uint32_t p = g->rp[u]; p < g->rp[u + 1u]; p++) {
            uint32_t w = g->ci[p];
            if (u != w) {
                uint32_t lo = u < w ? u : w;
                uint32_t hi = u < w ? w : u;
                edges[ne++] = (raw_edge){lo, hi, 0.0f};
            }
        }
    }
    test_csr up;
    csr_from_edges(v, edges, ne, BM_GRAPH_DIRECTED, 0, 1, &up);
    free(edges);

    uint64_t tris = 0ull;
    for (uint32_t a = 0u; a < v; a++) {
        uint32_t as = up.rp[a], ae = up.rp[a + 1u];
        for (uint32_t p = as; p < ae; p++) {
            uint32_t b = up.ci[p];
            uint32_t bs = up.rp[b], be = up.rp[b + 1u];
            uint32_t ia = p + 1u, ib = bs;
            while (ia < ae && ib < be) {
                uint32_t x = up.ci[ia], y = up.ci[ib];
                if (x == y) {
                    tris++;
                    ia++;
                    ib++;
                } else if (x < y) {
                    ia++;
                } else {
                    ib++;
                }
            }
        }
    }
    csr_free(&up);
    return tris;
}

// ---------------------------------------------------------------------------
// CPU Validation & Exact Parity Suite
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    bm_graph_desc d = {0};
    CHECK(bm_graph_desc_check(NULL) == BM_ERR_ARG);
    CHECK(bm_graph_desc_check(&d) == BM_ERR_ARG); // V == 0
    d.n_vertices = 4u;
    d.flags = 0xffu;
    CHECK(bm_graph_desc_check(&d) == BM_ERR_ARG);
    d.flags = 0u;
    d.has_weights = 2;
    CHECK(bm_graph_desc_check(&d) == BM_ERR_ARG);
    d.has_weights = 0;
    CHECK(bm_graph_desc_check(&d) == BM_OK);

    uint32_t rp_ok[5] = {0u, 1u, 2u, 2u, 2u};
    uint32_t ci_ok[2] = {1u, 0u};
    d.n_edges = 2u;
    CHECK(bm_graph_structure_check(&d, rp_ok, ci_ok, NULL) == BM_OK);
    CHECK(bm_graph_structure_check(&d, NULL, ci_ok, NULL) == BM_ERR_ARG);
    CHECK(bm_graph_structure_check(&d, rp_ok, NULL, NULL) == BM_ERR_ARG);

    uint32_t rp_bad0[5] = {1u, 1u, 2u, 2u, 2u};
    CHECK(bm_graph_structure_check(&d, rp_bad0, ci_ok, NULL) == BM_ERR_ARG);
    uint32_t rp_badm[5] = {0u, 2u, 1u, 2u, 2u};
    CHECK(bm_graph_structure_check(&d, rp_badm, ci_ok, NULL) == BM_ERR_ARG);
    uint32_t ci_oob[2] = {1u, 4u};
    CHECK(bm_graph_structure_check(&d, rp_ok, ci_oob, NULL) == BM_ERR_ARG);

    // Weight validation
    float w_neg[2] = {1.0f, -0.01f};
    float w_nan[2] = {1.0f, NAN};
    float w_inf[2] = {1.0f, INFINITY};
    float w_ok[2] = {0.0f, 2.5f};
    CHECK(bm_graph_structure_check(&d, rp_ok, ci_ok, w_ok) == BM_ERR_ARG);
    d.has_weights = 1;
    CHECK(bm_graph_structure_check(&d, rp_ok, ci_ok, NULL) == BM_ERR_ARG);
    CHECK(bm_graph_structure_check(&d, rp_ok, ci_ok, w_neg) == BM_ERR_ARG);
    CHECK(bm_graph_structure_check(&d, rp_ok, ci_ok, w_nan) == BM_ERR_NONFINITE);
    CHECK(bm_graph_structure_check(&d, rp_ok, ci_ok, w_inf) == BM_ERR_NONFINITE);
    CHECK(bm_graph_structure_check(&d, rp_ok, ci_ok, w_ok) == BM_OK);

    // Param validators
    bm_graph_bfs_params bp = {.batch_k = BM_GRAPH_MAX_BATCH_K + 1u};
    CHECK(bm_graph_bfs_params_check(&bp) == BM_ERR_ARG);
    bp.batch_k = 0u;
    bp.flags = 1u;
    CHECK(bm_graph_bfs_params_check(&bp) == BM_ERR_ARG);

    bm_graph_sssp_params sp = {.delta = NAN};
    CHECK(bm_graph_sssp_params_check(&sp) == BM_ERR_NONFINITE);
    sp.delta = 0.5f;
    sp.flags = 1u;
    CHECK(bm_graph_sssp_params_check(&sp) == BM_ERR_ARG);

    bm_graph_pagerank_params pp = {.damping = 1.0};
    CHECK(bm_graph_pagerank_params_check(&pp) == BM_ERR_ARG);
    pp.damping = -0.1;
    CHECK(bm_graph_pagerank_params_check(&pp) == BM_ERR_ARG);
    pp.damping = 0.85;
    pp.tol = -1e-6;
    CHECK(bm_graph_pagerank_params_check(&pp) == BM_ERR_ARG);
    pp.tol = 1e-6;
    pp.dtype = (bm_graph_dtype)9;
    CHECK(bm_graph_pagerank_params_check(&pp) == BM_ERR_ARG);

    bm_cpu_graph *cg = NULL;
    CHECK(bm_cpu_graph_create(&d, rp_ok, ci_ok, w_ok, BM_GRAPH_MAX_THREADS + 1u,
                              &cg) == BM_ERR_RANGE);
    CHECK(cg == NULL);
    CHECK(bm_cpu_graph_create(&d, rp_ok, ci_ok, w_ok, 0u, &cg) == BM_OK);
    int32_t dist[4];
    CHECK(bm_cpu_graph_bfs(cg, 4u, dist, NULL, NULL, NULL) == BM_ERR_ARG);
    CHECK(bm_cpu_graph_bfs(cg, 0u, dist, dist, NULL, NULL) == BM_ERR_ARG);
    CHECK(bm_cpu_graph_triangles(cg, NULL, NULL) == BM_ERR_ARG);
    bm_cpu_graph_free(cg);
    bm_cpu_graph_free(NULL);
}

static void check_cpu_all_ops(const test_csr *tg, uint32_t src, const char *tag)
{
    const uint32_t v = tg->desc.n_vertices;
    bm_cpu_graph *cg = NULL;
    CHECK(bm_cpu_graph_create(&tg->desc, tg->rp, tg->ci, tg->wt, 0u, &cg) ==
          BM_OK);
    if (cg == NULL) {
        return;
    }

    // 1. BFS + parent tree
    int32_t *d_got = malloc((size_t)v * sizeof(int32_t));
    int32_t *p_got = malloc((size_t)v * sizeof(int32_t));
    int32_t *d_ref = malloc((size_t)v * sizeof(int32_t));
    bm_graph_bfs_info binfo = {0};
    CHECK(bm_cpu_graph_bfs(cg, src, d_got, p_got, NULL, &binfo) == BM_OK);
    ref_bfs(tg, src, d_ref);
    int bfs_bad = 0;
    for (uint32_t u = 0u; u < v; u++) {
        if (d_got[u] != d_ref[u]) {
            bfs_bad++;
        }
    }
    if (bfs_bad != 0) {
        fprintf(stderr, "BFS mismatch on %s: %d/%u bad\n", tag, bfs_bad, v);
    }
    CHECK(bfs_bad == 0);
    CHECK(verify_bfs_parent_tree(tg, src, d_got, p_got));

    // 2. SSSP vs exact double Dijkstra
    float *s_got = malloc((size_t)v * sizeof(float));
    double *s_ref = malloc((size_t)v * sizeof(double));
    bm_graph_sssp_info sinfo = {0};
    CHECK(bm_cpu_graph_sssp(cg, src, s_got, NULL, &sinfo) == BM_OK);
    ref_dijkstra_f64(tg, src, s_ref);
    int sssp_bad = 0;
    for (uint32_t u = 0u; u < v; u++) {
        if (isinf(s_ref[u])) {
            if (!isinf(s_got[u]) || s_got[u] < 0.0f) {
                sssp_bad++;
            }
        } else {
            double tol = 1e-4 * fmax(1.0, fabs(s_ref[u]));
            if (!isfinite(s_got[u]) || fabs((double)s_got[u] - s_ref[u]) > tol) {
                sssp_bad++;
            }
        }
    }
    if (sssp_bad != 0) {
        fprintf(stderr, "SSSP mismatch on %s: %d/%u bad\n", tag, sssp_bad, v);
    }
    CHECK(sssp_bad == 0);

    // 3. PageRank F32 & F64 vs pure-double reference + mass conservation
    float *pr32 = malloc((size_t)v * sizeof(float));
    double *pr64 = malloc((size_t)v * sizeof(double));
    double *pr_ref = malloc((size_t)v * sizeof(double));
    bm_graph_pagerank_params pp32 = {.damping = 0.85,
                                     .tol = 1e-6,
                                     .max_iters = 40u,
                                     .dtype = BM_GRAPH_F32,
                                     .flags = BM_GRAPH_PR_FIXED_ITERS};
    bm_graph_pagerank_params pp64 = pp32;
    pp64.dtype = BM_GRAPH_F64;
    bm_graph_pagerank_info pinfo32 = {0}, pinfo64 = {0};
    CHECK(bm_cpu_graph_pagerank(cg, pr32, &pp32, &pinfo32) == BM_OK);
    CHECK(bm_cpu_graph_pagerank(cg, pr64, &pp64, &pinfo64) == BM_OK);
    uint32_t ref_it = 0u;
    ref_pagerank_f64(tg, 0.85, 1e-6, 40u, 1, pr_ref, &ref_it);
    double sum32 = 0.0, sum64 = 0.0, max_e32 = 0.0, max_e64 = 0.0;
    for (uint32_t u = 0u; u < v; u++) {
        sum32 += (double)pr32[u];
        sum64 += pr64[u];
        double e32 = fabs((double)pr32[u] - pr_ref[u]);
        double e64 = fabs(pr64[u] - pr_ref[u]);
        if (e32 > max_e32) {
            max_e32 = e32;
        }
        if (e64 > max_e64) {
            max_e64 = e64;
        }
    }
    if (max_e32 > 1e-5 || max_e64 > 1e-12 || fabs(sum32 - 1.0) > 1e-4 ||
        fabs(sum64 - 1.0) > 1e-10) {
        fprintf(stderr,
                "PageRank mismatch on %s: e32=%.3e e64=%.3e sum32=%.8f "
                "sum64=%.12f\n",
                tag, max_e32, max_e64, sum32, sum64);
    }
    CHECK(max_e32 <= 1e-5);
    CHECK(max_e64 <= 1e-12);
    CHECK(fabs(sum32 - 1.0) <= 1e-4);
    CHECK(fabs(sum64 - 1.0) <= 1e-10);

    // 4. Connected Components canonical min-ID
    uint32_t *c_got = malloc((size_t)v * sizeof(uint32_t));
    uint32_t *c_ref = malloc((size_t)v * sizeof(uint32_t));
    bm_graph_cc_info cinfo = {0};
    uint32_t ref_nc = 0u;
    CHECK(bm_cpu_graph_cc(cg, c_got, &cinfo) == BM_OK);
    ref_cc(tg, c_ref, &ref_nc);
    int cc_bad = 0;
    for (uint32_t u = 0u; u < v; u++) {
        if (c_got[u] != c_ref[u]) {
            cc_bad++;
        }
    }
    if (cc_bad != 0 || cinfo.n_components != ref_nc) {
        fprintf(stderr, "CC mismatch on %s: %d bad, nc=%u ref=%u\n", tag,
                cc_bad, cinfo.n_components, ref_nc);
    }
    CHECK(cc_bad == 0);
    CHECK(cinfo.n_components == ref_nc);

    // 5. Exact 64-bit Triangle Counting
    uint64_t t_got = UINT64_MAX;
    bm_graph_triangles_info tinfo = {0};
    CHECK(bm_cpu_graph_triangles(cg, &t_got, &tinfo) == BM_OK);
    uint64_t t_ref = ref_triangles(tg);
    if (t_got != t_ref || tinfo.total_triangles != t_ref) {
        fprintf(stderr, "Triangles mismatch on %s: got=%llu ref=%llu\n", tag,
                (unsigned long long)t_got, (unsigned long long)t_ref);
    }
    CHECK(t_got == t_ref);
    CHECK(tinfo.total_triangles == t_ref);

    free(d_got);
    free(p_got);
    free(d_ref);
    free(s_got);
    free(s_ref);
    free(pr32);
    free(pr64);
    free(pr_ref);
    free(c_got);
    free(c_ref);
    bm_cpu_graph_free(cg);
}

static void test_cpu_topologies(void)
{
    // 1. Empty (edgeless) graph
    {
        test_csr g = {0};
        g.desc.n_vertices = 37u;
        g.rp = calloc(38u, sizeof(uint32_t));
        check_cpu_all_ops(&g, 13u, "empty_37");
        csr_free(&g);
    }
    // 2. Single-vertex graphs (edgeless and self-loop)
    {
        test_csr g = {0};
        g.desc.n_vertices = 1u;
        g.rp = calloc(2u, sizeof(uint32_t));
        check_cpu_all_ops(&g, 0u, "single_0e");
        csr_free(&g);

        raw_edge e1[1] = {{0u, 0u, 2.5f}};
        csr_from_edges(1u, e1, 1u, BM_GRAPH_UNDIRECTED, 1, 0, &g);
        check_cpu_all_ops(&g, 0u, "single_loop");
        csr_free(&g);
    }
    // 3. Disconnected + isolated + self-loops + multi-edges with varying weights
    {
        raw_edge edges[] = {
            // Component 0: triangle {0,1,2} with multi-edges & self-loops
            {0, 0, 5.0f}, {0, 1, 3.0f}, {0, 1, 0.5f}, {1, 0, 3.0f},
            {1, 0, 0.5f}, {1, 2, 1.0f}, {2, 1, 1.0f}, {0, 2, 4.0f},
            {0, 2, 2.0f}, {2, 0, 4.0f}, {2, 0, 2.0f}, {2, 2, 0.0f},
            // Component 1: isolated vertex 3
            // Component 2: K4 on {4,5,6,7}
            {4, 5, 1.0f}, {5, 4, 1.0f}, {4, 6, 1.0f}, {6, 4, 1.0f},
            {4, 7, 1.0f}, {7, 4, 1.0f}, {5, 6, 1.0f}, {6, 5, 1.0f},
            {5, 7, 1.0f}, {7, 5, 1.0f}, {6, 7, 1.0f}, {7, 6, 1.0f},
            // Component 3: isolated vertex 8
        };
        test_csr g;
        csr_from_edges(9u, edges, sizeof edges / sizeof edges[0],
                       BM_GRAPH_UNDIRECTED, 1, 0, &g);
        check_cpu_all_ops(&g, 0u, "disconn_multi_loop");
        check_cpu_all_ops(&g, 3u, "isolated_src");
        csr_free(&g);
    }
    // 4. Directed graph with explicit dangling sinks (out_deg == 0, in_deg > 0)
    {
        raw_edge edges[] = {
            {0, 1, 1.0f}, {0, 2, 2.0f}, {1, 2, 0.5f}, {1, 3, 1.5f},
            {2, 0, 1.0f}, {2, 4, 3.0f}, {5, 1, 0.25f}, {5, 3, 2.0f},
            {6, 7, 1.0f}, {7, 6, 1.0f}, {7, 4, 0.5f},
            // vertices 3 and 4 are true dangling sinks!
        };
        test_csr g;
        csr_from_edges(8u, edges, sizeof edges / sizeof edges[0],
                       BM_GRAPH_DIRECTED, 1, 0, &g);
        check_cpu_all_ops(&g, 0u, "directed_dangling");
        csr_free(&g);
    }
    // 5. High-diameter chain with zero-weight & high-dynamic-range edges
    {
        test_csr g;
        make_chain(500u, 1, &g);
        check_cpu_all_ops(&g, 0u, "chain_500_zero_hdr");
        csr_free(&g);
    }
    // 6. Cliques K_12 (220 triangles) and K_32 (4960 triangles)
    {
        test_csr g;
        make_clique(12u, 1, &g);
        check_cpu_all_ops(&g, 5u, "clique_12");
        csr_free(&g);

        make_clique(32u, 0, &g);
        check_cpu_all_ops(&g, 0u, "clique_32_unweighted");
        csr_free(&g);
    }
    // 7. RMAT scale-free graph (exercises Push -> Pull -> Push transitions!)
    {
        test_csr g;
        make_rmat(4096u, 16u, 10201ull, 1, &g);
        uint32_t src = 0u;
        for (uint32_t u = 1000u; u < 4096u; u++) {
            if (g.rp[u + 1u] - g.rp[u] >= 4u) {
                src = u;
                break;
            }
        }
        check_cpu_all_ops(&g, src, "rmat_4096");
        // Verify Beamer Push-Pull actually triggered Pull on RMAT!
        bm_cpu_graph *cg = NULL;
        CHECK(bm_cpu_graph_create(&g.desc, g.rp, g.ci, g.wt, 0u, &cg) == BM_OK);
        int32_t *d = malloc(4096u * sizeof(int32_t));
        bm_graph_bfs_info bi = {0};
        CHECK(bm_cpu_graph_bfs(cg, src, d, NULL, NULL, &bi) == BM_OK);
        CHECK(bi.pull_levels > 0u);
        CHECK(bi.push_levels > 0u);
        free(d);
        bm_cpu_graph_free(cg);
        csr_free(&g);
    }
    // 8. 3D Grid (6-neighbor) and 14-neighbor Freudenthal 3D tetrahedral mesh
    {
        test_csr g;
        make_grid3d(12u, 12u, 12u, 0, 1, 10202ull, &g);
        check_cpu_all_ops(&g, 0u, "grid3d_12_6n");
        csr_free(&g);

        make_grid3d(10u, 10u, 10u, 1, 1, 10203ull, &g);
        check_cpu_all_ops(&g, 0u, "grid3d_10_tet");
        csr_free(&g);
    }
}

// Cross-check bm_cpu_graph_pagerank directly against Apple Accelerate Sparse
// BLAS (Sparse/BLAS/BLAS.h + Sparse/Solve.h)
static void test_accelerate_pagerank_parity(void)
{
    test_csr g;
    make_rmat(2048u, 12u, 10204ull, 0, &g);
    const uint32_t v = g.desc.n_vertices;

    bm_cpu_graph *cg = NULL;
    CHECK(bm_cpu_graph_create(&g.desc, g.rp, g.ci, NULL, 0u, &cg) == BM_OK);
    float *ours = malloc((size_t)v * sizeof(float));
    bm_graph_pagerank_params pp = {.damping = 0.85,
                                   .tol = 1e-6,
                                   .max_iters = 30u,
                                   .dtype = BM_GRAPH_F32,
                                   .flags = BM_GRAPH_PR_FIXED_ITERS};
    CHECK(bm_cpu_graph_pagerank(cg, ours, &pp, NULL) == BM_OK);

    // Build Accelerate SparseMatrix_Float M where M[dst, src] = 1/out_deg[src]
    // In CSC format: column j = outgoing edges of vertex j!
    long *col_starts = malloc(((size_t)v + 1u) * sizeof(long));
    int *row_ind = malloc((size_t)g.desc.n_edges * sizeof(int));
    float *vals = malloc((size_t)g.desc.n_edges * sizeof(float));
    for (uint32_t u = 0u; u <= v; u++) {
        col_starts[u] = (long)g.rp[u];
    }
    for (uint32_t u = 0u; u < v; u++) {
        uint32_t ks = g.rp[u], ke = g.rp[u + 1u];
        float inv_d = (ke > ks) ? (float)(1.0 / (double)(ke - ks)) : 0.0f;
        for (uint32_t p = ks; p < ke; p++) {
            row_ind[p] = (int)g.ci[p];
            vals[p] = inv_d;
        }
    }
    SparseMatrix_Float M = {
        .structure =
            {
                .rowCount = (int)v,
                .columnCount = (int)v,
                .columnStarts = col_starts,
                .rowIndices = row_ind,
                .attributes = {0},
                .blockSize = 1,
            },
        .data = vals,
    };

    float *r0 = malloc((size_t)v * sizeof(float));
    float *r1 = malloc((size_t)v * sizeof(float));
    const float inv_v = (float)(1.0 / (double)v);
    for (uint32_t u = 0u; u < v; u++) {
        r0[u] = inv_v;
    }
    for (uint32_t it = 0u; it < 30u; it++) {
        double dang = 0.0;
        for (uint32_t u = 0u; u < v; u++) {
            if (g.rp[u + 1u] == g.rp[u]) {
                dang += (double)r0[u];
            }
        }
        float base = (float)((1.0 - 0.85) / (double)v +
                             0.85 * dang / (double)v);
        DenseVector_Float X = {.count = (int)v, .data = r0};
        DenseVector_Float Y = {.count = (int)v, .data = r1};
        SparseMultiply(0.85f, M, X, Y);
        vDSP_vsadd(r1, 1, &base, r1, 1, v);
        float *tmp = r0;
        r0 = r1;
        r1 = tmp;
    }

    double max_diff = 0.0;
    for (uint32_t u = 0u; u < v; u++) {
        double d = fabs((double)ours[u] - (double)r0[u]);
        if (d > max_diff) {
            max_diff = d;
        }
    }
    CHECK(max_diff < 2e-6);

    free(col_starts);
    free(row_ind);
    free(vals);
    free(r0);
    free(r1);
    free(ours);
    bm_cpu_graph_free(cg);
    csr_free(&g);
}

// 4-thread CPU TSan Concurrency Stress on ONE shared bm_cpu_graph
typedef struct cpu_stress_arg {
    bm_cpu_graph *g;
    uint32_t v;
    uint32_t src;
    const int32_t *ref_bfs;
    const double *ref_sssp;
    const double *ref_pr;
    const uint32_t *ref_cc;
    uint64_t ref_tris;
    int bad;
} cpu_stress_arg;

static void *cpu_stress_thread(void *p)
{
    cpu_stress_arg *a = (cpu_stress_arg *)p;
    const uint32_t v = a->v;
    int32_t *bd = malloc((size_t)v * sizeof(int32_t));
    float *sd = malloc((size_t)v * sizeof(float));
    float *pr = malloc((size_t)v * sizeof(float));
    uint32_t *cc = malloc((size_t)v * sizeof(uint32_t));

    bm_graph_pagerank_params pp = {.damping = 0.85,
                                   .tol = 1e-6,
                                   .max_iters = 25u,
                                   .dtype = BM_GRAPH_F32,
                                   .flags = BM_GRAPH_PR_FIXED_ITERS};
    for (int rep = 0; rep < 3; rep++) {
        if (bm_cpu_graph_bfs(a->g, a->src, bd, NULL, NULL, NULL) != BM_OK ||
            memcmp(bd, a->ref_bfs, (size_t)v * sizeof(int32_t)) != 0) {
            a->bad++;
        }
        if (bm_cpu_graph_sssp(a->g, a->src, sd, NULL, NULL) != BM_OK) {
            a->bad++;
        } else {
            for (uint32_t u = 0u; u < v; u++) {
                if (isinf(a->ref_sssp[u]) ? !isinf(sd[u])
                                          : fabs((double)sd[u] - a->ref_sssp[u]) >
                                                1e-4 * fmax(1.0, a->ref_sssp[u])) {
                    a->bad++;
                    break;
                }
            }
        }
        if (bm_cpu_graph_pagerank(a->g, pr, &pp, NULL) != BM_OK) {
            a->bad++;
        } else {
            for (uint32_t u = 0u; u < v; u++) {
                if (fabs((double)pr[u] - a->ref_pr[u]) > 1e-5) {
                    a->bad++;
                    break;
                }
            }
        }
        if (bm_cpu_graph_cc(a->g, cc, NULL) != BM_OK ||
            memcmp(cc, a->ref_cc, (size_t)v * sizeof(uint32_t)) != 0) {
            a->bad++;
        }
        uint64_t tr = 0ull;
        if (bm_cpu_graph_triangles(a->g, &tr, NULL) != BM_OK ||
            tr != a->ref_tris) {
            a->bad++;
        }
    }
    free(bd);
    free(sd);
    free(pr);
    free(cc);
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    test_csr g;
    make_rmat(1024u, 12u, 10205ull, 1, &g);
    const uint32_t v = g.desc.n_vertices;
    uint32_t src = 0u;
    for (uint32_t u = 100u; u < v; u++) {
        if (g.rp[u + 1u] - g.rp[u] >= 2u) {
            src = u;
            break;
        }
    }

    int32_t *rb = malloc((size_t)v * sizeof(int32_t));
    double *rs = malloc((size_t)v * sizeof(double));
    double *rp = malloc((size_t)v * sizeof(double));
    uint32_t *rc = malloc((size_t)v * sizeof(uint32_t));
    ref_bfs(&g, src, rb);
    ref_dijkstra_f64(&g, src, rs);
    ref_pagerank_f64(&g, 0.85, 1e-6, 25u, 1, rp, NULL);
    ref_cc(&g, rc, NULL);
    uint64_t rt = ref_triangles(&g);

    bm_cpu_graph *cg = NULL;
    CHECK(bm_cpu_graph_create(&g.desc, g.rp, g.ci, g.wt, 0u, &cg) == BM_OK);

    pthread_t th[4];
    cpu_stress_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i] = (cpu_stress_arg){
            .g = cg,
            .v = v,
            .src = src,
            .ref_bfs = rb,
            .ref_sssp = rs,
            .ref_pr = rp,
            .ref_cc = rc,
            .ref_tris = rt,
            .bad = 0,
        };
        CHECK(pthread_create(&th[i], NULL, cpu_stress_thread, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].bad == 0);
    }

    bm_cpu_graph_free(cg);
    free(rb);
    free(rs);
    free(rp);
    free(rc);
    csr_free(&g);
}

static void *sssp_watchdog(void *arg)
{
    _Atomic int *done_flag = (_Atomic int *)arg;
    for (int i = 0; i < 250; i++) {
        if (atomic_load(done_flag) != 0) {
            return NULL;
        }
        struct timespec ts = {0, 100 * 1000 * 1000};
        nanosleep(&ts, NULL);
    }
    fprintf(stderr, "10-thread SSSP did not finish in 25 s\n");
    fflush(stderr);
    _exit(1);
}

// Ten-thread SSSP where a round pushes more same-bin entries than there are
// vertices. The pool fans those thread-local lists into one buffer between two
// barriers; while that fan-in ran on thread 0 the other threads re-tested the
// count it appends to, so a thread could skip the barrier the others took, read
// the shared bin being rewritten, and either crash, hang on a barrier whose
// arrivals no longer match, or finish with unrelaxed vertices.
static void test_cpu_sssp_pool_same_bin(void)
{
    test_csr g;
    make_rmat(2048u, 16u, 0x5eed1234ull, 1, &g);
    const uint32_t v = g.desc.n_vertices;
    uint64_t rng = 0x9e3779b97f4a7c15ull;
    for (uint32_t i = 0u; i < g.desc.n_edges; i++) {
        const uint32_t r = (uint32_t)(sm64(&rng) % 1000u);
        g.wt[i] = (r < 950u) ? powf(10.0f, -3.0f + (float)r / 1000.0f)
                             : powf(10.0f, 3.0f + 3.0f * (float)r / 1000.0f);
    }

    bm_cpu_graph *one = NULL;
    CHECK(bm_cpu_graph_create(&g.desc, g.rp, g.ci, g.wt, 1u, &one) == BM_OK);
    if (one == NULL) {
        csr_free(&g);
        return;
    }
    float *ref = malloc((size_t)v * sizeof(float));
    CHECK(bm_cpu_graph_sssp(one, 0u, ref, NULL, NULL) == BM_OK);
    bm_cpu_graph_free(one);

    // A delta wide enough that a whole level lands in the current bucket, which
    // is what makes the fan-in run.
    bm_graph_sssp_params sp;
    memset(&sp, 0, sizeof sp);
    sp.delta = 1e9f;

    // The bug hung as often as it crashed, so a watchdog turns a stuck barrier
    // into a failure instead of a stalled test run.
    static _Atomic int done_flag = 0;
    atomic_store(&done_flag, 0);
    pthread_t dog;
    CHECK(pthread_create(&dog, NULL, sssp_watchdog, (void *)&done_flag) == 0);
    pthread_detach(dog);

    bm_cpu_graph *ten = NULL;
    CHECK(bm_cpu_graph_create(&g.desc, g.rp, g.ci, g.wt, 10u, &ten) == BM_OK);
    int bad = 0;
    if (ten != NULL) {
        float *got = malloc((size_t)v * sizeof(float));
        for (int rep = 0; rep < 4 && bad == 0; rep++) {
            if (bm_cpu_graph_sssp(ten, 0u, got, &sp, NULL) != BM_OK) {
                bad++;
                break;
            }
            for (uint32_t u = 0u; u < v; u++) {
                const int ai = isinf(ref[u]) ? 1 : 0;
                const int bi = isinf(got[u]) ? 1 : 0;
                if (ai != bi ||
                    (ai == 0 && memcmp(&ref[u], &got[u], sizeof(float)))) {
                    bad++;
                }
            }
        }
        free(got);
        bm_cpu_graph_free(ten);
    }
    atomic_store(&done_flag, 1);
    if (bad != 0) {
        fprintf(stderr, "10-thread SSSP differs from one thread on %d/%u\n",
                bad, v);
    }
    CHECK(bad == 0);
    CHECK(ten != NULL);

    free(ref);
    csr_free(&g);
}

// ---------------------------------------------------------------------------
// Hardware GPU & Whole-Machine (HETERO / AUTO) Tests
// ---------------------------------------------------------------------------

static id<MTLBuffer> blit_priv_to_shared(id<MTLDevice> dev,
                                         id<MTLCommandQueue> q,
                                         id<MTLBuffer> priv, size_t len)
{
    id<MTLBuffer> sh = [dev newBufferWithLength:len
                                        options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:priv sourceOffset:0 toBuffer:sh destinationOffset:0 size:len];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return sh;
}

static void check_gpu_graph_parity(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                   const test_csr *tg, uint32_t src,
                                   bm_graph_mode mode, const char *tag)
{
    const uint32_t v = tg->desc.n_vertices;
    int32_t *rb = malloc((size_t)v * sizeof(int32_t));
    double *rs = malloc((size_t)v * sizeof(double));
    double *rp = malloc((size_t)v * sizeof(double));
    uint32_t *rc = malloc((size_t)v * sizeof(uint32_t));
    uint32_t ref_nc = 0u;
    ref_bfs(tg, src, rb);
    ref_dijkstra_f64(tg, src, rs);
    ref_pagerank_f64(tg, 0.85, 1e-6, 40u, 1, rp, NULL);
    ref_cc(tg, rc, &ref_nc);
    uint64_t rt = ref_triangles(tg);

    char msg[256] = "";
    bm_gpu_graph *gg = NULL;
    bm_status st = bm_gpu_graph_create((__bridge void *)dev, (__bridge void *)q,
                                       mode, &tg->desc, tg->rp, tg->ci, tg->wt,
                                       &gg, msg, sizeof msg);
    if (st != BM_OK) {
        fprintf(stderr, "bm_gpu_graph_create failed on %s: %s\n", tag, msg);
    }
    CHECK(st == BM_OK);
    if (gg == NULL) {
        free(rb);
        free(rs);
        free(rp);
        free(rc);
        return;
    }

    const size_t i32_bytes = (size_t)v * sizeof(int32_t);
    id<MTLBuffer> bd_b = [dev newBufferWithLength:i32_bytes
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> bp_b = [dev newBufferWithLength:i32_bytes
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> sd_b = [dev newBufferWithLength:i32_bytes
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> pr_b = [dev newBufferWithLength:i32_bytes
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> cc_b = [dev newBufferWithLength:i32_bytes
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> tc_b = [dev newBufferWithLength:sizeof(uint64_t)
                                          options:MTLResourceStorageModeShared];

    // 1. BFS + parent tree
    bm_graph_bfs_info bi = {0};
    CHECK(bm_gpu_graph_bfs(gg, src, (__bridge void *)bd_b,
                           (__bridge void *)bp_b, NULL, &bi) == BM_OK);
    const int32_t *bd = (const int32_t *)bd_b.contents;
    const int32_t *bp = (const int32_t *)bp_b.contents;
    int bad = 0;
    for (uint32_t u = 0u; u < v; u++) {
        if (bd[u] != rb[u]) {
            bad++;
        }
    }
    if (bad != 0) {
        fprintf(stderr, "GPU BFS mismatch on %s (mode=%d): %d/%u\n", tag, mode,
                bad, v);
    }
    CHECK(bad == 0);
    CHECK(verify_bfs_parent_tree(tg, src, bd, bp));

    // 2. SSSP vs exact double Dijkstra
    bm_graph_sssp_info si = {0};
    CHECK(bm_gpu_graph_sssp(gg, src, (__bridge void *)sd_b, NULL, &si) ==
          BM_OK);
    const float *sd = (const float *)sd_b.contents;
    bad = 0;
    for (uint32_t u = 0u; u < v; u++) {
        if (isinf(rs[u])) {
            if (!isinf(sd[u]) || sd[u] < 0.0f) {
                bad++;
            }
        } else {
            double tol = 1e-4 * fmax(1.0, fabs(rs[u]));
            if (!isfinite(sd[u]) || fabs((double)sd[u] - rs[u]) > tol) {
                bad++;
            }
        }
    }
    if (bad != 0) {
        fprintf(stderr, "GPU SSSP mismatch on %s (mode=%d): %d/%u\n", tag, mode,
                bad, v);
    }
    CHECK(bad == 0);

    // 3. PageRank F32 (fixed 40 iters vs pure-double ref + mass conservation)
    bm_graph_pagerank_params pp = {.damping = 0.85,
                                   .tol = 1e-6,
                                   .max_iters = 40u,
                                   .dtype = BM_GRAPH_F32,
                                   .flags = BM_GRAPH_PR_FIXED_ITERS};
    bm_graph_pagerank_info pi = {0};
    CHECK(bm_gpu_graph_pagerank(gg, (__bridge void *)pr_b, &pp, &pi) == BM_OK);
    const float *pr = (const float *)pr_b.contents;
    double max_e = 0.0, sum = 0.0;
    for (uint32_t u = 0u; u < v; u++) {
        sum += (double)pr[u];
        double e = fabs((double)pr[u] - rp[u]);
        if (e > max_e) {
            max_e = e;
        }
    }
    if (max_e > 1e-5 || fabs(sum - 1.0) > 1e-4) {
        fprintf(stderr,
                "GPU PR mismatch on %s (mode=%d): max_e=%.3e sum=%.8f\n", tag,
                mode, max_e, sum);
    }
    CHECK(max_e <= 1e-5);
    CHECK(fabs(sum - 1.0) <= 1e-4);

    // Also test early-stop L1 tolerance convergence
    bm_graph_pagerank_params pp_tol = {.damping = 0.85,
                                       .tol = 1e-5,
                                       .max_iters = 100u,
                                       .dtype = BM_GRAPH_F32};
    bm_graph_pagerank_info pi_tol = {0};
    CHECK(bm_gpu_graph_pagerank(gg, (__bridge void *)pr_b, &pp_tol, &pi_tol) ==
          BM_OK);
    CHECK(pi_tol.iters >= 1u && pi_tol.iters <= 100u);

    // 4. Connected Components canonical min-ID
    bm_graph_cc_info ci = {0};
    CHECK(bm_gpu_graph_cc(gg, (__bridge void *)cc_b, &ci) == BM_OK);
    const uint32_t *cc = (const uint32_t *)cc_b.contents;
    bad = 0;
    for (uint32_t u = 0u; u < v; u++) {
        if (cc[u] != rc[u]) {
            bad++;
        }
    }
    if (bad != 0 || ci.n_components != ref_nc) {
        fprintf(stderr,
                "GPU CC mismatch on %s (mode=%d): bad=%d nc=%u ref=%u\n", tag,
                mode, bad, ci.n_components, ref_nc);
    }
    CHECK(bad == 0);
    CHECK(ci.n_components == ref_nc);

    // 5. Exact 64-bit Triangle Counting
    bm_graph_triangles_info ti = {0};
    CHECK(bm_gpu_graph_triangles(gg, (__bridge void *)tc_b, &ti) == BM_OK);
    uint64_t got_t = *(const uint64_t *)tc_b.contents;
    if (got_t != rt || ti.total_triangles != rt) {
        fprintf(stderr, "GPU TC mismatch on %s (mode=%d): got=%llu ref=%llu\n",
                tag, mode, (unsigned long long)got_t, (unsigned long long)rt);
    }
    CHECK(got_t == rt);
    CHECK(ti.total_triangles == rt);

    bm_gpu_graph_free(gg);
    free(rb);
    free(rs);
    free(rp);
    free(rc);
}

static void test_gpu_topologies_and_hetero(id<MTLDevice> dev,
                                           id<MTLCommandQueue> q)
{
    // Empty (edgeless)
    {
        test_csr g = {0};
        g.desc.n_vertices = 73u;
        g.rp = calloc(74u, sizeof(uint32_t));
        check_gpu_graph_parity(dev, q, &g, 19u, BM_GRAPH_GPU, "empty_73_gpu");
        check_gpu_graph_parity(dev, q, &g, 19u, BM_GRAPH_HETERO,
                               "empty_73_hetero");
        csr_free(&g);
    }
    // Single vertex
    {
        test_csr g = {0};
        g.desc.n_vertices = 1u;
        g.rp = calloc(2u, sizeof(uint32_t));
        check_gpu_graph_parity(dev, q, &g, 0u, BM_GRAPH_GPU, "single_gpu");
        check_gpu_graph_parity(dev, q, &g, 0u, BM_GRAPH_HETERO,
                               "single_hetero");
        csr_free(&g);
    }
    // Directed with dangling sinks
    {
        raw_edge edges[] = {
            {0, 1, 1.0f}, {0, 2, 2.0f}, {1, 2, 0.5f}, {1, 3, 1.5f},
            {2, 0, 1.0f}, {2, 4, 3.0f}, {5, 1, 0.25f}, {5, 3, 2.0f},
            {6, 7, 1.0f}, {7, 6, 1.0f}, {7, 4, 0.5f},
        };
        test_csr g;
        csr_from_edges(8u, edges, sizeof edges / sizeof edges[0],
                       BM_GRAPH_DIRECTED, 1, 0, &g);
        check_gpu_graph_parity(dev, q, &g, 0u, BM_GRAPH_GPU, "dir_dang_gpu");
        csr_free(&g);
    }
    // High-diameter chain (forces multi-CB batching in BFS, SSSP, and CC!)
    {
        test_csr g;
        make_chain(200u, 1, &g);
        check_gpu_graph_parity(dev, q, &g, 0u, BM_GRAPH_GPU, "chain_200_gpu");
        csr_free(&g);
    }
    // Clique K_32
    {
        test_csr g;
        make_clique(32u, 1, &g);
        check_gpu_graph_parity(dev, q, &g, 0u, BM_GRAPH_GPU, "clique_32_gpu");
        csr_free(&g);
    }
    // RMAT 16384 (exercises short/med/long PageRank buckets + short/long TC
    // buckets + GPU/HETERO/AUTO + cal_wait 0..3 & fast spin 4..5 + 3 splits!)
    {
        test_csr g;
        make_rmat(16384u, 16u, 10206ull, 1, &g);
        uint32_t src = 0u;
        for (uint32_t u = 4000u; u < 16384u; u++) {
            if (g.rp[u + 1u] - g.rp[u] >= 4u) {
                src = u;
                break;
            }
        }
        check_gpu_graph_parity(dev, q, &g, src, BM_GRAPH_GPU, "rmat_16k_gpu");
        check_gpu_graph_parity(dev, q, &g, src, BM_GRAPH_HETERO,
                               "rmat_16k_hetero");
        check_gpu_graph_parity(dev, q, &g, src, BM_GRAPH_AUTO, "rmat_16k_auto");

        // Test adaptive cal_wait calls 0..3 -> spin-wait calls 4..5 and
        // explicit splits (0.25, 0.50, 0.80) on odd-V RMAT (16397 % 32 != 0!)
        test_csr g_odd;
        make_rmat(4109u, 16u, 10207ull, 1, &g_odd);
        const uint32_t vo = g_odd.desc.n_vertices;
        double *rp_odd = malloc((size_t)vo * sizeof(double));
        ref_pagerank_f64(&g_odd, 0.85, 1e-6, 20u, 1, rp_odd, NULL);
        uint64_t rt_odd = ref_triangles(&g_odd);

        bm_gpu_graph *gh = NULL;
        CHECK(bm_gpu_graph_create((__bridge void *)dev, (__bridge void *)q,
                                  BM_GRAPH_HETERO, &g_odd.desc, g_odd.rp,
                                  g_odd.ci, g_odd.wt, &gh, NULL, 0u) == BM_OK);
        id<MTLBuffer> rb = [dev newBufferWithLength:(size_t)vo * sizeof(float)
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> tb = [dev newBufferWithLength:sizeof(uint64_t)
                                            options:MTLResourceStorageModeShared];
        bm_graph_pagerank_params pp = {.damping = 0.85,
                                       .tol = 1e-6,
                                       .max_iters = 20u,
                                       .dtype = BM_GRAPH_F32,
                                       .flags = BM_GRAPH_PR_FIXED_ITERS};
        // 6 adaptive calls (calls 0..3 cal_wait, calls 4..5 event spin)
        for (int rep = 0; rep < 6; rep++) {
            CHECK(bm_gpu_graph_pagerank(gh, (__bridge void *)rb, &pp, NULL) ==
                  BM_OK);
            CHECK(bm_gpu_graph_triangles(gh, (__bridge void *)tb, NULL) ==
                  BM_OK);
            CHECK(*(const uint64_t *)tb.contents == rt_odd);
        }
        // Multi-batch (>32 iters) and early-stop L1 tolerance in steady-state
        // single-CB MTLSharedEvent lockstep (calls >= 4 -> cal_wait == 0)
        {
            double *rp_odd40 = malloc((size_t)vo * sizeof(double));
            ref_pagerank_f64(&g_odd, 0.85, 1e-6, 40u, 1, rp_odd40, NULL);
            bm_graph_pagerank_params pp40 = {.damping = 0.85,
                                             .tol = 1e-6,
                                             .max_iters = 40u,
                                             .dtype = BM_GRAPH_F32,
                                             .flags = BM_GRAPH_PR_FIXED_ITERS};
            bm_graph_pagerank_info pi40 = {0};
            CHECK(bm_gpu_graph_pagerank(gh, (__bridge void *)rb, &pp40,
                                        &pi40) == BM_OK);
            CHECK(pi40.iters == 40u);
            const float *pf40 = (const float *)rb.contents;
            double me40 = 0.0;
            for (uint32_t u = 0u; u < vo; u++) {
                double e = fabs((double)pf40[u] - rp_odd40[u]);
                if (e > me40) {
                    me40 = e;
                }
            }
            CHECK(me40 <= 1e-5);
            free(rp_odd40);

            bm_graph_pagerank_params pp_early = {.damping = 0.85,
                                                 .tol = 1e-4,
                                                 .max_iters = 64u,
                                                 .dtype = BM_GRAPH_F32};
            bm_graph_pagerank_info pi_early = {0};
            CHECK(bm_gpu_graph_pagerank(gh, (__bridge void *)rb, &pp_early,
                                        &pi_early) == BM_OK);
            CHECK(pi_early.converged == 1);
            CHECK(pi_early.iters >= 1u && pi_early.iters < 64u);
        }
        // 5 explicit splits (including extreme 0.01/0.99 cache-line edges) on
        // non-multiple-of-32 V=4109 across PageRank, Triangles, and BFS
        int32_t *rb_odd = malloc((size_t)vo * sizeof(int32_t));
        uint32_t src_odd = 0u;
        for (uint32_t u = 500u; u < vo; u++) {
            if (g_odd.rp[u + 1u] - g_odd.rp[u] >= 4u) {
                src_odd = u;
                break;
            }
        }
        ref_bfs(&g_odd, src_odd, rb_odd);
        id<MTLBuffer> bb = [dev newBufferWithLength:(size_t)vo * sizeof(int32_t)
                                            options:MTLResourceStorageModeShared];
        const float splits[5] = {0.01f, 0.25f, 0.50f, 0.80f, 0.99f};
        for (int s = 0; s < 5; s++) {
            CHECK(bm_gpu_graph_set_split(gh, splits[s]) == BM_OK);
            bm_graph_pagerank_info pi = {0};
            bm_graph_triangles_info ti = {0};
            CHECK(bm_gpu_graph_pagerank(gh, (__bridge void *)rb, &pp, &pi) ==
                  BM_OK);
            CHECK(pi.gpu_ns > 0.0);
            const float *pf = (const float *)rb.contents;
            double me = 0.0;
            for (uint32_t u = 0u; u < vo; u++) {
                double e = fabs((double)pf[u] - rp_odd[u]);
                if (e > me) {
                    me = e;
                }
            }
            CHECK(me <= 1e-5);
            CHECK(bm_gpu_graph_triangles(gh, (__bridge void *)tb, &ti) ==
                  BM_OK);
            CHECK(ti.total_triangles == rt_odd);
            CHECK(*(const uint64_t *)tb.contents == rt_odd);
            CHECK(bm_gpu_graph_bfs(gh, src_odd, (__bridge void *)bb, NULL, NULL,
                                   NULL) == BM_OK);
            CHECK(memcmp(bb.contents, rb_odd, (size_t)vo * sizeof(int32_t)) ==
                  0);
        }
        free(rb_odd);
        CHECK(bm_gpu_graph_set_split(gh, 0.0f) == BM_OK);
        CHECK(bm_gpu_graph_set_split(gh, 1.5f) == BM_ERR_ARG);
        CHECK(bm_gpu_graph_set_split(gh, NAN) == BM_ERR_ARG);
        bm_gpu_graph_free(gh);
        free(rp_odd);
        csr_free(&g_odd);
        csr_free(&g);
    }
    // 3D Grid 16x16x16 (4096 vertices, diameter 45)
    {
        test_csr g;
        make_grid3d(16u, 16u, 16u, 0, 1, 10208ull, &g);
        check_gpu_graph_parity(dev, q, &g, 0u, BM_GRAPH_GPU, "grid_16_gpu");
        check_gpu_graph_parity(dev, q, &g, 0u, BM_GRAPH_HETERO,
                               "grid_16_hetero");
        csr_free(&g);
    }
}

// Single-CB composable _encode chaining + 0xA5 guard canaries at non-zero offsets
static void test_gpu_encode_canaries(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    test_csr g;
    make_rmat(1024u, 12u, 10209ull, 1, &g);
    const uint32_t v = g.desc.n_vertices;
    const uint32_t src = 0u;

    int32_t *rb = malloc((size_t)v * sizeof(int32_t));
    double *rs = malloc((size_t)v * sizeof(double));
    double *rp = malloc((size_t)v * sizeof(double));
    uint32_t *rc = malloc((size_t)v * sizeof(uint32_t));
    ref_bfs(&g, src, rb);
    ref_dijkstra_f64(&g, src, rs);
    ref_pagerank_f64(&g, 0.85, 1e-6, 30u, 1, rp, NULL);
    ref_cc(&g, rc, NULL);
    uint64_t rt = ref_triangles(&g);

    bm_gpu_graph *gg = NULL;
    CHECK(bm_gpu_graph_create((__bridge void *)dev, (__bridge void *)q,
                              BM_GRAPH_GPU, &g.desc, g.rp, g.ci, g.wt, &gg,
                              NULL, 0u) == BM_OK);

    const size_t offsets[3] = {4u, 16u, 64u};
    const size_t t_offsets[3] = {8u, 16u, 64u};
    const size_t guard = 64u;
    const size_t arr_bytes = (size_t)v * sizeof(uint32_t);

    for (int oi = 0; oi < 3; oi++) {
        const size_t off = offsets[oi];
        const size_t toff = t_offsets[oi];
        const size_t buf_len = off + arr_bytes + guard;
        const size_t tbuf_len = toff + sizeof(uint64_t) + guard;

        id<MTLBuffer> b_bd = [dev newBufferWithLength:buf_len
                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_bp = [dev newBufferWithLength:buf_len
                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sd = [dev newBufferWithLength:buf_len
                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pr = [dev newBufferWithLength:buf_len
                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_cc = [dev newBufferWithLength:buf_len
                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_tc = [dev newBufferWithLength:tbuf_len
                                              options:MTLResourceStorageModeShared];
        memset(b_bd.contents, 0xA5, buf_len);
        memset(b_bp.contents, 0xA5, buf_len);
        memset(b_sd.contents, 0xA5, buf_len);
        memset(b_pr.contents, 0xA5, buf_len);
        memset(b_cc.contents, 0xA5, buf_len);
        memset(b_tc.contents, 0xA5, tbuf_len);

        // Chain ALL 5 operations onto ONE single MTLCommandBuffer!
        id<MTLCommandBuffer> cb = [q commandBuffer];
        bm_graph_pagerank_params pp = {.damping = 0.85,
                                       .tol = 1e-6,
                                       .max_iters = 30u,
                                       .dtype = BM_GRAPH_F32,
                                       .flags = BM_GRAPH_PR_FIXED_ITERS};
        CHECK(bm_gpu_graph_bfs_encode(gg, (__bridge void *)cb, src,
                                      (__bridge void *)b_bd, off,
                                      (__bridge void *)b_bp, off, NULL) == BM_OK);
        CHECK(bm_gpu_graph_sssp_encode(gg, (__bridge void *)cb, src,
                                       (__bridge void *)b_sd, off, NULL) ==
              BM_OK);
        CHECK(bm_gpu_graph_pagerank_encode(gg, (__bridge void *)cb,
                                           (__bridge void *)b_pr, off, &pp) ==
              BM_OK);
        CHECK(bm_gpu_graph_cc_encode(gg, (__bridge void *)cb,
                                     (__bridge void *)b_cc, off) == BM_OK);
        CHECK(bm_gpu_graph_triangles_encode(gg, (__bridge void *)cb,
                                            (__bridge void *)b_tc, toff) ==
              BM_OK);
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);

        // Verify all outputs
        const uint8_t *p_bd = (const uint8_t *)b_bd.contents;
        const uint8_t *p_bp = (const uint8_t *)b_bp.contents;
        const uint8_t *p_sd = (const uint8_t *)b_sd.contents;
        const uint8_t *p_pr = (const uint8_t *)b_pr.contents;
        const uint8_t *p_cc = (const uint8_t *)b_cc.contents;
        const uint8_t *p_tc = (const uint8_t *)b_tc.contents;

        CHECK(memcmp(p_bd + off, rb, arr_bytes) == 0);
        CHECK(verify_bfs_parent_tree(&g, src, (const int32_t *)(p_bd + off),
                                     (const int32_t *)(p_bp + off)));
        CHECK(memcmp(p_cc + off, rc, arr_bytes) == 0);
        uint64_t tc_got = 0ull;
        memcpy(&tc_got, p_tc + toff, sizeof tc_got);
        CHECK(tc_got == rt);

        const float *sd_p = (const float *)(p_sd + off);
        const float *pr_p = (const float *)(p_pr + off);
        for (uint32_t u = 0u; u < v; u++) {
            if (isinf(rs[u])) {
                CHECK(isinf(sd_p[u]));
            } else {
                CHECK(fabs((double)sd_p[u] - rs[u]) <=
                      1e-4 * fmax(1.0, rs[u]));
            }
            CHECK(fabs((double)pr_p[u] - rp[u]) <= 1e-5);
        }

        // Verify 0xA5 guard bytes untouched before & after every buffer!
        const uint8_t *bufs[5] = {p_bd, p_bp, p_sd, p_pr, p_cc};
        for (int bi = 0; bi < 5; bi++) {
            for (size_t k = 0u; k < off; k++) {
                CHECK(bufs[bi][k] == 0xA5);
            }
            for (size_t k = off + arr_bytes; k < buf_len; k++) {
                CHECK(bufs[bi][k] == 0xA5);
            }
        }
        for (size_t k = 0u; k < toff; k++) {
            CHECK(p_tc[k] == 0xA5);
        }
        for (size_t k = toff + sizeof(uint64_t); k < tbuf_len; k++) {
            CHECK(p_tc[k] == 0xA5);
        }
    }

    // Check unaligned / undersized / overlapping encode rejections
    id<MTLCommandBuffer> cb_bad = [q commandBuffer];
    id<MTLBuffer> tiny = [dev newBufferWithLength:16u
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> okb = [dev newBufferWithLength:arr_bytes + 64u
                                         options:MTLResourceStorageModeShared];
    CHECK(bm_gpu_graph_bfs_encode(gg, (__bridge void *)cb_bad, 0u,
                                  (__bridge void *)okb, 2u, nil, 0u, NULL) ==
          BM_ERR_ARG);
    CHECK(bm_gpu_graph_bfs_encode(gg, (__bridge void *)cb_bad, 0u,
                                  (__bridge void *)okb, 0u,
                                  (__bridge void *)okb, 0u, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_graph_sssp_encode(gg, (__bridge void *)cb_bad, 0u,
                                   (__bridge void *)tiny, 0u, NULL) ==
          BM_ERR_ARG);
    bm_graph_pagerank_params pp64 = {.dtype = BM_GRAPH_F64};
    CHECK(bm_gpu_graph_pagerank_encode(gg, (__bridge void *)cb_bad,
                                       (__bridge void *)okb, 0u, &pp64) ==
          BM_ERR_UNSUPPORTED);
    CHECK(bm_gpu_graph_triangles_encode(gg, (__bridge void *)cb_bad,
                                        (__bridge void *)okb, 4u) == BM_ERR_ARG);

    bm_gpu_graph_free(gg);
    free(rb);
    free(rs);
    free(rp);
    free(rc);
    csr_free(&g);
}

// Strict every-slot MTLStorageModePrivate matrix across all 4 modes + _encode
static void test_gpu_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    test_csr g;
    make_rmat(512u, 10u, 10210ull, 1, &g);
    const uint32_t v = g.desc.n_vertices;
    const size_t bytes = (size_t)v * sizeof(uint32_t);

    int32_t *rb = malloc(bytes);
    uint32_t *rc = malloc(bytes);
    ref_bfs(&g, 0u, rb);
    ref_cc(&g, rc, NULL);
    uint64_t rt = ref_triangles(&g);

    id<MTLBuffer> sh0 = [dev newBufferWithLength:bytes
                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> sh1 = [dev newBufferWithLength:bytes
                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> pr0 = [dev newBufferWithLength:bytes
                                         options:MTLResourceStorageModePrivate];
    id<MTLBuffer> pr1 = [dev newBufferWithLength:bytes
                                         options:MTLResourceStorageModePrivate];
    id<MTLBuffer> pr_tc =
        [dev newBufferWithLength:sizeof(uint64_t)
                         options:MTLResourceStorageModePrivate];

    // CPU & HETERO MUST reject private on EVERY active buffer slot!
    const bm_graph_mode rej_modes[2] = {BM_GRAPH_CPU, BM_GRAPH_HETERO};
    for (int m = 0; m < 2; m++) {
        bm_gpu_graph *gg = NULL;
        CHECK(bm_gpu_graph_create((__bridge void *)dev, (__bridge void *)q,
                                  rej_modes[m], &g.desc, g.rp, g.ci, g.wt, &gg,
                                  NULL, 0u) == BM_OK);
        // BFS slot 0 (dist) private, slot 1 (parent) shared
        CHECK(bm_gpu_graph_bfs(gg, 0u, (__bridge void *)pr0,
                               (__bridge void *)sh1, NULL, NULL) == BM_ERR_ARG);
        // BFS slot 0 (dist) shared, slot 1 (parent) private
        CHECK(bm_gpu_graph_bfs(gg, 0u, (__bridge void *)sh0,
                               (__bridge void *)pr1, NULL, NULL) == BM_ERR_ARG);
        // BFS dist private, parent NULL
        CHECK(bm_gpu_graph_bfs(gg, 0u, (__bridge void *)pr0, NULL, NULL,
                               NULL) == BM_ERR_ARG);
        // SSSP dist private
        CHECK(bm_gpu_graph_sssp(gg, 0u, (__bridge void *)pr0, NULL, NULL) ==
              BM_ERR_ARG);
        // PageRank ranks private
        CHECK(bm_gpu_graph_pagerank(gg, (__bridge void *)pr0, NULL, NULL) ==
              BM_ERR_ARG);
        // CC comp private
        CHECK(bm_gpu_graph_cc(gg, (__bridge void *)pr0, NULL) == BM_ERR_ARG);
        // Triangles count_buf private
        CHECK(bm_gpu_graph_triangles(gg, (__bridge void *)pr_tc, NULL) ==
              BM_ERR_ARG);
        bm_gpu_graph_free(gg);
    }

    // GPU & AUTO MUST accept private cleanly on every active slot and produce
    // exact results!
    const bm_graph_mode ok_modes[2] = {BM_GRAPH_GPU, BM_GRAPH_AUTO};
    for (int m = 0; m < 2; m++) {
        bm_gpu_graph *gg = NULL;
        CHECK(bm_gpu_graph_create((__bridge void *)dev, (__bridge void *)q,
                                  ok_modes[m], &g.desc, g.rp, g.ci, g.wt, &gg,
                                  NULL, 0u) == BM_OK);
        CHECK(bm_gpu_graph_bfs(gg, 0u, (__bridge void *)pr0,
                               (__bridge void *)pr1, NULL, NULL) == BM_OK);
        id<MTLBuffer> back_b = blit_priv_to_shared(dev, q, pr0, bytes);
        id<MTLBuffer> back_p = blit_priv_to_shared(dev, q, pr1, bytes);
        CHECK(memcmp(back_b.contents, rb, bytes) == 0);
        CHECK(verify_bfs_parent_tree(&g, 0u, (const int32_t *)back_b.contents,
                                     (const int32_t *)back_p.contents));

        CHECK(bm_gpu_graph_sssp(gg, 0u, (__bridge void *)pr0, NULL, NULL) ==
              BM_OK);
        CHECK(bm_gpu_graph_pagerank(gg, (__bridge void *)pr0, NULL, NULL) ==
              BM_OK);
        bm_graph_pagerank_params pp64 = {.dtype = BM_GRAPH_F64};
        id<MTLBuffer> pr_f64 =
            [dev newBufferWithLength:(size_t)g.desc.n_vertices * sizeof(double)
                             options:MTLResourceStorageModePrivate];
        CHECK(pr_f64 != nil);
        CHECK(bm_gpu_graph_pagerank(gg, (__bridge void *)pr_f64, &pp64, NULL) ==
              BM_ERR_UNSUPPORTED);

        bm_graph_cc_info ci = {0};
        CHECK(bm_gpu_graph_cc(gg, (__bridge void *)pr0, &ci) == BM_OK);
        id<MTLBuffer> back_c = blit_priv_to_shared(dev, q, pr0, bytes);
        CHECK(memcmp(back_c.contents, rc, bytes) == 0);

        bm_graph_triangles_info ti = {0};
        CHECK(bm_gpu_graph_triangles(gg, (__bridge void *)pr_tc, &ti) == BM_OK);
        id<MTLBuffer> back_t =
            blit_priv_to_shared(dev, q, pr_tc, sizeof(uint64_t));
        CHECK(*(const uint64_t *)back_t.contents == rt);
        CHECK(ti.total_triangles == rt);

        // Composable _encode on private buffers
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_graph_bfs_encode(gg, (__bridge void *)cb, 0u,
                                      (__bridge void *)pr0, 0u,
                                      (__bridge void *)pr1, 0u, NULL) == BM_OK);
        CHECK(bm_gpu_graph_cc_encode(gg, (__bridge void *)cb,
                                     (__bridge void *)pr0, 0u) == BM_OK);
        CHECK(bm_gpu_graph_triangles_encode(gg, (__bridge void *)cb,
                                            (__bridge void *)pr_tc, 0u) ==
              BM_OK);
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
        id<MTLBuffer> enc_t =
            blit_priv_to_shared(dev, q, pr_tc, sizeof(uint64_t));
        CHECK(*(const uint64_t *)enc_t.contents == rt);

        bm_gpu_graph_free(gg);
    }

    free(rb);
    free(rc);
    csr_free(&g);
}

// 4-caller shared-handle GPU & HETERO TSan stress
typedef struct gpu_stress_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_graph *g;
    uint32_t v;
    const int32_t *ref_bfs;
    const uint32_t *ref_cc;
    uint64_t ref_tris;
    int test_encode;
    int bad;
} gpu_stress_arg;

static void *gpu_stress_thread(void *p)
{
    gpu_stress_arg *a = (gpu_stress_arg *)p;
    @autoreleasepool {
        const size_t bytes = (size_t)a->v * sizeof(uint32_t);
        id<MTLBuffer> bd = [a->dev newBufferWithLength:bytes
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> sd = [a->dev newBufferWithLength:bytes
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> pr = [a->dev newBufferWithLength:bytes
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> cc = [a->dev newBufferWithLength:bytes
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> tc = [a->dev newBufferWithLength:sizeof(uint64_t)
                                               options:MTLResourceStorageModeShared];
        bm_graph_pagerank_params pp = {.damping = 0.85,
                                       .tol = 1e-5,
                                       .max_iters = 15u,
                                       .dtype = BM_GRAPH_F32,
                                       .flags = BM_GRAPH_PR_FIXED_ITERS};
        for (int r = 0; r < 2; r++) {
            if (bm_gpu_graph_bfs(a->g, 0u, (__bridge void *)bd, NULL, NULL,
                                 NULL) != BM_OK ||
                memcmp(bd.contents, a->ref_bfs, bytes) != 0) {
                a->bad++;
            }
            if (bm_gpu_graph_sssp(a->g, 0u, (__bridge void *)sd, NULL, NULL) !=
                BM_OK) {
                a->bad++;
            }
            if (bm_gpu_graph_pagerank(a->g, (__bridge void *)pr, &pp, NULL) !=
                BM_OK) {
                a->bad++;
            }
            if (bm_gpu_graph_cc(a->g, (__bridge void *)cc, NULL) != BM_OK ||
                memcmp(cc.contents, a->ref_cc, bytes) != 0) {
                a->bad++;
            }
            if (bm_gpu_graph_triangles(a->g, (__bridge void *)tc, NULL) !=
                    BM_OK ||
                *(const uint64_t *)tc.contents != a->ref_tris) {
                a->bad++;
            }
            if (a->test_encode) {
                id<MTLCommandBuffer> cb = [a->q commandBuffer];
                if (bm_gpu_graph_bfs_encode(a->g, (__bridge void *)cb, 0u,
                                            (__bridge void *)bd, 0u, nil, 0u,
                                            NULL) != BM_OK ||
                    bm_gpu_graph_triangles_encode(a->g, (__bridge void *)cb,
                                                  (__bridge void *)tc, 0u) !=
                        BM_OK) {
                    a->bad++;
                } else {
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted ||
                        memcmp(bd.contents, a->ref_bfs, bytes) != 0 ||
                        *(const uint64_t *)tc.contents != a->ref_tris) {
                        a->bad++;
                    }
                }
            }
        }
    }
    return NULL;
}

static void test_gpu_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    test_csr g;
    make_rmat(1024u, 12u, 10211ull, 1, &g);
    const uint32_t v = g.desc.n_vertices;
    int32_t *rb = malloc((size_t)v * sizeof(int32_t));
    uint32_t *rc = malloc((size_t)v * sizeof(uint32_t));
    ref_bfs(&g, 0u, rb);
    ref_cc(&g, rc, NULL);
    uint64_t rt = ref_triangles(&g);

    const bm_graph_mode modes[2] = {BM_GRAPH_GPU, BM_GRAPH_HETERO};
    for (int m = 0; m < 2; m++) {
        bm_gpu_graph *gg = NULL;
        CHECK(bm_gpu_graph_create((__bridge void *)dev, (__bridge void *)q,
                                  modes[m], &g.desc, g.rp, g.ci, g.wt, &gg,
                                  NULL, 0u) == BM_OK);
        pthread_t th[4];
        gpu_stress_arg args[4];
        for (int i = 0; i < 4; i++) {
            args[i] = (gpu_stress_arg){
                .dev = dev,
                .q = q,
                .g = gg,
                .v = v,
                .ref_bfs = rb,
                .ref_cc = rc,
                .ref_tris = rt,
                .test_encode = (modes[m] == BM_GRAPH_GPU) ? 1 : 0,
                .bad = 0,
            };
            CHECK(pthread_create(&th[i], NULL, gpu_stress_thread, &args[i]) ==
                  0);
        }
        for (int i = 0; i < 4; i++) {
            pthread_join(th[i], NULL);
            CHECK(args[i].bad == 0);
        }
        bm_gpu_graph_free(gg);
    }

    free(rb);
    free(rc);
    csr_free(&g);
}

// AUTO CC must route a shape the CPU wins to the CPU (identical labels) and a
// shape the GPU wins to the GPU.
static void test_gpu_auto_cc_cut(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    // A star at 2^18 vertices has 524286 arcs, above the 65536-arc floor that
    // main used, and the CPU engine is 3.4x-24x faster on it: AUTO must not
    // take the GPU.
    {
        const uint32_t v = 262144u;
        raw_edge *edges = malloc(2u * (size_t)v * sizeof(raw_edge));
        CHECK(edges != NULL);
        size_t ne = 0u;
        for (uint32_t u = 1u; u < v; u++) {
            edges[ne++] = (raw_edge){0u, u, 1.0f};
            edges[ne++] = (raw_edge){u, 0u, 1.0f};
        }
        test_csr g;
        csr_from_edges(v, edges, ne, BM_GRAPH_UNDIRECTED | BM_GRAPH_SIMPLE, 0, 0,
                       &g);
        free(edges);
        uint32_t *ref = malloc((size_t)v * sizeof(uint32_t));
        uint32_t ref_nc = 0u;
        CHECK(ref != NULL);
        if (ref != NULL) {
            ref_cc(&g, ref, &ref_nc);
            bm_gpu_graph *gg = NULL;
            CHECK(bm_gpu_graph_create((__bridge void *)dev, (__bridge void *)q,
                                      BM_GRAPH_AUTO, &g.desc, g.rp, g.ci, g.wt,
                                      &gg, NULL, 0u) == BM_OK);
            if (gg != NULL) {
                id<MTLBuffer> cb =
                    [dev newBufferWithLength:(size_t)v * sizeof(uint32_t)
                                     options:MTLResourceStorageModeShared];
                bm_graph_cc_info ci = {0};
                CHECK(bm_gpu_graph_cc(gg, (__bridge void *)cb, &ci) == BM_OK);
                CHECK(ci.gpu_ns == 0.0);
                const uint32_t *comp = (const uint32_t *)cb.contents;
                int bad = 0;
                for (uint32_t u = 0u; u < v; u++) {
                    if (comp[u] != ref[u]) {
                        bad++;
                    }
                }
                CHECK(bad == 0);
                CHECK(ci.n_components == ref_nc);
                bm_gpu_graph_free(gg);
            }
            free(ref);
        }
        csr_free(&g);
    }

    // A 2^20-vertex 16-arms-per-vertex random graph is 1.6x faster on the GPU
    // (16.8M arcs), so AUTO takes it and the labels still match.
    {
        test_csr g;
        make_er(1048576u, 8u, 5150ull, &g);
        const uint32_t v = g.desc.n_vertices;
        uint32_t *ref = malloc((size_t)v * sizeof(uint32_t));
        uint32_t ref_nc = 0u;
        CHECK(ref != NULL);
        if (ref != NULL) {
            ref_cc(&g, ref, &ref_nc);
            bm_gpu_graph *gg = NULL;
            CHECK(bm_gpu_graph_create((__bridge void *)dev, (__bridge void *)q,
                                      BM_GRAPH_AUTO, &g.desc, g.rp, g.ci, g.wt,
                                      &gg, NULL, 0u) == BM_OK);
            if (gg != NULL) {
                id<MTLBuffer> cb =
                    [dev newBufferWithLength:(size_t)v * sizeof(uint32_t)
                                     options:MTLResourceStorageModeShared];
                bm_graph_cc_info ci = {0};
                CHECK(bm_gpu_graph_cc(gg, (__bridge void *)cb, &ci) == BM_OK);
                CHECK(g.desc.n_edges >= 12582912u);
                CHECK(ci.gpu_ns > 0.0);
                const uint32_t *comp = (const uint32_t *)cb.contents;
                int bad = 0;
                for (uint32_t u = 0u; u < v; u++) {
                    if (comp[u] != ref[u]) {
                        bad++;
                    }
                }
                if (bad != 0) {
                    fprintf(stderr, "AUTO CC GPU mismatch: %d/%u\n", bad, v);
                }
                CHECK(bad == 0);
                CHECK(ci.n_components == ref_nc);
                bm_gpu_graph_free(gg);
            }
            free(ref);
        }
        csr_free(&g);
    }

    // A 2^20-vertex 4-arms-per-vertex random graph (8.4M arcs) is 1.9x faster on
    // the GPU: its mean arc span is V/3, so the locality cut admits it and AUTO
    // must not answer it on the CPU.
    {
        test_csr g;
        make_er(1048576u, 4u, 5151ull, &g);
        const uint32_t v = g.desc.n_vertices;
        uint32_t *ref = malloc((size_t)v * sizeof(uint32_t));
        uint32_t ref_nc = 0u;
        CHECK(ref != NULL);
        if (ref != NULL) {
            ref_cc(&g, ref, &ref_nc);
            bm_gpu_graph *gg = NULL;
            CHECK(bm_gpu_graph_create((__bridge void *)dev, (__bridge void *)q,
                                      BM_GRAPH_AUTO, &g.desc, g.rp, g.ci, g.wt,
                                      &gg, NULL, 0u) == BM_OK);
            if (gg != NULL) {
                id<MTLBuffer> cb =
                    [dev newBufferWithLength:(size_t)v * sizeof(uint32_t)
                                     options:MTLResourceStorageModeShared];
                bm_graph_cc_info ci = {0};
                CHECK(bm_gpu_graph_cc(gg, (__bridge void *)cb, &ci) == BM_OK);
                CHECK(ci.gpu_ns > 0.0);
                const uint32_t *comp = (const uint32_t *)cb.contents;
                int bad = 0;
                for (uint32_t u = 0u; u < v; u++) {
                    if (comp[u] != ref[u]) {
                        bad++;
                    }
                }
                CHECK(bad == 0);
                CHECK(ci.n_components == ref_nc);
                bm_gpu_graph_free(gg);
            }
            free(ref);
        }
        csr_free(&g);
    }

    // A 2^21-vertex chain has enough arcs to clear the size floor and no hub
    // rows, but its arcs stay inside V/4: the CPU engine is 1.8x faster, so AUTO
    // must answer it on the CPU.
    {
        test_csr g;
        make_chain(1u << 21, 0, &g);
        const uint32_t v = g.desc.n_vertices;
        uint32_t *ref = malloc((size_t)v * sizeof(uint32_t));
        uint32_t ref_nc = 0u;
        CHECK(ref != NULL);
        if (ref != NULL) {
            ref_cc(&g, ref, &ref_nc);
            bm_gpu_graph *gg = NULL;
            CHECK(bm_gpu_graph_create((__bridge void *)dev, (__bridge void *)q,
                                      BM_GRAPH_AUTO, &g.desc, g.rp, g.ci, g.wt,
                                      &gg, NULL, 0u) == BM_OK);
            if (gg != NULL) {
                id<MTLBuffer> cb =
                    [dev newBufferWithLength:(size_t)v * sizeof(uint32_t)
                                     options:MTLResourceStorageModeShared];
                bm_graph_cc_info ci = {0};
                CHECK(bm_gpu_graph_cc(gg, (__bridge void *)cb, &ci) == BM_OK);
                CHECK(ci.gpu_ns == 0.0);
                const uint32_t *comp = (const uint32_t *)cb.contents;
                int bad = 0;
                for (uint32_t u = 0u; u < v; u++) {
                    if (comp[u] != ref[u]) {
                        bad++;
                    }
                }
                CHECK(bad == 0);
                CHECK(ci.n_components == ref_nc);
                bm_gpu_graph_free(gg);
            }
            free(ref);
        }
        csr_free(&g);
    }
}

static void run_hw_tests(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "no Metal device available\n");
            g_failures++;
            return;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil);
        if (q == nil) {
            return;
        }

        test_gpu_topologies_and_hetero(dev, q);
        test_gpu_auto_cc_cut(dev, q);
        test_gpu_encode_canaries(dev, q);
        test_gpu_private_matrix(dev, q);
        test_gpu_tsan_stress(dev, q);
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        run_hw_tests();
    } else {
        test_validation();
        test_cpu_topologies();
        test_accelerate_pagerank_parity();
        test_cpu_tsan_stress();
        test_cpu_sssp_pool_same_bin();
    }
    if (g_failures != 0) {
        fprintf(stderr, "test_graph: %d check(s) failed\n", g_failures);
        return EXIT_FAILURE;
    }
    printf("test_graph (%s): all checks passed\n",
           (argc > 1 && strcmp(argv[1], "hw") == 0) ? "hw" : "cpu");
    return EXIT_SUCCESS;
}
