// SPDX-License-Identifier: Apache-2.0
#pragma STDC FP_CONTRACT OFF

#include <arm_neon.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/dss.h>
#include <baremetal/sme.h>

#include "linalg_pool.h"

#define DSS_ND_LEAF 160u
#define DSS_ND_MIN_SPECTRAL 48u
#define DSS_COARSE_TARGET 96u
#define DSS_MAX_RAM_BYTES ((uint64_t)6u << 30)
#define DSS_NONE 0xffffffffu
#define DSS_SME_MIN_FLOPS 2.0e6
#define DSS_OUTER_BLOCK 256u
#define DSS_TRI_CHUNK 256u
#define DSS_ROW_CHUNK 64u

// ---------------------------------------------------------------------------
// Threads, allocation and parameter checks
// ---------------------------------------------------------------------------

static pthread_once_t g_dss_cores_once = PTHREAD_ONCE_INIT;
static uint32_t g_dss_cores = 1u;

static void detect_dss_cores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_DSS_MAX_THREADS) cores = BM_DSS_MAX_THREADS;
    if (cores > BM_POOL_MAX_CHUNKS) cores = BM_POOL_MAX_CHUNKS;
    g_dss_cores = cores;
}

static uint32_t dss_cores(void)
{
    pthread_once(&g_dss_cores_once, detect_dss_cores);
    return g_dss_cores;
}

static uint32_t resolve_threads(const bm_dss_params *p)
{
    uint32_t t = (p == NULL || p->threads == 0u) ? dss_cores() : p->threads;
    if (t > BM_DSS_MAX_THREADS) t = BM_DSS_MAX_THREADS;
    return t < 1u ? 1u : t;
}

static void *dss_alloc(size_t bytes)
{
    if (bytes == 0u) bytes = 64u;
    if (bytes > SIZE_MAX - 127u) return NULL;
    bytes = (bytes + 127u) & ~(size_t)127u;
    void *p = NULL;
    if (posix_memalign(&p, 128u, bytes) != 0) return NULL;
    return p;
}

static void *dss_calloc(size_t count, size_t elem)
{
    if (elem != 0u && count > SIZE_MAX / elem) return NULL;
    void *p = dss_alloc(count * elem);
    if (p != NULL) memset(p, 0, count * elem == 0u ? 64u : count * elem);
    return p;
}

bm_status bm_dss_params_check(const bm_dss_params *params)
{
    if (params == NULL) return BM_OK;
    if (params->threads > BM_DSS_MAX_THREADS) return BM_ERR_RANGE;
    if ((params->flags & ~(uint32_t)(BM_DSS_FLAG_ALLOW_SINGULAR |
                                      BM_DSS_FLAG_UNIT_DIAG)) != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_dss_factor_desc_check(const bm_dss_factor_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->batch == 0u) return BM_ERR_ARG;
    if (desc->batch > BM_DSS_MAX_BATCH) return BM_ERR_RANGE;
    if ((desc->flags & ~(uint32_t)BM_DSS_FLAG_ALLOW_SINGULAR) != 0u) {
        return BM_ERR_ARG;
    }
    if (isnan(desc->pivot_tau) || desc->pivot_tau < 0.0f ||
        desc->pivot_tau > 1.0f) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_dss_solve_desc_check(const bm_dss_solve_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->batch == 0u || desc->nrhs == 0u || desc->flags != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->batch > BM_DSS_MAX_BATCH || desc->nrhs > BM_DSS_MAX_RHS ||
        desc->refine > BM_DSS_MAX_REFINE) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_dss_trsv_desc_check(const bm_dss_trsv_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->batch == 0u || desc->nrhs == 0u || desc->op > BM_DSS_TRSV_U ||
        (desc->flags & ~(uint32_t)BM_DSS_FLAG_UNIT_DIAG) != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->batch > BM_DSS_MAX_BATCH || desc->nrhs > BM_DSS_MAX_RHS ||
        desc->refine > BM_DSS_MAX_REFINE) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Undirected graphs without self loops (CSR, both directions stored)
// ---------------------------------------------------------------------------

typedef struct dss_graph {
    uint32_t n;
    uint32_t *xadj;
    uint32_t *adj;
} dss_graph;

static void graph_free(dss_graph *g)
{
    free(g->xadj);
    free(g->adj);
    g->xadj = NULL;
    g->adj = NULL;
    g->n = 0u;
}

// Symmetric graph of a CSR pattern: for symmetric kinds the pattern is the
// lower triangle, for LU the full pattern; either way the graph is A + A^T
// without the diagonal, each adjacency list sorted and unique.
static bm_status graph_from_pattern(uint32_t n, const uint32_t *rowptr,
                                    const uint32_t *colidx, dss_graph *g)
{
    memset(g, 0, sizeof *g);
    uint32_t *deg = (uint32_t *)dss_calloc((size_t)n + 1u, sizeof(uint32_t));
    if (deg == NULL) return BM_ERR_MEMORY;
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t k = rowptr[i]; k < rowptr[i + 1u]; k++) {
            const uint32_t j = colidx[k];
            if (j == i) continue;
            deg[i]++;
            deg[j]++;
        }
    }
    uint32_t *xadj = (uint32_t *)dss_alloc(((size_t)n + 1u) * sizeof(uint32_t));
    uint64_t total = 0u;
    for (uint32_t i = 0u; i < n; i++) total += deg[i];
    uint32_t *adj = (uint32_t *)dss_alloc((size_t)(total + 1u) * sizeof(uint32_t));
    if (xadj == NULL || adj == NULL) {
        free(deg);
        free(xadj);
        free(adj);
        return BM_ERR_MEMORY;
    }
    xadj[0] = 0u;
    for (uint32_t i = 0u; i < n; i++) xadj[i + 1u] = xadj[i] + deg[i];
    for (uint32_t i = 0u; i < n; i++) deg[i] = xadj[i];
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t k = rowptr[i]; k < rowptr[i + 1u]; k++) {
            const uint32_t j = colidx[k];
            if (j == i) continue;
            adj[deg[i]++] = j;
            adj[deg[j]++] = i;
        }
    }
    // Sort each list (insertion sort on short lists, merge otherwise) and
    // drop duplicates that an unsymmetric pattern makes.
    uint32_t *mark = deg;
    for (uint32_t i = 0u; i < n; i++) mark[i] = DSS_NONE;
    uint32_t out = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        const uint32_t b = xadj[i], e = xadj[i + 1u];
        const uint32_t start = out;
        for (uint32_t k = b; k < e; k++) {
            const uint32_t j = adj[k];
            if (mark[j] == i) continue;
            mark[j] = i;
            adj[out++] = j;
        }
        uint32_t *l = adj + start;
        const uint32_t len = out - start;
        for (uint32_t a = 1u; a < len; a++) {
            const uint32_t v = l[a];
            uint32_t c = a;
            while (c > 0u && l[c - 1u] > v) {
                l[c] = l[c - 1u];
                c--;
            }
            l[c] = v;
        }
        xadj[i] = start;
    }
    xadj[n] = out;
    free(deg);
    g->n = n;
    g->xadj = xadj;
    g->adj = adj;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Reverse Cuthill-McKee
// ---------------------------------------------------------------------------

// Breadth-first levels from root over vertices whose comp[] equals tag.
// Returns the number of levels; order receives the visited vertices.
static uint32_t bfs_levels(const dss_graph *g, uint32_t root,
                           const uint32_t *comp, uint32_t tag, uint32_t *dist,
                           uint32_t *order, uint32_t *count_out,
                           uint32_t *last_level_start)
{
    uint32_t head = 0u, tail = 0u;
    order[tail++] = root;
    dist[root] = 0u;
    uint32_t levels = 1u, lstart = 0u;
    while (head < tail) {
        const uint32_t v = order[head++];
        for (uint32_t k = g->xadj[v]; k < g->xadj[v + 1u]; k++) {
            const uint32_t w = g->adj[k];
            if (comp[w] != tag || dist[w] != DSS_NONE) continue;
            dist[w] = dist[v] + 1u;
            if (dist[w] + 1u > levels) {
                levels = dist[w] + 1u;
                lstart = tail;
            }
            order[tail++] = w;
        }
    }
    *count_out = tail;
    if (last_level_start != NULL) *last_level_start = lstart;
    return levels;
}

// A pseudo-peripheral vertex of the component holding start: repeated BFS
// from the lowest-degree vertex of the last level until the eccentricity
// stops growing.
static uint32_t pseudo_peripheral(const dss_graph *g, uint32_t start,
                                  const uint32_t *comp, uint32_t tag,
                                  uint32_t *dist, uint32_t *order)
{
    uint32_t root = start, ecc = 0u;
    for (int it = 0; it < 8; it++) {
        uint32_t cnt = 0u, ls = 0u;
        const uint32_t lev =
            bfs_levels(g, root, comp, tag, dist, order, &cnt, &ls);
        for (uint32_t i = 0u; i < cnt; i++) dist[order[i]] = DSS_NONE;
        if (lev <= ecc) break;
        ecc = lev;
        uint32_t best = order[ls], bdeg = DSS_NONE;
        for (uint32_t i = ls; i < cnt; i++) {
            const uint32_t v = order[i];
            const uint32_t d = g->xadj[v + 1u] - g->xadj[v];
            if (d < bdeg) {
                bdeg = d;
                best = v;
            }
        }
        if (best == root) break;
        root = best;
    }
    return root;
}

static bm_status order_rcm(const dss_graph *g, uint32_t *perm)
{
    const uint32_t n = g->n;
    uint32_t *dist = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    uint32_t *comp = (uint32_t *)dss_calloc(n, sizeof(uint32_t));
    uint32_t *tmp = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    if (dist == NULL || comp == NULL || tmp == NULL) {
        free(dist);
        free(comp);
        free(tmp);
        return BM_ERR_MEMORY;
    }
    for (uint32_t i = 0u; i < n; i++) dist[i] = DSS_NONE;
    uint32_t out = 0u;
    for (uint32_t s = 0u; s < n; s++) {
        if (comp[s] != 0u) continue;
        // Tag the component with 1 using a BFS, then order it.
        uint32_t cnt = 0u;
        bfs_levels(g, s, comp, 0u, dist, tmp, &cnt, NULL);
        for (uint32_t i = 0u; i < cnt; i++) {
            comp[tmp[i]] = 1u;
            dist[tmp[i]] = DSS_NONE;
        }
        uint32_t best = s, bdeg = DSS_NONE;
        for (uint32_t i = 0u; i < cnt; i++) {
            const uint32_t v = tmp[i];
            const uint32_t d = g->xadj[v + 1u] - g->xadj[v];
            if (d < bdeg) {
                bdeg = d;
                best = v;
            }
        }
        const uint32_t root = pseudo_peripheral(g, best, comp, 1u, dist, tmp);
        // Cuthill-McKee: visit neighbours in increasing degree.
        uint32_t head = out, tail = out;
        perm[tail++] = root;
        comp[root] = 2u;
        while (head < tail) {
            const uint32_t v = perm[head++];
            const uint32_t first = tail;
            for (uint32_t k = g->xadj[v]; k < g->xadj[v + 1u]; k++) {
                const uint32_t w = g->adj[k];
                if (comp[w] != 1u) continue;
                comp[w] = 2u;
                perm[tail++] = w;
            }
            for (uint32_t a = first + 1u; a < tail; a++) {
                const uint32_t v2 = perm[a];
                const uint32_t d2 = g->xadj[v2 + 1u] - g->xadj[v2];
                uint32_t c = a;
                while (c > first) {
                    const uint32_t u = perm[c - 1u];
                    const uint32_t du = g->xadj[u + 1u] - g->xadj[u];
                    if (du < d2 || (du == d2 && u < v2)) break;
                    perm[c] = u;
                    c--;
                }
                perm[c] = v2;
            }
        }
        out = tail;
    }
    for (uint32_t i = 0u; i < n / 2u; i++) {
        const uint32_t t = perm[i];
        perm[i] = perm[n - 1u - i];
        perm[n - 1u - i] = t;
    }
    free(dist);
    free(comp);
    free(tmp);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Approximate minimum degree on the quotient graph
// ---------------------------------------------------------------------------
//
// Every vertex is a variable (still to be eliminated), an element (an
// eliminated variable that stands for the clique it created) or dead
// (absorbed). A variable's list holds its adjacent elements first (elen of
// them) and then its adjacent variables; an element's list holds the
// variables of its clique. Indistinguishable variables merge into
// supervariables of weight nv and are eliminated together. The degree kept
// for each variable is the bound
//   d_i <= min(n - k, d_i + |Lp \ i|, |A_i \ i| + |Lp \ i| + sum |Le \ Lp|),
// with the |Le \ Lp| found once per pivot by scanning Lp's elements.

enum { AMD_VAR = 0, AMD_ELEMENT = 1, AMD_DEAD = 2 };

typedef struct amd_state {
    uint32_t n;
    uint32_t *iw;
    size_t iwlen;
    size_t pfree;
    uint32_t *pe;     // list start in iw
    uint32_t *len;    // list length
    uint32_t *elen;   // elements at the head of a variable's list
    uint32_t *nv;     // supervariable weight (0 once merged)
    uint32_t *deg;    // variable: approximate degree; element: |Le| weighted
    uint32_t *w;      // per element scratch, tagged with wflg
    uint8_t *kind;
    uint32_t *head;   // degree buckets
    uint32_t *next;
    uint32_t *prev;
    uint32_t *hnext;  // supervariable hash chains (reused as merge links)
    uint32_t *merged; // next member of a supervariable chain
    uint32_t *mark;
    uint32_t *lp;     // scratch for the pivot's new list
    uint32_t *tl;     // scratch for one rewritten variable list
    uint64_t *cbuf;   // compaction order
    uint32_t wflg;
    uint32_t mindeg;
} amd_state;

static void amd_bucket_remove(amd_state *a, uint32_t i)
{
    const uint32_t d = a->deg[i];
    if (a->prev[i] != DSS_NONE) {
        a->next[a->prev[i]] = a->next[i];
    } else {
        a->head[d] = a->next[i];
    }
    if (a->next[i] != DSS_NONE) a->prev[a->next[i]] = a->prev[i];
    a->next[i] = DSS_NONE;
    a->prev[i] = DSS_NONE;
}

static void amd_bucket_insert(amd_state *a, uint32_t i)
{
    const uint32_t d = a->deg[i];
    a->next[i] = a->head[d];
    a->prev[i] = DSS_NONE;
    if (a->head[d] != DSS_NONE) a->prev[a->head[d]] = i;
    a->head[d] = i;
    if (d < a->mindeg) a->mindeg = d;
}

static int cmp_u64(const void *a, const void *b)
{
    const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

// Moves every live list to the front of iw, in order of start.
static void amd_compact(amd_state *a)
{
    const uint32_t n = a->n;
    uint64_t *ord = a->cbuf;
    uint32_t cnt = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        if (a->kind[i] != AMD_DEAD && a->len[i] > 0u) {
            ord[cnt++] = ((uint64_t)a->pe[i] << 32) | i;
        }
    }
    qsort(ord, cnt, sizeof(uint64_t), cmp_u64);
    size_t dst = 0u;
    for (uint32_t s = 0u; s < cnt; s++) {
        const uint32_t i = (uint32_t)ord[s];
        const size_t src = a->pe[i];
        if (src != dst) {
            memmove(a->iw + dst, a->iw + src,
                    (size_t)a->len[i] * sizeof(uint32_t));
        }
        a->pe[i] = (uint32_t)dst;
        dst += a->len[i];
    }
    a->pfree = dst;
}

static void amd_bump_wflg(amd_state *a)
{
    if (a->wflg >= 0x7fffffffu - a->n * 2u) {
        for (uint32_t i = 0u; i < a->n; i++) {
            if (a->w[i] != 0u) a->w[i] = 1u;
        }
        a->wflg = 2u;
    }
}

// Elimination order of g (perm[k] = vertex eliminated k-th).
static bm_status order_amd(const dss_graph *g, uint32_t *perm)
{
    const uint32_t n = g->n;
    if (n == 0u) return BM_OK;
    const size_t nnz = g->xadj[n];
    amd_state A;
    memset(&A, 0, sizeof A);
    A.n = n;
    A.iwlen = nnz + nnz / 4u + 8u * (size_t)n + 64u;
    A.iw = (uint32_t *)dss_alloc(A.iwlen * sizeof(uint32_t));
    const size_t vb = (size_t)n * sizeof(uint32_t);
    A.pe = (uint32_t *)dss_alloc(vb);
    A.len = (uint32_t *)dss_alloc(vb);
    A.elen = (uint32_t *)dss_alloc(vb);
    A.nv = (uint32_t *)dss_alloc(vb);
    A.deg = (uint32_t *)dss_alloc(vb);
    A.w = (uint32_t *)dss_alloc(vb);
    A.kind = (uint8_t *)dss_alloc(n);
    A.head = (uint32_t *)dss_alloc(vb + 4u);
    A.next = (uint32_t *)dss_alloc(vb);
    A.prev = (uint32_t *)dss_alloc(vb);
    A.hnext = (uint32_t *)dss_alloc(vb);
    A.merged = (uint32_t *)dss_alloc(vb);
    A.mark = (uint32_t *)dss_alloc(vb);
    A.lp = (uint32_t *)dss_alloc(vb + 4u);
    A.tl = (uint32_t *)dss_alloc(vb + 8u);
    A.cbuf = (uint64_t *)dss_alloc((size_t)n * sizeof(uint64_t) + 8u);
    uint32_t *hhead = (uint32_t *)dss_alloc(vb + 4u);
    uint32_t *hkey = (uint32_t *)dss_alloc(vb);
    bm_status st = BM_OK;
    if (A.iw == NULL || A.pe == NULL || A.len == NULL || A.elen == NULL ||
        A.nv == NULL || A.deg == NULL || A.w == NULL || A.kind == NULL ||
        A.head == NULL || A.next == NULL || A.prev == NULL ||
        A.hnext == NULL || A.merged == NULL || A.mark == NULL ||
        A.lp == NULL || A.tl == NULL || A.cbuf == NULL || hhead == NULL ||
        hkey == NULL) {
        st = BM_ERR_MEMORY;
        goto done;
    }
    memcpy(A.iw, g->adj, nnz * sizeof(uint32_t));
    A.pfree = nnz;
    for (uint32_t i = 0u; i < n; i++) {
        A.pe[i] = g->xadj[i];
        A.len[i] = g->xadj[i + 1u] - g->xadj[i];
        A.elen[i] = 0u;
        A.nv[i] = 1u;
        A.deg[i] = A.len[i];
        A.w[i] = 1u;
        A.kind[i] = AMD_VAR;
        A.head[i] = DSS_NONE;
        A.next[i] = DSS_NONE;
        A.prev[i] = DSS_NONE;
        A.merged[i] = DSS_NONE;
        A.mark[i] = 0u;
        hhead[i] = DSS_NONE;
    }
    A.head[n] = DSS_NONE;
    A.wflg = 2u;
    A.mindeg = n;
    for (uint32_t i = 0u; i < n; i++) amd_bucket_insert(&A, i);

    uint32_t nel = 0u, out = 0u, stamp = 0u;
    while (nel < n) {
        // Pivot: a variable of least approximate degree.
        while (A.mindeg < n && A.head[A.mindeg] == DSS_NONE) A.mindeg++;
        if (A.mindeg >= n) {
            // Only variables of degree n can remain; their bucket is head[n].
            A.mindeg = n;
        }
        uint32_t p = A.head[A.mindeg];
        if (p == DSS_NONE) {
            st = BM_ERR_FORMAT;
            goto done;
        }
        amd_bucket_remove(&A, p);
        const uint32_t nvp = A.nv[p];
        nel += nvp;
        perm[out++] = p;
        for (uint32_t m = A.merged[p]; m != DSS_NONE; m = A.merged[m]) {
            perm[out++] = m;
        }
        A.nv[p] = 0u;

        // Lp = union of the cliques of p's elements and p's variables.
        stamp++;
        if (stamp == 0u) {
            memset(A.mark, 0, (size_t)n * sizeof(uint32_t));
            stamp = 1u;
        }
        A.mark[p] = stamp;
        uint32_t lpn = 0u, degp = 0u;
        const uint32_t pe_p = A.pe[p], len_p = A.len[p], elen_p = A.elen[p];
        for (uint32_t t = 0u; t < len_p; t++) {
            const uint32_t x = A.iw[pe_p + t];
            if (t < elen_p) {
                if (A.kind[x] != AMD_ELEMENT) continue;
                const uint32_t pe_e = A.pe[x], len_e = A.len[x];
                for (uint32_t u = 0u; u < len_e; u++) {
                    const uint32_t i = A.iw[pe_e + u];
                    if (A.kind[i] != AMD_VAR || A.nv[i] == 0u ||
                        A.mark[i] == stamp) {
                        continue;
                    }
                    A.mark[i] = stamp;
                    A.lp[lpn++] = i;
                    degp += A.nv[i];
                }
                A.kind[x] = AMD_DEAD;
                A.len[x] = 0u;
            } else {
                const uint32_t i = x;
                if (A.kind[i] != AMD_VAR || A.nv[i] == 0u ||
                    A.mark[i] == stamp) {
                    continue;
                }
                A.mark[i] = stamp;
                A.lp[lpn++] = i;
                degp += A.nv[i];
            }
        }
        // p becomes an element holding Lp.
        A.kind[p] = AMD_ELEMENT;
        A.len[p] = 0u;
        A.elen[p] = 0u;
        if (A.pfree + lpn + 1u > A.iwlen) {
            amd_compact(&A);
            if (A.pfree + lpn + 1u > A.iwlen) {
                st = BM_ERR_MEMORY;
                goto done;
            }
        }
        A.pe[p] = (uint32_t)A.pfree;
        memcpy(A.iw + A.pfree, A.lp, (size_t)lpn * sizeof(uint32_t));
        A.len[p] = lpn;
        A.pfree += lpn;
        A.deg[p] = degp;
        for (uint32_t t = 0u; t < lpn; t++) amd_bucket_remove(&A, A.lp[t]);

        // |Le \ Lp| for every element e adjacent to Lp.
        amd_bump_wflg(&A);
        const uint32_t wflg = A.wflg;
        for (uint32_t t = 0u; t < lpn; t++) {
            const uint32_t i = A.lp[t];
            const uint32_t pe_i = A.pe[i], el_i = A.elen[i];
            for (uint32_t u = 0u; u < el_i; u++) {
                const uint32_t e = A.iw[pe_i + u];
                if (A.kind[e] != AMD_ELEMENT || e == p) continue;
                if (A.w[e] < wflg) A.w[e] = A.deg[e] + wflg;
                A.w[e] -= A.nv[i];
            }
        }

        // Degree update, list pruning and the hash of each new list.
        const uint32_t remaining = n - nel;
        uint32_t nh = 0u;
        for (uint32_t t = 0u; t < lpn; t++) {
            const uint32_t i = A.lp[t];
            const uint32_t pe_i = A.pe[i], len_i = A.len[i], el_i = A.elen[i];
            uint32_t newlen = 0u, newel = 0u;
            uint64_t dext = 0u;
            uint64_t hash = p;
            uint32_t *tl = A.tl;
            tl[newlen++] = p;
            newel = 1u;
            for (uint32_t u = 0u; u < el_i; u++) {
                const uint32_t e = A.iw[pe_i + u];
                if (A.kind[e] != AMD_ELEMENT || e == p) continue;
                const uint32_t we = A.w[e] - wflg;
                if (we == 0u) {
                    // Aggressive absorption: Le is inside Lp.
                    A.kind[e] = AMD_DEAD;
                    A.len[e] = 0u;
                    continue;
                }
                dext += we;
                tl[newlen++] = e;
                newel++;
                hash += e;
            }
            for (uint32_t u = el_i; u < len_i; u++) {
                const uint32_t j = A.iw[pe_i + u];
                if (A.kind[j] != AMD_VAR || A.nv[j] == 0u) continue;
                if (A.mark[j] == stamp) continue;  // covered by element p
                dext += A.nv[j];
                tl[newlen++] = j;
                hash += j;
            }
            if (newlen <= len_i) {
                memcpy(A.iw + pe_i, tl, (size_t)newlen * sizeof(uint32_t));
            } else {
                if (A.pfree + newlen > A.iwlen) {
                    A.len[i] = 0u;
                    amd_compact(&A);
                    if (A.pfree + newlen > A.iwlen) {
                        st = BM_ERR_MEMORY;
                        goto done;
                    }
                }
                A.pe[i] = (uint32_t)A.pfree;
                memcpy(A.iw + A.pfree, tl, (size_t)newlen * sizeof(uint32_t));
                A.pfree += newlen;
            }
            A.len[i] = newlen;
            A.elen[i] = newel;
            const uint64_t lpi = (uint64_t)degp - A.nv[i];
            uint64_t d = (uint64_t)A.deg[i] + lpi;
            if (dext + lpi < d) d = dext + lpi;
            const uint64_t cap = remaining > A.nv[i] ? remaining - A.nv[i] : 0u;
            if (d > cap) d = cap;
            A.deg[i] = (uint32_t)d;
            if (newlen == 1u) {
                // Only p is adjacent: i is eliminated with p (mass elimination).
                A.kind[i] = AMD_DEAD;
                nel += A.nv[i];
                perm[out++] = i;
                for (uint32_t m = A.merged[i]; m != DSS_NONE; m = A.merged[m]) {
                    perm[out++] = m;
                }
                A.deg[p] -= A.nv[i];
                A.nv[i] = 0u;
                A.len[i] = 0u;
                continue;
            }
            const uint32_t h = (uint32_t)(hash % (uint64_t)n);
            hkey[i] = h;
            A.hnext[i] = hhead[h];
            hhead[h] = i;
            A.lp[nh++] = i;
        }

        // Supervariables: variables with identical lists merge.
        for (uint32_t t = 0u; t < nh; t++) {
            const uint32_t i = A.lp[t];
            if (A.nv[i] == 0u) continue;
            const uint32_t h = hkey[i];
            if (hhead[h] == DSS_NONE) continue;
            // Compare i against later chain members.
            stamp++;
            if (stamp == 0u) {
                memset(A.mark, 0, (size_t)n * sizeof(uint32_t));
                stamp = 1u;
            }
            for (uint32_t u = 0u; u < A.len[i]; u++) A.mark[A.iw[A.pe[i] + u]] = stamp;
            for (uint32_t j = A.hnext[i]; j != DSS_NONE; j = A.hnext[j]) {
                if (A.nv[j] == 0u || hkey[j] != h) continue;
                if (A.len[j] != A.len[i] || A.elen[j] != A.elen[i]) continue;
                int same = 1;
                for (uint32_t u = 0u; u < A.len[j]; u++) {
                    if (A.mark[A.iw[A.pe[j] + u]] != stamp) {
                        same = 0;
                        break;
                    }
                }
                if (!same) continue;
                // Merge j into i.
                A.nv[i] += A.nv[j];
                A.nv[j] = 0u;
                A.kind[j] = AMD_DEAD;
                A.len[j] = 0u;
                uint32_t tail = i;
                while (A.merged[tail] != DSS_NONE) tail = A.merged[tail];
                A.merged[tail] = j;
            }
        }
        for (uint32_t t = 0u; t < nh; t++) hhead[hkey[A.lp[t]]] = DSS_NONE;
        // Reinsert the surviving variables of Lp and rebuild p's list.
        uint32_t keep = 0u;
        uint32_t degp2 = 0u;
        for (uint32_t t = 0u; t < nh; t++) {
            const uint32_t i = A.lp[t];
            if (A.nv[i] == 0u) continue;
            const uint32_t remaining2 = n - nel;
            uint32_t d = A.deg[i];
            const uint32_t cap = remaining2 > A.nv[i] ? remaining2 - A.nv[i] : 0u;
            if (d > cap) d = cap;
            A.deg[i] = d;
            amd_bucket_insert(&A, i);
            A.iw[A.pe[p] + keep++] = i;
            degp2 += A.nv[i];
        }
        A.len[p] = keep;
        A.deg[p] = degp2;
        if (keep == 0u) A.kind[p] = AMD_DEAD;
        A.wflg += n + 1u;
    }
    if (out != n) st = BM_ERR_FORMAT;
done:
    free(A.iw);
    free(A.pe);
    free(A.len);
    free(A.elen);
    free(A.nv);
    free(A.deg);
    free(A.w);
    free(A.kind);
    free(A.head);
    free(A.next);
    free(A.prev);
    free(A.hnext);
    free(A.merged);
    free(A.mark);
    free(A.lp);
    free(A.tl);
    free(A.cbuf);
    free(hhead);
    free(hkey);
    return st;
}

// ---------------------------------------------------------------------------
// Nested dissection by multilevel spectral bisection
// ---------------------------------------------------------------------------
//
// Each subgraph is coarsened by heavy-edge matching down to about
// DSS_COARSE_TARGET vertices, the low eigenvectors of the weighted Laplacian
// (L y = lambda M y, M the vertex weights) are found densely there, and each
// finer level smooths and Rayleigh-Ritz refines the prolonged vectors. On a
// mesh the low eigenspace can be degenerate (a square has cos x and cos y), so
// the split direction is searched over that space: each candidate is a median
// split, scored by the vertex separator it needs. Separators are then thinned:
// a separator vertex with no neighbour on one side joins the other.

typedef struct wgraph {
    uint32_t n;
    uint32_t *xadj;
    uint32_t *adj;
    double *ew;
    double *vw;
} wgraph;

static void wgraph_free(wgraph *g)
{
    free(g->xadj);
    free(g->adj);
    free(g->ew);
    free(g->vw);
    memset(g, 0, sizeof *g);
}

// Heavy-edge matching contraction. Returns 0 when the graph barely shrinks.
static int wgraph_coarsen(const wgraph *f, wgraph *c, uint32_t *cmap)
{
    const uint32_t n = f->n;
    uint32_t *match = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    if (match == NULL) return 0;
    for (uint32_t i = 0u; i < n; i++) match[i] = DSS_NONE;
    uint32_t nc = 0u;
    for (uint32_t v = 0u; v < n; v++) {
        if (match[v] != DSS_NONE) continue;
        uint32_t best = DSS_NONE;
        double bw = -1.0;
        for (uint32_t k = f->xadj[v]; k < f->xadj[v + 1u]; k++) {
            const uint32_t u = f->adj[k];
            if (match[u] != DSS_NONE || u == v) continue;
            const double w = f->ew[k] - 1e-9 * (f->vw[u] + f->vw[v]);
            if (w > bw) {
                bw = w;
                best = u;
            }
        }
        match[v] = best == DSS_NONE ? v : best;
        if (best != DSS_NONE) match[best] = v;
        cmap[v] = nc;
        if (best != DSS_NONE) cmap[best] = nc;
        nc++;
    }
    if (nc * 10u > n * 9u || nc < 2u) {
        free(match);
        return 0;
    }
    memset(c, 0, sizeof *c);
    c->n = nc;
    c->xadj = (uint32_t *)dss_alloc(((size_t)nc + 1u) * sizeof(uint32_t));
    c->adj = (uint32_t *)dss_alloc(((size_t)f->xadj[n] + 1u) * sizeof(uint32_t));
    c->ew = (double *)dss_alloc(((size_t)f->xadj[n] + 1u) * sizeof(double));
    c->vw = (double *)dss_calloc(nc, sizeof(double));
    uint32_t *pos = (uint32_t *)dss_alloc((size_t)nc * sizeof(uint32_t));
    if (c->xadj == NULL || c->adj == NULL || c->ew == NULL || c->vw == NULL ||
        pos == NULL) {
        free(match);
        free(pos);
        wgraph_free(c);
        return 0;
    }
    for (uint32_t i = 0u; i < nc; i++) pos[i] = DSS_NONE;
    uint32_t out = 0u, cv = 0u;
    for (uint32_t v = 0u; v < n; v++) {
        if (cmap[v] != cv) continue;
        const uint32_t start = out;
        c->xadj[cv] = start;
        const uint32_t m = match[v];
        const uint32_t members[2] = {v, m};
        const uint32_t cnt = (m == v) ? 1u : 2u;
        for (uint32_t t = 0u; t < cnt; t++) {
            const uint32_t x = members[t];
            c->vw[cv] += f->vw[x];
            for (uint32_t k = f->xadj[x]; k < f->xadj[x + 1u]; k++) {
                const uint32_t cu = cmap[f->adj[k]];
                if (cu == cv) continue;
                if (pos[cu] != DSS_NONE && pos[cu] >= start) {
                    c->ew[pos[cu]] += f->ew[k];
                } else {
                    pos[cu] = out;
                    c->adj[out] = cu;
                    c->ew[out] = f->ew[k];
                    out++;
                }
            }
        }
        for (uint32_t k = start; k < out; k++) pos[c->adj[k]] = DSS_NONE;
        cv++;
    }
    c->xadj[nc] = out;
    free(pos);
    free(match);
    return 1;
}

// Cyclic Jacobi eigen-decomposition of a dense symmetric n x n matrix (row
// major, destroyed). Eigenvectors are the columns of V, values in w.
static void jacobi_eig(double *a, uint32_t n, double *v, double *w)
{
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) v[i * n + j] = (i == j) ? 1.0 : 0.0;
    }
    for (int sweep = 0; sweep < 60; sweep++) {
        double off = 0.0, tot = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = 0u; j < n; j++) {
                const double x = a[i * n + j] * a[i * n + j];
                tot += x;
                if (i != j) off += x;
            }
        }
        if (off <= 1e-24 * (tot > 0.0 ? tot : 1.0)) break;
        for (uint32_t p = 0u; p + 1u < n; p++) {
            for (uint32_t q = p + 1u; q < n; q++) {
                const double apq = a[p * n + q];
                if (fabs(apq) < 1e-300) continue;
                const double app = a[p * n + p], aqq = a[q * n + q];
                const double theta = (aqq - app) / (2.0 * apq);
                const double t = (theta >= 0.0 ? 1.0 : -1.0) /
                                 (fabs(theta) + sqrt(theta * theta + 1.0));
                const double c = 1.0 / sqrt(t * t + 1.0), s = t * c;
                for (uint32_t k = 0u; k < n; k++) {
                    const double akp = a[k * n + p], akq = a[k * n + q];
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for (uint32_t k = 0u; k < n; k++) {
                    const double apk = a[p * n + k], aqk = a[q * n + k];
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for (uint32_t k = 0u; k < n; k++) {
                    const double vkp = v[k * n + p], vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    for (uint32_t i = 0u; i < n; i++) w[i] = a[i * n + i];
}

#define SPEC_K 3u

// (L y)_v for the weighted Laplacian.
static double lap_apply(const wgraph *g, const double *y, uint32_t v)
{
    double d = 0.0, s = 0.0;
    for (uint32_t k = g->xadj[v]; k < g->xadj[v + 1u]; k++) {
        d += g->ew[k];
        s += g->ew[k] * y[g->adj[k]];
    }
    return d * y[v] - s;
}

// M-orthonormalizes the k columns of Y (n x k, column major) against the
// constant vector and each other; then rotates them to the Ritz vectors of
// L. Returns how many independent columns remain.
static uint32_t ritz_refine(const wgraph *g, double *Y, uint32_t k,
                            double *lam)
{
    const uint32_t n = g->n;
    double msum = 0.0;
    for (uint32_t v = 0u; v < n; v++) msum += g->vw[v];
    uint32_t kk = 0u;
    for (uint32_t c = 0u; c < k; c++) {
        double *y = Y + (size_t)c * n;
        double mean = 0.0;
        for (uint32_t v = 0u; v < n; v++) mean += g->vw[v] * y[v];
        mean /= msum;
        for (uint32_t v = 0u; v < n; v++) y[v] -= mean;
        for (uint32_t pass = 0u; pass < 2u; pass++) {
            for (uint32_t b = 0u; b < kk; b++) {
                const double *z = Y + (size_t)b * n;
                double dot = 0.0;
                for (uint32_t v = 0u; v < n; v++) dot += g->vw[v] * y[v] * z[v];
                for (uint32_t v = 0u; v < n; v++) y[v] -= dot * z[v];
            }
        }
        double nrm = 0.0;
        for (uint32_t v = 0u; v < n; v++) nrm += g->vw[v] * y[v] * y[v];
        if (nrm <= 1e-28) continue;
        nrm = 1.0 / sqrt(nrm);
        double *dst = Y + (size_t)kk * n;
        for (uint32_t v = 0u; v < n; v++) dst[v] = y[v] * nrm;
        kk++;
    }
    if (kk == 0u) return 0u;
    double G[SPEC_K * SPEC_K], V[SPEC_K * SPEC_K], w[SPEC_K];
    for (uint32_t a = 0u; a < kk; a++) {
        for (uint32_t b = a; b < kk; b++) {
            double s = 0.0;
            const double *ya = Y + (size_t)a * n, *yb = Y + (size_t)b * n;
            for (uint32_t v = 0u; v < n; v++) s += ya[v] * lap_apply(g, yb, v);
            G[a * kk + b] = s;
            G[b * kk + a] = s;
        }
    }
    jacobi_eig(G, kk, V, w);
    // Sort ascending.
    uint32_t idx[SPEC_K];
    for (uint32_t a = 0u; a < kk; a++) idx[a] = a;
    for (uint32_t a = 1u; a < kk; a++) {
        const uint32_t t = idx[a];
        uint32_t c = a;
        while (c > 0u && w[idx[c - 1u]] > w[t]) {
            idx[c] = idx[c - 1u];
            c--;
        }
        idx[c] = t;
    }
    double *tmp = (double *)dss_alloc((size_t)n * kk * sizeof(double));
    if (tmp == NULL) return kk;
    for (uint32_t a = 0u; a < kk; a++) {
        double *t = tmp + (size_t)a * n;
        for (uint32_t v = 0u; v < n; v++) {
            double s = 0.0;
            for (uint32_t b = 0u; b < kk; b++) s += Y[(size_t)b * n + v] * V[b * kk + idx[a]];
            t[v] = s;
        }
        lam[a] = w[idx[a]];
    }
    memcpy(Y, tmp, (size_t)n * kk * sizeof(double));
    free(tmp);
    return kk;
}

// Low eigenvectors of g into Y (g->n x SPEC_K). Returns their count.
static uint32_t spectral_vectors(const wgraph *g, double *Y, double *lam,
                                 int depth)
{
    const uint32_t n = g->n;
    uint32_t *cmap = NULL;
    wgraph c;
    memset(&c, 0, sizeof c);
    if (n > DSS_COARSE_TARGET && depth < 40) {
        cmap = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
        if (cmap != NULL && wgraph_coarsen(g, &c, cmap)) {
            double *Yc = (double *)dss_alloc((size_t)c.n * SPEC_K * sizeof(double));
            uint32_t kc = 0u;
            if (Yc != NULL) kc = spectral_vectors(&c, Yc, lam, depth + 1);
            if (kc > 0u) {
                for (uint32_t a = 0u; a < kc; a++) {
                    for (uint32_t v = 0u; v < n; v++) {
                        Y[(size_t)a * n + v] = Yc[(size_t)a * c.n + cmap[v]];
                    }
                }
                free(Yc);
                wgraph_free(&c);
                free(cmap);
                // Smooth the prolonged vectors with damped Jacobi on L.
                double *t = (double *)dss_alloc((size_t)n * sizeof(double));
                if (t == NULL) return kc;
                uint32_t k = kc;
                for (int cycle = 0; cycle < 3; cycle++) {
                    for (uint32_t a = 0u; a < k; a++) {
                        double *y = Y + (size_t)a * n;
                        for (int it = 0; it < 4; it++) {
                            for (uint32_t v = 0u; v < n; v++) {
                                double d = 0.0;
                                for (uint32_t e = g->xadj[v]; e < g->xadj[v + 1u]; e++) d += g->ew[e];
                                const double ly = lap_apply(g, y, v);
                                t[v] = d > 0.0 ? y[v] - 0.5 * ly / d : y[v];
                            }
                            memcpy(y, t, (size_t)n * sizeof(double));
                        }
                    }
                    k = ritz_refine(g, Y, k, lam);
                    if (k == 0u) break;
                }
                free(t);
                return k;
            }
            free(Yc);
            wgraph_free(&c);
        }
        free(cmap);
        cmap = NULL;
    }
    // Dense: B = M^-1/2 L M^-1/2.
    if (n < 2u) return 0u;
    double *B = (double *)dss_calloc((size_t)n * n, sizeof(double));
    double *V = (double *)dss_alloc((size_t)n * n * sizeof(double));
    double *w = (double *)dss_alloc((size_t)n * sizeof(double));
    if (B == NULL || V == NULL || w == NULL) {
        free(B);
        free(V);
        free(w);
        return 0u;
    }
    for (uint32_t v = 0u; v < n; v++) {
        double d = 0.0;
        for (uint32_t k = g->xadj[v]; k < g->xadj[v + 1u]; k++) {
            const uint32_t u = g->adj[k];
            d += g->ew[k];
            B[(size_t)v * n + u] -= g->ew[k] / sqrt(g->vw[v] * g->vw[u]);
        }
        B[(size_t)v * n + v] += d / g->vw[v];
    }
    jacobi_eig(B, n, V, w);
    uint32_t *idx = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    if (idx == NULL) {
        free(B);
        free(V);
        free(w);
        return 0u;
    }
    for (uint32_t a = 0u; a < n; a++) idx[a] = a;
    for (uint32_t a = 1u; a < n; a++) {
        const uint32_t t = idx[a];
        uint32_t c2 = a;
        while (c2 > 0u && w[idx[c2 - 1u]] > w[t]) {
            idx[c2] = idx[c2 - 1u];
            c2--;
        }
        idx[c2] = t;
    }
    uint32_t k = n - 1u < SPEC_K ? n - 1u : SPEC_K;
    for (uint32_t a = 0u; a < k; a++) {
        const uint32_t col = idx[a + 1u];
        for (uint32_t v = 0u; v < n; v++) {
            Y[(size_t)a * n + v] = V[(size_t)v * n + col] / sqrt(g->vw[v]);
        }
        lam[a] = w[col];
    }
    free(idx);
    free(B);
    free(V);
    free(w);
    return ritz_refine(g, Y, k, lam);
}

// Quickselect: the value of rank r of f (copied into t).
static double select_rank(double *t, uint32_t n, uint32_t r)
{
    uint32_t lo = 0u, hi = n - 1u;
    while (lo < hi) {
        const double piv = t[lo + (hi - lo) / 2u];
        uint32_t i = lo, j = hi;
        while (i <= j) {
            while (t[i] < piv) i++;
            while (t[j] > piv) j--;
            if (i <= j) {
                const double x = t[i];
                t[i] = t[j];
                t[j] = x;
                i++;
                if (j == 0u) break;
                j--;
            }
        }
        if (r <= j) {
            hi = j;
        } else if (r >= i) {
            lo = i;
        } else {
            break;
        }
    }
    return t[r];
}

// side[v]: 0 or 1 by a median split of f (ties broken by index to balance).
static void median_split(const double *f, uint32_t n, double *t, uint8_t *side)
{
    memcpy(t, f, (size_t)n * sizeof(double));
    const uint32_t half = n / 2u;
    const double med = select_rank(t, n, half);
    uint32_t below = 0u;
    for (uint32_t v = 0u; v < n; v++) below += f[v] < med ? 1u : 0u;
    uint32_t need = half > below ? half - below : 0u;
    for (uint32_t v = 0u; v < n; v++) {
        if (f[v] < med) {
            side[v] = 0u;
        } else if (f[v] == med && need > 0u) {
            side[v] = 0u;
            need--;
        } else {
            side[v] = 1u;
        }
    }
}

// Turns a two-way split into a vertex separator (side 2) by taking the
// smaller boundary, then thins it. Returns the separator size.
static uint32_t make_separator(const dss_graph *g, uint8_t *side)
{
    const uint32_t n = g->n;
    uint32_t b0 = 0u, b1 = 0u;
    for (uint32_t v = 0u; v < n; v++) {
        for (uint32_t k = g->xadj[v]; k < g->xadj[v + 1u]; k++) {
            if (side[g->adj[k]] != side[v]) {
                if (side[v] == 0u) {
                    b0++;
                } else {
                    b1++;
                }
                break;
            }
        }
    }
    const uint8_t take = b0 <= b1 ? 0u : 1u;
    for (uint32_t v = 0u; v < n; v++) {
        if (side[v] != take) continue;
        for (uint32_t k = g->xadj[v]; k < g->xadj[v + 1u]; k++) {
            const uint8_t s = side[g->adj[k]];
            if (s != take && s != 2u) {
                side[v] = 2u;
                break;
            }
        }
    }
    uint32_t sep = 0u;
    for (int pass = 0; pass < 3; pass++) {
        sep = 0u;
        for (uint32_t v = 0u; v < n; v++) {
            if (side[v] != 2u) continue;
            int has0 = 0, has1 = 0;
            for (uint32_t k = g->xadj[v]; k < g->xadj[v + 1u]; k++) {
                const uint8_t s = side[g->adj[k]];
                if (s == 0u) has0 = 1;
                if (s == 1u) has1 = 1;
            }
            if (!has1) {
                side[v] = 0u;
            } else if (!has0) {
                side[v] = 1u;
            } else {
                sep++;
            }
        }
    }
    return sep;
}

// Bisects the connected graph g into side 0, side 1 and separator 2.
// Returns 0 if no useful separator was found.
static int spectral_bisect(const dss_graph *g, uint8_t *side)
{
    const uint32_t n = g->n;
    wgraph w;
    memset(&w, 0, sizeof w);
    w.n = n;
    w.xadj = g->xadj;
    w.adj = g->adj;
    w.ew = (double *)dss_alloc(((size_t)g->xadj[n] + 1u) * sizeof(double));
    w.vw = (double *)dss_alloc((size_t)n * sizeof(double));
    double *Y = (double *)dss_alloc((size_t)n * SPEC_K * sizeof(double));
    double *f = (double *)dss_alloc((size_t)n * sizeof(double));
    double *t = (double *)dss_alloc((size_t)n * sizeof(double));
    uint8_t *cand = (uint8_t *)dss_alloc(n);
    int ok = 0;
    if (w.ew == NULL || w.vw == NULL || Y == NULL || f == NULL || t == NULL ||
        cand == NULL) {
        goto out;
    }
    for (uint32_t k = 0u; k < g->xadj[n]; k++) w.ew[k] = 1.0;
    for (uint32_t v = 0u; v < n; v++) w.vw[v] = 1.0;
    double lam[SPEC_K];
    const uint32_t kk = spectral_vectors(&w, Y, lam, 0);
    if (kk == 0u) goto out;
    // Candidate directions: the eigenvectors whose eigenvalue is within 2.5x
    // of the smallest span the search.
    uint32_t dim = 1u;
    while (dim < kk && lam[dim] <= 2.5 * lam[0] + 1e-12) dim++;
    uint32_t best = DSS_NONE;
    const uint32_t ndir = dim == 1u ? 1u : (dim == 2u ? 24u : 96u);
    for (uint32_t d = 0u; d < ndir; d++) {
        double u[SPEC_K] = {1.0, 0.0, 0.0};
        if (dim == 2u) {
            const double th = 3.14159265358979323846 * (double)d / (double)ndir;
            u[0] = cos(th);
            u[1] = sin(th);
        } else if (dim == 3u) {
            // Golden-angle points on the upper hemisphere.
            const double z = 1.0 - ((double)d + 0.5) / (double)ndir;
            const double r = sqrt(1.0 - z * z);
            const double ph = 2.39996322972865332 * (double)d;
            u[0] = r * cos(ph);
            u[1] = r * sin(ph);
            u[2] = z;
        }
        for (uint32_t v = 0u; v < n; v++) {
            double s = 0.0;
            for (uint32_t a = 0u; a < dim; a++) s += u[a] * Y[(size_t)a * n + v];
            f[v] = s;
        }
        median_split(f, n, t, cand);
        const uint32_t sep = make_separator(g, cand);
        uint32_t c0 = 0u, c1 = 0u;
        for (uint32_t v = 0u; v < n; v++) {
            c0 += cand[v] == 0u ? 1u : 0u;
            c1 += cand[v] == 1u ? 1u : 0u;
        }
        if (c0 == 0u || c1 == 0u) continue;
        if (sep < best) {
            best = sep;
            memcpy(side, cand, n);
        }
    }
    ok = best != DSS_NONE && best * 2u < n;
out:
    free(w.ew);
    free(w.vw);
    free(Y);
    free(f);
    free(t);
    free(cand);
    return ok;
}

// Level-structure bisection for small graphs: the middle BFS level from a
// pseudo-peripheral vertex is the separator.
static int bfs_bisect(const dss_graph *g, uint8_t *side)
{
    const uint32_t n = g->n;
    uint32_t *dist = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    uint32_t *order = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    uint32_t *comp = (uint32_t *)dss_calloc(n, sizeof(uint32_t));
    int ok = 0;
    if (dist != NULL && order != NULL && comp != NULL) {
        for (uint32_t v = 0u; v < n; v++) dist[v] = DSS_NONE;
        const uint32_t root = pseudo_peripheral(g, 0u, comp, 0u, dist, order);
        uint32_t cnt = 0u;
        const uint32_t lev = bfs_levels(g, root, comp, 0u, dist, order, &cnt, NULL);
        if (lev >= 3u) {
            uint32_t acc = 0u, mid = 1u;
            for (uint32_t i = 0u; i < cnt; i++) {
                if (acc >= n / 2u) break;
                mid = dist[order[i]];
                acc++;
            }
            if (mid == 0u) mid = 1u;
            if (mid + 1u >= lev) mid = lev - 2u;
            for (uint32_t v = 0u; v < n; v++) {
                side[v] = dist[v] < mid ? 0u : (dist[v] == mid ? 2u : 1u);
            }
            ok = 1;
        }
    }
    free(dist);
    free(order);
    free(comp);
    return ok;
}

// Induced subgraph on verts[0..m), with loc[] mapping global to local.
static bm_status induced_subgraph(const dss_graph *g, const uint32_t *verts,
                                  uint32_t m, uint32_t *loc, dss_graph *sg)
{
    memset(sg, 0, sizeof *sg);
    for (uint32_t i = 0u; i < m; i++) loc[verts[i]] = i;
    size_t cnt = 0u;
    for (uint32_t i = 0u; i < m; i++) {
        const uint32_t v = verts[i];
        for (uint32_t k = g->xadj[v]; k < g->xadj[v + 1u]; k++) {
            if (loc[g->adj[k]] != DSS_NONE) cnt++;
        }
    }
    sg->xadj = (uint32_t *)dss_alloc(((size_t)m + 1u) * sizeof(uint32_t));
    sg->adj = (uint32_t *)dss_alloc((cnt + 1u) * sizeof(uint32_t));
    if (sg->xadj == NULL || sg->adj == NULL) {
        for (uint32_t i = 0u; i < m; i++) loc[verts[i]] = DSS_NONE;
        graph_free(sg);
        return BM_ERR_MEMORY;
    }
    uint32_t out = 0u;
    for (uint32_t i = 0u; i < m; i++) {
        sg->xadj[i] = out;
        const uint32_t v = verts[i];
        for (uint32_t k = g->xadj[v]; k < g->xadj[v + 1u]; k++) {
            const uint32_t l = loc[g->adj[k]];
            if (l != DSS_NONE) sg->adj[out++] = l;
        }
    }
    sg->xadj[m] = out;
    sg->n = m;
    for (uint32_t i = 0u; i < m; i++) loc[verts[i]] = DSS_NONE;
    return BM_OK;
}

typedef struct nd_task {
    uint32_t off;
    uint32_t m;
    uint32_t hi;
} nd_task;

static bm_status order_nd(const dss_graph *g, uint32_t *perm)
{
    const uint32_t n = g->n;
    if (n == 0u) return BM_OK;
    uint32_t *verts = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    uint32_t *loc = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    uint32_t *tmp = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    uint32_t *lperm = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    uint8_t *side = (uint8_t *)dss_alloc(n);
    nd_task *stack = (nd_task *)dss_alloc(((size_t)n + 4u) * sizeof(nd_task));
    bm_status st = BM_OK;
    if (verts == NULL || loc == NULL || tmp == NULL || lperm == NULL ||
        side == NULL || stack == NULL) {
        st = BM_ERR_MEMORY;
        goto out;
    }
    for (uint32_t i = 0u; i < n; i++) {
        verts[i] = i;
        loc[i] = DSS_NONE;
    }
    uint32_t sp = 0u;
    stack[sp++] = (nd_task){0u, n, n};
    while (sp > 0u) {
        const nd_task tk = stack[--sp];
        if (tk.m == 0u) continue;
        uint32_t *V = verts + tk.off;
        dss_graph sg;
        st = induced_subgraph(g, V, tk.m, loc, &sg);
        if (st != BM_OK) goto out;
        // Split off the component of the first vertex if the graph is not
        // connected.
        {
            uint32_t *dist = tmp;
            for (uint32_t i = 0u; i < tk.m; i++) dist[i] = DSS_NONE;
            uint32_t *zero = lperm;
            memset(zero, 0, (size_t)tk.m * sizeof(uint32_t));
            uint32_t cnt = 0u;
            uint32_t *ord = loc;  // loc is all DSS_NONE here; borrow it
            bfs_levels(&sg, 0u, zero, 0u, dist, ord, &cnt, NULL);
            for (uint32_t i = 0u; i < tk.m; i++) loc[i] = DSS_NONE;
            if (cnt < tk.m) {
                uint32_t a = 0u, b = 0u;
                uint32_t *rest = lperm;
                for (uint32_t i = 0u; i < tk.m; i++) {
                    if (dist[i] != DSS_NONE) {
                        V[a++] = V[i];
                    } else {
                        rest[b++] = V[i];
                    }
                }
                memcpy(V + a, rest, (size_t)b * sizeof(uint32_t));
                graph_free(&sg);
                stack[sp++] = (nd_task){tk.off, a, tk.hi - b};
                stack[sp++] = (nd_task){tk.off + a, b, tk.hi};
                continue;
            }
        }
        int split = 0;
        if (tk.m > DSS_ND_LEAF) {
            split = tk.m >= DSS_ND_MIN_SPECTRAL ? spectral_bisect(&sg, side) : 0;
            if (!split) split = bfs_bisect(&sg, side);
        }
        if (!split) {
            st = order_amd(&sg, lperm);
            if (st != BM_OK) {
                graph_free(&sg);
                goto out;
            }
            const uint32_t lo = tk.hi - tk.m;
            for (uint32_t i = 0u; i < tk.m; i++) perm[lo + i] = V[lperm[i]];
            graph_free(&sg);
            continue;
        }
        uint32_t c0 = 0u, c1 = 0u, cs = 0u;
        for (uint32_t i = 0u; i < tk.m; i++) {
            if (side[i] == 0u) {
                c0++;
            } else if (side[i] == 1u) {
                c1++;
            } else {
                cs++;
            }
        }
        uint32_t p0 = 0u, p1 = c0, ps = c0 + c1;
        for (uint32_t i = 0u; i < tk.m; i++) {
            const uint32_t v = V[i];
            if (side[i] == 0u) {
                tmp[p0++] = v;
            } else if (side[i] == 1u) {
                tmp[p1++] = v;
            } else {
                tmp[ps++] = v;
            }
        }
        memcpy(V, tmp, (size_t)tk.m * sizeof(uint32_t));
        graph_free(&sg);
        for (uint32_t i = 0u; i < cs; i++) perm[tk.hi - cs + i] = V[c0 + c1 + i];
        stack[sp++] = (nd_task){tk.off, c0, tk.hi - cs - c1};
        stack[sp++] = (nd_task){tk.off + c0, c1, tk.hi - cs};
    }
out:
    free(verts);
    free(loc);
    free(tmp);
    free(lperm);
    free(side);
    free(stack);
    return st;
}

// ---------------------------------------------------------------------------
// Symbolic analysis
// ---------------------------------------------------------------------------

enum {
    SNI_C0 = 0,     // first column
    SNI_NS = 1,     // columns
    SNI_NF = 2,     // front order (rows)
    SNI_ROWS = 3,   // offset of the front's row list
    SNI_LX = 4,     // factor offset (floats, 32-aligned)
    SNI_UOFF = 5,   // update block offset (floats, 32-aligned), ms x ms
    SNI_CHILD = 6,  // first entry in the child list
    SNI_NCHILD = 7,
    SNI_RELMAP = 8, // offset of this supernode's map into its parent's rows
    SNI_ASM = 9,    // first assembly entry
    SNI_NASM = 10,
    SNI_PARENT = 11,
    SNI_LEVEL = 12,
    SNI_PAN = 13,   // first panel start
    SNI_NPAN = 14,
    SNI_UVEC = 15,  // solve update vector offset (ms floats)
    SNI_FIELDS = 16
};

// Tables a GPU plan reads (see bm_dss_sym_table).
enum {
    DSS_T_SNI = 0,
    DSS_T_ROWS = 1,
    DSS_T_CHILD = 2,
    DSS_T_RELMAP = 3,
    DSS_T_ASM_SRC = 4,
    DSS_T_ASM_DST = 5,
    DSS_T_LVL_PTR = 6,
    DSS_T_LVL_SN = 7,
    DSS_T_PAN = 8,
    DSS_T_PERM = 9,
    DSS_T_IPERM = 10,
    DSS_T_FPTR = 11,
    DSS_T_FCOL = 12,
    DSS_T_FVAL = 13,
    DSS_T_PAIR = 14,
    DSS_T_COUNT = 15
};

struct bm_dss_symbolic {
    uint64_t uid;
    uint32_t n;
    uint32_t kind;
    uint32_t n_sn;
    uint32_t n_levels;
    uint32_t max_front;
    uint32_t n_pairs;
    uint64_t nnz_a;
    uint64_t nnz_l;
    uint64_t nnz_l_stored;
    uint64_t factor_floats;
    uint64_t piv_ints;
    uint64_t upd_floats;
    uint64_t uvec_floats;
    double factor_flops;
    double solve_flops;
    uint32_t *perm;
    uint32_t *iperm;
    int32_t *parent;    // column elimination tree
    uint32_t *colcount;
    uint32_t *sn_of;
    uint32_t *sni;
    uint32_t *rows;
    uint32_t *child;
    uint32_t *relmap;
    uint32_t *asm_src;
    uint32_t *asm_dst;
    uint32_t *lvl_ptr;
    uint32_t *lvl_sn;
    uint32_t *pan;
    uint32_t *fptr;     // full symmetric pattern (symmetric kinds) for A x
    uint32_t *fcol;
    uint32_t *fval;
    uint32_t *pair;     // 1 at the first column of a 2x2 pair
    uint32_t *lrp;      // lower pattern of P A P^T, CSR (columns < row)
    uint32_t *lci;
    uint32_t *ccp;      // lower pattern, CSC (rows > column)
    uint32_t *cri;
    uint64_t n_rows;
    uint64_t n_relmap;
    uint64_t n_pan;
    uint64_t n_full;
};

static _Atomic uint64_t g_dss_uid = 1u;

void bm_dss_symbolic_free(bm_dss_symbolic *s)
{
    if (s == NULL) return;
    free(s->perm);
    free(s->iperm);
    free(s->parent);
    free(s->colcount);
    free(s->sn_of);
    free(s->sni);
    free(s->rows);
    free(s->child);
    free(s->relmap);
    free(s->asm_src);
    free(s->asm_dst);
    free(s->lvl_ptr);
    free(s->lvl_sn);
    free(s->pan);
    free(s->fptr);
    free(s->fcol);
    free(s->fval);
    free(s->pair);
    free(s->lrp);
    free(s->lci);
    free(s->ccp);
    free(s->cri);
    free(s);
}

static bm_status validate_pattern(uint32_t n, uint32_t kind,
                                  const uint32_t *rowptr,
                                  const uint32_t *colidx)
{
    if (rowptr[0] != 0u) return BM_ERR_FORMAT;
    for (uint32_t i = 0u; i < n; i++) {
        if (rowptr[i + 1u] < rowptr[i]) return BM_ERR_FORMAT;
        if (rowptr[i + 1u] > BM_DSS_MAX_NNZ) return BM_ERR_RANGE;
    }
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t prev = DSS_NONE;
        for (uint32_t k = rowptr[i]; k < rowptr[i + 1u]; k++) {
            const uint32_t j = colidx[k];
            if (j >= n) return BM_ERR_FORMAT;
            if (prev != DSS_NONE && j <= prev) return BM_ERR_FORMAT;
            if (kind != BM_DSS_KIND_UNSYM && j > i) return BM_ERR_FORMAT;
            prev = j;
        }
    }
    return BM_OK;
}

// Lower pattern of P G P^T plus the diagonal, both as CSR (row i: columns
// j < i) and CSC (column j: rows i > j), each list sorted.
static bm_status build_lower(bm_dss_symbolic *S, const dss_graph *g)
{
    const uint32_t n = S->n;
    free(S->lrp);
    free(S->lci);
    free(S->ccp);
    free(S->cri);
    S->lrp = S->lci = S->ccp = S->cri = NULL;
    const size_t half = g->xadj[n] / 2u;
    S->lrp = (uint32_t *)dss_calloc((size_t)n + 1u, sizeof(uint32_t));
    S->ccp = (uint32_t *)dss_calloc((size_t)n + 1u, sizeof(uint32_t));
    S->lci = (uint32_t *)dss_alloc((half + 1u) * sizeof(uint32_t));
    S->cri = (uint32_t *)dss_alloc((half + 1u) * sizeof(uint32_t));
    uint32_t *fill = (uint32_t *)dss_alloc(((size_t)n + 1u) * sizeof(uint32_t));
    if (S->lrp == NULL || S->ccp == NULL || S->lci == NULL || S->cri == NULL ||
        fill == NULL) {
        free(fill);
        return BM_ERR_MEMORY;
    }
    for (uint32_t u = 0u; u < n; u++) {
        const uint32_t i = S->iperm[u];
        for (uint32_t k = g->xadj[u]; k < g->xadj[u + 1u]; k++) {
            const uint32_t j = S->iperm[g->adj[k]];
            if (j < i) {
                S->lrp[i + 1u]++;
                S->ccp[j + 1u]++;
            }
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        S->lrp[i + 1u] += S->lrp[i];
        S->ccp[i + 1u] += S->ccp[i];
    }
    // CSC filled by scanning rows in increasing order keeps each column's
    // rows sorted; CSR is filled from CSC in increasing column order.
    memcpy(fill, S->lrp, (size_t)n * sizeof(uint32_t));
    for (uint32_t u = 0u; u < n; u++) {
        const uint32_t i = S->iperm[u];
        for (uint32_t k = g->xadj[u]; k < g->xadj[u + 1u]; k++) {
            const uint32_t j = S->iperm[g->adj[k]];
            if (j < i) S->lci[fill[i]++] = j;
        }
    }
    memcpy(fill, S->ccp, (size_t)n * sizeof(uint32_t));
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t k = S->lrp[i]; k < S->lrp[i + 1u]; k++) {
            S->cri[fill[S->lci[k]]++] = i;
        }
    }
    memcpy(fill, S->lrp, (size_t)n * sizeof(uint32_t));
    for (uint32_t j = 0u; j < n; j++) {
        for (uint32_t k = S->ccp[j]; k < S->ccp[j + 1u]; k++) {
            S->lci[fill[S->cri[k]]++] = j;
        }
    }
    free(fill);
    return BM_OK;
}

static void etree_build(const bm_dss_symbolic *S, int32_t *parent,
                        uint32_t *anc)
{
    const uint32_t n = S->n;
    for (uint32_t k = 0u; k < n; k++) {
        parent[k] = -1;
        anc[k] = DSS_NONE;
        for (uint32_t t = S->lrp[k]; t < S->lrp[k + 1u]; t++) {
            uint32_t i = S->lci[t];
            while (i != DSS_NONE && i < k) {
                const uint32_t next = anc[i];
                anc[i] = k;
                if (next == DSS_NONE) {
                    parent[i] = (int32_t)k;
                    break;
                }
                i = next;
            }
        }
    }
}

// Postorder of a forest, children visited in increasing order.
static bm_status etree_postorder(uint32_t n, const int32_t *parent,
                                 uint32_t *post)
{
    uint32_t *head = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    uint32_t *next = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    uint32_t *stack = (uint32_t *)dss_alloc(((size_t)n + 1u) * sizeof(uint32_t));
    if (head == NULL || next == NULL || stack == NULL) {
        free(head);
        free(next);
        free(stack);
        return BM_ERR_MEMORY;
    }
    for (uint32_t i = 0u; i < n; i++) head[i] = DSS_NONE;
    for (uint32_t j = n; j-- > 0u;) {
        if (parent[j] < 0) continue;
        const uint32_t p = (uint32_t)parent[j];
        next[j] = head[p];
        head[p] = j;
    }
    uint32_t k = 0u;
    for (uint32_t r = 0u; r < n; r++) {
        if (parent[r] >= 0) continue;
        uint32_t top = 0u;
        stack[top++] = r;
        while (top > 0u) {
            const uint32_t p = stack[top - 1u];
            const uint32_t c = head[p];
            if (c == DSS_NONE) {
                top--;
                post[k++] = p;
            } else {
                head[p] = next[c];
                stack[top++] = c;
            }
        }
    }
    free(head);
    free(next);
    free(stack);
    return k == n ? BM_OK : BM_ERR_FORMAT;
}

// Column counts of L for a postordered etree from the skeleton of the lower
// pattern: each row subtree adds +1 at its leaves and -1 where its paths
// merge (least common ancestor of consecutive leaves in postorder) and above
// its root; summing over subtrees gives every column count.
static bm_status column_counts(const bm_dss_symbolic *S, const int32_t *parent,
                               uint32_t *cc)
{
    const uint32_t n = S->n;
    int64_t *delta = (int64_t *)dss_calloc(n, sizeof(int64_t));
    uint32_t *first = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    uint32_t *maxfirst = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    uint32_t *prevleaf = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    uint32_t *anc = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    if (delta == NULL || first == NULL || maxfirst == NULL ||
        prevleaf == NULL || anc == NULL) {
        free(delta);
        free(first);
        free(maxfirst);
        free(prevleaf);
        free(anc);
        return BM_ERR_MEMORY;
    }
    for (uint32_t j = 0u; j < n; j++) {
        first[j] = DSS_NONE;
        maxfirst[j] = DSS_NONE;
        prevleaf[j] = DSS_NONE;
        anc[j] = j;
    }
    for (uint32_t j = 0u; j < n; j++) {
        for (uint32_t x = j; x != DSS_NONE && first[x] == DSS_NONE;
             x = parent[x] < 0 ? DSS_NONE : (uint32_t)parent[x]) {
            first[x] = j;
        }
    }
    for (uint32_t j = 0u; j < n; j++) {
        delta[j] += 1;
        if (parent[j] >= 0) delta[parent[j]] -= 1;
    }
    for (uint32_t j = 0u; j < n; j++) {
        for (uint32_t t = S->ccp[j]; t < S->ccp[j + 1u]; t++) {
            const uint32_t i = S->cri[t];
            if (maxfirst[i] != DSS_NONE && first[j] <= maxfirst[i]) continue;
            maxfirst[i] = first[j];
            const uint32_t p = prevleaf[i];
            delta[j] += 1;
            if (p == DSS_NONE) {
                delta[i] -= 1;
            } else {
                uint32_t q = p;
                while (anc[q] != q) q = anc[q];
                for (uint32_t x = p; x != q;) {
                    const uint32_t nx = anc[x];
                    anc[x] = q;
                    x = nx;
                }
                delta[q] -= 1;
            }
            prevleaf[i] = j;
        }
        if (parent[j] >= 0) anc[j] = (uint32_t)parent[j];
    }
    for (uint32_t j = 0u; j < n; j++) {
        if (parent[j] >= 0) delta[parent[j]] += delta[j];
    }
    for (uint32_t j = 0u; j < n; j++) cc[j] = (uint32_t)delta[j];
    free(delta);
    free(first);
    free(maxfirst);
    free(prevleaf);
    free(anc);
    return BM_OK;
}

static int cmp_u32(const void *a, const void *b)
{
    const uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

static uint64_t align32(uint64_t x) { return (x + 31u) & ~(uint64_t)31u; }

static int has_diag(const uint32_t *rowptr, const uint32_t *colidx, uint32_t v)
{
    return rowptr[v + 1u] > rowptr[v] && colidx[rowptr[v + 1u] - 1u] == v;
}

// A structurally zero diagonal left without a partner is moved right after
// the last of its neighbours, so that every neighbour is eliminated first
// and its pivot is a Schur complement instead of an exact zero.
static bm_status place_unpaired(const uint32_t *rowptr, const uint32_t *colidx,
                                const dss_graph *g, const uint32_t *partner,
                                uint32_t *perm)
{
    const uint32_t n = g->n;
    uint32_t moved = 0u;
    for (uint32_t v = 0u; v < n; v++) {
        if (partner[v] == DSS_NONE && !has_diag(rowptr, colidx, v) &&
            g->xadj[v + 1u] > g->xadj[v]) {
            moved++;
        }
    }
    if (moved == 0u) return BM_OK;
    uint32_t *pos = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    uint32_t *anchor = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    uint32_t *head = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    uint32_t *next = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    uint32_t *out = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    if (pos == NULL || anchor == NULL || head == NULL || next == NULL || out == NULL) {
        free(pos);
        free(anchor);
        free(head);
        free(next);
        free(out);
        return BM_ERR_MEMORY;
    }
    for (uint32_t k = 0u; k < n; k++) pos[perm[k]] = k;
    for (uint32_t v = 0u; v < n; v++) {
        anchor[v] = DSS_NONE;
        head[v] = DSS_NONE;
    }
    for (uint32_t v = 0u; v < n; v++) {
        if (partner[v] != DSS_NONE || has_diag(rowptr, colidx, v)) continue;
        uint32_t best = DSS_NONE;
        for (uint32_t k = g->xadj[v]; k < g->xadj[v + 1u]; k++) {
            const uint32_t u = g->adj[k];
            const int u_moves = partner[u] == DSS_NONE && !has_diag(rowptr, colidx, u);
            if (u_moves) continue;
            // An anchor that heads a pair is the pair's second vertex.
            const uint32_t at = partner[u] != DSS_NONE && pos[partner[u]] > pos[u]
                                    ? partner[u] : u;
            if (best == DSS_NONE || pos[at] > pos[best]) best = at;
        }
        if (best != DSS_NONE && pos[best] > pos[v]) anchor[v] = best;
    }
    // Keep each anchor's followers in their original relative order.
    for (uint32_t k = n; k-- > 0u;) {
        const uint32_t v = perm[k];
        if (anchor[v] == DSS_NONE) continue;
        next[v] = head[anchor[v]];
        head[anchor[v]] = v;
    }
    uint32_t o = 0u;
    for (uint32_t k = 0u; k < n; k++) {
        const uint32_t v = perm[k];
        if (anchor[v] != DSS_NONE) continue;
        out[o++] = v;
        for (uint32_t z = head[v]; z != DSS_NONE; z = next[z]) out[o++] = z;
    }
    memcpy(perm, out, (size_t)n * sizeof(uint32_t));
    free(pos);
    free(anchor);
    free(head);
    free(next);
    free(out);
    return o == n ? BM_OK : BM_ERR_FORMAT;
}

// Order of g, pairing structural zero diagonals (LDL^T) with a neighbour so
// both end up adjacent.
static bm_status choose_order(const bm_dss_analyze_desc *d,
                              const uint32_t *rowptr, const uint32_t *colidx,
                              const dss_graph *g, const uint32_t *user_perm,
                              uint32_t *perm, uint32_t *pairf,
                              uint32_t *n_pairs)
{
    const uint32_t n = g->n;
    *n_pairs = 0u;
    if (d->order == BM_DSS_ORDER_NATURAL) {
        for (uint32_t i = 0u; i < n; i++) perm[i] = i;
        return BM_OK;
    }
    if (d->order == BM_DSS_ORDER_USER) {
        memcpy(perm, user_perm, (size_t)n * sizeof(uint32_t));
        return BM_OK;
    }
    uint32_t *partner = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    if (partner == NULL) return BM_ERR_MEMORY;
    for (uint32_t i = 0u; i < n; i++) partner[i] = DSS_NONE;
    uint32_t pairs = 0u;
    if (d->kind == BM_DSS_KIND_SYM) {
        for (uint32_t z = 0u; z < n; z++) {
            const uint32_t e = rowptr[z + 1u];
            const int has_diag = e > rowptr[z] && colidx[e - 1u] == z;
            if (has_diag || partner[z] != DSS_NONE) continue;
            uint32_t best = DSS_NONE, bdeg = DSS_NONE;
            for (uint32_t k = g->xadj[z]; k < g->xadj[z + 1u]; k++) {
                const uint32_t p = g->adj[k];
                if (partner[p] != DSS_NONE) continue;
                const uint32_t pe = rowptr[p + 1u];
                const int pdiag = pe > rowptr[p] && colidx[pe - 1u] == p;
                if (!pdiag) continue;
                const uint32_t dg = g->xadj[p + 1u] - g->xadj[p];
                if (dg < bdeg) {
                    bdeg = dg;
                    best = p;
                }
            }
            if (best == DSS_NONE) continue;
            partner[z] = best;
            partner[best] = z;
            pairs++;
        }
    }
    bm_status st = BM_OK;
    dss_graph cg;
    memset(&cg, 0, sizeof cg);
    const dss_graph *og = g;
    uint32_t *cmap = NULL, *rep = NULL, *cperm = NULL;
    if (pairs > 0u) {
        // Contract each pair onto its partner (the vertex with a diagonal).
        const uint32_t nc = n - pairs;
        cmap = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
        rep = (uint32_t *)dss_alloc((size_t)nc * sizeof(uint32_t));
        uint32_t *mark = (uint32_t *)dss_alloc((size_t)nc * sizeof(uint32_t));
        cg.xadj = (uint32_t *)dss_alloc(((size_t)nc + 1u) * sizeof(uint32_t));
        cg.adj = (uint32_t *)dss_alloc(((size_t)g->xadj[n] + 1u) * sizeof(uint32_t));
        if (cmap == NULL || rep == NULL || mark == NULL || cg.xadj == NULL ||
            cg.adj == NULL) {
            free(mark);
            st = BM_ERR_MEMORY;
            goto out;
        }
        uint32_t c = 0u;
        for (uint32_t v = 0u; v < n; v++) {
            const uint32_t p = partner[v];
            const int is_zero = p != DSS_NONE &&
                                !(rowptr[v + 1u] > rowptr[v] &&
                                  colidx[rowptr[v + 1u] - 1u] == v);
            if (is_zero) continue;
            cmap[v] = c;
            rep[c] = v;
            c++;
        }
        for (uint32_t v = 0u; v < n; v++) {
            const uint32_t p = partner[v];
            const int is_zero = p != DSS_NONE &&
                                !(rowptr[v + 1u] > rowptr[v] &&
                                  colidx[rowptr[v + 1u] - 1u] == v);
            if (is_zero) cmap[v] = cmap[p];
        }
        for (uint32_t i = 0u; i < nc; i++) mark[i] = DSS_NONE;
        uint32_t out = 0u;
        for (uint32_t ci = 0u; ci < nc; ci++) {
            cg.xadj[ci] = out;
            const uint32_t v = rep[ci];
            const uint32_t mem[2] = {v, partner[v]};
            for (uint32_t t = 0u; t < 2u; t++) {
                const uint32_t x = mem[t];
                if (x == DSS_NONE) continue;
                for (uint32_t k = g->xadj[x]; k < g->xadj[x + 1u]; k++) {
                    const uint32_t cu = cmap[g->adj[k]];
                    if (cu == ci || mark[cu] == ci) continue;
                    mark[cu] = ci;
                    cg.adj[out++] = cu;
                }
            }
            qsort(cg.adj + cg.xadj[ci], out - cg.xadj[ci], sizeof(uint32_t),
                  cmp_u32);
        }
        cg.xadj[nc] = out;
        cg.n = nc;
        free(mark);
        og = &cg;
    }
    cperm = (uint32_t *)dss_alloc(((size_t)og->n + 1u) * sizeof(uint32_t));
    if (cperm == NULL) {
        st = BM_ERR_MEMORY;
        goto out;
    }
    if (d->order == BM_DSS_ORDER_AMD) {
        st = order_amd(og, cperm);
    } else if (d->order == BM_DSS_ORDER_ND) {
        st = order_nd(og, cperm);
    } else {
        st = order_rcm(og, cperm);
    }
    if (st != BM_OK) goto out;
    if (pairs == 0u) {
        memcpy(perm, cperm, (size_t)n * sizeof(uint32_t));
    } else {
        uint32_t k = 0u;
        for (uint32_t ci = 0u; ci < og->n; ci++) {
            const uint32_t v = rep[cperm[ci]];
            perm[k++] = v;
            if (partner[v] != DSS_NONE) perm[k++] = partner[v];
        }
    }
    *n_pairs = pairs;
    if (d->kind == BM_DSS_KIND_SYM) {
        st = place_unpaired(rowptr, colidx, g, partner, perm);
        for (uint32_t k = 0u; st == BM_OK && k + 1u < n; k++) {
            pairf[k] = partner[perm[k]] == perm[k + 1u] &&
                       has_diag(rowptr, colidx, perm[k]);
        }
    }
out:
    free(partner);
    free(cmap);
    free(rep);
    free(cperm);
    graph_free(&cg);
    return st;
}

static uint64_t trap_stored(uint64_t ns, uint64_t nf)
{
    return ns * nf - ns * (ns - 1u) / 2u;
}

static uint32_t find_row(const uint32_t *list, uint32_t count, uint32_t r)
{
    uint32_t lo = 0u, hi = count;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2u;
        if (list[mid] < r) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// Fundamental supernodes, relaxed by merging each supernode into its parent
// when it is the parent's last child and the explicit zeros stay small, then
// the exact row structure, maps and storage offsets of every front.
static bm_status build_supernodes(bm_dss_symbolic *S, const uint32_t *cc,
                                  uint32_t relax)
{
    const uint32_t n = S->n;
    const int32_t *parent = S->parent;
    const uint32_t *pairf = S->pair;
    bm_status st = BM_ERR_MEMORY;
    uint32_t *nchild = (uint32_t *)dss_calloc(n, sizeof(uint32_t));
    uint32_t *fstart = (uint32_t *)dss_alloc(((size_t)n + 1u) * sizeof(uint32_t));
    uint32_t *gstart = (uint32_t *)dss_alloc(((size_t)n + 1u) * sizeof(uint32_t));
    uint64_t *gnf = (uint64_t *)dss_alloc((size_t)n * sizeof(uint64_t));
    double *gzero = (double *)dss_alloc((size_t)n * sizeof(double));
    uint32_t *mark = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    uint32_t *tmp = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    uint32_t *sp = NULL, *cptr = NULL, *rptr = NULL;
    if (nchild == NULL || fstart == NULL || gstart == NULL || gnf == NULL ||
        gzero == NULL || mark == NULL || tmp == NULL) {
        goto fail;
    }
    for (uint32_t j = 0u; j < n; j++) {
        if (parent[j] >= 0) nchild[parent[j]]++;
    }
    uint32_t nfund = 0u;
    for (uint32_t j = 0u; j < n; j++) {
        int join = 0;
        if (j > 0u) {
            join = pairf[j - 1u] != 0u ||
                   (parent[j - 1u] == (int32_t)j && cc[j - 1u] == cc[j] + 1u &&
                    nchild[j] == 1u);
        }
        if (!join) fstart[nfund++] = j;
    }
    fstart[nfund] = n;
    const uint32_t r0 = relax <= 1u ? 0u : (relax / 4u > 1u ? relax / 4u : 1u);
    const uint32_t r1 = relax <= 1u ? 0u : relax;
    const uint32_t r2 = relax <= 1u ? 0u : relax * 3u;
    uint32_t ng = 0u;
    for (uint32_t f = 0u; f < nfund; f++) {
        const uint32_t c0 = fstart[f], c1 = fstart[f + 1u];
        const uint64_t nsf = c1 - c0, nff = cc[c0];
        double zf = (double)trap_stored(nsf, nff);
        for (uint32_t c = c0; c < c1; c++) zf -= (double)cc[c];
        if (relax > 1u && ng > 0u && parent[c0 - 1u] == (int32_t)c0) {
            const uint64_t nc = c0 - gstart[ng - 1u];
            const uint64_t nsn = nc + nsf, nfn = nc + nff;
            const double zn = gzero[ng - 1u] + zf +
                              (double)nc * (double)(nfn - gnf[ng - 1u]);
            const double stn = (double)trap_stored(nsn, nfn);
            const int merge = nsn <= r0 || (nsn <= r1 && zn < 0.8 * stn) ||
                              (nsn <= r2 && zn < 0.1 * stn) || zn < 0.05 * stn;
            if (merge) {
                gnf[ng - 1u] = nfn;
                gzero[ng - 1u] = zn;
                continue;
            }
        }
        gstart[ng] = c0;
        gnf[ng] = nff;
        gzero[ng] = zf;
        ng++;
    }
    gstart[ng] = n;
    S->n_sn = ng;
    S->sn_of = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    S->sni = (uint32_t *)dss_calloc((size_t)ng * SNI_FIELDS, sizeof(uint32_t));
    sp = (uint32_t *)dss_alloc((size_t)ng * sizeof(uint32_t));
    cptr = (uint32_t *)dss_calloc((size_t)ng + 1u, sizeof(uint32_t));
    rptr = (uint32_t *)dss_alloc(((size_t)ng + 1u) * sizeof(uint32_t));
    S->child = (uint32_t *)dss_alloc(((size_t)ng + 1u) * sizeof(uint32_t));
    if (S->sn_of == NULL || S->sni == NULL || sp == NULL || cptr == NULL ||
        rptr == NULL || S->child == NULL) {
        goto fail;
    }
    for (uint32_t s = 0u; s < ng; s++) {
        for (uint32_t c = gstart[s]; c < gstart[s + 1u]; c++) S->sn_of[c] = s;
    }
    for (uint32_t s = 0u; s < ng; s++) {
        const int32_t p = parent[gstart[s + 1u] - 1u];
        sp[s] = p < 0 ? DSS_NONE : S->sn_of[p];
        if (sp[s] != DSS_NONE) cptr[sp[s] + 1u]++;
    }
    for (uint32_t s = 0u; s < ng; s++) cptr[s + 1u] += cptr[s];
    memcpy(tmp, cptr, (size_t)ng * sizeof(uint32_t));
    for (uint32_t s = 0u; s < ng; s++) {
        if (sp[s] != DSS_NONE) S->child[tmp[sp[s]]++] = s;
    }
    // Rows of each front: its columns, then the sorted rows below them.
    uint64_t cap = (uint64_t)n * 4u + 64u, used = 0u;
    S->rows = (uint32_t *)malloc(cap * sizeof(uint32_t));
    if (S->rows == NULL) goto fail;
    for (uint32_t j = 0u; j < n; j++) mark[j] = DSS_NONE;
    uint32_t max_front = 0u;
    for (uint32_t s = 0u; s < ng; s++) {
        const uint32_t s0 = gstart[s], s1 = gstart[s + 1u];
        uint32_t nb = 0u;
        for (uint32_t c = s0; c < s1; c++) {
            for (uint32_t t = S->ccp[c]; t < S->ccp[c + 1u]; t++) {
                const uint32_t r = S->cri[t];
                if (r >= s1 && mark[r] != s) {
                    mark[r] = s;
                    tmp[nb++] = r;
                }
            }
        }
        for (uint32_t t = cptr[s]; t < cptr[s + 1u]; t++) {
            const uint32_t ch = S->child[t];
            const uint32_t *cr = S->rows + rptr[ch];
            const uint32_t cns = gstart[ch + 1u] - gstart[ch];
            const uint32_t cnf = rptr[ch + 1u] - rptr[ch];
            for (uint32_t a = cns; a < cnf; a++) {
                const uint32_t r = cr[a];
                if (r >= s1 && mark[r] != s) {
                    mark[r] = s;
                    tmp[nb++] = r;
                }
            }
        }
        qsort(tmp, nb, sizeof(uint32_t), cmp_u32);
        const uint64_t nf = (uint64_t)(s1 - s0) + nb;
        if (used + nf > cap) {
            while (used + nf > cap) cap *= 2u;
            uint32_t *grown = (uint32_t *)realloc(S->rows, cap * sizeof(uint32_t));
            if (grown == NULL) goto fail;
            S->rows = grown;
        }
        if (used + nf > UINT32_MAX) {
            st = BM_ERR_RANGE;
            goto fail;
        }
        rptr[s] = (uint32_t)used;
        for (uint32_t c = s0; c < s1; c++) S->rows[used++] = c;
        memcpy(S->rows + used, tmp, (size_t)nb * sizeof(uint32_t));
        used += nb;
        rptr[s + 1u] = (uint32_t)used;
        if (nf > max_front) max_front = (uint32_t)nf;
    }
    S->n_rows = used;
    S->max_front = max_front;
    // Relative maps of each front's lower rows into its parent's rows.
    uint64_t nrel = 0u;
    for (uint32_t s = 0u; s < ng; s++) {
        nrel += (rptr[s + 1u] - rptr[s]) - (gstart[s + 1u] - gstart[s]);
    }
    S->relmap = (uint32_t *)dss_alloc((nrel + 1u) * sizeof(uint32_t));
    if (S->relmap == NULL) goto fail;
    S->n_relmap = nrel;
    // Panels: at most BM_DSS_PANEL columns, never splitting a 2x2 pair.
    uint64_t npan = 0u;
    for (uint32_t s = 0u; s < ng; s++) {
        npan += (gstart[s + 1u] - gstart[s] + BM_DSS_PANEL - 1u) / BM_DSS_PANEL * 2u + 2u;
    }
    S->pan = (uint32_t *)dss_alloc(npan * sizeof(uint32_t));
    S->lvl_ptr = (uint32_t *)dss_calloc((size_t)ng + 2u, sizeof(uint32_t));
    S->lvl_sn = (uint32_t *)dss_alloc(((size_t)ng + 1u) * sizeof(uint32_t));
    if (S->pan == NULL || S->lvl_ptr == NULL || S->lvl_sn == NULL) goto fail;
    const int lu = S->kind == BM_DSS_KIND_UNSYM;
    uint64_t rel = 0u, pan = 0u, lx = 0u, uoff = 0u, uvec = 0u;
    uint64_t stored = 0u;
    double fflops = 0.0, sflops = 0.0;
    uint32_t nlev = 0u;
    for (uint32_t s = 0u; s < ng; s++) {
        uint32_t *I = S->sni + (size_t)s * SNI_FIELDS;
        const uint32_t s0 = gstart[s];
        const uint32_t ns = gstart[s + 1u] - s0;
        const uint32_t nf = rptr[s + 1u] - rptr[s];
        const uint32_t ms = nf - ns;
        I[SNI_C0] = s0;
        I[SNI_NS] = ns;
        I[SNI_NF] = nf;
        I[SNI_ROWS] = rptr[s];
        const uint64_t fsz = (uint64_t)nf * ns + (lu ? (uint64_t)ns * ms : 0u);
        if (lx > UINT32_MAX || uoff > UINT32_MAX || uvec > UINT32_MAX ||
            rel > UINT32_MAX) {
            st = BM_ERR_RANGE;
            goto fail;
        }
        I[SNI_LX] = (uint32_t)lx;
        lx += align32(fsz);
        I[SNI_UOFF] = (uint32_t)uoff;
        uoff += align32((uint64_t)ms * ms);
        I[SNI_UVEC] = (uint32_t)uvec;
        uvec += align32(ms);
        I[SNI_CHILD] = cptr[s];
        I[SNI_NCHILD] = cptr[s + 1u] - cptr[s];
        I[SNI_PARENT] = sp[s];
        I[SNI_RELMAP] = (uint32_t)rel;
        if (sp[s] != DSS_NONE) {
            const uint32_t p = sp[s];
            const uint32_t *pr = S->rows + rptr[p];
            const uint32_t pnf = rptr[p + 1u] - rptr[p];
            const uint32_t *mr = S->rows + rptr[s] + ns;
            uint32_t q = 0u;
            for (uint32_t a = 0u; a < ms; a++) {
                while (q < pnf && pr[q] < mr[a]) q++;
                S->relmap[rel + a] = q;
            }
        }
        rel += ms;
        uint32_t lev = 0u;
        for (uint32_t t = cptr[s]; t < cptr[s + 1u]; t++) {
            const uint32_t cl = S->sni[(size_t)S->child[t] * SNI_FIELDS + SNI_LEVEL] + 1u;
            if (cl > lev) lev = cl;
        }
        I[SNI_LEVEL] = lev;
        if (lev + 1u > nlev) nlev = lev + 1u;
        I[SNI_PAN] = (uint32_t)pan;
        uint32_t np = 0u;
        for (uint32_t p0 = 0u; p0 < ns;) {
            uint32_t p1 = p0 + BM_DSS_PANEL < ns ? p0 + BM_DSS_PANEL : ns;
            if (p1 < ns && p1 - p0 > 1u && pairf[s0 + p1 - 1u] != 0u) p1--;
            S->pan[pan + np++] = p0;
            p0 = p1;
        }
        S->pan[pan + np] = ns;
        I[SNI_NPAN] = np;
        pan += np + 1u;
        stored += trap_stored(ns, nf);
        for (uint32_t t = 0u; t < ns; t++) {
            const double m = (double)(nf - t);
            fflops += m * m;
        }
        sflops += 4.0 * (double)trap_stored(ns, nf);
        if (lu) sflops += 2.0 * (double)ns * (double)ns + 4.0 * (double)ns * ms;
    }
    S->n_pan = pan;
    S->n_levels = nlev;
    S->nnz_l_stored = stored;
    S->factor_floats = lx;
    S->upd_floats = uoff;
    S->uvec_floats = uvec;
    S->factor_flops = lu ? 2.0 * fflops : fflops;
    S->solve_flops = sflops;
    for (uint32_t s = 0u; s < ng; s++) {
        S->lvl_ptr[S->sni[(size_t)s * SNI_FIELDS + SNI_LEVEL] + 1u]++;
    }
    for (uint32_t l = 0u; l < nlev; l++) S->lvl_ptr[l + 1u] += S->lvl_ptr[l];
    memcpy(tmp, S->lvl_ptr, (size_t)nlev * sizeof(uint32_t));
    for (uint32_t s = 0u; s < ng; s++) {
        S->lvl_sn[tmp[S->sni[(size_t)s * SNI_FIELDS + SNI_LEVEL]]++] = s;
    }
    st = BM_OK;
fail:
    free(nchild);
    free(fstart);
    free(gstart);
    free(gnf);
    free(gzero);
    free(mark);
    free(tmp);
    free(sp);
    free(cptr);
    free(rptr);
    return st;
}

// Where each stored entry of A lands in its front, relative to the front's
// factor offset, grouped by front.
static bm_status build_assembly(bm_dss_symbolic *S, const uint32_t *rowptr,
                                const uint32_t *colidx)
{
    const uint32_t n = S->n, ng = S->n_sn;
    const uint64_t nnz = rowptr[n];
    const int lu = S->kind == BM_DSS_KIND_UNSYM;
    uint32_t *cnt = (uint32_t *)dss_calloc((size_t)ng + 1u, sizeof(uint32_t));
    uint32_t *sn = (uint32_t *)dss_alloc((nnz + 1u) * sizeof(uint32_t));
    uint32_t *dst = (uint32_t *)dss_alloc((nnz + 1u) * sizeof(uint32_t));
    S->asm_src = (uint32_t *)dss_alloc((nnz + 1u) * sizeof(uint32_t));
    S->asm_dst = (uint32_t *)dss_alloc((nnz + 1u) * sizeof(uint32_t));
    if (cnt == NULL || sn == NULL || dst == NULL || S->asm_src == NULL ||
        S->asm_dst == NULL) {
        free(cnt);
        free(sn);
        free(dst);
        return BM_ERR_MEMORY;
    }
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t k = rowptr[i]; k < rowptr[i + 1u]; k++) {
            const uint32_t pi = S->iperm[i], pj = S->iperm[colidx[k]];
            uint32_t r = pi, c = pj, upper = 0u;
            if (pj > pi) {
                if (lu) {
                    upper = 1u;
                } else {
                    r = pj;
                    c = pi;
                }
            }
            const uint32_t s = S->sn_of[upper ? r : c];
            const uint32_t *I = S->sni + (size_t)s * SNI_FIELDS;
            const uint32_t s0 = I[SNI_C0], ns = I[SNI_NS], nf = I[SNI_NF];
            const uint32_t *rw = S->rows + I[SNI_ROWS] + ns;
            uint64_t d;
            if (!upper) {
                const uint32_t lr = r < s0 + ns ? r - s0 : ns + find_row(rw, nf - ns, r);
                d = (uint64_t)(c - s0) * nf + lr;
            } else if (c < s0 + ns) {
                d = (uint64_t)(c - s0) * nf + (r - s0);
            } else {
                d = (uint64_t)nf * ns + (uint64_t)find_row(rw, nf - ns, c) * ns + (r - s0);
            }
            sn[k] = s;
            dst[k] = (uint32_t)d;
            cnt[s + 1u]++;
        }
    }
    for (uint32_t s = 0u; s < ng; s++) cnt[s + 1u] += cnt[s];
    for (uint32_t s = 0u; s < ng; s++) {
        uint32_t *I = S->sni + (size_t)s * SNI_FIELDS;
        I[SNI_ASM] = cnt[s];
        I[SNI_NASM] = cnt[s + 1u] - cnt[s];
    }
    for (uint64_t k = 0u; k < nnz; k++) {
        const uint32_t t = cnt[sn[k]]++;
        S->asm_src[t] = (uint32_t)k;
        S->asm_dst[t] = dst[k];
    }
    free(cnt);
    free(sn);
    free(dst);
    return BM_OK;
}

// Full rows of A in the caller's order, for residuals: fval indexes values.
static bm_status build_full(bm_dss_symbolic *S, const uint32_t *rowptr,
                            const uint32_t *colidx)
{
    const uint32_t n = S->n;
    const uint64_t nnz = rowptr[n];
    S->fptr = (uint32_t *)dss_calloc((size_t)n + 1u, sizeof(uint32_t));
    if (S->fptr == NULL) return BM_ERR_MEMORY;
    if (S->kind == BM_DSS_KIND_UNSYM) {
        S->fcol = (uint32_t *)dss_alloc((nnz + 1u) * sizeof(uint32_t));
        S->fval = (uint32_t *)dss_alloc((nnz + 1u) * sizeof(uint32_t));
        if (S->fcol == NULL || S->fval == NULL) return BM_ERR_MEMORY;
        memcpy(S->fptr, rowptr, ((size_t)n + 1u) * sizeof(uint32_t));
        memcpy(S->fcol, colidx, nnz * sizeof(uint32_t));
        for (uint64_t k = 0u; k < nnz; k++) S->fval[k] = (uint32_t)k;
        S->n_full = nnz;
        return BM_OK;
    }
    uint64_t total = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t k = rowptr[i]; k < rowptr[i + 1u]; k++) {
            const uint32_t j = colidx[k];
            S->fptr[i + 1u]++;
            total++;
            if (j != i) {
                S->fptr[j + 1u]++;
                total++;
            }
        }
    }
    if (total > UINT32_MAX) return BM_ERR_RANGE;
    for (uint32_t i = 0u; i < n; i++) S->fptr[i + 1u] += S->fptr[i];
    S->fcol = (uint32_t *)dss_alloc((total + 1u) * sizeof(uint32_t));
    S->fval = (uint32_t *)dss_alloc((total + 1u) * sizeof(uint32_t));
    uint32_t *fill = (uint32_t *)dss_alloc(((size_t)n + 1u) * sizeof(uint32_t));
    if (S->fcol == NULL || S->fval == NULL || fill == NULL) {
        free(fill);
        return BM_ERR_MEMORY;
    }
    memcpy(fill, S->fptr, (size_t)n * sizeof(uint32_t));
    // Row i takes its transposed entries (j, i), j < i, from earlier rows
    // first, so each full row stays sorted.
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t k = rowptr[i]; k < rowptr[i + 1u]; k++) {
            const uint32_t j = colidx[k];
            S->fcol[fill[i]] = j;
            S->fval[fill[i]++] = k;
            if (j != i) {
                S->fcol[fill[j]] = i;
                S->fval[fill[j]++] = k;
            }
        }
    }
    free(fill);
    S->n_full = total;
    return BM_OK;
}

bm_status bm_dss_analyze_f32(const bm_dss_analyze_desc *desc,
                             const uint32_t *rowptr, const uint32_t *colidx,
                             const uint32_t *user_perm, bm_dss_symbolic **out)
{
    if (out == NULL) return BM_ERR_ARG;
    *out = NULL;
    if (desc == NULL || rowptr == NULL) return BM_ERR_ARG;
    const uint32_t n = desc->n;
    if (n == 0u || desc->kind > BM_DSS_KIND_UNSYM ||
        desc->order > BM_DSS_ORDER_USER || desc->flags != 0u ||
        desc->relax > 1024u) {
        return BM_ERR_ARG;
    }
    if ((desc->order == BM_DSS_ORDER_USER) != (user_perm != NULL)) {
        return BM_ERR_ARG;
    }
    if (n > BM_DSS_MAX_N) return BM_ERR_RANGE;
    if (rowptr[n] > 0u && colidx == NULL) return BM_ERR_ARG;
    bm_status st = validate_pattern(n, desc->kind, rowptr, colidx);
    if (st != BM_OK) return st;
    bm_dss_symbolic *S = (bm_dss_symbolic *)calloc(1u, sizeof *S);
    if (S == NULL) return BM_ERR_MEMORY;
    S->uid = atomic_fetch_add(&g_dss_uid, 1u);
    S->n = n;
    S->kind = desc->kind;
    S->nnz_a = rowptr[n];
    dss_graph g;
    memset(&g, 0, sizeof g);
    uint32_t *post = NULL, *anc = NULL, *tperm = NULL;
    st = BM_ERR_MEMORY;
    S->perm = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    S->iperm = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    S->parent = (int32_t *)dss_alloc((size_t)n * sizeof(int32_t));
    S->colcount = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    S->pair = (uint32_t *)dss_calloc((size_t)n + 1u, sizeof(uint32_t));
    post = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    anc = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    tperm = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    if (S->perm == NULL || S->iperm == NULL || S->parent == NULL ||
        S->colcount == NULL || S->pair == NULL || post == NULL || anc == NULL ||
        tperm == NULL) {
        goto fail;
    }
    if (user_perm != NULL) {
        for (uint32_t i = 0u; i < n; i++) anc[i] = 0u;
        for (uint32_t k = 0u; k < n; k++) {
            if (user_perm[k] >= n || anc[user_perm[k]] != 0u) {
                st = BM_ERR_ARG;
                goto fail;
            }
            anc[user_perm[k]] = 1u;
        }
    }
    st = graph_from_pattern(n, rowptr, colidx, &g);
    if (st != BM_OK) goto fail;
    st = choose_order(desc, rowptr, colidx, &g, user_perm, S->perm, S->pair,
                      &S->n_pairs);
    if (st != BM_OK) goto fail;
    for (uint32_t k = 0u; k < n; k++) S->iperm[S->perm[k]] = k;
    st = build_lower(S, &g);
    if (st != BM_OK) goto fail;
    etree_build(S, S->parent, anc);
    st = etree_postorder(n, S->parent, post);
    if (st != BM_OK) goto fail;
    // Relabel by the postorder: pairs stay adjacent because the first of a
    // pair is the last child of the second.
    for (uint32_t k = 0u; k < n; k++) tperm[k] = S->perm[post[k]];
    for (uint32_t k = 0u; k < n; k++) anc[post[k]] = k;
    memset(post, 0, (size_t)n * sizeof(uint32_t));
    {
        uint32_t pairs = 0u;
        for (uint32_t k = 0u; k + 1u < n; k++) {
            if (S->pair[k] == 0u) continue;
            if (anc[k + 1u] == anc[k] + 1u) {
                post[anc[k]] = 1u;
                pairs++;
            }
        }
        memcpy(S->pair, post, (size_t)n * sizeof(uint32_t));
        S->n_pairs = pairs;
    }
    memcpy(S->perm, tperm, (size_t)n * sizeof(uint32_t));
    for (uint32_t k = 0u; k < n; k++) S->iperm[S->perm[k]] = k;
    st = build_lower(S, &g);
    if (st != BM_OK) goto fail;
    etree_build(S, S->parent, anc);
    st = column_counts(S, S->parent, S->colcount);
    if (st != BM_OK) goto fail;
    S->nnz_l = 0u;
    for (uint32_t j = 0u; j < n; j++) S->nnz_l += S->colcount[j];
    st = build_supernodes(S, S->colcount,
                          desc->relax == 0u ? BM_DSS_DEFAULT_RELAX : desc->relax);
    if (st != BM_OK) goto fail;
    st = build_assembly(S, rowptr, colidx);
    if (st != BM_OK) goto fail;
    st = build_full(S, rowptr, colidx);
    if (st != BM_OK) goto fail;
    S->piv_ints = S->kind == BM_DSS_KIND_SPD ? 0u : align32(n);
    if ((S->factor_floats + S->upd_floats) * sizeof(float) > DSS_MAX_RAM_BYTES) {
        st = BM_ERR_RANGE;
        goto fail;
    }
    graph_free(&g);
    free(post);
    free(anc);
    free(tperm);
    *out = S;
    return BM_OK;
fail:
    graph_free(&g);
    free(post);
    free(anc);
    free(tperm);
    bm_dss_symbolic_free(S);
    return st;
}

bm_status bm_dss_symbolic_get_info(const bm_dss_symbolic *sym,
                                   bm_dss_symbolic_info *info)
{
    if (sym == NULL || info == NULL) return BM_ERR_ARG;
    memset(info, 0, sizeof *info);
    info->n = sym->n;
    info->kind = sym->kind;
    info->n_supernodes = sym->n_sn;
    info->n_levels = sym->n_levels;
    info->max_front = sym->max_front;
    info->n_pairs = sym->n_pairs;
    info->nnz_a = sym->nnz_a;
    info->nnz_l = sym->nnz_l;
    info->nnz_l_stored = sym->nnz_l_stored;
    info->factor_floats = sym->factor_floats;
    info->piv_ints = sym->piv_ints;
    info->factor_flops = sym->factor_flops;
    info->solve_flops = sym->solve_flops;
    return BM_OK;
}

bm_status bm_dss_symbolic_get_perm(const bm_dss_symbolic *sym, uint32_t *perm,
                                   uint32_t *iperm)
{
    if (sym == NULL) return BM_ERR_ARG;
    if (perm != NULL) memcpy(perm, sym->perm, (size_t)sym->n * sizeof(uint32_t));
    if (iperm != NULL) memcpy(iperm, sym->iperm, (size_t)sym->n * sizeof(uint32_t));
    return BM_OK;
}

bm_status bm_dss_symbolic_get_etree(const bm_dss_symbolic *sym,
                                    int32_t *parent, uint32_t *colcount)
{
    if (sym == NULL) return BM_ERR_ARG;
    if (parent != NULL) memcpy(parent, sym->parent, (size_t)sym->n * sizeof(int32_t));
    if (colcount != NULL) {
        memcpy(colcount, sym->colcount, (size_t)sym->n * sizeof(uint32_t));
    }
    return BM_OK;
}

bm_status bm_dss_symbolic_get_supernodes(const bm_dss_symbolic *sym,
                                         uint32_t *sn_start,
                                         int32_t *sn_parent,
                                         uint32_t *sn_level)
{
    if (sym == NULL) return BM_ERR_ARG;
    for (uint32_t s = 0u; s < sym->n_sn; s++) {
        const uint32_t *I = sym->sni + (size_t)s * SNI_FIELDS;
        if (sn_start != NULL) sn_start[s] = I[SNI_C0];
        if (sn_parent != NULL) {
            sn_parent[s] = I[SNI_PARENT] == DSS_NONE ? -1 : (int32_t)I[SNI_PARENT];
        }
        if (sn_level != NULL) sn_level[s] = I[SNI_LEVEL];
    }
    if (sn_start != NULL) sn_start[sym->n_sn] = sym->n;
    return BM_OK;
}

bm_status bm_dss_symbolic_get_pattern(const bm_dss_symbolic *sym,
                                      uint32_t *L_rowptr, uint32_t *L_colidx)
{
    if (sym == NULL || L_rowptr == NULL || L_colidx == NULL) return BM_ERR_ARG;
    const uint32_t n = sym->n;
    uint32_t *mark = (uint32_t *)dss_alloc((size_t)n * sizeof(uint32_t));
    if (mark == NULL) return BM_ERR_MEMORY;
    for (uint32_t i = 0u; i < n; i++) mark[i] = DSS_NONE;
    uint64_t k = 0u;
    L_rowptr[0] = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        const uint64_t start = k;
        mark[i] = i;
        for (uint32_t t = sym->lrp[i]; t < sym->lrp[i + 1u]; t++) {
            for (uint32_t x = sym->lci[t]; mark[x] != i;
                 x = (uint32_t)sym->parent[x]) {
                mark[x] = i;
                L_colidx[k++] = x;
            }
        }
        L_colidx[k++] = i;
        qsort(L_colidx + start, k - start, sizeof(uint32_t), cmp_u32);
        L_rowptr[i + 1u] = (uint32_t)k;
    }
    free(mark);
    return BM_OK;
}

__attribute__((visibility("hidden"))) const uint32_t *
bm_dss_sym_table(const bm_dss_symbolic *s, uint32_t id, uint64_t *count);
__attribute__((visibility("hidden"))) const uint32_t *
bm_dss_sym_table(const bm_dss_symbolic *s, uint32_t id, uint64_t *count)
{
    uint64_t c = 0u;
    const uint32_t *p = NULL;
    switch (id) {
    case DSS_T_SNI: p = s->sni; c = (uint64_t)s->n_sn * SNI_FIELDS; break;
    case DSS_T_ROWS: p = s->rows; c = s->n_rows; break;
    case DSS_T_CHILD: p = s->child; c = s->n_sn; break;
    case DSS_T_RELMAP: p = s->relmap; c = s->n_relmap; break;
    case DSS_T_ASM_SRC: p = s->asm_src; c = s->nnz_a; break;
    case DSS_T_ASM_DST: p = s->asm_dst; c = s->nnz_a; break;
    case DSS_T_LVL_PTR: p = s->lvl_ptr; c = (uint64_t)s->n_levels + 1u; break;
    case DSS_T_LVL_SN: p = s->lvl_sn; c = s->n_sn; break;
    case DSS_T_PAN: p = s->pan; c = s->n_pan; break;
    case DSS_T_PERM: p = s->perm; c = s->n; break;
    case DSS_T_IPERM: p = s->iperm; c = s->n; break;
    case DSS_T_FPTR: p = s->fptr; c = (uint64_t)s->n + 1u; break;
    case DSS_T_FCOL: p = s->fcol; c = s->n_full; break;
    case DSS_T_FVAL: p = s->fval; c = s->n_full; break;
    case DSS_T_PAIR: p = s->pair; c = s->n; break;
    default: break;
    }
    if (count != NULL) *count = c;
    return p;
}

// uid, kind, n, n_sn, n_levels, max_front, factor_floats, upd_floats,
// uvec_floats, nnz_a, piv_ints, n_full.
__attribute__((visibility("hidden"))) void
bm_dss_sym_sizes(const bm_dss_symbolic *s, uint64_t out[12]);
__attribute__((visibility("hidden"))) void
bm_dss_sym_sizes(const bm_dss_symbolic *s, uint64_t out[12])
{
    out[0] = s->uid;
    out[1] = s->kind;
    out[2] = s->n;
    out[3] = s->n_sn;
    out[4] = s->n_levels;
    out[5] = s->max_front;
    out[6] = s->factor_floats;
    out[7] = s->upd_floats;
    out[8] = s->uvec_floats;
    out[9] = s->nnz_a;
    out[10] = s->piv_ints;
    out[11] = s->n_full;
}

// ---------------------------------------------------------------------------
// Dense kernels, column-major
// ---------------------------------------------------------------------------

#define DSS_ST_RANGE 1u
#define DSS_ST_NONFINITE 2u
#define DSS_PIV_TWO 0x80000000u

// C[16 x 4] -= A[16 x k] * Bp[k x 4] with A column-major (lda) and Bp packed
// four columns per k.
static void mk_16x4(uint32_t k, const float *A, uint32_t lda, const float *Bp,
                    float *C, uint32_t ldc)
{
    float32x4_t c00 = vld1q_f32(C), c01 = vld1q_f32(C + 4), c02 = vld1q_f32(C + 8),
                c03 = vld1q_f32(C + 12);
    float32x4_t c10 = vld1q_f32(C + ldc), c11 = vld1q_f32(C + ldc + 4),
                c12 = vld1q_f32(C + ldc + 8), c13 = vld1q_f32(C + ldc + 12);
    float32x4_t c20 = vld1q_f32(C + 2u * ldc), c21 = vld1q_f32(C + 2u * ldc + 4),
                c22 = vld1q_f32(C + 2u * ldc + 8), c23 = vld1q_f32(C + 2u * ldc + 12);
    float32x4_t c30 = vld1q_f32(C + 3u * ldc), c31 = vld1q_f32(C + 3u * ldc + 4),
                c32 = vld1q_f32(C + 3u * ldc + 8), c33 = vld1q_f32(C + 3u * ldc + 12);
    for (uint32_t p = 0u; p < k; p++) {
        const float *a = A + (size_t)p * lda;
        const float32x4_t a0 = vld1q_f32(a), a1 = vld1q_f32(a + 4),
                          a2 = vld1q_f32(a + 8), a3 = vld1q_f32(a + 12);
        const float32x4_t b = vld1q_f32(Bp + 4u * p);
        c00 = vfmsq_laneq_f32(c00, a0, b, 0);
        c01 = vfmsq_laneq_f32(c01, a1, b, 0);
        c02 = vfmsq_laneq_f32(c02, a2, b, 0);
        c03 = vfmsq_laneq_f32(c03, a3, b, 0);
        c10 = vfmsq_laneq_f32(c10, a0, b, 1);
        c11 = vfmsq_laneq_f32(c11, a1, b, 1);
        c12 = vfmsq_laneq_f32(c12, a2, b, 1);
        c13 = vfmsq_laneq_f32(c13, a3, b, 1);
        c20 = vfmsq_laneq_f32(c20, a0, b, 2);
        c21 = vfmsq_laneq_f32(c21, a1, b, 2);
        c22 = vfmsq_laneq_f32(c22, a2, b, 2);
        c23 = vfmsq_laneq_f32(c23, a3, b, 2);
        c30 = vfmsq_laneq_f32(c30, a0, b, 3);
        c31 = vfmsq_laneq_f32(c31, a1, b, 3);
        c32 = vfmsq_laneq_f32(c32, a2, b, 3);
        c33 = vfmsq_laneq_f32(c33, a3, b, 3);
    }
    vst1q_f32(C, c00);
    vst1q_f32(C + 4, c01);
    vst1q_f32(C + 8, c02);
    vst1q_f32(C + 12, c03);
    vst1q_f32(C + ldc, c10);
    vst1q_f32(C + ldc + 4, c11);
    vst1q_f32(C + ldc + 8, c12);
    vst1q_f32(C + ldc + 12, c13);
    vst1q_f32(C + 2u * ldc, c20);
    vst1q_f32(C + 2u * ldc + 4, c21);
    vst1q_f32(C + 2u * ldc + 8, c22);
    vst1q_f32(C + 2u * ldc + 12, c23);
    vst1q_f32(C + 3u * ldc, c30);
    vst1q_f32(C + 3u * ldc + 4, c31);
    vst1q_f32(C + 3u * ldc + 8, c32);
    vst1q_f32(C + 3u * ldc + 12, c33);
}

// Rows [i0, m) of a block of nc <= 4 columns.
static void mk_tail(uint32_t i0, uint32_t m, uint32_t nc, uint32_t k,
                    const float *A, uint32_t lda, const float *Bp, float *C,
                    uint32_t ldc)
{
    uint32_t i = i0;
    if (nc == 4u) {
        for (; i + 16u <= m; i += 16u) mk_16x4(k, A + i, lda, Bp, C + i, ldc);
    }
    for (; i + 4u <= m; i += 4u) {
        float32x4_t acc[4];
        for (uint32_t c = 0u; c < nc; c++) acc[c] = vld1q_f32(C + (size_t)c * ldc + i);
        for (uint32_t p = 0u; p < k; p++) {
            const float32x4_t a = vld1q_f32(A + (size_t)p * lda + i);
            for (uint32_t c = 0u; c < nc; c++) {
                acc[c] = vfmsq_n_f32(acc[c], a, Bp[4u * p + c]);
            }
        }
        for (uint32_t c = 0u; c < nc; c++) vst1q_f32(C + (size_t)c * ldc + i, acc[c]);
    }
    for (; i < m; i++) {
        for (uint32_t c = 0u; c < nc; c++) {
            float acc = C[(size_t)c * ldc + i];
            for (uint32_t p = 0u; p < k; p++) {
                acc = fmaf(-A[(size_t)p * lda + i], Bp[4u * p + c], acc);
            }
            C[(size_t)c * ldc + i] = acc;
        }
    }
}

// X[c * ldx + p] = B[c + p * ldb] for c < n, p < k, in 4 x 4 register
// transposes.
static void transpose_into(float *X, uint32_t ldx, const float *B, uint32_t ldb,
                           uint32_t n, uint32_t k)
{
    uint32_t c = 0u;
    for (; c + 4u <= n; c += 4u) {
        uint32_t p = 0u;
        for (; p + 4u <= k; p += 4u) {
            const float32x4_t r0 = vld1q_f32(B + c + (size_t)p * ldb);
            const float32x4_t r1 = vld1q_f32(B + c + (size_t)(p + 1u) * ldb);
            const float32x4_t r2 = vld1q_f32(B + c + (size_t)(p + 2u) * ldb);
            const float32x4_t r3 = vld1q_f32(B + c + (size_t)(p + 3u) * ldb);
            const float32x4x2_t t01 = vtrnq_f32(r0, r1), t23 = vtrnq_f32(r2, r3);
            const float32x4_t o0 = vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0]));
            const float32x4_t o1 = vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1]));
            const float32x4_t o2 = vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0]));
            const float32x4_t o3 = vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1]));
            vst1q_f32(X + (size_t)c * ldx + p, o0);
            vst1q_f32(X + (size_t)(c + 1u) * ldx + p, o1);
            vst1q_f32(X + (size_t)(c + 2u) * ldx + p, o2);
            vst1q_f32(X + (size_t)(c + 3u) * ldx + p, o3);
        }
        for (; p < k; p++) {
            for (uint32_t r = 0u; r < 4u; r++) X[(size_t)(c + r) * ldx + p] = B[c + r + (size_t)p * ldb];
        }
    }
    for (; c < n; c++) {
        for (uint32_t p = 0u; p < k; p++) X[(size_t)c * ldx + p] = B[c + (size_t)p * ldb];
    }
}

typedef struct dss_ws {
    float *pack;    // 4 * k floats per column block, then SME operands
    size_t pack_floats;
    float *w;       // LDL^T W = L D, nf x ns
    size_t w_floats;
    double *dv;     // solve accumulators
    size_t dv_floats;
    uint32_t sme_threads;
    // Fronts being factored right now; with more than two the streaming
    // SGEMM runs on the calling thread only, leaving the other cores to them.
    const _Atomic uint32_t *busy;
    // Pivot steps (LDL^T) and transposed U blocks (LU) of the panels of one
    // outer block, for the rows below it.
    void *steps;
    float *blk;
    // Set by the solves: their updates are a few columns wide, where copying
    // the factor's block for the streaming engine costs more than it saves.
    uint32_t no_sme;
} dss_ws;

typedef struct dss_fctx dss_fctx;
typedef void (*dss_part_fn)(void *ctx, uint32_t part, dss_ws *ws);
static void dss_share(dss_fctx *X, dss_ws *ws, dss_part_fn fn, void *ctx,
                      uint32_t parts);

static int ws_reserve(float **p, size_t *have, size_t want)
{
    if (*have >= want) return 1;
    free(*p);
    *p = (float *)dss_alloc(want * sizeof(float));
    *have = *p != NULL ? want : 0u;
    return *p != NULL;
}

// C[m x n] -= A[m x k] * op(B), A column-major (lda); op(B)(p, c) is
// B[c + p * ldb] when nt (B is n x k) and B[p + c * ldb] otherwise. lower
// skips the 4-column blocks' rows above their first column. Large shapes go
// to the streaming-mode SGEMM, which overwrites a dense temporary.
static int dense_update_core(dss_ws *ws, uint32_t m, uint32_t n, uint32_t k,
                             const float *A, uint32_t lda, const float *B,
                             uint32_t ldb, int nt, float *C, uint32_t ldc,
                             int lower)
{
    if (m == 0u || n == 0u || k == 0u) return 1;
    const double work = (double)m * n * k;
    if (ws->no_sme == 0u && work >= DSS_SME_MIN_FLOPS && bm_sme_present()) {
        // T^T (n x m, row-major) = X (n x k) * Y (k x m): Y's rows are A's
        // columns, so T^T row-major is T column-major with ld m.
        const size_t need = (size_t)n * k + (size_t)k * m + (size_t)n * m + 96u;
        if (!ws_reserve(&ws->pack, &ws->pack_floats, need)) return 0;
        float *X = ws->pack;
        float *Y = X + align32((uint64_t)n * k);
        float *T = Y + align32((uint64_t)k * m);
        if (nt) {
            transpose_into(X, k, B, ldb, n, k);
        } else {
            for (uint32_t c = 0u; c < n; c++) {
                memcpy(X + (size_t)c * k, B + (size_t)c * ldb, (size_t)k * sizeof(float));
            }
        }
        for (uint32_t p = 0u; p < k; p++) {
            memcpy(Y + (size_t)p * m, A + (size_t)p * lda, (size_t)m * sizeof(float));
        }
        uint32_t th = ws->sme_threads;
        if (th == 0u && ws->busy != NULL &&
            atomic_load_explicit(ws->busy, memory_order_relaxed) > 2u) {
            th = 1u;
        }
        if (bm_sme_sgemm(n, m, k, X, Y, T, th) == BM_OK) {
            for (uint32_t c = 0u; c < n; c++) {
                float *cc = C + (size_t)c * ldc;
                const float *tc = T + (size_t)c * m;
                uint32_t i = lower ? (c & ~3u) : 0u;
                if (i > m) i = m;
                for (; i + 4u <= m; i += 4u) {
                    vst1q_f32(cc + i, vsubq_f32(vld1q_f32(cc + i), vld1q_f32(tc + i)));
                }
                for (; i < m; i++) cc[i] -= tc[i];
            }
            return 1;
        }
    }
    if (!ws_reserve(&ws->pack, &ws->pack_floats, (size_t)k * 4u + 32u)) return 0;
    float *Bp = ws->pack;
    for (uint32_t c0 = 0u; c0 < n; c0 += 4u) {
        const uint32_t nc = n - c0 < 4u ? n - c0 : 4u;
        for (uint32_t p = 0u; p < k; p++) {
            for (uint32_t c = 0u; c < 4u; c++) {
                float v = 0.0f;
                if (c < nc) {
                    v = nt ? B[(c0 + c) + (size_t)p * ldb] : B[p + (size_t)(c0 + c) * ldb];
                }
                Bp[4u * p + c] = v;
            }
        }
        const uint32_t i0 = lower ? (c0 < m ? c0 : m) : 0u;
        mk_tail(i0, m, nc, k, A, lda, Bp, C + (size_t)c0 * ldc, ldc);
    }
    return 1;
}

// A lower update wider than DSS_TRI_CHUNK columns goes in column chunks,
// each starting at its own diagonal, so the product above the diagonal is
// not computed.
static int dense_update(dss_ws *ws, uint32_t m, uint32_t n, uint32_t k,
                        const float *A, uint32_t lda, const float *B,
                        uint32_t ldb, int nt, float *C, uint32_t ldc, int lower)
{
    if (!lower || n <= DSS_TRI_CHUNK || (double)m * n * k < DSS_SME_MIN_FLOPS) {
        return dense_update_core(ws, m, n, k, A, lda, B, ldb, nt, C, ldc, lower);
    }
    int ok = 1;
    for (uint32_t c0 = 0u; c0 < n && c0 < m; c0 += DSS_TRI_CHUNK) {
        const uint32_t nc = n - c0 < DSS_TRI_CHUNK ? n - c0 : DSS_TRI_CHUNK;
        const float *Bp = nt ? B + c0 : B + (size_t)c0 * ldb;
        ok &= dense_update_core(ws, m - c0, nc, k, A + c0, lda, Bp, ldb, nt,
                                C + (size_t)c0 * ldc + c0, ldc, 1);
    }
    return ok;
}

// x[i] -= a[i] * s for i below m.
static void axpy_sub(float *x, const float *a, float s, uint32_t m)
{
    uint32_t i = 0u;
    const float32x4_t sv = vdupq_n_f32(s);
    for (; i + 8u <= m; i += 8u) {
        vst1q_f32(x + i, vfmsq_f32(vld1q_f32(x + i), vld1q_f32(a + i), sv));
        vst1q_f32(x + i + 4, vfmsq_f32(vld1q_f32(x + i + 4), vld1q_f32(a + i + 4), sv));
    }
    for (; i < m; i++) x[i] = fmaf(-a[i], s, x[i]);
}

static void scale_div(float *x, float d, uint32_t m)
{
    uint32_t i = 0u;
    const float32x4_t dv = vdupq_n_f32(d);
    for (; i + 4u <= m; i += 4u) vst1q_f32(x + i, vdivq_f32(vld1q_f32(x + i), dv));
    for (; i < m; i++) x[i] = x[i] / d;
}

#define DSS_FMS8(k)                                                     \
    do {                                                                \
        a[k] = vfmsq_laneq_f32(a[k], xa, (k) < 4 ? l0 : l1, (k) & 3);   \
        b[k] = vfmsq_laneq_f32(b[k], xb, (k) < 4 ? l0 : l1, (k) & 3);   \
    } while (0)

// Rows i .. i + 7 of the panel columns col[0 .. pw) below their diagonal
// block: x_j = (a_j - sum_{k<j} x_k c_kj) / c_jj with c_kj = cr[k][j]. Eight
// columns at a time stay in 16 registers while the solved columns before
// them stream through; each column still subtracts its terms for k
// ascending, one fused operation each, and then divides.
static inline void panel_rows8(float *const *col, const float *const *cr,
                               uint32_t pw, uint32_t i)
{
    uint32_t c0 = 0u;
    for (; c0 + 8u <= pw; c0 += 8u) {
        float32x4_t a[8], b[8];
        for (uint32_t c = 0u; c < 8u; c++) {
            a[c] = vld1q_f32(col[c0 + c] + i);
            b[c] = vld1q_f32(col[c0 + c] + i + 4u);
        }
        for (uint32_t k = 0u; k < c0; k++) {
            const float32x4_t xa = vld1q_f32(col[k] + i);
            const float32x4_t xb = vld1q_f32(col[k] + i + 4u);
            const float32x4_t l0 = vld1q_f32(cr[k] + c0);
            const float32x4_t l1 = vld1q_f32(cr[k] + c0 + 4u);
            DSS_FMS8(0);
            DSS_FMS8(1);
            DSS_FMS8(2);
            DSS_FMS8(3);
            DSS_FMS8(4);
            DSS_FMS8(5);
            DSS_FMS8(6);
            DSS_FMS8(7);
        }
        for (uint32_t c = 0u; c < 8u; c++) {
            const float *lc = cr[c0 + c] + c0;
            const float32x4_t d = vdupq_n_f32(lc[c]);
            a[c] = vdivq_f32(a[c], d);
            b[c] = vdivq_f32(b[c], d);
            vst1q_f32(col[c0 + c] + i, a[c]);
            vst1q_f32(col[c0 + c] + i + 4u, b[c]);
            for (uint32_t e = c + 1u; e < 8u; e++) {
                const float32x4_t l = vdupq_n_f32(lc[e]);
                a[e] = vfmsq_f32(a[e], a[c], l);
                b[e] = vfmsq_f32(b[e], b[c], l);
            }
        }
    }
    for (uint32_t j = c0; j < pw; j++) {
        float32x4_t a = vld1q_f32(col[j] + i);
        float32x4_t b = vld1q_f32(col[j] + i + 4u);
        for (uint32_t k = 0u; k < j; k++) {
            const float32x4_t l = vdupq_n_f32(cr[k][j]);
            a = vfmsq_f32(a, vld1q_f32(col[k] + i), l);
            b = vfmsq_f32(b, vld1q_f32(col[k] + i + 4u), l);
        }
        const float32x4_t d = vdupq_n_f32(cr[j][j]);
        vst1q_f32(col[j] + i, vdivq_f32(a, d));
        vst1q_f32(col[j] + i + 4u, vdivq_f32(b, d));
    }
}

#undef DSS_FMS8

// Rows i0 .. nf - 1 of the panel columns, as panel_rows8 does them.
static void panel_rows(float *const *col, const float *const *cr, uint32_t pw,
                       uint32_t i0, uint32_t nf)
{
    uint32_t i = i0;
    for (; i + 8u <= nf; i += 8u) panel_rows8(col, cr, pw, i);
    for (; i + 4u <= nf; i += 4u) {
        float32x4_t x[BM_DSS_PANEL];
        for (uint32_t j = 0u; j < pw; j++) {
            float32x4_t acc = vld1q_f32(col[j] + i);
            for (uint32_t k = 0u; k < j; k++) {
                acc = vfmsq_f32(acc, x[k], vdupq_n_f32(cr[k][j]));
            }
            x[j] = vdivq_f32(acc, vdupq_n_f32(cr[j][j]));
            vst1q_f32(col[j] + i, x[j]);
        }
    }
    for (; i < nf; i++) {
        float x[BM_DSS_PANEL];
        for (uint32_t j = 0u; j < pw; j++) {
            float acc = col[j][i];
            for (uint32_t k = 0u; k < j; k++) acc = fmaf(-x[k], cr[k][j], acc);
            x[j] = acc / cr[j][j];
            col[j][i] = x[j];
        }
    }
}

// Columns [p0, p1) of a Cholesky front: the diagonal block column by
// column, then rows p1 .. rl - 1 below it as
// x_j = (a_j - sum_{k<j} x_k L_jk) / L_jj. The fused operations and their
// order are those of a column-by-column sweep, so the result is the same.
static void chol_panel(float *F, uint32_t nf, uint32_t p0, uint32_t p1,
                       uint32_t rl, uint32_t *flag)
{
    for (uint32_t j = p0; j < p1; j++) {
        float *cj = F + (size_t)j * nf;
        const float d = cj[j];
        float l;
        if (!isfinite(d)) {
            *flag |= DSS_ST_NONFINITE;
            l = INFINITY;
        } else if (!(d > 0.0f)) {
            *flag |= DSS_ST_RANGE;
            l = INFINITY;
        } else {
            l = sqrtf(d);
        }
        cj[j] = l;
        scale_div(cj + j + 1u, l, p1 - j - 1u);
        for (uint32_t k = j + 1u; k < p1; k++) {
            axpy_sub(F + (size_t)k * nf + k, cj + k, cj[k], p1 - k);
        }
    }
    const uint32_t pw = p1 - p0;
    float *col[BM_DSS_PANEL];
    const float *cr[BM_DSS_PANEL];
    for (uint32_t j = 0u; j < pw; j++) {
        col[j] = F + (size_t)(p0 + j) * nf;
        cr[j] = col[j] + p0;
    }
    panel_rows(col, cr, pw, p1, rl);
}

// Symmetric interchange of rows and columns a < b of a lower-stored front,
// rows below lim left alone.
static void sym_swap(float *F, uint32_t lim, uint32_t nf, uint32_t a,
                     uint32_t b)
{
    float t;
    for (uint32_t c = 0u; c < a; c++) {
        t = F[(size_t)c * nf + a];
        F[(size_t)c * nf + a] = F[(size_t)c * nf + b];
        F[(size_t)c * nf + b] = t;
    }
    t = F[(size_t)a * nf + a];
    F[(size_t)a * nf + a] = F[(size_t)b * nf + b];
    F[(size_t)b * nf + b] = t;
    for (uint32_t k = a + 1u; k < b; k++) {
        t = F[(size_t)a * nf + k];
        F[(size_t)a * nf + k] = F[(size_t)k * nf + b];
        F[(size_t)k * nf + b] = t;
    }
    for (uint32_t i = b + 1u; i < lim; i++) {
        t = F[(size_t)a * nf + i];
        F[(size_t)a * nf + i] = F[(size_t)b * nf + i];
        F[(size_t)b * nf + i] = t;
    }
}

enum { DSS_STEP_ONE, DSS_STEP_ONE_ZERO, DSS_STEP_TWO, DSS_STEP_TWO_ZERO };

#define DSS_LDLT_ROWS 32u

// One pivot step of an LDL^T panel, kept to be applied to the rows below it.
typedef struct dss_ldlt_step {
    uint32_t kind, j, a, b; // a < b swapped first, a == b for none
    float d, d11, d22, den;
} dss_ldlt_step;

// Rows [i0, i1) of the panel columns, at most DSS_LDLT_ROWS: every step of
// the diagonal block in order, with its interchange, its division and its
// update, as the same expressions a whole-column sweep evaluates, then
// W = L D for these rows.
static void ldlt_rows(float *F, uint32_t nf, uint32_t p0, uint32_t p1,
                      uint32_t i0, uint32_t i1, const dss_ldlt_step *st,
                      uint32_t nst, const float (*vt)[2u * BM_DSS_PANEL],
                      const uint32_t *piv, float *W)
{
    const uint32_t r = i1 - i0;
    for (uint32_t t = 0u; t < nst; t++) {
        const dss_ldlt_step *q = st + t;
        const uint32_t j = q->j;
        if (q->a != q->b) {
            float *ca = F + (size_t)q->a * nf + i0, *cb = F + (size_t)q->b * nf + i0;
            uint32_t i = 0u;
            for (; i + 4u <= r; i += 4u) {
                const float32x4_t x = vld1q_f32(ca + i);
                vst1q_f32(ca + i, vld1q_f32(cb + i));
                vst1q_f32(cb + i, x);
            }
            for (; i < r; i++) {
                const float x = ca[i];
                ca[i] = cb[i];
                cb[i] = x;
            }
        }
        float *cj = F + (size_t)j * nf + i0;
        const float *vk = vt[t];
        if (q->kind == DSS_STEP_ONE) {
            scale_div(cj, q->d, r);
            for (uint32_t k = j + 1u; k < p1; k++) {
                axpy_sub(F + (size_t)k * nf + i0, cj, vk[k - p0], r);
            }
        } else if (q->kind == DSS_STEP_ONE_ZERO) {
            memset(cj, 0, (size_t)r * sizeof(float));
        } else {
            float *cj1 = cj + nf;
            if (q->kind == DSS_STEP_TWO_ZERO) {
                memset(cj, 0, (size_t)r * sizeof(float));
                memset(cj1, 0, (size_t)r * sizeof(float));
                continue;
            }
            const float d11 = q->d11, d22 = q->d22, den = q->den;
            for (uint32_t i = 0u; i < r; i++) {
                const float x = cj[i], y = cj1[i];
                cj[i] = (d11 * x - y) / den;
                cj1[i] = (d22 * y - x) / den;
            }
            for (uint32_t k = j + 2u; k < p1; k++) {
                float *ck = F + (size_t)k * nf + i0;
                const float vx = vk[2u * (k - p0)], vy = vk[2u * (k - p0) + 1u];
                for (uint32_t i = 0u; i < r; i++) {
                    ck[i] = ck[i] - cj[i] * vx - cj1[i] * vy;
                }
            }
        }
    }
    for (uint32_t j = p0; j < p1;) {
        const float *cj = F + (size_t)j * nf;
        float *wj = W + (size_t)j * nf;
        if ((piv[j] & DSS_PIV_TWO) != 0u) {
            const float *cj1 = cj + nf;
            float *wj1 = wj + nf;
            const float a = isfinite(cj[j]) ? cj[j] : 0.0f;
            const float b = isfinite(cj[j + 1u]) ? cj[j + 1u] : 0.0f;
            const float c = isfinite(cj1[j + 1u]) ? cj1[j + 1u] : 0.0f;
            for (uint32_t i = i0; i < i1; i++) {
                wj[i] = cj[i] * a + cj1[i] * b;
                wj1[i] = cj[i] * b + cj1[i] * c;
            }
            j += 2u;
        } else {
            const float d = isfinite(cj[j]) ? cj[j] : 0.0f;
            for (uint32_t i = i0; i < i1; i++) wj[i] = cj[i] * d;
            j += 1u;
        }
    }
}

// Bunch-Kaufman with candidates restricted to the panel's rows. piv gets
// the front-local partner of each interchange, DSS_PIV_TWO marking the
// first column of a 2x2 pivot. Rows below the panel never pivot, so the
// steps are chosen on the diagonal block alone, logged in st and vt (room
// for p1 - p0 steps), and then applied to rows p1 .. rl - 1 a few at a time;
// W receives L D for those rows. Returns the number of steps.
static uint32_t ldlt_panel(float *F, uint32_t nf, uint32_t p0, uint32_t p1,
                           uint32_t rl, uint32_t *piv, float *W,
                           int allow_singular, uint32_t *flag,
                           dss_ldlt_step *st, float (*vt)[2u * BM_DSS_PANEL])
{
    const float alpha = 0.6403882032022076f;
    uint32_t nst = 0u;
    uint32_t j = p0;
    while (j < p1) {
        float *cj = F + (size_t)j * nf;
        const float ajj = fabsf(cj[j]);
        uint32_t r = j;
        float lam = 0.0f;
        for (uint32_t i = j + 1u; i < p1; i++) {
            if (fabsf(cj[i]) > lam) {
                lam = fabsf(cj[i]);
                r = i;
            }
        }
        int two = 0;
        uint32_t sw = j;
        if (!isfinite(ajj) || !isfinite(lam)) {
            *flag |= DSS_ST_NONFINITE;
        } else if (!(ajj >= alpha * lam)) {
            float sig = 0.0f;
            for (uint32_t k = j; k < r; k++) {
                sig = fmaxf(sig, fabsf(F[(size_t)k * nf + r]));
            }
            for (uint32_t i = r + 1u; i < p1; i++) {
                sig = fmaxf(sig, fabsf(F[(size_t)r * nf + i]));
            }
            if (!isfinite(sig)) {
                *flag |= DSS_ST_NONFINITE;
            } else if (ajj >= alpha * lam * (lam / sig)) {
                sw = j;
            } else if (fabsf(F[(size_t)r * nf + r]) >= alpha * sig) {
                sw = r;
            } else {
                two = 1;
                sw = r;
            }
        }
        dss_ldlt_step *q = st + nst;
        float *vk = vt[nst++];
        q->j = j;
        if (!two) {
            if (sw != j) sym_swap(F, p1, nf, j, sw);
            q->a = j;
            q->b = sw;
            piv[j] = sw;
            const float d = cj[j];
            const uint32_t m = p1 - j - 1u;
            for (uint32_t k = j + 1u; k < p1; k++) vk[k - p0] = cj[k];
            q->d = d;
            if (d == 0.0f || !isfinite(d)) {
                if (!isfinite(d)) {
                    *flag |= DSS_ST_NONFINITE;
                } else if (!allow_singular) {
                    *flag |= DSS_ST_RANGE;
                    cj[j] = INFINITY;
                }
                q->kind = DSS_STEP_ONE_ZERO;
                memset(cj + j + 1u, 0, (size_t)m * sizeof(float));
            } else {
                q->kind = DSS_STEP_ONE;
                scale_div(cj + j + 1u, d, m);
                for (uint32_t k = j + 1u; k < p1; k++) {
                    axpy_sub(F + (size_t)k * nf + k, cj + k, vk[k - p0], p1 - k);
                }
            }
            j += 1u;
            continue;
        }
        if (sw != j + 1u) sym_swap(F, p1, nf, j + 1u, sw);
        q->a = j + 1u;
        q->b = sw;
        piv[j] = j | DSS_PIV_TWO;
        piv[j + 1u] = sw;
        float *cj1 = cj + nf;
        const float a = cj[j], b = cj[j + 1u], c = cj1[j + 1u];
        const float d11 = c / b, d22 = a / b;
        const float den = (d11 * d22 - 1.0f) * b;
        q->d11 = d11;
        q->d22 = d22;
        q->den = den;
        for (uint32_t k = j + 2u; k < p1; k++) {
            vk[2u * (k - p0)] = cj[k];
            vk[2u * (k - p0) + 1u] = cj1[k];
        }
        if (!(den != 0.0f) || !isfinite(den)) {
            if (!isfinite(den)) {
                *flag |= DSS_ST_NONFINITE;
            } else if (!allow_singular) {
                *flag |= DSS_ST_RANGE;
                cj[j] = INFINITY;
                cj1[j + 1u] = INFINITY;
                cj[j + 1u] = 0.0f;
            } else {
                cj[j] = 0.0f;
                cj1[j + 1u] = 0.0f;
                cj[j + 1u] = 0.0f;
            }
            q->kind = DSS_STEP_TWO_ZERO;
            for (uint32_t i = j + 2u; i < p1; i++) {
                cj[i] = 0.0f;
                cj1[i] = 0.0f;
            }
        } else {
            q->kind = DSS_STEP_TWO;
            for (uint32_t i = j + 2u; i < p1; i++) {
                const float x = cj[i], y = cj1[i];
                cj[i] = (d11 * x - y) / den;
                cj1[i] = (d22 * y - x) / den;
            }
            for (uint32_t k = j + 2u; k < p1; k++) {
                float *ck = F + (size_t)k * nf;
                const float vx = vk[2u * (k - p0)], vy = vk[2u * (k - p0) + 1u];
                for (uint32_t i = k; i < p1; i++) {
                    ck[i] = ck[i] - cj[i] * vx - cj1[i] * vy;
                }
            }
        }
        j += 2u;
    }
    for (uint32_t i0 = p1; i0 < rl; i0 += DSS_LDLT_ROWS) {
        const uint32_t i1 = rl - i0 > DSS_LDLT_ROWS ? i0 + DSS_LDLT_ROWS : rl;
        ldlt_rows(F, nf, p0, p1, i0, i1, st, nst, (const float (*)[2u * BM_DSS_PANEL])vt,
                  piv, W);
    }
    return nst;
}

// Threshold partial pivoting among the panel's rows. Row interchanges run
// across the columns of the outer block [P0, P1) here; the other columns
// of the front and of U12 take them after the block (u12_part).
static void lu_panel(float *F, uint32_t nf, uint32_t P0, uint32_t P1,
                     uint32_t p0, uint32_t p1, uint32_t rl, float tau,
                     uint32_t *piv, uint32_t *flag, float *ut)
{
    for (uint32_t j = p0; j < p1; j++) {
        float *cj = F + (size_t)j * nf;
        uint32_t r = j;
        float mx = fabsf(cj[j]);
        for (uint32_t i = j + 1u; i < p1; i++) {
            if (fabsf(cj[i]) > mx) {
                mx = fabsf(cj[i]);
                r = i;
            }
        }
        if (!isfinite(mx)) *flag |= DSS_ST_NONFINITE;
        if (fabsf(cj[j]) >= tau * mx) r = j;
        piv[j] = r;
        if (r != j) {
            for (uint32_t c = P0; c < P1; c++) {
                const float t = F[(size_t)c * nf + j];
                F[(size_t)c * nf + j] = F[(size_t)c * nf + r];
                F[(size_t)c * nf + r] = t;
            }
        }
        float d = cj[j];
        if (d == 0.0f) {
            *flag |= DSS_ST_RANGE;
            d = INFINITY;
            cj[j] = d;
        } else if (!isfinite(d)) {
            *flag |= DSS_ST_NONFINITE;
        }
        scale_div(cj + j + 1u, d, p1 - j - 1u);
        for (uint32_t k = j + 1u; k < p1; k++) {
            float *ck = F + (size_t)k * nf;
            axpy_sub(ck + j + 1u, cj + j + 1u, ck[j], p1 - j - 1u);
        }
    }
    // Rows below the panel never pivot, so rows p1 .. rl - 1 are solved after
    // it against U of the diagonal block, held transposed in ut (p1 - p0
    // rows of BM_DSS_PANEL) so each row of terms is contiguous: the same
    // operations in the same order as updating them at every step.
    const uint32_t pw = p1 - p0;
    float *col[BM_DSS_PANEL];
    const float *cr[BM_DSS_PANEL];
    for (uint32_t j = 0u; j < pw; j++) {
        col[j] = F + (size_t)(p0 + j) * nf;
        cr[j] = ut + (size_t)j * BM_DSS_PANEL;
        for (uint32_t k = 0u; k <= j; k++) ut[(size_t)k * BM_DSS_PANEL + j] = col[j][p0 + k];
    }
    panel_rows(col, cr, pw, p1, rl);
}

#define DSS_TRS(k)                                                     \
    do {                                                               \
        const float *l_ = lz + (k) * BM_DSS_PANEL;                     \
        const float32x4_t s0_ = x0[(k) >> 2];                          \
        const float32x4_t s1_ = x1[(k) >> 2];                          \
        const float32x4_t s2_ = x2[(k) >> 2];                          \
        for (uint32_t v_ = (k) >> 2; v_ < 8u; v_++) {                  \
            const float32x4_t l4_ = vld1q_f32(l_ + 4u * v_);           \
            x0[v_] = vfmsq_laneq_f32(x0[v_], l4_, s0_, (k) & 3);       \
            x1[v_] = vfmsq_laneq_f32(x1[v_], l4_, s1_, (k) & 3);       \
            x2[v_] = vfmsq_laneq_f32(x2[v_], l4_, s2_, (k) & 3);       \
        }                                                              \
    } while (0)

// X = L^{-1} X for the lower diagonal block (ones on its diagonal) of the
// panel [p0, p0 + pw) of F, on nc columns of X (column-major, ldx):
// x_i -= l_ik x_k for k ascending, one fused operation each. A full panel keeps three columns at
// a time in registers against a copy of the block's strict lower part,
// zero on and above the diagonal.
static void trsm_unit_cols(const float *F, uint32_t nf, uint32_t p0,
                           uint32_t pw, float *X, uint32_t ldx, uint32_t nc)
{
    uint32_t c = 0u;
    if (pw == BM_DSS_PANEL) {
        _Alignas(16) float lz[BM_DSS_PANEL * BM_DSS_PANEL];
        for (uint32_t k = 0u; k < BM_DSS_PANEL; k++) {
            const float *lk = F + (size_t)(p0 + k) * nf + p0;
            for (uint32_t i = 0u; i < BM_DSS_PANEL; i++) {
                lz[k * BM_DSS_PANEL + i] = i > k ? lk[i] : 0.0f;
            }
        }
        for (; c < nc; c += 3u) {
            // A last group of one or two columns repeats its first column.
            float *p[3];
            p[0] = X + (size_t)c * ldx;
            p[1] = c + 1u < nc ? p[0] + ldx : p[0];
            p[2] = c + 2u < nc ? p[0] + 2u * (size_t)ldx : p[0];
            float32x4_t x0[8], x1[8], x2[8];
            for (uint32_t v = 0u; v < 8u; v++) {
                x0[v] = vld1q_f32(p[0] + 4u * v);
                x1[v] = vld1q_f32(p[1] + 4u * v);
                x2[v] = vld1q_f32(p[2] + 4u * v);
            }
            DSS_TRS(0); DSS_TRS(1); DSS_TRS(2); DSS_TRS(3);
            DSS_TRS(4); DSS_TRS(5); DSS_TRS(6); DSS_TRS(7);
            DSS_TRS(8); DSS_TRS(9); DSS_TRS(10); DSS_TRS(11);
            DSS_TRS(12); DSS_TRS(13); DSS_TRS(14); DSS_TRS(15);
            DSS_TRS(16); DSS_TRS(17); DSS_TRS(18); DSS_TRS(19);
            DSS_TRS(20); DSS_TRS(21); DSS_TRS(22); DSS_TRS(23);
            DSS_TRS(24); DSS_TRS(25); DSS_TRS(26); DSS_TRS(27);
            DSS_TRS(28); DSS_TRS(29); DSS_TRS(30); DSS_TRS(31);
            for (uint32_t v = 0u; v < 8u; v++) {
                vst1q_f32(p[2] + 4u * v, x2[v]);
                vst1q_f32(p[1] + 4u * v, x1[v]);
                vst1q_f32(p[0] + 4u * v, x0[v]);
            }
        }
        return;
    }
    for (; c < nc; c++) {
        float *x = X + (size_t)c * ldx;
        for (uint32_t k = 0u; k < pw; k++) {
            const float xk = x[k];
            const float *lk = F + (size_t)(p0 + k) * nf + p0;
            for (uint32_t i = k + 1u; i < pw; i++) x[i] = fmaf(-lk[i], xk, x[i]);
        }
    }
}

#undef DSS_TRS

// Parts of one front's work that DAG workers waiting for a task may take.
typedef struct dss_job {
    dss_part_fn fn;
    void *ctx;
    uint32_t parts;
    _Atomic uint32_t next;
    _Atomic uint32_t users; // workers inside job_run
} dss_job;

struct dss_fctx {
    const bm_dss_symbolic *S;
    uint32_t kind;
    uint32_t batch;
    float shift;
    float tau;
    int allow_singular;
    const float *values;
    float *factor;
    uint32_t *lpiv;          // [B][n] front-local pivots
    float *upd;              // update blocks, upd_floats per slot
    uint32_t slots;
    _Atomic uint32_t *mstat; // per matrix
    uint32_t threads;
    dss_ws ws[BM_DSS_MAX_THREADS];
    _Atomic uint32_t ws_next;
    _Atomic uint32_t oom;
    // DAG schedule over (matrix, supernode)
    pthread_mutex_t mu;
    pthread_cond_t cv;
    uint32_t *stack;
    uint32_t top;
    uint32_t *pending;
    uint64_t ntasks;
    uint64_t done;
    _Atomic uint32_t next_matrix;
    _Atomic uint32_t busy;   // DAG tasks being factored
    dss_job *job;            // shared parts on offer, guarded by mu
    uint64_t job_seq;
    uint32_t idle;           // workers waiting on cv
    const uint8_t *mask;     // supernodes to factor (NULL: all)
};

static void job_run(dss_job *J, dss_ws *ws)
{
    for (;;) {
        const uint32_t p = atomic_fetch_add_explicit(&J->next, 1u, memory_order_relaxed);
        if (p >= J->parts) break;
        J->fn(J->ctx, p, ws);
    }
}

// Runs parts 0 .. parts - 1 of fn on this thread and on any DAG worker that
// is waiting for a task, and returns when every part has finished. What a
// part computes never depends on which thread runs it.
static void dss_share(dss_fctx *X, dss_ws *ws, dss_part_fn fn, void *ctx,
                      uint32_t parts)
{
    dss_job J;
    J.fn = fn;
    J.ctx = ctx;
    J.parts = parts;
    atomic_init(&J.next, 0u);
    atomic_init(&J.users, 0u);
    int posted = 0;
    if (parts > 1u && X->stack != NULL) {
        pthread_mutex_lock(&X->mu);
        if (X->job == NULL && X->idle > 0u) {
            X->job = &J;
            X->job_seq++;
            posted = 1;
            pthread_cond_broadcast(&X->cv);
        }
        pthread_mutex_unlock(&X->mu);
    }
    job_run(&J, ws);
    if (posted) {
        pthread_mutex_lock(&X->mu);
        X->job = NULL;
        pthread_mutex_unlock(&X->mu);
        while (atomic_load_explicit(&J.users, memory_order_acquire) != 0u) sched_yield();
    }
}

// Fronts this large share their assembly and the rows below each outer
// block with DAG workers that are waiting for a task; the rows go in parts
// of DSS_SHARE_ROWS, each through every panel of the block.
#define DSS_SHARE_NF 1024u
#define DSS_SHARE_ROWS 128u
#define DSS_ASM_PARTS 32u

// One front's assembly, split by the front index a value lands on: column
// j < ns of F, or row j - ns of U and column j - ns of the update block.
// Each entry gets its value, the shift and then the children's
// contributions in that order, whichever part does it.
typedef struct dss_asm {
    const dss_fctx *X;
    const uint32_t *I;
    float *F, *U, *C;
    const float *upd;
    const float *val;
    uint32_t ns, nf, ms;
    int lu;
    uint32_t bounds[DSS_ASM_PARTS + 1u];
    _Atomic uint32_t flag;
} dss_asm;

static uint32_t first_at_least(const uint32_t *map, uint32_t n, uint32_t v)
{
    uint32_t lo = 0u, hi = n;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2u;
        if (map[mid] < v) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static void asm_part(void *ctx, uint32_t part, dss_ws *ws)
{
    (void)ws;
    dss_asm *A = (dss_asm *)ctx;
    const bm_dss_symbolic *S = A->X->S;
    const uint32_t *I = A->I;
    const uint32_t ns = A->ns, nf = A->nf, ms = A->ms;
    const uint32_t lo = A->bounds[part], hi = A->bounds[part + 1u];
    const int lu = A->lu;
    float *F = A->F, *U = A->U, *C = A->C;
    uint32_t flag = 0u;
    const uint32_t fh = hi < ns ? hi : ns;
    for (uint32_t j = lo; j < fh; j++) memset(F + (size_t)j * nf, 0, (size_t)nf * sizeof(float));
    for (uint32_t j = lo > ns ? lo : ns; j < hi; j++) {
        memset(C + (size_t)(j - ns) * ms, 0, (size_t)ms * sizeof(float));
        if (lu) memset(U + (size_t)(j - ns) * ns, 0, (size_t)ns * sizeof(float));
    }
    const uint64_t fl = (uint64_t)nf * ns;
    for (uint32_t t = I[SNI_ASM]; t < I[SNI_ASM] + I[SNI_NASM]; t++) {
        const uint32_t d = S->asm_dst[t];
        const uint32_t j = d < fl ? d / nf : ns + (uint32_t)((d - fl) / ns);
        if (j < lo || j >= hi) continue;
        const float v = A->val[S->asm_src[t]];
        if (!isfinite(v)) flag |= DSS_ST_NONFINITE;
        F[d] = v;
    }
    if (A->X->shift != 0.0f) {
        for (uint32_t j = lo; j < fh; j++) F[(size_t)j * nf + j] += A->X->shift;
    }
    for (uint32_t t = I[SNI_CHILD]; t < I[SNI_CHILD] + I[SNI_NCHILD]; t++) {
        const uint32_t ch = S->child[t];
        const uint32_t *J = S->sni + (size_t)ch * SNI_FIELDS;
        const uint32_t mc = J[SNI_NF] - J[SNI_NS];
        const uint32_t *map = S->relmap + J[SNI_RELMAP];
        const float *Cc = A->upd + J[SNI_UOFF];
        const uint32_t b0 = first_at_least(map, mc, lo), b1 = first_at_least(map, mc, hi);
        for (uint32_t bb = b0; bb < b1; bb++) {
            const uint32_t rb = map[bb];
            const float *col = Cc + (size_t)bb * mc;
            // map is strictly increasing, so map[a + 3] == map[a] + 3 means
            // four consecutive targets, added as one vector.
            uint32_t a = lu ? 0u : bb;
            if (rb < ns) {
                float *dst = F + (size_t)rb * nf;
                while (a + 4u <= mc) {
                    const uint32_t ra = map[a];
                    if (map[a + 3u] == ra + 3u) {
                        vst1q_f32(dst + ra, vaddq_f32(vld1q_f32(dst + ra), vld1q_f32(col + a)));
                        a += 4u;
                    } else {
                        dst[ra] += col[a];
                        a++;
                    }
                }
                for (; a < mc; a++) dst[map[a]] += col[a];
            } else {
                float *dst = C + (size_t)(rb - ns) * ms - ns;
                float *ud = U + (size_t)(rb - ns) * ns;
                while (a + 4u <= mc) {
                    const uint32_t ra = map[a];
                    if (map[a + 3u] == ra + 3u && (ra >= ns || ra + 3u < ns)) {
                        float *q = ra < ns ? ud + ra : dst + ra;
                        vst1q_f32(q, vaddq_f32(vld1q_f32(q), vld1q_f32(col + a)));
                        a += 4u;
                    } else {
                        if (ra < ns) {
                            ud[ra] += col[a];
                        } else {
                            dst[ra] += col[a];
                        }
                        a++;
                    }
                }
                for (; a < mc; a++) {
                    const uint32_t ra = map[a];
                    if (ra < ns) {
                        ud[ra] += col[a];
                    } else {
                        dst[ra] += col[a];
                    }
                }
            }
        }
    }
    if (flag != 0u) atomic_fetch_or_explicit(&A->flag, flag, memory_order_relaxed);
}

// The rows of a large front below one outer block [P0, P1), in parts of
// DSS_SHARE_ROWS rows, each taken through every panel of the block after the
// block's own rows are done.
typedef struct dss_rows {
    const dss_fctx *X;
    float *F, *W;
    const uint32_t *pan;
    const uint32_t *lp;
    const dss_ldlt_step *st;
    const float (*vt)[2u * BM_DSS_PANEL];
    const float *ut;
    uint32_t nf, q, qe, P0, P1;
    uint32_t st_off[DSS_OUTER_BLOCK + 1u];
    _Atomic uint32_t oom;
} dss_rows;

static void rows_part(void *ctx, uint32_t part, dss_ws *ws)
{
    dss_rows *R = (dss_rows *)ctx;
    const uint32_t nf = R->nf, P0 = R->P0, P1 = R->P1;
    const uint32_t i0 = P1 + part * DSS_SHARE_ROWS;
    const uint32_t i1 = nf - i0 > DSS_SHARE_ROWS ? i0 + DSS_SHARE_ROWS : nf;
    const uint32_t kind = R->X->kind;
    float *F = R->F;
    int ok = 1;
    for (uint32_t r = R->q; r < R->qe; r++) {
        const uint32_t p0 = R->pan[r], p1 = R->pan[r + 1u], pw = p1 - p0;
        float *col[BM_DSS_PANEL];
        const float *cr[BM_DSS_PANEL];
        for (uint32_t j = 0u; j < pw; j++) col[j] = F + (size_t)(p0 + j) * nf;
        if (kind == BM_DSS_KIND_SPD) {
            for (uint32_t j = 0u; j < pw; j++) cr[j] = col[j] + p0;
            panel_rows(col, cr, pw, i0, i1);
        } else if (kind == BM_DSS_KIND_SYM) {
            const uint32_t o = R->st_off[r - R->q];
            ldlt_rows(F, nf, p0, p1, i0, i1, R->st + o, R->st_off[r - R->q + 1u] - o,
                      R->vt + o, R->lp, R->W);
        } else {
            const float *ut = R->ut + (size_t)(p0 - P0) * BM_DSS_PANEL;
            for (uint32_t j = 0u; j < pw; j++) cr[j] = ut + (size_t)j * BM_DSS_PANEL;
            panel_rows(col, cr, pw, i0, i1);
        }
        if (p1 >= P1) continue;
        if (kind == BM_DSS_KIND_UNSYM) {
            ok &= dense_update(ws, i1 - i0, P1 - p1, pw, F + (size_t)p0 * nf + i0, nf,
                               F + (size_t)p1 * nf + p0, nf, 0,
                               F + (size_t)p1 * nf + i0, nf, 0);
        } else {
            const float *B = kind == BM_DSS_KIND_SPD ? F : R->W;
            ok &= dense_update(ws, i1 - i0, P1 - p1, pw, F + (size_t)p0 * nf + i0, nf,
                               B + (size_t)p0 * nf + p1, nf, 1,
                               F + (size_t)p1 * nf + i0, nf, 0);
        }
    }
    if (!ok) atomic_store(&R->oom, 1u);
}

// After an LU outer block [P0, P1), every column of the front outside it
// and every column of U12 takes the block's row interchanges in pivot
// order; the columns right of the block are then solved against its lower
// part (ones on the diagonal), panel by panel. Parts hold DSS_U12_LEFT columns left of the
// block, then DSS_U12_COLS columns of F right of it, then of U12.
#define DSS_U12_LEFT 256u
#define DSS_U12_COLS 48u

typedef struct dss_u12 {
    float *F, *U;
    const uint32_t *pan;
    const uint32_t *lp;
    uint32_t nf, ns, ms, q, qe, P0, P1;
    uint32_t nleft, nright;
    _Atomic uint32_t oom;
} dss_u12;

static void u12_part(void *ctx, uint32_t part, dss_ws *ws)
{
    dss_u12 *Q = (dss_u12 *)ctx;
    const uint32_t nf = Q->nf, P0 = Q->P0, P1 = Q->P1;
    float *base = Q->F;
    uint32_t ld = nf, c0, c1;
    if (part < Q->nleft) {
        c0 = part * DSS_U12_LEFT;
        c1 = P0 - c0 > DSS_U12_LEFT ? c0 + DSS_U12_LEFT : P0;
    } else if (part < Q->nleft + Q->nright) {
        c0 = P1 + (part - Q->nleft) * DSS_U12_COLS;
        c1 = Q->ns - c0 > DSS_U12_COLS ? c0 + DSS_U12_COLS : Q->ns;
    } else {
        base = Q->U;
        ld = Q->ns;
        c0 = (part - Q->nleft - Q->nright) * DSS_U12_COLS;
        c1 = Q->ms - c0 > DSS_U12_COLS ? c0 + DSS_U12_COLS : Q->ms;
    }
    const uint32_t *lp = Q->lp;
    for (uint32_t c = c0; c < c1; c++) {
        float *x = base + (size_t)c * ld;
        for (uint32_t j = P0; j < P1; j++) {
            const uint32_t r = lp[j];
            if (r != j) {
                const float t = x[j];
                x[j] = x[r];
                x[r] = t;
            }
        }
    }
    if (part < Q->nleft) return;
    float *Xc = base + (size_t)c0 * ld;
    const float *F = Q->F;
    int ok = 1;
    for (uint32_t r = Q->q; r < Q->qe; r++) {
        const uint32_t p0 = Q->pan[r], p1 = Q->pan[r + 1u], pw = p1 - p0;
        trsm_unit_cols(F, nf, p0, pw, Xc + p0, ld, c1 - c0);
        if (p1 < P1) {
            ok &= dense_update(ws, P1 - p1, c1 - c0, pw, F + (size_t)p0 * nf + p1, nf,
                               Xc + p0, ld, 0, Xc + p1, ld, 0);
        }
    }
    if (!ok) atomic_store(&Q->oom, 1u);
}

static void front_factor(dss_fctx *X, dss_ws *ws, uint32_t b, uint32_t s,
                         float *upd)
{
    const bm_dss_symbolic *S = X->S;
    const uint32_t *I = S->sni + (size_t)s * SNI_FIELDS;
    const uint32_t s0 = I[SNI_C0], ns = I[SNI_NS], nf = I[SNI_NF];
    const uint32_t ms = nf - ns;
    const int lu = X->kind == BM_DSS_KIND_UNSYM;
    float *F = X->factor + (size_t)b * S->factor_floats + I[SNI_LX];
    float *U = F + (size_t)nf * ns;
    float *C = upd + I[SNI_UOFF];
    uint32_t *lp = X->lpiv != NULL ? X->lpiv + (size_t)b * S->n + s0 : NULL;
    const int share = nf >= DSS_SHARE_NF;
    uint32_t flag = 0u;
    {
        dss_asm A;
        A.X = X;
        A.I = I;
        A.F = F;
        A.U = U;
        A.C = C;
        A.upd = upd;
        A.val = X->values + (size_t)b * S->nnz_a;
        A.ns = ns;
        A.nf = nf;
        A.ms = ms;
        A.lu = lu;
        atomic_init(&A.flag, 0u);
        const uint32_t parts = share ? DSS_ASM_PARTS : 1u;
        // Equal shares of the entries the parts clear and assemble.
        double total = 0.0;
        for (uint32_t j = 0u; j < nf; j++) total += (double)nf + (lu ? (double)nf : (double)(nf - j));
        double acc = 0.0;
        uint32_t p = 1u;
        A.bounds[0] = 0u;
        for (uint32_t j = 0u; j < nf && p < parts; j++) {
            acc += (double)nf + (lu ? (double)nf : (double)(nf - j));
            if (acc >= total * p / parts) A.bounds[p++] = j + 1u;
        }
        while (p <= parts) A.bounds[p++] = nf;
        dss_share(X, ws, asm_part, &A, parts);
        flag |= atomic_load_explicit(&A.flag, memory_order_relaxed);
    }
    // Two-level blocking: pivots are chosen inside the symbolic panels as
    // before, but a panel updates only the columns of its block (and, for
    // LU, the block's own rows of the later columns); the rest of the front
    // takes one update per block, with k up to DSS_OUTER_BLOCK.
    const uint32_t *pan = S->pan + I[SNI_PAN];
    const uint32_t npan = I[SNI_NPAN];
    float *W = ws->w;
    int ok = 1;
    dss_ldlt_step lst[BM_DSS_PANEL];
    float lvt[BM_DSS_PANEL][2u * BM_DSS_PANEL];
    for (uint32_t q = 0u; q < npan;) {
        uint32_t qe = q + 1u;
        while (qe < npan && pan[qe + 1u] - pan[q] <= DSS_OUTER_BLOCK) qe++;
        const uint32_t P0 = pan[q], P1 = pan[qe];
        // A shared block finishes its own rows first and the rows below it
        // in parts afterwards; otherwise each panel takes all its rows.
        const int split = share && nf - P1 > DSS_SHARE_ROWS;
        const uint32_t rl = split ? P1 : nf;
        dss_ldlt_step *bst = split ? (dss_ldlt_step *)ws->steps : lst;
        float (*bvt)[2u * BM_DSS_PANEL] = split ? (float (*)[2u * BM_DSS_PANEL])(void *)ws->blk : lvt;
        float *but = split ? ws->blk : (float *)lvt;
        dss_rows R;
        uint32_t nst = 0u;
        R.st_off[0] = 0u;
        for (uint32_t r = q; r < qe; r++) {
            const uint32_t p0 = pan[r], p1 = pan[r + 1u];
            const uint32_t pw = p1 - p0;
            if (X->kind == BM_DSS_KIND_SPD) {
                chol_panel(F, nf, p0, p1, rl, &flag);
                ok &= dense_update(ws, rl - p1, P1 - p1, pw, F + (size_t)p0 * nf + p1, nf,
                                   F + (size_t)p0 * nf + p1, nf, 1,
                                   F + (size_t)p1 * nf + p1, nf, 1);
            } else if (X->kind == BM_DSS_KIND_SYM) {
                const uint32_t o = split ? nst : 0u;
                nst = o + ldlt_panel(F, nf, p0, p1, rl, lp, W, X->allow_singular, &flag,
                                     bst + o, bvt + o);
                R.st_off[r - q + 1u] = nst;
                ok &= dense_update(ws, rl - p1, P1 - p1, pw, F + (size_t)p0 * nf + p1, nf,
                                   W + (size_t)p0 * nf + p1, nf, 1,
                                   F + (size_t)p1 * nf + p1, nf, 1);
            } else {
                lu_panel(F, nf, P0, P1, p0, p1, rl, X->tau, lp, &flag,
                         but + (split ? (size_t)(p0 - P0) * BM_DSS_PANEL : 0u));
                trsm_unit_cols(F, nf, p0, pw, F + (size_t)p1 * nf + p0, nf, P1 - p1);
                ok &= dense_update(ws, rl - p1, P1 - p1, pw, F + (size_t)p0 * nf + p1, nf,
                                   F + (size_t)p1 * nf + p0, nf, 0,
                                   F + (size_t)p1 * nf + p1, nf, 0);
            }
        }
        if (split) {
            R.X = X;
            R.F = F;
            R.W = W;
            R.pan = pan;
            R.lp = lp;
            R.st = bst;
            R.vt = (const float (*)[2u * BM_DSS_PANEL])bvt;
            R.ut = but;
            R.nf = nf;
            R.q = q;
            R.qe = qe;
            R.P0 = P0;
            R.P1 = P1;
            atomic_init(&R.oom, 0u);
            const uint32_t parts = (nf - P1 + DSS_SHARE_ROWS - 1u) / DSS_SHARE_ROWS;
            dss_share(X, ws, rows_part, &R, parts);
            if (atomic_load(&R.oom) != 0u) ok = 0;
        }
        if (lu) {
            dss_u12 Q;
            Q.F = F;
            Q.U = U;
            Q.pan = pan;
            Q.lp = lp;
            Q.nf = nf;
            Q.ns = ns;
            Q.ms = ms;
            Q.q = q;
            Q.qe = qe;
            Q.P0 = P0;
            Q.P1 = P1;
            Q.nleft = (P0 + DSS_U12_LEFT - 1u) / DSS_U12_LEFT;
            Q.nright = (ns - P1 + DSS_U12_COLS - 1u) / DSS_U12_COLS;
            atomic_init(&Q.oom, 0u);
            const uint32_t parts = Q.nleft + Q.nright + (ms + DSS_U12_COLS - 1u) / DSS_U12_COLS;
            if (share) {
                dss_share(X, ws, u12_part, &Q, parts);
            } else {
                for (uint32_t part = 0u; part < parts; part++) u12_part(&Q, part, ws);
            }
            if (atomic_load(&Q.oom) != 0u) ok = 0;
        }
        const uint32_t bw = P1 - P0;
        if (X->kind == BM_DSS_KIND_SPD) {
            ok &= dense_update(ws, nf - P1, ns - P1, bw, F + (size_t)P0 * nf + P1, nf,
                               F + (size_t)P0 * nf + P1, nf, 1,
                               F + (size_t)P1 * nf + P1, nf, 1);
        } else if (X->kind == BM_DSS_KIND_SYM) {
            ok &= dense_update(ws, nf - P1, ns - P1, bw, F + (size_t)P0 * nf + P1, nf,
                               W + (size_t)P0 * nf + P1, nf, 1,
                               F + (size_t)P1 * nf + P1, nf, 1);
        } else {
            ok &= dense_update(ws, nf - P1, ns - P1, bw, F + (size_t)P0 * nf + P1, nf,
                               F + (size_t)P1 * nf + P0, nf, 0,
                               F + (size_t)P1 * nf + P1, nf, 0);
            ok &= dense_update(ws, ns - P1, ms, bw, F + (size_t)P0 * nf + P1, nf,
                               U + P0, ns, 0, U + P1, ns, 0);
        }
        q = qe;
    }
    if (ms > 0u) {
        if (X->kind == BM_DSS_KIND_SPD) {
            ok &= dense_update(ws, ms, ms, ns, F + ns, nf, F + ns, nf, 1, C, ms, 1);
        } else if (X->kind == BM_DSS_KIND_SYM) {
            ok &= dense_update(ws, ms, ms, ns, F + ns, nf, W + ns, nf, 1, C, ms, 1);
        } else {
            ok &= dense_update(ws, ms, ms, ns, F + ns, nf, U, ns, 0, C, ms, 0);
        }
    }
    if (!ok) atomic_store(&X->oom, 1u);
    if (flag != 0u) atomic_fetch_or(&X->mstat[b], flag);
}

static dss_ws *claim_ws(dss_fctx *X)
{
    const uint32_t i = atomic_fetch_add(&X->ws_next, 1u);
    return &X->ws[i % BM_DSS_MAX_THREADS];
}

static int ws_prepare(dss_ws *ws, const bm_dss_symbolic *S, uint32_t kind)
{
    const size_t mf = S->max_front;
    if (kind == BM_DSS_KIND_SYM && !ws_reserve(&ws->w, &ws->w_floats, mf * mf + 32u)) {
        return 0;
    }
    if (mf >= DSS_SHARE_NF && kind != BM_DSS_KIND_SPD) {
        if (ws->steps == NULL) {
            ws->steps = dss_alloc((size_t)DSS_OUTER_BLOCK * sizeof(dss_ldlt_step));
        }
        if (ws->blk == NULL) {
            ws->blk = (float *)dss_alloc((size_t)DSS_OUTER_BLOCK * 2u * BM_DSS_PANEL *
                                         sizeof(float));
        }
        if (ws->steps == NULL || ws->blk == NULL) return 0;
    }
    return 1;
}

static void dag_worker(void *ctx, uint32_t index, uint32_t chunks)
{
    (void)index;
    (void)chunks;
    dss_fctx *X = (dss_fctx *)ctx;
    dss_ws *ws = claim_ws(X);
    if (!ws_prepare(ws, X->S, X->kind)) {
        atomic_store(&X->oom, 1u);
    }
    const uint32_t nsn = X->S->n_sn;
    uint64_t seen = 0u;
    pthread_mutex_lock(&X->mu);
    for (;;) {
        while (X->top == 0u && X->done < X->ntasks &&
               (X->job == NULL || X->job_seq == seen)) {
            X->idle++;
            pthread_cond_wait(&X->cv, &X->mu);
            X->idle--;
        }
        if (X->done >= X->ntasks) break;
        if (X->top == 0u) {
            dss_job *J = X->job;
            seen = X->job_seq;
            atomic_fetch_add_explicit(&J->users, 1u, memory_order_relaxed);
            pthread_mutex_unlock(&X->mu);
            job_run(J, ws);
            atomic_fetch_sub_explicit(&J->users, 1u, memory_order_release);
            pthread_mutex_lock(&X->mu);
            continue;
        }
        const uint32_t task = X->stack[--X->top];
        atomic_fetch_add_explicit(&X->busy, 1u, memory_order_relaxed);
        pthread_mutex_unlock(&X->mu);
        const uint32_t b = task / nsn, s = task % nsn;
        if (atomic_load(&X->oom) == 0u) {
            front_factor(X, ws, b, s, X->upd + (size_t)b * X->S->upd_floats);
        }
        atomic_fetch_sub_explicit(&X->busy, 1u, memory_order_relaxed);
        pthread_mutex_lock(&X->mu);
        X->done++;
        const uint32_t p = X->S->sni[(size_t)s * SNI_FIELDS + SNI_PARENT];
        if (p != DSS_NONE && (X->mask == NULL || X->mask[p] != 0u) &&
            --X->pending[(size_t)b * nsn + p] == 0u) {
            X->stack[X->top++] = b * nsn + p;
            pthread_cond_signal(&X->cv);
        }
        if (X->done >= X->ntasks) pthread_cond_broadcast(&X->cv);
    }
    pthread_mutex_unlock(&X->mu);
}

static void batch_worker(void *ctx, uint32_t index, uint32_t chunks)
{
    (void)chunks;
    dss_fctx *X = (dss_fctx *)ctx;
    dss_ws *ws = claim_ws(X);
    if (!ws_prepare(ws, X->S, X->kind)) {
        atomic_store(&X->oom, 1u);
        return;
    }
    float *upd = X->upd + (size_t)index * X->S->upd_floats;
    for (;;) {
        const uint32_t b = atomic_fetch_add(&X->next_matrix, 1u);
        if (b >= X->batch || atomic_load(&X->oom) != 0u) break;
        for (uint32_t s = 0u; s < X->S->n_sn; s++) front_factor(X, ws, b, s, upd);
    }
}

static void ws_free_all(dss_fctx *X)
{
    for (uint32_t i = 0u; i < BM_DSS_MAX_THREADS; i++) {
        free(X->ws[i].pack);
        free(X->ws[i].w);
        free(X->ws[i].dv);
        free(X->ws[i].steps);
        free(X->ws[i].blk);
    }
}

// Determinants, inertia and the diagonal summary of every matrix of a
// finished batch, from the factor and its caller-visible pivots.
static void factor_stats(const bm_dss_symbolic *S, uint32_t kind, uint32_t batch,
                         const float *factor, const int32_t *piv,
                         float *det_out, uint32_t *inertia_out,
                         bm_dss_info *info)
{
    double sq = 0.0, peak = 0.0;
    uint64_t cnt = 0u;
    for (uint32_t b = 0u; b < batch; b++) {
        const float *Fb = factor + (size_t)b * S->factor_floats;
        const int32_t *pg = piv != NULL ? piv + (size_t)b * S->piv_ints : NULL;
        double logdet = 0.0;
        int sign = 1;
        uint32_t np = 0u, nn = 0u, nz = 0u;
        for (uint32_t s = 0u; s < S->n_sn; s++) {
            const uint32_t *I = S->sni + (size_t)s * SNI_FIELDS;
            const uint32_t s0 = I[SNI_C0], ns = I[SNI_NS], nf = I[SNI_NF];
            const float *F = Fb + I[SNI_LX];
            for (uint32_t j = 0u; j < ns; j++) {
                const double d = F[(size_t)j * nf + j];
                sq += d * d;
                if (fabs(d) > peak) peak = fabs(d);
                cnt++;
                if (kind == BM_DSS_KIND_SPD) {
                    logdet += 2.0 * log(d);
                    continue;
                }
                if (kind == BM_DSS_KIND_UNSYM) {
                    if (pg[s0 + j] != (int32_t)(s0 + j)) sign = -sign;
                    if (d < 0.0) sign = -sign;
                    logdet += log(fabs(d));
                    continue;
                }
                if (pg[s0 + j] < 0 && j + 1u < ns) {
                    const double a = d, bb = F[(size_t)j * nf + j + 1u];
                    const double c = F[(size_t)(j + 1u) * nf + j + 1u];
                    const double det2 = a * c - bb * bb;
                    sq += c * c;
                    if (fabs(c) > peak) peak = fabs(c);
                    cnt++;
                    if (det2 < 0.0) {
                        np++;
                        nn++;
                        sign = -sign;
                    } else if (det2 > 0.0) {
                        if (a + c > 0.0) {
                            np += 2u;
                        } else {
                            nn += 2u;
                        }
                    } else {
                        nz += 2u;
                    }
                    logdet += log(fabs(det2));
                    j++;
                    continue;
                }
                if (d > 0.0) {
                    np++;
                } else if (d < 0.0) {
                    nn++;
                    sign = -sign;
                } else {
                    nz++;
                }
                logdet += log(fabs(d));
            }
        }
        if (nz > 0u) {
            logdet = -INFINITY;
            sign = 0;
        }
        if (det_out != NULL) {
            det_out[2u * b] = (float)logdet;
            det_out[2u * b + 1u] = (float)sign;
        }
        if (inertia_out != NULL) {
            inertia_out[3u * b] = np;
            inertia_out[3u * b + 1u] = nn;
            inertia_out[3u * b + 2u] = nz;
        }
        if (b == 0u && info != NULL) {
            info->aux_value = logdet;
            info->n_pos = np;
            info->n_neg = nn;
            info->n_zero = nz;
        }
    }
    if (info != NULL) {
        info->output_rms = cnt > 0u ? sqrt(sq / (double)cnt) : 0.0;
        info->output_peak = peak;
    }
}

static bm_status check_factor_args(const bm_dss_symbolic *sym,
                                   const bm_dss_factor_desc *desc,
                                   const float *values, const float *factor,
                                   const bm_dss_params *params, uint32_t kind)
{
    if (sym == NULL || desc == NULL || values == NULL || factor == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_dss_factor_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_dss_params_check(params);
    if (st != BM_OK) return st;
    if (sym->kind != kind) return BM_ERR_ARG;
    if (kind != BM_DSS_KIND_SYM && (desc->flags & BM_DSS_FLAG_ALLOW_SINGULAR) != 0u) {
        return BM_ERR_ARG;
    }
    const double bytes = (double)desc->batch *
                         ((double)sym->factor_floats + (double)sym->nnz_a) * 4.0;
    if (bytes > (double)DSS_MAX_RAM_BYTES) return BM_ERR_RANGE;
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status
bm_dss_cpu_factor_range(const bm_dss_symbolic *S, uint32_t kind,
                        const bm_dss_factor_desc *desc, uint32_t b0,
                        uint32_t b1, const float *values, float *factor,
                        int32_t *piv, uint32_t threads, uint32_t *mstat);

// Factors matrices [b0, b1) of a batch whose arrays start at matrix 0;
// mstat (one word per matrix of the range) receives DSS_ST_* flags.
__attribute__((visibility("hidden"))) bm_status
bm_dss_cpu_factor_range(const bm_dss_symbolic *S, uint32_t kind,
                        const bm_dss_factor_desc *desc, uint32_t b0,
                        uint32_t b1, const float *values, float *factor,
                        int32_t *piv, uint32_t threads, uint32_t *mstat)
{
    const uint32_t nb = b1 - b0;
    if (nb == 0u) return BM_OK;
    dss_fctx *X = (dss_fctx *)calloc(1u, sizeof *X);
    if (X == NULL) return BM_ERR_MEMORY;
    X->S = S;
    X->kind = kind;
    X->batch = nb;
    X->shift = desc->shift;
    X->tau = desc->pivot_tau > 0.0f ? desc->pivot_tau : 1.0f;
    X->allow_singular = (desc->flags & BM_DSS_FLAG_ALLOW_SINGULAR) != 0u;
    X->values = values + (size_t)b0 * S->nnz_a;
    X->factor = factor + (size_t)b0 * S->factor_floats;
    X->threads = threads;
    bm_status st = BM_ERR_MEMORY;
    X->mstat = (_Atomic uint32_t *)calloc(nb, sizeof(_Atomic uint32_t));
    if (kind != BM_DSS_KIND_SPD) {
        X->lpiv = (uint32_t *)dss_alloc((size_t)nb * S->n * sizeof(uint32_t));
    }
    if (X->mstat == NULL || (kind != BM_DSS_KIND_SPD && X->lpiv == NULL)) goto out;
    const int batched = nb >= 2u * threads || threads == 1u;
    X->slots = batched ? (nb < threads ? nb : threads) : nb;
    const double ubytes = (double)X->slots * (double)S->upd_floats * 4.0;
    if (ubytes > (double)DSS_MAX_RAM_BYTES) {
        st = BM_ERR_RANGE;
        goto out;
    }
    X->upd = (float *)dss_alloc((size_t)X->slots * S->upd_floats * sizeof(float) + 128u);
    if (X->upd == NULL) goto out;
    for (uint32_t i = 0u; i < BM_DSS_MAX_THREADS; i++) {
        X->ws[i].sme_threads = batched ? 1u : 0u;
        X->ws[i].busy = batched ? NULL : &X->busy;
    }
    if (batched) {
        const uint32_t parts = X->slots;
        bm_pool_run(batch_worker, X, parts, parts);
    } else {
        const uint64_t ntasks = (uint64_t)nb * S->n_sn;
        X->ntasks = ntasks;
        X->stack = (uint32_t *)dss_alloc(ntasks * sizeof(uint32_t));
        X->pending = (uint32_t *)dss_alloc(ntasks * sizeof(uint32_t));
        if (X->stack == NULL || X->pending == NULL) goto out;
        pthread_mutex_init(&X->mu, NULL);
        pthread_cond_init(&X->cv, NULL);
        for (uint32_t b = nb; b-- > 0u;) {
            for (uint32_t s = S->n_sn; s-- > 0u;) {
                const uint32_t nc = S->sni[(size_t)s * SNI_FIELDS + SNI_NCHILD];
                X->pending[(size_t)b * S->n_sn + s] = nc;
                if (nc == 0u) X->stack[X->top++] = b * S->n_sn + s;
            }
        }
        // Big fronts near the root run alone: let them spread their
        // updates over the streaming units.
        bm_pool_run(dag_worker, X, threads, threads);
        pthread_mutex_destroy(&X->mu);
        pthread_cond_destroy(&X->cv);
    }
    st = atomic_load(&X->oom) != 0u ? BM_ERR_MEMORY : BM_OK;
    if (st == BM_OK) {
        for (uint32_t b = 0u; b < nb; b++) mstat[b] = atomic_load(&X->mstat[b]);
    }
    if (st == BM_OK && X->lpiv != NULL) {
        // Caller-visible pivots: the global row swapped in, or for a 2x2
        // pivot -(r + 1) in both of its columns, r the row swapped with the
        // second column.
        for (uint32_t b = 0u; b < nb; b++) {
            const uint32_t *lp = X->lpiv + (size_t)b * S->n;
            int32_t *pg = piv + (size_t)(b0 + b) * S->piv_ints;
            for (uint32_t s = 0u; s < S->n_sn; s++) {
                const uint32_t s0 = S->sni[(size_t)s * SNI_FIELDS + SNI_C0];
                const uint32_t ns = S->sni[(size_t)s * SNI_FIELDS + SNI_NS];
                for (uint32_t j = s0; j < s0 + ns; j++) {
                    if (kind == BM_DSS_KIND_SYM && (lp[j] & DSS_PIV_TWO) != 0u) {
                        const int32_t code = -(int32_t)(s0 + lp[j + 1u]) - 1;
                        pg[j] = code;
                        pg[j + 1u] = code;
                        j++;
                    } else {
                        pg[j] = (int32_t)(s0 + lp[j]);
                    }
                }
            }
            for (uint64_t j = S->n; j < S->piv_ints; j++) pg[j] = 0;
        }
    }
out:
    ws_free_all(X);
    free(X->lpiv);
    free((void *)X->mstat);
    free(X->upd);
    free(X->stack);
    free(X->pending);
    free(X);
    return st;
}

__attribute__((visibility("hidden"))) bm_status
bm_dss_cpu_factor_subtrees(const bm_dss_symbolic *S, uint32_t kind,
                           const bm_dss_factor_desc *desc, const uint8_t *mask,
                           const float *values, float *factor, float *upd,
                           uint32_t *lpiv, uint32_t threads, uint32_t *mstat);

// Factors the supernodes of matrix 0 that mask selects (whole subtrees),
// with the update blocks and front-local pivots in caller storage laid out
// as the GPU keeps them; mstat receives DSS_ST_* flags.
__attribute__((visibility("hidden"))) bm_status
bm_dss_cpu_factor_subtrees(const bm_dss_symbolic *S, uint32_t kind,
                           const bm_dss_factor_desc *desc, const uint8_t *mask,
                           const float *values, float *factor, float *upd,
                           uint32_t *lpiv, uint32_t threads, uint32_t *mstat)
{
    dss_fctx *X = (dss_fctx *)calloc(1u, sizeof *X);
    if (X == NULL) return BM_ERR_MEMORY;
    bm_status st = BM_ERR_MEMORY;
    _Atomic uint32_t flag0;
    atomic_init(&flag0, 0u);
    X->S = S;
    X->kind = kind;
    X->batch = 1u;
    X->shift = desc->shift;
    X->tau = desc->pivot_tau > 0.0f ? desc->pivot_tau : 1.0f;
    X->allow_singular = (desc->flags & BM_DSS_FLAG_ALLOW_SINGULAR) != 0u;
    X->values = values;
    X->factor = factor;
    X->lpiv = lpiv;
    X->upd = upd;
    X->mstat = &flag0;
    X->mask = mask;
    X->threads = threads;
    uint64_t ntasks = 0u;
    for (uint32_t s = 0u; s < S->n_sn; s++) ntasks += mask[s] != 0u;
    X->ntasks = ntasks;
    X->stack = (uint32_t *)dss_alloc((ntasks + 1u) * sizeof(uint32_t));
    X->pending = (uint32_t *)dss_calloc(S->n_sn, sizeof(uint32_t));
    if (X->stack == NULL || X->pending == NULL) goto out;
    for (uint32_t s = 0u; s < S->n_sn; s++) {
        const uint32_t p = S->sni[(size_t)s * SNI_FIELDS + SNI_PARENT];
        if (mask[s] != 0u && p != DSS_NONE && mask[p] != 0u) X->pending[p]++;
    }
    for (uint32_t s = S->n_sn; s-- > 0u;) {
        if (mask[s] != 0u && X->pending[s] == 0u) X->stack[X->top++] = s;
    }
    for (uint32_t i = 0u; i < BM_DSS_MAX_THREADS; i++) X->ws[i].sme_threads = 1u;
    pthread_mutex_init(&X->mu, NULL);
    pthread_cond_init(&X->cv, NULL);
    if (ntasks > 0u) bm_pool_run(dag_worker, X, threads, threads);
    pthread_mutex_destroy(&X->mu);
    pthread_cond_destroy(&X->cv);
    st = atomic_load(&X->oom) != 0u ? BM_ERR_MEMORY : BM_OK;
    *mstat = atomic_load(&flag0);
out:
    ws_free_all(X);
    free(X->stack);
    free(X->pending);
    free(X);
    return st;
}

static bm_status status_from_flags(const uint32_t *mstat, uint32_t nb)
{
    uint32_t all = 0u;
    for (uint32_t b = 0u; b < nb; b++) all |= mstat[b];
    if ((all & DSS_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((all & DSS_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

__attribute__((visibility("hidden"))) void
bm_dss_cpu_factor_stats(const bm_dss_symbolic *S, uint32_t kind, uint32_t batch,
                        const float *factor, const int32_t *piv,
                        float *det_out, uint32_t *inertia_out,
                        bm_dss_info *info);
__attribute__((visibility("hidden"))) void
bm_dss_cpu_factor_stats(const bm_dss_symbolic *S, uint32_t kind, uint32_t batch,
                        const float *factor, const int32_t *piv,
                        float *det_out, uint32_t *inertia_out,
                        bm_dss_info *info)
{
    factor_stats(S, kind, batch, factor, piv, det_out, inertia_out, info);
}

static bm_status cpu_factor(const bm_dss_symbolic *sym,
                            const bm_dss_factor_desc *desc, const float *values,
                            float *factor, int32_t *piv, float *det_out,
                            uint32_t *inertia_out, const bm_dss_params *params,
                            bm_dss_info *info, uint32_t kind)
{
    bm_status st = check_factor_args(sym, desc, values, factor, params, kind);
    if (st != BM_OK) return st;
    if (kind != BM_DSS_KIND_SPD && piv == NULL) return BM_ERR_ARG;
    const uint32_t threads = resolve_threads(params);
    uint32_t *mstat = (uint32_t *)calloc(desc->batch, sizeof(uint32_t));
    if (mstat == NULL) return BM_ERR_MEMORY;
    st = bm_dss_cpu_factor_range(sym, kind, desc, 0u, desc->batch, values, factor,
                                 piv, threads, mstat);
    if (st == BM_OK) {
        if (info != NULL) memset(info, 0, sizeof *info);
        factor_stats(sym, kind, desc->batch, factor, piv, det_out, inertia_out, info);
        if (info != NULL) info->cpu_items = desc->batch;
        st = status_from_flags(mstat, desc->batch);
    }
    free(mstat);
    return st;
}

bm_status bm_cpu_dss_chol_factor_f32(const bm_dss_symbolic *sym,
                                     const bm_dss_factor_desc *desc,
                                     const float *values, float *factor,
                                     float *det_out,
                                     const bm_dss_params *params,
                                     bm_dss_info *info)
{
    return cpu_factor(sym, desc, values, factor, NULL, det_out, NULL, params, info,
                      BM_DSS_KIND_SPD);
}

bm_status bm_cpu_dss_ldlt_factor_f32(const bm_dss_symbolic *sym,
                                     const bm_dss_factor_desc *desc,
                                     const float *values, float *factor,
                                     int32_t *piv, float *det_out,
                                     uint32_t *inertia_out,
                                     const bm_dss_params *params,
                                     bm_dss_info *info)
{
    return cpu_factor(sym, desc, values, factor, piv, det_out, inertia_out, params,
                      info, BM_DSS_KIND_SYM);
}

bm_status bm_cpu_dss_lu_factor_f32(const bm_dss_symbolic *sym,
                                   const bm_dss_factor_desc *desc,
                                   const float *values, float *factor,
                                   int32_t *piv, float *det_out,
                                   const bm_dss_params *params,
                                   bm_dss_info *info)
{
    return cpu_factor(sym, desc, values, factor, piv, det_out, NULL, params, info,
                      BM_DSS_KIND_UNSYM);
}

// ---------------------------------------------------------------------------
// Solves
// ---------------------------------------------------------------------------

enum { DSS_OP_SOLVE = 0, DSS_OP_L = 1, DSS_OP_LT = 2, DSS_OP_U = 3 };

// The interchanges of a supernode's columns, in the order they happened.
static uint32_t sn_swaps(const int32_t *pg, uint32_t s0, uint32_t ns,
                         uint32_t *a, uint32_t *b, uint8_t *two)
{
    uint32_t cnt = 0u;
    if (two != NULL) memset(two, 0, ns);
    for (uint32_t j = 0u; j < ns; j++) {
        const int32_t p = pg[s0 + j];
        if (p < 0) {
            if (two != NULL) two[j] = 1u;
            const uint32_t r = (uint32_t)(-p - 1) - s0;
            if (r != j + 1u) {
                a[cnt] = j + 1u;
                b[cnt++] = r;
            }
            j++;
        } else if ((uint32_t)p - s0 != j) {
            a[cnt] = j;
            b[cnt++] = (uint32_t)p - s0;
        }
    }
    return cnt;
}

static void apply_swaps(float *v, const uint32_t *a, const uint32_t *b,
                        uint32_t cnt, int inverse)
{
    for (uint32_t q = 0u; q < cnt; q++) {
        const uint32_t t = inverse ? cnt - 1u - q : q;
        const float x = v[a[t]];
        v[a[t]] = v[b[t]];
        v[b[t]] = x;
    }
}

typedef struct dss_solve_ws {
    uint32_t *swa;
    uint32_t *swb;
    uint8_t *two;   // first column of each 2x2 pivot of the current front
    uint8_t *zf;    // rows of the current panel with a zero right-hand side
    float *xb;
    dss_ws dw;
} dss_solve_ws;

// Forward step of supernode s for K columns of y (ld n) and of the update
// vectors t (ld uvf): t holds what each front adds to its ancestors' rows.
static int fwd_sn(const bm_dss_symbolic *S, uint32_t kind, uint32_t op,
                  int udiag, const float *Fb, const int32_t *pg, uint32_t s,
                  float *y, float *t, uint32_t K, dss_solve_ws *w)
{
    const uint32_t n = S->n;
    const size_t uvf = S->uvec_floats;
    const uint32_t *I = S->sni + (size_t)s * SNI_FIELDS;
    const uint32_t s0 = I[SNI_C0], ns = I[SNI_NS], nf = I[SNI_NF], ms = nf - ns;
    const float *F = Fb + I[SNI_LX];
    const uint32_t nsw = kind != BM_DSS_KIND_SPD ? sn_swaps(pg, s0, ns, w->swa, w->swb, w->two) : 0u;
    if (kind == BM_DSS_KIND_SPD) memset(w->two, 0, ns);
    for (uint32_t k = 0u; k < K; k++) {
        float *ys = y + (size_t)k * n + s0;
        float *ts = t + (size_t)k * uvf + I[SNI_UVEC];
        if (op == DSS_OP_L && nsw > 0u) apply_swaps(ys, w->swa, w->swb, nsw, 1);
        memset(ts, 0, (size_t)ms * sizeof(float));
        for (uint32_t c = I[SNI_CHILD]; c < I[SNI_CHILD] + I[SNI_NCHILD]; c++) {
            const uint32_t *J = S->sni + (size_t)S->child[c] * SNI_FIELDS;
            const uint32_t mc = J[SNI_NF] - J[SNI_NS];
            const uint32_t *map = S->relmap + J[SNI_RELMAP];
            const float *tc = t + (size_t)k * uvf + J[SNI_UVEC];
            for (uint32_t a = 0u; a < mc; a++) {
                const uint32_t ra = map[a];
                if (ra < ns) {
                    ys[ra] += tc[a];
                } else {
                    ts[ra - ns] += tc[a];
                }
            }
        }
        if (nsw > 0u) apply_swaps(ys, w->swa, w->swb, nsw, 0);
    }
    const uint32_t *pan = S->pan + I[SNI_PAN];
    for (uint32_t q = 0u; q < I[SNI_NPAN]; q++) {
        const uint32_t p0 = pan[q], p1 = pan[q + 1u];
        for (uint32_t k = 0u; k < K; k++) {
            float *ys = y + (size_t)k * n + s0;
            for (uint32_t j = p0; j < p1; j++) {
                const float *cj = F + (size_t)j * nf;
                if (!udiag) ys[j] = ys[j] / cj[j];
                const float xj = ys[j];
                if (xj == 0.0f) continue;
                uint32_t i = j + 1u;
                if (i < p1 && w->two[j]) i++;
                for (; i < p1; i++) ys[i] = fmaf(-cj[i], xj, ys[i]);
            }
        }
        if (!dense_update(&w->dw, ns - p1, K, p1 - p0, F + (size_t)p0 * nf + p1, nf,
                          y + s0 + p0, n, 0, y + s0 + p1, n, 0)) {
            return 0;
        }
    }
    if (ms > 0u) {
        // t -= L21 z, so a parent adds t.
        if (!dense_update(&w->dw, ms, K, ns, F + ns, nf, y + s0, n, 0,
                          t + I[SNI_UVEC], (uint32_t)uvf, 0)) {
            return 0;
        }
    }
    if (kind == BM_DSS_KIND_SYM && op == DSS_OP_SOLVE) {
        for (uint32_t k = 0u; k < K; k++) {
            float *ys = y + (size_t)k * n + s0;
            for (uint32_t j = 0u; j < ns; j++) {
                const float *cj = F + (size_t)j * nf;
                if (pg[s0 + j] < 0 && j + 1u < ns) {
                    const float a = cj[j], b = cj[j + 1u], c = cj[nf + j + 1u];
                    const float d11 = c / b, d22 = a / b;
                    const float den = (d11 * d22 - 1.0f) * b;
                    const float u = ys[j], v = ys[j + 1u];
                    if (den != 0.0f && isfinite(den)) {
                        ys[j] = (d11 * u - v) / den;
                        ys[j + 1u] = (d22 * v - u) / den;
                    } else {
                        ys[j] = 0.0f;
                        ys[j + 1u] = 0.0f;
                    }
                    j++;
                } else {
                    ys[j] = cj[j] != 0.0f ? ys[j] / cj[j] : 0.0f;
                }
            }
        }
    }
    return 1;
}

// sum over a of col[a] * x[a], a below m.
static float dotf(const float *col, const float *x, uint32_t m)
{
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
    uint32_t a = 0u;
    for (; a + 16u <= m; a += 16u) {
        a0 = vfmaq_f32(a0, vld1q_f32(col + a), vld1q_f32(x + a));
        a1 = vfmaq_f32(a1, vld1q_f32(col + a + 4), vld1q_f32(x + a + 4));
        a2 = vfmaq_f32(a2, vld1q_f32(col + a + 8), vld1q_f32(x + a + 8));
        a3 = vfmaq_f32(a3, vld1q_f32(col + a + 12), vld1q_f32(x + a + 12));
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; a < m; a++) s = fmaf(col[a], x[a], s);
    return s;
}

// dotf of col against four vectors x + c * ldx at once, each summed exactly
// as dotf sums it, so that col streams in once for the four.
static void dotf4(const float *col, const float *x, size_t ldx, uint32_t m, float d[4])
{
    float32x4_t a[4][4];
    for (uint32_t c = 0u; c < 4u; c++) {
        for (uint32_t v = 0u; v < 4u; v++) a[c][v] = vdupq_n_f32(0.0f);
    }
    uint32_t i = 0u;
    for (; i + 16u <= m; i += 16u) {
        const float32x4_t f0 = vld1q_f32(col + i), f1 = vld1q_f32(col + i + 4);
        const float32x4_t f2 = vld1q_f32(col + i + 8), f3 = vld1q_f32(col + i + 12);
        for (uint32_t c = 0u; c < 4u; c++) {
            const float *xc = x + c * ldx + i;
            a[c][0] = vfmaq_f32(a[c][0], f0, vld1q_f32(xc));
            a[c][1] = vfmaq_f32(a[c][1], f1, vld1q_f32(xc + 4));
            a[c][2] = vfmaq_f32(a[c][2], f2, vld1q_f32(xc + 8));
            a[c][3] = vfmaq_f32(a[c][3], f3, vld1q_f32(xc + 12));
        }
    }
    for (uint32_t c = 0u; c < 4u; c++) {
        const float *xc = x + c * ldx;
        float s = vaddvq_f32(vaddq_f32(vaddq_f32(a[c][0], a[c][1]), vaddq_f32(a[c][2], a[c][3])));
        for (uint32_t t = i; t < m; t++) s = fmaf(col[t], xc[t], s);
        d[c] = s;
    }
}

// ys[i] -= col . x for every column of y (ld n) and of x (ld ldx).
static void sub_dots(const float *col, const float *x, size_t ldx, uint32_t m, float *ys,
                     uint32_t n, uint32_t K)
{
    uint32_t k = 0u;
    for (; k + 4u <= K; k += 4u) {
        float d[4];
        dotf4(col, x + (size_t)k * ldx, ldx, m, d);
        for (uint32_t c = 0u; c < 4u; c++) ys[(size_t)(k + c) * n] -= d[c];
    }
    for (; k < K; k++) ys[(size_t)k * n] -= dotf(col, x + (size_t)k * ldx, m);
}

static int bwd_sn(const bm_dss_symbolic *S, uint32_t kind, int udiag,
                  const float *Fb, const int32_t *pg, uint32_t s, float *y,
                  uint32_t K, dss_solve_ws *w)
{
    const uint32_t n = S->n;
    const uint32_t *I = S->sni + (size_t)s * SNI_FIELDS;
    const uint32_t s0 = I[SNI_C0], ns = I[SNI_NS], nf = I[SNI_NF], ms = nf - ns;
    const float *F = Fb + I[SNI_LX];
    const uint32_t *rows = S->rows + I[SNI_ROWS] + ns;
    for (uint32_t k = 0u; k < K; k++) {
        const float *yk = y + (size_t)k * n;
        float *xb = w->xb + (size_t)k * ms;
        for (uint32_t a = 0u; a < ms; a++) xb[a] = yk[rows[a]];
    }
    const uint32_t *pan = S->pan + I[SNI_PAN];
    const uint32_t np = I[SNI_NPAN];
    if (kind == BM_DSS_KIND_UNSYM) {
        const float *U = F + (size_t)nf * ns;
        if (!dense_update(&w->dw, ns, K, ms, U, ns, w->xb, ms, 0, y + s0, n, 0)) {
            return 0;
        }
        for (uint32_t q = np; q-- > 0u;) {
            const uint32_t p0 = pan[q], p1 = pan[q + 1u];
            for (uint32_t k = 0u; k < K; k++) {
                float *ys = y + (size_t)k * n + s0;
                for (uint32_t j = p1; j-- > p0;) {
                    const float *cj = F + (size_t)j * nf;
                    if (!udiag) ys[j] = ys[j] / cj[j];
                    const float xj = ys[j];
                    if (xj == 0.0f) continue;
                    for (uint32_t i = p0; i < j; i++) ys[i] = fmaf(-cj[i], xj, ys[i]);
                }
            }
            if (!dense_update(&w->dw, p0, K, p1 - p0, F + (size_t)p0 * nf, nf,
                              y + s0 + p0, n, 0, y + s0, n, 0)) {
                return 0;
            }
        }
        return 1;
    }
    const uint32_t nsw = kind == BM_DSS_KIND_SYM ? sn_swaps(pg, s0, ns, w->swa, w->swb, w->two) : 0u;
    if (kind != BM_DSS_KIND_SYM) memset(w->two, 0, ns);
    // Each column of L streams in once for four right-hand sides; every
    // column of y still takes the same operations in the same order.
    for (uint32_t i = 0u; i < ns; i++) {
        sub_dots(F + (size_t)i * nf + ns, w->xb, ms, ms, y + s0 + i, n, K);
    }
    for (uint32_t q = np; q-- > 0u;) {
        const uint32_t p0 = pan[q], p1 = pan[q + 1u];
        for (uint32_t i = p0; i < p1; i++) {
            sub_dots(F + (size_t)i * nf + p1, y + s0 + p1, n, ns - p1, y + s0 + i, n, K);
        }
        for (uint32_t k = 0u; k < K; k++) {
            float *ys = y + (size_t)k * n + s0;
            for (uint32_t j = p1; j-- > p0;) {
                const float *cj = F + (size_t)j * nf;
                float v = ys[j];
                uint32_t i = j + 1u;
                if (i < p1 && w->two[j]) i++;
                for (; i < p1; i++) v = fmaf(-cj[i], ys[i], v);
                ys[j] = udiag ? v : v / cj[j];
            }
        }
    }
    for (uint32_t k = 0u; nsw > 0u && k < K; k++) {
        apply_swaps(y + (size_t)k * n + s0, w->swa, w->swb, nsw, 1);
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Interleaved solve: row i of y holds its K right-hand sides side by side
// (y[i * K + k]), so every step runs across the K values in vector registers
// and the off-diagonal updates are K-row matrix products. Each element takes
// the same fused operations in the same order whatever K is, so the split of
// the right-hand sides between threads does not change the result.
// ---------------------------------------------------------------------------

static inline __attribute__((always_inline)) float32x4_t
fms_lane(float32x4_t acc, float32x4_t a, float32x4_t b, uint32_t l)
{
    switch (l) {
    case 0u: return vfmsq_laneq_f32(acc, a, b, 0);
    case 1u: return vfmsq_laneq_f32(acc, a, b, 1);
    case 2u: return vfmsq_laneq_f32(acc, a, b, 2);
    default: return vfmsq_laneq_f32(acc, a, b, 3);
    }
}

// C[4R x 4NC] -= A[4R x k] * op(B)[k x 4NC], B read in place; R * NC <= 4.
static inline __attribute__((always_inline)) void
il_block(uint32_t R, uint32_t NC, uint32_t k, const float *A, uint32_t lda, const float *B,
         uint32_t ldb, int nt, float *C, uint32_t ldc)
{
    float32x4_t c[16][4];
    const uint32_t W = 4u * NC;
    for (uint32_t cc = 0u; cc < W; cc++) {
        for (uint32_t v = 0u; v < R; v++) c[cc][v] = vld1q_f32(C + (size_t)cc * ldc + 4u * v);
    }
    if (nt) {
        for (uint32_t p = 0u; p < k; p++) {
            float32x4_t b[4], a[4];
            for (uint32_t g = 0u; g < NC; g++) b[g] = vld1q_f32(B + (size_t)p * ldb + 4u * g);
            for (uint32_t v = 0u; v < R; v++) a[v] = vld1q_f32(A + (size_t)p * lda + 4u * v);
            for (uint32_t g = 0u; g < NC; g++) {
                for (uint32_t l = 0u; l < 4u; l++) {
                    for (uint32_t v = 0u; v < R; v++) {
                        c[4u * g + l][v] = fms_lane(c[4u * g + l][v], a[v], b[g], l);
                    }
                }
            }
        }
    } else {
        uint32_t p = 0u;
        for (; p + 4u <= k; p += 4u) {
            float32x4_t b[16];
            for (uint32_t cc = 0u; cc < W; cc++) b[cc] = vld1q_f32(B + (size_t)cc * ldb + p);
            for (uint32_t l = 0u; l < 4u; l++) {
                float32x4_t a[4];
                for (uint32_t v = 0u; v < R; v++) a[v] = vld1q_f32(A + (size_t)(p + l) * lda + 4u * v);
                for (uint32_t cc = 0u; cc < W; cc++) {
                    for (uint32_t v = 0u; v < R; v++) c[cc][v] = fms_lane(c[cc][v], a[v], b[cc], l);
                }
            }
        }
        for (; p < k; p++) {
            for (uint32_t v = 0u; v < R; v++) {
                const float32x4_t a = vld1q_f32(A + (size_t)p * lda + 4u * v);
                for (uint32_t cc = 0u; cc < W; cc++) {
                    c[cc][v] = vfmsq_n_f32(c[cc][v], a, B[(size_t)cc * ldb + p]);
                }
            }
        }
    }
    for (uint32_t cc = 0u; cc < W; cc++) {
        for (uint32_t v = 0u; v < R; v++) vst1q_f32(C + (size_t)cc * ldc + 4u * v, c[cc][v]);
    }
}

// Columns [c0, n) of C in blocks of 4 * NC, then of 4; returns the first
// column left.
static inline __attribute__((always_inline)) uint32_t
il_cols(uint32_t R, uint32_t NC, uint32_t c0, uint32_t n, uint32_t k, const float *A,
        uint32_t lda, const float *B, uint32_t ldb, int nt, float *C, uint32_t ldc)
{
    for (; c0 + 4u * NC <= n; c0 += 4u * NC) {
        il_block(R, NC, k, A, lda, nt ? B + c0 : B + (size_t)c0 * ldb, ldb, nt, C + (size_t)c0 * ldc, ldc);
    }
    if (NC > 1u) {
        for (; c0 + 4u <= n; c0 += 4u) {
            il_block(R, 1u, k, A, lda, nt ? B + c0 : B + (size_t)c0 * ldb, ldb, nt, C + (size_t)c0 * ldc, ldc);
        }
    }
    return c0;
}

// One step of il_update.
static void il_update_k(uint32_t m, uint32_t n, uint32_t k, const float *A, uint32_t lda,
                        const float *B, uint32_t ldb, int nt, float *C, uint32_t ldc)
{
    uint32_t c0 = 0u;
    if (m == 4u) {
        c0 = nt ? il_cols(1u, 4u, 0u, n, k, A, lda, B, ldb, 1, C, ldc)
                : il_cols(1u, 2u, 0u, n, k, A, lda, B, ldb, 0, C, ldc);
    } else if (m == 8u) {
        c0 = nt ? il_cols(2u, 2u, 0u, n, k, A, lda, B, ldb, 1, C, ldc)
                : il_cols(2u, 2u, 0u, n, k, A, lda, B, ldb, 0, C, ldc);
    } else if (m == 12u) {
        c0 = nt ? il_cols(3u, 1u, 0u, n, k, A, lda, B, ldb, 1, C, ldc)
                : il_cols(3u, 1u, 0u, n, k, A, lda, B, ldb, 0, C, ldc);
    } else {
        for (; c0 + 4u <= n; c0 += 4u) {
            const float *Bc = nt ? B + c0 : B + (size_t)c0 * ldb;
            float *Cc = C + (size_t)c0 * ldc;
            uint32_t i = 0u;
            for (; i + 16u <= m; i += 16u) {
                if (nt) {
                    il_block(4u, 1u, k, A + i, lda, Bc, ldb, 1, Cc + i, ldc);
                } else {
                    il_block(4u, 1u, k, A + i, lda, Bc, ldb, 0, Cc + i, ldc);
                }
            }
            for (; i + 4u <= m; i += 4u) {
                if (nt) {
                    il_block(1u, 1u, k, A + i, lda, Bc, ldb, 1, Cc + i, ldc);
                } else {
                    il_block(1u, 1u, k, A + i, lda, Bc, ldb, 0, Cc + i, ldc);
                }
            }
            for (; i < m; i++) {
                for (uint32_t c = 0u; c < 4u; c++) {
                    float acc = Cc[(size_t)c * ldc + i];
                    for (uint32_t p = 0u; p < k; p++) {
                        const float b = nt ? Bc[c + (size_t)p * ldb] : Bc[p + (size_t)c * ldb];
                        acc = fmaf(-A[(size_t)p * lda + i], b, acc);
                    }
                    Cc[(size_t)c * ldc + i] = acc;
                }
            }
        }
    }
    for (; c0 < n; c0++) {
        float *cc = C + (size_t)c0 * ldc;
        uint32_t i = 0u;
        for (; i + 4u <= m; i += 4u) {
            float32x4_t acc = vld1q_f32(cc + i);
            for (uint32_t p = 0u; p < k; p++) {
                const float b = nt ? B[c0 + (size_t)p * ldb] : B[p + (size_t)c0 * ldb];
                acc = vfmsq_n_f32(acc, vld1q_f32(A + (size_t)p * lda + i), b);
            }
            vst1q_f32(cc + i, acc);
        }
        for (; i < m; i++) {
            float acc = cc[i];
            for (uint32_t p = 0u; p < k; p++) {
                const float b = nt ? B[c0 + (size_t)p * ldb] : B[p + (size_t)c0 * ldb];
                acc = fmaf(-A[(size_t)p * lda + i], b, acc);
            }
            cc[i] = acc;
        }
    }
}

// C[m x n] -= A[m x k] * op(B) with op(B)(p, c) = B[c + p * ldb] when nt and
// B[p + c * ldb] otherwise: dense_update for the short m of the K right-hand
// sides, every element one fused chain in ascending p.
static void il_update(uint32_t m, uint32_t n, uint32_t k, const float *A, uint32_t lda,
                      const float *B, uint32_t ldb, int nt, float *C, uint32_t ldc)
{
    if (m == 0u || n == 0u || k == 0u) return;
    il_update_k(m, n, k, A, lda, B, ldb, nt, C, ldc);
}

static void il_swap_rows(float *Y, uint32_t K, const uint32_t *a, const uint32_t *b,
                         uint32_t cnt, int inverse)
{
    for (uint32_t q = 0u; q < cnt; q++) {
        const uint32_t t = inverse ? cnt - 1u - q : q;
        float *ya = Y + (size_t)a[t] * K, *yb = Y + (size_t)b[t] * K;
        for (uint32_t k = 0u; k < K; k++) {
            const float x = ya[k];
            ya[k] = yb[k];
            yb[k] = x;
        }
    }
}

static int il_has_zero(const float *v, uint32_t K)
{
    for (uint32_t k = 0u; k < K; k++) {
        if (v[k] == 0.0f) return 1;
    }
    return 0;
}

// acc (row yi) -= c * yj, leaving the elements where yj is zero untouched as
// the column sweep skips them.
static inline void il_axpy(float *acc, const float *yj, float c, uint32_t K, int zero)
{
    uint32_t k = 0u;
    if (!zero) {
        for (; k + 4u <= K; k += 4u) {
            vst1q_f32(acc + k, vfmsq_n_f32(vld1q_f32(acc + k), vld1q_f32(yj + k), c));
        }
        for (; k < K; k++) acc[k] = fmaf(-c, yj[k], acc[k]);
        return;
    }
    for (; k + 4u <= K; k += 4u) {
        const float32x4_t x = vld1q_f32(yj + k), o = vld1q_f32(acc + k);
        vst1q_f32(acc + k, vbslq_f32(vceqzq_f32(x), o, vfmsq_n_f32(o, x, c)));
    }
    for (; k < K; k++) {
        if (yj[k] != 0.0f) acc[k] = fmaf(-c, yj[k], acc[k]);
    }
}

static inline void il_div(float *y, float d, uint32_t K)
{
    const float32x4_t dv = vdupq_n_f32(d);
    uint32_t k = 0u;
    for (; k + 4u <= K; k += 4u) vst1q_f32(y + k, vdivq_f32(vld1q_f32(y + k), dv));
    for (; k < K; k++) y[k] = y[k] / d;
}

// The diagonal blocks run four rows at a time with the rows in registers
// when K is 4, 8, 12 or 16 (V vectors a row); other K go a row at a time in
// the same order, so the result does not depend on K.

#define IL_LOAD(G, Y, K, V)                                                  \
    for (uint32_t r_ = 0u; r_ < 4u; r_++) {                                  \
        for (uint32_t v_ = 0u; v_ < (V); v_++) (G)[r_][v_] = vld1q_f32((Y) + (size_t)r_ * (K) + 4u * v_); \
    }
#define IL_STORE(G, Y, K, V)                                                 \
    for (uint32_t r_ = 0u; r_ < 4u; r_++) {                                  \
        for (uint32_t v_ = 0u; v_ < (V); v_++) vst1q_f32((Y) + (size_t)r_ * (K) + 4u * v_, (G)[r_][v_]); \
    }

static inline __attribute__((always_inline)) void
il_fms(uint32_t V, float32x4_t *acc, const float32x4_t *x, float c, int zero)
{
    for (uint32_t v = 0u; v < V; v++) {
        const float32x4_t u = vfmsq_n_f32(acc[v], x[v], c);
        acc[v] = zero ? vbslq_f32(vceqzq_f32(x[v]), acc[v], u) : u;
    }
}

static inline __attribute__((always_inline)) void
il_finish(uint32_t V, float32x4_t *acc, int udiag, float d, uint8_t *zf)
{
    if (!udiag) {
        const float32x4_t dv = vdupq_n_f32(d);
        for (uint32_t v = 0u; v < V; v++) acc[v] = vdivq_f32(acc[v], dv);
    }
    if (zf != NULL) {
        uint32x4_t z = vceqzq_f32(acc[0]);
        for (uint32_t v = 1u; v < V; v++) z = vorrq_u32(z, vceqzq_f32(acc[v]));
        *zf = vmaxvq_u32(z) != 0u;
    }
}

// Rows p0..p1 of Y against the panel's lower triangle: row i takes the
// columns j < i in ascending order, then its pivot.
static inline __attribute__((always_inline)) void
il_fwd_diag_v(uint32_t V, const float *F, uint32_t nf, uint32_t p0, uint32_t p1,
              const uint8_t *two, int udiag, float *Y, uint32_t K, uint8_t *zf)
{
    uint32_t i0 = p0;
    for (; V > 0u && i0 + 4u <= p1; i0 += 4u) {
        float32x4_t a[4][4];
        IL_LOAD(a, Y + (size_t)i0 * K, K, V);
        for (uint32_t j = p0; j < i0; j++) {
            const float32x4_t c = vld1q_f32(F + (size_t)j * nf + i0);
            float32x4_t x[4];
            for (uint32_t v = 0u; v < V; v++) x[v] = vld1q_f32(Y + (size_t)j * K + 4u * v);
            const int z = zf[j - p0];
            if (!(j + 1u == i0 && two[j])) il_fms(V, a[0], x, vgetq_lane_f32(c, 0), z);
            il_fms(V, a[1], x, vgetq_lane_f32(c, 1), z);
            il_fms(V, a[2], x, vgetq_lane_f32(c, 2), z);
            il_fms(V, a[3], x, vgetq_lane_f32(c, 3), z);
        }
        for (uint32_t r = 0u; r < 4u; r++) {
            const uint32_t i = i0 + r;
            for (uint32_t q = 0u; q < r; q++) {
                const uint32_t j = i0 + q;
                if (j + 1u == i && two[j]) continue;
                il_fms(V, a[r], a[q], F[(size_t)j * nf + i], zf[j - p0]);
            }
            il_finish(V, a[r], udiag, F[(size_t)i * nf + i], zf + (i - p0));
        }
        IL_STORE(a, Y + (size_t)i0 * K, K, V);
    }
    for (uint32_t i = i0; i < p1; i++) {
        float *yi = Y + (size_t)i * K;
        for (uint32_t j = p0; j < i; j++) {
            if (j + 1u == i && two[j]) continue;
            il_axpy(yi, Y + (size_t)j * K, F[(size_t)j * nf + i], K, zf[j - p0]);
        }
        if (!udiag) il_div(yi, F[(size_t)i * nf + i], K);
        zf[i - p0] = (uint8_t)il_has_zero(yi, K);
    }
}

// Rows p1-1..p0 of Y against the panel's upper triangle of U (column j in
// F + j * nf): row i takes the columns j > i in descending order, then its
// pivot. The four-row groups run down from p1.
static inline __attribute__((always_inline)) void
il_bwd_upper_v(uint32_t V, const float *F, uint32_t nf, uint32_t p0, uint32_t p1,
               int udiag, float *Y, uint32_t K, uint8_t *zf)
{
    uint32_t e = p1;
    for (; V > 0u && e >= p0 + 4u; e -= 4u) {
        const uint32_t b = e - 4u;
        float32x4_t a[4][4];
        IL_LOAD(a, Y + (size_t)b * K, K, V);
        for (uint32_t j = p1; j-- > e;) {
            const float32x4_t c = vld1q_f32(F + (size_t)j * nf + b);
            float32x4_t x[4];
            for (uint32_t v = 0u; v < V; v++) x[v] = vld1q_f32(Y + (size_t)j * K + 4u * v);
            const int z = zf[j - p0];
            il_fms(V, a[0], x, vgetq_lane_f32(c, 0), z);
            il_fms(V, a[1], x, vgetq_lane_f32(c, 1), z);
            il_fms(V, a[2], x, vgetq_lane_f32(c, 2), z);
            il_fms(V, a[3], x, vgetq_lane_f32(c, 3), z);
        }
        for (uint32_t r = 4u; r-- > 0u;) {
            const uint32_t i = b + r;
            for (uint32_t q = 4u; q-- > r + 1u;) {
                const uint32_t j = b + q;
                il_fms(V, a[r], a[q], F[(size_t)j * nf + i], zf[j - p0]);
            }
            il_finish(V, a[r], udiag, F[(size_t)i * nf + i], zf + (i - p0));
        }
        IL_STORE(a, Y + (size_t)b * K, K, V);
    }
    for (uint32_t i = e; i-- > p0;) {
        float *yi = Y + (size_t)i * K;
        for (uint32_t j = p1; j-- > i + 1u;) {
            il_axpy(yi, Y + (size_t)j * K, F[(size_t)j * nf + i], K, zf[j - p0]);
        }
        if (!udiag) il_div(yi, F[(size_t)i * nf + i], K);
        zf[i - p0] = (uint8_t)il_has_zero(yi, K);
    }
}

// Rows p1-1..p0 of Y against L^T of the panel: row j takes the rows i > j
// in descending order (skipping the second row of a 2x2 pivot), then its
// pivot. The four-row groups run down from p1.
static inline __attribute__((always_inline)) void
il_bwd_lower_v(uint32_t V, const float *F, uint32_t nf, uint32_t p0, uint32_t p1,
               const uint8_t *two, int udiag, float *Y, uint32_t K)
{
    uint32_t e = p1;
    for (; V > 0u && e >= p0 + 4u; e -= 4u) {
        const uint32_t b = e - 4u;
        float32x4_t a[4][4];
        IL_LOAD(a, Y + (size_t)b * K, K, V);
        const float *c0 = F + (size_t)b * nf, *c1 = c0 + nf, *c2 = c1 + nf, *c3 = c2 + nf;
        for (uint32_t i = p1; i-- > e;) {
            float32x4_t x[4];
            for (uint32_t v = 0u; v < V; v++) x[v] = vld1q_f32(Y + (size_t)i * K + 4u * v);
            il_fms(V, a[0], x, c0[i], 0);
            il_fms(V, a[1], x, c1[i], 0);
            il_fms(V, a[2], x, c2[i], 0);
            if (!(i == e && two[b + 3u])) il_fms(V, a[3], x, c3[i], 0);
        }
        for (uint32_t r = 4u; r-- > 0u;) {
            const uint32_t j = b + r;
            const float *cj = F + (size_t)j * nf;
            for (uint32_t q = 4u; q-- > r + 1u;) {
                if (q == r + 1u && two[j]) continue;
                il_fms(V, a[r], a[q], cj[b + q], 0);
            }
            il_finish(V, a[r], udiag, cj[j], NULL);
        }
        IL_STORE(a, Y + (size_t)b * K, K, V);
    }
    for (uint32_t j = e; j-- > p0;) {
        const float *cj = F + (size_t)j * nf;
        float *yj = Y + (size_t)j * K;
        for (uint32_t i = p1; i-- > j + 1u;) {
            if (i == j + 1u && two[j]) continue;
            il_axpy(yj, Y + (size_t)i * K, cj[i], K, 0);
        }
        if (!udiag) il_div(yj, cj[j], K);
    }
}

#undef IL_LOAD
#undef IL_STORE

static void il_fwd_diag(const float *F, uint32_t nf, uint32_t p0, uint32_t p1,
                        const uint8_t *two, int udiag, float *Y, uint32_t K, uint8_t *zf)
{
    switch (K) {
    case 4u: il_fwd_diag_v(1u, F, nf, p0, p1, two, udiag, Y, K, zf); break;
    case 8u: il_fwd_diag_v(2u, F, nf, p0, p1, two, udiag, Y, K, zf); break;
    case 12u: il_fwd_diag_v(3u, F, nf, p0, p1, two, udiag, Y, K, zf); break;
    case 16u: il_fwd_diag_v(4u, F, nf, p0, p1, two, udiag, Y, K, zf); break;
    default: il_fwd_diag_v(0u, F, nf, p0, p1, two, udiag, Y, K, zf); break;
    }
}

static void il_bwd_upper(const float *F, uint32_t nf, uint32_t p0, uint32_t p1, int udiag,
                         float *Y, uint32_t K, uint8_t *zf)
{
    switch (K) {
    case 4u: il_bwd_upper_v(1u, F, nf, p0, p1, udiag, Y, K, zf); break;
    case 8u: il_bwd_upper_v(2u, F, nf, p0, p1, udiag, Y, K, zf); break;
    case 12u: il_bwd_upper_v(3u, F, nf, p0, p1, udiag, Y, K, zf); break;
    case 16u: il_bwd_upper_v(4u, F, nf, p0, p1, udiag, Y, K, zf); break;
    default: il_bwd_upper_v(0u, F, nf, p0, p1, udiag, Y, K, zf); break;
    }
}

static void il_bwd_lower(const float *F, uint32_t nf, uint32_t p0, uint32_t p1,
                         const uint8_t *two, int udiag, float *Y, uint32_t K)
{
    switch (K) {
    case 4u: il_bwd_lower_v(1u, F, nf, p0, p1, two, udiag, Y, K); break;
    case 8u: il_bwd_lower_v(2u, F, nf, p0, p1, two, udiag, Y, K); break;
    case 12u: il_bwd_lower_v(3u, F, nf, p0, p1, two, udiag, Y, K); break;
    case 16u: il_bwd_lower_v(4u, F, nf, p0, p1, two, udiag, Y, K); break;
    default: il_bwd_lower_v(0u, F, nf, p0, p1, two, udiag, Y, K); break;
    }
}

static void fwd_sn_il(const bm_dss_symbolic *S, uint32_t kind, uint32_t op,
                      int udiag, const float *Fb, const int32_t *pg, uint32_t s,
                      float *Y, float *T, uint32_t K, dss_solve_ws *w)
{
    const uint32_t *I = S->sni + (size_t)s * SNI_FIELDS;
    const uint32_t s0 = I[SNI_C0], ns = I[SNI_NS], nf = I[SNI_NF], ms = nf - ns;
    const float *F = Fb + I[SNI_LX];
    float *ys = Y + (size_t)s0 * K;
    float *ts = T + (size_t)I[SNI_UVEC] * K;
    const uint32_t nsw = kind != BM_DSS_KIND_SPD ? sn_swaps(pg, s0, ns, w->swa, w->swb, w->two) : 0u;
    if (kind == BM_DSS_KIND_SPD) memset(w->two, 0, ns);
    if (op == DSS_OP_L && nsw > 0u) il_swap_rows(ys, K, w->swa, w->swb, nsw, 1);
    memset(ts, 0, (size_t)ms * K * sizeof(float));
    for (uint32_t c = I[SNI_CHILD]; c < I[SNI_CHILD] + I[SNI_NCHILD]; c++) {
        const uint32_t *J = S->sni + (size_t)S->child[c] * SNI_FIELDS;
        const uint32_t mc = J[SNI_NF] - J[SNI_NS];
        const uint32_t *map = S->relmap + J[SNI_RELMAP];
        const float *tc = T + (size_t)J[SNI_UVEC] * K;
        for (uint32_t a = 0u; a < mc; a++) {
            const uint32_t ra = map[a];
            float *d = ra < ns ? ys + (size_t)ra * K : ts + (size_t)(ra - ns) * K;
            const float *src = tc + (size_t)a * K;
            uint32_t k = 0u;
            for (; k + 4u <= K; k += 4u) vst1q_f32(d + k, vaddq_f32(vld1q_f32(d + k), vld1q_f32(src + k)));
            for (; k < K; k++) d[k] += src[k];
        }
    }
    if (nsw > 0u) il_swap_rows(ys, K, w->swa, w->swb, nsw, 0);
    const uint32_t *pan = S->pan + I[SNI_PAN];
    for (uint32_t q = 0u; q < I[SNI_NPAN]; q++) {
        const uint32_t p0 = pan[q], p1 = pan[q + 1u];
        il_fwd_diag(F, nf, p0, p1, w->two, udiag, ys, K, w->zf);
        il_update(K, ns - p1, p1 - p0, ys + (size_t)p0 * K, K, F + (size_t)p0 * nf + p1, nf, 1,
                  ys + (size_t)p1 * K, K);
    }
    if (ms > 0u) il_update(K, ms, ns, ys, K, F + ns, nf, 1, ts, K);
    if (kind == BM_DSS_KIND_SYM && op == DSS_OP_SOLVE) {
        for (uint32_t j = 0u; j < ns; j++) {
            const float *cj = F + (size_t)j * nf;
            float *yj = ys + (size_t)j * K;
            if (pg[s0 + j] < 0 && j + 1u < ns) {
                const float a = cj[j], b = cj[j + 1u], c = cj[nf + j + 1u];
                const float d11 = c / b, d22 = a / b;
                const float den = (d11 * d22 - 1.0f) * b;
                float *yn = yj + K;
                for (uint32_t k = 0u; k < K; k++) {
                    const float u = yj[k], v = yn[k];
                    if (den != 0.0f && isfinite(den)) {
                        yj[k] = (d11 * u - v) / den;
                        yn[k] = (d22 * v - u) / den;
                    } else {
                        yj[k] = 0.0f;
                        yn[k] = 0.0f;
                    }
                }
                j++;
            } else if (cj[j] != 0.0f) {
                il_div(yj, cj[j], K);
            } else {
                memset(yj, 0, (size_t)K * sizeof(float));
            }
        }
    }
}

static void bwd_sn_il(const bm_dss_symbolic *S, uint32_t kind, int udiag,
                      const float *Fb, const int32_t *pg, uint32_t s, float *Y,
                      uint32_t K, dss_solve_ws *w)
{
    const uint32_t *I = S->sni + (size_t)s * SNI_FIELDS;
    const uint32_t s0 = I[SNI_C0], ns = I[SNI_NS], nf = I[SNI_NF], ms = nf - ns;
    const float *F = Fb + I[SNI_LX];
    const uint32_t *rows = S->rows + I[SNI_ROWS] + ns;
    float *ys = Y + (size_t)s0 * K;
    for (uint32_t a = 0u; a < ms; a++) {
        memcpy(w->xb + (size_t)a * K, Y + (size_t)rows[a] * K, (size_t)K * sizeof(float));
    }
    const uint32_t *pan = S->pan + I[SNI_PAN];
    const uint32_t np = I[SNI_NPAN];
    if (kind == BM_DSS_KIND_UNSYM) {
        il_update(K, ns, ms, w->xb, K, F + (size_t)nf * ns, ns, 1, ys, K);
        for (uint32_t q = np; q-- > 0u;) {
            const uint32_t p0 = pan[q], p1 = pan[q + 1u];
            il_bwd_upper(F, nf, p0, p1, udiag, ys, K, w->zf);
            il_update(K, p0, p1 - p0, ys + (size_t)p0 * K, K, F + (size_t)p0 * nf, nf, 1, ys, K);
        }
        return;
    }
    const uint32_t nsw = kind == BM_DSS_KIND_SYM ? sn_swaps(pg, s0, ns, w->swa, w->swb, w->two) : 0u;
    if (kind != BM_DSS_KIND_SYM) memset(w->two, 0, ns);
    il_update(K, ns, ms, w->xb, K, F + ns, nf, 0, ys, K);
    for (uint32_t q = np; q-- > 0u;) {
        const uint32_t p0 = pan[q], p1 = pan[q + 1u];
        il_update(K, p1 - p0, ns - p1, ys + (size_t)p1 * K, K, F + (size_t)p0 * nf + p1, nf, 0,
                  ys + (size_t)p0 * K, K);
        il_bwd_lower(F, nf, p0, p1, w->two, udiag, ys, K);
    }
    if (nsw > 0u) il_swap_rows(ys, K, w->swa, w->swb, nsw, 1);
}

// One triangular sweep (or a full solve) over every supernode for K
// columns of y in elimination order.
static int sweep(const bm_dss_symbolic *S, uint32_t kind, uint32_t op,
                 uint32_t flags, const float *Fb, const int32_t *pg, float *y,
                 float *t, uint32_t K, int il, dss_solve_ws *w)
{
    const int unit_flag = (flags & BM_DSS_FLAG_UNIT_DIAG) != 0u;
    if (op == DSS_OP_SOLVE || op == DSS_OP_L) {
        const int udiag = kind != BM_DSS_KIND_SPD || unit_flag;
        for (uint32_t s = 0u; s < S->n_sn; s++) {
            if (il) {
                fwd_sn_il(S, kind, op, udiag, Fb, pg, s, y, t, K, w);
            } else if (!fwd_sn(S, kind, op, udiag, Fb, pg, s, y, t, K, w)) {
                return 0;
            }
        }
    }
    if (op == DSS_OP_SOLVE || op == DSS_OP_LT || op == DSS_OP_U) {
        const int udiag = kind == BM_DSS_KIND_SYM ||
                         (kind == BM_DSS_KIND_SPD && op == DSS_OP_LT && unit_flag) ||
                         (kind == BM_DSS_KIND_UNSYM && op == DSS_OP_U && unit_flag);
        for (uint32_t s = S->n_sn; s-- > 0u;) {
            if (il) {
                bwd_sn_il(S, kind, udiag, Fb, pg, s, y, K, w);
            } else if (!bwd_sn(S, kind, udiag, Fb, pg, s, y, K, w)) {
                return 0;
            }
        }
        if (op == DSS_OP_LT && kind == BM_DSS_KIND_SYM) {
            for (uint32_t s = 0u; s < S->n_sn; s++) {
                const uint32_t *I = S->sni + (size_t)s * SNI_FIELDS;
                const uint32_t nsw = sn_swaps(pg, I[SNI_C0], I[SNI_NS], w->swa, w->swb, NULL);
                if (il) {
                    il_swap_rows(y + (size_t)I[SNI_C0] * K, K, w->swa, w->swb, nsw, 0);
                    continue;
                }
                for (uint32_t k = 0u; nsw > 0u && k < K; k++) {
                    apply_swaps(y + (size_t)k * S->n + I[SNI_C0], w->swa, w->swb, nsw, 0);
                }
            }
        }
    }
    return 1;
}

// r = b - T x in double for one column, T the triangle of op in the factor's
// pivoted space; acc holds n + uvec_floats doubles.
static void tri_residual(const bm_dss_symbolic *S, uint32_t kind, uint32_t op,
                         uint32_t flags, const float *Fb, const int32_t *pg,
                         const float *bv, const float *x, double *r,
                         double *acc, dss_solve_ws *w)
{
    const uint32_t n = S->n;
    const int unit_flag = (flags & BM_DSS_FLAG_UNIT_DIAG) != 0u;
    double *tv = acc + n;
    for (uint32_t i = 0u; i < n; i++) r[i] = bv[i];
    if (op == DSS_OP_L) {
        const int udiag = kind != BM_DSS_KIND_SPD || unit_flag;
        for (uint32_t s = 0u; s < S->n_sn; s++) {
            const uint32_t *I = S->sni + (size_t)s * SNI_FIELDS;
            const uint32_t s0 = I[SNI_C0], ns = I[SNI_NS], nf = I[SNI_NF], ms = nf - ns;
            const float *F = Fb + I[SNI_LX];
            double *ctr = acc + s0;
            double *ts = tv + I[SNI_UVEC];
            for (uint32_t i = 0u; i < ns; i++) ctr[i] = 0.0;
            for (uint32_t a = 0u; a < ms; a++) ts[a] = 0.0;
            for (uint32_t c = I[SNI_CHILD]; c < I[SNI_CHILD] + I[SNI_NCHILD]; c++) {
                const uint32_t *J = S->sni + (size_t)S->child[c] * SNI_FIELDS;
                const uint32_t mc = J[SNI_NF] - J[SNI_NS];
                const uint32_t *map = S->relmap + J[SNI_RELMAP];
                const double *tc = tv + J[SNI_UVEC];
                for (uint32_t a = 0u; a < mc; a++) {
                    if (map[a] < ns) {
                        ctr[map[a]] += tc[a];
                    } else {
                        ts[map[a] - ns] += tc[a];
                    }
                }
            }
            memset(w->two, 0, ns);
            if (kind != BM_DSS_KIND_SPD) {
                const uint32_t nsw = sn_swaps(pg, s0, ns, w->swa, w->swb, w->two);
                for (uint32_t q = 0u; q < nsw; q++) {
                    const double t = ctr[w->swa[q]];
                    ctr[w->swa[q]] = ctr[w->swb[q]];
                    ctr[w->swb[q]] = t;
                }
            }
            for (uint32_t j = 0u; j < ns; j++) {
                const float *cj = F + (size_t)j * nf;
                const double xj = x[s0 + j];
                r[s0 + j] -= udiag ? xj : (double)cj[j] * xj;
                uint32_t i = j + 1u;
                if (i < ns && w->two[j]) i++;
                for (; i < ns; i++) r[s0 + i] -= (double)cj[i] * xj;
                for (uint32_t a = 0u; a < ms; a++) ts[a] += (double)cj[ns + a] * xj;
            }
            for (uint32_t i = 0u; i < ns; i++) r[s0 + i] -= ctr[i];
        }
        return;
    }
    // L^T and U read x at the rows below each front in pre-interchange
    // labels.
    for (uint32_t i = 0u; i < n; i++) acc[i] = x[i];
    if (op == DSS_OP_LT && kind == BM_DSS_KIND_SYM) {
        for (uint32_t s = 0u; s < S->n_sn; s++) {
            const uint32_t *I = S->sni + (size_t)s * SNI_FIELDS;
            const uint32_t nsw = sn_swaps(pg, I[SNI_C0], I[SNI_NS], w->swa, w->swb, NULL);
            for (uint32_t q = nsw; q-- > 0u;) {
                const uint32_t a = I[SNI_C0] + w->swa[q], b = I[SNI_C0] + w->swb[q];
                const double t = acc[a];
                acc[a] = acc[b];
                acc[b] = t;
            }
        }
    }
    for (uint32_t s = 0u; s < S->n_sn; s++) {
        const uint32_t *I = S->sni + (size_t)s * SNI_FIELDS;
        const uint32_t s0 = I[SNI_C0], ns = I[SNI_NS], nf = I[SNI_NF], ms = nf - ns;
        const float *F = Fb + I[SNI_LX];
        const uint32_t *rows = S->rows + I[SNI_ROWS] + ns;
        memset(w->two, 0, ns);
        if (kind == BM_DSS_KIND_SYM) sn_swaps(pg, s0, ns, w->swa, w->swb, w->two);
        if (op == DSS_OP_U) {
            const int udiag = unit_flag;
            const float *U = F + (size_t)nf * ns;
            for (uint32_t i = 0u; i < ns; i++) {
                double v = 0.0;
                for (uint32_t j = i; j < ns; j++) {
                    const double u = (j == i && udiag) ? 1.0 : (double)F[(size_t)j * nf + i];
                    v += u * x[s0 + j];
                }
                for (uint32_t a = 0u; a < ms; a++) v += (double)U[(size_t)a * ns + i] * acc[rows[a]];
                r[s0 + i] -= v;
            }
            continue;
        }
        const int udiag = kind == BM_DSS_KIND_SYM || unit_flag;
        for (uint32_t j = 0u; j < ns; j++) {
            const float *cj = F + (size_t)j * nf;
            double v = udiag ? x[s0 + j] : (double)cj[j] * x[s0 + j];
            uint32_t i = j + 1u;
            if (i < ns && w->two[j]) i++;
            for (; i < ns; i++) v += (double)cj[i] * x[s0 + i];
            for (uint32_t a = 0u; a < ms; a++) v += (double)cj[ns + a] * acc[rows[a]];
            r[s0 + j] -= v;
        }
    }
}

typedef struct dss_sctx {
    const bm_dss_symbolic *S;
    uint32_t kind;
    uint32_t op;
    uint32_t flags;
    uint32_t batch;
    uint32_t nrhs;
    uint32_t refine;
    uint32_t kb;       // columns per task
    uint32_t nkb;
    int il;            // interleaved layout, chosen by nrhs alone
    const float *factor;
    const int32_t *piv;
    const float *values;
    const float *b;
    float *x;
    _Atomic uint32_t next;
    _Atomic uint32_t oom;
    pthread_mutex_t mu;
    double worst;
    double sq;
    double peak;
} dss_sctx;

static double matrix_fro(const bm_dss_symbolic *S, const float *val)
{
    double s = 0.0;
    for (uint64_t t = 0u; t < S->n_full; t++) {
        const double v = val[S->fval[t]];
        s += v * v;
    }
    return sqrt(s);
}

// r = b - A x in double, A in the caller's order.
static void full_residual(const bm_dss_symbolic *S, const float *val,
                          const float *bv, const float *x, double *r)
{
    for (uint32_t i = 0u; i < S->n; i++) {
        double v = 0.0;
        for (uint32_t t = S->fptr[i]; t < S->fptr[i + 1u]; t++) {
            v += (double)val[S->fval[t]] * x[S->fcol[t]];
        }
        r[i] = (double)bv[i] - v;
    }
}

static void tr4(const float32x4_t r[4], float32x4_t o[4])
{
    const float32x4x2_t t01 = vtrnq_f32(r[0], r[1]), t23 = vtrnq_f32(r[2], r[3]);
    o[0] = vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0]));
    o[1] = vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1]));
    o[2] = vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0]));
    o[3] = vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1]));
}

// y[i * K + k] = b[k * n + perm[i]] (perm NULL: i).
static void il_gather(float *y, uint32_t K, const float *b, uint32_t n, const uint32_t *perm)
{
    uint32_t i = 0u;
    if (perm == NULL) {
        for (; i + 4u <= n; i += 4u) {
            uint32_t k = 0u;
            for (; k + 4u <= K; k += 4u) {
                float32x4_t r[4], o[4];
                for (uint32_t c = 0u; c < 4u; c++) r[c] = vld1q_f32(b + (size_t)(k + c) * n + i);
                tr4(r, o);
                for (uint32_t c = 0u; c < 4u; c++) vst1q_f32(y + (size_t)(i + c) * K + k, o[c]);
            }
            for (; k < K; k++) {
                for (uint32_t c = 0u; c < 4u; c++) y[(size_t)(i + c) * K + k] = b[(size_t)k * n + i + c];
            }
        }
    }
    for (; i < n; i++) {
        const uint32_t src = perm != NULL ? perm[i] : i;
        for (uint32_t k = 0u; k < K; k++) y[(size_t)i * K + k] = b[(size_t)k * n + src];
    }
}

// x[k * n + perm[i]] = y[i * K + k] (perm NULL: i).
static void il_scatter(float *x, uint32_t K, const float *y, uint32_t n, const uint32_t *perm)
{
    uint32_t i = 0u;
    if (perm == NULL) {
        for (; i + 4u <= n; i += 4u) {
            uint32_t k = 0u;
            for (; k + 4u <= K; k += 4u) {
                float32x4_t r[4], o[4];
                for (uint32_t c = 0u; c < 4u; c++) r[c] = vld1q_f32(y + (size_t)(i + c) * K + k);
                tr4(r, o);
                for (uint32_t c = 0u; c < 4u; c++) vst1q_f32(x + (size_t)(k + c) * n + i, o[c]);
            }
            for (; k < K; k++) {
                for (uint32_t c = 0u; c < 4u; c++) x[(size_t)k * n + i + c] = y[(size_t)(i + c) * K + k];
            }
        }
    }
    for (; i < n; i++) {
        const uint32_t dst = perm != NULL ? perm[i] : i;
        for (uint32_t k = 0u; k < K; k++) x[(size_t)k * n + dst] = y[(size_t)i * K + k];
    }
}

// Adds the squares of v to *sq and raises *peak to its largest magnitude; a
// NaN makes the peak NaN.
static void sq_peak(const float *v, uint64_t count, double *sq, double *peak)
{
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = s0, s2 = s0, s3 = s0;
    float32x4_t pk = vdupq_n_f32(0.0f);
    uint64_t q = 0u;
    for (; q + 8u <= count; q += 8u) {
        const float32x4_t a = vld1q_f32(v + q), b = vld1q_f32(v + q + 4u);
        const float64x2_t a0 = vcvt_f64_f32(vget_low_f32(a)), a1 = vcvt_high_f64_f32(a);
        const float64x2_t b0 = vcvt_f64_f32(vget_low_f32(b)), b1 = vcvt_high_f64_f32(b);
        s0 = vfmaq_f64(s0, a0, a0);
        s1 = vfmaq_f64(s1, a1, a1);
        s2 = vfmaq_f64(s2, b0, b0);
        s3 = vfmaq_f64(s3, b1, b1);
        pk = vmaxq_f32(pk, vmaxq_f32(vabsq_f32(a), vabsq_f32(b)));
    }
    double s = vaddvq_f64(vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3)));
    double p = (double)vmaxvq_f32(pk);
    for (; q < count; q++) {
        const double x = v[q];
        s += x * x;
        if (fabs(x) > p || x != x) p = fabs(x);
    }
    *sq += s;
    if (p > *peak || p != p) *peak = p;
}

static void solve_worker(void *ctx, uint32_t index, uint32_t chunks)
{
    (void)index;
    (void)chunks;
    dss_sctx *X = (dss_sctx *)ctx;
    const bm_dss_symbolic *S = X->S;
    const uint32_t n = S->n;
    const uint32_t kb = X->kb;
    dss_solve_ws w;
    memset(&w, 0, sizeof w);
    w.dw.sme_threads = 1u;
    w.dw.no_sme = 1u;
    w.swa = (uint32_t *)dss_alloc(((size_t)S->max_front + 1u) * sizeof(uint32_t));
    w.swb = (uint32_t *)dss_alloc(((size_t)S->max_front + 1u) * sizeof(uint32_t));
    w.two = (uint8_t *)dss_alloc((size_t)S->max_front + 1u);
    w.zf = (uint8_t *)dss_alloc((size_t)S->max_front + 1u);
    w.xb = (float *)dss_alloc(((size_t)S->max_front * kb + 32u) * sizeof(float));
    float *y = (float *)dss_alloc(((size_t)n * kb + 32u) * sizeof(float));
    float *t = (float *)dss_alloc((S->uvec_floats * kb + 32u) * sizeof(float));
    double *r = (double *)dss_alloc(((size_t)n + 4u) * sizeof(double));
    double *acc = (double *)dss_alloc(((size_t)n + S->uvec_floats + 4u) * sizeof(double));
    double worst = 0.0, sq = 0.0, peak = 0.0;
    if (w.swa == NULL || w.swb == NULL || w.two == NULL || w.zf == NULL || w.xb == NULL || y == NULL || t == NULL ||
        r == NULL || acc == NULL) {
        atomic_store(&X->oom, 1u);
        goto out;
    }
    for (;;) {
        const uint32_t task = atomic_fetch_add(&X->next, 1u);
        if (task >= X->batch * X->nkb || atomic_load(&X->oom) != 0u) break;
        const uint32_t b = task / X->nkb;
        const uint32_t k0 = (task % X->nkb) * kb;
        const uint32_t K = X->nrhs - k0 < kb ? X->nrhs - k0 : kb;
        const float *Fb = X->factor + (size_t)b * S->factor_floats;
        const int32_t *pg = X->piv != NULL ? X->piv + (size_t)b * S->piv_ints : NULL;
        const float *bb = X->b + ((size_t)b * X->nrhs + k0) * n;
        float *xx = X->x + ((size_t)b * X->nrhs + k0) * n;
        const float *val = X->values != NULL ? X->values + (size_t)b * S->nnz_a : NULL;
        const int full = X->op == DSS_OP_SOLVE;
        if (X->il) {
            il_gather(y, K, bb, n, full ? S->perm : NULL);
        } else {
            for (uint32_t k = 0u; k < K; k++) {
                for (uint32_t i = 0u; i < n; i++) {
                    y[(size_t)k * n + i] = full ? bb[(size_t)k * n + S->perm[i]] : bb[(size_t)k * n + i];
                }
            }
        }
        if (!sweep(S, X->kind, X->op, X->flags, Fb, pg, y, t, K, X->il, &w)) {
            atomic_store(&X->oom, 1u);
            goto out;
        }
        if (X->il) {
            il_scatter(xx, K, y, n, full ? S->perm : NULL);
        } else {
            for (uint32_t k = 0u; k < K; k++) {
                for (uint32_t i = 0u; i < n; i++) {
                    if (full) {
                        xx[(size_t)k * n + S->perm[i]] = y[(size_t)k * n + i];
                    } else {
                        xx[(size_t)k * n + i] = y[(size_t)k * n + i];
                    }
                }
            }
        }
        if (X->refine > 0u) {
            const double anorm = full ? matrix_fro(S, val) : 0.0;
            for (uint32_t k = 0u; k < K; k++) {
                const float *bk = bb + (size_t)k * n;
                float *xk = xx + (size_t)k * n;
                for (uint32_t it = 0u; it <= X->refine; it++) {
                    if (full) {
                        full_residual(S, val, bk, xk, r);
                    } else {
                        tri_residual(S, X->kind, X->op, X->flags, Fb, pg, bk, xk, r, acc, &w);
                    }
                    double rn = 0.0, xn = 0.0, bn = 0.0, rmax = 0.0;
                    for (uint32_t i = 0u; i < n; i++) {
                        rn += r[i] * r[i];
                        xn += (double)xk[i] * xk[i];
                        bn += (double)bk[i] * bk[i];
                        if (fabs(r[i]) > rmax) rmax = fabs(r[i]);
                    }
                    if (it == X->refine) {
                        const double den = full ? anorm * sqrt(xn) + sqrt(bn) : sqrt(xn) + sqrt(bn);
                        const double rel = den > 0.0 ? sqrt(rn) / den : sqrt(rn);
                        if (rel > worst || rel != rel) worst = rel;
                        break;
                    }
                    if (rmax == 0.0 || !isfinite(rmax)) continue;
                    for (uint32_t i = 0u; i < n; i++) {
                        y[i] = (float)(full ? r[S->perm[i]] / rmax : r[i] / rmax);
                    }
                    if (!sweep(S, X->kind, X->op, X->flags, Fb, pg, y, t, 1u, X->il, &w)) {
                        atomic_store(&X->oom, 1u);
                        goto out;
                    }
                    for (uint32_t i = 0u; i < n; i++) {
                        const uint32_t dst = full ? S->perm[i] : i;
                        xk[dst] = (float)((double)xk[dst] + (double)y[i] * rmax);
                    }
                }
            }
        }
        sq_peak(xx, (uint64_t)K * n, &sq, &peak);
    }
out:
    pthread_mutex_lock(&X->mu);
    if (worst > X->worst || worst != worst) X->worst = worst;
    X->sq += sq;
    if (peak > X->peak || peak != peak) X->peak = peak;
    pthread_mutex_unlock(&X->mu);
    free(w.swa);
    free(w.swb);
    free(w.two);
    free(w.zf);
    free(w.xb);
    free(w.dw.pack);
    free(y);
    free(t);
    free(r);
    free(acc);
}

__attribute__((visibility("hidden"))) bm_status
bm_dss_cpu_solve_range(const bm_dss_symbolic *S, uint32_t kind, uint32_t op,
                       uint32_t flags, uint32_t refine, uint32_t batch,
                       uint32_t nrhs, const float *factor, const int32_t *piv,
                       const float *values, const float *b, float *x,
                       uint32_t threads, double stats[3]);

// Solves batch matrices with nrhs columns each; the arrays start at the
// first matrix and column of the range. stats gets the worst relative
// residual, the sum of squares and the peak of X.
__attribute__((visibility("hidden"))) bm_status
bm_dss_cpu_solve_range(const bm_dss_symbolic *S, uint32_t kind, uint32_t op,
                       uint32_t flags, uint32_t refine, uint32_t batch,
                       uint32_t nrhs, const float *factor, const int32_t *piv,
                       const float *values, const float *b, float *x,
                       uint32_t threads, double stats[3])
{
    stats[0] = stats[1] = stats[2] = 0.0;
    if (batch == 0u || nrhs == 0u) return BM_OK;
    dss_sctx X;
    memset(&X, 0, sizeof X);
    X.S = S;
    X.kind = kind;
    X.op = op;
    X.flags = flags;
    X.batch = batch;
    X.nrhs = nrhs;
    X.refine = refine;
    X.factor = factor;
    X.piv = piv;
    X.values = values;
    X.b = b;
    X.x = x;
    uint32_t per = 1u;
    if (batch < threads) per = (threads + batch - 1u) / batch;
    uint32_t kb = (nrhs + per - 1u) / per;
    if (kb == 0u) kb = 1u;
    // Four or more right-hand sides go interleaved, at least four to a task
    // and in multiples of four, to fill the vector registers.
    X.il = nrhs >= 4u;
    if (X.il) kb = (kb + 3u) & ~3u;
    X.kb = kb;
    X.nkb = (nrhs + kb - 1u) / kb;
    const uint64_t tasks = (uint64_t)batch * X.nkb;
    uint32_t parts = tasks < threads ? (uint32_t)tasks : threads;
    const double per_bytes = ((double)S->n * kb + (double)S->uvec_floats * kb +
                              2.0 * ((double)S->n + (double)S->uvec_floats)) * 8.0;
    while (parts > 1u && per_bytes * parts > (double)DSS_MAX_RAM_BYTES) parts--;
    if (per_bytes > (double)DSS_MAX_RAM_BYTES) return BM_ERR_RANGE;
    pthread_mutex_init(&X.mu, NULL);
    bm_pool_run(solve_worker, &X, parts, parts);
    pthread_mutex_destroy(&X.mu);
    stats[0] = X.worst;
    stats[1] = X.sq;
    stats[2] = X.peak;
    return atomic_load(&X.oom) != 0u ? BM_ERR_MEMORY : BM_OK;
}

static bm_status solve_status(const float *x, uint64_t count)
{
    for (uint64_t i = 0u; i < count; i++) {
        if (!isfinite(x[i])) return BM_ERR_NONFINITE;
    }
    return BM_OK;
}

static bm_status input_status(const float *v, uint64_t count)
{
    for (uint64_t i = 0u; i < count; i++) {
        if (!isfinite(v[i])) return BM_ERR_NONFINITE;
    }
    return BM_OK;
}

static bm_status cpu_solve(const bm_dss_symbolic *sym, const bm_dss_solve_desc *desc,
                           const float *factor, const int32_t *piv,
                           const float *values, const float *b, float *x,
                           const bm_dss_params *params, bm_dss_info *info,
                           uint32_t kind)
{
    if (sym == NULL || desc == NULL || factor == NULL || b == NULL || x == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_dss_solve_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_dss_params_check(params);
    if (st != BM_OK) return st;
    if (sym->kind != kind || (kind != BM_DSS_KIND_SPD && piv == NULL) ||
        (desc->refine > 0u && values == NULL)) {
        return BM_ERR_ARG;
    }
    const uint64_t cols = (uint64_t)desc->batch * desc->nrhs;
    if ((double)cols * sym->n * 8.0 + (double)desc->batch * sym->factor_floats * 4.0 >
        (double)DSS_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    if (input_status(b, cols * sym->n) != BM_OK) return BM_ERR_NONFINITE;
    double stats[3];
    st = bm_dss_cpu_solve_range(sym, kind, DSS_OP_SOLVE, 0u, desc->refine,
                                desc->batch, desc->nrhs, factor, piv, values, b, x,
                                resolve_threads(params), stats);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)(cols < UINT32_MAX ? cols : UINT32_MAX);
        info->output_rms = sqrt(stats[1] / ((double)cols * sym->n));
        info->output_peak = stats[2];
        info->aux_value = stats[0];
    }
    return solve_status(x, cols * sym->n);
}

bm_status bm_cpu_dss_chol_solve_f32(const bm_dss_symbolic *sym,
                                    const bm_dss_solve_desc *desc,
                                    const float *factor, const float *values,
                                    const float *b, float *x,
                                    const bm_dss_params *params,
                                    bm_dss_info *info)
{
    return cpu_solve(sym, desc, factor, NULL, values, b, x, params, info,
                     BM_DSS_KIND_SPD);
}

bm_status bm_cpu_dss_ldlt_solve_f32(const bm_dss_symbolic *sym,
                                    const bm_dss_solve_desc *desc,
                                    const float *factor, const int32_t *piv,
                                    const float *values, const float *b,
                                    float *x, const bm_dss_params *params,
                                    bm_dss_info *info)
{
    return cpu_solve(sym, desc, factor, piv, values, b, x, params, info,
                     BM_DSS_KIND_SYM);
}

bm_status bm_cpu_dss_lu_solve_f32(const bm_dss_symbolic *sym,
                                  const bm_dss_solve_desc *desc,
                                  const float *factor, const int32_t *piv,
                                  const float *values, const float *b,
                                  float *x, const bm_dss_params *params,
                                  bm_dss_info *info)
{
    return cpu_solve(sym, desc, factor, piv, values, b, x, params, info,
                     BM_DSS_KIND_UNSYM);
}

__attribute__((visibility("hidden"))) uint32_t
bm_dss_trsv_internal_op(uint32_t kind, uint32_t op);
// The sweep a public trsv op runs, or DSS_NONE when the factor kind has no
// such triangle.
__attribute__((visibility("hidden"))) uint32_t
bm_dss_trsv_internal_op(uint32_t kind, uint32_t op)
{
    if (op == BM_DSS_TRSV_L) return DSS_OP_L;
    if (op == BM_DSS_TRSV_LT) return kind == BM_DSS_KIND_UNSYM ? DSS_NONE : DSS_OP_LT;
    if (op == BM_DSS_TRSV_U) return kind == BM_DSS_KIND_UNSYM ? DSS_OP_U : DSS_NONE;
    return DSS_NONE;
}

bm_status bm_cpu_dss_trsv_f32(const bm_dss_symbolic *sym,
                              const bm_dss_trsv_desc *desc,
                              const float *factor, const int32_t *piv,
                              const float *b, float *x,
                              const bm_dss_params *params, bm_dss_info *info)
{
    if (sym == NULL || desc == NULL || factor == NULL || b == NULL || x == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_dss_trsv_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_dss_params_check(params);
    if (st != BM_OK) return st;
    const uint32_t op = bm_dss_trsv_internal_op(sym->kind, desc->op);
    if (op == DSS_NONE || (sym->kind != BM_DSS_KIND_SPD && piv == NULL)) {
        return BM_ERR_ARG;
    }
    const uint64_t cols = (uint64_t)desc->batch * desc->nrhs;
    if ((double)cols * sym->n * 8.0 + (double)desc->batch * sym->factor_floats * 4.0 >
        (double)DSS_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    if (input_status(b, cols * sym->n) != BM_OK) return BM_ERR_NONFINITE;
    double stats[3];
    st = bm_dss_cpu_solve_range(sym, sym->kind, op, desc->flags, desc->refine,
                                desc->batch, desc->nrhs, factor, piv, NULL, b, x,
                                resolve_threads(params), stats);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)(cols < UINT32_MAX ? cols : UINT32_MAX);
        info->output_rms = sqrt(stats[1] / ((double)cols * sym->n));
        info->output_peak = stats[2];
        info->aux_value = stats[0];
    }
    return solve_status(x, cols * sym->n);
}
