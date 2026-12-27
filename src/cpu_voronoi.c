// SPDX-License-Identifier: Apache-2.0
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/sme.h>
#include <baremetal/voronoi.h>

#include "sme_pool.h"

// Normal-mode NEON CPU engine. A cell is a convex polyhedron held as its
// planes and its vertices, each vertex the meeting point of three planes
// listed counter-clockwise as seen from outside; clipping by a plane drops
// the vertices beyond it and closes the hole with one new vertex per edge of
// the hole's boundary. Sites are visited from a uniform grid in rings of
// cells around the site's own cell, nearest rings first.

#define VOR_HIDDEN __attribute__((visibility("hidden")))
#define VC_P BM_VORONOI_MAX_CELL_PLANES
#define VC_T BM_VORONOI_MAX_CELL_VERTS
#define VC_W (VC_P / 32u)
#define VOR_OCC 2.0
#define VOR_MAX_G 1024u
#define VOR_CHUNK 64u
#define VOR_MIN_PER_THREAD 128u
#define VOR_MERGE_REL (1.0f / 131072.0f)
#define VOR_CUT_REL (1.0f / 1048576.0f)
#define VOR_CUT_STEP 16.0f
#define VOR_CUT_RETRIES 3u
#define VOR_STOP_MARGIN 1.0002f
#define VOR_SQRT2 1.41421356f
#define VOR_SQRT3 1.73205081f
#define VOR_REACH_MARGIN 1.01f
#define VOR_BOX_SLACK (1.0f / 262144.0f)
#define VOR_RING_TABLE 125u
#define VOR_MAX_RING 4096u
#define VOR_MASS_MIN_REL 1.0e-6
#define VOR_MASS_SUM_TOL 1.0e-4
#define VOR_TOL_MIN 1.0e-7f
#define VOR_CG_TOL_MIN 1.0e-8f
#define VOR_EDT_NONE16 0x8000u

enum { F_NF = 1u, F_RG = 2u };

#define CHK(expr)                                                              \
    do {                                                                       \
        const bm_status chk_st_ = (expr);                                      \
        if (chk_st_ != BM_OK) return chk_st_;                                  \
    } while (0)

static inline bm_status flag_status(uint32_t f)
{
    if (f & F_NF) return BM_ERR_NONFINITE;
    if (f & F_RG) return BM_ERR_RANGE;
    return BM_OK;
}

static inline int fin(float v) { return isfinite(v); }

// ---------------------------------------------------------------------------
// Threads
// ---------------------------------------------------------------------------

static pthread_once_t g_vor_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_vor_pcores = 1u;

static void detect_vor_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_VORONOI_MAX_THREADS) cores = BM_VORONOI_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_vor_pcores = cores;
}

static uint32_t vor_threads(uint32_t requested, uint64_t work, uint64_t per)
{
    pthread_once(&g_vor_pcores_once, detect_vor_pcores);
    uint32_t t = requested == 0u ? g_vor_pcores : requested;
    if (t > BM_SME_MAX_THREADS) t = BM_SME_MAX_THREADS;
    if (t > BM_VORONOI_MAX_THREADS) t = BM_VORONOI_MAX_THREADS;
    uint64_t cap = work / (per > 0u ? per : 1u);
    if (cap < 1u) cap = 1u;
    if ((uint64_t)t > cap) t = (uint32_t)cap;
    return t < 1u ? 1u : t;
}

static void vor_run(void (*part)(void *, uint32_t), void *ctx, uint32_t parts)
{
    if (parts <= 1u) {
        part(ctx, 0u);
    } else {
        bm_sme_pool_run(part, ctx, parts);
    }
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

static uint32_t val_flags(float v, float lo, float hi)
{
    if (!fin(v)) return F_NF;
    return (v < lo || v > hi) ? F_RG : 0u;
}

static uint32_t len_flags(const float *L)
{
    uint32_t f = 0u;
    for (int a = 0; a < 3; a++) {
        f |= val_flags(L[a], BM_VORONOI_MIN_LEN, BM_VORONOI_MAX_LEN);
    }
    return f;
}

static int threads_ok(uint32_t t) { return t <= BM_VORONOI_MAX_THREADS; }

bm_status bm_voronoi_params_check(const bm_voronoi_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~BM_VORONOI_FLAG_PERIODIC) != 0u) return BM_ERR_ARG;
    if (p->max_nbr > BM_VORONOI_MAX_NBR || !threads_ok(p->threads)) {
        return BM_ERR_RANGE;
    }
    return flag_status(len_flags(p->length));
}

bm_status bm_voronoi_cvt_params_check(const bm_voronoi_cvt_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~BM_VORONOI_FLAG_PERIODIC) != 0u) return BM_ERR_ARG;
    if (p->n_iters < 1u || p->n_iters > BM_VORONOI_MAX_ITERS ||
        !threads_ok(p->threads)) {
        return BM_ERR_RANGE;
    }
    uint32_t f = len_flags(p->length);
    if (!fin(p->omega)) {
        f |= F_NF;
    } else if (!(p->omega > 0.0f) || p->omega > BM_VORONOI_MAX_OMEGA) {
        f |= F_RG;
    }
    return flag_status(f);
}

bm_status bm_voronoi_sdot_params_check(const bm_voronoi_sdot_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~BM_VORONOI_FLAG_PERIODIC) != 0u) return BM_ERR_ARG;
    if (p->max_newton < 1u || p->max_newton > BM_VORONOI_MAX_NEWTON ||
        p->max_cg < 1u || p->max_cg > BM_VORONOI_MAX_CG ||
        !threads_ok(p->threads)) {
        return BM_ERR_RANGE;
    }
    uint32_t f = len_flags(p->length);
    if (!fin(p->tol)) {
        f |= F_NF;
    } else if (p->tol != 0.0f && (p->tol < VOR_TOL_MIN || p->tol >= 1.0f)) {
        f |= F_RG;
    }
    if (!fin(p->cg_tol)) {
        f |= F_NF;
    } else if (p->cg_tol < VOR_CG_TOL_MIN || p->cg_tol >= 1.0f) {
        f |= F_RG;
    }
    return flag_status(f);
}

bm_status bm_voronoi_edt_params_check(const bm_voronoi_edt_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u) return BM_ERR_ARG;
    if (!threads_ok(p->threads)) return BM_ERR_RANGE;
    uint64_t vox = 1u;
    for (int a = 0; a < 3; a++) {
        if (p->dims[a] < 1u || p->dims[a] > BM_VORONOI_EDT_MAX_DIM) {
            return BM_ERR_RANGE;
        }
        vox *= p->dims[a];
    }
    if (vox > BM_VORONOI_EDT_MAX_VOXELS) return BM_ERR_RANGE;
    uint32_t f = 0u;
    for (int a = 0; a < 3; a++) {
        f |= val_flags(p->spacing[a], BM_VORONOI_EDT_MIN_H,
                       BM_VORONOI_EDT_MAX_H);
    }
    if (f == 0u) {
        float lo = p->spacing[0], hi = p->spacing[0];
        for (int a = 1; a < 3; a++) {
            lo = fminf(lo, p->spacing[a]);
            hi = fmaxf(hi, p->spacing[a]);
        }
        if ((double)hi > (double)lo * (double)BM_VORONOI_EDT_MAX_RATIO) {
            f |= F_RG;
        }
    }
    return flag_status(f);
}

// Sites inside [0, L] per axis. Every value is read, so a non-finite one
// anywhere outranks a range failure anywhere.
VOR_HIDDEN uint32_t bm_voronoi_sites_flags(uint32_t n, const float *s,
                                           const float *L)
{
    uint32_t f = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        for (int a = 0; a < 3; a++) {
            const float v = s[3u * i + (uint32_t)a];
            if (!fin(v)) return F_NF;
            if (v < 0.0f || v > L[a]) f = F_RG;
        }
    }
    return f;
}

static float weight_bound(const float *L)
{
    return (float)((double)L[0] * L[0] + (double)L[1] * L[1] +
                   (double)L[2] * L[2]);
}

VOR_HIDDEN uint32_t bm_voronoi_weights_flags(uint32_t n, const float *w,
                                             const float *L)
{
    const float b = weight_bound(L);
    uint32_t f = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        if (!fin(w[i])) return F_NF;
        if (fabsf(w[i]) > b) f = F_RG;
    }
    return f;
}

VOR_HIDDEN uint32_t bm_voronoi_mass_flags(uint32_t n, const float *m,
                                          const float *L)
{
    const double vol = (double)L[0] * L[1] * L[2];
    const double lo = VOR_MASS_MIN_REL * vol / (double)(n > 0u ? n : 1u);
    uint32_t f = 0u;
    double sum = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        if (!fin(m[i])) return F_NF;
        if (!((double)m[i] >= lo)) f = F_RG;
        sum += (double)m[i];
    }
    if (f == 0u && fabs(sum - vol) > VOR_MASS_SUM_TOL * vol) f = F_RG;
    return f;
}

static int ranges_overlap(const void *a, size_t al, const void *b, size_t bl)
{
    if (a == NULL || b == NULL || al == 0u || bl == 0u) return 0;
    const uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
    return x < y + bl && y < x + al;
}

// ---------------------------------------------------------------------------
// Grid and ring order
// ---------------------------------------------------------------------------

// Grid of about VOR_OCC sites per cell; identical on every path.
VOR_HIDDEN void bm_voronoi_grid_dims(uint32_t n, const float *L, uint32_t *g,
                                     float *inv)
{
    const double vol = (double)L[0] * L[1] * L[2];
    const double h = cbrt(vol * VOR_OCC / (double)(n > 0u ? n : 1u));
    for (int a = 0; a < 3; a++) {
        double ga = floor((double)L[a] / h);
        if (!(ga >= 1.0)) ga = 1.0;
        if (ga > (double)VOR_MAX_G) ga = (double)VOR_MAX_G;
        g[a] = (uint32_t)ga;
        inv[a] = (float)((double)g[a] / (double)L[a]);
    }
}

static inline uint32_t cell_of(float x, float inv, uint32_t g)
{
    const float f = x * inv;
    const uint32_t c = f > 0.0f ? (uint32_t)f : 0u;
    return c < g ? c : g - 1u;
}

static pthread_once_t g_ring_once = PTHREAD_ONCE_INIT;
static int8_t g_ring[VOR_RING_TABLE][4];

static void ring_build(void)
{
    uint32_t k = 0u;
    for (int r = 0; r <= 2; r++) {
        const uint32_t k0 = k;
        for (int z = -r; z <= r; z++) {
            for (int y = -r; y <= r; y++) {
                for (int x = -r; x <= r; x++) {
                    const int ax = abs(x), ay = abs(y), az = abs(z);
                    const int m = ax > ay ? (ax > az ? ax : az) : (ay > az ? ay : az);
                    if (m != r) continue;
                    g_ring[k][0] = (int8_t)x;
                    g_ring[k][1] = (int8_t)y;
                    g_ring[k][2] = (int8_t)z;
                    g_ring[k][3] = (int8_t)(x * x + y * y + z * z);
                    k++;
                }
            }
        }
        // Nearest offsets of the ring first (stable on ties).
        for (uint32_t i = k0 + 1u; i < k; i++) {
            int8_t e[4];
            memcpy(e, g_ring[i], 4u);
            uint32_t j = i;
            while (j > k0 && g_ring[j - 1u][3] > e[3]) {
                memcpy(g_ring[j], g_ring[j - 1u], 4u);
                j--;
            }
            memcpy(g_ring[j], e, 4u);
        }
    }
}

// The offsets of rings 0, 1 and 2 (1 + 26 + 98), nearest first per ring:
// x, y, z, |offset|^2.
VOR_HIDDEN void bm_voronoi_ring_table(int8_t *out)
{
    pthread_once(&g_ring_once, ring_build);
    memcpy(out, g_ring, sizeof g_ring);
}

typedef struct vor_grid {
    uint32_t g[3];
    float inv[3];
    float h[3];
    float lo[3], hi[3];   // the corner of the site set's bounding box
    uint32_t ncell;
    uint32_t *start;
    uint32_t *order;
    float *pos;
} vor_grid;

static void grid_free(vor_grid *G)
{
    free(G->start);
    free(G->order);
    free(G->pos);
    memset(G, 0, sizeof *G);
}

// Counting sort by cell, stable, so sites in a cell stay in index order.
static int grid_build(vor_grid *G, uint32_t n, const float *sites,
                      const float *w, const float *L)
{
    memset(G, 0, sizeof *G);
    bm_voronoi_grid_dims(n, L, G->g, G->inv);
    for (int a = 0; a < 3; a++) G->h[a] = L[a] / (float)G->g[a];
    for (int a = 0; a < 3; a++) {
        G->lo[a] = INFINITY;
        G->hi[a] = -INFINITY;
    }
    G->ncell = G->g[0] * G->g[1] * G->g[2];
    G->start = (uint32_t *)calloc((size_t)G->ncell + 1u, sizeof(uint32_t));
    G->order = (uint32_t *)malloc((size_t)(n > 0u ? n : 1u) * sizeof(uint32_t));
    G->pos = (float *)malloc((size_t)(n > 0u ? n : 1u) * 4u * sizeof(float));
    uint32_t *cid = (uint32_t *)malloc((size_t)(n > 0u ? n : 1u) * sizeof(uint32_t));
    if (G->start == NULL || G->order == NULL || G->pos == NULL || cid == NULL) {
        free(cid);
        grid_free(G);
        return 0;
    }
    for (uint32_t i = 0u; i < n; i++) {
        const uint32_t cx = cell_of(sites[3u * i], G->inv[0], G->g[0]);
        const uint32_t cy = cell_of(sites[3u * i + 1u], G->inv[1], G->g[1]);
        const uint32_t cz = cell_of(sites[3u * i + 2u], G->inv[2], G->g[2]);
        cid[i] = (cz * G->g[1] + cy) * G->g[0] + cx;
        G->start[cid[i] + 1u]++;
        for (int a = 0; a < 3; a++) {
            const float v = sites[3u * i + (uint32_t)a];
            G->lo[a] = v < G->lo[a] ? v : G->lo[a];
            G->hi[a] = v > G->hi[a] ? v : G->hi[a];
        }
    }
    for (uint32_t c = 0u; c < G->ncell; c++) G->start[c + 1u] += G->start[c];
    uint32_t *cur = (uint32_t *)malloc((size_t)G->ncell * sizeof(uint32_t));
    if (cur == NULL) {
        free(cid);
        grid_free(G);
        return 0;
    }
    memcpy(cur, G->start, (size_t)G->ncell * sizeof(uint32_t));
    for (uint32_t i = 0u; i < n; i++) {
        const uint32_t k = cur[cid[i]]++;
        G->order[k] = i;
        G->pos[4u * k] = sites[3u * i];
        G->pos[4u * k + 1u] = sites[3u * i + 1u];
        G->pos[4u * k + 2u] = sites[3u * i + 2u];
        G->pos[4u * k + 3u] = w != NULL ? w[i] : 0.0f;
    }
    free(cur);
    free(cid);
    return 1;
}

static void grid_set_weights(vor_grid *G, uint32_t n, const float *w)
{
    for (uint32_t k = 0u; k < n; k++) G->pos[4u * k + 3u] = w[G->order[k]];
}

// ---------------------------------------------------------------------------
// The cell clipper
// ---------------------------------------------------------------------------

typedef struct vor_cell {
    uint32_t np, nt;
    float r2;
    float m[3];   // largest |vertex| along each axis, in site coordinates
    int axial;    // track m; the site set is confined to a slab
    float pn[VC_P][4];
    uint32_t pid[VC_P];
    uint8_t tr[VC_T][4];
    float vx[VC_T], vy[VC_T], vz[VC_T];
} vor_cell;

typedef struct vor_ws {
    uint8_t out[VC_T];
    uint8_t nxt[VC_P];
    uint8_t remap[VC_P];
    uint32_t mask[VC_P][VC_W];
    uint16_t fstart[VC_P + 1u];
    uint16_t ffill[VC_P];
    uint16_t slot_of[VC_P];
    uint8_t fu[3u * VC_T], fw[3u * VC_T], ft[3u * VC_T], fseq[3u * VC_T];
    uint8_t parent[VC_T];
    uint8_t live[VC_T];
} vor_ws;

typedef struct vor_ctx {
    uint32_t n;
    const float *sites;
    const float *weights;
    float L[3];
    int periodic;
    int axial;   // the site set is confined to a slab: see cut_radius
    float psi_max;
    const vor_grid *G;
    int8_t ring[VOR_RING_TABLE][4];
} vor_ctx;

// The meeting point of three planes n . x = d by Cramer's rule, in double:
// in float the cancellation in the determinant of three nearly dependent
// planes costs up to a few parts in 10^5 of a face area.
static inline void plane_vertex(const float *A, const float *B,
                                const float *C, float *x, float *y, float *z)
{
    const double a0 = A[0], a1 = A[1], a2 = A[2], a3 = A[3];
    const double b0 = B[0], b1 = B[1], b2 = B[2], b3 = B[3];
    const double c0 = C[0], c1 = C[1], c2 = C[2], c3 = C[3];
    const double bcx = b1 * c2 - b2 * c1;
    const double bcy = b2 * c0 - b0 * c2;
    const double bcz = b0 * c1 - b1 * c0;
    const double cax = c1 * a2 - c2 * a1;
    const double cay = c2 * a0 - c0 * a2;
    const double caz = c0 * a1 - c1 * a0;
    const double abx = a1 * b2 - a2 * b1;
    const double aby = a2 * b0 - a0 * b2;
    const double abz = a0 * b1 - a1 * b0;
    const double det = a0 * bcx + a1 * bcy + a2 * bcz;
    *x = (float)((a3 * bcx + b3 * cax + c3 * abx) / det);
    *y = (float)((a3 * bcy + b3 * cay + c3 * aby) / det);
    *z = (float)((a3 * bcz + b3 * caz + c3 * abz) / det);
}

static void cell_r2(vor_cell *c)
{
    float m = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint32_t t = 0u; t < c->nt; t++) {
        const float x = c->vx[t], y = c->vy[t], z = c->vz[t];
        const float r = x * x + y * y + z * z;
        if (!fin(r)) {
            m = INFINITY;
            break;
        }
        m = r > m ? r : m;
        if (c->axial) {
            const float ax = fabsf(x), ay = fabsf(y), az = fabsf(z);
            a0 = ax > a0 ? ax : a0;
            a1 = ay > a1 ? ay : a1;
            a2 = az > a2 ? az : a2;
        }
    }
    c->r2 = m;
    // A cell not confined to a slab never reads the extents, and this runs on
    // every clip, so they are only written where the per-axis bound uses them.
    if (c->axial) {
        c->m[0] = a0;
        c->m[1] = a1;
        c->m[2] = a2;
    }
}

// The box (bounded) or the box of side L centred on the site (periodic), in
// coordinates relative to the site.
static void cell_init(vor_cell *c, const float *p, const float *L,
                      int periodic, int axial)
{
    float lo[3], hi[3];
    for (int a = 0; a < 3; a++) {
        lo[a] = periodic ? 0.5f * L[a] : p[a];
        hi[a] = periodic ? 0.5f * L[a] : L[a] - p[a];
    }
    c->axial = axial;
    c->np = 6u;
    for (uint32_t k = 0u; k < 6u; k++) {
        const uint32_t a = k >> 1;
        c->pn[k][0] = c->pn[k][1] = c->pn[k][2] = 0.0f;
        c->pn[k][a] = (k & 1u) ? 1.0f : -1.0f;
        c->pn[k][3] = (k & 1u) ? hi[a] : lo[a];
        c->pid[k] = BM_VORONOI_NONE;
    }
    c->nt = 8u;
    for (uint32_t t = 0u; t < 8u; t++) {
        const uint32_t sx = t & 1u, sy = (t >> 1) & 1u, sz = (t >> 2) & 1u;
        const uint8_t X = (uint8_t)sx, Y = (uint8_t)(2u + sy),
                      Z = (uint8_t)(4u + sz);
        // det(n_X, n_Y, n_Z) is the product of the three wall signs: keep
        // (X, Y, Z) when an even number of them face the negative side.
        const int even_neg = ((3u - (sx + sy + sz)) & 1u) == 0u;
        c->tr[t][0] = X;
        c->tr[t][1] = even_neg ? Y : Z;
        c->tr[t][2] = even_neg ? Z : Y;
        c->tr[t][3] = 0u;
        c->vx[t] = sx ? hi[0] : -lo[0];
        c->vy[t] = sy ? hi[1] : -lo[1];
        c->vz[t] = sz ? hi[2] : -lo[2];
    }
    cell_r2(c);
}

// Drops planes no vertex uses. Returns 0 when nothing could be dropped.
static int cell_compact(vor_cell *c, vor_ws *w)
{
    memset(w->remap, 0xFF, c->np);
    for (uint32_t t = 0u; t < c->nt; t++) {
        for (int k = 0; k < 3; k++) w->remap[c->tr[t][k]] = 0u;
    }
    uint32_t m = 0u;
    for (uint32_t k = 0u; k < c->np; k++) {
        if (w->remap[k] == 0xFFu) continue;
        w->remap[k] = (uint8_t)m;
        if (m != k) {
            memcpy(c->pn[m], c->pn[k], sizeof c->pn[0]);
            c->pid[m] = c->pid[k];
        }
        m++;
    }
    if (m == c->np) return 0;
    for (uint32_t t = 0u; t < c->nt; t++) {
        for (int k = 0; k < 3; k++) c->tr[t][k] = w->remap[c->tr[t][k]];
    }
    c->np = m;
    return 1;
}

enum { CLIP_NONE = 0, CLIP_CUT = 1, CLIP_EMPTY = 2, CLIP_FAIL = 3 };

// Boundary of the cut triangles: nxt[a] = b for each edge (a, b) of a cut
// triangle whose twin (b, a) is kept. Returns the edge count, and 0 unless
// the edges form one loop, as they must around a cap of a convex cell.
static uint32_t clip_boundary(const vor_cell *c, vor_ws *w, uint8_t *start)
{
    const uint32_t nt = c->nt;
    for (uint32_t t = 0u; t < nt; t++) {
        if (!w->out[t]) continue;
        for (int e = 0; e < 3; e++) {
            const uint8_t a = c->tr[t][e];
            memset(w->mask[a], 0, sizeof w->mask[a]);
            w->nxt[a] = 0xFFu;
        }
    }
    for (uint32_t t = 0u; t < nt; t++) {
        if (!w->out[t]) continue;
        for (int e = 0; e < 3; e++) {
            const uint8_t a = c->tr[t][e], b = c->tr[t][(e + 1) % 3];
            w->mask[a][b >> 5] |= 1u << (b & 31u);
        }
    }
    uint32_t nb = 0u;
    uint8_t s = 0xFFu;
    for (uint32_t t = 0u; t < nt; t++) {
        if (!w->out[t]) continue;
        for (int e = 0; e < 3; e++) {
            const uint8_t a = c->tr[t][e], b = c->tr[t][(e + 1) % 3];
            if (w->mask[b][a >> 5] & (1u << (a & 31u))) continue;
            w->nxt[a] = b;
            s = a;
            nb++;
        }
    }
    if (nb < 3u) return 0u;
    uint8_t x = s;
    uint32_t len = 0u;
    do {
        const uint8_t y = w->nxt[x];
        if (y == 0xFFu || len >= nb) return 0u;
        len++;
        x = y;
    } while (x != s);
    if (len != nb) return 0u;
    *start = s;
    return nb;
}

static inline int edge_cut(const vor_ws *w, uint8_t a, uint8_t b)
{
    return (w->mask[a][b >> 5] >> (b & 31u)) & 1u;
}

// Cuts each kept triangle whose three neighbours are all cut. The kept
// vertices of a convex cell are connected, so while others are kept such a
// vertex is an artefact of rounding. Returns the number cut, 0 when there
// are none or when cutting them would leave nothing kept.
static uint32_t clip_islands(const vor_cell *c, vor_ws *w, uint32_t nrem)
{
    const uint32_t nt = c->nt;
    memset(w->mask, 0, (size_t)c->np * sizeof w->mask[0]);
    for (uint32_t t = 0u; t < nt; t++) {
        if (!w->out[t]) continue;
        for (int e = 0; e < 3; e++) {
            const uint8_t a = c->tr[t][e], b = c->tr[t][(e + 1) % 3];
            w->mask[a][b >> 5] |= 1u << (b & 31u);
        }
    }
    uint32_t n = 0u;
    for (uint32_t t = 0u; t < nt; t++) {
        const uint8_t a = c->tr[t][0], b = c->tr[t][1], e = c->tr[t][2];
        n += !w->out[t] && edge_cut(w, b, a) && edge_cut(w, e, b) &&
             edge_cut(w, a, e);
    }
    if (n == 0u || nrem + n >= nt) return 0u;
    for (uint32_t t = 0u; t < nt; t++) {
        const uint8_t a = c->tr[t][0], b = c->tr[t][1], e = c->tr[t][2];
        if (!w->out[t] && edge_cut(w, b, a) && edge_cut(w, e, b) &&
            edge_cut(w, a, e))
            w->out[t] = 1u;
    }
    return n;
}

// Clips by n . x <= d. A vertex is cut when it lies beyond the plane by more
// than VOR_CUT_REL |n| R, so planes that only graze the cell leave it. When
// rounding leaves the cut vertices without a single boundary loop, kept
// vertices walled in by cut ones are cut too; failing that, the cut is
// retried with the tolerance raised VOR_CUT_STEP-fold, at most
// VOR_CUT_RETRIES times, so only vertices clearly beyond the plane go.
static int cell_clip(vor_cell *c, vor_ws *w, float nx, float ny, float nz,
                     float d, uint32_t id)
{
    const uint32_t nt = c->nt;
    float tol = VOR_CUT_REL * sqrtf((nx * nx + ny * ny + nz * nz) * c->r2);
    uint32_t nrem, nb;
    uint8_t start = 0xFFu;
    for (uint32_t tries = 0u;; tries++) {
        const float lim = d + tol;
        nrem = 0u;
        for (uint32_t t = 0u; t < nt; t++) {
            const float s = nx * c->vx[t] + ny * c->vy[t] + nz * c->vz[t];
            const uint8_t o = s > lim ? 1u : 0u;
            w->out[t] = o;
            nrem += o;
        }
        if (nrem == 0u) return CLIP_NONE;
        if (nrem == nt) {
            c->nt = 0u;
            return CLIP_EMPTY;
        }
        if (c->np == VC_P && !cell_compact(c, w)) return CLIP_FAIL;
        nb = clip_boundary(c, w, &start);
        if (nb == 0u) {
            const uint32_t isl = clip_islands(c, w, nrem);
            if (isl != 0u) {
                nrem += isl;
                nb = clip_boundary(c, w, &start);
            }
        }
        if (nb != 0u) break;
        if (tries == VOR_CUT_RETRIES) return CLIP_FAIL;
        tol *= VOR_CUT_STEP;
    }
    if (nt - nrem + nb > VC_T) return CLIP_FAIL;
    const uint32_t k = c->np++;
    c->pn[k][0] = nx;
    c->pn[k][1] = ny;
    c->pn[k][2] = nz;
    c->pn[k][3] = d;
    c->pid[k] = id;
    uint32_t m = 0u;
    for (uint32_t t = 0u; t < nt; t++) {
        if (w->out[t]) continue;
        if (m != t) {
            memcpy(c->tr[m], c->tr[t], 4u);
            c->vx[m] = c->vx[t];
            c->vy[m] = c->vy[t];
            c->vz[m] = c->vz[t];
        }
        m++;
    }
    uint8_t x = start;
    do {
        const uint8_t y = w->nxt[x];
        c->tr[m][0] = x;
        c->tr[m][1] = y;
        c->tr[m][2] = (uint8_t)k;
        c->tr[m][3] = 0u;
        plane_vertex(c->pn[x], c->pn[y], c->pn[k], &c->vx[m], &c->vy[m],
                     &c->vz[m]);
        if (!fin(c->vx[m]) || !fin(c->vy[m]) || !fin(c->vz[m])) {
            return CLIP_FAIL;
        }
        m++;
        x = y;
    } while (x != start);
    c->nt = m;
    cell_r2(c);
    return CLIP_CUT;
}

// Whether a site d away can no longer cut a cell of radius R. The largest
// vertex distance along the site's own direction is at most R |t|, so the
// site leaves every vertex on its own side of the bisector once
// d^2 - 2 R d + psi_i - max_j psi_j >= 0 with d >= R.
static inline int stop_at_r(float d, float R, float dpsi)
{
    if (!(d >= R)) return 0;
    return d * (d - 2.0f * R) + dpsi >= 0.0f;
}

// The radial form, kept exactly as it was: a cell that is not confined to a
// slab goes through this one and must compile to the same work it always did.
static inline int stop_at(float d, float r2, float dpsi)
{
    return stop_at_r(d, sqrtf(r2) * VOR_STOP_MARGIN, dpsi);
}

// The largest distance from the site at which a further site can still cut
// the cell, as its radius, for stop_at. The radius sqrt(r2) bounds the whole
// cell, which is exact for a cell wide in every direction. A site at t cuts
// only when some vertex v of the cell has v.t > d, and v.t <= sum_a m_a |t_a|
// with m the cell's own extent along each axis, so bounding |t_a| by the site
// set's reach Tg_a along the axes it is confined to and by |t| on the axes
// that are free bounds that sum in terms of |t| alone: with A the residual
// axes, f the largest extent of the free ones and nf their count,
//   sum_a m_a |t_a| <= sqrt(nf) f |t| + sum_{a in A} m_a Tg_a.
// Solving |t|^2 - 2 R |t| + dpsi >= 2 sum for R gives the radius below, so
// stop_at's own test stays the test. All eight splits of the axes are tried
// and the smallest radius wins: every axis free is the radius above, and one
// axis residual is the flat case. A cell left tall and thin by a site set
// confined to a slab keeps a radius of half the slab for a long while, and
// that radius alone would scan every site for every cell there.
//
// This bound carries a wider margin than the radius does, because it is built
// out of extents rather than one maximum, and because the clip keeps a vertex
// that lies within VOR_CUT_REL |n| R of the plane: a bound a hair short would
// turn a clip that changes nothing into one that moves a vertex.
static inline float cut_radius(const vor_ctx *X, const vor_cell *c,
                               const float Tg[3], float dpsi)
{
    float R = sqrtf(c->r2) * VOR_STOP_MARGIN;
    if (!X->axial) return R;
    for (uint32_t res = 0u; res < 8u; res++) {
        float f = 0.0f, s = 0.0f, nf = 0.0f;
        for (int a = 0; a < 3; a++) {
            if (res & (1u << a)) {
                s += c->m[a] * Tg[a];
            } else {
                f = c->m[a] > f ? c->m[a] : f;
                nf += 1.0f;
            }
        }
        const float nfs = nf < 1.5f ? nf : (nf < 2.5f ? VOR_SQRT2 : VOR_SQRT3);
        const float rb =
            (nfs * f + sqrtf(nf * f * f + 2.0f * s - dpsi)) * VOR_REACH_MARGIN;
        R = rb < R ? rb : R;
    }
    return R;
}

// Distance from p to the outside of the block of cells within Chebyshev
// distance r - 1 of c. Returns 0 when, bounded, no cell lies outside it.
static int ring_bound(const vor_ctx *X, const uint32_t *c, const float *p,
                      uint32_t r, float *dmin)
{
    const vor_grid *G = X->G;
    float m = INFINITY;
    int any = 0;
    for (int a = 0; a < 3; a++) {
        const int64_t lo = (int64_t)c[a] - (int64_t)r + 1;
        const int64_t hi = (int64_t)c[a] + (int64_t)r;
        const float slack = VOR_BOX_SLACK * G->h[a];
        if (X->periodic || lo > 0) {
            const float d = p[a] - (float)lo * G->h[a] - slack;
            m = d < m ? d : m;
            any = 1;
        }
        if (X->periodic || hi < (int64_t)G->g[a]) {
            const float d = (float)hi * G->h[a] - p[a] - slack;
            m = d < m ? d : m;
            any = 1;
        }
    }
    *dmin = m > 0.0f ? m : 0.0f;
    return any;
}

static inline int64_t floor_div(int64_t a, int64_t b)
{
    const int64_t q = a / b;
    return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q;
}

#define VOR_BATCH 128u

// Candidates of one batch of grid cells, nearest first.
typedef struct vor_cand {
    float nx, ny, nz, d2;
    float w;
    uint32_t j;
} vor_cand;

// Gathers the sites of one neighbour cell of the grid, through the periodic
// image shift when the offset wraps, unless the cell lies beyond reach of a
// cell whose largest squared vertex distance is r2. Returns CLIP_EMPTY when a
// coincident site takes the whole cell.
static int gather_cell(const vor_ctx *X, uint32_t i, const float *p, float wi,
                       const uint32_t *c, int ox, int oy, int oz, float r2,
                       vor_cand *cand, uint32_t *nc, uint32_t cap,
                       uint32_t *k_resume)
{
    const vor_grid *G = X->G;
    const int o[3] = {ox, oy, oz};
    uint32_t q[3];
    float sh[3];
    float dist2 = 0.0f;
    for (int a = 0; a < 3; a++) {
        const int64_t cc = (int64_t)c[a] + o[a];
        int64_t s = 0;
        if (X->periodic) {
            s = floor_div(cc, (int64_t)G->g[a]);
        } else if (cc < 0 || cc >= (int64_t)G->g[a]) {
            return CLIP_NONE;
        }
        q[a] = (uint32_t)(cc - s * (int64_t)G->g[a]);
        sh[a] = (float)s * X->L[a];
        const float slack = VOR_BOX_SLACK * G->h[a];
        const float lo = (float)q[a] * G->h[a] + sh[a] - slack;
        const float hi = (float)(q[a] + 1u) * G->h[a] + sh[a] + slack;
        const float d = p[a] < lo ? lo - p[a] : (p[a] > hi ? p[a] - hi : 0.0f);
        dist2 += d * d;
    }
    if ((ox != 0 || oy != 0 || oz != 0) &&
        stop_at(sqrtf(dist2), r2, wi - X->psi_max)) {
        return CLIP_NONE;
    }
    const uint32_t cid = (q[2] * G->g[1] + q[1]) * G->g[0] + q[0];
    for (uint32_t k = G->start[cid] + *k_resume; k < G->start[cid + 1u]; k++) {
        if (*nc == cap) {
            *k_resume = k - G->start[cid];
            return CLIP_CUT;
        }
        const uint32_t j = G->order[k];
        if (j == i) continue;
        const float *s = G->pos + 4u * k;
        const float nx = (s[0] - p[0]) + sh[0];
        const float ny = (s[1] - p[1]) + sh[1];
        const float nz = (s[2] - p[2]) + sh[2];
        const float nn = nx * nx + ny * ny + nz * nz;
        if (nn == 0.0f) {
            const float dw = wi - s[3];
            if (dw < 0.0f || (dw == 0.0f && j < i)) return CLIP_EMPTY;
            continue;
        }
        vor_cand *e = &cand[(*nc)++];
        e->nx = nx;
        e->ny = ny;
        e->nz = nz;
        e->d2 = nn;
        e->w = s[3];
        e->j = j;
    }
    *k_resume = 0u;
    return CLIP_NONE;
}

// Sorts the batch by distance and clips by each candidate in turn.
static int clip_batch(const vor_ctx *X, float wi, vor_cand *cand, uint32_t nc,
                      vor_cell *cl, vor_ws *w, const float Tg[3])
{
    for (uint32_t a = 1u; a < nc; a++) {
        const vor_cand e = cand[a];
        uint32_t b = a;
        while (b > 0u && cand[b - 1u].d2 > e.d2) {
            cand[b] = cand[b - 1u];
            b--;
        }
        cand[b] = e;
    }
    const float dpsi = wi - X->psi_max;
    float R = cut_radius(X, cl, Tg, dpsi);
    for (uint32_t a = 0u; a < nc; a++) {
        const vor_cand *e = &cand[a];
        // A cell not confined to a slab reads its plain radius once per
        // candidate, as it always did; only the per-axis radius needs the
        // extent tracking, and it is refreshed on a cut instead.
        const float dr = sqrtf(e->d2);
        if (X->axial ? stop_at_r(dr, R, dpsi) : stop_at(dr, cl->r2, dpsi)) {
            break;
        }
        const float d = 0.5f * (e->d2 + (wi - e->w));
        if (d > 0.0f && d * d >= e->d2 * cl->r2) continue;
        const int r = cell_clip(cl, w, e->nx, e->ny, e->nz, d, e->j);
        if (r == CLIP_EMPTY || r == CLIP_FAIL) return r;
        if (r == CLIP_CUT && X->axial) R = cut_radius(X, cl, Tg, dpsi);
    }
    return CLIP_NONE;
}

// Builds the cell of site i. Rings 0 and 1 form the first batch, then one
// batch per ring until the ring bound passes the stop test.
static int cell_build(const vor_ctx *X, uint32_t i, vor_cell *cl, vor_ws *w)
{
    const vor_grid *G = X->G;
    const float p[3] = {X->sites[3u * i], X->sites[3u * i + 1u],
                        X->sites[3u * i + 2u]};
    const float wi = X->weights != NULL ? X->weights[i] : 0.0f;
    const float dpsi = wi - X->psi_max;
    // How far a site can sit from p along each axis. Only the per-axis bound
    // uses it; on a site set confined to a slab it is what makes a tall thin
    // cell stop scanning the sites across the slab.
    float Tg[3] = {0.0f, 0.0f, 0.0f};
    if (X->axial) {
        for (int a = 0; a < 3; a++) {
            const float lo = p[a] - G->lo[a], hi = G->hi[a] - p[a];
            Tg[a] = fabsf(lo) > fabsf(hi) ? fabsf(lo) : fabsf(hi);
        }
    }
    vor_cand cand[VOR_BATCH];
    cell_init(cl, p, X->L, X->periodic, X->axial);
    float rad = cut_radius(X, cl, Tg, dpsi);
    uint32_t c[3];
    for (int a = 0; a < 3; a++) c[a] = cell_of(p[a], G->inv[a], G->g[a]);
    for (uint32_t r = 1u;; r++) {
        if (r > 1u) {
            if (!isfinite(cl->r2) || r > VOR_MAX_RING) return CLIP_FAIL;
            float dmin;
            if (!ring_bound(X, c, p, r, &dmin)) break;
            if (X->axial ? stop_at_r(dmin, rad, dpsi)
                         : stop_at(dmin, cl->r2, dpsi)) {
                break;
            }
        }
        uint32_t nc = 0u;
        const int R = (int)r;
        const uint32_t k0 = r == 1u ? 0u : 27u, k1 = r == 1u ? 27u : 125u;
        const int so = 2 * R + 1, si = 2 * R - 1;
        const uint32_t cells =
            r <= 2u ? k1 - k0 : (uint32_t)(so * so * so - si * si * si);
        for (uint32_t e = 0u; e < cells; e++) {
            int ox, oy, oz;
            if (r <= 2u) {
                ox = X->ring[k0 + e][0];
                oy = X->ring[k0 + e][1];
                oz = X->ring[k0 + e][2];
            } else {
                // e-th offset of Chebyshev ring R in z, y, x order.
                const uint32_t side = (uint32_t)(2 * R + 1);
                const uint32_t face = side * side;
                if (e < face) {
                    oz = -R;
                    oy = (int)(e / side) - R;
                    ox = (int)(e % side) - R;
                } else if (e >= cells - face) {
                    const uint32_t f = e - (cells - face);
                    oz = R;
                    oy = (int)(f / side) - R;
                    ox = (int)(f % side) - R;
                } else {
                    const uint32_t f = e - face;
                    const uint32_t per = 4u * (uint32_t)(2 * R);
                    oz = (int)(f / per) - R + 1;
                    const uint32_t g = f % per;
                    const uint32_t side2 = (uint32_t)(2 * R);
                    if (g < side2) {
                        oy = -R;
                        ox = (int)g - R;
                    } else if (g < 2u * side2) {
                        ox = R;
                        oy = (int)(g - side2) - R;
                    } else if (g < 3u * side2) {
                        oy = R;
                        ox = R - (int)(g - 2u * side2);
                    } else {
                        ox = -R;
                        oy = R - (int)(g - 3u * side2);
                    }
                }
            }
            uint32_t resume = 0u;
            for (;;) {
                // Gathering keeps the radial radius, not the per-axis one: it
                // decides which candidates a grid cell contributes, so a
                // tighter value there would reorder the clips of a cell that
                // the per-axis bound reaches anyway, and the cell is not
                // invariant under that reordering (a near-coincident pair of
                // sites is cut in one order and kept as a sliver in the other).
                const int st = gather_cell(X, i, p, wi, c, ox, oy, oz, cl->r2,
                                           cand, &nc, VOR_BATCH, &resume);
                if (st == CLIP_EMPTY) {
                    cl->nt = 0u;
                    return CLIP_EMPTY;
                }
                if (st != CLIP_CUT) break;
                const int cs = clip_batch(X, wi, cand, nc, cl, w, Tg);
                nc = 0u;
                if (cs == CLIP_EMPTY || cs == CLIP_FAIL) return cs;
                rad = cut_radius(X, cl, Tg, dpsi);
            }
        }
        const int cs = clip_batch(X, wi, cand, nc, cl, w, Tg);
        if (cs == CLIP_EMPTY || cs == CLIP_FAIL) return cs;
        rad = cut_radius(X, cl, Tg, dpsi);
    }
    return cl->nt > 0u ? CLIP_CUT : CLIP_EMPTY;
}

// ---------------------------------------------------------------------------
// Faces, integrals and counts of a finished cell
// ---------------------------------------------------------------------------

typedef struct vor_res {
    double vol, cx, cy, cz, area, mom;
    uint32_t nv, ne, nf, nn;
    int euler_bad;
} vor_res;

static uint8_t uf_find(uint8_t *par, uint8_t a)
{
    while (par[a] != a) {
        par[a] = par[par[a]];
        a = par[a];
    }
    return a;
}

// Returns F_RG when the neighbour table overflows or the faces do not close.
static uint32_t cell_finish(const vor_cell *c, vor_ws *w, vor_res *res,
                            uint32_t *nbr, float *na, float *nh,
                            uint32_t max_nbr, int want_table)
{
    memset(res, 0, sizeof *res);
    const uint32_t nt = c->nt, np = c->np;
    if (nt == 0u) return 0u;
    memset(w->fstart, 0, (np + 1u) * sizeof(uint16_t));
    for (uint32_t t = 0u; t < nt; t++) {
        for (int k = 0; k < 3; k++) w->fstart[c->tr[t][k] + 1u]++;
    }
    for (uint32_t f = 0u; f < np; f++) {
        w->fstart[f + 1u] = (uint16_t)(w->fstart[f + 1u] + w->fstart[f]);
        w->ffill[f] = 0u;
    }
    for (uint32_t t = 0u; t < nt; t++) {
        for (int k = 0; k < 3; k++) {
            const uint8_t a = c->tr[t][k];
            const uint32_t s = w->fstart[a] + w->ffill[a]++;
            w->fu[s] = c->tr[t][(k + 1) % 3];
            w->fw[s] = c->tr[t][(k + 2) % 3];
            w->ft[s] = (uint8_t)t;
        }
    }
    const float tol2 = c->r2 * (VOR_MERGE_REL * VOR_MERGE_REL);
    for (uint32_t t = 0u; t < nt; t++) w->parent[t] = (uint8_t)t;
    int merged = 0;
    // Chain each face's vertices: after (f, u, w) comes (f, w, .).
    for (uint32_t f = 0u; f < np; f++) {
        const uint32_t s0 = w->fstart[f], m = w->fstart[f + 1u] - s0;
        if (m == 0u) continue;
        if (m < 3u) return F_RG;
        for (uint32_t s = s0; s < s0 + m; s++) w->slot_of[w->fu[s]] = (uint16_t)s;
        uint32_t s = s0;
        for (uint32_t k = 0u; k < m; k++) {
            w->fseq[s0 + k] = w->ft[s];
            const uint32_t nx = w->slot_of[w->fw[s]];
            if (nx < s0 || nx >= s0 + m || w->fu[nx] != w->fw[s]) return F_RG;
            s = nx;
        }
        if (s != s0) return F_RG;
        for (uint32_t k = 0u; k < m; k++) {
            const uint8_t a = w->fseq[s0 + k], b = w->fseq[s0 + (k + 1u) % m];
            const float dx = c->vx[a] - c->vx[b], dy = c->vy[a] - c->vy[b],
                        dz = c->vz[a] - c->vz[b];
            if (dx * dx + dy * dy + dz * dz <= tol2) {
                const uint8_t ra = uf_find(w->parent, a),
                              rb = uf_find(w->parent, b);
                if (ra != rb) w->parent[ra > rb ? ra : rb] = ra < rb ? ra : rb;
                merged = 1;
            }
        }
    }
    uint32_t nf = 0u, trans_sum = 0u, nn = 0u;
    memset(w->live, 0, nt);
    double vol6 = 0.0, cx = 0.0, cy = 0.0, cz = 0.0, mom = 0.0, area = 0.0;
    for (uint32_t f = 0u; f < np; f++) {
        const uint32_t s0 = w->fstart[f], m = w->fstart[f + 1u] - s0;
        if (m == 0u) continue;
        const uint8_t t0 = w->fseq[s0];
        const double ax = c->vx[t0], ay = c->vy[t0], az = c->vz[t0];
        double sx = 0.0, sy = 0.0, sz = 0.0;
        for (uint32_t k = 1u; k + 1u < m; k++) {
            const uint8_t tb = w->fseq[s0 + k], tc = w->fseq[s0 + k + 1u];
            const double bx = c->vx[tb], by = c->vy[tb], bz = c->vz[tb];
            const double qx = c->vx[tc], qy = c->vy[tc], qz = c->vz[tc];
            const double ux = bx - ax, uy = by - ay, uz = bz - az;
            const double vx = qx - ax, vy = qy - ay, vz = qz - az;
            sx += uy * vz - uz * vy;
            sy += uz * vx - ux * vz;
            sz += ux * vy - uy * vx;
            const double v6 = ax * (by * qz - bz * qy) + ay * (bz * qx - bx * qz) +
                              az * (bx * qy - by * qx);
            vol6 += v6;
            cx += v6 * (ax + bx + qx);
            cy += v6 * (ay + by + qy);
            cz += v6 * (az + bz + qz);
            mom += v6 * (ax * ax + ay * ay + az * az + bx * bx + by * by +
                         bz * bz + qx * qx + qy * qy + qz * qz + ax * bx +
                         ay * by + az * bz + bx * qx + by * qy + bz * qz +
                         qx * ax + qy * ay + qz * az);
        }
        const double fa = 0.5 * sqrt(sx * sx + sy * sy + sz * sz);
        area += fa;
        uint32_t trans = m;
        if (merged) {
            trans = 0u;
            for (uint32_t k = 0u; k < m; k++) {
                const uint8_t ra = uf_find(w->parent, w->fseq[s0 + k]);
                const uint8_t rb = uf_find(w->parent, w->fseq[s0 + (k + 1u) % m]);
                trans += ra != rb ? 1u : 0u;
            }
        }
        if (trans < 3u) continue;
        nf++;
        trans_sum += trans;
        for (uint32_t k = 0u; k < m; k++) {
            w->live[uf_find(w->parent, w->fseq[s0 + k])] = 1u;
        }
        if (c->pid[f] == BM_VORONOI_NONE) continue;
        if (want_table && nn < max_nbr) {
            const float *pl = c->pn[f];
            const double len = sqrt((double)pl[0] * pl[0] + (double)pl[1] * pl[1] +
                                    (double)pl[2] * pl[2]);
            uint32_t j = nn;
            while (j > 0u && nbr[j - 1u] > c->pid[f]) {
                nbr[j] = nbr[j - 1u];
                if (na != NULL) na[j] = na[j - 1u];
                if (nh != NULL) nh[j] = nh[j - 1u];
                j--;
            }
            nbr[j] = c->pid[f];
            if (na != NULL) na[j] = (float)fa;
            if (nh != NULL) nh[j] = (float)(fa / (2.0 * len));
        }
        nn++;
    }
    if (!isfinite(vol6)) return F_NF;
    // A sliver whose float volume is zero or negative is an empty cell.
    if (!((float)(vol6 / 6.0) > 0.0f)) {
        for (uint32_t k = 0u; want_table && k < nn && k < max_nbr; k++) {
            nbr[k] = BM_VORONOI_NONE;
            if (na != NULL) na[k] = 0.0f;
            if (nh != NULL) nh[k] = 0.0f;
        }
        return 0u;
    }
    if (want_table && nn > max_nbr) return F_RG;
    uint32_t nv = 0u;
    for (uint32_t t = 0u; t < nt; t++) nv += w->live[t];
    res->vol = vol6 / 6.0;
    if (vol6 > 0.0) {
        res->cx = cx / (4.0 * vol6);
        res->cy = cy / (4.0 * vol6);
        res->cz = cz / (4.0 * vol6);
    }
    res->mom = mom / 60.0;
    res->area = area;
    res->nv = nv;
    res->ne = trans_sum / 2u;
    res->nf = nf;
    res->nn = nn;
    res->euler_bad = (trans_sum & 1u) != 0u ||
                     (int64_t)nv - (int64_t)res->ne + (int64_t)nf != 2;
    return 0u;
}

// ---------------------------------------------------------------------------
// Cells over a site range
// ---------------------------------------------------------------------------

typedef struct vor_outs {
    float *volume;
    float *centroid;
    float *cen_local;
    float *area;
    float *moment;
    uint32_t *topo;
    uint32_t *nbr;
    float *nbr_area;
    float *nbr_hess;
    uint32_t max_nbr;
} vor_outs;

typedef struct vor_part {
    double t[8];
    uint32_t flags;
} vor_part;

typedef struct vor_job {
    const vor_ctx *X;
    const vor_outs *O;
    uint32_t i0, i1;
    _Atomic uint32_t next;
    uint32_t nchunk;
    vor_part *parts;
    _Atomic uint32_t flags;
} vor_job;

// Totals of the stored (float) values, as the GPU forms them.
static void part_add(vor_part *pt, const vor_res *r, int nonempty)
{
    const double vol = (double)(float)r->vol;
    pt->t[0] += vol;
    pt->t[1] += (double)(float)r->area;
    pt->t[2] += (double)(float)r->mom;
    if (vol < pt->t[3]) pt->t[3] = vol;
    if (vol > pt->t[4]) pt->t[4] = vol;
    pt->t[5] += (double)r->nf;
    if ((double)r->nf > pt->t[6]) pt->t[6] = (double)r->nf;
    if (nonempty && r->euler_bad) pt->t[7] += 1.0;
}

static uint32_t store_cell(const vor_ctx *X, const vor_outs *O, uint32_t i,
                           const vor_res *r)
{
    const float vol = (float)r->vol;
    const float cl[3] = {(float)r->cx, (float)r->cy, (float)r->cz};
    const float area = (float)r->area, mom = (float)r->mom;
    uint32_t f = 0u;
    if (!fin(vol) || !fin(cl[0]) || !fin(cl[1]) || !fin(cl[2]) ||
        !fin(area) || !fin(mom)) {
        f |= F_NF;
    }
    O->volume[i] = vol;
    if (O->cen_local != NULL) {
        for (int a = 0; a < 3; a++) O->cen_local[3u * i + (uint32_t)a] = cl[a];
    }
    if (O->centroid != NULL) {
        for (int a = 0; a < 3; a++) {
            float v = X->sites[3u * i + (uint32_t)a] + cl[a];
            if (X->periodic) {
                v -= X->L[a] * floorf(v / X->L[a]);
                if (!(v < X->L[a])) v = 0.0f;
            }
            O->centroid[3u * i + (uint32_t)a] = v;
        }
    }
    if (O->area != NULL) O->area[i] = area;
    if (O->moment != NULL) O->moment[i] = mom;
    if (O->topo != NULL) {
        O->topo[4u * i] = r->nv;
        O->topo[4u * i + 1u] = r->ne;
        O->topo[4u * i + 2u] = r->nf;
        O->topo[4u * i + 3u] = r->nn;
    }
    return f;
}

static __attribute__((noinline)) void cells_part(void *arg, uint32_t tid)
{
    (void)tid;
    vor_job *J = (vor_job *)arg;
    const vor_ctx *X = J->X;
    const vor_outs *O = J->O;
    const uint32_t n = X->n, mx = O->max_nbr;
    vor_cell cl;
    vor_ws w;
    uint32_t flags = 0u;
    for (;;) {
        const uint32_t ch = atomic_fetch_add_explicit(&J->next, 1u,
                                                      memory_order_relaxed);
        if (ch >= J->nchunk || (atomic_load_explicit(&J->flags,
                                                     memory_order_relaxed) &
                                F_NF)) {
            break;
        }
        vor_part *pt = J->parts != NULL ? &J->parts[ch] : NULL;
        if (pt != NULL) {
            memset(pt, 0, sizeof *pt);
            pt->t[3] = INFINITY;
            pt->t[4] = -INFINITY;
        }
        const uint32_t k1 = (ch + 1u) * VOR_CHUNK < n ? (ch + 1u) * VOR_CHUNK : n;
        for (uint32_t k = ch * VOR_CHUNK; k < k1; k++) {
            const uint32_t i = X->G->order[k];
            if (i < J->i0 || i >= J->i1) continue;
            const int st = cell_build(X, i, &cl, &w);
            vor_res r;
            uint32_t *nb = NULL;
            float *na = NULL, *nh = NULL;
            if (mx > 0u && O->nbr != NULL) {
                nb = O->nbr + (size_t)i * mx;
                for (uint32_t e = 0u; e < mx; e++) nb[e] = BM_VORONOI_NONE;
            }
            if (mx > 0u && O->nbr_area != NULL) {
                na = O->nbr_area + (size_t)i * mx;
                memset(na, 0, mx * sizeof(float));
            }
            if (mx > 0u && O->nbr_hess != NULL) {
                nh = O->nbr_hess + (size_t)i * mx;
                memset(nh, 0, mx * sizeof(float));
            }
            uint32_t tmp_nb[BM_VORONOI_MAX_NBR];
            uint32_t f = 0u;
            if (st == CLIP_FAIL) {
                f = F_RG;
                memset(&r, 0, sizeof r);
            } else {
                const int want = mx > 0u && (nb != NULL || na != NULL || nh != NULL);
                f = cell_finish(&cl, &w, &r, nb != NULL ? nb : tmp_nb, na, nh,
                                mx, want);
            }
            f |= store_cell(X, O, i, &r);
            flags |= f;
            if (pt != NULL) part_add(pt, &r, cl.nt > 0u);
        }
        if (pt != NULL) pt->flags = flags;
    }
    if (flags != 0u) {
        atomic_fetch_or_explicit(&J->flags, flags, memory_order_relaxed);
    }
}

// Cells of sites [i0, i1) on the CPU threads; totals (optional) gets the
// sums bm_voronoi_info describes, deterministic for a given input.
static uint32_t cells_run(const vor_ctx *X, const vor_outs *O, uint32_t i0,
                          uint32_t i1, uint32_t threads, double *totals)
{
    vor_job J;
    memset(&J, 0, sizeof J);
    J.X = X;
    J.O = O;
    J.i0 = i0;
    J.i1 = i1;
    J.nchunk = (X->n + VOR_CHUNK - 1u) / VOR_CHUNK;
    atomic_init(&J.next, 0u);
    atomic_init(&J.flags, 0u);
    if (totals != NULL) {
        J.parts = (vor_part *)calloc(J.nchunk > 0u ? J.nchunk : 1u, sizeof(vor_part));
        if (J.parts == NULL) return F_RG | 0x100u;
    }
    const uint32_t nt = vor_threads(threads, (uint64_t)(i1 - i0), VOR_MIN_PER_THREAD);
    vor_run(cells_part, &J, nt);
    const uint32_t flags = atomic_load(&J.flags);
    if (totals != NULL) {
        double t[8] = {0.0, 0.0, 0.0, INFINITY, -INFINITY, 0.0, 0.0, 0.0};
        for (uint32_t ch = 0u; ch < J.nchunk; ch++) {
            const vor_part *pt = &J.parts[ch];
            t[0] += pt->t[0];
            t[1] += pt->t[1];
            t[2] += pt->t[2];
            if (pt->t[3] < t[3]) t[3] = pt->t[3];
            if (pt->t[4] > t[4]) t[4] = pt->t[4];
            t[5] += pt->t[5];
            if (pt->t[6] > t[6]) t[6] = pt->t[6];
            t[7] += pt->t[7];
        }
        if (i1 <= i0) t[3] = t[4] = 0.0;
        memcpy(totals, t, sizeof t);
        free(J.parts);
    }
    return flags;
}

static void ctx_init(vor_ctx *X, uint32_t n, const float *sites,
                     const float *weights, const float *L, uint32_t flags,
                     const vor_grid *G)
{
    memset(X, 0, sizeof *X);
    X->n = n;
    X->sites = sites;
    X->weights = weights;
    for (int a = 0; a < 3; a++) X->L[a] = L[a];
    X->periodic = (flags & BM_VORONOI_FLAG_PERIODIC) != 0u;
    // A set of sites confined to a slab leaves cells that are tall and thin
    // across it, where the radius bound stops pruning; only then is the
    // per-axis bound worth the extents it has to track.
    if (!X->periodic && n > 0u) {
        for (int a = 0; a < 3; a++) {
            if (4.0f * (G->hi[a] - G->lo[a]) < X->L[a]) X->axial = 1;
        }
    }
    float m = 0.0f;
    if (weights != NULL && n > 0u) {
        m = weights[0];
        for (uint32_t i = 1u; i < n; i++) m = weights[i] > m ? weights[i] : m;
    }
    X->psi_max = m;
    X->G = G;
    bm_voronoi_ring_table(&X->ring[0][0]);
}

static bm_status cells_api(uint32_t n, const float *sites, const float *weights,
                           const bm_voronoi_cells_out *out,
                           const bm_voronoi_params *p, bm_voronoi_info *info,
                           uint32_t i0, uint32_t i1, double *totals_out)
{
    vor_grid G;
    if (!grid_build(&G, n, sites, weights, p->length)) return BM_ERR_MEMORY;
    vor_ctx X;
    ctx_init(&X, n, sites, weights, p->length, p->flags, &G);
    vor_outs O;
    memset(&O, 0, sizeof O);
    O.volume = out->volume;
    O.centroid = out->centroid;
    O.area = out->area;
    O.moment = out->moment;
    O.topo = out->topo;
    O.nbr = out->nbr;
    O.nbr_area = out->nbr_area;
    O.nbr_hess = out->nbr_hess;
    O.max_nbr = p->max_nbr;
    double t[8];
    const int want = info != NULL || totals_out != NULL;
    const uint32_t f = cells_run(&X, &O, i0, i1, p->threads, want ? t : NULL);
    grid_free(&G);
    if (f & 0x100u) return BM_ERR_MEMORY;
    if (totals_out != NULL) memcpy(totals_out, t, sizeof t);
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = i1 - i0;
        uint32_t empty = 0u;
        for (uint32_t i = i0; i < i1; i++) empty += out->volume[i] == 0.0f;
        info->events = empty;
        memcpy(info->totals, t, sizeof t);
    }
    return flag_status(f);
}

static bm_status cells_out_check(uint32_t n, const float *sites,
                                 const float *weights,
                                 const bm_voronoi_cells_out *out,
                                 const bm_voronoi_params *p)
{
    if (out == NULL || sites == NULL || out->volume == NULL) return BM_ERR_ARG;
    if (p->max_nbr == 0u &&
        (out->nbr != NULL || out->nbr_area != NULL || out->nbr_hess != NULL)) {
        return BM_ERR_ARG;
    }
    const size_t mx = p->max_nbr;
    const void *outs[8] = {out->volume, out->centroid, out->area, out->moment,
                           out->topo, out->nbr, out->nbr_area, out->nbr_hess};
    const size_t ol[8] = {(size_t)n * 4u, (size_t)n * 12u, (size_t)n * 4u,
                          (size_t)n * 4u, (size_t)n * 16u, (size_t)n * mx * 4u,
                          (size_t)n * mx * 4u, (size_t)n * mx * 4u};
    for (int a = 0; a < 8; a++) {
        if (ranges_overlap(outs[a], ol[a], sites, (size_t)n * 12u) ||
            ranges_overlap(outs[a], ol[a], weights, (size_t)n * 4u)) {
            return BM_ERR_ARG;
        }
        for (int b = a + 1; b < 8; b++) {
            if (ranges_overlap(outs[a], ol[a], outs[b], ol[b])) return BM_ERR_ARG;
        }
    }
    return BM_OK;
}

static bm_status cells_entry(uint32_t n, const float *sites,
                             const float *weights,
                             const bm_voronoi_cells_out *out,
                             const bm_voronoi_params *p, bm_voronoi_info *info)
{
    CHK(bm_voronoi_params_check(p));
    if (n < 1u || n > BM_VORONOI_MAX_SITES) return BM_ERR_RANGE;
    CHK(cells_out_check(n, sites, weights, out, p));
    uint32_t f = bm_voronoi_sites_flags(n, sites, p->length);
    if (weights != NULL && !(f & F_NF)) {
        f |= bm_voronoi_weights_flags(n, weights, p->length);
    }
    if (f != 0u) return flag_status(f);
    return cells_api(n, sites, weights, out, p, info, 0u, n, NULL);
}

bm_status bm_cpu_voronoi_power3d_f32(uint32_t n, const float *sites,
                                     const float *weights,
                                     const bm_voronoi_cells_out *out,
                                     const bm_voronoi_params *p,
                                     bm_voronoi_info *info)
{
    if (weights == NULL) return BM_ERR_ARG;
    return cells_entry(n, sites, weights, out, p, info);
}

bm_status bm_cpu_voronoi_cells3d_f32(uint32_t n, const float *sites,
                                     const bm_voronoi_cells_out *out,
                                     const bm_voronoi_params *p,
                                     bm_voronoi_info *info)
{
    return cells_entry(n, sites, NULL, out, p, info);
}

// HETERO: the cells of sites [i0, i1) after the caller validated the inputs.
// totals (optional, 8 doubles) receives this range's sums.
VOR_HIDDEN uint32_t bm_voronoi_cpu_cells_range(
    uint32_t n, const float *sites, const float *weights,
    const bm_voronoi_cells_out *out, const bm_voronoi_params *p, uint32_t i0,
    uint32_t i1, double *totals)
{
    if (i1 <= i0) {
        if (totals != NULL) memset(totals, 0, 8u * sizeof(double));
        return 0u;
    }
    const bm_status st = cells_api(n, sites, weights, out, p, NULL, i0, i1, totals);
    if (st == BM_ERR_MEMORY) return F_RG | 0x100u;
    return st == BM_ERR_NONFINITE ? F_NF : (st == BM_ERR_RANGE ? F_RG : 0u);
}

// ---------------------------------------------------------------------------
// 3. Centroidal Voronoi tessellation
// ---------------------------------------------------------------------------

static float wrap_or_clamp(float v, float L, int periodic)
{
    if (periodic) {
        v -= L * floorf(v / L);
        if (!(v < L) || v < 0.0f) v = 0.0f;
        return v;
    }
    return v < 0.0f ? 0.0f : (v > L ? L : v);
}

bm_status bm_cpu_voronoi_cvt3d_f32(uint32_t n, const float *sites,
                                   float *sites_out, float *volume,
                                   float *energy,
                                   const bm_voronoi_cvt_params *p,
                                   bm_voronoi_info *info)
{
    CHK(bm_voronoi_cvt_params_check(p));
    if (n < 1u || n > BM_VORONOI_MAX_SITES) return BM_ERR_RANGE;
    if (sites == NULL || sites_out == NULL || volume == NULL) return BM_ERR_ARG;
    const size_t sb = (size_t)n * 12u, vb = (size_t)n * 4u,
                 eb = (size_t)(p->n_iters + 1u) * 4u;
    if (ranges_overlap(sites_out, sb, sites, sb) ||
        ranges_overlap(volume, vb, sites, sb) ||
        ranges_overlap(volume, vb, sites_out, sb) ||
        ranges_overlap(energy, eb, sites, sb) ||
        ranges_overlap(energy, eb, sites_out, sb) ||
        ranges_overlap(energy, eb, volume, vb)) {
        return BM_ERR_ARG;
    }
    CHK(flag_status(bm_voronoi_sites_flags(n, sites, p->length)));
    float *cen = (float *)malloc(sb);
    float *mom = (float *)malloc(vb);
    if (cen == NULL || mom == NULL) {
        free(cen);
        free(mom);
        return BM_ERR_MEMORY;
    }
    memcpy(sites_out, sites, sb);
    const int periodic = (p->flags & BM_VORONOI_FLAG_PERIODIC) != 0u;
    vor_outs O;
    memset(&O, 0, sizeof O);
    O.volume = volume;
    O.cen_local = cen;
    O.moment = mom;
    bm_status st = BM_OK;
    double e0 = 0.0, elast = 0.0, rise = -INFINITY, vsum = 0.0;
    for (uint32_t k = 0u; k <= p->n_iters && st == BM_OK; k++) {
        vor_grid G;
        if (!grid_build(&G, n, sites_out, NULL, p->length)) {
            st = BM_ERR_MEMORY;
            break;
        }
        vor_ctx X;
        ctx_init(&X, n, sites_out, NULL, p->length, p->flags, &G);
        const uint32_t f = cells_run(&X, &O, 0u, n, p->threads, NULL);
        grid_free(&G);
        st = flag_status(f);
        if (st != BM_OK) break;
        double e = 0.0;
        for (uint32_t i = 0u; i < n; i++) e += (double)mom[i];
        if (energy != NULL) energy[k] = (float)e;
        if (k == 0u) e0 = e;
        if (k > 0u && e - elast > rise) rise = e - elast;
        elast = e;
        if (k == p->n_iters) break;
        for (uint32_t i = 0u; i < n; i++) {
            for (int a = 0; a < 3; a++) {
                const uint32_t q = 3u * i + (uint32_t)a;
                const float v = sites_out[q] + p->omega * cen[q];
                sites_out[q] = wrap_or_clamp(v, p->length[a], periodic);
            }
        }
    }
    if (st == BM_OK) {
        for (uint32_t i = 0u; i < n; i++) vsum += (double)volume[i];
    }
    free(cen);
    free(mom);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = n;
        info->iterations = p->n_iters;
        info->totals[0] = vsum;
        info->totals[1] = e0;
        info->totals[2] = elast;
        info->totals[3] = rise;
    }
    return st;
}

// ---------------------------------------------------------------------------
// 4. Semi-discrete optimal transport
// ---------------------------------------------------------------------------

typedef struct sdot_state {
    uint32_t n;
    const uint32_t *nbr;
    const float *hess;
    const double *diag;
} sdot_state;

static void sdot_matvec(const sdot_state *S, const double *x, double *y)
{
    const uint32_t K = BM_VORONOI_SDOT_NBR;
    for (uint32_t i = 0u; i < S->n; i++) {
        double s = 0.0;
        const uint32_t *nb = S->nbr + (size_t)i * K;
        const float *h = S->hess + (size_t)i * K;
        for (uint32_t e = 0u; e < K && nb[e] != BM_VORONOI_NONE; e++) {
            s += (double)h[e] * (x[i] - x[nb[e]]);
        }
        y[i] = s;
    }
}

static double dotd(const double *a, const double *b, uint32_t n)
{
    double s = 0.0;
    for (uint32_t i = 0u; i < n; i++) s += a[i] * b[i];
    return s;
}

static void center(double *x, uint32_t n)
{
    double m = 0.0;
    for (uint32_t i = 0u; i < n; i++) m += x[i];
    m /= (double)n;
    for (uint32_t i = 0u; i < n; i++) x[i] -= m;
}

// Volumes and the face table of the power cells of weights wf.
static uint32_t sdot_cells(vor_grid *G, uint32_t n, const float *sites,
                           const float *wf, const bm_voronoi_sdot_params *p,
                           float *vol, uint32_t *nbr, float *hess)
{
    grid_set_weights(G, n, wf);
    vor_ctx X;
    ctx_init(&X, n, sites, wf, p->length, p->flags, G);
    vor_outs O;
    memset(&O, 0, sizeof O);
    O.volume = vol;
    O.nbr = nbr;
    O.nbr_hess = hess;
    O.max_nbr = BM_VORONOI_SDOT_NBR;
    return cells_run(&X, &O, 0u, n, p->threads, NULL);
}

bm_status bm_cpu_voronoi_sdot3d_f32(uint32_t n, const float *sites,
                                    const float *mass, float *weights,
                                    float *volume,
                                    const bm_voronoi_sdot_params *p,
                                    bm_voronoi_info *info)
{
    CHK(bm_voronoi_sdot_params_check(p));
    if (n < 1u || n > BM_VORONOI_MAX_SITES) return BM_ERR_RANGE;
    if (sites == NULL || mass == NULL || weights == NULL) return BM_ERR_ARG;
    const size_t sb = (size_t)n * 12u, vb = (size_t)n * 4u;
    if (ranges_overlap(weights, vb, sites, sb) ||
        ranges_overlap(weights, vb, mass, vb) ||
        ranges_overlap(volume, vb, sites, sb) ||
        ranges_overlap(volume, vb, mass, vb) ||
        ranges_overlap(volume, vb, weights, vb)) {
        return BM_ERR_ARG;
    }
    uint32_t f = bm_voronoi_sites_flags(n, sites, p->length);
    if (!(f & F_NF)) {
        const uint32_t fm = bm_voronoi_mass_flags(n, mass, p->length);
        const uint32_t fw = bm_voronoi_weights_flags(n, weights, p->length);
        f |= fm | fw;
    }
    CHK(flag_status(f));
    const uint32_t K = BM_VORONOI_SDOT_NBR;
    const size_t tn = (size_t)n * K;
    uint32_t *nb[2] = {(uint32_t *)malloc(tn * 4u), (uint32_t *)malloc(tn * 4u)};
    float *hs[2] = {(float *)malloc(tn * 4u), (float *)malloc(tn * 4u)};
    float *vv[2] = {(float *)malloc(vb), (float *)malloc(vb)};
    float *wf = (float *)malloc(vb);
    double *psi = (double *)malloc((size_t)n * 8u);
    double *dl = (double *)malloc((size_t)n * 8u);
    double *r = (double *)malloc((size_t)n * 8u);
    double *z = (double *)malloc((size_t)n * 8u);
    double *pp = (double *)malloc((size_t)n * 8u);
    double *q = (double *)malloc((size_t)n * 8u);
    double *dg = (double *)malloc((size_t)n * 8u);
    vor_grid G;
    memset(&G, 0, sizeof G);
    bm_status st = BM_OK;
    if (nb[0] == NULL || nb[1] == NULL || hs[0] == NULL || hs[1] == NULL ||
        vv[0] == NULL || vv[1] == NULL || wf == NULL || psi == NULL ||
        dl == NULL || r == NULL || z == NULL || pp == NULL || q == NULL ||
        dg == NULL || !grid_build(&G, n, sites, NULL, p->length)) {
        st = BM_ERR_MEMORY;
    }
    uint32_t it = 0u, cg_total = 0u, converged = 0u, cur = 0u;
    double nu2 = 0.0, l1 = 0.0, l2 = 0.0;
    if (st == BM_OK) {
        for (uint32_t i = 0u; i < n; i++) {
            psi[i] = (double)weights[i];
            nu2 += (double)mass[i] * mass[i];
        }
        center(psi, n);
        for (uint32_t i = 0u; i < n; i++) wf[i] = (float)psi[i];
        st = flag_status(sdot_cells(&G, n, sites, wf, p, vv[0], nb[0], hs[0]));
    }
    double eps0 = INFINITY;
    if (st == BM_OK) {
        for (uint32_t i = 0u; i < n; i++) {
            if (!(vv[0][i] > 0.0f)) st = BM_ERR_RANGE;
            eps0 = fmin(eps0, fmin((double)mass[i], (double)vv[0][i]));
            const double e = (double)vv[0][i] - mass[i];
            l1 += fabs(e);
            l2 += e * e;
        }
        eps0 *= 0.5;
    }
    const double nun = sqrt(nu2);
    while (st == BM_OK) {
        if (p->tol > 0.0f && sqrt(l2) <= (double)p->tol * nun) {
            converged = 1u;
            break;
        }
        if (it >= p->max_newton) break;
        const sdot_state S = {n, nb[cur], hs[cur], dg};
        for (uint32_t i = 0u; i < n; i++) {
            double s = 0.0;
            const uint32_t *row = nb[cur] + (size_t)i * K;
            const float *h = hs[cur] + (size_t)i * K;
            for (uint32_t e = 0u; e < K && row[e] != BM_VORONOI_NONE; e++) {
                s += (double)h[e];
            }
            dg[i] = s > 0.0 ? s : 1.0;
            r[i] = (double)mass[i] - (double)vv[cur][i];
            dl[i] = 0.0;
        }
        center(r, n);
        const double bn = sqrt(dotd(r, r, n));
        for (uint32_t i = 0u; i < n; i++) {
            z[i] = r[i] / dg[i];
            pp[i] = z[i];
        }
        double rz = dotd(r, z, n);
        for (uint32_t k = 0u; k < p->max_cg && bn > 0.0 && rz > 0.0; k++) {
            sdot_matvec(&S, pp, q);
            const double pq = dotd(pp, q, n);
            if (!(pq > 0.0)) break;
            const double al = rz / pq;
            if (!isfinite(al)) break;
            for (uint32_t i = 0u; i < n; i++) {
                dl[i] += al * pp[i];
                r[i] -= al * q[i];
            }
            cg_total++;
            if (sqrt(dotd(r, r, n)) <= (double)p->cg_tol * bn) break;
            for (uint32_t i = 0u; i < n; i++) z[i] = r[i] / dg[i];
            const double rz2 = dotd(r, z, n);
            if (!(rz2 > 0.0)) break;
            const double be = rz2 / rz;
            if (!isfinite(be)) break;
            rz = rz2;
            for (uint32_t i = 0u; i < n; i++) pp[i] = z[i] + be * pp[i];
        }
        center(dl, n);
        int accepted = 0;
        const uint32_t nx = cur ^ 1u;
        for (uint32_t t = 0u; t < BM_VORONOI_SDOT_TRIALS && st == BM_OK; t++) {
            const double al = ldexp(1.0, -(int)t);
            for (uint32_t i = 0u; i < n; i++) wf[i] = (float)(psi[i] + al * dl[i]);
            const uint32_t cf = sdot_cells(&G, n, sites, wf, p, vv[nx], nb[nx], hs[nx]);
            if (cf & F_NF) {
                st = BM_ERR_NONFINITE;
                break;
            }
            if (cf != 0u) continue;
            double mn = INFINITY, t1 = 0.0, t2 = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                mn = fmin(mn, (double)vv[nx][i]);
                const double e = (double)vv[nx][i] - mass[i];
                t1 += fabs(e);
                t2 += e * e;
            }
            if (mn >= eps0 && t1 <= (1.0 - 0.5 * al) * l1) {
                for (uint32_t i = 0u; i < n; i++) psi[i] += al * dl[i];
                l1 = t1;
                l2 = t2;
                cur = nx;
                accepted = 1;
                break;
            }
        }
        if (st != BM_OK) break;
        it++;
        if (!accepted) break;
    }
    if (st == BM_OK) {
        center(psi, n);
        double sp = 0.0, worst = 0.0, vs = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            weights[i] = (float)psi[i];
            sp += (double)weights[i];
            vs += (double)vv[cur][i];
            worst = fmax(worst, fabs((double)vv[cur][i] - mass[i]) / mass[i]);
            if (volume != NULL) volume[i] = vv[cur][i];
        }
        if (p->tol > 0.0f && !converged && sqrt(l2) <= (double)p->tol * nun) {
            converged = 1u;
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->cpu_items = n;
            info->iterations = it;
            info->events = converged;
            info->cg_iters = cg_total;
            info->residual = (float)(nun > 0.0 ? sqrt(l2) / nun : 0.0);
            info->totals[0] = vs;
            info->totals[1] = worst;
            info->totals[2] = sp;
            info->totals[3] = l1;
        }
    }
    grid_free(&G);
    free(nb[0]);
    free(nb[1]);
    free(hs[0]);
    free(hs[1]);
    free(vv[0]);
    free(vv[1]);
    free(wf);
    free(psi);
    free(dl);
    free(r);
    free(z);
    free(pp);
    free(q);
    free(dg);
    return st;
}

// ---------------------------------------------------------------------------
// 5. Exact distance transform
// ---------------------------------------------------------------------------

bm_status bm_voronoi_edt_metric(const bm_voronoi_edt_params *p,
                                uint64_t weight[3], int32_t *exponent)
{
    CHK(bm_voronoi_edt_params_check(p));
    if (weight == NULL || exponent == NULL) return BM_ERR_ARG;
    double hmax2 = 0.0;
    for (int a = 0; a < 3; a++) {
        const double h2 = (double)p->spacing[a] * (double)p->spacing[a];
        hmax2 = h2 > hmax2 ? h2 : hmax2;
    }
    int k = 0;
    (void)frexp(hmax2, &k);
    const int e = 38 - k;
    for (int a = 0; a < 3; a++) {
        const double h2 = (double)p->spacing[a] * (double)p->spacing[a];
        weight[a] = (uint64_t)llround(ldexp(h2, e));
    }
    *exponent = e;
    return BM_OK;
}

float bm_voronoi_edt_to_f32(uint64_t d2, int32_t e)
{
    if (d2 == 0u) return 0.0f;
    const int b = 63 - __builtin_clzll(d2);
    uint64_t mant;
    int top = b;
    if (b <= 23) {
        mant = d2 << (23 - b);
    } else {
        const int sh = b - 23;
        mant = d2 >> sh;
        const uint64_t rem = d2 & ((1ull << sh) - 1u);
        const uint64_t half = 1ull << (sh - 1);
        if (rem > half || (rem == half && (mant & 1u))) mant++;
        if (mant == (1ull << 24)) {
            mant >>= 1;
            top++;
        }
    }
    const int be = top - e + 127;
    if (be >= 255) return INFINITY;
    if (be <= 0) return 0.0f;
    const uint32_t bits = ((uint32_t)be << 23) | (uint32_t)(mant & 0x7FFFFFu);
    float out;
    memcpy(&out, &bits, sizeof out);
    return out;
}

static inline int16_t unpack16(uint32_t v, int hi)
{
    return (int16_t)(uint16_t)(hi ? (v >> 16) : (v & 0xFFFFu));
}

// Smallest y with F(y, u) < F(y, i), F(y, q) = f_q + W (y - q)^2, i < u, given
// F(t, u) >= F(t, i) at some t >= 0 (so the numerator is not negative).
static inline uint32_t edt_sep(uint64_t fi, uint64_t fu, uint64_t W, uint32_t i,
                               uint32_t u, uint32_t n)
{
    const int64_t num = (int64_t)fu - (int64_t)fi +
                        (int64_t)W * ((int64_t)u * u - (int64_t)i * i);
    const int64_t den = 2 * (int64_t)W * (int64_t)(u - i);
    const int64_t q = num / den + 1;
    return q >= (int64_t)n ? n : (uint32_t)q;
}

typedef struct edt_line {
    uint16_t s[BM_VORONOI_EDT_MAX_DIM];
    uint32_t t[BM_VORONOI_EDT_MAX_DIM];
    uint64_t f[BM_VORONOI_EDT_MAX_DIM];
    uint64_t g[BM_VORONOI_EDT_MAX_DIM];
    uint32_t pk[BM_VORONOI_EDT_MAX_DIM];
} edt_line;

// Lower envelope of f_q + W (y - q)^2 over the finite f_q of one line, the
// smaller q winning ties. Returns the number of parabolas kept (0: none).
static uint32_t edt_envelope(edt_line *L, const uint64_t *f, uint32_t n,
                             uint64_t W)
{
    int32_t k = -1;
    for (uint32_t q = 0u; q < n; q++) {
        if (f[q] == UINT64_MAX) continue;
        while (k >= 0) {
            const uint64_t s = L->s[k];
            const uint64_t tk = L->t[k];
            const uint64_t ds = tk > s ? tk - s : s - tk;
            const uint64_t a = L->f[k] + W * ds * ds;
            const uint64_t dq = tk > q ? tk - q : q - tk;
            const uint64_t b = f[q] + W * dq * dq;
            if (a > b) {
                k--;
            } else {
                break;
            }
        }
        if (k < 0) {
            k = 0;
            L->s[0] = (uint16_t)q;
            L->t[0] = 0u;
            L->f[0] = f[q];
        } else {
            const uint32_t w = edt_sep(L->f[k], f[q], W, L->s[k], q, n);
            if (w < n) {
                k++;
                L->s[k] = (uint16_t)q;
                L->t[k] = w;
                L->f[k] = f[q];
            }
        }
    }
    return (uint32_t)(k + 1);
}

typedef struct edt_job {
    const uint8_t *mask;
    float *dist;
    uint32_t *index;
    uint32_t nx, ny, nz;
    uint64_t W[3];
    int32_t e;
    uint32_t lo, hi;
    int phase;
    uint32_t parts;
    _Atomic uint32_t fail;
} edt_job;

static void edt_rows(const edt_job *J, uint32_t z, edt_line *L)
{
    const uint32_t nx = J->nx, ny = J->ny;
    for (uint32_t y = 0u; y < ny; y++) {
        const size_t row = ((size_t)z * ny + y) * nx;
        const uint8_t *m = J->mask + row;
        uint32_t *o = J->index + row;
        int64_t last = -1;
        for (uint32_t x = 0u; x < nx; x++) {
            if (m[x]) last = x;
            L->t[x] = last < 0 ? UINT32_MAX : (uint32_t)last;
        }
        int64_t next = -1;
        for (uint32_t xi = nx; xi-- > 0u;) {
            if (m[xi]) next = xi;
            int64_t best = L->t[xi] == UINT32_MAX ? -1 : (int64_t)L->t[xi];
            if (next >= 0 &&
                (best < 0 || next - (int64_t)xi < (int64_t)xi - best)) {
                best = next;
            }
            o[xi] = best < 0 ? VOR_EDT_NONE16
                             : (uint32_t)(uint16_t)(int16_t)(best - (int64_t)xi);
        }
    }
    // Columns along y: f = dx^2 W_x, in place.
    for (uint32_t x = 0u; x < nx; x++) {
        for (uint32_t y = 0u; y < ny; y++) {
            const uint32_t v = J->index[((size_t)z * ny + y) * nx + x] & 0xFFFFu;
            L->pk[y] = v;
            if (v == VOR_EDT_NONE16) {
                L->g[y] = UINT64_MAX;
            } else {
                const int64_t dx = (int16_t)(uint16_t)v;
                L->g[y] = (uint64_t)(dx * dx) * J->W[0];
            }
        }
        const uint32_t m = edt_envelope(L, L->g, ny, J->W[1]);
        int32_t k = (int32_t)m - 1;
        for (uint32_t y = ny; y-- > 0u;) {
            uint32_t v = VOR_EDT_NONE16;
            if (k >= 0) {
                while (L->t[k] > y) k--;
                const uint32_t s = L->s[k];
                v = L->pk[s] |
                    ((uint32_t)(uint16_t)(int16_t)((int32_t)s - (int32_t)y) << 16);
            }
            J->index[((size_t)z * ny + y) * nx + x] = v;
        }
    }
}

static void edt_cols(const edt_job *J, uint32_t y, edt_line *L)
{
    const uint32_t nx = J->nx, ny = J->ny, nz = J->nz;
    const size_t plane = (size_t)ny * nx;
    uint64_t *fl = L->g;
    for (uint32_t x = 0u; x < nx; x++) {
        const size_t base = (size_t)y * nx + x;
        for (uint32_t z = 0u; z < nz; z++) {
            const uint32_t v = J->index[base + z * plane];
            L->pk[z] = v;
            if ((v & 0xFFFFu) == VOR_EDT_NONE16) {
                fl[z] = UINT64_MAX;
            } else {
                const int64_t dx = unpack16(v, 0), dy = unpack16(v, 1);
                fl[z] = (uint64_t)(dx * dx) * J->W[0] + (uint64_t)(dy * dy) * J->W[1];
            }
        }
        const uint32_t m = edt_envelope(L, fl, nz, J->W[2]);
        int32_t k = (int32_t)m - 1;
        for (uint32_t z = nz; z-- > 0u;) {
            float d = INFINITY;
            uint32_t idx = BM_VORONOI_NONE;
            if (k >= 0) {
                while (L->t[k] > z) k--;
                const uint32_t s = L->s[k];
                const uint64_t dz = s > z ? s - z : z - s;
                d = bm_voronoi_edt_to_f32(L->f[k] + J->W[2] * dz * dz, J->e);
                const uint32_t v = L->pk[s];
                const int32_t xs = (int32_t)x + unpack16(v, 0);
                const int32_t ys = (int32_t)y + unpack16(v, 1);
                idx = (uint32_t)(((size_t)s * ny + (uint32_t)ys) * nx + (uint32_t)xs);
            }
            J->dist[base + z * plane] = d;
            J->index[base + z * plane] = idx;
        }
    }
}

static __attribute__((noinline)) void edt_part(void *arg, uint32_t tid)
{
    edt_job *J = (edt_job *)arg;
    edt_line *L = (edt_line *)malloc(sizeof(edt_line));
    if (L == NULL) {
        atomic_store_explicit(&J->fail, 1u, memory_order_relaxed);
        return;
    }
    const uint32_t span = J->hi - J->lo;
    const uint32_t a = J->lo + (uint32_t)((uint64_t)span * tid / J->parts);
    const uint32_t b = J->lo + (uint32_t)((uint64_t)span * (tid + 1u) / J->parts);
    for (uint32_t u = a; u < b; u++) {
        if (J->phase == 0) {
            edt_rows(J, u, L);
        } else {
            edt_cols(J, u, L);
        }
    }
    free(L);
}

static int edt_job_init(edt_job *J, const uint8_t *mask, float *dist,
                        uint32_t *index, const bm_voronoi_edt_params *p)
{
    memset(J, 0, sizeof *J);
    atomic_init(&J->fail, 0u);
    J->mask = mask;
    J->dist = dist;
    J->index = index;
    J->nx = p->dims[0];
    J->ny = p->dims[1];
    J->nz = p->dims[2];
    return bm_voronoi_edt_metric(p, J->W, &J->e) == BM_OK;
}

// HETERO: phase 0 runs the x and y passes over z planes [lo, hi); phase 1
// the z pass over y rows [lo, hi), after phase 0 covered every plane.
// Returns nonzero when a worker could not allocate its line buffers.
VOR_HIDDEN uint32_t bm_voronoi_cpu_edt_part(const uint8_t *mask, float *dist,
                                            uint32_t *index,
                                            const bm_voronoi_edt_params *p,
                                            int phase, uint32_t lo,
                                            uint32_t hi)
{
    if (hi <= lo) return 0u;
    edt_job J;
    if (!edt_job_init(&J, mask, dist, index, p)) return 1u;
    J.lo = lo;
    J.hi = hi;
    J.phase = phase;
    const uint32_t per = phase == 0 ? J.ny * J.nx : J.nz * J.nx;
    J.parts = vor_threads(p->threads, (uint64_t)(hi - lo) * per, 65536u);
    if (J.parts > hi - lo) J.parts = hi - lo;
    vor_run(edt_part, &J, J.parts);
    return atomic_load_explicit(&J.fail, memory_order_relaxed);
}

bm_status bm_cpu_voronoi_edt3d_f32(const uint8_t *mask, float *dist,
                                   uint32_t *index,
                                   const bm_voronoi_edt_params *p,
                                   bm_voronoi_info *info)
{
    CHK(bm_voronoi_edt_params_check(p));
    if (mask == NULL || dist == NULL || index == NULL) return BM_ERR_ARG;
    const size_t nv = (size_t)p->dims[0] * p->dims[1] * p->dims[2];
    if (ranges_overlap(dist, nv * 4u, mask, nv) ||
        ranges_overlap(index, nv * 4u, mask, nv) ||
        ranges_overlap(dist, nv * 4u, index, nv * 4u)) {
        return BM_ERR_ARG;
    }
    if (bm_voronoi_cpu_edt_part(mask, dist, index, p, 0, 0u, p->dims[2]) != 0u ||
        bm_voronoi_cpu_edt_part(mask, dist, index, p, 1, 0u, p->dims[1]) != 0u) {
        return BM_ERR_MEMORY;
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)nv;
        double feat = 0.0, mx = 0.0, sum = 0.0;
        for (size_t v = 0u; v < nv; v++) {
            feat += mask[v] != 0u;
            if (isfinite(dist[v])) {
                mx = fmax(mx, (double)dist[v]);
                sum += (double)dist[v];
            }
        }
        info->totals[0] = feat;
        info->totals[1] = mx;
        info->totals[2] = sum;
    }
    return BM_OK;
}
