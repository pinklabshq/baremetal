// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <baremetal/voronoi.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static atomic_int g_fails;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_fails++;                                                         \
            return 1;                                                          \
        }                                                                      \
    } while (0)

// Runs every test even after a failure, so one run reports them all.
#define RUN(fn, ...)                                                           \
    do {                                                                       \
        if (fn(__VA_ARGS__) != 0) {                                            \
            fprintf(stderr, "  -> test %s failed\n", #fn);                     \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// Random data and allocation
// ---------------------------------------------------------------------------

static uint64_t rng_next(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static double rng_u01(uint64_t *s)
{
    return (double)(rng_next(s) >> 11) * 0x1.0p-53;
}

static void *xcalloc(size_t bytes)
{
    void *p = calloc(1u, bytes > 0u ? bytes : 1u);
    if (p == NULL) {
        fprintf(stderr, "out of memory\n");
        exit(2);
    }
    return p;
}

static float *fnew(size_t n) { return (float *)xcalloc(n * sizeof(float)); }
static double *dnew(size_t n) { return (double *)xcalloc(n * sizeof(double)); }
static uint32_t *unew(size_t n)
{
    return (uint32_t *)xcalloc(n * sizeof(uint32_t));
}

static float *fdup(const float *a, size_t n)
{
    float *b = fnew(n);
    memcpy(b, a, n * sizeof(float));
    return b;
}

// Uniform sites in [0, L) per axis.
static float *rand_sites(uint32_t n, const float L[3], uint64_t *s)
{
    float *p = fnew((size_t)n * 3u);
    for (uint32_t i = 0u; i < n; i++) {
        for (int a = 0; a < 3; a++) {
            float v = (float)(rng_u01(s) * L[a]);
            if (v >= L[a]) v = 0.0f;
            p[3u * i + (uint32_t)a] = v;
        }
    }
    return p;
}

static double rel_l2_df(const double *ref, const float *x, size_t n)
{
    double e = 0.0, r = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double d = (double)x[i] - ref[i];
        e += d * d;
        r += ref[i] * ref[i];
    }
    return r > 0.0 ? sqrt(e / r) : sqrt(e);
}

static double rel_l2_ff(const float *ref, const float *x, size_t n)
{
    double e = 0.0, r = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double d = (double)x[i] - (double)ref[i];
        e += d * d;
        r += (double)ref[i] * ref[i];
    }
    return r > 0.0 ? sqrt(e / r) : sqrt(e);
}

static double box_vol(const float L[3])
{
    return (double)L[0] * L[1] * L[2];
}

// ---------------------------------------------------------------------------
// Double reference: a convex polyhedron as polygonal faces around the
// origin (the site), clipped plane by plane
// ---------------------------------------------------------------------------

#define RF_MAXF 400
#define RF_MAXV 96

typedef struct rface {
    int nv;
    int64_t id; // -1: a wall or a periodic image of the site itself
    double n[3];
    double d;
    double v[RF_MAXV][3];
} rface;

typedef struct rcell {
    int nf;
    rface *f;
    rface tmp;
} rcell;

static void rcell_init(rcell *c, const double lo[3], const double hi[3])
{
    // Axis pairs (u, w) with u x w = +n for each wall, so the corners
    // (u-, w-), (u+, w-), (u+, w+), (u-, w+) run counterclockwise seen from
    // outside.
    static const int ax[3][2] = {{1, 2}, {2, 0}, {0, 1}};
    c->nf = 6;
    for (int k = 0; k < 6; k++) {
        const int a = k >> 1;
        const int pos = k & 1;
        rface *f = &c->f[k];
        memset(f->n, 0, sizeof f->n);
        f->n[a] = pos ? 1.0 : -1.0;
        f->d = pos ? hi[a] : -lo[a];
        f->id = -1;
        f->nv = 4;
        const int u = ax[a][pos ? 0 : 1];
        const int w = ax[a][pos ? 1 : 0];
        const double cu[4] = {lo[u], hi[u], hi[u], lo[u]};
        const double cw[4] = {lo[w], lo[w], hi[w], hi[w]};
        for (int q = 0; q < 4; q++) {
            f->v[q][a] = pos ? hi[a] : lo[a];
            f->v[q][u] = cu[q];
            f->v[q][w] = cw[q];
        }
    }
}

static double rcell_radius2(const rcell *c)
{
    double r2 = 0.0;
    for (int k = 0; k < c->nf; k++) {
        for (int q = 0; q < c->f[k].nv; q++) {
            const double *v = c->f[k].v[q];
            const double t = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
            if (t > r2) r2 = t;
        }
    }
    return r2;
}

// The point where segment a-b meets n . x = d, computed in a canonical
// endpoint order so both faces sharing the edge get the same bits.
static void cross_point(const double *a, const double *b, const double n[3],
                        double d, double *out)
{
    const int swap = memcmp(a, b, 3 * sizeof(double)) > 0;
    const double *p = swap ? b : a, *q = swap ? a : b;
    const double sp = n[0] * p[0] + n[1] * p[1] + n[2] * p[2] - d;
    const double sq = n[0] * q[0] + n[1] * q[1] + n[2] * q[2] - d;
    const double t = sp / (sp - sq);
    for (int k = 0; k < 3; k++) out[k] = p[k] + t * (q[k] - p[k]);
}

typedef struct capsort {
    double ang;
    double v[3];
} capsort;

static int cap_cmp(const void *a, const void *b)
{
    const double x = ((const capsort *)a)->ang, y = ((const capsort *)b)->ang;
    return x < y ? -1 : x > y ? 1 : 0;
}

// Clips by n . x <= d. Returns 0 when the plane misses the cell.
static int rcell_clip(rcell *c, const double n[3], double d, int64_t id)
{
    int any_out = 0, any_in = 0;
    for (int k = 0; k < c->nf && !(any_out && any_in); k++) {
        for (int q = 0; q < c->f[k].nv; q++) {
            const double *v = c->f[k].v[q];
            const double s = n[0] * v[0] + n[1] * v[1] + n[2] * v[2] - d;
            if (s > 0.0) any_out = 1;
            else any_in = 1;
        }
    }
    if (!any_out) return 0;
    if (!any_in) {
        c->nf = 0;
        return 1;
    }
    static _Thread_local capsort cap[2 * RF_MAXF];
    int ncap = 0;
    int m = 0;
    for (int k = 0; k < c->nf; k++) {
        rface *f = &c->f[k];
        rface *o = &c->tmp;
        o->nv = 0;
        for (int q = 0; q < f->nv; q++) {
            const double *a = f->v[q], *b = f->v[(q + 1) % f->nv];
            const double sa = n[0] * a[0] + n[1] * a[1] + n[2] * a[2] - d;
            const double sb = n[0] * b[0] + n[1] * b[1] + n[2] * b[2] - d;
            if (sa <= 0.0) {
                memcpy(o->v[o->nv++], a, sizeof o->v[0]);
            }
            if ((sa <= 0.0) != (sb <= 0.0)) {
                double x[3];
                cross_point(a, b, n, d, x);
                memcpy(o->v[o->nv++], x, sizeof x);
                if (ncap < 2 * RF_MAXF) memcpy(cap[ncap++].v, x, sizeof x);
            }
        }
        if (o->nv >= 3) {
            rface *dst = &c->f[m++];
            dst->nv = o->nv;
            memcpy(dst->v, o->v, (size_t)o->nv * sizeof o->v[0]);
            if (dst != f) {
                dst->id = f->id;
                memcpy(dst->n, f->n, sizeof f->n);
                dst->d = f->d;
            }
        }
    }
    c->nf = m;
    // The cap: the crossing points, each found twice, ordered around their
    // mean counterclockwise seen from outside (+n).
    double g[3] = {0.0, 0.0, 0.0};
    int u = 0;
    for (int i = 0; i < ncap; i++) {
        int dup = 0;
        for (int j = 0; j < u; j++) {
            const double dx = cap[i].v[0] - cap[j].v[0],
                         dy = cap[i].v[1] - cap[j].v[1],
                         dz = cap[i].v[2] - cap[j].v[2];
            if (dx * dx + dy * dy + dz * dz < 1e-26) {
                dup = 1;
                break;
            }
        }
        if (dup) continue;
        cap[u++] = cap[i];
        for (int k = 0; k < 3; k++) g[k] += cap[i].v[k];
    }
    if (u < 3 || c->nf >= RF_MAXF) return 1;
    for (int k = 0; k < 3; k++) g[k] /= u;
    double e1[3], e2[3];
    const double nn = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    const double z[3] = {n[0] / nn, n[1] / nn, n[2] / nn};
    const double t[3] = {fabs(z[0]) < 0.9 ? 1.0 : 0.0,
                         fabs(z[0]) < 0.9 ? 0.0 : 1.0, 0.0};
    e1[0] = t[1] * z[2] - t[2] * z[1];
    e1[1] = t[2] * z[0] - t[0] * z[2];
    e1[2] = t[0] * z[1] - t[1] * z[0];
    const double l1 = sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
    for (int k = 0; k < 3; k++) e1[k] /= l1;
    e2[0] = z[1] * e1[2] - z[2] * e1[1];
    e2[1] = z[2] * e1[0] - z[0] * e1[2];
    e2[2] = z[0] * e1[1] - z[1] * e1[0];
    for (int i = 0; i < u; i++) {
        const double r[3] = {cap[i].v[0] - g[0], cap[i].v[1] - g[1],
                             cap[i].v[2] - g[2]};
        cap[i].ang = atan2(r[0] * e2[0] + r[1] * e2[1] + r[2] * e2[2],
                           r[0] * e1[0] + r[1] * e1[1] + r[2] * e1[2]);
    }
    qsort(cap, (size_t)u, sizeof cap[0], cap_cmp);
    if (u > RF_MAXV) u = RF_MAXV;
    rface *f = &c->f[c->nf++];
    f->nv = u;
    f->id = id;
    memcpy(f->n, n, sizeof f->n);
    f->d = d;
    for (int i = 0; i < u; i++) memcpy(f->v[i], cap[i].v, sizeof f->v[0]);
    return 1;
}

typedef struct rres {
    double vol, cen[3], area, mom;
} rres;

static void rcell_measure(const rcell *c, rres *r)
{
    memset(r, 0, sizeof *r);
    for (int k = 0; k < c->nf; k++) {
        const rface *f = &c->f[k];
        const double *a = f->v[0];
        for (int q = 1; q + 1 < f->nv; q++) {
            const double *b = f->v[q], *e = f->v[q + 1];
            const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
            const double w[3] = {e[0] - a[0], e[1] - a[1], e[2] - a[2]};
            const double x[3] = {u[1] * w[2] - u[2] * w[1],
                                 u[2] * w[0] - u[0] * w[2],
                                 u[0] * w[1] - u[1] * w[0]};
            r->area += 0.5 * sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
            const double v6 = a[0] * (b[1] * e[2] - b[2] * e[1]) -
                              a[1] * (b[0] * e[2] - b[2] * e[0]) +
                              a[2] * (b[0] * e[1] - b[1] * e[0]);
            const double v = v6 / 6.0;
            r->vol += v;
            for (int k3 = 0; k3 < 3; k3++) {
                r->cen[k3] += v * (a[k3] + b[k3] + e[k3]) / 4.0;
            }
            const double s[3] = {a[0] + b[0] + e[0], a[1] + b[1] + e[1],
                                 a[2] + b[2] + e[2]};
            r->mom += v / 20.0 *
                      (a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + b[0] * b[0] +
                       b[1] * b[1] + b[2] * b[2] + e[0] * e[0] + e[1] * e[1] +
                       e[2] * e[2] + s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
        }
    }
    if (r->vol > 0.0) {
        for (int k = 0; k < 3; k++) r->cen[k] /= r->vol;
    }
}

static double rface_area(const rface *f)
{
    double ar = 0.0;
    const double *a = f->v[0];
    for (int q = 1; q + 1 < f->nv; q++) {
        const double *b = f->v[q], *e = f->v[q + 1];
        const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
        const double w[3] = {e[0] - a[0], e[1] - a[1], e[2] - a[2]};
        const double x[3] = {u[1] * w[2] - u[2] * w[1],
                             u[2] * w[0] - u[0] * w[2],
                             u[0] * w[1] - u[1] * w[0]};
        ar += 0.5 * sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
    }
    return ar;
}

typedef struct rcand {
    double q[3];
    double d2;
    int64_t j;
} rcand;

static int rcand_cmp(const void *a, const void *b)
{
    const double x = ((const rcand *)a)->d2, y = ((const rcand *)b)->d2;
    return x < y ? -1 : x > y ? 1 : 0;
}

// The cell of site i among n sites (weights optional) in double.
static void ref_cell(rcell *c, uint32_t n, const double *P, const double *W,
                     const double L[3], int periodic, uint32_t i)
{
    double lo[3], hi[3];
    for (int a = 0; a < 3; a++) {
        lo[a] = periodic ? -0.5 * L[a] : -P[3u * i + (uint32_t)a];
        hi[a] = periodic ? 0.5 * L[a] : L[a] - P[3u * i + (uint32_t)a];
    }
    rcell_init(c, lo, hi);
    const int sh = periodic ? (n < 64u ? 2 : 1) : 0;
    const size_t span = (size_t)(2 * sh + 1);
    rcand *cand = (rcand *)xcalloc((size_t)n * span * span * span *
                                   sizeof(rcand));
    size_t nc = 0u;
    for (uint32_t j = 0u; j < n; j++) {
        for (int z = -sh; z <= sh; z++) {
            for (int y = -sh; y <= sh; y++) {
                for (int x = -sh; x <= sh; x++) {
                    if (j == i) continue;
                    rcand *e = &cand[nc++];
                    e->q[0] = P[3u * j] + x * L[0] - P[3u * i];
                    e->q[1] = P[3u * j + 1u] + y * L[1] - P[3u * i + 1u];
                    e->q[2] = P[3u * j + 2u] + z * L[2] - P[3u * i + 2u];
                    e->d2 = e->q[0] * e->q[0] + e->q[1] * e->q[1] +
                            e->q[2] * e->q[2];
                    e->j = (int64_t)j;
                }
            }
        }
    }
    qsort(cand, nc, sizeof cand[0], rcand_cmp);
    const double wi = W != NULL ? W[i] : 0.0;
    double wmax = wi;
    if (W != NULL) {
        for (uint32_t j = 0u; j < n; j++) wmax = W[j] > wmax ? W[j] : wmax;
    }
    for (size_t k = 0u; k < nc && c->nf > 0; k++) {
        const rcand *e = &cand[k];
        const double R2 = rcell_radius2(c);
        // |q| >= 2R + (w_i - w_min)... the plane lies beyond the cell once
        // (|q|^2 + w_i - w_j) / 2 >= |q| R for every remaining j.
        const double dq = sqrt(e->d2);
        if (dq * dq + wi - wmax >= 2.0 * dq * sqrt(R2)) break;
        const double wj = W != NULL ? W[e->j] : 0.0;
        const double d = 0.5 * (e->d2 + wi - wj);
        rcell_clip(c, e->q, d, e->j);
    }
    free(cand);
}

// ---------------------------------------------------------------------------
// Library output bundles
// ---------------------------------------------------------------------------

typedef struct cells_buf {
    uint32_t n, mx;
    float *vol, *cen, *area, *mom, *narea, *nhess;
    uint32_t *topo, *nbr;
} cells_buf;

static void cb_make(cells_buf *b, uint32_t n, uint32_t mx)
{
    b->n = n;
    b->mx = mx;
    b->vol = fnew(n);
    b->cen = fnew((size_t)n * 3u);
    b->area = fnew(n);
    b->mom = fnew(n);
    b->topo = unew((size_t)n * 4u);
    b->nbr = mx ? unew((size_t)n * mx) : NULL;
    b->narea = mx ? fnew((size_t)n * mx) : NULL;
    b->nhess = mx ? fnew((size_t)n * mx) : NULL;
}

static void cb_free(cells_buf *b)
{
    free(b->vol);
    free(b->cen);
    free(b->area);
    free(b->mom);
    free(b->topo);
    free(b->nbr);
    free(b->narea);
    free(b->nhess);
}

static bm_voronoi_cells_out cb_out(const cells_buf *b)
{
    bm_voronoi_cells_out o = {b->vol,  b->cen, b->area,  b->mom,
                              b->topo, b->nbr, b->narea, b->nhess};
    return o;
}

static int cb_equal(const cells_buf *a, const cells_buf *b)
{
    const size_t n = a->n, m = a->mx;
    if (memcmp(a->vol, b->vol, n * 4u) || memcmp(a->cen, b->cen, n * 12u) ||
        memcmp(a->area, b->area, n * 4u) || memcmp(a->mom, b->mom, n * 4u) ||
        memcmp(a->topo, b->topo, n * 16u)) {
        return 0;
    }
    if (m && (memcmp(a->nbr, b->nbr, n * m * 4u) ||
              memcmp(a->narea, b->narea, n * m * 4u) ||
              memcmp(a->nhess, b->nhess, n * m * 4u))) {
        return 0;
    }
    return 1;
}

static bm_status run_cells(uint32_t n, const float *s, const float *w,
                           cells_buf *b, const float L[3], uint32_t flags,
                           uint32_t threads, bm_voronoi_info *info)
{
    bm_voronoi_params p = {{L[0], L[1], L[2]}, flags, b->mx, threads};
    const bm_voronoi_cells_out o = cb_out(b);
    return w != NULL ? bm_cpu_voronoi_power3d_f32(n, s, w, &o, &p, info)
                     : bm_cpu_voronoi_cells3d_f32(n, s, &o, &p, info);
}

// Euler on every non-empty cell, empty cells all zero, and the info totals
// equal to sums over the outputs.
static int cells_invariants(const cells_buf *b, const bm_voronoi_info *in,
                            double vol, const char *tag)
{
    double sv = 0.0, sa = 0.0, sm = 0.0, sf = 0.0, mf = 0.0;
    double vmin = INFINITY, vmax = -INFINITY;
    uint32_t empty = 0u;
    for (uint32_t i = 0u; i < b->n; i++) {
        const uint32_t *t = b->topo + 4u * i;
        if (b->vol[i] > 0.0f) {
            CHECK(t[0] + t[2] == t[1] + 2u, "%s euler cell %u: %u %u %u", tag,
                  i, t[0], t[1], t[2]);
            CHECK(t[3] <= t[2], "%s neighbour faces %u", tag, i);
        } else {
            empty++;
            CHECK(t[0] == 0u && t[1] == 0u && t[2] == 0u && t[3] == 0u &&
                      b->area[i] == 0.0f && b->mom[i] == 0.0f,
                  "%s empty cell %u", tag, i);
        }
        if (b->mx) {
            for (uint32_t e = 0u; e < b->mx; e++) {
                const size_t r = (size_t)i * b->mx + e;
                if (e < t[3]) {
                    CHECK(b->nbr[r] < b->n && b->narea[r] > 0.0f,
                          "%s row %u entry %u", tag, i, e);
                    CHECK(e == 0u || b->nbr[r - 1u] <= b->nbr[r],
                          "%s row %u ascending", tag, i);
                } else {
                    CHECK(b->nbr[r] == BM_VORONOI_NONE &&
                              b->narea[r] == 0.0f && b->nhess[r] == 0.0f,
                          "%s row %u pad %u", tag, i, e);
                }
            }
        }
        sv += b->vol[i];
        sa += b->area[i];
        sm += b->mom[i];
        sf += t[2];
        mf = t[2] > mf ? t[2] : mf;
        vmin = b->vol[i] < vmin ? b->vol[i] : vmin;
        vmax = b->vol[i] > vmax ? b->vol[i] : vmax;
    }
    CHECK(fabs(sv - vol) <= 1e-5 * vol, "%s partition %.9g vs %.9g", tag, sv,
          vol);
    if (in != NULL) {
        CHECK(fabs(in->totals[0] - sv) <= 1e-6 * vol &&
                  fabs(in->totals[1] - sa) <= 1e-6 * sa &&
                  fabs(in->totals[2] - sm) <= 1e-6 * (sm + 1e-30) &&
                  in->totals[3] == vmin && in->totals[4] == vmax &&
                  in->totals[5] == sf && in->totals[6] == mf &&
                  in->totals[7] == 0.0 && in->events == empty,
              "%s info totals %.9g %.9g %.9g %.9g %.9g %g %g %g events %u; "
              "want %.9g %.9g %.9g %.9g %.9g %g %g 0 events %u",
              tag, in->totals[0], in->totals[1], in->totals[2], in->totals[3],
              in->totals[4], in->totals[5], in->totals[6], in->totals[7],
              in->events, sv, sa, sm, (double)vmin, (double)vmax, sf, mf,
              empty);
    }
    return 0;
}

// Sum of face areas (or h) from row i to site j.
static double row_sum(const cells_buf *b, const float *tab, uint32_t i,
                      uint32_t j)
{
    double s = 0.0;
    for (uint32_t e = 0u; e < b->topo[4u * i + 3u]; e++) {
        if (b->nbr[(size_t)i * b->mx + e] == j) {
            s += tab[(size_t)i * b->mx + e];
        }
    }
    return s;
}

// A_ij = A_ji and h_ij = h_ji, faces summed over periodic images.
static int reciprocity(const cells_buf *b, const char *tag)
{
    for (uint32_t i = 0u; i < b->n; i++) {
        const uint32_t nf = b->topo[4u * i + 3u];
        for (uint32_t e = 0u; e < nf; e++) {
            const uint32_t j = b->nbr[(size_t)i * b->mx + e];
            if (e > 0u && b->nbr[(size_t)i * b->mx + e - 1u] == j) continue;
            const double aij = row_sum(b, b->narea, i, j);
            const double aji = row_sum(b, b->narea, j, i);
            const double hij = row_sum(b, b->nhess, i, j);
            const double hji = row_sum(b, b->nhess, j, i);
            const double sc = fmax(b->area[i], b->area[j]);
            CHECK(fabs(aij - aji) <= 2e-5 * sc,
                  "%s A_%u_%u %.9g vs A_%u_%u %.9g", tag, i, j, aij, j, i,
                  aji);
            // h = A / (2 |p_i - p_j|): the area tolerance scaled by 1 / 2d.
            const double inv2d = fmax(aij > 0.0 ? hij / aij : 0.0,
                                      aji > 0.0 ? hji / aji : 0.0);
            CHECK(fabs(hij - hji) <= 2e-5 * fmax(hij, hji) + 2e-5 * sc * inv2d,
                  "%s h_%u_%u %.9g vs %.9g (A %.9g %.9g)", tag, i, j, hij, hji,
                  aij, aji);
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Parameter, argument and status checks
// ---------------------------------------------------------------------------

static int test_validators(void)
{
    const float L1[3] = {1.0f, 1.0f, 1.0f};
    bm_voronoi_params p = {{1.0f, 1.0f, 1.0f}, 0u, 8u, 1u};
    CHECK(bm_voronoi_params_check(&p) == BM_OK, "params ok");
    CHECK(bm_voronoi_params_check(NULL) == BM_ERR_ARG, "params NULL");
    p.flags = 2u;
    CHECK(bm_voronoi_params_check(&p) == BM_ERR_ARG, "params flags");
    p.flags = 0u;
    p.max_nbr = BM_VORONOI_MAX_NBR + 1u;
    CHECK(bm_voronoi_params_check(&p) == BM_ERR_RANGE, "max_nbr");
    p.max_nbr = 48u;
    p.threads = BM_VORONOI_MAX_THREADS + 1u;
    CHECK(bm_voronoi_params_check(&p) == BM_ERR_RANGE, "threads");
    p.threads = 1u;
    p.length[1] = BM_VORONOI_MIN_LEN * 0.5f;
    CHECK(bm_voronoi_params_check(&p) == BM_ERR_RANGE, "length small");
    p.length[1] = BM_VORONOI_MAX_LEN * 2.0f;
    CHECK(bm_voronoi_params_check(&p) == BM_ERR_RANGE, "length large");
    p.length[0] = NAN;
    CHECK(bm_voronoi_params_check(&p) == BM_ERR_NONFINITE,
          "length NaN outranks a range failure");
    p.length[0] = INFINITY;
    p.length[1] = 1.0f;
    CHECK(bm_voronoi_params_check(&p) == BM_ERR_NONFINITE, "length inf");

    bm_voronoi_cvt_params cp = {{1, 1, 1}, 0u, 4u, 1.0f, 1u};
    CHECK(bm_voronoi_cvt_params_check(&cp) == BM_OK, "cvt ok");
    cp.n_iters = 0u;
    CHECK(bm_voronoi_cvt_params_check(&cp) == BM_ERR_RANGE, "cvt iters 0");
    cp.n_iters = BM_VORONOI_MAX_ITERS + 1u;
    CHECK(bm_voronoi_cvt_params_check(&cp) == BM_ERR_RANGE, "cvt iters");
    cp.n_iters = 4u;
    cp.omega = 0.0f;
    CHECK(bm_voronoi_cvt_params_check(&cp) == BM_ERR_RANGE, "omega 0");
    cp.omega = BM_VORONOI_MAX_OMEGA * 1.01f;
    CHECK(bm_voronoi_cvt_params_check(&cp) == BM_ERR_RANGE, "omega big");
    cp.omega = NAN;
    cp.length[2] = 0.0f;
    CHECK(bm_voronoi_cvt_params_check(&cp) == BM_ERR_NONFINITE,
          "omega NaN outranks length range");
    cp.omega = 1.0f;
    cp.length[2] = 1.0f;
    cp.flags = 4u;
    CHECK(bm_voronoi_cvt_params_check(&cp) == BM_ERR_ARG, "cvt flags");
    cp.flags = 0u;

    bm_voronoi_sdot_params sp = {{1, 1, 1}, 0u, 8u, 64u, 1e-5f, 1e-3f, 1u};
    CHECK(bm_voronoi_sdot_params_check(&sp) == BM_OK, "sdot ok");
    sp.tol = 0.0f;
    CHECK(bm_voronoi_sdot_params_check(&sp) == BM_OK, "sdot tol 0");
    sp.tol = 1e-8f;
    CHECK(bm_voronoi_sdot_params_check(&sp) == BM_ERR_RANGE, "sdot tol");
    sp.tol = 1.0f;
    CHECK(bm_voronoi_sdot_params_check(&sp) == BM_ERR_RANGE, "sdot tol 1");
    sp.tol = 1e-5f;
    sp.cg_tol = 1e-9f;
    CHECK(bm_voronoi_sdot_params_check(&sp) == BM_ERR_RANGE, "cg_tol");
    sp.cg_tol = NAN;
    sp.tol = 2.0f;
    CHECK(bm_voronoi_sdot_params_check(&sp) == BM_ERR_NONFINITE,
          "cg_tol NaN outranks tol range");
    sp.cg_tol = 1e-3f;
    sp.tol = 1e-5f;
    sp.max_newton = 0u;
    CHECK(bm_voronoi_sdot_params_check(&sp) == BM_ERR_RANGE, "newton 0");
    sp.max_newton = BM_VORONOI_MAX_NEWTON + 1u;
    CHECK(bm_voronoi_sdot_params_check(&sp) == BM_ERR_RANGE, "newton");
    sp.max_newton = 8u;
    sp.max_cg = BM_VORONOI_MAX_CG + 1u;
    CHECK(bm_voronoi_sdot_params_check(&sp) == BM_ERR_RANGE, "max_cg");
    sp.max_cg = 64u;

    bm_voronoi_edt_params ep = {{8u, 8u, 8u}, {1.0f, 1.0f, 1.0f}, 1u, 0u};
    CHECK(bm_voronoi_edt_params_check(&ep) == BM_OK, "edt ok");
    ep.flags = 1u;
    CHECK(bm_voronoi_edt_params_check(&ep) == BM_ERR_ARG, "edt flags");
    ep.flags = 0u;
    ep.dims[1] = 0u;
    CHECK(bm_voronoi_edt_params_check(&ep) == BM_ERR_RANGE, "edt dim 0");
    ep.dims[1] = BM_VORONOI_EDT_MAX_DIM + 1u;
    CHECK(bm_voronoi_edt_params_check(&ep) == BM_ERR_RANGE, "edt dim");
    ep.dims[0] = ep.dims[1] = ep.dims[2] = BM_VORONOI_EDT_MAX_DIM;
    CHECK(bm_voronoi_edt_params_check(&ep) == BM_ERR_RANGE, "edt voxels");
    ep.dims[0] = ep.dims[1] = ep.dims[2] = 8u;
    ep.spacing[1] = 1.0f + BM_VORONOI_EDT_MAX_RATIO;
    CHECK(bm_voronoi_edt_params_check(&ep) == BM_ERR_RANGE, "edt ratio");
    ep.spacing[1] = BM_VORONOI_EDT_MAX_RATIO;
    CHECK(bm_voronoi_edt_params_check(&ep) == BM_OK, "edt ratio max");
    ep.spacing[0] = NAN;
    ep.spacing[2] = -1.0f;
    CHECK(bm_voronoi_edt_params_check(&ep) == BM_ERR_NONFINITE,
          "edt spacing NaN");
    ep.spacing[0] = BM_VORONOI_EDT_MIN_H * 0.5f;
    ep.spacing[2] = 1.0f;
    CHECK(bm_voronoi_edt_params_check(&ep) == BM_ERR_RANGE, "edt spacing");
    ep.spacing[0] = ep.spacing[1] = ep.spacing[2] = 1.0f;

    // Array checks: argument errors, then non-finite values anywhere, then
    // range failures anywhere.
    uint64_t s = 11u;
    const uint32_t n = 64u;
    float *pts = rand_sites(n, L1, &s);
    float *w = fnew(n);
    cells_buf b;
    cb_make(&b, n, 48u);
    bm_voronoi_cells_out o = cb_out(&b);
    p = (bm_voronoi_params){{1.0f, 1.0f, 1.0f}, 0u, 48u, 1u};
    CHECK(bm_cpu_voronoi_cells3d_f32(n, pts, &o, &p, NULL) == BM_OK,
          "cells ok");
    CHECK(bm_cpu_voronoi_cells3d_f32(0u, pts, &o, &p, NULL) == BM_ERR_RANGE,
          "n 0");
    CHECK(bm_cpu_voronoi_cells3d_f32(BM_VORONOI_MAX_SITES + 1u, pts, &o, &p,
                                     NULL) == BM_ERR_RANGE,
          "n max");
    CHECK(bm_cpu_voronoi_cells3d_f32(n, NULL, &o, &p, NULL) == BM_ERR_ARG,
          "sites NULL");
    CHECK(bm_cpu_voronoi_power3d_f32(n, pts, NULL, &o, &p, NULL) ==
              BM_ERR_ARG,
          "weights NULL");
    o.volume = NULL;
    CHECK(bm_cpu_voronoi_cells3d_f32(n, pts, &o, &p, NULL) == BM_ERR_ARG,
          "volume NULL");
    o = cb_out(&b);
    o.area = b.vol;
    CHECK(bm_cpu_voronoi_cells3d_f32(n, pts, &o, &p, NULL) == BM_ERR_ARG,
          "outputs overlap");
    o = cb_out(&b);
    o.centroid = pts;
    CHECK(bm_cpu_voronoi_cells3d_f32(n, pts, &o, &p, NULL) == BM_ERR_ARG,
          "output overlaps sites");
    o = cb_out(&b);
    p.max_nbr = 0u;
    CHECK(bm_cpu_voronoi_cells3d_f32(n, pts, &o, &p, NULL) == BM_ERR_ARG,
          "table without a width");
    o.nbr = NULL;
    o.nbr_area = NULL;
    o.nbr_hess = NULL;
    CHECK(bm_cpu_voronoi_cells3d_f32(n, pts, &o, &p, NULL) == BM_OK,
          "no table");
    o = cb_out(&b);
    p.max_nbr = 48u;
    o.centroid = o.area = o.moment = NULL;
    o.topo = NULL;
    o.nbr = NULL;
    CHECK(bm_cpu_voronoi_cells3d_f32(n, pts, &o, &p, NULL) == BM_OK,
          "optional outputs NULL");
    o = cb_out(&b);

    float *bad = fdup(pts, (size_t)n * 3u);
    bad[5] = 1.5f;
    CHECK(bm_cpu_voronoi_cells3d_f32(n, bad, &o, &p, NULL) == BM_ERR_RANGE,
          "site outside");
    bad[100] = NAN;
    CHECK(bm_cpu_voronoi_cells3d_f32(n, bad, &o, &p, NULL) ==
              BM_ERR_NONFINITE,
          "NaN after a range failure");
    bad[5] = pts[5];
    bad[100] = pts[100];
    bad[3u * n - 1u] = -0.5f;
    bad[1] = INFINITY;
    CHECK(bm_cpu_voronoi_cells3d_f32(n, bad, &o, &p, NULL) ==
              BM_ERR_NONFINITE,
          "inf before a range failure");
    p.max_nbr = BM_VORONOI_MAX_NBR + 1u;
    CHECK(bm_cpu_voronoi_cells3d_f32(n, bad, &o, &p, NULL) == BM_ERR_RANGE,
          "parameters before arrays");
    p.max_nbr = 48u;
    memcpy(bad, pts, (size_t)n * 12u);
    bad[0] = 1.0f;
    bad[1] = 0.0f;
    CHECK(bm_cpu_voronoi_cells3d_f32(n, bad, &o, &p, NULL) == BM_OK,
          "sites on the walls");
    w[3] = 3.0f + 1e-3f;
    CHECK(bm_cpu_voronoi_power3d_f32(n, pts, w, &o, &p, NULL) == BM_ERR_RANGE,
          "weight bound");
    w[3] = -3.0f;
    CHECK(bm_cpu_voronoi_power3d_f32(n, pts, w, &o, &p, NULL) == BM_OK,
          "weight at the bound");
    w[60] = NAN;
    w[3] = 9.0f;
    CHECK(bm_cpu_voronoi_power3d_f32(n, pts, w, &o, &p, NULL) ==
              BM_ERR_NONFINITE,
          "weight NaN");
    bad[7] = 2.0f;
    w[60] = 0.0f;
    w[3] = NAN;
    CHECK(bm_cpu_voronoi_power3d_f32(n, bad, w, &o, &p, NULL) ==
              BM_ERR_NONFINITE,
          "weight NaN outranks a site range failure");
    w[3] = 0.0f;

    // CVT, SDOT and EDT arguments.
    float *so = fnew((size_t)n * 3u), *vo = fnew(n), *en = fnew(5u);
    CHECK(bm_cpu_voronoi_cvt3d_f32(n, pts, so, vo, en, &cp, NULL) == BM_OK,
          "cvt ok");
    CHECK(bm_cpu_voronoi_cvt3d_f32(n, pts, pts, vo, en, &cp, NULL) ==
              BM_ERR_ARG,
          "cvt in place");
    CHECK(bm_cpu_voronoi_cvt3d_f32(n, pts, so, NULL, en, &cp, NULL) ==
              BM_ERR_ARG,
          "cvt volume NULL");
    CHECK(bm_cpu_voronoi_cvt3d_f32(n, pts, so, vo, NULL, &cp, NULL) == BM_OK,
          "cvt energy optional");
    CHECK(bm_cpu_voronoi_cvt3d_f32(n, bad, so, vo, en, &cp, NULL) ==
              BM_ERR_RANGE,
          "cvt site range");
    float *mass = fnew(n);
    for (uint32_t i = 0u; i < n; i++) mass[i] = 1.0f / (float)n;
    float *psi = fnew(n);
    CHECK(bm_cpu_voronoi_sdot3d_f32(n, pts, mass, psi, vo, &sp, NULL) ==
              BM_OK,
          "sdot ok");
    mass[9] *= 1.01f;
    CHECK(bm_cpu_voronoi_sdot3d_f32(n, pts, mass, psi, vo, &sp, NULL) ==
              BM_ERR_RANGE,
          "sdot mass sum");
    mass[9] = 0.0f;
    mass[10] += 1.0f / (float)n;
    CHECK(bm_cpu_voronoi_sdot3d_f32(n, pts, mass, psi, vo, &sp, NULL) ==
              BM_ERR_RANGE,
          "sdot mass zero");
    mass[11] = NAN;
    CHECK(bm_cpu_voronoi_sdot3d_f32(n, pts, mass, psi, vo, &sp, NULL) ==
              BM_ERR_NONFINITE,
          "sdot mass NaN");
    for (uint32_t i = 0u; i < n; i++) mass[i] = 1.0f / (float)n;
    psi[2] = INFINITY;
    CHECK(bm_cpu_voronoi_sdot3d_f32(n, pts, mass, psi, vo, &sp, NULL) ==
              BM_ERR_NONFINITE,
          "sdot weight inf");
    memset(psi, 0, n * 4u);
    CHECK(bm_cpu_voronoi_sdot3d_f32(n, pts, mass, NULL, vo, &sp, NULL) ==
              BM_ERR_ARG,
          "sdot weights NULL");
    CHECK(bm_cpu_voronoi_sdot3d_f32(n, pts, mass, psi, (float *)mass, &sp,
                                    NULL) == BM_ERR_ARG,
          "sdot volume over mass");
    // A starting power cell that is empty.
    psi[0] = -2.9f;
    for (uint32_t i = 1u; i < n; i++) psi[i] = 0.0f;
    {
        float *near = fdup(pts, (size_t)n * 3u);
        near[0] = near[3];
        near[1] = near[4];
        near[2] = near[5];
        CHECK(bm_cpu_voronoi_sdot3d_f32(n, near, mass, psi, vo, &sp, NULL) ==
                  BM_ERR_RANGE,
              "sdot empty start cell");
        free(near);
    }

    uint8_t *mk = (uint8_t *)xcalloc(512u);
    float *dist = fnew(512u);
    uint32_t *idx = unew(512u);
    ep = (bm_voronoi_edt_params){{8u, 8u, 8u}, {1.0f, 1.0f, 1.0f}, 1u, 0u};
    CHECK(bm_cpu_voronoi_edt3d_f32(mk, dist, idx, &ep, NULL) == BM_OK,
          "edt ok");
    CHECK(bm_cpu_voronoi_edt3d_f32(mk, dist, NULL, &ep, NULL) == BM_ERR_ARG,
          "edt index NULL");
    CHECK(bm_cpu_voronoi_edt3d_f32(mk, dist, (uint32_t *)dist, &ep, NULL) ==
              BM_ERR_ARG,
          "edt outputs overlap");
    CHECK(bm_cpu_voronoi_edt3d_f32((const uint8_t *)dist, dist, idx, &ep,
                                   NULL) == BM_ERR_ARG,
          "edt mask overlaps dist");
    free(mk);
    free(dist);
    free(idx);
    free(mass);
    free(psi);
    free(so);
    free(vo);
    free(en);
    free(bad);
    free(w);
    free(pts);
    cb_free(&b);
    return 0;
}

// ---------------------------------------------------------------------------
// Lattices: exact cells, counts and areas
// ---------------------------------------------------------------------------

typedef struct lattice_case {
    const char *name;
    int basis;     // sites per cubic cell: 1 SC, 2 BCC, 4 FCC
    uint32_t m;    // cubic cells per side
    double v, a;   // expected volume and area per cell
    uint32_t topo[4];
} lattice_case;

static int lattice_check(const lattice_case *lc, int periodic)
{
    static const double off[3][3] = {
        {0.5, 0.5, 0.5}, {0.25, 0.25, 0.25}, {0.75, 0.75, 0.75}};
    static const double fcc[4][3] = {
        {0.0, 0.0, 0.0}, {0.5, 0.5, 0.0}, {0.5, 0.0, 0.5}, {0.0, 0.5, 0.5}};
    const uint32_t m = lc->m;
    const uint32_t n = m * m * m * (uint32_t)lc->basis;
    const float L[3] = {1.0f, 1.0f, 1.0f};
    const double c = 1.0 / m;
    float *s = fnew((size_t)n * 3u);
    uint32_t q = 0u;
    for (uint32_t z = 0u; z < m; z++) {
        for (uint32_t y = 0u; y < m; y++) {
            for (uint32_t x = 0u; x < m; x++) {
                for (int b = 0; b < lc->basis; b++) {
                    const double *o = lc->basis == 4   ? fcc[b]
                                      : lc->basis == 2 ? off[1 + b]
                                                       : off[0];
                    const double u[3] = {x + o[0], y + o[1], z + o[2]};
                    for (int a = 0; a < 3; a++) {
                        double v = u[a] * c;
                        // FCC corner sites sit on the walls at 0.
                        if (lc->basis == 4) v += 0.25 * c;
                        s[3u * q + (uint32_t)a] = (float)v;
                    }
                    q++;
                }
            }
        }
    }
    cells_buf b;
    cb_make(&b, n, BM_VORONOI_MAX_NBR);
    bm_voronoi_info in;
    CHECK(run_cells(n, s, NULL, &b, L, periodic ? BM_VORONOI_FLAG_PERIODIC : 0u,
                    0u, &in) == BM_OK,
          "%s cells", lc->name);
    if (cells_invariants(&b, &in, 1.0, lc->name)) return 1;
    if (reciprocity(&b, lc->name)) return 1;
    for (uint32_t i = 0u; i < n && periodic; i++) {
        const uint32_t *t = b.topo + 4u * i;
        CHECK(fabs(b.vol[i] - lc->v) <= 2e-6 * lc->v &&
                  fabs(b.area[i] - lc->a) <= 2e-6 * lc->a,
              "%s cell %u volume %.9g (%.9g) area %.9g (%.9g)", lc->name, i,
              b.vol[i], lc->v, b.area[i], lc->a);
        CHECK(t[0] == lc->topo[0] && t[1] == lc->topo[1] &&
                  t[2] == lc->topo[2] && t[3] == lc->topo[3],
              "%s cell %u counts %u %u %u %u", lc->name, i, t[0], t[1], t[2],
              t[3]);
        for (int a = 0; a < 3; a++) {
            const double d = fabs(b.cen[3u * i + (uint32_t)a] -
                                  s[3u * i + (uint32_t)a]);
            CHECK(fmin(d, 1.0 - d) <= 1e-6, "%s centroid %u", lc->name, i);
        }
        for (uint32_t e = 0u; e < t[3]; e++) {
            const size_t r = (size_t)i * b.mx + e;
            const uint32_t j = b.nbr[r];
            double dd = 0.0;
            for (int a = 0; a < 3; a++) {
                double d = (double)s[3u * j + (uint32_t)a] -
                           s[3u * i + (uint32_t)a];
                d -= floor(d + 0.5);
                dd += d * d;
            }
            CHECK(fabs(b.nhess[r] - b.narea[r] / (2.0 * sqrt(dd))) <=
                      1e-5 * b.nhess[r],
                  "%s h %u", lc->name, i);
        }
    }
    if (lc->basis == 1) {
        // Cubes in both modes: moment c^5 / 4.
        const double mom = pow(c, 5.0) / 4.0;
        for (uint32_t i = 0u; i < n; i++) {
            CHECK(fabs(b.vol[i] - c * c * c) <= 2e-6 * c * c * c &&
                      fabs(b.mom[i] - mom) <= 4e-6 * mom,
                  "SC cube %u", i);
            CHECK(b.topo[4u * i] == 8u && b.topo[4u * i + 1u] == 12u &&
                      b.topo[4u * i + 2u] == 6u,
                  "SC cube counts %u", i);
        }
        if (!periodic) {
            // Corner cells see three neighbours, interior cells six.
            CHECK(b.topo[3] == 3u && b.topo[4u * (n - 1u) + 3u] == 3u,
                  "SC bounded corner");
            const uint32_t mid = (m / 2u) * (m * m + m + 1u);
            CHECK(b.topo[4u * mid + 3u] == 6u, "SC bounded interior");
        }
    }
    cb_free(&b);
    free(s);
    return 0;
}

static int test_lattices(void)
{
    // SC: cubes of side c. BCC (a = c): truncated octahedra, edge
    // e = c sqrt(2) / 4, area (6 + 12 sqrt 3) e^2, volume c^3 / 2.
    // FCC: rhombic dodecahedra of volume c^3 / 4 whose faces all touch the
    // insphere of radius c / (2 sqrt 2), so area = 3 V / r.
    const double c = 1.0 / 8.0;
    const double e = c * sqrt(2.0) / 4.0;
    const lattice_case sc = {"SC", 1, 8u, c * c * c, 6.0 * c * c,
                             {8u, 12u, 6u, 6u}};
    const lattice_case bcc = {"BCC", 2, 8u, c * c * c / 2.0,
                              (6.0 + 12.0 * sqrt(3.0)) * e * e,
                              {24u, 36u, 14u, 14u}};
    const double vf = c * c * c / 4.0;
    const lattice_case fcc = {"FCC", 4, 8u, vf,
                              3.0 * vf / (c / (2.0 * sqrt(2.0))),
                              {14u, 24u, 12u, 12u}};
    if (lattice_check(&sc, 1)) return 1;
    if (lattice_check(&sc, 0)) return 1;
    if (lattice_check(&bcc, 1)) return 1;
    if (lattice_check(&fcc, 1)) return 1;
    return 0;
}

// ---------------------------------------------------------------------------
// Random sites against the double reference
// ---------------------------------------------------------------------------

static int reference_compare(uint32_t n, int periodic, int power,
                             uint64_t seed)
{
    const float L[3] = {1.0f, 0.8f, 1.3f};
    const double Ld[3] = {L[0], L[1], L[2]};
    uint64_t s = seed;
    float *pts = rand_sites(n, L, &s);
    float *w = NULL;
    double *P = dnew((size_t)n * 3u), *W = NULL;
    for (size_t k = 0u; k < (size_t)n * 3u; k++) P[k] = pts[k];
    const double h2 = pow(box_vol(L) / n, 2.0 / 3.0);
    if (power) {
        w = fnew(n);
        W = dnew(n);
        for (uint32_t i = 0u; i < n; i++) {
            w[i] = (float)((rng_u01(&s) - 0.5) * 0.6 * h2);
            W[i] = w[i];
        }
    }
    cells_buf b;
    cb_make(&b, n, BM_VORONOI_MAX_NBR);
    bm_voronoi_info in;
    const char *tag = power ? (periodic ? "power periodic" : "power bounded")
                            : (periodic ? "cells periodic" : "cells bounded");
    CHECK(run_cells(n, pts, w, &b, L, periodic ? BM_VORONOI_FLAG_PERIODIC : 0u,
                    0u, &in) == BM_OK,
          "%s run", tag);
    if (cells_invariants(&b, &in, box_vol(L), tag)) return 1;
    if (reciprocity(&b, tag)) return 1;
    double *rv = dnew(n), *rc = dnew((size_t)n * 3u), *ra = dnew(n),
           *rm = dnew(n);
    float *lc = fnew((size_t)n * 3u);
    rcell cell;
    cell.f = (rface *)xcalloc(RF_MAXF * sizeof(rface));
    for (uint32_t i = 0u; i < n; i++) {
        ref_cell(&cell, n, P, W, Ld, periodic, i);
        rres r;
        rcell_measure(&cell, &r);
        rv[i] = r.vol;
        ra[i] = r.area;
        rm[i] = r.mom;
        for (int a = 0; a < 3; a++) {
            // Compare centroids relative to the site, so periodic wrapping
            // does not matter.
            rc[3u * i + (uint32_t)a] = r.vol > 0.0 ? r.cen[a] : 0.0;
            double d = (double)b.cen[3u * i + (uint32_t)a] -
                       P[3u * i + (uint32_t)a];
            if (periodic) d -= Ld[a] * floor(d / Ld[a] + 0.5);
            lc[3u * i + (uint32_t)a] = (float)d;
        }
        // Faces: per neighbour, the summed areas match.
        for (int k = 0; k < cell.nf; k++) {
            const rface *f = &cell.f[k];
            if (f->id < 0) continue;
            const uint32_t j = (uint32_t)f->id;
            int seen = 0;
            for (int k2 = 0; k2 < k; k2++) seen |= cell.f[k2].id == f->id;
            if (seen) continue;
            double ar = 0.0;
            for (int k2 = k; k2 < cell.nf; k2++) {
                if (cell.f[k2].id == f->id) ar += rface_area(&cell.f[k2]);
            }
            const double al = row_sum(&b, b.narea, i, j);
            CHECK(fabs(al - ar) <= 2e-5 * r.area, "%s face %u-%u %.9g vs %.9g",
                  tag, i, j, al, ar);
        }
    }
    const double ev = rel_l2_df(rv, b.vol, n), ea = rel_l2_df(ra, b.area, n),
                 em = rel_l2_df(rm, b.mom, n),
                 ec = rel_l2_df(rc, lc, (size_t)n * 3u);
    double sc = 0.0;
    for (uint32_t i = 0u; i < n; i++) sc += rv[i];
    CHECK(ev < 1e-5 && ea < 1e-5 && em < 1e-5 && ec < 1e-4,
          "%s vs double: V %.3g A %.3g M %.3g C %.3g", tag, ev, ea, em, ec);
    CHECK(fabs(sc - box_vol(L)) < 1e-9 * box_vol(L), "%s reference partition",
          tag);
    free(cell.f);
    free(rv);
    free(rc);
    free(ra);
    free(rm);
    free(lc);
    cb_free(&b);
    free(pts);
    free(w);
    free(P);
    free(W);
    return 0;
}

static int test_reference_cells(void)
{
    if (reference_compare(300u, 0, 0, 101u)) return 1;
    if (reference_compare(300u, 1, 0, 102u)) return 1;
    if (reference_compare(300u, 0, 1, 103u)) return 1;
    if (reference_compare(300u, 1, 1, 104u)) return 1;
    if (reference_compare(7u, 1, 0, 105u)) return 1;
    if (reference_compare(2u, 0, 1, 106u)) return 1;
    return 0;
}

// Large random runs: partition, Euler, reciprocity, and multi-threaded
// output identical to one thread.
static int test_partition_and_threads(void)
{
    static const uint32_t ns[] = {1u, 2u, 5u, 1000u, 120000u};
    for (size_t k = 0u; k < sizeof ns / sizeof ns[0]; k++) {
        for (int per = 0; per < 2; per++) {
            for (int pw = 0; pw < 2; pw++) {
                const uint32_t n = ns[k];
                const float L[3] = {1.0f, 2.0f, 0.5f};
                uint64_t s = 200u + k * 4u + (uint64_t)per * 2u + pw;
                float *pts = rand_sites(n, L, &s);
                float *w = NULL;
                if (pw) {
                    const double h2 = pow(box_vol(L) / n, 2.0 / 3.0);
                    w = fnew(n);
                    for (uint32_t i = 0u; i < n; i++) {
                        w[i] = (float)((rng_u01(&s) - 0.5) * h2);
                    }
                }
                const uint32_t mx = n > 1000u ? 64u : BM_VORONOI_MAX_NBR;
                cells_buf a, b;
                cb_make(&a, n, mx);
                cb_make(&b, n, mx);
                bm_voronoi_info ia, ib;
                char tag[64];
                snprintf(tag, sizeof tag, "n=%u per=%d pw=%d", n, per, pw);
                const uint32_t fl = per ? BM_VORONOI_FLAG_PERIODIC : 0u;
                CHECK(run_cells(n, pts, w, &a, L, fl, 1u, &ia) == BM_OK,
                      "%s serial", tag);
                CHECK(run_cells(n, pts, w, &b, L, fl, 0u, &ib) == BM_OK,
                      "%s threads", tag);
                CHECK(cb_equal(&a, &b), "%s threads bit-identical", tag);
                CHECK(memcmp(ia.totals, ib.totals, sizeof ia.totals) == 0,
                      "%s totals deterministic", tag);
                if (cells_invariants(&b, &ib, box_vol(L), tag)) return 1;
                if (reciprocity(&b, tag)) return 1;
                if (n == 1u) {
                    CHECK(fabs(b.vol[0] - box_vol(L)) <= 1e-6 &&
                              b.topo[2] == 6u && b.topo[3] == 0u,
                          "%s one cell", tag);
                }
                cb_free(&a);
                cb_free(&b);
                free(pts);
                free(w);
            }
        }
    }
    return 0;
}

// Coincident sites, empty power cells and the largest cells the table holds.
static int test_degenerate_cells(void)
{
    const float L[3] = {1.0f, 1.0f, 1.0f};
    uint64_t s = 300u;
    const uint32_t n = 200u;
    float *pts = rand_sites(n, L, &s);
    for (int a = 0; a < 3; a++) pts[3u * 50u + (uint32_t)a] = pts[3u * 7u + a];
    cells_buf b;
    cb_make(&b, n, 64u);
    bm_voronoi_info in;
    CHECK(run_cells(n, pts, NULL, &b, L, 0u, 0u, &in) == BM_OK, "coincident");
    CHECK(b.vol[7] > 0.0f && b.vol[50] == 0.0f && in.events == 1u,
          "the lower index keeps a shared point: %g %g", b.vol[7], b.vol[50]);
    CHECK(b.cen[150] == pts[150] && b.cen[151] == pts[151] &&
              b.cen[152] == pts[152],
          "an empty cell's centroid is its site");
    if (cells_invariants(&b, &in, 1.0, "coincident")) return 1;
    float *w = fnew(n);
    w[50] = 1e-3f;
    CHECK(run_cells(n, pts, w, &b, L, 0u, 0u, &in) == BM_OK, "coincident pw");
    CHECK(b.vol[50] > 0.0f && b.vol[7] == 0.0f,
          "the larger weight keeps a shared point");
    w[50] = 0.0f;
    CHECK(run_cells(n, pts, w, &b, L, 0u, 0u, &in) == BM_OK, "equal weights");
    CHECK(b.vol[7] > 0.0f && b.vol[50] == 0.0f, "equal weights: lower index");
    for (int a = 0; a < 3; a++) pts[3u * 50u + (uint32_t)a] = 0.37f + 0.1f * a;
    w[50] = -2.5f;
    CHECK(run_cells(n, pts, w, &b, L, BM_VORONOI_FLAG_PERIODIC, 0u, &in) ==
              BM_OK,
          "empty power cell");
    CHECK(b.vol[50] == 0.0f && b.topo[200] == 0u &&
              b.nbr[50u * 64u] == BM_VORONOI_NONE && in.events >= 1u,
          "empty power cell outputs");
    if (cells_invariants(&b, &in, 1.0, "empty power")) return 1;
    if (reciprocity(&b, "empty power")) return 1;
    cb_free(&b);
    free(w);
    free(pts);

    // A site ringed by k others on a sphere: a cell of k faces on worker
    // threads; past the vertex capacity the call returns BM_ERR_RANGE.
    static const uint32_t ks[3] = {100u, 120u, 200u};
    for (int t = 0; t < 3; t++) {
        const uint32_t k = ks[t];
        const uint32_t clusters = 24u;
        const uint32_t m = clusters * (k + 1u);
        float *q = fnew((size_t)m * 3u);
        for (uint32_t c = 0u; c < clusters; c++) {
            const float cx = 0.15f + 0.7f * (float)(c % 4u) / 3.0f;
            const float cy = 0.15f + 0.7f * (float)((c / 4u) % 3u) / 2.0f;
            const float cz = c < 12u ? 0.25f : 0.75f;
            float *o = q + (size_t)c * (k + 1u) * 3u;
            o[0] = cx;
            o[1] = cy;
            o[2] = cz;
            for (uint32_t i = 0u; i < k; i++) {
                const double zz = 1.0 - (2.0 * i + 1.0) / k;
                const double r = sqrt(1.0 - zz * zz);
                const double ph = i * 2.399963229728653;
                o[3u * (i + 1u)] = cx + (float)(0.08 * r * cos(ph));
                o[3u * (i + 1u) + 1u] = cy + (float)(0.08 * r * sin(ph));
                o[3u * (i + 1u) + 2u] = cz + (float)(0.08 * zz);
            }
        }
        cells_buf cb;
        cb_make(&cb, m, BM_VORONOI_MAX_NBR);
        const bm_status st = run_cells(m, q, NULL, &cb, L, 0u, 0u, &in);
        if (k * 2u - 4u <= BM_VORONOI_MAX_CELL_VERTS) {
            CHECK(st == BM_OK, "ring of %u: %d", k, st);
            for (uint32_t c = 0u; c < clusters; c++) {
                const uint32_t i = c * (k + 1u);
                CHECK(cb.topo[4u * i + 2u] == k && cb.topo[4u * i + 3u] == k,
                      "ring of %u: %u faces", k, cb.topo[4u * i + 2u]);
            }
            if (cells_invariants(&cb, &in, 1.0, "ring")) return 1;
        } else {
            CHECK(st == BM_ERR_RANGE, "ring of %u past capacity: %d", k, st);
        }
        cb_free(&cb);
        free(q);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Power diagrams: shift invariance and the Hessian against finite
// differences of the double reference
// ---------------------------------------------------------------------------

static int test_power_derivatives(void)
{
    const float L[3] = {1.0f, 1.0f, 1.0f};
    const double Ld[3] = {1.0, 1.0, 1.0};
    for (int per = 0; per < 2; per++) {
        const uint32_t n = 40u;
        uint64_t s = 400u + (uint64_t)per;
        float *pts = rand_sites(n, L, &s);
        float *w = fnew(n), *w2 = fnew(n);
        for (uint32_t i = 0u; i < n; i++) {
            w[i] = (float)((int)(rng_next(&s) % 4001u) - 2000) * 0x1.0p-20f;
            w2[i] = w[i] + 0x1.0p-6f;
        }
        cells_buf a, b;
        cb_make(&a, n, 64u);
        cb_make(&b, n, 64u);
        const uint32_t fl = per ? BM_VORONOI_FLAG_PERIODIC : 0u;
        CHECK(run_cells(n, pts, w, &a, L, fl, 0u, NULL) == BM_OK, "psi");
        CHECK(run_cells(n, pts, w2, &b, L, fl, 0u, NULL) == BM_OK, "psi + c");
        CHECK(rel_l2_ff(a.vol, b.vol, n) < 1e-6,
              "V(psi + c) = V(psi): %.3g", rel_l2_ff(a.vol, b.vol, n));
        double *P = dnew((size_t)n * 3u), *W = dnew(n);
        for (size_t k = 0u; k < (size_t)n * 3u; k++) P[k] = pts[k];
        for (uint32_t i = 0u; i < n; i++) W[i] = w[i];
        rcell cell;
        cell.f = (rface *)xcalloc(RF_MAXF * sizeof(rface));
        const double dl = 1e-6;
        double en = 0.0, ed = 0.0;
        for (uint32_t j = 0u; j < n; j += 3u) {
            double *vp = dnew(n), *vm = dnew(n);
            const double w0 = W[j];
            W[j] = w0 + dl;
            for (uint32_t i = 0u; i < n; i++) {
                rres r;
                ref_cell(&cell, n, P, W, Ld, per, i);
                rcell_measure(&cell, &r);
                vp[i] = r.vol;
            }
            W[j] = w0 - dl;
            for (uint32_t i = 0u; i < n; i++) {
                rres r;
                ref_cell(&cell, n, P, W, Ld, per, i);
                rcell_measure(&cell, &r);
                vm[i] = r.vol;
            }
            W[j] = w0;
            for (uint32_t i = 0u; i < n; i++) {
                const double fd = (vp[i] - vm[i]) / (2.0 * dl);
                double h = 0.0;
                if (i == j) {
                    for (uint32_t e = 0u; e < a.topo[4u * i + 3u]; e++) {
                        if (a.nbr[(size_t)i * 64u + e] != i) {
                            h += a.nhess[(size_t)i * 64u + e];
                        }
                    }
                } else {
                    h = -row_sum(&a, a.nhess, i, j);
                }
                en += (fd - h) * (fd - h);
                ed += fd * fd;
            }
            free(vp);
            free(vm);
        }
        CHECK(sqrt(en / ed) < 1e-4, "Hessian vs finite differences: %.3g",
              sqrt(en / ed));
        free(cell.f);
        free(P);
        free(W);
        cb_free(&a);
        cb_free(&b);
        free(pts);
        free(w);
        free(w2);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// CVT: the double reference and energy descent
// ---------------------------------------------------------------------------

static double wrap_d(double v, double L)
{
    v -= L * floor(v / L);
    return v >= L ? 0.0 : v;
}

static int cvt_reference(uint32_t n, int periodic, float omega,
                         uint32_t iters, uint64_t seed)
{
    const float L[3] = {1.0f, 1.0f, 1.0f};
    const double Ld[3] = {1.0, 1.0, 1.0};
    uint64_t s = seed;
    float *pts = rand_sites(n, L, &s);
    bm_voronoi_cvt_params cp = {{1.0f, 1.0f, 1.0f},
                                periodic ? BM_VORONOI_FLAG_PERIODIC : 0u,
                                iters, omega, 0u};
    float *so = fnew((size_t)n * 3u), *vo = fnew(n), *en = fnew(iters + 1u);
    bm_voronoi_info in;
    CHECK(bm_cpu_voronoi_cvt3d_f32(n, pts, so, vo, en, &cp, &in) == BM_OK,
          "cvt");
    double *P = dnew((size_t)n * 3u), *E = dnew(iters + 1u), *V = dnew(n);
    for (size_t k = 0u; k < (size_t)n * 3u; k++) P[k] = pts[k];
    rcell cell;
    cell.f = (rface *)xcalloc(RF_MAXF * sizeof(rface));
    double *C = dnew((size_t)n * 3u);
    for (uint32_t k = 0u; k <= iters; k++) {
        double e = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            rres r;
            ref_cell(&cell, n, P, NULL, Ld, periodic, i);
            rcell_measure(&cell, &r);
            e += r.mom;
            V[i] = r.vol;
            for (int a = 0; a < 3; a++) C[3u * i + (uint32_t)a] = r.cen[a];
        }
        E[k] = e;
        if (k == iters) break;
        for (size_t q = 0u; q < (size_t)n * 3u; q++) {
            double v = P[q] + omega * C[q];
            v = periodic ? wrap_d(v, 1.0) : fmin(fmax(v, 0.0), 1.0);
            P[q] = v;
        }
    }
    double e2 = 0.0, r2 = 0.0;
    for (size_t q = 0u; q < (size_t)n * 3u; q++) {
        double d = (double)so[q] - P[q];
        if (periodic) d -= floor(d + 0.5);
        e2 += d * d;
        r2 += P[q] * P[q];
    }
    CHECK(sqrt(e2 / r2) < 1e-4, "cvt sites vs double: %.3g", sqrt(e2 / r2));
    CHECK(rel_l2_df(E, en, iters + 1u) < 1e-4, "cvt energies vs double: %.3g",
          rel_l2_df(E, en, iters + 1u));
    CHECK(rel_l2_df(V, vo, n) < 1e-4, "cvt volumes vs double");
    CHECK(fabs(in.totals[0] - 1.0) < 1e-5 && in.iterations == iters &&
              fabs(in.totals[1] - E[0]) <= 1e-5 * E[0] &&
              fabs(in.totals[2] - E[iters]) <= 1e-4 * E[0],
          "cvt info");
    free(C);
    free(cell.f);
    free(P);
    free(E);
    free(V);
    free(so);
    free(vo);
    free(en);
    free(pts);
    return 0;
}

static int test_cvt(void)
{
    if (cvt_reference(150u, 0, 1.0f, 5u, 500u)) return 1;
    if (cvt_reference(150u, 1, 1.5f, 4u, 501u)) return 1;
    // Energy descent with omega = 1 on a larger set, and one thread against
    // all of them.
    for (int per = 0; per < 2; per++) {
        const uint32_t n = 12000u, it = 12u;
        const float L[3] = {1.0f, 1.0f, 1.0f};
        uint64_t s = 510u + (uint64_t)per;
        float *pts = rand_sites(n, L, &s);
        bm_voronoi_cvt_params cp = {{1.0f, 1.0f, 1.0f},
                                    per ? BM_VORONOI_FLAG_PERIODIC : 0u, it,
                                    1.0f, 0u};
        float *so = fnew((size_t)n * 3u), *vo = fnew(n), *en = fnew(it + 1u);
        float *so1 = fnew((size_t)n * 3u), *vo1 = fnew(n),
              *en1 = fnew(it + 1u);
        bm_voronoi_info in;
        CHECK(bm_cpu_voronoi_cvt3d_f32(n, pts, so, vo, en, &cp, &in) == BM_OK,
              "cvt large");
        for (uint32_t k = 0u; k < it; k++) {
            CHECK(en[k + 1u] <= en[k] + 1e-6 * en[0],
                  "energy rises at %u: %.9g -> %.9g", k, en[k], en[k + 1u]);
        }
        CHECK(in.totals[3] <= 1e-6 * in.totals[1] && en[it] < 0.9 * en[0],
              "descent %.9g -> %.9g", en[0], en[it]);
        cp.threads = 1u;
        CHECK(bm_cpu_voronoi_cvt3d_f32(n, pts, so1, vo1, en1, &cp, NULL) ==
                  BM_OK,
              "cvt one thread");
        CHECK(memcmp(so, so1, (size_t)n * 12u) == 0 &&
                  memcmp(vo, vo1, n * 4u) == 0 &&
                  memcmp(en, en1, (it + 1u) * 4u) == 0,
              "cvt threads bit-identical");
        free(so);
        free(vo);
        free(en);
        free(so1);
        free(vo1);
        free(en1);
        free(pts);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// SDOT: a dense double Newton reference
// ---------------------------------------------------------------------------

static int solve_dense(double *A, double *b, int n)
{
    for (int k = 0; k < n; k++) {
        int p = k;
        for (int i = k + 1; i < n; i++) {
            if (fabs(A[i * n + k]) > fabs(A[p * n + k])) p = i;
        }
        if (fabs(A[p * n + k]) < 1e-300) return 1;
        if (p != k) {
            for (int j = 0; j < n; j++) {
                const double t = A[k * n + j];
                A[k * n + j] = A[p * n + j];
                A[p * n + j] = t;
            }
            const double t = b[k];
            b[k] = b[p];
            b[p] = t;
        }
        for (int i = k + 1; i < n; i++) {
            const double f = A[i * n + k] / A[k * n + k];
            for (int j = k; j < n; j++) A[i * n + j] -= f * A[k * n + j];
            b[i] -= f * b[k];
        }
    }
    for (int k = n - 1; k >= 0; k--) {
        double s = b[k];
        for (int j = k + 1; j < n; j++) s -= A[k * n + j] * b[j];
        b[k] = s / A[k * n + k];
    }
    return 0;
}

// Volumes and the Hessian of the power cells in double.
static void ref_power(uint32_t n, const double *P, const double *W,
                      const double L[3], int per, double *V, double *H,
                      rcell *cell)
{
    memset(H, 0, (size_t)n * n * sizeof(double));
    for (uint32_t i = 0u; i < n; i++) {
        rres r;
        ref_cell(cell, n, P, W, L, per, i);
        rcell_measure(cell, &r);
        V[i] = r.vol;
        for (int k = 0; k < cell->nf; k++) {
            const rface *f = &cell->f[k];
            if (f->id < 0) continue;
            const double q = sqrt(f->n[0] * f->n[0] + f->n[1] * f->n[1] +
                                  f->n[2] * f->n[2]);
            const double h = rface_area(f) / (2.0 * q);
            H[(size_t)i * n + (uint32_t)f->id] -= h;
            H[(size_t)i * n + i] += h;
        }
    }
}

static int sdot_reference(uint32_t n, int per, uint64_t seed)
{
    const float L[3] = {1.0f, 1.0f, 1.0f};
    const double Ld[3] = {1.0, 1.0, 1.0};
    uint64_t s = seed;
    float *pts = rand_sites(n, L, &s);
    float *mass = fnew(n);
    double ms = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        mass[i] = (float)(0.5 + rng_u01(&s));
        ms += mass[i];
    }
    double *nu = dnew(n);
    double fs = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        mass[i] = (float)(mass[i] / ms);
        fs += mass[i];
    }
    // The reference's masses sum to the box volume exactly, or its Newton
    // stalls at the float rounding of their sum.
    for (uint32_t i = 0u; i < n; i++) nu[i] = mass[i] / fs;
    float *psi = fnew(n), *vol = fnew(n);
    bm_voronoi_sdot_params sp = {{1.0f, 1.0f, 1.0f},
                                 per ? BM_VORONOI_FLAG_PERIODIC : 0u,
                                 BM_VORONOI_MAX_NEWTON,
                                 BM_VORONOI_MAX_CG,
                                 1e-6f,
                                 1e-6f,
                                 0u};
    bm_voronoi_info in;
    CHECK(bm_cpu_voronoi_sdot3d_f32(n, pts, mass, psi, vol, &sp, &in) ==
              BM_OK,
          "sdot");
    double *P = dnew((size_t)n * 3u), *W = dnew(n), *V = dnew(n),
           *H = dnew((size_t)n * n), *g = dnew(n);
    for (size_t k = 0u; k < (size_t)n * 3u; k++) P[k] = pts[k];
    rcell cell;
    cell.f = (rface *)xcalloc(RF_MAXF * sizeof(rface));
    double *Wt = dnew(n);
    double n2 = 0.0;
    for (uint32_t i = 0u; i < n; i++) n2 += nu[i] * nu[i];
    ref_power(n, P, W, Ld, per, V, H, &cell);
    double res = 1.0;
    for (int it = 0; it < 60; it++) {
        double r2 = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            g[i] = nu[i] - V[i];
            r2 += g[i] * g[i];
        }
        res = sqrt(r2 / n2);
        if (res < 1e-12) break;
        // Pin the null space: replace the last equation by sum delta = 0.
        for (uint32_t j = 0u; j < n; j++) H[(size_t)(n - 1u) * n + j] = 1.0;
        g[n - 1u] = 0.0;
        CHECK(solve_dense(H, g, (int)n) == 0, "reference Newton solve");
        // Halve the step until every cell stays non-empty and the residual
        // falls.
        double alpha = 1.0;
        for (int k = 0; k < 30; k++, alpha *= 0.5) {
            for (uint32_t i = 0u; i < n; i++) Wt[i] = W[i] + alpha * g[i];
            ref_power(n, P, Wt, Ld, per, V, H, &cell);
            double t2 = 0.0, vmin = INFINITY;
            for (uint32_t i = 0u; i < n; i++) {
                t2 += (nu[i] - V[i]) * (nu[i] - V[i]);
                vmin = fmin(vmin, V[i]);
            }
            if (vmin > 0.0 && t2 < r2) break;
        }
        memcpy(W, Wt, n * sizeof(double));
    }
    free(Wt);
    CHECK(res < 1e-10, "reference SDOT converged: %.3g", res);
    double mw = 0.0;
    for (uint32_t i = 0u; i < n; i++) mw += W[i];
    for (uint32_t i = 0u; i < n; i++) W[i] -= mw / n;
    double maxrel = 0.0, sum = 0.0, sabs = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        maxrel = fmax(maxrel, fabs(vol[i] - nu[i]) / nu[i]);
        sum += psi[i];
        sabs += fabs(psi[i]);
    }
    const double ew = rel_l2_df(W, psi, n);
    CHECK(maxrel < 1e-3 && ew < 1e-4 && fabs(sum) <= 1e-5 * sabs,
          "sdot n=%u per=%d: max rel mass %.3g, psi vs double %.3g, sum %.3g",
          n, per, maxrel, ew, sum);
    CHECK(in.events == 1u && in.residual <= 1e-6f && in.iterations >= 1u &&
              in.cg_iters >= in.iterations &&
              fabs(in.totals[1] - maxrel) <= 1e-6 &&
              fabs(in.totals[0] - 1.0) <= 1e-5,
          "sdot info: events %u residual %g iterations %u cg %u", in.events,
          in.residual, in.iterations, in.cg_iters);
    free(cell.f);
    free(P);
    free(W);
    free(V);
    free(H);
    free(g);
    free(nu);
    free(pts);
    free(mass);
    free(psi);
    free(vol);
    return 0;
}

// Sites of seed 610 in a box of side 1, with mass peaked around the z axis.
static float *sdot_problem(uint32_t n, float **mass)
{
    const float L[3] = {1.0f, 1.0f, 1.0f};
    uint64_t s = 610u;
    float *pts = rand_sites(n, L, &s);
    float *m = fnew(n);
    double ms = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        const double x = pts[3u * i] - 0.5, y = pts[3u * i + 1u] - 0.5;
        m[i] = (float)(1.0 + 2.0 * exp(-8.0 * (x * x + y * y)));
        ms += m[i];
    }
    for (uint32_t i = 0u; i < n; i++) m[i] = (float)(m[i] / ms);
    *mass = m;
    return pts;
}

static int test_sdot(void)
{
    if (sdot_reference(120u, 0, 600u)) return 1;
    if (sdot_reference(120u, 1, 601u)) return 1;
    // A larger solve: convergence and the weights passed in as a start.
    const uint32_t n = 20000u;
    float *mass;
    float *pts = sdot_problem(n, &mass);
    float *w0 = fnew(n), *v0 = fnew(n);
    bm_voronoi_sdot_params sp = {{1.0f, 1.0f, 1.0f}, BM_VORONOI_FLAG_PERIODIC,
                                 30u, 400u, 1e-5f, 1e-4f, 0u};
    bm_voronoi_info in;
    CHECK(bm_cpu_voronoi_sdot3d_f32(n, pts, mass, w0, v0, &sp, &in) == BM_OK &&
              in.events == 1u && in.residual <= 1e-5f && in.totals[1] < 1e-3,
          "sdot large: events %u residual %g maxrel %g", in.events,
          in.residual, in.totals[1]);
    // Restarting from the solution takes no Newton step.
    CHECK(bm_cpu_voronoi_sdot3d_f32(n, pts, mass, w0, NULL, &sp, &in) ==
                  BM_OK &&
              in.iterations == 0u && in.events == 1u,
          "sdot warm start: %u steps", in.iterations);
    free(pts);
    free(mass);
    free(w0);
    free(v0);
    // Threads bit-identical to one thread. 5,000 sites still start one
    // worker per P-core, sharing 79 chunks of cells.
    const uint32_t m = 5000u;
    pts = sdot_problem(m, &mass);
    w0 = fnew(m);
    v0 = fnew(m);
    float *w1 = fnew(m), *v1 = fnew(m);
    CHECK(bm_cpu_voronoi_sdot3d_f32(m, pts, mass, w0, v0, &sp, &in) == BM_OK &&
              in.events == 1u && in.residual <= 1e-5f && in.totals[1] < 1e-3,
          "sdot threads: events %u residual %g maxrel %g", in.events,
          in.residual, in.totals[1]);
    sp.threads = 1u;
    CHECK(bm_cpu_voronoi_sdot3d_f32(m, pts, mass, w1, v1, &sp, NULL) == BM_OK,
          "sdot one thread");
    CHECK(memcmp(w0, w1, m * 4u) == 0 && memcmp(v0, v1, m * 4u) == 0,
          "sdot threads bit-identical");
    free(pts);
    free(mass);
    free(w0);
    free(w1);
    free(v0);
    free(v1);
    return 0;
}

// ---------------------------------------------------------------------------
// EDT: exact against brute force
// ---------------------------------------------------------------------------

static int edt_brute(const uint8_t *mask, const bm_voronoi_edt_params *p,
                     float *dist, uint32_t *idx)
{
    uint64_t W[3];
    int32_t e;
    if (bm_voronoi_edt_metric(p, W, &e) != BM_OK) return 1;
    const uint32_t nx = p->dims[0], ny = p->dims[1], nz = p->dims[2];
    const size_t N = (size_t)nx * ny * nz;
    uint32_t *feat = unew(N);
    size_t nf = 0u;
    for (size_t v = 0u; v < N; v++) {
        if (mask[v]) feat[nf++] = (uint32_t)v;
    }
    for (size_t v = 0u; v < N; v++) {
        const int64_t x = (int64_t)(v % nx), y = (int64_t)((v / nx) % ny),
                      z = (int64_t)(v / ((size_t)nx * ny));
        uint64_t best = UINT64_MAX;
        uint32_t bi = BM_VORONOI_NONE;
        for (size_t f = 0u; f < nf; f++) {
            const uint32_t u = feat[f];
            const int64_t dx = (int64_t)(u % nx) - x,
                          dy = (int64_t)((u / nx) % ny) - y,
                          dz = (int64_t)(u / ((size_t)nx * ny)) - z;
            const uint64_t d2 = W[0] * (uint64_t)(dx * dx) +
                                W[1] * (uint64_t)(dy * dy) +
                                W[2] * (uint64_t)(dz * dz);
            if (d2 < best) {
                best = d2;
                bi = u;
            }
        }
        dist[v] = nf ? bm_voronoi_edt_to_f32(best, e) : INFINITY;
        idx[v] = bi;
    }
    free(feat);
    return 0;
}

static int edt_case(uint32_t nx, uint32_t ny, uint32_t nz, double frac,
                    const float h[3], uint64_t seed, const char *tag)
{
    const size_t N = (size_t)nx * ny * nz;
    uint8_t *mask = (uint8_t *)xcalloc(N);
    uint64_t s = seed;
    for (size_t v = 0u; v < N; v++) {
        mask[v] = rng_u01(&s) < frac ? (uint8_t)(1u + rng_next(&s) % 255u) : 0u;
    }
    if (frac < 0.0) mask[N / 2u] = 1u;
    float *d0 = fnew(N), *d1 = fnew(N), *d2 = fnew(N);
    uint32_t *i0 = unew(N), *i1 = unew(N), *i2 = unew(N);
    bm_voronoi_edt_params p = {{nx, ny, nz}, {h[0], h[1], h[2]}, 1u, 0u};
    CHECK(edt_brute(mask, &p, d0, i0) == 0, "%s brute", tag);
    bm_voronoi_info in;
    CHECK(bm_cpu_voronoi_edt3d_f32(mask, d1, i1, &p, &in) == BM_OK, "%s", tag);
    p.threads = 0u;
    CHECK(bm_cpu_voronoi_edt3d_f32(mask, d2, i2, &p, NULL) == BM_OK,
          "%s threads", tag);
    size_t bad = 0u, first = N;
    for (size_t v = 0u; v < N; v++) {
        if (memcmp(&d0[v], &d1[v], 4u) != 0 || i0[v] != i1[v]) {
            if (first == N) first = v;
            bad++;
        }
    }
    CHECK(bad == 0u, "%s: %zu voxels differ from brute force, first %zu: "
                     "%.9g/%u vs %.9g/%u",
          tag, bad, first, first < N ? d1[first] : 0.0f,
          first < N ? i1[first] : 0u, first < N ? d0[first] : 0.0f,
          first < N ? i0[first] : 0u);
    CHECK(memcmp(d1, d2, N * 4u) == 0 && memcmp(i1, i2, N * 4u) == 0,
          "%s threads bit-identical", tag);
    double feat = 0.0, mx = 0.0, sum = 0.0;
    for (size_t v = 0u; v < N; v++) {
        feat += mask[v] != 0u;
        if (isfinite(d0[v])) {
            mx = fmax(mx, d0[v]);
            sum += d0[v];
        }
    }
    CHECK(in.totals[0] == feat && in.totals[1] == mx &&
              fabs(in.totals[2] - sum) <= 1e-9 * (sum + 1.0) &&
              in.cpu_items == N,
          "%s info", tag);
    free(mask);
    free(d0);
    free(d1);
    free(d2);
    free(i0);
    free(i1);
    free(i2);
    return 0;
}

static int test_edt(void)
{
    // The metric: the largest weight in [2^37, 2^38), the others rounded.
    bm_voronoi_edt_params p = {{4u, 4u, 4u}, {0.7f, 1.3f, 2.1f}, 1u, 0u};
    uint64_t W[3];
    int32_t e = 0;
    CHECK(bm_voronoi_edt_metric(&p, W, &e) == BM_OK, "metric");
    CHECK(W[2] >= (1ull << 37) && W[2] < (1ull << 38), "metric top %llu",
          (unsigned long long)W[2]);
    for (int a = 0; a < 3; a++) {
        const double ex = ldexp((double)p.spacing[a] * p.spacing[a], e);
        CHECK(fabs((double)W[a] - ex) <= 0.5, "metric weight %d", a);
    }
    // Conversion: the float nearest the exact value, ties to even.
    CHECK(bm_voronoi_edt_to_f32(0u, 0) == 0.0f, "to_f32 0");
    CHECK(bm_voronoi_edt_to_f32((1ull << 24) + 1u, 0) == 16777216.0f,
          "to_f32 tie to even down");
    CHECK(bm_voronoi_edt_to_f32((1ull << 24) + 3u, 0) == 16777220.0f,
          "to_f32 tie to even up");
    CHECK(bm_voronoi_edt_to_f32((1ull << 60) + (1ull << 36) + 1u, 60) ==
              1.0f + 0x1.0p-23f,
          "to_f32 sticky bit");
    CHECK(bm_voronoi_edt_to_f32((1ull << 60) + (1ull << 36), 60) == 1.0f,
          "to_f32 exact tie");
    CHECK(bm_voronoi_edt_to_f32(3u, 2) == 0.75f, "to_f32 scale");
    for (uint64_t k = 1u, s = 77u; k < 2000u; k++) {
        const uint64_t v = rng_next(&s) >> (k % 40u);
        const int32_t sh = (int32_t)(k % 50u);
        CHECK(bm_voronoi_edt_to_f32(v, sh) ==
                  (v < (1ull << 53) ? (float)ldexp((double)v, -sh)
                                    : bm_voronoi_edt_to_f32(v, sh)),
              "to_f32 %llu", (unsigned long long)v);
    }

    const float h1[3] = {1.0f, 1.0f, 1.0f};
    const float ha[3] = {0.7f, 1.3f, 2.1f};
    const float hb[3] = {1.0f, 1024.0f, 3.0f};
    if (edt_case(17u, 13u, 11u, 0.02, h1, 701u, "h = 1 spacing ties")) return 1;
    if (edt_case(17u, 13u, 11u, 0.02, ha, 702u, "anisotropic")) return 1;
    if (edt_case(9u, 31u, 6u, 0.3, hb, 703u, "extreme ratio")) return 1;
    if (edt_case(16u, 16u, 16u, 0.0, h1, 704u, "empty")) return 1;
    if (edt_case(8u, 8u, 8u, 1.1, ha, 705u, "all features")) return 1;
    if (edt_case(21u, 19u, 23u, -1.0, ha, 706u, "single seed")) return 1;
    if (edt_case(1u, 1u, 1u, 1.1, h1, 707u, "one voxel")) return 1;
    if (edt_case(1u, 1u, 1u, 0.0, h1, 708u, "one empty voxel")) return 1;
    if (edt_case(300u, 1u, 1u, 0.01, h1, 709u, "x line")) return 1;
    if (edt_case(1u, 1u, 300u, 0.01, ha, 710u, "z line")) return 1;
    if (edt_case(64u, 48u, 40u, 0.0005, ha, 711u, "sparse")) return 1;
    if (edt_case(2048u, 3u, 2u, 0.002, h1, 712u, "longest rows")) return 1;
    // Many-equidistant ties: features on a coarse lattice.
    {
        const uint32_t n = 24u;
        const size_t N = (size_t)n * n * n;
        uint8_t *mask = (uint8_t *)xcalloc(N);
        for (size_t v = 0u; v < N; v++) {
            const uint32_t x = (uint32_t)(v % n), y = (uint32_t)((v / n) % n),
                           z = (uint32_t)(v / (n * n));
            mask[v] = (x % 6u == 0u && y % 6u == 0u && z % 6u == 0u);
        }
        float *d0 = fnew(N), *d1 = fnew(N);
        uint32_t *i0 = unew(N), *i1 = unew(N);
        bm_voronoi_edt_params q = {{n, n, n}, {1.0f, 1.0f, 1.0f}, 0u, 0u};
        CHECK(edt_brute(mask, &q, d0, i0) == 0, "lattice brute");
        CHECK(bm_cpu_voronoi_edt3d_f32(mask, d1, i1, &q, NULL) == BM_OK,
              "lattice");
        CHECK(memcmp(d0, d1, N * 4u) == 0 && memcmp(i0, i1, N * 4u) == 0,
              "lattice ties: smallest index");
        free(mask);
        free(d0);
        free(d1);
        free(i0);
        free(i1);
    }
    return 0;
}

// Multi-threaded EDT at large sizes against one thread (worker stacks).
static int test_edt_threads_large(void)
{
    const uint32_t nx = 384u, ny = 256u, nz = 160u;
    const size_t N = (size_t)nx * ny * nz;
    uint8_t *mask = (uint8_t *)xcalloc(N);
    uint64_t s = 720u;
    for (size_t v = 0u; v < N; v++) mask[v] = rng_u01(&s) < 1e-4;
    float *d1 = fnew(N), *d2 = fnew(N);
    uint32_t *i1 = unew(N), *i2 = unew(N);
    bm_voronoi_edt_params p = {{nx, ny, nz}, {0.5f, 0.8f, 1.6f}, 1u, 0u};
    CHECK(bm_cpu_voronoi_edt3d_f32(mask, d1, i1, &p, NULL) == BM_OK, "edt 1");
    p.threads = 0u;
    CHECK(bm_cpu_voronoi_edt3d_f32(mask, d2, i2, &p, NULL) == BM_OK, "edt 0");
    CHECK(memcmp(d1, d2, N * 4u) == 0 && memcmp(i1, i2, N * 4u) == 0,
          "edt large threads bit-identical");
    // Spot checks against brute force on sampled voxels.
    uint64_t W[3];
    int32_t e;
    CHECK(bm_voronoi_edt_metric(&p, W, &e) == BM_OK, "metric");
    uint32_t *feat = unew(N);
    size_t nf = 0u;
    for (size_t v = 0u; v < N; v++) {
        if (mask[v]) feat[nf++] = (uint32_t)v;
    }
    for (int k = 0; k < 400; k++) {
        const size_t v = rng_next(&s) % N;
        const int64_t x = (int64_t)(v % nx), y = (int64_t)((v / nx) % ny),
                      z = (int64_t)(v / ((size_t)nx * ny));
        uint64_t best = UINT64_MAX;
        uint32_t bi = BM_VORONOI_NONE;
        for (size_t f = 0u; f < nf; f++) {
            const uint32_t u = feat[f];
            const int64_t dx = (int64_t)(u % nx) - x,
                          dy = (int64_t)((u / nx) % ny) - y,
                          dz = (int64_t)(u / ((size_t)nx * ny)) - z;
            const uint64_t d2 = W[0] * (uint64_t)(dx * dx) +
                                W[1] * (uint64_t)(dy * dy) +
                                W[2] * (uint64_t)(dz * dz);
            if (d2 < best) {
                best = d2;
                bi = u;
            }
        }
        CHECK(d2[v] == bm_voronoi_edt_to_f32(best, e) && i2[v] == bi,
              "edt large voxel %zu", v);
    }
    free(feat);
    free(mask);
    free(d1);
    free(d2);
    free(i1);
    free(i2);
    return 0;
}

// The largest site count on every worker: cells with all outputs.
static int test_cells_max_sites(void)
{
    const uint32_t n = BM_VORONOI_MAX_SITES;
    const float L[3] = {1.0f, 1.0f, 1.0f};
    uint64_t s = 800u;
    float *pts = rand_sites(n, L, &s);
    cells_buf b;
    cb_make(&b, n, 0u);
    bm_voronoi_info in;
    CHECK(run_cells(n, pts, NULL, &b, L, BM_VORONOI_FLAG_PERIODIC, 0u, &in) ==
              BM_OK,
          "max sites");
    if (cells_invariants(&b, &in, 1.0, "max sites")) return 1;
    cb_free(&b);
    free(pts);
    return 0;
}

// ---------------------------------------------------------------------------
// 4 concurrent CPU callers against serial results
// ---------------------------------------------------------------------------

typedef struct cpu_case {
    uint32_t n;
    float *pts, *w, *mass;
    uint8_t *mask;
    bm_voronoi_edt_params ep;
    cells_buf ref;
    float *r_cvt, *r_psi, *r_dist;
    uint32_t *r_idx;
    int fails;
} cpu_case;

static int cpu_case_run(cpu_case *c, uint32_t threads, cells_buf *b,
                        float *cvt, float *psi, float *dist, uint32_t *idx)
{
    const float L[3] = {1.0f, 1.0f, 1.0f};
    if (run_cells(c->n, c->pts, c->w, b, L, BM_VORONOI_FLAG_PERIODIC, threads,
                  NULL) != BM_OK) {
        return 1;
    }
    float *vo = fnew(c->n);
    bm_voronoi_cvt_params cp = {{1, 1, 1}, 0u, 3u, 1.0f, threads};
    bm_status st = bm_cpu_voronoi_cvt3d_f32(c->n, c->pts, cvt, vo, NULL, &cp,
                                            NULL);
    memset(psi, 0, c->n * 4u);
    bm_voronoi_sdot_params sp = {{1, 1, 1}, 0u, 8u, 200u, 1e-5f, 1e-3f,
                                 threads};
    if (st == BM_OK) {
        st = bm_cpu_voronoi_sdot3d_f32(c->n, c->pts, c->mass, psi, vo, &sp,
                                       NULL);
    }
    bm_voronoi_edt_params ep = c->ep;
    ep.threads = threads;
    if (st == BM_OK) st = bm_cpu_voronoi_edt3d_f32(c->mask, dist, idx, &ep, NULL);
    free(vo);
    return st != BM_OK;
}

static void *cpu_worker(void *arg)
{
    cpu_case *c = (cpu_case *)arg;
    const size_t N = (size_t)c->ep.dims[0] * c->ep.dims[1] * c->ep.dims[2];
    cells_buf b;
    cb_make(&b, c->n, 48u);
    float *cvt = fnew((size_t)c->n * 3u), *psi = fnew(c->n), *dist = fnew(N);
    uint32_t *idx = unew(N);
    for (int it = 0; it < 2; it++) {
        if (cpu_case_run(c, 2u, &b, cvt, psi, dist, idx) ||
            !cb_equal(&b, &c->ref) ||
            memcmp(cvt, c->r_cvt, (size_t)c->n * 12u) != 0 ||
            memcmp(psi, c->r_psi, c->n * 4u) != 0 ||
            memcmp(dist, c->r_dist, N * 4u) != 0 ||
            memcmp(idx, c->r_idx, N * 4u) != 0) {
            c->fails++;
        }
    }
    cb_free(&b);
    free(cvt);
    free(psi);
    free(dist);
    free(idx);
    return NULL;
}

static int test_cpu_4thread_tsan(void)
{
    cpu_case cs[4];
    pthread_t th[4];
    const float L[3] = {1.0f, 1.0f, 1.0f};
    for (int i = 0; i < 4; i++) {
        cpu_case *c = &cs[i];
        memset(c, 0, sizeof *c);
        uint64_t s = 900u + (uint64_t)i;
        c->n = 3000u + 500u * (uint32_t)i;
        c->pts = rand_sites(c->n, L, &s);
        c->w = fnew(c->n);
        c->mass = fnew(c->n);
        for (uint32_t k = 0u; k < c->n; k++) {
            c->w[k] = (float)((rng_u01(&s) - 0.5) * 1e-3);
            c->mass[k] = 1.0f / (float)c->n;
        }
        c->ep = (bm_voronoi_edt_params){
            {40u + (uint32_t)i, 36u, 30u}, {1.0f, 1.5f, 0.75f}, 0u, 0u};
        const size_t N = (size_t)c->ep.dims[0] * 36u * 30u;
        c->mask = (uint8_t *)xcalloc(N);
        for (size_t v = 0u; v < N; v++) c->mask[v] = rng_u01(&s) < 0.003;
        cb_make(&c->ref, c->n, 48u);
        c->r_cvt = fnew((size_t)c->n * 3u);
        c->r_psi = fnew(c->n);
        c->r_dist = fnew(N);
        c->r_idx = unew(N);
        CHECK(cpu_case_run(c, 1u, &c->ref, c->r_cvt, c->r_psi, c->r_dist,
                           c->r_idx) == 0,
              "serial run %d", i);
    }
    for (int i = 0; i < 4; i++) {
        CHECK(pthread_create(&th[i], NULL, cpu_worker, &cs[i]) == 0,
              "pthread_create");
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    for (int i = 0; i < 4; i++) {
        cpu_case *c = &cs[i];
        CHECK(c->fails == 0, "caller %d", i);
        free(c->pts);
        free(c->w);
        free(c->mass);
        free(c->mask);
        cb_free(&c->ref);
        free(c->r_cvt);
        free(c->r_psi);
        free(c->r_dist);
        free(c->r_idx);
    }
    return 0;
}

static int test_tiny_scale_cells_and_sdot(void)
{
    const float L[3] = {1.0e-3f, 1.0e-3f, 1.0e-3f};
    const double vol_box = box_vol(L);
    const uint32_t n = 128u;
    uint64_t s = 1777u;
    float *pts = rand_sites(n, L, &s);
    // Four sites 1e-13 apart near 1e-12: unscaled det ~ 1e-39 underflows float.
    pts[0] = 1.0e-12f;
    pts[1] = 1.0e-12f;
    pts[2] = 1.0e-12f;
    pts[3] = 1.1e-12f;
    pts[4] = 1.0e-12f;
    pts[5] = 1.0e-12f;
    pts[6] = 1.0e-12f;
    pts[7] = 1.1e-12f;
    pts[8] = 1.0e-12f;
    pts[9] = 1.0e-12f;
    pts[10] = 1.0e-12f;
    pts[11] = 1.1e-12f;
    cells_buf b;
    cb_make(&b, n, 64u);
    bm_voronoi_info in;
    CHECK(run_cells(n, pts, NULL, &b, L, 0u, 0u, &in) == BM_OK,
          "tiny-scale tight-cluster cells");
    if (cells_invariants(&b, &in, vol_box, "tiny-scale tight-cluster")) {
        cb_free(&b);
        free(pts);
        return 1;
    }
    CHECK(b.vol[0] > 0.0f && isfinite(b.vol[0]),
          "tight-cluster site 0 finite volume");
    cb_free(&b);
    free(pts);

    // Tiny-box SDOT: Vol = 1e-9, residuals ~ 1e-15 so r . z approaches float
    // underflow.
    pts = rand_sites(n, L, &s);
    float *mass = fnew(n);
    double ms = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        mass[i] = (float)(0.8 + 0.4 * rng_u01(&s));
        ms += mass[i];
    }
    for (uint32_t i = 0u; i < n; i++) {
        mass[i] = (float)(mass[i] * vol_box / ms);
    }
    float *psi = fnew(n), *vo = fnew(n);
    bm_voronoi_sdot_params sp = {{L[0], L[1], L[2]}, 0u, 24u, 300u,
                                 1e-5f,              1e-4f, 0u};
    CHECK(bm_cpu_voronoi_sdot3d_f32(n, pts, mass, psi, vo, &sp, &in) == BM_OK,
          "tiny-box cpu sdot");
    for (uint32_t i = 0u; i < n; i++) {
        CHECK(isfinite(psi[i]) && isfinite(vo[i]) && vo[i] > 0.0f,
              "tiny-box cpu sdot finite %u", i);
    }
    CHECK(in.events == 1u && in.residual <= 1e-5f,
          "tiny-box cpu sdot converged: events %u res %g", in.events,
          in.residual);
    free(pts);
    free(mass);
    free(psi);
    free(vo);
    return 0;
}

static int run_hw_suite(void);

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        return run_hw_suite();
    }
    RUN(test_validators);
    RUN(test_lattices);
    RUN(test_reference_cells);
    RUN(test_partition_and_threads);
    RUN(test_degenerate_cells);
    RUN(test_tiny_scale_cells_and_sdot);
    RUN(test_power_derivatives);
    RUN(test_cvt);
    RUN(test_sdot);
    RUN(test_edt);
    RUN(test_edt_threads_large);
    RUN(test_cells_max_sites);
    RUN(test_cpu_4thread_tsan);
    if (g_fails != 0) return 1;
    printf("test_voronoi: all non-hw checks passed\n");
    return 0;
}

// ---------------------------------------------------------------------------
// Hardware tests
// ---------------------------------------------------------------------------

#define BR(x) ((__bridge void *)(x))

static id<MTLBuffer> shb(id<MTLDevice> d, const void *src, size_t bytes)
{
    id<MTLBuffer> b = [d newBufferWithLength:(bytes > 0u ? bytes : 4u)
                                     options:MTLResourceStorageModeShared];
    if (b != nil) {
        memset(b.contents, 0, b.length);
        if (src != NULL) memcpy(b.contents, src, bytes);
    }
    return b;
}

static id<MTLBuffer> pvb(id<MTLDevice> d, id<MTLCommandQueue> q,
                         const void *src, size_t bytes)
{
    const size_t len = bytes > 0u ? bytes : 4u;
    id<MTLBuffer> b = [d newBufferWithLength:len
                                     options:MTLResourceStorageModePrivate];
    id<MTLBuffer> s = shb(d, src, len < bytes ? len : bytes);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:s sourceOffset:0 toBuffer:b destinationOffset:0
                  size:len];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return b;
}

static void rdb(id<MTLDevice> d, id<MTLCommandQueue> q, id<MTLBuffer> b,
                void *dst, size_t bytes)
{
    if (b.storageMode != MTLStorageModePrivate) {
        memcpy(dst, b.contents, bytes);
        return;
    }
    id<MTLBuffer> s = shb(d, NULL, b.length);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:b sourceOffset:0 toBuffer:s destinationOffset:0
                  size:b.length];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, s.contents, bytes);
}

static id<MTLBuffer> mkb(id<MTLDevice> d, id<MTLCommandQueue> q, int priv,
                         const void *src, size_t bytes)
{
    return priv ? pvb(d, q, src, bytes) : shb(d, src, bytes);
}

static bm_voronoi_buf vb(id<MTLBuffer> b, size_t off)
{
    bm_voronoi_buf r = {b != nil ? BR(b) : NULL, off};
    return r;
}

static bm_gpu_voronoi *mk_ctx(id<MTLDevice> dev, id<MTLCommandQueue> q,
                              bm_voronoi_mode mode)
{
    bm_gpu_voronoi *ctx = NULL;
    char msg[512] = {0};
    if (bm_gpu_voronoi_create(BR(dev), BR(q), mode, &ctx, msg, sizeof msg) !=
        BM_OK) {
        fprintf(stderr, "bm_gpu_voronoi_create: %s\n", msg);
        return NULL;
    }
    return ctx;
}

static const char *mode_name(bm_voronoi_mode m)
{
    return m == BM_VORONOI_GPU      ? "GPU"
           : m == BM_VORONOI_CPU    ? "CPU"
           : m == BM_VORONOI_HETERO ? "HETERO"
                                    : "AUTO";
}

// Output bit k of a want mask: volume, centroid, area, moment, topo, nbr,
// nbr_area, nbr_hess.
#define W_ALL 0xFFu
#define W_BASE 0x1Fu

static size_t out_bytes(int k, uint32_t n, uint32_t mx)
{
    static const size_t per[8] = {4u, 12u, 4u, 4u, 16u, 4u, 4u, 4u};
    return (size_t)n * per[k] * (k >= 5 ? mx : 1u);
}

static void *cb_slot(cells_buf *b, int k)
{
    void *s[8] = {b->vol,  b->cen, b->area,  b->mom,
                  b->topo, b->nbr, b->narea, b->nhess};
    return s[k];
}

// The cells (weights optional) through ctx with outputs in Metal buffers,
// read back into out.
static bm_status gpu_cells(bm_gpu_voronoi *ctx, id<MTLDevice> dev,
                           id<MTLCommandQueue> q, uint32_t n, const float *s,
                           const float *w, cells_buf *out, uint32_t want,
                           const float L[3], uint32_t flags, int priv,
                           bm_voronoi_info *info)
{
    bm_status st;
    @autoreleasepool {
        id<MTLBuffer> sb = mkb(dev, q, priv, s, (size_t)n * 12u);
        id<MTLBuffer> wb = w != NULL ? mkb(dev, q, priv, w, (size_t)n * 4u)
                                     : nil;
        id<MTLBuffer> ob[8];
        bm_voronoi_gpu_cells_out go;
        memset(&go, 0, sizeof go);
        bm_voronoi_buf *slot[8] = {&go.volume, &go.centroid, &go.area,
                                   &go.moment, &go.topo,     &go.nbr,
                                   &go.nbr_area, &go.nbr_hess};
        for (int k = 0; k < 8; k++) {
            ob[k] = nil;
            if (!(want & (1u << k)) || (k >= 5 && out->mx == 0u)) continue;
            ob[k] = mkb(dev, q, priv, NULL, out_bytes(k, n, out->mx));
            *slot[k] = vb(ob[k], 0u);
        }
        bm_voronoi_params p = {{L[0], L[1], L[2]}, flags, out->mx, 0u};
        st = w != NULL ? bm_gpu_voronoi_power3d_f32(ctx, n, vb(sb, 0u),
                                                    vb(wb, 0u), &go, &p, info)
                       : bm_gpu_voronoi_cells3d_f32(ctx, n, vb(sb, 0u), &go,
                                                    &p, info);
        if (st == BM_OK) {
            for (int k = 0; k < 8; k++) {
                if (ob[k] != nil) {
                    rdb(dev, q, ob[k], cb_slot(out, k),
                        out_bytes(k, n, out->mx));
                }
            }
        }
    }
    return st;
}

// GPU cells against the CPU: volumes, centroids, areas and moments to float
// rounding, the same counts on all but a few near-degenerate cells, and
// per-neighbour face sums within 1e-4 of the cell's area.
static int cells_close(const cells_buf *r, const cells_buf *g, uint32_t want,
                       double vol, const char *tag)
{
    const uint32_t n = r->n;
    const double ev = rel_l2_ff(r->vol, g->vol, n);
    CHECK(ev < 1e-5, "%s volume rel_l2 %.3g", tag, ev);
    for (uint32_t i = 0u; i < n; i++) {
        CHECK(fabs((double)r->vol[i] - g->vol[i]) <=
                  2e-4 * r->vol[i] + 1e-6 * vol / n,
              "%s volume %u: %.9g vs %.9g", tag, i, g->vol[i], r->vol[i]);
    }
    if (want & 2u) {
        // First moments V c: the centroid of a nearly empty power cell
        // moves with the last bits of its volume.
        double e2 = 0.0, r2 = 0.0;
        for (size_t k = 0u; k < (size_t)n * 3u; k++) {
            const double a = (double)r->vol[k / 3u] * r->cen[k];
            const double b = (double)g->vol[k / 3u] * g->cen[k];
            e2 += (a - b) * (a - b);
            r2 += a * a;
        }
        CHECK(sqrt(e2 / r2) < 1e-5, "%s first moment rel_l2 %.3g", tag,
              sqrt(e2 / r2));
    }
    if (want & 4u) {
        CHECK(rel_l2_ff(r->area, g->area, n) < 1e-5, "%s area", tag);
    }
    if (want & 8u) {
        CHECK(rel_l2_ff(r->mom, g->mom, n) < 1e-5, "%s moment", tag);
    }
    if (want & 16u) {
        uint32_t mis = 0u;
        for (uint32_t i = 0u; i < n; i++) {
            mis += memcmp(r->topo + 4u * i, g->topo + 4u * i, 16u) != 0;
        }
        CHECK(mis <= n / 200u + 4u, "%s %u cells with other counts", tag,
              mis);
    }
    if ((want & 0x30u) == 0x30u && r->mx > 0u && (want & 0x40u)) {
        // A sliver one side keeps and the other reports empty differs by
        // its whole faces, far below the typical face area.
        const double slack = 1e-5 * pow(vol / n, 2.0 / 3.0);
        for (uint32_t i = 0u; i < n; i++) {
            const uint32_t *rows[2] = {r->nbr + (size_t)i * r->mx,
                                       g->nbr + (size_t)i * g->mx};
            const uint32_t cnt[2] = {r->topo[4u * i + 3u],
                                     g->topo[4u * i + 3u]};
            for (int side = 0; side < 2; side++) {
                for (uint32_t e = 0u; e < cnt[side]; e++) {
                    const uint32_t j = rows[side][e];
                    const double a = row_sum(r, r->narea, i, j);
                    const double b = row_sum(g, g->narea, i, j);
                    CHECK(fabs(a - b) <= 1e-4 * r->area[i] + slack,
                          "%s face %u-%u: %.9g vs %.9g", tag, i, j, b, a);
                }
            }
        }
    }
    return 0;
}

typedef struct cells_case {
    uint32_t n, mx, want, flags;
    int power;
    float L[3];
} cells_case;

static int hw_cells_cases(bm_gpu_voronoi *ctx, id<MTLDevice> dev,
                          id<MTLCommandQueue> q, int priv, const char *mtag)
{
    static const cells_case cs[] = {
        {40000u, 64u, W_ALL, 0u, 0, {1.0f, 1.0f, 1.0f}},
        {40000u, 0u, 0x3u, BM_VORONOI_FLAG_PERIODIC, 0, {2.0f, 1.0f, 0.5f}},
        {30000u, 64u, W_ALL, 0u, 1, {1.0f, 0.7f, 1.3f}},
        {30000u, 48u, W_ALL, BM_VORONOI_FLAG_PERIODIC, 1, {1.0f, 1.0f, 1.0f}},
        {9000u, 128u, 0x71u, BM_VORONOI_FLAG_PERIODIC, 0, {1.0f, 1.0f, 1.0f}},
        {700u, 64u, W_ALL, 0u, 1, {1.0f, 1.0f, 1.0f}},
        {5u, 48u, W_ALL, BM_VORONOI_FLAG_PERIODIC, 0, {1.0f, 1.0f, 1.0f}},
        {1u, 8u, W_ALL, 0u, 1, {1.0f, 2.0f, 3.0f}},
        {20000u, 64u, W_ALL, 0u, 0, {1.0e4f, 1.0e4f, 1.0e4f}},
        {20000u, 64u, W_ALL, BM_VORONOI_FLAG_PERIODIC, 1,
         {1.0e-3f, 1.0e-3f, 1.0e-3f}},
    };
    for (size_t k = 0u; k < sizeof cs / sizeof cs[0]; k++) {
        const cells_case *c = &cs[k];
        char tag[96];
        snprintf(tag, sizeof tag, "%s%s cells case %zu", mtag,
                 priv ? " private" : "", k);
        uint64_t s = 1000u + k;
        float *pts = rand_sites(c->n, c->L, &s);
        float *w = NULL;
        if (c->power) {
            const double h2 = pow(box_vol(c->L) / c->n, 2.0 / 3.0);
            w = fnew(c->n);
            for (uint32_t i = 0u; i < c->n; i++) {
                w[i] = (float)((rng_u01(&s) - 0.5) * 0.8 * h2);
            }
        }
        cells_buf r, g;
        cb_make(&r, c->n, c->mx);
        cb_make(&g, c->n, c->mx);
        bm_voronoi_info ri, gi;
        const bm_status cs_st = run_cells(c->n, pts, w, &r, c->L, c->flags, 0u,
                                          &ri);
        CHECK(cs_st == BM_OK, "%s cpu %d", tag, cs_st);
        memset(&gi, 0xFF, sizeof gi);
        const bm_status st = gpu_cells(ctx, dev, q, c->n, pts, w, &g, c->want,
                                       c->L, c->flags, priv, &gi);
        CHECK(st == BM_OK, "%s status %d", tag, st);
        CHECK(gi.gpu_items + gi.cpu_items == c->n, "%s items %u + %u", tag,
              gi.gpu_items, gi.cpu_items);
        if (cells_close(&r, &g, c->want, box_vol(c->L), tag)) return 1;
        if (c->want == W_ALL) {
            if (cells_invariants(&g, &gi, box_vol(c->L), tag)) return 1;
            if (reciprocity(&g, tag)) return 1;
        }
        CHECK(fabs(gi.totals[0] - ri.totals[0]) <= 1e-5 * box_vol(c->L) &&
                  fabs(gi.totals[1] - ri.totals[1]) <= 1e-5 * ri.totals[1] &&
                  fabs(gi.totals[2] - ri.totals[2]) <= 1e-4 * ri.totals[2],
              "%s totals vs CPU", tag);
        cb_free(&r);
        cb_free(&g);
        free(pts);
        free(w);
    }
    return 0;
}

// EDT through ctx, bit-identical to the CPU.
static int hw_edt_case(bm_gpu_voronoi *ctx, id<MTLDevice> dev,
                       id<MTLCommandQueue> q, int priv, uint32_t nx,
                       uint32_t ny, uint32_t nz, double frac, const float h[3],
                       uint64_t seed, const char *tag)
{
    const size_t N = (size_t)nx * ny * nz;
    uint8_t *mask = (uint8_t *)xcalloc(N);
    uint64_t s = seed;
    for (size_t v = 0u; v < N; v++) {
        mask[v] = rng_u01(&s) < frac ? (uint8_t)(1u + rng_next(&s) % 255u) : 0u;
    }
    if (frac < 0.0) mask[N / 3u] = 7u;
    float *d0 = fnew(N), *d1 = fnew(N);
    uint32_t *i0 = unew(N), *i1 = unew(N);
    bm_voronoi_edt_params p = {{nx, ny, nz}, {h[0], h[1], h[2]}, 0u, 0u};
    bm_voronoi_info ri, gi;
    CHECK(bm_cpu_voronoi_edt3d_f32(mask, d0, i0, &p, &ri) == BM_OK, "%s cpu",
          tag);
    bm_status st;
    @autoreleasepool {
        id<MTLBuffer> mb = mkb(dev, q, priv, mask, N);
        id<MTLBuffer> db = mkb(dev, q, priv, NULL, N * 4u);
        id<MTLBuffer> ib = mkb(dev, q, priv, NULL, N * 4u);
        st = bm_gpu_voronoi_edt3d_f32(ctx, vb(mb, 0u), vb(db, 0u), vb(ib, 0u),
                                      &p, &gi);
        if (st == BM_OK) {
            rdb(dev, q, db, d1, N * 4u);
            rdb(dev, q, ib, i1, N * 4u);
        }
    }
    CHECK(st == BM_OK, "%s status %d", tag, st);
    size_t bad = 0u, first = N;
    for (size_t v = 0u; v < N; v++) {
        if (memcmp(&d0[v], &d1[v], 4u) != 0 || i0[v] != i1[v]) {
            if (first == N) first = v;
            bad++;
        }
    }
    CHECK(bad == 0u, "%s: %zu voxels differ, first %zu: %.9g/%u vs %.9g/%u",
          tag, bad, first, first < N ? d1[first] : 0.0f,
          first < N ? i1[first] : 0u, first < N ? d0[first] : 0.0f,
          first < N ? i0[first] : 0u);
    CHECK(gi.gpu_items + gi.cpu_items == N && gi.totals[0] == ri.totals[0] &&
              gi.totals[1] == ri.totals[1] &&
              fabs(gi.totals[2] - ri.totals[2]) <=
                  1e-9 * (ri.totals[2] + 1.0),
          "%s info: items %u+%u totals %g %g %g vs %g %g %g", tag,
          gi.gpu_items, gi.cpu_items, gi.totals[0], gi.totals[1],
          gi.totals[2], ri.totals[0], ri.totals[1], ri.totals[2]);
    free(mask);
    free(d0);
    free(d1);
    free(i0);
    free(i1);
    return 0;
}

static int hw_edt_cases(bm_gpu_voronoi *ctx, id<MTLDevice> dev,
                        id<MTLCommandQueue> q, int priv, const char *mtag)
{
    const float h1[3] = {1.0f, 1.0f, 1.0f};
    const float ha[3] = {0.7f, 1.3f, 2.1f};
    const float hb[3] = {3.0f, 1.0f, 1024.0f};
    char tag[96];
#define EDT_CASE(nx, ny, nz, fr, h, sd, name)                                  \
    do {                                                                       \
        snprintf(tag, sizeof tag, "%s%s edt %s", mtag,                         \
                 priv ? " private" : "", name);                                \
        if (hw_edt_case(ctx, dev, q, priv, nx, ny, nz, fr, h, sd, tag))        \
            return 1;                                                          \
    } while (0)
    EDT_CASE(96u, 80u, 72u, 1e-3, ha, 1100u, "sparse anisotropic");
    EDT_CASE(96u, 80u, 72u, 0.2, h1, 1101u, "dense h = 1 ties");
    EDT_CASE(64u, 64u, 64u, 0.0, ha, 1102u, "empty");
    EDT_CASE(40u, 30u, 20u, 1.1, h1, 1103u, "all features");
    EDT_CASE(77u, 65u, 53u, -1.0, ha, 1104u, "single seed");
    EDT_CASE(2048u, 3u, 2u, 0.002, h1, 1105u, "longest rows");
    EDT_CASE(1u, 1u, 300u, 0.01, hb, 1106u, "z line");
    EDT_CASE(1u, 1u, 1u, 1.1, h1, 1107u, "one voxel");
    EDT_CASE(160u, 96u, 130u, 2e-4, hb, 1108u, "extreme ratio");
#undef EDT_CASE
    return 0;
}

static int hw_cvt_case(bm_gpu_voronoi *ctx, id<MTLDevice> dev,
                       id<MTLCommandQueue> q, int priv, uint32_t n,
                       uint32_t it, int per, float omega, const char *tag)
{
    const float L[3] = {1.0f, 1.0f, 1.0f};
    uint64_t s = 1200u + n + (uint64_t)per;
    float *pts = rand_sites(n, L, &s);
    bm_voronoi_cvt_params cp = {{1.0f, 1.0f, 1.0f},
                                per ? BM_VORONOI_FLAG_PERIODIC : 0u, it, omega,
                                0u};
    float *so = fnew((size_t)n * 3u), *vo = fnew(n), *en = fnew(it + 1u);
    float *go = fnew((size_t)n * 3u), *gv = fnew(n), *ge = fnew(it + 1u);
    bm_voronoi_info ri, gi;
    CHECK(bm_cpu_voronoi_cvt3d_f32(n, pts, so, vo, en, &cp, &ri) == BM_OK,
          "%s cpu", tag);
    bm_status st;
    @autoreleasepool {
        id<MTLBuffer> sb = mkb(dev, q, priv, pts, (size_t)n * 12u);
        id<MTLBuffer> ob = mkb(dev, q, priv, NULL, (size_t)n * 12u);
        id<MTLBuffer> vbf = mkb(dev, q, priv, NULL, (size_t)n * 4u);
        id<MTLBuffer> eb = mkb(dev, q, priv, NULL, (size_t)(it + 1u) * 4u);
        st = bm_gpu_voronoi_cvt3d_f32(ctx, n, vb(sb, 0u), vb(ob, 0u),
                                      vb(vbf, 0u), vb(eb, 0u), &cp, &gi);
        if (st == BM_OK) {
            rdb(dev, q, ob, go, (size_t)n * 12u);
            rdb(dev, q, vbf, gv, (size_t)n * 4u);
            rdb(dev, q, eb, ge, (size_t)(it + 1u) * 4u);
        }
    }
    CHECK(st == BM_OK, "%s status %d", tag, st);
    double e2 = 0.0, r2 = 0.0;
    for (size_t k = 0u; k < (size_t)n * 3u; k++) {
        double d = (double)go[k] - so[k];
        if (per) d -= floor(d + 0.5);
        e2 += d * d;
        r2 += (double)so[k] * so[k];
    }
    CHECK(sqrt(e2 / r2) < 1e-4 && rel_l2_ff(en, ge, it + 1u) < 1e-4 &&
              rel_l2_ff(vo, gv, n) < 1e-4,
          "%s sites %.3g energy %.3g volume %.3g", tag, sqrt(e2 / r2),
          rel_l2_ff(en, ge, it + 1u), rel_l2_ff(vo, gv, n));
    CHECK(gi.iterations == it && gi.gpu_items + gi.cpu_items == n &&
              (gi.gpu_items == 0u || gi.cpu_items == 0u) &&
              fabs(gi.totals[0] - 1.0) < 1e-5 &&
              fabs(gi.totals[1] - ri.totals[1]) <= 1e-5 * ri.totals[1],
          "%s info", tag);
    if (omega == 1.0f) {
        CHECK(gi.totals[3] <= 1e-6 * gi.totals[1], "%s descent", tag);
    }
    free(pts);
    free(so);
    free(vo);
    free(en);
    free(go);
    free(gv);
    free(ge);
    return 0;
}

static float *sdot_masses(uint32_t n, const float *pts, uint64_t *s)
{
    float *m = fnew(n);
    double sum = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        const double x = pts[3u * i] - 0.5, z = pts[3u * i + 2u] - 0.5;
        m[i] = (float)((1.0 + 1.5 * exp(-6.0 * (x * x + z * z))) *
                       (0.9 + 0.2 * rng_u01(s)));
        sum += m[i];
    }
    for (uint32_t i = 0u; i < n; i++) m[i] = (float)(m[i] / sum);
    return m;
}

static int hw_sdot_case(bm_gpu_voronoi *ctx, id<MTLDevice> dev,
                        id<MTLCommandQueue> q, int priv, uint32_t n, int per,
                        const char *tag)
{
    const float L[3] = {1.0f, 1.0f, 1.0f};
    uint64_t s = 1300u + n + (uint64_t)per;
    float *pts = rand_sites(n, L, &s);
    float *mass = sdot_masses(n, pts, &s);
    float *w0 = fnew(n), *v0 = fnew(n), *w1 = fnew(n), *v1 = fnew(n);
    bm_voronoi_sdot_params sp = {{1.0f, 1.0f, 1.0f},
                                 per ? BM_VORONOI_FLAG_PERIODIC : 0u,
                                 30u,
                                 300u,
                                 1e-5f,
                                 1e-4f,
                                 0u};
    bm_voronoi_info ri, gi;
    CHECK(bm_cpu_voronoi_sdot3d_f32(n, pts, mass, w0, v0, &sp, &ri) == BM_OK,
          "%s cpu", tag);
    bm_status st;
    @autoreleasepool {
        id<MTLBuffer> sb = mkb(dev, q, priv, pts, (size_t)n * 12u);
        id<MTLBuffer> mb = mkb(dev, q, priv, mass, (size_t)n * 4u);
        id<MTLBuffer> wb = mkb(dev, q, priv, w1, (size_t)n * 4u);
        id<MTLBuffer> vbf = mkb(dev, q, priv, NULL, (size_t)n * 4u);
        st = bm_gpu_voronoi_sdot3d_f32(ctx, n, vb(sb, 0u), vb(mb, 0u),
                                       vb(wb, 0u), vb(vbf, 0u), &sp, &gi);
        if (st == BM_OK) {
            rdb(dev, q, wb, w1, (size_t)n * 4u);
            rdb(dev, q, vbf, v1, (size_t)n * 4u);
        }
    }
    CHECK(st == BM_OK, "%s status %d", tag, st);
    double maxrel = 0.0, sum = 0.0, sabs = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        maxrel = fmax(maxrel, fabs((double)v1[i] - mass[i]) / mass[i]);
        sum += w1[i];
        sabs += fabs(w1[i]);
    }
    CHECK(gi.events == 1u && gi.residual <= 1e-5f && maxrel < 1e-3 &&
              fabs(sum) <= 1e-5 * sabs && rel_l2_ff(w0, w1, n) < 1e-3,
          "%s: events %u residual %g maxrel %.3g sum %.3g psi vs CPU %.3g",
          tag, gi.events, gi.residual, maxrel, sum, rel_l2_ff(w0, w1, n));
    CHECK(gi.gpu_items + gi.cpu_items == n &&
              (gi.gpu_items == 0u || gi.cpu_items == 0u) &&
              fabs(gi.totals[1] - maxrel) <= 1e-6 &&
              gi.cg_iters >= gi.iterations,
          "%s info", tag);
    free(pts);
    free(mass);
    free(w0);
    free(v0);
    free(w1);
    free(v1);
    return 0;
}

static int hw_ops(bm_gpu_voronoi *ctx, id<MTLDevice> dev,
                  id<MTLCommandQueue> q, int priv, const char *mtag)
{
    char tag[96];
    if (hw_cells_cases(ctx, dev, q, priv, mtag)) return 1;
    if (hw_edt_cases(ctx, dev, q, priv, mtag)) return 1;
    snprintf(tag, sizeof tag, "%s cvt bounded", mtag);
    if (hw_cvt_case(ctx, dev, q, priv, 6000u, 6u, 0, 1.0f, tag)) return 1;
    snprintf(tag, sizeof tag, "%s cvt periodic", mtag);
    if (hw_cvt_case(ctx, dev, q, priv, 5000u, 5u, 1, 1.4f, tag)) return 1;
    snprintf(tag, sizeof tag, "%s sdot bounded", mtag);
    if (hw_sdot_case(ctx, dev, q, priv, 6000u, 0, tag)) return 1;
    snprintf(tag, sizeof tag, "%s sdot periodic", mtag);
    if (hw_sdot_case(ctx, dev, q, priv, 5000u, 1, tag)) return 1;
    return 0;
}

static int test_hw_create_and_guards(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_voronoi *ctx = NULL;
    char msg[256];
    CHECK(bm_gpu_voronoi_create(BR(dev), BR(q), (bm_voronoi_mode)9, &ctx, msg,
                                sizeof msg) == BM_ERR_ARG,
          "bad mode");
    CHECK(bm_gpu_voronoi_create(BR(dev), BR(q), BM_VORONOI_GPU, NULL, msg,
                                sizeof msg) == BM_ERR_ARG,
          "NULL out");
    CHECK(bm_gpu_voronoi_create(NULL, BR(q), BM_VORONOI_GPU, &ctx, msg,
                                sizeof msg) == BM_OK,
          "queue only");
    bm_gpu_voronoi_free(ctx);
    ctx = NULL;
    CHECK(bm_gpu_voronoi_create(NULL, NULL, BM_VORONOI_AUTO, &ctx, msg,
                                sizeof msg) == BM_OK,
          "defaults");
    CHECK(bm_gpu_voronoi_set_split(ctx, 1.0f) == BM_ERR_ARG &&
              bm_gpu_voronoi_set_split(ctx, -0.5f) == BM_ERR_ARG &&
              bm_gpu_voronoi_set_split(ctx, NAN) == BM_ERR_ARG &&
              bm_gpu_voronoi_set_split(ctx, 0.5f) == BM_OK &&
              bm_gpu_voronoi_set_split(ctx, 0.0f) == BM_OK &&
              bm_gpu_voronoi_set_split(NULL, 0.5f) == BM_ERR_ARG,
          "set_split");
    bm_gpu_voronoi_free(ctx);
    bm_gpu_voronoi_free(NULL);
    ctx = mk_ctx(dev, q, BM_VORONOI_GPU);
    CHECK(ctx != NULL, "ctx");
    @autoreleasepool {
        const uint32_t n = 64u;
        uint64_t s = 1400u;
        const float L[3] = {1.0f, 1.0f, 1.0f};
        float *pts = rand_sites(n, L, &s);
        id<MTLBuffer> sb = shb(dev, pts, n * 12u);
        id<MTLBuffer> v = shb(dev, NULL, n * 4u);
        id<MTLBuffer> small = shb(dev, NULL, n * 4u - 4u);
        bm_voronoi_gpu_cells_out go;
        memset(&go, 0, sizeof go);
        go.volume = vb(v, 0u);
        bm_voronoi_params p = {{1, 1, 1}, 0u, 0u, 0u};
        CHECK(bm_gpu_voronoi_cells3d_f32(ctx, n, vb(sb, 0u), &go, &p, NULL) ==
                  BM_OK,
              "minimal call");
        go.volume = vb(small, 0u);
        CHECK(bm_gpu_voronoi_cells3d_f32(ctx, n, vb(sb, 0u), &go, &p, NULL) ==
                  BM_ERR_ARG,
              "short output");
        go.volume = vb(v, 2u);
        CHECK(bm_gpu_voronoi_cells3d_f32(ctx, n, vb(sb, 0u), &go, &p, NULL) ==
                  BM_ERR_ARG,
              "unaligned offset");
        go.volume = vb(sb, 0u);
        CHECK(bm_gpu_voronoi_cells3d_f32(ctx, n, vb(sb, 0u), &go, &p, NULL) ==
                  BM_ERR_ARG,
              "output over sites");
        go.volume = vb(v, 0u);
        go.area = vb(v, 0u);
        CHECK(bm_gpu_voronoi_cells3d_f32(ctx, n, vb(sb, 0u), &go, &p, NULL) ==
                  BM_ERR_ARG,
              "outputs overlap");
        go.area = vb(nil, 0u);
        go.nbr = vb(small, 0u);
        CHECK(bm_gpu_voronoi_cells3d_f32(ctx, n, vb(sb, 0u), &go, &p, NULL) ==
                  BM_ERR_ARG,
              "table without a width");
        go.nbr = vb(nil, 0u);
        go.volume = vb(nil, 0u);
        CHECK(bm_gpu_voronoi_cells3d_f32(ctx, n, vb(sb, 0u), &go, &p, NULL) ==
                  BM_ERR_ARG,
              "volume missing");
        go.volume = vb(v, 0u);
        CHECK(bm_gpu_voronoi_power3d_f32(ctx, n, vb(sb, 0u), vb(nil, 0u), &go,
                                         &p, NULL) == BM_ERR_ARG,
              "weights missing");
        CHECK(bm_gpu_voronoi_cells3d_f32(NULL, n, vb(sb, 0u), &go, &p, NULL) ==
                  BM_ERR_ARG,
              "NULL ctx");
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_voronoi_cells3d_f32_encode(ctx, NULL, n, vb(sb, 0u), &go,
                                                vb(nil, 0u), &p) == BM_ERR_ARG,
              "encode without a command buffer");
        CHECK(bm_gpu_voronoi_cells3d_f32_encode(ctx, BR(cb), n, vb(sb, 0u),
                                                &go, vb(nil, 0u), &p) == BM_OK,
              "encode");
        [cb commit];
        [cb waitUntilCompleted];
        free(pts);
    }
    bm_gpu_voronoi_free(ctx);
    return 0;
}

static int test_hw_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    static const bm_voronoi_mode modes[3] = {BM_VORONOI_GPU,
                                             BM_VORONOI_HETERO,
                                             BM_VORONOI_AUTO};
    for (int m = 0; m < 3; m++) {
        bm_gpu_voronoi *ctx = mk_ctx(dev, q, modes[m]);
        CHECK(ctx != NULL, "ctx");
        if (modes[m] == BM_VORONOI_HETERO) {
            CHECK(bm_gpu_voronoi_set_split(ctx, 0.5f) == BM_OK, "split");
        }
        if (hw_ops(ctx, dev, q, 0, mode_name(modes[m]))) return 1;
        bm_gpu_voronoi_free(ctx);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Statuses: every path returns the CPU's status for the same corruption
// ---------------------------------------------------------------------------

enum { OP_CELLS, OP_POWER, OP_CVT, OP_SDOT, OP_EDT, OP_N };

typedef struct st_case {
    uint32_t n;
    float *pts, *w, *mass;
    uint8_t *mask;
} st_case;

static uint32_t code_of(bm_status st)
{
    return st == BM_OK ? 0u : st == BM_ERR_NONFINITE ? 1u : 2u;
}

#define ST_EDT_N 16u

static bm_status st_run(const st_case *c, int op, bm_gpu_voronoi *ctx,
                        int encode, id<MTLDevice> dev, id<MTLCommandQueue> q,
                        uint32_t *summary)
{
    const uint32_t n = c->n;
    bm_voronoi_params p = {{1, 1, 1}, 0u, 64u, 0u};
    bm_voronoi_cvt_params cp = {{1, 1, 1}, 0u, 2u, 1.0f, 0u};
    bm_voronoi_sdot_params sp = {{1, 1, 1}, 0u, 4u, 50u, 1e-4f, 1e-3f, 0u};
    bm_voronoi_edt_params ep = {{ST_EDT_N, ST_EDT_N, ST_EDT_N},
                                {1.0f, 2.0f, 1.0f},
                                0u,
                                0u};
    const size_t nv = (size_t)ST_EDT_N * ST_EDT_N * ST_EDT_N;
    if (ctx == NULL) {
        cells_buf b;
        cb_make(&b, n, 64u);
        const bm_voronoi_cells_out o = cb_out(&b);
        float *so = fnew((size_t)n * 3u), *vo = fnew(n), *w = fdup(c->w, n),
              *d = fnew(nv);
        uint32_t *ix = unew(nv);
        bm_status st = BM_OK;
        switch (op) {
        case OP_CELLS: st = bm_cpu_voronoi_cells3d_f32(n, c->pts, &o, &p, NULL);
            break;
        case OP_POWER:
            st = bm_cpu_voronoi_power3d_f32(n, c->pts, c->w, &o, &p, NULL);
            break;
        case OP_CVT:
            st = bm_cpu_voronoi_cvt3d_f32(n, c->pts, so, vo, NULL, &cp, NULL);
            break;
        case OP_SDOT:
            st = bm_cpu_voronoi_sdot3d_f32(n, c->pts, c->mass, w, vo, &sp,
                                           NULL);
            break;
        default:
            st = bm_cpu_voronoi_edt3d_f32(c->mask, d, ix, &ep, NULL);
            break;
        }
        cb_free(&b);
        free(so);
        free(vo);
        free(w);
        free(d);
        free(ix);
        return st;
    }
    bm_status st;
    @autoreleasepool {
        id<MTLBuffer> sb = shb(dev, c->pts, (size_t)n * 12u);
        id<MTLBuffer> wb = shb(dev, c->w, (size_t)n * 4u);
        id<MTLBuffer> mb = shb(dev, c->mass, (size_t)n * 4u);
        id<MTLBuffer> o1 = shb(dev, NULL, (size_t)n * 12u);
        id<MTLBuffer> o2 = shb(dev, NULL, (size_t)n * 4u);
        id<MTLBuffer> o3 = shb(dev, NULL, (size_t)n * 64u * 4u);
        id<MTLBuffer> kb = shb(dev, c->mask, nv);
        id<MTLBuffer> db = shb(dev, NULL, nv * 4u);
        id<MTLBuffer> ib = shb(dev, NULL, nv * 4u);
        id<MTLBuffer> sm = shb(dev, NULL, BM_VORONOI_SUMMARY_WORDS * 4u);
        memset(sm.contents, 0xEE, BM_VORONOI_SUMMARY_WORDS * 4u);
        bm_voronoi_gpu_cells_out go;
        memset(&go, 0, sizeof go);
        go.volume = vb(o2, 0u);
        go.nbr = vb(o3, 0u);
        const bm_voronoi_buf none = vb(nil, 0u);
        id<MTLCommandBuffer> cb = encode ? [q commandBuffer] : nil;
        void *c_b = encode ? BR(cb) : NULL;
        const bm_voronoi_buf su = vb(sm, 0u);
        switch (op) {
        case OP_CELLS:
            st = encode ? bm_gpu_voronoi_cells3d_f32_encode(ctx, c_b, n,
                                                            vb(sb, 0u), &go,
                                                            su, &p)
                        : bm_gpu_voronoi_cells3d_f32(ctx, n, vb(sb, 0u), &go,
                                                     &p, NULL);
            break;
        case OP_POWER:
            st = encode ? bm_gpu_voronoi_power3d_f32_encode(
                              ctx, c_b, n, vb(sb, 0u), vb(wb, 0u), &go, su, &p)
                        : bm_gpu_voronoi_power3d_f32(ctx, n, vb(sb, 0u),
                                                     vb(wb, 0u), &go, &p,
                                                     NULL);
            break;
        case OP_CVT:
            st = encode ? bm_gpu_voronoi_cvt3d_f32_encode(
                              ctx, c_b, n, vb(sb, 0u), vb(o1, 0u), vb(o2, 0u),
                              none, su, &cp)
                        : bm_gpu_voronoi_cvt3d_f32(ctx, n, vb(sb, 0u),
                                                   vb(o1, 0u), vb(o2, 0u),
                                                   none, &cp, NULL);
            break;
        case OP_SDOT:
            st = encode ? bm_gpu_voronoi_sdot3d_f32_encode(
                              ctx, c_b, n, vb(sb, 0u), vb(mb, 0u), vb(wb, 0u),
                              vb(o2, 0u), su, &sp)
                        : bm_gpu_voronoi_sdot3d_f32(ctx, n, vb(sb, 0u),
                                                    vb(mb, 0u), vb(wb, 0u),
                                                    vb(o2, 0u), &sp, NULL);
            break;
        default:
            st = encode ? bm_gpu_voronoi_edt3d_f32_encode(ctx, c_b, vb(kb, 0u),
                                                          vb(db, 0u),
                                                          vb(ib, 0u), su, &ep)
                        : bm_gpu_voronoi_edt3d_f32(ctx, vb(kb, 0u), vb(db, 0u),
                                                   vb(ib, 0u), &ep, NULL);
            break;
        }
        if (encode) {
            [cb commit];
            [cb waitUntilCompleted];
            memcpy(summary, sm.contents, BM_VORONOI_SUMMARY_WORDS * 4u);
        }
    }
    return st;
}

static void st_case_make(st_case *c, uint64_t seed)
{
    const float L[3] = {1.0f, 1.0f, 1.0f};
    uint64_t s = seed;
    c->n = 600u;
    c->pts = rand_sites(c->n, L, &s);
    c->w = fnew(c->n);
    c->mass = fnew(c->n);
    for (uint32_t i = 0u; i < c->n; i++) {
        c->w[i] = (float)((rng_u01(&s) - 0.5) * 1e-6);
        c->mass[i] = 1.0f / (float)c->n;
    }
    c->mask = (uint8_t *)xcalloc(ST_EDT_N * ST_EDT_N * ST_EDT_N);
    for (uint32_t v = 0u; v < ST_EDT_N * ST_EDT_N * ST_EDT_N; v += 97u) {
        c->mask[v] = 1u;
    }
}

static void st_case_free(st_case *c)
{
    free(c->pts);
    free(c->w);
    free(c->mass);
    free(c->mask);
}

// kind 0: NaN at e; 1: out of range at e; 2: out of range at e and NaN at
// the last element; 3: NaN at element 0 and out of range at e.
static void st_corrupt(st_case *c, int op, int kind, size_t e)
{
    float *a = op == OP_POWER ? c->w : op == OP_SDOT ? c->mass : c->pts;
    const size_t len = op == OP_POWER || op == OP_SDOT ? c->n : 3u * c->n;
    const float big = op == OP_POWER ? 10.0f : op == OP_SDOT ? -1.0f : 1.5f;
    e %= len;
    if (kind == 0) a[e] = NAN;
    if (kind == 1) a[e] = big;
    if (kind == 2) {
        a[e] = big;
        a[len - 1u] = INFINITY;
    }
    if (kind == 3) {
        a[0] = -INFINITY;
        a[e == 0u ? 1u : e] = big;
    }
}

static int test_hw_status_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_voronoi *gpu = mk_ctx(dev, q, BM_VORONOI_GPU);
    bm_gpu_voronoi *het = mk_ctx(dev, q, BM_VORONOI_HETERO);
    bm_gpu_voronoi *cpu = mk_ctx(dev, q, BM_VORONOI_CPU);
    bm_gpu_voronoi *aut = mk_ctx(dev, q, BM_VORONOI_AUTO);
    CHECK(gpu && het && cpu && aut, "ctx");
    CHECK(bm_gpu_voronoi_set_split(het, 0.5f) == BM_OK, "split");
    bm_gpu_voronoi *ctxs[4] = {gpu, het, cpu, aut};
    static const size_t where[4] = {0u, 5u, 917u, 1799u};
    for (int op = 0; op < OP_N; op++) {
        for (int kind = -1; kind < 4; kind++) {
            for (int wi = 0; wi < 4; wi++) {
                if (op == OP_EDT && kind >= 0) continue;
                if (kind < 0 && wi > 0) continue;
                st_case c;
                st_case_make(&c, 1500u + (uint64_t)op);
                if (kind >= 0) st_corrupt(&c, op, kind, where[wi]);
                const bm_status ref = st_run(&c, op, NULL, 0, dev, q, NULL);
                const bm_status want = kind < 0 ? BM_OK
                                       : kind == 1 ? BM_ERR_RANGE
                                                   : BM_ERR_NONFINITE;
                CHECK(ref == want, "op %d kind %d at %zu: cpu %d want %d", op,
                      kind, where[wi], ref, want);
                for (int k = 0; k < 4; k++) {
                    const bm_status st =
                        st_run(&c, op, ctxs[k], 0, dev, q, NULL);
                    CHECK(st == ref, "op %d kind %d at %zu ctx %d: %d vs %d",
                          op, kind, where[wi], k, st, ref);
                }
                uint32_t sm[BM_VORONOI_SUMMARY_WORDS];
                const bm_status es = st_run(&c, op, gpu, 1, dev, q, sm);
                CHECK(es == BM_OK && sm[2] == code_of(ref) && sm[1] == 0u &&
                          sm[7] == 0u,
                      "op %d kind %d encode: %d summary code %u want %u", op,
                      kind, es, sm[2], code_of(ref));
                if (kind < 0) {
                    const uint32_t items = op == OP_EDT
                                               ? ST_EDT_N * ST_EDT_N * ST_EDT_N
                                               : c.n;
                    CHECK(sm[0] == items, "op %d summary items %u", op, sm[0]);
                }
                st_case_free(&c);
            }
        }
    }
    // Parameters are checked before arrays, with the same status on every
    // path, and the encoders return it before encoding.
    st_case c;
    st_case_make(&c, 1590u);
    c.pts[3] = NAN;
    for (int k = 0; k < 4; k++) {
        @autoreleasepool {
            id<MTLBuffer> sb = shb(dev, c.pts, c.n * 12u);
            id<MTLBuffer> v = shb(dev, NULL, c.n * 4u);
            bm_voronoi_gpu_cells_out go;
            memset(&go, 0, sizeof go);
            go.volume = vb(v, 0u);
            bm_voronoi_params p = {{1, 1, 1}, 0u, 0u, 0u};
            p.length[1] = 0.0f;
            CHECK(bm_gpu_voronoi_cells3d_f32(ctxs[k], c.n, vb(sb, 0u), &go, &p,
                                             NULL) == BM_ERR_RANGE,
                  "params first ctx %d", k);
            p.length[1] = NAN;
            CHECK(bm_gpu_voronoi_cells3d_f32(ctxs[k], c.n, vb(sb, 0u), &go, &p,
                                             NULL) == BM_ERR_NONFINITE,
                  "params NaN ctx %d", k);
            p.length[1] = 1.0f;
            p.threads = 99u;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            CHECK(bm_gpu_voronoi_cells3d_f32_encode(ctxs[k], BR(cb), c.n,
                                                    vb(sb, 0u), &go,
                                                    vb(nil, 0u),
                                                    &p) == BM_ERR_RANGE,
                  "encode params ctx %d", k);
            p.threads = 0u;
            CHECK(bm_gpu_voronoi_cells3d_f32(ctxs[k], 0u, vb(sb, 0u), &go, &p,
                                             NULL) == BM_ERR_RANGE,
                  "n 0 ctx %d", k);
        }
    }
    st_case_free(&c);
    for (int k = 0; k < 4; k++) bm_gpu_voronoi_free(ctxs[k]);
    return 0;
}

// ---------------------------------------------------------------------------
// Private buffers: the GPU runs them; CPU and HETERO refuse them
// ---------------------------------------------------------------------------

static int test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_voronoi *gpu = mk_ctx(dev, q, BM_VORONOI_GPU);
    CHECK(gpu != NULL, "ctx");
    if (hw_ops(gpu, dev, q, 1, "GPU")) return 1;
    bm_gpu_voronoi_free(gpu);
    static const bm_voronoi_mode refuse[2] = {BM_VORONOI_CPU,
                                              BM_VORONOI_HETERO};
    for (int m = 0; m < 2; m++) {
        bm_gpu_voronoi *ctx = mk_ctx(dev, q, refuse[m]);
        CHECK(ctx != NULL, "ctx");
        st_case c;
        st_case_make(&c, 1600u);
        const uint32_t n = c.n;
        @autoreleasepool {
            for (int slot = 0; slot < 3; slot++) {
                id<MTLBuffer> sb = mkb(dev, q, slot == 0, c.pts, n * 12u);
                id<MTLBuffer> wb = mkb(dev, q, slot == 1, c.w, n * 4u);
                id<MTLBuffer> v = mkb(dev, q, slot == 2, NULL, n * 4u);
                bm_voronoi_gpu_cells_out go;
                memset(&go, 0, sizeof go);
                go.volume = vb(v, 0u);
                bm_voronoi_params p = {{1, 1, 1}, 0u, 0u, 0u};
                CHECK(bm_gpu_voronoi_power3d_f32(ctx, n, vb(sb, 0u),
                                                 vb(wb, 0u), &go, &p, NULL) ==
                          BM_ERR_ARG,
                      "%s private slot %d", mode_name(refuse[m]), slot);
            }
            id<MTLBuffer> kb = mkb(dev, q, 1, c.mask, 4096u);
            id<MTLBuffer> db = shb(dev, NULL, 4096u * 4u);
            id<MTLBuffer> ib = shb(dev, NULL, 4096u * 4u);
            bm_voronoi_edt_params ep = {{16u, 16u, 16u}, {1, 1, 1}, 0u, 0u};
            CHECK(bm_gpu_voronoi_edt3d_f32(ctx, vb(kb, 0u), vb(db, 0u),
                                           vb(ib, 0u), &ep, NULL) == BM_ERR_ARG,
                  "%s private mask", mode_name(refuse[m]));
        }
        st_case_free(&c);
        bm_gpu_voronoi_free(ctx);
    }
    // AUTO runs private buffers on the GPU, even below its GPU threshold.
    bm_gpu_voronoi *aut = mk_ctx(dev, q, BM_VORONOI_AUTO);
    CHECK(aut != NULL, "ctx");
    {
        const uint32_t n = 300u;
        const float L[3] = {1.0f, 1.0f, 1.0f};
        uint64_t s = 1610u;
        float *pts = rand_sites(n, L, &s);
        cells_buf r, g;
        cb_make(&r, n, 32u);
        cb_make(&g, n, 32u);
        bm_voronoi_info gi;
        CHECK(run_cells(n, pts, NULL, &r, L, 0u, 0u, NULL) == BM_OK, "cpu");
        CHECK(gpu_cells(aut, dev, q, n, pts, NULL, &g, W_ALL, L, 0u, 1, &gi) ==
                      BM_OK &&
                  gi.gpu_items == n,
              "AUTO private");
        if (cells_close(&r, &g, W_ALL, 1.0, "AUTO private")) return 1;
        CHECK(gpu_cells(aut, dev, q, n, pts, NULL, &g, W_ALL, L, 0u, 0, &gi) ==
                      BM_OK &&
                  gi.cpu_items == n,
              "AUTO small shared runs on the CPU");
        CHECK(cb_equal(&r, &g), "AUTO CPU bit-identical");
        cb_free(&r);
        cb_free(&g);
        free(pts);
    }
    bm_gpu_voronoi_free(aut);
    return 0;
}

// ---------------------------------------------------------------------------
// HETERO: fixed shares, adaptive recalibration and solo sides
// ---------------------------------------------------------------------------

static int split_aligned(uint32_t split, uint32_t n, uint32_t mx)
{
    if (split == 0u || split == n) return 1;
    for (int k = 0; k < 8; k++) {
        if (k >= 5 && mx == 0u) continue;
        if (out_bytes(k, split, mx) % 128u != 0u) return 0;
    }
    return 1;
}

static int test_hw_hetero_splits_and_recal(id<MTLDevice> dev,
                                           id<MTLCommandQueue> q)
{
    bm_gpu_voronoi *ctx = mk_ctx(dev, q, BM_VORONOI_HETERO);
    CHECK(ctx != NULL, "ctx");
    const float L[3] = {1.0f, 1.0f, 1.0f};
    const uint32_t n = 30000u, mx = 48u;
    uint64_t s = 1700u;
    float *pts = rand_sites(n, L, &s);
    float *w = fnew(n);
    for (uint32_t i = 0u; i < n; i++) w[i] = (float)(rng_u01(&s) * 1e-3);
    cells_buf r, g, rp;
    cb_make(&r, n, mx);
    cb_make(&g, n, mx);
    cb_make(&rp, n, mx);
    CHECK(run_cells(n, pts, NULL, &r, L, 0u, 0u, NULL) == BM_OK, "cpu");
    CHECK(run_cells(n, pts, w, &rp, L, BM_VORONOI_FLAG_PERIODIC, 0u, NULL) ==
              BM_OK,
          "cpu power");
    static const float fr[2] = {0.01f, 0.99f};
    for (int k = 0; k < 2; k++) {
        CHECK(bm_gpu_voronoi_set_split(ctx, fr[k]) == BM_OK, "set_split");
        char tag[64];
        snprintf(tag, sizeof tag, "split %.2f", fr[k]);
        bm_voronoi_info gi;
        CHECK(gpu_cells(ctx, dev, q, n, pts, NULL, &g, W_ALL, L, 0u, 0, &gi) ==
                  BM_OK,
              "%s cells", tag);
        CHECK(gi.gpu_items > 0u && gi.cpu_items > 0u &&
                  gi.gpu_items + gi.cpu_items == n &&
                  split_aligned(gi.gpu_items, n, mx),
              "%s items %u %u", tag, gi.gpu_items, gi.cpu_items);
        CHECK(fabs((double)gi.gpu_items / n - fr[k]) < 0.02, "%s share", tag);
        if (cells_close(&r, &g, W_ALL, 1.0, tag)) return 1;
        if (cells_invariants(&g, &gi, 1.0, tag)) return 1;
        // The CPU share is bit-identical to the CPU.
        const uint32_t a = gi.gpu_items;
        CHECK(memcmp(r.vol + a, g.vol + a, (size_t)(n - a) * 4u) == 0 &&
                  memcmp(r.nbr + (size_t)a * mx, g.nbr + (size_t)a * mx,
                         (size_t)(n - a) * mx * 4u) == 0,
              "%s CPU share bit-identical", tag);
        CHECK(gpu_cells(ctx, dev, q, n, pts, w, &g, W_ALL, L,
                        BM_VORONOI_FLAG_PERIODIC, 0, &gi) == BM_OK &&
                  gi.gpu_items > 0u && gi.cpu_items > 0u,
              "%s power", tag);
        if (cells_close(&rp, &g, W_ALL, 1.0, tag)) return 1;
        const float h[3] = {1.0f, 1.5f, 0.5f};
        if (hw_edt_case(ctx, dev, q, 0, 200u, 130u, 90u, 1e-3, h, 1710u + k,
                        tag)) {
            return 1;
        }
        if (hw_cvt_case(ctx, dev, q, 0, 5000u, 3u, 0, 1.0f, tag)) return 1;
        if (hw_sdot_case(ctx, dev, q, 0, 5000u, 1, tag)) return 1;
    }
    // A fixed share keeps the solves on the GPU; the EDT splits by slab.
    {
        bm_voronoi_info gi;
        const uint32_t m = 4000u;
        float *sp = rand_sites(m, L, &s);
        float *so = fnew((size_t)m * 3u), *vo = fnew(m);
        @autoreleasepool {
            id<MTLBuffer> sb = shb(dev, sp, m * 12u);
            id<MTLBuffer> ob = shb(dev, NULL, m * 12u);
            id<MTLBuffer> vbf = shb(dev, NULL, m * 4u);
            bm_voronoi_cvt_params cp = {{1, 1, 1}, 0u, 2u, 1.0f, 0u};
            CHECK(bm_gpu_voronoi_cvt3d_f32(ctx, m, vb(sb, 0u), vb(ob, 0u),
                                           vb(vbf, 0u), vb(nil, 0u), &cp,
                                           &gi) == BM_OK &&
                      gi.gpu_items == m && gi.cpu_items == 0u,
                  "fixed share: CVT on the GPU");
        }
        free(sp);
        free(so);
        free(vo);
    }
    CHECK(bm_gpu_voronoi_set_split(ctx, 0.0f) == BM_OK, "adaptive");
    int split_at[2] = {0, 0};
    for (int it = 0; it < 66; it++) {
        bm_voronoi_info gi;
        CHECK(gpu_cells(ctx, dev, q, n, pts, NULL, &g, W_ALL, L, 0u, 0, &gi) ==
                  BM_OK,
              "adaptive %d", it);
        CHECK(gi.gpu_items + gi.cpu_items == n &&
                  split_aligned(gi.gpu_items, n, mx),
              "adaptive %d items", it);
        if (cells_close(&r, &g, W_ALL, 1.0, "adaptive")) return 1;
        if (it == 0 || it == 64) {
            split_at[it == 64] = gi.gpu_items > 0u && gi.cpu_items > 0u;
        }
    }
    CHECK(split_at[0] && split_at[1], "recalibration windows %d %d",
          split_at[0], split_at[1]);
    // Adaptive solves: three GPU calls, then three on the CPU (its time is
    // unknown), each matching the CPU reference.
    {
        const uint32_t m = 6000u;
        float *sp = rand_sites(m, L, &s);
        float *ref = fnew((size_t)m * 3u), *rv = fnew(m),
              *got = fnew((size_t)m * 3u);
        bm_voronoi_cvt_params cp = {{1, 1, 1}, 0u, 3u, 1.0f, 0u};
        CHECK(bm_cpu_voronoi_cvt3d_f32(m, sp, ref, rv, NULL, &cp, NULL) ==
                  BM_OK,
              "cvt ref");
        for (int it = 0; it < 8; it++) {
            bm_voronoi_info gi;
            @autoreleasepool {
                id<MTLBuffer> sb = shb(dev, sp, m * 12u);
                id<MTLBuffer> ob = shb(dev, NULL, m * 12u);
                id<MTLBuffer> vbf = shb(dev, NULL, m * 4u);
                CHECK(bm_gpu_voronoi_cvt3d_f32(ctx, m, vb(sb, 0u), vb(ob, 0u),
                                               vb(vbf, 0u), vb(nil, 0u), &cp,
                                               &gi) == BM_OK,
                      "solo %d", it);
                memcpy(got, ob.contents, (size_t)m * 12u);
            }
            const int on_gpu = gi.gpu_items == m && gi.cpu_items == 0u;
            const int on_cpu = gi.cpu_items == m && gi.gpu_items == 0u;
            CHECK(on_gpu || on_cpu, "solo %d one side", it);
            if (it < 3) CHECK(on_gpu, "solo %d on the GPU", it);
            if (it >= 3 && it < 6) CHECK(on_cpu, "solo %d probes the CPU", it);
            if (on_cpu) {
                CHECK(memcmp(got, ref, (size_t)m * 12u) == 0,
                      "solo %d CPU bit-identical", it);
            } else {
                CHECK(rel_l2_ff(ref, got, (size_t)m * 3u) < 1e-4,
                      "solo %d GPU", it);
            }
        }
        free(sp);
        free(ref);
        free(rv);
        free(got);
    }
    cb_free(&r);
    cb_free(&g);
    cb_free(&rp);
    free(pts);
    free(w);
    bm_gpu_voronoi_free(ctx);
    return 0;
}

// ---------------------------------------------------------------------------
// Every encoder in one command buffer at 4-byte offsets with canaries
// ---------------------------------------------------------------------------

static id<MTLBuffer> canary_buf(id<MTLDevice> d, size_t off, size_t bytes,
                                size_t tail, const void *src)
{
    id<MTLBuffer> b = shb(d, NULL, off + bytes + tail);
    memset(b.contents, 0xA5, off + bytes + tail);
    if (src != NULL) memcpy((char *)b.contents + off, src, bytes);
    return b;
}

static int canary_ok(id<MTLBuffer> b, size_t off, size_t bytes)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) {
        if (p[i] != 0xA5) return 0;
    }
    for (size_t i = off + bytes; i < b.length; i++) {
        if (p[i] != 0xA5) return 0;
    }
    return 1;
}

static const void *at(id<MTLBuffer> b, size_t off)
{
    return (const char *)b.contents + off;
}

static int test_hw_single_cb_chaining_and_canaries(id<MTLDevice> dev,
                                                   id<MTLCommandQueue> q)
{
    bm_gpu_voronoi *ctx = mk_ctx(dev, q, BM_VORONOI_GPU);
    CHECK(ctx != NULL, "ctx");
    const size_t off4 = 4u, tail = 64u;
    const float L[3] = {1.0f, 1.0f, 1.0f};
    const uint32_t n = 7000u, mx = 40u, it = 4u;
    uint64_t s = 1800u;
    float *pts = rand_sites(n, L, &s);
    float *w = fnew(n);
    for (uint32_t i = 0u; i < n; i++) w[i] = (float)(rng_u01(&s) * 2e-3);
    float *mass = sdot_masses(n, pts, &s);
    const uint32_t ex = 70u, ey = 50u, ez = 40u;
    const size_t N = (size_t)ex * ey * ez;
    uint8_t *mask = (uint8_t *)xcalloc(N);
    for (size_t v = 0u; v < N; v++) mask[v] = rng_u01(&s) < 2e-3;
    bm_voronoi_params p = {{1, 1, 1}, BM_VORONOI_FLAG_PERIODIC, mx, 0u};
    bm_voronoi_cvt_params cp = {{1, 1, 1}, 0u, it, 1.0f, 0u};
    bm_voronoi_sdot_params sp = {{1, 1, 1}, 0u, 20u, 300u, 1e-5f, 1e-4f, 0u};
    bm_voronoi_edt_params ep = {{ex, ey, ez}, {1.0f, 0.6f, 2.0f}, 0u, 0u};

    // Synchronous GPU references.
    cells_buf rc, rp;
    cb_make(&rc, n, mx);
    cb_make(&rp, n, mx);
    bm_voronoi_info ri;
    CHECK(gpu_cells(ctx, dev, q, n, pts, NULL, &rc, W_ALL, L, p.flags, 0,
                    NULL) == BM_OK,
          "sync cells");
    CHECK(gpu_cells(ctx, dev, q, n, pts, w, &rp, W_ALL, L, p.flags, 0, &ri) ==
              BM_OK,
          "sync power");
    float *r_so = fnew((size_t)n * 3u), *r_vo = fnew(n), *r_en = fnew(it + 1u);
    float *r_psi = fnew(n), *r_sv = fnew(n), *r_d = fnew(N);
    uint32_t *r_i = unew(N);
    bm_voronoi_info rci, rsi, rei;
    @autoreleasepool {
        id<MTLBuffer> sb = shb(dev, pts, n * 12u), ob = shb(dev, NULL, n * 12u),
                      vo = shb(dev, NULL, n * 4u),
                      eb = shb(dev, NULL, (it + 1u) * 4u);
        CHECK(bm_gpu_voronoi_cvt3d_f32(ctx, n, vb(sb, 0u), vb(ob, 0u),
                                       vb(vo, 0u), vb(eb, 0u), &cp,
                                       &rci) == BM_OK,
              "sync cvt");
        memcpy(r_so, ob.contents, n * 12u);
        memcpy(r_vo, vo.contents, n * 4u);
        memcpy(r_en, eb.contents, (it + 1u) * 4u);
        id<MTLBuffer> mb = shb(dev, mass, n * 4u), wb = shb(dev, NULL, n * 4u);
        CHECK(bm_gpu_voronoi_sdot3d_f32(ctx, n, vb(sb, 0u), vb(mb, 0u),
                                        vb(wb, 0u), vb(vo, 0u), &sp,
                                        &rsi) == BM_OK,
              "sync sdot");
        memcpy(r_psi, wb.contents, n * 4u);
        memcpy(r_sv, vo.contents, n * 4u);
        id<MTLBuffer> kb = shb(dev, mask, N), db = shb(dev, NULL, N * 4u),
                      ib = shb(dev, NULL, N * 4u);
        CHECK(bm_gpu_voronoi_edt3d_f32(ctx, vb(kb, 0u), vb(db, 0u),
                                       vb(ib, 0u), &ep, &rei) == BM_OK,
              "sync edt");
        memcpy(r_d, db.contents, N * 4u);
        memcpy(r_i, ib.contents, N * 4u);
    }

    @autoreleasepool {
        id<MTLBuffer> sb = canary_buf(dev, off4, n * 12u, tail, pts);
        id<MTLBuffer> wb = canary_buf(dev, off4, n * 4u, tail, w);
        id<MTLBuffer> co[8], po[8];
        bm_voronoi_gpu_cells_out cgo, pgo;
        bm_voronoi_buf *cs[8] = {&cgo.volume, &cgo.centroid, &cgo.area,
                                 &cgo.moment, &cgo.topo,     &cgo.nbr,
                                 &cgo.nbr_area, &cgo.nbr_hess};
        bm_voronoi_buf *ps[8] = {&pgo.volume, &pgo.centroid, &pgo.area,
                                 &pgo.moment, &pgo.topo,     &pgo.nbr,
                                 &pgo.nbr_area, &pgo.nbr_hess};
        for (int k = 0; k < 8; k++) {
            co[k] = canary_buf(dev, off4, out_bytes(k, n, mx), tail, NULL);
            po[k] = canary_buf(dev, off4, out_bytes(k, n, mx), tail, NULL);
            *cs[k] = vb(co[k], off4);
            *ps[k] = vb(po[k], off4);
        }
        id<MTLBuffer> ob = canary_buf(dev, off4, n * 12u, tail, NULL);
        id<MTLBuffer> vo = canary_buf(dev, off4, n * 4u, tail, NULL);
        id<MTLBuffer> eb = canary_buf(dev, off4, (it + 1u) * 4u, tail, NULL);
        id<MTLBuffer> mb = canary_buf(dev, off4, n * 4u, tail, mass);
        id<MTLBuffer> psb = canary_buf(dev, off4, n * 4u, tail, NULL);
        memset((char *)psb.contents + off4, 0, n * 4u);
        id<MTLBuffer> svo = canary_buf(dev, off4, n * 4u, tail, NULL);
        id<MTLBuffer> kb = canary_buf(dev, off4, N, tail, mask);
        id<MTLBuffer> db = canary_buf(dev, off4, N * 4u, tail, NULL);
        id<MTLBuffer> ib = canary_buf(dev, off4, N * 4u, tail, NULL);
        id<MTLBuffer> sum[5];
        for (int k = 0; k < 5; k++) {
            sum[k] = canary_buf(dev, off4, BM_VORONOI_SUMMARY_WORDS * 4u, tail,
                                NULL);
        }
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_voronoi_cells3d_f32_encode(ctx, BR(cb), n, vb(sb, off4),
                                                &cgo, vb(sum[0], off4),
                                                &p) == BM_OK,
              "encode cells");
        CHECK(bm_gpu_voronoi_power3d_f32_encode(ctx, BR(cb), n, vb(sb, off4),
                                                vb(wb, off4), &pgo,
                                                vb(sum[1], off4), &p) == BM_OK,
              "encode power");
        CHECK(bm_gpu_voronoi_cvt3d_f32_encode(ctx, BR(cb), n, vb(sb, off4),
                                              vb(ob, off4), vb(vo, off4),
                                              vb(eb, off4), vb(sum[2], off4),
                                              &cp) == BM_OK,
              "encode cvt");
        CHECK(bm_gpu_voronoi_sdot3d_f32_encode(ctx, BR(cb), n, vb(sb, off4),
                                               vb(mb, off4), vb(psb, off4),
                                               vb(svo, off4), vb(sum[3], off4),
                                               &sp) == BM_OK,
              "encode sdot");
        CHECK(bm_gpu_voronoi_edt3d_f32_encode(ctx, BR(cb), vb(kb, off4),
                                              vb(db, off4), vb(ib, off4),
                                              vb(sum[4], off4), &ep) == BM_OK,
              "encode edt");
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted, "cb status");
        for (int k = 0; k < 8; k++) {
            CHECK(canary_ok(co[k], off4, out_bytes(k, n, mx)) &&
                      canary_ok(po[k], off4, out_bytes(k, n, mx)),
                  "cells canary %d", k);
            CHECK(memcmp(at(co[k], off4), cb_slot(&rc, k),
                         out_bytes(k, n, mx)) == 0,
                  "encoded cells output %d", k);
            CHECK(memcmp(at(po[k], off4), cb_slot(&rp, k),
                         out_bytes(k, n, mx)) == 0,
                  "encoded power output %d", k);
        }
        CHECK(canary_ok(sb, off4, n * 12u) && canary_ok(wb, off4, n * 4u) &&
                  canary_ok(ob, off4, n * 12u) && canary_ok(vo, off4, n * 4u) &&
                  canary_ok(eb, off4, (it + 1u) * 4u) &&
                  canary_ok(mb, off4, n * 4u) &&
                  canary_ok(psb, off4, n * 4u) &&
                  canary_ok(svo, off4, n * 4u) && canary_ok(kb, off4, N) &&
                  canary_ok(db, off4, N * 4u) && canary_ok(ib, off4, N * 4u),
              "canaries");
        CHECK(memcmp(at(sb, off4), pts, n * 12u) == 0 &&
                  memcmp(at(mb, off4), mass, n * 4u) == 0 &&
                  memcmp(at(kb, off4), mask, N) == 0,
              "inputs untouched");
        CHECK(memcmp(at(ob, off4), r_so, n * 12u) == 0 &&
                  memcmp(at(vo, off4), r_vo, n * 4u) == 0 &&
                  memcmp(at(eb, off4), r_en, (it + 1u) * 4u) == 0,
              "encoded cvt");
        CHECK(memcmp(at(psb, off4), r_psi, n * 4u) == 0 &&
                  memcmp(at(svo, off4), r_sv, n * 4u) == 0,
              "encoded sdot");
        CHECK(memcmp(at(db, off4), r_d, N * 4u) == 0 &&
                  memcmp(at(ib, off4), r_i, N * 4u) == 0,
              "encoded edt");
        for (int k = 0; k < 5; k++) {
            const uint32_t *sm = (const uint32_t *)at(sum[k], off4);
            CHECK(canary_ok(sum[k], off4, BM_VORONOI_SUMMARY_WORDS * 4u) &&
                      sm[1] == 0u && sm[2] == 0u && sm[7] == 0u,
                  "summary %d: %u %u %u", k, sm[0], sm[1], sm[2]);
        }
        const uint32_t *s0 = (const uint32_t *)at(sum[0], off4);
        const uint32_t *s2 = (const uint32_t *)at(sum[2], off4);
        const uint32_t *s3 = (const uint32_t *)at(sum[3], off4);
        const uint32_t *s4 = (const uint32_t *)at(sum[4], off4);
        float res;
        memcpy(&res, &s3[4], 4u);
        CHECK(s0[0] == n && s2[0] == n && s2[3] == it && s3[0] == n &&
                  s3[3] == rsi.iterations && s3[5] == rsi.events &&
                  s3[6] == rsi.cg_iters && res == rsi.residual &&
                  s4[0] == (uint32_t)N,
              "summary words: %u %u %u | %u %u %u %u %g", s0[0], s2[0], s2[3],
              s3[0], s3[3], s3[5], s3[6], res);
    }
    cb_free(&rc);
    cb_free(&rp);
    free(r_so);
    free(r_vo);
    free(r_en);
    free(r_psi);
    free(r_sv);
    free(r_d);
    free(r_i);
    free(pts);
    free(w);
    free(mass);
    free(mask);
    bm_gpu_voronoi_free(ctx);
    return 0;
}

// ---------------------------------------------------------------------------
// 4 callers sharing a HETERO engine and a GPU engine
// ---------------------------------------------------------------------------

static id<MTLDevice> g_dev;
static id<MTLCommandQueue> g_q;

typedef struct hw_tsan {
    bm_gpu_voronoi *ctx;
    uint32_t n;
    float *pts, *w;
    cells_buf ref;
    uint8_t *mask;
    float *rd;
    uint32_t *ri;
    int fails;
} hw_tsan;

#define TS_NX 60u
#define TS_NY 50u
#define TS_NZ 40u

static void *hw_tsan_worker(void *arg)
{
    hw_tsan *t = (hw_tsan *)arg;
    const float L[3] = {1.0f, 1.0f, 1.0f};
    const size_t N = (size_t)TS_NX * TS_NY * TS_NZ;
    cells_buf g;
    cb_make(&g, t->n, 40u);
    float *d = fnew(N);
    uint32_t *ix = unew(N);
    for (int it = 0; it < 6; it++) {
        bm_voronoi_info gi;
        if (gpu_cells(t->ctx, g_dev, g_q, t->n, t->pts, t->w, &g, W_ALL, L,
                      0u, 0, &gi) != BM_OK ||
            rel_l2_ff(t->ref.vol, g.vol, t->n) > 1e-5 ||
            gi.gpu_items + gi.cpu_items != t->n) {
            t->fails++;
        }
        @autoreleasepool {
            id<MTLBuffer> kb = shb(g_dev, t->mask, N);
            id<MTLBuffer> db = shb(g_dev, NULL, N * 4u);
            id<MTLBuffer> ib = shb(g_dev, NULL, N * 4u);
            bm_voronoi_edt_params ep = {{TS_NX, TS_NY, TS_NZ},
                                        {1.0f, 1.25f, 0.8f},
                                        0u,
                                        0u};
            if (bm_gpu_voronoi_edt3d_f32(t->ctx, vb(kb, 0u), vb(db, 0u),
                                         vb(ib, 0u), &ep, NULL) != BM_OK ||
                memcmp(db.contents, t->rd, N * 4u) != 0 ||
                memcmp(ib.contents, t->ri, N * 4u) != 0) {
                t->fails++;
            }
        }
    }
    cb_free(&g);
    free(d);
    free(ix);
    return NULL;
}

static int test_hw_4caller_shared_engine_tsan(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    bm_gpu_voronoi *het = mk_ctx(dev, q, BM_VORONOI_HETERO);
    bm_gpu_voronoi *gpu = mk_ctx(dev, q, BM_VORONOI_GPU);
    CHECK(het != NULL && gpu != NULL, "ctx");
    hw_tsan ts[4];
    pthread_t th[4];
    const float L[3] = {1.0f, 1.0f, 1.0f};
    const size_t N = (size_t)TS_NX * TS_NY * TS_NZ;
    g_dev = dev;
    g_q = q;
    for (int i = 0; i < 4; i++) {
        hw_tsan *t = &ts[i];
        memset(t, 0, sizeof *t);
        t->ctx = i < 2 ? het : gpu;
        uint64_t s = 1900u + (uint64_t)i;
        t->n = 6000u + 1000u * (uint32_t)i;
        t->pts = rand_sites(t->n, L, &s);
        t->w = (i & 1) ? fnew(t->n) : NULL;
        for (uint32_t k = 0u; t->w != NULL && k < t->n; k++) {
            t->w[k] = (float)(rng_u01(&s) * 1e-3);
        }
        cb_make(&t->ref, t->n, 40u);
        CHECK(run_cells(t->n, t->pts, t->w, &t->ref, L, 0u, 0u, NULL) == BM_OK,
              "ref %d", i);
        t->mask = (uint8_t *)xcalloc(N);
        for (size_t v = 0u; v < N; v++) t->mask[v] = rng_u01(&s) < 3e-3;
        t->rd = fnew(N);
        t->ri = unew(N);
        bm_voronoi_edt_params ep = {{TS_NX, TS_NY, TS_NZ},
                                    {1.0f, 1.25f, 0.8f},
                                    0u,
                                    0u};
        CHECK(bm_cpu_voronoi_edt3d_f32(t->mask, t->rd, t->ri, &ep, NULL) ==
                  BM_OK,
              "edt ref %d", i);
    }
    for (int i = 0; i < 4; i++) {
        CHECK(pthread_create(&th[i], NULL, hw_tsan_worker, &ts[i]) == 0,
              "pthread_create");
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    for (int i = 0; i < 4; i++) {
        hw_tsan *t = &ts[i];
        CHECK(t->fails == 0, "caller %d: %d failures", i, t->fails);
        free(t->pts);
        free(t->w);
        cb_free(&t->ref);
        free(t->mask);
        free(t->rd);
        free(t->ri);
    }
    bm_gpu_voronoi_free(het);
    bm_gpu_voronoi_free(gpu);
    g_dev = nil;
    g_q = nil;
    return 0;
}

static int test_hw_tiny_scale_cells_and_sdot(id<MTLDevice> dev,
                                             id<MTLCommandQueue> q)
{
    bm_gpu_voronoi *gpu = mk_ctx(dev, q, BM_VORONOI_GPU);
    CHECK(gpu != NULL, "ctx");
    const float L[3] = {1.0e-3f, 1.0e-3f, 1.0e-3f};
    const double vol_box = box_vol(L);
    const uint32_t n = 128u;
    uint64_t s = 1777u;
    float *pts = rand_sites(n, L, &s);
    pts[0] = 1.0e-12f;
    pts[1] = 1.0e-12f;
    pts[2] = 1.0e-12f;
    pts[3] = 1.1e-12f;
    pts[4] = 1.0e-12f;
    pts[5] = 1.0e-12f;
    pts[6] = 1.0e-12f;
    pts[7] = 1.1e-12f;
    pts[8] = 1.0e-12f;
    pts[9] = 1.0e-12f;
    pts[10] = 1.0e-12f;
    pts[11] = 1.1e-12f;
    cells_buf r, g;
    cb_make(&r, n, 64u);
    cb_make(&g, n, 64u);
    bm_voronoi_info gi;
    CHECK(run_cells(n, pts, NULL, &r, L, 0u, 0u, NULL) == BM_OK, "cpu ref");
    CHECK(gpu_cells(gpu, dev, q, n, pts, NULL, &g, W_ALL, L, 0u, 0, &gi) ==
              BM_OK,
          "gpu tiny-scale tight-cluster cells");
    if (cells_invariants(&g, &gi, vol_box, "gpu tiny-scale tight-cluster") ||
        cells_close(&r, &g, W_ALL, vol_box, "gpu tiny-scale tight-cluster")) {
        cb_free(&r);
        cb_free(&g);
        free(pts);
        bm_gpu_voronoi_free(gpu);
        return 1;
    }
    CHECK(g.vol[0] > 0.0f && isfinite(g.vol[0]),
          "gpu tight-cluster site 0 finite volume: gpu=%.9g cpu=%.9g",
          g.vol[0], r.vol[0]);
    cb_free(&r);
    cb_free(&g);
    free(pts);

    pts = rand_sites(n, L, &s);
    float *mass = fnew(n);
    double ms = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        mass[i] = (float)(0.8 + 0.4 * rng_u01(&s));
        ms += mass[i];
    }
    for (uint32_t i = 0u; i < n; i++) {
        mass[i] = (float)(mass[i] * vol_box / ms);
    }
    float *w1 = fnew(n), *v1 = fnew(n);
    bm_voronoi_sdot_params sp = {{L[0], L[1], L[2]}, 0u, 24u, 300u,
                                 1e-5f,              1e-4f, 0u};
    bm_status st;
    @autoreleasepool {
        id<MTLBuffer> sb = shb(dev, pts, (size_t)n * 12u);
        id<MTLBuffer> mb = shb(dev, mass, (size_t)n * 4u);
        id<MTLBuffer> wb = shb(dev, w1, (size_t)n * 4u);
        id<MTLBuffer> vbf = shb(dev, NULL, (size_t)n * 4u);
        st = bm_gpu_voronoi_sdot3d_f32(gpu, n, vb(sb, 0u), vb(mb, 0u),
                                       vb(wb, 0u), vb(vbf, 0u), &sp, &gi);
        if (st == BM_OK) {
            rdb(dev, q, wb, w1, (size_t)n * 4u);
            rdb(dev, q, vbf, v1, (size_t)n * 4u);
        }
    }
    CHECK(st == BM_OK, "gpu tiny-box sdot status %d", st);
    for (uint32_t i = 0u; i < n; i++) {
        CHECK(isfinite(w1[i]) && isfinite(v1[i]) && v1[i] > 0.0f,
              "gpu tiny-box sdot finite %u", i);
    }
    free(pts);
    free(mass);
    free(w1);
    free(v1);
    bm_gpu_voronoi_free(gpu);
    return 0;
}

static int run_hw_suite(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            printf("test_voronoi hw: no Metal device, skipping\n");
            return 77;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        RUN(test_hw_create_and_guards, dev, q);
        RUN(test_hw_parity, dev, q);
        RUN(test_hw_tiny_scale_cells_and_sdot, dev, q);
        RUN(test_hw_status_parity, dev, q);
        RUN(test_hw_private_matrix, dev, q);
        RUN(test_hw_hetero_splits_and_recal, dev, q);
        RUN(test_hw_single_cb_chaining_and_canaries, dev, q);
        RUN(test_hw_4caller_shared_engine_tsan, dev, q);
    }
    if (g_fails != 0) return 1;
    printf("test_voronoi hw: all checks passed\n");
    return 0;
}
