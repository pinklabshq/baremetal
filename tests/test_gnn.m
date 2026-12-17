// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <baremetal/gnn.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fails = 0;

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

#define RUN(fn)                                                                \
    do {                                                                       \
        if (fn() != 0) {                                                       \
            fprintf(stderr, "  -> test %s failed\n", #fn);                     \
            return 1;                                                          \
        }                                                                      \
    } while (0)

#define PARITY 1e-5

static uint64_t rng_next(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static float rng_u01(uint64_t *s)
{
    return (float)((rng_next(s) >> 40) * (1.0 / 16777216.0));
}

static float rng_sym(uint64_t *s, float scale)
{
    return (2.0f * rng_u01(s) - 1.0f) * scale;
}

static float *rand_f(size_t n, float scale, uint64_t seed)
{
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 0x1234567ull;
    float *p = (float *)malloc((n > 0u ? n : 1u) * sizeof(float));
    for (size_t i = 0u; i < n; i++) p[i] = rng_sym(&s, scale);
    return p;
}

static float *rand_pos(size_t n, float lo, float hi, uint64_t seed)
{
    uint64_t s = seed * 0xD1B54A32D192ED03ull + 0x777ull;
    float *p = (float *)malloc((n > 0u ? n : 1u) * sizeof(float));
    for (size_t i = 0u; i < n; i++) p[i] = lo + (hi - lo) * rng_u01(&s);
    return p;
}

static double *to_d(const float *a, size_t n)
{
    double *d = (double *)malloc((n > 0u ? n : 1u) * sizeof(double));
    for (size_t i = 0u; i < n; i++) d[i] = (double)a[i];
    return d;
}

static double rel_l2_f32_f64(const float *a, const double *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = (double)a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    if (den < 1e-30) return sqrt(num);
    return sqrt(num / den);
}

static double rel_l2_f32(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    if (den < 1e-30) return sqrt(num);
    return sqrt(num / den);
}

static double rel_l2_f64(const double *a, const double *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    if (den < 1e-30) return sqrt(num);
    return sqrt(num / den);
}

static double rms_f32(const float *a, size_t n)
{
    double s = 0.0;
    for (size_t i = 0u; i < n; i++) s += (double)a[i] * (double)a[i];
    return n > 0u ? sqrt(s / (double)n) : 0.0;
}

// ---------------------------------------------------------------------------
// Test graphs
// ---------------------------------------------------------------------------

typedef struct tgraph {
    uint32_t n_dst, n_src, n_edges;
    uint32_t *rp, *ci;
} tgraph;

static void tg_free(tgraph *g)
{
    free(g->rp);
    free(g->ci);
    g->rp = NULL;
    g->ci = NULL;
}

// Row degrees are uniform in [0, 2 avg]; every iso-th row is empty; hub rows
// spread evenly through the rows take hub_deg[] edges; self_loop puts the row
// itself first in every non-empty row with i < n_src.
static void tg_make(tgraph *g, uint32_t n_dst, uint32_t n_src, uint32_t avg,
                    const uint32_t *hub_deg, uint32_t n_hubs, uint32_t iso,
                    int self_loop, uint64_t seed)
{
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 0xABCDEFull;
    g->n_dst = n_dst;
    g->n_src = n_src;
    g->rp = (uint32_t *)calloc((size_t)n_dst + 1u, sizeof(uint32_t));
    uint32_t *deg = (uint32_t *)calloc(n_dst, sizeof(uint32_t));
    for (uint32_t i = 0u; i < n_dst; i++) {
        deg[i] = avg > 0u ? (uint32_t)(rng_next(&s) % (2u * avg + 1u)) : 0u;
        if (self_loop && i < n_src && deg[i] == 0u) deg[i] = 1u;
        if (iso > 0u && i % iso == iso - 1u) deg[i] = 0u;
    }
    for (uint32_t h = 0u; h < n_hubs; h++) {
        uint32_t r = (uint32_t)(((uint64_t)h * 2u + 1u) * n_dst /
                                (2u * (uint64_t)n_hubs));
        if (iso > 0u && r % iso == iso - 1u) r = r > 0u ? r - 1u : r + 1u;
        deg[r] = hub_deg[h];
    }
    for (uint32_t i = 0u; i < n_dst; i++) g->rp[i + 1u] = g->rp[i] + deg[i];
    g->n_edges = g->rp[n_dst];
    g->ci = (uint32_t *)malloc(((size_t)g->n_edges + 1u) * sizeof(uint32_t));
    for (uint32_t i = 0u; i < n_dst; i++) {
        for (uint32_t e = g->rp[i]; e < g->rp[i + 1u]; e++) {
            g->ci[e] = (uint32_t)(rng_next(&s) % n_src);
        }
        if (self_loop && i < n_src && deg[i] > 0u) g->ci[g->rp[i]] = i;
    }
    free(deg);
}

// Block-diagonal mini-batch of small molecules: every atom bonds to 1..4
// atoms of its own molecule plus itself.
static void tg_molecular(tgraph *g, uint32_t mols, uint32_t atoms,
                         uint64_t seed)
{
    uint64_t s = seed * 0x2545F4914F6CDD1Dull + 0x99ull;
    const uint32_t n = mols * atoms;
    g->n_dst = n;
    g->n_src = n;
    g->rp = (uint32_t *)calloc((size_t)n + 1u, sizeof(uint32_t));
    for (uint32_t i = 0u; i < n; i++) {
        g->rp[i + 1u] = g->rp[i] + 2u + (uint32_t)(rng_next(&s) % 4u);
    }
    g->n_edges = g->rp[n];
    g->ci = (uint32_t *)malloc((size_t)g->n_edges * sizeof(uint32_t));
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t base = (i / atoms) * atoms;
        g->ci[g->rp[i]] = i;
        for (uint32_t e = g->rp[i] + 1u; e < g->rp[i + 1u]; e++) {
            g->ci[e] = base + (uint32_t)(rng_next(&s) % atoms);
        }
    }
}

static void rand_perm(uint32_t *p, uint32_t n, uint64_t seed)
{
    uint64_t s = seed * 0xBF58476D1CE4E5B9ull + 0x5ull;
    for (uint32_t i = 0u; i < n; i++) p[i] = i;
    for (uint32_t i = n; i > 1u; i--) {
        uint32_t j = (uint32_t)(rng_next(&s) % i);
        uint32_t t = p[i - 1u];
        p[i - 1u] = p[j];
        p[j] = t;
    }
}

// Relabels destinations by pd and sources by ps, keeping each row's edge
// order; emap[old edge] = new edge.
static void tg_permute(const tgraph *g, const uint32_t *pd, const uint32_t *ps,
                       tgraph *o, uint32_t *emap)
{
    o->n_dst = g->n_dst;
    o->n_src = g->n_src;
    o->n_edges = g->n_edges;
    o->rp = (uint32_t *)calloc((size_t)g->n_dst + 1u, sizeof(uint32_t));
    o->ci = (uint32_t *)malloc(((size_t)g->n_edges + 1u) * sizeof(uint32_t));
    for (uint32_t i = 0u; i < g->n_dst; i++) {
        o->rp[pd[i] + 1u] = g->rp[i + 1u] - g->rp[i];
    }
    for (uint32_t i = 0u; i < g->n_dst; i++) o->rp[i + 1u] += o->rp[i];
    for (uint32_t i = 0u; i < g->n_dst; i++) {
        for (uint32_t e = g->rp[i]; e < g->rp[i + 1u]; e++) {
            uint32_t ne = o->rp[pd[i]] + (e - g->rp[i]);
            o->ci[ne] = ps[g->ci[e]];
            emap[e] = ne;
        }
    }
}

static bm_gnn_graph *tg_build(const tgraph *g, void *dev, uint32_t flags)
{
    bm_gnn_graph *out = NULL;
    char msg[256];
    bm_status st = bm_gnn_graph_create(dev, g->n_dst, g->n_src, g->n_edges,
                                       g->rp, g->ci, flags, &out, msg,
                                       sizeof msg);
    if (st != BM_OK) {
        fprintf(stderr, "graph_create failed (%d): %s\n", (int)st, msg);
        return NULL;
    }
    return out;
}

static uint32_t tg_deg(const tgraph *g, uint32_t i)
{
    return g->rp[i + 1u] - g->rp[i];
}

// ---------------------------------------------------------------------------
// Independent pure-double references
// ---------------------------------------------------------------------------

static double ref_dinv(const tgraph *g, uint32_t j)
{
    uint32_t d = tg_deg(g, j);
    return d > 0u ? 1.0 / sqrt((double)d) : 0.0;
}

static double ref_act(double x, bm_gnn_act a)
{
    switch (a) {
    case BM_GNN_ACT_RELU: return x > 0.0 ? x : 0.0;
    case BM_GNN_ACT_GELU:
        return 0.5 * x *
               (1.0 + tanh(sqrt(2.0 / M_PI) * (x + 0.044715 * x * x * x)));
    case BM_GNN_ACT_SILU: return x / (1.0 + exp(-x));
    default: return x;
    }
}

static void ref_agg_d(const tgraph *g, const double *x, const double *w,
                      uint32_t F, bm_gnn_agg agg, double *y)
{
    for (uint32_t i = 0u; i < g->n_dst; i++) {
        const uint32_t r0 = g->rp[i], r1 = g->rp[i + 1u], deg = r1 - r0;
        for (uint32_t f = 0u; f < F; f++) {
            double acc = agg == BM_GNN_AGG_MAX ? -INFINITY : 0.0;
            for (uint32_t e = r0; e < r1; e++) {
                const uint32_t j = g->ci[e];
                double c = w != NULL ? w[e] : 1.0;
                if (agg == BM_GNN_AGG_GCN_SYM) {
                    c *= ref_dinv(g, i) * ref_dinv(g, j);
                }
                double m = c * x[(size_t)j * F + f];
                if (agg == BM_GNN_AGG_MAX) {
                    if (m > acc) acc = m;
                } else {
                    acc += m;
                }
            }
            if (deg == 0u) acc = 0.0;
            if (agg == BM_GNN_AGG_MEAN && deg > 0u) acc /= (double)deg;
            y[(size_t)i * F + f] = acc;
        }
    }
}

static void ref_spmm(const tgraph *g, const float *x, const float *w,
                     uint32_t F, bm_gnn_agg agg, double *y)
{
    double *xd = to_d(x, (size_t)g->n_src * F);
    double *wd = w != NULL ? to_d(w, g->n_edges) : NULL;
    ref_agg_d(g, xd, wd, F, agg, y);
    free(xd);
    free(wd);
}

// y[m, n] = x[m, k] W[n, k]^T
static void ref_xwt(const double *x, size_t m, size_t k, const double *w,
                    size_t n, double *y)
{
    for (size_t i = 0u; i < m; i++) {
        for (size_t o = 0u; o < n; o++) {
            double s = 0.0;
            for (size_t c = 0u; c < k; c++) s += x[i * k + c] * w[o * k + c];
            y[i * n + o] = s;
        }
    }
}

static void ref_sage_d(const tgraph *g, const double *x, const double *w,
                       const double *wn, const double *ws, const double *b,
                       uint32_t fi, uint32_t fo, bm_gnn_agg agg,
                       bm_gnn_act act, double *y)
{
    const size_t n = g->n_dst;
    double *ag = (double *)malloc(n * fi * sizeof(double) + 8u);
    double *t1 = (double *)malloc(n * fo * sizeof(double) + 8u);
    double *t2 = (double *)malloc(n * fo * sizeof(double) + 8u);
    ref_agg_d(g, x, w, fi, agg, ag);
    ref_xwt(ag, n, fi, wn, fo, t1);
    ref_xwt(x, n, fi, ws, fo, t2);
    for (size_t i = 0u; i < n; i++) {
        for (size_t o = 0u; o < fo; o++) {
            double h = t1[i * fo + o] + t2[i * fo + o] + (b != NULL ? b[o] : 0.0);
            y[i * fo + o] = ref_act(h, act);
        }
    }
    free(ag);
    free(t1);
    free(t2);
}

static void ref_sage(const tgraph *g, const float *x, const float *w,
                     const float *wn, const float *ws, const float *b,
                     uint32_t fi, uint32_t fo, bm_gnn_agg agg, bm_gnn_act act,
                     double *y)
{
    double *xd = to_d(x, (size_t)g->n_src * fi);
    double *wd = w != NULL ? to_d(w, g->n_edges) : NULL;
    double *wnd = to_d(wn, (size_t)fo * fi), *wsd = to_d(ws, (size_t)fo * fi);
    double *bd = b != NULL ? to_d(b, fo) : NULL;
    ref_sage_d(g, xd, wd, wnd, wsd, bd, fi, fo, agg, act, y);
    free(xd);
    free(wd);
    free(wnd);
    free(wsd);
    free(bd);
}

static double ref_lrelu(double z, double s) { return z > 0.0 ? z : z * s; }

static void ref_gat_fwd(const tgraph *g, uint32_t H, uint32_t D, double slope,
                        const double *q, const double *k, const double *v,
                        const double *a, double *out, double *lse,
                        double *alpha)
{
    const size_t HD = (size_t)H * D;
    for (uint32_t i = 0u; i < g->n_dst; i++) {
        const uint32_t r0 = g->rp[i], r1 = g->rp[i + 1u];
        for (uint32_t h = 0u; h < H; h++) {
            const double *qi = q + i * HD + (size_t)h * D;
            double *oi = out + i * HD + (size_t)h * D;
            for (uint32_t d = 0u; d < D; d++) oi[d] = 0.0;
            if (r1 == r0) {
                if (lse != NULL) lse[(size_t)i * H + h] = -INFINITY;
                continue;
            }
            double m = -INFINITY;
            for (uint32_t e = r0; e < r1; e++) {
                const double *kj = k + (size_t)g->ci[e] * HD + (size_t)h * D;
                double s = 0.0;
                for (uint32_t d = 0u; d < D; d++) {
                    s += a[(size_t)h * D + d] * ref_lrelu(qi[d] + kj[d], slope);
                }
                if (alpha != NULL) alpha[(size_t)e * H + h] = s;
                if (s > m) m = s;
            }
            double sum = 0.0;
            for (uint32_t e = r0; e < r1; e++) {
                const double *kj = k + (size_t)g->ci[e] * HD + (size_t)h * D;
                double s = 0.0;
                for (uint32_t d = 0u; d < D; d++) {
                    s += a[(size_t)h * D + d] * ref_lrelu(qi[d] + kj[d], slope);
                }
                double p = exp(s - m);
                sum += p;
                const double *vj = v + (size_t)g->ci[e] * HD + (size_t)h * D;
                for (uint32_t d = 0u; d < D; d++) oi[d] += p * vj[d];
                if (alpha != NULL) alpha[(size_t)e * H + h] = p;
            }
            for (uint32_t d = 0u; d < D; d++) oi[d] /= sum;
            if (alpha != NULL) {
                for (uint32_t e = r0; e < r1; e++) {
                    alpha[(size_t)e * H + h] /= sum;
                }
            }
            if (lse != NULL) lse[(size_t)i * H + h] = m + log(sum);
        }
    }
}

static void ref_gat_bwd(const tgraph *g, uint32_t H, uint32_t D, double slope,
                        const double *q, const double *k, const double *v,
                        const double *a, const double *dout, double *dq,
                        double *dk, double *dv, double *da)
{
    const size_t HD = (size_t)H * D;
    const size_t nq = g->n_dst * HD, nk = g->n_src * HD;
    double *out = (double *)malloc((nq + 1u) * sizeof(double));
    double *alpha =
        (double *)malloc(((size_t)g->n_edges * H + 1u) * sizeof(double));
    ref_gat_fwd(g, H, D, slope, q, k, v, a, out, NULL, alpha);
    memset(dq, 0, nq * sizeof(double));
    memset(dk, 0, nk * sizeof(double));
    memset(dv, 0, nk * sizeof(double));
    memset(da, 0, HD * sizeof(double));
    for (uint32_t i = 0u; i < g->n_dst; i++) {
        for (uint32_t h = 0u; h < H; h++) {
            const size_t qo = i * HD + (size_t)h * D;
            double delta = 0.0;
            for (uint32_t d = 0u; d < D; d++) delta += dout[qo + d] * out[qo + d];
            for (uint32_t e = g->rp[i]; e < g->rp[i + 1u]; e++) {
                const size_t ko = (size_t)g->ci[e] * HD + (size_t)h * D;
                const double al = alpha[(size_t)e * H + h];
                double dal = 0.0;
                for (uint32_t d = 0u; d < D; d++) {
                    dal += dout[qo + d] * v[ko + d];
                    dv[ko + d] += al * dout[qo + d];
                }
                const double ds = al * (dal - delta);
                for (uint32_t d = 0u; d < D; d++) {
                    double z = q[qo + d] + k[ko + d];
                    da[(size_t)h * D + d] += ds * ref_lrelu(z, slope);
                    double gz = ds * a[(size_t)h * D + d] * (z > 0.0 ? 1.0 : slope);
                    dq[qo + d] += gz;
                    dk[ko + d] += gz;
                }
            }
        }
    }
    free(out);
    free(alpha);
}

static void ref_softmax(const tgraph *g, const float *lg, uint32_t H,
                        double *alpha, double *lse)
{
    for (uint32_t i = 0u; i < g->n_dst; i++) {
        const uint32_t r0 = g->rp[i], r1 = g->rp[i + 1u];
        for (uint32_t h = 0u; h < H; h++) {
            if (r0 == r1) {
                lse[(size_t)i * H + h] = -INFINITY;
                continue;
            }
            double m = -INFINITY, s = 0.0;
            for (uint32_t e = r0; e < r1; e++) {
                double x = lg[(size_t)e * H + h];
                if (x > m) m = x;
            }
            for (uint32_t e = r0; e < r1; e++) {
                s += exp((double)lg[(size_t)e * H + h] - m);
            }
            for (uint32_t e = r0; e < r1; e++) {
                alpha[(size_t)e * H + h] =
                    exp((double)lg[(size_t)e * H + h] - m) / s;
            }
            lse[(size_t)i * H + h] = m + log(s);
        }
    }
}

static void ref_sddmm(const tgraph *g, const float *q, const float *k,
                      uint32_t H, uint32_t D, double scale, double *out)
{
    const size_t HD = (size_t)H * D;
    for (uint32_t i = 0u; i < g->n_dst; i++) {
        for (uint32_t e = g->rp[i]; e < g->rp[i + 1u]; e++) {
            const uint32_t j = g->ci[e];
            for (uint32_t h = 0u; h < H; h++) {
                double s = 0.0;
                for (uint32_t d = 0u; d < D; d++) {
                    s += (double)q[i * HD + (size_t)h * D + d] *
                         (double)k[j * HD + (size_t)h * D + d];
                }
                out[(size_t)e * H + h] = scale * s;
            }
        }
    }
}

static void ref_scatter(const tgraph *g, const float *src, uint32_t F,
                        bm_gnn_reduce red, double *out, uint32_t *arg)
{
    for (uint32_t i = 0u; i < g->n_dst; i++) {
        const uint32_t r0 = g->rp[i], r1 = g->rp[i + 1u];
        for (uint32_t f = 0u; f < F; f++) {
            double acc = 0.0;
            uint32_t best = BM_GNN_ARG_NONE;
            for (uint32_t e = r0; e < r1; e++) {
                double x = src[(size_t)e * F + f];
                if (red == BM_GNN_REDUCE_MAX || red == BM_GNN_REDUCE_MIN) {
                    int better = best == BM_GNN_ARG_NONE ||
                                 (red == BM_GNN_REDUCE_MAX ? x > acc : x < acc);
                    if (better) {
                        acc = x;
                        best = e;
                    }
                } else {
                    acc += x;
                }
            }
            if (red == BM_GNN_REDUCE_MEAN && r1 > r0) acc /= (double)(r1 - r0);
            out[(size_t)i * F + f] = acc;
            if (arg != NULL) arg[(size_t)i * F + f] = best;
        }
    }
}

static void ref_layer(const tgraph *g, const float *x, const float *wts,
                      const bm_gnn_layer_params *p, double *y)
{
    const size_t n = g->n_dst;
    size_t fmax = p->layer[0].f_in;
    for (uint32_t l = 0u; l < p->n_layers; l++) {
        if (p->layer[l].f_out > fmax) fmax = p->layer[l].f_out;
    }
    double *cur = (double *)malloc(n * fmax * sizeof(double));
    double *h = (double *)malloc(n * fmax * sizeof(double));
    for (size_t i = 0u; i < n * p->layer[0].f_in; i++) cur[i] = (double)x[i];
    double *t1 = (double *)malloc(n * fmax * sizeof(double));
    double *t2 = (double *)malloc(n * fmax * sizeof(double));
    double *wd = to_d(wts, bm_gnn_layer_weight_count(p));
    const double *wp = wd;
    for (uint32_t l = 0u; l < p->n_layers; l++) {
        const bm_gnn_layer_desc *d = &p->layer[l];
        const size_t fi = d->f_in, fo = d->f_out;
        const double *bias;
        if (d->kind == BM_GNN_LAYER_GCN) {
            ref_agg_d(g, cur, NULL, (uint32_t)fi, BM_GNN_AGG_GCN_SYM, t1);
            ref_xwt(t1, n, fi, wp, fo, h);
            bias = wp + fo * fi;
            wp += fo * fi + fo;
        } else if (d->kind == BM_GNN_LAYER_SAGE) {
            ref_sage_d(g, cur, NULL, wp, wp + fo * fi, NULL, (uint32_t)fi,
                       (uint32_t)fo, d->agg, BM_GNN_ACT_NONE, h);
            bias = wp + 2u * fo * fi;
            wp += 2u * fo * fi + fo;
        } else {
            ref_xwt(cur, n, fi, wp, fo, t1);
            ref_xwt(cur, n, fi, wp + fo * fi, fo, t2);
            ref_gat_fwd(g, d->heads, (uint32_t)(fo / d->heads), d->neg_slope,
                        t2, t1, t1, wp + 2u * fo * fi, h, NULL, NULL);
            bias = wp + 2u * fo * fi + fo;
            wp += 2u * fo * fi + 2u * fo;
        }
        for (size_t i = 0u; i < n; i++) {
            double *hr = h + i * fo;
            for (size_t o = 0u; o < fo; o++) {
                hr[o] += bias[o];
                if (d->residual) hr[o] += cur[i * fi + o];
            }
            if (d->layer_norm) {
                double mu = 0.0, var = 0.0;
                for (size_t o = 0u; o < fo; o++) mu += hr[o];
                mu /= (double)fo;
                for (size_t o = 0u; o < fo; o++) {
                    var += (hr[o] - mu) * (hr[o] - mu);
                }
                var /= (double)fo;
                double inv = 1.0 / sqrt(var + (double)p->ln_eps);
                for (size_t o = 0u; o < fo; o++) {
                    hr[o] = (hr[o] - mu) * inv * wp[o] + wp[fo + o];
                }
            }
            for (size_t o = 0u; o < fo; o++) hr[o] = ref_act(hr[o], d->act);
        }
        if (d->layer_norm) wp += 2u * fo;
        double *tmp = cur;
        cur = h;
        h = tmp;
    }
    memcpy(y, cur, n * p->layer[p->n_layers - 1u].f_out * sizeof(double));
    free(cur);
    free(h);
    free(t1);
    free(t2);
    free(wd);
}

// Central finite differences of L = sum dout * out over every element of
// q, k, v, and a, in double.
static double gat_loss(const tgraph *g, uint32_t H, uint32_t D, double slope,
                       const double *q, const double *k, const double *v,
                       const double *a, const double *dout, double *scratch)
{
    ref_gat_fwd(g, H, D, slope, q, k, v, a, scratch, NULL, NULL);
    double s = 0.0;
    const size_t nq = (size_t)g->n_dst * H * D;
    for (size_t i = 0u; i < nq; i++) s += dout[i] * scratch[i];
    return s;
}

static void gat_fd(const tgraph *g, uint32_t H, uint32_t D, double slope,
                   double *q, double *k, double *v, double *a,
                   const double *dout, double *gq, double *gk, double *gv,
                   double *ga)
{
    const size_t HD = (size_t)H * D;
    const size_t nq = g->n_dst * HD, nk = g->n_src * HD;
    double *scr = (double *)malloc((nq + 1u) * sizeof(double));
    double *arrs[4] = {q, k, v, a};
    double *grads[4] = {gq, gk, gv, ga};
    size_t lens[4] = {nq, nk, nk, HD};
    for (int t = 0; t < 4; t++) {
        for (size_t i = 0u; i < lens[t]; i++) {
            const double x0 = arrs[t][i];
            const double step = 1e-6 * (fabs(x0) > 1.0 ? fabs(x0) : 1.0);
            arrs[t][i] = x0 + step;
            double lp = gat_loss(g, H, D, slope, q, k, v, a, dout, scr);
            arrs[t][i] = x0 - step;
            double lm = gat_loss(g, H, D, slope, q, k, v, a, dout, scr);
            arrs[t][i] = x0;
            grads[t][i] = (lp - lm) / (2.0 * step);
        }
    }
    free(scr);
}

static void fill_layer3(bm_gnn_layer_params *p, uint32_t f, uint32_t heads)
{
    memset(p, 0, sizeof *p);
    p->n_layers = 3u;
    p->ln_eps = 1e-5f;
    p->layer[0] = (bm_gnn_layer_desc){BM_GNN_LAYER_GCN, f, f, 0u,
                                      BM_GNN_AGG_SUM, BM_GNN_ACT_RELU, 1u, 1u,
                                      0.0f};
    p->layer[1] = (bm_gnn_layer_desc){BM_GNN_LAYER_SAGE, f, f, 0u,
                                      BM_GNN_AGG_MEAN, BM_GNN_ACT_GELU, 1u, 0u,
                                      0.0f};
    p->layer[2] = (bm_gnn_layer_desc){BM_GNN_LAYER_GATV2, f, f, heads,
                                      BM_GNN_AGG_SUM, BM_GNN_ACT_SILU, 0u, 1u,
                                      0.2f};
}

// Packed weights for p, scaled so activations stay O(1) through the layers;
// LayerNorm gammas near 1 and betas near 0.
static float *layer_weights(const bm_gnn_layer_params *p, uint64_t seed)
{
    const size_t nw = bm_gnn_layer_weight_count(p);
    float *w = rand_f(nw, 1.0f, seed);
    size_t off = 0u;
    uint64_t s = seed + 17u;
    for (uint32_t l = 0u; l < p->n_layers; l++) {
        const bm_gnn_layer_desc *d = &p->layer[l];
        const size_t fi = d->f_in, fo = d->f_out;
        const float sc = 1.0f / sqrtf((float)fi);
        size_t nmat = d->kind == BM_GNN_LAYER_GCN ? 1u : 2u;
        for (size_t i = 0u; i < nmat * fo * fi; i++) w[off + i] *= sc;
        off += nmat * fo * fi;
        if (d->kind == BM_GNN_LAYER_GATV2) off += fo;
        for (size_t i = 0u; i < fo; i++) w[off + i] *= 0.1f;
        off += fo;
        if (d->layer_norm) {
            for (size_t i = 0u; i < fo; i++) {
                w[off + i] = 1.0f + rng_sym(&s, 0.2f);
                w[off + fo + i] = rng_sym(&s, 0.1f);
            }
            off += 2u * fo;
        }
    }
    return w;
}

// ---------------------------------------------------------------------------
// Shared graph zoo: Erdos-Renyi-like with self loops and isolated rows, a
// power-law hub graph whose hubs straddle BM_GNN_HUB_DEGREE, a bipartite
// rectangular graph, a molecular mini-batch, and the degenerate shapes.
// ---------------------------------------------------------------------------

enum { Z_ER, Z_HUB, Z_BIP, Z_MOL, Z_ONE, Z_LOOP1, Z_EMPTY, Z_COUNT };

static const char *const zoo_name[Z_COUNT] = {
    "er", "hub", "bipartite", "molecular", "n1e0", "n1e1", "isolated"};

static void zoo_make(int z, tgraph *g, uint64_t seed)
{
    static const uint32_t hubs[6] = {300u, 1000u, 2600u, 257u, 256u, 513u};
    static const uint32_t bhub[1] = {700u};
    switch (z) {
    case Z_ER: tg_make(g, 700u, 700u, 6u, NULL, 0u, 11u, 1, seed); break;
    case Z_HUB: tg_make(g, 900u, 900u, 3u, hubs, 6u, 13u, 1, seed); break;
    case Z_BIP: tg_make(g, 300u, 1100u, 9u, bhub, 1u, 17u, 0, seed); break;
    case Z_MOL: tg_molecular(g, 40u, 18u, seed); break;
    case Z_ONE: tg_make(g, 1u, 1u, 0u, NULL, 0u, 0u, 0, seed); break;
    case Z_LOOP1: tg_make(g, 1u, 1u, 0u, NULL, 0u, 0u, 1, seed); break;
    default: tg_make(g, 5u, 5u, 0u, NULL, 0u, 0u, 0, seed); break;
    }
}

static int square(const tgraph *g) { return g->n_dst == g->n_src; }

// ---------------------------------------------------------------------------
// Validators and guards
// ---------------------------------------------------------------------------

static int test_validators(void)
{
    bm_gnn_spmm_params sp = {16u, BM_GNN_AGG_SUM, 0u, 0u};
    CHECK(bm_gnn_spmm_params_check(&sp) == BM_OK, "spmm ok");
    CHECK(bm_gnn_spmm_params_check(NULL) == BM_ERR_ARG, "spmm NULL");
    sp.flags = 1u;
    CHECK(bm_gnn_spmm_params_check(&sp) == BM_ERR_ARG, "spmm flags");
    sp.flags = 0u;
    sp.agg = (bm_gnn_agg)4;
    CHECK(bm_gnn_spmm_params_check(&sp) == BM_ERR_ARG, "spmm agg");
    sp.agg = BM_GNN_AGG_MAX;
    sp.feat = 0u;
    CHECK(bm_gnn_spmm_params_check(&sp) == BM_ERR_RANGE, "spmm feat 0");
    sp.feat = BM_GNN_MAX_FEAT + 1u;
    CHECK(bm_gnn_spmm_params_check(&sp) == BM_ERR_RANGE, "spmm feat cap");
    sp.feat = BM_GNN_MAX_FEAT;
    sp.threads = BM_GNN_MAX_THREADS + 1u;
    CHECK(bm_gnn_spmm_params_check(&sp) == BM_ERR_RANGE, "spmm threads");

    bm_gnn_sage_params sg = {8u, 8u, BM_GNN_AGG_MEAN, BM_GNN_ACT_GELU, 0u, 0u};
    CHECK(bm_gnn_sage_params_check(&sg) == BM_OK, "sage ok");
    sg.act = (bm_gnn_act)4;
    CHECK(bm_gnn_sage_params_check(&sg) == BM_ERR_ARG, "sage act");
    sg.act = BM_GNN_ACT_SILU;
    sg.f_in = BM_GNN_MAX_DENSE_FEAT + 1u;
    CHECK(bm_gnn_sage_params_check(&sg) == BM_ERR_RANGE, "sage f_in");
    sg.f_in = 8u;
    sg.f_out = 0u;
    CHECK(bm_gnn_sage_params_check(&sg) == BM_ERR_RANGE, "sage f_out");

    bm_gnn_gat_params gp = {8u, 32u, 0.2f, 0u, 0u};
    CHECK(bm_gnn_gat_params_check(&gp) == BM_OK, "gat ok");
    gp.neg_slope = NAN;
    CHECK(bm_gnn_gat_params_check(&gp) == BM_ERR_NONFINITE, "gat slope nan");
    gp.neg_slope = -0.1f;
    CHECK(bm_gnn_gat_params_check(&gp) == BM_ERR_RANGE, "gat slope <0");
    gp.neg_slope = 1.5f;
    CHECK(bm_gnn_gat_params_check(&gp) == BM_ERR_RANGE, "gat slope >1");
    gp.neg_slope = 1.0f;
    gp.heads = BM_GNN_MAX_HEADS + 1u;
    CHECK(bm_gnn_gat_params_check(&gp) == BM_ERR_RANGE, "gat heads");
    gp.heads = 0u;
    CHECK(bm_gnn_gat_params_check(&gp) == BM_ERR_RANGE, "gat heads 0");
    gp.heads = 1u;
    gp.head_dim = BM_GNN_MAX_HEAD_DIM + 1u;
    CHECK(bm_gnn_gat_params_check(&gp) == BM_ERR_RANGE, "gat head_dim");
    gp.head_dim = BM_GNN_MAX_HEAD_DIM;
    gp.flags = 2u;
    CHECK(bm_gnn_gat_params_check(&gp) == BM_ERR_ARG, "gat flags");

    bm_gnn_softmax_params sm = {16u, 0u, 0u};
    CHECK(bm_gnn_softmax_params_check(&sm) == BM_OK, "softmax ok");
    sm.heads = 17u;
    CHECK(bm_gnn_softmax_params_check(&sm) == BM_ERR_RANGE, "softmax heads");
    sm.heads = 0u;
    CHECK(bm_gnn_softmax_params_check(&sm) == BM_ERR_RANGE, "softmax 0");
    CHECK(bm_gnn_softmax_params_check(NULL) == BM_ERR_ARG, "softmax NULL");

    bm_gnn_sddmm_params sd = {8u, 256u, 0.125f, 0u, 0u};
    CHECK(bm_gnn_sddmm_params_check(&sd) == BM_OK, "sddmm ok");
    sd.scale = INFINITY;
    CHECK(bm_gnn_sddmm_params_check(&sd) == BM_ERR_NONFINITE, "sddmm inf");
    sd.scale = 2e15f;
    CHECK(bm_gnn_sddmm_params_check(&sd) == BM_ERR_RANGE, "sddmm scale");
    sd.scale = 1.0f;
    sd.head_dim = 257u;
    CHECK(bm_gnn_sddmm_params_check(&sd) == BM_ERR_RANGE, "sddmm dim");

    bm_gnn_scatter_params sc = {4u, BM_GNN_REDUCE_MIN, 0u, 0u};
    CHECK(bm_gnn_scatter_params_check(&sc) == BM_OK, "scatter ok");
    sc.reduce = (bm_gnn_reduce)4;
    CHECK(bm_gnn_scatter_params_check(&sc) == BM_ERR_ARG, "scatter reduce");
    sc.reduce = BM_GNN_REDUCE_SUM;
    sc.feat = 0u;
    CHECK(bm_gnn_scatter_params_check(&sc) == BM_ERR_RANGE, "scatter feat");

    bm_gnn_layer_params lp;
    fill_layer3(&lp, 16u, 4u);
    CHECK(bm_gnn_layer_params_check(&lp) == BM_OK, "layer ok");
    CHECK(bm_gnn_layer_weight_count(&lp) == 304u + 528u + 576u,
          "layer weight count %zu", bm_gnn_layer_weight_count(&lp));
    bm_gnn_layer_params bad = lp;
    bad.n_layers = 0u;
    CHECK(bm_gnn_layer_params_check(&bad) == BM_ERR_RANGE, "layer n 0");
    CHECK(bm_gnn_layer_weight_count(&bad) == 0u, "layer count invalid");
    bad.n_layers = BM_GNN_MAX_LAYERS + 1u;
    CHECK(bm_gnn_layer_params_check(&bad) == BM_ERR_RANGE, "layer n cap");
    bad = lp;
    bad.ln_eps = 0.0f;
    CHECK(bm_gnn_layer_params_check(&bad) == BM_ERR_RANGE, "layer eps 0");
    bad.ln_eps = NAN;
    CHECK(bm_gnn_layer_params_check(&bad) == BM_ERR_NONFINITE, "layer eps");
    bad = lp;
    bad.layer[1].f_in = 8u;
    bad.layer[1].residual = 0u;
    CHECK(bm_gnn_layer_params_check(&bad) == BM_ERR_ARG, "layer chain");
    bad = lp;
    bad.layer[0].f_out = 8u;
    bad.layer[1].f_in = 8u;
    bad.layer[1].residual = 0u;
    CHECK(bm_gnn_layer_params_check(&bad) == BM_ERR_ARG, "layer residual");
    bad = lp;
    bad.layer[2].heads = 3u;
    CHECK(bm_gnn_layer_params_check(&bad) == BM_ERR_RANGE, "layer heads");
    bad = lp;
    bad.layer[2].kind = (bm_gnn_layer_kind)3;
    CHECK(bm_gnn_layer_params_check(&bad) == BM_ERR_ARG, "layer kind");
    bad = lp;
    bad.layer[1].agg = (bm_gnn_agg)7;
    CHECK(bm_gnn_layer_params_check(&bad) == BM_ERR_ARG, "layer agg");
    bad = lp;
    bad.layer[2].neg_slope = INFINITY;
    CHECK(bm_gnn_layer_params_check(&bad) == BM_ERR_NONFINITE, "layer slope");
    bad = lp;
    bad.layer[0].layer_norm = 2u;
    CHECK(bm_gnn_layer_params_check(&bad) == BM_ERR_ARG, "layer ln flag");
    return 0;
}

static int test_graph_create_and_stats(void)
{
    const uint32_t rp[5] = {0u, 2u, 2u, 3u, 5u};
    const uint32_t ci[5] = {0u, 3u, 1u, 2u, 2u};
    bm_gnn_graph *g = NULL;
    char msg[128];
    CHECK(bm_gnn_graph_create(NULL, 4u, 4u, 5u, rp, ci, 0u, NULL, msg,
                              sizeof msg) == BM_ERR_ARG,
          "NULL out");
    CHECK(bm_gnn_graph_create(NULL, 4u, 4u, 5u, rp, ci, 4u, &g, msg,
                              sizeof msg) == BM_ERR_ARG && g == NULL,
          "bad flags");
    CHECK(bm_gnn_graph_create(NULL, 0u, 4u, 5u, rp, ci, 0u, &g, msg,
                              sizeof msg) == BM_ERR_RANGE,
          "n_dst 0");
    CHECK(bm_gnn_graph_create(NULL, BM_GNN_MAX_NODES + 1u, 4u, 5u, rp, ci, 0u,
                              &g, msg, sizeof msg) == BM_ERR_RANGE,
          "n_dst cap");
    CHECK(bm_gnn_graph_create(NULL, 4u, 4u, BM_GNN_MAX_EDGES + 1u, rp, ci, 0u,
                              &g, msg, sizeof msg) == BM_ERR_RANGE,
          "edges cap");
    CHECK(bm_gnn_graph_create(NULL, 4u, 4u, 5u, NULL, ci, 0u, &g, msg,
                              sizeof msg) == BM_ERR_ARG,
          "rp NULL");
    CHECK(bm_gnn_graph_create(NULL, 4u, 4u, 5u, rp, NULL, 0u, &g, msg,
                              sizeof msg) == BM_ERR_ARG,
          "ci NULL with edges");
    const uint32_t rp_bad0[5] = {1u, 2u, 2u, 3u, 5u};
    CHECK(bm_gnn_graph_create(NULL, 4u, 4u, 5u, rp_bad0, ci, 0u, &g, msg,
                              sizeof msg) == BM_ERR_ARG,
          "rp[0] != 0");
    const uint32_t rp_dec[5] = {0u, 3u, 2u, 3u, 5u};
    CHECK(bm_gnn_graph_create(NULL, 4u, 4u, 5u, rp_dec, ci, 0u, &g, msg,
                              sizeof msg) == BM_ERR_ARG,
          "decreasing rp");
    CHECK(bm_gnn_graph_create(NULL, 4u, 4u, 4u, rp, ci, 0u, &g, msg,
                              sizeof msg) == BM_ERR_ARG,
          "rp end != E");
    const uint32_t ci_bad[5] = {0u, 4u, 1u, 2u, 2u};
    CHECK(bm_gnn_graph_create(NULL, 4u, 4u, 5u, rp, ci_bad, 0u, &g, msg,
                              sizeof msg) == BM_ERR_RANGE,
          "col out of range");
    CHECK(msg[0] != '\0', "error message set");
    const uint32_t rp0[3] = {0u, 0u, 0u};
    CHECK(bm_gnn_graph_create(NULL, 2u, 3u, 0u, rp0, NULL, 0u, &g, msg,
                              sizeof msg) == BM_OK && g != NULL,
          "empty graph with NULL col_idx");
    bm_gnn_graph_stats st;
    CHECK(bm_gnn_graph_stats_get(g, &st) == BM_OK, "stats");
    CHECK(st.n_dst == 2u && st.n_src == 3u && st.n_edges == 0u &&
              st.isolated == 2u && st.max_degree == 0u,
          "empty stats");
    bm_gnn_graph_free(g);
    bm_gnn_graph_free(NULL);
    CHECK(bm_gnn_graph_stats_get(NULL, &st) == BM_ERR_ARG, "stats NULL");

    tgraph t;
    zoo_make(Z_HUB, &t, 7u);
    g = tg_build(&t, NULL, BM_GNN_GRAPH_TRANSPOSE);
    CHECK(g != NULL, "hub graph");
    CHECK(bm_gnn_graph_stats_get(g, &st) == BM_OK, "hub stats");
    uint32_t maxd = 0u, iso = 0u, hubs = 0u, segs = 0u;
    for (uint32_t i = 0u; i < t.n_dst; i++) {
        uint32_t d = tg_deg(&t, i);
        if (d > maxd) maxd = d;
        if (d == 0u) iso++;
        if (d > BM_GNN_HUB_DEGREE) {
            hubs++;
            segs += (d + BM_GNN_HUB_DEGREE - 1u) / BM_GNN_HUB_DEGREE;
        }
    }
    CHECK(st.max_degree == maxd && st.isolated == iso && st.hub_rows == hubs &&
              st.hub_segments == segs && st.has_transpose == 1u &&
              st.is_private == 0u && st.n_edges == t.n_edges,
          "hub stats mismatch (max %u/%u iso %u/%u hubs %u/%u segs %u/%u)",
          st.max_degree, maxd, st.isolated, iso, st.hub_rows, hubs,
          st.hub_segments, segs);
    CHECK(hubs == 5u, "zoo hub rows %u", hubs);
    bm_gnn_graph_free(g);
    tg_free(&t);
    return 0;
}

static int test_cpu_guards(void)
{
    tgraph t, tb;
    zoo_make(Z_ER, &t, 3u);
    zoo_make(Z_BIP, &tb, 4u);
    bm_gnn_graph *g = tg_build(&t, NULL, 0u);
    bm_gnn_graph *gb = tg_build(&tb, NULL, BM_GNN_GRAPH_TRANSPOSE);
    CHECK(g != NULL && gb != NULL, "graphs");
    const uint32_t F = 8u, n = t.n_dst;
    float *x = rand_f((size_t)n * F * 4u, 1.0f, 1u);
    float *y = (float *)calloc((size_t)n * F * 2u, sizeof(float));
    bm_gnn_spmm_params sp = {F, BM_GNN_AGG_SUM, 0u, 0u};
    CHECK(bm_cpu_gnn_spmm_f32(NULL, x, NULL, y, &sp) == BM_ERR_ARG, "graph");
    CHECK(bm_cpu_gnn_spmm_f32(g, NULL, NULL, y, &sp) == BM_ERR_ARG, "x NULL");
    CHECK(bm_cpu_gnn_spmm_f32(g, x, NULL, NULL, &sp) == BM_ERR_ARG, "y NULL");
    CHECK(bm_cpu_gnn_spmm_f32(g, x, NULL, x + 5, &sp) == BM_ERR_ARG,
          "y overlaps x");
    CHECK(bm_cpu_gnn_spmm_f32(g, x, y + 3, y, &sp) == BM_ERR_ARG,
          "y overlaps w");
    CHECK(bm_cpu_gnn_spmm_f32(g, x, NULL, y, &sp) == BM_OK, "spmm ok");
    sp.agg = BM_GNN_AGG_GCN_SYM;
    float *xb = rand_f((size_t)tb.n_src * F, 1.0f, 2u);
    CHECK(bm_cpu_gnn_spmm_f32(gb, xb, NULL, y, &sp) == BM_ERR_ARG,
          "GCN_SYM on a rectangular graph");
    sp.agg = BM_GNN_AGG_SUM;
    CHECK(bm_cpu_gnn_spmm_f32(gb, xb, NULL, y, &sp) == BM_OK, "bipartite");

    bm_gnn_scatter_params sc = {F, BM_GNN_REDUCE_SUM, 0u, 0u};
    uint32_t *arg = (uint32_t *)calloc((size_t)n * F, sizeof(uint32_t));
    float *src = rand_f((size_t)t.n_edges * F, 1.0f, 3u);
    CHECK(bm_cpu_gnn_scatter_f32(g, src, y, arg, &sc) == BM_ERR_ARG,
          "arg with SUM");
    sc.reduce = BM_GNN_REDUCE_MAX;
    CHECK(bm_cpu_gnn_scatter_f32(g, src, y, (uint32_t *)(void *)y, &sc) ==
              BM_ERR_ARG,
          "arg aliases out");
    CHECK(bm_cpu_gnn_scatter_f32(g, src, y, arg, &sc) == BM_OK, "scatter");

    bm_gnn_sage_params sg = {F, F, BM_GNN_AGG_SUM, BM_GNN_ACT_NONE, 0u, 0u};
    float *w = rand_f((size_t)F * F * 2u, 0.3f, 4u);
    tgraph tr;
    tg_make(&tr, 50u, 20u, 3u, NULL, 0u, 0u, 0, 5u);
    bm_gnn_graph *gr = tg_build(&tr, NULL, 0u);
    CHECK(bm_cpu_gnn_sage_f32(gr, x, NULL, w, w + F * F, NULL, y, &sg) ==
              BM_ERR_ARG,
          "SAGE with n_dst > n_src");
    CHECK(bm_cpu_gnn_sage_f32(g, x, NULL, w, w + F * F, NULL, w, &sg) ==
              BM_ERR_ARG,
          "SAGE y overlaps weights");
    CHECK(bm_cpu_gnn_sage_f32(g, x, NULL, NULL, w + F * F, NULL, y, &sg) ==
              BM_ERR_ARG,
          "SAGE W_neigh NULL");

    bm_gnn_gat_params gp = {2u, 4u, 0.2f, 0u, 0u};
    float *q = rand_f((size_t)n * 8u, 1.0f, 6u);
    float *kv = rand_f((size_t)n * 16u, 1.0f, 7u);
    float *a = rand_f(8u, 1.0f, 8u);
    float *o = (float *)calloc((size_t)n * 8u * 6u, sizeof(float));
    float *lse = (float *)calloc((size_t)n * 2u, sizeof(float));
    CHECK(bm_cpu_gnn_gatv2_fwd_f32(g, q, kv, kv + n * 8u, a, o, lse, NULL,
                                   &gp) == BM_OK,
          "gat fwd");
    CHECK(bm_cpu_gnn_gatv2_fwd_f32(g, q, kv, kv + n * 8u, a, o, o + 4, NULL,
                                   &gp) == BM_ERR_ARG,
          "gat out overlaps lse");
    CHECK(bm_cpu_gnn_gatv2_fwd_f32(g, q, kv, kv + n * 8u, a, kv + 8, NULL,
                                   NULL, &gp) == BM_ERR_ARG,
          "gat out overlaps k");
    float *dq = o + n * 8u, *dk = o + n * 16u, *dv = o + n * 24u;
    float da[8];
    CHECK(bm_cpu_gnn_gatv2_bwd_f32(g, q, kv, kv + n * 8u, a, o, lse, q, dq, dk,
                                   dv, da, &gp) == BM_ERR_ARG,
          "backward without a transposed graph");
    CHECK(bm_cpu_gnn_gatv2_bwd_f32(gb, q, kv, kv, a, o, lse, q, dq, dk, dv,
                                   NULL, &gp) == BM_ERR_ARG,
          "backward da NULL");

    bm_gnn_softmax_params sm = {2u, 0u, 0u};
    float *lg = rand_f((size_t)t.n_edges * 2u + 8u, 1.0f, 9u);
    CHECK(bm_cpu_gnn_edge_softmax_f32(g, lg, lg, NULL, &sm) == BM_OK,
          "in-place softmax");
    CHECK(bm_cpu_gnn_edge_softmax_f32(g, lg, lg + 1, NULL, &sm) == BM_ERR_ARG,
          "shifted in-place softmax");
    CHECK(bm_cpu_gnn_edge_softmax_f32(g, lg, y, lg + 3, &sm) == BM_ERR_ARG,
          "lse overlaps logits");

    bm_gnn_layer_params lp;
    fill_layer3(&lp, 8u, 2u);
    float *lw = layer_weights(&lp, 10u);
    CHECK(bm_cpu_gnn_layer_f32(gb, xb, lw, y, &lp) == BM_ERR_ARG,
          "layer on a rectangular graph");
    CHECK(bm_cpu_gnn_layer_f32(g, x, lw, lw, &lp) == BM_ERR_ARG,
          "layer y overlaps weights");
    CHECK(bm_cpu_gnn_layer_f32(g, x, lw, y, &lp) == BM_OK, "layer");

    free(lw);
    free(lg);
    free(o);
    free(lse);
    free(a);
    free(kv);
    free(q);
    free(w);
    free(src);
    free(arg);
    free(xb);
    free(x);
    free(y);
    bm_gnn_graph_free(g);
    bm_gnn_graph_free(gb);
    bm_gnn_graph_free(gr);
    tg_free(&t);
    tg_free(&tb);
    tg_free(&tr);
    return 0;
}

static int test_cpu_nonfinite_and_range(void)
{
    tgraph t;
    zoo_make(Z_HUB, &t, 11u);
    bm_gnn_graph *g = tg_build(&t, NULL, BM_GNN_GRAPH_TRANSPOSE);
    CHECK(g != NULL, "graph");
    const uint32_t F = 16u, n = t.n_dst, E = t.n_edges;
    const size_t hot = (size_t)t.ci[t.rp[450]] * F + 3u;
    float *x = rand_f((size_t)n * F, 1.0f, 1u);
    float *w = rand_pos(E, 0.5f, 1.5f, 2u);
    float *y = (float *)calloc((size_t)n * F, sizeof(float));
    bm_gnn_spmm_params sp = {F, BM_GNN_AGG_SUM, 0u, 0u};
    x[hot] = NAN;
    CHECK(bm_cpu_gnn_spmm_f32(g, x, NULL, y, &sp) == BM_ERR_NONFINITE,
          "spmm NaN input");
    x[hot] = 2e15f;
    CHECK(bm_cpu_gnn_spmm_f32(g, x, NULL, y, &sp) == BM_ERR_RANGE,
          "spmm range input");
    sp.agg = BM_GNN_AGG_MAX;
    CHECK(bm_cpu_gnn_spmm_f32(g, x, NULL, y, &sp) == BM_ERR_RANGE,
          "spmm MAX range input");
    x[hot + 1u] = -INFINITY;
    CHECK(bm_cpu_gnn_spmm_f32(g, x, NULL, y, &sp) == BM_ERR_NONFINITE,
          "non-finite outranks range");
    x[hot] = 0.5f;
    x[hot + 1u] = 0.5f;
    w[t.rp[450]] = INFINITY;
    sp.agg = BM_GNN_AGG_MEAN;
    CHECK(bm_cpu_gnn_spmm_f32(g, x, w, y, &sp) == BM_ERR_NONFINITE,
          "spmm inf edge weight");
    w[t.rp[450]] = 1.0f;
    CHECK(bm_cpu_gnn_spmm_f32(g, x, w, y, &sp) == BM_OK, "spmm restored");

    bm_gnn_sage_params sg = {F, F, BM_GNN_AGG_SUM, BM_GNN_ACT_RELU, 0u, 0u};
    float *wn = rand_f((size_t)F * F, 0.2f, 3u), *ws = rand_f(F * F, 0.2f, 4u);
    float *b = rand_f(F, 0.1f, 5u);
    b[2] = 2e15f;
    CHECK(bm_cpu_gnn_sage_f32(g, x, NULL, wn, ws, b, y, &sg) == BM_ERR_RANGE,
          "sage range bias");
    b[2] = 0.0f;
    ws[7] = NAN;
    CHECK(bm_cpu_gnn_sage_f32(g, x, NULL, wn, ws, b, y, &sg) ==
              BM_ERR_NONFINITE,
          "sage NaN weight");
    ws[7] = 0.0f;
    float *big = (float *)malloc((size_t)n * F * sizeof(float));
    float *bw = (float *)malloc((size_t)E * sizeof(float));
    float *bwn = (float *)malloc((size_t)F * F * sizeof(float));
    for (size_t i = 0u; i < (size_t)n * F; i++) big[i] = 1e15f;
    for (size_t i = 0u; i < E; i++) bw[i] = 1e15f;
    for (size_t i = 0u; i < (size_t)F * F; i++) bwn[i] = 1e15f;
    CHECK(bm_cpu_gnn_sage_f32(g, big, bw, bwn, ws, b, y, &sg) ==
              BM_ERR_NONFINITE,
          "sage overflow to inf");
    for (size_t i = 0u; i < E; i++) bw[i] = 1e10f;
    for (size_t i = 0u; i < (size_t)F * F; i++) bwn[i] = -1e15f;
    memset(ws, 0, (size_t)F * F * sizeof(float));
    CHECK(bm_cpu_gnn_sage_f32(g, big, bw, bwn, ws, b, y, &sg) ==
              BM_ERR_NONFINITE,
          "sage negative overflow into RELU");

    bm_gnn_sddmm_params sd = {2u, 8u, 1e15f, 0u, 0u};
    float *o = (float *)calloc((size_t)E * 2u, sizeof(float));
    CHECK(bm_cpu_gnn_sddmm_f32(g, big, big, o, &sd) == BM_ERR_NONFINITE,
          "sddmm overflow");
    sd.scale = 0.5f;
    CHECK(bm_cpu_gnn_sddmm_f32(g, x, x, o, &sd) == BM_OK, "sddmm ok");
    x[hot] = NAN;
    CHECK(bm_cpu_gnn_sddmm_f32(g, x, x, o, &sd) == BM_ERR_NONFINITE,
          "sddmm NaN");
    x[hot] = 0.5f;

    bm_gnn_softmax_params sm = {2u, 0u, 0u};
    float *lg = rand_f((size_t)E * 2u, 3.0f, 6u);
    lg[t.rp[450] * 2u + 1u] = 3e15f;
    CHECK(bm_cpu_gnn_edge_softmax_f32(g, lg, o, NULL, &sm) == BM_ERR_RANGE,
          "softmax range logit");
    lg[t.rp[450] * 2u + 1u] = NAN;
    CHECK(bm_cpu_gnn_edge_softmax_f32(g, lg, o, NULL, &sm) ==
              BM_ERR_NONFINITE,
          "softmax NaN logit");

    bm_gnn_scatter_params sc = {2u, BM_GNN_REDUCE_MIN, 0u, 0u};
    CHECK(bm_cpu_gnn_scatter_f32(g, lg, y, NULL, &sc) == BM_ERR_NONFINITE,
          "scatter NaN");

    bm_gnn_gat_params gp = {2u, 8u, 0.2f, 0u, 0u};
    float *gq = rand_f((size_t)n * 16u, 1.0f, 7u);
    float *gk = rand_f((size_t)n * 16u, 1.0f, 8u);
    float *ga = rand_f(16u, 1.0f, 9u);
    float *go = (float *)calloc((size_t)n * 16u, sizeof(float));
    gk[hot] = 2e15f;
    CHECK(bm_cpu_gnn_gatv2_fwd_f32(g, gq, gk, gk, ga, go, NULL, NULL, &gp) ==
              BM_ERR_RANGE,
          "gat range key");
    gk[hot] = 0.0f;
    ga[3] = NAN;
    CHECK(bm_cpu_gnn_gatv2_fwd_f32(g, gq, gk, gk, ga, go, NULL, NULL, &gp) ==
              BM_ERR_NONFINITE,
          "gat NaN attention vector");

    // GATv2 backward validation parity: q range, odd-tail (HD=15) k/v range,
    // and isolated-source k range must all return BM_ERR_RANGE.
    {
        uint32_t rp_iso[5] = {0u, 2u, 3u, 3u, 3u};
        uint32_t ci_iso[3] = {0u, 1u, 0u};
        bm_gnn_graph *gi = NULL;
        CHECK(bm_gnn_graph_create(NULL, 4u, 4u, 3u, rp_iso, ci_iso,
                                  BM_GNN_GRAPH_TRANSPOSE, &gi, NULL, 0u) ==
                  BM_OK,
              "iso graph");
        bm_gnn_gat_params gpb = {3u, 5u, 0.2f, 0u, 0u};
        const size_t hd = 15u, nn = 4u * hd;
        float *bq = rand_f(nn, 0.5f, 41u), *bk = rand_f(nn, 0.5f, 42u);
        float *bv = rand_f(nn, 0.5f, 43u), *ba = rand_f(hd, 0.5f, 44u);
        float *bo = (float *)calloc(nn, 4u), *bl = (float *)calloc(12u, 4u);
        float *bd = rand_f(nn, 0.5f, 45u);
        float *dq = (float *)calloc(nn, 4u), *dk = (float *)calloc(nn, 4u);
        float *dv = (float *)calloc(nn, 4u), *da = (float *)calloc(hd, 4u);
        CHECK(bm_cpu_gnn_gatv2_fwd_f32(gi, bq, bk, bv, ba, bo, bl, NULL,
                                       &gpb) == BM_OK,
              "gat odd fwd");
        CHECK(bm_cpu_gnn_gatv2_bwd_f32(gi, bq, bk, bv, ba, bo, bl, bd, dq, dk,
                                       dv, da, &gpb) == BM_OK,
              "gat odd bwd ok");
        bq[2u * hd + 14u] = 2e15f; // isolated dst row q tail
        CHECK(bm_cpu_gnn_gatv2_bwd_f32(gi, bq, bk, bv, ba, bo, bl, bd, dq, dk,
                                       dv, da, &gpb) == BM_ERR_RANGE,
              "gat bwd q range");
        bq[2u * hd + 14u] = 0.25f;
        bk[0u * hd + 14u] = 2e15f; // odd tail index 14 (HD % 4 != 0)
        CHECK(bm_cpu_gnn_gatv2_bwd_f32(gi, bq, bk, bv, ba, bo, bl, bd, dq, dk,
                                       dv, da, &gpb) == BM_ERR_RANGE,
              "gat bwd k odd tail range");
        bk[0u * hd + 14u] = 0.25f;
        bv[1u * hd + 14u] = 2e15f; // odd tail index 14
        CHECK(bm_cpu_gnn_gatv2_bwd_f32(gi, bq, bk, bv, ba, bo, bl, bd, dq, dk,
                                       dv, da, &gpb) == BM_ERR_RANGE,
              "gat bwd v odd tail range");
        bv[1u * hd + 14u] = 0.25f;
        bk[3u * hd + 14u] = 2e15f; // isolated source node 3
        CHECK(bm_cpu_gnn_gatv2_bwd_f32(gi, bq, bk, bv, ba, bo, bl, bd, dq, dk,
                                       dv, da, &gpb) == BM_ERR_RANGE,
              "gat bwd isolated src k range");
        free(bq);
        free(bk);
        free(bv);
        free(ba);
        free(bo);
        free(bl);
        free(bd);
        free(dq);
        free(dk);
        free(dv);
        free(da);
        bm_gnn_graph_free(gi);
    }

    free(gq);
    free(gk);
    free(ga);
    free(go);
    free(lg);
    free(o);
    free(big);
    free(bw);
    free(bwn);
    free(wn);
    free(ws);
    free(b);
    free(x);
    free(w);
    free(y);
    bm_gnn_graph_free(g);
    tg_free(&t);
    return 0;
}

// ---------------------------------------------------------------------------
// CPU parity against the pure-double references
// ---------------------------------------------------------------------------

static int check_zero_rows(const tgraph *t, const float *y, uint32_t F,
                           const char *what)
{
    for (uint32_t i = 0u; i < t->n_dst; i++) {
        if (tg_deg(t, i) != 0u) continue;
        for (uint32_t f = 0u; f < F; f++) {
            CHECK(y[(size_t)i * F + f] == 0.0f, "%s: empty row %u not zero",
                  what, i);
        }
    }
    return 0;
}

static int test_cpu_spmm_scatter_parity(void)
{
    static const uint32_t feats[5] = {1u, 3u, 4u, 33u, 128u};
    for (int z = 0; z < Z_COUNT; z++) {
        tgraph t;
        zoo_make(z, &t, 100u + (uint64_t)z);
        bm_gnn_graph *g = tg_build(&t, NULL, 0u);
        CHECK(g != NULL, "graph %s", zoo_name[z]);
        for (int fi = 0; fi < 5; fi++) {
            const uint32_t F = feats[fi];
            const size_t ny = (size_t)t.n_dst * F, ne = (size_t)t.n_edges * F;
            float *x = rand_f((size_t)t.n_src * F, 1.0f, 7u * F + (uint64_t)z);
            float *w = rand_pos(t.n_edges, 0.25f, 2.0f, 3u + F);
            float *y = (float *)malloc((ny + 1u) * sizeof(float));
            double *r = (double *)malloc((ny + 1u) * sizeof(double));
            for (int agg = 0; agg < 4; agg++) {
                if (agg == BM_GNN_AGG_GCN_SYM && !square(&t)) continue;
                for (int wt = 0; wt < 2; wt++) {
                    bm_gnn_spmm_params sp = {F, (bm_gnn_agg)agg, 0u, 0u};
                    const float *wp = wt ? w : NULL;
                    bm_status st = bm_cpu_gnn_spmm_f32(g, x, wp, y, &sp);
                    CHECK(st == BM_OK, "spmm %s F=%u agg=%d st=%d",
                          zoo_name[z], F, agg, (int)st);
                    ref_spmm(&t, x, wp, F, (bm_gnn_agg)agg, r);
                    double e = rel_l2_f32_f64(y, r, ny);
                    CHECK(e < PARITY, "spmm %s F=%u agg=%d w=%d rel %.3e",
                          zoo_name[z], F, agg, wt, e);
                    if (check_zero_rows(&t, y, F, "spmm")) return 1;
                }
            }
            float *src = rand_f(ne, 2.0f, 11u * F + (uint64_t)z);
            uint32_t *arg = (uint32_t *)malloc((ny + 1u) * sizeof(uint32_t));
            uint32_t *rarg = (uint32_t *)malloc((ny + 1u) * sizeof(uint32_t));
            for (int red = 0; red < 4; red++) {
                const int ext = red >= BM_GNN_REDUCE_MAX;
                bm_gnn_scatter_params sc = {F, (bm_gnn_reduce)red, 0u, 0u};
                bm_status st = bm_cpu_gnn_scatter_f32(g, src, y,
                                                      ext ? arg : NULL, &sc);
                CHECK(st == BM_OK, "scatter %s F=%u red=%d st=%d",
                      zoo_name[z], F, red, (int)st);
                ref_scatter(&t, src, F, (bm_gnn_reduce)red, r, rarg);
                double e = rel_l2_f32_f64(y, r, ny);
                CHECK(e < PARITY, "scatter %s F=%u red=%d rel %.3e",
                      zoo_name[z], F, red, e);
                if (check_zero_rows(&t, y, F, "scatter")) return 1;
                if (ext) {
                    for (size_t i = 0u; i < ny; i++) {
                        CHECK(arg[i] == rarg[i] && y[i] == (float)r[i],
                              "scatter %s red=%d arg/value at %zu: %u/%u",
                              zoo_name[z], red, i, arg[i], rarg[i]);
                    }
                }
            }
            free(arg);
            free(rarg);
            free(src);
            free(x);
            free(w);
            free(y);
            free(r);
        }
        bm_gnn_graph_free(g);
        tg_free(&t);
    }
    return 0;
}

static int test_cpu_sage_parity(void)
{
    static const uint32_t dims[5][2] = {
        {1u, 1u}, {5u, 3u}, {32u, 32u}, {64u, 48u}, {100u, 130u}};
    static const int zs[4] = {Z_ER, Z_HUB, Z_BIP, Z_LOOP1};
    for (int zi = 0; zi < 4; zi++) {
        tgraph t;
        if (zs[zi] == Z_BIP) {
            tg_make(&t, 300u, 1100u, 9u, NULL, 0u, 17u, 0, 5u);
        } else {
            zoo_make(zs[zi], &t, 200u + (uint64_t)zi);
        }
        bm_gnn_graph *g = tg_build(&t, NULL, 0u);
        CHECK(g != NULL, "graph");
        for (int di = 0; di < 5; di++) {
            const uint32_t fi = dims[di][0], fo = dims[di][1];
            const size_t ny = (size_t)t.n_dst * fo;
            float *x = rand_f((size_t)t.n_src * fi, 1.0f, 31u + fi);
            float *w = rand_pos(t.n_edges, 0.5f, 1.5f, 37u);
            float *wn = rand_f((size_t)fo * fi, 1.0f / sqrtf((float)fi), 41u);
            float *ws = rand_f((size_t)fo * fi, 1.0f / sqrtf((float)fi), 43u);
            float *b = rand_f(fo, 0.2f, 47u);
            float *y = (float *)malloc((ny + 1u) * sizeof(float));
            double *r = (double *)malloc((ny + 1u) * sizeof(double));
            for (int agg = 0; agg < 4; agg++) {
                if (agg == BM_GNN_AGG_GCN_SYM && !square(&t)) continue;
                bm_gnn_act act = (bm_gnn_act)((agg + di) % 4);
                const float *wp = (agg + di) % 2 ? w : NULL;
                const float *bp = (agg + di) % 3 ? b : NULL;
                bm_gnn_sage_params sg = {fi, fo, (bm_gnn_agg)agg, act, 0u, 0u};
                bm_status st =
                    bm_cpu_gnn_sage_f32(g, x, wp, wn, ws, bp, y, &sg);
                CHECK(st == BM_OK, "sage st=%d", (int)st);
                ref_sage(&t, x, wp, wn, ws, bp, fi, fo, (bm_gnn_agg)agg, act,
                         r);
                double e = rel_l2_f32_f64(y, r, ny);
                CHECK(e < PARITY, "sage z=%d %ux%u agg=%d act=%d rel %.3e",
                      zs[zi], fi, fo, agg, (int)act, e);
            }
            free(x);
            free(w);
            free(wn);
            free(ws);
            free(b);
            free(y);
            free(r);
        }
        bm_gnn_graph_free(g);
        tg_free(&t);
    }
    return 0;
}

typedef struct gat_case {
    uint32_t H, D;
    float slope;
} gat_case;

static int gat_fwd_check(const tgraph *t, const float *out, const float *lse,
                         const float *alpha, uint32_t H, uint32_t D,
                         const double *ro, const double *rl, const double *ra,
                         const char *what)
{
    const size_t nq = (size_t)t->n_dst * H * D, ne = (size_t)t->n_edges * H;
    double e = rel_l2_f32_f64(out, ro, nq);
    CHECK(e < PARITY, "%s H=%u D=%u out rel %.3e", what, H, D, e);
    if (alpha != NULL) {
        e = rel_l2_f32_f64(alpha, ra, ne);
        CHECK(e < PARITY, "%s H=%u D=%u alpha rel %.3e", what, H, D, e);
    }
    for (uint32_t i = 0u; i < t->n_dst; i++) {
        for (uint32_t h = 0u; h < H; h++) {
            const size_t li = (size_t)i * H + h;
            if (tg_deg(t, i) == 0u) {
                if (lse != NULL) {
                    CHECK(isinf(lse[li]) && lse[li] < 0.0f,
                          "%s empty row lse %g", what, (double)lse[li]);
                }
                for (uint32_t d = 0u; d < D; d++) {
                    CHECK(out[li * D + d] == 0.0f, "%s empty row out", what);
                }
                continue;
            }
            if (lse != NULL) {
                CHECK(fabs((double)lse[li] - rl[li]) <=
                          PARITY * (1.0 + fabs(rl[li])),
                      "%s lse %u/%u %g vs %g", what, i, h, (double)lse[li],
                      rl[li]);
            }
            if (alpha != NULL) {
                double s = 0.0;
                for (uint32_t e2 = t->rp[i]; e2 < t->rp[i + 1u]; e2++) {
                    s += alpha[(size_t)e2 * H + h];
                }
                CHECK(fabs(s - 1.0) < 1e-5, "%s attention sum %u/%u = %.9f",
                      what, i, h, s);
            }
        }
    }
    return 0;
}

static int test_cpu_gat_fwd_bwd_parity(void)
{
    static const gat_case cs[8] = {{1u, 1u, 0.2f},  {2u, 8u, 0.0f},
                                   {4u, 32u, 0.2f}, {8u, 32u, 1.0f},
                                   {3u, 5u, 0.2f},  {16u, 8u, 0.1f},
                                   {1u, 128u, 0.2f}, {2u, 48u, 0.3f}};
    static const int zs[4] = {Z_ER, Z_HUB, Z_BIP, Z_LOOP1};
    for (int zi = 0; zi < 4; zi++) {
        tgraph t;
        zoo_make(zs[zi], &t, 300u + (uint64_t)zi);
        bm_gnn_graph *g = tg_build(&t, NULL, BM_GNN_GRAPH_TRANSPOSE);
        CHECK(g != NULL, "graph");
        for (int c = 0; c < 8; c++) {
            const uint32_t H = cs[c].H, D = cs[c].D, HD = H * D;
            const size_t nq = (size_t)t.n_dst * HD, nk = (size_t)t.n_src * HD;
            const size_t ne = (size_t)t.n_edges * H, nl = (size_t)t.n_dst * H;
            float *q = rand_f(nq, 1.0f, 51u + (uint64_t)c);
            float *k = rand_f(nk, 1.0f, 53u + (uint64_t)c);
            float *v = rand_f(nk, 1.0f, 57u + (uint64_t)c);
            float *a = rand_f(HD, 1.5f / sqrtf((float)D), 59u + (uint64_t)c);
            float *dout = rand_f(nq, 1.0f, 61u + (uint64_t)c);
            float *out = (float *)malloc((nq + 1u) * 4u);
            float *lse = (float *)malloc((nl + 1u) * 4u);
            float *alpha = (float *)malloc((ne + 1u) * 4u);
            float *dq = (float *)malloc((nq + 1u) * 4u);
            float *dk = (float *)malloc((nk + 1u) * 4u);
            float *dv = (float *)malloc((nk + 1u) * 4u);
            float *da = (float *)malloc(HD * 4u);
            double *qd = to_d(q, nq), *kd = to_d(k, nk), *vd = to_d(v, nk);
            double *ad = to_d(a, HD), *dd = to_d(dout, nq);
            double *ro = (double *)malloc((nq + 1u) * 8u);
            double *rl = (double *)malloc((nl + 1u) * 8u);
            double *ra = (double *)malloc((ne + 1u) * 8u);
            double *rq = (double *)malloc((nq + 1u) * 8u);
            double *rk = (double *)malloc((nk + 1u) * 8u);
            double *rv = (double *)malloc((nk + 1u) * 8u);
            double *rda = (double *)malloc(HD * 8u);
            bm_gnn_gat_params gp = {H, D, cs[c].slope, 0u, 0u};
            bm_status st = bm_cpu_gnn_gatv2_fwd_f32(g, q, k, v, a, out, lse,
                                                    alpha, &gp);
            CHECK(st == BM_OK, "gat fwd st=%d", (int)st);
            ref_gat_fwd(&t, H, D, cs[c].slope, qd, kd, vd, ad, ro, rl, ra);
            if (gat_fwd_check(&t, out, lse, alpha, H, D, ro, rl, ra,
                              "cpu gat fwd")) {
                return 1;
            }
            st = bm_cpu_gnn_gatv2_bwd_f32(g, q, k, v, a, out, lse, dout, dq,
                                          dk, dv, da, &gp);
            CHECK(st == BM_OK, "gat bwd st=%d", (int)st);
            ref_gat_bwd(&t, H, D, cs[c].slope, qd, kd, vd, ad, dd, rq, rk, rv,
                        rda);
            // With neg_slope == 1 the per-row <a, q> term cancels in the
            // softmax, so dq is exactly zero and only an absolute bound
            // applies.
            double e1 = cs[c].slope == 1.0f ? rms_f32(dq, nq)
                                            : rel_l2_f32_f64(dq, rq, nq);
            double e2 = rel_l2_f32_f64(dk, rk, nk);
            double e3 = rel_l2_f32_f64(dv, rv, nk);
            double e4 = rel_l2_f32_f64(da, rda, HD);
            CHECK(e1 < PARITY && e2 < PARITY && e3 < PARITY && e4 < PARITY,
                  "gat bwd z=%d H=%u D=%u rel dq %.2e dk %.2e dv %.2e da %.2e",
                  zs[zi], H, D, e1, e2, e3, e4);
            free(q);
            free(k);
            free(v);
            free(a);
            free(dout);
            free(out);
            free(lse);
            free(alpha);
            free(dq);
            free(dk);
            free(dv);
            free(da);
            free(qd);
            free(kd);
            free(vd);
            free(ad);
            free(dd);
            free(ro);
            free(rl);
            free(ra);
            free(rq);
            free(rk);
            free(rv);
            free(rda);
        }
        bm_gnn_graph_free(g);
        tg_free(&t);
    }
    return 0;
}

// Analytical backward against central finite differences of the double
// forward over every element of q, k, v, and a.
typedef bm_status (*gat_bwd_runner)(void *env, const tgraph *t,
                                    bm_gnn_graph *g, const float *q,
                                    const float *k, const float *v,
                                    const float *a, const float *dout,
                                    float *dq, float *dk, float *dv, float *da,
                                    const bm_gnn_gat_params *gp);

static bm_status cpu_bwd_runner(void *env, const tgraph *t, bm_gnn_graph *g,
                                const float *q, const float *k, const float *v,
                                const float *a, const float *dout, float *dq,
                                float *dk, float *dv, float *da,
                                const bm_gnn_gat_params *gp)
{
    (void)env;
    const size_t nq = (size_t)t->n_dst * gp->heads * gp->head_dim;
    float *out = (float *)malloc((nq + 1u) * 4u);
    float *lse = (float *)malloc(((size_t)t->n_dst * gp->heads + 1u) * 4u);
    bm_status st =
        bm_cpu_gnn_gatv2_fwd_f32(g, q, k, v, a, out, lse, NULL, gp);
    if (st == BM_OK) {
        st = bm_cpu_gnn_gatv2_bwd_f32(g, q, k, v, a, out, lse, dout, dq, dk,
                                      dv, da, gp);
    }
    free(out);
    free(lse);
    return st;
}

static int gat_fd_suite(gat_bwd_runner run, void *env, void *dev,
                        const char *what)
{
    static const gat_case cs[3] = {
        {2u, 8u, 0.2f}, {4u, 32u, 0.2f}, {3u, 5u, 0.5f}};
    static const uint32_t hub[1] = {300u};
    for (int c = 0; c < 3; c++) {
        tgraph t;
        if (c == 0) {
            tg_make(&t, 24u, 30u, 4u, hub, 1u, 7u, 0, 900u);
        } else {
            tg_make(&t, 12u, 12u, 2u, NULL, 0u, 5u, 1, 901u + (uint64_t)c);
        }
        bm_gnn_graph *g = tg_build(&t, dev, BM_GNN_GRAPH_TRANSPOSE);
        CHECK(g != NULL, "fd graph");
        const uint32_t H = cs[c].H, D = cs[c].D, HD = H * D;
        const size_t nq = (size_t)t.n_dst * HD, nk = (size_t)t.n_src * HD;
        float *q = rand_f(nq, 1.0f, 71u), *k = rand_f(nk, 1.0f, 73u);
        float *v = rand_f(nk, 1.0f, 79u), *a = rand_f(HD, 1.0f, 83u);
        float *dout = rand_f(nq, 1.0f, 89u);
        float *dq = (float *)malloc(nq * 4u), *dk = (float *)malloc(nk * 4u);
        float *dv = (float *)malloc(nk * 4u), *da = (float *)malloc(HD * 4u);
        bm_gnn_gat_params gp = {H, D, cs[c].slope, 0u, 0u};
        bm_status st = run(env, &t, g, q, k, v, a, dout, dq, dk, dv, da, &gp);
        CHECK(st == BM_OK, "%s bwd st=%d", what, (int)st);
        double *qd = to_d(q, nq), *kd = to_d(k, nk), *vd = to_d(v, nk);
        double *ad = to_d(a, HD), *dd = to_d(dout, nq);
        double *fq = (double *)malloc(nq * 8u), *fk = (double *)malloc(nk * 8u);
        double *fv = (double *)malloc(nk * 8u), *fa = (double *)malloc(HD * 8u);
        double *aq = (double *)malloc(nq * 8u), *ak = (double *)malloc(nk * 8u);
        double *av = (double *)malloc(nk * 8u), *aa = (double *)malloc(HD * 8u);
        gat_fd(&t, H, D, cs[c].slope, qd, kd, vd, ad, dd, fq, fk, fv, fa);
        ref_gat_bwd(&t, H, D, cs[c].slope, qd, kd, vd, ad, dd, aq, ak, av, aa);
        double r1 = rel_l2_f64(aq, fq, nq), r2 = rel_l2_f64(ak, fk, nk);
        double r3 = rel_l2_f64(av, fv, nk), r4 = rel_l2_f64(aa, fa, HD);
        CHECK(r1 < 1e-6 && r2 < 1e-6 && r3 < 1e-6 && r4 < 1e-6,
              "double reference vs FD %.2e %.2e %.2e %.2e", r1, r2, r3, r4);
        double e1 = rel_l2_f32_f64(dq, fq, nq), e2 = rel_l2_f32_f64(dk, fk, nk);
        double e3 = rel_l2_f32_f64(dv, fv, nk), e4 = rel_l2_f32_f64(da, fa, HD);
        printf("  %s FD H=%u D=%u: dq %.2e dk %.2e dv %.2e da %.2e\n", what, H,
               D, e1, e2, e3, e4);
        CHECK(e1 < 5e-4 && e2 < 5e-4 && e3 < 5e-4 && e4 < 5e-4,
              "%s FD H=%u D=%u: dq %.2e dk %.2e dv %.2e da %.2e", what, H, D,
              e1, e2, e3, e4);
        free(q);
        free(k);
        free(v);
        free(a);
        free(dout);
        free(dq);
        free(dk);
        free(dv);
        free(da);
        free(qd);
        free(kd);
        free(vd);
        free(ad);
        free(dd);
        free(fq);
        free(fk);
        free(fv);
        free(fa);
        free(aq);
        free(ak);
        free(av);
        free(aa);
        bm_gnn_graph_free(g);
        tg_free(&t);
    }
    return 0;
}

static int test_cpu_gat_finite_diff(void)
{
    return gat_fd_suite(cpu_bwd_runner, NULL, NULL, "cpu");
}

static int test_cpu_softmax_sddmm_parity(void)
{
    static const uint32_t heads[7] = {1u, 2u, 3u, 4u, 5u, 8u, 16u};
    static const uint32_t sdd[7][2] = {{1u, 1u},  {2u, 7u},   {8u, 32u},
                                       {8u, 64u}, {4u, 256u}, {16u, 16u},
                                       {3u, 100u}};
    static const int zs[5] = {Z_ER, Z_HUB, Z_BIP, Z_LOOP1, Z_EMPTY};
    for (int zi = 0; zi < 5; zi++) {
        tgraph t;
        zoo_make(zs[zi], &t, 400u + (uint64_t)zi);
        bm_gnn_graph *g = tg_build(&t, NULL, 0u);
        CHECK(g != NULL, "graph");
        for (int hi = 0; hi < 7; hi++) {
            const uint32_t H = heads[hi];
            const size_t ne = (size_t)t.n_edges * H, nl = (size_t)t.n_dst * H;
            float *lg = rand_f(ne, 6.0f, 91u + H);
            float *al = (float *)malloc((ne + 1u) * 4u);
            float *lse = (float *)malloc((nl + 1u) * 4u);
            double *ra = (double *)malloc((ne + 1u) * 8u);
            double *rl = (double *)malloc((nl + 1u) * 8u);
            bm_gnn_softmax_params sm = {H, 0u, 0u};
            CHECK(bm_cpu_gnn_edge_softmax_f32(g, lg, al, lse, &sm) == BM_OK,
                  "softmax");
            ref_softmax(&t, lg, H, ra, rl);
            double e = rel_l2_f32_f64(al, ra, ne);
            CHECK(e < PARITY, "softmax z=%d H=%u rel %.3e", zs[zi], H, e);
            for (uint32_t i = 0u; i < t.n_dst; i++) {
                for (uint32_t h = 0u; h < H; h++) {
                    const size_t li = (size_t)i * H + h;
                    if (tg_deg(&t, i) == 0u) {
                        CHECK(isinf(lse[li]) && lse[li] < 0.0f, "empty lse");
                        continue;
                    }
                    double s = 0.0;
                    for (uint32_t e2 = t.rp[i]; e2 < t.rp[i + 1u]; e2++) {
                        s += al[(size_t)e2 * H + h];
                    }
                    CHECK(fabs(s - 1.0) < 1e-5, "softmax sum %.9f", s);
                    CHECK(fabs(lse[li] - rl[li]) <= PARITY * (1.0 + fabs(rl[li])),
                          "softmax lse");
                }
            }
            memcpy(al, lg, ne * 4u);
            CHECK(bm_cpu_gnn_edge_softmax_f32(g, al, al, NULL, &sm) == BM_OK,
                  "in-place softmax");
            e = rel_l2_f32_f64(al, ra, ne);
            CHECK(e < PARITY, "in-place softmax rel %.3e", e);
            free(lg);
            free(al);
            free(lse);
            free(ra);
            free(rl);
        }
        for (int si = 0; si < 7; si++) {
            const uint32_t H = sdd[si][0], D = sdd[si][1];
            const size_t ne = (size_t)t.n_edges * H;
            float *q = rand_f((size_t)t.n_dst * H * D, 1.0f, 97u + D);
            float *k = rand_f((size_t)t.n_src * H * D, 1.0f, 101u + D);
            float *o = (float *)malloc((ne + 1u) * 4u);
            double *r = (double *)malloc((ne + 1u) * 8u);
            const float scale = 1.0f / sqrtf((float)D);
            bm_gnn_sddmm_params sd = {H, D, scale, 0u, 0u};
            CHECK(bm_cpu_gnn_sddmm_f32(g, q, k, o, &sd) == BM_OK, "sddmm");
            ref_sddmm(&t, q, k, H, D, scale, r);
            double e = rel_l2_f32_f64(o, r, ne);
            CHECK(e < PARITY, "sddmm z=%d H=%u D=%u rel %.3e", zs[zi], H, D, e);
            free(q);
            free(k);
            free(o);
            free(r);
        }
        bm_gnn_graph_free(g);
        tg_free(&t);
    }
    return 0;
}

static int test_cpu_layer_parity(void)
{
    static const int zs[3] = {Z_ER, Z_HUB, Z_MOL};
    for (int zi = 0; zi < 3; zi++) {
        tgraph t;
        zoo_make(zs[zi], &t, 500u + (uint64_t)zi);
        bm_gnn_graph *g = tg_build(&t, NULL, 0u);
        CHECK(g != NULL, "graph");
        for (int v = 0; v < 4; v++) {
            bm_gnn_layer_params lp;
            uint32_t f = v == 1 ? 64u : 16u;
            fill_layer3(&lp, f, v == 1 ? 2u : 4u);
            if (v == 2) {
                lp.n_layers = 1u;
                lp.layer[0] = (bm_gnn_layer_desc){BM_GNN_LAYER_GATV2, 16u, 24u,
                                                  3u, BM_GNN_AGG_SUM,
                                                  BM_GNN_ACT_NONE, 0u, 0u,
                                                  0.2f};
            } else if (v == 3) {
                lp.n_layers = 2u;
                lp.layer[0] = (bm_gnn_layer_desc){BM_GNN_LAYER_SAGE, 16u, 40u,
                                                  0u, BM_GNN_AGG_MAX,
                                                  BM_GNN_ACT_RELU, 0u, 1u,
                                                  0.0f};
                lp.layer[1] = (bm_gnn_layer_desc){BM_GNN_LAYER_GCN, 40u, 8u,
                                                  0u, BM_GNN_AGG_SUM,
                                                  BM_GNN_ACT_NONE, 0u, 0u,
                                                  0.0f};
            }
            const uint32_t fl = lp.layer[lp.n_layers - 1u].f_out;
            const size_t ny = (size_t)t.n_dst * fl;
            float *x = rand_f((size_t)t.n_dst * lp.layer[0].f_in, 1.0f,
                              601u + (uint64_t)v);
            float *w = layer_weights(&lp, 607u + (uint64_t)v);
            float *y = (float *)malloc(ny * 4u);
            double *r = (double *)malloc(ny * 8u);
            bm_status st = bm_cpu_gnn_layer_f32(g, x, w, y, &lp);
            CHECK(st == BM_OK, "layer st=%d", (int)st);
            ref_layer(&t, x, w, &lp, r);
            double e = rel_l2_f32_f64(y, r, ny);
            CHECK(e < PARITY, "layer z=%d v=%d rel %.3e", zs[zi], v, e);
            free(x);
            free(w);
            free(y);
            free(r);
        }
        bm_gnn_graph_free(g);
        tg_free(&t);
    }
    return 0;
}

// Rows of tens of thousands of edges stay float-accurate: sums, softmax
// denominators, and attention sums.
static int test_cpu_giant_hub_rows(void)
{
    static const uint32_t hubs[2] = {70000u, 30000u};
    tgraph t;
    tg_make(&t, 2000u, 2000u, 4u, hubs, 2u, 0u, 1, 1600u);
    bm_gnn_graph *g = tg_build(&t, NULL, BM_GNN_GRAPH_TRANSPOSE);
    CHECK(g != NULL, "graph");
    const uint32_t n = t.n_dst, E = t.n_edges, F = 6u;
    float *x = rand_pos((size_t)n * F, 0.1f, 1.0f, 1u);
    float *w = rand_pos(E, 0.5f, 1.5f, 2u);
    float *y = malloc((size_t)n * 64u * 4u);
    double *r = malloc((size_t)(E > n ? E : n) * 16u * 8u);
    for (int agg = 0; agg < 3; agg++) {
        bm_gnn_spmm_params sp = {F, (bm_gnn_agg)agg, 0u, 0u};
        CHECK(bm_cpu_gnn_spmm_f32(g, x, w, y, &sp) == BM_OK, "spmm");
        ref_spmm(&t, x, w, F, (bm_gnn_agg)agg, r);
        for (uint32_t i = 0u; i < n; i++) {
            if (tg_deg(&t, i) < 10000u) continue;
            double e = rel_l2_f32_f64(y + (size_t)i * F, r + (size_t)i * F, F);
            CHECK(e < 1e-6, "hub row %u agg=%d rel %.3e", i, agg, e);
        }
    }
    for (uint32_t H = 1u; H <= 8u; H *= 8u) {
        float *lg = rand_f((size_t)E * H, 3.0f, 3u + H);
        float *al = malloc((size_t)E * H * 4u);
        double *rl = malloc((size_t)n * H * 8u);
        bm_gnn_softmax_params sm = {H, 0u, 0u};
        CHECK(bm_cpu_gnn_edge_softmax_f32(g, lg, al, NULL, &sm) == BM_OK,
              "softmax");
        ref_softmax(&t, lg, H, r, rl);
        CHECK(rel_l2_f32_f64(al, r, (size_t)E * H) < PARITY, "softmax rel");
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t h = 0u; h < H; h++) {
                double s = 0.0;
                for (uint32_t e = t.rp[i]; e < t.rp[i + 1u]; e++) {
                    s += al[(size_t)e * H + h];
                }
                CHECK(tg_deg(&t, i) == 0u || fabs(s - 1.0) < 2e-6,
                      "softmax H=%u row %u (deg %u) sum %.9f", H, i,
                      tg_deg(&t, i), s);
            }
        }
        free(lg);
        free(al);
        free(rl);
    }
    {
        const uint32_t H = 2u, D = 3u;
        float *q = rand_f((size_t)n * H * D, 1.0f, 5u);
        float *k = rand_f((size_t)n * H * D, 1.0f, 6u);
        float *a = rand_f(H * D, 1.0f, 7u);
        float *al = malloc((size_t)E * H * 4u);
        float *lse = malloc((size_t)n * H * 4u);
        double *qd = to_d(q, (size_t)n * H * D), *kd = to_d(k, (size_t)n * H * D);
        double *ad = to_d(a, H * D);
        double *ro = malloc((size_t)n * H * D * 8u), *rl = malloc(n * H * 8u);
        bm_gnn_gat_params gp = {H, D, 0.2f, 0u, 0u};
        CHECK(bm_cpu_gnn_gatv2_fwd_f32(g, q, k, k, a, y, lse, al, &gp) == BM_OK,
              "gat");
        ref_gat_fwd(&t, H, D, 0.2, qd, kd, kd, ad, ro, rl, r);
        if (gat_fwd_check(&t, y, lse, al, H, D, ro, rl, r, "giant gat")) {
            return 1;
        }
        for (uint32_t i = 0u; i < n; i++) {
            if (tg_deg(&t, i) < 10000u) continue;
            double e = rel_l2_f32_f64(y + (size_t)i * H * D,
                                      ro + (size_t)i * H * D, H * D);
            CHECK(e < 1e-6, "giant gat row %u rel %.3e", i, e);
        }
        free(q);
        free(k);
        free(a);
        free(al);
        free(lse);
        free(qd);
        free(kd);
        free(ad);
        free(ro);
        free(rl);
    }
    free(x);
    free(w);
    free(y);
    free(r);
    bm_gnn_graph_free(g);
    tg_free(&t);
    return 0;
}

// ---------------------------------------------------------------------------
// Exact permutation equivariance: relabelling nodes (and moving edges with
// their rows) permutes every forward output bit for bit.
// ---------------------------------------------------------------------------

static void perm_rows(const float *x, const uint32_t *p, uint32_t n, size_t F,
                      float *o)
{
    for (uint32_t i = 0u; i < n; i++) {
        memcpy(o + (size_t)p[i] * F, x + (size_t)i * F, F * sizeof(float));
    }
}

static int same_rows(const float *y, const float *yp, const uint32_t *p,
                     uint32_t n, size_t F, const char *what)
{
    for (uint32_t i = 0u; i < n; i++) {
        CHECK(memcmp(y + (size_t)i * F, yp + (size_t)p[i] * F,
                     F * sizeof(float)) == 0,
              "%s: row %u not permuted exactly", what, i);
    }
    return 0;
}

typedef struct perm_env {
    tgraph t, tp;
    uint32_t *p, *emap;
    bm_gnn_graph *g, *gp;
} perm_env;

static int perm_setup(perm_env *pe, int z, uint64_t seed, void *dev,
                      uint32_t flags)
{
    memset(pe, 0, sizeof *pe);
    zoo_make(z, &pe->t, seed);
    pe->p = (uint32_t *)malloc(pe->t.n_dst * sizeof(uint32_t));
    pe->emap = (uint32_t *)malloc(((size_t)pe->t.n_edges + 1u) * 4u);
    rand_perm(pe->p, pe->t.n_dst, seed + 1u);
    tg_permute(&pe->t, pe->p, pe->p, &pe->tp, pe->emap);
    pe->g = tg_build(&pe->t, dev, flags);
    pe->gp = tg_build(&pe->tp, dev, flags);
    return pe->g != NULL && pe->gp != NULL ? 0 : 1;
}

static void perm_free(perm_env *pe)
{
    bm_gnn_graph_free(pe->g);
    bm_gnn_graph_free(pe->gp);
    tg_free(&pe->t);
    tg_free(&pe->tp);
    free(pe->p);
    free(pe->emap);
}

static void perm_edges(const perm_env *pe, const float *x, size_t F, float *o)
{
    for (uint32_t e = 0u; e < pe->t.n_edges; e++) {
        memcpy(o + (size_t)pe->emap[e] * F, x + (size_t)e * F,
               F * sizeof(float));
    }
}

static int test_cpu_permutation_equivariance(void)
{
    perm_env pe;
    CHECK(perm_setup(&pe, Z_HUB, 700u, NULL, BM_GNN_GRAPH_TRANSPOSE) == 0,
          "perm graphs");
    const uint32_t n = pe.t.n_dst, E = pe.t.n_edges, F = 24u;
    float *x = rand_f((size_t)n * F, 1.0f, 1u), *xp = malloc((size_t)n * F * 4u);
    float *w = rand_pos(E, 0.5f, 1.5f, 2u), *wp = malloc((size_t)E * 4u);
    perm_rows(x, pe.p, n, F, xp);
    perm_edges(&pe, w, 1u, wp);
    const size_t big = (size_t)(E > n ? E : n) * 64u;
    float *y = malloc(big * 4u), *yp = malloc(big * 4u);
    for (int agg = 0; agg < 4; agg++) {
        bm_gnn_spmm_params sp = {F, (bm_gnn_agg)agg, 0u, 0u};
        CHECK(bm_cpu_gnn_spmm_f32(pe.g, x, w, y, &sp) == BM_OK, "spmm");
        CHECK(bm_cpu_gnn_spmm_f32(pe.gp, xp, wp, yp, &sp) == BM_OK, "spmm p");
        if (same_rows(y, yp, pe.p, n, F, "spmm")) return 1;
        bm_gnn_sage_params sg = {F, 20u, (bm_gnn_agg)agg, BM_GNN_ACT_GELU, 0u,
                                 0u};
        float *wn = rand_f(20u * F, 0.2f, 3u), *ws = rand_f(20u * F, 0.2f, 4u);
        float *b = rand_f(20u, 0.1f, 5u);
        CHECK(bm_cpu_gnn_sage_f32(pe.g, x, w, wn, ws, b, y, &sg) == BM_OK,
              "sage");
        CHECK(bm_cpu_gnn_sage_f32(pe.gp, xp, wp, wn, ws, b, yp, &sg) == BM_OK,
              "sage p");
        if (same_rows(y, yp, pe.p, n, 20u, "sage")) return 1;
        free(wn);
        free(ws);
        free(b);
    }
    for (int red = 0; red < 4; red++) {
        float *src = rand_f((size_t)E * 5u, 1.0f, 9u), *srcp = malloc(E * 20u);
        perm_edges(&pe, src, 5u, srcp);
        uint32_t *arg = malloc((size_t)n * 5u * 4u),
                 *argp = malloc((size_t)n * 5u * 4u);
        const int ext = red >= BM_GNN_REDUCE_MAX;
        bm_gnn_scatter_params sc = {5u, (bm_gnn_reduce)red, 0u, 0u};
        CHECK(bm_cpu_gnn_scatter_f32(pe.g, src, y, ext ? arg : NULL, &sc) ==
                  BM_OK,
              "scatter");
        CHECK(bm_cpu_gnn_scatter_f32(pe.gp, srcp, yp, ext ? argp : NULL,
                                     &sc) == BM_OK,
              "scatter p");
        if (same_rows(y, yp, pe.p, n, 5u, "scatter")) return 1;
        if (ext) {
            for (uint32_t i = 0u; i < n; i++) {
                for (uint32_t f = 0u; f < 5u; f++) {
                    uint32_t a0 = arg[(size_t)i * 5u + f];
                    uint32_t a1 = argp[(size_t)pe.p[i] * 5u + f];
                    CHECK(a0 == BM_GNN_ARG_NONE ? a1 == BM_GNN_ARG_NONE
                                                : a1 == pe.emap[a0],
                          "scatter arg not permuted");
                }
            }
        }
        free(src);
        free(srcp);
        free(arg);
        free(argp);
    }
    {
        const uint32_t H = 4u, D = 6u, HD = H * D;
        float *q = rand_f((size_t)n * HD, 1.0f, 11u), *qp = malloc(n * HD * 4u);
        float *k = rand_f((size_t)n * HD, 1.0f, 12u), *kp = malloc(n * HD * 4u);
        float *v = rand_f((size_t)n * HD, 1.0f, 13u), *vp = malloc(n * HD * 4u);
        float *a = rand_f(HD, 1.0f, 14u);
        perm_rows(q, pe.p, n, HD, qp);
        perm_rows(k, pe.p, n, HD, kp);
        perm_rows(v, pe.p, n, HD, vp);
        float *lse = malloc((size_t)n * H * 4u), *lsep = malloc(n * H * 4u);
        float *al = malloc((size_t)E * H * 4u), *alp = malloc(E * H * 4u);
        float *alm = malloc((size_t)E * H * 4u);
        bm_gnn_gat_params gp = {H, D, 0.2f, 0u, 0u};
        CHECK(bm_cpu_gnn_gatv2_fwd_f32(pe.g, q, k, v, a, y, lse, al, &gp) ==
                  BM_OK,
              "gat");
        CHECK(bm_cpu_gnn_gatv2_fwd_f32(pe.gp, qp, kp, vp, a, yp, lsep, alp,
                                       &gp) == BM_OK,
              "gat p");
        if (same_rows(y, yp, pe.p, n, HD, "gat out")) return 1;
        if (same_rows(lse, lsep, pe.p, n, H, "gat lse")) return 1;
        perm_edges(&pe, al, H, alm);
        CHECK(memcmp(alm, alp, (size_t)E * H * 4u) == 0, "gat alpha");

        float *dout = rand_f((size_t)n * HD, 1.0f, 15u);
        float *doutp = malloc((size_t)n * HD * 4u);
        perm_rows(dout, pe.p, n, HD, doutp);
        float *g4 = malloc((size_t)n * HD * 12u), *g4p = malloc(n * HD * 12u);
        float da[24], dap[24];
        const size_t s = (size_t)n * HD;
        CHECK(bm_cpu_gnn_gatv2_bwd_f32(pe.g, q, k, v, a, y, lse, dout, g4,
                                       g4 + s, g4 + 2u * s, da, &gp) == BM_OK,
              "gat bwd");
        CHECK(bm_cpu_gnn_gatv2_bwd_f32(pe.gp, qp, kp, vp, a, yp, lsep, doutp,
                                       g4p, g4p + s, g4p + 2u * s, dap,
                                       &gp) == BM_OK,
              "gat bwd p");
        if (same_rows(g4, g4p, pe.p, n, HD, "gat dq")) return 1;
        float *tmp = malloc(s * 4u);
        for (int part = 1; part < 3; part++) {
            perm_rows(g4 + (size_t)part * s, pe.p, n, HD, tmp);
            double e = rel_l2_f32(g4p + (size_t)part * s, tmp, s);
            CHECK(e < 1e-6, "gat bwd part %d equivariance rel %.3e", part, e);
        }
        CHECK(rel_l2_f32(dap, da, HD) < 1e-6, "da invariant");
        free(tmp);
        free(g4);
        free(g4p);
        free(dout);
        free(doutp);

        perm_edges(&pe, al, H, alm);
        bm_gnn_softmax_params sm = {H, 0u, 0u};
        float *lg = rand_f((size_t)E * H, 5.0f, 16u), *lgp = malloc(E * H * 4u);
        perm_edges(&pe, lg, H, lgp);
        CHECK(bm_cpu_gnn_edge_softmax_f32(pe.g, lg, al, lse, &sm) == BM_OK,
              "softmax");
        CHECK(bm_cpu_gnn_edge_softmax_f32(pe.gp, lgp, alp, lsep, &sm) == BM_OK,
              "softmax p");
        perm_edges(&pe, al, H, alm);
        CHECK(memcmp(alm, alp, (size_t)E * H * 4u) == 0, "softmax alpha");
        if (same_rows(lse, lsep, pe.p, n, H, "softmax lse")) return 1;
        bm_gnn_sddmm_params sd = {H, D, 0.4f, 0u, 0u};
        CHECK(bm_cpu_gnn_sddmm_f32(pe.g, q, k, al, &sd) == BM_OK, "sddmm");
        CHECK(bm_cpu_gnn_sddmm_f32(pe.gp, qp, kp, alp, &sd) == BM_OK,
              "sddmm p");
        perm_edges(&pe, al, H, alm);
        CHECK(memcmp(alm, alp, (size_t)E * H * 4u) == 0, "sddmm");
        free(lg);
        free(lgp);
        free(q);
        free(qp);
        free(k);
        free(kp);
        free(v);
        free(vp);
        free(a);
        free(lse);
        free(lsep);
        free(al);
        free(alp);
        free(alm);
    }
    {
        bm_gnn_layer_params lp;
        fill_layer3(&lp, F, 4u);
        float *lw = layer_weights(&lp, 17u);
        CHECK(bm_cpu_gnn_layer_f32(pe.g, x, lw, y, &lp) == BM_OK, "layer");
        CHECK(bm_cpu_gnn_layer_f32(pe.gp, xp, lw, yp, &lp) == BM_OK,
              "layer p");
        if (same_rows(y, yp, pe.p, n, F, "layer")) return 1;
        free(lw);
    }
    free(x);
    free(xp);
    free(w);
    free(wp);
    free(y);
    free(yp);
    perm_free(&pe);
    return 0;
}

// Row outputs do not depend on the thread count; repeated calls are
// bit-identical.
static int test_cpu_determinism(void)
{
    tgraph t;
    zoo_make(Z_HUB, &t, 800u);
    bm_gnn_graph *g = tg_build(&t, NULL, BM_GNN_GRAPH_TRANSPOSE);
    CHECK(g != NULL, "graph");
    const uint32_t n = t.n_dst, F = 40u;
    float *x = rand_f((size_t)n * F, 1.0f, 1u);
    float *y0 = malloc((size_t)n * F * 4u), *y1 = malloc((size_t)n * F * 4u);
    static const uint32_t thr[4] = {1u, 3u, 0u, 16u};
    for (int agg = 0; agg < 4; agg++) {
        for (int ti = 0; ti < 4; ti++) {
            bm_gnn_spmm_params sp = {F, (bm_gnn_agg)agg, thr[ti], 0u};
            CHECK(bm_cpu_gnn_spmm_f32(g, x, NULL, ti == 0 ? y0 : y1, &sp) ==
                      BM_OK,
                  "spmm");
            if (ti > 0) {
                CHECK(memcmp(y0, y1, (size_t)n * F * 4u) == 0,
                      "spmm agg=%d threads=%u differs", agg, thr[ti]);
            }
        }
    }
    const uint32_t H = 8u, D = 5u;
    float *q = rand_f((size_t)n * H * D, 1.0f, 2u);
    float *a = rand_f(H * D, 1.0f, 3u);
    for (int ti = 0; ti < 4; ti++) {
        bm_gnn_gat_params gp = {H, D, 0.2f, thr[ti], 0u};
        CHECK(bm_cpu_gnn_gatv2_fwd_f32(g, q, x, x, a, ti == 0 ? y0 : y1, NULL,
                                       NULL, &gp) == BM_OK,
              "gat");
        if (ti > 0) {
            CHECK(memcmp(y0, y1, (size_t)n * H * D * 4u) == 0,
                  "gat threads=%u differs", thr[ti]);
        }
    }
    float *g1 = malloc((size_t)n * H * D * 12u + 160u);
    float *g2 = malloc((size_t)n * H * D * 12u + 160u);
    float *lse = malloc((size_t)n * H * 4u);
    bm_gnn_gat_params gp = {H, D, 0.2f, 0u, 0u};
    CHECK(bm_cpu_gnn_gatv2_fwd_f32(g, q, x, x, a, y0, lse, NULL, &gp) == BM_OK,
          "gat fwd");
    const size_t s = (size_t)n * H * D;
    for (int rep = 0; rep < 2; rep++) {
        float *o = rep == 0 ? g1 : g2;
        CHECK(bm_cpu_gnn_gatv2_bwd_f32(g, q, x, x, a, y0, lse, q, o, o + s,
                                       o + 2u * s, o + 3u * s, &gp) == BM_OK,
              "gat bwd");
    }
    CHECK(memcmp(g1, g2, (s * 3u + H * D) * 4u) == 0, "gat bwd repeat");
    free(g1);
    free(g2);
    free(lse);
    free(q);
    free(a);
    free(x);
    free(y0);
    free(y1);
    bm_gnn_graph_free(g);
    tg_free(&t);
    return 0;
}

// Four threads share one immutable graph and run every CPU op with distinct
// outputs; each result must match the single-caller result bit for bit.
typedef struct cpu_tsan_ctx {
    const bm_gnn_graph *g;
    const tgraph *t;
    const float *x, *w, *wn, *ws, *q, *a, *lg;
    const float *ref_spmm, *ref_sage, *ref_gat, *ref_sm, *ref_sd;
    int fails;
    int id;
} cpu_tsan_ctx;

static void *cpu_tsan_worker(void *arg)
{
    cpu_tsan_ctx *c = (cpu_tsan_ctx *)arg;
    const uint32_t n = c->t->n_dst, E = c->t->n_edges, F = 32u;
    float *y = malloc((size_t)(E > n ? E : n) * F * 4u);
    for (int it = 0; it < 3; it++) {
        bm_gnn_spmm_params sp = {F, BM_GNN_AGG_GCN_SYM, 2u, 0u};
        if (bm_cpu_gnn_spmm_f32(c->g, c->x, c->w, y, &sp) != BM_OK ||
            memcmp(y, c->ref_spmm, (size_t)n * F * 4u) != 0) {
            c->fails++;
        }
        bm_gnn_sage_params sg = {F, F, BM_GNN_AGG_MEAN, BM_GNN_ACT_RELU, 2u,
                                 0u};
        if (bm_cpu_gnn_sage_f32(c->g, c->x, NULL, c->wn, c->ws, NULL, y,
                                &sg) != BM_OK ||
            memcmp(y, c->ref_sage, (size_t)n * F * 4u) != 0) {
            c->fails++;
        }
        bm_gnn_gat_params gp = {4u, 8u, 0.2f, 2u, 0u};
        if (bm_cpu_gnn_gatv2_fwd_f32(c->g, c->q, c->x, c->x, c->a, y, NULL,
                                     NULL, &gp) != BM_OK ||
            memcmp(y, c->ref_gat, (size_t)n * F * 4u) != 0) {
            c->fails++;
        }
        bm_gnn_softmax_params sm = {4u, 2u, 0u};
        if (bm_cpu_gnn_edge_softmax_f32(c->g, c->lg, y, NULL, &sm) != BM_OK ||
            memcmp(y, c->ref_sm, (size_t)E * 4u * 4u) != 0) {
            c->fails++;
        }
        bm_gnn_sddmm_params sd = {4u, 8u, 0.25f, 2u, 0u};
        if (bm_cpu_gnn_sddmm_f32(c->g, c->q, c->x, y, &sd) != BM_OK ||
            memcmp(y, c->ref_sd, (size_t)E * 4u * 4u) != 0) {
            c->fails++;
        }
    }
    free(y);
    return NULL;
}

static int test_cpu_4thread_tsan(void)
{
    tgraph t;
    zoo_make(Z_HUB, &t, 900u);
    bm_gnn_graph *g = tg_build(&t, NULL, 0u);
    CHECK(g != NULL, "graph");
    const uint32_t n = t.n_dst, E = t.n_edges, F = 32u;
    float *x = rand_f((size_t)n * F, 1.0f, 1u);
    float *w = rand_pos(E, 0.5f, 1.5f, 2u);
    float *wn = rand_f(F * F, 0.2f, 3u), *ws = rand_f(F * F, 0.2f, 4u);
    float *q = rand_f((size_t)n * F, 1.0f, 5u), *a = rand_f(F, 1.0f, 6u);
    float *lg = rand_f((size_t)E * 4u, 4.0f, 7u);
    float *r1 = malloc((size_t)n * F * 4u), *r2 = malloc((size_t)n * F * 4u);
    float *r3 = malloc((size_t)n * F * 4u), *r4 = malloc((size_t)E * 16u);
    float *r5 = malloc((size_t)E * 16u);
    bm_gnn_spmm_params sp = {F, BM_GNN_AGG_GCN_SYM, 1u, 0u};
    bm_gnn_sage_params sg = {F, F, BM_GNN_AGG_MEAN, BM_GNN_ACT_RELU, 1u, 0u};
    bm_gnn_gat_params gp = {4u, 8u, 0.2f, 1u, 0u};
    bm_gnn_softmax_params sm = {4u, 1u, 0u};
    bm_gnn_sddmm_params sd = {4u, 8u, 0.25f, 1u, 0u};
    CHECK(bm_cpu_gnn_spmm_f32(g, x, w, r1, &sp) == BM_OK &&
              bm_cpu_gnn_sage_f32(g, x, NULL, wn, ws, NULL, r2, &sg) == BM_OK &&
              bm_cpu_gnn_gatv2_fwd_f32(g, q, x, x, a, r3, NULL, NULL, &gp) ==
                  BM_OK &&
              bm_cpu_gnn_edge_softmax_f32(g, lg, r4, NULL, &sm) == BM_OK &&
              bm_cpu_gnn_sddmm_f32(g, q, x, r5, &sd) == BM_OK,
          "reference runs");
    pthread_t th[4];
    cpu_tsan_ctx cs[4];
    for (int i = 0; i < 4; i++) {
        cs[i] = (cpu_tsan_ctx){g,  &t, x,  w,  wn, ws, q, a, lg,
                               r1, r2, r3, r4, r5, 0,  i};
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &cs[i]) == 0,
              "pthread_create");
    }
    int fails = 0;
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        fails += cs[i].fails;
    }
    CHECK(fails == 0, "%d concurrent CPU results differ", fails);
    free(x);
    free(w);
    free(wn);
    free(ws);
    free(q);
    free(a);
    free(lg);
    free(r1);
    free(r2);
    free(r3);
    free(r4);
    free(r5);
    bm_gnn_graph_free(g);
    tg_free(&t);
    return 0;
}

// ---------------------------------------------------------------------------
// Metal hardware suite
// ---------------------------------------------------------------------------

#define BR(x) ((__bridge void *)(x))

static id<MTLBuffer> make_shared(id<MTLDevice> dev, size_t bytes,
                                 const void *src)
{
    id<MTLBuffer> b =
        [dev newBufferWithLength:(bytes > 0u ? bytes : 16u)
                         options:MTLResourceStorageModeShared];
    if (b != nil && src != NULL && bytes > 0u) memcpy(b.contents, src, bytes);
    return b;
}

static id<MTLBuffer> make_private_copy(id<MTLDevice> dev,
                                       id<MTLCommandQueue> q, size_t bytes,
                                       const void *src)
{
    size_t len = bytes > 0u ? bytes : 16u;
    id<MTLBuffer> prv =
        [dev newBufferWithLength:len options:MTLResourceStorageModePrivate];
    if (prv == nil) return nil;
    if (src != NULL && bytes > 0u) {
        id<MTLBuffer> stg = make_shared(dev, len, src);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:stg
                 sourceOffset:0u
                     toBuffer:prv
            destinationOffset:0u
                         size:bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return prv;
}

static void read_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                         id<MTLBuffer> prv, size_t bytes, void *dst)
{
    if (bytes == 0u) return;
    id<MTLBuffer> stg =
        [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:prv
             sourceOffset:0u
                 toBuffer:stg
        destinationOffset:0u
                     size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, stg.contents, bytes);
}

static id<MTLBuffer> hbuf(id<MTLDevice> dev, id<MTLCommandQueue> q, int priv,
                          size_t bytes, const void *src)
{
    return priv ? make_private_copy(dev, q, bytes, src)
                : make_shared(dev, bytes, src);
}

static void hread(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLBuffer> b,
                  size_t bytes, void *dst)
{
    if (bytes == 0u) return;
    if (b.storageMode == MTLStorageModePrivate) {
        read_private(dev, q, b, bytes, dst);
    } else {
        memcpy(dst, b.contents, bytes);
    }
}

static id<MTLBuffer> make_canary_buf(id<MTLDevice> dev, size_t off,
                                     size_t payload_bytes, size_t tail_bytes,
                                     const void *src)
{
    size_t tot = off + payload_bytes + tail_bytes;
    id<MTLBuffer> b =
        [dev newBufferWithLength:tot options:MTLResourceStorageModeShared];
    memset(b.contents, 0xA5, tot);
    if (src != NULL && payload_bytes > 0u) {
        memcpy((uint8_t *)b.contents + off, src, payload_bytes);
    }
    return b;
}

static int check_canaries(id<MTLBuffer> b, size_t off, size_t payload_bytes,
                          size_t tail_bytes, const char *label)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) {
        CHECK(p[i] == 0xA5u, "%s leading canary corrupt at %zu (0x%02x)", label,
              i, p[i]);
    }
    for (size_t i = 0u; i < tail_bytes; i++) {
        CHECK(p[off + payload_bytes + i] == 0xA5u,
              "%s trailing canary corrupt at +%zu (0x%02x)", label, i,
              p[off + payload_bytes + i]);
    }
    return 0;
}

static bm_gpu_gnn *mk_ctx(id<MTLDevice> dev, id<MTLCommandQueue> q,
                          bm_gnn_mode mode)
{
    bm_gpu_gnn *ctx = NULL;
    char msg[256];
    bm_status st = bm_gpu_gnn_create(BR(dev), BR(q), mode, &ctx, msg,
                                     sizeof msg);
    if (st != BM_OK) {
        fprintf(stderr, "bm_gpu_gnn_create(%d) failed %d: %s\n", (int)mode,
                (int)st, msg);
        return NULL;
    }
    return ctx;
}

// Steps of 128-byte output lines per row.
static uint32_t line_rows(size_t row_bytes)
{
    uint32_t s = 1u;
    while ((s * row_bytes) % 128u != 0u) s++;
    return s;
}

static int check_split(const bm_gnn_info *in, const tgraph *t,
                       size_t row_bytes, int hetero, const char *what)
{
    CHECK(in->gpu_rows + in->cpu_rows == t->n_dst, "%s info rows %u+%u != %u",
          what, in->gpu_rows, in->cpu_rows, t->n_dst);
    CHECK(in->gpu_edges + in->cpu_edges == t->n_edges, "%s info edges", what);
    if (hetero && in->gpu_rows > 0u && in->gpu_rows < t->n_dst) {
        CHECK(in->gpu_rows % line_rows(row_bytes) == 0u,
              "%s split row %u shares a 128-byte line (row bytes %zu)", what,
              in->gpu_rows, row_bytes);
        CHECK(in->gpu_edges == t->rp[in->gpu_rows], "%s split edges", what);
    }
    return 0;
}

typedef struct hw_shapes {
    uint32_t F;      // SpMM and scatter features
    uint32_t fi, fo; // SAGE
    uint32_t gh, gd; // GATv2 heads, head_dim
    float slope;
    uint32_t sh;     // softmax heads
    uint32_t dh, dd; // SDDMM heads, head_dim
    uint32_t lf, lh; // layer width and GATv2 heads; lf == 0 skips the layer
} hw_shapes;

// Runs every synchronous op on ctx and checks all outputs against the
// pure-double references; priv puts every input and output in private
// buffers.
static int hw_all_ops(bm_gpu_gnn *ctx, id<MTLDevice> dev,
                      id<MTLCommandQueue> q, const tgraph *t,
                      const bm_gnn_graph *g, int priv, const hw_shapes *s,
                      uint64_t seed, int hetero, const char *what)
{
    const uint32_t n = t->n_dst, ns = t->n_src, E = t->n_edges;
    bm_gnn_info info;
    char lbl[160];
    {
        const uint32_t F = s->F;
        const size_t ny = (size_t)n * F, nx = (size_t)ns * F;
        float *x = rand_f(nx, 1.0f, seed + 1u);
        float *w = rand_pos(E, 0.25f, 2.0f, seed + 2u);
        float *y = malloc((ny + 1u) * 4u);
        double *r = malloc((ny + 1u) * 8u);
        id<MTLBuffer> xb = hbuf(dev, q, priv, nx * 4u, x);
        id<MTLBuffer> wb = hbuf(dev, q, priv, (size_t)E * 4u, w);
        id<MTLBuffer> yb = hbuf(dev, q, priv, ny * 4u, NULL);
        for (int agg = 0; agg < 4; agg++) {
            if (agg == BM_GNN_AGG_GCN_SYM && !square(t)) continue;
            for (int wt = 0; wt < 2; wt++) {
                bm_gnn_spmm_params sp = {F, (bm_gnn_agg)agg, 0u, 0u};
                bm_status st = bm_gpu_gnn_spmm_f32(ctx, g, BR(xb),
                                                   wt ? BR(wb) : NULL, BR(yb),
                                                   &sp, &info);
                CHECK(st == BM_OK, "%s spmm agg=%d st=%d", what, agg, (int)st);
                hread(dev, q, yb, ny * 4u, y);
                ref_spmm(t, x, wt ? w : NULL, F, (bm_gnn_agg)agg, r);
                double e = rel_l2_f32_f64(y, r, ny);
                CHECK(e < PARITY, "%s spmm F=%u agg=%d w=%d rel %.3e", what, F,
                      agg, wt, e);
                if (check_zero_rows(t, y, F, what)) return 1;
                snprintf(lbl, sizeof lbl, "%s spmm", what);
                if (check_split(&info, t, F * 4u, hetero, lbl)) return 1;
            }
        }
        float *src = rand_f((size_t)E * F, 2.0f, seed + 3u);
        uint32_t *arg = malloc((ny + 1u) * 4u), *rarg = malloc((ny + 1u) * 4u);
        id<MTLBuffer> sb = hbuf(dev, q, priv, (size_t)E * F * 4u, src);
        id<MTLBuffer> ab = hbuf(dev, q, priv, ny * 4u, NULL);
        for (int red = 0; red < 4; red++) {
            const int ext = red >= BM_GNN_REDUCE_MAX;
            bm_gnn_scatter_params sc = {F, (bm_gnn_reduce)red, 0u, 0u};
            bm_status st = bm_gpu_gnn_scatter_f32(
                ctx, g, BR(sb), BR(yb), ext ? BR(ab) : NULL, &sc, &info);
            CHECK(st == BM_OK, "%s scatter red=%d st=%d", what, red, (int)st);
            hread(dev, q, yb, ny * 4u, y);
            ref_scatter(t, src, F, (bm_gnn_reduce)red, r, rarg);
            double e = rel_l2_f32_f64(y, r, ny);
            CHECK(e < PARITY, "%s scatter F=%u red=%d rel %.3e", what, F, red,
                  e);
            if (ext) {
                hread(dev, q, ab, ny * 4u, arg);
                for (size_t i = 0u; i < ny; i++) {
                    CHECK(arg[i] == rarg[i] && y[i] == (float)r[i],
                          "%s scatter red=%d arg at %zu: %u vs %u", what, red,
                          i, arg[i], rarg[i]);
                }
            }
            snprintf(lbl, sizeof lbl, "%s scatter", what);
            if (check_split(&info, t, F * 4u, hetero, lbl)) return 1;
        }
        free(src);
        free(arg);
        free(rarg);
        free(x);
        free(w);
        free(y);
        free(r);
    }
    if (s->fi > 0u && n <= ns) {
        const uint32_t fi = s->fi, fo = s->fo;
        const size_t ny = (size_t)n * fo;
        const bm_gnn_agg agg =
            square(t) ? (bm_gnn_agg)(seed % 4u) : (bm_gnn_agg)(seed % 2u);
        const bm_gnn_act act = (bm_gnn_act)((seed / 4u) % 4u);
        float *x = rand_f((size_t)ns * fi, 1.0f, seed + 4u);
        float *w = rand_pos(E, 0.5f, 1.5f, seed + 5u);
        float *wn = rand_f((size_t)fo * fi, 1.0f / sqrtf((float)fi), seed + 6u);
        float *ws = rand_f((size_t)fo * fi, 1.0f / sqrtf((float)fi), seed + 7u);
        float *b = rand_f(fo, 0.2f, seed + 8u);
        float *y = malloc((ny + 1u) * 4u);
        double *r = malloc((ny + 1u) * 8u);
        id<MTLBuffer> xb = hbuf(dev, q, priv, (size_t)ns * fi * 4u, x);
        id<MTLBuffer> wb = hbuf(dev, q, priv, (size_t)E * 4u, w);
        id<MTLBuffer> wnb = hbuf(dev, q, priv, (size_t)fo * fi * 4u, wn);
        id<MTLBuffer> wsb = hbuf(dev, q, priv, (size_t)fo * fi * 4u, ws);
        id<MTLBuffer> bb = hbuf(dev, q, priv, fo * 4u, b);
        id<MTLBuffer> yb = hbuf(dev, q, priv, ny * 4u, NULL);
        for (int var = 0; var < 2; var++) {
            bm_gnn_sage_params sg = {fi, fo, agg, act, 0u, 0u};
            bm_status st = bm_gpu_gnn_sage_f32(
                ctx, g, BR(xb), var ? BR(wb) : NULL, BR(wnb), BR(wsb),
                var ? NULL : BR(bb), BR(yb), &sg, &info);
            CHECK(st == BM_OK, "%s sage st=%d", what, (int)st);
            hread(dev, q, yb, ny * 4u, y);
            ref_sage(t, x, var ? w : NULL, wn, ws, var ? NULL : b, fi, fo, agg,
                     act, r);
            double e = rel_l2_f32_f64(y, r, ny);
            CHECK(e < PARITY, "%s sage %ux%u agg=%d act=%d rel %.3e", what, fi,
                  fo, (int)agg, (int)act, e);
            snprintf(lbl, sizeof lbl, "%s sage", what);
            if (check_split(&info, t, fo * 4u, hetero, lbl)) return 1;
        }
        free(x);
        free(w);
        free(wn);
        free(ws);
        free(b);
        free(y);
        free(r);
    }
    if (s->gh > 0u) {
        const uint32_t H = s->gh, D = s->gd, HD = H * D;
        const size_t nq = (size_t)n * HD, nk = (size_t)ns * HD;
        const size_t ne = (size_t)E * H, nl = (size_t)n * H;
        float *qh = rand_f(nq, 1.0f, seed + 9u), *k = rand_f(nk, 1.0f, seed + 10u);
        float *v = rand_f(nk, 1.0f, seed + 11u);
        float *a = rand_f(HD, 1.5f / sqrtf((float)D), seed + 12u);
        float *dout = rand_f(nq, 1.0f, seed + 13u);
        float *out = malloc((nq + 1u) * 4u), *lse = malloc((nl + 1u) * 4u);
        float *al = malloc((ne + 1u) * 4u), *dq = malloc((nq + 1u) * 4u);
        float *dk = malloc((nk + 1u) * 4u), *dv = malloc((nk + 1u) * 4u);
        float *da = malloc(HD * 4u);
        double *qd = to_d(qh, nq), *kd = to_d(k, nk), *vd = to_d(v, nk);
        double *ad = to_d(a, HD), *dd = to_d(dout, nq);
        double *ro = malloc((nq + 1u) * 8u), *rl = malloc((nl + 1u) * 8u);
        double *ra = malloc((ne + 1u) * 8u), *rq = malloc((nq + 1u) * 8u);
        double *rk = malloc((nk + 1u) * 8u), *rv = malloc((nk + 1u) * 8u);
        double *rda = malloc(HD * 8u);
        id<MTLBuffer> qb = hbuf(dev, q, priv, nq * 4u, qh);
        id<MTLBuffer> kb = hbuf(dev, q, priv, nk * 4u, k);
        id<MTLBuffer> vb = hbuf(dev, q, priv, nk * 4u, v);
        id<MTLBuffer> abf = hbuf(dev, q, priv, HD * 4u, a);
        id<MTLBuffer> db = hbuf(dev, q, priv, nq * 4u, dout);
        id<MTLBuffer> ob = hbuf(dev, q, priv, nq * 4u, NULL);
        id<MTLBuffer> lb = hbuf(dev, q, priv, nl * 4u, NULL);
        id<MTLBuffer> alb = hbuf(dev, q, priv, ne * 4u, NULL);
        id<MTLBuffer> dqb = hbuf(dev, q, priv, nq * 4u, NULL);
        id<MTLBuffer> dkb = hbuf(dev, q, priv, nk * 4u, NULL);
        id<MTLBuffer> dvb = hbuf(dev, q, priv, nk * 4u, NULL);
        id<MTLBuffer> dab = hbuf(dev, q, priv, HD * 4u, NULL);
        bm_gnn_gat_params gp = {H, D, s->slope, 0u, 0u};
        bm_status st =
            bm_gpu_gnn_gatv2_fwd_f32(ctx, g, BR(qb), BR(kb), BR(vb), BR(abf),
                                     BR(ob), BR(lb), BR(alb), &gp, &info);
        CHECK(st == BM_OK, "%s gat fwd H=%u D=%u st=%d", what, H, D, (int)st);
        hread(dev, q, ob, nq * 4u, out);
        hread(dev, q, lb, nl * 4u, lse);
        hread(dev, q, alb, ne * 4u, al);
        ref_gat_fwd(t, H, D, s->slope, qd, kd, vd, ad, ro, rl, ra);
        snprintf(lbl, sizeof lbl, "%s gat fwd", what);
        if (gat_fwd_check(t, out, lse, al, H, D, ro, rl, ra, lbl)) return 1;
        if (check_split(&info, t, HD * 4u, hetero, lbl)) return 1;
        st = bm_gpu_gnn_gatv2_fwd_f32(ctx, g, BR(qb), BR(kb), BR(vb), BR(abf),
                                      BR(ob), NULL, NULL, &gp, NULL);
        CHECK(st == BM_OK, "%s gat fwd without lse/alpha", what);
        float *out2 = malloc((nq + 1u) * 4u);
        hread(dev, q, ob, nq * 4u, out2);
        CHECK(rel_l2_f32_f64(out2, ro, nq) < PARITY, "%s gat fwd out only",
              what);
        free(out2);
        st = bm_gpu_gnn_gatv2_bwd_f32(ctx, g, BR(qb), BR(kb), BR(vb), BR(abf),
                                      BR(ob), BR(lb), BR(db), BR(dqb), BR(dkb),
                                      BR(dvb), BR(dab), &gp, &info);
        CHECK(st == BM_OK, "%s gat bwd st=%d", what, (int)st);
        hread(dev, q, dqb, nq * 4u, dq);
        hread(dev, q, dkb, nk * 4u, dk);
        hread(dev, q, dvb, nk * 4u, dv);
        hread(dev, q, dab, HD * 4u, da);
        ref_gat_bwd(t, H, D, s->slope, qd, kd, vd, ad, dd, rq, rk, rv, rda);
        double e1 = s->slope == 1.0f ? rms_f32(dq, nq)
                                      : rel_l2_f32_f64(dq, rq, nq);
        double e2 = rel_l2_f32_f64(dk, rk, nk);
        double e3 = rel_l2_f32_f64(dv, rv, nk);
        double e4 = rel_l2_f32_f64(da, rda, HD);
        CHECK(e1 < PARITY && e2 < PARITY && e3 < PARITY && e4 < PARITY,
              "%s gat bwd H=%u D=%u rel dq %.2e dk %.2e dv %.2e da %.2e", what,
              H, D, e1, e2, e3, e4);
        CHECK(info.gpu_rows + info.cpu_rows == n, "%s gat bwd info", what);
        free(qh);
        free(k);
        free(v);
        free(a);
        free(dout);
        free(out);
        free(lse);
        free(al);
        free(dq);
        free(dk);
        free(dv);
        free(da);
        free(qd);
        free(kd);
        free(vd);
        free(ad);
        free(dd);
        free(ro);
        free(rl);
        free(ra);
        free(rq);
        free(rk);
        free(rv);
        free(rda);
    }
    if (s->sh > 0u) {
        const uint32_t H = s->sh;
        const size_t ne = (size_t)E * H, nl = (size_t)n * H;
        float *lg = rand_f(ne, 6.0f, seed + 14u);
        float *al = malloc((ne + 1u) * 4u), *lse = malloc((nl + 1u) * 4u);
        double *ra = malloc((ne + 1u) * 8u), *rl = malloc((nl + 1u) * 8u);
        id<MTLBuffer> lgb = hbuf(dev, q, priv, ne * 4u, lg);
        id<MTLBuffer> alb = hbuf(dev, q, priv, ne * 4u, NULL);
        id<MTLBuffer> lb = hbuf(dev, q, priv, nl * 4u, NULL);
        bm_gnn_softmax_params sm = {H, 0u, 0u};
        bm_status st = bm_gpu_gnn_edge_softmax_f32(ctx, g, BR(lgb), BR(alb),
                                                   BR(lb), &sm, &info);
        CHECK(st == BM_OK, "%s softmax H=%u st=%d", what, H, (int)st);
        hread(dev, q, alb, ne * 4u, al);
        hread(dev, q, lb, nl * 4u, lse);
        ref_softmax(t, lg, H, ra, rl);
        double e = rel_l2_f32_f64(al, ra, ne);
        CHECK(e < PARITY, "%s softmax H=%u rel %.3e", what, H, e);
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t h = 0u; h < H; h++) {
                const size_t li = (size_t)i * H + h;
                if (tg_deg(t, i) == 0u) {
                    CHECK(isinf(lse[li]) && lse[li] < 0.0f, "%s empty lse",
                          what);
                    continue;
                }
                double sum = 0.0;
                for (uint32_t e2 = t->rp[i]; e2 < t->rp[i + 1u]; e2++) {
                    sum += al[(size_t)e2 * H + h];
                }
                CHECK(fabs(sum - 1.0) < 1e-5, "%s softmax sum %.9f", what, sum);
                CHECK(fabs(lse[li] - rl[li]) <= PARITY * (1.0 + fabs(rl[li])),
                      "%s softmax lse", what);
            }
        }
        snprintf(lbl, sizeof lbl, "%s softmax", what);
        if (check_split(&info, t, H * 4u, hetero, lbl)) return 1;
        st = bm_gpu_gnn_edge_softmax_f32(ctx, g, BR(lgb), BR(lgb), NULL, &sm,
                                         NULL);
        CHECK(st == BM_OK, "%s in-place softmax st=%d", what, (int)st);
        hread(dev, q, lgb, ne * 4u, al);
        e = rel_l2_f32_f64(al, ra, ne);
        CHECK(e < PARITY, "%s in-place softmax rel %.3e", what, e);
        free(lg);
        free(al);
        free(lse);
        free(ra);
        free(rl);
    }
    if (s->dh > 0u) {
        const uint32_t H = s->dh, D = s->dd;
        const size_t ne = (size_t)E * H;
        float *qh = rand_f((size_t)n * H * D, 1.0f, seed + 15u);
        float *k = rand_f((size_t)ns * H * D, 1.0f, seed + 16u);
        float *o = malloc((ne + 1u) * 4u);
        double *r = malloc((ne + 1u) * 8u);
        id<MTLBuffer> qb = hbuf(dev, q, priv, (size_t)n * H * D * 4u, qh);
        id<MTLBuffer> kb = hbuf(dev, q, priv, (size_t)ns * H * D * 4u, k);
        id<MTLBuffer> ob = hbuf(dev, q, priv, ne * 4u, NULL);
        const float scale = 1.0f / sqrtf((float)D);
        bm_gnn_sddmm_params sd = {H, D, scale, 0u, 0u};
        bm_status st =
            bm_gpu_gnn_sddmm_f32(ctx, g, BR(qb), BR(kb), BR(ob), &sd, &info);
        CHECK(st == BM_OK, "%s sddmm H=%u D=%u st=%d", what, H, D, (int)st);
        hread(dev, q, ob, ne * 4u, o);
        ref_sddmm(t, qh, k, H, D, scale, r);
        double e = rel_l2_f32_f64(o, r, ne);
        CHECK(e < PARITY, "%s sddmm H=%u D=%u rel %.3e", what, H, D, e);
        CHECK(info.gpu_edges + info.cpu_edges == E, "%s sddmm info", what);
        if (hetero && info.gpu_edges > 0u && info.gpu_edges < E) {
            CHECK((info.gpu_edges * H * 4u) % 128u == 0u,
                  "%s sddmm split edge %llu shares a line", what,
                  (unsigned long long)info.gpu_edges);
        }
        free(qh);
        free(k);
        free(o);
        free(r);
    }
    if (s->lf > 0u && square(t)) {
        bm_gnn_layer_params lp;
        fill_layer3(&lp, s->lf, s->lh);
        const size_t ny = (size_t)n * s->lf;
        float *x = rand_f(ny, 1.0f, seed + 17u);
        float *w = layer_weights(&lp, seed + 18u);
        const size_t nw = bm_gnn_layer_weight_count(&lp);
        float *y = malloc((ny + 1u) * 4u);
        double *r = malloc((ny + 1u) * 8u);
        id<MTLBuffer> xb = hbuf(dev, q, priv, ny * 4u, x);
        id<MTLBuffer> wb = hbuf(dev, q, priv, nw * 4u, w);
        id<MTLBuffer> yb = hbuf(dev, q, priv, ny * 4u, NULL);
        bm_status st =
            bm_gpu_gnn_layer_f32(ctx, g, BR(xb), BR(wb), BR(yb), &lp, &info);
        CHECK(st == BM_OK, "%s layer st=%d", what, (int)st);
        hread(dev, q, yb, ny * 4u, y);
        ref_layer(t, x, w, &lp, r);
        double e = rel_l2_f32_f64(y, r, ny);
        CHECK(e < PARITY, "%s layer f=%u rel %.3e", what, s->lf, e);
        free(x);
        free(w);
        free(y);
        free(r);
    }
    return 0;
}

static int test_hw_create_and_guards(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_gnn *ctx = NULL;
    char msg[256];
    CHECK(bm_gpu_gnn_create(NULL, NULL, BM_GNN_GPU, &ctx, msg, sizeof msg) ==
                  BM_OK &&
              ctx != NULL,
          "create with default device: %s", msg);
    bm_gpu_gnn_free(ctx);
    bm_gpu_gnn_free(NULL);
    ctx = NULL;
    CHECK(bm_gpu_gnn_create(BR(dev), BR(q), (bm_gnn_mode)9, &ctx, msg,
                            sizeof msg) == BM_ERR_ARG &&
              ctx == NULL,
          "bad mode");
    CHECK(bm_gpu_gnn_create(BR(dev), BR(q), BM_GNN_GPU, NULL, msg,
                            sizeof msg) == BM_ERR_ARG,
          "NULL out");
    ctx = mk_ctx(dev, q, BM_GNN_GPU);
    CHECK(ctx != NULL, "ctx");
    CHECK(bm_gpu_gnn_set_split(ctx, -0.1f) == BM_ERR_ARG, "split <0");
    CHECK(bm_gpu_gnn_set_split(ctx, 1.0f) == BM_ERR_ARG, "split 1");
    CHECK(bm_gpu_gnn_set_split(ctx, NAN) == BM_ERR_ARG, "split NaN");
    CHECK(bm_gpu_gnn_set_split(NULL, 0.5f) == BM_ERR_ARG, "split NULL");
    CHECK(bm_gpu_gnn_set_split(ctx, 0.5f) == BM_OK, "split 0.5");
    CHECK(bm_gpu_gnn_set_split(ctx, 0.0f) == BM_OK, "split adaptive");

    tgraph t;
    zoo_make(Z_ER, &t, 41u);
    bm_gnn_graph *gh = tg_build(&t, NULL, 0u);
    bm_gnn_graph *gs = tg_build(&t, BR(dev), BM_GNN_GRAPH_TRANSPOSE);
    bm_gnn_graph *gpv = tg_build(&t, BR(dev),
                                 BM_GNN_GRAPH_TRANSPOSE | BM_GNN_GRAPH_PRIVATE);
    CHECK(gh != NULL && gs != NULL && gpv != NULL, "graphs");
    bm_gnn_graph_stats st;
    CHECK(bm_gnn_graph_stats_get(gpv, &st) == BM_OK && st.is_private == 1u &&
              st.has_transpose == 1u,
          "private stats");
    const uint32_t n = t.n_dst, F = 8u;
    float *x = rand_f((size_t)n * F, 1.0f, 1u);
    id<MTLBuffer> xb = make_shared(dev, (size_t)n * F * 4u, x);
    id<MTLBuffer> yb = make_shared(dev, (size_t)n * F * 4u + 64u, NULL);
    id<MTLBuffer> small = make_shared(dev, (size_t)n * F * 4u - 4u, NULL);
    id<MTLBuffer> pyb = make_private_copy(dev, q, (size_t)n * F * 4u, NULL);
    bm_gnn_spmm_params sp = {F, BM_GNN_AGG_SUM, 0u, 0u};
    CHECK(bm_gpu_gnn_spmm_f32(ctx, gh, BR(xb), NULL, BR(yb), &sp, NULL) ==
              BM_ERR_ARG,
          "GPU mode with a host-only graph");
    CHECK(bm_gpu_gnn_spmm_f32(ctx, gs, BR(xb), NULL, BR(small), &sp, NULL) ==
              BM_ERR_ARG,
          "short output buffer");
    CHECK(bm_gpu_gnn_spmm_f32(ctx, gs, BR(xb), NULL, BR(xb), &sp, NULL) ==
              BM_ERR_ARG,
          "output aliases input");
    CHECK(bm_gpu_gnn_spmm_f32(NULL, gs, BR(xb), NULL, BR(yb), &sp, NULL) ==
              BM_ERR_ARG,
          "NULL ctx");
    CHECK(bm_gpu_gnn_spmm_f32(ctx, gs, BR(xb), NULL, BR(yb), &sp, NULL) ==
              BM_OK,
          "GPU spmm");
    CHECK(bm_gpu_gnn_spmm_f32(ctx, gpv, BR(xb), NULL, BR(pyb), &sp, NULL) ==
              BM_OK,
          "GPU spmm on a private graph");
    CHECK(bm_cpu_gnn_spmm_f32(gpv, x, NULL, (float *)yb.contents, &sp) ==
              BM_ERR_ARG,
          "CPU API rejects a private graph");
    CHECK(bm_cpu_gnn_spmm_f32(gs, x, NULL, (float *)yb.contents, &sp) == BM_OK,
          "CPU API on a shared device graph");

    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_gnn_spmm_f32_encode(ctx, NULL, gs, BR(xb), 0u, NULL, 0u,
                                     BR(yb), 0u, NULL, 0u, &sp) == BM_ERR_ARG,
          "encode nil cb");
    CHECK(bm_gpu_gnn_spmm_f32_encode(ctx, BR(cb), gh, BR(xb), 0u, NULL, 0u,
                                     BR(yb), 0u, NULL, 0u, &sp) == BM_ERR_ARG,
          "encode host-only graph");
    CHECK(bm_gpu_gnn_spmm_f32_encode(ctx, BR(cb), gs, BR(xb), 0u, NULL, 0u,
                                     BR(yb), 2u, NULL, 0u, &sp) == BM_ERR_ARG,
          "encode misaligned offset");
    CHECK(bm_gpu_gnn_spmm_f32_encode(ctx, BR(cb), gs, BR(xb), 0u, NULL, 0u,
                                     BR(yb), 128u, NULL, 0u, &sp) == BM_ERR_ARG,
          "encode output past the buffer end");
    CHECK(bm_gpu_gnn_spmm_f32_encode(ctx, BR(cb), gs, BR(yb), 0u, NULL, 0u,
                                     BR(yb), 32u, NULL, 0u, &sp) == BM_ERR_ARG,
          "encode overlapping input and output");
    CHECK(bm_gpu_gnn_spmm_f32_encode(ctx, BR(cb), gs, BR(xb), 0u, NULL, 0u,
                                     BR(yb), 0u, BR(yb), 64u, &sp) ==
              BM_ERR_ARG,
          "encode summary overlaps output");
    [cb commit];
    [cb waitUntilCompleted];
    bm_gpu_gnn_free(ctx);

    static const bm_gnn_mode rej[2] = {BM_GNN_CPU, BM_GNN_HETERO};
    for (int m = 0; m < 2; m++) {
        bm_gpu_gnn *c2 = mk_ctx(dev, q, rej[m]);
        CHECK(c2 != NULL, "ctx");
        CHECK(bm_gpu_gnn_spmm_f32(c2, gpv, BR(xb), NULL, BR(yb), &sp, NULL) ==
                  BM_ERR_ARG,
              "mode %d accepts a private graph", (int)rej[m]);
        CHECK(bm_gpu_gnn_spmm_f32(c2, gs, BR(xb), NULL, BR(pyb), &sp, NULL) ==
                  BM_ERR_ARG,
              "mode %d accepts a private buffer", (int)rej[m]);
        CHECK(bm_gpu_gnn_spmm_f32(c2, gs, BR(xb), NULL, BR(yb), &sp, NULL) ==
                  BM_OK,
              "mode %d shared spmm", (int)rej[m]);
        bm_gpu_gnn_free(c2);
    }
    bm_gpu_gnn *cc = mk_ctx(dev, q, BM_GNN_CPU);
    CHECK(bm_gpu_gnn_spmm_f32(cc, gh, BR(xb), NULL, BR(yb), &sp, NULL) == BM_OK,
          "CPU mode with a host-only graph");
    bm_gpu_gnn_free(cc);
    free(x);
    bm_gnn_graph_free(gh);
    bm_gnn_graph_free(gs);
    bm_gnn_graph_free(gpv);
    tg_free(&t);
    return 0;
}

static int test_hw_gpu_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_gnn *ctx = mk_ctx(dev, q, BM_GNN_GPU);
    CHECK(ctx != NULL, "ctx");
    // GATv2 shapes cover the all-heads fast path (H D in {128, 256, 512})
    // and the per-head path at every NPL; SDDMM likewise; softmax covers
    // H | 32 and the general path.
    static const hw_shapes sh[8] = {
        {1u, 1u, 1u, 1u, 1u, 0.2f, 1u, 1u, 1u, 16u, 4u},
        {3u, 5u, 3u, 4u, 32u, 0.2f, 2u, 2u, 7u, 0u, 0u},
        {4u, 32u, 32u, 8u, 32u, 1.0f, 3u, 8u, 32u, 64u, 2u},
        {33u, 64u, 48u, 8u, 64u, 0.0f, 4u, 8u, 64u, 0u, 0u},
        {128u, 100u, 130u, 3u, 5u, 0.3f, 5u, 4u, 256u, 0u, 0u},
        {256u, 128u, 256u, 2u, 48u, 0.2f, 8u, 16u, 16u, 32u, 8u},
        {64u, 16u, 8u, 1u, 100u, 0.1f, 16u, 3u, 100u, 0u, 0u},
        {8u, 48u, 64u, 3u, 200u, 0.2f, 6u, 1u, 128u, 0u, 0u}};
    static const int zs[7] = {Z_ER, Z_HUB, Z_BIP, Z_MOL, Z_LOOP1, Z_ONE,
                              Z_EMPTY};
    for (int zi = 0; zi < 7; zi++) {
        tgraph t;
        zoo_make(zs[zi], &t, 1000u + (uint64_t)zi);
        bm_gnn_graph *g = tg_build(&t, BR(dev), BM_GNN_GRAPH_TRANSPOSE);
        CHECK(g != NULL, "graph");
        for (int si = 0; si < 8; si++) {
            if (zs[zi] >= Z_ONE && si > 2) break;
            char what[64];
            snprintf(what, sizeof what, "gpu %s s%d", zoo_name[zs[zi]], si);
            if (hw_all_ops(ctx, dev, q, &t, g, 0, &sh[si],
                           2000u + (uint64_t)(zi * 16 + si), 0, what)) {
                return 1;
            }
        }
        bm_gnn_graph_free(g);
        tg_free(&t);
    }
    // Same shapes again with graph and data far past the hub threshold on
    // every axis.
    {
        static const uint32_t hubs[3] = {5000u, 20000u, 70000u};
        tgraph t;
        tg_make(&t, 40000u, 40000u, 8u, hubs, 3u, 29u, 1, 3000u);
        bm_gnn_graph *g = tg_build(&t, BR(dev), BM_GNN_GRAPH_TRANSPOSE);
        CHECK(g != NULL, "large graph");
        const hw_shapes big = {16u, 32u, 32u, 4u, 32u, 0.2f, 8u, 8u, 32u, 32u,
                               4u};
        if (hw_all_ops(ctx, dev, q, &t, g, 0, &big, 3001u, 0, "gpu large")) {
            return 1;
        }
        bm_gnn_graph_free(g);
        tg_free(&t);
    }
    bm_gpu_gnn_free(ctx);
    return 0;
}

typedef struct gpu_bwd_env {
    bm_gpu_gnn *ctx;
    id<MTLDevice> __unsafe_unretained dev;
} gpu_bwd_env;

static bm_status gpu_bwd_runner(void *envp, const tgraph *t, bm_gnn_graph *g,
                                const float *qh, const float *k,
                                const float *v, const float *a,
                                const float *dout, float *dq, float *dk,
                                float *dv, float *da,
                                const bm_gnn_gat_params *gp)
{
    gpu_bwd_env *env = (gpu_bwd_env *)envp;
    id<MTLDevice> dev = env->dev;
    const size_t HD = (size_t)gp->heads * gp->head_dim;
    const size_t nq = t->n_dst * HD, nk = t->n_src * HD;
    id<MTLBuffer> qb = make_shared(dev, nq * 4u, qh);
    id<MTLBuffer> kb = make_shared(dev, nk * 4u, k);
    id<MTLBuffer> vb = make_shared(dev, nk * 4u, v);
    id<MTLBuffer> ab = make_shared(dev, HD * 4u, a);
    id<MTLBuffer> db = make_shared(dev, nq * 4u, dout);
    id<MTLBuffer> ob = make_shared(dev, nq * 4u, NULL);
    id<MTLBuffer> lb = make_shared(dev, (size_t)t->n_dst * gp->heads * 4u,
                                   NULL);
    id<MTLBuffer> dqb = make_shared(dev, nq * 4u, NULL);
    id<MTLBuffer> dkb = make_shared(dev, nk * 4u, NULL);
    id<MTLBuffer> dvb = make_shared(dev, nk * 4u, NULL);
    id<MTLBuffer> dab = make_shared(dev, HD * 4u, NULL);
    bm_status st = bm_gpu_gnn_gatv2_fwd_f32(env->ctx, g, BR(qb), BR(kb),
                                            BR(vb), BR(ab), BR(ob), BR(lb),
                                            NULL, gp, NULL);
    if (st == BM_OK) {
        st = bm_gpu_gnn_gatv2_bwd_f32(env->ctx, g, BR(qb), BR(kb), BR(vb),
                                      BR(ab), BR(ob), BR(lb), BR(db), BR(dqb),
                                      BR(dkb), BR(dvb), BR(dab), gp, NULL);
    }
    if (st == BM_OK) {
        memcpy(dq, dqb.contents, nq * 4u);
        memcpy(dk, dkb.contents, nk * 4u);
        memcpy(dv, dvb.contents, nk * 4u);
        memcpy(da, dab.contents, HD * 4u);
    }
    return st;
}

static int test_hw_gat_finite_diff(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    static const bm_gnn_mode modes[2] = {BM_GNN_GPU, BM_GNN_HETERO};
    for (int m = 0; m < 2; m++) {
        gpu_bwd_env env = {mk_ctx(dev, q, modes[m]), dev};
        CHECK(env.ctx != NULL, "ctx");
        if (modes[m] == BM_GNN_HETERO) bm_gpu_gnn_set_split(env.ctx, 0.5f);
        if (gat_fd_suite(gpu_bwd_runner, &env, BR(dev),
                         m == 0 ? "gpu" : "hetero")) {
            return 1;
        }
        bm_gpu_gnn_free(env.ctx);
    }
    return 0;
}

static int run_spmm_summary(bm_gpu_gnn *ctx, id<MTLCommandQueue> q,
                            const bm_gnn_graph *g, id<MTLBuffer> xb,
                            id<MTLBuffer> yb, id<MTLBuffer> sum, uint32_t F,
                            float *out4)
{
    bm_gnn_spmm_params sp = {F, BM_GNN_AGG_SUM, 0u, 0u};
    id<MTLCommandBuffer> cb = [q commandBuffer];
    bm_status st = bm_gpu_gnn_spmm_f32_encode(ctx, BR(cb), g, BR(xb), 0u, NULL,
                                              0u, BR(yb), 0u, BR(sum), 0u, &sp);
    CHECK(st == BM_OK, "encode st=%d", (int)st);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "cb status");
    memcpy(out4, sum.contents, 16u);
    return 0;
}

static int test_hw_summary_codes(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_gnn *ctx = mk_ctx(dev, q, BM_GNN_GPU);
    CHECK(ctx != NULL, "ctx");
    tgraph t;
    zoo_make(Z_HUB, &t, 51u);
    bm_gnn_graph *g = tg_build(&t, BR(dev), BM_GNN_GRAPH_TRANSPOSE);
    CHECK(g != NULL, "graph");
    const uint32_t n = t.n_dst, F = 16u;
    float *x = rand_f((size_t)n * F, 1.0f, 1u);
    id<MTLBuffer> xb = make_shared(dev, (size_t)n * F * 4u, x);
    id<MTLBuffer> yb = make_shared(dev, (size_t)n * F * 4u, NULL);
    id<MTLBuffer> sum = make_shared(dev, 16u, NULL);
    float s4[4];
    if (run_spmm_summary(ctx, q, g, xb, yb, sum, F, s4)) return 1;
    CHECK(s4[0] == (float)n && s4[1] == (float)t.n_edges && s4[2] == 0.0f &&
              s4[3] == 0.0f,
          "clean summary %g %g %g %g", s4[0], s4[1], s4[2], s4[3]);
    // Row 75 is a 300-edge hub: its NaN reaches the merge path.
    float *xs = (float *)xb.contents;
    const size_t hot = (size_t)t.ci[t.rp[75] + 7u] * F + 2u;
    xs[hot] = NAN;
    if (run_spmm_summary(ctx, q, g, xb, yb, sum, F, s4)) return 1;
    CHECK(s4[3] == 1.0f && s4[2] >= 1.0f, "NaN summary code %g count %g", s4[3],
          s4[2]);
    bm_gnn_spmm_params sp = {F, BM_GNN_AGG_SUM, 0u, 0u};
    CHECK(bm_gpu_gnn_spmm_f32(ctx, g, BR(xb), NULL, BR(yb), &sp, NULL) ==
              BM_ERR_NONFINITE,
          "sync NaN");
    xs[hot] = 2e15f;
    if (run_spmm_summary(ctx, q, g, xb, yb, sum, F, s4)) return 1;
    CHECK(s4[3] == 2.0f && s4[2] == 0.0f, "range summary code %g count %g",
          s4[3], s4[2]);
    CHECK(bm_gpu_gnn_spmm_f32(ctx, g, BR(xb), NULL, BR(yb), &sp, NULL) ==
              BM_ERR_RANGE,
          "sync range");
    xs[hot + 1u] = INFINITY;
    if (run_spmm_summary(ctx, q, g, xb, yb, sum, F, s4)) return 1;
    CHECK(s4[3] == 1.0f, "non-finite outranks range, code %g", s4[3]);
    xs[hot] = 0.25f;
    xs[hot + 1u] = 0.25f;
    if (run_spmm_summary(ctx, q, g, xb, yb, sum, F, s4)) return 1;
    CHECK(s4[3] == 0.0f, "restored summary %g", s4[3]);

    // Every SDDMM output overflows: the count is exact.
    {
        bm_gnn_sddmm_params sd = {2u, 8u, 1e15f, 0u, 0u};
        float *big = malloc((size_t)n * 16u * 4u);
        for (size_t i = 0u; i < (size_t)n * 16u; i++) big[i] = 1e15f;
        id<MTLBuffer> bb = make_shared(dev, (size_t)n * 64u, big);
        id<MTLBuffer> ob = make_shared(dev, (size_t)t.n_edges * 8u, NULL);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_gnn_sddmm_f32_encode(ctx, BR(cb), g, BR(bb), 0u, BR(bb),
                                          0u, BR(ob), 0u, BR(sum), 0u,
                                          &sd) == BM_OK,
              "sddmm encode");
        [cb commit];
        [cb waitUntilCompleted];
        const float *ss = (const float *)sum.contents;
        CHECK(ss[3] == 1.0f && ss[2] == (float)(t.n_edges * 2u),
              "overflow count %g of %u", ss[2], t.n_edges * 2u);
        CHECK(bm_gpu_gnn_sddmm_f32(ctx, g, BR(bb), BR(bb), BR(ob), &sd,
                                   NULL) == BM_ERR_NONFINITE,
              "sync overflow");
        free(big);
    }
    // A count past 2^24 stays exact.
    {
        tgraph tl;
        tg_make(&tl, 65536u, 65536u, 0u, NULL, 0u, 0u, 0, 52u);
        free(tl.rp);
        free(tl.ci);
        const uint32_t E = (1u << 21) + 2u;
        tl.n_edges = E;
        tl.rp = malloc((65536u + 1u) * 4u);
        tl.ci = malloc((size_t)E * 4u);
        for (uint32_t i = 0u; i <= 65536u; i++) {
            tl.rp[i] = (uint32_t)(((uint64_t)E * i) / 65536u);
        }
        for (uint32_t e = 0u; e < E; e++) tl.ci[e] = (e * 2654435761u) % 65536u;
        bm_gnn_graph *gl = tg_build(&tl, BR(dev), 0u);
        CHECK(gl != NULL, "large graph");
        bm_gnn_sddmm_params sd = {8u, 1u, 1e15f, 0u, 0u};
        float *big = malloc((size_t)65536u * 8u * 4u);
        for (size_t i = 0u; i < (size_t)65536u * 8u; i++) big[i] = 1e15f;
        id<MTLBuffer> bb = make_shared(dev, (size_t)65536u * 32u, big);
        id<MTLBuffer> ob = make_shared(dev, (size_t)E * 32u, NULL);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_gnn_sddmm_f32_encode(ctx, BR(cb), gl, BR(bb), 0u, BR(bb),
                                          0u, BR(ob), 0u, BR(sum), 0u,
                                          &sd) == BM_OK,
              "large sddmm encode");
        [cb commit];
        [cb waitUntilCompleted];
        const float *ss = (const float *)sum.contents;
        CHECK(ss[3] == 1.0f && ss[2] == (float)((uint64_t)E * 8u) &&
                  ss[2] > 16777216.0f,
              "count past 2^24: %.1f vs %llu", (double)ss[2],
              (unsigned long long)E * 8u);
        free(big);
        bm_gnn_graph_free(gl);
        tg_free(&tl);
    }
    // Negative overflow into RELU must surface BM_ERR_NONFINITE on both
    // gnn_gemm (SAGE) and gnn_epilogue (GCN layer), and an isolated-node
    // residual input exceeding BM_GNN_MAX_ABS must surface BM_ERR_RANGE.
    {
        bm_gnn_sage_params sg = {F, F, BM_GNN_AGG_SUM, BM_GNN_ACT_RELU, 0u, 0u};
        float *big = (float *)malloc((size_t)n * F * 4u);
        float *bw = (float *)malloc((size_t)t.n_edges * 4u);
        float *wn = (float *)malloc((size_t)F * F * 4u);
        float *ws = (float *)calloc((size_t)F * F, 4u);
        float *bb = (float *)calloc(F, 4u);
        for (size_t i = 0u; i < (size_t)n * F; i++) big[i] = 1e15f;
        for (size_t i = 0u; i < t.n_edges; i++) bw[i] = 1e10f;
        for (size_t i = 0u; i < (size_t)F * F; i++) wn[i] = -1e15f;
        id<MTLBuffer> xb2 = make_shared(dev, (size_t)n * F * 4u, big);
        id<MTLBuffer> wb2 = make_shared(dev, (size_t)t.n_edges * 4u, bw);
        id<MTLBuffer> wnb = make_shared(dev, (size_t)F * F * 4u, wn);
        id<MTLBuffer> wsb = make_shared(dev, (size_t)F * F * 4u, ws);
        id<MTLBuffer> bbf = make_shared(dev, (size_t)F * 4u, bb);
        CHECK(bm_gpu_gnn_sage_f32(ctx, g, BR(xb2), BR(wb2), BR(wnb), BR(wsb),
                                  BR(bbf), BR(yb), &sg, NULL) ==
                  BM_ERR_NONFINITE,
              "gpu sage negative overflow into RELU");

        bm_gnn_layer_params lp;
        memset(&lp, 0, sizeof lp);
        lp.n_layers = 1u;
        lp.ln_eps = 1e-5f;
        lp.layer[0] = (bm_gnn_layer_desc){BM_GNN_LAYER_GCN, F, F, 0u,
                                          BM_GNN_AGG_SUM, BM_GNN_ACT_RELU,
                                          0u, 1u, 0.0f};
        const size_t wc = bm_gnn_layer_weight_count(&lp);
        float *lw = (float *)calloc(wc, 4u);
        float *ly_cpu = (float *)calloc((size_t)n * F, 4u);
        for (size_t i = 0u; i < (size_t)n * F; i++) big[i] = 1e10f;
        for (uint32_t fo = 0u; fo < F; fo++) {
            const float sign = (fo & 1u) ? -1e10f : 1e10f;
            for (uint32_t fi = 0u; fi < F; fi++) lw[(size_t)fo * F + fi] = sign;
        }
        for (uint32_t fo = 0u; fo < F; fo++) lw[(size_t)F * F + F + fo] = 1.0f;
        id<MTLBuffer> lxb = make_shared(dev, (size_t)n * F * 4u, big);
        id<MTLBuffer> lwb = make_shared(dev, wc * 4u, lw);
        CHECK(bm_cpu_gnn_layer_f32(g, big, lw, ly_cpu, &lp) == BM_OK,
              "cpu large-scale layer norm");
        CHECK(bm_gpu_gnn_layer_f32(ctx, g, BR(lxb), BR(lwb), BR(yb), &lp,
                                   NULL) == BM_OK,
              "gpu large-scale layer norm");
        const float *ly_gpu = (const float *)yb.contents;
        double err_num = 0.0, err_den = 0.0;
        for (size_t i = 0u; i < (size_t)n * F; i++) {
            const double d = (double)ly_gpu[i] - (double)ly_cpu[i];
            err_num += d * d;
            err_den += (double)ly_cpu[i] * (double)ly_cpu[i];
        }
        CHECK(err_den > 0.0 && sqrt(err_num / err_den) < 1e-4,
              "gpu vs cpu large-scale layer norm rel %.3e",
              sqrt(err_num / (err_den + 1e-30)));
        free(ly_cpu);

        uint32_t rp_iso[5] = {0u, 2u, 3u, 3u, 3u};
        uint32_t ci_iso[3] = {0u, 1u, 0u};
        bm_gnn_graph *gi = NULL;
        CHECK(bm_gnn_graph_create(BR(dev), 4u, 4u, 3u, rp_iso, ci_iso, 0u, &gi,
                                  NULL, 0u) == BM_OK,
              "gpu iso graph");
        bm_gnn_layer_params lr;
        memset(&lr, 0, sizeof lr);
        lr.n_layers = 1u;
        lr.ln_eps = 1e-5f;
        lr.layer[0] = (bm_gnn_layer_desc){BM_GNN_LAYER_GCN, F, F, 0u,
                                          BM_GNN_AGG_SUM, BM_GNN_ACT_NONE,
                                          1u, 0u, 0.0f};
        float *ix = (float *)calloc(4u * F, 4u);
        float *iw = (float *)calloc(bm_gnn_layer_weight_count(&lr), 4u);
        float *iy = (float *)calloc(4u * F, 4u);
        ix[3u * F + 2u] = 2e15f; // isolated node residual exceeds BM_GNN_MAX_ABS
        id<MTLBuffer> ixb = make_shared(dev, 4u * F * 4u, ix);
        id<MTLBuffer> iwb =
            make_shared(dev, bm_gnn_layer_weight_count(&lr) * 4u, iw);
        id<MTLBuffer> iyb = make_shared(dev, 4u * F * 4u, NULL);
        CHECK(bm_cpu_gnn_layer_f32(gi, ix, iw, iy, &lr) == BM_ERR_RANGE,
              "cpu iso residual range");
        CHECK(bm_gpu_gnn_layer_f32(ctx, gi, BR(ixb), BR(iwb), BR(iyb), &lr,
                                   NULL) == BM_ERR_RANGE,
              "gpu iso residual range");
        free(ix);
        free(iw);
        free(iy);
        bm_gnn_graph_free(gi);
        free(lw);
        free(big);
        free(bw);
        free(wn);
        free(ws);
        free(bb);
    }
    bm_gpu_gnn_free(ctx);

    // HETERO: a NaN in the GPU share and in the CPU share both surface.
    bm_gpu_gnn *hc = mk_ctx(dev, q, BM_GNN_HETERO);
    CHECK(hc != NULL, "hetero ctx");
    CHECK(bm_gpu_gnn_set_split(hc, 0.5f) == BM_OK, "split");
    bm_gnn_info info;
    CHECK(bm_gpu_gnn_spmm_f32(hc, g, BR(xb), NULL, BR(yb), &sp, &info) ==
              BM_OK,
          "hetero clean");
    CHECK(info.gpu_rows > 10u && info.cpu_rows > 10u, "hetero split %u/%u",
          info.gpu_rows, info.cpu_rows);
    const uint32_t rg = 3u, rc = n - 3u;
    CHECK(tg_deg(&t, rg) > 0u && tg_deg(&t, rc) > 0u, "probe rows");
    for (int side = 0; side < 2; side++) {
        const uint32_t row = side == 0 ? rg : rc;
        const size_t at = (size_t)t.ci[t.rp[row]] * F + 5u;
        const float keep = xs[at];
        xs[at] = NAN;
        bm_gnn_sage_params sg = {F, F, BM_GNN_AGG_MEAN, BM_GNN_ACT_NONE, 0u,
                                 0u};
        id<MTLBuffer> wb = make_shared(dev, (size_t)F * F * 4u, NULL);
        CHECK(bm_gpu_gnn_spmm_f32(hc, g, BR(xb), NULL, BR(yb), &sp, NULL) ==
                  BM_ERR_NONFINITE,
              "hetero spmm NaN on side %d", side);
        CHECK(bm_gpu_gnn_sage_f32(hc, g, BR(xb), NULL, BR(wb), BR(wb), NULL,
                                  BR(yb), &sg, NULL) == BM_ERR_NONFINITE,
              "hetero sage NaN on side %d", side);
        xs[at] = 3e15f;
        CHECK(bm_gpu_gnn_spmm_f32(hc, g, BR(xb), NULL, BR(yb), &sp, NULL) ==
                  BM_ERR_RANGE,
              "hetero spmm range on side %d", side);
        xs[at] = keep;
    }
    CHECK(bm_gpu_gnn_spmm_f32(hc, g, BR(xb), NULL, BR(yb), &sp, NULL) == BM_OK,
          "hetero restored");
    bm_gpu_gnn_free(hc);
    free(x);
    bm_gnn_graph_free(g);
    tg_free(&t);
    return 0;
}

static int test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    static const bm_gnn_mode modes[2] = {BM_GNN_GPU, BM_GNN_AUTO};
    static const int zs[3] = {Z_LOOP1, Z_ONE, Z_HUB};
    const hw_shapes s = {8u, 8u, 16u, 4u, 32u, 0.2f, 4u, 8u, 32u, 16u, 4u};
    const hw_shapes s2 = {3u, 5u, 3u, 3u, 5u, 0.2f, 3u, 2u, 7u, 0u, 0u};
    for (int m = 0; m < 2; m++) {
        bm_gpu_gnn *ctx = mk_ctx(dev, q, modes[m]);
        CHECK(ctx != NULL, "ctx");
        for (int zi = 0; zi < 3; zi++) {
            tgraph t;
            zoo_make(zs[zi], &t, 1100u + (uint64_t)zi);
            for (int gpriv = 0; gpriv < 2; gpriv++) {
                uint32_t fl = BM_GNN_GRAPH_TRANSPOSE |
                              (gpriv ? BM_GNN_GRAPH_PRIVATE : 0u);
                bm_gnn_graph *g = tg_build(&t, BR(dev), fl);
                CHECK(g != NULL, "graph");
                char what[64];
                snprintf(what, sizeof what, "private m%d %s g%d", (int)modes[m],
                         zoo_name[zs[zi]], gpriv);
                if (hw_all_ops(ctx, dev, q, &t, g, 1, &s,
                               4000u + (uint64_t)(zi * 4 + gpriv), 0, what)) {
                    return 1;
                }
                if (hw_all_ops(ctx, dev, q, &t, g, 1, &s2,
                               4100u + (uint64_t)(zi * 4 + gpriv), 0, what)) {
                    return 1;
                }
                bm_gnn_graph_free(g);
            }
            tg_free(&t);
        }
        bm_gpu_gnn_free(ctx);
    }
    // CPU and HETERO refuse a private buffer in any slot of every op.
    tgraph t;
    zoo_make(Z_ER, &t, 1200u);
    bm_gnn_graph *g = tg_build(&t, BR(dev), BM_GNN_GRAPH_TRANSPOSE);
    CHECK(g != NULL, "graph");
    const uint32_t n = t.n_dst, E = t.n_edges;
    id<MTLBuffer> sh = make_shared(dev, (size_t)(n > E ? n : E) * 256u, NULL);
    id<MTLBuffer> sh2 = make_shared(dev, (size_t)(n > E ? n : E) * 256u, NULL);
    id<MTLBuffer> sh3 = make_shared(dev, (size_t)(n > E ? n : E) * 256u, NULL);
    id<MTLBuffer> pv = make_private_copy(dev, q, (size_t)(n > E ? n : E) * 256u,
                                         NULL);
    static const bm_gnn_mode rej[2] = {BM_GNN_CPU, BM_GNN_HETERO};
    for (int m = 0; m < 2; m++) {
        bm_gpu_gnn *ctx = mk_ctx(dev, q, rej[m]);
        CHECK(ctx != NULL, "ctx");
        bm_gnn_spmm_params sp = {8u, BM_GNN_AGG_SUM, 0u, 0u};
        bm_gnn_sage_params sg = {8u, 8u, BM_GNN_AGG_SUM, BM_GNN_ACT_NONE, 0u,
                                 0u};
        bm_gnn_gat_params gp = {2u, 4u, 0.2f, 0u, 0u};
        bm_gnn_softmax_params sm = {2u, 0u, 0u};
        bm_gnn_sddmm_params sd = {2u, 4u, 1.0f, 0u, 0u};
        bm_gnn_scatter_params sc = {8u, BM_GNN_REDUCE_MAX, 0u, 0u};
        bm_gnn_layer_params lp;
        fill_layer3(&lp, 8u, 2u);
        CHECK(bm_gpu_gnn_spmm_f32(ctx, g, BR(pv), NULL, BR(sh), &sp, NULL) ==
                  BM_ERR_ARG,
              "spmm private x");
        CHECK(bm_gpu_gnn_sage_f32(ctx, g, BR(sh), NULL, BR(sh2), BR(pv), NULL,
                                  BR(sh3), &sg, NULL) == BM_ERR_ARG,
              "sage private W_self");
        CHECK(bm_gpu_gnn_gatv2_fwd_f32(ctx, g, BR(sh), BR(sh2), BR(sh2),
                                       BR(sh2), BR(sh3), NULL, BR(pv), &gp,
                                       NULL) == BM_ERR_ARG,
              "gat private alpha");
        CHECK(bm_gpu_gnn_edge_softmax_f32(ctx, g, BR(sh), BR(sh2), BR(pv), &sm,
                                          NULL) == BM_ERR_ARG,
              "softmax private lse");
        CHECK(bm_gpu_gnn_sddmm_f32(ctx, g, BR(sh), BR(pv), BR(sh2), &sd,
                                   NULL) == BM_ERR_ARG,
              "sddmm private k");
        CHECK(bm_gpu_gnn_scatter_f32(ctx, g, BR(sh), BR(sh2), BR(pv), &sc,
                                     NULL) == BM_ERR_ARG,
              "scatter private arg");
        CHECK(bm_gpu_gnn_layer_f32(ctx, g, BR(sh), BR(pv), BR(sh2), &lp,
                                   NULL) == BM_ERR_ARG,
              "layer private weights");
        bm_gpu_gnn_free(ctx);
    }
    bm_gnn_graph_free(g);
    tg_free(&t);
    return 0;
}

static int test_hw_hetero_splits_and_recal(id<MTLDevice> dev,
                                           id<MTLCommandQueue> q)
{
    bm_gpu_gnn *ctx = mk_ctx(dev, q, BM_GNN_HETERO);
    CHECK(ctx != NULL, "ctx");
    static const uint32_t hubs[4] = {600u, 3000u, 257u, 9000u};
    tgraph t;
    tg_make(&t, 24000u, 24000u, 7u, hubs, 4u, 31u, 1, 1300u);
    bm_gnn_graph *g = tg_build(&t, BR(dev), BM_GNN_GRAPH_TRANSPOSE);
    CHECK(g != NULL, "graph");
    static const float fr[3] = {0.01f, 0.99f, 0.5f};
    const hw_shapes s = {24u, 32u, 40u, 8u, 32u, 0.2f, 8u, 8u, 32u, 32u, 4u};
    const hw_shapes s2 = {5u, 5u, 3u, 3u, 5u, 0.2f, 3u, 2u, 7u, 0u, 0u};
    for (int f = 0; f < 3; f++) {
        CHECK(bm_gpu_gnn_set_split(ctx, fr[f]) == BM_OK, "split");
        char what[64];
        snprintf(what, sizeof what, "hetero %.2f", (double)fr[f]);
        if (hw_all_ops(ctx, dev, q, &t, g, 0, &s, 5000u + (uint64_t)f, 1,
                       what)) {
            return 1;
        }
        if (hw_all_ops(ctx, dev, q, &t, g, 0, &s2, 5100u + (uint64_t)f, 1,
                       what)) {
            return 1;
        }
        bm_gnn_info info;
        const uint32_t F = 24u;
        float *x = rand_f((size_t)t.n_dst * F, 1.0f, 5200u);
        id<MTLBuffer> xb = make_shared(dev, (size_t)t.n_dst * F * 4u, x);
        id<MTLBuffer> yb = make_shared(dev, (size_t)t.n_dst * F * 4u, NULL);
        bm_gnn_spmm_params sp = {F, BM_GNN_AGG_SUM, 0u, 0u};
        CHECK(bm_gpu_gnn_spmm_f32(ctx, g, BR(xb), NULL, BR(yb), &sp, &info) ==
                  BM_OK,
              "spmm");
        const double gf = (double)info.gpu_edges + info.gpu_rows;
        const double tot = (double)t.n_edges + t.n_dst;
        CHECK(fabs(gf / tot - fr[f]) < 0.02, "split %.2f gave %.4f",
              (double)fr[f], gf / tot);
        free(x);
    }
    // Adaptive: 66 back-to-back calls per op with info == NULL, every output
    // verified, then a shape change re-keys the split.
    CHECK(bm_gpu_gnn_set_split(ctx, 0.0f) == BM_OK, "adaptive");
    for (int shape = 0; shape < 2; shape++) {
        const uint32_t F = shape == 0 ? 32u : 12u;
        const size_t ny = (size_t)t.n_dst * F;
        float *x = rand_f(ny, 1.0f, 5300u + (uint64_t)shape);
        double *r = malloc(ny * 8u);
        ref_spmm(&t, x, NULL, F, BM_GNN_AGG_MEAN, r);
        id<MTLBuffer> xb = make_shared(dev, ny * 4u, x);
        id<MTLBuffer> yb = make_shared(dev, ny * 4u, NULL);
        bm_gnn_spmm_params sp = {F, BM_GNN_AGG_MEAN, 0u, 0u};
        const uint32_t H = 8u;
        const size_t ne = (size_t)t.n_edges * H;
        float *lg = rand_f(ne, 4.0f, 5400u + (uint64_t)shape);
        double *ra = malloc(ne * 8u), *rl = malloc((size_t)t.n_dst * H * 8u);
        ref_softmax(&t, lg, H, ra, rl);
        id<MTLBuffer> lgb = make_shared(dev, ne * 4u, lg);
        id<MTLBuffer> alb = make_shared(dev, ne * 4u, NULL);
        bm_gnn_softmax_params sm = {H, 0u, 0u};
        for (int it = 0; it < 66; it++) {
            memset(yb.contents, 0, ny * 4u);
            CHECK(bm_gpu_gnn_spmm_f32(ctx, g, BR(xb), NULL, BR(yb), &sp,
                                      NULL) == BM_OK,
                  "adaptive spmm %d", it);
            double e = rel_l2_f32_f64((const float *)yb.contents, r, ny);
            CHECK(e < PARITY, "adaptive spmm call %d rel %.3e", it, e);
            memset(alb.contents, 0, ne * 4u);
            CHECK(bm_gpu_gnn_edge_softmax_f32(ctx, g, BR(lgb), BR(alb), NULL,
                                              &sm, NULL) == BM_OK,
                  "adaptive softmax %d", it);
            e = rel_l2_f32_f64((const float *)alb.contents, ra, ne);
            CHECK(e < PARITY, "adaptive softmax call %d rel %.3e", it, e);
        }
        bm_gnn_info info;
        CHECK(bm_gpu_gnn_spmm_f32(ctx, g, BR(xb), NULL, BR(yb), &sp, &info) ==
                  BM_OK,
              "spmm with info");
        if (check_split(&info, &t, F * 4u, 1, "adaptive spmm")) return 1;
        printf("  adaptive spmm F=%u: gpu rows %u cpu rows %u\n", F,
               info.gpu_rows, info.cpu_rows);
        free(x);
        free(r);
        free(lg);
        free(ra);
        free(rl);
    }
    bm_gnn_graph_free(g);
    tg_free(&t);
    bm_gpu_gnn_free(ctx);
    return 0;
}

// All eight encoders on one command buffer, each stage reading the previous
// stage's GPU output, every output and summary framed by 0xA5 canaries at
// off and at off + documented bytes.
static int test_hw_single_cb_chaining_and_canaries(id<MTLDevice> dev,
                                                   id<MTLCommandQueue> q)
{
    bm_gpu_gnn *ctx = mk_ctx(dev, q, BM_GNN_GPU);
    CHECK(ctx != NULL, "ctx");
    tgraph t;
    zoo_make(Z_HUB, &t, 1400u);
    bm_gnn_graph *g = tg_build(&t, BR(dev), BM_GNN_GRAPH_TRANSPOSE);
    CHECK(g != NULL, "graph");
    const uint32_t n = t.n_dst, E = t.n_edges, H = 4u, D = 32u, HD = H * D;
    const size_t TAIL = 256u;
    static const size_t offs[2] = {4u, 16u};
    for (int oi = 0; oi < 2; oi++) {
        const size_t off = offs[oi];
        float *qh = rand_f((size_t)n * HD, 1.0f, 1u);
        float *k = rand_f((size_t)n * HD, 1.0f, 2u);
        float *v = rand_f((size_t)n * HD, 1.0f, 3u);
        float *a = rand_f(HD, 0.3f, 4u);
        float *dout = rand_f((size_t)n * HD, 1.0f, 5u);
        float *ew = rand_pos(E, 0.5f, 1.5f, 6u);
        float *wn = rand_f((size_t)HD * H, 0.2f, 7u);
        float *ws = rand_f((size_t)HD * H, 0.2f, 8u);
        float *bs = rand_f(HD, 0.1f, 9u);
        bm_gnn_layer_params lp;
        fill_layer3(&lp, 16u, 4u);
        float *xl = rand_f((size_t)n * 16u, 1.0f, 10u);
        float *wl = layer_weights(&lp, 11u);
        const size_t nwl = bm_gnn_layer_weight_count(&lp);
        id<MTLBuffer> qb = make_canary_buf(dev, off, (size_t)n * HD * 4u, 0u, qh);
        id<MTLBuffer> kb = make_canary_buf(dev, off, (size_t)n * HD * 4u, 0u, k);
        id<MTLBuffer> vb = make_canary_buf(dev, off, (size_t)n * HD * 4u, 0u, v);
        id<MTLBuffer> ab = make_canary_buf(dev, off, HD * 4u, 0u, a);
        id<MTLBuffer> db = make_canary_buf(dev, off, (size_t)n * HD * 4u, 0u,
                                           dout);
        id<MTLBuffer> ewb = make_canary_buf(dev, off, (size_t)E * 4u, 0u, ew);
        id<MTLBuffer> wnb = make_canary_buf(dev, off, (size_t)HD * H * 4u, 0u,
                                            wn);
        id<MTLBuffer> wsb = make_canary_buf(dev, off, (size_t)HD * H * 4u, 0u,
                                            ws);
        id<MTLBuffer> bsb = make_canary_buf(dev, off, HD * 4u, 0u, bs);
        id<MTLBuffer> xlb = make_canary_buf(dev, off, (size_t)n * 64u, 0u, xl);
        id<MTLBuffer> wlb = make_canary_buf(dev, off, nwl * 4u, 0u, wl);
        // Outputs, with their documented byte counts.
        const size_t b_lg = (size_t)E * H * 4u, b_ls = (size_t)n * H * 4u;
        const size_t b_sc = (size_t)n * H * 4u, b_y1 = (size_t)n * H * 4u;
        const size_t b_y2 = (size_t)n * HD * 4u, b_o = (size_t)n * HD * 4u;
        const size_t b_l = (size_t)n * H * 4u, b_al = (size_t)E * H * 4u;
        const size_t b_d = (size_t)n * HD * 4u, b_da = HD * 4u;
        const size_t b_yl = (size_t)n * 16u * 4u;
        id<MTLBuffer> lgb = make_canary_buf(dev, off, b_lg, TAIL, NULL);
        id<MTLBuffer> smb = make_canary_buf(dev, off, b_lg, TAIL, NULL);
        id<MTLBuffer> slb = make_canary_buf(dev, off, b_ls, TAIL, NULL);
        id<MTLBuffer> scb = make_canary_buf(dev, off, b_sc, TAIL, NULL);
        id<MTLBuffer> sab = make_canary_buf(dev, off, b_sc, TAIL, NULL);
        id<MTLBuffer> y1b = make_canary_buf(dev, off, b_y1, TAIL, NULL);
        id<MTLBuffer> y2b = make_canary_buf(dev, off, b_y2, TAIL, NULL);
        id<MTLBuffer> ob = make_canary_buf(dev, off, b_o, TAIL, NULL);
        id<MTLBuffer> lb = make_canary_buf(dev, off, b_l, TAIL, NULL);
        id<MTLBuffer> alb = make_canary_buf(dev, off, b_al, TAIL, NULL);
        id<MTLBuffer> dqb = make_canary_buf(dev, off, b_d, TAIL, NULL);
        id<MTLBuffer> dkb = make_canary_buf(dev, off, b_d, TAIL, NULL);
        id<MTLBuffer> dvb = make_canary_buf(dev, off, b_d, TAIL, NULL);
        id<MTLBuffer> dab = make_canary_buf(dev, off, b_da, TAIL, NULL);
        id<MTLBuffer> ylb = make_canary_buf(dev, off, b_yl, TAIL, NULL);
        id<MTLBuffer> sums[8];
        for (int i = 0; i < 8; i++) {
            sums[i] = make_canary_buf(dev, off, 16u, TAIL, NULL);
        }
        bm_gnn_sddmm_params sd = {H, D, 1.0f / sqrtf((float)D), 0u, 0u};
        bm_gnn_softmax_params sm = {H, 0u, 0u};
        bm_gnn_scatter_params sc = {H, BM_GNN_REDUCE_MAX, 0u, 0u};
        bm_gnn_spmm_params sp = {H, BM_GNN_AGG_GCN_SYM, 0u, 0u};
        bm_gnn_sage_params sg = {H, HD, BM_GNN_AGG_MAX, BM_GNN_ACT_SILU, 0u,
                                 0u};
        bm_gnn_gat_params gp = {H, D, 0.2f, 0u, 0u};
        id<MTLCommandBuffer> cb = [q commandBuffer];
        bm_status st[8];
        st[0] = bm_gpu_gnn_sddmm_f32_encode(ctx, BR(cb), g, BR(qb), off, BR(kb),
                                            off, BR(lgb), off, BR(sums[0]), off,
                                            &sd);
        st[1] = bm_gpu_gnn_edge_softmax_f32_encode(
            ctx, BR(cb), g, BR(lgb), off, BR(smb), off, BR(slb), off,
            BR(sums[1]), off, &sm);
        st[2] = bm_gpu_gnn_scatter_f32_encode(ctx, BR(cb), g, BR(smb), off,
                                              BR(scb), off, BR(sab), off,
                                              BR(sums[2]), off, &sc);
        st[3] = bm_gpu_gnn_spmm_f32_encode(ctx, BR(cb), g, BR(scb), off,
                                           BR(ewb), off, BR(y1b), off,
                                           BR(sums[3]), off, &sp);
        st[4] = bm_gpu_gnn_sage_f32_encode(
            ctx, BR(cb), g, BR(y1b), off, BR(ewb), off, BR(wnb), off, BR(wsb),
            off, BR(bsb), off, BR(y2b), off, BR(sums[4]), off, &sg);
        st[5] = bm_gpu_gnn_gatv2_fwd_f32_encode(
            ctx, BR(cb), g, BR(y2b), off, BR(kb), off, BR(vb), off, BR(ab), off,
            BR(ob), off, BR(lb), off, BR(alb), off, BR(sums[5]), off, &gp);
        st[6] = bm_gpu_gnn_gatv2_bwd_f32_encode(
            ctx, BR(cb), g, BR(y2b), off, BR(kb), off, BR(vb), off, BR(ab), off,
            BR(ob), off, BR(lb), off, BR(db), off, BR(dqb), off, BR(dkb), off,
            BR(dvb), off, BR(dab), off, BR(sums[6]), off, &gp);
        st[7] = bm_gpu_gnn_layer_f32_encode(ctx, BR(cb), g, BR(xlb), off,
                                            BR(wlb), off, BR(ylb), off,
                                            BR(sums[7]), off, &lp);
        for (int i = 0; i < 8; i++) {
            CHECK(st[i] == BM_OK, "off %zu encoder %d st=%d", off, i,
                  (int)st[i]);
        }
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted, "chain cb status");
        struct {
            id<MTLBuffer> b;
            size_t bytes;
            const char *name;
        } outs[15] = {{lgb, b_lg, "sddmm"},    {smb, b_lg, "softmax"},
                      {slb, b_ls, "lse"},      {scb, b_sc, "scatter"},
                      {sab, b_sc, "arg"},      {y1b, b_y1, "spmm"},
                      {y2b, b_y2, "sage"},     {ob, b_o, "gat out"},
                      {lb, b_l, "gat lse"},    {alb, b_al, "gat alpha"},
                      {dqb, b_d, "dq"},        {dkb, b_d, "dk"},
                      {dvb, b_d, "dv"},        {dab, b_da, "da"},
                      {ylb, b_yl, "layer"}};
        for (int i = 0; i < 15; i++) {
            if (check_canaries(outs[i].b, off, outs[i].bytes, TAIL,
                               outs[i].name)) {
                return 1;
            }
        }
        for (int i = 0; i < 8; i++) {
            if (check_canaries(sums[i], off, 16u, TAIL, "summary")) return 1;
            const float *s4 = (const float *)((uint8_t *)sums[i].contents + off);
            CHECK(s4[3] == 0.0f && s4[0] == (float)n && s4[1] == (float)E,
                  "summary %d: %g %g %g %g", i, s4[0], s4[1], s4[2], s4[3]);
        }
#define AT(b) ((const float *)((const uint8_t *)(b).contents + off))
        double *r = malloc(((size_t)E * HD + (size_t)n * HD) * 8u);
        ref_sddmm(&t, AT(qb), AT(kb), H, D, 1.0 / sqrt((double)D), r);
        CHECK(rel_l2_f32_f64(AT(lgb), r, (size_t)E * H) < PARITY, "chain sddmm");
        double *rl = malloc((size_t)n * H * 8u);
        ref_softmax(&t, AT(lgb), H, r, rl);
        CHECK(rel_l2_f32_f64(AT(smb), r, (size_t)E * H) < PARITY,
              "chain softmax");
        uint32_t *rarg = malloc((size_t)n * H * 4u);
        ref_scatter(&t, AT(smb), H, BM_GNN_REDUCE_MAX, r, rarg);
        CHECK(memcmp(rarg, AT(sab), (size_t)n * H * 4u) == 0, "chain arg");
        CHECK(rel_l2_f32_f64(AT(scb), r, (size_t)n * H) < PARITY,
              "chain scatter");
        ref_spmm(&t, AT(scb), AT(ewb), H, BM_GNN_AGG_GCN_SYM, r);
        CHECK(rel_l2_f32_f64(AT(y1b), r, (size_t)n * H) < PARITY, "chain spmm");
        ref_sage(&t, AT(y1b), AT(ewb), AT(wnb), AT(wsb), AT(bsb), H, HD,
                 BM_GNN_AGG_MAX, BM_GNN_ACT_SILU, r);
        CHECK(rel_l2_f32_f64(AT(y2b), r, (size_t)n * HD) < PARITY,
              "chain sage %.3e", rel_l2_f32_f64(AT(y2b), r, (size_t)n * HD));
        {
            const size_t nq = (size_t)n * HD;
            double *qd = to_d(AT(y2b), nq), *kd = to_d(AT(kb), nq);
            double *vd = to_d(AT(vb), nq), *ad = to_d(AT(ab), HD);
            double *dd = to_d(AT(db), nq);
            double *ro = malloc(nq * 8u), *ra = malloc((size_t)E * H * 8u);
            double *g3 = malloc(nq * 3u * 8u), *rda = malloc(HD * 8u);
            ref_gat_fwd(&t, H, D, 0.2, qd, kd, vd, ad, ro, rl, ra);
            if (gat_fwd_check(&t, AT(ob), AT(lb), AT(alb), H, D, ro, rl, ra,
                              "chain gat")) {
                return 1;
            }
            ref_gat_bwd(&t, H, D, 0.2, qd, kd, vd, ad, dd, g3, g3 + nq,
                        g3 + 2u * nq, rda);
            double e1 = rel_l2_f32_f64(AT(dqb), g3, nq);
            double e2 = rel_l2_f32_f64(AT(dkb), g3 + nq, nq);
            double e3 = rel_l2_f32_f64(AT(dvb), g3 + 2u * nq, nq);
            double e4 = rel_l2_f32_f64(AT(dab), rda, HD);
            CHECK(e1 < PARITY && e2 < PARITY && e3 < PARITY && e4 < PARITY,
                  "chain bwd %.2e %.2e %.2e %.2e", e1, e2, e3, e4);
            free(qd);
            free(kd);
            free(vd);
            free(ad);
            free(dd);
            free(ro);
            free(ra);
            free(g3);
            free(rda);
        }
        ref_layer(&t, AT(xlb), AT(wlb), &lp, r);
        CHECK(rel_l2_f32_f64(AT(ylb), r, (size_t)n * 16u) < PARITY,
              "chain layer");
#undef AT
        free(r);
        free(rl);
        free(rarg);
        free(qh);
        free(k);
        free(v);
        free(a);
        free(dout);
        free(ew);
        free(wn);
        free(ws);
        free(bs);
        free(xl);
        free(wl);
    }
    bm_gnn_graph_free(g);
    tg_free(&t);
    bm_gpu_gnn_free(ctx);
    return 0;
}

// Four callers share one engine (HETERO, then GPU with the _encode path) and
// one graph; every result is checked against the pure-double reference.
typedef struct hw_tsan_ctx {
    bm_gpu_gnn *ctx;
    id<MTLDevice> __unsafe_unretained dev;
    id<MTLCommandQueue> __unsafe_unretained q;
    const tgraph *t;
    const bm_gnn_graph *g;
    const float *x, *lg;
    const double *r_spmm, *r_sm;
    int use_encode;
    int fails;
    int id;
} hw_tsan_ctx;

static void *hw_tsan_worker(void *arg)
{
    hw_tsan_ctx *c = (hw_tsan_ctx *)arg;
    @autoreleasepool {
        const uint32_t n = c->t->n_dst, E = c->t->n_edges, F = 16u, H = 4u;
        id<MTLBuffer> xb = make_shared(c->dev, (size_t)n * F * 4u, c->x);
        id<MTLBuffer> yb = make_shared(c->dev, (size_t)n * F * 4u, NULL);
        id<MTLBuffer> lgb = make_shared(c->dev, (size_t)E * H * 4u, c->lg);
        id<MTLBuffer> alb = make_shared(c->dev, (size_t)E * H * 4u, NULL);
        bm_gnn_spmm_params sp = {F, BM_GNN_AGG_GCN_SYM, 0u, 0u};
        bm_gnn_softmax_params sm = {H, 0u, 0u};
        for (int it = 0; it < 12; it++) {
            memset(yb.contents, 0, (size_t)n * F * 4u);
            memset(alb.contents, 0, (size_t)E * H * 4u);
            bm_status s1, s2;
            if (c->use_encode && (it % 2) == 1) {
                id<MTLCommandBuffer> cb = [c->q commandBuffer];
                s1 = bm_gpu_gnn_spmm_f32_encode(c->ctx, BR(cb), c->g, BR(xb),
                                                0u, NULL, 0u, BR(yb), 0u, NULL,
                                                0u, &sp);
                s2 = bm_gpu_gnn_edge_softmax_f32_encode(
                    c->ctx, BR(cb), c->g, BR(lgb), 0u, BR(alb), 0u, NULL, 0u,
                    NULL, 0u, &sm);
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) c->fails++;
            } else {
                s1 = bm_gpu_gnn_spmm_f32(c->ctx, c->g, BR(xb), NULL, BR(yb),
                                         &sp, NULL);
                s2 = bm_gpu_gnn_edge_softmax_f32(c->ctx, c->g, BR(lgb),
                                                 BR(alb), NULL, &sm, NULL);
            }
            if (s1 != BM_OK || s2 != BM_OK ||
                rel_l2_f32_f64((const float *)yb.contents, c->r_spmm,
                               (size_t)n * F) >= PARITY ||
                rel_l2_f32_f64((const float *)alb.contents, c->r_sm,
                               (size_t)E * H) >= PARITY) {
                c->fails++;
            }
        }
    }
    return NULL;
}

static int test_hw_4caller_shared_engine_tsan(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    tgraph t;
    zoo_make(Z_HUB, &t, 1500u);
    bm_gnn_graph *g = tg_build(&t, BR(dev), BM_GNN_GRAPH_TRANSPOSE);
    CHECK(g != NULL, "graph");
    const uint32_t n = t.n_dst, E = t.n_edges, F = 16u, H = 4u;
    float *x = rand_f((size_t)n * F, 1.0f, 1u);
    float *lg = rand_f((size_t)E * H, 4.0f, 2u);
    double *rs = malloc((size_t)n * F * 8u), *ra = malloc((size_t)E * H * 8u);
    double *rl = malloc((size_t)n * H * 8u);
    ref_spmm(&t, x, NULL, F, BM_GNN_AGG_GCN_SYM, rs);
    ref_softmax(&t, lg, H, ra, rl);
    static const bm_gnn_mode modes[2] = {BM_GNN_HETERO, BM_GNN_GPU};
    for (int m = 0; m < 2; m++) {
        bm_gpu_gnn *ctx = mk_ctx(dev, q, modes[m]);
        CHECK(ctx != NULL, "ctx");
        pthread_t th[4];
        hw_tsan_ctx cs[4];
        for (int i = 0; i < 4; i++) {
            cs[i] = (hw_tsan_ctx){ctx, dev, q, &t, g, x, lg, rs, ra,
                                  modes[m] == BM_GNN_GPU, 0, i};
            CHECK(pthread_create(&th[i], NULL, hw_tsan_worker, &cs[i]) == 0,
                  "pthread_create");
        }
        int fails = 0;
        for (int i = 0; i < 4; i++) {
            pthread_join(th[i], NULL);
            fails += cs[i].fails;
        }
        CHECK(fails == 0, "mode %d: %d concurrent results wrong", (int)modes[m],
              fails);
        bm_gpu_gnn_free(ctx);
    }
    free(x);
    free(lg);
    free(rs);
    free(ra);
    free(rl);
    bm_gnn_graph_free(g);
    tg_free(&t);
    return 0;
}

static int run_hw_suite(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "No Metal device available\n");
            return 77;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil, "newCommandQueue");
        if (test_hw_create_and_guards(dev, q) != 0) return 1;
        if (test_hw_gpu_parity(dev, q) != 0) return 1;
        if (test_hw_gat_finite_diff(dev, q) != 0) return 1;
        if (test_hw_summary_codes(dev, q) != 0) return 1;
        if (test_hw_private_matrix(dev, q) != 0) return 1;
        if (test_hw_hetero_splits_and_recal(dev, q) != 0) return 1;
        if (test_hw_single_cb_chaining_and_canaries(dev, q) != 0) return 1;
        if (test_hw_4caller_shared_engine_tsan(dev, q) != 0) return 1;
    }
    printf("gnn_hw: all checks passed\n");
    return 0;
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        return run_hw_suite();
    }
    RUN(test_validators);
    RUN(test_graph_create_and_stats);
    RUN(test_cpu_guards);
    RUN(test_cpu_nonfinite_and_range);
    RUN(test_cpu_spmm_scatter_parity);
    RUN(test_cpu_sage_parity);
    RUN(test_cpu_gat_fwd_bwd_parity);
    RUN(test_cpu_gat_finite_diff);
    RUN(test_cpu_softmax_sddmm_parity);
    RUN(test_cpu_giant_hub_rows);
    RUN(test_cpu_layer_parity);
    RUN(test_cpu_permutation_equivariance);
    RUN(test_cpu_determinism);
    RUN(test_cpu_4thread_tsan);
    printf("test_gnn: all non-hw checks passed\n");
    return g_fails == 0 ? 0 : 1;
}
