// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <complex.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/bem.h>
#include <baremetal/status.h>

#define TEST_PI 3.14159265358979323846264338327950288

typedef double complex zd;

static int g_fails = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_fails++;                                                         \
        }                                                                      \
    } while (0)

static inline uint64_t sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double rng_u01(uint64_t *s)
{
    return (double)(sm64(s) >> 11) * 0x1.0p-53;
}

static void *xmalloc(size_t bytes)
{
    void *p = malloc(bytes > 0u ? bytes : 1u);
    if (p == NULL) {
        fprintf(stderr, "out of memory (%zu bytes)\n", bytes);
        exit(2);
    }
    return p;
}

static double rel_ff(const float *a, const float *b, size_t count)
{
    double e = 0.0, r = 0.0;
    for (size_t i = 0u; i < count; i++) {
        const double d = (double)a[i] - (double)b[i];
        if (!isfinite(d)) return INFINITY;
        e += d * d;
        r += (double)b[i] * (double)b[i];
    }
    return r > 0.0 ? sqrt(e / r) : sqrt(e);
}

static inline zd load_z(const float *v, int helm, size_t i)
{
    return helm ? (double)v[2u * i] + I * (double)v[2u * i + 1u]
                : (zd)(double)v[i];
}

static double rel_fz(const float *got, const zd *ref, size_t count, int helm)
{
    double e = 0.0, r = 0.0;
    for (size_t i = 0u; i < count; i++) {
        const zd g = load_z(got, helm, i);
        const double d = cabs(g - ref[i]);
        if (!isfinite(d)) return INFINITY;
        e += d * d;
        r += cabs(ref[i]) * cabs(ref[i]);
    }
    return r > 0.0 ? sqrt(e / r) : sqrt(e);
}

static void host_stats(const float *v, size_t count, int cpx, double *rms,
                       double *peak)
{
    double s = 0.0, pk = 0.0;
    for (size_t i = 0u; i < count; i++) {
        double m2 = (double)v[cpx ? 2u * i : i] * v[cpx ? 2u * i : i];
        if (cpx) m2 += (double)v[2u * i + 1u] * v[2u * i + 1u];
        s += m2;
        pk = fmax(pk, m2);
    }
    *rms = sqrt(s / (double)count);
    *peak = sqrt(pk);
}

static int bits_equal(const float *a, const float *b, size_t count)
{
    return memcmp(a, b, count * sizeof(float)) == 0;
}

// ---------------------------------------------------------------------------
// Meshes
// ---------------------------------------------------------------------------

typedef struct mesh {
    uint32_t n;
    float *p;
    double *c;
    double *nrm;
    double *area;
} mesh;

static void mesh_geometry(mesh *m)
{
    m->c = xmalloc(sizeof(double) * 3u * m->n);
    m->nrm = xmalloc(sizeof(double) * 3u * m->n);
    m->area = xmalloc(sizeof(double) * m->n);
    for (uint32_t j = 0u; j < m->n; j++) {
        const float *v = m->p + (size_t)9u * j;
        double e1[3], e2[3], cr[3];
        for (int a = 0; a < 3; a++) {
            e1[a] = (double)v[3 + a] - v[a];
            e2[a] = (double)v[6 + a] - v[a];
            m->c[3u * j + a] = ((double)v[a] + v[3 + a] + v[6 + a]) / 3.0;
        }
        cr[0] = e1[1] * e2[2] - e1[2] * e2[1];
        cr[1] = e1[2] * e2[0] - e1[0] * e2[2];
        cr[2] = e1[0] * e2[1] - e1[1] * e2[0];
        const double l = sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
        m->area[j] = 0.5 * l;
        for (int a = 0; a < 3; a++) m->nrm[3u * j + a] = cr[a] / l;
    }
}

static mesh mesh_ico(uint32_t level, float radius)
{
    mesh m = {0};
    m.n = bm_bem_icosphere_count(level);
    m.p = xmalloc(sizeof(float) * 9u * m.n);
    bm_status st = bm_bem_gen_icosphere_f32(m.p, level, radius);
    CHECK(st == BM_OK, "icosphere level %u status %d", level, st);
    mesh_geometry(&m);
    return m;
}

static mesh mesh_torus(uint32_t nu, uint32_t nv, float big_r, float small_r)
{
    mesh m = {0};
    m.n = 2u * nu * nv;
    m.p = xmalloc(sizeof(float) * 9u * m.n);
    bm_status st = bm_bem_gen_torus_f32(m.p, nu, nv, big_r, small_r);
    CHECK(st == BM_OK, "torus %ux%u status %d", nu, nv, st);
    mesh_geometry(&m);
    return m;
}

static void mesh_free(mesh *m)
{
    free(m->p);
    free(m->c);
    free(m->nrm);
    free(m->area);
    memset(m, 0, sizeof *m);
}

// ---------------------------------------------------------------------------
// Pure-double reference of the tiered panel rule
// ---------------------------------------------------------------------------

typedef struct rpan {
    double v[3][3];
    double c[3], n[3];
    double area, h, near2, far2;
} rpan;

enum { RT_SELF = 0, RT_NEAR = 1, RT_MID = 2, RT_FAR = 3 };

static inline double rdot(const double *a, const double *b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static inline void rcross(const double *a, const double *b, double *o)
{
    o[0] = a[1] * b[2] - a[2] * b[1];
    o[1] = a[2] * b[0] - a[0] * b[2];
    o[2] = a[0] * b[1] - a[1] * b[0];
}

static rpan *rpan_build(const mesh *m, double near_ratio, double far_ratio)
{
    rpan *rp = xmalloc(sizeof(rpan) * m->n);
    for (uint32_t j = 0u; j < m->n; j++) {
        rpan *p = &rp[j];
        const float *v = m->p + (size_t)9u * j;
        for (int k = 0; k < 3; k++) {
            for (int a = 0; a < 3; a++) p->v[k][a] = v[3 * k + a];
        }
        double e1[3], e2[3], e3[3], cr[3];
        for (int a = 0; a < 3; a++) {
            e1[a] = p->v[1][a] - p->v[0][a];
            e2[a] = p->v[2][a] - p->v[0][a];
            e3[a] = p->v[2][a] - p->v[1][a];
            p->c[a] = (p->v[0][a] + p->v[1][a] + p->v[2][a]) / 3.0;
        }
        rcross(e1, e2, cr);
        const double l = sqrt(rdot(cr, cr));
        p->area = 0.5 * l;
        for (int a = 0; a < 3; a++) p->n[a] = cr[a] / l;
        p->h = sqrt(fmax(fmax(rdot(e1, e1), rdot(e2, e2)), rdot(e3, e3)));
        p->near2 = near_ratio * p->h * near_ratio * p->h;
        p->far2 = far_ratio * p->h * far_ratio * p->h;
    }
    return rp;
}

static int ref_tier(const rpan *p, const double *x)
{
    const double r[3] = {x[0] - p->c[0], x[1] - p->c[1], x[2] - p->c[2]};
    const double d2 = rdot(r, r);
    if (d2 < p->near2) return RT_NEAR;
    return d2 < p->far2 ? RT_MID : RT_FAR;
}

// Exact int_T 1/r dS and signed solid angle of T seen from x.
static void ref_lap_exact(const rpan *p, const double *x, double *iv,
                          double *om)
{
    double pr[3][3];
    for (int k = 0; k < 3; k++) {
        for (int a = 0; a < 3; a++) pr[k][a] = p->v[k][a] - x[a];
    }
    const double hh = -rdot(pr[0], p->n), ah = fabs(hh);
    double acc = 0.0;
    for (int e = 0; e < 3; e++) {
        const double *pa = pr[e], *pb = pr[(e + 1) % 3];
        double s[3] = {pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]};
        const double len = sqrt(rdot(s, s));
        for (int a = 0; a < 3; a++) s[a] /= len;
        double m[3];
        rcross(s, p->n, m);
        const double lp = rdot(pb, s), lm = rdot(pa, s), t0 = rdot(pa, m);
        const double r02 = t0 * t0 + hh * hh;
        if (r02 < 1e-300) continue;
        const double r0 = sqrt(r02), rp = sqrt(lp * lp + r02),
                     rm = sqrt(lm * lm + r02);
        const double f = asinh(lp / r0) - asinh(lm / r0);
        const double be = atan(t0 * lp / (r02 + ah * rp)) -
                          atan(t0 * lm / (r02 + ah * rm));
        acc += t0 * f - ah * be;
    }
    *iv = acc;
    const double la = sqrt(rdot(pr[0], pr[0])), lb = sqrt(rdot(pr[1], pr[1])),
                 lc = sqrt(rdot(pr[2], pr[2]));
    double bc[3];
    rcross(pr[1], pr[2], bc);
    const double num = rdot(pr[0], bc);
    const double den = la * lb * lc + rdot(pr[0], pr[1]) * lc +
                       rdot(pr[0], pr[2]) * lb + rdot(pr[1], pr[2]) * la;
    *om = 2.0 * atan2(num, den);
}

static const double k_dun_b[7][3] = {
    {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0},
    {0.059715871789770, 0.470142064105115, 0.470142064105115},
    {0.470142064105115, 0.059715871789770, 0.470142064105115},
    {0.470142064105115, 0.470142064105115, 0.059715871789770},
    {0.797426985353087, 0.101286507323456, 0.101286507323456},
    {0.101286507323456, 0.797426985353087, 0.101286507323456},
    {0.101286507323456, 0.101286507323456, 0.797426985353087}};
static const double k_dun_w[7] = {0.225,
                                  0.132394152788506,
                                  0.132394152788506,
                                  0.132394152788506,
                                  0.125939180544827,
                                  0.125939180544827,
                                  0.125939180544827};
static const double k_gl8_x[8] = {
    -0.9602898564975363, -0.7966664774136267, -0.5255324099163290,
    -0.1834346424956498, 0.1834346424956498,  0.5255324099163290,
    0.7966664774136267,  0.9602898564975363};
static const double k_gl8_w[8] = {
    0.1012285362903763, 0.2223810344533745, 0.3137066458778873,
    0.3626837833783620, 0.3626837833783620, 0.3137066458778873,
    0.2223810344533745, 0.1012285362903763};

// s = int G dS and d = int dG/dn_y dS of panel p at x under a given tier,
// with G = exp(ikr) / (4 pi r).
static void ref_pair(const rpan *p, const double *x, int tier, double k,
                     zd *s, zd *d)
{
    const zd ik = I * k;
    const double q4 = 1.0 / (4.0 * TEST_PI);
    if (tier == RT_SELF) {
        double iv, om;
        ref_lap_exact(p, x, &iv, &om);
        zd acc = iv;
        if (k > 0.0) {
            double pr[3][3];
            for (int kk = 0; kk < 3; kk++) {
                for (int a = 0; a < 3; a++) pr[kk][a] = p->v[kk][a] - x[a];
            }
            for (int e = 0; e < 3; e++) {
                const double *pa = pr[e], *pb = pr[(e + 1) % 3];
                double sv[3] = {pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]};
                const double len = sqrt(rdot(sv, sv));
                for (int a = 0; a < 3; a++) sv[a] /= len;
                double m[3];
                rcross(sv, p->n, m);
                const double lp = rdot(pb, sv), lm = rdot(pa, sv),
                             t0 = rdot(pa, m);
                const double fp = atan2(lp, t0), fm = atan2(lm, t0);
                const double half = 0.5 * (fp - fm), mid = 0.5 * (fp + fm);
                for (int q = 0; q < 8; q++) {
                    const double rho = t0 / cos(mid + half * k_gl8_x[q]);
                    acc += half * k_gl8_w[q] *
                           ((cexp(ik * rho) - 1.0) / ik - rho);
                }
            }
        }
        *s = acc * q4;
        *d = 0.0;
        return;
    }
    if (tier == RT_NEAR) {
        double iv, om;
        ref_lap_exact(p, x, &iv, &om);
        zd ss = iv, dd = -om;
        if (k > 0.0) {
            for (int q = 0; q < 7; q++) {
                double rq[3];
                for (int a = 0; a < 3; a++) {
                    rq[a] = x[a] - (k_dun_b[q][0] * p->v[0][a] +
                                    k_dun_b[q][1] * p->v[1][a] +
                                    k_dun_b[q][2] * p->v[2][a]);
                }
                const double r = sqrt(rdot(rq, rq));
                if (r == 0.0) continue;
                const zd e = cexp(ik * r);
                ss += p->area * k_dun_w[q] * (e - 1.0) / r;
                dd += p->area * k_dun_w[q] * rdot(rq, p->n) / (r * r * r) *
                      (e * (1.0 - ik * r) - 1.0);
            }
        }
        *s = ss * q4;
        *d = dd * q4;
        return;
    }
    const int nq = tier == RT_MID ? 3 : 1;
    zd ss = 0.0, dd = 0.0;
    for (int q = 0; q < nq; q++) {
        double rq[3];
        for (int a = 0; a < 3; a++) {
            double y = p->c[a];
            if (nq == 3) {
                const double b0 = q == 0 ? 2.0 / 3.0 : 1.0 / 6.0;
                const double b1 = q == 1 ? 2.0 / 3.0 : 1.0 / 6.0;
                const double b2 = q == 2 ? 2.0 / 3.0 : 1.0 / 6.0;
                y = b0 * p->v[0][a] + b1 * p->v[1][a] + b2 * p->v[2][a];
            }
            rq[a] = x[a] - y;
        }
        const double r = sqrt(rdot(rq, rq));
        const double w = p->area / nq;
        const zd e = cexp(ik * r);
        ss += w * e / r;
        dd += w * e * (1.0 - ik * r) * rdot(rq, p->n) / (r * r * r);
    }
    *s = ss * q4;
    *d = dd * q4;
}

// Dense collocation matrices S and D at panel centroids.
static void ref_dense(const rpan *rp, uint32_t n, double k, zd *s, zd *d)
{
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            const int tier = i == j ? RT_SELF : ref_tier(&rp[j], rp[i].c);
            zd sv, dv;
            ref_pair(&rp[j], rp[i].c, tier, k, &sv, &dv);
            if (s != NULL) s[(size_t)i * n + j] = sv;
            if (d != NULL) d[(size_t)i * n + j] = dv;
        }
    }
}

// y = (alpha I + beta S + gamma D) x on dense double matrices.
static void ref_apply(const zd *s, const zd *d, uint32_t n, zd alpha, zd beta,
                      zd gamma, const zd *x, zd *y)
{
    for (uint32_t i = 0u; i < n; i++) {
        zd acc = alpha * x[i];
        for (uint32_t j = 0u; j < n; j++) {
            acc += (beta * s[(size_t)i * n + j] + gamma * d[(size_t)i * n + j]) *
                   x[j];
        }
        y[i] = acc;
    }
}

// Unrestarted double complex GMRES on the dense operator to rtol.
static uint32_t ref_gmres(const zd *s, const zd *d, uint32_t n, zd alpha,
                          zd beta, zd gamma, const zd *b, zd *x, double rtol)
{
    const uint32_t m = n < 200u ? n : 200u;
    zd *v = xmalloc(sizeof(zd) * (size_t)(m + 1u) * n);
    zd *h = calloc((size_t)(m + 1u) * m, sizeof(zd));
    zd *cs = xmalloc(sizeof(zd) * m), *sn = xmalloc(sizeof(zd) * m);
    zd *g = calloc(m + 1u, sizeof(zd)), *w = xmalloc(sizeof(zd) * n);
    double bn = 0.0;
    for (uint32_t i = 0u; i < n; i++) bn += cabs(b[i]) * cabs(b[i]);
    bn = sqrt(bn);
    for (uint32_t i = 0u; i < n; i++) {
        x[i] = 0.0;
        v[i] = b[i] / bn;
    }
    g[0] = bn;
    uint32_t k = 0u;
    for (; k < m; k++) {
        ref_apply(s, d, n, alpha, beta, gamma, v + (size_t)k * n, w);
        for (int pass = 0; pass < 2; pass++) {
            for (uint32_t l = 0u; l <= k; l++) {
                zd dot = 0.0;
                for (uint32_t i = 0u; i < n; i++) {
                    dot += conj(v[(size_t)l * n + i]) * w[i];
                }
                h[(size_t)l * m + k] += dot;
                for (uint32_t i = 0u; i < n; i++) {
                    w[i] -= dot * v[(size_t)l * n + i];
                }
            }
        }
        double wn = 0.0;
        for (uint32_t i = 0u; i < n; i++) wn += cabs(w[i]) * cabs(w[i]);
        wn = sqrt(wn);
        h[(size_t)(k + 1u) * m + k] = wn;
        for (uint32_t i = 0u; i < n; i++) {
            v[(size_t)(k + 1u) * n + i] = wn > 0.0 ? w[i] / wn : 0.0;
        }
        for (uint32_t l = 0u; l < k; l++) {
            const zd a = h[(size_t)l * m + k], bb = h[(size_t)(l + 1u) * m + k];
            h[(size_t)l * m + k] = conj(cs[l]) * a + conj(sn[l]) * bb;
            h[(size_t)(l + 1u) * m + k] = -sn[l] * a + cs[l] * bb;
        }
        const zd a = h[(size_t)k * m + k], bb = h[(size_t)(k + 1u) * m + k];
        const double rr = sqrt(cabs(a) * cabs(a) + cabs(bb) * cabs(bb));
        cs[k] = a / rr;
        sn[k] = bb / rr;
        h[(size_t)k * m + k] = rr;
        h[(size_t)(k + 1u) * m + k] = 0.0;
        g[k + 1u] = -sn[k] * g[k];
        g[k] = conj(cs[k]) * g[k];
        if (cabs(g[k + 1u]) <= rtol * bn || wn == 0.0) {
            k++;
            break;
        }
    }
    zd *yv = xmalloc(sizeof(zd) * (k > 0u ? k : 1u));
    for (int l = (int)k - 1; l >= 0; l--) {
        zd acc = g[l];
        for (uint32_t c = (uint32_t)l + 1u; c < k; c++) {
            acc -= h[(size_t)l * m + c] * yv[c];
        }
        yv[l] = acc / h[(size_t)l * m + l];
    }
    for (uint32_t l = 0u; l < k; l++) {
        for (uint32_t i = 0u; i < n; i++) x[i] += yv[l] * v[(size_t)l * n + i];
    }
    free(v);
    free(h);
    free(cs);
    free(sn);
    free(g);
    free(w);
    free(yv);
    return k;
}

// u(x) = beta S[sigma](x) + gamma D[mu](x) with per-panel tiers frozen at x0.
static zd ref_value_at(const rpan *rp, uint32_t n, double k, const double *x,
                       const double *x0, zd beta, const zd *sigma, zd gamma,
                       const zd *mu)
{
    zd acc = 0.0;
    for (uint32_t j = 0u; j < n; j++) {
        zd sv, dv;
        ref_pair(&rp[j], x, ref_tier(&rp[j], x0), k, &sv, &dv);
        if (sigma != NULL) acc += beta * sv * sigma[j];
        if (mu != NULL) acc += gamma * dv * mu[j];
    }
    return acc;
}

// Far-field amplitude with the 3-point panel rule.
static zd ref_far(const rpan *rp, uint32_t n, double k, const double *dir,
                  zd beta, const zd *sigma, zd gamma, const zd *mu)
{
    const double dl = sqrt(rdot(dir, dir));
    const double d[3] = {dir[0] / dl, dir[1] / dl, dir[2] / dl};
    zd acc = 0.0;
    for (uint32_t j = 0u; j < n; j++) {
        const rpan *p = &rp[j];
        zd e = 0.0;
        for (int q = 0; q < 3; q++) {
            double y[3];
            for (int a = 0; a < 3; a++) {
                const double b0 = q == 0 ? 2.0 / 3.0 : 1.0 / 6.0;
                const double b1 = q == 1 ? 2.0 / 3.0 : 1.0 / 6.0;
                const double b2 = q == 2 ? 2.0 / 3.0 : 1.0 / 6.0;
                y[a] = b0 * p->v[0][a] + b1 * p->v[1][a] + b2 * p->v[2][a];
            }
            e += cexp(-I * k * rdot(d, y));
        }
        zd w = 0.0;
        if (sigma != NULL) w += beta * sigma[j];
        if (mu != NULL) w -= I * k * gamma * rdot(d, p->n) * mu[j];
        acc += w * e * (p->area / 3.0);
    }
    return acc / (4.0 * TEST_PI);
}

// ---------------------------------------------------------------------------
// Mie series for plane-wave scattering by a sphere of radius 1
// ---------------------------------------------------------------------------

static void sph_bessel(int nmax, double x, double *j, double *y)
{
    const int top = nmax + 40 + (int)x;
    double *t = calloc((size_t)top + 2u, sizeof(double));
    t[top + 1] = 0.0;
    t[top] = 1e-30;
    for (int n = top; n >= 1; n--) {
        t[n - 1] = (2.0 * n + 1.0) / x * t[n] - t[n + 1];
    }
    // Normalize by whichever of j0, j1 is larger: j0 vanishes at x = pi.
    const double j0 = sin(x) / x, j1 = sin(x) / (x * x) - cos(x) / x;
    const double s = fabs(j0) >= fabs(j1) ? j0 / t[0] : j1 / t[1];
    for (int n = 0; n <= nmax; n++) j[n] = t[n] * s;
    free(t);
    y[0] = -cos(x) / x;
    y[1] = -cos(x) / (x * x) - sin(x) / x;
    for (int n = 1; n < nmax; n++) {
        y[n + 1] = (2.0 * n + 1.0) / x * y[n] - y[n - 1];
    }
}

// Far-field amplitude of a sound-soft (rigid == 0) or sound-hard sphere.
static zd mie_far(double ka, double cos_t, int rigid)
{
    const int nmax = (int)(ka + 4.0 * cbrt(ka) + 12.0);
    double j[64], y[64];
    sph_bessel(nmax + 1, ka, j, y);
    zd f = 0.0;
    double p0 = 1.0, p1 = cos_t;
    for (int n = 0; n <= nmax; n++) {
        double pn = n == 0 ? p0 : p1;
        if (n >= 2) {
            pn = ((2.0 * n - 1.0) * cos_t * p1 - (n - 1.0) * p0) / n;
            p0 = p1;
            p1 = pn;
        }
        zd c;
        if (!rigid) {
            c = j[n] / (j[n] + I * y[n]);
        } else {
            const double jd = n == 0 ? -j[1] : j[n - 1] - (n + 1.0) / ka * j[n];
            const double yd = n == 0 ? -y[1] : y[n - 1] - (n + 1.0) / ka * y[n];
            c = jd / (jd + I * yd);
        }
        f += (2.0 * n + 1.0) * c * pn;
    }
    return I / ka * f;
}

// Densities used by several tests: smooth fields over the panel centroids.
static void make_density(const mesh *m, int helm, int variant, float *out)
{
    for (uint32_t j = 0u; j < m->n; j++) {
        const double *c = m->c + 3u * j;
        if (helm) {
            out[2u * j] = (float)cos(1.3 * c[0] + 0.2 * c[2] + 0.4 * variant);
            out[2u * j + 1u] = (float)sin(0.7 * c[1] - c[2] + 0.1 * variant);
        } else {
            out[j] = (float)(1.0 + c[0] * c[0] - 0.5 * c[1] + 0.25 * c[2] +
                             0.3 * variant * c[0] * c[2]);
        }
    }
}

static void to_zd(const float *v, int helm, uint32_t n, zd *out)
{
    for (uint32_t i = 0u; i < n; i++) out[i] = load_z(v, helm, i);
}

static void test_validation(void)
{
    mesh m = mesh_ico(1, 1.0f);
    const uint32_t n = m.n;
    float *x = xmalloc(sizeof(float) * 2u * n);
    float *y = xmalloc(sizeof(float) * 2u * n);
    for (uint32_t i = 0u; i < 2u * n; i++) x[i] = 1.0f;

    const bm_bem_matvec_params mp = {n, BM_BEM_LAPLACE, 0.0f, {1.0f, 0.0f},
                                     {1.0f, 0.0f}, {0.0f, 0.0f}, 0.0f, 0.0f,
                                     0u, 0u};
    bm_bem_matvec_params q;
    CHECK(bm_bem_matvec_params_check(NULL) == BM_ERR_ARG, "NULL params");
    CHECK(bm_bem_matvec_params_check(&mp) == BM_OK, "valid matvec params");
    q = mp; q.n_panels = 0u;
    CHECK(bm_bem_matvec_params_check(&q) == BM_ERR_ARG, "n = 0");
    q = mp; q.kernel = (bm_bem_kernel)7;
    CHECK(bm_bem_matvec_params_check(&q) == BM_ERR_ARG, "bad kernel");
    q = mp; q.threads = BM_BEM_MAX_THREADS + 1u;
    CHECK(bm_bem_matvec_params_check(&q) == BM_ERR_ARG, "threads");
    q = mp; q.flags = 1u;
    CHECK(bm_bem_matvec_params_check(&q) == BM_ERR_ARG, "matvec flags");
    q = mp; q.wavenumber = 1.0f;
    CHECK(bm_bem_matvec_params_check(&q) == BM_ERR_RANGE, "Laplace with k");
    q = mp; q.alpha[1] = 1.0f;
    CHECK(bm_bem_matvec_params_check(&q) == BM_ERR_RANGE, "Laplace imag coef");
    q = mp; q.beta[0] = NAN;
    CHECK(bm_bem_matvec_params_check(&q) == BM_ERR_NONFINITE, "NaN coef");
    q = mp; q.wavenumber = 5.0f; q.gamma[1] = INFINITY;
    CHECK(bm_bem_matvec_params_check(&q) == BM_ERR_NONFINITE,
          "NONFINITE beats RANGE in params");
    q = mp; q.n_panels = BM_BEM_MAX_PANELS + 1u;
    CHECK(bm_bem_matvec_params_check(&q) == BM_ERR_RANGE, "n too large");
    q = mp; q.kernel = BM_BEM_HELMHOLTZ;
    CHECK(bm_bem_matvec_params_check(&q) == BM_ERR_RANGE, "Helmholtz k = 0");
    q.wavenumber = 2.0e4f;
    CHECK(bm_bem_matvec_params_check(&q) == BM_ERR_RANGE, "k too large");
    q.wavenumber = NAN;
    CHECK(bm_bem_matvec_params_check(&q) == BM_ERR_NONFINITE, "NaN k");
    q = mp; q.near_ratio = 0.5f;
    CHECK(bm_bem_matvec_params_check(&q) == BM_ERR_RANGE, "near < 1");
    q = mp; q.near_ratio = 4.0f; q.far_ratio = 3.0f;
    CHECK(bm_bem_matvec_params_check(&q) == BM_ERR_RANGE, "far < near");
    q = mp; q.far_ratio = 1001.0f;
    CHECK(bm_bem_matvec_params_check(&q) == BM_ERR_RANGE, "far too large");

    bm_bem_fmm_params fp = {n, BM_BEM_LAPLACE, 0.0f, {1, 0}, {1, 0}, {0, 0},
                            0.0f, 0.0f, 0.0f, 0u, 0u, 0u};
    CHECK(bm_bem_fmm_params_check(&fp) == BM_OK, "valid fmm params");
    fp.theta = 0.96f;
    CHECK(bm_bem_fmm_params_check(&fp) == BM_ERR_RANGE, "theta too large");
    fp.theta = -0.1f;
    CHECK(bm_bem_fmm_params_check(&fp) == BM_ERR_RANGE, "theta negative");
    fp.theta = 0.0f; fp.leaf_size = 3u;
    CHECK(bm_bem_fmm_params_check(&fp) == BM_ERR_ARG, "leaf too small");
    fp.leaf_size = 65u;
    CHECK(bm_bem_fmm_params_check(&fp) == BM_ERR_ARG, "leaf too large");

    bm_bem_solve_params sp = {n, BM_BEM_LAPLACE, 0.0f, {0, 0}, {1, 0}, {0, 0},
                              0.0f, 0.0f, 0u, 50u, 0.0f, 0u, 0u};
    CHECK(bm_bem_solve_params_check(&sp) == BM_OK, "valid solve params");
    sp.restart = BM_BEM_MAX_RESTART + 1u;
    CHECK(bm_bem_solve_params_check(&sp) == BM_ERR_ARG, "restart > 32");
    sp.restart = 0u; sp.max_iters = 0u;
    CHECK(bm_bem_solve_params_check(&sp) == BM_ERR_ARG, "max_iters 0");
    sp.max_iters = BM_BEM_MAX_ITERS + 1u;
    CHECK(bm_bem_solve_params_check(&sp) == BM_ERR_ARG, "max_iters too big");
    sp.max_iters = 50u; sp.rtol = 1.0f;
    CHECK(bm_bem_solve_params_check(&sp) == BM_ERR_RANGE, "rtol 1");
    sp.rtol = 0.0f; sp.flags = BM_BEM_FLAG_FAR_FIELD;
    CHECK(bm_bem_solve_params_check(&sp) == BM_ERR_ARG, "solve flags");

    bm_bem_eval_params ep = {n, 4u, BM_BEM_LAPLACE, 0.0f, {1, 0}, {0, 0},
                             0.0f, 0.0f, 0u, 0u};
    CHECK(bm_bem_eval_params_check(&ep) == BM_OK, "valid eval params");
    ep.n_targets = 0u;
    CHECK(bm_bem_eval_params_check(&ep) == BM_ERR_ARG, "m = 0");
    ep.n_targets = BM_BEM_MAX_TARGETS + 1u;
    CHECK(bm_bem_eval_params_check(&ep) == BM_ERR_RANGE, "m too large");
    ep.n_targets = 4u; ep.flags = BM_BEM_FLAG_FAR_FIELD;
    CHECK(bm_bem_eval_params_check(&ep) == BM_ERR_ARG, "far field Laplace");
    ep.kernel = BM_BEM_HELMHOLTZ; ep.wavenumber = 1.0f;
    ep.flags = BM_BEM_FLAG_FIELD;
    CHECK(bm_bem_eval_params_check(&ep) == BM_ERR_ARG, "field Helmholtz");

    bm_bem_assemble_params ap = {n, BM_BEM_LAPLACE, 0.0f, 0.0f, 0.0f, 0u, 1u};
    CHECK(bm_bem_assemble_params_check(&ap) == BM_ERR_ARG, "assemble flags");

    // Pointer, alias, and data checks with NONFINITE > RANGE priority.
    bm_bem_info info;
    CHECK(bm_cpu_bem_matvec_f32(NULL, x, y, &mp, &info) == BM_ERR_ARG, "NULL");
    CHECK(bm_cpu_bem_matvec_f32(m.p, x, x, &mp, NULL) == BM_ERR_ARG, "alias");
    ap.flags = 0u;
    CHECK(bm_cpu_bem_assemble_f32(m.p, NULL, NULL, &ap, NULL) == BM_ERR_ARG,
          "no assembly output");
    float *bad = xmalloc(sizeof(float) * 9u * n);
    memcpy(bad, m.p, sizeof(float) * 9u * n);
    bad[9u * 3u + 4u] = NAN;
    CHECK(bm_cpu_bem_matvec_f32(bad, x, y, &mp, NULL) == BM_ERR_NONFINITE,
          "NaN vertex");
    memcpy(bad, m.p, sizeof(float) * 9u * n);
    bad[9u * 5u] = 2.0e15f;
    CHECK(bm_cpu_bem_matvec_f32(bad, x, y, &mp, NULL) == BM_ERR_RANGE,
          "vertex out of range");
    bad[9u * 7u + 2u] = INFINITY;
    CHECK(bm_cpu_bem_matvec_f32(bad, x, y, &mp, NULL) == BM_ERR_NONFINITE,
          "Inf beats out-of-range vertex");
    memcpy(bad, m.p, sizeof(float) * 9u * n);
    memcpy(bad + 9u * 2u + 3u, bad + 9u * 2u, sizeof(float) * 3u);
    CHECK(bm_cpu_bem_matvec_f32(bad, x, y, &mp, NULL) == BM_ERR_RANGE,
          "degenerate panel");
    x[3] = NAN;
    CHECK(bm_cpu_bem_matvec_f32(bad, x, y, &mp, NULL) == BM_ERR_NONFINITE,
          "NaN density beats degenerate panel");
    x[3] = 3.0e38f;
    bm_bem_matvec_params big = mp;
    big.alpha[0] = 100.0f;
    CHECK(bm_cpu_bem_matvec_f32(m.p, x, y, &big, NULL) == BM_ERR_RANGE,
          "overflow from finite inputs");
    x[3] = 1.0f;

    float tg[6] = {0.0f, 0.0f, 3.0f, 0.0f, 0.0f, 0.0f};
    bm_bem_eval_params ff = {n, 2u, BM_BEM_HELMHOLTZ, 1.0f, {1, 0}, {0, 0},
                             0.0f, 0.0f, 0u, BM_BEM_FLAG_FAR_FIELD};
    CHECK(bm_cpu_bem_eval_field_f32(m.p, x, NULL, tg, y, NULL, &ff, NULL) ==
              BM_ERR_RANGE,
          "zero far-field direction");
    bm_bem_eval_params ev = {n, 2u, BM_BEM_LAPLACE, 0.0f, {1, 0}, {1, 0},
                             0.0f, 0.0f, 0u, 0u};
    tg[5] = 1.0f;
    CHECK(bm_cpu_bem_eval_field_f32(m.p, x, NULL, tg, y, NULL, &ev, NULL) ==
              BM_ERR_ARG,
          "missing mu with gamma != 0");
    free(bad);
    free(x);
    free(y);
    mesh_free(&m);
}

typedef struct edge_key {
    uint32_t a[3], b[3];
} edge_key;

static int edge_cmp(const void *pa, const void *pb)
{
    return memcmp(pa, pb, sizeof(edge_key));
}

// Every directed edge a -> b appears once and its reverse b -> a once, with
// bit-identical vertices: the mesh is watertight and consistently oriented.
static int mesh_closed(const mesh *m)
{
    const size_t ne = (size_t)m->n * 3u;
    edge_key *e = xmalloc(sizeof(edge_key) * ne);
    for (uint32_t j = 0u; j < m->n; j++) {
        for (int k = 0; k < 3; k++) {
            memcpy(e[3u * j + k].a, m->p + 9u * j + 3 * k, 12u);
            memcpy(e[3u * j + k].b, m->p + 9u * j + 3 * ((k + 1) % 3), 12u);
        }
    }
    qsort(e, ne, sizeof(edge_key), edge_cmp);
    int ok = 1;
    for (size_t i = 0u; i < ne && ok; i++) {
        if (i + 1u < ne && edge_cmp(&e[i], &e[i + 1u]) == 0) ok = 0;
        edge_key r;
        memcpy(r.a, e[i].b, 12u);
        memcpy(r.b, e[i].a, 12u);
        if (bsearch(&r, e, ne, sizeof(edge_key), edge_cmp) == NULL) ok = 0;
    }
    free(e);
    return ok;
}

static void test_mesh(void)
{
    CHECK(bm_bem_icosphere_count(0) == 20u, "level 0 count");
    CHECK(bm_bem_icosphere_count(8) == 1310720u, "level 8 count");
    CHECK(bm_bem_icosphere_count(9) == 0u, "level 9 count");
    CHECK(bm_bem_gen_icosphere_f32(NULL, 1, 1.0f) == BM_ERR_ARG, "NULL out");
    float tiny[9 * 20];
    CHECK(bm_bem_gen_torus_f32(tiny, 2u, 5u, 2.0f, 1.0f) != BM_OK, "n_u < 3");
    CHECK(bm_bem_gen_torus_f32(tiny, 4u, 4u, 1.0f, 2.0f) != BM_OK, "r > R");
    for (uint32_t level = 0u; level <= 4u; level++) {
        mesh m = mesh_ico(level, 2.0f);
        double vol = 0.0, va[3] = {0, 0, 0}, ar = 0.0;
        for (uint32_t j = 0u; j < m.n; j++) {
            vol += m.area[j] * rdot(m.c + 3u * j, m.nrm + 3u * j) / 3.0;
            for (int a = 0; a < 3; a++) va[a] += m.area[j] * m.nrm[3u * j + a];
            ar += m.area[j];
        }
        CHECK(mesh_closed(&m), "icosphere level %u not closed", level);
        CHECK(vol > 0.0, "icosphere level %u inward", level);
        CHECK(sqrt(rdot(va, va)) < 1e-5 * ar, "vector area %u", level);
        if (level == 4u) {
            const double exact = 4.0 / 3.0 * TEST_PI * 8.0;
            CHECK(fabs(vol / exact - 1.0) < 5e-3, "volume %.6f", vol / exact);
        }
        mesh_free(&m);
    }
    mesh t = mesh_torus(48u, 24u, 2.0f, 0.75f);
    double vol = 0.0;
    for (uint32_t j = 0u; j < t.n; j++) {
        vol += t.area[j] * rdot(t.c + 3u * j, t.nrm + 3u * j) / 3.0;
    }
    // The vertices lie on the smooth torus, so the volume falls short by the
    // area factors of the inscribed 24-gon and 48-gon.
    const double exact = 2.0 * TEST_PI * TEST_PI * 2.0 * 0.75 * 0.75;
    const double inscribed = 24.0 / (2.0 * TEST_PI) * sin(2.0 * TEST_PI / 24.0) *
                             48.0 / (2.0 * TEST_PI) * sin(2.0 * TEST_PI / 48.0);
    CHECK(t.n == 2u * 48u * 24u, "torus count");
    CHECK(mesh_closed(&t), "torus not closed");
    CHECK(fabs(vol / exact - inscribed) < 1e-3, "torus volume %.5f, inscribed %.5f",
          vol / exact, inscribed);
    mesh_free(&t);
}

static void check_assembly(const mesh *m, double k, float near_ratio,
                           float far_ratio, const char *tag)
{
    const uint32_t n = m->n;
    const int helm = k > 0.0;
    const size_t cnt = (size_t)n * n;
    float *s = xmalloc(sizeof(float) * cnt * (helm ? 2u : 1u));
    float *d = xmalloc(sizeof(float) * cnt * (helm ? 2u : 1u));
    zd *sr = xmalloc(sizeof(zd) * cnt), *dr = xmalloc(sizeof(zd) * cnt);
    const bm_bem_assemble_params ap = {n, helm ? BM_BEM_HELMHOLTZ : BM_BEM_LAPLACE,
                                       (float)k, near_ratio, far_ratio, 0u, 0u};
    bm_bem_info info;
    bm_status st = bm_cpu_bem_assemble_f32(m->p, s, d, &ap, &info);
    CHECK(st == BM_OK, "%s assemble status %d", tag, st);
    rpan *rp = rpan_build(m, near_ratio == 0.0f ? 3.0 : near_ratio,
                          far_ratio == 0.0f ? 10.0 : far_ratio);
    ref_dense(rp, n, k, sr, dr);
    const double es = rel_fz(s, sr, cnt, helm), ed = rel_fz(d, dr, cnt, helm);
    printf("  assemble %-22s n=%5u S rel_l2 %.3e D rel_l2 %.3e\n", tag, n, es,
           ed);
    CHECK(es < 1e-5 && ed < 1e-5, "%s vs double S %.3e D %.3e", tag, es, ed);
    CHECK(info.cpu_items == n && info.output_norm > 0.0, "%s info", tag);
    free(rp);
    free(s);
    free(d);
    free(sr);
    free(dr);
}

static void test_assembly_double(void)
{
    mesh m = mesh_ico(2, 1.0f);
    check_assembly(&m, 0.0, 0.0f, 0.0f, "laplace ico2");
    check_assembly(&m, 2.0, 0.0f, 0.0f, "helmholtz k=2 ico2");
    check_assembly(&m, 0.0, 2.0f, 6.0f, "laplace ratios 2/6");
    check_assembly(&m, 6.0, 1.5f, 4.0f, "helmholtz k=6 r 1.5/4");
    mesh_free(&m);
    mesh t = mesh_torus(16u, 10u, 1.5f, 0.5f);
    check_assembly(&t, 1.5, 0.0f, 0.0f, "helmholtz torus");
    mesh_free(&t);
}

static void test_identities(void)
{
    // Solid angle on closed surfaces, symmetric tier of Laplace S.
    for (int shape = 0; shape < 2; shape++) {
        mesh m = shape == 0 ? mesh_ico(3, 1.0f) : mesh_torus(40u, 16u, 1.5f, 0.5f);
        const uint32_t n = m.n;
        float *s = xmalloc(sizeof(float) * n * n);
        float *d = xmalloc(sizeof(float) * n * n);
        const bm_bem_assemble_params ap = {n, BM_BEM_LAPLACE, 0, 0, 0, 0, 0};
        CHECK(bm_cpu_bem_assemble_f32(m.p, s, d, &ap, NULL) == BM_OK, "asm");
        double worst = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            double acc = 0.0;
            for (uint32_t j = 0u; j < n; j++) acc += d[(size_t)i * n + j];
            worst = fmax(worst, fabs(acc + 0.5));
        }
        rpan *rp = rpan_build(&m, 3.0, 10.0);
        double all = 0.0, alln = 0.0, mid_max = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = i + 1u; j < n; j++) {
                const double a = s[(size_t)i * n + j] * m.area[i];
                const double b = s[(size_t)j * n + i] * m.area[j];
                all += 2.0 * (a - b) * (a - b);
                alln += a * a + b * b;
                if (ref_tier(&rp[j], rp[i].c) == RT_FAR &&
                    ref_tier(&rp[i], rp[j].c) == RT_FAR) {
                    mid_max = fmax(mid_max, fabs(a - b) / fabs(a));
                }
            }
        }
        const char *tag = shape == 0 ? "ico3" : "torus";
        printf("  identity %-5s n=%5u max|sum_j D_ij + 1/2| %.3e  "
               "S A asymmetry: midpoint pairs max %.3e, all pairs %.3e\n",
               tag, n, worst, mid_max, sqrt(all / alln));
        CHECK(worst < 1e-4, "%s solid angle %.3e", tag, worst);
        CHECK(mid_max < 1e-6, "%s midpoint symmetry %.3e", tag, mid_max);
        CHECK(sqrt(all / alln) < 1.5e-2, "%s symmetry %.3e", tag,
              sqrt(all / alln));
        free(rp);
        free(s);
        free(d);
        mesh_free(&m);
    }
    // Interior Green identity 1/2 phi + D phi = S dphi/dn for harmonic phi.
    double prev[4] = {0, 0, 0, 0};
    for (uint32_t level = 2u; level <= 4u; level++) {
        mesh m = mesh_ico(level, 1.0f);
        const uint32_t n = m.n;
        float *phi = xmalloc(4u * n), *dphi = xmalloc(4u * n);
        float *lhs = xmalloc(4u * n), *rhs = xmalloc(4u * n);
        for (int f = 0; f < 4; f++) {
            for (uint32_t j = 0u; j < n; j++) {
                const double *c = m.c + 3u * j, *nn = m.nrm + 3u * j;
                const double x = c[0], y = c[1], z = c[2];
                double g[3] = {0, 0, 0}, p = 1.0;
                if (f == 1) {
                    p = x;
                    g[0] = 1.0;
                } else if (f == 2) {
                    p = x * x - y * y;
                    g[0] = 2 * x;
                    g[1] = -2 * y;
                } else if (f == 3) {
                    p = x * x + y * y - 2 * z * z;
                    g[0] = 2 * x;
                    g[1] = 2 * y;
                    g[2] = -4 * z;
                }
                phi[j] = (float)p;
                dphi[j] = (float)rdot(g, nn);
            }
            const bm_bem_matvec_params a = {n, BM_BEM_LAPLACE, 0, {0.5f, 0},
                                            {0, 0}, {1, 0}, 0, 0, 0, 0};
            const bm_bem_matvec_params b = {n, BM_BEM_LAPLACE, 0, {0, 0},
                                            {1, 0}, {0, 0}, 0, 0, 0, 0};
            CHECK(bm_cpu_bem_matvec_f32(m.p, phi, lhs, &a, NULL) == BM_OK, "mv");
            CHECK(bm_cpu_bem_matvec_f32(m.p, dphi, rhs, &b, NULL) == BM_OK, "mv");
            double e = 0.0, r = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                e += ((double)lhs[i] - rhs[i]) * ((double)lhs[i] - rhs[i]);
                r += (double)phi[i] * phi[i];
            }
            e = sqrt(e / r);
            printf("  green level %u phi%d rel %.3e\n", level, f, e);
            if (f == 0) {
                CHECK(e < 1e-4, "green phi0 level %u %.3e", level, e);
            } else if (level > 2u) {
                CHECK(prev[f] / e > 3.3, "green phi%d O(h^2) rate %.2f", f,
                      prev[f] / e);
            }
            if (level == 4u && f > 0) {
                CHECK(e < 1e-3, "green phi%d level 4 %.3e", f, e);
            }
            prev[f] = e;
        }
        free(phi);
        free(dphi);
        free(lhs);
        free(rhs);
        mesh_free(&m);
    }
}

static void test_matvec(void)
{
    mesh m = mesh_ico(2, 1.0f);
    const uint32_t n = m.n;
    rpan *rp = rpan_build(&m, 3.0, 10.0);
    for (int helm = 0; helm <= 1; helm++) {
        const double k = helm ? 3.0 : 0.0;
        const size_t cnt = (size_t)n * n;
        zd *sr = xmalloc(sizeof(zd) * cnt), *dr = xmalloc(sizeof(zd) * cnt);
        ref_dense(rp, n, k, sr, dr);
        float *x = xmalloc(8u * n), *x2 = xmalloc(8u * n), *y = xmalloc(8u * n);
        float *y1 = xmalloc(8u * n), *y2 = xmalloc(8u * n), *y3 = xmalloc(8u * n);
        make_density(&m, helm, 0, x);
        make_density(&m, helm, 1, x2);
        // Burton-Miller combined field: 1/2 I + D - i eta S, eta = k.
        const bm_bem_matvec_params mp = {
            n, helm ? BM_BEM_HELMHOLTZ : BM_BEM_LAPLACE, (float)k, {0.5f, 0},
            {helm ? 0.0f : 1.0f, helm ? -(float)k : 0.0f}, {1.0f, 0}, 0, 0, 0, 0};
        bm_bem_info info;
        CHECK(bm_cpu_bem_matvec_f32(m.p, x, y, &mp, &info) == BM_OK, "mv");
        zd *xz = xmalloc(sizeof(zd) * n), *yz = xmalloc(sizeof(zd) * n);
        to_zd(x, helm, n, xz);
        ref_apply(sr, dr, n, 0.5, helm ? -I * k : 1.0, 1.0, xz, yz);
        const double e_ref = rel_fz(y, yz, n, helm);
        // Against the float assembled matrices times x, summed in double.
        float *s = xmalloc(sizeof(float) * cnt * 2u);
        float *d = xmalloc(sizeof(float) * cnt * 2u);
        const bm_bem_assemble_params ap = {n, mp.kernel, (float)k, 0, 0, 0, 0};
        CHECK(bm_cpu_bem_assemble_f32(m.p, s, d, &ap, NULL) == BM_OK, "asm");
        for (uint32_t i = 0u; i < n; i++) {
            zd acc = 0.5 * xz[i];
            for (uint32_t j = 0u; j < n; j++) {
                const zd sv = load_z(s, helm, (size_t)i * n + j);
                const zd dv = load_z(d, helm, (size_t)i * n + j);
                acc += ((helm ? -I * k : 1.0) * sv + dv) * xz[j];
            }
            yz[i] = acc;
        }
        const double e_asm = rel_fz(y, yz, n, helm);
        // Linearity: A(2 x - 3 x2) = 2 A x - 3 A x2.
        for (uint32_t i = 0u; i < (helm ? 2u : 1u) * n; i++) {
            y1[i] = 2.0f * x[i] - 3.0f * x2[i];
        }
        CHECK(bm_cpu_bem_matvec_f32(m.p, y1, y2, &mp, NULL) == BM_OK, "mv");
        CHECK(bm_cpu_bem_matvec_f32(m.p, x2, y3, &mp, NULL) == BM_OK, "mv");
        for (uint32_t i = 0u; i < (helm ? 2u : 1u) * n; i++) {
            y1[i] = 2.0f * y[i] - 3.0f * y3[i];
        }
        const double e_lin = rel_ff(y2, y1, (helm ? 2u : 1u) * n);
        bm_bem_matvec_params one = mp;
        one.threads = 1u;
        CHECK(bm_cpu_bem_matvec_f32(m.p, x, y3, &one, NULL) == BM_OK, "mv");
        const int same = bits_equal(y, y3, (helm ? 2u : 1u) * n);
        printf("  matvec %s n=%u vs double %.3e vs assembled*x %.3e linearity "
               "%.3e 1-thread bitwise %s\n",
               helm ? "burton-miller k=3" : "laplace S+D     ", n, e_ref, e_asm,
               e_lin, same ? "yes" : "no");
        CHECK(e_ref < 1e-5, "matvec vs double %.3e", e_ref);
        CHECK(e_asm < 1e-6, "matvec vs assembled %.3e", e_asm);
        CHECK(e_lin < 1e-5, "linearity %.3e", e_lin);
        CHECK(same, "thread count changes matvec bits");
        double rms, peak;
        host_stats(y, n, helm, &rms, &peak);
        CHECK(fabs(info.output_norm - rms) <= 1e-9 * rms &&
                  fabs(info.output_peak - peak) <= 1e-9 * peak,
              "info stats");
        free(sr);
        free(dr);
        free(x);
        free(x2);
        free(y);
        free(y1);
        free(y2);
        free(y3);
        free(xz);
        free(yz);
        free(s);
        free(d);
    }
    free(rp);
    mesh_free(&m);
}

static void test_fmm(void)
{
    const float thetas[4] = {0.8f, 0.5f, 0.35f, 0.2f};
    for (int c = 0; c < 3; c++) {
        mesh m = c == 2 ? mesh_torus(128u, 64u, 1.5f, 0.5f) : mesh_ico(4, 1.0f);
        const int helm = c == 1;
        const uint32_t n = m.n, e = helm ? 2u : 1u;
        const float k = helm ? 3.0f : 0.0f;
        float *x = xmalloc(8u * n), *yd = xmalloc(8u * n), *y = xmalloc(8u * n);
        float *y2 = xmalloc(8u * n);
        make_density(&m, helm, 0, x);
        const bm_bem_kernel kern = helm ? BM_BEM_HELMHOLTZ : BM_BEM_LAPLACE;
        const bm_bem_matvec_params mp = {n, kern, k, {0.5f, 0}, {1, 0}, {1, 0},
                                         0, 0, 0, 0};
        CHECK(bm_cpu_bem_matvec_f32(m.p, x, yd, &mp, NULL) == BM_OK, "mv");
        double prev = INFINITY;
        printf("  fmm %-12s n=%u:", c == 0 ? "laplace ico4" : c == 1 ? "helm k=3" : "laplace torus", n);
        for (int t = 0; t < 4; t++) {
            const bm_bem_fmm_params fp = {n, kern, k, {0.5f, 0}, {1, 0}, {1, 0},
                                          0, 0, thetas[t], 0u, 0u, 0u};
            bm_bem_info info;
            CHECK(bm_cpu_bem_fmm_f32(m.p, x, y, &fp, &info) == BM_OK, "fmm");
            const double err = rel_ff(y, yd, e * n);
            printf(" theta %.2f %.2e (%.0f direct, %.0f exp)", thetas[t], err,
                   info.mean_direct_pairs, info.mean_expansions);
            CHECK(err <= prev, "fmm not monotone at theta %.2f", thetas[t]);
            if (thetas[t] == 0.5f) CHECK(err < 1e-3, "theta 0.5 %.3e", err);
            if (thetas[t] == 0.35f) CHECK(err < 2e-4, "theta 0.35 %.3e", err);
            CHECK(info.tree_leaves > 0u && info.tree_levels > 0u, "tree info");
            prev = err;
            if (t == 1) {
                bm_bem_fmm_params one = fp;
                one.threads = 1u;
                CHECK(bm_cpu_bem_fmm_f32(m.p, x, y2, &one, NULL) == BM_OK, "fmm");
                CHECK(bits_equal(y, y2, e * n), "fmm 1 vs all threads bits");
                CHECK(bm_cpu_bem_fmm_f32(m.p, x, y2, &fp, NULL) == BM_OK, "fmm");
                CHECK(bits_equal(y, y2, e * n), "fmm repeat bits");
                for (uint32_t leaf = 8u; leaf <= 64u; leaf *= 8u) {
                    bm_bem_fmm_params lf = fp;
                    lf.leaf_size = leaf;
                    CHECK(bm_cpu_bem_fmm_f32(m.p, x, y2, &lf, NULL) == BM_OK, "fmm");
                    const double el = rel_ff(y2, yd, e * n);
                    CHECK(el < 1e-3, "leaf %u err %.3e", leaf, el);
                }
            }
        }
        printf("\n");
        free(x);
        free(yd);
        free(y);
        free(y2);
        mesh_free(&m);
    }
}

static double charge(const mesh *m, const float *sigma)
{
    double q = 0.0;
    for (uint32_t j = 0u; j < m->n; j++) q += m->area[j] * sigma[j];
    return q;
}

static void test_solve(void)
{
    // Float GMRES against double GMRES on the same discrete operator.
    mesh m = mesh_ico(2, 1.0f);
    const uint32_t n = m.n;
    rpan *rp = rpan_build(&m, 3.0, 10.0);
    for (int helm = 0; helm <= 1; helm++) {
        const double k = helm ? TEST_PI : 0.0;
        zd *sr = xmalloc(sizeof(zd) * n * n), *dr = xmalloc(sizeof(zd) * n * n);
        ref_dense(rp, n, k, sr, dr);
        float *b = xmalloc(8u * n), *x = xmalloc(8u * n);
        zd *bz = xmalloc(sizeof(zd) * n), *xz = xmalloc(sizeof(zd) * n);
        for (uint32_t i = 0u; i < n; i++) {
            if (helm) {
                const zd ui = cexp(I * k * m.c[3u * i + 2u]);
                b[2u * i] = (float)creal(-ui);
                b[2u * i + 1u] = (float)cimag(-ui);
            } else {
                b[i] = 1.0f;
            }
        }
        to_zd(b, helm, n, bz);
        const zd alpha = helm ? 0.5 : 0.0, beta = helm ? -I * k : 1.0,
                 gamma = helm ? 1.0 : 0.0;
        const uint32_t it_ref = ref_gmres(sr, dr, n, alpha, beta, gamma, bz, xz,
                                          1e-13);
        const bm_bem_solve_params sp = {
            n, helm ? BM_BEM_HELMHOLTZ : BM_BEM_LAPLACE, (float)k,
            {(float)creal(alpha), 0}, {(float)creal(beta), (float)cimag(beta)},
            {(float)creal(gamma), 0}, 0, 0, 0u, 300u, 1e-6f, 0u, 0u};
        bm_bem_info info;
        bm_status st = bm_cpu_bem_solve_f32(m.p, b, x, &sp, &info);
        const double err = rel_fz(x, xz, n, helm);
        printf("  solve %-24s n=%u double GMRES %u iters, float %u iters "
               "(converged %u, rel res %.2e) rel_l2 %.3e\n",
               helm ? "burton-miller ka=pi" : "laplace S sigma = 1", n, it_ref,
               info.iters_used, info.converged, info.final_rel_res, err);
        CHECK(st == BM_OK && info.converged == 1u, "solve status %d", st);
        CHECK(err < 1e-4, "solve vs double GMRES %.3e", err);
        bm_bem_solve_params fx = sp;
        fx.flags = BM_BEM_FLAG_FIXED_ITERS;
        fx.max_iters = 7u;
        fx.restart = 3u;
        CHECK(bm_cpu_bem_solve_f32(m.p, b, x, &fx, &info) == BM_OK, "fixed");
        CHECK(info.iters_used == 7u && info.restarts >= 2u,
              "fixed iters %u restarts %u", info.iters_used, info.restarts);
        fx = sp;
        fx.flags = BM_BEM_FLAG_NO_PRECOND;
        CHECK(bm_cpu_bem_solve_f32(m.p, b, x, &fx, &info) == BM_OK, "noprec");
        CHECK(rel_fz(x, xz, n, helm) < 1e-4, "no-precond vs double");
        free(sr);
        free(dr);
        free(b);
        free(x);
        free(bz);
        free(xz);
    }
    free(rp);
    mesh_free(&m);

    // Capacitance C = 4 pi R for spheres of radius 1 and 2 under mesh refinement.
    double prev = 1.0;
    for (uint32_t level = 2u; level <= 4u; level++) {
        for (int ri = 0; ri < 2; ri++) {
            const float radius = ri ? 2.0f : 1.0f;
            mesh s = mesh_ico(level, radius);
            float *b = xmalloc(4u * s.n), *sig = xmalloc(4u * s.n);
            for (uint32_t i = 0u; i < s.n; i++) b[i] = 1.0f;
            const bm_bem_solve_params sp = {s.n, BM_BEM_LAPLACE, 0, {0, 0},
                                            {1, 0}, {0, 0}, 0, 0, 0u, 300u,
                                            1e-6f, 0u, 0u};
            bm_bem_info info;
            CHECK(bm_cpu_bem_solve_f32(s.p, b, sig, &sp, &info) == BM_OK, "cap");
            const double c = charge(&s, sig) / (4.0 * TEST_PI * radius);
            printf("  capacitance level %u R=%.0f n=%u C/(4 pi R) = %.6f "
                   "(%u iters)\n",
                   level, radius, s.n, c, info.iters_used);
            if (ri == 0) {
                CHECK(fabs(c - 1.0) < prev, "capacitance not converging");
                prev = fabs(c - 1.0);
            }
            if (level >= 3u) CHECK(fabs(c - 1.0) < 1e-2, "C %.6f", c);
            free(b);
            free(sig);
            mesh_free(&s);
        }
    }
    // Unhappy breakdown (zero operator, nonzero b): must not report converged.
    {
        mesh z = mesh_ico(1, 1.0f);
        float *b = xmalloc(4u * z.n), *x = xmalloc(4u * z.n);
        for (uint32_t i = 0u; i < z.n; i++) b[i] = 1.0f;
        const bm_bem_solve_params zp = {z.n, BM_BEM_LAPLACE, 0, {0, 0}, {0, 0},
                                        {0, 0}, 0, 0, 0u, 10u, 1e-6f, 0u, 0u};
        bm_bem_info zi;
        CHECK(bm_cpu_bem_solve_f32(z.p, b, x, &zp, &zi) == BM_OK, "zero-op");
        CHECK(zi.converged == 0u && fabs(zi.final_rel_res - 1.0) < 1e-6,
              "zero-op conv %u res %.3e", zi.converged, zi.final_rel_res);
        free(b);
        free(x);
        mesh_free(&z);
    }
}

// Soft sphere: combined field 1/2 mu + D mu - i k S mu = -u_inc, then
// f = far(beta = -i k on mu, gamma = 1 on mu). Rigid sphere: direct
// (1/2 I - D) u_s = S du_inc/dn, then f = far(S du_inc/dn + D u_s).
static void mie_case(const mesh *m, double ka, int rigid, int use_gpu,
                     bm_gpu_bem *ctx, double *err_out, double *opt_out)
{
    const uint32_t n = m->n;
    float *b = xmalloc(8u * n), *mu = xmalloc(8u * n), *dn = xmalloc(8u * n);
    for (uint32_t i = 0u; i < n; i++) {
        const double *c = m->c + 3u * i;
        const zd ui = cexp(I * ka * c[2]);
        const zd dui = I * ka * m->nrm[3u * i + 2u] * ui;
        b[2u * i] = (float)creal(-ui);
        b[2u * i + 1u] = (float)cimag(-ui);
        dn[2u * i] = (float)creal(dui);
        dn[2u * i + 1u] = (float)cimag(dui);
    }
    const float k = (float)ka;
    bm_bem_solve_params sp = {n, BM_BEM_HELMHOLTZ, k, {0.5f, 0}, {0, -k},
                              {1, 0}, 0, 0, 30u, 400u, 1e-6f, 0u, 0u};
    if (rigid) {
        const bm_bem_matvec_params mp = {n, BM_BEM_HELMHOLTZ, k, {0, 0}, {1, 0},
                                         {0, 0}, 0, 0, 0, 0};
        CHECK(bm_cpu_bem_matvec_f32(m->p, dn, b, &mp, NULL) == BM_OK, "rhs");
        sp.beta[1] = 0.0f;
        sp.gamma[0] = -1.0f;
    }
    enum { ND = 91 };
    float dirs[3 * ND], ff[2 * ND];
    for (int d = 0; d < ND; d++) {
        const double th = TEST_PI * d / (ND - 1);
        dirs[3 * d] = (float)sin(th);
        dirs[3 * d + 1] = 0.0f;
        dirs[3 * d + 2] = (float)cos(th);
    }
    bm_bem_eval_params ep = {n, ND, BM_BEM_HELMHOLTZ, k, {0, -k}, {1, 0}, 0,
                             0, 0u, BM_BEM_FLAG_FAR_FIELD};
    if (rigid) ep.beta[1] = 0.0f, ep.beta[0] = 1.0f;
    bm_status st, st2;
    if (!use_gpu) {
        st = bm_cpu_bem_solve_f32(m->p, b, mu, &sp, NULL);
        st2 = bm_cpu_bem_eval_field_f32(m->p, rigid ? dn : mu, mu, dirs, ff,
                                        NULL, &ep, NULL);
    } else {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            id<MTLBuffer> pb = [dev newBufferWithBytes:m->p length:36u * n
                                               options:MTLResourceStorageModeShared];
            id<MTLBuffer> bb = [dev newBufferWithBytes:b length:8u * n
                                               options:MTLResourceStorageModeShared];
            id<MTLBuffer> db = [dev newBufferWithBytes:dn length:8u * n
                                               options:MTLResourceStorageModeShared];
            id<MTLBuffer> xb = [dev newBufferWithLength:8u * n
                                                options:MTLResourceStorageModeShared];
            id<MTLBuffer> tb = [dev newBufferWithBytes:dirs length:sizeof dirs
                                               options:MTLResourceStorageModeShared];
            id<MTLBuffer> fb = [dev newBufferWithLength:sizeof ff
                                                options:MTLResourceStorageModeShared];
            st = bm_gpu_bem_solve_f32(ctx, (__bridge void *)pb, (__bridge void *)bb,
                                      (__bridge void *)xb, &sp, NULL);
            st2 = bm_gpu_bem_eval_field_f32(
                ctx, (__bridge void *)pb,
                rigid ? (__bridge void *)db : (__bridge void *)xb,
                (__bridge void *)xb, (__bridge void *)tb, (__bridge void *)fb,
                NULL, &ep, NULL);
            memcpy(ff, fb.contents, sizeof ff);
        }
    }
    CHECK(st == BM_OK && st2 == BM_OK, "mie status %d %d", st, st2);
    double e2 = 0.0, r2 = 0.0, integ = 0.0;
    for (int d = 0; d < ND; d++) {
        const double th = TEST_PI * d / (ND - 1);
        const zd fm = mie_far(ka, cos(th), rigid);
        const zd fb = ff[2 * d] + I * ff[2 * d + 1];
        e2 += cabs(fb - fm) * cabs(fb - fm);
        r2 += cabs(fm) * cabs(fm);
        // Simpson weights over theta, azimuthal symmetry.
        const double w = (d == 0 || d == ND - 1) ? 1.0 : (d % 2 ? 4.0 : 2.0);
        integ += w * cabs(fb) * cabs(fb) * sin(th);
    }
    integ *= 2.0 * TEST_PI * (TEST_PI / (ND - 1)) / 3.0;
    const double ext = 4.0 * TEST_PI / ka * ff[1];
    *err_out = sqrt(e2 / r2);
    *opt_out = fabs(ext - integ) / integ;
    free(b);
    free(mu);
    free(dn);
}

static void test_mie(void)
{
    mesh m = mesh_ico(4, 1.0f);
    const double soft[5] = {0.5, 1.0, 2.0, TEST_PI, 4.0};
    const double hard[4] = {0.5, 1.0, 2.0, 4.0};
    for (int rigid = 0; rigid <= 1; rigid++) {
        const int cnt = rigid ? 4 : 5;
        for (int i = 0; i < cnt; i++) {
            const double ka = rigid ? hard[i] : soft[i];
            double err, opt;
            mie_case(&m, ka, rigid, 0, NULL, &err, &opt);
            printf("  mie %s ka=%.4f far-field rel_l2 vs series %.3e, optical "
                   "theorem mismatch %.3e\n",
                   rigid ? "rigid" : "soft ", ka, err, opt);
            CHECK(err < 1e-2, "mie %s ka %.3f err %.3e", rigid ? "rigid" : "soft",
                  ka, err);
            CHECK(opt < 1e-2, "optical theorem ka %.3f %.3e", ka, opt);
        }
    }
    mesh_free(&m);
}

static void make_targets(uint32_t cnt, double rmin, double rmax, uint64_t seed,
                         float *t)
{
    uint64_t s = seed;
    for (uint32_t i = 0u; i < cnt; i++) {
        const double u = rng_u01(&s), v = rng_u01(&s);
        const double r = rmin + (rmax - rmin) * rng_u01(&s);
        const double th = acos(2.0 * u - 1.0), ph = 2.0 * TEST_PI * v;
        t[3u * i] = (float)(r * sin(th) * cos(ph));
        t[3u * i + 1u] = (float)(r * sin(th) * sin(ph));
        t[3u * i + 2u] = (float)(r * cos(th));
    }
}

// Reference value, field (frozen-tier central differences), and far field.
static void ref_eval(const mesh *m, const rpan *rp, const bm_bem_eval_params *ep,
                     const float *sigma, const float *mu, const float *tg,
                     zd *val, double *field)
{
    const uint32_t n = m->n;
    const int helm = ep->kernel == BM_BEM_HELMHOLTZ;
    const double k = ep->wavenumber;
    zd *sz = xmalloc(sizeof(zd) * n), *mz = xmalloc(sizeof(zd) * n);
    to_zd(sigma, helm, n, sz);
    to_zd(mu, helm, n, mz);
    const zd beta = ep->beta[0] + I * ep->beta[1];
    const zd gamma = ep->gamma[0] + I * ep->gamma[1];
    for (uint32_t i = 0u; i < ep->n_targets; i++) {
        const double x[3] = {tg[3u * i], tg[3u * i + 1u], tg[3u * i + 2u]};
        if ((ep->flags & BM_BEM_FLAG_FAR_FIELD) != 0u) {
            val[i] = ref_far(rp, n, k, x, beta, sz, gamma, mz);
            continue;
        }
        val[i] = ref_value_at(rp, n, k, x, x, beta, sz, gamma, mz);
        if (field != NULL) {
            const double h = 1e-5;
            for (int a = 0; a < 3; a++) {
                double xp[3] = {x[0], x[1], x[2]}, xm[3] = {x[0], x[1], x[2]};
                xp[a] += h;
                xm[a] -= h;
                const zd up = ref_value_at(rp, n, k, xp, x, beta, sz, gamma, mz);
                const zd um = ref_value_at(rp, n, k, xm, x, beta, sz, gamma, mz);
                field[3u * i + a] = -creal(up - um) / (2.0 * h);
            }
        }
    }
    free(sz);
    free(mz);
}

static void test_eval(void)
{
    mesh m = mesh_ico(2, 1.0f);
    const uint32_t n = m.n, cnt = 300u;
    rpan *rp = rpan_build(&m, 3.0, 10.0);
    float *tg = xmalloc(12u * cnt);
    make_targets(cnt, 1.05, 3.5, 147u, tg);
    for (int c = 0; c < 3; c++) {
        const int helm = c > 0;
        const uint32_t fl = c == 0 ? BM_BEM_FLAG_FIELD
                                   : (c == 2 ? BM_BEM_FLAG_FAR_FIELD : 0u);
        const bm_bem_eval_params ep = {
            n, cnt, helm ? BM_BEM_HELMHOLTZ : BM_BEM_LAPLACE, helm ? 2.5f : 0.0f,
            {1.0f, helm ? 0.5f : 0.0f}, {0.75f, helm ? -0.25f : 0.0f}, 0, 0, 0u, fl};
        float *sig = xmalloc(8u * n), *mu = xmalloc(8u * n);
        float *val = xmalloc(8u * cnt), *fld = xmalloc(12u * cnt);
        make_density(&m, helm, 0, sig);
        make_density(&m, helm, 1, mu);
        bm_bem_info info;
        bm_status st = bm_cpu_bem_eval_field_f32(m.p, sig, mu, tg, val,
                                                 c == 0 ? fld : NULL, &ep, &info);
        CHECK(st == BM_OK, "eval status %d", st);
        zd *vr = xmalloc(sizeof(zd) * cnt);
        double *fr = xmalloc(sizeof(double) * 3u * cnt);
        ref_eval(&m, rp, &ep, sig, mu, tg, vr, c == 0 ? fr : NULL);
        const double ev = rel_fz(val, vr, cnt, helm);
        double ef = 0.0;
        if (c == 0) {
            double e2 = 0.0, r2 = 0.0;
            for (uint32_t i = 0u; i < 3u * cnt; i++) {
                e2 += (fld[i] - fr[i]) * (fld[i] - fr[i]);
                r2 += fr[i] * fr[i];
            }
            ef = sqrt(e2 / r2);
        }
        printf("  eval %-16s m=%u value rel_l2 %.3e%s", 
               c == 0 ? "laplace+field" : c == 1 ? "helmholtz k=2.5" : "far field k=2.5",
               cnt, ev, c == 0 ? "" : "\n");
        if (c == 0) printf(" field rel_l2 %.3e\n", ef);
        CHECK(ev < 1e-5, "eval value vs double %.3e", ev);
        CHECK(ef < 1e-5, "eval field vs double %.3e", ef);
        free(sig);
        free(mu);
        free(val);
        free(fld);
        free(vr);
        free(fr);
    }
    free(tg);
    free(rp);
    mesh_free(&m);

    // Coulomb decay of a uniformly charged sphere, and of the capacitance
    // density, which holds the surface at potential 1.
    mesh s = mesh_ico(3, 1.0f);
    float *sig = xmalloc(4u * s.n), *b = xmalloc(4u * s.n), *cap = xmalloc(4u * s.n);
    for (uint32_t i = 0u; i < s.n; i++) sig[i] = b[i] = 1.0f;
    const bm_bem_solve_params sp = {s.n, BM_BEM_LAPLACE, 0, {0, 0}, {1, 0},
                                    {0, 0}, 0, 0, 0u, 300u, 1e-6f, 0u, 0u};
    CHECK(bm_cpu_bem_solve_f32(s.p, b, cap, &sp, NULL) == BM_OK, "cap solve");
    const double q = charge(&s, sig), qc = charge(&s, cap);
    enum { NR = 6 };
    const double radii[NR] = {2.0, 3.0, 4.0, 8.0, 32.0, 256.0};
    float tg2[3 * NR * 2], val[NR * 2], fld[3 * NR * 2], vc[NR * 2];
    for (int i = 0; i < 2 * NR; i++) {
        const double r = radii[i % NR];
        const double dir[3] = {i < NR ? 0.3 : -0.8, i < NR ? -0.5 : 0.1, 0.8};
        const double dl = sqrt(rdot(dir, dir));
        for (int a = 0; a < 3; a++) tg2[3 * i + a] = (float)(r * dir[a] / dl);
    }
    const bm_bem_eval_params ep = {s.n, 2 * NR, BM_BEM_LAPLACE, 0, {1, 0},
                                   {0, 0}, 0, 0, 0u, BM_BEM_FLAG_FIELD};
    CHECK(bm_cpu_bem_eval_field_f32(s.p, sig, NULL, tg2, val, fld, &ep, NULL) ==
              BM_OK,
          "coulomb eval");
    const bm_bem_eval_params ev = {s.n, 2 * NR, BM_BEM_LAPLACE, 0, {1, 0},
                                   {0, 0}, 0, 0, 0u, 0u};
    CHECK(bm_cpu_bem_eval_field_f32(s.p, cap, NULL, tg2, vc, NULL, &ev, NULL) ==
              BM_OK,
          "capacitance eval");
    double worst = 0.0, worst_e = 0.0, worst_t = 0.0, worst_c = 0.0;
    for (int i = 0; i < 2 * NR; i++) {
        const double r = radii[i % NR];
        const double x[3] = {tg2[3 * i], tg2[3 * i + 1], tg2[3 * i + 2]};
        const double rr = sqrt(rdot(x, x));
        const double er = (fld[3 * i] * x[0] + fld[3 * i + 1] * x[1] +
                           fld[3 * i + 2] * x[2]) / rr;
        const double e2 = fld[3 * i] * (double)fld[3 * i] +
                          fld[3 * i + 1] * (double)fld[3 * i + 1] +
                          fld[3 * i + 2] * (double)fld[3 * i + 2];
        const double et = sqrt(fmax(e2 - er * er, 0.0));
        worst = fmax(worst, fabs(val[i] * 4.0 * TEST_PI * rr / q - 1.0));
        worst_e = fmax(worst_e, fabs(er * 4.0 * TEST_PI * rr * rr / q - 1.0));
        worst_t = fmax(worst_t, et / fabs(er));
        worst_c = fmax(worst_c, fabs(vc[i] * 4.0 * TEST_PI * rr / qc - 1.0));
        (void)r;
    }
    printf("  coulomb r in [2, 256]: |4 pi r phi / Q - 1| %.2e, "
           "|4 pi r^2 E_r / Q - 1| %.2e, |E_t|/|E_r| %.2e, capacitance density "
           "%.2e, Q_cap/(4 pi) %.6f\n",
           worst, worst_e, worst_t, worst_c, qc / (4.0 * TEST_PI));
    CHECK(worst < 1e-4, "coulomb potential %.3e", worst);
    CHECK(worst_e < 1e-4, "coulomb field %.3e", worst_e);
    CHECK(worst_t < 1e-4, "coulomb tangential field %.3e", worst_t);
    CHECK(worst_c < 1e-4, "capacitance exterior decay %.3e", worst_c);
    free(sig);
    free(b);
    free(cap);
    mesh_free(&s);
}

typedef struct cpu_job {
    const mesh *m;
    int op;
    const float *x;
    float *y;
    const float *tg;
    bm_status st;
} cpu_job;

static void run_cpu_op(cpu_job *j, uint32_t threads)
{
    const uint32_t n = j->m->n;
    switch (j->op) {
    case 0: {
        const bm_bem_matvec_params p = {n, BM_BEM_HELMHOLTZ, 2.0f, {0.5f, 0},
                                        {0, -2.0f}, {1, 0}, 0, 0, threads, 0};
        j->st = bm_cpu_bem_matvec_f32(j->m->p, j->x, j->y, &p, NULL);
        break;
    }
    case 1: {
        const bm_bem_fmm_params p = {n, BM_BEM_LAPLACE, 0, {0.5f, 0}, {1, 0},
                                     {1, 0}, 0, 0, 0.5f, 0u, threads, 0u};
        j->st = bm_cpu_bem_fmm_f32(j->m->p, j->x, j->y, &p, NULL);
        break;
    }
    case 2: {
        const bm_bem_eval_params p = {n, 256u, BM_BEM_HELMHOLTZ, 2.0f, {1, 0},
                                      {1, 0}, 0, 0, threads, 0u};
        j->st = bm_cpu_bem_eval_field_f32(j->m->p, j->x, j->x, j->tg, j->y,
                                          NULL, &p, NULL);
        break;
    }
    default: {
        const bm_bem_solve_params p = {n, BM_BEM_HELMHOLTZ, 2.0f, {0.5f, 0},
                                       {0, -2.0f}, {1, 0}, 0, 0, 0u, 40u,
                                       1e-6f, threads, 0u};
        j->st = bm_cpu_bem_solve_f32(j->m->p, j->x, j->y, &p, NULL);
        break;
    }
    }
}

static void *cpu_worker(void *arg)
{
    cpu_job *j = arg;
    for (int r = 0; r < 3; r++) run_cpu_op(j, 2u);
    return NULL;
}

static void test_cpu_concurrent(void)
{
    mesh m = mesh_ico(3, 1.0f);
    const uint32_t n = m.n;
    float *x = xmalloc(8u * n), *tg = xmalloc(12u * 256u);
    make_density(&m, 1, 0, x);
    make_targets(256u, 1.2, 3.0, 7u, tg);
    cpu_job jobs[4], ref[4];
    pthread_t th[4];
    for (int i = 0; i < 4; i++) {
        ref[i] = (cpu_job){&m, i, x, xmalloc(8u * n), tg, BM_OK};
        run_cpu_op(&ref[i], 2u);
        jobs[i] = (cpu_job){&m, i, x, xmalloc(8u * n), tg, BM_OK};
        CHECK(pthread_create(&th[i], NULL, cpu_worker, &jobs[i]) == 0, "spawn");
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        const size_t cnt = i == 2 ? 512u : (i == 1 ? n : 2u * n);
        CHECK(jobs[i].st == BM_OK && ref[i].st == BM_OK, "op %d status", i);
        CHECK(bits_equal(jobs[i].y, ref[i].y, cnt), "op %d concurrent bits", i);
        free(jobs[i].y);
        free(ref[i].y);
    }
    printf("  4 concurrent CPU callers (matvec, fmm, eval, solve) bitwise "
           "match sequential\n");
    free(x);
    free(tg);
    mesh_free(&m);
}

// ---------------------------------------------------------------------------
// Metal GPU and whole-machine engine
// ---------------------------------------------------------------------------

static id<MTLBuffer> mk_sh(id<MTLDevice> dev, const void *src, size_t bytes)
{
    id<MTLBuffer> b = [dev newBufferWithLength:bytes
                                       options:MTLResourceStorageModeShared];
    if (src != NULL) {
        memcpy(b.contents, src, bytes);
    } else {
        memset(b.contents, 0, bytes);
    }
    return b;
}

static id<MTLBuffer> mk_priv(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             const void *src, size_t bytes)
{
    id<MTLBuffer> p = [dev newBufferWithLength:bytes
                                       options:MTLResourceStorageModePrivate];
    id<MTLBuffer> s = mk_sh(dev, src, bytes);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:s sourceOffset:0 toBuffer:p destinationOffset:0
                  size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return p;
}

static void read_buf(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLBuffer> b,
                     size_t off, void *dst, size_t bytes)
{
    if (b.storageMode != MTLStorageModePrivate) {
        memcpy(dst, (const uint8_t *)b.contents + off, bytes);
        return;
    }
    id<MTLBuffer> s = mk_sh(dev, NULL, bytes);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:b sourceOffset:off toBuffer:s destinationOffset:0
                  size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, s.contents, bytes);
}

#define BR(b) ((__bridge void *)(b))

static bm_gpu_bem *mk_ctx(id<MTLDevice> dev, id<MTLCommandQueue> q,
                          bm_bem_mode mode)
{
    bm_gpu_bem *ctx = NULL;
    char msg[256] = {0};
    bm_status st = bm_gpu_bem_create(BR(dev), BR(q), mode, &ctx, msg, sizeof msg);
    CHECK(st == BM_OK && ctx != NULL, "create mode %d: %d %s", mode, st, msg);
    return ctx;
}

static void test_gpu_lifecycle(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_bem *ctx = NULL;
    char msg[128];
    CHECK(bm_gpu_bem_create(NULL, NULL, BM_BEM_GPU, NULL, msg, sizeof msg) ==
              BM_ERR_ARG,
          "NULL out");
    CHECK(bm_gpu_bem_create(NULL, NULL, (bm_bem_mode)9, &ctx, msg, sizeof msg) ==
              BM_ERR_ARG,
          "bad mode");
    const bm_bem_mode modes[4] = {BM_BEM_AUTO, BM_BEM_GPU, BM_BEM_CPU,
                                  BM_BEM_HETERO};
    for (int i = 0; i < 4; i++) {
        ctx = NULL;
        bm_status st = bm_gpu_bem_create(i & 1 ? BR(dev) : NULL,
                                         i >= 2 ? BR(q) : NULL, modes[i], &ctx,
                                         msg, sizeof msg);
        CHECK(st == BM_OK && ctx != NULL, "create %d: %d", i, st);
        CHECK(bm_gpu_bem_set_split(ctx, NAN) == BM_ERR_ARG, "split NaN");
        CHECK(bm_gpu_bem_set_split(ctx, -0.1f) == BM_ERR_ARG, "split < 0");
        CHECK(bm_gpu_bem_set_split(ctx, 1.0f) == BM_ERR_ARG, "split 1");
        CHECK(bm_gpu_bem_set_split(ctx, 0.25f) == BM_OK, "split 0.25");
        CHECK(bm_gpu_bem_set_split(ctx, 0.0f) == BM_OK, "split adaptive");
        bm_gpu_bem_free(ctx);
    }
    CHECK(bm_gpu_bem_set_split(NULL, 0.5f) == BM_ERR_ARG, "NULL ctx split");
    bm_gpu_bem_free(NULL);
}

// One full set of inputs on a mesh, shared by the GPU tests.
typedef struct case_in {
    mesh m;
    int helm;
    float k;
    float *x;
    float *x2;
    uint32_t nt;
    float *tg;
} case_in;

static case_in case_make(uint32_t level, int helm, float k, uint32_t nt)
{
    case_in c;
    c.m = mesh_ico(level, 1.0f);
    c.helm = helm;
    c.k = k;
    c.x = xmalloc(8u * c.m.n);
    c.x2 = xmalloc(8u * c.m.n);
    make_density(&c.m, helm, 0, c.x);
    make_density(&c.m, helm, 1, c.x2);
    c.nt = nt;
    c.tg = xmalloc(12u * (nt > 0u ? nt : 1u));
    make_targets(nt, 1.05, 3.5, 147u + level, c.tg);
    return c;
}

static void case_free(case_in *c)
{
    mesh_free(&c->m);
    free(c->x);
    free(c->x2);
    free(c->tg);
}

static bm_bem_matvec_params case_mv(const case_in *c)
{
    const bm_bem_matvec_params p = {
        c->m.n, c->helm ? BM_BEM_HELMHOLTZ : BM_BEM_LAPLACE, c->k, {0.5f, 0},
        {c->helm ? 0.0f : 1.0f, c->helm ? -c->k : 0.0f}, {1.0f, 0}, 0, 0, 0, 0};
    return p;
}

static bm_bem_fmm_params case_fmm(const case_in *c, float theta)
{
    const bm_bem_fmm_params p = {
        c->m.n, c->helm ? BM_BEM_HELMHOLTZ : BM_BEM_LAPLACE, c->k, {0.5f, 0},
        {c->helm ? 0.0f : 1.0f, c->helm ? -c->k : 0.0f}, {1.0f, 0}, 0, 0, theta,
        0u, 0u, 0u};
    return p;
}

static bm_bem_eval_params case_eval(const case_in *c, uint32_t flags)
{
    const bm_bem_eval_params p = {
        c->m.n, c->nt, c->helm ? BM_BEM_HELMHOLTZ : BM_BEM_LAPLACE, c->k,
        {1.0f, c->helm ? 0.5f : 0.0f}, {0.75f, c->helm ? -0.25f : 0.0f}, 0, 0,
        0u, flags};
    return p;
}

static bm_bem_solve_params case_solve(const case_in *c)
{
    const bm_bem_solve_params p = {
        c->m.n, c->helm ? BM_BEM_HELMHOLTZ : BM_BEM_LAPLACE, c->k,
        {c->helm ? 0.5f : 0.0f, 0}, {1.0f * !c->helm, c->helm ? -c->k : 0.0f},
        {c->helm ? 1.0f : 0.0f, 0}, 0, 0, 0u, 300u, 1e-6f, 0u, 0u};
    return p;
}

static const char *mode_name(bm_bem_mode m)
{
    return m == BM_BEM_GPU ? "gpu" : m == BM_BEM_HETERO ? "hetero"
                                 : m == BM_BEM_CPU      ? "cpu"
                                                        : "auto";
}

static void test_gpu_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    const bm_bem_mode modes[3] = {BM_BEM_GPU, BM_BEM_HETERO, BM_BEM_AUTO};
    for (int mi = 0; mi < 3; mi++) {
        bm_gpu_bem *ctx = mk_ctx(dev, q, modes[mi]);
        if (modes[mi] == BM_BEM_HETERO) bm_gpu_bem_set_split(ctx, 0.5f);
        const char *mn = mode_name(modes[mi]);
        for (int helm = 0; helm <= 1; helm++) {
            const float k = helm ? 4.0f : 0.0f;
            const uint32_t e = helm ? 2u : 1u;
            // Assembly.
            {
                case_in c = case_make(3, helm, k, 0u);
                const uint32_t n = c.m.n;
                const size_t cnt = (size_t)n * n * e;
                float *s = xmalloc(4u * cnt), *d = xmalloc(4u * cnt);
                const bm_bem_assemble_params ap = {
                    n, helm ? BM_BEM_HELMHOLTZ : BM_BEM_LAPLACE, k, 0, 0, 0, 0};
                CHECK(bm_cpu_bem_assemble_f32(c.m.p, s, d, &ap, NULL) == BM_OK,
                      "cpu asm");
                id<MTLBuffer> pb = mk_sh(dev, c.m.p, 36u * n);
                id<MTLBuffer> sb = mk_sh(dev, NULL, 4u * cnt);
                id<MTLBuffer> db = mk_sh(dev, NULL, 4u * cnt);
                bm_bem_info info;
                bm_status st = bm_gpu_bem_assemble_f32(ctx, BR(pb), BR(sb), BR(db),
                                                       &ap, &info);
                const double es = rel_ff(sb.contents, s, cnt);
                const double ed = rel_ff(db.contents, d, cnt);
                printf("  %-6s assemble %s n=%u vs cpu S %.2e D %.2e "
                       "(gpu %u cpu %u rows)\n",
                       mn, helm ? "helm" : "lap ", n, es, ed, info.gpu_items,
                       info.cpu_items);
                CHECK(st == BM_OK && es < 1e-5 && ed < 1e-5,
                      "%s assemble st %d S %.3e D %.3e", mn, st, es, ed);
                CHECK(info.gpu_items + info.cpu_items == n, "asm items");
                free(s);
                free(d);
                case_free(&c);
            }
            // Matvec and treecode.
            {
                case_in c = case_make(4, helm, helm ? 3.0f : 0.0f, 0u);
                const uint32_t n = c.m.n;
                float *y = xmalloc(8u * n), *yf = xmalloc(8u * n);
                const bm_bem_matvec_params mp = case_mv(&c);
                CHECK(bm_cpu_bem_matvec_f32(c.m.p, c.x, y, &mp, NULL) == BM_OK,
                      "cpu mv");
                id<MTLBuffer> pb = mk_sh(dev, c.m.p, 36u * n);
                id<MTLBuffer> xb = mk_sh(dev, c.x, 4u * e * n);
                id<MTLBuffer> yb = mk_sh(dev, NULL, 4u * e * n);
                bm_bem_info info;
                bm_status st = bm_gpu_bem_matvec_f32(ctx, BR(pb), BR(xb), BR(yb),
                                                     &mp, &info);
                const double em = rel_ff(yb.contents, y, e * n);
                CHECK(st == BM_OK && em < 1e-5, "%s matvec st %d err %.3e", mn,
                      st, em);
                CHECK(info.gpu_items + info.cpu_items == n, "mv items");
                double rms, peak;
                host_stats(yb.contents, n, helm, &rms, &peak);
                CHECK(isfinite(info.output_norm) &&
                          fabs(info.output_norm - rms) <= 1e-5 * rms &&
                          fabs(info.output_peak - peak) <= 1e-5 * peak,
                      "%s matvec info %.6e vs %.6e", mn, info.output_norm, rms);
                printf("  %-6s matvec %s n=%u vs cpu %.2e", mn,
                       helm ? "bm k=3" : "lap   ", n, em);
                const float th[2] = {0.5f, 0.35f};
                for (int t = 0; t < 2; t++) {
                    const bm_bem_fmm_params fp = case_fmm(&c, th[t]);
                    CHECK(bm_cpu_bem_fmm_f32(c.m.p, c.x, yf, &fp, NULL) == BM_OK,
                          "cpu fmm");
                    st = bm_gpu_bem_fmm_f32(ctx, BR(pb), BR(xb), BR(yb), &fp,
                                            &info);
                    float *g1 = xmalloc(4u * e * n);
                    memcpy(g1, yb.contents, 4u * e * n);
                    bm_status st2 = bm_gpu_bem_fmm_f32(ctx, BR(pb), BR(xb),
                                                       BR(yb), &fp, NULL);
                    const double ec = rel_ff(g1, yf, e * n);
                    const double edir = rel_ff(g1, y, e * n);
                    const int rep = bits_equal(g1, yb.contents, e * n);
                    printf(" | fmm theta %.2f vs cpu-fmm %.2e vs direct %.2e "
                           "repeat-bitwise %s",
                           th[t], ec, edir, rep ? "yes" : "no");
                    CHECK(st == BM_OK && st2 == BM_OK, "fmm status");
                    CHECK(ec < 1e-5, "%s fmm vs cpu %.3e", mn, ec);
                    CHECK(edir < (t == 0 ? 1e-3 : 2e-4), "%s fmm vs direct %.3e",
                          mn, edir);
                    CHECK(rep, "%s fmm not deterministic", mn);
                    CHECK(info.tree_leaves > 0u &&
                              info.gpu_items + info.cpu_items == info.tree_leaves,
                          "fmm items");
                    free(g1);
                }
                printf("\n");
                free(y);
                free(yf);
                case_free(&c);
            }
            // Evaluation against double.
            {
                case_in c = case_make(2, helm, helm ? 2.5f : 0.0f, 300u);
                const uint32_t n = c.m.n, cnt = c.nt;
                rpan *rp = rpan_build(&c.m, 3.0, 10.0);
                for (int far = 0; far <= helm; far++) {
                    const uint32_t fl = helm ? (far ? BM_BEM_FLAG_FAR_FIELD : 0u)
                                             : BM_BEM_FLAG_FIELD;
                    const bm_bem_eval_params ep = case_eval(&c, fl);
                    zd *vr = xmalloc(sizeof(zd) * cnt);
                    double *fr = xmalloc(sizeof(double) * 3u * cnt);
                    ref_eval(&c.m, rp, &ep, c.x, c.x2, c.tg, vr, helm ? NULL : fr);
                    id<MTLBuffer> pb = mk_sh(dev, c.m.p, 36u * n);
                    id<MTLBuffer> sb = mk_sh(dev, c.x, 4u * e * n);
                    id<MTLBuffer> mb = mk_sh(dev, c.x2, 4u * e * n);
                    id<MTLBuffer> tb = mk_sh(dev, c.tg, 12u * cnt);
                    id<MTLBuffer> vb = mk_sh(dev, NULL, 4u * e * cnt);
                    id<MTLBuffer> fb = mk_sh(dev, NULL, 12u * cnt);
                    bm_bem_info info;
                    bm_status st = bm_gpu_bem_eval_field_f32(
                        ctx, BR(pb), BR(sb), BR(mb), BR(tb), BR(vb),
                        helm ? NULL : BR(fb), &ep, &info);
                    const double ev = rel_fz(vb.contents, vr, cnt, helm);
                    double ef = 0.0;
                    if (!helm) {
                        double e2 = 0.0, r2 = 0.0;
                        const float *f = fb.contents;
                        for (uint32_t i = 0u; i < 3u * cnt; i++) {
                            e2 += (f[i] - fr[i]) * (f[i] - fr[i]);
                            r2 += fr[i] * fr[i];
                        }
                        ef = sqrt(e2 / r2);
                    }
                    printf("  %-6s eval %s vs double value %.2e field %.2e\n", mn,
                           helm ? (far ? "far-field" : "helm     ") : "lap+field",
                           ev, ef);
                    CHECK(st == BM_OK && ev < 1e-5 && ef < 1e-5,
                          "%s eval st %d %.3e %.3e", mn, st, ev, ef);
                    CHECK(info.gpu_items + info.cpu_items == cnt, "eval items");
                    free(vr);
                    free(fr);
                }
                free(rp);
                case_free(&c);
            }
            // GMRES against double GMRES.
            {
                case_in c = case_make(2, helm, helm ? (float)TEST_PI : 0.0f, 0u);
                const uint32_t n = c.m.n;
                rpan *rp = rpan_build(&c.m, 3.0, 10.0);
                zd *sr = xmalloc(sizeof(zd) * n * n), *dr = xmalloc(sizeof(zd) * n * n);
                ref_dense(rp, n, c.k, sr, dr);
                const bm_bem_solve_params sp = case_solve(&c);
                zd *bz = xmalloc(sizeof(zd) * n), *xz = xmalloc(sizeof(zd) * n);
                to_zd(c.x, helm, n, bz);
                ref_gmres(sr, dr, n, sp.alpha[0], sp.beta[0] + I * sp.beta[1],
                          sp.gamma[0], bz, xz, 1e-13);
                id<MTLBuffer> pb = mk_sh(dev, c.m.p, 36u * n);
                id<MTLBuffer> bb = mk_sh(dev, c.x, 4u * e * n);
                id<MTLBuffer> xb = mk_sh(dev, NULL, 4u * e * n);
                bm_bem_info info;
                bm_status st = bm_gpu_bem_solve_f32(ctx, BR(pb), BR(bb), BR(xb),
                                                    &sp, &info);
                const double es = rel_fz(xb.contents, xz, n, helm);
                printf("  %-6s solve %s n=%u vs double GMRES %.2e (%u iters, "
                       "rel res %.2e)\n",
                       mn, helm ? "bm ka=pi " : "lap S=1  ", n, es,
                       info.iters_used, info.final_rel_res);
                CHECK(st == BM_OK && es < 1e-4 && info.converged == 1u,
                      "%s solve st %d %.3e", mn, st, es);
                free(rp);
                free(sr);
                free(dr);
                free(bz);
                free(xz);
                case_free(&c);
            }
        }
        bm_gpu_bem_free(ctx);
    }
}

static void test_gpu_physics(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_bem *ctx = mk_ctx(dev, q, BM_BEM_GPU);
    // Interior Green identity at level 6 (81920 panels) through the
    // matrix-free GPU operator. At the default far ratio of 10 the centroid
    // tier holds the quadratic potentials near 1.1e-4; a ratio of 20 moves
    // that floor below the discretisation error.
    {
        mesh m = mesh_ico(6, 1.0f);
        const uint32_t n = m.n;
        id<MTLBuffer> pb = mk_sh(dev, m.p, 36u * n);
        id<MTLBuffer> ph = mk_sh(dev, NULL, 4u * n), dp = mk_sh(dev, NULL, 4u * n);
        id<MTLBuffer> lb = mk_sh(dev, NULL, 4u * n), rb = mk_sh(dev, NULL, 4u * n);
        for (int f = 0; f < 4; f++) {
            float *phi = ph.contents, *dphi = dp.contents;
            for (uint32_t j = 0u; j < n; j++) {
                const double *c = m.c + 3u * j, *nn = m.nrm + 3u * j;
                const double x = c[0], y = c[1], z = c[2];
                double g[3] = {0, 0, 0}, p = 1.0;
                if (f == 1) {
                    p = x;
                    g[0] = 1.0;
                } else if (f == 2) {
                    p = x * x - y * y;
                    g[0] = 2 * x;
                    g[1] = -2 * y;
                } else if (f == 3) {
                    p = x * x + y * y - 2 * z * z;
                    g[0] = 2 * x;
                    g[1] = 2 * y;
                    g[2] = -4 * z;
                }
                phi[j] = (float)p;
                dphi[j] = (float)rdot(g, nn);
            }
            const bm_bem_matvec_params a = {n, BM_BEM_LAPLACE, 0, {0.5f, 0},
                                            {0, 0}, {1, 0}, 0, 20.0f, 0, 0};
            const bm_bem_matvec_params b = {n, BM_BEM_LAPLACE, 0, {0, 0},
                                            {1, 0}, {0, 0}, 0, 20.0f, 0, 0};
            CHECK(bm_gpu_bem_matvec_f32(ctx, BR(pb), BR(ph), BR(lb), &a, NULL) ==
                      BM_OK,
                  "green mv");
            CHECK(bm_gpu_bem_matvec_f32(ctx, BR(pb), BR(dp), BR(rb), &b, NULL) ==
                      BM_OK,
                  "green mv");
            const float *l = lb.contents, *r = rb.contents;
            double e = 0.0, nr = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                e += ((double)l[i] - r[i]) * ((double)l[i] - r[i]);
                nr += (double)phi[i] * phi[i];
            }
            e = sqrt(e / nr);
            printf("  gpu green level 6 n=%u far_ratio 20 phi%d rel %.3e\n", n, f, e);
            CHECK(e < 1e-4, "green level 6 phi%d %.3e", f, e);
        }
        mesh_free(&m);
    }
    // Capacitance and Mie scattering solved on the GPU.
    {
        mesh m = mesh_ico(4, 1.0f);
        id<MTLBuffer> pb = mk_sh(dev, m.p, 36u * m.n);
        id<MTLBuffer> bb = mk_sh(dev, NULL, 4u * m.n), sb = mk_sh(dev, NULL, 4u * m.n);
        float *b = bb.contents;
        for (uint32_t i = 0u; i < m.n; i++) b[i] = 1.0f;
        const bm_bem_solve_params sp = {m.n, BM_BEM_LAPLACE, 0, {0, 0}, {1, 0},
                                        {0, 0}, 0, 0, 0u, 300u, 1e-6f, 0u, 0u};
        bm_bem_info info;
        CHECK(bm_gpu_bem_solve_f32(ctx, BR(pb), BR(bb), BR(sb), &sp, &info) ==
                  BM_OK,
              "gpu capacitance");
        const double c = charge(&m, sb.contents) / (4.0 * TEST_PI);
        printf("  gpu capacitance level 4 C/(4 pi R) = %.6f (%u iters)\n", c,
               info.iters_used);
        CHECK(fabs(c - 1.0) < 1e-2, "gpu capacitance %.6f", c);
        const double kas[3] = {0.5, TEST_PI, 4.0};
        for (int rigid = 0; rigid <= 1; rigid++) {
            for (int i = 0; i < 3; i++) {
                if (rigid && i == 1) continue;
                double err, opt;
                mie_case(&m, kas[i], rigid, 1, ctx, &err, &opt);
                printf("  gpu mie %s ka=%.4f rel_l2 %.3e optical %.3e\n",
                       rigid ? "rigid" : "soft ", kas[i], err, opt);
                CHECK(err < 1e-2 && opt < 1e-2, "gpu mie %.3e %.3e", err, opt);
            }
        }
        mesh_free(&m);
    }
    // Both meshes are past the dense-operator limit of the GPU solver, so
    // these solves run GMRES matrix-free: Laplace at level 6 (81920 panels)
    // and Helmholtz at level 5 (20480 panels).
    {
        mesh m = mesh_ico(6, 1.0f);
        id<MTLBuffer> pb = mk_sh(dev, m.p, 36u * m.n);
        id<MTLBuffer> bb = mk_sh(dev, NULL, 4u * m.n), sb = mk_sh(dev, NULL, 4u * m.n);
        float *b = bb.contents;
        for (uint32_t i = 0u; i < m.n; i++) b[i] = 1.0f;
        const bm_bem_solve_params sp = {m.n, BM_BEM_LAPLACE, 0, {0, 0}, {1, 0},
                                        {0, 0}, 0, 0, 0u, 300u, 1e-6f, 0u, 0u};
        bm_bem_info info;
        CHECK(bm_gpu_bem_solve_f32(ctx, BR(pb), BR(bb), BR(sb), &sp, &info) ==
                  BM_OK,
              "gpu capacitance level 6");
        const double c = charge(&m, sb.contents) / (4.0 * TEST_PI);
        printf("  gpu capacitance level 6 matrix-free C/(4 pi R) = %.6f (%u iters)\n",
               c, info.iters_used);
        CHECK(fabs(c - 1.0) < 1e-2, "gpu capacitance level 6 %.6f", c);
        mesh_free(&m);
    }
    {
        mesh m = mesh_ico(5, 1.0f);
        double err, opt;
        mie_case(&m, 4.0, 0, 1, ctx, &err, &opt);
        printf("  gpu mie soft  ka=4.0000 level 5 matrix-free rel_l2 %.3e optical %.3e\n",
               err, opt);
        CHECK(err < 1e-2 && opt < 1e-2, "gpu mie level 5 %.3e %.3e", err, opt);
        mesh_free(&m);
    }
    bm_gpu_bem_free(ctx);
}

// All five operations through the sync API with private buffers.
static int run_all_ops(bm_gpu_bem *ctx, id<MTLDevice> dev, id<MTLCommandQueue> q,
                       const case_in *c, int priv, float *outs[5],
                       bm_status sts[5])
{
    const uint32_t n = c->m.n, e = c->helm ? 2u : 1u, nt = c->nt;
    id<MTLBuffer> (^mk)(const void *, size_t) = ^(const void *src, size_t bytes) {
        return priv ? mk_priv(dev, q, src, bytes) : mk_sh(dev, src, bytes);
    };
    id<MTLBuffer> pb = mk(c->m.p, 36u * n), xb = mk(c->x, 4u * e * n);
    id<MTLBuffer> x2 = mk(c->x2, 4u * e * n), tb = mk(c->tg, 12u * nt);
    id<MTLBuffer> sb = mk(NULL, 4u * e * n * n), db = mk(NULL, 4u * e * n * n);
    id<MTLBuffer> yb = mk(NULL, 4u * e * n), vb = mk(NULL, 4u * e * nt);
    id<MTLBuffer> fb = mk(NULL, 12u * nt);
    const bm_bem_assemble_params ap = {n, c->helm ? BM_BEM_HELMHOLTZ : BM_BEM_LAPLACE,
                                       c->k, 0, 0, 0, 0};
    const bm_bem_matvec_params mp = case_mv(c);
    const bm_bem_fmm_params fp = case_fmm(c, 0.5f);
    const bm_bem_solve_params sp = case_solve(c);
    const bm_bem_eval_params ep = case_eval(c, c->helm ? 0u : BM_BEM_FLAG_FIELD);
    sts[0] = bm_gpu_bem_assemble_f32(ctx, BR(pb), BR(sb), BR(db), &ap, NULL);
    if (outs) read_buf(dev, q, sb, 0, outs[0], 4u * e * n * n);
    sts[1] = bm_gpu_bem_matvec_f32(ctx, BR(pb), BR(xb), BR(yb), &mp, NULL);
    if (outs) read_buf(dev, q, yb, 0, outs[1], 4u * e * n);
    sts[2] = bm_gpu_bem_fmm_f32(ctx, BR(pb), BR(xb), BR(yb), &fp, NULL);
    if (outs) read_buf(dev, q, yb, 0, outs[2], 4u * e * n);
    sts[3] = bm_gpu_bem_solve_f32(ctx, BR(pb), BR(xb), BR(yb), &sp, NULL);
    if (outs) read_buf(dev, q, yb, 0, outs[3], 4u * e * n);
    sts[4] = bm_gpu_bem_eval_field_f32(ctx, BR(pb), BR(xb), BR(x2), BR(tb),
                                       BR(vb), c->helm ? NULL : BR(fb), &ep, NULL);
    if (outs) read_buf(dev, q, vb, 0, outs[4], 4u * e * nt);
    return 0;
}

static void test_private_buffer_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    const bm_bem_mode modes[4] = {BM_BEM_CPU, BM_BEM_HETERO, BM_BEM_GPU,
                                  BM_BEM_AUTO};
    for (int helm = 0; helm <= 1; helm++) {
        case_in c = case_make(2, helm, helm ? 2.0f : 0.0f, 128u);
        const uint32_t n = c.m.n, e = helm ? 2u : 1u;
        const size_t sz[5] = {(size_t)e * n * n, e * n, e * n, e * n,
                              (size_t)e * c.nt};
        float *ref[5], *got[5];
        for (int i = 0; i < 5; i++) {
            ref[i] = xmalloc(4u * sz[i]);
            got[i] = xmalloc(4u * sz[i]);
        }
        bm_status st[5];
        bm_gpu_bem *g = mk_ctx(dev, q, BM_BEM_GPU);
        run_all_ops(g, dev, q, &c, 0, ref, st);
        for (int i = 0; i < 5; i++) CHECK(st[i] == BM_OK, "shared op %d", i);
        bm_gpu_bem_free(g);
        for (int mi = 0; mi < 4; mi++) {
            bm_gpu_bem *ctx = mk_ctx(dev, q, modes[mi]);
            const int reject = modes[mi] == BM_BEM_CPU || modes[mi] == BM_BEM_HETERO;
            run_all_ops(ctx, dev, q, &c, 1, reject ? NULL : got, st);
            for (int i = 0; i < 5; i++) {
                if (reject) {
                    CHECK(st[i] == BM_ERR_ARG, "%s private op %d -> %d",
                          mode_name(modes[mi]), i, st[i]);
                } else {
                    const double err = rel_ff(got[i], ref[i], sz[i]);
                    CHECK(st[i] == BM_OK && err < 1e-6, "%s private op %d st %d "
                          "err %.3e", mode_name(modes[mi]), i, st[i], err);
                }
            }
            bm_gpu_bem_free(ctx);
        }
        printf("  private buffers %s: cpu/hetero reject all 5 ops, gpu/auto "
               "match shared results\n",
               helm ? "helmholtz" : "laplace  ");
        for (int i = 0; i < 5; i++) {
            free(ref[i]);
            free(got[i]);
        }
        case_free(&c);
    }
}

static int guard_ok(const uint8_t *p, size_t off, size_t bytes, size_t tail)
{
    for (size_t i = 0u; i < off; i++) {
        if (p[i] != 0xA5u) return 0;
    }
    for (size_t i = 0u; i < tail; i++) {
        if (p[off + bytes + i] != 0xA5u) return 0;
    }
    return 1;
}

// All five encoders chained in ONE command buffer at off4 = 4 on every slot,
// with 0xA5 guards before and after every documented output range.
static void test_encode_single_cb(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    enum { OFF = 4, TAIL = 64 };
    bm_gpu_bem *ctx = mk_ctx(dev, q, BM_BEM_GPU);
    for (int helm = 0; helm <= 1; helm++) {
        case_in c = case_make(2, helm, helm ? 2.0f : 0.0f, 200u);
        const uint32_t n = c.m.n, e = helm ? 2u : 1u, nt = c.nt;
        const size_t ob[6] = {4u * e * n * n, 4u * e * n * n, 4u * e * n,
                              4u * e * n, 4u * e * n, 4u * e * nt};
        id<MTLBuffer> (^mkin)(const void *, size_t) = ^(const void *src, size_t b) {
            id<MTLBuffer> buf = mk_sh(dev, NULL, b + OFF);
            memcpy((uint8_t *)buf.contents + OFF, src, b);
            return buf;
        };
        id<MTLBuffer> (^mkout)(size_t) = ^(size_t b) {
            id<MTLBuffer> buf = mk_sh(dev, NULL, b + OFF + TAIL);
            memset(buf.contents, 0xA5, b + OFF + TAIL);
            return buf;
        };
        id<MTLBuffer> pb = mkin(c.m.p, 36u * n), xb = mkin(c.x, 4u * e * n);
        id<MTLBuffer> x2 = mkin(c.x2, 4u * e * n), tb = mkin(c.tg, 12u * nt);
        id<MTLBuffer> o[6];
        for (int i = 0; i < 6; i++) o[i] = mkout(ob[i]);
        id<MTLBuffer> fb = mkout(12u * nt);
        id<MTLBuffer> sm = mkout(16u * 5u);
        const bm_bem_assemble_params ap = {n, helm ? BM_BEM_HELMHOLTZ : BM_BEM_LAPLACE,
                                           c.k, 0, 0, 0, 0};
        const bm_bem_matvec_params mp = case_mv(&c);
        const bm_bem_fmm_params fp = case_fmm(&c, 0.5f);
        const bm_bem_solve_params sp = case_solve(&c);
        const bm_bem_eval_params ep = case_eval(&c, helm ? 0u : BM_BEM_FLAG_FIELD);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        bm_status st[5];
        st[0] = bm_gpu_bem_assemble_f32_encode(ctx, BR(cb), BR(pb), OFF, BR(o[0]),
                                               OFF, BR(o[1]), OFF, BR(sm), OFF, &ap);
        st[1] = bm_gpu_bem_matvec_f32_encode(ctx, BR(cb), BR(pb), OFF, BR(xb), OFF,
                                             BR(o[2]), OFF, BR(sm), OFF + 16, &mp);
        st[2] = bm_gpu_bem_fmm_f32_encode(ctx, BR(cb), BR(pb), OFF, BR(xb), OFF,
                                          BR(o[3]), OFF, BR(sm), OFF + 32, &fp);
        st[3] = bm_gpu_bem_solve_f32_encode(ctx, BR(cb), BR(pb), OFF, BR(xb), OFF,
                                            BR(o[4]), OFF, BR(sm), OFF + 48, &sp);
        st[4] = bm_gpu_bem_eval_field_f32_encode(
            ctx, BR(cb), BR(pb), OFF, BR(xb), OFF, BR(x2), OFF, BR(tb), OFF,
            BR(o[5]), OFF, helm ? NULL : BR(fb), OFF, BR(sm), OFF + 64, &ep);
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted, "cb status");
        for (int i = 0; i < 5; i++) CHECK(st[i] == BM_OK, "encode %d st %d", i, st[i]);
        // CPU references.
        float *rs = xmalloc(ob[0]), *rd = xmalloc(ob[1]), *ry = xmalloc(ob[2]);
        float *rf = xmalloc(ob[3]), *rx = xmalloc(ob[4]), *rv = xmalloc(ob[5]);
        float *rfl = xmalloc(12u * nt);
        bm_bem_info si;
        bm_cpu_bem_assemble_f32(c.m.p, rs, rd, &ap, NULL);
        bm_cpu_bem_matvec_f32(c.m.p, c.x, ry, &mp, NULL);
        bm_cpu_bem_fmm_f32(c.m.p, c.x, rf, &fp, NULL);
        bm_cpu_bem_solve_f32(c.m.p, c.x, rx, &sp, &si);
        bm_cpu_bem_eval_field_f32(c.m.p, c.x, c.x2, c.tg, rv, helm ? NULL : rfl,
                                  &ep, NULL);
        const float *refs[6] = {rs, rd, ry, rf, rx, rv};
        const double tol[6] = {1e-5, 1e-5, 1e-5, 1e-5, 1e-4, 1e-5};
        const char *names[6] = {"S", "D", "matvec", "fmm", "solve", "eval"};
        int guards = 1;
        for (int i = 0; i < 6; i++) {
            const uint8_t *p = o[i].contents;
            guards &= guard_ok(p, OFF, ob[i], TAIL);
            const double err = rel_ff((const float *)(p + OFF), refs[i], ob[i] / 4u);
            CHECK(err < tol[i], "encode %s err %.3e", names[i], err);
        }
        if (!helm) {
            guards &= guard_ok(fb.contents, OFF, 12u * nt, TAIL);
            const double err = rel_ff((const float *)((uint8_t *)fb.contents + OFF),
                                      rfl, 3u * nt);
            CHECK(err < 1e-5, "encode field err %.3e", err);
        }
        guards &= guard_ok(sm.contents, OFF, 80u, TAIL);
        CHECK(guards, "0xA5 guard overwritten");
        // Summaries: [rms, peak, iters, code] of each primary output.
        const float *su = (const float *)((uint8_t *)sm.contents + OFF);
        const int prim[5] = {0, 2, 3, 4, 5};
        double worst = 0.0;
        for (int i = 0; i < 5; i++) {
            const uint8_t *p = o[prim[i]].contents;
            double rms, peak;
            host_stats((const float *)(p + OFF), ob[prim[i]] / (4u * e), helm, &rms,
                       &peak);
            worst = fmax(worst, fabs(su[4 * i] - rms) / rms);
            worst = fmax(worst, fabs(su[4 * i + 1] - peak) / peak);
            CHECK(su[4 * i + 3] == 0.0f, "summary %d code %g", i, su[4 * i + 3]);
            if (i == 3) {
                CHECK(su[4 * i + 2] > 0.0f && su[4 * i + 2] <= 300.0f,
                      "solve iters %g", su[4 * i + 2]);
            } else {
                CHECK(su[4 * i + 2] == 0.0f, "summary %d iters %g", i, su[4 * i + 2]);
            }
        }
        CHECK(worst < 1e-5, "summary rms/peak mismatch %.3e", worst);
        printf("  single-CB encode %s: 5 encoders at off4=4, guards intact, "
               "summaries within %.1e, solve %g iters\n",
               helm ? "helmholtz" : "laplace  ", worst, su[14]);
        free(rs);
        free(rd);
        free(ry);
        free(rf);
        free(rx);
        free(rv);
        free(rfl);
        case_free(&c);
    }
    bm_gpu_bem_free(ctx);
}

// NONFINITE > RANGE, through sync GPU calls and encoder summaries.
static void test_gpu_status(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_bem *ctx = mk_ctx(dev, q, BM_BEM_GPU);
    case_in c = case_make(2, 0, 0.0f, 64u);
    const uint32_t n = c.m.n, nt = c.nt;
    enum { NAN_V, BIG_V, BOTH_V, NAN_X, OVER, CASES };
    const char *names[CASES] = {"NaN vertex", "vertex 2e15", "NaN + 2e15",
                                "NaN density", "overflow"};
    const bm_status want[CASES] = {BM_ERR_NONFINITE, BM_ERR_RANGE,
                                   BM_ERR_NONFINITE, BM_ERR_NONFINITE,
                                   BM_ERR_RANGE};
    for (int cs = 0; cs < CASES; cs++) {
        float *p = xmalloc(36u * n), *x = xmalloc(4u * n);
        memcpy(p, c.m.p, 36u * n);
        memcpy(x, c.x, 4u * n);
        if (cs == NAN_V || cs == BOTH_V) p[9u * 11u + 4u] = NAN;
        if (cs == BIG_V || cs == BOTH_V) p[9u * 2u + 1u] = 2.0e15f;
        if (cs == NAN_X) x[17] = NAN;
        if (cs == OVER) x[9] = 3.0e38f;
        id<MTLBuffer> pb = mk_sh(dev, p, 36u * n), xb = mk_sh(dev, x, 4u * n);
        id<MTLBuffer> yb = mk_sh(dev, NULL, 4u * n), sb = mk_sh(dev, NULL, 4u * n * n);
        id<MTLBuffer> tb = mk_sh(dev, c.tg, 12u * nt), vb = mk_sh(dev, NULL, 4u * nt);
        id<MTLBuffer> sm = mk_sh(dev, NULL, 16u * 5u);
        bm_bem_matvec_params mp = case_mv(&c);
        if (cs == OVER) mp.alpha[0] = 100.0f;
        bm_bem_fmm_params fp = case_fmm(&c, 0.5f);
        fp.alpha[0] = mp.alpha[0];
        bm_bem_solve_params sp = case_solve(&c);
        bm_bem_eval_params ep = case_eval(&c, 0u);
        ep.gamma[0] = 0.0f;
        if (cs == OVER) ep.beta[0] = 3.0e38f;
        const bm_bem_assemble_params ap = {n, BM_BEM_LAPLACE, 0, 0, 0, 0, 0};
        bm_status got[5];
        bm_bem_info info;
        got[0] = cs == NAN_X || cs == OVER
                     ? want[cs]
                     : bm_gpu_bem_assemble_f32(ctx, BR(pb), BR(sb), NULL, &ap, &info);
        got[1] = bm_gpu_bem_matvec_f32(ctx, BR(pb), BR(xb), BR(yb), &mp, &info);
        got[2] = bm_gpu_bem_fmm_f32(ctx, BR(pb), BR(xb), BR(yb), &fp, &info);
        got[3] = cs == OVER ? want[cs]
                            : bm_gpu_bem_solve_f32(ctx, BR(pb), BR(xb), BR(yb), &sp,
                                                   &info);
        got[4] = bm_gpu_bem_eval_field_f32(ctx, BR(pb), BR(xb), NULL, BR(tb),
                                           BR(vb), NULL, &ep, &info);
        for (int i = 0; i < 5; i++) {
            CHECK(got[i] == want[cs], "%s op %d -> %d want %d", names[cs], i,
                  got[i], want[cs]);
        }
        // Same through encoders: summary code 1 NONFINITE, 2 RANGE, and
        // rms = peak = 0 when the inputs fail validation.
        id<MTLCommandBuffer> cb = [q commandBuffer];
        bm_status es[3];
        es[0] = bm_gpu_bem_matvec_f32_encode(ctx, BR(cb), BR(pb), 0, BR(xb), 0,
                                             BR(yb), 0, BR(sm), 0, &mp);
        es[1] = bm_gpu_bem_fmm_f32_encode(ctx, BR(cb), BR(pb), 0, BR(xb), 0,
                                          BR(yb), 0, BR(sm), 16, &fp);
        es[2] = bm_gpu_bem_eval_field_f32_encode(ctx, BR(cb), BR(pb), 0, BR(xb), 0,
                                                 NULL, 0, BR(tb), 0, BR(vb), 0,
                                                 NULL, 0, BR(sm), 32, &ep);
        [cb commit];
        [cb waitUntilCompleted];
        const float *su = sm.contents;
        const float code = want[cs] == BM_ERR_NONFINITE ? 1.0f : 2.0f;
        for (int i = 0; i < 3; i++) {
            CHECK(es[i] == BM_OK, "encode %d st %d", i, es[i]);
            CHECK(su[4 * i + 3] == code, "%s summary %d code %g want %g",
                  names[cs], i, su[4 * i + 3], code);
            if (cs != OVER) {
                CHECK(su[4 * i] == 0.0f && su[4 * i + 1] == 0.0f,
                      "%s summary %d rms/peak not 0", names[cs], i);
            }
        }
        free(p);
        free(x);
    }
    printf("  gpu status priority: NaN > 2e15 RANGE, overflow RANGE, summary "
           "codes 1/2 across sync and encode\n");
    // Extreme-scale finite vectors (FLT_MIN..FLT_MAX) and unhappy breakdown.
    {
        id<MTLBuffer> pb = mk_sh(dev, c.m.p, 36u * n);
        // 1) Tiny normal RHS b = 1e-36 in Laplace solve (below 1e-35).
        float *bt = xmalloc(4u * n), *xc = xmalloc(4u * n);
        for (uint32_t i = 0u; i < n; i++) bt[i] = 1.0e-36f;
        const bm_bem_solve_params ts = {n, BM_BEM_LAPLACE, 0, {0, 0}, {1, 0},
                                        {0, 0}, 0, 0, 0u, 100u, 1e-5f, 0u, 0u};
        bm_bem_info ci, gi;
        CHECK(bm_cpu_bem_solve_f32(c.m.p, bt, xc, &ts, &ci) == BM_OK &&
                  ci.converged == 1u,
              "tiny cpu solve");
        id<MTLBuffer> btb = mk_sh(dev, bt, 4u * n), xtb = mk_sh(dev, NULL, 4u * n);
        CHECK(bm_gpu_bem_solve_f32(ctx, BR(pb), BR(btb), BR(xtb), &ts, &gi) ==
                      BM_OK &&
                  gi.converged == 1u,
              "tiny gpu solve conv %u", gi.converged);
        const double et = rel_ff(xtb.contents, xc, n);
        CHECK(et < 1e-4 && isfinite(gi.output_norm) && gi.output_norm > 0.0 &&
                  fabs(gi.output_norm - ci.output_norm) <= 1e-4 * ci.output_norm &&
                  fabs(gi.output_peak - ci.output_peak) <= 1e-4 * ci.output_peak,
              "tiny gpu solve err %.3e norm %.3e vs %.3e", et, gi.output_norm,
              ci.output_norm);
        // 2) Huge finite complex (3e38, 3e38): |v| = 3e38*sqrt(2) > FLT_MAX.
        float *bh = xmalloc(8u * n);
        for (uint32_t i = 0u; i < 2u * n; i++) bh[i] = 3.0e38f;
        id<MTLBuffer> bhb = mk_sh(dev, bh, 8u * n), xhb = mk_sh(dev, NULL, 8u * n);
        const bm_bem_matvec_params hm = {n, BM_BEM_HELMHOLTZ, 2.0f, {1, 0},
                                         {0, 0}, {0, 0}, 0, 0, 0u, 0u};
        bm_bem_info hmi;
        CHECK(bm_gpu_bem_matvec_f32(ctx, BR(pb), BR(bhb), BR(xhb), &hm, &hmi) ==
                  BM_OK,
              "huge cpx matvec");
        const double want_m = 3.0e38 * sqrt(2.0);
        CHECK(isfinite(hmi.output_norm) && isfinite(hmi.output_peak) &&
                  fabs(hmi.output_norm - want_m) <= 1e-5 * want_m &&
                  fabs(hmi.output_peak - want_m) <= 1e-5 * want_m,
              "huge cpx stats norm %.6e peak %.6e", hmi.output_norm,
              hmi.output_peak);
        const bm_bem_solve_params hs = {n, BM_BEM_HELMHOLTZ, 2.0f, {2, 0},
                                        {0, 0}, {0, 0}, 0, 0, 0u, 10u, 1e-5f,
                                        0u, 0u};
        bm_bem_info hsi;
        CHECK(bm_gpu_bem_solve_f32(ctx, BR(pb), BR(bhb), BR(xhb), &hs, &hsi) ==
                      BM_OK &&
                  hsi.converged == 1u,
              "huge cpx solve conv %u", hsi.converged);
        const float *xh = xhb.contents;
        double e_h = 0.0;
        for (uint32_t i = 0u; i < 2u * n; i++) {
            e_h = fmax(e_h, fabs((double)xh[i] - 1.5e38) / 1.5e38);
        }
        CHECK(e_h < 1e-5, "huge cpx solve err %.3e", e_h);
        // 3) Unhappy breakdown (zero operator, nonzero b) on GPU.
        const bm_bem_solve_params zs = {n, BM_BEM_LAPLACE, 0, {0, 0}, {0, 0},
                                        {0, 0}, 0, 0, 0u, 10u, 1e-6f, 0u, 0u};
        bm_bem_info zgi;
        id<MTLBuffer> zb = mk_sh(dev, c.x, 4u * n);
        CHECK(bm_gpu_bem_solve_f32(ctx, BR(pb), BR(zb), BR(xtb), &zs, &zgi) ==
                  BM_OK,
              "gpu zero-op");
        CHECK(zgi.converged == 0u && fabs(zgi.final_rel_res - 1.0) < 1e-6,
              "gpu zero-op conv %u res %.3e", zgi.converged, zgi.final_rel_res);
        printf("  gpu extreme-scale & breakdown: 1e-36 solve %.1e, (3e38,3e38) "
               "solve %.1e, zero-op conv=%u\n",
               et, e_h, zgi.converged);
        free(bt);
        free(xc);
        free(bh);
    }
    case_free(&c);
    bm_gpu_bem_free(ctx);
}

static int aligned(uint32_t items, size_t bytes_per_item)
{
    return ((uint64_t)items * bytes_per_item) % 128u == 0u;
}

static void test_hetero_splits(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_bem *ctx = mk_ctx(dev, q, BM_BEM_HETERO);
    case_in c = case_make(4, 1, 3.0f, 4000u);
    case_in a = case_make(3, 1, 3.0f, 0u);
    const uint32_t n = c.m.n, nt = c.nt, na = a.m.n;
    id<MTLBuffer> pb = mk_sh(dev, c.m.p, 36u * n), xb = mk_sh(dev, c.x, 8u * n);
    id<MTLBuffer> yb = mk_sh(dev, NULL, 8u * n), tb = mk_sh(dev, c.tg, 12u * nt);
    id<MTLBuffer> vb = mk_sh(dev, NULL, 8u * nt);
    id<MTLBuffer> pa = mk_sh(dev, a.m.p, 36u * na);
    id<MTLBuffer> sa = mk_sh(dev, NULL, 8u * na * na);
    float *ym = xmalloc(8u * n), *yf = xmalloc(8u * n), *yv = xmalloc(8u * nt);
    float *ys = xmalloc(8u * (size_t)na * na);
    const bm_bem_matvec_params mp = case_mv(&c);
    const bm_bem_fmm_params fp = case_fmm(&c, 0.5f);
    const bm_bem_eval_params ep = case_eval(&c, 0u);
    const bm_bem_assemble_params ap = {na, BM_BEM_HELMHOLTZ, 3.0f, 0, 0, 0, 0};
    bm_cpu_bem_matvec_f32(c.m.p, c.x, ym, &mp, NULL);
    bm_cpu_bem_fmm_f32(c.m.p, c.x, yf, &fp, NULL);
    bm_cpu_bem_eval_field_f32(c.m.p, c.x, c.x2, c.tg, yv, NULL, &ep, NULL);
    bm_cpu_bem_assemble_f32(a.m.p, ys, NULL, &ap, NULL);
    const float fracs[2] = {0.01f, 0.99f};
    for (int fi = 0; fi < 2; fi++) {
        CHECK(bm_gpu_bem_set_split(ctx, fracs[fi]) == BM_OK, "split");
        bm_bem_info im, iff, ie, ia;
        id<MTLBuffer> x2 = mk_sh(dev, c.x2, 8u * n);
        bm_status s1 = bm_gpu_bem_matvec_f32(ctx, BR(pb), BR(xb), BR(yb), &mp, &im);
        const double e1 = rel_ff(yb.contents, ym, 2u * n);
        bm_status s2 = bm_gpu_bem_fmm_f32(ctx, BR(pb), BR(xb), BR(yb), &fp, &iff);
        const double e2 = rel_ff(yb.contents, yf, 2u * n);
        bm_status s3 = bm_gpu_bem_eval_field_f32(ctx, BR(pb), BR(xb), BR(x2),
                                                 BR(tb), BR(vb), NULL, &ep, &ie);
        const double e3 = rel_ff(vb.contents, yv, 2u * nt);
        bm_status s4 = bm_gpu_bem_assemble_f32(ctx, BR(pa), BR(sa), NULL, &ap, &ia);
        const double e4 = rel_ff(sa.contents, ys, 2u * (size_t)na * na);
        printf("  hetero split %.2f: matvec gpu %u/%u rows %.1e, fmm gpu %u/%u "
               "groups %.1e, eval gpu %u/%u %.1e, assemble gpu %u/%u %.1e\n",
               fracs[fi], im.gpu_items, n, e1, iff.gpu_items, iff.tree_leaves, e2,
               ie.gpu_items, nt, e3, ia.gpu_items, na, e4);
        CHECK(s1 == BM_OK && s2 == BM_OK && s3 == BM_OK && s4 == BM_OK,
              "hetero status %d %d %d %d", s1, s2, s3, s4);
        CHECK(e1 < 1e-5 && e2 < 1e-5 && e3 < 1e-5 && e4 < 1e-5,
              "hetero errors %.3e %.3e %.3e %.3e", e1, e2, e3, e4);
        CHECK(im.gpu_items > 0u && im.cpu_items > 0u &&
                  im.gpu_items + im.cpu_items == n && aligned(im.gpu_items, 8u),
              "matvec split %u + %u", im.gpu_items, im.cpu_items);
        CHECK(iff.gpu_items > 0u && iff.cpu_items > 0u &&
                  iff.gpu_items + iff.cpu_items == iff.tree_leaves &&
                  aligned(iff.gpu_items, 32u * 8u),
              "fmm split %u + %u", iff.gpu_items, iff.cpu_items);
        CHECK(ie.gpu_items > 0u && ie.cpu_items > 0u &&
                  ie.gpu_items + ie.cpu_items == nt && aligned(ie.gpu_items, 8u),
              "eval split %u + %u", ie.gpu_items, ie.cpu_items);
        CHECK(ia.gpu_items > 0u && ia.cpu_items > 0u &&
                  ia.gpu_items + ia.cpu_items == na &&
                  aligned(ia.gpu_items, 8u * (size_t)na),
              "assemble split %u + %u", ia.gpu_items, ia.cpu_items);
        if (fi == 0) {
            CHECK(im.gpu_items < im.cpu_items, "0.01 split favours CPU");
        } else {
            CHECK(im.gpu_items > im.cpu_items, "0.99 split favours GPU");
        }
    }
    // Laplace field: value and field rows both end on 128-byte boundaries.
    {
        case_in l = case_make(3, 0, 0.0f, 3000u);
        CHECK(bm_gpu_bem_set_split(ctx, 0.37f) == BM_OK, "split");
        const bm_bem_eval_params lp = case_eval(&l, BM_BEM_FLAG_FIELD);
        id<MTLBuffer> lpb = mk_sh(dev, l.m.p, 36u * l.m.n);
        id<MTLBuffer> lx = mk_sh(dev, l.x, 4u * l.m.n), lx2 = mk_sh(dev, l.x2, 4u * l.m.n);
        id<MTLBuffer> lt = mk_sh(dev, l.tg, 12u * l.nt);
        id<MTLBuffer> lv = mk_sh(dev, NULL, 4u * l.nt), lf = mk_sh(dev, NULL, 12u * l.nt);
        float *rv = xmalloc(4u * l.nt), *rf = xmalloc(12u * l.nt);
        bm_cpu_bem_eval_field_f32(l.m.p, l.x, l.x2, l.tg, rv, rf, &lp, NULL);
        bm_bem_info li;
        bm_status st = bm_gpu_bem_eval_field_f32(ctx, BR(lpb), BR(lx), BR(lx2),
                                                 BR(lt), BR(lv), BR(lf), &lp, &li);
        CHECK(st == BM_OK && rel_ff(lv.contents, rv, l.nt) < 1e-5 &&
                  rel_ff(lf.contents, rf, 3u * l.nt) < 1e-5,
              "hetero field");
        CHECK(aligned(li.gpu_items, 4u) && aligned(li.gpu_items, 12u),
              "field split %u not line aligned", li.gpu_items);
        free(rv);
        free(rf);
        case_free(&l);
    }
    // Adaptive: 66 calls on one shape keep matching the CPU while the split
    // calibrates; a tiny shape falls back to the CPU and the 64-call
    // recalibration hands the GPU a share again.
    CHECK(bm_gpu_bem_set_split(ctx, 0.0f) == BM_OK, "adaptive");
    double worst = 0.0;
    uint32_t g_first = 0u, g_last = 0u;
    for (int call = 0; call < 66; call++) {
        bm_bem_info info;
        bm_status st = bm_gpu_bem_matvec_f32(ctx, BR(pb), BR(xb), BR(yb), &mp, &info);
        CHECK(st == BM_OK, "adaptive call %d st %d", call, st);
        CHECK(info.gpu_items + info.cpu_items == n, "adaptive items");
        worst = fmax(worst, rel_ff(yb.contents, ym, 2u * n));
        if (call == 0) g_first = info.gpu_items;
        g_last = info.gpu_items;
    }
    CHECK(worst < 1e-5, "adaptive worst %.3e", worst);
    printf("  hetero adaptive 66 calls n=%u: gpu rows %u -> %u, worst err %.1e\n",
           n, g_first, g_last, worst);
    {
        case_in t = case_make(1, 0, 0.0f, 0u);
        const uint32_t tn = t.m.n;
        id<MTLBuffer> tp = mk_sh(dev, t.m.p, 36u * tn), tx = mk_sh(dev, t.x, 4u * tn);
        id<MTLBuffer> ty = mk_sh(dev, NULL, 4u * tn);
        float *ry = xmalloc(4u * tn);
        const bm_bem_matvec_params tm = case_mv(&t);
        bm_cpu_bem_matvec_f32(t.m.p, t.x, ry, &tm, NULL);
        uint32_t gpu_calls = 0u, cpu_calls = 0u, g63 = 0u, g64 = 0u;
        double tw = 0.0;
        for (int call = 0; call < 70; call++) {
            bm_bem_info info;
            CHECK(bm_gpu_bem_matvec_f32(ctx, BR(tp), BR(tx), BR(ty), &tm, &info) ==
                      BM_OK,
                  "tiny call");
            tw = fmax(tw, rel_ff(ty.contents, ry, tn));
            if (info.gpu_items > 0u) gpu_calls++;
            else cpu_calls++;
            if (call == 63) g63 = info.gpu_items;
            if (call == 64) g64 = info.gpu_items;
        }
        printf("  hetero tiny n=%u: %u GPU-share calls, %u CPU fallbacks, call 63 "
               "gpu %u, call 64 gpu %u, worst err %.1e\n",
               tn, gpu_calls, cpu_calls, g63, g64, tw);
        CHECK(tw < 1e-5, "tiny hetero err %.3e", tw);
        if (g63 == 0u) CHECK(g64 > 0u, "64-call recalibration gave GPU nothing");
        free(ry);
        case_free(&t);
    }
    free(ym);
    free(yf);
    free(yv);
    free(ys);
    case_free(&c);
    case_free(&a);
    bm_gpu_bem_free(ctx);
}

typedef struct gpu_job {
    bm_gpu_bem *ctx;
    id<MTLDevice> dev;
    const case_in *c;
    int op;
    float *out;
    int same;
    bm_status st;
} gpu_job;

static void run_gpu_op(gpu_job *j, float *dst)
{
    @autoreleasepool {
        const case_in *c = j->c;
        const uint32_t n = c->m.n, e = c->helm ? 2u : 1u;
        id<MTLBuffer> pb = mk_sh(j->dev, c->m.p, 36u * n);
        id<MTLBuffer> xb = mk_sh(j->dev, c->x, 4u * e * n);
        id<MTLBuffer> x2 = mk_sh(j->dev, c->x2, 4u * e * n);
        id<MTLBuffer> tb = mk_sh(j->dev, c->tg, 12u * c->nt);
        id<MTLBuffer> yb = mk_sh(j->dev, NULL, 4u * e * (n > c->nt ? n : c->nt));
        size_t cnt = (size_t)e * n;
        if (j->op == 0) {
            const bm_bem_matvec_params p = case_mv(c);
            j->st = bm_gpu_bem_matvec_f32(j->ctx, BR(pb), BR(xb), BR(yb), &p, NULL);
        } else if (j->op == 1) {
            const bm_bem_fmm_params p = case_fmm(c, 0.5f);
            j->st = bm_gpu_bem_fmm_f32(j->ctx, BR(pb), BR(xb), BR(yb), &p, NULL);
        } else if (j->op == 2) {
            const bm_bem_eval_params p = case_eval(c, 0u);
            j->st = bm_gpu_bem_eval_field_f32(j->ctx, BR(pb), BR(xb), BR(x2), BR(tb),
                                              BR(yb), NULL, &p, NULL);
            cnt = (size_t)e * c->nt;
        } else {
            const bm_bem_solve_params p = case_solve(c);
            j->st = bm_gpu_bem_solve_f32(j->ctx, BR(pb), BR(xb), BR(yb), &p, NULL);
        }
        memcpy(dst, yb.contents, 4u * cnt);
    }
}

static void *gpu_worker(void *arg)
{
    gpu_job *j = arg;
    const case_in *c = j->c;
    const size_t cnt = (size_t)(c->helm ? 2u : 1u) * (c->m.n > c->nt ? c->m.n : c->nt);
    float *tmp = xmalloc(4u * cnt);
    j->same = 1;
    for (int r = 0; r < 4; r++) {
        run_gpu_op(j, tmp);
        const size_t used = (size_t)(c->helm ? 2u : 1u) * (j->op == 2 ? c->nt : c->m.n);
        if (j->st != BM_OK || !bits_equal(tmp, j->out, used)) j->same = 0;
    }
    free(tmp);
    return NULL;
}

static void test_gpu_concurrent(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    const bm_bem_mode modes[2] = {BM_BEM_GPU, BM_BEM_HETERO};
    case_in c = case_make(3, 1, 2.0f, 1024u);
    const size_t cnt = 2u * (c.m.n > c.nt ? c.m.n : c.nt);
    for (int mi = 0; mi < 2; mi++) {
        bm_gpu_bem *ctx = mk_ctx(dev, q, modes[mi]);
        if (modes[mi] == BM_BEM_HETERO) bm_gpu_bem_set_split(ctx, 0.5f);
        gpu_job jobs[4];
        pthread_t th[4];
        for (int i = 0; i < 4; i++) {
            jobs[i] = (gpu_job){ctx, dev, &c, i, xmalloc(4u * cnt), 1, BM_OK};
            run_gpu_op(&jobs[i], jobs[i].out);
            CHECK(jobs[i].st == BM_OK, "seq op %d", i);
        }
        for (int i = 0; i < 4; i++) {
            CHECK(pthread_create(&th[i], NULL, gpu_worker, &jobs[i]) == 0, "spawn");
        }
        for (int i = 0; i < 4; i++) {
            pthread_join(th[i], NULL);
            CHECK(jobs[i].same, "%s caller %d diverged", mode_name(modes[mi]), i);
            free(jobs[i].out);
        }
        printf("  4 concurrent %s callers on one handle: bitwise repeatable\n",
               mode_name(modes[mi]));
        bm_gpu_bem_free(ctx);
    }
    case_free(&c);
}

int main(int argc, char **argv)
{
    const int run_hw = argc > 1 && strcmp(argv[1], "hw") == 0;
    if (!run_hw) {
        test_validation();
        test_mesh();
        test_assembly_double();
        test_identities();
        test_matvec();
        test_fmm();
        test_solve();
        test_mie();
        test_eval();
        test_cpu_concurrent();
    } else {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "No Metal device available\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            test_gpu_lifecycle(dev, q);
            test_gpu_parity(dev, q);
            test_gpu_physics(dev, q);
            test_private_buffer_matrix(dev, q);
            test_encode_single_cb(dev, q);
            test_gpu_status(dev, q);
            test_hetero_splits(dev, q);
            test_gpu_concurrent(dev, q);
        }
    }
    if (g_fails > 0) {
        fprintf(stderr, "test_bem%s: %d failures\n", run_hw ? " hw" : "",
                g_fails);
        return 1;
    }
    printf("test_bem%s: PASS\n", run_hw ? " hw" : "");
    return 0;
}
