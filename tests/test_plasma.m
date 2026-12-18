// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <baremetal/plasma.h>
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

#define PI_D 3.14159265358979323846

// ---------------------------------------------------------------------------
// Random data and comparisons
// ---------------------------------------------------------------------------

static uint64_t rng_next(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static double rng_u01(uint64_t *s)
{
    return (double)(rng_next(s) >> 11) * (1.0 / 9007199254740992.0);
}

static double rng_sym(uint64_t *s) { return 2.0 * rng_u01(s) - 1.0; }

static double rng_normal(uint64_t *s)
{
    const double a = rng_u01(s) + 1e-300, b = rng_u01(s);
    return sqrt(-2.0 * log(a)) * cos(2.0 * PI_D * b);
}

static uint64_t seed_of(uint64_t k)
{
    return k * 0x9E3779B97F4A7C15ull + 0x2545F4914F6CDD1Dull;
}

static void *xcalloc(size_t bytes)
{
    void *p = calloc(1u, bytes > 0u ? bytes : 1u);
    if (p == NULL) abort();
    return p;
}

static float *fnew(size_t n) { return (float *)xcalloc(n * sizeof(float)); }
static double *dnew(size_t n) { return (double *)xcalloc(n * sizeof(double)); }

static float *fdup(const float *a, size_t n)
{
    float *p = fnew(n);
    memcpy(p, a, n * sizeof(float));
    return p;
}

static double *dfrom(const float *a, size_t n)
{
    double *p = dnew(n);
    for (size_t i = 0u; i < n; i++) p[i] = (double)a[i];
    return p;
}

static double rel_l2(const float *a, const double *b, size_t n)
{
    double e = 0.0, r = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double d = (double)a[i] - b[i];
        e += d * d;
        r += b[i] * b[i];
    }
    if (!isfinite(e)) return INFINITY;
    return r > 0.0 ? sqrt(e / r) : sqrt(e);
}

static double rel_l2_ff(const float *a, const float *b, size_t n)
{
    double e = 0.0, r = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double d = (double)a[i] - (double)b[i];
        e += d * d;
        r += (double)b[i] * b[i];
    }
    if (!isfinite(e)) return INFINITY;
    return r > 0.0 ? sqrt(e / r) : sqrt(e);
}

// ---------------------------------------------------------------------------
// Pure-double references
// ---------------------------------------------------------------------------

static bm_plasma_grid grid_of(uint32_t nx, uint32_t ny, uint32_t nz, float d,
                              bm_plasma_bc bc)
{
    bm_plasma_grid g = {nx, ny, nz, d, d * 1.25f, d * 0.75f, bc};
    return g;
}

static size_t cells_of(const bm_plasma_grid *g)
{
    return (size_t)g->nx * g->ny * g->nz;
}

typedef struct dgeo {
    int n[3];
    double d[3], len[3];
    int tsc, periodic;
} dgeo;

static dgeo dgeo_of(const bm_plasma_grid *g, bm_plasma_shape s)
{
    dgeo r;
    r.n[0] = (int)g->nx;
    r.n[1] = (int)g->ny;
    r.n[2] = (int)g->nz;
    r.d[0] = g->dx;
    r.d[1] = g->dy;
    r.d[2] = g->dz;
    for (int a = 0; a < 3; a++) r.len[a] = r.n[a] * r.d[a];
    r.tsc = s == BM_PLASMA_TSC;
    r.periodic = g->bc == BM_PLASMA_PERIODIC;
    return r;
}

static int d_shape(double s, int tsc, double *w)
{
    if (!tsc) {
        const double fl = floor(s);
        w[0] = 1.0 - (s - fl);
        w[1] = s - fl;
        return (int)fl;
    }
    const double r = floor(s + 0.5), f = s - r;
    w[0] = 0.5 * (0.5 - f) * (0.5 - f);
    w[1] = 0.75 - f * f;
    w[2] = 0.5 * (0.5 + f) * (0.5 + f);
    return (int)r - 1;
}

static int d_idx(const dgeo *g, int a, int i)
{
    const int n = g->n[a];
    if (g->periodic) return ((i % n) + n) % n;
    return i < 0 ? 0 : (i >= n ? n - 1 : i);
}

// One component with staggers h[3] (0 integer, 1 half) at x.
static double d_comp(const dgeo *g, const double *f, const double *x,
                     const int *h)
{
    const int w = g->tsc ? 3 : 2;
    double wt[3][3];
    int b[3];
    for (int a = 0; a < 3; a++) {
        b[a] = d_shape(x[a] / g->d[a] - (h[a] ? 0.5 : 0.0), g->tsc, wt[a]);
    }
    double acc = 0.0;
    for (int k = 0; k < w; k++) {
        for (int j = 0; j < w; j++) {
            for (int i = 0; i < w; i++) {
                const size_t c =
                    ((size_t)d_idx(g, 2, b[2] + k) * g->n[1] +
                     (size_t)d_idx(g, 1, b[1] + j)) *
                        g->n[0] +
                    (size_t)d_idx(g, 0, b[0] + i);
                acc += wt[0][i] * wt[1][j] * wt[2][k] * f[c];
            }
        }
    }
    return acc;
}

static const int g_stag[6][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                                 {0, 1, 1}, {1, 0, 1}, {1, 1, 0}};

static void d_fields(const dgeo *g, const double *e, const double *b,
                     const double *buni, const double *x, double *ep,
                     double *bp)
{
    const size_t cells = (size_t)g->n[0] * g->n[1] * g->n[2];
    for (int a = 0; a < 3; a++) {
        ep[a] = d_comp(g, e + a * cells, x, g_stag[a]);
        bp[a] = b != NULL ? d_comp(g, b + a * cells, x, g_stag[3 + a])
                          : buni[a];
    }
}

static void d_cross(const double *a, const double *b, double *o)
{
    o[0] = a[1] * b[2] - a[2] * b[1];
    o[1] = a[2] * b[0] - a[0] * b[2];
    o[2] = a[0] * b[1] - a[1] * b[0];
}

static double d_dot(const double *a, const double *b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static double d_gamma(const double *u, double c)
{
    return c > 0.0 ? sqrt(1.0 + d_dot(u, u) / (c * c)) : 1.0;
}

// One push of u and x in double.
static void d_push(double *x, double *u, const double *e, const double *b,
                   double q, double m, double dt, double c, int vay,
                   const dgeo *g)
{
    const double h2 = q * dt / (2.0 * m);
    double un[3];
    if (!vay) {
        double um[3], t[3], s[3], w[3], c1[3];
        for (int a = 0; a < 3; a++) um[a] = u[a] + h2 * e[a];
        const double gm = d_gamma(um, c);
        for (int a = 0; a < 3; a++) t[a] = h2 * b[a] / gm;
        const double sf = 2.0 / (1.0 + d_dot(t, t));
        for (int a = 0; a < 3; a++) s[a] = t[a] * sf;
        d_cross(um, t, c1);
        for (int a = 0; a < 3; a++) w[a] = um[a] + c1[a];
        d_cross(w, s, c1);
        for (int a = 0; a < 3; a++) un[a] = um[a] + c1[a] + h2 * e[a];
    } else {
        const double g0 = d_gamma(u, c);
        double v[3], vb[3], w[3], tau[3], t[3], wt[3];
        for (int a = 0; a < 3; a++) v[a] = u[a] / g0;
        d_cross(v, b, vb);
        for (int a = 0; a < 3; a++) {
            w[a] = u[a] + 2.0 * h2 * e[a] + h2 * vb[a];
            tau[a] = h2 * b[a];
        }
        double gn = 1.0;
        if (c > 0.0) {
            const double gw2 = 1.0 + d_dot(w, w) / (c * c);
            const double tau2 = d_dot(tau, tau);
            const double sg = gw2 - tau2;
            const double ws = d_dot(w, tau) / c;
            gn = sqrt(0.5 * (sg + sqrt(sg * sg + 4.0 * (tau2 + ws * ws))));
        }
        for (int a = 0; a < 3; a++) t[a] = tau[a] / gn;
        const double sc = 1.0 / (1.0 + d_dot(t, t));
        const double wd = d_dot(w, t);
        d_cross(w, t, wt);
        for (int a = 0; a < 3; a++) un[a] = sc * (w[a] + wd * t[a] + wt[a]);
    }
    const double gn = d_gamma(un, c);
    for (int a = 0; a < 3; a++) {
        u[a] = un[a];
        double xn = x[a] + dt * un[a] / gn;
        const double L = g->len[a];
        if (g->periodic) {
            xn -= L * floor(xn / L);
            if (xn >= L) xn = 0.0;
        } else {
            if (xn < 0.0) {
                xn = -xn;
                u[a] = -u[a];
            }
            if (xn > L) {
                xn = 2.0 * L - xn;
                u[a] = -u[a];
            }
        }
        x[a] = xn;
    }
}

// rho (optional) at x1 and the Esirkepov current (optional) of x0 -> x1.
static void d_deposit(const dgeo *g, size_t n, const double *x0,
                      const double *x1, double q, double dt, double *rho,
                      double *j)
{
    const size_t cells = (size_t)g->n[0] * g->n[1] * g->n[2];
    if (rho != NULL) memset(rho, 0, cells * sizeof(double));
    if (j != NULL) memset(j, 0, 3u * cells * sizeof(double));
    const double dv = g->d[0] * g->d[1] * g->d[2];
    const int w = g->tsc ? 3 : 2, E = g->tsc ? 4 : 3;
    for (size_t p = 0u; p < n; p++) {
        double w1[3][3], s0[3][4], s1[3][4];
        int b1[3], b[3];
        for (int a = 0; a < 3; a++) {
            b1[a] = d_shape(x1[3u * p + a] / g->d[a], g->tsc, w1[a]);
        }
        if (rho != NULL) {
            for (int k = 0; k < w; k++)
                for (int jj = 0; jj < w; jj++)
                    for (int i = 0; i < w; i++) {
                        const size_t c =
                            ((size_t)d_idx(g, 2, b1[2] + k) * g->n[1] +
                             (size_t)d_idx(g, 1, b1[1] + jj)) *
                                g->n[0] +
                            (size_t)d_idx(g, 0, b1[0] + i);
                        rho[c] += q / dv * w1[0][i] * w1[1][jj] * w1[2][k];
                    }
        }
        if (j == NULL) continue;
        for (int a = 0; a < 3; a++) {
            double w0[3];
            int b0 = d_shape(x0[3u * p + a] / g->d[a], g->tsc, w0);
            const double dl = x1[3u * p + a] - x0[3u * p + a];
            if (dl < -0.5 * g->len[a]) b0 -= g->n[a];
            if (dl > 0.5 * g->len[a]) b0 += g->n[a];
            b[a] = b0 < b1[a] ? b0 : b1[a];
            for (int t = 0; t < 4; t++) s0[a][t] = s1[a][t] = 0.0;
            for (int t = 0; t < w; t++) {
                s0[a][b0 - b[a] + t] = w0[t];
                s1[a][b1[a] - b[a] + t] = w1[a][t];
            }
        }
        double ds[3][4], pc[3][4];
        for (int a = 0; a < 3; a++) {
            double acc = 0.0;
            for (int t = 0; t < E; t++) {
                ds[a][t] = s1[a][t] - s0[a][t];
                acc += ds[a][t];
                pc[a][t] = acc;
            }
        }
        const double qj[3] = {-q / (g->d[1] * g->d[2] * dt),
                              -q / (g->d[0] * g->d[2] * dt),
                              -q / (g->d[0] * g->d[1] * dt)};
        for (int k = 0; k < E; k++)
            for (int jj = 0; jj < E; jj++)
                for (int i = 0; i < E; i++) {
                    const size_t c = ((size_t)d_idx(g, 2, b[2] + k) * g->n[1] +
                                      (size_t)d_idx(g, 1, b[1] + jj)) *
                                         g->n[0] +
                                     (size_t)d_idx(g, 0, b[0] + i);
                    const double ayz = s0[1][jj] * s0[2][k] +
                                       0.5 * (ds[1][jj] * s0[2][k] +
                                              s0[1][jj] * ds[2][k]) +
                                       ds[1][jj] * ds[2][k] / 3.0;
                    const double axz = s0[0][i] * s0[2][k] +
                                       0.5 * (ds[0][i] * s0[2][k] +
                                              s0[0][i] * ds[2][k]) +
                                       ds[0][i] * ds[2][k] / 3.0;
                    const double axy = s0[0][i] * s0[1][jj] +
                                       0.5 * (ds[0][i] * s0[1][jj] +
                                              s0[0][i] * ds[1][jj]) +
                                       ds[0][i] * ds[1][jj] / 3.0;
                    j[c] += qj[0] * pc[0][i] * ayz;
                    j[cells + c] += qj[1] * pc[1][jj] * axz;
                    j[2u * cells + c] += qj[2] * pc[2][k] * axy;
                }
    }
}

static size_t gi(const dgeo *g, int i, int j, int k)
{
    i = ((i % g->n[0]) + g->n[0]) % g->n[0];
    j = ((j % g->n[1]) + g->n[1]) % g->n[1];
    k = ((k % g->n[2]) + g->n[2]) % g->n[2];
    return ((size_t)k * g->n[1] + j) * g->n[0] + i;
}

static void d_yee_b(const dgeo *g, const double *e, double *b, double h)
{
    const size_t cells = (size_t)g->n[0] * g->n[1] * g->n[2];
    const double *ex = e, *ey = e + cells, *ez = e + 2u * cells;
    for (int k = 0; k < g->n[2]; k++)
        for (int j = 0; j < g->n[1]; j++)
            for (int i = 0; i < g->n[0]; i++) {
                const size_t c = gi(g, i, j, k);
                const double cx = (ez[gi(g, i, j + 1, k)] - ez[c]) / g->d[1] -
                                  (ey[gi(g, i, j, k + 1)] - ey[c]) / g->d[2];
                const double cy = (ex[gi(g, i, j, k + 1)] - ex[c]) / g->d[2] -
                                  (ez[gi(g, i + 1, j, k)] - ez[c]) / g->d[0];
                const double cz = (ey[gi(g, i + 1, j, k)] - ey[c]) / g->d[0] -
                                  (ex[gi(g, i, j + 1, k)] - ex[c]) / g->d[1];
                b[c] -= h * cx;
                b[cells + c] -= h * cy;
                b[2u * cells + c] -= h * cz;
            }
}

static void d_yee_e(const dgeo *g, double *e, const double *b,
                    const double *jc, double c2dt, double dte)
{
    const size_t cells = (size_t)g->n[0] * g->n[1] * g->n[2];
    const double *bx = b, *by = b + cells, *bz = b + 2u * cells;
    for (int k = 0; k < g->n[2]; k++)
        for (int j = 0; j < g->n[1]; j++)
            for (int i = 0; i < g->n[0]; i++) {
                const size_t c = gi(g, i, j, k);
                const double cx = (bz[c] - bz[gi(g, i, j - 1, k)]) / g->d[1] -
                                  (by[c] - by[gi(g, i, j, k - 1)]) / g->d[2];
                const double cy = (bx[c] - bx[gi(g, i, j, k - 1)]) / g->d[2] -
                                  (bz[c] - bz[gi(g, i - 1, j, k)]) / g->d[0];
                const double cz = (by[c] - by[gi(g, i - 1, j, k)]) / g->d[0] -
                                  (bx[c] - bx[gi(g, i, j - 1, k)]) / g->d[1];
                e[c] += c2dt * cx - dte * jc[c];
                e[cells + c] += c2dt * cy - dte * jc[cells + c];
                e[2u * cells + c] += c2dt * cz - dte * jc[2u * cells + c];
            }
}

static void d_em_step(const bm_plasma_em_params *p, size_t n, double *x,
                      double *u, double *e, double *b, double *j)
{
    const dgeo g = dgeo_of(&p->grid, p->shape);
    double *xo = dnew(3u * n + 1u);
    for (uint32_t s = 0u; s < p->n_substeps; s++) {
        memcpy(xo, x, 3u * n * sizeof(double));
        for (size_t q = 0u; q < n; q++) {
            double ep[3], bp[3];
            d_fields(&g, e, b, NULL, xo + 3u * q, ep, bp);
            d_push(x + 3u * q, u + 3u * q, ep, bp, p->q, p->m, p->dt, p->c,
                   p->pusher == BM_PLASMA_VAY, &g);
        }
        d_deposit(&g, n, xo, x, p->q, p->dt, NULL, j);
        d_yee_b(&g, e, b, 0.5 * p->dt);
        d_yee_e(&g, e, b, j, (double)p->c * p->c * p->dt, p->dt / p->eps0);
        d_yee_b(&g, e, b, 0.5 * p->dt);
    }
    free(xo);
}

// In-place radix-2 complex FFT of n points with stride.
static void d_fft1(double *re, double *im, int n, size_t stride, int inv)
{
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double t = re[i * stride];
            re[i * stride] = re[j * stride];
            re[j * stride] = t;
            t = im[i * stride];
            im[i * stride] = im[j * stride];
            im[j * stride] = t;
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        const double ang = (inv ? 2.0 : -2.0) * PI_D / len;
        for (int i = 0; i < n; i += len) {
            for (int k = 0; k < len / 2; k++) {
                const double wr = cos(ang * k), wi = sin(ang * k);
                const size_t a = (size_t)(i + k) * stride;
                const size_t bb = (size_t)(i + k + len / 2) * stride;
                const double xr = re[bb] * wr - im[bb] * wi;
                const double xi = re[bb] * wi + im[bb] * wr;
                re[bb] = re[a] - xr;
                im[bb] = im[a] - xi;
                re[a] += xr;
                im[a] += xi;
            }
        }
    }
}

static void d_fft3(const dgeo *g, double *re, double *im, int inv)
{
    const int nx = g->n[0], ny = g->n[1], nz = g->n[2];
    for (int k = 0; k < nz; k++)
        for (int j = 0; j < ny; j++) {
            const size_t o = ((size_t)k * ny + j) * nx;
            d_fft1(re + o, im + o, nx, 1u, inv);
        }
    for (int k = 0; k < nz; k++)
        for (int i = 0; i < nx; i++) {
            const size_t o = (size_t)k * ny * nx + i;
            d_fft1(re + o, im + o, ny, (size_t)nx, inv);
        }
    for (int j = 0; j < ny; j++)
        for (int i = 0; i < nx; i++) {
            const size_t o = (size_t)j * nx + i;
            d_fft1(re + o, im + o, nz, (size_t)nx * ny, inv);
        }
}

static void d_poisson(const dgeo *g, const double *rho, double eps0,
                      double *phi)
{
    const size_t cells = (size_t)g->n[0] * g->n[1] * g->n[2];
    double *re = dnew(cells), *im = dnew(cells);
    memcpy(re, rho, cells * sizeof(double));
    d_fft3(g, re, im, 0);
    for (int k = 0; k < g->n[2]; k++)
        for (int j = 0; j < g->n[1]; j++)
            for (int i = 0; i < g->n[0]; i++) {
                const size_t c = gi(g, i, j, k);
                const int kk[3] = {i, j, k};
                double k2 = 0.0;
                for (int a = 0; a < 3; a++) {
                    const double s = 2.0 * sin(PI_D * kk[a] / g->n[a]) / g->d[a];
                    k2 += s * s;
                }
                const double sc = k2 > 0.0 ? 1.0 / (eps0 * k2) : 0.0;
                re[c] *= sc;
                im[c] *= sc;
            }
    d_fft3(g, re, im, 1);
    for (size_t c = 0u; c < cells; c++) phi[c] = re[c] / (double)cells;
    free(re);
    free(im);
}

static void d_grad(const dgeo *g, const double *phi, double *e)
{
    const size_t cells = (size_t)g->n[0] * g->n[1] * g->n[2];
    for (int k = 0; k < g->n[2]; k++)
        for (int j = 0; j < g->n[1]; j++)
            for (int i = 0; i < g->n[0]; i++) {
                const size_t c = gi(g, i, j, k);
                e[c] = (phi[c] - phi[gi(g, i + 1, j, k)]) / g->d[0];
                e[cells + c] = (phi[c] - phi[gi(g, i, j + 1, k)]) / g->d[1];
                e[2u * cells + c] = (phi[c] - phi[gi(g, i, j, k + 1)]) / g->d[2];
            }
}

static void d_es_step(const bm_plasma_es_params *p, size_t n, double *x,
                      double *u, double *rho, double *phi, double *e)
{
    const dgeo g = dgeo_of(&p->grid, p->shape);
    const double bu[3] = {p->b_ext[0], p->b_ext[1], p->b_ext[2]};
    for (uint32_t s = 0u; s < p->n_substeps; s++) {
        d_deposit(&g, n, NULL, x, p->q, p->dt, rho, NULL);
        d_poisson(&g, rho, p->eps0, phi);
        d_grad(&g, phi, e);
        for (size_t q = 0u; q < n; q++) {
            double ep[3], bp[3];
            d_fields(&g, e, NULL, bu, x + 3u * q, ep, bp);
            d_push(x + 3u * q, u + 3u * q, ep, bp, p->q, p->m, p->dt, p->c,
                   p->pusher == BM_PLASMA_VAY, &g);
        }
    }
}

// Takizuka-Abe in double with the engine's pairing and random numbers.
static void philox(const uint32_t *ctr, const uint32_t *key, uint32_t *out)
{
    uint32_t c0 = ctr[0], c1 = ctr[1], c2 = ctr[2], c3 = ctr[3];
    uint32_t k0 = key[0], k1 = key[1];
    for (int r = 0; r < 10; r++) {
        const uint64_t p0 = (uint64_t)0xD2511F53u * c0;
        const uint64_t p1 = (uint64_t)0xCD9E8D57u * c2;
        const uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        const uint32_t n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        c1 = (uint32_t)p1;
        c3 = (uint32_t)p0;
        c0 = n0;
        c2 = n2;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

static uint32_t gcd32(uint32_t a, uint32_t b)
{
    while (b != 0u) {
        const uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static void d_pair(double *a, double *b, double vs, const uint32_t *r)
{
    const double gx = a[0] - b[0], gy = a[1] - b[1], gz = a[2] - b[2];
    const double g = sqrt(gx * gx + gy * gy + gz * gz);
    if (!(g > 0.0)) return;
    double var = vs / (g * g * g);
    if (!(var <= 1e30)) var = 1e30;
    const double u1 = (double)((r[0] >> 8) + 1u) * 0x1.0p-24;
    const double u2 = (double)(r[1] >> 8) * 0x1.0p-24;
    const double u3 = (double)(r[2] >> 8) * 0x1.0p-24;
    const double z = sqrt(-2.0 * log(u1)) * cos(2.0 * PI_D * u2);
    const double dl = z * sqrt(var), d2 = dl * dl;
    const double st = 2.0 * dl / (1.0 + d2), omc = 2.0 * d2 / (1.0 + d2);
    const double sc = st * cos(2.0 * PI_D * u3), ss = st * sin(2.0 * PI_D * u3);
    const double gp = sqrt(gx * gx + gy * gy);
    double dg[3];
    if (gp > 0.0) {
        dg[0] = gx * gz / gp * sc - gy * g / gp * ss - gx * omc;
        dg[1] = gy * gz / gp * sc + gx * g / gp * ss - gy * omc;
        dg[2] = -gp * sc - gz * omc;
    } else {
        dg[0] = g * sc;
        dg[1] = g * ss;
        dg[2] = -g * omc;
    }
    for (int k = 0; k < 3; k++) {
        a[k] += 0.5 * dg[k];
        b[k] -= 0.5 * dg[k];
    }
}

static uint32_t d_cell(const bm_plasma_grid *g, const float *x)
{
    const double d[3] = {g->dx, g->dy, g->dz};
    const uint32_t n[3] = {g->nx, g->ny, g->nz};
    uint32_t c[3];
    for (int a = 0; a < 3; a++) {
        int i = (int)floorf(x[a] * (float)(1.0 / d[a]));
        if (i >= (int)n[a]) i = (int)n[a] - 1;
        if (i < 0) i = 0;
        c[a] = (uint32_t)i;
    }
    return (c[2] * n[1] + c[1]) * n[0] + c[0];
}

static void d_collide(const bm_plasma_collide_params *p, uint32_t n,
                      const float *x, double *u)
{
    const bm_plasma_grid *g = &p->grid;
    const double dv = (double)g->dx * g->dy * g->dz;
    const double q = fabs((double)p->q), m = p->m, e0 = p->eps0;
    const double k0 =
        q * q * q * q * p->weight * p->dt / (2.0 * PI_D * e0 * e0 * m * m * dv);
    const double c0 = log(12.0 * PI_D) + 1.5 * log(e0) + 1.5 * log(m / 3.0) -
                      3.0 * log(q) - 0.5 * log((double)p->weight / dv);
    const uint32_t key[2] = {(uint32_t)p->seed, (uint32_t)(p->seed >> 32)};
    uint32_t h = 0u;
    while (h < n) {
        const uint32_t c = d_cell(g, x + 3u * h);
        uint32_t e = h + 1u;
        while (e < n && d_cell(g, x + 3u * e) == c) e++;
        const uint32_t cnt = e - h;
        double *uc = u + 3u * h;
        if (cnt >= 2u) {
            double ln = p->coulomb_log;
            if (ln <= 0.0) {
                double mean[3] = {0, 0, 0}, s = 0.0;
                for (uint32_t i = 0u; i < cnt; i++)
                    for (int a = 0; a < 3; a++) mean[a] += uc[3u * i + a];
                for (int a = 0; a < 3; a++) mean[a] /= cnt;
                for (uint32_t i = 0u; i < cnt; i++)
                    for (int a = 0; a < 3; a++) {
                        const double d = uc[3u * i + a] - mean[a];
                        s += d * d;
                    }
                ln = 2.0;
                if (s > 0.0) {
                    ln = c0 + 1.5 * log(s / cnt) - 0.5 * log((double)cnt);
                    if (!(ln >= 2.0)) ln = 2.0;
                }
            }
            const double vs = k0 * cnt * ln;
            uint32_t r[4];
            const uint32_t pc[4] = {c, 0xFFFFFFFFu, p->step, 0u};
            philox(pc, key, r);
            uint32_t a = 1u + r[0] % (cnt - 1u);
            while (gcd32(a, cnt) != 1u) a = a + 1u == cnt ? 1u : a + 1u;
            const uint32_t bb = r[1] % cnt;
#define RK(k) ((uint32_t)(((uint64_t)a * (k) + bb) % cnt))
            uint32_t pair = 0u, rank = 0u;
            if (cnt & 1u) {
                const uint32_t tri[3][2] = {{0, 1}, {1, 2}, {2, 0}};
                for (int t = 0; t < 3; t++) {
                    const uint32_t ctr[4] = {c, pair, p->step, 0u};
                    philox(ctr, key, r);
                    d_pair(uc + 3u * RK(tri[t][0]), uc + 3u * RK(tri[t][1]),
                           0.5 * vs, r);
                    pair++;
                }
                rank = 3u;
            }
            for (; rank + 1u < cnt; rank += 2u) {
                const uint32_t ctr[4] = {c, pair, p->step, 0u};
                philox(ctr, key, r);
                d_pair(uc + 3u * RK(rank), uc + 3u * RK(rank + 1u), vs, r);
                pair++;
            }
#undef RK
        }
        h = e;
    }
}

// ---------------------------------------------------------------------------
// Scenes
// ---------------------------------------------------------------------------

typedef struct scene {
    bm_plasma_grid g;
    uint32_t n;
    float *x, *u, *e, *b;
} scene;

static void rand_pos(uint64_t *s, const bm_plasma_grid *g, float *x)
{
    const double len[3] = {g->nx * (double)g->dx, g->ny * (double)g->dy,
                           g->nz * (double)g->dz};
    for (int a = 0; a < 3; a++) {
        x[a] = (float)(rng_u01(s) * len[a]);
        if (x[a] >= (float)len[a]) x[a] = 0.0f;
    }
}

static void scene_make(scene *sc, uint32_t n, bm_plasma_grid g, double umax,
                       double fe, double fb, uint64_t seed)
{
    memset(sc, 0, sizeof *sc);
    uint64_t s = seed_of(seed);
    sc->g = g;
    sc->n = n;
    sc->x = fnew(3u * (size_t)n + 1u);
    sc->u = fnew(3u * (size_t)n + 1u);
    const size_t cells = cells_of(&g);
    sc->e = fnew(3u * cells);
    sc->b = fnew(3u * cells);
    for (uint32_t p = 0u; p < n; p++) {
        rand_pos(&s, &g, sc->x + 3u * p);
        for (int a = 0; a < 3; a++) sc->u[3u * p + a] = (float)(umax * rng_sym(&s));
    }
    for (size_t c = 0u; c < 3u * cells; c++) {
        sc->e[c] = (float)(fe * rng_sym(&s));
        sc->b[c] = (float)(fb * rng_sym(&s));
    }
}

static void scene_free(scene *sc)
{
    free(sc->x);
    free(sc->u);
    free(sc->e);
    free(sc->b);
    memset(sc, 0, sizeof *sc);
}

static bm_plasma_push_params push_of(bm_plasma_grid g, bm_plasma_shape sh,
                                     bm_plasma_pusher pu, float c, int fused)
{
    bm_plasma_push_params p;
    memset(&p, 0, sizeof p);
    p.grid = g;
    p.shape = sh;
    p.pusher = pu;
    p.q = -1.0f;
    p.m = 1.0f;
    p.dt = 0.05f;
    p.c = c;
    p.flags = fused ? BM_PLASMA_PUSH_GATHER : 0u;
    return p;
}

// ---------------------------------------------------------------------------
// Validators and guards
// ---------------------------------------------------------------------------

static int test_validators(void)
{
    bm_plasma_grid g = grid_of(8u, 8u, 8u, 1.0f, BM_PLASMA_PERIODIC);
    CHECK(bm_plasma_grid_check(&g) == BM_OK, "grid ok");
    CHECK(bm_plasma_grid_check(NULL) == BM_ERR_ARG, "grid null");
    bm_plasma_grid b = g;
    b.nx = 3u;
    CHECK(bm_plasma_grid_check(&b) == BM_ERR_RANGE, "grid small");
    b = g;
    b.dy = NAN;
    CHECK(bm_plasma_grid_check(&b) == BM_ERR_NONFINITE, "grid nan");
    b = g;
    b.bc = (bm_plasma_bc)7;
    CHECK(bm_plasma_grid_check(&b) == BM_ERR_ARG, "grid bc");
    b = g;
    b.nx = b.ny = b.nz = 1024u;
    CHECK(bm_plasma_grid_check(&b) == BM_ERR_RANGE, "grid cells");

    bm_plasma_gather_params gp = {g, BM_PLASMA_TSC, 0u, 0u};
    CHECK(bm_plasma_gather_params_check(&gp) == BM_OK, "gather ok");
    gp.shape = (bm_plasma_shape)3;
    CHECK(bm_plasma_gather_params_check(&gp) == BM_ERR_ARG, "gather shape");
    gp.shape = BM_PLASMA_CIC;
    gp.threads = 17u;
    CHECK(bm_plasma_gather_params_check(&gp) == BM_ERR_RANGE, "threads");

    bm_plasma_push_params pp = push_of(g, BM_PLASMA_CIC, BM_PLASMA_BORIS, 1.0f, 1);
    CHECK(bm_plasma_push_params_check(&pp) == BM_OK, "push ok");
    pp.m = 0.0f;
    CHECK(bm_plasma_push_params_check(&pp) == BM_ERR_RANGE, "push m");
    pp.m = 1.0f;
    pp.c = -1.0f;
    CHECK(bm_plasma_push_params_check(&pp) == BM_ERR_RANGE, "push c");
    pp.c = 1.0f;
    pp.flags = 8u;
    CHECK(bm_plasma_push_params_check(&pp) == BM_ERR_ARG, "push flags");
    pp.flags = 0u;
    pp.q = INFINITY;
    CHECK(bm_plasma_push_params_check(&pp) == BM_ERR_NONFINITE, "push q");
    pp.q = 1.0f;
    pp.pusher = (bm_plasma_pusher)5;
    CHECK(bm_plasma_push_params_check(&pp) == BM_ERR_ARG, "pusher");

    bm_plasma_deposit_params dp = {g, BM_PLASMA_TSC, 1.0f, 1.0f, 0u, 0u};
    CHECK(bm_plasma_deposit_params_check(&dp) == BM_OK, "deposit ok");
    dp.grid.bc = BM_PLASMA_REFLECT;
    CHECK(bm_plasma_deposit_params_check(&dp) == BM_ERR_ARG, "deposit bc");
    dp.grid.bc = BM_PLASMA_PERIODIC;
    dp.dt = 0.0f;
    CHECK(bm_plasma_deposit_params_check(&dp) == BM_ERR_RANGE, "deposit dt");

    bm_plasma_em_params ep;
    memset(&ep, 0, sizeof ep);
    ep.grid = g;
    ep.shape = BM_PLASMA_CIC;
    ep.pusher = BM_PLASMA_BORIS;
    ep.q = -1.0f;
    ep.m = 1.0f;
    ep.dt = 0.3f;
    ep.c = 1.0f;
    ep.eps0 = 1.0f;
    ep.n_substeps = 1u;
    CHECK(bm_plasma_em_params_check(&ep) == BM_OK, "em ok");
    ep.dt = 1.0f;
    CHECK(bm_plasma_em_params_check(&ep) == BM_ERR_RANGE, "em cfl");
    ep.dt = 0.3f;
    ep.c = 0.0f;
    CHECK(bm_plasma_em_params_check(&ep) == BM_ERR_RANGE, "em c");
    ep.c = 1.0f;
    ep.n_substeps = 0u;
    CHECK(bm_plasma_em_params_check(&ep) == BM_ERR_RANGE, "em substeps");

    bm_plasma_es_params sp;
    memset(&sp, 0, sizeof sp);
    sp.grid = g;
    sp.shape = BM_PLASMA_TSC;
    sp.pusher = BM_PLASMA_BORIS;
    sp.q = -1.0f;
    sp.m = 1.0f;
    sp.dt = 0.1f;
    sp.eps0 = 1.0f;
    sp.n_substeps = 2u;
    CHECK(bm_plasma_es_params_check(&sp) == BM_OK, "es ok");
    sp.grid.nx = 12u;
    CHECK(bm_plasma_es_params_check(&sp) == BM_ERR_RANGE, "es pow2");
    sp.grid.nx = 8u;
    sp.b_ext[1] = NAN;
    CHECK(bm_plasma_es_params_check(&sp) == BM_ERR_NONFINITE, "es bext");

    bm_plasma_collide_params cp;
    memset(&cp, 0, sizeof cp);
    cp.grid = g;
    cp.q = 1.0f;
    cp.m = 1.0f;
    cp.weight = 1.0f;
    cp.dt = 0.1f;
    cp.eps0 = 1.0f;
    CHECK(bm_plasma_collide_params_check(&cp) == BM_OK, "collide ok");
    cp.coulomb_log = 1.0f;
    CHECK(bm_plasma_collide_params_check(&cp) == BM_ERR_RANGE, "collide lnL");
    cp.coulomb_log = 10.0f;
    cp.q = 0.0f;
    CHECK(bm_plasma_collide_params_check(&cp) == BM_ERR_RANGE, "collide q");
    return 0;
}

static int test_guards(void)
{
    scene sc;
    bm_plasma_grid g = grid_of(8u, 6u, 5u, 0.5f, BM_PLASMA_PERIODIC);
    scene_make(&sc, 64u, g, 0.1, 0.1, 0.1, 11u);
    float *ep = fnew(3u * 64u), *bp = fnew(3u * 64u);
    bm_plasma_gather_params gp = {g, BM_PLASMA_CIC, 0u, 0u};
    CHECK(bm_cpu_plasma_gather_fields_f32(64u, sc.x, sc.e, sc.b, ep, bp, &gp,
                                          NULL) == BM_OK,
          "gather ok");
    CHECK(bm_cpu_plasma_gather_fields_f32(64u, NULL, sc.e, sc.b, ep, bp, &gp,
                                          NULL) == BM_ERR_ARG,
          "gather null");
    CHECK(bm_cpu_plasma_gather_fields_f32(64u, sc.x, sc.e, sc.b, sc.x, bp, &gp,
                                          NULL) == BM_ERR_ARG,
          "gather alias");
    CHECK(bm_cpu_plasma_gather_fields_f32(0u, NULL, NULL, NULL, NULL, NULL, &gp,
                                          NULL) == BM_OK,
          "gather n=0");
    // NONFINITE outranks RANGE regardless of order.
    float *x2 = fdup(sc.x, 3u * 64u);
    x2[3] = -1.0f;
    CHECK(bm_cpu_plasma_gather_fields_f32(64u, x2, sc.e, sc.b, ep, bp, &gp,
                                          NULL) == BM_ERR_RANGE,
          "gather range");
    x2[150] = NAN;
    CHECK(bm_cpu_plasma_gather_fields_f32(64u, x2, sc.e, sc.b, ep, bp, &gp,
                                          NULL) == BM_ERR_NONFINITE,
          "gather nonfinite > range");
    for (uint32_t t = 1u; t <= 4u; t++) {
        gp.threads = t;
        CHECK(bm_cpu_plasma_gather_fields_f32(64u, x2, sc.e, sc.b, ep, bp, &gp,
                                              NULL) == BM_ERR_NONFINITE,
              "gather priority threads %u", t);
    }
    gp.threads = 0u;
    bm_plasma_push_params pp =
        push_of(g, BM_PLASMA_CIC, BM_PLASMA_BORIS, 1.0f, 0);
    float *xo = fnew(3u * 64u), *uo = fnew(3u * 64u);
    CHECK(bm_cpu_plasma_boris_push_f32(64u, sc.x, sc.u, ep, bp, sc.x, sc.u, &pp,
                                       NULL) == BM_OK,
          "push in place");
    CHECK(bm_cpu_plasma_boris_push_f32(64u, sc.x, sc.u, ep, bp, sc.u, uo, &pp,
                                       NULL) == BM_ERR_ARG,
          "push cross alias");
    float *u2 = fdup(sc.u, 3u * 64u);
    u2[7] = 2e18f;
    CHECK(bm_cpu_plasma_boris_push_f32(64u, sc.x, u2, ep, bp, xo, uo, &pp,
                                       NULL) == BM_ERR_RANGE,
          "push u range");
    u2[100] = INFINITY;
    CHECK(bm_cpu_plasma_boris_push_f32(64u, sc.x, u2, ep, bp, xo, uo, &pp,
                                       NULL) == BM_ERR_NONFINITE,
          "push priority");
    bm_plasma_deposit_params dp = {g, BM_PLASMA_TSC, 1.0f, 1.0f, 0u, 0u};
    float *rho = fnew(cells_of(&g)), *jj = fnew(3u * cells_of(&g));
    CHECK(bm_cpu_plasma_deposit_f32(64u, NULL, sc.x, NULL, NULL, &dp) ==
              BM_ERR_ARG,
          "deposit none");
    CHECK(bm_cpu_plasma_deposit_f32(64u, NULL, sc.x, rho, jj, &dp) ==
              BM_ERR_ARG,
          "deposit j without x0");
    float *x3 = fdup(sc.x, 3u * 64u);
    x3[0] += 0.9f;
    if (x3[0] >= 4.0f) x3[0] -= 4.0f;
    x3[0] = sc.x[0] + 1.2f > 4.0f ? sc.x[0] - 1.2f : sc.x[0] + 1.2f;
    CHECK(bm_cpu_plasma_deposit_f32(64u, sc.x, x3, rho, jj, &dp) ==
              BM_ERR_RANGE,
          "deposit too far");
    free(x2);
    free(x3);
    free(u2);
    free(ep);
    free(bp);
    free(xo);
    free(uo);
    free(rho);
    free(jj);
    scene_free(&sc);
    return 0;
}

// ---------------------------------------------------------------------------
// Gather
// ---------------------------------------------------------------------------

static int test_gather_parity(void)
{
    static const bm_plasma_bc bcs[2] = {BM_PLASMA_PERIODIC, BM_PLASMA_REFLECT};
    static const bm_plasma_shape shs[2] = {BM_PLASMA_CIC, BM_PLASMA_TSC};
    for (int bi = 0; bi < 2; bi++) {
        for (int si = 0; si < 2; si++) {
            scene sc;
            const bm_plasma_grid g = grid_of(12u, 10u, 7u, 0.25f, bcs[bi]);
            scene_make(&sc, 4099u, g, 0.0, 1.0, 2.0, 100u + bi * 2 + si);
            const uint32_t n = sc.n;
            float *ep = fnew(3u * n), *bp = fnew(3u * n);
            bm_plasma_gather_params gp = {g, shs[si], 0u, 0u};
            bm_plasma_info info;
            CHECK(bm_cpu_plasma_gather_fields_f32(n, sc.x, sc.e, sc.b, ep, bp,
                                                  &gp, &info) == BM_OK,
                  "gather");
            const dgeo dg = dgeo_of(&g, shs[si]);
            const size_t cells = cells_of(&g);
            double *de = dfrom(sc.e, 3u * cells), *db = dfrom(sc.b, 3u * cells);
            double *re = dnew(3u * n), *rb = dnew(3u * n);
            double me = 0.0, mb = 0.0;
            for (uint32_t p = 0u; p < n; p++) {
                double x[3] = {sc.x[3u * p], sc.x[3u * p + 1u], sc.x[3u * p + 2u]};
                d_fields(&dg, de, db, NULL, x, re + 3u * p, rb + 3u * p);
                me = fmax(me, sqrt(d_dot(re + 3u * p, re + 3u * p)));
                mb = fmax(mb, sqrt(d_dot(rb + 3u * p, rb + 3u * p)));
            }
            CHECK(rel_l2(ep, re, 3u * n) < 1e-5 && rel_l2(bp, rb, 3u * n) < 1e-5,
                  "gather parity bc %d shape %d: %.3g %.3g", bi, si,
                  rel_l2(ep, re, 3u * n), rel_l2(bp, rb, 3u * n));
            CHECK(fabs(info.max_e - me) <= 1e-5 * me &&
                      fabs(info.max_b - mb) <= 1e-5 * mb && info.cpu_items == n,
                  "gather info");
            free(de);
            free(db);
            free(re);
            free(rb);
            free(ep);
            free(bp);
            scene_free(&sc);
        }
    }
    return 0;
}

// Partition of unity, constant fields, and linear fields away from the wrap.
static int test_gather_reproduction(void)
{
    static const bm_plasma_shape shs[2] = {BM_PLASMA_CIC, BM_PLASMA_TSC};
    for (int si = 0; si < 2; si++) {
        const bm_plasma_grid g = grid_of(16u, 12u, 10u, 0.5f, BM_PLASMA_REFLECT);
        const size_t cells = cells_of(&g);
        float *e = fnew(3u * cells), *b = fnew(3u * cells);
        // Partition of unity and constants: every component constant.
        for (int a = 0; a < 3; a++) {
            for (size_t c = 0u; c < cells; c++) {
                e[a * cells + c] = 1.0f + (float)a;
                b[a * cells + c] = -2.0f + 0.5f * (float)a;
            }
        }
        uint64_t s = seed_of(200u + si);
        const uint32_t n = 2048u;
        float *x = fnew(3u * n), *ep = fnew(3u * n), *bp = fnew(3u * n);
        for (uint32_t p = 0u; p < n; p++) rand_pos(&s, &g, x + 3u * p);
        bm_plasma_gather_params gp = {g, shs[si], 0u, 0u};
        CHECK(bm_cpu_plasma_gather_fields_f32(n, x, e, b, ep, bp, &gp, NULL) ==
                  BM_OK,
              "gather const");
        double mx = 0.0;
        for (uint32_t p = 0u; p < n; p++) {
            for (int a = 0; a < 3; a++) {
                mx = fmax(mx, fabs(ep[3u * p + a] - (1.0 + a)));
                mx = fmax(mx, fabs(bp[3u * p + a] - (-2.0 + 0.5 * a)));
            }
        }
        CHECK(mx < 1e-6, "constant reproduction shape %d: %.3g", si, mx);
        // Linear fields at each component's own staggered positions.
        const double d[3] = {g.dx, g.dy, g.dz};
        const double gr[3] = {0.7, -1.3, 0.4};
        for (int comp = 0; comp < 6; comp++) {
            float *f = comp < 3 ? e + comp * cells : b + (comp - 3) * cells;
            for (uint32_t k = 0u; k < g.nz; k++)
                for (uint32_t j = 0u; j < g.ny; j++)
                    for (uint32_t i = 0u; i < g.nx; i++) {
                        const uint32_t ii[3] = {i, j, k};
                        double v = 0.25;
                        for (int a = 0; a < 3; a++) {
                            v += gr[a] * (ii[a] + 0.5 * g_stag[comp][a]) * d[a];
                        }
                        f[((size_t)k * g.ny + j) * g.nx + i] = (float)v;
                    }
        }
        // Interior positions: the whole stencil inside the grid.
        for (uint32_t p = 0u; p < n; p++) {
            for (int a = 0; a < 3; a++) {
                const uint32_t na = a == 0 ? g.nx : (a == 1 ? g.ny : g.nz);
                x[3u * p + a] =
                    (float)((2.5 + rng_u01(&s) * (na - 5.0)) * d[a]);
            }
        }
        CHECK(bm_cpu_plasma_gather_fields_f32(n, x, e, b, ep, bp, &gp, NULL) ==
                  BM_OK,
              "gather linear");
        mx = 0.0;
        double scale = 0.0;
        for (uint32_t p = 0u; p < n; p++) {
            double v = 0.25;
            for (int a = 0; a < 3; a++) v += gr[a] * x[3u * p + a];
            for (int a = 0; a < 3; a++) {
                mx = fmax(mx, fabs(ep[3u * p + a] - v));
                mx = fmax(mx, fabs(bp[3u * p + a] - v));
            }
            scale = fmax(scale, fabs(v));
        }
        CHECK(mx < 2e-6 * fmax(1.0, scale), "linear reproduction shape %d: %.3g",
              si, mx);
        // Partition of unity of the double weights.
        for (int t = 0; t < 1000; t++) {
            double w[3];
            const double sv = rng_u01(&s) * 9.0 - 0.5;
            d_shape(sv, si == 1, w);
            const double sum = w[0] + w[1] + (si == 1 ? w[2] : 0.0);
            CHECK(fabs(sum - 1.0) < 1e-15, "partition of unity");
        }
        free(e);
        free(b);
        free(x);
        free(ep);
        free(bp);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Pushers
// ---------------------------------------------------------------------------

static int test_push_parity(void)
{
    static const bm_plasma_bc bcs[2] = {BM_PLASMA_PERIODIC, BM_PLASMA_REFLECT};
    for (int bi = 0; bi < 2; bi++)
        for (int vay = 0; vay < 2; vay++)
            for (int rel = 0; rel < 2; rel++)
                for (int fused = 0; fused < 2; fused++) {
                    scene sc;
                    const bm_plasma_grid g = grid_of(10u, 9u, 8u, 0.2f, bcs[bi]);
                    const uint32_t n = 4097u;
                    scene_make(&sc, n, g, rel ? 3.0 : 0.5, 2.0, 3.0,
                               300u + bi * 8 + vay * 4 + rel * 2 + fused);
                    const bm_plasma_shape sh = fused ? BM_PLASMA_TSC : BM_PLASMA_CIC;
                    bm_plasma_push_params pp = push_of(
                        g, sh, vay ? BM_PLASMA_VAY : BM_PLASMA_BORIS,
                        rel ? 1.0f : 0.0f, fused);
                    pp.dt = 0.02f;
                    float *ep = fnew(3u * n), *bp = fnew(3u * n);
                    uint64_t s = seed_of(400u + bi);
                    for (uint32_t i = 0u; i < 3u * n; i++) {
                        ep[i] = (float)(2.0 * rng_sym(&s));
                        bp[i] = (float)(3.0 * rng_sym(&s));
                    }
                    float *xo = fnew(3u * n), *uo = fnew(3u * n);
                    bm_plasma_info info;
                    const float *fe = fused ? sc.e : ep, *fb = fused ? sc.b : bp;
                    CHECK(bm_cpu_plasma_boris_push_f32(n, sc.x, sc.u, fe, fb, xo,
                                                       uo, &pp, &info) == BM_OK,
                          "push");
                    const dgeo dg = dgeo_of(&g, sh);
                    const size_t cells = cells_of(&g);
                    double *de = dfrom(sc.e, 3u * cells), *db = dfrom(sc.b, 3u * cells);
                    double *rx = dfrom(sc.x, 3u * n), *ru = dfrom(sc.u, 3u * n);
                    double mu = 0.0;
                    for (uint32_t p = 0u; p < n; p++) {
                        double e3[3], b3[3];
                        if (fused) {
                            d_fields(&dg, de, db, NULL, rx + 3u * p, e3, b3);
                        } else {
                            for (int a = 0; a < 3; a++) {
                                e3[a] = ep[3u * p + a];
                                b3[a] = bp[3u * p + a];
                            }
                        }
                        d_push(rx + 3u * p, ru + 3u * p, e3, b3, pp.q, pp.m, pp.dt,
                               pp.c, vay, &dg);
                        mu = fmax(mu, sqrt(d_dot(ru + 3u * p, ru + 3u * p)));
                    }
                    // Positions compare modulo the periodic wrap.
                    if (bcs[bi] == BM_PLASMA_PERIODIC) {
                        for (uint32_t p = 0u; p < n; p++)
                            for (int a = 0; a < 3; a++) {
                                const double L = dg.len[a];
                                double d = xo[3u * p + a] - rx[3u * p + a];
                                if (d > 0.5 * L) rx[3u * p + a] += L;
                                if (d < -0.5 * L) rx[3u * p + a] -= L;
                            }
                    }
                    CHECK(rel_l2(xo, rx, 3u * n) < 1e-5 && rel_l2(uo, ru, 3u * n) < 1e-5,
                          "push parity bc %d vay %d rel %d fused %d: x %.3g u %.3g",
                          bi, vay, rel, fused, rel_l2(xo, rx, 3u * n),
                          rel_l2(uo, ru, 3u * n));
                    CHECK(fabs(info.max_u - mu) <= 1e-5 * mu, "push max_u");
                    free(de);
                    free(db);
                    free(rx);
                    free(ru);
                    free(ep);
                    free(bp);
                    free(xo);
                    free(uo);
                    scene_free(&sc);
                }
    return 0;
}

// One particle in a uniform field, pushed with pre-gathered fields.
static int push1(bm_plasma_push_params *pp, float *x, float *u, const float *e,
                 const float *b)
{
    return bm_cpu_plasma_boris_push_f32(1u, x, u, e, b, x, u, pp, NULL) !=
           BM_OK;
}

// |u| is invariant under a pure magnetic rotation: 1000 steps, every step's
// |u^(n+1)| against |u^n|, classical and relativistic, Boris and Vay.
static int test_pure_b_energy(void)
{
    const bm_plasma_grid g = grid_of(8u, 8u, 8u, 1.0f, BM_PLASMA_PERIODIC);
    for (int vay = 0; vay < 2; vay++)
        for (int rel = 0; rel < 2; rel++) {
            bm_plasma_push_params pp = push_of(g, BM_PLASMA_CIC,
                                               vay ? BM_PLASMA_VAY : BM_PLASMA_BORIS,
                                               rel ? 1.0f : 0.0f, 0);
            pp.dt = 0.1f;
            float x[3] = {4.0f, 4.0f, 4.0f};
            float u[3] = {rel ? 2.0f : 0.3f, rel ? -1.0f : 0.1f, 0.5f};
            const float e[3] = {0.0f, 0.0f, 0.0f};
            const float b[3] = {0.3f, -0.4f, 1.2f};
            const double u0 = sqrt((double)u[0] * u[0] + (double)u[1] * u[1] +
                                   (double)u[2] * u[2]);
            double prev = u0, worst = 0.0;
            for (int it = 0; it < 1000; it++) {
                CHECK(push1(&pp, x, u, e, b) == 0, "push1");
                const double un = sqrt((double)u[0] * u[0] + (double)u[1] * u[1] +
                                       (double)u[2] * u[2]);
                worst = fmax(worst, fabs(un - prev) / u0);
                prev = un;
            }
            CHECK(worst < 1e-6, "pure B |u| step drift vay %d rel %d: %.3g", vay,
                  rel, worst);
            CHECK(fabs(prev - u0) / u0 < 1e-5, "pure B |u| 1000-step drift %.3g",
                  fabs(prev - u0) / u0);
        }
    return 0;
}

// Larmor radius r_L = |u_perp| m / (|q| B) and cyclotron frequency
// w_c = |q| B / (gamma m), classical and relativistic, against the Boris
// rotation angle 2 atan(w_c dt / 2) per step.
static int test_larmor(void)
{
    const bm_plasma_grid g = grid_of(64u, 64u, 8u, 1.0f, BM_PLASMA_PERIODIC);
    for (int rel = 0; rel < 2; rel++) {
        bm_plasma_push_params pp =
            push_of(g, BM_PLASMA_CIC, BM_PLASMA_BORIS, rel ? 1.0f : 0.0f, 0);
        const double B = 0.5, q = 1.0, m = 1.0;
        pp.q = (float)q;
        pp.m = (float)m;
        const double up = rel ? 3.0 : 0.4;
        const double gam = rel ? sqrt(1.0 + up * up) : 1.0;
        const double wc = q * B / (gam * m);
        pp.dt = (float)(0.005 / wc);
        float x[3] = {32.0f, 32.0f, 4.0f};
        float u[3] = {(float)up, 0.0f, 0.0f};
        const float e[3] = {0.0f, 0.0f, 0.0f};
        const float b[3] = {0.0f, 0.0f, (float)B};
        double xmin = 1e30, xmax = -1e30, ymin = 1e30, ymax = -1e30;
        double ang = 0.0, prev = atan2(u[1], u[0]);
        const int steps = (int)ceil(2.0 * PI_D / (wc * pp.dt)) * 2;
        for (int it = 0; it < steps; it++) {
            CHECK(push1(&pp, x, u, e, b) == 0, "larmor push");
            xmin = fmin(xmin, x[0]);
            xmax = fmax(xmax, x[0]);
            ymin = fmin(ymin, x[1]);
            ymax = fmax(ymax, x[1]);
            const double a = atan2(u[1], u[0]);
            double d = a - prev;
            if (d > PI_D) d -= 2.0 * PI_D;
            if (d < -PI_D) d += 2.0 * PI_D;
            ang += d;
            prev = a;
        }
        const double rl = up * m / (q * B);
        const double r = 0.25 * ((xmax - xmin) + (ymax - ymin));
        CHECK(fabs(r - rl) / rl < 2e-4, "larmor radius rel %d: %.6g vs %.6g", rel,
              r, rl);
        const double w = fabs(ang) / (steps * (double)pp.dt);
        const double w_boris = 2.0 * atan(0.5 * wc * pp.dt) / pp.dt;
        CHECK(fabs(w - wc) / wc < 1e-4 && fabs(w - w_boris) / wc < 2e-5,
              "cyclotron frequency rel %d: %.8g vs %.8g (boris %.8g)", rel, w, wc,
              w_boris);
    }
    return 0;
}

// Relativistic E x B drift: a particle with u = gamma_d v_d, v_d = E x B /
// B^2, moves in a straight line at v_d. Vay holds the velocity to rounding
// at every step; Boris's time average converges to it. The mean velocity
// comes from float positions near 200, where each step's x + dt v loses up
// to 7.6e-6 to rounding, so 4000 steps can shift it by 1.5e-4.
static int test_exb_drift(void)
{
    const bm_plasma_grid g = grid_of(64u, 64u, 64u, 100.0f, BM_PLASMA_PERIODIC);
    const float e[3] = {0.0f, 0.6f, 0.0f};
    const float b[3] = {0.0f, 0.0f, 1.0f};
    const double vd = 0.6; // |E| / |B| along +x, c = 1
    const double gd = 1.0 / sqrt(1.0 - vd * vd);
    for (int vay = 0; vay < 2; vay++) {
        bm_plasma_push_params pp = push_of(g, BM_PLASMA_CIC,
                                           vay ? BM_PLASMA_VAY : BM_PLASMA_BORIS,
                                           1.0f, 0);
        pp.q = 1.0f;
        pp.m = 1.0f;
        pp.dt = 0.05f;
        float x[3] = {100.0f, 3200.0f, 3200.0f};
        float u[3] = {(float)(gd * vd), 0.0f, 0.0f};
        const double x0 = x[0];
        double worst = 0.0;
        const int steps = 4000;
        for (int it = 0; it < steps; it++) {
            CHECK(push1(&pp, x, u, e, b) == 0, "exb push");
            const double vx = u[0] / sqrt(1.0 + (double)u[0] * u[0] +
                                          (double)u[1] * u[1] + (double)u[2] * u[2]);
            worst = fmax(worst, fabs(vx - vd));
        }
        const double vavg = (x[0] - x0) / (steps * (double)pp.dt);
        if (vay) {
            CHECK(worst < 1e-5 && fabs(vavg - vd) < 1.5e-4,
                  "vay exact drift: worst %.3g avg %.8g", worst, vavg);
        } else {
            CHECK(fabs(vavg - vd) / vd < 2e-3, "boris mean drift %.8g", vavg);
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Deposition
// ---------------------------------------------------------------------------

static void moved(uint64_t *s, const bm_plasma_grid *g, const float *x0,
                  float *x1, uint32_t n, double frac)
{
    const double d[3] = {g->dx, g->dy, g->dz};
    const double len[3] = {g->nx * d[0], g->ny * d[1], g->nz * d[2]};
    for (uint32_t p = 0u; p < n; p++)
        for (int a = 0; a < 3; a++) {
            double v = x0[3u * p + a] + frac * d[a] * rng_sym(s);
            if (v < 0.0) v += len[a];
            if (v >= len[a]) v -= len[a];
            float f = (float)v;
            if (f >= (float)len[a]) f = 0.0f;
            x1[3u * p + a] = f;
        }
}

static void div_j(const bm_plasma_grid *g, const float *j, double *out)
{
    const dgeo dg = dgeo_of(g, BM_PLASMA_CIC);
    const size_t cells = cells_of(g);
    for (int k = 0; k < dg.n[2]; k++)
        for (int jj = 0; jj < dg.n[1]; jj++)
            for (int i = 0; i < dg.n[0]; i++) {
                const size_t c = gi(&dg, i, jj, k);
                out[c] = ((double)j[c] - j[gi(&dg, i - 1, jj, k)]) / dg.d[0] +
                         ((double)j[cells + c] - j[cells + gi(&dg, i, jj - 1, k)]) /
                             dg.d[1] +
                         ((double)j[2u * cells + c] -
                          j[2u * cells + gi(&dg, i, jj, k - 1)]) /
                             dg.d[2];
            }
}

static int test_deposit_parity_and_continuity(void)
{
    static const bm_plasma_shape shs[2] = {BM_PLASMA_CIC, BM_PLASMA_TSC};
    for (int si = 0; si < 2; si++) {
        for (int thr = 0; thr < 2; thr++) {
            const bm_plasma_grid g =
                grid_of(16u, 12u, 20u, 0.5f, BM_PLASMA_PERIODIC);
            const size_t cells = cells_of(&g);
            const uint32_t n = 30011u;
            uint64_t s = seed_of(500u + si);
            float *x0 = fnew(3u * n), *x1 = fnew(3u * n);
            for (uint32_t p = 0u; p < n; p++) rand_pos(&s, &g, x0 + 3u * p);
            moved(&s, &g, x0, x1, n, 0.9);
            const double dv = (double)g.dx * g.dy * g.dz;
            const float q = (float)(dv * cells / n);
            bm_plasma_deposit_params dp = {g, shs[si], q, 1.0f,
                                           thr ? 1u : 0u, 0u};
            float *r0 = fnew(cells), *r1 = fnew(cells), *j = fnew(3u * cells);
            CHECK(bm_cpu_plasma_deposit_f32(n, NULL, x0, r0, NULL, &dp) == BM_OK,
                  "rho0");
            CHECK(bm_cpu_plasma_deposit_f32(n, x0, x1, r1, j, &dp) == BM_OK,
                  "rho1 + j");
            const dgeo dg = dgeo_of(&g, shs[si]);
            double *dx0 = dfrom(x0, 3u * n), *dx1 = dfrom(x1, 3u * n);
            double *rr = dnew(cells), *rj = dnew(3u * cells);
            d_deposit(&dg, n, dx0, dx1, q, 1.0, rr, rj);
            CHECK(rel_l2(r1, rr, cells) < 1e-4 && rel_l2(j, rj, 3u * cells) < 1e-4,
                  "deposit parity shape %d: rho %.3g j %.3g", si,
                  rel_l2(r1, rr, cells), rel_l2(j, rj, 3u * cells));
            double tot = 0.0;
            for (size_t c = 0u; c < cells; c++) tot += r1[c] * dv;
            CHECK(fabs(tot - (double)q * n) / ((double)q * n) < 1e-5,
                  "total charge %.9g vs %.9g", tot, (double)q * n);
            double *dj = dnew(cells), worst = 0.0, scale = 0.0;
            div_j(&g, j, dj);
            for (size_t c = 0u; c < cells; c++) {
                worst = fmax(worst, fabs((double)r1[c] - r0[c] + dj[c]));
                scale = fmax(scale, fabs((double)r1[c]));
            }
            CHECK(worst < 1e-5, "continuity shape %d threads %d: %.3g (rho %.3g)",
                  si, thr, worst, scale);
            free(dj);
            free(dx0);
            free(dx1);
            free(rr);
            free(rj);
            free(x0);
            free(x1);
            free(r0);
            free(r1);
            free(j);
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Electromagnetic PIC
// ---------------------------------------------------------------------------

static bm_plasma_em_params em_of(bm_plasma_grid g, bm_plasma_shape sh,
                                 bm_plasma_pusher pu, float q, float m,
                                 float dt, uint32_t subs)
{
    bm_plasma_em_params p;
    memset(&p, 0, sizeof p);
    p.grid = g;
    p.shape = sh;
    p.pusher = pu;
    p.q = q;
    p.m = m;
    p.dt = dt;
    p.c = 1.0f;
    p.eps0 = 1.0f;
    p.n_substeps = subs;
    return p;
}

static void div_e(const bm_plasma_grid *g, const float *e, double *out)
{
    div_j(g, e, out);
}

static double div_b_max(const bm_plasma_grid *g, const float *b)
{
    const dgeo dg = dgeo_of(g, BM_PLASMA_CIC);
    const size_t cells = cells_of(g);
    double mx = 0.0;
    for (int k = 0; k < dg.n[2]; k++)
        for (int j = 0; j < dg.n[1]; j++)
            for (int i = 0; i < dg.n[0]; i++) {
                const size_t c = gi(&dg, i, j, k);
                const double d =
                    ((double)b[gi(&dg, i + 1, j, k)] - b[c]) / dg.d[0] +
                    ((double)b[cells + gi(&dg, i, j + 1, k)] - b[cells + c]) / dg.d[1] +
                    ((double)b[2u * cells + gi(&dg, i, j, k + 1)] - b[2u * cells + c]) /
                        dg.d[2];
                mx = fmax(mx, fabs(d));
            }
    return mx;
}

// B = curl_h A of a random potential: div_h B = 0 to rounding.
static void curl_potential(const bm_plasma_grid *g, uint64_t seed, double amp,
                           float *b)
{
    const dgeo dg = dgeo_of(g, BM_PLASMA_CIC);
    const size_t cells = cells_of(g);
    double *a = dnew(3u * cells), *bd = dnew(3u * cells);
    uint64_t s = seed_of(seed);
    for (size_t c = 0u; c < 3u * cells; c++) a[c] = amp * rng_sym(&s);
    // Same staggering as E (A on edges): B = curl A via the E->B curl.
    d_yee_b(&dg, a, bd, -1.0);
    for (size_t c = 0u; c < 3u * cells; c++) b[c] = (float)bd[c];
    free(a);
    free(bd);
}

static int test_em_parity(void)
{
    static const bm_plasma_shape shs[2] = {BM_PLASMA_CIC, BM_PLASMA_TSC};
    for (int si = 0; si < 2; si++)
        for (int vay = 0; vay < 2; vay++) {
            const bm_plasma_grid g = grid_of(12u, 10u, 9u, 1.0f, BM_PLASMA_PERIODIC);
            scene sc;
            const uint32_t n = 3001u;
            scene_make(&sc, n, g, 0.5, 0.05, 0.0, 600u + si * 2 + vay);
            curl_potential(&g, 610u + si, 0.05, sc.b);
            bm_plasma_em_params p = em_of(g, shs[si],
                                          vay ? BM_PLASMA_VAY : BM_PLASMA_BORIS,
                                          -0.02f, 0.02f, 0.3f, 4u);
            const size_t cells = cells_of(&g);
            float *j = fnew(3u * cells);
            double *rx = dfrom(sc.x, 3u * n), *ru = dfrom(sc.u, 3u * n);
            double *re = dfrom(sc.e, 3u * cells), *rb = dfrom(sc.b, 3u * cells);
            double *rj = dnew(3u * cells);
            bm_plasma_info info;
            CHECK(bm_cpu_plasma_em_pic_step_f32(n, sc.x, sc.u, sc.e, sc.b, j, &p,
                                                &info) == BM_OK,
                  "em step");
            d_em_step(&p, n, rx, ru, re, rb, rj);
            for (uint32_t q = 0u; q < n; q++)
                for (int a = 0; a < 3; a++) {
                    const double L = (a == 0 ? g.nx * g.dx
                                             : (a == 1 ? g.ny * g.dy : g.nz * g.dz));
                    const double d = sc.x[3u * q + a] - rx[3u * q + a];
                    if (d > 0.5 * L) rx[3u * q + a] += L;
                    if (d < -0.5 * L) rx[3u * q + a] -= L;
                }
            CHECK(rel_l2(sc.x, rx, 3u * n) < 1e-4 && rel_l2(sc.u, ru, 3u * n) < 1e-4 &&
                      rel_l2(sc.e, re, 3u * cells) < 1e-4 &&
                      rel_l2(sc.b, rb, 3u * cells) < 1e-4 &&
                      rel_l2(j, rj, 3u * cells) < 1e-4,
                  "em parity shape %d vay %d: x %.3g u %.3g e %.3g b %.3g j %.3g", si,
                  vay, rel_l2(sc.x, rx, 3u * n), rel_l2(sc.u, ru, 3u * n),
                  rel_l2(sc.e, re, 3u * cells), rel_l2(sc.b, rb, 3u * cells),
                  rel_l2(j, rj, 3u * cells));
            double ke = 0.0, fe = 0.0;
            for (uint32_t q = 0u; q < n; q++) {
                const double u2 = d_dot(ru + 3u * q, ru + 3u * q);
                ke += p.m * u2 / (sqrt(1.0 + u2) + 1.0);
            }
            for (size_t c = 0u; c < 3u * cells; c++) {
                fe += 0.5 * (re[c] * re[c] + rb[c] * rb[c]) * g.dx * g.dy * g.dz;
            }
            CHECK(fabs(info.kinetic_energy - ke) / ke < 1e-4 &&
                      fabs(info.field_energy - fe) / fe < 1e-4,
                  "em energies %.6g/%.6g %.6g/%.6g", info.kinetic_energy, ke,
                  info.field_energy, fe);
            free(j);
            free(rx);
            free(ru);
            free(re);
            free(rb);
            free(rj);
            scene_free(&sc);
        }
    return 0;
}

// div_h E - rho / eps0 stays at its initial value at every node, and
// div_h B stays 0, over 25 steps.
static int test_em_gauss_and_divb(void)
{
    static const bm_plasma_shape shs[2] = {BM_PLASMA_CIC, BM_PLASMA_TSC};
    for (int si = 0; si < 2; si++) {
        const bm_plasma_grid g = grid_of(12u, 10u, 8u, 1.0f, BM_PLASMA_PERIODIC);
        const size_t cells = cells_of(&g);
        scene sc;
        const uint32_t n = 4u * (uint32_t)cells;
        scene_make(&sc, n, g, 0.4, 0.0, 0.0, 700u + si);
        memset(sc.e, 0, 3u * cells * sizeof(float));
        curl_potential(&g, 710u + si, 0.02, sc.b);
        const double dv = (double)g.dx * g.dy * g.dz;
        const float q = (float)(0.25 * dv);
        bm_plasma_em_params p =
            em_of(g, shs[si], BM_PLASMA_BORIS, q, 0.25f, 0.3f, 1u);
        bm_plasma_deposit_params dp = {g, shs[si], q, p.dt, 0u, 0u};
        float *rho = fnew(cells), *j = fnew(3u * cells);
        double *g0 = dnew(cells), *de = dnew(cells);
        CHECK(bm_cpu_plasma_deposit_f32(n, NULL, sc.x, rho, NULL, &dp) == BM_OK,
              "rho0");
        div_e(&g, sc.e, de);
        for (size_t c = 0u; c < cells; c++) g0[c] = de[c] - rho[c] / p.eps0;
        const double db0 = div_b_max(&g, sc.b);
        double worst = 0.0, worst_b = 0.0, rmax = 0.0;
        for (int it = 0; it < 25; it++) {
            CHECK(bm_cpu_plasma_em_pic_step_f32(n, sc.x, sc.u, sc.e, sc.b, j, &p,
                                                NULL) == BM_OK,
                  "em step %d", it);
            CHECK(bm_cpu_plasma_deposit_f32(n, NULL, sc.x, rho, NULL, &dp) == BM_OK,
                  "rho");
            div_e(&g, sc.e, de);
            for (size_t c = 0u; c < cells; c++) {
                worst = fmax(worst, fabs(de[c] - rho[c] / p.eps0 - g0[c]));
                rmax = fmax(rmax, fabs(rho[c]));
            }
            worst_b = fmax(worst_b, div_b_max(&g, sc.b));
        }
        CHECK(worst < 1e-5, "gauss law drift shape %d: %.3g (rho %.3g)", si, worst,
              rmax);
        CHECK(worst_b < 1e-6 && db0 < 1e-6, "div B shape %d: %.3g (initial %.3g)",
              si, worst_b, db0);
        free(rho);
        free(j);
        free(g0);
        free(de);
        scene_free(&sc);
    }
    return 0;
}

// Quiet-start cold plasma: lattice particles, u = v0 sin(k . x) k_hat.
static void cold_lattice(const bm_plasma_grid *g, uint32_t ppc_axis,
                         const double *kv, double v0, float *x, float *u)
{
    const double d[3] = {g->dx, g->dy, g->dz};
    const double kk = sqrt(kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2]);
    size_t p = 0u;
    const uint32_t m = ppc_axis;
    for (uint32_t k = 0u; k < g->nz * m; k++)
        for (uint32_t j = 0u; j < g->ny * m; j++)
            for (uint32_t i = 0u; i < g->nx * m; i++) {
                const double pos[3] = {(i + 0.5) * d[0] / m, (j + 0.5) * d[1] / m,
                                       (k + 0.5) * d[2] / m};
                const double ph = kv[0] * pos[0] + kv[1] * pos[1] + kv[2] * pos[2];
                for (int a = 0; a < 3; a++) {
                    x[3u * p + a] = (float)pos[a];
                    u[3u * p + a] = (float)(v0 * sin(ph) * kv[a] / kk);
                }
                p++;
            }
}

// Amplitude of E . k_hat projected on sin(k . x) at the Ex/Ey/Ez points:
// cold_lattice's velocity perturbation drives a field in that phase.
static double mode_amp(const bm_plasma_grid *g, const float *e, const double *kv)
{
    const double d[3] = {g->dx, g->dy, g->dz};
    const size_t cells = cells_of(g);
    const double kk = sqrt(kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2]);
    double s = 0.0;
    for (uint32_t k = 0u; k < g->nz; k++)
        for (uint32_t j = 0u; j < g->ny; j++)
            for (uint32_t i = 0u; i < g->nx; i++) {
                const size_t c = ((size_t)k * g->ny + j) * g->nx + i;
                const uint32_t ii[3] = {i, j, k};
                for (int a = 0; a < 3; a++) {
                    double ph = 0.0;
                    for (int b = 0; b < 3; b++) {
                        ph += kv[b] * (ii[b] + (a == b ? 0.5 : 0.0)) * d[b];
                    }
                    s += e[a * cells + c] * kv[a] / kk * sin(ph);
                }
            }
    return 2.0 * s / (double)cells;
}

// Mean period of a sampled signal from its zero crossings.
static double crossing_omega(const double *sig, int n, double dt)
{
    double first = -1.0, last = -1.0;
    int count = 0;
    for (int i = 1; i < n; i++) {
        if ((sig[i - 1] < 0.0) != (sig[i] < 0.0)) {
            const double t = (i - 1 + sig[i - 1] / (sig[i - 1] - sig[i])) * dt;
            if (first < 0.0) first = t;
            last = t;
            count++;
        }
    }
    if (count < 3) return 0.0;
    return PI_D * (count - 1) / (last - first);
}

// Plasma frequency a TSC grid resolves for mode k: the gather and the
// deposition each weight the mode by the shape's transform
// prod_a sinc^3(k_a d_a / 2), so omega_p scales by that product (3% at
// k d = 2 pi / 16 on every axis). The charge-conserving current adds a
// k_a / (2 sin(k_a d_a / 2) / d_a) factor under 0.4% at these modes, inside
// the 2% bound.
static double tsc_omega_p(double wp, const bm_plasma_grid *g, const double *kv)
{
    const double d[3] = {g->dx, g->dy, g->dz};
    double s = 1.0;
    for (int a = 0; a < 3; a++) {
        const double h = 0.5 * kv[a] * d[a];
        const double sc = h == 0.0 ? 1.0 : sin(h) / h;
        s *= sc * sc * sc;
    }
    return wp * s;
}

// A cold plasma lattice with a velocity perturbation oscillates at the
// leapfrog-corrected grid plasma frequency, along x and along the diagonal.
static int test_em_langmuir(void)
{
    for (int dim3 = 0; dim3 < 2; dim3++) {
        const bm_plasma_grid g =
            dim3 ? grid_of(16u, 16u, 16u, 1.0f, BM_PLASMA_PERIODIC)
                 : grid_of(32u, 4u, 4u, 1.0f, BM_PLASMA_PERIODIC);
        bm_plasma_grid gg = g;
        gg.dy = gg.dz = gg.dx;
        const uint32_t m = dim3 ? 1u : 2u;
        const uint32_t n = (uint32_t)cells_of(&gg) * m * m * m;
        double kv[3] = {2.0 * PI_D / (gg.nx * gg.dx), 0.0, 0.0};
        if (dim3) {
            kv[1] = 2.0 * PI_D / (gg.ny * gg.dy);
            kv[2] = 2.0 * PI_D / (gg.nz * gg.dz);
        }
        float *x = fnew(3u * n), *u = fnew(3u * n);
        cold_lattice(&gg, m, kv, 1e-3, x, u);
        const size_t cells = cells_of(&gg);
        float *e = fnew(3u * cells), *b = fnew(3u * cells), *j = fnew(3u * cells);
        // n_e q^2 / (eps0 m) with macro q = -w, m = w: omega_p^2 = ppc w.
        const double ppc = (double)m * m * m, w = 0.4 / ppc;
        bm_plasma_em_params p = em_of(gg, BM_PLASMA_TSC, BM_PLASMA_BORIS,
                                      (float)-w, (float)w, 0.2f, 1u);
        const double wp = sqrt(ppc * w * w / w);
        const int steps = (int)(3.0 * 2.0 * PI_D / (wp * p.dt));
        double *sig = dnew((size_t)steps);
        for (int it = 0; it < steps; it++) {
            CHECK(bm_cpu_plasma_em_pic_step_f32(n, x, u, e, b, j, &p, NULL) ==
                      BM_OK,
                  "langmuir step");
            sig[it] = mode_amp(&gg, e, kv);
        }
        const double wm = crossing_omega(sig, steps, p.dt);
        const double wl = 2.0 / p.dt * asin(0.5 * tsc_omega_p(wp, &gg, kv) * p.dt);
        CHECK(fabs(wm - wl) / wl < 0.02, "langmuir %dD: omega %.5g vs %.5g",
              dim3 ? 3 : 1, wm, wl);
        free(sig);
        free(x);
        free(u);
        free(e);
        free(b);
        free(j);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Electrostatic PIC
// ---------------------------------------------------------------------------

static bm_plasma_es_params es_of(bm_plasma_grid g, bm_plasma_shape sh, float q,
                                 float m, float dt, uint32_t subs)
{
    bm_plasma_es_params p;
    memset(&p, 0, sizeof p);
    p.grid = g;
    p.shape = sh;
    p.pusher = BM_PLASMA_BORIS;
    p.q = q;
    p.m = m;
    p.dt = dt;
    p.eps0 = 1.0f;
    p.n_substeps = subs;
    return p;
}

static int test_es_parity_and_neutrality(void)
{
    static const bm_plasma_shape shs[2] = {BM_PLASMA_CIC, BM_PLASMA_TSC};
    for (int si = 0; si < 2; si++) {
        const bm_plasma_grid g = grid_of(16u, 8u, 8u, 0.5f, BM_PLASMA_PERIODIC);
        scene sc;
        const uint32_t n = 5003u;
        scene_make(&sc, n, g, 0.3, 0.0, 0.0, 800u + si);
        bm_plasma_es_params p = es_of(g, shs[si], -0.05f, 0.05f, 0.1f, 3u);
        p.c = si ? 2.0f : 0.0f;
        p.b_ext[2] = 0.5f;
        const size_t cells = cells_of(&g);
        float *rho = fnew(cells), *phi = fnew(cells), *e = fnew(3u * cells);
        double *rx = dfrom(sc.x, 3u * n), *ru = dfrom(sc.u, 3u * n);
        double *rr = dnew(cells), *rp = dnew(cells), *re = dnew(3u * cells);
        bm_plasma_info info;
        CHECK(bm_cpu_plasma_es_pic_step_f32(n, sc.x, sc.u, rho, phi, e, &p,
                                            &info) == BM_OK,
              "es step");
        d_es_step(&p, n, rx, ru, rr, rp, re);
        for (uint32_t q = 0u; q < n; q++)
            for (int a = 0; a < 3; a++) {
                const double L =
                    (a == 0 ? g.nx * g.dx : (a == 1 ? g.ny * g.dy : g.nz * g.dz));
                const double d = sc.x[3u * q + a] - rx[3u * q + a];
                if (d > 0.5 * L) rx[3u * q + a] += L;
                if (d < -0.5 * L) rx[3u * q + a] -= L;
            }
        CHECK(rel_l2(sc.x, rx, 3u * n) < 1e-4 && rel_l2(sc.u, ru, 3u * n) < 1e-4 &&
                  rel_l2(rho, rr, cells) < 1e-4 && rel_l2(phi, rp, cells) < 1e-4 &&
                  rel_l2(e, re, 3u * cells) < 1e-4,
              "es parity shape %d: x %.3g u %.3g rho %.3g phi %.3g e %.3g", si,
              rel_l2(sc.x, rx, 3u * n), rel_l2(sc.u, ru, 3u * n),
              rel_l2(rho, rr, cells), rel_l2(phi, rp, cells),
              rel_l2(e, re, 3u * cells));
        // Neutrality: phi has zero mean and div_h E = (rho - mean) / eps0.
        double mean = 0.0, pm = 0.0, worst = 0.0, scale = 0.0;
        for (size_t c = 0u; c < cells; c++) {
            mean += rho[c];
            pm += phi[c];
        }
        mean /= (double)cells;
        pm /= (double)cells;
        double *de = dnew(cells);
        div_e(&g, e, de);
        double net = 0.0;
        for (size_t c = 0u; c < cells; c++) {
            worst = fmax(worst, fabs(de[c] - (rho[c] - mean) / p.eps0));
            scale = fmax(scale, fabs(rho[c] - mean));
            net += de[c];
        }
        CHECK(fabs(pm) < 1e-6 * fmax(1.0, scale), "phi mean %.3g", pm);
        CHECK(worst < 1e-5 * fmax(1.0, scale) && fabs(net) < 1e-4,
              "discrete gauss %.3g net %.3g", worst, net);
        CHECK(fabs(info.max_b - 0.5f) < 1e-7 && info.field_energy > 0.0 &&
                  info.kinetic_energy > 0.0,
              "es info");
        free(de);
        free(rho);
        free(phi);
        free(e);
        free(rx);
        free(ru);
        free(rr);
        free(rp);
        free(re);
        scene_free(&sc);
    }
    return 0;
}

// Cold plasma oscillation: omega_p and a bounded total energy; two-stream
// instability: the field energy grows by orders of magnitude while the total
// energy stays bounded.
static int test_es_cold_and_two_stream(void)
{
    const bm_plasma_grid g = grid_of(32u, 4u, 4u, 1.0f, BM_PLASMA_PERIODIC);
    bm_plasma_grid gg = g;
    gg.dy = gg.dz = 1.0f;
    const size_t cells = cells_of(&gg);
    {
        const uint32_t m = 2u, n = (uint32_t)cells * 8u;
        const double kv[3] = {2.0 * PI_D / 32.0, 0.0, 0.0};
        float *x = fnew(3u * n), *u = fnew(3u * n);
        cold_lattice(&gg, m, kv, 1e-2, x, u);
        const double w = 0.4 / 8.0;
        bm_plasma_es_params p =
            es_of(gg, BM_PLASMA_TSC, (float)-w, (float)w, 0.1f, 1u);
        const double wp = sqrt(8.0 * w);
        float *rho = fnew(cells), *phi = fnew(cells), *e = fnew(3u * cells);
        const int steps = (int)(4.0 * 2.0 * PI_D / (wp * p.dt));
        double *sig = dnew((size_t)steps), e0 = -1.0, worst = 0.0;
        for (int it = 0; it < steps; it++) {
            bm_plasma_info info;
            CHECK(bm_cpu_plasma_es_pic_step_f32(n, x, u, rho, phi, e, &p, &info) ==
                      BM_OK,
                  "cold step");
            sig[it] = mode_amp(&gg, e, kv);
            const double tot = info.kinetic_energy + info.field_energy;
            if (e0 < 0.0) e0 = tot;
            worst = fmax(worst, fabs(tot - e0) / e0);
        }
        const double wm = crossing_omega(sig, steps, p.dt);
        const double wl = 2.0 / p.dt * asin(0.5 * tsc_omega_p(wp, &gg, kv) * p.dt);
        CHECK(fabs(wm - wl) / wl < 0.02, "es cold omega %.5g vs %.5g", wm, wl);
        CHECK(worst < 0.05, "cold plasma energy bound %.3g", worst);
        free(sig);
        free(x);
        free(u);
        free(rho);
        free(phi);
        free(e);
    }
    {
        // Two cold beams at +-v0 with omega_p = 1 in total.
        const uint32_t per = 16u, n = (uint32_t)cells * per;
        float *x = fnew(3u * n), *u = fnew(3u * n);
        uint64_t s = seed_of(900u);
        const double v0 = 0.6 * 32.0 / (2.0 * PI_D) * 1.0;
        const double k1 = 2.0 * PI_D / 32.0;
        for (uint32_t p = 0u; p < n; p++) {
            const uint32_t slot = p / 2u, beams = n / 2u;
            double px = (slot + 0.5) * 32.0 / beams;
            px += 1e-3 * sin(k1 * px);
            x[3u * p] = (float)px;
            x[3u * p + 1u] = (float)(4.0 * rng_u01(&s));
            x[3u * p + 2u] = (float)(4.0 * rng_u01(&s));
            if (x[3u * p + 1u] >= 4.0f) x[3u * p + 1u] = 0.0f;
            if (x[3u * p + 2u] >= 4.0f) x[3u * p + 2u] = 0.0f;
            u[3u * p] = (float)((p & 1u) ? v0 : -v0);
        }
        const double w = 1.0 / per;
        bm_plasma_es_params p =
            es_of(gg, BM_PLASMA_TSC, (float)-w, (float)w, 0.1f, 1u);
        float *rho = fnew(cells), *phi = fnew(cells), *e = fnew(3u * cells);
        double fe0 = -1.0, fe_max = 0.0, e0 = -1.0, worst = 0.0;
        for (int it = 0; it < 500; it++) {
            bm_plasma_info info;
            CHECK(bm_cpu_plasma_es_pic_step_f32(n, x, u, rho, phi, e, &p, &info) ==
                      BM_OK,
                  "two-stream step");
            const double tot = info.kinetic_energy + info.field_energy;
            if (e0 < 0.0) {
                e0 = tot;
                fe0 = info.field_energy;
            }
            fe_max = fmax(fe_max, info.field_energy);
            worst = fmax(worst, fabs(tot - e0) / e0);
        }
        CHECK(fe_max > 100.0 * fe0, "two-stream growth %.3g -> %.3g", fe0, fe_max);
        CHECK(worst < 0.05, "two-stream energy bound %.3g", worst);
        free(x);
        free(u);
        free(rho);
        free(phi);
        free(e);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Collisions
// ---------------------------------------------------------------------------

// ppc particles per cell, sorted by cell, thermal velocities (vt_par along x,
// vt_perp across) plus a per-cell drift.
static void thermal_sorted(const bm_plasma_grid *g, uint32_t ppc, double vpar,
                           double vperp, uint64_t seed, float *x, float *u)
{
    uint64_t s = seed_of(seed);
    const double d[3] = {g->dx, g->dy, g->dz};
    size_t p = 0u;
    for (uint32_t k = 0u; k < g->nz; k++)
        for (uint32_t j = 0u; j < g->ny; j++)
            for (uint32_t i = 0u; i < g->nx; i++) {
                const double drift = 0.1 * rng_sym(&s);
                for (uint32_t q = 0u; q < ppc; q++) {
                    const uint32_t ii[3] = {i, j, k};
                    for (int a = 0; a < 3; a++) {
                        x[3u * p + a] =
                            (float)((ii[a] + 0.05 + 0.9 * rng_u01(&s)) * d[a]);
                    }
                    u[3u * p] = (float)(vpar * rng_normal(&s) + drift);
                    u[3u * p + 1u] = (float)(vperp * rng_normal(&s));
                    u[3u * p + 2u] = (float)(vperp * rng_normal(&s));
                    p++;
                }
            }
}

static bm_plasma_collide_params col_of(bm_plasma_grid g, float lnl)
{
    bm_plasma_collide_params p;
    memset(&p, 0, sizeof p);
    p.grid = g;
    p.q = 1.0f;
    p.m = 1.0f;
    p.weight = 1.0f;
    p.dt = 0.01f;
    p.eps0 = 1.0f;
    p.coulomb_log = lnl;
    p.seed = 0x139ABCDEF0123ull;
    p.step = 7u;
    return p;
}

static int test_collide_parity_and_conservation(void)
{
    for (int dbye = 0; dbye < 2; dbye++)
        for (int odd = 0; odd < 2; odd++) {
            const bm_plasma_grid g = grid_of(6u, 5u, 4u, 1.0f, BM_PLASMA_PERIODIC);
            const uint32_t ppc = odd ? 33u : 32u;
            const uint32_t n = (uint32_t)cells_of(&g) * ppc;
            float *x = fnew(3u * n), *u = fnew(3u * n), *uo = fnew(3u * n);
            thermal_sorted(&g, ppc, 1.0, 0.5, 1000u + dbye * 2 + odd, x, u);
            bm_plasma_collide_params p = col_of(g, dbye ? 0.0f : 10.0f);
            p.dt = dbye ? 0.2f : 0.05f;
            bm_plasma_info info;
            CHECK(bm_cpu_plasma_coulomb_collide_f32(n, x, u, uo, &p, &info) == BM_OK,
                  "collide");
            double *ru = dfrom(u, 3u * n);
            d_collide(&p, n, x, ru);
            double moved = 0.0;
            for (size_t i = 0u; i < 3u * n; i++) moved += fabs((double)uo[i] - u[i]);
            CHECK(moved > 1e-3 * n, "collisions changed nothing");
            CHECK(rel_l2(uo, ru, 3u * n) < 1e-5, "collide parity debye %d odd %d: %.3g",
                  dbye, odd, rel_l2(uo, ru, 3u * n));
            // Per cell: momentum and energy before and after.
            double wp = 0.0, we = 0.0;
            for (uint32_t c = 0u; c < cells_of(&g); c++) {
                double p0[3] = {0, 0, 0}, p1[3] = {0, 0, 0}, e0 = 0.0, e1 = 0.0,
                       sc = 0.0;
                for (uint32_t q = c * ppc; q < (c + 1u) * ppc; q++)
                    for (int a = 0; a < 3; a++) {
                        p0[a] += u[3u * q + a];
                        p1[a] += uo[3u * q + a];
                        e0 += (double)u[3u * q + a] * u[3u * q + a];
                        e1 += (double)uo[3u * q + a] * uo[3u * q + a];
                        sc += fabs(u[3u * q + a]);
                    }
                for (int a = 0; a < 3; a++) wp = fmax(wp, fabs(p1[a] - p0[a]) / sc);
                we = fmax(we, fabs(e1 - e0) / e0);
            }
            CHECK(wp < 1e-6 && we < 1e-6, "per-cell conservation p %.3g e %.3g", wp,
                  we);
            double ke = 0.0;
            for (uint32_t q = 0u; q < n; q++) {
                ke += 0.5 * ((double)uo[3u * q] * uo[3u * q] +
                             (double)uo[3u * q + 1u] * uo[3u * q + 1u] +
                             (double)uo[3u * q + 2u] * uo[3u * q + 2u]);
            }
            CHECK(fabs(info.kinetic_energy - ke) / ke < 1e-6, "collide energy info");
            // In place gives the same bits.
            float *ui = fdup(u, 3u * n);
            CHECK(bm_cpu_plasma_coulomb_collide_f32(n, x, ui, ui, &p, NULL) == BM_OK &&
                      memcmp(ui, uo, 12u * n) == 0,
                  "collide in place");
            p.threads = 3u;
            CHECK(bm_cpu_plasma_coulomb_collide_f32(n, x, u, ui, &p, NULL) == BM_OK &&
                      memcmp(ui, uo, 12u * n) == 0,
                  "collide thread count independent");
            // Unsorted input is a range error.
            float *xs = fdup(x, 3u * n);
            float t3[3];
            memcpy(t3, xs, 12u);
            memcpy(xs, xs + 3u * (n - 1u), 12u);
            memcpy(xs + 3u * (n - 1u), t3, 12u);
            CHECK(bm_cpu_plasma_coulomb_collide_f32(n, xs, u, ui, &p, NULL) ==
                      BM_ERR_RANGE,
                  "unsorted");
            free(xs);
            free(ui);
            free(ru);
            free(x);
            free(u);
            free(uo);
        }
    return 0;
}

static void temps(const float *u, uint32_t n, double *tpar, double *tperp)
{
    double m[3] = {0, 0, 0}, s[3] = {0, 0, 0};
    for (uint32_t q = 0u; q < n; q++)
        for (int a = 0; a < 3; a++) m[a] += u[3u * q + a];
    for (int a = 0; a < 3; a++) m[a] /= n;
    for (uint32_t q = 0u; q < n; q++)
        for (int a = 0; a < 3; a++) {
            const double d = u[3u * q + a] - m[a];
            s[a] += d * d;
        }
    *tpar = s[0] / n;
    *tperp = 0.5 * (s[1] + s[2]) / n;
}

// An anisotropic bi-Maxwellian relaxes to isotropy with the total energy and
// momentum held: T_par - T_perp falls at every checkpoint while it is above
// a fifth of its start (later ones sit in sampling noise of about 1%), and
// ends within 5% of the mean temperature.
static int test_collide_relaxation(void)
{
    const bm_plasma_grid g = grid_of(4u, 4u, 4u, 1.0f, BM_PLASMA_PERIODIC);
    const uint32_t ppc = 200u, n = (uint32_t)cells_of(&g) * ppc;
    float *x = fnew(3u * n), *u = fnew(3u * n);
    thermal_sorted(&g, ppc, 1.0, 0.5, 1100u, x, u);
    bm_plasma_collide_params p = col_of(g, 10.0f);
    p.dt = 0.0005f;
    double tpar = 0.0, tperp = 0.0;
    temps(u, n, &tpar, &tperp);
    const double tavg0 = (tpar + 2.0 * tperp) / 3.0, a0 = tpar - tperp;
    double prev = a0;
    int checks = 0, rises = 0;
    for (uint32_t it = 0u; it < 400u; it++) {
        p.step = it;
        CHECK(bm_cpu_plasma_coulomb_collide_f32(n, x, u, u, &p, NULL) == BM_OK,
              "relax step");
        if (it % 20u == 19u) {
            temps(u, n, &tpar, &tperp);
            const double an = tpar - tperp;
            if (prev > 0.2 * a0) {
                checks++;
                rises += an >= prev;
            }
            prev = an;
        }
    }
    temps(u, n, &tpar, &tperp);
    const double tavg = (tpar + 2.0 * tperp) / 3.0;
    CHECK(fabs(tavg - tavg0) / tavg0 < 1e-5, "temperature drift %.3g",
          fabs(tavg - tavg0) / tavg0);
    CHECK(fabs(tpar - tperp) / tavg < 0.05 && checks >= 3 && rises == 0,
          "relaxation: T_par %.4f T_perp %.4f (start %.4f), %d of %d early "
          "checkpoints rose",
          tpar, tperp, a0, rises, checks);
    free(x);
    free(u);
    return 0;
}

// ---------------------------------------------------------------------------
// Concurrency
// ---------------------------------------------------------------------------

typedef struct cpu_tsan_ctx {
    int id;
    int fails;
} cpu_tsan_ctx;

static void *cpu_tsan_worker(void *arg)
{
    cpu_tsan_ctx *c = (cpu_tsan_ctx *)arg;
    const bm_plasma_grid g = grid_of(16u, 8u, 16u, 0.5f, BM_PLASMA_PERIODIC);
    scene sc;
    const uint32_t n = 9001u;
    scene_make(&sc, n, g, 0.2, 0.1, 0.1, 1200u + (uint64_t)c->id);
    const size_t cells = cells_of(&g);
    float *ep = fnew(3u * n), *bp = fnew(3u * n), *rho = fnew(cells),
          *j = fnew(3u * cells), *x1 = fnew(3u * n), *phi = fnew(cells);
    for (int it = 0; it < 4; it++) {
        bm_plasma_gather_params gp = {g, BM_PLASMA_TSC, 0u, 0u};
        bm_plasma_push_params pp =
            push_of(g, BM_PLASMA_CIC, BM_PLASMA_VAY, 1.0f, 1);
        bm_plasma_deposit_params dp = {g, BM_PLASMA_CIC, 0.1f, 0.05f, 0u, 0u};
        float *x0 = fdup(sc.x, 3u * n);
        if (bm_cpu_plasma_gather_fields_f32(n, sc.x, sc.e, sc.b, ep, bp, &gp,
                                            NULL) != BM_OK ||
            bm_cpu_plasma_boris_push_f32(n, sc.x, sc.u, sc.e, sc.b, sc.x, sc.u,
                                         &pp, NULL) != BM_OK ||
            bm_cpu_plasma_deposit_f32(n, x0, sc.x, rho, j, &dp) != BM_OK) {
            c->fails++;
        }
        bm_plasma_es_params es = es_of(g, BM_PLASMA_CIC, -0.01f, 0.01f, 0.05f, 2u);
        if (bm_cpu_plasma_es_pic_step_f32(n, sc.x, sc.u, rho, phi, sc.e, &es,
                                          NULL) != BM_OK) {
            c->fails++;
        }
        free(x0);
    }
    free(ep);
    free(bp);
    free(rho);
    free(j);
    free(x1);
    free(phi);
    scene_free(&sc);
    return NULL;
}

static int test_cpu_4thread_tsan(void)
{
    pthread_t th[4];
    cpu_tsan_ctx cs[4];
    for (int i = 0; i < 4; i++) {
        cs[i] = (cpu_tsan_ctx){i, 0};
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &cs[i]) == 0,
              "pthread_create");
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    for (int i = 0; i < 4; i++) CHECK(cs[i].fails == 0, "thread %d failed", i);
    return 0;
}

static int test_edge_parity(void)
{
    // 1. Fused-gather push: NONFINITE in Yee grid outranks RANGE in u.
    {
        bm_plasma_grid g = grid_of(4u, 4u, 4u, 1.0f, BM_PLASMA_PERIODIC);
        const size_t cells = cells_of(&g);
        float *e = (float *)malloc(cells * 12u);
        float *b = (float *)calloc(cells * 3u, sizeof(float));
        CHECK(e != NULL && b != NULL, "alloc");
        for (size_t i = 0u; i < 3u * cells; i++) e[i] = NAN;
        float x[3] = {0.5f, 0.5f, 0.5f}, u[3] = {2.0e18f, 0.0f, 0.0f};
        float xo[3] = {0}, uo[3] = {0};
        bm_plasma_push_params pp =
            push_of(g, BM_PLASMA_CIC, BM_PLASMA_BORIS, 1.0f, 1);
        CHECK(bm_cpu_plasma_boris_push_f32(1u, x, u, e, b, xo, uo, &pp, NULL) ==
                  BM_ERR_NONFINITE,
              "cpu fused push nonfinite over range");
        free(e);
        free(b);
    }
    // 2. Periodic wrap xa * inv_len overflow reports NONFINITE instead of 0.
    {
        bm_plasma_grid g = {4u, 4u, 4u, 1.0e-12f, 1.0e-12f, 1.0e-12f,
                            BM_PLASMA_PERIODIC};
        float x[3] = {0.5e-12f, 0.5e-12f, 0.5e-12f};
        float u[3] = {1.0e18f, 0.0f, 0.0f};
        float e[3] = {0}, b[3] = {0}, xo[3] = {0}, uo[3] = {0};
        bm_plasma_push_params pp;
        memset(&pp, 0, sizeof pp);
        pp.grid = g;
        pp.shape = BM_PLASMA_CIC;
        pp.pusher = BM_PLASMA_BORIS;
        pp.q = 0.0f;
        pp.m = 1.0f;
        pp.dt = 1.0e12f;
        pp.c = 0.0f;
        CHECK(bm_cpu_plasma_boris_push_f32(1u, x, u, e, b, xo, uo, &pp, NULL) ==
                  BM_ERR_NONFINITE,
              "cpu periodic wrap overflow");
    }
    // 3. Collision: x out-of-range + u NaN reports NONFINITE.
    {
        bm_plasma_grid g = {4u, 4u, 4u, 1.0f, 1.0f, 1.0f, BM_PLASMA_PERIODIC};
        float x[6] = {-1.0f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
        float u[6] = {NAN, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
        float uo[6] = {0};
        bm_plasma_collide_params cp;
        memset(&cp, 0, sizeof cp);
        cp.grid = g;
        cp.q = 1.0f;
        cp.m = 1.0f;
        cp.weight = 1.0f;
        cp.dt = 0.1f;
        cp.eps0 = 1.0f;
        cp.coulomb_log = 5.0f;
        cp.seed = 42u;
        cp.step = 1u;
        CHECK(bm_cpu_plasma_coulomb_collide_f32(2u, x, u, uo, &cp, NULL) ==
                  BM_ERR_NONFINITE,
              "cpu collide nonfinite u on range x");
    }
    // 4. Collision g^3 > FLT_MAX parity against pure-double reference.
    {
        bm_plasma_grid g = {4u, 4u, 4u, 1.0f, 1.0f, 1.0f, BM_PLASMA_PERIODIC};
        float x[6] = {0.5f, 0.5f, 0.5f, 0.6f, 0.5f, 0.5f};
        float u[6] = {5.0e12f, 0.0f, 0.0f, -5.0e12f, 0.0f, 0.0f};
        float uo[6] = {0};
        double ref[6];
        for (int i = 0; i < 6; i++) ref[i] = u[i];
        bm_plasma_collide_params cp;
        memset(&cp, 0, sizeof cp);
        cp.grid = g;
        cp.q = 1.0e6f;
        cp.m = 1.0f;
        cp.weight = 5.0e6f;
        cp.dt = 1.0f;
        cp.eps0 = 1.0f;
        cp.coulomb_log = 100.0f;
        cp.seed = 139u;
        cp.step = 1u;
        d_collide(&cp, 2u, x, ref);
        CHECK(bm_cpu_plasma_coulomb_collide_f32(2u, x, u, uo, &cp, NULL) ==
                  BM_OK,
              "cpu collide large g");
        CHECK(rel_l2(uo, ref, 6u) < 1e-5, "cpu collide large g parity %.2e",
              rel_l2(uo, ref, 6u));
        CHECK(rel_l2_ff(uo, u, 6u) > 1e-5, "cpu collide large g non-trivial");
    }
    return 0;
}

static int run_hw_suite(void);

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        return run_hw_suite();
    }
    RUN(test_validators);
    RUN(test_guards);
    RUN(test_gather_parity);
    RUN(test_gather_reproduction);
    RUN(test_push_parity);
    RUN(test_pure_b_energy);
    RUN(test_larmor);
    RUN(test_exb_drift);
    RUN(test_deposit_parity_and_continuity);
    RUN(test_em_parity);
    RUN(test_em_gauss_and_divb);
    RUN(test_em_langmuir);
    RUN(test_es_parity_and_neutrality);
    RUN(test_es_cold_and_two_stream);
    RUN(test_collide_parity_and_conservation);
    RUN(test_collide_relaxation);
    RUN(test_edge_parity);
    RUN(test_cpu_4thread_tsan);
    if (g_fails != 0) return 1;
    printf("test_plasma: all non-hw checks passed\n");
    return 0;
}

// ---------------------------------------------------------------------------
// Hardware tests
// ---------------------------------------------------------------------------

static id<MTLBuffer> shb(id<MTLDevice> d, const void *src, size_t bytes)
{
    id<MTLBuffer> b = [d newBufferWithLength:(bytes > 0u ? bytes : 4u)
                                     options:MTLResourceStorageModeShared];
    if (b != nil && src != NULL) memcpy(b.contents, src, bytes);
    return b;
}

static id<MTLBuffer> pvb(id<MTLDevice> d, id<MTLCommandQueue> q,
                         const void *src, size_t bytes)
{
    const size_t len = bytes > 0u ? bytes : 4u;
    id<MTLBuffer> b = [d newBufferWithLength:len
                                     options:MTLResourceStorageModePrivate];
    id<MTLBuffer> st = shb(d, NULL, len);
    if (b == nil || st == nil) return nil;
    if (src != NULL) {
        memcpy(st.contents, src, bytes);
    } else {
        memset(st.contents, 0, len);
    }
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:st sourceOffset:0 toBuffer:b destinationOffset:0
                  size:len];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return b;
}

static void rdb(id<MTLDevice> d, id<MTLCommandQueue> q, id<MTLBuffer> b,
                void *dst, size_t bytes)
{
    if (bytes == 0u) return;
    if (b.storageMode != MTLStorageModePrivate) {
        memcpy(dst, b.contents, bytes);
        return;
    }
    id<MTLBuffer> st = shb(d, NULL, bytes);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:b sourceOffset:0 toBuffer:st destinationOffset:0
                  size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, st.contents, bytes);
}

static id<MTLBuffer> mkb(id<MTLDevice> d, id<MTLCommandQueue> q, int priv,
                         const void *src, size_t bytes)
{
    return priv ? pvb(d, q, src, bytes) : shb(d, src, bytes);
}

#define BR(x) ((__bridge void *)(x))

static bm_gpu_plasma *mk_ctx(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             bm_plasma_mode mode)
{
    bm_gpu_plasma *ctx = NULL;
    char msg[256] = {0};
    if (bm_gpu_plasma_create(BR(dev), BR(q), mode, &ctx, msg, sizeof msg) !=
        BM_OK) {
        fprintf(stderr, "bm_gpu_plasma_create: %s\n", msg);
        return NULL;
    }
    return ctx;
}

// Relative L2 of positions modulo the periodic lengths.
static double rel_l2_wrap(const float *a, const float *b, size_t n,
                          const bm_plasma_grid *g)
{
    const double len[3] = {g->nx * (double)g->dx, g->ny * (double)g->dy,
                           g->nz * (double)g->dz};
    double e = 0.0, r = 0.0;
    for (size_t i = 0u; i < 3u * n; i++) {
        double d = (double)a[i] - (double)b[i];
        const double L = len[i % 3u];
        if (d > 0.5 * L) d -= L;
        if (d < -0.5 * L) d += L;
        e += d * d;
        r += (double)b[i] * b[i];
    }
    if (!isfinite(e)) return INFINITY;
    return r > 0.0 ? sqrt(e / r) : sqrt(e);
}

static double rel_diff(double a, double b)
{
    const double s = fmax(fabs(a), fabs(b));
    return s > 0.0 ? fabs(a - b) / s : 0.0;
}

// One scene for every op with CPU reference outputs. The CPU engine's
// results are checked against the double references by the non-hw tests.
typedef struct hw_case {
    bm_plasma_grid g;
    uint32_t n, cn;
    size_t cells;
    float *x, *u, *e, *b, *x1, *cx, *cu;
    bm_plasma_gather_params gp;
    bm_plasma_push_params pp;
    bm_plasma_deposit_params dp;
    bm_plasma_em_params ep;
    bm_plasma_es_params sp;
    bm_plasma_collide_params cp;
    float *r_ep, *r_bp, *r_xo, *r_uo, *r_rho, *r_j;
    float *r_emx, *r_emu, *r_eme, *r_emb, *r_emj;
    float *r_esx, *r_esu, *r_esrho, *r_esphi, *r_ese;
    float *r_cuo;
    bm_plasma_info i_g, i_p, i_em, i_es, i_col;
} hw_case;

static void hw_case_make(hw_case *h, uint32_t n, uint32_t ppc, uint64_t seed)
{
    memset(h, 0, sizeof *h);
    const bm_plasma_grid g = grid_of(16u, 8u, 16u, 1.0f, BM_PLASMA_PERIODIC);
    h->g = g;
    h->n = n;
    h->cells = cells_of(&g);
    scene sc;
    scene_make(&sc, n, g, 0.3, 0.05, 0.0, seed);
    curl_potential(&g, seed + 1u, 0.05, sc.b);
    h->x = sc.x;
    h->u = sc.u;
    h->e = sc.e;
    h->b = sc.b;
    uint64_t s = seed_of(seed + 2u);
    h->x1 = fnew(3u * (size_t)n + 1u);
    moved(&s, &g, h->x, h->x1, n, 0.9);
    h->cn = ppc * (uint32_t)h->cells;
    h->cx = fnew(3u * (size_t)h->cn + 1u);
    h->cu = fnew(3u * (size_t)h->cn + 1u);
    if (h->cn > 0u) {
        thermal_sorted(&g, ppc, 1.0, 0.5, seed + 3u, h->cx, h->cu);
    }
    h->gp = (bm_plasma_gather_params){g, BM_PLASMA_TSC, 0u, 0u};
    h->pp = push_of(g, BM_PLASMA_TSC, BM_PLASMA_VAY, 1.0f, 1);
    h->dp = (bm_plasma_deposit_params){g, BM_PLASMA_TSC, 0.25f, 0.5f, 0u, 0u};
    h->ep = em_of(g, BM_PLASMA_TSC, BM_PLASMA_BORIS, -0.02f, 0.02f, 0.3f, 3u);
    h->sp = es_of(g, BM_PLASMA_CIC, -0.02f, 0.02f, 0.1f, 2u);
    h->sp.c = 2.0f;
    h->sp.b_ext[2] = 0.4f;
    h->cp = col_of(g, 0.0f);
    h->cp.dt = 0.1f;
    const size_t m3 = 3u * (size_t)n + 1u, g3 = 3u * h->cells;
    h->r_ep = fnew(m3);
    h->r_bp = fnew(m3);
    h->r_xo = fnew(m3);
    h->r_uo = fnew(m3);
    h->r_rho = fnew(h->cells);
    h->r_j = fnew(g3);
    bm_cpu_plasma_gather_fields_f32(n, h->x, h->e, h->b, h->r_ep, h->r_bp,
                                    &h->gp, &h->i_g);
    bm_cpu_plasma_boris_push_f32(n, h->x, h->u, h->e, h->b, h->r_xo, h->r_uo,
                                 &h->pp, &h->i_p);
    bm_cpu_plasma_deposit_f32(n, h->x, h->x1, h->r_rho, h->r_j, &h->dp);
    h->r_emx = fdup(h->x, m3);
    h->r_emu = fdup(h->u, m3);
    h->r_eme = fdup(h->e, g3);
    h->r_emb = fdup(h->b, g3);
    h->r_emj = fnew(g3);
    bm_cpu_plasma_em_pic_step_f32(n, h->r_emx, h->r_emu, h->r_eme, h->r_emb,
                                  h->r_emj, &h->ep, &h->i_em);
    h->r_esx = fdup(h->x, m3);
    h->r_esu = fdup(h->u, m3);
    h->r_esrho = fnew(h->cells);
    h->r_esphi = fnew(h->cells);
    h->r_ese = fnew(g3);
    bm_cpu_plasma_es_pic_step_f32(n, h->r_esx, h->r_esu, h->r_esrho,
                                  h->r_esphi, h->r_ese, &h->sp, &h->i_es);
    h->r_cuo = fnew(3u * (size_t)h->cn + 1u);
    if (h->cn > 0u) {
        bm_cpu_plasma_coulomb_collide_f32(h->cn, h->cx, h->cu, h->r_cuo,
                                          &h->cp, &h->i_col);
    }
}

static void hw_case_free(hw_case *h)
{
    float *ptrs[] = {h->x,     h->u,     h->e,     h->b,       h->x1,
                     h->cx,    h->cu,    h->r_ep,  h->r_bp,    h->r_xo,
                     h->r_uo,  h->r_rho, h->r_j,   h->r_emx,   h->r_emu,
                     h->r_eme, h->r_emb, h->r_emj, h->r_esx,   h->r_esu,
                     h->r_esrho, h->r_esphi, h->r_ese, h->r_cuo};
    for (size_t i = 0u; i < sizeof ptrs / sizeof ptrs[0]; i++) free(ptrs[i]);
    memset(h, 0, sizeof *h);
}

// Every op through the synchronous API, outputs against the CPU engine.
// check_info also compares the diagnostics.
static int hw_ops(bm_gpu_plasma *ctx, id<MTLDevice> dev, id<MTLCommandQueue> q,
                  const hw_case *h, int priv, int check_info, const char *tag)
{
    const uint32_t n = h->n, cn = h->cn;
    const size_t m3 = (size_t)n * 12u, g3 = h->cells * 12u, g1 = h->cells * 4u;
    const size_t c3 = (size_t)cn * 12u;
    float *t = fnew(3u * (h->cells > n ? h->cells : n) + 3u * (size_t)cn + 4u);
    bm_plasma_info info;
    @autoreleasepool {
        id<MTLBuffer> x = mkb(dev, q, priv, h->x, m3);
        id<MTLBuffer> u = mkb(dev, q, priv, h->u, m3);
        id<MTLBuffer> e = mkb(dev, q, priv, h->e, g3);
        id<MTLBuffer> b = mkb(dev, q, priv, h->b, g3);
        id<MTLBuffer> x1 = mkb(dev, q, priv, h->x1, m3);
        id<MTLBuffer> o1 = mkb(dev, q, priv, NULL, m3 > g3 ? m3 : g3);
        id<MTLBuffer> o2 = mkb(dev, q, priv, NULL, m3 > g3 ? m3 : g3);
        // Gather.
        CHECK(bm_gpu_plasma_gather_fields_f32(ctx, n, BR(x), BR(e), BR(b),
                                              BR(o1), BR(o2), &h->gp,
                                              &info) == BM_OK,
              "%s gather", tag);
        rdb(dev, q, o1, t, m3);
        CHECK(rel_l2_ff(t, h->r_ep, 3u * n) < 1e-5, "%s gather e %.3g", tag,
              rel_l2_ff(t, h->r_ep, 3u * n));
        rdb(dev, q, o2, t, m3);
        CHECK(rel_l2_ff(t, h->r_bp, 3u * n) < 1e-5, "%s gather b %.3g", tag,
              rel_l2_ff(t, h->r_bp, 3u * n));
        CHECK(info.gpu_items + info.cpu_items == n, "%s gather items", tag);
        if (check_info) {
            CHECK(rel_diff(info.max_e, h->i_g.max_e) < 1e-5 &&
                      rel_diff(info.max_b, h->i_g.max_b) < 1e-5,
                  "%s gather info %.8g/%.8g %.8g/%.8g", tag, info.max_e,
                  h->i_g.max_e, info.max_b, h->i_g.max_b);
        }
        // Fused push.
        CHECK(bm_gpu_plasma_boris_push_f32(ctx, n, BR(x), BR(u), BR(e), BR(b),
                                           BR(o1), BR(o2), &h->pp,
                                           &info) == BM_OK,
              "%s push", tag);
        rdb(dev, q, o1, t, m3);
        CHECK(rel_l2_wrap(t, h->r_xo, n, &h->g) < 1e-5, "%s push x %.3g", tag,
              rel_l2_wrap(t, h->r_xo, n, &h->g));
        rdb(dev, q, o2, t, m3);
        CHECK(rel_l2_ff(t, h->r_uo, 3u * n) < 1e-5, "%s push u %.3g", tag,
              rel_l2_ff(t, h->r_uo, 3u * n));
        if (check_info) {
            CHECK(rel_diff(info.max_u, h->i_p.max_u) < 1e-5, "%s push info",
                  tag);
        }
        // Deposit.
        CHECK(bm_gpu_plasma_deposit_f32(ctx, n, BR(x), BR(x1), BR(o1), BR(o2),
                                        &h->dp, &info) == BM_OK,
              "%s deposit", tag);
        rdb(dev, q, o1, t, g1);
        CHECK(rel_l2_ff(t, h->r_rho, h->cells) < 1e-5, "%s rho %.3g", tag,
              rel_l2_ff(t, h->r_rho, h->cells));
        rdb(dev, q, o2, t, g3);
        CHECK(rel_l2_ff(t, h->r_j, 3u * h->cells) < 1e-5, "%s j %.3g", tag,
              rel_l2_ff(t, h->r_j, 3u * h->cells));
        // Electromagnetic step on copies.
        id<MTLBuffer> ex = mkb(dev, q, priv, h->x, m3);
        id<MTLBuffer> eu = mkb(dev, q, priv, h->u, m3);
        id<MTLBuffer> ee = mkb(dev, q, priv, h->e, g3);
        id<MTLBuffer> eb = mkb(dev, q, priv, h->b, g3);
        id<MTLBuffer> ej = mkb(dev, q, priv, NULL, g3);
        CHECK(bm_gpu_plasma_em_pic_step_f32(ctx, n, BR(ex), BR(eu), BR(ee),
                                            BR(eb), BR(ej), &h->ep,
                                            &info) == BM_OK,
              "%s em", tag);
        rdb(dev, q, ex, t, m3);
        double ex_err = rel_l2_wrap(t, h->r_emx, n, &h->g);
        rdb(dev, q, eu, t, m3);
        double eu_err = rel_l2_ff(t, h->r_emu, 3u * n);
        rdb(dev, q, ee, t, g3);
        double ee_err = rel_l2_ff(t, h->r_eme, 3u * h->cells);
        rdb(dev, q, eb, t, g3);
        double eb_err = rel_l2_ff(t, h->r_emb, 3u * h->cells);
        rdb(dev, q, ej, t, g3);
        double ej_err = rel_l2_ff(t, h->r_emj, 3u * h->cells);
        CHECK(ex_err < 1e-4 && eu_err < 1e-4 && ee_err < 1e-4 &&
                  eb_err < 1e-4 && ej_err < 1e-4,
              "%s em x %.3g u %.3g e %.3g b %.3g j %.3g", tag, ex_err, eu_err,
              ee_err, eb_err, ej_err);
        if (check_info) {
            CHECK(rel_diff(info.kinetic_energy, h->i_em.kinetic_energy) <
                          1e-4 &&
                      rel_diff(info.field_energy, h->i_em.field_energy) <
                          1e-4 &&
                      rel_diff(info.max_u, h->i_em.max_u) < 1e-4 &&
                      rel_diff(info.max_e, h->i_em.max_e) < 1e-4 &&
                      rel_diff(info.max_b, h->i_em.max_b) < 1e-4,
                  "%s em info ke %.8g/%.8g fe %.8g/%.8g", tag,
                  info.kinetic_energy, h->i_em.kinetic_energy,
                  info.field_energy, h->i_em.field_energy);
        }
        // Electrostatic step on copies.
        id<MTLBuffer> sx = mkb(dev, q, priv, h->x, m3);
        id<MTLBuffer> su = mkb(dev, q, priv, h->u, m3);
        id<MTLBuffer> sr = mkb(dev, q, priv, NULL, g1);
        id<MTLBuffer> sf = mkb(dev, q, priv, NULL, g1);
        id<MTLBuffer> se = mkb(dev, q, priv, NULL, g3);
        CHECK(bm_gpu_plasma_es_pic_step_f32(ctx, n, BR(sx), BR(su), BR(sr),
                                            BR(sf), BR(se), &h->sp,
                                            &info) == BM_OK,
              "%s es", tag);
        rdb(dev, q, sx, t, m3);
        ex_err = rel_l2_wrap(t, h->r_esx, n, &h->g);
        rdb(dev, q, su, t, m3);
        eu_err = rel_l2_ff(t, h->r_esu, 3u * n);
        rdb(dev, q, sr, t, g1);
        double er_err = rel_l2_ff(t, h->r_esrho, h->cells);
        rdb(dev, q, sf, t, g1);
        double ef_err = rel_l2_ff(t, h->r_esphi, h->cells);
        rdb(dev, q, se, t, g3);
        ee_err = rel_l2_ff(t, h->r_ese, 3u * h->cells);
        CHECK(ex_err < 1e-4 && eu_err < 1e-4 && er_err < 1e-4 &&
                  ef_err < 1e-4 && ee_err < 1e-4,
              "%s es x %.3g u %.3g rho %.3g phi %.3g e %.3g", tag, ex_err,
              eu_err, er_err, ef_err, ee_err);
        if (check_info) {
            CHECK(rel_diff(info.kinetic_energy, h->i_es.kinetic_energy) <
                          1e-4 &&
                      rel_diff(info.field_energy, h->i_es.field_energy) <
                          1e-4 &&
                      rel_diff(info.max_b, h->i_es.max_b) < 1e-6,
                  "%s es info ke %.8g/%.8g fe %.8g/%.8g", tag,
                  info.kinetic_energy, h->i_es.kinetic_energy,
                  info.field_energy, h->i_es.field_energy);
        }
        // Collisions.
        if (cn > 0u) {
            id<MTLBuffer> cx = mkb(dev, q, priv, h->cx, c3);
            id<MTLBuffer> cu = mkb(dev, q, priv, h->cu, c3);
            id<MTLBuffer> co = mkb(dev, q, priv, NULL, c3);
            CHECK(bm_gpu_plasma_coulomb_collide_f32(ctx, cn, BR(cx), BR(cu),
                                                    BR(co), &h->cp,
                                                    &info) == BM_OK,
                  "%s collide", tag);
            rdb(dev, q, co, t, c3);
            CHECK(rel_l2_ff(t, h->r_cuo, 3u * cn) < 1e-5, "%s collide %.3g",
                  tag, rel_l2_ff(t, h->r_cuo, 3u * cn));
            CHECK(info.gpu_items + info.cpu_items == cn, "%s collide items",
                  tag);
            if (check_info) {
                CHECK(rel_diff(info.kinetic_energy,
                               h->i_col.kinetic_energy) < 1e-5 &&
                          rel_diff(info.max_u, h->i_col.max_u) < 1e-5,
                      "%s collide info %.8g/%.8g", tag, info.kinetic_energy,
                      h->i_col.kinetic_energy);
            }
        }
    }
    free(t);
    return 0;
}

static int test_hw_create_and_guards(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_plasma *ctx = NULL;
    char msg[128] = {0};
    CHECK(bm_gpu_plasma_create(BR(dev), BR(q), (bm_plasma_mode)9, &ctx, msg,
                               sizeof msg) == BM_ERR_ARG &&
              ctx == NULL && msg[0] != '\0',
          "bad mode");
    CHECK(bm_gpu_plasma_create(NULL, NULL, BM_PLASMA_GPU, NULL, NULL, 0u) ==
              BM_ERR_ARG,
          "null out");
    ctx = mk_ctx(dev, q, BM_PLASMA_GPU);
    CHECK(ctx != NULL, "ctx");
    CHECK(bm_gpu_plasma_set_split(ctx, 1.0f) == BM_ERR_ARG &&
              bm_gpu_plasma_set_split(ctx, -0.1f) == BM_ERR_ARG &&
              bm_gpu_plasma_set_split(ctx, NAN) == BM_ERR_ARG &&
              bm_gpu_plasma_set_split(NULL, 0.5f) == BM_ERR_ARG &&
              bm_gpu_plasma_set_split(ctx, 0.5f) == BM_OK &&
              bm_gpu_plasma_set_split(ctx, 0.0f) == BM_OK,
          "set_split");
    const bm_plasma_grid g = grid_of(8u, 8u, 8u, 1.0f, BM_PLASMA_PERIODIC);
    const uint32_t n = 64u;
    const size_t m3 = n * 12u, g3 = cells_of(&g) * 12u;
    id<MTLBuffer> x = shb(dev, NULL, m3 + 64u), e = shb(dev, NULL, g3);
    id<MTLBuffer> b = shb(dev, NULL, g3), ep = shb(dev, NULL, m3 + 64u);
    id<MTLBuffer> bp = shb(dev, NULL, m3);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    const bm_plasma_gather_params gp = {g, BM_PLASMA_CIC, 0u, 0u};
    CHECK(bm_gpu_plasma_gather_fields_f32_encode(
              ctx, NULL, n, BR(x), 0u, BR(e), 0u, BR(b), 0u, BR(ep), 0u,
              BR(bp), 0u, NULL, 0u, &gp) == BM_ERR_ARG,
          "null cb");
    CHECK(bm_gpu_plasma_gather_fields_f32_encode(
              ctx, BR(cb), n, BR(x), 2u, BR(e), 0u, BR(b), 0u, BR(ep), 0u,
              BR(bp), 0u, NULL, 0u, &gp) == BM_ERR_ARG,
          "misaligned offset");
    CHECK(bm_gpu_plasma_gather_fields_f32_encode(
              ctx, BR(cb), n, BR(x), 0u, BR(e), 0u, BR(b), 0u, BR(bp), 0u,
              BR(bp), 0u, NULL, 0u, &gp) == BM_ERR_ARG,
          "overlapping outputs");
    CHECK(bm_gpu_plasma_gather_fields_f32_encode(
              ctx, BR(cb), n, BR(x), 0u, BR(e), 0u, BR(b), 0u, BR(x), 4u,
              BR(bp), 0u, NULL, 0u, &gp) == BM_ERR_ARG,
          "output over input");
    CHECK(bm_gpu_plasma_gather_fields_f32_encode(
              ctx, BR(cb), n, BR(x), 0u, BR(e), 0u, BR(b), 0u, BR(ep), 128u,
              BR(bp), 0u, NULL, 0u, &gp) == BM_ERR_ARG,
          "short output");
    CHECK(bm_gpu_plasma_gather_fields_f32(ctx, n, BR(x), BR(e), BR(b), NULL,
                                          BR(bp), &gp, NULL) == BM_ERR_ARG,
          "sync null output");
    CHECK(bm_gpu_plasma_gather_fields_f32(ctx, n, BR(x), BR(e), BR(b), BR(ep),
                                          BR(bp), NULL, NULL) == BM_ERR_ARG,
          "null params");
    bm_plasma_info info;
    CHECK(bm_gpu_plasma_gather_fields_f32(ctx, 0u, NULL, NULL, NULL, NULL,
                                          NULL, &gp, &info) == BM_OK &&
              info.gpu_items == 0u,
          "n = 0");
    // A push may run exactly in place, never crosswise.
    bm_plasma_push_params pp =
        push_of(g, BM_PLASMA_CIC, BM_PLASMA_BORIS, 0.0f, 0);
    id<MTLBuffer> u = shb(dev, NULL, m3);
    CHECK(bm_gpu_plasma_boris_push_f32(ctx, n, BR(x), BR(u), BR(ep), BR(bp),
                                       BR(u), BR(x), &pp,
                                       NULL) == BM_ERR_ARG,
          "crossed in-place");
    // Deposition needs an output and x_old with a current.
    const bm_plasma_deposit_params dp = {g, BM_PLASMA_CIC, 1.0f, 1.0f, 0u, 0u};
    CHECK(bm_gpu_plasma_deposit_f32(ctx, n, BR(x), BR(ep), NULL, NULL, &dp,
                                    NULL) == BM_ERR_ARG,
          "deposit without outputs");
    CHECK(bm_gpu_plasma_deposit_f32(ctx, n, NULL, BR(ep), NULL, BR(e), &dp,
                                    NULL) == BM_ERR_ARG,
          "current without x_old");
    // The electrostatic encode refuses more substeps than its scratch cap.
    bm_plasma_grid big = grid_of(256u, 256u, 256u, 1.0f, BM_PLASMA_PERIODIC);
    big.dx = big.dy = big.dz = 1.0f;
    bm_plasma_es_params sp = es_of(big, BM_PLASMA_CIC, -1.0f, 1.0f, 0.1f, 64u);
    const size_t bc = cells_of(&big);
    id<MTLBuffer> rho = [dev newBufferWithLength:bc * 4u
                                         options:MTLResourceStorageModePrivate];
    id<MTLBuffer> phi = [dev newBufferWithLength:bc * 4u
                                         options:MTLResourceStorageModePrivate];
    id<MTLBuffer> ee = [dev newBufferWithLength:bc * 12u
                                        options:MTLResourceStorageModePrivate];
    CHECK(rho != nil && phi != nil && ee != nil, "big buffers");
    CHECK(bm_gpu_plasma_es_pic_step_f32_encode(
              ctx, BR(cb), 0u, NULL, 0u, NULL, 0u, BR(rho), 0u, BR(phi), 0u,
              BR(ee), 0u, NULL, 0u, &sp) == BM_ERR_MEMORY,
          "electrostatic scratch cap");
    bm_gpu_plasma_free(ctx);
    bm_gpu_plasma_free(NULL);
    // CPU and HETERO reject a private buffer in any one active slot.
    static const bm_plasma_mode no_modes[2] = {BM_PLASMA_CPU,
                                               BM_PLASMA_HETERO};
    for (int mi = 0; mi < 2; mi++) {
        bm_gpu_plasma *c2 = mk_ctx(dev, q, no_modes[mi]);
        CHECK(c2 != NULL, "ctx");
        for (int slot = 0; slot < 5; slot++) {
            id<MTLBuffer> bs[5];
            const size_t len[5] = {m3, g3, g3, m3, m3};
            for (int k = 0; k < 5; k++) {
                bs[k] = k == slot ? pvb(dev, q, NULL, len[k])
                                  : shb(dev, NULL, len[k]);
            }
            CHECK(bm_gpu_plasma_gather_fields_f32(c2, n, BR(bs[0]), BR(bs[1]),
                                                  BR(bs[2]), BR(bs[3]),
                                                  BR(bs[4]), &gp,
                                                  NULL) == BM_ERR_ARG,
                  "mode %d private gather slot %d", mi, slot);
        }
        for (int slot = 0; slot < 6; slot++) {
            id<MTLBuffer> bs[6];
            for (int k = 0; k < 6; k++) {
                bs[k] = k == slot ? pvb(dev, q, NULL, m3) : shb(dev, NULL, m3);
            }
            CHECK(bm_gpu_plasma_boris_push_f32(c2, n, BR(bs[0]), BR(bs[1]),
                                               BR(bs[2]), BR(bs[3]),
                                               BR(bs[4]), BR(bs[5]), &pp,
                                               NULL) == BM_ERR_ARG,
                  "mode %d private push slot %d", mi, slot);
        }
        for (int slot = 0; slot < 4; slot++) {
            id<MTLBuffer> bs[4];
            const size_t len[4] = {m3, m3, g3 / 3u, g3};
            for (int k = 0; k < 4; k++) {
                bs[k] = k == slot ? pvb(dev, q, NULL, len[k])
                                  : shb(dev, NULL, len[k]);
            }
            CHECK(bm_gpu_plasma_deposit_f32(c2, n, BR(bs[0]), BR(bs[1]),
                                            BR(bs[2]), BR(bs[3]), &dp,
                                            NULL) == BM_ERR_ARG,
                  "mode %d private deposit slot %d", mi, slot);
        }
        const bm_plasma_em_params emp =
            em_of(g, BM_PLASMA_CIC, BM_PLASMA_BORIS, -1.0f, 1.0f, 0.3f, 1u);
        for (int slot = 0; slot < 5; slot++) {
            id<MTLBuffer> bs[5];
            const size_t len[5] = {m3, m3, g3, g3, g3};
            for (int k = 0; k < 5; k++) {
                bs[k] = k == slot ? pvb(dev, q, NULL, len[k])
                                  : shb(dev, NULL, len[k]);
            }
            CHECK(bm_gpu_plasma_em_pic_step_f32(c2, n, BR(bs[0]), BR(bs[1]),
                                                BR(bs[2]), BR(bs[3]),
                                                BR(bs[4]), &emp,
                                                NULL) == BM_ERR_ARG,
                  "mode %d private em slot %d", mi, slot);
        }
        const bm_plasma_es_params esp =
            es_of(g, BM_PLASMA_CIC, -1.0f, 1.0f, 0.1f, 1u);
        for (int slot = 0; slot < 5; slot++) {
            id<MTLBuffer> bs[5];
            const size_t len[5] = {m3, m3, g3 / 3u, g3 / 3u, g3};
            for (int k = 0; k < 5; k++) {
                bs[k] = k == slot ? pvb(dev, q, NULL, len[k])
                                  : shb(dev, NULL, len[k]);
            }
            CHECK(bm_gpu_plasma_es_pic_step_f32(c2, n, BR(bs[0]), BR(bs[1]),
                                                BR(bs[2]), BR(bs[3]),
                                                BR(bs[4]), &esp,
                                                NULL) == BM_ERR_ARG,
                  "mode %d private es slot %d", mi, slot);
        }
        const bm_plasma_collide_params cp = col_of(g, 10.0f);
        for (int slot = 0; slot < 3; slot++) {
            id<MTLBuffer> bs[3];
            for (int k = 0; k < 3; k++) {
                bs[k] = k == slot ? pvb(dev, q, NULL, m3) : shb(dev, NULL, m3);
            }
            CHECK(bm_gpu_plasma_coulomb_collide_f32(c2, n, BR(bs[0]),
                                                    BR(bs[1]), BR(bs[2]), &cp,
                                                    NULL) == BM_ERR_ARG,
                  "mode %d private collide slot %d", mi, slot);
        }
        bm_gpu_plasma_free(c2);
    }
    return 0;
}

static int test_hw_gpu_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_plasma *ctx = mk_ctx(dev, q, BM_PLASMA_GPU);
    CHECK(ctx != NULL, "ctx");
    hw_case h;
    hw_case_make(&h, 20011u, 24u, 3000u);
    if (hw_ops(ctx, dev, q, &h, 0, 1, "gpu")) return 1;
    // The GPU outputs also meet the double references directly.
    const uint32_t n = h.n;
    const size_t m3 = (size_t)n * 12u, g3 = h.cells * 12u;
    @autoreleasepool {
        id<MTLBuffer> x = shb(dev, h.x, m3), e = shb(dev, h.e, g3);
        id<MTLBuffer> b = shb(dev, h.b, g3);
        id<MTLBuffer> ep = shb(dev, NULL, m3), bp = shb(dev, NULL, m3);
        CHECK(bm_gpu_plasma_gather_fields_f32(ctx, n, BR(x), BR(e), BR(b),
                                              BR(ep), BR(bp), &h.gp,
                                              NULL) == BM_OK,
              "gather");
        const dgeo dg = dgeo_of(&h.g, h.gp.shape);
        double *de = dfrom(h.e, 3u * h.cells), *db = dfrom(h.b, 3u * h.cells);
        double *re = dnew(3u * n), *rb = dnew(3u * n);
        for (uint32_t p = 0u; p < n; p++) {
            const double xp[3] = {h.x[3u * p], h.x[3u * p + 1u],
                                  h.x[3u * p + 2u]};
            d_fields(&dg, de, db, NULL, xp, re + 3u * p, rb + 3u * p);
        }
        CHECK(rel_l2((const float *)ep.contents, re, 3u * n) < 1e-5 &&
                  rel_l2((const float *)bp.contents, rb, 3u * n) < 1e-5,
              "gpu gather vs double");
        free(de);
        free(db);
        free(re);
        free(rb);
        id<MTLBuffer> x1 = shb(dev, h.x1, m3);
        id<MTLBuffer> rho = shb(dev, NULL, h.cells * 4u), j = shb(dev, NULL, g3);
        CHECK(bm_gpu_plasma_deposit_f32(ctx, n, BR(x), BR(x1), BR(rho), BR(j),
                                        &h.dp, NULL) == BM_OK,
              "deposit");
        const dgeo dd = dgeo_of(&h.g, h.dp.shape);
        double *dx0 = dfrom(h.x, 3u * n), *dx1 = dfrom(h.x1, 3u * n);
        double *rr = dnew(h.cells), *rj = dnew(3u * h.cells);
        d_deposit(&dd, n, dx0, dx1, h.dp.q, h.dp.dt, rr, rj);
        CHECK(rel_l2((const float *)rho.contents, rr, h.cells) < 1e-5 &&
                  rel_l2((const float *)j.contents, rj, 3u * h.cells) < 1e-5,
              "gpu deposit vs double");
        // Exact discrete continuity of the GPU current.
        float *r0 = fnew(h.cells);
        const bm_plasma_deposit_params d0 = h.dp;
        CHECK(bm_cpu_plasma_deposit_f32(n, NULL, h.x, r0, NULL, &d0) == BM_OK,
              "rho0");
        double *dj = dnew(h.cells), worst = 0.0;
        div_j(&h.g, (const float *)j.contents, dj);
        const float *r1 = (const float *)rho.contents;
        for (size_t c = 0u; c < h.cells; c++) {
            worst = fmax(worst, fabs(((double)r1[c] - r0[c]) / h.dp.dt + dj[c]));
        }
        CHECK(worst < 1e-5, "gpu continuity %.3g", worst);
        free(dj);
        free(r0);
        free(dx0);
        free(dx1);
        free(rr);
        free(rj);
    }
    hw_case_free(&h);
    // Gauss's law and div B over ten GPU electromagnetic steps.
    @autoreleasepool {
        const bm_plasma_grid g = grid_of(12u, 10u, 8u, 1.0f, BM_PLASMA_PERIODIC);
        const size_t cells = cells_of(&g);
        scene sc;
        const uint32_t n = 4u * (uint32_t)cells;
        scene_make(&sc, n, g, 0.4, 0.0, 0.0, 3100u);
        curl_potential(&g, 3101u, 0.02, sc.b);
        const float q0 = (float)(0.25 * g.dx * g.dy * g.dz);
        bm_plasma_em_params p =
            em_of(g, BM_PLASMA_TSC, BM_PLASMA_VAY, q0, 0.25f, 0.3f, 10u);
        bm_plasma_deposit_params dp = {g, BM_PLASMA_TSC, q0, p.dt, 0u, 0u};
        float *rho = fnew(cells);
        double *de = dnew(cells), *g0 = dnew(cells);
        CHECK(bm_cpu_plasma_deposit_f32(n, NULL, sc.x, rho, NULL, &dp) == BM_OK,
              "rho0");
        div_e(&g, sc.e, de);
        for (size_t c = 0u; c < cells; c++) g0[c] = de[c] - rho[c];
        id<MTLBuffer> x = shb(dev, sc.x, n * 12u), u = shb(dev, sc.u, n * 12u);
        id<MTLBuffer> e = shb(dev, sc.e, cells * 12u);
        id<MTLBuffer> b = shb(dev, sc.b, cells * 12u);
        id<MTLBuffer> j = shb(dev, NULL, cells * 12u);
        CHECK(bm_gpu_plasma_em_pic_step_f32(ctx, n, BR(x), BR(u), BR(e), BR(b),
                                            BR(j), &p, NULL) == BM_OK,
              "gpu em");
        CHECK(bm_cpu_plasma_deposit_f32(n, NULL, (const float *)x.contents,
                                        rho, NULL, &dp) == BM_OK,
              "rho");
        div_e(&g, (const float *)e.contents, de);
        double worst = 0.0;
        for (size_t c = 0u; c < cells; c++) {
            worst = fmax(worst, fabs(de[c] - rho[c] - g0[c]));
        }
        CHECK(worst < 1e-5, "gpu gauss drift %.3g", worst);
        CHECK(div_b_max(&g, (const float *)b.contents) < 1e-6, "gpu div B");
        free(rho);
        free(de);
        free(g0);
        scene_free(&sc);
    }
    bm_gpu_plasma_free(ctx);
    return 0;
}

static float bits_to_f(uint32_t w)
{
    float f;
    memcpy(&f, &w, sizeof f);
    return f;
}

static void rd_sum(id<MTLBuffer> sum, uint32_t *out)
{
    memcpy(out, sum.contents, BM_PLASMA_SUMMARY_WORDS * 4u);
}

// Summary words and statuses of bad inputs, encoded and synchronous.

static int test_hw_summary_codes(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_plasma *ctx = mk_ctx(dev, q, BM_PLASMA_GPU);
    CHECK(ctx != NULL, "ctx");
    hw_case h;
    hw_case_make(&h, 4099u, 9u, 3200u);
    const uint32_t n = h.n, cn = h.cn;
    const size_t m3 = (size_t)n * 12u, g3 = h.cells * 12u, g1 = h.cells * 4u;
    const size_t c3 = (size_t)cn * 12u;
    uint32_t w[BM_PLASMA_SUMMARY_WORDS];
    // case 0: clean, 1: one non-finite, 2: one out of range, 3: both.
    for (int cs = 0; cs < 4; cs++) {
        @autoreleasepool {
            float *x = fdup(h.x, 3u * n), *u = fdup(h.u, 3u * n);
            float *x1 = fdup(h.x1, 3u * n), *cu = fdup(h.cu, 3u * cn);
            float *cx = fdup(h.cx, 3u * cn);
            if (cs & 1) {
                x[3u * 100u + 1u] = NAN;
                cu[3u * 7u] = INFINITY;
            }
            if (cs & 2) {
                x[3u * 2000u] = -0.5f;
                x1[3u * 50u] = x[3u * 50u] + 2.6f < 16.0f ? x[3u * 50u] + 2.6f
                                                          : x[3u * 50u] - 2.6f;
                float t3[3];
                memcpy(t3, cx, 12u);
                memcpy(cx, cx + 3u * (cn - 1u), 12u);
                memcpy(cx + 3u * (cn - 1u), t3, 12u);
            }
            const uint32_t want = cs == 0 ? 0u : ((cs & 1) ? 1u : 2u);
            const bm_status want_st =
                cs == 0 ? BM_OK : ((cs & 1) ? BM_ERR_NONFINITE : BM_ERR_RANGE);
            id<MTLBuffer> bx = shb(dev, x, m3);
            id<MTLBuffer> be = shb(dev, h.e, g3), bb = shb(dev, h.b, g3);
            id<MTLBuffer> bx1 = shb(dev, x1, m3);
            id<MTLBuffer> o1 = shb(dev, NULL, m3 > g3 ? m3 : g3);
            id<MTLBuffer> o2 = shb(dev, NULL, m3 > g3 ? m3 : g3);
            id<MTLBuffer> o3 = shb(dev, NULL, g3), o4 = shb(dev, NULL, g3);
            id<MTLBuffer> o5 = shb(dev, NULL, g3);
            id<MTLBuffer> bcx = shb(dev, cx, c3), bcu = shb(dev, cu, c3);
            id<MTLBuffer> bco = shb(dev, NULL, c3);
            id<MTLBuffer> sum = shb(dev, NULL, 64u);
            // Gather.
            id<MTLCommandBuffer> cb = [q commandBuffer];
            CHECK(bm_gpu_plasma_gather_fields_f32_encode(
                      ctx, BR(cb), n, BR(bx), 0u, BR(be), 0u, BR(bb), 0u,
                      BR(o1), 0u, BR(o2), 0u, BR(sum), 0u, &h.gp) == BM_OK,
                  "gather encode");
            [cb commit];
            [cb waitUntilCompleted];
            rd_sum(sum, w);
            CHECK(w[0] == n && w[3] == want && ((cs & 1) == 0 || w[1] >= 1u),
                  "gather summary case %d: %u %u %u", cs, w[0], w[1], w[3]);
            if (cs == 0) {
                CHECK(rel_diff(bits_to_f(w[4]), h.i_g.max_e) < 1e-5 &&
                          rel_diff(bits_to_f(w[5]), h.i_g.max_b) < 1e-5 &&
                          w[2] == 0u,
                      "gather summary maxima");
            }
            CHECK(bm_gpu_plasma_gather_fields_f32(ctx, n, BR(bx), BR(be),
                                                  BR(bb), BR(o1), BR(o2),
                                                  &h.gp, NULL) == want_st,
                  "gather status case %d", cs);
            // Pre-gathered push from the reference fields.
            bm_plasma_push_params pp = h.pp;
            pp.flags = 0u;
            float *pe = fdup(h.r_ep, 3u * n);
            if (cs & 1) pe[3u * 10u] = NAN;
            float *pu = fdup(u, 3u * n);
            if (cs & 2) pu[3u * 30u + 2u] = 2e18f;
            id<MTLBuffer> bpe = shb(dev, pe, m3), bpb = shb(dev, h.r_bp, m3);
            id<MTLBuffer> bpu = shb(dev, pu, m3);
            cb = [q commandBuffer];
            CHECK(bm_gpu_plasma_boris_push_f32_encode(
                      ctx, BR(cb), n, BR(bx), 0u, BR(bpu), 0u, BR(bpe), 0u,
                      BR(bpb), 0u, BR(o1), 0u, BR(o2), 0u, BR(sum), 0u,
                      &pp) == BM_OK,
                  "push encode");
            [cb commit];
            [cb waitUntilCompleted];
            rd_sum(sum, w);
            CHECK(w[0] == n && w[3] == want, "push summary case %d: %u", cs,
                  w[3]);
            if (cs == 0) {
                CHECK(rel_diff(bits_to_f(w[2]), h.i_p.max_u) < 1e-4,
                      "push summary max_u");
            }
            CHECK(bm_gpu_plasma_boris_push_f32(ctx, n, BR(bx), BR(bpu),
                                               BR(bpe), BR(bpb), BR(o1),
                                               BR(o2), &pp, NULL) == want_st,
                  "push status case %d", cs);
            free(pe);
            free(pu);
            // Deposit (x non-finite or moved too far).
            cb = [q commandBuffer];
            CHECK(bm_gpu_plasma_deposit_f32_encode(
                      ctx, BR(cb), n, BR(bx), 0u, BR(bx1), 0u, BR(o3), 0u,
                      BR(o4), 0u, BR(sum), 0u, &h.dp) == BM_OK,
                  "deposit encode");
            [cb commit];
            [cb waitUntilCompleted];
            rd_sum(sum, w);
            CHECK(w[0] == n && w[3] == want, "deposit summary case %d: %u",
                  cs, w[3]);
            CHECK(bm_gpu_plasma_deposit_f32(ctx, n, BR(bx), BR(bx1), BR(o3),
                                            BR(o4), &h.dp, NULL) == want_st,
                  "deposit status case %d", cs);
            // Electromagnetic and electrostatic steps from the bad x.
            id<MTLBuffer> ex = shb(dev, x, m3), eu = shb(dev, u, m3);
            id<MTLBuffer> ee = shb(dev, h.e, g3), eb = shb(dev, h.b, g3);
            cb = [q commandBuffer];
            CHECK(bm_gpu_plasma_em_pic_step_f32_encode(
                      ctx, BR(cb), n, BR(ex), 0u, BR(eu), 0u, BR(ee), 0u,
                      BR(eb), 0u, BR(o5), 0u, BR(sum), 0u, &h.ep) == BM_OK,
                  "em encode");
            [cb commit];
            [cb waitUntilCompleted];
            rd_sum(sum, w);
            CHECK(w[0] == n && w[3] == want, "em summary case %d: %u", cs,
                  w[3]);
            if (cs == 0) {
                CHECK(rel_diff(bits_to_f(w[2]), h.i_em.max_u) < 1e-4 &&
                          rel_diff(bits_to_f(w[4]), h.i_em.max_e) < 1e-4 &&
                          rel_diff(bits_to_f(w[5]), h.i_em.max_b) < 1e-4,
                      "em summary maxima");
            }
            memcpy(ex.contents, x, m3);
            memcpy(eu.contents, u, m3);
            memcpy(ee.contents, h.e, g3);
            memcpy(eb.contents, h.b, g3);
            CHECK(bm_gpu_plasma_em_pic_step_f32(ctx, n, BR(ex), BR(eu),
                                                BR(ee), BR(eb), BR(o5), &h.ep,
                                                NULL) == want_st,
                  "em status case %d", cs);
            memcpy(ex.contents, x, m3);
            memcpy(eu.contents, u, m3);
            id<MTLBuffer> rho = shb(dev, NULL, g1), phi = shb(dev, NULL, g1);
            cb = [q commandBuffer];
            CHECK(bm_gpu_plasma_es_pic_step_f32_encode(
                      ctx, BR(cb), n, BR(ex), 0u, BR(eu), 0u, BR(rho), 0u,
                      BR(phi), 0u, BR(o5), 0u, BR(sum), 0u, &h.sp) == BM_OK,
                  "es encode");
            [cb commit];
            [cb waitUntilCompleted];
            rd_sum(sum, w);
            CHECK(w[0] == n && w[3] == want, "es summary case %d: %u", cs,
                  w[3]);
            if (cs == 0) {
                CHECK(rel_diff(bits_to_f(w[5]), 0.4) < 1e-7 &&
                          rel_diff(bits_to_f(w[4]), h.i_es.max_e) < 1e-4,
                      "es summary maxima");
            }
            memcpy(ex.contents, x, m3);
            memcpy(eu.contents, u, m3);
            CHECK(bm_gpu_plasma_es_pic_step_f32(ctx, n, BR(ex), BR(eu),
                                                BR(rho), BR(phi), BR(o5),
                                                &h.sp, NULL) == want_st,
                  "es status case %d", cs);
            // Collisions (non-finite u, unsorted x).
            cb = [q commandBuffer];
            CHECK(bm_gpu_plasma_coulomb_collide_f32_encode(
                      ctx, BR(cb), cn, BR(bcx), 0u, BR(bcu), 0u, BR(bco), 0u,
                      BR(sum), 0u, &h.cp) == BM_OK,
                  "collide encode");
            [cb commit];
            [cb waitUntilCompleted];
            rd_sum(sum, w);
            CHECK(w[0] == cn && w[3] == want, "collide summary case %d: %u",
                  cs, w[3]);
            if (cs == 0) {
                CHECK(rel_diff(bits_to_f(w[2]), h.i_col.max_u) < 1e-5,
                      "collide summary max_u");
            }
            CHECK(bm_gpu_plasma_coulomb_collide_f32(ctx, cn, BR(bcx), BR(bcu),
                                                    BR(bco), &h.cp,
                                                    NULL) == want_st,
                  "collide status case %d", cs);
            free(x);
            free(u);
            free(x1);
            free(cu);
            free(cx);
        }
    }
    hw_case_free(&h);
    bm_gpu_plasma_free(ctx);
    return 0;
}

static int test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    static const bm_plasma_mode ok_modes[2] = {BM_PLASMA_GPU, BM_PLASMA_AUTO};
    for (int mi = 0; mi < 2; mi++) {
        bm_gpu_plasma *ctx = mk_ctx(dev, q, ok_modes[mi]);
        CHECK(ctx != NULL, "ctx");
        hw_case h;
        hw_case_make(&h, 1u, 0u, 3300u);
        if (hw_ops(ctx, dev, q, &h, 1, 0, "private minimal")) return 1;
        hw_case_free(&h);
        hw_case_make(&h, 4099u, 3u, 3301u);
        if (hw_ops(ctx, dev, q, &h, 1, 0, "private")) return 1;
        hw_case_free(&h);
        bm_gpu_plasma_free(ctx);
    }
    return 0;
}

// Extreme fixed splits, then the adaptive split through more than one
// 64-call recalibration window.
static int test_hw_hetero_splits_and_recal(id<MTLDevice> dev,
                                           id<MTLCommandQueue> q)
{
    bm_gpu_plasma *ctx = mk_ctx(dev, q, BM_PLASMA_HETERO);
    CHECK(ctx != NULL, "ctx");
    hw_case h;
    hw_case_make(&h, 40009u, 20u, 3400u);
    static const float fr[2] = {0.01f, 0.99f};
    for (int k = 0; k < 2; k++) {
        CHECK(bm_gpu_plasma_set_split(ctx, fr[k]) == BM_OK, "set_split");
        if (hw_ops(ctx, dev, q, &h, 0, 1, fr[k] < 0.5f ? "split 0.01"
                                                       : "split 0.99")) {
            return 1;
        }
        // The fixed split shares the particles between both sides on
        // 32-particle boundaries.
        const size_t m3 = (size_t)h.n * 12u, g3 = h.cells * 12u;
        bm_plasma_info info;
        @autoreleasepool {
            id<MTLBuffer> x = shb(dev, h.x, m3), e = shb(dev, h.e, g3);
            id<MTLBuffer> b = shb(dev, h.b, g3), ep = shb(dev, NULL, m3);
            id<MTLBuffer> bp = shb(dev, NULL, m3);
            CHECK(bm_gpu_plasma_gather_fields_f32(ctx, h.n, BR(x), BR(e), BR(b),
                                                  BR(ep), BR(bp), &h.gp,
                                                  &info) == BM_OK,
                  "gather");
            CHECK(info.gpu_items > 0u && info.cpu_items > 0u &&
                      info.gpu_items % 32u == 0u,
                  "split items %u %u", info.gpu_items, info.cpu_items);
            const size_t c3 = (size_t)h.cn * 12u;
            id<MTLBuffer> cx = shb(dev, h.cx, c3), cu = shb(dev, h.cu, c3);
            CHECK(bm_gpu_plasma_coulomb_collide_f32(ctx, h.cn, BR(cx), BR(cu),
                                                    BR(cu), &h.cp,
                                                    &info) == BM_OK &&
                      info.gpu_items > 0u && info.cpu_items > 0u,
                  "in-place split collide");
            CHECK(rel_l2_ff((const float *)cu.contents, h.r_cuo, 3u * h.cn) <
                      1e-5,
                  "in-place split collide parity");
        }
    }
    CHECK(bm_gpu_plasma_set_split(ctx, 0.0f) == BM_OK, "adaptive");
    const size_t m3 = (size_t)h.n * 12u, g3 = h.cells * 12u;
    const size_t c3 = (size_t)h.cn * 12u;
    @autoreleasepool {
        id<MTLBuffer> x = shb(dev, h.x, m3), u = shb(dev, h.u, m3);
        id<MTLBuffer> e = shb(dev, h.e, g3), b = shb(dev, h.b, g3);
        id<MTLBuffer> o1 = shb(dev, NULL, m3), o2 = shb(dev, NULL, m3);
        id<MTLBuffer> cx = shb(dev, h.cx, c3), cu = shb(dev, h.cu, c3);
        id<MTLBuffer> co = shb(dev, NULL, c3);
        // Call 0 starts a window on the split; call 64 starts the next.
        int split_at[2][2] = {{0, 0}, {0, 0}};
        for (int it = 0; it < 66; it++) {
            bm_plasma_info info;
            memset(o1.contents, 0, m3);
            CHECK(bm_gpu_plasma_gather_fields_f32(ctx, h.n, BR(x), BR(e),
                                                  BR(b), BR(o1), BR(o2), &h.gp,
                                                  &info) == BM_OK,
                  "adaptive gather %d", it);
            CHECK(rel_l2_ff((const float *)o1.contents, h.r_ep, 3u * h.n) <
                      1e-5,
                  "adaptive gather parity %d", it);
            if (it == 0 || it == 64) {
                split_at[0][it == 64] =
                    info.gpu_items > 0u && info.cpu_items > 0u;
            }
            CHECK(bm_gpu_plasma_boris_push_f32(ctx, h.n, BR(x), BR(u), BR(e),
                                               BR(b), BR(o1), BR(o2), &h.pp,
                                               NULL) == BM_OK,
                  "adaptive push %d", it);
            CHECK(rel_l2_ff((const float *)o2.contents, h.r_uo, 3u * h.n) <
                      1e-5,
                  "adaptive push parity %d", it);
            CHECK(bm_gpu_plasma_coulomb_collide_f32(ctx, h.cn, BR(cx), BR(cu),
                                                    BR(co), &h.cp,
                                                    &info) == BM_OK,
                  "adaptive collide %d", it);
            CHECK(rel_l2_ff((const float *)co.contents, h.r_cuo, 3u * h.cn) <
                      1e-5,
                  "adaptive collide parity %d", it);
            CHECK(info.gpu_items + info.cpu_items == h.cn, "items");
            if (it == 0 || it == 64) {
                split_at[1][it == 64] =
                    info.gpu_items > 0u && info.cpu_items > 0u;
            }
        }
        CHECK(split_at[0][0] && split_at[0][1] && split_at[1][0] &&
                  split_at[1][1],
              "recalibration windows %d %d %d %d", split_at[0][0],
              split_at[0][1], split_at[1][0], split_at[1][1]);
        // Deposition runs on the GPU alone under HETERO.
        bm_plasma_info info;
        id<MTLBuffer> rho = shb(dev, NULL, h.cells * 4u), j = shb(dev, NULL, g3);
        CHECK(bm_gpu_plasma_deposit_f32(ctx, h.n, BR(x), BR(o1), BR(rho),
                                        BR(j), &h.dp, &info) == BM_OK &&
                  info.gpu_items == h.n && info.cpu_items == 0u,
              "hetero deposit on the GPU");
    }
    hw_case_free(&h);
    bm_gpu_plasma_free(ctx);
    return 0;
}

// Fills a buffer with 0xA5, then copies src (when given) at off.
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

static const float *at(id<MTLBuffer> b, size_t off)
{
    return (const float *)((const char *)b.contents + off);
}

// All six encoders in one command buffer at 4-byte offsets: the gather
// feeds a pre-gathered push, whose positions feed the deposit; the two steps
// and the collision run on their own state.
static int test_hw_single_cb_chaining_and_canaries(id<MTLDevice> dev,
                                                   id<MTLCommandQueue> q)
{
    bm_gpu_plasma *ctx = mk_ctx(dev, q, BM_PLASMA_GPU);
    CHECK(ctx != NULL, "ctx");
    hw_case h;
    hw_case_make(&h, 3001u, 5u, 3500u);
    const uint32_t n = h.n, cn = h.cn;
    const size_t m3 = (size_t)n * 12u, g3 = h.cells * 12u, g1 = h.cells * 4u;
    const size_t c3 = (size_t)cn * 12u, O = 4u, T = 64u;
    const size_t S = BM_PLASMA_SUMMARY_WORDS * 4u;
    // CPU chain references: push from the CPU-gathered fields, deposit from
    // the pushed positions.
    bm_plasma_push_params pp = h.pp;
    pp.flags = 0u;
    float *rx = fnew(3u * n), *ru = fnew(3u * n);
    CHECK(bm_cpu_plasma_boris_push_f32(n, h.x, h.u, h.r_ep, h.r_bp, rx, ru,
                                       &pp, NULL) == BM_OK,
          "ref push");
    float *rrho = fnew(h.cells), *rj = fnew(3u * h.cells);
    CHECK(bm_cpu_plasma_deposit_f32(n, h.x, rx, rrho, rj, &h.dp) == BM_OK,
          "ref deposit");
    @autoreleasepool {
        id<MTLBuffer> x = canary_buf(dev, O, m3, T, h.x);
        id<MTLBuffer> u = canary_buf(dev, O, m3, T, h.u);
        id<MTLBuffer> e = canary_buf(dev, O, g3, T, h.e);
        id<MTLBuffer> b = canary_buf(dev, O, g3, T, h.b);
        id<MTLBuffer> ep = canary_buf(dev, O, m3, T, NULL);
        id<MTLBuffer> bp = canary_buf(dev, O, m3, T, NULL);
        id<MTLBuffer> xo = canary_buf(dev, O, m3, T, NULL);
        id<MTLBuffer> uo = canary_buf(dev, O, m3, T, NULL);
        id<MTLBuffer> rho = canary_buf(dev, O, g1, T, NULL);
        id<MTLBuffer> j = canary_buf(dev, O, g3, T, NULL);
        id<MTLBuffer> ex = canary_buf(dev, O, m3, T, h.x);
        id<MTLBuffer> eu = canary_buf(dev, O, m3, T, h.u);
        id<MTLBuffer> ee = canary_buf(dev, O, g3, T, h.e);
        id<MTLBuffer> eb = canary_buf(dev, O, g3, T, h.b);
        id<MTLBuffer> ej = canary_buf(dev, O, g3, T, NULL);
        id<MTLBuffer> sx = canary_buf(dev, O, m3, T, h.x);
        id<MTLBuffer> su = canary_buf(dev, O, m3, T, h.u);
        id<MTLBuffer> sr = canary_buf(dev, O, g1, T, NULL);
        id<MTLBuffer> sf = canary_buf(dev, O, g1, T, NULL);
        id<MTLBuffer> se = canary_buf(dev, O, g3, T, NULL);
        id<MTLBuffer> cx = canary_buf(dev, O, c3, T, h.cx);
        id<MTLBuffer> cu = canary_buf(dev, O, c3, T, h.cu);
        id<MTLBuffer> co = canary_buf(dev, O, c3, T, NULL);
        id<MTLBuffer> sums[6];
        for (int k = 0; k < 6; k++) sums[k] = canary_buf(dev, O, S, T, NULL);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_plasma_gather_fields_f32_encode(
                  ctx, BR(cb), n, BR(x), O, BR(e), O, BR(b), O, BR(ep), O,
                  BR(bp), O, BR(sums[0]), O, &h.gp) == BM_OK,
              "gather encode");
        CHECK(bm_gpu_plasma_boris_push_f32_encode(
                  ctx, BR(cb), n, BR(x), O, BR(u), O, BR(ep), O, BR(bp), O,
                  BR(xo), O, BR(uo), O, BR(sums[1]), O, &pp) == BM_OK,
              "push encode");
        CHECK(bm_gpu_plasma_deposit_f32_encode(
                  ctx, BR(cb), n, BR(x), O, BR(xo), O, BR(rho), O, BR(j), O,
                  BR(sums[2]), O, &h.dp) == BM_OK,
              "deposit encode");
        CHECK(bm_gpu_plasma_em_pic_step_f32_encode(
                  ctx, BR(cb), n, BR(ex), O, BR(eu), O, BR(ee), O, BR(eb), O,
                  BR(ej), O, BR(sums[3]), O, &h.ep) == BM_OK,
              "em encode");
        CHECK(bm_gpu_plasma_es_pic_step_f32_encode(
                  ctx, BR(cb), n, BR(sx), O, BR(su), O, BR(sr), O, BR(sf), O,
                  BR(se), O, BR(sums[4]), O, &h.sp) == BM_OK,
              "es encode");
        CHECK(bm_gpu_plasma_coulomb_collide_f32_encode(
                  ctx, BR(cb), cn, BR(cx), O, BR(cu), O, BR(co), O,
                  BR(sums[5]), O, &h.cp) == BM_OK,
              "collide encode");
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted, "cb status");
        id<MTLBuffer> all[] = {x,  u,  e,  b,  ep, bp, xo, uo, rho, j,
                               ex, eu, ee, eb, ej, sx, su, sr, sf,  se,
                               cx, cu, co};
        const size_t lens[] = {m3, m3, g3, g3, m3, m3, m3, m3, g1, g3, m3, m3,
                               g3, g3, g3, m3, m3, g1, g1, g3, c3, c3, c3};
        for (size_t k = 0u; k < sizeof lens / sizeof lens[0]; k++) {
            CHECK(canary_ok(all[k], O, lens[k]), "canary %zu", k);
        }
        for (int k = 0; k < 6; k++) {
            CHECK(canary_ok(sums[k], O, S), "summary canary %d", k);
            const uint32_t *w = (const uint32_t *)at(sums[k], O);
            CHECK(w[3] == 0u && w[0] == (k == 5 ? cn : n),
                  "summary %d: %u %u", k, w[0], w[3]);
        }
        CHECK(rel_l2_ff(at(ep, O), h.r_ep, 3u * n) < 1e-5 &&
                  rel_l2_ff(at(bp, O), h.r_bp, 3u * n) < 1e-5,
              "chain gather");
        CHECK(rel_l2_wrap(at(xo, O), rx, n, &h.g) < 1e-5 &&
                  rel_l2_ff(at(uo, O), ru, 3u * n) < 1e-5,
              "chain push");
        CHECK(rel_l2_ff(at(rho, O), rrho, h.cells) < 1e-5 &&
                  rel_l2_ff(at(j, O), rj, 3u * h.cells) < 1e-5,
              "chain deposit");
        CHECK(rel_l2_wrap(at(ex, O), h.r_emx, n, &h.g) < 1e-4 &&
                  rel_l2_ff(at(eu, O), h.r_emu, 3u * n) < 1e-4 &&
                  rel_l2_ff(at(ee, O), h.r_eme, 3u * h.cells) < 1e-4 &&
                  rel_l2_ff(at(eb, O), h.r_emb, 3u * h.cells) < 1e-4 &&
                  rel_l2_ff(at(ej, O), h.r_emj, 3u * h.cells) < 1e-4,
              "chain em");
        CHECK(rel_l2_wrap(at(sx, O), h.r_esx, n, &h.g) < 1e-4 &&
                  rel_l2_ff(at(su, O), h.r_esu, 3u * n) < 1e-4 &&
                  rel_l2_ff(at(sr, O), h.r_esrho, h.cells) < 1e-4 &&
                  rel_l2_ff(at(sf, O), h.r_esphi, h.cells) < 1e-4 &&
                  rel_l2_ff(at(se, O), h.r_ese, 3u * h.cells) < 1e-4,
              "chain es");
        CHECK(rel_l2_ff(at(co, O), h.r_cuo, 3u * cn) < 1e-5, "chain collide");
    }
    free(rx);
    free(ru);
    free(rrho);
    free(rj);
    hw_case_free(&h);
    bm_gpu_plasma_free(ctx);
    return 0;
}

typedef struct hw_tsan_ctx {
    bm_gpu_plasma *ctx;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    const hw_case *h;
    int fails;
} hw_tsan_ctx;

static void *hw_tsan_worker(void *arg)
{
    hw_tsan_ctx *c = (hw_tsan_ctx *)arg;
    @autoreleasepool {
        for (int it = 0; it < 3; it++) {
            if (hw_ops(c->ctx, c->dev, c->q, c->h, 0, 0, "tsan") != 0) {
                c->fails++;
            }
        }
    }
    return NULL;
}

static int test_hw_4caller_shared_engine_tsan(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    static const bm_plasma_mode modes[2] = {BM_PLASMA_HETERO, BM_PLASMA_GPU};
    for (int mi = 0; mi < 2; mi++) {
        bm_gpu_plasma *ctx = mk_ctx(dev, q, modes[mi]);
        CHECK(ctx != NULL, "ctx");
        hw_case hc[4];
        hw_tsan_ctx cs[4];
        pthread_t th[4];
        for (int i = 0; i < 4; i++) {
            hw_case_make(&hc[i], 12011u + (uint32_t)i * 101u, 6u,
                         3600u + (uint64_t)i);
            cs[i] = (hw_tsan_ctx){ctx, dev, q, &hc[i], 0};
        }
        for (int i = 0; i < 4; i++) {
            CHECK(pthread_create(&th[i], NULL, hw_tsan_worker, &cs[i]) == 0,
                  "pthread_create");
        }
        for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
        for (int i = 0; i < 4; i++) {
            CHECK(cs[i].fails == 0, "caller %d failed", i);
            hw_case_free(&hc[i]);
        }
        bm_gpu_plasma_free(ctx);
    }
    return 0;
}

static int test_hw_edge_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_plasma *gctx = mk_ctx(dev, q, BM_PLASMA_GPU);
    bm_gpu_plasma *hctx = mk_ctx(dev, q, BM_PLASMA_HETERO);
    CHECK(gctx != NULL && hctx != NULL, "ctx");

    // 1. Fused-gather push: NONFINITE in Yee grid outranks RANGE in u.
    {
        bm_plasma_grid g = grid_of(4u, 4u, 4u, 1.0f, BM_PLASMA_PERIODIC);
        const size_t cells = cells_of(&g);
        float *e = (float *)malloc(cells * 12u);
        CHECK(e != NULL, "alloc");
        for (size_t i = 0u; i < 3u * cells; i++) e[i] = NAN;
        float x[3] = {0.5f, 0.5f, 0.5f}, u[3] = {2.0e18f, 0.0f, 0.0f};
        id<MTLBuffer> bx = shb(dev, x, 12u), bu = shb(dev, u, 12u);
        id<MTLBuffer> be = shb(dev, e, cells * 12u);
        id<MTLBuffer> bb = shb(dev, NULL, cells * 12u);
        memset(bb.contents, 0, cells * 12u);
        id<MTLBuffer> bxo = shb(dev, NULL, 12u), buo = shb(dev, NULL, 12u);
        bm_plasma_push_params pp =
            push_of(g, BM_PLASMA_CIC, BM_PLASMA_BORIS, 1.0f, 1);
        CHECK(bm_gpu_plasma_boris_push_f32(gctx, 1u, BR(bx), BR(bu), BR(be),
                                           BR(bb), BR(bxo), BR(buo), &pp,
                                           NULL) == BM_ERR_NONFINITE,
              "gpu fused push nonfinite over range");
        free(e);
    }

    // 2. Periodic wrap xa * inv_len overflow reports NONFINITE on GPU.
    {
        bm_plasma_grid g = {4u, 4u, 4u, 1.0e-12f, 1.0e-12f, 1.0e-12f,
                            BM_PLASMA_PERIODIC};
        float x[3] = {0.5e-12f, 0.5e-12f, 0.5e-12f};
        float u[3] = {1.0e18f, 0.0f, 0.0f}, z[3] = {0};
        id<MTLBuffer> bx = shb(dev, x, 12u), bu = shb(dev, u, 12u);
        id<MTLBuffer> be = shb(dev, z, 12u), bb = shb(dev, z, 12u);
        id<MTLBuffer> bxo = shb(dev, NULL, 12u), buo = shb(dev, NULL, 12u);
        bm_plasma_push_params pp;
        memset(&pp, 0, sizeof pp);
        pp.grid = g;
        pp.shape = BM_PLASMA_CIC;
        pp.pusher = BM_PLASMA_BORIS;
        pp.q = 0.0f;
        pp.m = 1.0f;
        pp.dt = 1.0e12f;
        pp.c = 0.0f;
        CHECK(bm_gpu_plasma_boris_push_f32(gctx, 1u, BR(bx), BR(bu), BR(be),
                                           BR(bb), BR(bxo), BR(buo), &pp,
                                           NULL) == BM_ERR_NONFINITE,
              "gpu periodic wrap overflow");
    }

    // 3. Collision: x RANGE + u NaN, unsorted nh > cells, and HETERO seam NaN.
    {
        bm_plasma_grid g = {4u, 4u, 4u, 1.0f, 1.0f, 1.0f, BM_PLASMA_PERIODIC};
        bm_plasma_collide_params cp;
        memset(&cp, 0, sizeof cp);
        cp.grid = g;
        cp.q = 1.0f;
        cp.m = 1.0f;
        cp.weight = 1.0f;
        cp.dt = 0.1f;
        cp.eps0 = 1.0f;
        cp.coulomb_log = 5.0f;
        cp.seed = 42u;
        cp.step = 1u;

        // 3a. x out-of-range + u NaN.
        float x0[6] = {-1.0f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
        float u0[6] = {NAN, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
        id<MTLBuffer> bx0 = shb(dev, x0, sizeof x0);
        id<MTLBuffer> bu0 = shb(dev, u0, sizeof u0);
        id<MTLBuffer> bo0 = shb(dev, NULL, sizeof u0);
        CHECK(bm_gpu_plasma_coulomb_collide_f32(gctx, 2u, BR(bx0), BR(bu0),
                                                BR(bo0), &cp, NULL) ==
                  BM_ERR_NONFINITE,
              "gpu collide nonfinite u on range x");

        // 3b. Unsorted 256 particles (> 64 cells) with u[200] = NaN.
        const uint32_t nu = 256u;
        float *xu = (float *)malloc((size_t)nu * 12u);
        float *uu = (float *)calloc((size_t)nu * 3u, sizeof(float));
        CHECK(xu != NULL && uu != NULL, "alloc");
        for (uint32_t i = 0u; i < nu; i++) {
            xu[3u * i] = (i & 1u) ? 1.5f : 0.5f;
            xu[3u * i + 1u] = 0.5f;
            xu[3u * i + 2u] = 0.5f;
            uu[3u * i] = 0.5f;
        }
        uu[3u * 200u] = NAN;
        id<MTLBuffer> bxu = shb(dev, xu, (size_t)nu * 12u);
        id<MTLBuffer> buu = shb(dev, uu, (size_t)nu * 12u);
        id<MTLBuffer> bou = shb(dev, NULL, (size_t)nu * 12u);
        CHECK(bm_gpu_plasma_coulomb_collide_f32(gctx, nu, BR(bxu), BR(buu),
                                                BR(bou), &cp, NULL) ==
                  BM_ERR_NONFINITE,
              "gpu unsorted collide catches late nonfinite");

        // 3c. HETERO split=0.5: GPU RANGE in cell 0 + seam cell NaN at split.
        for (uint32_t i = 0u; i < nu; i++) {
            xu[3u * i] = i < 32u ? 0.5f : 1.5f;
            xu[3u * i + 1u] = 0.5f;
            xu[3u * i + 2u] = 0.5f;
            uu[3u * i] = 0.5f;
        }
        uu[0] = 2.0e18f;
        uu[3u * 128u] = NAN;
        memcpy(bxu.contents, xu, (size_t)nu * 12u);
        memcpy(buu.contents, uu, (size_t)nu * 12u);
        CHECK(bm_gpu_plasma_set_split(hctx, 0.5f) == BM_OK, "set_split");
        CHECK(bm_gpu_plasma_coulomb_collide_f32(hctx, nu, BR(bxu), BR(buu),
                                                BR(bou), &cp, NULL) ==
                  BM_ERR_NONFINITE,
              "hetero collide seam nonfinite over gpu range");
        free(xu);
        free(uu);

        // 3d. CPU vs GPU parity for g^3 > FLT_MAX.
        float xg[6] = {0.5f, 0.5f, 0.5f, 0.6f, 0.5f, 0.5f};
        float ug[6] = {5.0e12f, 0.0f, 0.0f, -5.0e12f, 0.0f, 0.0f};
        float cuo[6] = {0};
        cp.q = 1.0e6f;
        cp.weight = 5.0e6f;
        cp.dt = 1.0f;
        cp.coulomb_log = 100.0f;
        cp.seed = 139u;
        CHECK(bm_cpu_plasma_coulomb_collide_f32(2u, xg, ug, cuo, &cp, NULL) ==
                  BM_OK,
              "cpu large g");
        id<MTLBuffer> bxg = shb(dev, xg, sizeof xg);
        id<MTLBuffer> bug = shb(dev, ug, sizeof ug);
        id<MTLBuffer> bog = shb(dev, NULL, sizeof ug);
        CHECK(bm_gpu_plasma_coulomb_collide_f32(gctx, 2u, BR(bxg), BR(bug),
                                                BR(bog), &cp, NULL) == BM_OK,
              "gpu large g");
        CHECK(rel_l2_ff((const float *)bog.contents, cuo, 6u) < 1e-5,
              "gpu vs cpu large g parity");
    }

    // 4. Multi-substep EM decelerating post-step max_u and summary[2] parity.
    {
        bm_plasma_grid g = {4u, 4u, 4u, 1.0f, 1.0f, 1.0f, BM_PLASMA_PERIODIC};
        const size_t cells = cells_of(&g);
        bm_plasma_em_params ep =
            em_of(g, BM_PLASMA_CIC, BM_PLASMA_BORIS, 1.0e-4f, 1.0e-4f, 0.2f, 2u);
        float x0[3] = {1.5f, 1.5f, 1.5f}, u0[3] = {1.0f, 0.0f, 0.0f};
        float *ec = (float *)calloc(cells * 3u, sizeof(float));
        float *bc = (float *)calloc(cells * 3u, sizeof(float));
        float *jc = (float *)calloc(cells * 3u, sizeof(float));
        CHECK(ec != NULL && bc != NULL && jc != NULL, "alloc");
        for (size_t i = 0u; i < cells; i++) ec[i] = -2.0f;
        float xc[3], uc[3];
        memcpy(xc, x0, sizeof xc);
        memcpy(uc, u0, sizeof uc);
        bm_plasma_info ci, gi;
        CHECK(bm_cpu_plasma_em_pic_step_f32(1u, xc, uc, ec, bc, jc, &ep, &ci) ==
                  BM_OK,
              "cpu em decel");
        for (size_t i = 0u; i < cells; i++) ec[i] = -2.0f;
        memset(ec + cells, 0, cells * 8u);
        memset(bc, 0, cells * 12u);
        id<MTLBuffer> bx = shb(dev, x0, 12u), bu = shb(dev, u0, 12u);
        id<MTLBuffer> be = shb(dev, ec, cells * 12u);
        id<MTLBuffer> bb = shb(dev, bc, cells * 12u);
        id<MTLBuffer> bj = shb(dev, NULL, cells * 12u);
        CHECK(bm_gpu_plasma_em_pic_step_f32(gctx, 1u, BR(bx), BR(bu), BR(be),
                                            BR(bb), BR(bj), &ep, &gi) == BM_OK,
              "gpu em decel");
        CHECK(ci.max_u < 0.35f && fabsf(gi.max_u - ci.max_u) < 1e-4f,
              "em post-step max_u cpu=%.5f gpu=%.5f", ci.max_u, gi.max_u);

        // Also check encode summary[2] matches post-step max_u.
        memcpy(bx.contents, x0, 12u);
        memcpy(bu.contents, u0, 12u);
        memcpy(be.contents, ec, cells * 12u);
        memset(bb.contents, 0, cells * 12u);
        id<MTLBuffer> sum = shb(dev, NULL, BM_PLASMA_SUMMARY_WORDS * 4u);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_plasma_em_pic_step_f32_encode(
                  gctx, BR(cb), 1u, BR(bx), 0u, BR(bu), 0u, BR(be), 0u, BR(bb),
                  0u, BR(bj), 0u, BR(sum), 0u, &ep) == BM_OK,
              "em decel encode");
        [cb commit];
        [cb waitUntilCompleted];
        float smu = 0.0f;
        memcpy(&smu, (const uint32_t *)sum.contents + 2, sizeof smu);
        CHECK(fabsf(smu - ci.max_u) < 1e-4f,
              "em encode summary max_u=%.5f cpu=%.5f", smu, ci.max_u);
        free(ec);
        free(bc);
        free(jc);
    }

    // 4b. Multi-substep ES decelerating post-step max_u and summary[2] parity.
    {
        bm_plasma_grid g = {4u, 4u, 4u, 1.0f, 1.0f, 1.0f, BM_PLASMA_PERIODIC};
        const size_t cells = cells_of(&g);
        bm_plasma_es_params sp = es_of(g, BM_PLASMA_CIC, 1.0f, 1.0f, 0.25f, 3u);
        // Two like-charged particles approaching head-on decelerate each substep.
        float x0[6] = {1.5f, 1.5f, 1.5f, 2.5f, 1.5f, 1.5f};
        float u0[6] = {0.8f, 0.0f, 0.0f, -0.8f, 0.0f, 0.0f};
        float xc[6], uc[6];
        memcpy(xc, x0, sizeof xc);
        memcpy(uc, u0, sizeof uc);
        float *rc = (float *)calloc(cells, sizeof(float));
        float *pc = (float *)calloc(cells, sizeof(float));
        float *ec = (float *)calloc(cells * 3u, sizeof(float));
        CHECK(rc != NULL && pc != NULL && ec != NULL, "alloc");
        bm_plasma_info ci, gi;
        CHECK(bm_cpu_plasma_es_pic_step_f32(2u, xc, uc, rc, pc, ec, &sp, &ci) ==
                  BM_OK,
              "cpu es decel");
        id<MTLBuffer> bx = shb(dev, x0, sizeof x0), bu = shb(dev, u0, sizeof u0);
        id<MTLBuffer> br = shb(dev, NULL, cells * 4u);
        id<MTLBuffer> bp = shb(dev, NULL, cells * 4u);
        id<MTLBuffer> be = shb(dev, NULL, cells * 12u);
        CHECK(bm_gpu_plasma_es_pic_step_f32(gctx, 2u, BR(bx), BR(bu), BR(br),
                                            BR(bp), BR(be), &sp, &gi) == BM_OK,
              "gpu es decel");
        CHECK(ci.max_u < 0.78f && fabsf(gi.max_u - ci.max_u) < 1e-4f,
              "es post-step max_u cpu=%.5f gpu=%.5f", ci.max_u, gi.max_u);
        memcpy(bx.contents, x0, sizeof x0);
        memcpy(bu.contents, u0, sizeof u0);
        id<MTLBuffer> sum = shb(dev, NULL, BM_PLASMA_SUMMARY_WORDS * 4u);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_plasma_es_pic_step_f32_encode(
                  gctx, BR(cb), 2u, BR(bx), 0u, BR(bu), 0u, BR(br), 0u, BR(bp),
                  0u, BR(be), 0u, BR(sum), 0u, &sp) == BM_OK,
              "es decel encode");
        [cb commit];
        [cb waitUntilCompleted];
        float smu = 0.0f;
        memcpy(&smu, (const uint32_t *)sum.contents + 2, sizeof smu);
        CHECK(fabsf(smu - ci.max_u) < 1e-4f,
              "es encode summary max_u=%.5f cpu=%.5f", smu, ci.max_u);
        free(rc);
        free(pc);
        free(ec);
    }

    // 5. pl_ke overflow safety when post-push |u| > 1.84e19 (|u|^2 > FLT_MAX).
    {
        bm_plasma_grid g = {4u, 4u, 4u, 1.0f, 1.0f, 1.0f, BM_PLASMA_PERIODIC};
        const size_t cells = cells_of(&g);
        bm_plasma_em_params ep =
            em_of(g, BM_PLASMA_CIC, BM_PLASMA_BORIS, 1.0e8f, 1.0f, 0.5f, 1u);
        float x0[3] = {1.5f, 1.5f, 1.5f}, u0[3] = {0.0f, 0.0f, 0.0f};
        float *ec = (float *)calloc(cells * 3u, sizeof(float));
        float *bc = (float *)calloc(cells * 3u, sizeof(float));
        float *jc = (float *)calloc(cells * 3u, sizeof(float));
        CHECK(ec != NULL && bc != NULL && jc != NULL, "alloc");
        for (size_t i = 0u; i < cells; i++) ec[i] = 1.0e12f;
        float xc[3], uc[3];
        memcpy(xc, x0, sizeof xc);
        memcpy(uc, u0, sizeof uc);
        bm_plasma_info ci, gi;
        CHECK(bm_cpu_plasma_em_pic_step_f32(1u, xc, uc, ec, bc, jc, &ep, &ci) ==
                  BM_OK,
              "cpu em large ke");
        for (size_t i = 0u; i < cells; i++) ec[i] = 1.0e12f;
        memset(ec + cells, 0, cells * 8u);
        memset(bc, 0, cells * 12u);
        id<MTLBuffer> bx = shb(dev, x0, 12u), bu = shb(dev, u0, 12u);
        id<MTLBuffer> be = shb(dev, ec, cells * 12u);
        id<MTLBuffer> bb = shb(dev, bc, cells * 12u);
        id<MTLBuffer> bj = shb(dev, NULL, cells * 12u);
        CHECK(bm_gpu_plasma_em_pic_step_f32(gctx, 1u, BR(bx), BR(bu), BR(be),
                                            BR(bb), BR(bj), &ep, &gi) == BM_OK,
              "gpu em large ke");
        CHECK(gi.max_u > 2.0e19f && isfinite(gi.kinetic_energy) &&
                  fabs(gi.kinetic_energy - ci.kinetic_energy) /
                          ci.kinetic_energy <
                      1e-4,
              "gpu large ke %.6e vs cpu %.6e", gi.kinetic_energy,
              ci.kinetic_energy);
        free(ec);
        free(bc);
        free(jc);
    }

    bm_gpu_plasma_free(hctx);
    bm_gpu_plasma_free(gctx);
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
        RUN(test_hw_create_and_guards, dev, q);
        RUN(test_hw_gpu_parity, dev, q);
        RUN(test_hw_summary_codes, dev, q);
        RUN(test_hw_private_matrix, dev, q);
        RUN(test_hw_hetero_splits_and_recal, dev, q);
        RUN(test_hw_single_cb_chaining_and_canaries, dev, q);
        RUN(test_hw_edge_parity, dev, q);
        RUN(test_hw_4caller_shared_engine_tsan, dev, q);
    }
    if (g_fails != 0) return 1;
    printf("plasma_hw: all checks passed\n");
    return 0;
}
