// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <baremetal/mpm.h>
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

#define RUN(fn)                                                                \
    do {                                                                       \
        if (fn() != 0) {                                                       \
            fprintf(stderr, "  -> test %s failed\n", #fn);                     \
            return 1;                                                          \
        }                                                                      \
    } while (0)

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

static float rng_sym(uint64_t *s, double scale)
{
    return (float)((2.0 * rng_u01(s) - 1.0) * scale);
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
    double *d = dnew(n);
    for (size_t i = 0u; i < n; i++) d[i] = a != NULL ? (double)a[i] : 0.0;
    return d;
}

static double rel_l2(const float *a, const double *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double d = (double)a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    if (!isfinite(num)) return INFINITY;
    return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

static double rel_l2_ff(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    if (!isfinite(num)) return INFINITY;
    return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

static int all_finite(const float *a, size_t n)
{
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i])) return 0;
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Double 3x3 helpers
// ---------------------------------------------------------------------------

static void d_mul(const double *a, const double *b, double *o)
{
    double t[9];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            t[r * 3 + c] = a[r * 3 + 0] * b[0 * 3 + c] +
                           a[r * 3 + 1] * b[1 * 3 + c] +
                           a[r * 3 + 2] * b[2 * 3 + c];
        }
    }
    memcpy(o, t, sizeof t);
}

static void d_mul_bt(const double *a, const double *b, double *o)
{
    double t[9];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            t[r * 3 + c] = a[r * 3 + 0] * b[c * 3 + 0] +
                           a[r * 3 + 1] * b[c * 3 + 1] +
                           a[r * 3 + 2] * b[c * 3 + 2];
        }
    }
    memcpy(o, t, sizeof t);
}

static double d_det(const double *f)
{
    return f[0] * (f[4] * f[8] - f[5] * f[7]) -
           f[1] * (f[3] * f[8] - f[5] * f[6]) +
           f[2] * (f[3] * f[7] - f[4] * f[6]);
}

static void d_rot(uint64_t *s, double *r)
{
    double q[4], l = 0.0;
    for (int i = 0; i < 4; i++) {
        q[i] = 2.0 * rng_u01(s) - 1.0;
        l += q[i] * q[i];
    }
    l = sqrt(l > 1e-12 ? l : 1.0);
    const double w = q[0] / l, x = q[1] / l, y = q[2] / l, z = q[3] / l;
    const double m[9] = {1 - 2 * (y * y + z * z), 2 * (x * y - w * z),
                         2 * (x * z + w * y),     2 * (x * y + w * z),
                         1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                         2 * (x * z - w * y),     2 * (y * z + w * x),
                         1 - 2 * (x * x + y * y)};
    memcpy(r, m, sizeof m);
}

// F = Q1 diag(s) Q2^T with s in [lo, hi]; neg flips the sign of s2.
static void rand_f_svd(uint64_t *s, double lo, double hi, int neg, float *f)
{
    double q1[9], q2[9], d[9] = {0}, t[9];
    d_rot(s, q1);
    d_rot(s, q2);
    for (int k = 0; k < 3; k++) d[k * 4] = lo + (hi - lo) * rng_u01(s);
    if (neg) d[8] = -d[8];
    d_mul(q1, d, t);
    d_mul_bt(t, q2, t);
    for (int k = 0; k < 9; k++) f[k] = (float)t[k];
}

// ---------------------------------------------------------------------------
// Pure-double references
// ---------------------------------------------------------------------------

static void d_jac(double *spp, double *sqq, double *spq, double *spr,
                  double *sqr, double *a0, double *b0, double *a1, double *b1,
                  double *a2, double *b2)
{
    const double apq = *spq;
    if (apq == 0.0) return;
    const double th = (*sqq - *spp) / (2.0 * apq);
    double t = 1.0 / (fabs(th) + sqrt(th * th + 1.0));
    if (th < 0.0) t = -t;
    const double c = 1.0 / sqrt(t * t + 1.0), s = t * c;
    *spp -= t * apq;
    *sqq += t * apq;
    *spq = 0.0;
    const double pr = *spr, qr = *sqr;
    *spr = c * pr - s * qr;
    *sqr = s * pr + c * qr;
    double *pa[3] = {a0, a1, a2}, *pb[3] = {b0, b1, b2};
    for (int r = 0; r < 3; r++) {
        const double x = *pa[r], y = *pb[r];
        *pa[r] = c * x - s * y;
        *pb[r] = s * x + c * y;
    }
}

static void d_qr(double *b, double *u, int i, int j)
{
    const double a = b[i * 3 + i], bb = b[j * 3 + i];
    const double r = sqrt(a * a + bb * bb);
    const double c = r > 0.0 ? a / r : 1.0, s = r > 0.0 ? bb / r : 0.0;
    for (int k = 0; k < 3; k++) {
        const double x = b[i * 3 + k], y = b[j * 3 + k];
        b[i * 3 + k] = c * x + s * y;
        b[j * 3 + k] = c * y - s * x;
        const double p = u[k * 3 + i], q = u[k * 3 + j];
        u[k * 3 + i] = c * p + s * q;
        u[k * 3 + j] = c * q - s * p;
    }
}

// Converged cyclic Jacobi SVD with the engine's sign and order conventions.
static void ref_svd3(const double *a, double *u, double *sig, double *v)
{
    double s00 = 0, s01 = 0, s02 = 0, s11 = 0, s12 = 0, s22 = 0;
    for (int k = 0; k < 3; k++) {
        const double x = a[k * 3], y = a[k * 3 + 1], z = a[k * 3 + 2];
        s00 += x * x;
        s01 += x * y;
        s02 += x * z;
        s11 += y * y;
        s12 += y * z;
        s22 += z * z;
    }
    double v00 = 1, v01 = 0, v02 = 0, v10 = 0, v11 = 1, v12 = 0, v20 = 0,
           v21 = 0, v22 = 1;
    for (int sw = 0; sw < 30; sw++) {
        d_jac(&s00, &s11, &s01, &s02, &s12, &v00, &v01, &v10, &v11, &v20,
              &v21);
        d_jac(&s00, &s22, &s02, &s01, &s12, &v00, &v02, &v10, &v12, &v20,
              &v22);
        d_jac(&s11, &s22, &s12, &s01, &s02, &v01, &v02, &v11, &v12, &v21,
              &v22);
    }
    const double vv[9] = {v00, v01, v02, v10, v11, v12, v20, v21, v22};
    memcpy(v, vv, sizeof vv);
    double b[9], nrm[3];
    d_mul(a, v, b);
    for (int c = 0; c < 3; c++) {
        nrm[c] = b[c] * b[c] + b[3 + c] * b[3 + c] + b[6 + c] * b[6 + c];
    }
    static const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int k = 0; k < 3; k++) {
        const int i = pairs[k][0], j = pairs[k][1];
        if (!(nrm[i] < nrm[j])) continue;
        for (int r = 0; r < 3; r++) {
            const double bi = b[r * 3 + i], vi = v[r * 3 + i];
            b[r * 3 + i] = b[r * 3 + j];
            b[r * 3 + j] = -bi;
            v[r * 3 + i] = v[r * 3 + j];
            v[r * 3 + j] = -vi;
        }
        const double t = nrm[i];
        nrm[i] = nrm[j];
        nrm[j] = t;
    }
    for (int k = 0; k < 9; k++) u[k] = (k % 4 == 0) ? 1.0 : 0.0;
    d_qr(b, u, 0, 1);
    d_qr(b, u, 0, 2);
    d_qr(b, u, 1, 2);
    sig[0] = b[0];
    sig[1] = b[4];
    sig[2] = b[8];
}

typedef struct dmat {
    int model;
    double mu, la, lo, hi, hard, cdp, bulk, gamma;
} dmat;

static void dmat_init(dmat *d, const bm_mpm_material *m)
{
    d->model = (int)m->model;
    d->mu = m->mu;
    d->la = m->lambda;
    d->lo = 1.0 - (double)m->theta_c;
    d->hi = 1.0 + (double)m->theta_s;
    d->hard = m->hardening;
    d->bulk = m->bulk;
    d->gamma = m->gamma;
    d->cdp = 0.0;
    if (m->model == BM_MPM_SAND) {
        const double sp = sin((double)m->friction_deg * M_PI / 180.0);
        const double alpha = sqrt(2.0 / 3.0) * 2.0 * sp / (3.0 - sp);
        d->cdp = (3.0 * d->la + 2.0 * d->mu) / (2.0 * d->mu) * alpha;
    }
}

static void d_udw(const double *u, const double *d, const double *w,
                  double *out)
{
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            out[r * 3 + c] = u[r * 3] * d[0] * w[c * 3] +
                             u[r * 3 + 1] * d[1] * w[c * 3 + 1] +
                             u[r * 3 + 2] * d[2] * w[c * 3 + 2];
        }
    }
}

static void ref_model(const dmat *m, const double *f, double pl, double *fo,
                      double *plo, double *tau)
{
    if (m->model == BM_MPM_FLUID) {
        double j = d_det(f);
        if (j < BM_MPM_FLUID_MIN_J) j = BM_MPM_FLUID_MIN_J;
        const double p = m->bulk * (pow(j, -m->gamma) - 1.0);
        for (int k = 0; k < 9; k++) {
            tau[k] = (k % 4 == 0) ? -j * p : 0.0;
            fo[k] = (k % 4 == 0) ? cbrt(j) : 0.0;
        }
        *plo = j;
        return;
    }
    double u[9], s[3], w[9], d[3];
    ref_svd3(f, u, s, w);
    if (m->model == BM_MPM_FIXED_COROTATED) {
        const double j = s[0] * s[1] * s[2];
        for (int k = 0; k < 3; k++) {
            d[k] = 2.0 * m->mu * (s[k] * s[k] - s[k]) + m->la * (j - 1.0) * j;
        }
        memcpy(fo, f, 9 * sizeof(double));
        *plo = pl;
    } else if (m->model == BM_MPM_SNOW) {
        double sc[3];
        for (int k = 0; k < 3; k++) {
            sc[k] = s[k] < m->lo ? m->lo : (s[k] > m->hi ? m->hi : s[k]);
        }
        const double jo = s[0] * s[1] * s[2], jn = sc[0] * sc[1] * sc[2];
        const double jp = pl * jo / jn;
        double e = (1.0 - jp) * m->hard;
        if (e < -BM_MPM_HARDEN_CAP) e = -BM_MPM_HARDEN_CAP;
        if (e > BM_MPM_HARDEN_CAP) e = BM_MPM_HARDEN_CAP;
        const double h = exp(e);
        for (int k = 0; k < 3; k++) {
            d[k] = 2.0 * m->mu * h * (sc[k] * sc[k] - sc[k]) +
                   m->la * h * (jn - 1.0) * jn;
        }
        d_udw(u, sc, w, fo);
        *plo = jp;
    } else {
        double e[3], hh[3], en[3], ex[3];
        for (int k = 0; k < 3; k++) {
            e[k] = log(s[k] > BM_MPM_SAND_MIN_SV ? s[k] : BM_MPM_SAND_MIN_SV);
        }
        const double tr = e[0] + e[1] + e[2];
        for (int k = 0; k < 3; k++) hh[k] = e[k] - tr / 3.0;
        const double nrm = sqrt(hh[0] * hh[0] + hh[1] * hh[1] + hh[2] * hh[2]);
        const double enrm = sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
        const double dg = nrm + m->cdp * tr;
        double dq = 0.0;
        if (tr >= 0.0) {
            for (int k = 0; k < 3; k++) en[k] = 0.0;
            dq = enrm;
        } else if (dg > 0.0) {
            for (int k = 0; k < 3; k++) en[k] = e[k] - dg / nrm * hh[k];
            dq = dg;
        } else {
            for (int k = 0; k < 3; k++) en[k] = e[k];
        }
        const double trn = en[0] + en[1] + en[2];
        for (int k = 0; k < 3; k++) {
            ex[k] = exp(en[k]);
            d[k] = 2.0 * m->mu * en[k] + m->la * trn;
        }
        d_udw(u, ex, w, fo);
        *plo = pl + dq;
    }
    d_udw(u, d, u, tau);
}

static void d_weights(double x, double inv_dx, double dx, uint32_t *b,
                      double *w, double *d)
{
    const double t = x * inv_dx - 0.5;
    const double bf = floor(t);
    const double fx = x * inv_dx - bf;
    *b = (uint32_t)bf;
    w[0] = 0.5 * (1.5 - fx) * (1.5 - fx);
    w[1] = 0.75 - (fx - 1.0) * (fx - 1.0);
    w[2] = 0.5 * (fx - 0.5) * (fx - 0.5);
    for (int k = 0; k < 3; k++) d[k] = ((double)k - fx) * dx;
}

static size_t nodes_of(const bm_mpm_grid *g)
{
    return (size_t)g->nx * g->ny * g->nz;
}

static void ref_p2g(uint32_t n, const double *x, const double *v,
                    const double *c, const double *tau, const bm_mpm_grid *g,
                    double mass, double vol, double dt, double *grid)
{
    memset(grid, 0, nodes_of(g) * 4u * sizeof(double));
    const double dx = g->dx, inv = 1.0 / g->dx;
    const double coef = -dt * vol * 4.0 * inv * inv;
    for (uint32_t p = 0u; p < n; p++) {
        uint32_t b[3];
        double w[3][3], d[3][3], a[9];
        for (int ax = 0; ax < 3; ax++) {
            d_weights(x[p * 3 + ax], inv, dx, &b[ax], w[ax], d[ax]);
        }
        for (int k = 0; k < 9; k++) {
            a[k] = mass * c[p * 9 + k] + (tau != NULL ? coef * tau[p * 9 + k]
                                                      : 0.0);
        }
        for (int k = 0; k < 3; k++) {
            for (int j = 0; j < 3; j++) {
                for (int i = 0; i < 3; i++) {
                    const double ww = w[0][i] * w[1][j] * w[2][k];
                    const double dp[3] = {d[0][i], d[1][j], d[2][k]};
                    double *nd = grid + (((size_t)(b[2] + k) * g->ny +
                                          (b[1] + j)) * g->nx + (b[0] + i)) *
                                            4u;
                    for (int r = 0; r < 3; r++) {
                        const double ad = a[r * 3] * dp[0] +
                                          a[r * 3 + 1] * dp[1] +
                                          a[r * 3 + 2] * dp[2];
                        nd[r] += ww * (mass * v[p * 3 + r] + ad);
                    }
                    nd[3] += ww * mass;
                }
            }
        }
    }
}

static void d_apply_bc(double *v, const double *nrm, int bc, double mu)
{
    if (bc == BM_MPM_BC_STICKY) {
        v[0] = v[1] = v[2] = 0.0;
        return;
    }
    const double vn = v[0] * nrm[0] + v[1] * nrm[1] + v[2] * nrm[2];
    if (!(vn < 0.0)) return;
    double t[3];
    for (int a = 0; a < 3; a++) t[a] = v[a] - vn * nrm[a];
    if (bc == BM_MPM_BC_SLIP) {
        memcpy(v, t, sizeof t);
        return;
    }
    const double lt = sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
    if (lt + mu * vn <= 0.0) {
        v[0] = v[1] = v[2] = 0.0;
        return;
    }
    for (int a = 0; a < 3; a++) v[a] = t[a] * (1.0 + mu * vn / lt);
}

static int d_coll_inside(const bm_mpm_collider *c, const double *xg,
                         double *nrm)
{
    double d[3];
    for (int a = 0; a < 3; a++) d[a] = xg[a] - c->center[a];
    if (c->kind == BM_MPM_COLLIDER_SPHERE) {
        const double l = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        if (!(l < c->radius)) return 0;
        for (int a = 0; a < 3; a++) nrm[a] = l > 0.0 ? d[a] / l : (a == 2);
        return 1;
    }
    if (c->kind == BM_MPM_COLLIDER_BOX) {
        double q[3];
        for (int a = 0; a < 3; a++) {
            q[a] = fabs(d[a]) - c->half[a];
            if (!(q[a] < 0.0)) return 0;
        }
        int ax = 0;
        if (q[1] > q[ax]) ax = 1;
        if (q[2] > q[ax]) ax = 2;
        nrm[0] = nrm[1] = nrm[2] = 0.0;
        nrm[ax] = d[ax] < 0.0 ? -1.0 : 1.0;
        return 1;
    }
    const double l = sqrt((double)c->normal[0] * c->normal[0] +
                          (double)c->normal[1] * c->normal[1] +
                          (double)c->normal[2] * c->normal[2]);
    for (int a = 0; a < 3; a++) nrm[a] = c->normal[a] / l;
    const double phi = d[0] * nrm[0] + d[1] * nrm[1] + d[2] * nrm[2];
    return phi < 0.0;
}

static void ref_grid_op(const bm_mpm_grid_params *p, const double *gin,
                        double *gout, double *vmax_out)
{
    const bm_mpm_grid *g = &p->grid;
    const double damp = exp(-(double)p->damping * p->dt);
    const uint32_t nn[3] = {g->nx, g->ny, g->nz};
    double vmax = 0.0;
    for (uint32_t k = 0u; k < g->nz; k++) {
        for (uint32_t j = 0u; j < g->ny; j++) {
            for (uint32_t i = 0u; i < g->nx; i++) {
                const size_t o = (((size_t)k * g->ny + j) * g->nx + i) * 4u;
                const double m = gin[o + 3];
                if (!(m > 0.0)) {
                    for (int a = 0; a < 4; a++) gout[o + a] = 0.0;
                    continue;
                }
                double v[3];
                for (int a = 0; a < 3; a++) {
                    v[a] = (gin[o + a] / m + (double)p->dt * p->gravity[a]) *
                           damp;
                }
                const uint32_t idx[3] = {i, j, k};
                for (int a = 0; a < 3; a++) {
                    double nrm[3] = {0.0, 0.0, 0.0};
                    if (idx[a] < p->pad) {
                        nrm[a] = 1.0;
                        d_apply_bc(v, nrm, (int)p->wall, p->wall_friction);
                    }
                    if (idx[a] >= nn[a] - p->pad) {
                        nrm[a] = -1.0;
                        d_apply_bc(v, nrm, (int)p->wall, p->wall_friction);
                    }
                }
                const double xg[3] = {(double)i * g->dx, (double)j * g->dx,
                                      (double)k * g->dx};
                for (uint32_t ci = 0u; ci < p->n_colliders; ci++) {
                    const bm_mpm_collider *c = &p->colliders[ci];
                    double nrm[3], rel[3];
                    if (!d_coll_inside(c, xg, nrm)) continue;
                    for (int a = 0; a < 3; a++) rel[a] = v[a] - c->velocity[a];
                    d_apply_bc(rel, nrm, (int)c->boundary, c->friction);
                    for (int a = 0; a < 3; a++) v[a] = rel[a] + c->velocity[a];
                }
                const double sp = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                if (sp > vmax) vmax = sp;
                for (int a = 0; a < 3; a++) gout[o + a] = v[a];
                gout[o + 3] = m;
            }
        }
    }
    if (vmax_out != NULL) *vmax_out = vmax;
}

static void ref_g2p(uint32_t n, const double *grid, const double *x,
                    const double *f, const double *pin, double *xo,
                    double *vo, double *co, double *fo, double *pout,
                    const bm_mpm_grid *g, double dt, uint32_t pad,
                    const dmat *proj)
{
    const double dx = g->dx, inv = 1.0 / g->dx;
    const uint32_t nn[3] = {g->nx, g->ny, g->nz};
    for (uint32_t p = 0u; p < n; p++) {
        uint32_t b[3];
        double w[3][3], d[3][3], v[3] = {0, 0, 0}, B[9] = {0}, C[9], F[9];
        for (int ax = 0; ax < 3; ax++) {
            d_weights(x[p * 3 + ax], inv, dx, &b[ax], w[ax], d[ax]);
        }
        for (int k = 0; k < 3; k++) {
            for (int j = 0; j < 3; j++) {
                for (int i = 0; i < 3; i++) {
                    const double ww = w[0][i] * w[1][j] * w[2][k];
                    const double dp[3] = {d[0][i], d[1][j], d[2][k]};
                    const double *nd = grid + (((size_t)(b[2] + k) * g->ny +
                                                (b[1] + j)) * g->nx +
                                               (b[0] + i)) *
                                                  4u;
                    for (int r = 0; r < 3; r++) {
                        v[r] += ww * nd[r];
                        for (int c = 0; c < 3; c++) {
                            B[r * 3 + c] += ww * nd[r] * dp[c];
                        }
                    }
                }
            }
        }
        for (int k = 0; k < 9; k++) C[k] = 4.0 * inv * inv * B[k];
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                double a = f[p * 9 + r * 3 + c];
                for (int k = 0; k < 3; k++) {
                    a += dt * C[r * 3 + k] * f[p * 9 + k * 3 + c];
                }
                F[r * 3 + c] = a;
            }
        }
        double xn[3];
        for (int a = 0; a < 3; a++) {
            const double lo = (double)pad * dx;
            const double hi = (double)(nn[a] - 1u - pad) * dx;
            xn[a] = x[p * 3 + a] + dt * v[a];
            xn[a] = xn[a] < lo ? lo : (xn[a] > hi ? hi : xn[a]);
        }
        if (proj != NULL) {
            double fpr[9], plo, tau[9];
            ref_model(proj, F, pin != NULL ? pin[p] : 1.0, fpr, &plo, tau);
            memcpy(F, fpr, sizeof F);
            if (pout != NULL) pout[p] = plo;
        }
        memcpy(xo + p * 3, xn, sizeof xn);
        memcpy(vo + p * 3, v, sizeof v);
        memcpy(co + p * 9, C, sizeof C);
        memcpy(fo + p * 9, F, sizeof F);
    }
}

// Every substep: fused return mapping and stress, P2G, grid update, G2P.
static void ref_step(uint32_t n, double *x, double *v, double *c, double *f,
                     double *pl, double *grid, const bm_mpm_step_params *p,
                     double *vmax_out)
{
    dmat m;
    dmat_init(&m, &p->mat);
    double *tau = dnew((size_t)n * 9u);
    const bm_mpm_grid *g = &p->grid_op.grid;
    const int fixed = p->mat.model == BM_MPM_FIXED_COROTATED;
    double vmax = 0.0;
    for (uint32_t s = 0u; s < p->n_substeps; s++) {
        for (uint32_t q = 0u; q < n; q++) {
            double fo[9], plo;
            const double pv = (pl != NULL && !fixed) ? pl[q] : 1.0;
            ref_model(&m, f + q * 9, pv, fo, &plo, tau + q * 9);
            if (!fixed) memcpy(f + q * 9, fo, sizeof fo);
            if (pl != NULL && !fixed) pl[q] = plo;
        }
        ref_p2g(n, x, v, c, tau, g, p->p_mass, p->p_vol, p->grid_op.dt, grid);
        double sm = 0.0;
        ref_grid_op(&p->grid_op, grid, grid, &sm);
        if (sm > vmax) vmax = sm;
        ref_g2p(n, grid, x, f, NULL, x, v, c, f, NULL, g, p->grid_op.dt,
                p->grid_op.pad, NULL);
    }
    free(tau);
    if (vmax_out != NULL) *vmax_out = vmax;
}

// ---------------------------------------------------------------------------
// Scenes
// ---------------------------------------------------------------------------

static bm_mpm_material mat_of(bm_mpm_model model)
{
    bm_mpm_material m;
    memset(&m, 0, sizeof m);
    m.model = model;
    m.mu = 4000.0f;
    m.lambda = 3000.0f;
    if (model == BM_MPM_SNOW) {
        m.theta_c = 0.025f;
        m.theta_s = 0.0075f;
        m.hardening = 10.0f;
    } else if (model == BM_MPM_SAND) {
        m.friction_deg = 30.0f;
    } else if (model == BM_MPM_FLUID) {
        m.mu = 0.0f;
        m.lambda = 0.0f;
        m.bulk = 4000.0f;
        m.gamma = 7.0f;
    }
    return m;
}

static bm_mpm_grid grid_of(uint32_t nx, uint32_t ny, uint32_t nz, float dx)
{
    bm_mpm_grid g = {nx, ny, nz, dx};
    return g;
}

// Collider constants sit off the node lattice: a node exactly on a surface
// could land on either side in float and in double.
static bm_mpm_grid_params gop_of(const bm_mpm_grid *g, float dt, int colliders)
{
    bm_mpm_grid_params p;
    memset(&p, 0, sizeof p);
    p.grid = *g;
    p.dt = dt;
    p.gravity[0] = 0.3f;
    p.gravity[1] = -9.8f;
    p.gravity[2] = 0.1f;
    p.damping = 0.5f;
    p.pad = 2u;
    p.wall = BM_MPM_BC_FRICTION;
    p.wall_friction = 0.3f;
    if (colliders) {
        const float lx = g->dx * (float)g->nx, ly = g->dx * (float)g->ny,
                    lz = g->dx * (float)g->nz;
        p.n_colliders = 3u;
        bm_mpm_collider *c = p.colliders;
        c[0].kind = BM_MPM_COLLIDER_SPHERE;
        c[0].boundary = BM_MPM_BC_FRICTION;
        c[0].center[0] = 0.3137f * lx;
        c[0].center[1] = 0.4719f * ly;
        c[0].center[2] = 0.5281f * lz;
        c[0].radius = 0.1693f * lx;
        c[0].velocity[0] = 0.4f;
        c[0].friction = 0.5f;
        c[1].kind = BM_MPM_COLLIDER_BOX;
        c[1].boundary = BM_MPM_BC_STICKY;
        c[1].center[0] = 0.7071f * lx;
        c[1].center[1] = 0.3319f * ly;
        c[1].center[2] = 0.4127f * lz;
        c[1].half[0] = 0.1103f * lx;
        c[1].half[1] = 0.0717f * ly;
        c[1].half[2] = 0.1291f * lz;
        c[1].velocity[2] = -0.2f;
        c[2].kind = BM_MPM_COLLIDER_PLANE;
        c[2].boundary = BM_MPM_BC_SLIP;
        c[2].center[0] = 0.5113f * lx;
        c[2].center[1] = 0.2317f * ly;
        c[2].center[2] = 0.4889f * lz;
        const float nl = sqrtf(0.2131f * 0.2131f + 1.0f + 0.1173f * 0.1173f);
        c[2].normal[0] = 0.2131f / nl;
        c[2].normal[1] = 1.0f / nl;
        c[2].normal[2] = 0.1173f / nl;
    }
    return p;
}

typedef struct scene {
    uint32_t n;
    bm_mpm_grid g;
    float *x, *v, *c, *f, *pl, *tau;
} scene;

// Particles uniform in [lo, hi] (fractions of the domain) of every axis.
static void scene_make(scene *s, uint32_t n, bm_mpm_grid g, double lo,
                       double hi, double fspread, uint64_t seed)
{
    uint64_t r = seed_of(seed);
    s->n = n;
    s->g = g;
    s->x = fnew((size_t)n * 3u);
    s->v = fnew((size_t)n * 3u);
    s->c = fnew((size_t)n * 9u);
    s->f = fnew((size_t)n * 9u);
    s->pl = fnew(n);
    s->tau = fnew((size_t)n * 9u);
    const uint32_t nn[3] = {g.nx, g.ny, g.nz};
    for (uint32_t p = 0u; p < n; p++) {
        for (int a = 0; a < 3; a++) {
            const double L = (double)g.dx * nn[a];
            double xa = L * (lo + (hi - lo) * rng_u01(&r));
            const double mn = 1.0 * g.dx, mx = (nn[a] - 2.0) * g.dx;
            if (xa < mn) xa = mn;
            if (xa > mx) xa = mx;
            s->x[p * 3 + a] = (float)xa;
            s->v[p * 3 + a] = rng_sym(&r, 1.0);
        }
        for (int k = 0; k < 9; k++) {
            s->c[p * 9 + k] = rng_sym(&r, 2.0);
            s->f[p * 9 + k] = (k % 4 == 0 ? 1.0f : 0.0f) + rng_sym(&r, fspread);
            s->tau[p * 9 + k] = rng_sym(&r, 100.0);
        }
        s->pl[p] = 1.0f + rng_sym(&r, 0.05);
    }
}

static void scene_free(scene *s)
{
    free(s->x);
    free(s->v);
    free(s->c);
    free(s->f);
    free(s->pl);
    free(s->tau);
    memset(s, 0, sizeof *s);
}

// ---------------------------------------------------------------------------
// Non-hw tests
// ---------------------------------------------------------------------------

static int test_validators(void)
{
    for (int mdl = 0; mdl < 4; mdl++) {
        bm_mpm_material m = mat_of((bm_mpm_model)mdl);
        CHECK(bm_mpm_material_check(&m) == BM_OK, "material %d", mdl);
    }
    CHECK(bm_mpm_material_check(NULL) == BM_ERR_ARG, "NULL material");
    bm_mpm_material m = mat_of(BM_MPM_SNOW);
    m.model = (bm_mpm_model)7;
    CHECK(bm_mpm_material_check(&m) == BM_ERR_ARG, "bad model");
    m = mat_of(BM_MPM_FIXED_COROTATED);
    m.mu = NAN;
    CHECK(bm_mpm_material_check(&m) == BM_ERR_NONFINITE, "NaN mu");
    m.mu = -1.0f;
    CHECK(bm_mpm_material_check(&m) == BM_ERR_RANGE, "negative mu");
    m = mat_of(BM_MPM_SNOW);
    m.theta_c = 1.0f;
    CHECK(bm_mpm_material_check(&m) == BM_ERR_RANGE, "theta_c 1");
    m = mat_of(BM_MPM_SNOW);
    m.theta_s = 0.0f;
    CHECK(bm_mpm_material_check(&m) == BM_ERR_RANGE, "theta_s 0");
    m = mat_of(BM_MPM_SAND);
    m.friction_deg = 90.0f;
    CHECK(bm_mpm_material_check(&m) == BM_ERR_RANGE, "phi 90");
    m = mat_of(BM_MPM_SAND);
    m.mu = 0.0f;
    CHECK(bm_mpm_material_check(&m) == BM_ERR_RANGE, "sand mu 0");
    m = mat_of(BM_MPM_FLUID);
    m.gamma = 0.5f;
    CHECK(bm_mpm_material_check(&m) == BM_ERR_RANGE, "gamma");
    m.gamma = INFINITY;
    CHECK(bm_mpm_material_check(&m) == BM_ERR_NONFINITE, "gamma inf");

    bm_mpm_grid g = grid_of(16u, 16u, 16u, 0.0625f);
    CHECK(bm_mpm_grid_check(&g) == BM_OK, "grid");
    g.nx = 3u;
    CHECK(bm_mpm_grid_check(&g) == BM_ERR_RANGE, "nx 3");
    g = grid_of(1024u, 1024u, 1024u, 1.0f);
    CHECK(bm_mpm_grid_check(&g) == BM_ERR_RANGE, "too many nodes");
    g = grid_of(16u, 16u, 16u, 0.0f);
    CHECK(bm_mpm_grid_check(&g) == BM_ERR_RANGE, "dx 0");
    g.dx = NAN;
    CHECK(bm_mpm_grid_check(&g) == BM_ERR_NONFINITE, "dx NaN");
    CHECK(bm_mpm_grid_check(NULL) == BM_ERR_ARG, "NULL grid");

    g = grid_of(16u, 16u, 16u, 0.0625f);
    bm_mpm_constitutive_params cp = {mat_of(BM_MPM_SAND), 0u, 0u};
    CHECK(bm_mpm_constitutive_params_check(&cp) == BM_OK, "cons");
    cp.flags = 1u;
    CHECK(bm_mpm_constitutive_params_check(&cp) == BM_ERR_ARG, "cons flags");
    cp.flags = 0u;
    cp.threads = BM_MPM_MAX_THREADS + 1u;
    CHECK(bm_mpm_constitutive_params_check(&cp) == BM_ERR_ARG, "threads");

    bm_mpm_p2g_params pp = {g, 1.0f, 1.0f, 1e-3f, 0u, 0u};
    CHECK(bm_mpm_p2g_params_check(&pp) == BM_OK, "p2g");
    pp.dt = 0.0f;
    CHECK(bm_mpm_p2g_params_check(&pp) == BM_ERR_RANGE, "dt 0");
    pp.dt = NAN;
    CHECK(bm_mpm_p2g_params_check(&pp) == BM_ERR_NONFINITE, "dt NaN");
    pp.dt = 1e-3f;
    pp.p_mass = -1.0f;
    CHECK(bm_mpm_p2g_params_check(&pp) == BM_ERR_RANGE, "mass");

    bm_mpm_grid_params gp = gop_of(&g, 1e-3f, 1);
    CHECK(bm_mpm_grid_params_check(&gp) == BM_OK, "grid op");
    gp.pad = 8u;
    CHECK(bm_mpm_grid_params_check(&gp) == BM_ERR_RANGE, "pad");
    gp = gop_of(&g, 1e-3f, 1);
    gp.n_colliders = BM_MPM_MAX_COLLIDERS + 1u;
    CHECK(bm_mpm_grid_params_check(&gp) == BM_ERR_ARG, "n_colliders");
    gp = gop_of(&g, 1e-3f, 1);
    gp.colliders[2].normal[0] = 1.0f;
    CHECK(bm_mpm_grid_params_check(&gp) == BM_ERR_RANGE, "plane normal");
    gp = gop_of(&g, 1e-3f, 1);
    gp.colliders[0].kind = (bm_mpm_collider_kind)9;
    CHECK(bm_mpm_grid_params_check(&gp) == BM_ERR_ARG, "collider kind");
    gp = gop_of(&g, 1e-3f, 0);
    gp.wall = (bm_mpm_boundary)5;
    CHECK(bm_mpm_grid_params_check(&gp) == BM_ERR_ARG, "wall");
    gp = gop_of(&g, 1e-3f, 0);
    gp.gravity[1] = INFINITY;
    CHECK(bm_mpm_grid_params_check(&gp) == BM_ERR_NONFINITE, "gravity");

    bm_mpm_g2p_params tp;
    memset(&tp, 0, sizeof tp);
    tp.grid = g;
    tp.dt = 1e-3f;
    tp.pad = 1u;
    CHECK(bm_mpm_g2p_params_check(&tp) == BM_OK, "g2p");
    tp.pad = 0u;
    CHECK(bm_mpm_g2p_params_check(&tp) == BM_ERR_RANGE, "g2p pad 0");
    tp.pad = 1u;
    tp.flags = 4u;
    CHECK(bm_mpm_g2p_params_check(&tp) == BM_ERR_ARG, "g2p flags");
    tp.flags = BM_MPM_G2P_PROJECT;
    tp.mat = mat_of(BM_MPM_SNOW);
    CHECK(bm_mpm_g2p_params_check(&tp) == BM_OK, "g2p project");

    bm_mpm_step_params sp;
    memset(&sp, 0, sizeof sp);
    sp.mat = mat_of(BM_MPM_FIXED_COROTATED);
    sp.grid_op = gop_of(&g, 1e-3f, 0);
    sp.p_mass = 1.0f;
    sp.p_vol = 1.0f;
    sp.n_substeps = 4u;
    CHECK(bm_mpm_step_params_check(&sp) == BM_OK, "step");
    sp.n_substeps = 0u;
    CHECK(bm_mpm_step_params_check(&sp) == BM_ERR_RANGE, "substeps 0");
    sp.n_substeps = BM_MPM_MAX_SUBSTEPS + 1u;
    CHECK(bm_mpm_step_params_check(&sp) == BM_ERR_RANGE, "substeps max");
    sp.n_substeps = 1u;
    sp.grid_op.pad = 0u;
    CHECK(bm_mpm_step_params_check(&sp) == BM_ERR_RANGE, "step pad 0");
    return 0;
}

static int test_svd(void)
{
    uint64_t s = seed_of(11u);
    for (int it = 0; it < 4000; it++) {
        float f[9];
        const int kind = it % 6;
        if (kind == 0) {
            rand_f_svd(&s, 0.5, 1.5, 0, f);
        } else if (kind == 1) {
            rand_f_svd(&s, 0.2, 2.0, 1, f);
        } else if (kind == 2) {
            rand_f_svd(&s, 0.999, 1.001, 0, f);
        } else if (kind == 3) {
            for (int k = 0; k < 9; k++) f[k] = rng_sym(&s, 3.0);
        } else if (kind == 4) {
            double r[9];
            d_rot(&s, r);
            for (int k = 0; k < 9; k++) f[k] = (float)r[k];
        } else {
            for (int k = 0; k < 9; k++) f[k] = (k % 4 == 0) ? 1.0f : 0.0f;
            f[it % 9] += rng_sym(&s, 1e-3);
        }
        float u[9], sg[3], v[9];
        CHECK(bm_mpm_svd3_f32(f, u, sg, v) == BM_OK, "svd");
        double du[9], dv[9], fd[9], us[9], uut[9], vvt[9], rec[9];
        for (int k = 0; k < 9; k++) {
            du[k] = u[k];
            dv[k] = v[k];
            fd[k] = f[k];
        }
        d_mul_bt(du, du, uut);
        d_mul_bt(dv, dv, vvt);
        double orth = 0.0, fn = 0.0, err = 0.0;
        for (int k = 0; k < 9; k++) {
            const double e = (k % 4 == 0) ? 1.0 : 0.0;
            orth = fmax(orth, fmax(fabs(uut[k] - e), fabs(vvt[k] - e)));
        }
        CHECK(orth < 2e-5, "orthonormality %g at %d", orth, it);
        CHECK(fabs(d_det(du) - 1.0) < 2e-5 && fabs(d_det(dv) - 1.0) < 2e-5,
              "det(U), det(V) = %g, %g at %d", d_det(du), d_det(dv), it);
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) us[r * 3 + c] = du[r * 3 + c] * sg[c];
        }
        d_mul_bt(us, dv, rec);
        for (int k = 0; k < 9; k++) {
            err += (rec[k] - fd[k]) * (rec[k] - fd[k]);
            fn += fd[k] * fd[k];
        }
        CHECK(sqrt(err / fn) < 1e-5, "reconstruction %g at %d", sqrt(err / fn),
              it);
        CHECK(sg[0] >= sg[1] * (1.0f - 1e-5f) &&
                  sg[1] >= fabsf(sg[2]) * (1.0f - 1e-5f),
              "ordering %g %g %g at %d", sg[0], sg[1], sg[2], it);
        const double det = d_det(fd);
        if (fabs(det) > 1e-3) {
            CHECK((det < 0.0) == (sg[2] < 0.0f), "sign of sigma2 at %d", it);
        }
    }
    float u[9], sg[3], v[9];
    const float bad[9] = {1, 0, 0, 0, NAN, 0, 0, 0, 1};
    CHECK(bm_mpm_svd3_f32(bad, u, sg, v) == BM_ERR_NONFINITE, "svd NaN");
    CHECK(bm_mpm_svd3_f32(NULL, u, sg, v) == BM_ERR_ARG, "svd NULL");
    return 0;
}

// Random F per model: snow and sand straddle their yield surfaces.
static void cons_inputs(bm_mpm_model model, uint32_t n, uint64_t seed,
                        float *f, float *pl)
{
    uint64_t s = seed_of(seed);
    for (uint32_t p = 0u; p < n; p++) {
        double lo = 0.8, hi = 1.2;
        if (model == BM_MPM_SNOW) {
            lo = 0.96;
            hi = 1.02;
        } else if (model == BM_MPM_SAND) {
            lo = 0.85;
            hi = 1.1;
        }
        rand_f_svd(&s, lo, hi, 0, f + (size_t)p * 9u);
        pl[p] = model == BM_MPM_SNOW ? 1.0f + rng_sym(&s, 0.05)
                                     : (float)(0.1 * rng_u01(&s));
    }
}

static int test_constitutive_parity(void)
{
    const uint32_t n = 6007u;
    float *f = fnew((size_t)n * 9u), *pl = fnew(n);
    float *fo = fnew((size_t)n * 9u), *po = fnew(n), *tau = fnew((size_t)n * 9u);
    double *rfo = dnew((size_t)n * 9u), *rpo = dnew(n),
           *rtau = dnew((size_t)n * 9u);
    for (int mdl = 0; mdl < 4; mdl++) {
        const bm_mpm_model model = (bm_mpm_model)mdl;
        cons_inputs(model, n, 100u + (uint64_t)mdl, f, pl);
        const bm_mpm_constitutive_params p = {mat_of(model), 0u, 0u};
        CHECK(bm_cpu_mpm_constitutive_f32(n, f, pl, fo, po, tau, &p) == BM_OK,
              "cpu constitutive %d", mdl);
        dmat dm;
        dmat_init(&dm, &p.mat);
        for (uint32_t q = 0u; q < n; q++) {
            double fd[9];
            for (int k = 0; k < 9; k++) fd[k] = f[q * 9 + k];
            ref_model(&dm, fd, pl[q], rfo + q * 9, rpo + q, rtau + q * 9);
        }
        const double ef = rel_l2(fo, rfo, (size_t)n * 9u);
        const double et = rel_l2(tau, rtau, (size_t)n * 9u);
        const double ep = rel_l2(po, rpo, n);
        CHECK(ef < 1e-4 && et < 1e-4 && ep < 1e-4,
              "model %d parity F %.3g tau %.3g plastic %.3g", mdl, ef, et, ep);
        // In place and thread-count independence.
        float *fi = fdup(f, (size_t)n * 9u), *pi = fdup(pl, n);
        const bm_mpm_constitutive_params p1 = {mat_of(model), 1u, 0u};
        CHECK(bm_cpu_mpm_constitutive_f32(n, fi, pi, fi, pi, tau, &p1) ==
                  BM_OK,
              "in place");
        CHECK(memcmp(fi, fo, (size_t)n * 36u) == 0 &&
                  memcmp(pi, po, (size_t)n * 4u) == 0,
              "in place / 1 thread differs for model %d", mdl);
        free(fi);
        free(pi);
    }
    free(f);
    free(pl);
    free(fo);
    free(po);
    free(tau);
    free(rfo);
    free(rpo);
    free(rtau);
    return 0;
}

static void d_svals(const float *f, double *s)
{
    double fd[9], u[9], v[9];
    for (int k = 0; k < 9; k++) fd[k] = f[k];
    ref_svd3(fd, u, s, v);
}

static int test_constitutive_invariants(void)
{
    const float eye[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int mdl = 0; mdl < 4; mdl++) {
        const bm_mpm_constitutive_params p = {mat_of((bm_mpm_model)mdl), 0u,
                                              0u};
        float fo[9], tau[9], pin = 1.0f, pout = 0.0f;
        CHECK(bm_cpu_mpm_constitutive_f32(1u, eye, &pin, fo, &pout, tau, &p) ==
                  BM_OK,
              "identity %d", mdl);
        for (int k = 0; k < 9; k++) {
            CHECK(fabsf(tau[k]) <= 1e-3f, "stress at F = I model %d: %g", mdl,
                  tau[k]);
            CHECK(fabsf(fo[k] - eye[k]) <= 1e-6f, "F at I model %d", mdl);
        }
    }
    // Rotation invariance tau(Q F) = Q tau(F) Q^T, and the snow and
    // Drucker-Prager feasibility of the returned F.
    uint64_t s = seed_of(21u);
    const uint32_t n = 512u;
    float *f = fnew((size_t)n * 9u), *qf = fnew((size_t)n * 9u),
          *pl = fnew(n), *fo = fnew((size_t)n * 9u), *qfo = fnew((size_t)n * 9u),
          *po = fnew(n), *qpo = fnew(n), *t = fnew((size_t)n * 9u),
          *qt = fnew((size_t)n * 9u);
    double *qs = dnew((size_t)n * 9u);
    for (int mdl = 0; mdl < 3; mdl++) {
        const bm_mpm_model model = (bm_mpm_model)mdl;
        cons_inputs(model, n, 300u + (uint64_t)mdl, f, pl);
        for (uint32_t q = 0u; q < n; q++) {
            double fd[9], r[9];
            d_rot(&s, r);
            for (int k = 0; k < 9; k++) fd[k] = f[q * 9 + k];
            d_mul(r, fd, fd);
            for (int k = 0; k < 9; k++) {
                qf[q * 9 + k] = (float)fd[k];
                qs[q * 9 + k] = r[k];
            }
        }
        const bm_mpm_constitutive_params p = {mat_of(model), 0u, 0u};
        CHECK(bm_cpu_mpm_constitutive_f32(n, f, pl, fo, po, t, &p) == BM_OK &&
                  bm_cpu_mpm_constitutive_f32(n, qf, pl, qfo, qpo, qt, &p) ==
                      BM_OK,
              "rotation runs");
        double num = 0.0, den = 0.0;
        for (uint32_t q = 0u; q < n; q++) {
            double td[9], rt[9];
            for (int k = 0; k < 9; k++) td[k] = t[q * 9 + k];
            d_mul(qs + q * 9, td, rt);
            d_mul_bt(rt, qs + q * 9, rt);
            for (int k = 0; k < 9; k++) {
                num += (qt[q * 9 + k] - rt[k]) * (qt[q * 9 + k] - rt[k]);
                den += rt[k] * rt[k];
            }
            CHECK(fabsf(qpo[q] - po[q]) <= 1e-5f * (1.0f + fabsf(po[q])),
                  "plastic state not rotation invariant");
        }
        CHECK(sqrt(num / den) < 1e-4, "tau(QF) != Q tau Q^T for model %d: %g",
              mdl, sqrt(num / den));
        const bm_mpm_material *m = &p.mat;
        dmat dm;
        dmat_init(&dm, m);
        for (uint32_t q = 0u; q < n; q++) {
            double sv[3];
            d_svals(fo + q * 9, sv);
            if (model == BM_MPM_SNOW) {
                for (int k = 0; k < 3; k++) {
                    CHECK(sv[k] >= 1.0 - m->theta_c - 2e-6 &&
                              sv[k] <= 1.0 + m->theta_s + 2e-6,
                          "snow clamp violated: %g", sv[k]);
                }
            } else if (model == BM_MPM_SAND) {
                double e[3], tr = 0.0, hn = 0.0;
                for (int k = 0; k < 3; k++) {
                    e[k] = log(sv[k]);
                    tr += e[k];
                }
                for (int k = 0; k < 3; k++) {
                    hn += (e[k] - tr / 3.0) * (e[k] - tr / 3.0);
                }
                CHECK(tr <= 2e-6, "sand trace %g > 0", tr);
                CHECK(sqrt(hn) + dm.cdp * tr <= 2e-5,
                      "outside the Drucker-Prager cone: %g",
                      sqrt(hn) + dm.cdp * tr);
            }
        }
    }
    free(f);
    free(qf);
    free(pl);
    free(fo);
    free(qfo);
    free(po);
    free(qpo);
    free(t);
    free(qt);
    free(qs);
    return 0;
}

static void axial(const double *m, double *a)
{
    a[0] = m[7] - m[5];
    a[1] = m[2] - m[6];
    a[2] = m[3] - m[1];
}

static int test_p2g_parity(void)
{
    const bm_mpm_grid g = grid_of(20u, 17u, 23u, 0.05f);
    const uint32_t n = 20011u;
    scene s;
    scene_make(&s, n, g, 0.0, 1.0, 0.1, 41u);
    const size_t nodes = nodes_of(&g);
    float *grid = fnew(nodes * 4u);
    double *ref = dnew(nodes * 4u);
    double *xd = dfrom(s.x, (size_t)n * 3u), *vd = dfrom(s.v, (size_t)n * 3u),
           *cd = dfrom(s.c, (size_t)n * 9u), *td = dfrom(s.tau, (size_t)n * 9u);
    const bm_mpm_p2g_params p = {g, 0.25f, 1.3e-4f, 2e-3f, 0u, 0u};
    for (int with_tau = 0; with_tau < 2; with_tau++) {
        memset(grid, 0x7f, nodes * 16u);
        CHECK(bm_cpu_mpm_p2g_f32(n, s.x, s.v, s.c, with_tau ? s.tau : NULL,
                                 grid, &p) == BM_OK,
              "cpu p2g");
        ref_p2g(n, xd, vd, cd, with_tau ? td : NULL, &g, p.p_mass, p.p_vol,
                p.dt, ref);
        const double e = rel_l2(grid, ref, nodes * 4u);
        CHECK(e < 1e-4, "p2g parity %.3g (tau %d)", e, with_tau);
        double mass = 0.0, mom[3] = {0, 0, 0}, pm[3] = {0, 0, 0};
        double L[3] = {0, 0, 0}, Lp[3] = {0, 0, 0};
        const double coef = -(double)p.dt * p.p_vol * 4.0 / (0.05 * 0.05);
        const double D = 0.05 * 0.05 / 4.0;
        for (size_t i = 0u; i < nodes; i++) {
            const size_t k = i / ((size_t)g.nx * g.ny);
            const size_t j = (i / g.nx) % g.ny, ii = i % g.nx;
            const double xg[3] = {ii * 0.05, j * 0.05, k * 0.05};
            const float *nd = grid + i * 4u;
            mass += nd[3];
            for (int a = 0; a < 3; a++) mom[a] += nd[a];
            L[0] += xg[1] * nd[2] - xg[2] * nd[1];
            L[1] += xg[2] * nd[0] - xg[0] * nd[2];
            L[2] += xg[0] * nd[1] - xg[1] * nd[0];
        }
        for (uint32_t q = 0u; q < n; q++) {
            double am[9], ax[3];
            for (int k = 0; k < 9; k++) {
                am[k] = p.p_mass * cd[q * 9 + k] +
                        (with_tau ? coef * td[q * 9 + k] : 0.0);
            }
            axial(am, ax);
            const double *xp = xd + q * 3, *vp = vd + q * 3;
            for (int a = 0; a < 3; a++) pm[a] += p.p_mass * vp[a];
            Lp[0] += p.p_mass * (xp[1] * vp[2] - xp[2] * vp[1]) + D * ax[0];
            Lp[1] += p.p_mass * (xp[2] * vp[0] - xp[0] * vp[2]) + D * ax[1];
            Lp[2] += p.p_mass * (xp[0] * vp[1] - xp[1] * vp[0]) + D * ax[2];
        }
        CHECK(fabs(mass - (double)n * p.p_mass) <= 1e-5 * n * p.p_mass,
              "mass %.9g vs %.9g", mass, (double)n * p.p_mass);
        const double pmn = sqrt(pm[0] * pm[0] + pm[1] * pm[1] + pm[2] * pm[2]);
        for (int a = 0; a < 3; a++) {
            CHECK(fabs(mom[a] - pm[a]) <= 1e-4 * (pmn + p.p_mass * n),
                  "momentum %d: %.9g vs %.9g", a, mom[a], pm[a]);
            const double ln = fabs(Lp[0]) + fabs(Lp[1]) + fabs(Lp[2]);
            CHECK(fabs(L[a] - Lp[a]) <= 1e-4 * ln,
                  "angular momentum %d: %.9g vs %.9g", a, L[a], Lp[a]);
        }
        // Thread count and repeat determinism.
        float *g1 = fnew(nodes * 4u);
        const bm_mpm_p2g_params p1 = {g, 0.25f, 1.3e-4f, 2e-3f, 3u, 0u};
        CHECK(bm_cpu_mpm_p2g_f32(n, s.x, s.v, s.c, with_tau ? s.tau : NULL, g1,
                                 &p1) == BM_OK,
              "3-thread p2g");
        CHECK(rel_l2_ff(g1, grid, nodes * 4u) < 1e-6, "thread counts differ");
        free(g1);
    }
    free(grid);
    free(ref);
    free(xd);
    free(vd);
    free(cd);
    free(td);
    scene_free(&s);
    return 0;
}

static float *rand_grid(const bm_mpm_grid *g, uint64_t seed, double zero_frac)
{
    uint64_t s = seed_of(seed);
    const size_t nodes = nodes_of(g);
    float *grid = fnew(nodes * 4u);
    for (size_t i = 0u; i < nodes; i++) {
        if (rng_u01(&s) < zero_frac) continue;
        const float m = (float)(0.05 + rng_u01(&s));
        for (int a = 0; a < 3; a++) grid[i * 4u + a] = m * rng_sym(&s, 2.0);
        grid[i * 4u + 3] = m;
    }
    return grid;
}

static int test_grid_op_parity(void)
{
    const bm_mpm_grid g = grid_of(24u, 19u, 21u, 0.05f);
    const size_t nodes = nodes_of(&g);
    float *gin = rand_grid(&g, 51u, 0.3);
    float *gout = fnew(nodes * 4u);
    double *din = dfrom(gin, nodes * 4u), *ref = dnew(nodes * 4u);
    for (int wall = 0; wall < 3; wall++) {
        for (int coll = 0; coll < 2; coll++) {
            bm_mpm_grid_params p = gop_of(&g, 1e-2f, coll);
            p.wall = (bm_mpm_boundary)wall;
            bm_mpm_info info;
            CHECK(bm_cpu_mpm_grid_op_f32(gin, gout, &p, &info) == BM_OK,
                  "grid op");
            double vmax = 0.0;
            ref_grid_op(&p, din, ref, &vmax);
            const double e = rel_l2(gout, ref, nodes * 4u);
            CHECK(e < 1e-5, "grid op parity %.3g (wall %d coll %d)", e, wall,
                  coll);
            CHECK(fabs(info.max_speed - vmax) <= 1e-5 * vmax,
                  "max speed %g vs %g", info.max_speed, vmax);
            CHECK(info.cpu_items == nodes, "items");
            CHECK(fabsf(info.cfl - info.max_speed * p.dt / g.dx) <=
                      1e-6f * info.cfl,
                  "cfl");
            const uint32_t nn[3] = {g.nx, g.ny, g.nz};
            for (size_t i = 0u; i < nodes; i++) {
                const float *o = gout + i * 4u;
                if (!(gin[i * 4u + 3] > 0.0f)) {
                    CHECK(o[0] == 0.0f && o[1] == 0.0f && o[2] == 0.0f &&
                              o[3] == 0.0f,
                          "zero-mass node not zeroed");
                    continue;
                }
                if (coll) continue;
                const size_t idx[3] = {i % g.nx, (i / g.nx) % g.ny,
                                       i / ((size_t)g.nx * g.ny)};
                for (int a = 0; a < 3; a++) {
                    if (idx[a] < p.pad) {
                        CHECK(o[a] >= 0.0f, "low wall v.n = %g < 0", o[a]);
                    }
                    if (idx[a] >= nn[a] - p.pad) {
                        CHECK(o[a] <= 0.0f, "high wall v.n = %g < 0", -o[a]);
                    }
                }
            }
            float *ip = fdup(gin, nodes * 4u);
            CHECK(bm_cpu_mpm_grid_op_f32(ip, ip, &p, NULL) == BM_OK &&
                      memcmp(ip, gout, nodes * 16u) == 0,
                  "in-place grid op differs");
            free(ip);
        }
    }
    free(gin);
    free(gout);
    free(din);
    free(ref);
    return 0;
}

static int test_g2p_parity(void)
{
    const bm_mpm_grid g = grid_of(18u, 22u, 20u, 0.05f);
    const size_t nodes = nodes_of(&g);
    const uint32_t n = 15013u;
    scene s;
    scene_make(&s, n, g, 0.0, 1.0, 0.03, 61u);
    float *grid = rand_grid(&g, 62u, 0.0);
    for (size_t i = 0u; i < nodes; i++) {
        for (int a = 0; a < 3; a++) grid[i * 4u + a] /= grid[i * 4u + 3];
    }
    float *xo = fnew((size_t)n * 3u), *vo = fnew((size_t)n * 3u),
          *co = fnew((size_t)n * 9u), *fo = fnew((size_t)n * 9u),
          *po = fnew(n);
    double *dg = dfrom(grid, nodes * 4u), *xd = dfrom(s.x, (size_t)n * 3u),
           *fd = dfrom(s.f, (size_t)n * 9u), *pd = dfrom(s.pl, n);
    double *rx = dnew((size_t)n * 3u), *rv = dnew((size_t)n * 3u),
           *rc = dnew((size_t)n * 9u), *rf = dnew((size_t)n * 9u),
           *rp = dnew(n);
    for (int proj = 0; proj < 3; proj++) {
        bm_mpm_g2p_params p;
        memset(&p, 0, sizeof p);
        p.grid = g;
        p.dt = 1e-3f;
        p.pad = 2u;
        const bm_mpm_model model = proj == 1 ? BM_MPM_SNOW : BM_MPM_SAND;
        if (proj > 0) {
            p.flags = BM_MPM_G2P_PROJECT;
            p.mat = mat_of(model);
            for (uint32_t q = 0u; q < n; q++) {
                s.pl[q] = model == BM_MPM_SNOW ? 1.0f : 0.01f;
                pd[q] = s.pl[q];
            }
        }
        CHECK(bm_cpu_mpm_g2p_f32(n, grid, s.x, s.f, proj ? s.pl : NULL, xo, vo,
                                 co, fo, proj ? po : NULL, &p) == BM_OK,
              "cpu g2p");
        dmat dm;
        dmat_init(&dm, &p.mat);
        ref_g2p(n, dg, xd, fd, proj ? pd : NULL, rx, rv, rc, rf, rp, &g, p.dt,
                p.pad, proj ? &dm : NULL);
        const double ex = rel_l2(xo, rx, (size_t)n * 3u);
        const double ev = rel_l2(vo, rv, (size_t)n * 3u);
        const double ec = rel_l2(co, rc, (size_t)n * 9u);
        const double ef = rel_l2(fo, rf, (size_t)n * 9u);
        CHECK(ex < 1e-5 && ev < 1e-4 && ec < 1e-4 && ef < 1e-4,
              "g2p parity x %.3g v %.3g C %.3g F %.3g (proj %d)", ex, ev, ec,
              ef, proj);
        if (proj) {
            const double ep = rel_l2(po, rp, n);
            CHECK(ep < 1e-4, "g2p plastic parity %.3g", ep);
        }
    }
    // Linear field v(x) = v0 + A x: v_p = v(x_p) and C_p = A.
    const double v0[3] = {0.3, -0.2, 0.5};
    const double A[9] = {0.4, -1.1, 0.25, 0.7, -0.3, 0.9, -0.6, 0.2, 0.15};
    for (size_t i = 0u; i < nodes; i++) {
        const double xg[3] = {(double)(i % g.nx) * g.dx,
                              (double)((i / g.nx) % g.ny) * g.dx,
                              (double)(i / ((size_t)g.nx * g.ny)) * g.dx};
        for (int r = 0; r < 3; r++) {
            grid[i * 4u + r] = (float)(v0[r] + A[r * 3] * xg[0] +
                                       A[r * 3 + 1] * xg[1] +
                                       A[r * 3 + 2] * xg[2]);
        }
    }
    bm_mpm_g2p_params p;
    memset(&p, 0, sizeof p);
    p.grid = g;
    p.dt = 1e-3f;
    p.pad = 1u;
    CHECK(bm_cpu_mpm_g2p_f32(n, grid, s.x, s.f, NULL, xo, vo, co, fo, NULL,
                             &p) == BM_OK,
          "linear g2p");
    double ev = 0.0, ec = 0.0;
    for (uint32_t q = 0u; q < n; q++) {
        for (int r = 0; r < 3; r++) {
            const double want = v0[r] + A[r * 3] * s.x[q * 3] +
                                A[r * 3 + 1] * s.x[q * 3 + 1] +
                                A[r * 3 + 2] * s.x[q * 3 + 2];
            ev = fmax(ev, fabs(vo[q * 3 + r] - want));
            for (int c = 0; c < 3; c++) {
                ec = fmax(ec, fabs(co[q * 9 + r * 3 + c] - A[r * 3 + c]));
            }
        }
    }
    CHECK(ev < 2e-6 && ec < 2e-4, "linear field: |dv| %.3g |dC| %.3g", ev, ec);
    free(grid);
    free(xo);
    free(vo);
    free(co);
    free(fo);
    free(po);
    free(dg);
    free(xd);
    free(fd);
    free(pd);
    free(rx);
    free(rv);
    free(rc);
    free(rf);
    free(rp);
    scene_free(&s);
    return 0;
}

// A rigidly rotating body: P2G, the grid update (no forces), and G2P keep
// sum m x x v + m D axial(C) to float precision.
static int test_angular_momentum_p2g_g2p(void)
{
    const bm_mpm_grid g = grid_of(24u, 24u, 24u, 1.0f / 24.0f);
    const uint32_t n = 8192u;
    scene s;
    scene_make(&s, n, g, 0.3, 0.7, 0.0, 71u);
    const double w[3] = {0.7, -1.3, 2.1}, cen[3] = {0.5, 0.5, 0.5};
    const double S[9] = {0, -w[2], w[1], w[2], 0, -w[0], -w[1], w[0], 0};
    for (uint32_t q = 0u; q < n; q++) {
        const double d[3] = {s.x[q * 3] - cen[0], s.x[q * 3 + 1] - cen[1],
                             s.x[q * 3 + 2] - cen[2]};
        s.v[q * 3 + 0] = (float)(w[1] * d[2] - w[2] * d[1]);
        s.v[q * 3 + 1] = (float)(w[2] * d[0] - w[0] * d[2]);
        s.v[q * 3 + 2] = (float)(w[0] * d[1] - w[1] * d[0]);
        for (int k = 0; k < 9; k++) s.c[q * 9 + k] = (float)S[k];
    }
    const double D = (double)g.dx * g.dx / 4.0, m = 1e-3;
    double L0[3] = {0, 0, 0}, L1[3] = {0, 0, 0};
    const size_t nodes = nodes_of(&g);
    float *grid = fnew(nodes * 4u);
    const bm_mpm_p2g_params pp = {g, (float)m, 1e-6f, 1e-3f, 0u, 0u};
    CHECK(bm_cpu_mpm_p2g_f32(n, s.x, s.v, s.c, NULL, grid, &pp) == BM_OK, "p2g");
    bm_mpm_grid_params gp;
    memset(&gp, 0, sizeof gp);
    gp.grid = g;
    gp.dt = 1e-3f;
    CHECK(bm_cpu_mpm_grid_op_f32(grid, grid, &gp, NULL) == BM_OK, "grid op");
    float *xo = fnew((size_t)n * 3u), *vo = fnew((size_t)n * 3u),
          *co = fnew((size_t)n * 9u), *fo = fnew((size_t)n * 9u);
    bm_mpm_g2p_params tp;
    memset(&tp, 0, sizeof tp);
    tp.grid = g;
    tp.dt = 1e-3f;
    tp.pad = 1u;
    CHECK(bm_cpu_mpm_g2p_f32(n, grid, s.x, s.f, NULL, xo, vo, co, fo, NULL,
                             &tp) == BM_OK,
          "g2p");
    for (uint32_t q = 0u; q < n; q++) {
        double c0[9], c1[9], a0[3], a1[3];
        for (int k = 0; k < 9; k++) {
            c0[k] = s.c[q * 9 + k];
            c1[k] = co[q * 9 + k];
        }
        axial(c0, a0);
        axial(c1, a1);
        const float *x = s.x + q * 3, *v = s.v + q * 3, *v1 = vo + q * 3;
        L0[0] += m * ((double)x[1] * v[2] - (double)x[2] * v[1] + D * a0[0]);
        L0[1] += m * ((double)x[2] * v[0] - (double)x[0] * v[2] + D * a0[1]);
        L0[2] += m * ((double)x[0] * v[1] - (double)x[1] * v[0] + D * a0[2]);
        L1[0] += m * ((double)x[1] * v1[2] - (double)x[2] * v1[1] + D * a1[0]);
        L1[1] += m * ((double)x[2] * v1[0] - (double)x[0] * v1[2] + D * a1[1]);
        L1[2] += m * ((double)x[0] * v1[1] - (double)x[1] * v1[0] + D * a1[2]);
    }
    const double ln = fabs(L0[0]) + fabs(L0[1]) + fabs(L0[2]);
    for (int a = 0; a < 3; a++) {
        CHECK(fabs(L1[a] - L0[a]) <= 1e-4 * ln, "L%d %.9g -> %.9g", a, L0[a],
              L1[a]);
    }
    free(grid);
    free(xo);
    free(vo);
    free(co);
    free(fo);
    scene_free(&s);
    return 0;
}

static bm_mpm_step_params step_of(bm_mpm_model model, const bm_mpm_grid *g,
                                  uint32_t substeps, float dt)
{
    bm_mpm_step_params p;
    memset(&p, 0, sizeof p);
    p.mat = mat_of(model);
    p.grid_op = gop_of(g, dt, 0);
    p.grid_op.damping = 0.0f;
    p.grid_op.gravity[0] = 0.0f;
    p.grid_op.gravity[2] = 0.0f;
    p.grid_op.wall = BM_MPM_BC_SLIP;
    const double vol = pow(0.5 * g->dx, 3.0);
    p.p_vol = (float)vol;
    p.p_mass = (float)(vol * 1000.0);
    p.n_substeps = substeps;
    return p;
}

// Block of particles at 8 per cell with small random velocities.
static void block_scene(scene *s, const bm_mpm_grid *g, uint32_t n,
                        uint64_t seed, double fspread)
{
    scene_make(s, n, *g, 0.3, 0.7, fspread, seed);
    for (size_t i = 0u; i < (size_t)n * 3u; i++) s->v[i] *= 0.2f;
    memset(s->c, 0, (size_t)n * 36u);
}

static int test_step_parity(void)
{
    const bm_mpm_grid g = grid_of(24u, 24u, 24u, 1.0f / 24.0f);
    const uint32_t n = 4096u;
    const size_t nodes = nodes_of(&g);
    for (int mdl = 0; mdl < 4; mdl++) {
        const bm_mpm_model model = (bm_mpm_model)mdl;
        scene s;
        block_scene(&s, &g, n, 80u + (uint64_t)mdl, 0.02);
        for (uint32_t q = 0u; q < n; q++) {
            s.pl[q] = model == BM_MPM_SNOW ? 1.0f : 0.0f;
        }
        const bm_mpm_step_params p = step_of(model, &g, 8u, 2e-4f);
        double *x = dfrom(s.x, (size_t)n * 3u), *v = dfrom(s.v, (size_t)n * 3u),
               *c = dfrom(s.c, (size_t)n * 9u), *f = dfrom(s.f, (size_t)n * 9u),
               *pl = dfrom(s.pl, n), *rg = dnew(nodes * 4u);
        float *grid = fnew(nodes * 4u);
        bm_mpm_info info;
        CHECK(bm_cpu_mpm_step_f32(n, s.x, s.v, s.c, s.f, s.pl, grid, &p,
                                  &info) == BM_OK,
              "cpu step model %d", mdl);
        double vmax = 0.0;
        ref_step(n, x, v, c, f, pl, rg, &p, &vmax);
        const double ex = rel_l2(s.x, x, (size_t)n * 3u);
        const double ev = rel_l2(s.v, v, (size_t)n * 3u);
        const double ec = rel_l2(s.c, c, (size_t)n * 9u);
        const double ef = rel_l2(s.f, f, (size_t)n * 9u);
        const double ep = model == BM_MPM_FIXED_COROTATED
                              ? 0.0
                              : rel_l2(s.pl, pl, n);
        CHECK(ex < 1e-3 && ev < 1e-3 && ec < 1e-3 && ef < 1e-3 && ep < 1e-3,
              "step parity model %d: x %.3g v %.3g C %.3g F %.3g pl %.3g", mdl,
              ex, ev, ec, ef, ep);
        CHECK(fabs(info.max_speed - vmax) <= 1e-3 * vmax + 1e-6,
              "step max speed %g vs %g", info.max_speed, vmax);
        double mass = 0.0;
        for (size_t i = 0u; i < nodes; i++) mass += grid[i * 4u + 3];
        CHECK(fabs(mass - (double)n * p.p_mass) <= 1e-5 * n * p.p_mass,
              "mass after the step %.9g vs %.9g", mass, (double)n * p.p_mass);
        free(x);
        free(v);
        free(c);
        free(f);
        free(pl);
        free(rg);
        free(grid);
        scene_free(&s);
    }
    return 0;
}

static int test_free_fall(void)
{
    const bm_mpm_grid g = grid_of(32u, 32u, 32u, 1.0f / 32.0f);
    const uint32_t n = 3000u, steps = 25u;
    scene s;
    scene_make(&s, n, g, 0.35, 0.65, 0.0, 91u);
    const float v0[3] = {0.25f, 0.5f, -0.125f};
    for (uint32_t q = 0u; q < n; q++) {
        for (int a = 0; a < 3; a++) s.v[q * 3 + a] = v0[a];
    }
    memset(s.c, 0, (size_t)n * 36u);
    float *x0 = fdup(s.x, (size_t)n * 3u);
    bm_mpm_step_params p = step_of(BM_MPM_FIXED_COROTATED, &g, steps, 1e-3f);
    p.grid_op.gravity[0] = 0.0f;
    p.grid_op.gravity[1] = 0.0f;
    p.grid_op.gravity[2] = -9.8f;
    float *grid = fnew(nodes_of(&g) * 4u);
    CHECK(bm_cpu_mpm_step_f32(n, s.x, s.v, s.c, s.f, NULL, grid, &p, NULL) ==
              BM_OK,
          "free fall");
    const double dt = p.grid_op.dt, k = steps;
    double ex = 0.0, ev = 0.0;
    for (uint32_t q = 0u; q < n; q++) {
        for (int a = 0; a < 3; a++) {
            const double ga = p.grid_op.gravity[a];
            const double want =
                x0[q * 3 + a] + v0[a] * k * dt + ga * dt * dt * k * (k + 1) / 2;
            ex = fmax(ex, fabs(s.x[q * 3 + a] - want));
            ev = fmax(ev, fabs(s.v[q * 3 + a] - (v0[a] + ga * dt * k)));
        }
    }
    CHECK(ex < 2e-5 && ev < 2e-4, "ballistic trajectory: |dx| %.3g |dv| %.3g",
          ex, ev);
    free(x0);
    free(grid);
    scene_free(&s);
    return 0;
}

static double elastic_energy(const scene *s, const bm_mpm_step_params *p)
{
    double e = 0.0;
    for (uint32_t q = 0u; q < s->n; q++) {
        float u[9], sg[3], v[9];
        bm_mpm_svd3_f32(s->f + q * 9, u, sg, v);
        const double j = (double)sg[0] * sg[1] * sg[2];
        double psi = 0.0;
        for (int k = 0; k < 3; k++) psi += (sg[k] - 1.0) * (sg[k] - 1.0);
        psi = p->mat.mu * psi + 0.5 * p->mat.lambda * (j - 1.0) * (j - 1.0);
        const float *v3 = s->v + q * 3;
        e += psi * p->p_vol +
             0.5 * p->p_mass *
                 ((double)v3[0] * v3[0] + (double)v3[1] * v3[1] +
                  (double)v3[2] * v3[2]);
    }
    return e;
}

// A stretched block springs back and oscillates: every state stays finite,
// det F stays bounded, and the total energy never grows.
static int test_elastic_oscillation(void)
{
    const bm_mpm_grid g = grid_of(24u, 24u, 24u, 1.0f / 24.0f);
    const uint32_t n = 4096u;
    scene s;
    block_scene(&s, &g, n, 95u, 0.0);
    memset(s.v, 0, (size_t)n * 12u);
    for (uint32_t q = 0u; q < n; q++) {
        for (int k = 0; k < 9; k++) s.f[q * 9 + k] = (k % 4 == 0) ? 1.04f : 0.0f;
    }
    bm_mpm_step_params p = step_of(BM_MPM_FIXED_COROTATED, &g, 25u, 2e-4f);
    p.grid_op.gravity[1] = 0.0f;
    float *grid = fnew(nodes_of(&g) * 4u);
    const double e0 = elastic_energy(&s, &p);
    double jmin = 10.0, jmax = 0.0;
    for (int it = 0; it < 16; it++) {
        bm_mpm_info info;
        CHECK(bm_cpu_mpm_step_f32(n, s.x, s.v, s.c, s.f, NULL, grid, &p,
                                  &info) == BM_OK,
              "oscillation step %d", it);
        CHECK(all_finite(s.x, (size_t)n * 3u) &&
                  all_finite(s.f, (size_t)n * 9u),
              "non-finite state");
        CHECK(info.cfl < 0.5f, "CFL %g", info.cfl);
        const double e = elastic_energy(&s, &p);
        CHECK(e <= e0 * 1.02, "energy grew: %.6g > %.6g at %d", e, e0, it);
        for (uint32_t q = 0u; q < n; q++) {
            double fd[9];
            for (int k = 0; k < 9; k++) fd[k] = s.f[q * 9 + k];
            const double j = d_det(fd);
            jmin = fmin(jmin, j);
            jmax = fmax(jmax, j);
        }
    }
    CHECK(jmin > 0.75 && jmax < 1.2, "det F left [0.75, 1.2]: %g %g", jmin,
          jmax);
    CHECK(jmin < 1.04 * 1.04 * 1.04 - 0.01, "block never contracted");
    free(grid);
    scene_free(&s);
    return 0;
}

static int test_guards(void)
{
    const bm_mpm_grid g = grid_of(12u, 12u, 12u, 0.1f);
    const uint32_t n = 64u;
    scene s;
    scene_make(&s, n, g, 0.0, 1.0, 0.05, 99u);
    const size_t nodes = nodes_of(&g);
    float *grid = fnew(nodes * 4u), *buf = fnew((size_t)n * 64u);
    const bm_mpm_constitutive_params cp = {mat_of(BM_MPM_SNOW), 0u, 0u};
    float *fo = buf, *tau = buf + (size_t)n * 9u, *po = buf + (size_t)n * 18u;
    CHECK(bm_cpu_mpm_constitutive_f32(n, s.f, s.pl, fo, po, tau, &cp) == BM_OK,
          "ok");
    CHECK(bm_cpu_mpm_constitutive_f32(n, s.f, NULL, fo, po, tau, &cp) ==
              BM_ERR_ARG,
          "snow without plastic_in");
    CHECK(bm_cpu_mpm_constitutive_f32(n, NULL, s.pl, fo, po, tau, &cp) ==
              BM_ERR_ARG,
          "NULL F");
    CHECK(bm_cpu_mpm_constitutive_f32(n, s.f, s.pl, fo, po, fo + 9, &cp) ==
              BM_ERR_ARG,
          "overlapping outputs");
    CHECK(bm_cpu_mpm_constitutive_f32(n, s.f, s.pl, s.f + 9, po, tau, &cp) ==
              BM_ERR_ARG,
          "shifted in-place F");
    CHECK(bm_cpu_mpm_constitutive_f32(BM_MPM_MAX_PARTICLES + 1u, s.f, s.pl, fo,
                                      po, tau, &cp) == BM_ERR_RANGE,
          "n too large");
    const bm_mpm_constitutive_params fx = {mat_of(BM_MPM_FIXED_COROTATED), 0u,
                                           0u};
    CHECK(bm_cpu_mpm_constitutive_f32(n, s.f, NULL, fo, po, tau, &fx) ==
              BM_ERR_ARG,
          "fixed plastic_out without plastic_in");
    float *bad = fdup(s.f, (size_t)n * 9u);
    bad[5 * 9 + 4] = NAN;
    CHECK(bm_cpu_mpm_constitutive_f32(n, bad, s.pl, fo, po, tau, &cp) ==
              BM_ERR_NONFINITE,
          "NaN F");
    bad[5 * 9 + 4] = 2e6f;
    CHECK(bm_cpu_mpm_constitutive_f32(n, bad, s.pl, fo, po, tau, &cp) ==
              BM_ERR_RANGE,
          "huge F");
    free(bad);

    const bm_mpm_p2g_params pp = {g, 1.0f, 1e-3f, 1e-3f, 0u, 0u};
    CHECK(bm_cpu_mpm_p2g_f32(n, s.x, s.v, s.c, NULL, grid, &pp) == BM_OK, "p2g");
    CHECK(bm_cpu_mpm_p2g_f32(0u, NULL, NULL, NULL, NULL, grid, &pp) == BM_OK,
          "p2g n = 0");
    for (size_t i = 0u; i < nodes * 4u; i++) {
        CHECK(grid[i] == 0.0f, "n = 0 must clear the grid");
    }
    CHECK(bm_cpu_mpm_p2g_f32(n, s.x, s.v, s.c, NULL, NULL, &pp) == BM_ERR_ARG,
          "NULL grid");
    float *xb = fdup(s.x, (size_t)n * 3u);
    xb[7 * 3 + 1] = 0.02f;
    CHECK(bm_cpu_mpm_p2g_f32(n, xb, s.v, s.c, NULL, grid, &pp) == BM_ERR_RANGE,
          "particle below the stencil domain");
    xb[7 * 3 + 1] = 10.0f;
    CHECK(bm_cpu_mpm_p2g_f32(n, xb, s.v, s.c, NULL, grid, &pp) == BM_ERR_RANGE,
          "particle above the stencil domain");
    xb[7 * 3 + 1] = INFINITY;
    CHECK(bm_cpu_mpm_p2g_f32(n, xb, s.v, s.c, NULL, grid, &pp) ==
              BM_ERR_NONFINITE,
          "infinite position");
    free(xb);
    float *vb = fdup(s.v, (size_t)n * 3u);
    vb[3] = NAN;
    CHECK(bm_cpu_mpm_p2g_f32(n, s.x, vb, s.c, NULL, grid, &pp) ==
              BM_ERR_NONFINITE,
          "NaN velocity");
    free(vb);
    float *big = fnew(nodes * 4u + (size_t)n * 3u);
    memcpy(big + nodes * 4u - 4u, s.x, (size_t)n * 12u);
    CHECK(bm_cpu_mpm_p2g_f32(n, big + nodes * 4u - 4u, s.v, s.c, NULL, big,
                             &pp) == BM_ERR_ARG,
          "grid overlaps x");
    free(big);
    bm_mpm_p2g_params pf = pp;
    pf.flags = 2u;
    CHECK(bm_cpu_mpm_p2g_f32(n, s.x, s.v, s.c, NULL, grid, &pf) == BM_ERR_ARG,
          "p2g flags");

    bm_mpm_grid_params gp = gop_of(&g, 1e-3f, 1);
    float *gin = rand_grid(&g, 7u, 0.2), *gout = fnew(nodes * 4u);
    CHECK(bm_cpu_mpm_grid_op_f32(gin, gout, &gp, NULL) == BM_OK, "grid op");
    CHECK(bm_cpu_mpm_grid_op_f32(gin, gin + 4, &gp, NULL) == BM_ERR_ARG,
          "shifted in-place grid");
    gin[11 * 4 + 3] = -1.0f;
    CHECK(bm_cpu_mpm_grid_op_f32(gin, gout, &gp, NULL) == BM_ERR_RANGE,
          "negative mass");
    gin[11 * 4 + 3] = NAN;
    CHECK(bm_cpu_mpm_grid_op_f32(gin, gout, &gp, NULL) == BM_ERR_NONFINITE,
          "NaN mass");
    free(gin);
    free(gout);

    bm_mpm_g2p_params tp;
    memset(&tp, 0, sizeof tp);
    tp.grid = g;
    tp.dt = 1e-3f;
    tp.pad = 1u;
    float *o = fnew((size_t)n * 24u);
    float *xo = o, *vo = o + (size_t)n * 3u, *co = o + (size_t)n * 6u,
          *fo2 = o + (size_t)n * 15u;
    CHECK(bm_cpu_mpm_g2p_f32(n, grid, s.x, s.f, NULL, xo, vo, co, fo2, NULL,
                             &tp) == BM_OK,
          "g2p");
    CHECK(bm_cpu_mpm_g2p_f32(n, grid, s.x, s.f, s.pl, xo, vo, co, fo2, NULL,
                             &tp) == BM_ERR_ARG,
          "plastic without PROJECT");
    CHECK(bm_cpu_mpm_g2p_f32(n, grid, s.x, s.f, NULL, xo, xo + 3, co, fo2, NULL,
                             &tp) == BM_ERR_ARG,
          "x_out overlaps v_out");
    CHECK(bm_cpu_mpm_g2p_f32(n, grid, s.x, s.f, NULL, (float *)s.x, vo, co,
                             (float *)s.f, NULL, &tp) == BM_OK,
          "in-place x and F");
    tp.flags = BM_MPM_G2P_PROJECT;
    tp.mat = mat_of(BM_MPM_SAND);
    CHECK(bm_cpu_mpm_g2p_f32(n, grid, s.x, s.f, NULL, xo, vo, co, fo2, NULL,
                             &tp) == BM_ERR_ARG,
          "sand projection without plastic");
    free(o);

    bm_mpm_step_params sp = step_of(BM_MPM_SAND, &g, 2u, 1e-4f);
    CHECK(bm_cpu_mpm_step_f32(n, s.x, s.v, s.c, s.f, NULL, grid, &sp, NULL) ==
              BM_ERR_ARG,
          "sand step without plastic");
    CHECK(bm_cpu_mpm_step_f32(n, s.x, s.x, s.c, s.f, s.pl, grid, &sp, NULL) ==
              BM_ERR_ARG,
          "x aliases v");
    sp.flags = 1u;
    CHECK(bm_cpu_mpm_step_f32(n, s.x, s.v, s.c, s.f, s.pl, grid, &sp, NULL) ==
              BM_ERR_ARG,
          "step flags");

    // Deterministic NONFINITE > RANGE priority when a range error precedes a
    // NaN on a single thread across constitutive, P2G, G2P, and step.
    {
        const bm_mpm_constitutive_params cp1 = {mat_of(BM_MPM_SNOW), 1u, 0u};
        float *fpri = fdup(s.f, (size_t)n * 9u);
        fpri[0] = 2e6f;
        fpri[8 * 9] = NAN;
        CHECK(bm_cpu_mpm_constitutive_f32(n, fpri, s.pl, fo, po, tau, &cp1) ==
                  BM_ERR_NONFINITE,
              "constitutive NONFINITE > RANGE");
        free(fpri);

        const bm_mpm_p2g_params pp1 = {g, 1.0f, 1e-3f, 1e-3f, 1u, 0u};
        float *vpri = fdup(s.v, (size_t)n * 3u);
        vpri[0] = 2e6f;
        vpri[8 * 3] = NAN;
        CHECK(bm_cpu_mpm_p2g_f32(n, s.x, vpri, s.c, NULL, grid, &pp1) ==
                  BM_ERR_NONFINITE,
              "p2g NONFINITE > RANGE");
        free(vpri);

        bm_mpm_g2p_params tp1;
        memset(&tp1, 0, sizeof tp1);
        tp1.grid = g;
        tp1.dt = 1e-3f;
        tp1.pad = 1u;
        tp1.threads = 1u;
        float *g2o = fnew((size_t)n * 24u);
        float *fpri2 = fdup(s.f, (size_t)n * 9u);
        fpri2[0] = 2e6f;
        fpri2[8 * 9] = NAN;
        CHECK(bm_cpu_mpm_g2p_f32(n, grid, s.x, fpri2, NULL, g2o,
                                 g2o + (size_t)n * 3u, g2o + (size_t)n * 6u,
                                 g2o + (size_t)n * 15u, NULL,
                                 &tp1) == BM_ERR_NONFINITE,
              "g2p NONFINITE > RANGE");
        free(fpri2);

        // G2P FIXED_COROTATED with pout == NULL ignores pin (matches GPU).
        tp1.flags = BM_MPM_G2P_PROJECT;
        tp1.mat = mat_of(BM_MPM_FIXED_COROTATED);
        float *plnan = fdup(s.pl, n);
        plnan[0] = NAN;
        CHECK(bm_cpu_mpm_g2p_f32(n, grid, s.x, s.f, plnan, g2o,
                                 g2o + (size_t)n * 3u, g2o + (size_t)n * 6u,
                                 g2o + (size_t)n * 15u, NULL, &tp1) == BM_OK,
              "g2p fixed corotated ignores pin when pout is NULL");
        free(plnan);
        free(g2o);

        bm_mpm_step_params sp1 = step_of(BM_MPM_SAND, &g, 1u, 1e-4f);
        sp1.threads = 1u;
        float *sx = fdup(s.x, (size_t)n * 3u), *sv = fdup(s.v, (size_t)n * 3u),
              *sc = fdup(s.c, (size_t)n * 9u), *sf = fdup(s.f, (size_t)n * 9u),
              *spl = fdup(s.pl, n);
        sf[0] = 2e6f;
        sv[8 * 3] = NAN;
        CHECK(bm_cpu_mpm_step_f32(n, sx, sv, sc, sf, spl, grid, &sp1, NULL) ==
                  BM_ERR_NONFINITE,
              "step NONFINITE > RANGE");
        free(sx);
        free(sv);
        free(sc);
        free(sf);
        free(spl);

        // High finite velocity (> 1.84e19) and tiny normal mass (~1e-35).
        float *gh = fnew(nodes * 4u), *gho = fnew(nodes * 4u);
        bm_mpm_grid_params gph = gop_of(&g, 1e-3f, 0);
        gph.damping = 0.0f;
        gph.gravity[0] = gph.gravity[1] = gph.gravity[2] = 0.0f;
        const size_t mid = (((size_t)6u * g.ny + 6u) * g.nx + 6u) * 4u;
        gh[mid + 0] = 1.0e22f;
        gh[mid + 3] = 1.0f;
        gh[mid + 4] = 1.0e-35f;
        gh[mid + 7] = 1.0e-35f;
        bm_mpm_info ginfo;
        CHECK(bm_cpu_mpm_grid_op_f32(gh, gho, &gph, &ginfo) == BM_OK,
              "cpu grid op high speed and tiny mass");
        CHECK(fabsf(ginfo.max_speed - 1.0e22f) <= 1.0e17f,
              "cpu grid op high speed %g", ginfo.max_speed);
        CHECK(fabsf(gho[mid + 4] - 1.0f) <= 1e-5f,
              "cpu grid op tiny mass velocity %g", gho[mid + 4]);
        free(gh);
        free(gho);
    }

    free(grid);
    free(buf);
    scene_free(&s);
    return 0;
}

typedef struct cpu_tsan_ctx {
    scene s;
    float *grid, *gout, *o;
    int fails;
} cpu_tsan_ctx;

static void cpu_ops(cpu_tsan_ctx *c)
{
    const bm_mpm_grid *g = &c->s.g;
    const uint32_t n = c->s.n;
    const bm_mpm_p2g_params pp = {*g, 0.1f, 1e-4f, 1e-3f, 0u, 0u};
    const bm_mpm_grid_params gp = gop_of(g, 1e-3f, 1);
    bm_mpm_g2p_params tp;
    memset(&tp, 0, sizeof tp);
    tp.grid = *g;
    tp.dt = 1e-3f;
    tp.pad = 2u;
    const bm_mpm_constitutive_params cp = {mat_of(BM_MPM_SAND), 0u, 0u};
    float *o = c->o;
    int bad = 0;
    bad |= bm_cpu_mpm_constitutive_f32(n, c->s.f, c->s.pl, o, o + n * 9u,
                                       o + n * 10u, &cp) != BM_OK;
    bad |= bm_cpu_mpm_p2g_f32(n, c->s.x, c->s.v, c->s.c, c->s.tau, c->grid,
                              &pp) != BM_OK;
    bad |= bm_cpu_mpm_grid_op_f32(c->grid, c->gout, &gp, NULL) != BM_OK;
    bad |= bm_cpu_mpm_g2p_f32(n, c->gout, c->s.x, c->s.f, NULL, o + n * 19u,
                              o + n * 22u, o + n * 25u, o + n * 34u, NULL,
                              &tp) != BM_OK;
    c->fails += bad;
}

static void *cpu_tsan_worker(void *arg)
{
    cpu_tsan_ctx *c = (cpu_tsan_ctx *)arg;
    for (int it = 0; it < 6; it++) cpu_ops(c);
    return NULL;
}

static int test_cpu_4thread_tsan(void)
{
    const bm_mpm_grid g = grid_of(20u, 20u, 20u, 0.05f);
    const uint32_t n = 12000u;
    const size_t nodes = nodes_of(&g), ob = (size_t)n * 43u;
    cpu_tsan_ctx cs[4];
    float *want[4];
    for (int i = 0; i < 4; i++) {
        memset(&cs[i], 0, sizeof cs[i]);
        scene_make(&cs[i].s, n, g, 0.0, 1.0, 0.05, 500u + (uint64_t)i);
        cs[i].grid = fnew(nodes * 4u);
        cs[i].gout = fnew(nodes * 4u);
        cs[i].o = fnew(ob);
        cpu_ops(&cs[i]);
        want[i] = fdup(cs[i].o, ob);
    }
    pthread_t th[4];
    for (int i = 0; i < 4; i++) {
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &cs[i]) == 0,
              "pthread_create");
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    for (int i = 0; i < 4; i++) {
        CHECK(cs[i].fails == 0, "worker %d failed", i);
        CHECK(memcmp(cs[i].o, want[i], ob * sizeof(float)) == 0,
              "worker %d results differ under concurrency", i);
        free(want[i]);
        free(cs[i].grid);
        free(cs[i].gout);
        free(cs[i].o);
        scene_free(&cs[i].s);
    }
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

static bm_gpu_mpm *mk_ctx(id<MTLDevice> dev, id<MTLCommandQueue> q,
                          bm_mpm_mode mode)
{
    bm_gpu_mpm *ctx = NULL;
    char msg[256] = {0};
    if (bm_gpu_mpm_create(BR(dev), BR(q), mode, &ctx, msg, sizeof msg) !=
        BM_OK) {
        fprintf(stderr, "bm_gpu_mpm_create: %s\n", msg);
        return NULL;
    }
    return ctx;
}

// Reference outputs of one scene for every op, all in double.
typedef struct hw_ref {
    double *fo[4], *po[4], *tau[4];
    double *grid_tau, *grid_plain;
    double *gop;
    double gop_vmax;
    double *x, *v, *c, *f, *pl;
    double *sx[2], *sv[2], *sc[2], *sf[2], *spl[2];
} hw_ref;

typedef struct hw_case {
    scene s;
    float *cf[4], *cpl[4];
    float *gin;
    bm_mpm_grid_params gp;
    bm_mpm_p2g_params pp;
    bm_mpm_g2p_params tp;
    bm_mpm_step_params sp[2];
    hw_ref r;
} hw_case;

static void hw_case_make(hw_case *h, uint32_t n, bm_mpm_grid g, uint64_t seed)
{
    memset(h, 0, sizeof *h);
    scene_make(&h->s, n, g, 0.0, 1.0, 0.03, seed);
    const size_t nodes = nodes_of(&g);
    for (int m = 0; m < 4; m++) {
        h->cf[m] = fnew((size_t)n * 9u);
        h->cpl[m] = fnew(n);
        cons_inputs((bm_mpm_model)m, n, seed * 7u + (uint64_t)m, h->cf[m],
                    h->cpl[m]);
        const bm_mpm_material mat = mat_of((bm_mpm_model)m);
        dmat dm;
        dmat_init(&dm, &mat);
        h->r.fo[m] = dnew((size_t)n * 9u);
        h->r.po[m] = dnew(n);
        h->r.tau[m] = dnew((size_t)n * 9u);
        for (uint32_t q = 0u; q < n; q++) {
            double fd[9];
            for (int k = 0; k < 9; k++) fd[k] = h->cf[m][q * 9 + k];
            ref_model(&dm, fd, h->cpl[m][q], h->r.fo[m] + q * 9,
                      h->r.po[m] + q, h->r.tau[m] + q * 9);
        }
    }
    h->pp = (bm_mpm_p2g_params){g, 0.2f, 1e-4f, 1e-3f, 0u, 0u};
    double *xd = dfrom(h->s.x, (size_t)n * 3u), *vd = dfrom(h->s.v, (size_t)n * 3u),
           *cd = dfrom(h->s.c, (size_t)n * 9u),
           *td = dfrom(h->s.tau, (size_t)n * 9u);
    h->r.grid_tau = dnew(nodes * 4u);
    h->r.grid_plain = dnew(nodes * 4u);
    ref_p2g(n, xd, vd, cd, td, &g, h->pp.p_mass, h->pp.p_vol, h->pp.dt,
            h->r.grid_tau);
    ref_p2g(n, xd, vd, cd, NULL, &g, h->pp.p_mass, h->pp.p_vol, h->pp.dt,
            h->r.grid_plain);
    h->gin = rand_grid(&g, seed + 1u, 0.25);
    h->gp = gop_of(&g, 1e-2f, 1);
    double *gd = dfrom(h->gin, nodes * 4u);
    h->r.gop = dnew(nodes * 4u);
    ref_grid_op(&h->gp, gd, h->r.gop, &h->r.gop_vmax);
    memset(&h->tp, 0, sizeof h->tp);
    h->tp.grid = g;
    h->tp.dt = 5e-4f;
    h->tp.pad = 2u;
    h->tp.flags = BM_MPM_G2P_PROJECT;
    h->tp.mat = mat_of(BM_MPM_SNOW);
    uint64_t ps = seed_of(seed + 2u);
    for (uint32_t q = 0u; q < n; q++) h->s.pl[q] = 1.0f + rng_sym(&ps, 0.02);
    double *fd = dfrom(h->s.f, (size_t)n * 9u), *pd = dfrom(h->s.pl, n);
    h->r.x = dnew((size_t)n * 3u);
    h->r.v = dnew((size_t)n * 3u);
    h->r.c = dnew((size_t)n * 9u);
    h->r.f = dnew((size_t)n * 9u);
    h->r.pl = dnew(n);
    dmat dm;
    dmat_init(&dm, &h->tp.mat);
    ref_g2p(n, h->r.gop, xd, fd, pd, h->r.x, h->r.v, h->r.c, h->r.f, h->r.pl,
            &g, h->tp.dt, h->tp.pad, &dm);
    free(xd);
    free(vd);
    free(cd);
    free(td);
    free(gd);
    free(fd);
    free(pd);
}

static void hw_case_free(hw_case *h)
{
    for (int m = 0; m < 4; m++) {
        free(h->cf[m]);
        free(h->cpl[m]);
        free(h->r.fo[m]);
        free(h->r.po[m]);
        free(h->r.tau[m]);
    }
    free(h->r.grid_tau);
    free(h->r.grid_plain);
    free(h->r.gop);
    free(h->r.x);
    free(h->r.v);
    free(h->r.c);
    free(h->r.f);
    free(h->r.pl);
    free(h->gin);
    scene_free(&h->s);
}

// The G2P input grid is the reference grid update, in float.
static float *gop_float(const hw_case *h)
{
    const size_t cnt = nodes_of(&h->s.g) * 4u;
    float *g = fnew(cnt);
    for (size_t i = 0u; i < cnt; i++) g[i] = (float)h->r.gop[i];
    return g;
}

// Runs the four synchronous transfer ops on ctx with buffers of the given
// storage and checks every output against the double references.
static int hw_ops(bm_gpu_mpm *ctx, id<MTLDevice> dev, id<MTLCommandQueue> q,
                  hw_case *h, int priv, const char *tag)
{
    const uint32_t n = h->s.n;
    const bm_mpm_grid *g = &h->s.g;
    const size_t nodes = nodes_of(g);
    bm_mpm_info info;
    for (int m = 0; m < 4; m++) {
        const bm_mpm_constitutive_params cp = {mat_of((bm_mpm_model)m), 0u, 0u};
        id<MTLBuffer> fb = mkb(dev, q, priv, h->cf[m], (size_t)n * 36u);
        id<MTLBuffer> pb = mkb(dev, q, priv, h->cpl[m], (size_t)n * 4u);
        id<MTLBuffer> fob = mkb(dev, q, priv, NULL, (size_t)n * 36u);
        id<MTLBuffer> pob = mkb(dev, q, priv, NULL, (size_t)n * 4u);
        id<MTLBuffer> tb = mkb(dev, q, priv, NULL, (size_t)n * 36u);
        CHECK(bm_gpu_mpm_constitutive_f32(ctx, n, BR(fb), BR(pb), BR(fob),
                                          BR(pob), BR(tb), &cp, &info) ==
                  BM_OK,
              "%s constitutive %d", tag, m);
        CHECK(info.gpu_items + info.cpu_items == n, "%s cons items", tag);
        float *fo = fnew((size_t)n * 9u), *po = fnew(n),
              *tau = fnew((size_t)n * 9u);
        rdb(dev, q, fob, fo, (size_t)n * 36u);
        rdb(dev, q, pob, po, (size_t)n * 4u);
        rdb(dev, q, tb, tau, (size_t)n * 36u);
        const double ef = rel_l2(fo, h->r.fo[m], (size_t)n * 9u);
        const double et = rel_l2(tau, h->r.tau[m], (size_t)n * 9u);
        const double ep = rel_l2(po, h->r.po[m], n);
        free(fo);
        free(po);
        free(tau);
        CHECK(ef < 1e-4 && et < 1e-4 && ep < 1e-4,
              "%s constitutive %d parity F %.3g tau %.3g pl %.3g", tag, m, ef,
              et, ep);
    }
    id<MTLBuffer> xb = mkb(dev, q, priv, h->s.x, (size_t)n * 12u);
    id<MTLBuffer> vb = mkb(dev, q, priv, h->s.v, (size_t)n * 12u);
    id<MTLBuffer> cb = mkb(dev, q, priv, h->s.c, (size_t)n * 36u);
    id<MTLBuffer> tb = mkb(dev, q, priv, h->s.tau, (size_t)n * 36u);
    id<MTLBuffer> gb = mkb(dev, q, priv, NULL, nodes * 16u);
    float *grid = fnew(nodes * 4u);
    for (int wt = 0; wt < 2; wt++) {
        CHECK(bm_gpu_mpm_p2g_f32(ctx, n, BR(xb), BR(vb), BR(cb),
                                 wt ? BR(tb) : NULL, BR(gb), &h->pp, &info) ==
                  BM_OK,
              "%s p2g", tag);
        CHECK(info.gpu_items + info.cpu_items == n, "%s p2g items %u + %u", tag,
              info.gpu_items, info.cpu_items);
        rdb(dev, q, gb, grid, nodes * 16u);
        const double e =
            rel_l2(grid, wt ? h->r.grid_tau : h->r.grid_plain, nodes * 4u);
        CHECK(e < 1e-4, "%s p2g parity %.3g (tau %d)", tag, e, wt);
    }
    id<MTLBuffer> gin = mkb(dev, q, priv, h->gin, nodes * 16u);
    id<MTLBuffer> gout = mkb(dev, q, priv, NULL, nodes * 16u);
    CHECK(bm_gpu_mpm_grid_op_f32(ctx, BR(gin), BR(gout), &h->gp, &info) ==
              BM_OK,
          "%s grid op", tag);
    rdb(dev, q, gout, grid, nodes * 16u);
    const double eg = rel_l2(grid, h->r.gop, nodes * 4u);
    CHECK(eg < 1e-5, "%s grid op parity %.3g", tag, eg);
    CHECK(fabs(info.max_speed - h->r.gop_vmax) <= 1e-5 * h->r.gop_vmax,
          "%s max speed %g vs %g", tag, info.max_speed, h->r.gop_vmax);
    CHECK((size_t)info.gpu_items + info.cpu_items == nodes, "%s nodes", tag);
    float *gf = gop_float(h);
    id<MTLBuffer> g2 = mkb(dev, q, priv, gf, nodes * 16u);
    free(gf);
    id<MTLBuffer> fb = mkb(dev, q, priv, h->s.f, (size_t)n * 36u);
    id<MTLBuffer> pb = mkb(dev, q, priv, h->s.pl, (size_t)n * 4u);
    id<MTLBuffer> xo = mkb(dev, q, priv, NULL, (size_t)n * 12u);
    id<MTLBuffer> vo = mkb(dev, q, priv, NULL, (size_t)n * 12u);
    id<MTLBuffer> co = mkb(dev, q, priv, NULL, (size_t)n * 36u);
    id<MTLBuffer> fo = mkb(dev, q, priv, NULL, (size_t)n * 36u);
    id<MTLBuffer> po = mkb(dev, q, priv, NULL, (size_t)n * 4u);
    CHECK(bm_gpu_mpm_g2p_f32(ctx, n, BR(g2), BR(xb), BR(fb), BR(pb), BR(xo),
                             BR(vo), BR(co), BR(fo), BR(po), &h->tp, &info) ==
              BM_OK,
          "%s g2p", tag);
    CHECK(info.gpu_items + info.cpu_items == n, "%s g2p items", tag);
    float *t3 = fnew((size_t)n * 9u);
    rdb(dev, q, xo, t3, (size_t)n * 12u);
    const double ex = rel_l2(t3, h->r.x, (size_t)n * 3u);
    rdb(dev, q, vo, t3, (size_t)n * 12u);
    const double ev = rel_l2(t3, h->r.v, (size_t)n * 3u);
    rdb(dev, q, co, t3, (size_t)n * 36u);
    const double ec = rel_l2(t3, h->r.c, (size_t)n * 9u);
    rdb(dev, q, fo, t3, (size_t)n * 36u);
    const double ef = rel_l2(t3, h->r.f, (size_t)n * 9u);
    rdb(dev, q, po, t3, (size_t)n * 4u);
    const double ep = rel_l2(t3, h->r.pl, n);
    free(t3);
    free(grid);
    CHECK(ex < 1e-5 && ev < 1e-4 && ec < 1e-4 && ef < 1e-4 && ep < 1e-4,
          "%s g2p parity x %.3g v %.3g C %.3g F %.3g pl %.3g", tag, ex, ev, ec,
          ef, ep);
    return 0;
}

// GPU step vs the double reference for every model.
static int hw_step(bm_gpu_mpm *ctx, id<MTLDevice> dev, id<MTLCommandQueue> q,
                   int priv, uint32_t substeps, const char *tag)
{
    const bm_mpm_grid g = grid_of(24u, 20u, 28u, 1.0f / 24.0f);
    const uint32_t n = 5000u;
    const size_t nodes = nodes_of(&g);
    for (int m = 0; m < 4; m++) {
        scene s;
        block_scene(&s, &g, n, 700u + (uint64_t)m, 0.02);
        for (uint32_t i = 0u; i < n; i++) {
            s.pl[i] = m == BM_MPM_SNOW ? 1.0f : 0.0f;
        }
        bm_mpm_step_params p = step_of((bm_mpm_model)m, &g, substeps, 2e-4f);
        p.grid_op.n_colliders = 1u;
        p.grid_op.colliders[0].kind = BM_MPM_COLLIDER_SPHERE;
        p.grid_op.colliders[0].boundary = BM_MPM_BC_FRICTION;
        p.grid_op.colliders[0].center[0] = 0.5031f;
        p.grid_op.colliders[0].center[1] = 0.2477f;
        p.grid_op.colliders[0].center[2] = 0.5519f;
        p.grid_op.colliders[0].radius = 0.1207f;
        p.grid_op.colliders[0].friction = 0.4f;
        double *x = dfrom(s.x, (size_t)n * 3u), *v = dfrom(s.v, (size_t)n * 3u),
               *c = dfrom(s.c, (size_t)n * 9u), *f = dfrom(s.f, (size_t)n * 9u),
               *pl = dfrom(s.pl, n), *rg = dnew(nodes * 4u);
        double vmax = 0.0;
        ref_step(n, x, v, c, f, pl, rg, &p, &vmax);
        id<MTLBuffer> xb = mkb(dev, q, priv, s.x, (size_t)n * 12u);
        id<MTLBuffer> vb = mkb(dev, q, priv, s.v, (size_t)n * 12u);
        id<MTLBuffer> cb = mkb(dev, q, priv, s.c, (size_t)n * 36u);
        id<MTLBuffer> fb = mkb(dev, q, priv, s.f, (size_t)n * 36u);
        id<MTLBuffer> pb = mkb(dev, q, priv, s.pl, (size_t)n * 4u);
        id<MTLBuffer> gb = mkb(dev, q, priv, NULL, nodes * 16u);
        bm_mpm_info info;
        CHECK(bm_gpu_mpm_step_f32(ctx, n, BR(xb), BR(vb), BR(cb), BR(fb),
                                  BR(pb), BR(gb), &p, &info) == BM_OK,
              "%s step %d", tag, m);
        rdb(dev, q, xb, s.x, (size_t)n * 12u);
        rdb(dev, q, vb, s.v, (size_t)n * 12u);
        rdb(dev, q, cb, s.c, (size_t)n * 36u);
        rdb(dev, q, fb, s.f, (size_t)n * 36u);
        rdb(dev, q, pb, s.pl, (size_t)n * 4u);
        float *grid = fnew(nodes * 4u);
        rdb(dev, q, gb, grid, nodes * 16u);
        const double ex = rel_l2(s.x, x, (size_t)n * 3u);
        const double ev = rel_l2(s.v, v, (size_t)n * 3u);
        const double ec = rel_l2(s.c, c, (size_t)n * 9u);
        const double ef = rel_l2(s.f, f, (size_t)n * 9u);
        const double ep = m == 0 ? 0.0 : rel_l2(s.pl, pl, n);
        double mass = 0.0;
        for (size_t i = 0u; i < nodes; i++) mass += grid[i * 4u + 3];
        free(grid);
        free(x);
        free(v);
        free(c);
        free(f);
        free(pl);
        free(rg);
        scene_free(&s);
        CHECK(ex < 1e-3 && ev < 1e-3 && ec < 1e-3 && ef < 1e-3 && ep < 1e-3,
              "%s step %d parity x %.3g v %.3g C %.3g F %.3g pl %.3g", tag, m,
              ex, ev, ec, ef, ep);
        CHECK(fabs(info.max_speed - vmax) <= 1e-3 * vmax + 1e-6,
              "%s step max speed %g vs %g", tag, info.max_speed, vmax);
        CHECK(fabs(mass - (double)n * p.p_mass) <= 1e-5 * n * p.p_mass,
              "%s step mass", tag);
    }
    return 0;
}

static int test_hw_create_and_guards(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_mpm *ctx = NULL;
    char msg[128];
    CHECK(bm_gpu_mpm_create(BR(dev), BR(q), (bm_mpm_mode)9, &ctx, msg,
                            sizeof msg) == BM_ERR_ARG,
          "bad mode");
    CHECK(bm_gpu_mpm_create(BR(dev), BR(q), BM_MPM_GPU, NULL, msg,
                            sizeof msg) == BM_ERR_ARG,
          "NULL out");
    ctx = mk_ctx(dev, q, BM_MPM_GPU);
    CHECK(ctx != NULL, "create");
    CHECK(bm_gpu_mpm_set_split(ctx, 1.0f) == BM_ERR_ARG, "split 1");
    CHECK(bm_gpu_mpm_set_split(ctx, -0.1f) == BM_ERR_ARG, "split < 0");
    CHECK(bm_gpu_mpm_set_split(ctx, NAN) == BM_ERR_ARG, "split NaN");
    CHECK(bm_gpu_mpm_set_split(NULL, 0.5f) == BM_ERR_ARG, "split NULL");
    const bm_mpm_grid g = grid_of(8u, 8u, 8u, 0.1f);
    const uint32_t n = 16u;
    scene s;
    scene_make(&s, n, g, 0.0, 1.0, 0.02, 3u);
    id<MTLBuffer> big = shb(dev, NULL, 1u << 16);
    id<MTLBuffer> small = shb(dev, NULL, 64u);
    id<MTLCommandBuffer> cbf = [q commandBuffer];
    const bm_mpm_constitutive_params cp = {mat_of(BM_MPM_FIXED_COROTATED), 0u,
                                           0u};
    CHECK(bm_gpu_mpm_constitutive_f32_encode(ctx, BR(cbf), n, BR(big), 2u, NULL,
                                             0u, BR(big), 4096u, NULL, 0u,
                                             BR(big), 8192u, NULL, 0u,
                                             &cp) == BM_ERR_ARG,
          "misaligned offset");
    CHECK(bm_gpu_mpm_constitutive_f32_encode(ctx, BR(cbf), n, BR(small), 0u,
                                             NULL, 0u, BR(big), 4096u, NULL, 0u,
                                             BR(big), 8192u, NULL, 0u,
                                             &cp) == BM_ERR_ARG,
          "short input");
    CHECK(bm_gpu_mpm_constitutive_f32_encode(ctx, BR(cbf), n, BR(big), 0u, NULL,
                                             0u, BR(big), 4096u, NULL, 0u,
                                             BR(big), 4096u + 36u, NULL, 0u,
                                             &cp) == BM_ERR_ARG,
          "overlapping outputs");
    CHECK(bm_gpu_mpm_constitutive_f32_encode(ctx, BR(cbf), n, BR(big), 0u, NULL,
                                             0u, BR(big), 4096u, NULL, 0u,
                                             BR(big), 8192u, BR(big), 8192u,
                                             &cp) == BM_ERR_ARG,
          "summary overlaps tau");
    CHECK(bm_gpu_mpm_constitutive_f32_encode(ctx, BR(cbf), n, BR(big), 0u, NULL,
                                             0u, BR(big), 0u, NULL, 0u,
                                             BR(big), 8192u, NULL, 0u,
                                             &cp) == BM_OK,
          "exact in-place F");
    const bm_mpm_p2g_params pp = {g, 1.0f, 1e-3f, 1e-3f, 0u, 0u};
    CHECK(bm_gpu_mpm_p2g_f32_encode(ctx, BR(cbf), n, BR(big), 0u, BR(big), 256u,
                                    BR(big), 512u, NULL, 0u, BR(big), 128u,
                                    NULL, 0u, &pp) == BM_ERR_ARG,
          "grid overlaps x");
    bm_mpm_grid_params gp = gop_of(&g, 1e-3f, 0);
    gp.pad = 1u;
    CHECK(bm_gpu_mpm_grid_op_f32_encode(ctx, BR(cbf), BR(big), 0u, BR(big), 16u,
                                        NULL, 0u, &gp) == BM_ERR_ARG,
          "shifted in-place grid");
    CHECK(bm_gpu_mpm_grid_op_f32_encode(ctx, BR(cbf), BR(big), 0u, BR(big), 0u,
                                        NULL, 0u, &gp) == BM_OK,
          "in-place grid");
    [cbf commit];
    [cbf waitUntilCompleted];
    CHECK(cbf.status == MTLCommandBufferStatusCompleted, "guard CB");
    CHECK(bm_gpu_mpm_grid_op_f32(ctx, BR(big), BR(small), &gp, NULL) ==
              BM_ERR_ARG,
          "short grid_out");
    CHECK(bm_gpu_mpm_constitutive_f32(NULL, n, NULL, NULL, NULL, NULL, NULL,
                                      &cp, NULL) == BM_ERR_ARG,
          "NULL ctx");
    bm_gpu_mpm_free(ctx);
    scene_free(&s);
    return 0;
}

static int test_hw_gpu_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    static const bm_mpm_mode modes[2] = {BM_MPM_GPU, BM_MPM_AUTO};
    for (int mi = 0; mi < 2; mi++) {
        bm_gpu_mpm *ctx = mk_ctx(dev, q, modes[mi]);
        CHECK(ctx != NULL, "ctx");
        hw_case h;
        hw_case_make(&h, 70001u, grid_of(36u, 30u, 33u, 1.0f / 32.0f), 1000u);
        if (hw_ops(ctx, dev, q, &h, 0, mi ? "auto" : "gpu")) return 1;
        hw_case_free(&h);
        hw_case_make(&h, 33u, grid_of(9u, 6u, 5u, 0.1f), 1001u);
        if (hw_ops(ctx, dev, q, &h, 0, mi ? "auto small" : "gpu small")) {
            return 1;
        }
        hw_case_free(&h);
        if (hw_step(ctx, dev, q, 0, 8u, mi ? "auto" : "gpu")) return 1;
        bm_gpu_mpm_free(ctx);
    }
    return 0;
}

// Summary words for clean, non-finite, and out-of-domain inputs.
static int test_hw_summary_codes(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_mpm *ctx = mk_ctx(dev, q, BM_MPM_GPU);
    CHECK(ctx != NULL, "ctx");
    const bm_mpm_grid g = grid_of(16u, 16u, 16u, 1.0f / 16.0f);
    const uint32_t n = 3001u;
    scene s;
    scene_make(&s, n, g, 0.0, 1.0, 0.03, 1100u);
    const size_t nodes = nodes_of(&g);
    const bm_mpm_p2g_params pp = {g, 0.2f, 1e-4f, 1e-3f, 0u, 0u};
    const bm_mpm_constitutive_params cp = {mat_of(BM_MPM_SAND), 0u, 0u};
    const bm_mpm_grid_params gp = gop_of(&g, 1e-2f, 1);
    for (int kind = 0; kind < 3; kind++) {
        float *x = fdup(s.x, (size_t)n * 3u), *f = fdup(s.f, (size_t)n * 9u);
        float *gin = rand_grid(&g, 1101u, 0.2);
        if (kind == 1) {
            x[1234 * 3 + 2] = NAN;
            f[77 * 9 + 3] = INFINITY;
            gin[99 * 4 + 1] = NAN;
        } else if (kind == 2) {
            x[1234 * 3 + 2] = 2.0f;
            f[77 * 9 + 3] = 3e6f;
            gin[99 * 4 + 3] = -1.0f;
        }
        id<MTLBuffer> xb = shb(dev, x, (size_t)n * 12u);
        id<MTLBuffer> vb = shb(dev, s.v, (size_t)n * 12u);
        id<MTLBuffer> cb = shb(dev, s.c, (size_t)n * 36u);
        id<MTLBuffer> fb = shb(dev, f, (size_t)n * 36u);
        id<MTLBuffer> pb = shb(dev, s.pl, (size_t)n * 4u);
        id<MTLBuffer> ob = shb(dev, NULL, (size_t)n * 80u);
        id<MTLBuffer> gb = shb(dev, NULL, nodes * 16u);
        id<MTLBuffer> gi = shb(dev, gin, nodes * 16u);
        id<MTLBuffer> sum = shb(dev, NULL, 64u);
        const uint32_t want = kind == 0 ? 0u : (kind == 1 ? 1u : 2u);
        const bm_status wst = kind == 0 ? BM_OK
                                        : (kind == 1 ? BM_ERR_NONFINITE
                                                     : BM_ERR_RANGE);
        for (int op = 0; op < 3; op++) {
            memset(sum.contents, 0xA5, 64u);
            id<MTLCommandBuffer> c = [q commandBuffer];
            bm_status est = BM_OK;
            if (op == 0) {
                est = bm_gpu_mpm_constitutive_f32_encode(
                    ctx, BR(c), n, BR(fb), 0u, BR(pb), 0u, BR(ob), 0u, BR(ob),
                    (size_t)n * 72u, BR(ob), (size_t)n * 36u, BR(sum), 4u, &cp);
            } else if (op == 1) {
                est = bm_gpu_mpm_p2g_f32_encode(ctx, BR(c), n, BR(xb), 0u,
                                                BR(vb), 0u, BR(cb), 0u, NULL, 0u,
                                                BR(gb), 0u, BR(sum), 4u, &pp);
            } else {
                est = bm_gpu_mpm_grid_op_f32_encode(ctx, BR(c), BR(gi), 0u,
                                                    BR(gb), 0u, BR(sum), 4u,
                                                    &gp);
            }
            CHECK(est == BM_OK, "encode op %d", op);
            [c commit];
            [c waitUntilCompleted];
            const uint32_t *w = (const uint32_t *)((char *)sum.contents + 4);
            CHECK(w[3] == want, "op %d kind %d summary status %u", op, kind,
                  w[3]);
            CHECK(((const uint8_t *)sum.contents)[0] == 0xA5 &&
                      ((const uint8_t *)sum.contents)[20] == 0xA5,
                  "summary canary");
            if (kind == 1) CHECK(w[1] >= 1u, "non-finite count");
            if (kind == 0 && op == 0) CHECK(w[0] == n, "items %u", w[0]);
            if (kind == 0 && op == 1) CHECK(w[0] == n, "binned %u", w[0]);
            if (kind == 0 && op == 2) {
                CHECK(w[0] == nodes, "nodes %u", w[0]);
                float sp;
                memcpy(&sp, &w[2], 4u);
                bm_mpm_info info;
                float *go = fnew(nodes * 4u);
                CHECK(bm_cpu_mpm_grid_op_f32(gin, go, &gp, &info) == BM_OK,
                      "cpu grid op");
                free(go);
                CHECK(fabsf(sp - info.max_speed) <= 1e-5f * info.max_speed,
                      "summary max speed %g vs %g", sp, info.max_speed);
            }
        }
        bm_gpu_mpm *sync = mk_ctx(dev, q, BM_MPM_GPU);
        CHECK(bm_gpu_mpm_p2g_f32(sync, n, BR(xb), BR(vb), BR(cb), NULL, BR(gb),
                                 &pp, NULL) == wst,
              "sync p2g status kind %d", kind);
        CHECK(bm_gpu_mpm_grid_op_f32(sync, BR(gi), BR(gb), &gp, NULL) == wst,
              "sync grid op status kind %d", kind);
        bm_gpu_mpm_free(sync);
        free(x);
        free(f);
        free(gin);
    }
    // High finite velocity (> 1.84e19) and tiny normal mass (~1e-35) on GPU.
    {
        float *gh = fnew(nodes * 4u);
        bm_mpm_grid_params gph = gop_of(&g, 1e-3f, 0);
        gph.damping = 0.0f;
        gph.gravity[0] = gph.gravity[1] = gph.gravity[2] = 0.0f;
        const size_t mid = (((size_t)8u * g.ny + 8u) * g.nx + 8u) * 4u;
        gh[mid + 0] = 1.0e22f;
        gh[mid + 3] = 1.0f;
        gh[mid + 4] = 1.0e-35f;
        gh[mid + 7] = 1.0e-35f;
        id<MTLBuffer> ghi = shb(dev, gh, nodes * 16u);
        id<MTLBuffer> gho = shb(dev, NULL, nodes * 16u);
        bm_mpm_info ginfo;
        CHECK(bm_gpu_mpm_grid_op_f32(ctx, BR(ghi), BR(gho), &gph, &ginfo) ==
                  BM_OK,
              "gpu grid op high speed and tiny mass");
        CHECK(fabsf(ginfo.max_speed - 1.0e22f) <= 1.0e17f,
              "gpu grid op high speed %g", ginfo.max_speed);
        const float *outp = (const float *)gho.contents;
        CHECK(fabsf(outp[mid + 4] - 1.0f) <= 1e-5f,
              "gpu grid op tiny mass velocity %g", outp[mid + 4]);
        free(gh);
    }
    bm_gpu_mpm_free(ctx);
    scene_free(&s);
    return 0;
}

static int test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    // Every op with every buffer private, at a minimal and a regular shape.
    static const bm_mpm_mode ok_modes[2] = {BM_MPM_GPU, BM_MPM_AUTO};
    for (int mi = 0; mi < 2; mi++) {
        bm_gpu_mpm *ctx = mk_ctx(dev, q, ok_modes[mi]);
        CHECK(ctx != NULL, "ctx");
        hw_case h;
        hw_case_make(&h, 1u, grid_of(5u, 5u, 5u, 0.1f), 2000u);
        if (hw_ops(ctx, dev, q, &h, 1, "private minimal")) return 1;
        hw_case_free(&h);
        hw_case_make(&h, 4099u, grid_of(14u, 12u, 16u, 1.0f / 12.0f), 2001u);
        if (hw_ops(ctx, dev, q, &h, 1, "private")) return 1;
        hw_case_free(&h);
        if (hw_step(ctx, dev, q, 1, 3u, "private")) return 1;
        bm_gpu_mpm_free(ctx);
    }
    // CPU and HETERO reject a private buffer in any one active slot.
    static const bm_mpm_mode no_modes[2] = {BM_MPM_CPU, BM_MPM_HETERO};
    const bm_mpm_grid g = grid_of(8u, 8u, 8u, 0.1f);
    const uint32_t n = 40u;
    scene s;
    scene_make(&s, n, g, 0.0, 1.0, 0.02, 2002u);
    const size_t nodes = nodes_of(&g);
    for (int mi = 0; mi < 2; mi++) {
        bm_gpu_mpm *ctx = mk_ctx(dev, q, no_modes[mi]);
        CHECK(ctx != NULL, "ctx");
        const bm_mpm_constitutive_params cp = {mat_of(BM_MPM_SNOW), 0u, 0u};
        const bm_mpm_p2g_params pp = {g, 1.0f, 1e-3f, 1e-3f, 0u, 0u};
        bm_mpm_grid_params gp = gop_of(&g, 1e-3f, 0);
        bm_mpm_g2p_params tp;
        memset(&tp, 0, sizeof tp);
        tp.grid = g;
        tp.dt = 1e-3f;
        tp.pad = 1u;
        tp.flags = BM_MPM_G2P_PROJECT;
        tp.mat = mat_of(BM_MPM_SAND);
        const bm_mpm_step_params sp = step_of(BM_MPM_SNOW, &g, 1u, 1e-4f);
        const size_t cons_b[5] = {n * 36u, n * 4u, n * 36u, n * 4u, n * 36u};
        for (int slot = 0; slot < 5; slot++) {
            id<MTLBuffer> b[5];
            for (int i = 0; i < 5; i++) {
                b[i] = mkb(dev, q, i == slot, i == 0 ? (void *)s.f : NULL,
                           cons_b[i]);
            }
            CHECK(bm_gpu_mpm_constitutive_f32(ctx, n, BR(b[0]), BR(b[1]),
                                              BR(b[2]), BR(b[3]), BR(b[4]), &cp,
                                              NULL) == BM_ERR_ARG,
                  "private cons slot %d", slot);
        }
        const size_t p2g_b[5] = {n * 12u, n * 12u, n * 36u, n * 36u,
                                 nodes * 16u};
        for (int slot = 0; slot < 5; slot++) {
            id<MTLBuffer> b[5];
            for (int i = 0; i < 5; i++) {
                b[i] = mkb(dev, q, i == slot, i == 0 ? (void *)s.x : NULL,
                           p2g_b[i]);
            }
            CHECK(bm_gpu_mpm_p2g_f32(ctx, n, BR(b[0]), BR(b[1]), BR(b[2]),
                                     BR(b[3]), BR(b[4]), &pp,
                                     NULL) == BM_ERR_ARG,
                  "private p2g slot %d", slot);
        }
        for (int slot = 0; slot < 2; slot++) {
            id<MTLBuffer> a = mkb(dev, q, slot == 0, NULL, nodes * 16u);
            id<MTLBuffer> b = mkb(dev, q, slot == 1, NULL, nodes * 16u);
            CHECK(bm_gpu_mpm_grid_op_f32(ctx, BR(a), BR(b), &gp, NULL) ==
                      BM_ERR_ARG,
                  "private grid slot %d", slot);
        }
        const size_t g2p_b[9] = {nodes * 16u, n * 12u, n * 36u, n * 4u, n * 12u,
                                 n * 12u,     n * 36u, n * 36u, n * 4u};
        for (int slot = 0; slot < 9; slot++) {
            id<MTLBuffer> b[9];
            for (int i = 0; i < 9; i++) {
                b[i] = mkb(dev, q, i == slot, i == 1 ? (void *)s.x : NULL,
                           g2p_b[i]);
            }
            CHECK(bm_gpu_mpm_g2p_f32(ctx, n, BR(b[0]), BR(b[1]), BR(b[2]),
                                     BR(b[3]), BR(b[4]), BR(b[5]), BR(b[6]),
                                     BR(b[7]), BR(b[8]), &tp,
                                     NULL) == BM_ERR_ARG,
                  "private g2p slot %d", slot);
        }
        const size_t st_b[6] = {n * 12u, n * 12u, n * 36u, n * 36u, n * 4u,
                                nodes * 16u};
        for (int slot = 0; slot < 6; slot++) {
            id<MTLBuffer> b[6];
            for (int i = 0; i < 6; i++) {
                b[i] = mkb(dev, q, i == slot, i == 0 ? (void *)s.x : NULL,
                           st_b[i]);
            }
            CHECK(bm_gpu_mpm_step_f32(ctx, n, BR(b[0]), BR(b[1]), BR(b[2]),
                                      BR(b[3]), BR(b[4]), BR(b[5]), &sp,
                                      NULL) == BM_ERR_ARG,
                  "private step slot %d", slot);
        }
        bm_gpu_mpm_free(ctx);
    }
    scene_free(&s);
    return 0;
}

// At a fixed split every op gives both the GPU and the CPU a nonempty share.
static int hw_split_both(bm_gpu_mpm *ctx, id<MTLDevice> dev, hw_case *h,
                         float frac)
{
    const uint32_t n = h->s.n;
    const size_t nodes = nodes_of(&h->s.g);
    const bm_mpm_constitutive_params cp = {mat_of(BM_MPM_SNOW), 0u, 0u};
    id<MTLBuffer> fb = shb(dev, h->cf[1], (size_t)n * 36u);
    id<MTLBuffer> pb = shb(dev, h->cpl[1], (size_t)n * 4u);
    id<MTLBuffer> o9a = shb(dev, NULL, (size_t)n * 36u);
    id<MTLBuffer> o9b = shb(dev, NULL, (size_t)n * 36u);
    id<MTLBuffer> o9c = shb(dev, NULL, (size_t)n * 36u);
    id<MTLBuffer> o3a = shb(dev, NULL, (size_t)n * 12u);
    id<MTLBuffer> o3b = shb(dev, NULL, (size_t)n * 12u);
    id<MTLBuffer> o1 = shb(dev, NULL, (size_t)n * 4u);
    id<MTLBuffer> xb = shb(dev, h->s.x, (size_t)n * 12u);
    id<MTLBuffer> vb = shb(dev, h->s.v, (size_t)n * 12u);
    id<MTLBuffer> cb = shb(dev, h->s.c, (size_t)n * 36u);
    id<MTLBuffer> f2 = shb(dev, h->s.f, (size_t)n * 36u);
    id<MTLBuffer> p2 = shb(dev, h->s.pl, (size_t)n * 4u);
    id<MTLBuffer> gi = shb(dev, h->gin, nodes * 16u);
    id<MTLBuffer> go = shb(dev, NULL, nodes * 16u);
    bm_mpm_info info[4];
    CHECK(bm_gpu_mpm_constitutive_f32(ctx, n, BR(fb), BR(pb), BR(o9a), BR(o1),
                                      BR(o9b), &cp, &info[0]) == BM_OK &&
              bm_gpu_mpm_p2g_f32(ctx, n, BR(xb), BR(vb), BR(cb), NULL, BR(go),
                                 &h->pp, &info[1]) == BM_OK &&
              bm_gpu_mpm_grid_op_f32(ctx, BR(gi), BR(go), &h->gp, &info[2]) ==
                  BM_OK &&
              bm_gpu_mpm_g2p_f32(ctx, n, BR(go), BR(xb), BR(f2), BR(p2),
                                 BR(o3a), BR(o3b), BR(o9a), BR(o9c), BR(o1),
                                 &h->tp, &info[3]) == BM_OK,
          "split %.2f ops", frac);
    for (int k = 0; k < 4; k++) {
        CHECK(info[k].gpu_items > 0u && info[k].cpu_items > 0u,
              "split %.2f op %d ran on one side: gpu %u cpu %u", frac, k,
              info[k].gpu_items, info[k].cpu_items);
    }
    return 0;
}

static int test_hw_hetero_splits_and_recal(id<MTLDevice> dev,
                                           id<MTLCommandQueue> q)
{
    bm_gpu_mpm *ctx = mk_ctx(dev, q, BM_MPM_HETERO);
    CHECK(ctx != NULL, "ctx");
    hw_case h;
    hw_case_make(&h, 90007u, grid_of(40u, 34u, 44u, 1.0f / 32.0f), 3000u);
    static const float fr[2] = {0.01f, 0.99f};
    for (int k = 0; k < 2; k++) {
        CHECK(bm_gpu_mpm_set_split(ctx, fr[k]) == BM_OK, "split");
        if (hw_ops(ctx, dev, q, &h, 0, fr[k] < 0.5f ? "hetero 0.01"
                                                    : "hetero 0.99")) {
            return 1;
        }
        if (hw_split_both(ctx, dev, &h, fr[k])) return 1;
    }
    if (hw_step(ctx, dev, q, 0, 4u, "hetero")) return 1;
    // Adaptive: 130 back-to-back calls per op with info == NULL, every output
    // checked; the first 128-call window wraps once.
    CHECK(bm_gpu_mpm_set_split(ctx, 0.0f) == BM_OK, "adaptive");
    const uint32_t n = h.s.n;
    const bm_mpm_grid *g = &h.s.g;
    const size_t nodes = nodes_of(g);
    id<MTLBuffer> xb = shb(dev, h.s.x, (size_t)n * 12u);
    id<MTLBuffer> vb = shb(dev, h.s.v, (size_t)n * 12u);
    id<MTLBuffer> cb = shb(dev, h.s.c, (size_t)n * 36u);
    id<MTLBuffer> tb = shb(dev, h.s.tau, (size_t)n * 36u);
    id<MTLBuffer> gb = shb(dev, NULL, nodes * 16u);
    id<MTLBuffer> gi = shb(dev, h.gin, nodes * 16u);
    id<MTLBuffer> go = shb(dev, NULL, nodes * 16u);
    const bm_mpm_constitutive_params cp = {mat_of(BM_MPM_SAND), 0u, 0u};
    id<MTLBuffer> fb = shb(dev, h.cf[2], (size_t)n * 36u);
    id<MTLBuffer> pb = shb(dev, h.cpl[2], (size_t)n * 4u);
    id<MTLBuffer> fob = shb(dev, NULL, (size_t)n * 36u);
    id<MTLBuffer> pob = shb(dev, NULL, (size_t)n * 4u);
    id<MTLBuffer> tob = shb(dev, NULL, (size_t)n * 36u);
    float *gf = gop_float(&h);
    id<MTLBuffer> g2 = shb(dev, gf, nodes * 16u);
    free(gf);
    id<MTLBuffer> f2 = shb(dev, h.s.f, (size_t)n * 36u);
    id<MTLBuffer> p2 = shb(dev, h.s.pl, (size_t)n * 4u);
    id<MTLBuffer> xo = shb(dev, NULL, (size_t)n * 12u);
    id<MTLBuffer> vo = shb(dev, NULL, (size_t)n * 12u);
    id<MTLBuffer> co = shb(dev, NULL, (size_t)n * 36u);
    id<MTLBuffer> fo = shb(dev, NULL, (size_t)n * 36u);
    id<MTLBuffer> po = shb(dev, NULL, (size_t)n * 4u);
    for (int it = 0; it < 130; it++) {
        bm_mpm_info info;
        bm_mpm_info *ip = (it % 11 == 10) ? &info : NULL;
        memset(fob.contents, 0xA5, (size_t)n * 36u);
        CHECK(bm_gpu_mpm_constitutive_f32(ctx, n, BR(fb), BR(pb), BR(fob),
                                          BR(pob), BR(tob), &cp, ip) == BM_OK,
              "adaptive cons %d", it);
        CHECK(rel_l2((float *)fob.contents, h.r.fo[2], (size_t)n * 9u) < 1e-4 &&
                  rel_l2((float *)tob.contents, h.r.tau[2], (size_t)n * 9u) <
                      1e-4 &&
                  rel_l2((float *)pob.contents, h.r.po[2], n) < 1e-4,
              "adaptive cons parity %d", it);
        memset(gb.contents, 0xA5, nodes * 16u);
        CHECK(bm_gpu_mpm_p2g_f32(ctx, n, BR(xb), BR(vb), BR(cb), BR(tb), BR(gb),
                                 &h.pp, ip) == BM_OK,
              "adaptive p2g %d", it);
        CHECK(rel_l2((float *)gb.contents, h.r.grid_tau, nodes * 4u) < 1e-4,
              "adaptive p2g parity %d: %.3g", it,
              rel_l2((float *)gb.contents, h.r.grid_tau, nodes * 4u));
        memset(go.contents, 0xA5, nodes * 16u);
        CHECK(bm_gpu_mpm_grid_op_f32(ctx, BR(gi), BR(go), &h.gp, ip) == BM_OK,
              "adaptive grid op %d", it);
        CHECK(rel_l2((float *)go.contents, h.r.gop, nodes * 4u) < 1e-5,
              "adaptive grid op parity %d", it);
        if (ip != NULL) {
            CHECK(fabs(info.max_speed - h.r.gop_vmax) <=
                      1e-5 * h.r.gop_vmax,
                  "adaptive max speed");
        }
        memset(fo.contents, 0xA5, (size_t)n * 36u);
        CHECK(bm_gpu_mpm_g2p_f32(ctx, n, BR(g2), BR(xb), BR(f2), BR(p2), BR(xo),
                                 BR(vo), BR(co), BR(fo), BR(po), &h.tp,
                                 ip) == BM_OK,
              "adaptive g2p %d", it);
        CHECK(rel_l2((float *)xo.contents, h.r.x, (size_t)n * 3u) < 1e-5 &&
                  rel_l2((float *)vo.contents, h.r.v, (size_t)n * 3u) < 1e-4 &&
                  rel_l2((float *)co.contents, h.r.c, (size_t)n * 9u) < 1e-4 &&
                  rel_l2((float *)fo.contents, h.r.f, (size_t)n * 9u) < 1e-4 &&
                  rel_l2((float *)po.contents, h.r.pl, n) < 1e-4,
              "adaptive g2p parity %d", it);
    }
    hw_case_free(&h);
    bm_gpu_mpm_free(ctx);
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

// All five encoders in one command buffer at 4-byte offsets: constitutive
// feeds P2G's stress, P2G feeds the grid update, the grid update feeds G2P,
// and the step runs last on its own state.
static int test_hw_single_cb_chaining_and_canaries(id<MTLDevice> dev,
                                                   id<MTLCommandQueue> q)
{
    bm_gpu_mpm *ctx = mk_ctx(dev, q, BM_MPM_GPU);
    CHECK(ctx != NULL, "ctx");
    const bm_mpm_grid g = grid_of(20u, 18u, 22u, 1.0f / 20.0f);
    const uint32_t n = 6007u;
    const size_t nodes = nodes_of(&g), TAIL = 256u, off = 4u;
    scene s;
    block_scene(&s, &g, n, 4000u, 0.02);
    for (uint32_t i = 0u; i < n; i++) s.pl[i] = 1.0f;
    const bm_mpm_material snow = mat_of(BM_MPM_SNOW);
    const bm_mpm_constitutive_params cp = {snow, 0u, 0u};
    const bm_mpm_p2g_params pp = {g, 0.01f, 1e-5f, 2e-4f, 0u, 0u};
    bm_mpm_grid_params gp = gop_of(&g, 2e-4f, 1);
    bm_mpm_g2p_params tp;
    memset(&tp, 0, sizeof tp);
    tp.grid = g;
    tp.dt = 2e-4f;
    tp.pad = 2u;
    tp.flags = BM_MPM_G2P_PROJECT;
    tp.mat = snow;
    const bm_mpm_step_params sp = step_of(BM_MPM_SAND, &g, 3u, 2e-4f);
    const size_t b3 = (size_t)n * 12u, b9 = (size_t)n * 36u, b1 = (size_t)n * 4u,
                 bg = nodes * 16u, bs = BM_MPM_SUMMARY_WORDS * 4u;
    id<MTLBuffer> xb = canary_buf(dev, off, b3, TAIL, s.x);
    id<MTLBuffer> vb = canary_buf(dev, off, b3, TAIL, s.v);
    id<MTLBuffer> cb_ = canary_buf(dev, off, b9, TAIL, s.c);
    id<MTLBuffer> fb = canary_buf(dev, off, b9, TAIL, s.f);
    id<MTLBuffer> pb = canary_buf(dev, off, b1, TAIL, s.pl);
    id<MTLBuffer> fob = canary_buf(dev, off, b9, TAIL, NULL);
    id<MTLBuffer> pob = canary_buf(dev, off, b1, TAIL, NULL);
    id<MTLBuffer> tob = canary_buf(dev, off, b9, TAIL, NULL);
    id<MTLBuffer> gb = canary_buf(dev, off, bg, TAIL, NULL);
    id<MTLBuffer> gob = canary_buf(dev, off, bg, TAIL, NULL);
    id<MTLBuffer> xo = canary_buf(dev, off, b3, TAIL, NULL);
    id<MTLBuffer> vo = canary_buf(dev, off, b3, TAIL, NULL);
    id<MTLBuffer> co = canary_buf(dev, off, b9, TAIL, NULL);
    id<MTLBuffer> fo = canary_buf(dev, off, b9, TAIL, NULL);
    id<MTLBuffer> po = canary_buf(dev, off, b1, TAIL, NULL);
    id<MTLBuffer> sx = canary_buf(dev, off, b3, TAIL, s.x);
    id<MTLBuffer> sv = canary_buf(dev, off, b3, TAIL, s.v);
    id<MTLBuffer> sc = canary_buf(dev, off, b9, TAIL, s.c);
    id<MTLBuffer> sf = canary_buf(dev, off, b9, TAIL, s.f);
    id<MTLBuffer> spl = canary_buf(dev, off, b1, TAIL, s.pl);
    id<MTLBuffer> sg = canary_buf(dev, off, bg, TAIL, NULL);
    id<MTLBuffer> sum[5];
    for (int i = 0; i < 5; i++) sum[i] = canary_buf(dev, off, bs, TAIL, NULL);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_mpm_constitutive_f32_encode(
              ctx, BR(cb), n, BR(fb), off, BR(pb), off, BR(fob), off, BR(pob),
              off, BR(tob), off, BR(sum[0]), off, &cp) == BM_OK,
          "encode constitutive");
    CHECK(bm_gpu_mpm_p2g_f32_encode(ctx, BR(cb), n, BR(xb), off, BR(vb), off,
                                    BR(cb_), off, BR(tob), off, BR(gb), off,
                                    BR(sum[1]), off, &pp) == BM_OK,
          "encode p2g");
    CHECK(bm_gpu_mpm_grid_op_f32_encode(ctx, BR(cb), BR(gb), off, BR(gob), off,
                                        BR(sum[2]), off, &gp) == BM_OK,
          "encode grid op");
    CHECK(bm_gpu_mpm_g2p_f32_encode(ctx, BR(cb), n, BR(gob), off, BR(xb), off,
                                    BR(fob), off, BR(pob), off, BR(xo), off,
                                    BR(vo), off, BR(co), off, BR(fo), off,
                                    BR(po), off, BR(sum[3]), off, &tp) == BM_OK,
          "encode g2p");
    CHECK(bm_gpu_mpm_step_f32_encode(ctx, BR(cb), n, BR(sx), off, BR(sv), off,
                                     BR(sc), off, BR(sf), off, BR(spl), off,
                                     BR(sg), off, BR(sum[4]), off,
                                     &sp) == BM_OK,
          "encode step");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "chained CB");
    id<MTLBuffer> outs[16] = {fob, pob, tob, gb, gob, xo, vo, co,
                              fo,  po,  sx,  sv, sc, sf, spl, sg};
    const size_t olen[16] = {b9, b1, b9, bg, bg, b3, b3, b9,
                             b9, b1, b3, b3, b9, b9, b1, bg};
    for (int i = 0; i < 16; i++) {
        CHECK(canary_ok(outs[i], off, olen[i]), "canary %d clobbered", i);
    }
    for (int i = 0; i < 5; i++) {
        CHECK(canary_ok(sum[i], off, bs), "summary %d canary", i);
        const uint32_t *w = (const uint32_t *)at(sum[i], off);
        CHECK(w[3] == 0u, "summary %d status %u", i, w[3]);
    }
    // The same chain on the CPU.
    float *cfo = fnew(b9 / 4u), *cpo = fnew(n), *ctau = fnew(b9 / 4u),
          *cg = fnew(bg / 4u), *cgo = fnew(bg / 4u), *cxo = fnew(b3 / 4u),
          *cvo = fnew(b3 / 4u), *cco = fnew(b9 / 4u), *cfo2 = fnew(b9 / 4u),
          *cpo2 = fnew(n);
    CHECK(bm_cpu_mpm_constitutive_f32(n, s.f, s.pl, cfo, cpo, ctau, &cp) ==
                  BM_OK &&
              bm_cpu_mpm_p2g_f32(n, s.x, s.v, s.c, ctau, cg, &pp) == BM_OK &&
              bm_cpu_mpm_grid_op_f32(cg, cgo, &gp, NULL) == BM_OK &&
              bm_cpu_mpm_g2p_f32(n, cgo, s.x, cfo, cpo, cxo, cvo, cco, cfo2,
                                 cpo2, &tp) == BM_OK &&
              bm_cpu_mpm_step_f32(n, s.x, s.v, s.c, s.f, s.pl, cg, &sp, NULL) ==
                  BM_OK,
          "cpu chain");
    CHECK(rel_l2_ff(at(fob, off), cfo, b9 / 4u) < 1e-4 &&
              rel_l2_ff(at(tob, off), ctau, b9 / 4u) < 1e-4,
          "chain constitutive");
    CHECK(rel_l2_ff(at(gob, off), cgo, bg / 4u) < 1e-4, "chain grid: %.3g",
          rel_l2_ff(at(gob, off), cgo, bg / 4u));
    CHECK(rel_l2_ff(at(xo, off), cxo, b3 / 4u) < 1e-5 &&
              rel_l2_ff(at(vo, off), cvo, b3 / 4u) < 1e-3 &&
              rel_l2_ff(at(fo, off), cfo2, b9 / 4u) < 1e-4 &&
              rel_l2_ff(at(po, off), cpo2, n) < 1e-4,
          "chain g2p");
    CHECK(rel_l2_ff(at(sx, off), s.x, b3 / 4u) < 1e-4 &&
              rel_l2_ff(at(sv, off), s.v, b3 / 4u) < 1e-3 &&
              rel_l2_ff(at(sf, off), s.f, b9 / 4u) < 1e-4 &&
              rel_l2_ff(at(spl, off), s.pl, n) < 1e-3,
          "chain step");
    free(cfo);
    free(cpo);
    free(ctau);
    free(cg);
    free(cgo);
    free(cxo);
    free(cvo);
    free(cco);
    free(cfo2);
    free(cpo2);
    scene_free(&s);
    bm_gpu_mpm_free(ctx);
    return 0;
}

typedef struct hw_tsan_ctx {
    bm_gpu_mpm *ctx;
    __unsafe_unretained id<MTLDevice> dev;
    __unsafe_unretained id<MTLCommandQueue> q;
    hw_case *h;
    int fails;
} hw_tsan_ctx;

static void *hw_tsan_worker(void *arg)
{
    hw_tsan_ctx *c = (hw_tsan_ctx *)arg;
    @autoreleasepool {
        for (int it = 0; it < 3; it++) {
            if (hw_ops(c->ctx, c->dev, c->q, c->h, 0, "tsan") != 0) c->fails++;
        }
    }
    return NULL;
}

static int test_hw_4caller_shared_engine_tsan(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    static const bm_mpm_mode modes[2] = {BM_MPM_HETERO, BM_MPM_GPU};
    for (int mi = 0; mi < 2; mi++) {
        bm_gpu_mpm *ctx = mk_ctx(dev, q, modes[mi]);
        CHECK(ctx != NULL, "ctx");
        hw_case hc[4];
        hw_tsan_ctx cs[4];
        pthread_t th[4];
        for (int i = 0; i < 4; i++) {
            hw_case_make(&hc[i], 20011u + (uint32_t)i * 101u,
                         grid_of(22u, 20u, 24u, 1.0f / 20.0f),
                         5000u + (uint64_t)i);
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
        bm_gpu_mpm_free(ctx);
    }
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
        if (test_hw_summary_codes(dev, q) != 0) return 1;
        if (test_hw_private_matrix(dev, q) != 0) return 1;
        if (test_hw_hetero_splits_and_recal(dev, q) != 0) return 1;
        if (test_hw_single_cb_chaining_and_canaries(dev, q) != 0) return 1;
        if (test_hw_4caller_shared_engine_tsan(dev, q) != 0) return 1;
    }
    printf("mpm_hw: all checks passed\n");
    return 0;
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        return run_hw_suite();
    }
    RUN(test_validators);
    RUN(test_svd);
    RUN(test_constitutive_parity);
    RUN(test_constitutive_invariants);
    RUN(test_p2g_parity);
    RUN(test_grid_op_parity);
    RUN(test_g2p_parity);
    RUN(test_angular_momentum_p2g_g2p);
    RUN(test_step_parity);
    RUN(test_free_fall);
    RUN(test_elastic_oscillation);
    RUN(test_guards);
    RUN(test_cpu_4thread_tsan);
    printf("test_mpm: all non-hw checks passed\n");
    return g_fails == 0 ? 0 : 1;
}
