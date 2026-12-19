// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/lattice.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int g_failures = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);             \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static uint64_t rng_next(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static double rng_u(uint64_t *s)
{
    return ((double)(rng_next(s) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

static double rng_n(uint64_t *s)
{
    const double a = rng_u(s), b = rng_u(s);
    return sqrt(-2.0 * log(a)) * cos(2.0 * M_PI * b);
}

static double rel_l2_ff(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return sqrt(num / (den > 0.0 ? den : 1.0));
}

static double max_abs_ff(const float *a, const float *b, size_t n)
{
    double m = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double d = fabs((double)a[i] - (double)b[i]);
        if (!(d <= m)) m = d;
    }
    return m;
}

static double mean_sigma(const double *x, size_t n, double *sigma)
{
    double s1 = 0.0, s2 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        s1 += x[i];
        s2 += x[i] * x[i];
    }
    const double m = s1 / (double)n;
    *sigma = sqrt(fmax(s2 / (double)n - m * m, 0.0) / (double)(n - 1u));
    return m;
}

// ---------------------------------------------------------------------------
// Configurations and double-precision gauge references
// ---------------------------------------------------------------------------

typedef struct cd {
    double re, im;
} cd;

static cd cmul(cd a, cd b)
{
    return (cd){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

static cd cmulc(cd a, cd b)
{
    return (cd){a.re * b.re + a.im * b.im, a.im * b.re - a.re * b.im};
}

// N x N complex matrices stored with row stride 3.
static void mat_mul(int n, const cd *a, const cd *b, cd *c)
{
    cd t[9];
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            cd s = {0.0, 0.0};
            for (int k = 0; k < n; k++) {
                const cd p = cmul(a[3 * i + k], b[3 * k + j]);
                s.re += p.re;
                s.im += p.im;
            }
            t[3 * i + j] = s;
        }
    }
    memcpy(c, t, sizeof t);
}

static void mat_mul_dag(int n, const cd *a, const cd *b, cd *c)
{
    cd t[9];
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            cd s = {0.0, 0.0};
            for (int k = 0; k < n; k++) {
                const cd p = cmulc(a[3 * i + k], b[3 * j + k]);
                s.re += p.re;
                s.im += p.im;
            }
            t[3 * i + j] = s;
        }
    }
    memcpy(c, t, sizeof t);
}

static void mat_id(cd *m)
{
    for (int i = 0; i < 9; i++) m[i] = (cd){(i % 4) == 0 ? 1.0 : 0.0, 0.0};
}

static cd mat_tr(int n, const cd *m)
{
    cd s = {0.0, 0.0};
    for (int i = 0; i < n; i++) {
        s.re += m[4 * i].re;
        s.im += m[4 * i].im;
    }
    return s;
}

// U = a0 I + i (a1 s1 + a2 s2 + a3 s3) for SU(2); row-major {re, im} for SU(3).
static void link_load(int su3, const float *e, cd *m)
{
    mat_id(m);
    if (su3) {
        for (int i = 0; i < 9; i++) m[i] = (cd){e[2 * i], e[2 * i + 1]};
        return;
    }
    m[0] = (cd){e[0], e[3]};
    m[1] = (cd){e[2], e[1]};
    m[3] = (cd){-e[2], e[1]};
    m[4] = (cd){e[0], -e[3]};
}

static void link_store(int su3, const cd *m, float *e)
{
    if (su3) {
        for (int i = 0; i < 9; i++) {
            e[2 * i] = (float)m[i].re;
            e[2 * i + 1] = (float)m[i].im;
        }
        return;
    }
    e[0] = (float)(0.5 * (m[0].re + m[4].re));
    e[3] = (float)(0.5 * (m[0].im - m[4].im));
    e[2] = (float)(0.5 * (m[1].re - m[3].re));
    e[1] = (float)(0.5 * (m[1].im + m[3].im));
}

static void rand_sun(int su3, uint64_t *rng, cd *m)
{
    mat_id(m);
    if (!su3) {
        double v[4], s = 0.0;
        for (int k = 0; k < 4; k++) {
            v[k] = rng_n(rng);
            s += v[k] * v[k];
        }
        s = sqrt(s);
        m[0] = (cd){v[0] / s, v[3] / s};
        m[1] = (cd){v[2] / s, v[1] / s};
        m[3] = (cd){-v[2] / s, v[1] / s};
        m[4] = (cd){v[0] / s, -v[3] / s};
        return;
    }
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 3; j++) m[3 * i + j] = (cd){rng_n(rng), rng_n(rng)};
        for (int k = 0; k < i; k++) {
            cd d = {0.0, 0.0};
            for (int j = 0; j < 3; j++) {
                const cd p = cmulc(m[3 * i + j], m[3 * k + j]);
                d.re += p.re;
                d.im += p.im;
            }
            for (int j = 0; j < 3; j++) {
                const cd p = cmul(d, m[3 * k + j]);
                m[3 * i + j].re -= p.re;
                m[3 * i + j].im -= p.im;
            }
        }
        double n = 0.0;
        for (int j = 0; j < 3; j++) {
            n += m[3 * i + j].re * m[3 * i + j].re + m[3 * i + j].im * m[3 * i + j].im;
        }
        n = sqrt(n);
        for (int j = 0; j < 3; j++) {
            m[3 * i + j].re /= n;
            m[3 * i + j].im /= n;
        }
    }
    for (int j = 0; j < 3; j++) {
        const int a = (j + 1) % 3, b = (j + 2) % 3;
        const cd p = cmul(m[a], m[3 + b]);
        const cd q = cmul(m[b], m[3 + a]);
        m[6 + j] = (cd){p.re - q.re, -(p.im - q.im)};
    }
}

static void fill_links(int su3, float *l, size_t links, int hot, uint64_t *rng)
{
    const size_t nf = su3 ? 18u : 4u;
    for (size_t i = 0u; i < links; i++) {
        cd m[9];
        if (hot) {
            rand_sun(su3, rng, m);
        } else {
            mat_id(m);
        }
        link_store(su3, m, l + i * nf);
    }
}

static void fill_vec(float *s, size_t sites, uint32_t nc, uint64_t *rng)
{
    for (size_t i = 0u; i < sites; i++) {
        double v[3], n = 0.0;
        for (uint32_t k = 0u; k < nc; k++) {
            v[k] = rng_n(rng);
            n += v[k] * v[k];
        }
        n = sqrt(n);
        for (uint32_t k = 0u; k < nc; k++) s[i * nc + k] = (float)(v[k] / n);
    }
}

static void fill_discrete(int8_t *s, size_t n, uint32_t model, uint32_t q,
                          uint64_t *rng)
{
    for (size_t i = 0u; i < n; i++) {
        if (model == BM_LATTICE_ISING) {
            s[i] = (rng_next(rng) >> 40) & 1u ? 1 : -1;
        } else {
            s[i] = (int8_t)((rng_next(rng) >> 33) % q);
        }
    }
}

typedef struct geo4 {
    uint32_t n[4];
    size_t v;
} geo4;

static geo4 mk_geo4(uint32_t nx, uint32_t ny, uint32_t nz, uint32_t nt)
{
    geo4 g = {{nx, ny, nz, nt}, (size_t)nx * ny * nz * nt};
    return g;
}

static size_t g4_shift(const geo4 *g, size_t v, int mu, int step)
{
    uint32_t c[4];
    size_t t = v;
    for (int k = 0; k < 4; k++) {
        c[k] = (uint32_t)(t % g->n[k]);
        t /= g->n[k];
    }
    const int64_t m = (int64_t)g->n[mu];
    c[mu] = (uint32_t)((((int64_t)c[mu] + step) % m + m) % m);
    return c[0] + (size_t)g->n[0] * (c[1] + (size_t)g->n[1] * (c[2] + (size_t)g->n[2] * c[3]));
}

static void g4_link(int su3, const float *cfg, const geo4 *g, int mu, size_t v,
                    cd *m)
{
    const size_t nf = su3 ? 18u : 4u;
    link_load(su3, cfg + ((size_t)mu * g->v + v) * nf, m);
}

// Re Tr / N of the a x b loop in the (mu, nu) plane starting at v.
static double ref_loop(int su3, const float *cfg, const geo4 *g, size_t v,
                       int mu, uint32_t a, int nu, uint32_t b)
{
    const int n = su3 ? 3 : 2;
    cd acc[9], m[9];
    mat_id(acc);
    size_t p = v;
    for (uint32_t i = 0u; i < a; i++) {
        g4_link(su3, cfg, g, mu, p, m);
        mat_mul(n, acc, m, acc);
        p = g4_shift(g, p, mu, 1);
    }
    for (uint32_t j = 0u; j < b; j++) {
        g4_link(su3, cfg, g, nu, p, m);
        mat_mul(n, acc, m, acc);
        p = g4_shift(g, p, nu, 1);
    }
    for (uint32_t i = 0u; i < a; i++) {
        p = g4_shift(g, p, mu, -1);
        g4_link(su3, cfg, g, mu, p, m);
        mat_mul_dag(n, acc, m, acc);
    }
    for (uint32_t j = 0u; j < b; j++) {
        p = g4_shift(g, p, nu, -1);
        g4_link(su3, cfg, g, nu, p, m);
        mat_mul_dag(n, acc, m, acc);
    }
    return mat_tr(n, acc).re / (double)n;
}

// Gauge observables head [0..7] plus W(R, T) for one replica.
static void ref_gauge_obs(int su3, const float *cfg, const geo4 *g,
                          uint32_t r_max, uint32_t t_max, double *out)
{
    const int n = su3 ? 3 : 2;
    double ps = 0.0, pt = 0.0, rect = 0.0, link = 0.0;
    for (size_t v = 0u; v < g->v; v++) {
        for (int mu = 0; mu < 4; mu++) {
            cd m[9];
            g4_link(su3, cfg, g, mu, v, m);
            link += mat_tr(n, m).re / (double)n;
            for (int nu = mu + 1; nu < 4; nu++) {
                const double pl = ref_loop(su3, cfg, g, v, mu, 1u, nu, 1u);
                if (nu == 3) {
                    pt += pl;
                } else {
                    ps += pl;
                }
                rect += ref_loop(su3, cfg, g, v, mu, 2u, nu, 1u) +
                        ref_loop(su3, cfg, g, v, mu, 1u, nu, 2u);
            }
        }
    }
    const double V = (double)g->v;
    out[0] = (ps + pt) / (6.0 * V);
    out[1] = ps / (3.0 * V);
    out[2] = pt / (3.0 * V);
    out[3] = rect / (12.0 * V);
    const size_t vs = (size_t)g->n[0] * g->n[1] * g->n[2];
    double lre = 0.0, lim = 0.0;
    for (size_t s = 0u; s < vs; s++) {
        cd acc[9], m[9];
        mat_id(acc);
        size_t p = s;
        for (uint32_t t = 0u; t < g->n[3]; t++) {
            g4_link(su3, cfg, g, 3, p, m);
            mat_mul(n, acc, m, acc);
            p = g4_shift(g, p, 3, 1);
        }
        const cd tr = mat_tr(n, acc);
        lre += tr.re / (double)n;
        lim += tr.im / (double)n;
    }
    out[4] = lre / (double)vs;
    out[5] = lim / (double)vs;
    out[6] = out[0];
    out[7] = link / (4.0 * V);
    for (uint32_t R = 1u; R <= r_max; R++) {
        for (uint32_t T = 1u; T <= t_max; T++) {
            double w = 0.0;
            for (size_t v = 0u; v < g->v; v++) {
                for (int mu = 0; mu < 3; mu++) {
                    w += ref_loop(su3, cfg, g, v, mu, R, 3, T);
                }
            }
            out[8u + (R - 1u) * t_max + (T - 1u)] = w / (3.0 * V);
        }
    }
}

// U'_mu(x) = g(x) U_mu(x) g(x + mu)^dagger on every replica.
static void gauge_transform(int su3, float *cfg, const geo4 *g, uint32_t R,
                            uint64_t *rng)
{
    const int n = su3 ? 3 : 2;
    const size_t nf = su3 ? 18u : 4u;
    cd *gs = (cd *)malloc(g->v * 9u * sizeof(cd));
    for (uint32_t r = 0u; r < R; r++) {
        float *c = cfg + (size_t)r * 4u * g->v * nf;
        for (size_t v = 0u; v < g->v; v++) rand_sun(su3, rng, gs + v * 9u);
        for (int mu = 0; mu < 4; mu++) {
            for (size_t v = 0u; v < g->v; v++) {
                cd m[9];
                float *e = c + ((size_t)mu * g->v + v) * nf;
                link_load(su3, e, m);
                mat_mul(n, gs + v * 9u, m, m);
                mat_mul_dag(n, m, gs + g4_shift(g, v, mu, 1) * 9u, m);
                link_store(su3, m, e);
            }
        }
    }
    free(gs);
}

// Worst unitarity defect: SU(2) | |q|^2 - 1 |; SU(3) max(||U^+U - I||_F,
// |det U - 1|).
static double unit_defect(int su3, const float *cfg, size_t links)
{
    double worst = 0.0;
    for (size_t i = 0u; i < links; i++) {
        if (!su3) {
            const float *q = cfg + 4u * i;
            double s = 0.0;
            for (int k = 0; k < 4; k++) s += (double)q[k] * q[k];
            if (!(fabs(s - 1.0) <= worst)) worst = fabs(s - 1.0);
            continue;
        }
        cd m[9];
        link_load(1, cfg + 18u * i, m);
        double fro = 0.0;
        for (int a = 0; a < 3; a++) {
            for (int b = 0; b < 3; b++) {
                cd s = {0.0, 0.0};
                for (int k = 0; k < 3; k++) {
                    const cd t = cmulc(m[3 * k + b], m[3 * k + a]);
                    s.re += t.re;
                    s.im += t.im;
                }
                const double re = s.re - (a == b ? 1.0 : 0.0);
                fro += re * re + s.im * s.im;
            }
        }
        const cd d0 = cmul(m[0], (cd){m[4].re * m[8].re - m[4].im * m[8].im -
                                         (m[5].re * m[7].re - m[5].im * m[7].im),
                                     m[4].re * m[8].im + m[4].im * m[8].re -
                                         (m[5].re * m[7].im + m[5].im * m[7].re)});
        const cd d1 = cmul(m[1], (cd){m[3].re * m[8].re - m[3].im * m[8].im -
                                         (m[5].re * m[6].re - m[5].im * m[6].im),
                                     m[3].re * m[8].im + m[3].im * m[8].re -
                                         (m[5].re * m[6].im + m[5].im * m[6].re)});
        const cd d2 = cmul(m[2], (cd){m[3].re * m[7].re - m[3].im * m[7].im -
                                         (m[4].re * m[6].re - m[4].im * m[6].im),
                                     m[3].re * m[7].im + m[3].im * m[7].re -
                                         (m[4].re * m[6].im + m[4].im * m[6].re)});
        const double dre = d0.re - d1.re + d2.re - 1.0, dim = d0.im - d1.im + d2.im;
        const double dd = sqrt(dre * dre + dim * dim);
        if (!(sqrt(fro) <= worst)) worst = sqrt(fro);
        if (!(dd <= worst)) worst = dd;
    }
    return worst;
}

// Spin observables (measure layout) for replica r in double.
static void ref_spin_obs(const bm_lattice_measure_desc *d, const void *cfg,
                         const float *field, uint32_t r, double *out)
{
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const size_t N = (size_t)nx * ny * nz;
    const uint32_t dim = 1u + (ny > 1u ? 1u : 0u) + (nz > 1u ? 1u : 0u);
    const uint32_t nc = d->field == BM_LATTICE_FIELD_XY           ? 2u
                        : d->field == BM_LATTICE_FIELD_HEISENBERG ? 3u
                                                                  : 1u;
    const double J = d->coupling, h = field != NULL ? field[r] : 0.0;
    const int8_t *si = (const int8_t *)cfg + (size_t)r * N;
    const float *sf = (const float *)cfg + (size_t)r * N * nc;
    double phi_all[3] = {0, 0, 0}, st[3] = {0, 0, 0}, bond = 0.0, fld = 0.0;
    double *corr = (double *)calloc(d->r_max + 1u, sizeof(double));
    for (size_t v = 0u; v < N; v++) {
        const uint32_t x = (uint32_t)(v % nx), y = (uint32_t)((v / nx) % ny),
                       z = (uint32_t)(v / ((size_t)nx * ny));
        double phi[3] = {0, 0, 0};
        if (d->field == BM_LATTICE_FIELD_ISING) {
            phi[0] = si[v];
            fld += si[v];
        } else if (d->field == BM_LATTICE_FIELD_POTTS) {
            phi[0] = cos(2.0 * M_PI * si[v] / d->q);
            phi[1] = sin(2.0 * M_PI * si[v] / d->q);
            fld += si[v] == 0 ? 1.0 : 0.0;
        } else {
            for (uint32_t c = 0u; c < nc; c++) phi[c] = sf[v * nc + c];
            fld += sf[v * nc];
        }
        const double sg = ((x + y + z) & 1u) ? -1.0 : 1.0;
        for (int c = 0; c < 3; c++) {
            phi_all[c] += phi[c];
            st[c] += sg * phi[c];
        }
        for (uint32_t a = 0u; a < dim; a++) {
            for (uint32_t rr = 0u; rr <= d->r_max; rr++) {
                uint32_t xx = x, yy = y, zz = z;
                if (a == 0u) xx = (x + rr) % nx;
                if (a == 1u) yy = (y + rr) % ny;
                if (a == 2u) zz = (z + rr) % nz;
                const size_t w = xx + (size_t)nx * (yy + (size_t)ny * zz);
                double c;
                if (d->field == BM_LATTICE_FIELD_ISING) {
                    c = (double)si[v] * si[w];
                } else if (d->field == BM_LATTICE_FIELD_POTTS) {
                    c = ((double)d->q * (si[v] == si[w] ? 1.0 : 0.0) - 1.0) /
                        ((double)d->q - 1.0);
                } else {
                    c = 0.0;
                    for (uint32_t k = 0u; k < nc; k++) {
                        c += (double)sf[v * nc + k] * sf[w * nc + k];
                    }
                }
                corr[rr] += c;
                if (rr == 1u) {
                    if (d->field == BM_LATTICE_FIELD_POTTS) {
                        bond += si[v] == si[w] ? 1.0 : 0.0;
                    } else {
                        bond += d->field == BM_LATTICE_FIELD_ISING
                                    ? (double)si[v] * si[w]
                                    : c;
                    }
                }
            }
        }
    }
    out[0] = (-J * bond - h * fld) / (double)N;
    for (int c = 0; c < 3; c++) out[1 + c] = phi_all[c] / (double)N;
    out[4] = sqrt(out[1] * out[1] + out[2] * out[2] + out[3] * out[3]);
    out[5] = sqrt(st[0] * st[0] + st[1] * st[1] + st[2] * st[2]) / (double)N;
    for (uint32_t rr = 0u; rr <= d->r_max; rr++) {
        out[6u + rr] = corr[rr] / ((double)N * dim);
    }
    free(corr);
}

// ---------------------------------------------------------------------------
// Validation, helpers and data-error priority (CPU)
// ---------------------------------------------------------------------------

static bm_lattice_ising_desc base_ising(void)
{
    bm_lattice_ising_desc d = {.replicas = 2u, .nx = 8u, .ny = 8u, .nz = 1u,
                               .n_sweeps = 2u, .model = BM_LATTICE_ISING,
                               .q = 2u, .update = BM_LATTICE_METROPOLIS,
                               .coupling = 1.0f, .sweep_offset = 0u,
                               .seed = 151u, .flags = 0u};
    return d;
}

static bm_lattice_heisenberg_desc base_vec(void)
{
    bm_lattice_heisenberg_desc d = {.replicas = 2u, .nx = 8u, .ny = 8u,
                                    .nz = 1u, .n_comp = 3u, .n_sweeps = 2u,
                                    .n_overrelax = 1u,
                                    .update = BM_LATTICE_HEATBATH,
                                    .coupling = 1.0f, .metro_step = 1.0f,
                                    .sweep_offset = 0u, .seed = 152u,
                                    .flags = 0u};
    return d;
}

static bm_lattice_gauge_desc base_gauge(void)
{
    bm_lattice_gauge_desc d = {.replicas = 1u, .nx = 4u, .ny = 4u, .nz = 4u,
                               .nt = 4u, .n_sweeps = 1u, .n_overrelax = 1u,
                               .update = BM_LATTICE_HEATBATH,
                               .sweep_offset = 0u, .seed = 153u, .flags = 0u};
    return d;
}

static bm_lattice_measure_desc base_measure(bm_lattice_field f)
{
    bm_lattice_measure_desc d;
    memset(&d, 0, sizeof d);
    d.field = f;
    d.replicas = 2u;
    if (f == BM_LATTICE_FIELD_SU2 || f == BM_LATTICE_FIELD_SU3) {
        d.nx = d.ny = d.nz = d.nt = 4u;
        d.r_max = 2u;
        d.t_max = 2u;
    } else {
        d.nx = 8u;
        d.ny = 8u;
        d.nz = 1u;
        d.nt = 1u;
        d.r_max = 4u;
        d.coupling = 1.0f;
        d.q = f == BM_LATTICE_FIELD_POTTS ? 3u : 0u;
    }
    return d;
}

static void test_validation_and_helpers(void)
{
    uint32_t o[4];
    const uint32_t c0[4] = {0u, 0u, 0u, 0u}, k0[2] = {0u, 0u};
    bm_lattice_philox4x32_10(c0, k0, o);
    CHECK(o[0] == 0x6627e8d5u && o[1] == 0xe169c58du && o[2] == 0xbc57ac4cu &&
              o[3] == 0x9b00dbd8u,
          "philox kat zero %08x %08x %08x %08x", o[0], o[1], o[2], o[3]);
    const uint32_t c1[4] = {~0u, ~0u, ~0u, ~0u}, k1[2] = {~0u, ~0u};
    bm_lattice_philox4x32_10(c1, k1, o);
    CHECK(o[0] == 0x408f276du && o[1] == 0x41c83b0eu && o[2] == 0xa20bc7c6u &&
              o[3] == 0x6d5451fdu,
          "philox kat ones %08x %08x %08x %08x", o[0], o[1], o[2], o[3]);
    const uint32_t c2[4] = {0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u};
    const uint32_t k2[2] = {0xa4093822u, 0x299f31d0u};
    bm_lattice_philox4x32_10(c2, k2, o);
    CHECK(o[0] == 0xd16cfe09u && o[1] == 0x94fdccebu && o[2] == 0x5001e420u &&
              o[3] == 0x24126ea1u,
          "philox kat pi %08x %08x %08x %08x", o[0], o[1], o[2], o[3]);

    bm_lattice_params p = {17u, 0u};
    CHECK(bm_lattice_params_check(&p) == BM_ERR_ARG, "params threads 17");
    p.threads = 4u;
    p.flags = 1u;
    CHECK(bm_lattice_params_check(&p) == BM_ERR_ARG, "params flags");
    CHECK(bm_lattice_params_check(NULL) == BM_OK, "params NULL");

    bm_lattice_ising_desc di = base_ising();
    CHECK(bm_lattice_ising_desc_check(&di) == BM_OK, "ising base");
    CHECK(bm_lattice_ising_desc_check(NULL) == BM_ERR_ARG, "ising NULL");
    di.replicas = 0u;
    CHECK(bm_lattice_ising_desc_check(&di) == BM_ERR_ARG, "ising R=0");
    di = base_ising();
    di.replicas = BM_LATTICE_MAX_REPLICAS + 1u;
    CHECK(bm_lattice_ising_desc_check(&di) == BM_ERR_ARG, "ising R max+1");
    di = base_ising();
    di.nx = 7u;
    CHECK(bm_lattice_ising_desc_check(&di) == BM_ERR_ARG, "ising odd nx");
    di = base_ising();
    di.ny = 1u;
    di.nz = 4u;
    CHECK(bm_lattice_ising_desc_check(&di) == BM_ERR_ARG, "ising ny=1 nz=4");
    di = base_ising();
    di.q = 3u;
    CHECK(bm_lattice_ising_desc_check(&di) == BM_ERR_ARG, "ising q=3");
    di = base_ising();
    di.model = BM_LATTICE_POTTS;
    di.q = BM_LATTICE_MAX_POTTS_Q + 1u;
    CHECK(bm_lattice_ising_desc_check(&di) == BM_ERR_ARG, "potts q=65");
    di.q = 1u;
    CHECK(bm_lattice_ising_desc_check(&di) == BM_ERR_ARG, "potts q=1");
    di = base_ising();
    di.update = BM_LATTICE_UPDATE_NONE;
    CHECK(bm_lattice_ising_desc_check(&di) == BM_ERR_ARG, "ising update none");
    di = base_ising();
    di.coupling = NAN;
    CHECK(bm_lattice_ising_desc_check(&di) == BM_ERR_ARG, "ising J NaN");
    di = base_ising();
    di.n_sweeps = 0u;
    CHECK(bm_lattice_ising_desc_check(&di) == BM_ERR_ARG, "ising 0 sweeps");
    di.n_sweeps = BM_LATTICE_MAX_SWEEPS + 1u;
    CHECK(bm_lattice_ising_desc_check(&di) == BM_ERR_ARG, "ising 257 sweeps");
    di = base_ising();
    di.sweep_offset = BM_LATTICE_MAX_SWEEP_COUNTER - 1u;
    CHECK(bm_lattice_ising_desc_check(&di) == BM_ERR_ARG, "ising counter");
    di = base_ising();
    di.flags = 1u;
    CHECK(bm_lattice_ising_desc_check(&di) == BM_ERR_ARG, "ising flags");
    di = base_ising();
    di.nx = 4096u;
    di.ny = 4096u;
    di.nz = 8u;
    CHECK(bm_lattice_ising_desc_check(&di) == BM_ERR_RANGE, "ising sites");
    di.nz = 1u;
    di.replicas = 256u;
    CHECK(bm_lattice_ising_desc_check(&di) == BM_ERR_RANGE, "ising elems");

    bm_lattice_heisenberg_desc dh = base_vec();
    CHECK(bm_lattice_heisenberg_desc_check(&dh) == BM_OK, "vec base");
    dh.n_comp = 4u;
    CHECK(bm_lattice_heisenberg_desc_check(&dh) == BM_ERR_ARG, "vec n_comp 4");
    dh = base_vec();
    dh.update = BM_LATTICE_UPDATE_NONE;
    dh.n_overrelax = 0u;
    CHECK(bm_lattice_heisenberg_desc_check(&dh) == BM_ERR_ARG, "vec none or0");
    dh = base_vec();
    dh.n_overrelax = BM_LATTICE_MAX_OVERRELAX + 1u;
    CHECK(bm_lattice_heisenberg_desc_check(&dh) == BM_ERR_ARG, "vec or 17");
    dh = base_vec();
    dh.update = BM_LATTICE_METROPOLIS;
    dh.metro_step = 0.0f;
    CHECK(bm_lattice_heisenberg_desc_check(&dh) == BM_ERR_ARG, "vec step 0");
    dh.metro_step = 2.5f;
    CHECK(bm_lattice_heisenberg_desc_check(&dh) == BM_ERR_ARG, "vec step 2.5");
    dh.metro_step = NAN;
    CHECK(bm_lattice_heisenberg_desc_check(&dh) == BM_ERR_ARG, "vec step NaN");
    dh = base_vec();
    dh.metro_step = 0.0f;
    CHECK(bm_lattice_heisenberg_desc_check(&dh) == BM_OK, "vec heatbath step");

    bm_lattice_gauge_desc dg = base_gauge();
    CHECK(bm_lattice_gauge_desc_check(&dg) == BM_OK, "gauge base");
    dg.update = BM_LATTICE_METROPOLIS;
    CHECK(bm_lattice_gauge_desc_check(&dg) == BM_ERR_ARG, "gauge metropolis");
    dg = base_gauge();
    dg.nt = 3u;
    CHECK(bm_lattice_gauge_desc_check(&dg) == BM_ERR_ARG, "gauge odd nt");
    dg = base_gauge();
    dg.nt = 1u;
    CHECK(bm_lattice_gauge_desc_check(&dg) == BM_ERR_ARG, "gauge nt 1");
    dg = base_gauge();
    dg.update = BM_LATTICE_UPDATE_NONE;
    dg.n_overrelax = 0u;
    CHECK(bm_lattice_gauge_desc_check(&dg) == BM_ERR_ARG, "gauge none or0");
    dg = base_gauge();
    dg.flags = 2u;
    CHECK(bm_lattice_gauge_desc_check(&dg) == BM_ERR_ARG, "gauge flags");

    bm_lattice_measure_desc dm = base_measure(BM_LATTICE_FIELD_ISING);
    CHECK(bm_lattice_measure_count(&dm) == 11u, "count ising r4");
    dm.field = (bm_lattice_field)6;
    CHECK(bm_lattice_measure_desc_check(&dm) == BM_ERR_ARG, "measure field 6");
    CHECK(bm_lattice_measure_count(&dm) == 0u, "count invalid");
    dm = base_measure(BM_LATTICE_FIELD_ISING);
    dm.nt = 2u;
    CHECK(bm_lattice_measure_desc_check(&dm) == BM_ERR_ARG, "spin nt 2");
    dm = base_measure(BM_LATTICE_FIELD_ISING);
    dm.q = 2u;
    CHECK(bm_lattice_measure_desc_check(&dm) == BM_ERR_ARG, "ising q");
    dm = base_measure(BM_LATTICE_FIELD_POTTS);
    dm.q = 0u;
    CHECK(bm_lattice_measure_desc_check(&dm) == BM_ERR_ARG, "potts q 0");
    dm = base_measure(BM_LATTICE_FIELD_XY);
    dm.r_max = 5u;
    CHECK(bm_lattice_measure_desc_check(&dm) == BM_ERR_ARG, "xy r_max 5");
    dm = base_measure(BM_LATTICE_FIELD_HEISENBERG);
    dm.n_smear = 1u;
    dm.smear_rho = 0.1f;
    CHECK(bm_lattice_measure_desc_check(&dm) == BM_ERR_ARG, "spin smear");
    dm = base_measure(BM_LATTICE_FIELD_SU2);
    CHECK(bm_lattice_measure_count(&dm) == 12u, "count su2 2x2");
    dm.coupling = 1.0f;
    CHECK(bm_lattice_measure_desc_check(&dm) == BM_ERR_ARG, "gauge coupling");
    dm = base_measure(BM_LATTICE_FIELD_SU3);
    dm.r_max = 5u;
    CHECK(bm_lattice_measure_desc_check(&dm) == BM_ERR_ARG, "gauge r > nx");
    dm = base_measure(BM_LATTICE_FIELD_SU3);
    dm.r_max = 0u;
    CHECK(bm_lattice_measure_desc_check(&dm) == BM_ERR_ARG, "gauge r0 t2");
    dm.t_max = 0u;
    CHECK(bm_lattice_measure_count(&dm) == 8u, "count gauge no loops");
    dm = base_measure(BM_LATTICE_FIELD_SU2);
    dm.t_max = 5u;
    CHECK(bm_lattice_measure_desc_check(&dm) == BM_ERR_ARG, "gauge t > nt");
    dm = base_measure(BM_LATTICE_FIELD_SU2);
    dm.n_smear = BM_LATTICE_MAX_SMEAR + 1u;
    dm.smear_rho = 0.1f;
    CHECK(bm_lattice_measure_desc_check(&dm) == BM_ERR_ARG, "smear 65");
    dm.n_smear = 2u;
    dm.smear_rho = 0.0f;
    CHECK(bm_lattice_measure_desc_check(&dm) == BM_ERR_ARG, "smear rho 0");
    dm.smear_rho = 1.5f;
    CHECK(bm_lattice_measure_desc_check(&dm) == BM_ERR_ARG, "smear rho 1.5");
    dm.smear_rho = NAN;
    CHECK(bm_lattice_measure_desc_check(&dm) == BM_ERR_ARG, "smear rho NaN");
    dm.smear_rho = 0.1f;
    dm.flags = 2u;
    CHECK(bm_lattice_measure_desc_check(&dm) == BM_ERR_ARG, "smear flag 2");
    dm.flags = BM_LATTICE_SMEAR_SPATIAL;
    CHECK(bm_lattice_measure_desc_check(&dm) == BM_OK, "smear spatial");
    dm.n_smear = 0u;
    dm.smear_rho = 0.0f;
    CHECK(bm_lattice_measure_desc_check(&dm) == BM_ERR_ARG, "spatial no smear");

    // Pointer arguments.
    di = base_ising();
    int8_t si[2 * 64], so[2 * 64];
    float beta[2] = {0.4f, 0.4f}, obs[2 * 4];
    uint64_t rng = 1ull;
    fill_discrete(si, 128u, BM_LATTICE_ISING, 2u, &rng);
    CHECK(bm_cpu_lattice_ising_sweep_f32(&di, NULL, so, beta, NULL, NULL, NULL,
                                         NULL) == BM_ERR_ARG,
          "ising null in");
    CHECK(bm_cpu_lattice_ising_sweep_f32(&di, si, so, NULL, NULL, NULL, NULL,
                                         NULL) == BM_ERR_ARG,
          "ising null beta");
    CHECK(bm_cpu_lattice_ising_sweep_f32(&di, si, si, beta, NULL, NULL, NULL,
                                         NULL) == BM_ERR_ARG,
          "ising in == out");
    CHECK(bm_cpu_lattice_ising_sweep_f32(&di, si, so, beta, NULL,
                                         (float *)(void *)so, NULL,
                                         NULL) == BM_ERR_ARG,
          "ising obs overlaps out");
    CHECK(bm_cpu_lattice_ising_sweep_f32(&di, si, so, beta, NULL, obs, &p,
                                         NULL) == BM_ERR_ARG,
          "ising bad params");
    CHECK(bm_cpu_lattice_ising_sweep_f32(&di, si, so, beta, NULL, obs, NULL,
                                         NULL) == BM_OK,
          "ising ok");

    // Data errors and NONFINITE > RANGE priority.
    si[5] = 0;
    CHECK(bm_cpu_lattice_ising_sweep_f32(&di, si, so, beta, NULL, NULL, NULL,
                                         NULL) == BM_ERR_RANGE,
          "ising spin 0");
    beta[1] = NAN;
    CHECK(bm_cpu_lattice_ising_sweep_f32(&di, si, so, beta, NULL, NULL, NULL,
                                         NULL) == BM_ERR_NONFINITE,
          "ising NaN beta outranks spin");
    si[5] = 1;
    beta[1] = -0.5f;
    CHECK(bm_cpu_lattice_ising_sweep_f32(&di, si, so, beta, NULL, NULL, NULL,
                                         NULL) == BM_ERR_RANGE,
          "ising beta < 0");
    beta[1] = 0.4f;
    float field[2] = {0.0f, INFINITY};
    CHECK(bm_cpu_lattice_ising_sweep_f32(&di, si, so, beta, field, NULL, NULL,
                                         NULL) == BM_ERR_NONFINITE,
          "ising inf field");
    di.model = BM_LATTICE_POTTS;
    di.q = 3u;
    fill_discrete(si, 128u, BM_LATTICE_POTTS, 3u, &rng);
    CHECK(bm_cpu_lattice_ising_sweep_f32(&di, si, so, beta, NULL, NULL, NULL,
                                         NULL) == BM_OK,
          "potts ok");
    si[70] = 3;
    CHECK(bm_cpu_lattice_ising_sweep_f32(&di, si, so, beta, NULL, NULL, NULL,
                                         NULL) == BM_ERR_RANGE,
          "potts state q");
    si[70] = -1;
    CHECK(bm_cpu_lattice_ising_sweep_f32(&di, si, so, beta, NULL, NULL, NULL,
                                         NULL) == BM_ERR_RANGE,
          "potts state -1");

    dh = base_vec();
    float vi[2 * 64 * 3], vo[2 * 64 * 3];
    fill_vec(vi, 128u, 3u, &rng);
    CHECK(bm_cpu_lattice_heisenberg_sweep_f32(&dh, vi, vo, beta, NULL, NULL,
                                              NULL, NULL) == BM_OK,
          "vec ok");
    for (int k = 30; k < 33; k++) vi[k] *= 1.01f;
    CHECK(bm_cpu_lattice_heisenberg_sweep_f32(&dh, vi, vo, beta, NULL, NULL,
                                              NULL, NULL) == BM_ERR_RANGE,
          "vec norm defect");
    vi[300] = NAN;
    CHECK(bm_cpu_lattice_heisenberg_sweep_f32(&dh, vi, vo, beta, NULL, NULL,
                                              NULL, NULL) == BM_ERR_NONFINITE,
          "vec NaN outranks norm");

    dg = base_gauge();
    const float field_ok[2] = {0.0f, 0.0f};
    const size_t nl2 = 4u * 256u;
    float *l2 = (float *)malloc(nl2 * 4u * sizeof(float));
    float *l2o = (float *)malloc(nl2 * 4u * sizeof(float));
    float *l3 = (float *)malloc(nl2 * 18u * sizeof(float));
    float *l3o = (float *)malloc(nl2 * 18u * sizeof(float));
    fill_links(0, l2, nl2, 1, &rng);
    fill_links(1, l3, nl2, 1, &rng);
    CHECK(bm_cpu_lattice_su2_sweep_f32(&dg, l2, l2o, beta, NULL, NULL, NULL) ==
              BM_OK,
          "su2 ok");
    CHECK(bm_cpu_lattice_su3_sweep_f32(&dg, l3, l3o, beta, NULL, NULL, NULL) ==
              BM_OK,
          "su3 ok");
    CHECK(bm_cpu_lattice_su2_sweep_f32(&dg, l2, l2, beta, NULL, NULL, NULL) ==
              BM_ERR_ARG,
          "su2 in == out");

    bm_lattice_measure_desc dm3 = base_measure(BM_LATTICE_FIELD_SU3);
    dm3.replicas = 1u;
    float mo[20];
    CHECK(bm_cpu_lattice_measure_f32(&dm3, l3o, field_ok, mo, NULL, NULL) ==
              BM_ERR_ARG,
          "measure gauge with field");
    CHECK(bm_cpu_lattice_measure_f32(&dm3, l3o, NULL, NULL, NULL, NULL) ==
              BM_ERR_ARG,
          "measure null obs");
    CHECK(bm_cpu_lattice_measure_f32(&dm3, l3o, NULL, mo, NULL, NULL) == BM_OK,
          "measure ok");
    for (int k = 400; k < 404; k++) l2[k] *= 1.01f;
    CHECK(bm_cpu_lattice_su2_sweep_f32(&dg, l2, l2o, beta, NULL, NULL, NULL) ==
              BM_ERR_RANGE,
          "su2 unitarity");
    l2[4000] = INFINITY;
    CHECK(bm_cpu_lattice_su2_sweep_f32(&dg, l2, l2o, beta, NULL, NULL, NULL) ==
              BM_ERR_NONFINITE,
          "su2 inf outranks unitarity");
    l3[18u * 300u + 4u] += 0.05f;
    CHECK(bm_cpu_lattice_su3_sweep_f32(&dg, l3, l3o, beta, NULL, NULL, NULL) ==
              BM_ERR_RANGE,
          "su3 unitarity");
    l3[18u * 700u + 9u] = NAN;
    CHECK(bm_cpu_lattice_su3_sweep_f32(&dg, l3, l3o, beta, NULL, NULL, NULL) ==
              BM_ERR_NONFINITE,
          "su3 NaN outranks unitarity");

    CHECK(bm_cpu_lattice_measure_f32(&dm3, l3, NULL, mo, NULL, NULL) ==
              BM_ERR_NONFINITE,
          "measure NaN link");

    // A reported energy beyond FLT_MAX is RANGE.
    di = base_ising();
    for (int i = 0; i < 128; i++) si[i] = 1;
    di.coupling = 3.0e38f;
    beta[0] = beta[1] = 1.0f;
    di.update = BM_LATTICE_HEATBATH;
    CHECK(bm_cpu_lattice_ising_sweep_f32(&di, si, so, beta, NULL, obs, NULL,
                                         NULL) == BM_ERR_RANGE,
          "ising energy beyond FLT_MAX");
    free(l2);
    free(l2o);
    free(l3);
    free(l3o);
}

// ---------------------------------------------------------------------------
// CPU physics
// ---------------------------------------------------------------------------

// Exact canonical moments of a periodic 4x4 lattice: per-site energy e,
// |m|, m^2, and the per-site heat capacity C = beta^2 N (<e^2> - <e>^2).
typedef struct exact_moments {
    double e, m, m2, cv;
} exact_moments;

static void exact_4x4(int potts, uint32_t q, double beta, double J, double h,
                      exact_moments *out)
{
    const uint32_t b = potts ? q : 2u;
    uint64_t total = 1u;
    for (int i = 0; i < 16; i++) total *= b;
    double pc[BM_LATTICE_MAX_POTTS_Q], ps[BM_LATTICE_MAX_POTTS_Q];
    for (uint32_t k = 0u; k < b; k++) {
        pc[k] = potts ? cos(2.0 * M_PI * k / q) : (double)(2 * (int)k - 1);
        ps[k] = potts ? sin(2.0 * M_PI * k / q) : 0.0;
    }
    // Energies take few distinct values: bucket by (bond count, field count).
    double *hist = (double *)calloc(33u * 17u, sizeof(double));
    double *mag = (double *)calloc(33u * 17u, sizeof(double));
    double *mag2 = (double *)calloc(33u * 17u, sizeof(double));
    int s[16] = {0};
    for (uint64_t cfg = 0u; cfg < total; cfg++) {
        int bonds = 0, fld = 0;
        double mx = 0.0, my = 0.0;
        for (int v = 0; v < 16; v++) {
            const int x = v & 3, y = v >> 2;
            const int a = ((x + 1) & 3) + 4 * y, w = x + 4 * ((y + 1) & 3);
            if (potts) {
                bonds += (s[v] == s[a]) + (s[v] == s[w]);
                fld += s[v] == 0;
            } else {
                bonds += (s[v] == s[a] ? 1 : -1) + (s[v] == s[w] ? 1 : -1);
                fld += s[v] ? 1 : -1;
            }
            mx += pc[s[v]];
            my += ps[s[v]];
        }
        const size_t bin = (size_t)(potts ? bonds : (bonds + 32) / 2) * 17u +
                           (size_t)(potts ? fld : (fld + 16) / 2);
        hist[bin] += 1.0;
        mag[bin] += sqrt(mx * mx + my * my) / 16.0;
        mag2[bin] += (mx * mx + my * my) / 256.0;
        for (int i = 0; i < 16; i++) {
            if (++s[i] < (int)b) break;
            s[i] = 0;
        }
    }
    double emin = 1e300;
    for (size_t bin = 0u; bin < 33u * 17u; bin++) {
        if (hist[bin] == 0.0) continue;
        const int bonds = potts ? (int)(bin / 17u) : 2 * (int)(bin / 17u) - 32;
        const int fld = potts ? (int)(bin % 17u) : 2 * (int)(bin % 17u) - 16;
        const double E = -J * bonds - h * fld;
        if (beta * E < emin) emin = beta * E;
    }
    double z = 0.0, se = 0.0, se2 = 0.0, sm = 0.0, sm2 = 0.0;
    for (size_t bin = 0u; bin < 33u * 17u; bin++) {
        if (hist[bin] == 0.0) continue;
        const int bonds = potts ? (int)(bin / 17u) : 2 * (int)(bin / 17u) - 32;
        const int fld = potts ? (int)(bin % 17u) : 2 * (int)(bin % 17u) - 16;
        const double E = -J * bonds - h * fld;
        const double wgt = exp(-beta * E - emin);
        z += wgt * hist[bin];
        se += wgt * hist[bin] * E / 16.0;
        se2 += wgt * hist[bin] * (E / 16.0) * (E / 16.0);
        sm += wgt * mag[bin];
        sm2 += wgt * mag2[bin];
    }
    free(hist);
    free(mag);
    free(mag2);
    out->e = se / z;
    out->m = sm / z;
    out->m2 = sm2 / z;
    out->cv = beta * beta * 16.0 * (se2 / z - out->e * out->e);
}

// Monte Carlo m^2 and per-site heat capacity with errors. The heat capacity
// uses every sample of every replica; its error is a jackknife over the
// independent replicas, which absorbs the autocorrelation inside each chain.
typedef struct mc_moments {
    double m2, em2, cv, ecv;
} mc_moments;

static void ising_mc(bm_lattice_ising_desc d, double beta, double h, int cold,
                     int therm, int meas, double *mE, double *eE, double *mM,
                     double *eM, mc_moments *mom)
{
    const size_t N = (size_t)d.nx * d.ny * d.nz, R = d.replicas;
    int8_t *a = (int8_t *)malloc(R * N), *b = (int8_t *)malloc(R * N);
    float *bt = (float *)malloc(R * 4u), *fd = (float *)malloc(R * 4u);
    float *obs = (float *)malloc(R * 16u);
    double *ae = (double *)calloc(R, sizeof(double));
    double *am = (double *)calloc(R, sizeof(double));
    double *ae2 = (double *)calloc(R, sizeof(double));
    double *am2 = (double *)calloc(R, sizeof(double));
    uint64_t rng = 0x51ull + d.seed;
    for (size_t r = 0u; r < R; r++) {
        bt[r] = (float)beta;
        fd[r] = (float)h;
    }
    if (cold) {
        memset(a, d.model == BM_LATTICE_ISING ? 1 : 0, R * N);
    } else {
        fill_discrete(a, R * N, d.model, d.q, &rng);
    }
    for (int c = 0; c < therm + meas; c++) {
        bm_status st = bm_cpu_lattice_ising_sweep_f32(&d, a, b, bt, fd, obs,
                                                      NULL, NULL);
        CHECK(st == BM_OK, "ising mc status %d", st);
        if (st != BM_OK) break;
        int8_t *t = a;
        a = b;
        b = t;
        d.sweep_offset += d.n_sweeps;
        if (c >= therm) {
            for (size_t r = 0u; r < R; r++) {
                const double e = (double)obs[4u * r];
                const double m = (double)obs[4u * r + 2u];
                ae[r] += e / meas;
                am[r] += m / meas;
                ae2[r] += e * e / meas;
                am2[r] += m * m / meas;
            }
        }
    }
    *mE = mean_sigma(ae, R, eE);
    *mM = mean_sigma(am, R, eM);
    if (mom != NULL) {
        mom->m2 = mean_sigma(am2, R, &mom->em2);
        const double k = beta * beta * (double)N, rn = (double)R;
        double s1 = 0.0, s2 = 0.0;
        for (size_t r = 0u; r < R; r++) {
            s1 += ae[r];
            s2 += ae2[r];
        }
        mom->cv = k * (s2 / rn - (s1 / rn) * (s1 / rn));
        double j1 = 0.0, j2 = 0.0;
        for (size_t r = 0u; r < R; r++) {
            const double e1 = (s1 - ae[r]) / (rn - 1.0);
            const double c = k * ((s2 - ae2[r]) / (rn - 1.0) - e1 * e1);
            j1 += c;
            j2 += c * c;
        }
        const double jm = j1 / rn;
        mom->ecv = sqrt(fmax(j2 / rn - jm * jm, 0.0) * (rn - 1.0));
    }
    free(a);
    free(b);
    free(bt);
    free(fd);
    free(obs);
    free(ae);
    free(am);
    free(ae2);
    free(am2);
}

static double ell_k(double k)
{
    double a = 1.0, b = sqrt(1.0 - k * k);
    for (int i = 0; i < 40; i++) {
        const double an = 0.5 * (a + b);
        b = sqrt(a * b);
        a = an;
    }
    return M_PI / (2.0 * a);
}

static double onsager_u(double b)
{
    const double k = 2.0 * sinh(2.0 * b) / (cosh(2.0 * b) * cosh(2.0 * b));
    const double t = tanh(2.0 * b);
    return -1.0 / tanh(2.0 * b) * (1.0 + 2.0 / M_PI * (2.0 * t * t - 1.0) * ell_k(k));
}

static void test_cpu_ising_physics(void)
{
    exact_moments xi, xp;
    exact_4x4(0, 2u, 0.4, 1.0, 0.1, &xi);
    exact_4x4(1, 3u, 0.9, 1.0, 0.05, &xp);
    for (int upd = 0; upd < 2; upd++) {
        bm_lattice_ising_desc d = base_ising();
        d.replicas = 2048u;
        d.nx = d.ny = 4u;
        d.n_sweeps = 4u;
        d.update = (bm_lattice_update)upd;
        double me, ee, mm, em;
        mc_moments mo;
        ising_mc(d, 0.4, 0.1, 0, 15, 60, &me, &ee, &mm, &em, &mo);
        CHECK(fabs(me - xi.e) < 3.0 * ee && fabs(mm - xi.m) < 3.0 * em,
              "ising 4x4 exact upd=%d E %.5f+-%.5f (%.5f) |m| %.5f+-%.5f (%.5f)",
              upd, me, ee, xi.e, mm, em, xi.m);
        CHECK(fabs(mo.m2 - xi.m2) < 3.0 * mo.em2 &&
                  fabs(mo.cv - xi.cv) < 3.0 * mo.ecv,
              "ising 4x4 exact upd=%d m^2 %.5f+-%.5f (%.5f) "
              "C %.5f+-%.5f (%.5f)",
              upd, mo.m2, mo.em2, xi.m2, mo.cv, mo.ecv, xi.cv);
        d.model = BM_LATTICE_POTTS;
        d.q = 3u;
        d.seed = 1520u;
        ising_mc(d, 0.9, 0.05, 0, 15, 60, &me, &ee, &mm, &em, &mo);
        CHECK(fabs(me - xp.e) < 3.0 * ee && fabs(mm - xp.m) < 3.0 * em,
              "potts3 4x4 exact upd=%d E %.5f+-%.5f (%.5f) |m| %.5f+-%.5f (%.5f)",
              upd, me, ee, xp.e, mm, em, xp.m);
        CHECK(fabs(mo.m2 - xp.m2) < 3.0 * mo.em2 &&
                  fabs(mo.cv - xp.cv) < 3.0 * mo.ecv,
              "potts3 4x4 exact upd=%d m^2 %.5f+-%.5f (%.5f) "
              "C %.5f+-%.5f (%.5f)",
              upd, mo.m2, mo.em2, xp.m2, mo.cv, mo.ecv, xp.cv);
    }

    {
        bm_lattice_ising_desc d = base_ising();
        d.replicas = 16u;
        d.nx = d.ny = 64u;
        d.n_sweeps = 10u;
        d.seed = 153u;
        double me, ee, mm, em;
        ising_mc(d, 0.5, 0.0, 1, 15, 40, &me, &ee, &mm, &em, NULL);
        const double u = onsager_u(0.5);
        const double ms = pow(1.0 - pow(sinh(1.0), -4.0), 0.125);
        CHECK(fabs(me - u) < 3.0 * ee + 2e-3 && fabs(mm - ms) < 3.0 * em + 3e-3,
              "onsager beta 0.5 E %.5f+-%.5f (%.5f) M %.5f (%.5f)", me, ee, u,
              mm, ms);
        // Above T_c = 2 / ln(1 + sqrt(2)) (beta_c = 0.4407) the energy
        // still follows Onsager and |m| drops to its finite-size level,
        // about sqrt(chi T / N) ~ 0.1 on 64^2 against 0.91 below T_c.
        ising_mc(d, 0.4, 0.0, 0, 15, 40, &me, &ee, &mm, &em, NULL);
        const double ud = onsager_u(0.4);
        CHECK(fabs(me - ud) < 3.0 * ee + 2e-3 && mm < 0.2,
              "onsager beta 0.4 E %.5f+-%.5f (%.5f) |m| %.5f", me, ee, ud, mm);
    }

    {
        bm_lattice_ising_desc d = base_ising();
        d.replicas = 8u;
        d.nx = d.ny = d.nz = 16u;
        d.n_sweeps = 4u;
        double me, ee, mm, em;
        ising_mc(d, 20.0, 0.0, 1, 1, 3, &me, &ee, &mm, &em, NULL);
        CHECK(fabs(me + 3.0) < 1e-12 && fabs(mm - 1.0) < 1e-12,
              "T->0 3D E %.6f |m| %.6f", me, mm);
        d.update = BM_LATTICE_HEATBATH;
        ising_mc(d, 0.0, 0.0, 1, 2, 8, &me, &ee, &mm, &em, NULL);
        CHECK(fabs(me) < 3.0 * ee + 1e-3 && mm < 0.02,
              "T->inf 3D E %.6f+-%.6f |m| %.6f", me, ee, mm);
    }

    // Bitwise invariance across thread counts and chain continuation.
    {
        bm_lattice_ising_desc d = base_ising();
        d.replicas = 6u;
        d.nx = 24u;
        d.ny = 18u;
        d.nz = 10u;
        d.n_sweeps = 6u;
        d.model = BM_LATTICE_POTTS;
        d.q = 5u;
        const size_t n = (size_t)6u * 24u * 18u * 10u;
        int8_t *a = (int8_t *)malloc(n), *b1 = (int8_t *)malloc(n);
        int8_t *b2 = (int8_t *)malloc(n), *mid = (int8_t *)malloc(n);
        float bt[6] = {0.3f, 0.6f, 0.9f, 1.2f, 0.0f, 2.0f};
        float fd[6] = {0.0f, 0.1f, -0.2f, 0.3f, 0.5f, 0.0f};
        uint64_t rng = 77ull;
        fill_discrete(a, n, BM_LATTICE_POTTS, 5u, &rng);
        for (int upd = 0; upd < 2; upd++) {
            d.update = (bm_lattice_update)upd;
            d.n_sweeps = 6u;
            d.sweep_offset = 0u;
            bm_lattice_params p1 = {1u, 0u}, p8 = {8u, 0u};
            CHECK(bm_cpu_lattice_ising_sweep_f32(&d, a, b1, bt, fd, NULL, &p1,
                                                 NULL) == BM_OK,
                  "potts t1");
            CHECK(bm_cpu_lattice_ising_sweep_f32(&d, a, b2, bt, fd, NULL, &p8,
                                                 NULL) == BM_OK,
                  "potts t8");
            CHECK(memcmp(b1, b2, n) == 0, "potts bitwise threads upd=%d", upd);
            d.n_sweeps = 3u;
            CHECK(bm_cpu_lattice_ising_sweep_f32(&d, a, mid, bt, fd, NULL, &p8,
                                                 NULL) == BM_OK,
                  "potts half 1");
            d.sweep_offset = 3u;
            CHECK(bm_cpu_lattice_ising_sweep_f32(&d, mid, b2, bt, fd, NULL, &p8,
                                                 NULL) == BM_OK,
                  "potts half 2");
            CHECK(memcmp(b1, b2, n) == 0, "potts chain continuation upd=%d",
                  upd);
        }
        free(a);
        free(b1);
        free(b2);
        free(mid);
    }
}

static void vec_mc(uint32_t nc, bm_lattice_update upd, uint32_t nor,
                   double beta, int therm, int meas, double *mE, double *eE,
                   double *max_defect)
{
    bm_lattice_heisenberg_desc d = base_vec();
    d.replicas = 64u;
    d.nx = 1024u;
    d.ny = 1u;
    d.n_comp = nc;
    d.n_sweeps = 10u;
    d.n_overrelax = nor;
    d.update = upd;
    d.metro_step = 1.0f;
    d.seed = 0x1155u + nc * 7u + (uint32_t)upd;
    const size_t R = d.replicas, N = d.nx, n = R * N * nc;
    float *a = (float *)malloc(n * 4u), *b = (float *)malloc(n * 4u);
    float *bt = (float *)malloc(R * 4u), *obs = (float *)malloc(R * 16u);
    double *acc = (double *)calloc(R, sizeof(double));
    uint64_t rng = 0x9E37ull + nc;
    fill_vec(a, R * N, nc, &rng);
    for (size_t r = 0u; r < R; r++) bt[r] = (float)beta;
    for (int c = 0; c < therm + meas; c++) {
        bm_status st = bm_cpu_lattice_heisenberg_sweep_f32(&d, a, b, bt, NULL,
                                                           obs, NULL, NULL);
        CHECK(st == BM_OK, "vec mc status %d", st);
        if (st != BM_OK) break;
        float *t = a;
        a = b;
        b = t;
        d.sweep_offset += d.n_sweeps;
        if (c >= therm) {
            for (size_t r = 0u; r < R; r++) acc[r] += (double)obs[4u * r] / meas;
        }
    }
    double worst = 0.0;
    for (size_t i = 0u; i < R * N; i++) {
        double s = 0.0;
        for (uint32_t k = 0u; k < nc; k++) s += (double)a[i * nc + k] * a[i * nc + k];
        if (!(fabs(sqrt(s) - 1.0) <= worst)) worst = fabs(sqrt(s) - 1.0);
    }
    *max_defect = worst;
    *mE = mean_sigma(acc, R, eE);
    free(a);
    free(b);
    free(bt);
    free(obs);
    free(acc);
}

static void test_cpu_on_physics(void)
{
    const double fisher = -(1.0 / tanh(1.0) - 1.0);
    const double xy = -0.5651591039924851 / 1.2660658777520082;
    const struct {
        uint32_t nc;
        bm_lattice_update upd;
        uint32_t nor;
        double exact;
    } runs[4] = {{3u, BM_LATTICE_HEATBATH, 2u, 0.0},
                 {3u, BM_LATTICE_METROPOLIS, 0u, 0.0},
                 {2u, BM_LATTICE_HEATBATH, 2u, 0.0},
                 {2u, BM_LATTICE_METROPOLIS, 0u, 0.0}};
    for (int i = 0; i < 4; i++) {
        const double ex = runs[i].nc == 3u ? fisher : xy;
        double me, ee, df;
        vec_mc(runs[i].nc, runs[i].upd, runs[i].nor, 1.0, 5, 30, &me, &ee, &df);
        CHECK(fabs(me - ex) < 3.0 * ee + 1e-4 && df < 1e-6,
              "O(%u) 1D upd=%d E %.6f+-%.6f exact %.6f norm %.2g", runs[i].nc,
              (int)runs[i].upd, me, ee, ex, df);
    }

    // Microcanonical overrelaxation conserves the energy.
    for (uint32_t nc = 2u; nc <= 3u; nc++) {
        bm_lattice_heisenberg_desc d = base_vec();
        d.replicas = 8u;
        d.nx = d.ny = d.nz = 12u;
        d.n_comp = nc;
        d.n_sweeps = 12u;
        d.n_overrelax = 0u;
        const size_t R = 8u, N = 1728u, n = R * N * nc;
        float *a = (float *)malloc(n * 4u), *b = (float *)malloc(n * 4u);
        float bt[8], fd[8], o0[32], o1[32];
        for (int r = 0; r < 8; r++) {
            bt[r] = 0.3f + 0.1f * (float)r;
            fd[r] = 0.05f * (float)r;
        }
        uint64_t rng = 5ull;
        fill_vec(a, R * N, nc, &rng);
        CHECK(bm_cpu_lattice_heisenberg_sweep_f32(&d, a, b, bt, fd, o0, NULL,
                                                  NULL) == BM_OK,
              "micro thermalize");
        d.update = BM_LATTICE_UPDATE_NONE;
        d.n_overrelax = 4u;
        d.n_sweeps = 4u;
        d.sweep_offset = 12u;
        CHECK(bm_cpu_lattice_heisenberg_sweep_f32(&d, b, a, bt, fd, o1, NULL,
                                                  NULL) == BM_OK,
              "micro overrelax");
        double worst = 0.0;
        for (int r = 0; r < 8; r++) {
            const double rel = fabs((double)o1[4 * r] - o0[4 * r]) / fabs((double)o0[4 * r]);
            if (!(rel <= worst)) worst = rel;
        }
        CHECK(worst < 1e-6 && memcmp(a, b, n * 4u) != 0,
              "O(%u) microcanonical |dE|/|E| %.3g", nc, worst);
        free(a);
        free(b);
    }

    // High-kappa O(2) heatbath: small-angle Gaussian and T -> 0 alignment
    // regimes must cool a hot start toward the ground state rather than
    // stalling from float32 cancellation in Best-Fisher.
    {
        bm_lattice_heisenberg_desc d = base_vec();
        d.replicas = 4u;
        d.nx = 16u;
        d.ny = 16u;
        d.nz = 1u;
        d.n_comp = 2u;
        d.n_sweeps = 64u;
        d.n_overrelax = 0u;
        d.update = BM_LATTICE_HEATBATH;
        const size_t R = 4u, N = 256u, n = R * N * 2u;
        float *a = (float *)malloc(n * 4u), *b = (float *)malloc(n * 4u);
        float bt[4] = {1.0e5f, 1.0e9f, 1.0e15f, 1.0e30f};
        float fd[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        float obs[16];
        uint64_t rng = 0x5151ull;
        fill_vec(a, R * N, 2u, &rng);
        CHECK(bm_cpu_lattice_heisenberg_sweep_f32(&d, a, b, bt, fd, obs, NULL,
                                                  NULL) == BM_OK,
              "O(2) high-kappa heatbath");
        for (int r = 0; r < 4; r++) {
            CHECK(obs[4 * r] < -2.99f && obs[4 * r + 1] > 0.999f,
                  "O(2) high-kappa r=%d E=%.6f |m|=%.6f", r, obs[4 * r],
                  obs[4 * r + 1]);
        }
        free(a);
        free(b);
    }

    // Bitwise invariance across thread counts.
    {
        bm_lattice_heisenberg_desc d = base_vec();
        d.replicas = 3u;
        d.nx = 20u;
        d.ny = 14u;
        d.nz = 6u;
        d.n_sweeps = 3u;
        d.n_overrelax = 2u;
        const size_t n = (size_t)3u * 20u * 14u * 6u * 3u;
        float *a = (float *)malloc(n * 4u), *b1 = (float *)malloc(n * 4u);
        float *b2 = (float *)malloc(n * 4u);
        float bt[3] = {0.5f, 1.5f, 4.0f}, fd[3] = {0.2f, 0.0f, 1.0f};
        uint64_t rng = 9ull;
        fill_vec(a, n / 3u, 3u, &rng);
        for (int upd = 0; upd < 2; upd++) {
            d.update = (bm_lattice_update)upd;
            bm_lattice_params p1 = {1u, 0u}, p8 = {8u, 0u};
            CHECK(bm_cpu_lattice_heisenberg_sweep_f32(&d, a, b1, bt, fd, NULL,
                                                      &p1, NULL) == BM_OK,
                  "vec t1");
            CHECK(bm_cpu_lattice_heisenberg_sweep_f32(&d, a, b2, bt, fd, NULL,
                                                      &p8, NULL) == BM_OK,
                  "vec t8");
            CHECK(memcmp(b1, b2, n * 4u) == 0, "vec bitwise threads upd=%d",
                  upd);
        }
        free(a);
        free(b1);
        free(b2);
    }
}

static void gauge_mc(int su3, uint32_t L, uint32_t R, double beta, int therm,
                     int meas, double *mP, double *eP, double *defect)
{
    bm_lattice_gauge_desc d = base_gauge();
    d.replicas = R;
    d.nx = d.ny = d.nz = d.nt = L;
    d.n_overrelax = 0u;
    d.seed = 0x157u + (uint64_t)su3;
    const size_t V = (size_t)L * L * L * L, nf = su3 ? 18u : 4u;
    const size_t links = (size_t)R * 4u * V;
    float *a = (float *)malloc(links * nf * 4u), *b = (float *)malloc(links * nf * 4u);
    float *bt = (float *)malloc(R * 4u), *obs = (float *)malloc(R * 16u);
    double *acc = (double *)calloc(R, sizeof(double));
    uint64_t rng = 11ull;
    fill_links(su3, a, links, 1, &rng);
    for (uint32_t r = 0u; r < R; r++) bt[r] = (float)beta;
    for (int c = 0; c < therm + meas; c++) {
        bm_status st = su3 ? bm_cpu_lattice_su3_sweep_f32(&d, a, b, bt, obs, NULL, NULL)
                           : bm_cpu_lattice_su2_sweep_f32(&d, a, b, bt, obs, NULL, NULL);
        CHECK(st == BM_OK, "gauge mc status %d", st);
        if (st != BM_OK) break;
        float *t = a;
        a = b;
        b = t;
        d.sweep_offset += d.n_sweeps;
        if (c >= therm) {
            for (uint32_t r = 0u; r < R; r++) acc[r] += (double)obs[4u * r] / meas;
        }
    }
    *defect = unit_defect(su3, a, links);
    *mP = mean_sigma(acc, R, eP);
    free(a);
    free(b);
    free(bt);
    free(obs);
    free(acc);
}

// Thermalized links for invariance and parity checks.
static float *thermal_links(int su3, const geo4 *g, uint32_t R, double beta,
                            uint32_t sweeps)
{
    bm_lattice_gauge_desc d = base_gauge();
    d.replicas = R;
    d.nx = g->n[0];
    d.ny = g->n[1];
    d.nz = g->n[2];
    d.nt = g->n[3];
    d.n_sweeps = sweeps;
    d.seed = 0x99u + (uint64_t)su3;
    const size_t nf = su3 ? 18u : 4u, n = (size_t)R * 4u * g->v * nf;
    float *a = (float *)malloc(n * 4u), *b = (float *)malloc(n * 4u);
    float *bt = (float *)malloc(R * 4u);
    for (uint32_t r = 0u; r < R; r++) bt[r] = (float)(beta + 0.05 * r);
    uint64_t rng = 3ull;
    fill_links(su3, a, (size_t)R * 4u * g->v, 0, &rng);
    bm_status st = su3 ? bm_cpu_lattice_su3_sweep_f32(&d, a, b, bt, NULL, NULL, NULL)
                       : bm_cpu_lattice_su2_sweep_f32(&d, a, b, bt, NULL, NULL, NULL);
    CHECK(st == BM_OK, "thermal links status %d", st);
    free(a);
    free(bt);
    return b;
}

static void test_cpu_gauge_physics(void)
{
    const double betas[2] = {0.2, 0.5};
    for (int i = 0; i < 2; i++) {
        double mp, ep, df;
        const double b = betas[i];
        gauge_mc(0, 6u, 16u, b, 4, 40, &mp, &ep, &df);
        const double sc2 = b / 4.0 - b * b * b / 96.0;
        CHECK(fabs(mp - sc2) < 3.0 * ep + 2e-4 && df < 1e-6,
              "SU(2) strong coupling beta %.1f P %.6f+-%.6f sc %.6f norm %.2g", b,
              mp, ep, sc2, df);
        gauge_mc(1, 4u, 16u, b, 4, 30, &mp, &ep, &df);
        const double sc3 = b / 18.0 + b * b / 216.0;
        CHECK(fabs(mp - sc3) < 3.0 * ep + 1e-4 && df < 1e-5,
              "SU(3) strong coupling beta %.1f P %.6f+-%.6f sc %.6f norm %.2g", b,
              mp, ep, sc3, df);
    }

    for (int su3 = 0; su3 < 2; su3++) {
        const geo4 g = mk_geo4(4u, 4u, 4u, 6u);
        const uint32_t R = 2u;
        const size_t nf = su3 ? 18u : 4u, n = (size_t)R * 4u * g.v * nf;
        float *cfg = thermal_links(su3, &g, R, su3 ? 5.6 : 2.2, 4u);
        CHECK(unit_defect(su3, cfg, (size_t)R * 4u * g.v) < (su3 ? 1e-5 : 1e-6),
              "SU(%d) heatbath unitarity", su3 ? 3 : 2);

        // Measure against the double reference.
        bm_lattice_measure_desc dm = base_measure(su3 ? BM_LATTICE_FIELD_SU3
                                                      : BM_LATTICE_FIELD_SU2);
        dm.replicas = R;
        dm.nt = 6u;
        dm.r_max = 3u;
        dm.t_max = 4u;
        const uint32_t cnt = bm_lattice_measure_count(&dm);
        float *o0 = (float *)malloc((size_t)R * cnt * 4u);
        float *o1 = (float *)malloc((size_t)R * cnt * 4u);
        double *ref = (double *)malloc(cnt * sizeof(double));
        bm_lattice_info info;
        CHECK(bm_cpu_lattice_measure_f32(&dm, cfg, NULL, o0, NULL, &info) == BM_OK,
              "gauge measure");
        double worst = 0.0;
        for (uint32_t r = 0u; r < R; r++) {
            ref_gauge_obs(su3, cfg + (size_t)r * 4u * g.v * nf, &g, 3u, 4u, ref);
            for (uint32_t k = 0u; k < cnt; k++) {
                const double e = fabs(ref[k] - o0[(size_t)r * cnt + k]);
                if (!(e <= worst)) worst = e;
            }
            CHECK(fabs(o0[(size_t)r * cnt + 8u] - o0[(size_t)r * cnt + 2u]) < 2e-6,
                  "W(1,1) == temporal plaquette");
        }
        CHECK(worst < 5e-6, "SU(%d) measure vs double reference %.3g",
              su3 ? 3 : 2, worst);
        CHECK(fabs(info.mean_energy - 0.5 * (o0[0] + o0[cnt])) < 1e-6,
              "gauge info mean energy");

        // Gauge invariance of plaquette, loops and smeared plaquette.
        bm_lattice_measure_desc ds = dm;
        ds.n_smear = 3u;
        ds.smear_rho = 0.1f;
        float *s0 = (float *)malloc((size_t)R * cnt * 4u);
        float *s1 = (float *)malloc((size_t)R * cnt * 4u);
        CHECK(bm_cpu_lattice_measure_f32(&ds, cfg, NULL, s0, NULL, NULL) == BM_OK,
              "smeared measure");
        float *gt = (float *)malloc(n * 4u);
        memcpy(gt, cfg, n * 4u);
        uint64_t rng = 21ull + (uint64_t)su3;
        gauge_transform(su3, gt, &g, R, &rng);
        CHECK(bm_cpu_lattice_measure_f32(&dm, gt, NULL, o1, NULL, NULL) == BM_OK,
              "transformed measure");
        CHECK(bm_cpu_lattice_measure_f32(&ds, gt, NULL, s1, NULL, NULL) == BM_OK,
              "transformed smeared measure");
        double dsmax = 0.0, dwmax = 0.0, dsm = 0.0;
        for (uint32_t r = 0u; r < R; r++) {
            const float *a0 = o0 + (size_t)r * cnt, *a1 = o1 + (size_t)r * cnt;
            const double rs = fabs((double)a1[0] - a0[0]) / (1.0 - a0[0]);
            if (!(rs <= dsmax)) dsmax = rs;
            for (uint32_t k = 1u; k < cnt; k++) {
                if (k == 7u) continue;
                const double e = fabs((double)a1[k] - a0[k]);
                if (!(e <= dwmax)) dwmax = e;
            }
            const float *b0 = s0 + (size_t)r * cnt, *b1 = s1 + (size_t)r * cnt;
            const double rm = fabs((double)b1[0] - b0[0]) / (1.0 - b0[0]);
            if (!(rm <= dsm)) dsm = rm;
            CHECK(b0[0] > a0[0], "smearing raises the plaquette");
            CHECK(fabs(b0[6] - a0[0]) < 1e-7, "smeared [6] = unsmeared P");
        }
        CHECK(dsmax < 1e-5 && dsm < 1e-5 && dwmax < 1e-5,
              "SU(%d) gauge invariance |dS|/|S| %.3g smeared %.3g loops %.3g",
              su3 ? 3 : 2, dsmax, dsm, dwmax);

        // Overrelaxation is microcanonical.
        bm_lattice_gauge_desc dg = base_gauge();
        dg.replicas = R;
        dg.nt = 6u;
        dg.update = BM_LATTICE_UPDATE_NONE;
        dg.n_overrelax = 2u;
        dg.n_sweeps = 2u;
        float *out = (float *)malloc(n * 4u), obs[8], bt[2] = {2.0f, 2.0f};
        CHECK((su3 ? bm_cpu_lattice_su3_sweep_f32(&dg, cfg, out, bt, obs, NULL, NULL)
                   : bm_cpu_lattice_su2_sweep_f32(&dg, cfg, out, bt, obs, NULL,
                                                  NULL)) == BM_OK,
              "overrelax sweep");
        const double dp = fmax(fabs((double)obs[0] - o0[0]),
                               fabs((double)obs[4] - o0[cnt]));
        CHECK(dp < 1e-6 && memcmp(out, cfg, n * 4u) != 0,
              "SU(%d) overrelaxation |dP| %.3g", su3 ? 3 : 2, dp);
        CHECK(unit_defect(su3, out, (size_t)R * 4u * g.v) < (su3 ? 1e-5 : 1e-6),
              "SU(%d) overrelaxation unitarity", su3 ? 3 : 2);

        // Cold links: every loop is 1 before and after smearing.
        fill_links(su3, gt, (size_t)R * 4u * g.v, 0, &rng);
        CHECK(bm_cpu_lattice_measure_f32(&ds, gt, NULL, s0, NULL, NULL) == BM_OK,
              "cold measure");
        double cold = 0.0;
        for (size_t k = 0u; k < (size_t)R * cnt; k++) {
            if (k % cnt == 5u) {
                cold = fmax(cold, fabs((double)s0[k]));
            } else {
                cold = fmax(cold, fabs((double)s0[k] - 1.0));
            }
        }
        CHECK(cold < 1e-6, "SU(%d) cold loops = 1 (%.3g)", su3 ? 3 : 2, cold);

        // Hot links: loops vanish.
        fill_links(su3, gt, (size_t)R * 4u * g.v, 1, &rng);
        CHECK(bm_cpu_lattice_measure_f32(&dm, gt, NULL, o1, NULL, NULL) == BM_OK,
              "hot measure");
        double hot = 0.0;
        double hot_l = 0.0;
        for (size_t k = 0u; k < (size_t)R * cnt; k++) {
            if (k % cnt == 4u || k % cnt == 5u) {
                hot_l = fmax(hot_l, fabs((double)o1[k]));
            } else {
                hot = fmax(hot, fabs((double)o1[k]));
            }
        }
        CHECK(hot < 0.1 && hot_l < 0.3, "SU(%d) hot loops ~ 0 (%.3g, L %.3g)",
              su3 ? 3 : 2, hot, hot_l);

        free(cfg);
        free(o0);
        free(o1);
        free(ref);
        free(s0);
        free(s1);
        free(gt);
        free(out);
    }
}

static void test_cpu_spin_measure(void)
{
    const bm_lattice_field fields[4] = {BM_LATTICE_FIELD_ISING,
                                        BM_LATTICE_FIELD_POTTS,
                                        BM_LATTICE_FIELD_XY,
                                        BM_LATTICE_FIELD_HEISENBERG};
    const uint32_t ext[3][3] = {{64u, 1u, 1u}, {16u, 12u, 1u}, {8u, 6u, 10u}};
    uint64_t rng = 31ull;
    for (int f = 0; f < 4; f++) {
        for (int e = 0; e < 3; e++) {
            bm_lattice_measure_desc d = base_measure(fields[f]);
            d.replicas = 3u;
            d.nx = ext[e][0];
            d.ny = ext[e][1];
            d.nz = ext[e][2];
            d.r_max = e == 2 ? 3u : 4u;
            d.coupling = 0.7f;
            if (fields[f] == BM_LATTICE_FIELD_POTTS) d.q = 5u;
            const uint32_t nc = fields[f] == BM_LATTICE_FIELD_XY           ? 2u
                                : fields[f] == BM_LATTICE_FIELD_HEISENBERG ? 3u
                                                                           : 1u;
            const size_t N = (size_t)d.nx * d.ny * d.nz;
            void *cfg;
            if (nc == 1u) {
                cfg = malloc(3u * N);
                fill_discrete((int8_t *)cfg, 3u * N,
                              fields[f] == BM_LATTICE_FIELD_ISING ? BM_LATTICE_ISING
                                                                  : BM_LATTICE_POTTS,
                              5u, &rng);
            } else {
                cfg = malloc(3u * N * nc * 4u);
                fill_vec((float *)cfg, 3u * N, nc, &rng);
            }
            const float field[3] = {0.0f, 0.4f, -1.1f};
            const uint32_t cnt = bm_lattice_measure_count(&d);
            float *o = (float *)malloc((size_t)3u * cnt * 4u);
            double ref[6 + BM_LATTICE_MAX_CORR + 1];
            bm_lattice_info info;
            CHECK(bm_cpu_lattice_measure_f32(&d, cfg, field, o, NULL, &info) ==
                      BM_OK,
                  "spin measure f=%d", f);
            double worst = 0.0, mo = 0.0;
            for (uint32_t r = 0u; r < 3u; r++) {
                ref_spin_obs(&d, cfg, field, r, ref);
                for (uint32_t k = 0u; k < cnt; k++) {
                    const double er = fabs(ref[k] - o[(size_t)r * cnt + k]);
                    if (!(er <= worst)) worst = er;
                }
                mo += o[(size_t)r * cnt + 4u] / 3.0;
            }
            CHECK(worst < 2e-6, "spin measure f=%d e=%d vs reference %.3g", f, e,
                  worst);
            CHECK(fabs(info.mean_order - mo) < 1e-6, "spin info order f=%d", f);
            free(o);
            free(cfg);
        }
    }
}

typedef struct cpu_tsan_arg {
    int tid;
    int fails;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *varg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)varg;
    bm_lattice_params p = {2u, 0u};
    uint64_t rng = 900ull + (uint64_t)a->tid;
    bm_lattice_ising_desc di = base_ising();
    di.replicas = 4u;
    di.nx = di.ny = 32u;
    di.seed = 40u + (uint64_t)a->tid;
    int8_t *s0 = (int8_t *)malloc(4096u), *s1 = (int8_t *)malloc(4096u);
    int8_t *s2 = (int8_t *)malloc(4096u);
    float bt[4] = {0.3f, 0.4f, 0.5f, 0.6f};
    fill_discrete(s0, 4096u, BM_LATTICE_ISING, 2u, &rng);
    bm_lattice_params p1 = {1u, 0u};
    for (int it = 0; it < 3; it++) {
        if (bm_cpu_lattice_ising_sweep_f32(&di, s0, s1, bt, NULL, NULL, &p, NULL) != BM_OK ||
            bm_cpu_lattice_ising_sweep_f32(&di, s0, s2, bt, NULL, NULL, &p1, NULL) != BM_OK ||
            memcmp(s1, s2, 4096u) != 0) {
            a->fails++;
        }
    }
    bm_lattice_gauge_desc dg = base_gauge();
    dg.replicas = 1u;
    const size_t nl = 4u * 256u;
    float *l0 = (float *)malloc(nl * 16u), *l1 = (float *)malloc(nl * 16u);
    float *l2 = (float *)malloc(nl * 16u);
    fill_links(0, l0, nl, 1, &rng);
    if (bm_cpu_lattice_su2_sweep_f32(&dg, l0, l1, bt, NULL, &p, NULL) != BM_OK ||
        bm_cpu_lattice_su2_sweep_f32(&dg, l0, l2, bt, NULL, &p1, NULL) != BM_OK ||
        memcmp(l1, l2, nl * 16u) != 0) {
        a->fails++;
    }
    bm_lattice_measure_desc dm = base_measure(BM_LATTICE_FIELD_SU2);
    dm.replicas = 1u;
    float mo[12];
    if (bm_cpu_lattice_measure_f32(&dm, l1, NULL, mo, &p, NULL) != BM_OK) {
        a->fails++;
    }
    free(s0);
    free(s1);
    free(s2);
    free(l0);
    free(l1);
    free(l2);
    return NULL;
}

static void test_cpu_tsan_4thread(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid = i;
        args[i].fails = 0;
        pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "cpu tsan worker %d fails=%d", i,
              args[i].fails);
    }
}

// ---------------------------------------------------------------------------
// Metal hardware suites (argv[1] == "hw")
// ---------------------------------------------------------------------------

static id<MTLBuffer> mk_shared(id<MTLDevice> dev, size_t bytes)
{
    const size_t sz = bytes > 0u ? bytes : 4u;
    id<MTLBuffer> b = [dev newBufferWithLength:sz
                                       options:MTLResourceStorageModeShared];
    CHECK(b != nil, "newBufferWithLength shared %zu", sz);
    return b;
}

static id<MTLBuffer> mk_private(id<MTLDevice> dev, size_t bytes)
{
    const size_t sz = bytes > 0u ? bytes : 4u;
    id<MTLBuffer> b = [dev newBufferWithLength:sz
                                       options:MTLResourceStorageModePrivate];
    CHECK(b != nil, "newBufferWithLength private %zu", sz);
    return b;
}

static id<MTLBuffer> mk_shared_off4(id<MTLDevice> dev, size_t payload)
{
    id<MTLBuffer> b = [dev newBufferWithLength:payload + 8u
                                       options:MTLResourceStorageModeShared];
    CHECK(b != nil, "newBufferWithLength off4 %zu", payload);
    if (b != nil) memset(b.contents, 0xA5, payload + 8u);
    return b;
}

static void check_canaries(id<MTLBuffer> b, size_t payload, const char *tag)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < 4u; i++) {
        CHECK(p[i] == 0xA5u, "leading canary %s[%zu]=0x%02x", tag, i, p[i]);
        CHECK(p[4u + payload + i] == 0xA5u, "trailing canary %s[%zu]=0x%02x",
              tag, i, p[4u + payload + i]);
    }
}

static void blit_copy(id<MTLCommandQueue> q, id<MTLBuffer> src,
                      id<MTLBuffer> dst, size_t bytes)
{
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:src
             sourceOffset:0u
                 toBuffer:dst
        destinationOffset:0u
                     size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
}

enum { OP_ISING = 0, OP_VEC = 1, OP_SU2 = 2, OP_SU3 = 3, OP_MEASURE = 4 };

typedef struct lat_case {
    int op;
    bm_lattice_ising_desc di;
    bm_lattice_heisenberg_desc dh;
    bm_lattice_gauge_desc dg;
    bm_lattice_measure_desc dm;
    uint32_t R;
    size_t in_bytes;
    size_t out_bytes;
    size_t obs_bytes;
    float *beta;
    float *field;
    void *host_in;
} lat_case;

static void case_free(lat_case *c)
{
    free(c->beta);
    free(c->field);
    free(c->host_in);
    memset(c, 0, sizeof *c);
}

static void case_alloc(lat_case *c, uint32_t R, int with_field, uint64_t *rng)
{
    c->R = R;
    c->beta = (float *)malloc(R * 4u);
    c->field = with_field ? (float *)malloc(R * 4u) : NULL;
    for (uint32_t r = 0u; r < R; r++) {
        if (c->op == OP_SU2) {
            c->beta[r] = (float)(1.6 + 1.2 * rng_u(rng));
        } else if (c->op == OP_SU3) {
            c->beta[r] = (float)(4.5 + 2.0 * rng_u(rng));
        } else {
            c->beta[r] = (float)(0.1 + 1.4 * rng_u(rng));
        }
        if (c->field != NULL) c->field[r] = (float)(0.6 * rng_u(rng) - 0.3);
    }
    c->host_in = malloc(c->in_bytes);
}

static lat_case mk_ising_case(uint32_t R, uint32_t nx, uint32_t ny,
                              uint32_t nz, bm_lattice_spin_model model,
                              uint32_t q, bm_lattice_update upd,
                              uint64_t *rng)
{
    lat_case c;
    memset(&c, 0, sizeof c);
    c.op = OP_ISING;
    c.di = base_ising();
    c.di.replicas = R;
    c.di.nx = nx;
    c.di.ny = ny;
    c.di.nz = nz;
    c.di.n_sweeps = 5u;
    c.di.model = model;
    c.di.q = q;
    c.di.update = upd;
    c.di.sweep_offset = 9u;
    const size_t n = (size_t)R * nx * ny * nz;
    c.in_bytes = c.out_bytes = n;
    c.obs_bytes = (size_t)R * 16u;
    case_alloc(&c, R, 1, rng);
    fill_discrete((int8_t *)c.host_in, n, model, q, rng);
    return c;
}

static lat_case mk_vec_case(uint32_t R, uint32_t nx, uint32_t ny, uint32_t nz,
                            uint32_t nc, bm_lattice_update upd, uint32_t nor,
                            uint64_t *rng)
{
    lat_case c;
    memset(&c, 0, sizeof c);
    c.op = OP_VEC;
    c.dh = base_vec();
    c.dh.replicas = R;
    c.dh.nx = nx;
    c.dh.ny = ny;
    c.dh.nz = nz;
    c.dh.n_comp = nc;
    c.dh.n_sweeps = 3u;
    c.dh.n_overrelax = nor;
    c.dh.update = upd;
    c.dh.metro_step = 0.7f;
    c.dh.sweep_offset = 4u;
    const size_t sites = (size_t)R * nx * ny * nz;
    c.in_bytes = c.out_bytes = sites * nc * 4u;
    c.obs_bytes = (size_t)R * 16u;
    case_alloc(&c, R, 1, rng);
    fill_vec((float *)c.host_in, sites, nc, rng);
    return c;
}

static lat_case mk_gauge_case(int su3, uint32_t R, uint32_t L, uint32_t Lt,
                              bm_lattice_update upd, uint32_t nor,
                              uint32_t sweeps, uint64_t *rng)
{
    lat_case c;
    memset(&c, 0, sizeof c);
    c.op = su3 ? OP_SU3 : OP_SU2;
    c.dg = base_gauge();
    c.dg.replicas = R;
    c.dg.nx = c.dg.ny = c.dg.nz = L;
    c.dg.nt = Lt;
    c.dg.update = upd;
    c.dg.n_overrelax = nor;
    c.dg.n_sweeps = sweeps;
    c.dg.sweep_offset = 2u;
    const size_t links = (size_t)R * 4u * L * L * L * Lt;
    c.in_bytes = c.out_bytes = links * (su3 ? 72u : 16u);
    c.obs_bytes = (size_t)R * 16u;
    case_alloc(&c, R, 0, rng);
    fill_links(su3, (float *)c.host_in, links, 1, rng);
    return c;
}

static lat_case mk_measure_case(bm_lattice_field f, uint32_t R, uint32_t n_smear,
                                uint32_t flags, uint64_t *rng)
{
    lat_case c;
    memset(&c, 0, sizeof c);
    c.op = OP_MEASURE;
    c.dm = base_measure(f);
    c.dm.replicas = R;
    const int gauge = f == BM_LATTICE_FIELD_SU2 || f == BM_LATTICE_FIELD_SU3;
    if (gauge) {
        c.dm.nx = 6u;
        c.dm.ny = 4u;
        c.dm.nz = 4u;
        c.dm.nt = 8u;
        c.dm.r_max = 3u;
        c.dm.t_max = 4u;
        c.dm.n_smear = n_smear;
        c.dm.smear_rho = n_smear > 0u ? 0.12f : 0.0f;
        c.dm.flags = flags;
    } else {
        c.dm.nx = 16u;
        c.dm.ny = 12u;
        c.dm.nz = 8u;
        c.dm.r_max = 4u;
        c.dm.coupling = 0.9f;
        c.dm.q = f == BM_LATTICE_FIELD_POTTS ? 6u : 0u;
    }
    const size_t sites = (size_t)R * c.dm.nx * c.dm.ny * c.dm.nz * c.dm.nt;
    if (gauge) {
        c.in_bytes = sites * 4u * (f == BM_LATTICE_FIELD_SU3 ? 72u : 16u);
    } else if (f == BM_LATTICE_FIELD_ISING || f == BM_LATTICE_FIELD_POTTS) {
        c.in_bytes = sites;
    } else {
        c.in_bytes = sites * (f == BM_LATTICE_FIELD_XY ? 8u : 12u);
    }
    c.obs_bytes = (size_t)R * bm_lattice_measure_count(&c.dm) * 4u;
    case_alloc(&c, R, !gauge, rng);
    if (gauge) {
        fill_links(f == BM_LATTICE_FIELD_SU3, (float *)c.host_in, sites * 4u, 1,
                   rng);
    } else if (f == BM_LATTICE_FIELD_ISING || f == BM_LATTICE_FIELD_POTTS) {
        fill_discrete((int8_t *)c.host_in, sites,
                      f == BM_LATTICE_FIELD_ISING ? BM_LATTICE_ISING
                                                  : BM_LATTICE_POTTS,
                      6u, rng);
    } else {
        fill_vec((float *)c.host_in, sites, f == BM_LATTICE_FIELD_XY ? 2u : 3u,
                 rng);
    }
    return c;
}

static bm_status case_cpu(const lat_case *c, const void *in, void *out,
                          float *obs, bm_lattice_info *info)
{
    switch (c->op) {
    case OP_ISING:
        return bm_cpu_lattice_ising_sweep_f32(&c->di, (const int8_t *)in,
                                              (int8_t *)out, c->beta, c->field,
                                              obs, NULL, info);
    case OP_VEC:
        return bm_cpu_lattice_heisenberg_sweep_f32(&c->dh, (const float *)in,
                                                   (float *)out, c->beta,
                                                   c->field, obs, NULL, info);
    case OP_SU2:
        return bm_cpu_lattice_su2_sweep_f32(&c->dg, (const float *)in,
                                            (float *)out, c->beta, obs, NULL,
                                            info);
    case OP_SU3:
        return bm_cpu_lattice_su3_sweep_f32(&c->dg, (const float *)in,
                                            (float *)out, c->beta, obs, NULL,
                                            info);
    default:
        return bm_cpu_lattice_measure_f32(&c->dm, in, c->field, obs, NULL, info);
    }
}

static bm_status case_sync(bm_gpu_lattice *g, const lat_case *c,
                           id<MTLBuffer> in, id<MTLBuffer> out,
                           id<MTLBuffer> obs, const bm_lattice_params *p,
                           bm_lattice_info *info)
{
    void *bi = (__bridge void *)in, *bo = (__bridge void *)out;
    void *bs = (__bridge void *)obs;
    switch (c->op) {
    case OP_ISING:
        return bm_gpu_lattice_ising_sweep_f32(g, &c->di, bi, bo, c->beta,
                                              c->field, bs, p, info);
    case OP_VEC:
        return bm_gpu_lattice_heisenberg_sweep_f32(g, &c->dh, bi, bo, c->beta,
                                                   c->field, bs, p, info);
    case OP_SU2:
        return bm_gpu_lattice_su2_sweep_f32(g, &c->dg, bi, bo, c->beta, bs, p,
                                            info);
    case OP_SU3:
        return bm_gpu_lattice_su3_sweep_f32(g, &c->dg, bi, bo, c->beta, bs, p,
                                            info);
    default:
        return bm_gpu_lattice_measure_f32(g, &c->dm, bi, c->field, bs, p, info);
    }
}

static bm_status case_encode(bm_gpu_lattice *g, id<MTLCommandBuffer> cb,
                             const lat_case *c, id<MTLBuffer> in, size_t ioff,
                             id<MTLBuffer> out, size_t ooff, id<MTLBuffer> obs,
                             size_t boff, id<MTLBuffer> sum, size_t soff)
{
    void *k = (__bridge void *)cb, *bi = (__bridge void *)in;
    void *bo = (__bridge void *)out, *bs = (__bridge void *)obs;
    void *sm = (__bridge void *)sum;
    switch (c->op) {
    case OP_ISING:
        return bm_gpu_lattice_ising_sweep_f32_encode(g, k, &c->di, bi, ioff, bo,
                                                     ooff, c->beta, c->field,
                                                     bs, boff, sm, soff, NULL);
    case OP_VEC:
        return bm_gpu_lattice_heisenberg_sweep_f32_encode(
            g, k, &c->dh, bi, ioff, bo, ooff, c->beta, c->field, bs, boff, sm,
            soff, NULL);
    case OP_SU2:
        return bm_gpu_lattice_su2_sweep_f32_encode(g, k, &c->dg, bi, ioff, bo,
                                                   ooff, c->beta, bs, boff, sm,
                                                   soff, NULL);
    case OP_SU3:
        return bm_gpu_lattice_su3_sweep_f32_encode(g, k, &c->dg, bi, ioff, bo,
                                                   ooff, c->beta, bs, boff, sm,
                                                   soff, NULL);
    default:
        return bm_gpu_lattice_measure_f32_encode(g, k, &c->dm, bi, ioff,
                                                 c->field, bs, boff, sm, soff,
                                                 NULL);
    }
}

// Compares out and obs against the CPU reference: discrete spins bitwise,
// continuous fields rel_l2 < 1e-5, observables absolute < 2e-5.
static int case_compare(const lat_case *c, const void *out_ref,
                        const float *obs_ref, const void *out, const float *obs,
                        double *rl_out, double *ob_out)
{
    double rl = 0.0;
    int ok = 1;
    if (c->op == OP_ISING) {
        ok = memcmp(out_ref, out, c->out_bytes) == 0;
    } else if (c->op != OP_MEASURE) {
        rl = rel_l2_ff((const float *)out, (const float *)out_ref,
                       c->out_bytes / 4u);
        ok = rl < 1e-5;
    }
    const double ob = max_abs_ff(obs, obs_ref, c->obs_bytes / 4u);
    if (rl_out) *rl_out = rl;
    if (ob_out) *ob_out = ob;
    return ok && ob < 2e-5;
}

static const char *op_name(int op)
{
    static const char *const names[5] = {"ising", "vec", "su2", "su3",
                                         "measure"};
    return names[op];
}

static void run_case_parity(id<MTLDevice> dev, bm_gpu_lattice *const *ctxs,
                            const char *const *names, int nctx, lat_case *c,
                            const char *tag)
{
    void *out_ref = malloc(c->out_bytes > 0u ? c->out_bytes : 4u);
    float *obs_ref = (float *)malloc(c->obs_bytes);
    bm_lattice_info iref;
    CHECK(case_cpu(c, c->host_in, out_ref, obs_ref, &iref) == BM_OK,
          "%s cpu reference", tag);
    id<MTLBuffer> in = mk_shared(dev, c->in_bytes);
    id<MTLBuffer> out = mk_shared(dev, c->out_bytes);
    id<MTLBuffer> obs = mk_shared(dev, c->obs_bytes);
    memcpy(in.contents, c->host_in, c->in_bytes);
    for (int k = 0; k < nctx; k++) {
        memset(out.contents, 0x7F, c->out_bytes > 0u ? c->out_bytes : 4u);
        memset(obs.contents, 0x7F, c->obs_bytes);
        bm_lattice_info info;
        const bm_status st = case_sync(ctxs[k], c, in,
                                       c->op == OP_MEASURE ? nil : out, obs,
                                       NULL, &info);
        double rl = 0.0, ob = 0.0;
        const int ok = st == BM_OK &&
                       case_compare(c, out_ref, obs_ref, out.contents,
                                    (const float *)obs.contents, &rl, &ob);
        CHECK(ok, "%s %s %s parity st=%d rel_l2=%.3g obs=%.3g", tag, op_name(c->op),
              names[k], st, rl, ob);
        CHECK(fabs(info.mean_energy - iref.mean_energy) <
                      1e-5 * fmax(1.0, fabs(iref.mean_energy)) &&
                  fabs(info.mean_order - iref.mean_order) < 1e-5,
              "%s %s %s info E %.7f/%.7f M %.7f/%.7f", tag, op_name(c->op),
              names[k], info.mean_energy, iref.mean_energy, info.mean_order,
              iref.mean_order);
        // info == NULL path.
        const bm_status s2 = case_sync(ctxs[k], c, in,
                                       c->op == OP_MEASURE ? nil : out, obs,
                                       NULL, NULL);
        CHECK(s2 == BM_OK &&
                  case_compare(c, out_ref, obs_ref, out.contents,
                               (const float *)obs.contents, NULL, NULL),
              "%s %s %s info=NULL parity", tag, op_name(c->op), names[k]);
    }
    free(out_ref);
    free(obs_ref);
}

static void test_hw_parity(id<MTLDevice> dev, bm_gpu_lattice *g_gpu,
                           bm_gpu_lattice *g_cpu, bm_gpu_lattice *g_het,
                           bm_gpu_lattice *g_auto)
{
    bm_gpu_lattice *ctxs[4] = {g_gpu, g_cpu, g_het, g_auto};
    const char *names[4] = {"GPU", "CPU", "HETERO", "AUTO"};
    uint64_t rng = 151ull;
    lat_case cs[25];
    int n = 0;
    cs[n++] = mk_ising_case(64u, 32u, 32u, 1u, BM_LATTICE_ISING, 2u,
                            BM_LATTICE_METROPOLIS, &rng);
    cs[n++] = mk_ising_case(16u, 16u, 16u, 16u, BM_LATTICE_ISING, 2u,
                            BM_LATTICE_HEATBATH, &rng);
    cs[n++] = mk_ising_case(64u, 256u, 1u, 1u, BM_LATTICE_ISING, 2u,
                            BM_LATTICE_METROPOLIS, &rng);
    cs[n++] = mk_ising_case(32u, 24u, 20u, 1u, BM_LATTICE_POTTS, 3u,
                            BM_LATTICE_METROPOLIS, &rng);
    cs[n++] = mk_ising_case(32u, 8u, 8u, 8u, BM_LATTICE_POTTS, 7u,
                            BM_LATTICE_HEATBATH, &rng);
    cs[n++] = mk_ising_case(64u, 8u, 8u, 1u, BM_LATTICE_POTTS, 64u,
                            BM_LATTICE_HEATBATH, &rng);
    cs[n++] = mk_vec_case(32u, 12u, 12u, 12u, 3u, BM_LATTICE_HEATBATH, 2u, &rng);
    cs[n++] = mk_vec_case(32u, 32u, 32u, 1u, 3u, BM_LATTICE_METROPOLIS, 1u, &rng);
    cs[n++] = mk_vec_case(32u, 32u, 32u, 1u, 2u, BM_LATTICE_HEATBATH, 1u, &rng);
    cs[n++] = mk_vec_case(16u, 16u, 16u, 1u, 2u, BM_LATTICE_HEATBATH, 0u, &rng);
    for (uint32_t r = 0u; r < 16u; r++) {
        static const float hbeta[4] = {1.0e5f, 1.0e9f, 1.0e15f, 1.0e30f};
        cs[n - 1].beta[r] = hbeta[r & 3u];
        cs[n - 1].field[r] = 1.0f;
    }
    cs[n++] = mk_vec_case(64u, 512u, 1u, 1u, 2u, BM_LATTICE_METROPOLIS, 0u, &rng);
    cs[n++] = mk_vec_case(16u, 8u, 8u, 8u, 3u, BM_LATTICE_UPDATE_NONE, 3u, &rng);
    cs[n++] = mk_gauge_case(0, 8u, 4u, 4u, BM_LATTICE_HEATBATH, 1u, 2u, &rng);
    cs[n++] = mk_gauge_case(0, 4u, 6u, 4u, BM_LATTICE_HEATBATH, 2u, 1u, &rng);
    cs[n++] = mk_gauge_case(1, 4u, 4u, 4u, BM_LATTICE_HEATBATH, 1u, 1u, &rng);
    cs[n++] = mk_gauge_case(1, 4u, 4u, 2u, BM_LATTICE_UPDATE_NONE, 2u, 1u, &rng);
    cs[n++] = mk_measure_case(BM_LATTICE_FIELD_ISING, 8u, 0u, 0u, &rng);
    cs[n++] = mk_measure_case(BM_LATTICE_FIELD_POTTS, 8u, 0u, 0u, &rng);
    cs[n++] = mk_measure_case(BM_LATTICE_FIELD_XY, 8u, 0u, 0u, &rng);
    cs[n++] = mk_measure_case(BM_LATTICE_FIELD_HEISENBERG, 8u, 0u, 0u, &rng);
    cs[n++] = mk_measure_case(BM_LATTICE_FIELD_SU2, 4u, 0u, 0u, &rng);
    cs[n++] = mk_measure_case(BM_LATTICE_FIELD_SU2, 4u, 3u, 0u, &rng);
    cs[n++] = mk_measure_case(BM_LATTICE_FIELD_SU3, 4u, 2u,
                              BM_LATTICE_SMEAR_SPATIAL, &rng);
    cs[n++] = mk_measure_case(BM_LATTICE_FIELD_SU3, 2u, 0u, 0u, &rng);
    for (int i = 0; i < n; i++) {
        char tag[32];
        snprintf(tag, sizeof tag, "case%d", i);
        run_case_parity(dev, ctxs, names, 4, &cs[i], tag);
    }

    // Fixed HETERO splits actually place replicas on the GPU.
    const float splits[3] = {0.01f, 0.5f, 0.99f};
    for (int s = 0; s < 3; s++) {
        CHECK(bm_gpu_lattice_set_split(g_het, splits[s]) == BM_OK, "set split");
        bm_gpu_lattice *one[1] = {g_het};
        const char *nm[1] = {"HETERO-fixed"};
        for (int i = 0; i < n; i++) {
            if (cs[i].R < 16u) continue;
            char tag[48];
            snprintf(tag, sizeof tag, "split%.2f case%d", (double)splits[s], i);
            run_case_parity(dev, one, nm, 1, &cs[i], tag);
        }
        id<MTLBuffer> in = mk_shared(dev, cs[0].in_bytes);
        id<MTLBuffer> out = mk_shared(dev, cs[0].out_bytes);
        memcpy(in.contents, cs[0].host_in, cs[0].in_bytes);
        bm_lattice_info info;
        CHECK(case_sync(g_het, &cs[0], in, out, nil, NULL, &info) == BM_OK &&
                  info.gpu_ns > 0.0,
              "split %.2f used the GPU (gpu_ns %.0f)", (double)splits[s],
              info.gpu_ns);
    }
    CHECK(bm_gpu_lattice_set_split(g_het, 0.0f) == BM_OK, "adaptive split");
    for (int i = 0; i < n; i++) case_free(&cs[i]);
}

static void test_hw_gauge_physics(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                  bm_gpu_lattice *g_gpu)
{
    for (int su3 = 0; su3 < 2; su3++) {
        const geo4 g = mk_geo4(6u, 4u, 4u, 8u);
        const uint32_t R = 4u;
        const size_t nf = su3 ? 18u : 4u, links = (size_t)R * 4u * g.v;
        const size_t bytes = links * nf * 4u;
        float *cfg = thermal_links(su3, &g, R, su3 ? 5.6 : 2.2, 3u);
        id<MTLBuffer> a = mk_shared(dev, bytes), b = mk_shared(dev, bytes);
        memcpy(a.contents, cfg, bytes);

        // Several GPU heatbath sweeps keep links unitary.
        bm_lattice_gauge_desc d = base_gauge();
        d.replicas = R;
        d.nx = 6u;
        d.nt = 8u;
        d.n_sweeps = 4u;
        d.n_overrelax = 2u;
        d.sweep_offset = 100u;
        float bt[4] = {2.3f, 2.4f, 2.5f, 2.6f};
        if (su3) {
            for (int r = 0; r < 4; r++) bt[r] += 3.5f;
        }
        CHECK((su3 ? bm_gpu_lattice_su3_sweep_f32(g_gpu, &d, (__bridge void *)a,
                                                  (__bridge void *)b, bt, NULL,
                                                  NULL, NULL)
                   : bm_gpu_lattice_su2_sweep_f32(g_gpu, &d, (__bridge void *)a,
                                                  (__bridge void *)b, bt, NULL,
                                                  NULL, NULL)) == BM_OK,
              "gpu gauge sweep");
        const double ud = unit_defect(su3, (const float *)b.contents, links);
        CHECK(ud < (su3 ? 1e-5 : 1e-6), "GPU SU(%d) unitarity %.3g",
              su3 ? 3 : 2, ud);

        // Overrelaxation on the device is microcanonical.
        bm_lattice_measure_desc dm = base_measure(su3 ? BM_LATTICE_FIELD_SU3
                                                      : BM_LATTICE_FIELD_SU2);
        dm.replicas = R;
        dm.nx = 6u;
        dm.nt = 8u;
        dm.r_max = 3u;
        dm.t_max = 4u;
        const uint32_t cnt = bm_lattice_measure_count(&dm);
        id<MTLBuffer> m0 = mk_shared(dev, (size_t)R * cnt * 4u);
        id<MTLBuffer> m1 = mk_shared(dev, (size_t)R * cnt * 4u);
        id<MTLBuffer> so = mk_shared(dev, (size_t)R * 16u);
        CHECK(bm_gpu_lattice_measure_f32(g_gpu, &dm, (__bridge void *)b, NULL,
                                         (__bridge void *)m0, NULL,
                                         NULL) == BM_OK,
              "gpu measure");
        d.update = BM_LATTICE_UPDATE_NONE;
        d.n_sweeps = 2u;
        CHECK((su3 ? bm_gpu_lattice_su3_sweep_f32(g_gpu, &d, (__bridge void *)b,
                                                  (__bridge void *)a, bt,
                                                  (__bridge void *)so, NULL, NULL)
                   : bm_gpu_lattice_su2_sweep_f32(g_gpu, &d, (__bridge void *)b,
                                                  (__bridge void *)a, bt,
                                                  (__bridge void *)so, NULL,
                                                  NULL)) == BM_OK,
              "gpu overrelax");
        double dp = 0.0;
        const float *p0 = (const float *)m0.contents, *p1 = (const float *)so.contents;
        for (uint32_t r = 0u; r < R; r++) {
            dp = fmax(dp, fabs((double)p1[4u * r] - p0[(size_t)r * cnt]));
        }
        CHECK(dp < 1e-6, "GPU SU(%d) overrelaxation |dP| %.3g", su3 ? 3 : 2, dp);

        // Gauge invariance of plaquette, loops and smeared plaquette on the GPU.
        bm_lattice_measure_desc ds = dm;
        ds.n_smear = 2u;
        ds.smear_rho = 0.1f;
        id<MTLBuffer> s0 = mk_shared(dev, (size_t)R * cnt * 4u);
        id<MTLBuffer> s1 = mk_shared(dev, (size_t)R * cnt * 4u);
        CHECK(bm_gpu_lattice_measure_f32(g_gpu, &ds, (__bridge void *)b, NULL,
                                         (__bridge void *)s0, NULL,
                                         NULL) == BM_OK,
              "gpu smeared measure");
        memcpy(a.contents, b.contents, bytes);
        uint64_t rng = 61ull + (uint64_t)su3;
        gauge_transform(su3, (float *)a.contents, &g, R, &rng);
        CHECK(bm_gpu_lattice_measure_f32(g_gpu, &dm, (__bridge void *)a, NULL,
                                         (__bridge void *)m1, NULL,
                                         NULL) == BM_OK,
              "gpu transformed measure");
        CHECK(bm_gpu_lattice_measure_f32(g_gpu, &ds, (__bridge void *)a, NULL,
                                         (__bridge void *)s1, NULL,
                                         NULL) == BM_OK,
              "gpu transformed smeared measure");
        double ds_max = 0.0, dl = 0.0, dsm = 0.0;
        const float *a0 = (const float *)m0.contents, *a1 = (const float *)m1.contents;
        const float *b0 = (const float *)s0.contents, *b1 = (const float *)s1.contents;
        for (uint32_t r = 0u; r < R; r++) {
            const size_t o = (size_t)r * cnt;
            ds_max = fmax(ds_max, fabs((double)a1[o] - a0[o]) / (1.0 - a0[o]));
            dsm = fmax(dsm, fabs((double)b1[o] - b0[o]) / (1.0 - b0[o]));
            for (uint32_t k = 1u; k < cnt; k++) {
                if (k != 7u) dl = fmax(dl, fabs((double)a1[o + k] - a0[o + k]));
            }
        }
        CHECK(ds_max < 1e-5 && dsm < 1e-5 && dl < 1e-5,
              "GPU SU(%d) gauge invariance %.3g smeared %.3g loops %.3g",
              su3 ? 3 : 2, ds_max, dsm, dl);

        // Cold links through private buffers: every loop is exactly 1.
        fill_links(su3, (float *)a.contents, links, 0, &rng);
        id<MTLBuffer> pa = mk_private(dev, bytes);
        blit_copy(q, a, pa, bytes);
        CHECK(bm_gpu_lattice_measure_f32(g_gpu, &ds, (__bridge void *)pa, NULL,
                                         (__bridge void *)s0, NULL,
                                         NULL) == BM_OK,
              "gpu cold measure");
        double cold = 0.0;
        for (size_t k = 0u; k < (size_t)R * cnt; k++) {
            cold = fmax(cold, fabs((double)b0[k] - (k % cnt == 5u ? 0.0 : 1.0)));
        }
        CHECK(cold < 1e-6, "GPU SU(%d) cold loops = 1 (%.3g)", su3 ? 3 : 2, cold);
        free(cfg);
    }
}

static void test_hw_status_priority(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                    bm_gpu_lattice *g_gpu, bm_gpu_lattice *g_het)
{
    uint64_t rng = 7ull;
    lat_case c = mk_ising_case(8u, 16u, 16u, 1u, BM_LATTICE_ISING, 2u,
                               BM_LATTICE_METROPOLIS, &rng);
    id<MTLBuffer> in = mk_shared(dev, c.in_bytes), out = mk_shared(dev, c.out_bytes);
    id<MTLBuffer> obs = mk_shared(dev, c.obs_bytes), sb = mk_shared(dev, 16u);
    memcpy(in.contents, c.host_in, c.in_bytes);
    int8_t *sp = (int8_t *)in.contents;
    sp[100] = 0;
    bm_gpu_lattice *ctx2[2] = {g_gpu, g_het};
    for (int k = 0; k < 2; k++) {
        bm_lattice_info info;
        CHECK(case_sync(ctx2[k], &c, in, out, obs, NULL, &info) == BM_ERR_RANGE,
              "ising RANGE ctx %d info", k);
        CHECK(case_sync(ctx2[k], &c, in, out, obs, NULL, NULL) == BM_ERR_RANGE,
              "ising RANGE ctx %d no info", k);
    }
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(case_encode(g_gpu, cb, &c, in, 0u, out, 0u, obs, 0u, sb, 0u) == BM_OK,
          "encode RANGE");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(((const float *)sb.contents)[3] == 2.0f, "encode RANGE summary %.1f",
          (double)((const float *)sb.contents)[3]);
    c.beta[3] = NAN;
    for (int k = 0; k < 2; k++) {
        CHECK(case_sync(ctx2[k], &c, in, out, obs, NULL, NULL) == BM_ERR_NONFINITE,
              "NaN beta outranks RANGE ctx %d", k);
    }
    cb = [q commandBuffer];
    CHECK(case_encode(g_gpu, cb, &c, in, 0u, out, 0u, obs, 0u, sb, 0u) ==
              BM_ERR_NONFINITE,
          "encode NaN beta rejected on the host");
    c.beta[3] = 0.5f;
    c.beta[2] = -1.0f;
    sp[100] = 1;
    CHECK(case_sync(g_gpu, &c, in, out, obs, NULL, NULL) == BM_ERR_RANGE,
          "beta < 0 RANGE");
    case_free(&c);

    // Device-detected NONFINITE outranks device-detected RANGE.
    c = mk_gauge_case(1, 2u, 4u, 4u, BM_LATTICE_HEATBATH, 1u, 1u, &rng);
    in = mk_shared(dev, c.in_bytes);
    out = mk_shared(dev, c.out_bytes);
    memcpy(in.contents, c.host_in, c.in_bytes);
    float *lp = (float *)in.contents;
    lp[18u * 40u + 3u] += 0.05f;
    for (int k = 0; k < 2; k++) {
        CHECK(case_sync(ctx2[k], &c, in, out, nil, NULL, NULL) == BM_ERR_RANGE,
              "su3 unitarity RANGE ctx %d", k);
    }
    lp[18u * 900u + 11u] = NAN;
    for (int k = 0; k < 2; k++) {
        bm_lattice_info info;
        CHECK(case_sync(ctx2[k], &c, in, out, nil, NULL, &info) == BM_ERR_NONFINITE,
              "su3 NaN outranks RANGE ctx %d", k);
    }
    cb = [q commandBuffer];
    CHECK(case_encode(g_gpu, cb, &c, in, 0u, out, 0u, nil, 0u, sb, 0u) == BM_OK,
          "encode su3 bad links");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(((const float *)sb.contents)[3] == 1.0f, "encode NONFINITE summary %.1f",
          (double)((const float *)sb.contents)[3]);
    case_free(&c);

    c = mk_measure_case(BM_LATTICE_FIELD_HEISENBERG, 4u, 0u, 0u, &rng);
    in = mk_shared(dev, c.in_bytes);
    obs = mk_shared(dev, c.obs_bytes);
    memcpy(in.contents, c.host_in, c.in_bytes);
    ((float *)in.contents)[333] = INFINITY;
    CHECK(case_sync(g_gpu, &c, in, nil, obs, NULL, NULL) == BM_ERR_NONFINITE,
          "measure inf spin");
    case_free(&c);
}

static void test_hw_scaled_summaries(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                     bm_gpu_lattice *g_gpu, bm_gpu_lattice *g_het)
{
    const float js[2] = {1.0e38f, 1.0e-35f};
    for (int t = 0; t < 2; t++) {
        bm_lattice_ising_desc d = base_ising();
        d.replicas = 64u;
        d.nx = d.ny = 16u;
        d.update = BM_LATTICE_METROPOLIS;
        d.coupling = js[t];
        const size_t n = 64u * 256u;
        id<MTLBuffer> in = mk_shared(dev, n), out = mk_shared(dev, n);
        id<MTLBuffer> obs = mk_shared(dev, 64u * 16u), sb = mk_shared(dev, 16u);
        memset(in.contents, 1, n);
        float bt[64];
        for (int r = 0; r < 64; r++) bt[r] = t == 0 ? 1.0f : 0.0f;
        bm_lattice_info ic, ig, ih;
        int8_t *oc = (int8_t *)malloc(n);
        float oo[256];
        CHECK(bm_cpu_lattice_ising_sweep_f32(&d, (const int8_t *)in.contents, oc,
                                             bt, NULL, oo, NULL, &ic) == BM_OK,
              "scaled cpu J=%g", (double)js[t]);
        CHECK(bm_gpu_lattice_ising_sweep_f32(g_gpu, &d, (__bridge void *)in,
                                             (__bridge void *)out, bt, NULL,
                                             (__bridge void *)obs, NULL,
                                             &ig) == BM_OK,
              "scaled gpu J=%g", (double)js[t]);
        CHECK(bm_gpu_lattice_ising_sweep_f32(g_het, &d, (__bridge void *)in,
                                             (__bridge void *)out, bt, NULL,
                                             (__bridge void *)obs, NULL,
                                             &ih) == BM_OK,
              "scaled hetero J=%g", (double)js[t]);
        const double ref = ic.mean_energy;
        CHECK(isfinite(ig.mean_energy) &&
                  fabs(ig.mean_energy - ref) <= 1e-6 * fabs(ref) &&
                  fabs(ih.mean_energy - ref) <= 1e-6 * fabs(ref),
              "scaled info J=%g cpu %.9g gpu %.9g het %.9g", (double)js[t], ref,
              ig.mean_energy, ih.mean_energy);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_lattice_ising_sweep_f32_encode(
                  g_gpu, (__bridge void *)cb, &d, (__bridge void *)in, 0u,
                  (__bridge void *)out, 0u, bt, NULL, (__bridge void *)obs, 0u,
                  (__bridge void *)sb, 0u, NULL) == BM_OK,
              "scaled encode");
        [cb commit];
        [cb waitUntilCompleted];
        const float *s = (const float *)sb.contents;
        CHECK(s[3] == 0.0f && isfinite(s[0]) &&
                  fabs((double)s[0] - ref) <= 1e-6 * fabs(ref) &&
                  fabs((double)s[1] - ic.mean_order) <= 1e-6,
              "scaled summary J=%g [0]=%.9g ref %.9g [1]=%.9g [3]=%.1f",
              (double)js[t], (double)s[0], ref, (double)s[1], (double)s[3]);
        free(oc);
    }

    // Beyond FLT_MAX: RANGE on every path, including the encode summary.
    bm_lattice_ising_desc d = base_ising();
    d.replicas = 8u;
    d.update = BM_LATTICE_HEATBATH;
    d.coupling = 3.0e38f;
    id<MTLBuffer> in = mk_shared(dev, 512u), out = mk_shared(dev, 512u);
    id<MTLBuffer> sb = mk_shared(dev, 16u);
    memset(in.contents, 1, 512u);
    float bt[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    id<MTLBuffer> ob = mk_shared(dev, 8u * 16u);
    bm_lattice_info info;
    CHECK(bm_gpu_lattice_ising_sweep_f32(g_gpu, &d, (__bridge void *)in,
                                         (__bridge void *)out, bt, NULL,
                                         (__bridge void *)ob, NULL,
                                         NULL) == BM_ERR_RANGE,
          "gpu energy beyond FLT_MAX (obs)");
    CHECK(bm_gpu_lattice_ising_sweep_f32(g_gpu, &d, (__bridge void *)in,
                                         (__bridge void *)out, bt, NULL, NULL,
                                         NULL, &info) == BM_ERR_RANGE,
          "gpu energy beyond FLT_MAX (info)");
    CHECK(bm_gpu_lattice_ising_sweep_f32(g_het, &d, (__bridge void *)in,
                                         (__bridge void *)out, bt, NULL,
                                         (__bridge void *)ob, NULL,
                                         &info) == BM_ERR_RANGE,
          "hetero energy beyond FLT_MAX");
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_lattice_ising_sweep_f32_encode(
              g_gpu, (__bridge void *)cb, &d, (__bridge void *)in, 0u,
              (__bridge void *)out, 0u, bt, NULL, NULL, 0u,
              (__bridge void *)sb, 0u, NULL) == BM_OK,
          "encode beyond FLT_MAX");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(((const float *)sb.contents)[3] == 2.0f, "summary beyond FLT_MAX %.1f",
          (double)((const float *)sb.contents)[3]);
}

static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                   bm_gpu_lattice *g_gpu, bm_gpu_lattice *g_cpu,
                                   bm_gpu_lattice *g_het, bm_gpu_lattice *g_auto)
{
    uint64_t rng = 99ull;
    lat_case cs[5];
    cs[0] = mk_ising_case(2u, 2u, 1u, 1u, BM_LATTICE_ISING, 2u,
                          BM_LATTICE_METROPOLIS, &rng);
    cs[1] = mk_vec_case(2u, 2u, 1u, 1u, 3u, BM_LATTICE_HEATBATH, 1u, &rng);
    cs[2] = mk_gauge_case(0, 1u, 2u, 2u, BM_LATTICE_HEATBATH, 1u, 1u, &rng);
    cs[3] = mk_gauge_case(1, 1u, 2u, 2u, BM_LATTICE_HEATBATH, 1u, 1u, &rng);
    cs[4] = mk_measure_case(BM_LATTICE_FIELD_SU3, 1u, 1u, 0u, &rng);
    for (int i = 0; i < 5; i++) {
        lat_case *c = &cs[i];
        const int nslots = c->op == OP_MEASURE ? 2 : 3;
        const size_t sz[3] = {c->in_bytes, c->op == OP_MEASURE ? c->obs_bytes : c->out_bytes,
                              c->obs_bytes};
        id<MTLBuffer> sh[3], pr[3];
        for (int s = 0; s < nslots; s++) {
            sh[s] = mk_shared(dev, sz[s]);
            pr[s] = mk_private(dev, sz[s]);
        }
        memcpy(sh[0].contents, c->host_in, c->in_bytes);
        blit_copy(q, sh[0], pr[0], c->in_bytes);
        for (int slot = 0; slot < nslots; slot++) {
            id<MTLBuffer> b[3];
            for (int s = 0; s < nslots; s++) b[s] = s == slot ? pr[s] : sh[s];
            id<MTLBuffer> bin = b[0];
            id<MTLBuffer> bout = c->op == OP_MEASURE ? nil : b[1];
            id<MTLBuffer> bobs = c->op == OP_MEASURE ? b[1] : b[2];
            CHECK(case_sync(g_cpu, c, bin, bout, bobs, NULL, NULL) == BM_ERR_ARG,
                  "private %s CPU slot %d", op_name(c->op), slot);
            CHECK(case_sync(g_het, c, bin, bout, bobs, NULL, NULL) == BM_ERR_ARG,
                  "private %s HETERO slot %d", op_name(c->op), slot);
        }
        void *out_ref = malloc(c->out_bytes > 0u ? c->out_bytes : 4u);
        float *obs_ref = (float *)malloc(c->obs_bytes);
        CHECK(case_cpu(c, c->host_in, out_ref, obs_ref, NULL) == BM_OK,
              "private reference");
        bm_gpu_lattice *two[2] = {g_gpu, g_auto};
        for (int k = 0; k < 2; k++) {
            id<MTLBuffer> bout = c->op == OP_MEASURE ? nil : pr[1];
            id<MTLBuffer> bobs = c->op == OP_MEASURE ? pr[1] : pr[2];
            CHECK(case_sync(two[k], c, pr[0], bout, bobs, NULL, NULL) == BM_OK,
                  "private %s all slots ctx %d", op_name(c->op), k);
            id<MTLBuffer> ho = mk_shared(dev, sz[1]);
            blit_copy(q, pr[1], ho, sz[1]);
            if (c->op == OP_MEASURE) {
                CHECK(max_abs_ff((const float *)ho.contents, obs_ref,
                                 c->obs_bytes / 4u) < 2e-5,
                      "private measure parity ctx %d", k);
            } else {
                id<MTLBuffer> hb = mk_shared(dev, sz[2]);
                blit_copy(q, pr[2], hb, sz[2]);
                CHECK(case_compare(c, out_ref, obs_ref, ho.contents,
                                   (const float *)hb.contents, NULL, NULL),
                      "private %s parity ctx %d", op_name(c->op), k);
            }
        }
        free(out_ref);
        free(obs_ref);
    }
    for (int i = 0; i < 5; i++) case_free(&cs[i]);
}

static void test_hw_encode_chain(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                 bm_gpu_lattice *g_gpu)
{
    const size_t off4 = 4u;
    uint64_t rng = 1234ull;
    lat_case cs[5];
    cs[0] = mk_ising_case(16u, 16u, 16u, 1u, BM_LATTICE_POTTS, 4u,
                          BM_LATTICE_HEATBATH, &rng);
    cs[1] = mk_vec_case(8u, 8u, 8u, 8u, 3u, BM_LATTICE_METROPOLIS, 1u, &rng);
    cs[2] = mk_gauge_case(0, 2u, 4u, 4u, BM_LATTICE_HEATBATH, 1u, 2u, &rng);
    cs[3] = mk_gauge_case(1, 2u, 4u, 2u, BM_LATTICE_HEATBATH, 1u, 1u, &rng);
    cs[4] = mk_measure_case(BM_LATTICE_FIELD_SU2, 2u, 2u, 0u, &rng);
    // The measure reads the SU(2) sweep's output inside the same buffer.
    cs[4].dm.nx = cs[4].dm.ny = cs[4].dm.nz = cs[4].dm.nt = 4u;
    cs[4].dm.r_max = 2u;
    cs[4].dm.t_max = 3u;
    cs[4].obs_bytes = 2u * bm_lattice_measure_count(&cs[4].dm) * 4u;
    cs[4].in_bytes = cs[2].out_bytes;

    id<MTLBuffer> in[5], out[5], obs[5], sum[5];
    for (int i = 0; i < 5; i++) {
        in[i] = mk_shared_off4(dev, cs[i].in_bytes);
        out[i] = mk_shared_off4(dev, cs[i].out_bytes > 0u ? cs[i].out_bytes : 4u);
        obs[i] = mk_shared_off4(dev, cs[i].obs_bytes);
        sum[i] = mk_shared_off4(dev, 16u);
        if (i < 4) memcpy((uint8_t *)in[i].contents + off4, cs[i].host_in, cs[i].in_bytes);
    }

    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(case_encode(g_gpu, cb, &cs[0], in[0], 2u, out[0], off4, obs[0], off4,
                      sum[0], off4) == BM_ERR_ARG,
          "encode unaligned offset");
    CHECK(case_encode(g_gpu, cb, &cs[1], in[1], off4, in[1], off4, obs[1], off4,
                      sum[1], off4) == BM_ERR_ARG,
          "encode in == out");
    CHECK(case_encode(g_gpu, cb, &cs[2], in[2], off4, out[2], off4, out[2], off4,
                      sum[2], off4) == BM_ERR_ARG,
          "encode obs overlaps out");
    CHECK(case_encode(g_gpu, cb, &cs[2], in[2], off4 + 8u, out[2], off4, obs[2],
                      off4, sum[2], off4) == BM_ERR_ARG,
          "encode input past end");
    CHECK(case_encode(g_gpu, nil, &cs[2], in[2], off4, out[2], off4, obs[2],
                      off4, sum[2], off4) == BM_ERR_ARG,
          "encode nil command buffer");
    for (int i = 0; i < 4; i++) {
        CHECK(case_encode(g_gpu, cb, &cs[i], in[i], off4, out[i], off4, obs[i],
                          off4, sum[i], off4) == BM_OK,
              "chain %s", op_name(cs[i].op));
    }
    CHECK(case_encode(g_gpu, cb, &cs[4], out[2], off4, nil, 0u, obs[4], off4,
                      sum[4], off4) == BM_OK,
          "chain measure of sweep output");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "chain completed");

    void *su2_out = NULL;
    for (int i = 0; i < 5; i++) {
        void *out_ref = malloc(cs[i].out_bytes > 0u ? cs[i].out_bytes : 4u);
        float *obs_ref = (float *)malloc(cs[i].obs_bytes);
        bm_lattice_info info;
        const void *src = i == 4 ? su2_out : cs[i].host_in;
        CHECK(case_cpu(&cs[i], src, out_ref, obs_ref, &info) == BM_OK,
              "chain reference %d", i);
        CHECK(case_compare(&cs[i], out_ref, obs_ref,
                           (uint8_t *)out[i].contents + off4,
                           (const float *)((uint8_t *)obs[i].contents + off4),
                           NULL, NULL),
              "chain %s parity", op_name(cs[i].op));
        const float *s = (const float *)((uint8_t *)sum[i].contents + off4);
        CHECK(s[3] == 0.0f &&
                  fabs((double)s[0] - info.mean_energy) <
                      2e-6 * fmax(1.0, fabs(info.mean_energy)) &&
                  fabs((double)s[1] - info.mean_order) < 2e-6,
              "chain %s summary %.7f/%.7f %.7f/%.7f [3]=%.1f", op_name(cs[i].op),
              (double)s[0], info.mean_energy, (double)s[1], info.mean_order,
              (double)s[3]);
        if (i < 4) check_canaries(in[i], cs[i].in_bytes, "in");
        if (i < 4) check_canaries(out[i], cs[i].out_bytes, "out");
        check_canaries(obs[i], cs[i].obs_bytes, "obs");
        check_canaries(sum[i], 16u, "sum");
        if (i == 2) {
            su2_out = out_ref;
        } else {
            free(out_ref);
        }
        free(obs_ref);
    }
    free(su2_out);

    // Back-to-back encodes recycle the scratch pool without waiting.
    id<MTLBuffer> o2 = mk_shared(dev, cs[0].out_bytes);
    for (int it = 0; it < 12; it++) {
        id<MTLCommandBuffer> k = [q commandBuffer];
        CHECK(case_encode(g_gpu, k, &cs[0], in[0], off4, o2, 0u, nil, 0u, nil,
                          0u) == BM_OK,
              "pool encode %d", it);
        [k commit];
        if (it == 11) [k waitUntilCompleted];
    }
    CHECK(memcmp(o2.contents, (uint8_t *)out[0].contents + off4,
                 cs[0].out_bytes) == 0,
          "pool encode parity");
    for (int i = 0; i < 5; i++) case_free(&cs[i]);
}

static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev,
                                            bm_gpu_lattice *g_het)
{
    CHECK(bm_gpu_lattice_set_split(g_het, -0.1f) == BM_ERR_ARG, "split -0.1");
    CHECK(bm_gpu_lattice_set_split(g_het, 1.0f) == BM_ERR_ARG, "split 1.0");
    CHECK(bm_gpu_lattice_set_split(g_het, NAN) == BM_ERR_ARG, "split NaN");
    CHECK(bm_gpu_lattice_set_split(NULL, 0.5f) == BM_ERR_ARG, "split NULL");

    uint64_t rng = 4242ull;
    lat_case c = mk_ising_case(256u, 32u, 32u, 1u, BM_LATTICE_ISING, 2u,
                               BM_LATTICE_METROPOLIS, &rng);
    void *ref = malloc(c.out_bytes);
    float *oref = (float *)malloc(c.obs_bytes);
    CHECK(case_cpu(&c, c.host_in, ref, oref, NULL) == BM_OK, "het reference");
    id<MTLBuffer> in = mk_shared(dev, c.in_bytes), out = mk_shared(dev, c.out_bytes);
    id<MTLBuffer> obs = mk_shared(dev, c.obs_bytes);
    memcpy(in.contents, c.host_in, c.in_bytes);
    CHECK(bm_gpu_lattice_set_split(g_het, 0.0f) == BM_OK, "adaptive");
    for (int it = 0; it < 66; it++) {
        memset(out.contents, 0, c.out_bytes);
        const bm_status st = case_sync(g_het, &c, in, out, (it & 1) ? obs : nil,
                                       NULL, NULL);
        CHECK(st == BM_OK && memcmp(out.contents, ref, c.out_bytes) == 0,
              "het 66-call iter %d", it);
    }
    CHECK(max_abs_ff((const float *)obs.contents, oref, c.obs_bytes / 4u) < 2e-5,
          "het 66-call obs");
    case_free(&c);
    free(ref);
    free(oref);

    // A replica set with no cache-line-disjoint split goes whole to one
    // device: a tiny single replica stays on the CPU on every call ...
    c = mk_gauge_case(0, 1u, 4u, 4u, BM_LATTICE_HEATBATH, 1u, 1u, &rng);
    ref = malloc(c.out_bytes);
    CHECK(case_cpu(&c, c.host_in, ref, NULL, NULL) == BM_OK, "tiny reference");
    in = mk_shared(dev, c.in_bytes);
    out = mk_shared(dev, c.out_bytes);
    memcpy(in.contents, c.host_in, c.in_bytes);
    for (int it = 0; it < 66; it++) {
        bm_lattice_info info;
        CHECK(case_sync(g_het, &c, in, out, nil, NULL, &info) == BM_OK &&
                  memcmp(out.contents, ref, c.out_bytes) == 0 &&
                  info.gpu_ns == 0.0,
              "het tiny iter %d", it);
    }
    case_free(&c);
    free(ref);

    // ... and a large single replica runs on the GPU.
    c = mk_gauge_case(0, 1u, 12u, 12u, BM_LATTICE_HEATBATH, 1u, 1u, &rng);
    ref = malloc(c.out_bytes);
    CHECK(case_cpu(&c, c.host_in, ref, NULL, NULL) == BM_OK, "large reference");
    in = mk_shared(dev, c.in_bytes);
    out = mk_shared(dev, c.out_bytes);
    memcpy(in.contents, c.host_in, c.in_bytes);
    for (int it = 0; it < 3; it++) {
        bm_lattice_info info;
        const bm_status st = case_sync(g_het, &c, in, out, nil, NULL, &info);
        const double d = max_abs_ff((const float *)out.contents,
                                    (const float *)ref, c.out_bytes / 4u);
        CHECK(st == BM_OK && d < 1e-5 && info.gpu_ns > 0.0,
              "het single large iter %d st=%d max|d| %.3g gpu_ns %.0f", it, st,
              d, info.gpu_ns);
    }
    case_free(&c);
    free(ref);
}

typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    bm_gpu_lattice *g_gpu;
    bm_gpu_lattice *g_het;
    int tid;
    int fails;
} hw_tsan_arg;

static void *hw_tsan_worker(void *varg)
{
    @autoreleasepool {
        hw_tsan_arg *a = (hw_tsan_arg *)varg;
        uint64_t rng = 5000ull + (uint64_t)a->tid * 31ull;
        lat_case cs[3];
        cs[0] = mk_ising_case(32u, 16u, 16u, 1u, BM_LATTICE_ISING, 2u,
                              BM_LATTICE_HEATBATH, &rng);
        cs[1] = mk_vec_case(16u, 8u, 8u, 1u, 3u, BM_LATTICE_HEATBATH, 1u, &rng);
        cs[2] = mk_gauge_case(a->tid & 1, 2u, 4u, 2u, BM_LATTICE_HEATBATH, 1u,
                              1u, &rng);
        bm_lattice_params p = {2u, 0u};
        for (int i = 0; i < 3; i++) {
            void *ref = malloc(cs[i].out_bytes);
            if (case_cpu(&cs[i], cs[i].host_in, ref, NULL, NULL) != BM_OK) {
                a->fails++;
            }
            id<MTLBuffer> in = [a->dev newBufferWithLength:cs[i].in_bytes
                                                   options:MTLResourceStorageModeShared];
            id<MTLBuffer> out = [a->dev newBufferWithLength:cs[i].out_bytes
                                                    options:MTLResourceStorageModeShared];
            id<MTLBuffer> obs = [a->dev newBufferWithLength:cs[i].obs_bytes
                                                    options:MTLResourceStorageModeShared];
            memcpy(in.contents, cs[i].host_in, cs[i].in_bytes);
            for (int it = 0; it < 4; it++) {
                bm_gpu_lattice *g = (it & 1) ? a->g_het : a->g_gpu;
                bm_lattice_info info;
                if (case_sync(g, &cs[i], in, out, obs, &p,
                              (it & 2) ? &info : NULL) != BM_OK) {
                    a->fails++;
                    continue;
                }
                if (cs[i].op == OP_ISING
                        ? memcmp(out.contents, ref, cs[i].out_bytes) != 0
                        : rel_l2_ff((const float *)out.contents,
                                    (const float *)ref,
                                    cs[i].out_bytes / 4u) >= 1e-5) {
                    a->fails++;
                }
            }
            free(ref);
        }
        for (int i = 0; i < 3; i++) case_free(&cs[i]);
    }
    return NULL;
}

static void test_hw_tsan_4caller(id<MTLDevice> dev, bm_gpu_lattice *g_gpu,
                                 bm_gpu_lattice *g_het)
{
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].dev = dev;
        args[i].g_gpu = g_gpu;
        args[i].g_het = g_het;
        args[i].tid = i;
        args[i].fails = 0;
        pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "hw tsan caller %d fails=%d", i,
              args[i].fails);
    }
}

static void run_hw_tests(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        CHECK(dev != nil, "MTLCreateSystemDefaultDevice");
        if (dev == nil) return;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil, "newCommandQueue");
        if (q == nil) return;

        bm_gpu_lattice *g_gpu = NULL, *g_cpu = NULL, *g_het = NULL, *g_auto = NULL;
        char msg[256] = {0};
        CHECK(bm_gpu_lattice_create((__bridge void *)dev, NULL, (bm_lattice_mode)7,
                                    &g_gpu, msg, sizeof msg) == BM_ERR_ARG,
              "create invalid mode");
        CHECK(bm_gpu_lattice_create((__bridge void *)dev, (__bridge void *)q,
                                    BM_LATTICE_GPU, &g_gpu, msg,
                                    sizeof msg) == BM_OK,
              "create GPU: %s", msg);
        CHECK(bm_gpu_lattice_create((__bridge void *)dev, (__bridge void *)q,
                                    BM_LATTICE_CPU, &g_cpu, msg,
                                    sizeof msg) == BM_OK,
              "create CPU: %s", msg);
        CHECK(bm_gpu_lattice_create((__bridge void *)dev, NULL,
                                    BM_LATTICE_HETERO, &g_het, msg,
                                    sizeof msg) == BM_OK,
              "create HETERO: %s", msg);
        CHECK(bm_gpu_lattice_create((__bridge void *)dev, (__bridge void *)q,
                                    BM_LATTICE_AUTO, &g_auto, msg,
                                    sizeof msg) == BM_OK,
              "create AUTO: %s", msg);
        if (g_gpu && g_cpu && g_het && g_auto) {
            test_hw_parity(dev, g_gpu, g_cpu, g_het, g_auto);
            test_hw_gauge_physics(dev, q, g_gpu);
            test_hw_status_priority(dev, q, g_gpu, g_het);
            test_hw_scaled_summaries(dev, q, g_gpu, g_het);
            test_hw_private_matrix(dev, q, g_gpu, g_cpu, g_het, g_auto);
            test_hw_encode_chain(dev, q, g_gpu);
            test_hw_hetero_splits_and_recal(dev, g_het);
            test_hw_tsan_4caller(dev, g_gpu, g_het);
        }
        bm_gpu_lattice_free(g_gpu);
        bm_gpu_lattice_free(g_cpu);
        bm_gpu_lattice_free(g_het);
        bm_gpu_lattice_free(g_auto);
    }
}

int main(int argc, char **argv)
{
    const int hw = argc >= 2 && strcmp(argv[1], "hw") == 0;
    if (hw) {
        run_hw_tests();
    } else {
        test_validation_and_helpers();
        test_cpu_ising_physics();
        test_cpu_on_physics();
        test_cpu_gauge_physics();
        test_cpu_spin_measure();
        test_cpu_tsan_4thread();
    }
    if (g_failures != 0) {
        fprintf(stderr, "test_lattice: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test_lattice (%s): PASS\n", hw ? "hw" : "cpu");
    return 0;
}
