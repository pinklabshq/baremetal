// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <baremetal/transport.h>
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
#define TAG_PHOTON 0x50484f31u
#define TAG_KEFF 0x4b454631u

// ---------------------------------------------------------------------------
// Random data and comparisons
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

static float rng_f(uint64_t *s, double lo, double hi)
{
    return (float)(lo + (hi - lo) * rng_u01(s));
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

static float *fdup(const float *a, size_t n)
{
    float *b = fnew(n);
    memcpy(b, a, n * sizeof(float));
    return b;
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

static double rel_l2_fd(const float *a, const double *b, size_t n)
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

static double rel_diff(double a, double b)
{
    const double s = fmax(fabs(a), fabs(b));
    return s > 0.0 ? fabs(a - b) / s : 0.0;
}

static bm_transport_grid grid_of(uint32_t nx, uint32_t ny, uint32_t nz,
                                 float dx, float dy, float dz)
{
    const bm_transport_grid g = {nx, ny, nz, dx, dy, dz};
    return g;
}

static size_t cells_of(const bm_transport_grid *g)
{
    return (size_t)g->nx * g->ny * g->nz;
}

static void grid_len(const bm_transport_grid *g, double *len)
{
    len[0] = (double)g->nx * g->dx;
    len[1] = (double)g->ny * g->dy;
    len[2] = (double)g->nz * g->dz;
}

static double cell_vol(const bm_transport_grid *g)
{
    return (double)g->dx * g->dy * g->dz;
}

static int cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

// ---------------------------------------------------------------------------
// Philox-4x32-10 streams, as the engines draw them
// ---------------------------------------------------------------------------

static void t_philox(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                     uint32_t k0, uint32_t k1, uint32_t *out)
{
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

typedef struct t_rng {
    uint32_t k0, k1, c0, c2, c3, ctr, used;
    uint32_t buf[4];
} t_rng;

static void t_rng_init(t_rng *r, uint64_t seed, uint32_t index, uint32_t aux,
                       uint32_t tag)
{
    r->k0 = (uint32_t)seed;
    r->k1 = (uint32_t)(seed >> 32);
    r->c0 = index;
    r->c2 = aux;
    r->c3 = tag;
    r->ctr = 0u;
    r->used = 4u;
}

static uint32_t t_u32(t_rng *r)
{
    if (r->used >= 4u) {
        t_philox(r->c0, r->ctr, r->c2, r->c3, r->k0, r->k1, r->buf);
        r->ctr++;
        r->used = 0u;
    }
    return r->buf[r->used++];
}

static double t_uopen(t_rng *r)
{
    return (double)((t_u32(r) >> 8) + 1u) * 0x1.0p-24;
}

static double t_uhalf(t_rng *r) { return (double)(t_u32(r) >> 8) * 0x1.0p-24; }

static void t_iso(t_rng *r, double *d)
{
    const double mu = 1.0 - 2.0 * t_uhalf(r);
    const double ph = 2.0 * PI_D * t_uhalf(r);
    const double s = sqrt(fmax(0.0, 1.0 - mu * mu));
    d[0] = s * cos(ph);
    d[1] = s * sin(ph);
    d[2] = mu;
}

// ---------------------------------------------------------------------------
// Double references
// ---------------------------------------------------------------------------

// Clips o + t d to the box; returns 0 when the segment misses it.
static int d_clip(const double *len, const double *o, const double *d,
                  double *t0, double *t1)
{
    for (int a = 0; a < 3; a++) {
        if (d[a] == 0.0) {
            if (o[a] < 0.0 || o[a] > len[a]) return 0;
            continue;
        }
        double ta = -o[a] / d[a], tb = (len[a] - o[a]) / d[a];
        if (ta > tb) {
            const double t = ta;
            ta = tb;
            tb = t;
        }
        *t0 = fmax(*t0, ta);
        *t1 = fmin(*t1, tb);
    }
    return *t1 > *t0;
}

static size_t d_cell_at(const bm_transport_grid *g, const double *x)
{
    const uint32_t n[3] = {g->nx, g->ny, g->nz};
    const double h[3] = {g->dx, g->dy, g->dz};
    size_t i[3];
    for (int a = 0; a < 3; a++) {
        double f = floor(x[a] / h[a]);
        if (f < 0.0) f = 0.0;
        if (f > n[a] - 1.0) f = n[a] - 1.0;
        i[a] = (size_t)f;
    }
    return (i[2] * g->ny + i[1]) * g->nx + i[0];
}

// Calls fn(cell, length) for each voxel piece of o + t d, t in [t0, t1]
// (|d| = 1), by sorting every plane crossing.
typedef void (*d_seg_fn)(void *ctx, size_t cell, double len);

static void d_segments(const bm_transport_grid *g, const double *o,
                       const double *d, double t0, double t1, d_seg_fn fn,
                       void *ctx)
{
    double len[3];
    grid_len(g, len);
    if (!d_clip(len, o, d, &t0, &t1)) return;
    const uint32_t n[3] = {g->nx, g->ny, g->nz};
    const double h[3] = {g->dx, g->dy, g->dz};
    size_t cap = 2u, k = 0u;
    for (int a = 0; a < 3; a++) cap += n[a] + 1u;
    double *ts = dnew(cap);
    ts[k++] = t0;
    for (int a = 0; a < 3; a++) {
        if (d[a] == 0.0) continue;
        const double xa = o[a] + t0 * d[a], xb = o[a] + t1 * d[a];
        const double lo = fmin(xa, xb), hi = fmax(xa, xb);
        long i0 = (long)floor(lo / h[a]), i1 = (long)ceil(hi / h[a]);
        if (i0 < 0) i0 = 0;
        if (i1 > (long)n[a]) i1 = (long)n[a];
        for (long i = i0; i <= i1; i++) {
            const double t = ((double)i * h[a] - o[a]) / d[a];
            if (t > t0 && t < t1) ts[k++] = t;
        }
    }
    ts[k++] = t1;
    qsort(ts, k, sizeof(double), cmp_double);
    for (size_t j = 0u; j + 1u < k; j++) {
        const double a = ts[j], b = ts[j + 1u];
        if (!(b > a)) continue;
        const double m = 0.5 * (a + b);
        const double x[3] = {o[0] + m * d[0], o[1] + m * d[1],
                             o[2] + m * d[2]};
        fn(ctx, d_cell_at(g, x), b - a);
    }
    free(ts);
}

typedef struct d_tau_ctx {
    const float *sig;
    double tau;
} d_tau_ctx;

static void d_tau_seg(void *ctx, size_t cell, double len)
{
    d_tau_ctx *c = (d_tau_ctx *)ctx;
    c->tau += (double)c->sig[cell] * len;
}

static double d_ray_tau(const bm_transport_grid *g, const float *sig,
                        const float *r)
{
    double d[3] = {r[4], r[5], r[6]};
    const double m = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    for (int a = 0; a < 3; a++) d[a] /= m;
    const double o[3] = {r[0], r[1], r[2]};
    d_tau_ctx c = {sig, 0.0};
    d_segments(g, o, d, r[3], r[7], d_tau_seg, &c);
    return c.tau;
}

// Photon transport through a uniform medium with the engines' draws.
typedef struct d_mc {
    bm_transport_grid g;
    double len[3], vol, hmin;
    double sa, ss, gg, maj, w0, wrr;
    double src[3], det[3];
    int nee;
    uint32_t max_events;
    uint64_t seed;
} d_mc;

typedef struct d_flux_ctx {
    double *flux, wv;
} d_flux_ctx;

static void d_flux_seg(void *ctx, size_t cell, double len)
{
    d_flux_ctx *c = (d_flux_ctx *)ctx;
    c->flux[cell] += c->wv * len;
}

static double d_exit(const double *len, const double *x, const double *d)
{
    double t = INFINITY;
    for (int a = 0; a < 3; a++) {
        if (d[a] > 0.0) t = fmin(t, (len[a] - x[a]) / d[a]);
        if (d[a] < 0.0) t = fmin(t, -x[a] / d[a]);
    }
    return t;
}

static double d_hg_cos(double g, double xi)
{
    if (fabs(g) < 1.0e-3) return 1.0 - 2.0 * xi;
    const double s = (1.0 - g * g) / (1.0 - g + 2.0 * g * xi);
    const double c = (1.0 + g * g - s * s) / (2.0 * g);
    return fmin(1.0, fmax(-1.0, c));
}

static double d_hg_pdf(double g, double mu)
{
    const double den = 1.0 + g * g - 2.0 * g * mu;
    return (1.0 - g * g) / (4.0 * PI_D * den * sqrt(den));
}

static void d_rotate(double *d, double ct, double ph)
{
    const double st = sqrt(fmax(0.0, 1.0 - ct * ct));
    const double cp = cos(ph), sp = sin(ph);
    double n[3];
    if (fabs(d[2]) > 0.99999) {
        n[0] = st * cp;
        n[1] = st * sp;
        n[2] = d[2] > 0.0 ? ct : -ct;
    } else {
        const double t = sqrt(1.0 - d[2] * d[2]);
        n[0] = st * (d[0] * d[2] * cp - d[1] * sp) / t + d[0] * ct;
        n[1] = st * (d[1] * d[2] * cp + d[0] * sp) / t + d[1] * ct;
        n[2] = -st * cp * t + d[2] * ct;
    }
    const double m = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    for (int a = 0; a < 3; a++) d[a] = n[a] / m;
}

static double d_nee(const d_mc *m, const double *x, double w, double pv)
{
    double v[3], r = 0.0;
    for (int a = 0; a < 3; a++) {
        v[a] = m->det[a] - x[a];
        r += v[a] * v[a];
    }
    r = sqrt(r);
    const double re = fmax(r, 0.5 * m->hmin);
    return w * pv * exp(-(m->sa + m->ss) * r) / (re * re);
}

static void d_photon(const d_mc *m, uint32_t i, double *flux, double *t)
{
    t_rng R;
    t_rng_init(&R, m->seed, i, 0u, TAG_PHOTON);
    double x[3] = {m->src[0], m->src[1], m->src[2]}, d[3];
    t_iso(&R, d);
    double w = m->w0;
    t[0] += w;
    if (m->nee) t[5] += d_nee(m, x, w, 1.0 / (4.0 * PI_D));
    const double st = m->sa + m->ss;
    uint32_t real = 0u;
    for (;;) {
        const double s = -log(t_uopen(&R)) / m->maj;
        const double v = t_uhalf(&R);
        const double ex = d_exit(m->len, x, d);
        d_flux_ctx fc = {flux, w / m->vol};
        if (s >= ex) {
            d_segments(&m->g, x, d, 0.0, ex, d_flux_seg, &fc);
            t[2] += w;
            return;
        }
        d_segments(&m->g, x, d, 0.0, s, d_flux_seg, &fc);
        for (int a = 0; a < 3; a++) x[a] += s * d[a];
        const float stf = (float)m->sa + (float)m->ss;
        if (!((float)v * (float)m->maj < stf)) continue;
        real++;
        const double wn = w * (m->ss / st);
        t[1] += w - wn;
        w = wn;
        if (!(w > 0.0)) return;
        if (m->nee) {
            double v3[3], r = 0.0;
            for (int a = 0; a < 3; a++) {
                v3[a] = m->det[a] - x[a];
                r += v3[a] * v3[a];
            }
            r = sqrt(r);
            const double mu =
                (d[0] * v3[0] + d[1] * v3[1] + d[2] * v3[2]) / r;
            t[5] += d_nee(m, x, w, d_hg_pdf(m->gg, mu));
        }
        const double ct = d_hg_cos(m->gg, t_uhalf(&R));
        const double ph = 2.0 * PI_D * t_uhalf(&R);
        d_rotate(d, ct, ph);
        t[6] += ct;
        t[7] += 1.0;
        if (m->wrr > 0.0 && w < m->wrr) {
            if (t_uhalf(&R) * m->wrr < w) {
                t[4] += m->wrr - w;
                w = m->wrr;
            } else {
                t[4] -= w;
                return;
            }
        }
        if (real >= m->max_events) {
            t[3] += w;
            return;
        }
    }
}

// First-generation k-eigenvalue row in a one-material box with the
// engines' draws: (k collision, k track length, entropy, leak fraction).
static uint32_t f_pick(const float *p, uint32_t G, float tot, float xi,
                       uint32_t dflt)
{
    const float target = xi * tot;
    float cum = 0.0f;
    uint32_t last = dflt;
    for (uint32_t h = 0u; h < G; h++) {
        if (p[h] > 0.0f) last = h;
        cum += p[h];
        if (target < cum) return h;
    }
    return last;
}

static double d_fold(double x, double L, double *d)
{
    const double p = 2.0 * L;
    double y = fmod(x, p);
    if (y < 0.0) y += p;
    if (y > L) {
        y = p - y;
        *d = -*d;
    }
    return y;
}

static void d_keff_row(const bm_transport_keff_params *p, const float *row,
                       const float *src, uint32_t n, double *out)
{
    const uint32_t G = p->n_groups;
    double len[3];
    grid_len(&p->grid, len);
    double kc = 0.0, kt = 0.0;
    uint32_t leaks = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        t_rng R;
        t_rng_init(&R, p->seed, i, 0u, TAG_KEFF);
        double x[3] = {src[3u * i], src[3u * i + 1u], src[3u * i + 2u]}, d[3];
        float ctot = 0.0f;
        for (uint32_t g = 0u; g < G; g++) ctot += row[2u * G + g];
        const float xi = (float)t_uhalf(&R);
        uint32_t g = ctot > 0.0f ? f_pick(row + 2u * G, G, ctot, xi, 0u) : 0u;
        t_iso(&R, d);
        double W = 0.0;
        for (;;) {
            const double st = row[g];
            const double s = -log(t_uopen(&R)) / st;
            (void)t_uhalf(&R);
            const double nsf = row[G + g];
            if (p->bc == BM_TRANSPORT_VACUUM) {
                const double ex = d_exit(len, x, d);
                if (s >= ex) {
                    kt += nsf * ex;
                    leaks++;
                    break;
                }
                for (int a = 0; a < 3; a++) x[a] += s * d[a];
            } else {
                for (int a = 0; a < 3; a++) {
                    x[a] = d_fold(x[a] + s * d[a], len[a], &d[a]);
                }
            }
            kt += nsf * s;
            const double f = (double)(row[G + g] / row[g]);
            if (f > 0.0) {
                W += f;
                (void)t_uhalf(&R);
            }
            const float *ss = row + 3u * G + (size_t)g * G;
            float sst = 0.0f;
            for (uint32_t h = 0u; h < G; h++) sst += ss[h];
            if (!(t_uhalf(&R) * st < sst)) break;
            g = f_pick(ss, G, sst, (float)t_uhalf(&R), g);
            t_iso(&R, d);
        }
        kc += W;
    }
    uint32_t nb[3];
    const uint32_t gn[3] = {p->grid.nx, p->grid.ny, p->grid.nz};
    for (int a = 0; a < 3; a++) {
        nb[a] = gn[a] < BM_TRANSPORT_ENTROPY_BINS ? gn[a]
                                                  : BM_TRANSPORT_ENTROPY_BINS;
    }
    const uint32_t tot = nb[0] * nb[1] * nb[2];
    uint32_t *bins = (uint32_t *)xcalloc(tot * sizeof(uint32_t));
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t b[3];
        for (int a = 0; a < 3; a++) {
            double f = floor(src[3u * i + a] / len[a] * nb[a]);
            f = fmin(fmax(f, 0.0), nb[a] - 1.0);
            b[a] = (uint32_t)f;
        }
        bins[(b[2] * nb[1] + b[1]) * nb[0] + b[0]]++;
    }
    double h = 0.0;
    for (uint32_t q = 0u; q < tot; q++) {
        if (bins[q] == 0u) continue;
        const double pr = (double)bins[q] / n;
        h -= pr * log2(pr);
    }
    free(bins);
    out[0] = kc / n;
    out[1] = kt / n;
    out[2] = h;
    out[3] = (double)leaks / n;
}

// Source iteration on the level-symmetric quadrature with vacuum walls.
typedef struct d_sn_out {
    double *phi, *psi, *prev;
    double leak, res;
} d_sn_out;

static void d_sn(const bm_transport_grid *g, const bm_transport_sn_params *p,
                 const float *sigt, const float *sigs, const float *q,
                 const float *phi0, d_sn_out *o)
{
    uint32_t na = 0u;
    bm_transport_sn_quadrature(p->order, NULL, &na);
    float *dirs = fnew(4u * na);
    bm_transport_sn_quadrature(p->order, dirs, &na);
    const int nx = (int)g->nx, ny = (int)g->ny, nz = (int)g->nz;
    const size_t cells = cells_of(g);
    const double h[3] = {g->dx, g->dy, g->dz};
    const double area[3] = {h[1] * h[2], h[0] * h[2], h[0] * h[1]};
    const int aniso = (p->flags & BM_TRANSPORT_SN_ANISO) != 0u;
    const double cdd = p->scheme == BM_TRANSPORT_SN_DD ? 2.0 : 1.0;
    double *phi = dnew(cells), *nphi = dnew(cells);
    for (size_t c = 0u; c < cells; c++) phi[c] = phi0[c];
    double *fx = dnew((size_t)ny * nz), *fy = dnew((size_t)nx * nz);
    double *fz = dnew((size_t)nx * ny);
    for (uint32_t it = 0u; it < p->n_iters; it++) {
        memset(nphi, 0, cells * sizeof(double));
        double leak = 0.0;
        for (uint32_t m = 0u; m < na; m++) {
            const double mu = dirs[4u * m], eta = dirs[4u * m + 1u];
            const double xi = dirs[4u * m + 2u], w = dirs[4u * m + 3u];
            const double cx = cdd * fabs(mu) / h[0];
            const double cy = cdd * fabs(eta) / h[1];
            const double cz = cdd * fabs(xi) / h[2];
            memset(fx, 0, (size_t)ny * nz * sizeof(double));
            memset(fy, 0, (size_t)nx * nz * sizeof(double));
            memset(fz, 0, (size_t)nx * ny * sizeof(double));
            for (int kk = 0; kk < nz; kk++) {
                const int k = xi > 0.0 ? kk : nz - 1 - kk;
                for (int jj = 0; jj < ny; jj++) {
                    const int j = eta > 0.0 ? jj : ny - 1 - jj;
                    for (int ii = 0; ii < nx; ii++) {
                        const int i = mu > 0.0 ? ii : nx - 1 - ii;
                        const size_t c = ((size_t)k * ny + j) * nx + i;
                        const double qm = aniso ? q[(size_t)m * cells + c]
                                                : q[c];
                        const double src = sigs[c] * phi[c] + qm;
                        double *px = &fx[(size_t)k * ny + j];
                        double *py = &fy[(size_t)k * nx + i];
                        double *pz = &fz[(size_t)j * nx + i];
                        const double ps =
                            (src + cx * *px + cy * *py + cz * *pz) /
                            (sigt[c] + cx + cy + cz);
                        if (p->scheme == BM_TRANSPORT_SN_DD) {
                            *px = 2.0 * ps - *px;
                            *py = 2.0 * ps - *py;
                            *pz = 2.0 * ps - *pz;
                        } else {
                            *px = ps;
                            *py = ps;
                            *pz = ps;
                        }
                        nphi[c] += w * ps;
                        if (o->psi != NULL && it + 1u == p->n_iters) {
                            o->psi[(size_t)m * cells + c] = ps;
                        }
                        if (ii == nx - 1) leak += w * fabs(mu) * area[0] * *px;
                        if (jj == ny - 1) leak += w * fabs(eta) * area[1] * *py;
                        if (kk == nz - 1) leak += w * fabs(xi) * area[2] * *pz;
                    }
                }
            }
        }
        double dm = 0.0, pm = 0.0;
        for (size_t c = 0u; c < cells; c++) {
            dm = fmax(dm, fabs(nphi[c] - phi[c]));
            pm = fmax(pm, fabs(nphi[c]));
        }
        o->res = pm > 0.0 ? dm / pm : 0.0;
        o->leak = leak;
        if (o->prev != NULL) memcpy(o->prev, phi, cells * sizeof(double));
        memcpy(phi, nphi, cells * sizeof(double));
    }
    memcpy(o->phi, phi, cells * sizeof(double));
    free(phi);
    free(nphi);
    free(fx);
    free(fy);
    free(fz);
    free(dirs);
}

// Backward-Euler flux-limited diffusion with a dense solve per group.
static double d_lambda_over_sigma(int lim, double s0, double s1, double e0,
                                  double e1, double h)
{
    const double sf = 0.5 * (s0 + s1), ef = 0.5 * (e0 + e1);
    const double de = fabs(e1 - e0);
    const double gr = (de > 0.0 && ef > 0.0) ? de / (h * ef) : 0.0;
    if (lim == BM_TRANSPORT_LIMITER_LARSEN) {
        return 1.0 / sqrt(9.0 * sf * sf + gr * gr);
    }
    double lam = 1.0 / 3.0;
    if (lim == BM_TRANSPORT_LIMITER_LP) {
        const double r = gr / sf;
        lam = r < 1.0e-3 ? 1.0 / 3.0 - r * r / 45.0
                         : (1.0 / tanh(r) - 1.0 / r) / r;
    }
    return lam / sf;
}

static long d_nb(const bm_transport_grid *g, int periodic, int a, size_t c)
{
    const uint32_t n[3] = {g->nx, g->ny, g->nz};
    const size_t stride[3] = {1u, g->nx, (size_t)g->nx * g->ny};
    const size_t ijk[3] = {c % g->nx, (c / g->nx) % g->ny,
                           c / ((size_t)g->nx * g->ny)};
    if (ijk[a] + 1u < n[a]) return (long)(c + stride[a]);
    if (!periodic) return -1;
    return (long)(c - (n[a] - 1u) * stride[a]);
}

static void d_solve(double *A, double *b, size_t n)
{
    for (size_t k = 0u; k < n; k++) {
        size_t piv = k;
        for (size_t i = k + 1u; i < n; i++) {
            if (fabs(A[i * n + k]) > fabs(A[piv * n + k])) piv = i;
        }
        if (piv != k) {
            for (size_t j = 0u; j < n; j++) {
                const double t = A[k * n + j];
                A[k * n + j] = A[piv * n + j];
                A[piv * n + j] = t;
            }
            const double t = b[k];
            b[k] = b[piv];
            b[piv] = t;
        }
        for (size_t i = k + 1u; i < n; i++) {
            const double f = A[i * n + k] / A[k * n + k];
            if (f == 0.0) continue;
            for (size_t j = k; j < n; j++) A[i * n + j] -= f * A[k * n + j];
            b[i] -= f * b[k];
        }
    }
    for (size_t k = n; k-- > 0u;) {
        double s = b[k];
        for (size_t j = k + 1u; j < n; j++) s -= A[k * n + j] * b[j];
        b[k] = s / A[k * n + k];
    }
}

static void d_fld(const bm_transport_fld_params *p, double *e,
                  const float *sa, const float *st, const float *q,
                  double *flux)
{
    const bm_transport_grid *g = &p->grid;
    const size_t cells = cells_of(g);
    const double h[3] = {g->dx, g->dy, g->dz};
    const int per = p->bc == BM_TRANSPORT_PERIODIC;
    double *A = dnew(cells * cells), *b = dnew(cells);
    for (uint32_t gi = 0u; gi < p->n_groups; gi++) {
        const size_t o = (size_t)gi * cells;
        double *E = e + o;
        for (uint32_t s = 0u; s < p->n_steps; s++) {
            memset(A, 0, cells * cells * sizeof(double));
            for (size_t c = 0u; c < cells; c++) {
                A[c * cells + c] += 1.0 + (double)p->dt * p->c * sa[o + c];
                b[c] = E[c] + (q != NULL ? (double)p->dt * q[o + c] : 0.0);
                for (int a = 0; a < 3; a++) {
                    const long u = d_nb(g, per, a, c);
                    if (u < 0) continue;
                    const double k =
                        (double)p->dt * p->c / (h[a] * h[a]) *
                        d_lambda_over_sigma((int)p->limiter, st[o + c],
                                            st[o + (size_t)u], E[c],
                                            E[(size_t)u], h[a]);
                    A[c * cells + c] += k;
                    A[(size_t)u * cells + (size_t)u] += k;
                    A[c * cells + (size_t)u] -= k;
                    A[(size_t)u * cells + c] -= k;
                }
            }
            d_solve(A, b, cells);
            for (size_t c = 0u; c < cells; c++) E[c] = fmax(b[c], 0.0);
        }
        if (flux != NULL) {
            for (size_t c = 0u; c < cells; c++) {
                for (int a = 0; a < 3; a++) {
                    const long u = d_nb(g, per, a, c);
                    double f = 0.0;
                    if (u >= 0) {
                        f = -(double)p->c / h[a] *
                            d_lambda_over_sigma((int)p->limiter, st[o + c],
                                                st[o + (size_t)u], E[c],
                                                E[(size_t)u], h[a]) *
                            (E[(size_t)u] - E[c]);
                    }
                    flux[3u * o + (size_t)a * cells + c] = f;
                }
            }
        }
    }
    free(A);
    free(b);
}

// ---------------------------------------------------------------------------
// Parameter sets
// ---------------------------------------------------------------------------

static bm_transport_mc_params mc_of(bm_transport_grid g,
                                    bm_transport_source kind, float maj,
                                    uint64_t seed)
{
    bm_transport_mc_params p;
    memset(&p, 0, sizeof p);
    p.grid = g;
    p.source_kind = kind;
    double len[3];
    grid_len(&g, len);
    for (int a = 0; a < 3; a++) {
        p.source[a] = (float)(0.37 * len[a]);
        p.detector[a] = (float)(0.71 * len[a]);
    }
    p.beam_dir[0] = 1.0f;
    p.power = 1.0f;
    p.sigma_major = maj;
    p.max_events = BM_TRANSPORT_MAX_EVENTS;
    p.seed = seed;
    return p;
}

static bm_transport_sn_params sn_of(bm_transport_grid g, uint32_t order,
                                    bm_transport_sn_scheme s, uint32_t iters)
{
    bm_transport_sn_params p;
    memset(&p, 0, sizeof p);
    p.grid = g;
    p.order = order;
    p.scheme = s;
    p.n_iters = iters;
    return p;
}

static bm_transport_fld_params fld_of(bm_transport_grid g, uint32_t G,
                                      uint32_t steps, bm_transport_limiter lim,
                                      bm_transport_bc bc, float c, float dt)
{
    bm_transport_fld_params p;
    memset(&p, 0, sizeof p);
    p.grid = g;
    p.n_groups = G;
    p.n_steps = steps;
    p.max_iters = 500u;
    p.limiter = lim;
    p.bc = bc;
    p.c = c;
    p.dt = dt;
    p.tol = 1.0e-7f;
    return p;
}

// One material per row, layout sigma_t[G], nu_sigma_f[G], chi[G], s[G][G].
static uint32_t xs_row(uint32_t G) { return 3u * G + G * G; }

// ---------------------------------------------------------------------------
// Validators, quadrature and guards
// ---------------------------------------------------------------------------

static int test_validators(void)
{
    const bm_transport_grid g = grid_of(8u, 8u, 8u, 1.0f, 1.0f, 1.0f);
    CHECK(bm_transport_grid_check(NULL) == BM_ERR_ARG, "null grid");
    CHECK(bm_transport_grid_check(&g) == BM_OK, "grid");
    bm_transport_grid b = g;
    b.nx = 0u;
    CHECK(bm_transport_grid_check(&b) == BM_ERR_RANGE, "nx 0");
    b = g;
    b.nz = BM_TRANSPORT_MAX_GRID_DIM + 1u;
    CHECK(bm_transport_grid_check(&b) == BM_ERR_RANGE, "nz cap");
    b = grid_of(1024u, 1024u, 129u, 1.0f, 1.0f, 1.0f);
    CHECK(bm_transport_grid_check(&b) == BM_ERR_RANGE, "cell cap");
    b = grid_of(1024u, 1024u, 128u, 1.0f, 1.0f, 1.0f);
    CHECK(bm_transport_grid_check(&b) == BM_OK, "cell cap exact");
    b = g;
    b.dy = NAN;
    CHECK(bm_transport_grid_check(&b) == BM_ERR_NONFINITE, "dy nan");
    b.dx = 1.0e-5f;
    CHECK(bm_transport_grid_check(&b) == BM_ERR_NONFINITE,
          "nonfinite outranks range");
    b = g;
    b.dz = 2.0e4f;
    CHECK(bm_transport_grid_check(&b) == BM_ERR_RANGE, "dz cap");
    b = g;
    b.dx = BM_TRANSPORT_MIN_CELL;
    CHECK(bm_transport_grid_check(&b) == BM_OK, "dx floor");

    bm_transport_ray_params rp = {g, 1.0f, 1u, 0u, BM_TRANSPORT_RAY_TRACK};
    CHECK(bm_transport_ray_params_check(&rp) == BM_OK, "ray");
    CHECK(bm_transport_ray_params_check(NULL) == BM_ERR_ARG, "ray null");
    rp.flags = 2u;
    CHECK(bm_transport_ray_params_check(&rp) == BM_ERR_ARG, "ray flags");
    rp.flags = BM_TRANSPORT_RAY_TRACK;
    rp.threads = BM_TRANSPORT_MAX_THREADS + 1u;
    CHECK(bm_transport_ray_params_check(&rp) == BM_ERR_ARG, "ray threads");
    rp.threads = 0u;
    rp.sigma_major = 0.0f;
    CHECK(bm_transport_ray_params_check(&rp) == BM_ERR_RANGE, "ray maj 0");
    rp.sigma_major = NAN;
    CHECK(bm_transport_ray_params_check(&rp) == BM_ERR_NONFINITE,
          "ray maj nan");
    rp.sigma_major = 1.01f * BM_TRANSPORT_MAX_MEAN_EVENTS / (8.0f * sqrtf(3.0f));
    CHECK(bm_transport_ray_params_check(&rp) == BM_ERR_RANGE,
          "ray mean events");
    rp.flags = 0u;
    rp.sigma_major = NAN;
    CHECK(bm_transport_ray_params_check(&rp) == BM_OK, "ray maj unused");

    bm_transport_mc_params mp = mc_of(g, BM_TRANSPORT_SOURCE_POINT, 2.0f, 1u);
    CHECK(bm_transport_mc_params_check(&mp) == BM_OK, "mc");
    bm_transport_mc_params m2 = mp;
    m2.source_kind = (bm_transport_source)3;
    CHECK(bm_transport_mc_params_check(&m2) == BM_ERR_ARG, "mc kind");
    m2 = mp;
    m2.flags = 2u;
    CHECK(bm_transport_mc_params_check(&m2) == BM_ERR_ARG, "mc flags");
    m2 = mp;
    m2.power = NAN;
    m2.rr_weight = 2.0f;
    CHECK(bm_transport_mc_params_check(&m2) == BM_ERR_NONFINITE,
          "mc nan power outranks rr");
    m2 = mp;
    m2.power = 0.0f;
    CHECK(bm_transport_mc_params_check(&m2) == BM_ERR_RANGE, "mc power 0");
    const float bad_rr[3] = {1.0f, 1.0e-7f, -0.5f};
    for (int k = 0; k < 3; k++) {
        m2 = mp;
        m2.rr_weight = bad_rr[k];
        CHECK(bm_transport_mc_params_check(&m2) == BM_ERR_RANGE, "mc rr %d", k);
    }
    m2 = mp;
    m2.rr_weight = 0.5f;
    CHECK(bm_transport_mc_params_check(&m2) == BM_OK, "mc rr ok");
    m2 = mp;
    m2.source[0] = -0.1f;
    CHECK(bm_transport_mc_params_check(&m2) == BM_ERR_RANGE, "mc outside");
    m2.source[0] = 8.0f;
    CHECK(bm_transport_mc_params_check(&m2) == BM_OK, "mc on the wall");
    m2 = mp;
    m2.source_kind = BM_TRANSPORT_SOURCE_VOLUME;
    m2.source[1] = NAN;
    CHECK(bm_transport_mc_params_check(&m2) == BM_OK, "mc volume source");
    m2 = mp;
    m2.flags = BM_TRANSPORT_MC_NEE;
    m2.detector[2] = INFINITY;
    CHECK(bm_transport_mc_params_check(&m2) == BM_ERR_NONFINITE, "mc det");
    m2.flags = 0u;
    CHECK(bm_transport_mc_params_check(&m2) == BM_OK, "mc det unused");
    m2 = mp;
    m2.source_kind = BM_TRANSPORT_SOURCE_BEAM;
    m2.beam_dir[0] = 0.0f;
    CHECK(bm_transport_mc_params_check(&m2) == BM_ERR_RANGE, "mc beam 0");
    m2.beam_dir[1] = NAN;
    CHECK(bm_transport_mc_params_check(&m2) == BM_ERR_NONFINITE, "mc beam nan");
    m2 = mp;
    m2.max_events = 0u;
    CHECK(bm_transport_mc_params_check(&m2) == BM_ERR_RANGE, "mc events 0");
    m2.max_events = BM_TRANSPORT_MAX_EVENTS + 1u;
    CHECK(bm_transport_mc_params_check(&m2) == BM_ERR_RANGE, "mc events cap");
    m2 = mp;
    m2.sigma_major = 0.0f;
    CHECK(bm_transport_mc_params_check(&m2) == BM_ERR_RANGE, "mc maj");

    const bm_transport_keff_params kp = {g, 2u, 3u, 10u, BM_TRANSPORT_REFLECT,
                                         1u, 0u, 0u};
    CHECK(bm_transport_keff_params_check(&kp) == BM_OK, "keff");
    bm_transport_keff_params k2 = kp;
    k2.bc = BM_TRANSPORT_PERIODIC;
    CHECK(bm_transport_keff_params_check(&k2) == BM_ERR_ARG, "keff bc");
    k2 = kp;
    k2.flags = 1u;
    CHECK(bm_transport_keff_params_check(&k2) == BM_ERR_ARG, "keff flags");
    const uint32_t bad_k[5][3] = {{0u, 3u, 10u}, {9u, 3u, 10u}, {2u, 0u, 10u},
                                  {2u, 257u, 10u}, {2u, 3u, 1025u}};
    for (int k = 0; k < 5; k++) {
        k2 = kp;
        k2.n_groups = bad_k[k][0];
        k2.n_materials = bad_k[k][1];
        k2.n_gen = bad_k[k][2];
        CHECK(bm_transport_keff_params_check(&k2) == BM_ERR_RANGE, "keff %d", k);
    }

    const bm_transport_sn_params sp = sn_of(g, 4u, BM_TRANSPORT_SN_DD, 10u);
    CHECK(bm_transport_sn_params_check(&sp) == BM_OK, "sn");
    bm_transport_sn_params s2 = sp;
    s2.order = 3u;
    CHECK(bm_transport_sn_params_check(&s2) == BM_ERR_RANGE, "sn order 3");
    s2.order = 10u;
    CHECK(bm_transport_sn_params_check(&s2) == BM_ERR_RANGE, "sn order 10");
    s2 = sp;
    s2.scheme = (bm_transport_sn_scheme)2;
    CHECK(bm_transport_sn_params_check(&s2) == BM_ERR_ARG, "sn scheme");
    s2 = sp;
    s2.flags = 2u;
    CHECK(bm_transport_sn_params_check(&s2) == BM_ERR_ARG, "sn flags");
    s2 = sp;
    s2.n_iters = 0u;
    CHECK(bm_transport_sn_params_check(&s2) == BM_ERR_RANGE, "sn iters");
    s2 = sp;
    s2.tol = NAN;
    s2.order = 5u;
    CHECK(bm_transport_sn_params_check(&s2) == BM_ERR_NONFINITE, "sn tol nan");
    s2 = sp;
    s2.tol = 1.0f;
    CHECK(bm_transport_sn_params_check(&s2) == BM_ERR_RANGE, "sn tol 1");
    s2.tol = -0.1f;
    CHECK(bm_transport_sn_params_check(&s2) == BM_ERR_RANGE, "sn tol < 0");
    s2.tol = 0.5f;
    CHECK(bm_transport_sn_params_check(&s2) == BM_OK, "sn tol");
    s2 = sn_of(grid_of(1024u, 1024u, 32u, 1.0f, 1.0f, 1.0f), 8u,
               BM_TRANSPORT_SN_DD, 1u);
    CHECK(bm_transport_sn_params_check(&s2) == BM_ERR_RANGE, "sn entries");
    s2.order = 6u;
    CHECK(bm_transport_sn_params_check(&s2) == BM_OK, "sn entries, order 6");

    const bm_transport_fld_params fp =
        fld_of(g, 2u, 3u, BM_TRANSPORT_LIMITER_LP, BM_TRANSPORT_REFLECT, 1.0f,
               0.1f);
    CHECK(bm_transport_fld_params_check(&fp) == BM_OK, "fld");
    bm_transport_fld_params f2 = fp;
    f2.bc = BM_TRANSPORT_VACUUM;
    CHECK(bm_transport_fld_params_check(&f2) == BM_ERR_ARG, "fld bc");
    f2 = fp;
    f2.limiter = (bm_transport_limiter)3;
    CHECK(bm_transport_fld_params_check(&f2) == BM_ERR_ARG, "fld limiter");
    f2 = fp;
    f2.flags = 1u;
    CHECK(bm_transport_fld_params_check(&f2) == BM_ERR_ARG, "fld flags");
    f2 = fp;
    f2.c = NAN;
    f2.n_groups = 9u;
    CHECK(bm_transport_fld_params_check(&f2) == BM_ERR_NONFINITE,
          "fld nan outranks range");
    f2 = fp;
    f2.c = 0.0f;
    CHECK(bm_transport_fld_params_check(&f2) == BM_ERR_RANGE, "fld c");
    f2 = fp;
    f2.dt = 2.0e12f;
    CHECK(bm_transport_fld_params_check(&f2) == BM_ERR_RANGE, "fld dt");
    f2 = fp;
    f2.tol = 1.0e-8f;
    CHECK(bm_transport_fld_params_check(&f2) == BM_ERR_RANGE, "fld tol");
    f2 = fp;
    f2.n_steps = 0u;
    CHECK(bm_transport_fld_params_check(&f2) == BM_ERR_RANGE, "fld steps");
    f2 = fp;
    f2.max_iters = 0u;
    CHECK(bm_transport_fld_params_check(&f2) == BM_ERR_RANGE, "fld iters");
    f2 = fld_of(grid_of(1024u, 1024u, 64u, 1.0f, 1.0f, 1.0f), 8u, 1u,
                BM_TRANSPORT_LIMITER_NONE, BM_TRANSPORT_PERIODIC, 1.0f, 0.1f);
    CHECK(bm_transport_fld_params_check(&f2) == BM_ERR_RANGE, "fld entries");
    f2.n_groups = 4u;
    CHECK(bm_transport_fld_params_check(&f2) == BM_OK, "fld entries 4");
    return 0;
}

static int test_quadrature(void)
{
    uint32_t na = 0u;
    CHECK(bm_transport_sn_quadrature(4u, NULL, NULL) == BM_ERR_ARG, "null");
    CHECK(bm_transport_sn_quadrature(3u, NULL, &na) == BM_ERR_RANGE, "order");
    static const uint32_t orders[4] = {2u, 4u, 6u, 8u};
    for (int k = 0; k < 4; k++) {
        const uint32_t N = orders[k];
        CHECK(bm_transport_sn_quadrature(N, NULL, &na) == BM_OK &&
                  na == N * (N + 2u),
              "S%u count %u", N, na);
        float *d = fnew(4u * na);
        CHECK(bm_transport_sn_quadrature(N, d, &na) == BM_OK, "S%u", N);
        double w = 0.0, m1[3] = {0.0, 0.0, 0.0}, m2 = 0.0, m4 = 0.0, m6 = 0.0;
        double mix = 0.0;
        for (uint32_t m = 0u; m < na; m++) {
            const float *v = d + 4u * m;
            const double n2 = (double)v[0] * v[0] + (double)v[1] * v[1] +
                              (double)v[2] * v[2];
            CHECK(fabs(n2 - 1.0) < 1e-6 && v[3] > 0.0f, "S%u dir %u", N, m);
            const uint32_t oct = m / (na / 8u);
            for (int a = 0; a < 3; a++) {
                CHECK((((oct >> a) & 1u) != 0u) == (v[a] < 0.0f),
                      "S%u octant order %u", N, m);
            }
            w += v[3];
            for (int a = 0; a < 3; a++) m1[a] += v[3] * v[a];
            const double mu2 = (double)v[0] * v[0];
            m2 += v[3] * mu2;
            m4 += v[3] * mu2 * mu2;
            m6 += v[3] * mu2 * mu2 * mu2;
            mix += v[3] * mu2 * v[1] * v[1];
        }
        CHECK(fabs(w - 1.0) < 1e-6, "S%u weights %.9f", N, w);
        CHECK(fabs(m1[0]) < 1e-7 && fabs(m1[1]) < 1e-7 && fabs(m1[2]) < 1e-7,
              "S%u odd moments", N);
        CHECK(fabs(m2 - 1.0 / 3.0) < 1e-6, "S%u mu^2 %.9f", N, m2);
        if (N >= 4u) {
            CHECK(fabs(m4 - 0.2) < 1e-6, "S%u mu^4 %.9f", N, m4);
            CHECK(fabs(mix - 1.0 / 15.0) < 1e-6, "S%u mu^2 eta^2 %.9f", N, mix);
        }
        if (N >= 6u) CHECK(fabs(m6 - 1.0 / 7.0) < 1e-6, "S%u mu^6 %.9f", N, m6);
        free(d);
    }
    return 0;
}

static int test_guards(void)
{
    const bm_transport_grid g = grid_of(4u, 4u, 4u, 1.0f, 1.0f, 1.0f);
    const size_t cells = cells_of(&g);
    float *sig = fnew(cells), *rays = fnew(64u), *out = fnew(64u);
    for (int i = 0; i < 8; i++) {
        float *r = rays + 8 * i;
        r[0] = r[1] = r[2] = 0.5f;
        r[4] = 1.0f;
        r[7] = 3.0f;
    }
    const bm_transport_ray_params rp = {g, 0.0f, 1u, 0u, 0u};
    bm_transport_info info;
    CHECK(bm_cpu_transport_ray_tau_f32(4u, rays, sig, out, NULL, NULL) ==
              BM_ERR_ARG,
          "ray null params");
    CHECK(bm_cpu_transport_ray_tau_f32(4u, NULL, sig, out, &rp, NULL) ==
              BM_ERR_ARG,
          "ray null rays");
    CHECK(bm_cpu_transport_ray_tau_f32(4u, rays, NULL, out, &rp, NULL) ==
              BM_ERR_ARG,
          "ray null sigma");
    CHECK(bm_cpu_transport_ray_tau_f32(0u, NULL, sig, NULL, &rp, &info) ==
              BM_OK &&
              info.cpu_items == 0u,
          "ray n = 0");
    CHECK(bm_cpu_transport_ray_tau_f32(BM_TRANSPORT_MAX_ITEMS + 1u, rays, sig,
                                       out, &rp, NULL) == BM_ERR_RANGE,
          "ray n cap");
    CHECK(bm_cpu_transport_ray_tau_f32(2u, rays, sig, rays + 8, &rp, NULL) ==
              BM_ERR_ARG,
          "ray out over rays");

    float *med = fnew(4u * cells), *flux = fnew(cells), *tally = fnew(16u);
    for (size_t c = 0u; c < cells; c++) med[4u * c] = 0.5f;
    bm_transport_mc_params mp = mc_of(g, BM_TRANSPORT_SOURCE_POINT, 1.0f, 1u);
    CHECK(bm_cpu_transport_mc_radiative_f32(8u, NULL, flux, tally, &mp,
                                            NULL) == BM_ERR_ARG,
          "mc null medium");
    CHECK(bm_cpu_transport_mc_radiative_f32(8u, med, flux, NULL, &mp, NULL) ==
              BM_ERR_ARG,
          "mc null tally");
    CHECK(bm_cpu_transport_mc_radiative_f32(8u, med, med + 4, tally, &mp,
                                            NULL) == BM_ERR_ARG,
          "mc flux over medium");
    CHECK(bm_cpu_transport_mc_radiative_f32(8u, med, flux, flux + 8, &mp,
                                            NULL) == BM_ERR_ARG,
          "mc tally over flux");
    for (size_t c = 0u; c < cells; c++) flux[c] = 7.0f;
    for (int k = 0; k < 16; k++) tally[k] = 7.0f;
    CHECK(bm_cpu_transport_mc_radiative_f32(0u, med, flux, tally, &mp,
                                            &info) == BM_OK,
          "mc n = 0");
    for (size_t c = 0u; c < cells; c++) CHECK(flux[c] == 0.0f, "mc 0 flux");
    for (int k = 0; k < 16; k++) CHECK(tally[k] == 0.0f, "mc 0 tally");

    const uint32_t G = 1u;
    uint32_t *mat = (uint32_t *)xcalloc(cells * 4u);
    float xs[4] = {1.0f, 0.5f, 1.0f, 0.2f}, src[24], gen[8];
    for (int i = 0; i < 24; i++) src[i] = 2.0f;
    const bm_transport_keff_params kp = {g, G, 1u, 2u, BM_TRANSPORT_REFLECT,
                                         1u, 0u, 0u};
    CHECK(bm_cpu_transport_mc_keff_f32(0u, mat, xs, src, gen, &kp, NULL) ==
              BM_ERR_RANGE,
          "keff n = 0");
    CHECK(bm_cpu_transport_mc_keff_f32(8u, mat, xs, NULL, gen, &kp, NULL) ==
              BM_ERR_ARG,
          "keff null src");
    CHECK(bm_cpu_transport_mc_keff_f32(8u, mat, xs, src, src + 2, &kp,
                                       NULL) == BM_ERR_ARG,
          "keff gen over src");

    float *st = fnew(cells), *ss = fnew(cells), *q = fnew(cells);
    float *phi = fnew(cells), *psi = fnew(8u * cells);
    for (size_t c = 0u; c < cells; c++) st[c] = 1.0f;
    const bm_transport_sn_params sp = sn_of(g, 2u, BM_TRANSPORT_SN_DD, 2u);
    CHECK(bm_cpu_transport_sn_sweep_f32(st, ss, NULL, phi, NULL, &sp, NULL) ==
              BM_ERR_ARG,
          "sn null q");
    CHECK(bm_cpu_transport_sn_sweep_f32(st, ss, q, NULL, NULL, &sp, NULL) ==
              BM_ERR_ARG,
          "sn null phi");
    CHECK(bm_cpu_transport_sn_sweep_f32(st, ss, q, phi, phi, &sp, NULL) ==
              BM_ERR_ARG,
          "sn psi over phi");
    CHECK(bm_cpu_transport_sn_sweep_f32(st, ss, q, phi, st, &sp, NULL) ==
              BM_ERR_ARG,
          "sn psi over sigma");

    float *e = fnew(cells), *fl = fnew(3u * cells);
    const bm_transport_fld_params fp =
        fld_of(g, 1u, 1u, BM_TRANSPORT_LIMITER_LP, BM_TRANSPORT_REFLECT, 1.0f,
               0.1f);
    CHECK(bm_cpu_transport_fld_step_f32(NULL, ss, st, NULL, NULL, &fp,
                                        NULL) == BM_ERR_ARG,
          "fld null e");
    CHECK(bm_cpu_transport_fld_step_f32(e, ss, st, NULL, e, &fp, NULL) ==
              BM_ERR_ARG,
          "fld flux over e");
    CHECK(bm_cpu_transport_fld_step_f32(e, ss, st, NULL, NULL, &fp, &info) ==
              BM_OK &&
              info.cpu_items == cells,
          "fld without q or flux");
    free(sig);
    free(rays);
    free(out);
    free(med);
    free(flux);
    free(tally);
    free(mat);
    free(st);
    free(ss);
    free(q);
    free(phi);
    free(psi);
    free(e);
    free(fl);
    return 0;
}

// ---------------------------------------------------------------------------
// Ray optical depth
// ---------------------------------------------------------------------------

static void rand_ray(uint64_t *s, const double *len, float *r)
{
    for (int a = 0; a < 3; a++) r[a] = rng_f(s, -2.0, len[a] + 2.0);
    const double u = rng_u01(s);
    if (u < 0.1) {
        const int ax = (int)(rng_u01(s) * 3.0) % 3;
        r[4] = r[5] = r[6] = 0.0f;
        r[4 + ax] = rng_u01(s) < 0.5 ? -1.0f : 1.0f;
    } else if (u < 0.15) {
        for (int a = 0; a < 3; a++) r[4 + a] = rng_u01(s) < 0.5 ? -1.0f : 1.0f;
    } else {
        for (int a = 0; a < 3; a++) r[4 + a] = rng_f(s, -1.0, 1.0);
        if (fabsf(r[4]) + fabsf(r[5]) + fabsf(r[6]) < 1e-3f) r[4] = 1.0f;
    }
    r[3] = rng_f(s, 0.0, 2.0);
    r[7] = r[3] + rng_f(s, 0.0, 30.0);
}

static int test_ray_double_reference(void)
{
    const bm_transport_grid g = grid_of(7u, 5u, 6u, 0.7f, 1.1f, 0.9f);
    const size_t cells = cells_of(&g);
    double len[3];
    grid_len(&g, len);
    uint64_t s = 14301u;
    float *sig = fnew(cells);
    for (size_t c = 0u; c < cells; c++) sig[c] = rng_f(&s, 0.0, 3.0);
    const uint32_t n = 3001u;
    float *rays = fnew(8u * n), *out = fnew(4u * n), *out2 = fnew(4u * n);
    for (uint32_t i = 0u; i < n; i++) rand_ray(&s, len, rays + 8u * i);
    float *z = rays + 8u * (n - 1u);
    z[3] = z[7] = 1.0f;
    double *tau = dnew(n), *T = dnew(n), *ct = dnew(n), *cT = dnew(n);
    double sum = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        tau[i] = d_ray_tau(&g, sig, rays + 8u * i);
        T[i] = exp(-tau[i]);
        sum += tau[i];
    }
    const bm_transport_ray_params p = {g, 0.0f, 5u, 0u, 0u};
    bm_transport_info info;
    CHECK(bm_cpu_transport_ray_tau_f32(n, rays, sig, out, &p, &info) == BM_OK,
          "ray");
    for (uint32_t i = 0u; i < n; i++) {
        ct[i] = out[4u * i];
        cT[i] = out[4u * i + 1u];
        CHECK(fabs(ct[i] - tau[i]) <= 2e-5 * (1.0 + tau[i]),
              "ray %u tau %.9g ref %.9g", i, ct[i], tau[i]);
        CHECK(out[4u * i + 2u] == out[4u * i + 1u] &&
                  out[4u * i + 3u] == -1.0f,
              "ray %u without tracking", i);
    }
    double e = 0.0, r = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        e += (ct[i] - tau[i]) * (ct[i] - tau[i]);
        r += tau[i] * tau[i];
    }
    CHECK(sqrt(e / r) < 1e-5, "tau rel_l2 %.3g", sqrt(e / r));
    e = r = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        e += (cT[i] - T[i]) * (cT[i] - T[i]);
        r += T[i] * T[i];
    }
    CHECK(sqrt(e / r) < 1e-5, "T rel_l2 %.3g", sqrt(e / r));
    CHECK(out[4u * (n - 1u)] == 0.0f && out[4u * (n - 1u) + 1u] == 1.0f,
          "empty segment");
    CHECK(rel_diff(info.totals[0], sum) < 1e-5 && info.events == 0u &&
              info.cpu_items == n,
          "ray info %.9g %.9g", info.totals[0], sum);
    // The direction's length does not matter.
    for (uint32_t i = 0u; i < n; i++) {
        for (int a = 4; a < 7; a++) rays[8u * i + (uint32_t)a] *= 1000.0f;
    }
    CHECK(bm_cpu_transport_ray_tau_f32(n, rays, sig, out2, &p, NULL) == BM_OK,
          "scaled");
    CHECK(rel_l2_ff(out2, out, 4u * n) < 1e-6, "scaled direction %.3g",
          rel_l2_ff(out2, out, 4u * n));
    free(sig);
    free(rays);
    free(out);
    free(out2);
    free(tau);
    free(T);
    free(ct);
    free(cT);
    return 0;
}

static int test_ray_beer_lambert(void)
{
    const bm_transport_grid g = grid_of(12u, 10u, 16u, 0.5f, 0.5f, 0.25f);
    const size_t cells = cells_of(&g);
    double len[3];
    grid_len(&g, len);
    float *sig = fnew(cells);
    const uint32_t n = 512u;
    float *rays = fnew(8u * n), *out = fnew(4u * n);
    uint64_t s = 14302u;
    const bm_transport_ray_params p = {g, 0.0f, 1u, 0u, 0u};
    // Homogeneous: T = exp(-sigma L) over the chord inside the box.
    for (size_t c = 0u; c < cells; c++) sig[c] = 0.8f;
    for (uint32_t i = 0u; i < n; i++) {
        float *r = rays + 8u * i;
        for (int a = 0; a < 3; a++) r[a] = rng_f(&s, 0.1 * len[a], 0.9 * len[a]);
        for (int a = 0; a < 3; a++) r[4 + a] = rng_f(&s, -1.0, 1.0);
        r[3] = 0.0f;
        r[7] = 100.0f;
    }
    CHECK(bm_cpu_transport_ray_tau_f32(n, rays, sig, out, &p, NULL) == BM_OK,
          "homogeneous");
    for (uint32_t i = 0u; i < n; i++) {
        const float *r = rays + 8u * i;
        double d[3] = {r[4], r[5], r[6]};
        const double m = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        for (int a = 0; a < 3; a++) d[a] /= m;
        const double o[3] = {r[0], r[1], r[2]};
        const double L = d_exit(len, o, d);
        const double T = exp(-0.8 * L);
        CHECK(fabs(out[4u * i + 1u] - T) <= 1e-6 * T + 1e-12,
              "homogeneous %u T %.9g ref %.9g", i, out[4u * i + 1u], T);
    }
    // Layered in z: tau = sum_k sigma_k dz / |cos theta|.
    float lay[16];
    for (int k = 0; k < 16; k++) lay[k] = rng_f(&s, 0.0, 2.0);
    for (size_t c = 0u; c < cells; c++) sig[c] = lay[c / (12u * 10u)];
    double *ref = dnew(n);
    for (uint32_t i = 0u; i < n; i++) {
        float *r = rays + 8u * i;
        r[0] = rng_f(&s, 2.5, 3.5);
        r[1] = rng_f(&s, 2.0, 3.0);
        r[2] = 0.0f;
        r[4] = rng_f(&s, -0.1, 0.1);
        r[5] = rng_f(&s, -0.1, 0.1);
        r[6] = 1.0f;
        r[3] = 0.0f;
        r[7] = 100.0f;
        const double m = sqrt((double)r[4] * r[4] + (double)r[5] * r[5] + 1.0);
        double t = 0.0;
        for (int k = 0; k < 16; k++) t += lay[k] * 0.25 * m;
        ref[i] = exp(-t);
    }
    CHECK(bm_cpu_transport_ray_tau_f32(n, rays, sig, out, &p, NULL) == BM_OK,
          "layered");
    for (uint32_t i = 0u; i < n; i++) {
        CHECK(fabs(out[4u * i + 1u] - ref[i]) <= 1e-6 * ref[i] + 1e-12,
              "layered %u T %.9g ref %.9g", i, out[4u * i + 1u], ref[i]);
    }
    free(sig);
    free(rays);
    free(out);
    free(ref);
    return 0;
}

// One segment repeated: the share without a real collision, the mean ratio
// estimate and the collision-depth distribution against exact T.
static int test_ray_tracking_statistics(void)
{
    const bm_transport_grid g = grid_of(10u, 4u, 4u, 0.4f, 1.0f, 1.0f);
    const size_t cells = cells_of(&g);
    float *sig = fnew(cells);
    for (size_t c = 0u; c < cells; c++) {
        sig[c] = (c % 10u) < 5u ? 0.3f : 1.2f;
    }
    const uint32_t n = 200000u;
    float *rays = fnew(8u * n), *out = fnew(4u * n), *out1 = fnew(4u * n);
    const float r0[8] = {0.05f, 2.1f, 1.9f, 0.0f, 1.0f, 0.0f, 0.0f, 3.5f};
    for (uint32_t i = 0u; i < n; i++) memcpy(rays + 8u * i, r0, sizeof r0);
    const double tau = d_ray_tau(&g, sig, r0), T = exp(-tau);
    float rh[8];
    memcpy(rh, r0, sizeof rh);
    rh[7] = 1.75f;
    const double ph = 1.0 - exp(-d_ray_tau(&g, sig, rh));
    bm_transport_ray_params p = {g, 1.5f, 143u, 0u, BM_TRANSPORT_RAY_TRACK};
    bm_transport_info info;
    CHECK(bm_cpu_transport_ray_tau_f32(n, rays, sig, out, &p, &info) == BM_OK,
          "track");
    uint32_t miss = 0u, half = 0u;
    double rs = 0.0, rq = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        const float *o = out + 4u * i;
        if (o[3] < 0.0f) {
            miss++;
        } else {
            CHECK(o[3] >= 0.0f && o[3] <= 3.5f, "collision depth %g", o[3]);
            if (o[3] < 1.75f) half++;
        }
        rs += o[2];
        rq += (double)o[2] * o[2];
    }
    const double pm = (double)miss / n, sm = sqrt(T * (1.0 - T) / n);
    CHECK(fabs(pm - T) <= 3.0 * sm, "Woodcock T %.6f exact %.6f (3 sigma %.2g)",
          pm, T, 3.0 * sm);
    const double mr = rs / n, sr = sqrt(fmax(rq / n - mr * mr, 0.0) / n);
    CHECK(fabs(mr - T) <= 3.0 * sr, "ratio T %.6f exact %.6f (3 sigma %.2g)",
          mr, T, 3.0 * sr);
    const double phat = (double)half / n, sh = sqrt(ph * (1.0 - ph) / n);
    CHECK(fabs(phat - ph) <= 3.0 * sh, "collision CDF %.6f exact %.6f", phat,
          ph);
    CHECK(info.events == n - miss, "hits %u", info.events);
    p.threads = 1u;
    CHECK(bm_cpu_transport_ray_tau_f32(n, rays, sig, out1, &p, NULL) == BM_OK,
          "one thread");
    CHECK(memcmp(out, out1, (size_t)n * 16u) == 0,
          "thread count changes the draws");
    free(sig);
    free(rays);
    free(out);
    free(out1);
    return 0;
}

// ---------------------------------------------------------------------------
// Monte Carlo photons
// ---------------------------------------------------------------------------

static void mc_balance(const float *tally, double *t)
{
    for (int k = 0; k < 8; k++) t[k] = (double)tally[2 * k] + tally[2 * k + 1];
}

static int test_mc_double_reference(void)
{
    const bm_transport_grid g = grid_of(10u, 9u, 8u, 0.5f, 0.6f, 0.55f);
    const size_t cells = cells_of(&g);
    static const float gs[2] = {0.5f, -0.4f};
    for (int gi = 0; gi < 2; gi++) {
        float *med = fnew(4u * cells), *flux = fnew(cells), tally[16];
        for (size_t c = 0u; c < cells; c++) {
            med[4u * c] = 0.3f;
            med[4u * c + 1u] = 0.9f;
            med[4u * c + 2u] = gs[gi];
        }
        bm_transport_mc_params p =
            mc_of(g, BM_TRANSPORT_SOURCE_POINT, 1.5f, 1431u + (uint64_t)gi);
        p.flags = BM_TRANSPORT_MC_NEE;
        p.rr_weight = 0.2f;
        p.max_events = gi == 0 ? BM_TRANSPORT_MAX_EVENTS : 3u;
        p.power = 2.5f;
        const uint32_t n = 20000u;
        bm_transport_info info;
        CHECK(bm_cpu_transport_mc_radiative_f32(n, med, flux, tally, &p,
                                                &info) == BM_OK,
              "mc");
        d_mc m;
        memset(&m, 0, sizeof m);
        m.g = g;
        grid_len(&g, m.len);
        m.vol = cell_vol(&g);
        m.hmin = 0.5;
        m.sa = 0.3f;
        m.ss = 0.9f;
        m.gg = gs[gi];
        m.maj = p.sigma_major;
        const float w0 = (float)((double)p.power / n);
        m.w0 = w0;
        m.wrr = p.rr_weight * w0;
        for (int a = 0; a < 3; a++) {
            m.src[a] = p.source[a];
            m.det[a] = p.detector[a];
        }
        m.nee = 1;
        m.max_events = p.max_events;
        m.seed = p.seed;
        double *dflux = dnew(cells), dt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint32_t i = 0u; i < n; i++) d_photon(&m, i, dflux, dt);
        const double fe = rel_l2_fd(flux, dflux, cells);
        CHECK(fe < 1e-4, "g %.1f flux rel_l2 %.3g", gs[gi], fe);
        double t[8];
        mc_balance(tally, t);
        for (int k = 0; k < 8; k++) {
            const double tol = k == 4 ? 1e-4 * dt[0] : 1e-4 * fabs(dt[k]);
            CHECK(fabs(t[k] - dt[k]) <= tol + 1e-12,
                  "g %.1f tally %d %.9g ref %.9g", gs[gi], k, t[k], dt[k]);
        }
        CHECK(fabs(t[0] + t[4] - t[1] - t[2] - t[3]) < 1e-5 * t[0],
              "balance %.9g", t[0] + t[4] - t[1] - t[2] - t[3]);
        CHECK(gi == 0 || (t[3] > 0.0 && info.events > 0u),
              "max_events survivors %u", info.events);
        free(med);
        free(flux);
        free(dflux);
    }
    return 0;
}

// Mean of exp(-sigma s(Omega)) over directions from x0, s the distance to the
// wall: the escape probability of a point source in a pure absorber.
static double d_escape(const double *len, const double *x0, double sigma)
{
    const int nm = 1000, np = 2000;
    double sum = 0.0;
    for (int i = 0; i < nm; i++) {
        const double mu = -1.0 + (i + 0.5) * 2.0 / nm;
        const double st = sqrt(1.0 - mu * mu);
        for (int j = 0; j < np; j++) {
            const double ph = (j + 0.5) * 2.0 * PI_D / np;
            const double d[3] = {st * cos(ph), st * sin(ph), mu};
            sum += exp(-sigma * d_exit(len, x0, d));
        }
    }
    return sum / ((double)nm * np);
}

static int test_mc_point_absorber(void)
{
    const bm_transport_grid g = grid_of(16u, 16u, 16u, 0.25f, 0.25f, 0.25f);
    const size_t cells = cells_of(&g);
    double len[3];
    grid_len(&g, len);
    float *med = fnew(4u * cells), *flux = fnew(cells), tally[16];
    for (size_t c = 0u; c < cells; c++) med[4u * c] = 0.5f;
    bm_transport_mc_params p = mc_of(g, BM_TRANSPORT_SOURCE_POINT, 0.8f, 7u);
    p.source[0] = 1.3f;
    p.source[1] = 2.1f;
    p.source[2] = 1.7f;
    p.detector[0] = 2.9f;
    p.detector[1] = 2.6f;
    p.detector[2] = 3.1f;
    p.flags = BM_TRANSPORT_MC_NEE;
    p.power = 3.0f;
    const uint32_t n = 200000u;
    bm_transport_info info;
    CHECK(bm_cpu_transport_mc_radiative_f32(n, med, flux, tally, &p, &info) ==
              BM_OK,
          "mc");
    double t[8];
    mc_balance(tally, t);
    const double x0[3] = {p.source[0], p.source[1], p.source[2]};
    const double E = d_escape(len, x0, 0.5);
    const double pe = t[2] / p.power, se = sqrt(E * (1.0 - E) / n);
    CHECK(fabs(pe - E) <= 4.0 * se, "escape %.6f exact %.6f", pe, E);
    CHECK(fabs(t[0] - p.power) < 1e-6 * p.power &&
              fabs(t[1] + t[2] - t[0]) < 1e-5 * t[0] && t[3] == 0.0 &&
              t[4] == 0.0 && t[6] == 0.0 && t[7] == 0.0,
          "pure absorber balance %.9g %.9g %.9g", t[0], t[1], t[2]);
    double r = 0.0;
    for (int a = 0; a < 3; a++) {
        const double v = (double)p.detector[a] - p.source[a];
        r += v * v;
    }
    r = sqrt(r);
    const double nee = p.power * exp(-0.5 * r) / (4.0 * PI_D * r * r);
    CHECK(rel_diff(t[5], nee) < 1e-5, "point detector %.9g exact %.9g", t[5],
          nee);
    double fsum = 0.0;
    for (size_t c = 0u; c < cells; c++) fsum += flux[c];
    const double abs_track = 0.5 * fsum * cell_vol(&g) / p.power;
    CHECK(fabs(abs_track - (1.0 - E)) < 0.01,
          "track-length absorption %.5f exact %.5f", abs_track, 1.0 - E);
    free(med);
    free(flux);
    return 0;
}

static int test_mc_hg_moments(void)
{
    const bm_transport_grid g = grid_of(12u, 12u, 12u, 0.5f, 0.5f, 0.5f);
    const size_t cells = cells_of(&g);
    static const float gs[3] = {0.6f, -0.4f, 0.0f};
    for (int k = 0; k < 3; k++) {
        float *med = fnew(4u * cells), *flux = fnew(cells), tally[16];
        for (size_t c = 0u; c < cells; c++) {
            med[4u * c] = 0.05f;
            med[4u * c + 1u] = 1.0f;
            med[4u * c + 2u] = gs[k];
        }
        bm_transport_mc_params p =
            mc_of(g, BM_TRANSPORT_SOURCE_POINT, 1.05f, 300u + (uint64_t)k);
        const uint32_t n = 100000u;
        CHECK(bm_cpu_transport_mc_radiative_f32(n, med, flux, tally, &p,
                                                NULL) == BM_OK,
              "mc");
        double t[8];
        mc_balance(tally, t);
        const double gd = gs[k], m = t[6] / t[7];
        const double var = (1.0 + 2.0 * gd * gd) / 3.0 - gd * gd;
        const double se = sqrt(var / t[7]);
        CHECK(fabs(m - gd) < 2.0 * se, "HG g %.2f mean cosine %.6f (2 sigma %.2g)",
              gd, m, 2.0 * se);
        CHECK(fabs(t[0] + t[4] - t[1] - t[2] - t[3]) < 1e-5 * t[0],
              "balance g %.2f", gd);
        free(med);
        free(flux);
    }
    return 0;
}

// A normal beam through a pure absorber: transmission exp(-sigma L) and the
// flux exp(-sigma x) along the beam line.
static int test_mc_slab_beam(void)
{
    const bm_transport_grid g = grid_of(20u, 3u, 3u, 0.2f, 1.0f, 1.0f);
    const size_t cells = cells_of(&g);
    float *med = fnew(4u * cells), *flux = fnew(cells), tally[16];
    const double sig = 0.6;
    for (size_t c = 0u; c < cells; c++) med[4u * c] = (float)sig;
    bm_transport_mc_params p = mc_of(g, BM_TRANSPORT_SOURCE_BEAM, 0.6f, 11u);
    p.source[0] = 0.0f;
    p.source[1] = 1.5f;
    p.source[2] = 1.5f;
    p.beam_dir[0] = 1.0f;
    p.flags = BM_TRANSPORT_MC_NEE;
    const uint32_t n = 200000u;
    CHECK(bm_cpu_transport_mc_radiative_f32(n, med, flux, tally, &p, NULL) ==
              BM_OK,
          "beam");
    double t[8];
    mc_balance(tally, t);
    const double T = exp(-sig * 4.0), se = sqrt(T * (1.0 - T) / n);
    CHECK(fabs(t[2] - T) <= 4.0 * se, "slab transmission %.6f exact %.6f",
          t[2], T);
    CHECK(t[5] == 0.0, "beam has no source next-event term");
    const double V = cell_vol(&g);
    for (uint32_t i = 0u; i < 20u; i++) {
        const size_t c = (1u * 3u + 1u) * 20u + i;
        const double a = 0.2 * i, b = a + 0.2;
        const double ref = (exp(-sig * a) - exp(-sig * b)) / sig / V;
        CHECK(fabs(flux[c] - ref) < 0.02 * ref, "beam flux %u %.6g exact %.6g",
              i, flux[c], ref);
    }
    for (size_t c = 0u; c < cells; c++) {
        if (c / 20u != 4u) CHECK(flux[c] == 0.0f, "flux off the beam line");
    }
    free(med);
    free(flux);
    return 0;
}

// Emission in two cells at 1 : 3 seen from a point detector in vacuum.
static int test_mc_volume_source(void)
{
    const bm_transport_grid g = grid_of(10u, 10u, 10u, 1.0f, 1.0f, 1.0f);
    const size_t cells = cells_of(&g);
    float *med = fnew(4u * cells), *flux = fnew(cells), tally[16];
    const size_t ca = (2u * 10u + 3u) * 10u + 2u, cb = (7u * 10u + 6u) * 10u + 7u;
    med[4u * ca + 3u] = 1.0f;
    med[4u * cb + 3u] = 3.0f;
    bm_transport_mc_params p = mc_of(g, BM_TRANSPORT_SOURCE_VOLUME, 0.01f, 5u);
    p.flags = BM_TRANSPORT_MC_NEE;
    p.detector[0] = 9.5f;
    p.detector[1] = 0.5f;
    p.detector[2] = 0.5f;
    const uint32_t n = 100000u;
    CHECK(bm_cpu_transport_mc_radiative_f32(n, med, flux, tally, &p, NULL) ==
              BM_OK,
          "volume");
    double t[8];
    mc_balance(tally, t);
    double ref = 0.0;
    const size_t cs[2] = {ca, cb};
    const double wt[2] = {0.25, 0.75};
    for (int k = 0; k < 2; k++) {
        const double o[3] = {(double)(cs[k] % 10u), (double)(cs[k] / 10u % 10u),
                             (double)(cs[k] / 100u)};
        const int m = 40;
        double s = 0.0;
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < m; j++) {
                for (int l = 0; l < m; l++) {
                    const double x = o[0] + (i + 0.5) / m - 9.5;
                    const double y = o[1] + (j + 0.5) / m - 0.5;
                    const double z = o[2] + (l + 0.5) / m - 0.5;
                    s += 1.0 / (x * x + y * y + z * z);
                }
            }
        }
        ref += wt[k] * s / ((double)m * m * m);
    }
    ref /= 4.0 * PI_D;
    CHECK(rel_diff(t[5], ref) < 1e-3, "volume detector %.7g exact %.7g", t[5],
          ref);
    CHECK(fabs(t[2] - 1.0) < 1e-6 && t[1] == 0.0, "vacuum escape");
    for (size_t c = 0u; c < cells; c++) med[4u * c + 3u] = 0.0f;
    CHECK(bm_cpu_transport_mc_radiative_f32(n, med, flux, tally, &p, NULL) ==
              BM_ERR_RANGE,
          "no emission");
    free(med);
    free(flux);
    return 0;
}

// ---------------------------------------------------------------------------
// k-eigenvalue
// ---------------------------------------------------------------------------

static void uniform_sites(uint64_t *s, const bm_transport_grid *g, float *src,
                          uint32_t n)
{
    double len[3];
    grid_len(g, len);
    for (uint32_t i = 0u; i < n; i++) {
        for (int a = 0; a < 3; a++) {
            src[3u * i + (uint32_t)a] = rng_f(s, 0.0, len[a]);
        }
    }
}

typedef struct keff_case {
    bm_transport_keff_params p;
    uint32_t n;
    uint32_t *mat;
    float *xs, *src, *gen;
} keff_case;

static void keff_make(keff_case *k, bm_transport_grid g, uint32_t G,
                      const float *row, uint32_t n, uint32_t n_gen,
                      bm_transport_bc bc, uint64_t seed)
{
    memset(k, 0, sizeof *k);
    const bm_transport_keff_params p = {g, G, 1u, n_gen, bc, seed, 0u, 0u};
    k->p = p;
    k->n = n;
    k->mat = (uint32_t *)xcalloc(cells_of(&g) * 4u);
    k->xs = fdup(row, xs_row(G));
    k->src = fnew(3u * n);
    k->gen = fnew(4u * n_gen);
    uint64_t s = seed;
    uniform_sites(&s, &g, k->src, n);
}

static void keff_free(keff_case *k)
{
    free(k->mat);
    free(k->xs);
    free(k->src);
    free(k->gen);
}

static int keff_run(keff_case *k, bm_transport_info *info)
{
    return bm_cpu_transport_mc_keff_f32(k->n, k->mat, k->xs, k->src, k->gen,
                                        &k->p, info) == BM_OK;
}

// sigma_s = 0 makes the collision estimate exact: k = nu_sigma_f / sigma_a.
static int test_keff_exact_infinite(void)
{
    const bm_transport_grid g = grid_of(6u, 6u, 6u, 1.0f, 1.0f, 1.0f);
    const float one[4] = {1.5f, 1.35f, 1.0f, 0.0f};
    keff_case k;
    keff_make(&k, g, 1u, one, 4096u, 5u, BM_TRANSPORT_REFLECT, 21u);
    bm_transport_info info;
    CHECK(keff_run(&k, &info), "1 group");
    double kt = 0.0;
    for (uint32_t q = 0u; q < 5u; q++) {
        CHECK(fabs(k.gen[4u * q] - 0.9) < 1e-4 * 0.9 && k.gen[4u * q + 3u] == 0.0f,
              "1 group k %.7f", k.gen[4u * q]);
        kt += k.gen[4u * q + 1u];
    }
    kt /= 5.0;
    CHECK(fabs(kt - 0.9) < 4.0 * 0.9 / sqrt(5.0 * 4096.0),
          "1 group track length %.5f", kt);
    CHECK(info.iterations == 5u && fabs(info.totals[4] - 0.9) < 1e-4,
          "info %u %.7f", info.iterations, info.totals[4]);
    keff_free(&k);
    // Group 1 always scatters down, group 2 always absorbs:
    // k = nsf1 / sr1 + s12 nsf2 / (sr1 sa2).
    const float two[10] = {0.8f, 1.25f, 0.2f, 1.5f, 1.0f, 0.0f,
                           0.0f, 0.8f, 0.0f, 0.0f};
    keff_make(&k, g, 2u, two, 4096u, 4u, BM_TRANSPORT_REFLECT, 22u);
    CHECK(keff_run(&k, &info), "2 groups");
    const double k2 = 0.2 / 0.8 + 0.8 * 1.5 / (0.8 * 1.25);
    for (uint32_t q = 0u; q < 4u; q++) {
        CHECK(fabs(k.gen[4u * q] - k2) < 1e-3 * k2, "2 group k %.7f exact %.7f",
              k.gen[4u * q], k2);
    }
    keff_free(&k);
    return 0;
}

static int test_keff_infinite_statistics(void)
{
    const bm_transport_grid g = grid_of(8u, 8u, 8u, 1.0f, 1.0f, 1.0f);
    const float two[10] = {1.0f, 1.5f, 0.1f, 0.6f, 1.0f, 0.0f,
                           0.5f, 0.3f, 0.0f, 1.2f};
    const double k2 = 0.1 / 0.5 + 0.3 * 0.6 / (0.5 * 0.3);
    keff_case k;
    const uint32_t ng = 30u;
    keff_make(&k, g, 2u, two, 20000u, ng, BM_TRANSPORT_REFLECT, 23u);
    bm_transport_info info;
    CHECK(keff_run(&k, &info), "2 groups");
    double m = 0.0, v = 0.0;
    for (uint32_t q = 0u; q < ng; q++) m += k.gen[4u * q];
    m /= ng;
    for (uint32_t q = 0u; q < ng; q++) {
        v += (k.gen[4u * q] - m) * (k.gen[4u * q] - m);
    }
    const double se = sqrt(v / (ng - 1u) / ng);
    CHECK(fabs(m - k2) < 4.0 * se, "2 group k %.6f exact %.6f (sigma %.2g)", m,
          k2, se);
    CHECK(fabs(info.totals[5] - k2) < 0.01 * k2, "track length %.6f",
          info.totals[5]);
    CHECK(k.gen[4u * (ng - 1u) + 2u] > 8.9f, "entropy %.4f",
          k.gen[4u * (ng - 1u) + 2u]);
    keff_free(&k);
    return 0;
}

static int test_keff_double_reference(void)
{
    const float two[10] = {1.0f, 1.5f, 0.1f, 0.6f, 0.7f, 0.3f,
                           0.5f, 0.3f, 0.1f, 1.2f};
    static const bm_transport_bc bcs[2] = {BM_TRANSPORT_REFLECT,
                                           BM_TRANSPORT_VACUUM};
    for (int b = 0; b < 2; b++) {
        const bm_transport_grid g = grid_of(5u, 4u, 6u, 0.8f, 1.1f, 0.7f);
        keff_case k;
        keff_make(&k, g, 2u, two, 4000u, 1u, bcs[b], 31u + (uint64_t)b);
        float *src0 = fdup(k.src, 3u * k.n);
        CHECK(keff_run(&k, NULL), "keff");
        double ref[4];
        d_keff_row(&k.p, k.xs, src0, k.n, ref);
        const double e = rel_l2_fd(k.gen, ref, 4u);
        CHECK(e < 1e-4, "bc %d row %.7f %.7f %.6f %.6f ref %.7f %.7f %.6f %.6f",
              b, k.gen[0], k.gen[1], k.gen[2], k.gen[3], ref[0], ref[1], ref[2],
              ref[3]);
        CHECK(b == 0 ? k.gen[3] == 0.0f : k.gen[3] > 0.1f, "leakage %.4f",
              k.gen[3]);
        free(src0);
        keff_free(&k);
    }
    return 0;
}

static int test_keff_buckling(void)
{
    const float one[4] = {1.0f, 0.6f, 1.0f, 0.5f};
    double prev = 0.0;
    static const uint32_t sizes[3] = {2u, 4u, 8u};
    for (int s = 0; s < 3; s++) {
        const uint32_t L = sizes[s];
        keff_case k;
        keff_make(&k, grid_of(L, L, L, 1.0f, 1.0f, 1.0f), 1u, one, 20000u, 8u,
                  BM_TRANSPORT_VACUUM, 40u + (uint64_t)s);
        bm_transport_info info;
        CHECK(keff_run(&k, &info), "cube %u", L);
        const double kk = info.totals[4];
        CHECK(kk < 1.2 && kk > prev && k.gen[3] > 0.0f,
              "bare cube %u k %.5f (previous %.5f, leak %.4f)", L, kk, prev,
              k.gen[3]);
        prev = kk;
        keff_free(&k);
    }
    return 0;
}

static int test_keff_sites_and_determinism(void)
{
    const bm_transport_grid g = grid_of(8u, 8u, 8u, 1.0f, 1.0f, 1.0f);
    const float one[4] = {1.0f, 0.6f, 1.0f, 0.5f};
    keff_case k;
    keff_make(&k, g, 1u, one, 20000u, 3u, BM_TRANSPORT_VACUUM, 50u);
    float *src0 = fdup(k.src, 3u * k.n);
    CHECK(keff_run(&k, NULL), "keff");
    CHECK(k.gen[2] > 8.9f, "initial entropy %.4f", k.gen[2]);
    for (uint32_t i = 0u; i < 3u * k.n; i++) {
        CHECK(k.src[i] >= 0.0f && k.src[i] <= 8.0f, "site %u = %g", i,
              k.src[i]);
    }
    float *src1 = fdup(k.src, 3u * k.n), *gen1 = fdup(k.gen, 12u);
    memcpy(k.src, src0, 12u * k.n);
    k.p.threads = 1u;
    CHECK(keff_run(&k, NULL), "one thread");
    CHECK(memcmp(k.src, src1, 12u * k.n) == 0, "sites depend on threads");
    CHECK(rel_l2_ff(k.gen, gen1, 12u) < 1e-6, "rows depend on threads");
    // chi summing to 0 emits in group 0, as chi = (1, 0) does.
    const float a[10] = {1.0f, 1.2f, 0.2f, 0.6f, 1.0f, 0.0f,
                         0.4f, 0.3f, 0.1f, 0.8f};
    float b[10];
    memcpy(b, a, sizeof b);
    b[4] = 0.0f;
    keff_case ka, kb;
    keff_make(&ka, g, 2u, a, 4096u, 2u, BM_TRANSPORT_REFLECT, 51u);
    keff_make(&kb, g, 2u, b, 4096u, 2u, BM_TRANSPORT_REFLECT, 51u);
    CHECK(keff_run(&ka, NULL) && keff_run(&kb, NULL), "chi");
    CHECK(memcmp(ka.gen, kb.gen, 32u) == 0 &&
              memcmp(ka.src, kb.src, 12u * 4096u) == 0,
          "zero chi emits in group 0");
    keff_free(&ka);
    keff_free(&kb);
    // No fission at all.
    const float dead[4] = {1.0f, 0.0f, 1.0f, 0.5f};
    keff_case kd;
    keff_make(&kd, g, 1u, dead, 1024u, 2u, BM_TRANSPORT_REFLECT, 52u);
    CHECK(bm_cpu_transport_mc_keff_f32(kd.n, kd.mat, kd.xs, kd.src, kd.gen,
                                       &kd.p, NULL) == BM_ERR_RANGE,
          "no fission");
    keff_free(&kd);
    free(src0);
    free(src1);
    free(gen1);
    keff_free(&k);
    return 0;
}

// ---------------------------------------------------------------------------
// Discrete ordinates
// ---------------------------------------------------------------------------

typedef struct sn_case {
    bm_transport_grid g;
    size_t cells;
    uint32_t na;
    float *st, *ss, *q, *phi0;
} sn_case;

static void sn_make(sn_case *c, bm_transport_grid g, uint32_t order,
                    int aniso, uint64_t seed)
{
    memset(c, 0, sizeof *c);
    c->g = g;
    c->cells = cells_of(&g);
    bm_transport_sn_quadrature(order, NULL, &c->na);
    uint64_t s = seed;
    c->st = fnew(c->cells);
    c->ss = fnew(c->cells);
    c->phi0 = fnew(c->cells);
    const size_t nq = aniso ? (size_t)c->na * c->cells : c->cells;
    c->q = fnew(nq);
    for (size_t i = 0u; i < c->cells; i++) {
        c->st[i] = rng_f(&s, 0.2, 2.0);
        c->ss[i] = c->st[i] * rng_f(&s, 0.0, 0.9);
        c->phi0[i] = rng_f(&s, 0.0, 1.0);
    }
    for (size_t i = 0u; i < nq; i++) c->q[i] = rng_f(&s, 0.0, 1.0);
}

static void sn_free(sn_case *c)
{
    free(c->st);
    free(c->ss);
    free(c->q);
    free(c->phi0);
}

static int test_sn_double_reference(void)
{
    const bm_transport_grid g = grid_of(6u, 5u, 4u, 0.5f, 0.7f, 0.4f);
    static const struct {
        uint32_t order;
        bm_transport_sn_scheme s;
        int aniso;
    } cases[6] = {{2u, BM_TRANSPORT_SN_DD, 0},   {4u, BM_TRANSPORT_SN_DD, 0},
                  {8u, BM_TRANSPORT_SN_DD, 0},   {4u, BM_TRANSPORT_SN_STEP, 0},
                  {6u, BM_TRANSPORT_SN_STEP, 0}, {4u, BM_TRANSPORT_SN_DD, 1}};
    for (int k = 0; k < 6; k++) {
        sn_case c;
        sn_make(&c, g, cases[k].order, cases[k].aniso, 600u + (uint64_t)k);
        bm_transport_sn_params p = sn_of(g, cases[k].order, cases[k].s, 4u);
        if (cases[k].aniso) p.flags = BM_TRANSPORT_SN_ANISO;
        float *phi = fdup(c.phi0, c.cells), *psi = fnew((size_t)c.na * c.cells);
        bm_transport_info info;
        CHECK(bm_cpu_transport_sn_sweep_f32(c.st, c.ss, c.q, phi, psi, &p,
                                            &info) == BM_OK,
              "sn %d", k);
        d_sn_out o = {dnew(c.cells), dnew((size_t)c.na * c.cells), NULL, 0.0,
                      0.0};
        d_sn(&g, &p, c.st, c.ss, c.q, c.phi0, &o);
        const double ep = rel_l2_fd(phi, o.phi, c.cells);
        const double es = rel_l2_fd(psi, o.psi, (size_t)c.na * c.cells);
        CHECK(ep < 1e-5 && es < 1e-5, "S%u case %d phi %.3g psi %.3g",
              cases[k].order, k, ep, es);
        CHECK(rel_diff(info.totals[0], o.leak) < 1e-5, "leak %.9g ref %.9g",
              info.totals[0], o.leak);
        CHECK(info.iterations == 4u && info.cpu_items == c.na &&
                  fabs(info.residual - o.res) < 1e-4 * o.res + 1e-7,
              "info %u %.6g ref %.6g", info.iterations, info.residual, o.res);
        free(phi);
        free(psi);
        free(o.phi);
        free(o.psi);
        sn_free(&c);
    }
    return 0;
}

// psi_m = X_m(x) Y_m(y) Z_m(z), each factor linear and zero on the incoming
// wall, satisfies the diamond-difference equations exactly.
static int test_sn_manufactured(void)
{
    const bm_transport_grid g = grid_of(8u, 6u, 5u, 0.5f, 0.6f, 0.7f);
    const size_t cells = cells_of(&g);
    double len[3];
    grid_len(&g, len);
    const double h[3] = {g.dx, g.dy, g.dz};
    for (int scat = 0; scat < 2; scat++) {
        const uint32_t order = scat ? 6u : 4u;
        uint32_t na = 0u;
        bm_transport_sn_quadrature(order, NULL, &na);
        float *dirs = fnew(4u * na);
        bm_transport_sn_quadrature(order, dirs, &na);
        uint64_t s = 700u + (uint64_t)scat;
        float *st = fnew(cells), *ss = fnew(cells), *q = fnew(na * cells);
        double *ex = dnew(na * cells), *pe = dnew(cells);
        for (size_t c = 0u; c < cells; c++) {
            st[c] = rng_f(&s, 0.5, 2.0);
            ss[c] = scat ? 0.5f * st[c] : 0.0f;
        }
        for (uint32_t m = 0u; m < na; m++) {
            const float *v = dirs + 4u * m;
            for (size_t c = 0u; c < cells; c++) {
                const size_t ijk[3] = {c % g.nx, c / g.nx % g.ny,
                                       c / ((size_t)g.nx * g.ny)};
                double f[3];
                for (int a = 0; a < 3; a++) {
                    const double xc = (ijk[a] + 0.5) * h[a];
                    f[a] = v[a] > 0.0f ? xc : len[a] - xc;
                }
                const double psi = f[0] * f[1] * f[2];
                ex[(size_t)m * cells + c] = psi;
                pe[c] += v[3] * psi;
                q[(size_t)m * cells + c] =
                    (float)(fabs(v[0]) * f[1] * f[2] + fabs(v[1]) * f[0] * f[2] +
                            fabs(v[2]) * f[0] * f[1] + st[c] * psi);
            }
        }
        if (scat) {
            for (uint32_t m = 0u; m < na; m++) {
                for (size_t c = 0u; c < cells; c++) {
                    q[(size_t)m * cells + c] -= (float)(ss[c] * pe[c]);
                }
            }
        }
        bm_transport_sn_params p =
            sn_of(g, order, BM_TRANSPORT_SN_DD, scat ? 200u : 1u);
        p.flags = BM_TRANSPORT_SN_ANISO;
        p.tol = scat ? 1.0e-6f : 0.0f;
        float *phi = fnew(cells), *psi = fnew(na * cells);
        bm_transport_info info;
        CHECK(bm_cpu_transport_sn_sweep_f32(st, ss, q, phi, psi, &p, &info) ==
                  BM_OK,
              "mms");
        const double ep = rel_l2_fd(phi, pe, cells);
        const double es = rel_l2_fd(psi, ex, na * cells);
        CHECK(ep < 1e-5 && es < 1e-5, "MMS %s phi %.3g psi %.3g",
              scat ? "scattering" : "pure", ep, es);
        CHECK(!scat || info.iterations < 200u, "MMS iterations %u",
              info.iterations);
        free(dirs);
        free(st);
        free(ss);
        free(q);
        free(ex);
        free(pe);
        free(phi);
        free(psi);
    }
    return 0;
}

static int test_sn_balance_and_symmetry(void)
{
    const bm_transport_grid g = grid_of(9u, 9u, 9u, 1.0f, 1.0f, 1.0f);
    const size_t cells = cells_of(&g);
    float *st = fnew(cells), *ss = fnew(cells), *q = fnew(cells);
    for (size_t c = 0u; c < cells; c++) {
        st[c] = 1.0f;
        ss[c] = 0.5f;
        q[c] = 0.1f;
    }
    q[(4u * 9u + 4u) * 9u + 4u] = 10.0f;
    static const bm_transport_sn_scheme sch[2] = {BM_TRANSPORT_SN_DD,
                                                  BM_TRANSPORT_SN_STEP};
    for (int k = 0; k < 2; k++) {
        bm_transport_sn_params p = sn_of(g, 8u, sch[k], 300u);
        p.tol = 1.0e-7f;
        float *phi = fnew(cells);
        bm_transport_info info;
        CHECK(bm_cpu_transport_sn_sweep_f32(st, ss, q, phi, NULL, &p, &info) ==
                  BM_OK,
              "sn");
        CHECK(info.iterations < 300u && info.residual <= 1.0e-7f,
              "converged %u %.3g", info.iterations, info.residual);
        const double *t = info.totals;
        CHECK(fabs(t[0] + t[1] - t[2] - t[3]) < 1e-6 * t[2],
              "balance identity %.9g", t[0] + t[1] - t[2] - t[3]);
        CHECK(fabs(t[0] + t[1] - t[2]) < 1e-5 * t[2],
              "leakage + absorption = source: %.9g + %.9g vs %.9g", t[0], t[1],
              t[2]);
        double mx = 0.0, dev = 0.0;
        for (size_t c = 0u; c < cells; c++) mx = fmax(mx, phi[c]);
        for (size_t c = 0u; c < cells; c++) {
            const size_t i = c % 9u, j = c / 9u % 9u, l = c / 81u;
            const size_t im[5] = {(l * 9u + j) * 9u + (8u - i),
                                  (l * 9u + (8u - j)) * 9u + i,
                                  ((8u - l) * 9u + j) * 9u + i,
                                  (l * 9u + i) * 9u + j,
                                  (i * 9u + j) * 9u + l};
            for (int s = 0; s < 5; s++) {
                dev = fmax(dev, fabs((double)phi[c] - phi[im[s]]));
            }
        }
        CHECK(dev < 1e-5 * mx, "octant symmetry %.3g of %.3g", dev, mx);
        free(phi);
    }
    // Deep inside a thick absorber the flux is q / sigma_t.
    const bm_transport_grid t = grid_of(16u, 16u, 16u, 1.0f, 1.0f, 1.0f);
    const size_t tc = cells_of(&t);
    float *st2 = fnew(tc), *ss2 = fnew(tc), *q2 = fnew(tc), *phi2 = fnew(tc);
    for (size_t c = 0u; c < tc; c++) {
        st2[c] = 5.0f;
        ss2[c] = 2.5f;
        q2[c] = 1.0f;
    }
    bm_transport_sn_params p = sn_of(t, 4u, BM_TRANSPORT_SN_STEP, 400u);
    p.tol = 1.0e-7f;
    CHECK(bm_cpu_transport_sn_sweep_f32(st2, ss2, q2, phi2, NULL, &p, NULL) ==
              BM_OK,
          "thick");
    const float mid = phi2[(8u * 16u + 8u) * 16u + 8u];
    CHECK(fabsf(mid - 0.4f) < 1e-5f, "interior flux %.7f", mid);
    // An isotropic q given per direction matches the isotropic call.
    uint32_t na = 0u;
    bm_transport_sn_quadrature(4u, NULL, &na);
    float *qa = fnew(na * cells), *pa = fnew(cells), *pi = fnew(cells);
    for (uint32_t m = 0u; m < na; m++) memcpy(qa + m * cells, q, cells * 4u);
    bm_transport_sn_params pp = sn_of(g, 4u, BM_TRANSPORT_SN_DD, 5u);
    CHECK(bm_cpu_transport_sn_sweep_f32(st, ss, q, pi, NULL, &pp, NULL) ==
              BM_OK,
          "iso");
    pp.flags = BM_TRANSPORT_SN_ANISO;
    CHECK(bm_cpu_transport_sn_sweep_f32(st, ss, qa, pa, NULL, &pp, NULL) ==
              BM_OK,
          "aniso");
    CHECK(rel_l2_ff(pa, pi, cells) < 1e-6, "aniso %.3g",
          rel_l2_ff(pa, pi, cells));
    free(st);
    free(ss);
    free(q);
    free(st2);
    free(ss2);
    free(q2);
    free(phi2);
    free(qa);
    free(pa);
    free(pi);
    return 0;
}

// ---------------------------------------------------------------------------
// Flux-limited diffusion
// ---------------------------------------------------------------------------

static int test_fld_double_reference(void)
{
    const bm_transport_grid g = grid_of(5u, 4u, 3u, 0.6f, 0.8f, 1.1f);
    const size_t cells = cells_of(&g), G = 2u, n = G * cells;
    for (int lim = 0; lim < 3; lim++) {
        for (int bc = 1; bc <= 2; bc++) {
            uint64_t s = 800u + (uint64_t)(lim * 3 + bc);
            float *e = fnew(n), *sa = fnew(n), *st = fnew(n), *q = fnew(n);
            float *fl = fnew(3u * n);
            double *de = dnew(n), *dfl = dnew(3u * n);
            for (size_t i = 0u; i < n; i++) {
                st[i] = rng_f(&s, 0.5, 3.0);
                sa[i] = st[i] * rng_f(&s, 0.0, 0.5);
                e[i] = rng_f(&s, 0.01, 2.0);
                q[i] = rng_f(&s, 0.0, 1.0);
                de[i] = e[i];
            }
            e[7] = de[7] = 40.0f;
            const bm_transport_fld_params p =
                fld_of(g, (uint32_t)G, 3u, (bm_transport_limiter)lim,
                       (bm_transport_bc)bc, 2.0f, 0.15f);
            bm_transport_info info;
            CHECK(bm_cpu_transport_fld_step_f32(e, sa, st, q, fl, &p, &info) ==
                      BM_OK,
                  "fld");
            d_fld(&p, de, sa, st, q, dfl);
            const double ee = rel_l2_fd(e, de, n), ef = rel_l2_fd(fl, dfl, 3u * n);
            CHECK(ee < 1e-5 && ef < 1e-4, "limiter %d bc %d E %.3g F %.3g", lim,
                  bc, ee, ef);
            double sum = 0.0;
            for (size_t i = 0u; i < n; i++) sum += de[i];
            CHECK(rel_diff(info.totals[0], sum * cell_vol(&g)) < 1e-5 &&
                      info.iterations > 0u && info.residual <= 1.0e-7f,
                  "info %.9g %u %.3g", info.totals[0], info.iterations,
                  info.residual);
            free(e);
            free(sa);
            free(st);
            free(q);
            free(fl);
            free(de);
            free(dfl);
        }
    }
    return 0;
}

static int test_fld_conservation_and_decay(void)
{
    const bm_transport_grid g = grid_of(12u, 10u, 8u, 0.5f, 0.5f, 0.5f);
    const size_t cells = cells_of(&g);
    float *e = fnew(cells), *sa = fnew(cells), *st = fnew(cells);
    float *q = fnew(cells);
    for (int bc = 1; bc <= 2; bc++) {
        for (int lim = 0; lim < 3; lim++) {
            uint64_t s = 900u + (uint64_t)(bc * 3 + lim);
            for (size_t c = 0u; c < cells; c++) {
                st[c] = rng_f(&s, 0.2, 2.0);
                sa[c] = 0.0f;
                e[c] = rng_f(&s, 0.1, 3.0);
            }
            const bm_transport_fld_params p =
                fld_of(g, 1u, 5u, (bm_transport_limiter)lim,
                       (bm_transport_bc)bc, 1.0f, 0.2f);
            bm_transport_info info;
            CHECK(bm_cpu_transport_fld_step_f32(e, sa, st, NULL, NULL, &p,
                                                &info) == BM_OK,
                  "fld");
            CHECK(rel_diff(info.totals[0], info.totals[1]) < 1e-5,
                  "bc %d limiter %d energy %.9g -> %.9g", bc, lim,
                  info.totals[1], info.totals[0]);
        }
    }
    // Uniform E decays by 1 / (1 + dt c sigma_a) per step; a uniform source
    // adds dt q per step.
    for (size_t c = 0u; c < cells; c++) {
        e[c] = 2.0f;
        sa[c] = 0.5f;
        st[c] = 1.0f;
        q[c] = 0.0f;
    }
    bm_transport_fld_params p = fld_of(g, 1u, 3u, BM_TRANSPORT_LIMITER_LP,
                                       BM_TRANSPORT_REFLECT, 3.0f, 0.1f);
    CHECK(bm_cpu_transport_fld_step_f32(e, sa, st, NULL, NULL, &p, NULL) ==
              BM_OK,
          "decay");
    const double ref = 2.0 / pow(1.15, 3.0);
    for (size_t c = 0u; c < cells; c++) {
        CHECK(fabs(e[c] - ref) < 1e-6 * ref, "decay %.9g ref %.9g", e[c], ref);
        e[c] = 0.0f;
        sa[c] = 0.0f;
        q[c] = 4.0f;
    }
    CHECK(bm_cpu_transport_fld_step_f32(e, sa, st, q, NULL, &p, NULL) == BM_OK,
          "source");
    for (size_t c = 0u; c < cells; c++) {
        CHECK(fabsf(e[c] - 1.2f) < 1e-6f, "source %.9g", e[c]);
    }
    free(e);
    free(sa);
    free(st);
    free(q);
    return 0;
}

// A Gaussian pulse under linear diffusion on a periodic box: backward Euler
// on the 7-point Laplacian grows each axis variance by exactly 2 D dt per
// step, and the peak matches the exact discrete solution.
static int test_fld_gaussian(void)
{
    const uint32_t N = 40u;
    const bm_transport_grid g = grid_of(N, N, N, 1.0f, 1.0f, 1.0f);
    const size_t cells = cells_of(&g);
    float *e = fnew(cells), *sa = fnew(cells), *st = fnew(cells);
    const double s0 = 2.5, D = 1.0, dt = 0.25;
    const uint32_t steps = 8u;
    for (size_t c = 0u; c < cells; c++) {
        const double x = (double)(c % N) - 20.0, y = (double)(c / N % N) - 20.0;
        const double z = (double)(c / (N * N)) - 20.0;
        e[c] = (float)exp(-(x * x + y * y + z * z) / (2.0 * s0 * s0));
        st[c] = 1.0f / 3.0f;
    }
    double var0[3], m0 = 0.0;
    double mom[3] = {0.0, 0.0, 0.0};
    for (size_t c = 0u; c < cells; c++) {
        const double r[3] = {(double)(c % N) - 20.0, (double)(c / N % N) - 20.0,
                             (double)(c / (N * N)) - 20.0};
        m0 += e[c];
        for (int a = 0; a < 3; a++) mom[a] += r[a] * r[a] * e[c];
    }
    for (int a = 0; a < 3; a++) var0[a] = mom[a] / m0;
    const float peak0 = e[(20u * N + 20u) * N + 20u];
    bm_transport_fld_params p = fld_of(g, 1u, steps, BM_TRANSPORT_LIMITER_NONE,
                                       BM_TRANSPORT_PERIODIC, 1.0f, (float)dt);
    p.tol = 1.0e-7f;
    CHECK(bm_cpu_transport_fld_step_f32(e, sa, st, NULL, NULL, &p, NULL) ==
              BM_OK,
          "gaussian");
    double m1 = 0.0, mom1[3] = {0.0, 0.0, 0.0};
    for (size_t c = 0u; c < cells; c++) {
        const double r[3] = {(double)(c % N) - 20.0, (double)(c / N % N) - 20.0,
                             (double)(c / (N * N)) - 20.0};
        m1 += e[c];
        for (int a = 0; a < 3; a++) mom1[a] += r[a] * r[a] * e[c];
    }
    CHECK(rel_diff(m1, m0) < 1e-5, "mass %.9g -> %.9g", m0, m1);
    const double grow = 2.0 * D * dt * steps;
    for (int a = 0; a < 3; a++) {
        const double v = mom1[a] / m1;
        CHECK(fabs(v - var0[a] - grow) < 1e-4 * grow,
              "axis %d variance %.7f -> %.7f, expected +%.4f", a, var0[a], v,
              grow);
    }
    // The peak of the exact discrete solution: per Fourier mode k the
    // operator is 1 + dt D sum_a (2 - 2 cos(2 pi k_a / N)), and the pulse
    // is even about cell 20, so its transform is real.
    double gk[40];
    for (uint32_t k = 0u; k < N; k++) {
        gk[k] = 0.0;
        for (uint32_t x = 0u; x < N; x++) {
            const double r = (double)x - 20.0;
            gk[k] += exp(-r * r / (2.0 * s0 * s0)) *
                     cos(2.0 * M_PI * k * r / N);
        }
    }
    double ref = 0.0;
    for (uint32_t a = 0u; a < N; a++) {
        for (uint32_t b = 0u; b < N; b++) {
            for (uint32_t c = 0u; c < N; c++) {
                const double lam =
                    1.0 + dt * D *
                              (6.0 - 2.0 * (cos(2.0 * M_PI * a / N) +
                                            cos(2.0 * M_PI * b / N) +
                                            cos(2.0 * M_PI * c / N)));
                ref += gk[a] * gk[b] * gk[c] * pow(lam, -(double)steps);
            }
        }
    }
    ref /= (double)N * N * N;
    const double peak = e[(20u * N + 20u) * N + 20u];
    CHECK(fabs(peak - ref) < 1e-5 * ref,
          "peak %.7f exact discrete %.7f (from %.7f)", peak, ref,
          (double)peak0);
    free(e);
    free(sa);
    free(st);
    return 0;
}

static int test_fld_flux_limit(void)
{
    const bm_transport_grid g = grid_of(16u, 4u, 4u, 1.0f, 1.0f, 1.0f);
    const size_t cells = cells_of(&g);
    float *e = fnew(cells), *sa = fnew(cells), *st = fnew(cells);
    float *fl = fnew(3u * cells);
    for (int lim = 0; lim < 3; lim++) {
        for (size_t c = 0u; c < cells; c++) {
            e[c] = (c % 16u) < 8u ? 1.0e3f : 1.0e-3f;
            st[c] = 0.1f;
            sa[c] = 0.01f;
        }
        const float cl = 2.0f;
        const bm_transport_fld_params p =
            fld_of(g, 1u, 2u, (bm_transport_limiter)lim, BM_TRANSPORT_REFLECT,
                   cl, 0.05f);
        CHECK(bm_cpu_transport_fld_step_f32(e, sa, st, NULL, fl, &p, NULL) ==
                  BM_OK,
              "front");
        double worst = 0.0;
        for (size_t c = 0u; c < cells; c++) {
            CHECK(e[c] >= 0.0f, "E < 0 at %zu", c);
            if (c % 16u == 15u) continue;
            const double ef = 0.5 * ((double)e[c] + e[c + 1u]);
            worst = fmax(worst, fabs(fl[c]) / (cl * ef));
        }
        if (lim == BM_TRANSPORT_LIMITER_NONE) {
            CHECK(worst > 1.0, "the unlimited flux exceeds c E (%.3f)", worst);
        } else {
            CHECK(worst <= 1.0 + 1e-5, "limiter %d |F| / cE = %.6f", lim,
                  worst);
        }
    }
    free(e);
    free(sa);
    free(st);
    free(fl);
    return 0;
}

// ---------------------------------------------------------------------------
// Error precedence: a non-finite value anywhere outranks an out-of-range one
// ---------------------------------------------------------------------------

typedef struct edge_set {
    bm_transport_grid g;
    size_t cells;
    float *rays, *sig, *out;
    float *med, *flux, tally[16];
    uint32_t *mat;
    float xs[10], *src, gen[16];
    float *st, *ss, *q, *phi;
    float *e, *sa, *ft;
} edge_set;

static void edge_make(edge_set *s)
{
    memset(s, 0, sizeof *s);
    s->g = grid_of(6u, 5u, 4u, 1.0f, 1.0f, 1.0f);
    s->cells = cells_of(&s->g);
    const size_t c = s->cells;
    s->rays = fnew(8u * 64u);
    s->out = fnew(4u * 64u);
    s->sig = fnew(c);
    for (uint32_t i = 0u; i < 64u; i++) {
        float *r = s->rays + 8u * i;
        r[0] = 0.5f;
        r[1] = 0.5f + 0.05f * i;
        r[2] = 0.5f;
        r[4] = 1.0f;
        r[5] = 0.3f;
        r[7] = 5.0f;
    }
    for (size_t i = 0u; i < c; i++) s->sig[i] = 0.5f;
    s->med = fnew(4u * c);
    s->flux = fnew(c);
    for (size_t i = 0u; i < c; i++) {
        s->med[4u * i] = 0.2f;
        s->med[4u * i + 1u] = 0.3f;
        s->med[4u * i + 2u] = 0.2f;
    }
    s->mat = (uint32_t *)xcalloc(c * 4u);
    const float xs[10] = {1.0f, 1.5f, 0.1f, 0.6f, 1.0f, 0.0f,
                          0.5f, 0.3f, 0.0f, 1.2f};
    memcpy(s->xs, xs, sizeof xs);
    s->src = fnew(3u * 64u);
    for (uint32_t i = 0u; i < 3u * 64u; i++) s->src[i] = 1.0f + 0.03f * i / 3.0f;
    s->st = fnew(c);
    s->ss = fnew(c);
    s->q = fnew(c);
    s->phi = fnew(c);
    s->e = fnew(2u * c);
    s->sa = fnew(2u * c);
    s->ft = fnew(2u * c);
    for (size_t i = 0u; i < c; i++) {
        s->st[i] = 1.0f;
        s->ss[i] = 0.5f;
        s->q[i] = 1.0f;
    }
    for (size_t i = 0u; i < 2u * c; i++) {
        s->e[i] = 1.0f;
        s->sa[i] = 0.1f;
        s->ft[i] = 1.0f;
    }
}

static void edge_free(edge_set *s)
{
    free(s->rays);
    free(s->out);
    free(s->sig);
    free(s->med);
    free(s->flux);
    free(s->mat);
    free(s->src);
    free(s->st);
    free(s->ss);
    free(s->q);
    free(s->phi);
    free(s->e);
    free(s->sa);
    free(s->ft);
}

// Op k of the edge cases on the CPU; the variants are 0 clean, 1 range,
// 2 non-finite, 3 both (the non-finite value after the range one).
enum { EDGE_OPS = 10 };

static void edge_poison(edge_set *s, int op, int variant)
{
    const int rng_bad = variant & 1, nan_bad = (variant & 2) != 0;
    switch (op) {
    case 0: // sigma_t of the ray grid
        if (rng_bad) s->sig[3] = -1.0f;
        if (nan_bad) s->sig[40] = NAN;
        break;
    case 1: // the rays
        if (rng_bad) s->rays[8u * 2u + 3u] = 9.0f;
        if (nan_bad) s->rays[8u * 50u + 5u] = INFINITY;
        break;
    case 2: // the medium
        if (rng_bad) s->med[4u * 2u + 2u] = 2.0f;
        if (nan_bad) s->med[4u * 90u + 1u] = NAN;
        break;
    case 3: // cross sections then material indices
        if (rng_bad) s->mat[7] = 5u;
        if (nan_bad) s->xs[9] = NAN;
        break;
    case 4: // source sites
        if (rng_bad) s->src[4] = -2.0f;
        if (nan_bad) s->src[100] = NAN;
        break;
    case 5: // S_N cross sections and source
        if (rng_bad) s->ss[5] = 2.0f;
        if (nan_bad) s->q[77] = NAN;
        break;
    case 6: // S_N initial flux
        if (rng_bad) s->phi[1] = 2.0e18f;
        if (nan_bad) s->phi[100] = -INFINITY;
        break;
    case 7: // FLD energy and opacities
        if (rng_bad) s->sa[3] = 5.0f;
        if (nan_bad) s->e[200] = NAN;
        break;
    case 8: // FLD total opacity
        if (rng_bad) s->ft[9] = 1.0e-7f;
        if (nan_bad) s->ft[150] = NAN;
        break;
    case 9: // ray majorant below a sigma_t
        if (rng_bad) s->sig[11] = 3.0f;
        if (nan_bad) s->sig[60] = NAN;
        break;
    default:
        break;
    }
}

static bm_transport_ray_params edge_ray_params(const edge_set *s, int op)
{
    bm_transport_ray_params p = {s->g, 2.0f, 3u, 0u, 0u};
    if (op == 9) p.flags = BM_TRANSPORT_RAY_TRACK;
    return p;
}

static bm_status edge_cpu(edge_set *s, int op)
{
    if (op <= 1 || op == 9) {
        const bm_transport_ray_params p = edge_ray_params(s, op);
        return bm_cpu_transport_ray_tau_f32(64u, s->rays, s->sig, s->out, &p,
                                            NULL);
    }
    if (op == 2) {
        bm_transport_mc_params p =
            mc_of(s->g, BM_TRANSPORT_SOURCE_POINT, 1.0f, 3u);
        return bm_cpu_transport_mc_radiative_f32(64u, s->med, s->flux,
                                                 s->tally, &p, NULL);
    }
    if (op <= 4) {
        const bm_transport_keff_params p = {s->g, 2u, 1u, 2u,
                                            BM_TRANSPORT_REFLECT, 3u, 0u, 0u};
        return bm_cpu_transport_mc_keff_f32(64u, s->mat, s->xs, s->src,
                                            s->gen, &p, NULL);
    }
    if (op <= 6) {
        const bm_transport_sn_params p = sn_of(s->g, 2u, BM_TRANSPORT_SN_DD, 2u);
        return bm_cpu_transport_sn_sweep_f32(s->st, s->ss, s->q, s->phi, NULL,
                                             &p, NULL);
    }
    const bm_transport_fld_params p = fld_of(
        s->g, 2u, 1u, BM_TRANSPORT_LIMITER_LP, BM_TRANSPORT_REFLECT, 1.0f, 0.1f);
    return bm_cpu_transport_fld_step_f32(s->e, s->sa, s->ft, NULL, NULL, &p,
                                         NULL);
}

static int test_edge_precedence(void)
{
    static const bm_status want[4] = {BM_OK, BM_ERR_RANGE, BM_ERR_NONFINITE,
                                      BM_ERR_NONFINITE};
    for (int op = 0; op < EDGE_OPS; op++) {
        for (int v = 0; v < 4; v++) {
            edge_set s;
            edge_make(&s);
            edge_poison(&s, op, v);
            const bm_status st = edge_cpu(&s, op);
            CHECK(st == want[v], "op %d variant %d: status %d", op, v, st);
            edge_free(&s);
        }
    }
    // FLD face flux overflow on valid inputs reports BM_ERR_NONFINITE.
    {
        const bm_transport_grid g = grid_of(2u, 1u, 1u, 1.0e-4f, 1.0f, 1.0f);
        const bm_transport_fld_params fp =
            fld_of(g, 1u, 1u, BM_TRANSPORT_LIMITER_NONE, BM_TRANSPORT_REFLECT,
                   1.0e12f, 1.0e-25f);
        float e[2] = {0.0f, 1.0e18f}, sa[2] = {0.0f, 0.0f};
        float st[2] = {1.0e-6f, 1.0e-6f}, fl[6] = {0};
        CHECK(bm_cpu_transport_fld_step_f32(e, sa, st, NULL, fl, &fp, NULL) ==
                  BM_ERR_NONFINITE,
              "cpu fld flux overflow");
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Concurrent CPU callers
// ---------------------------------------------------------------------------

typedef struct cpu_job {
    int fails;
    uint64_t seed;
} cpu_job;

// Runs every op twice on private data and checks the runs agree bit for bit.
static int cpu_round_trip(uint64_t seed)
{
    const bm_transport_grid g = grid_of(12u, 10u, 9u, 0.5f, 0.5f, 0.5f);
    const size_t cells = cells_of(&g);
    double len[3];
    grid_len(&g, len);
    uint64_t s = seed;
    const uint32_t n = 6000u;
    float *rays = fnew(8u * n), *sig = fnew(cells), *o[2];
    float *med = fnew(4u * cells), *fx[2], ty[2][16];
    for (uint32_t i = 0u; i < n; i++) rand_ray(&s, len, rays + 8u * i);
    for (size_t c = 0u; c < cells; c++) {
        sig[c] = rng_f(&s, 0.0, 1.5);
        med[4u * c] = rng_f(&s, 0.0, 0.5);
        med[4u * c + 1u] = rng_f(&s, 0.0, 1.0);
        med[4u * c + 2u] = 0.3f;
    }
    sn_case sc;
    sn_make(&sc, g, 4u, 0, seed + 1u);
    float *ph[2], *e[2];
    const bm_transport_ray_params rp = {g, 1.5f, seed, 0u,
                                        BM_TRANSPORT_RAY_TRACK};
    bm_transport_mc_params mp = mc_of(g, BM_TRANSPORT_SOURCE_POINT, 1.5f, seed);
    mp.rr_weight = 0.1f;
    const bm_transport_sn_params sp = sn_of(g, 4u, BM_TRANSPORT_SN_DD, 3u);
    const bm_transport_fld_params fp = fld_of(
        g, 2u, 2u, BM_TRANSPORT_LIMITER_LP, BM_TRANSPORT_REFLECT, 1.0f, 0.1f);
    float *sa = fnew(2u * cells), *st = fnew(2u * cells);
    for (size_t c = 0u; c < 2u * cells; c++) {
        st[c] = rng_f(&s, 0.5, 2.0);
        sa[c] = 0.2f * st[c];
    }
    int bad = 0;
    for (int r = 0; r < 2; r++) {
        o[r] = fnew(4u * n);
        fx[r] = fnew(cells);
        ph[r] = fdup(sc.phi0, cells);
        e[r] = fnew(2u * cells);
        memcpy(e[r], sc.phi0, cells * 4u);
        memcpy(e[r] + cells, sc.phi0, cells * 4u);
        bad |= bm_cpu_transport_ray_tau_f32(n, rays, sig, o[r], &rp, NULL) !=
               BM_OK;
        bad |= bm_cpu_transport_mc_radiative_f32(n, med, fx[r], ty[r], &mp,
                                                 NULL) != BM_OK;
        bad |= bm_cpu_transport_sn_sweep_f32(sc.st, sc.ss, sc.q, ph[r], NULL,
                                             &sp, NULL) != BM_OK;
        bad |= bm_cpu_transport_fld_step_f32(e[r], sa, st, NULL, NULL, &fp,
                                             NULL) != BM_OK;
    }
    bad |= memcmp(o[0], o[1], (size_t)n * 16u) != 0;
    bad |= memcmp(fx[0], fx[1], cells * 4u) != 0;
    bad |= memcmp(ty[0], ty[1], sizeof ty[0]) != 0;
    bad |= memcmp(ph[0], ph[1], cells * 4u) != 0;
    bad |= memcmp(e[0], e[1], 2u * cells * 4u) != 0;
    for (int r = 0; r < 2; r++) {
        free(o[r]);
        free(fx[r]);
        free(ph[r]);
        free(e[r]);
    }
    free(rays);
    free(sig);
    free(med);
    free(sa);
    free(st);
    sn_free(&sc);
    return bad;
}

static void *cpu_worker(void *arg)
{
    cpu_job *j = (cpu_job *)arg;
    for (int it = 0; it < 2; it++) j->fails += cpu_round_trip(j->seed);
    return NULL;
}

static int test_cpu_4thread_tsan(void)
{
    pthread_t th[4];
    cpu_job jobs[4];
    for (int i = 0; i < 4; i++) {
        jobs[i] = (cpu_job){0, 1000u + (uint64_t)i};
        CHECK(pthread_create(&th[i], NULL, cpu_worker, &jobs[i]) == 0,
              "pthread_create");
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    for (int i = 0; i < 4; i++) CHECK(jobs[i].fails == 0, "caller %d", i);
    return 0;
}

static int run_hw_suite(void);

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        return run_hw_suite();
    }
    RUN(test_validators);
    RUN(test_quadrature);
    RUN(test_guards);
    RUN(test_ray_double_reference);
    RUN(test_ray_beer_lambert);
    RUN(test_ray_tracking_statistics);
    RUN(test_mc_double_reference);
    RUN(test_mc_point_absorber);
    RUN(test_mc_hg_moments);
    RUN(test_mc_slab_beam);
    RUN(test_mc_volume_source);
    RUN(test_keff_exact_infinite);
    RUN(test_keff_infinite_statistics);
    RUN(test_keff_double_reference);
    RUN(test_keff_buckling);
    RUN(test_keff_sites_and_determinism);
    RUN(test_sn_double_reference);
    RUN(test_sn_manufactured);
    RUN(test_sn_balance_and_symmetry);
    RUN(test_fld_double_reference);
    RUN(test_fld_conservation_and_decay);
    RUN(test_fld_gaussian);
    RUN(test_fld_flux_limit);
    RUN(test_edge_precedence);
    RUN(test_cpu_4thread_tsan);
    if (g_fails != 0) return 1;
    printf("test_transport: all non-hw checks passed\n");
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
    if (b != nil && src != NULL) memcpy(b.contents, src, bytes);
    return b;
}

static id<MTLBuffer> pvb(id<MTLDevice> d, id<MTLCommandQueue> q,
                         const void *src, size_t bytes)
{
    const size_t len = bytes > 0u ? bytes : 4u;
    id<MTLBuffer> b = [d newBufferWithLength:len
                                     options:MTLResourceStorageModePrivate];
    id<MTLBuffer> s = shb(d, NULL, len);
    memset(s.contents, 0, len);
    if (src != NULL) memcpy(s.contents, src, bytes);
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

static bm_gpu_transport *mk_ctx(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                bm_transport_mode mode)
{
    bm_gpu_transport *ctx = NULL;
    char msg[256] = {0};
    if (bm_gpu_transport_create(BR(dev), BR(q), mode, &ctx, msg, sizeof msg) !=
        BM_OK) {
        fprintf(stderr, "bm_gpu_transport_create: %s\n", msg);
        return NULL;
    }
    return ctx;
}

// One scene for every op with CPU reference outputs. The CPU engine meets
// the double references in the non-hw tests.
typedef struct hw_case {
    bm_transport_grid rg;
    size_t rcells;
    uint32_t rn;
    float *rays, *rsig, *r_out;
    bm_transport_ray_params rp;
    bm_transport_info i_ray;

    bm_transport_grid mg;
    size_t mcells;
    uint32_t mn;
    float *med, *r_flux, r_tally[16];
    bm_transport_mc_params mp;
    bm_transport_info i_mc;

    bm_transport_keff_params kp;
    size_t kcells;
    uint32_t kn;
    uint32_t *mat;
    float *xs, *ksrc, *r_ksrc, *r_gen;
    bm_transport_info i_keff;

    bm_transport_sn_params sp;
    sn_case sc;
    float *r_phi, *r_psi;
    bm_transport_info i_sn;

    bm_transport_fld_params fp;
    size_t fn;
    float *fe, *fsa, *fst, *fq, *r_fe, *r_ff;
    bm_transport_info i_fld;
} hw_case;

static void hw_case_make(hw_case *h, uint32_t rn, uint32_t mn, uint32_t kn,
                         bm_transport_source kind, uint64_t seed)
{
    memset(h, 0, sizeof *h);
    uint64_t s = seed;
    h->rg = grid_of(20u, 16u, 12u, 0.5f, 0.6f, 0.7f);
    h->rcells = cells_of(&h->rg);
    h->rn = rn;
    double len[3];
    grid_len(&h->rg, len);
    h->rays = fnew(8u * (size_t)rn + 8u);
    h->rsig = fnew(h->rcells);
    h->r_out = fnew(4u * (size_t)rn + 4u);
    for (uint32_t i = 0u; i < rn; i++) rand_ray(&s, len, h->rays + 8u * i);
    for (size_t c = 0u; c < h->rcells; c++) h->rsig[c] = rng_f(&s, 0.0, 2.0);
    const bm_transport_ray_params rp = {h->rg, 2.0f, seed, 0u,
                                        BM_TRANSPORT_RAY_TRACK};
    h->rp = rp;
    bm_cpu_transport_ray_tau_f32(rn, h->rays, h->rsig, h->r_out, &h->rp,
                                 &h->i_ray);

    h->mg = grid_of(16u, 12u, 10u, 0.5f, 0.5f, 0.5f);
    h->mcells = cells_of(&h->mg);
    h->mn = mn;
    h->med = fnew(4u * h->mcells);
    h->r_flux = fnew(h->mcells);
    for (size_t c = 0u; c < h->mcells; c++) {
        h->med[4u * c] = rng_f(&s, 0.0, 0.3);
        h->med[4u * c + 1u] = rng_f(&s, 0.0, 1.2);
        h->med[4u * c + 2u] = rng_f(&s, -0.5, 0.8);
        h->med[4u * c + 3u] = rng_u01(&s) < 0.1 ? rng_f(&s, 0.0, 2.0) : 0.0f;
    }
    h->mp = mc_of(h->mg, kind, 1.5f, seed + 1u);
    h->mp.flags = BM_TRANSPORT_MC_NEE;
    h->mp.rr_weight = 0.1f;
    h->mp.beam_dir[0] = 0.3f;
    h->mp.beam_dir[1] = -0.2f;
    h->mp.beam_dir[2] = 1.0f;
    bm_cpu_transport_mc_radiative_f32(mn, h->med, h->r_flux, h->r_tally,
                                      &h->mp, &h->i_mc);

    const bm_transport_grid kg = grid_of(10u, 10u, 10u, 1.0f, 1.0f, 1.0f);
    const bm_transport_keff_params kp = {kg, 2u, 2u, 4u, BM_TRANSPORT_REFLECT,
                                         seed + 2u, 0u, 0u};
    h->kp = kp;
    h->kcells = cells_of(&kg);
    h->kn = kn;
    h->mat = (uint32_t *)xcalloc(h->kcells * 4u);
    for (size_t c = 0u; c < h->kcells; c++) {
        h->mat[c] = (uint32_t)(((c % 10u) / 3u + (c / 100u) / 3u) & 1u);
    }
    const float xs[20] = {1.0f, 1.5f, 0.1f, 0.6f, 1.0f, 0.0f, 0.5f,
                          0.3f, 0.0f, 1.2f, 0.8f, 1.1f, 0.0f, 0.0f,
                          0.0f, 0.0f, 0.6f, 0.15f, 0.0f, 1.0f};
    h->xs = fdup(xs, 20u);
    h->ksrc = fnew(3u * (size_t)kn);
    uniform_sites(&s, &kg, h->ksrc, kn);
    h->r_ksrc = fdup(h->ksrc, 3u * (size_t)kn);
    h->r_gen = fnew(16u);
    bm_cpu_transport_mc_keff_f32(kn, h->mat, h->xs, h->r_ksrc, h->r_gen,
                                 &h->kp, &h->i_keff);

    const bm_transport_grid sg = grid_of(12u, 10u, 8u, 0.5f, 0.6f, 0.4f);
    sn_make(&h->sc, sg, 4u, 0, seed + 3u);
    h->sp = sn_of(sg, 4u, BM_TRANSPORT_SN_DD, 5u);
    h->r_phi = fdup(h->sc.phi0, h->sc.cells);
    h->r_psi = fnew((size_t)h->sc.na * h->sc.cells);
    bm_cpu_transport_sn_sweep_f32(h->sc.st, h->sc.ss, h->sc.q, h->r_phi,
                                  h->r_psi, &h->sp, &h->i_sn);

    h->fp = fld_of(sg, 2u, 3u, BM_TRANSPORT_LIMITER_LP, BM_TRANSPORT_REFLECT,
                   2.0f, 0.15f);
    h->fn = 2u * cells_of(&sg);
    h->fe = fnew(h->fn);
    h->fsa = fnew(h->fn);
    h->fst = fnew(h->fn);
    h->fq = fnew(h->fn);
    for (size_t i = 0u; i < h->fn; i++) {
        h->fst[i] = rng_f(&s, 0.5, 3.0);
        h->fsa[i] = h->fst[i] * rng_f(&s, 0.0, 0.5);
        h->fe[i] = rng_f(&s, 0.01, 2.0);
        h->fq[i] = rng_f(&s, 0.0, 1.0);
    }
    h->r_fe = fdup(h->fe, h->fn);
    h->r_ff = fnew(3u * h->fn);
    bm_cpu_transport_fld_step_f32(h->r_fe, h->fsa, h->fst, h->fq, h->r_ff,
                                  &h->fp, &h->i_fld);
}

static void hw_case_free(hw_case *h)
{
    free(h->rays);
    free(h->rsig);
    free(h->r_out);
    free(h->med);
    free(h->r_flux);
    free(h->mat);
    free(h->xs);
    free(h->ksrc);
    free(h->r_ksrc);
    free(h->r_gen);
    sn_free(&h->sc);
    free(h->r_phi);
    free(h->r_psi);
    free(h->fe);
    free(h->fsa);
    free(h->fst);
    free(h->fq);
    free(h->r_fe);
    free(h->r_ff);
}

static double col_l2(const float *a, const float *b, uint32_t n, int col)
{
    double e = 0.0, r = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        const double d = (double)a[4u * i + (uint32_t)col] - b[4u * i + (uint32_t)col];
        e += d * d;
        r += (double)b[4u * i + (uint32_t)col] * b[4u * i + (uint32_t)col];
    }
    if (!isfinite(e)) return INFINITY;
    return r > 0.0 ? sqrt(e / r) : sqrt(e);
}

static int ray_check(const hw_case *h, const float *o, const char *tag)
{
    const uint32_t n = h->rn;
    CHECK(col_l2(o, h->r_out, n, 0) < 1e-5 && col_l2(o, h->r_out, n, 1) < 1e-5,
          "%s ray tau %.3g T %.3g", tag, col_l2(o, h->r_out, n, 0),
          col_l2(o, h->r_out, n, 1));
    uint32_t diff = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        const float a = o[4u * i + 3u], b = h->r_out[4u * i + 3u];
        const float ra = o[4u * i + 2u], rb = h->r_out[4u * i + 2u];
        if (fabsf(a - b) > 1e-3f * (1.0f + fabsf(b)) ||
            fabsf(ra - rb) > 1e-4f * (1.0f + fabsf(rb))) {
            diff++;
        }
    }
    CHECK(diff <= n / 500u + 1u, "%s ray tracking differs on %u of %u", tag,
          diff, n);
    return 0;
}

static int mc_check(const hw_case *h, const float *flux, const float *tally,
                    const char *tag)
{
    double t[8], r[8];
    mc_balance(tally, t);
    mc_balance(h->r_tally, r);
    CHECK(rel_l2_ff(flux, h->r_flux, h->mcells) < 3e-3, "%s mc flux %.3g", tag,
          rel_l2_ff(flux, h->r_flux, h->mcells));
    for (int k = 0; k < 8; k++) {
        const double tol = k == 4 ? 2e-3 * r[0] : 3e-3 * fabs(r[k]);
        CHECK(fabs(t[k] - r[k]) <= tol + 1e-9, "%s mc tally %d %.9g cpu %.9g",
              tag, k, t[k], r[k]);
    }
    CHECK(fabs(t[0] + t[4] - t[1] - t[2] - t[3]) < 1e-5 * t[0],
          "%s mc balance", tag);
    for (size_t c = 0u; c < h->mcells; c++) {
        uint32_t w;
        memcpy(&w, flux + c, 4u);
        CHECK(w != 0x80000000u, "%s mc flux -0 at %zu", tag, c);
    }
    return 0;
}

static int keff_check(const hw_case *h, const float *gen, const float *src,
                      const char *tag)
{
    CHECK(rel_l2_ff(gen, h->r_gen, 4u) < 1e-4, "%s keff first row %.3g", tag,
          rel_l2_ff(gen, h->r_gen, 4u));
    for (uint32_t q = 0u; q < h->kp.n_gen; q++) {
        CHECK(rel_diff(gen[4u * q], h->r_gen[4u * q]) < 2e-2,
              "%s keff generation %u %.6f cpu %.6f", tag, q, gen[4u * q],
              h->r_gen[4u * q]);
    }
    for (uint32_t i = 0u; i < 3u * h->kn; i++) {
        CHECK(src[i] >= 0.0f && src[i] <= 10.0f, "%s keff site %u %g", tag, i,
              src[i]);
    }
    return 0;
}

static int sn_check(const hw_case *h, const float *phi, const float *psi,
                    const char *tag)
{
    const size_t cells = h->sc.cells;
    CHECK(rel_l2_ff(phi, h->r_phi, cells) < 1e-5, "%s sn phi %.3g", tag,
          rel_l2_ff(phi, h->r_phi, cells));
    if (psi != NULL) {
        CHECK(rel_l2_ff(psi, h->r_psi, (size_t)h->sc.na * cells) < 1e-5,
              "%s sn psi %.3g", tag,
              rel_l2_ff(psi, h->r_psi, (size_t)h->sc.na * cells));
    }
    return 0;
}

static int fld_check(const hw_case *h, const float *e, const float *f,
                     const char *tag)
{
    CHECK(rel_l2_ff(e, h->r_fe, h->fn) < 1e-5, "%s fld E %.3g", tag,
          rel_l2_ff(e, h->r_fe, h->fn));
    if (f != NULL) {
        CHECK(rel_l2_ff(f, h->r_ff, 3u * h->fn) < 1e-4, "%s fld F %.3g", tag,
              rel_l2_ff(f, h->r_ff, 3u * h->fn));
    }
    return 0;
}

static int info_check(const bm_transport_info *a, const bm_transport_info *b,
                      int n_tot, double tol, uint32_t items, const char *tag)
{
    CHECK(a->gpu_items + a->cpu_items == items, "%s items %u + %u != %u", tag,
          a->gpu_items, a->cpu_items, items);
    for (int k = 0; k < n_tot; k++) {
        CHECK(fabs(a->totals[k] - b->totals[k]) <=
                  tol * fmax(fabs(b->totals[k]), fabs(b->totals[0])) + 1e-9,
              "%s total %d %.9g cpu %.9g", tag, k, a->totals[k], b->totals[k]);
    }
    CHECK(isfinite(a->gpu_ns) && a->gpu_ns >= 0.0, "%s gpu_ns", tag);
    return 0;
}

// Every op through the synchronous API with shared or private buffers.
static int hw_ops(bm_gpu_transport *ctx, id<MTLDevice> dev,
                  id<MTLCommandQueue> q, const hw_case *h, int priv,
                  int check_info, const char *tag)
{
    bm_transport_info info;
    bm_transport_info *ip = check_info ? &info : NULL;
    @autoreleasepool {
        const size_t ob = (size_t)h->rn * 16u;
        id<MTLBuffer> rays = mkb(dev, q, priv, h->rays, (size_t)h->rn * 32u);
        id<MTLBuffer> sig = mkb(dev, q, priv, h->rsig, h->rcells * 4u);
        id<MTLBuffer> out = mkb(dev, q, priv, NULL, ob);
        CHECK(bm_gpu_transport_ray_tau_f32(ctx, h->rn, BR(rays), BR(sig),
                                           BR(out), &h->rp, ip) == BM_OK,
              "%s ray", tag);
        float *t = fnew(4u * (size_t)h->rn + 4u);
        rdb(dev, q, out, t, ob);
        if (ray_check(h, t, tag)) return 1;
        free(t);
        if (check_info) {
            if (info_check(&info, &h->i_ray, 3, 1e-4, h->rn, tag)) return 1;
            CHECK(abs((int)info.events - (int)h->i_ray.events) <=
                      (int)(h->rn / 500u + 1u),
                  "%s ray hits %u cpu %u", tag, info.events, h->i_ray.events);
        }

        id<MTLBuffer> med = mkb(dev, q, priv, h->med, h->mcells * 16u);
        id<MTLBuffer> flux = mkb(dev, q, priv, NULL, h->mcells * 4u);
        id<MTLBuffer> tal = mkb(dev, q, priv, NULL, 64u);
        CHECK(bm_gpu_transport_mc_radiative_f32(ctx, h->mn, BR(med), BR(flux),
                                                BR(tal), &h->mp, ip) == BM_OK,
              "%s mc", tag);
        float *fl = fnew(h->mcells), tl[16];
        rdb(dev, q, flux, fl, h->mcells * 4u);
        rdb(dev, q, tal, tl, 64u);
        if (mc_check(h, fl, tl, tag)) return 1;
        free(fl);
        if (check_info) {
            if (info_check(&info, &h->i_mc, 8, 3e-3, h->mn, tag)) return 1;
        }

        id<MTLBuffer> mat = mkb(dev, q, priv, h->mat, h->kcells * 4u);
        id<MTLBuffer> xs = mkb(dev, q, priv, h->xs, 80u);
        id<MTLBuffer> src = mkb(dev, q, priv, h->ksrc, (size_t)h->kn * 12u);
        id<MTLBuffer> gen = mkb(dev, q, priv, NULL, 64u);
        CHECK(bm_gpu_transport_mc_keff_f32(ctx, h->kn, BR(mat), BR(xs),
                                           BR(src), BR(gen), &h->kp,
                                           ip) == BM_OK,
              "%s keff", tag);
        float *ks = fnew(3u * (size_t)h->kn), kg[16];
        rdb(dev, q, src, ks, (size_t)h->kn * 12u);
        rdb(dev, q, gen, kg, 64u);
        if (keff_check(h, kg, ks, tag)) return 1;
        free(ks);
        if (check_info) {
            CHECK(info.gpu_items == h->kn && info.cpu_items == 0u &&
                      info.iterations == h->kp.n_gen &&
                      rel_diff(info.totals[4], h->i_keff.totals[4]) < 2e-2,
                  "%s keff info %u %.6f", tag, info.gpu_items, info.totals[4]);
        }

        const size_t cells = h->sc.cells, pb = (size_t)h->sc.na * cells * 4u;
        id<MTLBuffer> st = mkb(dev, q, priv, h->sc.st, cells * 4u);
        id<MTLBuffer> ss = mkb(dev, q, priv, h->sc.ss, cells * 4u);
        id<MTLBuffer> sq = mkb(dev, q, priv, h->sc.q, cells * 4u);
        id<MTLBuffer> phi = mkb(dev, q, priv, h->sc.phi0, cells * 4u);
        id<MTLBuffer> psi = mkb(dev, q, priv, NULL, pb);
        CHECK(bm_gpu_transport_sn_sweep_f32(ctx, BR(st), BR(ss), BR(sq),
                                            BR(phi), BR(psi), &h->sp,
                                            ip) == BM_OK,
              "%s sn", tag);
        float *ph = fnew(cells), *ps = fnew(pb / 4u);
        rdb(dev, q, phi, ph, cells * 4u);
        rdb(dev, q, psi, ps, pb);
        if (sn_check(h, ph, ps, tag)) return 1;
        free(ph);
        free(ps);
        if (check_info) {
            if (info_check(&info, &h->i_sn, 4, 1e-5, h->sc.na, tag)) return 1;
            CHECK(info.iterations == h->sp.n_iters, "%s sn iterations", tag);
        }

        const size_t eb = h->fn * 4u;
        id<MTLBuffer> e = mkb(dev, q, priv, h->fe, eb);
        id<MTLBuffer> fsa = mkb(dev, q, priv, h->fsa, eb);
        id<MTLBuffer> fst = mkb(dev, q, priv, h->fst, eb);
        id<MTLBuffer> fq = mkb(dev, q, priv, h->fq, eb);
        id<MTLBuffer> ff = mkb(dev, q, priv, NULL, 3u * eb);
        CHECK(bm_gpu_transport_fld_step_f32(ctx, BR(e), BR(fsa), BR(fst),
                                            BR(fq), BR(ff), &h->fp,
                                            ip) == BM_OK,
              "%s fld", tag);
        float *fe = fnew(h->fn), *fx = fnew(3u * h->fn);
        rdb(dev, q, e, fe, eb);
        rdb(dev, q, ff, fx, 3u * eb);
        if (fld_check(h, fe, fx, tag)) return 1;
        free(fe);
        free(fx);
        if (check_info) {
            if (info_check(&info, &h->i_fld, 2, 1e-5, (uint32_t)(h->fn / 2u),
                           tag)) {
                return 1;
            }
            CHECK(info.iterations > 0u && info.residual <= h->fp.tol,
                  "%s fld info %u %.3g", tag, info.iterations, info.residual);
        }
    }
    return 0;
}

static int test_hw_create_and_guards(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_transport *ctx = NULL;
    char msg[128] = {0};
    CHECK(bm_gpu_transport_create(BR(dev), BR(q), (bm_transport_mode)9, &ctx,
                                  msg, sizeof msg) == BM_ERR_ARG &&
              ctx == NULL && msg[0] != '\0',
          "bad mode");
    CHECK(bm_gpu_transport_create(NULL, NULL, BM_TRANSPORT_GPU, NULL, NULL,
                                  0u) == BM_ERR_ARG,
          "null out");
    ctx = mk_ctx(dev, q, BM_TRANSPORT_GPU);
    CHECK(ctx != NULL, "ctx");
    CHECK(bm_gpu_transport_set_split(ctx, 1.0f) == BM_ERR_ARG &&
              bm_gpu_transport_set_split(ctx, -0.1f) == BM_ERR_ARG &&
              bm_gpu_transport_set_split(ctx, NAN) == BM_ERR_ARG &&
              bm_gpu_transport_set_split(NULL, 0.5f) == BM_ERR_ARG &&
              bm_gpu_transport_set_split(ctx, 0.5f) == BM_OK &&
              bm_gpu_transport_set_split(ctx, 0.0f) == BM_OK,
          "set_split");
    const bm_transport_grid g = grid_of(8u, 8u, 8u, 1.0f, 1.0f, 1.0f);
    const size_t cells = cells_of(&g);
    const uint32_t n = 64u;
    const bm_transport_ray_params rp = {g, 0.0f, 1u, 0u, 0u};
    id<MTLBuffer> rays = shb(dev, NULL, n * 32u + 64u);
    id<MTLBuffer> sig = shb(dev, NULL, cells * 4u);
    id<MTLBuffer> out = shb(dev, NULL, n * 16u + 64u);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_transport_ray_tau_f32_encode(ctx, NULL, n, BR(rays), 0u,
                                              BR(sig), 0u, BR(out), 0u, NULL,
                                              0u, &rp) == BM_ERR_ARG,
          "null cb");
    CHECK(bm_gpu_transport_ray_tau_f32_encode(NULL, BR(cb), n, BR(rays), 0u,
                                              BR(sig), 0u, BR(out), 0u, NULL,
                                              0u, &rp) == BM_ERR_ARG,
          "null ctx");
    CHECK(bm_gpu_transport_ray_tau_f32_encode(ctx, BR(cb), n, BR(rays), 2u,
                                              BR(sig), 0u, BR(out), 0u, NULL,
                                              0u, &rp) == BM_ERR_ARG,
          "misaligned offset");
    CHECK(bm_gpu_transport_ray_tau_f32_encode(ctx, BR(cb), n, BR(rays), 0u,
                                              BR(sig), 0u, BR(rays), 4u, NULL,
                                              0u, &rp) == BM_ERR_ARG,
          "output over input");
    CHECK(bm_gpu_transport_ray_tau_f32_encode(ctx, BR(cb), n, BR(rays), 0u,
                                              BR(sig), 0u, BR(out), 128u, NULL,
                                              0u, &rp) == BM_ERR_ARG,
          "short output");
    CHECK(bm_gpu_transport_ray_tau_f32_encode(ctx, BR(cb), n, BR(rays), 0u,
                                              BR(sig), 0u, BR(out), 0u, BR(out),
                                              16u, &rp) == BM_ERR_ARG,
          "summary over output");
    CHECK(bm_gpu_transport_ray_tau_f32(ctx, n, BR(rays), BR(sig), NULL, &rp,
                                       NULL) == BM_ERR_ARG,
          "sync null output");
    CHECK(bm_gpu_transport_ray_tau_f32(ctx, n, BR(rays), BR(sig), BR(out),
                                       NULL, NULL) == BM_ERR_ARG,
          "null params");
    bm_transport_info info;
    CHECK(bm_gpu_transport_ray_tau_f32(ctx, 0u, NULL, BR(sig), NULL, &rp,
                                       &info) == BM_OK &&
              info.gpu_items == 0u && info.cpu_items == 0u,
          "n = 0");
    id<MTLBuffer> src = shb(dev, NULL, n * 12u), gen = shb(dev, NULL, 64u);
    id<MTLBuffer> mat = shb(dev, NULL, cells * 4u), xs = shb(dev, NULL, 16u);
    const bm_transport_keff_params kp = {g, 1u, 1u, 2u, BM_TRANSPORT_REFLECT,
                                         1u, 0u, 0u};
    CHECK(bm_gpu_transport_mc_keff_f32_encode(ctx, BR(cb), n, BR(mat), 0u,
                                              BR(xs), 0u, BR(src), 0u, BR(src),
                                              64u, NULL, 0u,
                                              &kp) == BM_ERR_ARG,
          "overlapping outputs");
    CHECK(bm_gpu_transport_mc_keff_f32_encode(ctx, BR(cb), n, BR(mat), 0u,
                                              BR(xs), 0u, BR(src), 0u, BR(gen),
                                              36u, NULL, 0u,
                                              &kp) == BM_ERR_ARG,
          "short generation rows");
    const bm_transport_sn_params sp = sn_of(g, 2u, BM_TRANSPORT_SN_DD, 1u);
    id<MTLBuffer> phi = shb(dev, NULL, cells * 4u);
    CHECK(bm_gpu_transport_sn_sweep_f32_encode(ctx, BR(cb), BR(sig), 0u,
                                               BR(sig), 0u, BR(sig), 0u,
                                               BR(phi), 0u, BR(phi), 0u, NULL,
                                               0u, &sp) == BM_ERR_ARG,
          "psi over phi");
    bm_gpu_transport_free(ctx);
    bm_gpu_transport_free(NULL);
    // CPU and HETERO reject a private buffer in any one active slot.
    static const bm_transport_mode no_modes[2] = {BM_TRANSPORT_CPU,
                                                  BM_TRANSPORT_HETERO};
    const bm_transport_mc_params mp =
        mc_of(g, BM_TRANSPORT_SOURCE_POINT, 1.0f, 1u);
    const bm_transport_fld_params fp = fld_of(
        g, 1u, 1u, BM_TRANSPORT_LIMITER_LP, BM_TRANSPORT_REFLECT, 1.0f, 0.1f);
    for (int mi = 0; mi < 2; mi++) {
        bm_gpu_transport *c2 = mk_ctx(dev, q, no_modes[mi]);
        CHECK(c2 != NULL, "ctx");
        for (int slot = 0; slot < 3; slot++) {
            const size_t len[3] = {n * 32u, cells * 4u, n * 16u};
            id<MTLBuffer> b[3];
            for (int k = 0; k < 3; k++) {
                b[k] = k == slot ? pvb(dev, q, NULL, len[k])
                                 : shb(dev, NULL, len[k]);
            }
            CHECK(bm_gpu_transport_ray_tau_f32(c2, n, BR(b[0]), BR(b[1]),
                                               BR(b[2]), &rp,
                                               NULL) == BM_ERR_ARG,
                  "mode %d private ray slot %d", mi, slot);
        }
        for (int slot = 0; slot < 3; slot++) {
            const size_t len[3] = {cells * 16u, cells * 4u, 64u};
            id<MTLBuffer> b[3];
            for (int k = 0; k < 3; k++) {
                b[k] = k == slot ? pvb(dev, q, NULL, len[k])
                                 : shb(dev, NULL, len[k]);
            }
            CHECK(bm_gpu_transport_mc_radiative_f32(c2, n, BR(b[0]), BR(b[1]),
                                                    BR(b[2]), &mp,
                                                    NULL) == BM_ERR_ARG,
                  "mode %d private mc slot %d", mi, slot);
        }
        for (int slot = 0; slot < 4; slot++) {
            const size_t len[4] = {cells * 4u, 16u, n * 12u, 64u};
            id<MTLBuffer> b[4];
            for (int k = 0; k < 4; k++) {
                b[k] = k == slot ? pvb(dev, q, NULL, len[k])
                                 : shb(dev, NULL, len[k]);
            }
            CHECK(bm_gpu_transport_mc_keff_f32(c2, n, BR(b[0]), BR(b[1]),
                                               BR(b[2]), BR(b[3]), &kp,
                                               NULL) == BM_ERR_ARG,
                  "mode %d private keff slot %d", mi, slot);
        }
        for (int slot = 0; slot < 5; slot++) {
            const size_t len[5] = {cells * 4u, cells * 4u, cells * 4u,
                                   cells * 4u, 8u * cells * 4u};
            id<MTLBuffer> b[5];
            for (int k = 0; k < 5; k++) {
                b[k] = k == slot ? pvb(dev, q, NULL, len[k])
                                 : shb(dev, NULL, len[k]);
            }
            CHECK(bm_gpu_transport_sn_sweep_f32(c2, BR(b[0]), BR(b[1]),
                                                BR(b[2]), BR(b[3]), BR(b[4]),
                                                &sp, NULL) == BM_ERR_ARG,
                  "mode %d private sn slot %d", mi, slot);
        }
        for (int slot = 0; slot < 5; slot++) {
            const size_t len[5] = {cells * 4u, cells * 4u, cells * 4u,
                                   cells * 4u, 3u * cells * 4u};
            id<MTLBuffer> b[5];
            for (int k = 0; k < 5; k++) {
                b[k] = k == slot ? pvb(dev, q, NULL, len[k])
                                 : shb(dev, NULL, len[k]);
            }
            CHECK(bm_gpu_transport_fld_step_f32(c2, BR(b[0]), BR(b[1]),
                                                BR(b[2]), BR(b[3]), BR(b[4]),
                                                &fp, NULL) == BM_ERR_ARG,
                  "mode %d private fld slot %d", mi, slot);
        }
        bm_gpu_transport_free(c2);
    }
    return 0;
}

static int test_hw_gpu_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_transport *ctx = mk_ctx(dev, q, BM_TRANSPORT_GPU);
    CHECK(ctx != NULL, "ctx");
    static const bm_transport_source kinds[3] = {BM_TRANSPORT_SOURCE_POINT,
                                                 BM_TRANSPORT_SOURCE_BEAM,
                                                 BM_TRANSPORT_SOURCE_VOLUME};
    static const char *const tags[3] = {"gpu point", "gpu beam", "gpu volume"};
    for (int k = 0; k < 3; k++) {
        hw_case h;
        hw_case_make(&h, 40009u, 60013u, 8191u, kinds[k], 1430u + (uint64_t)k);
        if (hw_ops(ctx, dev, q, &h, 0, 1, tags[k])) return 1;
        hw_case_free(&h);
    }
    // The stochastic 2-group infinite medium on the GPU.
    @autoreleasepool {
        const bm_transport_grid g = grid_of(8u, 8u, 8u, 1.0f, 1.0f, 1.0f);
        const float two[10] = {1.0f, 1.5f, 0.1f, 0.6f, 1.0f, 0.0f,
                               0.5f, 0.3f, 0.0f, 1.2f};
        const uint32_t n = 262144u, ng = 48u;
        const bm_transport_keff_params kp = {g, 2u, 1u, ng,
                                             BM_TRANSPORT_REFLECT, 4321u, 0u,
                                             0u};
        float *src = fnew(3u * n);
        uint64_t s = 99u;
        uniform_sites(&s, &g, src, n);
        id<MTLBuffer> mat = shb(dev, NULL, cells_of(&g) * 4u);
        memset(mat.contents, 0, cells_of(&g) * 4u);
        id<MTLBuffer> xs = shb(dev, two, sizeof two);
        id<MTLBuffer> bs = shb(dev, src, (size_t)n * 12u);
        id<MTLBuffer> gen = shb(dev, NULL, (size_t)ng * 16u);
        bm_transport_info info;
        CHECK(bm_gpu_transport_mc_keff_f32(ctx, n, BR(mat), BR(xs), BR(bs),
                                           BR(gen), &kp, &info) == BM_OK,
              "keff");
        const double k2 = 0.1 / 0.5 + 0.3 * 0.6 / (0.5 * 0.3);
        CHECK(fabs(info.totals[4] - k2) < 1e-3 * k2, "GPU 2-group k %.6f exact %.6f",
              info.totals[4], k2);
        const float one[4] = {1.5f, 1.35f, 1.0f, 0.0f};
        id<MTLBuffer> xs1 = shb(dev, one, sizeof one);
        bm_transport_keff_params k1 = kp;
        k1.n_groups = 1u;
        k1.n_gen = 4u;
        memcpy(bs.contents, src, (size_t)n * 12u);
        CHECK(bm_gpu_transport_mc_keff_f32(ctx, n, BR(mat), BR(xs1), BR(bs),
                                           BR(gen), &k1, &info) == BM_OK,
              "keff 1 group");
        CHECK(fabs(info.totals[4] - 0.9) < 1e-4 * 0.9, "GPU 1-group k %.7f",
              info.totals[4]);
        free(src);
    }
    // A 40x36 slab keeps a direction's three face planes in threadgroup
    // memory; a 96x88 slab needs 36 KiB for them, more than a threadgroup
    // holds, so its sweep keeps them in device memory. Both match the CPU.
    static const uint32_t slab[2][2] = {{40u, 36u}, {96u, 88u}};
    for (int k = 0; k < 2; k++) {
        @autoreleasepool {
            sn_case c;
            sn_make(&c, grid_of(slab[k][0], slab[k][1], 4u, 0.3f, 0.35f, 0.5f),
                    4u, 0, 7700u + (uint64_t)k);
            const bm_transport_sn_params p =
                sn_of(c.g, 4u, BM_TRANSPORT_SN_DD, 3u);
            float *ref = fdup(c.phi0, c.cells);
            bm_transport_info ri, gi;
            CHECK(bm_cpu_transport_sn_sweep_f32(c.st, c.ss, c.q, ref, NULL, &p,
                                                &ri) == BM_OK,
                  "slab cpu sn");
            id<MTLBuffer> st = shb(dev, c.st, c.cells * 4u);
            id<MTLBuffer> ss = shb(dev, c.ss, c.cells * 4u);
            id<MTLBuffer> sq = shb(dev, c.q, c.cells * 4u);
            id<MTLBuffer> phi = shb(dev, c.phi0, c.cells * 4u);
            CHECK(bm_gpu_transport_sn_sweep_f32(ctx, BR(st), BR(ss), BR(sq),
                                                BR(phi), NULL, &p,
                                                &gi) == BM_OK,
                  "slab gpu sn");
            const double r =
                rel_l2_ff((const float *)phi.contents, ref, c.cells);
            CHECK(r < 1e-5, "slab %ux%u sn phi %.3g", slab[k][0], slab[k][1],
                  r);
            CHECK(rel_diff(gi.totals[0], ri.totals[0]) < 1e-5 &&
                      rel_diff(gi.totals[1], ri.totals[1]) < 1e-5,
                  "slab %ux%u sn leakage %.7g %.7g", slab[k][0], slab[k][1],
                  gi.totals[0], ri.totals[0]);
            free(ref);
            sn_free(&c);
        }
    }
    bm_gpu_transport_free(ctx);
    return 0;
}

// Synchronous statuses on the GPU and whole-machine paths and the summary
// code of the encoder, for every clean, range, non-finite and mixed input.
static bm_status edge_gpu(bm_gpu_transport *ctx, id<MTLDevice> dev,
                          id<MTLCommandQueue> q, edge_set *s, int op,
                          uint32_t *code)
{
    const size_t c = s->cells;
    id<MTLCommandBuffer> cb = code != NULL ? [q commandBuffer] : nil;
    id<MTLBuffer> sum = shb(dev, NULL, BM_TRANSPORT_SUMMARY_WORDS * 4u);
    bm_status st;
    if (op <= 1 || op == 9) {
        const bm_transport_ray_params p = edge_ray_params(s, op);
        id<MTLBuffer> r = shb(dev, s->rays, 64u * 32u);
        id<MTLBuffer> g = shb(dev, s->sig, c * 4u);
        id<MTLBuffer> o = shb(dev, NULL, 64u * 16u);
        st = cb != nil ? bm_gpu_transport_ray_tau_f32_encode(
                             ctx, BR(cb), 64u, BR(r), 0u, BR(g), 0u, BR(o), 0u,
                             BR(sum), 0u, &p)
                       : bm_gpu_transport_ray_tau_f32(ctx, 64u, BR(r), BR(g),
                                                      BR(o), &p, NULL);
    } else if (op == 2) {
        const bm_transport_mc_params p =
            mc_of(s->g, BM_TRANSPORT_SOURCE_POINT, 1.0f, 3u);
        id<MTLBuffer> m = shb(dev, s->med, c * 16u);
        id<MTLBuffer> f = shb(dev, NULL, c * 4u), t = shb(dev, NULL, 64u);
        st = cb != nil ? bm_gpu_transport_mc_radiative_f32_encode(
                             ctx, BR(cb), 64u, BR(m), 0u, BR(f), 0u, BR(t), 0u,
                             BR(sum), 0u, &p)
                       : bm_gpu_transport_mc_radiative_f32(
                             ctx, 64u, BR(m), BR(f), BR(t), &p, NULL);
    } else if (op <= 4) {
        const bm_transport_keff_params p = {s->g, 2u, 1u, 2u,
                                            BM_TRANSPORT_REFLECT, 3u, 0u, 0u};
        id<MTLBuffer> m = shb(dev, s->mat, c * 4u), x = shb(dev, s->xs, 40u);
        id<MTLBuffer> sr = shb(dev, s->src, 64u * 12u);
        id<MTLBuffer> gn = shb(dev, NULL, 32u);
        st = cb != nil ? bm_gpu_transport_mc_keff_f32_encode(
                             ctx, BR(cb), 64u, BR(m), 0u, BR(x), 0u, BR(sr),
                             0u, BR(gn), 0u, BR(sum), 0u, &p)
                       : bm_gpu_transport_mc_keff_f32(ctx, 64u, BR(m), BR(x),
                                                      BR(sr), BR(gn), &p, NULL);
    } else if (op <= 6) {
        const bm_transport_sn_params p = sn_of(s->g, 2u, BM_TRANSPORT_SN_DD, 2u);
        id<MTLBuffer> a = shb(dev, s->st, c * 4u), b = shb(dev, s->ss, c * 4u);
        id<MTLBuffer> qq = shb(dev, s->q, c * 4u), ph = shb(dev, s->phi, c * 4u);
        st = cb != nil ? bm_gpu_transport_sn_sweep_f32_encode(
                             ctx, BR(cb), BR(a), 0u, BR(b), 0u, BR(qq), 0u,
                             BR(ph), 0u, NULL, 0u, BR(sum), 0u, &p)
                       : bm_gpu_transport_sn_sweep_f32(ctx, BR(a), BR(b),
                                                       BR(qq), BR(ph), NULL, &p,
                                                       NULL);
    } else {
        const bm_transport_fld_params p =
            fld_of(s->g, 2u, 1u, BM_TRANSPORT_LIMITER_LP, BM_TRANSPORT_REFLECT,
                   1.0f, 0.1f);
        id<MTLBuffer> e = shb(dev, s->e, 2u * c * 4u);
        id<MTLBuffer> a = shb(dev, s->sa, 2u * c * 4u);
        id<MTLBuffer> t = shb(dev, s->ft, 2u * c * 4u);
        st = cb != nil ? bm_gpu_transport_fld_step_f32_encode(
                             ctx, BR(cb), BR(e), 0u, BR(a), 0u, BR(t), 0u, NULL,
                             0u, NULL, 0u, BR(sum), 0u, &p)
                       : bm_gpu_transport_fld_step_f32(ctx, BR(e), BR(a), BR(t),
                                                       NULL, NULL, &p, NULL);
    }
    if (cb != nil) {
        [cb commit];
        [cb waitUntilCompleted];
        *code = ((const uint32_t *)sum.contents)[2];
    }
    return st;
}

static int test_hw_status_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_transport *gctx = mk_ctx(dev, q, BM_TRANSPORT_GPU);
    bm_gpu_transport *hctx = mk_ctx(dev, q, BM_TRANSPORT_HETERO);
    CHECK(gctx != NULL && hctx != NULL, "ctx");
    static const bm_status want[4] = {BM_OK, BM_ERR_RANGE, BM_ERR_NONFINITE,
                                      BM_ERR_NONFINITE};
    static const uint32_t codes[4] = {0u, 2u, 1u, 1u};
    for (int op = 0; op < EDGE_OPS; op++) {
        for (int v = 0; v < 4; v++) {
            @autoreleasepool {
                edge_set s;
                edge_make(&s);
                edge_poison(&s, op, v);
                const bm_status gs = edge_gpu(gctx, dev, q, &s, op, NULL);
                const bm_status hs = edge_gpu(hctx, dev, q, &s, op, NULL);
                uint32_t code = 99u;
                const bm_status es = edge_gpu(gctx, dev, q, &s, op, &code);
                CHECK(gs == want[v] && hs == want[v] && es == BM_OK &&
                          code == codes[v],
                      "op %d variant %d: gpu %d hetero %d summary %u", op, v,
                      gs, hs, code);
                edge_free(&s);
            }
        }
    }
    // Normal-range float values near the bottom of the range stay exact.
    @autoreleasepool {
        edge_set s;
        edge_make(&s);
        for (size_t c = 0u; c < s.cells; c++) s.sig[c] = 1.0e-35f;
        s.sig[0] = -0.0f;
        float co[256];
        const bm_transport_ray_params p = {s.g, 0.0f, 3u, 0u, 0u};
        CHECK(bm_cpu_transport_ray_tau_f32(64u, s.rays, s.sig, co, &p, NULL) ==
                  BM_OK,
              "tiny cpu");
        id<MTLBuffer> r = shb(dev, s.rays, 64u * 32u);
        id<MTLBuffer> g = shb(dev, s.sig, s.cells * 4u);
        id<MTLBuffer> o = shb(dev, NULL, 64u * 16u);
        CHECK(bm_gpu_transport_ray_tau_f32(gctx, 64u, BR(r), BR(g), BR(o), &p,
                                           NULL) == BM_OK,
              "tiny gpu");
        const float *go = (const float *)o.contents;
        for (uint32_t i = 0u; i < 64u; i++) {
            CHECK(go[4u * i] > 0.0f && rel_diff(go[4u * i], co[4u * i]) < 1e-5 &&
                      go[4u * i + 1u] == 1.0f,
                  "tiny tau %u %g cpu %g", i, go[4u * i], co[4u * i]);
        }
        edge_free(&s);
    }
    // n = 0 photons zero the flux and the tally on every path.
    for (int mi = 0; mi < 2; mi++) {
        for (int priv = 0; priv < (mi == 0 ? 2 : 1); priv++) {
            @autoreleasepool {
                bm_gpu_transport *ctx = mi == 0 ? gctx : hctx;
                edge_set s;
                edge_make(&s);
                float ones[256];
                for (int k = 0; k < 256; k++) ones[k] = 1.0f;
                id<MTLBuffer> m = mkb(dev, q, priv, s.med, s.cells * 16u);
                id<MTLBuffer> f = mkb(dev, q, priv, ones, s.cells * 4u);
                id<MTLBuffer> t = mkb(dev, q, priv, ones, 64u);
                const bm_transport_mc_params p =
                    mc_of(s.g, BM_TRANSPORT_SOURCE_POINT, 1.0f, 3u);
                CHECK(bm_gpu_transport_mc_radiative_f32(ctx, 0u, BR(m), BR(f),
                                                        BR(t), &p,
                                                        NULL) == BM_OK,
                      "mode %d private %d n = 0", mi, priv);
                float fb[256], tb[16];
                rdb(dev, q, f, fb, s.cells * 4u);
                rdb(dev, q, t, tb, 64u);
                for (size_t c = 0u; c < s.cells; c++) {
                    CHECK(fb[c] == 0.0f, "n = 0 flux %zu", c);
                }
                for (int k = 0; k < 16; k++) CHECK(tb[k] == 0.0f, "n = 0 tally");
                edge_free(&s);
            }
        }
    }
    // Odd and even generation counts end with the sites in src.
    for (uint32_t ng = 1u; ng <= 3u; ng++) {
        @autoreleasepool {
            const bm_transport_grid g = grid_of(6u, 6u, 6u, 1.0f, 1.0f, 1.0f);
            const float one[4] = {1.0f, 0.6f, 1.0f, 0.5f};
            keff_case k;
            keff_make(&k, g, 1u, one, 4096u, ng, BM_TRANSPORT_REFLECT,
                      60u + ng);
            id<MTLBuffer> mat = shb(dev, k.mat, cells_of(&g) * 4u);
            id<MTLBuffer> xs = shb(dev, k.xs, 16u);
            id<MTLBuffer> src = shb(dev, k.src, 4096u * 12u);
            id<MTLBuffer> gen = shb(dev, NULL, ng * 16u);
            CHECK(bm_gpu_transport_mc_keff_f32(gctx, k.n, BR(mat), BR(xs),
                                               BR(src), BR(gen), &k.p,
                                               NULL) == BM_OK,
                  "keff %u", ng);
            CHECK(keff_run(&k, NULL), "cpu keff");
            uint32_t diff = 0u;
            const float *gs = (const float *)src.contents;
            for (uint32_t i = 0u; i < 3u * k.n; i++) {
                if (fabsf(gs[i] - k.src[i]) > 1e-4f) diff++;
            }
            CHECK(diff <= 3u * k.n / 100u, "generations %u: %u sites differ",
                  ng, diff);
            CHECK(rel_l2_ff((const float *)gen.contents, k.gen, 4u) < 1e-5,
                  "generations %u first row", ng);
            keff_free(&k);
        }
    }
    // Invalid FLD right after mc_keff on the same context (dirty SC_D) must
    // zero its indirect dispatch args cleanly, and FLD face flux overflow must
    // report BM_ERR_NONFINITE on sync and summary 1 on encode.
    @autoreleasepool {
        const bm_transport_grid g = grid_of(2u, 1u, 1u, 1.0e-4f, 1.0f, 1.0f);
        const bm_transport_fld_params fp =
            fld_of(g, 1u, 1u, BM_TRANSPORT_LIMITER_NONE, BM_TRANSPORT_REFLECT,
                   1.0e12f, 1.0e-25f);
        const float e0[2] = {0.0f, 1.0e18f}, sa0[2] = {0.0f, 0.0f};
        const float bad_sa[2] = {2.0f, 0.0f}, st0[2] = {1.0e-6f, 1.0e-6f};
        id<MTLBuffer> be = shb(dev, e0, sizeof e0);
        id<MTLBuffer> bsa = shb(dev, bad_sa, sizeof bad_sa);
        id<MTLBuffer> bst = shb(dev, st0, sizeof st0);
        id<MTLBuffer> bfl = shb(dev, NULL, 6u * 4u);
        CHECK(bm_gpu_transport_fld_step_f32(gctx, BR(be), BR(bsa), BR(bst),
                                            NULL, NULL, &fp,
                                            NULL) == BM_ERR_RANGE,
              "gpu invalid fld after keff");
        memcpy(be.contents, e0, sizeof e0);
        memcpy(bsa.contents, sa0, sizeof sa0);
        CHECK(bm_gpu_transport_fld_step_f32(gctx, BR(be), BR(bsa), BR(bst),
                                            NULL, BR(bfl), &fp,
                                            NULL) == BM_ERR_NONFINITE,
              "gpu fld flux overflow");
        memcpy(be.contents, e0, sizeof e0);
        id<MTLBuffer> sum = shb(dev, NULL, BM_TRANSPORT_SUMMARY_WORDS * 4u);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_transport_fld_step_f32_encode(
                  gctx, BR(cb), BR(be), 0u, BR(bsa), 0u, BR(bst), 0u, NULL, 0u,
                  BR(bfl), 0u, BR(sum), 0u, &fp) == BM_OK,
              "encode fld flux overflow");
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted &&
                  ((const uint32_t *)sum.contents)[2] == 1u,
              "encode fld flux overflow summary %u",
              ((const uint32_t *)sum.contents)[2]);
    }
    bm_gpu_transport_free(gctx);
    bm_gpu_transport_free(hctx);
    return 0;
}

static int test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    static const bm_transport_mode ok_modes[2] = {BM_TRANSPORT_GPU,
                                                  BM_TRANSPORT_AUTO};
    for (int mi = 0; mi < 2; mi++) {
        bm_gpu_transport *ctx = mk_ctx(dev, q, ok_modes[mi]);
        CHECK(ctx != NULL, "ctx");
        hw_case h;
        hw_case_make(&h, 1u, 1u, 1u, BM_TRANSPORT_SOURCE_POINT, 3300u);
        if (hw_ops(ctx, dev, q, &h, 1, 0, "private minimal")) return 1;
        hw_case_free(&h);
        hw_case_make(&h, 4099u, 5003u, 2049u, BM_TRANSPORT_SOURCE_VOLUME,
                     3301u);
        if (hw_ops(ctx, dev, q, &h, 1, 1, "private")) return 1;
        hw_case_free(&h);
        bm_gpu_transport_free(ctx);
    }
    return 0;
}

static int sn_split_check(bm_gpu_transport *ctx, id<MTLDevice> dev,
                          const hw_case *h, bm_transport_info *info,
                          const char *tag)
{
    const size_t cells = h->sc.cells;
    id<MTLBuffer> st = shb(dev, h->sc.st, cells * 4u);
    id<MTLBuffer> ss = shb(dev, h->sc.ss, cells * 4u);
    id<MTLBuffer> sq = shb(dev, h->sc.q, cells * 4u);
    id<MTLBuffer> phi = shb(dev, h->sc.phi0, cells * 4u);
    CHECK(bm_gpu_transport_sn_sweep_f32(ctx, BR(st), BR(ss), BR(sq), BR(phi),
                                        NULL, &h->sp, info) == BM_OK,
          "%s sn", tag);
    if (sn_check(h, (const float *)phi.contents, NULL, tag)) return 1;
    if (info != NULL) {
        if (info_check(info, &h->i_sn, 4, 1e-5, h->sc.na, tag)) return 1;
    }
    return 0;
}

// Extreme fixed splits, then the adaptive split through more than one
// 64-call recalibration window.
static int test_hw_hetero_splits_and_recal(id<MTLDevice> dev,
                                           id<MTLCommandQueue> q)
{
    bm_gpu_transport *ctx = mk_ctx(dev, q, BM_TRANSPORT_HETERO);
    CHECK(ctx != NULL, "ctx");
    hw_case h;
    hw_case_make(&h, 40009u, 40009u, 4099u, BM_TRANSPORT_SOURCE_POINT, 3400u);
    static const float fr[2] = {0.01f, 0.99f};
    for (int k = 0; k < 2; k++) {
        CHECK(bm_gpu_transport_set_split(ctx, fr[k]) == BM_OK, "set_split");
        const char *tag = fr[k] < 0.5f ? "split 0.01" : "split 0.99";
        if (hw_ops(ctx, dev, q, &h, 0, 1, tag)) return 1;
        @autoreleasepool {
            bm_transport_info info;
            id<MTLBuffer> rays = shb(dev, h.rays, (size_t)h.rn * 32u);
            id<MTLBuffer> sig = shb(dev, h.rsig, h.rcells * 4u);
            id<MTLBuffer> out = shb(dev, NULL, (size_t)h.rn * 16u);
            CHECK(bm_gpu_transport_ray_tau_f32(ctx, h.rn, BR(rays), BR(sig),
                                               BR(out), &h.rp, &info) == BM_OK,
                  "ray");
            CHECK(info.gpu_items > 0u && info.cpu_items > 0u &&
                      info.gpu_items % 32u == 0u,
                  "%s ray items %u %u", tag, info.gpu_items, info.cpu_items);
            if (ray_check(&h, (const float *)out.contents, tag)) return 1;
            id<MTLBuffer> med = shb(dev, h.med, h.mcells * 16u);
            id<MTLBuffer> flux = shb(dev, NULL, h.mcells * 4u);
            id<MTLBuffer> tal = shb(dev, NULL, 64u);
            CHECK(bm_gpu_transport_mc_radiative_f32(ctx, h.mn, BR(med),
                                                    BR(flux), BR(tal), &h.mp,
                                                    &info) == BM_OK &&
                      info.gpu_items > 0u && info.cpu_items > 0u &&
                      info.gpu_items % 32u == 0u,
                  "%s mc items %u %u", tag, info.gpu_items, info.cpu_items);
            if (mc_check(&h, (const float *)flux.contents,
                         (const float *)tal.contents, tag)) {
                return 1;
            }
            if (sn_split_check(ctx, dev, &h, &info, tag)) return 1;
            CHECK(info.gpu_items > 0u && info.cpu_items > 0u,
                  "%s sn directions %u %u", tag, info.gpu_items,
                  info.cpu_items);
        }
    }
    CHECK(bm_gpu_transport_set_split(ctx, 0.0f) == BM_OK, "adaptive");
    @autoreleasepool {
        id<MTLBuffer> rays = shb(dev, h.rays, (size_t)h.rn * 32u);
        id<MTLBuffer> sig = shb(dev, h.rsig, h.rcells * 4u);
        id<MTLBuffer> out = shb(dev, NULL, (size_t)h.rn * 16u);
        id<MTLBuffer> med = shb(dev, h.med, h.mcells * 16u);
        id<MTLBuffer> flux = shb(dev, NULL, h.mcells * 4u);
        id<MTLBuffer> tal = shb(dev, NULL, 64u);
        int split_at[2][2] = {{0, 0}, {0, 0}};
        for (int it = 0; it < 66; it++) {
            bm_transport_info info;
            memset(out.contents, 0, (size_t)h.rn * 16u);
            CHECK(bm_gpu_transport_ray_tau_f32(ctx, h.rn, BR(rays), BR(sig),
                                               BR(out), &h.rp, &info) == BM_OK,
                  "adaptive ray %d", it);
            if (ray_check(&h, (const float *)out.contents, "adaptive")) return 1;
            if (it == 0 || it == 64) {
                split_at[0][it == 64] =
                    info.gpu_items > 0u && info.cpu_items > 0u;
            }
            CHECK(bm_gpu_transport_mc_radiative_f32(ctx, h.mn, BR(med),
                                                    BR(flux), BR(tal), &h.mp,
                                                    &info) == BM_OK,
                  "adaptive mc %d", it);
            if (mc_check(&h, (const float *)flux.contents,
                         (const float *)tal.contents, "adaptive")) {
                return 1;
            }
            CHECK(info.gpu_items + info.cpu_items == h.mn, "mc items");
            if (it == 0 || it == 64) {
                split_at[1][it == 64] =
                    info.gpu_items > 0u && info.cpu_items > 0u;
            }
            if (sn_split_check(ctx, dev, &h, NULL, "adaptive")) return 1;
        }
        CHECK(split_at[0][0] && split_at[0][1] && split_at[1][0] &&
                  split_at[1][1],
              "recalibration windows %d %d %d %d", split_at[0][0],
              split_at[0][1], split_at[1][0], split_at[1][1]);
        // k-eigenvalue and diffusion run on the GPU alone under HETERO.
        bm_transport_info info;
        id<MTLBuffer> e = shb(dev, h.fe, h.fn * 4u);
        id<MTLBuffer> fa = shb(dev, h.fsa, h.fn * 4u);
        id<MTLBuffer> ft = shb(dev, h.fst, h.fn * 4u);
        CHECK(bm_gpu_transport_fld_step_f32(ctx, BR(e), BR(fa), BR(ft), NULL,
                                            NULL, &h.fp, &info) == BM_OK &&
                  info.gpu_items == h.fn / 2u && info.cpu_items == 0u,
              "hetero diffusion on the GPU");
    }
    hw_case_free(&h);
    bm_gpu_transport_free(ctx);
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

// Every encoder in one command buffer at 4-byte offsets: diffusion feeds the
// S_N source, two S_N encodes continue one iteration, and the flux becomes
// the ray grid's sigma_t; photons and k-eigenvalue run on their own data.
static int test_hw_single_cb_chaining_and_canaries(id<MTLDevice> dev,
                                                   id<MTLCommandQueue> q)
{
    bm_gpu_transport *ctx = mk_ctx(dev, q, BM_TRANSPORT_GPU);
    CHECK(ctx != NULL, "ctx");
    hw_case h;
    hw_case_make(&h, 3001u, 5003u, 1025u, BM_TRANSPORT_SOURCE_VOLUME, 3500u);
    const size_t O = 4u, T = 64u, S = BM_TRANSPORT_SUMMARY_WORDS * 4u;
    const bm_transport_grid g = h.sc.g;
    const size_t cells = h.sc.cells, c4 = cells * 4u;
    bm_transport_fld_params fp = h.fp;
    fp.n_groups = 1u;
    bm_transport_sn_params sp = sn_of(g, 4u, BM_TRANSPORT_SN_STEP, 3u);
    bm_transport_sn_params sp2 = sp;
    sp2.n_iters = 6u;
    const bm_transport_ray_params rp = {g, 0.0f, 9u, 0u, 0u};
    double len[3];
    grid_len(&g, len);
    const uint32_t rn = 2003u;
    float *rays = fnew(8u * rn);
    uint64_t s = 3501u;
    for (uint32_t i = 0u; i < rn; i++) rand_ray(&s, len, rays + 8u * i);
    // CPU chain.
    float *re = fdup(h.fe, cells), *rphi = fdup(h.sc.phi0, cells);
    float *rout = fnew(4u * rn);
    CHECK(bm_cpu_transport_fld_step_f32(re, h.fsa, h.fst, h.fq, NULL, &fp,
                                        NULL) == BM_OK,
          "ref fld");
    CHECK(bm_cpu_transport_sn_sweep_f32(h.sc.st, h.sc.ss, re, rphi, NULL, &sp2,
                                        NULL) == BM_OK,
          "ref sn");
    CHECK(bm_cpu_transport_ray_tau_f32(rn, rays, rphi, rout, &rp, NULL) ==
              BM_OK,
          "ref ray");
    @autoreleasepool {
        id<MTLBuffer> e = canary_buf(dev, O, c4, T, h.fe);
        id<MTLBuffer> fa = canary_buf(dev, O, c4, T, h.fsa);
        id<MTLBuffer> ft = canary_buf(dev, O, c4, T, h.fst);
        id<MTLBuffer> fq = canary_buf(dev, O, c4, T, h.fq);
        id<MTLBuffer> st = canary_buf(dev, O, c4, T, h.sc.st);
        id<MTLBuffer> ss = canary_buf(dev, O, c4, T, h.sc.ss);
        id<MTLBuffer> phi = canary_buf(dev, O, c4, T, h.sc.phi0);
        id<MTLBuffer> br = canary_buf(dev, O, (size_t)rn * 32u, T, rays);
        id<MTLBuffer> bo = canary_buf(dev, O, (size_t)rn * 16u, T, NULL);
        id<MTLBuffer> med = canary_buf(dev, O, h.mcells * 16u, T, h.med);
        id<MTLBuffer> flux = canary_buf(dev, O, h.mcells * 4u, T, NULL);
        id<MTLBuffer> tal = canary_buf(dev, O, 64u, T, NULL);
        id<MTLBuffer> mat = canary_buf(dev, O, h.kcells * 4u, T, h.mat);
        id<MTLBuffer> xs = canary_buf(dev, O, 80u, T, h.xs);
        id<MTLBuffer> src = canary_buf(dev, O, (size_t)h.kn * 12u, T, h.ksrc);
        id<MTLBuffer> gen = canary_buf(dev, O, 64u, T, NULL);
        id<MTLBuffer> sums[6];
        for (int k = 0; k < 6; k++) sums[k] = canary_buf(dev, O, S, T, NULL);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_transport_fld_step_f32_encode(
                  ctx, BR(cb), BR(e), O, BR(fa), O, BR(ft), O, BR(fq), O, NULL,
                  0u, BR(sums[0]), O, &fp) == BM_OK,
              "fld encode");
        for (int k = 0; k < 2; k++) {
            CHECK(bm_gpu_transport_sn_sweep_f32_encode(
                      ctx, BR(cb), BR(st), O, BR(ss), O, BR(e), O, BR(phi), O,
                      NULL, 0u, BR(sums[1 + k]), O, &sp) == BM_OK,
                  "sn encode %d", k);
        }
        CHECK(bm_gpu_transport_ray_tau_f32_encode(
                  ctx, BR(cb), rn, BR(br), O, BR(phi), O, BR(bo), O,
                  BR(sums[3]), O, &rp) == BM_OK,
              "ray encode");
        CHECK(bm_gpu_transport_mc_radiative_f32_encode(
                  ctx, BR(cb), h.mn, BR(med), O, BR(flux), O, BR(tal), O,
                  BR(sums[4]), O, &h.mp) == BM_OK,
              "mc encode");
        CHECK(bm_gpu_transport_mc_keff_f32_encode(
                  ctx, BR(cb), h.kn, BR(mat), O, BR(xs), O, BR(src), O,
                  BR(gen), O, BR(sums[5]), O, &h.kp) == BM_OK,
              "keff encode");
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted, "cb status");
        id<MTLBuffer> all[] = {e,   fa,   ft,  fq,  st,  ss,  phi, br,
                               bo,  med,  flux, tal, mat, xs, src, gen};
        const size_t lens[] = {c4,
                               c4,
                               c4,
                               c4,
                               c4,
                               c4,
                               c4,
                               (size_t)rn * 32u,
                               (size_t)rn * 16u,
                               h.mcells * 16u,
                               h.mcells * 4u,
                               64u,
                               h.kcells * 4u,
                               80u,
                               (size_t)h.kn * 12u,
                               64u};
        for (size_t k = 0u; k < sizeof lens / sizeof lens[0]; k++) {
            CHECK(canary_ok(all[k], O, lens[k]), "canary %zu", k);
        }
        const uint32_t items[6] = {(uint32_t)cells, (uint32_t)cells,
                                   (uint32_t)cells, rn, h.mn, h.kn};
        for (int k = 0; k < 6; k++) {
            CHECK(canary_ok(sums[k], O, S), "summary canary %d", k);
            const uint32_t *w = (const uint32_t *)at(sums[k], O);
            CHECK(w[0] == items[k] && w[1] == 0u && w[2] == 0u,
                  "summary %d: %u %u %u", k, w[0], w[1], w[2]);
        }
        CHECK(((const uint32_t *)at(sums[1], O))[3] == 3u, "sn iterations");
        CHECK(rel_l2_ff(at(e, O), re, cells) < 1e-5, "chain fld %.3g",
              rel_l2_ff(at(e, O), re, cells));
        CHECK(rel_l2_ff(at(phi, O), rphi, cells) < 1e-5, "chain sn %.3g",
              rel_l2_ff(at(phi, O), rphi, cells));
        CHECK(col_l2(at(bo, O), rout, rn, 0) < 1e-5, "chain ray %.3g",
              col_l2(at(bo, O), rout, rn, 0));
        if (mc_check(&h, at(flux, O), at(tal, O), "chain")) return 1;
        if (keff_check(&h, at(gen, O), at(src, O), "chain")) return 1;
    }
    free(rays);
    free(re);
    free(rphi);
    free(rout);
    hw_case_free(&h);
    bm_gpu_transport_free(ctx);
    return 0;
}

// A stiff diffusion step needs more PCG iterations than a synchronous GPU
// call first encodes: the call must notice and rerun, give the CPU's E,
// and give the same E again once it has learned the count. A max_iters cap
// must stop both engines at the same place and count the capped steps.
static int test_hw_fld_iteration_budget(id<MTLDevice> dev,
                                        id<MTLCommandQueue> q)
{
    bm_gpu_transport *ctx = mk_ctx(dev, q, BM_TRANSPORT_GPU);
    CHECK(ctx != NULL, "ctx");
    const bm_transport_grid g = grid_of(24u, 20u, 16u, 0.5f, 0.5f, 0.5f);
    const size_t cells = cells_of(&g);
    float *e0 = fnew(cells), *sa = fnew(cells), *st = fnew(cells);
    float *ec = fnew(cells), *eg = fnew(cells);
    uint64_t s = 14399u;
    for (size_t c = 0u; c < cells; c++) {
        e0[c] = rng_f(&s, 0.0, 1.0) < 0.05 ? (float)rng_f(&s, 10.0, 100.0)
                                             : (float)rng_f(&s, 0.0, 0.1);
        st[c] = (float)rng_f(&s, 0.02, 0.2);
        sa[c] = 0.01f * st[c];
    }
    bm_transport_fld_params p = fld_of(g, 1u, 2u, BM_TRANSPORT_LIMITER_LP,
                                       BM_TRANSPORT_REFLECT, 1.0f, 40.0f);
    p.max_iters = 1000u;
    p.tol = 1.0e-6f;
    bm_transport_info ic, ig;
    memcpy(ec, e0, cells * 4u);
    CHECK(bm_cpu_transport_fld_step_f32(ec, sa, st, NULL, NULL, &p, &ic) ==
              BM_OK,
          "cpu stiff");
    CHECK(ic.events == 0u && ic.iterations > 2u * 64u,
          "stiff case needs %u iterations over 2 steps, %u capped",
          ic.iterations, ic.events);
    id<MTLBuffer> be = shb(dev, e0, cells * 4u);
    id<MTLBuffer> bsa = shb(dev, sa, cells * 4u);
    id<MTLBuffer> bst = shb(dev, st, cells * 4u);
    for (int pass = 0; pass < 2; pass++) {
        memcpy(be.contents, e0, cells * 4u);
        CHECK(bm_gpu_transport_fld_step_f32(ctx, BR(be), BR(bsa), BR(bst),
                                            NULL, NULL, &p, &ig) == BM_OK,
              "gpu stiff %d", pass);
        CHECK(ig.events == 0u && ig.iterations > 2u * 64u,
              "gpu stiff %d: %u iterations, %u capped", pass, ig.iterations,
              ig.events);
        CHECK(rel_l2_ff((const float *)be.contents, ec, cells) < 1e-5,
              "gpu stiff %d E %.3g", pass,
              rel_l2_ff((const float *)be.contents, ec, cells));
        if (pass == 0) {
            memcpy(eg, be.contents, cells * 4u);
        } else {
            CHECK(memcmp(eg, be.contents, cells * 4u) == 0,
                  "the learned count changes E");
        }
    }
    p.max_iters = 5u;
    memcpy(ec, e0, cells * 4u);
    CHECK(bm_cpu_transport_fld_step_f32(ec, sa, st, NULL, NULL, &p, &ic) ==
              BM_OK,
          "cpu capped");
    memcpy(be.contents, e0, cells * 4u);
    CHECK(bm_gpu_transport_fld_step_f32(ctx, BR(be), BR(bsa), BR(bst), NULL,
                                        NULL, &p, &ig) == BM_OK,
          "gpu capped");
    CHECK(ic.events == 2u && ig.events == 2u && ic.iterations == 10u &&
              ig.iterations == 10u,
          "capped: cpu %u/%u gpu %u/%u", ic.iterations, ic.events,
          ig.iterations, ig.events);
    CHECK(rel_l2_ff((const float *)be.contents, ec, cells) < 1e-5,
          "capped E %.3g", rel_l2_ff((const float *)be.contents, ec, cells));
    bm_gpu_transport_free(ctx);
    free(e0);
    free(sa);
    free(st);
    free(ec);
    free(eg);
    return 0;
}

typedef struct hw_tsan_ctx {
    bm_gpu_transport *ctx;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    const hw_case *h;
    int fails;
} hw_tsan_ctx;

static void *hw_tsan_worker(void *arg)
{
    hw_tsan_ctx *c = (hw_tsan_ctx *)arg;
    @autoreleasepool {
        for (int it = 0; it < 2; it++) {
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
    static const bm_transport_mode modes[2] = {BM_TRANSPORT_HETERO,
                                               BM_TRANSPORT_GPU};
    for (int mi = 0; mi < 2; mi++) {
        bm_gpu_transport *ctx = mk_ctx(dev, q, modes[mi]);
        CHECK(ctx != NULL, "ctx");
        hw_case hc[4];
        hw_tsan_ctx cs[4];
        pthread_t th[4];
        for (int i = 0; i < 4; i++) {
            hw_case_make(&hc[i], 12011u + (uint32_t)i * 101u, 9001u, 1025u,
                         BM_TRANSPORT_SOURCE_POINT, 3600u + (uint64_t)i);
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
        bm_gpu_transport_free(ctx);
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
        RUN(test_hw_create_and_guards, dev, q);
        RUN(test_hw_gpu_parity, dev, q);
        RUN(test_hw_status_parity, dev, q);
        RUN(test_hw_private_matrix, dev, q);
        RUN(test_hw_hetero_splits_and_recal, dev, q);
        RUN(test_hw_single_cb_chaining_and_canaries, dev, q);
        RUN(test_hw_fld_iteration_budget, dev, q);
        RUN(test_hw_4caller_shared_engine_tsan, dev, q);
    }
    if (g_fails != 0) return 1;
    printf("transport_hw: all checks passed\n");
    return 0;
}
