// SPDX-License-Identifier: Apache-2.0
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/plasma.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

// Six particle-in-cell plasma cases on seeded plasmas at 32 particles per
// cell on a periodic power-of-two grid of N/32 cells: the whole-machine TSC
// field gather, CIC gather + relativistic Boris push, and Takizuka-Abe
// collisions, and the GPU CIC Esirkepov current deposition and multi-substep
// electromagnetic and electrostatic steps. Every case checks both sides on
// 100% of the outputs against a pure-double reference and races the fastest
// passing baseline among MPSGraph (L1, L0, executable L1/L0, all waited on a
// shared event), Accelerate (vDSP complex FFTs for the electrostatic Poisson
// solve, vForce for the collision transcendentals), and a 10-thread GCD
// implementation whose timed calls never allocate.

#define PVS_THREADS 10u
#define PVS_TRIAL_SAMPLES 3
#define PVS_TRIAL_WARM_NS 15000000ull
#define PVS_SPIN_TIMEOUT_NS 60000000000ull
#define PVS_MAX_CANDS 8
#define PVS_MAX_RAM (6ull << 30)
#define PVS_OVERHEAD (256ull << 20)
#define PVS_SEED 139ull
#define PVS_PPC 32u
#define PVS_MIN_N 2048u
#define PVS_MAX_S 64u
#define PVS_IO 5
#define PVS_VF_BATCH 1024
#define PVS_PI 3.14159265358979323846

typedef enum pvs_kind {
    PK_GATHER = 0,
    PK_PUSH = 1,
    PK_DEPOSIT = 2,
    PK_EM = 3,
    PK_ES = 4,
    PK_COLLIDE = 5,
} pvs_kind;

typedef enum pvs_cand {
    PC_GCD = 0,
    PC_VDSP = 1,
    PC_VFORCE = 2,
    PC_MPSG_L1 = 3,
    PC_MPSG_L0 = 4,
    PC_MPSG_EX_L1 = 5,
    PC_MPSG_EX_L0 = 6,
} pvs_cand;

static id<MTLDevice> g_pvs_dev;
static id<MTLCommandQueue> g_pvs_q;
static id<MTLSharedEvent> g_pvs_ev;
static uint64_t g_pvs_sig;

static bm_status pvs_open_metal(char *message, size_t message_size)
{
    if (g_pvs_dev != nil) return BM_OK;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        snprintf(message, message_size, "this machine has no Metal device");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (q == nil || ev == nil) {
        snprintf(message, message_size,
                 "Metal refused command queue or shared event");
        return BM_ERR_METAL;
    }
    g_pvs_dev = dev;
    g_pvs_q = q;
    g_pvs_ev = ev;
    return BM_OK;
}

static inline int is_mpsg(pvs_cand c)
{
    return c >= PC_MPSG_L1 && c <= PC_MPSG_EX_L0;
}

static inline int is_step(pvs_kind k) { return k == PK_EM || k == PK_ES; }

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

static inline double rng_sym(uint64_t *s) { return 2.0 * rng_u01(s) - 1.0; }

static double rng_normal(uint64_t *s)
{
    const double u1 = (double)((sm64(s) >> 11) + 1u) * 0x1.0p-53;
    const double u2 = rng_u01(s);
    return sqrt(-2.0 * log(u1)) * cos(2.0 * PVS_PI * u2);
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_pvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_pvs_sig;
    [mcb encodeSignalEvent:g_pvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_pvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > PVS_SPIN_TIMEOUT_NS) {
            [mcb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// Strict check over every element: finite, rel_l2 within tol_rel, and every
// |error| within tol_abs * max(1, max |ref|). len, when given, marks [n/3, 3]
// periodic positions, compared at the nearest periodic image.
static void check_f32(const float *got, const double *ref, size_t n,
                      const double *len, double tol_rel, double tol_abs,
                      int *pass, double *rel, double *mx)
{
    double e2 = 0.0, r2 = 0.0, ma = 0.0, mr = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double g = (double)got[i], r = ref[i];
        if (!isfinite(g) || !isfinite(r)) {
            *pass = 0;
            *rel = INFINITY;
            *mx = INFINITY;
            return;
        }
        double d = g - r;
        if (len != NULL) {
            const double L = len[i % 3u];
            d -= L * nearbyint(d / L);
        }
        d = fabs(d);
        e2 += d * d;
        r2 += r * r;
        if (d > ma) ma = d;
        if (fabs(r) > mr) mr = fabs(r);
    }
    *rel = sqrt(e2) / (sqrt(r2) + 1e-30);
    *mx = ma;
    *pass = (*rel <= tol_rel) && (ma <= tol_abs * (mr > 1.0 ? mr : 1.0));
}

#define PVS_PAR(...)                                                           \
    dispatch_apply(PVS_THREADS,                                                \
                   dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),   \
                   ^(size_t tid_) __VA_ARGS__)

#define PVS_APPLY(count, ...)                                                  \
    dispatch_apply((count),                                                    \
                   dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),   \
                   ^(size_t it_) __VA_ARGS__)

static inline uint64_t part_lo(uint64_t n, size_t t)
{
    return n * (uint64_t)t / PVS_THREADS;
}

// Grid geometry: doubles for the references, floats for the baselines.
typedef struct pgeo {
    int n[3];
    int32_t stride[3];
    double d[3], len[3];
    size_t cells;
} pgeo;

typedef struct fgeo {
    int32_t n[3], stride[3];
    float d[3], inv[3], len[3], ilen[3];
    size_t cells;
} fgeo;

static pgeo pgeo_of(const bm_plasma_grid *g)
{
    pgeo r;
    r.n[0] = (int)g->nx;
    r.n[1] = (int)g->ny;
    r.n[2] = (int)g->nz;
    r.d[0] = g->dx;
    r.d[1] = g->dy;
    r.d[2] = g->dz;
    r.stride[0] = 1;
    r.stride[1] = (int32_t)g->nx;
    r.stride[2] = (int32_t)(g->nx * g->ny);
    for (int a = 0; a < 3; a++) r.len[a] = r.n[a] * r.d[a];
    r.cells = (size_t)g->nx * g->ny * g->nz;
    return r;
}

static fgeo fgeo_of(const bm_plasma_grid *g)
{
    const pgeo p = pgeo_of(g);
    fgeo r;
    for (int a = 0; a < 3; a++) {
        r.n[a] = p.n[a];
        r.stride[a] = p.stride[a];
        r.d[a] = (float)p.d[a];
        r.inv[a] = (float)(1.0 / p.d[a]);
        r.len[a] = (float)p.len[a];
        r.ilen[a] = (float)(1.0 / p.len[a]);
    }
    r.cells = p.cells;
    return r;
}

// Staggers of Ex, Ey, Ez, Bx, By, Bz: 1 = half a cell along that axis.
static const int g_stag[6][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                                 {0, 1, 1}, {1, 0, 1}, {1, 1, 0}};

// ---------------------------------------------------------------------------
// Pure-double references
// ---------------------------------------------------------------------------

static int r_shape(double s, int tsc, double *w)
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

static inline int r_wrap(int i, int n) { return ((i % n) + n) % n; }

static inline size_t r_at(const pgeo *g, int i, int j, int k)
{
    return ((size_t)r_wrap(k, g->n[2]) * g->n[1] + (size_t)r_wrap(j, g->n[1])) *
               g->n[0] +
           (size_t)r_wrap(i, g->n[0]);
}

static double r_comp(const pgeo *g, const double *f, const double *x,
                     const int *h, int tsc)
{
    const int w = tsc ? 3 : 2;
    double wt[3][3];
    int b[3];
    for (int a = 0; a < 3; a++) {
        b[a] = r_shape(x[a] / g->d[a] - (h[a] ? 0.5 : 0.0), tsc, wt[a]);
    }
    double acc = 0.0;
    for (int k = 0; k < w; k++)
        for (int j = 0; j < w; j++)
            for (int i = 0; i < w; i++) {
                acc += wt[0][i] * wt[1][j] * wt[2][k] *
                       f[r_at(g, b[0] + i, b[1] + j, b[2] + k)];
            }
    return acc;
}

// E and B at x; b == NULL takes the uniform buni.
static void r_fields(const pgeo *g, const double *e, const double *b,
                     const double *buni, const double *x, int tsc, double *ep,
                     double *bp)
{
    for (int a = 0; a < 3; a++) {
        ep[a] = r_comp(g, e + (size_t)a * g->cells, x, g_stag[a], tsc);
        bp[a] = b != NULL
                    ? r_comp(g, b + (size_t)a * g->cells, x, g_stag[3 + a], tsc)
                    : buni[a];
    }
}

static void r_cross(const double *a, const double *b, double *o)
{
    o[0] = a[1] * b[2] - a[2] * b[1];
    o[1] = a[2] * b[0] - a[0] * b[2];
    o[2] = a[0] * b[1] - a[1] * b[0];
}

static double r_dot(const double *a, const double *b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// One Boris push with periodic wrap (c == 0: classical).
static void r_boris(double *x, double *u, const double *e, const double *b,
                    double q, double m, double dt, double c, const pgeo *g)
{
    const double h2 = q * dt / (2.0 * m);
    double um[3], t[3], s[3], w[3], c1[3], un[3];
    for (int a = 0; a < 3; a++) um[a] = u[a] + h2 * e[a];
    const double gm = c > 0.0 ? sqrt(1.0 + r_dot(um, um) / (c * c)) : 1.0;
    for (int a = 0; a < 3; a++) t[a] = h2 * b[a] / gm;
    const double sf = 2.0 / (1.0 + r_dot(t, t));
    for (int a = 0; a < 3; a++) s[a] = t[a] * sf;
    r_cross(um, t, c1);
    for (int a = 0; a < 3; a++) w[a] = um[a] + c1[a];
    r_cross(w, s, c1);
    for (int a = 0; a < 3; a++) un[a] = um[a] + c1[a] + h2 * e[a];
    const double gn = c > 0.0 ? sqrt(1.0 + r_dot(un, un) / (c * c)) : 1.0;
    for (int a = 0; a < 3; a++) {
        u[a] = un[a];
        const double L = g->len[a];
        double xn = x[a] + dt * un[a] / gn;
        xn -= L * floor(xn / L);
        if (!(xn >= 0.0 && xn < L)) xn = 0.0;
        x[a] = xn;
    }
}

// Charge density q/dV at x (rho == NULL skips) and the Esirkepov current of
// x0 -> x1 (j == NULL skips), both accumulated.
static void r_deposit(const pgeo *g, size_t n, const double *x0,
                      const double *x1, double q, double dt, int tsc,
                      double *rho, double *j)
{
    const size_t cells = g->cells;
    const double dv = g->d[0] * g->d[1] * g->d[2];
    const int w = tsc ? 3 : 2, E = tsc ? 4 : 3;
    const double qj[3] = {-q / (g->d[1] * g->d[2] * dt),
                          -q / (g->d[0] * g->d[2] * dt),
                          -q / (g->d[0] * g->d[1] * dt)};
    for (size_t p = 0u; p < n; p++) {
        double w1[3][3], s0[3][4], s1[3][4], ds[3][4], pc[3][4];
        int b1[3], b[3];
        for (int a = 0; a < 3; a++) {
            b1[a] = r_shape(x1[3u * p + a] / g->d[a], tsc, w1[a]);
        }
        if (rho != NULL) {
            for (int k = 0; k < w; k++)
                for (int jj = 0; jj < w; jj++)
                    for (int i = 0; i < w; i++) {
                        rho[r_at(g, b1[0] + i, b1[1] + jj, b1[2] + k)] +=
                            q / dv * w1[0][i] * w1[1][jj] * w1[2][k];
                    }
        }
        if (j == NULL) continue;
        for (int a = 0; a < 3; a++) {
            double w0[3];
            int b0 = r_shape(x0[3u * p + a] / g->d[a], tsc, w0);
            const double dl = x1[3u * p + a] - x0[3u * p + a];
            if (dl < -0.5 * g->len[a]) b0 -= g->n[a];
            if (dl > 0.5 * g->len[a]) b0 += g->n[a];
            b[a] = b0 < b1[a] ? b0 : b1[a];
            for (int t = 0; t < 4; t++) s0[a][t] = s1[a][t] = 0.0;
            for (int t = 0; t < w; t++) {
                s0[a][b0 - b[a] + t] = w0[t];
                s1[a][b1[a] - b[a] + t] = w1[a][t];
            }
            double acc = 0.0;
            for (int t = 0; t < E; t++) {
                ds[a][t] = s1[a][t] - s0[a][t];
                acc += ds[a][t];
                pc[a][t] = acc;
            }
        }
        for (int k = 0; k < E; k++)
            for (int jj = 0; jj < E; jj++)
                for (int i = 0; i < E; i++) {
                    const size_t c = r_at(g, b[0] + i, b[1] + jj, b[2] + k);
                    const double ayz =
                        s0[1][jj] * s0[2][k] +
                        0.5 * (ds[1][jj] * s0[2][k] + s0[1][jj] * ds[2][k]) +
                        ds[1][jj] * ds[2][k] / 3.0;
                    const double axz =
                        s0[0][i] * s0[2][k] +
                        0.5 * (ds[0][i] * s0[2][k] + s0[0][i] * ds[2][k]) +
                        ds[0][i] * ds[2][k] / 3.0;
                    const double axy =
                        s0[0][i] * s0[1][jj] +
                        0.5 * (ds[0][i] * s0[1][jj] + s0[0][i] * ds[1][jj]) +
                        ds[0][i] * ds[1][jj] / 3.0;
                    j[c] += qj[0] * pc[0][i] * ayz;
                    j[cells + c] += qj[1] * pc[1][jj] * axz;
                    j[2u * cells + c] += qj[2] * pc[2][k] * axy;
                }
    }
}

static void r_yee_b(const pgeo *g, const double *e, double *b, double h)
{
    const size_t cells = g->cells;
    const double *ex = e, *ey = e + cells, *ez = e + 2u * cells;
    for (int k = 0; k < g->n[2]; k++)
        for (int j = 0; j < g->n[1]; j++)
            for (int i = 0; i < g->n[0]; i++) {
                const size_t c = r_at(g, i, j, k);
                const double cx =
                    (ez[r_at(g, i, j + 1, k)] - ez[c]) / g->d[1] -
                    (ey[r_at(g, i, j, k + 1)] - ey[c]) / g->d[2];
                const double cy =
                    (ex[r_at(g, i, j, k + 1)] - ex[c]) / g->d[2] -
                    (ez[r_at(g, i + 1, j, k)] - ez[c]) / g->d[0];
                const double cz =
                    (ey[r_at(g, i + 1, j, k)] - ey[c]) / g->d[0] -
                    (ex[r_at(g, i, j + 1, k)] - ex[c]) / g->d[1];
                b[c] -= h * cx;
                b[cells + c] -= h * cy;
                b[2u * cells + c] -= h * cz;
            }
}

static void r_yee_e(const pgeo *g, double *e, const double *b,
                    const double *jc, double c2dt, double dte)
{
    const size_t cells = g->cells;
    const double *bx = b, *by = b + cells, *bz = b + 2u * cells;
    for (int k = 0; k < g->n[2]; k++)
        for (int j = 0; j < g->n[1]; j++)
            for (int i = 0; i < g->n[0]; i++) {
                const size_t c = r_at(g, i, j, k);
                const double cx =
                    (bz[c] - bz[r_at(g, i, j - 1, k)]) / g->d[1] -
                    (by[c] - by[r_at(g, i, j, k - 1)]) / g->d[2];
                const double cy =
                    (bx[c] - bx[r_at(g, i, j, k - 1)]) / g->d[2] -
                    (bz[c] - bz[r_at(g, i - 1, j, k)]) / g->d[0];
                const double cz =
                    (by[c] - by[r_at(g, i - 1, j, k)]) / g->d[0] -
                    (bx[c] - bx[r_at(g, i, j - 1, k)]) / g->d[1];
                e[c] += c2dt * cx - dte * jc[c];
                e[cells + c] += c2dt * cy - dte * jc[cells + c];
                e[2u * cells + c] += c2dt * cz - dte * jc[2u * cells + c];
            }
}

// Pushes every particle of x, u in place from the grids e and b (b == NULL:
// uniform buni), saving the old positions in xo when given.
static void r_push_all(const pgeo *g, size_t n, double *x, double *u,
                       double *xo, const double *e, const double *b,
                       const double *buni, int tsc, double q, double m,
                       double dt, double c)
{
    PVS_PAR({
        const uint64_t lo = part_lo(n, tid_), hi = part_lo(n, tid_ + 1u);
        for (uint64_t p = lo; p < hi; p++) {
            double ep[3], bp[3];
            if (xo != NULL) memcpy(xo + 3u * p, x + 3u * p, 3u * sizeof(double));
            r_fields(g, e, b, buni, x + 3u * p, tsc, ep, bp);
            r_boris(x + 3u * p, u + 3u * p, ep, bp, q, m, dt, c, g);
        }
    });
}

static void r_fft1(double *re, double *im, int n, size_t stride, int inv)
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
        const double ang = (inv ? 2.0 : -2.0) * PVS_PI / len;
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

static void r_fft3(const pgeo *g, double *re, double *im, int inv)
{
    const int nx = g->n[0], ny = g->n[1], nz = g->n[2];
    for (int k = 0; k < nz; k++)
        for (int j = 0; j < ny; j++) {
            const size_t o = ((size_t)k * ny + j) * nx;
            r_fft1(re + o, im + o, nx, 1u, inv);
        }
    for (int k = 0; k < nz; k++)
        for (int i = 0; i < nx; i++) {
            const size_t o = (size_t)k * ny * nx + i;
            r_fft1(re + o, im + o, ny, (size_t)nx, inv);
        }
    for (int j = 0; j < ny; j++)
        for (int i = 0; i < nx; i++) {
            const size_t o = (size_t)j * nx + i;
            r_fft1(re + o, im + o, nz, (size_t)nx * ny, inv);
        }
}

// 1 / (eps0 K^2) of the discrete periodic Laplacian at wavenumber index
// (i, j, k), 0 at k = 0.
static double green_at(const pgeo *g, int i, int j, int k, double eps0)
{
    const int kk[3] = {i, j, k};
    double k2 = 0.0;
    for (int a = 0; a < 3; a++) {
        const double s = 2.0 * sin(PVS_PI * kk[a] / g->n[a]) / g->d[a];
        k2 += s * s;
    }
    return k2 > 0.0 ? 1.0 / (eps0 * k2) : 0.0;
}

static void r_poisson(const pgeo *g, const double *rho, double eps0,
                      double *phi, double *re, double *im)
{
    const size_t cells = g->cells;
    memcpy(re, rho, cells * sizeof(double));
    memset(im, 0, cells * sizeof(double));
    r_fft3(g, re, im, 0);
    for (int k = 0; k < g->n[2]; k++)
        for (int j = 0; j < g->n[1]; j++)
            for (int i = 0; i < g->n[0]; i++) {
                const size_t c = r_at(g, i, j, k);
                const double sc = green_at(g, i, j, k, eps0);
                re[c] *= sc;
                im[c] *= sc;
            }
    r_fft3(g, re, im, 1);
    for (size_t c = 0u; c < cells; c++) phi[c] = re[c] / (double)cells;
}

static void r_grad(const pgeo *g, const double *phi, double *e)
{
    const size_t cells = g->cells;
    for (int k = 0; k < g->n[2]; k++)
        for (int j = 0; j < g->n[1]; j++)
            for (int i = 0; i < g->n[0]; i++) {
                const size_t c = r_at(g, i, j, k);
                e[c] = (phi[c] - phi[r_at(g, i + 1, j, k)]) / g->d[0];
                e[cells + c] = (phi[c] - phi[r_at(g, i, j + 1, k)]) / g->d[1];
                e[2u * cells + c] =
                    (phi[c] - phi[r_at(g, i, j, k + 1)]) / g->d[2];
            }
}

// Philox-4x32-10 and the Takizuka-Abe pairing the engine documents.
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

// The coprime stride and offset of a cell's pairing permutation.
static void pair_perm(uint32_t c, uint32_t cnt, uint32_t step,
                      const uint32_t *key, uint32_t *a, uint32_t *b)
{
    uint32_t r[4];
    const uint32_t pc[4] = {c, 0xFFFFFFFFu, step, 0u};
    philox(pc, key, r);
    uint32_t s = 1u + r[0] % (cnt - 1u);
    while (gcd32(s, cnt) != 1u) s = s + 1u == cnt ? 1u : s + 1u;
    *a = s;
    *b = r[1] % cnt;
}

static inline uint32_t rank_of(uint32_t a, uint32_t b, uint32_t k,
                               uint32_t cnt)
{
    return (uint32_t)(((uint64_t)a * k + b) % cnt);
}

static void r_pair(double *a, double *b, double vs, const uint32_t *r)
{
    const double gx = a[0] - b[0], gy = a[1] - b[1], gz = a[2] - b[2];
    const double g = sqrt(gx * gx + gy * gy + gz * gz);
    if (!(g > 0.0)) return;
    double var = vs / (g * g * g);
    if (!(var <= 1e30)) var = 1e30;
    const double u1 = (double)((r[0] >> 8) + 1u) * 0x1.0p-24;
    const double u2 = (double)(r[1] >> 8) * 0x1.0p-24;
    const double u3 = (double)(r[2] >> 8) * 0x1.0p-24;
    const double z = sqrt(-2.0 * log(u1)) * cos(2.0 * PVS_PI * u2);
    const double dl = z * sqrt(var), d2 = dl * dl;
    const double st = 2.0 * dl / (1.0 + d2), omc = 2.0 * d2 / (1.0 + d2);
    const double sc = st * cos(2.0 * PVS_PI * u3);
    const double ss = st * sin(2.0 * PVS_PI * u3);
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

// The engine's cell binning, in float.
static inline uint32_t cell_of(const fgeo *g, const float *x)
{
    uint32_t c[3];
    for (int a = 0; a < 3; a++) {
        int i = (int)floorf(x[a] * g->inv[a]);
        if (i >= g->n[a]) i = g->n[a] - 1;
        if (i < 0) i = 0;
        c[a] = (uint32_t)i;
    }
    return (c[2] * (uint32_t)g->n[1] + c[1]) * (uint32_t)g->n[0] + c[0];
}

// Takizuka-Abe constants: variance = k0 N lnL / |g|^3 and the Debye
// logarithm lnL = c0 + 1.5 ln<|du|^2> - 0.5 ln N, floored at 2.
static void col_consts(const bm_plasma_collide_params *p, double *k0,
                       double *c0)
{
    const bm_plasma_grid *g = &p->grid;
    const double dv = (double)g->dx * g->dy * g->dz;
    const double q = fabs((double)p->q), m = p->m, e0 = p->eps0;
    *k0 = q * q * q * q * p->weight * p->dt /
          (2.0 * PVS_PI * e0 * e0 * m * m * dv);
    *c0 = log(12.0 * PVS_PI) + 1.5 * log(e0) + 1.5 * log(m / 3.0) -
          3.0 * log(q) - 0.5 * log((double)p->weight / dv);
}

static void r_collide(const bm_plasma_collide_params *p, uint32_t n,
                      const float *x, double *u)
{
    const fgeo g = fgeo_of(&p->grid);
    double k0, c0;
    col_consts(p, &k0, &c0);
    const uint32_t key[2] = {(uint32_t)p->seed, (uint32_t)(p->seed >> 32)};
    uint32_t h = 0u;
    while (h < n) {
        const uint32_t c = cell_of(&g, x + 3u * h);
        uint32_t e = h + 1u;
        while (e < n && cell_of(&g, x + 3u * e) == c) e++;
        const uint32_t cnt = e - h;
        double *uc = u + 3u * h;
        if (cnt >= 2u) {
            double ln = p->coulomb_log;
            if (ln <= 0.0) {
                double mean[3] = {0.0, 0.0, 0.0}, s = 0.0;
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
            uint32_t pa, pb, r[4], pair = 0u, rank = 0u;
            pair_perm(c, cnt, p->step, key, &pa, &pb);
            if (cnt & 1u) {
                static const uint32_t tri[3][2] = {{0, 1}, {1, 2}, {2, 0}};
                for (int t = 0; t < 3; t++) {
                    const uint32_t ctr[4] = {c, pair, p->step, 0u};
                    philox(ctr, key, r);
                    r_pair(uc + 3u * rank_of(pa, pb, tri[t][0], cnt),
                           uc + 3u * rank_of(pa, pb, tri[t][1], cnt),
                           0.5 * vs, r);
                    pair++;
                }
                rank = 3u;
            }
            for (; rank + 1u < cnt; rank += 2u) {
                const uint32_t ctr[4] = {c, pair, p->step, 0u};
                philox(ctr, key, r);
                r_pair(uc + 3u * rank_of(pa, pb, rank, cnt),
                       uc + 3u * rank_of(pa, pb, rank + 1u, cnt), vs, r);
                pair++;
            }
        }
        h = e;
    }
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

typedef struct pvs_bundle {
    MPSGraph *g;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
    NSArray<MPSGraphTensor *> *feeds;
    NSArray<MPSGraphTensor *> *targets;
} pvs_bundle;

typedef struct pvs_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *l1_in, *l1_out, *l0_in, *l0_out;
} pvs_args;

// One thread's batch of collision pairs for vForce.
typedef struct vf_batch {
    int n;
    uint32_t ia[PVS_VF_BATCH], ib[PVS_VF_BATCH];
    float vs[PVS_VF_BATCH], gx[PVS_VF_BATCH], gy[PVS_VF_BATCH],
        gz[PVS_VF_BATCH], g2[PVS_VF_BATCH], g[PVS_VF_BATCH],
        var[PVS_VF_BATCH], sv[PVS_VF_BATCH], u1[PVS_VF_BATCH],
        lu[PVS_VF_BATCH], rr[PVS_VF_BATCH], a2[PVS_VF_BATCH],
        s2[PVS_VF_BATCH], c2[PVS_VF_BATCH], a3[PVS_VF_BATCH],
        s3[PVS_VF_BATCH], c3[PVS_VF_BATCH], gp2[PVS_VF_BATCH],
        gp[PVS_VF_BATCH];
} vf_batch;

typedef struct pvs_state {
    pvs_kind kind;
    pvs_cand base_cand;
    uint32_t N, S;
    size_t cells;
    bm_plasma_grid grid;
    pgeo pg;
    fgeo fg;
    bm_plasma_gather_params gp;
    bm_plasma_push_params pp;
    bm_plasma_deposit_params dp;
    bm_plasma_em_params ep;
    bm_plasma_es_params sp;
    bm_plasma_collide_params cp;
    float col_k0, col_c0;
    bm_gpu_plasma *eng;
    uint32_t n_in, n_out;
    size_t in_len[PVS_IO];
    size_t out_len[PVS_IO];
    int out_pos[PVS_IO];
    // Ours: shared buffers; a step updates o_in in place.
    id<MTLBuffer> o_in[PVS_IO];
    id<MTLBuffer> o_out[PVS_IO];
    // The CPU baselines' own copies, a step's initial state, and the copy a
    // step's check reads.
    float *b_in[PVS_IO];
    float *b_out[PVS_IO];
    float *init[PVS_IO];
    float *chk[PVS_IO];
    // Baseline scratch: per-thread private grids, a step's old positions,
    // the complex FFT planes and Green's function, and the vForce batches.
    float *priv;
    size_t priv_len;
    float *xo;
    float *fre, *fim, *green;
    FFTSetup fft;
    int lg[3];
    vf_batch *vf;
    // MPSGraph: a step reads the state set m_in and writes m_alt in even
    // substeps, and the other way in odd ones; par is the set holding it.
    int has_mpsg;
    uint32_t par;
    id<MTLBuffer> m_in[PVS_IO];
    id<MTLBuffer> m_alt[PVS_IO];
    id<MTLBuffer> m_out[PVS_IO];
    pvs_bundle bun;
    pvs_args args[2];
} pvs_state;

// ---------------------------------------------------------------------------
// 10-thread GCD baselines (float)
// ---------------------------------------------------------------------------

// Weights and strided, wrapped indices of one axis (positions in [0, L]).
static inline void f_axis(const fgeo *g, int a, float x, int stag, int tsc,
                          float *w, int32_t *ix)
{
    const float s = x * g->inv[a] - (stag ? 0.5f : 0.0f);
    int32_t b;
    if (tsc) {
        const float r = floorf(s + 0.5f), f = s - r;
        w[0] = 0.5f * (0.5f - f) * (0.5f - f);
        w[1] = 0.75f - f * f;
        w[2] = 0.5f * (0.5f + f) * (0.5f + f);
        b = (int32_t)r - 1;
    } else {
        const float fl = floorf(s), f = s - fl;
        w[0] = 1.0f - f;
        w[1] = f;
        b = (int32_t)fl;
    }
    const int32_t n = g->n[a];
    for (int k = 0; k < (tsc ? 3 : 2); k++) {
        int32_t i = b + k;
        i += i < 0 ? n : 0;
        i -= i >= n ? n : 0;
        ix[k] = i * g->stride[a];
    }
}

static inline float f_comp3(const float *f, const float *wx, const float *wy,
                            const float *wz, const int32_t *ix,
                            const int32_t *iy, const int32_t *iz)
{
    float acc = 0.0f;
    for (int k = 0; k < 3; k++) {
        const float *fk = f + iz[k];
        float ak = 0.0f;
        for (int j = 0; j < 3; j++) {
            const float *fj = fk + iy[j];
            ak += wy[j] * (wx[0] * fj[ix[0]] + wx[1] * fj[ix[1]] +
                           wx[2] * fj[ix[2]]);
        }
        acc += wz[k] * ak;
    }
    return acc;
}

static inline float f_comp2(const float *f, const float *wx, const float *wy,
                            const float *wz, const int32_t *ix,
                            const int32_t *iy, const int32_t *iz)
{
    float acc = 0.0f;
    for (int k = 0; k < 2; k++) {
        const float *fk = f + iz[k];
        const float a0 = wx[0] * fk[iy[0] + ix[0]] + wx[1] * fk[iy[0] + ix[1]];
        const float a1 = wx[0] * fk[iy[1] + ix[0]] + wx[1] * fk[iy[1] + ix[1]];
        acc += wz[k] * (wy[0] * a0 + wy[1] * a1);
    }
    return acc;
}

// The six staggered components at x: TSC or CIC; b == NULL takes buni.
static inline void f_fields(const fgeo *g, const float *e, const float *b,
                            const float *buni, const float *x, int tsc,
                            float *ep, float *bp)
{
    float w[3][2][3];
    int32_t ix[3][2][3];
    for (int a = 0; a < 3; a++) {
        f_axis(g, a, x[a], 0, tsc, w[a][0], ix[a][0]);
        f_axis(g, a, x[a], 1, tsc, w[a][1], ix[a][1]);
    }
    for (int c = 0; c < 6; c++) {
        const float *f =
            c < 3 ? e + (size_t)c * g->cells
                  : (b != NULL ? b + (size_t)(c - 3) * g->cells : NULL);
        float v;
        if (f == NULL) {
            v = buni[c - 3];
        } else {
            const int *h = g_stag[c];
            v = tsc ? f_comp3(f, w[0][h[0]], w[1][h[1]], w[2][h[2]],
                              ix[0][h[0]], ix[1][h[1]], ix[2][h[2]])
                    : f_comp2(f, w[0][h[0]], w[1][h[1]], w[2][h[2]],
                              ix[0][h[0]], ix[1][h[1]], ix[2][h[2]]);
        }
        if (c < 3) {
            ep[c] = v;
        } else {
            bp[c - 3] = v;
        }
    }
}

// One Boris push with periodic wrap (ic2 = 1 / c^2, 0: classical).
static inline void f_boris(const fgeo *g, float *x, float *u, const float *e,
                           const float *b, float h2, float dt, float ic2)
{
    float um[3], t[3], w[3], un[3];
    for (int a = 0; a < 3; a++) um[a] = u[a] + h2 * e[a];
    const float gm =
        ic2 > 0.0f
            ? sqrtf(1.0f + (um[0] * um[0] + um[1] * um[1] + um[2] * um[2]) *
                               ic2)
            : 1.0f;
    const float ig = h2 / gm;
    for (int a = 0; a < 3; a++) t[a] = b[a] * ig;
    const float sf = 2.0f / (1.0f + t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
    w[0] = um[0] + um[1] * t[2] - um[2] * t[1];
    w[1] = um[1] + um[2] * t[0] - um[0] * t[2];
    w[2] = um[2] + um[0] * t[1] - um[1] * t[0];
    un[0] = um[0] + sf * (w[1] * t[2] - w[2] * t[1]) + h2 * e[0];
    un[1] = um[1] + sf * (w[2] * t[0] - w[0] * t[2]) + h2 * e[1];
    un[2] = um[2] + sf * (w[0] * t[1] - w[1] * t[0]) + h2 * e[2];
    const float gn =
        ic2 > 0.0f
            ? sqrtf(1.0f + (un[0] * un[0] + un[1] * un[1] + un[2] * un[2]) *
                               ic2)
            : 1.0f;
    const float dg = dt / gn;
    for (int a = 0; a < 3; a++) {
        float xn = x[a] + dg * un[a];
        xn -= g->len[a] * floorf(xn * g->ilen[a]);
        if (!(xn >= 0.0f && xn < g->len[a])) xn = 0.0f;
        x[a] = xn;
        u[a] = un[a];
    }
}

static void gcd_gather(const pvs_state *st, const float *x, const float *e,
                       const float *b, float *ep, float *bp)
{
    const fgeo *g = &st->fg;
    const uint64_t n = st->N;
    PVS_PAR({
        const uint64_t lo = part_lo(n, tid_), hi = part_lo(n, tid_ + 1u);
        for (uint64_t p = lo; p < hi; p++) {
            f_fields(g, e, b, NULL, x + 3u * p, 1, ep + 3u * p, bp + 3u * p);
        }
    });
}

static void gcd_push(const pvs_state *st, const float *x, const float *u,
                     const float *e, const float *b, float *xo, float *uo)
{
    const fgeo *g = &st->fg;
    const uint64_t n = st->N;
    const float h2 = st->pp.q * st->pp.dt / (2.0f * st->pp.m);
    const float dt = st->pp.dt;
    const float ic2 = st->pp.c > 0.0f ? 1.0f / (st->pp.c * st->pp.c) : 0.0f;
    PVS_PAR({
        const uint64_t lo = part_lo(n, tid_), hi = part_lo(n, tid_ + 1u);
        for (uint64_t p = lo; p < hi; p++) {
            float ep[3], bp[3], xp[3], up[3];
            memcpy(xp, x + 3u * p, sizeof xp);
            memcpy(up, u + 3u * p, sizeof up);
            f_fields(g, e, b, NULL, xp, 0, ep, bp);
            f_boris(g, xp, up, ep, bp, h2, dt, ic2);
            memcpy(xo + 3u * p, xp, sizeof xp);
            memcpy(uo + 3u * p, up, sizeof up);
        }
    });
}

// The CIC Esirkepov current of one particle into a private [3, cells] grid.
static inline void dep_cic(const fgeo *g, const float *x0, const float *x1,
                           const float *qj, float *pj)
{
    float s0[3][3], ds[3][3], pc[3][3];
    int32_t ix[3][3];
    const float third = 1.0f / 3.0f;
    for (int a = 0; a < 3; a++) {
        const float t0 = x0[a] * g->inv[a], t1 = x1[a] * g->inv[a];
        const float f0 = floorf(t0), f1 = floorf(t1);
        int32_t b0 = (int32_t)f0;
        const int32_t b1 = (int32_t)f1;
        const float dl = x1[a] - x0[a];
        if (dl < -0.5f * g->len[a]) b0 -= g->n[a];
        if (dl > 0.5f * g->len[a]) b0 += g->n[a];
        const int32_t b = b0 < b1 ? b0 : b1;
        const uint32_t o0 = (uint32_t)(b0 - b), o1 = (uint32_t)(b1 - b);
        if (o0 > 1u || o1 > 1u) return;
        float a0[3] = {0.0f, 0.0f, 0.0f}, a1[3] = {0.0f, 0.0f, 0.0f};
        a0[o0] = 1.0f - (t0 - f0);
        a0[o0 + 1u] = t0 - f0;
        a1[o1] = 1.0f - (t1 - f1);
        a1[o1 + 1u] = t1 - f1;
        float acc = 0.0f;
        for (int t = 0; t < 3; t++) {
            s0[a][t] = a0[t];
            ds[a][t] = a1[t] - a0[t];
            acc += ds[a][t];
            pc[a][t] = acc;
            int32_t i = b + t;
            i += i < 0 ? g->n[a] : 0;
            i -= i >= g->n[a] ? g->n[a] : 0;
            ix[a][t] = i * g->stride[a];
        }
    }
    const size_t cells = g->cells;
    for (int k = 0; k < 3; k++)
        for (int jj = 0; jj < 3; jj++) {
            const float ayz = s0[1][jj] * s0[2][k] +
                              0.5f * (ds[1][jj] * s0[2][k] +
                                      s0[1][jj] * ds[2][k]) +
                              ds[1][jj] * ds[2][k] * third;
            const int32_t row = ix[2][k] + ix[1][jj];
            for (int i = 0; i < 3; i++) {
                const float axz = s0[0][i] * s0[2][k] +
                                  0.5f * (ds[0][i] * s0[2][k] +
                                          s0[0][i] * ds[2][k]) +
                                  ds[0][i] * ds[2][k] * third;
                const float axy = s0[0][i] * s0[1][jj] +
                                  0.5f * (ds[0][i] * s0[1][jj] +
                                          s0[0][i] * ds[1][jj]) +
                                  ds[0][i] * ds[1][jj] * third;
                const size_t c = (size_t)(row + ix[0][i]);
                pj[c] += qj[0] * pc[0][i] * ayz;
                pj[cells + c] += qj[1] * pc[1][jj] * axz;
                pj[2u * cells + c] += qj[2] * pc[2][k] * axy;
            }
        }
}

// Sums the per-thread private grids of len floats into out.
static void gcd_reduce(const pvs_state *st, size_t len, float *out)
{
    const float *priv = st->priv;
    PVS_PAR({
        const uint64_t lo = part_lo(len, tid_), hi = part_lo(len, tid_ + 1u);
        for (uint64_t i = lo; i < hi; i++) {
            float s = 0.0f;
            for (size_t t = 0u; t < PVS_THREADS; t++) s += priv[t * len + i];
            out[i] = s;
        }
    });
}

static void gcd_deposit_j(const pvs_state *st, const float *x0,
                          const float *x1, float *j, float q, float dt)
{
    const fgeo *g = &st->fg;
    const uint64_t n = st->N;
    const size_t len = 3u * g->cells;
    float *priv = st->priv;
    const float qja[3] = {-q / (g->d[1] * g->d[2] * dt),
                          -q / (g->d[0] * g->d[2] * dt),
                          -q / (g->d[0] * g->d[1] * dt)};
    const float *qj = qja;
    PVS_PAR({
        float *pj = priv + tid_ * len;
        memset(pj, 0, len * sizeof(float));
        const uint64_t lo = part_lo(n, tid_), hi = part_lo(n, tid_ + 1u);
        for (uint64_t p = lo; p < hi; p++) {
            dep_cic(g, x0 + 3u * p, x1 + 3u * p, qj, pj);
        }
    });
    gcd_reduce(st, len, j);
}

static void gcd_rho(const pvs_state *st, const float *x, float *rho, float q)
{
    const fgeo *g = &st->fg;
    const uint64_t n = st->N;
    const size_t len = g->cells;
    float *priv = st->priv;
    const float qr = q / (g->d[0] * g->d[1] * g->d[2]);
    PVS_PAR({
        float *pr = priv + tid_ * len;
        memset(pr, 0, len * sizeof(float));
        const uint64_t lo = part_lo(n, tid_), hi = part_lo(n, tid_ + 1u);
        for (uint64_t p = lo; p < hi; p++) {
            float w[3][3];
            int32_t ix[3][3];
            for (int a = 0; a < 3; a++) {
                f_axis(g, a, x[3u * p + a], 0, 0, w[a], ix[a]);
            }
            for (int k = 0; k < 2; k++)
                for (int jj = 0; jj < 2; jj++) {
                    const float wjk = qr * w[1][jj] * w[2][k];
                    float *row = pr + ix[2][k] + ix[1][jj];
                    row[ix[0][0]] += w[0][0] * wjk;
                    row[ix[0][1]] += w[0][1] * wjk;
                }
        }
    });
    gcd_reduce(st, len, rho);
}

static inline int32_t wrap_i(int32_t i, int32_t n)
{
    return i < 0 ? i + n : (i >= n ? i - n : i);
}

static void gcd_yee_b(const fgeo *g, const float *e, float *b, float h)
{
    const int32_t nx = g->n[0], ny = g->n[1], nz = g->n[2];
    const size_t cells = g->cells;
    const float ix = g->inv[0], iy = g->inv[1], iz = g->inv[2];
    PVS_APPLY((size_t)nz, {
        const int32_t k = (int32_t)it_, k1 = wrap_i(k + 1, nz);
        const float *ex = e, *ey = e + cells, *ez = e + 2u * cells;
        for (int32_t j = 0; j < ny; j++) {
            const int32_t j1 = wrap_i(j + 1, ny);
            for (int32_t i = 0; i < nx; i++) {
                const int32_t i1 = wrap_i(i + 1, nx);
                const size_t c = ((size_t)k * ny + j) * nx + i;
                const size_t cxp = ((size_t)k * ny + j) * nx + i1;
                const size_t cyp = ((size_t)k * ny + j1) * nx + i;
                const size_t czp = ((size_t)k1 * ny + j) * nx + i;
                const float cx = (ez[cyp] - ez[c]) * iy - (ey[czp] - ey[c]) * iz;
                const float cy = (ex[czp] - ex[c]) * iz - (ez[cxp] - ez[c]) * ix;
                const float cz = (ey[cxp] - ey[c]) * ix - (ex[cyp] - ex[c]) * iy;
                b[c] -= h * cx;
                b[cells + c] -= h * cy;
                b[2u * cells + c] -= h * cz;
            }
        }
    });
}

static void gcd_yee_e(const fgeo *g, float *e, const float *b, const float *jc,
                      float c2dt, float dte)
{
    const int32_t nx = g->n[0], ny = g->n[1], nz = g->n[2];
    const size_t cells = g->cells;
    const float ix = g->inv[0], iy = g->inv[1], iz = g->inv[2];
    PVS_APPLY((size_t)nz, {
        const int32_t k = (int32_t)it_, k1 = wrap_i(k - 1, nz);
        const float *bx = b, *by = b + cells, *bz = b + 2u * cells;
        for (int32_t j = 0; j < ny; j++) {
            const int32_t j1 = wrap_i(j - 1, ny);
            for (int32_t i = 0; i < nx; i++) {
                const int32_t i1 = wrap_i(i - 1, nx);
                const size_t c = ((size_t)k * ny + j) * nx + i;
                const size_t cxm = ((size_t)k * ny + j) * nx + i1;
                const size_t cym = ((size_t)k * ny + j1) * nx + i;
                const size_t czm = ((size_t)k1 * ny + j) * nx + i;
                const float cx = (bz[c] - bz[cym]) * iy - (by[c] - by[czm]) * iz;
                const float cy = (bx[c] - bx[czm]) * iz - (bz[c] - bz[cxm]) * ix;
                const float cz = (by[c] - by[cxm]) * ix - (bx[c] - bx[cym]) * iy;
                e[c] += c2dt * cx - dte * jc[c];
                e[cells + c] += c2dt * cy - dte * jc[cells + c];
                e[2u * cells + c] += c2dt * cz - dte * jc[2u * cells + c];
            }
        }
    });
}

static void gcd_em_step(pvs_state *st)
{
    const fgeo *g = &st->fg;
    const bm_plasma_em_params *p = &st->ep;
    float *x = st->b_in[0], *u = st->b_in[1], *e = st->b_in[2];
    float *b = st->b_in[3], *j = st->b_in[4], *xo = st->xo;
    const uint64_t n = st->N;
    const float h2 = p->q * p->dt / (2.0f * p->m), dt = p->dt;
    const float ic2 = 1.0f / (p->c * p->c);
    for (uint32_t s = 0u; s < p->n_substeps; s++) {
        PVS_PAR({
            const uint64_t lo = part_lo(n, tid_), hi = part_lo(n, tid_ + 1u);
            for (uint64_t q = lo; q < hi; q++) {
                float ep[3], bp[3];
                memcpy(xo + 3u * q, x + 3u * q, 3u * sizeof(float));
                f_fields(g, e, b, NULL, x + 3u * q, 0, ep, bp);
                f_boris(g, x + 3u * q, u + 3u * q, ep, bp, h2, dt, ic2);
            }
        });
        gcd_deposit_j(st, xo, x, j, p->q, p->dt);
        gcd_yee_b(g, e, b, 0.5f * p->dt);
        gcd_yee_e(g, e, b, j, p->c * p->c * p->dt, p->dt / p->eps0);
        gcd_yee_b(g, e, b, 0.5f * p->dt);
    }
}

// Complex 3D FFT of (fre, fim) through vDSP lines on every thread.
static void vdsp_fft3(const pvs_state *st, FFTDirection dir)
{
    const int32_t nx = st->fg.n[0], ny = st->fg.n[1], nz = st->fg.n[2];
    float *re = st->fre, *im = st->fim;
    FFTSetup fs = st->fft;
    const int lx = st->lg[0], ly = st->lg[1], lz = st->lg[2];
    const uint64_t xl = (uint64_t)ny * nz, yl = (uint64_t)nx * nz;
    const uint64_t zl = (uint64_t)nx * ny;
    PVS_PAR({
        for (uint64_t l = part_lo(xl, tid_); l < part_lo(xl, tid_ + 1u); l++) {
            DSPSplitComplex sc = {re + l * nx, im + l * nx};
            vDSP_fft_zip(fs, &sc, 1, (vDSP_Length)lx, dir);
        }
    });
    PVS_PAR({
        for (uint64_t l = part_lo(yl, tid_); l < part_lo(yl, tid_ + 1u); l++) {
            const uint64_t k = l / (uint64_t)nx, i = l % (uint64_t)nx;
            const size_t o = (size_t)(k * (uint64_t)nx * ny + i);
            DSPSplitComplex sc = {re + o, im + o};
            vDSP_fft_zip(fs, &sc, (vDSP_Stride)nx, (vDSP_Length)ly, dir);
        }
    });
    PVS_PAR({
        for (uint64_t l = part_lo(zl, tid_); l < part_lo(zl, tid_ + 1u); l++) {
            DSPSplitComplex sc = {re + l, im + l};
            vDSP_fft_zip(fs, &sc, (vDSP_Stride)zl, (vDSP_Length)lz, dir);
        }
    });
}

static void gcd_es_step(pvs_state *st)
{
    const fgeo *g = &st->fg;
    const bm_plasma_es_params *p = &st->sp;
    float *x = st->b_in[0], *u = st->b_in[1], *rho = st->b_in[2];
    float *phi = st->b_in[3], *e = st->b_in[4];
    float *re = st->fre, *im = st->fim;
    const float *green = st->green;
    const size_t cells = g->cells;
    const uint64_t n = st->N;
    const float h2 = p->q * p->dt / (2.0f * p->m), dt = p->dt;
    const float ic2 = p->c > 0.0f ? 1.0f / (p->c * p->c) : 0.0f;
    const float *bu = p->b_ext;
    const float icells = (float)(1.0 / (double)cells);
    const int32_t nx = g->n[0], ny = g->n[1], nz = g->n[2];
    const float ix = g->inv[0], iy = g->inv[1], iz = g->inv[2];
    for (uint32_t s = 0u; s < p->n_substeps; s++) {
        gcd_rho(st, x, rho, p->q);
        PVS_PAR({
            const uint64_t lo = part_lo(cells, tid_);
            const uint64_t hi = part_lo(cells, tid_ + 1u);
            memcpy(re + lo, rho + lo, (hi - lo) * sizeof(float));
            memset(im + lo, 0, (hi - lo) * sizeof(float));
        });
        vdsp_fft3(st, kFFTDirection_Forward);
        PVS_PAR({
            const uint64_t lo = part_lo(cells, tid_);
            const uint64_t hi = part_lo(cells, tid_ + 1u);
            for (uint64_t c = lo; c < hi; c++) {
                re[c] *= green[c];
                im[c] *= green[c];
            }
        });
        vdsp_fft3(st, kFFTDirection_Inverse);
        PVS_PAR({
            const uint64_t lo = part_lo(cells, tid_);
            const uint64_t hi = part_lo(cells, tid_ + 1u);
            for (uint64_t c = lo; c < hi; c++) phi[c] = re[c] * icells;
        });
        PVS_APPLY((size_t)nz, {
            const int32_t k = (int32_t)it_, k1 = wrap_i(k + 1, nz);
            for (int32_t j = 0; j < ny; j++) {
                const int32_t j1 = wrap_i(j + 1, ny);
                for (int32_t i = 0; i < nx; i++) {
                    const int32_t i1 = wrap_i(i + 1, nx);
                    const size_t c = ((size_t)k * ny + j) * nx + i;
                    e[c] = (phi[c] - phi[((size_t)k * ny + j) * nx + i1]) * ix;
                    e[cells + c] =
                        (phi[c] - phi[((size_t)k * ny + j1) * nx + i]) * iy;
                    e[2u * cells + c] =
                        (phi[c] - phi[((size_t)k1 * ny + j) * nx + i]) * iz;
                }
            }
        });
        PVS_PAR({
            const uint64_t lo = part_lo(n, tid_), hi = part_lo(n, tid_ + 1u);
            for (uint64_t q = lo; q < hi; q++) {
                float ep[3], bp[3];
                f_fields(g, e, NULL, bu, x + 3u * q, 0, ep, bp);
                f_boris(g, x + 3u * q, u + 3u * q, ep, bp, h2, dt, ic2);
            }
        });
    }
}

// One Takizuka-Abe pair in float (the scalar path).
static inline void f_pair(float *a, float *b, float vs, const uint32_t *r)
{
    const float gx = a[0] - b[0], gy = a[1] - b[1], gz = a[2] - b[2];
    const float g = sqrtf(gx * gx + gy * gy + gz * gz);
    if (!(g > 0.0f)) return;
    float var = vs / (g * g * g);
    if (!(var <= 1e30f)) var = 1e30f;
    const float u1 = (float)((r[0] >> 8) + 1u) * 0x1.0p-24f;
    const float u2 = (float)(r[1] >> 8) * 0x1.0p-24f;
    const float u3 = (float)(r[2] >> 8) * 0x1.0p-24f;
    const float tp = 2.0f * (float)PVS_PI;
    const float z = sqrtf(-2.0f * logf(u1)) * cosf(tp * u2);
    const float dl = z * sqrtf(var), d2 = dl * dl;
    const float sn = 2.0f * dl / (1.0f + d2), omc = 2.0f * d2 / (1.0f + d2);
    const float sc = sn * cosf(tp * u3), ss = sn * sinf(tp * u3);
    const float gp = sqrtf(gx * gx + gy * gy);
    float dg[3];
    if (gp > 0.0f) {
        dg[0] = gx * gz / gp * sc - gy * g / gp * ss - gx * omc;
        dg[1] = gy * gz / gp * sc + gx * g / gp * ss - gy * omc;
        dg[2] = -gp * sc - gz * omc;
    } else {
        dg[0] = g * sc;
        dg[1] = g * ss;
        dg[2] = -g * omc;
    }
    for (int k = 0; k < 3; k++) {
        a[k] += 0.5f * dg[k];
        b[k] -= 0.5f * dg[k];
    }
}

// The vForce path's transcendentals over a batch, then the updates.
static void vf_flush(vf_batch *v, float *uo)
{
    const int n = v->n;
    if (n == 0) return;
    vvsqrtf(v->g, v->g2, &n);
    for (int i = 0; i < n; i++) {
        const float g = v->g[i];
        float var = g > 0.0f ? v->vs[i] / (g * g * g) : 0.0f;
        if (!(var <= 1e30f)) var = 1e30f;
        v->var[i] = var;
        v->gp2[i] = v->gx[i] * v->gx[i] + v->gy[i] * v->gy[i];
    }
    vvlogf(v->lu, v->u1, &n);
    for (int i = 0; i < n; i++) v->lu[i] *= -2.0f;
    vvsqrtf(v->rr, v->lu, &n);
    vvsqrtf(v->sv, v->var, &n);
    vvsqrtf(v->gp, v->gp2, &n);
    vvsincosf(v->s2, v->c2, v->a2, &n);
    vvsincosf(v->s3, v->c3, v->a3, &n);
    for (int i = 0; i < n; i++) {
        const float g = v->g[i];
        if (!(g > 0.0f)) continue;
        const float gx = v->gx[i], gy = v->gy[i], gz = v->gz[i];
        const float dl = v->rr[i] * v->c2[i] * v->sv[i], d2 = dl * dl;
        const float sn = 2.0f * dl / (1.0f + d2), omc = 2.0f * d2 / (1.0f + d2);
        const float sc = sn * v->c3[i], ss = sn * v->s3[i];
        const float gp = v->gp[i];
        float dg[3];
        if (gp > 0.0f) {
            dg[0] = gx * gz / gp * sc - gy * g / gp * ss - gx * omc;
            dg[1] = gy * gz / gp * sc + gx * g / gp * ss - gy * omc;
            dg[2] = -gp * sc - gz * omc;
        } else {
            dg[0] = g * sc;
            dg[1] = g * ss;
            dg[2] = -g * omc;
        }
        float *a = uo + 3u * v->ia[i], *b = uo + 3u * v->ib[i];
        for (int k = 0; k < 3; k++) {
            a[k] += 0.5f * dg[k];
            b[k] -= 0.5f * dg[k];
        }
    }
    v->n = 0;
}

static inline void vf_add(vf_batch *v, float *uo, uint32_t ia, uint32_t ib,
                          float vs, const uint32_t *r)
{
    const float *a = uo + 3u * ia, *b = uo + 3u * ib;
    const int i = v->n;
    const float tp = 2.0f * (float)PVS_PI;
    v->ia[i] = ia;
    v->ib[i] = ib;
    v->vs[i] = vs;
    v->gx[i] = a[0] - b[0];
    v->gy[i] = a[1] - b[1];
    v->gz[i] = a[2] - b[2];
    v->g2[i] = v->gx[i] * v->gx[i] + v->gy[i] * v->gy[i] + v->gz[i] * v->gz[i];
    v->u1[i] = (float)((r[0] >> 8) + 1u) * 0x1.0p-24f;
    v->a2[i] = tp * ((float)(r[1] >> 8) * 0x1.0p-24f);
    v->a3[i] = tp * ((float)(r[2] >> 8) * 0x1.0p-24f);
    if (++v->n == PVS_VF_BATCH) vf_flush(v, uo);
}

// Collides the cells whose first particle lies in [lo, hi): u copied to uo
// per cell, then pairs in uo. vf != NULL batches the even pairs for vForce.
static void col_range(const pvs_state *st, const float *x, const float *u,
                      float *uo, uint64_t lo, uint64_t hi, vf_batch *vf)
{
    const fgeo *g = &st->fg;
    const bm_plasma_collide_params *p = &st->cp;
    const uint32_t n = st->N;
    const uint32_t key[2] = {(uint32_t)p->seed, (uint32_t)(p->seed >> 32)};
    const float k0 = st->col_k0, c0 = st->col_c0;
    if (lo > 0u) {
        uint32_t prev = cell_of(g, x + 3u * (lo - 1u));
        while (lo < n) {
            const uint32_t c = cell_of(g, x + 3u * lo);
            if (c != prev) break;
            prev = c;
            lo++;
        }
    }
    uint64_t h = lo;
    while (h < hi && h < n) {
        const uint32_t c = cell_of(g, x + 3u * h);
        uint64_t e = h + 1u;
        while (e < n && cell_of(g, x + 3u * e) == c) e++;
        const uint32_t cnt = (uint32_t)(e - h);
        memcpy(uo + 3u * h, u + 3u * h, 3u * cnt * sizeof(float));
        float *uc = uo + 3u * h;
        if (cnt >= 2u) {
            float ln = p->coulomb_log;
            if (ln <= 0.0f) {
                float mean[3] = {0.0f, 0.0f, 0.0f}, s = 0.0f;
                for (uint32_t i = 0u; i < cnt; i++)
                    for (int a = 0; a < 3; a++) mean[a] += uc[3u * i + a];
                const float ic = 1.0f / (float)cnt;
                for (int a = 0; a < 3; a++) mean[a] *= ic;
                for (uint32_t i = 0u; i < cnt; i++)
                    for (int a = 0; a < 3; a++) {
                        const float d = uc[3u * i + a] - mean[a];
                        s += d * d;
                    }
                ln = 2.0f;
                if (s > 0.0f) {
                    ln = c0 + 1.5f * logf(s * ic) - 0.5f * logf((float)cnt);
                    if (!(ln >= 2.0f)) ln = 2.0f;
                }
            }
            const float vs = k0 * (float)cnt * ln;
            uint32_t pa, pb, r[4], pair = 0u, rank = 0u;
            pair_perm(c, cnt, p->step, key, &pa, &pb);
            if (cnt & 1u) {
                static const uint32_t tri[3][2] = {{0, 1}, {1, 2}, {2, 0}};
                for (int t = 0; t < 3; t++) {
                    const uint32_t ctr[4] = {c, pair, p->step, 0u};
                    philox(ctr, key, r);
                    f_pair(uc + 3u * rank_of(pa, pb, tri[t][0], cnt),
                           uc + 3u * rank_of(pa, pb, tri[t][1], cnt),
                           0.5f * vs, r);
                    pair++;
                }
                rank = 3u;
            }
            for (; rank + 1u < cnt; rank += 2u) {
                const uint32_t ctr[4] = {c, pair, p->step, 0u};
                philox(ctr, key, r);
                const uint32_t ra = rank_of(pa, pb, rank, cnt);
                const uint32_t rb = rank_of(pa, pb, rank + 1u, cnt);
                if (vf != NULL) {
                    vf_add(vf, uo, (uint32_t)h + ra, (uint32_t)h + rb, vs, r);
                } else {
                    f_pair(uc + 3u * ra, uc + 3u * rb, vs, r);
                }
                pair++;
            }
        }
        h = e;
    }
    if (vf != NULL) vf_flush(vf, uo);
}

static void gcd_collide(const pvs_state *st, const float *x, const float *u,
                        float *uo, int vforce)
{
    const uint64_t n = st->N;
    vf_batch *vf = st->vf;
    PVS_PAR({
        col_range(st, x, u, uo, part_lo(n, tid_), part_lo(n, tid_ + 1u),
                  vforce ? vf + tid_ : NULL);
    });
}

// ---------------------------------------------------------------------------
// MPSGraph
// ---------------------------------------------------------------------------

static void bundle_compile(pvs_bundle *b, MPSGraph *g,
                           NSArray<MPSGraphTensor *> *feeds,
                           NSArray<MPSGraphShapedType *> *types,
                           NSArray<MPSGraphTensor *> *targets)
{
    b->g = g;
    b->feeds = feeds;
    b->targets = targets;
    MPSGraphCompilationDescriptor *cd1 =
        [[MPSGraphCompilationDescriptor alloc] init];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphCompilationDescriptor *cd0 =
        [[MPSGraphCompilationDescriptor alloc] init];
    cd0.optimizationLevel = MPSGraphOptimizationLevel0;
    b->ed_l1 = [[MPSGraphExecutionDescriptor alloc] init];
    b->ed_l1.compilationDescriptor = cd1;
    b->ed_l0 = [[MPSGraphExecutionDescriptor alloc] init];
    b->ed_l0.compilationDescriptor = cd0;
    NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *fd =
        [NSMutableDictionary dictionaryWithCapacity:feeds.count];
    for (NSUInteger i = 0u; i < feeds.count; i++) fd[feeds[i]] = types[i];
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_pvs_dev];
    b->ex_l1 = [g compileWithDevice:mdev
                              feeds:fd
                      targetTensors:targets
                   targetOperations:nil
              compilationDescriptor:cd1];
    b->ex_l0 = [g compileWithDevice:mdev
                              feeds:fd
                      targetTensors:targets
                   targetOperations:nil
              compilationDescriptor:cd0];
}

static NSArray<MPSGraphTensorData *> *map_order(
    NSArray<MPSGraphTensor *> *want, NSArray<MPSGraphTensor *> *src,
    NSArray<MPSGraphTensorData *> *vals)
{
    NSMutableArray<MPSGraphTensorData *> *out =
        [NSMutableArray arrayWithCapacity:want.count];
    for (MPSGraphTensor *w in want) {
        MPSGraphTensorData *found = nil;
        for (NSUInteger i = 0u; i < src.count; i++) {
            if (src[i] == w) {
                found = vals[i];
                break;
            }
        }
        if (found == nil) return nil;
        [out addObject:found];
    }
    return out;
}

static void bundle_args(const pvs_bundle *b, NSArray<MPSGraphTensorData *> *in,
                        NSArray<MPSGraphTensorData *> *out, pvs_args *a)
{
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *fd =
        [NSMutableDictionary dictionaryWithCapacity:b->feeds.count];
    for (NSUInteger i = 0u; i < b->feeds.count; i++) fd[b->feeds[i]] = in[i];
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *rd =
        [NSMutableDictionary dictionaryWithCapacity:b->targets.count];
    for (NSUInteger i = 0u; i < b->targets.count; i++) {
        rd[b->targets[i]] = out[i];
    }
    a->feeds = fd;
    a->results = rd;
    a->l1_in = b->ex_l1 ? map_order(b->ex_l1.feedTensors, b->feeds, in) : nil;
    a->l1_out =
        b->ex_l1 ? map_order(b->ex_l1.targetTensors, b->targets, out) : nil;
    a->l0_in = b->ex_l0 ? map_order(b->ex_l0.feedTensors, b->feeds, in) : nil;
    a->l0_out =
        b->ex_l0 ? map_order(b->ex_l0.targetTensors, b->targets, out) : nil;
}

static bm_status bundle_encode(MPSCommandBuffer *mcb, const pvs_bundle *b,
                               const pvs_args *a, pvs_cand c)
{
    switch (c) {
    case PC_MPSG_L1:
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l1];
        return BM_OK;
    case PC_MPSG_L0:
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l0];
        return BM_OK;
    case PC_MPSG_EX_L1:
        if (b->ex_l1 == nil || a->l1_in == nil || a->l1_out == nil) {
            return BM_ERR_UNSUPPORTED;
        }
        [b->ex_l1 encodeToCommandBuffer:mcb
                            inputsArray:a->l1_in
                           resultsArray:a->l1_out
                    executionDescriptor:nil];
        return BM_OK;
    case PC_MPSG_EX_L0:
        if (b->ex_l0 == nil || a->l0_in == nil || a->l0_out == nil) {
            return BM_ERR_UNSUPPORTED;
        }
        [b->ex_l0 encodeToCommandBuffer:mcb
                            inputsArray:a->l0_in
                           resultsArray:a->l0_out
                    executionDescriptor:nil];
        return BM_OK;
    default: return BM_ERR_ARG;
    }
}

#define F32 MPSDataTypeFloat32
#define I32 MPSDataTypeInt32

typedef MPSGraphTensor *mt;

static MPSGraphTensorData *td(id<MTLBuffer> b, MPSShape *shape)
{
    return [[MPSGraphTensorData alloc] initWithMTLBuffer:b
                                                   shape:shape
                                                dataType:F32];
}

static mt ph(MPSGraph *g, NSMutableArray *feeds, NSMutableArray *types,
             MPSShape *shape)
{
    mt t = [g placeholderWithShape:shape dataType:F32 name:nil];
    [feeds addObject:t];
    [types addObject:[[MPSGraphShapedType alloc] initWithShape:shape
                                                      dataType:F32]];
    return t;
}

// Graph-building shorthands; each expects a local MPSGraph *g.
#define K(v) [g constantWithScalar:(double)(v) dataType:F32]
#define KI(v) [g constantWithScalar:(double)(v) dataType:I32]
#define AD(a, b) [g additionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define SB(a, b)                                                               \
    [g subtractionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define ML(a, b)                                                               \
    [g multiplicationWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define DV(a, b) [g divisionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define MNT(a, b) [g minimumWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define LT(a, b) [g lessThanWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define GT(a, b)                                                               \
    [g greaterThanWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define GE(a, b)                                                               \
    [g greaterThanOrEqualToWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define SEL(c, a, b)                                                           \
    [g selectWithPredicateTensor:(c)                                           \
             truePredicateTensor:(a)                                           \
            falsePredicateTensor:(b)                                           \
                            name:nil]
#define SQRTV(a) [g squareRootWithTensor:(a) name:nil]
#define FLOORV(a) [g floorWithTensor:(a) name:nil]
#define COL(t, k) [g sliceTensor:(t) dimension:1 start:(k) length:1 name:nil]
#define CAT(arr) [g concatTensors:(arr) dimension:1 name:nil]
#define RSH(t, s) [g reshapeTensor:(t) withShape:(s) name:nil]
#define TOI(t) [g castTensor:(t) toType:I32 name:nil]

// One axis of a shape: weights [N, 1] and strided wrapped indices (int32).
typedef struct gax {
    MPSGraphTensor *w[3];
    MPSGraphTensor *ix[3];
} gax;

static void g_axis(MPSGraph *g, mt xc, const pgeo *pg, int a, int stag,
                   int tsc, gax *o)
{
    const double n = pg->n[a];
    mt s = ML(xc, K(1.0 / pg->d[a]));
    if (stag) s = SB(s, K(0.5));
    mt base;
    if (tsc) {
        mt r = FLOORV(AD(s, K(0.5)));
        mt f = SB(s, r);
        mt l = SB(K(0.5), f), h = AD(K(0.5), f);
        o->w[0] = ML(K(0.5), ML(l, l));
        o->w[1] = SB(K(0.75), ML(f, f));
        o->w[2] = ML(K(0.5), ML(h, h));
        base = SB(r, K(1));
    } else {
        base = FLOORV(s);
        mt f = SB(s, base);
        o->w[0] = SB(K(1), f);
        o->w[1] = f;
        o->w[2] = nil;
    }
    for (int k = 0; k < (tsc ? 3 : 2); k++) {
        mt t = AD(base, K(k + n));
        mt wr = SB(t, ML(K(n), FLOORV(DV(t, K(n)))));
        o->ix[k] = ML(TOI(wr), KI(pg->stride[a]));
    }
    if (!tsc) o->ix[2] = nil;
}

// [N, w^3] outer product (add == 0) or outer sum (add == 1) of three axes.
static mt g_outer(MPSGraph *g, MPSGraphTensor *const *px,
                  MPSGraphTensor *const *py, MPSGraphTensor *const *pz, int w,
                  uint32_t N, int add)
{
    NSMutableArray *ax = [NSMutableArray array], *ay = [NSMutableArray array],
                   *az = [NSMutableArray array];
    for (int k = 0; k < w; k++) {
        [ax addObject:px[k]];
        [ay addObject:py[k]];
        [az addObject:pz[k]];
    }
    mt X = RSH(CAT(ax), (@[ @(N), @1, @1, @(w) ]));
    mt Y = RSH(CAT(ay), (@[ @(N), @1, @(w), @1 ]));
    mt Z = RSH(CAT(az), (@[ @(N), @(w), @1, @1 ]));
    mt r = add ? AD(AD(X, Y), Z) : ML(ML(X, Y), Z);
    return RSH(r, (@[ @(N), @(w * w * w) ]));
}

// Component c ([3, cells] f) as a flat [cells] tensor.
static mt g_part(MPSGraph *g, mt f, int c, size_t cells)
{
    return RSH([g sliceTensor:f dimension:0 start:c length:1 name:nil],
               @[ @(cells) ]);
}

// The six staggered components at x [N, 3] (b == nil: E only).
static void g_fields(MPSGraph *g, mt x, mt e, mt b, const pgeo *pg, int tsc,
                     uint32_t N, mt __strong ep[3], mt __strong bp[3])
{
    gax ax[3][2];
    for (int a = 0; a < 3; a++) {
        mt xc = COL(x, a);
        g_axis(g, xc, pg, a, 0, tsc, &ax[a][0]);
        g_axis(g, xc, pg, a, 1, tsc, &ax[a][1]);
    }
    const int w = tsc ? 3 : 2;
    for (int c = 0; c < (b != nil ? 6 : 3); c++) {
        const int *h = g_stag[c];
        const gax *X = &ax[0][h[0]], *Y = &ax[1][h[1]], *Z = &ax[2][h[2]];
        mt W = g_outer(g, X->w, Y->w, Z->w, w, N, 0);
        mt IX3 = g_outer(g, X->ix, Y->ix, Z->ix, w, N, 1);
        mt f = g_part(g, c < 3 ? e : b, c % 3, pg->cells);
        mt G = [g gatherWithUpdatesTensor:f
                            indicesTensor:IX3
                                     axis:0
                          batchDimensions:0
                                     name:nil];
        mt v = [g reductionSumWithTensor:ML(G, W) axis:1 name:nil];
        if (c < 3) {
            ep[c] = v;
        } else {
            bp[c - 3] = v;
        }
    }
}

static void g_cross(MPSGraph *g, mt __strong const a[3], mt __strong const b[3],
                    mt __strong o[3])
{
    o[0] = SB(ML(a[1], b[2]), ML(a[2], b[1]));
    o[1] = SB(ML(a[2], b[0]), ML(a[0], b[2]));
    o[2] = SB(ML(a[0], b[1]), ML(a[1], b[0]));
}

static mt g_dot(MPSGraph *g, mt __strong const a[3], mt __strong const b[3])
{
    return AD(AD(ML(a[0], b[0]), ML(a[1], b[1])), ML(a[2], b[2]));
}

// Boris push of columns x, u in fields e, b: x' [N, 3] and u' [N, 3].
static void g_boris(MPSGraph *g, mt x, mt u, mt __strong const e[3],
                    mt __strong const b[3], double q, double m, double dt,
                    double c, const pgeo *pg, mt *xo, mt *uo)
{
    const double h2 = q * dt / (2.0 * m);
    mt um[3], t[3], s[3], w[3], c1[3], un[3];
    for (int a = 0; a < 3; a++) um[a] = AD(COL(u, a), ML(e[a], K(h2)));
    mt gm = c > 0.0 ? SQRTV(AD(K(1), ML(g_dot(g, um, um), K(1.0 / (c * c)))))
                    : K(1);
    mt ig = DV(K(h2), gm);
    for (int a = 0; a < 3; a++) t[a] = ML(b[a], ig);
    mt sf = DV(K(2), AD(K(1), g_dot(g, t, t)));
    for (int a = 0; a < 3; a++) s[a] = ML(t[a], sf);
    g_cross(g, um, t, c1);
    for (int a = 0; a < 3; a++) w[a] = AD(um[a], c1[a]);
    g_cross(g, w, s, c1);
    for (int a = 0; a < 3; a++) un[a] = AD(AD(um[a], c1[a]), ML(e[a], K(h2)));
    mt gn = c > 0.0 ? SQRTV(AD(K(1), ML(g_dot(g, un, un), K(1.0 / (c * c)))))
                    : K(1);
    mt dg = DV(K(dt), gn);
    mt xn[3];
    for (int a = 0; a < 3; a++) {
        const double L = pg->len[a];
        mt v = AD(COL(x, a), ML(un[a], dg));
        v = SB(v, ML(K(L), FLOORV(ML(v, K(1.0 / L)))));
        xn[a] = SEL(GE(v, K(L)), K(0), SEL(LT(v, K(0)), K(0), v));
    }
    *xo = CAT((@[ xn[0], xn[1], xn[2] ]));
    *uo = CAT((@[ un[0], un[1], un[2] ]));
}

// [3, cells] from three flat [cells] tensors.
static mt g_stack3(MPSGraph *g, mt a, mt b, mt c, size_t cells)
{
    return [g concatTensors:@[
        RSH(a, (@[ @1, @(cells) ])), RSH(b, (@[ @1, @(cells) ])),
        RSH(c, (@[ @1, @(cells) ]))
    ]
                  dimension:0
                       name:nil];
}

static mt g_scatter(MPSGraph *g, mt upd, mt idx, uint32_t N, int w3,
                    size_t cells)
{
    const NSUInteger m = (NSUInteger)N * (NSUInteger)w3;
    return [g scatterWithUpdatesTensor:RSH(upd, @[ @(m) ])
                         indicesTensor:RSH(idx, @[ @(m) ])
                                 shape:@[ @(cells) ]
                                  axis:0
                                  mode:MPSGraphScatterModeAdd
                                  name:nil];
}

// The CIC Esirkepov current of x0 -> x1 as three flat [cells] tensors: per
// axis the old shape Sold, its change DS, and the prefix sums P of DS on the
// common 3-point base, broadcast over [N, 3(z), 3(y), 3(x)].
static void g_esirkepov(MPSGraph *g, mt x0, mt x1, const pgeo *pg, double q,
                        double dt, uint32_t N, mt __strong jo[3])
{
    mt Sold[3], DS[3], P[3], IX[3];
    MPSShape *bs[3] = {@[ @(N), @1, @1, @3 ], @[ @(N), @1, @3, @1 ],
                       @[ @(N), @3, @1, @1 ]};
    for (int a = 0; a < 3; a++) {
        const double n = pg->n[a], L = pg->len[a], inv = 1.0 / pg->d[a];
        mt c0 = COL(x0, a), c1 = COL(x1, a);
        mt t0 = ML(c0, K(inv)), t1 = ML(c1, K(inv));
        mt b0 = FLOORV(t0), b1 = FLOORV(t1);
        mt w01 = SB(t0, b0), w11 = SB(t1, b1);
        mt w00 = SB(K(1), w01), w10 = SB(K(1), w11);
        mt dl = SB(c1, c0);
        b0 = SB(b0, SEL(LT(dl, K(-0.5 * L)), K(n), K(0)));
        b0 = AD(b0, SEL(GT(dl, K(0.5 * L)), K(n), K(0)));
        mt b = MNT(b0, b1);
        mt o0 = SB(b0, b), o1 = SB(b1, b);
        mt n0 = SB(K(1), o0), n1 = SB(K(1), o1);
        mt s0[3] = {ML(w00, n0), AD(ML(w01, n0), ML(w00, o0)), ML(w01, o0)};
        mt s1[3] = {ML(w10, n1), AD(ML(w11, n1), ML(w10, o1)), ML(w11, o1)};
        mt ds[3], pc[3], ix[3];
        for (int t = 0; t < 3; t++) {
            ds[t] = SB(s1[t], s0[t]);
            pc[t] = t == 0 ? ds[0] : AD(pc[t - 1], ds[t]);
            mt tt = AD(b, K(t + n));
            mt wr = SB(tt, ML(K(n), FLOORV(DV(tt, K(n)))));
            ix[t] = ML(TOI(wr), KI(pg->stride[a]));
        }
        Sold[a] = RSH(CAT((@[ s0[0], s0[1], s0[2] ])), bs[a]);
        DS[a] = RSH(CAT((@[ ds[0], ds[1], ds[2] ])), bs[a]);
        P[a] = RSH(CAT((@[ pc[0], pc[1], pc[2] ])), bs[a]);
        IX[a] = RSH(CAT((@[ ix[0], ix[1], ix[2] ])), bs[a]);
    }
    mt IX3 = AD(AD(IX[0], IX[1]), IX[2]);
    const double qj[3] = {-q / (pg->d[1] * pg->d[2] * dt),
                          -q / (pg->d[0] * pg->d[2] * dt),
                          -q / (pg->d[0] * pg->d[1] * dt)};
    for (int c = 0; c < 3; c++) {
        const int a1 = c == 0 ? 1 : 0, a2 = c == 2 ? 1 : 2;
        mt A = AD(AD(ML(Sold[a1], Sold[a2]),
                     ML(K(0.5), AD(ML(DS[a1], Sold[a2]), ML(Sold[a1], DS[a2])))),
                  ML(K(1.0 / 3.0), ML(DS[a1], DS[a2])));
        jo[c] = g_scatter(g, ML(ML(K(qj[c]), P[c]), A), IX3, N, 27, pg->cells);
    }
}

// Periodic neighbours along a grid axis of a [nz, ny, nx] tensor: f[i + 1]
// (fwd) and f[i - 1] (bwd).
static mt g_fwd(MPSGraph *g, mt f, int dim, int n)
{
    return [g concatTensors:@[
        [g sliceTensor:f dimension:dim start:1 length:n - 1 name:nil],
        [g sliceTensor:f dimension:dim start:0 length:1 name:nil]
    ]
                  dimension:dim
                       name:nil];
}

static mt g_bwd(MPSGraph *g, mt f, int dim, int n)
{
    return [g concatTensors:@[
        [g sliceTensor:f dimension:dim start:n - 1 length:1 name:nil],
        [g sliceTensor:f dimension:dim start:0 length:n - 1 name:nil]
    ]
                  dimension:dim
                       name:nil];
}

// Grid axis a (0 = x) as a dimension of [nz, ny, nx].
static inline int gdim(int a) { return 2 - a; }

static void g_grid3(MPSGraph *g, mt f3c, const pgeo *pg, mt __strong o[3])
{
    MPSShape *s = @[ @(pg->n[2]), @(pg->n[1]), @(pg->n[0]) ];
    for (int c = 0; c < 3; c++) o[c] = RSH(g_part(g, f3c, c, pg->cells), s);
}

static void g_curl_e(MPSGraph *g, mt __strong const e[3], const pgeo *pg,
                     mt __strong o[3])
{
    const double ix = 1.0 / pg->d[0], iy = 1.0 / pg->d[1], iz = 1.0 / pg->d[2];
#define FW(t, a) g_fwd(g, (t), gdim(a), pg->n[a])
    o[0] = SB(ML(SB(FW(e[2], 1), e[2]), K(iy)), ML(SB(FW(e[1], 2), e[1]), K(iz)));
    o[1] = SB(ML(SB(FW(e[0], 2), e[0]), K(iz)), ML(SB(FW(e[2], 0), e[2]), K(ix)));
    o[2] = SB(ML(SB(FW(e[1], 0), e[1]), K(ix)), ML(SB(FW(e[0], 1), e[0]), K(iy)));
#undef FW
}

static void g_curl_b(MPSGraph *g, mt __strong const b[3], const pgeo *pg,
                     mt __strong o[3])
{
    const double ix = 1.0 / pg->d[0], iy = 1.0 / pg->d[1], iz = 1.0 / pg->d[2];
#define BW(t, a) g_bwd(g, (t), gdim(a), pg->n[a])
    o[0] = SB(ML(SB(b[2], BW(b[2], 1)), K(iy)), ML(SB(b[1], BW(b[1], 2)), K(iz)));
    o[1] = SB(ML(SB(b[0], BW(b[0], 2)), K(iz)), ML(SB(b[2], BW(b[2], 0)), K(ix)));
    o[2] = SB(ML(SB(b[1], BW(b[1], 0)), K(ix)), ML(SB(b[0], BW(b[0], 1)), K(iy)));
#undef BW
}

// Feeds x [N, 3], e [3, cells], b [3, cells]. Targets e_p, b_p [N, 3].
static void build_gather(pvs_bundle *bu, uint32_t N, const pgeo *pg)
{
    MPSGraph *g = [MPSGraph new];
    NSMutableArray *fe = [NSMutableArray array], *ty = [NSMutableArray array];
    mt x = ph(g, fe, ty, @[ @(N), @3 ]);
    mt e = ph(g, fe, ty, @[ @3, @(pg->cells) ]);
    mt b = ph(g, fe, ty, @[ @3, @(pg->cells) ]);
    mt ep[3], bp[3];
    g_fields(g, x, e, b, pg, 1, N, ep, bp);
    bundle_compile(bu, g, fe, ty,
                   @[ CAT((@[ ep[0], ep[1], ep[2] ])),
                      CAT((@[ bp[0], bp[1], bp[2] ])) ]);
}

// Feeds x, u [N, 3], e, b [3, cells]. Targets x', u' [N, 3].
static void build_push(pvs_bundle *bu, uint32_t N, const pgeo *pg,
                       const bm_plasma_push_params *p)
{
    MPSGraph *g = [MPSGraph new];
    NSMutableArray *fe = [NSMutableArray array], *ty = [NSMutableArray array];
    mt x = ph(g, fe, ty, @[ @(N), @3 ]);
    mt u = ph(g, fe, ty, @[ @(N), @3 ]);
    mt e = ph(g, fe, ty, @[ @3, @(pg->cells) ]);
    mt b = ph(g, fe, ty, @[ @3, @(pg->cells) ]);
    mt ep[3], bp[3], xo, uo;
    g_fields(g, x, e, b, pg, 0, N, ep, bp);
    g_boris(g, x, u, ep, bp, p->q, p->m, p->dt, p->c, pg, &xo, &uo);
    bundle_compile(bu, g, fe, ty, @[ xo, uo ]);
}

// Feeds x0, x1 [N, 3]. Target j [3, cells].
static void build_deposit(pvs_bundle *bu, uint32_t N, const pgeo *pg,
                          const bm_plasma_deposit_params *p)
{
    MPSGraph *g = [MPSGraph new];
    NSMutableArray *fe = [NSMutableArray array], *ty = [NSMutableArray array];
    mt x0 = ph(g, fe, ty, @[ @(N), @3 ]);
    mt x1 = ph(g, fe, ty, @[ @(N), @3 ]);
    mt j[3];
    g_esirkepov(g, x0, x1, pg, p->q, p->dt, N, j);
    bundle_compile(bu, g, fe, ty, @[ g_stack3(g, j[0], j[1], j[2], pg->cells) ]);
}

// One electromagnetic substep. Feeds x, u [N, 3], e, b [3, cells]. Targets
// x', u', e', b', and j.
static void build_em(pvs_bundle *bu, uint32_t N, const pgeo *pg,
                     const bm_plasma_em_params *p)
{
    MPSGraph *g = [MPSGraph new];
    NSMutableArray *fe = [NSMutableArray array], *ty = [NSMutableArray array];
    const size_t cells = pg->cells;
    mt x = ph(g, fe, ty, @[ @(N), @3 ]);
    mt u = ph(g, fe, ty, @[ @(N), @3 ]);
    mt e = ph(g, fe, ty, @[ @3, @(cells) ]);
    mt b = ph(g, fe, ty, @[ @3, @(cells) ]);
    mt ep[3], bp[3], xo, uo, jf[3];
    g_fields(g, x, e, b, pg, 0, N, ep, bp);
    g_boris(g, x, u, ep, bp, p->q, p->m, p->dt, p->c, pg, &xo, &uo);
    g_esirkepov(g, x, xo, pg, p->q, p->dt, N, jf);
    MPSShape *s3 = @[ @(pg->n[2]), @(pg->n[1]), @(pg->n[0]) ];
    mt E[3], B[3], J[3], C[3];
    g_grid3(g, e, pg, E);
    g_grid3(g, b, pg, B);
    for (int c = 0; c < 3; c++) J[c] = RSH(jf[c], s3);
    const double h = 0.5 * p->dt, c2dt = (double)p->c * p->c * p->dt;
    const double dte = p->dt / p->eps0;
    g_curl_e(g, E, pg, C);
    for (int c = 0; c < 3; c++) B[c] = SB(B[c], ML(C[c], K(h)));
    g_curl_b(g, B, pg, C);
    for (int c = 0; c < 3; c++) {
        E[c] = SB(AD(E[c], ML(C[c], K(c2dt))), ML(J[c], K(dte)));
    }
    g_curl_e(g, E, pg, C);
    for (int c = 0; c < 3; c++) B[c] = SB(B[c], ML(C[c], K(h)));
    bundle_compile(bu, g, fe, ty, @[
        xo, uo, g_stack3(g, E[0], E[1], E[2], cells),
        g_stack3(g, B[0], B[1], B[2], cells),
        g_stack3(g, jf[0], jf[1], jf[2], cells)
    ]);
}

// One electrostatic substep. Feeds x, u [N, 3]. Targets x', u', rho, phi,
// and e.
static void build_es(pvs_bundle *bu, uint32_t N, const pgeo *pg,
                     const bm_plasma_es_params *p)
{
    MPSGraph *g = [MPSGraph new];
    NSMutableArray *fe = [NSMutableArray array], *ty = [NSMutableArray array];
    const size_t cells = pg->cells;
    const int nx = pg->n[0], ny = pg->n[1], nz = pg->n[2];
    mt x = ph(g, fe, ty, @[ @(N), @3 ]);
    mt u = ph(g, fe, ty, @[ @(N), @3 ]);
    gax ax[3];
    for (int a = 0; a < 3; a++) g_axis(g, COL(x, a), pg, a, 0, 0, &ax[a]);
    mt W = g_outer(g, ax[0].w, ax[1].w, ax[2].w, 2, N, 0);
    mt IX3 = g_outer(g, ax[0].ix, ax[1].ix, ax[2].ix, 2, N, 1);
    const double qr = p->q / (pg->d[0] * pg->d[1] * pg->d[2]);
    mt rho = g_scatter(g, ML(W, K(qr)), IX3, N, 8, cells);
    MPSShape *s3 = @[ @(nz), @(ny), @(nx) ];
    MPSGraphFFTDescriptor *fd = [MPSGraphFFTDescriptor descriptor];
    fd.inverse = NO;
    fd.scalingMode = MPSGraphFFTScalingModeNone;
    mt spec = [g realToHermiteanFFTWithTensor:RSH(rho, s3)
                                         axes:@[ @0, @1, @2 ]
                                   descriptor:fd
                                         name:nil];
    const int hx = nx / 2 + 1;
    const size_t hn = (size_t)nz * ny * hx;
    NSMutableData *gd = [NSMutableData dataWithLength:hn * sizeof(float)];
    float *gp = (float *)gd.mutableBytes;
    for (int k = 0; k < nz; k++)
        for (int j = 0; j < ny; j++)
            for (int i = 0; i < hx; i++) {
                gp[((size_t)k * ny + j) * hx + i] =
                    (float)green_at(pg, i, j, k, p->eps0);
            }
    mt G = [g constantWithData:gd
                         shape:@[ @(nz), @(ny), @(hx) ]
                      dataType:F32];
    mt re = ML([g realPartOfTensor:spec name:nil], G);
    mt im = ML([g imaginaryPartOfTensor:spec name:nil], G);
    MPSGraphFFTDescriptor *id_ = [MPSGraphFFTDescriptor descriptor];
    id_.inverse = YES;
    id_.scalingMode = MPSGraphFFTScalingModeSize;
    mt phi = [g HermiteanToRealFFTWithTensor:[g complexTensorWithRealTensor:re
                                                            imaginaryTensor:im
                                                                       name:nil]
                                        axes:@[ @0, @1, @2 ]
                                  descriptor:id_
                                        name:nil];
    mt E[3];
    for (int a = 0; a < 3; a++) {
        E[a] = ML(SB(phi, g_fwd(g, phi, gdim(a), pg->n[a])), K(1.0 / pg->d[a]));
    }
    mt ef = g_stack3(g, E[0], E[1], E[2], cells);
    mt ep[3], bp[3], xo, uo;
    g_fields(g, x, ef, nil, pg, 0, N, ep, bp);
    for (int a = 0; a < 3; a++) bp[a] = K(p->b_ext[a]);
    g_boris(g, x, u, ep, bp, p->q, p->m, p->dt, p->c, pg, &xo, &uo);
    bundle_compile(bu, g, fe, ty,
                   @[ xo, uo, RSH(rho, @[ @(cells) ]),
                      RSH(phi, @[ @(cells) ]), ef ]);
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

static const char *pvs_cand_name(pvs_cand c)
{
    switch (c) {
    case PC_GCD: return "10c.gcd";
    case PC_VDSP: return "10c.gcd+vdsp.fft";
    case PC_VFORCE: return "10c.gcd+vforce";
    case PC_MPSG_L1: return "mpsg.l1.ev";
    case PC_MPSG_L0: return "mpsg.l0.ev";
    case PC_MPSG_EX_L1: return "mpsg.exl1.ev";
    case PC_MPSG_EX_L0: return "mpsg.exl0.ev";
    }
    return "unknown";
}

static void pvs_release(void *p)
{
    pvs_state *st = (pvs_state *)p;
    if (st == NULL) return;
    @autoreleasepool {
        if (st->eng != NULL) bm_gpu_plasma_free(st->eng);
        for (uint32_t i = 0u; i < PVS_IO; i++) {
            free(st->b_in[i]);
            free(st->b_out[i]);
            free(st->init[i]);
            free(st->chk[i]);
            st->o_in[i] = nil;
            st->o_out[i] = nil;
            st->m_in[i] = nil;
            st->m_alt[i] = nil;
            st->m_out[i] = nil;
        }
        free(st->priv);
        free(st->xo);
        free(st->fre);
        free(st->fim);
        free(st->green);
        free(st->vf);
        if (st->fft != NULL) vDSP_destroy_fftsetup(st->fft);
        st->bun = (pvs_bundle){0};
        st->args[0] = (pvs_args){0};
        st->args[1] = (pvs_args){0};
        free(st);
    }
}

#define BR(x) ((__bridge void *)(x))

static bm_status run_ours(pvs_state *st)
{
    id<MTLBuffer> __strong *i = st->o_in, *o = st->o_out;
    switch (st->kind) {
    case PK_GATHER:
        return bm_gpu_plasma_gather_fields_f32(st->eng, st->N, BR(i[0]),
                                               BR(i[1]), BR(i[2]), BR(o[0]),
                                               BR(o[1]), &st->gp, NULL);
    case PK_PUSH:
        return bm_gpu_plasma_boris_push_f32(st->eng, st->N, BR(i[0]),
                                            BR(i[1]), BR(i[2]), BR(i[3]),
                                            BR(o[0]), BR(o[1]), &st->pp, NULL);
    case PK_DEPOSIT:
        return bm_gpu_plasma_deposit_f32(st->eng, st->N, BR(i[0]), BR(i[1]),
                                         NULL, BR(o[0]), &st->dp, NULL);
    case PK_EM:
        return bm_gpu_plasma_em_pic_step_f32(st->eng, st->N, BR(i[0]),
                                             BR(i[1]), BR(i[2]), BR(i[3]),
                                             BR(i[4]), &st->ep, NULL);
    case PK_ES:
        return bm_gpu_plasma_es_pic_step_f32(st->eng, st->N, BR(i[0]),
                                             BR(i[1]), BR(i[2]), BR(i[3]),
                                             BR(i[4]), &st->sp, NULL);
    case PK_COLLIDE:
        return bm_gpu_plasma_coulomb_collide_f32(st->eng, st->N, BR(i[0]),
                                                 BR(i[1]), BR(o[0]), &st->cp,
                                                 NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base(pvs_state *st, pvs_cand c)
{
    if (is_mpsg(c)) {
        @autoreleasepool {
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:g_pvs_q];
            if (mcb == nil) return BM_ERR_METAL;
            const uint32_t subs = is_step(st->kind) ? st->S : 1u;
            for (uint32_t s = 0u; s < subs; s++) {
                const uint32_t par = (st->par + s) & 1u;
                const bm_status es = bundle_encode(mcb, &st->bun,
                                                   &st->args[par], c);
                if (es != BM_OK) return es;
            }
            const bm_status ws = wait_mps_cb(mcb);
            if (is_step(st->kind)) st->par ^= subs & 1u;
            return ws;
        }
    }
    float **in = st->b_in, **out = st->b_out;
    switch (st->kind) {
    case PK_GATHER: gcd_gather(st, in[0], in[1], in[2], out[0], out[1]); break;
    case PK_PUSH:
        gcd_push(st, in[0], in[1], in[2], in[3], out[0], out[1]);
        break;
    case PK_DEPOSIT:
        gcd_deposit_j(st, in[0], in[1], out[0], st->dp.q, st->dp.dt);
        break;
    case PK_EM: gcd_em_step(st); break;
    case PK_ES: gcd_es_step(st); break;
    case PK_COLLIDE:
        gcd_collide(st, in[0], in[1], out[0], c == PC_VFORCE);
        break;
    }
    return BM_OK;
}

static bm_status pvs_sample(void *state, int side, uint32_t calls,
                            uint64_t *ns)
{
    pvs_state *st = (pvs_state *)state;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status rc =
            side == VS_OURS ? run_ours(st) : run_base(st, st->base_cand);
        if (rc != BM_OK) return rc;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static const char *const pvs_out_names[6][PVS_IO] = {
    {"e_p", "b_p", "", "", ""}, {"x", "u", "", "", ""},
    {"j", "", "", "", ""},      {"x", "u", "e", "b", "j"},
    {"x", "u", "rho", "phi", "e"}, {"u", "", "", "", ""},
};

// Every output element against the pure-double reference: all finite,
// rel_l2 within 1e-5 (gather, push, collision) or 1e-4 (deposition and the
// multi-substep steps), and each |error| within ten times that of
// max(1, max |ref|); positions at their nearest periodic image.
static void pvs_verify(const pvs_state *st, float *const o[PVS_IO],
                       double *const r[PVS_IO], int *pass, char *desc,
                       size_t dsz)
{
    const double tr =
        (st->kind == PK_DEPOSIT || is_step(st->kind)) ? 1e-4 : 1e-5;
    const double ta = 10.0 * tr;
    const double len[3] = {st->pg.len[0], st->pg.len[1], st->pg.len[2]};
    int ok = 1;
    size_t pos = 0u, n = 0u;
    desc[0] = '\0';
    for (uint32_t k = 0u; k < st->n_out; k++) {
        int p = 0;
        double rel = 0.0, mx = 0.0;
        check_f32(o[k], r[k], st->out_len[k], st->out_pos[k] ? len : NULL, tr,
                  ta, &p, &rel, &mx);
        ok = ok && p;
        n += st->out_len[k];
        if (pos + 32u < dsz) {
            int w = snprintf(desc + pos, dsz - pos, "%s%s rel=%.1e max=%.1e",
                             k > 0u ? " " : "", pvs_out_names[st->kind][k],
                             rel, mx);
            if (w > 0) {
                pos += (size_t)w < dsz - pos ? (size_t)w : dsz - pos - 1u;
            }
        }
    }
    if (pos + 24u < dsz) {
        snprintf(desc + pos, dsz - pos, " vs f64 (all %zu)", n);
    }
    *pass = ok;
}

// The arrays a check of side (VS_OURS, or a base candidate) reads. A step's
// state is copied first, so that a corrupted check never reaches the state
// the timed calls go on from.
static void pvs_outs(pvs_state *st, int ours, pvs_cand c, float *o[PVS_IO])
{
    for (uint32_t k = 0u; k < PVS_IO; k++) o[k] = NULL;
    for (uint32_t k = 0u; k < st->n_out; k++) {
        if (is_step(st->kind)) {
            const float *src =
                ours ? (const float *)st->o_in[k].contents
                     : (is_mpsg(c) ? (const float *)(st->par == 0u
                                                         ? st->m_in[k]
                                                         : st->m_alt[k])
                                         .contents
                                   : st->b_in[k]);
            memcpy(st->chk[k], src, st->out_len[k] * sizeof(float));
            o[k] = st->chk[k];
        } else if (ours) {
            o[k] = (float *)st->o_out[k].contents;
        } else {
            o[k] = is_mpsg(c) ? (float *)st->m_out[k].contents : st->b_out[k];
        }
    }
}

// Puts a step's initial state back into the copy side (or c) runs on.
static void pvs_reset(pvs_state *st, int ours, pvs_cand c)
{
    if (!is_step(st->kind)) return;
    for (uint32_t k = 0u; k < st->n_in; k++) {
        float *dst = ours ? (float *)st->o_in[k].contents
                          : (is_mpsg(c) ? (float *)st->m_in[k].contents
                                        : st->b_in[k]);
        memcpy(dst, st->init[k], st->in_len[k] * sizeof(float));
    }
    if (!ours && is_mpsg(c)) st->par = 0u;
}

static bm_status pvs_parse(const vs_request *rq, pvs_kind *kind, uint32_t *N,
                           uint32_t *S, char *message, size_t message_size)
{
    static const struct {
        const char *name;
        pvs_kind kind;
        int dims;
        const char *form;
    } tab[] = {
        {"plasma.hetero.gather_fields.f32", PK_GATHER, 1, "N"},
        {"plasma.hetero.boris_push.f32", PK_PUSH, 1, "N"},
        {"gpu.plasma.deposit_esirkepov.f32", PK_DEPOSIT, 1, "N"},
        {"gpu.plasma.em_pic_step.f32", PK_EM, 2, "NxS"},
        {"gpu.plasma.es_pic_step.f32", PK_ES, 2, "NxS"},
        {"plasma.hetero.coulomb_collide.f32", PK_COLLIDE, 1, "N"},
    };
    int t = -1;
    for (int i = 0; i < 6; i++) {
        if (strcmp(rq->name, tab[i].name) == 0) t = i;
    }
    if (t < 0) {
        snprintf(message, message_size, "unknown plasma case: %s", rq->name);
        return BM_ERR_ARG;
    }
    if (rq->dim_count != tab[t].dims) {
        snprintf(message, message_size, "expected %d dims: %s", tab[t].dims,
                 tab[t].form);
        return BM_ERR_ARG;
    }
    for (int i = 0; i < tab[t].dims; i++) {
        if (rq->dims[i] == 0u || rq->dims[i] > (uint64_t)UINT32_MAX - 1u) {
            snprintf(message, message_size, "dims must be in [1, 2^32 - 1): %s",
                     tab[t].form);
            return BM_ERR_ARG;
        }
    }
    *kind = tab[t].kind;
    *N = (uint32_t)rq->dims[0];
    *S = tab[t].dims > 1 ? (uint32_t)rq->dims[1] : 1u;
    if (*N < PVS_MIN_N || *N > BM_PLASMA_MAX_PARTICLES || *S < 1u ||
        *S > PVS_MAX_S) {
        snprintf(message, message_size, "%u <= N <= %u, 1 <= S <= %u",
                 PVS_MIN_N, BM_PLASMA_MAX_PARTICLES, PVS_MAX_S);
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// The grid of N/32 cells rounded down to a power of two, split as evenly
// as powers of two allow (x >= y >= z).
static bm_plasma_grid pvs_grid(uint32_t N)
{
    uint32_t l = 0u;
    while ((1ull << (l + 1u)) <= (uint64_t)N / PVS_PPC) l++;
    if (l < 6u) l = 6u;
    const uint32_t lx = (l + 2u) / 3u, ly = (l - lx + 1u) / 2u;
    const uint32_t lz = l - lx - ly;
    bm_plasma_grid g = {1u << lx, 1u << ly, 1u << lz, 1.0f, 1.0f, 1.0f,
                        BM_PLASMA_PERIODIC};
    return g;
}

static void pvs_params(pvs_state *st)
{
    const bm_plasma_grid g = st->grid;
    st->gp = (bm_plasma_gather_params){g, BM_PLASMA_TSC, 0u, 0u};
    bm_plasma_push_params pp;
    memset(&pp, 0, sizeof pp);
    pp.grid = g;
    pp.shape = BM_PLASMA_CIC;
    pp.pusher = BM_PLASMA_BORIS;
    pp.q = -1.0f;
    pp.m = 1.0f;
    pp.dt = 0.5f;
    pp.c = 1.0f;
    pp.flags = BM_PLASMA_PUSH_GATHER;
    st->pp = pp;
    st->dp = (bm_plasma_deposit_params){g, BM_PLASMA_CIC, -0.02f, 0.5f, 0u, 0u};
    bm_plasma_em_params ep;
    memset(&ep, 0, sizeof ep);
    ep.grid = g;
    ep.shape = BM_PLASMA_CIC;
    ep.pusher = BM_PLASMA_BORIS;
    ep.q = -0.02f;
    ep.m = 0.02f;
    ep.dt = 0.5f;
    ep.c = 1.0f;
    ep.eps0 = 1.0f;
    ep.n_substeps = st->S;
    st->ep = ep;
    bm_plasma_es_params sp;
    memset(&sp, 0, sizeof sp);
    sp.grid = g;
    sp.shape = BM_PLASMA_CIC;
    sp.pusher = BM_PLASMA_BORIS;
    sp.q = -0.02f;
    sp.m = 0.02f;
    sp.dt = 0.2f;
    sp.c = 0.0f;
    sp.eps0 = 1.0f;
    sp.b_ext[2] = 0.3f;
    sp.n_substeps = st->S;
    st->sp = sp;
    bm_plasma_collide_params cp;
    memset(&cp, 0, sizeof cp);
    cp.grid = g;
    cp.q = 1.0f;
    cp.m = 1.0f;
    cp.weight = 1.0f;
    cp.dt = 0.1f;
    cp.eps0 = 1.0f;
    cp.coulomb_log = 0.0f;
    cp.seed = PVS_SEED;
    cp.step = 1u;
    st->cp = cp;
    double k0, c0;
    col_consts(&cp, &k0, &c0);
    st->col_k0 = (float)k0;
    st->col_c0 = (float)c0;
}

static void rand_pos(uint64_t *s, const pgeo *g, float *x)
{
    for (int a = 0; a < 3; a++) {
        x[a] = (float)(rng_u01(s) * g->len[a]);
        if (x[a] >= (float)g->len[a]) x[a] = 0.0f;
    }
}

static void pvs_fill(pvs_state *st, uint64_t seed)
{
    uint64_t s = seed;
    const pgeo *g = &st->pg;
    const uint32_t N = st->N;
    const size_t cells = st->cells;
    float **in = st->b_in;
    switch (st->kind) {
    case PK_GATHER:
    case PK_PUSH: {
        const int k = st->kind == PK_PUSH;
        for (uint32_t p = 0u; p < N; p++) rand_pos(&s, g, in[0] + 3u * p);
        if (k) {
            for (size_t i = 0u; i < 3u * (size_t)N; i++) {
                in[1][i] = (float)(0.1 * rng_normal(&s));
            }
        }
        for (size_t i = 0u; i < 3u * cells; i++) {
            in[1 + k][i] = (float)(0.1 * rng_sym(&s));
            in[2 + k][i] = (float)(0.2 * rng_sym(&s));
        }
        break;
    }
    case PK_DEPOSIT:
        for (uint32_t p = 0u; p < N; p++) {
            rand_pos(&s, g, in[0] + 3u * p);
            for (int a = 0; a < 3; a++) {
                double v = in[0][3u * p + a] + 0.45 * g->d[a] * rng_sym(&s);
                if (v < 0.0) v += g->len[a];
                if (v >= g->len[a]) v -= g->len[a];
                float f = (float)v;
                if (f >= (float)g->len[a]) f = 0.0f;
                in[1][3u * p + a] = f;
            }
        }
        break;
    case PK_EM:
    case PK_ES:
        for (uint32_t p = 0u; p < N; p++) rand_pos(&s, g, in[0] + 3u * p);
        for (size_t i = 0u; i < 3u * (size_t)N; i++) {
            in[1][i] = (float)(0.05 * rng_normal(&s));
        }
        for (uint32_t k = 2u; k < 5u; k++) {
            memset(in[k], 0, st->in_len[k] * sizeof(float));
        }
        if (st->kind == PK_EM) {
            for (size_t i = 0u; i < 3u * cells; i++) {
                in[2][i] = (float)(0.01 * rng_sym(&s));
                in[3][i] = (float)(0.01 * rng_sym(&s));
            }
        }
        break;
    case PK_COLLIDE: {
        // Sorted by cell: N/cells per cell, one more in the first N % cells.
        const uint32_t base = (uint32_t)(N / cells), rem = (uint32_t)(N % cells);
        size_t p = 0u;
        for (size_t c = 0u; c < cells; c++) {
            const size_t i = c % (size_t)g->n[0];
            const size_t j = (c / (size_t)g->n[0]) % (size_t)g->n[1];
            const size_t k = c / ((size_t)g->n[0] * g->n[1]);
            const size_t ii[3] = {i, j, k};
            const double drift = 0.1 * rng_sym(&s);
            const uint32_t cnt = base + (c < rem ? 1u : 0u);
            for (uint32_t q = 0u; q < cnt; q++, p++) {
                for (int a = 0; a < 3; a++) {
                    in[0][3u * p + a] =
                        (float)((ii[a] + 0.02 + 0.96 * rng_u01(&s)) * g->d[a]);
                }
                in[1][3u * p] = (float)(1.0 * rng_normal(&s) + drift);
                in[1][3u * p + 1u] = (float)(0.5 * rng_normal(&s));
                in[1][3u * p + 2u] = (float)(0.5 * rng_normal(&s));
            }
        }
        break;
    }
    }
}

static double *to_d(const float *a, size_t n)
{
    double *d = (double *)malloc(n * sizeof(double) + 8u);
    if (d == NULL) return NULL;
    for (size_t i = 0u; i < n; i++) d[i] = a[i];
    return d;
}

// The pure-double outputs from the (initial) inputs.
static bm_status pvs_refs(const pvs_state *st, double *ref[PVS_IO])
{
    const pgeo *g = &st->pg;
    const uint32_t N = st->N;
    const size_t cells = st->cells;
    double *din[PVS_IO] = {NULL, NULL, NULL, NULL, NULL};
    bm_status rc = BM_OK;
    for (uint32_t k = 0u; k < st->n_in; k++) {
        din[k] = to_d(is_step(st->kind) ? st->init[k] : st->b_in[k],
                      st->in_len[k]);
        if (din[k] == NULL) rc = BM_ERR_MEMORY;
    }
    if (rc != BM_OK) goto done;
    switch (st->kind) {
    case PK_GATHER: {
        double *x = din[0], *e = din[1], *b = din[2];
        double *ep = ref[0], *bp = ref[1];
        PVS_PAR({
            const uint64_t lo = part_lo(N, tid_), hi = part_lo(N, tid_ + 1u);
            for (uint64_t p = lo; p < hi; p++) {
                r_fields(g, e, b, NULL, x + 3u * p, 1, ep + 3u * p, bp + 3u * p);
            }
        });
        break;
    }
    case PK_PUSH: {
        memcpy(ref[0], din[0], 3u * (size_t)N * sizeof(double));
        memcpy(ref[1], din[1], 3u * (size_t)N * sizeof(double));
        r_push_all(g, N, ref[0], ref[1], NULL, din[2], din[3], NULL, 0,
                   st->pp.q, st->pp.m, st->pp.dt, st->pp.c);
        break;
    }
    case PK_DEPOSIT:
        memset(ref[0], 0, 3u * cells * sizeof(double));
        r_deposit(g, N, din[0], din[1], st->dp.q, st->dp.dt, 0, NULL, ref[0]);
        break;
    case PK_EM: {
        const bm_plasma_em_params *p = &st->ep;
        for (uint32_t k = 0u; k < 5u; k++) {
            memcpy(ref[k], din[k], st->in_len[k] * sizeof(double));
        }
        double *xo = (double *)malloc(3u * (size_t)N * sizeof(double) + 8u);
        if (xo == NULL) {
            rc = BM_ERR_MEMORY;
            break;
        }
        for (uint32_t s = 0u; s < p->n_substeps; s++) {
            r_push_all(g, N, ref[0], ref[1], xo, ref[2], ref[3], NULL, 0, p->q,
                       p->m, p->dt, p->c);
            memset(ref[4], 0, 3u * cells * sizeof(double));
            r_deposit(g, N, xo, ref[0], p->q, p->dt, 0, NULL, ref[4]);
            r_yee_b(g, ref[2], ref[3], 0.5 * p->dt);
            r_yee_e(g, ref[2], ref[3], ref[4], (double)p->c * p->c * p->dt,
                    (double)p->dt / p->eps0);
            r_yee_b(g, ref[2], ref[3], 0.5 * p->dt);
        }
        free(xo);
        break;
    }
    case PK_ES: {
        const bm_plasma_es_params *p = &st->sp;
        const double bu[3] = {p->b_ext[0], p->b_ext[1], p->b_ext[2]};
        for (uint32_t k = 0u; k < 5u; k++) {
            memcpy(ref[k], din[k], st->in_len[k] * sizeof(double));
        }
        double *re = (double *)malloc(cells * sizeof(double) + 8u);
        double *im = (double *)malloc(cells * sizeof(double) + 8u);
        if (re == NULL || im == NULL) {
            free(re);
            free(im);
            rc = BM_ERR_MEMORY;
            break;
        }
        for (uint32_t s = 0u; s < p->n_substeps; s++) {
            memset(ref[2], 0, cells * sizeof(double));
            r_deposit(g, N, NULL, ref[0], p->q, p->dt, 0, ref[2], NULL);
            r_poisson(g, ref[2], p->eps0, ref[3], re, im);
            r_grad(g, ref[3], ref[4]);
            r_push_all(g, N, ref[0], ref[1], NULL, ref[4], NULL, bu, 0, p->q,
                       p->m, p->dt, p->c);
        }
        free(re);
        free(im);
        break;
    }
    case PK_COLLIDE:
        memcpy(ref[0], din[1], 3u * (size_t)N * sizeof(double));
        r_collide(&st->cp, N, st->b_in[0], ref[0]);
        break;
    }
done:
    for (uint32_t k = 0u; k < PVS_IO; k++) free(din[k]);
    return rc;
}

static void pvs_work(const pvs_state *st, vs_pair *pair)
{
    const double N = st->N, c = (double)st->cells, S = st->S;
    const double fld = c * 3.0 * 4.0;
    const double push_b = N * 48.0 + 2.0 * fld;
    const double push_f = N * (6.0 * 8.0 * 2.0 + 80.0);
    const double dep_b = N * 24.0 + fld;
    const double dep_f = N * (27.0 * 3.0 * 8.0 + 60.0);
    const double yee_b = 3.0 * (3.0 * fld) + fld;
    const double yee_f = c * 3.0 * 3.0 * 6.0;
    const double lg = log2(c > 1.0 ? c : 2.0);
    switch (st->kind) {
    case PK_GATHER:
        pair->bytes = N * 36.0 + 2.0 * fld;
        pair->flops = N * (6.0 * 27.0 * 2.0 + 60.0);
        break;
    case PK_PUSH:
        pair->bytes = push_b;
        pair->flops = push_f;
        break;
    case PK_DEPOSIT:
        pair->bytes = dep_b;
        pair->flops = dep_f;
        break;
    case PK_EM:
        pair->bytes = S * (push_b + dep_b + yee_b);
        pair->flops = S * (push_f + dep_f + yee_f);
        break;
    case PK_ES:
        pair->bytes = S * (N * 36.0 + c * 4.0 * 2.0 + fld + push_b - fld);
        pair->flops = S * (N * 8.0 * 2.0 + 2.0 * 2.5 * c * lg + c * 6.0 +
                           push_f);
        break;
    case PK_COLLIDE:
        pair->bytes = N * 36.0;
        pair->flops = N * 0.5 * 90.0;
        break;
    }
}

static double pvs_trial(pvs_state *st, pvs_cand c, uint64_t verify_ns)
{
    if (verify_ns >= 500000000ull) return (double)verify_ns;
    const uint64_t w0 = bm_cpu_now_ns();
    int runs = 0;
    while (runs < 1 ||
           (bm_cpu_now_ns() - w0 < PVS_TRIAL_WARM_NS && runs < 3)) {
        if (run_base(st, c) != BM_OK) return INFINITY;
        runs++;
    }
    double s[PVS_TRIAL_SAMPLES];
    for (int r = 0; r < PVS_TRIAL_SAMPLES; r++) {
        const uint64_t t0 = bm_cpu_now_ns();
        if (run_base(st, c) != BM_OK) return INFINITY;
        s[r] = (double)(bm_cpu_now_ns() - t0);
    }
    qsort(s, PVS_TRIAL_SAMPLES, sizeof(double), cmp_double);
    return s[PVS_TRIAL_SAMPLES / 2];
}

static void trials_add(vs_pair *pair, size_t *pos, const char *name,
                       double ns)
{
    if (*pos + 32u >= sizeof pair->trials) return;
    int w = snprintf(pair->trials + *pos, sizeof pair->trials - *pos,
                     "%s%s=%.4g", *pos > 0u ? " " : "", name, ns);
    if (w > 0) {
        const size_t rem = sizeof pair->trials - *pos;
        *pos += (size_t)w < rem ? (size_t)w : rem - 1u;
    }
}

// Bytes the case holds: own is everything but MPSGraph (ours, the baseline
// copy, a step's initial state and check copy, the double reference and the
// double inputs it is built from, and the baselines' scratch); mpsg is
// MPSGraph's buffers plus the intermediates it allocates, per particle and
// per cell.
typedef struct pvs_bytes {
    uint64_t own, mpsg;
} pvs_bytes;

static pvs_bytes pvs_footprint(pvs_kind kind, uint64_t N, uint64_t cells,
                               uint64_t in_b, uint64_t out_b)
{
    // Peak footprint growth per particle between 262144 and 1048576
    // particles (bm vs --reps 1, /usr/bin/time -l), plus 15%.
    static const uint64_t per_p[6] = {1300u, 1650u, 1350u, 2350u, 1300u, 0u};
    pvs_bytes b;
    const uint64_t scratch =
        (uint64_t)PVS_THREADS * 12u * cells + 12u * N + 12u * cells +
        (uint64_t)PVS_THREADS * sizeof(vf_batch);
    if (!is_step(kind)) {
        b.own = 2u * in_b + 2u * out_b + 2u * out_b + 2u * in_b + scratch;
        b.mpsg = in_b + out_b + per_p[kind] * N + 64u * cells;
    } else {
        b.own = 4u * in_b + 2u * in_b + 2u * in_b + scratch;
        b.mpsg = 2u * in_b + per_p[kind] * N + 160u * cells;
    }
    return b;
}

// Buffers, graph, and arguments of the case's MPSGraph substep.
static bm_status pvs_mpsg_setup(pvs_state *st)
{
    const uint32_t N = st->N;
    const size_t cells = st->cells;
    MPSShape *s3 = @[ @(N), @3 ], *g3 = @[ @3, @(cells) ];
    MPSShape *g1 = @[ @(cells) ];
    for (uint32_t i = 0u; i < st->n_in; i++) {
        st->m_in[i] = alloc_shared(st->in_len[i] * sizeof(float));
        if (st->m_in[i] == nil) return BM_ERR_MEMORY;
        memcpy(st->m_in[i].contents,
               is_step(st->kind) ? st->init[i] : st->b_in[i],
               st->in_len[i] * sizeof(float));
    }
    if (!is_step(st->kind)) {
        for (uint32_t i = 0u; i < st->n_out; i++) {
            st->m_out[i] = alloc_shared(st->out_len[i] * sizeof(float));
            if (st->m_out[i] == nil) return BM_ERR_MEMORY;
        }
    }
    id<MTLBuffer> __strong *mi = st->m_in, *mo = st->m_out;
    switch (st->kind) {
    case PK_GATHER:
        build_gather(&st->bun, N, &st->pg);
        bundle_args(&st->bun, @[ td(mi[0], s3), td(mi[1], g3), td(mi[2], g3) ],
                    @[ td(mo[0], s3), td(mo[1], s3) ], &st->args[0]);
        return BM_OK;
    case PK_PUSH:
        build_push(&st->bun, N, &st->pg, &st->pp);
        bundle_args(&st->bun,
                    @[
                        td(mi[0], s3), td(mi[1], s3), td(mi[2], g3),
                        td(mi[3], g3)
                    ],
                    @[ td(mo[0], s3), td(mo[1], s3) ], &st->args[0]);
        return BM_OK;
    case PK_DEPOSIT:
        build_deposit(&st->bun, N, &st->pg, &st->dp);
        bundle_args(&st->bun, @[ td(mi[0], s3), td(mi[1], s3) ],
                    @[ td(mo[0], g3) ], &st->args[0]);
        return BM_OK;
    case PK_EM:
    case PK_ES: break;
    case PK_COLLIDE: return BM_ERR_UNSUPPORTED;
    }
    for (uint32_t i = 0u; i < st->n_in; i++) {
        st->m_alt[i] = alloc_shared(st->in_len[i] * sizeof(float));
        if (st->m_alt[i] == nil) return BM_ERR_MEMORY;
    }
    const int em = st->kind == PK_EM;
    if (em) {
        build_em(&st->bun, N, &st->pg, &st->ep);
    } else {
        build_es(&st->bun, N, &st->pg, &st->sp);
    }
    MPSShape *shp[PVS_IO] = {s3, s3, em ? g3 : g1, em ? g3 : g1, g3};
    for (uint32_t par = 0u; par < 2u; par++) {
        id<MTLBuffer> __strong *cur = par == 0u ? st->m_in : st->m_alt;
        id<MTLBuffer> __strong *nxt = par == 0u ? st->m_alt : st->m_in;
        NSArray<MPSGraphTensorData *> *in =
            em ? @[
                td(cur[0], s3), td(cur[1], s3), td(cur[2], g3), td(cur[3], g3)
            ]
               : @[ td(cur[0], s3), td(cur[1], s3) ];
        NSMutableArray<MPSGraphTensorData *> *out = [NSMutableArray array];
        for (uint32_t k = 0u; k < 5u; k++) [out addObject:td(nxt[k], shp[k])];
        bundle_args(&st->bun, in, out, &st->args[par]);
    }
    st->par = 0u;
    return BM_OK;
}

bm_status vs_plasma_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size)
{
    if (request == NULL || pair == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        bm_status ms = pvs_open_metal(message, message_size);
        if (ms != BM_OK) return ms;
        pvs_kind kind;
        uint32_t N = 0u, S = 1u;
        ms = pvs_parse(request, &kind, &N, &S, message, message_size);
        if (ms != BM_OK) return ms;
        const bm_plasma_grid grid = pvs_grid(N);
        const size_t cells = (size_t)grid.nx * grid.ny * grid.nz;
        const size_t m3 = 3u * (size_t)N, g3 = 3u * cells;
        size_t in_len[PVS_IO] = {0}, out_len[PVS_IO] = {0};
        int out_pos[PVS_IO] = {0};
        uint32_t n_in = 0u, n_out = 0u;
        switch (kind) {
        case PK_GATHER:
            n_in = 3u;
            n_out = 2u;
            in_len[0] = out_len[0] = out_len[1] = m3;
            in_len[1] = in_len[2] = g3;
            break;
        case PK_PUSH:
            n_in = 4u;
            n_out = 2u;
            in_len[0] = in_len[1] = out_len[0] = out_len[1] = m3;
            in_len[2] = in_len[3] = g3;
            out_pos[0] = 1;
            break;
        case PK_DEPOSIT:
            n_in = 2u;
            n_out = 1u;
            in_len[0] = in_len[1] = m3;
            out_len[0] = g3;
            break;
        case PK_EM:
            n_in = n_out = 5u;
            in_len[0] = in_len[1] = m3;
            in_len[2] = in_len[3] = in_len[4] = g3;
            memcpy(out_len, in_len, sizeof out_len);
            out_pos[0] = 1;
            break;
        case PK_ES:
            n_in = n_out = 5u;
            in_len[0] = in_len[1] = m3;
            in_len[2] = in_len[3] = cells;
            in_len[4] = g3;
            memcpy(out_len, in_len, sizeof out_len);
            out_pos[0] = 1;
            break;
        case PK_COLLIDE:
            n_in = 2u;
            n_out = 1u;
            in_len[0] = in_len[1] = out_len[0] = m3;
            break;
        }

        // Working-set guard before any allocation: MPSGraph runs only when
        // the whole case still fits under the cap with it.
        uint64_t in_b = 0u, out_b = 0u;
        for (uint32_t i = 0u; i < n_in; i++) in_b += in_len[i] * 4u;
        for (uint32_t i = 0u; i < n_out; i++) out_b += out_len[i] * 4u;
        const pvs_bytes fp = pvs_footprint(kind, N, cells, in_b, out_b);
        const uint64_t base = fp.own + PVS_OVERHEAD;
        const int mpsg_kind = kind != PK_COLLIDE;
        const int use_mpsg = mpsg_kind && base + fp.mpsg <= PVS_MAX_RAM;
        if (base > PVS_MAX_RAM) {
            snprintf(message, message_size,
                     "estimated working set %.2f GiB exceeds the 6 GiB cap",
                     (double)base / (double)(1ull << 30));
            return BM_ERR_RANGE;
        }

        pvs_state *st = (pvs_state *)calloc(1u, sizeof *st);
        if (st == NULL) return BM_ERR_MEMORY;
        st->kind = kind;
        st->N = N;
        st->S = S;
        st->grid = grid;
        st->cells = cells;
        st->pg = pgeo_of(&grid);
        st->fg = fgeo_of(&grid);
        st->n_in = n_in;
        st->n_out = n_out;
        memcpy(st->in_len, in_len, sizeof in_len);
        memcpy(st->out_len, out_len, sizeof out_len);
        memcpy(st->out_pos, out_pos, sizeof out_pos);
        pvs_params(st);

        int ok = 1;
        for (uint32_t i = 0u; i < n_in; i++) {
            st->b_in[i] = (float *)malloc(in_len[i] * sizeof(float) + 4u);
            st->o_in[i] = alloc_shared(in_len[i] * sizeof(float));
            ok = ok && st->b_in[i] != NULL && st->o_in[i] != nil;
            if (is_step(kind)) {
                st->init[i] = (float *)malloc(in_len[i] * sizeof(float) + 4u);
                ok = ok && st->init[i] != NULL;
            }
        }
        for (uint32_t i = 0u; i < n_out; i++) {
            if (is_step(kind)) {
                st->chk[i] = (float *)malloc(out_len[i] * sizeof(float) + 4u);
                ok = ok && st->chk[i] != NULL;
            } else {
                st->b_out[i] = (float *)malloc(out_len[i] * sizeof(float) + 4u);
                st->o_out[i] = alloc_shared(out_len[i] * sizeof(float));
                ok = ok && st->b_out[i] != NULL && st->o_out[i] != nil;
            }
        }
        if (kind == PK_DEPOSIT || kind == PK_EM || kind == PK_ES) {
            st->priv_len = (size_t)PVS_THREADS * (kind == PK_ES ? cells : g3);
            st->priv = (float *)malloc(st->priv_len * sizeof(float) + 4u);
            ok = ok && st->priv != NULL;
        }
        if (kind == PK_EM) {
            st->xo = (float *)malloc(m3 * sizeof(float) + 4u);
            ok = ok && st->xo != NULL;
        }
        if (kind == PK_ES) {
            st->fre = (float *)malloc(cells * sizeof(float) + 4u);
            st->fim = (float *)malloc(cells * sizeof(float) + 4u);
            st->green = (float *)malloc(cells * sizeof(float) + 4u);
            int lmax = 0;
            for (int a = 0; a < 3; a++) {
                st->lg[a] = 0;
                while ((1 << (st->lg[a] + 1)) <= st->pg.n[a]) st->lg[a]++;
                if (st->lg[a] > lmax) lmax = st->lg[a];
            }
            st->fft = vDSP_create_fftsetup((vDSP_Length)lmax, kFFTRadix2);
            ok = ok && st->fre != NULL && st->fim != NULL &&
                 st->green != NULL && st->fft != NULL;
            if (ok) {
                const pgeo *pg = &st->pg;
                for (int k = 0; k < pg->n[2]; k++)
                    for (int j = 0; j < pg->n[1]; j++)
                        for (int i = 0; i < pg->n[0]; i++) {
                            st->green[((size_t)k * pg->n[1] + j) * pg->n[0] +
                                      i] =
                                (float)green_at(pg, i, j, k, st->sp.eps0);
                        }
            }
        }
        if (kind == PK_COLLIDE) {
            st->vf = (vf_batch *)calloc(PVS_THREADS, sizeof(vf_batch));
            ok = ok && st->vf != NULL;
        }
        if (!ok) {
            pvs_release(st);
            snprintf(message, message_size, "buffer allocation failed");
            return BM_ERR_MEMORY;
        }
        const bm_plasma_mode mode =
            (kind == PK_GATHER || kind == PK_PUSH || kind == PK_COLLIDE)
                ? BM_PLASMA_HETERO
                : BM_PLASMA_GPU;
        ms = bm_gpu_plasma_create(BR(g_pvs_dev), BR(g_pvs_q), mode, &st->eng,
                                  message, message_size);
        if (ms != BM_OK) {
            pvs_release(st);
            return ms;
        }

        const uint64_t seed = PVS_SEED * 0x9E3779B97F4A7C15ull ^
                              ((uint64_t)kind << 56) ^ ((uint64_t)N << 8) ^ S;
        pvs_fill(st, seed);
        for (uint32_t i = 0u; i < n_in; i++) {
            if (is_step(kind)) {
                memcpy(st->init[i], st->b_in[i], in_len[i] * sizeof(float));
            }
            memcpy(st->o_in[i].contents, st->b_in[i],
                   in_len[i] * sizeof(float));
        }
        double *ref[PVS_IO] = {NULL, NULL, NULL, NULL, NULL};
        for (uint32_t k = 0u; k < n_out; k++) {
            ref[k] = (double *)malloc(out_len[k] * sizeof(double) + 8u);
            if (ref[k] == NULL) ms = BM_ERR_MEMORY;
        }
        if (ms == BM_OK) ms = pvs_refs(st, ref);
        if (ms != BM_OK) {
            for (uint32_t k = 0u; k < PVS_IO; k++) free(ref[k]);
            pvs_release(st);
            snprintf(message, message_size, "reference allocation failed");
            return ms;
        }

        ms = run_ours(st);
        if (ms != BM_OK) {
            snprintf(message, message_size, "ours failed: %s",
                     bm_status_str(ms));
            for (uint32_t k = 0u; k < PVS_IO; k++) free(ref[k]);
            pvs_release(st);
            return ms;
        }
        float *oo[PVS_IO];
        pvs_outs(st, 1, PC_GCD, oo);
        if (request->corrupt == VS_OURS) oo[0][0] = NAN;
        pvs_verify(st, oo, ref, &pair->check_pass[VS_OURS],
                   pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        if (use_mpsg) {
            ms = pvs_mpsg_setup(st);
            st->has_mpsg = ms == BM_OK;
            if (ms != BM_OK) {
                for (uint32_t k = 0u; k < PVS_IO; k++) free(ref[k]);
                pvs_release(st);
                snprintf(message, message_size, "MPSGraph setup failed");
                return ms;
            }
        }

        pvs_cand cands[PVS_MAX_CANDS];
        int nc = 0;
        if (kind == PK_ES) {
            cands[nc++] = PC_VDSP;
        } else {
            cands[nc++] = PC_GCD;
        }
        if (kind == PK_COLLIDE) cands[nc++] = PC_VFORCE;
        if (st->has_mpsg) {
            cands[nc++] = PC_MPSG_L1;
            cands[nc++] = PC_MPSG_L0;
            cands[nc++] = PC_MPSG_EX_L1;
            cands[nc++] = PC_MPSG_EX_L0;
        }

        double best_shown = INFINITY;
        int best = -1, best_pass = 0;
        char best_chk[160] = "no passing baseline";
        size_t tpos = 0u;
        pair->trials[0] = '\0';
        for (int ci = 0; ci < nc; ci++) {
            const pvs_cand c = cands[ci];
            pvs_reset(st, 0, c);
            const uint64_t v0 = bm_cpu_now_ns();
            const bm_status bs = run_base(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - v0;
            int c_pass = 0;
            char c_chk[160] = "failed";
            if (bs == BM_OK) {
                float *bo[PVS_IO];
                pvs_outs(st, 0, c, bo);
                if (request->corrupt == VS_BASE) bo[0][0] = NAN;
                pvs_verify(st, bo, ref, &c_pass, c_chk, sizeof c_chk);
            }
            double med = INFINITY;
            if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
                med = pvs_trial(st, c, verify_ns);
            }
            trials_add(pair, &tpos, pvs_cand_name(c), med);
            const double sh = isfinite(med) ? shown_4g(med) : INFINITY;
            if ((c_pass && (!best_pass || sh < best_shown)) || best < 0) {
                best_shown = sh;
                best = ci;
                best_pass = c_pass;
                snprintf(best_chk, sizeof best_chk, "%s", c_chk);
            }
        }
        if (mpsg_kind && !use_mpsg) {
            trials_add(pair, &tpos, "mpsg.skip.mem", INFINITY);
        }
        for (uint32_t k = 0u; k < PVS_IO; k++) free(ref[k]);

        st->base_cand = cands[best];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 pvs_cand_name(st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s",
                 best_chk);
        pvs_work(st, pair);
        pair->calls = 1u;
        pair->state = st;
        pair->sample = pvs_sample;
        pair->release = pvs_release;
        return BM_OK;
    }
}
