// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <baremetal/dg.h>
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
// Random data, allocation and comparisons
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

static void frand_fill(float *a, size_t n, uint64_t *s, double lo, double hi)
{
    for (size_t i = 0u; i < n; i++) a[i] = rng_f(s, lo, hi);
}

static double max_abs_f(const float *a, size_t n)
{
    double m = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double v = fabs((double)a[i]);
        if (!(v <= m)) m = v;
    }
    return m;
}

// max |a - b| / max |a| (NaN anywhere gives +inf).
static double rel_err_f(const float *a, const float *b, size_t n)
{
    double m = 0.0, d = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double x = (double)a[i], y = (double)b[i];
        if (!isfinite(x) || !isfinite(y)) return INFINITY;
        if (fabs(x) > m) m = fabs(x);
        if (fabs(x - y) > d) d = fabs(x - y);
    }
    return m > 0.0 ? d / m : d;
}

static double rel_err_df(const double *a, const float *b, size_t n)
{
    double m = 0.0, d = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double x = a[i], y = (double)b[i];
        if (!isfinite(x) || !isfinite(y)) return INFINITY;
        if (fabs(x) > m) m = fabs(x);
        if (fabs(x - y) > d) d = fabs(x - y);
    }
    return m > 0.0 ? d / m : d;
}

static int close_d(double a, double b, double rel, double abs_tol)
{
    if (!isfinite(a) || !isfinite(b)) return a == b;
    const double s = fabs(a) > fabs(b) ? fabs(a) : fabs(b);
    return fabs(a - b) <= rel * s + abs_tol;
}

// ---------------------------------------------------------------------------
// Meshes: a brick [0, L] of nex x ney x nez elements, each node at the GLL
// point of its element, optionally warped by a smooth periodic map so the
// metric terms are curvilinear and neighbors still share face nodes.
// ---------------------------------------------------------------------------

typedef struct mesh {
    bm_dg_mesh m;
    uint32_t np, nn, ne;
    double L[3], warp;
    double x[8], w[8], D[64];
    float *xyz, *g;
} mesh;

static void phys_point(const mesh *M, const double r[3], double out[3])
{
    const double sx = sin(2.0 * PI_D * r[0] / M->L[0]);
    const double sy = sin(2.0 * PI_D * r[1] / M->L[1]);
    const double sz = sin(2.0 * PI_D * r[2] / M->L[2]);
    out[0] = r[0] + M->warp * M->L[0] * sy * sz;
    out[1] = r[1] + M->warp * M->L[1] * sz * sx;
    out[2] = r[2] + M->warp * M->L[2] * sx * sy;
}

static void node_ref(const mesh *M, uint32_t e, uint32_t n, double r[3])
{
    const uint32_t ex = e % M->m.nex, ey = (e / M->m.nex) % M->m.ney,
                   ez = e / (M->m.nex * M->m.ney);
    const uint32_t i = n % M->np, j = (n / M->np) % M->np,
                   k = n / (M->np * M->np);
    const uint32_t ec[3] = {ex, ey, ez}, nc[3] = {i, j, k};
    const uint32_t ne[3] = {M->m.nex, M->m.ney, M->m.nez};
    for (int a = 0; a < 3; a++) {
        const double h = M->L[a] / (double)ne[a];
        r[a] = h * ((double)ec[a] + 0.5 * (M->x[nc[a]] + 1.0));
    }
}

static int mesh_make(mesh *M, uint32_t p, uint32_t nx, uint32_t ny,
                     uint32_t nz, double lx, double ly, double lz,
                     double warp)
{
    memset(M, 0, sizeof *M);
    M->m = (bm_dg_mesh){p, nx, ny, nz};
    M->np = p + 1u;
    M->nn = M->np * M->np * M->np;
    M->ne = nx * ny * nz;
    M->L[0] = lx;
    M->L[1] = ly;
    M->L[2] = lz;
    M->warp = warp;
    if (bm_dg_gll_f64(p, M->x, M->w, M->D) != BM_OK) return 1;
    M->xyz = fnew((size_t)M->ne * 3u * M->nn);
    M->g = fnew((size_t)M->ne * BM_DG_GEOM_ROWS * M->nn);
    for (uint32_t e = 0u; e < M->ne; e++) {
        for (uint32_t n = 0u; n < M->nn; n++) {
            double r[3], X[3];
            node_ref(M, e, n, r);
            phys_point(M, r, X);
            for (int a = 0; a < 3; a++) {
                M->xyz[((size_t)e * 3u + (size_t)a) * M->nn + n] = (float)X[a];
            }
        }
    }
    return bm_dg_geometry_f32(p, M->ne, M->xyz, M->g, 1u) != BM_OK;
}

static void mesh_free(mesh *M)
{
    free(M->xyz);
    free(M->g);
    M->xyz = M->g = NULL;
}

static double node_x(const mesh *M, uint32_t e, uint32_t n, int a)
{
    return (double)M->xyz[((size_t)e * 3u + (size_t)a) * M->nn + n];
}

static double geom_at(const mesh *M, uint32_t e, uint32_t row, uint32_t n)
{
    return (double)M->g[((size_t)e * BM_DG_GEOM_ROWS + row) * M->nn + n];
}

static double wq(const mesh *M, uint32_t n)
{
    return M->w[n % M->np] * M->w[(n / M->np) % M->np] *
           M->w[n / (M->np * M->np)];
}

// sum J w f over the mesh for component c of a [ne, nc, nn] field.
static double integral(const mesh *M, const float *f, uint32_t nc, uint32_t c)
{
    double s = 0.0;
    for (uint32_t e = 0u; e < M->ne; e++) {
        for (uint32_t n = 0u; n < M->nn; n++) {
            s += geom_at(M, e, 9u, n) * wq(M, n) *
                 (double)f[((size_t)e * nc + c) * M->nn + n];
        }
    }
    return s;
}

static double integral_abs(const mesh *M, const float *f, uint32_t nc,
                           uint32_t c)
{
    double s = 0.0;
    for (uint32_t e = 0u; e < M->ne; e++) {
        for (uint32_t n = 0u; n < M->nn; n++) {
            s += geom_at(M, e, 9u, n) * wq(M, n) *
                 fabs((double)f[((size_t)e * nc + c) * M->nn + n]);
        }
    }
    return s;
}

// D_a applied to the element field f (double) along reference axis a.
static double deriv_at(const mesh *M, const double *f, int a, uint32_t n)
{
    const uint32_t np = M->np;
    const uint32_t i = n % np, j = (n / np) % np, k = n / (np * np);
    const uint32_t row = a == 0 ? i : (a == 1 ? j : k);
    double s = 0.0;
    for (uint32_t m = 0u; m < np; m++) {
        const uint32_t idx = a == 0   ? (k * np + j) * np + m
                             : a == 1 ? (k * np + m) * np + i
                                      : (m * np + j) * np + i;
        s += M->D[row * np + m] * f[idx];
    }
    return s;
}

// Double reference of the volume operator from the same float inputs.
static void volume_ref(const mesh *M, const float *u, uint32_t nc,
                       const float vel[3], double *r)
{
    const uint32_t nn = M->nn;
    double *f = dnew(nn);
    for (uint32_t e = 0u; e < M->ne; e++) {
        for (uint32_t c = 0u; c < nc; c++) {
            const float *ue = u + ((size_t)e * nc + c) * nn;
            double *re = r + ((size_t)e * nc + c) * nn;
            for (uint32_t n = 0u; n < nn; n++) re[n] = 0.0;
            for (int a = 0; a < 3; a++) {
                for (uint32_t n = 0u; n < nn; n++) {
                    double ca = 0.0;
                    for (int b = 0; b < 3; b++) {
                        ca += geom_at(M, e, (uint32_t)(3 * a + b), n) *
                              (double)vel[b];
                    }
                    f[n] = ca * (double)ue[n];
                }
                for (uint32_t n = 0u; n < nn; n++) {
                    re[n] -= deriv_at(M, f, a, n);
                }
            }
            for (uint32_t n = 0u; n < nn; n++) re[n] /= geom_at(M, e, 9u, n);
        }
    }
    free(f);
}

static float *euler_state(const mesh *M, uint64_t seed, double amp)
{
    uint64_t s = seed;
    const uint32_t nn = M->nn;
    float *u = fnew((size_t)M->ne * 5u * nn);
    const double ph = rng_u01(&s) * 2.0 * PI_D;
    for (uint32_t e = 0u; e < M->ne; e++) {
        for (uint32_t n = 0u; n < nn; n++) {
            const double x = node_x(M, e, n, 0), y = node_x(M, e, n, 1),
                         z = node_x(M, e, n, 2);
            const double t = 2.0 * PI_D * (x / M->L[0] + y / M->L[1]) + ph;
            const double rho = 1.0 + amp * sin(t) * cos(2.0 * PI_D * z / M->L[2]);
            const double vx = 0.3 + amp * cos(t), vy = -0.2 + amp * sin(2.0 * t),
                         vz = 0.1 * cos(t);
            const double p = 1.0 + amp * cos(t + 0.3);
            float *ue = u + (size_t)e * 5u * nn + n;
            ue[0] = (float)rho;
            ue[nn] = (float)(rho * vx);
            ue[2u * nn] = (float)(rho * vy);
            ue[3u * nn] = (float)(rho * vz);
            ue[4u * nn] = (float)(p / 0.4 + 0.5 * rho * (vx * vx + vy * vy + vz * vz));
        }
    }
    return u;
}

static bm_dg_euler_params euler_params(const mesh *M, bm_dg_bc bx,
                                       bm_dg_bc by, bm_dg_bc bz,
                                       bm_dg_split sp, bm_dg_flux fl,
                                       float dt, uint32_t steps, float av)
{
    bm_dg_euler_params ep;
    memset(&ep, 0, sizeof ep);
    ep.mesh = M->m;
    ep.bc[0] = bx;
    ep.bc[1] = by;
    ep.bc[2] = bz;
    ep.gamma = 1.4f;
    ep.split = sp;
    ep.flux = fl;
    ep.dt = dt;
    ep.n_steps = steps;
    ep.av_max = av;
    ep.sensor_s0 = -4.0f;
    ep.sensor_kappa = 1.0f;
    ep.threads = 1u;
    return ep;
}

static bm_dg_acoustic_params acoustic_params(const mesh *M, bm_dg_bc bx,
                                             bm_dg_bc by, bm_dg_bc bz,
                                             bm_dg_flux fl, float dt,
                                             uint32_t steps)
{
    bm_dg_acoustic_params ap;
    memset(&ap, 0, sizeof ap);
    ap.mesh = M->m;
    ap.bc[0] = bx;
    ap.bc[1] = by;
    ap.bc[2] = bz;
    ap.flux = fl;
    ap.dt = dt;
    ap.n_steps = steps;
    ap.threads = 1u;
    return ap;
}

static bm_dg_sipg_params sipg_params(const mesh *M, bm_dg_bc bx, bm_dg_bc by,
                                     bm_dg_bc bz, float lambda, float tol,
                                     uint32_t iters)
{
    bm_dg_sipg_params sp;
    memset(&sp, 0, sizeof sp);
    sp.mesh = M->m;
    for (int a = 0; a < 3; a++) sp.length[a] = (float)M->L[a];
    sp.bc[0] = bx;
    sp.bc[1] = by;
    sp.bc[2] = bz;
    sp.lambda = lambda;
    sp.penalty = 2.0f;
    sp.max_iters = iters;
    sp.tol = tol;
    sp.threads = 1u;
    return sp;
}

// Acoustic energy 1/2 sum J w (p^2 / (rho c^2) + rho |v|^2).
static double acoustic_energy(const mesh *M, const float *q, const float *mat)
{
    const uint32_t nn = M->nn;
    double s = 0.0;
    for (uint32_t e = 0u; e < M->ne; e++) {
        const double rho = mat[2u * e], c = mat[2u * e + 1u];
        for (uint32_t n = 0u; n < nn; n++) {
            const float *qe = q + (size_t)e * 4u * nn + n;
            const double p = qe[0], vx = qe[nn], vy = qe[2u * nn],
                         vz = qe[3u * nn];
            s += geom_at(M, e, 9u, n) * wq(M, n) *
                 (p * p / (rho * c * c) + rho * (vx * vx + vy * vy + vz * vz));
        }
    }
    return 0.5 * s;
}

static double legendre(uint32_t k, double x)
{
    double p0 = 1.0, p1 = x;
    if (k == 0u) return p0;
    for (uint32_t n = 1u; n < k; n++) {
        const double p2 = ((2.0 * n + 1.0) * x * p1 - n * p0) / (n + 1.0);
        p0 = p1;
        p1 = p2;
    }
    return p1;
}

// ---------------------------------------------------------------------------
// Validators
// ---------------------------------------------------------------------------

static int test_validators(void)
{
    bm_dg_mesh m = {3u, 4u, 4u, 4u};
    CHECK(bm_dg_mesh_check(NULL) == BM_ERR_ARG, "mesh NULL");
    CHECK(bm_dg_mesh_check(&m) == BM_OK, "mesh ok");
    m.p = 0u;
    CHECK(bm_dg_mesh_check(&m) == BM_ERR_RANGE, "mesh p 0");
    m.p = 8u;
    CHECK(bm_dg_mesh_check(&m) == BM_ERR_RANGE, "mesh p 8");
    m = (bm_dg_mesh){1u, 0u, 1u, 1u};
    CHECK(bm_dg_mesh_check(&m) == BM_ERR_RANGE, "mesh dim 0");
    m = (bm_dg_mesh){1u, 1025u, 1u, 1u};
    CHECK(bm_dg_mesh_check(&m) == BM_ERR_RANGE, "mesh dim 1025");
    m = (bm_dg_mesh){1u, 128u, 128u, 128u};
    CHECK(bm_dg_mesh_check(&m) == BM_OK, "mesh 2^21 elements");
    m = (bm_dg_mesh){1u, 129u, 128u, 128u};
    CHECK(bm_dg_mesh_check(&m) == BM_ERR_RANGE, "mesh over 2^21");

    bm_dg_volume_params vp = {3u, 2u, {0.5f, -1.0f, 2.0f}, 0u, 0u};
    CHECK(bm_dg_volume_params_check(NULL) == BM_ERR_ARG, "volume NULL");
    CHECK(bm_dg_volume_params_check(&vp) == BM_OK, "volume ok");
    bm_dg_volume_params v2 = vp;
    v2.flags = 1u;
    CHECK(bm_dg_volume_params_check(&v2) == BM_ERR_ARG, "volume flags");
    v2 = vp;
    v2.n_comp = 0u;
    CHECK(bm_dg_volume_params_check(&v2) == BM_ERR_RANGE, "volume comps 0");
    v2.n_comp = 9u;
    CHECK(bm_dg_volume_params_check(&v2) == BM_ERR_RANGE, "volume comps 9");
    v2 = vp;
    v2.threads = 17u;
    CHECK(bm_dg_volume_params_check(&v2) == BM_ERR_RANGE, "volume threads");
    v2 = vp;
    v2.velocity[1] = 2.0e6f;
    CHECK(bm_dg_volume_params_check(&v2) == BM_ERR_RANGE, "volume speed");
    v2.velocity[2] = NAN;
    CHECK(bm_dg_volume_params_check(&v2) == BM_ERR_NONFINITE,
          "volume NaN beats range");

    mesh M;
    CHECK(mesh_make(&M, 2u, 2u, 2u, 3u, 1.0, 1.0, 1.0, 0.0) == 0, "mesh");
    bm_dg_sipg_params sp = sipg_params(&M, BM_DG_BC_PERIODIC,
                                       BM_DG_BC_DIRICHLET, BM_DG_BC_PERIODIC,
                                       0.0f, 1e-6f, 100u);
    CHECK(bm_dg_sipg_params_check(&sp) == BM_OK, "sipg ok");
    bm_dg_sipg_params s2 = sp;
    s2.bc[1] = BM_DG_BC_FREE;
    CHECK(bm_dg_sipg_params_check(&s2) == BM_ERR_ARG, "sipg bc");
    s2 = sp;
    s2.max_iters = 0u;
    CHECK(bm_dg_sipg_params_check(&s2) == BM_ERR_RANGE, "sipg iters 0");
    s2.max_iters = BM_DG_MAX_ITERS + 1u;
    CHECK(bm_dg_sipg_params_check(&s2) == BM_ERR_RANGE, "sipg iters max");
    s2 = sp;
    s2.length[0] = 1e-7f;
    CHECK(bm_dg_sipg_params_check(&s2) == BM_ERR_RANGE, "sipg length");
    s2.length[2] = INFINITY;
    CHECK(bm_dg_sipg_params_check(&s2) == BM_ERR_NONFINITE, "sipg length inf");
    s2 = sp;
    s2.lambda = -1.0f;
    CHECK(bm_dg_sipg_params_check(&s2) == BM_ERR_RANGE, "sipg lambda");
    s2 = sp;
    s2.penalty = 0.5f;
    CHECK(bm_dg_sipg_params_check(&s2) == BM_ERR_RANGE, "sipg penalty");
    s2 = sp;
    s2.tol = 1e-8f;
    CHECK(bm_dg_sipg_params_check(&s2) == BM_ERR_RANGE, "sipg tol small");
    s2.tol = 1.0f;
    CHECK(bm_dg_sipg_params_check(&s2) == BM_ERR_RANGE, "sipg tol 1");
    s2.tol = 0.0f;
    CHECK(bm_dg_sipg_params_check(&s2) == BM_OK, "sipg tol 0");
    s2.tol = NAN;
    CHECK(bm_dg_sipg_params_check(&s2) == BM_ERR_NONFINITE, "sipg tol NaN");
    s2 = sp;
    s2.mesh.nex = 1u;
    CHECK(bm_dg_sipg_params_check(&s2) == BM_ERR_RANGE, "sipg periodic 1");
    s2 = sp;
    s2.bc[1] = BM_DG_BC_PERIODIC;
    CHECK(bm_dg_sipg_params_check(&s2) == BM_ERR_RANGE,
          "sipg all periodic without lambda");
    s2.lambda = 0.5f;
    CHECK(bm_dg_sipg_params_check(&s2) == BM_OK, "sipg periodic lambda");
    s2.mesh = (bm_dg_mesh){7u, 128u, 128u, 128u};
    CHECK(bm_dg_sipg_params_check(&s2) == BM_ERR_RANGE, "sipg entries");

    bm_dg_acoustic_params ap = acoustic_params(
        &M, BM_DG_BC_PERIODIC, BM_DG_BC_RIGID, BM_DG_BC_ABSORBING,
        BM_DG_FLUX_UPWIND, 0.01f, 4u);
    CHECK(bm_dg_acoustic_params_check(&ap) == BM_OK, "acoustic ok");
    bm_dg_acoustic_params a2 = ap;
    a2.bc[0] = BM_DG_BC_DIRICHLET;
    CHECK(bm_dg_acoustic_params_check(&a2) == BM_ERR_ARG, "acoustic bc");
    a2 = ap;
    a2.flux = BM_DG_FLUX_RUSANOV;
    CHECK(bm_dg_acoustic_params_check(&a2) == BM_ERR_ARG, "acoustic flux");
    a2 = ap;
    a2.dt = 0.0f;
    CHECK(bm_dg_acoustic_params_check(&a2) == BM_ERR_RANGE, "acoustic dt 0");
    a2.dt = NAN;
    CHECK(bm_dg_acoustic_params_check(&a2) == BM_ERR_NONFINITE, "dt NaN");
    a2 = ap;
    a2.n_steps = 0u;
    CHECK(bm_dg_acoustic_params_check(&a2) == BM_ERR_RANGE, "steps 0");
    a2.n_steps = BM_DG_MAX_STEPS + 1u;
    CHECK(bm_dg_acoustic_params_check(&a2) == BM_ERR_RANGE, "steps max");

    bm_dg_euler_params ep =
        euler_params(&M, BM_DG_BC_PERIODIC, BM_DG_BC_RIGID,
                     BM_DG_BC_ABSORBING, BM_DG_SPLIT_KG, BM_DG_FLUX_HLL, 0.001f,
                     2u, 0.0f);
    CHECK(bm_dg_euler_params_check(&ep) == BM_OK, "euler ok");
    bm_dg_euler_params e2 = ep;
    e2.bc[0] = BM_DG_BC_FREE;
    CHECK(bm_dg_euler_params_check(&e2) == BM_ERR_ARG, "euler bc");
    e2 = ep;
    e2.split = (bm_dg_split)2;
    CHECK(bm_dg_euler_params_check(&e2) == BM_ERR_ARG, "euler split");
    e2 = ep;
    e2.flux = BM_DG_FLUX_CENTRAL;
    CHECK(bm_dg_euler_params_check(&e2) == BM_ERR_ARG, "euler flux");
    e2 = ep;
    e2.gamma = 1.0f;
    CHECK(bm_dg_euler_params_check(&e2) == BM_ERR_RANGE, "gamma 1");
    e2.gamma = 3.0f;
    CHECK(bm_dg_euler_params_check(&e2) == BM_OK, "gamma 3");
    e2.gamma = NAN;
    CHECK(bm_dg_euler_params_check(&e2) == BM_ERR_NONFINITE, "gamma NaN");
    e2 = ep;
    e2.av_max = -1.0f;
    CHECK(bm_dg_euler_params_check(&e2) == BM_ERR_RANGE, "av_max");
    e2 = ep;
    e2.sensor_s0 = 0.5f;
    CHECK(bm_dg_euler_params_check(&e2) == BM_ERR_RANGE, "s0");
    e2 = ep;
    e2.sensor_kappa = 0.0f;
    CHECK(bm_dg_euler_params_check(&e2) == BM_ERR_RANGE, "kappa");
    e2 = ep;
    e2.mesh.p = 3u;
    e2.av_max = 1.0f;
    e2.dt = 2.5f / 36.0f * 0.99f;
    CHECK(bm_dg_euler_params_check(&e2) == BM_OK, "av stability edge");
    e2.dt = 2.5f / 36.0f * 1.01f;
    CHECK(bm_dg_euler_params_check(&e2) == BM_ERR_RANGE, "av stability");

    bm_dg_filter_params fp = {3u, 2u, 36.0f, 8.0f, 1u, 1u, 1u, 0u};
    CHECK(bm_dg_filter_params_check(&fp) == BM_OK, "filter ok");
    bm_dg_filter_params f2 = fp;
    f2.cutoff = 3u;
    CHECK(bm_dg_filter_params_check(&f2) == BM_ERR_RANGE, "cutoff p");
    f2 = fp;
    f2.sensor_comp = 2u;
    CHECK(bm_dg_filter_params_check(&f2) == BM_ERR_RANGE, "sensor comp");
    f2 = fp;
    f2.alpha = 1001.0f;
    CHECK(bm_dg_filter_params_check(&f2) == BM_ERR_RANGE, "alpha");
    f2 = fp;
    f2.order = 0.5f;
    CHECK(bm_dg_filter_params_check(&f2) == BM_ERR_RANGE, "order");
    f2.alpha = NAN;
    CHECK(bm_dg_filter_params_check(&f2) == BM_ERR_NONFINITE,
          "filter NaN beats range");

    // Calls: NULL arrays, aliasing, element limits, inverted geometry.
    const size_t nn = M.nn, ne = M.ne;
    float *u = fnew(ne * 2u * nn), *r = fnew(ne * 2u * nn);
    vp.p = 2u;
    vp.threads = 1u;
    CHECK(bm_cpu_dg_volume_rhs_f32(M.ne, NULL, M.g, r, &vp, NULL) ==
              BM_ERR_ARG,
          "volume NULL u");
    CHECK(bm_cpu_dg_volume_rhs_f32(M.ne, u, M.g, u, &vp, NULL) == BM_ERR_ARG,
          "volume r aliases u");
    CHECK(bm_cpu_dg_volume_rhs_f32(BM_DG_MAX_ELEMS + 1u, u, M.g, r, &vp,
                                   NULL) == BM_ERR_RANGE,
          "volume elements");
    CHECK(bm_cpu_dg_volume_rhs_f32(0u, u, M.g, r, &vp, NULL) == BM_OK,
          "volume empty");
    bm_dg_filter_params fq = {2u, 2u, 1.0f, 4.0f, 0u, 0u, 1u, 0u};
    CHECK(bm_cpu_dg_modal_filter_f32(M.ne, u, u, NULL, &fq, NULL) == BM_OK,
          "filter in place");
    CHECK(bm_cpu_dg_modal_filter_f32(M.ne, u, r, u, &fq, NULL) == BM_ERR_ARG,
          "filter sensor aliases u");
    float *xyz = fdup(M.xyz, ne * 3u * nn), *g = fnew(ne * 10u * nn);
    for (size_t n = 0u; n < nn; n++) xyz[n] = -xyz[n];
    CHECK(bm_dg_geometry_f32(2u, M.ne, xyz, g, 1u) == BM_ERR_RANGE,
          "inverted element");
    xyz[nn + 1u] = NAN;
    CHECK(bm_dg_geometry_f32(2u, M.ne, xyz, g, 1u) == BM_ERR_NONFINITE,
          "geometry NaN beats range");
    free(xyz);
    free(g);
    free(u);
    free(r);
    mesh_free(&M);
    return 0;
}

// ---------------------------------------------------------------------------
// Basis: GLL quadrature, differentiation, Legendre transform, metrics
// ---------------------------------------------------------------------------

static int test_basis(void)
{
    for (uint32_t p = 1u; p <= BM_DG_MAX_P; p++) {
        const uint32_t np = p + 1u;
        double x[8], w[8], D[64], V[64], Vi[64];
        CHECK(bm_dg_gll_f64(p, x, w, D) == BM_OK, "gll p=%u", p);
        CHECK(bm_dg_legendre_f64(p, V, Vi) == BM_OK, "legendre p=%u", p);
        CHECK(x[0] == -1.0 && x[p] == 1.0, "endpoints p=%u", p);
        for (uint32_t i = 0u; i < np; i++) {
            CHECK(fabs(x[i] + x[p - i]) < 1e-15, "symmetry p=%u", p);
            if (i > 0u) CHECK(x[i] > x[i - 1u], "order p=%u", p);
        }
        for (uint32_t k = 0u; k <= 2u * p - 1u; k++) {
            double q = 0.0;
            for (uint32_t i = 0u; i < np; i++) q += w[i] * pow(x[i], (double)k);
            const double ex = (k % 2u) ? 0.0 : 2.0 / (double)(k + 1u);
            CHECK(fabs(q - ex) < 1e-14, "quadrature p=%u k=%u err %.3g", p, k,
                  q - ex);
        }
        for (uint32_t k = 0u; k <= p; k++) {
            for (uint32_t i = 0u; i < np; i++) {
                double d = 0.0, sum = 0.0;
                for (uint32_t j = 0u; j < np; j++) {
                    d += D[i * np + j] * pow(x[j], (double)k);
                    sum += D[i * np + j];
                }
                const double ex = k ? (double)k * pow(x[i], (double)k - 1.0) : 0.0;
                CHECK(fabs(d - ex) < 1e-11 * (1.0 + p * p), "D p=%u k=%u", p, k);
                CHECK(fabs(sum) < 1e-14, "D rows sum to 0 p=%u", p);
            }
        }
        for (uint32_t i = 0u; i < np; i++) {
            for (uint32_t k = 0u; k < np; k++) {
                CHECK(fabs(V[i * np + k] - legendre(k, x[i])) < 1e-13,
                      "V p=%u", p);
                double s = 0.0;
                for (uint32_t j = 0u; j < np; j++) {
                    s += V[i * np + j] * Vi[j * np + k];
                }
                CHECK(fabs(s - (i == k ? 1.0 : 0.0)) < 1e-12, "V Vi p=%u", p);
            }
        }
    }
    CHECK(bm_dg_gll_f64(0u, NULL, NULL, NULL) == BM_ERR_RANGE, "gll p 0");
    CHECK(bm_dg_gll_f64(8u, NULL, NULL, NULL) == BM_ERR_RANGE, "gll p 8");

    // Affine brick: constant metric terms h_b h_c / 4 and J = h^3 / 8.
    mesh M;
    CHECK(mesh_make(&M, 3u, 2u, 4u, 5u, 2.0, 1.0, 0.5, 0.0) == 0, "mesh");
    const double h[3] = {1.0, 0.25, 0.1};
    for (uint32_t e = 0u; e < M.ne; e++) {
        for (uint32_t n = 0u; n < M.nn; n++) {
            for (int a = 0; a < 3; a++) {
                for (int b = 0; b < 3; b++) {
                    const double ex =
                        a == b ? h[(a + 1) % 3] * h[(a + 2) % 3] / 4.0 : 0.0;
                    CHECK(fabs(geom_at(&M, e, (uint32_t)(3 * a + b), n) - ex) <
                              1e-6 * (1.0 + ex),
                          "affine metric %d%d", a, b);
                }
            }
            CHECK(fabs(geom_at(&M, e, 9u, n) - h[0] * h[1] * h[2] / 8.0) <
                      1e-8,
                  "affine J");
        }
    }
    // Multi-threaded geometry on worker pool stacks (p=3 and p=7) must match
    // single-threaded output bit-for-bit without overflowing worker stacks.
    float *g_mt = fnew((size_t)M.ne * BM_DG_GEOM_ROWS * M.nn);
    CHECK(bm_dg_geometry_f32(3u, M.ne, M.xyz, g_mt, 0u) == BM_OK,
          "mt geom p=3");
    CHECK(memcmp(g_mt, M.g, (size_t)M.ne * BM_DG_GEOM_ROWS * M.nn * 4u) == 0,
          "mt geom p=3 bit-exact");
    free(g_mt);
    mesh_free(&M);

    mesh M7;
    CHECK(mesh_make(&M7, 7u, 4u, 2u, 4u, 1.2, 0.9, 1.1, 0.02) == 0, "mesh p=7");
    float *g7 = fnew((size_t)M7.ne * BM_DG_GEOM_ROWS * M7.nn);
    CHECK(bm_dg_geometry_f32(7u, M7.ne, M7.xyz, g7, 0u) == BM_OK,
          "mt geom p=7");
    CHECK(memcmp(g7, M7.g, (size_t)M7.ne * BM_DG_GEOM_ROWS * M7.nn * 4u) == 0,
          "mt geom p=7 bit-exact");
    free(g7);
    mesh_free(&M7);
    return 0;
}

// ---------------------------------------------------------------------------
// Free stream and the volume operator against double references
// ---------------------------------------------------------------------------

static int test_free_stream(void)
{
    for (uint32_t p = 1u; p <= BM_DG_MAX_P; p++) {
        mesh M;
        CHECK(mesh_make(&M, p, 3u, 2u, 2u, 1.0, 1.0, 1.0, 0.03) == 0, "mesh");
        const size_t nn = M.nn, ne = M.ne;
        float *u = fnew(ne * nn), *r = fnew(ne * nn);
        for (size_t i = 0u; i < ne * nn; i++) u[i] = 1.7f;
        bm_dg_volume_params vp = {p, 1u, {0.3f, -0.7f, 1.1f}, 1u, 0u};
        bm_dg_info info;
        CHECK(bm_cpu_dg_volume_rhs_f32(M.ne, u, M.g, r, &vp, &info) == BM_OK,
              "volume p=%u", p);
        // |a| u / h ~ 10: rounding of the metric identities only.
        CHECK(max_abs_f(r, ne * nn) < 2e-5 * 10.0 * (p * p),
              "volume free stream p=%u max %.3g", p, max_abs_f(r, ne * nn));
        free(u);
        free(r);

        float *q = fnew(ne * 4u * nn), *qr = fnew(ne * 4u * nn);
        float *mat = fnew(ne * 2u);
        for (size_t e = 0u; e < ne; e++) {
            for (size_t n = 0u; n < nn; n++) q[e * 4u * nn + n] = 2.5f;
        }
        for (size_t e = 0u; e < ne; e++) {
            mat[2u * e] = 1.3f;
            mat[2u * e + 1u] = 0.8f;
        }
        bm_dg_acoustic_params ap =
            acoustic_params(&M, BM_DG_BC_PERIODIC, BM_DG_BC_PERIODIC,
                            BM_DG_BC_PERIODIC, BM_DG_FLUX_UPWIND, 1.0f, 1u);
        CHECK(bm_cpu_dg_acoustic_rhs_f32(q, mat, M.g, qr, &ap, NULL) == BM_OK,
              "acoustic p=%u", p);
        CHECK(max_abs_f(qr, ne * 4u * nn) < 1e-3 * (p * p),
              "acoustic free stream p=%u max %.3g", p,
              max_abs_f(qr, ne * 4u * nn));
        free(q);
        free(qr);
        free(mat);

        float *eu = fnew(ne * 5u * nn), *er = fnew(ne * 5u * nn);
        for (size_t e = 0u; e < ne; e++) {
            for (size_t n = 0u; n < nn; n++) {
                float *ue = eu + e * 5u * nn + n;
                ue[0] = 1.2f;
                ue[nn] = 1.2f * 0.4f;
                ue[2u * nn] = -1.2f * 0.3f;
                ue[3u * nn] = 1.2f * 0.2f;
                ue[4u * nn] = (float)(1.0 / 0.4 + 0.5 * 1.2 * 0.29);
            }
        }
        for (int fl = 0; fl < 2; fl++) {
            for (int sp = 0; sp < 2; sp++) {
                bm_dg_euler_params ep = euler_params(
                    &M, BM_DG_BC_PERIODIC, BM_DG_BC_PERIODIC,
                    BM_DG_BC_PERIODIC, (bm_dg_split)sp,
                    fl ? BM_DG_FLUX_HLL : BM_DG_FLUX_RUSANOV, 1e-3f, 1u, 0.0f);
                CHECK(bm_cpu_dg_euler_rhs_f32(eu, M.g, er, &ep, NULL) == BM_OK,
                      "euler p=%u", p);
                CHECK(max_abs_f(er, ne * 5u * nn) < 2e-3 * (p * p),
                      "euler free stream p=%u flux %d split %d max %.3g", p,
                      fl, sp, max_abs_f(er, ne * 5u * nn));
            }
        }
        free(eu);
        free(er);
        mesh_free(&M);
    }
    return 0;
}

static int test_volume_reference(void)
{
    uint64_t s = 145u;
    for (uint32_t p = 1u; p <= BM_DG_MAX_P; p++) {
        mesh M;
        CHECK(mesh_make(&M, p, 3u, 3u, 2u, 1.0, 1.5, 0.8, 0.03) == 0, "mesh");
        const uint32_t nc = 3u;
        const size_t N = (size_t)M.ne * nc * M.nn;
        float *u = fnew(N), *r = fnew(N);
        double *ref = dnew(N);
        frand_fill(u, N, &s, -1.0, 1.0);
        bm_dg_volume_params vp = {p, nc, {0.4f, -0.9f, 1.3f}, 1u, 0u};
        bm_dg_info info;
        CHECK(bm_cpu_dg_volume_rhs_f32(M.ne, u, M.g, r, &vp, &info) == BM_OK,
              "volume p=%u", p);
        volume_ref(&M, u, nc, vp.velocity, ref);
        const double err = rel_err_df(ref, r, N);
        CHECK(err < 3e-6, "volume vs double p=%u err %.3g", p, err);
        double t0 = 0.0, mx = 0.0;
        for (uint32_t c = 0u; c < nc; c++) t0 += integral(&M, r, nc, c);
        mx = max_abs_f(r, N);
        double sc = 0.0;
        for (uint32_t c = 0u; c < nc; c++) sc += integral_abs(&M, r, nc, c);
        CHECK(close_d(info.totals[0], t0, 0.0, 1e-5 * sc), "totals[0] p=%u", p);
        CHECK(info.totals[1] == mx, "totals[1] p=%u", p);
        CHECK(info.cpu_elems == M.ne && info.gpu_elems == 0u, "elems");

        // Exact on polynomials of degree p on an affine mesh.
        mesh A;
        CHECK(mesh_make(&A, p, 2u, 2u, 2u, 1.0, 1.0, 1.0, 0.0) == 0, "mesh");
        const size_t NA = (size_t)A.ne * A.nn;
        float *ua = fnew(NA), *ra = fnew(NA);
        double *ex = dnew(NA);
        for (uint32_t e = 0u; e < A.ne; e++) {
            for (uint32_t n = 0u; n < A.nn; n++) {
                const double x = node_x(&A, e, n, 0), y = node_x(&A, e, n, 1),
                             z = node_x(&A, e, n, 2);
                const double fx = pow(x, p), fy = pow(y, p - 1u), fz = z;
                ua[(size_t)e * A.nn + n] = (float)(fx + fy + fz);
                ex[(size_t)e * A.nn + n] =
                    -(0.4 * p * pow(x, p - 1.0) +
                      (p > 1u ? -0.9 * (p - 1.0) * pow(y, p - 2.0) : 0.0) +
                      1.3);
            }
        }
        bm_dg_volume_params v1 = {p, 1u, {0.4f, -0.9f, 1.3f}, 1u, 0u};
        CHECK(bm_cpu_dg_volume_rhs_f32(A.ne, ua, A.g, ra, &v1, NULL) == BM_OK,
              "affine p=%u", p);
        const double ea = rel_err_df(ex, ra, NA);
        CHECK(ea < 2e-5, "polynomial exactness p=%u err %.3g", p, ea);
        free(ua);
        free(ra);
        free(ex);
        mesh_free(&A);
        free(u);
        free(r);
        free(ref);
        mesh_free(&M);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// SIPG
// ---------------------------------------------------------------------------

// Dense Cholesky solve in double (n small).
static int chol_solve(double *A, double *b, int n)
{
    for (int j = 0; j < n; j++) {
        double d = A[j * n + j];
        for (int k = 0; k < j; k++) d -= A[j * n + k] * A[j * n + k];
        if (!(d > 0.0)) return 1;
        d = sqrt(d);
        A[j * n + j] = d;
        for (int i = j + 1; i < n; i++) {
            double s = A[i * n + j];
            for (int k = 0; k < j; k++) s -= A[i * n + k] * A[j * n + k];
            A[i * n + j] = s / d;
        }
    }
    for (int i = 0; i < n; i++) {
        double s = b[i];
        for (int k = 0; k < i; k++) s -= A[i * n + k] * b[k];
        b[i] = s / A[i * n + i];
    }
    for (int i = n - 1; i >= 0; i--) {
        double s = b[i];
        for (int k = i + 1; k < n; k++) s -= A[k * n + i] * b[k];
        b[i] = s / A[i * n + i];
    }
    return 0;
}

static int test_sipg(void)
{
    uint64_t s = 1450u;
    // Symmetry and positivity, every p, mixed boundaries, kappa jumps.
    for (uint32_t p = 1u; p <= BM_DG_MAX_P; p++) {
        mesh M;
        CHECK(mesh_make(&M, p, 3u, 2u, 2u, 1.0, 0.7, 1.4, 0.0) == 0, "mesh");
        const size_t N = (size_t)M.ne * M.nn;
        float *k = fnew(M.ne), *u = fnew(N), *v = fnew(N), *au = fnew(N),
              *av = fnew(N);
        frand_fill(k, M.ne, &s, 0.1, 10.0);
        frand_fill(u, N, &s, -1.0, 1.0);
        frand_fill(v, N, &s, -1.0, 1.0);
        bm_dg_sipg_params sp = sipg_params(&M, BM_DG_BC_PERIODIC,
                                           BM_DG_BC_DIRICHLET,
                                           BM_DG_BC_PERIODIC, 0.0f, 0.0f, 1u);
        CHECK(bm_cpu_dg_sipg_apply_f32(k, u, au, &sp) == BM_OK, "apply");
        CHECK(bm_cpu_dg_sipg_apply_f32(k, v, av, &sp) == BM_OK, "apply");
        double a = 0.0, b = 0.0, c = 0.0, sc = 0.0;
        for (size_t i = 0u; i < N; i++) {
            a += (double)au[i] * v[i];
            b += (double)u[i] * av[i];
            c += (double)au[i] * u[i];
            sc += fabs((double)au[i] * v[i]);
        }
        CHECK(fabs(a - b) < 1e-6 * sc, "symmetry p=%u %.3g", p,
              fabs(a - b) / sc);
        CHECK(c > 0.0, "positive p=%u", p);
        free(k);
        free(u);
        free(v);
        free(au);
        free(av);
        mesh_free(&M);
    }

    // Dense parity on 54 unknowns.
    {
        mesh M;
        CHECK(mesh_make(&M, 2u, 2u, 1u, 1u, 1.0, 0.6, 0.9, 0.0) == 0, "mesh");
        const int n = (int)(M.ne * M.nn);
        float *k = fnew(M.ne), *e = fnew((size_t)n), *col = fnew((size_t)n),
              *f = fnew((size_t)n), *u = fnew((size_t)n);
        k[0] = 1.0f;
        k[1] = 3.0f;
        bm_dg_sipg_params sp =
            sipg_params(&M, BM_DG_BC_PERIODIC, BM_DG_BC_DIRICHLET,
                        BM_DG_BC_DIRICHLET, 0.5f, 1e-7f, 500u);
        double *A = dnew((size_t)n * n), *rhs = dnew((size_t)n);
        for (int j = 0; j < n; j++) {
            memset(e, 0, (size_t)n * 4u);
            e[j] = 1.0f;
            CHECK(bm_cpu_dg_sipg_apply_f32(k, e, col, &sp) == BM_OK, "apply");
            for (int i = 0; i < n; i++) A[i * n + j] = col[i];
        }
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < i; j++) {
                const double m = 0.5 * (A[i * n + j] + A[j * n + i]);
                CHECK(fabs(A[i * n + j] - A[j * n + i]) <
                          1e-5 * (fabs(m) + 1e-3),
                      "dense symmetry");
                A[i * n + j] = A[j * n + i] = m;
            }
        }
        frand_fill(f, (size_t)n, &s, -1.0, 1.0);
        for (int i = 0; i < n; i++) {
            rhs[i] = geom_at(&M, (uint32_t)i / M.nn, 9u, (uint32_t)i % M.nn) *
                     wq(&M, (uint32_t)i % M.nn) * (double)f[i];
        }
        double bb = 0.0;
        for (int i = 0; i < n; i++) bb += rhs[i] * rhs[i];
        CHECK(chol_solve(A, rhs, n) == 0, "dense SPD");
        bm_dg_info info;
        CHECK(bm_cpu_dg_sipg_solve_f32(k, f, u, &sp, &info) == BM_OK, "solve");
        const double err = rel_err_df(rhs, u, (size_t)n);
        CHECK(err < 1e-5, "dense parity err %.3g", err);
        CHECK(info.events == 1u && info.residual <= 1e-7f &&
                  info.iterations > 0u && info.iterations <= 500u,
              "info it %u res %g", info.iterations, info.residual);
        CHECK(close_d(info.totals[0], bb, 1e-6, 0.0), "|Mf|^2");
        double ub = 0.0;
        for (int i = 0; i < n; i++) {
            ub += (double)u[i] * (geom_at(&M, (uint32_t)i / M.nn, 9u,
                                          (uint32_t)i % M.nn) *
                                  wq(&M, (uint32_t)i % M.nn) * (double)f[i]);
        }
        CHECK(close_d(info.totals[2], ub, 1e-5, 0.0), "u.Mf");
        free(A);
        free(rhs);
        free(k);
        free(e);
        free(col);
        free(f);
        free(u);
        mesh_free(&M);
    }

    // Manufactured solution: exponential convergence in p.
    double errs[8] = {0};
    for (uint32_t p = 1u; p <= 6u; p++) {
        mesh M;
        CHECK(mesh_make(&M, p, 2u, 2u, 2u, 1.0, 1.0, 1.0, 0.0) == 0, "mesh");
        const size_t N = (size_t)M.ne * M.nn;
        float *k = fnew(M.ne), *f = fnew(N), *u = fnew(N);
        double *ex = dnew(N);
        for (uint32_t e = 0u; e < M.ne; e++) k[e] = 1.0f;
        for (uint32_t e = 0u; e < M.ne; e++) {
            for (uint32_t n = 0u; n < M.nn; n++) {
                const double v = sin(PI_D * node_x(&M, e, n, 0)) *
                                 sin(PI_D * node_x(&M, e, n, 1)) *
                                 sin(PI_D * node_x(&M, e, n, 2));
                ex[(size_t)e * M.nn + n] = v;
                f[(size_t)e * M.nn + n] = (float)((3.0 * PI_D * PI_D + 1.0) * v);
            }
        }
        bm_dg_sipg_params sp =
            sipg_params(&M, BM_DG_BC_DIRICHLET, BM_DG_BC_DIRICHLET,
                        BM_DG_BC_DIRICHLET, 1.0f, 1e-7f, 2000u);
        bm_dg_info info;
        CHECK(bm_cpu_dg_sipg_solve_f32(k, f, u, &sp, &info) == BM_OK,
              "solve p=%u", p);
        double m = 0.0;
        for (size_t i = 0u; i < N; i++) {
            const double d = fabs(ex[i] - (double)u[i]);
            if (d > m) m = d;
        }
        errs[p] = m;
        free(k);
        free(f);
        free(u);
        free(ex);
        mesh_free(&M);
    }
    CHECK(errs[3] < errs[1] / 10.0 && errs[5] < errs[3] / 10.0 &&
              errs[2] < 0.1 && errs[4] < errs[2] / 20.0 &&
              errs[6] < errs[4] / 5.0 && errs[6] < 1e-4,
          "p-convergence %.3g %.3g %.3g %.3g %.3g %.3g", errs[1], errs[2],
          errs[3], errs[4], errs[5], errs[6]);

    // M f = 0 zeroes u at 0 iterations; tol = 0 runs max_iters; statuses.
    {
        mesh M;
        CHECK(mesh_make(&M, 2u, 2u, 2u, 2u, 1.0, 1.0, 1.0, 0.0) == 0, "mesh");
        const size_t N = (size_t)M.ne * M.nn;
        float *k = fnew(M.ne), *f = fnew(N), *u = fnew(N);
        for (uint32_t e = 0u; e < M.ne; e++) k[e] = 1.0f;
        frand_fill(u, N, &s, -1.0, 1.0);
        bm_dg_sipg_params sp =
            sipg_params(&M, BM_DG_BC_DIRICHLET, BM_DG_BC_PERIODIC,
                        BM_DG_BC_PERIODIC, 0.0f, 1e-6f, 50u);
        bm_dg_info info;
        CHECK(bm_cpu_dg_sipg_solve_f32(k, f, u, &sp, &info) == BM_OK, "zero");
        CHECK(max_abs_f(u, N) == 0.0 && info.iterations == 0u &&
                  info.events == 1u && info.residual == 0.0f,
              "zero rhs");
        frand_fill(f, N, &s, -1.0, 1.0);
        sp.tol = 0.0f;
        sp.max_iters = 5u;
        CHECK(bm_cpu_dg_sipg_solve_f32(k, f, u, &sp, &info) == BM_OK, "tol 0");
        CHECK(info.iterations == 5u && info.events == 0u, "tol 0 runs all");
        k[3] = 0.0f;
        CHECK(bm_cpu_dg_sipg_solve_f32(k, f, u, &sp, &info) == BM_ERR_RANGE,
              "kappa 0");
        f[7] = NAN;
        CHECK(bm_cpu_dg_sipg_solve_f32(k, f, u, &sp, &info) ==
                  BM_ERR_NONFINITE,
              "NaN beats range");
        free(k);
        free(f);
        free(u);
        mesh_free(&M);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Acoustics
// ---------------------------------------------------------------------------

static double acoustic_rate_scale(const mesh *M, const float *q,
                                  const float *mat, const float *r)
{
    const uint32_t nn = M->nn;
    double s = 0.0;
    for (uint32_t e = 0u; e < M->ne; e++) {
        const double rho = mat[2u * e], c = mat[2u * e + 1u];
        for (uint32_t n = 0u; n < nn; n++) {
            const size_t b = (size_t)e * 4u * nn + n;
            double t = fabs((double)q[b] * r[b]) / (rho * c * c);
            for (int d = 1; d <= 3; d++) {
                t += rho * fabs((double)q[b + d * nn] * r[b + d * nn]);
            }
            s += geom_at(M, e, 9u, n) * wq(M, n) * t;
        }
    }
    return s;
}

static int test_acoustic(void)
{
    uint64_t s = 1451u;
    for (uint32_t p = 1u; p <= BM_DG_MAX_P; p += 2u) {
        mesh M;
        CHECK(mesh_make(&M, p, 3u, 2u, 3u, 1.0, 0.8, 1.2, 0.0) == 0, "mesh");
        const size_t N = (size_t)M.ne * 4u * M.nn;
        float *q = fnew(N), *r = fnew(N), *mat = fnew(2u * M.ne);
        frand_fill(q, N, &s, -1.0, 1.0);
        for (uint32_t e = 0u; e < M.ne; e++) {
            mat[2u * e] = rng_f(&s, 0.5, 2.0);
            mat[2u * e + 1u] = rng_f(&s, 0.5, 2.0);
        }
        static const bm_dg_bc walls[3][3] = {
            {BM_DG_BC_PERIODIC, BM_DG_BC_PERIODIC, BM_DG_BC_PERIODIC},
            {BM_DG_BC_FREE, BM_DG_BC_RIGID, BM_DG_BC_PERIODIC},
            {BM_DG_BC_ABSORBING, BM_DG_BC_PERIODIC, BM_DG_BC_RIGID}};
        for (int wc = 0; wc < 3; wc++) {
            for (int fl = 0; fl < 2; fl++) {
                bm_dg_acoustic_params ap = acoustic_params(
                    &M, walls[wc][0], walls[wc][1], walls[wc][2],
                    fl ? BM_DG_FLUX_UPWIND : BM_DG_FLUX_CENTRAL, 1.0f, 1u);
                bm_dg_info info;
                CHECK(bm_cpu_dg_acoustic_rhs_f32(q, mat, M.g, r, &ap, &info) ==
                          BM_OK,
                      "rhs");
                const double E = acoustic_energy(&M, q, mat);
                const double sc = acoustic_rate_scale(&M, q, mat, r);
                CHECK(close_d(info.totals[0], E, 1e-6, 0.0), "energy");
                if (fl == 0 && wc < 2) {
                    CHECK(fabs(info.totals[1]) < 2e-6 * sc,
                          "central conserves p=%u walls %d rate %.3g / %.3g",
                          p, wc, info.totals[1], sc);
                } else {
                    CHECK(info.totals[1] < -1e-3 * sc,
                          "dissipates p=%u walls %d flux %d rate %.3g", p, wc,
                          fl, info.totals[1]);
                }
            }
        }
        // A central step on a periodic box keeps the energy.
        bm_dg_acoustic_params ap = acoustic_params(
            &M, BM_DG_BC_PERIODIC, BM_DG_BC_PERIODIC, BM_DG_BC_PERIODIC,
            BM_DG_FLUX_CENTRAL, 0.02f / (float)((p + 1u) * (p + 1u)), 10u);
        const double E0 = acoustic_energy(&M, q, mat);
        bm_dg_info info;
        CHECK(bm_cpu_dg_acoustic_step_f32(q, mat, M.g, &ap, &info) == BM_OK,
              "step");
        const double E1 = acoustic_energy(&M, q, mat);
        CHECK(info.iterations == 10u, "steps");
        CHECK(close_d(info.totals[0], E0, 1e-6, 0.0) &&
                  close_d(info.totals[1], E1, 1e-6, 0.0),
              "step energies");
        CHECK(fabs(E1 - E0) < 1e-4 * E0, "step energy drift %.3g",
              (E1 - E0) / E0);
        free(q);
        free(r);
        free(mat);
        mesh_free(&M);
    }

    // Plane wave p = sin(2 pi (x - t)), v_x = p: spectral convergence.
    double errs[8] = {0};
    for (uint32_t p = 2u; p <= 6u; p += 2u) {
        mesh M;
        CHECK(mesh_make(&M, p, 2u, 2u, 2u, 1.0, 1.0, 1.0, 0.0) == 0, "mesh");
        const uint32_t nn = M.nn;
        const size_t N = (size_t)M.ne * 4u * nn;
        float *q = fnew(N), *mat = fnew(2u * M.ne);
        for (uint32_t e = 0u; e < M.ne; e++) {
            mat[2u * e] = 1.0f;
            mat[2u * e + 1u] = 1.0f;
            for (uint32_t n = 0u; n < nn; n++) {
                const double v = sin(2.0 * PI_D * node_x(&M, e, n, 0));
                q[(size_t)e * 4u * nn + n] = (float)v;
                q[(size_t)e * 4u * nn + nn + n] = (float)v;
            }
        }
        bm_dg_acoustic_params ap = acoustic_params(
            &M, BM_DG_BC_PERIODIC, BM_DG_BC_PERIODIC, BM_DG_BC_PERIODIC,
            BM_DG_FLUX_UPWIND, 0.002f, 250u);
        CHECK(bm_cpu_dg_acoustic_step_f32(q, mat, M.g, &ap, NULL) == BM_OK,
              "wave p=%u", p);
        double m = 0.0;
        for (uint32_t e = 0u; e < M.ne; e++) {
            for (uint32_t n = 0u; n < nn; n++) {
                const double v =
                    sin(2.0 * PI_D * (node_x(&M, e, n, 0) - 0.5));
                for (int c = 0; c < 2; c++) {
                    const double d =
                        fabs(v - q[(size_t)e * 4u * nn + (size_t)c * nn + n]);
                    if (d > m) m = d;
                }
            }
        }
        errs[p] = m;
        free(q);
        free(mat);
        mesh_free(&M);
    }
    CHECK(errs[2] < 1.0 && errs[4] < errs[2] / 10.0 &&
              errs[6] < errs[4] / 20.0 && errs[6] < 1e-3,
          "wave convergence %.3g %.3g %.3g", errs[2], errs[4], errs[6]);

    // Standing wave between rigid walls, central flux: p = cos(pi x)
    // cos(pi t), v_x = sin(pi x) sin(pi t); lossless.
    double serr[8] = {0};
    for (uint32_t p = 3u; p <= 5u; p += 2u) {
        mesh M;
        CHECK(mesh_make(&M, p, 2u, 2u, 2u, 1.0, 1.0, 1.0, 0.0) == 0, "mesh");
        const uint32_t nn = M.nn;
        const size_t N = (size_t)M.ne * 4u * nn;
        float *q = fnew(N), *mat = fnew(2u * M.ne);
        for (uint32_t e = 0u; e < M.ne; e++) {
            mat[2u * e] = 1.0f;
            mat[2u * e + 1u] = 1.0f;
            for (uint32_t n = 0u; n < nn; n++) {
                q[(size_t)e * 4u * nn + n] =
                    (float)cos(PI_D * node_x(&M, e, n, 0));
            }
        }
        bm_dg_acoustic_params ap = acoustic_params(
            &M, BM_DG_BC_RIGID, BM_DG_BC_PERIODIC, BM_DG_BC_PERIODIC,
            BM_DG_FLUX_CENTRAL, 0.002f, 250u);
        bm_dg_info info;
        CHECK(bm_cpu_dg_acoustic_step_f32(q, mat, M.g, &ap, &info) == BM_OK,
              "standing p=%u", p);
        double m = 0.0;
        for (uint32_t e = 0u; e < M.ne; e++) {
            for (uint32_t n = 0u; n < nn; n++) {
                const double x = node_x(&M, e, n, 0);
                const double dp = fabs(q[(size_t)e * 4u * nn + n] -
                                       cos(PI_D * x) * cos(PI_D * 0.5));
                const double dv = fabs(q[(size_t)e * 4u * nn + nn + n] -
                                       sin(PI_D * x) * sin(PI_D * 0.5));
                if (dp > m) m = dp;
                if (dv > m) m = dv;
            }
        }
        serr[p] = m;
        CHECK(fabs(info.totals[1] - info.totals[0]) < 1e-5 * info.totals[0],
              "standing energy p=%u %.3g", p,
              (info.totals[1] - info.totals[0]) / info.totals[0]);
        free(q);
        free(mat);
        mesh_free(&M);
    }
    CHECK(serr[3] < 1e-2 && serr[5] < serr[3] / 10.0 && serr[5] < 1e-4,
          "standing wave %.3g %.3g", serr[3], serr[5]);
    return 0;
}

// ---------------------------------------------------------------------------
// Euler
// ---------------------------------------------------------------------------

static double euler_min_pressure(const mesh *M, const float *u, double *min_rho)
{
    const uint32_t nn = M->nn;
    double mp = INFINITY, mr = INFINITY;
    for (uint32_t e = 0u; e < M->ne; e++) {
        for (uint32_t n = 0u; n < nn; n++) {
            const float *ue = u + (size_t)e * 5u * nn + n;
            const double r = ue[0];
            const double k = ((double)ue[nn] * ue[nn] +
                              (double)ue[2u * nn] * ue[2u * nn] +
                              (double)ue[3u * nn] * ue[3u * nn]) /
                             (2.0 * r);
            const double p = 0.4 * ((double)ue[4u * nn] - k);
            if (p < mp) mp = p;
            if (r < mr) mr = r;
        }
    }
    *min_rho = mr;
    return mp;
}

static int test_euler(void)
{
    for (uint32_t p = 1u; p <= BM_DG_MAX_P; p += 2u) {
        mesh M;
        CHECK(mesh_make(&M, p, 3u, 2u, 2u, 1.0, 1.0, 1.0, 0.03) == 0, "mesh");
        const size_t N = (size_t)M.ne * 5u * M.nn;
        float *u = euler_state(&M, 1452u + p, 0.15), *r = fnew(N);
        double mr;
        const double mp = euler_min_pressure(&M, u, &mr);
        for (int cfg = 0; cfg < 8; cfg++) {
            const int rigid = cfg & 4;
            bm_dg_euler_params ep = euler_params(
                &M, rigid ? BM_DG_BC_RIGID : BM_DG_BC_PERIODIC,
                BM_DG_BC_PERIODIC, BM_DG_BC_PERIODIC, (bm_dg_split)(cfg & 1),
                (cfg & 2) ? BM_DG_FLUX_HLL : BM_DG_FLUX_RUSANOV, 1e-3f, 1u,
                0.05f);
            ep.sensor_s0 = -9.5f;
            bm_dg_info info;
            CHECK(bm_cpu_dg_euler_rhs_f32(u, M.g, r, &ep, &info) == BM_OK,
                  "rhs p=%u cfg %d", p, cfg);
            for (uint32_t c = 0u; c < 5u; c++) {
                const double t = integral(&M, r, 5u, c);
                const double sc = integral_abs(&M, r, 5u, c);
                CHECK(close_d(info.totals[c], t, 0.0, 1e-5 * sc),
                      "totals[%u]", c);
                // Curved rigid walls exert pressure on every momentum
                // component; mass and energy still balance.
                if (!rigid || c == 0u || c == 4u) {
                    CHECK(fabs(t) < 2e-5 * sc,
                          "conservation p=%u cfg %d comp %u %.3g / %.3g", p,
                          cfg, c, t, sc);
                }
            }
            CHECK(info.totals[5] == mr && close_d(info.totals[6], mp, 1e-5, 0),
                  "input minima");
            CHECK(info.events > 0u && info.totals[7] > 0.0 &&
                      info.totals[7] <= (double)0.05f,
                  "AV active p=%u events %u eps %.3g", p, info.events,
                  info.totals[7]);
        }
        // Steps on a periodic box conserve the integrals.
        bm_dg_euler_params ep = euler_params(
            &M, BM_DG_BC_PERIODIC, BM_DG_BC_PERIODIC, BM_DG_BC_PERIODIC,
            BM_DG_SPLIT_PIROZZOLI, BM_DG_FLUX_HLL,
            0.05f / (float)((p + 1u) * (p + 1u)), 6u, 0.0f);
        double m0[5];
        for (uint32_t c = 0u; c < 5u; c++) m0[c] = integral(&M, u, 5u, c);
        bm_dg_info info;
        CHECK(bm_cpu_dg_euler_step_f32(u, M.g, &ep, &info) == BM_OK,
              "step p=%u", p);
        CHECK(info.iterations == 6u && info.events == 0u &&
                  info.totals[7] == 0.0,
              "step info");
        for (uint32_t c = 0u; c < 5u; c++) {
            const double m1 = integral(&M, u, 5u, c);
            CHECK(close_d(info.totals[c], m1, 1e-6, 1e-7), "after %u", c);
            CHECK(fabs(m1 - m0[c]) < 2e-6 * (fabs(m0[c]) + 0.1),
                  "step conservation p=%u comp %u %.3g", p, c, m1 - m0[c]);
        }
        free(u);
        free(r);
        mesh_free(&M);
    }

    // Density wave rho = 1 + 0.2 sin(2 pi (x - t)), v = (1, 0, 0), p = 1.
    double errs[8] = {0};
    for (uint32_t p = 2u; p <= 6u; p += 2u) {
        mesh M;
        CHECK(mesh_make(&M, p, 4u, 2u, 2u, 1.0, 1.0, 1.0, 0.0) == 0, "mesh");
        const uint32_t nn = M.nn;
        float *u = fnew((size_t)M.ne * 5u * nn);
        for (uint32_t e = 0u; e < M.ne; e++) {
            for (uint32_t n = 0u; n < nn; n++) {
                const double rho =
                    1.0 + 0.2 * sin(2.0 * PI_D * node_x(&M, e, n, 0));
                float *ue = u + (size_t)e * 5u * nn + n;
                ue[0] = (float)rho;
                ue[nn] = (float)rho;
                ue[4u * nn] = (float)(1.0 / 0.4 + 0.5 * rho);
            }
        }
        bm_dg_euler_params ep = euler_params(
            &M, BM_DG_BC_PERIODIC, BM_DG_BC_PERIODIC, BM_DG_BC_PERIODIC,
            BM_DG_SPLIT_KG, BM_DG_FLUX_RUSANOV, 0.0005f, 400u, 0.0f);
        CHECK(bm_cpu_dg_euler_step_f32(u, M.g, &ep, NULL) == BM_OK,
              "wave p=%u", p);
        double m = 0.0;
        for (uint32_t e = 0u; e < M.ne; e++) {
            for (uint32_t n = 0u; n < nn; n++) {
                const double ex =
                    1.0 + 0.2 * sin(2.0 * PI_D * (node_x(&M, e, n, 0) - 0.2));
                const double d = fabs(ex - u[(size_t)e * 5u * nn + n]);
                if (d > m) m = d;
            }
        }
        errs[p] = m;
        free(u);
        mesh_free(&M);
    }
    CHECK(errs[2] < 0.05 && errs[4] < errs[2] / 10.0 && errs[6] < 1e-4,
          "density wave %.3g %.3g %.3g", errs[2], errs[4], errs[6]);

    // Isentropic vortex (strength 5, gamma 1.4) advected by (1, 1, 0) on the
    // periodic box [0, 10]^2 x [0, 1] for t = 1: high orders keep its core.
    double verr[8] = {0}, vcore[8] = {0};
    const double rho_core0 = pow(1.0 - 0.4 * 25.0 / (8.0 * 1.4 * PI_D * PI_D) *
                                           exp(1.0),
                                 2.5);
    for (uint32_t p = 1u; p <= 5u; p += 2u) {
        mesh M;
        CHECK(mesh_make(&M, p, 10u, 10u, 1u, 10.0, 10.0, 1.0, 0.0) == 0,
              "mesh");
        const uint32_t nn = M.nn;
        float *u = fnew((size_t)M.ne * 5u * nn);
        for (int pass = 0; pass < 2; pass++) {
            const double t = pass ? 1.0 : 0.0;
            double m = 0.0, core = INFINITY;
            for (uint32_t e = 0u; e < M.ne; e++) {
                for (uint32_t n = 0u; n < nn; n++) {
                    const double x = node_x(&M, e, n, 0) - 5.0 - t,
                                 y = node_x(&M, e, n, 1) - 5.0 - t;
                    const double r2 = x * x + y * y;
                    const double f = 5.0 / (2.0 * PI_D) * exp(0.5 * (1.0 - r2));
                    const double T = 1.0 - 0.4 * 25.0 /
                                               (8.0 * 1.4 * PI_D * PI_D) *
                                               exp(1.0 - r2);
                    const double rho = pow(T, 2.5), pr = rho * T;
                    const double vx = 1.0 - f * y, vy = 1.0 + f * x;
                    float *ue = u + (size_t)e * 5u * nn + n;
                    if (!pass) {
                        ue[0] = (float)rho;
                        ue[nn] = (float)(rho * vx);
                        ue[2u * nn] = (float)(rho * vy);
                        ue[4u * nn] =
                            (float)(pr / 0.4 + 0.5 * rho * (vx * vx + vy * vy));
                    } else {
                        const double d = fabs(rho - ue[0]);
                        if (d > m) m = d;
                        if (ue[0] < core) core = ue[0];
                    }
                }
            }
            if (!pass) {
                bm_dg_euler_params ep = euler_params(
                    &M, BM_DG_BC_PERIODIC, BM_DG_BC_PERIODIC,
                    BM_DG_BC_PERIODIC, BM_DG_SPLIT_PIROZZOLI,
                    BM_DG_FLUX_RUSANOV, 0.005f, 200u, 0.0f);
                bm_dg_info info;
                CHECK(bm_cpu_dg_euler_step_f32(u, M.g, &ep, &info) == BM_OK,
                      "vortex p=%u", p);
                CHECK(info.totals[5] > 0.0 && info.totals[6] > 0.0,
                      "vortex positivity");
            } else {
                verr[p] = m;
                vcore[p] = core;
            }
        }
        free(u);
        mesh_free(&M);
    }
    CHECK(verr[3] < verr[1] / 5.0 && verr[5] < verr[3] / 5.0 &&
              verr[5] < 2e-3 && fabs(vcore[5] - rho_core0) < 2e-3 &&
              fabs(vcore[5] - rho_core0) < fabs(vcore[1] - rho_core0) / 5.0,
          "vortex err %.3g %.3g %.3g core %.5f %.5f %.5f exact %.5f",
          verr[1], verr[3], verr[5], vcore[1], vcore[3], vcore[5], rho_core0);

    // A Sod tube with artificial viscosity stays positive and conservative.
    {
        mesh M;
        CHECK(mesh_make(&M, 3u, 8u, 1u, 1u, 1.0, 0.125, 0.125, 0.0) == 0,
              "mesh");
        const uint32_t nn = M.nn;
        float *u = fnew((size_t)M.ne * 5u * nn);
        for (uint32_t e = 0u; e < M.ne; e++) {
            for (uint32_t n = 0u; n < nn; n++) {
                const int left = node_x(&M, e, n, 0) < 0.5;
                float *ue = u + (size_t)e * 5u * nn + n;
                ue[0] = left ? 1.0f : 0.125f;
                ue[4u * nn] = left ? 2.5f : 0.25f;
            }
        }
        bm_dg_euler_params ep = euler_params(
            &M, BM_DG_BC_RIGID, BM_DG_BC_PERIODIC, BM_DG_BC_PERIODIC,
            BM_DG_SPLIT_PIROZZOLI, BM_DG_FLUX_HLL, 2e-4f, 200u, 0.02f);
        ep.bc[1] = BM_DG_BC_RIGID;
        ep.bc[2] = BM_DG_BC_RIGID;
        ep.sensor_s0 = -3.0f;
        const double m0 = integral(&M, u, 5u, 0u), e0 = integral(&M, u, 5u, 4u);
        bm_dg_info info;
        CHECK(bm_cpu_dg_euler_step_f32(u, M.g, &ep, &info) == BM_OK, "sod");
        CHECK(info.totals[5] > 0.1 && info.totals[6] > 0.05 &&
                  info.events > 0u,
              "sod positive rho %.3g p %.3g events %u", info.totals[5],
              info.totals[6], info.events);
        CHECK(fabs(info.totals[0] - m0) < 1e-5 * m0 &&
                  fabs(info.totals[4] - e0) < 1e-5 * e0,
              "sod conservation");
        free(u);
        mesh_free(&M);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Modal filter and sensor
// ---------------------------------------------------------------------------

static int test_filter(void)
{
    uint64_t s = 1453u;
    for (uint32_t p = 1u; p <= BM_DG_MAX_P; p++) {
        const uint32_t np = p + 1u, nn = np * np * np, ne = 7u, nc = 2u;
        const size_t N = (size_t)ne * nc * nn;
        double x[8];
        CHECK(bm_dg_gll_f64(p, x, NULL, NULL) == BM_OK, "gll");
        float *u = fnew(N), *o = fnew(N), *sen = fnew(ne);
        frand_fill(u, N, &s, -1.0, 1.0);
        bm_dg_filter_params fp = {p, nc, 0.0f, 4.0f, 0u, 0u, 1u, 0u};
        bm_dg_info info;
        CHECK(bm_cpu_dg_modal_filter_f32(ne, u, o, sen, &fp, &info) == BM_OK,
              "alpha 0");
        CHECK(rel_err_f(u, o, N) < 2e-6, "identity filter p=%u %.3g", p,
              rel_err_f(u, o, N));
        CHECK(close_d(info.totals[0], info.totals[1], 1e-5, 0.0),
              "alpha 0 keeps energy");

        // Mode (p, k, 0) scales by exp(-alpha) (k = 1 when that mode is
        // below the cutoff, else 0); mode (cutoff, 0, 0) stays.
        const uint32_t cut = p > 1u ? p - 2u : 0u;
        const int ky = cut >= 1u;
        const double alpha = 2.0;
        for (uint32_t e = 0u; e < ne; e++) {
            for (uint32_t n = 0u; n < nn; n++) {
                const uint32_t i = n % np, j = (n / np) % np;
                const double amp = 0.5 + 0.1 * e;
                u[((size_t)e * nc) * nn + n] =
                    (float)(amp * legendre(p, x[i]) * (ky ? x[j] : 1.0));
                u[((size_t)e * nc + 1u) * nn + n] =
                    (float)(amp * legendre(cut, x[i]));
            }
        }
        fp.alpha = (float)alpha;
        fp.cutoff = cut;
        fp.order = 3.0f;
        CHECK(bm_cpu_dg_modal_filter_f32(ne, u, o, sen, &fp, &info) == BM_OK,
              "filter");
        const double sh = exp(-alpha);
        double l2 = 0.0;
        for (uint32_t e = 0u; e < ne; e++) {
            const double amp = 0.5 + 0.1 * e;
            const double nrm_hi =
                2.0 / (2.0 * p + 1.0) * (ky ? 2.0 / 3.0 : 2.0) * 2.0;
            const double nrm_lo = 2.0 / (2.0 * cut + 1.0) * 2.0 * 2.0;
            l2 += amp * amp * (nrm_hi + nrm_lo);
            for (uint32_t n = 0u; n < nn; n++) {
                const size_t a = ((size_t)e * nc) * nn + n, b = a + nn;
                CHECK(fabs(o[a] - sh * u[a]) < 2e-6 * (1.0 + fabs(u[a])) &&
                          fabs(o[b] - u[b]) < 2e-6 * (1.0 + fabs(u[b])),
                      "mode scaling p=%u", p);
            }
            // Only top modes: the indicator is log10(1) = 0.
            CHECK(fabs(sen[e]) < 1e-5, "top-mode sensor p=%u %g", p, sen[e]);
        }
        const double hi = info.totals[0] - info.totals[1];
        double hie = 0.0;
        for (uint32_t e = 0u; e < ne; e++) {
            const double amp = 0.5 + 0.1 * e;
            hie += amp * amp * 2.0 / (2.0 * p + 1.0) * (ky ? 2.0 / 3.0 : 2.0) *
                   2.0 * (1.0 - sh * sh);
        }
        CHECK(close_d(info.totals[0], l2, 1e-5, 0.0) &&
                  close_d(hi, hie, 1e-4, 0.0),
              "Parseval p=%u %.8g %.8g", p, info.totals[0], l2);
        // In place equals out of place.
        float *w = fdup(u, N);
        CHECK(bm_cpu_dg_modal_filter_f32(ne, w, w, NULL, &fp, NULL) == BM_OK,
              "in place");
        CHECK(memcmp(w, o, N * 4u) == 0, "in place bits p=%u", p);
        free(w);
        free(u);
        free(o);
        free(sen);
    }

    // The indicator separates smooth from discontinuous data; zero floors.
    {
        const uint32_t p = 4u, np = 5u, nn = 125u, ne = 3u;
        double x[8];
        CHECK(bm_dg_gll_f64(p, x, NULL, NULL) == BM_OK, "gll");
        float *u = fnew((size_t)ne * nn), *o = fnew((size_t)ne * nn),
              *sen = fnew(ne);
        for (uint32_t n = 0u; n < nn; n++) {
            const double xi = x[n % np], et = x[(n / np) % np];
            u[n] = (float)(exp(0.3 * xi) * cos(0.4 * et));
            u[nn + n] = xi < 0.1 ? 1.0f : 2.0f;
            u[2u * nn + n] = 0.0f;
        }
        bm_dg_filter_params fp = {p, 1u, 1.0f, 8.0f, 0u, 0u, 1u, 0u};
        bm_dg_info info;
        CHECK(bm_cpu_dg_modal_filter_f32(ne, u, o, sen, &fp, &info) == BM_OK,
              "sensor");
        CHECK(sen[0] < -6.0f && sen[1] > -2.5f &&
                  sen[2] == BM_DG_SENSOR_FLOOR,
              "sensor %g %g %g", sen[0], sen[1], sen[2]);
        CHECK(info.events == (sen[0] > BM_DG_SENSOR_FLOOR ? 2u : 1u),
              "events %u", info.events);
        CHECK(close_d(info.totals[2], ((double)sen[0] + sen[1] + sen[2]) / 3.0,
                      1e-6, 1e-6) &&
                  info.totals[3] == (double)sen[1],
              "sensor totals");
        free(u);
        free(o);
        free(sen);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Error precedence
// ---------------------------------------------------------------------------

static int test_edge_precedence(void)
{
    mesh M;
    CHECK(mesh_make(&M, 2u, 2u, 2u, 2u, 1.0, 1.0, 1.0, 0.02) == 0, "mesh");
    const uint32_t nn = M.nn, ne = M.ne;
    uint64_t s = 1454u;

    // Volume: a negative Jacobian is RANGE, a NaN state beats it; a bad
    // parameter beats both.
    {
        float *u = fnew((size_t)ne * nn), *r = fnew((size_t)ne * nn);
        float *g = fdup(M.g, (size_t)ne * 10u * nn);
        frand_fill(u, (size_t)ne * nn, &s, -1.0, 1.0);
        bm_dg_volume_params vp = {2u, 1u, {1.0f, 0.0f, 0.0f}, 1u, 0u};
        g[(size_t)(3u * 10u + 9u) * nn + 4u] = -1.0f;
        CHECK(bm_cpu_dg_volume_rhs_f32(ne, u, g, r, &vp, NULL) == BM_ERR_RANGE,
              "volume J < 0");
        u[(size_t)6u * nn + 1u] = NAN;
        CHECK(bm_cpu_dg_volume_rhs_f32(ne, u, g, r, &vp, NULL) ==
                  BM_ERR_NONFINITE,
              "volume NaN beats J");
        vp.flags = 1u;
        CHECK(bm_cpu_dg_volume_rhs_f32(ne, u, g, r, &vp, NULL) == BM_ERR_ARG,
              "parameters first");
        free(u);
        free(r);
        free(g);
    }
    // Acoustics: c = 0 is RANGE; an infinite pressure beats it.
    {
        float *q = fnew((size_t)ne * 4u * nn), *r = fnew((size_t)ne * 4u * nn);
        float *mat = fnew(2u * ne);
        for (uint32_t e = 0u; e < ne; e++) mat[2u * e] = mat[2u * e + 1u] = 1.0f;
        bm_dg_acoustic_params ap =
            acoustic_params(&M, BM_DG_BC_PERIODIC, BM_DG_BC_PERIODIC,
                            BM_DG_BC_PERIODIC, BM_DG_FLUX_UPWIND, 0.01f, 2u);
        mat[2u * 5u + 1u] = 0.0f;
        CHECK(bm_cpu_dg_acoustic_rhs_f32(q, mat, M.g, r, &ap, NULL) ==
                  BM_ERR_RANGE,
              "c 0");
        CHECK(bm_cpu_dg_acoustic_step_f32(q, mat, M.g, &ap, NULL) ==
                  BM_ERR_RANGE,
              "step c 0");
        q[(size_t)7u * 4u * nn + 3u] = INFINITY;
        CHECK(bm_cpu_dg_acoustic_rhs_f32(q, mat, M.g, r, &ap, NULL) ==
                  BM_ERR_NONFINITE,
              "inf beats c 0");
        ap.dt = NAN;
        CHECK(bm_cpu_dg_acoustic_rhs_f32(q, mat, M.g, r, &ap, NULL) ==
                  BM_ERR_NONFINITE,
              "the RHS ignores dt");
        free(q);
        free(r);
        free(mat);
    }
    // Euler: negative density is RANGE, NaN energy beats it, and a stage
    // that leaves the range stops the steps.
    {
        float *u = euler_state(&M, 1455u, 0.1);
        float *r = fnew((size_t)ne * 5u * nn);
        bm_dg_euler_params ep = euler_params(
            &M, BM_DG_BC_PERIODIC, BM_DG_BC_PERIODIC, BM_DG_BC_PERIODIC,
            BM_DG_SPLIT_KG, BM_DG_FLUX_RUSANOV, 1e-3f, 3u, 0.0f);
        float *v = fdup(u, (size_t)ne * 5u * nn);
        v[(size_t)2u * 5u * nn + 9u] = -0.5f;
        CHECK(bm_cpu_dg_euler_rhs_f32(v, M.g, r, &ep, NULL) == BM_ERR_RANGE,
              "rho < 0");
        v[(size_t)6u * 5u * nn + 4u * nn + 2u] = NAN;
        CHECK(bm_cpu_dg_euler_rhs_f32(v, M.g, r, &ep, NULL) ==
                  BM_ERR_NONFINITE,
              "NaN beats rho < 0");
        free(v);
        v = fdup(u, (size_t)ne * 5u * nn);
        v[(size_t)4u * 5u * nn + 3u] = 0.0f;
        CHECK(bm_cpu_dg_euler_rhs_f32(v, M.g, r, &ep, NULL) == BM_ERR_RANGE,
              "rho 0 is out of range, not an overflow");
        v[(size_t)4u * 5u * nn + 3u] = 1e-40f;
        CHECK(bm_cpu_dg_euler_rhs_f32(v, M.g, r, &ep, NULL) == BM_ERR_RANGE,
              "subnormal rho");
        free(v);
        v = fdup(u, (size_t)ne * 5u * nn);
        for (size_t i = 0u; i < (size_t)ne * 5u * nn; i++) v[i] *= 1e-30f;
        CHECK(bm_cpu_dg_euler_rhs_f32(v, M.g, r, &ep, NULL) == BM_OK,
              "tiny normal state");
        free(v);
        // A near-vacuum element hit by a strong flow goes negative within
        // the first stage of a large step.
        v = fdup(u, (size_t)ne * 5u * nn);
        for (uint32_t n = 0u; n < nn; n++) {
            float *ve = v + (size_t)3u * 5u * nn + n;
            ve[0] = 1e-4f;
            ve[nn] = 0.0f;
            ve[4u * nn] = 1e-4f;
        }
        ep.dt = 0.05f;
        ep.n_steps = 5u;
        bm_dg_info info;
        CHECK(bm_cpu_dg_euler_step_f32(v, M.g, &ep, &info) == BM_ERR_RANGE,
              "stage leaves the range");
        free(v);
        free(u);
        free(r);
    }
    // Filter: inf beats an out-of-range value.
    {
        float *u = fnew((size_t)ne * nn), *o = fnew((size_t)ne * nn);
        bm_dg_filter_params fp = {2u, 1u, 1.0f, 4.0f, 0u, 0u, 1u, 0u};
        u[11] = 2e15f;
        CHECK(bm_cpu_dg_modal_filter_f32(ne, u, o, NULL, &fp, NULL) ==
                  BM_ERR_RANGE,
              "filter range");
        u[200] = -INFINITY;
        CHECK(bm_cpu_dg_modal_filter_f32(ne, u, o, NULL, &fp, NULL) ==
                  BM_ERR_NONFINITE,
              "filter inf beats range");
        free(u);
        free(o);
    }
    mesh_free(&M);
    return 0;
}

// ---------------------------------------------------------------------------
// 4 concurrent CPU callers, 2 threads each, against serial results
// ---------------------------------------------------------------------------

typedef struct cpu_case {
    mesh M;
    float *u, *g_out, *mat, *q, *eu, *k, *f;
    float *r_vol, *r_filt, *r_q, *r_eu, *r_sipg;
    int fails;
} cpu_case;

static void cpu_case_run(cpu_case *c, uint32_t threads, float *vol,
                         float *filt, float *q, float *eu, float *u)
{
    mesh *M = &c->M;
    const size_t nn = M->nn, ne = M->ne;
    bm_dg_volume_params vp = {M->m.p, 2u, {0.3f, 0.5f, -0.8f}, threads, 0u};
    if (bm_cpu_dg_volume_rhs_f32(M->ne, c->u, M->g, vol, &vp, NULL) != BM_OK) {
        c->fails++;
    }
    bm_dg_filter_params fp = {M->m.p, 2u, 8.0f, 4.0f, 0u, 1u, threads, 0u};
    if (bm_cpu_dg_modal_filter_f32(M->ne, c->u, filt, NULL, &fp, NULL) !=
        BM_OK) {
        c->fails++;
    }
    memcpy(q, c->q, ne * 4u * nn * 4u);
    bm_dg_acoustic_params ap =
        acoustic_params(M, BM_DG_BC_PERIODIC, BM_DG_BC_RIGID, BM_DG_BC_FREE,
                        BM_DG_FLUX_UPWIND, 0.002f, 4u);
    ap.threads = threads;
    if (bm_cpu_dg_acoustic_step_f32(q, c->mat, M->g, &ap, NULL) != BM_OK) {
        c->fails++;
    }
    memcpy(eu, c->eu, ne * 5u * nn * 4u);
    bm_dg_euler_params ep = euler_params(
        M, BM_DG_BC_PERIODIC, BM_DG_BC_PERIODIC, BM_DG_BC_PERIODIC,
        BM_DG_SPLIT_PIROZZOLI, BM_DG_FLUX_HLL, 0.001f, 3u, 0.01f);
    ep.threads = threads;
    if (bm_cpu_dg_euler_step_f32(eu, M->g, &ep, NULL) != BM_OK) c->fails++;
    memset(u, 0, ne * nn * 4u);
    bm_dg_sipg_params sp =
        sipg_params(M, BM_DG_BC_DIRICHLET, BM_DG_BC_PERIODIC,
                    BM_DG_BC_PERIODIC, 0.0f, 1e-6f, 400u);
    sp.threads = threads;
    if (bm_cpu_dg_sipg_solve_f32(c->k, c->f, u, &sp, NULL) != BM_OK) {
        c->fails++;
    }
}

static void *cpu_worker(void *arg)
{
    cpu_case *c = (cpu_case *)arg;
    const size_t nn = c->M.nn, ne = c->M.ne;
    float *vol = fnew(ne * 2u * nn), *filt = fnew(ne * 2u * nn),
          *q = fnew(ne * 4u * nn), *eu = fnew(ne * 5u * nn), *u = fnew(ne * nn);
    for (int it = 0; it < 3; it++) {
        cpu_case_run(c, 2u, vol, filt, q, eu, u);
        if (memcmp(vol, c->r_vol, ne * 2u * nn * 4u) != 0 ||
            memcmp(filt, c->r_filt, ne * 2u * nn * 4u) != 0 ||
            memcmp(q, c->r_q, ne * 4u * nn * 4u) != 0 ||
            memcmp(eu, c->r_eu, ne * 5u * nn * 4u) != 0 ||
            rel_err_f(c->r_sipg, u, ne * nn) > 1e-4) {
            c->fails++;
        }
    }
    free(vol);
    free(filt);
    free(q);
    free(eu);
    free(u);
    return NULL;
}

static int test_cpu_4thread_tsan(void)
{
    cpu_case cs[4];
    pthread_t th[4];
    for (int i = 0; i < 4; i++) {
        cpu_case *c = &cs[i];
        memset(c, 0, sizeof *c);
        uint64_t s = 1456u + (uint64_t)i;
        CHECK(mesh_make(&c->M, 2u + (uint32_t)i % 2u, 4u, 3u, 2u, 1.0, 1.0,
                        1.0, 0.02) == 0,
              "mesh");
        const size_t nn = c->M.nn, ne = c->M.ne;
        c->u = fnew(ne * 2u * nn);
        frand_fill(c->u, ne * 2u * nn, &s, -1.0, 1.0);
        c->q = fnew(ne * 4u * nn);
        frand_fill(c->q, ne * 4u * nn, &s, -1.0, 1.0);
        c->mat = fnew(2u * ne);
        frand_fill(c->mat, 2u * ne, &s, 0.5, 2.0);
        c->eu = euler_state(&c->M, s, 0.1);
        c->k = fnew(ne);
        frand_fill(c->k, ne, &s, 0.5, 2.0);
        c->f = fnew(ne * nn);
        frand_fill(c->f, ne * nn, &s, -1.0, 1.0);
        c->r_vol = fnew(ne * 2u * nn);
        c->r_filt = fnew(ne * 2u * nn);
        c->r_q = fnew(ne * 4u * nn);
        c->r_eu = fnew(ne * 5u * nn);
        c->r_sipg = fnew(ne * nn);
        cpu_case_run(c, 1u, c->r_vol, c->r_filt, c->r_q, c->r_eu, c->r_sipg);
        CHECK(c->fails == 0, "serial run %d", i);
    }
    for (int i = 0; i < 4; i++) {
        CHECK(pthread_create(&th[i], NULL, cpu_worker, &cs[i]) == 0,
              "pthread_create");
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    for (int i = 0; i < 4; i++) {
        cpu_case *c = &cs[i];
        CHECK(c->fails == 0, "caller %d", i);
        free(c->u);
        free(c->q);
        free(c->mat);
        free(c->eu);
        free(c->k);
        free(c->f);
        free(c->r_vol);
        free(c->r_filt);
        free(c->r_q);
        free(c->r_eu);
        free(c->r_sipg);
        mesh_free(&c->M);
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
    RUN(test_basis);
    RUN(test_free_stream);
    RUN(test_volume_reference);
    RUN(test_sipg);
    RUN(test_acoustic);
    RUN(test_euler);
    RUN(test_filter);
    RUN(test_edge_precedence);
    RUN(test_cpu_4thread_tsan);
    if (g_fails != 0) return 1;
    printf("test_dg: all non-hw checks passed\n");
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

static bm_gpu_dg *mk_ctx(id<MTLDevice> dev, id<MTLCommandQueue> q,
                         bm_dg_mode mode)
{
    bm_gpu_dg *ctx = NULL;
    char msg[512] = {0};
    if (bm_gpu_dg_create(BR(dev), BR(q), mode, &ctx, msg, sizeof msg) !=
        BM_OK) {
        fprintf(stderr, "bm_gpu_dg_create: %s\n", msg);
        return NULL;
    }
    return ctx;
}

// One mesh with inputs for every operation and CPU reference results.
typedef struct hw_case {
    mesh M;
    size_t nn, ne;
    uint32_t nc;
    float *u, *r_vol;
    bm_dg_volume_params vp;
    bm_dg_info i_vol;
    float *r_filt, *r_sen;
    bm_dg_filter_params fp;
    bm_dg_info i_filt;
    float *q, *mat, *r_qr, *r_q;
    bm_dg_acoustic_params ap;
    bm_dg_info i_ar, i_as;
    float *eu, *r_er, *r_eu;
    bm_dg_euler_params ep;
    bm_dg_info i_er, i_es;
    float *k, *f, *u0, *r_u;
    bm_dg_sipg_params sp;
    bm_dg_info i_sp;
} hw_case;

static int hw_case_make(hw_case *h, uint32_t p, uint32_t nx, uint32_t ny,
                        uint32_t nz, uint64_t seed)
{
    memset(h, 0, sizeof *h);
    uint64_t s = seed;
    if (mesh_make(&h->M, p, nx, ny, nz, 1.0, 0.9, 1.1, 0.025) != 0) return 1;
    const mesh *M = &h->M;
    const size_t nn = M->nn, ne = M->ne;
    h->nn = nn;
    h->ne = ne;
    h->nc = 3u;
    h->u = fnew(ne * h->nc * nn);
    frand_fill(h->u, ne * h->nc * nn, &s, -1.0, 1.0);
    h->r_vol = fnew(ne * h->nc * nn);
    h->vp = (bm_dg_volume_params){p, h->nc, {0.3f, -0.7f, 1.1f}, 0u, 0u};
    if (bm_cpu_dg_volume_rhs_f32(M->ne, h->u, M->g, h->r_vol, &h->vp,
                                 &h->i_vol) != BM_OK) {
        return 1;
    }
    h->r_filt = fnew(ne * h->nc * nn);
    h->r_sen = fnew(ne);
    h->fp = (bm_dg_filter_params){p, h->nc, 36.0f, 8.0f, p > 2u ? 1u : 0u,
                                  1u, 0u, 0u};
    if (bm_cpu_dg_modal_filter_f32(M->ne, h->u, h->r_filt, h->r_sen, &h->fp,
                                   &h->i_filt) != BM_OK) {
        return 1;
    }
    h->q = fnew(ne * 4u * nn);
    frand_fill(h->q, ne * 4u * nn, &s, -0.5, 0.5);
    h->mat = fnew(2u * ne);
    frand_fill(h->mat, 2u * ne, &s, 0.7, 1.3);
    h->ap = acoustic_params(M, BM_DG_BC_PERIODIC, BM_DG_BC_RIGID,
                            BM_DG_BC_ABSORBING, BM_DG_FLUX_UPWIND,
                            0.02f / (float)(p * p), 6u);
    h->ap.threads = 0u;
    h->r_qr = fnew(ne * 4u * nn);
    if (bm_cpu_dg_acoustic_rhs_f32(h->q, h->mat, M->g, h->r_qr, &h->ap,
                                   &h->i_ar) != BM_OK) {
        return 1;
    }
    h->r_q = fdup(h->q, ne * 4u * nn);
    if (bm_cpu_dg_acoustic_step_f32(h->r_q, h->mat, M->g, &h->ap, &h->i_as) !=
        BM_OK) {
        return 1;
    }
    h->eu = euler_state(M, s, 0.15);
    h->ep = euler_params(M, BM_DG_BC_PERIODIC, BM_DG_BC_RIGID,
                         BM_DG_BC_ABSORBING, BM_DG_SPLIT_PIROZZOLI,
                         BM_DG_FLUX_HLL, 0.002f / (float)(p * p), 4u, 0.01f);
    h->ep.threads = 0u;
    h->r_er = fnew(ne * 5u * nn);
    if (bm_cpu_dg_euler_rhs_f32(h->eu, M->g, h->r_er, &h->ep, &h->i_er) !=
        BM_OK) {
        return 1;
    }
    h->r_eu = fdup(h->eu, ne * 5u * nn);
    if (bm_cpu_dg_euler_step_f32(h->r_eu, M->g, &h->ep, &h->i_es) != BM_OK) {
        return 1;
    }
    h->k = fnew(ne);
    frand_fill(h->k, ne, &s, 0.5, 1.5);
    h->f = fnew(ne * nn);
    frand_fill(h->f, ne * nn, &s, -1.0, 1.0);
    h->u0 = fnew(ne * nn);
    h->sp = sipg_params(M, BM_DG_BC_DIRICHLET, BM_DG_BC_PERIODIC,
                        BM_DG_BC_DIRICHLET, 0.1f, 1e-6f, 600u);
    h->sp.threads = 0u;
    h->r_u = fdup(h->u0, ne * nn);
    return bm_cpu_dg_sipg_solve_f32(h->k, h->f, h->r_u, &h->sp, &h->i_sp) !=
           BM_OK;
}

static void hw_case_free(hw_case *h)
{
    float *bufs[] = {h->u,  h->r_vol, h->r_filt, h->r_sen, h->q, h->mat,
                     h->r_qr, h->r_q, h->eu, h->r_er, h->r_eu, h->k, h->f,
                     h->u0, h->r_u};
    for (size_t i = 0u; i < sizeof bufs / sizeof bufs[0]; i++) free(bufs[i]);
    mesh_free(&h->M);
}

static int info_close(const bm_dg_info *a, const bm_dg_info *b, int nt,
                      double rel, const char *tag)
{
    for (int i = 0; i < nt; i++) {
        CHECK(close_d(a->totals[i], b->totals[i], rel, 1e-9),
              "%s totals[%d] %.9g vs %.9g", tag, i, a->totals[i],
              b->totals[i]);
    }
    return 0;
}

// Every synchronous call on ctx against the CPU results; checks info when
// with_info.
static int hw_ops(bm_gpu_dg *ctx, id<MTLDevice> dev, id<MTLCommandQueue> q,
                  const hw_case *h, int priv, int with_info, const char *tag)
{
    const size_t nn = h->nn, ne = h->ne, nc = h->nc;
    const uint32_t ne32 = (uint32_t)ne;
    bm_dg_info info;
    bm_dg_info *ip = with_info ? &info : NULL;
    @autoreleasepool {
        id<MTLBuffer> g = mkb(dev, q, priv, h->M.g, ne * 10u * nn * 4u);
        float *host = fnew(ne * 5u * nn);

        id<MTLBuffer> u = mkb(dev, q, priv, h->u, ne * nc * nn * 4u);
        id<MTLBuffer> r = mkb(dev, q, priv, NULL, ne * nc * nn * 4u);
        CHECK(bm_gpu_dg_volume_rhs_f32(ctx, ne32, BR(u), BR(g), BR(r), &h->vp,
                                       ip) == BM_OK,
              "%s volume", tag);
        rdb(dev, q, r, host, ne * nc * nn * 4u);
        CHECK(rel_err_f(h->r_vol, host, ne * nc * nn) < 5e-6,
              "%s volume err %.3g", tag, rel_err_f(h->r_vol, host, ne * nc * nn));
        if (with_info) {
            CHECK(info.gpu_elems + info.cpu_elems == ne32, "%s volume elems",
                  tag);
            if (info_close(&info, &h->i_vol, 1, 1e-4, tag)) return 1;
            CHECK(close_d(info.totals[1], h->i_vol.totals[1], 1e-5, 0.0),
                  "%s volume max", tag);
        }

        id<MTLBuffer> o = mkb(dev, q, priv, NULL, ne * nc * nn * 4u);
        id<MTLBuffer> sen = mkb(dev, q, priv, NULL, ne * 4u);
        CHECK(bm_gpu_dg_modal_filter_f32(ctx, ne32, BR(u), BR(o), BR(sen),
                                         &h->fp, ip) == BM_OK,
              "%s filter", tag);
        rdb(dev, q, o, host, ne * nc * nn * 4u);
        CHECK(rel_err_f(h->r_filt, host, ne * nc * nn) < 5e-6,
              "%s filter err", tag);
        rdb(dev, q, sen, host, ne * 4u);
        for (size_t e = 0u; e < ne; e++) {
            CHECK(fabsf(host[e] - h->r_sen[e]) < 2e-5f, "%s sensor %zu", tag,
                  e);
        }
        if (with_info) {
            CHECK(info.events == h->i_filt.events, "%s filter events", tag);
            if (info_close(&info, &h->i_filt, 3, 1e-5, tag)) return 1;
            CHECK(fabs(info.totals[3] - h->i_filt.totals[3]) < 2e-5,
                  "%s filter max sensor", tag);
        }

        id<MTLBuffer> qb = mkb(dev, q, priv, h->q, ne * 4u * nn * 4u);
        id<MTLBuffer> mb = mkb(dev, q, priv, h->mat, ne * 8u);
        id<MTLBuffer> qr = mkb(dev, q, priv, NULL, ne * 4u * nn * 4u);
        CHECK(bm_gpu_dg_acoustic_rhs_f32(ctx, BR(qb), BR(mb), BR(g), BR(qr),
                                         &h->ap, ip) == BM_OK,
              "%s acoustic rhs", tag);
        rdb(dev, q, qr, host, ne * 4u * nn * 4u);
        CHECK(rel_err_f(h->r_qr, host, ne * 4u * nn) < 5e-6,
              "%s acoustic rhs err", tag);
        if (with_info && info_close(&info, &h->i_ar, 2, 1e-5, tag)) return 1;
        CHECK(bm_gpu_dg_acoustic_step_f32(ctx, BR(qb), BR(mb), BR(g), &h->ap,
                                          ip) == BM_OK,
              "%s acoustic step", tag);
        rdb(dev, q, qb, host, ne * 4u * nn * 4u);
        CHECK(rel_err_f(h->r_q, host, ne * 4u * nn) < 5e-6,
              "%s acoustic step err %.3g", tag,
              rel_err_f(h->r_q, host, ne * 4u * nn));
        if (with_info) {
            CHECK(info.iterations == h->ap.n_steps && info.gpu_elems == ne32 &&
                      info.cpu_elems == 0u,
                  "%s acoustic step info", tag);
            if (info_close(&info, &h->i_as, 2, 1e-5, tag)) return 1;
        }

        id<MTLBuffer> eb = mkb(dev, q, priv, h->eu, ne * 5u * nn * 4u);
        id<MTLBuffer> er = mkb(dev, q, priv, NULL, ne * 5u * nn * 4u);
        CHECK(bm_gpu_dg_euler_rhs_f32(ctx, BR(eb), BR(g), BR(er), &h->ep, ip) ==
                  BM_OK,
              "%s euler rhs", tag);
        rdb(dev, q, er, host, ne * 5u * nn * 4u);
        // On the viscosity ramp eps moves by up to pi / 4 av_max times the
        // sensor's float error, hence the wider Euler tolerance.
        CHECK(rel_err_f(h->r_er, host, ne * 5u * nn) < 2e-5,
              "%s euler rhs err %.3g", tag,
              rel_err_f(h->r_er, host, ne * 5u * nn));
        if (with_info) {
            CHECK(info.events == h->i_er.events, "%s euler events", tag);
            for (int c = 0; c < 5; c++) {
                CHECK(fabs(info.totals[c] - h->i_er.totals[c]) <
                          1e-5 * (1.0 + fabs(h->i_er.totals[c])),
                      "%s euler rhs totals[%d]", tag, c);
            }
            CHECK(info.totals[5] == h->i_er.totals[5] &&
                      close_d(info.totals[6], h->i_er.totals[6], 1e-6, 0.0) &&
                      fabs(info.totals[7] - h->i_er.totals[7]) <=
                          1e-4 * h->ep.av_max,
                  "%s euler rhs extrema %.9g %.9g %.9g vs %.9g %.9g %.9g", tag,
                  info.totals[5], info.totals[6], info.totals[7],
                  h->i_er.totals[5], h->i_er.totals[6], h->i_er.totals[7]);
        }
        CHECK(bm_gpu_dg_euler_step_f32(ctx, BR(eb), BR(g), &h->ep, ip) ==
                  BM_OK,
              "%s euler step", tag);
        rdb(dev, q, eb, host, ne * 5u * nn * 4u);
        CHECK(rel_err_f(h->r_eu, host, ne * 5u * nn) < 2e-5,
              "%s euler step err %.3g", tag,
              rel_err_f(h->r_eu, host, ne * 5u * nn));
        if (with_info) {
            CHECK(info.iterations == h->ep.n_steps &&
                      info.events == h->i_es.events,
                  "%s euler step info", tag);
            if (info_close(&info, &h->i_es, 5, 1e-6, tag)) return 1;
            CHECK(close_d(info.totals[5], h->i_es.totals[5], 1e-6, 0.0) &&
                      close_d(info.totals[6], h->i_es.totals[6], 1e-5, 0.0) &&
                      fabs(info.totals[7] - h->i_es.totals[7]) <=
                          1e-4 * h->ep.av_max,
                  "%s euler step extrema %.9g %.9g %.9g vs %.9g %.9g %.9g",
                  tag, info.totals[5], info.totals[6], info.totals[7],
                  h->i_es.totals[5], h->i_es.totals[6], h->i_es.totals[7]);
        }

        id<MTLBuffer> kb = mkb(dev, q, priv, h->k, ne * 4u);
        id<MTLBuffer> fb = mkb(dev, q, priv, h->f, ne * nn * 4u);
        id<MTLBuffer> ub = mkb(dev, q, priv, h->u0, ne * nn * 4u);
        CHECK(bm_gpu_dg_sipg_solve_f32(ctx, BR(kb), BR(fb), BR(ub), &h->sp,
                                       ip) == BM_OK,
              "%s sipg", tag);
        rdb(dev, q, ub, host, ne * nn * 4u);
        CHECK(rel_err_f(h->r_u, host, ne * nn) < 2e-5, "%s sipg err %.3g", tag,
              rel_err_f(h->r_u, host, ne * nn));
        if (with_info) {
            CHECK(info.events == 1u && info.residual <= h->sp.tol &&
                      abs((int)info.iterations - (int)h->i_sp.iterations) <= 3,
                  "%s sipg info it %u vs %u", tag, info.iterations,
                  h->i_sp.iterations);
            CHECK(close_d(info.totals[0], h->i_sp.totals[0], 1e-5, 0.0) &&
                      close_d(info.totals[2], h->i_sp.totals[2], 1e-4, 0.0),
                  "%s sipg totals", tag);
        }
        free(host);
    }
    return 0;
}

static int test_hw_create_and_guards(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_dg *ctx = NULL;
    CHECK(bm_gpu_dg_create(BR(dev), BR(q), BM_DG_GPU, NULL, msg, sizeof msg) ==
              BM_ERR_ARG,
          "NULL out");
    CHECK(bm_gpu_dg_create(BR(dev), BR(q), (bm_dg_mode)7, &ctx, msg,
                           sizeof msg) == BM_ERR_ARG,
          "bad mode");
    CHECK(bm_gpu_dg_create(NULL, NULL, BM_DG_AUTO, &ctx, msg, sizeof msg) ==
                  BM_OK &&
              ctx != NULL,
          "default device: %s", msg);
    bm_gpu_dg_free(ctx);
    bm_gpu_dg_free(NULL);
    ctx = mk_ctx(dev, q, BM_DG_HETERO);
    CHECK(ctx != NULL, "ctx");
    CHECK(bm_gpu_dg_set_split(NULL, 0.5f) == BM_ERR_ARG, "split NULL");
    CHECK(bm_gpu_dg_set_split(ctx, -0.1f) == BM_ERR_ARG, "split < 0");
    CHECK(bm_gpu_dg_set_split(ctx, 1.0f) == BM_ERR_ARG, "split 1");
    CHECK(bm_gpu_dg_set_split(ctx, NAN) == BM_ERR_ARG, "split NaN");
    CHECK(bm_gpu_dg_set_split(ctx, 0.5f) == BM_OK, "split 0.5");
    CHECK(bm_gpu_dg_set_split(ctx, 0.0f) == BM_OK, "split adaptive");

    mesh M;
    CHECK(mesh_make(&M, 2u, 2u, 2u, 2u, 1.0, 1.0, 1.0, 0.0) == 0, "mesh");
    const size_t nn = M.nn, ne = M.ne, fb = ne * nn * 4u;
    @autoreleasepool {
        id<MTLBuffer> u = shb(dev, NULL, fb), r = shb(dev, NULL, fb);
        id<MTLBuffer> g = shb(dev, M.g, ne * 10u * nn * 4u);
        id<MTLBuffer> small = shb(dev, NULL, fb - 4u);
        bm_dg_volume_params vp = {2u, 1u, {1.0f, 0.0f, 0.0f}, 0u, 0u};
        const uint32_t n = (uint32_t)ne;
        CHECK(bm_gpu_dg_volume_rhs_f32(NULL, n, BR(u), BR(g), BR(r), &vp,
                                       NULL) == BM_ERR_ARG,
              "NULL ctx");
        CHECK(bm_gpu_dg_volume_rhs_f32(ctx, n, NULL, BR(g), BR(r), &vp,
                                       NULL) == BM_ERR_ARG,
              "nil buffer");
        CHECK(bm_gpu_dg_volume_rhs_f32(ctx, n, BR(small), BR(g), BR(r), &vp,
                                       NULL) == BM_ERR_ARG,
              "short buffer");
        CHECK(bm_gpu_dg_volume_rhs_f32(ctx, n, BR(u), BR(g), BR(u), &vp,
                                       NULL) == BM_ERR_ARG,
              "aliased output");
        vp.velocity[0] = NAN;
        CHECK(bm_gpu_dg_volume_rhs_f32(ctx, n, NULL, BR(g), BR(r), &vp,
                                       NULL) == BM_ERR_NONFINITE,
              "parameters before buffers");
        vp.velocity[0] = 1.0f;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBuffer> sum = shb(dev, NULL, 64u);
        CHECK(bm_gpu_dg_volume_rhs_f32_encode(ctx, NULL, n, BR(u), 0u, BR(g),
                                              0u, BR(r), 0u, NULL, 0u,
                                              &vp) == BM_ERR_ARG,
              "NULL command buffer");
        CHECK(bm_gpu_dg_volume_rhs_f32_encode(ctx, BR(cb), n, BR(u), 2u,
                                              BR(g), 0u, BR(r), 0u, NULL, 0u,
                                              &vp) == BM_ERR_ARG,
              "misaligned offset");
        CHECK(bm_gpu_dg_volume_rhs_f32_encode(ctx, BR(cb), n, BR(u), 4u,
                                              BR(g), 0u, BR(r), 0u, NULL, 0u,
                                              &vp) == BM_ERR_ARG,
              "offset past the end");
        CHECK(bm_gpu_dg_volume_rhs_f32_encode(ctx, BR(cb), n, BR(u), 0u,
                                              BR(g), 0u, BR(r), 0u, BR(sum),
                                              48u, &vp) == BM_ERR_ARG,
              "short summary");
        CHECK(bm_gpu_dg_volume_rhs_f32_encode(ctx, BR(cb), n, BR(u), 0u,
                                              BR(g), 0u, BR(r), 0u, BR(sum),
                                              40u, &vp) == BM_OK,
              "summary at the end");
        [cb commit];
        [cb waitUntilCompleted];
        const uint32_t *w = (const uint32_t *)((const char *)sum.contents + 40u);
        CHECK(w[0] == n && w[2] == 0u, "summary words");

        bm_dg_sipg_params sp =
            sipg_params(&M, BM_DG_BC_DIRICHLET, BM_DG_BC_DIRICHLET,
                        BM_DG_BC_DIRICHLET, 0.0f, 1e-6f, 10u);
        id<MTLBuffer> kb = shb(dev, NULL, ne * 4u);
        CHECK(bm_gpu_dg_sipg_solve_f32(ctx, BR(kb), BR(u), BR(u), &sp, NULL) ==
                  BM_ERR_ARG,
              "sipg f aliases u");
    }
    mesh_free(&M);
    bm_gpu_dg_free(ctx);
    return 0;
}

static int test_hw_gpu_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    static const bm_dg_mode modes[2] = {BM_DG_GPU, BM_DG_AUTO};
    for (int mi = 0; mi < 2; mi++) {
        bm_gpu_dg *ctx = mk_ctx(dev, q, modes[mi]);
        CHECK(ctx != NULL, "ctx");
        for (uint32_t p = 1u; p <= BM_DG_MAX_P; p++) {
            hw_case h;
            CHECK(hw_case_make(&h, p, 4u, 3u, 5u, 1460u + p) == 0, "case");
            char tag[48];
            snprintf(tag, sizeof tag, "%s p=%u", mi ? "auto" : "gpu", p);
            if (hw_ops(ctx, dev, q, &h, 0, mi == 0, tag)) return 1;
            hw_case_free(&h);
        }
        bm_gpu_dg_free(ctx);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Status parity: CPU, GPU, HETERO (GPU share low, CPU share high) and the
// encoders' summary codes agree on every corruption.
// ---------------------------------------------------------------------------

enum { OP_VOL, OP_FILT, OP_ARHS, OP_ASTEP, OP_ERHS, OP_ESTEP, OP_SIPG, NOPS };

typedef struct st_case {
    mesh M;
    float *g, *u, *q, *mat, *eu, *k, *f;
} st_case;

static uint32_t code_of(bm_status st)
{
    return st == BM_OK ? 0u : (st == BM_ERR_NONFINITE ? 1u : 2u);
}

// Runs op on the CPU (ctx NULL), a context, or an encoder with a summary.
static bm_status st_run(const st_case *c, int op, bm_gpu_dg *ctx, int encode,
                        id<MTLDevice> dev, id<MTLCommandQueue> q,
                        const void *eu_params, uint32_t *summary)
{
    const mesh *M = &c->M;
    const size_t nn = M->nn, ne = M->ne;
    const uint32_t n = (uint32_t)ne;
    bm_dg_volume_params vp = {M->m.p, 1u, {0.5f, 0.2f, -0.3f}, 0u, 0u};
    bm_dg_filter_params fp = {M->m.p, 1u, 4.0f, 4.0f, 0u, 0u, 0u, 0u};
    bm_dg_acoustic_params ap =
        acoustic_params(M, BM_DG_BC_PERIODIC, BM_DG_BC_FREE, BM_DG_BC_RIGID,
                        BM_DG_FLUX_UPWIND, 0.004f, 3u);
    ap.threads = 0u;
    bm_dg_euler_params ep = euler_params(
        M, BM_DG_BC_PERIODIC, BM_DG_BC_PERIODIC, BM_DG_BC_ABSORBING,
        BM_DG_SPLIT_KG, BM_DG_FLUX_RUSANOV, 0.001f, 3u, 0.01f);
    ep.threads = 0u;
    if (eu_params != NULL) {
        if (op == OP_ASTEP) {
            ap = *(const bm_dg_acoustic_params *)eu_params;
        } else {
            ep = *(const bm_dg_euler_params *)eu_params;
        }
    }
    bm_dg_sipg_params sp =
        sipg_params(M, BM_DG_BC_DIRICHLET, BM_DG_BC_PERIODIC,
                    BM_DG_BC_PERIODIC, 0.0f, 1e-5f, 200u);
    sp.threads = 0u;
    float *w = NULL;
    bm_status st = BM_ERR_ARG;
    if (ctx == NULL) {
        w = fnew(ne * 5u * nn);
        switch (op) {
        case OP_VOL:
            st = bm_cpu_dg_volume_rhs_f32(n, c->u, c->g, w, &vp, NULL);
            break;
        case OP_FILT:
            st = bm_cpu_dg_modal_filter_f32(n, c->u, w, NULL, &fp, NULL);
            break;
        case OP_ARHS:
            st = bm_cpu_dg_acoustic_rhs_f32(c->q, c->mat, c->g, w, &ap, NULL);
            break;
        case OP_ASTEP:
            memcpy(w, c->q, ne * 4u * nn * 4u);
            st = bm_cpu_dg_acoustic_step_f32(w, c->mat, c->g, &ap, NULL);
            break;
        case OP_ERHS:
            st = bm_cpu_dg_euler_rhs_f32(c->eu, c->g, w, &ep, NULL);
            break;
        case OP_ESTEP:
            memcpy(w, c->eu, ne * 5u * nn * 4u);
            st = bm_cpu_dg_euler_step_f32(w, c->g, &ep, NULL);
            break;
        default:
            st = bm_cpu_dg_sipg_solve_f32(c->k, c->f, w, &sp, NULL);
            break;
        }
        free(w);
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> g = shb(dev, c->g, ne * 10u * nn * 4u);
        id<MTLBuffer> u = shb(dev, c->u, ne * nn * 4u);
        id<MTLBuffer> qb = shb(dev, c->q, ne * 4u * nn * 4u);
        id<MTLBuffer> mb = shb(dev, c->mat, ne * 8u);
        id<MTLBuffer> eb = shb(dev, c->eu, ne * 5u * nn * 4u);
        id<MTLBuffer> kb = shb(dev, c->k, ne * 4u);
        id<MTLBuffer> fb = shb(dev, c->f, ne * nn * 4u);
        id<MTLBuffer> o = shb(dev, NULL, ne * 5u * nn * 4u);
        id<MTLBuffer> sum = shb(dev, NULL, 32u);
        id<MTLCommandBuffer> cb = encode ? [q commandBuffer] : nil;
        void *cbp = BR(cb);
        switch (op) {
        case OP_VOL:
            st = encode ? bm_gpu_dg_volume_rhs_f32_encode(
                              ctx, cbp, n, BR(u), 0u, BR(g), 0u, BR(o), 0u,
                              BR(sum), 4u, &vp)
                        : bm_gpu_dg_volume_rhs_f32(ctx, n, BR(u), BR(g), BR(o),
                                                   &vp, NULL);
            break;
        case OP_FILT:
            st = encode ? bm_gpu_dg_modal_filter_f32_encode(
                              ctx, cbp, n, BR(u), 0u, BR(o), 0u, NULL, 0u,
                              BR(sum), 4u, &fp)
                        : bm_gpu_dg_modal_filter_f32(ctx, n, BR(u), BR(o),
                                                     NULL, &fp, NULL);
            break;
        case OP_ARHS:
            st = encode ? bm_gpu_dg_acoustic_rhs_f32_encode(
                              ctx, cbp, BR(qb), 0u, BR(mb), 0u, BR(g), 0u,
                              BR(o), 0u, BR(sum), 4u, &ap)
                        : bm_gpu_dg_acoustic_rhs_f32(ctx, BR(qb), BR(mb),
                                                     BR(g), BR(o), &ap, NULL);
            break;
        case OP_ASTEP:
            st = encode ? bm_gpu_dg_acoustic_step_f32_encode(
                              ctx, cbp, BR(qb), 0u, BR(mb), 0u, BR(g), 0u,
                              BR(sum), 4u, &ap)
                        : bm_gpu_dg_acoustic_step_f32(ctx, BR(qb), BR(mb),
                                                      BR(g), &ap, NULL);
            break;
        case OP_ERHS:
            st = encode ? bm_gpu_dg_euler_rhs_f32_encode(
                              ctx, cbp, BR(eb), 0u, BR(g), 0u, BR(o), 0u,
                              BR(sum), 4u, &ep)
                        : bm_gpu_dg_euler_rhs_f32(ctx, BR(eb), BR(g), BR(o),
                                                  &ep, NULL);
            break;
        case OP_ESTEP:
            st = encode ? bm_gpu_dg_euler_step_f32_encode(
                              ctx, cbp, BR(eb), 0u, BR(g), 0u, BR(sum), 4u,
                              &ep)
                        : bm_gpu_dg_euler_step_f32(ctx, BR(eb), BR(g), &ep,
                                                   NULL);
            break;
        default:
            st = encode ? bm_gpu_dg_sipg_solve_f32_encode(
                              ctx, cbp, BR(kb), 0u, BR(fb), 0u, BR(o), 0u,
                              BR(sum), 4u, &sp)
                        : bm_gpu_dg_sipg_solve_f32(ctx, BR(kb), BR(fb), BR(o),
                                                   &sp, NULL);
            break;
        }
        if (encode) {
            [cb commit];
            [cb waitUntilCompleted];
            memcpy(summary, (const char *)sum.contents + 4u, 24u);
        }
    }
    return st;
}

static void st_case_make(st_case *c, uint64_t seed)
{
    uint64_t s = seed;
    mesh_make(&c->M, 3u, 8u, 4u, 4u, 1.0, 1.0, 1.0, 0.02);
    const size_t nn = c->M.nn, ne = c->M.ne;
    c->g = fdup(c->M.g, ne * 10u * nn);
    c->u = fnew(ne * nn);
    frand_fill(c->u, ne * nn, &s, -1.0, 1.0);
    c->q = fnew(ne * 4u * nn);
    frand_fill(c->q, ne * 4u * nn, &s, -0.5, 0.5);
    c->mat = fnew(2u * ne);
    frand_fill(c->mat, 2u * ne, &s, 0.8, 1.2);
    c->eu = euler_state(&c->M, s, 0.1);
    c->k = fnew(ne);
    frand_fill(c->k, ne, &s, 0.5, 2.0);
    c->f = fnew(ne * nn);
    frand_fill(c->f, ne * nn, &s, -1.0, 1.0);
}

static void st_case_free(st_case *c)
{
    free(c->g);
    free(c->u);
    free(c->q);
    free(c->mat);
    free(c->eu);
    free(c->k);
    free(c->f);
    mesh_free(&c->M);
}

// kind 1: an out-of-range value in element e; kind 2: a non-finite one.
static void st_corrupt(st_case *c, int op, int kind, size_t e)
{
    const size_t nn = c->M.nn;
    switch (op) {
    case OP_VOL:
        if (kind == 1) {
            c->g[(e * 10u + 9u) * nn + 5u] = -1.0f;
        } else {
            c->u[e * nn + 3u] = NAN;
        }
        break;
    case OP_FILT:
        c->u[e * nn + 7u] = kind == 1 ? 2e15f : INFINITY;
        break;
    case OP_ARHS:
    case OP_ASTEP:
        if (kind == 1) {
            c->mat[2u * e + 1u] = 0.0f;
        } else {
            c->q[(e * 4u + 2u) * nn + 1u] = NAN;
        }
        break;
    case OP_ERHS:
    case OP_ESTEP:
        if (kind == 1) {
            c->eu[(e * 5u) * nn + 2u] = -0.5f;
        } else {
            c->eu[(e * 5u + 4u) * nn + 2u] = NAN;
        }
        break;
    default:
        if (kind == 1) {
            c->k[e] = 0.0f;
        } else {
            c->f[e * nn + 9u] = NAN;
        }
        break;
    }
}

static int st_compare(st_case *c, int op, bm_gpu_dg *gpu, bm_gpu_dg *het,
                      id<MTLDevice> dev, id<MTLCommandQueue> q,
                      const void *prm, bm_status want, const char *tag)
{
    const bm_status sc = st_run(c, op, NULL, 0, dev, q, prm, NULL);
    CHECK(want == (bm_status)1 || sc == want, "%s op %d cpu %d want %d", tag,
          op, sc, want);
    const bm_status sg = st_run(c, op, gpu, 0, dev, q, prm, NULL);
    const bm_status sh = st_run(c, op, het, 0, dev, q, prm, NULL);
    uint32_t sum[6] = {0};
    const bm_status se = st_run(c, op, gpu, 1, dev, q, prm, sum);
    CHECK(sg == sc && sh == sc, "%s op %d cpu %d gpu %d hetero %d", tag, op,
          sc, sg, sh);
    CHECK(se == BM_OK && sum[2] == code_of(sc) && sum[1] == 0u,
          "%s op %d encode %d code %u want %u", tag, op, se, sum[2],
          code_of(sc));
    return 0;
}

static int test_hw_status_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_dg *gpu = mk_ctx(dev, q, BM_DG_GPU);
    bm_gpu_dg *het = mk_ctx(dev, q, BM_DG_HETERO);
    CHECK(gpu != NULL && het != NULL, "ctx");
    CHECK(bm_gpu_dg_set_split(het, 0.5f) == BM_OK, "split");
    for (int op = 0; op < NOPS; op++) {
        st_case c;
        st_case_make(&c, 1470u + (uint64_t)op);
        const size_t lo = 1u, hi = c.M.ne - 2u;
        CHECK(st_compare(&c, op, gpu, het, dev, q, NULL, BM_OK, "clean") == 0,
              "clean");
        // Range on the GPU share, then also non-finite on the CPU share.
        st_corrupt(&c, op, 1, lo);
        if (st_compare(&c, op, gpu, het, dev, q, NULL, BM_ERR_RANGE,
                       "range low")) {
            return 1;
        }
        st_corrupt(&c, op, 2, hi);
        if (st_compare(&c, op, gpu, het, dev, q, NULL, BM_ERR_NONFINITE,
                       "nonfinite high")) {
            return 1;
        }
        st_case_free(&c);
        st_case_make(&c, 1480u + (uint64_t)op);
        st_corrupt(&c, op, 1, hi);
        if (st_compare(&c, op, gpu, het, dev, q, NULL, BM_ERR_RANGE,
                       "range high")) {
            return 1;
        }
        st_corrupt(&c, op, 2, lo);
        if (st_compare(&c, op, gpu, het, dev, q, NULL, BM_ERR_NONFINITE,
                       "nonfinite low")) {
            return 1;
        }
        st_case_free(&c);
    }
    // Computed values: an unstable acoustic step leaves the range; a
    // near-vacuum Euler stage leaves it; huge momentum overflows.
    {
        st_case c;
        st_case_make(&c, 1490u);
        bm_dg_acoustic_params ap =
            acoustic_params(&c.M, BM_DG_BC_PERIODIC, BM_DG_BC_PERIODIC,
                            BM_DG_BC_PERIODIC, BM_DG_FLUX_UPWIND, 1.0f, 400u);
        ap.threads = 0u;
        if (st_compare(&c, OP_ASTEP, gpu, het, dev, q, &ap, BM_ERR_RANGE,
                       "unstable acoustic")) {
            return 1;
        }
        const size_t nn = c.M.nn;
        for (size_t n = 0u; n < nn; n++) {
            float *v = c.eu + (size_t)9u * 5u * nn + n;
            v[0] = 1e-4f;
            v[nn] = v[2u * nn] = v[3u * nn] = 0.0f;
            v[4u * nn] = 1e-4f;
        }
        bm_dg_euler_params ep = euler_params(
            &c.M, BM_DG_BC_PERIODIC, BM_DG_BC_PERIODIC, BM_DG_BC_PERIODIC,
            BM_DG_SPLIT_KG, BM_DG_FLUX_RUSANOV, 0.05f, 5u, 0.0f);
        ep.threads = 0u;
        if (st_compare(&c, OP_ESTEP, gpu, het, dev, q, &ep, BM_ERR_RANGE,
                       "vacuum stage")) {
            return 1;
        }
        st_case_free(&c);
        st_case_make(&c, 1491u);
        for (size_t n = 0u; n < nn; n++) {
            float *v = c.eu + (size_t)17u * 5u * nn + n;
            v[0] = 1e-6f;
            v[nn] = 1e15f;
            v[4u * nn] = 1e15f;
        }
        const bm_status sc = st_run(&c, OP_ERHS, NULL, 0, dev, q, NULL, NULL);
        CHECK(sc == BM_ERR_NONFINITE || sc == BM_ERR_RANGE, "overflow %d", sc);
        if (st_compare(&c, OP_ERHS, gpu, het, dev, q, NULL, (bm_status)1,
                       "overflow rhs") ||
            st_compare(&c, OP_ESTEP, gpu, het, dev, q, NULL, (bm_status)1,
                       "overflow step")) {
            return 1;
        }
        st_case_free(&c);
    }
    // Zero and subnormal densities are out of range on every path (the GPU
    // flushes subnormals to zero).
    {
        static const float tiny[2] = {0.0f, 1e-40f};
        for (int k = 0; k < 2; k++) {
            st_case c;
            st_case_make(&c, 1493u + (uint64_t)k);
            c.eu[(size_t)5u * 5u * c.M.nn + 6u] = tiny[k];
            if (st_compare(&c, OP_ERHS, gpu, het, dev, q, NULL, BM_ERR_RANGE,
                           k ? "subnormal rho" : "zero rho") ||
                st_compare(&c, OP_ESTEP, gpu, het, dev, q, NULL, BM_ERR_RANGE,
                           k ? "subnormal rho step" : "zero rho step")) {
                return 1;
            }
            st_case_free(&c);
        }
    }
    // The iteration cap ends a solve without convergence.
    @autoreleasepool {
        st_case c;
        st_case_make(&c, 1492u);
        const size_t nn = c.M.nn, ne = c.M.ne;
        bm_dg_sipg_params sp =
            sipg_params(&c.M, BM_DG_BC_DIRICHLET, BM_DG_BC_PERIODIC,
                        BM_DG_BC_PERIODIC, 0.0f, 1e-7f, 3u);
        id<MTLBuffer> kb = shb(dev, c.k, ne * 4u);
        id<MTLBuffer> fb = shb(dev, c.f, ne * nn * 4u);
        id<MTLBuffer> ub = shb(dev, NULL, ne * nn * 4u);
        bm_dg_info info;
        CHECK(bm_gpu_dg_sipg_solve_f32(gpu, BR(kb), BR(fb), BR(ub), &sp,
                                       &info) == BM_OK &&
                  info.iterations == 3u && info.events == 0u &&
                  info.residual > 1e-7f,
              "iteration cap");
        memset(c.f, 0, ne * nn * 4u);
        memcpy(fb.contents, c.f, ne * nn * 4u);
        memset(ub.contents, 0x3f, ne * nn * 4u);
        CHECK(bm_gpu_dg_sipg_solve_f32(gpu, BR(kb), BR(fb), BR(ub), &sp,
                                       &info) == BM_OK &&
                  info.iterations == 0u && info.events == 1u &&
                  max_abs_f((const float *)ub.contents, ne * nn) == 0.0,
              "zero right-hand side");
        st_case_free(&c);
    }
    bm_gpu_dg_free(gpu);
    bm_gpu_dg_free(het);
    return 0;
}

static void fscale(float *a, size_t n, float s)
{
    for (size_t i = 0u; i < n; i++) a[i] *= s;
}

// States scaled to 1e-30 (normal floats, far below 1) give the GPU and the
// CPU the same results: no reduction or derived value underflows.
static int test_hw_tiny_normal_range(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_dg *ctx = mk_ctx(dev, q, BM_DG_GPU);
    CHECK(ctx != NULL, "ctx");
    hw_case h;
    CHECK(hw_case_make(&h, 3u, 4u, 3u, 3u, 1540u) == 0, "case");
    const size_t nn = h.nn, ne = h.ne, nc = h.nc;
    fscale(h.u, ne * nc * nn, 1e-30f);
    fscale(h.q, ne * 4u * nn, 1e-30f);
    fscale(h.eu, ne * 5u * nn, 1e-30f);
    fscale(h.f, ne * nn, 1e-27f);
    CHECK(bm_cpu_dg_volume_rhs_f32((uint32_t)ne, h.u, h.M.g, h.r_vol, &h.vp,
                                   &h.i_vol) == BM_OK &&
              bm_cpu_dg_modal_filter_f32((uint32_t)ne, h.u, h.r_filt,
                                         h.r_sen, &h.fp,
                                         &h.i_filt) == BM_OK &&
              bm_cpu_dg_acoustic_rhs_f32(h.q, h.mat, h.M.g, h.r_qr, &h.ap,
                                         &h.i_ar) == BM_OK,
          "cpu tiny");
    memcpy(h.r_q, h.q, ne * 4u * nn * 4u);
    CHECK(bm_cpu_dg_acoustic_step_f32(h.r_q, h.mat, h.M.g, &h.ap, &h.i_as) ==
              BM_OK,
          "cpu tiny acoustic step");
    CHECK(bm_cpu_dg_euler_rhs_f32(h.eu, h.M.g, h.r_er, &h.ep, &h.i_er) ==
              BM_OK,
          "cpu tiny euler");
    memcpy(h.r_eu, h.eu, ne * 5u * nn * 4u);
    CHECK(bm_cpu_dg_euler_step_f32(h.r_eu, h.M.g, &h.ep, &h.i_es) == BM_OK,
          "cpu tiny euler step");
    memset(h.r_u, 0, ne * nn * 4u);
    CHECK(bm_cpu_dg_sipg_solve_f32(h.k, h.f, h.r_u, &h.sp, &h.i_sp) == BM_OK,
          "cpu tiny sipg");
    if (hw_ops(ctx, dev, q, &h, 0, 0, "tiny normal range")) return 1;
    hw_case_free(&h);
    bm_gpu_dg_free(ctx);
    return 0;
}

static int test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    static const bm_dg_mode ok_modes[2] = {BM_DG_GPU, BM_DG_AUTO};
    for (int mi = 0; mi < 2; mi++) {
        bm_gpu_dg *ctx = mk_ctx(dev, q, ok_modes[mi]);
        CHECK(ctx != NULL, "ctx");
        hw_case h;
        CHECK(hw_case_make(&h, 1u, 2u, 2u, 2u, 1500u) == 0, "case");
        if (hw_ops(ctx, dev, q, &h, 1, 0, "private minimal")) return 1;
        hw_case_free(&h);
        CHECK(hw_case_make(&h, 3u, 9u, 7u, 5u, 1501u) == 0, "case");
        if (hw_ops(ctx, dev, q, &h, 1, 1, "private")) return 1;
        hw_case_free(&h);
        bm_gpu_dg_free(ctx);
    }
    static const bm_dg_mode no_modes[2] = {BM_DG_CPU, BM_DG_HETERO};
    mesh M;
    CHECK(mesh_make(&M, 2u, 2u, 2u, 2u, 1.0, 1.0, 1.0, 0.0) == 0, "mesh");
    for (int mi = 0; mi < 2; mi++) {
        bm_gpu_dg *ctx = mk_ctx(dev, q, no_modes[mi]);
        CHECK(ctx != NULL, "ctx");
        @autoreleasepool {
            const size_t fb = (size_t)M.ne * M.nn * 4u;
            id<MTLBuffer> u = pvb(dev, q, NULL, fb), r = shb(dev, NULL, fb);
            id<MTLBuffer> g = shb(dev, M.g, (size_t)M.ne * 10u * M.nn * 4u);
            bm_dg_volume_params vp = {2u, 1u, {1.0f, 0.0f, 0.0f}, 0u, 0u};
            CHECK(bm_gpu_dg_volume_rhs_f32(ctx, M.ne, BR(u), BR(g), BR(r), &vp,
                                           NULL) == BM_ERR_ARG,
                  "private buffer in mode %d", no_modes[mi]);
        }
        bm_gpu_dg_free(ctx);
    }
    mesh_free(&M);
    return 0;
}

// Extreme fixed splits, which keep the solve and the steps on the GPU, then
// the adaptive split through more than one 64-call recalibration window.
static int test_hw_hetero_splits_and_recal(id<MTLDevice> dev,
                                           id<MTLCommandQueue> q)
{
    bm_gpu_dg *ctx = mk_ctx(dev, q, BM_DG_HETERO);
    CHECK(ctx != NULL, "ctx");
    hw_case h;
    CHECK(hw_case_make(&h, 2u, 16u, 16u, 16u, 1510u) == 0, "case");
    const size_t nn = h.nn, ne = h.ne, nc = h.nc;
    const uint32_t n = (uint32_t)ne;
    static const float fr[2] = {0.01f, 0.99f};
    for (int k = 0; k < 2; k++) {
        CHECK(bm_gpu_dg_set_split(ctx, fr[k]) == BM_OK, "set_split");
        const char *tag = k == 0 ? "split 0.01" : "split 0.99";
        if (hw_ops(ctx, dev, q, &h, 0, 1, tag)) return 1;
        @autoreleasepool {
            bm_dg_info info;
            id<MTLBuffer> g = shb(dev, h.M.g, ne * 10u * nn * 4u);
            id<MTLBuffer> u = shb(dev, h.u, ne * nc * nn * 4u);
            id<MTLBuffer> r = shb(dev, NULL, ne * nc * nn * 4u);
            CHECK(bm_gpu_dg_volume_rhs_f32(ctx, n, BR(u), BR(g), BR(r), &h.vp,
                                           &info) == BM_OK &&
                      info.gpu_elems > 0u && info.cpu_elems > 0u,
                  "%s volume elems %u %u", tag, info.gpu_elems,
                  info.cpu_elems);
            CHECK(bm_gpu_dg_modal_filter_f32(ctx, n, BR(u), BR(r), NULL, &h.fp,
                                             &info) == BM_OK &&
                      info.gpu_elems > 0u && info.cpu_elems > 0u,
                  "%s filter elems", tag);
            id<MTLBuffer> qb = shb(dev, h.q, ne * 4u * nn * 4u);
            id<MTLBuffer> mb = shb(dev, h.mat, ne * 8u);
            id<MTLBuffer> qr = shb(dev, NULL, ne * 4u * nn * 4u);
            CHECK(bm_gpu_dg_acoustic_rhs_f32(ctx, BR(qb), BR(mb), BR(g),
                                             BR(qr), &h.ap, &info) == BM_OK &&
                      info.gpu_elems > 0u && info.cpu_elems > 0u,
                  "%s acoustic elems", tag);
            id<MTLBuffer> eb = shb(dev, h.eu, ne * 5u * nn * 4u);
            id<MTLBuffer> er = shb(dev, NULL, ne * 5u * nn * 4u);
            CHECK(bm_gpu_dg_euler_rhs_f32(ctx, BR(eb), BR(g), BR(er), &h.ep,
                                          &info) == BM_OK &&
                      info.gpu_elems > 0u && info.cpu_elems > 0u,
                  "%s euler elems", tag);
            CHECK(bm_gpu_dg_euler_step_f32(ctx, BR(eb), BR(g), &h.ep, &info) ==
                          BM_OK &&
                      info.gpu_elems == n && info.cpu_elems == 0u,
                  "%s euler step on the GPU", tag);
        }
    }
    CHECK(bm_gpu_dg_set_split(ctx, 0.0f) == BM_OK, "adaptive");
    @autoreleasepool {
        id<MTLBuffer> g = shb(dev, h.M.g, ne * 10u * nn * 4u);
        id<MTLBuffer> u = shb(dev, h.u, ne * nc * nn * 4u);
        id<MTLBuffer> r = shb(dev, NULL, ne * nc * nn * 4u);
        id<MTLBuffer> eb = shb(dev, h.eu, ne * 5u * nn * 4u);
        id<MTLBuffer> er = shb(dev, NULL, ne * 5u * nn * 4u);
        int split_at[2][2] = {{0, 0}, {0, 0}};
        for (int it = 0; it < 66; it++) {
            bm_dg_info info;
            memset(r.contents, 0, ne * nc * nn * 4u);
            CHECK(bm_gpu_dg_volume_rhs_f32(ctx, n, BR(u), BR(g), BR(r), &h.vp,
                                           &info) == BM_OK,
                  "adaptive volume %d", it);
            CHECK(rel_err_f(h.r_vol, (const float *)r.contents,
                            ne * nc * nn) < 5e-6 &&
                      info.gpu_elems + info.cpu_elems == n,
                  "adaptive volume %d", it);
            if (it == 0 || it == 64) {
                split_at[0][it == 64] =
                    info.gpu_elems > 0u && info.cpu_elems > 0u;
            }
            CHECK(bm_gpu_dg_euler_rhs_f32(ctx, BR(eb), BR(g), BR(er), &h.ep,
                                          &info) == BM_OK,
                  "adaptive euler %d", it);
            CHECK(rel_err_f(h.r_er, (const float *)er.contents,
                            ne * 5u * nn) < 5e-6 &&
                      info.gpu_elems + info.cpu_elems == n,
                  "adaptive euler %d", it);
            if (it == 0 || it == 64) {
                split_at[1][it == 64] =
                    info.gpu_elems > 0u && info.cpu_elems > 0u;
            }
        }
        CHECK(split_at[0][0] && split_at[0][1] && split_at[1][0] &&
                  split_at[1][1],
              "recalibration windows %d %d %d %d", split_at[0][0],
              split_at[0][1], split_at[1][0], split_at[1][1]);
    }
    hw_case_free(&h);
    bm_gpu_dg_free(ctx);
    return 0;
}

// Adaptive HETERO runs each solve and time step whole on one side: the GPU
// for the first three calls on a shape, then three calls on the CPU (its
// time is still unknown), then one side until the next window's probe; every
// call matches the CPU reference whichever side ran it.
static int test_hw_hetero_solo_pick(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_dg *ctx = mk_ctx(dev, q, BM_DG_HETERO);
    CHECK(ctx != NULL, "ctx");
    hw_case h;
    CHECK(hw_case_make(&h, 2u, 6u, 4u, 3u, 1540u) == 0, "case");
    const size_t nn = h.nn, ne = h.ne;
    const uint32_t n = (uint32_t)ne;
    enum { CALLS = 70 };
    static const char *const names[3] = {"acoustic step", "euler step",
                                         "sipg"};
    @autoreleasepool {
        id<MTLBuffer> g = shb(dev, h.M.g, ne * 10u * nn * 4u);
        id<MTLBuffer> mb = shb(dev, h.mat, ne * 8u);
        id<MTLBuffer> kb = shb(dev, h.k, ne * 4u);
        id<MTLBuffer> fb = shb(dev, h.f, ne * nn * 4u);
        id<MTLBuffer> qb = shb(dev, NULL, ne * 4u * nn * 4u);
        id<MTLBuffer> eb = shb(dev, NULL, ne * 5u * nn * 4u);
        id<MTLBuffer> ub = shb(dev, NULL, ne * nn * 4u);
        for (int op = 0; op < 3; op++) {
            int on_cpu[CALLS];
            for (int it = 0; it < CALLS; it++) {
                bm_dg_info info;
                bm_status st;
                double err;
                if (op == 0) {
                    memcpy(qb.contents, h.q, ne * 4u * nn * 4u);
                    st = bm_gpu_dg_acoustic_step_f32(ctx, BR(qb), BR(mb), BR(g),
                                                     &h.ap, &info);
                    err = rel_err_f(h.r_q, (const float *)qb.contents,
                                    ne * 4u * nn);
                } else if (op == 1) {
                    memcpy(eb.contents, h.eu, ne * 5u * nn * 4u);
                    st = bm_gpu_dg_euler_step_f32(ctx, BR(eb), BR(g), &h.ep,
                                                  &info);
                    err = rel_err_f(h.r_eu, (const float *)eb.contents,
                                    ne * 5u * nn);
                } else {
                    memcpy(ub.contents, h.u0, ne * nn * 4u);
                    st = bm_gpu_dg_sipg_solve_f32(ctx, BR(kb), BR(fb), BR(ub),
                                                  &h.sp, &info);
                    err = rel_err_f(h.r_u, (const float *)ub.contents, ne * nn);
                }
                CHECK(st == BM_OK && err < (op == 0 ? 5e-6 : 2e-5),
                      "%s call %d err %.3g", names[op], it, err);
                const int cpu = info.cpu_elems == n && info.gpu_elems == 0u;
                const int gpu = info.gpu_elems == n && info.cpu_elems == 0u;
                CHECK(cpu || gpu, "%s call %d elems %u %u", names[op], it,
                      info.gpu_elems, info.cpu_elems);
                on_cpu[it] = cpu;
            }
            int steady = 1;
            for (int it = 7; it < 67; it++) {
                steady = steady && on_cpu[it] == on_cpu[6];
            }
            CHECK(!on_cpu[0] && !on_cpu[1] && !on_cpu[2] && on_cpu[3] &&
                      on_cpu[4] && on_cpu[5] && steady,
                  "%s sides %d %d %d %d %d %d, steady %d", names[op],
                  on_cpu[0], on_cpu[1], on_cpu[2], on_cpu[3], on_cpu[4],
                  on_cpu[5], steady);
        }
    }
    hw_case_free(&h);
    bm_gpu_dg_free(ctx);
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

static const uint32_t *wat(id<MTLBuffer> b, size_t off)
{
    return (const uint32_t *)((const char *)b.contents + off);
}

// Every encoder in one command buffer at 4-byte offsets: the volume
// operator's output feeds the filter; the other encoders run on their own
// data, the steps and the solve in place.
static int test_hw_single_cb_chaining_and_canaries(id<MTLDevice> dev,
                                                   id<MTLCommandQueue> q)
{
    bm_gpu_dg *ctx = mk_ctx(dev, q, BM_DG_HETERO);
    CHECK(ctx != NULL, "ctx");
    hw_case h;
    CHECK(hw_case_make(&h, 3u, 4u, 3u, 5u, 1520u) == 0, "case");
    const size_t nn = h.nn, ne = h.ne, nc = h.nc, O = 4u, T = 260u;
    const uint32_t n = (uint32_t)ne;
    const size_t vb = ne * nc * nn * 4u, gb = ne * 10u * nn * 4u,
                 qbb = ne * 4u * nn * 4u, ebb = ne * 5u * nn * 4u,
                 sb = ne * nn * 4u, SW = 24u;
    @autoreleasepool {
        id<MTLBuffer> g = canary_buf(dev, O, gb, T, h.M.g);
        id<MTLBuffer> u = canary_buf(dev, O, vb, T, h.u);
        id<MTLBuffer> r = canary_buf(dev, O, vb, T, NULL);
        id<MTLBuffer> fo = canary_buf(dev, O, vb, T, NULL);
        id<MTLBuffer> sen = canary_buf(dev, O, ne * 4u, T, NULL);
        id<MTLBuffer> qb = canary_buf(dev, O, qbb, T, h.q);
        id<MTLBuffer> q2 = canary_buf(dev, O, qbb, T, h.q);
        id<MTLBuffer> mb = canary_buf(dev, O, ne * 8u, T, h.mat);
        id<MTLBuffer> qr = canary_buf(dev, O, qbb, T, NULL);
        id<MTLBuffer> eb = canary_buf(dev, O, ebb, T, h.eu);
        id<MTLBuffer> e2 = canary_buf(dev, O, ebb, T, h.eu);
        id<MTLBuffer> er = canary_buf(dev, O, ebb, T, NULL);
        id<MTLBuffer> kb = canary_buf(dev, O, ne * 4u, T, h.k);
        id<MTLBuffer> fb = canary_buf(dev, O, sb, T, h.f);
        id<MTLBuffer> ub = canary_buf(dev, O, sb, T, h.u0);
        id<MTLBuffer> sum[7];
        for (int i = 0; i < 7; i++) sum[i] = canary_buf(dev, O, SW, T, NULL);
        bm_dg_filter_params fp = h.fp;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_dg_volume_rhs_f32_encode(ctx, BR(cb), n, BR(u), O, BR(g),
                                              O, BR(r), O, BR(sum[0]), O,
                                              &h.vp) == BM_OK,
              "volume encode");
        CHECK(bm_gpu_dg_modal_filter_f32_encode(ctx, BR(cb), n, BR(r), O,
                                                BR(fo), O, BR(sen), O,
                                                BR(sum[1]), O, &fp) == BM_OK,
              "filter encode");
        CHECK(bm_gpu_dg_acoustic_rhs_f32_encode(ctx, BR(cb), BR(qb), O, BR(mb),
                                                O, BR(g), O, BR(qr), O,
                                                BR(sum[2]), O, &h.ap) == BM_OK,
              "acoustic rhs encode");
        CHECK(bm_gpu_dg_acoustic_step_f32_encode(ctx, BR(cb), BR(q2), O,
                                                 BR(mb), O, BR(g), O,
                                                 BR(sum[3]), O, &h.ap) == BM_OK,
              "acoustic step encode");
        CHECK(bm_gpu_dg_euler_rhs_f32_encode(ctx, BR(cb), BR(eb), O, BR(g), O,
                                             BR(er), O, BR(sum[4]), O,
                                             &h.ep) == BM_OK,
              "euler rhs encode");
        CHECK(bm_gpu_dg_euler_step_f32_encode(ctx, BR(cb), BR(e2), O, BR(g), O,
                                              BR(sum[5]), O, &h.ep) == BM_OK,
              "euler step encode");
        CHECK(bm_gpu_dg_sipg_solve_f32_encode(ctx, BR(cb), BR(kb), O, BR(fb),
                                              O, BR(ub), O, BR(sum[6]), O,
                                              &h.sp) == BM_OK,
              "sipg encode");
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted, "command buffer");

        CHECK(rel_err_f(h.r_vol, at(r, O), ne * nc * nn) < 5e-6, "volume");
        float *rf = fnew(ne * nc * nn), *rs = fnew(ne);
        bm_dg_info fi;
        CHECK(bm_cpu_dg_modal_filter_f32(n, at(r, O), rf, rs, &fp, &fi) ==
                  BM_OK,
              "cpu filter");
        CHECK(rel_err_f(rf, at(fo, O), ne * nc * nn) < 5e-6, "chained filter");
        for (size_t e = 0u; e < ne; e++) {
            CHECK(fabsf(rs[e] - at(sen, O)[e]) < 2e-5f, "chained sensor");
        }
        CHECK(rel_err_f(h.r_qr, at(qr, O), ne * 4u * nn) < 5e-6, "acoustic");
        CHECK(rel_err_f(h.r_q, at(q2, O), ne * 4u * nn) < 5e-6, "acoustic step");
        CHECK(rel_err_f(h.r_er, at(er, O), ne * 5u * nn) < 5e-6, "euler");
        CHECK(rel_err_f(h.r_eu, at(e2, O), ne * 5u * nn) < 5e-6, "euler step");
        CHECK(rel_err_f(h.r_u, at(ub, O), ne * nn) < 2e-5, "sipg");

        const uint32_t *w[7];
        for (int i = 0; i < 7; i++) w[i] = wat(sum[i], O);
        for (int i = 0; i < 7; i++) {
            CHECK(w[i][0] == n && w[i][1] == 0u && w[i][2] == 0u,
                  "summary %d: %u %u %u", i, w[i][0], w[i][1], w[i][2]);
        }
        CHECK(w[0][3] == 0u && w[0][5] == 0u, "volume summary");
        CHECK(w[1][5] == fi.events, "filter events %u %u", w[1][5], fi.events);
        CHECK(w[3][3] == h.ap.n_steps, "acoustic steps");
        CHECK(w[5][3] == h.ep.n_steps && w[5][5] == h.i_es.events,
              "euler step summary %u %u", w[5][3], w[5][5]);
        CHECK(w[4][5] == h.i_er.events, "euler rhs events");
        float res;
        memcpy(&res, &w[6][4], 4u);
        CHECK(w[6][5] == 1u && res <= h.sp.tol &&
                  abs((int)w[6][3] - (int)h.i_sp.iterations) <= 3,
              "sipg summary it %u res %g", w[6][3], res);

        id<MTLBuffer> all[] = {g, u, r, fo, sen, qb, q2, mb, qr,
                               eb, e2, er, kb, fb, ub};
        const size_t len[] = {gb, vb, vb, vb, ne * 4u, qbb, qbb, ne * 8u, qbb,
                              ebb, ebb, ebb, ne * 4u, sb, sb};
        for (size_t i = 0u; i < sizeof len / sizeof len[0]; i++) {
            CHECK(canary_ok(all[i], O, len[i]), "canary %zu", i);
        }
        for (int i = 0; i < 7; i++) CHECK(canary_ok(sum[i], O, SW), "summary canary");
        CHECK(memcmp(at(u, O), h.u, vb) == 0 && memcmp(at(g, O), h.M.g, gb) == 0 &&
                  memcmp(at(qb, O), h.q, qbb) == 0 &&
                  memcmp(at(eb, O), h.eu, ebb) == 0 &&
                  memcmp(at(fb, O), h.f, sb) == 0,
              "inputs untouched");
        free(rf);
        free(rs);
    }
    hw_case_free(&h);
    bm_gpu_dg_free(ctx);
    return 0;
}

typedef struct hw_tsan_ctx {
    bm_gpu_dg *ctx;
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
    static const bm_dg_mode modes[2] = {BM_DG_HETERO, BM_DG_GPU};
    for (int mi = 0; mi < 2; mi++) {
        bm_gpu_dg *ctx = mk_ctx(dev, q, modes[mi]);
        CHECK(ctx != NULL, "ctx");
        hw_case hc[4];
        hw_tsan_ctx cs[4];
        pthread_t th[4];
        for (int i = 0; i < 4; i++) {
            CHECK(hw_case_make(&hc[i], 2u + (uint32_t)i % 2u, 6u + (uint32_t)i,
                               4u, 3u, 1530u + (uint64_t)i) == 0,
                  "case");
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
        bm_gpu_dg_free(ctx);
    }
    return 0;
}

static int test_hw_extreme_summary_parity(id<MTLDevice> dev,
                                          id<MTLCommandQueue> q)
{
    bm_gpu_dg *gpu = mk_ctx(dev, q, BM_DG_GPU);
    CHECK(gpu != NULL, "ctx");
    mesh M;
    CHECK(mesh_make(&M, 2u, 2u, 2u, 2u, 1.0, 1.0, 1.0, 0.0) == 0, "mesh");
    const size_t nn = M.nn, ne = M.ne;
    @autoreleasepool {
        // 1) Acoustic J = 1e-18, rho = c = 1e6 -> jw / K ~ 1e-40 (below
        // float32 FLT_MIN) with large p = 1e15 must keep non-zero energy and
        // rate parity with CPU double accumulation.
        float *g = fnew(ne * 10u * nn);
        for (size_t e = 0u; e < ne; e++) {
            for (size_t n = 0u; n < nn; n++) {
                g[(e * 10u + 0u) * nn + n] = 1e-12f;
                g[(e * 10u + 4u) * nn + n] = 1e-12f;
                g[(e * 10u + 8u) * nn + n] = 1e-12f;
                g[(e * 10u + 9u) * nn + n] = 1e-18f;
            }
        }
        float *mat = fnew(2u * ne);
        for (size_t e = 0u; e < ne; e++) {
            mat[2u * e] = 1e6f;
            mat[2u * e + 1u] = 1e6f;
        }
        float *qa = fnew(ne * 4u * nn), *ra = fnew(ne * 4u * nn);
        uint64_t s = 1551u;
        for (size_t e = 0u; e < ne; e++) {
            for (size_t n = 0u; n < nn; n++) {
                qa[(e * 4u) * nn + n] = rng_f(&s, -1e15, 1e15);
                qa[(e * 4u + 1u) * nn + n] = rng_f(&s, -1e3, 1e3);
            }
        }
        bm_dg_acoustic_params ap =
            acoustic_params(&M, BM_DG_BC_PERIODIC, BM_DG_BC_PERIODIC,
                            BM_DG_BC_PERIODIC, BM_DG_FLUX_UPWIND, 1e-9f, 1u);
        ap.threads = 0u;
        bm_dg_info ci, gi;
        CHECK(bm_cpu_dg_acoustic_rhs_f32(qa, mat, g, ra, &ap, &ci) == BM_OK,
              "cpu extreme acoustic rhs");
        CHECK(ci.totals[0] > 0.0, "cpu extreme acoustic energy > 0");
        id<MTLBuffer> gb = shb(dev, g, ne * 10u * nn * 4u);
        id<MTLBuffer> mb = shb(dev, mat, ne * 8u);
        id<MTLBuffer> qb = shb(dev, qa, ne * 4u * nn * 4u);
        id<MTLBuffer> rb = shb(dev, NULL, ne * 4u * nn * 4u);
        CHECK(bm_gpu_dg_acoustic_rhs_f32(gpu, BR(qb), BR(mb), BR(gb), BR(rb),
                                         &ap, &gi) == BM_OK,
              "gpu extreme acoustic rhs");
        CHECK(close_d(gi.totals[0], ci.totals[0], 1e-4, 0.0),
              "extreme acoustic energy %.6g vs %.6g", gi.totals[0],
              ci.totals[0]);
        CHECK(close_d(gi.totals[1], ci.totals[1], 1e-4,
                      1e-4 * fabs(ci.totals[1]) + 1e-12),
              "extreme acoustic rate %.6g vs %.6g", gi.totals[1], ci.totals[1]);
        free(g);
        free(mat);
        free(qa);
        free(ra);

        // 2) SIPG huge residual ratio rr / bb > FLT_MAX with finite
        // sqrt(rr / bb) <= FLT_MAX must return BM_OK with matching residual
        // on CPU and GPU.
        float *k = fnew(ne), *f = fnew(ne * nn), *uc = fnew(ne * nn);
        for (size_t e = 0u; e < ne; e++) k[e] = 1.0f;
        for (size_t i = 0u; i < ne * nn; i++) {
            f[i] = 1e-14f * rng_f(&s, 0.5, 1.5);
            uc[i] = 1e14f * rng_f(&s, -1.0, 1.0);
        }
        bm_dg_sipg_params sp =
            sipg_params(&M, BM_DG_BC_DIRICHLET, BM_DG_BC_DIRICHLET,
                        BM_DG_BC_DIRICHLET, 0.0f, 0.0f, 1u);
        sp.threads = 0u;
        id<MTLBuffer> kb = shb(dev, k, ne * 4u);
        id<MTLBuffer> fb = shb(dev, f, ne * nn * 4u);
        id<MTLBuffer> ub = shb(dev, uc, ne * nn * 4u);
        CHECK(bm_cpu_dg_sipg_solve_f32(k, f, uc, &sp, &ci) == BM_OK,
              "cpu huge-ratio sipg");
        CHECK(bm_gpu_dg_sipg_solve_f32(gpu, BR(kb), BR(fb), BR(ub), &sp,
                                       &gi) == BM_OK,
              "gpu huge-ratio sipg");
        CHECK(isfinite(ci.residual) && isfinite(gi.residual) &&
                  ci.residual > 1e20f &&
                  close_d(gi.residual, ci.residual, 1e-3, 0.0),
              "huge-ratio sipg residual %.6g vs %.6g", gi.residual,
              ci.residual);
        free(k);
        free(f);
        free(uc);
    }
    mesh_free(&M);
    bm_gpu_dg_free(gpu);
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
        RUN(test_hw_tiny_normal_range, dev, q);
        RUN(test_hw_extreme_summary_parity, dev, q);
        RUN(test_hw_private_matrix, dev, q);
        RUN(test_hw_hetero_splits_and_recal, dev, q);
        RUN(test_hw_hetero_solo_pick, dev, q);
        RUN(test_hw_single_cb_chaining_and_canaries, dev, q);
        RUN(test_hw_4caller_shared_engine_tsan, dev, q);
    }
    if (g_fails != 0) return 1;
    printf("dg_hw: all checks passed\n");
    return 0;
}
