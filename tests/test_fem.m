// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/fem.h>

static int g_fails = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: " fmt "\n", __FILE__, __LINE__,       \
                    ##__VA_ARGS__);                                            \
            g_fails++;                                                         \
        }                                                                      \
    } while (0)

static inline uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static double rand_sym(uint64_t *s)
{
    return ((double)(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0)) * 2.0 -
           1.0;
}

static double rel_l2_f32_f64(const float *got, const double *ref, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(got[i])) return INFINITY;
        double d = (double)got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

static double max_abs_f32_f64(const float *got, const double *ref, size_t n)
{
    double m = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(got[i])) return INFINITY;
        double d = fabs((double)got[i] - ref[i]);
        if (d > m) m = d;
    }
    return m;
}

static double max_abs_f64(const double *a, size_t n)
{
    double m = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double v = fabs(a[i]);
        if (v > m) m = v;
    }
    return m;
}

// ---------------------------------------------------------------------------
// Conforming 5-Tet-Per-Cube 3D Mesh Generator (100% Positive Signed Volumes)
// ---------------------------------------------------------------------------

typedef struct test_mesh {
    uint32_t nx, ny, nz;
    uint32_t nv, nt;
    float *x0;
    uint32_t *tets;
    float *dm_inv;
    float *vol;
    float *mass;
} test_mesh;

static void mesh_free(test_mesh *m)
{
    free(m->x0);
    free(m->tets);
    free(m->dm_inv);
    free(m->vol);
    free(m->mass);
    memset(m, 0, sizeof *m);
}

static inline uint32_t grid_vid(uint32_t ix, uint32_t iy, uint32_t iz,
                                uint32_t vx, uint32_t vy)
{
    return (iz * vy + iy) * vx + ix;
}

static void mesh_build_cube(test_mesh *m, uint32_t nx, uint32_t ny, uint32_t nz,
                            float rho, double jitter, uint64_t seed)
{
    memset(m, 0, sizeof *m);
    m->nx = nx;
    m->ny = ny;
    m->nz = nz;
    const uint32_t vx = nx + 1u, vy = ny + 1u, vz = nz + 1u;
    m->nv = vx * vy * vz;
    m->nt = 5u * nx * ny * nz;
    m->x0 = (float *)malloc((size_t)m->nv * 3u * sizeof(float));
    m->tets = (uint32_t *)malloc((size_t)m->nt * 4u * sizeof(uint32_t));
    m->dm_inv = (float *)calloc((size_t)m->nt * 9u, sizeof(float));
    m->vol = (float *)calloc((size_t)m->nt, sizeof(float));
    m->mass = (float *)calloc((size_t)m->nv, sizeof(float));

    const double hx = 1.0 / (double)nx;
    const double hy = 1.0 / (double)ny;
    const double hz = 1.0 / (double)nz;
    uint64_t rng = seed | 1ull;
    for (uint32_t iz = 0u; iz < vz; iz++) {
        for (uint32_t iy = 0u; iy < vy; iy++) {
            for (uint32_t ix = 0u; ix < vx; ix++) {
                uint32_t v = grid_vid(ix, iy, iz, vx, vy);
                double px = (double)ix * hx;
                double py = (double)iy * hy;
                double pz = (double)iz * hz;
                if (jitter > 0.0 && ix > 0u && ix < nx && iy > 0u && iy < ny &&
                    iz > 0u && iz < nz) {
                    px += jitter * hx * rand_sym(&rng);
                    py += jitter * hy * rand_sym(&rng);
                    pz += jitter * hz * rand_sym(&rng);
                }
                m->x0[3u * v + 0u] = (float)px;
                m->x0[3u * v + 1u] = (float)py;
                m->x0[3u * v + 2u] = (float)pz;
            }
        }
    }

    uint32_t e = 0u;
    for (uint32_t iz = 0u; iz < nz; iz++) {
        for (uint32_t iy = 0u; iy < ny; iy++) {
            for (uint32_t ix = 0u; ix < nx; ix++) {
                uint32_t c000 = grid_vid(ix, iy, iz, vx, vy);
                uint32_t c100 = grid_vid(ix + 1u, iy, iz, vx, vy);
                uint32_t c010 = grid_vid(ix, iy + 1u, iz, vx, vy);
                uint32_t c110 = grid_vid(ix + 1u, iy + 1u, iz, vx, vy);
                uint32_t c001 = grid_vid(ix, iy, iz + 1u, vx, vy);
                uint32_t c101 = grid_vid(ix + 1u, iy, iz + 1u, vx, vy);
                uint32_t c011 = grid_vid(ix, iy + 1u, iz + 1u, vx, vy);
                uint32_t c111 = grid_vid(ix + 1u, iy + 1u, iz + 1u, vx, vy);
                uint32_t t5[5][4];
                if (((ix + iy + iz) & 1u) == 0u) {
                    uint32_t tmp[5][4] = {
                        {c100, c110, c000, c101},
                        {c010, c000, c110, c011},
                        {c001, c000, c011, c101},
                        {c111, c110, c101, c011},
                        {c000, c110, c011, c101},
                    };
                    memcpy(t5, tmp, sizeof t5);
                } else {
                    uint32_t tmp[5][4] = {
                        {c000, c100, c010, c001},
                        {c110, c010, c100, c111},
                        {c101, c100, c001, c111},
                        {c011, c010, c111, c001},
                        {c100, c010, c001, c111},
                    };
                    memcpy(t5, tmp, sizeof t5);
                }
                for (int k = 0; k < 5; k++) {
                    m->tets[4u * e + 0u] = t5[k][0];
                    m->tets[4u * e + 1u] = t5[k][1];
                    m->tets[4u * e + 2u] = t5[k][2];
                    m->tets[4u * e + 3u] = t5[k][3];
                    e++;
                }
            }
        }
    }
    bm_status st = bm_cpu_fem_tet_prep_f32(m->nv, m->nt, m->x0, m->tets, rho,
                                           m->dm_inv, m->vol, m->mass, NULL,
                                           NULL);
    CHECK(st == BM_OK, "mesh_build_cube prep failed: %d", (int)st);
}

static void mesh_build_single_tet(test_mesh *m, float rho)
{
    memset(m, 0, sizeof *m);
    m->nv = 4u;
    m->nt = 1u;
    m->x0 = (float *)malloc(12u * sizeof(float));
    m->tets = (uint32_t *)malloc(4u * sizeof(uint32_t));
    m->dm_inv = (float *)calloc(9u, sizeof(float));
    m->vol = (float *)calloc(1u, sizeof(float));
    m->mass = (float *)calloc(4u, sizeof(float));
    const float coords[12] = {0.1f, -0.2f, 0.05f, 1.3f, 0.1f,  0.2f,
                              0.2f, 1.1f,  -0.1f, 0.0f, 0.15f, 1.25f};
    memcpy(m->x0, coords, sizeof coords);
    m->tets[0] = 0u;
    m->tets[1] = 1u;
    m->tets[2] = 2u;
    m->tets[3] = 3u;
    bm_status st = bm_cpu_fem_tet_prep_f32(m->nv, m->nt, m->x0, m->tets, rho,
                                           m->dm_inv, m->vol, m->mass, NULL,
                                           NULL);
    CHECK(st == BM_OK, "single tet prep failed: %d", (int)st);
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Reference Implementations
// ---------------------------------------------------------------------------

static void ref_prep_f64(uint32_t nv, uint32_t nt, const float *x0,
                         const uint32_t *tets, double rho, double *dm_inv,
                         double *vol, double *mass)
{
    memset(mass, 0, (size_t)nv * sizeof(double));
    for (uint32_t e = 0u; e < nt; e++) {
        uint32_t i0 = tets[4u * e + 0u], i1 = tets[4u * e + 1u];
        uint32_t i2 = tets[4u * e + 2u], i3 = tets[4u * e + 3u];
        double p0[3] = {x0[3u * i0], x0[3u * i0 + 1u], x0[3u * i0 + 2u]};
        double e1[3] = {x0[3u * i1] - p0[0], x0[3u * i1 + 1u] - p0[1],
                        x0[3u * i1 + 2u] - p0[2]};
        double e2[3] = {x0[3u * i2] - p0[0], x0[3u * i2 + 1u] - p0[1],
                        x0[3u * i2 + 2u] - p0[2]};
        double e3[3] = {x0[3u * i3] - p0[0], x0[3u * i3 + 1u] - p0[1],
                        x0[3u * i3 + 2u] - p0[2]};
        double c0[3] = {e2[1] * e3[2] - e2[2] * e3[1],
                        e2[2] * e3[0] - e2[0] * e3[2],
                        e2[0] * e3[1] - e2[1] * e3[0]};
        double c1[3] = {e3[1] * e1[2] - e3[2] * e1[1],
                        e3[2] * e1[0] - e3[0] * e1[2],
                        e3[0] * e1[1] - e3[1] * e1[0]};
        double c2[3] = {e1[1] * e2[2] - e1[2] * e2[1],
                        e1[2] * e2[0] - e1[0] * e2[2],
                        e1[0] * e2[1] - e1[1] * e2[0]};
        double det = e1[0] * c0[0] + e1[1] * c0[1] + e1[2] * c0[2];
        vol[e] = det / 6.0;
        double inv = 1.0 / det;
        double *m = dm_inv + (size_t)e * 9u;
        m[0] = c0[0] * inv;
        m[1] = c0[1] * inv;
        m[2] = c0[2] * inv;
        m[3] = c1[0] * inv;
        m[4] = c1[1] * inv;
        m[5] = c1[2] * inv;
        m[6] = c2[0] * inv;
        m[7] = c2[1] * inv;
        m[8] = c2[2] * inv;
        double mq = 0.25 * rho * vol[e];
        mass[i0] += mq;
        mass[i1] += mq;
        mass[i2] += mq;
        mass[i3] += mq;
    }
}

static double ref_neohookean_f64(uint32_t nv, uint32_t nt, const double *x,
                                 const uint32_t *tets, const float *dm_inv,
                                 const float *vol, double mu_g, double lam_g,
                                 const float *tet_lame, double *f_out,
                                 int accumulate)
{
    if (!accumulate) {
        memset(f_out, 0, (size_t)nv * 3u * sizeof(double));
    }
    double etot = 0.0;
    for (uint32_t e = 0u; e < nt; e++) {
        uint32_t i0 = tets[4u * e + 0u], i1 = tets[4u * e + 1u];
        uint32_t i2 = tets[4u * e + 2u], i3 = tets[4u * e + 3u];
        double Ds[3][3];
        for (int r = 0; r < 3; r++) {
            Ds[r][0] = x[3u * i1 + r] - x[3u * i0 + r];
            Ds[r][1] = x[3u * i2 + r] - x[3u * i0 + r];
            Ds[r][2] = x[3u * i3 + r] - x[3u * i0 + r];
        }
        double M[3][3];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++) M[r][c] = (double)dm_inv[9u * e + 3u * r + c];
        double F[3][3];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                F[r][c] = Ds[r][0] * M[0][c] + Ds[r][1] * M[1][c] +
                          Ds[r][2] * M[2][c];
        double C[3][3];
        C[0][0] = F[1][1] * F[2][2] - F[2][1] * F[1][2];
        C[1][0] = F[2][1] * F[0][2] - F[0][1] * F[2][2];
        C[2][0] = F[0][1] * F[1][2] - F[1][1] * F[0][2];
        C[0][1] = F[1][2] * F[2][0] - F[2][2] * F[1][0];
        C[1][1] = F[2][2] * F[0][0] - F[0][2] * F[2][0];
        C[2][1] = F[0][2] * F[1][0] - F[1][2] * F[0][0];
        C[0][2] = F[1][0] * F[2][1] - F[2][0] * F[1][1];
        C[1][2] = F[2][0] * F[0][1] - F[0][0] * F[2][1];
        C[2][2] = F[0][0] * F[1][1] - F[1][0] * F[0][1];

        double J = F[0][0] * C[0][0] + F[1][0] * C[1][0] + F[2][0] * C[2][0];
        double jm1 = J - 1.0;
        double ic = 0.0;
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++) ic += F[r][c] * F[r][c];
        double mu = tet_lame != NULL ? (double)tet_lame[2u * e] : mu_g;
        double lam = tet_lame != NULL ? (double)tet_lame[2u * e + 1u] : lam_g;
        double lamt = lam + mu;
        double ve = (double)vol[e];
        double psi = 0.5 * mu * (ic - 3.0) - mu * jm1 + 0.5 * lamt * jm1 * jm1;
        etot += ve * psi;
        double sc = lamt * jm1 - mu;
        double P[3][3];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++) P[r][c] = mu * F[r][c] + sc * C[r][c];
        double H[3][3];
        for (int r = 0; r < 3; r++)
            for (int a = 0; a < 3; a++)
                H[r][a] = -ve * (P[r][0] * M[a][0] + P[r][1] * M[a][1] +
                                 P[r][2] * M[a][2]);
        for (int r = 0; r < 3; r++) {
            f_out[3u * i0 + r] -= (H[r][0] + H[r][1] + H[r][2]);
            f_out[3u * i1 + r] += H[r][0];
            f_out[3u * i2 + r] += H[r][1];
            f_out[3u * i3 + r] += H[r][2];
        }
    }
    return etot;
}

static void ref_stiffness_f64(uint32_t nv, uint32_t nt, const double *u,
                              const uint32_t *tets, const float *dm_inv,
                              const float *vol, const float *mass,
                              double alpha_m, double mu_g, double lam_g,
                              const float *tet_lame, double *y_out)
{
    memset(y_out, 0, (size_t)nv * 3u * sizeof(double));
    for (uint32_t e = 0u; e < nt; e++) {
        uint32_t i0 = tets[4u * e + 0u], i1 = tets[4u * e + 1u];
        uint32_t i2 = tets[4u * e + 2u], i3 = tets[4u * e + 3u];
        double dU[3][3];
        for (int r = 0; r < 3; r++) {
            dU[r][0] = u[3u * i1 + r] - u[3u * i0 + r];
            dU[r][1] = u[3u * i2 + r] - u[3u * i0 + r];
            dU[r][2] = u[3u * i3 + r] - u[3u * i0 + r];
        }
        double M[3][3];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++) M[r][c] = (double)dm_inv[9u * e + 3u * r + c];
        double G[3][3];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                G[r][c] = dU[r][0] * M[0][c] + dU[r][1] * M[1][c] +
                          dU[r][2] * M[2][c];
        double mu = tet_lame != NULL ? (double)tet_lame[2u * e] : mu_g;
        double lam = tet_lame != NULL ? (double)tet_lame[2u * e + 1u] : lam_g;
        double tr = G[0][0] + G[1][1] + G[2][2];
        double S[3][3];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                S[r][c] = mu * (G[r][c] + G[c][r]) + (r == c ? lam * tr : 0.0);
        double ve = (double)vol[e];
        double H[3][3];
        for (int r = 0; r < 3; r++)
            for (int a = 0; a < 3; a++)
                H[r][a] = ve * (S[r][0] * M[a][0] + S[r][1] * M[a][1] +
                                S[r][2] * M[a][2]);
        for (int r = 0; r < 3; r++) {
            y_out[3u * i0 + r] -= (H[r][0] + H[r][1] + H[r][2]);
            y_out[3u * i1 + r] += H[r][0];
            y_out[3u * i2 + r] += H[r][1];
            y_out[3u * i3 + r] += H[r][2];
        }
    }
    if (alpha_m > 0.0 && mass != NULL) {
        for (uint32_t v = 0u; v < nv; v++) {
            double w = alpha_m * (double)mass[v];
            y_out[3u * v + 0u] += w * u[3u * v + 0u];
            y_out[3u * v + 1u] += w * u[3u * v + 1u];
            y_out[3u * v + 2u] += w * u[3u * v + 2u];
        }
    }
}

static void ref_explicit_f64(uint32_t nv, uint32_t nt, const uint32_t *tets,
                             const float *dm_inv, const float *vol,
                             const float *mass, const float *tet_lame,
                             const uint8_t *fixed, const float *f_ext,
                             double *x, double *v, double mu, double lam,
                             double dt, double damping, double gx, double gy,
                             double gz, uint32_t n_steps, int is_verlet)
{
    double *f = (double *)calloc((size_t)nv * 3u, sizeof(double));
    double damp = damping == 0.0 ? 1.0 : exp(-damping * dt);
    if (!is_verlet) {
        for (uint32_t s = 0u; s < n_steps; s++) {
            ref_neohookean_f64(nv, nt, x, tets, dm_inv, vol, mu, lam, tet_lame,
                               f, 0);
            for (uint32_t i = 0u; i < nv; i++) {
                if (fixed != NULL && fixed[i] != 0u) {
                    v[3u * i] = v[3u * i + 1u] = v[3u * i + 2u] = 0.0;
                    continue;
                }
                double inv_m = mass[i] > 0.0f ? (1.0 / (double)mass[i]) : 0.0;
                double g[3] = {gx, gy, gz};
                for (int k = 0; k < 3; k++) {
                    double fi = f[3u * i + k] +
                                (f_ext != NULL ? (double)f_ext[3u * i + k] : 0.0);
                    double a = g[k] + inv_m * fi;
                    v[3u * i + k] = damp * (v[3u * i + k] + dt * a);
                    x[3u * i + k] += dt * v[3u * i + k];
                }
            }
        }
    } else {
        ref_neohookean_f64(nv, nt, x, tets, dm_inv, vol, mu, lam, tet_lame, f,
                           0);
        for (uint32_t s = 0u; s < n_steps; s++) {
            for (uint32_t i = 0u; i < nv; i++) {
                if (fixed != NULL && fixed[i] != 0u) {
                    v[3u * i] = v[3u * i + 1u] = v[3u * i + 2u] = 0.0;
                    continue;
                }
                double inv_m = mass[i] > 0.0f ? (1.0 / (double)mass[i]) : 0.0;
                double g[3] = {gx, gy, gz};
                for (int k = 0; k < 3; k++) {
                    double fi = f[3u * i + k] +
                                (f_ext != NULL ? (double)f_ext[3u * i + k] : 0.0);
                    v[3u * i + k] += 0.5 * dt * (g[k] + inv_m * fi);
                    x[3u * i + k] += dt * v[3u * i + k];
                }
            }
            ref_neohookean_f64(nv, nt, x, tets, dm_inv, vol, mu, lam, tet_lame,
                               f, 0);
            for (uint32_t i = 0u; i < nv; i++) {
                if (fixed != NULL && fixed[i] != 0u) {
                    v[3u * i] = v[3u * i + 1u] = v[3u * i + 2u] = 0.0;
                    continue;
                }
                double inv_m = mass[i] > 0.0f ? (1.0 / (double)mass[i]) : 0.0;
                double g[3] = {gx, gy, gz};
                for (int k = 0; k < 3; k++) {
                    double fi = f[3u * i + k] +
                                (f_ext != NULL ? (double)f_ext[3u * i + k] : 0.0);
                    v[3u * i + k] =
                        damp * (v[3u * i + k] + 0.5 * dt * (g[k] + inv_m * fi));
                }
            }
        }
    }
    free(f);
}

// ---------------------------------------------------------------------------
// Non-HW CPU Tests: Validation, Pure-Double Physics Invariants, & 4T TSan
// ---------------------------------------------------------------------------

static void test_cpu_validation(void)
{
    bm_fem_params bad_t = {.threads = BM_FEM_MAX_THREADS + 1u, .flags = 0u};
    CHECK(bm_fem_params_check(&bad_t, 0u) == BM_ERR_RANGE, "threads > max");
    bm_fem_params bad_f = {.threads = 0u, .flags = 1u << 10};
    CHECK(bm_fem_params_check(&bad_f, 0u) == BM_ERR_ARG, "unknown flag");
    bm_fem_material bad_m = {.mu = 0.0f, .lambda = 1.0f};
    CHECK(bm_fem_material_check(&bad_m) == BM_ERR_ARG, "mu <= 0");
    bm_fem_material nan_m = {.mu = 1.0f, .lambda = NAN};
    CHECK(bm_fem_material_check(&nan_m) == BM_ERR_ARG, "nan lambda");

    bm_fem_pcg_params bad_pcg = {.mu = 1.0f, .lambda = 1.0f, .alpha_m = -1.0f};
    CHECK(bm_fem_pcg_params_check(&bad_pcg) == BM_ERR_ARG, "neg alpha_m");
    bm_fem_explicit_params bad_exp = {.mu = 1.0f,
                                      .lambda = 1.0f,
                                      .dt = 0.0f,
                                      .n_steps = 1u};
    CHECK(bm_fem_explicit_params_check(&bad_exp) == BM_ERR_ARG, "dt == 0");

    // Degenerate / inverted tet detection + OOB vertex index detection.
    float x0[12] = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, -1}; // inverted det = -1
    uint32_t t_inv[4] = {0, 1, 2, 3};
    uint32_t t_oob[4] = {0, 1, 2, 4};
    float dm[9], vol[1], mass[4];
    bm_fem_prep_info pinfo;
    CHECK(bm_cpu_fem_tet_prep_f32(4u, 1u, x0, t_inv, 1.0f, dm, vol, mass, NULL,
                                  &pinfo) == BM_ERR_FORMAT,
          "inverted rest tet must return BM_ERR_FORMAT");
    CHECK(pinfo.degenerate_tets == 1u, "degenerate_tets == 1");
    CHECK(bm_cpu_fem_tet_prep_f32(4u, 1u, x0, t_oob, 1.0f, dm, vol, mass, NULL,
                                  &pinfo) == BM_ERR_RANGE,
          "OOB tet index must return BM_ERR_RANGE");
    CHECK(bm_cpu_fem_tet_prep_f32(4u, 1u, x0, t_inv, 1.0f, dm, vol, x0, NULL,
                                  NULL) == BM_ERR_ARG,
          "aliased mass/x0 must return BM_ERR_ARG");
}

static void test_cpu_prep_and_conservation(void)
{
    test_mesh m;
    const float rho = 2.75f;
    mesh_build_cube(&m, 5u, 6u, 7u, rho, 0.12, 11801ull);

    double *r_dm = (double *)malloc((size_t)m.nt * 9u * sizeof(double));
    double *r_vol = (double *)malloc((size_t)m.nt * sizeof(double));
    double *r_mass = (double *)malloc((size_t)m.nv * sizeof(double));
    ref_prep_f64(m.nv, m.nt, m.x0, m.tets, rho, r_dm, r_vol, r_mass);

    bm_fem_prep_info info;
    CHECK(bm_cpu_fem_tet_prep_f32(m.nv, m.nt, m.x0, m.tets, rho, m.dm_inv,
                                  m.vol, m.mass, NULL, &info) == BM_OK,
          "prep ok");
    CHECK(info.degenerate_tets == 0u && info.oob_tets == 0u, "no bad tets");
    CHECK(rel_l2_f32_f64(m.dm_inv, r_dm, (size_t)m.nt * 9u) < 1e-6,
          "dm_inv vs double");
    CHECK(rel_l2_f32_f64(m.vol, r_vol, m.nt) < 1e-6, "vol vs double");
    CHECK(rel_l2_f32_f64(m.mass, r_mass, m.nv) < 1e-6, "mass vs double");

    // Exact Dm * Dm_inv == I_3 across every tet.
    double max_id_err = 0.0;
    double sum_vol = 0.0, sum_mass = 0.0;
    for (uint32_t e = 0u; e < m.nt; e++) {
        uint32_t i0 = m.tets[4u * e + 0u], i1 = m.tets[4u * e + 1u];
        uint32_t i2 = m.tets[4u * e + 2u], i3 = m.tets[4u * e + 3u];
        double Dm[3][3];
        for (int r = 0; r < 3; r++) {
            Dm[r][0] = (double)m.x0[3u * i1 + r] - (double)m.x0[3u * i0 + r];
            Dm[r][1] = (double)m.x0[3u * i2 + r] - (double)m.x0[3u * i0 + r];
            Dm[r][2] = (double)m.x0[3u * i3 + r] - (double)m.x0[3u * i0 + r];
        }
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                double prod = 0.0;
                for (int k = 0; k < 3; k++) {
                    prod += Dm[r][k] * (double)m.dm_inv[9u * e + 3u * k + c];
                }
                double err = fabs(prod - (r == c ? 1.0 : 0.0));
                if (err > max_id_err) max_id_err = err;
            }
        }
        sum_vol += (double)m.vol[e];
    }
    for (uint32_t v = 0u; v < m.nv; v++) sum_mass += (double)m.mass[v];
    CHECK(max_id_err < 1e-5, "Dm * Dm_inv == I_3 err=%.3e", max_id_err);
    CHECK(fabs(sum_vol - 1.0) < 1e-5, "cube vol=%.8f", sum_vol);
    CHECK(fabs(sum_mass - (double)rho * sum_vol) < 1e-4,
          "mass conservation sum_m=%.6f rho*sum_v=%.6f", sum_mass,
          (double)rho * sum_vol);

    free(r_dm);
    free(r_vol);
    free(r_mass);
    mesh_free(&m);
}

static void test_cpu_neohookean_physics(void)
{
    test_mesh m;
    mesh_build_cube(&m, 5u, 4u, 5u, 1.5f, 0.08, 11802ull);
    const bm_fem_material mat = {.mu = 12.5f, .lambda = 28.0f};
    const size_t n3 = (size_t)m.nv * 3u;
    float *x = (float *)malloc(n3 * sizeof(float));
    float *f = (float *)malloc(n3 * sizeof(float));
    double *xd = (double *)malloc(n3 * sizeof(double));
    double *fd = (double *)malloc(n3 * sizeof(double));

    // 1. Exact zero stress & energy at rest x == x0.
    double e_rest = 1.0;
    CHECK(bm_cpu_fem_tet_neohookean_f32(m.nv, m.nt, m.x0, m.tets, m.dm_inv,
                                        m.vol, &mat, NULL, NULL, f, &e_rest,
                                        NULL, NULL) == BM_OK,
          "rest nh ok");
    double max_f_rest = 0.0;
    for (size_t i = 0u; i < n3; i++) {
        if (fabs((double)f[i]) > max_f_rest) max_f_rest = fabs((double)f[i]);
    }
    CHECK(fabs(e_rest) < 1e-5 && max_f_rest < 1e-4,
          "rest E=%.3e max|f|=%.3e", e_rest, max_f_rest);

    // 2. Large nonlinear deformation + pure-double parity + Newton 3rd law +
    //    torque-free + coloring parity + accumulate flag + per-tet Lame.
    uint64_t rng = 11803ull;
    for (uint32_t v = 0u; v < m.nv; v++) {
        double x0 = m.x0[3u * v + 0u], y0 = m.x0[3u * v + 1u],
               z0 = m.x0[3u * v + 2u];
        x[3u * v + 0u] = (float)(x0 * 1.15 + 0.12 * y0 + 0.04 * rand_sym(&rng));
        x[3u * v + 1u] = (float)(y0 * 0.92 - 0.08 * z0 + 0.04 * rand_sym(&rng));
        x[3u * v + 2u] = (float)(z0 * 1.08 + 0.06 * x0 + 0.04 * rand_sym(&rng));
        xd[3u * v + 0u] = (double)x[3u * v + 0u];
        xd[3u * v + 1u] = (double)x[3u * v + 1u];
        xd[3u * v + 2u] = (double)x[3u * v + 2u];
    }

    double e_cpu = 0.0;
    double e_ref = ref_neohookean_f64(m.nv, m.nt, xd, m.tets, m.dm_inv, m.vol,
                                      mat.mu, mat.lambda, NULL, fd, 0);
    CHECK(bm_cpu_fem_tet_neohookean_f32(m.nv, m.nt, x, m.tets, m.dm_inv, m.vol,
                                        &mat, NULL, NULL, f, &e_cpu, NULL,
                                        NULL) == BM_OK,
          "deformed nh ok");
    CHECK(rel_l2_f32_f64(f, fd, n3) < 1e-5 &&
              max_abs_f32_f64(f, fd, n3) < 1e-4 * (max_abs_f64(fd, n3) + 1.0),
          "nh f rel_l2=%.3e max_abs=%.3e", rel_l2_f32_f64(f, fd, n3),
          max_abs_f32_f64(f, fd, n3));
    CHECK(fabs(e_cpu - e_ref) <= 1e-5 * fabs(e_ref) + 1e-6,
          "nh energy cpu=%.8f ref=%.8f", e_cpu, e_ref);

    // Newton's 3rd law: sum_v f_v == 0 and net torque sum_v (x_v x f_v) == 0.
    double sum_f[3] = {0, 0, 0}, sum_tau[3] = {0, 0, 0}, l1_f = 0.0;
    for (uint32_t v = 0u; v < m.nv; v++) {
        double fx = f[3u * v], fy = f[3u * v + 1u], fz = f[3u * v + 2u];
        double px = x[3u * v], py = x[3u * v + 1u], pz = x[3u * v + 2u];
        sum_f[0] += fx;
        sum_f[1] += fy;
        sum_f[2] += fz;
        sum_tau[0] += py * fz - pz * fy;
        sum_tau[1] += pz * fx - px * fz;
        sum_tau[2] += px * fy - py * fx;
        l1_f += fabs(fx) + fabs(fy) + fabs(fz);
    }
    CHECK(sqrt(sum_f[0] * sum_f[0] + sum_f[1] * sum_f[1] +
               sum_f[2] * sum_f[2]) < 1e-5 * l1_f,
          "Newton 3rd law sum_f");
    CHECK(sqrt(sum_tau[0] * sum_tau[0] + sum_tau[1] * sum_tau[1] +
               sum_tau[2] * sum_tau[2]) < 1e-5 * l1_f,
          "Torque-free internal forces");

    // 3. Conflict-free coloring + reordered parity + per-tet Lame.
    bm_fem_tet_coloring col, col_re;
    CHECK(bm_fem_tet_coloring_build(m.nv, m.nt, m.tets, &col) == BM_OK,
          "coloring build ok");
    CHECK(col.n_colors > 0u && col.n_colors <= 64u, "n_colors=%u", col.n_colors);
    float *f_col = (float *)malloc(n3 * sizeof(float));
    double e_col = 0.0;
    CHECK(bm_cpu_fem_tet_neohookean_f32(m.nv, m.nt, x, m.tets, m.dm_inv, m.vol,
                                        &mat, NULL, &col, f_col, &e_col, NULL,
                                        NULL) == BM_OK,
          "colored nh ok");
    CHECK(rel_l2_f32_f64(f_col, fd, n3) < 1e-5 &&
              fabs(e_col - e_ref) <= 1e-5 * fabs(e_ref) + 1e-6,
          "colored nh parity");

    uint32_t *t_re = (uint32_t *)malloc((size_t)m.nt * 4u * sizeof(uint32_t));
    float *dm_re = (float *)malloc((size_t)m.nt * 9u * sizeof(float));
    float *v_re = (float *)malloc((size_t)m.nt * sizeof(float));
    float *lame = (float *)malloc((size_t)m.nt * 2u * sizeof(float));
    float *lame_re = (float *)malloc((size_t)m.nt * 2u * sizeof(float));
    for (uint32_t e = 0u; e < m.nt; e++) {
        lame[2u * e + 0u] = 8.0f + (float)(e % 7u);
        lame[2u * e + 1u] = 15.0f + 2.0f * (float)(e % 5u);
    }
    CHECK(bm_fem_tet_reorder_f32(&col, m.tets, m.dm_inv, m.vol, lame, t_re,
                                 dm_re, v_re, lame_re, &col_re) == BM_OK,
          "reorder ok");
    CHECK(bm_fem_tet_reorder_f32(&col, m.tets, m.dm_inv, m.vol, lame, t_re,
                                 dm_re, v_re, lame_re, &col) == BM_ERR_ARG,
          "reorder dst_coloring == src_coloring must return BM_ERR_ARG");
    CHECK(bm_fem_tet_reorder_f32(&col, m.tets, m.dm_inv, m.vol, lame,
                                 (uint32_t *)dm_re, dm_re, v_re, lame_re,
                                 NULL) == BM_ERR_ARG,
          "reorder overlapping outputs must return BM_ERR_ARG");
    CHECK(bm_fem_tet_reorder_f32(&col, m.tets, m.dm_inv, m.vol, lame,
                                 (uint32_t *)m.dm_inv, dm_re, v_re, lame_re,
                                 NULL) == BM_ERR_ARG,
          "reorder cross-overlapping out/in must return BM_ERR_ARG");
    {
        uint32_t bad_ord = col.tet_order[0];
        col.tet_order[0] = m.nt;
        CHECK(bm_fem_tet_reorder_f32(&col, m.tets, m.dm_inv, m.vol, lame, t_re,
                                     dm_re, v_re, lame_re, NULL) == BM_ERR_ARG,
              "reorder OOB tet_order must return BM_ERR_ARG");
        float *di_tmp = (float *)malloc((size_t)m.nv * 9u * sizeof(float));
        CHECK(bm_cpu_fem_tet_diag_f32(m.nv, m.nt, m.tets, m.dm_inv, m.vol,
                                      m.mass, 1.0f, &mat, NULL, &col, di_tmp,
                                      NULL) == BM_ERR_ARG,
              "diag OOB tet_order must return BM_ERR_ARG");
        free(di_tmp);
        col.tet_order[0] = bad_ord;
    }
    double e_lame_ref = ref_neohookean_f64(m.nv, m.nt, xd, m.tets, m.dm_inv,
                                           m.vol, 1.0, 1.0, lame, fd, 0);
    double e_lame = 0.0;
    CHECK(bm_cpu_fem_tet_neohookean_f32(m.nv, m.nt, x, t_re, dm_re, v_re, NULL,
                                        lame_re, &col_re, f_col, &e_lame, NULL,
                                        NULL) == BM_OK,
          "reordered per-tet lame nh ok");
    CHECK(rel_l2_f32_f64(f_col, fd, n3) < 1e-5 &&
              fabs(e_lame - e_lame_ref) <= 1e-5 * fabs(e_lame_ref) + 1e-6,
          "reordered per-tet lame parity");

    // 4. Rigid-rotation invariance: f(R x + t) == R f(x) and E(R x + t) == E(x).
    const double th = 0.73, ph = -0.41;
    const double c1 = cos(th), s1 = sin(th), c2 = cos(ph), s2 = sin(ph);
    const double R[3][3] = {
        {c1 * c2, -s1, c1 * s2},
        {s1 * c2, c1, s1 * s2},
        {-s2, 0.0, c2},
    };
    float *xr = (float *)malloc(n3 * sizeof(float));
    float *fr = (float *)malloc(n3 * sizeof(float));
    for (uint32_t v = 0u; v < m.nv; v++) {
        double p[3] = {x[3u * v], x[3u * v + 1u], x[3u * v + 2u]};
        for (int r = 0; r < 3; r++) {
            xr[3u * v + r] = (float)(R[r][0] * p[0] + R[r][1] * p[1] +
                                     R[r][2] * p[2] + (double)(r + 1) * 0.7);
        }
    }
    double e_rot = 0.0;
    CHECK(bm_cpu_fem_tet_neohookean_f32(m.nv, m.nt, xr, m.tets, m.dm_inv, m.vol,
                                        &mat, NULL, NULL, fr, &e_rot, NULL,
                                        NULL) == BM_OK,
          "rot nh ok");
    double *rf = (double *)malloc(n3 * sizeof(double));
    for (uint32_t v = 0u; v < m.nv; v++) {
        double fv[3] = {f[3u * v], f[3u * v + 1u], f[3u * v + 2u]};
        for (int r = 0; r < 3; r++) {
            rf[3u * v + r] = R[r][0] * fv[0] + R[r][1] * fv[1] + R[r][2] * fv[2];
        }
    }
    CHECK(rel_l2_f32_f64(fr, rf, n3) < 2e-5 &&
              fabs(e_rot - e_cpu) <= 2e-5 * fabs(e_cpu) + 1e-5,
          "rotation invariance f_err=%.3e e_err=%.3e",
          rel_l2_f32_f64(fr, rf, n3), fabs(e_rot - e_cpu));

    // 5. Inversion safety (J < 0): mirror x coordinate (J == -1 on every tet!).
    for (uint32_t v = 0u; v < m.nv; v++) {
        xr[3u * v + 0u] = -x[3u * v + 0u];
        xr[3u * v + 1u] = x[3u * v + 1u];
        xr[3u * v + 2u] = x[3u * v + 2u];
        xd[3u * v + 0u] = (double)xr[3u * v + 0u];
        xd[3u * v + 1u] = (double)xr[3u * v + 1u];
        xd[3u * v + 2u] = (double)xr[3u * v + 2u];
    }
    double e_inv = 0.0;
    double e_inv_ref = ref_neohookean_f64(m.nv, m.nt, xd, m.tets, m.dm_inv,
                                          m.vol, mat.mu, mat.lambda, NULL, fd,
                                          0);
    CHECK(bm_cpu_fem_tet_neohookean_f32(m.nv, m.nt, xr, m.tets, m.dm_inv, m.vol,
                                        &mat, NULL, NULL, fr, &e_inv, NULL,
                                        NULL) == BM_OK,
          "inverted nh ok");
    CHECK(isfinite(e_inv) && e_inv > 0.0 &&
              rel_l2_f32_f64(fr, fd, n3) < 1e-5 &&
              fabs(e_inv - e_inv_ref) <= 1e-5 * fabs(e_inv_ref),
          "inversion safety J < 0 err=%.3e E=%.4f", rel_l2_f32_f64(fr, fd, n3),
          e_inv);

    // 6. Central finite differences: f_v == -dE/dx_v across 16 sampled DOFs.
    for (size_t i = 0u; i < n3; i++) xd[i] = (double)x[i];
    double *tmp_f = (double *)malloc(n3 * sizeof(double));
    const double eps = 1e-6;
    double max_fd_err = 0.0;
    for (uint32_t s = 0u; s < 16u; s++) {
        size_t dof = ((size_t)s * 17u + 5u) % n3;
        double orig = xd[dof];
        xd[dof] = orig + eps;
        double ep = ref_neohookean_f64(m.nv, m.nt, xd, m.tets, m.dm_inv, m.vol,
                                       mat.mu, mat.lambda, NULL, tmp_f, 0);
        xd[dof] = orig - eps;
        double em = ref_neohookean_f64(m.nv, m.nt, xd, m.tets, m.dm_inv, m.vol,
                                       mat.mu, mat.lambda, NULL, tmp_f, 0);
        xd[dof] = orig;
        double fd_val = -(ep - em) / (2.0 * eps);
        double err = fabs((double)f[dof] - fd_val) / (fabs(fd_val) + 1.0);
        if (err > max_fd_err) max_fd_err = err;
    }
    CHECK(max_fd_err < 1e-4, "central FD f == -dE/dx max_rel=%.3e", max_fd_err);

    free(tmp_f);
    free(rf);
    free(xr);
    free(fr);
    free(f_col);
    free(t_re);
    free(dm_re);
    free(v_re);
    free(lame);
    free(lame_re);
    bm_fem_tet_coloring_free(&col);
    bm_fem_tet_coloring_free(&col_re);
    free(x);
    free(f);
    free(xd);
    free(fd);
    mesh_free(&m);
}

static void test_cpu_stiffness_diag_pcg_explicit(void)
{
    test_mesh m;
    mesh_build_cube(&m, 5u, 5u, 5u, 1.2f, 0.05, 11804ull);
    const bm_fem_material mat = {.mu = 8.0f, .lambda = 16.0f};
    const size_t n3 = (size_t)m.nv * 3u;
    float *u = (float *)malloc(n3 * sizeof(float));
    float *v = (float *)malloc(n3 * sizeof(float));
    float *ku = (float *)malloc(n3 * sizeof(float));
    float *kv = (float *)malloc(n3 * sizeof(float));
    double *ud = (double *)malloc(n3 * sizeof(double));
    double *kd = (double *)malloc(n3 * sizeof(double));

    uint64_t rng = 11805ull;
    for (size_t i = 0u; i < n3; i++) {
        u[i] = (float)(0.2 * rand_sym(&rng));
        v[i] = (float)(0.2 * rand_sym(&rng));
        ud[i] = (double)u[i];
    }

    // 1. Pure-double parity + exact symmetry u^T K v == v^T K u + PSD.
    ref_stiffness_f64(m.nv, m.nt, ud, m.tets, m.dm_inv, m.vol, m.mass, 0.0,
                      mat.mu, mat.lambda, NULL, kd);
    CHECK(bm_cpu_fem_tet_stiffness_f32(m.nv, m.nt, u, m.tets, m.dm_inv, m.vol,
                                       NULL, 0.0f, &mat, NULL, NULL, ku, NULL,
                                       NULL) == BM_OK,
          "K*u ok");
    CHECK(bm_cpu_fem_tet_stiffness_f32(m.nv, m.nt, v, m.tets, m.dm_inv, m.vol,
                                       NULL, 0.0f, &mat, NULL, NULL, kv, NULL,
                                       NULL) == BM_OK,
          "K*v ok");
    CHECK(rel_l2_f32_f64(ku, kd, n3) < 1e-5, "K*u rel_l2=%.3e",
          rel_l2_f32_f64(ku, kd, n3));

    double uKv = 0.0, vKu = 0.0, uKu = 0.0, n_u = 0.0, n_kv = 0.0;
    for (size_t i = 0u; i < n3; i++) {
        uKv += (double)u[i] * kv[i];
        vKu += (double)v[i] * ku[i];
        uKu += (double)u[i] * ku[i];
        n_u += (double)u[i] * u[i];
        n_kv += (double)kv[i] * kv[i];
    }
    CHECK(fabs(uKv - vKu) < 1e-5 * sqrt(n_u * n_kv),
          "symmetry uKv=%.6f vKu=%.6f", uKv, vKu);
    CHECK(uKu > 0.0, "PSD u^T K u=%.6f > 0", uKu);

    // 2. Exact 6-DOF rigid-body nullspace (3 translations + 3 infinitesimal rots).
    for (int mode = 0; mode < 6; mode++) {
        for (uint32_t i = 0u; i < m.nv; i++) {
            float px = m.x0[3u * i], py = m.x0[3u * i + 1u],
                  pz = m.x0[3u * i + 2u];
            float rx = 0, ry = 0, rz = 0;
            if (mode == 0) rx = 1.0f;
            else if (mode == 1) ry = 1.0f;
            else if (mode == 2) rz = 1.0f;
            else if (mode == 3) { ry = -pz; rz = py; }
            else if (mode == 4) { rx = pz; rz = -px; }
            else { rx = -py; ry = px; }
            v[3u * i + 0u] = rx;
            v[3u * i + 1u] = ry;
            v[3u * i + 2u] = rz;
        }
        CHECK(bm_cpu_fem_tet_stiffness_f32(m.nv, m.nt, v, m.tets, m.dm_inv,
                                           m.vol, NULL, 0.0f, &mat, NULL, NULL,
                                           kv, NULL, NULL) == BM_OK,
              "rigid mode %d", mode);
        double norm_kv = 0.0;
        for (size_t i = 0u; i < n3; i++) norm_kv += (double)kv[i] * kv[i];
        CHECK(sqrt(norm_kv) < 1e-4, "rigid nullspace mode %d ||Kv||=%.3e", mode,
              sqrt(norm_kv));
    }

    // 3. Exact analytical Jacobian parity with Neo-Hookean around x0!
    const double eps = 1e-6;
    for (size_t i = 0u; i < n3; i++) ud[i] = (double)m.x0[i] + eps * (double)u[i];
    double *fp = (double *)malloc(n3 * sizeof(double));
    double *fm = (double *)malloc(n3 * sizeof(double));
    ref_neohookean_f64(m.nv, m.nt, ud, m.tets, m.dm_inv, m.vol, mat.mu,
                       mat.lambda, NULL, fp, 0);
    for (size_t i = 0u; i < n3; i++) ud[i] = (double)m.x0[i] - eps * (double)u[i];
    ref_neohookean_f64(m.nv, m.nt, ud, m.tets, m.dm_inv, m.vol, mat.mu,
                       mat.lambda, NULL, fm, 0);
    for (size_t i = 0u; i < n3; i++) fp[i] = -(fp[i] - fm[i]) / (2.0 * eps);
    CHECK(rel_l2_f32_f64(ku, fp, n3) < 1e-5,
          "Jacobian parity -df_NH/dx(x0)*u == K*u rel=%.3e",
          rel_l2_f32_f64(ku, fp, n3));
    free(fp);
    free(fm);

    // 4. Exact 3x3 Block-Jacobi diagonal check vs basis-vector extraction.
    const float alpha_m = 3.5f;
    float *diag_inv = (float *)malloc((size_t)m.nv * 9u * sizeof(float));
    CHECK(bm_cpu_fem_tet_diag_f32(m.nv, m.nt, m.tets, m.dm_inv, m.vol, m.mass,
                                  alpha_m, &mat, NULL, NULL, diag_inv,
                                  NULL) == BM_OK,
          "diag_inv ok");
    for (uint32_t s = 0u; s < 6u; s++) {
        uint32_t vid = (s * 37u + 13u) % m.nv;
        double D[3][3];
        for (int c = 0; c < 3; c++) {
            memset(v, 0, n3 * sizeof(float));
            v[3u * vid + c] = 1.0f;
            CHECK(bm_cpu_fem_tet_stiffness_f32(m.nv, m.nt, v, m.tets, m.dm_inv,
                                               m.vol, m.mass, alpha_m, &mat,
                                               NULL, NULL, kv, NULL,
                                               NULL) == BM_OK,
                  "diag probe ok");
            for (int r = 0; r < 3; r++) D[r][c] = (double)kv[3u * vid + r];
        }
        double err = 0.0;
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                double prod = 0.0;
                for (int k = 0; k < 3; k++) {
                    prod += (double)diag_inv[9u * vid + 3u * r + k] * D[k][c];
                }
                double e = fabs(prod - (r == c ? 1.0 : 0.0));
                if (e > err) err = e;
            }
        }
        CHECK(err < 1e-5, "3x3 Block-Jacobi inv*D==I vid=%u err=%.3e", vid, err);
    }

    // 5. Matrix-Free Block-Jacobi PCG with inhomogeneous Dirichlet BCs.
    uint8_t *fixed = (uint8_t *)calloc(m.nv, sizeof(uint8_t));
    float *u_bc = (float *)calloc(n3, sizeof(float));
    float *rhs = (float *)calloc(n3, sizeof(float));
    float *u_sol = (float *)calloc(n3, sizeof(float));
    for (uint32_t i = 0u; i < m.nv; i++) {
        if (m.x0[3u * i + 2u] < 1e-5f) {
            fixed[i] = 1u;
            u_bc[3u * i + 0u] = 0.02f * m.x0[3u * i + 0u];
            u_bc[3u * i + 1u] = -0.01f * m.x0[3u * i + 1u];
            u_bc[3u * i + 2u] = 0.005f;
        }
        rhs[3u * i + 0u] = 0.1f * sinf(3.0f * m.x0[3u * i + 0u]);
        rhs[3u * i + 1u] = -0.2f * m.mass[i];
        rhs[3u * i + 2u] = 0.05f * cosf(2.0f * m.x0[3u * i + 1u]);
    }
    bm_fem_pcg_params pp = {.mu = mat.mu,
                            .lambda = mat.lambda,
                            .alpha_m = 0.0f,
                            .max_iters = 200u,
                            .rtol = 1e-5,
                            .threads = 0u,
                            .flags = 0u};
    bm_fem_pcg_info pinfo;
    CHECK(bm_cpu_fem_tet_pcg_solve_f32(m.nv, m.nt, m.tets, m.dm_inv, m.vol,
                                       m.mass, NULL, fixed, u_bc, rhs, NULL,
                                       NULL, u_sol, &pp, &pinfo) == BM_OK,
          "cpu pcg ok");
    CHECK(pinfo.converged == 1 && pinfo.rel_residual <= 1e-5,
          "cpu pcg conv=%d it=%u rel=%.3e", pinfo.converged, pinfo.iters,
          pinfo.rel_residual);
    // Exact Dirichlet check + independent pure-double true residual check.
    for (uint32_t i = 0u; i < m.nv; i++) {
        if (fixed[i]) {
            CHECK(u_sol[3u * i + 0u] == u_bc[3u * i + 0u] &&
                      u_sol[3u * i + 1u] == u_bc[3u * i + 1u] &&
                      u_sol[3u * i + 2u] == u_bc[3u * i + 2u],
                  "exact Dirichlet BC at v=%u", i);
        }
        ud[3u * i + 0u] = (double)u_sol[3u * i + 0u];
        ud[3u * i + 1u] = (double)u_sol[3u * i + 1u];
        ud[3u * i + 2u] = (double)u_sol[3u * i + 2u];
    }
    ref_stiffness_f64(m.nv, m.nt, ud, m.tets, m.dm_inv, m.vol, m.mass, 0.0,
                      mat.mu, mat.lambda, NULL, kd);
    double true_r2 = 0.0;
    for (uint32_t i = 0u; i < m.nv; i++) {
        if (fixed[i]) continue;
        for (int k = 0; k < 3; k++) {
            double ri = (double)rhs[3u * i + k] - kd[3u * i + k];
            true_r2 += ri * ri;
        }
    }
    double true_rel = sqrt(true_r2) / pinfo.rhs_norm;
    CHECK(true_rel <= 1e-4, "true double PCG residual=%.3e", true_rel);

    // 6. Explicit Symplectic Euler & Velocity-Verlet parity + free-body
    //    linear/angular momentum and symplectic energy conservation!
    float *xe = (float *)malloc(n3 * sizeof(float));
    float *ve = (float *)malloc(n3 * sizeof(float));
    double *xed = (double *)malloc(n3 * sizeof(double));
    double *ved = (double *)malloc(n3 * sizeof(double));
    for (uint32_t i = 0u; i < m.nv; i++) {
        // Stretch + initial spin, free body (no fixed, no gravity, no damping).
        xe[3u * i + 0u] = m.x0[3u * i + 0u] * 1.04f;
        xe[3u * i + 1u] = m.x0[3u * i + 1u] * 0.97f;
        xe[3u * i + 2u] = m.x0[3u * i + 2u] * 1.02f;
        ve[3u * i + 0u] = 0.15f - 0.10f * (m.x0[3u * i + 1u] - 0.5f);
        ve[3u * i + 1u] = -0.08f + 0.10f * (m.x0[3u * i + 0u] - 0.5f);
        ve[3u * i + 2u] = 0.05f;
        for (int k = 0; k < 3; k++) {
            xed[3u * i + k] = (double)xe[3u * i + k];
            ved[3u * i + k] = (double)ve[3u * i + k];
        }
    }
    double p0[3] = {0, 0, 0}, L0[3] = {0, 0, 0}, ke0 = 0.0;
    for (uint32_t i = 0u; i < m.nv; i++) {
        double mi = (double)m.mass[i];
        double rx = xe[3u * i], ry = xe[3u * i + 1u], rz = xe[3u * i + 2u];
        double vx = ve[3u * i], vy = ve[3u * i + 1u], vz = ve[3u * i + 2u];
        p0[0] += mi * vx;
        p0[1] += mi * vy;
        p0[2] += mi * vz;
        L0[0] += mi * (ry * vz - rz * vy);
        L0[1] += mi * (rz * vx - rx * vz);
        L0[2] += mi * (rx * vy - ry * vx);
        ke0 += 0.5 * mi * (vx * vx + vy * vy + vz * vz);
    }
    double pe0 = 0.0;
    CHECK(bm_cpu_fem_tet_neohookean_f32(m.nv, m.nt, xe, m.tets, m.dm_inv, m.vol,
                                        &mat, NULL, NULL, ku, &pe0, NULL,
                                        NULL) == BM_OK,
          "init pe0 ok");

    bm_fem_explicit_params ep = {.mu = mat.mu,
                                 .lambda = mat.lambda,
                                 .dt = 1.0e-3f,
                                 .damping = 0.0f,
                                 .gx = 0.0f,
                                 .gy = 0.0f,
                                 .gz = 0.0f,
                                 .n_steps = 40u,
                                 .threads = 0u,
                                 .flags = BM_FEM_EXPLICIT_VERLET};
    bm_fem_explicit_info einfo;
    CHECK(bm_cpu_fem_tet_explicit_steps_f32(m.nv, m.nt, m.tets, m.dm_inv, m.vol,
                                            m.mass, NULL, NULL, NULL, NULL, xe,
                                            ve, NULL, &ep, &einfo) == BM_OK,
          "verlet 40 steps ok");
    ref_explicit_f64(m.nv, m.nt, m.tets, m.dm_inv, m.vol, m.mass, NULL, NULL,
                     NULL, xed, ved, mat.mu, mat.lambda, ep.dt, 0.0, 0.0, 0.0,
                     0.0, ep.n_steps, 1);
    CHECK(rel_l2_f32_f64(xe, xed, n3) < 1e-5 &&
              rel_l2_f32_f64(ve, ved, n3) < 1e-4,
          "verlet parity x=%.3e v=%.3e", rel_l2_f32_f64(xe, xed, n3),
          rel_l2_f32_f64(ve, ved, n3));

    double p1[3] = {0, 0, 0}, L1[3] = {0, 0, 0};
    for (uint32_t i = 0u; i < m.nv; i++) {
        double mi = (double)m.mass[i];
        double rx = xe[3u * i], ry = xe[3u * i + 1u], rz = xe[3u * i + 2u];
        double vx = ve[3u * i], vy = ve[3u * i + 1u], vz = ve[3u * i + 2u];
        p1[0] += mi * vx;
        p1[1] += mi * vy;
        p1[2] += mi * vz;
        L1[0] += mi * (ry * vz - rz * vy);
        L1[1] += mi * (rz * vx - rx * vz);
        L1[2] += mi * (rx * vy - ry * vx);
    }
    double dp = sqrt((p1[0] - p0[0]) * (p1[0] - p0[0]) +
                     (p1[1] - p0[1]) * (p1[1] - p0[1]) +
                     (p1[2] - p0[2]) * (p1[2] - p0[2]));
    double dL = sqrt((L1[0] - L0[0]) * (L1[0] - L0[0]) +
                     (L1[1] - L0[1]) * (L1[1] - L0[1]) +
                     (L1[2] - L0[2]) * (L1[2] - L0[2]));
    double e0_tot = ke0 + pe0;
    double e1_tot = einfo.kinetic_energy + einfo.elastic_energy;
    CHECK(dp < 1e-4, "free-body linear momentum conservation dp=%.3e", dp);
    CHECK(dL < 1e-4, "free-body angular momentum conservation dL=%.3e", dL);
    CHECK(fabs(e1_tot - e0_tot) < 5e-3 * fabs(e0_tot),
          "symplectic energy conservation e0=%.6f e1=%.6f", e0_tot, e1_tot);

    // 7. Explicit Symplectic Euler (flags == 0) CPU parity vs pure-double ref.
    for (uint32_t i = 0u; i < m.nv; i++) {
        xe[3u * i + 0u] = m.x0[3u * i + 0u] * 1.03f;
        xe[3u * i + 1u] = m.x0[3u * i + 1u] * 0.98f;
        xe[3u * i + 2u] = m.x0[3u * i + 2u] * 1.01f;
        ve[3u * i + 0u] = 0.05f;
        ve[3u * i + 1u] = -0.04f;
        ve[3u * i + 2u] = 0.02f;
        for (int k = 0; k < 3; k++) {
            xed[3u * i + k] = (double)xe[3u * i + k];
            ved[3u * i + k] = (double)ve[3u * i + k];
        }
    }
    bm_fem_explicit_params ep_eul = {.mu = mat.mu,
                                     .lambda = mat.lambda,
                                     .dt = 1.0e-3f,
                                     .damping = 0.15f,
                                     .gx = 0.0f,
                                     .gy = -9.8f,
                                     .gz = 0.0f,
                                     .n_steps = 10u,
                                     .threads = 0u,
                                     .flags = 0u};
    CHECK(bm_cpu_fem_tet_explicit_steps_f32(m.nv, m.nt, m.tets, m.dm_inv, m.vol,
                                            m.mass, NULL, fixed, NULL, NULL, xe,
                                            ve, ku, &ep_eul, &einfo) == BM_OK,
          "cpu euler 10 steps ok");
    ref_explicit_f64(m.nv, m.nt, m.tets, m.dm_inv, m.vol, m.mass, NULL, fixed,
                     NULL, xed, ved, mat.mu, mat.lambda, ep_eul.dt,
                     ep_eul.damping, ep_eul.gx, ep_eul.gy, ep_eul.gz,
                     ep_eul.n_steps, 0);
    CHECK(rel_l2_f32_f64(xe, xed, n3) < 1e-5 &&
              rel_l2_f32_f64(ve, ved, n3) < 1e-4 &&
              isfinite(einfo.kinetic_energy) && isfinite(einfo.elastic_energy),
          "cpu euler parity x=%.3e v=%.3e", rel_l2_f32_f64(xe, xed, n3),
          rel_l2_f32_f64(ve, ved, n3));

    free(xe);
    free(ve);
    free(xed);
    free(ved);
    free(fixed);
    free(u_bc);
    free(rhs);
    free(u_sol);
    free(diag_inv);
    free(u);
    free(v);
    free(ku);
    free(kv);
    free(ud);
    free(kd);
    mesh_free(&m);
}

// 4-Thread Concurrent CPU TSan Stress
typedef struct cpu_tsan_arg {
    const test_mesh *m;
    uint32_t tid;
    int ok;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *varg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)varg;
    const test_mesh *m = a->m;
    const size_t n3 = (size_t)m->nv * 3u;
    float *x = (float *)malloc(n3 * sizeof(float));
    float *f = (float *)malloc(n3 * sizeof(float));
    float *v = (float *)calloc(n3, sizeof(float));
    float *di = (float *)malloc((size_t)m->nv * 9u * sizeof(float));
    const bm_fem_material mat = {.mu = 6.0f, .lambda = 12.0f};
    const bm_fem_params p = {.threads = 2u, .flags = 0u};
    for (uint32_t iter = 0u; iter < 6u; iter++) {
        for (size_t i = 0u; i < n3; i++) {
            x[i] = m->x0[i] * (1.0f + 0.02f * (float)(a->tid + 1u));
        }
        double e = 0.0;
        if (bm_cpu_fem_tet_neohookean_f32(m->nv, m->nt, x, m->tets, m->dm_inv,
                                          m->vol, &mat, NULL, NULL, f, &e, &p,
                                          NULL) != BM_OK ||
            !isfinite(e)) {
            a->ok = 0;
            break;
        }
        if (bm_cpu_fem_tet_stiffness_f32(m->nv, m->nt, f, m->tets, m->dm_inv,
                                         m->vol, m->mass, 1.0f, &mat, NULL,
                                         NULL, v, &p, NULL) != BM_OK) {
            a->ok = 0;
            break;
        }
        if (bm_cpu_fem_tet_diag_f32(m->nv, m->nt, m->tets, m->dm_inv, m->vol,
                                    m->mass, 1.0f, &mat, NULL, NULL, di,
                                    &p) != BM_OK) {
            a->ok = 0;
            break;
        }
    }
    free(x);
    free(f);
    free(v);
    free(di);
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    test_mesh m;
    mesh_build_cube(&m, 6u, 6u, 6u, 1.0f, 0.03, 11806ull);
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].m = &m;
        args[i].tid = i;
        args[i].ok = 1;
        pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].ok == 1, "cpu tsan worker %u ok", i);
    }
    mesh_free(&m);
}

// ---------------------------------------------------------------------------
// Hardware Tests (Metal GPU, Private-Buffer Matrix, Extreme Hetero, Canaries)
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_sh(id<MTLDevice> dev, const void *src, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    id<MTLBuffer> b =
        [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    if (b != nil && src != NULL && bytes > 0u) {
        memcpy(b.contents, src, bytes);
    }
    return b;
}

static id<MTLBuffer> make_priv(id<MTLDevice> dev, id<MTLCommandQueue> q,
                               const void *src, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    id<MTLBuffer> priv =
        [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
    if (priv == nil || src == NULL || bytes == 0u) return priv;
    id<MTLBuffer> stg = make_sh(dev, src, bytes);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:stg
             sourceOffset:0u
                 toBuffer:priv
        destinationOffset:0u
                     size:bytes];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return priv;
}

static void read_priv(id<MTLDevice> dev, id<MTLCommandQueue> q,
                      id<MTLBuffer> priv, size_t off, void *dst, size_t bytes)
{
    id<MTLBuffer> stg =
        [dev newBufferWithLength:(bytes > 64u ? bytes : 64u)
                         options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:priv
             sourceOffset:off
                 toBuffer:stg
        destinationOffset:0u
                     size:bytes];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, stg.contents, bytes);
}

static int check_canary(const uint8_t *buf, size_t off, size_t len, size_t pad)
{
    for (size_t i = 0u; i < off; i++) {
        if (buf[i] != 0xA5u) return 0;
    }
    for (size_t i = off + len; i < off + len + pad; i++) {
        if (buf[i] != 0xA5u) return 0;
    }
    return 1;
}

static void test_hw_gpu_and_private_matrix(id<MTLDevice> dev,
                                           id<MTLCommandQueue> q)
{
    bm_gpu_fem *gpu = NULL, *auto_ctx = NULL, *cpu_ctx = NULL, *het = NULL;
    char msg[256];
    CHECK(bm_gpu_fem_create((__bridge void *)dev, (__bridge void *)q,
                            BM_FEM_GPU, &gpu, msg, sizeof msg) == BM_OK,
          "create GPU: %s", msg);
    CHECK(bm_gpu_fem_create((__bridge void *)dev, (__bridge void *)q,
                            BM_FEM_AUTO, &auto_ctx, msg, sizeof msg) == BM_OK,
          "create AUTO: %s", msg);
    CHECK(bm_gpu_fem_create((__bridge void *)dev, (__bridge void *)q,
                            BM_FEM_CPU, &cpu_ctx, msg, sizeof msg) == BM_OK,
          "create CPU: %s", msg);
    CHECK(bm_gpu_fem_create((__bridge void *)dev, (__bridge void *)q,
                            BM_FEM_HETERO, &het, msg, sizeof msg) == BM_OK,
          "create HETERO: %s", msg);

    // Test BOTH N_t == 1 (must NEVER shortcut onto CPU with private buffers!)
    // AND a structured 6x5x7 odd mesh.
    for (int which = 0; which < 2; which++) {
        test_mesh m;
        const float rho = 1.8f;
        if (which == 0) {
            mesh_build_single_tet(&m, rho);
        } else {
            mesh_build_cube(&m, 6u, 5u, 7u, rho, 0.07, 11810ull);
        }
        const size_t x_b = (size_t)m.nv * 3u * sizeof(float);
        const size_t t_b = (size_t)m.nt * 4u * sizeof(uint32_t);
        const size_t d_b = (size_t)m.nt * 9u * sizeof(float);
        const size_t v_b = (size_t)m.nt * sizeof(float);
        const size_t m_b = (size_t)m.nv * sizeof(float);
        const size_t di_b = (size_t)m.nv * 9u * sizeof(float);
        const size_t l_b = (size_t)m.nt * 2u * sizeof(float);

        float *xdef = (float *)malloc(x_b);
        float *vel0 = (float *)malloc(x_b);
        float *rhs = (float *)malloc(x_b);
        float *u_bc = (float *)calloc(m.nv * 3u, sizeof(float));
        float *fext = (float *)malloc(x_b);
        float *lame = (float *)malloc(l_b);
        uint8_t *fixed = (uint8_t *)calloc(m.nv, 1u);
        uint64_t rng = 11811ull + (uint64_t)which;
        for (uint32_t i = 0u; i < m.nv; i++) {
            xdef[3u * i + 0u] = m.x0[3u * i + 0u] * 1.07f +
                                (float)(0.02 * rand_sym(&rng));
            xdef[3u * i + 1u] = m.x0[3u * i + 1u] * 0.95f +
                                (float)(0.02 * rand_sym(&rng));
            xdef[3u * i + 2u] = m.x0[3u * i + 2u] * 1.04f +
                                (float)(0.02 * rand_sym(&rng));
            vel0[3u * i + 0u] = (float)(0.05 * rand_sym(&rng));
            vel0[3u * i + 1u] = (float)(0.05 * rand_sym(&rng));
            vel0[3u * i + 2u] = (float)(0.05 * rand_sym(&rng));
            rhs[3u * i + 0u] = (float)(0.1 * rand_sym(&rng));
            rhs[3u * i + 1u] = (float)(0.1 * rand_sym(&rng));
            rhs[3u * i + 2u] = (float)(0.1 * rand_sym(&rng));
            fext[3u * i + 0u] = (float)(0.03 * rand_sym(&rng));
            fext[3u * i + 1u] = (float)(0.03 * rand_sym(&rng));
            fext[3u * i + 2u] = (float)(0.03 * rand_sym(&rng));
            if (which == 0 ? (i == 0u) : (m.x0[3u * i + 2u] < 1e-5f)) {
                fixed[i] = 1u;
                u_bc[3u * i + 0u] = 0.01f;
                u_bc[3u * i + 1u] = -0.005f;
                u_bc[3u * i + 2u] = 0.002f;
            }
        }
        for (uint32_t e = 0u; e < m.nt; e++) {
            lame[2u * e + 0u] = 7.0f + (float)(e % 3u);
            lame[2u * e + 1u] = 14.0f + (float)(e % 4u);
        }

        // Pure-double references
        double *r_dm = (double *)malloc((size_t)m.nt * 9u * sizeof(double));
        double *r_vol = (double *)malloc((size_t)m.nt * sizeof(double));
        double *r_mass = (double *)malloc((size_t)m.nv * sizeof(double));
        ref_prep_f64(m.nv, m.nt, m.x0, m.tets, rho, r_dm, r_vol, r_mass);

        double *xd = (double *)malloc((size_t)m.nv * 3u * sizeof(double));
        double *fd = (double *)malloc((size_t)m.nv * 3u * sizeof(double));
        double *yd = (double *)malloc((size_t)m.nv * 3u * sizeof(double));
        for (size_t i = 0u; i < (size_t)m.nv * 3u; i++) xd[i] = (double)xdef[i];
        const bm_fem_material mat = {.mu = 9.0f, .lambda = 18.0f};
        double e_nh_ref = ref_neohookean_f64(m.nv, m.nt, xd, m.tets, m.dm_inv,
                                             m.vol, mat.mu, mat.lambda, lame,
                                             fd, 0);
        ref_stiffness_f64(m.nv, m.nt, xd, m.tets, m.dm_inv, m.vol, m.mass, 2.0,
                          mat.mu, mat.lambda, lame, yd);

        // ALL-PRIVATE buffers tested under BOTH BM_FEM_GPU and BM_FEM_AUTO!
        bm_gpu_fem *priv_ctxs[2] = {gpu, auto_ctx};
        for (int ci = 0; ci < 2; ci++) {
            id<MTLBuffer> px0 = make_priv(dev, q, m.x0, x_b);
            id<MTLBuffer> pt = make_priv(dev, q, m.tets, t_b);
            id<MTLBuffer> pdm = make_priv(dev, q, NULL, d_b);
            id<MTLBuffer> pv = make_priv(dev, q, NULL, v_b);
            id<MTLBuffer> pm = make_priv(dev, q, NULL, m_b);
            bm_fem_prep_info pi;
            CHECK(bm_gpu_fem_tet_prep_f32(
                      priv_ctxs[ci], m.nv, m.nt, (__bridge void *)px0,
                      (__bridge void *)pt, rho, (__bridge void *)pdm,
                      (__bridge void *)pv, (__bridge void *)pm, NULL,
                      &pi) == BM_OK,
                  "all-priv prep which=%d ctx=%d", which, ci);
            float *got_m = (float *)malloc(m_b);
            read_priv(dev, q, pm, 0u, got_m, m_b);
            CHECK(rel_l2_f32_f64(got_m, r_mass, m.nv) < 1e-5,
                  "all-priv prep mass which=%d ctx=%d", which, ci);
            free(got_m);

            id<MTLBuffer> px = make_priv(dev, q, xdef, x_b);
            id<MTLBuffer> pl = make_priv(dev, q, lame, l_b);
            id<MTLBuffer> pf = make_priv(dev, q, NULL, x_b);
            double e_gpu = 0.0;
            CHECK(bm_gpu_fem_tet_neohookean_f32(
                      priv_ctxs[ci], m.nv, m.nt, (__bridge void *)px,
                      (__bridge void *)pt, (__bridge void *)pdm,
                      (__bridge void *)pv, &mat, (__bridge void *)pl, NULL,
                      (__bridge void *)pf, &e_gpu, NULL, NULL) == BM_OK,
                  "all-priv nh which=%d ctx=%d", which, ci);
            float *got_f = (float *)malloc(x_b);
            read_priv(dev, q, pf, 0u, got_f, x_b);
            CHECK(rel_l2_f32_f64(got_f, fd, (size_t)m.nv * 3u) < 2e-5 &&
                      fabs(e_gpu - e_nh_ref) <= 2e-5 * fabs(e_nh_ref) + 1e-5,
                  "all-priv nh parity which=%d ctx=%d", which, ci);

            id<MTLBuffer> py = make_priv(dev, q, NULL, x_b);
            CHECK(bm_gpu_fem_tet_stiffness_f32(
                      priv_ctxs[ci], m.nv, m.nt, (__bridge void *)px,
                      (__bridge void *)pt, (__bridge void *)pdm,
                      (__bridge void *)pv, (__bridge void *)pm, 2.0f, &mat,
                      (__bridge void *)pl, NULL, (__bridge void *)py, NULL,
                      NULL) == BM_OK,
                  "all-priv stiff which=%d ctx=%d", which, ci);
            read_priv(dev, q, py, 0u, got_f, x_b);
            CHECK(rel_l2_f32_f64(got_f, yd, (size_t)m.nv * 3u) < 2e-5,
                  "all-priv stiff parity which=%d ctx=%d", which, ci);

            id<MTLBuffer> pdi = make_priv(dev, q, NULL, di_b);
            CHECK(bm_gpu_fem_tet_diag_f32(
                      priv_ctxs[ci], m.nv, m.nt, (__bridge void *)pt,
                      (__bridge void *)pdm, (__bridge void *)pv,
                      (__bridge void *)pm, 2.0f, &mat, (__bridge void *)pl,
                      NULL, (__bridge void *)pdi, NULL) == BM_OK,
                  "all-priv diag which=%d ctx=%d", which, ci);

            id<MTLBuffer> pfx = make_priv(dev, q, fixed, m.nv);
            id<MTLBuffer> pubc = make_priv(dev, q, u_bc, x_b);
            id<MTLBuffer> prhs = make_priv(dev, q, rhs, x_b);
            id<MTLBuffer> pu = make_priv(dev, q, NULL, x_b);
            bm_fem_pcg_params pp = {.mu = mat.mu,
                                    .lambda = mat.lambda,
                                    .alpha_m = 2.0f,
                                    .max_iters = 150u,
                                    .rtol = 1e-5,
                                    .threads = 0u,
                                    .flags = 0u};
            bm_fem_pcg_info pinfo;
            CHECK(bm_gpu_fem_tet_pcg_solve_f32(
                      priv_ctxs[ci], m.nv, m.nt, (__bridge void *)pt,
                      (__bridge void *)pdm, (__bridge void *)pv,
                      (__bridge void *)pm, (__bridge void *)pl,
                      (__bridge void *)pfx, (__bridge void *)pubc,
                      (__bridge void *)prhs, (__bridge void *)pdi, NULL,
                      (__bridge void *)pu, &pp, &pinfo) == BM_OK,
                  "all-priv pcg which=%d ctx=%d", which, ci);
            CHECK(pinfo.converged == 1 && pinfo.rel_residual <= 2e-5,
                  "all-priv pcg conv=%d rel=%.3e", pinfo.converged,
                  pinfo.rel_residual);

            id<MTLBuffer> pxe = make_priv(dev, q, xdef, x_b);
            id<MTLBuffer> pve = make_priv(dev, q, vel0, x_b);
            id<MTLBuffer> pfe = make_priv(dev, q, fext, x_b);
            bm_fem_explicit_params ep = {.mu = mat.mu,
                                         .lambda = mat.lambda,
                                         .dt = 1e-3f,
                                         .damping = 0.2f,
                                         .gx = 0.0f,
                                         .gy = -9.8f,
                                         .gz = 0.0f,
                                         .n_steps = 5u,
                                         .threads = 0u,
                                         .flags = BM_FEM_EXPLICIT_VERLET};
            bm_fem_explicit_info einfo;
            CHECK(bm_gpu_fem_tet_explicit_steps_f32(
                      priv_ctxs[ci], m.nv, m.nt, (__bridge void *)pt,
                      (__bridge void *)pdm, (__bridge void *)pv,
                      (__bridge void *)pm, (__bridge void *)pl,
                      (__bridge void *)pfx, (__bridge void *)pfe, NULL,
                      (__bridge void *)pxe, (__bridge void *)pve,
                      (__bridge void *)pf, &ep, &einfo) == BM_OK,
                  "all-priv explicit which=%d ctx=%d", which, ci);
            free(got_f);
        }

        // Full-slot single-slot MTLStorageModePrivate rejection under CPU & HETERO!
        if (which == 1) {
            id<MTLBuffer> sx0 = make_sh(dev, m.x0, x_b);
            id<MTLBuffer> st = make_sh(dev, m.tets, t_b);
            id<MTLBuffer> sdm = make_sh(dev, m.dm_inv, d_b);
            id<MTLBuffer> sv = make_sh(dev, m.vol, v_b);
            id<MTLBuffer> sm = make_sh(dev, m.mass, m_b);
            id<MTLBuffer> sx = make_sh(dev, xdef, x_b);
            id<MTLBuffer> sf = make_sh(dev, NULL, x_b);
            id<MTLBuffer> sl = make_sh(dev, lame, l_b);
            id<MTLBuffer> sdi = make_sh(dev, NULL, di_b);
            id<MTLBuffer> sfx = make_sh(dev, fixed, m.nv);
            id<MTLBuffer> subc = make_sh(dev, u_bc, x_b);
            id<MTLBuffer> srhs = make_sh(dev, rhs, x_b);
            id<MTLBuffer> su = make_sh(dev, NULL, x_b);
            id<MTLBuffer> svel = make_sh(dev, vel0, x_b);
            id<MTLBuffer> sfext = make_sh(dev, fext, x_b);

            id<MTLBuffer> px = make_priv(dev, q, xdef, x_b);
            id<MTLBuffer> pt = make_priv(dev, q, m.tets, t_b);
            id<MTLBuffer> pdm = make_priv(dev, q, m.dm_inv, d_b);
            id<MTLBuffer> pv = make_priv(dev, q, m.vol, v_b);
            id<MTLBuffer> pm = make_priv(dev, q, m.mass, m_b);
            id<MTLBuffer> pl = make_priv(dev, q, lame, l_b);
            id<MTLBuffer> pdi = make_priv(dev, q, NULL, di_b);
            id<MTLBuffer> pfx = make_priv(dev, q, fixed, m.nv);

            bm_gpu_fem *rej_ctxs[2] = {cpu_ctx, het};
            bm_fem_pcg_params pp = {.mu = mat.mu,
                                    .lambda = mat.lambda,
                                    .alpha_m = 1.0f,
                                    .max_iters = 5u,
                                    .rtol = 1e-4};
            bm_fem_explicit_params ep = {.mu = mat.mu,
                                         .lambda = mat.lambda,
                                         .dt = 1e-3f,
                                         .n_steps = 2u};
            for (int ri = 0; ri < 2; ri++) {
                // Prep: all 5 slots
                for (int slot = 0; slot < 5; slot++) {
                    CHECK(bm_gpu_fem_tet_prep_f32(
                              rej_ctxs[ri], m.nv, m.nt,
                              (__bridge void *)(slot == 0 ? px : sx0),
                              (__bridge void *)(slot == 1 ? pt : st), rho,
                              (__bridge void *)(slot == 2 ? pdm : sdm),
                              (__bridge void *)(slot == 3 ? pv : sv),
                              (__bridge void *)(slot == 4 ? pm : sm), NULL,
                              NULL) == BM_ERR_ARG,
                          "priv reject prep ri=%d slot=%d", ri, slot);
                }
                // Neo-Hookean: all 6 slots
                for (int slot = 0; slot < 6; slot++) {
                    CHECK(bm_gpu_fem_tet_neohookean_f32(
                              rej_ctxs[ri], m.nv, m.nt,
                              (__bridge void *)(slot == 0 ? px : sx),
                              (__bridge void *)(slot == 1 ? pt : st),
                              (__bridge void *)(slot == 2 ? pdm : sdm),
                              (__bridge void *)(slot == 3 ? pv : sv), &mat,
                              (__bridge void *)(slot == 4 ? pl : sl), NULL,
                              (__bridge void *)(slot == 5 ? px : sf), NULL,
                              NULL, NULL) == BM_ERR_ARG,
                          "priv reject nh ri=%d slot=%d", ri, slot);
                }
                // Stiffness: all 7 slots
                for (int slot = 0; slot < 7; slot++) {
                    CHECK(bm_gpu_fem_tet_stiffness_f32(
                              rej_ctxs[ri], m.nv, m.nt,
                              (__bridge void *)(slot == 0 ? px : sx),
                              (__bridge void *)(slot == 1 ? pt : st),
                              (__bridge void *)(slot == 2 ? pdm : sdm),
                              (__bridge void *)(slot == 3 ? pv : sv),
                              (__bridge void *)(slot == 4 ? pm : sm), 1.0f,
                              &mat, (__bridge void *)(slot == 5 ? pl : sl),
                              NULL, (__bridge void *)(slot == 6 ? px : sf),
                              NULL, NULL) == BM_ERR_ARG,
                          "priv reject stiff ri=%d slot=%d", ri, slot);
                }
                // Diag: all 6 slots
                for (int slot = 0; slot < 6; slot++) {
                    CHECK(bm_gpu_fem_tet_diag_f32(
                              rej_ctxs[ri], m.nv, m.nt,
                              (__bridge void *)(slot == 0 ? pt : st),
                              (__bridge void *)(slot == 1 ? pdm : sdm),
                              (__bridge void *)(slot == 2 ? pv : sv),
                              (__bridge void *)(slot == 3 ? pm : sm), 1.0f,
                              &mat, (__bridge void *)(slot == 4 ? pl : sl),
                              NULL, (__bridge void *)(slot == 5 ? pdi : sdi),
                              NULL) == BM_ERR_ARG,
                          "priv reject diag ri=%d slot=%d", ri, slot);
                }
                // PCG: all 10 slots
                for (int slot = 0; slot < 10; slot++) {
                    CHECK(bm_gpu_fem_tet_pcg_solve_f32(
                              rej_ctxs[ri], m.nv, m.nt,
                              (__bridge void *)(slot == 0 ? pt : st),
                              (__bridge void *)(slot == 1 ? pdm : sdm),
                              (__bridge void *)(slot == 2 ? pv : sv),
                              (__bridge void *)(slot == 3 ? pm : sm),
                              (__bridge void *)(slot == 4 ? pl : sl),
                              (__bridge void *)(slot == 5 ? pfx : sfx),
                              (__bridge void *)(slot == 6 ? px : subc),
                              (__bridge void *)(slot == 7 ? px : srhs),
                              (__bridge void *)(slot == 8 ? pdi : sdi), NULL,
                              (__bridge void *)(slot == 9 ? px : su), &pp,
                              NULL) == BM_ERR_ARG,
                          "priv reject pcg ri=%d slot=%d", ri, slot);
                }
                // Explicit: all 10 slots
                for (int slot = 0; slot < 10; slot++) {
                    CHECK(bm_gpu_fem_tet_explicit_steps_f32(
                              rej_ctxs[ri], m.nv, m.nt,
                              (__bridge void *)(slot == 0 ? pt : st),
                              (__bridge void *)(slot == 1 ? pdm : sdm),
                              (__bridge void *)(slot == 2 ? pv : sv),
                              (__bridge void *)(slot == 3 ? pm : sm),
                              (__bridge void *)(slot == 4 ? pl : sl),
                              (__bridge void *)(slot == 5 ? pfx : sfx),
                              (__bridge void *)(slot == 6 ? px : sfext), NULL,
                              (__bridge void *)(slot == 7 ? px : sx),
                              (__bridge void *)(slot == 8 ? px : svel),
                              (__bridge void *)(slot == 9 ? px : sf), &ep,
                              NULL) == BM_ERR_ARG,
                          "priv reject explicit ri=%d slot=%d", ri, slot);
                }
            }
        }

        free(xdef);
        free(vel0);
        free(rhs);
        free(u_bc);
        free(fext);
        free(lame);
        free(fixed);
        free(r_dm);
        free(r_vol);
        free(r_mass);
        free(xd);
        free(fd);
        free(yd);
        mesh_free(&m);
    }

    // Degenerate/inverted rest tet on private buffer MUST still return BM_ERR_FORMAT.
    float bad_x0[12] = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, -1};
    uint32_t bad_t[4] = {0, 1, 2, 3};
    id<MTLBuffer> bx = make_priv(dev, q, bad_x0, sizeof bad_x0);
    id<MTLBuffer> bt = make_priv(dev, q, bad_t, sizeof bad_t);
    id<MTLBuffer> bdm = make_priv(dev, q, NULL, 9u * 4u);
    id<MTLBuffer> bv = make_priv(dev, q, NULL, 4u);
    id<MTLBuffer> bm = make_priv(dev, q, NULL, 16u);
    bm_fem_prep_info bpi;
    CHECK(bm_gpu_fem_tet_prep_f32(gpu, 4u, 1u, (__bridge void *)bx,
                                  (__bridge void *)bt, 1.0f,
                                  (__bridge void *)bdm, (__bridge void *)bv,
                                  (__bridge void *)bm, NULL,
                                  &bpi) == BM_ERR_FORMAT &&
              bpi.degenerate_tets == 1u,
          "private degenerate tet must return BM_ERR_FORMAT");

    // GPU Symplectic Euler (flags == 0) parity + GPU PCG NaN breakdown check.
    {
        test_mesh em;
        mesh_build_cube(&em, 4u, 4u, 4u, 1.5f, 0.04, 11819ull);
        const size_t x_b = (size_t)em.nv * 3u * sizeof(float);
        const size_t t_b = (size_t)em.nt * 4u * sizeof(uint32_t);
        const size_t d_b = (size_t)em.nt * 9u * sizeof(float);
        const size_t v_b = (size_t)em.nt * sizeof(float);
        const size_t m_b = (size_t)em.nv * sizeof(float);
        float *xe = (float *)malloc(x_b);
        float *ve = (float *)malloc(x_b);
        uint8_t *fx = (uint8_t *)calloc(em.nv, 1u);
        double *xed = (double *)malloc((size_t)em.nv * 3u * sizeof(double));
        double *ved = (double *)malloc((size_t)em.nv * 3u * sizeof(double));
        for (uint32_t i = 0u; i < em.nv; i++) {
            xe[3u * i + 0u] = em.x0[3u * i + 0u] * 1.04f;
            xe[3u * i + 1u] = em.x0[3u * i + 1u] * 0.97f;
            xe[3u * i + 2u] = em.x0[3u * i + 2u] * 1.02f;
            ve[3u * i + 0u] = 0.04f;
            ve[3u * i + 1u] = -0.03f;
            ve[3u * i + 2u] = 0.01f;
            if (em.x0[3u * i + 2u] < 1e-5f) fx[i] = 1u;
            for (int k = 0; k < 3; k++) {
                xed[3u * i + k] = (double)xe[3u * i + k];
                ved[3u * i + k] = (double)ve[3u * i + k];
            }
        }
        id<MTLBuffer> st = make_sh(dev, em.tets, t_b);
        id<MTLBuffer> sdm = make_sh(dev, em.dm_inv, d_b);
        id<MTLBuffer> sv = make_sh(dev, em.vol, v_b);
        id<MTLBuffer> sm = make_sh(dev, em.mass, m_b);
        id<MTLBuffer> sfx = make_sh(dev, fx, em.nv);
        id<MTLBuffer> sxe = make_sh(dev, xe, x_b);
        id<MTLBuffer> sve = make_sh(dev, ve, x_b);
        id<MTLBuffer> sf = make_sh(dev, NULL, x_b);
        bm_fem_explicit_params ep_eul = {.mu = 8.0f,
                                         .lambda = 16.0f,
                                         .dt = 1e-3f,
                                         .damping = 0.1f,
                                         .gx = 0.0f,
                                         .gy = -9.8f,
                                         .gz = 0.0f,
                                         .n_steps = 6u,
                                         .flags = 0u};
        bm_fem_explicit_info ei;
        CHECK(bm_gpu_fem_tet_explicit_steps_f32(
                  gpu, em.nv, em.nt, (__bridge void *)st, (__bridge void *)sdm,
                  (__bridge void *)sv, (__bridge void *)sm, NULL,
                  (__bridge void *)sfx, NULL, NULL, (__bridge void *)sxe,
                  (__bridge void *)sve, (__bridge void *)sf, &ep_eul,
                  &ei) == BM_OK,
              "gpu euler ok");
        ref_explicit_f64(em.nv, em.nt, em.tets, em.dm_inv, em.vol, em.mass,
                         NULL, fx, NULL, xed, ved, ep_eul.mu, ep_eul.lambda,
                         ep_eul.dt, ep_eul.damping, ep_eul.gx, ep_eul.gy,
                         ep_eul.gz, ep_eul.n_steps, 0);
        CHECK(rel_l2_f32_f64((const float *)sxe.contents, xed,
                             (size_t)em.nv * 3u) < 2e-5 &&
                  rel_l2_f32_f64((const float *)sve.contents, ved,
                                 (size_t)em.nv * 3u) < 1e-4 &&
                  isfinite(ei.kinetic_energy) && isfinite(ei.elastic_energy),
              "gpu euler parity");

        // NaN RHS must trigger PCG breakdown with converged == 0 (never 1!).
        float *nan_rhs = (float *)calloc(em.nv * 3u, sizeof(float));
        nan_rhs[em.nv * 3u - 1u] = NAN;
        id<MTLBuffer> snr = make_sh(dev, nan_rhs, x_b);
        id<MTLBuffer> su = make_sh(dev, NULL, x_b);
        bm_fem_pcg_params pp = {.mu = 8.0f,
                                .lambda = 16.0f,
                                .alpha_m = 1.0f,
                                .max_iters = 10u,
                                .rtol = 1e-5};
        bm_fem_pcg_info pi_nan;
        CHECK(bm_gpu_fem_tet_pcg_solve_f32(
                  gpu, em.nv, em.nt, (__bridge void *)st, (__bridge void *)sdm,
                  (__bridge void *)sv, (__bridge void *)sm, NULL,
                  (__bridge void *)sfx, NULL, (__bridge void *)snr, NULL, NULL,
                  (__bridge void *)su, &pp, &pi_nan) == BM_OK &&
                  pi_nan.converged == 0,
              "gpu pcg NaN breakdown must report converged==0 (got %d)",
              pi_nan.converged);
        free(nan_rhs);
        free(xe);
        free(ve);
        free(fx);
        free(xed);
        free(ved);
        mesh_free(&em);
    }

    bm_gpu_fem_free(gpu);
    bm_gpu_fem_free(auto_ctx);
    bm_gpu_fem_free(cpu_ctx);
    bm_gpu_fem_free(het);
}

static void test_hw_extreme_hetero_splits(id<MTLDevice> dev,
                                          id<MTLCommandQueue> q)
{
    bm_gpu_fem *het = NULL;
    char msg[256];
    CHECK(bm_gpu_fem_create((__bridge void *)dev, (__bridge void *)q,
                            BM_FEM_HETERO, &het, msg, sizeof msg) == BM_OK,
          "create het: %s", msg);

    const float splits[3] = {0.01f, 0.99f, 0.0f};
    const uint32_t dims[2][3] = {{7u, 9u, 11u}, {13u, 7u, 9u}};
    const bm_fem_material mat = {.mu = 11.0f, .lambda = 22.0f};

    for (int di = 0; di < 2; di++) {
        test_mesh m;
        const float rho = 1.6f;
        mesh_build_cube(&m, dims[di][0], dims[di][1], dims[di][2], rho, 0.05,
                        11820ull + (uint64_t)di);
        const size_t x_b = (size_t)m.nv * 3u * sizeof(float);
        const size_t t_b = (size_t)m.nt * 4u * sizeof(uint32_t);
        const size_t d_b = (size_t)m.nt * 9u * sizeof(float);
        const size_t v_b = (size_t)m.nt * sizeof(float);
        const size_t m_b = (size_t)m.nv * sizeof(float);
        const size_t di_b = (size_t)m.nv * 9u * sizeof(float);

        float *xdef = (float *)malloc(x_b);
        float *rhs = (float *)malloc(x_b);
        uint8_t *fixed = (uint8_t *)calloc(m.nv, 1u);
        double *xd = (double *)malloc((size_t)m.nv * 3u * sizeof(double));
        double *fd = (double *)malloc((size_t)m.nv * 3u * sizeof(double));
        double *yd = (double *)malloc((size_t)m.nv * 3u * sizeof(double));
        uint64_t rng = 11830ull + (uint64_t)di;
        for (uint32_t i = 0u; i < m.nv; i++) {
            xdef[3u * i + 0u] = m.x0[3u * i + 0u] * 1.09f +
                                (float)(0.015 * rand_sym(&rng));
            xdef[3u * i + 1u] = m.x0[3u * i + 1u] * 0.94f +
                                (float)(0.015 * rand_sym(&rng));
            xdef[3u * i + 2u] = m.x0[3u * i + 2u] * 1.03f +
                                (float)(0.015 * rand_sym(&rng));
            rhs[3u * i + 0u] = (float)(0.1 * rand_sym(&rng));
            rhs[3u * i + 1u] = -0.1f * m.mass[i];
            rhs[3u * i + 2u] = (float)(0.1 * rand_sym(&rng));
            if (m.x0[3u * i + 2u] < 1e-5f) fixed[i] = 1u;
            for (int k = 0; k < 3; k++) xd[3u * i + k] = (double)xdef[3u * i + k];
        }
        double e_ref = ref_neohookean_f64(m.nv, m.nt, xd, m.tets, m.dm_inv,
                                          m.vol, mat.mu, mat.lambda, NULL, fd,
                                          0);
        ref_stiffness_f64(m.nv, m.nt, xd, m.tets, m.dm_inv, m.vol, m.mass, 1.5,
                          mat.mu, mat.lambda, NULL, yd);
        float *diag_cpu = (float *)malloc(di_b);
        CHECK(bm_cpu_fem_tet_diag_f32(m.nv, m.nt, m.tets, m.dm_inv, m.vol,
                                      m.mass, 1.5f, &mat, NULL, NULL, diag_cpu,
                                      NULL) == BM_OK,
              "cpu diag ref ok");

        id<MTLBuffer> bx0 = make_sh(dev, m.x0, x_b);
        id<MTLBuffer> bt = make_sh(dev, m.tets, t_b);
        id<MTLBuffer> bdm = make_sh(dev, NULL, d_b);
        id<MTLBuffer> bv = make_sh(dev, NULL, v_b);
        id<MTLBuffer> bm = make_sh(dev, NULL, m_b);
        id<MTLBuffer> bx = make_sh(dev, xdef, x_b);
        id<MTLBuffer> bf = make_sh(dev, NULL, x_b);
        id<MTLBuffer> by = make_sh(dev, NULL, x_b);
        id<MTLBuffer> bdi = make_sh(dev, NULL, di_b);
        id<MTLBuffer> bfx = make_sh(dev, fixed, m.nv);
        id<MTLBuffer> brhs = make_sh(dev, rhs, x_b);
        id<MTLBuffer> bu = make_sh(dev, NULL, x_b);

        for (int si = 0; si < 3; si++) {
            CHECK(bm_gpu_fem_set_split(het, splits[si]) == BM_OK, "set_split");
            int reps = (si == 2) ? 6 : 1; // Exercise adaptive cal_wait -> steady state!
            for (int r = 0; r < reps; r++) {
                bm_fem_prep_info pi;
                CHECK(bm_gpu_fem_tet_prep_f32(
                          het, m.nv, m.nt, (__bridge void *)bx0,
                          (__bridge void *)bt, rho, (__bridge void *)bdm,
                          (__bridge void *)bv, (__bridge void *)bm, NULL,
                          r == 0 ? &pi : NULL) == BM_OK,
                      "het prep di=%d si=%d", di, si);
                double e_got = 0.0;
                CHECK(bm_gpu_fem_tet_neohookean_f32(
                          het, m.nv, m.nt, (__bridge void *)bx,
                          (__bridge void *)bt, (__bridge void *)bdm,
                          (__bridge void *)bv, &mat, NULL, NULL,
                          (__bridge void *)bf, &e_got, NULL, NULL) == BM_OK,
                      "het nh di=%d si=%d", di, si);
                CHECK(bm_gpu_fem_tet_stiffness_f32(
                          het, m.nv, m.nt, (__bridge void *)bx,
                          (__bridge void *)bt, (__bridge void *)bdm,
                          (__bridge void *)bv, (__bridge void *)bm, 1.5f, &mat,
                          NULL, NULL, (__bridge void *)by, NULL,
                          NULL) == BM_OK,
                      "het stiff di=%d si=%d", di, si);
                CHECK(bm_gpu_fem_tet_diag_f32(
                          het, m.nv, m.nt, (__bridge void *)bt,
                          (__bridge void *)bdm, (__bridge void *)bv,
                          (__bridge void *)bm, 1.5f, &mat, NULL, NULL,
                          (__bridge void *)bdi, NULL) == BM_OK,
                      "het diag di=%d si=%d", di, si);
                if (r == reps - 1) {
                    CHECK(rel_l2_f32_f64((const float *)bf.contents, fd,
                                         (size_t)m.nv * 3u) < 2e-5 &&
                              fabs(e_got - e_ref) <= 2e-5 * fabs(e_ref) + 1e-5,
                          "het nh parity di=%d sp=%.2f", di, splits[si]);
                    CHECK(rel_l2_f32_f64((const float *)by.contents, yd,
                                         (size_t)m.nv * 3u) < 2e-5,
                          "het stiff parity di=%d sp=%.2f", di, splits[si]);
                    double d_err = 0.0;
                    const float *dg = (const float *)bdi.contents;
                    for (size_t i = 0u; i < (size_t)m.nv * 9u; i++) {
                        double e = fabs((double)dg[i] - (double)diag_cpu[i]);
                        if (e > d_err) d_err = e;
                    }
                    CHECK(d_err < 1e-4, "het diag parity di=%d sp=%.2f err=%.3e",
                          di, splits[si], d_err);
                }
            }
            if (si == 0) {
                // Exercise hetero PCG K*p split path explicitly and verify parity!
                bm_fem_pcg_params pp = {.mu = mat.mu,
                                        .lambda = mat.lambda,
                                        .alpha_m = 1.5f,
                                        .max_iters = 250u,
                                        .rtol = 1e-5};
                bm_fem_pcg_info pinfo, cinfo;
                CHECK(bm_gpu_fem_tet_pcg_solve_f32(
                          het, m.nv, m.nt, (__bridge void *)bt,
                          (__bridge void *)bdm, (__bridge void *)bv,
                          (__bridge void *)bm, NULL, (__bridge void *)bfx, NULL,
                          (__bridge void *)brhs, (__bridge void *)bdi, NULL,
                          (__bridge void *)bu, &pp, &pinfo) == BM_OK,
                      "het pcg ok");
                float *u_cpu = (float *)calloc(m.nv * 3u, sizeof(float));
                CHECK(bm_cpu_fem_tet_pcg_solve_f32(
                          m.nv, m.nt, m.tets, m.dm_inv, m.vol, m.mass, NULL,
                          fixed, NULL, rhs, diag_cpu, NULL, u_cpu, &pp,
                          &cinfo) == BM_OK,
                      "cpu pcg ref ok");
                double *ucd = (double *)malloc((size_t)m.nv * 3u * sizeof(double));
                for (size_t i = 0u; i < (size_t)m.nv * 3u; i++) ucd[i] = u_cpu[i];
                CHECK(pinfo.converged == 1 && pinfo.rel_residual <= 2e-5 &&
                          rel_l2_f32_f64((const float *)bu.contents, ucd,
                                         (size_t)m.nv * 3u) < 2e-4,
                      "het pcg conv=%d it=%u (cpu %u) rel=%.3e diff=%.3e",
                      pinfo.converged, pinfo.iters, cinfo.iters,
                      pinfo.rel_residual,
                      rel_l2_f32_f64((const float *)bu.contents, ucd,
                                     (size_t)m.nv * 3u));
                free(ucd);
                free(u_cpu);
            }
        }

        free(diag_cpu);
        free(xdef);
        free(rhs);
        free(fixed);
        free(xd);
        free(fd);
        free(yd);
        mesh_free(&m);
    }
    bm_gpu_fem_free(het);
}

static void test_hw_single_cb_encode_canaries(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    bm_gpu_fem *gpu = NULL;
    char msg[256];
    CHECK(bm_gpu_fem_create((__bridge void *)dev, (__bridge void *)q,
                            BM_FEM_GPU, &gpu, msg, sizeof msg) == BM_OK,
          "create gpu: %s", msg);

    test_mesh m;
    const float rho = 1.4f;
    mesh_build_cube(&m, 5u, 4u, 6u, rho, 0.04, 11840ull);
    bm_fem_tet_coloring col;
    CHECK(bm_fem_tet_coloring_build(m.nv, m.nt, m.tets, &col) == BM_OK,
          "coloring ok");

    const size_t pad = 64u;
    const size_t off = 36u; // Non-zero 4-byte-aligned offset!
    const size_t x_b = (size_t)m.nv * 3u * sizeof(float);
    const size_t t_b = (size_t)m.nt * 4u * sizeof(uint32_t);
    const size_t d_b = (size_t)m.nt * 9u * sizeof(float);
    const size_t v_b = (size_t)m.nt * sizeof(float);
    const size_t m_b = (size_t)m.nv * sizeof(float);
    const size_t di_b = (size_t)m.nv * 9u * sizeof(float);
    const size_t s_prep_b = BM_FEM_PREP_SUMMARY_U32 * sizeof(uint32_t);
    const size_t e_nh_b = BM_FEM_ENERGY_FLOATS * sizeof(float);
    const size_t s_pcg_b = BM_FEM_PCG_SUMMARY_FLOATS * sizeof(float);
    const size_t s_exp_b = BM_FEM_EXPLICIT_SUMMARY_FLOATS * sizeof(float);

    float *xdef = (float *)malloc(x_b);
    float *v0 = (float *)calloc(m.nv * 3u, sizeof(float));
    float *rhs = (float *)malloc(x_b);
    uint8_t *fixed = (uint8_t *)calloc(m.nv, 1u);
    for (uint32_t i = 0u; i < m.nv; i++) {
        xdef[3u * i + 0u] = m.x0[3u * i + 0u] * 1.05f;
        xdef[3u * i + 1u] = m.x0[3u * i + 1u] * 0.96f;
        xdef[3u * i + 2u] = m.x0[3u * i + 2u] * 1.03f;
        rhs[3u * i + 0u] = 0.05f * m.x0[3u * i + 0u];
        rhs[3u * i + 1u] = -0.1f * m.mass[i];
        rhs[3u * i + 2u] = 0.02f;
        if (m.x0[3u * i + 2u] < 1e-5f) fixed[i] = 1u;
    }

    // Allocate every output with 0xA5 guard bytes before off and at off + doc_bytes!
    id<MTLBuffer> bx0 = make_sh(dev, m.x0, x_b);
    id<MTLBuffer> bt = make_sh(dev, m.tets, t_b);
    id<MTLBuffer> bxdef = make_sh(dev, xdef, x_b);
    id<MTLBuffer> bfx = make_sh(dev, fixed, m.nv);
    id<MTLBuffer> brhs = make_sh(dev, rhs, x_b);

    id<MTLBuffer> bdm =
        [dev newBufferWithLength:off + d_b + pad options:MTLResourceStorageModeShared];
    id<MTLBuffer> bvol =
        [dev newBufferWithLength:off + v_b + pad options:MTLResourceStorageModeShared];
    id<MTLBuffer> bmass =
        [dev newBufferWithLength:off + m_b + pad options:MTLResourceStorageModeShared];
    id<MTLBuffer> bsprep =
        [dev newBufferWithLength:off + s_prep_b + pad options:MTLResourceStorageModeShared];
    id<MTLBuffer> bfnh =
        [dev newBufferWithLength:off + x_b + pad options:MTLResourceStorageModeShared];
    id<MTLBuffer> benh =
        [dev newBufferWithLength:off + e_nh_b + pad options:MTLResourceStorageModeShared];
    id<MTLBuffer> byst =
        [dev newBufferWithLength:off + x_b + pad options:MTLResourceStorageModeShared];
    id<MTLBuffer> bdi =
        [dev newBufferWithLength:off + di_b + pad options:MTLResourceStorageModeShared];
    id<MTLBuffer> bupcg =
        [dev newBufferWithLength:off + x_b + pad options:MTLResourceStorageModeShared];
    id<MTLBuffer> bspcg =
        [dev newBufferWithLength:off + s_pcg_b + pad options:MTLResourceStorageModeShared];
    id<MTLBuffer> bxio =
        [dev newBufferWithLength:off + x_b + pad options:MTLResourceStorageModeShared];
    id<MTLBuffer> bvio =
        [dev newBufferWithLength:off + x_b + pad options:MTLResourceStorageModeShared];
    id<MTLBuffer> bfexp =
        [dev newBufferWithLength:off + x_b + pad options:MTLResourceStorageModeShared];
    id<MTLBuffer> bsexp =
        [dev newBufferWithLength:off + s_exp_b + pad options:MTLResourceStorageModeShared];

    id<MTLBuffer> outs[14] = {bdm,  bvol,  bmass, bsprep, bfnh,  benh,  byst,
                              bdi,  bupcg, bspcg, bxio,   bvio,  bfexp, bsexp};
    size_t lens[14] = {d_b,      v_b,      m_b,     s_prep_b, x_b,
                       e_nh_b,   x_b,      di_b,    x_b,      s_pcg_b,
                       x_b,      x_b,      x_b,     s_exp_b};
    for (int i = 0; i < 14; i++) {
        memset(outs[i].contents, 0xA5, outs[i].length);
    }
    memcpy((uint8_t *)bxio.contents + off, xdef, x_b);
    memcpy((uint8_t *)bvio.contents + off, v0, x_b);

    // Pre-encoder overlap checks (including summary/energy aliasing inputs!).
    id<MTLCommandBuffer> cb = [q commandBuffer];
    const bm_fem_material mat = {.mu = 10.0f, .lambda = 20.0f};
    CHECK(bm_gpu_fem_tet_neohookean_f32_encode(
              gpu, (__bridge void *)cb, m.nv, m.nt, (__bridge void *)bxdef, 0u,
              (__bridge void *)bt, 0u, (__bridge void *)bdm, off,
              (__bridge void *)bvol, off, &mat, NULL, 0u, NULL,
              (__bridge void *)bfnh, off, (__bridge void *)bxdef, 0u,
              NULL) == BM_ERR_ARG,
          "energy_buf overlapping x_buf must fail before opening encoder");

    // Chain ALL 6 encoders into ONE single MTLCommandBuffer!
    CHECK(bm_gpu_fem_tet_prep_f32_encode(
              gpu, (__bridge void *)cb, m.nv, m.nt, (__bridge void *)bx0, 0u,
              (__bridge void *)bt, 0u, rho, (__bridge void *)bdm, off,
              (__bridge void *)bvol, off, (__bridge void *)bmass, off,
              (__bridge void *)bsprep, off, NULL) == BM_OK,
          "encode prep");
    CHECK(bm_gpu_fem_tet_neohookean_f32_encode(
              gpu, (__bridge void *)cb, m.nv, m.nt, (__bridge void *)bxdef, 0u,
              (__bridge void *)bt, 0u, (__bridge void *)bdm, off,
              (__bridge void *)bvol, off, &mat, NULL, 0u, &col,
              (__bridge void *)bfnh, off, (__bridge void *)benh, off,
              NULL) == BM_OK,
          "encode nh colored");
    CHECK(bm_gpu_fem_tet_stiffness_f32_encode(
              gpu, (__bridge void *)cb, m.nv, m.nt, (__bridge void *)bxdef, 0u,
              (__bridge void *)bt, 0u, (__bridge void *)bdm, off,
              (__bridge void *)bvol, off, (__bridge void *)bmass, off, 1.0f,
              &mat, NULL, 0u, &col, (__bridge void *)byst, off, NULL) == BM_OK,
          "encode stiff colored");
    CHECK(bm_gpu_fem_tet_diag_f32_encode(
              gpu, (__bridge void *)cb, m.nv, m.nt, (__bridge void *)bt, 0u,
              (__bridge void *)bdm, off, (__bridge void *)bvol, off,
              (__bridge void *)bmass, off, 1.0f, &mat, NULL, 0u, NULL,
              (__bridge void *)bdi, off, NULL) == BM_OK,
          "encode diag");
    bm_fem_pcg_params pp = {.mu = mat.mu,
                            .lambda = mat.lambda,
                            .alpha_m = 1.0f,
                            .max_iters = 120u,
                            .rtol = 1e-5};
    CHECK(bm_gpu_fem_tet_pcg_solve_f32_encode(
              gpu, (__bridge void *)cb, m.nv, m.nt, (__bridge void *)bt, 0u,
              (__bridge void *)bdm, off, (__bridge void *)bvol, off,
              (__bridge void *)bmass, off, NULL, 0u, (__bridge void *)bfx, 0u,
              NULL, 0u, (__bridge void *)brhs, 0u, (__bridge void *)bdi, off,
              &col, (__bridge void *)bupcg, off, (__bridge void *)bspcg, off,
              &pp) == BM_OK,
          "encode pcg");
    bm_fem_explicit_params ep = {.mu = mat.mu,
                                 .lambda = mat.lambda,
                                 .dt = 1e-3f,
                                 .damping = 0.1f,
                                 .gx = 0.0f,
                                 .gy = -9.8f,
                                 .gz = 0.0f,
                                 .n_steps = 4u,
                                 .flags = BM_FEM_EXPLICIT_VERLET};
    CHECK(bm_gpu_fem_tet_explicit_steps_f32_encode(
              gpu, (__bridge void *)cb, m.nv, m.nt, (__bridge void *)bt, 0u,
              (__bridge void *)bdm, off, (__bridge void *)bvol, off,
              (__bridge void *)bmass, off, NULL, 0u, (__bridge void *)bfx, 0u,
              NULL, 0u, &col, (__bridge void *)bxio, off,
              (__bridge void *)bvio, off, (__bridge void *)bfexp, off,
              (__bridge void *)bsexp, off, &ep) == BM_OK,
          "encode explicit");

    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "single-CB completed");

    // Verify ALL 14 output buffers' 0xA5 guard canaries!
    for (int i = 0; i < 14; i++) {
        CHECK(check_canary((const uint8_t *)outs[i].contents, off, lens[i],
                           pad),
              "0xA5 guard canary intact on output %d", i);
    }

    // Verify outputs against pure-double references.
    const uint32_t *prep_sum =
        (const uint32_t *)((const uint8_t *)bsprep.contents + off);
    CHECK(prep_sum[0] == 0u && prep_sum[1] == 0u, "prep summary zero bad");
    const float *pcg_sum =
        (const float *)((const uint8_t *)bspcg.contents + off);
    CHECK(pcg_sum[2] == 1.0f && pcg_sum[0] <= 2e-5f,
          "pcg summary conv=%.0f rel=%.3e", pcg_sum[2], pcg_sum[0]);
    const float *exp_sum =
        (const float *)((const uint8_t *)bsexp.contents + off);
    CHECK(isfinite(exp_sum[0]) && isfinite(exp_sum[1]) && exp_sum[1] >= 0.0f,
          "exp summary ke=%.4f pe=%.4f", exp_sum[0], exp_sum[1]);

    double *xd = (double *)malloc((size_t)m.nv * 3u * sizeof(double));
    double *vd = (double *)calloc((size_t)m.nv * 3u, sizeof(double));
    double *fd = (double *)malloc((size_t)m.nv * 3u * sizeof(double));
    for (size_t i = 0u; i < (size_t)m.nv * 3u; i++) xd[i] = (double)xdef[i];
    double e_ref = ref_neohookean_f64(m.nv, m.nt, xd, m.tets, m.dm_inv, m.vol,
                                      mat.mu, mat.lambda, NULL, fd, 0);
    const float *got_fnh =
        (const float *)((const uint8_t *)bfnh.contents + off);
    const float *got_enh =
        (const float *)((const uint8_t *)benh.contents + off);
    CHECK(rel_l2_f32_f64(got_fnh, fd, (size_t)m.nv * 3u) < 2e-5 &&
              fabs((double)got_enh[0] - e_ref) <= 2e-5 * fabs(e_ref) + 1e-5,
          "single-CB nh parity");

    ref_explicit_f64(m.nv, m.nt, m.tets, m.dm_inv, m.vol, m.mass, NULL, fixed,
                     NULL, xd, vd, mat.mu, mat.lambda, ep.dt, ep.damping, ep.gx,
                     ep.gy, ep.gz, ep.n_steps, 1);
    const float *got_xio =
        (const float *)((const uint8_t *)bxio.contents + off);
    const float *got_vio =
        (const float *)((const uint8_t *)bvio.contents + off);
    CHECK(rel_l2_f32_f64(got_xio, xd, (size_t)m.nv * 3u) < 2e-5 &&
              rel_l2_f32_f64(got_vio, vd, (size_t)m.nv * 3u) < 1e-4,
          "single-CB explicit parity");

    free(xd);
    free(vd);
    free(fd);
    free(xdef);
    free(v0);
    free(rhs);
    free(fixed);
    bm_fem_tet_coloring_free(&col);
    mesh_free(&m);
    bm_gpu_fem_free(gpu);
}

// AUTO route for the two iterative tet solvers: below FEM_ITER_CPU_MAX_TETS a
// call must not touch the GPU (gpu_ns stays 0.0) and must return the CPU
// engine's own bytes; above it the call must commit a command buffer. Route,
// not timing: nothing here measures how long the two arms take.
static double rel_l2_f32_f32(const float *a, const float *b, size_t n)
{
    double nd = 0.0, na = 0.0;
    for (size_t i = 0; i < n; i++) {
        const double d = (double)a[i] - (double)b[i];
        nd += d * d;
        na += (double)a[i] * (double)a[i];
    }
    return na > 0.0 ? sqrt(nd / na) : sqrt(nd);
}

static void route_pcg_case(id<MTLDevice> dev, bm_gpu_fem *a, bm_gpu_fem *cpu,
                           bm_gpu_fem *gpu, uint32_t n, int expect_cpu)
{
    test_mesh m;
    mesh_build_cube(&m, n, n, n, 1.0f, 0.0, 11u);
    const size_t x_b = (size_t)m.nv * 3u * 4u;
    const size_t t_b = (size_t)m.nt * 4u * 4u;
    const size_t d_b = (size_t)m.nt * 9u * 4u;
    const size_t v_b = (size_t)m.nt * 4u;
    const size_t m_b = (size_t)m.nv * 4u;
    const size_t di_b = (size_t)m.nv * 9u * 4u;
    float *rhs = (float *)calloc((size_t)m.nv * 3u, 4u);
    float *diag = (float *)calloc((size_t)m.nv * 9u, 4u);
    uint8_t *fixed = (uint8_t *)calloc(m.nv, 1u);
    for (uint32_t v = 0u; v < m.nv; v++) {
        rhs[3u * v + 1u] = -1.0e-3f * (float)(v % 7u);
        if (m.x0[3u * v] < 1e-6f) fixed[v] = 1u;
    }
    bm_fem_tet_coloring col;
    CHECK(bm_fem_tet_coloring_build(m.nv, m.nt, m.tets, &col) == BM_OK,
          "route pcg n=%u coloring", n);
    id<MTLBuffer> bt = make_sh(dev, m.tets, t_b);
    id<MTLBuffer> bdm = make_sh(dev, m.dm_inv, d_b);
    id<MTLBuffer> bvol = make_sh(dev, m.vol, v_b);
    id<MTLBuffer> bmass = make_sh(dev, m.mass, m_b);
    id<MTLBuffer> bfx = make_sh(dev, fixed, m.nv);
    id<MTLBuffer> brhs = make_sh(dev, rhs, x_b);
    id<MTLBuffer> bdi = make_sh(dev, diag, di_b);
    id<MTLBuffer> bu = make_sh(dev, NULL, x_b);
    const bm_fem_material mat = {.mu = 1.0f, .lambda = 1.0f};
    CHECK(bm_gpu_fem_tet_diag_f32(gpu, m.nv, m.nt, (__bridge void *)bt,
                                  (__bridge void *)bdm, (__bridge void *)bvol,
                                  (__bridge void *)bmass, 0.0f, &mat, NULL,
                                  &col, (__bridge void *)bdi, NULL) == BM_OK,
          "route pcg n=%u diag", n);
    float *u_cpu = (float *)malloc(x_b);
    float *u_auto = (float *)malloc(x_b);
    bm_fem_pcg_params pp = {.mu = 1.0f,
                            .lambda = 1.0f,
                            .alpha_m = 0.0f,
                            .max_iters = 200u,
                            .rtol = 1e-5,
                            .threads = 0u,
                            .flags = 0u};
    bm_fem_pcg_info info;
    CHECK(bm_gpu_fem_tet_pcg_solve_f32(
              cpu, m.nv, m.nt, (__bridge void *)bt, (__bridge void *)bdm,
              (__bridge void *)bvol, (__bridge void *)bmass, NULL,
              (__bridge void *)bfx, NULL, (__bridge void *)brhs,
              (__bridge void *)bdi, &col, (__bridge void *)bu, &pp, NULL) ==
              BM_OK,
          "route pcg n=%u CPU arm", n);
    memcpy(u_cpu, bu.contents, x_b);
    memset(&info, 0, sizeof info);
    CHECK(bm_gpu_fem_tet_pcg_solve_f32(
              a, m.nv, m.nt, (__bridge void *)bt, (__bridge void *)bdm,
              (__bridge void *)bvol, (__bridge void *)bmass, NULL,
              (__bridge void *)bfx, NULL, (__bridge void *)brhs,
              (__bridge void *)bdi, &col, (__bridge void *)bu, &pp, &info) ==
              BM_OK,
          "route pcg n=%u AUTO arm", n);
    memcpy(u_auto, bu.contents, x_b);
    if (expect_cpu) {
        CHECK(info.gpu_ns == 0.0,
              "pcg nt=%u AUTO must stay on the CPU (gpu_ns=%.1f)", m.nt,
              info.gpu_ns);
        CHECK(memcmp(u_auto, u_cpu, x_b) == 0,
              "pcg nt=%u AUTO output must be the CPU engine's own bytes", m.nt);
    } else {
        CHECK(info.gpu_ns > 0.0, "pcg nt=%u AUTO must commit a command buffer",
              m.nt);
        CHECK(rel_l2_f32_f32(u_auto, u_cpu, (size_t)m.nv * 3u) < 1e-5,
              "pcg nt=%u AUTO must agree with the CPU arm", m.nt);
    }
    free(u_cpu);
    free(u_auto);
    free(rhs);
    free(diag);
    free(fixed);
    bm_fem_tet_coloring_free(&col);
    mesh_free(&m);
}

static void route_explicit_case(id<MTLDevice> dev, bm_gpu_fem *a,
                                bm_gpu_fem *cpu, uint32_t n, int expect_cpu)
{
    test_mesh m;
    mesh_build_cube(&m, n, n, n, 1.0f, 0.0, 13u);
    const size_t x_b = (size_t)m.nv * 3u * 4u;
    const size_t t_b = (size_t)m.nt * 4u * 4u;
    const size_t d_b = (size_t)m.nt * 9u * 4u;
    const size_t v_b = (size_t)m.nt * 4u;
    const size_t m_b = (size_t)m.nv * 4u;
    float *x0 = (float *)malloc(x_b);
    float *v0 = (float *)calloc((size_t)m.nv * 3u, 4u);
    uint8_t *fixed = (uint8_t *)calloc(m.nv, 1u);
    memcpy(x0, m.x0, x_b);
    for (uint32_t v = 0u; v < m.nv; v++) {
        if (m.x0[3u * v] < 1e-6f) fixed[v] = 1u;
    }
    bm_fem_tet_coloring col;
    CHECK(bm_fem_tet_coloring_build(m.nv, m.nt, m.tets, &col) == BM_OK,
          "route explicit n=%u coloring", n);
    id<MTLBuffer> bt = make_sh(dev, m.tets, t_b);
    id<MTLBuffer> bdm = make_sh(dev, m.dm_inv, d_b);
    id<MTLBuffer> bvol = make_sh(dev, m.vol, v_b);
    id<MTLBuffer> bmass = make_sh(dev, m.mass, m_b);
    id<MTLBuffer> bfx = make_sh(dev, fixed, m.nv);
    id<MTLBuffer> bx = make_sh(dev, x0, x_b);
    id<MTLBuffer> bv = make_sh(dev, v0, x_b);
    bm_fem_explicit_params ep = {.mu = 1.0f,
                                 .lambda = 1.0f,
                                 .dt = 1.0e-4f,
                                 .damping = 0.0f,
                                 .gx = 0.0f,
                                 .gy = -9.81f,
                                 .gz = 0.0f,
                                 .n_steps = 16u,
                                 .threads = 0u,
                                 .flags = 0u};
    float *x_cpu = (float *)malloc(x_b);
    float *x_auto = (float *)malloc(x_b);
    bm_fem_explicit_info info;
    CHECK(bm_gpu_fem_tet_explicit_steps_f32(
              cpu, m.nv, m.nt, (__bridge void *)bt, (__bridge void *)bdm,
              (__bridge void *)bvol, (__bridge void *)bmass, NULL,
              (__bridge void *)bfx, NULL, &col, (__bridge void *)bx,
              (__bridge void *)bv, NULL, &ep, NULL) == BM_OK,
          "route explicit n=%u CPU arm", n);
    memcpy(x_cpu, bx.contents, x_b);
    // x_io and v_io are updated in place, so the AUTO arm has to start from the
    // same state the CPU arm started from.
    memcpy(bx.contents, x0, x_b);
    memcpy(bv.contents, v0, x_b);
    memset(&info, 0, sizeof info);
    CHECK(bm_gpu_fem_tet_explicit_steps_f32(
              a, m.nv, m.nt, (__bridge void *)bt, (__bridge void *)bdm,
              (__bridge void *)bvol, (__bridge void *)bmass, NULL,
              (__bridge void *)bfx, NULL, &col, (__bridge void *)bx,
              (__bridge void *)bv, NULL, &ep, &info) == BM_OK,
          "route explicit n=%u AUTO arm", n);
    memcpy(x_auto, bx.contents, x_b);
    if (expect_cpu) {
        CHECK(info.gpu_ns == 0.0,
              "explicit nt=%u AUTO must stay on the CPU (gpu_ns=%.1f)", m.nt,
              info.gpu_ns);
        CHECK(memcmp(x_auto, x_cpu, x_b) == 0,
              "explicit nt=%u AUTO output must be the CPU engine's own bytes",
              m.nt);
    } else {
        CHECK(info.gpu_ns > 0.0,
              "explicit nt=%u AUTO must commit a command buffer", m.nt);
        CHECK(rel_l2_f32_f32(x_auto, x_cpu, (size_t)m.nv * 3u) < 1e-4,
              "explicit nt=%u AUTO must agree with the CPU arm", m.nt);
    }
    free(x0);
    free(v0);
    free(fixed);
    free(x_cpu);
    free(x_auto);
    bm_fem_tet_coloring_free(&col);
    mesh_free(&m);
}

static void test_hw_auto_iter_route(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_fem *a = NULL, *cpu = NULL, *gpu = NULL;
    char msg[256];
    CHECK(bm_gpu_fem_create((__bridge void *)dev, (__bridge void *)q, BM_FEM_AUTO,
                            &a, msg, sizeof msg) == BM_OK,
          "iter route create AUTO: %s", msg);
    CHECK(bm_gpu_fem_create((__bridge void *)dev, (__bridge void *)q, BM_FEM_CPU,
                            &cpu, msg, sizeof msg) == BM_OK,
          "iter route create CPU: %s", msg);
    CHECK(bm_gpu_fem_create((__bridge void *)dev, (__bridge void *)q, BM_FEM_GPU,
                            &gpu, msg, sizeof msg) == BM_OK,
          "iter route create GPU: %s", msg);
    if (a == NULL || cpu == NULL || gpu == NULL) {
        if (a != NULL) bm_gpu_fem_free(a);
        if (cpu != NULL) bm_gpu_fem_free(cpu);
        if (gpu != NULL) bm_gpu_fem_free(gpu);
        return;
    }
    // 13^3 = 10,985 tets is under the bound and 14^3 = 13,720 is over it, so
    // the pair brackets the cut from both sides; 16^3 and 18^3 are well past it.
    route_pcg_case(dev, a, cpu, gpu, 13u, 1);
    route_pcg_case(dev, a, cpu, gpu, 14u, 0);
    route_pcg_case(dev, a, cpu, gpu, 18u, 0);
    route_explicit_case(dev, a, cpu, 12u, 1);
    route_explicit_case(dev, a, cpu, 14u, 0);
    bm_gpu_fem_free(a);
    bm_gpu_fem_free(cpu);
    bm_gpu_fem_free(gpu);
}

// 4-Caller Shared-Handle GPU + HETERO TSan Stress
typedef struct gpu_tsan_arg {
    bm_gpu_fem *ctx;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    const test_mesh *m;
    uint32_t tid;
    int ok;
} gpu_tsan_arg;

static void *gpu_tsan_worker(void *varg)
{
    @autoreleasepool {
        gpu_tsan_arg *a = (gpu_tsan_arg *)varg;
        const test_mesh *m = a->m;
        const size_t x_b = (size_t)m->nv * 3u * sizeof(float);
        const size_t t_b = (size_t)m->nt * 4u * sizeof(uint32_t);
        const size_t d_b = (size_t)m->nt * 9u * sizeof(float);
        const size_t v_b = (size_t)m->nt * sizeof(float);
        const size_t m_b = (size_t)m->nv * sizeof(float);

        id<MTLBuffer> bx = make_sh(a->dev, m->x0, x_b);
        id<MTLBuffer> bt = make_sh(a->dev, m->tets, t_b);
        id<MTLBuffer> bdm = make_sh(a->dev, m->dm_inv, d_b);
        id<MTLBuffer> bv = make_sh(a->dev, m->vol, v_b);
        id<MTLBuffer> bm = make_sh(a->dev, m->mass, m_b);
        id<MTLBuffer> bf = make_sh(a->dev, NULL, x_b);
        id<MTLBuffer> by = make_sh(a->dev, NULL, x_b);
        float *xp = (float *)bx.contents;
        for (size_t i = 0u; i < (size_t)m->nv * 3u; i++) {
            xp[i] *= (1.0f + 0.02f * (float)(a->tid + 1u));
        }
        const bm_fem_material mat = {.mu = 8.0f, .lambda = 16.0f};
        for (int iter = 0; iter < 4; iter++) {
            double e = 0.0;
            if (bm_gpu_fem_tet_neohookean_f32(
                    a->ctx, m->nv, m->nt, (__bridge void *)bx,
                    (__bridge void *)bt, (__bridge void *)bdm,
                    (__bridge void *)bv, &mat, NULL, NULL, (__bridge void *)bf,
                    &e, NULL, NULL) != BM_OK ||
                !isfinite(e)) {
                a->ok = 0;
                return NULL;
            }
            if (bm_gpu_fem_tet_stiffness_f32(
                    a->ctx, m->nv, m->nt, (__bridge void *)bx,
                    (__bridge void *)bt, (__bridge void *)bdm,
                    (__bridge void *)bv, (__bridge void *)bm, 1.0f, &mat, NULL,
                    NULL, (__bridge void *)by, NULL, NULL) != BM_OK) {
                a->ok = 0;
                return NULL;
            }
            // Also concurrently exercise composable _encode pool!
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            if (bm_gpu_fem_tet_neohookean_f32_encode(
                    a->ctx, (__bridge void *)cb, m->nv, m->nt,
                    (__bridge void *)bx, 0u, (__bridge void *)bt, 0u,
                    (__bridge void *)bdm, 0u, (__bridge void *)bv, 0u, &mat,
                    NULL, 0u, NULL, (__bridge void *)bf, 0u, NULL, 0u,
                    NULL) != BM_OK) {
                a->ok = 0;
                return NULL;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                a->ok = 0;
                return NULL;
            }
        }
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    test_mesh m;
    mesh_build_cube(&m, 6u, 6u, 6u, 1.0f, 0.03, 11850ull);
    const bm_fem_mode modes[2] = {BM_FEM_GPU, BM_FEM_HETERO};
    for (int mi = 0; mi < 2; mi++) {
        bm_gpu_fem *ctx = NULL;
        char msg[256];
        CHECK(bm_gpu_fem_create((__bridge void *)dev, (__bridge void *)q,
                                modes[mi], &ctx, msg, sizeof msg) == BM_OK,
              "create tsan mode %d: %s", mi, msg);
        pthread_t th[4];
        gpu_tsan_arg args[4];
        for (uint32_t i = 0u; i < 4u; i++) {
            args[i].ctx = ctx;
            args[i].dev = dev;
            args[i].q = q;
            args[i].m = &m;
            args[i].tid = i;
            args[i].ok = 1;
            pthread_create(&th[i], NULL, gpu_tsan_worker, &args[i]);
        }
        for (uint32_t i = 0u; i < 4u; i++) {
            pthread_join(th[i], NULL);
            CHECK(args[i].ok == 1, "gpu/het tsan mode=%d worker=%u ok", mi, i);
        }
        bm_gpu_fem_free(ctx);
    }
    mesh_free(&m);
}

static void run_hw(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        CHECK(dev != nil, "Metal device present");
        if (dev == nil) return;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil, "Metal command queue created");
        if (q == nil) return;

        test_hw_gpu_and_private_matrix(dev, q);
        test_hw_extreme_hetero_splits(dev, q);
        test_hw_single_cb_encode_canaries(dev, q);
        test_hw_auto_iter_route(dev, q);
        test_hw_tsan_stress(dev, q);
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        run_hw();
    } else {
        test_cpu_validation();
        test_cpu_prep_and_conservation();
        test_cpu_neohookean_physics();
        test_cpu_stiffness_diag_pcg_explicit();
        test_cpu_tsan_stress();
    }
    if (g_fails != 0) {
        fprintf(stderr, "test_fem: %d failure(s)\n", g_fails);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
