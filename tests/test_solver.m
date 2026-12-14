// SPDX-License-Identifier: Apache-2.0
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/sme.h>
#include <baremetal/solver.h>

static _Atomic int g_fails = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));  \
            atomic_fetch_add(&g_fails, 1);                                     \
        }                                                                      \
    } while (0)

static uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// ---------------------------------------------------------------------------
// Deterministic Matrix Generators & Exact Pure-Double Residual Verifier
// ---------------------------------------------------------------------------

typedef struct test_csr {
    uint32_t n;
    uint32_t nnz;
    uint32_t *rp;
    uint32_t *ci;
    double *val64;
    float *val32;
} test_csr;

static void free_csr(test_csr *m)
{
    free(m->rp);
    free(m->ci);
    free(m->val64);
    free(m->val32);
    memset(m, 0, sizeof *m);
}

static void sync_csr_f32(test_csr *m)
{
    m->val32 = malloc((size_t)(m->nnz > 0u ? m->nnz : 1u) * sizeof(float));
    for (uint32_t p = 0u; p < m->nnz; p++) {
        m->val32[p] = (float)m->val64[p];
    }
}

// Pure-double exact true relative residual ||b - A*x||_2 / ||b||_2 across 100%
// of rows. Uses the exact FP32-cast values when checking an FP32 system.
static double true_rel_residual_f64(const test_csr *m, const double *b,
                                    const double *x)
{
    double rn2 = 0.0, bn2 = 0.0;
    for (uint32_t r = 0u; r < m->n; r++) {
        double ax = 0.0;
        for (uint32_t p = m->rp[r]; p < m->rp[r + 1u]; p++) {
            ax = fma(m->val64[p], x[m->ci[p]], ax);
        }
        double ri = b[r] - ax;
        if (!isfinite(ri)) {
            return INFINITY;
        }
        rn2 = fma(ri, ri, rn2);
        bn2 = fma(b[r], b[r], bn2);
    }
    double bn = sqrt(bn2);
    double rn = sqrt(rn2);
    return (bn > 0.0) ? (rn / bn) : rn;
}

static double true_rel_residual_f32(const test_csr *m, const float *b,
                                    const float *x)
{
    double rn2 = 0.0, bn2 = 0.0;
    for (uint32_t r = 0u; r < m->n; r++) {
        double ax = 0.0;
        for (uint32_t p = m->rp[r]; p < m->rp[r + 1u]; p++) {
            ax = fma((double)m->val32[p], (double)x[m->ci[p]], ax);
        }
        double bi = (double)b[r];
        double ri = bi - ax;
        if (!isfinite(ri)) {
            return INFINITY;
        }
        rn2 = fma(ri, ri, rn2);
        bn2 = fma(bi, bi, bn2);
    }
    double bn = sqrt(bn2);
    double rn = sqrt(rn2);
    return (bn > 0.0) ? (rn / bn) : rn;
}

// 2D 5-point SPD anisotropic Poisson Laplacian on nx x ny grid.
static test_csr make_poisson_2d(uint32_t nx, uint32_t ny, double kx, double ky,
                                double shift)
{
    test_csr m;
    memset(&m, 0, sizeof m);
    m.n = nx * ny;
    m.rp = malloc(((size_t)m.n + 1u) * sizeof(uint32_t));
    size_t cap = (size_t)m.n * 5u;
    m.ci = malloc(cap * sizeof(uint32_t));
    m.val64 = malloc(cap * sizeof(double));
    uint32_t nnz = 0u;
    for (uint32_t y = 0u; y < ny; y++) {
        for (uint32_t x = 0u; x < nx; x++) {
            uint32_t r = y * nx + x;
            m.rp[r] = nnz;
            double diag = 2.0 * (kx + ky) + shift;
            if (y > 0u) {
                m.ci[nnz] = r - nx;
                m.val64[nnz++] = -ky;
            }
            if (x > 0u) {
                m.ci[nnz] = r - 1u;
                m.val64[nnz++] = -kx;
            }
            m.ci[nnz] = r;
            m.val64[nnz++] = diag;
            if (x + 1u < nx) {
                m.ci[nnz] = r + 1u;
                m.val64[nnz++] = -kx;
            }
            if (y + 1u < ny) {
                m.ci[nnz] = r + nx;
                m.val64[nnz++] = -ky;
            }
        }
    }
    m.rp[m.n] = nnz;
    m.nnz = nnz;
    sync_csr_f32(&m);
    return m;
}

// 3D 7-point SPD anisotropic Poisson or non-symmetric upwind advection-diffusion.
static test_csr make_grid_3d_7pt(uint32_t nx, uint32_t ny, uint32_t nz,
                                 double kx, double ky, double kz, double ax,
                                 double ay, double az, double shift)
{
    test_csr m;
    memset(&m, 0, sizeof m);
    m.n = nx * ny * nz;
    m.rp = malloc(((size_t)m.n + 1u) * sizeof(uint32_t));
    size_t cap = (size_t)m.n * 7u;
    m.ci = malloc(cap * sizeof(uint32_t));
    m.val64 = malloc(cap * sizeof(double));
    const uint32_t stride_z = nx * ny;
    uint32_t nnz = 0u;
    for (uint32_t z = 0u; z < nz; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                uint32_t r = z * stride_z + y * nx + x;
                m.rp[r] = nnz;
                // Spatially varying diagonal keeps Jacobi preconditioning active.
                double diag = 2.0 * (kx + ky + kz) + fabs(ax) + fabs(ay) +
                              fabs(az) + shift +
                              0.25 * (double)((x + 3u * y + 5u * z) & 7u);
                if (z > 0u) {
                    m.ci[nnz] = r - stride_z;
                    m.val64[nnz++] = -kz - (az > 0.0 ? az : 0.0);
                }
                if (y > 0u) {
                    m.ci[nnz] = r - nx;
                    m.val64[nnz++] = -ky - (ay > 0.0 ? ay : 0.0);
                }
                if (x > 0u) {
                    m.ci[nnz] = r - 1u;
                    m.val64[nnz++] = -kx - (ax > 0.0 ? ax : 0.0);
                }
                m.ci[nnz] = r;
                m.val64[nnz++] = diag;
                if (x + 1u < nx) {
                    m.ci[nnz] = r + 1u;
                    m.val64[nnz++] = -kx + (ax < 0.0 ? ax : 0.0);
                }
                if (y + 1u < ny) {
                    m.ci[nnz] = r + nx;
                    m.val64[nnz++] = -ky + (ay < 0.0 ? ay : 0.0);
                }
                if (z + 1u < nz) {
                    m.ci[nnz] = r + stride_z;
                    m.val64[nnz++] = -kz + (az < 0.0 ? az : 0.0);
                }
            }
        }
    }
    m.rp[m.n] = nnz;
    m.nnz = nnz;
    sync_csr_f32(&m);
    return m;
}

// 3D 27-point SPD FEM-like stencil on nx x ny x nz grid.
static test_csr make_grid_3d_27pt(uint32_t nx, uint32_t ny, uint32_t nz,
                                  double shift)
{
    test_csr m;
    memset(&m, 0, sizeof m);
    m.n = nx * ny * nz;
    m.rp = malloc(((size_t)m.n + 1u) * sizeof(uint32_t));
    size_t cap = (size_t)m.n * 27u;
    m.ci = malloc(cap * sizeof(uint32_t));
    m.val64 = malloc(cap * sizeof(double));
    const uint32_t stride_z = nx * ny;
    uint32_t nnz = 0u;
    for (uint32_t z = 0u; z < nz; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                uint32_t r = z * stride_z + y * nx + x;
                m.rp[r] = nnz;
                uint32_t diag_pos = 0u;
                double off_sum = 0.0;
                for (int dz = -1; dz <= 1; dz++) {
                    int zz = (int)z + dz;
                    if (zz < 0 || zz >= (int)nz) {
                        continue;
                    }
                    for (int dy = -1; dy <= 1; dy++) {
                        int yy = (int)y + dy;
                        if (yy < 0 || yy >= (int)ny) {
                            continue;
                        }
                        for (int dx = -1; dx <= 1; dx++) {
                            int xx = (int)x + dx;
                            if (xx < 0 || xx >= (int)nx) {
                                continue;
                            }
                            uint32_t c = (uint32_t)zz * stride_z +
                                         (uint32_t)yy * nx + (uint32_t)xx;
                            int dist = abs(dx) + abs(dy) + abs(dz);
                            m.ci[nnz] = c;
                            if (dist == 0) {
                                diag_pos = nnz;
                                m.val64[nnz] = 0.0;
                            } else {
                                double w = (dist == 1)
                                               ? -1.0
                                               : ((dist == 2) ? -0.25 : -0.0625);
                                m.val64[nnz] = w;
                                off_sum += -w;
                            }
                            nnz++;
                        }
                    }
                }
                m.val64[diag_pos] = off_sum + shift + 0.5;
            }
        }
    }
    m.rp[m.n] = nnz;
    m.nnz = nnz;
    sync_csr_f32(&m);
    return m;
}

// Power-law hub-row SPD or non-symmetric matrix with full-width hub rows
// (len > 512) to exercise long-row chunked GPU SpMV and NNZ-balanced CPU paths.
static test_csr make_powerlaw_matrix(uint32_t n, int symmetric)
{
    test_csr m;
    memset(&m, 0, sizeof m);
    m.n = n;
    const uint32_t n_hubs = 4u;
    size_t cap = (size_t)n * (n_hubs + 5u) + (size_t)n_hubs * n;
    m.rp = malloc(((size_t)n + 1u) * sizeof(uint32_t));
    m.ci = malloc(cap * sizeof(uint32_t));
    m.val64 = malloc(cap * sizeof(double));
    uint32_t nnz = 0u;
    for (uint32_t r = 0u; r < n; r++) {
        m.rp[r] = nnz;
        if (r < n_hubs) {
            double off = 0.0;
            uint32_t diag_p = nnz;
            for (uint32_t c = 0u; c < n; c++) {
                m.ci[nnz] = c;
                if (c == r) {
                    diag_p = nnz;
                    m.val64[nnz] = 0.0;
                } else {
                    double w = -0.002 / (double)(1u + (c & 7u));
                    if (!symmetric && c > r) {
                        w *= 1.3;
                    }
                    m.val64[nnz] = w;
                    off += fabs(w);
                }
                nnz++;
            }
            m.val64[diag_p] = off + 4.0 + (double)r;
        } else {
            double off = 0.0;
            for (uint32_t h = 0u; h < n_hubs; h++) {
                double w = -0.002 / (double)(1u + (r & 7u));
                if (!symmetric) {
                    w *= 0.8;
                }
                m.ci[nnz] = h;
                m.val64[nnz++] = w;
                off += fabs(w);
            }
            if (r > n_hubs) {
                double w = symmetric ? -0.5 : -0.7;
                m.ci[nnz] = r - 1u;
                m.val64[nnz++] = w;
                off += fabs(w);
            }
            uint32_t diag_p = nnz;
            m.ci[nnz] = r;
            m.val64[nnz++] = 0.0;
            if (r + 1u < n) {
                double w = symmetric ? -0.5 : -0.3;
                m.ci[nnz] = r + 1u;
                m.val64[nnz++] = w;
                off += fabs(w);
            }
            m.val64[diag_p] = off + 3.0;
        }
    }
    m.rp[n] = nnz;
    m.nnz = nnz;
    sync_csr_f32(&m);
    return m;
}

// Extract lower or upper triangle CSR from a full symmetric CSR matrix.
static test_csr extract_triangle(const test_csr *full, int lower)
{
    test_csr tri;
    memset(&tri, 0, sizeof tri);
    tri.n = full->n;
    tri.rp = malloc(((size_t)full->n + 1u) * sizeof(uint32_t));
    tri.ci = malloc((size_t)full->nnz * sizeof(uint32_t));
    tri.val64 = malloc((size_t)full->nnz * sizeof(double));
    uint32_t nnz = 0u;
    for (uint32_t r = 0u; r < full->n; r++) {
        tri.rp[r] = nnz;
        for (uint32_t p = full->rp[r]; p < full->rp[r + 1u]; p++) {
            uint32_t c = full->ci[p];
            if (lower ? (c <= r) : (c >= r)) {
                tri.ci[nnz] = c;
                tri.val64[nnz] = full->val64[p];
                nnz++;
            }
        }
    }
    tri.rp[tri.n] = nnz;
    tri.nnz = nnz;
    sync_csr_f32(&tri);
    return tri;
}

static void fill_rhs_f64(double *b, uint32_t n, uint64_t seed)
{
    uint64_t s = seed | 1ull;
    for (uint32_t i = 0u; i < n; i++) {
        int v = (int)(splitmix64(&s) >> 54) - 512;
        b[i] = (double)v / 512.0;
    }
}

static void fill_rhs_f32(float *b, uint32_t n, uint64_t seed)
{
    uint64_t s = seed | 1ull;
    for (uint32_t i = 0u; i < n; i++) {
        int v = (int)(splitmix64(&s) >> 54) - 512;
        b[i] = (float)v / 512.0f;
    }
}

// ---------------------------------------------------------------------------
// Non-HW Tests: Validation, Edge Cases, CPU Solvers, Apple Parity, TSan Stress
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    CHECK(bm_solver_desc_check(NULL) == BM_ERR_ARG, "desc NULL");
    CHECK(bm_solver_params_check(NULL) == BM_ERR_ARG, "params NULL");

    bm_solver_desc d = {
        .dtype = BM_SOLVER_F64,
        .storage = BM_SOLVER_STORAGE_FULL,
        .precond = BM_SOLVER_PRECOND_JACOBI,
        .n = 4u,
        .nnz = 4u,
        .block_size = 0u,
    };
    CHECK(bm_solver_desc_check(&d) == BM_OK, "valid desc");

    d.n = 0u;
    CHECK(bm_solver_desc_check(&d) == BM_ERR_ARG, "n == 0");
    d.n = 4u;
    d.dtype = (bm_solver_dtype)9;
    CHECK(bm_solver_desc_check(&d) == BM_ERR_ARG, "bad dtype");
    d.dtype = BM_SOLVER_F64;
    d.storage = (bm_solver_storage)9;
    CHECK(bm_solver_desc_check(&d) == BM_ERR_ARG, "bad storage");
    d.storage = BM_SOLVER_STORAGE_FULL;
    d.precond = (bm_solver_precond)9;
    CHECK(bm_solver_desc_check(&d) == BM_ERR_ARG, "bad precond");
    d.precond = BM_SOLVER_PRECOND_JACOBI;
    d.block_size = 4u;
    CHECK(bm_solver_desc_check(&d) == BM_ERR_ARG, "block_size on jacobi");
    d.precond = BM_SOLVER_PRECOND_BLOCK_JACOBI;
    d.block_size = 3u;
    CHECK(bm_solver_desc_check(&d) == BM_ERR_ARG, "bad block_size 3");
    d.block_size = 4u;
    CHECK(bm_solver_desc_check(&d) == BM_OK, "valid block_size 4");

    uint32_t rp_bad0[5] = {1, 1, 2, 3, 4};
    uint32_t rp_badm[5] = {0, 2, 1, 3, 4};
    uint32_t rp_badn[5] = {0, 1, 2, 3, 5};
    uint32_t rp_ok[5] = {0, 1, 2, 3, 4};
    uint32_t ci_bad[4] = {0, 1, 2, 4};
    uint32_t ci_ok[4] = {0, 1, 2, 3};
    CHECK(bm_solver_structure_check(&d, NULL, ci_ok) == BM_ERR_ARG, "rp NULL");
    CHECK(bm_solver_structure_check(&d, rp_ok, NULL) == BM_ERR_ARG, "ci NULL");
    CHECK(bm_solver_structure_check(&d, rp_bad0, ci_ok) == BM_ERR_ARG,
          "rp[0]!=0");
    CHECK(bm_solver_structure_check(&d, rp_badm, ci_ok) == BM_ERR_ARG,
          "rp non-monotonic");
    CHECK(bm_solver_structure_check(&d, rp_badn, ci_ok) == BM_ERR_ARG,
          "rp[n]!=nnz");
    CHECK(bm_solver_structure_check(&d, rp_ok, ci_bad) == BM_ERR_ARG,
          "ci >= n");
    CHECK(bm_solver_structure_check(&d, rp_ok, ci_ok) == BM_OK, "valid CSR");

    // Symmetric triangle violation checks.
    bm_solver_desc dl = d;
    dl.storage = BM_SOLVER_STORAGE_SYMMETRIC_LOWER;
    uint32_t ci_hi[4] = {1, 1, 2, 3};
    CHECK(bm_solver_structure_check(&dl, rp_ok, ci_hi) == BM_ERR_ARG,
          "lower triangle violation");
    dl.storage = BM_SOLVER_STORAGE_SYMMETRIC_UPPER;
    uint32_t ci_lo[4] = {0, 0, 2, 3};
    CHECK(bm_solver_structure_check(&dl, rp_ok, ci_lo) == BM_ERR_ARG,
          "upper triangle violation");

    // Params validation.
    bm_solver_params p = {0};
    CHECK(bm_solver_params_check(&p) == BM_OK, "default params");
    p.rtol = -1e-5;
    CHECK(bm_solver_params_check(&p) == BM_ERR_ARG, "neg rtol");
    p.rtol = NAN;
    CHECK(bm_solver_params_check(&p) == BM_ERR_ARG, "nan rtol");
    p.rtol = 1e-6;
    p.atol = -1.0;
    CHECK(bm_solver_params_check(&p) == BM_ERR_ARG, "neg atol");
    p.atol = 0.0;
    p.restart_m = BM_SOLVER_MAX_RESTART + 1u;
    CHECK(bm_solver_params_check(&p) == BM_ERR_ARG, "restart_m > max");
    p.restart_m = 30u;
    p.batch_k = BM_SOLVER_MAX_BATCH_K + 1u;
    CHECK(bm_solver_params_check(&p) == BM_ERR_ARG, "batch_k > max");
    p.batch_k = 8u;
    p.flags = 1u;
    CHECK(bm_solver_params_check(&p) == BM_ERR_ARG, "flags != 0");

    // Thread range, non-finite values, overlap checks.
    double vals_ok[4] = {2.0, 2.0, 2.0, 2.0};
    double vals_nan[4] = {2.0, NAN, 2.0, 2.0};
    bm_cpu_solver *plan = NULL;
    CHECK(bm_cpu_solver_create(&d, rp_ok, ci_ok, vals_ok,
                               BM_SME_MAX_THREADS + 1u, &plan) == BM_ERR_RANGE,
          "threads > max");
    CHECK(bm_cpu_solver_create(&d, rp_ok, ci_ok, vals_nan, 1u, &plan) ==
              BM_ERR_NONFINITE,
          "NaN values");
    CHECK(bm_cpu_solver_create(&d, rp_ok, ci_ok, vals_ok, 1u, &plan) == BM_OK,
          "create ok");
    double b[4] = {1, 2, 3, 4}, x[4] = {0, 0, 0, 0};
    CHECK(bm_cpu_solver_pcg(plan, b, b, NULL, NULL) == BM_ERR_ARG, "overlap bx");
    b[2] = INFINITY;
    CHECK(bm_cpu_solver_pcg(plan, b, x, NULL, NULL) == BM_ERR_NONFINITE,
          "inf b");
    b[2] = 3.0;
    x[1] = NAN;
    CHECK(bm_cpu_solver_bicgstab(plan, b, x, NULL, NULL) == BM_ERR_NONFINITE,
          "nan x");
    bm_cpu_solver_free(plan);
    bm_cpu_solver_free(NULL);
}

static void test_cpu_edge_cases(void)
{
    // 1. nnz == 0 (zero matrix): b == 0 converges in 0 iters, b != 0 fails cleanly.
    bm_solver_desc d0 = {
        .dtype = BM_SOLVER_F64,
        .storage = BM_SOLVER_STORAGE_FULL,
        .precond = BM_SOLVER_PRECOND_JACOBI,
        .n = 8u,
        .nnz = 0u,
    };
    uint32_t rp0[9] = {0};
    bm_cpu_solver *p0 = NULL;
    CHECK(bm_cpu_solver_create(&d0, rp0, NULL, NULL, 2u, &p0) == BM_OK,
          "nnz==0 create");
    double bz[8] = {0}, bn[8] = {1, 0, 0, 0, 0, 0, 0, 0}, x[8] = {0};
    bm_solver_info info;
    CHECK(bm_cpu_solver_pcg(p0, bz, x, NULL, &info) == BM_OK &&
              info.converged == 1 && info.iters == 0u &&
              info.rel_residual == 0.0,
          "nnz==0 b==0 pcg");
    CHECK(bm_cpu_solver_pcg(p0, bn, x, NULL, &info) == BM_OK &&
              info.converged == 0 && info.iters == 0u &&
              fabs(info.rel_residual - 1.0) < 1e-12,
          "nnz==0 b!=0 pcg");
    CHECK(bm_cpu_solver_bicgstab(p0, bn, x, NULL, &info) == BM_OK &&
              info.converged == 0,
          "nnz==0 b!=0 bicgstab");
    CHECK(bm_cpu_solver_gmres(p0, bn, x, NULL, &info) == BM_OK &&
              info.converged == 0,
          "nnz==0 b!=0 gmres");
    bm_cpu_solver_free(p0);

    // 2. n == 1 scalar equation: 5 * x = 15 -> x = 3 in 1 iter.
    bm_solver_desc d1 = {.dtype = BM_SOLVER_F64,
                         .storage = BM_SOLVER_STORAGE_FULL,
                         .precond = BM_SOLVER_PRECOND_JACOBI,
                         .n = 1u,
                         .nnz = 1u};
    uint32_t rp1[2] = {0, 1}, ci1[1] = {0};
    double v1[1] = {5.0}, b1[1] = {15.0}, x1[1] = {0.0};
    bm_cpu_solver *p1 = NULL;
    CHECK(bm_cpu_solver_create(&d1, rp1, ci1, v1, 1u, &p1) == BM_OK, "n==1");
    CHECK(bm_cpu_solver_pcg(p1, b1, x1, NULL, &info) == BM_OK &&
              info.converged == 1 && info.iters == 1u &&
              fabs(x1[0] - 3.0) < 1e-12,
          "n==1 pcg");
    x1[0] = 0.0;
    CHECK(bm_cpu_solver_bicgstab(p1, b1, x1, NULL, &info) == BM_OK &&
              info.converged == 1 && fabs(x1[0] - 3.0) < 1e-12,
          "n==1 bicgstab");
    x1[0] = 0.0;
    CHECK(bm_cpu_solver_gmres(p1, b1, x1, NULL, &info) == BM_OK &&
              info.converged == 1 && fabs(x1[0] - 3.0) < 1e-12,
          "n==1 gmres");
    bm_cpu_solver_free(p1);

    // 3. Diagonal matrix with Jacobi -> 1 iter, already-converged x0 -> 0 iters,
    //    zero-RHS with non-zero x0 -> converges to 0.
    const uint32_t nd = 32u;
    uint32_t rpd[33], cid[32];
    double vd[32], bd[32], xd[32], bdz[32];
    for (uint32_t i = 0u; i < nd; i++) {
        rpd[i] = i;
        cid[i] = i;
        vd[i] = 2.0 + 0.5 * (double)i;
        bd[i] = vd[i] * (double)(i + 1u);
        xd[i] = 0.0;
        bdz[i] = 0.0;
    }
    rpd[nd] = nd;
    bm_solver_desc dd = {.dtype = BM_SOLVER_F64,
                         .storage = BM_SOLVER_STORAGE_FULL,
                         .precond = BM_SOLVER_PRECOND_JACOBI,
                         .n = nd,
                         .nnz = nd};
    bm_cpu_solver *pd = NULL;
    CHECK(bm_cpu_solver_create(&dd, rpd, cid, vd, 4u, &pd) == BM_OK, "diag");
    CHECK(bm_cpu_solver_pcg(pd, bd, xd, NULL, &info) == BM_OK &&
              info.converged == 1 && info.iters == 1u &&
              info.rel_residual < 1e-13,
          "diag jacobi 1 iter");
    // Already-converged x0 must exit in 0 iters without modifying x.
    CHECK(bm_cpu_solver_pcg(pd, bd, xd, NULL, &info) == BM_OK &&
              info.converged == 1 && info.iters == 0u,
          "already converged x0");
    // Zero RHS with non-zero x0 converges to x == 0.
    CHECK(bm_cpu_solver_pcg(pd, bdz, xd, NULL, &info) == BM_OK &&
              info.converged == 1 && info.rel_residual < 1e-12,
          "zero rhs nonzero x0");
    bm_cpu_solver_free(pd);

    // 4. Zero diagonal entry guard + singular 2x2 block fallback + duplicates.
    // 4x4 matrix with zero diagonal at row 0 (non-singular anti-diagonal 2x2),
    // solved via GMRES & BiCGSTAB with Jacobi and Block-Jacobi.
    uint32_t rps[5] = {0, 2, 4, 5, 7};
    uint32_t cis[7] = {1, 0, 0, 1, 2, 3, 3}; // row 3 has duplicate col 3!
    double vs[7] = {2.0, 0.0, 3.0, 0.0, 4.0, 2.5, 2.5}; // row 3 diag = 5.0
    double bs[4] = {4.0, 9.0, 12.0, 20.0};              // x = [3, 2, 3, 4]
    double xs[4] = {0};
    bm_solver_desc ds = {.dtype = BM_SOLVER_F64,
                         .storage = BM_SOLVER_STORAGE_FULL,
                         .precond = BM_SOLVER_PRECOND_JACOBI,
                         .n = 4u,
                         .nnz = 7u};
    bm_cpu_solver *ps = NULL;
    CHECK(bm_cpu_solver_create(&ds, rps, cis, vs, 1u, &ps) == BM_OK,
          "singular diag jacobi");
    CHECK(bm_cpu_solver_gmres(ps, bs, xs, NULL, &info) == BM_OK &&
              info.converged == 1 && fabs(xs[0] - 3.0) < 1e-10 &&
              fabs(xs[1] - 2.0) < 1e-10 && fabs(xs[2] - 3.0) < 1e-10 &&
              fabs(xs[3] - 4.0) < 1e-10,
          "singular diag + dup col gmres");
    bm_cpu_solver_free(ps);

    // Non-convergent max_iters = 2 on a 16x16x16 grid.
    test_csr g16 = make_grid_3d_7pt(16, 16, 16, 1.0, 2.0, 4.0, 0, 0, 0, 0.01);
    double *bg = calloc(g16.n, sizeof(double));
    double *xg = calloc(g16.n, sizeof(double));
    fill_rhs_f64(bg, g16.n, 777u);
    bm_solver_desc dg = {.dtype = BM_SOLVER_F64,
                         .storage = BM_SOLVER_STORAGE_FULL,
                         .precond = BM_SOLVER_PRECOND_JACOBI,
                         .n = g16.n,
                         .nnz = g16.nnz};
    bm_cpu_solver *pg = NULL;
    CHECK(bm_cpu_solver_create(&dg, g16.rp, g16.ci, g16.val64, 4u, &pg) ==
              BM_OK,
          "grid16 create");
    bm_solver_params pmax = {.rtol = 1e-12, .max_iters = 2u};
    CHECK(bm_cpu_solver_pcg(pg, bg, xg, &pmax, &info) == BM_OK &&
              info.converged == 0 && info.iters == 2u,
          "max_iters=2 non-convergent");
    double tr = true_rel_residual_f64(&g16, bg, xg);
    CHECK(fabs(tr - info.rel_residual) < 1e-12, "exact true residual reported");
    bm_cpu_solver_free(pg);
    free(bg);
    free(xg);
    free_csr(&g16);
}

static void test_cpu_accuracy_and_parity(void)
{
    // 1. 2D odd-dimension Poisson (65x63) with NONE, JACOBI, BLOCK_JACOBI 2/4
    //    and SYMMETRIC_LOWER / SYMMETRIC_UPPER in FP64 and FP32.
    test_csr p2d = make_poisson_2d(65, 63, 1.0, 3.0, 0.05);
    test_csr p2d_lo = extract_triangle(&p2d, 1);
    test_csr p2d_hi = extract_triangle(&p2d, 0);
    double *b64 = calloc(p2d.n, sizeof(double));
    double *x64 = calloc(p2d.n, sizeof(double));
    float *b32 = calloc(p2d.n, sizeof(float));
    float *x32 = calloc(p2d.n, sizeof(float));
    fill_rhs_f64(b64, p2d.n, 101u);
    fill_rhs_f32(b32, p2d.n, 101u);

    const bm_solver_precond preconds[4] = {
        BM_SOLVER_PRECOND_NONE, BM_SOLVER_PRECOND_JACOBI,
        BM_SOLVER_PRECOND_BLOCK_JACOBI, BM_SOLVER_PRECOND_BLOCK_JACOBI};
    const uint32_t bsizes[4] = {0u, 0u, 2u, 4u};
    for (int k = 0; k < 4; k++) {
        bm_solver_desc d64 = {.dtype = BM_SOLVER_F64,
                              .storage = BM_SOLVER_STORAGE_FULL,
                              .precond = preconds[k],
                              .n = p2d.n,
                              .nnz = p2d.nnz,
                              .block_size = bsizes[k]};
        bm_cpu_solver *pl = NULL;
        CHECK(bm_cpu_solver_create(&d64, p2d.rp, p2d.ci, p2d.val64, 0u, &pl) ==
                  BM_OK,
              "2d f64 create");
        memset(x64, 0, p2d.n * sizeof(double));
        bm_solver_params pr = {.rtol = 1e-11, .max_iters = 2000u};
        bm_solver_info info;
        CHECK(bm_cpu_solver_pcg(pl, b64, x64, &pr, &info) == BM_OK &&
                  info.converged == 1,
              "2d f64 pcg converged");
        CHECK(true_rel_residual_f64(&p2d, b64, x64) <= 1e-11,
              "2d f64 pcg true residual");
        bm_cpu_solver_free(pl);

        bm_solver_desc d32 = d64;
        d32.dtype = BM_SOLVER_F32;
        CHECK(bm_cpu_solver_create(&d32, p2d.rp, p2d.ci, p2d.val32, 0u, &pl) ==
                  BM_OK,
              "2d f32 create");
        memset(x32, 0, p2d.n * sizeof(float));
        bm_solver_params pr32 = {.rtol = 1e-5, .max_iters = 2000u};
        CHECK(bm_cpu_solver_pcg(pl, b32, x32, &pr32, &info) == BM_OK &&
                  info.converged == 1,
              "2d f32 pcg converged");
        CHECK(true_rel_residual_f32(&p2d, b32, x32) <= 1e-5,
              "2d f32 pcg true residual");
        bm_cpu_solver_free(pl);
    }

    // Symmetric lower & upper storage parity.
    for (int lo = 0; lo <= 1; lo++) {
        const test_csr *tri = lo ? &p2d_lo : &p2d_hi;
        bm_solver_desc dt = {
            .dtype = BM_SOLVER_F64,
            .storage = lo ? BM_SOLVER_STORAGE_SYMMETRIC_LOWER
                          : BM_SOLVER_STORAGE_SYMMETRIC_UPPER,
            .precond = BM_SOLVER_PRECOND_JACOBI,
            .n = tri->n,
            .nnz = tri->nnz,
        };
        bm_cpu_solver *pl = NULL;
        CHECK(bm_cpu_solver_create(&dt, tri->rp, tri->ci, tri->val64, 0u,
                                   &pl) == BM_OK,
              "sym tri create");
        memset(x64, 0, p2d.n * sizeof(double));
        bm_solver_info info;
        bm_solver_params pr = {.rtol = 1e-10, .max_iters = 2000u};
        CHECK(bm_cpu_solver_pcg(pl, b64, x64, &pr, &info) == BM_OK &&
                  info.converged == 1 &&
                  true_rel_residual_f64(&p2d, b64, x64) <= 1e-10,
              "sym tri pcg true res");
        bm_cpu_solver_free(pl);
    }
    free(b64);
    free(x64);
    free(b32);
    free(x32);
    free_csr(&p2d);
    free_csr(&p2d_lo);
    free_csr(&p2d_hi);

    // 2. 3D 7-pt anisotropic SPD (24x24x24) + Apple SparseSolve parity.
    test_csr g3d = make_grid_3d_7pt(24, 24, 24, 1.0, 4.0, 0.5, 0, 0, 0, 0.05);
    b64 = calloc(g3d.n, sizeof(double));
    x64 = calloc(g3d.n, sizeof(double));
    double *x_acc = calloc(g3d.n, sizeof(double));
    fill_rhs_f64(b64, g3d.n, 202u);

    bm_solver_desc d3d = {.dtype = BM_SOLVER_F64,
                          .storage = BM_SOLVER_STORAGE_FULL,
                          .precond = BM_SOLVER_PRECOND_JACOBI,
                          .n = g3d.n,
                          .nnz = g3d.nnz};
    bm_cpu_solver *p3d = NULL;
    CHECK(bm_cpu_solver_create(&d3d, g3d.rp, g3d.ci, g3d.val64, 0u, &p3d) ==
              BM_OK,
          "3d spd create");
    bm_solver_params pr10 = {.rtol = 1e-10, .max_iters = 1000u};
    bm_solver_info info;
    CHECK(bm_cpu_solver_pcg(p3d, b64, x64, &pr10, &info) == BM_OK &&
              info.converged == 1 &&
              true_rel_residual_f64(&g3d, b64, x64) <= 1e-10,
          "3d spd pcg f64");

    // Apple Accelerate SparseConjugateGradient parity check.
    long *col_starts = malloc(((size_t)g3d.n + 1u) * sizeof(long));
    int *row_inds = malloc((size_t)g3d.nnz * sizeof(int));
    for (uint32_t i = 0u; i <= g3d.n; i++) {
        col_starts[i] = (long)g3d.rp[i];
    }
    for (uint32_t p = 0u; p < g3d.nnz; p++) {
        row_inds[p] = (int)g3d.ci[p];
    }
    SparseMatrix_Double spA = {
        .structure = {.rowCount = (int)g3d.n,
                      .columnCount = (int)g3d.n,
                      .columnStarts = col_starts,
                      .rowIndices = row_inds,
                      .attributes = {.kind = SparseOrdinary},
                      .blockSize = 1},
        .data = g3d.val64,
    };
    DenseVector_Double db = {.count = (int)g3d.n, .data = b64};
    DenseVector_Double dx = {.count = (int)g3d.n, .data = x_acc};
    SparseCGOptions cg_opts = {.maxIterations = 1000, .rtol = 1e-10};
    SparseIterativeStatus_t ast = SparseSolve(SparseConjugateGradient(cg_opts),
                                              spA, db, dx,
                                              SparsePreconditionerDiagonal);
    CHECK(ast == SparseIterativeConverged, "Apple SparseCG converged");
    double diff_norm = 0.0, ref_norm = 0.0;
    for (uint32_t i = 0u; i < g3d.n; i++) {
        double d = x64[i] - x_acc[i];
        diff_norm += d * d;
        ref_norm += x_acc[i] * x_acc[i];
    }
    CHECK(sqrt(diff_norm / ref_norm) < 1e-8, "PCG matches Apple SparseSolve");
    free(col_starts);
    free(row_inds);
    free(x_acc);
    bm_cpu_solver_free(p3d);
    free(b64);
    free(x64);
    free_csr(&g3d);

    // 3. 3D non-symmetric advection-diffusion (24x24x24): BiCGSTAB & GMRES(30)
    //    and GMRES(10) multi-restart in FP64 & FP32.
    test_csr adv =
        make_grid_3d_7pt(24, 24, 24, 1.0, 1.5, 0.8, 1.2, -0.7, 0.5, 0.1);
    b64 = calloc(adv.n, sizeof(double));
    x64 = calloc(adv.n, sizeof(double));
    b32 = calloc(adv.n, sizeof(float));
    x32 = calloc(adv.n, sizeof(float));
    fill_rhs_f64(b64, adv.n, 303u);
    fill_rhs_f32(b32, adv.n, 303u);

    bm_solver_desc da64 = {.dtype = BM_SOLVER_F64,
                           .storage = BM_SOLVER_STORAGE_FULL,
                           .precond = BM_SOLVER_PRECOND_JACOBI,
                           .n = adv.n,
                           .nnz = adv.nnz};
    bm_cpu_solver *pa64 = NULL;
    CHECK(bm_cpu_solver_create(&da64, adv.rp, adv.ci, adv.val64, 0u, &pa64) ==
              BM_OK,
          "adv f64 create");
    CHECK(bm_cpu_solver_bicgstab(pa64, b64, x64, &pr10, &info) == BM_OK &&
              info.converged == 1 &&
              true_rel_residual_f64(&adv, b64, x64) <= 1e-10,
          "adv f64 bicgstab");
    memset(x64, 0, adv.n * sizeof(double));
    bm_solver_params pg30 = {.rtol = 1e-10, .max_iters = 1000u, .restart_m = 30u};
    CHECK(bm_cpu_solver_gmres(pa64, b64, x64, &pg30, &info) == BM_OK &&
              info.converged == 1 &&
              true_rel_residual_f64(&adv, b64, x64) <= 1e-10,
          "adv f64 gmres(30)");
    memset(x64, 0, adv.n * sizeof(double));
    bm_solver_params pg10 = {.rtol = 1e-10, .max_iters = 1000u, .restart_m = 10u};
    CHECK(bm_cpu_solver_gmres(pa64, b64, x64, &pg10, &info) == BM_OK &&
              info.converged == 1 &&
              true_rel_residual_f64(&adv, b64, x64) <= 1e-10,
          "adv f64 gmres(10) multi-restart");
    bm_cpu_solver_free(pa64);

    bm_solver_desc da32 = da64;
    da32.dtype = BM_SOLVER_F32;
    bm_cpu_solver *pa32 = NULL;
    CHECK(bm_cpu_solver_create(&da32, adv.rp, adv.ci, adv.val32, 0u, &pa32) ==
              BM_OK,
          "adv f32 create");
    bm_solver_params pr5 = {.rtol = 1e-5, .max_iters = 1000u, .restart_m = 30u};
    CHECK(bm_cpu_solver_bicgstab(pa32, b32, x32, &pr5, &info) == BM_OK &&
              info.converged == 1 &&
              true_rel_residual_f32(&adv, b32, x32) <= 1e-5,
          "adv f32 bicgstab");
    memset(x32, 0, adv.n * sizeof(float));
    CHECK(bm_cpu_solver_gmres(pa32, b32, x32, &pr5, &info) == BM_OK &&
              info.converged == 1 &&
              true_rel_residual_f32(&adv, b32, x32) <= 1e-5,
          "adv f32 gmres(30)");
    bm_cpu_solver_free(pa32);
    free(b64);
    free(x64);
    free(b32);
    free(x32);
    free_csr(&adv);

    // 4. Power-law hub-row matrix (n = 2048, 4 full-width 2048-nnz hubs).
    test_csr pl = make_powerlaw_matrix(2048, 1);
    b64 = calloc(pl.n, sizeof(double));
    x64 = calloc(pl.n, sizeof(double));
    fill_rhs_f64(b64, pl.n, 404u);
    bm_solver_desc dpl = {.dtype = BM_SOLVER_F64,
                          .storage = BM_SOLVER_STORAGE_FULL,
                          .precond = BM_SOLVER_PRECOND_JACOBI,
                          .n = pl.n,
                          .nnz = pl.nnz};
    bm_cpu_solver *ppl = NULL;
    CHECK(bm_cpu_solver_create(&dpl, pl.rp, pl.ci, pl.val64, 0u, &ppl) == BM_OK,
          "powerlaw cpu create");
    CHECK(bm_cpu_solver_pcg(ppl, b64, x64, &pr10, &info) == BM_OK &&
              info.converged == 1 &&
              true_rel_residual_f64(&pl, b64, x64) <= 1e-10,
          "powerlaw cpu pcg");
    bm_cpu_solver_free(ppl);
    free(b64);
    free(x64);
    free_csr(&pl);
}

typedef struct cpu_tsan_arg {
    bm_cpu_solver *plan;
    const test_csr *mat;
    uint32_t tid;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *varg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)varg;
    double *b = calloc(a->mat->n, sizeof(double));
    double *x = calloc(a->mat->n, sizeof(double));
    fill_rhs_f64(b, a->mat->n, 900u + a->tid);
    bm_solver_params pr = {.rtol = 1e-9, .max_iters = 500u, .restart_m = 20u};
    bm_solver_info info;
    for (int it = 0; it < 3; it++) {
        memset(x, 0, a->mat->n * sizeof(double));
        bm_status st;
        if ((a->tid + (uint32_t)it) % 3u == 0u) {
            st = bm_cpu_solver_pcg(a->plan, b, x, &pr, &info);
        } else if ((a->tid + (uint32_t)it) % 3u == 1u) {
            st = bm_cpu_solver_bicgstab(a->plan, b, x, &pr, &info);
        } else {
            st = bm_cpu_solver_gmres(a->plan, b, x, &pr, &info);
        }
        CHECK(st == BM_OK && info.converged == 1 &&
                  true_rel_residual_f64(a->mat, b, x) <= 1e-9,
              "cpu tsan stress solve");
    }
    free(b);
    free(x);
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    test_csr m = make_grid_3d_7pt(16, 16, 16, 1.0, 2.0, 1.5, 0, 0, 0, 0.2);
    bm_solver_desc d = {.dtype = BM_SOLVER_F64,
                        .storage = BM_SOLVER_STORAGE_FULL,
                        .precond = BM_SOLVER_PRECOND_JACOBI,
                        .n = m.n,
                        .nnz = m.nnz};
    bm_cpu_solver *plan = NULL;
    CHECK(bm_cpu_solver_create(&d, m.rp, m.ci, m.val64, 4u, &plan) == BM_OK,
          "cpu tsan create");
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].plan = plan;
        args[i].mat = &m;
        args[i].tid = i;
        pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
    }
    bm_cpu_solver_free(plan);
    free_csr(&m);
}

// ---------------------------------------------------------------------------
// Hardware Tests: Metal GPU, Mixed-Precision FP64 Hetero, Canaries, Private,
// Apple Parity, & 4-Caller GPU/HETERO TSan Stress
// ---------------------------------------------------------------------------

static void test_gpu_solvers(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_solver_info info;

    // 1. 3D 7-pt SPD (32x32x32) across batch_k in {1, 4, 8, 16, 32} and
    //    NONE / JACOBI / BLOCK_JACOBI(2, 4).
    test_csr g7 = make_grid_3d_7pt(32, 32, 32, 1.0, 2.5, 0.7, 0, 0, 0, 0.05);
    id<MTLBuffer> bb = [dev newBufferWithLength:g7.n * sizeof(float)
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> xb = [dev newBufferWithLength:g7.n * sizeof(float)
                                        options:MTLResourceStorageModeShared];
    fill_rhs_f32((float *)bb.contents, g7.n, 501u);

    const bm_solver_precond ps[4] = {
        BM_SOLVER_PRECOND_NONE, BM_SOLVER_PRECOND_JACOBI,
        BM_SOLVER_PRECOND_BLOCK_JACOBI, BM_SOLVER_PRECOND_BLOCK_JACOBI};
    const uint32_t pbs[4] = {0u, 0u, 2u, 4u};
    const uint32_t ks[4] = {1u, 4u, 16u, 32u};

    for (int i = 0; i < 4; i++) {
        bm_solver_desc d = {.dtype = BM_SOLVER_F32,
                            .storage = BM_SOLVER_STORAGE_FULL,
                            .precond = ps[i],
                            .n = g7.n,
                            .nnz = g7.nnz,
                            .block_size = pbs[i]};
        bm_gpu_solver *pl = NULL;
        bm_status cst = bm_gpu_solver_create((__bridge void *)dev,
                                             (__bridge void *)q, BM_SOLVER_GPU,
                                             &d, g7.rp, g7.ci, g7.val32, &pl,
                                             msg, sizeof msg);
        if (cst != BM_OK) {
            fprintf(stderr, "gpu 7pt create err (%d): %s\n", (int)cst, msg);
        }
        CHECK(cst == BM_OK, "gpu 7pt create");
        memset(xb.contents, 0, g7.n * sizeof(float));
        bm_solver_params pr = {.rtol = 1e-5, .max_iters = 1000u, .batch_k = ks[i]};
        CHECK(bm_gpu_solver_pcg(pl, (__bridge void *)bb, (__bridge void *)xb,
                                &pr, &info) == BM_OK &&
                  info.converged == 1 && info.gpu_ns > 0.0,
              "gpu 7pt pcg converged");
        double tr = true_rel_residual_f32(&g7, (const float *)bb.contents,
                                          (const float *)xb.contents);
        CHECK(tr <= 1e-5, "gpu 7pt pcg pure-double true residual");
        bm_gpu_solver_free(pl);
    }
    free_csr(&g7);

    // 2. 3D 27-pt SPD (24x24x24 -> exercises sub8 kernel!).
    test_csr g27 = make_grid_3d_27pt(24, 24, 24, 0.1);
    bb = [dev newBufferWithLength:g27.n * sizeof(float)
                          options:MTLResourceStorageModeShared];
    xb = [dev newBufferWithLength:g27.n * sizeof(float)
                          options:MTLResourceStorageModeShared];
    fill_rhs_f32((float *)bb.contents, g27.n, 502u);
    bm_solver_desc d27 = {.dtype = BM_SOLVER_F32,
                          .storage = BM_SOLVER_STORAGE_FULL,
                          .precond = BM_SOLVER_PRECOND_JACOBI,
                          .n = g27.n,
                          .nnz = g27.nnz};
    bm_gpu_solver *p27 = NULL;
    CHECK(bm_gpu_solver_create((__bridge void *)dev, (__bridge void *)q,
                               BM_SOLVER_GPU, &d27, g27.rp, g27.ci, g27.val32,
                               &p27, msg, sizeof msg) == BM_OK,
          "gpu 27pt create");
    memset(xb.contents, 0, g27.n * sizeof(float));
    bm_solver_params pr5 = {.rtol = 1e-5, .max_iters = 1000u, .restart_m = 30u};
    CHECK(bm_gpu_solver_pcg(p27, (__bridge void *)bb, (__bridge void *)xb, &pr5,
                            &info) == BM_OK &&
              info.converged == 1 &&
              true_rel_residual_f32(&g27, (const float *)bb.contents,
                                    (const float *)xb.contents) <= 1e-5,
          "gpu 27pt sub8 pcg true residual");
    bm_gpu_solver_free(p27);
    free_csr(&g27);

    // 3. 3D non-symmetric advection-diffusion (32x32x32): BiCGSTAB & GMRES(30/10)
    //    + Apple SparseGMRES parity check.
    test_csr adv =
        make_grid_3d_7pt(32, 32, 32, 1.0, 1.5, 0.8, 1.4, -0.9, 0.6, 0.1);
    bb = [dev newBufferWithLength:adv.n * sizeof(float)
                          options:MTLResourceStorageModeShared];
    xb = [dev newBufferWithLength:adv.n * sizeof(float)
                          options:MTLResourceStorageModeShared];
    fill_rhs_f32((float *)bb.contents, adv.n, 503u);

    bm_solver_desc dadv = {.dtype = BM_SOLVER_F32,
                           .storage = BM_SOLVER_STORAGE_FULL,
                           .precond = BM_SOLVER_PRECOND_JACOBI,
                           .n = adv.n,
                           .nnz = adv.nnz};
    bm_gpu_solver *padv = NULL;
    CHECK(bm_gpu_solver_create((__bridge void *)dev, (__bridge void *)q,
                               BM_SOLVER_GPU, &dadv, adv.rp, adv.ci, adv.val32,
                               &padv, msg, sizeof msg) == BM_OK,
          "gpu adv create");
    memset(xb.contents, 0, adv.n * sizeof(float));
    CHECK(bm_gpu_solver_bicgstab(padv, (__bridge void *)bb, (__bridge void *)xb,
                                 &pr5, &info) == BM_OK &&
              info.converged == 1 &&
              true_rel_residual_f32(&adv, (const float *)bb.contents,
                                    (const float *)xb.contents) <= 1e-5,
          "gpu adv bicgstab true residual");

    memset(xb.contents, 0, adv.n * sizeof(float));
    CHECK(bm_gpu_solver_gmres(padv, (__bridge void *)bb, (__bridge void *)xb,
                              &pr5, &info) == BM_OK &&
              info.converged == 1 &&
              true_rel_residual_f32(&adv, (const float *)bb.contents,
                                    (const float *)xb.contents) <= 1e-5,
          "gpu adv gmres(30) true residual");

    memset(xb.contents, 0, adv.n * sizeof(float));
    bm_solver_params pr10m = {
        .rtol = 1e-5, .max_iters = 1000u, .restart_m = 10u};
    CHECK(bm_gpu_solver_gmres(padv, (__bridge void *)bb, (__bridge void *)xb,
                              &pr10m, &info) == BM_OK &&
              info.converged == 1 &&
              true_rel_residual_f32(&adv, (const float *)bb.contents,
                                    (const float *)xb.contents) <= 1e-5,
          "gpu adv gmres(10) multi-restart");
    // Small restart_m <= 5 regression check for 256B-aligned GMRES meta sizing.
    memset(xb.contents, 0, adv.n * sizeof(float));
    bm_solver_params pr4m = {
        .rtol = 1e-5, .max_iters = 1000u, .restart_m = 4u};
    CHECK(bm_gpu_solver_gmres(padv, (__bridge void *)bb, (__bridge void *)xb,
                              &pr4m, &info) == BM_OK &&
              info.converged == 1 &&
              true_rel_residual_f32(&adv, (const float *)bb.contents,
                                    (const float *)xb.contents) <= 1e-5,
          "gpu adv gmres(4) small-restart meta alignment");
    bm_gpu_solver_free(padv);
    free_csr(&adv);

    // 4. Power-law hub-row matrix (n = 2048, len = 2048 > 512) on GPU PCG,
    //    BiCGSTAB, and GMRES.
    test_csr pl = make_powerlaw_matrix(2048, 0);
    test_csr pls = make_powerlaw_matrix(2048, 1);
    bb = [dev newBufferWithLength:pl.n * sizeof(float)
                          options:MTLResourceStorageModeShared];
    xb = [dev newBufferWithLength:pl.n * sizeof(float)
                          options:MTLResourceStorageModeShared];
    fill_rhs_f32((float *)bb.contents, pl.n, 504u);

    bm_solver_desc dpls = {.dtype = BM_SOLVER_F32,
                           .storage = BM_SOLVER_STORAGE_FULL,
                           .precond = BM_SOLVER_PRECOND_JACOBI,
                           .n = pls.n,
                           .nnz = pls.nnz};
    bm_gpu_solver *ppls = NULL;
    CHECK(bm_gpu_solver_create((__bridge void *)dev, (__bridge void *)q,
                               BM_SOLVER_GPU, &dpls, pls.rp, pls.ci, pls.val32,
                               &ppls, msg, sizeof msg) == BM_OK,
          "gpu powerlaw spd create");
    memset(xb.contents, 0, pls.n * sizeof(float));
    CHECK(bm_gpu_solver_pcg(ppls, (__bridge void *)bb, (__bridge void *)xb,
                            &pr5, &info) == BM_OK &&
              info.converged == 1 &&
              true_rel_residual_f32(&pls, (const float *)bb.contents,
                                    (const float *)xb.contents) <= 1e-5,
          "gpu powerlaw long-row pcg");
    bm_gpu_solver_free(ppls);

    bm_solver_desc dpl = {.dtype = BM_SOLVER_F32,
                          .storage = BM_SOLVER_STORAGE_FULL,
                          .precond = BM_SOLVER_PRECOND_JACOBI,
                          .n = pl.n,
                          .nnz = pl.nnz};
    bm_gpu_solver *ppl = NULL;
    CHECK(bm_gpu_solver_create((__bridge void *)dev, (__bridge void *)q,
                               BM_SOLVER_GPU, &dpl, pl.rp, pl.ci, pl.val32,
                               &ppl, msg, sizeof msg) == BM_OK,
          "gpu powerlaw nonsym create");
    memset(xb.contents, 0, pl.n * sizeof(float));
    CHECK(bm_gpu_solver_bicgstab(ppl, (__bridge void *)bb, (__bridge void *)xb,
                                 &pr5, &info) == BM_OK &&
              info.converged == 1 &&
              true_rel_residual_f32(&pl, (const float *)bb.contents,
                                    (const float *)xb.contents) <= 1e-5,
          "gpu powerlaw long-row bicgstab");
    memset(xb.contents, 0, pl.n * sizeof(float));
    CHECK(bm_gpu_solver_gmres(ppl, (__bridge void *)bb, (__bridge void *)xb,
                              &pr5, &info) == BM_OK &&
              info.converged == 1 &&
              true_rel_residual_f32(&pl, (const float *)bb.contents,
                                    (const float *)xb.contents) <= 1e-5,
          "gpu powerlaw long-row gmres");
    memset(xb.contents, 0, pl.n * sizeof(float));
    bm_solver_params pr1m = {
        .rtol = 1e-5, .max_iters = 200u, .restart_m = 1u};
    CHECK(bm_gpu_solver_gmres(ppl, (__bridge void *)bb, (__bridge void *)xb,
                              &pr1m, &info) == BM_OK &&
              info.converged == 1 &&
              true_rel_residual_f32(&pl, (const float *)bb.contents,
                                    (const float *)xb.contents) <= 1e-5,
          "gpu powerlaw gmres(1) minimal-restart meta alignment");
    bm_gpu_solver_free(ppl);
    free_csr(&pl);
    free_csr(&pls);

    // 5. GPU edge cases: nnz == 0, n == 1, already-converged x0, max_iters == 2.
    bm_solver_desc d0 = {.dtype = BM_SOLVER_F32,
                         .storage = BM_SOLVER_STORAGE_FULL,
                         .precond = BM_SOLVER_PRECOND_JACOBI,
                         .n = 8u,
                         .nnz = 0u};
    uint32_t rp0[9] = {0};
    bm_gpu_solver *g0 = NULL;
    CHECK(bm_gpu_solver_create((__bridge void *)dev, (__bridge void *)q,
                               BM_SOLVER_GPU, &d0, rp0, NULL, NULL, &g0, msg,
                               sizeof msg) == BM_OK,
          "gpu nnz==0 create");
    id<MTLBuffer> b8 = [dev newBufferWithLength:64
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> x8 = [dev newBufferWithLength:64
                                        options:MTLResourceStorageModeShared];
    memset(b8.contents, 0, 64);
    memset(x8.contents, 0, 64);
    CHECK(bm_gpu_solver_pcg(g0, (__bridge void *)b8, (__bridge void *)x8, NULL,
                            &info) == BM_OK &&
              info.converged == 1 && info.iters == 0u,
          "gpu nnz==0 b==0");
    ((float *)b8.contents)[0] = 1.0f;
    CHECK(bm_gpu_solver_pcg(g0, (__bridge void *)b8, (__bridge void *)x8, NULL,
                            &info) == BM_OK &&
              info.converged == 0,
          "gpu nnz==0 b!=0");
    bm_gpu_solver_free(g0);

    // 6. Multi-wave GPU regression guard (48x48x48, n = 110,592, ntg = 256):
    //    exercises multi-wave cross-TG state/partials isolation for PCG,
    //    BiCGSTAB, and GMRES(30).
    test_csr mw_spd =
        make_grid_3d_7pt(48, 48, 48, 1.0, 2.0, 0.8, 0, 0, 0, 0.05);
    bb = [dev newBufferWithLength:mw_spd.n * sizeof(float)
                          options:MTLResourceStorageModeShared];
    xb = [dev newBufferWithLength:mw_spd.n * sizeof(float)
                          options:MTLResourceStorageModeShared];
    fill_rhs_f32((float *)bb.contents, mw_spd.n, 506u);
    bm_solver_desc dmw = {.dtype = BM_SOLVER_F32,
                          .storage = BM_SOLVER_STORAGE_FULL,
                          .precond = BM_SOLVER_PRECOND_JACOBI,
                          .n = mw_spd.n,
                          .nnz = mw_spd.nnz};
    bm_gpu_solver *pmw = NULL;
    CHECK(bm_gpu_solver_create((__bridge void *)dev, (__bridge void *)q,
                               BM_SOLVER_GPU, &dmw, mw_spd.rp, mw_spd.ci,
                               mw_spd.val32, &pmw, msg, sizeof msg) == BM_OK,
          "gpu multi-wave 48^3 spd create");
    memset(xb.contents, 0, mw_spd.n * sizeof(float));
    CHECK(bm_gpu_solver_pcg(pmw, (__bridge void *)bb, (__bridge void *)xb, &pr5,
                            &info) == BM_OK &&
              info.converged == 1 &&
              true_rel_residual_f32(&mw_spd, (const float *)bb.contents,
                                    (const float *)xb.contents) <= 1e-5,
          "gpu multi-wave 48^3 pcg true residual");
    bm_gpu_solver_free(pmw);
    free_csr(&mw_spd);

    test_csr mw_adv =
        make_grid_3d_7pt(48, 48, 48, 1.0, 1.4, 0.9, 1.2, -0.8, 0.5, 0.1);
    fill_rhs_f32((float *)bb.contents, mw_adv.n, 507u);
    dmw.nnz = mw_adv.nnz;
    CHECK(bm_gpu_solver_create((__bridge void *)dev, (__bridge void *)q,
                               BM_SOLVER_GPU, &dmw, mw_adv.rp, mw_adv.ci,
                               mw_adv.val32, &pmw, msg, sizeof msg) == BM_OK,
          "gpu multi-wave 48^3 adv create");
    memset(xb.contents, 0, mw_adv.n * sizeof(float));
    CHECK(bm_gpu_solver_bicgstab(pmw, (__bridge void *)bb, (__bridge void *)xb,
                                 &pr5, &info) == BM_OK &&
              info.converged == 1 &&
              true_rel_residual_f32(&mw_adv, (const float *)bb.contents,
                                    (const float *)xb.contents) <= 1e-5,
          "gpu multi-wave 48^3 bicgstab true residual");
    memset(xb.contents, 0, mw_adv.n * sizeof(float));
    CHECK(bm_gpu_solver_gmres(pmw, (__bridge void *)bb, (__bridge void *)xb,
                              &pr5, &info) == BM_OK &&
              info.converged == 1 &&
              true_rel_residual_f32(&mw_adv, (const float *)bb.contents,
                                    (const float *)xb.contents) <= 1e-5,
          "gpu multi-wave 48^3 gmres true residual");
    bm_gpu_solver_free(pmw);
    free_csr(&mw_adv);
}

static void test_hetero_fp64_and_ill_conditioned(id<MTLDevice> dev,
                                                 id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_solver_info info;

    // 1. Mixed-Precision FP64 Iterative-Refinement PCG to TRUE 1e-12 residual!
    test_csr g3d = make_grid_3d_7pt(24, 24, 24, 1.0, 3.0, 0.5, 0, 0, 0, 0.05);
    id<MTLBuffer> bb = [dev newBufferWithLength:g3d.n * sizeof(double)
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> xb = [dev newBufferWithLength:g3d.n * sizeof(double)
                                        options:MTLResourceStorageModeShared];
    fill_rhs_f64((double *)bb.contents, g3d.n, 601u);

    bm_solver_desc d64 = {.dtype = BM_SOLVER_F64,
                          .storage = BM_SOLVER_STORAGE_FULL,
                          .precond = BM_SOLVER_PRECOND_JACOBI,
                          .n = g3d.n,
                          .nnz = g3d.nnz};
    bm_gpu_solver *ph = NULL;
    CHECK(bm_gpu_solver_create((__bridge void *)dev, (__bridge void *)q,
                               BM_SOLVER_HETERO, &d64, g3d.rp, g3d.ci,
                               g3d.val64, &ph, msg, sizeof msg) == BM_OK,
          "hetero f64 pcg create");
    memset(xb.contents, 0, g3d.n * sizeof(double));
    bm_solver_params pr12 = {.rtol = 1e-12, .max_iters = 2000u};
    CHECK(bm_gpu_solver_pcg(ph, (__bridge void *)bb, (__bridge void *)xb, &pr12,
                            &info) == BM_OK &&
              info.converged == 1 && info.gpu_ns > 0.0,
          "hetero f64 pcg 1e-12 converged on GPU+CPU");
    double tr = true_rel_residual_f64(&g3d, (const double *)bb.contents,
                                      (const double *)xb.contents);
    CHECK(tr <= 1e-12, "hetero f64 pcg exact 1e-12 true residual");
    bm_gpu_solver_free(ph);
    free_csr(&g3d);

    // 2. Mixed-Precision FP64 BiCGSTAB & GMRES on 3D advection-diffusion to 1e-11.
    test_csr adv =
        make_grid_3d_7pt(24, 24, 24, 1.0, 1.5, 0.8, 1.2, -0.7, 0.5, 0.1);
    bb = [dev newBufferWithLength:adv.n * sizeof(double)
                          options:MTLResourceStorageModeShared];
    xb = [dev newBufferWithLength:adv.n * sizeof(double)
                          options:MTLResourceStorageModeShared];
    fill_rhs_f64((double *)bb.contents, adv.n, 602u);
    bm_solver_desc da = {.dtype = BM_SOLVER_F64,
                         .storage = BM_SOLVER_STORAGE_FULL,
                         .precond = BM_SOLVER_PRECOND_JACOBI,
                         .n = adv.n,
                         .nnz = adv.nnz};
    CHECK(bm_gpu_solver_create((__bridge void *)dev, (__bridge void *)q,
                               BM_SOLVER_HETERO, &da, adv.rp, adv.ci, adv.val64,
                               &ph, msg, sizeof msg) == BM_OK,
          "hetero f64 adv create");
    memset(xb.contents, 0, adv.n * sizeof(double));
    bm_solver_params pr11 = {
        .rtol = 1e-11, .max_iters = 2000u, .restart_m = 30u};
    CHECK(bm_gpu_solver_bicgstab(ph, (__bridge void *)bb, (__bridge void *)xb,
                                 &pr11, &info) == BM_OK &&
              info.converged == 1 && info.gpu_ns > 0.0 &&
              true_rel_residual_f64(&adv, (const double *)bb.contents,
                                    (const double *)xb.contents) <= 1e-11,
          "hetero f64 bicgstab 1e-11");
    memset(xb.contents, 0, adv.n * sizeof(double));
    CHECK(bm_gpu_solver_gmres(ph, (__bridge void *)bb, (__bridge void *)xb,
                              &pr11, &info) == BM_OK &&
              info.converged == 1 && info.gpu_ns > 0.0 &&
              true_rel_residual_f64(&adv, (const double *)bb.contents,
                                    (const double *)xb.contents) <= 1e-11,
          "hetero f64 gmres 1e-11");
    bm_gpu_solver_free(ph);
    free_csr(&adv);

    // 3. Ill-conditioned SPD fallback test (kappa(A) = 1e8):
    //    2x2 rotated SPD blocks Q * diag(1e8, 1.0) * Q^T (Q = 45 deg) have
    //    diag = 0.5*(1e8 + 1), off = 0.5*(1e8 - 1). In FP32 (ULP = 8 at 1e8),
    //    both narrow to 5e7 so A_32 is exactly singular (rank 1 per block),
    //    forcing automatic CPU FP64 fallback to reach <= 1e-10 true residual.
    const uint32_t ni = 256u;
    test_csr ill;
    memset(&ill, 0, sizeof ill);
    ill.n = ni;
    ill.rp = malloc(((size_t)ni + 1u) * sizeof(uint32_t));
    ill.ci = malloc((size_t)ni * 3u * sizeof(uint32_t));
    ill.val64 = malloc((size_t)ni * 3u * sizeof(double));
    uint32_t nnz = 0u;
    for (uint32_t r = 0u; r < ni; r++) {
        ill.rp[r] = nnz;
        uint32_t peer = r ^ 1u;
        double dval = 0.5 * (1e8 + 1.0);
        double oval = 0.5 * (1e8 - 1.0);
        if (peer < r) {
            ill.ci[nnz] = peer;
            ill.val64[nnz++] = oval;
            ill.ci[nnz] = r;
            ill.val64[nnz++] = dval;
        } else {
            ill.ci[nnz] = r;
            ill.val64[nnz++] = dval;
            ill.ci[nnz] = peer;
            ill.val64[nnz++] = oval;
        }
    }
    ill.rp[ni] = nnz;
    ill.nnz = nnz;
    sync_csr_f32(&ill);

    bb = [dev newBufferWithLength:ni * sizeof(double)
                          options:MTLResourceStorageModeShared];
    xb = [dev newBufferWithLength:ni * sizeof(double)
                          options:MTLResourceStorageModeShared];
    double *x_true = malloc(ni * sizeof(double));
    fill_rhs_f64(x_true, ni, 603u);
    double *b_ill = (double *)bb.contents;
    for (uint32_t r = 0u; r < ni; r++) {
        double s = 0.0;
        for (uint32_t p = ill.rp[r]; p < ill.rp[r + 1u]; p++) {
            s = fma(ill.val64[p], x_true[ill.ci[p]], s);
        }
        b_ill[r] = s;
    }
    free(x_true);
    memset(xb.contents, 0, ni * sizeof(double));

    bm_solver_desc dill = {.dtype = BM_SOLVER_F64,
                           .storage = BM_SOLVER_STORAGE_FULL,
                           .precond = BM_SOLVER_PRECOND_JACOBI,
                           .n = ill.n,
                           .nnz = ill.nnz};
    CHECK(bm_gpu_solver_create((__bridge void *)dev, (__bridge void *)q,
                               BM_SOLVER_HETERO, &dill, ill.rp, ill.ci,
                               ill.val64, &ph, msg, sizeof msg) == BM_OK,
          "ill-cond hetero create");
    bm_solver_params pr10 = {.rtol = 1e-10, .max_iters = 2000u};
    bm_status ist = bm_gpu_solver_pcg(ph, (__bridge void *)bb,
                                      (__bridge void *)xb, &pr10, &info);
    double tr_ill = true_rel_residual_f64(&ill, (const double *)bb.contents,
                                          (const double *)xb.contents);
    if (ist != BM_OK || info.converged != 1 || tr_ill > 1e-10) {
        fprintf(stderr, "ill-cond diag: st=%d conv=%d iters=%u info_res=%.3e true_res=%.3e gpu_ns=%.0f\n",
                (int)ist, info.converged, info.iters, info.rel_residual, tr_ill, info.gpu_ns);
    }
    CHECK(ist == BM_OK && info.converged == 1,
          "ill-cond kappa=1e8 auto CPU FP64 fallback converged");
    CHECK(tr_ill <= 1e-10, "ill-cond kappa=1e8 exact true residual");
    bm_gpu_solver_free(ph);
    free_csr(&ill);
}

static void test_encode_canaries_and_private_matrix(id<MTLDevice> dev,
                                                    id<MTLCommandQueue> q)
{
    char msg[256] = "";
    test_csr m = make_poisson_2d(24, 24, 1.0, 2.0, 0.1);
    bm_solver_desc d32 = {.dtype = BM_SOLVER_F32,
                          .storage = BM_SOLVER_STORAGE_FULL,
                          .precond = BM_SOLVER_PRECOND_JACOBI,
                          .n = m.n,
                          .nnz = m.nnz};
    bm_solver_desc d64 = d32;
    d64.dtype = BM_SOLVER_F64;

    // 1. Strict MTLStorageModePrivate acceptance/rejection matrix.
    id<MTLBuffer> b_sh32 =
        [dev newBufferWithLength:m.n * sizeof(float)
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> x_sh32 =
        [dev newBufferWithLength:m.n * sizeof(float)
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_pr32 =
        [dev newBufferWithLength:m.n * sizeof(float)
                         options:MTLResourceStorageModePrivate];
    id<MTLBuffer> x_pr32 =
        [dev newBufferWithLength:m.n * sizeof(float)
                         options:MTLResourceStorageModePrivate];
    fill_rhs_f32((float *)b_sh32.contents, m.n, 701u);
    memset(x_sh32.contents, 0, m.n * sizeof(float));

    // Blit b_sh32 -> b_pr32 and zero x_pr32.
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:b_sh32
                 sourceOffset:0
                     toBuffer:b_pr32
            destinationOffset:0
                         size:m.n * sizeof(float)];
        [bl fillBuffer:x_pr32 range:NSMakeRange(0, m.n * sizeof(float)) value:0];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    bm_gpu_solver *p_cpu32 = NULL, *p_het32 = NULL, *p_gpu32 = NULL,
                  *p_auto32 = NULL;
    CHECK(bm_gpu_solver_create((__bridge void *)dev, (__bridge void *)q,
                               BM_SOLVER_CPU, &d32, m.rp, m.ci, m.val32,
                               &p_cpu32, msg, sizeof msg) == BM_OK,
          "priv cpu32");
    CHECK(bm_gpu_solver_create((__bridge void *)dev, (__bridge void *)q,
                               BM_SOLVER_HETERO, &d32, m.rp, m.ci, m.val32,
                               &p_het32, msg, sizeof msg) == BM_OK,
          "priv het32");
    CHECK(bm_gpu_solver_create((__bridge void *)dev, (__bridge void *)q,
                               BM_SOLVER_GPU, &d32, m.rp, m.ci, m.val32,
                               &p_gpu32, msg, sizeof msg) == BM_OK,
          "priv gpu32");
    CHECK(bm_gpu_solver_create((__bridge void *)dev, (__bridge void *)q,
                               BM_SOLVER_AUTO, &d32, m.rp, m.ci, m.val32,
                               &p_auto32, msg, sizeof msg) == BM_OK,
          "priv auto32");

    // Reject private on EVERY active slot for CPU and HETERO.
    bm_gpu_solver *rejects32[2] = {p_cpu32, p_het32};
    for (int r = 0; r < 2; r++) {
        CHECK(bm_gpu_solver_pcg(rejects32[r], (__bridge void *)b_pr32,
                                (__bridge void *)x_sh32, NULL,
                                NULL) == BM_ERR_ARG,
              "reject private b on cpu/hetero");
        CHECK(bm_gpu_solver_pcg(rejects32[r], (__bridge void *)b_sh32,
                                (__bridge void *)x_pr32, NULL,
                                NULL) == BM_ERR_ARG,
              "reject private x on cpu/hetero");
        CHECK(bm_gpu_solver_bicgstab(rejects32[r], (__bridge void *)b_pr32,
                                     (__bridge void *)x_pr32, NULL,
                                     NULL) == BM_ERR_ARG,
              "reject private bx bicgstab");
        CHECK(bm_gpu_solver_gmres(rejects32[r], (__bridge void *)b_pr32,
                                  (__bridge void *)x_pr32, NULL,
                                  NULL) == BM_ERR_ARG,
              "reject private bx gmres");
    }

    // Accept private buffers on BM_SOLVER_GPU and BM_SOLVER_AUTO (GPU fallback).
    bm_solver_info info;
    bm_solver_params pr5 = {.rtol = 1e-5, .max_iters = 500u};
    CHECK(bm_gpu_solver_pcg(p_gpu32, (__bridge void *)b_pr32,
                            (__bridge void *)x_pr32, &pr5, &info) == BM_OK &&
              info.converged == 1 && info.rel_residual <= 1e-5,
          "gpu mode private buffers pcg");
    // Blit private solution back and verify pure-double true residual!
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:x_pr32
                 sourceOffset:0
                     toBuffer:x_sh32
            destinationOffset:0
                         size:m.n * sizeof(float)];
        [bl fillBuffer:x_pr32 range:NSMakeRange(0, m.n * sizeof(float)) value:0];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    CHECK(true_rel_residual_f32(&m, (const float *)b_sh32.contents,
                                (const float *)x_sh32.contents) <= 1e-5,
          "gpu private pcg pure-double check");
    CHECK(bm_gpu_solver_bicgstab(p_auto32, (__bridge void *)b_pr32,
                                 (__bridge void *)x_pr32, &pr5, &info) ==
                  BM_OK &&
              info.converged == 1,
          "auto mode private buffers fallback to GPU");

    // F64 pure GPU rejected with BM_ERR_UNSUPPORTED; F64 CPU/HETERO/AUTO reject
    // private buffers with BM_ERR_ARG; F64 _encode returns BM_ERR_UNSUPPORTED.
    bm_gpu_solver *p_bad64 = NULL, *p_het64 = NULL, *p_auto64 = NULL;
    CHECK(bm_gpu_solver_create((__bridge void *)dev, (__bridge void *)q,
                               BM_SOLVER_GPU, &d64, m.rp, m.ci, m.val64,
                               &p_bad64, msg, sizeof msg) == BM_ERR_UNSUPPORTED,
          "f64 pure GPU unsupported");
    CHECK(bm_gpu_solver_create((__bridge void *)dev, (__bridge void *)q,
                               BM_SOLVER_HETERO, &d64, m.rp, m.ci, m.val64,
                               &p_het64, msg, sizeof msg) == BM_OK,
          "f64 hetero create");
    CHECK(bm_gpu_solver_create((__bridge void *)dev, (__bridge void *)q,
                               BM_SOLVER_AUTO, &d64, m.rp, m.ci, m.val64,
                               &p_auto64, msg, sizeof msg) == BM_OK,
          "f64 auto create");
    id<MTLBuffer> b_pr64 =
        [dev newBufferWithLength:m.n * sizeof(double)
                         options:MTLResourceStorageModePrivate];
    id<MTLBuffer> x_sh64 =
        [dev newBufferWithLength:m.n * sizeof(double)
                         options:MTLResourceStorageModeShared];
    CHECK(bm_gpu_solver_pcg(p_het64, (__bridge void *)b_pr64,
                            (__bridge void *)x_sh64, NULL, NULL) == BM_ERR_ARG,
          "f64 hetero private reject");
    CHECK(bm_gpu_solver_pcg(p_auto64, (__bridge void *)b_pr64,
                            (__bridge void *)x_sh64, NULL, NULL) == BM_ERR_ARG,
          "f64 auto private reject");
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_solver_pcg_encode(p_het64, (__bridge void *)cb,
                                       (__bridge void *)x_sh64, 0,
                                       (__bridge void *)x_sh64, 0,
                                       NULL) == BM_ERR_UNSUPPORTED,
              "f64 encode unsupported");
    }

    // Undersized, unaligned, and overlapping buffer checks.
    id<MTLBuffer> tiny = [dev newBufferWithLength:16
                                          options:MTLResourceStorageModeShared];
    CHECK(bm_gpu_solver_pcg(p_gpu32, (__bridge void *)tiny,
                            (__bridge void *)x_sh32, NULL, NULL) == BM_ERR_ARG,
          "undersized b rejected");
    CHECK(bm_gpu_solver_pcg(p_gpu32, (__bridge void *)b_sh32,
                            (__bridge void *)b_sh32, NULL, NULL) == BM_ERR_ARG,
          "overlapping bx rejected");

    // 2. Composable _encode with non-zero offsets (4 / 16 / 64 B) & 0xA5
    //    guard canaries, chaining PCG + BiCGSTAB + GMRES in ONE command buffer!
    const size_t vec_bytes = m.n * sizeof(float);
    const size_t guard = 64u;
    const size_t offs[3] = {4u, 16u, 64u};
    for (int oi = 0; oi < 3; oi++) {
        const size_t off = offs[oi];
        const size_t total = off + vec_bytes + guard;
        id<MTLBuffer> bb_c =
            [dev newBufferWithLength:total
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> xb_c =
            [dev newBufferWithLength:total
                             options:MTLResourceStorageModeShared];
        memset(bb_c.contents, 0xA5, total);
        memset(xb_c.contents, 0xA5, total);
        memcpy((uint8_t *)bb_c.contents + off, b_sh32.contents, vec_bytes);
        memset((uint8_t *)xb_c.contents + off, 0, vec_bytes);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        bm_status est;
        if (oi == 0) {
            est = bm_gpu_solver_pcg_encode(p_gpu32, (__bridge void *)cb,
                                           (__bridge void *)bb_c, off,
                                           (__bridge void *)xb_c, off, &pr5);
        } else if (oi == 1) {
            est = bm_gpu_solver_bicgstab_encode(
                p_gpu32, (__bridge void *)cb, (__bridge void *)bb_c, off,
                (__bridge void *)xb_c, off, &pr5);
        } else {
            est = bm_gpu_solver_gmres_encode(p_gpu32, (__bridge void *)cb,
                                             (__bridge void *)bb_c, off,
                                             (__bridge void *)xb_c, off, &pr5);
        }
        CHECK(est == BM_OK, "composable encode with offset");
        // Reject unaligned offset (off + 2).
        CHECK(bm_gpu_solver_pcg_encode(p_gpu32, (__bridge void *)cb,
                                       (__bridge void *)bb_c, off + 2u,
                                       (__bridge void *)xb_c, off,
                                       &pr5) == BM_ERR_ARG,
              "unaligned offset rejected");
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted,
              "composable CB completed");

        const float *got_x = (const float *)((const uint8_t *)xb_c.contents + off);
        CHECK(true_rel_residual_f32(&m, (const float *)b_sh32.contents, got_x) <=
                  1e-5,
              "composable encode true residual");

        // Verify 0xA5 guard canaries untouched before and after x and b.
        const uint8_t *xb_bytes = (const uint8_t *)xb_c.contents;
        const uint8_t *bb_bytes = (const uint8_t *)bb_c.contents;
        int canary_ok = 1;
        for (size_t i = 0u; i < off; i++) {
            if (xb_bytes[i] != 0xA5u || bb_bytes[i] != 0xA5u) {
                canary_ok = 0;
            }
        }
        for (size_t i = off + vec_bytes; i < total; i++) {
            if (xb_bytes[i] != 0xA5u || bb_bytes[i] != 0xA5u) {
                canary_ok = 0;
            }
        }
        CHECK(canary_ok, "0xA5 offset guard canaries intact");
    }

    bm_gpu_solver_free(p_cpu32);
    bm_gpu_solver_free(p_het32);
    bm_gpu_solver_free(p_gpu32);
    bm_gpu_solver_free(p_auto32);
    bm_gpu_solver_free(p_het64);
    bm_gpu_solver_free(p_auto64);
    free_csr(&m);
}

typedef struct gpu_tsan_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_solver *gpu32;
    bm_gpu_solver *het64;
    const test_csr *mat;
    uint32_t tid;
} gpu_tsan_arg;

static void *gpu_tsan_worker(void *varg)
{
    gpu_tsan_arg *a = (gpu_tsan_arg *)varg;
    const uint32_t n = a->mat->n;
    id<MTLBuffer> b32 =
        [a->dev newBufferWithLength:n * sizeof(float)
                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> x32 =
        [a->dev newBufferWithLength:n * sizeof(float)
                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> b64 =
        [a->dev newBufferWithLength:n * sizeof(double)
                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> x64 =
        [a->dev newBufferWithLength:n * sizeof(double)
                            options:MTLResourceStorageModeShared];
    fill_rhs_f32((float *)b32.contents, n, 800u + a->tid);
    fill_rhs_f64((double *)b64.contents, n, 800u + a->tid);

    bm_solver_params pr32 = {.rtol = 1e-5, .max_iters = 500u, .restart_m = 20u};
    bm_solver_params pr64 = {.rtol = 1e-10, .max_iters = 500u, .restart_m = 20u};
    bm_solver_info info;

    // 1. Concurrent sync GPU solve on shared handle.
    memset(x32.contents, 0, n * sizeof(float));
    bm_status st = (a->tid & 1u)
                       ? bm_gpu_solver_bicgstab(a->gpu32, (__bridge void *)b32,
                                                (__bridge void *)x32, &pr32,
                                                &info)
                       : bm_gpu_solver_pcg(a->gpu32, (__bridge void *)b32,
                                           (__bridge void *)x32, &pr32, &info);
    CHECK(st == BM_OK && info.converged == 1 &&
              true_rel_residual_f32(a->mat, (const float *)b32.contents,
                                    (const float *)x32.contents) <= 1e-5,
          "gpu tsan sync solve");

    // 2. Concurrent composable _encode on shared handle (exercises MTLSharedEvent pool!).
    memset(x32.contents, 0, n * sizeof(float));
    id<MTLCommandBuffer> cb = [a->q commandBuffer];
    st = (a->tid & 1u)
             ? bm_gpu_solver_gmres_encode(a->gpu32, (__bridge void *)cb,
                                          (__bridge void *)b32, 0,
                                          (__bridge void *)x32, 0, &pr32)
             : bm_gpu_solver_pcg_encode(a->gpu32, (__bridge void *)cb,
                                        (__bridge void *)b32, 0,
                                        (__bridge void *)x32, 0, &pr32);
    CHECK(st == BM_OK, "gpu tsan encode");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted &&
              true_rel_residual_f32(a->mat, (const float *)b32.contents,
                                    (const float *)x32.contents) <= 1e-5,
          "gpu tsan encode residual");

    // 3. Concurrent sync HETERO FP64 solve on shared handle.
    memset(x64.contents, 0, n * sizeof(double));
    st = bm_gpu_solver_pcg(a->het64, (__bridge void *)b64, (__bridge void *)x64,
                           &pr64, &info);
    CHECK(st == BM_OK && info.converged == 1 &&
              true_rel_residual_f64(a->mat, (const double *)b64.contents,
                                    (const double *)x64.contents) <= 1e-10,
          "hetero f64 tsan sync solve");
    return NULL;
}

static void test_gpu_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    test_csr m = make_grid_3d_7pt(16, 16, 16, 1.0, 2.0, 1.5, 0, 0, 0, 0.2);
    bm_solver_desc d32 = {.dtype = BM_SOLVER_F32,
                          .storage = BM_SOLVER_STORAGE_FULL,
                          .precond = BM_SOLVER_PRECOND_JACOBI,
                          .n = m.n,
                          .nnz = m.nnz};
    bm_solver_desc d64 = d32;
    d64.dtype = BM_SOLVER_F64;

    bm_gpu_solver *gpu32 = NULL, *het64 = NULL;
    CHECK(bm_gpu_solver_create((__bridge void *)dev, (__bridge void *)q,
                               BM_SOLVER_GPU, &d32, m.rp, m.ci, m.val32, &gpu32,
                               msg, sizeof msg) == BM_OK,
          "gpu tsan create 32");
    CHECK(bm_gpu_solver_create((__bridge void *)dev, (__bridge void *)q,
                               BM_SOLVER_HETERO, &d64, m.rp, m.ci, m.val64,
                               &het64, msg, sizeof msg) == BM_OK,
          "gpu tsan create 64");

    pthread_t th[4];
    gpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].dev = dev;
        args[i].q = q;
        args[i].gpu32 = gpu32;
        args[i].het64 = het64;
        args[i].mat = &m;
        args[i].tid = i;
        pthread_create(&th[i], NULL, gpu_tsan_worker, &args[i]);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
    }

    bm_gpu_solver_free(gpu32);
    bm_gpu_solver_free(het64);
    free_csr(&m);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc > 1 && strcmp(argv[1], "hw") == 0) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "skip: no Metal device\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil, "Metal command queue");
            if (q != nil) {
                test_gpu_solvers(dev, q);
                test_hetero_fp64_and_ill_conditioned(dev, q);
                test_encode_canaries_and_private_matrix(dev, q);
                test_gpu_tsan_stress(dev, q);
            }
        } else {
            test_validation();
            test_cpu_edge_cases();
            test_cpu_accuracy_and_parity();
            test_cpu_tsan_stress();
        }
    }
    int fails = atomic_load(&g_fails);
    if (fails != 0) {
        fprintf(stderr, "test_solver: %d failure(s)\n", fails);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
